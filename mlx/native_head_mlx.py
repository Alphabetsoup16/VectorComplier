"""Load and decode native WebAssembly heads with MLX."""

from __future__ import annotations

import json
import math
import time
from pathlib import Path
from typing import Any

import mlx.core as mx
import mlx.nn as nn
import numpy as np
from benchmark_oracle import _format_mask_helpers, _format_mask_imports
from eval_typed_v1 import _scalar_matches
from qwen_extractor import Qwen25CoderExtractor
from typed_inference import (
    MAX_TYPED_SIGS,
    TYPED_BOS_ID,
    TYPED_NAME_TO_ID,
    TYPED_VOCAB_NAMES,
    TYPED_VOCAB_SIZE,
)
from vectorcompiler import LatentSession, ManifoldClient, MaskOracle
from vectorcompiler.mlx_runtime import load_native_wasm_head_metadata

LAYER_SPLIT = 20

MAX_ENC_LEN = 64

MAX_SEQ_LEN = 128

LORA_RANK = 16

LORA_ALPHA = 32.0

TARGET_PROJS = ("q_proj", "k_proj", "v_proj", "o_proj")

MLP_PROJS = ("gate_proj", "up_proj", "down_proj")


class _LoraProjMLX(nn.Module):
    def __init__(
        self, in_dim: int, out_dim: int, rank: int = LORA_RANK, alpha: float = LORA_ALPHA
    ) -> None:
        super().__init__()
        self.scale = alpha / float(rank)
        self.lora_a = mx.random.normal((rank, in_dim)) * (1.0 / math.sqrt(float(in_dim)))
        self.lora_b = mx.zeros((out_dim, rank))

    def __call__(self, x: mx.array) -> mx.array:
        return ((x.astype(mx.float32) @ self.lora_a.T) @ self.lora_b.T) * self.scale


class QwenNativeWasmHeadMLX(nn.Module):
    """Upper-layer LoRA + native `120`-token Macro-IR Wasm embedding/head for Qwen-7B."""

    def __init__(
        self,
        ext: Qwen25CoderExtractor,
        *,
        layer_split: int = LAYER_SPLIT,
        vocab_size: int = TYPED_VOCAB_SIZE,
        max_sigs: int = MAX_TYPED_SIGS,
        rank: int = LORA_RANK,
        alpha: float = LORA_ALPHA,
        lora_targets: tuple[str, ...] | list[str] = TARGET_PROJS,
        emb_scale_init: float = 1.0,
        num_think_tokens: int = 0,
    ) -> None:
        super().__init__()
        self.layer_split = layer_split
        self.n_layers = ext.n_layers
        self.d_model = ext.d_model
        self.vocab_size = vocab_size
        self.max_sigs = max_sigs
        self.rank = rank
        self.alpha = alpha
        self.lora_targets = tuple(lora_targets)
        self.num_think_tokens = max(0, int(num_think_tokens))

        self.wasm_emb = nn.Embedding(vocab_size, ext.d_model)
        self.sig_emb = nn.Embedding(max_sigs, ext.d_model)
        self.wasm_head = nn.Linear(ext.d_model, vocab_size)
        self.wasm_emb.weight = mx.random.normal((vocab_size, ext.d_model)) * 0.02
        self.sig_emb.weight = mx.random.normal((max_sigs, ext.d_model)) * 0.02
        self.wasm_head.weight = mx.random.normal((vocab_size, ext.d_model)) * 0.02
        self.wasm_head.bias = mx.zeros((vocab_size,))
        self.emb_scale = mx.array([emb_scale_init], dtype=mx.float32)
        if self.num_think_tokens > 0:
            self.think_emb = mx.random.normal((self.num_think_tokens, ext.d_model)) * 0.02

        q_dim = ext.n_heads * ext.head_dim
        kv_dim = ext.n_kv_heads * ext.head_dim
        self.loras: dict[str, _LoraProjMLX] = {}
        for li in range(layer_split, ext.n_layers):
            if "q_proj" in self.lora_targets:
                self.loras[f"l{li}_q_proj"] = _LoraProjMLX(ext.d_model, q_dim, rank, alpha)
            if "k_proj" in self.lora_targets:
                self.loras[f"l{li}_k_proj"] = _LoraProjMLX(ext.d_model, kv_dim, rank, alpha)
            if "v_proj" in self.lora_targets:
                self.loras[f"l{li}_v_proj"] = _LoraProjMLX(ext.d_model, kv_dim, rank, alpha)
            if "o_proj" in self.lora_targets:
                self.loras[f"l{li}_o_proj"] = _LoraProjMLX(q_dim, ext.d_model, rank, alpha)
            if any(p in self.lora_targets for p in MLP_PROJS):
                d_ff = int(ext.weights[f"model.layers.{li}.mlp.gate_proj.weight"].shape[0])
                if "gate_proj" in self.lora_targets:
                    self.loras[f"l{li}_gate_proj"] = _LoraProjMLX(ext.d_model, d_ff, rank, alpha)
                if "up_proj" in self.lora_targets:
                    self.loras[f"l{li}_up_proj"] = _LoraProjMLX(ext.d_model, d_ff, rank, alpha)
                if "down_proj" in self.lora_targets:
                    self.loras[f"l{li}_down_proj"] = _LoraProjMLX(d_ff, ext.d_model, rank, alpha)

    def _apply_lora_proj(
        self, x: mx.array, li: int, proj: str, ext: Qwen25CoderExtractor, *, with_bias: bool
    ) -> mx.array:
        section = "mlp" if proj in MLP_PROJS else "self_attn"
        base = ext._qlinear(x, f"model.layers.{li}.{section}.{proj}", with_bias=with_bias)
        mod = self.loras.get(f"l{li}_{proj}")
        if mod is None:
            return base
        return base + mod(x).astype(ext.act_dtype)

    def _run_layer(
        self,
        x: mx.array,
        li: int,
        ext: Qwen25CoderExtractor,
        *,
        mask_4d: mx.array | str | None = None,
        kv: tuple[mx.array, mx.array] | None = None,
        offset: int = 0,
    ) -> tuple[mx.array, tuple[mx.array, mx.array]]:
        w = ext.weights
        lp = f"model.layers.{li}"
        hn = mx.fast.rms_norm(x, w[f"{lp}.input_layernorm.weight"], ext.rms_eps)
        q = self._apply_lora_proj(hn, li, "q_proj", ext, with_bias=True)
        k = self._apply_lora_proj(hn, li, "k_proj", ext, with_bias=True)
        v = self._apply_lora_proj(hn, li, "v_proj", ext, with_bias=True)
        q = mx.unflatten(q, -1, (ext.n_heads, ext.head_dim)).transpose(0, 2, 1, 3)
        k = mx.unflatten(k, -1, (ext.n_kv_heads, ext.head_dim)).transpose(0, 2, 1, 3)
        v = mx.unflatten(v, -1, (ext.n_kv_heads, ext.head_dim)).transpose(0, 2, 1, 3)
        qn_w = w.get(f"{lp}.self_attn.q_norm.weight")
        kn_w = w.get(f"{lp}.self_attn.k_norm.weight")
        if qn_w is not None:
            q = mx.fast.rms_norm(q, qn_w, ext.rms_eps)
        if kn_w is not None:
            k = mx.fast.rms_norm(k, kn_w, ext.rms_eps)
        q = mx.fast.rope(
            q, ext.head_dim, traditional=False, base=ext.rope_theta, scale=1.0, offset=offset
        )
        k = mx.fast.rope(
            k, ext.head_dim, traditional=False, base=ext.rope_theta, scale=1.0, offset=offset
        )
        if kv is not None:
            pk, pv = kv
            k = mx.concatenate([pk, k], axis=2)
            v = mx.concatenate([pv, v], axis=2)
        att = mx.fast.scaled_dot_product_attention(q, k, v, scale=ext.scale, mask=mask_4d)
        att = mx.flatten(att.transpose(0, 2, 1, 3), -2, -1)
        x = x + self._apply_lora_proj(att, li, "o_proj", ext, with_bias=False)

        mn = mx.fast.rms_norm(x, w[f"{lp}.post_attention_layernorm.weight"], ext.rms_eps)
        gate = nn.silu(self._apply_lora_proj(mn, li, "gate_proj", ext, with_bias=False))
        up = self._apply_lora_proj(mn, li, "up_proj", ext, with_bias=False)
        x = x + self._apply_lora_proj(gate * up, li, "down_proj", ext, with_bias=False)
        return x, (k, v)

    def forward_kv_prefill(
        self,
        h_prompt: mx.array,
        sig_id: int,
        w_ids: list[int],
        ext: Qwen25CoderExtractor,
    ) -> tuple[mx.array, list[tuple[mx.array, mx.array]], int]:
        """Single-prompt (`B=1`) parallel prefill over `[h_prompt, sig, [think], w_ids]` returning all wasm logits + KV."""
        w = ext.weights
        dtype = ext.act_dtype
        s_e = (
            self.sig_emb(mx.array([sig_id], dtype=mx.int32))[:, None, :] * self.emb_scale
        ).astype(dtype)
        w_e = (self.wasm_emb(mx.array([w_ids], dtype=mx.int32)) * self.emb_scale).astype(dtype)
        if self.num_think_tokens > 0:
            t_e = (self.think_emb[None, :, :] * self.emb_scale).astype(dtype)
            x = mx.concatenate([h_prompt.astype(dtype), s_e, t_e, w_e], axis=1)
        else:
            x = mx.concatenate([h_prompt.astype(dtype), s_e, w_e], axis=1)
        t_tot = int(x.shape[1])
        kv_cache: list[tuple[mx.array, mx.array]] = []
        for li in range(self.layer_split, self.n_layers):
            x, kv = self._run_layer(x, li, ext, mask_4d="causal", offset=0)
            kv_cache.append(kv)
        p_len = int(h_prompt.shape[1])
        h_w = mx.fast.rms_norm(
            x[:, p_len + 1 + self.num_think_tokens :, :], w["model.norm.weight"], ext.rms_eps
        )
        logits = self.wasm_head(h_w.astype(mx.float32))[0]  # [len(w_ids), vocab_size]
        return logits, kv_cache, t_tot

    def forward_kv_step(
        self,
        tok_id: int,
        kv_cache: list[tuple[mx.array, mx.array]],
        offset: int,
        ext: Qwen25CoderExtractor,
    ) -> tuple[mx.array, list[tuple[mx.array, mx.array]]]:
        """Single-token (`B=1, T=1`) KV-cached step predicting next Macro-IR logits."""
        w = ext.weights
        dtype = ext.act_dtype
        x = (self.wasm_emb(mx.array([[tok_id]], dtype=mx.int32)) * self.emb_scale).astype(dtype)
        new_kv: list[tuple[mx.array, mx.array]] = []
        for idx, li in enumerate(range(self.layer_split, self.n_layers)):
            x, kv = self._run_layer(x, li, ext, kv=kv_cache[idx], offset=offset)
            new_kv.append(kv)
        h_out = mx.fast.rms_norm(x, w["model.norm.weight"], ext.rms_eps)
        logits = self.wasm_head(h_out.astype(mx.float32))[0, 0]
        return logits, new_kv

    def forward_kv_block_step(
        self,
        tok_ids: list[int],
        kv_cache: list[tuple[mx.array, mx.array]],
        offset: int,
        ext: Qwen25CoderExtractor,
    ) -> tuple[mx.array, list[tuple[mx.array, mx.array]]]:
        """Multi-token (`B=1, T=len(tok_ids)`) KV-cached parallel verification step."""
        w = ext.weights
        dtype = ext.act_dtype
        t_q = len(tok_ids)
        if t_q == 0:
            raise ValueError("tok_ids must be non-empty")
        x = (self.wasm_emb(mx.array([tok_ids], dtype=mx.int32)) * self.emb_scale).astype(dtype)
        if t_q == 1:
            mask_4d: Any = None
        else:
            t_k = offset + t_q
            q_pos = mx.arange(offset, offset + t_q, dtype=mx.int32)[:, None]
            k_pos = mx.arange(0, t_k, dtype=mx.int32)[None, :]
            mask_4d = mx.where(
                k_pos <= q_pos, mx.array(0.0, dtype=dtype), mx.array(-1e4, dtype=dtype)
            )[None, None, :, :]
        new_kv: list[tuple[mx.array, mx.array]] = []
        for idx, li in enumerate(range(self.layer_split, self.n_layers)):
            x, kv = self._run_layer(x, li, ext, mask_4d=mask_4d, kv=kv_cache[idx], offset=offset)
            new_kv.append(kv)
        h_out = mx.fast.rms_norm(x, w["model.norm.weight"], ext.rms_eps)
        logits = self.wasm_head(h_out.astype(mx.float32))[0]  # [t_q, vocab_size]
        return logits, new_kv


def _load_native_head_checkpoint(
    path: Path, ext: Qwen25CoderExtractor
) -> tuple[QwenNativeWasmHeadMLX, dict[str, Any]]:
    """Load MLX- or PyTorch-saved `qwen25_native_wasm_head_v1` weights into `QwenNativeWasmHeadMLX`."""
    meta = load_native_wasm_head_metadata(path)
    n_think = int(meta.get("num_think_tokens", 0))
    model = QwenNativeWasmHeadMLX(
        ext,
        layer_split=int(meta["layer_split"]),
        vocab_size=int(meta["vocab_size"]),
        max_sigs=int(meta["max_sigs"]),
        rank=int(meta["lora_rank"]),
        alpha=float(meta["lora_alpha"]),
        lora_targets=list(meta["lora_targets"]),
        num_think_tokens=n_think,
    )
    weights = mx.load(str(path))
    assert isinstance(weights, dict)
    model.wasm_emb.weight = weights["wasm_emb.weight"].astype(mx.float32)
    model.sig_emb.weight = weights["sig_emb.weight"].astype(mx.float32)
    model.wasm_head.weight = weights["wasm_head.weight"].astype(mx.float32)
    model.wasm_head.bias = weights["wasm_head.bias"].astype(mx.float32)
    model.emb_scale = weights["emb_scale"].astype(mx.float32).reshape(1)
    if n_think > 0:
        model.think_emb = weights["think_emb.weight"].astype(mx.float32)
    for k, v in weights.items():
        if k.startswith("layers."):
            # layers.{li}.{self_attn|mlp}.{proj}.lora_{a|b}
            parts = k.split(".")
            li, proj, ab = parts[1], parts[3], parts[4]
            lora_mod = model.loras[f"l{li}_{proj}"]
            setattr(lora_mod, ab, v.astype(mx.float32))
    mx.eval(model.parameters())
    return model, meta


def _query_mask_valid_ids(
    oracle: MaskOracle,
    prefix_names: list[str],
    *,
    param_types: list[str],
    result_type: str,
    locs: list[str],
    has_memory: bool,
    helpers: list[dict[str, Any]] | None,
    imports: list[dict[str, Any]] | None,
) -> tuple[list[int], dict[str, Any] | None]:
    """Query Rust `MaskOracle` returning valid canonical IDs in `0..120` (and decoded module if complete)."""
    assert oracle._proc.stdin is not None and oracle._proc.stdout is not None
    req = {
        "mode": "typed_wasm",
        "param_types": param_types,
        "result_type": result_type,
        "num_locals": len(locs),
        "locals": locs,
        "allow_memory": has_memory,
        "max_body_tokens": MAX_SEQ_LEN,
        "max_control_depth": 6,
        "imports": _format_mask_imports(imports),
        "helpers": _format_mask_helpers(helpers),
        "prefix_names": prefix_names,
        "decode": bool(prefix_names and prefix_names[-1] == "return"),
    }
    oracle._proc.stdin.write(json.dumps(req) + "\n")
    oracle._proc.stdin.flush()
    resp = json.loads(oracle._proc.stdout.readline())
    if not resp.get("ok"):
        return [], None
    res = resp.get("result") or resp
    names = res.get("valid_token_names") or []
    ids = [TYPED_NAME_TO_ID[n] for n in names if n in TYPED_NAME_TO_ID]
    mod = res.get("module") if isinstance(res.get("module"), dict) else None
    if mod is not None:
        if helpers:
            mod["helpers"] = helpers
        if imports:
            mod["imports"] = imports
    return ids, mod


def _masked_argmax(logits_1d: np.ndarray, valid_ids: list[int]) -> int:
    in_bounds = [vid for vid in valid_ids if vid < len(logits_1d)]
    if not in_bounds:
        return int(np.argmax(logits_1d))
    best_id = in_bounds[0]
    best_val = float(logits_1d[best_id])
    for vid in in_bounds[1:]:
        v = float(logits_1d[vid])
        if v > best_val:
            best_val = v
            best_id = vid
    return best_id


def _decode_native_wasm_masked(
    model: QwenNativeWasmHeadMLX,
    ext: Qwen25CoderExtractor,
    oracle: MaskOracle,
    h20_np: np.ndarray,
    *,
    sig_id: int,
    param_types: list[str],
    result_type: str,
    locs: list[str],
    has_memory: bool,
    helpers: list[dict[str, Any]] | None,
    imports: list[dict[str, Any]] | None,
) -> tuple[list[int], dict[str, Any] | None, float]:
    """Standalone exact-masked KV-cached greedy decoding from `QwenNativeWasmHeadMLX`."""
    t0 = time.perf_counter()
    h_mx = mx.array(h20_np[None, :, :], dtype=mx.float16)
    logits_all, kv_cache, offset = model.forward_kv_prefill(h_mx, sig_id, [TYPED_BOS_ID], ext)
    mx.eval(logits_all)
    logits_np = np.asarray(logits_all[0], dtype=np.float32)

    tok_ids: list[int] = []
    tok_names: list[str] = []
    for _ in range(MAX_SEQ_LEN):
        valid_ids, _ = _query_mask_valid_ids(
            oracle,
            tok_names,
            param_types=param_types,
            result_type=result_type,
            locs=locs,
            has_memory=has_memory,
            helpers=helpers,
            imports=imports,
        )
        if not valid_ids:
            break
        nxt = _masked_argmax(logits_np, valid_ids)
        tok_ids.append(nxt)
        tname = TYPED_VOCAB_NAMES[nxt]
        tok_names.append(tname)
        if tname == "return":
            break
        nxt_logits, kv_cache = model.forward_kv_step(nxt, kv_cache, offset, ext)
        mx.eval(nxt_logits)
        logits_np = np.asarray(nxt_logits, dtype=np.float32)
        offset += 1

    _, mod = _query_mask_valid_ids(
        oracle,
        tok_names,
        param_types=param_types,
        result_type=result_type,
        locs=locs,
        has_memory=has_memory,
        helpers=helpers,
        imports=imports,
    )
    return tok_ids, mod, (time.perf_counter() - t0) * 1000.0


def _speculative_decode_native_wasm(
    model: QwenNativeWasmHeadMLX,
    ext: Qwen25CoderExtractor,
    oracle: MaskOracle,
    latent: LatentSession,
    drafter_path: Path,
    h20_np: np.ndarray,
    *,
    sig_id: int,
    param_types: list[str],
    result_type: str,
    locs: list[str],
    has_memory: bool,
    helpers: list[dict[str, Any]] | None,
    imports: list[dict[str, Any]] | None,
    drafter_max_enc_len: int = MAX_ENC_LEN,
) -> tuple[list[int], dict[str, Any] | None, float, int, int]:
    """Speculative Latent Decoding: Rust drafter -> 1 parallel 8L verify -> exact patch."""
    t0 = time.perf_counter()
    # Preserve leading [fn(...)] header if drafter has smaller max_enc_len than verifier
    h_draft = h20_np[:drafter_max_enc_len] if int(h20_np.shape[0]) > drafter_max_enc_len else h20_np
    draft_ids: list[int] = []
    try:
        out = latent.rollout(
            h_draft,
            dtype="f16",
            adapter_weights=str(drafter_path),
            param_types=param_types,
            result_type=result_type,
            locals=locs,
            memory_pages=1 if has_memory else None,
            helpers=helpers,
            imports=imports,
            n_particles=0,
            temperature=0.0,
            seed=42,
        ).get("result")
        cands = out.get("candidates") if isinstance(out, dict) else None
        if isinstance(cands, list) and cands:
            draft_ids = [int(x) for x in (cands[0].get("tokens") or [])][:MAX_SEQ_LEN]
    except Exception:
        draft_ids = []

    if not draft_ids:
        tok_ids, mod, ms = _decode_native_wasm_masked(
            model,
            ext,
            oracle,
            h20_np,
            sig_id=sig_id,
            param_types=param_types,
            result_type=result_type,
            locs=locs,
            has_memory=has_memory,
            helpers=helpers,
            imports=imports,
        )
        return tok_ids, mod, ms, 0, len(tok_ids)

    # Parallel verify: ALWAYS feed full `h20_np` to verifier for 100% exact greedy parity!
    w_inp = [TYPED_BOS_ID, *draft_ids[:-1]]
    h_mx = mx.array(h20_np[None, :, :], dtype=mx.float16)
    logits_all, kv_all, _ = model.forward_kv_prefill(h_mx, sig_id, w_inp, ext)
    mx.eval(logits_all)
    logits_np = np.asarray(logits_all, dtype=np.float32)

    p_len = int(h20_np.shape[0])
    tok_ids: list[int] = []
    tok_names: list[str] = []
    accepted = 0
    diverged_at: int | None = None
    for j, d_id in enumerate(draft_ids):
        valid_ids, _ = _query_mask_valid_ids(
            oracle,
            tok_names,
            param_types=param_types,
            result_type=result_type,
            locs=locs,
            has_memory=has_memory,
            helpers=helpers,
            imports=imports,
        )
        if not valid_ids:
            break
        target_id = _masked_argmax(logits_np[j], valid_ids)
        tok_ids.append(target_id)
        tname = TYPED_VOCAB_NAMES[target_id]
        tok_names.append(tname)
        if target_id == d_id:
            accepted += 1
            if tname == "return":
                break
        else:
            diverged_at = j
            break

    # If diverged (and not already finished with `return`), patch tail from sliced KV cache.
    if tok_names and tok_names[-1] != "return":
        n_th = model.num_think_tokens
        keep_kv_len = (
            p_len + 1 + n_th + len(w_inp) if diverged_at is None else p_len + 2 + n_th + diverged_at
        )
        kv_cur = [(k[:, :, :keep_kv_len, :], v[:, :, :keep_kv_len, :]) for k, v in kv_all]
        offset = keep_kv_len
        last_tok = tok_ids[-1]
        while len(tok_ids) < MAX_SEQ_LEN:
            nxt_logits, kv_cur = model.forward_kv_step(last_tok, kv_cur, offset, ext)
            mx.eval(nxt_logits)
            l_np = np.asarray(nxt_logits, dtype=np.float32)
            offset += 1
            valid_ids, _ = _query_mask_valid_ids(
                oracle,
                tok_names,
                param_types=param_types,
                result_type=result_type,
                locs=locs,
                has_memory=has_memory,
                helpers=helpers,
                imports=imports,
            )
            if not valid_ids:
                break
            nxt = _masked_argmax(l_np, valid_ids)
            tok_ids.append(nxt)
            tname = TYPED_VOCAB_NAMES[nxt]
            tok_names.append(tname)
            if tname == "return":
                break
            last_tok = nxt

    _, mod = _query_mask_valid_ids(
        oracle,
        tok_names,
        param_types=param_types,
        result_type=result_type,
        locs=locs,
        has_memory=has_memory,
        helpers=helpers,
        imports=imports,
    )
    return tok_ids, mod, (time.perf_counter() - t0) * 1000.0, accepted, len(draft_ids)


def _check_cases(
    mc: ManifoldClient, mod: dict[str, Any] | None, cases: list[dict[str, Any]]
) -> bool:
    if not isinstance(mod, dict) or not cases:
        return False
    has_imp = bool(mod.get("imports"))
    for c in cases:
        exp_mem = c.get("expect_memory_hex")
        kw: dict[str, Any] = {
            "ir": mod,
            "typed_args": c["args"],
            "memory_hex": c.get("memory_hex"),
            "fuel": 500_000,
        }
        if has_imp:
            kw["link_builtin"] = True
        if exp_mem is not None:
            kw["expect_memory_hex"] = exp_mem
            kw["read_memory_len"] = max(8, len(str(exp_mem)) // 2)
        try:
            r = mc.run(**kw)
        except Exception:
            return False
        got = r.get("result_scalar")
        if not (r.get("ok") and isinstance(got, dict) and _scalar_matches(got, c["expect"])):
            return False
        if exp_mem is not None and not r.get("matched_expect", False):
            return False
    return True
