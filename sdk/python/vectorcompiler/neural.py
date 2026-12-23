"""Optional single-command neural executable-head runner (`backend="mlx" | "torch"`).

Zero mandatory third-party imports at module top level: `huggingface_hub`, `numpy`,
`mlx`, `torch`, `transformers`, and `safetensors` are imported lazily only when a
caller explicitly invokes `resolve_pinned_head(...)` or `backend="mlx" | "torch"`.

Every output carries truthful `RuntimeProvenance` computed directly from the actual
loaded safetensors bytes (SHA-256 + pinned revision + header metadata).
"""

from __future__ import annotations

import hashlib
import json
import subprocess
import tempfile
import time
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from .client import ManifoldClient, ManifoldError
from .interface_extractor import canonical_sig_id, infer_interface_from_prompt
from .mask import MaskOracle
from .mlx_runtime import load_native_wasm_head_metadata
from .prompt_conditioning import (
    extract_prompt_literals,
    format_sig_header_v1,
    format_sig_header_v2,
)

TYPED_BOS_ID = 1
MAX_NEURAL_SEQ_LEN = 128
_WASM_MAGIC_V1 = b"\x00asm\x01\x00\x00\x00"
_MLP_PROJS = frozenset(("gate_proj", "up_proj", "down_proj"))

# Exact bit-for-bit match to `mlx/torch_inference.py` (IDs 0..159).
TYPED_VOCAB_NAMES_V4: tuple[str, ...] = (
    "<pad>",
    "<bos>",
    "return",
    "end",
    "else",
    "block_void",
    "block_i32",
    "block_i64",
    "block_f32",
    "loop_void",
    "if_void",
    "if_i32",
    "if_i64",
    "if_f32",
    "i32_const_0",
    "i32_const_1",
    "i32_const_2",
    "i32_const_4",
    "i32_const_8",
    "i32_const_16",
    "i32_const_-1",
    "i64_const_0",
    "i64_const_1",
    "f32_const_0",
    "f32_const_1",
    "i32_add",
    "i32_sub",
    "i32_mul",
    "i32_and",
    "i32_or",
    "i32_xor",
    "i32_shl",
    "i32_shr_s",
    "i32_shr_u",
    "i32_eq",
    "i32_eqz",
    "i32_lt_s",
    "i32_lt_u",
    "i32_gt_s",
    "i32_gt_u",
    "i64_add",
    "i64_sub",
    "i64_mul",
    "i64_and",
    "i64_or",
    "i64_xor",
    "i64_eq",
    "i64_lt_s",
    "i64_extend_i32_s",
    "i32_wrap_i64",
    "f32_convert_i32_s",
    "i32_trunc_f32_s",
    "f32_add",
    "f32_sub",
    "f32_mul",
    "f32_div",
    "f32_gt",
    "f32_lt",
    "f32_neg",
    "f32_abs",
    "select",
    "drop",
    "local_get_0",
    "local_set_0",
    "local_get_1",
    "local_set_1",
    "local_get_2",
    "local_set_2",
    "local_get_3",
    "local_set_3",
    "br_if_0",
    "br_if_1",
    "br_if_2",
    "i32_load_0",
    "i32_load_4",
    "i32_load_8",
    "i32_load_12",
    "i32_store_0",
    "i32_store_4",
    "i32_store_8",
    "i32_store_12",
    "f32_load_0",
    "f32_load_4",
    "f32_store_0",
    "f32_store_4",
    "call_import_0",
    "call_import_1",
    "call_import_2",
    "call_import_3",
    "call_local_0",
    "call_local_1",
    "call_local_2",
    "call_local_3",
    "i32_load8_u_0",
    "i32_store8_0",
    "i64_load_0",
    "i64_store_0",
    "local_get_4",
    "local_set_4",
    "local_get_5",
    "local_set_5",
    "i32_rem_u",
    "i32_const_3",
    "i32_const_10",
    "i32_const_255",
    "for_lt_l1",
    "for_lt_l2",
    "for_lt_l3",
    "for_lt_l4",
    "for_le_l3",
    "for_end",
    "load_u8_idx",
    "load_i32_idx",
    "load_i64_idx",
    "zero_l1",
    "zero_l2",
    "acc_add_l1",
    "acc_add_l2",
    "acc_xor_l1",
    "acc_xor_l2",
    "arena_alloc",
    "arena_mark",
    "arena_reset",
    "arena_remaining",
    "store_u8_idx",
    "store_i32_idx",
    "store_i64_idx",
    "i32_div_s",
    "i32_div_u",
    "i32_rem_s",
    "i32_ne",
    "i32_le_s",
    "i32_le_u",
    "i32_ge_s",
    "i32_ge_u",
    "i32_clz",
    "i32_ctz",
    "i32_popcnt",
    "i32_rotl",
    "i32_rotr",
    "i64_div_s",
    "i64_div_u",
    "i64_rem_s",
    "i64_rem_u",
    "i64_shl",
    "i64_shr_s",
    "i64_shr_u",
    "i64_gt_s",
    "f32_sqrt",
    "local_get_6",
    "local_set_6",
    "local_get_7",
    "local_set_7",
    "i32_const_32",
    "i32_const_100",
    "f32_eq",
    "f32_le",
    "f32_ge",
    "i64_extend_i32_u",
    "i64_ne",
)
TYPED_VOCAB_V5_EXTRA: tuple[str, ...] = tuple(
    [f"i32_lit_{i}" for i in range(8)] + [f"i64_lit_{i}" for i in range(4)]
)
TYPED_VOCAB_NAMES_V5: tuple[str, ...] = TYPED_VOCAB_NAMES_V4 + TYPED_VOCAB_V5_EXTRA


def vocab_for_version(ir_vocab_version: str) -> tuple[str, ...]:
    """Return canonical Macro-IR token tuple for `'v4'` (`160`) or `'v5'` (`172`)."""
    ver = str(ir_vocab_version).strip().lower()
    if ver == "v5":
        return TYPED_VOCAB_NAMES_V5
    if ver == "v4":
        return TYPED_VOCAB_NAMES_V4
    raise ValueError(f"Unsupported ir_vocab_version={ir_vocab_version!r}; expected 'v4' or 'v5'")


@dataclass(frozen=True, slots=True)
class PinnedHeadArtifact:
    """Verified local safetensors artifact resolved from a pinned alias or explicit path."""

    model_id: str
    head_path: Path
    head_file: str
    hf_repo: str | None
    hf_revision: str | None
    sha256: str
    metadata: dict[str, Any]

    def to_dict(self) -> dict[str, Any]:
        return {
            "model_id": self.model_id,
            "head_file": self.head_file,
            "hf_repo": self.hf_repo,
            "hf_revision": self.hf_revision,
            "sha256": self.sha256,
            "ir_vocab_version": self.metadata.get("ir_vocab_version"),
            "vocab_size": self.metadata.get("vocab_size"),
            "layer_split": self.metadata.get("layer_split"),
        }


def resolve_pinned_head(
    model_id: str,
    spec: Mapping[str, Any],
    *,
    head_path: str | Path | None = None,
    revision: str | None = None,
    verify_sha256: bool = True,
) -> PinnedHeadArtifact:
    """Resolve and integrity-verify a `qwen25_native_wasm_head_v1` safetensors checkpoint."""
    hf_repo = str(spec["hf_repo"]) if spec.get("hf_repo") else None
    head_file = str(spec.get("head_file") or "")
    eff_rev = revision or (str(spec["hf_revision"]) if spec.get("hf_revision") else None)
    expected_sha = str(spec["head_sha256"]) if spec.get("head_sha256") else None

    if head_path is not None:
        local = Path(head_path)
        if not local.is_file():
            raise FileNotFoundError(f"Explicit neural head weights not found: {local}")
        resolved_file = local.name
    else:
        if not hf_repo or not head_file:
            raise ValueError(
                f"Cannot resolve neural head for `{model_id}`: missing `hf_repo`/`head_file` "
                "and no `head_path` provided."
            )
        try:
            from huggingface_hub import hf_hub_download  # type: ignore[import-not-found]
        except ImportError as exc:
            raise RuntimeError(
                "Downloading pinned neural heads requires `huggingface_hub`. "
                "Install it with `pip install huggingface_hub` or pass `head_path=...`."
            ) from exc
        local = Path(
            hf_hub_download(
                repo_id=hf_repo,
                filename=head_file,
                revision=eff_rev,
                repo_type="model",
            )
        )
        resolved_file = head_file

    actual_sha = hashlib.sha256(local.read_bytes()).hexdigest()
    if verify_sha256 and expected_sha is not None and actual_sha != expected_sha:
        raise ValueError(
            f"SHA-256 mismatch for `{resolved_file}` (model={model_id}): "
            f"expected {expected_sha}, got {actual_sha}"
        )

    meta = load_native_wasm_head_metadata(local)
    return PinnedHeadArtifact(
        model_id=model_id,
        head_path=local,
        head_file=resolved_file,
        hf_repo=hf_repo,
        hf_revision=eff_rev,
        sha256=actual_sha,
        metadata=meta,
    )


def _format_neural_prompt(
    prompt: str,
    *,
    param_types: list[str],
    result_type: str,
    locals_: list[str],
    has_memory: bool,
    helpers: list[dict[str, Any]] | None,
    imports: list[dict[str, Any]] | None,
    ir_vocab_version: str,
    prompt_conditioning: str,
) -> tuple[str, list[int], list[int]]:
    i32_lits, i64_lits = extract_prompt_literals(prompt)
    if prompt_conditioning == "sig_header_v2" or ir_vocab_version == "v5":
        formatted = format_sig_header_v2(
            prompt,
            param_types=param_types,
            result_type=result_type,
            locs=locals_,
            has_memory=has_memory,
            helpers=helpers,
            imports=imports,
            i32_lits=i32_lits,
            i64_lits=i64_lits,
        )
    elif prompt_conditioning == "sig_header_v1":
        formatted = format_sig_header_v1(
            prompt,
            param_types=param_types,
            result_type=result_type,
            locs=locals_,
            has_memory=has_memory,
            helpers=helpers,
            imports=imports,
        )
    else:
        formatted = prompt
    return formatted, list(i32_lits), list(i64_lits)


def _query_mask_valid_ids(
    oracle: MaskOracle,
    prefix_names: list[str],
    *,
    param_types: list[str],
    result_type: str,
    locals_: list[str],
    has_memory: bool,
    memory_pages: int | None,
    helpers: list[dict[str, Any]] | None,
    imports: list[dict[str, Any]] | None,
    i32_lits: list[int],
    i64_lits: list[int],
    name_to_id: Mapping[str, int],
    max_seq_len: int,
) -> tuple[list[int], dict[str, Any] | None]:
    assert oracle._proc.stdin is not None and oracle._proc.stdout is not None
    req: dict[str, Any] = {
        "mode": "typed_wasm",
        "param_types": param_types,
        "result_type": result_type,
        "num_locals": len(locals_),
        "locals": locals_,
        "allow_memory": has_memory,
        "max_body_tokens": max_seq_len,
        "max_control_depth": 6,
        "imports": list(imports or []),
        "helpers": list(helpers or []),
        "prefix_names": prefix_names,
        "decode": bool(prefix_names and prefix_names[-1] == "return"),
    }
    if memory_pages is not None:
        req["memory_pages"] = int(memory_pages)
    if i32_lits:
        req["i32_lits"] = [int(v) for v in i32_lits[:8]]
    if i64_lits:
        req["i64_lits"] = [int(v) for v in i64_lits[:4]]
    oracle._proc.stdin.write(json.dumps(req, separators=(",", ":")) + "\n")
    oracle._proc.stdin.flush()
    line = oracle._proc.stdout.readline()
    if not line:
        raise ManifoldError("manifold mask-server closed unexpectedly during neural decode.")
    resp = json.loads(line)
    if not resp.get("ok"):
        return [], None
    res = resp.get("result") or resp
    names = res.get("valid_token_names") or []
    ids = [name_to_id[n] for n in names if n in name_to_id]
    mod = res.get("module") if isinstance(res.get("module"), dict) else None
    if mod is not None:
        if helpers:
            mod["helpers"] = list(helpers)
        if imports:
            mod["imports"] = list(imports)
    return ids, mod


def _masked_argmax(logits_1d: Sequence[float] | Any, valid_ids: list[int]) -> int:
    in_bounds = [vid for vid in valid_ids if vid < len(logits_1d)]
    if not in_bounds:
        best_i = 0
        best_v = float(logits_1d[0])
        for i in range(1, len(logits_1d)):
            v = float(logits_1d[i])
            if v > best_v:
                best_v = v
                best_i = i
        return best_i
    best_id = in_bounds[0]
    best_val = float(logits_1d[best_id])
    for vid in in_bounds[1:]:
        v = float(logits_1d[vid])
        if v > best_val:
            best_val = v
            best_id = vid
    return best_id


class MlxNativeWasmBackend:
    """In-process Apple Silicon MLX backend running frozen lower layers + native Wasm head."""

    backend_name = "mlx_native_wasm_head"

    def __init__(self, artifact: PinnedHeadArtifact, *, backbone_path: str | Path) -> None:
        try:
            import mlx.core as mx
            import mlx.nn as nn
            import numpy as np
        except ImportError as exc:
            raise RuntimeError(
                "`backend='mlx'` requires `mlx` and `numpy`. "
                "Install with `pip install 'vectorcompiler[mlx]'`."
            ) from exc
        self._mx = mx
        self._nn = nn
        self._np = np
        self.artifact = artifact
        self.meta = artifact.metadata
        self.backbone_path = Path(backbone_path)
        if not self.backbone_path.is_dir():
            raise FileNotFoundError(
                f"MLX backbone directory not found: {self.backbone_path}. "
                "Pass `backbone_path='/path/to/qwen3-14b-4bit'`."
            )
        from .mlx_runtime import MlxQwenResidualBackend

        self._layer_split = int(self.meta["layer_split"])
        self._n_layers = int(self.meta["n_layers"])
        self._d_model = int(self.meta["d_model"])
        self._num_think = int(self.meta.get("num_think_tokens", 0))
        self._rank = int(self.meta["lora_rank"])
        self._alpha = float(self.meta["lora_alpha"])
        self._scale = self._alpha / max(1, self._rank)
        self._lora_targets = tuple(self.meta.get("lora_targets") or ())

        self._lower = MlxQwenResidualBackend(
            self.backbone_path,
            layer_start=self._layer_split,
            layer_end=self._layer_split,
            max_enc_len=int(self.meta.get("max_prompt_len", 160)),
            native_wasm_head_weights=artifact.head_path,
        )
        self._head_weights: dict[str, Any] = {}
        self._upper_weights: dict[str, Any] = {}
        self._cfg: dict[str, Any] = {}
        self._loaded = False

    def _ensure_loaded(self) -> None:
        if self._loaded:
            return
        mx = self._mx
        self._lower._ensure_loaded_on_thread()
        self._cfg = json.loads((self.backbone_path / "config.json").read_text(encoding="utf-8"))
        keep_prefixes = tuple(
            f"model.layers.{li}." for li in range(self._layer_split, self._n_layers)
        )
        from .mlx_runtime import load_safetensors_selective

        self._upper_weights = load_safetensors_selective(
            self.backbone_path,
            keep_predicate=lambda k: k.startswith(keep_prefixes) or k == "model.norm.weight",
        )
        raw_h = mx.load(str(self.artifact.head_path))
        self._head_weights = raw_h[0] if isinstance(raw_h, tuple) else raw_h
        self._loaded = True

    def _qlinear_with_lora(self, x: Any, li: int, proj: str) -> Any:
        mx = self._mx
        hw = self._head_weights
        uw = self._upper_weights
        sec = "mlp" if proj in _MLP_PROJS else "self_attn"
        base_pfx = f"model.layers.{li}.{sec}.{proj}"
        qcfg = self._cfg.get("quantization") or {}
        w = uw[f"{base_pfx}.weight"]
        sc_k = f"{base_pfx}.scales"
        if sc_k in uw:
            y = mx.quantized_matmul(
                x,
                w,
                scales=uw[sc_k],
                biases=uw.get(f"{base_pfx}.biases"),
                transpose=True,
                group_size=int(qcfg.get("group_size", 64)),
                bits=int(qcfg.get("bits", 4)),
            )
        else:
            y = x @ w.T
        b_k = f"{base_pfx}.bias"
        if b_k in uw:
            y = y + uw[b_k]
        la_k = f"layers.{li}.{sec}.{proj}.lora_a"
        lb_k = f"layers.{li}.{sec}.{proj}.lora_b"
        if la_k in hw and lb_k in hw:
            delta = (x.astype(mx.float32) @ hw[la_k].astype(mx.float32).T) @ hw[lb_k].astype(
                mx.float32
            ).T
            y = y + (delta * self._scale).astype(y.dtype)
        return y

    def _run_layer(
        self,
        x: Any,
        li: int,
        *,
        mask_4d: Any = None,
        kv: tuple[Any, Any] | None = None,
        offset: int = 0,
    ) -> tuple[Any, tuple[Any, Any]]:
        mx = self._mx
        nn = self._nn
        uw = self._upper_weights
        eps = float(self._cfg.get("rms_norm_eps", 1e-6))
        n_heads = int(self._cfg["num_attention_heads"])
        n_kv = int(self._cfg.get("num_key_value_heads", n_heads))
        head_dim = int(self._cfg.get("head_dim", self._d_model // n_heads))
        rope_theta = float(self._cfg.get("rope_theta", 1000000.0))
        lp = f"model.layers.{li}"

        hn = mx.fast.rms_norm(x, uw[f"{lp}.input_layernorm.weight"], eps)
        q = self._qlinear_with_lora(hn, li, "q_proj")
        k = self._qlinear_with_lora(hn, li, "k_proj")
        v = self._qlinear_with_lora(hn, li, "v_proj")
        q = mx.unflatten(q, -1, (n_heads, head_dim)).transpose(0, 2, 1, 3)
        k = mx.unflatten(k, -1, (n_kv, head_dim)).transpose(0, 2, 1, 3)
        v = mx.unflatten(v, -1, (n_kv, head_dim)).transpose(0, 2, 1, 3)
        if f"{lp}.self_attn.q_norm.weight" in uw:
            q = mx.fast.rms_norm(q, uw[f"{lp}.self_attn.q_norm.weight"], eps)
        if f"{lp}.self_attn.k_norm.weight" in uw:
            k = mx.fast.rms_norm(k, uw[f"{lp}.self_attn.k_norm.weight"], eps)
        q = mx.fast.rope(q, head_dim, traditional=False, base=rope_theta, scale=1.0, offset=offset)
        k = mx.fast.rope(k, head_dim, traditional=False, base=rope_theta, scale=1.0, offset=offset)
        if kv is not None:
            k = mx.concatenate([kv[0], k], axis=2)
            v = mx.concatenate([kv[1], v], axis=2)
        att = mx.fast.scaled_dot_product_attention(q, k, v, scale=head_dim**-0.5, mask=mask_4d)
        att = mx.flatten(att.transpose(0, 2, 1, 3), -2, -1)
        x = x + self._qlinear_with_lora(att, li, "o_proj")

        mn = mx.fast.rms_norm(x, uw[f"{lp}.post_attention_layernorm.weight"], eps)
        gate = nn.silu(self._qlinear_with_lora(mn, li, "gate_proj"))
        up = self._qlinear_with_lora(mn, li, "up_proj")
        x = x + self._qlinear_with_lora(gate * up, li, "down_proj")
        return x, (k, v)

    def decode_greedy(
        self,
        formatted_prompt: str,
        *,
        sig_id: int,
        oracle: MaskOracle,
        param_types: list[str],
        result_type: str,
        locals_: list[str],
        has_memory: bool,
        memory_pages: int | None,
        helpers: list[dict[str, Any]] | None,
        imports: list[dict[str, Any]] | None,
        i32_lits: list[int],
        i64_lits: list[int],
        vocab_names: tuple[str, ...],
        max_seq_len: int = MAX_NEURAL_SEQ_LEN,
    ) -> tuple[list[str], dict[str, Any] | None]:
        mx = self._mx
        np = self._np
        self._ensure_loaded()
        name_to_id = {n: i for i, n in enumerate(vocab_names)}
        h_np = self._lower.extract_hidden_states(formatted_prompt)
        dtype = mx.float16
        hw = self._head_weights
        emb_scale = hw["emb_scale"].astype(mx.float32).reshape(1)
        s_e = (hw["sig_emb.weight"][sig_id : sig_id + 1].astype(mx.float32) * emb_scale).astype(
            dtype
        )[None, :, :]
        w_e = (
            hw["wasm_emb.weight"][TYPED_BOS_ID : TYPED_BOS_ID + 1].astype(mx.float32) * emb_scale
        ).astype(dtype)[None, :, :]
        parts = [mx.array(h_np[None, :, :], dtype=dtype), s_e]
        if self._num_think > 0:
            t_e = (hw["think_emb.weight"].astype(mx.float32) * emb_scale).astype(dtype)[None, :, :]
            parts.append(t_e)
        parts.append(w_e)
        x = mx.concatenate(parts, axis=1)
        offset = int(x.shape[1])
        kv_cache: list[tuple[Any, Any]] = []
        for li in range(self._layer_split, self._n_layers):
            x, kv = self._run_layer(x, li, mask_4d="causal", offset=0)
            kv_cache.append(kv)
        eps = float(self._cfg.get("rms_norm_eps", 1e-6))
        h_last = mx.fast.rms_norm(x[:, -1:, :], self._upper_weights["model.norm.weight"], eps)
        logits = (
            h_last.astype(mx.float32) @ hw["wasm_head.weight"].astype(mx.float32).T
            + hw["wasm_head.bias"].astype(mx.float32)
        )[0, 0]
        mx.eval(logits)
        logits_np = np.asarray(logits, dtype=np.float32)

        tok_names: list[str] = []
        for _ in range(max_seq_len):
            valid_ids, _ = _query_mask_valid_ids(
                oracle,
                tok_names,
                param_types=param_types,
                result_type=result_type,
                locals_=locals_,
                has_memory=has_memory,
                memory_pages=memory_pages,
                helpers=helpers,
                imports=imports,
                i32_lits=i32_lits,
                i64_lits=i64_lits,
                name_to_id=name_to_id,
                max_seq_len=max_seq_len,
            )
            if not valid_ids:
                break
            nxt = _masked_argmax(logits_np, valid_ids)
            tname = vocab_names[nxt]
            tok_names.append(tname)
            if tname == "return":
                break
            x_step = (hw["wasm_emb.weight"][nxt : nxt + 1].astype(mx.float32) * emb_scale).astype(
                dtype
            )[None, :, :]
            new_kv: list[tuple[Any, Any]] = []
            for idx, li in enumerate(range(self._layer_split, self._n_layers)):
                x_step, kv = self._run_layer(x_step, li, kv=kv_cache[idx], offset=offset)
                new_kv.append(kv)
            kv_cache = new_kv
            offset += 1
            h_s = mx.fast.rms_norm(x_step, self._upper_weights["model.norm.weight"], eps)
            nxt_logits = (
                h_s.astype(mx.float32) @ hw["wasm_head.weight"].astype(mx.float32).T
                + hw["wasm_head.bias"].astype(mx.float32)
            )[0, 0]
            mx.eval(nxt_logits)
            logits_np = np.asarray(nxt_logits, dtype=np.float32)

        _, mod = _query_mask_valid_ids(
            oracle,
            tok_names,
            param_types=param_types,
            result_type=result_type,
            locals_=locals_,
            has_memory=has_memory,
            memory_pages=memory_pages,
            helpers=helpers,
            imports=imports,
            i32_lits=i32_lits,
            i64_lits=i64_lits,
            name_to_id=name_to_id,
            max_seq_len=max_seq_len,
        )
        return tok_names, mod

    def close(self) -> None:
        self._lower.close()


class TorchNativeWasmBackend:
    """In-process PyTorch backend delegating to the canonical cloud head architecture."""

    backend_name = "torch_native_wasm_head"

    def __init__(self, artifact: PinnedHeadArtifact, *, backbone_path: str | Path) -> None:
        try:
            import torch
            import transformers  # type: ignore[import-not-found]  # noqa: F401
        except ImportError as exc:
            raise RuntimeError(
                "`backend='torch'` requires `torch` and `transformers`. "
                "Install them before invoking neural PyTorch execution."
            ) from exc
        self._torch = torch
        self.artifact = artifact
        self.meta = artifact.metadata
        self.backbone_id = str(backbone_path)
        self._head: Any = None
        self._model: Any = None
        self._tokenizer: Any = None
        self._device: Any = None

    def _ensure_loaded(self) -> None:
        if self._head is not None:
            return
        torch = self._torch
        import sys

        from transformers import (  # type: ignore[import-not-found]
            AutoModelForCausalLM,
            AutoTokenizer,
        )

        mlx_dir = Path(__file__).resolve().parents[3] / "mlx"
        if mlx_dir.is_dir() and str(mlx_dir) not in sys.path:
            sys.path.insert(0, str(mlx_dir))
        import torch_inference as sft_mod  # type: ignore[import-not-found, import-untyped]

        ir_ver = str(self.meta.get("ir_vocab_version", "v5"))
        sft_mod._configure_ir_vocab(ir_ver)
        self._device = torch.device(
            "cuda"
            if torch.cuda.is_available()
            else ("mps" if torch.backends.mps.is_available() else "cpu")
        )
        self._tokenizer = AutoTokenizer.from_pretrained(self.backbone_id)
        self._model = AutoModelForCausalLM.from_pretrained(
            self.backbone_id, dtype=torch.bfloat16, attn_implementation="sdpa"
        ).to(self._device)
        self._model.eval()
        for p in self._model.parameters():
            p.requires_grad_(False)
        self._head = sft_mod._DepthAwareNativeHead(
            self._model,
            layer_split=int(self.meta["layer_split"]),
            rank=int(self.meta["lora_rank"]),
            alpha=float(self.meta["lora_alpha"]),
            num_think=int(self.meta.get("num_think_tokens", 0)),
            use_ckpt=False,
            device=self._device,
            act_dtype=torch.bfloat16,
        )
        self._head.load_mlx_compatible_safetensors(self.artifact.head_path)
        self._head.eval()

    def decode_greedy(
        self,
        formatted_prompt: str,
        *,
        sig_id: int,
        oracle: MaskOracle,
        param_types: list[str],
        result_type: str,
        locals_: list[str],
        has_memory: bool,
        memory_pages: int | None,
        helpers: list[dict[str, Any]] | None,
        imports: list[dict[str, Any]] | None,
        i32_lits: list[int],
        i64_lits: list[int],
        vocab_names: tuple[str, ...],
        max_seq_len: int = MAX_NEURAL_SEQ_LEN,
    ) -> tuple[list[str], dict[str, Any] | None]:
        torch = self._torch
        self._ensure_loaded()
        name_to_id = {n: i for i, n in enumerate(vocab_names)}
        max_pl = int(self.meta.get("max_prompt_len", 160))
        enc = self._tokenizer(
            formatted_prompt,
            return_tensors="pt",
            truncation=True,
            max_length=max_pl,
            add_special_tokens=bool(self.meta.get("add_special_tokens", False)),
        ).to(self._device)
        ls = int(self.meta["layer_split"])
        with torch.no_grad():
            h = self._model.model.embed_tokens(enc["input_ids"])
            pos = torch.arange(h.shape[1], device=self._device).unsqueeze(0)
            pos_emb = self._model.model.rotary_emb(h, pos)
            for layer in self._model.model.layers[:ls]:
                h = layer(h, position_embeddings=pos_emb)[0]
            h_f = h.to(torch.bfloat16)

            tok_ids: list[int] = [TYPED_BOS_ID]
            tok_names: list[str] = []
            for _ in range(max_seq_len):
                valid_ids, _ = _query_mask_valid_ids(
                    oracle,
                    tok_names,
                    param_types=param_types,
                    result_type=result_type,
                    locals_=locals_,
                    has_memory=has_memory,
                    memory_pages=memory_pages,
                    helpers=helpers,
                    imports=imports,
                    i32_lits=i32_lits,
                    i64_lits=i64_lits,
                    name_to_id=name_to_id,
                    max_seq_len=max_seq_len,
                )
                if not valid_ids:
                    break
                w_inp = torch.tensor([tok_ids], dtype=torch.long, device=self._device)
                s_id = torch.tensor([sig_id], dtype=torch.long, device=self._device)
                logits = self._head(h_f, s_id, w_inp)[0, -1].float().cpu().tolist()
                nxt = _masked_argmax(logits, valid_ids)
                tok_ids.append(nxt)
                tname = vocab_names[nxt]
                tok_names.append(tname)
                if tname == "return":
                    break
        _, mod = _query_mask_valid_ids(
            oracle,
            tok_names,
            param_types=param_types,
            result_type=result_type,
            locals_=locals_,
            has_memory=has_memory,
            memory_pages=memory_pages,
            helpers=helpers,
            imports=imports,
            i32_lits=i32_lits,
            i64_lits=i64_lits,
            name_to_id=name_to_id,
            max_seq_len=max_seq_len,
        )
        return tok_names, mod

    def close(self) -> None:
        self._head = None
        self._model = None


def build_neural_backend(
    backend_kind: str,
    artifact: PinnedHeadArtifact,
    *,
    backbone_path: str | Path | None = None,
) -> MlxNativeWasmBackend | TorchNativeWasmBackend:
    """Instantiate the requested neural backend (`'mlx'` or `'torch'`)."""
    eff_backbone = backbone_path or artifact.metadata.get("source_model")
    if not eff_backbone:
        raise ValueError(f"No `backbone_path` provided for backend={backend_kind!r}")
    if backend_kind == "mlx":
        return MlxNativeWasmBackend(artifact, backbone_path=eff_backbone)
    if backend_kind == "torch":
        return TorchNativeWasmBackend(artifact, backbone_path=eff_backbone)
    raise ValueError(f"Unsupported neural backend={backend_kind!r}; expected 'mlx' or 'torch'")


def compile_ir_with_vectorc(vectorc_bin: Path, ir: Mapping[str, Any]) -> bytes:
    """Compile Program IR v2 dict into standalone WebAssembly v1 bytes."""
    with tempfile.TemporaryDirectory(prefix="vc-neural-") as td:
        vcir_path = Path(td) / "kernel.vcir"
        wasm_path = Path(td) / "kernel.wasm"
        vcir_path.write_text(json.dumps(dict(ir)), encoding="utf-8")
        subprocess.run(
            [str(vectorc_bin), "compile", "-i", str(vcir_path), "-o", str(wasm_path)],
            check=True,
            capture_output=True,
            text=True,
        )
        data = wasm_path.read_bytes()
    if not data.startswith(_WASM_MAGIC_V1):
        raise ManifoldError("Compiled output is not a valid WebAssembly v1 binary.")
    return data


def run_neural_inference(
    *,
    prompt: str,
    backend: Any,
    artifact: PinnedHeadArtifact,
    mc: ManifoldClient,
    oracle: MaskOracle,
    vectorc_bin: Path,
    args: Sequence[int] | None = None,
    param_types: Sequence[str] | None = None,
    result_type: str | None = None,
    locals_: Sequence[str] | None = None,
    has_memory: bool | None = None,
    memory_pages: int | None = None,
    helpers: list[dict[str, Any]] | None = None,
    imports: list[dict[str, Any]] | None = None,
    reference_ir: Mapping[str, Any] | None = None,
    safety_contract: Mapping[str, Any] | None = None,
    verify: bool = True,
    requested_model_id: str,
    requested_head_file: str | None,
    requested_hf_revision: str | None,
    requested_head_sha256: str | None,
    provenance_cls: type[Any],
    verdict_cls: type[Any],
    output_cls: type[Any],
) -> Any:
    """Run one prompt through a loaded neural backend, verify, execute in Wasmtime, and report provenance."""
    t0 = time.perf_counter()
    inferred = infer_interface_from_prompt(prompt)
    eff_ptypes = list(param_types) if param_types is not None else list(inferred.param_types)
    eff_rtype = str(result_type) if result_type is not None else str(inferred.result_type)
    eff_locals = list(locals_) if locals_ is not None else list(inferred.locs)
    eff_mem = bool(has_memory) if has_memory is not None else bool(inferred.has_memory)
    eff_pages = memory_pages if memory_pages is not None else (1 if eff_mem else None)

    ir_ver = str(artifact.metadata.get("ir_vocab_version", "v5"))
    vocab_names = vocab_for_version(ir_ver)
    pcond = str(artifact.metadata.get("prompt_conditioning", "sig_header_v2"))
    formatted_prompt, i32_lits, i64_lits = _format_neural_prompt(
        prompt,
        param_types=eff_ptypes,
        result_type=eff_rtype,
        locals_=eff_locals,
        has_memory=eff_mem,
        helpers=helpers,
        imports=imports,
        ir_vocab_version=ir_ver,
        prompt_conditioning=pcond,
    )
    sig_id = canonical_sig_id(eff_ptypes, eff_rtype, eff_locals, eff_mem)
    _tok_names, module_ir = backend.decode_greedy(
        formatted_prompt,
        sig_id=sig_id,
        oracle=oracle,
        param_types=eff_ptypes,
        result_type=eff_rtype,
        locals_=eff_locals,
        has_memory=eff_mem,
        memory_pages=eff_pages,
        helpers=helpers,
        imports=imports,
        i32_lits=i32_lits,
        i64_lits=i64_lits,
        vocab_names=vocab_names,
    )
    if not isinstance(module_ir, dict):
        raise ManifoldError("Neural head failed to decode a valid Program IR v2 module.")

    wasm_bytes = compile_ir_with_vectorc(vectorc_bin, module_ir)
    structural_valid = wasm_bytes.startswith(_WASM_MAGIC_V1)
    sha256 = hashlib.sha256(wasm_bytes).hexdigest()

    self_check_ok: bool | None = None
    contract_proven = False
    stated_property = "none"
    domain = "structural_wasm_v1"
    solver_outcome = "not_run"
    if verify:
        if reference_ir is not None:
            proof = mc.verify(dict(reference_ir), module_ir, solver="z3")
            contract_proven = bool(proof.get("equivalent"))
            stated_property = "independent_equivalence"
            domain = f"QF_BV:{eff_rtype}"
            solver_outcome = (
                "proven"
                if contract_proven
                else ("refuted" if proof.get("counterexample") else "unknown")
            )
        elif safety_contract is not None:
            cert = mc.certify_contracts(module_ir, [dict(safety_contract)])
            contract_proven = bool(cert.get("all_proven"))
            kind = str(safety_contract.get("kind") or "custom")
            stated_property = f"safety_contract:{kind}"
            domain = f"QF_BV:{eff_rtype}"
            solver_outcome = "proven" if contract_proven else "refuted"
        else:
            proof = mc.verify(module_ir, module_ir, solver="z3")
            self_check_ok = bool(proof.get("equivalent"))
            stated_property = "self_equivalence_sanity_only"
            domain = "structural_wasm_v1"
            solver_outcome = "self_check_only"

    tier = (
        "failed"
        if not structural_valid
        else (
            "formally_proven_z3"
            if contract_proven
            else (
                "failed"
                if (reference_ir is not None or safety_contract is not None)
                else "valid_wasm_unverified_zero_shot"
            )
        )
    )
    verdict = verdict_cls(
        tier=tier,
        structural_valid=structural_valid,
        test_agreement=None,
        self_check_ok=self_check_ok,
        contract_proven=contract_proven,
        stated_property=stated_property,
        domain=domain,
        solver_outcome=solver_outcome,
    )

    answer: int | float | str | None = None
    if args is not None:
        sig_params = list(((module_ir.get("func") or {}).get("sig") or {}).get("params") or [])
        typed_args = [
            {
                "type": sig_params[i] if i < len(sig_params) else "i32",
                "value": int(v),
            }
            for i, v in enumerate(args)
        ]
        run_res = mc.run(ir=module_ir, typed_args=typed_args, fuel=100_000)
        answer = (run_res.get("result_scalar") or {}).get("value")

    srv = mc.server_info.get("serverInfo")
    srv_dict = srv if isinstance(srv, dict) else {}
    prov_raw = srv_dict.get("provenance")
    srv_prov = prov_raw if isinstance(prov_raw, dict) else {}
    matches = bool(
        requested_head_file is not None
        and artifact.head_file == requested_head_file
        and (requested_head_sha256 is None or artifact.sha256 == requested_head_sha256)
    )
    provenance = provenance_cls(
        requested_model_id=requested_model_id,
        requested_head_file=requested_head_file,
        requested_hf_revision=requested_hf_revision,
        requested_head_sha256=requested_head_sha256,
        execution_backend=str(backend.backend_name),
        child_server_version=str(srv_dict.get("version") or "unknown"),
        child_llm_head_loaded=True,
        child_loaded_head_file=artifact.head_file,
        child_loaded_head_revision=artifact.hf_revision,
        child_loaded_head_sha256=artifact.sha256,
        child_typed_weights_file=(
            str(srv_prov["typed_weights_file"])
            if srv_prov.get("typed_weights_file") is not None
            else None
        ),
        child_typed_weights_sha256=(
            str(srv_prov["typed_weights_sha256"])
            if srv_prov.get("typed_weights_sha256") is not None
            else None
        ),
        requested_head_matches_child=matches,
    )
    latency_ms = round((time.perf_counter() - t0) * 1000.0, 2)
    return output_cls(
        answer=answer,
        ir=module_ir,
        wasm_bytes=wasm_bytes,
        sha256=sha256,
        z3_verified=contract_proven,
        latency_ms=latency_ms,
        code_tokens_emitted=0,
        mode="neural_synthesized",
        model_id=requested_model_id,
        verdict=verdict,
        provenance=provenance,
    )
