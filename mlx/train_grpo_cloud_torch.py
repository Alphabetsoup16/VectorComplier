# /// script
# requires-python = ">=3.11"
# dependencies = [
#   "torch>=2.7.0",
#   "transformers>=4.49.0,<6.0.0",
#   "safetensors>=0.4.5",
#   "huggingface_hub>=0.28.0",
#   "accelerate>=1.0.0",
# ]
# ///
"""Execution-verified online GRPO + SFT-anchored trainer for `Qwen3-14B` / `Qwen2.5-Coder`.

Warm-starts from a `qwen25_native_wasm_head_v1` SFT checkpoint, caches frozen `H_{layer_split}`
in CPU RAM (`bf16`), releases lower layers from VRAM, rolls out `G` grammar-masked Macro-IR
candidates per prompt via a parallel pool of persistent Rust `manifold mask-server` workers,
verifies every rollout in Wasmtime (`manifold mcp`), and optimizes:
  1. Group-normalized GRPO policy gradient with exact analytical masked KL to the frozen
     SFT reference (`ref_state` of trainable params only — zero backbone duplication).
  2. Gold-reference masked SFT anchor on zero-pass hard groups (`max(r) < 1.0`).
  3. Continuous SFT retention mini-batch from `v13_full_train.jsonl` every step.

Evaluates true **greedy masked Wasmtime pass rate** on `v14_rl_val.jsonl` + teacher-forced
`val_tok` on `v13_val.jsonl` every `--eval-every` steps, saving & uploading the best checkpoint
to Hugging Face Hub in `qwen25_native_wasm_head_v1` format.
"""

from __future__ import annotations

import argparse
import concurrent.futures
import json
import math
import os
import queue
import random
import shutil
import subprocess
import time
from pathlib import Path
from typing import Any

TYPED_BOS_ID = 1
TYPED_VOCAB_NAMES: tuple[str, ...] = (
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
)
TYPED_VOCAB_SIZE = len(TYPED_VOCAB_NAMES)
TYPED_NAME_TO_ID = {n: i for i, n in enumerate(TYPED_VOCAB_NAMES)}
RETURN_ID = TYPED_NAME_TO_ID["return"]
MAX_SIGS = 8
ATTN_TARGETS = ("q_proj", "k_proj", "v_proj", "o_proj")
MLP_TARGETS = ("gate_proj", "up_proj", "down_proj")
ALL_TARGETS = ATTN_TARGETS + MLP_TARGETS


def _detect_backbone_family(model_name_or_cfg: str) -> str:
    low = model_name_or_cfg.lower()
    if "llama" in low:
        return "llama"
    if "gemma" in low:
        return "gemma"
    if "qwen3" in low:
        return "qwen3"
    return "qwen2"


def _format_sig_header_v1(
    prompt: str,
    *,
    param_types: list[str],
    result_type: str,
    locs: list[str] | None = None,
    has_memory: bool = False,
    helpers: list[dict[str, Any]] | None = None,
    imports: list[dict[str, Any]] | None = None,
) -> str:
    ptypes = [str(p) for p in param_types]
    parts = [f"fn({','.join(ptypes)})->{result_type}"]
    eff_locs = [str(x) for x in (locs or [])]
    if eff_locs:
        start = len(ptypes)
        end = start + len(eff_locs) - 1
        parts.append(f"loc[{start}..{end}]:{','.join(eff_locs)}")
    if has_memory:
        parts.append("mem")
    if helpers:
        h_parts: list[str] = []
        for idx, h in enumerate(helpers):
            sig = h["sig"] if isinstance(h.get("sig"), dict) else h
            hp = ",".join(str(x) for x in (sig.get("params") or []))
            res_list = sig.get("results") or ["i32"]
            hr = str(res_list[0]) if res_list else "i32"
            h_parts.append(f"h{idx}({hp})->{hr}")
        parts.append("help:" + ";".join(h_parts))
    if imports:
        i_parts: list[str] = []
        for idx, imp in enumerate(imports):
            sig = imp.get("sig")
            if isinstance(sig, dict):
                ip = ",".join(str(x) for x in (sig.get("params") or []))
                res_list = sig.get("results") or ["i32"]
                ir = str(res_list[0]) if res_list else "i32"
            else:
                ip = ",".join(["i32"] * int(imp.get("params", 1)))
                ir = str(imp.get("result", "i32"))
            iname = str(imp.get("name") or f"i{idx}")
            i_parts.append(f"i{idx}:{iname}({ip})->{ir}")
        parts.append("imp:" + ";".join(i_parts))
    return f"[{' '.join(parts)}] {str(prompt).strip()}"


def _format_row_prompt(row: dict[str, Any], mode: str) -> str:
    raw_prompt = str(row["prompt"]).strip()
    if mode == "none":
        return raw_prompt
    if mode != "sig_header_v1":
        raise ValueError(f"Unsupported prompt_conditioning={mode!r}")
    has_mem = bool(row.get("has_memory")) or (row.get("memory_pages") is not None)
    return _format_sig_header_v1(
        raw_prompt,
        param_types=list(row.get("param_types") or ["i32"]),
        result_type=str(row.get("result_type") or "i32"),
        locs=list(row.get("locals") or []),
        has_memory=has_mem,
        helpers=list(row.get("helpers") or []) or None,
        imports=list(row.get("imports") or []) or None,
    )


def _format_mask_helpers(helpers: list[dict[str, Any]] | None) -> list[dict[str, Any]]:
    out: list[dict[str, Any]] = []
    for h in helpers or []:
        if "sig" in h and isinstance(h["sig"], dict):
            out.append(h["sig"])
        else:
            out.append(h)
    return out


def _format_mask_imports(imports: list[dict[str, Any]] | None) -> list[dict[str, Any]]:
    out: list[dict[str, Any]] = []
    for imp in imports or []:
        if "params" in imp and isinstance(imp["params"], int):
            out.append(imp)
        else:
            sig = imp.get("sig") or {}
            params_list = sig.get("params") or []
            res_list = sig.get("results") or ["i32"]
            out.append(
                {
                    "module": imp["module"],
                    "name": imp["name"],
                    "params": len(params_list),
                    "result": str(res_list[0]) if res_list else "i32",
                }
            )
    return out


def _scalar_matches(got: dict[str, Any], want: dict[str, Any]) -> bool:
    if got.get("type") != want.get("type"):
        return False
    ty = want.get("type")
    gv = got.get("value")
    wv = want.get("value")
    if gv is None or wv is None:
        return False
    if ty in ("i32", "i64"):
        return int(gv) == int(wv)
    gf = float(gv)
    wf = float(wv)
    if math.isnan(wf):
        return math.isnan(gf)
    if not math.isfinite(wf) or not math.isfinite(gf):
        return gf == wf
    return abs(gf - wf) <= 1e-5


def _load_jsonl(
    path: Path, max_seq_len: int, *, require_cases: bool = False
) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    with path.open("r", encoding="utf-8") as fh:
        for line in fh:
            if not line.strip():
                continue
            r = json.loads(line)
            if not r.get("prompt"):
                continue
            ids = r.get("ids")
            if require_cases:
                if not r.get("cases"):
                    continue
                if isinstance(ids, list) and len(ids) > max_seq_len:
                    continue
            else:
                if not (isinstance(ids, list) and 1 <= len(ids) <= max_seq_len):
                    continue
            rows.append(r)
    return rows


def _bucket_up(val: int, buckets: tuple[int, ...]) -> int:
    for b in buckets:
        if val <= b:
            return b
    return buckets[-1]


def _maybe_upload_hf(
    local_path: Path,
    repo_id: str | None,
    repo_path: str | None,
    *,
    repo_type: str = "model",
) -> None:
    if not repo_id or not repo_path or not local_path.is_file():
        return
    token = os.environ.get("HF_TOKEN") or None
    from huggingface_hub import HfApi

    api = HfApi(token=token)
    api.upload_file(
        path_or_fileobj=str(local_path),
        path_in_repo=repo_path,
        repo_id=repo_id,
        repo_type=repo_type,
    )
    print(f"  [hf-upload] {local_path.name} -> {repo_type}:{repo_id}/{repo_path}", flush=True)


def _rotate_half(x: Any, torch_mod: Any) -> Any:
    half = x.shape[-1] // 2
    return torch_mod.cat((-x[..., half:], x[..., :half]), dim=-1)


def _repeat_kv(hidden_states: Any, n_rep: int) -> Any:
    if n_rep == 1:
        return hidden_states
    bsz, n_kv, slen, hdim = hidden_states.shape
    return (
        hidden_states[:, :, None, :, :]
        .expand(bsz, n_kv, n_rep, slen, hdim)
        .reshape(bsz, n_kv * n_rep, slen, hdim)
    )


def _compute_rotary_embeddings(model_inner: Any, x: Any, pos_ids: Any) -> tuple[Any, Any]:
    return model_inner.rotary_emb(x, pos_ids)


def _build_left_pad_causal_mask(valid_k: Any, dtype: Any, torch_mod: Any) -> Any:
    """Build `(B, 1, T, T)` additive causal mask with diagonal self-attn on pad rows."""
    bsz, t_tot = valid_k.shape
    device = valid_k.device
    ar = torch_mod.arange(t_tot, device=device)
    causal = ar.unsqueeze(0) <= ar.unsqueeze(1)
    allow = causal.unsqueeze(0) & valid_k.unsqueeze(1)
    diag = torch_mod.eye(t_tot, dtype=torch_mod.bool, device=device).unsqueeze(0)
    allow = allow | diag
    mask = torch_mod.where(
        allow.unsqueeze(1),
        torch_mod.zeros(1, dtype=dtype, device=device),
        torch_mod.full((1,), -60000.0, dtype=dtype, device=device),
    )
    return mask.expand(bsz, 1, t_tot, t_tot)


def _build_decode_mask(valid_k: Any, dtype: Any, torch_mod: Any) -> Any:
    """Build `(B, 1, 1, K)` additive attention mask for `T=1` KV-cached decode."""
    bsz, k_len = valid_k.shape
    device = valid_k.device
    mask = torch_mod.where(
        valid_k[:, None, None, :],
        torch_mod.zeros(1, dtype=dtype, device=device),
        torch_mod.full((1,), -60000.0, dtype=dtype, device=device),
    )
    return mask.expand(bsz, 1, 1, k_len)


def _run_upper_layer_kv(
    layer: Any,
    x: Any,
    *,
    cos: Any,
    sin: Any,
    attn_mask: Any,
    n_heads: int,
    n_kv_heads: int,
    head_dim: int,
    past_kv: tuple[Any, Any] | None,
    torch_mod: Any,
    f_mod: Any,
) -> tuple[Any, tuple[Any, Any]]:
    """Version-proof decoder layer forward supporting `Qwen2`/`Qwen3` (`q_norm`/`k_norm`) + KV cache."""
    bsz, t_len, _ = x.shape
    residual = x
    hn = layer.input_layernorm(x)
    attn = layer.self_attn
    q = attn.q_proj(hn).view(bsz, t_len, n_heads, head_dim).transpose(1, 2)
    k = attn.k_proj(hn).view(bsz, t_len, n_kv_heads, head_dim).transpose(1, 2)
    v = attn.v_proj(hn).view(bsz, t_len, n_kv_heads, head_dim).transpose(1, 2)
    q_norm = getattr(attn, "q_norm", None)
    k_norm = getattr(attn, "k_norm", None)
    if q_norm is not None:
        q = q_norm(q)
    if k_norm is not None:
        k = k_norm(k)
    cos_u = cos.unsqueeze(1).to(q.dtype)
    sin_u = sin.unsqueeze(1).to(q.dtype)
    q = (q * cos_u) + (_rotate_half(q, torch_mod) * sin_u)
    k = (k * cos_u) + (_rotate_half(k, torch_mod) * sin_u)
    if past_kv is not None:
        pk, pv = past_kv
        k = torch_mod.cat([pk, k], dim=2)
        v = torch_mod.cat([pv, v], dim=2)
    new_kv = (k, v)
    n_rep = n_heads // n_kv_heads
    k_att = _repeat_kv(k, n_rep)
    v_att = _repeat_kv(v, n_rep)
    att = f_mod.scaled_dot_product_attention(q, k_att, v_att, attn_mask=attn_mask, is_causal=False)
    att = att.transpose(1, 2).contiguous().view(bsz, t_len, n_heads * head_dim)
    x = residual + attn.o_proj(att)
    x = x + layer.mlp(layer.post_attention_layernorm(x))
    return x, new_kv


def _load_pretrained_compat(model_cls: Any, model_name: str, *, dtype: Any, device: Any) -> Any:
    kwargs: dict[str, Any] = {"low_cpu_mem_usage": True, "dtype": dtype}
    if device.type == "cuda":
        kwargs["attn_implementation"] = "sdpa"
    try:
        model = model_cls.from_pretrained(model_name, **kwargs)
    except TypeError:
        kwargs.pop("dtype", None)
        kwargs["torch_dtype"] = dtype
        model = model_cls.from_pretrained(model_name, **kwargs)
    model = model.to(device)
    p0 = next(model.parameters())
    if device.type == "cuda" and p0.device.type != "cuda":
        raise RuntimeError(f"Expected CUDA placement, got {p0.device}")
    import torch

    vram_gb = torch.cuda.memory_allocated() / 1e9 if device.type == "cuda" else 0.0
    print(f"Model ready: device={p0.device} dtype={p0.dtype} vram_gb={vram_gb:.2f}", flush=True)
    return model


def _prepare_manifold_binary(src: Path) -> Path:
    dst = Path("/tmp/manifold")
    if src.resolve() != dst.resolve():
        shutil.copy2(src, dst)
    dst.chmod(0o755)
    return dst


class _ManifoldPool:
    """Parallel pool of persistent `manifold mask-server` + `manifold mcp` Wasmtime workers."""

    def __init__(self, binary: Path, *, n_mask: int = 8, n_exec: int = 8) -> None:
        self.binary = binary
        self.n_mask = max(1, n_mask)
        self.n_exec = max(1, n_exec)
        self._mask_procs: list[subprocess.Popen[str]] = []
        self._exec_procs: list[subprocess.Popen[str]] = []
        self._mask_q: queue.Queue[subprocess.Popen[str]] = queue.Queue()
        self._exec_q: queue.Queue[subprocess.Popen[str]] = queue.Queue()
        self._pool = concurrent.futures.ThreadPoolExecutor(
            max_workers=max(self.n_mask, self.n_exec)
        )
        env = {**os.environ, "RUST_LOG": "error"}
        for _ in range(self.n_mask):
            p = subprocess.Popen(
                [str(binary), "mask-server"],
                stdin=subprocess.PIPE,
                stdout=subprocess.PIPE,
                stderr=subprocess.DEVNULL,
                text=True,
                bufsize=1,
                env=env,
            )
            self._mask_procs.append(p)
            self._mask_q.put(p)
        for _ in range(self.n_exec):
            p = subprocess.Popen(
                [str(binary), "mcp"],
                stdin=subprocess.PIPE,
                stdout=subprocess.PIPE,
                stderr=subprocess.DEVNULL,
                text=True,
                bufsize=1,
                env=env,
            )
            self._init_mcp(p)
            self._exec_procs.append(p)
            self._exec_q.put(p)

    @staticmethod
    def _init_mcp(proc: subprocess.Popen[str]) -> None:
        assert proc.stdin is not None and proc.stdout is not None
        init_req = {
            "jsonrpc": "2.0",
            "id": 1,
            "method": "initialize",
            "params": {
                "protocolVersion": "2024-11-05",
                "capabilities": {},
                "clientInfo": {"name": "vc-grpo-pool", "version": "1.0.0"},
            },
        }
        proc.stdin.write(json.dumps(init_req, separators=(",", ":")) + "\n")
        proc.stdin.flush()
        proc.stdout.readline()
        proc.stdin.write(
            json.dumps({"jsonrpc": "2.0", "method": "notifications/initialized"}) + "\n"
        )
        proc.stdin.flush()

    def _query_mask_one(
        self, row: dict[str, Any], prefix_names: list[str], *, decode: bool
    ) -> tuple[list[int], dict[str, Any] | None]:
        proc = self._mask_q.get()
        try:
            assert proc.stdin is not None and proc.stdout is not None
            locs = list(row.get("locals") or [])
            has_mem = bool(row.get("has_memory")) or (row.get("memory_pages") is not None)
            helpers = list(row.get("helpers") or []) or None
            imports = list(row.get("imports") or []) or None
            req = {
                "mode": "typed_wasm",
                "param_types": list(row["param_types"]),
                "result_type": str(row["result_type"]),
                "num_locals": len(locs),
                "locals": locs,
                "allow_memory": has_mem,
                "max_body_tokens": 128,
                "max_control_depth": 6,
                "imports": _format_mask_imports(imports),
                "helpers": _format_mask_helpers(helpers),
                "prefix_names": prefix_names,
                "decode": decode,
            }
            proc.stdin.write(json.dumps(req, separators=(",", ":")) + "\n")
            proc.stdin.flush()
            line = proc.stdout.readline()
            if not line:
                return [], None
            resp = json.loads(line)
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
        finally:
            self._mask_q.put(proc)

    def query_masks_batch(
        self, items: list[tuple[dict[str, Any], list[str], bool]]
    ) -> list[tuple[list[int], dict[str, Any] | None]]:
        if not items:
            return []
        futs = [
            self._pool.submit(self._query_mask_one, row, pfx, decode=dec) for row, pfx, dec in items
        ]
        return [f.result() for f in futs]

    def _score_one_mod(
        self,
        mod: dict[str, Any] | None,
        cases: list[dict[str, Any]],
        tok_len: int,
        gold_len: int,
        *,
        fuel: int,
    ) -> tuple[float, bool]:
        if not isinstance(mod, dict) or not cases:
            return 0.0, False
        proc = self._exec_q.get()
        try:
            assert proc.stdin is not None and proc.stdout is not None
            has_imp = bool(mod.get("imports"))
            passed = 0
            for ci, c in enumerate(cases, start=10):
                payload: dict[str, Any] = {
                    "ir": mod,
                    "typed_args": c["args"],
                    "fuel": fuel,
                    "link_builtin": has_imp,
                    "trace": False,
                }
                if c.get("memory_hex") is not None:
                    payload["memory_hex"] = c["memory_hex"]
                exp_mem = c.get("expect_memory_hex")
                if exp_mem is not None:
                    payload["expect_memory_hex"] = exp_mem
                    payload["read_memory_len"] = max(8, len(str(exp_mem)) // 2)
                req = {
                    "jsonrpc": "2.0",
                    "id": ci,
                    "method": "tools/call",
                    "params": {"name": "manifold_run", "arguments": payload},
                }
                proc.stdin.write(json.dumps(req, separators=(",", ":")) + "\n")
                proc.stdin.flush()
                line = proc.stdout.readline()
                if not line:
                    break
                rpc_resp = json.loads(line)
                res_obj = rpc_resp.get("result") or {}
                if res_obj.get("isError"):
                    continue
                structured = res_obj.get("structuredContent")
                if not isinstance(structured, dict):
                    txt = (res_obj.get("content") or [{}])[0].get("text", "{}")
                    structured = json.loads(txt)
                got = structured.get("result_scalar")
                ok = bool(
                    structured.get("ok")
                    and isinstance(got, dict)
                    and _scalar_matches(got, c["expect"])
                    and (exp_mem is None or structured.get("matched_expect", False))
                )
                if ok:
                    passed += 1
            if passed == len(cases):
                bonus = 0.05 if tok_len <= gold_len else 0.0
                return 1.0 + bonus, True
            if passed > 0:
                return 0.25 * (passed / len(cases)), False
            return 0.0, False
        except Exception:
            return 0.0, False
        finally:
            self._exec_q.put(proc)

    def score_mods_batch(
        self,
        items: list[tuple[dict[str, Any] | None, list[dict[str, Any]], int, int]],
        *,
        fuel: int = 250_000,
    ) -> list[tuple[float, bool]]:
        if not items:
            return []
        futs = [
            self._pool.submit(self._score_one_mod, mod, cases, tl, gl, fuel=fuel)
            for mod, cases, tl, gl in items
        ]
        return [f.result() for f in futs]

    def close(self) -> None:
        self._pool.shutdown(wait=True)
        for p in self._mask_procs + self._exec_procs:
            if p.poll() is None:
                try:
                    if p.stdin is not None:
                        p.stdin.close()
                    p.wait(timeout=3)
                except Exception:
                    p.kill()


def _call_native_layer(layer: Any, x: Any, mask_4d: Any, pos_ids: Any, pos_emb: Any) -> Any:
    import inspect

    kwargs: dict[str, Any] = {"attention_mask": mask_4d, "position_ids": pos_ids}
    if "position_embeddings" in inspect.signature(layer.forward).parameters:
        kwargs["position_embeddings"] = pos_emb
    out = layer(x, **kwargs)
    return out[0] if isinstance(out, tuple) else out


def _run_self_test(manifold_bin: Path) -> None:
    import torch
    import torch.nn as nn
    import torch.nn.functional as F
    from safetensors.torch import save_file
    from transformers import Qwen2Config, Qwen2ForCausalLM, Qwen3Config, Qwen3ForCausalLM

    print("Running train_grpo_cloud_torch.py --self-test...", flush=True)
    torch.manual_seed(7)
    for name, cfg_cls, mdl_cls in (
        (
            "Qwen2",
            Qwen2Config,
            Qwen2ForCausalLM,
        ),
        (
            "Qwen3",
            Qwen3Config,
            Qwen3ForCausalLM,
        ),
    ):
        cfg = cfg_cls(
            vocab_size=256,
            hidden_size=128,
            intermediate_size=256,
            num_hidden_layers=2,
            num_attention_heads=4,
            num_key_value_heads=2,
            head_dim=32,
            max_position_embeddings=128,
        )
        m = mdl_cls(cfg).eval()
        inner = m.model
        layer = inner.layers[0]
        x = torch.randn(2, 6, 128)
        valid_k = torch.ones(2, 6, dtype=torch.bool)
        valid_k[0, :2] = False
        mask_4d = _build_left_pad_causal_mask(valid_k, x.dtype, torch)
        pos_ids = torch.arange(6).unsqueeze(0).expand(2, -1)
        cos, sin = _compute_rotary_embeddings(inner, x, pos_ids)

        with torch.no_grad():
            ref = _call_native_layer(layer, x, mask_4d, pos_ids, (cos, sin))
            par, _ = _run_upper_layer_kv(
                layer,
                x,
                cos=cos,
                sin=sin,
                attn_mask=mask_4d,
                n_heads=cfg.num_attention_heads,
                n_kv_heads=cfg.num_key_value_heads,
                head_dim=cfg.head_dim,
                past_kv=None,
                torch_mod=torch,
                f_mod=F,
            )
            diff_par = float((ref - par).abs().max().item())

            # KV step parity against full parallel pass on valid positions
            cos_p, sin_p = _compute_rotary_embeddings(inner, x[:, :4, :], pos_ids[:, :4])
            m4_p = _build_left_pad_causal_mask(valid_k[:, :4], x.dtype, torch)
            out_p, kv = _run_upper_layer_kv(
                layer,
                x[:, :4, :],
                cos=cos_p,
                sin=sin_p,
                attn_mask=m4_p,
                n_heads=cfg.num_attention_heads,
                n_kv_heads=cfg.num_key_value_heads,
                head_dim=cfg.head_dim,
                past_kv=None,
                torch_mod=torch,
                f_mod=F,
            )
            outs = [out_p]
            for step in (4, 5):
                c_s, s_s = _compute_rotary_embeddings(
                    inner, x[:, step : step + 1, :], pos_ids[:, step : step + 1]
                )
                dm = _build_decode_mask(valid_k[:, : step + 1], x.dtype, torch)
                os_, kv = _run_upper_layer_kv(
                    layer,
                    x[:, step : step + 1, :],
                    cos=c_s,
                    sin=s_s,
                    attn_mask=dm,
                    n_heads=cfg.num_attention_heads,
                    n_kv_heads=cfg.num_key_value_heads,
                    head_dim=cfg.head_dim,
                    past_kv=kv,
                    torch_mod=torch,
                    f_mod=F,
                )
                outs.append(os_)
            cat_kv = torch.cat(outs, dim=1)
            valid_diff = float(((par - cat_kv).abs() * valid_k.unsqueeze(-1).float()).max().item())
        print(
            f"  [{name}] native_parity_max_diff={diff_par:.2e} kv_parity_max_diff={valid_diff:.2e}",
            flush=True,
        )
        assert diff_par < 1e-3, f"{name} parallel mismatch: {diff_par}"
        assert valid_diff < 1e-3, f"{name} KV mismatch: {valid_diff}"

    # Verify full-vs-KV parity with silent latent <think> tokens (n_think=4)
    torch.manual_seed(19)
    q3_cfg = Qwen3Config(
        vocab_size=256,
        hidden_size=128,
        intermediate_size=256,
        num_hidden_layers=2,
        num_attention_heads=4,
        num_key_value_heads=2,
        head_dim=32,
        max_position_embeddings=128,
    )
    q3_m = Qwen3ForCausalLM(q3_cfg).eval()
    q3_in = q3_m.model
    n_think_test = 4
    h_p_t = torch.randn(2, 5, 128)
    s_e_t = torch.randn(2, 1, 128)
    t_e_t = torch.randn(1, n_think_test, 128).expand(2, -1, -1)
    w_e_t = torch.randn(2, 3, 128)
    vk_t = torch.ones(2, 5 + 1 + n_think_test + 3, dtype=torch.bool)
    vk_t[0, :2] = False
    x_full_t = torch.cat([h_p_t, s_e_t, t_e_t, w_e_t], dim=1)
    pos_full_t = torch.arange(x_full_t.shape[1]).unsqueeze(0).expand(2, -1)
    m4_full_t = _build_left_pad_causal_mask(vk_t, x_full_t.dtype, torch)
    with torch.no_grad():
        c_f, s_f = _compute_rotary_embeddings(q3_in, x_full_t, pos_full_t)
        h_f = x_full_t
        for li in range(2):
            h_f, _ = _run_upper_layer_kv(
                q3_in.layers[li],
                h_f,
                cos=c_f,
                sin=s_f,
                attn_mask=m4_full_t,
                n_heads=4,
                n_kv_heads=2,
                head_dim=32,
                past_kv=None,
                torch_mod=torch,
                f_mod=F,
            )
        ref_w = h_f[:, 5 + 1 + n_think_test :, :]

        pref_len = 5 + 1 + n_think_test + 1
        x_pre = torch.cat([h_p_t, s_e_t, t_e_t, w_e_t[:, :1, :]], dim=1)
        pos_pre = torch.arange(pref_len).unsqueeze(0).expand(2, -1)
        m4_pre = _build_left_pad_causal_mask(vk_t[:, :pref_len], x_pre.dtype, torch)
        c_p, s_p = _compute_rotary_embeddings(q3_in, x_pre, pos_pre)
        h_pre = x_pre
        kvs_t = []
        for li in range(2):
            h_pre, kv_t = _run_upper_layer_kv(
                q3_in.layers[li],
                h_pre,
                cos=c_p,
                sin=s_p,
                attn_mask=m4_pre,
                n_heads=4,
                n_kv_heads=2,
                head_dim=32,
                past_kv=None,
                torch_mod=torch,
                f_mod=F,
            )
            kvs_t.append(kv_t)
        step_outs = [h_pre[:, -1:, :]]
        for j in (1, 2):
            cur_p = pref_len + (j - 1)
            pos_s = torch.full((2, 1), cur_p, dtype=torch.long)
            xs = w_e_t[:, j : j + 1, :]
            cs, ss = _compute_rotary_embeddings(q3_in, xs, pos_s)
            dm = _build_decode_mask(vk_t[:, : cur_p + 1], xs.dtype, torch)
            nkvs = []
            for li in range(2):
                xs, kv_t = _run_upper_layer_kv(
                    q3_in.layers[li],
                    xs,
                    cos=cs,
                    sin=ss,
                    attn_mask=dm,
                    n_heads=4,
                    n_kv_heads=2,
                    head_dim=32,
                    past_kv=kvs_t[li],
                    torch_mod=torch,
                    f_mod=F,
                )
                nkvs.append(kv_t)
            kvs_t = nkvs
            step_outs.append(xs)
        kv_w = torch.cat(step_outs, dim=1)
        think_kv_diff = float((ref_w - kv_w).abs().max().item())
    print(f"  [Qwen3+think4] full_vs_kv_max_diff={think_kv_diff:.2e}", flush=True)
    assert think_kv_diff < 1e-5, f"think4 KV parity mismatch: {think_kv_diff}"

    # Verify MaskOracle + Wasmtime pool + finite GRPO/KL/SFT step + checkpoint save
    bin_use = _prepare_manifold_binary(manifold_bin)
    pool = _ManifoldPool(bin_use, n_mask=2, n_exec=2)
    try:
        sample_row = {
            "prompt": "add a and b",
            "param_types": ["i32", "i32"],
            "result_type": "i32",
            "locals": [],
            "has_memory": False,
            "helpers": [],
            "imports": [],
            "sig_id": 0,
            "ids": [
                TYPED_NAME_TO_ID[t] for t in ("local_get_0", "local_get_1", "i32_add", "return")
            ],
            "cases": [
                {
                    "args": [{"type": "i32", "value": 3}, {"type": "i32", "value": 4}],
                    "expect": {"type": "i32", "value": 7},
                },
                {
                    "args": [{"type": "i32", "value": -2}, {"type": "i32", "value": 5}],
                    "expect": {"type": "i32", "value": 3},
                },
            ],
        }
        v_ids, mod = pool.query_masks_batch(
            [(sample_row, ["local_get_0", "local_get_1", "i32_add", "return"], True)]
        )[0]
        assert isinstance(mod, dict), "MaskOracle failed to decode add"
        rew, ok = pool.score_mods_batch([(mod, sample_row["cases"], 4, 4)])[0]
        assert ok and rew > 1.0, f"Unexpected reward: {rew}, ok={ok}"
        print(
            f"  [manifold-pool] gold_reward={rew:.2f} ok={ok} (next_valid={len(v_ids)})", flush=True
        )
    finally:
        pool.close()

    # Quick synthetic gradient & checkpoint check
    lin = nn.Linear(16, TYPED_VOCAB_SIZE)
    opt = torch.optim.AdamW(lin.parameters(), lr=1e-3)
    h = torch.randn(4, 3, 16)
    logits = lin(h)
    valid_m = torch.zeros(4, 3, TYPED_VOCAB_SIZE, dtype=torch.bool)
    valid_m[..., :10] = True
    acts = torch.randint(0, 10, (4, 3))
    ml = logits.masked_fill(~valid_m, -1e9)
    lp = F.log_softmax(ml, dim=-1)
    ref_lp = lp.detach() - 0.01
    p = lp.exp()
    kl = (p * (lp - ref_lp)).sum(dim=-1).clamp_min(0.0).mean()
    adv = torch.tensor([1.0, -1.0, 0.5, -0.5]).unsqueeze(1)
    tok_lp = lp.gather(-1, acts.unsqueeze(-1)).squeeze(-1)
    loss = -(tok_lp * adv).mean() + 0.04 * kl
    opt.zero_grad()
    loss.backward()
    assert math.isfinite(float(loss.item()))
    opt.step()

    # Synthetic REINFORCE-K (RLOO + asymmetric Dual-Clip + TIS) stability check
    r_demo = [1.05, 1.0, 0.25, 0.0]
    k_demo = len(r_demo)
    mr_demo = sum(r_demo) / k_demo
    adv_rloo = [max(-3.0, min(3.0, (k_demo / (k_demo - 1.0)) * (r_i - mr_demo))) for r_i in r_demo]
    assert abs(sum(adv_rloo)) < 1e-6, f"RLOO advantages not zero-sum: {adv_rloo}"
    beh_lp = lp.detach() - 2.0  # force large ratio ~7.39 > tis_cap=2.0
    ratio_t = (lp - beh_lp).clamp(-4.0, 4.0).exp()
    rho_tis = ratio_t.clamp(max=2.0)
    adv_t = torch.tensor(adv_rloo).unsqueeze(1)
    obj1_t = rho_tis * adv_t
    obj2_t = ratio_t.clamp(0.8, 1.28) * adv_t
    rk_loss = -torch.minimum(obj1_t, obj2_t).mean() + 0.06 * kl
    opt.zero_grad()
    rk_loss.backward()
    assert math.isfinite(float(rk_loss.item())), f"Non-finite REINFORCE-K loss: {rk_loss.item()}"
    opt.step()
    print(
        f"  [reinforce-k] rloo_sum={sum(adv_rloo):.2e} loss={float(rk_loss.item()):.4f}", flush=True
    )

    out_tmp = Path("/tmp/vc_grpo_selftest.safetensors")
    save_file(
        {
            "wasm_emb.weight": torch.zeros(TYPED_VOCAB_SIZE, 16, dtype=torch.float16),
            "sig_emb.weight": torch.zeros(MAX_SIGS, 16, dtype=torch.float16),
            "wasm_head.weight": torch.zeros(TYPED_VOCAB_SIZE, 16, dtype=torch.float16),
            "wasm_head.bias": torch.zeros(TYPED_VOCAB_SIZE, dtype=torch.float16),
            "emb_scale": torch.ones(1, dtype=torch.float32),
        },
        str(out_tmp),
        metadata={
            "arch": "qwen25_native_wasm_head_v1",
            "backbone_family": "qwen3",
            "source_model": "Qwen/Qwen3-14B",
            "d_model": "16",
            "layer_split": "1",
            "n_layers": "2",
            "vocab_size": str(TYPED_VOCAB_SIZE),
            "max_sigs": str(MAX_SIGS),
            "lora_rank": "8",
            "lora_alpha": "16.0",
            "lora_targets": ",".join(ALL_TARGETS),
        },
    )
    print(
        f"  [grad+ckpt] loss={float(loss.item()):.4f} saved={out_tmp.stat().st_size}B", flush=True
    )
    out_tmp.unlink(missing_ok=True)
    print("SELF-TEST PASSED!", flush=True)


def _train_grpo(args: argparse.Namespace) -> None:
    import torch
    import torch.nn as nn
    import torch.nn.functional as F
    from safetensors import safe_open
    from safetensors.torch import save_file
    from transformers import AutoModelForCausalLM, AutoTokenizer

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    dtype = torch.bfloat16 if device.type == "cuda" else torch.float32
    source_model_label = args.source_model_name or str(args.backbone)

    manifold_bin = _prepare_manifold_binary(args.manifold_bin)
    print(f"Using manifold binary: {manifold_bin}", flush=True)

    # 1. Load init checkpoint metadata & tensors
    with safe_open(str(args.init_ckpt), framework="pt", device="cpu") as sf:
        init_meta = dict(sf.metadata() or {})
        init_tensors = {k: sf.get_tensor(k) for k in sf.keys()}  # noqa: SIM118
    lora_rank = int(init_meta.get("lora_rank", 32))
    lora_alpha = float(init_meta.get("lora_alpha", 64.0))
    target_names = tuple(
        p.strip()
        for p in str(init_meta.get("lora_targets", ",".join(ATTN_TARGETS))).split(",")
        if p.strip()
    )
    layer_split = int(init_meta.get("layer_split", 32))
    n_think = int(init_meta.get("num_think_tokens", args.num_think_tokens))
    cond_mode = str(init_meta.get("prompt_conditioning", args.prompt_conditioning))
    eff_max_prompt_len = int(init_meta.get("max_prompt_len", args.max_prompt_len))
    if args.max_prompt_len > eff_max_prompt_len:
        eff_max_prompt_len = args.max_prompt_len
    p_buckets = (
        (24, 48, eff_max_prompt_len) if eff_max_prompt_len > 64 else (24, 40, eff_max_prompt_len)
    )

    # 2. Load datasets
    rng = random.Random(args.seed)
    rl_train = _load_jsonl(args.rl_train, args.max_seq_len, require_cases=True)
    rl_val = _load_jsonl(args.rl_val, args.max_seq_len, require_cases=True)
    sft_val = _load_jsonl(args.sft_val, args.max_seq_len)
    sft_train_all = _load_jsonl(args.sft_train, args.max_seq_len)
    rng.shuffle(sft_train_all)
    sft_retain = sft_train_all[: args.sft_retain_size]
    if not rl_train or not rl_val:
        raise RuntimeError(f"Empty RL dataset: train={len(rl_train)} val={len(rl_val)}")
    for grp in (rl_train, rl_val, sft_retain, sft_val):
        for r in grp:
            r["_cond_prompt"] = _format_row_prompt(r, cond_mode)

    # Optional async 4-bit serving replay buffer for REINFORCE-K (`2612.27713`)
    async_groups: list[dict[str, Any]] = []
    if args.async_replay_jsonl is not None and args.async_replay_jsonl.is_file():
        with args.async_replay_jsonl.open("r", encoding="utf-8") as afh:
            for line in afh:
                s = line.strip()
                if not s:
                    continue
                g_obj = json.loads(s)
                raw_trajs = g_obj.get("trajectories") or []
                clean_trajs = [
                    tr
                    for tr in raw_trajs
                    if tr.get("token_ids")
                    and tr.get("behavior_logps")
                    and len(tr["token_ids"]) == len(tr["behavior_logps"])
                ]
                if len(clean_trajs) < 2:
                    continue
                rs = [float(tr.get("reward", 0.0)) for tr in clean_trajs]
                if (max(rs) - min(rs)) <= 1e-4:
                    continue
                g_obj["trajectories"] = clean_trajs
                g_obj["_cond_prompt"] = _format_row_prompt(g_obj, cond_mode)
                async_groups.append(g_obj)
    print(
        f"Loaded datasets: rl_train={len(rl_train)} rl_val={len(rl_val)} "
        f"sft_retain={len(sft_retain)} sft_val={len(sft_val)} async_mixed={len(async_groups)} | "
        f"algo={args.algo} cond={cond_mode} max_p={eff_max_prompt_len} think={n_think}",
        flush=True,
    )

    # 3. Load backbone & cache frozen H_{layer_split} in CPU RAM (`bf16`)
    print(f"Loading {args.backbone} ({source_model_label}) on {device} ({dtype})...", flush=True)
    tok = AutoTokenizer.from_pretrained(args.backbone, trust_remote_code=False)
    if tok.pad_token_id is None:
        tok.pad_token_id = tok.eos_token_id
    base = _load_pretrained_compat(AutoModelForCausalLM, args.backbone, dtype=dtype, device=device)
    base.eval()
    for p in base.parameters():
        p.requires_grad_(False)

    cfg = base.config
    d_model = int(cfg.hidden_size)
    n_layers = int(cfg.num_hidden_layers)
    n_heads = int(cfg.num_attention_heads)
    n_kv_heads = int(cfg.num_key_value_heads)
    head_dim = int(getattr(cfg, "head_dim", d_model // n_heads))
    model_inner = base.model
    layers = model_inner.layers
    final_norm = model_inner.norm
    fam = _detect_backbone_family(
        f"{source_model_label}:{args.backbone}:{getattr(cfg, 'model_type', '')}"
    )

    all_prompts = sorted(
        {str(r["_cond_prompt"]) for r in rl_train}
        | {str(r["_cond_prompt"]) for r in rl_val}
        | {str(r["_cond_prompt"]) for r in sft_retain}
        | {str(r["_cond_prompt"]) for r in sft_val}
        | {str(r["_cond_prompt"]) for r in async_groups}
    )
    print(f"Extracting frozen H_{layer_split} for {len(all_prompts)} unique prompts...", flush=True)
    t_ext = time.perf_counter()
    pad_id = int(tok.pad_token_id)

    def _enc_p(p: str) -> list[int]:
        raw = tok.encode(p, add_special_tokens=False)
        ids = raw[:eff_max_prompt_len] if cond_mode != "none" else raw[-eff_max_prompt_len:]
        return ids or [pad_id]

    enc_all = [_enc_p(p) for p in all_prompts]
    order_idx = sorted(range(len(all_prompts)), key=lambda i: len(enc_all[i]))
    h_map: dict[str, torch.Tensor] = {}
    ebsz = max(1, args.extract_batch_size)
    with torch.no_grad():
        for s in range(0, len(order_idx), ebsz):
            chunk = order_idx[s : s + ebsz]
            max_p = max(len(enc_all[i]) for i in chunk)
            p_arr = torch.full((len(chunk), max_p), pad_id, dtype=torch.long, device=device)
            valid_k = torch.zeros((len(chunk), max_p), dtype=torch.bool, device=device)
            for bi, idx in enumerate(chunk):
                ids = enc_all[idx]
                p_arr[bi, : len(ids)] = torch.tensor(ids, dtype=torch.long, device=device)
                valid_k[bi, : len(ids)] = True
            h = model_inner.embed_tokens(p_arr)
            pos_p = torch.arange(max_p, device=device).unsqueeze(0).expand(len(chunk), -1)
            cos_p, sin_p = _compute_rotary_embeddings(model_inner, h, pos_p)
            m4 = _build_left_pad_causal_mask(valid_k, h.dtype, torch)
            for li in range(layer_split):
                h, _ = _run_upper_layer_kv(
                    layers[li],
                    h,
                    cos=cos_p,
                    sin=sin_p,
                    attn_mask=m4,
                    n_heads=n_heads,
                    n_kv_heads=n_kv_heads,
                    head_dim=head_dim,
                    past_kv=None,
                    torch_mod=torch,
                    f_mod=F,
                )
            h_cpu = h.detach().to(dtype).cpu()
            for bi, idx in enumerate(chunk):
                h_map[all_prompts[idx]] = h_cpu[bi, : len(enc_all[idx])].contiguous()
            if s > 0 and (s // ebsz) % 40 == 0:
                print(
                    f"  [extract H_{layer_split}] {s}/{len(order_idx)} ({time.perf_counter() - t_ext:.1f}s)",
                    flush=True,
                )
    sample_prompts = all_prompts[: min(128, len(all_prompts))]
    sample_rms = float(
        sum(float(h_map[p].float().pow(2).mean().sqrt().item()) for p in sample_prompts)
        / max(len(sample_prompts), 1)
    )
    print(
        f"Cached H_{layer_split} in {time.perf_counter() - t_ext:.1f}s (RMS={sample_rms:.3f})",
        flush=True,
    )

    # Free lower layers & embed_tokens
    model_inner.embed_tokens = nn.Identity()
    for li in range(layer_split):
        layers[li] = nn.Identity()
    if device.type == "cuda":
        torch.cuda.empty_cache()

    # 4. Attach LoRA & load warm-start checkpoint
    class _LoraProj(nn.Module):
        def __init__(self, base_linear: nn.Linear, rank: int, alpha: float) -> None:
            super().__init__()
            self.base = base_linear
            self.scale = alpha / float(rank)
            self.a = nn.Parameter(
                torch.zeros(rank, base_linear.in_features, device=device, dtype=torch.float32)
            )
            self.b = nn.Parameter(
                torch.zeros(base_linear.out_features, rank, device=device, dtype=torch.float32)
            )

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            y = self.base(x)
            dx = F.linear(F.linear(x, self.a.to(x.dtype)), self.b.to(x.dtype)) * self.scale
            return y + dx.to(y.dtype)

    lora_modules: dict[str, _LoraProj] = {}
    for li in range(layer_split, n_layers):
        attn = layers[li].self_attn
        for pname in ATTN_TARGETS:
            if pname in target_names and hasattr(attn, pname):
                wrapped = _LoraProj(getattr(attn, pname), lora_rank, lora_alpha)
                setattr(attn, pname, wrapped)
                lora_modules[f"layers.{li}.self_attn.{pname}"] = wrapped
        mlp = getattr(layers[li], "mlp", None)
        if mlp is not None:
            for pname in MLP_TARGETS:
                if pname in target_names and hasattr(mlp, pname):
                    wrapped = _LoraProj(getattr(mlp, pname), lora_rank, lora_alpha)
                    setattr(mlp, pname, wrapped)
                    lora_modules[f"layers.{li}.mlp.{pname}"] = wrapped

    head_mod = nn.ModuleDict(
        {
            "wasm_emb": nn.Embedding(TYPED_VOCAB_SIZE, d_model, device=device, dtype=torch.float32),
            "sig_emb": nn.Embedding(MAX_SIGS, d_model, device=device, dtype=torch.float32),
            "wasm_head": nn.Linear(d_model, TYPED_VOCAB_SIZE, device=device, dtype=torch.float32),
        }
    )
    head_mod["wasm_emb"].weight.data.copy_(init_tensors["wasm_emb.weight"].float().to(device))
    head_mod["sig_emb"].weight.data.copy_(init_tensors["sig_emb.weight"].float().to(device))
    head_mod["wasm_head"].weight.data.copy_(init_tensors["wasm_head.weight"].float().to(device))
    head_mod["wasm_head"].bias.data.copy_(init_tensors["wasm_head.bias"].float().to(device))
    emb_scale = nn.Parameter(init_tensors["emb_scale"].float().reshape(1).to(device))
    think_emb: nn.Parameter | None = None
    if n_think > 0:
        if "think_emb.weight" not in init_tensors:
            raise RuntimeError(
                f"init_ckpt declares num_think_tokens={n_think} but lacks 'think_emb.weight'"
            )
        think_emb = nn.Parameter(init_tensors["think_emb.weight"].float().to(device))
    for name, lm in lora_modules.items():
        lm.a.data.copy_(init_tensors[f"{name}.lora_a"].float().to(device))
        lm.b.data.copy_(init_tensors[f"{name}.lora_b"].float().to(device))

    train_params = [*list(head_mod.parameters()), emb_scale]
    if think_emb is not None:
        train_params.append(think_emb)
    for lm in lora_modules.values():
        train_params.extend([lm.a, lm.b])
    # Snapshot frozen SFT reference weights ONLY (~108 MB in VRAM!).
    # Optional `--ref-ckpt` lets policy start from an expanded checkpoint (e.g., ReST-EM v18)
    # while anchoring analytical KL to a peak-greedy reference (e.g., v17 SFT).
    if args.ref_ckpt is not None:
        with safe_open(str(args.ref_ckpt), framework="pt", device="cpu") as sf_ref:
            ref_tensors = {k: sf_ref.get_tensor(k) for k in sf_ref.keys()}  # noqa: SIM118
        ref_state = [
            ref_tensors["wasm_emb.weight"].float().to(device),
            ref_tensors["sig_emb.weight"].float().to(device),
            ref_tensors["wasm_head.weight"].float().to(device),
            ref_tensors["wasm_head.bias"].float().to(device),
            ref_tensors["emb_scale"].float().reshape(1).to(device),
        ]
        if think_emb is not None:
            ref_state.append(ref_tensors["think_emb.weight"].float().to(device))
        for name in lora_modules:
            ref_state.append(ref_tensors[f"{name}.lora_a"].float().to(device))
            ref_state.append(ref_tensors[f"{name}.lora_b"].float().to(device))
        if len(ref_state) != len(train_params):
            raise RuntimeError(
                f"ref_ckpt param count mismatch: {len(ref_state)} vs {len(train_params)}"
            )
        for rp, tp in zip(ref_state, train_params, strict=True):
            if rp.shape != tp.shape:
                raise RuntimeError(
                    f"ref_ckpt shape mismatch: {tuple(rp.shape)} vs {tuple(tp.shape)}"
                )
        ref_label = args.ref_ckpt.name
    else:
        ref_state = [p.detach().clone() for p in train_params]
        ref_label = args.init_ckpt.name
    n_trainable = sum(p.numel() for p in train_params)
    print(
        f"Warm-started {fam} from {args.init_ckpt.name} (ref_kl={ref_label}, "
        f"split={layer_split}/{n_layers}, rank={lora_rank}, targets={list(target_names)}, "
        f"think={n_think}, cond={cond_mode}, trainable={n_trainable:,} params, "
        f"emb_scale={float(emb_scale.item()):.3f})",
        flush=True,
    )

    def _pack_prompt_prefix(rows: list[dict[str, Any]]) -> tuple[Any, Any, Any, Any]:
        bsz = len(rows)
        seqs = [h_map[str(r["_cond_prompt"])] for r in rows]
        p_len = _bucket_up(max(int(s.shape[0]) for s in seqs), p_buckets)
        h_p = torch.zeros((bsz, p_len, d_model), dtype=dtype)
        valid_p = torch.zeros((bsz, p_len), dtype=torch.bool)
        sigs = torch.zeros((bsz,), dtype=torch.long)
        for i, (r, s) in enumerate(zip(rows, seqs, strict=True)):
            pl = int(s.shape[0])
            h_p[i, p_len - pl :, :] = s.to(dtype)
            valid_p[i, p_len - pl :] = True
            sigs[i] = int(r["sig_id"])
        return (
            h_p.to(device, non_blocking=True),
            valid_p.to(device, non_blocking=True),
            sigs.to(device, non_blocking=True),
            p_len,
        )

    def _pack_sft_batch(rows: list[dict[str, Any]]) -> tuple[Any, Any, Any, Any, Any, Any, Any]:
        h_p, valid_p, sigs, p_len = _pack_prompt_prefix(rows)
        bsz = len(rows)
        w_len = _bucket_up(
            max(min(len(r["ids"]), args.max_seq_len) for r in rows), (24, 48, 80, args.max_seq_len)
        )
        w_inp = torch.full((bsz, w_len), TYPED_BOS_ID, dtype=torch.long)
        w_tgt = torch.zeros((bsz, w_len), dtype=torch.long)
        w_mask = torch.zeros((bsz, w_len), dtype=torch.float32)
        for i, r in enumerate(rows):
            ids = [int(x) for x in r["ids"][:w_len]]
            ln = len(ids)
            w_tgt[i, :ln] = torch.tensor(ids, dtype=torch.long)
            w_mask[i, :ln] = 1.0
            if ln > 1:
                w_inp[i, 1:ln] = torch.tensor(ids[:-1], dtype=torch.long)
        t_tot = p_len + 1 + n_think + w_len
        valid_k = torch.ones((bsz, t_tot), dtype=torch.bool, device=device)
        valid_k[:, :p_len] = valid_p
        m4 = _build_left_pad_causal_mask(valid_k, dtype, torch)
        return (
            h_p,
            valid_p,
            m4,
            sigs,
            w_inp.to(device, non_blocking=True),
            w_tgt.to(device, non_blocking=True),
            w_mask.to(device, non_blocking=True),
        )

    def _forward_upper_full(h_p: Any, mask_4d: Any, sigs: Any, w_inp: Any) -> Any:
        bsz, p_len, _ = h_p.shape
        s_e = (head_mod["sig_emb"](sigs).unsqueeze(1) * emb_scale).to(dtype)
        w_e = (head_mod["wasm_emb"](w_inp) * emb_scale).to(dtype)
        if think_emb is not None:
            t_e = (think_emb.unsqueeze(0).expand(bsz, -1, -1) * emb_scale).to(dtype)
            x = torch.cat([h_p, s_e, t_e, w_e], dim=1)
        else:
            x = torch.cat([h_p, s_e, w_e], dim=1)
        pos_all = torch.arange(x.shape[1], device=device).unsqueeze(0).expand(bsz, -1)
        cos_all, sin_all = _compute_rotary_embeddings(model_inner, x, pos_all)
        for li in range(layer_split, n_layers):
            x, _ = _run_upper_layer_kv(
                layers[li],
                x,
                cos=cos_all,
                sin=sin_all,
                attn_mask=mask_4d,
                n_heads=n_heads,
                n_kv_heads=n_kv_heads,
                head_dim=head_dim,
                past_kv=None,
                torch_mod=torch,
                f_mod=F,
            )
        return head_mod["wasm_head"](final_norm(x[:, p_len + 1 + n_think :, :]).float())

    def _eval_sft_val() -> tuple[float, float]:
        hits = 0
        tot = 0
        nll_sum = 0.0
        ordered_v = sorted(
            sft_val, key=lambda r: (len(r["ids"]), int(h_map[str(r["_cond_prompt"])].shape[0]))
        )
        with torch.no_grad():
            for s in range(0, len(ordered_v), 32):
                h_p, _vp, m4, sigs, wi, wt, wm = _pack_sft_batch(ordered_v[s : s + 32])
                logits = _forward_upper_full(h_p, m4, sigs, wi)
                ce = F.cross_entropy(
                    logits.reshape(-1, TYPED_VOCAB_SIZE), wt.reshape(-1), reduction="none"
                ).reshape(wt.shape)
                nll_sum += float((ce * wm).sum().item())
                mb = wm > 0.5
                hits += int(((logits.argmax(dim=-1) == wt) & mb).sum().item())
                tot += int(mb.sum().item())
        return round(hits / max(tot, 1), 4), round(nll_sum / max(tot, 1), 4)

    pool = _ManifoldPool(manifold_bin, n_mask=args.num_workers, n_exec=args.num_workers)

    def _rollout_wave(
        rows: list[dict[str, Any]],
        *,
        group_size: int,
        temp: float,
        greedy_first: bool,
        fail_tries: list[dict[tuple[int, ...], dict[int, int]]] | None = None,
        flex_alpha: float = 0.0,
    ) -> tuple[list[list[int]], list[list[list[int]]], list[list[float]], list[float], list[bool]]:
        """Single-wave batched KV-cached masked rollout returning `(seqs, valid_hist, old_lps, rewards, passed)`."""
        expanded = [r for r in rows for _ in range(group_size)]
        total_b = len(expanded)
        h_p, valid_p, sigs, p_len = _pack_prompt_prefix(expanded)
        s_e = (head_mod["sig_emb"](sigs).unsqueeze(1) * emb_scale).to(dtype)
        bos_in = torch.full((total_b, 1), TYPED_BOS_ID, dtype=torch.long, device=device)
        w_e = (head_mod["wasm_emb"](bos_in) * emb_scale).to(dtype)
        if think_emb is not None:
            t_e = (think_emb.unsqueeze(0).expand(total_b, -1, -1) * emb_scale).to(dtype)
            x = torch.cat([h_p, s_e, t_e, w_e], dim=1)
        else:
            x = torch.cat([h_p, s_e, w_e], dim=1)
        pref_len = p_len + 2 + n_think
        valid_k = torch.ones((total_b, pref_len), dtype=torch.bool, device=device)
        valid_k[:, :p_len] = valid_p
        m4 = _build_left_pad_causal_mask(valid_k, dtype, torch)
        pos_all = torch.arange(pref_len, device=device).unsqueeze(0).expand(total_b, -1)

        with torch.no_grad():
            cos_p, sin_p = _compute_rotary_embeddings(model_inner, x, pos_all)
            kv_list: list[tuple[Any, Any]] = []
            for li in range(layer_split, n_layers):
                x, kv = _run_upper_layer_kv(
                    layers[li],
                    x,
                    cos=cos_p,
                    sin=sin_p,
                    attn_mask=m4,
                    n_heads=n_heads,
                    n_kv_heads=n_kv_heads,
                    head_dim=head_dim,
                    past_kv=None,
                    torch_mod=torch,
                    f_mod=F,
                )
                kv_list.append(kv)
            cur_logits = head_mod["wasm_head"](final_norm(x[:, -1, :]).float())

        seqs: list[list[int]] = [[] for _ in range(total_b)]
        names_list: list[list[str]] = [[] for _ in range(total_b)]
        valid_hist: list[list[list[int]]] = [[] for _ in range(total_b)]
        old_lps: list[list[float]] = [[] for _ in range(total_b)]
        active: list[int] = list(range(total_b))
        cur_pos = pref_len
        cur_valid_k = valid_k

        for step_t in range(args.max_gen_len):
            if not active:
                break
            mask_res = pool.query_masks_batch([(expanded[i], names_list[i], False) for i in active])
            next_active: list[int] = []
            step_toks: list[int] = []
            for loc_idx, bi in enumerate(active):
                v_ids = mask_res[loc_idx][0]
                if not v_ids:
                    continue
                valid_hist[bi].append(v_ids)
                row_l = cur_logits[loc_idx]
                vals_raw = row_l[v_ids]
                # Record exact unmodified policy log-probs for clipped importance weighting
                base_lp_all = F.log_softmax(vals_raw, dim=0)
                vals_sample = vals_raw
                if fail_tries is not None and flex_alpha > 0.0:
                    p_trie = fail_tries[bi // group_size]
                    p_cnts = p_trie.get(tuple(seqs[bi]))
                    if p_cnts:
                        pen = torch.tensor(
                            [
                                flex_alpha * (1.0 + 0.5 * (p_cnts[v] - 1)) if v in p_cnts else 0.0
                                for v in v_ids
                            ],
                            dtype=vals_raw.dtype,
                            device=vals_raw.device,
                        )
                        vals_sample = vals_raw - pen
                use_greedy = greedy_first and (bi % group_size == 0)
                if use_greedy or temp <= 0.0 or len(v_ids) == 1:
                    pick_idx = int(torch.argmax(vals_sample).item())
                else:
                    probs = F.softmax(vals_sample / temp, dim=0)
                    pick_idx = int(torch.multinomial(probs, 1).item())
                pick = v_ids[pick_idx]
                seqs[bi].append(pick)
                old_lps[bi].append(float(base_lp_all[pick_idx].item()))
                tname = TYPED_VOCAB_NAMES[pick]
                names_list[bi].append(tname)
                if tname != "return":
                    next_active.append(loc_idx)
                    step_toks.append(pick)
            if not next_active or step_t + 1 >= args.max_gen_len:
                break
            keep_t = torch.tensor(next_active, dtype=torch.long, device=device)
            active = [active[j] for j in next_active]
            tok_t = torch.tensor(step_toks, dtype=torch.long, device=device).unsqueeze(1)
            cur_valid_k = torch.cat(
                [
                    cur_valid_k[keep_t],
                    torch.ones((len(active), 1), dtype=torch.bool, device=device),
                ],
                dim=1,
            )
            dm = _build_decode_mask(cur_valid_k, dtype, torch)
            pos_s = torch.full((len(active), 1), cur_pos, dtype=torch.long, device=device)
            with torch.no_grad():
                xs = (head_mod["wasm_emb"](tok_t) * emb_scale).to(dtype)
                cs, ss = _compute_rotary_embeddings(model_inner, xs, pos_s)
                new_kv: list[tuple[Any, Any]] = []
                for li_idx, li in enumerate(range(layer_split, n_layers)):
                    pk, pv = kv_list[li_idx]
                    xs, kv = _run_upper_layer_kv(
                        layers[li],
                        xs,
                        cos=cs,
                        sin=ss,
                        attn_mask=dm,
                        n_heads=n_heads,
                        n_kv_heads=n_kv_heads,
                        head_dim=head_dim,
                        past_kv=(pk[keep_t], pv[keep_t]),
                        torch_mod=torch,
                        f_mod=F,
                    )
                    new_kv.append(kv)
                kv_list = new_kv
                cur_logits = head_mod["wasm_head"](final_norm(xs[:, 0, :]).float())
            cur_pos += 1

        # Decode completed sequences & verify in parallel with Wasmtime
        dec_reqs = [
            (expanded[i], names_list[i], bool(names_list[i] and names_list[i][-1] == "return"))
            for i in range(total_b)
        ]
        dec_res = pool.query_masks_batch(dec_reqs)
        score_reqs = [
            (
                dec_res[i][1],
                expanded[i]["cases"],
                len(seqs[i]),
                len(expanded[i].get("ids") or []) or 32,
            )
            for i in range(total_b)
        ]
        scored = pool.score_mods_batch(score_reqs, fuel=250_000)
        rewards: list[float] = []
        passed: list[bool] = []
        for i, (rew, ok) in enumerate(scored):
            terminated = bool(names_list[i] and names_list[i][-1] == "return")
            if not terminated and args.spiral_penalty > 0.0:
                rewards.append(-args.spiral_penalty)
                passed.append(False)
            else:
                rewards.append(float(rew))
                passed.append(bool(ok))
        return seqs, valid_hist, old_lps, rewards, passed

    def _rollout_batch(
        rows: list[dict[str, Any]],
        *,
        group_size: int,
        temp: float,
        greedy_first: bool,
        flex_alpha: float = 0.0,
    ) -> tuple[list[list[int]], list[list[list[int]]], list[list[float]], list[float], list[bool]]:
        """2-wave FLEx-contrasted rollout when `flex_alpha > 0` and `group_size >= 4`, else single-wave."""
        if flex_alpha <= 0.0 or group_size < 4 or temp <= 0.0:
            return _rollout_wave(rows, group_size=group_size, temp=temp, greedy_first=greedy_first)
        g1 = group_size // 2
        g2 = group_size - g1
        s1, vh1, lp1, r1, ok1 = _rollout_wave(
            rows, group_size=g1, temp=temp, greedy_first=greedy_first
        )
        # Build per-prompt failure trie from failed Wave-1 trajectories
        tries: list[dict[tuple[int, ...], dict[int, int]]] = [{} for _ in rows]
        for gi in range(len(rows)):
            tr = tries[gi]
            for j in range(g1):
                idx = gi * g1 + j
                if not ok1[idx]:
                    sq = s1[idx]
                    for st, tid in enumerate(sq):
                        pref = tuple(sq[:st])
                        d = tr.setdefault(pref, {})
                        d[tid] = d.get(tid, 0) + 1
        s2, vh2, lp2, r2, ok2 = _rollout_wave(
            rows,
            group_size=g2,
            temp=min(0.95, temp * 1.15),
            greedy_first=False,
            fail_tries=tries,
            flex_alpha=flex_alpha,
        )
        # Interleave wave 1 and wave 2 per prompt so [gi*G .. (gi+1)*G] stays contiguous
        seqs_out: list[list[int]] = []
        vh_out: list[list[list[int]]] = []
        lp_out: list[list[float]] = []
        r_out: list[float] = []
        ok_out: list[bool] = []
        for gi in range(len(rows)):
            a1, b1 = gi * g1, (gi + 1) * g1
            a2, b2 = gi * g2, (gi + 1) * g2
            seqs_out.extend(s1[a1:b1])
            seqs_out.extend(s2[a2:b2])
            vh_out.extend(vh1[a1:b1])
            vh_out.extend(vh2[a2:b2])
            lp_out.extend(lp1[a1:b1])
            lp_out.extend(lp2[a2:b2])
            r_out.extend(r1[a1:b1])
            r_out.extend(r2[a2:b2])
            ok_out.extend(ok1[a1:b1])
            ok_out.extend(ok2[a2:b2])
        return seqs_out, vh_out, lp_out, r_out, ok_out

    def _eval_rl_val() -> float:
        hits = 0
        for s in range(0, len(rl_val), 32):
            chunk = rl_val[s : s + 32]
            _seqs, _vh, _olp, _rew, ok_list = _rollout_batch(
                chunk, group_size=1, temp=0.0, greedy_first=True
            )
            hits += sum(1 for x in ok_list if x)
        return round(hits / max(len(rl_val), 1), 4)

    def _save_ckpt(path: Path) -> None:
        tensors: dict[str, torch.Tensor] = {
            "wasm_emb.weight": head_mod["wasm_emb"].weight.detach().to(torch.float16).cpu(),
            "sig_emb.weight": head_mod["sig_emb"].weight.detach().to(torch.float16).cpu(),
            "wasm_head.weight": head_mod["wasm_head"].weight.detach().to(torch.float16).cpu(),
            "wasm_head.bias": head_mod["wasm_head"].bias.detach().to(torch.float16).cpu(),
            "emb_scale": emb_scale.detach().to(torch.float32).cpu().reshape(1),
        }
        if think_emb is not None:
            tensors["think_emb.weight"] = think_emb.detach().to(torch.float16).cpu()
        for name, lm in lora_modules.items():
            tensors[f"{name}.lora_a"] = lm.a.detach().to(torch.float16).cpu()
            tensors[f"{name}.lora_b"] = lm.b.detach().to(torch.float16).cpu()
        metadata = {
            "arch": "qwen25_native_wasm_head_v1",
            "backbone_family": fam,
            "source_model": source_model_label,
            "d_model": str(d_model),
            "layer_split": str(layer_split),
            "n_layers": str(n_layers),
            "vocab_size": str(TYPED_VOCAB_SIZE),
            "max_sigs": str(MAX_SIGS),
            "lora_rank": str(lora_rank),
            "lora_alpha": str(lora_alpha),
            "lora_targets": ",".join(target_names),
            "num_think_tokens": str(n_think),
            "prompt_conditioning": cond_mode,
            "max_prompt_len": str(eff_max_prompt_len),
        }
        path.parent.mkdir(parents=True, exist_ok=True)
        save_file(tensors, str(path), metadata=metadata)

    opt = torch.optim.AdamW(train_params, lr=args.lr, weight_decay=0.01)
    warmup = max(5, int(args.steps * 0.05))

    def _lr_mult(step: int) -> float:
        if step < warmup:
            return 0.1 + 0.9 * (step / warmup)
        prog = (step - warmup) / max(1, args.steps - warmup)
        return 0.1 + 0.9 * 0.5 * (1.0 + math.cos(math.pi * min(1.0, prog)))

    sched = torch.optim.lr_scheduler.LambdaLR(opt, _lr_mult)
    t0 = time.perf_counter()
    history: list[dict[str, Any]] = []

    try:
        # Step-0 baseline eval
        base_val_tok, base_val_nll = _eval_sft_val()
        base_pass = _eval_rl_val()
        best_pass = base_pass
        best_nll = base_val_nll
        best_step = 0
        print(
            f"[eval step=000] rl_val_pass={base_pass:.4f} ({round(base_pass * len(rl_val))}/{len(rl_val)}) "
            f"sft_val_tok={base_val_tok:.4f} sft_val_nll={base_val_nll:.4f} ({time.perf_counter() - t0:.1f}s)",
            flush=True,
        )
        history.append(
            {
                "step": 0,
                "rl_val_pass": base_pass,
                "sft_val_tok": base_val_tok,
                "sft_val_nll": base_val_nll,
                "is_best": True,
                "elapsed_s": round(time.perf_counter() - t0, 1),
            }
        )
        _save_ckpt(args.out_ckpt)

        frontier_stats: dict[str, Any] = {"enabled": False}
        if args.frontier_filter or args.frontier_only:
            t_ff = time.perf_counter()
            g_f = args.group_size
            frontier_rows: list[dict[str, Any]] = []
            zero_all: list[dict[str, Any]] = []
            sat_all: list[dict[str, Any]] = []
            export_traces: list[dict[str, Any]] = []
            for s in range(0, len(rl_train), 16):
                chunk = rl_train[s : s + 16]
                sq_l, _vh, _olp, _rw, ok_l = _rollout_batch(
                    chunk,
                    group_size=g_f,
                    temp=args.temperature,
                    greedy_first=True,
                    flex_alpha=args.flex_alpha,
                )
                for gi, row in enumerate(chunk):
                    p_cnt = sum(1 for x in ok_l[gi * g_f : (gi + 1) * g_f] if x)
                    if p_cnt > args.frontier_max_pass:
                        sat_all.append(row)
                        if args.export_frontier_traces is not None:
                            export_traces.append(
                                {
                                    "bucket": "saturated",
                                    "pass_count": p_cnt,
                                    "group_size": g_f,
                                    "family": row.get("family", "mixed"),
                                    "prompt": row["prompt"],
                                    "param_types": row.get("param_types") or ["i32"],
                                    "result_type": row.get("result_type") or "i32",
                                    "has_memory": bool(
                                        row.get("has_memory") or row.get("memory_pages") is not None
                                    ),
                                    "elem_kind": row.get("elem_kind") or "none",
                                    "has_store": bool(row.get("has_store")),
                                    "rust_fn": row.get("rust_fn") or "",
                                }
                            )
                    elif p_cnt >= args.frontier_min_pass:
                        frontier_rows.append(row)
                    else:
                        zero_all.append(row)
                        if args.export_frontier_traces is not None:
                            greedy_seq = sq_l[gi * g_f] if gi * g_f < len(sq_l) else []
                            export_traces.append(
                                {
                                    "bucket": "zero_fail",
                                    "pass_count": 0,
                                    "group_size": g_f,
                                    "family": row.get("family", "mixed"),
                                    "prompt": row["prompt"],
                                    "param_types": row.get("param_types") or ["i32"],
                                    "result_type": row.get("result_type") or "i32",
                                    "has_memory": bool(
                                        row.get("has_memory") or row.get("memory_pages") is not None
                                    ),
                                    "elem_kind": row.get("elem_kind") or "none",
                                    "has_store": bool(row.get("has_store")),
                                    "rust_fn": row.get("rust_fn") or "",
                                    "sample_fail_tokens": [
                                        TYPED_VOCAB_NAMES[t] for t in greedy_seq[:32]
                                    ],
                                }
                            )
            sat_dropped = len(sat_all)
            if args.export_frontier_traces is not None:
                args.export_frontier_traces.parent.mkdir(parents=True, exist_ok=True)
                with args.export_frontier_traces.open("w", encoding="utf-8") as tfh:
                    for tr in export_traces:
                        tfh.write(json.dumps(tr, separators=(",", ":")) + "\n")
                print(
                    f"[frontier-traces] wrote {len(export_traces)} traces "
                    f"(zero={len(zero_all)}, sat={len(sat_all)}) -> {args.export_frontier_traces}",
                    flush=True,
                )
                if args.hf_push_traces_repo and args.hf_push_traces_path:
                    _maybe_upload_hf(
                        args.export_frontier_traces,
                        args.hf_push_traces_repo,
                        args.hf_push_traces_path,
                        repo_type="dataset",
                    )
            # Prefer zero-pass rows that carry gold `ids` for hard-SFT anchoring.
            zero_gold = [r for r in zero_all if r.get("ids")]
            zero_nogo = [r for r in zero_all if not r.get("ids")]
            rng.shuffle(zero_gold)
            rng.shuffle(zero_nogo)
            n_zero_keep = round(len(zero_all) * max(0.0, min(1.0, args.frontier_keep_zero_frac)))
            zero_keep = (zero_gold + zero_nogo)[:n_zero_keep]
            filtered = frontier_rows + zero_keep
            if len(filtered) >= max(32, args.batch_size * 4):
                rl_train = filtered
                fallback_used = False
            else:
                non_sat = frontier_rows + zero_all
                if non_sat:
                    rl_train = non_sat
                fallback_used = True
            frontier_stats = {
                "enabled": True,
                "total_scanned": sat_dropped + len(frontier_rows) + len(zero_all),
                "saturated_dropped": sat_dropped,
                "frontier_kept": len(frontier_rows),
                "zero_total": len(zero_all),
                "zero_kept": len(zero_keep),
                "active_rl_pool": len(rl_train),
                "fallback_used": fallback_used,
                "elapsed_s": round(time.perf_counter() - t_ff, 1),
            }
            print(f"[frontier-filter] {json.dumps(frontier_stats)}", flush=True)
            if args.frontier_only:
                print("Frontier probe complete (--frontier-only); exiting cleanly.", flush=True)
                return

        # Precompute exact grammar-mask valid_ids for async 4-bit replay trajectories
        if async_groups:
            t_ar = time.perf_counter()
            mask_reqs: list[tuple[dict[str, Any], list[str], bool]] = []
            mask_spans: list[tuple[int, int, int, int]] = []
            for gi, grp in enumerate(async_groups):
                for ti, tr in enumerate(grp["trajectories"]):
                    tids = [int(x) for x in tr["token_ids"]]
                    tnames = [TYPED_VOCAB_NAMES[t] for t in tids]
                    start_idx = len(mask_reqs)
                    for step_t in range(len(tids)):
                        mask_reqs.append((grp, tnames[:step_t], False))
                    mask_spans.append((gi, ti, start_idx, len(tids)))
            mask_out = pool.query_masks_batch(mask_reqs)
            for gi, ti, start_idx, length in mask_spans:
                tr = async_groups[gi]["trajectories"][ti]
                tids = [int(x) for x in tr["token_ids"]]
                vh_t: list[list[int]] = []
                for step_t in range(length):
                    vids = list(mask_out[start_idx + step_t][0])
                    if tids[step_t] not in vids:
                        vids.append(tids[step_t])
                    vh_t.append(vids)
                tr["_valid_hist"] = vh_t
            print(
                f"[async-replay] reconstructed masks for {len(async_groups)} mixed groups "
                f"({len(mask_spans)} trajectories, {len(mask_reqs)} steps) in "
                f"{time.perf_counter() - t_ar:.1f}s",
                flush=True,
            )

        rl_idx = 0
        sft_idx = 0
        async_idx = 0
        rng.shuffle(rl_train)
        rng.shuffle(sft_retain)
        rng.shuffle(async_groups)
        recent_pass: list[float] = []
        recent_mixed = 0
        recent_zero = 0
        async_steps = 0
        online_steps = 0
        offpol_async_rho: list[float] = []
        offpol_async_tis: list[float] = []
        offpol_async_clip: list[float] = []
        offpol_async_kl: list[float] = []
        offpol_online_rho: list[float] = []
        offpol_online_clip: list[float] = []
        eps_lo = args.clip_eps
        eps_hi = args.clip_eps_hi if args.clip_eps_hi > 0.0 else args.clip_eps

        def _compute_group_advs(rs_list: list[float]) -> list[float]:
            k_g = len(rs_list)
            if k_g < 2:
                return [0.0 for _ in rs_list]
            mean_r = sum(rs_list) / float(k_g)
            if args.algo == "reinforce_k":
                scale = float(k_g) / float(k_g - 1)
                return [max(-3.0, min(3.0, scale * (r - mean_r))) for r in rs_list]
            var_r = sum((x - mean_r) ** 2 for x in rs_list) / float(k_g)
            std_r = math.sqrt(var_r)
            return [max(-3.0, min(3.0, (r - mean_r) / (std_r + 1e-4))) for r in rs_list]

        for step in range(1, args.steps + 1):
            if sft_idx + args.batch_size > len(sft_retain):
                rng.shuffle(sft_retain)
                sft_idx = 0
            sft_batch = sft_retain[sft_idx : sft_idx + args.batch_size]
            sft_idx += args.batch_size

            # 1. Either consume async 4-bit serving rollouts OR run online masked rollouts
            grpo_rows: list[dict[str, Any]] = []
            grpo_seqs: list[list[int]] = []
            grpo_vh: list[list[list[int]]] = []
            grpo_old_lps: list[list[float]] = []
            grpo_advs: list[float] = []
            zero_rows: list[dict[str, Any]] = []
            passed: list[bool] = []
            use_async = bool(async_groups) and (rng.random() < args.async_mix_ratio)
            if use_async:
                is_async_step = True
                async_steps += 1
                pick_n = min(args.batch_size, len(async_groups))
                if async_idx + pick_n > len(async_groups):
                    rng.shuffle(async_groups)
                    async_idx = 0
                a_batch = async_groups[async_idx : async_idx + pick_n]
                async_idx += pick_n
                for grp in a_batch:
                    trajs = grp["trajectories"]
                    rs = [float(tr["reward"]) for tr in trajs]
                    if (max(rs) - min(rs)) <= 1e-4:
                        continue
                    advs = _compute_group_advs(rs)
                    recent_mixed += 1
                    for tr, adv in zip(trajs, advs, strict=True):
                        passed.append(bool(tr.get("passed", False)))
                        grpo_rows.append(grp)
                        grpo_seqs.append([int(x) for x in tr["token_ids"]])
                        grpo_vh.append(tr["_valid_hist"])
                        grpo_old_lps.append([float(x) for x in tr["behavior_logps"]])
                        grpo_advs.append(adv)
            else:
                is_async_step = False
                online_steps += 1
                g = args.group_size
                for _attempt in range(max(1, args.skip_all_pass_retries + 1)):
                    if rl_idx + args.batch_size > len(rl_train):
                        rng.shuffle(rl_train)
                        rl_idx = 0
                    rl_batch = rl_train[rl_idx : rl_idx + args.batch_size]
                    rl_idx += args.batch_size
                    seqs, valid_hist, old_lps_b, rewards, passed = _rollout_batch(
                        rl_batch,
                        group_size=g,
                        temp=args.temperature,
                        greedy_first=True,
                        flex_alpha=args.flex_alpha,
                    )
                    grpo_rows, grpo_seqs, grpo_vh, grpo_old_lps, grpo_advs, zero_rows = (
                        [],
                        [],
                        [],
                        [],
                        [],
                        [],
                    )
                    for gi, row in enumerate(rl_batch):
                        rs = rewards[gi * g : (gi + 1) * g]
                        spread = max(rs) - min(rs)
                        mean_r = sum(rs) / g
                        var_r = sum((x - mean_r) ** 2 for x in rs) / g
                        std_r = math.sqrt(var_r)
                        has_signal = (
                            (spread > 1e-4) if args.algo == "reinforce_k" else (std_r > 1e-4)
                        )
                        if has_signal:
                            recent_mixed += 1
                            advs = _compute_group_advs(rs)
                            for j in range(g):
                                idx = gi * g + j
                                if not seqs[idx]:
                                    continue
                                grpo_rows.append(row)
                                grpo_seqs.append(seqs[idx])
                                grpo_vh.append(valid_hist[idx])
                                grpo_old_lps.append(old_lps_b[idx])
                                grpo_advs.append(advs[j])
                        elif max(rs) < 1.0:
                            recent_zero += 1
                            zero_rows.append(row)
                    if grpo_rows or zero_rows:
                        break
            recent_pass.append(sum(1 for x in passed if x) / max(len(passed), 1))

            opt.zero_grad(set_to_none=True)
            total_loss_val = 0.0
            pg_val = 0.0
            kl_val = 0.0

            # 2. Clipped GRPO policy gradient + exact analytical masked KL (in micro-batches of 16)
            if grpo_rows:
                mb_size = 16
                scale_grpo = 1.0 / len(grpo_rows)
                for ms in range(0, len(grpo_rows), mb_size):
                    m_rows = grpo_rows[ms : ms + mb_size]
                    m_seqs = grpo_seqs[ms : ms + mb_size]
                    m_vh = grpo_vh[ms : ms + mb_size]
                    m_olp = grpo_old_lps[ms : ms + mb_size]
                    m_adv = torch.tensor(
                        grpo_advs[ms : ms + mb_size], dtype=torch.float32, device=device
                    )

                    h_p, valid_p, sigs, p_len = _pack_prompt_prefix(m_rows)
                    if args.h_noise_std > 0.0:
                        h_p = h_p + (
                            torch.randn_like(h_p) * (args.h_noise_std * sample_rms)
                        ) * valid_p.unsqueeze(-1).to(dtype)
                    w_len = max(len(s) for s in m_seqs)
                    bsz_m = len(m_rows)
                    w_inp = torch.full((bsz_m, w_len), TYPED_BOS_ID, dtype=torch.long)
                    w_tgt = torch.zeros((bsz_m, w_len), dtype=torch.long)
                    w_mask = torch.zeros((bsz_m, w_len), dtype=torch.float32)
                    w_old_lp = torch.zeros((bsz_m, w_len), dtype=torch.float32)
                    v_bool = torch.zeros((bsz_m, w_len, TYPED_VOCAB_SIZE), dtype=torch.bool)
                    for i, (sq, vh, olp) in enumerate(zip(m_seqs, m_vh, m_olp, strict=True)):
                        ln = len(sq)
                        w_tgt[i, :ln] = torch.tensor(sq, dtype=torch.long)
                        w_mask[i, :ln] = 1.0
                        w_old_lp[i, :ln] = torch.tensor(olp[:ln], dtype=torch.float32)
                        if ln > 1:
                            w_inp[i, 1:ln] = torch.tensor(sq[:-1], dtype=torch.long)
                        for t_i, vids in enumerate(vh[:ln]):
                            v_bool[i, t_i, vids] = True
                        # Ensure target token is marked valid
                        for t_i, tid in enumerate(sq):
                            v_bool[i, t_i, tid] = True

                    valid_k = torch.ones(
                        (bsz_m, p_len + 1 + n_think + w_len), dtype=torch.bool, device=device
                    )
                    valid_k[:, :p_len] = valid_p
                    m4 = _build_left_pad_causal_mask(valid_k, dtype, torch)
                    w_inp_d = w_inp.to(device)
                    w_tgt_d = w_tgt.to(device)
                    w_mask_d = w_mask.to(device)
                    w_old_lp_d = w_old_lp.to(device)
                    v_bool_d = v_bool.to(device)

                    # Reference masked log-probs using frozen param snapshot
                    with torch.no_grad():
                        cur_state = [p.detach().clone() for p in train_params]
                        for p, rp in zip(train_params, ref_state, strict=True):
                            p.data.copy_(rp)
                        ref_logits = _forward_upper_full(h_p, m4, sigs, w_inp_d)
                        ref_lp = F.log_softmax(ref_logits.masked_fill(~v_bool_d, -1e9), dim=-1)
                        for p, cp in zip(train_params, cur_state, strict=True):
                            p.data.copy_(cp)

                    logits = _forward_upper_full(h_p, m4, sigs, w_inp_d)
                    cur_lp = F.log_softmax(logits.masked_fill(~v_bool_d, -1e9), dim=-1)
                    tok_lp = cur_lp.gather(-1, w_tgt_d.unsqueeze(-1)).squeeze(-1)
                    seq_lens = w_mask_d.sum(dim=1).clamp_min(1.0)
                    if args.clip_eps > 0.0:
                        log_diff_raw = tok_lp - w_old_lp_d
                        log_ratio = log_diff_raw.clamp(-4.0, 4.0)
                        ratio = log_ratio.exp()
                        adv_2d = m_adv.unsqueeze(1)
                        if args.algo == "reinforce_k":
                            rho_tis = ratio.clamp(max=args.tis_cap)
                            obj1 = rho_tis * adv_2d
                            obj2 = ratio.clamp(1.0 - eps_lo, 1.0 + eps_hi) * adv_2d
                            tok_obj = torch.minimum(obj1, obj2)
                            with torch.no_grad():
                                tok_den = w_mask_d.sum().clamp_min(1.0)
                                m_rho = float((ratio * w_mask_d).sum().item() / tok_den.item())
                                m_tis = float(
                                    ((ratio > args.tis_cap).float() * w_mask_d).sum().item()
                                    / tok_den.item()
                                )
                                m_clp = float(
                                    (
                                        ((ratio < 1.0 - eps_lo) | (ratio > 1.0 + eps_hi)).float()
                                        * w_mask_d
                                    )
                                    .sum()
                                    .item()
                                    / tok_den.item()
                                )
                                m_akl = float(
                                    (log_diff_raw * w_mask_d).sum().item() / tok_den.item()
                                )
                                if is_async_step:
                                    offpol_async_rho.append(m_rho)
                                    offpol_async_tis.append(m_tis)
                                    offpol_async_clip.append(m_clp)
                                    offpol_async_kl.append(m_akl)
                                else:
                                    offpol_online_rho.append(m_rho)
                                    offpol_online_clip.append(m_clp)
                        else:
                            obj1 = ratio * adv_2d
                            obj2 = ratio.clamp(1.0 - args.clip_eps, 1.0 + args.clip_eps) * adv_2d
                            tok_obj = torch.minimum(obj1, obj2)
                        seq_obj = (tok_obj * w_mask_d).sum(dim=1) / seq_lens
                        pg_loss = -seq_obj.sum() * scale_grpo
                    else:
                        seq_lp_mean = (tok_lp * w_mask_d).sum(dim=1) / seq_lens
                        pg_loss = -(seq_lp_mean * m_adv).sum() * scale_grpo

                    cur_p = cur_lp.exp().masked_fill(~v_bool_d, 0.0)
                    diff_lp = (cur_lp - ref_lp).masked_fill(~v_bool_d, 0.0)
                    tok_kl = (cur_p * diff_lp).sum(dim=-1).clamp_min(0.0)
                    seq_kl = (tok_kl * w_mask_d).sum(dim=1) / seq_lens
                    kl_loss = args.kl_beta * seq_kl.sum() * scale_grpo

                    mb_loss = pg_loss + kl_loss
                    mb_loss.backward()
                    total_loss_val += float(mb_loss.detach().item())
                    pg_val += float(pg_loss.detach().item())
                    kl_val += float(kl_loss.detach().item())

            # 3. Gold-reference masked SFT anchor on zero-pass hard groups (with gold ids only)
            zero_with_gold = [r for r in zero_rows if r.get("ids")]
            if zero_with_gold and args.hard_sft_weight > 0.0:
                h_p, valid_p, m4, sigs, wi, wt, wm = _pack_sft_batch(zero_with_gold)
                if args.h_noise_std > 0.0:
                    h_p = h_p + (
                        torch.randn_like(h_p) * (args.h_noise_std * sample_rms)
                    ) * valid_p.unsqueeze(-1).to(dtype)
                logits_z = _forward_upper_full(h_p, m4, sigs, wi)
                ce_z = F.cross_entropy(
                    logits_z.reshape(-1, TYPED_VOCAB_SIZE),
                    wt.reshape(-1),
                    reduction="none",
                    label_smoothing=0.01,
                ).reshape(wt.shape)
                loss_z = args.hard_sft_weight * (ce_z * wm).sum() / wm.sum().clamp_min(1.0)
                loss_z.backward()
                total_loss_val += float(loss_z.detach().item())

            # 4. Continuous SFT retention anchor from v13_full_train
            if args.retain_sft_weight > 0.0:
                h_p, valid_p, m4, sigs, wi, wt, wm = _pack_sft_batch(sft_batch)
                if args.h_noise_std > 0.0:
                    h_p = h_p + (
                        torch.randn_like(h_p) * (args.h_noise_std * sample_rms)
                    ) * valid_p.unsqueeze(-1).to(dtype)
                logits_r = _forward_upper_full(h_p, m4, sigs, wi)
                ce_r = F.cross_entropy(
                    logits_r.reshape(-1, TYPED_VOCAB_SIZE),
                    wt.reshape(-1),
                    reduction="none",
                    label_smoothing=0.02,
                ).reshape(wt.shape)
                loss_r = args.retain_sft_weight * (ce_r * wm).sum() / wm.sum().clamp_min(1.0)
                loss_r.backward()
                total_loss_val += float(loss_r.detach().item())

            if not math.isfinite(total_loss_val):
                raise RuntimeError(f"Non-finite total loss ({total_loss_val}) at step {step}")
            torch.nn.utils.clip_grad_norm_(train_params, 1.0)
            opt.step()
            sched.step()

            if step == 1 or step % 20 == 0 or step == args.steps:
                el = time.perf_counter() - t0
                eta = (el / step) * (args.steps - step)
                rp = sum(recent_pass[-20:]) / max(len(recent_pass[-20:]), 1)
                extra_rk = ""
                if args.algo == "reinforce_k":
                    ar = (
                        sum(offpol_async_rho[-20:]) / len(offpol_async_rho[-20:])
                        if offpol_async_rho
                        else 1.0
                    )
                    at = (
                        sum(offpol_async_tis[-20:]) / len(offpol_async_tis[-20:])
                        if offpol_async_tis
                        else 0.0
                    )
                    ak = (
                        sum(offpol_async_kl[-20:]) / len(offpol_async_kl[-20:])
                        if offpol_async_kl
                        else 0.0
                    )
                    extra_rk = (
                        f" async={async_steps}/{online_steps} a_rho={ar:.3f} "
                        f"a_tis={at:.3f} a_kl={ak:.3f}"
                    )
                print(
                    f"  [step {step:03d}/{args.steps}] loss={total_loss_val:.4f} pg={pg_val:.4f} "
                    f"kl={kl_val:.4f} rollout_pass={rp:.3f} mixed={recent_mixed} zero={recent_zero} "
                    f"lr={sched.get_last_lr()[0]:.2e}{extra_rk} ({el:.1f}s, eta={eta:.0f}s)",
                    flush=True,
                )
                recent_mixed = 0
                recent_zero = 0

            if step % args.eval_every == 0 or step == args.steps:
                vt, vn = _eval_sft_val()
                vp = _eval_rl_val()
                if args.algo == "reinforce_k":
                    is_best = (vp > best_pass and vt >= base_val_tok - 0.02) or (
                        vp == best_pass and vn < best_nll - 1e-4 and vt >= base_val_tok - 0.015
                    )
                else:
                    is_best = vp > best_pass and vt >= base_val_tok - 0.03
                if is_best:
                    best_pass = vp
                    best_nll = vn
                    best_step = step
                    _save_ckpt(args.out_ckpt)
                    _maybe_upload_hf(args.out_ckpt, args.hf_push_repo, args.hf_push_path)
                history.append(
                    {
                        "step": step,
                        "rl_val_pass": vp,
                        "sft_val_tok": vt,
                        "sft_val_nll": vn,
                        "is_best": is_best,
                        "elapsed_s": round(time.perf_counter() - t0, 1),
                    }
                )
                print(
                    f"[eval step={step:03d}] rl_val_pass={vp:.4f} ({round(vp * len(rl_val))}/{len(rl_val)}) "
                    f"sft_val_tok={vt:.4f} sft_val_nll={vn:.4f}{' *BEST*' if is_best else ''} "
                    f"({time.perf_counter() - t0:.1f}s)",
                    flush=True,
                )
                if vt < base_val_tok - 0.05:
                    raise RuntimeError(
                        f"Aborting: sft_val_tok dropped >5% ({vt:.4f} vs baseline {base_val_tok:.4f})"
                    )
    finally:
        pool.close()

    metrics = {
        "schema_version": 1,
        "arch": "qwen25_native_wasm_head_v1",
        "stage": "v26_async_reinforce_k" if args.algo == "reinforce_k" else "v14_grpo_sft_anchored",
        "algo": args.algo,
        "backbone": source_model_label,
        "backbone_family": fam,
        "init_ckpt": args.init_ckpt.name,
        "layer_split": layer_split,
        "n_layers": n_layers,
        "d_model": d_model,
        "lora_rank": lora_rank,
        "ref_ckpt": str(args.ref_ckpt.name)
        if args.ref_ckpt is not None
        else str(args.init_ckpt.name),
        "lora_alpha": lora_alpha,
        "lora_targets": list(target_names),
        "num_think_tokens": n_think,
        "prompt_conditioning": cond_mode,
        "max_prompt_len": eff_max_prompt_len,
        "frontier_filter": frontier_stats,
        "steps": args.steps,
        "batch_size": args.batch_size,
        "group_size": args.group_size,
        "lr": args.lr,
        "kl_beta": args.kl_beta,
        "flex_alpha": args.flex_alpha,
        "clip_eps": args.clip_eps,
        "clip_eps_hi": eps_hi,
        "tis_cap": args.tis_cap,
        "async_mix_ratio": args.async_mix_ratio,
        "async_mixed_groups": len(async_groups),
        "async_steps": async_steps,
        "online_steps": online_steps,
        "off_policy_telemetry": {
            "async_mean_rho": round(sum(offpol_async_rho) / max(len(offpol_async_rho), 1), 4)
            if offpol_async_rho
            else None,
            "async_tis_trunc_frac": round(sum(offpol_async_tis) / max(len(offpol_async_tis), 1), 4)
            if offpol_async_tis
            else None,
            "async_clip_frac": round(sum(offpol_async_clip) / max(len(offpol_async_clip), 1), 4)
            if offpol_async_clip
            else None,
            "async_actor_bf16_kl": round(sum(offpol_async_kl) / max(len(offpol_async_kl), 1), 4)
            if offpol_async_kl
            else None,
            "online_mean_rho": round(sum(offpol_online_rho) / max(len(offpol_online_rho), 1), 4)
            if offpol_online_rho
            else None,
            "online_clip_frac": round(sum(offpol_online_clip) / max(len(offpol_online_clip), 1), 4)
            if offpol_online_clip
            else None,
        },
        "max_gen_len": args.max_gen_len,
        "hard_sft_weight": args.hard_sft_weight,
        "retain_sft_weight": args.retain_sft_weight,
        "spiral_penalty": args.spiral_penalty,
        "skip_all_pass_retries": args.skip_all_pass_retries,
        "baseline_rl_val_pass": base_pass,
        "baseline_sft_val_tok": base_val_tok,
        "best_step": best_step,
        "best_rl_val_pass": best_pass,
        "best_sft_val_nll": best_nll,
        "total_seconds": round(time.perf_counter() - t0, 2),
        "history": history,
    }
    if args.out_metrics is not None:
        args.out_metrics.parent.mkdir(parents=True, exist_ok=True)
        args.out_metrics.write_text(json.dumps(metrics, indent=2), encoding="utf-8")
        if args.hf_push_repo and args.hf_push_path:
            _maybe_upload_hf(
                args.out_metrics, args.hf_push_repo, f"{args.hf_push_path}.metrics.json"
            )
    print(
        f"DONE GRPO: best_step={best_step} best_rl_val_pass={best_pass:.4f} (baseline={base_pass:.4f}) "
        f"-> {args.out_ckpt}",
        flush=True,
    )


def main() -> None:
    parser = argparse.ArgumentParser(description="Execution-verified GRPO + SFT-anchored trainer")
    parser.add_argument("--backbone", type=str, default="/model")
    parser.add_argument("--source-model-name", type=str, default=None)
    parser.add_argument(
        "--init-ckpt",
        type=Path,
        default=Path("/vc-model/qwen3_14b_native_wasm_head_v1.safetensors"),
    )
    parser.add_argument(
        "--ref-ckpt",
        type=Path,
        default=None,
        help="Optional distinct frozen KL reference checkpoint (defaults to --init-ckpt).",
    )
    parser.add_argument(
        "--manifold-bin", type=Path, default=Path("/vc-data/bin/manifold-linux-x86_64")
    )
    parser.add_argument("--rl-train", type=Path, default=Path("/vc-data/v14_rl_train.jsonl"))
    parser.add_argument("--rl-val", type=Path, default=Path("/vc-data/v14_rl_val.jsonl"))
    parser.add_argument("--sft-train", type=Path, default=Path("/vc-data/v13_full_train.jsonl"))
    parser.add_argument("--sft-val", type=Path, default=Path("/vc-data/v13_val.jsonl"))
    parser.add_argument("--sft-retain-size", type=int, default=4000)
    parser.add_argument("--steps", type=int, default=500)
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--group-size", type=int, default=8)
    parser.add_argument("--extract-batch-size", type=int, default=48)
    parser.add_argument("--temperature", type=float, default=0.65)
    parser.add_argument("--lr", type=float, default=3.0e-5)
    parser.add_argument("--kl-beta", type=float, default=0.04)
    parser.add_argument("--hard-sft-weight", type=float, default=0.35)
    parser.add_argument("--retain-sft-weight", type=float, default=0.15)
    parser.add_argument(
        "--spiral-penalty",
        type=float,
        default=0.25,
        help="Negative reward for rollouts that fail to terminate with `return` within --max-gen-len.",
    )
    parser.add_argument(
        "--skip-all-pass-retries",
        type=int,
        default=2,
        help="Redraw RL batch up to N times when every group passes 8/8 (zero gradient signal).",
    )
    parser.add_argument("--h-noise-std", type=float, default=0.015)
    parser.add_argument("--max-prompt-len", type=int, default=64)
    parser.add_argument("--max-seq-len", type=int, default=128)
    parser.add_argument("--max-gen-len", type=int, default=80)
    parser.add_argument(
        "--prompt-conditioning",
        type=str,
        choices=("none", "sig_header_v1"),
        default="none",
        help="Fallback when init_ckpt metadata omits prompt_conditioning.",
    )
    parser.add_argument(
        "--num-think-tokens",
        type=int,
        default=0,
        help="Fallback when init_ckpt metadata omits num_think_tokens.",
    )
    parser.add_argument(
        "--frontier-filter",
        action="store_true",
        help="Pre-filter rl_train with one G-rollout pass to keep Goldilocks frontier tasks.",
    )
    parser.add_argument("--frontier-min-pass", type=int, default=1)
    parser.add_argument("--frontier-max-pass", type=int, default=6)
    parser.add_argument("--frontier-keep-zero-frac", type=float, default=0.20)
    parser.add_argument(
        "--frontier-only",
        action="store_true",
        help="Run only the frontier probe + optional trace export and exit cleanly (for ArtRL).",
    )
    parser.add_argument(
        "--export-frontier-traces",
        type=Path,
        default=None,
        help="Export 0/G and >frontier_max_pass tasks with failure traces to JSONL for ArtRL rewriting.",
    )
    parser.add_argument("--hf-push-traces-repo", type=str, default=None)
    parser.add_argument("--hf-push-traces-path", type=str, default=None)
    parser.add_argument(
        "--flex-alpha",
        type=float,
        default=0.0,
        help="If > 0, enable 2-wave FLEx failure-contrasted rollouts during frontier scan & GRPO.",
    )
    parser.add_argument(
        "--clip-eps",
        type=float,
        default=0.2,
        help="PPO/GRPO/REINFORCE-K lower importance-ratio clipping epsilon (0 disables clipping).",
    )
    parser.add_argument(
        "--algo",
        type=str,
        choices=("grpo", "reinforce_k"),
        default="grpo",
        help="Policy-gradient algorithm (`grpo` or `reinforce_k` with RLOO + asymmetric TIS).",
    )
    parser.add_argument(
        "--async-replay-jsonl",
        type=Path,
        default=None,
        help="Optional AsyncReplayBuffer JSONL of 4-bit serving rollouts with behavior_logps.",
    )
    parser.add_argument(
        "--async-mix-ratio",
        type=float,
        default=0.5,
        help="Fraction of steps drawing mixed groups from --async-replay-jsonl.",
    )
    parser.add_argument(
        "--clip-eps-hi",
        type=float,
        default=0.0,
        help="Upper asymmetric clip epsilon for `reinforce_k` (0 defaults to --clip-eps).",
    )
    parser.add_argument(
        "--tis-cap",
        type=float,
        default=2.0,
        help="Truncated Importance Sampling upper cap on rho = pi_theta / pi_beh for `reinforce_k`.",
    )
    parser.add_argument("--num-workers", type=int, default=8)
    parser.add_argument("--eval-every", type=int, default=100)
    parser.add_argument("--seed", type=int, default=14042)
    parser.add_argument(
        "--out-ckpt", type=Path, default=Path("/tmp/qwen3_14b_native_wasm_head_v2_grpo.safetensors")
    )
    parser.add_argument("--out-metrics", type=Path, default=None)
    parser.add_argument("--hf-push-repo", type=str, default=None)
    parser.add_argument("--hf-push-path", type=str, default=None)
    parser.add_argument("--self-test", action="store_true")
    args = parser.parse_args()

    if args.self_test:
        _run_self_test(args.manifold_bin)
        return
    _train_grpo(args)


if __name__ == "__main__":
    main()
