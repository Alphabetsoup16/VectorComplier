# /// script
# requires-python = ">=3.11"
# dependencies = [
#   "torch>=2.7.0",
#   "transformers>=4.49.0,<6.0.0",
#   "safetensors>=0.4.5",
#   "huggingface_hub>=0.28.0",
#   "accelerate>=1.0.0",
#   "numpy>=1.26.0",
# ]
# ///
"""Self-contained PyTorch/CUDA 6-suite cloud evaluator for native Wasm heads.

Supports `Qwen2.5-Coder`, `Qwen3`, `Llama-3.1`, and `Gemma-3` backbones in a single pass
per task returning exact:
- Masked Greedy (`valid`, `solved`, `median_spec_ms`, `code_tokens_emitted=0`, `by_family`, `long_gt_48`)
- `FLEx-BoK` (`flex_alpha=2.2`, shared `H_split` + greedy KV prefix-forking + failure repulsion)
- Turn-2 Execution-Guided `FLEx` Repair (`K + turn2_k`)

Exports results in the exact schema of `benchmarks/results/flagship_qwen3_14b_v18_sft_results.json`.
"""
# ruff: noqa: B023  # per-task helper closures run synchronously inside each loop iteration

from __future__ import annotations

import argparse
import collections
import concurrent.futures
import heapq
import json
import math
import os
import queue
import shutil
import subprocess
import time
from pathlib import Path
from typing import Any

import numpy as np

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
MAX_SIGS = 8
MAX_SEQ_LEN = 128
ATTN_TARGETS = ("q_proj", "k_proj", "v_proj", "o_proj")
MLP_TARGETS = ("gate_proj", "up_proj", "down_proj")

SUITE_LABELS = {
    "plb_40": "PLB_40",
    "order_20": "OrderSensitivity_20",
    "slice_16": "SliceBench_v1",
    "comp_20": "CompositionalBench_v1",
    "algo_160": "AlgoBench_v1",
    "external_transfer_40": "ExternalTransfer_40",
}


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


def _apply_flex_logits(
    logits_np: np.ndarray,
    valid_ids: list[int],
    prefix: tuple[int, ...],
    step_idx: int,
    fail_trie: dict[tuple[int, ...], dict[int, int]],
    step_fail_counts: dict[int, dict[int, int]],
    total_fails: int,
    *,
    flex_alpha: float,
    step_beta: float = 0.25,
) -> np.ndarray:
    """Apply FLEx (Failure Logit Extrapolation) contrastive penalty on failed branches."""
    if flex_alpha <= 0.0 or total_fails <= 0:
        return logits_np
    adj = logits_np.copy()
    p_counts = fail_trie.get(prefix)
    if p_counts:
        for vid in valid_ids:
            cnt = p_counts.get(vid, 0)
            if cnt > 0:
                adj[vid] -= flex_alpha * (1.0 + 0.5 * (cnt - 1))
    if step_beta > 0.0:
        s_counts = step_fail_counts.get(step_idx)
        if s_counts:
            inv_n = 1.0 / float(total_fails)
            for vid in valid_ids:
                cnt = s_counts.get(vid, 0)
                if cnt > 0:
                    adj[vid] -= step_beta * (cnt * inv_n)
    return adj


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


def _masked_sample(
    logits_1d: np.ndarray, valid_ids: list[int], rng: np.random.Generator, temp: float
) -> int:
    in_bounds = [vid for vid in valid_ids if vid < len(logits_1d)]
    if not in_bounds:
        return int(np.argmax(logits_1d))
    if temp <= 0.0 or len(in_bounds) == 1:
        return _masked_argmax(logits_1d, in_bounds)
    vals = np.array([float(logits_1d[vid]) / temp for vid in in_bounds], dtype=np.float64)
    vals -= np.max(vals)
    probs = np.exp(vals)
    probs /= np.sum(probs)
    return in_bounds[int(rng.choice(len(in_bounds), p=probs))]


def _rotate_half(x: Any, torch_mod: Any) -> Any:
    x1 = x[..., : x.shape[-1] // 2]
    x2 = x[..., x.shape[-1] // 2 :]
    return torch_mod.cat((-x2, x1), dim=-1)


def _repeat_kv(hidden_states: Any, n_rep: int) -> Any:
    if n_rep == 1:
        return hidden_states
    bsz, n_kv, slen, hdim = hidden_states.shape
    return (
        hidden_states[:, :, None, :, :]
        .expand(bsz, n_kv, n_rep, slen, hdim)
        .reshape(bsz, n_kv * n_rep, slen, hdim)
    )


def _build_left_pad_causal_mask(valid_k: Any, dtype: Any, torch_mod: Any) -> Any:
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
    """Version-proof decoder layer forward supporting Qwen2/Qwen3/Llama3 + KV cache."""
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


def _call_native_layer(
    layer: Any,
    x: Any,
    mask_4d: Any,
    pos_ids: Any,
    pos_emb: Any,
    shared_kv_states: dict[str, Any] | None = None,
) -> Any:
    import inspect

    sig_params = inspect.signature(layer.forward).parameters
    kwargs: dict[str, Any] = {"attention_mask": mask_4d, "position_ids": pos_ids}
    if "position_embeddings" in sig_params and pos_emb is not None:
        kwargs["position_embeddings"] = pos_emb
    if "shared_kv_states" in sig_params and shared_kv_states is not None:
        kwargs["shared_kv_states"] = shared_kv_states
    out = layer(x, **kwargs)
    return out[0] if isinstance(out, tuple) else out


def _compute_rotary_embeddings(
    model_inner: Any, x: Any, pos_ids: Any, layer_types: list[str] | None = None
) -> Any:
    rotary = getattr(model_inner, "rotary_emb", None)
    if rotary is None:
        return None
    if layer_types:
        uniq = sorted(set(layer_types))
        by_type: dict[str, Any] = {}
        try:
            for lt in uniq:
                by_type[lt] = rotary(x, pos_ids, layer_type=lt)
            return by_type
        except TypeError:
            pass
    try:
        return rotary(x, pos_ids)
    except TypeError:
        return None


def _select_pos_emb(pos_emb: Any, layer_types: list[str] | None, li: int) -> Any:
    if isinstance(pos_emb, dict) and layer_types and li < len(layer_types):
        return pos_emb.get(layer_types[li])
    return pos_emb


def _prepare_manifold_binary(src: Path) -> Path:
    dst = Path("/tmp/manifold")
    if src.resolve() != dst.resolve():
        shutil.copy2(src, dst)
    dst.chmod(0o755)
    return dst


class _ManifoldPool:
    """Persistent `manifold mask-server` + `manifold mcp` runner."""

    def __init__(self, binary: Path, *, n_mask: int = 2, n_exec: int = 2) -> None:
        self.binary = binary
        self._mask_procs: list[subprocess.Popen[str]] = []
        self._exec_procs: list[subprocess.Popen[str]] = []
        self._mask_q: queue.Queue[subprocess.Popen[str]] = queue.Queue()
        self._exec_q: queue.Queue[subprocess.Popen[str]] = queue.Queue()
        self._pool = concurrent.futures.ThreadPoolExecutor(max_workers=max(n_mask, n_exec))
        env = {**os.environ, "RUST_LOG": "error"}
        for _ in range(max(1, n_mask)):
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
        for _ in range(max(1, n_exec)):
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
                "clientInfo": {"name": "vc-eval-cloud", "version": "1.0.0"},
            },
        }
        proc.stdin.write(json.dumps(init_req, separators=(",", ":")) + "\n")
        proc.stdin.flush()
        proc.stdout.readline()
        proc.stdin.write(
            json.dumps({"jsonrpc": "2.0", "method": "notifications/initialized"}) + "\n"
        )
        proc.stdin.flush()

    def query_mask(
        self, task: dict[str, Any], prefix_names: list[str], *, decode: bool
    ) -> tuple[list[int], dict[str, Any] | None]:
        proc = self._mask_q.get()
        try:
            assert proc.stdin is not None and proc.stdout is not None
            locs = list(task.get("locals") or [])
            has_mem = bool(task.get("has_memory")) or (task.get("memory_pages") is not None)
            helpers = list(task.get("helpers") or []) or None
            imports = list(task.get("imports") or []) or None
            req = {
                "mode": "typed_wasm",
                "param_types": list(task["param_types"]),
                "result_type": str(task["result_type"]),
                "num_locals": len(locs),
                "locals": locs,
                "allow_memory": has_mem,
                "max_body_tokens": MAX_SEQ_LEN,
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

    def score_cases_partial(
        self, mod: dict[str, Any] | None, cases: list[dict[str, Any]], *, fuel: int = 500_000
    ) -> tuple[bool, float]:
        if not isinstance(mod, dict) or not cases:
            return False, 0.0
        proc = self._exec_q.get()
        try:
            assert proc.stdin is not None and proc.stdout is not None
            has_imp = bool(mod.get("imports"))
            passed = 0
            for ci, c in enumerate(cases, start=10):
                exp_mem = c.get("expect_memory_hex")
                payload: dict[str, Any] = {
                    "ir": mod,
                    "typed_args": c["args"],
                    "fuel": fuel,
                    "link_builtin": has_imp,
                    "trace": False,
                }
                if c.get("memory_hex") is not None:
                    payload["memory_hex"] = c["memory_hex"]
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
                    continue
                rpc_resp = json.loads(line)
                res_obj = rpc_resp.get("result") or {}
                if res_obj.get("isError"):
                    continue
                structured = res_obj.get("structuredContent")
                if not isinstance(structured, dict):
                    txt = (res_obj.get("content") or [{}])[0].get("text", "{}")
                    structured = json.loads(txt)
                got = structured.get("result_scalar")
                ok_c = bool(
                    structured.get("ok")
                    and isinstance(got, dict)
                    and _scalar_matches(got, c["expect"])
                    and (exp_mem is None or structured.get("matched_expect", False))
                )
                if ok_c:
                    passed += 1
            return passed == len(cases), passed / float(len(cases))
        except Exception:
            return False, 0.0
        finally:
            self._exec_q.put(proc)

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


def _attach_loaded_loras(
    layers: Any,
    layer_split: int,
    n_layers: int,
    tensors: dict[str, Any],
    *,
    lora_alpha: float,
    lora_rank: int,
    target_names: tuple[str, ...],
    device: Any,
    torch_mod: Any,
    nn_mod: Any,
    f_mod: Any,
) -> int:
    class _LoadedLoraProj(nn_mod.Module):
        def __init__(self, base_linear: Any, a_t: Any, b_t: Any, scale: float) -> None:
            super().__init__()
            self.base = base_linear
            self.scale = scale
            self.register_buffer("a", a_t)
            self.register_buffer("b", b_t)

        def forward(self, x: Any) -> Any:
            y = self.base(x)
            dx = f_mod.linear(f_mod.linear(x, self.a.to(x.dtype)), self.b.to(x.dtype)) * self.scale
            return y + dx.to(y.dtype)

    scale = float(lora_alpha) / float(lora_rank)
    loaded = 0
    for li in range(layer_split, n_layers):
        attn = layers[li].self_attn
        for pname in ATTN_TARGETS:
            proj = getattr(attn, pname, None)
            if pname in target_names and isinstance(proj, nn_mod.Linear):
                ka = f"layers.{li}.self_attn.{pname}.lora_a"
                kb = f"layers.{li}.self_attn.{pname}.lora_b"
                if ka in tensors and kb in tensors:
                    setattr(
                        attn,
                        pname,
                        _LoadedLoraProj(
                            proj,
                            tensors[ka].to(device),
                            tensors[kb].to(device),
                            scale,
                        ),
                    )
                    loaded += 1
        mlp = getattr(layers[li], "mlp", None)
        if mlp is not None:
            for pname in MLP_TARGETS:
                proj = getattr(mlp, pname, None)
                if pname in target_names and isinstance(proj, nn_mod.Linear):
                    ka = f"layers.{li}.mlp.{pname}.lora_a"
                    kb = f"layers.{li}.mlp.{pname}.lora_b"
                    if ka in tensors and kb in tensors:
                        setattr(
                            mlp,
                            pname,
                            _LoadedLoraProj(
                                proj,
                                tensors[ka].to(device),
                                tensors[kb].to(device),
                                scale,
                            ),
                        )
                        loaded += 1
    return loaded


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
    return model


def _run_self_test(manifold_bin: Path) -> None:
    import torch
    import torch.nn.functional as F
    from transformers import LlamaConfig, LlamaForCausalLM

    print("Running eval_cloud_torch.py --self-test (LlamaConfig, think=8, all LoRA)...", flush=True)
    torch.manual_seed(19)
    cfg = LlamaConfig(
        vocab_size=256,
        hidden_size=128,
        intermediate_size=256,
        num_hidden_layers=4,
        num_attention_heads=4,
        num_key_value_heads=2,
        max_position_embeddings=128,
    )
    assert getattr(cfg, "head_dim", None) is None or cfg.head_dim == 32
    head_dim = int(getattr(cfg, "head_dim", None) or (cfg.hidden_size // cfg.num_attention_heads))
    assert head_dim == 32, f"unexpected derived head_dim={head_dim}"

    m = LlamaForCausalLM(cfg).eval()
    inner = m.model
    n_think = 8
    p_len = 5
    w_len = 4
    t_tot = p_len + 1 + n_think + w_len
    x = torch.randn(1, t_tot, 128)
    valid_k = torch.ones(1, t_tot, dtype=torch.bool)
    mask_4d = _build_left_pad_causal_mask(valid_k, x.dtype, torch)
    pos_ids = torch.arange(t_tot).unsqueeze(0)
    cos_all, sin_all = inner.rotary_emb(x, pos_ids)

    with torch.no_grad():
        h_ref = x
        for li in range(2, 4):
            h_ref = _call_native_layer(
                inner.layers[li], h_ref, mask_4d, pos_ids, (cos_all, sin_all)
            )
        h_ref = inner.norm(h_ref)

        pref_len = p_len + 1 + n_think + 1
        m_pref = _build_left_pad_causal_mask(valid_k[:, :pref_len], x.dtype, torch)
        c_p, s_p = inner.rotary_emb(x[:, :pref_len, :], pos_ids[:, :pref_len])
        h_p = x[:, :pref_len, :]
        kvs: list[tuple[Any, Any]] = []
        for li in range(2, 4):
            h_p, kv = _run_upper_layer_kv(
                inner.layers[li],
                h_p,
                cos=c_p,
                sin=s_p,
                attn_mask=m_pref,
                n_heads=cfg.num_attention_heads,
                n_kv_heads=cfg.num_key_value_heads,
                head_dim=head_dim,
                past_kv=None,
                torch_mod=torch,
                f_mod=F,
            )
            kvs.append(kv)
        outs = [inner.norm(h_p)]
        for step in range(pref_len, t_tot):
            dm = _build_decode_mask(valid_k[:, : step + 1], x.dtype, torch)
            c_s, s_s = inner.rotary_emb(x[:, step : step + 1, :], pos_ids[:, step : step + 1])
            h_s = x[:, step : step + 1, :]
            new_kvs: list[tuple[Any, Any]] = []
            for idx_l, li in enumerate(range(2, 4)):
                h_s, kv = _run_upper_layer_kv(
                    inner.layers[li],
                    h_s,
                    cos=c_s,
                    sin=s_s,
                    attn_mask=dm,
                    n_heads=cfg.num_attention_heads,
                    n_kv_heads=cfg.num_key_value_heads,
                    head_dim=head_dim,
                    past_kv=kvs[idx_l],
                    torch_mod=torch,
                    f_mod=F,
                )
                new_kvs.append(kv)
            kvs = new_kvs
            outs.append(inner.norm(h_s))
        h_kv = torch.cat(outs, dim=1)
        max_diff = float((h_ref - h_kv).abs().max().item())

    print(f"Llama+think8 full_vs_kv_max_diff={max_diff:.3e}", flush=True)
    if max_diff >= 1e-5:
        raise RuntimeError(f"KV parity failed: max_diff={max_diff}")

    # Verify live ManifoldPool mask-server + mcp execution
    bin_eff = _prepare_manifold_binary(manifold_bin)
    pool = _ManifoldPool(bin_eff, n_mask=1, n_exec=1)
    try:
        sample_task = {
            "param_types": ["i32", "i32"],
            "result_type": "i32",
            "locals": [],
            "has_memory": False,
        }
        v_ids, _ = pool.query_mask(sample_task, [], decode=False)
        assert v_ids, "mask-server returned empty valid_ids"
        _, mod = pool.query_mask(
            sample_task, ["local_get_0", "local_get_1", "i32_add", "return"], decode=True
        )
        assert isinstance(mod, dict), "mask-server failed to decode i32_add"
        ok, frac = pool.score_cases_partial(
            mod,
            [
                {
                    "args": [{"type": "i32", "value": 3}, {"type": "i32", "value": 4}],
                    "expect": {"type": "i32", "value": 7},
                }
            ],
        )
        assert ok and frac == 1.0, f"mcp execution check failed: ok={ok} frac={frac}"
    finally:
        pool.close()
    print("eval_cloud_torch.py --self-test PASSED", flush=True)


def _init_suite_bucket(key: str, *, k: int, flex_alpha: float, turn2_k: int) -> dict[str, Any]:
    return {
        "suite": SUITE_LABELS[key],
        "k": k,
        "flex_alpha": flex_alpha,
        "turn2_k": turn2_k,
        "tasks": 0,
        "valid": 0,
        "solved": 0,
        "attempts": [],
        "ms": [],
        "by_family": collections.defaultdict(lambda: [0, 0]),
        "long_solved": 0,
        "long_total": 0,
    }


def _finalize_suite(
    b: dict[str, Any], *, is_greedy: bool, include_algo_long: bool
) -> dict[str, Any]:
    tasks_n = int(b["tasks"])
    solved_n = int(b["solved"])
    out: dict[str, Any] = {
        "suite": b["suite"],
        "tasks": tasks_n,
        "valid": int(b["valid"]),
        "solved": solved_n,
        "solve_rate": round(solved_n / max(tasks_n, 1), 4),
        "code_tokens_emitted": 0,
    }
    med_ms = round(float(np.median(b["ms"])) if b["ms"] else 0.0, 2)
    if is_greedy:
        out["median_spec_ms"] = med_ms
        out["draft_accept_rate"] = 0.0
    else:
        out["k"] = b["k"]
        out["flex_alpha"] = b["flex_alpha"]
        out["turn2_k"] = b["turn2_k"]
        out["mean_attempts"] = round(float(np.mean(b["attempts"])) if b["attempts"] else 0.0, 2)
        out["median_ms"] = med_ms
    out["by_family"] = {
        fam: {"solved": pair[0], "total": pair[1]} for fam, pair in sorted(b["by_family"].items())
    }
    if include_algo_long:
        out["long_gt_48"] = {"solved": int(b["long_solved"]), "total": int(b["long_total"])}
    return out


def main() -> None:
    parser = argparse.ArgumentParser(description="Single-pass 6-suite cloud PyTorch evaluator")
    parser.add_argument("--backbone", type=str, default="/model")
    parser.add_argument("--head-ckpt", type=Path, default=None)
    parser.add_argument("--eval-bundle", type=Path, default=None)
    parser.add_argument(
        "--manifold-bin", type=Path, default=Path("/vc-data/bin/manifold-linux-x86_64")
    )
    parser.add_argument("--k", type=int, default=8)
    parser.add_argument("--flex-alpha", type=float, default=2.2)
    parser.add_argument("--turn2-k", type=int, default=8)
    parser.add_argument("--temperature", type=float, default=0.55)
    parser.add_argument("--extract-batch-size", type=int, default=32)
    parser.add_argument("--seed", type=int, default=19042)
    parser.add_argument("--out", type=Path, default=Path("/tmp/eval_results.json"))
    parser.add_argument("--hf-push-repo", type=str, default=None)
    parser.add_argument("--hf-push-path", type=str, default=None)
    parser.add_argument("--self-test", action="store_true")
    parser.add_argument(
        "--upload-results",
        action="store_true",
        help="Send the saved report to an explicitly named private repository",
    )
    args = parser.parse_args()
    if args.upload_results and not (args.hf_push_repo and args.hf_push_path):
        parser.error("--upload-results requires --hf-push-repo and --hf-push-path")
    if not args.upload_results and (args.hf_push_repo or args.hf_push_path):
        print("Remote options ignored without --upload-results. Saving locally only.")

    if args.self_test:
        _run_self_test(args.manifold_bin)
        return

    if args.head_ckpt is None or args.eval_bundle is None:
        raise ValueError("--head-ckpt and --eval-bundle are required")

    import torch
    import torch.nn as nn
    import torch.nn.functional as F
    from safetensors import safe_open
    from transformers import AutoModelForCausalLM, AutoTokenizer

    t_start = time.perf_counter()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    dtype = torch.bfloat16 if device.type == "cuda" else torch.float32

    with safe_open(str(args.head_ckpt), framework="pt", device="cpu") as sf:
        meta = dict(sf.metadata() or {})
        tensors = {k: sf.get_tensor(k) for k in sf.keys()}  # noqa: SIM118

    layer_split = int(meta["layer_split"])
    lora_rank = int(meta.get("lora_rank", 32))
    lora_alpha = float(meta.get("lora_alpha", 64.0))
    lora_targets = tuple(
        t.strip()
        for t in str(meta.get("lora_targets", "q_proj,k_proj,v_proj,o_proj")).split(",")
        if t.strip()
    )
    n_think = int(meta.get("num_think_tokens", 0))
    cond_mode = str(meta.get("prompt_conditioning", "none"))
    max_prompt_len = int(meta.get("max_prompt_len", 96))
    add_special_tokens = str(meta.get("add_special_tokens", "false")).lower() == "true"
    use_unit_norm = str(meta.get("use_unit_norm", "false")).lower() == "true"
    source_model = str(meta.get("source_model", args.backbone))
    backbone_family = str(meta.get("backbone_family", "unknown"))

    print(
        f"Loaded head {args.head_ckpt.name}: family={backbone_family} source={source_model} "
        f"split={layer_split} rank={lora_rank} targets={list(lora_targets)} think={n_think} "
        f"cond={cond_mode} max_p={max_prompt_len} add_special={add_special_tokens}",
        flush=True,
    )

    bundle = json.loads(args.eval_bundle.read_text(encoding="utf-8"))
    suites: dict[str, list[dict[str, Any]]] = bundle["suites"]
    for _sk, tasks in suites.items():
        for t in tasks:
            t["_cond_prompt"] = _format_row_prompt(t, cond_mode)
    all_prompts = sorted({str(t["_cond_prompt"]) for lst in suites.values() for t in lst})

    tok = AutoTokenizer.from_pretrained(args.backbone, trust_remote_code=False)
    if tok.pad_token_id is None:
        eos_fb = tok.eos_token_id[0] if isinstance(tok.eos_token_id, list) else tok.eos_token_id
        tok.pad_token_id = int(eos_fb)
    try:
        base = _load_pretrained_compat(
            AutoModelForCausalLM, args.backbone, dtype=dtype, device=device
        )
    except Exception as exc:
        print(
            f"AutoModelForCausalLM failed ({exc}); retrying with AutoModelForImageTextToText...",
            flush=True,
        )
        from transformers import AutoModelForImageTextToText

        base = _load_pretrained_compat(
            AutoModelForImageTextToText, args.backbone, dtype=dtype, device=device
        )
    base.eval()
    for p in base.parameters():
        p.requires_grad_(False)

    cfg = getattr(base.config, "text_config", base.config)
    n_layers = int(cfg.num_hidden_layers)
    d_model = int(cfg.hidden_size)
    inner = getattr(base.model, "language_model", base.model)
    layers = inner.layers
    final_norm = inner.norm
    layer_types: list[str] | None = list(getattr(cfg, "layer_types", None) or []) or None
    use_native_forward = backbone_family == "gemma4" or (
        layer_types is not None and len(set(layer_types)) > 1
    )
    if use_native_forward:
        n_heads = 0
        n_kv_heads = 0
        head_dim = 0
        print(
            f"Using exact native layer forward path (family={backbone_family}, "
            f"layer_types={len(layer_types or [])}, unique={sorted(set(layer_types or []))})",
            flush=True,
        )
    else:
        n_heads = int(cfg.num_attention_heads)
        n_kv_heads = int(cfg.num_key_value_heads)
        head_dim = int(getattr(cfg, "head_dim", None) or (cfg.hidden_size // n_heads))

    # Extract frozen H_{layer_split} for all unique eval prompts once
    pad_id = int(tok.pad_token_id)

    def _enc(p: str) -> list[int]:
        raw = tok.encode(p, add_special_tokens=add_special_tokens)
        ids = raw[:max_prompt_len] if cond_mode != "none" else raw[-max_prompt_len:]
        return ids or [pad_id]

    enc_all = [_enc(p) for p in all_prompts]
    order_idx = sorted(range(len(all_prompts)), key=lambda i: len(enc_all[i]))
    h_map: dict[str, torch.Tensor] = {}
    with torch.no_grad():
        for s in range(0, len(order_idx), max(1, args.extract_batch_size)):
            chunk = order_idx[s : s + max(1, args.extract_batch_size)]
            max_p = max(len(enc_all[i]) for i in chunk)
            p_arr = torch.full((len(chunk), max_p), pad_id, dtype=torch.long, device=device)
            valid_k = torch.zeros((len(chunk), max_p), dtype=torch.bool, device=device)
            for bi, idx in enumerate(chunk):
                ids = enc_all[idx]
                p_arr[bi, : len(ids)] = torch.tensor(ids, dtype=torch.long, device=device)
                valid_k[bi, : len(ids)] = True
            h = inner.embed_tokens(p_arr)
            pos_p = torch.arange(max_p, device=device).unsqueeze(0).expand(len(chunk), -1)
            pos_emb = _compute_rotary_embeddings(inner, h, pos_p, layer_types)
            mask_4d = _build_left_pad_causal_mask(valid_k, h.dtype, torch)
            shared_kv: dict[str, Any] = {}
            for li in range(layer_split):
                h = _call_native_layer(
                    layers[li],
                    h,
                    mask_4d,
                    pos_p,
                    _select_pos_emb(pos_emb, layer_types, li),
                    shared_kv_states=shared_kv,
                )
            for bi, idx in enumerate(chunk):
                h_map[all_prompts[idx]] = h[bi, : len(enc_all[idx])].detach().contiguous()

    # Release lower layers
    inner.embed_tokens = nn.Identity()
    for li in range(layer_split):
        layers[li] = nn.Identity()
    if device.type == "cuda":
        torch.cuda.empty_cache()

    loaded_lora = _attach_loaded_loras(
        layers,
        layer_split,
        n_layers,
        tensors,
        lora_alpha=lora_alpha,
        lora_rank=lora_rank,
        target_names=lora_targets,
        device=device,
        torch_mod=torch,
        nn_mod=nn,
        f_mod=F,
    )
    wasm_emb_w = tensors["wasm_emb.weight"].to(device=device, dtype=torch.float32)
    sig_emb_w = tensors["sig_emb.weight"].to(device=device, dtype=torch.float32)
    wasm_head_w = tensors["wasm_head.weight"].to(device=device, dtype=torch.float32)
    wasm_head_b = tensors["wasm_head.bias"].to(device=device, dtype=torch.float32)
    emb_scale = float(tensors["emb_scale"].float().reshape(()).item())
    think_emb_w = (
        tensors["think_emb.weight"].to(device=device, dtype=torch.float32)
        if n_think > 0 and "think_emb.weight" in tensors
        else None
    )
    print(
        f"Attached {loaded_lora} LoRA modules | head_dim={head_dim} | emb_scale={emb_scale:.3f} "
        f"| unit_norm={use_unit_norm} | cached {len(h_map)} prompts",
        flush=True,
    )

    def _apply_head_norm(x_slice: Any) -> Any:
        if use_unit_norm:
            h = x_slice.float()
            return h * torch.rsqrt(h.pow(2).mean(dim=-1, keepdim=True) + 1e-6)
        return final_norm(x_slice).float()

    def _forward_prefill(
        h_p: torch.Tensor, sig_id: int, w_seq: list[int]
    ) -> tuple[np.ndarray, list[tuple[torch.Tensor, torch.Tensor]], int]:
        with torch.no_grad():
            p_len = int(h_p.shape[0])
            s_e = (sig_emb_w[sig_id : sig_id + 1] * emb_scale).to(dtype).unsqueeze(0)
            w_idx = torch.tensor(w_seq, dtype=torch.long, device=device)
            w_e = (wasm_emb_w[w_idx] * emb_scale).to(dtype).unsqueeze(0)
            if think_emb_w is not None:
                t_e = (think_emb_w * emb_scale).to(dtype).unsqueeze(0)
                x = torch.cat([h_p.unsqueeze(0), s_e, t_e, w_e], dim=1)
            else:
                x = torch.cat([h_p.unsqueeze(0), s_e, w_e], dim=1)
            t_tot = int(x.shape[1])
            pos_all = torch.arange(t_tot, device=device).unsqueeze(0)
            valid_k = torch.ones((1, t_tot), dtype=torch.bool, device=device)
            mask_4d = _build_left_pad_causal_mask(valid_k, dtype, torch)
            if use_native_forward:
                x_prefix = x
                pos_emb = _compute_rotary_embeddings(inner, x, pos_all, layer_types)
                h = x
                shared_kv: dict[str, Any] = {}
                for li in range(layer_split, n_layers):
                    h = _call_native_layer(
                        layers[li],
                        h,
                        mask_4d,
                        pos_all,
                        _select_pos_emb(pos_emb, layer_types, li),
                        shared_kv_states=shared_kv,
                    )
                h_w = _apply_head_norm(h[:, p_len + 1 + n_think :, :])
                logits = F.linear(h_w, wasm_head_w, wasm_head_b)[0]
                return logits.cpu().numpy().astype(np.float32), [(x_prefix, x_prefix)], t_tot
            cos, sin = inner.rotary_emb(x, pos_all)
            kvs: list[tuple[torch.Tensor, torch.Tensor]] = []
            for li in range(layer_split, n_layers):
                x, kv = _run_upper_layer_kv(
                    layers[li],
                    x,
                    cos=cos,
                    sin=sin,
                    attn_mask=mask_4d,
                    n_heads=n_heads,
                    n_kv_heads=n_kv_heads,
                    head_dim=head_dim,
                    past_kv=None,
                    torch_mod=torch,
                    f_mod=F,
                )
                kvs.append(kv)
            h_w = _apply_head_norm(x[:, p_len + 1 + n_think :, :])
            logits = F.linear(h_w, wasm_head_w, wasm_head_b)[0]
            return logits.cpu().numpy().astype(np.float32), kvs, t_tot

    def _forward_kv_step(
        tok_id: int, kvs: list[tuple[torch.Tensor, torch.Tensor]], offset: int
    ) -> tuple[np.ndarray, list[tuple[torch.Tensor, torch.Tensor]]]:
        with torch.no_grad():
            x_tok = (wasm_emb_w[tok_id : tok_id + 1] * emb_scale).to(dtype).unsqueeze(0)
            if use_native_forward:
                x_prefix = torch.cat([kvs[0][0], x_tok], dim=1)
                t_tot = int(x_prefix.shape[1])
                pos_all = torch.arange(t_tot, device=device).unsqueeze(0)
                valid_k = torch.ones((1, t_tot), dtype=torch.bool, device=device)
                mask_4d = _build_left_pad_causal_mask(valid_k, dtype, torch)
                pos_emb = _compute_rotary_embeddings(inner, x_prefix, pos_all, layer_types)
                h = x_prefix
                shared_kv_s: dict[str, Any] = {}
                for li in range(layer_split, n_layers):
                    h = _call_native_layer(
                        layers[li],
                        h,
                        mask_4d,
                        pos_all,
                        _select_pos_emb(pos_emb, layer_types, li),
                        shared_kv_states=shared_kv_s,
                    )
                h_out = _apply_head_norm(h[:, -1, :])
                logits = F.linear(h_out, wasm_head_w, wasm_head_b)[0]
                return logits.cpu().numpy().astype(np.float32), [(x_prefix, x_prefix)]
            x = x_tok
            pos = torch.tensor([[offset]], dtype=torch.long, device=device)
            valid_k = torch.ones((1, offset + 1), dtype=torch.bool, device=device)
            dm = _build_decode_mask(valid_k, dtype, torch)
            cos, sin = inner.rotary_emb(x, pos)
            new_kvs: list[tuple[torch.Tensor, torch.Tensor]] = []
            for idx_l, li in enumerate(range(layer_split, n_layers)):
                x, kv = _run_upper_layer_kv(
                    layers[li],
                    x,
                    cos=cos,
                    sin=sin,
                    attn_mask=dm,
                    n_heads=n_heads,
                    n_kv_heads=n_kv_heads,
                    head_dim=head_dim,
                    past_kv=kvs[idx_l],
                    torch_mod=torch,
                    f_mod=F,
                )
                new_kvs.append(kv)
            h_out = _apply_head_norm(x[:, 0, :])
            logits = F.linear(h_out, wasm_head_w, wasm_head_b)[0]
            return logits.cpu().numpy().astype(np.float32), new_kvs

    bin_eff = _prepare_manifold_binary(args.manifold_bin)
    pool = _ManifoldPool(bin_eff, n_mask=2, n_exec=2)

    greedy_results: dict[str, dict[str, Any]] = {}
    flex_results: dict[str, dict[str, Any]] = {}
    t2_results: dict[str, dict[str, Any]] = {}

    suite_order = (
        "plb_40",
        "order_20",
        "slice_16",
        "comp_20",
        "algo_160",
        "external_transfer_40",
    )
    try:
        for sk in suite_order:
            tasks = list(suites.get(sk) or [])
            gb = _init_suite_bucket(sk, k=1, flex_alpha=0.0, turn2_k=0)
            fb = _init_suite_bucket(sk, k=args.k, flex_alpha=args.flex_alpha, turn2_k=0)
            tb = _init_suite_bucket(sk, k=args.k, flex_alpha=args.flex_alpha, turn2_k=args.turn2_k)
            for idx_t, task in enumerate(tasks):
                h_p = h_map[str(task["_cond_prompt"])]
                sig_id = int(task["sig_id"])
                cases = list(task["cases"])
                fam = str(task.get("family") or "all")
                is_long = bool(task.get("is_long_gt_48"))
                rng = np.random.default_rng(args.seed + idx_t + (hash(sk) & 0xFFFF))

                t_task0 = time.perf_counter()
                pref_logits, base_kv, base_offset = _forward_prefill(h_p, sig_id, [TYPED_BOS_ID])
                init_np = pref_logits[-1]

                seen: set[tuple[int, ...]] = set()
                fail_trie: dict[tuple[int, ...], dict[int, int]] = collections.defaultdict(
                    lambda: collections.defaultdict(int)
                )
                step_fail_counts: dict[int, dict[int, int]] = collections.defaultdict(
                    lambda: collections.defaultdict(int)
                )
                total_fails = 0
                fork_heap: list[tuple[float, int, tuple[int, ...], int, bool]] = []
                queued_forks: set[tuple[tuple[int, ...], int]] = set()
                tie_counter = 0
                greedy_kv_final: list[tuple[torch.Tensor, torch.Tensor]] | None = None
                failed_trajs: list[
                    tuple[float, list[int], list[tuple[float, tuple[int, ...], int]]]
                ] = []

                def _record_failure(
                    t_ids: list[int],
                    pass_frac: float,
                    alts: list[tuple[float, tuple[int, ...], int]],
                    *,
                    is_greedy: bool,
                    push_to_heap: bool = True,
                ) -> None:
                    nonlocal total_fails, tie_counter
                    total_fails += 1
                    for st_i, tid in enumerate(t_ids):
                        pref = tuple(t_ids[:st_i])
                        fail_trie[pref][tid] += 1
                        step_fail_counts[st_i][tid] += 1
                    failed_trajs.append((pass_frac, t_ids, alts))
                    if push_to_heap:
                        for margin, pref, alt_id in alts:
                            fk = (pref, alt_id)
                            if fk in queued_forks:
                                continue
                            queued_forks.add(fk)
                            tie_counter += 1
                            heapq.heappush(
                                fork_heap,
                                (margin - 0.6 * pass_frac, tie_counter, pref, alt_id, is_greedy),
                            )

                def _rollout_from(
                    *,
                    prefix_ids: list[int],
                    forced_tok: int | None,
                    use_greedy_kv: bool,
                    temp: float,
                    alpha_eff: float,
                ) -> tuple[
                    list[int],
                    list[str],
                    list[tuple[float, tuple[int, ...], int]],
                    list[tuple[torch.Tensor, torch.Tensor]],
                ]:
                    tok_ids = list(prefix_ids)
                    tok_names = [TYPED_VOCAB_NAMES[t] for t in tok_ids]
                    alts: list[tuple[float, tuple[int, ...], int]] = []
                    if forced_tok is not None:
                        tok_ids.append(forced_tok)
                        tn = TYPED_VOCAB_NAMES[forced_tok]
                        tok_names.append(tn)
                        if tn == "return":
                            return tok_ids, tok_names, alts, base_kv
                        if (
                            not use_native_forward
                            and use_greedy_kv
                            and greedy_kv_final is not None
                            and len(prefix_ids) > 0
                        ):
                            keep_len = base_offset + len(prefix_ids)
                            kv_slice = [
                                (kv_k[:, :, :keep_len, :], kv_v[:, :, :keep_len, :])
                                for kv_k, kv_v in greedy_kv_final
                            ]
                            logits_np, kv_cur = _forward_kv_step(forced_tok, kv_slice, keep_len)
                            offset = keep_len + 1
                        elif len(prefix_ids) == 0:
                            logits_np, kv_cur = _forward_kv_step(forced_tok, base_kv, base_offset)
                            offset = base_offset + 1
                        else:
                            lg_all, kv_cur, offset = _forward_prefill(
                                h_p, sig_id, [TYPED_BOS_ID, *tok_ids]
                            )
                            logits_np = lg_all[-1]
                    else:
                        logits_np = init_np
                        kv_cur = base_kv
                        offset = base_offset

                    while len(tok_ids) < MAX_SEQ_LEN:
                        valid_ids, _ = pool.query_mask(task, tok_names, decode=False)
                        if not valid_ids:
                            break
                        pref_t = tuple(tok_ids)
                        adj = _apply_flex_logits(
                            logits_np,
                            valid_ids,
                            pref_t,
                            len(tok_ids),
                            fail_trie,
                            step_fail_counts,
                            total_fails,
                            flex_alpha=alpha_eff,
                        )
                        nxt = _masked_sample(adj, valid_ids, rng, temp)
                        if len(valid_ids) > 1:
                            chosen_l = float(logits_np[nxt])
                            ranked = sorted(
                                ((float(logits_np[v]), v) for v in valid_ids if v != nxt),
                                key=lambda pair: pair[0],
                                reverse=True,
                            )
                            for alt_l, alt_v in ranked[:2]:
                                margin = max(0.0, chosen_l - alt_l)
                                if margin <= 6.0:
                                    alts.append((margin, pref_t, alt_v))
                        tok_ids.append(nxt)
                        tn = TYPED_VOCAB_NAMES[nxt]
                        tok_names.append(tn)
                        if tn == "return":
                            break
                        logits_np, kv_cur = _forward_kv_step(nxt, kv_cur, offset)
                        offset += 1
                    return tok_ids, tok_names, alts, kv_cur

                def _eval_and_track(
                    t_ids: list[int],
                    t_names: list[str],
                    alts: list[tuple[float, tuple[int, ...], int]],
                    *,
                    is_greedy: bool,
                    push_to_heap: bool = True,
                ) -> tuple[bool, bool, float]:
                    key = tuple(t_ids)
                    if key in seen:
                        return False, False, 0.0
                    seen.add(key)
                    _, mod = pool.query_mask(task, t_names, decode=True)
                    is_valid = isinstance(mod, dict)
                    ok, pfrac = pool.score_cases_partial(mod, cases) if is_valid else (False, 0.0)
                    if not ok:
                        _record_failure(
                            t_ids, pfrac, alts, is_greedy=is_greedy, push_to_heap=push_to_heap
                        )
                    return is_valid, ok, pfrac

                # Attempt 1: Pure Greedy
                t_ids, t_names, t_alts, g_kv = _rollout_from(
                    prefix_ids=[],
                    forced_tok=None,
                    use_greedy_kv=False,
                    temp=0.0,
                    alpha_eff=0.0,
                )
                greedy_kv_final = g_kv
                g_valid, g_ok, _ = _eval_and_track(t_ids, t_names, t_alts, is_greedy=True)
                g_ms = (time.perf_counter() - t_task0) * 1000.0
                f_ok, f_att, f_ms = g_ok, 1, g_ms
                t2_ok, t2_att, t2_ms = g_ok, 1, g_ms

                # Turn-1 remaining K-1 FLEx attempts
                if not g_ok and args.k > 1:
                    n_fork_budget = min(4, max(0, args.k - 1))
                    for att_i in range(1, args.k):
                        f_att += 1
                        did_fork = False
                        if att_i <= n_fork_budget and fork_heap:
                            while fork_heap:
                                _, _, pref, alt_v, src_g = heapq.heappop(fork_heap)
                                if fail_trie.get(pref, {}).get(alt_v, 0) > 0:
                                    continue
                                t_ids, t_names, t_alts, _ = _rollout_from(
                                    prefix_ids=list(pref),
                                    forced_tok=alt_v,
                                    use_greedy_kv=src_g,
                                    temp=0.0 if att_i <= 2 else 0.2,
                                    alpha_eff=args.flex_alpha,
                                )
                                did_fork = True
                                break
                        if not did_fork:
                            prog_temp = args.temperature + 0.12 * max(0, att_i - n_fork_budget - 1)
                            t_ids, t_names, t_alts, _ = _rollout_from(
                                prefix_ids=[],
                                forced_tok=None,
                                use_greedy_kv=False,
                                temp=min(0.95, prog_temp),
                                alpha_eff=args.flex_alpha,
                            )
                        _, ok, _ = _eval_and_track(t_ids, t_names, t_alts, is_greedy=False)
                        if ok:
                            f_ok = True
                            t2_ok = True
                            break
                    f_ms = (time.perf_counter() - t_task0) * 1000.0
                    t2_att, t2_ms = f_att, f_ms

                # Turn-2 Execution-Guided Repair
                if not f_ok and args.turn2_k > 0 and failed_trajs:
                    ranked_t1 = sorted(failed_trajs, key=lambda item: item[0], reverse=True)
                    t2_heap: list[tuple[float, int, tuple[int, ...], int]] = []
                    for rank_i, (pf, _, alts) in enumerate(ranked_t1[:3]):
                        for margin, pref, alt_v in alts:
                            if fail_trie.get(pref, {}).get(alt_v, 0) > 0:
                                continue
                            fk = (pref, alt_v)
                            if fk in queued_forks:
                                continue
                            queued_forks.add(fk)
                            tie_counter += 1
                            heapq.heappush(
                                t2_heap,
                                (margin - 2.0 * pf + 0.35 * rank_i, tie_counter, pref, alt_v),
                            )
                    while fork_heap:
                        prio, tid_h, pref, alt_v, _ = heapq.heappop(fork_heap)
                        heapq.heappush(t2_heap, (prio + 1.0, tid_h, pref, alt_v))
                    for att2 in range(args.turn2_k):
                        t2_att += 1
                        did_fork = False
                        while t2_heap:
                            _, _, pref, alt_v = heapq.heappop(t2_heap)
                            if fail_trie.get(pref, {}).get(alt_v, 0) > 0:
                                continue
                            t_ids, t_names, t_alts, _ = _rollout_from(
                                prefix_ids=list(pref),
                                forced_tok=alt_v,
                                use_greedy_kv=False,
                                temp=0.0 if att2 < 2 else 0.3,
                                alpha_eff=args.flex_alpha * 1.15,
                            )
                            did_fork = True
                            break
                        if not did_fork:
                            t_ids, t_names, t_alts, _ = _rollout_from(
                                prefix_ids=[],
                                forced_tok=None,
                                use_greedy_kv=False,
                                temp=min(0.95, args.temperature + 0.25),
                                alpha_eff=args.flex_alpha * 1.25,
                            )
                        _, ok, _ = _eval_and_track(
                            t_ids, t_names, t_alts, is_greedy=False, push_to_heap=False
                        )
                        if ok:
                            t2_ok = True
                            break
                    t2_ms = (time.perf_counter() - t_task0) * 1000.0

                for bucket, valid_flag, ok_flag, att_n, ms_v in (
                    (gb, g_valid, g_ok, 1, g_ms),
                    (fb, g_valid, f_ok, f_att, f_ms),
                    (tb, g_valid, t2_ok, t2_att, t2_ms),
                ):
                    bucket["tasks"] += 1
                    if valid_flag:
                        bucket["valid"] += 1
                    if ok_flag:
                        bucket["solved"] += 1
                    bucket["attempts"].append(att_n)
                    bucket["ms"].append(ms_v)
                    bucket["by_family"][fam][1] += 1
                    if ok_flag:
                        bucket["by_family"][fam][0] += 1
                    if is_long:
                        bucket["long_total"] += 1
                        if ok_flag:
                            bucket["long_solved"] += 1

                if (idx_t + 1) % 40 == 0 or (idx_t + 1) == len(tasks):
                    print(
                        f"  [{sk}] {idx_t + 1:03d}/{len(tasks)} "
                        f"G={gb['solved']} F={fb['solved']} T2={tb['solved']} "
                        f"valid={gb['valid']}/{gb['tasks']} "
                        f"({time.perf_counter() - t_start:.1f}s)",
                        flush=True,
                    )

            is_algo = sk == "algo_160"
            greedy_results[sk] = _finalize_suite(gb, is_greedy=True, include_algo_long=is_algo)
            flex_results[sk] = _finalize_suite(fb, is_greedy=False, include_algo_long=is_algo)
            t2_results[sk] = _finalize_suite(tb, is_greedy=False, include_algo_long=is_algo)
    finally:
        pool.close()

    g_tot = sum(greedy_results[k]["solved"] for k in suite_order[:5])
    f_tot = sum(flex_results[k]["solved"] for k in suite_order[:5])
    t2_tot = sum(t2_results[k]["solved"] for k in suite_order[:5])
    payload: dict[str, Any] = {
        "schema_version": 1,
        "arch": "flagship_native_macro_cloud_eval",
        "source_model": source_model,
        "backbone_family": backbone_family,
        "layer_split": layer_split,
        "n_layers": n_layers,
        "d_model": d_model,
        "vocab_size": TYPED_VOCAB_SIZE,
        "max_seq_len": MAX_SEQ_LEN,
        "prompt_conditioning": cond_mode,
        "max_prompt_len": max_prompt_len,
        "num_think_tokens": n_think,
        "add_special_tokens": add_special_tokens,
        "native_wasm_head": {
            "train": {
                "eval_only_checkpoint": args.head_ckpt.name,
                "arch": meta.get("arch", "qwen25_native_wasm_head_v1"),
                "backbone_family": backbone_family,
                "d_model": d_model,
                "layer_split": layer_split,
                "n_layers": n_layers,
                "vocab_size": TYPED_VOCAB_SIZE,
                "max_sigs": MAX_SIGS,
                "lora_rank": lora_rank,
                "lora_alpha": lora_alpha,
                "lora_targets": list(lora_targets),
                "num_think_tokens": n_think,
                "prompt_conditioning": cond_mode,
                "max_prompt_len": max_prompt_len,
                "add_special_tokens": add_special_tokens,
            },
            **greedy_results,
            "flex_best_of_k": flex_results,
            "turn2_flex_repair": t2_results,
        },
        "totals_256": {"greedy": g_tot, "flex_bo8": f_tot, "turn2_flex": t2_tot},
        "total_seconds": round(time.perf_counter() - t_start, 2),
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    print(
        f"DONE {source_model}: Greedy={g_tot}/256 FLEx-Bo{args.k}={f_tot}/256 "
        f"T2={t2_tot}/256 Ext={greedy_results['external_transfer_40']['solved']}/"
        f"{flex_results['external_transfer_40']['solved']}/"
        f"{t2_results['external_transfer_40']['solved']} "
        f"({payload['total_seconds']:.1f}s)",
        flush=True,
    )
    if args.upload_results:
        from report_upload import upload_report

        upload_report(args.out, args.hf_push_repo, args.hf_push_path, repo_type="model")


if __name__ == "__main__":
    main()
