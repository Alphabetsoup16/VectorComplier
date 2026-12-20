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
"""Priority 4A: Real-Failure z_obs Reranking on FLEx-Diversified Candidate Pools (`Qwen/Qwen3-4B`).

Generates K=8 REAL candidates per task using `qwen3_4b_exec_sft.safetensors` with real
KV-cached FLEx prefix-forking + failure-repulsion (`flex_alpha=2.2`, `step_beta=0.25`)
driven STRICTLY by PUBLIC cases (`cases[:2]`). Zero hidden-case feedback during generation!

After all K=8 candidates are frozen, evaluates hidden cases (`cases[2:]`) offline, holds
the candidate pool fixed, and compares:
  1. `greedy_attempt_0`
  2. `no_feedback_logprob`
  3. `shuffled_zobs_control` (permute `pub_pass_rate` & `pub_trapped` across candidates)
  4. `live_zobs_repair` (L2 logistic scorer trained strictly on disjoint 60% train split)
  5. `oracle_upper_bound` (`pass@8` on fixed pool)
"""

from __future__ import annotations

import argparse
import json
import math
import os
import queue
import random
import shutil
import subprocess
import time
from collections import defaultdict
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn.functional as F
from huggingface_hub import HfApi
from safetensors import safe_open
from transformers import AutoModelForCausalLM, AutoTokenizer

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
    "i32_div_s",
    "i32_rem_s",
    "i32_div_u",
    "i32_rem_u",
    "local_get_4",
    "local_set_4",
    "local_get_5",
    "local_set_5",
    "for_l1_lt_p0",
    "for_l1_lt_p1",
    "for_l2_lt_p0",
    "for_l2_lt_p1",
    "for_l3_lt_p0",
    "for_l3_lt_p1",
    "load_u8_p0_l1",
    "load_i32_p0_l1",
    "load_i32_p0_l2",
    "load_i64_p0_l1",
    "store_u8_p0_l1",
    "acc_add_l1",
    "acc_add_l2",
    "acc_xor_l1",
    "acc_xor_l2",
)
TYPED_NAME_TO_ID = {n: i for i, n in enumerate(TYPED_VOCAB_NAMES)}
MAX_SEQ_LEN = 128


def _format_sig_header_v1(row: dict[str, Any]) -> str:
    raw = str(row["prompt"]).strip()
    ptypes = [str(p) for p in (row.get("param_types") or ["i32"])]
    rtype = str(row.get("result_type") or "i32")
    locs = [str(x) for x in (row.get("locals") or [])]
    has_mem = bool(row.get("has_memory")) or (row.get("memory_pages") is not None)
    parts = [f"fn({','.join(ptypes)})->{rtype}"]
    if locs:
        parts.append(f"loc[{len(ptypes)}..{len(ptypes) + len(locs) - 1}]:{','.join(locs)}")
    if has_mem:
        parts.append("mem")
    if row.get("helpers"):
        hl = []
        for idx, h in enumerate(row["helpers"]):
            sig = h["sig"] if isinstance(h.get("sig"), dict) else h
            hp = ",".join(str(x) for x in (sig.get("params") or []))
            hr = str((sig.get("results") or ["i32"])[0])
            hl.append(f"h{idx}({hp})->{hr}")
        parts.append("help:" + ";".join(hl))
    if row.get("imports"):
        il = []
        for idx, imp in enumerate(row["imports"]):
            sig = imp.get("sig")
            if isinstance(sig, dict):
                ip = ",".join(str(x) for x in (sig.get("params") or []))
                ir = str((sig.get("results") or ["i32"])[0])
            else:
                ip = ",".join(["i32"] * int(imp.get("params", 1)))
                ir = str(imp.get("result", "i32"))
            il.append(f"i{idx}:{imp.get('name') or f'i{idx}'}({ip})->{ir}")
        parts.append("imp:" + ";".join(il))
    return f"[{' '.join(parts)}] {raw}"


class _ManifoldPool:
    def __init__(self, binary: Path, *, n_mask: int = 2, n_exec: int = 2) -> None:
        self._mask_procs: list[subprocess.Popen[str]] = []
        self._exec_procs: list[subprocess.Popen[str]] = []
        self._mask_q: queue.Queue[subprocess.Popen[str]] = queue.Queue()
        self._exec_q: queue.Queue[subprocess.Popen[str]] = queue.Queue()
        env = {**os.environ, "RUST_LOG": "error"}
        for _ in range(n_mask):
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
        for _ in range(n_exec):
            p = subprocess.Popen(
                [str(binary), "mcp"],
                stdin=subprocess.PIPE,
                stdout=subprocess.PIPE,
                stderr=subprocess.DEVNULL,
                text=True,
                bufsize=1,
                env=env,
            )
            assert p.stdin is not None and p.stdout is not None
            p.stdin.write(
                json.dumps(
                    {
                        "jsonrpc": "2.0",
                        "id": 1,
                        "method": "initialize",
                        "params": {
                            "protocolVersion": "2024-11-05",
                            "capabilities": {},
                            "clientInfo": {"name": "m4-flex", "version": "1.0"},
                        },
                    }
                )
                + "\n"
            )
            p.stdin.flush()
            p.stdout.readline()
            p.stdin.write(
                json.dumps({"jsonrpc": "2.0", "method": "notifications/initialized"}) + "\n"
            )
            p.stdin.flush()
            self._exec_procs.append(p)
            self._exec_q.put(p)

    def close(self) -> None:
        for p in (*self._mask_procs, *self._exec_procs):
            try:
                if p.stdin:
                    p.stdin.close()
                p.wait(timeout=3)
            except Exception:
                p.kill()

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
            f_helpers = [h["sig"] if isinstance(h.get("sig"), dict) else h for h in (helpers or [])]
            f_imports = []
            for imp in imports or []:
                if isinstance(imp.get("params"), int):
                    f_imports.append(imp)
                else:
                    sig = imp.get("sig") or {}
                    f_imports.append(
                        {
                            "module": imp["module"],
                            "name": imp["name"],
                            "params": len(sig.get("params") or []),
                            "result": str((sig.get("results") or ["i32"])[0]),
                        }
                    )
            req = {
                "mode": "typed_wasm",
                "param_types": list(task["param_types"]),
                "result_type": str(task["result_type"]),
                "num_locals": len(locs),
                "locals": locs,
                "allow_memory": has_mem,
                "max_body_tokens": MAX_SEQ_LEN,
                "max_control_depth": 6,
                "imports": f_imports,
                "helpers": f_helpers,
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
            ids = [
                TYPED_NAME_TO_ID[n]
                for n in (res.get("valid_token_names") or [])
                if n in TYPED_NAME_TO_ID
            ]
            mod = res.get("module") if isinstance(res.get("module"), dict) else None
            if mod is not None:
                if helpers:
                    mod["helpers"] = helpers
                if imports:
                    mod["imports"] = imports
            return ids, mod
        finally:
            self._mask_q.put(proc)

    def eval_cases_detailed(
        self, mod: dict[str, Any] | None, cases: list[dict[str, Any]]
    ) -> dict[str, Any]:
        if not isinstance(mod, dict) or not cases:
            return {
                "all_passed": False,
                "pass_rate": 0.0,
                "trapped": False,
                "passed": 0,
                "total": len(cases),
            }
        proc = self._exec_q.get()
        try:
            assert proc.stdin is not None and proc.stdout is not None
            has_imp = bool(mod.get("imports"))
            passed = 0
            trapped = False
            for ci, c in enumerate(cases, start=10):
                t_args = [
                    a if isinstance(a, dict) and "type" in a else {"type": "i32", "value": int(a)}
                    for a in c["args"]
                ]
                payload: dict[str, Any] = {
                    "ir": mod,
                    "typed_args": t_args,
                    "fuel": 300_000,
                    "link_builtin": has_imp,
                    "trace": False,
                }
                if c.get("memory_hex") is not None:
                    payload["memory_hex"] = c["memory_hex"]
                if c.get("read_memory_len") is not None:
                    payload["read_memory_len"] = int(c["read_memory_len"])
                if c.get("expect_memory_hex") is not None:
                    payload["expect_memory_hex"] = str(c["expect_memory_hex"])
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
                res = json.loads(line).get("result") or {}
                out = res.get("structuredContent")
                if not isinstance(out, dict):
                    for item in res.get("content") or []:
                        if isinstance(item, dict) and item.get("type") == "text":
                            try:
                                out = json.loads(item["text"])
                                break
                            except Exception:
                                pass
                if not isinstance(out, dict) or not out.get("ok") or out.get("trapped"):
                    if isinstance(out, dict) and out.get("trapped"):
                        trapped = True
                    continue
                if c.get("expect_memory_hex") is not None:
                    if (
                        str(out.get("memory_hex") or "").lower()
                        == str(c["expect_memory_hex"]).lower()
                    ):
                        passed += 1
                    continue
                got = out.get("result_scalar") or {}
                want = c.get("expect")
                gv = got.get("value")
                if gv is None:
                    continue
                if isinstance(want, dict):
                    ty, wv = want.get("type"), want.get("value")
                    if (
                        got.get("type") == ty
                        and wv is not None
                        and (
                            (ty in ("i32", "i64") and int(gv) == int(wv))
                            or (ty not in ("i32", "i64") and abs(float(gv) - float(wv)) <= 1e-5)
                        )
                    ):
                        passed += 1
                else:
                    if gv == want:
                        passed += 1
            return {
                "all_passed": passed == len(cases),
                "pass_rate": passed / len(cases),
                "trapped": trapped,
                "passed": passed,
                "total": len(cases),
            }
        finally:
            self._exec_q.put(proc)


def _rotate_half(x: torch.Tensor) -> torch.Tensor:
    return torch.cat((-x[..., x.shape[-1] // 2 :], x[..., : x.shape[-1] // 2]), dim=-1)


def _repeat_kv(x: torch.Tensor, n_rep: int) -> torch.Tensor:
    if n_rep == 1:
        return x
    b, nkv, t, hd = x.shape
    return x[:, :, None, :, :].expand(b, nkv, n_rep, t, hd).reshape(b, nkv * n_rep, t, hd)


class _FlexNativeHead:
    def __init__(self, base_model: Any, ckpt_path: Path, device: torch.device) -> None:
        self.device = device
        with safe_open(str(ckpt_path), framework="pt", device="cpu") as f:
            meta = dict(f.metadata() or {})
            t = {k: f.get_tensor(k) for k in f.keys()}  # noqa: SIM118
        self.layer_split = int(meta["layer_split"])
        self.n_think = int(meta.get("num_think_tokens", 0))
        self.lora_rank = int(meta["lora_rank"])
        self.lora_alpha = float(meta["lora_alpha"])
        self.inner = base_model.model
        self.n_layers = int(base_model.config.num_hidden_layers)
        self.d_model = int(base_model.config.hidden_size)
        self.n_heads = int(base_model.config.num_attention_heads)
        self.n_kv_heads = int(base_model.config.num_key_value_heads)
        self.head_dim = int(getattr(base_model.config, "head_dim", self.d_model // self.n_heads))
        self.wasm_emb = t["wasm_emb.weight"].to(device=device, dtype=torch.bfloat16)
        self.sig_emb = t["sig_emb.weight"].to(device=device, dtype=torch.bfloat16)
        self.wasm_head_w = t["wasm_head.weight"].to(device=device, dtype=torch.float32)
        self.wasm_head_b = t["wasm_head.bias"].to(device=device, dtype=torch.float32)
        self.emb_scale = t["emb_scale"].to(device=device, dtype=torch.bfloat16).reshape(1)
        self.think_emb = (
            t["think_emb.weight"].to(device=device, dtype=torch.bfloat16)
            if self.n_think > 0
            else None
        )
        self.loras: dict[tuple[int, str], tuple[torch.Tensor, torch.Tensor]] = {}
        scale = self.lora_alpha / self.lora_rank
        for k, v in t.items():
            if k.startswith("layers.") and k.endswith(".lora_a"):
                parts = k.split(".")
                li, proj = int(parts[1]), parts[3]
                self.loras[(li, proj)] = (
                    v.T.contiguous().to(device=device, dtype=torch.bfloat16),
                    t[k[:-1] + "b"].T.contiguous().to(device=device, dtype=torch.bfloat16) * scale,
                )

    def _proj(self, x: torch.Tensor, li: int, proj: str, mod: torch.nn.Module) -> torch.Tensor:
        out = mod(x)
        pair = self.loras.get((li, proj))
        if pair is not None:
            out = out + (x @ pair[0]) @ pair[1]
        return out

    @torch.no_grad()
    def _prefill_kv(
        self, h_prompt: torch.Tensor, sig_id: int
    ) -> tuple[np.ndarray, list[tuple[torch.Tensor, torch.Tensor]], int]:
        se = self.sig_emb[sig_id : sig_id + 1].unsqueeze(0) * self.emb_scale
        bos = self.wasm_emb[TYPED_BOS_ID : TYPED_BOS_ID + 1].unsqueeze(0) * self.emb_scale
        parts = [h_prompt.to(device=self.device, dtype=torch.bfloat16), se]
        if self.think_emb is not None:
            parts.append(self.think_emb.unsqueeze(0) * self.emb_scale)
        parts.append(bos)
        x = torch.cat(parts, dim=1)
        t_tot = int(x.shape[1])
        pos = torch.arange(t_tot, device=self.device).unsqueeze(0)
        cos, sin = self.inner.rotary_emb(x, pos)
        cu, su = cos.unsqueeze(1).to(x.dtype), sin.unsqueeze(1).to(x.dtype)
        kvs: list[tuple[torch.Tensor, torch.Tensor]] = []
        for li in range(self.layer_split, self.n_layers):
            layer = self.inner.layers[li]
            res = x
            hn = layer.input_layernorm(x)
            attn = layer.self_attn
            q = (
                self._proj(hn, li, "q_proj", attn.q_proj)
                .view(1, t_tot, self.n_heads, self.head_dim)
                .transpose(1, 2)
            )
            k = (
                self._proj(hn, li, "k_proj", attn.k_proj)
                .view(1, t_tot, self.n_kv_heads, self.head_dim)
                .transpose(1, 2)
            )
            v = (
                self._proj(hn, li, "v_proj", attn.v_proj)
                .view(1, t_tot, self.n_kv_heads, self.head_dim)
                .transpose(1, 2)
            )
            if getattr(attn, "q_norm", None) is not None:
                q = attn.q_norm(q)
            if getattr(attn, "k_norm", None) is not None:
                k = attn.k_norm(k)
            q = (q * cu) + (_rotate_half(q) * su)
            k = (k * cu) + (_rotate_half(k) * su)
            kvs.append((k, v))
            n_rep = self.n_heads // self.n_kv_heads
            att = F.scaled_dot_product_attention(
                q, _repeat_kv(k, n_rep), _repeat_kv(v, n_rep), is_causal=True
            )
            att = att.transpose(1, 2).contiguous().view(1, t_tot, self.n_heads * self.head_dim)
            x = res + self._proj(att, li, "o_proj", attn.o_proj)
            mn = layer.post_attention_layernorm(x)
            g = F.silu(self._proj(mn, li, "gate_proj", layer.mlp.gate_proj))
            u = self._proj(mn, li, "up_proj", layer.mlp.up_proj)
            x = x + self._proj(g * u, li, "down_proj", layer.mlp.down_proj)
        logits = (
            (self.inner.norm(x[:, -1, :]).float() @ self.wasm_head_w.T + self.wasm_head_b)[0]
            .cpu()
            .numpy()
        )
        return logits, kvs, t_tot

    @torch.no_grad()
    def _step_kv(
        self, tok_id: int, kvs: list[tuple[torch.Tensor, torch.Tensor]], offset: int
    ) -> tuple[np.ndarray, list[tuple[torch.Tensor, torch.Tensor]]]:
        sx = self.wasm_emb[tok_id : tok_id + 1].unsqueeze(0) * self.emb_scale
        pos1 = torch.tensor([[offset]], device=self.device)
        c1, s1 = self.inner.rotary_emb(sx, pos1)
        cu, su = c1.unsqueeze(1).to(sx.dtype), s1.unsqueeze(1).to(sx.dtype)
        new_kvs = []
        for idx, li in enumerate(range(self.layer_split, self.n_layers)):
            layer = self.inner.layers[li]
            res = sx
            hn = layer.input_layernorm(sx)
            attn = layer.self_attn
            q = (
                self._proj(hn, li, "q_proj", attn.q_proj)
                .view(1, 1, self.n_heads, self.head_dim)
                .transpose(1, 2)
            )
            k = (
                self._proj(hn, li, "k_proj", attn.k_proj)
                .view(1, 1, self.n_kv_heads, self.head_dim)
                .transpose(1, 2)
            )
            v = (
                self._proj(hn, li, "v_proj", attn.v_proj)
                .view(1, 1, self.n_kv_heads, self.head_dim)
                .transpose(1, 2)
            )
            if getattr(attn, "q_norm", None) is not None:
                q = attn.q_norm(q)
            if getattr(attn, "k_norm", None) is not None:
                k = attn.k_norm(k)
            q = (q * cu) + (_rotate_half(q) * su)
            k = (k * cu) + (_rotate_half(k) * su)
            pk, pv = kvs[idx]
            k = torch.cat([pk, k], dim=2)
            v = torch.cat([pv, v], dim=2)
            new_kvs.append((k, v))
            n_rep = self.n_heads // self.n_kv_heads
            att = F.scaled_dot_product_attention(
                q, _repeat_kv(k, n_rep), _repeat_kv(v, n_rep), is_causal=False
            )
            att = att.transpose(1, 2).contiguous().view(1, 1, self.n_heads * self.head_dim)
            sx = res + self._proj(att, li, "o_proj", attn.o_proj)
            mn = layer.post_attention_layernorm(sx)
            g = F.silu(self._proj(mn, li, "gate_proj", layer.mlp.gate_proj))
            u = self._proj(mn, li, "up_proj", layer.mlp.up_proj)
            sx = sx + self._proj(g * u, li, "down_proj", layer.mlp.down_proj)
        logits = (
            (self.inner.norm(sx[:, 0, :]).float() @ self.wasm_head_w.T + self.wasm_head_b)[0]
            .cpu()
            .numpy()
        )
        return logits, new_kvs

    def _apply_flex_penalty(
        self,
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
        if flex_alpha <= 0.0 or total_fails <= 0:
            return logits_np
        adj = logits_np.copy()
        pc = fail_trie.get(prefix)
        if pc:
            for vid in valid_ids:
                cnt = pc.get(vid, 0)
                if cnt > 0:
                    adj[vid] -= flex_alpha * (1.0 + 0.5 * (cnt - 1))
        if step_beta > 0.0:
            sc = step_fail_counts.get(step_idx)
            if sc:
                inv_n = 1.0 / float(total_fails)
                for vid in valid_ids:
                    cnt = sc.get(vid, 0)
                    if cnt > 0:
                        adj[vid] -= step_beta * (cnt * inv_n)
        return adj

    @torch.no_grad()
    def generate_flex_pool_public_only(
        self,
        h_prompt: torch.Tensor,
        task: dict[str, Any],
        pub_cases: list[dict[str, Any]],
        pool: _ManifoldPool,
        *,
        flex_alpha: float = 2.2,
        step_beta: float = 0.25,
        seed: int = 11,
    ) -> list[dict[str, Any]]:
        """Collect K=8 REAL candidates using FLEx prefix-forking driven ONLY by `pub_cases`."""
        rng = np.random.default_rng(seed)
        sig_id = int(task.get("sig_id", 2))
        init_np, base_kv, base_off = self._prefill_kv(h_prompt, sig_id)
        fail_trie: dict[tuple[int, ...], dict[int, int]] = {}
        step_fail_counts: dict[int, dict[int, int]] = {}
        total_fails = 0
        cands: list[dict[str, Any]] = []
        g_toks: list[int] = []
        g_margins: list[tuple[float, int]] = []

        def _record_fail(seq: list[int]) -> None:
            nonlocal total_fails
            total_fails += 1
            for si, tid in enumerate(seq):
                pref = tuple(seq[:si])
                pm = fail_trie.setdefault(pref, {})
                pm[tid] = pm.get(tid, 0) + 1
                sm = step_fail_counts.setdefault(si, {})
                sm[tid] = sm.get(tid, 0) + 1

        for k_idx in range(8):
            logits_np = init_np
            kv_cur = base_kv
            offset = base_off
            tok_ids: list[int] = []
            tok_names: list[str] = []
            logps: list[float] = []

            if k_idx == 0:
                temp = 0.0
                fork_step = -1
                use_flex = False
            elif 1 <= k_idx <= 4:
                temp = 0.55
                # Uncertainty-guided fork around k_idx-th lowest margin step of Attempt 0
                fork_step = g_margins[k_idx - 1][1] if len(g_margins) >= k_idx else 0
                use_flex = True
            else:
                temp = (0.65, 0.80, 0.95)[k_idx - 5]
                fork_step = -1
                use_flex = True

            for step_i in range(MAX_SEQ_LEN):
                valid_ids, _ = pool.query_mask(task, tok_names, decode=False)
                if not valid_ids:
                    break
                # True unpenalized log-probs for honest reranker feature
                raw_vl = np.array([float(logits_np[v]) for v in valid_ids], dtype=np.float64)
                raw_lse = raw_vl - np.max(raw_vl)
                raw_log_probs = raw_lse - np.log(np.sum(np.exp(raw_lse)))

                if (
                    1 <= k_idx <= 4
                    and step_i < fork_step
                    and step_i < len(g_toks)
                    and g_toks[step_i] in valid_ids
                ):
                    best_id = g_toks[step_i]
                    pick_i = valid_ids.index(best_id)
                else:
                    adj = (
                        self._apply_flex_penalty(
                            logits_np,
                            valid_ids,
                            tuple(tok_ids),
                            step_i,
                            fail_trie,
                            step_fail_counts,
                            total_fails,
                            flex_alpha=flex_alpha,
                            step_beta=step_beta,
                        )
                        if use_flex
                        else logits_np.copy()
                    )
                    if (
                        1 <= k_idx <= 4
                        and step_i == fork_step
                        and step_i < len(g_toks)
                        and len(valid_ids) > 1
                    ):
                        adj[g_toks[step_i]] -= 100.0
                    vl = np.array([float(adj[v]) for v in valid_ids], dtype=np.float64)
                    if k_idx == 0:
                        if len(vl) > 1:
                            top2 = np.partition(vl, -2)[-2:]
                            g_margins.append((float(top2[1] - top2[0]), step_i))
                        pick_i = int(np.argmax(vl))
                    elif temp <= 0.0 or len(vl) == 1:
                        pick_i = int(np.argmax(vl))
                    else:
                        sl = vl / temp
                        sl -= np.max(sl)
                        probs = np.exp(sl)
                        probs /= np.sum(probs)
                        pick_i = int(rng.choice(len(valid_ids), p=probs))
                    best_id = valid_ids[pick_i]

                logps.append(float(raw_log_probs[pick_i]))
                tok_ids.append(best_id)
                tname = TYPED_VOCAB_NAMES[best_id]
                tok_names.append(tname)
                if tname == "return":
                    break
                logits_np, kv_cur = self._step_kv(best_id, kv_cur, offset)
                offset += 1

            if k_idx == 0:
                g_toks = list(tok_ids)
                g_margins.sort(key=lambda pair: pair[0])

            _, mod = pool.query_mask(task, tok_names, decode=True)
            pub_ev = pool.eval_cases_detailed(mod, pub_cases)
            if not pub_ev["all_passed"]:
                _record_fail(tok_ids)
            cands.append(
                {
                    "k_idx": k_idx,
                    "tok_ids": tok_ids,
                    "mod": mod,
                    "mean_logp": sum(logps) / max(1, len(logps)),
                    "tok_len": len(tok_ids),
                    "valid": 1.0 if mod is not None else 0.0,
                    "pub_pass_rate": float(pub_ev["pass_rate"]),
                    "pub_trapped": 1.0 if pub_ev["trapped"] else 0.0,
                    "pub_all_passed": bool(pub_ev["all_passed"]),
                }
            )
        return cands


@torch.no_grad()
def _extract_h_split(
    model: Any, tokenizer: Any, prompt: str, layer_split: int, device: torch.device
) -> torch.Tensor:
    inner = model.model
    ids = tokenizer.encode(prompt, add_special_tokens=False)[:96]
    x = inner.embed_tokens(torch.tensor([ids], device=device))
    pos = torch.arange(len(ids), device=device).unsqueeze(0)
    ar = torch.arange(len(ids), device=device)
    causal = ar.unsqueeze(0) <= ar.unsqueeze(1)
    mask4 = torch.where(
        causal.unsqueeze(0).unsqueeze(1),
        torch.zeros(1, dtype=x.dtype, device=device),
        torch.full((1,), -60000.0, dtype=x.dtype, device=device),
    )
    pos_emb = inner.rotary_emb(x, pos)
    for li in range(layer_split):
        o = inner.layers[li](x, attention_mask=mask4, position_ids=pos, position_embeddings=pos_emb)
        x = o[0] if isinstance(o, tuple) else o
    return x


def _mcnemar_exact(a: list[bool], b: list[bool]) -> dict[str, Any]:
    ao = sum(1 for x, y in zip(a, b, strict=True) if x and not y)
    bo = sum(1 for x, y in zip(a, b, strict=True) if y and not x)
    n = ao + bo
    if n == 0:
        p = 1.0
    else:
        k = min(ao, bo)
        p = min(1.0, 2.0 * sum(math.comb(n, i) for i in range(k + 1)) / (2**n))
    return {"a_only_wins": ao, "b_only_wins": bo, "exact_p": round(p, 6)}


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--backbone", default="Qwen/Qwen3-4B")
    parser.add_argument("--data-dir", type=Path, default=Path("/vcdata"))
    parser.add_argument("--models-dir", type=Path, default=Path("/vcmodels"))
    parser.add_argument("--max-tasks", type=int, default=120)
    parser.add_argument("--flex-alpha", type=float, default=2.2)
    parser.add_argument("--seed", type=int, default=11)
    parser.add_argument("--hf-push-repo", default="swolf616/vectorcompiler-data-v13")
    parser.add_argument(
        "--hf-push-path", default="research_v1/m4_flex_rerank_qwen3_4b_results.json"
    )
    args = parser.parse_args()

    t0 = time.perf_counter()
    device = torch.device("cuda")
    manifold_bin = Path("/tmp/manifold")
    shutil.copy2(args.data_dir / "bin" / "manifold-linux-x86_64", manifold_bin)
    manifold_bin.chmod(0o755)
    pool = _ManifoldPool(manifold_bin, n_mask=2, n_exec=2)

    tokenizer = AutoTokenizer.from_pretrained(args.backbone)
    model = AutoModelForCausalLM.from_pretrained(
        args.backbone, dtype=torch.bfloat16, attn_implementation="sdpa"
    ).to(device)
    model.eval()
    for p in model.parameters():
        p.requires_grad_(False)

    head = _FlexNativeHead(model, args.models_dir / "qwen3_4b_exec_sft.safetensors", device)
    bundle = json.loads(
        (args.data_dir / "benchmarks" / "eval_bundle_296.json").read_text(encoding="utf-8")
    )
    eligible: list[dict[str, Any]] = []
    for sk, tasks in bundle["suites"].items():
        for t in tasks:
            if len(list(t.get("cases") or [])) >= 3:
                tc = dict(t)
                tc["suite"] = sk
                eligible.append(tc)
    step = max(1, len(eligible) // max(1, args.max_tasks))
    chosen = eligible[::step][: args.max_tasks]
    print(
        f"Running M4 FLEx reranker ablation (flex_alpha={args.flex_alpha}) on {len(chosen)} tasks...",
        flush=True,
    )

    records: list[dict[str, Any]] = []
    uniq_counts: list[int] = []
    for idx, task in enumerate(chosen, start=1):
        cases = list(task["cases"])
        pub_cases, hid_cases = cases[:2], cases[2:]
        h_s = _extract_h_split(
            model, tokenizer, _format_sig_header_v1(task), head.layer_split, device
        )
        # Generate ALL K=8 candidates using ONLY public cases!
        raw_cands = head.generate_flex_pool_public_only(
            h_s, task, pub_cases, pool, flex_alpha=args.flex_alpha, seed=args.seed + idx
        )
        # Offline hidden-case scoring strictly AFTER candidate pool is frozen
        cands = []
        uniq = {tuple(c["tok_ids"]) for c in raw_cands}
        uniq_counts.append(len(uniq))
        for c in raw_cands:
            hid_ev = pool.eval_cases_detailed(c["mod"], hid_cases)
            cands.append(
                {
                    "k_idx": c["k_idx"],
                    "mean_logp": c["mean_logp"],
                    "tok_len": c["tok_len"],
                    "valid": c["valid"],
                    "pub_pass_rate": c["pub_pass_rate"],
                    "pub_trapped": c["pub_trapped"],
                    "hidden_solved": bool(hid_ev["all_passed"] and c["pub_all_passed"]),
                }
            )
        n_sol = sum(1 for c in cands if c["hidden_solved"])
        records.append(
            {"suite": task["suite"], "cands": cands, "mixed": (0 < n_sol < 8), "n_sol": n_sol}
        )
        if idx % 20 == 0 or idx == len(chosen):
            print(
                f"  [FLEx] {idx}/{len(chosen)} mixed={sum(1 for r in records if r['mixed'])} "
                f"mean_uniq={sum(uniq_counts) / len(uniq_counts):.2f}/8 "
                f"oracle_pass8={sum(1 for r in records if r['n_sol'] > 0)}/{idx}",
                flush=True,
            )

    random.Random(args.seed).shuffle(records)
    split_at = int(len(records) * 0.60)
    r_train, r_test = records[:split_at], records[split_at:]

    def _feat(c: dict[str, Any]) -> list[float]:
        return [
            c["mean_logp"],
            -c["tok_len"] / 64.0,
            c["valid"],
            c["pub_pass_rate"],
            c["pub_trapped"],
        ]

    X_tr = np.array([_feat(c) for rec in r_train for c in rec["cands"]], dtype=np.float64)
    y_tr = np.array(
        [1.0 if c["hidden_solved"] else 0.0 for rec in r_train for c in rec["cands"]],
        dtype=np.float64,
    )
    w_zobs = np.zeros(X_tr.shape[1], dtype=np.float64)
    for _ in range(500):
        pred = 1.0 / (1.0 + np.exp(-np.clip(X_tr @ w_zobs, -20, 20)))
        grad = (X_tr.T @ (pred - y_tr)) / max(1, len(y_tr)) + 0.01 * w_zobs
        w_zobs -= 0.5 * grad

    rng_shuf = random.Random(29)
    all_counts = {
        "greedy_attempt_0": 0,
        "no_feedback_logprob": 0,
        "shuffled_zobs_control": 0,
        "live_zobs_repair": 0,
        "oracle_upper_bound": 0,
        "total": len(r_test),
    }
    mixed_counts = {
        "greedy_attempt_0": 0,
        "no_feedback_logprob": 0,
        "shuffled_zobs_control": 0,
        "live_zobs_repair": 0,
        "total": 0,
    }
    flags: dict[str, list[bool]] = defaultdict(list)
    for rec in r_test:
        cands = rec["cands"]
        is_m = rec["mixed"]
        if is_m:
            mixed_counts["total"] += 1
        p_g0 = 0
        p_nf = max(range(len(cands)), key=lambda i: cands[i]["mean_logp"])
        p_live = max(range(len(cands)), key=lambda i: float(np.dot(w_zobs, _feat(cands[i]))))
        perm = list(range(len(cands)))
        rng_shuf.shuffle(perm)
        p_shuf = max(
            range(len(cands)),
            key=lambda i: float(
                np.dot(
                    w_zobs,
                    [
                        cands[i]["mean_logp"],
                        -cands[i]["tok_len"] / 64.0,
                        cands[i]["valid"],
                        cands[perm[i]]["pub_pass_rate"],
                        cands[perm[i]]["pub_trapped"],
                    ],
                )
            ),
        )
        if any(c["hidden_solved"] for c in cands):
            all_counts["oracle_upper_bound"] += 1
        for kname, pidx in (
            ("greedy_attempt_0", p_g0),
            ("no_feedback_logprob", p_nf),
            ("shuffled_zobs_control", p_shuf),
            ("live_zobs_repair", p_live),
        ):
            ok = bool(cands[pidx]["hidden_solved"])
            flags[kname].append(ok)
            all_counts[kname] += int(ok)
            if is_m:
                mixed_counts[kname] += int(ok)

    report = {
        "protocol_version": "research_v1",
        "milestone": "M4_part_c_flex_real_failure_zobs_reranker",
        "backbone": args.backbone,
        "checkpoint": "qwen3_4b_exec_sft.safetensors",
        "flex_alpha": args.flex_alpha,
        "step_beta": 0.25,
        "public_cases_only_during_generation": True,
        "total_tasks": len(records),
        "train_tasks": len(r_train),
        "test_tasks": len(r_test),
        "pool_diversity": {
            "mean_unique_programs_per_8": round(sum(uniq_counts) / max(1, len(uniq_counts)), 3),
            "mixed_pool_tasks_total": sum(1 for r in records if r["mixed"]),
            "oracle_pass8_total": sum(1 for r in records if r["n_sol"] > 0),
        },
        "learned_weights_order": ["mean_logp", "neg_len", "valid", "pub_pass_rate", "pub_trapped"],
        "learned_weights": [round(float(x), 4) for x in w_zobs],
        "all_test_tasks": all_counts,
        "mixed_pool_test_tasks": mixed_counts,
        "mcnemar_live_vs_no_feedback": _mcnemar_exact(
            flags["live_zobs_repair"], flags["no_feedback_logprob"]
        ),
        "mcnemar_live_vs_shuffled": _mcnemar_exact(
            flags["live_zobs_repair"], flags["shuffled_zobs_control"]
        ),
        "prior_temp045_control_reference": {
            "mixed_pool_test_tasks_total": 2,
            "all_test_tasks": {
                "no_feedback_logprob": 16,
                "shuffled_zobs_control": 16,
                "live_zobs_repair": 16,
                "oracle_upper_bound": 16,
                "total": 48,
            },
        },
        "wall_seconds": round(time.perf_counter() - t0, 2),
    }
    print(
        json.dumps(report["all_test_tasks"]),
        "| mixed:",
        json.dumps(report["mixed_pool_test_tasks"]),
        flush=True,
    )
    out_path = Path("/tmp/m4_flex_rerank_results.json")
    out_path.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    pool.close()

    token = os.environ.get("HF_TOKEN")
    if token and args.hf_push_repo:
        HfApi(token=token).upload_file(
            path_or_fileobj=str(out_path),
            path_in_repo=args.hf_push_path,
            repo_id=args.hf_push_repo,
            repo_type="dataset",
            commit_message="Upload M4 FLEx real-failure z_obs reranker ablation results",
        )
        print(f"Uploaded {args.hf_push_repo}/{args.hf_push_path}", flush=True)


if __name__ == "__main__":
    main()
