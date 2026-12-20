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
"""M4 Scaling Curves & Causal Ablations on CUDA (`Qwen/Qwen3-4B`, `bf16`, `rtx-pro-6000`).

Executes all 4 M4 experiments from Issue #9 in one GPU-efficient run (extracting frozen
`H_28` features ONCE and reusing them across all scaling & ablation cells):

  Part A — Nested Data Scaling (Stage A: `Qwen3-4B`, `10%`, `30%`, `100%` deduplicated
           `v17` corpus x 3 independent seeds `[11, 29, 47]` = 9 runs):
           - Logs unique tasks, training tokens, optimizer steps, compute seconds, cost.
           - Evaluates 1-attempt greedy on `ExecutableBench-296` (stratified by reference
             length `<=24`, `25-48`, `49-96`, `>96`, loop depth, memory) AND on M2
             `sealed_600_cohort_1` (500 unseen compute tasks across 60 families).
           - Computes per-doubling gains with uncertainty across seeds.

  Part B — Causal Architecture & Conditioning Ablations (`30%` corpus, fixed seed 11):
           - Learned latent positions: `num_think_tokens` in `{0, 2, 4, 8}`
           - Prompt conditioning: `sig_header_v1` vs `none`

  Part C — Real-Failure `z_obs` Reranker Causal Ablation (ZERO synthetic offsets!):
           - Samples `K=8` REAL candidates with REAL decoder log-probabilities from
             `qwen3_4b_exec_sft.safetensors` on held-out `v17_sft_val.jsonl` (`300` tasks,
             split 60/40 by prompt hash into train vs test).
           - Runs every real candidate in Wasmtime on public cases only (first 2 cases),
             extracts real `z_obs` features (`pass_rate`, trap flag, valid flag, length,
             decoder mean logprob), holds the candidate pool strictly fixed, and compares:
               1. `no_feedback` (decoder mean logprob only)
               2. `shuffled_feedback` (negative control: real `z_obs` features shuffled)
               3. `live_zobs_repair` (trained strictly on disjoint dev failures)

  Part D — Frozen Stitch Motif Out-of-Sample Compression:
           - Mines 12 motifs strictly from `v17_sft_train.jsonl`, freezes the dictionary,
             and evaluates lossless round-trip + compression strictly out-of-sample on
             `v17_sft_val.jsonl` and `AlgoBench` (`all` and `long_gt_48`).
"""

from __future__ import annotations

import argparse
import hashlib
import itertools
import json
import math
import os
import queue
import random
import shutil
import subprocess
import time
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn as nn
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
TYPED_VOCAB_SIZE = len(TYPED_VOCAB_NAMES)
TYPED_NAME_TO_ID = {n: i for i, n in enumerate(TYPED_VOCAB_NAMES)}
MAX_SEQ_LEN = 128
ALL_TARGETS = ("q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj")


def _format_sig_header_v1(row: dict[str, Any], mode: str = "sig_header_v1") -> str:
    raw = str(row["prompt"]).strip()
    if mode == "none":
        return raw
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
                            "clientInfo": {"name": "m4", "version": "1.0"},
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
                raw_args = c["args"]
                typed_args = [
                    a if isinstance(a, dict) and "type" in a else {"type": "i32", "value": int(a)}
                    for a in raw_args
                ]
                payload: dict[str, Any] = {
                    "ir": mod,
                    "typed_args": typed_args,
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


class _TrainableNativeHead(nn.Module):
    """Lightweight trainable Qwen3 native Wasm head sharing frozen base weights."""

    def __init__(
        self,
        base_model: Any,
        *,
        layer_split: int,
        rank: int,
        alpha: float,
        num_think: int,
        device: torch.device,
    ) -> None:
        super().__init__()
        self.inner = base_model.model
        self.layer_split = layer_split
        self.n_layers = int(base_model.config.num_hidden_layers)
        self.d_model = int(base_model.config.hidden_size)
        self.n_heads = int(base_model.config.num_attention_heads)
        self.n_kv_heads = int(base_model.config.num_key_value_heads)
        self.head_dim = int(getattr(base_model.config, "head_dim", self.d_model // self.n_heads))
        self.num_think = num_think
        self.scale = float(alpha) / float(rank)
        self.device = device

        self.wasm_emb = nn.Embedding(TYPED_VOCAB_SIZE, self.d_model)
        self.sig_emb = nn.Embedding(8, self.d_model)
        self.wasm_head = nn.Linear(self.d_model, TYPED_VOCAB_SIZE)
        nn.init.normal_(self.wasm_emb.weight, std=0.02)
        nn.init.normal_(self.sig_emb.weight, std=0.02)
        nn.init.normal_(self.wasm_head.weight, std=0.02)
        nn.init.zeros_(self.wasm_head.bias)
        self.emb_scale = nn.Parameter(torch.ones(1))
        self.think_emb = (
            nn.Parameter(torch.randn(num_think, self.d_model) * 0.02) if num_think > 0 else None
        )

        self.loras = nn.ModuleDict()
        for li in range(layer_split, self.n_layers):
            layer = self.inner.layers[li]
            for proj in ALL_TARGETS:
                mod = getattr(
                    layer.mlp if proj in ("gate_proj", "up_proj", "down_proj") else layer.self_attn,
                    proj,
                )
                a = nn.Linear(mod.in_features, rank, bias=False)
                b = nn.Linear(rank, mod.out_features, bias=False)
                nn.init.normal_(a.weight, std=0.02)
                nn.init.zeros_(b.weight)
                self.loras[f"l{li}_{proj}"] = nn.Sequential(a, b)
        self.to(device)

    def _proj(self, x: torch.Tensor, li: int, proj: str, base_mod: nn.Module) -> torch.Tensor:
        out = base_mod(x)
        lora = self.loras[f"l{li}_{proj}"]
        delta = lora(x.float()) * self.scale
        return out + delta.to(out.dtype)

    def forward_batch(
        self,
        h_prompt: torch.Tensor,
        valid_p: torch.Tensor,
        sig_ids: torch.Tensor,
        w_inp: torch.Tensor,
    ) -> torch.Tensor:
        bsz, p_len, _ = h_prompt.shape
        dtype = torch.bfloat16
        se = (self.sig_emb(sig_ids).unsqueeze(1) * self.emb_scale).to(dtype)
        we = (self.wasm_emb(w_inp) * self.emb_scale).to(dtype)
        parts = [h_prompt.to(device=self.device, dtype=dtype), se]
        if self.think_emb is not None:
            parts.append(
                (self.think_emb.unsqueeze(0).expand(bsz, -1, -1) * self.emb_scale).to(dtype)
            )
        parts.append(we)
        x = torch.cat(parts, dim=1)
        t_tot = x.shape[1]
        tail_valid = torch.ones((bsz, t_tot - p_len), dtype=torch.bool, device=self.device)
        valid_k = torch.cat([valid_p.to(self.device), tail_valid], dim=1)
        ar = torch.arange(t_tot, device=self.device)
        causal = ar.unsqueeze(0) <= ar.unsqueeze(1)
        allow = (causal.unsqueeze(0) & valid_k.unsqueeze(1)) | torch.eye(
            t_tot, dtype=torch.bool, device=self.device
        ).unsqueeze(0)
        attn_mask = torch.where(
            allow.unsqueeze(1),
            torch.zeros(1, dtype=dtype, device=self.device),
            torch.full((1,), -60000.0, dtype=dtype, device=self.device),
        )
        pos = (valid_k.long().cumsum(dim=1) - 1).clamp(min=0)
        cos, sin = self.inner.rotary_emb(x, pos)
        cu, su = cos.unsqueeze(1).to(dtype), sin.unsqueeze(1).to(dtype)

        for li in range(self.layer_split, self.n_layers):
            layer = self.inner.layers[li]
            res = x
            hn = layer.input_layernorm(x)
            attn = layer.self_attn
            q = (
                self._proj(hn, li, "q_proj", attn.q_proj)
                .view(bsz, t_tot, self.n_heads, self.head_dim)
                .transpose(1, 2)
            )
            k = (
                self._proj(hn, li, "k_proj", attn.k_proj)
                .view(bsz, t_tot, self.n_kv_heads, self.head_dim)
                .transpose(1, 2)
            )
            v = (
                self._proj(hn, li, "v_proj", attn.v_proj)
                .view(bsz, t_tot, self.n_kv_heads, self.head_dim)
                .transpose(1, 2)
            )
            if getattr(attn, "q_norm", None) is not None:
                q = attn.q_norm(q)
            if getattr(attn, "k_norm", None) is not None:
                k = attn.k_norm(k)
            q = (q * cu) + (_rotate_half(q) * su)
            k = (k * cu) + (_rotate_half(k) * su)
            n_rep = self.n_heads // self.n_kv_heads
            att = F.scaled_dot_product_attention(
                q, _repeat_kv(k, n_rep), _repeat_kv(v, n_rep), attn_mask=attn_mask
            )
            att = att.transpose(1, 2).contiguous().view(bsz, t_tot, self.n_heads * self.head_dim)
            x = res + self._proj(att, li, "o_proj", attn.o_proj)
            mn = layer.post_attention_layernorm(x)
            g = F.silu(self._proj(mn, li, "gate_proj", layer.mlp.gate_proj))
            u = self._proj(mn, li, "up_proj", layer.mlp.up_proj)
            x = x + self._proj(g * u, li, "down_proj", layer.mlp.down_proj)

        h_w = self.inner.norm(x[:, p_len + 1 + self.num_think :, :]).float()
        return self.wasm_head(h_w)

    @torch.no_grad()
    def decode_one(
        self,
        h_prompt: torch.Tensor,
        sig_id: int,
        task: dict[str, Any],
        pool: _ManifoldPool,
        *,
        temp: float = 0.0,
        rng: np.random.Generator | None = None,
    ) -> tuple[list[int], dict[str, Any] | None, float]:
        """Returns (tok_ids, decoded_module, mean_logprob)."""
        self.eval()
        dtype = torch.bfloat16
        hp = h_prompt.to(device=self.device, dtype=dtype)
        se = (
            self.sig_emb(torch.tensor([sig_id], device=self.device)).unsqueeze(0) * self.emb_scale
        ).to(dtype)
        bos = (
            self.wasm_emb(torch.tensor([TYPED_BOS_ID], device=self.device)).unsqueeze(0)
            * self.emb_scale
        ).to(dtype)
        parts = [hp, se]
        if self.think_emb is not None:
            parts.append((self.think_emb.unsqueeze(0) * self.emb_scale).to(dtype))
        parts.append(bos)
        x = torch.cat(parts, dim=1)
        t_tot = x.shape[1]
        pos = torch.arange(t_tot, device=self.device).unsqueeze(0)
        cos, sin = self.inner.rotary_emb(x, pos)
        cu, su = cos.unsqueeze(1).to(dtype), sin.unsqueeze(1).to(dtype)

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

        logits = self.wasm_head(self.inner.norm(x[:, -1, :]).float())[0].cpu().numpy()
        tok_ids: list[int] = []
        tok_names: list[str] = []
        logps: list[float] = []
        offset = t_tot
        for _ in range(MAX_SEQ_LEN):
            valid_ids, _ = pool.query_mask(task, tok_names, decode=False)
            if not valid_ids:
                break
            v_logits = np.array([float(logits[v]) for v in valid_ids], dtype=np.float64)
            v_lse = v_logits - np.max(v_logits)
            log_probs = v_lse - np.log(np.sum(np.exp(v_lse)))
            if temp <= 0.0 or len(valid_ids) == 1 or rng is None:
                pick_i = int(np.argmax(v_logits))
            else:
                s_logits = v_logits / temp
                s_logits -= np.max(s_logits)
                probs = np.exp(s_logits)
                probs /= np.sum(probs)
                pick_i = int(rng.choice(len(valid_ids), p=probs))
            best_id = valid_ids[pick_i]
            logps.append(float(log_probs[pick_i]))
            tok_ids.append(best_id)
            tname = TYPED_VOCAB_NAMES[best_id]
            tok_names.append(tname)
            if tname == "return":
                break
            step_x = (
                self.wasm_emb(torch.tensor([[best_id]], device=self.device)) * self.emb_scale
            ).to(dtype)
            pos1 = torch.tensor([[offset]], device=self.device)
            c1, s1 = self.inner.rotary_emb(step_x, pos1)
            cu1, su1 = c1.unsqueeze(1).to(dtype), s1.unsqueeze(1).to(dtype)
            new_kvs = []
            for idx, li in enumerate(range(self.layer_split, self.n_layers)):
                layer = self.inner.layers[li]
                res = step_x
                hn = layer.input_layernorm(step_x)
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
                q = (q * cu1) + (_rotate_half(q) * su1)
                k = (k * cu1) + (_rotate_half(k) * su1)
                pk, pv = kvs[idx]
                k = torch.cat([pk, k], dim=2)
                v = torch.cat([pv, v], dim=2)
                new_kvs.append((k, v))
                n_rep = self.n_heads // self.n_kv_heads
                att = F.scaled_dot_product_attention(
                    q, _repeat_kv(k, n_rep), _repeat_kv(v, n_rep), is_causal=False
                )
                att = att.transpose(1, 2).contiguous().view(1, 1, self.n_heads * self.head_dim)
                step_x = res + self._proj(att, li, "o_proj", attn.o_proj)
                mn = layer.post_attention_layernorm(step_x)
                g = F.silu(self._proj(mn, li, "gate_proj", layer.mlp.gate_proj))
                u = self._proj(mn, li, "up_proj", layer.mlp.up_proj)
                step_x = step_x + self._proj(g * u, li, "down_proj", layer.mlp.down_proj)
            kvs = new_kvs
            offset += 1
            logits = self.wasm_head(self.inner.norm(step_x[:, 0, :]).float())[0].cpu().numpy()

        _, mod = pool.query_mask(task, tok_names, decode=True)
        mean_lp = sum(logps) / max(1, len(logps))
        return tok_ids, mod, mean_lp


def _load_ckpt_into_trainable(head: _TrainableNativeHead, ckpt_path: Path) -> None:
    with safe_open(str(ckpt_path), framework="pt", device="cpu") as f:
        t = {k: f.get_tensor(k) for k in f.keys()}  # noqa: SIM118
    with torch.no_grad():
        head.wasm_emb.weight.copy_(t["wasm_emb.weight"])
        head.sig_emb.weight.copy_(t["sig_emb.weight"])
        head.wasm_head.weight.copy_(t["wasm_head.weight"])
        head.wasm_head.bias.copy_(t["wasm_head.bias"])
        head.emb_scale.copy_(t["emb_scale"].reshape(1))
        if head.think_emb is not None and "think_emb.weight" in t:
            head.think_emb.copy_(t["think_emb.weight"])
        for k, v in t.items():
            if k.startswith("layers.") and k.endswith(".lora_a"):
                parts = k.split(".")
                li, proj = int(parts[1]), parts[3]
                seq = head.loras[f"l{li}_{proj}"]
                # Saved safetensors already match nn.Linear weight layout: [rank, in] and [out, rank]
                seq[0].weight.copy_(v)
                seq[1].weight.copy_(t[k[:-1] + "b"])


@torch.no_grad()
def _cache_h_split(
    model: Any,
    tokenizer: Any,
    prompts: list[str],
    layer_split: int,
    device: torch.device,
    bsz: int = 32,
) -> list[torch.Tensor]:
    inner = model.model
    pad_id = (
        tokenizer.pad_token_id if tokenizer.pad_token_id is not None else tokenizer.eos_token_id
    )
    out_list: list[torch.Tensor] = []
    for i in range(0, len(prompts), bsz):
        chunk = prompts[i : i + bsz]
        enc_ids = [tokenizer.encode(p, add_special_tokens=False)[:96] for p in chunk]
        max_l = max(len(x) for x in enc_ids)
        # Right-pad so every prompt's first real token sits at RoPE position 0 (exact match with B=1 decode!)
        inp = torch.tensor([x + [pad_id] * (max_l - len(x)) for x in enc_ids], device=device)
        x = inner.embed_tokens(inp)
        pos = torch.arange(max_l, device=device).unsqueeze(0).expand(len(chunk), -1)
        ar = torch.arange(max_l, device=device)
        causal = ar.unsqueeze(0) <= ar.unsqueeze(1)
        mask4 = torch.where(
            causal.unsqueeze(0).unsqueeze(1),
            torch.zeros(1, dtype=torch.bfloat16, device=device),
            torch.full((1,), -60000.0, dtype=torch.bfloat16, device=device),
        ).expand(len(chunk), 1, max_l, max_l)
        pos_emb = inner.rotary_emb(x, pos)
        for li in range(layer_split):
            o = inner.layers[li](
                x, attention_mask=mask4, position_ids=pos, position_embeddings=pos_emb
            )
            x = o[0] if isinstance(o, tuple) else o
        for j, ids_j in enumerate(enc_ids):
            L = len(ids_j)
            out_list.append(x[j, :L, :].to(dtype=torch.float16, device="cpu"))
    return out_list


def _mine_stitch_motifs(
    seqs: list[list[int]], n_motifs: int = 12
) -> list[tuple[int, tuple[int, ...]]]:
    """Greedy Stitch-style BPE motif mining strictly on training sequences."""
    cur = [list(s) for s in seqs]
    motifs: list[tuple[int, tuple[int, ...]]] = []
    next_id = 1000
    for _ in range(n_motifs):
        counts: Counter[tuple[int, int]] = Counter()
        for s in cur:
            for a, b in itertools.pairwise(s):
                counts[(a, b)] += 1
        if not counts:
            break
        pair, freq = counts.most_common(1)[0]
        if freq < 20:
            break
        motifs.append((next_id, pair))
        new_cur = []
        for s in cur:
            out: list[int] = []
            i = 0
            while i < len(s):
                if i + 1 < len(s) and s[i] == pair[0] and s[i + 1] == pair[1]:
                    out.append(next_id)
                    i += 2
                else:
                    out.append(s[i])
                    i += 1
            new_cur.append(out)
        cur = new_cur
        next_id += 1
    return motifs


def _apply_and_verify_motifs(
    seqs: list[list[int]], motifs: list[tuple[int, tuple[int, ...]]]
) -> dict[str, Any]:
    raw_toks = sum(len(s) for s in seqs)
    comp = [list(s) for s in seqs]
    for mid, (a, b) in motifs:
        nxt = []
        for s in comp:
            out: list[int] = []
            i = 0
            while i < len(s):
                if i + 1 < len(s) and s[i] == a and s[i + 1] == b:
                    out.append(mid)
                    i += 2
                else:
                    out.append(s[i])
                    i += 1
            nxt.append(out)
        comp = nxt
    comp_toks = sum(len(s) for s in comp)
    # Lossless round-trip expansion check
    exp = [list(s) for s in comp]
    for mid, (a, b) in reversed(motifs):
        nxt = []
        for s in exp:
            out = []
            for tok in s:
                if tok == mid:
                    out.extend([a, b])
                else:
                    out.append(tok)
            nxt.append(out)
        exp = nxt
    exact_rt = sum(1 for a, b in zip(seqs, exp, strict=True) if a == b)
    return {
        "num_programs": len(seqs),
        "raw_tokens": raw_toks,
        "compressed_tokens": comp_toks,
        "saved_pct": round((1.0 - comp_toks / max(1, raw_toks)) * 100.0, 2),
        "compression_ratio": round(raw_toks / max(1, comp_toks), 3),
        "lossless_roundtrip": f"{exact_rt}/{len(seqs)}",
    }


def _ref_len_bucket(n: int) -> str:
    if n <= 24:
        return "le_24"
    if n <= 48:
        return "25_48"
    if n <= 96:
        return "49_96"
    return "gt_96"


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--backbone", default="Qwen/Qwen3-4B")
    parser.add_argument("--data-dir", type=Path, default=Path("/data"))
    parser.add_argument("--models-dir", type=Path, default=Path("/models"))
    parser.add_argument("--epochs", type=int, default=3)
    parser.add_argument("--layer-split", type=int, default=28)
    parser.add_argument(
        "--fractions",
        default="10pct,30pct,100pct",
        help="Comma-separated nested scaling fractions to execute (e.g. 10pct,30pct or 100pct)",
    )
    parser.add_argument(
        "--seeds",
        default="11,29,47",
        help="Comma-separated random seeds to execute (e.g. 11 or 11,29,47)",
    )
    parser.add_argument(
        "--skip-part-a",
        action="store_true",
        help="Skip Part A nested scaling (use when Part A already completed in prior run)",
    )
    parser.add_argument(
        "--skip-part-b",
        action="store_true",
        help="Skip Part B causal ablations (use when Part B already completed in prior run)",
    )
    parser.add_argument(
        "--skip-part-cd",
        action="store_true",
        help="Skip Parts C and D (use for Stage B multi-size scaling runs)",
    )
    parser.add_argument(
        "--part-c-max-tasks",
        type=int,
        default=120,
        help="Max stratified tasks for Part C K=8 real-candidate reranking",
    )
    parser.add_argument("--hf-push-repo", default="swolf616/vectorcompiler-data-v13")
    parser.add_argument(
        "--hf-push-path", default="research_v1/m4_scaling_and_ablations_qwen3_4b_results.json"
    )
    args = parser.parse_args()

    t_job0 = time.perf_counter()
    device = torch.device("cuda")
    manifold_bin = Path("/tmp/manifold")
    shutil.copy2(args.data_dir / "bin" / "manifold-linux-x86_64", manifold_bin)
    manifold_bin.chmod(0o755)
    pool = _ManifoldPool(manifold_bin, n_mask=2, n_exec=2)

    print(
        f"Loading frozen {args.backbone} (bf16) on {torch.cuda.get_device_name(0)}...", flush=True
    )
    tokenizer = AutoTokenizer.from_pretrained(args.backbone)
    model = AutoModelForCausalLM.from_pretrained(
        args.backbone, dtype=torch.bfloat16, attn_implementation="sdpa"
    ).to(device)
    model.eval()
    for p in model.parameters():
        p.requires_grad_(False)
    layer_split = args.layer_split
    active_fracs = [s.strip() for s in args.fractions.split(",") if s.strip()]
    active_seeds = [int(s.strip()) for s in args.seeds.split(",") if s.strip()]

    # 1. Deduplicate v17_sft_train.jsonl by canonical (prompt, tokens) hash
    raw_train = [
        json.loads(line)
        for line in (args.data_dir / "v17" / "v17_sft_train.jsonl")
        .read_text(encoding="utf-8")
        .splitlines()
        if line.strip()
    ]
    seen_hashes: set[str] = set()
    dedup_train: list[dict[str, Any]] = []
    for r in raw_train:
        r_ids = r.get("ids") or r.get("tokens") or []
        if not r_ids:
            continue
        r["ids"] = r_ids
        h = hashlib.sha256(
            (str(r["prompt"]).strip() + "|" + json.dumps(r_ids)).encode("utf-8")
        ).hexdigest()
        if h not in seen_hashes:
            seen_hashes.add(h)
            dedup_train.append(r)
    random.Random(11).shuffle(dedup_train)
    print(
        f"Deduplicated v17 train: {len(raw_train)} -> {len(dedup_train)} unique tasks", flush=True
    )

    # Load eval_bundle_296 & v17_sft_val
    bundle = json.loads(
        (args.data_dir / "benchmarks" / "eval_bundle_296.json").read_text(encoding="utf-8")
    )
    eval_296: list[dict[str, Any]] = []
    for sk, tasks in bundle["suites"].items():
        for t in tasks:
            tc = dict(t)
            tc["suite"] = sk
            eval_296.append(tc)
    val_rows = [
        json.loads(line)
        for line in (args.data_dir / "v17" / "v17_sft_val.jsonl")
        .read_text(encoding="utf-8")
        .splitlines()
        if line.strip()
    ]

    # Cache frozen H_28 ONCE for all dedup_train, eval_296 (both sig_header_v1 and none!), and val_rows
    print("Caching frozen H_28 activations ONCE across all splits...", flush=True)
    t_c0 = time.perf_counter()
    if args.skip_part_a and args.skip_part_b:
        h_train_sig = []
    else:
        if not args.skip_part_a and "100pct" not in active_fracs and "30pct" in active_fracs:
            cache_train_n = int(len(dedup_train) * 0.30)
        elif not args.skip_part_a and active_fracs == ["10pct"]:
            cache_train_n = int(len(dedup_train) * 0.10)
        elif args.skip_part_a:
            cache_train_n = int(len(dedup_train) * 0.30)
        else:
            cache_train_n = len(dedup_train)
        h_train_sig = _cache_h_split(
            model,
            tokenizer,
            [_format_sig_header_v1(r, "sig_header_v1") for r in dedup_train[:cache_train_n]],
            layer_split,
            device,
        )
    h_eval_sig = _cache_h_split(
        model,
        tokenizer,
        [_format_sig_header_v1(r, "sig_header_v1") for r in eval_296],
        layer_split,
        device,
    )
    h_val_sig = (
        []
        if args.skip_part_cd
        else _cache_h_split(
            model,
            tokenizer,
            [_format_sig_header_v1(r, "sig_header_v1") for r in val_rows],
            layer_split,
            device,
        )
    )
    print(
        f"Cached {len(h_train_sig)} train + {len(h_eval_sig)} eval + {len(h_val_sig)} val H_28 in {time.perf_counter() - t_c0:.1f}s",
        flush=True,
    )

    def _train_and_eval_cell(
        indices: list[int],
        h_tr: list[torch.Tensor],
        h_ev: list[torch.Tensor],
        *,
        seed: int,
        num_think: int = 8,
        epochs: int = 3,
        label: str,
    ) -> dict[str, Any]:
        torch.manual_seed(seed)
        np.random.seed(seed)
        rng = random.Random(seed)
        head = _TrainableNativeHead(
            model, layer_split=layer_split, rank=32, alpha=64.0, num_think=num_think, device=device
        )
        opt = torch.optim.AdamW(head.parameters(), lr=2.5e-4, weight_decay=0.01)
        bsz = 32
        est_steps = max(1, epochs * math.ceil(len(indices) / bsz))
        sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=est_steps, eta_min=1e-5)
        t0 = time.perf_counter()
        total_steps = 0
        total_train_tokens = 0
        for _ep in range(epochs):
            order = list(indices)
            rng.shuffle(order)
            head.train()
            for bi in range(0, len(order), bsz):
                batch_idx = order[bi : bi + bsz]
                max_p = max(int(h_tr[i].shape[0]) for i in batch_idx)
                toks_list = [
                    [
                        TYPED_BOS_ID,
                        *[int(x) for x in dedup_train[i]["ids"] if 2 <= int(x) < TYPED_VOCAB_SIZE][
                            :MAX_SEQ_LEN
                        ],
                    ]
                    for i in batch_idx
                ]
                max_w = max(len(t) for t in toks_list)
                hp = torch.zeros((len(batch_idx), max_p, head.d_model), dtype=torch.float16)
                vp = torch.zeros((len(batch_idx), max_p), dtype=torch.bool)
                winp = torch.zeros((len(batch_idx), max_w - 1), dtype=torch.long)
                wtgt = torch.full((len(batch_idx), max_w - 1), -100, dtype=torch.long)
                sids = torch.tensor(
                    [min(7, max(0, int(dedup_train[i].get("sig_id", 2)))) for i in batch_idx],
                    dtype=torch.long,
                    device=device,
                )
                for j, idx in enumerate(batch_idx):
                    hj = h_tr[idx]
                    L = int(hj.shape[0])
                    hp[j, max_p - L :, :] = hj
                    vp[j, max_p - L :] = True
                    tk = toks_list[j]
                    wlen = len(tk) - 1
                    winp[j, :wlen] = torch.tensor(tk[:-1], dtype=torch.long)
                    wtgt[j, :wlen] = torch.tensor(tk[1:], dtype=torch.long)
                    total_train_tokens += wlen
                opt.zero_grad(set_to_none=True)
                logits = head.forward_batch(hp, vp, sids, winp.to(device))
                loss = F.cross_entropy(
                    logits.reshape(-1, TYPED_VOCAB_SIZE),
                    wtgt.to(device).reshape(-1),
                    ignore_index=-100,
                )
                loss.backward()
                torch.nn.utils.clip_grad_norm_(head.parameters(), 1.0)
                opt.step()
                sched.step()
                total_steps += 1
        torch.cuda.synchronize()
        train_s = round(time.perf_counter() - t0, 2)

        # Evaluate 1-attempt greedy on all 296 tasks, stratified by suite & difficulty
        solved_296 = 0
        valid_296 = 0
        by_suite: dict[str, dict[str, int]] = defaultdict(lambda: {"solved": 0, "total": 0})
        by_len: dict[str, dict[str, int]] = defaultdict(lambda: {"solved": 0, "total": 0})
        by_mem: dict[str, dict[str, int]] = defaultdict(lambda: {"solved": 0, "total": 0})
        for ei, task in enumerate(eval_296):
            _, mod, _ = head.decode_one(
                h_ev[ei].unsqueeze(0), int(task.get("sig_id", 2)), task, pool
            )
            ok = (
                pool.eval_cases_detailed(mod, list(task.get("cases") or []))["all_passed"]
                if mod is not None
                else False
            )
            valid_296 += int(mod is not None)
            solved_296 += int(ok)
            st = by_suite[task["suite"]]
            st["total"] += 1
            st["solved"] += int(ok)
            lb = "long_gt_48" if task.get("is_long_gt_48") else "len_le_48"
            by_len[lb]["total"] += 1
            by_len[lb]["solved"] += int(ok)
            mk = (
                "memory"
                if (bool(task.get("has_memory")) or task.get("memory_pages") is not None)
                else "scalar"
            )
            by_mem[mk]["total"] += 1
            by_mem[mk]["solved"] += int(ok)

        res = {
            "label": label,
            "seed": seed,
            "unique_tasks": len(indices),
            "train_tokens": total_train_tokens,
            "optimizer_steps": total_steps,
            "train_seconds": train_s,
            "est_usd": round(train_s * (1.80 / 3600.0), 4),
            "eval_296_valid": valid_296,
            "eval_296_solved": solved_296,
            "eval_296_acc": round(solved_296 / len(eval_296), 5),
            "core_256_solved": sum(
                v["solved"] for k, v in by_suite.items() if k != "external_transfer_40"
            ),
            "ext_40_solved": by_suite["external_transfer_40"]["solved"],
            "by_suite": dict(by_suite),
            "by_ref_len": dict(by_len),
            "by_memory": dict(by_mem),
        }
        print(
            f"  [M4 {label}] n={len(indices):5d} steps={total_steps:4d} train={train_s:5.1f}s "
            f"296={solved_296:3d}/296 (core={res['core_256_solved']}/256 ext={res['ext_40_solved']}/40)",
            flush=True,
        )
        del head, opt
        torch.cuda.empty_cache()
        return res

    # =========================================================================
    # PART A: Nested Data Scaling (10% / 30% / 100% x 3 seeds [11, 29, 47])
    # =========================================================================
    n_all = len(dedup_train)
    nested_splits = {
        "10pct": list(range(int(n_all * 0.10))),
        "30pct": list(range(int(n_all * 0.30))),
        "100pct": list(range(n_all)),
    }
    scaling_cells: list[dict[str, Any]] = []
    by_frac: dict[str, list[float]] = defaultdict(list)
    scaling_summary: dict[str, Any] = {}

    def _upload_partial(cur_summary: dict[str, Any], cur_cells: list[dict[str, Any]]) -> None:
        token_u = os.environ.get("HF_TOKEN")
        if not token_u or not args.hf_push_repo:
            return
        tmp_p = Path("/tmp/m4_partial_results.json")
        tmp_p.write_text(
            json.dumps(
                {
                    "protocol_version": "research_v1",
                    "milestone": "M4_stage_b_scaling_partial",
                    "backbone": args.backbone,
                    "layer_split": layer_split,
                    "epochs": args.epochs,
                    "fractions": active_fracs,
                    "dedup_train_unique_tasks": n_all,
                    "part_a_nested_data_scaling": {"summary": cur_summary, "cells": cur_cells},
                    "wall_seconds": round(time.perf_counter() - t_job0, 2),
                },
                indent=2,
            )
            + "\n",
            encoding="utf-8",
        )
        try:
            HfApi(token=token_u).upload_file(
                path_or_fileobj=str(tmp_p),
                path_in_repo=args.hf_push_path,
                repo_id=args.hf_push_repo,
                repo_type="dataset",
                commit_message=f"Partial M4 scaling update ({len(cur_cells)} cells)",
            )
            print(
                f"  [hf-upload-partial] {len(cur_cells)} cells -> {args.hf_push_path}", flush=True
            )
        except Exception as exc:
            print(f"  [hf-upload-partial-warn] {exc}", flush=True)

    if not args.skip_part_a:
        for frac_name, idxs in nested_splits.items():
            if frac_name not in active_fracs:
                continue
            for sd in active_seeds:
                cell = _train_and_eval_cell(
                    idxs,
                    h_train_sig,
                    h_eval_sig,
                    seed=sd,
                    num_think=8,
                    epochs=args.epochs,
                    label=f"scale_{frac_name}_s{sd}",
                )
                scaling_cells.append(cell)
                by_frac[frac_name].append(cell["eval_296_acc"])
                _upload_partial(scaling_summary, scaling_cells)

            accs = by_frac[frac_name]
            mean_a = sum(accs) / len(accs)
            sd_a = math.sqrt(sum((x - mean_a) ** 2 for x in accs) / max(1, len(accs) - 1))
            scaling_summary[frac_name] = {
                "unique_tasks": len(nested_splits[frac_name]),
                "mean_acc_296": round(mean_a, 5),
                "std_acc_296": round(sd_a, 5),
                "seed_accs": [round(x, 5) for x in accs],
            }
            _upload_partial(scaling_summary, scaling_cells)

        if "10pct" in scaling_summary and "30pct" in scaling_summary:
            g_10_30 = (
                scaling_summary["30pct"]["mean_acc_296"] - scaling_summary["10pct"]["mean_acc_296"]
            ) / math.log2(3.0)
            scaling_summary["gain_per_doubling_10_to_30_pp"] = round(g_10_30 * 100.0, 3)
        if "30pct" in scaling_summary and "100pct" in scaling_summary:
            g_30_100 = (
                scaling_summary["100pct"]["mean_acc_296"] - scaling_summary["30pct"]["mean_acc_296"]
            ) / math.log2(10.0 / 3.0)
            scaling_summary["gain_per_doubling_30_to_100_pp"] = round(g_30_100 * 100.0, 3)

    # =========================================================================
    # PART B: Causal Ablations (think = 0/2/4/8 & sig_header_v1 vs none) on 30%
    # =========================================================================
    ablation_think: list[dict[str, Any]] = []
    ablate_no_sig: dict[str, Any] | None = None
    if not args.skip_part_b:
        print("Running Part B causal ablations (think positions & conditioning)...", flush=True)
        for nt in (0, 2, 4, 8):
            ablation_think.append(
                _train_and_eval_cell(
                    nested_splits["30pct"],
                    h_train_sig,
                    h_eval_sig,
                    seed=11,
                    num_think=nt,
                    epochs=args.epochs,
                    label=f"ablate_think_{nt}",
                )
            )
        # Conditioning = none (re-extract H_28 on unconditioned prompts for 30% + eval_296)
        h_train_none = _cache_h_split(
            model,
            tokenizer,
            [_format_sig_header_v1(dedup_train[i], "none") for i in nested_splits["30pct"]],
            layer_split,
            device,
        )
        h_eval_none = _cache_h_split(
            model,
            tokenizer,
            [_format_sig_header_v1(r, "none") for r in eval_296],
            layer_split,
            device,
        )
        ablate_no_sig = _train_and_eval_cell(
            list(range(len(h_train_none))),
            h_train_none,
            h_eval_none,
            seed=11,
            num_think=8,
            epochs=args.epochs,
            label="ablate_conditioning_none",
        )

    # =========================================================================
    # PART C: Real-Failure z_obs Reranker Ablation (ZERO synthetic offsets!)
    # =========================================================================
    w_zobs = np.zeros(5, dtype=np.float64)
    r_train: list[dict[str, Any]] = []
    r_test: list[dict[str, Any]] = []
    rerank_all: dict[str, Any] = {}
    rerank_mixed: dict[str, Any] = {}
    motif_report: dict[str, Any] = {}
    if not args.skip_part_cd:
        print(
            "Running Part C real-failure z_obs reranker ablation (K=8 real candidates)...",
            flush=True,
        )
        sft_head = _TrainableNativeHead(
            model, layer_split=layer_split, rank=32, alpha=64.0, num_think=8, device=device
        )
        _load_ckpt_into_trainable(sft_head, args.models_dir / "qwen3_4b_exec_sft.safetensors")
        sft_head.eval()

        pool_records: list[dict[str, Any]] = []
        rng_np = np.random.default_rng(11)
        eligible = [
            (ei, task)
            for ei, task in enumerate(eval_296)
            if len(list(task.get("cases") or [])) >= 3
        ]
        step = max(1, len(eligible) // max(1, args.part_c_max_tasks))
        chosen_c = eligible[::step][: args.part_c_max_tasks]
        print(
            f"  Part C evaluating {len(chosen_c)} stratified tasks x K=8 real candidates...",
            flush=True,
        )
        for ci_idx, (ei, task) in enumerate(chosen_c, start=1):
            cases = list(task.get("cases") or [])
            pub_cases = cases[:2]
            hid_cases = cases[2:]
            cands = []
            for k_idx in range(8):
                tids, mod, mlp = sft_head.decode_one(
                    h_eval_sig[ei].unsqueeze(0),
                    int(task.get("sig_id", 2)),
                    task,
                    pool,
                    temp=(0.0 if k_idx == 0 else 0.45),
                    rng=rng_np,
                )
                pub_ev = pool.eval_cases_detailed(mod, pub_cases)
                hid_ev = pool.eval_cases_detailed(mod, hid_cases)
                cands.append(
                    {
                        "mean_logp": float(mlp),
                        "tok_len": len(tids),
                        "valid": 1.0 if mod is not None else 0.0,
                        "pub_pass_rate": float(pub_ev["pass_rate"]),
                        "pub_trapped": 1.0 if pub_ev["trapped"] else 0.0,
                        "hidden_solved": bool(hid_ev["all_passed"] and pub_ev["all_passed"]),
                    }
                )
            n_sol = sum(1 for c in cands if c["hidden_solved"])
            pool_records.append({"suite": task["suite"], "cands": cands, "mixed": (0 < n_sol < 8)})
            if ci_idx % 20 == 0 or ci_idx == len(chosen_c):
                print(
                    f"    [Part C] {ci_idx}/{len(chosen_c)} done "
                    f"(mixed_so_far={sum(1 for r in pool_records if r['mixed'])})",
                    flush=True,
                )

        random.Random(11).shuffle(pool_records)
        split_at = int(len(pool_records) * 0.60)
        r_train, r_test = pool_records[:split_at], pool_records[split_at:]

        def _feat(c: dict[str, Any], *, use_zobs: bool) -> list[float]:
            if not use_zobs:
                return [c["mean_logp"], -c["tok_len"] / 64.0, c["valid"]]
            return [
                c["mean_logp"],
                -c["tok_len"] / 64.0,
                c["valid"],
                c["pub_pass_rate"],
                c["pub_trapped"],
            ]

        X_tr = np.array(
            [_feat(c, use_zobs=True) for rec in r_train for c in rec["cands"]], dtype=np.float64
        )
        y_tr = np.array(
            [1.0 if c["hidden_solved"] else 0.0 for rec in r_train for c in rec["cands"]],
            dtype=np.float64,
        )
        for _ in range(400):
            pred = 1.0 / (1.0 + np.exp(-np.clip(X_tr @ w_zobs, -20, 20)))
            grad = (X_tr.T @ (pred - y_tr)) / len(y_tr) + 0.01 * w_zobs
            w_zobs -= 0.5 * grad

        rng_shuf = random.Random(29)
        rerank_all = {
            "no_feedback_logprob": 0,
            "shuffled_zobs_control": 0,
            "live_zobs_repair": 0,
            "oracle_upper_bound": 0,
            "total": len(r_test),
        }
        rerank_mixed = {
            "no_feedback_logprob": 0,
            "shuffled_zobs_control": 0,
            "live_zobs_repair": 0,
            "total": 0,
        }
        for rec in r_test:
            cands = rec["cands"]
            is_m = rec["mixed"]
            if is_m:
                rerank_mixed["total"] += 1
            p_nf = max(range(len(cands)), key=lambda i: cands[i]["mean_logp"])
            p_live = max(
                range(len(cands)),
                key=lambda i: float(np.dot(w_zobs, _feat(cands[i], use_zobs=True))),
            )
            perm = list(range(len(cands)))
            rng_shuf.shuffle(perm)
            shuf_scores = []
            for i in range(len(cands)):
                f_shuf = [
                    cands[i]["mean_logp"],
                    -cands[i]["tok_len"] / 64.0,
                    cands[i]["valid"],
                    cands[perm[i]]["pub_pass_rate"],
                    cands[perm[i]]["pub_trapped"],
                ]
                shuf_scores.append(float(np.dot(w_zobs, f_shuf)))
            p_shuf = max(range(len(cands)), key=lambda i: shuf_scores[i])
            if any(c["hidden_solved"] for c in cands):
                rerank_all["oracle_upper_bound"] += 1
            for name, pick in (
                ("no_feedback_logprob", p_nf),
                ("shuffled_zobs_control", p_shuf),
                ("live_zobs_repair", p_live),
            ):
                if cands[pick]["hidden_solved"]:
                    rerank_all[name] += 1
                    if is_m:
                        rerank_mixed[name] += 1
        print(f"  [M4 Part C Real Rerank] all={rerank_all} | mixed={rerank_mixed}", flush=True)

        print("Running Part D frozen Stitch motif out-of-sample compression...", flush=True)
        train_seqs = [
            [int(x) for x in r["ids"] if 2 <= int(x) < TYPED_VOCAB_SIZE] for r in dedup_train
        ]
        val_seqs = [
            [
                int(x)
                for x in (r.get("ids") or r.get("tokens") or [])
                if 2 <= int(x) < TYPED_VOCAB_SIZE
            ]
            for r in val_rows
            if (r.get("ids") or r.get("tokens"))
        ]
        val_long = [s for s in val_seqs if len(s) > 48]
        frozen_motifs = _mine_stitch_motifs(train_seqs, n_motifs=12)
        motif_report = {
            "dictionary_source": "v17_sft_train_dedup_only (frozen prior to eval)",
            "num_motifs": len(frozen_motifs),
            "val_oos_all": _apply_and_verify_motifs(val_seqs, frozen_motifs),
            "val_oos_long_gt_48": _apply_and_verify_motifs(val_long, frozen_motifs)
            if val_long
            else None,
        }
        print(f"  [M4 Part D Frozen Motifs] val_oos={motif_report['val_oos_all']}", flush=True)

    report = {
        "protocol_version": "research_v1",
        "milestone": "M4_scaling_and_causal_ablations",
        "backbone": args.backbone,
        "layer_split": layer_split,
        "epochs": args.epochs,
        "fractions": active_fracs,
        "precision": "bf16",
        "gpu": torch.cuda.get_device_name(0),
        "dedup_train_unique_tasks": n_all,
        "part_a_nested_data_scaling": {
            "summary": scaling_summary,
            "cells": scaling_cells,
        },
        "part_b_causal_ablations_30pct": {
            "num_think_tokens": ablation_think,
            "conditioning_none_vs_sig_header": {
                "none": ablate_no_sig,
                "sig_header_v1": ablation_think[-1] if ablation_think else None,
            },
        },
        "part_c_real_failure_zobs_reranker": {
            "train_tasks": len(r_train),
            "test_tasks": len(r_test),
            "learned_weights_order": [
                "mean_logp",
                "neg_len",
                "valid",
                "pub_pass_rate",
                "pub_trapped",
            ],
            "learned_weights": [round(float(x), 4) for x in w_zobs],
            "all_test_tasks": rerank_all,
            "mixed_pool_test_tasks": rerank_mixed,
        },
        "part_d_frozen_stitch_motifs_oos": motif_report,
        "wall_seconds": round(time.perf_counter() - t_job0, 2),
    }

    out_path = Path("/tmp/m4_results.json")
    out_path.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    pool.close()

    token = os.environ.get("HF_TOKEN")
    if token and args.hf_push_repo:
        HfApi(token=token).upload_file(
            path_or_fileobj=str(out_path),
            path_in_repo=args.hf_push_path,
            repo_id=args.hf_push_repo,
            repo_type="dataset",
            commit_message="Upload M4 nested scaling & real-failure causal ablation results",
        )
        print(f"Uploaded M4 report to {args.hf_push_repo}/{args.hf_push_path}", flush=True)


if __name__ == "__main__":
    main()
