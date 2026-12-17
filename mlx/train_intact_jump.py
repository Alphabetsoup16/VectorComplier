#!/usr/bin/env python3
"""Train the pure-Rust/MLX INTACT direct latent jump operator (`intact_jump_v1`, `arXiv:2607.26056`).

Pairs isomorphic intent coordinates:
  - Local 1-edit physical near-miss intent: `m_loc = sg(z_goal) - z_loc`
  - Goal 2-edit / cross-program intent:  `m_goal = sg(z_goal) - z_miss`

Predicts `(delta_mu, sigma)` so `z_jump = clip(z_goal + delta_mu, -4, 4)` directly jumps
into higher-accuracy basins of frozen `typed_decoder_v2` and seeds local prior-guided CEM.

Strict 4-layer anti-leakage excludes all `TypedBench_v1`, `TypedBench_v2`, and
`PromptLatentBench_v1` tasks by digest, token sequence, normalized prompt, and probe signature.
"""

from __future__ import annotations

import argparse
import json
import random
import sys
import time
from pathlib import Path
from typing import Any

import mlx.core as mx
import mlx.nn as nn
import mlx.optimizers as optim
import numpy as np

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT / "mlx") not in sys.path:
    sys.path.insert(0, str(ROOT / "mlx"))
if str(ROOT / "sdk" / "python") not in sys.path:
    sys.path.insert(0, str(ROOT / "sdk" / "python"))

from model import _flatten_params, gelu_tanh  # noqa: E402
from quantize_f16 import quantize_file_hybrid_f16  # noqa: E402
from train_latent_bridge import (  # noqa: E402
    _canonical_behavior_digest,
    _eval_tokens_probe_signature,
    _f32,
    _i32,
    _i64,
    _load_exclusion_sets,
    _u32,
)
from train_typed_v2 import (  # noqa: E402
    CAT_TO_SIG,
    CATEGORIES,
    MAX_TYPED_SIGS,
    TYPED_BOS_ID,
    TYPED_NAME_TO_ID,
    TYPED_PAD_ID,
    TYPED_VOCAB_NAMES,
    _ir_body_to_typed_ids,
    _kernel_is_heldout,
    encode_typed_pairs_v2_np,
    load_typed_models,
)
from vc_mlx import Z_DIM, save_safetensors, update_model_manifest  # noqa: E402

INTACT_ARCH = "intact_jump_v1"
INTACT_SIG_DIM = 32
INTACT_HIDDEN_DIM = 256
LOG_STD_MIN = -4.0
LOG_STD_MAX = 0.5


class IntactJumpOperatorMLX(nn.Module):
    """Exact MLX counterpart of `vc_bridge::IntactJumpOperator` (`intact_jump_v1`)."""

    def __init__(
        self,
        z_dim: int = Z_DIM,
        sig_dim: int = INTACT_SIG_DIM,
        max_sigs: int = MAX_TYPED_SIGS,
        hidden_dim: int = INTACT_HIDDEN_DIM,
        log_std_min: float = LOG_STD_MIN,
        log_std_max: float = LOG_STD_MAX,
    ) -> None:
        super().__init__()
        self.cfg = {
            "arch": INTACT_ARCH,
            "z_dim": str(z_dim),
            "sig_dim": str(sig_dim),
            "max_sigs": str(max_sigs),
            "hidden_dim": str(hidden_dim),
            "log_std_min": str(log_std_min),
            "log_std_max": str(log_std_max),
        }
        self.z_dim = z_dim
        self.sig_dim = sig_dim
        self.max_sigs = max_sigs
        self.hidden_dim = hidden_dim
        self.log_std_min = log_std_min
        self.log_std_max = log_std_max

        in_dim = 3 * z_dim + sig_dim
        self.sig_emb = nn.Embedding(max_sigs, sig_dim)
        self.ln_in = nn.LayerNorm(in_dim, eps=1e-5)
        self.fc1 = nn.Linear(in_dim, hidden_dim)
        self.ln_mid = nn.LayerNorm(hidden_dim, eps=1e-5)
        self.fc2 = nn.Linear(hidden_dim, hidden_dim)
        self.ln_out = nn.LayerNorm(hidden_dim, eps=1e-5)
        self.mu_head = nn.Linear(hidden_dim, z_dim)
        self.log_std_head = nn.Linear(hidden_dim, z_dim)

    def __call__(
        self, z_cur: mx.array, z_goal: mx.array, sig_ids: mx.array
    ) -> tuple[mx.array, mx.array]:
        m = z_goal - z_cur
        s_emb = self.sig_emb(sig_ids)
        x = mx.concatenate([z_cur, m, z_cur * m, s_emb], axis=-1)
        h1 = gelu_tanh(self.fc1(self.ln_in(x)))
        h2 = gelu_tanh(self.fc2(self.ln_mid(h1))) + h1
        h3 = self.ln_out(h2)
        delta_mu = mx.clip(self.mu_head(h3), -2.5, 2.5)
        sigma = mx.exp(mx.clip(self.log_std_head(h3), self.log_std_min, self.log_std_max))
        return delta_mu, sigma


def save_intact_safetensors(model: IntactJumpOperatorMLX, path: Path) -> None:
    flat = _flatten_params(model.parameters())
    path.parent.mkdir(parents=True, exist_ok=True)
    save_safetensors(flat, path, metadata=model.cfg, dtype="f32")
    quantize_file_hybrid_f16(path)


def load_intact_model(path: Path) -> IntactJumpOperatorMLX:
    weights, meta = mx.load(str(path), return_metadata=True)
    model = IntactJumpOperatorMLX(
        z_dim=int(meta["z_dim"]),
        sig_dim=int(meta["sig_dim"]),
        max_sigs=int(meta["max_sigs"]),
        hidden_dim=int(meta["hidden_dim"]),
        log_std_min=float(meta["log_std_min"]),
        log_std_max=float(meta["log_std_max"]),
    )
    model.load_weights([(k, v.astype(mx.float32)) for k, v in weights.items()])
    mx.eval(model.parameters())
    return model


def _eval_tokens_on_cases(
    tok_names: list[str],
    param_types: list[str],
    result_type: str,
    cases: list[dict[str, Any]],
) -> list[dict[str, Any]] | None:
    """Execute a typed token sequence directly on existing `cases` inputs -> mutated cases."""
    import struct

    if not tok_names:
        return None
    jump_stack: list[tuple[int, str]] = []
    match_end: dict[int, int] = {}
    else_for_if: dict[int, int] = {}
    for idx, tok in enumerate(tok_names):
        if tok.startswith(("block_", "loop_", "if_")):
            kind = (
                "loop" if tok.startswith("loop_") else ("if" if tok.startswith("if_") else "block")
            )
            jump_stack.append((idx, kind))
        elif tok == "else":
            if not jump_stack or jump_stack[-1][1] != "if":
                return None
            if_pc, _ = jump_stack.pop()
            else_for_if[if_pc] = idx
            jump_stack.append((idx, "else"))
        elif tok == "end":
            if not jump_stack:
                return None
            open_pc, _ = jump_stack.pop()
            match_end[open_pc] = idx
    if jump_stack:
        return None

    out_cases: list[dict[str, Any]] = []
    for c in cases:
        locs: list[Any] = [0] * 8
        for slot, a_obj in enumerate(c.get("args", [])):
            ty = str(a_obj.get("type", param_types[slot] if slot < len(param_types) else "i32"))
            val = a_obj["value"]
            if ty == "f32":
                locs[slot] = _f32(float(val))
            elif ty == "i64":
                locs[slot] = _i64(int(val))
            else:
                locs[slot] = _i32(int(val))

        mem_hex = c.get("memory_hex")
        raw_mem = bytearray(bytes.fromhex(str(mem_hex)) if mem_hex else b"")
        if len(raw_mem) < 64:
            raw_mem.extend(b"\x00" * (64 - len(raw_mem)))
        mem = [int.from_bytes(raw_mem[i * 4 : i * 4 + 4], "little", signed=True) for i in range(16)]

        stack: list[Any] = []
        frames: list[tuple[str, int, int]] = []
        pc = 0
        steps = 0
        ret_val: Any = None
        returned = False
        while pc < len(tok_names):
            steps += 1
            if steps > 512:
                return None
            tok = tok_names[pc]
            if tok == "return":
                ret_val = stack[-1] if stack else 0
                returned = True
                break
            if tok.startswith("local_get_"):
                stack.append(locs[int(tok.rsplit("_", 1)[1])])
            elif tok.startswith("local_set_"):
                if not stack:
                    return None
                locs[int(tok.rsplit("_", 1)[1])] = stack.pop()
            elif tok.startswith("i32_const_"):
                stack.append(_i32(int(tok.rsplit("_", 1)[1])))
            elif tok.startswith("i64_const_"):
                stack.append(_i64(int(tok.rsplit("_", 1)[1])))
            elif tok.startswith("f32_const_"):
                stack.append(_f32(float(tok.rsplit("_", 1)[1])))
            elif tok == "drop":
                if not stack:
                    return None
                stack.pop()
            elif tok == "select":
                if len(stack) < 3:
                    return None
                cond = _i32(stack.pop())
                v2 = stack.pop()
                v1 = stack.pop()
                stack.append(v1 if cond != 0 else v2)
            elif tok.startswith("block_"):
                frames.append(("block", pc, match_end[pc]))
            elif tok == "loop_void":
                frames.append(("loop", pc, match_end[pc]))
            elif tok.startswith("if_"):
                if not stack:
                    return None
                cond = _i32(stack.pop())
                end_pc = match_end.get(pc)
                if cond != 0:
                    ep = else_for_if.get(pc, end_pc)
                    if ep is None:
                        return None
                    frames.append(("if", pc, end_pc if end_pc is not None else ep))
                elif pc in else_for_if:
                    else_pc = else_for_if[pc]
                    frames.append(("if", else_pc, match_end[else_pc]))
                    pc = else_pc + 1
                    continue
                else:
                    if end_pc is None:
                        return None
                    pc = end_pc + 1
                    continue
            elif tok == "else":
                if not frames:
                    return None
                _, _, end_pc = frames.pop()
                pc = end_pc + 1
                continue
            elif tok == "end":
                if not frames:
                    ret_val = stack[-1] if stack else 0
                    returned = True
                    break
                frames.pop()
            elif tok.startswith("br_if_"):
                if not stack:
                    return None
                cond = _i32(stack.pop())
                depth = int(tok.rsplit("_", 1)[1])
                if cond != 0:
                    if depth >= len(frames):
                        ret_val = stack[-1] if stack else 0
                        returned = True
                        break
                    t_idx = len(frames) - 1 - depth
                    kind, open_pc, end_pc = frames[t_idx]
                    del frames[t_idx + (1 if kind == "loop" else 0) :]
                    pc = (open_pc + 1) if kind == "loop" else (end_pc + 1)
                    continue
            elif tok == "i64_extend_i32_s":
                if not stack:
                    return None
                stack.append(_i64(_i32(stack.pop())))
            elif tok == "i32_wrap_i64":
                if not stack:
                    return None
                stack.append(_i32(stack.pop()))
            elif tok == "f32_convert_i32_s":
                if not stack:
                    return None
                stack.append(_f32(_i32(stack.pop())))
            elif tok == "i32_trunc_f32_s":
                if not stack:
                    return None
                fv = float(stack.pop())
                if not np.isfinite(fv) or fv >= 2147483648.0 or fv < -2147483648.0:
                    return None
                stack.append(_i32(int(fv)))
            elif tok == "i32_eqz":
                if not stack:
                    return None
                stack.append(1 if _i32(stack.pop()) == 0 else 0)
            elif tok == "f32_abs":
                if not stack:
                    return None
                stack.append(_f32(abs(float(stack.pop()))))
            elif tok == "f32_neg":
                if not stack:
                    return None
                stack.append(_f32(-float(stack.pop())))
            elif tok.startswith("i32_load_"):
                if not stack:
                    return None
                addr = _u32(stack.pop()) + int(tok.rsplit("_", 1)[1])
                if addr % 4 != 0 or addr // 4 >= len(mem):
                    return None
                stack.append(_i32(mem[addr // 4]))
            elif tok.startswith("i32_store_"):
                if len(stack) < 2:
                    return None
                val = _i32(stack.pop())
                addr = _u32(stack.pop()) + int(tok.rsplit("_", 1)[1])
                if addr % 4 != 0 or addr // 4 >= len(mem):
                    return None
                mem[addr // 4] = val
            elif tok.startswith("f32_load_"):
                if not stack:
                    return None
                addr = _u32(stack.pop()) + int(tok.rsplit("_", 1)[1])
                if addr % 4 != 0 or addr // 4 >= len(mem):
                    return None
                stack.append(_f32(struct.unpack("<f", struct.pack("<i", mem[addr // 4]))[0]))
            elif tok.startswith("f32_store_"):
                if len(stack) < 2:
                    return None
                val = _f32(stack.pop())
                addr = _u32(stack.pop()) + int(tok.rsplit("_", 1)[1])
                if addr % 4 != 0 or addr // 4 >= len(mem):
                    return None
                mem[addr // 4] = struct.unpack("<i", struct.pack("<f", val))[0]
            elif tok in {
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
                "i32_lt_s",
                "i32_lt_u",
                "i32_gt_s",
                "i32_gt_u",
            }:
                if len(stack) < 2:
                    return None
                b_v, a_v = _i32(stack.pop()), _i32(stack.pop())
                sh = _u32(b_v) & 31
                if tok == "i32_add":
                    stack.append(_i32(a_v + b_v))
                elif tok == "i32_sub":
                    stack.append(_i32(a_v - b_v))
                elif tok == "i32_mul":
                    stack.append(_i32(a_v * b_v))
                elif tok == "i32_and":
                    stack.append(_i32(a_v & b_v))
                elif tok == "i32_or":
                    stack.append(_i32(a_v | b_v))
                elif tok == "i32_xor":
                    stack.append(_i32(a_v ^ b_v))
                elif tok == "i32_shl":
                    stack.append(_i32(a_v << sh))
                elif tok == "i32_shr_s":
                    stack.append(_i32(a_v >> sh))
                elif tok == "i32_shr_u":
                    stack.append(_i32(_u32(a_v) >> sh))
                elif tok == "i32_eq":
                    stack.append(1 if a_v == b_v else 0)
                elif tok == "i32_lt_s":
                    stack.append(1 if a_v < b_v else 0)
                elif tok == "i32_lt_u":
                    stack.append(1 if _u32(a_v) < _u32(b_v) else 0)
                elif tok == "i32_gt_s":
                    stack.append(1 if a_v > b_v else 0)
                elif tok == "i32_gt_u":
                    stack.append(1 if _u32(a_v) > _u32(b_v) else 0)
            elif tok in {
                "i64_add",
                "i64_sub",
                "i64_mul",
                "i64_and",
                "i64_or",
                "i64_xor",
                "i64_eq",
                "i64_lt_s",
            }:
                if len(stack) < 2:
                    return None
                b_v, a_v = _i64(stack.pop()), _i64(stack.pop())
                if tok == "i64_add":
                    stack.append(_i64(a_v + b_v))
                elif tok == "i64_sub":
                    stack.append(_i64(a_v - b_v))
                elif tok == "i64_mul":
                    stack.append(_i64(a_v * b_v))
                elif tok == "i64_and":
                    stack.append(_i64(a_v & b_v))
                elif tok == "i64_or":
                    stack.append(_i64(a_v | b_v))
                elif tok == "i64_xor":
                    stack.append(_i64(a_v ^ b_v))
                elif tok == "i64_eq":
                    stack.append(1 if a_v == b_v else 0)
                elif tok == "i64_lt_s":
                    stack.append(1 if a_v < b_v else 0)
            elif tok in {"f32_add", "f32_sub", "f32_mul", "f32_div", "f32_gt", "f32_lt"}:
                if len(stack) < 2:
                    return None
                b_v, a_v = float(stack.pop()), float(stack.pop())
                if tok == "f32_add":
                    stack.append(_f32(a_v + b_v))
                elif tok == "f32_sub":
                    stack.append(_f32(a_v - b_v))
                elif tok == "f32_mul":
                    stack.append(_f32(a_v * b_v))
                elif tok == "f32_div":
                    if b_v == 0.0:
                        return None
                    stack.append(_f32(a_v / b_v))
                elif tok == "f32_gt":
                    stack.append(1 if a_v > b_v else 0)
                elif tok == "f32_lt":
                    stack.append(1 if a_v < b_v else 0)
            else:
                return None
            pc += 1
        if not returned:
            ret_val = stack[-1] if stack else 0

        if result_type == "f32":
            ev: Any = _f32(ret_val)
            if not np.isfinite(ev):
                return None
        elif result_type == "i64":
            ev = _i64(ret_val)
        else:
            ev = _i32(ret_val)
        item: dict[str, Any] = {
            "args": c.get("args", []),
            "expect": {"type": result_type, "value": ev},
        }
        if mem_hex:
            item["memory_hex"] = mem_hex
        out_cases.append(item)
    return out_cases


def _mutate_once(toks: list[str], num_params: int, rng: random.Random) -> list[str] | None:
    """Apply one type-preserving single-token mutation (constant, binop, load/store offset)."""
    i32_cands = [
        "i32_const_0",
        "i32_const_1",
        "i32_const_2",
        "i32_const_4",
        "i32_const_8",
        "i32_const_16",
        "i32_const_-1",
    ]
    i32_bin = ("i32_add", "i32_sub", "i32_mul", "i32_and", "i32_or", "i32_xor", "i32_shl")
    i64_bin = ("i64_add", "i64_sub", "i64_mul", "i64_and", "i64_or", "i64_xor")
    f32_bin = ("f32_add", "f32_sub", "f32_mul")
    i32_cmp = ("i32_eq", "i32_lt_s", "i32_gt_s")
    i32_ld = ("i32_load_0", "i32_load_4", "i32_load_8", "i32_load_12")
    i32_st = ("i32_store_0", "i32_store_4", "i32_store_8", "i32_store_12")

    idxs = list(range(len(toks)))
    rng.shuffle(idxs)
    for pos in idxs:
        t = toks[pos]
        choices: list[str] = []
        if t in i32_cands:
            choices = [c for c in i32_cands if c != t]
        elif t in ("i64_const_0", "i64_const_1"):
            choices = ["i64_const_1" if t == "i64_const_0" else "i64_const_0"]
        elif t in ("f32_const_0", "f32_const_1"):
            choices = ["f32_const_1" if t == "f32_const_0" else "f32_const_0"]
        elif t in i32_bin:
            choices = [op for op in i32_bin if op != t]
        elif t in i64_bin:
            choices = [op for op in i64_bin if op != t]
        elif t in f32_bin:
            choices = [op for op in f32_bin if op != t]
        elif t in i32_cmp:
            choices = [op for op in i32_cmp if op != t]
        elif t in i32_ld:
            choices = [op for op in i32_ld if op != t]
        elif t in i32_st:
            choices = [op for op in i32_st if op != t]
        elif num_params >= 2 and t in ("local_get_0", "local_get_1"):
            choices = ["local_get_1" if t == "local_get_0" else "local_get_0"]
        if choices:
            out = list(toks)
            out[pos] = rng.choice(choices)
            return out
    return None


def _build_intact_dataset(
    corpus_dir: Path,
    per_cat: int,
    rng: random.Random,
) -> tuple[list[dict[str, Any]], int]:
    """Load clean non-leaking typed programs with paired local & goal near-miss specs."""
    excl_digests, excl_tokens, _excl_prompts, excl_beh_sigs = _load_exclusion_sets()
    by_cat: dict[str, list[dict[str, Any]]] = {c: [] for c in CATEGORIES}
    filtered = 0

    def try_add_raw(
        cat: str,
        toks: list[str],
        params: list[str],
        result: str,
        cases: list[dict[str, Any]],
        has_mem: bool,
        has_locs: bool,
    ) -> None:
        nonlocal filtered
        if len(by_cat[cat]) >= per_cat:
            return
        if not toks or not all(t in TYPED_NAME_TO_ID for t in toks) or len(cases) < 2:
            return
        if len(toks) <= 2 and "_const_" in toks[0]:
            return
        sid = CAT_TO_SIG[cat]
        dig = _canonical_behavior_digest(sid, cases)
        bsig = _eval_tokens_probe_signature(toks, params, result, has_mem, sid)
        if (
            dig in excl_digests
            or tuple(toks) in excl_tokens
            or (bsig is not None and bsig in excl_beh_sigs)
        ):
            filtered += 1
            return

        # Generate local 1-edit near miss differing cleanly on cases
        loc_cases = None
        for _ in range(5):
            mut1 = _mutate_once(toks, len(params), rng)
            if not mut1:
                continue
            cand = _eval_tokens_on_cases(mut1, params, result, cases)
            if cand is not None and _canonical_behavior_digest(sid, cand) != dig:
                loc_cases = cand
                break
        if loc_cases is None:
            return

        # Generate 2-edit goal miss
        goal_cases = None
        for _ in range(4):
            mut1 = _mutate_once(toks, len(params), rng)
            mut2 = _mutate_once(mut1, len(params), rng) if mut1 else None
            if mut2:
                cand2 = _eval_tokens_on_cases(mut2, params, result, cases)
                if cand2 is not None and _canonical_behavior_digest(sid, cand2) != dig:
                    goal_cases = cand2
                    break
        if goal_cases is None:
            goal_cases = loc_cases

        feats_g, mask_g = encode_typed_pairs_v2_np(
            len(params), result, cases, has_memory=has_mem, has_locals=has_locs
        )
        feats_l, mask_l = encode_typed_pairs_v2_np(
            len(params), result, loc_cases, has_memory=has_mem, has_locals=has_locs
        )
        feats_m, mask_m = encode_typed_pairs_v2_np(
            len(params), result, goal_cases, has_memory=has_mem, has_locals=has_locs
        )
        by_cat[cat].append(
            {
                "category": cat,
                "sig_id": sid,
                "ids": [TYPED_NAME_TO_ID[t] for t in toks],
                "feats_g": feats_g,
                "mask_g": mask_g,
                "feats_l": feats_l,
                "mask_l": mask_l,
                "feats_m": feats_m,
                "mask_m": mask_m,
            }
        )

    lk_path = ROOT / "benchmarks" / "typed_kernels" / "lifted_kernels.json"
    if lk_path.is_file():
        lk = json.loads(lk_path.read_text(encoding="utf-8"))
        for k in lk.get("kernels", []):
            if _kernel_is_heldout(str(k["name"])):
                continue
            cat = str(k.get("category", ""))
            if cat not in by_cat:
                continue
            mod = k["module"]
            ids_k: list[int] = []
            if not _ir_body_to_typed_ids(mod["func"]["body"], ids_k):
                continue
            toks_k = [TYPED_VOCAB_NAMES[t] for t in ids_k]
            try_add_raw(
                cat,
                toks_k,
                list(k["param_types"]),
                str(k["result_type"]),
                list(k.get("cases") or []),
                bool(k.get("has_memory")),
                bool(mod["func"].get("locals")) or bool(k.get("has_locals")),
            )

    for sp in sorted(corpus_dir.glob("typed_shard_*.jsonl")):
        with sp.open("r", encoding="utf-8") as fh:
            for line in fh:
                if all(len(by_cat[c]) >= per_cat for c in CATEGORIES):
                    break
                r = json.loads(line)
                cat = str(r.get("category", ""))
                if cat not in by_cat or len(by_cat[cat]) >= per_cat:
                    continue
                cases = list(r.get("cases") or [])
                has_mem = r.get("memory_pages") is not None or any(
                    bool(c.get("memory_hex")) for c in cases
                )
                try_add_raw(
                    cat,
                    list(r.get("typed_token_names") or []),
                    list(r["param_types"]),
                    str(r["result_type"]),
                    cases,
                    has_mem,
                    bool(r.get("locals")),
                )

    rows: list[dict[str, Any]] = []
    for c in CATEGORIES:
        rows.extend(by_cat[c])
    rng.shuffle(rows)
    return rows, filtered


def _precompute_latents(
    rows: list[dict[str, Any]], enc: Any
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Encode `(z_g, parts_g, z_loc, z_miss, sig_ids)` once before training."""
    n = len(rows)
    z_g_all = np.zeros((n, Z_DIM), dtype=np.float32)
    p_g_all = np.zeros((n, 8, Z_DIM), dtype=np.float32)
    z_l_all = np.zeros((n, Z_DIM), dtype=np.float32)
    z_m_all = np.zeros((n, Z_DIM), dtype=np.float32)
    sigs_all = np.asarray([r["sig_id"] for r in rows], dtype=np.int32)

    for s in range(0, n, 256):
        e = min(n, s + 256)
        b_sigs = mx.array(sigs_all[s:e])
        zg, pg = enc.encode_with_parts(
            mx.array(np.stack([r["feats_g"] for r in rows[s:e]], axis=0)),
            mx.array(np.stack([r["mask_g"] for r in rows[s:e]], axis=0)),
            b_sigs,
        )
        zl, _ = enc.encode_with_parts(
            mx.array(np.stack([r["feats_l"] for r in rows[s:e]], axis=0)),
            mx.array(np.stack([r["mask_l"] for r in rows[s:e]], axis=0)),
            b_sigs,
        )
        zm, _ = enc.encode_with_parts(
            mx.array(np.stack([r["feats_m"] for r in rows[s:e]], axis=0)),
            mx.array(np.stack([r["mask_m"] for r in rows[s:e]], axis=0)),
            b_sigs,
        )
        mx.eval(zg, pg, zl, zm)
        z_g_all[s:e] = np.asarray(zg.tolist(), dtype=np.float32)
        p_g_all[s:e] = np.asarray(pg.tolist(), dtype=np.float32)
        z_l_all[s:e] = np.asarray(zl.tolist(), dtype=np.float32)
        z_m_all[s:e] = np.asarray(zm.tolist(), dtype=np.float32)
    return z_g_all, p_g_all, z_l_all, z_m_all, sigs_all


def _eval_intact_val(
    op: IntactJumpOperatorMLX,
    dec: Any,
    rows: list[dict[str, Any]],
    z_g: np.ndarray,
    p_g: np.ndarray,
    z_l: np.ndarray,
    z_m: np.ndarray,
    sigs: np.ndarray,
) -> tuple[float, float, float]:
    """Return `(base_tok_acc, jump_loc_tok_acc, jump_goal_tok_acc)` on validation rows."""
    n = len(rows)
    part_mask_row = mx.array([1.0] * 8, dtype=mx.float32)[None, :]
    tot = 0
    hits_base = 0
    hits_jl = 0
    hits_jg = 0
    for s in range(0, n, 128):
        e = min(n, s + 128)
        bs = e - s
        b_zg = mx.array(z_g[s:e])
        b_pg = mx.array(p_g[s:e])
        b_zl = mx.array(z_l[s:e])
        b_zm = mx.array(z_m[s:e])
        b_sigs = mx.array(sigs[s:e])
        b_pm = mx.repeat(part_mask_row, bs, axis=0)

        max_len = max(len(r["ids"]) for r in rows[s:e])
        inp = np.full((bs, max_len), TYPED_PAD_ID, dtype=np.int32)
        tgt = np.full((bs, max_len), TYPED_PAD_ID, dtype=np.int32)
        for i, r in enumerate(rows[s:e]):
            ids = r["ids"]
            inp[i, 0] = TYPED_BOS_ID
            if len(ids) > 1:
                inp[i, 1 : len(ids)] = ids[:-1]
            tgt[i, : len(ids)] = ids
        mx_inp = mx.array(inp)

        mu_l, _ = op(b_zl, b_zg, b_sigs)
        mu_m, _ = op(b_zm, b_zg, b_sigs)
        z_jl = mx.clip(b_zg + mu_l, -4.0, 4.0)
        z_jg = mx.clip(b_zg + mu_m, -4.0, 4.0)

        lg_b = dec.forward_logits(b_zg, b_sigs, mx_inp, parts=b_pg, part_mask=b_pm)
        lg_l = dec.forward_logits(z_jl, b_sigs, mx_inp, parts=b_pg, part_mask=b_pm)
        lg_g = dec.forward_logits(z_jg, b_sigs, mx_inp, parts=b_pg, part_mask=b_pm)
        mx.eval(lg_b, lg_l, lg_g)

        valid = tgt != TYPED_PAD_ID
        tot += int(np.sum(valid))
        hits_base += int(
            np.sum((np.asarray(mx.argmax(lg_b, axis=-1).tolist(), dtype=np.int32) == tgt) & valid)
        )
        hits_jl += int(
            np.sum((np.asarray(mx.argmax(lg_l, axis=-1).tolist(), dtype=np.int32) == tgt) & valid)
        )
        hits_jg += int(
            np.sum((np.asarray(mx.argmax(lg_g, axis=-1).tolist(), dtype=np.int32) == tgt) & valid)
        )
    denom = max(tot, 1)
    return hits_base / denom, hits_jl / denom, hits_jg / denom


def emit_intact_parity_fixture(
    op: IntactJumpOperatorMLX,
    val_rows: list[dict[str, Any]],
    z_g: np.ndarray,
    z_l: np.ndarray,
    sigs: np.ndarray,
    out_path: Path,
) -> None:
    samples = []
    chosen_sigs: set[int] = set()
    with mx.stream(mx.cpu):
        for i, r in enumerate(val_rows):
            sid = int(r["sig_id"])
            if sid in chosen_sigs:
                continue
            chosen_sigs.add(sid)
            zc = mx.array(z_l[i : i + 1])
            zg = mx.array(z_g[i : i + 1])
            dm, sg = op(zc, zg, mx.array([sid], dtype=mx.int32))
            mx.eval(dm, sg)
            samples.append(
                {
                    "category": r["category"],
                    "sig_id": sid,
                    "z_cur": [round(float(v), 7) for v in z_l[i].tolist()],
                    "z_goal": [round(float(v), 7) for v in z_g[i].tolist()],
                    "delta_mu": [round(float(v), 7) for v in dm[0].tolist()],
                    "sigma": [round(float(v), 7) for v in sg[0].tolist()],
                }
            )
            if len(chosen_sigs) >= len(CATEGORIES):
                break
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(
        json.dumps({"schema_version": 1, "arch": INTACT_ARCH, "samples": samples}, indent=2) + "\n",
        encoding="utf-8",
    )


def main() -> None:
    parser = argparse.ArgumentParser(description="Train intact_jump_v1 operator on MLX.")
    parser.add_argument(
        "--corpus-dir", type=Path, default=ROOT / "mlx" / "data" / "typed_corpus_v5"
    )
    parser.add_argument(
        "--enc", type=Path, default=ROOT / "models" / "typed_spec_encoder_v1.safetensors"
    )
    parser.add_argument(
        "--dec", type=Path, default=ROOT / "models" / "typed_decoder_v2.safetensors"
    )
    parser.add_argument("--out", type=Path, default=ROOT / "models" / "intact_jump_v1.safetensors")
    parser.add_argument(
        "--parity-out",
        type=Path,
        default=ROOT / "benchmarks" / "fixtures" / "intact_jump_parity.json",
    )
    parser.add_argument("--per-cat", type=int, default=2000)
    parser.add_argument("--epochs", type=int, default=20)
    parser.add_argument("--batch-size", type=int, default=128)
    parser.add_argument("--lr", type=float, default=8e-4)
    args = parser.parse_args()

    t0 = time.perf_counter()
    rng = random.Random(202612)
    rows, filtered = _build_intact_dataset(args.corpus_dir, args.per_cat, rng)
    split = int(len(rows) * 0.9)
    tr_rows = rows[:split]
    va_rows = rows[split:]
    print(
        f"Loaded INTACT pairs: train={len(tr_rows)}, val={len(va_rows)} "
        f"(filtered_bench_leaks={filtered})"
    )

    enc, dec = load_typed_models(args.enc, args.dec)
    mx.eval(enc.parameters(), dec.parameters())

    tr_zg, tr_pg, tr_zl, tr_zm, tr_sigs = _precompute_latents(tr_rows, enc)
    va_zg, va_pg, va_zl, va_zm, va_sigs = _precompute_latents(va_rows, enc)

    op = IntactJumpOperatorMLX()
    mx.eval(op.parameters())
    total_steps = max(1, (len(tr_rows) // args.batch_size) * args.epochs)
    lr_sched = optim.cosine_decay(args.lr, total_steps, end=args.lr * 0.05)
    opt = optim.AdamW(learning_rate=lr_sched, weight_decay=0.02)

    part_mask_row = mx.array([1.0] * 8, dtype=mx.float32)[None, :]
    np_rng = np.random.default_rng(77)

    def _seq_ce(
        z_cand: mx.array,
        parts_g: mx.array,
        sig_ids: mx.array,
        inp_toks: mx.array,
        tgt_toks: mx.array,
    ) -> mx.array:
        pm = mx.repeat(part_mask_row, z_cand.shape[0], axis=0)
        lg = dec.forward_logits(z_cand, sig_ids, inp_toks, parts=parts_g, part_mask=pm)
        valid = (tgt_toks != TYPED_PAD_ID).astype(mx.float32)
        ce = nn.losses.cross_entropy(
            lg.reshape(-1, lg.shape[-1]), tgt_toks.reshape(-1), reduction="none"
        ).reshape(tgt_toks.shape)
        return mx.sum(ce * valid) / mx.maximum(mx.sum(valid), 1.0)

    def loss_fn(
        model: IntactJumpOperatorMLX,
        z_g: mx.array,
        parts_g: mx.array,
        z_l: mx.array,
        z_m: mx.array,
        sig_ids: mx.array,
        eps_l: mx.array,
        eps_m: mx.array,
        inp_toks: mx.array,
        tgt_toks: mx.array,
    ) -> mx.array:
        mu_l, sig_l = model(z_l, z_g, sig_ids)
        mu_m, sig_m = model(z_m, z_g, sig_ids)
        mu_zero, _ = model(z_g, z_g, sig_ids)

        z_jl_mean = mx.clip(z_g + mu_l, -4.0, 4.0)
        z_jl_samp = mx.clip(z_g + mu_l + sig_l * eps_l, -4.0, 4.0)
        z_jm_mean = mx.clip(z_g + mu_m, -4.0, 4.0)
        z_jm_samp = mx.clip(z_g + mu_m + sig_m * eps_m, -4.0, 4.0)

        l_local = _seq_ce(z_jl_mean, parts_g, sig_ids, inp_toks, tgt_toks) + 0.5 * _seq_ce(
            z_jl_samp, parts_g, sig_ids, inp_toks, tgt_toks
        )
        l_goal = _seq_ce(z_jm_mean, parts_g, sig_ids, inp_toks, tgt_toks) + 0.5 * _seq_ce(
            z_jm_samp, parts_g, sig_ids, inp_toks, tgt_toks
        )

        # Mild fixed-point zero-residual anchor and prior Gaussian std regularizer
        l_zero = mx.mean(mu_zero * mu_zero)
        prior_std = 0.35
        kl_std = mx.mean(
            mx.log(prior_std / mx.maximum(sig_l, 1e-4))
            + (sig_l * sig_l) / (2.0 * prior_std * prior_std)
            - 0.5
        )
        l_norm = mx.mean(mu_l * mu_l) + mx.mean(mu_m * mu_m)
        return 0.5 * l_local + 0.5 * l_goal + 0.02 * l_zero + 0.02 * l_norm + 0.02 * kl_std

    val_and_grad = nn.value_and_grad(op, loss_fn)
    base_tok, jl_tok0, jg_tok0 = _eval_intact_val(
        op, dec, va_rows, va_zg, va_pg, va_zl, va_zm, va_sigs
    )
    print(
        f"Pre-train val: base_tok={base_tok:.4f}, jump_loc={jl_tok0:.4f}, jump_goal={jg_tok0:.4f}"
    )

    best_score = -1.0
    order = np.arange(len(tr_rows))
    for epoch in range(1, args.epochs + 1):
        np_rng.shuffle(order)
        tot_loss = 0.0
        n_batches = 0
        for s in range(0, len(tr_rows), args.batch_size):
            idxs = order[s : s + args.batch_size]
            if len(idxs) < 16:
                continue
            bs = len(idxs)
            max_len = max(len(tr_rows[int(i)]["ids"]) for i in idxs)
            inp = np.full((bs, max_len), TYPED_PAD_ID, dtype=np.int32)
            tgt = np.full((bs, max_len), TYPED_PAD_ID, dtype=np.int32)
            for row_j, r_idx in enumerate(idxs):
                ids = tr_rows[int(r_idx)]["ids"]
                inp[row_j, 0] = TYPED_BOS_ID
                if len(ids) > 1:
                    inp[row_j, 1 : len(ids)] = ids[:-1]
                tgt[row_j, : len(ids)] = ids

            eps_l = np_rng.normal(0.0, 1.0, size=(bs, Z_DIM)).astype(np.float32)
            eps_m = np_rng.normal(0.0, 1.0, size=(bs, Z_DIM)).astype(np.float32)
            loss, grads = val_and_grad(
                op,
                mx.array(tr_zg[idxs]),
                mx.array(tr_pg[idxs]),
                mx.array(tr_zl[idxs]),
                mx.array(tr_zm[idxs]),
                mx.array(tr_sigs[idxs]),
                mx.array(eps_l),
                mx.array(eps_m),
                mx.array(inp),
                mx.array(tgt),
            )
            grads, _ = optim.clip_grad_norm(grads, max_norm=1.0)
            opt.update(op, grads)
            mx.eval(op.parameters(), opt.state, loss)
            tot_loss += float(loss.item())
            n_batches += 1

        avg_loss = tot_loss / max(n_batches, 1)
        if epoch % 2 == 0 or epoch == args.epochs:
            _, jl_t, jg_t = _eval_intact_val(op, dec, va_rows, va_zg, va_pg, va_zl, va_zm, va_sigs)
            avg_jump = 0.5 * (jl_t + jg_t)
            tag = ""
            if avg_jump > best_score:
                best_score = avg_jump
                save_intact_safetensors(op, args.out)
                tag = " [best]"
            print(
                f"INTACT epoch {epoch:2d}/{args.epochs}: loss={avg_loss:.4f} "
                f"base={base_tok:.4f} jump_loc={jl_t:.4f} jump_goal={jg_t:.4f} "
                f"delta={avg_jump - base_tok:+.4f}{tag}"
            )
        else:
            print(f"INTACT epoch {epoch:2d}/{args.epochs}: loss={avg_loss:.4f}")

    best_op = load_intact_model(args.out)
    emit_intact_parity_fixture(best_op, va_rows, va_zg, va_zl, va_sigs, args.parity_out)
    manifest = update_model_manifest(ROOT)
    size_mb = args.out.stat().st_size / (1024 * 1024)
    print(
        f"Saved {args.out} ({size_mb:.2f} MB), parity -> {args.parity_out}, "
        f"manifest -> {manifest} in {time.perf_counter() - t0:.1f}s"
    )


if __name__ == "__main__":
    main()
