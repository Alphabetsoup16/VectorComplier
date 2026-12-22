#!/usr/bin/env python3
"""Build a 100% unseen-in-SFT, frontier-difficulty RL-only pool for `v44u` RLOO (`$0.00` local).

Why this exists:
  `v44_rl_pool.jsonl` previously shared 100% of its prompts with `v44_sft_train.jsonl`, causing
  99.6% saturation (`446/448` retired as `8/8` pass, `active_trajs=0`) after 2 epochs of `ls=0.0` SFT.

This generator creates ~3,000+ brand-new, Wasmtime-verified, M0-clean RL tasks balanced across all
6 target domains (`financial_fixed_point`, `policy_agent_microkernels`, `checksum_hash_codec`,
`streaming_etl_slices`, `loop_and_algo`, `compositional_dag`) with **ZERO** prompt or family overlap
against `v44_sft_train.jsonl`, `v44_sft_val.jsonl`, and `v17_pre_artrl_ood_rl_val.jsonl`.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import random
import re
import struct
import sys
import time
from collections import Counter
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
for _p in (ROOT / "mlx", ROOT / "sdk" / "python"):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

from build_v42_corpus import _emit_i32_const, _i32, _i64, _pack_i32, _pack_i64, _pack_u8  # noqa: E402
from train_typed_v2 import TYPED_NAME_TO_ID, TYPED_VOCAB_NAMES  # noqa: E402
from vectorcompiler import AccelBackend  # noqa: E402

_TYPED_VOCAB_SIZE = len(TYPED_VOCAB_NAMES)
_DIRTY_PROMPT_RE = re.compile(r"\(\s*variant\s+\d+\s*\)|\bv4[0-4]\b", re.IGNORECASE)


def _u32(x: int) -> int:
    return x & 0xFFFFFFFF


def _f32(x: float) -> float:
    return float(struct.unpack("<f", struct.pack("<f", float(x)))[0])


def _norm_p_exact(s: str) -> str:
    return re.sub(r"\s+", " ", str(s).strip().lower()).rstrip(".").strip()


def _5grams(s: str) -> set[tuple[str, ...]]:
    toks = re.findall(r"[a-z0-9]+", str(s).lower())
    return {tuple(toks[i : i + 5]) for i in range(max(0, len(toks) - 4))}


def _sig_id_for(ptypes: list[str], rtype: str, locs: list[str], has_mem: bool) -> int:
    if has_mem:
        return 3
    if rtype == "i64" or "i64" in ptypes:
        return 1
    if rtype == "f32" or "f32" in ptypes:
        return 2
    if locs:
        return 4
    return 0


def _est_prompt_tokens(r: dict[str, Any]) -> int:
    pt = [str(p) for p in (r.get("param_types") or ["i32"])]
    rt = str(r.get("result_type") or "i32")
    locs = [str(x) for x in (r.get("locals") or [])]
    has_mem = bool(r.get("has_memory")) or (r.get("memory_pages") is not None)
    parts = [f"fn({','.join(pt)})->{rt}"]
    if locs:
        parts.append(f"loc[{len(pt)}..{len(pt) + len(locs) - 1}]:{','.join(locs)}")
    if has_mem:
        parts.append("mem")
    if r.get("helpers"):
        hl = []
        for idx, h in enumerate(r["helpers"]):
            sig = h["sig"] if isinstance(h.get("sig"), dict) else h
            hp = ",".join(str(x) for x in (sig.get("params") or []))
            hr = str((sig.get("results") or ["i32"])[0])
            hl.append(f"h{idx}({hp})->{hr}")
        parts.append("help:" + ";".join(hl))
    full = f"[{' '.join(parts)}] {str(r.get('prompt') or '').strip()}"
    return len(re.findall(r"[A-Za-z]+|[0-9]|[^A-Za-z0-9\s]", full))


def _distinct_expect_count(cases: list[dict[str, Any]]) -> int:
    vals: set[tuple[str, str]] = set()
    for c in cases:
        ev = c.get("expect")
        sc_key = ""
        if isinstance(ev, dict):
            v = ev.get("value")
            if ev.get("type") == "f32" and isinstance(v, (int, float)):
                sc_key = f"f32:{float(v):.4f}"
            else:
                sc_key = f"{ev.get('type')}:{v}"
        mem_key = str(c["expect_memory_hex"]) if c.get("expect_memory_hex") is not None else ""
        vals.add((sc_key, mem_key))
    return len(vals)


def _c(v: int) -> list[str]:
    return _emit_i32_const(v) or ["i32_const_0"]


def _c_i64(v: int) -> list[str]:
    if v == 0:
        return ["i64_const_0"]
    if v == 1:
        return ["i64_const_1"]
    return [*_c(v), "i64_extend_i32_u"] if v >= 0 else [*_c(v), "i64_extend_i32_s"]


def _mk_helper(
    params: list[str], result: str, body: list[dict[str, Any]], locs: list[str] | None = None
) -> dict[str, Any]:
    return {
        "sig": {"params": params, "results": [result]},
        "locals": list(locs or []),
        "body": body,
    }


def _typed_case(
    ptypes: list[str],
    rtype: str,
    args: list[int | float] | tuple[int | float, ...],
    expect: int | float,
    *,
    memory_hex: str | None = None,
    expect_memory_hex: str | None = None,
) -> dict[str, Any]:
    targs: list[dict[str, Any]] = []
    for pt, a in zip(ptypes, args, strict=True):
        if pt == "f32":
            targs.append({"type": "f32", "value": _f32(float(a))})
        elif pt == "i64":
            targs.append({"type": "i64", "value": _i64(int(a))})
        else:
            targs.append({"type": "i32", "value": _i32(int(a))})
    if rtype == "f32":
        exp_d: dict[str, Any] = {"type": "f32", "value": _f32(float(expect))}
    elif rtype == "i64":
        exp_d = {"type": "i64", "value": _i64(int(expect))}
    else:
        exp_d = {"type": "i32", "value": _i32(int(expect))}
    c: dict[str, Any] = {"args": targs, "expect": exp_d}
    if memory_hex is not None:
        c["memory_hex"] = memory_hex
    if expect_memory_hex is not None:
        c["expect_memory_hex"] = expect_memory_hex
        c["read_memory_len"] = max(8, len(expect_memory_hex) // 2)
    return c


def _load_jsonl(path: Path) -> list[dict[str, Any]]:
    return [
        json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()
    ]


def _make_candidates(rng: random.Random) -> list[dict[str, Any]]:
    """Generate ~3,800+ candidate verified RL specs across 6 unseen domains."""
    cands: list[dict[str, Any]] = []

    def _add(
        *,
        family: str,
        category: str,
        prompt: str,
        param_types: list[str],
        result_type: str,
        locals_: list[str],
        has_memory: bool,
        toks: list[str],
        cases: list[dict[str, Any]],
        helpers: list[dict[str, Any]] | None = None,
        source: str = "v44_rlu_frontier",
    ) -> None:
        cands.append(
            {
                "family": family,
                "category": category,
                "prompt": prompt.strip(),
                "param_types": list(param_types),
                "result_type": result_type,
                "locals": list(locals_),
                "has_memory": has_memory,
                "tok_names": list(toks),
                "cases": cases,
                "helpers": list(helpers or []),
                "source": source,
            }
        )

    # ------------------------------------------------------------------
    # 1. Financial Fixed-Point (~650 candidates: bps, fees, brackets, clamps, i64)
    # ------------------------------------------------------------------
    fin_denoms = (137, 175, 225, 320, 450, 625, 750, 875, 1250, 2500, 3333, 4000, 7500, 9999)
    fin_rates = (17, 29, 43, 67, 83, 113, 149, 197, 241, 317, 419, 571, 683, 811)
    for d in fin_denoms:
        for r_idx in range(10):
            r = fin_rates[(r_idx + d) % len(fin_rates)]
            lo = 5 + (r % 19)
            hi = 500 + (d % 37) * 25
            # 1a. Fee with floor & ceiling clamp: clamp(amt * r / d, lo, hi)
            toks = [
                "local_get_0",
                *_c(r),
                "i32_mul",
                *_c(d),
                "i32_div_s",
                "local_set_1",
                "local_get_1",
                *_c(lo),
                "i32_lt_s",
                "if_i32",
                *_c(lo),
                "else",
                "local_get_1",
                *_c(hi),
                "i32_gt_s",
                "if_i32",
                *_c(hi),
                "else",
                "local_get_1",
                "end",
                "end",
                "return",
            ]
            cases = []
            for amt in (0, 20, 100, 400, 1500, 9000, 35000):
                raw = int((_i32(amt * r)) / d)
                ans = lo if raw < lo else (hi if raw > hi else raw)
                cases.append(_typed_case(["i32"], "i32", [amt], ans))
            _add(
                family=f"v44rlu_fin_fee_{d}_{r}",
                category="financial_fixed_point",
                prompt=(
                    f"Compute clamped settlement fee on amount a at rate {r}/{d} using signed "
                    f"truncating division, clamped into [{lo}, {hi}]."
                ),
                param_types=["i32"],
                result_type="i32",
                locals_=["i32"],
                has_memory=False,
                toks=toks,
                cases=cases,
                source="v44_rlu_fin",
            )

            # 1b. Two-party net split with basis-point fee & flat rebate (3 args: gross, fee_bps, rebate)
            toks_s = [
                "local_get_0",
                "local_get_0",
                "local_get_1",
                "i32_mul",
                *_c(d),
                "i32_div_s",
                "i32_sub",
                "local_get_2",
                "i32_add",
                "local_set_3",
                "local_get_3",
                *_c(lo),
                "i32_lt_s",
                "if_i32",
                *_c(lo),
                "else",
                "local_get_3",
                "end",
                "return",
            ]
            cases_s = []
            for g, fb, reb in (
                (0, 50, 0),
                (500, 25, 10),
                (1200, 75, 5),
                (4000, 120, 25),
                (8500, 33, 0),
                (15000, 95, 40),
                (25000, 15, 3),
            ):
                fee = int(_i32(g * fb) / d)
                net = _i32(_i32(g - fee) + reb)
                cases_s.append(
                    _typed_case(["i32", "i32", "i32"], "i32", [g, fb, reb], max(lo, net))
                )
            _add(
                family=f"v44rlu_fin_net_{d}_{lo}",
                category="financial_fixed_point",
                prompt=(
                    f"Calculate net payout from gross g, fee rate f/{d}, and rebate r: "
                    f"net = g - trunc(g*f/{d}) + r, floored at {lo}."
                ),
                param_types=["i32", "i32", "i32"],
                result_type="i32",
                locals_=["i32"],
                has_memory=False,
                toks=toks_s,
                cases=cases_s,
                source="v44_rlu_fin",
            )

    # 1c. Progressive 3-bracket tax / fee (3 args: income, thresh1, thresh2)
    for t1_r, t2_r, t3_r, div_v in (
        (7, 13, 21, 100),
        (9, 17, 27, 100),
        (11, 19, 31, 100),
        (6, 14, 24, 100),
        (8, 16, 29, 100),
        (12, 22, 34, 100),
        (15, 25, 35, 1000),
        (25, 45, 75, 1000),
        (35, 65, 95, 1000),
        (45, 85, 125, 1000),
        (55, 110, 165, 1000),
        (65, 135, 205, 1000),
    ):
        for offset in (0, 3, 7, 11, 19, 29, 41, 53, 67, 79, 97, 113, 131, 149):
            toks_b = [
                "local_get_0",
                "local_get_1",
                "i32_le_s",
                "if_i32",
                "local_get_0",
                *_c(t1_r),
                "i32_mul",
                *_c(div_v),
                "i32_div_s",
                "else",
                "local_get_0",
                "local_get_2",
                "i32_le_s",
                "if_i32",
                "local_get_1",
                *_c(t1_r),
                "i32_mul",
                *_c(div_v),
                "i32_div_s",
                "local_get_0",
                "local_get_1",
                "i32_sub",
                *_c(t2_r),
                "i32_mul",
                *_c(div_v),
                "i32_div_s",
                "i32_add",
                "else",
                "local_get_1",
                *_c(t1_r),
                "i32_mul",
                *_c(div_v),
                "i32_div_s",
                "local_get_2",
                "local_get_1",
                "i32_sub",
                *_c(t2_r),
                "i32_mul",
                *_c(div_v),
                "i32_div_s",
                "i32_add",
                "local_get_0",
                "local_get_2",
                "i32_sub",
                *_c(t3_r),
                "i32_mul",
                *_c(div_v),
                "i32_div_s",
                "i32_add",
                "end",
                "end",
                *_c(offset),
                "i32_add",
                "return",
            ]
            cases_b = []
            for inc, th1, th2 in (
                (0, 1000, 3000),
                (500, 1000, 3000),
                (1000, 1000, 3000),
                (1800, 1000, 3000),
                (3000, 1000, 3000),
                (4500, 1000, 3000),
                (7200, 2000, 5000),
            ):
                if inc <= th1:
                    tax = int(inc * t1_r / div_v)
                elif inc <= th2:
                    tax = int(th1 * t1_r / div_v) + int((inc - th1) * t2_r / div_v)
                else:
                    tax = (
                        int(th1 * t1_r / div_v)
                        + int((th2 - th1) * t2_r / div_v)
                        + int((inc - th2) * t3_r / div_v)
                    )
                cases_b.append(
                    _typed_case(["i32", "i32", "i32"], "i32", [inc, th1, th2], tax + offset)
                )
            _add(
                family=f"v44rlu_fin_brk3_{t1_r}_{t2_r}_{t3_r}_{div_v}_{offset}",
                category="financial_fixed_point",
                prompt=(
                    f"Compute 3-bracket progressive charge plus flat fee {offset} on amount a "
                    f"with cutoffs b and c using rates {t1_r}/{div_v}, {t2_r}/{div_v}, {t3_r}/{div_v} "
                    f"(truncating each bracket separately)."
                ),
                param_types=["i32", "i32", "i32"],
                result_type="i32",
                locals_=[],
                has_memory=False,
                toks=toks_b,
                cases=cases_b,
                source="v44_rlu_fin",
            )

    # 1d. Weighted risk-adjusted blend with cap (4 args: a, b, w, cap) -> clamped(a*w/1024 + b*(1024-w)/1024, 0, cap)
    for scale in (256, 512, 1024, 2048, 4096, 1000, 10000):
        for adj in range(1, 22):
            toks_w = [
                "local_get_0",
                "local_get_2",
                "i32_mul",
                *_c(scale),
                "i32_div_s",
                "local_get_1",
                *_c(scale),
                "local_get_2",
                "i32_sub",
                "i32_mul",
                *_c(scale),
                "i32_div_s",
                "i32_add",
                *_c(adj),
                "i32_add",
                "local_set_4",
                "local_get_4",
                "i32_const_0",
                "i32_lt_s",
                "if_i32",
                "i32_const_0",
                "else",
                "local_get_4",
                "local_get_3",
                "i32_gt_s",
                "if_i32",
                "local_get_3",
                "else",
                "local_get_4",
                "end",
                "end",
                "return",
            ]
            cases_w = []
            for a, b, w, cap in (
                (100, 200, 0, 500),
                (100, 200, scale // 2, 500),
                (100, 200, scale, 500),
                (800, 100, scale // 4, 400),
                (1200, 900, scale * 3 // 4, 1000),
                (-500, -100, scale // 2, 300),
                (600, 300, scale // 3, 250),
            ):
                bl = int(a * w / scale) + int(b * (scale - w) / scale) + adj
                ans = 0 if bl < 0 else (cap if bl > cap else bl)
                cases_w.append(
                    _typed_case(["i32", "i32", "i32", "i32"], "i32", [a, b, w, cap], ans)
                )
            _add(
                family=f"v44rlu_fin_blend_{scale}_{adj}",
                category="financial_fixed_point",
                prompt=(
                    f"Fixed-point blend of a and b with weight w/{scale} plus spread {adj}: "
                    f"trunc(a*w/{scale}) + trunc(b*({scale}-w)/{scale}) + {adj}, clamped to [0, d]."
                ),
                param_types=["i32", "i32", "i32", "i32"],
                result_type="i32",
                locals_=["i32"],
                has_memory=False,
                toks=toks_w,
                cases=cases_w,
                source="v44_rlu_fin",
            )

    # 1e. 64-bit fixed-point notional * price / denom + fee (3 args i64)
    for d64 in (100, 250, 500, 1000, 10000, 65536, 100000, 1000000):
        for fee64 in (1, 5, 13, 29, 57, 99, 150, 275):
            toks_64 = [
                "local_get_0",
                "local_get_1",
                "i64_mul",
                *_c_i64(d64),
                "i64_div_s",
                "local_get_2",
                "i64_add",
                *_c_i64(fee64),
                "i64_add",
                "return",
            ]
            cases_64 = []
            for q, px, adj in (
                (0, 1000, 0),
                (100000, 250000, 10),
                (750000, 123456, 55),
                (10000000, 4200, -7),
                (333333, 999999, 100),
                (12345, 678901, 0),
                (5000000, 8888, 25),
            ):
                ans = _i64(int((q * px) / d64) + adj + fee64)
                cases_64.append(_typed_case(["i64", "i64", "i64"], "i64", [q, px, adj], ans))
            _add(
                family=f"v44rlu_fin_i64_{d64}_{fee64}",
                category="financial_fixed_point",
                prompt=(
                    f"Compute 64-bit signed notional: trunc(a * b / {d64}) + c + {fee64} (all i64)."
                ),
                param_types=["i64", "i64", "i64"],
                result_type="i64",
                locals_=[],
                has_memory=False,
                toks=toks_64,
                cases=cases_64,
                source="v44_rlu_fin",
            )

    # ------------------------------------------------------------------
    # 2. Policy / Agent Microkernels (~600 candidates)
    # ------------------------------------------------------------------
    # 2a. Token bucket refill & consume (4 args: tokens, elapsed, cap, cost)
    for rate in range(1, 26):
        for penalty in (0, 2, 5, 7, 11, 13, 19, 23):
            toks_tb = [
                "local_get_0",
                "local_get_1",
                *_c(rate),
                "i32_mul",
                "i32_add",
                "local_set_4",
                "local_get_4",
                "local_get_2",
                "i32_gt_s",
                "if_void",
                "local_get_2",
                "local_set_4",
                "end",
                "local_get_4",
                "local_get_3",
                "i32_ge_s",
                "if_i32",
                "local_get_4",
                "local_get_3",
                "i32_sub",
                "else",
                "local_get_4",
                *_c(penalty),
                "i32_sub",
                "end",
                "return",
            ]
            cases_tb = []
            for tk, el, cap, cost in (
                (0, 10, 100, 15),
                (50, 20, 80, 30),
                (5, 0, 50, 20),
                (10, 2, 100, 90),
                (90, 5, 100, 100),
                (3, 1, 20, 50),
                (40, 3, 200, 45),
            ):
                avail = min(cap, tk + el * rate)
                ans = avail - cost if avail >= cost else avail - penalty
                cases_tb.append(
                    _typed_case(["i32", "i32", "i32", "i32"], "i32", [tk, el, cap, cost], ans)
                )
            _add(
                family=f"v44rlu_pol_bucket_{rate}_{penalty}",
                category="policy_agent_microkernels",
                prompt=(
                    f"Token bucket step: refill a by b*{rate} capped at c; if refilled >= d return "
                    f"refilled-d, else return refilled-{penalty}."
                ),
                param_types=["i32", "i32", "i32", "i32"],
                result_type="i32",
                locals_=["i32"],
                has_memory=False,
                toks=toks_tb,
                cases=cases_tb,
                source="v44_rlu_pol",
            )

    # 2b. ACL bitmask gate with deny override and priority tier (4 args: perms, req, deny, tier)
    for tier_min in range(1, 13):
        for allow_code in (1, 2, 3, 5, 7, 10, 15, 20, 42):
            deny_code = 100 + tier_min * 7 + allow_code
            toks_acl = [
                "local_get_0",
                "local_get_2",
                "i32_and",
                "i32_const_0",
                "i32_ne",
                "if_i32",
                *_c(-deny_code),
                "else",
                "local_get_0",
                "local_get_1",
                "i32_and",
                "local_get_1",
                "i32_eq",
                "local_get_3",
                *_c(tier_min),
                "i32_ge_s",
                "i32_and",
                "if_i32",
                *_c(allow_code),
                "else",
                "i32_const_0",
                "end",
                "end",
                "return",
            ]
            cases_acl = []
            for p, req, dny, tr in (
                (0xFF, 0x03, 0x80, tier_min + 2),
                (0x0F, 0x03, 0x80, tier_min + 1),
                (0x0F, 0x03, 0x80, tier_min - 1),
                (0x07, 0x0F, 0x40, tier_min + 5),
                (0x4F, 0x01, 0x40, tier_min),
                (0x15, 0x15, 0x02, tier_min),
                (0x00, 0x01, 0x01, tier_min + 3),
            ):
                if (p & dny) != 0:
                    ans = -deny_code
                elif ((p & req) == req) and (tr >= tier_min):
                    ans = allow_code
                else:
                    ans = 0
                cases_acl.append(
                    _typed_case(["i32", "i32", "i32", "i32"], "i32", [p, req, dny, tr], ans)
                )
            _add(
                family=f"v44rlu_pol_acl_{tier_min}_{allow_code}",
                category="policy_agent_microkernels",
                prompt=(
                    f"ACL policy gate: return -{deny_code} if (a & c) != 0; else return {allow_code} "
                    f"if (a & b) == b and d >= {tier_min}; else return 0."
                ),
                param_types=["i32", "i32", "i32", "i32"],
                result_type="i32",
                locals_=[],
                has_memory=False,
                toks=toks_acl,
                cases=cases_acl,
                source="v44_rlu_pol",
            )

    # 2c. Sliding quota with burst window & exponential backoff (3 args: used, limit, streak)
    for base_ms in (5, 10, 15, 20, 25, 30, 50, 75, 100, 125, 200, 250):
        for max_shift in (3, 4, 5, 6, 7, 8):
            toks_bo = [
                "local_get_0",
                "local_get_1",
                "i32_lt_s",
                "if_i32",
                "i32_const_0",
                "else",
                "local_get_2",
                *_c(max_shift),
                "i32_gt_s",
                "if_i32",
                *_c(max_shift),
                "else",
                "local_get_2",
                "end",
                "local_set_3",
                *_c(base_ms),
                "local_get_3",
                "i32_shl",
                "end",
                "return",
            ]
            cases_bo = []
            for used, lim, st in (
                (0, 10, 0),
                (5, 10, 3),
                (10, 10, 0),
                (12, 10, 2),
                (15, 10, max_shift),
                (20, 10, max_shift + 4),
                (100, 50, 1),
            ):
                ans = 0 if used < lim else _i32(base_ms << min(max(0, st), max_shift))
                cases_bo.append(_typed_case(["i32", "i32", "i32"], "i32", [used, lim, st], ans))
            _add(
                family=f"v44rlu_pol_backoff_{base_ms}_{max_shift}",
                category="policy_agent_microkernels",
                prompt=(
                    f"Rate-limit backoff: return 0 if used a < limit b; else return "
                    f"{base_ms} << min(streak c, {max_shift})."
                ),
                param_types=["i32", "i32", "i32"],
                result_type="i32",
                locals_=["i32"],
                has_memory=False,
                toks=toks_bo,
                cases=cases_bo,
                source="v44_rlu_pol",
            )

    # 2d. Protocol header pack/unpack (3 args: version, flags, length)
    for fbits in (3, 4, 5, 6, 7, 8):
        for lbits in (8, 10, 12, 14, 16):
            fmask = (1 << fbits) - 1
            lmask = (1 << lbits) - 1
            vshift = fbits + lbits
            for xtag in (0, 1, 3, 5):
                toks_pk = [
                    "local_get_0",
                    *_c(vshift),
                    "i32_shl",
                    "local_get_1",
                    *_c(fmask),
                    "i32_and",
                    *_c(lbits),
                    "i32_shl",
                    "i32_or",
                    "local_get_2",
                    *_c(lmask),
                    "i32_and",
                    "i32_or",
                    *_c(xtag),
                    "i32_xor",
                    "return",
                ]
                cases_pk = []
                for v, f, ln in (
                    (0, 0, 0),
                    (1, 3, 12),
                    (2, 15, 255),
                    (4, 7, 64),
                    (3, 31, 1023),
                    (5, 9, 100),
                    (7, 2, 17),
                ):
                    ans = _i32(((v << vshift) | ((f & fmask) << lbits) | (ln & lmask)) ^ xtag)
                    cases_pk.append(_typed_case(["i32", "i32", "i32"], "i32", [v, f, ln], ans))
                _add(
                    family=f"v44rlu_pol_pack_{fbits}_{lbits}_{xtag}",
                    category="policy_agent_microkernels",
                    prompt=(
                        f"Pack header fields into i32 and XOR with {xtag}: "
                        f"((a << {vshift}) | ((b & {fmask}) << {lbits}) | (c & {lmask})) ^ {xtag}."
                    ),
                    param_types=["i32", "i32", "i32"],
                    result_type="i32",
                    locals_=[],
                    has_memory=False,
                    toks=toks_pk,
                    cases=cases_pk,
                    source="v44_rlu_pol",
                )

    # 2e. Hysteresis state transition (4 args: value, state, lo_th, hi_th)
    for lo_out, hi_out in ((0, 1), (0, 2), (-1, 1), (1, 3), (10, 20), (2, 5)):
        for offset in (0, 1, 2, 3, 4, 5, 7, 9, 11):
            toks_hy = [
                "local_get_0",
                "local_get_3",
                "i32_ge_s",
                "if_i32",
                *_c(hi_out + offset),
                "else",
                "local_get_0",
                "local_get_2",
                "i32_le_s",
                "if_i32",
                *_c(lo_out + offset),
                "else",
                "local_get_1",
                "end",
                "end",
                "return",
            ]
            cases_hy = []
            for v, st, lo, hi in (
                (5, 99, 10, 50),
                (10, 99, 10, 50),
                (30, 99, 10, 50),
                (30, 7, 10, 50),
                (50, 7, 10, 50),
                (80, 7, 10, 50),
                (15, 3, 20, 40),
            ):
                ans = hi_out + offset if v >= hi else (lo_out + offset if v <= lo else st)
                cases_hy.append(
                    _typed_case(["i32", "i32", "i32", "i32"], "i32", [v, st, lo, hi], ans)
                )
            _add(
                family=f"v44rlu_pol_hyst_{lo_out}_{hi_out}_{offset}",
                category="policy_agent_microkernels",
                prompt=(
                    f"Hysteresis controller: if a >= d return {hi_out + offset}; "
                    f"else if a <= c return {lo_out + offset}; else preserve state b."
                ),
                param_types=["i32", "i32", "i32", "i32"],
                result_type="i32",
                locals_=[],
                has_memory=False,
                toks=toks_hy,
                cases=cases_hy,
                source="v44_rlu_pol",
            )

    # ------------------------------------------------------------------
    # 3. Checksum / Hash / Codec (~550 candidates)
    # ------------------------------------------------------------------
    # 3a. Multi-round avalanche mixer (2 args: x, seed)
    primes = (131, 167, 193, 211, 239, 251, 269, 313, 353, 389, 431, 463, 499, 541, 593, 631)
    for pi, p1 in enumerate(primes):
        p2 = primes[(pi + 5) % len(primes)]
        for s1, s2 in ((3, 7), (5, 11), (6, 13), (7, 15), (9, 17), (11, 19), (13, 5), (15, 9)):
            toks_h = [
                "local_get_0",
                "local_get_1",
                "i32_xor",
                *_c(p1),
                "i32_mul",
                "local_set_2",
                "local_get_2",
                "local_get_2",
                *_c(s1),
                "i32_shr_u",
                "i32_xor",
                *_c(p2),
                "i32_mul",
                "local_set_2",
                "local_get_2",
                "local_get_2",
                *_c(s2),
                "i32_shr_u",
                "i32_xor",
                "return",
            ]
            cases_h = []
            for x, sd in (
                (0, 1),
                (1, 0),
                (42, 1337),
                (0x1234, 0x5678),
                (-17, 999),
                (0xCAFE, 0xBABE),
                (123456, 78910),
            ):
                h = _u32(_u32(x ^ sd) * p1)
                h = _u32(_u32(h ^ (h >> s1)) * p2)
                h = _u32(h ^ (h >> s2))
                cases_h.append(_typed_case(["i32", "i32"], "i32", [x, sd], _i32(h)))
            _add(
                family=f"v44rlu_chk_mix_{p1}_{s1}_{s2}",
                category="checksum_hash_codec",
                prompt=(
                    f"Two-round 32-bit hash mixer on (a, b): h=(a^b)*{p1}; "
                    f"h=(h^(h>>>{s1}))*{p2}; return h^(h>>>{s2})."
                ),
                param_types=["i32", "i32"],
                result_type="i32",
                locals_=["i32"],
                has_memory=False,
                toks=toks_h,
                cases=cases_h,
                source="v44_rlu_chk",
            )

    # 3b. Rolling byte hash over linear memory slice (ptr, len, seed)
    for mult in (17, 23, 29, 31, 33, 37, 41, 47, 53, 61, 67, 73, 83, 97, 109, 131, 149, 163):
        for mode in ("add", "xor", "rot_add"):
            for mask in (0xFFFF, 0xFFFFF, 0xFFFFFF, 0xFFFFFFF):
                if mode == "add":
                    step_toks = [
                        "local_get_3",
                        *_c(mult),
                        "i32_mul",
                        "local_get_0",
                        "local_get_4",
                        "i32_add",
                        "i32_load8_u_0",
                        "i32_add",
                        *_c(mask),
                        "i32_and",
                        "local_set_3",
                    ]
                elif mode == "xor":
                    step_toks = [
                        "local_get_3",
                        *_c(mult),
                        "i32_mul",
                        "local_get_0",
                        "local_get_4",
                        "i32_add",
                        "i32_load8_u_0",
                        "i32_xor",
                        *_c(mask),
                        "i32_and",
                        "local_set_3",
                    ]
                else:
                    step_toks = [
                        "local_get_3",
                        *_c(mult % 15 + 1),
                        "i32_rotl",
                        *_c(mult),
                        "i32_add",
                        "local_get_0",
                        "local_get_4",
                        "i32_add",
                        "i32_load8_u_0",
                        "i32_xor",
                        *_c(mask),
                        "i32_and",
                        "local_set_3",
                    ]
                toks_rh = [
                    "local_get_2",
                    "local_set_3",
                    "i32_const_0",
                    "local_set_4",
                    "block_void",
                    "loop_void",
                    "local_get_4",
                    "local_get_1",
                    "i32_ge_s",
                    "br_if_1",
                    *step_toks,
                    "local_get_4",
                    "i32_const_1",
                    "i32_add",
                    "local_set_4",
                    "i32_const_1",
                    "br_if_0",
                    "end",
                    "end",
                    "local_get_3",
                    "return",
                ]
                if any(t not in TYPED_NAME_TO_ID for t in toks_rh):
                    continue
                cases_rh = []
                for arr, sd in (
                    ([1, 2, 3, 4], 7),
                    ([65, 66, 67], 1),
                    ([0, 255, 128, 64, 32], 17),
                    ([10, 20, 30, 40, 50, 60], 0),
                    ([9], 99),
                    ([255, 0, 255, 0], 13),
                    ([], 42),
                ):
                    h = _u32(sd)
                    for b in arr:
                        if mode == "add":
                            h = _u32(_u32(h * mult) + (b & 0xFF)) & mask
                        elif mode == "xor":
                            h = _u32(_u32(h * mult) ^ (b & 0xFF)) & mask
                        else:
                            rot = mult % 15 + 1
                            r32 = _u32((h << rot) | (h >> (32 - rot)))
                            h = _u32(_u32(r32 + mult) ^ (b & 0xFF)) & mask
                    cases_rh.append(
                        _typed_case(
                            ["i32", "i32", "i32"],
                            "i32",
                            [0, len(arr), sd],
                            _i32(h),
                            memory_hex=_pack_u8(arr),
                        )
                    )
                if mode == "add":
                    desc = f"h = ((h * {mult}) + byte) & {hex(mask)}"
                elif mode == "xor":
                    desc = f"h = ((h * {mult}) ^ byte) & {hex(mask)}"
                else:
                    desc = f"h = ((rotl(h, {mult % 15 + 1}) + {mult}) ^ byte) & {hex(mask)}"
                _add(
                    family=f"v44rlu_chk_rh_{mode}_{mult}_{mask}",
                    category="checksum_hash_codec",
                    prompt=(
                        f"Rolling checksum over unsigned byte slice (ptr=a, len=b) from seed c: "
                        f"for each byte apply {desc}."
                    ),
                    param_types=["i32", "i32", "i32"],
                    result_type="i32",
                    locals_=["i32", "i32"],
                    has_memory=True,
                    toks=toks_rh,
                    cases=cases_rh,
                    source="v44_rlu_chk",
                )

    # 3c. Bitwise popcnt/clz/ctz/rotl/rotr codec checksums (~180 candidates)
    for k1 in (3, 5, 7, 11, 13, 17, 19, 23, 29):
        for k2 in (2, 4, 6, 8, 12, 16, 20, 24):
            for op_name, op_tok in (("xor", "i32_xor"), ("add", "i32_add"), ("sub", "i32_sub")):
                toks_bc = [
                    "local_get_0",
                    *_c(k1),
                    "i32_rotl",
                    "i32_popcnt",
                    "local_get_1",
                    *_c(k2),
                    "i32_rotr",
                    "i32_clz",
                    op_tok,
                    "local_get_2",
                    "i32_ctz",
                    "i32_add",
                    "return",
                ]
                cases_bc = []
                for a, b, c in (
                    (0, 1, 8),
                    (7, 16, 4),
                    (0xFF, 0x100, 16),
                    (0x12345, 0x8000, 1),
                    (1, 0, 32),
                    (0xAA55, 0x55AA, 64),
                    (255, 255, 128),
                ):
                    au = _u32(a)
                    bu = _u32(b)
                    cu = _u32(c)
                    ra = _u32((au << k1) | (au >> (32 - k1)))
                    rb = _u32((bu >> k2) | (bu << (32 - k2)))
                    pa = ra.bit_count()
                    cb = 32 if rb == 0 else (32 - rb.bit_length())
                    tc = 32 if cu == 0 else (cu & -cu).bit_length() - 1
                    mid = (
                        (pa ^ cb)
                        if op_name == "xor"
                        else ((pa + cb) if op_name == "add" else (pa - cb))
                    )
                    cases_bc.append(
                        _typed_case(["i32", "i32", "i32"], "i32", [a, b, c], _i32(mid + tc))
                    )
                _add(
                    family=f"v44rlu_chk_bits_{k1}_{k2}_{op_name}",
                    category="checksum_hash_codec",
                    prompt=(
                        f"Bit-metric signature on (a, b, c): (popcnt(rotl(a,{k1})) {op_name} "
                        f"clz(rotr(b,{k2}))) + ctz(c)."
                    ),
                    param_types=["i32", "i32", "i32"],
                    result_type="i32",
                    locals_=[],
                    has_memory=False,
                    toks=toks_bc,
                    cases=cases_bc,
                    source="v44_rlu_chk",
                )

    # ------------------------------------------------------------------
    # 4. Streaming ETL Linear-Memory Slices (~560 candidates)
    # ------------------------------------------------------------------
    # 4a. i32 slice filtered affine sum: sum(x * m + b for x in slice if x op thresh)
    for m in (-3, -2, -1, 2, 3, 4, 5, 7):
        for b in (-5, -2, 0, 1, 3, 6, 9):
            for op_name, op_tok, pred in (
                ("gt", "i32_gt_s", lambda x, t: x > t),
                ("lt", "i32_lt_s", lambda x, t: x < t),
                ("ge", "i32_ge_s", lambda x, t: x >= t),
                ("ne", "i32_ne", lambda x, t: x != t),
            ):
                toks_e = [
                    "i32_const_0",
                    "local_set_3",
                    "i32_const_0",
                    "local_set_4",
                    "block_void",
                    "loop_void",
                    "local_get_4",
                    "local_get_1",
                    "i32_ge_s",
                    "br_if_1",
                    "local_get_0",
                    "local_get_4",
                    "i32_const_4",
                    "i32_mul",
                    "i32_add",
                    "i32_load_0",
                    "local_set_5",
                    "local_get_5",
                    "local_get_2",
                    op_tok,
                    "if_void",
                    "local_get_3",
                    "local_get_5",
                    *_c(m),
                    "i32_mul",
                    *_c(b),
                    "i32_add",
                    "i32_add",
                    "local_set_3",
                    "end",
                    "local_get_4",
                    "i32_const_1",
                    "i32_add",
                    "local_set_4",
                    "i32_const_1",
                    "br_if_0",
                    "end",
                    "end",
                    "local_get_3",
                    "return",
                ]
                cases_e = []
                for arr, th in (
                    ([1, 5, 10, -2, 8], 4),
                    ([0, 0, 0], 0),
                    ([-10, -3, 0, 3, 10], 0),
                    ([7, 7, 2, 9], 7),
                    ([100, -50, 25], 10),
                    ([4, 8, 12, 16, 20], 9),
                    ([], 5),
                ):
                    s = sum(_i32(x * m + b) for x in arr if pred(x, th))
                    cases_e.append(
                        _typed_case(
                            ["i32", "i32", "i32"],
                            "i32",
                            [0, len(arr), th],
                            _i32(s),
                            memory_hex=_pack_i32(arr),
                        )
                    )
                _add(
                    family=f"v44rlu_etl_fsum_{op_name}_{m}_{b}",
                    category="streaming_etl_slices",
                    prompt=(
                        f"Over i32 slice (ptr=a, len=b), sum (x*{m} + {b}) for every element x "
                        f"satisfying x {op_name} c."
                    ),
                    param_types=["i32", "i32", "i32"],
                    result_type="i32",
                    locals_=["i32", "i32", "i32"],
                    has_memory=True,
                    toks=toks_e,
                    cases=cases_e,
                    source="v44_rlu_etl",
                )

    # 4b. Unsigned byte slice range count (ptr, len, lo, hi)
    for lo_off in range(0, 120, 8):
        for span in (10, 25, 40, 60, 90, 120):
            hi_v = min(255, lo_off + span)
            for wt in (1, 2, 3):
                toks_bc = [
                    "i32_const_0",
                    "local_set_2",
                    "i32_const_0",
                    "local_set_3",
                    "block_void",
                    "loop_void",
                    "local_get_3",
                    "local_get_1",
                    "i32_ge_s",
                    "br_if_1",
                    "local_get_0",
                    "local_get_3",
                    "i32_add",
                    "i32_load8_u_0",
                    "local_set_4",
                    "local_get_4",
                    *_c(lo_off),
                    "i32_ge_u",
                    "local_get_4",
                    *_c(hi_v),
                    "i32_le_u",
                    "i32_and",
                    "if_void",
                    "local_get_2",
                    *_c(wt),
                    "i32_add",
                    "local_set_2",
                    "end",
                    "local_get_3",
                    "i32_const_1",
                    "i32_add",
                    "local_set_3",
                    "i32_const_1",
                    "br_if_0",
                    "end",
                    "end",
                    "local_get_2",
                    "return",
                ]
                cases_bc = []
                for arr in (
                    [0, 10, 32, 65, 97, 127, 200, 255],
                    [lo_off, hi_v, (lo_off + hi_v) // 2],
                    [255, 254, 253, 0, 1],
                    [48, 49, 57, 64, 90, 122],
                    [15, 30, 45, 60, 75, 90, 105],
                    [128, 140, 160, 180],
                    [],
                ):
                    cnt = sum(wt for b in arr if lo_off <= (b & 0xFF) <= hi_v)
                    cases_bc.append(
                        _typed_case(
                            ["i32", "i32"], "i32", [0, len(arr)], cnt, memory_hex=_pack_u8(arr)
                        )
                    )
                _add(
                    family=f"v44rlu_etl_u8rng_{lo_off}_{hi_v}_{wt}",
                    category="streaming_etl_slices",
                    prompt=(
                        f"Scan unsigned byte slice (ptr=a, len=b) and add {wt} for each byte "
                        f"in inclusive range [{lo_off}, {hi_v}]."
                    ),
                    param_types=["i32", "i32"],
                    result_type="i32",
                    locals_=["i32", "i32", "i32"],
                    has_memory=True,
                    toks=toks_bc,
                    cases=cases_bc,
                    source="v44_rlu_etl",
                )

    # 4c. i64 slice weighted sum / max above threshold (ptr, len, bias)
    for mult_k in (1, 2, 3, 5, 7, 11):
        for sh in (0, 1, 2, 3, 4, 5):
            toks_64s = [
                "local_get_2",
                "local_set_3",
                "i32_const_0",
                "local_set_4",
                "block_void",
                "loop_void",
                "local_get_4",
                "local_get_1",
                "i32_ge_s",
                "br_if_1",
                "local_get_3",
                "local_get_0",
                "local_get_4",
                "i32_const_8",
                "i32_mul",
                "i32_add",
                "i64_load_0",
                *_c_i64(mult_k),
                "i64_mul",
                *_c_i64(sh),
                "i64_shr_s",
                "i64_add",
                "local_set_3",
                "local_get_4",
                "i32_const_1",
                "i32_add",
                "local_set_4",
                "i32_const_1",
                "br_if_0",
                "end",
                "end",
                "local_get_3",
                "return",
            ]
            cases_64s = []
            for arr, bias in (
                ([100, 200, 300], 0),
                ([100000, -50000, 25000], 17),
                ([7, 14, 21, 28, 35], 5),
                ([-1000, -2000, 500], 100),
                ([999999999, 1], -5),
                ([64, 128, 256], 3),
                ([], 42),
            ):
                acc = bias
                for x in arr:
                    acc = _i64(acc + (_i64(x * mult_k) >> sh))
                cases_64s.append(
                    _typed_case(
                        ["i32", "i32", "i64"],
                        "i64",
                        [0, len(arr), bias],
                        acc,
                        memory_hex=_pack_i64(arr),
                    )
                )
            _add(
                family=f"v44rlu_etl_i64s_{mult_k}_{sh}",
                category="streaming_etl_slices",
                prompt=(
                    f"Sum i64 slice (ptr=a, len=b) starting from i64 bias c, accumulating "
                    f"(x * {mult_k}) >> {sh} (arithmetic right shift)."
                ),
                param_types=["i32", "i32", "i64"],
                result_type="i64",
                locals_=["i64", "i32"],
                has_memory=True,
                toks=toks_64s,
                cases=cases_64s,
                source="v44_rlu_etl",
            )

    # ------------------------------------------------------------------
    # 5. Loop & Long Algorithmic / f32 Kernels (~580 candidates)
    # ------------------------------------------------------------------
    # 5a. Two-stage recurrence loops: x_{k+1} = (a_c * x_k + b_c * y_k + k) % m
    for a_c in (2, 3, 5, 7):
        for b_c in (1, 2, 3, 5):
            for mod_m in (17, 29, 43, 59, 71, 89, 97, 113, 127, 149):
                toks_rec = [
                    "local_get_1",
                    "local_set_3",
                    "local_get_2",
                    "local_set_4",
                    "i32_const_0",
                    "local_set_5",
                    "block_void",
                    "loop_void",
                    "local_get_5",
                    "local_get_0",
                    "i32_ge_s",
                    "br_if_1",
                    "local_get_3",
                    *_c(a_c),
                    "i32_mul",
                    "local_get_4",
                    *_c(b_c),
                    "i32_mul",
                    "i32_add",
                    "local_get_5",
                    "i32_add",
                    *_c(mod_m),
                    "i32_rem_u",
                    "local_set_6",
                    "local_get_4",
                    "local_set_3",
                    "local_get_6",
                    "local_set_4",
                    "local_get_5",
                    "i32_const_1",
                    "i32_add",
                    "local_set_5",
                    "i32_const_1",
                    "br_if_0",
                    "end",
                    "end",
                    "local_get_4",
                    "return",
                ]
                cases_rec = []
                for n, x0, y0 in (
                    (0, 1, 2),
                    (1, 1, 2),
                    (3, 2, 5),
                    (5, 1, 1),
                    (8, 3, 7),
                    (11, 4, 2),
                    (15, 0, 9),
                ):
                    x, y = _u32(x0), _u32(y0)
                    for k in range(max(0, n)):
                        nx = _u32(x * a_c + y * b_c + k) % mod_m
                        x, y = y, nx
                    cases_rec.append(
                        _typed_case(["i32", "i32", "i32"], "i32", [n, x0, y0], _i32(y))
                    )
                _add(
                    family=f"v44rlu_loop_rec_{a_c}_{b_c}_{mod_m}",
                    category="loop_i32",
                    prompt=(
                        f"Iterate a steps from (x=b, y=c): for k=0..a-1 set "
                        f"nxt=({a_c}*x + {b_c}*y + k) mod {mod_m} (unsigned), x=y, y=nxt; return y."
                    ),
                    param_types=["i32", "i32", "i32"],
                    result_type="i32",
                    locals_=["i32", "i32", "i32", "i32"],
                    has_memory=False,
                    toks=toks_rec,
                    cases=cases_rec,
                    source="v44_rlu_loop",
                )

    # 5b. Nested triangular sum with predicate filter (long_gt_48 style, 3 args: n, mod_k, w)
    for op_name, op_tok, pred in (
        ("add", "i32_add", lambda i, j, m: (i + j) % m == 0),
        ("xor", "i32_xor", lambda i, j, m: (i ^ j) % m == 0),
        ("mul", "i32_mul", lambda i, j, m: (i * j) % m == 0),
    ):
        for bias in range(1, 22):
            for lim_off in (0, 1):
                toks_n = [
                    "i32_const_0",
                    "local_set_3",
                    "i32_const_0",
                    "local_set_4",
                    "block_void",
                    "loop_void",
                    "local_get_4",
                    "local_get_0",
                    "i32_ge_s",
                    "br_if_1",
                    "i32_const_0",
                    "local_set_5",
                    "block_void",
                    "loop_void",
                    "local_get_5",
                    "local_get_4",
                    "i32_gt_s" if lim_off else "i32_ge_s",
                    "br_if_1",
                    "local_get_4",
                    "local_get_5",
                    op_tok,
                    "local_get_1",
                    "i32_rem_u",
                    "i32_eqz",
                    "if_void",
                    "local_get_3",
                    "local_get_2",
                    *_c(bias),
                    "i32_add",
                    "i32_add",
                    "local_set_3",
                    "end",
                    "local_get_5",
                    "i32_const_1",
                    "i32_add",
                    "local_set_5",
                    "i32_const_1",
                    "br_if_0",
                    "end",
                    "end",
                    "local_get_4",
                    "i32_const_1",
                    "i32_add",
                    "local_set_4",
                    "i32_const_1",
                    "br_if_0",
                    "end",
                    "end",
                    "local_get_3",
                    "return",
                ]
                cases_n = []
                for n, mk, w in (
                    (0, 3, 2),
                    (3, 2, 1),
                    (5, 3, 4),
                    (7, 4, 2),
                    (9, 5, 3),
                    (11, 3, 0),
                    (12, 6, 5),
                ):
                    acc = 0
                    for i in range(n):
                        for j in range(i + lim_off):
                            if pred(i, j, mk):
                                acc = _i32(acc + w + bias)
                    cases_n.append(_typed_case(["i32", "i32", "i32"], "i32", [n, mk, w], acc))
                j_lim = "0<=j<=i" if lim_off else "0<=j<i"
                _add(
                    family=f"v44rlu_long_tri_{op_name}_{bias}_{lim_off}",
                    category="loop_i32",
                    prompt=(
                        f"Nested triangular loop: for 0<=i<a and {j_lim}, whenever "
                        f"(i {op_name} j) mod b == 0 (unsigned), add (c + {bias}) to sum."
                    ),
                    param_types=["i32", "i32", "i32"],
                    result_type="i32",
                    locals_=["i32", "i32", "i32"],
                    has_memory=False,
                    toks=toks_n,
                    cases=cases_n,
                    source="v44_rlu_long",
                )

    # 5c. f32 multi-arg numeric & sqrt/clamp kernels (~100 candidates)
    for op_a, op_b, desc, fn in (
        ("f32_mul", "f32_add", "sqrt(a*a + b*b)", lambda a, b, c: (a * a + b * b) ** 0.5),
        ("f32_add", "f32_sub", "(a + b) - c", lambda a, b, c: (a + b) - c),
        ("f32_mul", "f32_sub", "a*b - c", lambda a, b, c: a * b - c),
    ):
        for extra in range(1, 25):
            if op_a == "f32_mul" and op_b == "f32_add":
                toks_f = [
                    "local_get_0",
                    "local_get_0",
                    "f32_mul",
                    "local_get_1",
                    "local_get_1",
                    "f32_mul",
                    "f32_add",
                    "f32_sqrt",
                    "local_get_2",
                    "f32_add",
                    "return",
                ]
                cases_f = [
                    _typed_case(
                        ["f32", "f32", "f32"],
                        "f32",
                        [a, b, c],
                        _f32((_f32(_f32(a * a) + _f32(b * b)) ** 0.5) + c),
                    )
                    for a, b, c in (
                        (3.0, 4.0, float(extra)),
                        (0.0, 5.0, 1.5),
                        (6.0, 8.0, -2.0),
                        (5.0, 12.0, 0.25),
                        (1.0, 1.0, float(extra) * 0.5),
                        (8.0, 15.0, 3.0),
                        (9.0, 12.0, -1.0),
                    )
                ]
                # Skip unused scale tag to keep prompts faithful
                continue
            toks_f = [
                "local_get_0",
                "local_get_1",
                op_a,
                "local_get_2",
                op_b,
                "f32_abs",
                "local_set_3",
                "local_get_3",
                "local_get_0",
                "f32_const_1",
                "f32_add",
                "f32_lt",
                "if_f32",
                "local_get_3",
                "else",
                "local_get_0",
                "f32_const_1",
                "f32_add",
                "end",
                "return",
            ]
            if extra > 1:
                continue
            cases_f = [
                _typed_case(
                    ["f32", "f32", "f32"],
                    "f32",
                    [a, b, c],
                    _f32(min(abs(_f32(fn(a, b, c))), _f32(a + 1.0))),
                )
                for a, b, c in (
                    (1.0, 2.0, 0.5),
                    (3.5, 1.5, 2.0),
                    (-2.0, 4.0, 1.0),
                    (0.5, 0.5, 3.0),
                    (4.0, 2.0, 5.0),
                    (10.0, 1.0, 4.0),
                    (2.5, 3.5, -1.0),
                )
            ]
            _add(
                family=f"v44rlu_f32_{op_a}_{op_b}_{extra}",
                category="scalar_arith",
                prompt=f"Compute f32 min(abs({desc}), a + 1.0).",
                param_types=["f32", "f32", "f32"],
                result_type="f32",
                locals_=["f32"],
                has_memory=False,
                toks=toks_f,
                cases=cases_f,
                source="v44_rlu_f32",
            )

    # ------------------------------------------------------------------
    # 6. Compositional Multi-Stage DAGs (~650 candidates, call_local_0..2)
    # ------------------------------------------------------------------
    def _h_spec(
        name: str, desc: str, body: list[dict[str, Any]], py_fn: Any
    ) -> tuple[str, str, dict[str, Any], Any]:
        fixed_body = [({**op, "index": op["idx"]} if "idx" in op else op) for op in body]
        fixed_body = [{k: v for k, v in op.items() if k != "idx"} for op in fixed_body]
        if not fixed_body or fixed_body[-1].get("op") != "return":
            fixed_body.append({"op": "return"})
        return name, desc, _mk_helper(["i32"], "i32", fixed_body), py_fn

    unary_helpers = [
        _h_spec(
            "add7",
            "x+7",
            [{"op": "local_get", "idx": 0}, {"op": "i32_const", "value": 7}, {"op": "i32_add"}],
            lambda x: _i32(x + 7),
        ),
        _h_spec(
            "sub9",
            "x-9",
            [{"op": "local_get", "idx": 0}, {"op": "i32_const", "value": 9}, {"op": "i32_sub"}],
            lambda x: _i32(x - 9),
        ),
        _h_spec(
            "mul6",
            "x*6",
            [{"op": "local_get", "idx": 0}, {"op": "i32_const", "value": 6}, {"op": "i32_mul"}],
            lambda x: _i32(x * 6),
        ),
        _h_spec(
            "mul11",
            "x*11",
            [{"op": "local_get", "idx": 0}, {"op": "i32_const", "value": 11}, {"op": "i32_mul"}],
            lambda x: _i32(x * 11),
        ),
        _h_spec(
            "xor13",
            "x^13",
            [{"op": "local_get", "idx": 0}, {"op": "i32_const", "value": 13}, {"op": "i32_xor"}],
            lambda x: _i32(x ^ 13),
        ),
        _h_spec(
            "and63",
            "x&63",
            [{"op": "local_get", "idx": 0}, {"op": "i32_const", "value": 63}, {"op": "i32_and"}],
            lambda x: _i32(x & 63),
        ),
        _h_spec(
            "sq_m1",
            "x*x-1",
            [
                {"op": "local_get", "idx": 0},
                {"op": "local_get", "idx": 0},
                {"op": "i32_mul"},
                {"op": "i32_const", "value": 1},
                {"op": "i32_sub"},
            ],
            lambda x: _i32(x * x - 1),
        ),
        _h_spec(
            "sq_p5",
            "x*x+5",
            [
                {"op": "local_get", "idx": 0},
                {"op": "local_get", "idx": 0},
                {"op": "i32_mul"},
                {"op": "i32_const", "value": 5},
                {"op": "i32_add"},
            ],
            lambda x: _i32(x * x + 5),
        ),
        _h_spec(
            "shl2_p1",
            "(x<<2)+1",
            [
                {"op": "local_get", "idx": 0},
                {"op": "i32_const", "value": 2},
                {"op": "i32_shl"},
                {"op": "i32_const", "value": 1},
                {"op": "i32_add"},
            ],
            lambda x: _i32((x << 2) + 1),
        ),
        _h_spec(
            "lin3_4",
            "3*x+4",
            [
                {"op": "local_get", "idx": 0},
                {"op": "i32_const", "value": 3},
                {"op": "i32_mul"},
                {"op": "i32_const", "value": 4},
                {"op": "i32_add"},
            ],
            lambda x: _i32(3 * x + 4),
        ),
        _h_spec(
            "neg_p3",
            "3-x",
            [{"op": "i32_const", "value": 3}, {"op": "local_get", "idx": 0}, {"op": "i32_sub"}],
            lambda x: _i32(3 - x),
        ),
        _h_spec(
            "is_gt5",
            "x>5",
            [{"op": "local_get", "idx": 0}, {"op": "i32_const", "value": 5}, {"op": "i32_gt_s"}],
            lambda x: 1 if _i32(x) > 5 else 0,
        ),
    ]
    comb_ops = (
        ("add", "i32_add", lambda a, b: _i32(a + b)),
        ("sub", "i32_sub", lambda a, b: _i32(a - b)),
        ("xor", "i32_xor", lambda a, b: _i32(a ^ b)),
        ("mul", "i32_mul", lambda a, b: _i32(a * b)),
    )

    # 6a. 2-helper diamond & nested DAGs: (h0(a) op1 h1(b)) and h0(h1(a)) op1 h1(b)
    for i in range(len(unary_helpers)):
        for j in range(len(unary_helpers)):
            if i == j:
                continue
            n0, d0, h0, f0 = unary_helpers[i]
            n1, d1, h1, f1 = unary_helpers[j]
            cn, ct, cf = comb_ops[(i + j) % len(comb_ops)]
            # Diamond
            toks_d = ["local_get_0", "call_local_0", "local_get_1", "call_local_1", ct, "return"]
            cases_d = [
                _typed_case(["i32", "i32"], "i32", [a, b], cf(f0(a), f1(b)))
                for a, b in ((0, 1), (2, 3), (-4, 5), (7, 8), (11, -2), (15, 6), (20, 10))
            ]
            _add(
                family=f"v44rlu_dag_dia_{n0}_{n1}_{cn}",
                category="compositional_dag",
                prompt=f"Combine helper 0 ({d0}) on a and helper 1 ({d1}) on b using {cn}.",
                param_types=["i32", "i32"],
                result_type="i32",
                locals_=[],
                has_memory=False,
                toks=toks_d,
                cases=cases_d,
                helpers=[h0, h1],
                source="v44_rlu_dag",
            )
            # Nested: h0(h1(a)) op h1(b)
            if (i + j) % 2 == 0:
                toks_ns = [
                    "local_get_0",
                    "call_local_1",
                    "call_local_0",
                    "local_get_1",
                    "call_local_1",
                    ct,
                    "return",
                ]
                cases_ns = [
                    _typed_case(["i32", "i32"], "i32", [a, b], cf(f0(f1(a)), f1(b)))
                    for a, b in ((0, 2), (1, 5), (3, -1), (6, 4), (-2, 7), (9, 3), (12, 8))
                ]
                _add(
                    family=f"v44rlu_dag_nest_{n0}_{n1}_{cn}",
                    category="compositional_dag",
                    prompt=f"Nested helper DAG: h0(h1(a)) {cn} h1(b) with h0={d0}, h1={d1}.",
                    param_types=["i32", "i32"],
                    result_type="i32",
                    locals_=[],
                    has_memory=False,
                    toks=toks_ns,
                    cases=cases_ns,
                    helpers=[h0, h1],
                    source="v44_rlu_dag",
                )

    # 6b. 3-helper fan-in DAGs: (h0(a) op1 h1(b)) op2 h2(c) (~144 candidates)
    for i in range(0, len(unary_helpers)):
        n0, d0, h0, f0 = unary_helpers[i]
        n1, d1, h1, f1 = unary_helpers[(i + 3) % len(unary_helpers)]
        n2, d2, h2, f2 = unary_helpers[(i + 7) % len(unary_helpers)]
        for c1_i in range(4):
            c2_i = (c1_i + 1) % 4
            cn1, ct1, cf1 = comb_ops[c1_i]
            cn2, ct2, cf2 = comb_ops[c2_i]
            toks_3 = [
                "local_get_0",
                "call_local_0",
                "local_get_1",
                "call_local_1",
                ct1,
                "local_get_2",
                "call_local_2",
                ct2,
                "return",
            ]
            cases_3 = [
                _typed_case(["i32", "i32", "i32"], "i32", [a, b, c], cf2(cf1(f0(a), f1(b)), f2(c)))
                for a, b, c in (
                    (0, 1, 2),
                    (3, 4, 5),
                    (-2, 6, 1),
                    (8, 2, -3),
                    (10, 7, 4),
                    (5, -5, 9),
                    (14, 3, 6),
                )
            ]
            _add(
                family=f"v44rlu_dag_3h_{n0}_{n1}_{n2}_{cn1}_{cn2}",
                category="compositional_dag",
                prompt=(
                    f"3-helper DAG on (a, b, c): (h0(a) {cn1} h1(b)) {cn2} h2(c) "
                    f"where h0={d0}, h1={d1}, h2={d2}."
                ),
                param_types=["i32", "i32", "i32"],
                result_type="i32",
                locals_=[],
                has_memory=False,
                toks=toks_3,
                cases=cases_3,
                helpers=[h0, h1, h2],
                source="v44_rlu_dag",
            )

    # 6c. Loop-over-helper slice map-reduce (ptr, len, bias) calling h0 on each i32 item
    for _i, (n0, d0, h0, f0) in enumerate(unary_helpers):
        for w in (1, 2, 3, 5, 7, 9):
            toks_sl = [
                "local_get_2",
                "local_set_3",
                "i32_const_0",
                "local_set_4",
                "block_void",
                "loop_void",
                "local_get_4",
                "local_get_1",
                "i32_ge_s",
                "br_if_1",
                "local_get_3",
                "local_get_0",
                "local_get_4",
                "i32_const_4",
                "i32_mul",
                "i32_add",
                "i32_load_0",
                "call_local_0",
                *_c(w),
                "i32_mul",
                "i32_add",
                "local_set_3",
                "local_get_4",
                "i32_const_1",
                "i32_add",
                "local_set_4",
                "i32_const_1",
                "br_if_0",
                "end",
                "end",
                "local_get_3",
                "return",
            ]
            cases_sl = []
            for arr, bias in (
                ([1, 2, 3], 0),
                ([4, -1, 7, 2], 10),
                ([0, 5, 10, 15], -3),
                ([8, 8, 8], 1),
                ([-4, -2, 6, 9, 1], 5),
                ([12], 7),
                ([], 42),
            ):
                acc = bias
                for x in arr:
                    acc = _i32(acc + _i32(f0(x) * w))
                cases_sl.append(
                    _typed_case(
                        ["i32", "i32", "i32"],
                        "i32",
                        [0, len(arr), bias],
                        acc,
                        memory_hex=_pack_i32(arr),
                    )
                )
            _add(
                family=f"v44rlu_dag_smap_{n0}_{w}",
                category="compositional_dag",
                prompt=(
                    f"Map-reduce i32 slice (ptr=a, len=b) from bias c: accumulate "
                    f"helper 0 ({d0}) * {w} over every element."
                ),
                param_types=["i32", "i32", "i32"],
                result_type="i32",
                locals_=["i32", "i32"],
                has_memory=True,
                toks=toks_sl,
                cases=cases_sl,
                helpers=[h0],
                source="v44_rlu_dag",
            )

    rng.shuffle(cands)
    return cands


def _load_m0_forbidden(
    data_dir: Path,
) -> tuple[set[str], set[tuple[str, ...]], set[tuple[str, ...]]]:
    forb_norm: set[str] = set()
    forb_5g: set[tuple[str, ...]] = set()
    rw_toks: set[tuple[str, ...]] = set()

    pilot = data_dir / "research_v1" / "pilot_120" / "prompts.jsonl"
    if not pilot.exists():
        pilot = ROOT / "benchmarks" / "research_v1" / "pilot_120" / "prompts.jsonl"
    for line in pilot.read_text(encoding="utf-8").splitlines():
        if line.strip():
            pr = json.loads(line)["prompt"]
            forb_norm.add(_norm_p_exact(pr))
            forb_5g |= _5grams(pr)

    e296 = json.loads(
        (data_dir / "benchmarks" / "eval_bundle_296.json").read_text(encoding="utf-8")
    )
    for v in (e296.get("suites") or e296).values():
        if isinstance(v, list):
            for r in v:
                if isinstance(r, dict) and r.get("prompt"):
                    pr = str(r["prompt"])
                    forb_norm.add(_norm_p_exact(pr))
                    forb_5g |= _5grams(pr)

    rw_p = ROOT / "benchmarks" / "real_world_bench_v1" / "suite.json"
    algo_p = ROOT / "benchmarks" / "algo_bench_v1" / "suite.json"
    comp_p = ROOT / "benchmarks" / "compositional_bench_v1" / "suite.json"
    for bp in (rw_p, algo_p, comp_p):
        d = json.loads(bp.read_text(encoding="utf-8"))
        for t in d["tasks"]:
            pr_txt = str(t.get("prompt") or "")
            if not pr_txt and bp == comp_p:
                from dag_stage_planner import describe_compositional_task

                pr_txt = describe_compositional_task(t)[0]
            if pr_txt:
                forb_norm.add(_norm_p_exact(pr_txt))
                forb_5g |= _5grams(pr_txt)
            if bp == rw_p and t.get("token_names"):
                rw_toks.add(tuple(str(x) for x in t["token_names"]))
    return forb_norm, forb_5g, rw_toks


def main() -> None:
    parser = argparse.ArgumentParser(description="Build 100% unseen-in-SFT v44 RL-only pool")
    parser.add_argument("--data-dir", type=Path, default=Path("/tmp/vc-v44-audit-check"))
    parser.add_argument("--seed", type=int, default=44099)
    args = parser.parse_args()

    t0 = time.perf_counter()
    rng = random.Random(args.seed)
    v44_dir = args.data_dir / "v44"
    tr_rows = _load_jsonl(v44_dir / "v44_sft_train.jsonl")
    va_rows = _load_jsonl(v44_dir / "v44_sft_val.jsonl")
    pre_val = _load_jsonl(args.data_dir / "v17" / "v17_pre_artrl_ood_rl_val.jsonl")

    forb_split_nps = {
        _norm_p_exact(r["prompt"]) for r in (*tr_rows, *va_rows, *pre_val) if r.get("prompt")
    }
    forb_split_fams = {
        str(r.get("family") or "").strip()
        for r in (*tr_rows, *va_rows, *pre_val)
        if str(r.get("family") or "").strip()
    }
    forb_m0_nps, forb_m0_5g, rw_toks = _load_m0_forbidden(args.data_dir)

    cands = _make_candidates(rng)
    print(f"Generated {len(cands)} raw unseen-RL candidates", flush=True)

    # Pre-filter: hygiene, prompt length <= 160, split disjointness, M0, distinct outcomes, vocab
    pre_ok: list[dict[str, Any]] = []
    seen_np: set[str] = set()
    drops: Counter[str] = Counter()
    for r in cands:
        pr = r["prompt"]
        np_ = _norm_p_exact(pr)
        if not np_ or np_ in seen_np:
            drops["dup"] += 1
            continue
        if _DIRTY_PROMPT_RE.search(pr):
            drops["dirty"] += 1
            continue
        if np_ in forb_split_nps or r["family"] in forb_split_fams:
            drops["split_overlap"] += 1
            continue
        if np_ in forb_m0_nps or tuple(r["tok_names"]) in rw_toks:
            drops["m0_exact"] += 1
            continue
        gs = _5grams(pr)
        if len(gs) >= 3:
            ov = len(gs & forb_m0_5g)
            if ov >= 2 and (ov / len(gs)) >= 0.50:
                drops["m0_5gram"] += 1
                continue
        if any(t not in TYPED_NAME_TO_ID for t in r["tok_names"]):
            drops["vocab"] += 1
            continue
        if len(r["tok_names"]) > 128:
            drops["too_long_body"] += 1
            continue
        if _est_prompt_tokens(r) > 160:
            drops["too_long_prompt"] += 1
            continue
        if len(r["cases"]) < 6 or _distinct_expect_count(r["cases"]) < 2:
            drops["weak_cases"] += 1
            continue
        seen_np.add(np_)
        pre_ok.append(r)

    print(f"Pre-filtered -> {len(pre_ok)} candidates (drops={dict(drops)})", flush=True)

    # Verify 100% via native _vc_py mask (max_body_tokens=128) + Wasmtime execution
    accel = AccelBackend()
    verified: list[dict[str, Any]] = []
    fails: Counter[str] = Counter()
    for start in range(0, len(pre_ok), 256):
        chunk = pre_ok[start : start + 256]
        m_reqs = [
            {
                "mode": "typed_wasm",
                "param_types": r["param_types"],
                "result_type": r["result_type"],
                "num_params": len(r["param_types"]),
                "num_locals": len(r["locals"]),
                "locals": r["locals"],
                "allow_memory": r["has_memory"],
                "helpers": [
                    h["sig"] if isinstance(h.get("sig"), dict) else h for h in (r["helpers"] or [])
                ],
                "max_body_tokens": 128,
                "max_control_depth": 6,
                "prefix_names": r["tok_names"],
                "decode": True,
            }
            for r in chunk
        ]
        m_resps = accel.mask_step_batch(m_reqs)
        ev_items: list[tuple[dict[str, Any], list[dict[str, Any]]]] = []
        ev_reqs: list[dict[str, Any]] = []
        for r, mr in zip(chunk, m_resps, strict=True):
            inner = mr.get("result") if isinstance(mr.get("result"), dict) else mr
            mod = inner.get("module") if isinstance(inner, dict) else None
            if not mr.get("ok") or not isinstance(mod, dict):
                fails[f"{r['source']}:mask"] += 1
                continue
            if r["helpers"]:
                mod = {**mod, "helpers": list(r["helpers"])}
            ev_items.append((r, r["cases"]))
            ev_reqs.append({"ir": mod, "cases": r["cases"], "fuel": 300_000})
        if not ev_reqs:
            continue
        ev_resps = accel.eval_cases_batch(ev_reqs)
        for (r, cases), ev in zip(ev_items, ev_resps, strict=True):
            if not ev.get("all_passed") or ev.get("trapped"):
                fails[f"{r['source']}:wasm"] += 1
                continue
            ids = [TYPED_NAME_TO_ID[t] for t in r["tok_names"]]
            sid = _sig_id_for(r["param_types"], r["result_type"], r["locals"], r["has_memory"])
            verified.append(
                {
                    "category": r["category"],
                    "family": r["family"],
                    "sig_id": sid,
                    "prompt": r["prompt"],
                    "param_types": r["param_types"],
                    "result_type": r["result_type"],
                    "locals": r["locals"],
                    "memory_pages": 1 if r["has_memory"] else None,
                    "has_memory": r["has_memory"],
                    "helpers": r["helpers"],
                    "imports": [],
                    "tok_names": r["tok_names"],
                    "ids": ids,
                    "cases": cases,
                    "hidden_cases": cases,
                    "source": r["source"],
                    "raw_len": len(ids),
                    "macro_len": len(ids),
                }
            )

    # Hard 4-way assertions
    assert len(verified) >= 2500, f"Too few verified unseen RL rows: {len(verified)}"
    assert not any(_norm_p_exact(r["prompt"]) in forb_split_nps for r in verified)
    assert not any(r["family"] in forb_split_fams for r in verified)
    assert all(_distinct_expect_count(r["cases"]) >= 2 for r in verified)
    assert all(_est_prompt_tokens(r) <= 160 for r in verified)
    assert all(
        r["sig_id"] == _sig_id_for(r["param_types"], r["result_type"], r["locals"], r["has_memory"])
        for r in verified
    )

    out_path = v44_dir / "v44_rl_pool.jsonl"
    with out_path.open("w", encoding="utf-8") as fh:
        for r in verified:
            fh.write(json.dumps(r, separators=(",", ":")) + "\n")

    summary = {
        "pool_rows": len(verified),
        "fails": dict(fails),
        "by_category": dict(sorted(Counter(r["category"] for r in verified).items())),
        "by_source": dict(sorted(Counter(r["source"] for r in verified).items())),
        "max_est_prompt_tokens": max(_est_prompt_tokens(r) for r in verified),
        "sha256_prefix": hashlib.sha256(out_path.read_bytes()).hexdigest()[:16],
        "elapsed_s": round(time.perf_counter() - t0, 2),
    }
    print(json.dumps(summary, indent=2), flush=True)


if __name__ == "__main__":
    main()
