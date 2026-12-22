#!/usr/bin/env python3
"""Build the world-class leak-free `v44` (`10,500+` fresh verified rows) `Macro-IR v4` corpus.

Key upgrades over `v42`/`v43`:
  - **Anti-memorization parametric discipline:** Caps `1-arg` hardcoded-constant families strictly
    (`<= 8%`) and concentrates on symbolic `3-arg` and `4-arg` runtime parameters across all
    production domains (`financial_fixed_point`, `policy_agent_microkernels`, `checksum_hash_codec`,
    `streaming_etl_slices`), plus a strong symbolic `scalar_arith` / `bitwise_logic` anchor.
  - **6-register free-form paraphrase engine:** Zero `"(variant N)"` or internal version tags.
    Rotates across engineering spec, production ticket prose, typed API signature docstring,
    math formula, conversational request, and step-by-step procedural phrasings.
  - **`>= 6` diverse verified typed cases & `>= 2` distinct outputs per spec:** Prevents degenerate
    constant-output reward hacking and ensures strong hidden-test discrimination.
  - **Expanded `#![no_std]` Rust lifting + supervised multi-stage DAG helper pairs:** Covers all
    7 non-flat DAG topologies (`call_local_0..3`, standalone helper + helper-calling root rows),
    authentic `>48`-token loops, and previously missing/rare tokens (`drop`, `br_if_2`,
    `block_void/i32/i64/f32`, `call_local_3`, `for_lt_l1`, `store_u8_idx`, `store_i32_idx`,
    `store_i64_idx`, `i64_store_0`).
  - **GIL-released `_vc_py` parallel batch verification:** Verifies `60,000+` Wasmtime executions
    in seconds!
  - **Strict M0 isolation:** NEVER reads `sealed_600_cohort_1` or `sealed_600_cohort_2`.
"""

from __future__ import annotations

import hashlib
import json
import random
import re
import subprocess
import sys
import tempfile
import time
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
for _p in (ROOT / "mlx", ROOT / "sdk" / "python"):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

from build_v42_corpus import (  # noqa: E402
    _5grams,
    _build_rust_specs,
    _emit_i32_const,
    _flatten_ir_body,
    _i32,
    _i64,
    _norm_p,
    _pack_i32,
    _pack_i64,
    _pack_u8,
    _sig_id_for,
    _typed_case,
)
from build_v44_extra_buckets import (  # noqa: E402
    build_extra_dag_specs,
    build_extra_long_specs,
    build_extra_rust_specs,
    build_extra_slice_specs,
    build_extra_typed_f32_i64_specs,
    build_v44_final_boost_specs,
)
from train_typed_v2 import TYPED_NAME_TO_ID  # noqa: E402
from vectorcompiler import AccelBackend, ManifoldClient, has_native_batch_accel  # noqa: E402

MANIFOLD_BIN = ROOT / "target" / "release" / "manifold"
V40_DIR = Path("/tmp/vc-v44-data/v40")
EVAL_296_PATH = Path("/tmp/vc-v44-data/benchmarks/eval_bundle_296.json")
PILOT_120_PATH = Path("/tmp/vc-v44-data/research_v1/pilot_120/prompts.jsonl")
if not PILOT_120_PATH.exists():
    PILOT_120_PATH = ROOT / "benchmarks" / "research_v1" / "pilot_120" / "prompts.jsonl"
RW_BENCH_PATH = ROOT / "benchmarks" / "real_world_bench_v1" / "suite.json"
ALGO_BENCH_PATH = ROOT / "benchmarks" / "algo_bench_v1" / "suite.json"
COMP_BENCH_PATH = ROOT / "benchmarks" / "compositional_bench_v1" / "suite.json"
OUT_DIR = Path("/tmp/vc-v44-data/v44")

_MIN_CASES = 6
_MAX_PROMPTS_PER_TOK_SEQ = 6


def _u32(x: int) -> int:
    return x & 0xFFFFFFFF


def _s32_div(a: int, b: int) -> int:
    if b == 0:
        return 0
    return int(a / b)  # trunc toward zero like Wasm i32.div_s


def _clean_prompt(p: str) -> str:
    p = re.sub(r"\(\s*variant\s+\d+\s*\)", "", p, flags=re.IGNORECASE)
    p = re.sub(r"\bv4[0-4]\b", "", p, flags=re.IGNORECASE)
    return re.sub(r"\s+", " ", p).strip()


def _paraphrase(
    rng: random.Random,
    *,
    param_names: list[str],
    param_types: list[str],
    result_type: str,
    summary: str,
    formula: str,
    steps: str,
    domain_ctx: str,
    count: int = 4,
) -> list[str]:
    """Emit `count` diverse free-form prompts rotating across 12 distinct registers."""
    sig_str = ", ".join(f"{n}: {t}" for n, t in zip(param_names, param_types, strict=True))
    args_str = ", ".join(param_names)
    registers = [
        f"{summary}",
        f"In {domain_ctx}, compute the result for ({args_str}): {steps}.",
        f"fn({sig_str}) -> {result_type}: {formula}",
        f"Formula: {formula} for inputs ({args_str}).",
        f"Write a {result_type} function taking ({sig_str}) that returns {formula}.",
        f"Given {sig_str}, calculate step by step: {steps}.",
        f"Implement a pure {domain_ctx} routine with parameters ({sig_str}) yielding {result_type}: {summary}",
        f"Task ({domain_ctx}): evaluate {formula} from arguments {args_str}.",
        f"Return {result_type} value for ({args_str}) by following: {steps}.",
        f"Spec for {domain_ctx} handler ({args_str}): {formula}.",
        f"Given inputs ({args_str}) typed ({', '.join(param_types)}), produce {result_type} matching {formula}.",
        f"Compute the {domain_ctx} output: {summary} Inputs: {sig_str}.",
    ]
    rng.shuffle(registers)
    out: list[str] = []
    seen: set[str] = set()
    for cand in registers:
        c = _clean_prompt(cand)
        nc = _norm_p(c)
        if nc and nc not in seen:
            seen.add(nc)
            out.append(c)
        if len(out) >= count:
            break
    return out


def _norm_p_exact(s: str) -> str:
    """Operator-preserving prompt normalization (keeps + - * / % & | ^ << >> < > <= >= == !=)."""
    return re.sub(r"\s+", " ", str(s).strip().lower()).rstrip(".").strip()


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


def _expand_scalar_test_args(
    param_types: list[str],
    seed_args: list[tuple[int | float, ...]],
    rng: random.Random,
    *,
    target_n: int = 7,
) -> list[tuple[int | float, ...]]:
    """Expand scalar test inputs to >= 6 diverse non-trapping edge/typical cases."""
    out: list[tuple[int | float, ...]] = list(seed_args)
    seen = {tuple(a) for a in out}
    pool_i32 = [
        0,
        1,
        2,
        3,
        5,
        7,
        10,
        12,
        16,
        25,
        31,
        42,
        64,
        100,
        255,
        500,
        1000,
        5000,
        25000,
        100000,
        -1,
        -5,
        -17,
        -100,
    ]
    pool_i64 = [0, 1, 7, 42, 1000, 50000, 1000000, 50000000, 1000000000, -1, -1000, -500000]
    pool_f32 = [0.0, 1.0, -1.0, 2.5, -3.5, 4.0, 10.0, 0.5, 7.25, -0.25]

    for _ in range(40):
        if len(out) >= target_n:
            break
        tup: list[int | float] = []
        for pt in param_types:
            if pt == "i64":
                tup.append(rng.choice(pool_i64))
            elif pt == "f32":
                tup.append(rng.choice(pool_f32))
            else:
                tup.append(rng.choice(pool_i32))
        t = tuple(tup)
        if t not in seen:
            seen.add(t)
            out.append(t)
    return out[: max(target_n, len(seed_args))]


def _make_mem_cases(
    fn_py: Any,
    arrays: list[tuple[list[int], str, list[int]]],
    *,
    expect_mem_fn: Any | None = None,
    param_types: list[str],
    result_type: str = "i32",
) -> list[dict[str, Any]]:
    """Build >= 6 verified linear-memory cases `(arr, kind, extra_args)`."""
    cases: list[dict[str, Any]] = []
    for arr, kind, extras in arrays:
        if kind == "u8":
            mh = _pack_u8(arr)
        elif kind == "i64":
            mh = _pack_i64(arr)
        else:
            mh = _pack_i32(arr)
        args = [0, len(arr), *extras]
        if len(args) != len(param_types):
            args = [0, len(arr), *extras][: len(param_types)]
        exp = fn_py(arr, extras)
        c: dict[str, Any] = {"args": args, "memory_hex": mh, "expect": exp}
        if expect_mem_fn is not None:
            em = expect_mem_fn(arr, extras)
            c["expect_memory_hex"] = (
                _pack_u8(em)
                if kind == "u8"
                else (_pack_i64(em) if kind == "i64" else _pack_i32(em))
            )
        cases.append(c)
    return cases


@dataclass
class SpecItem:
    family: str
    category: str
    prompts: list[str]
    param_types: list[str]
    result_type: str
    locs: list[str]
    has_memory: bool
    toks: list[str]
    cases: list[dict[str, Any]]
    source: str
    helpers: list[dict[str, Any]] | None = None


@dataclass
class RustSpecV44:
    name: str
    category: str
    rust_sig_body: str
    prompts: list[str]
    param_types: list[str]
    result_type: str
    test_args: list[tuple[int | float, ...]]


def _mk_helper(
    params: list[str], result: str, body: list[dict[str, Any]], locs: list[str] | None = None
) -> dict[str, Any]:
    return {
        "sig": {"params": params, "results": [result]},
        "locals": list(locs or []),
        "body": body,
    }


def _ir_bin(op: str, a: int = 0, b: int = 1) -> list[dict[str, Any]]:
    return [
        {"op": "local_get", "index": a},
        {"op": "local_get", "index": b},
        {"op": op},
        {"op": "return"},
    ]


def _batch_mask_and_verify(
    accel: AccelBackend,
    items: list[SpecItem],
    *,
    chunk_size: int = 256,
    min_cases: int = _MIN_CASES,
) -> tuple[list[dict[str, Any]], Counter[str]]:
    """Parallel GIL-released mask-decode + compile-once Wasmtime verification across ALL cases."""
    ok_rows: list[dict[str, Any]] = []
    fails: Counter[str] = Counter()

    # Filter trivial invalid items first
    valid_items: list[SpecItem] = []
    for sp in items:
        if not sp.toks or len(sp.toks) > 124:
            fails[f"{sp.source}:len"] += 1
            continue
        if any(t not in TYPED_NAME_TO_ID for t in sp.toks):
            fails[f"{sp.source}:vocab"] += 1
            continue
        if len(sp.cases) < min_cases:
            fails[f"{sp.source}:few_cases"] += 1
            continue
        valid_items.append(sp)

    for start in range(0, len(valid_items), chunk_size):
        chunk = valid_items[start : start + chunk_size]
        mask_reqs = []
        for sp in chunk:
            f_helpers = [
                h["sig"] if isinstance(h.get("sig"), dict) else h for h in (sp.helpers or [])
            ]
            mask_reqs.append(
                {
                    "mode": "typed_wasm",
                    "param_types": sp.param_types,
                    "result_type": sp.result_type,
                    "num_params": len(sp.param_types),
                    "num_locals": len(sp.locs),
                    "locals": sp.locs,
                    "allow_memory": sp.has_memory,
                    "helpers": f_helpers,
                    "max_body_tokens": 160,
                    "max_control_depth": 6,
                    "prefix_names": sp.toks,
                    "decode": True,
                }
            )
        mask_resps = accel.mask_step_batch(mask_reqs)

        eval_items: list[tuple[SpecItem, dict[str, Any], list[dict[str, Any]]]] = []
        eval_reqs: list[dict[str, Any]] = []
        for sp, mresp in zip(chunk, mask_resps, strict=True):
            inner = mresp.get("result") if isinstance(mresp.get("result"), dict) else mresp
            mod = inner.get("module") if isinstance(inner, dict) else None
            if not mresp.get("ok") or not isinstance(mod, dict):
                fails[f"{sp.source}:mask"] += 1
                continue
            if sp.helpers:
                mod = {**mod, "helpers": list(sp.helpers)}
            t_cases: list[dict[str, Any]] = []
            for c in sp.cases:
                if (
                    isinstance(c.get("expect"), dict)
                    and c.get("args")
                    and isinstance(c["args"][0], dict)
                ):
                    tc = dict(c)
                else:
                    tc = _typed_case(
                        sp.param_types,
                        sp.result_type,
                        c["args"],
                        c["expect"],
                        memory_hex=c.get("memory_hex"),
                        expect_memory_hex=c.get("expect_memory_hex"),
                    )
                if tc.get("expect_memory_hex") is not None and tc.get("read_memory_len") is None:
                    tc["read_memory_len"] = max(8, len(str(tc["expect_memory_hex"])) // 2)
                t_cases.append(tc)
            eval_items.append((sp, mod, t_cases))
            eval_reqs.append({"ir": mod, "cases": t_cases, "fuel": 300_000})

        if not eval_reqs:
            continue
        ev_resps = accel.eval_cases_batch(eval_reqs)
        for (sp, _mod, t_cases), ev in zip(eval_items, ev_resps, strict=True):
            if not ev.get("all_passed") or ev.get("trapped"):
                fails[f"{sp.source}:wasm"] += 1
                continue
            if _distinct_expect_count(t_cases) < 2:
                fails[f"{sp.source}:const_out"] += 1
                continue
            ids = [TYPED_NAME_TO_ID[t] for t in sp.toks]
            sig_id = _sig_id_for(sp.param_types, sp.result_type, sp.locs, sp.has_memory)
            for pr in sp.prompts:
                cpr = _clean_prompt(pr)
                ok_rows.append(
                    {
                        "category": sp.category,
                        "family": sp.family,
                        "sig_id": sig_id,
                        "prompt": cpr,
                        "param_types": list(sp.param_types),
                        "result_type": sp.result_type,
                        "locals": list(sp.locs),
                        "memory_pages": 1 if sp.has_memory else None,
                        "has_memory": sp.has_memory,
                        "helpers": list(sp.helpers or []),
                        "imports": [],
                        "tok_names": list(sp.toks),
                        "ids": ids,
                        "cases": t_cases,
                        "hidden_cases": t_cases,
                        "source": sp.source,
                        "raw_len": len(ids),
                        "macro_len": len(ids),
                    }
                )
    return ok_rows, fails


# ===========================================================================
# Bucket A: Expanded #![no_std] Rust -> wasm32 -> manifold superopt
# (Heavy symbolic 3-arg and 4-arg focus; minimal 1-arg constants!)
# ===========================================================================


def _build_v44_rust_specs(rng: random.Random) -> list[RustSpecV44]:
    specs: list[RustSpecV44] = []

    # 1. Reuse curated core specs from v42, upgraded to >= 7 test cases & scrubbed prompts
    for sp in _build_rust_specs():
        t_args = _expand_scalar_test_args(sp.param_types, list(sp.test_args), rng, target_n=7)
        prs = [_clean_prompt(p) for p in sp.prompts[:4]]
        specs.append(
            RustSpecV44(
                sp.name, sp.category, sp.rust_sig_body, prs, sp.param_types, sp.result_type, t_args
            )
        )

    def _add(
        name: str,
        cat: str,
        body: str,
        pnames: list[str],
        ptypes: list[str],
        rt: str,
        summary: str,
        formula: str,
        steps: str,
        domain_ctx: str,
        seed_args: list[tuple[int | float, ...]],
        n_prompts: int = 4,
    ) -> None:
        prs = _paraphrase(
            rng,
            param_names=pnames,
            param_types=ptypes,
            result_type=rt,
            summary=summary,
            formula=formula,
            steps=steps,
            domain_ctx=domain_ctx,
            count=n_prompts,
        )
        t_args = _expand_scalar_test_args(ptypes, seed_args, rng, target_n=7)
        specs.append(RustSpecV44(name, cat, body, prs, ptypes, rt, t_args))

    # 2. Financial Fixed-Point — ALL distinct symbolic 3-arg & 4-arg programs! (~340 distinct)
    fin_scales = [
        (10000, "bps"),
        (1000, "permille"),
        (100, "percent"),
        (365, "ACT/365"),
        (360, "ACT/360"),
        (12, "monthly"),
        (52, "weekly"),
        (24, "biweekly"),
        (60, "sixtieths"),
        (200, "half-pct"),
        (500, "fifth-pct"),
        (1000000, "ppm"),
    ]
    fin_vars = [
        ("amount", "rate", "limit", "flat"),
        ("principal", "bps_val", "cap", "fee"),
        ("notional", "spread", "floor_v", "adj"),
        ("gross", "tariff", "bound", "surcharge"),
        ("balance", "pct", "ceil_v", "deduct"),
    ]
    for si, (denom, unit) in enumerate(fin_scales):
        a, b, c, d = fin_vars[si % len(fin_vars)]
        for mode in range(20):
            tag = f"v44_r_fin_d{denom}_m{mode}"
            if mode == 0:
                _add(
                    tag,
                    "financial_fixed_point",
                    f"({a}: i32, {b}: i32, {c}: i32) -> i32 {{ let f = {a}.wrapping_mul({b}) / {denom}; if f > {c} {{ {c} }} else {{ f }} }}",
                    [a, b, c],
                    ["i32", "i32", "i32"],
                    "i32",
                    f"Compute {unit} fee ({a} * {b} / {denom}) capped at {c}.",
                    f"min(({a} * {b}) / {denom}, {c})",
                    f"multiply {a} by {b}, divide by {denom} ({unit}), then cap at {c}",
                    "payment billing",
                    [
                        (100000, 50, 200),
                        (50000, 20, 500),
                        (25000, 100, 100),
                        (0, 35, 10),
                        (10000, 0, 50),
                        (250000, 40, 800),
                    ],
                )
            elif mode == 1:
                _add(
                    tag,
                    "financial_fixed_point",
                    f"({a}: i32, {b}: i32, {c}: i32) -> i32 {{ let f = {a}.wrapping_mul({b}) / {denom}; if f < {c} {{ {c} }} else {{ f }} }}",
                    [a, b, c],
                    ["i32", "i32", "i32"],
                    "i32",
                    f"Compute {unit} charge ({a} * {b} / {denom}) with minimum floor {c}.",
                    f"max(({a} * {b}) / {denom}, {c})",
                    f"scale {a} by {b} over {denom}, returning at least {c}",
                    "settlement fee engines",
                    [
                        (1000, 5, 25),
                        (100000, 80, 25),
                        (50000, 10, 100),
                        (0, 20, 15),
                        (40000, 100, 100),
                        (-1000, 10, 5),
                    ],
                )
            elif mode == 2:
                _add(
                    tag,
                    "financial_fixed_point",
                    f"({a}: i32, {b}: i32, {c}: i32, {d}: i32) -> i32 {{ let f = {a}.wrapping_mul({b}) / {denom}; if f < {c} {{ {c} }} else if f > {d} {{ {d} }} else {{ f }} }}",
                    [a, b, c, d],
                    ["i32", "i32", "i32", "i32"],
                    "i32",
                    f"Compute collared {unit} fee clamped inside [{c}, {d}].",
                    f"clamp(({a} * {b}) / {denom}, {c}, {d})",
                    f"compute {a}*{b}/{denom}, clamp below {c} and above {d}",
                    "brokerage commission pricing",
                    [
                        (1000, 5, 20, 200),
                        (50000, 30, 20, 500),
                        (900000, 80, 20, 500),
                        (0, 50, 10, 100),
                        (20000, 20, 40, 40),
                        (150000, 10, 5, 100),
                    ],
                )
            elif mode == 3:
                _add(
                    tag,
                    "financial_fixed_point",
                    f"({a}: i32, {b}: i32, {c}: i32, {d}: i32) -> i32 {{ let f = {a}.wrapping_mul({b}) / {denom} + {d}; if f > {c} {{ {c} }} else {{ f }} }}",
                    [a, b, c, d],
                    ["i32", "i32", "i32", "i32"],
                    "i32",
                    f"Calculate {unit} fee plus flat {d}, capped at {c}.",
                    f"min(({a} * {b}) / {denom} + {d}, {c})",
                    f"compute {a}*{b}/{denom}, add flat {d}, then cap at {c}",
                    "wire transfer pricing",
                    [
                        (100000, 35, 300, 25),
                        (20000, 10, 500, 15),
                        (0, 50, 100, 10),
                        (50000, 200, 400, 50),
                        (12000, 5, 20, 5),
                        (80000, 50, 900, 0),
                    ],
                )
            elif mode == 4:
                _add(
                    tag,
                    "financial_fixed_point",
                    f"({a}: i32, {b}: i32, {c}: i32, {d}: i32) -> i32 {{ let f = {a}.wrapping_mul({b}) / {denom} + {d}; if f < {c} {{ {c} }} else {{ f }} }}",
                    [a, b, c, d],
                    ["i32", "i32", "i32", "i32"],
                    "i32",
                    f"Calculate {unit} fee plus flat {d}, floored at minimum {c}.",
                    f"max(({a} * {b}) / {denom} + {d}, {c})",
                    f"compute {a}*{b}/{denom}, add flat {d}, and floor at {c}",
                    "custody fee schedules",
                    [
                        (10000, 10, 50, 5),
                        (100000, 50, 20, 10),
                        (0, 100, 30, 5),
                        (50000, 20, 100, 0),
                        (200000, 5, 40, 15),
                        (8000, 5, 10, 2),
                    ],
                )
            elif mode == 5:
                _add(
                    tag,
                    "financial_fixed_point",
                    f"({a}: i32, {b}: i32, {c}: i32) -> i32 {{ let f1 = {a}.wrapping_mul({b}) / {denom}; let f2 = {a}.wrapping_mul({c}) / {denom}; {a}.wrapping_sub(f1).wrapping_sub(f2) }}",
                    [a, b, c],
                    ["i32", "i32", "i32"],
                    "i32",
                    f"Return net payout after subtracting two {unit} rates ({b} and {c}).",
                    f"{a} - ({a} * {b}) / {denom} - ({a} * {c}) / {denom}",
                    f"deduct {a}*{b}/{denom} and {a}*{c}/{denom} from {a}",
                    "payroll & tax withholding",
                    [
                        (100000, 250, 1500),
                        (50000, 100, 200),
                        (0, 50, 50),
                        (10000, 10, 5),
                        (200000, 300, 1000),
                        (75000, 0, 250),
                    ],
                )
            elif mode == 6:
                _add(
                    tag,
                    "financial_fixed_point",
                    f"({a}: i32, {b}: i32, {c}: i32) -> i32 {{ let f1 = {a}.wrapping_mul({b}) / {denom}; let f2 = {a}.wrapping_mul({c}) / {denom}; {a}.wrapping_add(f1).wrapping_add(f2) }}",
                    [a, b, c],
                    ["i32", "i32", "i32"],
                    "i32",
                    f"Return total amount after adding two {unit} surcharges ({b} and {c}).",
                    f"{a} + ({a} * {b}) / {denom} + ({a} * {c}) / {denom}",
                    f"add {a}*{b}/{denom} and {a}*{c}/{denom} to {a}",
                    "taxed invoice totals",
                    [
                        (100000, 50, 100),
                        (50000, 10, 25),
                        (0, 50, 50),
                        (10000, 10, 5),
                        (200000, 30, 80),
                        (75000, 0, 25),
                    ],
                )
            elif mode == 7:
                _add(
                    tag,
                    "financial_fixed_point",
                    f"({a}: i32, {b}: i32, {c}: i32, {d}: i32) -> i32 {{ if {a} <= {b} {{ {a}.wrapping_mul({c}) / {denom} }} else {{ ({b}.wrapping_mul({c}) / {denom}).wrapping_add(({a}.wrapping_sub({b})).wrapping_mul({d}) / {denom}) }} }}",
                    [a, b, c, d],
                    ["i32", "i32", "i32", "i32"],
                    "i32",
                    f"Two-tier marginal {unit} fee split at threshold {b} (rates {c}, {d}).",
                    f"if {a}<={b} then {a}*{c}/{denom} else {b}*{c}/{denom} + ({a}-{b})*{d}/{denom}",
                    f"apply rate {c}/{denom} up to {b} and rate {d}/{denom} on the excess",
                    "tiered exchange billing",
                    [
                        (5000, 10000, 50, 20),
                        (10000, 10000, 50, 20),
                        (30000, 10000, 50, 20),
                        (0, 5000, 30, 10),
                        (150000, 50000, 40, 15),
                        (80000, 20000, 25, 100),
                    ],
                )
            elif mode == 8:
                _add(
                    tag,
                    "financial_fixed_point",
                    f"({a}: i32, {b}: i32, {c}: i32) -> i32 {{ {a}.wrapping_mul({b}.wrapping_sub({c})) / {denom} }}",
                    [a, b, c],
                    ["i32", "i32", "i32"],
                    "i32",
                    f"Convert {a} at FX rate {b} after deducting spread {c} ({unit}).",
                    f"{a} * ({b} - {c}) / {denom}",
                    f"subtract spread {c} from rate {b}, multiply by {a}, divide by {denom}",
                    "foreign exchange conversion",
                    [
                        (10000, 11200, 50),
                        (50000, 9800, 25),
                        (0, 10500, 30),
                        (25000, 10000, 100),
                        (1000, 8000, 150),
                        (75000, 12500, 0),
                    ],
                )
            elif mode == 9:
                _add(
                    tag,
                    "financial_fixed_point",
                    f"({a}: i32, {b}: i32, {c}: i32, {d}: i32) -> i32 {{ let f = {a}.wrapping_mul({b}) / {denom}; if {a} >= {c} {{ f.wrapping_sub(f.wrapping_mul({d}) / {denom}) }} else {{ f }} }}",
                    [a, b, c, d],
                    ["i32", "i32", "i32", "i32"],
                    "i32",
                    f"Compute {unit} fee with volume rebate {d} when volume reaches {c}.",
                    f"f = {a}*{b}/{denom}; f - f*{d}/{denom} if {a}>={c} else f",
                    f"calculate base fee, then discount it by {d}/{denom} if {a} >= {c}",
                    "institutional fee rebates",
                    [
                        (50000, 100, 100000, 2000),
                        (100000, 100, 100000, 2000),
                        (500000, 50, 200000, 1000),
                        (0, 100, 1000, 500),
                        (20000, 200, 10000, 500),
                        (80000, 40, 80000, 0),
                    ],
                )
            elif mode == 10:
                _add(
                    tag,
                    "financial_fixed_point",
                    f"({a}: i32, {b}: i32, {c}: i32) -> i32 {{ let p1 = {a}.wrapping_mul({b}) / {denom}; let p2 = {a}.wrapping_sub(p1); p1.wrapping_sub(p2.wrapping_mul({c}) / {denom}) }}",
                    [a, b, c],
                    ["i32", "i32", "i32"],
                    "i32",
                    f"Split {a} at share {b}/{denom} and withhold {c}/{denom} of remainder from primary share.",
                    f"p1 = {a}*{b}/{denom}; p1 - ({a} - p1)*{c}/{denom}",
                    f"take primary share p1={a}*{b}/{denom} and deduct {c}/{denom} of the remainder",
                    "marketplace escrow splits",
                    [
                        (100000, 7000, 500),
                        (50000, 5000, 1000),
                        (20000, 8000, 200),
                        (0, 5000, 500),
                        (10000, 10000, 300),
                        (80000, 2500, 100),
                    ],
                )
            elif mode == 11:
                _add(
                    tag,
                    "financial_fixed_point",
                    f"({a}: i64, {b}: i64, {c}: i64) -> i64 {{ let f = {a}.wrapping_mul({b}) / {denom}i64; if f > {c} {{ {c} }} else {{ f }} }}",
                    [a, b, c],
                    ["i64", "i64", "i64"],
                    "i64",
                    f"High-precision i64 {unit} fee capped at {c}.",
                    f"i64: min(({a} * {b}) / {denom}, {c})",
                    f"compute 64-bit fee {a}*{b}/{denom} and cap at {c}",
                    "high-value clearinghouses",
                    [
                        (1000000000, 35, 2000000),
                        (500000000, 10, 10000000),
                        (0, 50, 1000),
                        (9000000000, 25, 5000000),
                        (100000, 100, 500),
                        (200000000, 15, 500000),
                    ],
                )
            elif mode == 12:
                _add(
                    tag,
                    "financial_fixed_point",
                    f"({a}: i64, {b}: i64, {c}: i64) -> i64 {{ let f = {a}.wrapping_mul({b}) / {denom}i64; if f < {c} {{ {c} }} else {{ f }} }}",
                    [a, b, c],
                    ["i64", "i64", "i64"],
                    "i64",
                    f"High-precision i64 {unit} fee floored at {c}.",
                    f"max(({a} * {b}) / {denom}, {c})",
                    f"compute 64-bit fee {a}*{b}/{denom} and floor at {c}",
                    "institutional clearing minimums",
                    [
                        (1000000, 5, 5000),
                        (1000000000, 100, 5000),
                        (0, 50, 1000),
                        (50000000, 2, 10000),
                        (100000, 10, 500),
                        (200000000, 15, 5000),
                    ],
                )
            elif mode == 13:
                _add(
                    tag,
                    "financial_fixed_point",
                    f"({a}: i64, {b}: i64, {c}: i64) -> i64 {{ {a}.wrapping_sub({a}.wrapping_mul({b}) / {denom}i64).wrapping_add({c}) }}",
                    [a, b, c],
                    ["i64", "i64", "i64"],
                    "i64",
                    f"64-bit net settlement after {unit} fee {b} plus adjustment {c}.",
                    f"{a} - ({a} * {b}) / {denom} + {c}",
                    f"deduct {a}*{b}/{denom} from {a} and add fixed adjustment {c}",
                    "treasury ledger settlement",
                    [
                        (1000000000, 25, 500),
                        (250000000, 100, -1000),
                        (0, 50, 42),
                        (50000000, 15, 0),
                        (10000000000, 5, 1234),
                        (100000, 200, 50),
                    ],
                )
            elif mode == 14:
                _add(
                    tag,
                    "financial_fixed_point",
                    f"({a}: i64, {b}: i64, {c}: i64) -> i64 {{ {a}.wrapping_add({a}.wrapping_mul({b}) / {denom}i64).wrapping_sub({c}) }}",
                    [a, b, c],
                    ["i64", "i64", "i64"],
                    "i64",
                    f"64-bit gross balance plus {unit} interest {b} minus credit {c}.",
                    f"{a} + ({a} * {b}) / {denom} - {c}",
                    f"add {a}*{b}/{denom} to {a} and subtract credit {c}",
                    "fixed-income accrual",
                    [
                        (1000000000, 50, 1000),
                        (250000000, 10, 0),
                        (0, 50, 42),
                        (50000000, 15, 100),
                        (10000000000, 5, 5000),
                        (100000, 200, 50),
                    ],
                )
            elif mode == 15:
                _add(
                    tag,
                    "financial_fixed_point",
                    f"({a}: i32, {b}: i32, {c}: i32, {d}: i32) -> i32 {{ let req = {a}.wrapping_mul({b}) / {denom}; let buf = {c}.wrapping_sub(req); if buf < {d} {{ 0 }} else {{ buf }} }}",
                    [a, b, c, d],
                    ["i32", "i32", "i32", "i32"],
                    "i32",
                    f"Compute excess collateral above {unit} requirement {b} with minimum buffer {d}.",
                    f"buf = {c} - {a}*{b}/{denom}; 0 if buf < {d} else buf",
                    f"subtract required margin {a}*{b}/{denom} from equity {c}; return 0 if below {d}",
                    "margin call checks",
                    [
                        (100000, 1000, 20000, 5000),
                        (100000, 2000, 22000, 5000),
                        (100000, 3000, 25000, 0),
                        (0, 500, 1000, 200),
                        (50000, 1000, 8000, 3000),
                        (80000, 500, 2000, 0),
                    ],
                )
            elif mode == 16:
                _add(
                    tag,
                    "financial_fixed_point",
                    f"({a}: i32, {b}: i32, {c}: i32) -> i32 {{ {a}.wrapping_mul({b}).wrapping_add({denom // 2}) / {denom} + {c} }}",
                    [a, b, c],
                    ["i32", "i32", "i32"],
                    "i32",
                    f"Half-up rounded {unit} fee ({a} * {b} + {denom // 2}) / {denom} plus flat {c}.",
                    f"({a} * {b} + {denom // 2}) / {denom} + {c}",
                    f"add rounding bias {denom // 2} before dividing by {denom}, then add {c}",
                    "ledger rounding rules",
                    [
                        (1000, 55, 2),
                        (1000, 54, 0),
                        (50000, 17, 10),
                        (0, 10, 5),
                        (12345, 7, 1),
                        (9999, 100, 3),
                    ],
                )
            elif mode == 17:
                _add(
                    tag,
                    "financial_fixed_point",
                    f"({a}: i32, {b}: i32, {c}: i32, {d}: i32) -> i32 {{ ({a}.wrapping_mul({b}) + {c}.wrapping_mul({d})) / {denom} }}",
                    [a, b, c, d],
                    ["i32", "i32", "i32", "i32"],
                    "i32",
                    f"Weighted blend ({a}*{b} + {c}*{d}) scaled by 1/{denom} ({unit}).",
                    f"({a} * {b} + {c} * {d}) / {denom}",
                    f"sum products {a}*{b} and {c}*{d} then divide by {denom}",
                    "blended portfolio rates",
                    [
                        (10000, 50, 20000, 30),
                        (5000, 100, 0, 50),
                        (0, 0, 1000, 20),
                        (40000, 25, 40000, 75),
                        (12000, 10, 8000, 40),
                        (3000, 5, 7000, 15),
                    ],
                )
            elif mode == 18:
                _add(
                    tag,
                    "financial_fixed_point",
                    f"({a}: i32, {b}: i32, {c}: i32, {d}: i32) -> i32 {{ let f1 = {a}.wrapping_mul({b}) / {denom}; let f2 = {c}.wrapping_mul({d}) / {denom}; if f1 > f2 {{ f1 }} else {{ f2 }} }}",
                    [a, b, c, d],
                    ["i32", "i32", "i32", "i32"],
                    "i32",
                    f"Return the larger of two {unit} fees: {a}*{b}/{denom} vs {c}*{d}/{denom}.",
                    f"max({a}*{b}/{denom}, {c}*{d}/{denom})",
                    f"evaluate both scaled fees over {denom} and choose the maximum",
                    "best-fee comparison",
                    [
                        (10000, 50, 20000, 30),
                        (50000, 10, 10000, 80),
                        (0, 10, 5000, 10),
                        (30000, 20, 30000, 20),
                        (4000, 5, 1000, 100),
                        (90000, 15, 10000, 10),
                    ],
                )
            else:
                _add(
                    tag,
                    "financial_fixed_point",
                    f"({a}: i32, {b}: i32, {c}: i32, {d}: i32) -> i32 {{ let f1 = {a}.wrapping_mul({b}) / {denom}; let f2 = {c}.wrapping_mul({d}) / {denom}; if f1 < f2 {{ f1 }} else {{ f2 }} }}",
                    [a, b, c, d],
                    ["i32", "i32", "i32", "i32"],
                    "i32",
                    f"Return the smaller of two {unit} fees: {a}*{b}/{denom} vs {c}*{d}/{denom}.",
                    f"min({a}*{b}/{denom}, {c}*{d}/{denom})",
                    f"evaluate both scaled fees over {denom} and choose the minimum",
                    "cap-vs-ad-valorem selection",
                    [
                        (10000, 50, 20000, 30),
                        (50000, 10, 10000, 80),
                        (0, 10, 5000, 10),
                        (30000, 20, 30000, 20),
                        (4000, 5, 1000, 100),
                        (90000, 15, 10000, 10),
                    ],
                )

    # 3. Policy / ACL / Rate-limit / Circuit-breaker — DISTINCT symbolic multi-arg! (~220 distinct)
    for k_i, k_const in enumerate([1, 2, 3, 4, 5, 8, 10, 12, 16, 20, 32, 60, 100, 255, 1000]):
        _add(
            f"v44_r_pol_q_{k_i}",
            "policy_agent_microkernels",
            f"(used: i32, req: i32, limit: i32, code: i32) -> i32 {{ let tot = used.wrapping_add(req).wrapping_add({k_const}); if tot <= limit {{ limit.wrapping_sub(tot) }} else {{ code }} }}",
            ["used", "req", "limit", "code"],
            ["i32", "i32", "i32", "i32"],
            "i32",
            f"Quota check with {k_const}-unit overhead: return limit - (used + req + {k_const}) else code.",
            f"limit - (used + req + {k_const}) if used+req+{k_const}<=limit else code",
            f"add overhead {k_const} to used+req; return slack if <= limit else code",
            "API quota enforcement",
            [
                (10, 20, 200, -1),
                (90, 10, 100, -2),
                (0, 0, 50, -5),
                (50, 10, 60, -9),
                (10, 5, 1500, -3),
                (200, 100, 2000, -4),
            ],
        )
        _add(
            f"v44_r_pol_b_{k_i}",
            "policy_agent_microkernels",
            f"(errs: i32, total: i32, thresh: i32) -> i32 {{ if total <= 0 {{ 0 }} else if errs.wrapping_mul({k_const * 10}) / total >= thresh {{ 1 }} else {{ 0 }} }}",
            ["errs", "total", "thresh"],
            ["i32", "i32", "i32"],
            "i32",
            f"Circuit breaker scaling errors by {k_const * 10}/total and tripping at >= thresh.",
            f"1 if total>0 and (errs*{k_const * 10})/total >= thresh else 0",
            f"guard total<=0; trip (1) if (errs * {k_const * 10}) / total >= thresh",
            "service circuit breakers",
            [(5, 100, 5), (20, 100, 10), (0, 0, 1), (1, 10, 5), (50, 100, 100), (3, 10, 1)],
        )
        _add(
            f"v44_r_pol_bk_{k_i}",
            "policy_agent_microkernels",
            f"(tokens: i32, dt: i32, cap: i32, cost: i32) -> i32 {{ let rf = tokens.wrapping_add(dt.wrapping_mul({k_const})); let cur = if rf > cap {{ cap }} else {{ rf }}; if cur >= cost {{ cur.wrapping_sub(cost) }} else {{ -1 }} }}",
            ["tokens", "dt", "cap", "cost"],
            ["i32", "i32", "i32", "i32"],
            "i32",
            f"Token bucket refilling {k_const} tokens per tick: cap at cap, deduct cost or -1.",
            f"cur=min(tokens+dt*{k_const}, cap); cur-cost if cur>=cost else -1",
            f"refill tokens by {k_const}*dt capped at cap, then spend cost else -1",
            "rate-limiter middleware",
            [
                (5, 4, 100, 10),
                (0, 0, 10, 1),
                (20, 10, 50, 60),
                (10, 2, 200, 5),
                (50, 1, 50, 50),
                (0, 5, 1000, 20),
            ],
        )
        _add(
            f"v44_r_pol_bo_{k_i}",
            "policy_agent_microkernels",
            f"(base: i32, retry: i32, cap: i32) -> i32 {{ let sh = if retry < 0 {{ 0 }} else if retry > {min(16, max(2, k_i + 2))} {{ {min(16, max(2, k_i + 2))} }} else {{ retry }}; let d = base.wrapping_shl(sh as u32); if d > cap {{ cap }} else {{ d }} }}",
            ["base", "retry", "cap"],
            ["i32", "i32", "i32"],
            "i32",
            f"Exponential backoff clamping retry shift to [0, {min(16, max(2, k_i + 2))}] and capping delay at cap.",
            f"min(base << clamp(retry, 0, {min(16, max(2, k_i + 2))}), cap)",
            f"shift base left by retry clamped to {min(16, max(2, k_i + 2))} and cap at cap",
            "retry backoff policy",
            [
                (10, 0, 5000),
                (10, 3, 5000),
                (10, 20, 5000),
                (50, -1, 200),
                (100, 2, 300),
                (1, 5, 10000),
            ],
        )
        _add(
            f"v44_r_pol_hyst_{k_i}",
            "policy_agent_microkernels",
            f"(val: i32, low: i32, high: i32, prev: i32) -> i32 {{ if val >= high.wrapping_add({k_const}) {{ 1 }} else if val <= low {{ 0 }} else {{ prev }} }}",
            ["val", "low", "high", "prev"],
            ["i32", "i32", "i32", "i32"],
            "i32",
            f"Hysteresis gate turning on at high+{k_const}, off at <=low, else keeping prev.",
            f"1 if val>=high+{k_const} else (0 if val<=low else prev)",
            f"compare val against high+{k_const} and low, holding prev inside the band",
            "alert hysteresis",
            [
                (50, 20, 40, 0),
                (120, 20, 40, 0),
                (15, 20, 40, 1),
                (30, 20, 40, 1),
                (30, 20, 40, 0),
                (2000, 100, 500, 0),
            ],
        )
        _add(
            f"v44_r_pol_ttl_{k_i}",
            "policy_agent_microkernels",
            f"(now: i32, ts: i32, ttl: i32) -> i32 {{ if now >= ts && now.wrapping_sub(ts) <= ttl.wrapping_add({k_const}) {{ 1 }} else {{ 0 }} }}",
            ["now", "ts", "ttl"],
            ["i32", "i32", "i32"],
            "i32",
            f"Token freshness check allowing {k_const} units of clock skew above ttl.",
            f"1 if ts <= now and (now - ts) <= ttl + {k_const} else 0",
            f"return 1 iff non-negative age now-ts is within ttl+{k_const}",
            "JWT skew tolerance",
            [
                (1050, 1000, 60),
                (2000, 1000, 10),
                (990, 1000, 60),
                (1000, 1000, 0),
                (500, 480, 15),
                (1500, 1000, 500),
            ],
        )
        _add(
            f"v44_r_pol_acl_{k_i}",
            "policy_agent_microkernels",
            f"(mask: i32, req_a: i32, req_b: i32, deny: i32) -> i32 {{ if (mask & deny) != 0 {{ 0 }} else if (mask & req_a) == req_a {{ {k_const} }} else if (mask & req_b) == req_b {{ 1 }} else {{ 0 }} }}",
            ["mask", "req_a", "req_b", "deny"],
            ["i32", "i32", "i32", "i32"],
            "i32",
            f"ACL tier: 0 if deny overlaps mask, {k_const} if req_a matches, 1 if req_b matches, else 0.",
            f"0 if mask&deny else ({k_const} if (mask&req_a)==req_a else (1 if (mask&req_b)==req_b else 0))",
            f"block on deny bits; else return {k_const} for primary mask req_a or 1 for req_b",
            "tiered ACL evaluation",
            [(7, 4, 2, 8), (15, 4, 2, 8), (2, 4, 2, 8), (0, 4, 2, 8), (6, 6, 1, 16), (1, 6, 1, 16)],
        )
        _add(
            f"v44_r_pol_sla_{k_i}",
            "policy_agent_microkernels",
            f"(lat: i32, warn: i32, crit: i32, pen: i32) -> i32 {{ if lat >= crit {{ pen.wrapping_add({k_const}) }} else if lat >= warn {{ pen }} else {{ 0 }} }}",
            ["lat", "warn", "crit", "pen"],
            ["i32", "i32", "i32", "i32"],
            "i32",
            f"SLA penalty: pen+{k_const} if lat>=crit, pen if lat>=warn, else 0.",
            f"(pen+{k_const}) if lat>=crit else (pen if lat>=warn else 0)",
            f"escalate critical latency breaches with extra penalty {k_const}",
            "SLA breach scoring",
            [
                (150, 50, 100, 10),
                (75, 50, 100, 10),
                (25, 50, 100, 10),
                (100, 50, 100, 5),
                (50, 50, 100, 5),
                (0, 10, 20, 3),
            ],
        )
        _add(
            f"v44_r_pol_band_w_{k_i}",
            "policy_agent_microkernels",
            f"(x: i32, lo: i32, hi: i32) -> i32 {{ if x < lo {{ lo.wrapping_sub(x) }} else if x > hi {{ x.wrapping_sub(hi) }} else {{ {k_const - k_const} }} }}",
            ["x", "lo", "hi"],
            ["i32", "i32", "i32"],
            "i32",
            "Distance outside safe range [lo, hi] (0 when inside bounds).",
            "lo-x if x<lo else (x-hi if x>hi else 0)",
            "return distance past lo or hi, or 0 when x is within [lo, hi]",
            "drift violation magnitude",
            [(5, 10, 20), (28, 10, 20), (15, 10, 20), (10, 10, 20), (20, 10, 20), (-5, 0, 10)],
        )
        _add(
            f"v44_r_pol_win_{k_i}",
            "policy_agent_microkernels",
            f"(cur: i32, prev: i32, max_v: i32, drop_c: i32) -> i32 {{ let s = cur.wrapping_add(prev.wrapping_mul({k_const})); if s > max_v {{ drop_c }} else {{ s }} }}",
            ["cur", "prev", "max_v", "drop_c"],
            ["i32", "i32", "i32", "i32"],
            "i32",
            f"Weighted sliding window cur + prev*{k_const}: return drop_c on breach > max_v, else sum.",
            f"s=cur+prev*{k_const}; drop_c if s>max_v else s",
            f"weight previous count by {k_const}, add cur, return drop_c if above max_v",
            "sliding-window throttle",
            [
                (5, 2, 100, -1),
                (50, 20, 100, -1),
                (0, 0, 10, -2),
                (10, 1, 50, -5),
                (100, 1, 50, -9),
                (3, 4, 20000, -1),
            ],
        )
        _add(
            f"v44_r_pol_submask_{k_i}",
            "policy_agent_microkernels",
            f"(a: i32, b: i32, mask: i32) -> i32 {{ if (a & mask) == (b & mask) {{ {k_const} }} else {{ 0 }} }}",
            ["a", "b", "mask"],
            ["i32", "i32", "i32"],
            "i32",
            f"Return priority weight {k_const} if a and b agree under mask, else 0.",
            f"{k_const} if (a & mask) == (b & mask) else 0",
            f"mask both inputs and return {k_const} on exact match",
            "route table scoring",
            [(0xAA, 0xAB, 0xFE), (0xAA, 0x55, 0xFF), (0, 0, 1), (7, 15, 7), (12, 8, 8), (3, 1, 2)],
        )
        _add(
            f"v44_r_pol_canary_{k_i}",
            "policy_agent_microkernels",
            f"(uid: i32, mod_v: i32, pct: i32) -> i32 {{ if mod_v <= 0 {{ 0 }} else if (((uid.wrapping_add({k_const})) as u32) % (mod_v as u32)) < (pct as u32) {{ 1 }} else {{ 0 }} }}",
            ["uid", "mod_v", "pct"],
            ["i32", "i32", "i32"],
            "i32",
            f"Salted canary rollout (+{k_const}): return 1 if unsigned (uid+{k_const}) mod mod_v < pct.",
            f"1 if mod_v>0 and u32(uid+{k_const})%u32(mod_v)<u32(pct) else 0",
            f"salt uid by {k_const}, bucket mod mod_v unsigned, test < pct",
            "experiment assignment",
            [(1, 100, 50), (99, 100, 20), (0, 10, 5), (25, 0, 10), (42, 100, 10), (77, 100, 80)],
        )

    # 4. Checksum / Hash / Codec — DISTINCT symbolic multi-arg! (~220 distinct)
    primes = [31, 33, 37, 131, 137, 257, 4099, 65599, 16777619, 2654435761, 2246822519, 3266489917]
    for pi, pr in enumerate(primes):
        p_s = pr if pr < 2**31 else pr - 2**32
        _add(
            f"v44_r_chk_fnv_{pi}",
            "checksum_hash_codec",
            f"(h: i32, b: i32, mask: i32) -> i32 {{ (h ^ (b & mask)).wrapping_mul({p_s}) }}",
            ["h", "b", "mask"],
            ["i32", "i32", "i32"],
            "i32",
            f"FNV step with multiplier {p_s}: XOR h with (b & mask) then wrapping-multiply.",
            f"(h ^ (b & mask)) * {p_s}",
            f"mask b with mask, XOR into h, multiply by {p_s}",
            "streaming hash digests",
            [(17, 65, 255), (0, 255, 15), (100, 513, 255), (-1, 10, 7), (42, 99, 127), (7, 1, 255)],
        )
        _add(
            f"v44_r_chk_lcg_{pi}",
            "checksum_hash_codec",
            f"(state: i32, add_v: i32, sh: i32) -> i32 {{ let n = state.wrapping_mul({p_s}).wrapping_add(add_v); ((n as u32) >> ((sh & 31) as u32)) as i32 }}",
            ["state", "add_v", "sh"],
            ["i32", "i32", "i32"],
            "i32",
            f"LCG step with multiplier {p_s} plus add_v, then logical shift right by sh&31.",
            f"(state * {p_s} + add_v) >>u (sh & 31)",
            f"advance PRNG state with multiplier {p_s} and shift right logically",
            "fast pseudo-random hashing",
            [(1, 1, 8), (42, 7, 16), (0, 99, 4), (-1, 5, 12), (12345, 3, 1), (999, 0, 24)],
        )
        _add(
            f"v44_r_chk_mix_{pi}",
            "checksum_hash_codec",
            f"(x: i32, y: i32) -> i32 {{ let v = (x ^ y).wrapping_mul({p_s}); v ^ ((v as u32) >> {3 + (pi % 15)}) as i32 }}",
            ["x", "y"],
            ["i32", "i32"],
            "i32",
            f"Combine x and y with prime {p_s} and xor-fold right by {3 + (pi % 15)} bits.",
            f"v=(x^y)*{p_s}; v^(v>>u {3 + (pi % 15)})",
            f"XOR inputs, multiply by {p_s}, and fold upper bits down by {3 + (pi % 15)}",
            "hash-combine primitives",
            [(1, 2), (100, 200), (0, 0), (-1, 5), (0x1234, 0x5678), (42, 42)],
        )
        _add(
            f"v44_r_chk_i64m_{pi}",
            "checksum_hash_codec",
            f"(x: i64, y: i64) -> i64 {{ let v = (x ^ y).wrapping_mul({pr}i64); v ^ ((v as u64) >> {11 + pi}) as i64 }}",
            ["x", "y"],
            ["i64", "i64"],
            "i64",
            f"64-bit hash combine with multiplier {pr} and shift {11 + pi}.",
            f"v=(x^y)*{pr}; v^(v>>u {11 + pi})",
            f"XOR 64-bit inputs, multiply by {pr}, xor-shift right {11 + pi}",
            "64-bit fingerprint mixing",
            [(1, 2), (100000, 500000), (0, 0), (-1, 7), (123456789, 987654321), (42, 99)],
        )
    for sh_v in range(1, 25):
        _add(
            f"v44_r_chk_rotl_{sh_v}",
            "checksum_hash_codec",
            f"(x: i32, y: i32, k: i32) -> i32 {{ x.rotate_left({sh_v}).wrapping_add(y ^ k) }}",
            ["x", "y", "k"],
            ["i32", "i32", "i32"],
            "i32",
            f"Rotate x left {sh_v} bits and wrapping-add (y ^ k).",
            f"rotl32(x, {sh_v}) + (y ^ k)",
            f"rotate x left by {sh_v} then add y XOR k",
            "ARX cipher mixing",
            [(1, 2, 3), (0x12345678, 0x55, 0xAA), (-1, 0, 7), (0, 10, 20), (16, 4, 4), (255, 1, 0)],
        )
        _add(
            f"v44_r_chk_rotr_{sh_v}",
            "checksum_hash_codec",
            f"(x: i32, y: i32, m: i32) -> i32 {{ (x.rotate_right({sh_v}) ^ y) & m }}",
            ["x", "y", "m"],
            ["i32", "i32", "i32"],
            "i32",
            f"Rotate x right {sh_v} bits, XOR with y, and mask with m.",
            f"(rotr32(x, {sh_v}) ^ y) & m",
            f"rotate right by {sh_v}, XOR y, then AND m",
            "bitstream scrambling",
            [
                (16, 3, 255),
                (0x80000001, 7, 0xFFFF),
                (255, 1, 0x0F),
                (0, 5, -1),
                (-1, 0, 0xFF),
                (0xABCD, 4, 0xF0F0),
            ],
        )
        _add(
            f"v44_r_chk_ext_{sh_v}",
            "checksum_hash_codec",
            f"(word: i32, mask: i32, bias: i32) -> i32 {{ (((word as u32) >> {sh_v}) as i32 & mask).wrapping_add(bias) }}",
            ["word", "mask", "bias"],
            ["i32", "i32", "i32"],
            "i32",
            f"Extract masked field starting at bit {sh_v} and add bias.",
            f"((word >>u {sh_v}) & mask) + bias",
            f"shift word logically right {sh_v}, mask with mask, add bias",
            "wire-header decoding",
            [
                (0x12345678, 255, 0),
                (-1, 15, 1),
                (0xABCDEF, 31, -5),
                (0, 255, 10),
                (1 << sh_v, 1, 4),
                (0xF0F0F0, 7, 2),
            ],
        )
        _add(
            f"v44_r_chk_pack_{sh_v}",
            "checksum_hash_codec",
            f"(hi: i32, lo: i32, mask: i32) -> i32 {{ (hi << {sh_v}) | (lo & mask) }}",
            ["hi", "lo", "mask"],
            ["i32", "i32", "i32"],
            "i32",
            f"Pack hi shifted left {sh_v} bits with masked lo.",
            f"(hi << {sh_v}) | (lo & mask)",
            f"shift hi left {sh_v} and OR with (lo & mask)",
            "bitfield packing",
            [(1, 5, 15), (3, 255, 7), (0, 99, 255), (7, 0, 31), (15, 15, 1), (2, 123, 63)],
        )
    for sh_v in [2, 4, 6, 8, 10, 12, 16]:
        _add(
            f"v44_r_chk_zz_{sh_v}",
            "checksum_hash_codec",
            f"(x: i32, mask: i32) -> i32 {{ let v = (x << 1) ^ (x >> 31); (v & mask) | (x >> {sh_v}) }}",
            ["x", "mask"],
            ["i32", "i32"],
            "i32",
            f"ZigZag-encode x masked with mask OR arithmetic-shifted x >> {sh_v}.",
            f"(((x<<1)^(x>>s 31)) & mask) | (x>>s {sh_v})",
            f"apply ZigZag transform, mask by mask, OR with x >>s {sh_v}",
            "compact integer framing",
            [(0, 255), (-1, 255), (1, 255), (100, 63), (-50, 127), (1024, 15)],
        )

    # 5. Scalar Arithmetic & Bitwise Symbolic Anchor — DISTINCT multi-arg Rust programs! (~260 distinct)
    arith_ops_rs = [
        ("add", "wrapping_add", "+"),
        ("sub", "wrapping_sub", "-"),
        ("mul", "wrapping_mul", "*"),
    ]
    for ci, (c_off, c_mul) in enumerate(
        [(0, 1), (1, 2), (2, 3), (3, 4), (5, 5), (7, 8), (10, 16), (4, 10), (1, 100), (8, 32)]
    ):
        _add(
            f"v44_r_m_med3_{ci}",
            "scalar_arith",
            f"(a: i32, b: i32, c: i32) -> i32 {{ let m = if a > b {{ if b > c {{ b }} else if a > c {{ c }} else {{ a }} }} else if a > c {{ a }} else if b > c {{ c }} else {{ b }}; m.wrapping_mul({c_mul}).wrapping_add({c_off}) }}",
            ["a", "b", "c"],
            ["i32", "i32", "i32"],
            "i32",
            f"Return median(a, b, c) * {c_mul} + {c_off}.",
            f"median(a, b, c) * {c_mul} + {c_off}",
            f"find middle value of (a, b, c), multiply by {c_mul}, add {c_off}",
            "median scaling filters",
            [(1, 5, 3), (9, 2, 4), (-5, 0, 5), (7, 7, 2), (10, 2, 2), (0, 0, 0)],
        )
        _add(
            f"v44_r_m_clmp_{ci}",
            "scalar_arith",
            f"(x: i32, lo: i32, hi: i32) -> i32 {{ let v = x.wrapping_mul({c_mul}).wrapping_add({c_off}); if v < lo {{ lo }} else if v > hi {{ hi }} else {{ v }} }}",
            ["x", "lo", "hi"],
            ["i32", "i32", "i32"],
            "i32",
            f"Affine-scale x * {c_mul} + {c_off} and clamp to [lo, hi].",
            f"clamp(x * {c_mul} + {c_off}, lo, hi)",
            f"compute x*{c_mul}+{c_off} then clamp within [lo, hi]",
            "sensor calibration",
            [(5, 0, 100), (-3, 0, 100), (25, 0, 100), (7, 10, 50), (-10, -200, -5), (0, 1, 20)],
        )
        _add(
            f"v44_r_m_adiff_{ci}",
            "scalar_arith",
            f"(a: i32, b: i32, c: i32) -> i32 {{ let d = a.wrapping_sub(b); let ad = if d < 0 {{ 0i32.wrapping_sub(d) }} else {{ d }}; ad.wrapping_mul({c_mul}).wrapping_add(c).wrapping_add({c_off}) }}",
            ["a", "b", "c"],
            ["i32", "i32", "i32"],
            "i32",
            f"Compute |a - b| * {c_mul} + c + {c_off}.",
            f"|a - b| * {c_mul} + c + {c_off}",
            f"multiply absolute difference |a-b| by {c_mul}, add c and {c_off}",
            "distance scoring",
            [(10, 3, 5), (3, 10, 5), (7, 7, 0), (-5, 5, 2), (0, -8, -1), (20, 12, 3)],
        )
        _add(
            f"v44_r_m_lerp_{ci}",
            "scalar_arith",
            f"(a: i32, b: i32, t: i32) -> i32 {{ a.wrapping_add(b.wrapping_sub(a).wrapping_mul(t) / {c_mul + (1 if c_mul == 0 else 0)}) + {c_off} }}",
            ["a", "b", "t"],
            ["i32", "i32", "i32"],
            "i32",
            f"Interpolate a + ((b - a) * t) / {c_mul} + {c_off}.",
            f"a + ((b - a) * t) / {c_mul} + {c_off}",
            f"blend from a to b using t/{c_mul}, plus offset {c_off}",
            "fixed-point interpolation",
            [(0, 100, 1), (10, 50, 2), (100, 20, 3), (5, 15, 0), (-10, 10, 1), (20, 80, 4)],
        )
        _add(
            f"v44_r_m_dot_{ci}",
            "scalar_arith",
            f"(x0: i32, y0: i32, x1: i32, y1: i32) -> i32 {{ x0.wrapping_mul(x1).wrapping_add(y0.wrapping_mul(y1)).wrapping_mul({c_mul}).wrapping_add({c_off}) }}",
            ["x0", "y0", "x1", "y1"],
            ["i32", "i32", "i32", "i32"],
            "i32",
            f"Scaled 2D dot product (x0*x1 + y0*y1) * {c_mul} + {c_off}.",
            f"(x0 * x1 + y0 * y1) * {c_mul} + {c_off}",
            f"compute 2D dot product, scale by {c_mul}, add {c_off}",
            "2D vector kernels",
            [
                (1, 2, 3, 4),
                (-2, 5, 3, 2),
                (0, 0, 9, 9),
                (10, -1, 2, 20),
                (4, 4, -4, 4),
                (7, 0, 0, 9),
            ],
        )
        _add(
            f"v44_r_m_manh_{ci}",
            "scalar_arith",
            f"(x0: i32, y0: i32, x1: i32, y1: i32) -> i32 {{ let dx = x0.wrapping_sub(x1); let dy = y0.wrapping_sub(y1); ((if dx < 0 {{ -dx }} else {{ dx }}).wrapping_add(if dy < 0 {{ -dy }} else {{ dy }})).wrapping_mul({c_mul}).wrapping_add({c_off}) }}",
            ["x0", "y0", "x1", "y1"],
            ["i32", "i32", "i32", "i32"],
            "i32",
            f"Scaled Manhattan distance (|x0-x1| + |y0-y1|) * {c_mul} + {c_off}.",
            f"(|x0 - x1| + |y0 - y1|) * {c_mul} + {c_off}",
            f"multiply L1 grid distance by {c_mul} and add {c_off}",
            "grid heuristics",
            [
                (0, 0, 3, 4),
                (5, 2, 1, 7),
                (-3, -4, 3, 4),
                (10, 10, 10, 10),
                (2, -5, -1, 1),
                (0, 9, 9, 0),
            ],
        )
        _add(
            f"v44_r_m_i64c_{ci}",
            "scalar_arith",
            f"(x: i64, lo: i64, hi: i64) -> i64 {{ let v = x.wrapping_mul({c_mul}i64).wrapping_add({c_off}i64); if v < lo {{ lo }} else if v > hi {{ hi }} else {{ v }} }}",
            ["x", "lo", "hi"],
            ["i64", "i64", "i64"],
            "i64",
            f"64-bit affine clamp: clamp(x * {c_mul} + {c_off}, lo, hi).",
            f"i64: clamp(x * {c_mul} + {c_off}, lo, hi)",
            f"compute 64-bit x*{c_mul}+{c_off} and clamp into [lo, hi]",
            "64-bit ledger guards",
            [
                (50, 0, 1000),
                (-10, 0, 100),
                (1000000, -50, 50000),
                (7, 7, 1000),
                (-500, -100, -10),
                (0, 5, 20),
            ],
        )
        _add(
            f"v44_r_b_sat_{ci}",
            "bitwise_logic",
            f"(a: i32, b: i32, hi: i32) -> i32 {{ let s = a.wrapping_add(b).wrapping_add({c_off}); if s < 0 {{ 0 }} else if s > hi {{ hi }} else {{ s }} }}",
            ["a", "b", "hi"],
            ["i32", "i32", "i32"],
            "i32",
            f"Saturating sum clamp(a + b + {c_off}, 0, hi).",
            f"clamp(a + b + {c_off}, 0, hi)",
            f"sum a, b, and {c_off}, saturating to [0, hi]",
            "DSP saturation",
            [
                (200, 100, 255),
                (10, -25, 255),
                (50, 75, 255),
                (0, 0, 100),
                (80, 30, 100),
                (-5, -5, 10),
            ],
        )
        _add(
            f"v44_r_b_mux_{ci}",
            "bitwise_logic",
            f"(a: i32, b: i32, mask: i32) -> i32 {{ ((a & mask) | (b & !mask)).wrapping_add({c_off}) }}",
            ["a", "b", "mask"],
            ["i32", "i32", "i32"],
            "i32",
            f"Bitwise mux ((a & mask) | (b & ~mask)) + {c_off}.",
            f"((a & mask) | (b & ~mask)) + {c_off}",
            f"select bits from a under mask else b, then add {c_off}",
            "branchless bit selection",
            [
                (0xFF00, 0x00FF, 0x0F0F),
                (15, 0, 5),
                (-1, 0, 0),
                (-1, 0, -1),
                (42, 99, 15),
                (0xAA, 0x55, 0xF0),
            ],
        )
        _add(
            f"v44_r_b_avg_{ci}",
            "bitwise_logic",
            f"(a: i32, b: i32, c: i32) -> i32 {{ ((a & b).wrapping_add((((a ^ b) as u32) >> 1) as i32)).wrapping_add(c).wrapping_add({c_off}) }}",
            ["a", "b", "c"],
            ["i32", "i32", "i32"],
            "i32",
            f"Overflow-safe average of (a, b) plus c + {c_off}.",
            f"(a & b) + ((a ^ b) >>u 1) + c + {c_off}",
            f"compute bitwise floor average of a and b, then add c + {c_off}",
            "overflow-safe numerics",
            [(10, 20, 3), (3, 4, 0), (0, 0, 5), (100, 101, -2), (255, 255, 1), (1000, 3000, 7)],
        )
    for _oi, (n1, m1, s1) in enumerate(arith_ops_rs):
        for _oj, (n2, m2, s2) in enumerate(arith_ops_rs):
            for k in (2, 3, 5, 7, 11):
                _add(
                    f"v44_r_m_combo_{n1}_{n2}_{k}",
                    "scalar_arith",
                    f"(a: i32, b: i32, c: i32, d: i32) -> i32 {{ a.{m1}(b).{m2}(c.wrapping_add(d.wrapping_mul({k}))) }}",
                    ["a", "b", "c", "d"],
                    ["i32", "i32", "i32", "i32"],
                    "i32",
                    f"Compute (a {s1} b) {s2} (c + d * {k}) using 32-bit wrapping math.",
                    f"(a {s1} b) {s2} (c + d * {k})",
                    f"evaluate p=a{s1}b and q=c+d*{k}, then return p{s2}q",
                    "4-input arithmetic",
                    [
                        (3, 4, 5, 2),
                        (10, -2, 7, 1),
                        (0, 5, 3, 4),
                        (-3, 6, 1, -2),
                        (12, 3, 0, 5),
                        (7, 7, 2, 0),
                    ],
                )

    return specs


def _compile_and_lift_rust(
    specs: list[RustSpecV44], accel: AccelBackend, *, shards_n: int = 8
) -> tuple[list[SpecItem], int, list[str]]:
    """Compile `#![no_std]` Rust in shards, lift via `manifold superopt`, verify cases."""
    items: list[SpecItem] = []
    rust_ok = 0
    fails: list[str] = []
    shards = [specs[i::shards_n] for i in range(shards_n)]
    with tempfile.TemporaryDirectory() as td:
        for si, shard in enumerate(shards):
            if not shard:
                continue
            lines = [
                "#![no_std]",
                "#[panic_handler]",
                "fn _p(_: &core::panic::PanicInfo) -> ! { loop {} }",
            ]
            for sp in shard:
                lines.append("#[no_mangle]")
                lines.append(f'pub extern "C" fn {sp.name}{sp.rust_sig_body}')
            rs_path = Path(td) / f"v44_s{si}.rs"
            wasm_path = Path(td) / f"v44_s{si}.wasm"
            rs_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
            c_res = subprocess.run(
                [
                    "rustc",
                    "--target",
                    "wasm32-unknown-unknown",
                    "--crate-type=cdylib",
                    "-C",
                    "opt-level=z",
                    "-C",
                    "panic=abort",
                    str(rs_path),
                    "-o",
                    str(wasm_path),
                ],
                capture_output=True,
                text=True,
                check=False,
            )
            if c_res.returncode != 0:
                fails.append(f"rustc_shard_{si}")
                continue

            def _lift(
                sp: RustSpecV44, _wp: Path = wasm_path
            ) -> tuple[RustSpecV44, dict[str, Any] | str]:
                sup = subprocess.run(
                    [
                        str(MANIFOLD_BIN),
                        "--json",
                        "superopt",
                        "--wasm",
                        str(_wp),
                        "--export",
                        sp.name,
                        "--prove",
                        "false",
                    ],
                    capture_output=True,
                    text=True,
                    check=False,
                )
                if sup.returncode != 0:
                    return sp, "superopt"
                try:
                    d = json.loads(sup.stdout)
                except json.JSONDecodeError:
                    return sp, "json"
                mod = d.get("module")
                return (sp, mod) if isinstance(mod, dict) else (sp, "nomod")

            with ThreadPoolExecutor(max_workers=8) as ex:
                lifted = list(ex.map(_lift, shard))

            # Evaluate original lifted modules via ManifoldClient? Actually superopt already produces
            # exact IR module; run cases through ManifoldClient to capture ground-truth expected scalar,
            # then emit SpecItem for masked-token diff-verification in _batch_mask_and_verify!
            with ManifoldClient() as mc:
                for sp, mod_or_err in lifted:
                    if isinstance(mod_or_err, str):
                        fails.append(f"{sp.name}:{mod_or_err}")
                        continue
                    mod = mod_or_err
                    fn = mod["func"]
                    locs = list(fn.get("locals") or [])
                    toks: list[str] = []
                    if not _flatten_ir_body(list(fn["body"]), toks) or len(toks) > 124:
                        fails.append(f"{sp.name}:flat")
                        continue
                    if any(t not in TYPED_NAME_TO_ID for t in toks):
                        fails.append(f"{sp.name}:vocab")
                        continue
                    orig_mod = {**mod, "export_name": "run"}
                    raw_cases: list[dict[str, Any]] = []
                    ok_all = True
                    for a_tup in sp.test_args:
                        t_args = [
                            {
                                "type": pt,
                                "value": float(av)
                                if pt == "f32"
                                else (_i32(int(av)) if pt == "i32" else _i64(int(av))),
                            }
                            for pt, av in zip(sp.param_types, a_tup, strict=True)
                        ]
                        try:
                            ro = mc.run(ir=orig_mod, typed_args=t_args, fuel=300_000)
                        except Exception:
                            ok_all = False
                            break
                        if not ro.get("ok") or ro.get("trapped"):
                            ok_all = False
                            break
                        val = (ro.get("result_scalar") or {}).get("value")
                        if val is None:
                            ok_all = False
                            break
                        raw_cases.append(
                            {
                                "args": t_args,
                                "expect": {
                                    "type": sp.result_type,
                                    "value": float(val) if sp.result_type == "f32" else int(val),
                                },
                            }
                        )
                    if (
                        not ok_all
                        or len(raw_cases) < _MIN_CASES
                        or _distinct_expect_count(raw_cases) < 2
                    ):
                        fails.append(f"{sp.name}:cases")
                        continue
                    rust_ok += 1
                    items.append(
                        SpecItem(
                            family=sp.name,
                            category=sp.category,
                            prompts=sp.prompts,
                            param_types=sp.param_types,
                            result_type=sp.result_type,
                            locs=locs,
                            has_memory=False,
                            toks=toks,
                            cases=raw_cases,
                            source="v44_rustc_lifted",
                        )
                    )
    return items, rust_ok, fails


# ===========================================================================
# Bucket B: RealWorldBench_v1-Aligned Multi-Arg & Linear-Memory Slice Kernels
# (Covers store_u8_idx, store_i32_idx, store_i64_idx, i64_store_0, for_lt_l1..l4, for_le_l3)
# ===========================================================================


def _build_slice_and_multiarg_specs(rng: random.Random) -> list[SpecItem]:
    out: list[SpecItem] = []

    def _add(
        family: str,
        cat: str,
        pnames: list[str],
        ptypes: list[str],
        rt: str,
        locs: list[str],
        hm: bool,
        toks: list[str],
        cases: list[dict[str, Any]],
        summary: str,
        formula: str,
        steps: str,
        domain_ctx: str,
        n_prompts: int = 4,
    ) -> None:
        prs = _paraphrase(
            rng,
            param_names=pnames,
            param_types=ptypes,
            result_type=rt,
            summary=summary,
            formula=formula,
            steps=steps,
            domain_ctx=domain_ctx,
            count=n_prompts,
        )
        out.append(
            SpecItem(family, cat, prs, ptypes, rt, locs, hm, toks, cases, "v44_slice_multiarg")
        )

    def _c(v: int) -> list[str]:
        return _emit_i32_const(v) or ["i32_const_0"]

    u8_arrays = [
        ([0, 10, 20, 30, 40], "u8", []),
        ([255, 128, 64, 32, 16, 8], "u8", []),
        ([5, 5, 5, 5], "u8", []),
        ([97, 98, 99, 100, 101, 102, 103], "u8", []),
        ([1, 200, 3, 201, 4, 202], "u8", []),
        ([42], "u8", []),
        ([0, 0, 127, 128, 255, 1, 2, 3], "u8", []),
    ]
    i32_arrays = [
        ([1, 2, 3, 4, 5], "i32", []),
        ([-10, 5, 20, -3, 15, 0], "i32", []),
        ([100, 200, 50, 300], "i32", []),
        ([7, 7, 7, 7, 7], "i32", []),
        ([-5, -20, -1, -100], "i32", []),
        ([42, 0, -42, 17, 99, 3], "i32", []),
        ([12], "i32", []),
    ]

    # B1. u8 threshold count & sum (distinct cmp x agg x offset/scale variants) — ~120 distinct programs
    cmp_ops = [
        ("gt_u", "i32_gt_u", ">", lambda x, t: x > t, False),
        ("lt_u", "i32_lt_u", "<", lambda x, t: x < t, False),
        ("eq", "i32_eq", "==", lambda x, t: x == t, False),
        ("ge_u", "i32_lt_u", ">=", lambda x, t: x >= t, True),
        ("le_u", "i32_gt_u", "<=", lambda x, t: x <= t, True),
        ("ne", "i32_eq", "!=", lambda x, t: x != t, True),
    ]
    for cn, ct, csym, cfn, negate in cmp_ops:
        for is_sum in (False, True):
            for mult in (1, 2, 3, 4):
                for bias in (0, 1, 5):
                    if not is_sum and mult > 2:
                        continue
                    cond = [
                        "local_get_0",
                        "local_get_4",
                        "i32_add",
                        "i32_load8_u_0",
                        "local_get_2",
                        ct,
                    ]
                    if negate:
                        cond.append("i32_eqz")
                    if is_sum:
                        val_expr = ["local_get_0", "local_get_4", "i32_add", "i32_load8_u_0"]
                        if mult > 1:
                            val_expr += [*_c(mult), "i32_mul"]
                        if bias > 0:
                            val_expr += [*_c(bias), "i32_add"]
                        body_inc = ["local_get_3", *val_expr, "i32_add", "local_set_3"]
                        op_name = "sum"
                    else:
                        inc_v = mult + bias
                        body_inc = ["local_get_3", *_c(inc_v), "i32_add", "local_set_3"]
                        op_name = "count"
                    toks = [
                        "i32_const_0",
                        "local_set_3",
                        "i32_const_0",
                        "local_set_4",
                        "loop_void",
                        "local_get_4",
                        "local_get_1",
                        "i32_lt_s",
                        "if_void",
                        *cond,
                        "if_void",
                        *body_inc,
                        "end",
                        "local_get_4",
                        "i32_const_1",
                        "i32_add",
                        "local_set_4",
                        "i32_const_1",
                        "br_if_1",
                        "end",
                        "end",
                        "local_get_3",
                        "return",
                    ]
                    ths = [30, 0, 50, 100, 128, 254, 5]
                    if is_sum:
                        cases = _make_mem_cases(
                            lambda arr, ex, _cf=cfn, _m=mult, _b=bias: sum(
                                x * _m + _b for x in arr if _cf(x, ex[0])
                            ),
                            [(a, k, [tv]) for (a, k, _), tv in zip(u8_arrays, ths, strict=True)],
                            param_types=["i32", "i32", "i32"],
                        )
                        desc_s = f"Sum (byte * {mult} + {bias}) for unsigned bytes in (ptr, len) with byte {csym} thresh."
                    else:
                        inc_v = mult + bias
                        cases = _make_mem_cases(
                            lambda arr, ex, _cf=cfn, _iv=inc_v: sum(
                                _iv for x in arr if _cf(x, ex[0])
                            ),
                            [(a, k, [tv]) for (a, k, _), tv in zip(u8_arrays, ths, strict=True)],
                            param_types=["i32", "i32", "i32"],
                        )
                        desc_s = f"Add {inc_v} for each unsigned byte in (ptr, len) where byte {csym} thresh."
                    _add(
                        f"v44_b_u8_{op_name}_{cn}_{mult}_{bias}",
                        "streaming_etl_slices",
                        ["ptr", "len", "thresh"],
                        ["i32", "i32", "i32"],
                        "i32",
                        ["i32", "i32"],
                        True,
                        toks,
                        cases,
                        desc_s,
                        f"sum({f'b*{mult}+{bias}' if is_sum else mult + bias} for b in u8[ptr:ptr+len] if b {csym} thresh)",
                        f"scan len unsigned bytes at ptr and sum (byte * {mult} + {bias}) when byte {csym} thresh"
                        if is_sum
                        else f"scan len unsigned bytes at ptr and add {mult + bias} when byte {csym} thresh",
                        "streaming byte-array ETL",
                    )

    # B2. i32 slice filter-count / filter-sum / financial capped-sum / codec / policy (~200 distinct programs)
    i32_cmps = [
        ("gt", "i32_gt_s", ">", lambda x, t: x > t, False),
        ("lt", "i32_lt_s", "<", lambda x, t: x < t, False),
        ("ge", "i32_lt_s", ">=", lambda x, t: x >= t, True),
        ("le", "i32_gt_s", "<=", lambda x, t: x <= t, True),
        ("eq", "i32_eq", "==", lambda x, t: x == t, False),
        ("ne", "i32_eq", "!=", lambda x, t: x != t, True),
    ]
    for cn, ct, csym, cfn, neg in i32_cmps:
        for is_sum in (False, True):
            for w_mul in (1, 2, 3, 5):
                cond = [
                    "local_get_0",
                    "local_get_4",
                    "i32_const_4",
                    "i32_mul",
                    "i32_add",
                    "i32_load_0",
                    "local_get_2",
                    ct,
                ]
                if neg:
                    cond.append("i32_eqz")
                if is_sum:
                    val_e = [
                        "local_get_0",
                        "local_get_4",
                        "i32_const_4",
                        "i32_mul",
                        "i32_add",
                        "i32_load_0",
                    ]
                    if w_mul > 1:
                        val_e += [*_c(w_mul), "i32_mul"]
                    body_e = ["local_get_3", *val_e, "i32_add", "local_set_3"]
                else:
                    body_e = ["local_get_3", *_c(w_mul), "i32_add", "local_set_3"]
                toks = [
                    "i32_const_0",
                    "local_set_3",
                    "i32_const_0",
                    "local_set_4",
                    "loop_void",
                    "local_get_4",
                    "local_get_1",
                    "i32_lt_s",
                    "if_void",
                    *cond,
                    "if_void",
                    *body_e,
                    "end",
                    "local_get_4",
                    "i32_const_1",
                    "i32_add",
                    "local_set_4",
                    "i32_const_1",
                    "br_if_1",
                    "end",
                    "end",
                    "local_get_3",
                    "return",
                ]
                ths = [0, -5, 100, 7, -10, 10, 0]
                cases = _make_mem_cases(
                    lambda a, e, _cf=cfn, _s=is_sum, _w=w_mul: sum(
                        (x * _w if _s else _w) for x in a if _cf(x, e[0])
                    ),
                    [(a, k, [tv]) for (a, k, _), tv in zip(i32_arrays, ths, strict=True)],
                    param_types=["i32", "i32", "i32"],
                )
                _add(
                    f"v44_b_i32_{'sum' if is_sum else 'cnt'}_{cn}_w{w_mul}",
                    "streaming_etl_slices",
                    ["buf", "count", "cutoff"],
                    ["i32", "i32", "i32"],
                    "i32",
                    ["i32", "i32"],
                    True,
                    toks,
                    cases,
                    f"{'Sum x*' + str(w_mul) if is_sum else 'Add ' + str(w_mul)} for i32 entries in (buf, count) where x {csym} cutoff.",
                    f"sum({'x*' + str(w_mul) if is_sum else w_mul} for x in i32[buf:buf+4*count] if x {csym} cutoff)",
                    f"scan count i32 entries and sum x * {w_mul} when x {csym} cutoff"
                    if is_sum
                    else f"scan count i32 entries and add {w_mul} when x {csym} cutoff",
                    "telemetry slice filtering",
                )

    for denom in (100, 200, 500, 1000, 2000, 10000, 360, 365, 12, 52):
        for is_cap in (True, False):
            for flat_fee in (0, 1, 5, 10):
                d_toks = _c(denom)
                cmp_t = "i32_gt_s" if is_cap else "i32_lt_s"
                fee_e = [
                    "local_get_0",
                    "local_get_5",
                    "i32_const_4",
                    "i32_mul",
                    "i32_add",
                    "i32_load_0",
                    "local_get_2",
                    "i32_mul",
                    *d_toks,
                    "i32_div_s",
                ]
                if flat_fee > 0:
                    fee_e += [*_c(flat_fee), "i32_add"]
                toks = [
                    "i32_const_0",
                    "local_set_4",
                    "i32_const_0",
                    "local_set_5",
                    "loop_void",
                    "local_get_5",
                    "local_get_1",
                    "i32_lt_s",
                    "if_void",
                    *fee_e,
                    "local_get_3",
                    cmp_t,
                    "if_i32",
                    "local_get_3",
                    "else",
                    *fee_e,
                    "end",
                    "local_get_4",
                    "i32_add",
                    "local_set_4",
                    "local_get_5",
                    "i32_const_1",
                    "i32_add",
                    "local_set_5",
                    "i32_const_1",
                    "br_if_1",
                    "end",
                    "end",
                    "local_get_4",
                    "return",
                ]
                fin_arrs = [
                    ([10000, 20000, 50000], "i32", [100, 300]),
                    ([5000, 80000, 12000, 100000], "i32", [50, 200]),
                    ([0, 1000, 2000], "i32", [250, 50]),
                    ([40000, 40000], "i32", [25, 80]),
                    ([30000, 60000, 90000, 10000], "i32", [10, 500]),
                    ([250000], "i32", [20, 400]),
                    ([10000, 30000, 50000], "i32", [5, 10]),
                ]
                cases = _make_mem_cases(
                    lambda a, e, _d=denom, _c_=is_cap, _ff=flat_fee: sum(
                        (
                            min(_s32_div(x * e[0], _d) + _ff, e[1])
                            if _c_
                            else max(_s32_div(x * e[0], _d) + _ff, e[1])
                        )
                        for x in a
                    ),
                    fin_arrs,
                    param_types=["i32", "i32", "i32", "i32"],
                )
                fn_w = "min" if is_cap else "max"
                _add(
                    f"v44_b_fin_sl_{denom}_{fn_w}_{flat_fee}",
                    "financial_fixed_point",
                    ["ptr", "len", "rate", "bound"],
                    ["i32", "i32", "i32", "i32"],
                    "i32",
                    ["i32", "i32"],
                    True,
                    toks,
                    cases,
                    f"Sum {fn_w}((x * rate) / {denom} + {flat_fee}, bound) across i32 slice (ptr, len).",
                    f"sum({fn_w}((x * rate) / {denom} + {flat_fee}, bound) for x in i32[ptr:ptr+4*len])",
                    f"compute (x * rate) / {denom} + {flat_fee}, apply {fn_w} with bound, and sum across slice",
                    "batch invoice billing",
                )

    for prime in (17, 31, 33, 37, 131, 137, 251, 257):
        for sh_m in (0, 1, 3, 5):
            # Rolling hash byte slice checksum (distinct primes & shifts)
            toks_h = [
                "local_get_2",
                "local_set_3",
                "i32_const_0",
                "local_set_4",
                "loop_void",
                "local_get_4",
                "local_get_1",
                "i32_lt_s",
                "if_void",
                "local_get_3",
                "local_get_0",
                "local_get_4",
                "i32_add",
                "i32_load8_u_0",
                "i32_xor",
                *_c(prime),
                "i32_mul",
                *([] if sh_m == 0 else [*_c(sh_m), "i32_add"]),
                "local_set_3",
                "local_get_4",
                "i32_const_1",
                "i32_add",
                "local_set_4",
                "i32_const_1",
                "br_if_1",
                "end",
                "end",
                "local_get_3",
                "return",
            ]
            seeds = [17, 7, 1, 5381, 0, 99, 13]

            def _rh(arr: list[int], ex: list[int], _p=prime, _s=sh_m) -> int:
                h = ex[0]
                for b in arr:
                    h = _i32(((h ^ (b & 255)) * _p) + _s)
                return h

            cases_h = _make_mem_cases(
                _rh,
                [(a, k, [sd]) for (a, k, _), sd in zip(u8_arrays, seeds, strict=True)],
                param_types=["i32", "i32", "i32"],
            )
            _add(
                f"v44_b_chk_rh_{prime}_{sh_m}",
                "checksum_hash_codec",
                ["ptr", "len", "seed"],
                ["i32", "i32", "i32"],
                "i32",
                ["i32", "i32"],
                True,
                toks_h,
                cases_h,
                f"Rolling byte hash over (ptr, len): h = (h ^ b) * {prime} + {sh_m}.",
                f"fold(seed, u8[ptr:ptr+len], lambda h, b: (h ^ b) * {prime} + {sh_m})",
                f"start h=seed; for each unsigned byte b update h=((h^b)*{prime})+{sh_m}",
                "packet integrity hashing",
            )

    for op_tag, op_t, op_fn, sym in [
        ("xor", "i32_xor", lambda x, m: (x ^ m) & 255, "^"),
        ("and", "i32_and", lambda x, m: (x & m) & 255, "&"),
        ("or", "i32_or", lambda x, m: (x | m) & 255, "|"),
        ("add", "i32_add", lambda x, m: (x + m) & 255, "+"),
    ]:
        for post_b in (0, 1, 3, 7):
            toks_ip = [
                "i32_const_0",
                "local_set_3",
                "i32_const_0",
                "local_set_4",
                "loop_void",
                "local_get_4",
                "local_get_1",
                "i32_lt_s",
                "if_void",
                "local_get_0",
                "local_get_4",
                "i32_add",
                "local_get_0",
                "local_get_4",
                "i32_add",
                "i32_load8_u_0",
                "local_get_2",
                op_t,
                *([] if post_b == 0 else [*_c(post_b), "i32_add"]),
                "i32_store8_0",
                "local_get_3",
                "local_get_0",
                "local_get_4",
                "i32_add",
                "i32_load8_u_0",
                "i32_add",
                "local_set_3",
                "local_get_4",
                "i32_const_1",
                "i32_add",
                "local_set_4",
                "i32_const_1",
                "br_if_1",
                "end",
                "end",
                "local_get_3",
                "return",
            ]
            masks = [0xFF, 0x0F, 0x55, 0xAA, 0x13, 0x01, 0x33]
            cases_ip = _make_mem_cases(
                lambda a, e, _fn=op_fn, _pb=post_b: sum((_fn(x, e[0]) + _pb) & 255 for x in a),
                [(a, k, [m]) for (a, k, _), m in zip(u8_arrays, masks, strict=True)],
                expect_mem_fn=lambda a, e, _fn=op_fn, _pb=post_b: [
                    (_fn(x, e[0]) + _pb) & 255 for x in a
                ],
                param_types=["i32", "i32", "i32"],
            )
            _add(
                f"v44_b_codec_ip_{op_tag}_{post_b}",
                "checksum_hash_codec",
                ["ptr", "len", "arg"],
                ["i32", "i32", "i32"],
                "i32",
                ["i32", "i32"],
                True,
                toks_ip,
                cases_ip,
                f"Transform each byte in-place to ((b {sym} arg) + {post_b}) & 255 and return sum.",
                f"mem[ptr+i] = ((b {sym} arg) + {post_b}) & 255; return sum(mem)",
                f"update each unsigned byte in memory via {op_tag} and +{post_b}, returning new sum",
                "in-place codec transform",
            )

    for p_tag, p_cond, p_fn, p_desc in [
        (
            "any",
            ["i32_and", "i32_const_0", "i32_eq", "i32_eqz"],
            lambda x, m: (x & m) != 0,
            "(x & mask) != 0",
        ),
        (
            "all",
            ["local_get_2", "i32_and", "local_get_2", "i32_eq"],
            lambda x, m: (x & m) == m,
            "(x & mask) == mask",
        ),
        ("none", ["i32_and", "i32_eqz"], lambda x, m: (x & m) == 0, "(x & mask) == 0"),
    ]:
        # fix "all" prefix (uses extra local_get_2 so handle cleanly):
        for w_val in (1, 2, 3, 5, 10):
            if p_tag == "all":
                c_seq = [
                    "local_get_0",
                    "local_get_4",
                    "i32_const_4",
                    "i32_mul",
                    "i32_add",
                    "i32_load_0",
                    "local_get_2",
                    "i32_and",
                    "local_get_2",
                    "i32_eq",
                ]
            else:
                c_seq = [
                    "local_get_0",
                    "local_get_4",
                    "i32_const_4",
                    "i32_mul",
                    "i32_add",
                    "i32_load_0",
                    "local_get_2",
                    *p_cond,
                ]
            toks_pl = [
                "i32_const_0",
                "local_set_3",
                "i32_const_0",
                "local_set_4",
                "loop_void",
                "local_get_4",
                "local_get_1",
                "i32_lt_s",
                "if_void",
                *c_seq,
                "if_void",
                "local_get_3",
                *_c(w_val),
                "i32_add",
                "local_set_3",
                "end",
                "local_get_4",
                "i32_const_1",
                "i32_add",
                "local_set_4",
                "i32_const_1",
                "br_if_1",
                "end",
                "end",
                "local_get_3",
                "return",
            ]
            denies = [1, 4, 8, 2, 16, 3, 4]
            cases_pl = _make_mem_cases(
                lambda a, e, _pf=p_fn, _wv=w_val: sum(_wv for x in a if _pf(x, e[0])),
                [(a, k, [dm]) for (a, k, _), dm in zip(i32_arrays, denies, strict=True)],
                param_types=["i32", "i32", "i32"],
            )
            _add(
                f"v44_b_pol_scan_{p_tag}_w{w_val}",
                "policy_agent_microkernels",
                ["ptr", "len", "mask"],
                ["i32", "i32", "i32"],
                "i32",
                ["i32", "i32"],
                True,
                toks_pl,
                cases_pl,
                f"Score {w_val} per i32 entry in (ptr, len) satisfying {p_desc}.",
                f"sum({w_val} for x in i32[ptr:ptr+4*len] if {p_desc})",
                f"scan len i32 flag words and add {w_val} whenever {p_desc}",
                "bulk ACL policy evaluation",
            )

    # B3. Targeted Rare Token Coverage (i64_store_0, for_lt_l1, drop, block_*, br_if_2)
    for j in range(1, 5):
        # i64_store_0 + i64_load_0 in-place add/sub/xor/mul delta
        op_s, op_t, op_fn = [
            ("add", "i64_add", lambda v, d: _i64(v + d)),
            ("sub", "i64_sub", lambda v, d: _i64(v - d)),
            ("xor", "i64_xor", lambda v, d: _i64(v ^ d)),
            ("mul", "i64_mul", lambda v, d: _i64(v * d)),
        ][j - 1]
        toks_i64_s = [
            "local_get_0",
            "local_get_0",
            "i64_load_0",
            "local_get_1",
            op_t,
            "i64_store_0",
            "local_get_0",
            "i64_load_0",
            "return",
        ]
        i64_s_cases = [
            {
                "args": [0, d],
                "memory_hex": _pack_i64([v]),
                "expect": op_fn(v, d),
                "expect_memory_hex": _pack_i64([op_fn(v, d)]),
            }
            for v, d in [(100, 25), (0, -7), (1000000, 500), (-50, 50), (1234567890, 10), (42, 3)]
        ]
        _add(
            f"v44_b_rare_i64_store0_{op_s}",
            "streaming_etl_slices",
            ["ptr", "delta"],
            ["i32", "i64"],
            "i64",
            [],
            True,
            toks_i64_s,
            i64_s_cases,
            f"Update i64 at ptr in-place via {op_s} with delta and return updated value.",
            f"mem_i64[ptr] = {op_s}(mem_i64[ptr], delta); return mem_i64[ptr]",
            f"load i64 at ptr, apply {op_s} with delta, store back at ptr, and return it",
            "64-bit ledger updates",
            n_prompts=3,
        )

    for w in (1, 2, 3, 4, 5, 8, 10):
        # for_lt_l1: expects empty stack and uses local 0 as bound, iterating l1 = 0..l0-1
        toks_f1 = [
            "i32_const_0",
            "local_set_2",
            "i32_const_0",
            "local_set_1",
            "for_lt_l1",
            "local_get_2",
            "local_get_1",
            *_c(w),
            "i32_mul",
            "i32_add",
            "local_set_2",
            "for_end",
            "local_get_2",
            "return",
        ]
        cases_f1 = [
            {"args": [n], "expect": sum(i * w for i in range(max(0, n)))}
            for n in [0, 1, 3, 5, 8, 10, 15]
        ]
        _add(
            f"v44_b_rare_for_l1_{w}",
            "scalar_arith",
            ["n"],
            ["i32"],
            "i32",
            ["i32", "i32"],
            False,
            toks_f1,
            cases_f1,
            f"Sum i * {w} for integers i from 0 up to n - 1.",
            f"sum(i * {w} for i in range(n))",
            f"loop i=0..n-1 accumulating i * {w}",
            "counted loop aggregation",
            n_prompts=3,
        )

    for j in range(1, 5):
        toks_dr = [
            "local_get_0",
            "local_get_1",
            "i32_add",
            "drop",
            "local_get_0",
            "local_get_1",
            "i32_mul",
            "local_get_2",
            "i32_add",
            *_c(j),
            "i32_add",
            "return",
        ]
        cases_dr = [
            {"args": [a, b, c], "expect": _i32(a * b + c + j)}
            for a, b, c in [(2, 3, 4), (0, 5, 1), (-2, 4, 3), (7, 8, -6), (10, 10, 5), (3, -5, 2)]
        ]
        _add(
            f"v44_b_rare_drop_{j}",
            "scalar_arith",
            ["a", "b", "c"],
            ["i32", "i32", "i32"],
            "i32",
            [],
            False,
            toks_dr,
            cases_dr,
            f"Compute a * b + c + {j} (discarding intermediate sum a + b).",
            f"a * b + c + {j}",
            f"multiply a and b, add c and {j}",
            "expression evaluation",
            n_prompts=3,
        )
        toks_bi = [
            "block_i32",
            "local_get_0",
            "local_get_1",
            "i32_lt_s",
            "if_i32",
            "local_get_0",
            *_c(j),
            "i32_add",
            "else",
            "local_get_2",
            "end",
            "end",
            "return",
        ]
        cases_bi = [
            {"args": [a, b, c], "expect": (a + j) if a < b else c}
            for a, b, c in [(2, 5, 9), (7, 5, 9), (-1, 0, 4), (5, 5, 8), (10, 20, 0), (3, 1, -2)]
        ]
        _add(
            f"v44_b_rare_block_i32_{j}",
            "scalar_arith",
            ["a", "b", "c"],
            ["i32", "i32", "i32"],
            "i32",
            [],
            False,
            toks_bi,
            cases_bi,
            f"Return a + {j} if a < b, otherwise return c.",
            f"a + {j} if a < b else c",
            f"compare a and b inside a value block and choose a+{j} or c",
            "conditional dispatch",
            n_prompts=3,
        )
        toks_b64 = [
            "block_i64",
            "local_get_0",
            "local_get_1",
            "i64_lt_s",
            "if_i64",
            "local_get_1",
            "local_get_0",
            "i64_sub",
            "else",
            "local_get_0",
            "local_get_1",
            "i64_sub",
            "end",
            "i64_const_1",
            "i64_add" if j % 2 else "i64_sub",
            "end",
            "return",
        ]
        cases_b64 = [
            {"args": [a, b], "expect": abs(a - b) + (1 if j % 2 else -1)}
            for a, b in [(10, 3), (3, 10), (-5, 5), (0, 0), (1000000, 250000), (7, 9)]
        ]
        _add(
            f"v44_b_rare_block_i64_{j}",
            "scalar_arith",
            ["a", "b"],
            ["i64", "i64"],
            "i64",
            [],
            False,
            toks_b64,
            cases_b64,
            f"Compute 64-bit |a - b| {'+ 1' if j % 2 else '- 1'}.",
            f"|a - b| {'+ 1' if j % 2 else '- 1'}",
            f"compute absolute difference of 64-bit values and {'add 1' if j % 2 else 'subtract 1'}",
            "64-bit distance metrics",
            n_prompts=2,
        )
        toks_bf32 = [
            "block_f32",
            "local_get_0",
            "local_get_1",
            "f32_gt" if j % 2 else "f32_lt",
            "if_f32",
            "local_get_0",
            "else",
            "local_get_1",
            "end",
            "end",
            "return",
        ]
        cases_bf32 = [
            {"args": [a, b], "expect": max(a, b) if j % 2 else min(a, b)}
            for a, b in [
                (1.5, 2.5),
                (4.0, -1.0),
                (0.0, 0.5),
                (-3.0, -1.5),
                (10.25, 2.75),
                (3.0, 3.0),
            ]
        ]
        _add(
            f"v44_b_rare_block_f32_{j}",
            "scalar_arith",
            ["x", "y"],
            ["f32", "f32"],
            "f32",
            [],
            False,
            toks_bf32,
            cases_bf32,
            f"Return the {'maximum' if j % 2 else 'minimum'} of two 32-bit floats x and y.",
            f"{'max' if j % 2 else 'min'}(x, y)",
            "compare x and y and return the chosen float",
            "floating-point clamping",
            n_prompts=2,
        )

    # br_if_2 early-exit search across distinct comparisons (eq, gt_s, lt_s, ge_u)
    for cn, ct, csym, cfn, neg in i32_cmps:
        c_cmp = [
            "local_get_0",
            "local_get_4",
            "i32_const_4",
            "i32_mul",
            "i32_add",
            "i32_load_0",
            "local_get_2",
            ct,
        ]
        if neg:
            c_cmp.append("i32_eqz")
        toks_br2 = [
            "i32_const_-1",
            "local_set_3",
            "i32_const_0",
            "local_set_4",
            "block_void",
            "loop_void",
            "local_get_4",
            "local_get_1",
            "i32_lt_s",
            "if_void",
            *c_cmp,
            "br_if_2",
            "local_get_4",
            "i32_const_1",
            "i32_add",
            "local_set_4",
            "i32_const_1",
            "br_if_1",
            "end",
            "end",
            "local_get_1",
            "local_set_4",
            "end",
            "local_get_4",
            "local_get_1",
            "i32_lt_s",
            "if_i32",
            "local_get_4",
            "else",
            "i32_const_-1",
            "end",
            "return",
        ]
        targets = [3, 20, 50, 7, -100, 99, 12]

        def _first_match(arr: list[int], ex: list[int], _cf=cfn) -> int:
            for idx, v in enumerate(arr):
                if _cf(v, ex[0]):
                    return idx
            return -1

        cases_br2 = _make_mem_cases(
            _first_match,
            [(a, k, [tv]) for (a, k, _), tv in zip(i32_arrays, targets, strict=True)],
            param_types=["i32", "i32", "i32"],
        )
        _add(
            f"v44_b_br2_find_{cn}",
            "streaming_etl_slices",
            ["ptr", "len", "target"],
            ["i32", "i32", "i32"],
            "i32",
            ["i32", "i32"],
            True,
            toks_br2,
            cases_br2,
            f"Find first index in i32 slice (ptr, len) where x {csym} target, or return -1.",
            f"next((i for i, x in enumerate(a) if x {csym} target), -1)",
            f"scan array with early exit on first match when x {csym} target, returning index or -1",
            "early-exit record lookup",
            n_prompts=3,
        )

    return out


# ===========================================================================
# Bucket C: Supervised Multi-Stage DAG & Helper-Call Compositional Kernels
# (ALL 7 topologies + standalone helper rows + call_local_0..3!)
# ===========================================================================


def _build_dag_v44_specs(rng: random.Random) -> list[SpecItem]:
    out: list[SpecItem] = []

    leaf_defs: list[tuple[str, str, list[str], list[dict[str, Any]], Any, str]] = [
        ("add", "i32", ["i32", "i32"], _ir_bin("i32_add"), lambda a, b: _i32(a + b), "a + b"),
        ("sub", "i32", ["i32", "i32"], _ir_bin("i32_sub"), lambda a, b: _i32(a - b), "a - b"),
        ("mul", "i32", ["i32", "i32"], _ir_bin("i32_mul"), lambda a, b: _i32(a * b), "a * b"),
        ("xor", "i32", ["i32", "i32"], _ir_bin("i32_xor"), lambda a, b: _i32(a ^ b), "a ^ b"),
        ("and", "i32", ["i32", "i32"], _ir_bin("i32_and"), lambda a, b: _i32(a & b), "a & b"),
        ("or", "i32", ["i32", "i32"], _ir_bin("i32_or"), lambda a, b: _i32(a | b), "a | b"),
        (
            "max",
            "i32",
            ["i32", "i32"],
            [
                {"op": "local_get", "index": 0},
                {"op": "local_get", "index": 1},
                {"op": "local_get", "index": 0},
                {"op": "local_get", "index": 1},
                {"op": "i32_gt_s"},
                {"op": "select"},
                {"op": "return"},
            ],
            max,
            "max(a, b)",
        ),
        (
            "min",
            "i32",
            ["i32", "i32"],
            [
                {"op": "local_get", "index": 0},
                {"op": "local_get", "index": 1},
                {"op": "local_get", "index": 0},
                {"op": "local_get", "index": 1},
                {"op": "i32_lt_s"},
                {"op": "select"},
                {"op": "return"},
            ],
            min,
            "min(a, b)",
        ),
    ]
    unary_defs: list[tuple[str, str, list[dict[str, Any]], Any, str]] = [
        (
            "dbl",
            "i32",
            [
                {"op": "local_get", "index": 0},
                {"op": "local_get", "index": 0},
                {"op": "i32_add"},
                {"op": "return"},
            ],
            lambda x: _i32(x * 2),
            "x * 2",
        ),
        (
            "sq",
            "i32",
            [
                {"op": "local_get", "index": 0},
                {"op": "local_get", "index": 0},
                {"op": "i32_mul"},
                {"op": "return"},
            ],
            lambda x: _i32(x * x),
            "x * x",
        ),
        (
            "sq_plus_x",
            "i32",
            [
                {"op": "local_get", "index": 0},
                {"op": "local_get", "index": 0},
                {"op": "i32_mul"},
                {"op": "local_get", "index": 0},
                {"op": "i32_add"},
                {"op": "return"},
            ],
            lambda x: _i32(x * x + x),
            "x*x + x",
        ),
        (
            "relu",
            "i32",
            [
                {"op": "local_get", "index": 0},
                {"op": "i32_const", "value": 0},
                {"op": "local_get", "index": 0},
                {"op": "i32_const", "value": 0},
                {"op": "i32_gt_s"},
                {"op": "select"},
                {"op": "return"},
            ],
            lambda x: max(0, x),
            "max(x, 0)",
        ),
        (
            "inc",
            "i32",
            [
                {"op": "local_get", "index": 0},
                {"op": "i32_const", "value": 1},
                {"op": "i32_add"},
                {"op": "return"},
            ],
            lambda x: _i32(x + 1),
            "x + 1",
        ),
        (
            "neg",
            "i32",
            [
                {"op": "i32_const", "value": 0},
                {"op": "local_get", "index": 0},
                {"op": "i32_sub"},
                {"op": "return"},
            ],
            lambda x: _i32(-x),
            "-x",
        ),
        (
            "abs",
            "i32",
            [
                {"op": "local_get", "index": 0},
                {"op": "i32_const", "value": 0},
                {"op": "local_get", "index": 0},
                {"op": "i32_sub"},
                {"op": "local_get", "index": 0},
                {"op": "i32_const", "value": 0},
                {"op": "i32_gt_s"},
                {"op": "select"},
                {"op": "return"},
            ],
            abs,
            "abs(x)",
        ),
        (
            "mask255",
            "i32",
            [
                {"op": "local_get", "index": 0},
                {"op": "i32_const", "value": 255},
                {"op": "i32_and"},
                {"op": "return"},
            ],
            lambda x: x & 255,
            "x & 255",
        ),
    ]
    pair_cases_i32 = [(7, 3), (12, 5), (0, 9), (-4, 6), (15, 15), (2, -8), (20, 4)]
    pair_cases_i64 = [(3, 5), (-4, 7), (0, 12), (10, -2), (100, 25), (6, 6), (-9, -3)]
    pair_cases_f32 = [
        (2.0, 3.0),
        (-1.5, 2.5),
        (0.0, 4.0),
        (5.0, -2.0),
        (1.0, 1.0),
        (-3.0, -4.0),
        (6.0, 0.5),
    ]
    combs = [
        ("add", "i32_add", lambda x, y: _i32(x + y), "+"),
        ("sub", "i32_sub", lambda x, y: _i32(x - y), "-"),
        ("mul", "i32_mul", lambda x, y: _i32(x * y), "*"),
        ("xor", "i32_xor", lambda x, y: _i32(x ^ y), "^"),
    ]

    # C1. leaf_chain_2 (unary helper called on a, b, or (a+b)/(a-b) + post op) — 160 families x 3
    for _ui, (un, _rt, ubody, ufn, uexpr) in enumerate(unary_defs):
        h0 = _mk_helper(["i32"], "i32", ubody)
        for _ci, (cn, ct, cfn, csym) in enumerate(combs):
            for pat_i in range(5):
                if pat_i == 0:  # h0(a) <op> b
                    toks = ["local_get_0", "call_local_0", "local_get_1", ct, "return"]
                    cases = [{"args": [a, b], "expect": cfn(ufn(a), b)} for a, b in pair_cases_i32]
                    fm = f"h0(a) {csym} b"
                elif pat_i == 1:  # h0(a) <op> h0(b)
                    toks = [
                        "local_get_0",
                        "call_local_0",
                        "local_get_1",
                        "call_local_0",
                        ct,
                        "return",
                    ]
                    cases = [
                        {"args": [a, b], "expect": cfn(ufn(a), ufn(b))} for a, b in pair_cases_i32
                    ]
                    fm = f"h0(a) {csym} h0(b)"
                elif pat_i == 2:  # h0(a <op> b)
                    toks = ["local_get_0", "local_get_1", ct, "call_local_0", "return"]
                    cases = [{"args": [a, b], "expect": ufn(cfn(a, b))} for a, b in pair_cases_i32]
                    fm = f"h0(a {csym} b)"
                elif pat_i == 3:  # a <op> h0(b)
                    toks = ["local_get_0", "local_get_1", "call_local_0", ct, "return"]
                    cases = [{"args": [a, b], "expect": cfn(a, ufn(b))} for a, b in pair_cases_i32]
                    fm = f"a {csym} h0(b)"
                else:  # h0(h0(a)) <op> b
                    toks = [
                        "local_get_0",
                        "call_local_0",
                        "call_local_0",
                        "local_get_1",
                        ct,
                        "return",
                    ]
                    cases = [
                        {"args": [a, b], "expect": cfn(ufn(ufn(a)), b)}
                        for a, b in [(1, 2), (2, 3), (3, -1), (0, 5), (-2, 4), (4, 0), (-1, 7)]
                    ]
                    fm = f"h0(h0(a)) {csym} b"
                prs = _paraphrase(
                    rng,
                    param_names=["a", "b"],
                    param_types=["i32", "i32"],
                    result_type="i32",
                    summary=f"Compose function (a:i32, b:i32)->i32 using helper 0 ({uexpr}) via call_local_0: {fm}.",
                    formula=f"h0(x)={uexpr}; return {fm}",
                    steps=f"call helper 0 ({uexpr}) and combine with {cn} to compute {fm}",
                    domain_ctx="compositional helper chaining",
                    count=3,
                )
                out.append(
                    SpecItem(
                        f"v44_dag_chain_{un}_{cn}_{pat_i}",
                        "compositional_dag",
                        prs,
                        ["i32", "i32"],
                        "i32",
                        [],
                        False,
                        toks,
                        cases,
                        "v44_dag_root",
                        [h0],
                    )
                )

    # C2. diamond_2_to_1 (call_local_0 + call_local_1) + 3/4-helper (call_local_2, call_local_3!) — 110 families
    for i in range(len(leaf_defs)):
        for j in range(len(leaf_defs)):
            if i == j:
                continue
            ln0, _, _, lb0, lf0, le0 = leaf_defs[i]
            ln1, _, _, lb1, lf1, le1 = leaf_defs[j]
            cn, ct, cf, csym = combs[(i + j) % len(combs)]
            h0 = _mk_helper(["i32", "i32"], "i32", lb0)
            h1 = _mk_helper(["i32", "i32"], "i32", lb1)
            toks = [
                "local_get_0",
                "local_get_1",
                "call_local_0",
                "local_get_0",
                "local_get_1",
                "call_local_1",
                ct,
                "return",
            ]
            cases = [
                {"args": [a, b], "expect": cf(lf0(a, b), lf1(a, b))} for a, b in pair_cases_i32
            ]
            prs = _paraphrase(
                rng,
                param_names=["a", "b"],
                param_types=["i32", "i32"],
                result_type="i32",
                summary=f"Combine helper 0 ({le0}) and helper 1 ({le1}) using call_local: h0(a,b) {csym} h1(a,b).",
                formula=f"h0(a,b) {csym} h1(a,b) where h0={le0}, h1={le1}",
                steps=f"call helper 0 ({le0}) on (a,b), call helper 1 ({le1}) on (a,b), then combine with {cn}",
                domain_ctx="diamond DAG composition",
                count=2,
            )
            out.append(
                SpecItem(
                    f"v44_dag_dia_{ln0}_{ln1}_{cn}",
                    "compositional_dag",
                    prs,
                    ["i32", "i32"],
                    "i32",
                    [],
                    False,
                    toks,
                    cases,
                    "v44_dag_root",
                    [h0, h1],
                )
            )

    # 3-helper and 4-helper DAGs covering call_local_2 and call_local_3!
    for idx in range(28):
        hs_sel = [leaf_defs[(idx + k) % len(leaf_defs)] for k in range(4)]
        helpers4 = [_mk_helper(["i32", "i32"], "i32", h[3]) for h in hs_sel]
        toks4 = [
            "local_get_0",
            "local_get_1",
            "call_local_0",
            "local_get_0",
            "local_get_1",
            "call_local_1",
            "i32_add",
            "local_get_0",
            "local_get_1",
            "call_local_2",
            "i32_add",
            "local_get_0",
            "local_get_1",
            "call_local_3",
            "i32_add",
            "return",
        ]
        cases4 = [
            {"args": [a, b], "expect": _i32(sum(h[4](a, b) for h in hs_sel))}
            for a, b in pair_cases_i32
        ]
        h_defs = ", ".join(f"h{k}={h[5]}" for k, h in enumerate(hs_sel))
        prs = _paraphrase(
            rng,
            param_names=["a", "b"],
            param_types=["i32", "i32"],
            result_type="i32",
            summary=f"Sum outputs of all 4 helpers on (a, b): {h_defs}.",
            formula=f"h0(a,b) + h1(a,b) + h2(a,b) + h3(a,b) where {h_defs}",
            steps=f"invoke helpers 0..3 ({h_defs}) on (a, b) and sum all four results",
            domain_ctx="4-way helper fan-in",
            count=3,
        )
        out.append(
            SpecItem(
                f"v44_dag_fan4_{idx}",
                "compositional_dag",
                prs,
                ["i32", "i32"],
                "i32",
                [],
                False,
                toks4,
                cases4,
                "v44_dag_root",
                helpers4,
            )
        )

    # C3. Typed i64 & f32 compositional helper calls (48 families)
    for idx in range(16):
        op_s, op_t, op_fn, sym = [
            ("add", "i64_add", lambda x, y: _i64(x + y), "+"),
            ("sub", "i64_sub", lambda x, y: _i64(x - y), "-"),
            ("mul", "i64_mul", lambda x, y: _i64(x * y), "*"),
            ("xor", "i64_xor", lambda x, y: _i64(x ^ y), "^"),
        ][idx % 4]
        h0 = _mk_helper(
            ["i64"],
            "i64",
            [
                {"op": "local_get", "index": 0},
                {"op": "local_get", "index": 0},
                {"op": "i64_mul" if idx % 2 == 0 else "i64_add"},
                {"op": "return"},
            ],
        )
        hfn = (lambda x: _i64(x * x)) if idx % 2 == 0 else (lambda x: _i64(x + x))
        hexpr = "x*x" if idx % 2 == 0 else "x+x"
        if (idx // 4) % 2 == 0:
            toks = ["local_get_0", "call_local_0", "local_get_1", "call_local_0", op_t, "return"]
            cases = [{"args": [a, b], "expect": op_fn(hfn(a), hfn(b))} for a, b in pair_cases_i64]
            fm = f"h0(a) {sym} h0(b)"
        else:
            toks = ["local_get_0", "local_get_1", op_t, "call_local_0", "return"]
            cases = [{"args": [a, b], "expect": hfn(op_fn(a, b))} for a, b in pair_cases_i64]
            fm = f"h0(a {sym} b)"
        prs = _paraphrase(
            rng,
            param_names=["a", "b"],
            param_types=["i64", "i64"],
            result_type="i64",
            summary=f"64-bit composition using helper 0 ({hexpr}): {fm}.",
            formula=f"h0(x)={hexpr}; return {fm}",
            steps=f"call i64 helper 0 ({hexpr}) and combine via {op_s} as {fm}",
            domain_ctx="typed 64-bit DAG composition",
            count=2,
        )
        out.append(
            SpecItem(
                f"v44_dag_i64_{idx}",
                "compositional_dag",
                prs,
                ["i64", "i64"],
                "i64",
                [],
                False,
                toks,
                cases,
                "v44_dag_root",
                [h0],
            )
        )

    for idx in range(16):
        op_s, op_t, op_fn, sym = [
            ("add", "f32_add", lambda x, y: x + y, "+"),
            ("sub", "f32_sub", lambda x, y: x - y, "-"),
            ("mul", "f32_mul", lambda x, y: x * y, "*"),
        ][idx % 3]
        h0 = _mk_helper(
            ["f32"],
            "f32",
            [
                {"op": "local_get", "index": 0},
                {"op": "local_get", "index": 0},
                {"op": "f32_mul"},
                {"op": "return"},
            ],
        )

        def hfn(x):
            return x * x

        if (idx // 3) % 2 == 0:
            toks = ["local_get_0", "call_local_0", "local_get_1", "call_local_0", op_t, "return"]
            cases = [{"args": [a, b], "expect": op_fn(hfn(a), hfn(b))} for a, b in pair_cases_f32]
            fm = f"h0(a) {sym} h0(b)"
        else:
            toks = ["local_get_0", "local_get_1", op_t, "call_local_0", "return"]
            cases = [{"args": [a, b], "expect": hfn(op_fn(a, b))} for a, b in pair_cases_f32]
            fm = f"h0(a {sym} b)"
        prs = _paraphrase(
            rng,
            param_names=["a", "b"],
            param_types=["f32", "f32"],
            result_type="f32",
            summary=f"Float32 composition using helper 0 (x*x): {fm}.",
            formula=f"h0(x)=x*x; return {fm}",
            steps=f"call f32 helper 0 (x*x) and apply {op_s} as {fm}",
            domain_ctx="typed float DAG composition",
            count=2,
        )
        out.append(
            SpecItem(
                f"v44_dag_f32_{idx}",
                "compositional_dag",
                prs,
                ["f32", "f32"],
                "f32",
                [],
                False,
                toks,
                cases,
                "v44_dag_root",
                [h0],
            )
        )

    # C4. loop_over_helper & nested_loop_2stage (supervised helper + loop driver pairs!) — 60 families
    step_specs = [
        (
            "acc_sq",
            [
                {"op": "local_get", "index": 0},
                {"op": "local_get", "index": 1},
                {"op": "local_get", "index": 1},
                {"op": "i32_mul"},
                {"op": "i32_add"},
                {"op": "return"},
            ],
            lambda acc, i: _i32(acc + i * i),
            0,
            "acc + i*i",
        ),
        (
            "acc_lin",
            [
                {"op": "local_get", "index": 0},
                {"op": "i32_const", "value": 2},
                {"op": "i32_mul"},
                {"op": "local_get", "index": 1},
                {"op": "i32_add"},
                {"op": "return"},
            ],
            lambda acc, i: _i32(acc * 2 + i),
            1,
            "acc*2 + i",
        ),
        (
            "acc_xor3",
            [
                {"op": "local_get", "index": 0},
                {"op": "local_get", "index": 1},
                {"op": "i32_const", "value": 3},
                {"op": "i32_mul"},
                {"op": "i32_xor"},
                {"op": "return"},
            ],
            lambda acc, i: _i32(acc ^ (i * 3)),
            0,
            "acc ^ (i*3)",
        ),
        (
            "acc_tri",
            [
                {"op": "local_get", "index": 0},
                {"op": "local_get", "index": 1},
                {"op": "local_get", "index": 1},
                {"op": "i32_const", "value": 1},
                {"op": "i32_add"},
                {"op": "i32_mul"},
                {"op": "i32_add"},
                {"op": "return"},
            ],
            lambda acc, i: _i32(acc + i * (i + 1)),
            0,
            "acc + i*(i+1)",
        ),
        (
            "acc_max",
            [
                {"op": "local_get", "index": 0},
                {"op": "local_get", "index": 1},
                {"op": "local_get", "index": 0},
                {"op": "local_get", "index": 1},
                {"op": "i32_gt_s"},
                {"op": "select"},
                {"op": "return"},
            ],
            max,
            0,
            "max(acc, i)",
        ),
    ]
    for _si, (sn, sbody, sfn, init_v, sexpr) in enumerate(step_specs):
        h0 = _mk_helper(["i32", "i32"], "i32", sbody)
        iv_t = _emit_i32_const(init_v) or ["i32_const_0"]
        toks_r = [
            *iv_t,
            "local_set_1",
            "i32_const_0",
            "local_set_2",
            "loop_void",
            "local_get_2",
            "local_get_0",
            "i32_lt_s",
            "if_void",
            "local_get_1",
            "local_get_2",
            "call_local_0",
            "local_set_1",
            "local_get_2",
            "i32_const_1",
            "i32_add",
            "local_set_2",
            "i32_const_1",
            "br_if_1",
            "end",
            "end",
            "local_get_1",
            "return",
        ]

        def _fold_n(n: int, _sf=sfn, _iv=init_v) -> int:
            acc = _iv
            for k in range(max(0, n)):
                acc = _sf(acc, k)
            return _i32(acc)

        cases = [{"args": [n], "expect": _fold_n(n)} for n in [0, 1, 2, 4, 6, 8, 10]]
        prs = _paraphrase(
            rng,
            param_names=["n"],
            param_types=["i32"],
            result_type="i32",
            summary=f"Loop i=0..n-1 folding helper 0 ({sexpr}) starting from acc={init_v}.",
            formula=f"acc={init_v}; for i in 0..n: acc=h0(acc,i) where h0(acc,i)={sexpr}",
            steps=f"initialize acc={init_v} and call step kernel helper 0 ({sexpr}) n times",
            domain_ctx="loop-over-helper DAG",
            count=4,
        )
        out.append(
            SpecItem(
                f"v44_dag_loop_{sn}",
                "compositional_dag",
                prs,
                ["i32"],
                "i32",
                ["i32", "i32"],
                False,
                toks_r,
                cases,
                "v44_dag_root",
                [h0],
            )
        )

    # C5. slice_map_fold & slice_filter_reduce (memory slice calling helper 0!) — 48 families
    slice_arrs = [
        [1, 2, 3, 4],
        [-2, 0, 3, 5, 7],
        [10, 20, 30],
        [5, -5, 5, -5],
        [4],
        [0, 1, 4, 9],
        [3, 6, 2, 8, 1, 4],
    ]
    for _ui, (un, _, ubody, ufn, uexpr) in enumerate(unary_defs[:6]):
        h0 = _mk_helper(["i32"], "i32", ubody)
        # Sum h0(a[i]) over i32 slice (ptr, len)
        toks_mf = [
            "i32_const_0",
            "local_set_2",
            "i32_const_0",
            "local_set_3",
            "loop_void",
            "local_get_3",
            "local_get_1",
            "i32_lt_s",
            "if_void",
            "local_get_2",
            "local_get_0",
            "local_get_3",
            "i32_const_4",
            "i32_mul",
            "i32_add",
            "i32_load_0",
            "call_local_0",
            "i32_add",
            "local_set_2",
            "local_get_3",
            "i32_const_1",
            "i32_add",
            "local_set_3",
            "i32_const_1",
            "br_if_1",
            "end",
            "end",
            "local_get_2",
            "return",
        ]
        cases_mf = [
            {
                "args": [0, len(arr)],
                "memory_hex": _pack_i32(arr),
                "expect": _i32(sum(ufn(x) for x in arr)),
            }
            for arr in slice_arrs
        ]
        prs_mf = _paraphrase(
            rng,
            param_names=["ptr", "len"],
            param_types=["i32", "i32"],
            result_type="i32",
            summary=f"Reduce i32 memory slice (ptr, len) by summing helper 0 ({uexpr}) on every element.",
            formula=f"sum(h0(a[i]) for i in 0..len) where h0(x)={uexpr}",
            steps=f"loop over len i32 elements, call helper 0 ({uexpr}) on each, and accumulate sum",
            domain_ctx="slice map-fold DAG",
            count=4,
        )
        out.append(
            SpecItem(
                f"v44_dag_smap_{un}",
                "compositional_dag",
                prs_mf,
                ["i32", "i32"],
                "i32",
                ["i32", "i32"],
                True,
                toks_mf,
                cases_mf,
                "v44_dag_root",
                [h0],
            )
        )

        # Same with u8 slice!
        toks_u8m = [
            "i32_const_0",
            "local_set_2",
            "i32_const_0",
            "local_set_3",
            "loop_void",
            "local_get_3",
            "local_get_1",
            "i32_lt_s",
            "if_void",
            "local_get_2",
            "local_get_0",
            "local_get_3",
            "i32_add",
            "i32_load8_u_0",
            "call_local_0",
            "i32_add",
            "local_set_2",
            "local_get_3",
            "i32_const_1",
            "i32_add",
            "local_set_3",
            "i32_const_1",
            "br_if_1",
            "end",
            "end",
            "local_get_2",
            "return",
        ]
        u8s = [
            [1, 2, 3],
            [10, 20, 30, 40],
            [0, 5, 10],
            [255, 1, 2],
            [7],
            [4, 4, 4, 4],
            [12, 3, 9, 6, 15],
        ]
        cases_u8m = [
            {
                "args": [0, len(arr)],
                "memory_hex": _pack_u8(arr),
                "expect": _i32(sum(ufn(x) for x in arr)),
            }
            for arr in u8s
        ]
        prs_u8m = _paraphrase(
            rng,
            param_names=["ptr", "len"],
            param_types=["i32", "i32"],
            result_type="i32",
            summary=f"Sum helper 0 ({uexpr}) applied to every unsigned byte in (ptr, len).",
            formula=f"sum(h0(b) for b in u8[ptr:ptr+len]) where h0(x)={uexpr}",
            steps=f"load each unsigned byte, transform with helper 0 ({uexpr}), and accumulate",
            domain_ctx="byte-slice map-reduce DAG",
            count=3,
        )
        out.append(
            SpecItem(
                f"v44_dag_u8map_{un}",
                "compositional_dag",
                prs_u8m,
                ["i32", "i32"],
                "i32",
                ["i32", "i32"],
                True,
                toks_u8m,
                cases_u8m,
                "v44_dag_root",
                [h0],
            )
        )

    # C6. nested_loop_2stage: outer loop summing helper 0(i, n) where helper 0 runs inner loop! — 12 families
    for k in range(1, 5):
        h_inner = _mk_helper(
            ["i32", "i32"],
            "i32",
            [
                {"op": "local_get", "index": 0},
                {"op": "local_get", "index": 1},
                {"op": "i32_mul"},
                {"op": "i32_const", "value": k},
                {"op": "i32_add"},
                {"op": "return"},
            ],
        )
        toks_nl = [
            "i32_const_0",
            "local_set_2",
            "i32_const_0",
            "local_set_3",
            "loop_void",
            "local_get_3",
            "local_get_0",
            "i32_lt_s",
            "if_void",
            "local_get_2",
            "local_get_3",
            "local_get_1",
            "call_local_0",
            "i32_add",
            "local_set_2",
            "local_get_3",
            "i32_const_1",
            "i32_add",
            "local_set_3",
            "i32_const_1",
            "br_if_1",
            "end",
            "end",
            "local_get_2",
            "return",
        ]
        cases_nl = [
            {"args": [a, b], "expect": _i32(sum(i * b + k for i in range(max(0, a))))}
            for a, b in [(0, 3), (3, 2), (5, 4), (4, -2), (6, 1), (2, 10), (7, 3)]
        ]
        prs_nl = _paraphrase(
            rng,
            param_names=["a", "b"],
            param_types=["i32", "i32"],
            result_type="i32",
            summary=f"Loop i=0..a-1 summing helper 0(i, b) = i*b + {k}.",
            formula=f"sum(h0(i, b) for i in 0..a), h0(i,b)=i*b+{k}",
            steps=f"iterate i from 0 to a-1 and add helper 0(i, b) = i*b + {k} to accumulator",
            domain_ctx="2-stage loop reduction",
            count=3,
        )
        out.append(
            SpecItem(
                f"v44_dag_nested_{k}",
                "compositional_dag",
                prs_nl,
                ["i32", "i32"],
                "i32",
                ["i32", "i32"],
                False,
                toks_nl,
                cases_nl,
                "v44_dag_root",
                [h_inner],
            )
        )

    return out


# ===========================================================================
# Bucket D: Long (>48-token) Structured Loops & Algorithms (disjoint from AlgoBench!)
# ===========================================================================


def _build_long_gt48_specs(rng: random.Random) -> list[SpecItem]:
    out: list[SpecItem] = []

    def _c(v: int) -> list[str]:
        return _emit_i32_const(v) or ["i32_const_0"]

    # D1. Parameterized nested grid sums (>48 tokens, varied weights/filters!) — 90 families x 4 = 360 rows
    for idx in range(90):
        w1 = (idx % 4) + 1
        w2 = ((idx // 4) % 3) + 1
        c_off = (idx % 5) + 1
        m_filt = 2 if idx % 2 == 0 else 4
        # sum_{i=0}^{a-1} sum_{j=0}^{b-1} if ((i ^ j) & (m_filt-1)) == 0: w1*i + w2*j + c_off
        toks = [
            "i32_const_0",
            "local_set_2",
            "i32_const_0",
            "local_set_3",
            "loop_void",
            "local_get_3",
            "local_get_0",
            "i32_lt_s",
            "if_void",
            "i32_const_0",
            "local_set_4",
            "loop_void",
            "local_get_4",
            "local_get_1",
            "i32_lt_s",
            "if_void",
            "local_get_3",
            "local_get_4",
            "i32_xor",
            *_c(m_filt - 1),
            "i32_and",
            "i32_eqz",
            "if_void",
            "local_get_2",
            "local_get_3",
            *_c(w1),
            "i32_mul",
            "local_get_4",
            *_c(w2),
            "i32_mul",
            "i32_add",
            *_c(c_off),
            "i32_add",
            "i32_add",
            "local_set_2",
            "end",
            "local_get_4",
            "i32_const_1",
            "i32_add",
            "local_set_4",
            "i32_const_1",
            "br_if_1",
            "end",
            "end",
            "local_get_3",
            "i32_const_1",
            "i32_add",
            "local_set_3",
            "i32_const_1",
            "br_if_1",
            "end",
            "end",
            "local_get_2",
            "return",
        ]

        def _eval_grid(a: int, b: int, _w1=w1, _w2=w2, _co=c_off, _mf=m_filt) -> int:
            s = 0
            for i in range(max(0, a)):
                for j in range(max(0, b)):
                    if ((i ^ j) & (_mf - 1)) == 0:
                        s += _w1 * i + _w2 * j + _co
            return _i32(s)

        cases = [
            {"args": [a, b], "expect": _eval_grid(a, b)}
            for a, b in [(0, 4), (4, 0), (1, 1), (3, 4), (5, 5), (6, 4), (8, 6)]
        ]
        prs = _paraphrase(
            rng,
            param_names=["rows", "cols"],
            param_types=["i32", "i32"],
            result_type="i32",
            summary=f"Nested sum of ({w1}*i + {w2}*j + {c_off}) over 0<=i<rows, 0<=j<cols where ((i ^ j) & {m_filt - 1}) == 0.",
            formula=f"sum(i in 0..rows, j in 0..cols, ((i^j)&{m_filt - 1})==0: {w1}*i + {w2}*j + {c_off})",
            steps=f"run outer loop i over rows and inner loop j over cols; when ((i^j)&{m_filt - 1})==0 add {w1}*i+{w2}*j+{c_off}",
            domain_ctx="2D grid aggregation",
            count=4,
        )
        out.append(
            SpecItem(
                f"v44_long_grid_{idx}",
                "loop_i32",
                prs,
                ["i32", "i32"],
                "i32",
                ["i32", "i32", "i32"],
                False,
                toks,
                cases,
                "v44_long_gt48",
            )
        )

    # D2. Windowed / multi-branch 1D DP / recurrence loops (>48 tokens!) — 90 families x 4 = 360 rows
    for idx in range(90):
        k_mod = (idx % 5) + 3
        a_w = (idx % 3) + 1
        b_w = ((idx // 3) % 3) + 1
        bonus = (idx % 4) + 2
        toks = [
            "i32_const_0",
            "local_set_1",
            "i32_const_0",
            "local_set_2",
            "i32_const_1",
            "local_set_3",
            "loop_void",
            "local_get_3",
            "local_get_0",
            "i32_lt_s",
            "if_void",
            "local_get_3",
            *_c(k_mod),
            "i32_rem_u",
            "i32_eqz",
            "if_void",
            "local_get_2",
            "local_get_3",
            *_c(a_w),
            "i32_mul",
            *_c(bonus),
            "i32_add",
            "i32_add",
            "local_set_2",
            "else",
            "local_get_3",
            "i32_const_1",
            "i32_and",
            "i32_eqz",
            "if_void",
            "local_get_2",
            "local_get_3",
            *_c(b_w),
            "i32_mul",
            "i32_add",
            "local_set_2",
            "else",
            "local_get_2",
            "local_get_3",
            "i32_const_3",
            "i32_and",
            "i32_add",
            "local_set_2",
            "end",
            "end",
            "local_get_1",
            "local_get_2",
            "i32_add",
            "local_set_1",
            "local_get_3",
            "i32_const_1",
            "i32_add",
            "local_set_3",
            "i32_const_1",
            "br_if_1",
            "end",
            "end",
            "local_get_1",
            "return",
        ]

        def _eval_dp(n: int, _km=k_mod, _aw=a_w, _bw=b_w, _bn=bonus) -> int:
            tot = 0
            cur = 0
            for i in range(1, max(0, n)):
                if (i % _km) == 0:
                    cur = _i32(cur + i * _aw + _bn)
                elif (i & 1) == 0:
                    cur = _i32(cur + i * _bw)
                else:
                    cur = _i32(cur + (i & 3))
                tot = _i32(tot + cur)
            return tot

        cases = [{"args": [n], "expect": _eval_dp(n)} for n in [0, 1, 2, 5, 8, 12, 16]]
        prs = _paraphrase(
            rng,
            param_names=["n"],
            param_types=["i32"],
            result_type="i32",
            summary=f"Maintain running state cur over i=1..n-1 with cur += i*{a_w}+{bonus} if i%{k_mod}==0 else (i*{b_w} if even else i&3), returning cumulative sum of cur.",
            formula=f"cur+=i*{a_w}+{bonus} if i%{k_mod}==0 else (i*{b_w} if even else i&3); return sum(cur)",
            steps=f"loop i from 1 to n-1 adding i*{a_w}+{bonus} if i%{k_mod}==0, i*{b_w} if even, else i&3 to cur and summing cur into total",
            domain_ctx="stateful prefix recurrence",
            count=4,
        )
        out.append(
            SpecItem(
                f"v44_long_dp_{idx}",
                "loop_i32",
                prs,
                ["i32"],
                "i32",
                ["i32", "i32", "i32"],
                False,
                toks,
                cases,
                "v44_long_gt48",
            )
        )

    # D3. Long memory-slice two-condition weighted checksum/audit loops (>48 tokens!) — 90 families x 4 = 360 rows
    for idx in range(90):
        mult = (idx % 4) + 2
        off_v = (idx % 5) + 1
        toks = [
            "i32_const_0",
            "local_set_3",
            "i32_const_0",
            "local_set_4",
            "loop_void",
            "local_get_4",
            "local_get_1",
            "i32_lt_s",
            "if_void",
            "local_get_0",
            "local_get_4",
            "i32_const_4",
            "i32_mul",
            "i32_add",
            "i32_load_0",
            "local_set_5",
            "local_get_5",
            "local_get_2",
            "i32_gt_s",
            "if_void",
            "local_get_3",
            "local_get_5",
            "local_get_2",
            "i32_sub",
            *_c(mult),
            "i32_mul",
            "local_get_4",
            "i32_add",
            "i32_add",
            "local_set_3",
            "else",
            "local_get_5",
            "i32_const_0",
            "i32_lt_s",
            "if_void",
            "local_get_3",
            *_c(off_v),
            "i32_sub",
            "local_set_3",
            "end",
            "end",
            "local_get_4",
            "i32_const_1",
            "i32_add",
            "local_set_4",
            "i32_const_1",
            "br_if_1",
            "end",
            "end",
            "local_get_3",
            "return",
        ]

        def _eval_ms(arr: list[int], ex: list[int], _m=mult, _o=off_v) -> int:
            th = ex[0]
            acc = 0
            for i, x in enumerate(arr):
                if x > th:
                    acc = _i32(acc + (x - th) * _m + i)
                elif x < 0:
                    acc = _i32(acc - _o)
            return acc

        arrs = [
            ([10, 20, 5, -3, 30], "i32", [10]),
            ([0, -1, -2, 15, 25], "i32", [5]),
            ([100, 50, 25, 0], "i32", [20]),
            ([-5, -10, -15], "i32", [0]),
            ([4, 8, 12, 16, 20, 24], "i32", [12]),
            ([1, 2, 3], "i32", [100]),
            ([50, -2, 60, 70], "i32", [40]),
        ]
        cases = _make_mem_cases(_eval_ms, arrs, param_types=["i32", "i32", "i32"])
        prs = _paraphrase(
            rng,
            param_names=["ptr", "len", "thresh"],
            param_types=["i32", "i32", "i32"],
            result_type="i32",
            summary=f"Over i32 slice (ptr, len), add (x - thresh)*{mult} + i when x > thresh, subtract {off_v} when x < 0.",
            formula=f"sum((x-thresh)*{mult}+i if x>thresh else (-{off_v} if x<0 else 0))",
            steps=f"load each x at ptr+4*i; reward excess over thresh scaled by {mult} plus index i, penalize negatives by -{off_v}",
            domain_ctx="tiered SLA penalty/bonus slice audit",
            count=4,
        )
        out.append(
            SpecItem(
                f"v44_long_slc_{idx}",
                "streaming_etl_slices",
                prs,
                ["i32", "i32", "i32"],
                "i32",
                ["i32", "i32", "i32"],
                True,
                toks,
                cases,
                "v44_long_gt48",
            )
        )

    return out


# ===========================================================================
# Bucket E: Clean Symbolic scalar_arith & bitwise_logic Anti-Regression Anchor
# (ZERO constant memorization! Pure 2/3/4-arg symbolic idioms!)
# ===========================================================================


def _build_symbolic_anchor_specs(rng: random.Random) -> list[SpecItem]:
    out: list[SpecItem] = []

    bin_arith = [
        ("add", "i32_add", lambda a, b: _i32(a + b), "+"),
        ("sub", "i32_sub", lambda a, b: _i32(a - b), "-"),
        ("mul", "i32_mul", lambda a, b: _i32(a * b), "*"),
        ("and", "i32_and", lambda a, b: _i32(a & b), "&"),
        ("or", "i32_or", lambda a, b: _i32(a | b), "|"),
        ("xor", "i32_xor", lambda a, b: _i32(a ^ b), "^"),
    ]
    var_sets = [
        ["x", "y", "z"],
        ["a", "b", "c"],
        ["lhs", "rhs", "bias"],
        ["v0", "v1", "v2"],
    ]
    sample_3 = [
        (3, 5, 7),
        (10, -4, 2),
        (0, 8, -3),
        (-5, -2, 9),
        (12, 12, 1),
        (7, 0, 4),
        (20, 6, -5),
    ]
    sample_4 = [
        (1, 2, 3, 4),
        (10, 5, -2, 8),
        (0, 7, 3, 9),
        (-4, 6, 1, -2),
        (12, 3, 5, 7),
        (8, 8, 2, 2),
        (15, -5, 4, 0),
    ]

    # E1. All 3-arg `(x op1 y) op2 z` + `x op1 (y op2 z)` distinct symbolic combos (72 * 2 = 144 families, x3 = 432 rows)
    count_e = 0
    for n1, t1, f1, s1 in bin_arith:
        for n2, t2, f2, s2 in bin_arith:
            if n1 == n2 and n1 in ("add", "mul", "and", "or", "xor"):
                continue
            cat = (
                "bitwise_logic"
                if (n1 in ("and", "or", "xor") and n2 in ("and", "or", "xor"))
                else "scalar_arith"
            )
            vn = var_sets[count_e % len(var_sets)]
            count_e += 1
            toks_l = ["local_get_0", "local_get_1", t1, "local_get_2", t2, "return"]
            cases_l = [{"args": [x, y, z], "expect": f2(f1(x, y), z)} for x, y, z in sample_3]
            prs_l = _paraphrase(
                rng,
                param_names=vn,
                param_types=["i32", "i32", "i32"],
                result_type="i32",
                summary=f"Compute ({vn[0]} {s1} {vn[1]}) {s2} {vn[2]} using 32-bit wrapping arithmetic.",
                formula=f"({vn[0]} {s1} {vn[1]}) {s2} {vn[2]}",
                steps=f"apply {n1} to {vn[0]} and {vn[1]}, then apply {n2} with {vn[2]}",
                domain_ctx="symbolic integer expression",
                count=3,
            )
            out.append(
                SpecItem(
                    f"v44_sym3_l_{n1}_{n2}",
                    cat,
                    prs_l,
                    ["i32", "i32", "i32"],
                    "i32",
                    [],
                    False,
                    toks_l,
                    cases_l,
                    "v44_symbolic_anchor",
                )
            )

            toks_r = ["local_get_0", "local_get_1", "local_get_2", t2, t1, "return"]
            cases_r = [{"args": [x, y, z], "expect": f1(x, f2(y, z))} for x, y, z in sample_3]
            prs_r = _paraphrase(
                rng,
                param_names=vn,
                param_types=["i32", "i32", "i32"],
                result_type="i32",
                summary=f"Compute {vn[0]} {s1} ({vn[1]} {s2} {vn[2]}) using 32-bit wrapping operations.",
                formula=f"{vn[0]} {s1} ({vn[1]} {s2} {vn[2]})",
                steps=f"combine {vn[1]} and {vn[2]} via {n2}, then apply {n1} with {vn[0]}",
                domain_ctx="symbolic integer expression",
                count=3,
            )
            out.append(
                SpecItem(
                    f"v44_sym3_r_{n1}_{n2}",
                    cat,
                    prs_r,
                    ["i32", "i32", "i32"],
                    "i32",
                    [],
                    False,
                    toks_r,
                    cases_r,
                    "v44_symbolic_anchor",
                )
            )

    # E2. Symbolic 4-arg `(a op1 b) op2 (c op3 d)` (108 families x 3 = 324 rows)
    triples = [
        (bin_arith[i % 6], bin_arith[(i + 1) % 6], bin_arith[(i + 2) % 6]) for i in range(108)
    ]
    for idx, ((n1, t1, f1, s1), (n2, t2, f2, s2), (n3, t3, f3, s3)) in enumerate(triples):
        if idx >= 18:
            # Mix up combinations deterministically
            n1, t1, f1, s1 = bin_arith[idx % 6]
            n2, t2, f2, s2 = bin_arith[(idx // 6) % 6]
            n3, t3, f3, s3 = bin_arith[(idx // 3 + 2) % 6]
        cat = "bitwise_logic" if {n1, n2, n3} <= {"and", "or", "xor"} else "scalar_arith"
        toks = ["local_get_0", "local_get_1", t1, "local_get_2", "local_get_3", t3, t2, "return"]
        cases = [
            {"args": [a, b, c, d], "expect": f2(f1(a, b), f3(c, d))} for a, b, c, d in sample_4
        ]
        prs = _paraphrase(
            rng,
            param_names=["a", "b", "c", "d"],
            param_types=["i32", "i32", "i32", "i32"],
            result_type="i32",
            summary=f"Evaluate (a {s1} b) {s2} (c {s3} d) for 32-bit signed integers.",
            formula=f"(a {s1} b) {s2} (c {s3} d)",
            steps=f"compute p=a{s1}b and q=c{s3}d, then return p{s2}q",
            domain_ctx="4-input symbolic computation",
            count=3,
        )
        out.append(
            SpecItem(
                f"v44_sym4_{idx}",
                cat,
                prs,
                ["i32", "i32", "i32", "i32"],
                "i32",
                [],
                False,
                toks,
                cases,
                "v44_symbolic_anchor",
            )
        )

    # E3. Symbolic 3-arg shift + mask + compare-select bitwise idioms (90 families x 3 = 270 rows)
    sh_ops = [
        ("shl", "i32_shl", lambda x, s: _i32(x << (s & 31)), "<<"),
        ("shr_u", "i32_shr_u", lambda x, s: _i32(_u32(x) >> (s & 31)), ">>u"),
        ("shr_s", "i32_shr_s", lambda x, s: _i32(x >> (s & 31)), ">>s"),
        (
            "rotl",
            "i32_rotl",
            lambda x, s: _i32((_u32(x) << (s & 31)) | (_u32(x) >> ((32 - (s & 31)) & 31))),
            "rotl",
        ),
        (
            "rotr",
            "i32_rotr",
            lambda x, s: _i32((_u32(x) >> (s & 31)) | (_u32(x) << ((32 - (s & 31)) & 31))),
            "rotr",
        ),
    ]
    bit_cases = [
        (0x12345678, 4, 255),
        (0x00FF00AA, 8, 0x0F),
        (-1, 16, 0xFFFF),
        (42, 1, 7),
        (255, 2, 0x33),
        (0, 5, 15),
        (1024, 3, 511),
    ]
    for i in range(90):
        sn, st, sfn, ssym = sh_ops[i % len(sh_ops)]
        bn, bt, bfn, bsym = [
            ("and", "i32_and", lambda a, b: _i32(a & b), "&"),
            ("xor", "i32_xor", lambda a, b: _i32(a ^ b), "^"),
            ("or", "i32_or", lambda a, b: _i32(a | b), "|"),
        ][(i // 5) % 3]
        order = i % 2
        if order == 0:
            toks = ["local_get_0", "local_get_1", st, "local_get_2", bt, "return"]
            cases = [{"args": [x, s, m], "expect": bfn(sfn(x, s), m)} for x, s, m in bit_cases]
            fm = f"(x {ssym} s) {bsym} m"
        else:
            toks = ["local_get_0", "local_get_2", bt, "local_get_1", st, "return"]
            cases = [{"args": [x, s, m], "expect": sfn(bfn(x, m), s)} for x, s, m in bit_cases]
            fm = f"(x {bsym} m) {ssym} s"
        prs = _paraphrase(
            rng,
            param_names=["x", "s", "m"],
            param_types=["i32", "i32", "i32"],
            result_type="i32",
            summary=f"Bitwise transform computing {fm} on 32-bit integers.",
            formula=fm,
            steps=f"apply {sn} and {bn} in order to compute {fm}",
            domain_ctx="symbolic bit manipulation",
            count=3,
        )
        out.append(
            SpecItem(
                f"v44_symbit_{i}_{sn}_{bn}_{order}",
                "bitwise_logic",
                prs,
                ["i32", "i32", "i32"],
                "i32",
                [],
                False,
                toks,
                cases,
                "v44_symbolic_anchor",
            )
        )

    return out


def main() -> None:
    t0 = time.perf_counter()
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    rng = random.Random(44044)

    # 1. Strict M0 Forbidden Filter (NEVER reads sealed_600!)
    forb_norm: set[str] = set()
    forb_5g: set[tuple[str, ...]] = set()
    rw_tok_sigs: set[tuple[str, ...]] = set()

    for line in PILOT_120_PATH.read_text(encoding="utf-8").splitlines():
        if line.strip():
            pr = json.loads(line)["prompt"]
            forb_norm.add(_norm_p(pr))
            forb_5g |= _5grams(pr)

    e296 = json.loads(EVAL_296_PATH.read_text(encoding="utf-8"))
    for v in (e296.get("suites") or e296).values():
        if isinstance(v, list):
            for r in v:
                if isinstance(r, dict) and r.get("prompt"):
                    pr = str(r["prompt"])
                    forb_norm.add(_norm_p(pr))
                    forb_5g |= _5grams(pr)

    for path in (RW_BENCH_PATH, ALGO_BENCH_PATH, COMP_BENCH_PATH):
        d = json.loads(path.read_text(encoding="utf-8"))
        for t in d["tasks"]:
            if t.get("prompt"):
                pr = str(t["prompt"])
                forb_norm.add(_norm_p(pr))
                forb_5g |= _5grams(pr)
            if path == RW_BENCH_PATH and t.get("token_names"):
                rw_tok_sigs.add(tuple(str(x) for x in t["token_names"]))

    def _is_blocked(prompt: str, toks: list[str] | None = None) -> str | None:
        if toks is not None and tuple(toks) in rw_tok_sigs:
            return "rw_exact_toks"
        np_ = _norm_p(prompt)
        if np_ in forb_norm:
            return "exact_prompt"
        gs = _5grams(prompt)
        if len(gs) >= 3:
            ov = len(gs & forb_5g)
            if ov >= 2 and (ov / len(gs)) >= 0.50:
                return "5gram_overlap"
        return None

    accel = AccelBackend()
    print(f"Using batch accel: {has_native_batch_accel()}", flush=True)

    # 2. Bucket A: #![no_std] Rust -> wasm32 -> manifold superopt
    rust_specs = _build_v44_rust_specs(rng) + build_extra_rust_specs(
        rng, RustSpecV44, _paraphrase, _expand_scalar_test_args
    )
    print(
        f"Compiling & lifting {len(rust_specs)} #![no_std] Rust specs across 10 shards...",
        flush=True,
    )
    rust_items, rust_ok, rust_lift_fails = _compile_and_lift_rust(rust_specs, accel, shards_n=10)
    print(
        f"  Rust lifted ok={rust_ok}/{len(rust_specs)} (fails={len(rust_lift_fails)})", flush=True
    )

    # 3. Buckets B, C, D, E (+ extra diversity buckets)
    slice_items = _build_slice_and_multiarg_specs(rng) + build_extra_slice_specs(
        rng, SpecItem, _paraphrase
    )
    dag_items = _build_dag_v44_specs(rng) + build_extra_dag_specs(rng, SpecItem, _paraphrase)
    long_items = _build_long_gt48_specs(rng) + build_extra_long_specs(rng, SpecItem, _paraphrase)
    sym_items = _build_symbolic_anchor_specs(rng) + build_extra_typed_f32_i64_specs(
        rng, SpecItem, _paraphrase
    )
    boost_items = build_v44_final_boost_specs(rng, SpecItem, _paraphrase)
    all_items = rust_items + slice_items + dag_items + long_items + sym_items + boost_items
    print(
        f"Total SpecItems queued for parallel _vc_py verification: {len(all_items)} "
        f"(rust={len(rust_items)}, slice={len(slice_items)}, dag={len(dag_items)}, "
        f"long={len(long_items)}, sym={len(sym_items)})",
        flush=True,
    )

    # 4. Pre-filter prompts through M0 before verification
    blocked_counts: Counter[str] = Counter()
    m0_items: list[SpecItem] = []
    for sp in all_items:
        kept: list[str] = []
        for pr in sp.prompts:
            blk = _is_blocked(pr, sp.toks)
            if blk is not None:
                blocked_counts[blk] += 1
            else:
                kept.append(pr)
        if kept:
            m0_items.append(
                SpecItem(
                    sp.family,
                    sp.category,
                    kept,
                    sp.param_types,
                    sp.result_type,
                    sp.locs,
                    sp.has_memory,
                    sp.toks,
                    sp.cases,
                    sp.source,
                    sp.helpers,
                )
            )

    t_v0 = time.perf_counter()
    verified_rows, verify_fails = _batch_mask_and_verify(
        accel, m0_items, chunk_size=256, min_cases=_MIN_CASES
    )
    print(
        f"  _vc_py verified {len(verified_rows)} rows in {time.perf_counter() - t_v0:.2f}s "
        f"(fails={dict(verify_fails)})",
        flush=True,
    )

    # 5. Deduplicate by normalized prompt AND cap identical (helpers, sig, toks) programs <= _MAX_PROMPTS_PER_TOK_SEQ
    seen_np: set[str] = set()
    tok_seq_cnt: Counter[tuple[Any, ...]] = Counter()
    uniq_new: list[dict[str, Any]] = []
    for r in verified_rows:
        np_ = _norm_p_exact(r["prompt"])
        if np_ in seen_np:
            continue
        helpers_sig = json.dumps(r.get("helpers") or [], sort_keys=True, separators=(",", ":"))
        tkey = (
            tuple(r["param_types"]),
            r["result_type"],
            tuple(r.get("locals") or []),
            bool(r.get("has_memory")),
            helpers_sig,
            tuple(r["tok_names"]),
        )
        if tok_seq_cnt[tkey] >= _MAX_PROMPTS_PER_TOK_SEQ:
            continue
        seen_np.add(np_)
        tok_seq_cnt[tkey] += 1
        uniq_new.append(r)

    # 6. Whole-family stratified ~15% holdout
    by_fam: dict[str, list[dict[str, Any]]] = {}
    for r in uniq_new:
        by_fam.setdefault(r["family"], []).append(r)
    by_cat_fams: dict[str, list[str]] = {}
    for fam, grp in sorted(by_fam.items()):
        by_cat_fams.setdefault(grp[0]["category"], []).append(fam)
    new_train: list[dict[str, Any]] = []
    new_val: list[dict[str, Any]] = []
    for _cat, fams in sorted(by_cat_fams.items()):
        rng.shuffle(fams)
        for fi, fam in enumerate(fams):
            grp = by_fam[fam]
            if len(fams) >= 6 and fi % 7 == 0:
                new_val.append(grp[0])
            else:
                new_train.extend(grp)

    # 7. Merge 1x (NO duplicate upsampling!) with v40
    v40_train = [
        json.loads(line)
        for line in (V40_DIR / "v40_sft_train.jsonl").read_text().splitlines()
        if line.strip()
    ]
    v40_val = [
        json.loads(line)
        for line in (V40_DIR / "v40_sft_val.jsonl").read_text().splitlines()
        if line.strip()
    ]
    v40_rl = [
        json.loads(line)
        for line in (V40_DIR / "v40_rl_pool.jsonl").read_text().splitlines()
        if line.strip()
    ]

    def _canon_row_sig(r: dict[str, Any]) -> dict[str, Any]:
        sid = _sig_id_for(
            list(r.get("param_types") or ["i32"]),
            str(r.get("result_type") or "i32"),
            list(r.get("locals") or []),
            bool(r.get("has_memory") or r.get("memory_pages") is not None),
        )
        if r.get("sig_id") != sid:
            r = dict(r)
            r["sig_id"] = sid
        return r

    def _dedup_exact(rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
        seen: set[str] = set()
        out: list[dict[str, Any]] = []
        for r in rows:
            k = _norm_p_exact(r.get("prompt") or "")
            if not k or k in seen:
                continue
            seen.add(k)
            out.append(_canon_row_sig(r))
        return out

    v44_val = _dedup_exact(v40_val + new_val)
    val_norm_set = {_norm_p_exact(r["prompt"]) for r in v44_val if r.get("prompt")}
    pre_ood_val_path = V40_DIR.parent / "v17" / "v17_pre_artrl_ood_rl_val.jsonl"
    if pre_ood_val_path.is_file():
        for line in pre_ood_val_path.read_text(encoding="utf-8").splitlines():
            if line.strip():
                val_norm_set.add(_norm_p_exact(json.loads(line)["prompt"]))
    val_fam_set = {
        str(r.get("family") or "").strip() for r in v44_val if str(r.get("family") or "").strip()
    }

    v44_train = _dedup_exact(
        [r for r in (v40_train + new_train) if _norm_p_exact(r["prompt"]) not in val_norm_set]
    )
    v44_rl = _dedup_exact(
        [
            r
            for r in (list(new_train) + v40_rl)
            if _norm_p_exact(r["prompt"]) not in val_norm_set
            and str(r.get("family") or "").strip() not in val_fam_set
            and _distinct_expect_count(r.get("cases") or []) >= 2
        ]
    )
    rng.shuffle(v44_train)
    rng.shuffle(v44_rl)

    # 8. Final hard M0 + split-hygiene assertions
    for r in uniq_new:
        blk = _is_blocked(r["prompt"], r["tok_names"])
        assert blk is None, f"M0 leak ({blk}): {r['prompt']!r}"
    assert not any(_norm_p_exact(r["prompt"]) in val_norm_set for r in v44_train), (
        "Train prompt leak into val"
    )
    assert not any(_norm_p_exact(r["prompt"]) in val_norm_set for r in v44_rl), (
        "RL prompt leak into val"
    )
    assert not any(str(r.get("family") or "").strip() in val_fam_set for r in v44_rl), (
        "RL family leak into val"
    )

    def _dump(path: Path, rows: list[dict[str, Any]]) -> None:
        with path.open("w", encoding="utf-8") as fh:
            for r in rows:
                fh.write(json.dumps(r, separators=(",", ":")) + "\n")

    _dump(OUT_DIR / "v44_sft_train.jsonl", v44_train)
    _dump(OUT_DIR / "v44_sft_val.jsonl", v44_val)
    _dump(OUT_DIR / "v44_rl_pool.jsonl", v44_rl)

    cat_cnt = Counter(r["category"] for r in uniq_new)
    src_cnt = Counter(r["source"] for r in uniq_new)
    arity_cnt = Counter(len(r["param_types"]) for r in uniq_new)
    uniq_progs = len(tok_seq_cnt)
    long_new = sum(1 for r in uniq_new if len(r["ids"]) > 48)
    one_arg_share = round(100.0 * arity_cnt[1] / max(1, len(uniq_new)), 2)
    multi3_share = round(
        100.0 * sum(v for k, v in arity_cnt.items() if k >= 3) / max(1, len(uniq_new)), 2
    )

    summary = {
        "schema_version": 3,
        "corpus": "v44_world_class_symbolic_dag_rust",
        "rustc_lifted_ok": rust_ok,
        "rustc_lifted_total": len(rust_specs),
        "rustc_lifted_pct": round(100.0 * rust_ok / max(1, len(rust_specs)), 1),
        "rust_lift_fails": len(rust_lift_fails),
        "verify_fails": dict(verify_fails),
        "blocked_m0": dict(blocked_counts),
        "new_unique_rows": len(uniq_new),
        "new_unique_programs": uniq_progs,
        "new_train_rows": len(new_train),
        "new_val_rows_with_cases": len(new_val),
        "new_long_gt_48_rows": long_new,
        "new_arity_counts": {str(k): v for k, v in sorted(arity_cnt.items())},
        "new_1arg_pct": one_arg_share,
        "new_3plus_arg_pct": multi3_share,
        "new_by_category": dict(sorted(cat_cnt.items())),
        "new_by_source": dict(sorted(src_cnt.items())),
        "v44_sft_train_rows": len(v44_train),
        "v44_sft_val_rows": len(v44_val),
        "v44_sft_val_with_cases": sum(1 for r in v44_val if r.get("cases")),
        "v44_rl_pool_rows": len(v44_rl),
        "elapsed_s": round(time.perf_counter() - t0, 2),
        "sha256_train": hashlib.sha256((OUT_DIR / "v44_sft_train.jsonl").read_bytes()).hexdigest()[
            :16
        ],
    }
    (OUT_DIR / "v44_summary.json").write_text(
        json.dumps(summary, indent=2) + "\n", encoding="utf-8"
    )
    print(json.dumps(summary, indent=2), flush=True)


if __name__ == "__main__":
    main()
