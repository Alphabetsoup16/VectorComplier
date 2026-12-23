#!/usr/bin/env python3
"""Build & live-Wasmtime-verify leak-free `v9.5` OOD structural-generalization buckets.

Generates ~2,600–3,000 unique `Macro-IR v5` (172-token) rows targeting 5 structural
generalization gaps without touching `confirmation_v2` or `confirmation_v3`:
  1. `v95_twopass`:     two-pass slice reductions (summary scalar -> scan/count/sum)
  2. `v95_filter_cap`:  filtered, scaled, and clamped slice ETL pipelines
  3. `v95_policy`:      multi-rule bitflag, tiered, and bounded-shift policy guards
  4. `v95_pair_run`:    adjacent-pair, 3-window, nested `i<j` pair, & run-length scans
  5. `v95_helper_call`: stage-conditioned `call_local_0` helper roots (live Wasmtime
                        output-sensitivity verified via `inspect_helper_execution`)

Every row is round-trip decoded through `MaskOracle(mode="typed_wasm")`, executed live
in Wasmtime on 4 typed cases (0 traps), and checked for 0 exact AND 0 5-gram normalized
prompt overlap against `AlgoBench_v1`, `RealWorldBench_v1`, `RealWorldBench_v2`,
`confirmation_v2`, `confirmation_v3`, and `v44_sft_val.jsonl`.
"""

from __future__ import annotations

import argparse
import json
import random
import re
import struct
import sys
import time
from collections import Counter
from collections.abc import Sequence
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
for _p in (ROOT / "sdk" / "python", ROOT / "mlx"):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

from vectorcompiler import canonical_sig_id  # noqa: E402
from vectorcompiler.client import ManifoldClient  # noqa: E402
from vectorcompiler.helper_library import inspect_helper_execution  # noqa: E402
from vectorcompiler.mask import MaskOracle  # noqa: E402
from vectorcompiler.neural import TYPED_VOCAB_NAMES_V5  # noqa: E402
from vectorcompiler.prompt_conditioning import (  # noqa: E402
    BUILTIN_I32_CONSTS,
    extract_prompt_literals,
)

V5_NAME_TO_ID: dict[str, int] = {n: i for i, n in enumerate(TYPED_VOCAB_NAMES_V5)}

_TOKEN_CONST_MAP: dict[int, str] = {
    -1: "i32_const_-1",
    0: "i32_const_0",
    1: "i32_const_1",
    2: "i32_const_2",
    3: "i32_const_3",
    4: "i32_const_4",
    8: "i32_const_8",
    10: "i32_const_10",
    16: "i32_const_16",
    32: "i32_const_32",
    100: "i32_const_100",
    255: "i32_const_255",
}


def _i32(v: int) -> int:
    u = int(v) & 0xFFFFFFFF
    return u - 0x100000000 if u >= 0x80000000 else u


def _tdiv(a: int, b: int) -> int:
    a, b = _i32(a), _i32(b)
    if b == 0:
        return 0
    q = abs(a) // abs(b)
    return _i32(-q if (a < 0) ^ (b < 0) else q)


def _pack_i32(vals: Sequence[int]) -> str:
    return b"".join(struct.pack("<i", _i32(v)) for v in vals).hex()


def _typed_case(
    args: Sequence[int], expect: int, *, memory_hex: str | None = None
) -> dict[str, Any]:
    out: dict[str, Any] = {
        "args": [{"type": "i32", "value": _i32(a)} for a in args],
        "expect": {"type": "i32", "value": _i32(expect)},
    }
    if memory_hex is not None:
        out["memory_hex"] = memory_hex
    return out


def _norm(text: str) -> str:
    return re.sub(r"\s+", " ", str(text).strip().lower()).rstrip(".").strip()


def _ngrams(text: str, n: int = 5) -> set[tuple[str, ...]]:
    toks = re.findall(r"[a-z0-9_]+|[+\-*/%&|^<>=!]+", _norm(text))
    if len(toks) < n:
        return set()
    return {tuple(toks[i : i + n]) for i in range(len(toks) - n + 1)}


def _const_tok(val: int, i32_lits: list[int]) -> str:
    w = _i32(val)
    if w in _TOKEN_CONST_MAP:
        return _TOKEN_CONST_MAP[w]
    for idx, lv in enumerate(i32_lits):
        if _i32(lv) == w:
            return f"i32_lit_{idx}"
    raise ValueError(f"Constant {w} not in builtin table or prompt i32_lits={i32_lits}")


def _load_i32(ptr_idx: int, i_idx: int) -> list[str]:
    return [f"local_get_{ptr_idx}", f"local_get_{i_idx}", "load_i32_idx"]


def _load_i32_offset(ptr_idx: int, i_idx: int, delta: int) -> list[str]:
    op = "i32_add" if delta > 0 else "i32_sub"
    return [
        f"local_get_{ptr_idx}",
        f"local_get_{i_idx}",
        f"i32_const_{abs(delta)}",
        op,
        "load_i32_idx",
    ]


def _loop_0_to(i_idx: int, bound_toks: list[str], body: list[str], *, init: int = 0) -> list[str]:
    return [
        f"i32_const_{init}",
        f"local_set_{i_idx}",
        "block_void",
        "loop_void",
        f"local_get_{i_idx}",
        *bound_toks,
        "i32_ge_s",
        "br_if_1",
        *body,
        f"local_get_{i_idx}",
        "i32_const_1",
        "i32_add",
        f"local_set_{i_idx}",
        "br_if_0" if False else "i32_const_1",
        "br_if_0",
        "end",
        "end",
    ]


def _decode_and_verify(
    mc: ManifoldClient,
    oracle: MaskOracle,
    row: dict[str, Any],
    *,
    check_helper_exec: bool = False,
) -> dict[str, Any] | None:
    tok_names = list(row["tok_names"])
    assert tok_names and tok_names[-1] == "return"
    ids = [V5_NAME_TO_ID[t] for t in tok_names]
    assert oracle._proc.stdin is not None and oracle._proc.stdout is not None
    req: dict[str, Any] = {
        "mode": "typed_wasm",
        "param_types": row["param_types"],
        "result_type": row["result_type"],
        "num_locals": len(row["locals"]),
        "locals": row["locals"],
        "allow_memory": bool(row["has_memory"]),
        "max_body_tokens": 128,
        "max_control_depth": 6,
        "imports": [],
        "helpers": [
            {"params": list(h["sig"]["params"]), "results": list(h["sig"]["results"])}
            if isinstance(h.get("sig"), dict)
            else h
            for h in (row.get("helpers") or [])
        ],
        "prefix_names": tok_names,
        "decode": True,
    }
    if row.get("memory_pages") is not None:
        req["memory_pages"] = int(row["memory_pages"])
    if row.get("i32_lits"):
        req["i32_lits"] = list(row["i32_lits"])
    if row.get("i64_lits"):
        req["i64_lits"] = list(row["i64_lits"])
    oracle._proc.stdin.write(json.dumps(req, separators=(",", ":")) + "\n")
    oracle._proc.stdin.flush()
    resp = json.loads(oracle._proc.stdout.readline())
    if not resp.get("ok"):
        return None
    res = resp.get("result") or resp
    mod = res.get("module")
    if not isinstance(mod, dict):
        return None
    if row.get("helpers"):
        mod["helpers"] = list(row["helpers"])
    if row.get("memory_pages") is not None:
        mod["memory_pages"] = int(row["memory_pages"])

    distinct_outs: set[int] = set()
    for c in row["cases"]:
        r = mc.run(
            ir=mod,
            typed_args=c["args"],
            memory_hex=c.get("memory_hex"),
            fuel=100_000,
        )
        if not r.get("ok") or r.get("trapped"):
            return None
        got = (r.get("result_scalar") or {}).get("value")
        exp = c["expect"]["value"]
        if got != exp:
            return None
        distinct_outs.add(int(got))
    if len(distinct_outs) < 2:
        return None

    if check_helper_exec and row.get("helpers"):
        plain_cases = [
            {
                "args": [int(a["value"]) for a in c["args"]],
                "expect": int(c["expect"]["value"]),
                "memory_hex": c.get("memory_hex"),
            }
            for c in row["cases"]
        ]
        info = inspect_helper_execution(
            mc,
            mod,
            plain_cases,
            helper_func_index=0,
            fuel=100_000,
            check_output_sensitivity=True,
            require_orig_pass=True,
        )
        if info.get("execution_status") not in ("executed_all_cases", "executed_some_cases"):
            return None
        if info.get("output_sensitivity") != "output_sensitive":
            return None

    row["ids"] = ids
    row["ir_vocab_version"] = "v5"
    row["sig_id"] = canonical_sig_id(
        row["param_types"], row["result_type"], row["locals"], bool(row["has_memory"])
    )
    return row


def _gen_twopass(rng: random.Random, count: int) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    slice_names = [("arr", "n"), ("buf", "cnt"), ("vals", "sz"), ("data", "m"), ("nums", "k")]
    cmp_ops = [
        ("strictly above", ">", "i32_gt_s", lambda a, b: a > b),
        ("at least", ">=", "i32_ge_s", lambda a, b: a >= b),
        ("strictly below", "<", "i32_lt_s", lambda a, b: a < b),
        ("at most", "<=", "i32_le_s", lambda a, b: a <= b),
        ("different from", "!=", "i32_ne", lambda a, b: a != b),
    ]
    for idx in range(count * 2):
        if len(rows) >= count:
            break
        an, ln = rng.choice(slice_names)
        kind = idx % 4
        bias = rng.choice([c for c in range(-15, 29) if c not in BUILTIN_I32_CONSTS and c != 0])
        cphrase, csym, cop, cfn = rng.choice(cmp_ops)

        if kind == 0:
            # Two-pass count relative to integer mean + bias (trunc toward zero).
            prompt = (
                f"Read-only i32 array ({an}, {ln}): compute avg = sum({an})/{ln} (trunc0), "
                f"then tally items {cphrase} avg + ({bias}); 0 when {ln} <= 0."
            )
            i32_l, i64_l = extract_prompt_literals(prompt)
            if bias not in i32_l and _i32(bias) not in _TOKEN_CONST_MAP:
                continue
            bt = _const_tok(bias, i32_l)
            toks = [
                "local_get_1",
                "i32_const_0",
                "i32_le_s",
                "if_i32",
                "i32_const_0",
                "else",
                "zero_l2",
                "i32_const_0",
                "local_get_1",
                "for_lt_l2",
                "local_get_3",
                *_load_i32(0, 2),
                "i32_add",
                "local_set_3",
                "for_end",
                "local_get_3",
                "local_get_1",
                "i32_div_s",
                bt,
                "i32_add",
                "local_set_4",
                "i32_const_0",
                "local_get_1",
                "for_lt_l2",
                *_load_i32(0, 2),
                "local_get_4",
                cop,
                "if_void",
                "local_get_5",
                "i32_const_1",
                "i32_add",
                "local_set_5",
                "end",
                "for_end",
                "local_get_5",
                "end",
                "return",
            ]

            def _exp(vals: Sequence[int], _bias: int = bias, _cfn: Any = cfn) -> int:
                if not vals:
                    return 0
                thr = _i32(_tdiv(sum(_i32(v) for v in vals), len(vals)) + _bias)
                return sum(1 for v in vals if _cfn(_i32(v), thr))

            samples = [
                [rng.randint(-40, 60) for _ in range(rng.randint(3, 7))],
                [rng.randint(-20, 40) for _ in range(rng.randint(4, 6))],
                [],
                [rng.randint(-5, 30) for _ in range(2)],
            ]
            rows.append(
                {
                    "family": f"v95_twopass_mean_{idx}",
                    "source": "v95_ood_twopass",
                    "prompt": prompt,
                    "param_types": ["i32", "i32"],
                    "result_type": "i32",
                    "locals": ["i32", "i32", "i32", "i32"],  # 2=i,3=sum,4=thr,5=cnt
                    "has_memory": True,
                    "memory_pages": 1,
                    "i32_lits": i32_l,
                    "i64_lits": i64_l,
                    "tok_names": toks,
                    "cases": [
                        _typed_case([0, len(s)], _exp(s), memory_hex=_pack_i32(s)) for s in samples
                    ],
                }
            )
        elif kind == 1:
            # Two-pass sum of (x - base) relative to first-pass max.
            scale = rng.choice([2, 3, 4, 5, 6, 7])
            prompt = (
                f"Scan i32 slice ({an}, {ln}): find top = max({an}) in pass one, "
                f"then return sum((top - x) * {scale}) across all items (0 if empty)."
            )
            i32_l, i64_l = extract_prompt_literals(prompt)
            st = _const_tok(scale, i32_l)
            toks = [
                "local_get_1",
                "i32_const_0",
                "i32_le_s",
                "if_i32",
                "i32_const_0",
                "else",
                "local_get_0",
                "i32_load_0",
                "local_set_3",
                *_loop_0_to(
                    2,
                    ["local_get_1"],
                    [
                        *_load_i32(0, 2),
                        "local_set_4",
                        "local_get_4",
                        "local_get_3",
                        "i32_gt_s",
                        "if_void",
                        "local_get_4",
                        "local_set_3",
                        "end",
                    ],
                    init=1,
                ),
                "i32_const_0",
                "local_get_1",
                "for_lt_l2",
                "local_get_5",
                "local_get_3",
                *_load_i32(0, 2),
                "i32_sub",
                st,
                "i32_mul",
                "i32_add",
                "local_set_5",
                "for_end",
                "local_get_5",
                "end",
                "return",
            ]

            def _exp1(vals: Sequence[int], _scale: int = scale) -> int:
                if not vals:
                    return 0
                top = max(_i32(v) for v in vals)
                return _i32(sum(_i32(_i32(top - _i32(v)) * _scale) for v in vals))

            samples = [
                [rng.randint(-15, 30) for _ in range(rng.randint(3, 6))],
                [rng.randint(-25, 25) for _ in range(rng.randint(3, 5))],
                [],
                [rng.randint(1, 20), rng.randint(1, 20)],
            ]
            rows.append(
                {
                    "family": f"v95_twopass_maxdiff_{idx}",
                    "source": "v95_ood_twopass",
                    "prompt": prompt,
                    "param_types": ["i32", "i32"],
                    "result_type": "i32",
                    "locals": ["i32", "i32", "i32", "i32"],  # 2=i,3=top,4=v,5=acc
                    "has_memory": True,
                    "memory_pages": 1,
                    "i32_lits": i32_l,
                    "i64_lits": i64_l,
                    "tok_names": toks,
                    "cases": [
                        _typed_case([0, len(s)], _exp1(s), memory_hex=_pack_i32(s)) for s in samples
                    ],
                }
            )
        elif kind == 2:
            # Two-pass sum of elements meeting comparison vs first element + offset.
            prompt = (
                f"For read-only i32 buffer ({an}, {ln}): let ref = {an}[0] + ({bias}), "
                f"then sum every element {csym} ref (return 0 when {ln} <= 0)."
            )
            i32_l, i64_l = extract_prompt_literals(prompt)
            bt = _const_tok(bias, i32_l)
            toks = [
                "local_get_1",
                "i32_const_0",
                "i32_le_s",
                "if_i32",
                "i32_const_0",
                "else",
                "local_get_0",
                "i32_load_0",
                bt,
                "i32_add",
                "local_set_3",
                "i32_const_0",
                "local_get_1",
                "for_lt_l2",
                *_load_i32(0, 2),
                "local_set_4",
                "local_get_4",
                "local_get_3",
                cop,
                "if_void",
                "local_get_5",
                "local_get_4",
                "i32_add",
                "local_set_5",
                "end",
                "for_end",
                "local_get_5",
                "end",
                "return",
            ]

            def _exp2(vals: Sequence[int], _bias: int = bias, _cfn: Any = cfn) -> int:
                if not vals:
                    return 0
                ref = _i32(_i32(vals[0]) + _bias)
                return _i32(sum(_i32(v) for v in vals if _cfn(_i32(v), ref)))

            samples = [
                [rng.randint(-30, 50) for _ in range(rng.randint(4, 7))],
                [rng.randint(-15, 35) for _ in range(rng.randint(3, 6))],
                [],
                [rng.randint(-10, 40) for _ in range(3)],
            ]
            rows.append(
                {
                    "family": f"v95_twopass_anchor_{idx}",
                    "source": "v95_ood_twopass",
                    "prompt": prompt,
                    "param_types": ["i32", "i32"],
                    "result_type": "i32",
                    "locals": ["i32", "i32", "i32", "i32"],  # 2=i,3=ref,4=v,5=acc
                    "has_memory": True,
                    "memory_pages": 1,
                    "i32_lits": i32_l,
                    "i64_lits": i64_l,
                    "tok_names": toks,
                    "cases": [
                        _typed_case([0, len(s)], _exp2(s), memory_hex=_pack_i32(s)) for s in samples
                    ],
                }
            )
        else:
            # Two-pass min-pass count strictly > min + bias.
            prompt = (
                f"Given i32 span ({an}, {ln}): first locate low = min({an}), then count how many "
                f"entries are {cphrase} low + ({bias}); yield 0 for empty spans."
            )
            i32_l, i64_l = extract_prompt_literals(prompt)
            bt = _const_tok(bias, i32_l)
            toks = [
                "local_get_1",
                "i32_const_0",
                "i32_le_s",
                "if_i32",
                "i32_const_0",
                "else",
                "local_get_0",
                "i32_load_0",
                "local_set_3",
                *_loop_0_to(
                    2,
                    ["local_get_1"],
                    [
                        *_load_i32(0, 2),
                        "local_set_4",
                        "local_get_4",
                        "local_get_3",
                        "i32_lt_s",
                        "if_void",
                        "local_get_4",
                        "local_set_3",
                        "end",
                    ],
                    init=1,
                ),
                "local_get_3",
                bt,
                "i32_add",
                "local_set_3",
                "i32_const_0",
                "local_get_1",
                "for_lt_l2",
                *_load_i32(0, 2),
                "local_get_3",
                cop,
                "if_void",
                "local_get_5",
                "i32_const_1",
                "i32_add",
                "local_set_5",
                "end",
                "for_end",
                "local_get_5",
                "end",
                "return",
            ]

            def _exp3(vals: Sequence[int], _bias: int = bias, _cfn: Any = cfn) -> int:
                if not vals:
                    return 0
                thr = _i32(min(_i32(v) for v in vals) + _bias)
                return sum(1 for v in vals if _cfn(_i32(v), thr))

            samples = [
                [rng.randint(-30, 50) for _ in range(rng.randint(4, 7))],
                [rng.randint(-10, 40) for _ in range(rng.randint(3, 5))],
                [],
                [rng.randint(-20, 20) for _ in range(3)],
            ]
            rows.append(
                {
                    "family": f"v95_twopass_mincnt_{idx}",
                    "source": "v95_ood_twopass",
                    "prompt": prompt,
                    "param_types": ["i32", "i32"],
                    "result_type": "i32",
                    "locals": ["i32", "i32", "i32", "i32"],  # 2=i,3=low,4=v,5=cnt
                    "has_memory": True,
                    "memory_pages": 1,
                    "i32_lits": i32_l,
                    "i64_lits": i64_l,
                    "tok_names": toks,
                    "cases": [
                        _typed_case([0, len(s)], _exp3(s), memory_hex=_pack_i32(s)) for s in samples
                    ],
                }
            )
    return rows


def _gen_filter_cap(rng: random.Random, count: int) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for idx in range(count * 2):
        if len(rows) >= count:
            break
        kind = idx % 3
        if kind == 0:
            # Slice filter x >= thr, subtract offset, clamp to [0, cap], sum.
            off = rng.choice([c for c in range(1, 25) if c not in BUILTIN_I32_CONSTS])
            cap = rng.choice([c for c in range(12, 95) if c not in BUILTIN_I32_CONSTS and c != off])
            noun = rng.choice(["readings", "packets", "ledger", "events", "samples", "entries"])
            prompt = (
                f"Traverse {noun} (base, count) of i32: keep entries exceeding {off}, "
                f"clamp (entry - {off}) at ceiling {cap}, and accumulate the total."
            )
            i32_l, i64_l = extract_prompt_literals(prompt)
            ot, ct = _const_tok(off, i32_l), _const_tok(cap, i32_l)
            toks = [
                "i32_const_0",
                "local_get_1",
                "for_lt_l2",
                *_load_i32(0, 2),
                ot,
                "i32_sub",
                "local_set_4",
                "local_get_4",
                "i32_const_0",
                "i32_gt_s",
                "if_void",
                "local_get_3",
                ct,
                "local_get_4",
                "local_get_4",
                ct,
                "i32_gt_s",
                "select",
                "i32_add",
                "local_set_3",
                "end",
                "for_end",
                "local_get_3",
                "return",
            ]

            def _exp0(vals: Sequence[int], _off: int = off, _cap: int = cap) -> int:
                return _i32(sum(min(_i32(v - _off), _cap) for v in vals if v > _off))

            samples = [
                [rng.randint(-5, 130) for _ in range(rng.randint(4, 7))],
                [rng.randint(0, 100) for _ in range(rng.randint(3, 6))],
                [],
                [off - 2, off, off + 3, off + cap + 15],
            ]
            rows.append(
                {
                    "family": f"v95_etl_excess_cap_{idx}",
                    "source": "v95_ood_filter_cap",
                    "prompt": prompt,
                    "param_types": ["i32", "i32"],
                    "result_type": "i32",
                    "locals": ["i32", "i32", "i32"],  # 2=i,3=acc,4=d
                    "has_memory": True,
                    "memory_pages": 1,
                    "i32_lits": i32_l,
                    "i64_lits": i64_l,
                    "tok_names": toks,
                    "cases": [
                        _typed_case([0, len(s)], _exp0(s), memory_hex=_pack_i32(s)) for s in samples
                    ],
                }
            )
        elif kind == 1:
            # Bitmask-filtered slice scaled sum capped per row (ptr, len, cap).
            mask = rng.choice([3, 7, 15, 31])
            mult = rng.choice([3, 5, 7, 9, 11, 13])
            rem_t = rng.randint(0, min(mask, 2))
            noun = rng.choice(["records", "metrics", "batches", "items", "slots", "bins"])
            prompt = (
                f"Inspect i32 {noun} (base, count) with upper bound lim (arg 2): "
                f"where (item & {mask}) == {rem_t}, add min(item * {mult}, lim)."
            )
            i32_l, i64_l = extract_prompt_literals(prompt)
            mt, rt, mlt = (
                _const_tok(mask, i32_l),
                _const_tok(rem_t, i32_l),
                _const_tok(mult, i32_l),
            )
            toks = [
                "i32_const_0",
                "local_get_1",
                "for_lt_l3",
                *_load_i32(0, 3),
                "local_set_5",
                "local_get_5",
                mt,
                "i32_and",
                rt,
                "i32_eq",
                "if_void",
                "local_get_5",
                mlt,
                "i32_mul",
                "local_set_6",
                "local_get_4",
                "local_get_2",
                "local_get_6",
                "local_get_6",
                "local_get_2",
                "i32_gt_s",
                "select",
                "i32_add",
                "local_set_4",
                "end",
                "for_end",
                "local_get_4",
                "return",
            ]

            def _exp1(
                vals: Sequence[int],
                cap: int,
                _mask: int = mask,
                _rt: int = rem_t,
                _m: int = mult,
            ) -> int:
                return _i32(sum(min(_i32(v * _m), cap) for v in vals if (v & _mask) == _rt))

            cap_vals = [rng.randint(15, 80) for _ in range(4)]
            samples = [
                ([rng.randint(0, 40) for _ in range(6)], cap_vals[0]),
                ([rng.randint(-5, 30) for _ in range(5)], cap_vals[1]),
                ([], cap_vals[2]),
                ([i * mask + rem_t for i in range(4)], cap_vals[3]),
            ]
            rows.append(
                {
                    "family": f"v95_etl_mask_scale_{idx}",
                    "source": "v95_ood_filter_cap",
                    "prompt": prompt,
                    "param_types": ["i32", "i32", "i32"],
                    "result_type": "i32",
                    "locals": ["i32", "i32", "i32", "i32"],  # 3=i,4=acc,5=v,6=p
                    "has_memory": True,
                    "memory_pages": 1,
                    "i32_lits": i32_l,
                    "i64_lits": i64_l,
                    "tok_names": toks,
                    "cases": [
                        _typed_case([0, len(s), cv], _exp1(s, cv), memory_hex=_pack_i32(s))
                        for s, cv in samples
                    ],
                }
            )
        else:
            # Scalar tiered clamp: (qty - base) * rate / div clamped to [0, ceiling].
            div_k = rng.choice([10, 16, 20, 25, 50, 100])
            prompt = (
                f"Compute capped adjustment from i32 (qty, floor_v, pct, hi): "
                f"zero if qty <= floor_v; otherwise bound((qty - floor_v) * pct / {div_k}, 0, hi) trunc0."
            )
            i32_l, i64_l = extract_prompt_literals(prompt)
            dt = _const_tok(div_k, i32_l)
            toks = [
                "local_get_0",
                "local_get_1",
                "i32_le_s",
                "if_i32",
                "i32_const_0",
                "else",
                "local_get_0",
                "local_get_1",
                "i32_sub",
                "local_get_2",
                "i32_mul",
                dt,
                "i32_div_s",
                "local_set_4",
                "local_get_4",
                "i32_const_0",
                "i32_lt_s",
                "if_i32",
                "i32_const_0",
                "else",
                "local_get_3",
                "local_get_4",
                "local_get_4",
                "local_get_3",
                "i32_gt_s",
                "select",
                "end",
                "end",
                "return",
            ]

            def _exp2(qty: int, base: int, rate: int, ceil_v: int, _d: int = div_k) -> int:
                if qty <= base:
                    return 0
                raw = _tdiv(_i32(_i32(qty - base) * rate), _d)
                return max(0, min(raw, ceil_v))

            cs = [
                (
                    rng.randint(50, 400),
                    rng.randint(10, 80),
                    rng.randint(5, 30),
                    rng.randint(20, 90),
                ),
                (30, 50, 12, 40),
                (rng.randint(300, 900), 10, rng.randint(15, 40), rng.randint(15, 50)),
                (100, 100, 25, 60),
            ]
            rows.append(
                {
                    "family": f"v95_etl_scalar_clamp_{idx}",
                    "source": "v95_ood_filter_cap",
                    "prompt": prompt,
                    "param_types": ["i32", "i32", "i32", "i32"],
                    "result_type": "i32",
                    "locals": ["i32"],
                    "has_memory": False,
                    "memory_pages": None,
                    "i32_lits": i32_l,
                    "i64_lits": i64_l,
                    "tok_names": toks,
                    "cases": [_typed_case(list(a), _exp2(*a)) for a in cs],
                }
            )
    return rows


def _gen_policy(rng: random.Random, count: int) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for idx in range(count * 2):
        if len(rows) >= count:
            break
        kind = idx % 3
        if kind == 0:
            # Bitmask + additive budget gate.
            mask = rng.choice([3, 7, 15])
            want = rng.randint(0, min(mask, 2))
            prompt = (
                f"Policy check on i32 (cur, delta, budget, extra, bits): "
                f"yield 1 if (bits & {mask}) == {want} and cur + delta <= budget + extra, else 0."
            )
            i32_l, i64_l = extract_prompt_literals(prompt)
            mt, wt = _const_tok(mask, i32_l), _const_tok(want, i32_l)
            toks = [
                "local_get_4",
                mt,
                "i32_and",
                wt,
                "i32_ne",
                "if_i32",
                "i32_const_0",
                "else",
                "local_get_0",
                "local_get_1",
                "i32_add",
                "local_get_2",
                "local_get_3",
                "i32_add",
                "i32_le_s",
                "end",
                "return",
            ]

            def _exp0(
                cur: int, delta: int, bud: int, ext: int, bits: int, _m: int = mask, _w: int = want
            ) -> int:
                return 1 if (bits & _m) == _w and _i32(cur + delta) <= _i32(bud + ext) else 0

            cs = [
                (20, 15, 30, 10, want),
                (20, 15, 30, 10, (want + 1) & mask),
                (50, 15, 30, 10, want | 16),
                (10, 5, 10, 5, want | 32),
            ]
            rows.append(
                {
                    "family": f"v95_policy_gate_{idx}",
                    "source": "v95_ood_policy",
                    "prompt": prompt,
                    "param_types": ["i32", "i32", "i32", "i32", "i32"],
                    "result_type": "i32",
                    "locals": [],
                    "has_memory": False,
                    "memory_pages": None,
                    "i32_lits": i32_l,
                    "i64_lits": i64_l,
                    "tok_names": toks,
                    "cases": [_typed_case(list(a), _exp0(*a)) for a in cs],
                }
            )
        elif kind == 1:
            # 3-threshold scoring tier from linear risk score.
            w1 = rng.choice([2, 3, 4, 5])
            t1 = rng.randint(4, 9)
            t2 = t1 + rng.randint(5, 10)
            t3 = t2 + rng.randint(8, 15)
            prompt = (
                f"Risk tier for i32 (a, b): score = a * {w1} + b. "
                f"Return 3 if score >= {t3}, 2 if >= {t2}, 1 if >= {t1}, else 0."
            )
            i32_l, i64_l = extract_prompt_literals(prompt)
            w1t, t1t, t2t, t3t = (
                _const_tok(w1, i32_l),
                _const_tok(t1, i32_l),
                _const_tok(t2, i32_l),
                _const_tok(t3, i32_l),
            )
            toks = [
                "local_get_0",
                w1t,
                "i32_mul",
                "local_get_1",
                "i32_add",
                "local_set_2",
                "local_get_2",
                t3t,
                "i32_ge_s",
                "if_i32",
                "i32_const_3",
                "else",
                "local_get_2",
                t2t,
                "i32_ge_s",
                "if_i32",
                "i32_const_2",
                "else",
                "local_get_2",
                t1t,
                "i32_ge_s",
                "if_i32",
                "i32_const_1",
                "else",
                "i32_const_0",
                "end",
                "end",
                "end",
                "return",
            ]

            def _exp1(
                a: int, b: int, _w: int = w1, _t1: int = t1, _t2: int = t2, _t3: int = t3
            ) -> int:
                s = _i32(a * _w + b)
                return 3 if s >= _t3 else (2 if s >= _t2 else (1 if s >= _t1 else 0))

            cs = [(0, t1 - 1), (0, t1), (0, t2), (0, t3 + 2)]
            rows.append(
                {
                    "family": f"v95_policy_tier_{idx}",
                    "source": "v95_ood_policy",
                    "prompt": prompt,
                    "param_types": ["i32", "i32"],
                    "result_type": "i32",
                    "locals": ["i32"],
                    "has_memory": False,
                    "memory_pages": None,
                    "i32_lits": i32_l,
                    "i64_lits": i64_l,
                    "tok_names": toks,
                    "cases": [_typed_case(list(a), _exp1(*a)) for a in cs],
                }
            )
        else:
            # Clamped shift backoff + mask jitter.
            max_sh = rng.choice([3, 4, 5, 6, 7])
            jmask = rng.choice([7, 15, 31, 63])
            prompt = (
                f"Delay calculator for i32 (step, retry, ceil_ms, tag): "
                f"shift step left by clamp(retry, 0, {max_sh}), cap at ceil_ms, add (tag & {jmask})."
            )
            i32_l, i64_l = extract_prompt_literals(prompt)
            mst, jmt = _const_tok(max_sh, i32_l), _const_tok(jmask, i32_l)
            toks = [
                "local_get_1",
                "i32_const_0",
                "local_get_1",
                "i32_const_0",
                "i32_gt_s",
                "select",
                "local_set_4",
                mst,
                "local_get_4",
                "local_get_4",
                mst,
                "i32_gt_s",
                "select",
                "local_set_4",
                "local_get_0",
                "local_get_4",
                "i32_shl",
                "local_set_5",
                "local_get_2",
                "local_get_5",
                "local_get_5",
                "local_get_2",
                "i32_gt_s",
                "select",
                "local_get_3",
                jmt,
                "i32_and",
                "i32_add",
                "return",
            ]

            def _exp2(
                step: int, retry: int, ceil_ms: int, tag: int, _ms: int = max_sh, _jm: int = jmask
            ) -> int:
                sh = max(0, min(retry, _ms))
                return _i32(min(_i32(step << sh), ceil_ms) + (tag & _jm))

            cs = [
                (rng.randint(3, 12), 2, 120, rng.randint(0, 100)),
                (rng.randint(3, 12), max_sh + 3, 90, rng.randint(0, 100)),
                (rng.randint(3, 12), -2, 80, rng.randint(0, 100)),
                (rng.randint(2, 9), 1, 200, 0),
            ]
            rows.append(
                {
                    "family": f"v95_policy_backoff_{idx}",
                    "source": "v95_ood_policy",
                    "prompt": prompt,
                    "param_types": ["i32", "i32", "i32", "i32"],
                    "result_type": "i32",
                    "locals": ["i32", "i32"],
                    "has_memory": False,
                    "memory_pages": None,
                    "i32_lits": i32_l,
                    "i64_lits": i64_l,
                    "tok_names": toks,
                    "cases": [_typed_case(list(a), _exp2(*a)) for a in cs],
                }
            )
    return rows


def _gen_pair_run(rng: random.Random, count: int) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for idx in range(count * 2):
        if len(rows) >= count:
            break
        kind = idx % 4
        if kind == 0:
            # Adjacent-pair count with threshold delta.
            delta = rng.choice([c for c in range(1, 14) if c not in BUILTIN_I32_CONSTS])
            cmp_s, cop, cfn = rng.choice(
                [
                    (">", "i32_gt_s", lambda a, b: a > b),
                    ("<", "i32_lt_s", lambda a, b: a < b),
                ]
            )
            noun = rng.choice(["series", "trace", "stream", "log", "curve", "ticks"])
            prompt = (
                f"Scan i32 {noun} (base, count): tally steps i >= 1 where "
                f"{noun}[i] {cmp_s} {noun}[i-1] + {delta} (zero when count < 2)."
            )
            i32_l, i64_l = extract_prompt_literals(prompt)
            dt = _const_tok(delta, i32_l)
            toks = [
                "local_get_1",
                "i32_const_2",
                "i32_lt_s",
                "if_i32",
                "i32_const_0",
                "else",
                *_loop_0_to(
                    2,
                    ["local_get_1"],
                    [
                        *_load_i32(0, 2),
                        *_load_i32_offset(0, 2, -1),
                        dt,
                        "i32_add",
                        cop,
                        "if_void",
                        "local_get_3",
                        "i32_const_1",
                        "i32_add",
                        "local_set_3",
                        "end",
                    ],
                    init=1,
                ),
                "local_get_3",
                "end",
                "return",
            ]

            def _exp0(vals: Sequence[int], _d: int = delta, _cfn: Any = cfn) -> int:
                return sum(
                    1 for i in range(1, len(vals)) if _cfn(_i32(vals[i]), _i32(vals[i - 1] + _d))
                )

            samples = [
                [rng.randint(-10, 30) for _ in range(rng.randint(4, 7))],
                [rng.randint(-20, 20) for _ in range(rng.randint(4, 6))],
                [5],
                [],
            ]
            rows.append(
                {
                    "family": f"v95_adj_pair_{idx}",
                    "source": "v95_ood_pair_run",
                    "prompt": prompt,
                    "param_types": ["i32", "i32"],
                    "result_type": "i32",
                    "locals": ["i32", "i32"],
                    "has_memory": True,
                    "memory_pages": 1,
                    "i32_lits": i32_l,
                    "i64_lits": i64_l,
                    "tok_names": toks,
                    "cases": [
                        _typed_case([0, len(s)], _exp0(s), memory_hex=_pack_i32(s)) for s in samples
                    ],
                }
            )
        elif kind == 1:
            # 3-element window count (strict peaks or valleys with margin).
            margin = rng.choice([0, 1, 2, 3, 4])
            is_peak = bool(idx & 4)
            cmp_s = ">" if is_peak else "<"
            cop = "i32_gt_s" if is_peak else "i32_lt_s"
            op_rhs = "i32_add" if is_peak else "i32_sub"
            rhs_sym = "+" if is_peak else "-"
            noun = rng.choice(["wave", "signal", "series", "trace", "ticks", "samples"])
            prompt = (
                f"Check interior slots of i32 {noun} (base, count): tally i in [1, count-2] "
                f"with {noun}[i] {cmp_s} {noun}[i-1] {rhs_sym} {margin} and {noun}[i] {cmp_s} {noun}[i+1] {rhs_sym} {margin}."
            )
            i32_l, i64_l = extract_prompt_literals(prompt)
            mt = _const_tok(margin, i32_l)
            toks = [
                "local_get_1",
                "i32_const_3",
                "i32_lt_s",
                "if_i32",
                "i32_const_0",
                "else",
                "local_get_1",
                "i32_const_1",
                "i32_sub",
                "local_set_4",
                *_loop_0_to(
                    2,
                    ["local_get_4"],
                    [
                        *_load_i32(0, 2),
                        "local_set_5",
                        "local_get_5",
                        *_load_i32_offset(0, 2, -1),
                        mt,
                        op_rhs,
                        cop,
                        "if_void",
                        "local_get_5",
                        *_load_i32_offset(0, 2, 1),
                        mt,
                        op_rhs,
                        cop,
                        "if_void",
                        "local_get_3",
                        "i32_const_1",
                        "i32_add",
                        "local_set_3",
                        "end",
                        "end",
                    ],
                    init=1,
                ),
                "local_get_3",
                "end",
                "return",
            ]

            def _exp1(vals: Sequence[int], _m: int = margin, _pk: bool = is_peak) -> int:
                c = 0
                for i in range(1, len(vals) - 1):
                    if _pk:
                        if vals[i] > vals[i - 1] + _m and vals[i] > vals[i + 1] + _m:
                            c += 1
                    else:
                        if vals[i] < vals[i - 1] - _m and vals[i] < vals[i + 1] - _m:
                            c += 1
                return c

            samples = [
                [rng.randint(-12, 24) for _ in range(rng.randint(5, 8))],
                [rng.randint(-15, 20) for _ in range(rng.randint(4, 7))],
                [1, 2],
                [],
            ]
            rows.append(
                {
                    "family": f"v95_win3_{idx}",
                    "source": "v95_ood_pair_run",
                    "prompt": prompt,
                    "param_types": ["i32", "i32"],
                    "result_type": "i32",
                    "locals": ["i32", "i32", "i32", "i32"],  # 2=i,3=cnt,4=lim,5=cur
                    "has_memory": True,
                    "memory_pages": 1,
                    "i32_lits": i32_l,
                    "i64_lits": i64_l,
                    "tok_names": toks,
                    "cases": [
                        _typed_case([0, len(s)], _exp1(s), memory_hex=_pack_i32(s)) for s in samples
                    ],
                }
            )
        elif kind == 2:
            # Nested i<j pair count with sum/diff comparison against arg 2.
            use_sum = bool(idx & 4)
            noun = rng.choice(["table", "vector", "scores", "ledger", "values", "rows"])
            prompt = (
                f"Examine i32 {noun} (base, count) and goal g (arg 2): tally ordered pairs "
                f"(a, b), 0 <= a < b < count, where {noun}[a] {'+' if use_sum else '-'} {noun}[b] == g."
            )
            i32_l, i64_l = extract_prompt_literals(prompt)
            arith_op = "i32_add" if use_sum else "i32_sub"
            toks = [
                *_loop_0_to(
                    3,
                    ["local_get_1"],
                    [
                        *_load_i32(0, 3),
                        "local_set_6",
                        "local_get_3",
                        "i32_const_1",
                        "i32_add",
                        "local_set_4",
                        "block_void",
                        "loop_void",
                        "local_get_4",
                        "local_get_1",
                        "i32_ge_s",
                        "br_if_1",
                        "local_get_6",
                        *_load_i32(0, 4),
                        arith_op,
                        "local_get_2",
                        "i32_eq",
                        "if_void",
                        "local_get_5",
                        "i32_const_1",
                        "i32_add",
                        "local_set_5",
                        "end",
                        "local_get_4",
                        "i32_const_1",
                        "i32_add",
                        "local_set_4",
                        "i32_const_1",
                        "br_if_0",
                        "end",
                        "end",
                    ],
                ),
                "local_get_5",
                "return",
            ]

            def _exp2(vals: Sequence[int], t: int, _us: bool = use_sum) -> int:
                c = 0
                for i in range(len(vals)):
                    for j in range(i + 1, len(vals)):
                        lhs = _i32(vals[i] + vals[j]) if _us else _i32(vals[i] - vals[j])
                        if lhs == t:
                            c += 1
                return c

            s0 = [rng.randint(-5, 10) for _ in range(5)]
            t0 = (s0[0] + s0[2]) if use_sum else (s0[0] - s0[2])
            s1 = [rng.randint(-4, 8) for _ in range(6)]
            t1 = (s1[1] + s1[4]) if use_sum else (s1[1] - s1[4])
            samples = [(s0, t0), (s1, t1), ([1, 2, 3], 99), ([], 0)]
            rows.append(
                {
                    "family": f"v95_nested_pair_{idx}",
                    "source": "v95_ood_pair_run",
                    "prompt": prompt,
                    "param_types": ["i32", "i32", "i32"],
                    "result_type": "i32",
                    "locals": ["i32", "i32", "i32", "i32"],  # 3=i,4=j,5=cnt,6=vi
                    "has_memory": True,
                    "memory_pages": 1,
                    "i32_lits": i32_l,
                    "i64_lits": i64_l,
                    "tok_names": toks,
                    "cases": [
                        _typed_case([0, len(s), tv], _exp2(s, tv), memory_hex=_pack_i32(s))
                        for s, tv in samples
                    ],
                }
            )
        else:
            # Longest contiguous run of elements satisfying x >= thr or x < thr.
            thr = rng.choice([c for c in range(-10, 20) if c not in BUILTIN_I32_CONSTS])
            cmp_s, cop, cfn = rng.choice(
                [
                    (">=", "i32_ge_s", lambda a, b: a >= b),
                    ("<", "i32_lt_s", lambda a, b: a < b),
                ]
            )
            noun = rng.choice(["frames", "readings", "samples", "deltas", "ticks", "rows"])
            prompt = (
                f"Inspect consecutive i32 {noun} (base, count): return longest unbroken streak "
                f"where item {cmp_s} {thr}."
            )
            i32_l, i64_l = extract_prompt_literals(prompt)
            tt = _const_tok(thr, i32_l)
            toks = [
                "i32_const_0",
                "local_get_1",
                "for_lt_l2",
                *_load_i32(0, 2),
                tt,
                cop,
                "if_void",
                "local_get_3",
                "i32_const_1",
                "i32_add",
                "local_set_3",
                "local_get_3",
                "local_get_4",
                "i32_gt_s",
                "if_void",
                "local_get_3",
                "local_set_4",
                "end",
                "else",
                "i32_const_0",
                "local_set_3",
                "end",
                "for_end",
                "local_get_4",
                "return",
            ]

            def _exp3(vals: Sequence[int], _t: int = thr, _cfn: Any = cfn) -> int:
                cur = best = 0
                for v in vals:
                    if _cfn(_i32(v), _t):
                        cur += 1
                        if cur > best:
                            best = cur
                    else:
                        cur = 0
                return best

            samples = [
                [rng.randint(thr - 10, thr + 12) for _ in range(rng.randint(5, 8))],
                [rng.randint(thr - 12, thr + 8) for _ in range(rng.randint(4, 7))],
                [thr - 5, thr + 5, thr - 5],
                [],
            ]
            rows.append(
                {
                    "family": f"v95_run_len_{idx}",
                    "source": "v95_ood_pair_run",
                    "prompt": prompt,
                    "param_types": ["i32", "i32"],
                    "result_type": "i32",
                    "locals": ["i32", "i32", "i32"],  # 2=i,3=cur,4=best
                    "has_memory": True,
                    "memory_pages": 1,
                    "i32_lits": i32_l,
                    "i64_lits": i64_l,
                    "tok_names": toks,
                    "cases": [
                        _typed_case([0, len(s)], _exp3(s), memory_hex=_pack_i32(s)) for s in samples
                    ],
                }
            )
    return rows


def _gen_helper_call(rng: random.Random, count: int) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for idx in range(count * 2):
        if len(rows) >= count:
            break
        kind = idx % 2
        if kind == 0:
            # Pure helper0(val) -> i32 called over read-only i32 slice and summed.
            mul_k = rng.choice([2, 3, 5, 7, 9, 11])
            add_k = rng.choice([c for c in range(1, 20) if c not in BUILTIN_I32_CONSTS])
            h0 = {
                "sig": {"params": ["i32"], "results": ["i32"]},
                "locals": [],
                "body": [
                    {"op": "local_get", "index": 0},
                    {"op": "i32_const", "value": mul_k},
                    {"op": "i32_mul"},
                    {"op": "i32_const", "value": add_k},
                    {"op": "i32_add"},
                    {"op": "return"},
                ],
            }
            noun = rng.choice(["readings", "packets", "scores", "entries", "rows", "values"])
            prompt = (
                f"Map helper h0(v)->i32 (v*{mul_k}+{add_k}) over i32 {noun} (base, count) "
                f"and accumulate the total sum."
            )
            i32_l, i64_l = extract_prompt_literals(prompt)
            toks = [
                "i32_const_0",
                "local_get_1",
                "for_lt_l2",
                "local_get_3",
                *_load_i32(0, 2),
                "call_local_0",
                "i32_add",
                "local_set_3",
                "for_end",
                "local_get_3",
                "return",
            ]

            def _exp0(vals: Sequence[int], _mk: int = mul_k, _ak: int = add_k) -> int:
                return _i32(sum(_i32(_i32(v) * _mk + _ak) for v in vals))

            samples = [
                [rng.randint(-10, 20) for _ in range(rng.randint(3, 6))],
                [rng.randint(0, 15) for _ in range(rng.randint(2, 5))],
                [],
                [rng.randint(-5, 10)],
            ]
            rows.append(
                {
                    "family": f"v95_helper_mapsum_{idx}",
                    "source": "v95_ood_helper_call",
                    "prompt": prompt,
                    "param_types": ["i32", "i32"],
                    "result_type": "i32",
                    "locals": ["i32", "i32"],  # 2=i,3=acc
                    "has_memory": True,
                    "memory_pages": 1,
                    "helpers": [h0],
                    "i32_lits": i32_l,
                    "i64_lits": i64_l,
                    "tok_names": toks,
                    "cases": [
                        _typed_case([0, len(s)], _exp0(s), memory_hex=_pack_i32(s)) for s in samples
                    ],
                }
            )
        else:
            # Stage-conditioned read-only slice helper h0(ptr, len) -> i32 threshold,
            # caller invokes h0(ptr, len) and counts elements > threshold.
            div_k = rng.choice([2, 3, 4])
            h0 = {
                "sig": {"params": ["i32", "i32"], "results": ["i32"]},
                "locals": ["i32", "i32"],  # 2=i,3=sum
                "body": [
                    {"op": "local_get", "index": 1},
                    {"op": "i32_const", "value": 0},
                    {"op": "i32_le_s"},
                    {
                        "op": "if_else",
                        "result": "i32",
                        "then_body": [{"op": "i32_const", "value": 0}],
                        "else_body": [
                            {"op": "i32_const", "value": 0},
                            {"op": "local_set", "index": 2},
                            {
                                "op": "block",
                                "body": [
                                    {
                                        "op": "loop",
                                        "body": [
                                            {"op": "local_get", "index": 2},
                                            {"op": "local_get", "index": 1},
                                            {"op": "i32_ge_s"},
                                            {"op": "br_if", "depth": 1},
                                            {"op": "local_get", "index": 3},
                                            {"op": "local_get", "index": 0},
                                            {"op": "local_get", "index": 2},
                                            {"op": "i32_const", "value": 4},
                                            {"op": "i32_mul"},
                                            {"op": "i32_add"},
                                            {"op": "i32_load", "offset": 0},
                                            {"op": "i32_add"},
                                            {"op": "local_set", "index": 3},
                                            {"op": "local_get", "index": 2},
                                            {"op": "i32_const", "value": 1},
                                            {"op": "i32_add"},
                                            {"op": "local_set", "index": 2},
                                            {"op": "br", "depth": 0},
                                        ],
                                    }
                                ],
                            },
                            {"op": "local_get", "index": 3},
                            {"op": "local_get", "index": 1},
                            {"op": "i32_const", "value": div_k},
                            {"op": "i32_mul"},
                            {"op": "i32_div_s"},
                        ],
                    },
                    {"op": "return"},
                ],
            }
            cmp_s, cop, cfn = rng.choice(
                [
                    (">", "i32_gt_s", lambda a, b: a > b),
                    (">=", "i32_ge_s", lambda a, b: a >= b),
                ]
            )
            noun = rng.choice(["batches", "samples", "metrics", "entries", "values", "rows"])
            prompt = (
                f"For i32 {noun} (base, count), invoke helper h0(base, count)->i32 "
                f"(sum/(count*{div_k})) once to obtain cutoff and tally items {cmp_s} cutoff."
            )
            i32_l, i64_l = extract_prompt_literals(prompt)
            toks = [
                "local_get_0",
                "local_get_1",
                "call_local_0",
                "local_set_3",
                "i32_const_0",
                "local_get_1",
                "for_lt_l2",
                *_load_i32(0, 2),
                "local_get_3",
                cop,
                "if_void",
                "local_get_4",
                "i32_const_1",
                "i32_add",
                "local_set_4",
                "end",
                "for_end",
                "local_get_4",
                "return",
            ]

            def _exp1(vals: Sequence[int], _dk: int = div_k, _cfn: Any = cfn) -> int:
                if not vals:
                    return 0
                thr = _tdiv(sum(_i32(v) for v in vals), len(vals) * _dk)
                return sum(1 for v in vals if _cfn(_i32(v), thr))

            samples = [
                [rng.randint(-10, 40) for _ in range(rng.randint(4, 7))],
                [rng.randint(0, 30) for _ in range(rng.randint(3, 6))],
                [],
                [rng.randint(-20, 20) for _ in range(3)],
            ]
            rows.append(
                {
                    "family": f"v95_helper_thresh_{idx}",
                    "source": "v95_ood_helper_call",
                    "prompt": prompt,
                    "param_types": ["i32", "i32"],
                    "result_type": "i32",
                    "locals": ["i32", "i32", "i32"],  # 2=i,3=thr,4=cnt
                    "has_memory": True,
                    "memory_pages": 1,
                    "helpers": [h0],
                    "i32_lits": i32_l,
                    "i64_lits": i64_l,
                    "tok_names": toks,
                    "cases": [
                        _typed_case([0, len(s)], _exp1(s), memory_hex=_pack_i32(s)) for s in samples
                    ],
                }
            )
    return rows


def _load_forbidden(extra_val_jsonl: Path | None) -> tuple[set[str], set[tuple[str, ...]]]:
    prompts: set[str] = set()
    ngrams: set[tuple[str, ...]] = set()
    for rel in (
        "benchmarks/algo_bench_v1/suite.json",
        "benchmarks/real_world_bench_v1/suite.json",
        "benchmarks/real_world_bench_v2/suite.json",
        "benchmarks/research_v1/confirmation_v2_suite.json",
        "benchmarks/research_v1/confirmation_v3_suite.json",
    ):
        p = ROOT / rel
        if not p.exists():
            continue
        d = json.loads(p.read_text(encoding="utf-8"))
        for t in d.get("tasks", []):
            pr = _norm(str(t.get("prompt", "")))
            if pr:
                prompts.add(pr)
                ngrams |= _ngrams(pr)
    if extra_val_jsonl is not None and extra_val_jsonl.exists():
        with extra_val_jsonl.open("r", encoding="utf-8") as fh:
            for line in fh:
                if not line.strip():
                    continue
                row = json.loads(line)
                pr = _norm(str(row.get("prompt", "")))
                if pr:
                    prompts.add(pr)
                    ngrams |= _ngrams(pr)
    return prompts, ngrams


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--per-bucket", type=int, default=400)
    parser.add_argument("--seed", type=int, default=95)
    parser.add_argument("--val-jsonl", type=Path, default=None)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()

    t0 = time.perf_counter()
    rng = random.Random(args.seed)
    forb_prompts, forb_5grams = _load_forbidden(args.val_jsonl)

    raw_buckets = [
        ("v95_twopass", _gen_twopass(rng, args.per_bucket)),
        ("v95_filter_cap", _gen_filter_cap(rng, args.per_bucket)),
        ("v95_policy", _gen_policy(rng, args.per_bucket)),
        ("v95_pair_run", _gen_pair_run(rng, args.per_bucket)),
        ("v95_helper_call", _gen_helper_call(rng, args.per_bucket)),
    ]

    verified: list[dict[str, Any]] = []
    seen_prompts: set[str] = set()
    counts = Counter()
    skipped_leak = 0
    skipped_verify = 0

    with ManifoldClient() as mc, MaskOracle(mode="typed_wasm") as oracle:
        for bname, cands in raw_buckets:
            for row in cands:
                np = _norm(row["prompt"])
                if np in seen_prompts or np in forb_prompts or (_ngrams(np) & forb_5grams):
                    skipped_leak += 1
                    continue
                out_row = _decode_and_verify(
                    mc, oracle, row, check_helper_exec=(bname == "v95_helper_call")
                )
                if out_row is None:
                    skipped_verify += 1
                    continue
                seen_prompts.add(np)
                verified.append(out_row)
                counts[bname] += 1

    args.out.parent.mkdir(parents=True, exist_ok=True)
    with args.out.open("w", encoding="utf-8") as fh:
        for r in verified:
            fh.write(json.dumps(r, separators=(",", ":")) + "\n")
    dt = time.perf_counter() - t0
    print(
        f"Wrote {args.out}: {len(verified)} verified rows in {dt:.1f}s "
        f"(counts={dict(counts)}, skipped_leak={skipped_leak}, skipped_verify={skipped_verify})"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
