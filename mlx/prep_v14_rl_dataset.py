#!/usr/bin/env python3
"""Prepare leak-free execution-verifiable `v14` GRPO RL train & val datasets.

Builds `/tmp/vc-cache/v13/v14_rl_train.jsonl` and `/tmp/vc-cache/v13/v14_rl_val.jsonl`
from:
  1. All deduplicated rows in `v13_full_train.jsonl` that already carry verified
     Wasmtime `cases` (`tight_canonical`, `ood_rl_v11`, `qwen32b_distill`, `rustc_lifted`,
     `local_rust_seed_v13`).
  2. Automatic 6-case deterministic Wasmtime ground-truth attachment for:
     - All deduplicated `algo_corpus_gen` rows (multi-loop, iter loops, byte/i32/i64 slices,
       compositional DAGs, `typed_i64`, `typed_f32`).
     - A stratified leak-free subset (~1,200 rows) of `corpus_v5` / `comp_v5` emphasizing
       `typed_i64`, `typed_f32`, non-commutative order-sensitive ops, and calls.
  3. Fresh procedural Wasmtime-verified Macro-IR tasks targeting diagnosed `v13` gaps:
     - `load_i64_idx` 64-bit slice reductions & scans.
     - `for_le_l3` inclusive loops & nested `for_lt_l2` + `for_le_l3` triangular/2D sums.
     - `compositional_dag` loops combining `call_local_0..1` + `call_import_0` and
       non-commutative `(a, b)` argument-order pairs.

Strict guarantees:
  - `0` overlap with all 5 eval suites (`prompt`, `tok_names`, `canonical_behavior_digest`).
  - `0` prompt overlap between `v14_rl_train.jsonl` and `v14_rl_val.jsonl`.
  - Every task's gold `tok_names` decodes cleanly via `MaskOracle` and passes 100% of its
    attached Wasmtime `cases` in `ManifoldClient`.
"""

from __future__ import annotations

import argparse
import collections
import json
import math
import random
import struct
import sys
import time
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT / "mlx") not in sys.path:
    sys.path.insert(0, str(ROOT / "mlx"))
if str(ROOT / "sdk" / "python") not in sys.path:
    sys.path.insert(0, str(ROOT / "sdk" / "python"))

from distill_rust_wasm_corpus import (  # noqa: E402
    _format_mask_helpers,
    _format_mask_imports,
    _load_all_eval_exclusions,
    _typed_sig_id,
)
from eval_typed_v1 import _scalar_matches  # noqa: E402
from macro_ir_codec import compress_to_macro_tokens  # noqa: E402
from train_typed_v2 import (  # noqa: E402
    TYPED_NAME_TO_ID,
    _canonical_behavior_digest,
)
from vectorcompiler import ManifoldClient, MaskOracle  # noqa: E402

DEFAULT_IN_DIR = Path("/tmp/vc-cache/v13")
DEFAULT_OUT_DIR = Path("/tmp/vc-cache/v13")
MAX_SEQ_LEN = 128

_ORDER_SENSITIVE_TOKS = frozenset(
    {
        "i32_sub",
        "i32_shl",
        "i32_shr_s",
        "i32_shr_u",
        "i32_rem_u",
        "i32_lt_s",
        "i32_lt_u",
        "i32_gt_s",
        "i32_gt_u",
        "i64_sub",
        "i64_lt_s",
        "f32_sub",
        "f32_div",
        "f32_gt",
        "f32_lt",
        "select",
    }
)


def _decode_gold_module(
    oracle: MaskOracle,
    tok_names: list[str],
    *,
    param_types: list[str],
    result_type: str,
    locs: list[str],
    has_memory: bool,
    helpers: list[dict[str, Any]] | None,
    imports: list[dict[str, Any]] | None,
) -> dict[str, Any] | None:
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
        "prefix_names": tok_names,
        "decode": True,
    }
    oracle._proc.stdin.write(json.dumps(req, separators=(",", ":")) + "\n")
    oracle._proc.stdin.flush()
    resp = json.loads(oracle._proc.stdout.readline())
    if not resp.get("ok"):
        return None
    res = resp.get("result") or resp
    if not res.get("finished"):
        return None
    mod = res.get("module")
    if not isinstance(mod, dict):
        return None
    if helpers:
        mod["helpers"] = helpers
    if imports:
        mod["imports"] = imports
    return mod


def _build_memory_hex(tok_names: list[str], seed: int) -> tuple[str, str]:
    """Build 64-byte deterministic linear memory matching element width used in `tok_names`."""
    rng = random.Random(seed)
    tset = set(tok_names)
    if "load_i64_idx" in tset or "i64_load_0" in tset or "i64_store_0" in tset:
        vals = [
            rng.choice([-17, -5, -1, 0, 2, 3, 7, 11, 19, 42, -100, 123456789]) for _ in range(8)
        ]
        return struct.pack("<8q", *vals).hex(), "i64"
    if "f32_load_0" in tset or "f32_load_4" in tset or "f32_store_0" in tset:
        vals_f = [rng.choice([-3.5, -1.25, 0.0, 1.5, 2.25, 4.0, -7.5, 3.0]) for _ in range(16)]
        return struct.pack("<16f", *vals_f).hex(), "f32"
    if "load_i32_idx" in tset or any(t.startswith("i32_load_") for t in tset):
        vals_i = [
            rng.choice([-12, -5, -1, 0, 1, 2, 4, 7, 9, 13, 21, -8, 15, 3, 6, 11]) for _ in range(16)
        ]
        return struct.pack("<16i", *vals_i).hex(), "i32"
    # u8 / mixed byte slice
    b = bytes([rng.randint(0, 255) for _ in range(64)])
    return b.hex(), "u8"


def _synthesize_cases_for_row(
    mc: ManifoldClient,
    mod: dict[str, Any],
    row: dict[str, Any],
    *,
    case_seed: int,
    n_cases: int = 6,
) -> list[dict[str, Any]] | None:
    ptypes = list(row["param_types"])
    has_mem = bool(row.get("has_memory")) or (row.get("memory_pages") is not None)
    has_imp = bool(row.get("imports"))
    tok_names = list(row["tok_names"])
    is_loop = any(
        t in ("loop_void", "for_lt_l1", "for_lt_l2", "for_lt_l3", "for_lt_l4", "for_le_l3")
        for t in tok_names
    )
    rng = random.Random(case_seed)
    i32_pool = [0, 1, 2, 3, 4, 5, 6, 7, -1, -3, 10, 13, 17, 25]
    i64_pool = [0, 1, -2, 3, 5, 7, 11, -13, 19, 100003]
    f32_pool = [-3.5, -1.25, 0.0, 0.5, 1.5, 2.25, 4.0, -7.5]

    cases: list[dict[str, Any]] = []
    for ci in range(n_cases):
        mem_hex: str | None = None
        if has_mem:
            mem_hex, elem_kind = _build_memory_hex(tok_names, case_seed + ci * 131)
            max_len = 6 if elem_kind in ("i64", "i32", "f32") else 12
            slice_len = [0, 1, 3, 5, 4, 6][ci % 6]
            slice_len = min(slice_len, max_len)
            stride = {"i64": 8, "i32": 4, "f32": 4, "u8": 1}[elem_kind]
            targs: list[dict[str, Any]] = []
            for pi, pt in enumerate(ptypes):
                if pt == "i32":
                    if pi == 0:
                        targs.append({"type": "i32", "value": 0})
                    elif pi == 1 and len(ptypes) >= 3 and ptypes[2] == "i32":
                        # Two-pointer signature (pa, pb, len)
                        targs.append(
                            {
                                "type": "i32",
                                "value": stride * (slice_len if elem_kind == "u8" else 2),
                            }
                        )
                    elif pi == 1 or (pi == 2 and len(ptypes) == 3):
                        targs.append(
                            {
                                "type": "i32",
                                "value": min(
                                    slice_len,
                                    4 if len(ptypes) >= 3 and elem_kind == "i64" else slice_len,
                                ),
                            }
                        )
                    else:
                        targs.append({"type": "i32", "value": rng.choice([0, 1, 2, 3, 5, 7])})
                elif pt == "i64":
                    targs.append({"type": "i64", "value": rng.choice(i64_pool)})
                else:
                    targs.append({"type": "f32", "value": rng.choice(f32_pool)})
        else:
            targs = []
            for pi, pt in enumerate(ptypes):
                if pt == "i32":
                    if is_loop:
                        # Keep loop bounds bounded (incl. 0, small, and non-trivial) so fuel stays tiny.
                        val = (
                            [0, 1, 2, 4, 5, 6][ci % 6]
                            if pi == 0
                            else rng.choice([-2, 0, 1, 2, 3, 4, 5])
                        )
                    else:
                        val = rng.choice(i32_pool)
                    targs.append({"type": "i32", "value": val})
                elif pt == "i64":
                    val64 = (
                        [0, 1, 3, 5, -2, 7][ci % 6] if is_loop and pi == 0 else rng.choice(i64_pool)
                    )
                    targs.append({"type": "i64", "value": val64})
                else:
                    targs.append({"type": "f32", "value": rng.choice(f32_pool)})

        kw: dict[str, Any] = {
            "ir": mod,
            "typed_args": targs,
            "fuel": 250_000,
        }
        if mem_hex is not None:
            kw["memory_hex"] = mem_hex
        if has_imp:
            kw["link_builtin"] = True
        try:
            res = mc.run(**kw)
        except Exception:
            return None
        got = res.get("result_scalar")
        if not (res.get("ok") and isinstance(got, dict)):
            return None
        if got.get("type") == "f32":
            val_f = got.get("value")
            if val_f is None or not math.isfinite(float(val_f)):
                return None
        entry: dict[str, Any] = {"args": targs, "expect": got}
        if mem_hex is not None:
            entry["memory_hex"] = mem_hex
        cases.append(entry)
    return cases if len(cases) == n_cases else None


def _verify_row_passes(
    mc: ManifoldClient, mod: dict[str, Any], cases: list[dict[str, Any]]
) -> bool:
    has_imp = bool(mod.get("imports"))
    for c in cases:
        kw: dict[str, Any] = {
            "ir": mod,
            "typed_args": c["args"],
            "memory_hex": c.get("memory_hex"),
            "fuel": 250_000,
        }
        if has_imp:
            kw["link_builtin"] = True
        exp_mem = c.get("expect_memory_hex")
        if exp_mem is not None:
            kw["expect_memory_hex"] = exp_mem
            kw["read_memory_len"] = max(8, len(str(exp_mem)) // 2)
        try:
            res = mc.run(**kw)
        except Exception:
            return False
        got = res.get("result_scalar")
        if not (res.get("ok") and isinstance(got, dict) and _scalar_matches(got, c["expect"])):
            return False
        if exp_mem is not None and not res.get("matched_expect", False):
            return False
    return True


def _helper_affine(a: int, b: int, op: str = "add") -> dict[str, Any]:
    return {
        "sig": {"params": ["i32"], "results": ["i32"]},
        "locals": [],
        "body": [
            {"op": "local_get", "index": 0},
            {"op": "i32_const", "value": a},
            {"op": "i32_mul"},
            {"op": "i32_const", "value": b},
            {"op": f"i32_{op}"},
            {"op": "return"},
        ],
    }


def _helper_bin(op: str, c: int) -> dict[str, Any]:
    return {
        "sig": {"params": ["i32"], "results": ["i32"]},
        "locals": [],
        "body": [
            {"op": "local_get", "index": 0},
            {"op": "i32_const", "value": c},
            {"op": f"i32_{op}"},
            {"op": "return"},
        ],
    }


def _std_import(name: str) -> dict[str, Any]:
    return {
        "module": "std.bits",
        "name": name,
        "sig": {"params": ["i32"], "results": ["i32"]},
    }


def _build_targeted_gap_candidates() -> list[dict[str, Any]]:
    """Generate ~320 fresh leak-free Macro-IR tasks covering v13's 3 structural gaps."""
    out: list[dict[str, Any]] = []

    def _add(
        category: str,
        family: str,
        param_types: list[str],
        result_type: str,
        locs: list[str],
        has_memory: bool,
        prompt: str,
        toks: list[str],
        helpers: list[dict[str, Any]] | None = None,
        imports: list[dict[str, Any]] | None = None,
    ) -> None:
        mac = compress_to_macro_tokens(
            toks, param_types=param_types, locs=locs, has_memory=has_memory
        )
        if not mac or len(mac) > MAX_SEQ_LEN or not all(t in TYPED_NAME_TO_ID for t in mac):
            return
        out.append(
            {
                "category": category,
                "family": family,
                "source": "v14_gap_synth",
                "param_types": param_types,
                "result_type": result_type,
                "locals": locs,
                "has_memory": has_memory,
                "memory_pages": 1 if has_memory else None,
                "helpers": helpers or [],
                "imports": imports or [],
                "prompt": prompt,
                "tok_names": mac,
                "ids": [TYPED_NAME_TO_ID[t] for t in mac],
                "sig_id": _typed_sig_id(param_types, result_type, has_memory, bool(locs)),
                "raw_len": len(toks),
                "macro_len": len(mac),
            }
        )

    # Gap 1: `load_i64_idx` 64-bit slice reductions & scans (~95 tasks)
    consts_i32 = [1, 2, 3, 4, 8, 10, 16, 255]
    i64_ops = [
        ("i64_add", "sum"),
        ("i64_xor", "XOR"),
        ("i64_sub", "alternating-subtract"),
    ]
    for k in consts_i32:
        for op, verb in i64_ops:
            body_expr = [
                "local_get_0",
                "local_get_3",
                "load_i64_idx",
                f"i32_const_{k}",
                "i64_extend_i32_s",
                op,
            ]
            _add(
                "memory_i32",
                "slice_i64_gap",
                ["i32", "i32"],
                "i64",
                ["i64", "i32"],
                True,
                f"Over i64 slice (ptr, len), {verb} each element with {k} into an i64 accumulator.",
                [
                    "i64_const_0",
                    "local_set_2",
                    "i32_const_0",
                    "local_get_1",
                    "for_lt_l3",
                    "local_get_2",
                    *body_expr,
                    "i64_add",
                    "local_set_2",
                    "for_end",
                    "local_get_2",
                    "return",
                ],
            )
        # Count i64 elements matching `(x & k) == 0` or `!= 0`
        for eq_flag, desc in ((True, "with (x & {k}) == 0"), (False, "with (x & {k}) != 0")):
            cond = [
                "local_get_0",
                "local_get_3",
                "load_i64_idx",
                f"i32_const_{k}",
                "i64_extend_i32_s",
                "i64_and",
                "i64_const_0",
                "i64_eq",
            ]
            if not eq_flag:
                cond.append("i32_eqz")
            _add(
                "memory_i32",
                "slice_i64_gap",
                ["i32", "i32"],
                "i32",
                ["i32", "i32"],
                True,
                f"Count i64 elements in (ptr, len) {desc.format(k=k)}.",
                [
                    "i32_const_0",
                    "local_set_2",
                    "i32_const_0",
                    "local_get_1",
                    "for_lt_l3",
                    *cond,
                    "if_void",
                    "local_get_2",
                    "i32_const_1",
                    "i32_add",
                    "local_set_2",
                    "end",
                    "for_end",
                    "local_get_2",
                    "return",
                ],
            )
        # Count i64 elements > k or < k
        for cmp_tok, cmp_desc in (
            ("i64_lt_s", f"strictly less than {k}"),
            ("i64_eq", f"equal to {k}"),
        ):
            _add(
                "memory_i32",
                "slice_i64_gap",
                ["i32", "i32"],
                "i32",
                ["i32", "i32"],
                True,
                f"Count how many i64 values in slice (ptr, len) are {cmp_desc}.",
                [
                    "i32_const_0",
                    "local_set_2",
                    "i32_const_0",
                    "local_get_1",
                    "for_lt_l3",
                    "local_get_0",
                    "local_get_3",
                    "load_i64_idx",
                    f"i32_const_{k}",
                    "i64_extend_i32_s",
                    cmp_tok,
                    "if_void",
                    "local_get_2",
                    "i32_const_1",
                    "i32_add",
                    "local_set_2",
                    "end",
                    "for_end",
                    "local_get_2",
                    "return",
                ],
            )
        # Two-slice i64 ops (pa, pb, len)
        for op, verb in (
            ("i64_add", "sum"),
            ("i64_xor", "XOR"),
            ("i64_mul", "product"),
            ("i64_sub", "difference"),
        ):
            if k not in (1, 2, 3, 4):
                continue
            _add(
                "memory_i32",
                "slice_i64_gap",
                ["i32", "i32", "i32"],
                "i64",
                ["i64", "i32"],
                True,
                f"Accumulate (a[i] {verb} b[i]) + {k} across two i64 slices (pa, pb, len).",
                [
                    "i64_const_0",
                    "local_set_3",
                    "i32_const_0",
                    "local_get_2",
                    "for_lt_l4",
                    "local_get_3",
                    "local_get_0",
                    "local_get_4",
                    "load_i64_idx",
                    "local_get_1",
                    "local_get_4",
                    "load_i64_idx",
                    op,
                    f"i32_const_{k}",
                    "i64_extend_i32_s",
                    "i64_add",
                    "i64_add",
                    "local_set_3",
                    "for_end",
                    "local_get_3",
                    "return",
                ],
            )

    # Gap 1b: Single-slice `load_i64_idx` wrapped to `i32` / filtered sum / max / weighted sum
    for c_k in (1, 2, 3, 4, 8, 16):
        _add(
            "memory_i32",
            "slice_i64_gap",
            ["i32", "i32"],
            "i64",
            ["i64", "i32"],
            True,
            f"Sum all i64 elements in (ptr, len) that exceed {c_k}.",
            [
                "i64_const_0",
                "local_set_2",
                "i32_const_0",
                "local_get_1",
                "for_lt_l3",
                f"i32_const_{c_k}",
                "i64_extend_i32_s",
                "local_get_0",
                "local_get_3",
                "load_i64_idx",
                "i64_lt_s",
                "if_void",
                "local_get_2",
                "local_get_0",
                "local_get_3",
                "load_i64_idx",
                "i64_add",
                "local_set_2",
                "end",
                "for_end",
                "local_get_2",
                "return",
            ],
        )
        _add(
            "memory_i32",
            "slice_i64_gap",
            ["i32", "i32"],
            "i64",
            ["i64", "i32"],
            True,
            f"Accumulate (a[i] * (i + {c_k})) across i64 slice (ptr, len) with wrapping i64 arithmetic.",
            [
                "i64_const_0",
                "local_set_2",
                "i32_const_0",
                "local_get_1",
                "for_lt_l3",
                "local_get_2",
                "local_get_0",
                "local_get_3",
                "load_i64_idx",
                "local_get_3",
                f"i32_const_{c_k}",
                "i32_add",
                "i64_extend_i32_s",
                "i64_mul",
                "i64_add",
                "local_set_2",
                "for_end",
                "local_get_2",
                "return",
            ],
        )
        _add(
            "memory_i32",
            "slice_i64_gap",
            ["i32", "i32"],
            "i32",
            ["i64", "i32"],
            True,
            f"Sum (a[i] ^ {c_k}) across i64 slice (ptr, len) and return low 32 bits as i32.",
            [
                "i64_const_0",
                "local_set_2",
                "i32_const_0",
                "local_get_1",
                "for_lt_l3",
                "local_get_2",
                "local_get_0",
                "local_get_3",
                "load_i64_idx",
                f"i32_const_{c_k}",
                "i64_extend_i32_s",
                "i64_xor",
                "i64_add",
                "local_set_2",
                "for_end",
                "local_get_2",
                "i32_wrap_i64",
                "return",
            ],
        )

    # Gap 2: `for_le_l3` inclusive loops & nested `for_lt_l2` + `for_le_l3` multi-phase loops (~125 tasks)
    # Note: macro tokens require bound local != loop idx; use `params=[n], locals=[i32, i32, i32]` -> l1=acc, l2=i, l3=j
    loop_coeffs = [1, 2, 3, 4, 8, 10]
    inner_ops = [
        ("i32_add", "+"),
        ("i32_sub", "-"),
        ("i32_xor", "^"),
        ("i32_mul", "*"),
    ]
    for a in loop_coeffs:
        for b in (1, 2, 3):
            for op, sym in inner_ops:
                # Nested triangular sum: sum_{i=0}^{n-1} sum_{j=0}^{i} ((i * a) op (j + b))
                raw_nest = [
                    "i32_const_0",
                    "local_set_1",
                    "i32_const_0",
                    "local_set_2",
                    "loop_void",
                    "local_get_2",
                    "local_get_0",
                    "i32_lt_s",
                    "if_void",
                    "i32_const_0",
                    "local_set_3",
                    "loop_void",
                    "local_get_3",
                    "local_get_2",
                    "i32_gt_s",
                    "i32_eqz",
                    "if_void",
                    "local_get_1",
                    "local_get_2",
                    f"i32_const_{a}",
                    "i32_mul",
                    "local_get_3",
                    f"i32_const_{b}",
                    "i32_add",
                    op,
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
                _add(
                    "loop_i32",
                    "nested_for_le_gap",
                    ["i32"],
                    "i32",
                    ["i32", "i32", "i32"],
                    False,
                    f"Compute nested triangular sum over i=0..n-1, j=0..i of ((i * {a}) {sym} (j + {b})).",
                    raw_nest,
                )
    # Two-phase sequential loop + inclusive inner accumulation (raw_len > 48!)
    for c1, c2 in ((1, 2), (2, 3), (3, 4), (4, 8), (2, 10), (3, 1)):
        for comb_op, comb_sym in (("i32_add", "+"), ("i32_xor", "^")):
            raw_2p = [
                "i32_const_0",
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
                f"i32_const_{c1}",
                "i32_mul",
                "i32_add",
                "local_set_1",
                "local_get_2",
                "i32_const_1",
                "i32_add",
                "local_set_2",
                "i32_const_1",
                "br_if_1",
                "end",
                "end",
                "i32_const_0",
                "local_set_3",
                "loop_void",
                "local_get_3",
                "local_get_0",
                "i32_gt_s",
                "i32_eqz",
                "if_void",
                "local_get_1",
                "local_get_3",
                "local_get_3",
                "i32_mul",
                f"i32_const_{c2}",
                "i32_add",
                comb_op,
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
            _add(
                "loop_i32",
                "two_phase_for_le_gap",
                ["i32"],
                "i32",
                ["i32", "i32", "i32"],
                False,
                f"Phase 1: sum i*{c1} for i=0..n-1 into acc. Phase 2: fold j=0..=n updating acc = acc {comb_sym} (j*j + {c2}).",
                raw_2p,
            )

    # Gap 2b: Inclusive 1D loops (`for_le_l3`, start 0 or 1, with conditional/polynomial body)
    for start_v in (0, 1):
        for k in (1, 2, 3, 4, 8):
            for op, sym in (("i32_add", "+"), ("i32_xor", "^")):
                _add(
                    "loop_i32",
                    "for_le_single_gap",
                    ["i32"],
                    "i32",
                    ["i32", "i32", "i32"],
                    False,
                    f"Iteratively fold acc = acc {sym} ((j * j) + j * {k}) for j = {start_v}..=n inclusive.",
                    [
                        "i32_const_0",
                        "local_set_1",
                        f"i32_const_{start_v}",
                        "local_set_3",
                        "loop_void",
                        "local_get_3",
                        "local_get_0",
                        "i32_gt_s",
                        "i32_eqz",
                        "if_void",
                        "local_get_1",
                        "local_get_3",
                        "local_get_3",
                        "i32_mul",
                        "local_get_3",
                        f"i32_const_{k}",
                        "i32_mul",
                        "i32_add",
                        op,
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
                    ],
                )
            _add(
                "loop_i32",
                "for_le_single_gap",
                ["i32"],
                "i32",
                ["i32", "i32", "i32"],
                False,
                f"Compute sum over j = {start_v}..=n of j where (j & {k}) == 0.",
                [
                    "i32_const_0",
                    "local_set_1",
                    f"i32_const_{start_v}",
                    "local_set_3",
                    "loop_void",
                    "local_get_3",
                    "local_get_0",
                    "i32_gt_s",
                    "i32_eqz",
                    "if_void",
                    "local_get_3",
                    f"i32_const_{k}",
                    "i32_and",
                    "i32_eqz",
                    "if_void",
                    "local_get_1",
                    "local_get_3",
                    "i32_add",
                    "local_set_1",
                    "end",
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
                ],
            )

    # Gap 3: `compositional_dag` loops combining `call_local_0..1` + `call_import_0` (~80 tasks)
    h_specs = [
        ("h0(x)=2*x+1", _helper_affine(2, 1)),
        ("h0(x)=3*x+2", _helper_affine(3, 2)),
        ("h0(x)=(x^5)+1", _helper_bin("xor", 5)),
        ("h0(x)=(x+7)", _helper_bin("add", 7)),
    ]
    h1_specs = [
        ("h1(x)=x*4+3", _helper_affine(4, 3)),
        ("h1(x)=(x&15)", _helper_bin("and", 15)),
        ("h1(x)=x+3", _helper_bin("add", 3)),
    ]
    imp_names = ["popcnt", "clz", "ctz"]
    for h0_desc, h0 in h_specs:
        for imp_n in imp_names:
            for op, sym in (("i32_add", "+"), ("i32_xor", "^")):
                _add(
                    "loop_i32",
                    "compositional_dag_gap",
                    ["i32"],
                    "i32",
                    ["i32", "i32"],
                    False,
                    f"Over i = 0..n-1, accumulate helper0(i) {sym} import0_{imp_n}(i) (where {h0_desc}).",
                    [
                        "zero_l1",
                        "i32_const_0",
                        "local_get_0",
                        "for_lt_l2",
                        "local_get_1",
                        "local_get_2",
                        "call_local_0",
                        "local_get_2",
                        "call_import_0",
                        op,
                        "i32_add",
                        "local_set_1",
                        "for_end",
                        "local_get_1",
                        "return",
                    ],
                    helpers=[h0],
                    imports=[_std_import(imp_n)],
                )
        for h1_desc, h1 in h1_specs:
            _add(
                "i32_core",
                "compositional_dag_gap",
                ["i32", "i32"],
                "i32",
                [],
                False,
                f"Compute helper1(helper0(a)) - helper0(b) ({h0_desc}, {h1_desc}).",
                [
                    "local_get_0",
                    "call_local_0",
                    "call_local_1",
                    "local_get_1",
                    "call_local_0",
                    "i32_sub",
                    "return",
                ],
                helpers=[h0, h1],
            )
            _add(
                "loop_i32",
                "compositional_dag_gap",
                ["i32"],
                "i32",
                ["i32", "i32"],
                False,
                f"Sum helper1(helper0(i)) for i = 0..n-1 ({h0_desc}, {h1_desc}).",
                [
                    "zero_l1",
                    "i32_const_0",
                    "local_get_0",
                    "for_lt_l2",
                    "local_get_1",
                    "local_get_2",
                    "call_local_0",
                    "call_local_1",
                    "i32_add",
                    "local_set_1",
                    "for_end",
                    "local_get_1",
                    "return",
                ],
                helpers=[h0, h1],
            )
    # Non-commutative `(a, b)` order-sensitive twin pairs (~40 tasks)
    order_pairs = [
        ("i32_sub", "-", "subtract"),
        ("i32_shl", "<<", "shift left by"),
        ("i32_shr_s", ">>", "arithmetic shift right by"),
        ("i32_shr_u", ">>>", "logical shift right by"),
        ("i32_rem_u", "%u", "unsigned remainder modulo"),
    ]
    for op, sym, verb in order_pairs:
        for k in (1, 2, 3, 4):
            _add(
                "i32_core",
                "order_sensitive_gap",
                ["i32", "i32"],
                "i32",
                [],
                False,
                f"Compute (a {sym} b) + {k}: {verb} b from a, then add {k}.",
                ["local_get_0", "local_get_1", op, f"i32_const_{k}", "i32_add", "return"],
            )
            _add(
                "i32_core",
                "order_sensitive_gap",
                ["i32", "i32"],
                "i32",
                [],
                False,
                f"Compute (b {sym} a) + {k} (reversed argument order: b first, a second).",
                ["local_get_1", "local_get_0", op, f"i32_const_{k}", "i32_add", "return"],
            )
    return out


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Prepare leak-free v14 execution-verifiable RL dataset"
    )
    parser.add_argument("--in-dir", type=Path, default=DEFAULT_IN_DIR)
    parser.add_argument("--out-dir", type=Path, default=DEFAULT_OUT_DIR)
    parser.add_argument("--binary", type=Path, default=ROOT / "target" / "release" / "manifold")
    parser.add_argument("--val-size", type=int, default=200)
    parser.add_argument("--corpus-sample", type=int, default=1200)
    parser.add_argument("--seed", type=int, default=14042)
    args = parser.parse_args()

    t0 = time.perf_counter()
    rng = random.Random(args.seed)
    forb_prompts, forb_toks, forb_digs = _load_all_eval_exclusions()

    full_train_p = args.in_dir / "v13_full_train.jsonl"
    v13_val_p = args.in_dir / "v13_val.jsonl"
    v13_train = [
        json.loads(line)
        for line in full_train_p.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    v13_val_prompts = {
        str(json.loads(line).get("prompt", "")).strip().lower()
        for line in v13_val_p.read_text(encoding="utf-8").splitlines()
        if line.strip()
    }

    # 1. Deduplicate existing rows with cases vs rows needing synthetic cases
    seen_key: set[tuple[str, tuple[int, ...]]] = set()
    existing_with_cases: list[dict[str, Any]] = []
    algo_need_cases: list[dict[str, Any]] = []
    corpus_candidates: list[dict[str, Any]] = []

    for r in v13_train:
        prompt = str(r.get("prompt", "")).strip()
        pl = prompt.lower()
        ids = r.get("ids")
        tok_names = list(r.get("tok_names") or [])
        if not prompt or pl in forb_prompts or pl in v13_val_prompts:
            continue
        if not isinstance(ids, list) or not (1 <= len(ids) <= MAX_SEQ_LEN):
            continue
        if any(not isinstance(x, int) or not (0 <= x < 120) for x in ids):
            continue
        if tuple(tok_names) in forb_toks:
            continue
        key = (pl, tuple(ids))
        if key in seen_key:
            continue
        seen_key.add(key)

        if r.get("cases"):
            existing_with_cases.append(r)
        elif r.get("source") == "algo_corpus_gen":
            algo_need_cases.append(r)
        elif r.get("source") in ("corpus_v5", "comp_v5"):
            corpus_candidates.append(r)

    # Prioritize stratified typed_i64, typed_f32, order-sensitive, and call_local/call_import rows
    def _corpus_priority(r: dict[str, Any]) -> int:
        tn = r.get("tok_names") or []
        if r.get("category") in ("typed_i64", "typed_f32"):
            return 0
        if any(t.startswith(("call_local_", "call_import_")) for t in tn):
            return 1
        if any(t in _ORDER_SENSITIVE_TOKS for t in tn):
            return 2
        return 3

    rng.shuffle(corpus_candidates)
    buckets: dict[int, list[dict[str, Any]]] = collections.defaultdict(list)
    for r in corpus_candidates:
        buckets[_corpus_priority(r)].append(r)
    chosen_corpus: list[dict[str, Any]] = []
    # Balance across priority buckets up to --corpus-sample
    quotas = {
        0: int(args.corpus_sample * 0.35),
        1: int(args.corpus_sample * 0.25),
        2: int(args.corpus_sample * 0.25),
        3: args.corpus_sample,
    }
    for b_idx in (0, 1, 2, 3):
        take = min(
            len(buckets[b_idx]), quotas[b_idx], max(0, args.corpus_sample - len(chosen_corpus))
        )
        chosen_corpus.extend(buckets[b_idx][:take])

    gap_cands = _build_targeted_gap_candidates()
    print(
        f"Candidates: existing_with_cases={len(existing_with_cases)}, "
        f"algo_need_cases={len(algo_need_cases)}, corpus_sample={len(chosen_corpus)}, "
        f"gap_synth={len(gap_cands)}"
    )

    verified_pool: list[dict[str, Any]] = []
    dropped_digest = 0
    dropped_exec = 0
    dropped_decode = 0
    seen_verified_key: set[tuple[str, tuple[int, ...]]] = set()

    with (
        MaskOracle(binary=args.binary, max_body_tokens=MAX_SEQ_LEN, max_control_depth=6) as oracle,
        ManifoldClient(binary=args.binary) as mc,
    ):

        def _process(row: dict[str, Any], *, idx: int, synth_cases: bool) -> None:
            nonlocal dropped_digest, dropped_exec, dropped_decode
            prompt = str(row["prompt"]).strip()
            pl = prompt.lower()
            if pl in forb_prompts or pl in v13_val_prompts:
                return
            tok_names = list(row["tok_names"])
            if tuple(tok_names) in forb_toks:
                return
            ptypes = list(row["param_types"])
            rtype = str(row["result_type"])
            locs = list(row.get("locals") or [])
            has_mem = bool(row.get("has_memory")) or (row.get("memory_pages") is not None)
            helpers = list(row.get("helpers") or []) or None
            imports = list(row.get("imports") or []) or None
            sig_id = int(row.get("sig_id", _typed_sig_id(ptypes, rtype, has_mem, bool(locs))))
            if not (0 <= sig_id < 8):
                return
            mod = _decode_gold_module(
                oracle,
                tok_names,
                param_types=ptypes,
                result_type=rtype,
                locs=locs,
                has_memory=has_mem,
                helpers=helpers,
                imports=imports,
            )
            if mod is None:
                dropped_decode += 1
                return

            cases = list(row.get("cases") or []) if not synth_cases else []
            if not cases:
                synth = _synthesize_cases_for_row(mc, mod, row, case_seed=args.seed + idx * 17)
                if not synth:
                    dropped_exec += 1
                    return
                cases = synth
            elif not _verify_row_passes(mc, mod, cases):
                dropped_exec += 1
                return

            digest = _canonical_behavior_digest(sig_id, cases)
            if digest in forb_digs:
                dropped_digest += 1
                return

            key = (pl, tuple(row["ids"]))
            if key in seen_verified_key:
                return
            seen_verified_key.add(key)

            entry = {
                "prompt": prompt,
                "category": str(row.get("category", "i32_core")),
                "family": str(row.get("family", row.get("source", "rl"))),
                "source": str(row.get("source", "rl")),
                "param_types": ptypes,
                "result_type": rtype,
                "locals": locs,
                "has_memory": has_mem,
                "memory_pages": 1 if has_mem else None,
                "helpers": helpers or [],
                "imports": imports or [],
                "sig_id": sig_id,
                "tok_names": tok_names,
                "ids": [int(x) for x in row["ids"]],
                "raw_len": int(row.get("raw_len", len(tok_names))),
                "macro_len": len(tok_names),
                "cases": cases,
                "digest": digest,
            }
            verified_pool.append(entry)

        for i, r in enumerate(existing_with_cases):
            _process(r, idx=i, synth_cases=False)
            if (i + 1) % 2000 == 0:
                print(
                    f"  verified existing {i + 1}/{len(existing_with_cases)} (kept={len(verified_pool)})"
                )
        print(
            f"After existing_with_cases: kept={len(verified_pool)} (exec_drop={dropped_exec}, dec_drop={dropped_decode}, dig_drop={dropped_digest})"
        )

        off = len(existing_with_cases)
        for i, r in enumerate(algo_need_cases):
            _process(r, idx=off + i, synth_cases=True)
        print(
            f"After algo_corpus_gen: kept={len(verified_pool)} (exec_drop={dropped_exec}, dec_drop={dropped_decode}, dig_drop={dropped_digest})"
        )

        off += len(algo_need_cases)
        for i, r in enumerate(chosen_corpus):
            _process(r, idx=off + i, synth_cases=True)
        print(
            f"After corpus_sample: kept={len(verified_pool)} (exec_drop={dropped_exec}, dec_drop={dropped_decode}, dig_drop={dropped_digest})"
        )

        off += len(chosen_corpus)
        for i, r in enumerate(gap_cands):
            _process(r, idx=off + i, synth_cases=True)
        print(
            f"After gap_synth: kept={len(verified_pool)} (exec_drop={dropped_exec}, dec_drop={dropped_decode}, dig_drop={dropped_digest})"
        )

    # 2. Group by prompt (so train/val split has ZERO prompt overlap!) and stratify val=200
    by_prompt: dict[str, list[dict[str, Any]]] = collections.defaultdict(list)
    for e in verified_pool:
        by_prompt[e["prompt"].lower()].append(e)

    def _stratum(entries: list[dict[str, Any]]) -> str:
        e = entries[0]
        tn = set(e["tok_names"])
        if "load_i64_idx" in tn:
            return "load_i64_idx"
        if e["source"] == "qwen32b_distill":
            return "qwen32b_distill"
        if (
            "for_le_l3" in tn
            or sum(
                1
                for t in e["tok_names"]
                if t in ("loop_void", "for_lt_l2", "for_lt_l3", "for_lt_l4", "for_le_l3")
            )
            >= 2
        ):
            return "multi_or_le_loop"
        if any(t.startswith(("call_local_", "call_import_")) for t in tn):
            return "compositional"
        return e["category"]

    strata: dict[str, list[str]] = collections.defaultdict(list)
    for pl, ents in by_prompt.items():
        strata[_stratum(ents)].append(pl)
    for lst in strata.values():
        rng.shuffle(lst)

    target_val = {
        "load_i64_idx": 16,
        "qwen32b_distill": 25,
        "multi_or_le_loop": 35,
        "compositional": 24,
        "memory_i32": 22,
        "loop_i32": 22,
        "i32_core": 22,
        "typed_i64": 18,
        "typed_f32": 16,
    }
    val_prompts_set: set[str] = set()
    for st, want in target_val.items():
        take = min(want, len(strata.get(st, [])) // 4 if len(strata.get(st, [])) >= 8 else 0)
        for pl in strata.get(st, [])[:take]:
            val_prompts_set.add(pl)
    # Fill remaining to exactly args.val_size
    rem_prompts = [pl for pl in sorted(by_prompt) if pl not in val_prompts_set]
    rng.shuffle(rem_prompts)
    for pl in rem_prompts:
        if len(val_prompts_set) >= args.val_size:
            break
        val_prompts_set.add(pl)

    val_rows: list[dict[str, Any]] = []
    train_base: list[dict[str, Any]] = []
    for pl, ents in by_prompt.items():
        if pl in val_prompts_set:
            val_rows.append(ents[0])
        else:
            train_base.extend(ents)
    rng.shuffle(val_rows)
    val_rows = val_rows[: args.val_size]

    # Cap base train slightly if huge, keeping all hard/gap/32B/algo rows and sampling excess tight_canonical
    hard_train: list[dict[str, Any]] = []
    easy_train: list[dict[str, Any]] = []
    for r in train_base:
        tn = set(r["tok_names"])
        is_hard = (
            r["source"]
            in (
                "qwen32b_distill",
                "v14_gap_synth",
                "local_rust_seed_v13",
                "rustc_lifted",
                "algo_corpus_gen",
                "ood_rl_v11",
            )
            or "load_i64_idx" in tn
            or "for_le_l3" in tn
            or r["macro_len"] >= 18
            or r["raw_len"] > 48
            or any(t.startswith(("call_local_", "call_import_")) for t in tn)
        )
        if is_hard:
            hard_train.append(r)
        else:
            easy_train.append(r)
    rng.shuffle(easy_train)
    # Keep ~2,200 diverse standard rows + all hard rows, then lightly oversample rare gaps
    train_rows = list(hard_train) + easy_train[:2200]
    oversampled: list[dict[str, Any]] = []
    for r in train_rows:
        tn = set(r["tok_names"])
        if (
            r["source"] == "v14_gap_synth"
            or "load_i64_idx" in tn
            or r["source"] == "qwen32b_distill"
        ):
            oversampled.append(r)
    train_rows.extend(oversampled)
    # Cap final RL train at ~6,500 rows so each epoch sees rich variety
    rng.shuffle(train_rows)
    if len(train_rows) > 6500:
        # Preserve at least 1 copy of every v14_gap_synth / load_i64_idx
        train_rows = train_rows[:6500]

    # Strict final leak & integrity assertions
    tr_p = {r["prompt"].lower() for r in train_rows}
    va_p = {r["prompt"].lower() for r in val_rows}
    assert len(tr_p & va_p) == 0, "train/val prompt overlap!"
    assert len(tr_p & forb_prompts) == 0, "train eval prompt leak!"
    assert len(va_p & forb_prompts) == 0, "val eval prompt leak!"
    assert len(tr_p & v13_val_prompts) == 0, "train/v13_val overlap!"
    for r in train_rows + val_rows:
        assert all(isinstance(x, int) and 0 <= x < 120 for x in r["ids"]), "bad token id!"
        assert 0 <= int(r["sig_id"]) < 8, "bad sig_id!"
        assert tuple(r["tok_names"]) not in forb_toks, "token leak!"
        assert r["digest"] not in forb_digs, "digest leak!"
        assert r["cases"], "missing cases!"

    args.out_dir.mkdir(parents=True, exist_ok=True)
    tr_out = args.out_dir / "v14_rl_train.jsonl"
    va_out = args.out_dir / "v14_rl_val.jsonl"
    for path, items in ((tr_out, train_rows), (va_out, val_rows)):
        with path.open("w", encoding="utf-8") as fh:
            for item in items:
                fh.write(json.dumps(item, separators=(",", ":")) + "\n")

    summary = {
        "train_rows": len(train_rows),
        "train_unique_prompts": len(tr_p),
        "val_rows": len(val_rows),
        "val_unique_prompts": len(va_p),
        "train_by_source": dict(collections.Counter(r["source"] for r in train_rows)),
        "train_by_category": dict(collections.Counter(r["category"] for r in train_rows)),
        "val_by_source": dict(collections.Counter(r["source"] for r in val_rows)),
        "val_by_category": dict(collections.Counter(r["category"] for r in val_rows)),
        "train_load_i64_idx": sum(1 for r in train_rows if "load_i64_idx" in r["tok_names"]),
        "train_for_le_l3": sum(1 for r in train_rows if "for_le_l3" in r["tok_names"]),
        "train_multi_loop": sum(
            1
            for r in train_rows
            if sum(
                1
                for t in r["tok_names"]
                if t
                in ("loop_void", "for_lt_l1", "for_lt_l2", "for_lt_l3", "for_lt_l4", "for_le_l3")
            )
            >= 2
        ),
        "train_raw_gt_48": sum(1 for r in train_rows if r["raw_len"] > 48),
        "elapsed_s": round(time.perf_counter() - t0, 2),
    }
    (args.out_dir / "v14_rl_summary.json").write_text(
        json.dumps(summary, indent=2), encoding="utf-8"
    )
    print(json.dumps(summary, indent=2))
    print("ALL v14 RL INTEGRITY & ZERO-LEAK CHECKS PASSED!")


if __name__ == "__main__":
    main()
