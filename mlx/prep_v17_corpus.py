#!/usr/bin/env python3
"""Prepare surgical `v17` SFT corpus & template RL bank on top of verified `v16`.

Targets the exact remaining `v16` bottlenecks across all 5 internal suites + general OOD transfer
(with strict 0-overlap against ALL 6 eval suites including sealed `ExternalTransfer_40`):
  1. `f32_i64_comp_helpers`: unary/binary `f32` and `i64` local-helper compositions (closes `Comp_20` `typed_f32` 0/2).
  2. `byte_slice_read_mutate_rich`: rich `u8` byte-slice reads & in-place mutations (closes `Slice_16` read/mutate & slice OOD).
  3. `bit_hacks_and_mask_math`: Hacker's Delight bitwise idioms, rotations, bitfields, branchless math & `i64` masks.
  4. `multi_phase_and_2d_long`: deep `raw_len > 48` 2-pass scalar/slice algorithms + 2D rect/triangular nested loops.
  5. `i32_i64_slice_scan_and_search`: rich `i32`/`i64` slice reductions, argmax/argmin, search, adjacent pairs & mutations.
"""

from __future__ import annotations

import argparse
import collections
import json
import random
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
    _emit_i32_const,
    _load_all_eval_exclusions,
    _typed_sig_id,
)
from macro_ir_codec import compress_to_macro_tokens  # noqa: E402
from prep_v15_corpus import _decode_mod, _verify_passes  # noqa: E402
from prep_v16_corpus import _audit_v16_splits, _make_cases_v16  # noqa: E402
from train_typed_v2 import TYPED_NAME_TO_ID, _canonical_behavior_digest  # noqa: E402
from vectorcompiler import ManifoldClient, MaskOracle  # noqa: E402

DEFAULT_V16_DIR = Path("/tmp/vc-cache/v16")
DEFAULT_OUT_DIR = Path("/tmp/vc-cache/v17")
MAX_SEQ_LEN = 128

_BASE_CONSTS: tuple[tuple[int, str], ...] = (
    (255, "i32_const_255"),
    (16, "i32_const_16"),
    (10, "i32_const_10"),
    (8, "i32_const_8"),
    (4, "i32_const_4"),
    (3, "i32_const_3"),
    (2, "i32_const_2"),
    (1, "i32_const_1"),
    (0, "i32_const_0"),
    (-1, "i32_const_-1"),
)


def _i32c(val: int) -> list[str]:
    """Emit any small i32 constant using the canonical 120-token vocabulary."""
    buf: list[str] = []
    if _emit_i32_const(val, buf):
        return buf
    if val < 0:
        return ["i32_const_0", *_i32c(-val), "i32_sub"]
    # Exact decomposition via shifts / base-16 + remainder
    if val <= 255:
        hi, lo = divmod(val, 16)
        out = [*_i32c(hi), "i32_const_4", "i32_shl"]
        if lo:
            out.extend([*_i32c(lo), "i32_add"])
        return out
    hi, lo = divmod(val, 256)
    out = [*_i32c(hi), "i32_const_8", "i32_shl"]
    if lo:
        out.extend([*_i32c(lo), "i32_add"])
    return out


def _f32_helper(params: list[str], body: list[dict[str, Any]]) -> dict[str, Any]:
    return {"sig": {"params": params, "results": ["f32"]}, "locals": [], "body": body}


def _i64_helper(params: list[str], body: list[dict[str, Any]]) -> dict[str, Any]:
    return {"sig": {"params": params, "results": ["i64"]}, "locals": [], "body": body}


def _generate_v17_candidates(seed: int) -> list[dict[str, Any]]:
    rng = random.Random(seed)
    cands: list[dict[str, Any]] = []
    seen_p: set[str] = set()

    def _add(
        category: str,
        family: str,
        ptypes: list[str],
        rtype: str,
        locs: list[str],
        has_memory: bool,
        prompt: str,
        toks: list[str],
        *,
        helpers: list[dict[str, Any]] | None = None,
        imports: list[dict[str, Any]] | None = None,
        two_ptr: bool = False,
        arg1_is_len: bool = False,
    ) -> None:
        pl = prompt.strip().lower()
        if pl in seen_p:
            return
        mac = compress_to_macro_tokens(toks, param_types=ptypes, locs=locs, has_memory=has_memory)
        if not mac or len(mac) > MAX_SEQ_LEN or not all(t in TYPED_NAME_TO_ID for t in mac):
            return
        seen_p.add(pl)
        cands.append(
            {
                "category": category,
                "family": family,
                "source": "v17_clean_synth",
                "param_types": ptypes,
                "result_type": rtype,
                "locals": locs,
                "has_memory": has_memory,
                "memory_pages": 1 if has_memory else None,
                "helpers": helpers or [],
                "imports": imports or [],
                "sig_id": _typed_sig_id(ptypes, rtype, has_memory, bool(locs)),
                "prompt": prompt.strip(),
                "tok_names": mac,
                "ids": [TYPED_NAME_TO_ID[t] for t in mac],
                "raw_len": len(toks),
                "macro_len": len(mac),
                "two_ptr": two_ptr,
                "arg1_is_len": arg1_is_len,
            }
        )

    # ==================================================================
    # Family 1: `f32_i64_comp_helpers` (closes Comp_20 `typed_f32` 0/2 + strengthens i64/f32 helpers)
    # ==================================================================
    f32_u_helpers: list[tuple[str, dict[str, Any]]] = [
        (
            "square",
            _f32_helper(
                ["f32"],
                [
                    {"op": "local_get", "index": 0},
                    {"op": "local_get", "index": 0},
                    {"op": "f32_mul"},
                    {"op": "return"},
                ],
            ),
        ),
        (
            "abs_plus_one",
            _f32_helper(
                ["f32"],
                [
                    {"op": "local_get", "index": 0},
                    {"op": "f32_abs"},
                    {"op": "f32_const", "value": 1.0},
                    {"op": "f32_add"},
                    {"op": "return"},
                ],
            ),
        ),
        (
            "double",
            _f32_helper(
                ["f32"],
                [
                    {"op": "local_get", "index": 0},
                    {"op": "local_get", "index": 0},
                    {"op": "f32_add"},
                    {"op": "return"},
                ],
            ),
        ),
        (
            "neg_shift",
            _f32_helper(
                ["f32"],
                [
                    {"op": "local_get", "index": 0},
                    {"op": "f32_neg"},
                    {"op": "f32_const", "value": 1.0},
                    {"op": "f32_add"},
                    {"op": "return"},
                ],
            ),
        ),
        (
            "half_offset",
            _f32_helper(
                ["f32"],
                [
                    {"op": "local_get", "index": 0},
                    {"op": "f32_const", "value": 0.5},
                    {"op": "f32_mul"},
                    {"op": "f32_const", "value": 1.0},
                    {"op": "f32_add"},
                    {"op": "return"},
                ],
            ),
        ),
    ]
    f32_b_helpers: list[tuple[str, dict[str, Any]]] = [
        (
            "avg",
            _f32_helper(
                ["f32", "f32"],
                [
                    {"op": "local_get", "index": 0},
                    {"op": "local_get", "index": 1},
                    {"op": "f32_add"},
                    {"op": "f32_const", "value": 0.5},
                    {"op": "f32_mul"},
                    {"op": "return"},
                ],
            ),
        ),
        (
            "diff_abs",
            _f32_helper(
                ["f32", "f32"],
                [
                    {"op": "local_get", "index": 0},
                    {"op": "local_get", "index": 1},
                    {"op": "f32_sub"},
                    {"op": "f32_abs"},
                    {"op": "return"},
                ],
            ),
        ),
        (
            "weighted_sum",
            _f32_helper(
                ["f32", "f32"],
                [
                    {"op": "local_get", "index": 0},
                    {"op": "f32_const", "value": 2.0},
                    {"op": "f32_mul"},
                    {"op": "local_get", "index": 1},
                    {"op": "f32_add"},
                    {"op": "return"},
                ],
            ),
        ),
    ]

    for hname, hdef in f32_u_helpers:
        # 2-arg f32 using unary helper0
        f32_2_specs: list[tuple[list[str], list[str]]] = [
            (
                [
                    f"Call local helper0 ({hname}) on a and b and add the two f32 results.",
                    "Compute helper0(a) + helper0(b) using unary f32 local helper0.",
                    "Apply f32 local helper0 to both inputs a and b and return their sum.",
                ],
                ["local_get_0", "call_local_0", "local_get_1", "call_local_0", "f32_add", "return"],
            ),
            (
                [
                    f"Call local helper0 ({hname}) on a and b and subtract helper0(b) from helper0(a).",
                    "Compute helper0(a) - helper0(b) using unary f32 local helper0.",
                    "Return the difference helper0(a) minus helper0(b) for f32 inputs.",
                ],
                ["local_get_0", "call_local_0", "local_get_1", "call_local_0", "f32_sub", "return"],
            ),
            (
                [
                    f"Call local helper0 ({hname}) on a and b and multiply the two f32 results.",
                    "Compute helper0(a) * helper0(b) via unary f32 local helper0.",
                ],
                ["local_get_0", "call_local_0", "local_get_1", "call_local_0", "f32_mul", "return"],
            ),
            (
                [
                    f"Add f32 inputs a and b, then apply unary local helper0 ({hname}).",
                    "Compute helper0(a + b) using f32 local helper0.",
                ],
                ["local_get_0", "local_get_1", "f32_add", "call_local_0", "return"],
            ),
            (
                [
                    f"Subtract b from a, then apply unary local helper0 ({hname}).",
                    "Compute helper0(a - b) using f32 local helper0.",
                ],
                ["local_get_0", "local_get_1", "f32_sub", "call_local_0", "return"],
            ),
            (
                [
                    f"Multiply f32 a and b, then call unary local helper0 ({hname}).",
                    "Compute helper0(a * b) using f32 local helper0.",
                ],
                ["local_get_0", "local_get_1", "f32_mul", "call_local_0", "return"],
            ),
            (
                [
                    f"Return the absolute difference |helper0(a) - helper0(b)| using f32 helper0 ({hname}).",
                    "Compute abs(helper0(a) - helper0(b)) for f32 inputs a and b.",
                ],
                [
                    "local_get_0",
                    "call_local_0",
                    "local_get_1",
                    "call_local_0",
                    "f32_sub",
                    "f32_abs",
                    "return",
                ],
            ),
            (
                [
                    f"Return helper0(a) + b using unary f32 local helper0 ({hname}).",
                    "Apply f32 local helper0 to a and add b.",
                ],
                ["local_get_0", "call_local_0", "local_get_1", "f32_add", "return"],
            ),
            (
                [
                    f"Return a + helper0(b) using unary f32 local helper0 ({hname}).",
                    "Apply f32 local helper0 to b and add a.",
                ],
                ["local_get_0", "local_get_1", "call_local_0", "f32_add", "return"],
            ),
            (
                [
                    f"Return helper0(a) * b - a using unary f32 local helper0 ({hname}).",
                    "Compute helper0(a) * b - a for f32 a and b.",
                ],
                [
                    "local_get_0",
                    "call_local_0",
                    "local_get_1",
                    "f32_mul",
                    "local_get_0",
                    "f32_sub",
                    "return",
                ],
            ),
            (
                [
                    f"Return the larger of helper0(a) and helper0(b) using unary f32 local helper0 ({hname}).",
                    "Compute max(helper0(a), helper0(b)) for f32 inputs a and b.",
                ],
                [
                    "local_get_0",
                    "call_local_0",
                    "local_get_1",
                    "call_local_0",
                    "local_get_0",
                    "call_local_0",
                    "local_get_1",
                    "call_local_0",
                    "f32_gt",
                    "select",
                    "return",
                ],
            ),
            (
                [
                    f"Return the smaller of helper0(a) and helper0(b) using unary f32 local helper0 ({hname}).",
                    "Compute min(helper0(a), helper0(b)) for f32 inputs a and b.",
                ],
                [
                    "local_get_0",
                    "call_local_0",
                    "local_get_1",
                    "call_local_0",
                    "local_get_0",
                    "call_local_0",
                    "local_get_1",
                    "call_local_0",
                    "f32_lt",
                    "select",
                    "return",
                ],
            ),
            (
                [
                    f"If a > b return helper0(a), else return helper0(b) using f32 local helper0 ({hname}).",
                    "Select helper0(a) when f32 a > b otherwise helper0(b).",
                ],
                [
                    "local_get_0",
                    "local_get_1",
                    "f32_gt",
                    "if_f32",
                    "local_get_0",
                    "call_local_0",
                    "else",
                    "local_get_1",
                    "call_local_0",
                    "end",
                    "return",
                ],
            ),
            (
                [
                    f"If a < b return helper0(a) + 1.0, else return helper0(b) - 1.0 using f32 helper0 ({hname}).",
                ],
                [
                    "local_get_0",
                    "local_get_1",
                    "f32_lt",
                    "if_f32",
                    "local_get_0",
                    "call_local_0",
                    "f32_const_1",
                    "f32_add",
                    "else",
                    "local_get_1",
                    "call_local_0",
                    "f32_const_1",
                    "f32_sub",
                    "end",
                    "return",
                ],
            ),
            (
                [
                    f"Compute -helper0(a) + helper0(b) using unary f32 local helper0 ({hname}).",
                    "Negate helper0(a) and add helper0(b).",
                ],
                [
                    "local_get_0",
                    "call_local_0",
                    "f32_neg",
                    "local_get_1",
                    "call_local_0",
                    "f32_add",
                    "return",
                ],
            ),
            (
                [
                    f"Compute helper0(helper0(a)) + b using unary f32 local helper0 ({hname}).",
                ],
                [
                    "local_get_0",
                    "call_local_0",
                    "call_local_0",
                    "local_get_1",
                    "f32_add",
                    "return",
                ],
            ),
        ]
        for prompts, toks in f32_2_specs:
            for p in prompts:
                _add(
                    "typed_f32",
                    "f32_i64_comp_helpers",
                    ["f32", "f32"],
                    "f32",
                    [],
                    False,
                    p,
                    toks,
                    helpers=[hdef],
                )
        # 1-arg f32 helper chains
        for p, toks in (
            (
                f"Apply unary f32 local helper0 ({hname}) twice: helper0(helper0(x)).",
                ["local_get_0", "call_local_0", "call_local_0", "return"],
            ),
            (
                f"Compute helper0(x) + x using unary f32 local helper0 ({hname}).",
                ["local_get_0", "call_local_0", "local_get_0", "f32_add", "return"],
            ),
            (
                f"Compute abs(helper0(x)) - 1.0 using unary f32 local helper0 ({hname}).",
                ["local_get_0", "call_local_0", "f32_abs", "f32_const_1", "f32_sub", "return"],
            ),
        ):
            _add(
                "typed_f32",
                "f32_i64_comp_helpers",
                ["f32"],
                "f32",
                [],
                False,
                p,
                toks,
                helpers=[hdef],
            )

    # 2-helper f32 compositions (unary+unary and unary+binary)
    for (n0, h0), (n1, h1) in (
        (f32_u_helpers[0], f32_u_helpers[1]),
        (f32_u_helpers[2], f32_u_helpers[3]),
        (f32_u_helpers[0], f32_u_helpers[4]),
    ):
        for p, toks in (
            (
                f"Compute helper1(helper0(a)) + helper1(b) using f32 helpers ({n0}, {n1}).",
                [
                    "local_get_0",
                    "call_local_0",
                    "call_local_1",
                    "local_get_1",
                    "call_local_1",
                    "f32_add",
                    "return",
                ],
            ),
            (
                f"Compute helper0(a) + helper1(b) using two unary f32 helpers ({n0}, {n1}).",
                ["local_get_0", "call_local_0", "local_get_1", "call_local_1", "f32_add", "return"],
            ),
            (
                f"Compute helper0(a) * helper1(b) - helper0(b) using f32 helpers ({n0}, {n1}).",
                [
                    "local_get_0",
                    "call_local_0",
                    "local_get_1",
                    "call_local_1",
                    "f32_mul",
                    "local_get_1",
                    "call_local_0",
                    "f32_sub",
                    "return",
                ],
            ),
        ):
            _add(
                "typed_f32",
                "f32_i64_comp_helpers",
                ["f32", "f32"],
                "f32",
                [],
                False,
                p,
                toks,
                helpers=[h0, h1],
            )

    for (n0, h0), (nb, hb) in (
        (f32_u_helpers[0], f32_b_helpers[0]),
        (f32_u_helpers[1], f32_b_helpers[1]),
        (f32_u_helpers[2], f32_b_helpers[2]),
    ):
        for p, toks in (
            (
                f"Compute helper1(helper0(a), helper0(b)) using f32 unary helper0 ({n0}) and binary helper1 ({nb}).",
                [
                    "local_get_0",
                    "call_local_0",
                    "local_get_1",
                    "call_local_0",
                    "call_local_1",
                    "return",
                ],
            ),
            (
                f"Compute helper0(helper1(a, b)) using f32 unary helper0 ({n0}) and binary helper1 ({nb}).",
                ["local_get_0", "local_get_1", "call_local_1", "call_local_0", "return"],
            ),
        ):
            _add(
                "typed_f32",
                "f32_i64_comp_helpers",
                ["f32", "f32"],
                "f32",
                [],
                False,
                p,
                toks,
                helpers=[h0, hb],
            )

    # i64 helper compositions
    i64_u_helpers = [
        (
            "inc_double",
            _i64_helper(
                ["i64"],
                [
                    {"op": "local_get", "index": 0},
                    {"op": "local_get", "index": 0},
                    {"op": "i64_add"},
                    {"op": "i64_const", "value": 1},
                    {"op": "i64_add"},
                    {"op": "return"},
                ],
            ),
        ),
        (
            "square64",
            _i64_helper(
                ["i64"],
                [
                    {"op": "local_get", "index": 0},
                    {"op": "local_get", "index": 0},
                    {"op": "i64_mul"},
                    {"op": "return"},
                ],
            ),
        ),
        (
            "xor_mix",
            _i64_helper(
                ["i64"],
                [
                    {"op": "local_get", "index": 0},
                    {"op": "i64_const", "value": 1},
                    {"op": "i64_add"},
                    {"op": "local_get", "index": 0},
                    {"op": "i64_xor"},
                    {"op": "return"},
                ],
            ),
        ),
    ]
    for hname, hdef in i64_u_helpers:
        for op_name, op_tok in (
            ("add", "i64_add"),
            ("subtract", "i64_sub"),
            ("multiply", "i64_mul"),
            ("bitwise XOR", "i64_xor"),
        ):
            _add(
                "typed_i64",
                "f32_i64_comp_helpers",
                ["i64", "i64"],
                "i64",
                [],
                False,
                f"Apply unary i64 local helper0 ({hname}) to a and b and {op_name} the results.",
                ["local_get_0", "call_local_0", "local_get_1", "call_local_0", op_tok, "return"],
                helpers=[hdef],
            )
            _add(
                "typed_i64",
                "f32_i64_comp_helpers",
                ["i64", "i64"],
                "i64",
                [],
                False,
                f"Combine i64 a and b with {op_name}, then call unary i64 local helper0 ({hname}).",
                ["local_get_0", "local_get_1", op_tok, "call_local_0", "return"],
                helpers=[hdef],
            )
        _add(
            "typed_i64",
            "f32_i64_comp_helpers",
            ["i64", "i64"],
            "i64",
            [],
            False,
            f"If i64 a < b return helper0(a) else return helper0(b) using i64 local helper0 ({hname}).",
            [
                "local_get_0",
                "local_get_1",
                "i64_lt_s",
                "if_i64",
                "local_get_0",
                "call_local_0",
                "else",
                "local_get_1",
                "call_local_0",
                "end",
                "return",
            ],
            helpers=[hdef],
        )

    # ==================================================================
    # Family 2: `byte_slice_read_mutate_rich` (closes Slice_16 read/mutate + OOD byte slices)
    # ==================================================================
    # 2a. Rich u8 byte-slice reads: ptr=0, len=1, locs=[i32 acc(2), i32 i(3)]
    for lo, hi, desc in (
        (48, 57, "ASCII digits ('0'..'9', 48..=57)"),
        (65, 90, "ASCII uppercase letters ('A'..'Z', 65..=90)"),
        (97, 122, "ASCII lowercase letters ('a'..'z', 97..=122)"),
        (32, 126, "printable ASCII bytes (32..=126)"),
        (10, 100, "bytes in [10..=100]"),
        (16, 128, "bytes in [16..=128]"),
        (64, 192, "bytes in [64..=192]"),
    ):
        lo_m1 = _i32c(lo - 1)
        hi_p1 = _i32c(hi + 1)
        toks_cnt = [
            "zero_l2",
            "i32_const_0",
            "local_get_1",
            "for_lt_l3",
            "local_get_0",
            "local_get_3",
            "load_u8_idx",
            *lo_m1,
            "i32_gt_u",
            "local_get_0",
            "local_get_3",
            "load_u8_idx",
            *hi_p1,
            "i32_lt_u",
            "i32_and",
            "acc_add_l2",
            "for_end",
            "local_get_2",
            "return",
        ]
        for p in (
            f"Count how many {desc} appear in byte slice (ptr, len).",
            f"Return the count of {desc} in the u8 buffer at ptr of length len.",
        ):
            _add(
                "memory_i32",
                "byte_slice_read_mutate_rich",
                ["i32", "i32"],
                "i32",
                ["i32", "i32"],
                True,
                p,
                toks_cnt,
            )

    # Byte slice masked / shifted / modulo / weighted scans
    for mask in (1, 3, 7, 15, 31, 63, 127):
        mc = _i32c(mask)
        _add(
            "memory_i32",
            "byte_slice_read_mutate_rich",
            ["i32", "i32"],
            "i32",
            ["i32", "i32"],
            True,
            f"Sum (byte & {mask}) over all bytes in u8 slice (ptr, len).",
            [
                "zero_l2",
                "i32_const_0",
                "local_get_1",
                "for_lt_l3",
                "local_get_0",
                "local_get_3",
                "load_u8_idx",
                *mc,
                "i32_and",
                "acc_add_l2",
                "for_end",
                "local_get_2",
                "return",
            ],
        )
        _add(
            "memory_i32",
            "byte_slice_read_mutate_rich",
            ["i32", "i32"],
            "i32",
            ["i32", "i32"],
            True,
            f"Count bytes in slice (ptr, len) where (byte & {mask}) == 0.",
            [
                "zero_l2",
                "i32_const_0",
                "local_get_1",
                "for_lt_l3",
                "local_get_0",
                "local_get_3",
                "load_u8_idx",
                *mc,
                "i32_and",
                "i32_eqz",
                "acc_add_l2",
                "for_end",
                "local_get_2",
                "return",
            ],
        )

    for mul, seed_c in ((3, 0), (5, 1), (7, 17), (11, 31), (13, 7), (31, 0), (33, 5381)):
        mc = _i32c(mul)
        sc = _i32c(seed_c)
        for p in (
            f"Compute rolling byte hash h = h * {mul} + byte (starting from {seed_c}) over u8 slice (ptr, len).",
            f"Hash byte buffer (ptr, len) with initial seed {seed_c} updating h = wrapping h * {mul} + b[i].",
        ):
            _add(
                "memory_i32",
                "byte_slice_read_mutate_rich",
                ["i32", "i32"],
                "i32",
                ["i32", "i32"],
                True,
                p,
                [
                    *sc,
                    "local_set_2",
                    "i32_const_0",
                    "local_get_1",
                    "for_lt_l3",
                    "local_get_2",
                    *mc,
                    "i32_mul",
                    "local_get_0",
                    "local_get_3",
                    "load_u8_idx",
                    "i32_add",
                    "local_set_2",
                    "for_end",
                    "local_get_2",
                    "return",
                ],
            )

    # Byte slice search / threshold / weighted sum with 3 params (ptr, len, key)
    for op_desc, op_tok in (
        ("strictly greater than target", "i32_gt_u"),
        ("strictly less than target", "i32_lt_u"),
        ("equal to target byte", "i32_eq"),
    ):
        for p in (
            f"Count bytes in u8 slice (ptr, len) {op_desc} (param 2).",
            f"Given (ptr, len, target), return how many bytes are {op_desc}.",
        ):
            _add(
                "memory_i32",
                "byte_slice_read_mutate_rich",
                ["i32", "i32", "i32"],
                "i32",
                ["i32", "i32"],
                True,
                p,
                [
                    "i32_const_0",
                    "local_set_3",
                    "i32_const_0",
                    "local_get_1",
                    "for_lt_l4",
                    "local_get_0",
                    "local_get_4",
                    "load_u8_idx",
                    "local_get_2",
                    op_tok,
                    "local_get_3",
                    "i32_add",
                    "local_set_3",
                    "for_end",
                    "local_get_3",
                    "return",
                ],
                arg1_is_len=True,
            )

    # Byte slice first/last index of target (ptr=0, len=1, target=2, idx=3, i=4)
    for p in (
        "Find the first index of byte target in u8 slice (ptr, len, target), or -1 if absent.",
        "Return index of first occurrence of target byte in slice (ptr, len), else -1.",
    ):
        _add(
            "memory_i32",
            "byte_slice_read_mutate_rich",
            ["i32", "i32", "i32"],
            "i32",
            ["i32", "i32"],
            True,
            p,
            [
                "i32_const_0",
                "local_get_1",
                "for_lt_l4",
                "local_get_0",
                "local_get_4",
                "load_u8_idx",
                "local_get_2",
                "i32_eq",
                "if_void",
                "local_get_4",
                "return",
                "end",
                "for_end",
                "i32_const_-1",
                "return",
            ],
            arg1_is_len=True,
        )
    for p in (
        "Find the last index of byte target in u8 slice (ptr, len, target), or -1 if absent.",
        "Return index of last occurrence of target byte in u8 buffer (ptr, len), else -1.",
    ):
        _add(
            "memory_i32",
            "byte_slice_read_mutate_rich",
            ["i32", "i32", "i32"],
            "i32",
            ["i32", "i32"],
            True,
            p,
            [
                "i32_const_-1",
                "local_set_3",
                "i32_const_0",
                "local_get_1",
                "for_lt_l4",
                "local_get_0",
                "local_get_4",
                "load_u8_idx",
                "local_get_2",
                "i32_eq",
                "if_void",
                "local_get_4",
                "local_set_3",
                "end",
                "for_end",
                "local_get_3",
                "return",
            ],
            arg1_is_len=True,
        )

    # Byte slice weighted index sum & adjacent pair counts
    for c_scale in (1, 2, 3, 4):
        sc = _i32c(c_scale)
        _add(
            "memory_i32",
            "byte_slice_read_mutate_rich",
            ["i32", "i32"],
            "i32",
            ["i32", "i32"],
            True,
            f"Compute positional weighted sum sum((i + {c_scale}) * byte[i]) for byte slice (ptr, len).",
            [
                "zero_l2",
                "i32_const_0",
                "local_get_1",
                "for_lt_l3",
                "local_get_3",
                *sc,
                "i32_add",
                "local_get_0",
                "local_get_3",
                "load_u8_idx",
                "i32_mul",
                "acc_add_l2",
                "for_end",
                "local_get_2",
                "return",
            ],
        )

    # Single-element and multi-offset byte slice reads (like SliceBench byte_slice_read!)
    for off in (0, 1, 2, 3, 4):
        oc = _i32c(off)
        _add(
            "memory_i32",
            "byte_slice_read_mutate_rich",
            ["i32", "i32"],
            "i32",
            [],
            True,
            f"Read byte at offset {off} from ptr if len > {off}, otherwise return 0.",
            [
                "local_get_1",
                *oc,
                "i32_gt_s",
                "if_i32",
                "local_get_0",
                *oc,
                "i32_add",
                "i32_load8_u_0",
                "else",
                "i32_const_0",
                "end",
                "return",
            ],
        )
    for k_xor in (1, 7, 15, 42, 85, 170, 255):
        kc = _i32c(k_xor)
        _add(
            "memory_i32",
            "byte_slice_read_mutate_rich",
            ["i32", "i32"],
            "i32",
            ["i32", "i32"],
            True,
            f"Return XOR of all bytes in u8 slice (ptr, len) seeded with {k_xor}.",
            [
                *kc,
                "local_set_2",
                "i32_const_0",
                "local_get_1",
                "for_lt_l3",
                "local_get_0",
                "local_get_3",
                "load_u8_idx",
                "acc_xor_l2",
                "for_end",
                "local_get_2",
                "return",
            ],
        )

    # 2b. Rich u8 byte-slice IN-PLACE MUTATIONS (ptr=0, len=1, [val=2])
    for k in (1, 3, 5, 7, 13, 32, 42, 85, 128, 255):
        kc = _i32c(k)
        # In-place XOR with constant returning len
        for p in (
            f"XOR every byte in mutable u8 slice (ptr, len) with {k} in place and return len.",
            f"Mutate byte slice (ptr, len) by setting b[i] ^= {k} and return length.",
        ):
            _add(
                "memory_i32",
                "byte_slice_read_mutate_rich",
                ["i32", "i32"],
                "i32",
                ["i32"],
                True,
                p,
                [
                    "i32_const_0",
                    "local_get_1",
                    "for_lt_l2",
                    "local_get_0",
                    "local_get_2",
                    "i32_add",
                    "local_get_0",
                    "local_get_2",
                    "load_u8_idx",
                    *kc,
                    "i32_xor",
                    "i32_store8_0",
                    "for_end",
                    "local_get_1",
                    "return",
                ],
            )
        # In-place add constant returning new byte sum
        _add(
            "memory_i32",
            "byte_slice_read_mutate_rich",
            ["i32", "i32"],
            "i32",
            ["i32", "i32"],
            True,
            f"Add {k} (mod 256) to each byte in slice (ptr, len) in place and return sum of updated bytes.",
            [
                "zero_l2",
                "i32_const_0",
                "local_get_1",
                "for_lt_l3",
                "local_get_0",
                "local_get_3",
                "i32_add",
                "local_get_0",
                "local_get_3",
                "load_u8_idx",
                *kc,
                "i32_add",
                "i32_const_255",
                "i32_and",
                "i32_store8_0",
                "local_get_0",
                "local_get_3",
                "load_u8_idx",
                "acc_add_l2",
                "for_end",
                "local_get_2",
                "return",
            ],
        )
        # In-place fill with constant k
        _add(
            "memory_i32",
            "byte_slice_read_mutate_rich",
            ["i32", "i32"],
            "i32",
            ["i32"],
            True,
            f"Fill every byte of mutable slice (ptr, len) with constant {k} and return len.",
            [
                "i32_const_0",
                "local_get_1",
                "for_lt_l2",
                "local_get_0",
                "local_get_2",
                "i32_add",
                *kc,
                "i32_store8_0",
                "for_end",
                "local_get_1",
                "return",
            ],
        )

    # In-place conditional byte mutations (clamp high/low, zero below thresh, ASCII upper/lower)
    for thresh in (16, 32, 64, 100, 128, 200):
        tc = _i32c(thresh)
        _add(
            "memory_i32",
            "byte_slice_read_mutate_rich",
            ["i32", "i32"],
            "i32",
            ["i32", "i32"],
            True,
            f"In-place clamp every byte in slice (ptr, len) down to at most {thresh}, returning count clamped.",
            [
                "zero_l2",
                "i32_const_0",
                "local_get_1",
                "for_lt_l3",
                "local_get_0",
                "local_get_3",
                "load_u8_idx",
                *tc,
                "i32_gt_u",
                "if_void",
                "local_get_0",
                "local_get_3",
                "i32_add",
                *tc,
                "i32_store8_0",
                "i32_const_1",
                "acc_add_l2",
                "end",
                "for_end",
                "local_get_2",
                "return",
            ],
        )
        _add(
            "memory_i32",
            "byte_slice_read_mutate_rich",
            ["i32", "i32"],
            "i32",
            ["i32", "i32"],
            True,
            f"Zero out every byte strictly less than {thresh} in slice (ptr, len) and return count zeroed.",
            [
                "zero_l2",
                "i32_const_0",
                "local_get_1",
                "for_lt_l3",
                "local_get_0",
                "local_get_3",
                "load_u8_idx",
                *tc,
                "i32_lt_u",
                "if_void",
                "local_get_0",
                "local_get_3",
                "i32_add",
                "i32_const_0",
                "i32_store8_0",
                "i32_const_1",
                "acc_add_l2",
                "end",
                "for_end",
                "local_get_2",
                "return",
            ],
        )

    # 3-param in-place byte mutations: (ptr, len, val)
    for op_desc, op_tok in (
        ("XOR each byte with val", "i32_xor"),
        ("add val (mod 256) to each byte", "i32_add"),
        ("bitwise AND each byte with val", "i32_and"),
        ("bitwise OR each byte with val", "i32_or"),
    ):
        for p in (
            f"In mutable byte slice (ptr, len, val), {op_desc} in place and return len.",
            f"Mutate u8 buffer at ptr of length len: {op_desc}, returning len.",
        ):
            _add(
                "memory_i32",
                "byte_slice_read_mutate_rich",
                ["i32", "i32", "i32"],
                "i32",
                ["i32"],
                True,
                p,
                [
                    "i32_const_0",
                    "local_get_1",
                    "for_lt_l3",
                    "local_get_0",
                    "local_get_3",
                    "i32_add",
                    "local_get_0",
                    "local_get_3",
                    "load_u8_idx",
                    "local_get_2",
                    op_tok,
                    "i32_store8_0",
                    "for_end",
                    "local_get_1",
                    "return",
                ],
                arg1_is_len=True,
            )

    # ASCII lowercase->uppercase and uppercase->lowercase in-place
    for lo, hi, delta_op, label in (
        (97, 122, "i32_sub", "lowercase ASCII ('a'..'z') to uppercase"),
        (65, 90, "i32_add", "uppercase ASCII ('A'..'Z') to lowercase"),
    ):
        _add(
            "memory_i32",
            "byte_slice_read_mutate_rich",
            ["i32", "i32"],
            "i32",
            ["i32", "i32"],
            True,
            f"Convert {label} in place in byte slice (ptr, len) and return count converted.",
            [
                "zero_l2",
                "i32_const_0",
                "local_get_1",
                "for_lt_l3",
                "local_get_0",
                "local_get_3",
                "load_u8_idx",
                *_i32c(lo - 1),
                "i32_gt_u",
                "local_get_0",
                "local_get_3",
                "load_u8_idx",
                *_i32c(hi + 1),
                "i32_lt_u",
                "i32_and",
                "if_void",
                "local_get_0",
                "local_get_3",
                "i32_add",
                "local_get_0",
                "local_get_3",
                "load_u8_idx",
                *_i32c(32),
                delta_op,
                "i32_store8_0",
                "i32_const_1",
                "acc_add_l2",
                "end",
                "for_end",
                "local_get_2",
                "return",
            ],
        )

    # ==================================================================
    # Family 3: `bit_hacks_and_mask_math` (Hacker's Delight + bitwise OOD)
    # ==================================================================
    bit1_specs: list[tuple[list[str], list[str]]] = [
        (
            [
                "Clear the lowest set bit of i32 x: x & (x - 1).",
                "Turn off the rightmost 1-bit in x.",
            ],
            ["local_get_0", "local_get_0", "i32_const_1", "i32_sub", "i32_and", "return"],
        ),
        (
            [
                "Isolate the lowest set bit of i32 x: x & (-x).",
                "Extract only the rightmost 1-bit of x.",
            ],
            ["local_get_0", "i32_const_0", "local_get_0", "i32_sub", "i32_and", "return"],
        ),
        (
            [
                "Clear trailing 1-bits of i32 x: x & (x + 1).",
                "Turn off the rightmost contiguous run of 1-bits in x.",
            ],
            ["local_get_0", "local_get_0", "i32_const_1", "i32_add", "i32_and", "return"],
        ),
        (
            [
                "Set the lowest clear bit of i32 x: x | (x + 1).",
                "Turn on the rightmost 0-bit of x.",
            ],
            ["local_get_0", "local_get_0", "i32_const_1", "i32_add", "i32_or", "return"],
        ),
        (
            [
                "Return 1 if i32 x is a positive power of two, else 0.",
                "Test whether signed i32 x > 0 and has exactly one set bit.",
            ],
            [
                "local_get_0",
                "i32_const_0",
                "i32_gt_s",
                "local_get_0",
                "local_get_0",
                "i32_const_1",
                "i32_sub",
                "i32_and",
                "i32_eqz",
                "i32_and",
                "return",
            ],
        ),
        (
            [
                "Compute branchless signum of i32 x: -1 if x < 0, 0 if x == 0, 1 if x > 0.",
                "Return signed sign (-1, 0, or 1) of i32 x.",
            ],
            [
                "local_get_0",
                "i32_const_0",
                "i32_gt_s",
                "local_get_0",
                "i32_const_0",
                "i32_lt_s",
                "i32_sub",
                "return",
            ],
        ),
        (
            [
                "Compute branchless absolute value of i32 x using arithmetic shift mask.",
                "Return |x| for i32 x without branching.",
            ],
            [
                "local_get_0",
                "i32_const_0",
                "i32_lt_s",
                "if_i32",
                "i32_const_0",
                "local_get_0",
                "i32_sub",
                "else",
                "local_get_0",
                "end",
                "return",
            ],
        ),
        (
            [
                "Swap the low 8-bit byte and the second 8-bit byte (bits 8..15) of x, zeroing upper 16 bits.",
                "Byte-swap the lower 16 bits of i32 x.",
            ],
            [
                "local_get_0",
                "i32_const_255",
                "i32_and",
                "i32_const_8",
                "i32_shl",
                "local_get_0",
                "i32_const_8",
                "i32_shr_u",
                "i32_const_255",
                "i32_and",
                "i32_or",
                "return",
            ],
        ),
        (
            [
                "Swap the low 4-bit nibble and next 4-bit nibble inside the low byte of x.",
                "Exchange bits 0..3 with bits 4..7 of (x & 255).",
            ],
            [
                "local_get_0",
                *_i32c(15),
                "i32_and",
                "i32_const_4",
                "i32_shl",
                "local_get_0",
                "i32_const_4",
                "i32_shr_u",
                *_i32c(15),
                "i32_and",
                "i32_or",
                "return",
            ],
        ),
        (
            [
                "Compute the 1-bit parity (XOR of all 32 bits) of i32 x returning 0 or 1.",
                "Return 1 if x has an odd number of set bits else 0 using shift-XOR fold.",
            ],
            [
                "local_get_0",
                "local_get_0",
                "i32_const_16",
                "i32_shr_u",
                "i32_xor",
                "local_set_0",
                "local_get_0",
                "local_get_0",
                "i32_const_8",
                "i32_shr_u",
                "i32_xor",
                "local_set_0",
                "local_get_0",
                "local_get_0",
                "i32_const_4",
                "i32_shr_u",
                "i32_xor",
                "local_set_0",
                "local_get_0",
                "local_get_0",
                "i32_const_2",
                "i32_shr_u",
                "i32_xor",
                "local_set_0",
                "local_get_0",
                "local_get_0",
                "i32_const_1",
                "i32_shr_u",
                "i32_xor",
                "i32_const_1",
                "i32_and",
                "return",
            ],
        ),
        (
            [
                "Extract the 16-bit halves of x and return (low16 ^ high16).",
                "XOR the lower 16 bits and upper 16 bits of i32 x.",
            ],
            [
                "local_get_0",
                "local_get_0",
                "i32_const_16",
                "i32_shr_u",
                "i32_xor",
                "i32_const_1",
                "i32_const_16",
                "i32_shl",
                "i32_const_1",
                "i32_sub",
                "i32_and",
                "return",
            ],
        ),
    ]
    for prompts, toks in bit1_specs:
        for p in prompts:
            _add("i32_core", "bit_hacks_and_mask_math", ["i32"], "i32", [], False, p, toks)

    # Rotations left/right by constant k
    for rot_k in (1, 2, 3, 4, 5, 7, 8, 12, 13, 16):
        rk = _i32c(rot_k)
        comp = _i32c(32 - rot_k)
        _add(
            "i32_core",
            "bit_hacks_and_mask_math",
            ["i32"],
            "i32",
            [],
            False,
            f"Rotate i32 x left by {rot_k} bits.",
            [
                "local_get_0",
                *rk,
                "i32_shl",
                "local_get_0",
                *comp,
                "i32_shr_u",
                "i32_or",
                "return",
            ],
        )
        _add(
            "i32_core",
            "bit_hacks_and_mask_math",
            ["i32"],
            "i32",
            [],
            False,
            f"Rotate i32 x right by {rot_k} bits.",
            [
                "local_get_0",
                *rk,
                "i32_shr_u",
                "local_get_0",
                *comp,
                "i32_shl",
                "i32_or",
                "return",
            ],
        )

    # Power-of-two alignment down & up
    for align in (4, 8, 16, 32, 64, 128, 256):
        m = align - 1
        mc = _i32c(m)
        _add(
            "i32_core",
            "bit_hacks_and_mask_math",
            ["i32"],
            "i32",
            [],
            False,
            f"Round i32 x down to a multiple of {align} using bit masking.",
            ["local_get_0", *mc, "i32_const_-1", "i32_xor", "i32_and", "return"],
        )
        _add(
            "i32_core",
            "bit_hacks_and_mask_math",
            ["i32"],
            "i32",
            [],
            False,
            f"Round i32 x up to the next multiple of {align} using bit masking.",
            [
                "local_get_0",
                *mc,
                "i32_add",
                *mc,
                "i32_const_-1",
                "i32_xor",
                "i32_and",
                "return",
            ],
        )

    # Bitfield extract (x >> shift) & mask
    for sh in (1, 2, 4, 8, 12, 16, 24):
        for m in (1, 3, 7, 15, 31, 63, 255):
            if sh + m.bit_length() > 32:
                continue
            _add(
                "i32_core",
                "bit_hacks_and_mask_math",
                ["i32"],
                "i32",
                [],
                False,
                f"Extract bitfield ((x >>> {sh}) & {m}) from i32 x.",
                ["local_get_0", *_i32c(sh), "i32_shr_u", *_i32c(m), "i32_and", "return"],
            )

    # 2-arg bitwise: set/clear/toggle/test bit k, overflow-safe midpoint, Hamming weight of XOR
    bit2_specs: list[tuple[list[str], list[str], list[str]]] = [
        (
            ["Set bit k in i32 x: x | (1 << k).", "Return x with bit position k turned on."],
            ["local_get_0", "i32_const_1", "local_get_1", "i32_shl", "i32_or", "return"],
            [],
        ),
        (
            ["Clear bit k in i32 x: x & ~(1 << k).", "Return x with bit position k cleared to 0."],
            [
                "local_get_0",
                "i32_const_1",
                "local_get_1",
                "i32_shl",
                "i32_const_-1",
                "i32_xor",
                "i32_and",
                "return",
            ],
            [],
        ),
        (
            ["Toggle bit k in i32 x: x ^ (1 << k).", "Flip bit position k of x."],
            ["local_get_0", "i32_const_1", "local_get_1", "i32_shl", "i32_xor", "return"],
            [],
        ),
        (
            ["Test bit k of i32 x: return (x >>> k) & 1.", "Return 1 if bit k of x is set else 0."],
            ["local_get_0", "local_get_1", "i32_shr_u", "i32_const_1", "i32_and", "return"],
            [],
        ),
        (
            [
                "Compute overflow-safe unsigned floor midpoint of a and b: (a & b) + ((a ^ b) >>> 1).",
                "Return average of unsigned i32 a and b without overflow.",
            ],
            [
                "local_get_0",
                "local_get_1",
                "i32_and",
                "local_get_0",
                "local_get_1",
                "i32_xor",
                "i32_const_1",
                "i32_shr_u",
                "i32_add",
                "return",
            ],
            [],
        ),
        (
            [
                "Return 1 if i32 a and b have opposite signs (MSB differs), else 0.",
                "Test whether signed integers a and b have opposite sign bits.",
            ],
            ["local_get_0", "local_get_1", "i32_xor", "i32_const_0", "i32_lt_s", "return"],
            [],
        ),
        (
            [
                "Count Hamming distance (differing bits) between i32 a and b using a bit-clear loop.",
                "Return number of bit positions where i32 a and b differ.",
            ],
            [
                "local_get_0",
                "local_get_1",
                "i32_xor",
                "local_set_2",
                "i32_const_0",
                "local_set_3",
                "block_void",
                "loop_void",
                "local_get_2",
                "i32_eqz",
                "br_if_1",
                "local_get_2",
                "local_get_2",
                "i32_const_1",
                "i32_sub",
                "i32_and",
                "local_set_2",
                "local_get_3",
                "i32_const_1",
                "i32_add",
                "local_set_3",
                "i32_const_1",
                "br_if_0",
                "end",
                "end",
                "local_get_3",
                "return",
            ],
            ["i32", "i32"],
        ),
    ]
    for prompts, toks, locs in bit2_specs:
        for p in prompts:
            _add(
                "loop_i32" if locs else "i32_core",
                "bit_hacks_and_mask_math",
                ["i32", "i32"],
                "i32",
                locs,
                False,
                p,
                toks,
            )

    # 3-arg clamp & masked merge: (a & ~mask) | (b & mask)
    for p, toks in (
        (
            "Select bits from b where mask is 1 and from a where mask is 0: (a & ~mask) | (b & mask).",
            [
                "local_get_0",
                "local_get_2",
                "i32_const_-1",
                "i32_xor",
                "i32_and",
                "local_get_1",
                "local_get_2",
                "i32_and",
                "i32_or",
                "return",
            ],
        ),
        (
            "Bitwise blend a and b using mask: a ^ ((a ^ b) & mask).",
            [
                "local_get_0",
                "local_get_0",
                "local_get_1",
                "i32_xor",
                "local_get_2",
                "i32_and",
                "i32_xor",
                "return",
            ],
        ),
        (
            "Clamp i32 x to the closed interval [lo, hi] (args x, lo, hi).",
            [
                "local_get_0",
                "local_get_1",
                "i32_lt_s",
                "if_i32",
                "local_get_1",
                "else",
                "local_get_0",
                "local_get_2",
                "i32_gt_s",
                "if_i32",
                "local_get_2",
                "else",
                "local_get_0",
                "end",
                "end",
                "return",
            ],
        ),
    ):
        _add(
            "i32_core", "bit_hacks_and_mask_math", ["i32", "i32", "i32"], "i32", [], False, p, toks
        )

    # ==================================================================
    # Family 4: `multi_phase_and_2d_long` (deep raw_len > 48 loops targeting multi_loop_long 1/20!)
    # ==================================================================
    # 4a. Two-phase scalar loops (n=0, acc1=1, i=2, acc2=3): phase 1 computes sum/xor/count, phase 2 uses acc1!
    for a1 in (1, 2, 3, 5):
        for b1 in (1, 2, 3, 4):
            a1c, b1c = _i32c(a1), _i32c(b1)
            for mod_k in (2, 3, 4, 5):
                mkc = _i32c(mod_k)
                # Phase 1: sum (a1*i + b1) for i in 0..n; Phase 2: count j in 0..n with (j + acc1) % mod_k == 0, return acc1 + acc2
                toks_2p = [
                    "zero_l1",
                    "i32_const_0",
                    "local_get_0",
                    "for_lt_l2",
                    "local_get_2",
                    *a1c,
                    "i32_mul",
                    *b1c,
                    "i32_add",
                    "acc_add_l1",
                    "for_end",
                    "i32_const_0",
                    "local_set_3",
                    "i32_const_0",
                    "local_get_0",
                    "for_lt_l2",
                    "local_get_2",
                    "local_get_1",
                    "i32_add",
                    *mkc,
                    "i32_rem_u",
                    "i32_eqz",
                    "local_get_3",
                    "i32_add",
                    "local_set_3",
                    "for_end",
                    "local_get_1",
                    "local_get_3",
                    "i32_add",
                    "return",
                ]
                _add(
                    "loop_i32",
                    "multi_phase_and_2d_long",
                    ["i32"],
                    "i32",
                    ["i32", "i32", "i32"],
                    False,
                    (
                        f"Two-phase loop over 0..n: first compute s = sum({a1}*i + {b1}), "
                        f"then count c of j in 0..n where ((j + s) as u32 % {mod_k}) == 0; return s + c."
                    ),
                    toks_2p,
                )

                # Phase 1: sum squares or products for even i; Phase 2: XOR (j * b1 + acc1) for j in 0..n
                toks_2p_xor = [
                    "zero_l1",
                    "i32_const_0",
                    "local_get_0",
                    "for_lt_l2",
                    "local_get_2",
                    *mkc,
                    "i32_rem_u",
                    "i32_eqz",
                    "if_void",
                    "local_get_2",
                    "local_get_2",
                    "i32_mul",
                    *a1c,
                    "i32_add",
                    "acc_add_l1",
                    "end",
                    "for_end",
                    "i32_const_0",
                    "local_set_3",
                    "i32_const_0",
                    "local_get_0",
                    "for_lt_l2",
                    "local_get_2",
                    *b1c,
                    "i32_mul",
                    "local_get_1",
                    "i32_add",
                    "local_get_3",
                    "i32_xor",
                    "local_set_3",
                    "for_end",
                    "local_get_1",
                    "local_get_3",
                    "i32_xor",
                    "return",
                ]
                _add(
                    "loop_i32",
                    "multi_phase_and_2d_long",
                    ["i32"],
                    "i32",
                    ["i32", "i32", "i32"],
                    False,
                    (
                        f"Two-phase loop over 0..n: phase 1 sums (i*i + {a1}) for i divisible by {mod_k} into s; "
                        f"phase 2 XORs ({b1}*j + s) over j in 0..n into x; return s ^ x."
                    ),
                    toks_2p_xor,
                )

    # 4b. 2D rectangular nested loops (rows=0, cols=1, acc=2, i=3, j=4)
    for c1 in (1, 2, 3, 5):
        for c2 in (1, 2, 4, 7):
            c1c, c2c = _i32c(c1), _i32c(c2)
            for mod_k in (2, 3, 4, 5):
                mkc = _i32c(mod_k)
                # 2D sum of (c1*i + c2*j) where (i + j) % mod_k == 0
                toks_2d_f = [
                    "zero_l2",
                    "i32_const_0",
                    "local_get_0",
                    "for_lt_l3",
                    "i32_const_0",
                    "local_get_1",
                    "for_lt_l4",
                    "local_get_3",
                    "local_get_4",
                    "i32_add",
                    *mkc,
                    "i32_rem_u",
                    "i32_eqz",
                    "if_void",
                    "local_get_3",
                    *c1c,
                    "i32_mul",
                    "local_get_4",
                    *c2c,
                    "i32_mul",
                    "i32_add",
                    "acc_add_l2",
                    "end",
                    "for_end",
                    "for_end",
                    "local_get_2",
                    "return",
                ]
                _add(
                    "loop_i32",
                    "multi_phase_and_2d_long",
                    ["i32", "i32"],
                    "i32",
                    ["i32", "i32", "i32"],
                    False,
                    (
                        f"Nested 2D loop i in 0..a, j in 0..b: sum ({c1}*i + {c2}*j) "
                        f"for pairs where (i + j) % {mod_k} == 0."
                    ),
                    toks_2d_f,
                )
                # 2D XOR of ((i * c1) ^ (j * c2))
                if mod_k == 2:
                    toks_2d_x = [
                        "zero_l2",
                        "i32_const_0",
                        "local_get_0",
                        "for_lt_l3",
                        "i32_const_0",
                        "local_get_1",
                        "for_lt_l4",
                        "local_get_3",
                        *c1c,
                        "i32_mul",
                        "local_get_4",
                        *c2c,
                        "i32_mul",
                        "i32_xor",
                        "acc_xor_l2",
                        "for_end",
                        "for_end",
                        "local_get_2",
                        "return",
                    ]
                    _add(
                        "loop_i32",
                        "multi_phase_and_2d_long",
                        ["i32", "i32"],
                        "i32",
                        ["i32", "i32", "i32"],
                        False,
                        f"Nested 2D loop i in 0..a, j in 0..b: XOR-accumulate ({c1}*i) ^ ({c2}*j).",
                        toks_2d_x,
                    )

    # 4c. Triangular nested loops (n=0, acc=1, i=2, j=3): 0 <= j < i < n and 0 <= j <= i < n
    for c1 in (1, 2, 3, 5):
        for c2 in (0, 1, 2, 3):
            c1c, c2c = _i32c(c1), _i32c(c2)
            # Strict lower triangle 0 <= j < i < n: sum (c1*i + j + c2)
            toks_tri = [
                "zero_l1",
                "i32_const_0",
                "local_get_0",
                "for_lt_l2",
                "i32_const_0",
                "local_get_2",
                "for_lt_l3",
                "local_get_2",
                *c1c,
                "i32_mul",
                "local_get_3",
                "i32_add",
                *([*c2c, "i32_add"] if c2 else []),
                "acc_add_l1",
                "for_end",
                "for_end",
                "local_get_1",
                "return",
            ]
            _add(
                "loop_i32",
                "multi_phase_and_2d_long",
                ["i32"],
                "i32",
                ["i32", "i32", "i32"],
                False,
                f"Triangular nested loop i in 0..n, j in 0..i: sum ({c1}*i + j + {c2}).",
                toks_tri,
            )
            # Inclusive triangle 0 <= j <= i < n using for_le_l3
            toks_tri_le = [
                "zero_l1",
                "i32_const_0",
                "local_get_0",
                "for_lt_l2",
                "i32_const_0",
                "local_get_2",
                "for_le_l3",
                "local_get_2",
                *c1c,
                "i32_mul",
                "local_get_3",
                "i32_xor",
                *([*c2c, "i32_add"] if c2 else []),
                "acc_add_l1",
                "for_end",
                "for_end",
                "local_get_1",
                "return",
            ]
            _add(
                "loop_i32",
                "multi_phase_and_2d_long",
                ["i32"],
                "i32",
                ["i32", "i32", "i32"],
                False,
                f"Inclusive triangular nested loop i in 0..n, j in 0..=i: sum (({c1}*i ^ j) + {c2}).",
                toks_tri_le,
            )

    # 4d. Two-pass u8 & i32 slice algorithms (ptr=0, len=1, s1=2, i=3, s2=4)
    for gap in (0, 1, 2, 4, 8, 16):
        gc_t = _i32c(gap)
        # Two-pass u8 slice: pass 1 finds max byte, pass 2 sums (max - b[i]) or counts bytes >= max - gap
        _add(
            "memory_i32",
            "multi_phase_and_2d_long",
            ["i32", "i32"],
            "i32",
            ["i32", "i32", "i32"],
            True,
            f"Two-pass byte slice (ptr, len): pass 1 finds max byte m; pass 2 counts bytes with b[i] + {gap} >= m (0 if empty).",
            [
                "local_get_1",
                "i32_const_0",
                "i32_gt_s",
                "i32_eqz",
                "if_void",
                "i32_const_0",
                "return",
                "end",
                "zero_l2",
                "i32_const_0",
                "local_get_1",
                "for_lt_l3",
                "local_get_0",
                "local_get_3",
                "load_u8_idx",
                "local_get_2",
                "i32_gt_u",
                "if_void",
                "local_get_0",
                "local_get_3",
                "load_u8_idx",
                "local_set_2",
                "end",
                "for_end",
                "i32_const_0",
                "local_set_4",
                "i32_const_0",
                "local_get_1",
                "for_lt_l3",
                "local_get_0",
                "local_get_3",
                "load_u8_idx",
                *gc_t,
                "i32_add",
                "local_get_2",
                "i32_lt_u",
                "i32_eqz",
                "local_get_4",
                "i32_add",
                "local_set_4",
                "for_end",
                "local_get_4",
                "return",
            ],
        )
        # Two-pass u8 slice: pass 1 computes XOR checksum x; pass 2 mutates b[i] ^= (x ^ gap) in place and returns x
        _add(
            "memory_i32",
            "multi_phase_and_2d_long",
            ["i32", "i32"],
            "i32",
            ["i32", "i32"],
            True,
            f"Two-pass byte slice (ptr, len): pass 1 computes XOR checksum x of all bytes; pass 2 XORs every byte in place with (x ^ {gap}) and returns x.",
            [
                "zero_l2",
                "i32_const_0",
                "local_get_1",
                "for_lt_l3",
                "local_get_0",
                "local_get_3",
                "load_u8_idx",
                "acc_xor_l2",
                "for_end",
                "i32_const_0",
                "local_get_1",
                "for_lt_l3",
                "local_get_0",
                "local_get_3",
                "i32_add",
                "local_get_0",
                "local_get_3",
                "load_u8_idx",
                "local_get_2",
                *gc_t,
                "i32_xor",
                "i32_xor",
                "i32_store8_0",
                "for_end",
                "local_get_2",
                "return",
            ],
        )

    # Two-pass i32 slice: pass 1 computes sum or max, pass 2 counts elements > 0 & sums differences
    for k_add in (0, 1, 2, 5, 10):
        kc = _i32c(k_add)
        _add(
            "memory_i32",
            "multi_phase_and_2d_long",
            ["i32", "i32"],
            "i32",
            ["i32", "i32", "i32"],
            True,
            f"Two-pass i32 slice (ptr, len): pass 1 finds maximum element m (return 0 if len <= 0); pass 2 returns sum of (m - a[i] + {k_add}).",
            [
                "local_get_1",
                "i32_const_0",
                "i32_gt_s",
                "i32_eqz",
                "if_void",
                "i32_const_0",
                "return",
                "end",
                "local_get_0",
                "i32_load_0",
                "local_set_2",
                "i32_const_0",
                "local_get_1",
                "for_lt_l3",
                "local_get_0",
                "local_get_3",
                "load_i32_idx",
                "local_get_2",
                "i32_gt_s",
                "if_void",
                "local_get_0",
                "local_get_3",
                "load_i32_idx",
                "local_set_2",
                "end",
                "for_end",
                "i32_const_0",
                "local_set_4",
                "i32_const_0",
                "local_get_1",
                "for_lt_l3",
                "local_get_2",
                "local_get_0",
                "local_get_3",
                "load_i32_idx",
                "i32_sub",
                *([*kc, "i32_add"] if k_add else []),
                "local_get_4",
                "i32_add",
                "local_set_4",
                "for_end",
                "local_get_4",
                "return",
            ],
        )

    # ==================================================================
    # Family 5: `i32_i64_slice_scan_and_search` (i32/i64 array algorithms)
    # ==================================================================
    # i32 slice sum of abs, sum of squares, count in range, argmax, argmin, search, in-place mutate
    _add(
        "memory_i32",
        "i32_i64_slice_scan_and_search",
        ["i32", "i32"],
        "i32",
        ["i32", "i32"],
        True,
        "Compute the sum of absolute values of all i32 elements in slice (ptr, len).",
        [
            "zero_l2",
            "i32_const_0",
            "local_get_1",
            "for_lt_l3",
            "local_get_0",
            "local_get_3",
            "load_i32_idx",
            "i32_const_0",
            "i32_lt_s",
            "if_i32",
            "i32_const_0",
            "local_get_0",
            "local_get_3",
            "load_i32_idx",
            "i32_sub",
            "else",
            "local_get_0",
            "local_get_3",
            "load_i32_idx",
            "end",
            "acc_add_l2",
            "for_end",
            "local_get_2",
            "return",
        ],
    )
    for c_add in (0, 1, 2, 3, 5):
        cc = _i32c(c_add)
        _add(
            "memory_i32",
            "i32_i64_slice_scan_and_search",
            ["i32", "i32"],
            "i32",
            ["i32", "i32"],
            True,
            f"Sum (a[i] * a[i] + {c_add}) over i32 slice (ptr, len).",
            [
                "zero_l2",
                "i32_const_0",
                "local_get_1",
                "for_lt_l3",
                "local_get_0",
                "local_get_3",
                "load_i32_idx",
                "local_get_0",
                "local_get_3",
                "load_i32_idx",
                "i32_mul",
                *([*cc, "i32_add"] if c_add else []),
                "acc_add_l2",
                "for_end",
                "local_get_2",
                "return",
            ],
        )

    # argmax / argmin of i32 slice (ptr=0, len=1, best_val=2, best_idx=3, i=4)
    for cmp_tok, label in (
        ("i32_gt_s", "argmax (index of maximum)"),
        ("i32_lt_s", "argmin (index of minimum)"),
    ):
        for p in (
            f"Return {label} of i32 slice (ptr, len), or -1 if len <= 0.",
            f"Find the index of the {'largest' if cmp_tok == 'i32_gt_s' else 'smallest'} i32 element in (ptr, len); return -1 on empty slice.",
        ):
            _add(
                "memory_i32",
                "i32_i64_slice_scan_and_search",
                ["i32", "i32"],
                "i32",
                ["i32", "i32", "i32"],
                True,
                p,
                [
                    "local_get_1",
                    "i32_const_0",
                    "i32_gt_s",
                    "i32_eqz",
                    "if_void",
                    "i32_const_-1",
                    "return",
                    "end",
                    "local_get_0",
                    "i32_load_0",
                    "local_set_2",
                    "i32_const_0",
                    "local_set_3",
                    "i32_const_0",
                    "local_get_1",
                    "for_lt_l4",
                    "local_get_0",
                    "local_get_4",
                    "load_i32_idx",
                    "local_get_2",
                    cmp_tok,
                    "if_void",
                    "local_get_0",
                    "local_get_4",
                    "load_i32_idx",
                    "local_set_2",
                    "local_get_4",
                    "local_set_3",
                    "end",
                    "for_end",
                    "local_get_3",
                    "return",
                ],
            )

    # i32 slice first/last index of target & count matching threshold (ptr=0, len=1, target=2)
    for op_tok, desc in (
        ("i32_gt_s", "strictly greater than threshold"),
        ("i32_lt_s", "strictly less than threshold"),
        ("i32_eq", "equal to target"),
    ):
        _add(
            "memory_i32",
            "i32_i64_slice_scan_and_search",
            ["i32", "i32", "i32"],
            "i32",
            ["i32", "i32"],
            True,
            f"Count i32 elements in slice (ptr, len) {desc} (param 2).",
            [
                "i32_const_0",
                "local_set_3",
                "i32_const_0",
                "local_get_1",
                "for_lt_l4",
                "local_get_0",
                "local_get_4",
                "load_i32_idx",
                "local_get_2",
                op_tok,
                "local_get_3",
                "i32_add",
                "local_set_3",
                "for_end",
                "local_get_3",
                "return",
            ],
            arg1_is_len=True,
        )

    # i32 slice in-place mutation (scale, add, xor)
    for k in (2, 3, 4, 7, 15, 255):
        kc = _i32c(k)
        for op_tok, op_lbl in (
            ("i32_add", "add"),
            ("i32_mul", "multiply by"),
            ("i32_xor", "XOR with"),
        ):
            _add(
                "memory_i32",
                "i32_i64_slice_scan_and_search",
                ["i32", "i32"],
                "i32",
                ["i32"],
                True,
                f"In-place {op_lbl} {k} on every i32 element of slice (ptr, len) and return len.",
                [
                    "i32_const_0",
                    "local_get_1",
                    "for_lt_l2",
                    "local_get_0",
                    "local_get_2",
                    "i32_const_2",
                    "i32_shl",
                    "i32_add",
                    "local_get_0",
                    "local_get_2",
                    "load_i32_idx",
                    *kc,
                    op_tok,
                    "i32_store_0",
                    "for_end",
                    "local_get_1",
                    "return",
                ],
            )

    # i64 slice reductions (ptr=0, len=1, acc_i64=2, i_i32=3)
    for op_tok, desc in (
        ("i64_add", "sum"),
        ("i64_xor", "bitwise XOR"),
    ):
        for p in (
            f"Compute the wrapping i64 {desc} of all elements in i64 slice (ptr, len).",
            f"Reduce i64 buffer at ptr of length len using {desc}.",
        ):
            _add(
                "typed_i64",
                "i32_i64_slice_scan_and_search",
                ["i32", "i32"],
                "i64",
                ["i64", "i32"],
                True,
                p,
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
                    op_tok,
                    "local_set_2",
                    "for_end",
                    "local_get_2",
                    "return",
                ],
            )

    # i64 slice count positive / negative / even (returns i32)
    for cond_toks, desc in (
        (["i64_const_0", "i64_lt_s"], "strictly negative"),
        (["i64_const_1", "i64_and", "i32_wrap_i64"], "odd"),
        (["i64_const_1", "i64_and", "i32_wrap_i64", "i32_eqz"], "even"),
    ):
        _add(
            "typed_i64",
            "i32_i64_slice_scan_and_search",
            ["i32", "i32"],
            "i32",
            ["i32", "i32"],
            True,
            f"Count {desc} i64 elements in slice (ptr, len).",
            [
                "zero_l2",
                "i32_const_0",
                "local_get_1",
                "for_lt_l3",
                "local_get_0",
                "local_get_3",
                "load_i64_idx",
                *cond_toks,
                "acc_add_l2",
                "for_end",
                "local_get_2",
                "return",
            ],
        )

    # 4e. Deep 3-phase scalar loops & 2-pass min-max slice kernels (genuinely raw_len > 48!)
    for a1 in (1, 2, 3, 5):
        for b1 in (1, 2, 3, 4):
            a1c, b1c = _i32c(a1), _i32c(b1)
            for mod_k in (2, 3, 4, 5):
                mkc = _i32c(mod_k)
                # 3-phase scalar: phase 1 sums (a1*i + b1); phase 2 counts j where (j + s1) % mod_k == 0;
                # phase 3 XORs (k * b1 + s2) for k in 0..n; returns (s1 ^ s3) + s2
                toks_3p = [
                    "zero_l1",
                    "i32_const_0",
                    "local_get_0",
                    "for_lt_l2",
                    "local_get_2",
                    *a1c,
                    "i32_mul",
                    *b1c,
                    "i32_add",
                    "acc_add_l1",
                    "for_end",
                    "i32_const_0",
                    "local_set_3",
                    "i32_const_0",
                    "local_get_0",
                    "for_lt_l2",
                    "local_get_2",
                    "local_get_1",
                    "i32_add",
                    *mkc,
                    "i32_rem_u",
                    "i32_eqz",
                    "if_void",
                    "local_get_3",
                    "i32_const_1",
                    "i32_add",
                    "local_set_3",
                    "end",
                    "for_end",
                    "i32_const_0",
                    "local_set_4",
                    "i32_const_0",
                    "local_get_0",
                    "for_lt_l2",
                    "local_get_2",
                    *b1c,
                    "i32_mul",
                    "local_get_3",
                    "i32_add",
                    "local_get_4",
                    "i32_xor",
                    "local_set_4",
                    "for_end",
                    "local_get_1",
                    "local_get_4",
                    "i32_xor",
                    "local_get_3",
                    "i32_add",
                    "return",
                ]
                for p in (
                    (
                        f"Three-phase loop over 0..n: (1) s1 = sum({a1}*i + {b1}); "
                        f"(2) s2 = count of j with (j + s1) % {mod_k} == 0; "
                        f"(3) s3 = XOR of ({b1}*k + s2); return (s1 ^ s3) + s2."
                    ),
                    (
                        f"Run three sequential 0..n passes: sum {a1}*i+{b1} into s1, count (j+s1)%{mod_k}==0 into s2, "
                        f"XOR {b1}*k+s2 into s3, then return (s1 ^ s3) + s2."
                    ),
                ):
                    _add(
                        "loop_i32",
                        "multi_phase_and_2d_long",
                        ["i32"],
                        "i32",
                        ["i32", "i32", "i32", "i32"],
                        False,
                        p,
                        toks_3p,
                    )

    # 2-pass byte slice min+max -> return (max - min) * c + count_above_min
    for c_mul in (1, 2, 3, 4, 5, 7, 8):
        cmc = _i32c(c_mul)
        toks_mm2 = [
            "local_get_1",
            "i32_const_0",
            "i32_gt_s",
            "i32_eqz",
            "if_void",
            "i32_const_0",
            "return",
            "end",
            "local_get_0",
            "i32_load8_u_0",
            "local_set_2",
            "local_get_0",
            "i32_load8_u_0",
            "local_set_3",
            "i32_const_0",
            "local_get_1",
            "for_lt_l4",
            "local_get_0",
            "local_get_4",
            "load_u8_idx",
            "local_get_2",
            "i32_lt_u",
            "if_void",
            "local_get_0",
            "local_get_4",
            "load_u8_idx",
            "local_set_2",
            "end",
            "local_get_0",
            "local_get_4",
            "load_u8_idx",
            "local_get_3",
            "i32_gt_u",
            "if_void",
            "local_get_0",
            "local_get_4",
            "load_u8_idx",
            "local_set_3",
            "end",
            "for_end",
            "i32_const_0",
            "local_set_5",
            "i32_const_0",
            "local_get_1",
            "for_lt_l4",
            "local_get_0",
            "local_get_4",
            "load_u8_idx",
            "local_get_2",
            "i32_gt_u",
            "if_void",
            "local_get_5",
            "i32_const_1",
            "i32_add",
            "local_set_5",
            "end",
            "for_end",
            "local_get_3",
            "local_get_2",
            "i32_sub",
            *cmc,
            "i32_mul",
            "local_get_5",
            "i32_add",
            "return",
        ]
        for p in (
            f"Two-pass u8 slice (ptr, len): pass 1 finds min and max bytes; pass 2 counts bytes strictly > min; return (max - min) * {c_mul} + count (0 if empty).",
            f"For byte slice (ptr, len), find min and max in pass 1, count bytes > min in pass 2, return {c_mul}*(max-min) + count (0 when empty).",
        ):
            _add(
                "memory_i32",
                "multi_phase_and_2d_long",
                ["i32", "i32"],
                "i32",
                ["i32", "i32", "i32", "i32"],
                True,
                p,
                toks_mm2,
            )

    # Extra i64 bit hacks & mixing
    for sh in (1, 2, 3, 4, 8, 16):
        sh_tok = [
            "local_get_0",
            "i64_const_1",
            "i64_add",
            "local_get_0",
            "i64_xor",
        ]
        _add(
            "typed_i64",
            "bit_hacks_and_mask_math",
            ["i64"],
            "i64",
            [],
            False,
            f"Clear the lowest set bit of i64 x and XOR with {sh}: (x & (x - 1)) ^ {sh}.",
            [
                "local_get_0",
                "local_get_0",
                "i64_const_1",
                "i64_sub",
                "i64_and",
                *_i32c(sh),
                "i64_extend_i32_s",
                "i64_xor",
                "return",
            ],
        )
        _add(
            "typed_i64",
            "bit_hacks_and_mask_math",
            ["i64"],
            "i64",
            [],
            False,
            f"Isolate lowest set bit of i64 x and add {sh}: (x & -x) + {sh}.",
            [
                "local_get_0",
                "i64_const_0",
                "local_get_0",
                "i64_sub",
                "i64_and",
                *_i32c(sh),
                "i64_extend_i32_s",
                "i64_add",
                "return",
            ],
        )
        _add(
            "typed_i64",
            "bit_hacks_and_mask_math",
            ["i64", "i64"],
            "i64",
            [],
            False,
            f"Compute 64-bit hash mix ((a ^ b) * {sh}) + (a & b).",
            [
                "local_get_0",
                "local_get_1",
                "i64_xor",
                *_i32c(sh),
                "i64_extend_i32_s",
                "i64_mul",
                "local_get_0",
                "local_get_1",
                "i64_and",
                "i64_add",
                "return",
            ],
        )
        _ = sh_tok

    # Extra i32/i64 slice algorithms: first/last index, weighted sum, rolling hash, range count, in-place param ops
    for p in (
        "Return first index of target in i32 slice (ptr, len, target), or -1 if not found.",
        "Linear search i32 buffer (ptr, len) for target and return first matching index or -1.",
    ):
        _add(
            "memory_i32",
            "i32_i64_slice_scan_and_search",
            ["i32", "i32", "i32"],
            "i32",
            ["i32", "i32"],
            True,
            p,
            [
                "i32_const_0",
                "local_get_1",
                "for_lt_l4",
                "local_get_0",
                "local_get_4",
                "load_i32_idx",
                "local_get_2",
                "i32_eq",
                "if_void",
                "local_get_4",
                "return",
                "end",
                "for_end",
                "i32_const_-1",
                "return",
            ],
            arg1_is_len=True,
        )
    for p in (
        "Return last index of target in i32 slice (ptr, len, target), or -1 if not found.",
        "Search i32 slice (ptr, len) for the final occurrence of target, returning index or -1.",
    ):
        _add(
            "memory_i32",
            "i32_i64_slice_scan_and_search",
            ["i32", "i32", "i32"],
            "i32",
            ["i32", "i32"],
            True,
            p,
            [
                "i32_const_-1",
                "local_set_3",
                "i32_const_0",
                "local_get_1",
                "for_lt_l4",
                "local_get_0",
                "local_get_4",
                "load_i32_idx",
                "local_get_2",
                "i32_eq",
                "if_void",
                "local_get_4",
                "local_set_3",
                "end",
                "for_end",
                "local_get_3",
                "return",
            ],
            arg1_is_len=True,
        )

    for mul, seed_c in ((3, 0), (5, 1), (7, 13), (11, 0), (17, 3), (31, 7)):
        mc = _i32c(mul)
        sc = _i32c(seed_c)
        _add(
            "memory_i32",
            "i32_i64_slice_scan_and_search",
            ["i32", "i32"],
            "i32",
            ["i32", "i32"],
            True,
            f"Compute rolling hash h = h * {mul} + a[i] (initial h = {seed_c}) over i32 slice (ptr, len).",
            [
                *sc,
                "local_set_2",
                "i32_const_0",
                "local_get_1",
                "for_lt_l3",
                "local_get_2",
                *mc,
                "i32_mul",
                "local_get_0",
                "local_get_3",
                "load_i32_idx",
                "i32_add",
                "local_set_2",
                "for_end",
                "local_get_2",
                "return",
            ],
        )

    for c_off in (1, 2, 3, 5, 8):
        coc = _i32c(c_off)
        _add(
            "memory_i32",
            "i32_i64_slice_scan_and_search",
            ["i32", "i32"],
            "i32",
            ["i32", "i32"],
            True,
            f"Compute weighted i32 slice sum sum((i + {c_off}) * a[i]) over (ptr, len).",
            [
                "zero_l2",
                "i32_const_0",
                "local_get_1",
                "for_lt_l3",
                "local_get_3",
                *coc,
                "i32_add",
                "local_get_0",
                "local_get_3",
                "load_i32_idx",
                "i32_mul",
                "acc_add_l2",
                "for_end",
                "local_get_2",
                "return",
            ],
        )

    for op_tok, op_desc in (
        ("i32_add", "add val to"),
        ("i32_mul", "multiply by val"),
        ("i32_xor", "XOR with val"),
        ("i32_and", "bitwise AND with val"),
    ):
        for p in (
            f"In mutable i32 slice (ptr, len, val), {op_desc} every element in place and return len.",
            f"Mutate i32 array (ptr, len) in place: {op_desc} param 2, returning len.",
        ):
            _add(
                "memory_i32",
                "i32_i64_slice_scan_and_search",
                ["i32", "i32", "i32"],
                "i32",
                ["i32"],
                True,
                p,
                [
                    "i32_const_0",
                    "local_get_1",
                    "for_lt_l3",
                    "local_get_0",
                    "local_get_3",
                    "i32_const_2",
                    "i32_shl",
                    "i32_add",
                    "local_get_0",
                    "local_get_3",
                    "load_i32_idx",
                    "local_get_2",
                    op_tok,
                    "i32_store_0",
                    "for_end",
                    "local_get_1",
                    "return",
                ],
                arg1_is_len=True,
            )

    # i64 slice max/min & masked sum
    for cmp_tok, label in (("i64_lt_s", "minimum"),):
        _add(
            "typed_i64",
            "i32_i64_slice_scan_and_search",
            ["i32", "i32"],
            "i64",
            ["i64", "i32"],
            True,
            f"Find the {label} signed i64 element in slice (ptr, len), returning 0 if len <= 0.",
            [
                "local_get_1",
                "i32_const_0",
                "i32_gt_s",
                "i32_eqz",
                "if_void",
                "i64_const_0",
                "return",
                "end",
                "local_get_0",
                "i64_load_0",
                "local_set_2",
                "i32_const_0",
                "local_get_1",
                "for_lt_l3",
                "local_get_0",
                "local_get_3",
                "load_i64_idx",
                "local_get_2",
                cmp_tok,
                "if_void",
                "local_get_0",
                "local_get_3",
                "load_i64_idx",
                "local_set_2",
                "end",
                "for_end",
                "local_get_2",
                "return",
            ],
        )
    for mask_k in (7, 15, 31, 63, 255):
        _add(
            "typed_i64",
            "i32_i64_slice_scan_and_search",
            ["i32", "i32"],
            "i64",
            ["i64", "i32"],
            True,
            f"Sum (a[i] & {mask_k}) over all elements of i64 slice (ptr, len).",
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
                *_i32c(mask_k),
                "i64_extend_i32_s",
                "i64_and",
                "i64_add",
                "local_set_2",
                "for_end",
                "local_get_2",
                "return",
            ],
        )

    rng.shuffle(cands)
    return cands


def main() -> None:
    parser = argparse.ArgumentParser(description="Prepare surgical v17 SFT + template RL corpus")
    parser.add_argument("--v16-dir", type=Path, default=DEFAULT_V16_DIR)
    parser.add_argument("--out-dir", type=Path, default=DEFAULT_OUT_DIR)
    parser.add_argument("--binary", type=Path, default=ROOT / "target" / "release" / "manifold")
    parser.add_argument("--seed", type=int, default=17042)
    args = parser.parse_args()

    t0 = time.perf_counter()
    rng = random.Random(args.seed)
    forb_p, forb_t, forb_d = _load_all_eval_exclusions()
    raw_forb_d = {d for _, d in forb_d}
    print(
        f"Loaded 6-suite eval exclusions: prompts={len(forb_p)} tokens={len(forb_t)} digests={len(forb_d)}"
    )

    # 1. Load verified v16 base splits
    v16_train = [
        json.loads(line)
        for line in (args.v16_dir / "v16_sft_train.jsonl").read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    v16_val = [
        json.loads(line)
        for line in (args.v16_dir / "v16_sft_val.jsonl").read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    v16_rl = [
        json.loads(line)
        for line in (args.v16_dir / "v16_template_rl_train.jsonl")
        .read_text(encoding="utf-8")
        .splitlines()
        if line.strip()
    ]
    print(f"Loaded v16 base: train={len(v16_train)} val={len(v16_val)} template_rl={len(v16_rl)}")

    # 2. Generate and verify surgical v17 candidates
    raw_cands = _generate_v17_candidates(args.seed)
    print(f"Generated {len(raw_cands)} unique v17 surgical candidates")

    new_verified: list[dict[str, Any]] = []
    drops = collections.Counter()
    with (
        MaskOracle(binary=args.binary, max_body_tokens=MAX_SEQ_LEN, max_control_depth=6) as oracle,
        ManifoldClient(binary=args.binary) as mc,
    ):
        for i, c in enumerate(raw_cands):
            pl = c["prompt"].strip().lower()
            tk = tuple(c["tok_names"])
            if pl in forb_p:
                drops["eval_prompt"] += 1
                continue
            if tk in forb_t:
                drops["eval_tok"] += 1
                continue
            mod = _decode_mod(
                oracle,
                c["tok_names"],
                param_types=c["param_types"],
                result_type=c["result_type"],
                locs=c["locals"],
                has_memory=c["has_memory"],
                helpers=c["helpers"] or None,
                imports=c["imports"] or None,
            )
            if mod is None:
                drops["oracle_decode"] += 1
                continue
            cases = _make_cases_v16(mc, mod, c, seed=args.seed + i * 37)
            if not cases or not _verify_passes(mc, mod, cases):
                drops["exec_verify"] += 1
                continue
            dig = _canonical_behavior_digest(c["sig_id"], cases)
            if (int(c["sig_id"]), dig) in forb_d or dig in raw_forb_d:
                drops["eval_digest"] += 1
                continue
            row = {k: v for k, v in c.items() if k not in ("two_ptr", "arg1_is_len")}
            row["cases"] = cases
            row["digest"] = dig
            new_verified.append(row)

    print(f"v17 synth verified {len(new_verified)}/{len(raw_cands)} | drops={dict(drops)}")

    # 3. Split v17 verified rows cleanly: 82% SFT, ~8% extra val, ~10% token-disjoint template RL
    v16_val_p = {str(r["prompt"]).strip().lower() for r in v16_val} | {
        str(r["prompt"]).strip().lower() for r in v16_rl
    }
    v16_train_t = {tuple(r["tok_names"]) for r in v16_train}

    groups_by_fam: dict[str, dict[tuple[str, ...], list[dict[str, Any]]]] = collections.defaultdict(
        lambda: collections.defaultdict(list)
    )
    for r in new_verified:
        if r["prompt"].lower() in v16_val_p:
            continue
        groups_by_fam[r["family"]][tuple(r["tok_names"])].append(r)

    new_sft_unique: list[dict[str, Any]] = []
    extra_sft_val: list[dict[str, Any]] = []
    extra_rl_raw: list[dict[str, Any]] = []

    for _fam, tmap in sorted(groups_by_fam.items()):
        tkeys = list(tmap.keys())
        rng.shuffle(tkeys)
        tkeys.sort(key=lambda tk: 0 if tk in v16_train_t else 1)
        n_k = len(tkeys)
        n_sft = int(n_k * 0.82)
        n_sv = max(4, min(25, int(n_k * 0.08)))
        for tk in tkeys[:n_sft]:
            new_sft_unique.extend(tmap[tk])
        rem = tkeys[n_sft:]
        rng.shuffle(rem)
        for tk in rem[:n_sv]:
            extra_sft_val.append(tmap[tk][0])
        for tk in rem[n_sv:]:
            extra_rl_raw.append(tmap[tk][0])

    rng.shuffle(extra_sft_val)
    extra_sft_val = extra_sft_val[:120]
    val_p_all = {str(r["prompt"]).strip().lower() for r in v16_val} | {
        str(r["prompt"]).strip().lower() for r in extra_sft_val
    }
    rl_p_existing = {str(r["prompt"]).strip().lower() for r in v16_rl}
    extra_rl_clean: list[dict[str, Any]] = []
    seen_rl_p = set(rl_p_existing)
    rng.shuffle(extra_rl_raw)
    for r in extra_rl_raw:
        pl = str(r["prompt"]).strip().lower()
        if pl in val_p_all or pl in seen_rl_p:
            continue
        seen_rl_p.add(pl)
        extra_rl_clean.append(r)
        if len(extra_rl_clean) >= 180:
            break

    # Combine with v16_rl while keeping strict prompt+token disjointness from SFT train & val
    v16_rl_clean = [r for r in v16_rl if str(r["prompt"]).strip().lower() not in val_p_all]
    template_rl = v16_rl_clean + extra_rl_clean
    reserved_p = (
        {str(r["prompt"]).strip().lower() for r in v16_val}
        | {str(r["prompt"]).strip().lower() for r in extra_sft_val}
        | {str(r["prompt"]).strip().lower() for r in template_rl}
    )
    reserved_t = {tuple(r["tok_names"]) for r in template_rl}

    sft_base = [
        r
        for r in v16_train
        if str(r["prompt"]).strip().lower() not in reserved_p
        and tuple(r["tok_names"]) not in reserved_t
    ]
    new_sft_clean = [
        r
        for r in new_sft_unique
        if str(r["prompt"]).strip().lower() not in reserved_p
        and tuple(r["tok_names"]) not in reserved_t
    ]

    # Balanced upsampling of our 5 high-impact surgical families (3x for f32/slice/multi-phase, 2x for bit/i32-i64)
    new_sft_up: list[dict[str, Any]] = []
    for r in new_sft_clean:
        fam = r["family"]
        mult = (
            3
            if fam
            in ("f32_i64_comp_helpers", "byte_slice_read_mutate_rich", "multi_phase_and_2d_long")
            else 2
        )
        new_sft_up.extend([r] * mult)

    sft_train = sft_base + new_sft_up
    rng.shuffle(sft_train)
    sft_val = list(v16_val) + extra_sft_val

    _audit_v16_splits(sft_train, sft_val, template_rl, forb_p, forb_t, forb_d)

    args.out_dir.mkdir(parents=True, exist_ok=True)
    for fname, rows in (
        ("v17_sft_train.jsonl", sft_train),
        ("v17_sft_val.jsonl", sft_val),
        ("v17_template_rl_train.jsonl", template_rl),
    ):
        with (args.out_dir / fname).open("w", encoding="utf-8") as fh:
            for r in rows:
                fh.write(json.dumps(r, separators=(",", ":")) + "\n")

    summary = {
        "schema_version": 1,
        "v17_synth_verified_unique": len(new_verified),
        "v17_synth_by_family": dict(
            sorted(collections.Counter(r["family"] for r in new_verified).items())
        ),
        "sft_train_rows": len(sft_train),
        "sft_train_unique_prompts": len({str(r["prompt"]).strip().lower() for r in sft_train}),
        "sft_train_by_source": dict(collections.Counter(r.get("source") for r in sft_train)),
        "sft_train_raw_gt_48": sum(1 for r in sft_train if int(r.get("raw_len", 0)) > 48),
        "sft_val_rows": len(sft_val),
        "template_rl_rows": len(template_rl),
        "elapsed_s": round(time.perf_counter() - t0, 2),
    }
    (args.out_dir / "v17_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
