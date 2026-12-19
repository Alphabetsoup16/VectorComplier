#!/usr/bin/env python3
"""Prepare surgical `v18` SFT corpus & template RL bank on top of verified `v17`.

Combines:
  1. Verified `v17` base splits (`v17_sft_train.jsonl`, `v17_sft_val.jsonl`, `v17_template_rl_train.jsonl`),
  2. Self-distilled `ReST-EM` trajectories harvested locally from `v17` `FLEx-Bo4`
     (`v18_rest_em_harvest.jsonl`, upsampled `3x`),
  3. 6 surgical canonical Macro-IR families closing `iter_loops_classic` (`3/20`) and
     `multi_loop_long` (`1/20`, `long_gt_48 = 1/23`) without touching any eval prompt/token/digest:
       - `one_local_while_loops` (`locs=["i32"]`)
       - `classic_2loc_iter_recurrences` (`locs=["i32","i32"]`)
       - `rolling_state_4loc_recurrences` (`locs=["i32","i32","i32","i32"]`)
       - `outer_plus_inner_bit_loops` (`locs=["i32","i32","i32","i32"]`, `raw_len > 48`)
       - `outer_plus_inner_trial_div_loops` (`locs=["i32","i32","i32","i32"]`, `raw_len > 48`)
       - `nested_2d_compound_long` (`locs=["i32","i32","i32"]`, `raw_len > 48`)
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

from distill_rust_wasm_corpus import _load_all_eval_exclusions, _typed_sig_id  # noqa: E402
from macro_ir_codec import compress_to_macro_tokens  # noqa: E402
from prep_v15_corpus import _decode_mod, _verify_passes  # noqa: E402
from prep_v16_corpus import _audit_v16_splits, _make_cases_v16  # noqa: E402
from prep_v17_corpus import _i32c  # noqa: E402
from train_typed_v2 import TYPED_NAME_TO_ID, _canonical_behavior_digest  # noqa: E402
from vectorcompiler import ManifoldClient, MaskOracle  # noqa: E402

DEFAULT_V17_DIR = Path("/tmp/vc-cache/v18_tmp/v17")
DEFAULT_HARVEST = Path("/tmp/vc-cache/v18_tmp/v18_rest_em_harvest.jsonl")
DEFAULT_OUT_DIR = Path("/tmp/vc-cache/v18")
MAX_SEQ_LEN = 128

_V18_FAMILIES = frozenset(
    {
        "one_local_while_loops",
        "classic_2loc_iter_recurrences",
        "rolling_state_4loc_recurrences",
        "outer_plus_inner_bit_loops",
        "outer_plus_inner_trial_div_loops",
        "nested_2d_compound_long",
    }
)


def _generate_v18_candidates(seed: int) -> list[dict[str, Any]]:
    rng = random.Random(seed)
    cands: list[dict[str, Any]] = []
    seen_p: set[str] = set()

    def _add(
        category: str,
        family: str,
        ptypes: list[str],
        rtype: str,
        locs: list[str],
        prompt: str,
        toks: list[str],
    ) -> None:
        pl = prompt.strip().lower()
        if pl in seen_p:
            return
        mac = compress_to_macro_tokens(toks, param_types=ptypes, locs=locs, has_memory=False)
        if not mac or len(mac) > MAX_SEQ_LEN or not all(t in TYPED_NAME_TO_ID for t in mac):
            return
        seen_p.add(pl)
        cands.append(
            {
                "category": category,
                "family": family,
                "source": "v18_clean_synth",
                "param_types": ptypes,
                "result_type": rtype,
                "locals": locs,
                "has_memory": False,
                "memory_pages": None,
                "helpers": [],
                "imports": [],
                "sig_id": _typed_sig_id(ptypes, rtype, False, bool(locs)),
                "prompt": prompt.strip(),
                "tok_names": mac,
                "ids": [TYPED_NAME_TO_ID[t] for t in mac],
                "raw_len": len(toks),
                "macro_len": len(mac),
            }
        )

    # ==================================================================
    # 1. `one_local_while_loops` (locs=["i32"])
    # ==================================================================
    for sh in (1, 2, 3, 4):
        sc = _i32c(sh)
        for p in (
            f"Count how many unsigned right shifts by {sh} are needed to reduce x to 0.",
            f"Iteratively shift unsigned i32 x right by {sh} bits until zero and return the step count.",
        ):
            _add(
                "loop_i32",
                "one_local_while_loops",
                ["i32"],
                "i32",
                ["i32"],
                p,
                [
                    "zero_l1",
                    "block_void",
                    "loop_void",
                    "local_get_0",
                    "i32_eqz",
                    "br_if_1",
                    "local_get_0",
                    *sc,
                    "i32_shr_u",
                    "local_set_0",
                    "local_get_1",
                    "i32_const_1",
                    "i32_add",
                    "local_set_1",
                    "i32_const_1",
                    "br_if_0",
                    "end",
                    "end",
                    "local_get_1",
                    "return",
                ],
            )
    for mult in (1, 2, 3, 5, 7):
        mc = _i32c(mult)
        for add_c in (0, 1, 2, 4):
            ac = _i32c(add_c)
            expr = (
                ["local_get_0", *mc, "i32_mul", *ac, "i32_add"]
                if add_c
                else ["local_get_0", *mc, "i32_mul"]
            )
            _add(
                "loop_i32",
                "one_local_while_loops",
                ["i32"],
                "i32",
                ["i32"],
                f"Countdown loop while n > 0: accumulate ({mult}*n + {add_c}) and decrement n by 1.",
                [
                    "zero_l1",
                    "block_void",
                    "loop_void",
                    "local_get_0",
                    "i32_const_0",
                    "i32_gt_s",
                    "i32_eqz",
                    "br_if_1",
                    *expr,
                    "acc_add_l1",
                    "local_get_0",
                    "i32_const_1",
                    "i32_sub",
                    "local_set_0",
                    "i32_const_1",
                    "br_if_0",
                    "end",
                    "end",
                    "local_get_1",
                    "return",
                ],
            )
    for bias in (0, 1, 2, 3, 5):
        bc = _i32c(bias)
        _add(
            "loop_i32",
            "one_local_while_loops",
            ["i32"],
            "i32",
            ["i32"],
            f"Count set bits in i32 x using Kernighan's x &= x - 1 loop, then add {bias}.",
            [
                *bc,
                "local_set_1",
                "block_void",
                "loop_void",
                "local_get_0",
                "i32_eqz",
                "br_if_1",
                "local_get_0",
                "local_get_0",
                "i32_const_1",
                "i32_sub",
                "i32_and",
                "local_set_0",
                "local_get_1",
                "i32_const_1",
                "i32_add",
                "local_set_1",
                "i32_const_1",
                "br_if_0",
                "end",
                "end",
                "local_get_1",
                "return",
            ],
        )

    # 1-local trailing-zero count, odd countdown sum, base-10 digit sum
    for p, toks in (
        (
            "Count trailing zero bits of unsigned i32 x iteratively (return 32 if x == 0).",
            [
                "local_get_0",
                "i32_eqz",
                "if_i32",
                *_i32c(32),
                "else",
                "zero_l1",
                "block_void",
                "loop_void",
                "local_get_0",
                "i32_const_1",
                "i32_and",
                "br_if_1",
                "local_get_0",
                "i32_const_1",
                "i32_shr_u",
                "local_set_0",
                "local_get_1",
                "i32_const_1",
                "i32_add",
                "local_set_1",
                "i32_const_1",
                "br_if_0",
                "end",
                "end",
                "local_get_1",
                "end",
                "return",
            ],
        ),
        (
            "Sum consecutive integers counting down from n to 1 while n > 0 (0 if n <= 0).",
            [
                "zero_l1",
                "block_void",
                "loop_void",
                "local_get_0",
                "i32_const_0",
                "i32_gt_s",
                "i32_eqz",
                "br_if_1",
                "local_get_0",
                "acc_add_l1",
                "local_get_0",
                "i32_const_1",
                "i32_sub",
                "local_set_0",
                "i32_const_1",
                "br_if_0",
                "end",
                "end",
                "local_get_1",
                "return",
            ],
        ),
    ):
        _add("loop_i32", "one_local_while_loops", ["i32"], "i32", ["i32"], p, toks)

    # Countdown factorial & power variants (1-local)
    for k_mul in (1, 2, 3, 4):
        kmc = _i32c(k_mul)
        _add(
            "loop_i32",
            "one_local_while_loops",
            ["i32"],
            "i32",
            ["i32"],
            f"Starting from acc = 1, while n > 0 multiply acc by (n * {k_mul}) and decrement n.",
            [
                "i32_const_1",
                "local_set_1",
                "block_void",
                "loop_void",
                "local_get_0",
                "i32_const_0",
                "i32_gt_s",
                "i32_eqz",
                "br_if_1",
                "local_get_1",
                "local_get_0",
                *kmc,
                "i32_mul",
                "i32_mul",
                "local_set_1",
                "local_get_0",
                "i32_const_1",
                "i32_sub",
                "local_set_0",
                "i32_const_1",
                "br_if_0",
                "end",
                "end",
                "local_get_1",
                "return",
            ],
        )

    # ==================================================================
    # 2. `classic_2loc_iter_recurrences` (locs=["i32","i32"])
    # ==================================================================
    # Classic 1..=n iterative sums of squares/cubes/quartic-like/step-k
    for c_scale in (1, 2, 3, 4, 5):
        cc = _i32c(c_scale)
        for c_off in (0, 1, 2, 3):
            oc = _i32c(c_off)
            tail = [*oc, "i32_add"] if c_off else []
            _add(
                "loop_i32",
                "classic_2loc_iter_recurrences",
                ["i32"],
                "i32",
                ["i32", "i32"],
                f"Iteratively compute sum for i = 1..=n of ({c_scale}*i*i + {c_off}) (0 if n <= 0).",
                [
                    "zero_l1",
                    "i32_const_1",
                    "local_get_0",
                    "i32_const_1",
                    "i32_add",
                    "for_lt_l2",
                    "local_get_2",
                    "local_get_2",
                    "i32_mul",
                    *cc,
                    "i32_mul",
                    *tail,
                    "acc_add_l1",
                    "for_end",
                    "local_get_1",
                    "return",
                ],
            )
            _add(
                "loop_i32",
                "classic_2loc_iter_recurrences",
                ["i32"],
                "i32",
                ["i32", "i32"],
                f"Iteratively compute sum for i = 1..=n of ({c_scale}*i*i*i + {c_off}) (0 if n <= 0).",
                [
                    "zero_l1",
                    "i32_const_1",
                    "local_get_0",
                    "i32_const_1",
                    "i32_add",
                    "for_lt_l2",
                    "local_get_2",
                    "local_get_2",
                    "i32_mul",
                    "local_get_2",
                    "i32_mul",
                    *cc,
                    "i32_mul",
                    *tail,
                    "acc_add_l1",
                    "for_end",
                    "local_get_1",
                    "return",
                ],
            )

    # Iterative products / falling-factorial-like loops (locs=["i32","i32"])
    for add_i in (0, 1, 2, 3):
        aic = _i32c(add_i)
        term = ["local_get_2", *aic, "i32_add"] if add_i else ["local_get_2"]
        for p in (
            f"Compute wrapping iterative product of (i + {add_i}) for i = 1..=n (1 if n <= 0).",
            f"Multiply acc starting at 1 by (i + {add_i}) for each i from 1 to n inclusive.",
        ):
            _add(
                "loop_i32",
                "classic_2loc_iter_recurrences",
                ["i32"],
                "i32",
                ["i32", "i32"],
                p,
                [
                    "i32_const_1",
                    "local_set_1",
                    "i32_const_1",
                    "local_get_0",
                    "i32_const_1",
                    "i32_add",
                    "for_lt_l2",
                    "local_get_1",
                    *term,
                    "i32_mul",
                    "local_set_1",
                    "for_end",
                    "local_get_1",
                    "return",
                ],
            )

    # 2-param iterative power variants: (base, exp) -> base^exp * scale + offset
    for scale, off in ((1, 0), (1, 1), (2, 0), (3, 1), (1, 5), (2, 3)):
        sc_t, off_t = _i32c(scale), _i32c(off)
        ret_expr = ["local_get_2"]
        if scale != 1:
            ret_expr.extend([*sc_t, "i32_mul"])
        if off:
            ret_expr.extend([*off_t, "i32_add"])
        _add(
            "loop_i32",
            "classic_2loc_iter_recurrences",
            ["i32", "i32"],
            "i32",
            ["i32", "i32"],
            f"Iteratively compute wrapping (a^b) * {scale} + {off} for non-negative b (b <= 0 gives {scale + off}).",
            [
                "i32_const_1",
                "local_set_2",
                "i32_const_0",
                "local_get_1",
                "for_lt_l3",
                "local_get_2",
                "local_get_0",
                "i32_mul",
                "local_set_2",
                "for_end",
                *ret_expr,
                "return",
            ],
        )

    # Step-k loop & subtraction-GCD & divisor count (2 locals)
    for step_k in (2, 3, 4, 5):
        skc = _i32c(step_k)
        _add(
            "loop_i32",
            "classic_2loc_iter_recurrences",
            ["i32"],
            "i32",
            ["i32", "i32"],
            f"Sum integers starting at 1 and stepping by {step_k} while i <= n.",
            [
                "zero_l1",
                "i32_const_1",
                "local_set_2",
                "block_void",
                "loop_void",
                "local_get_2",
                "local_get_0",
                "i32_gt_s",
                "br_if_1",
                "local_get_2",
                "acc_add_l1",
                "local_get_2",
                *skc,
                "i32_add",
                "local_set_2",
                "i32_const_1",
                "br_if_0",
                "end",
                "end",
                "local_get_1",
                "return",
            ],
        )

    for bias in (0, 1, 2, 3):
        bc = _i32c(bias)
        ret = ["local_get_2", *bc, "i32_add"] if bias else ["local_get_2"]
        _add(
            "loop_i32",
            "classic_2loc_iter_recurrences",
            ["i32"],
            "i32",
            ["i32", "i32"],
            f"Count positive divisors d in 1..=n where (n as u32 % d) == 0, then add {bias}.",
            [
                "local_get_0",
                "i32_const_0",
                "i32_gt_s",
                "i32_eqz",
                "if_i32",
                *bc,
                "else",
                "zero_l2",
                "i32_const_1",
                "local_set_1",
                "block_void",
                "loop_void",
                "local_get_1",
                "local_get_0",
                "i32_gt_s",
                "br_if_1",
                "local_get_0",
                "local_get_1",
                "i32_rem_u",
                "i32_eqz",
                "acc_add_l2",
                "local_get_1",
                "i32_const_1",
                "i32_add",
                "local_set_1",
                "i32_const_1",
                "br_if_0",
                "end",
                "end",
                *ret,
                "end",
                "return",
            ],
        )

    # ==================================================================
    # 3. `rolling_state_4loc_recurrences` (locs=["i32","i32","i32","i32"])
    # ==================================================================
    # (a, b) -> (b, c1*a + c2*b + c3) for varied (a0, b0, c1, c2, c3)
    for a0, b0 in ((0, 1), (1, 1), (2, 1), (1, 2), (0, 2), (3, 1)):
        for c1, c2, c3 in (
            (1, 1, 0),
            (1, 2, 0),
            (2, 1, 0),
            (1, 1, 1),
            (1, 3, 0),
            (2, 2, 1),
            (3, 1, 0),
        ):
            a0c, b0c, c1c, c2c, c3c = _i32c(a0), _i32c(b0), _i32c(c1), _i32c(c2), _i32c(c3)
            t1 = ["local_get_1", *c1c, "i32_mul"] if c1 != 1 else ["local_get_1"]
            t2 = ["local_get_2", *c2c, "i32_mul"] if c2 != 1 else ["local_get_2"]
            t_sum = [*t1, *t2, "i32_add"]
            if c3:
                t_sum.extend([*c3c, "i32_add"])
            toks_rec = [
                "local_get_0",
                "i32_const_0",
                "i32_gt_s",
                "i32_eqz",
                "if_i32",
                *a0c,
                "else",
                *a0c,
                "local_set_1",
                *b0c,
                "local_set_2",
                "i32_const_0",
                "local_get_0",
                "for_lt_l3",
                *t_sum,
                "local_set_4",
                "local_get_2",
                "local_set_1",
                "local_get_4",
                "local_set_2",
                "for_end",
                "local_get_1",
                "end",
                "return",
            ]
            for p in (
                (
                    f"Iteratively compute term n of linear recurrence r(0)={a0}, r(1)={b0}, "
                    f"r(k+2) = {c1}*r(k) + {c2}*r(k+1) + {c3} (wrapping i32, r(0) for n<=0)."
                ),
                (
                    f"Run n-step rolling state (a,b) from ({a0},{b0}) updating "
                    f"(a,b) <- (b, {c1}*a + {c2}*b + {c3}); return a."
                ),
            ):
                _add(
                    "loop_i32",
                    "rolling_state_4loc_recurrences",
                    ["i32"],
                    "i32",
                    ["i32", "i32", "i32", "i32"],
                    p,
                    toks_rec,
                )

    # ==================================================================
    # 4. `outer_plus_inner_bit_loops` (locs=["i32","i32","i32","i32"], raw_len > 48)
    # ==================================================================
    # Outer i = 1..=n (for_le_l3 or i+1 for_lt_l3), inner while bit-count of x=i -> accumulate
    for mod_k in (1, 2, 3, 4, 5, 7):
        mkc = _i32c(mod_k)
        for add_w in (0, 1, 2):
            awc = _i32c(add_w)
            if mod_k == 1:
                weight = ["i32_const_1", *awc, "i32_add"] if add_w else ["i32_const_1"]
                w_desc = f"{1 + add_w}"
            else:
                weight = (
                    ["local_get_2", *mkc, "i32_rem_u", *awc, "i32_add"]
                    if add_w
                    else ["local_get_2", *mkc, "i32_rem_u"]
                )
                w_desc = f"((i % {mod_k}) + {add_w})" if add_w else f"(i % {mod_k})"
            toks_pc = [
                "zero_l1",
                "i32_const_1",
                "local_get_0",
                "for_le_l3",
                "local_get_3",
                "local_set_2",
                "i32_const_0",
                "local_set_4",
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
                "local_get_4",
                "i32_const_1",
                "i32_add",
                "local_set_4",
                "i32_const_1",
                "br_if_0",
                "end",
                "end",
                "local_get_3",
                "local_set_2",
                "local_get_4",
                *weight,
                "i32_mul",
                "acc_add_l1",
                "for_end",
                "local_get_1",
                "return",
            ]
            _add(
                "loop_i32",
                "outer_plus_inner_bit_loops",
                ["i32"],
                "i32",
                ["i32", "i32", "i32", "i32"],
                (
                    f"For i in 1..=n, compute set-bit count c of i with an inner bit-clear while loop "
                    f"and sum c * {w_desc}."
                ),
                toks_pc,
            )

            # Inner right-shift bit-length loop: outer 1..=n, inner while x != 0 { x >>= 1; len += 1; }
            toks_bl = [
                "zero_l1",
                "i32_const_1",
                "local_get_0",
                "for_le_l3",
                "local_get_3",
                "local_set_2",
                "i32_const_0",
                "local_set_4",
                "block_void",
                "loop_void",
                "local_get_2",
                "i32_eqz",
                "br_if_1",
                "local_get_2",
                "i32_const_1",
                "i32_shr_u",
                "local_set_2",
                "local_get_4",
                "i32_const_1",
                "i32_add",
                "local_set_4",
                "i32_const_1",
                "br_if_0",
                "end",
                "end",
                "local_get_3",
                "local_set_2",
                "local_get_4",
                *weight,
                "i32_add",
                "acc_add_l1",
                "for_end",
                "local_get_1",
                "return",
            ]
            _add(
                "loop_i32",
                "outer_plus_inner_bit_loops",
                ["i32"],
                "i32",
                ["i32", "i32", "i32", "i32"],
                (
                    f"For i in 1..=n, compute binary bit-length bl of i via an inner shift loop "
                    f"and sum (bl + {w_desc})."
                ),
                toks_bl,
            )

    # Outer 1..=n with inner bit-clear counting set bits in (i ^ (i >> 1)) or (i * k)
    for k_mul in (2, 3, 5, 7):
        kmc = _i32c(k_mul)
        _add(
            "loop_i32",
            "outer_plus_inner_bit_loops",
            ["i32"],
            "i32",
            ["i32", "i32", "i32", "i32"],
            f"Sum popcount(i * {k_mul}) for i = 1..=n using an outer loop and inner bit-clearing loop.",
            [
                "zero_l1",
                "i32_const_1",
                "local_get_0",
                "for_le_l3",
                "local_get_3",
                *kmc,
                "i32_mul",
                "local_set_2",
                "i32_const_0",
                "local_set_4",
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
                "local_get_4",
                "i32_const_1",
                "i32_add",
                "local_set_4",
                "i32_const_1",
                "br_if_0",
                "end",
                "end",
                "local_get_4",
                "acc_add_l1",
                "for_end",
                "local_get_1",
                "return",
            ],
        )

    # ==================================================================
    # 5. `outer_plus_inner_trial_div_loops` (locs=["i32","i32","i32","i32"], raw_len > 48)
    # ==================================================================
    # Outer candidate p = start..=n, inner trial-div d = 2 while d*d <= p
    for start_v in (2, 3, 4):
        svc = _i32c(start_v)
        for mode_name, target_flag, acc_expr, desc in (
            ("count_match", 1, ["i32_const_1"], "count integers with no divisor d >= 2 (d*d <= p)"),
            ("sum_match", 1, ["local_get_3"], "sum integers with no divisor d >= 2 (d*d <= p)"),
            (
                "count_comp",
                0,
                ["i32_const_1"],
                "count composite integers having some divisor d >= 2 (d*d <= p)",
            ),
            (
                "sum_comp",
                0,
                ["local_get_3"],
                "sum composite integers having some divisor d >= 2 (d*d <= p)",
            ),
        ):
            for c_mul in (1, 2, 3):
                cmc = _i32c(c_mul)
                cond_toks = ["local_get_2"] if target_flag == 1 else ["local_get_2", "i32_eqz"]
                val_toks = [*acc_expr, *cmc, "i32_mul"] if c_mul != 1 else list(acc_expr)
                toks_td = [
                    "zero_l1",
                    *svc,
                    "local_get_0",
                    "for_le_l3",
                    "i32_const_1",
                    "local_set_2",
                    "i32_const_2",
                    "local_set_4",
                    "block_void",
                    "loop_void",
                    "local_get_4",
                    "local_get_4",
                    "i32_mul",
                    "local_get_3",
                    "i32_gt_s",
                    "br_if_1",
                    "local_get_3",
                    "local_get_4",
                    "i32_rem_u",
                    "i32_eqz",
                    "if_void",
                    "i32_const_0",
                    "local_set_2",
                    "end",
                    "local_get_4",
                    "i32_const_1",
                    "i32_add",
                    "local_set_4",
                    "i32_const_1",
                    "br_if_0",
                    "end",
                    "end",
                    *cond_toks,
                    "if_void",
                    *val_toks,
                    "acc_add_l1",
                    "end",
                    "for_end",
                    "local_get_1",
                    "return",
                ]
                _add(
                    "loop_i32",
                    "outer_plus_inner_trial_div_loops",
                    ["i32"],
                    "i32",
                    ["i32", "i32", "i32", "i32"],
                    (
                        f"Over candidates p in {start_v}..=n using nested trial-division loops, "
                        f"{desc} weighted by {c_mul} ({mode_name})."
                    ),
                    toks_td,
                )

    # Outer p = 1..=n, inner divisor count sum (nested div loop)
    for mod_k in (1, 2, 3, 4):
        mkc = _i32c(mod_k)
        filt_open = ["local_get_3", *mkc, "i32_rem_u", "i32_eqz", "if_void"] if mod_k > 1 else []
        filt_close = ["end"] if mod_k > 1 else []
        _add(
            "loop_i32",
            "outer_plus_inner_trial_div_loops",
            ["i32"],
            "i32",
            ["i32", "i32", "i32", "i32"],
            (
                "Nested divisor loop over p in 1..=n"
                + (f" (where p % {mod_k} == 0)" if mod_k > 1 else "")
                + ": total number of divisors d in 1..=p."
            ),
            [
                "zero_l1",
                "i32_const_1",
                "local_get_0",
                "for_le_l3",
                *filt_open,
                "i32_const_1",
                "local_set_4",
                "block_void",
                "loop_void",
                "local_get_4",
                "local_get_3",
                "i32_gt_s",
                "br_if_1",
                "local_get_3",
                "local_get_4",
                "i32_rem_u",
                "i32_eqz",
                "acc_add_l1",
                "local_get_4",
                "i32_const_1",
                "i32_add",
                "local_set_4",
                "i32_const_1",
                "br_if_0",
                "end",
                "end",
                *filt_close,
                "for_end",
                "local_get_1",
                "return",
            ],
        )

    # ==================================================================
    # 6. `nested_2d_compound_long` (locs=["i32","i32","i32"], raw_len > 48)
    # ==================================================================
    # Triangular 0 <= i < n, 0 <= j <= i: ((i+j)^c_xor + c_mul*i*j)
    for c_xor in (1, 2, 3, 5, 7):
        for c_mul in (1, 2, 3, 4):
            cxc, cmc = _i32c(c_xor), _i32c(c_mul)
            _add(
                "loop_i32",
                "nested_2d_compound_long",
                ["i32"],
                "i32",
                ["i32", "i32", "i32"],
                (
                    f"Triangular nested loop 0<=i<n, 0<=j<=i: sum "
                    f"(((i + j) XOR {c_xor}) + {c_mul} * i * j)."
                ),
                [
                    "zero_l1",
                    "i32_const_0",
                    "local_get_0",
                    "for_lt_l2",
                    "i32_const_0",
                    "local_get_2",
                    "for_le_l3",
                    "local_get_2",
                    "local_get_3",
                    "i32_add",
                    *cxc,
                    "i32_xor",
                    "local_get_2",
                    "local_get_3",
                    "i32_mul",
                    *cmc,
                    "i32_mul",
                    "i32_add",
                    "acc_add_l1",
                    "for_end",
                    "for_end",
                    "local_get_1",
                    "return",
                ],
            )
    # Rectangular 0 <= i < a, 0 <= j < b with compound parity & mod filter
    for mod_k in (2, 3, 4, 5):
        for mask in (1, 3, 7):
            mkc, msc = _i32c(mod_k), _i32c(mask)
            for c_mul in (1, 2, 3):
                cmc = _i32c(c_mul)
                _add(
                    "loop_i32",
                    "nested_2d_compound_long",
                    ["i32", "i32"],
                    "i32",
                    ["i32", "i32", "i32"],
                    (
                        f"Nested 2D loop 0<=i<a, 0<=j<b: sum (((i XOR j) & {mask}) * {c_mul} + 1) "
                        f"where ((i + j) % {mod_k}) == 0 and ((i + j) & 1) == 1."
                    ),
                    [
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
                        "local_get_3",
                        "local_get_4",
                        "i32_add",
                        "i32_const_1",
                        "i32_and",
                        "i32_and",
                        "if_void",
                        "local_get_3",
                        "local_get_4",
                        "i32_xor",
                        *msc,
                        "i32_and",
                        *cmc,
                        "i32_mul",
                        "i32_const_1",
                        "i32_add",
                        "acc_add_l2",
                        "end",
                        "for_end",
                        "for_end",
                        "local_get_2",
                        "return",
                    ],
                )
    # Square 0 <= i < n, 0 <= j < n compound pair counts with dual mod & XOR parity predicate
    for mod_k in (2, 3, 4, 5, 7):
        mkc = _i32c(mod_k)
        for xor_bit in (0, 1):
            xor_cond = (
                ["i32_const_1", "i32_and"]
                if xor_bit == 1
                else ["i32_const_1", "i32_and", "i32_eqz"]
            )
            _add(
                "loop_i32",
                "nested_2d_compound_long",
                ["i32"],
                "i32",
                ["i32", "i32", "i32"],
                (
                    f"Count pairs 0<=i<n, 0<=j<n where (i + j) % {mod_k} == 0 "
                    f"and ((i ^ j) & 1) == {xor_bit} using nested loops."
                ),
                [
                    "zero_l1",
                    "i32_const_0",
                    "local_get_0",
                    "for_lt_l2",
                    "i32_const_0",
                    "local_get_0",
                    "for_lt_l3",
                    "local_get_2",
                    "local_get_3",
                    "i32_add",
                    *mkc,
                    "i32_rem_u",
                    "i32_eqz",
                    "local_get_2",
                    "local_get_3",
                    "i32_xor",
                    *xor_cond,
                    "i32_and",
                    "acc_add_l1",
                    "for_end",
                    "for_end",
                    "local_get_1",
                    "return",
                ],
            )

    rng.shuffle(cands)
    return cands


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Build surgical v18 SFT corpus (ReST-EM + iter/multi-loop families)"
    )
    parser.add_argument("--v17-dir", type=Path, default=DEFAULT_V17_DIR)
    parser.add_argument("--harvest-jsonl", type=Path, default=DEFAULT_HARVEST)
    parser.add_argument("--out-dir", type=Path, default=DEFAULT_OUT_DIR)
    parser.add_argument("--binary", type=Path, default=ROOT / "target" / "release" / "manifold")
    parser.add_argument("--seed", type=int, default=18042)
    args = parser.parse_args()

    t0 = time.perf_counter()
    rng = random.Random(args.seed)
    forb_p, forb_t, forb_d = _load_all_eval_exclusions()
    raw_forb_d = {d for _, d in forb_d}
    print(
        f"Loaded 6-suite eval exclusions: prompts={len(forb_p)} tokens={len(forb_t)} digests={len(forb_d)}"
    )

    def _read_jsonl(path: Path) -> list[dict[str, Any]]:
        if not path.is_file():
            return []
        return [
            json.loads(line)
            for line in path.read_text(encoding="utf-8").splitlines()
            if line.strip()
        ]

    v17_train = _read_jsonl(args.v17_dir / "v17_sft_train.jsonl")
    v17_val = _read_jsonl(args.v17_dir / "v17_sft_val.jsonl")
    v17_rl = _read_jsonl(args.v17_dir / "v17_template_rl_train.jsonl")
    rl_val_p = {
        str(r["prompt"]).strip().lower()
        for r in _read_jsonl(args.v17_dir / "v17_pre_artrl_ood_rl_val.jsonl")
    }
    harvest_raw = _read_jsonl(args.harvest_jsonl)
    print(
        f"Loaded v17 base: train={len(v17_train)} val={len(v17_val)} "
        f"template_rl={len(v17_rl)} rl_val_excl={len(rl_val_p)} harvest={len(harvest_raw)}"
    )

    # 1. Generate and verify surgical v18 canonical Macro-IR families
    raw_cands = _generate_v18_candidates(args.seed)
    print(f"Generated {len(raw_cands)} unique v18 surgical candidates")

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
                has_memory=False,
                helpers=None,
                imports=None,
            )
            if mod is None:
                drops["oracle_decode"] += 1
                continue
            cases = _make_cases_v16(mc, mod, c, seed=args.seed + i * 41)
            if not cases or not _verify_passes(mc, mod, cases):
                drops["exec_verify"] += 1
                continue
            dig = _canonical_behavior_digest(c["sig_id"], cases)
            if (int(c["sig_id"]), dig) in forb_d or dig in raw_forb_d:
                drops["eval_digest"] += 1
                continue
            row = dict(c)
            row["cases"] = cases
            row["digest"] = dig
            new_verified.append(row)

    print(f"v18 synth verified {len(new_verified)}/{len(raw_cands)} | drops={dict(drops)}")

    # 2. Split verified v18 rows cleanly: ~82% SFT, ~8% val, ~10% token-disjoint template RL
    v17_val_p = (
        {str(r["prompt"]).strip().lower() for r in v17_val}
        | {str(r["prompt"]).strip().lower() for r in v17_rl}
        | rl_val_p
    )
    v17_train_t = {tuple(r["tok_names"]) for r in v17_train}

    groups_by_fam: dict[str, dict[tuple[str, ...], list[dict[str, Any]]]] = collections.defaultdict(
        lambda: collections.defaultdict(list)
    )
    for r in new_verified:
        if r["prompt"].strip().lower() in v17_val_p:
            continue
        groups_by_fam[r["family"]][tuple(r["tok_names"])].append(r)

    new_sft_unique: list[dict[str, Any]] = []
    extra_sft_val: list[dict[str, Any]] = []
    extra_rl_raw: list[dict[str, Any]] = []
    for _fam, tmap in sorted(groups_by_fam.items()):
        tkeys = list(tmap.keys())
        rng.shuffle(tkeys)
        tkeys.sort(key=lambda tk: 0 if tk in v17_train_t else 1)
        n_k = len(tkeys)
        n_sft = int(n_k * 0.82)
        n_sv = max(2, min(15, int(n_k * 0.08)))
        for tk in tkeys[:n_sft]:
            new_sft_unique.extend(tmap[tk])
        rem = tkeys[n_sft:]
        rng.shuffle(rem)
        for tk in rem[:n_sv]:
            extra_sft_val.append(tmap[tk][0])
        for tk in rem[n_sv:]:
            extra_rl_raw.append(tmap[tk][0])

    rng.shuffle(extra_sft_val)
    extra_sft_val = extra_sft_val[:60]
    val_p_all = (
        {str(r["prompt"]).strip().lower() for r in v17_val}
        | {str(r["prompt"]).strip().lower() for r in extra_sft_val}
        | rl_val_p
    )
    rl_p_existing = {str(r["prompt"]).strip().lower() for r in v17_rl}
    extra_rl_clean: list[dict[str, Any]] = []
    seen_rl_p = set(rl_p_existing)
    rng.shuffle(extra_rl_raw)
    for r in extra_rl_raw:
        pl = str(r["prompt"]).strip().lower()
        if pl in val_p_all or pl in seen_rl_p:
            continue
        seen_rl_p.add(pl)
        extra_rl_clean.append(r)
        if len(extra_rl_clean) >= 80:
            break

    v17_rl_clean = [r for r in v17_rl if str(r["prompt"]).strip().lower() not in val_p_all]
    template_rl = v17_rl_clean + extra_rl_clean

    reserved_p = val_p_all | {str(r["prompt"]).strip().lower() for r in template_rl}
    reserved_t = {tuple(r["tok_names"]) for r in template_rl}

    sft_base = [
        r
        for r in v17_train
        if str(r["prompt"]).strip().lower() not in reserved_p
        and tuple(r["tok_names"]) not in reserved_t
    ]
    new_sft_clean = [
        r
        for r in new_sft_unique
        if str(r["prompt"]).strip().lower() not in reserved_p
        and tuple(r["tok_names"]) not in reserved_t
    ]
    harvest_clean = [
        r
        for r in harvest_raw
        if str(r["prompt"]).strip().lower() not in reserved_p
        and str(r["prompt"]).strip().lower() not in forb_p
        and tuple(r["tok_names"]) not in reserved_t
        and tuple(r["tok_names"]) not in forb_t
        and (int(r.get("sig_id", 0)), str(r.get("digest", ""))) not in forb_d
        and str(r.get("digest", "")) not in raw_forb_d
    ]

    # Upsample ReST-EM self-distilled wins 3x and the 6 surgical v18 families 3x
    sft_train = sft_base + new_sft_clean * 3 + harvest_clean * 3
    rng.shuffle(sft_train)
    sft_val = [
        r for r in v17_val if str(r["prompt"]).strip().lower() not in rl_val_p
    ] + extra_sft_val

    _audit_v16_splits(sft_train, sft_val, template_rl, forb_p, forb_t, forb_d)
    assert not ({str(r["prompt"]).strip().lower() for r in sft_train} & rl_val_p), (
        "sft_train overlaps rl_val!"
    )

    args.out_dir.mkdir(parents=True, exist_ok=True)
    for fname, rows in (
        ("v18_sft_train.jsonl", sft_train),
        ("v18_sft_val.jsonl", sft_val),
        ("v18_template_rl_train.jsonl", template_rl),
    ):
        with (args.out_dir / fname).open("w", encoding="utf-8") as fh:
            for r in rows:
                fh.write(json.dumps(r, separators=(",", ":")) + "\n")

    summary = {
        "schema_version": 1,
        "v18_synth_verified_unique": len(new_verified),
        "v18_synth_by_family": dict(
            sorted(collections.Counter(r["family"] for r in new_verified).items())
        ),
        "v18_rest_em_kept_unique": len(harvest_clean),
        "v18_rest_em_dropped": len(harvest_raw) - len(harvest_clean),
        "sft_train_rows": len(sft_train),
        "sft_train_unique_prompts": len({str(r["prompt"]).strip().lower() for r in sft_train}),
        "sft_train_by_source": dict(collections.Counter(r.get("source") for r in sft_train)),
        "sft_train_raw_gt_48": sum(1 for r in sft_train if int(r.get("raw_len", 0)) > 48),
        "sft_val_rows": len(sft_val),
        "template_rl_rows": len(template_rl),
        "elapsed_s": round(time.perf_counter() - t0, 2),
    }
    (args.out_dir / "v18_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
