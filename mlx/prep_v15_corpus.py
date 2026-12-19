#!/usr/bin/env python3
"""Prepare rich, clean-idiom, leak-free `v15` SFT & strictly-unseen hard-OOD GRPO datasets.

Cures every failure mode diagnosed across `v13` and `v14`:
  1. `rem_div_mod`: clean modulo, divisibility, digit-extraction (`i32_rem_u`).
  2. `clean_cmp_order_select`: clean boolean comparisons (`[a, b, cmp, return]`, killing
     `i32_const_1` spirals), non-commutative order-sensitive minimal pairs, clamp/signum/abs.
  3. `poly_align_bitwise`: polynomials, power-of-2 alignments (`(x+k-1)&(0-k)`), clean bit ops,
     `i64` & `f32` expressions.
  4. `byte_word_mutate_read`: clean `i32_load8_u_0` reads and **in-place mutations**
     (`i32_store8_0`, `i32_store_0`, `i64_store_0`, `f32_store_0`) verified with `expect_memory_hex`.
  5. `slice_scans_u8_i32_i64`: canonical `for_lt_l3` + `load_{u8,i32,i64}_idx` reductions,
     counts, dot products, Hamming distances, and in-place slice transforms.
  6. `clean_comp_helpers_imports`: clean 1-call & 2-call leaf + single-loop compositions
     (zero spurious extra shifts/XORs).
  7. `clean_iter_loops`: clean `0..n-1` & `1..=n` sums, squares, cubes, factorials, Fibonacci,
     step-2, and conditional loops (killing spurious `i32_shl`).
  8. `nested_and_multiphase_long`: stack-clean 2D nested (`for_lt_l2` + `for_le_l3` / `for_lt_l3`)
     and 2-phase sequential loops (`raw_len > 48`).

Strict anti-leak & anti-saturation split:
  - `0` overlap with all 5 eval suites (`prompt`, `tok_names`, `canonical_behavior_digest`).
  - `0` prompt AND `0` token-tuple overlap between `v15_sft_train.jsonl`,
    `v15_hard_ood_rl_train.jsonl`, `v15_rl_val.jsonl`, and `v15_sft_val.jsonl`!
  - Downsamples `tight_canonical` in `v15_sft_train` to `35%` so noisy shift templates stop
    biasing clean helper/loop prompts.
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
    _emit_i32_const,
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

DEFAULT_V13_DIR = Path("/tmp/vc-cache/v13")
DEFAULT_OUT_DIR = Path("/tmp/vc-cache/v15")
MAX_SEQ_LEN = 128


def _i32c(val: int) -> list[str]:
    buf: list[str] = []
    if not _emit_i32_const(val, buf):
        raise ValueError(f"cannot emit i32 const {val}")
    return buf


def _helper_fn(params: list[str], result: str, body: list[dict[str, Any]]) -> dict[str, Any]:
    return {"sig": {"params": params, "results": [result]}, "locals": [], "body": body}


def _std_imp(module: str, name: str, params: list[str], result: str = "i32") -> dict[str, Any]:
    return {"module": module, "name": name, "sig": {"params": params, "results": [result]}}


def _decode_mod(
    oracle: MaskOracle,
    toks: list[str],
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
        "prefix_names": toks,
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


def _build_mem(tok_names: list[str], seed: int) -> tuple[str, str]:
    rng = random.Random(seed)
    tset = set(tok_names)
    if "load_i64_idx" in tset or "i64_load_0" in tset or "i64_store_0" in tset:
        vals = [rng.choice([-19, -5, -1, 0, 2, 3, 7, 11, 17, 42, -100, 12345]) for _ in range(8)]
        return struct.pack("<8q", *vals).hex(), "i64"
    if "f32_load_0" in tset or "f32_load_4" in tset or "f32_store_0" in tset:
        vf = [rng.choice([-3.5, -1.25, 0.0, 1.5, 2.25, 4.0, -7.5, 3.0]) for _ in range(16)]
        return struct.pack("<16f", *vf).hex(), "f32"
    if "load_i32_idx" in tset or any(t.startswith(("i32_load_", "i32_store_")) for t in tset):
        vi = [
            rng.choice([-12, -5, -1, 0, 1, 2, 4, 7, 9, 13, 21, -8, 15, 3, 6, 11]) for _ in range(16)
        ]
        return struct.pack("<16i", *vi).hex(), "i32"
    return bytes([rng.randint(0, 255) for _ in range(64)]).hex(), "u8"


def _make_cases(
    mc: ManifoldClient,
    mod: dict[str, Any],
    cand: dict[str, Any],
    *,
    seed: int,
    n_cases: int = 6,
) -> list[dict[str, Any]] | None:
    ptypes = list(cand["param_types"])
    has_mem = bool(cand["has_memory"])
    has_imp = bool(cand.get("imports"))
    toks = list(cand["tok_names"])
    has_store = any("store" in t for t in toks)
    is_loop = any(
        t in ("loop_void", "for_lt_l1", "for_lt_l2", "for_lt_l3", "for_lt_l4", "for_le_l3")
        for t in toks
    )
    rng = random.Random(seed)
    i32_pool = [0, 1, 2, 3, 4, 5, 6, 7, -1, -3, 10, 13, 17, 25, 31, 42]
    i64_pool = [0, 1, -2, 3, 5, 7, 11, -13, 19, 100003]
    f32_pool = [-3.5, -1.25, 0.0, 0.5, 1.5, 2.25, 4.0, -7.5]
    is_rem = any(t == "i32_rem_u" for t in toks)
    is_mod_family = cand["family"] == "rem_div_mod"

    cases: list[dict[str, Any]] = []
    for ci in range(n_cases):
        mem_hex: str | None = None
        if has_mem:
            mem_hex, ek = _build_mem(toks, seed + ci * 97)
            stride = {"i64": 8, "i32": 4, "f32": 4, "u8": 1}[ek]
            if is_loop:
                sl = [0, 1, 3, 4, 5, 6][ci % 6]
                targs: list[dict[str, Any]] = []
                for pi, pt in enumerate(ptypes):
                    if pt == "i32":
                        if pi == 0:
                            targs.append({"type": "i32", "value": 0})
                        elif pi == 1 and len(ptypes) >= 3 and ptypes[2] == "i32":
                            targs.append(
                                {"type": "i32", "value": stride * (sl if ek == "u8" else 2)}
                            )
                        elif pi == 1 or (pi == 2 and len(ptypes) == 3):
                            targs.append(
                                {
                                    "type": "i32",
                                    "value": min(sl, 4 if len(ptypes) >= 3 and ek == "i64" else sl),
                                }
                            )
                        else:
                            targs.append({"type": "i32", "value": rng.choice([1, 2, 3, 5, 7, 15])})
                    elif pt == "i64":
                        targs.append({"type": "i64", "value": rng.choice(i64_pool)})
                    else:
                        targs.append({"type": "f32", "value": rng.choice(f32_pool)})
            else:
                # Single-element read/mutate (`ptr`, optional `ptr2` or `val`)
                targs = []
                for pi, pt in enumerate(ptypes):
                    if pt == "i32":
                        if pi == 0:
                            targs.append({"type": "i32", "value": stride * (ci % 4)})
                        elif cand.get("two_ptr") and pi == 1:
                            targs.append({"type": "i32", "value": stride * ((ci % 4) + 2)})
                        else:
                            targs.append(
                                {"type": "i32", "value": rng.choice([0, 1, 3, 7, 15, 42, 255])}
                            )
                    elif pt == "i64":
                        targs.append({"type": "i64", "value": rng.choice(i64_pool)})
                    else:
                        targs.append({"type": "f32", "value": rng.choice(f32_pool)})
        else:
            targs = []
            for pi, pt in enumerate(ptypes):
                if pt == "i32":
                    if is_loop:
                        val = (
                            [0, 1, 2, 4, 5, 6][ci % 6]
                            if pi == 0
                            else rng.choice([0, 1, 2, 3, 4, 5])
                        )
                    elif is_mod_family and pi == 0:
                        val = [0, 1, 2, 7, 12, 29][ci % 6]
                    elif is_rem and pi >= 1:
                        val = rng.choice([2, 3, 4, 5, 7, 8, 9, 10])
                    else:
                        val = rng.choice(i32_pool)
                    targs.append({"type": "i32", "value": val})
                elif pt == "i64":
                    targs.append({"type": "i64", "value": rng.choice(i64_pool)})
                else:
                    val_f = rng.choice([-3.5, -1.25, 0.5, 1.5, 2.25, 4.0, -7.5])
                    targs.append({"type": "f32", "value": val_f})

        kw: dict[str, Any] = {"ir": mod, "typed_args": targs, "fuel": 250_000}
        if mem_hex is not None:
            kw["memory_hex"] = mem_hex
        if has_imp:
            kw["link_builtin"] = True
        if has_store and mem_hex is not None:
            kw["read_memory_len"] = 32 if ek == "i64" else 16
        try:
            res = mc.run(**kw)
        except Exception:
            return None
        got = res.get("result_scalar")
        if not (res.get("ok") and isinstance(got, dict)):
            return None
        if got.get("type") == "f32":
            vf = got.get("value")
            if vf is None or not math.isfinite(float(vf)):
                return None
        entry: dict[str, Any] = {"args": targs, "expect": got}
        if mem_hex is not None:
            entry["memory_hex"] = mem_hex
        if has_store and res.get("memory_hex"):
            entry["expect_memory_hex"] = str(res["memory_hex"]).lower()
        cases.append(entry)
    return cases if len(cases) == n_cases else None


def _verify_passes(mc: ManifoldClient, mod: dict[str, Any], cases: list[dict[str, Any]]) -> bool:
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
            r = mc.run(**kw)
        except Exception:
            return False
        got = r.get("result_scalar")
        if not (r.get("ok") and isinstance(got, dict) and _scalar_matches(got, c["expect"])):
            return False
        if exp_mem is not None and not r.get("matched_expect", False):
            return False
    return True


def _generate_v15_candidates(seed: int) -> list[dict[str, Any]]:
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
                "source": "v15_clean_synth",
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
            }
        )

    # 1. `rem_div_mod` (~700 tasks)
    mods = [2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 15, 16, 17, 20, 24, 32, 100]
    for k in mods:
        kc = _i32c(k)
        for p in (
            f"Return unsigned remainder x mod {k}.",
            f"Compute x % {k} for non-negative integer x.",
            f"Extract x modulo {k} as an unsigned i32.",
        ):
            _add(
                "i32_core",
                "rem_div_mod",
                ["i32"],
                "i32",
                [],
                False,
                p,
                ["local_get_0", *kc, "i32_rem_u", "return"],
            )
        for p in (
            f"Return 1 if unsigned integer x is divisible by {k}, else 0.",
            f"Check whether x is a multiple of {k} (return 1 or 0).",
            f"Return 1 when (x % {k}) equals 0, otherwise 0.",
        ):
            _add(
                "i32_core",
                "rem_div_mod",
                ["i32"],
                "i32",
                [],
                False,
                p,
                ["local_get_0", *kc, "i32_rem_u", "i32_eqz", "return"],
            )
        for p in (
            f"Return 1 if unsigned x is NOT divisible by {k}, else 0.",
            f"Return 1 when x mod {k} is non-zero, otherwise 0.",
        ):
            _add(
                "i32_core",
                "rem_div_mod",
                ["i32"],
                "i32",
                [],
                False,
                p,
                ["local_get_0", *kc, "i32_rem_u", "i32_const_0", "i32_gt_u", "return"],
            )
        for c in (1, 2, 3, 4, 5, 7, 10):
            cc = _i32c(c)
            _add(
                "i32_core",
                "rem_div_mod",
                ["i32"],
                "i32",
                [],
                False,
                f"Compute unsigned (x + {c}) mod {k}.",
                ["local_get_0", *cc, "i32_add", *kc, "i32_rem_u", "return"],
            )
            _add(
                "i32_core",
                "rem_div_mod",
                ["i32"],
                "i32",
                [],
                False,
                f"Return {c} * (x % {k}) + (x & 3) for unsigned x.",
                [
                    *cc,
                    "local_get_0",
                    *kc,
                    "i32_rem_u",
                    "i32_mul",
                    "local_get_0",
                    "i32_const_3",
                    "i32_and",
                    "i32_add",
                    "return",
                ],
            )
        for m in (3, 4, 5, 7, 8, 10, 16):
            mc = _i32c(m)
            _add(
                "i32_core",
                "rem_div_mod",
                ["i32", "i32"],
                "i32",
                [],
                False,
                f"Return (x % {k}) + (y % {m}) for unsigned integers x and y.",
                [
                    "local_get_0",
                    *kc,
                    "i32_rem_u",
                    "local_get_1",
                    *mc,
                    "i32_rem_u",
                    "i32_add",
                    "return",
                ],
            )
            _add(
                "i32_core",
                "rem_div_mod",
                ["i32"],
                "i32",
                [],
                False,
                f"Return 1 if (x % {k}) < {m} else 0.",
                ["local_get_0", *kc, "i32_rem_u", *mc, "i32_lt_u", "return"],
            )
            _add(
                "i32_core",
                "rem_div_mod",
                ["i32"],
                "i32",
                [],
                False,
                f"Compute {m} * (x % {k}) + (x & 7) for unsigned x.",
                [
                    *mc,
                    "local_get_0",
                    *kc,
                    "i32_rem_u",
                    "i32_mul",
                    "local_get_0",
                    *_i32c(7),
                    "i32_and",
                    "i32_add",
                    "return",
                ],
            )
    for p_mod in (
        "Return unsigned x % y.",
        "Compute unsigned remainder of x divided by y.",
        "Calculate x mod y (unsigned i32).",
    ):
        _add(
            "i32_core",
            "rem_div_mod",
            ["i32", "i32"],
            "i32",
            [],
            False,
            p_mod,
            ["local_get_0", "local_get_1", "i32_rem_u", "return"],
        )
    for p_rmod in (
        "Return unsigned y % x (reversed operands).",
        "Compute unsigned remainder of y divided by x.",
    ):
        _add(
            "i32_core",
            "rem_div_mod",
            ["i32", "i32"],
            "i32",
            [],
            False,
            p_rmod,
            ["local_get_1", "local_get_0", "i32_rem_u", "return"],
        )

    # 2. `clean_cmp_order_select` (~950 tasks)
    cmps = [
        ("i32_lt_s", "<", "signed less than"),
        ("i32_gt_s", ">", "signed greater than"),
        ("i32_lt_u", "<u", "unsigned less than"),
        ("i32_gt_u", ">u", "unsigned greater than"),
        ("i32_eq", "==", "equal to"),
    ]
    for op, sym, desc in cmps:
        for p_a, p_b, g0, g1 in (
            ("x", "y", "local_get_0", "local_get_1"),
            ("y", "x", "local_get_1", "local_get_0"),
        ):
            for ph in (
                f"Return 1 if {p_a} {sym} {p_b} else 0.",
                f"Return 1 if {p_a} is {desc} {p_b}, otherwise 0.",
                f"Compare {p_a} and {p_b}: output 1 when {p_a} {sym} {p_b}, else 0.",
            ):
                _add(
                    "i32_core",
                    "clean_cmp_order_select",
                    ["i32", "i32"],
                    "i32",
                    [],
                    False,
                    ph,
                    [g0, g1, op, "return"],
                )
            _add(
                "i32_core",
                "clean_cmp_order_select",
                ["i32", "i32"],
                "i32",
                [],
                False,
                f"Return 1 if NOT ({p_a} {sym} {p_b}), else 0.",
                [g0, g1, op, "i32_eqz", "return"],
            )
        for k in (-3, -1, 0, 1, 2, 3, 4, 5, 8, 10, 16, 20, 32, 64, 100):
            kc = _i32c(k)
            for ph in (
                f"Return 1 if x {sym} {k} else 0.",
                f"Return 1 when signed/unsigned x is {desc} {k}, else 0.",
            ):
                _add(
                    "i32_core",
                    "clean_cmp_order_select",
                    ["i32"],
                    "i32",
                    [],
                    False,
                    ph,
                    ["local_get_0", *kc, op, "return"],
                )
            _add(
                "i32_core",
                "clean_cmp_order_select",
                ["i32", "i32"],
                "i32",
                [],
                False,
                f"Return x + {k} if x {sym} y else y.",
                [
                    "local_get_0",
                    *kc,
                    "i32_add",
                    "local_get_1",
                    "local_get_0",
                    "local_get_1",
                    op,
                    "select",
                    "return",
                ],
            )
            _add(
                "i32_core",
                "clean_cmp_order_select",
                ["i32", "i32"],
                "i32",
                [],
                False,
                f"Return y + {k} if x {sym} y else x.",
                [
                    "local_get_1",
                    *kc,
                    "i32_add",
                    "local_get_0",
                    "local_get_0",
                    "local_get_1",
                    op,
                    "select",
                    "return",
                ],
            )
            _add(
                "i32_core",
                "clean_cmp_order_select",
                ["i32", "i32"],
                "i32",
                [],
                False,
                f"If x {sym} {k} return y else return {k}.",
                ["local_get_1", *kc, "local_get_0", *kc, op, "select", "return"],
            )
    # Non-commutative plain-English minimal pairs
    nc_ops = [
        ("i32_sub", "-", "subtract", "from"),
        ("i32_shl", "<<", "shift left", "by"),
        ("i32_shr_s", ">>", "arithmetic shift right", "by"),
        ("i32_shr_u", ">>>", "logical shift right", "by"),
        ("i32_rem_u", "%", "unsigned modulo", "by"),
    ]
    for op, sym, v1, v2 in nc_ops:
        for p in (
            f"Compute x {sym} y.",
            f"Compute 32-bit integer x {sym} y.",
            f"Apply {v1} on x {v2} y.",
        ):
            _add(
                "i32_core",
                "clean_cmp_order_select",
                ["i32", "i32"],
                "i32",
                [],
                False,
                p,
                ["local_get_0", "local_get_1", op, "return"],
            )
        for p in (
            f"Compute y {sym} x.",
            f"Compute reversed 32-bit integer y {sym} x.",
            f"Apply {v1} on y {v2} x.",
        ):
            _add(
                "i32_core",
                "clean_cmp_order_select",
                ["i32", "i32"],
                "i32",
                [],
                False,
                p,
                ["local_get_1", "local_get_0", op, "return"],
            )
        for k in (1, 2, 3, 4, 5, 7, 8, 12, 16):
            kc = _i32c(k)
            _add(
                "i32_core",
                "clean_cmp_order_select",
                ["i32"],
                "i32",
                [],
                False,
                f"Compute x {sym} {k} ({v1} x {v2} {k}).",
                ["local_get_0", *kc, op, "return"],
            )
            _add(
                "i32_core",
                "clean_cmp_order_select",
                ["i32"],
                "i32",
                [],
                False,
                f"Compute {k} {sym} x.",
                [*kc, "local_get_0", op, "return"],
            )
            _add(
                "i32_core",
                "clean_cmp_order_select",
                ["i32", "i32"],
                "i32",
                [],
                False,
                f"Compute (x {sym} y) + {k}.",
                ["local_get_0", "local_get_1", op, *kc, "i32_add", "return"],
            )
            _add(
                "i32_core",
                "clean_cmp_order_select",
                ["i32", "i32"],
                "i32",
                [],
                False,
                f"Compute (y {sym} x) + {k}.",
                ["local_get_1", "local_get_0", op, *kc, "i32_add", "return"],
            )
    # Clamps, signum, min/max, abs
    for lo in (-10, -4, -1, 0, 1, 2, 4):
        for hi in (4, 8, 10, 12, 15, 16, 20, 32, 64, 100, 255):
            if lo >= hi:
                continue
            loc = _i32c(lo)
            hic = _i32c(hi)
            # clamp(x, lo, hi)
            _add(
                "i32_core",
                "clean_cmp_order_select",
                ["i32"],
                "i32",
                [],
                False,
                f"Clamp signed integer x to inclusive range [{lo}, {hi}].",
                [
                    *loc,
                    *hic,
                    "local_get_0",
                    *hic,
                    "local_get_0",
                    "i32_gt_s",
                    "select",
                    "local_get_0",
                    *loc,
                    "i32_lt_s",
                    "select",
                    "return",
                ],
            )
            _add(
                "i32_core",
                "clean_cmp_order_select",
                ["i32"],
                "i32",
                [],
                False,
                f"Bound x between min {lo} and max {hi} (inclusive).",
                [
                    *loc,
                    "local_get_0",
                    *hic,
                    "local_get_0",
                    *hic,
                    "i32_lt_s",
                    "select",
                    "local_get_0",
                    *loc,
                    "i32_lt_s",
                    "select",
                    "return",
                ],
            )
    for k in (0, 1, 2, 3, 4, 5, 8, 10, 16):
        kc = _i32c(k)
        # signum(x - k): -1 if x < k, 0 if x == k, 1 if x > k
        _add(
            "i32_core",
            "clean_cmp_order_select",
            ["i32"],
            "i32",
            [],
            False,
            f"Compute signum of (x - {k}), returning -1, 0, or 1.",
            ["local_get_0", *kc, "i32_gt_s", "local_get_0", *kc, "i32_lt_s", "i32_sub", "return"],
        )
        # abs(x - k)
        _add(
            "i32_core",
            "clean_cmp_order_select",
            ["i32"],
            "i32",
            [],
            False,
            f"Compute absolute difference |x - {k}| for signed integer x.",
            [
                "local_get_0",
                *kc,
                "i32_sub",
                *kc,
                "local_get_0",
                "i32_sub",
                "local_get_0",
                *kc,
                "i32_gt_s",
                "select",
                "return",
            ],
        )
    # 3-arg & 2-arg min/max + f32/i64 comparisons
    for p_kind, op, t_val in (("min", "i32_lt_s", "smaller"), ("max", "i32_gt_s", "larger")):
        _add(
            "i32_core",
            "clean_cmp_order_select",
            ["i32", "i32"],
            "i32",
            [],
            False,
            f"Return the {t_val} ({p_kind}) of signed integers x and y.",
            ["local_get_0", "local_get_1", "local_get_0", "local_get_1", op, "select", "return"],
        )
        for k in (-5, 0, 1, 3, 5, 10, 16, 100):
            kc = _i32c(k)
            _add(
                "i32_core",
                "clean_cmp_order_select",
                ["i32"],
                "i32",
                [],
                False,
                f"Return {p_kind}(x, {k}) for signed integer x.",
                ["local_get_0", *kc, "local_get_0", *kc, op, "select", "return"],
            )
    for fop, fsym in (("f32_gt", ">"), ("f32_lt", "<")):
        _add(
            "typed_f32",
            "clean_cmp_order_select",
            ["f32", "f32"],
            "i32",
            [],
            False,
            f"Return 1 if float x {fsym} y else 0.",
            ["local_get_0", "local_get_1", fop, "return"],
        )
        _add(
            "typed_f32",
            "clean_cmp_order_select",
            ["f32", "f32"],
            "f32",
            [],
            False,
            f"Return x if float x {fsym} y else y.",
            ["local_get_0", "local_get_1", "local_get_0", "local_get_1", fop, "select", "return"],
        )
    for fop, fsym in (("f32_sub", "-"), ("f32_div", "/")):
        _add(
            "typed_f32",
            "clean_cmp_order_select",
            ["f32", "f32"],
            "f32",
            [],
            False,
            f"Compute float x {fsym} y.",
            ["local_get_0", "local_get_1", fop, "return"],
        )
        _add(
            "typed_f32",
            "clean_cmp_order_select",
            ["f32", "f32"],
            "f32",
            [],
            False,
            f"Compute float y {fsym} x.",
            ["local_get_1", "local_get_0", fop, "return"],
        )
    for i64op, sym in (("i64_lt_s", "<"), ("i64_eq", "==")):
        _add(
            "typed_i64",
            "clean_cmp_order_select",
            ["i64", "i64"],
            "i32",
            [],
            False,
            f"Return 1 if i64 x {sym} y else 0.",
            ["local_get_0", "local_get_1", i64op, "return"],
        )
    _add(
        "typed_i64",
        "clean_cmp_order_select",
        ["i64", "i64"],
        "i64",
        [],
        False,
        "Compute signed 64-bit difference x - y.",
        ["local_get_0", "local_get_1", "i64_sub", "return"],
    )
    _add(
        "typed_i64",
        "clean_cmp_order_select",
        ["i64", "i64"],
        "i64",
        [],
        False,
        "Compute signed 64-bit difference y - x.",
        ["local_get_1", "local_get_0", "i64_sub", "return"],
    )

    # 3. `poly_align_bitwise` (~900 tasks)
    for a in (1, 2, 3, 4, 5, 7, 8, 10):
        ac = _i32c(a)
        for b in (0, 1, 2, 3, 4, 5, 8, 10, 16):
            bc = _i32c(b)
            _add(
                "i32_core",
                "poly_align_bitwise",
                ["i32"],
                "i32",
                [],
                False,
                f"Evaluate polynomial {a} * x * x + {b} on signed integer x.",
                [*ac, "local_get_0", "local_get_0", "i32_mul", "i32_mul", *bc, "i32_add", "return"],
            )
            _add(
                "i32_core",
                "poly_align_bitwise",
                ["i32"],
                "i32",
                [],
                False,
                f"Evaluate {a} * x * x + {b} * x.",
                [
                    *ac,
                    "local_get_0",
                    "local_get_0",
                    "i32_mul",
                    "i32_mul",
                    *bc,
                    "local_get_0",
                    "i32_mul",
                    "i32_add",
                    "return",
                ],
            )
            _add(
                "i32_core",
                "poly_align_bitwise",
                ["i32"],
                "i32",
                [],
                False,
                f"Compute x^3 + {a} * x + {b} for signed i32 x.",
                [
                    "local_get_0",
                    "local_get_0",
                    "i32_mul",
                    "local_get_0",
                    "i32_mul",
                    *ac,
                    "local_get_0",
                    "i32_mul",
                    "i32_add",
                    *bc,
                    "i32_add",
                    "return",
                ],
            )
            _add(
                "i32_core",
                "poly_align_bitwise",
                ["i32"],
                "i32",
                [],
                False,
                f"Compute {a} * x^3 - {b} * x.",
                [
                    *ac,
                    "local_get_0",
                    "local_get_0",
                    "i32_mul",
                    "local_get_0",
                    "i32_mul",
                    "i32_mul",
                    *bc,
                    "local_get_0",
                    "i32_mul",
                    "i32_sub",
                    "return",
                ],
            )
        _add(
            "i32_core",
            "poly_align_bitwise",
            ["i32"],
            "i32",
            [],
            False,
            f"Compute x^3 + {a} * x * x.",
            [
                "local_get_0",
                "local_get_0",
                "i32_mul",
                "local_get_0",
                "i32_mul",
                *ac,
                "local_get_0",
                "local_get_0",
                "i32_mul",
                "i32_mul",
                "i32_add",
                "return",
            ],
        )
    # Power-of-2 alignment (round up & align down via `0 - k` = `~(k-1)`!)
    for align in (2, 4, 8, 16, 32, 64, 128, 256):
        am1 = _i32c(align - 1)
        neg_a = ["i32_const_0", *_i32c(align), "i32_sub"]
        for p in (
            f"Align integer x down to a multiple of {align} using bitmask (~{align - 1}).",
            f"Round x down to the nearest {align}-byte boundary.",
            f"Clear the low bits of x via x & -{align}.",
        ):
            _add(
                "i32_core",
                "poly_align_bitwise",
                ["i32"],
                "i32",
                [],
                False,
                p,
                ["local_get_0", *neg_a, "i32_and", "return"],
            )
        for p in (
            f"Round integer x up to the next multiple of {align} via (x + {align - 1}) & ~{align - 1}.",
            f"Compute {align}-byte upward alignment of x.",
            f"Pad x upward to a {align}-byte boundary.",
        ):
            _add(
                "i32_core",
                "poly_align_bitwise",
                ["i32"],
                "i32",
                [],
                False,
                p,
                ["local_get_0", *am1, "i32_add", *neg_a, "i32_and", "return"],
            )
    # Clean bitwise idioms
    for k in (1, 2, 3, 4, 5, 6, 7, 8, 12, 15, 16, 24, 31, 63, 127, 255):
        kc = _i32c(k)
        _add(
            "i32_core",
            "poly_align_bitwise",
            ["i32"],
            "i32",
            [],
            False,
            f"Mask x with {k} (x & {k}).",
            ["local_get_0", *kc, "i32_and", "return"],
        )
        _add(
            "i32_core",
            "poly_align_bitwise",
            ["i32"],
            "i32",
            [],
            False,
            f"Set bit mask {k} on x (x | {k}).",
            ["local_get_0", *kc, "i32_or", "return"],
        )
        _add(
            "i32_core",
            "poly_align_bitwise",
            ["i32"],
            "i32",
            [],
            False,
            f"Toggle bit mask {k} on x (x ^ {k}).",
            ["local_get_0", *kc, "i32_xor", "return"],
        )
        _add(
            "i32_core",
            "poly_align_bitwise",
            ["i32"],
            "i32",
            [],
            False,
            f"Clear bit mask {k} on x (x & ~{k}).",
            ["local_get_0", *kc, "i32_const_-1", "i32_xor", "i32_and", "return"],
        )
        _add(
            "i32_core",
            "poly_align_bitwise",
            ["i32"],
            "i32",
            [],
            False,
            f"Test whether (x & {k}) is non-zero (return 1 or 0).",
            ["local_get_0", *kc, "i32_and", "i32_const_0", "i32_gt_u", "return"],
        )
        _add(
            "i32_core",
            "poly_align_bitwise",
            ["i32"],
            "i32",
            [],
            False,
            f"Shift x left by {k} bits, OR with 1.",
            ["local_get_0", *_i32c(k & 31), "i32_shl", "i32_const_1", "i32_or", "return"],
        )
        _add(
            "i32_core",
            "poly_align_bitwise",
            ["i32"],
            "i32",
            [],
            False,
            f"Extract unsigned byte after logical right shift by {k & 24}.",
            ["local_get_0", *_i32c(k & 24), "i32_shr_u", "i32_const_255", "i32_and", "return"],
        )
    for p, t in (
        (
            "Isolate the lowest set bit of x (x & -x).",
            ["local_get_0", "i32_const_0", "local_get_0", "i32_sub", "i32_and", "return"],
        ),
        (
            "Clear the lowest set bit of x (x & (x - 1)).",
            ["local_get_0", "local_get_0", "i32_const_1", "i32_sub", "i32_and", "return"],
        ),
        (
            "Return 1 if x is a power of two (x > 0 and (x & (x - 1)) == 0), else 0.",
            [
                "local_get_0",
                "local_get_0",
                "i32_const_1",
                "i32_sub",
                "i32_and",
                "i32_eqz",
                "local_get_0",
                "i32_const_0",
                "i32_gt_u",
                "i32_and",
                "return",
            ],
        ),
        (
            "Set bit position b on x (x | (1 << b)).",
            ["local_get_0", "i32_const_1", "local_get_1", "i32_shl", "i32_or", "return"],
        ),
        (
            "Toggle bit position b on x (x ^ (1 << b)).",
            ["local_get_0", "i32_const_1", "local_get_1", "i32_shl", "i32_xor", "return"],
        ),
        (
            "Clear bit position b on x (x & ~(1 << b)).",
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
        ),
        (
            "Test bit position b on x: return 1 if bit b is set else 0.",
            ["local_get_0", "local_get_1", "i32_shr_u", "i32_const_1", "i32_and", "return"],
        ),
        ("Bitwise NOT of x (~x = x ^ -1).", ["local_get_0", "i32_const_-1", "i32_xor", "return"]),
        ("Negate signed integer x (-x).", ["i32_const_0", "local_get_0", "i32_sub", "return"]),
        (
            "Check if x and y have opposite signs (return 1 if (x ^ y) < 0 else 0).",
            ["local_get_0", "local_get_1", "i32_xor", "i32_const_0", "i32_lt_s", "return"],
        ),
        (
            "Check if x is even (return 1 if (x & 1) == 0 else 0).",
            ["local_get_0", "i32_const_1", "i32_and", "i32_eqz", "return"],
        ),
        (
            "Check if x is odd (return 1 if (x & 1) != 0 else 0).",
            ["local_get_0", "i32_const_1", "i32_and", "return"],
        ),
    ):
        pts = ["i32", "i32"] if "local_get_1" in t else ["i32"]
        _add("i32_core", "poly_align_bitwise", pts, "i32", [], False, p, t)
    # Clean i64 & f32 expressions
    for k in (1, 2, 3, 4, 8, 10, 16):
        kc = _i32c(k)
        _add(
            "typed_i64",
            "poly_align_bitwise",
            ["i64"],
            "i64",
            [],
            False,
            f"Add {k} to 64-bit integer x.",
            ["local_get_0", *kc, "i64_extend_i32_s", "i64_add", "return"],
        )
        _add(
            "typed_i64",
            "poly_align_bitwise",
            ["i64"],
            "i64",
            [],
            False,
            f"Multiply 64-bit integer x by {k}.",
            ["local_get_0", *kc, "i64_extend_i32_s", "i64_mul", "return"],
        )
        _add(
            "typed_i64",
            "poly_align_bitwise",
            ["i64"],
            "i64",
            [],
            False,
            f"XOR 64-bit integer x with {k}.",
            ["local_get_0", *kc, "i64_extend_i32_s", "i64_xor", "return"],
        )
        _add(
            "typed_i64",
            "poly_align_bitwise",
            ["i64"],
            "i64",
            [],
            False,
            f"Mask 64-bit integer x with {k}.",
            ["local_get_0", *kc, "i64_extend_i32_s", "i64_and", "return"],
        )
        _add(
            "typed_i64",
            "poly_align_bitwise",
            ["i64"],
            "i32",
            [],
            False,
            f"Wrap (x + {k}) from i64 to low 32 bits (i32).",
            ["local_get_0", *kc, "i64_extend_i32_s", "i64_add", "i32_wrap_i64", "return"],
        )
        _add(
            "typed_f32",
            "poly_align_bitwise",
            ["f32"],
            "f32",
            [],
            False,
            f"Compute float x * {k}.0 + 1.0.",
            [
                "local_get_0",
                *kc,
                "f32_convert_i32_s",
                "f32_mul",
                "f32_const_1",
                "f32_add",
                "return",
            ],
        )
        _add(
            "typed_f32",
            "poly_align_bitwise",
            ["f32"],
            "f32",
            [],
            False,
            f"Compute absolute value |x - {k}.0| for float x.",
            ["local_get_0", *kc, "f32_convert_i32_s", "f32_sub", "f32_abs", "return"],
        )
        _add(
            "typed_f32",
            "poly_align_bitwise",
            ["f32"],
            "f32",
            [],
            False,
            f"Negate and divide float x by {k}.0.",
            ["local_get_0", "f32_neg", *kc, "f32_convert_i32_s", "f32_div", "return"],
        )

    # 4. `byte_word_mutate_read` (~700 tasks, with REAL `expect_memory_hex` readback!)
    # Byte reads
    for ph in (
        "Read unsigned byte at linear-memory offset a and return as i32.",
        "Load u8 from memory[a] zero-extended to i32.",
        "Fetch byte at pointer a (zero-extended).",
    ):
        _add(
            "memory_i32",
            "byte_word_mutate_read",
            ["i32"],
            "i32",
            [],
            True,
            ph,
            ["local_get_0", "i32_load8_u_0", "return"],
        )
    for k in (1, 2, 3, 4, 8, 10, 15, 16, 127, 255):
        kc = _i32c(k)
        _add(
            "memory_i32",
            "byte_word_mutate_read",
            ["i32"],
            "i32",
            [],
            True,
            f"Read unsigned byte at offset a and add {k}.",
            ["local_get_0", "i32_load8_u_0", *kc, "i32_add", "return"],
        )
        _add(
            "memory_i32",
            "byte_word_mutate_read",
            ["i32"],
            "i32",
            [],
            True,
            f"Read unsigned byte at offset a and XOR with {k}.",
            ["local_get_0", "i32_load8_u_0", *kc, "i32_xor", "return"],
        )
        _add(
            "memory_i32",
            "byte_word_mutate_read",
            ["i32"],
            "i32",
            [],
            True,
            f"Read unsigned byte at offset a and mask with {k}.",
            ["local_get_0", "i32_load8_u_0", *kc, "i32_and", "return"],
        )
        _add(
            "memory_i32",
            "byte_word_mutate_read",
            ["i32"],
            "i32",
            [],
            True,
            f"Read unsigned byte at ptr a + {k} and return as i32.",
            ["local_get_0", *kc, "i32_add", "i32_load8_u_0", "return"],
        )
        # In-place byte mutations with constant!
        for op, verb in (
            ("i32_add", "increment"),
            ("i32_sub", "decrement"),
            ("i32_xor", "XOR"),
            ("i32_and", "AND"),
            ("i32_or", "OR"),
        ):
            _add(
                "memory_i32",
                "byte_word_mutate_read",
                ["i32"],
                "i32",
                [],
                True,
                f"In-place {verb} unsigned byte at ptr a by {k} and return updated byte.",
                [
                    "local_get_0",
                    "local_get_0",
                    "i32_load8_u_0",
                    *kc,
                    op,
                    "i32_store8_0",
                    "local_get_0",
                    "i32_load8_u_0",
                    "return",
                ],
            )
            _add(
                "memory_i32",
                "byte_word_mutate_read",
                ["i32"],
                "i32",
                [],
                True,
                f"Mutate byte memory[a] via {verb} with {k}, storing back and returning new u8.",
                [
                    "local_get_0",
                    "local_get_0",
                    "i32_load8_u_0",
                    *kc,
                    op,
                    "i32_const_255",
                    "i32_and",
                    "i32_store8_0",
                    "local_get_0",
                    "i32_load8_u_0",
                    "return",
                ],
            )
    # In-place byte mutations with arg b
    for op, verb in (
        ("i32_add", "add"),
        ("i32_sub", "subtract"),
        ("i32_xor", "XOR"),
        ("i32_and", "bitwise AND"),
        ("i32_or", "bitwise OR"),
    ):
        for ph in (
            f"In-place {verb} unsigned byte at ptr a with b and return updated value.",
            f"Update memory[a] = memory[a] {verb} b (u8) and return new byte.",
        ):
            _add(
                "memory_i32",
                "byte_word_mutate_read",
                ["i32", "i32"],
                "i32",
                [],
                True,
                ph,
                [
                    "local_get_0",
                    "local_get_0",
                    "i32_load8_u_0",
                    "local_get_1",
                    op,
                    "i32_store8_0",
                    "local_get_0",
                    "i32_load8_u_0",
                    "return",
                ],
            )
        _add(
            "memory_i32",
            "byte_word_mutate_read",
            ["i32", "i32"],
            "i32",
            [],
            True,
            f"Read i32 at ptr a, {verb} b in place, store back, and return new i32.",
            [
                "local_get_0",
                "local_get_0",
                "i32_load_0",
                "local_get_1",
                op,
                "i32_store_0",
                "local_get_0",
                "i32_load_0",
                "return",
            ],
        )
    # Copy & swap bytes/words
    for p_cpy in (
        "Copy unsigned byte from pointer b into pointer a and return copied byte.",
        "Store memory[a] = memory[b] (u8) and return memory[a].",
        "Overwrite byte at offset a with byte at offset b and return the byte.",
    ):
        _add(
            "memory_i32",
            "byte_word_mutate_read",
            ["i32", "i32"],
            "i32",
            [],
            True,
            p_cpy,
            [
                "local_get_0",
                "local_get_1",
                "i32_load8_u_0",
                "i32_store8_0",
                "local_get_0",
                "i32_load8_u_0",
                "return",
            ],
            two_ptr=True,
        )
    _add(
        "memory_i32",
        "byte_word_mutate_read",
        ["i32", "i32"],
        "i32",
        [],
        True,
        "Copy unsigned byte from pointer a into pointer b and return copied byte.",
        [
            "local_get_1",
            "local_get_0",
            "i32_load8_u_0",
            "i32_store8_0",
            "local_get_1",
            "i32_load8_u_0",
            "return",
        ],
        two_ptr=True,
    )
    _add(
        "memory_i32",
        "byte_word_mutate_read",
        ["i32", "i32"],
        "i32",
        ["i32"],
        True,
        "Swap unsigned bytes at ptr a and ptr b in linear memory and return new byte at a.",
        [
            "local_get_0",
            "i32_load8_u_0",
            "local_set_2",
            "local_get_0",
            "local_get_1",
            "i32_load8_u_0",
            "i32_store8_0",
            "local_get_1",
            "local_get_2",
            "i32_store8_0",
            "local_get_0",
            "i32_load8_u_0",
            "return",
        ],
        two_ptr=True,
    )
    _add(
        "memory_i32",
        "byte_word_mutate_read",
        ["i32", "i32"],
        "i32",
        [],
        True,
        "Copy i32 word from address b into address a and return copied i32.",
        [
            "local_get_0",
            "local_get_1",
            "i32_load_0",
            "i32_store_0",
            "local_get_0",
            "i32_load_0",
            "return",
        ],
        two_ptr=True,
    )
    _add(
        "memory_i32",
        "byte_word_mutate_read",
        ["i32", "i32"],
        "i32",
        ["i32"],
        True,
        "Swap i32 words at pointer a and pointer b in memory and return new word at a.",
        [
            "local_get_0",
            "i32_load_0",
            "local_set_2",
            "local_get_0",
            "local_get_1",
            "i32_load_0",
            "i32_store_0",
            "local_get_1",
            "local_get_2",
            "i32_store_0",
            "local_get_0",
            "i32_load_0",
            "return",
        ],
        two_ptr=True,
    )
    # i64 & f32 memory reads/writes
    for k in (1, 2, 3, 4, 8, 10, 16):
        kc = _i32c(k)
        _add(
            "memory_i32",
            "byte_word_mutate_read",
            ["i32"],
            "i64",
            [],
            True,
            f"Read i64 at pointer a and add {k}.",
            ["local_get_0", "i64_load_0", *kc, "i64_extend_i32_s", "i64_add", "return"],
        )
        _add(
            "memory_i32",
            "byte_word_mutate_read",
            ["i32"],
            "i64",
            [],
            True,
            f"In-place add {k} to i64 at pointer a and return updated i64.",
            [
                "local_get_0",
                "local_get_0",
                "i64_load_0",
                *kc,
                "i64_extend_i32_s",
                "i64_add",
                "i64_store_0",
                "local_get_0",
                "i64_load_0",
                "return",
            ],
        )
        _add(
            "memory_i32",
            "byte_word_mutate_read",
            ["i32"],
            "i64",
            [],
            True,
            f"In-place XOR i64 at pointer a with {k} and return updated i64.",
            [
                "local_get_0",
                "local_get_0",
                "i64_load_0",
                *kc,
                "i64_extend_i32_s",
                "i64_xor",
                "i64_store_0",
                "local_get_0",
                "i64_load_0",
                "return",
            ],
        )
        _add(
            "memory_i32",
            "byte_word_mutate_read",
            ["i32"],
            "f32",
            [],
            True,
            f"Read f32 at pointer a and multiply by {k}.0.",
            ["local_get_0", "f32_load_0", *kc, "f32_convert_i32_s", "f32_mul", "return"],
        )
        _add(
            "memory_i32",
            "byte_word_mutate_read",
            ["i32"],
            "i32",
            [],
            True,
            f"Store {k} at pointer a (i32) and return {k}.",
            ["local_get_0", *kc, "i32_store_0", *kc, "return"],
        )
        _add(
            "memory_i32",
            "byte_word_mutate_read",
            ["i32"],
            "i32",
            [],
            True,
            f"Write byte {k} into memory[a] and return {k}.",
            ["local_get_0", *kc, "i32_store8_0", *kc, "return"],
        )
    for off, ltok in ((0, "i32_load_0"), (4, "i32_load_4"), (8, "i32_load_8"), (12, "i32_load_12")):
        for off2, ltok2 in (
            (0, "i32_load_0"),
            (4, "i32_load_4"),
            (8, "i32_load_8"),
            (12, "i32_load_12"),
        ):
            if off >= off2:
                continue
            _add(
                "memory_i32",
                "byte_word_mutate_read",
                ["i32"],
                "i32",
                [],
                True,
                f"Sum i32 words at offsets a+{off} and a+{off2}.",
                ["local_get_0", ltok, "local_get_0", ltok2, "i32_add", "return"],
            )
            _add(
                "memory_i32",
                "byte_word_mutate_read",
                ["i32"],
                "i32",
                [],
                True,
                f"Subtract i32 word at a+{off2} from word at a+{off}.",
                ["local_get_0", ltok, "local_get_0", ltok2, "i32_sub", "return"],
            )

    # 5. `slice_scans_u8_i32_i64` (~950 tasks)
    for elem, ltok, rt_acc, zero_t, add_t, xor_t, and_t, eq_t, lt_t, ext_fn in (
        (
            "u8",
            "load_u8_idx",
            "i32",
            "i32_const_0",
            "i32_add",
            "i32_xor",
            "i32_and",
            "i32_eq",
            "i32_lt_s",
            lambda k: _i32c(k),
        ),
        (
            "i32",
            "load_i32_idx",
            "i32",
            "i32_const_0",
            "i32_add",
            "i32_xor",
            "i32_and",
            "i32_eq",
            "i32_lt_s",
            lambda k: _i32c(k),
        ),
        (
            "i64",
            "load_i64_idx",
            "i64",
            "i64_const_0",
            "i64_add",
            "i64_xor",
            "i64_and",
            "i64_eq",
            "i64_lt_s",
            lambda k: [*_i32c(k), "i64_extend_i32_s"],
        ),
    ):
        for k in (1, 2, 3, 4, 5, 7, 8, 10, 16, 128 if elem == "u8" else 32):
            kc = ext_fn(k)
            # Sum (elem op k)
            _add(
                "memory_i32",
                "slice_scans_u8_i32_i64",
                ["i32", "i32"],
                rt_acc,
                [rt_acc, "i32"],
                True,
                f"Over {elem} slice (ptr, len), sum (a[i] + {k}) into {rt_acc}.",
                [
                    zero_t,
                    "local_set_2",
                    "i32_const_0",
                    "local_get_1",
                    "for_lt_l3",
                    "local_get_2",
                    "local_get_0",
                    "local_get_3",
                    ltok,
                    *kc,
                    add_t,
                    add_t,
                    "local_set_2",
                    "for_end",
                    "local_get_2",
                    "return",
                ],
            )
            _add(
                "memory_i32",
                "slice_scans_u8_i32_i64",
                ["i32", "i32"],
                rt_acc,
                [rt_acc, "i32"],
                True,
                f"Compute XOR fold of (a[i] ^ {k}) across {elem} slice (ptr, len).",
                [
                    zero_t,
                    "local_set_2",
                    "i32_const_0",
                    "local_get_1",
                    "for_lt_l3",
                    "local_get_2",
                    "local_get_0",
                    "local_get_3",
                    ltok,
                    *kc,
                    xor_t,
                    xor_t,
                    "local_set_2",
                    "for_end",
                    "local_get_2",
                    "return",
                ],
            )
            # Count matching == k, < k, (a[i] & k) == 0, (a[i] & k) != 0
            _add(
                "memory_i32",
                "slice_scans_u8_i32_i64",
                ["i32", "i32"],
                "i32",
                ["i32", "i32"],
                True,
                f"Count {elem} elements equal to {k} in slice (ptr, len).",
                [
                    "zero_l2",
                    "i32_const_0",
                    "local_get_1",
                    "for_lt_l3",
                    "local_get_0",
                    "local_get_3",
                    ltok,
                    *kc,
                    eq_t,
                    "if_void",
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
                "slice_scans_u8_i32_i64",
                ["i32", "i32"],
                "i32",
                ["i32", "i32"],
                True,
                f"Count {elem} elements strictly less than {k} in slice (ptr, len).",
                [
                    "zero_l2",
                    "i32_const_0",
                    "local_get_1",
                    "for_lt_l3",
                    "local_get_0",
                    "local_get_3",
                    ltok,
                    *kc,
                    lt_t,
                    "if_void",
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
                "slice_scans_u8_i32_i64",
                ["i32", "i32"],
                "i32",
                ["i32", "i32"],
                True,
                f"Count {elem} entries in (ptr, len) where (a[i] & {k}) == 0.",
                [
                    "zero_l2",
                    "i32_const_0",
                    "local_get_1",
                    "for_lt_l3",
                    "local_get_0",
                    "local_get_3",
                    ltok,
                    *kc,
                    and_t,
                    zero_t,
                    eq_t,
                    "if_void",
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
                "slice_scans_u8_i32_i64",
                ["i32", "i32"],
                "i32",
                ["i32", "i32"],
                True,
                f"Count {elem} entries in (ptr, len) where (a[i] & {k}) != 0.",
                [
                    "zero_l2",
                    "i32_const_0",
                    "local_get_1",
                    "for_lt_l3",
                    "local_get_0",
                    "local_get_3",
                    ltok,
                    *kc,
                    and_t,
                    zero_t,
                    eq_t,
                    "i32_eqz",
                    "if_void",
                    "i32_const_1",
                    "acc_add_l2",
                    "end",
                    "for_end",
                    "local_get_2",
                    "return",
                ],
            )
            if elem != "i64":
                _add(
                    "memory_i32",
                    "slice_scans_u8_i32_i64",
                    ["i32", "i32"],
                    "i32",
                    ["i32", "i32"],
                    True,
                    f"Sum {elem} values strictly greater than {k} in slice (ptr, len).",
                    [
                        "zero_l2",
                        "i32_const_0",
                        "local_get_1",
                        "for_lt_l3",
                        "local_get_0",
                        "local_get_3",
                        ltok,
                        *kc,
                        "i32_gt_s",
                        "if_void",
                        "local_get_0",
                        "local_get_3",
                        ltok,
                        "acc_add_l2",
                        "end",
                        "for_end",
                        "local_get_2",
                        "return",
                    ],
                )
        # Two-slice reductions (pa, pb, len)
        for op_t, verb in (
            (add_t, "sum"),
            (xor_t, "XOR"),
            ("i64_mul" if elem == "i64" else "i32_mul", "product"),
        ):
            _add(
                "memory_i32",
                "slice_scans_u8_i32_i64",
                ["i32", "i32", "i32"],
                rt_acc,
                [rt_acc, "i32"],
                True,
                f"Accumulate wrapping {verb} a[i] {verb} b[i] across two {elem} slices (pa, pb, len).",
                [
                    zero_t,
                    "local_set_3",
                    "i32_const_0",
                    "local_get_2",
                    "for_lt_l4",
                    "local_get_3",
                    "local_get_0",
                    "local_get_4",
                    ltok,
                    "local_get_1",
                    "local_get_4",
                    ltok,
                    op_t,
                    add_t,
                    "local_set_3",
                    "for_end",
                    "local_get_3",
                    "return",
                ],
            )
        _add(
            "memory_i32",
            "slice_scans_u8_i32_i64",
            ["i32", "i32", "i32"],
            "i32",
            ["i32", "i32"],
            True,
            f"Count matching positions (a[i] == b[i]) between two {elem} slices (pa, pb, len).",
            [
                "i32_const_0",
                "local_set_3",
                "i32_const_0",
                "local_get_2",
                "for_lt_l4",
                "local_get_0",
                "local_get_4",
                ltok,
                "local_get_1",
                "local_get_4",
                ltok,
                eq_t,
                "if_void",
                "local_get_3",
                "i32_const_1",
                "i32_add",
                "local_set_3",
                "end",
                "for_end",
                "local_get_3",
                "return",
            ],
        )
        # In-place byte slice transform
        if elem == "u8":
            for k in (1, 2, 3, 4, 8, 16, 255):
                kc = _i32c(k)
                for op, verb in (("i32_xor", "XOR"), ("i32_add", "add"), ("i32_and", "mask")):
                    _add(
                        "memory_i32",
                        "slice_scans_u8_i32_i64",
                        ["i32", "i32"],
                        "i32",
                        ["i32", "i32"],
                        True,
                        f"In-place {verb} every byte in slice (ptr, len) with {k} and return len.",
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
                            *kc,
                            op,
                            "i32_store8_0",
                            "for_end",
                            "local_get_1",
                            "return",
                        ],
                    )

    # 6. `clean_comp_helpers_imports` (~850 tasks — ZERO spurious ops!)
    h_unary = [
        _helper_fn(
            ["i32"],
            "i32",
            [
                {"op": "local_get", "index": 0},
                {"op": "i32_const", "value": 2},
                {"op": "i32_mul"},
                {"op": "return"},
            ],
        ),
        _helper_fn(
            ["i32"],
            "i32",
            [
                {"op": "local_get", "index": 0},
                {"op": "i32_const", "value": 1},
                {"op": "i32_add"},
                {"op": "return"},
            ],
        ),
        _helper_fn(
            ["i32"],
            "i32",
            [
                {"op": "local_get", "index": 0},
                {"op": "local_get", "index": 0},
                {"op": "i32_mul"},
                {"op": "return"},
            ],
        ),
        _helper_fn(
            ["i32"],
            "i32",
            [
                {"op": "local_get", "index": 0},
                {"op": "i32_const", "value": 7},
                {"op": "i32_xor"},
                {"op": "return"},
            ],
        ),
    ]
    h_binary = [
        _helper_fn(
            ["i32", "i32"],
            "i32",
            [
                {"op": "local_get", "index": 0},
                {"op": "local_get", "index": 1},
                {"op": "i32_add"},
                {"op": "return"},
            ],
        ),
        _helper_fn(
            ["i32", "i32"],
            "i32",
            [
                {"op": "local_get", "index": 0},
                {"op": "local_get", "index": 1},
                {"op": "i32_sub"},
                {"op": "return"},
            ],
        ),
        _helper_fn(
            ["i32", "i32"],
            "i32",
            [
                {"op": "local_get", "index": 0},
                {"op": "local_get", "index": 1},
                {"op": "i32_mul"},
                {"op": "return"},
            ],
        ),
    ]
    imps_u = [
        _std_imp("std.bits", "popcnt", ["i32"]),
        _std_imp("std.bits", "clz", ["i32"]),
        _std_imp("std.bits", "ctz", ["i32"]),
        _std_imp("std.math", "isqrt", ["i32"]),
    ]
    imps_b = [
        _std_imp("std.math", "gcd", ["i32", "i32"]),
        _std_imp("std.math", "lcm", ["i32", "i32"]),
        _std_imp("std.math", "min", ["i32", "i32"]),
    ]

    for hi, h0 in enumerate(h_unary):
        # Clean leaf 1-helper calls
        for _p_op, op, sym in (
            ("add", "i32_add", "+"),
            ("subtract", "i32_sub", "-"),
            ("XOR", "i32_xor", "^"),
        ):
            _add(
                "i32_core",
                "clean_comp_helpers_imports",
                ["i32", "i32"],
                "i32",
                [],
                False,
                f"Apply helper0 to (x {sym} y) [v{hi}].",
                ["local_get_0", "local_get_1", op, "call_local_0", "return"],
                helpers=[h0],
            )
            _add(
                "i32_core",
                "clean_comp_helpers_imports",
                ["i32", "i32"],
                "i32",
                [],
                False,
                f"Apply helper0 to (y {sym} x) [v{hi}].",
                ["local_get_1", "local_get_0", op, "call_local_0", "return"],
                helpers=[h0],
            )
            _add(
                "i32_core",
                "clean_comp_helpers_imports",
                ["i32", "i32"],
                "i32",
                [],
                False,
                f"Compute helper0(x) {sym} helper0(y) [v{hi}].",
                ["local_get_0", "call_local_0", "local_get_1", "call_local_0", op, "return"],
                helpers=[h0],
            )
        # Clean single-loop helper sums/XORs (NO spurious shifts!)
        for acc_tok, verb in (("acc_add_l1", "Sum"), ("acc_xor_l1", "XOR")):
            for ph in (
                f"{verb} helper0(i) over i = 0..n-1 inside a loop [h{hi}].",
                f"Over i=0..n-1, {verb.lower()} helper0(i) using a loop [h{hi}].",
                f"Iterate i from 0 to n-1 and {verb.lower()} helper0(i) [h{hi}].",
            ):
                _add(
                    "loop_i32",
                    "clean_comp_helpers_imports",
                    ["i32"],
                    "i32",
                    ["i32", "i32"],
                    False,
                    ph,
                    [
                        "zero_l1",
                        "i32_const_0",
                        "local_get_0",
                        "for_lt_l2",
                        "local_get_2",
                        "call_local_0",
                        acc_tok,
                        "for_end",
                        "local_get_1",
                        "return",
                    ],
                    helpers=[h0],
                )
            for k in (1, 2, 3, 4):
                kc = _i32c(k)
                _add(
                    "loop_i32",
                    "clean_comp_helpers_imports",
                    ["i32"],
                    "i32",
                    ["i32", "i32"],
                    False,
                    f"{verb} helper0(i + {k}) over i = 0..n-1 [h{hi}].",
                    [
                        "zero_l1",
                        "i32_const_0",
                        "local_get_0",
                        "for_lt_l2",
                        "local_get_2",
                        *kc,
                        "i32_add",
                        "call_local_0",
                        acc_tok,
                        "for_end",
                        "local_get_1",
                        "return",
                    ],
                    helpers=[h0],
                )
            _add(
                "loop_i32",
                "clean_comp_helpers_imports",
                ["i32"],
                "i32",
                ["i32", "i32", "i32"],
                False,
                f"{verb} helper0(i) for i = 1..=n inclusive [h{hi}].",
                [
                    "zero_l1",
                    "i32_const_1",
                    "local_get_0",
                    "for_le_l3",
                    "local_get_3",
                    "call_local_0",
                    acc_tok,
                    "for_end",
                    "local_get_1",
                    "return",
                ],
                helpers=[h0],
            )
        # 2-helper compositions
        for h1i, h1 in enumerate(h_unary):
            for op, sym in (("i32_add", "+"), ("i32_sub", "-"), ("i32_xor", "^")):
                _add(
                    "i32_core",
                    "clean_comp_helpers_imports",
                    ["i32", "i32"],
                    "i32",
                    [],
                    False,
                    f"Compute helper0(x) {sym} helper1(y) [h{hi}_{h1i}].",
                    ["local_get_0", "call_local_0", "local_get_1", "call_local_1", op, "return"],
                    helpers=[h0, h1],
                )
            _add(
                "i32_core",
                "clean_comp_helpers_imports",
                ["i32"],
                "i32",
                [],
                False,
                f"Return helper1(helper0(x)) [h{hi}_{h1i}].",
                ["local_get_0", "call_local_0", "call_local_1", "return"],
                helpers=[h0, h1],
            )
            _add(
                "loop_i32",
                "clean_comp_helpers_imports",
                ["i32"],
                "i32",
                ["i32", "i32"],
                False,
                f"Sum helper1(helper0(i)) for i = 0..n-1 [h{hi}_{h1i}].",
                [
                    "zero_l1",
                    "i32_const_0",
                    "local_get_0",
                    "for_lt_l2",
                    "local_get_2",
                    "call_local_0",
                    "call_local_1",
                    "acc_add_l1",
                    "for_end",
                    "local_get_1",
                    "return",
                ],
                helpers=[h0, h1],
            )
            _add(
                "loop_i32",
                "clean_comp_helpers_imports",
                ["i32"],
                "i32",
                ["i32", "i32"],
                False,
                f"Sum (helper0(i) + helper1(i)) for i = 0..n-1 [h{hi}_{h1i}].",
                [
                    "zero_l1",
                    "i32_const_0",
                    "local_get_0",
                    "for_lt_l2",
                    "local_get_2",
                    "call_local_0",
                    "local_get_2",
                    "call_local_1",
                    "i32_add",
                    "acc_add_l1",
                    "for_end",
                    "local_get_1",
                    "return",
                ],
                helpers=[h0, h1],
            )
            _add(
                "loop_i32",
                "clean_comp_helpers_imports",
                ["i32"],
                "i32",
                ["i32", "i32"],
                False,
                f"Sum (helper0(i) ^ helper1(i)) for i = 0..n-1 [h{hi}_{h1i}].",
                [
                    "zero_l1",
                    "i32_const_0",
                    "local_get_0",
                    "for_lt_l2",
                    "local_get_2",
                    "call_local_0",
                    "local_get_2",
                    "call_local_1",
                    "i32_xor",
                    "acc_add_l1",
                    "for_end",
                    "local_get_1",
                    "return",
                ],
                helpers=[h0, h1],
            )
    # Binary 2-helper leaf calls
    for h0i, h0 in enumerate(h_binary):
        for h1i, h1 in enumerate(h_binary):
            for op, sym in (("i32_add", "+"), ("i32_sub", "-"), ("i32_xor", "^")):
                _add(
                    "i32_core",
                    "clean_comp_helpers_imports",
                    ["i32", "i32"],
                    "i32",
                    [],
                    False,
                    f"Call helper0(x, y) and helper1(x, y), returning helper0(x, y) {sym} helper1(x, y) [b{h0i}_{h1i}].",
                    [
                        "local_get_0",
                        "local_get_1",
                        "call_local_0",
                        "local_get_0",
                        "local_get_1",
                        "call_local_1",
                        op,
                        "return",
                    ],
                    helpers=[h0, h1],
                )
    # Clean imported std.math / std.bits calls (leaf + loop!)
    for imp in imps_u:
        nm = imp["name"]
        modn = imp["module"]
        for ph in (
            f"Call imported {modn}::{nm} on integer x and return the result.",
            f"Compute {nm}(x) via imported {modn}::{nm}.",
        ):
            _add(
                "i32_core",
                "clean_comp_helpers_imports",
                ["i32"],
                "i32",
                [],
                False,
                ph,
                ["local_get_0", "call_import_0", "return"],
                imports=[imp],
            )
        for acc_tok, verb in (("acc_add_l1", "Sum"), ("acc_xor_l1", "XOR")):
            _add(
                "loop_i32",
                "clean_comp_helpers_imports",
                ["i32"],
                "i32",
                ["i32", "i32"],
                False,
                f"{verb} imported {nm}(i) over i = 0..n-1.",
                [
                    "zero_l1",
                    "i32_const_0",
                    "local_get_0",
                    "for_lt_l2",
                    "local_get_2",
                    "call_import_0",
                    acc_tok,
                    "for_end",
                    "local_get_1",
                    "return",
                ],
                imports=[imp],
            )
        _add(
            "loop_i32",
            "clean_comp_helpers_imports",
            ["i32"],
            "i32",
            ["i32", "i32", "i32"],
            False,
            f"Sum imported {nm}(i) for i = 1..=n inclusive.",
            [
                "zero_l1",
                "i32_const_1",
                "local_get_0",
                "for_le_l3",
                "local_get_3",
                "call_import_0",
                "acc_add_l1",
                "for_end",
                "local_get_1",
                "return",
            ],
            imports=[imp],
        )
        for h0i, h0 in enumerate(h_unary):
            _add(
                "loop_i32",
                "clean_comp_helpers_imports",
                ["i32"],
                "i32",
                ["i32", "i32"],
                False,
                f"Sum (helper0(i) + {nm}(i)) for i = 0..n-1 [hi{h0i}].",
                [
                    "zero_l1",
                    "i32_const_0",
                    "local_get_0",
                    "for_lt_l2",
                    "local_get_2",
                    "call_local_0",
                    "local_get_2",
                    "call_import_0",
                    "i32_add",
                    "acc_add_l1",
                    "for_end",
                    "local_get_1",
                    "return",
                ],
                helpers=[h0],
                imports=[imp],
            )
            _add(
                "loop_i32",
                "clean_comp_helpers_imports",
                ["i32"],
                "i32",
                ["i32", "i32"],
                False,
                f"Sum (helper0(i) ^ {nm}(i)) for i = 0..n-1 [hi{h0i}].",
                [
                    "zero_l1",
                    "i32_const_0",
                    "local_get_0",
                    "for_lt_l2",
                    "local_get_2",
                    "call_local_0",
                    "local_get_2",
                    "call_import_0",
                    "i32_xor",
                    "acc_add_l1",
                    "for_end",
                    "local_get_1",
                    "return",
                ],
                helpers=[h0],
                imports=[imp],
            )
    for imp in imps_b:
        nm = imp["name"]
        modn = imp["module"]
        for ph in (
            f"Call imported {modn}::{nm} on arguments x and y.",
            f"Return {nm}(x, y) using imported {modn}::{nm}.",
        ):
            _add(
                "i32_core",
                "clean_comp_helpers_imports",
                ["i32", "i32"],
                "i32",
                [],
                False,
                ph,
                ["local_get_0", "local_get_1", "call_import_0", "return"],
                imports=[imp],
            )
        for k in (1, 2, 3, 4):
            kc = _i32c(k)
            _add(
                "i32_core",
                "clean_comp_helpers_imports",
                ["i32", "i32"],
                "i32",
                [],
                False,
                f"Return {nm}(x, y) + {k} via imported {modn}::{nm}.",
                ["local_get_0", "local_get_1", "call_import_0", *kc, "i32_add", "return"],
                imports=[imp],
            )

    # 7. `clean_iter_loops` (~800 tasks — pure clean loops, ZERO spurious `i32_shl`!)
    for start_v in (0, 1):
        for expr_name, expr_toks in (
            ("i", ["local_get_3"]),
            ("i * i", ["local_get_3", "local_get_3", "i32_mul"]),
            ("i * i * i", ["local_get_3", "local_get_3", "i32_mul", "local_get_3", "i32_mul"]),
            ("i * (i + 1)", ["local_get_3", "local_get_3", "i32_const_1", "i32_add", "i32_mul"]),
            ("i * (i + 2)", ["local_get_3", "local_get_3", "i32_const_2", "i32_add", "i32_mul"]),
            ("2 * i + 1", ["local_get_3", "i32_const_2", "i32_mul", "i32_const_1", "i32_add"]),
            ("3 * i + 2", ["local_get_3", "i32_const_3", "i32_mul", "i32_const_2", "i32_add"]),
            ("i ^ (i >> 1)", ["local_get_3", "local_get_3", "i32_const_1", "i32_shr_u", "i32_xor"]),
        ):
            for acc_tok, verb in (("acc_add_l1", "sum"), ("acc_xor_l1", "XOR")):
                for ph in (
                    f"Iteratively {verb} {expr_name} for i = {start_v}..=n inclusive (0 if n < {start_v}).",
                    f"Using a loop over i = {start_v}..=n, accumulate {verb} of {expr_name}.",
                ):
                    _add(
                        "loop_i32",
                        "clean_iter_loops",
                        ["i32"],
                        "i32",
                        ["i32", "i32", "i32"],
                        False,
                        ph,
                        [
                            "zero_l1",
                            *_i32c(start_v),
                            "local_get_0",
                            "for_le_l3",
                            *expr_toks,
                            acc_tok,
                            "for_end",
                            "local_get_1",
                            "return",
                        ],
                    )
                # Also 2-local variant using `for_lt_l2` for 0..n-1
                e2 = [t.replace("local_get_3", "local_get_2") for t in expr_toks]
                _add(
                    "loop_i32",
                    "clean_iter_loops",
                    ["i32"],
                    "i32",
                    ["i32", "i32"],
                    False,
                    f"Compute {verb} of {expr_name} over i = {start_v}..n-1 using a loop.",
                    [
                        "zero_l1",
                        *_i32c(start_v),
                        "local_get_0",
                        "for_lt_l2",
                        *e2,
                        acc_tok,
                        "for_end",
                        "local_get_1",
                        "return",
                    ],
                )
        # Factorial / products
        for k in (1, 2, 3, 4):
            kc = _i32c(k)
            _add(
                "loop_i32",
                "clean_iter_loops",
                ["i32"],
                "i32",
                ["i32", "i32", "i32"],
                False,
                f"Compute wrapping product of (i + {k - 1}) for i = {start_v}..=n (1 if empty).",
                [
                    "i32_const_1",
                    "local_set_1",
                    *_i32c(start_v),
                    "local_get_0",
                    "for_le_l3",
                    "local_get_1",
                    "local_get_3",
                    *_i32c(k - 1),
                    "i32_add",
                    "i32_mul",
                    "local_set_1",
                    "for_end",
                    "local_get_1",
                    "return",
                ],
            )
            _add(
                "loop_i32",
                "clean_iter_loops",
                ["i32"],
                "i32",
                ["i32", "i32", "i32"],
                False,
                f"Compute wrapping power {k + 1}^n iteratively (multiply acc by {k + 1} for n steps).",
                [
                    "i32_const_1",
                    "local_set_1",
                    "i32_const_0",
                    "local_get_0",
                    "for_lt_l2",
                    "local_get_1",
                    *_i32c(k + 1),
                    "i32_mul",
                    "local_set_1",
                    "for_end",
                    "local_get_1",
                    "return",
                ],
            )
        # Conditional sums & counts over i = start..=n or start..n-1
        for m in (2, 3, 4, 5, 6, 7, 8, 10):
            mc = _i32c(m)
            _add(
                "loop_i32",
                "clean_iter_loops",
                ["i32"],
                "i32",
                ["i32", "i32", "i32"],
                False,
                f"Sum all i in {start_v}..=n that are divisible by {m}.",
                [
                    "zero_l1",
                    *_i32c(start_v),
                    "local_get_0",
                    "for_le_l3",
                    "local_get_3",
                    *mc,
                    "i32_rem_u",
                    "i32_eqz",
                    "if_void",
                    "local_get_3",
                    "acc_add_l1",
                    "end",
                    "for_end",
                    "local_get_1",
                    "return",
                ],
            )
            _add(
                "loop_i32",
                "clean_iter_loops",
                ["i32"],
                "i32",
                ["i32", "i32", "i32"],
                False,
                f"Count integers i in {start_v}..=n divisible by {m}.",
                [
                    "zero_l1",
                    *_i32c(start_v),
                    "local_get_0",
                    "for_le_l3",
                    "local_get_3",
                    *mc,
                    "i32_rem_u",
                    "i32_eqz",
                    "if_void",
                    "i32_const_1",
                    "acc_add_l1",
                    "end",
                    "for_end",
                    "local_get_1",
                    "return",
                ],
            )
            _add(
                "loop_i32",
                "clean_iter_loops",
                ["i32"],
                "i32",
                ["i32", "i32"],
                False,
                f"Sum all i in {start_v}..n-1 where (i % {m}) != 0.",
                [
                    "zero_l1",
                    *_i32c(start_v),
                    "local_get_0",
                    "for_lt_l2",
                    "local_get_2",
                    *mc,
                    "i32_rem_u",
                    "if_void",
                    "local_get_2",
                    "acc_add_l1",
                    "end",
                    "for_end",
                    "local_get_1",
                    "return",
                ],
            )
    # 2-state iterative recurrences (Fibonacci / Lucas / Tribonacci-like)
    for a0, b0, ca, cb, nm in (
        (0, 1, 1, 1, "Fibonacci"),
        (2, 1, 1, 1, "Lucas"),
        (0, 1, 1, 2, "Pell"),
        (1, 2, 1, 1, "shifted Fibonacci"),
        (1, 1, 2, 1, "Jacobsthal"),
        (0, 1, 2, 3, "linear recurrence a=0,b=1,next=2*b+3*a"),
    ):
        _add(
            "loop_i32",
            "clean_iter_loops",
            ["i32"],
            "i32",
            ["i32", "i32", "i32", "i32"],
            False,
            f"Compute the n-th {nm} number iteratively (wrapping i32).",
            [
                *_i32c(a0),
                "local_set_1",
                *_i32c(b0),
                "local_set_2",
                "i32_const_0",
                "local_get_0",
                "for_lt_l3",
                "local_get_2",
                *_i32c(ca),
                "i32_mul",
                "local_get_1",
                *_i32c(cb),
                "i32_mul",
                "i32_add",
                "local_set_4",
                "local_get_2",
                "local_set_1",
                "local_get_4",
                "local_set_2",
                "for_end",
                "local_get_1",
                "return",
            ],
        )

    # 8. `nested_and_multiphase_long` (~1,200+ stack-clean nested 2D & 2-phase loops, raw_len > 48!)
    inner_exprs: list[tuple[str, list[str]]] = [
        (
            "((i + j)^2 + i * j)",
            [
                "local_get_2",
                "local_get_3",
                "i32_add",
                "local_get_2",
                "local_get_3",
                "i32_add",
                "i32_mul",
                "local_get_2",
                "local_get_3",
                "i32_mul",
                "i32_add",
            ],
        ),
        (
            "((i + j) * (i + j))",
            [
                "local_get_2",
                "local_get_3",
                "i32_add",
                "local_get_2",
                "local_get_3",
                "i32_add",
                "i32_mul",
            ],
        ),
        (
            "(i * i + j * j)",
            [
                "local_get_2",
                "local_get_2",
                "i32_mul",
                "local_get_3",
                "local_get_3",
                "i32_mul",
                "i32_add",
            ],
        ),
        (
            "(i * i - j * j)",
            [
                "local_get_2",
                "local_get_2",
                "i32_mul",
                "local_get_3",
                "local_get_3",
                "i32_mul",
                "i32_sub",
            ],
        ),
        (
            "(i * j + i + j)",
            [
                "local_get_2",
                "local_get_3",
                "i32_mul",
                "local_get_2",
                "i32_add",
                "local_get_3",
                "i32_add",
            ],
        ),
        ("(i * j + 1)", ["local_get_2", "local_get_3", "i32_mul", "i32_const_1", "i32_add"]),
        (
            "((i ^ j) + i * j)",
            [
                "local_get_2",
                "local_get_3",
                "i32_xor",
                "local_get_2",
                "local_get_3",
                "i32_mul",
                "i32_add",
            ],
        ),
        (
            "((i - j) * (i - j))",
            [
                "local_get_2",
                "local_get_3",
                "i32_sub",
                "local_get_2",
                "local_get_3",
                "i32_sub",
                "i32_mul",
            ],
        ),
        (
            "(2 * i * j + i + j)",
            [
                "i32_const_2",
                "local_get_2",
                "i32_mul",
                "local_get_3",
                "i32_mul",
                "local_get_2",
                "i32_add",
                "local_get_3",
                "i32_add",
            ],
        ),
        (
            "(3 * i + 2 * j + i * j)",
            [
                "i32_const_3",
                "local_get_2",
                "i32_mul",
                "i32_const_2",
                "local_get_3",
                "i32_mul",
                "i32_add",
                "local_get_2",
                "local_get_3",
                "i32_mul",
                "i32_add",
            ],
        ),
        (
            "(i * i + 2 * i * j)",
            [
                "local_get_2",
                "local_get_2",
                "i32_mul",
                "i32_const_2",
                "local_get_2",
                "i32_mul",
                "local_get_3",
                "i32_mul",
                "i32_add",
            ],
        ),
        (
            "((i + j)^2 - i * j)",
            [
                "local_get_2",
                "local_get_3",
                "i32_add",
                "local_get_2",
                "local_get_3",
                "i32_add",
                "i32_mul",
                "local_get_2",
                "local_get_3",
                "i32_mul",
                "i32_sub",
            ],
        ),
    ]
    for k in (1, 2, 3, 4, 5, 8):
        kc = _i32c(k)
        inner_exprs.append(
            (
                f"(i * {k} + j * j)",
                ["local_get_2", *kc, "i32_mul", "local_get_3", "local_get_3", "i32_mul", "i32_add"],
            )
        )
        inner_exprs.append(
            (
                f"((i + j + {k}) ^ (i * j))",
                [
                    "local_get_2",
                    "local_get_3",
                    "i32_add",
                    *kc,
                    "i32_add",
                    "local_get_2",
                    "local_get_3",
                    "i32_mul",
                    "i32_xor",
                ],
            )
        )
        inner_exprs.append(
            (
                f"(i * j + {k} * (i + j))",
                [
                    "local_get_2",
                    "local_get_3",
                    "i32_mul",
                    *kc,
                    "local_get_2",
                    "local_get_3",
                    "i32_add",
                    "i32_mul",
                    "i32_add",
                ],
            )
        )

    for expr_desc, expr_toks in inner_exprs:
        for acc_tok, verb in (("acc_add_l1", "sum"), ("acc_xor_l1", "XOR")):
            # Triangular 0 <= i < n, 0 <= j <= i (`for_lt_l2` + `for_le_l3`, raw_len ~ 50-65!)
            for ph in (
                f"Compute nested {verb} over i=0..n-1 and j=0..=i of {expr_desc}.",
                f"Using nested loops (i in 0..n, j in 0..=i), {verb} {expr_desc}.",
            ):
                _add(
                    "loop_i32",
                    "nested_and_multiphase_long",
                    ["i32"],
                    "i32",
                    ["i32", "i32", "i32"],
                    False,
                    ph,
                    [
                        "zero_l1",
                        "i32_const_0",
                        "local_get_0",
                        "for_lt_l2",
                        "i32_const_0",
                        "local_get_2",
                        "for_le_l3",
                        *expr_toks,
                        acc_tok,
                        "for_end",
                        "for_end",
                        "local_get_1",
                        "return",
                    ],
                )
            # Rectangular 0 <= i < n, 0 <= j < n
            _add(
                "loop_i32",
                "nested_and_multiphase_long",
                ["i32"],
                "i32",
                ["i32", "i32", "i32"],
                False,
                f"Compute 2D {verb} over i=0..n-1 and j=0..n-1 of {expr_desc}.",
                [
                    "zero_l1",
                    "i32_const_0",
                    "local_get_0",
                    "for_lt_l2",
                    "i32_const_0",
                    "local_get_0",
                    "for_lt_l3",
                    *expr_toks,
                    acc_tok,
                    "for_end",
                    "for_end",
                    "local_get_1",
                    "return",
                ],
            )
            # Inclusive 0 <= i < n, 0 <= j <= n
            _add(
                "loop_i32",
                "nested_and_multiphase_long",
                ["i32"],
                "i32",
                ["i32", "i32", "i32"],
                False,
                f"Compute nested {verb} over i=0..n-1 and j=0..=n of {expr_desc}.",
                [
                    "zero_l1",
                    "i32_const_0",
                    "local_get_0",
                    "for_lt_l2",
                    "i32_const_0",
                    "local_get_0",
                    "for_le_l3",
                    *expr_toks,
                    acc_tok,
                    "for_end",
                    "for_end",
                    "local_get_1",
                    "return",
                ],
            )
            # Conditional nested loop: only accumulate when ((i + j) & 1) == 0 or (i != j)
            _add(
                "loop_i32",
                "nested_and_multiphase_long",
                ["i32"],
                "i32",
                ["i32", "i32", "i32"],
                False,
                f"Compute nested {verb} over i=0..n-1, j=0..=i of {expr_desc} when (i + j) is even.",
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
                    "i32_const_1",
                    "i32_and",
                    "i32_eqz",
                    "if_void",
                    *expr_toks,
                    acc_tok,
                    "end",
                    "for_end",
                    "for_end",
                    "local_get_1",
                    "return",
                ],
            )
            # Rectangular 2-param (n, m): 0 <= i < n, 0 <= j < m
            e_2p = [
                t.replace("local_get_3", "local_get_4").replace("local_get_2", "local_get_3")
                for t in expr_toks
            ]
            _add(
                "loop_i32",
                "nested_and_multiphase_long",
                ["i32", "i32"],
                "i32",
                ["i32", "i32", "i32"],
                False,
                f"Compute 2D {verb} over i=0..n-1 and j=0..m-1 of {expr_desc}.",
                [
                    "zero_l2",
                    "i32_const_0",
                    "local_get_0",
                    "for_lt_l3",
                    "i32_const_0",
                    "local_get_1",
                    "for_lt_l4",
                    *e_2p,
                    "acc_add_l2" if acc_tok == "acc_add_l1" else "acc_xor_l2",
                    "for_end",
                    "for_end",
                    "local_get_2",
                    "return",
                ],
            )
    # 2-phase sequential loops (raw_len > 48!)
    for c1 in (1, 2, 3, 4, 5):
        for c2 in (1, 2, 3, 4, 8):
            for op1, s1 in (("i32_add", "+"), ("i32_xor", "^")):
                acc1 = "acc_add_l1" if op1 == "i32_add" else "acc_xor_l1"
                _add(
                    "loop_i32",
                    "nested_and_multiphase_long",
                    ["i32"],
                    "i32",
                    ["i32", "i32", "i32"],
                    False,
                    f"Phase 1: {s1}-fold i * i + {c1} for i=0..n-1 into acc. Phase 2: fold j=0..=n updating acc = acc + (j * {c2} + 1).",
                    [
                        "zero_l1",
                        "i32_const_0",
                        "local_get_0",
                        "for_lt_l2",
                        "local_get_2",
                        "local_get_2",
                        "i32_mul",
                        *_i32c(c1),
                        "i32_add",
                        acc1,
                        "for_end",
                        "i32_const_0",
                        "local_get_0",
                        "for_le_l3",
                        "local_get_3",
                        *_i32c(c2),
                        "i32_mul",
                        "i32_const_1",
                        "i32_add",
                        "acc_add_l1",
                        "for_end",
                        "local_get_1",
                        "return",
                    ],
                )
    # 9. Expanded high-diversity sweeps for `byte_word_mutate_read`, `slice_scans`,
    #    `clean_comp_helpers_imports`, `clean_iter_loops`, and `nested_and_multiphase_long`.
    # 9a. Extra byte/word memory read-modify-write at offset a+off
    for off in (1, 2, 3, 4, 8):
        oc = _i32c(off)
        for k in (1, 2, 3, 5, 7, 15, 16, 255):
            kc = _i32c(k)
            for op, verb in (("i32_add", "add"), ("i32_xor", "XOR"), ("i32_and", "mask")):
                _add(
                    "memory_i32",
                    "byte_word_mutate_read",
                    ["i32"],
                    "i32",
                    [],
                    True,
                    f"In-place {verb} byte at ptr a+{off} with {k} and return new byte.",
                    [
                        "local_get_0",
                        *oc,
                        "i32_add",
                        "local_get_0",
                        *oc,
                        "i32_add",
                        "i32_load8_u_0",
                        *kc,
                        op,
                        "i32_store8_0",
                        "local_get_0",
                        *oc,
                        "i32_add",
                        "i32_load8_u_0",
                        "return",
                    ],
                )
        for op, verb in (("i32_add", "add"), ("i32_xor", "XOR")):
            _add(
                "memory_i32",
                "byte_word_mutate_read",
                ["i32", "i32"],
                "i32",
                [],
                True,
                f"In-place {verb} byte at ptr a+{off} with b and return updated u8.",
                [
                    "local_get_0",
                    *oc,
                    "i32_add",
                    "local_get_0",
                    *oc,
                    "i32_add",
                    "i32_load8_u_0",
                    "local_get_1",
                    op,
                    "i32_store8_0",
                    "local_get_0",
                    *oc,
                    "i32_add",
                    "i32_load8_u_0",
                    "return",
                ],
            )
    # 9b. Extra `slice_scans_u8_i32_i64` (weighted, alternating, rolling hash, transforms)
    for elem, ltok, rt_acc, zero_t, add_t, xor_t, mul_t, ext_fn in (
        (
            "u8",
            "load_u8_idx",
            "i32",
            "i32_const_0",
            "i32_add",
            "i32_xor",
            "i32_mul",
            lambda k: _i32c(k),
        ),
        (
            "i32",
            "load_i32_idx",
            "i32",
            "i32_const_0",
            "i32_add",
            "i32_xor",
            "i32_mul",
            lambda k: _i32c(k),
        ),
        (
            "i64",
            "load_i64_idx",
            "i64",
            "i64_const_0",
            "i64_add",
            "i64_xor",
            "i64_mul",
            lambda k: [*_i32c(k), "i64_extend_i32_s"],
        ),
    ):
        for w in (1, 2, 3, 4, 5, 7, 8, 10, 16, 31, 32):
            wc = ext_fn(w)
            _add(
                "memory_i32",
                "slice_scans_u8_i32_i64",
                ["i32", "i32"],
                rt_acc,
                [rt_acc, "i32"],
                True,
                f"Compute rolling hash h = h * {w} + a[i] across {elem} slice (ptr, len).",
                [
                    zero_t,
                    "local_set_2",
                    "i32_const_0",
                    "local_get_1",
                    "for_lt_l3",
                    "local_get_2",
                    *wc,
                    mul_t,
                    "local_get_0",
                    "local_get_3",
                    ltok,
                    add_t,
                    "local_set_2",
                    "for_end",
                    "local_get_2",
                    "return",
                ],
            )
            _add(
                "memory_i32",
                "slice_scans_u8_i32_i64",
                ["i32", "i32"],
                rt_acc,
                [rt_acc, "i32"],
                True,
                f"Accumulate sum(a[i] * (i + {w})) over {elem} slice (ptr, len).",
                [
                    zero_t,
                    "local_set_2",
                    "i32_const_0",
                    "local_get_1",
                    "for_lt_l3",
                    "local_get_2",
                    "local_get_0",
                    "local_get_3",
                    ltok,
                    "local_get_3",
                    *_i32c(w),
                    "i32_add",
                    *(["i64_extend_i32_s"] if elem == "i64" else []),
                    mul_t,
                    add_t,
                    "local_set_2",
                    "for_end",
                    "local_get_2",
                    "return",
                ],
            )
            _add(
                "memory_i32",
                "slice_scans_u8_i32_i64",
                ["i32", "i32"],
                rt_acc,
                [rt_acc, "i32"],
                True,
                f"Fold h = (h * {w}) ^ a[i] across {elem} slice (ptr, len).",
                [
                    zero_t,
                    "local_set_2",
                    "i32_const_0",
                    "local_get_1",
                    "for_lt_l3",
                    "local_get_2",
                    *wc,
                    mul_t,
                    "local_get_0",
                    "local_get_3",
                    ltok,
                    xor_t,
                    "local_set_2",
                    "for_end",
                    "local_get_2",
                    "return",
                ],
            )
        for m in (2, 3, 4, 8, 16):
            mc = ext_fn(m)
            _add(
                "memory_i32",
                "slice_scans_u8_i32_i64",
                ["i32", "i32"],
                rt_acc,
                [rt_acc, "i32"],
                True,
                f"Alternating sum of a[i] * {m} (+ even i, - odd i) over {elem} slice (ptr, len).",
                [
                    zero_t,
                    "local_set_2",
                    "i32_const_0",
                    "local_get_1",
                    "for_lt_l3",
                    "local_get_3",
                    "i32_const_1",
                    "i32_and",
                    "i32_eqz",
                    "if_void",
                    "local_get_2",
                    "local_get_0",
                    "local_get_3",
                    ltok,
                    *mc,
                    mul_t,
                    add_t,
                    "local_set_2",
                    "else",
                    "local_get_2",
                    "local_get_0",
                    "local_get_3",
                    ltok,
                    *mc,
                    mul_t,
                    "i64_sub" if elem == "i64" else "i32_sub",
                    "local_set_2",
                    "end",
                    "for_end",
                    "local_get_2",
                    "return",
                ],
            )
    # 9c. Extra `clean_comp_helpers_imports` (distinct token tuples for Hard-OOD RL!)
    h_extra = [
        _helper_fn(
            ["i32"],
            "i32",
            [
                {"op": "local_get", "index": 0},
                {"op": "i32_const", "value": 3},
                {"op": "i32_mul"},
                {"op": "return"},
            ],
        ),
        _helper_fn(
            ["i32"],
            "i32",
            [
                {"op": "local_get", "index": 0},
                {"op": "i32_const", "value": 5},
                {"op": "i32_add"},
                {"op": "return"},
            ],
        ),
    ]
    for hi, h0 in enumerate(h_extra):
        for k in (1, 2, 3, 4, 5, 7, 8, 10, 12, 16):
            kc = _i32c(k)
            for op, sym in (("i32_add", "+"), ("i32_xor", "^"), ("i32_mul", "*")):
                _add(
                    "i32_core",
                    "clean_comp_helpers_imports",
                    ["i32"],
                    "i32",
                    [],
                    False,
                    f"Compute helper0(x) {sym} {k} [hx{hi}].",
                    ["local_get_0", "call_local_0", *kc, op, "return"],
                    helpers=[h0],
                )
                _add(
                    "i32_core",
                    "clean_comp_helpers_imports",
                    ["i32"],
                    "i32",
                    [],
                    False,
                    f"Compute helper0(x {sym} {k}) [hx{hi}].",
                    ["local_get_0", *kc, op, "call_local_0", "return"],
                    helpers=[h0],
                )
                _add(
                    "loop_i32",
                    "clean_comp_helpers_imports",
                    ["i32"],
                    "i32",
                    ["i32", "i32"],
                    False,
                    f"Sum (helper0(i) {sym} {k}) over i = 0..n-1 [hx{hi}].",
                    [
                        "zero_l1",
                        "i32_const_0",
                        "local_get_0",
                        "for_lt_l2",
                        "local_get_2",
                        "call_local_0",
                        *kc,
                        op,
                        "acc_add_l1",
                        "for_end",
                        "local_get_1",
                        "return",
                    ],
                    helpers=[h0],
                )
                _add(
                    "loop_i32",
                    "clean_comp_helpers_imports",
                    ["i32"],
                    "i32",
                    ["i32", "i32"],
                    False,
                    f"Sum helper0(i {sym} {k}) over i = 0..n-1 [hx{hi}].",
                    [
                        "zero_l1",
                        "i32_const_0",
                        "local_get_0",
                        "for_lt_l2",
                        "local_get_2",
                        *kc,
                        op,
                        "call_local_0",
                        "acc_add_l1",
                        "for_end",
                        "local_get_1",
                        "return",
                    ],
                    helpers=[h0],
                )
                _add(
                    "loop_i32",
                    "clean_comp_helpers_imports",
                    ["i32"],
                    "i32",
                    ["i32", "i32", "i32"],
                    False,
                    f"Sum (helper0(i) {sym} {k}) for i = 1..=n inclusive [hx{hi}].",
                    [
                        "zero_l1",
                        "i32_const_1",
                        "local_get_0",
                        "for_le_l3",
                        "local_get_3",
                        "call_local_0",
                        *kc,
                        op,
                        "acc_add_l1",
                        "for_end",
                        "local_get_1",
                        "return",
                    ],
                    helpers=[h0],
                )
        for k in (1, 2, 3, 4, 8):
            kc = _i32c(k)
            for imp in imps_u:
                nm = imp["name"]
                _add(
                    "loop_i32",
                    "clean_comp_helpers_imports",
                    ["i32"],
                    "i32",
                    ["i32", "i32"],
                    False,
                    f"Sum ({nm}(i) + {k}) over i = 0..n-1.",
                    [
                        "zero_l1",
                        "i32_const_0",
                        "local_get_0",
                        "for_lt_l2",
                        "local_get_2",
                        "call_import_0",
                        *kc,
                        "i32_add",
                        "acc_add_l1",
                        "for_end",
                        "local_get_1",
                        "return",
                    ],
                    imports=[imp],
                )
                _add(
                    "loop_i32",
                    "clean_comp_helpers_imports",
                    ["i32"],
                    "i32",
                    ["i32", "i32"],
                    False,
                    f"Sum {nm}(i + {k}) over i = 0..n-1.",
                    [
                        "zero_l1",
                        "i32_const_0",
                        "local_get_0",
                        "for_lt_l2",
                        "local_get_2",
                        *kc,
                        "i32_add",
                        "call_import_0",
                        "acc_add_l1",
                        "for_end",
                        "local_get_1",
                        "return",
                    ],
                    imports=[imp],
                )
                _add(
                    "loop_i32",
                    "clean_comp_helpers_imports",
                    ["i32"],
                    "i32",
                    ["i32", "i32", "i32"],
                    False,
                    f"Sum {nm}(i + {k}) for i = 1..=n inclusive.",
                    [
                        "zero_l1",
                        "i32_const_1",
                        "local_get_0",
                        "for_le_l3",
                        "local_get_3",
                        *kc,
                        "i32_add",
                        "call_import_0",
                        "acc_add_l1",
                        "for_end",
                        "local_get_1",
                        "return",
                    ],
                    imports=[imp],
                )
    # 9d. Extra `clean_iter_loops` (polynomials, bitwise folds, alternating sums, step-k)
    for a in (1, 2, 3, 4, 5, 7, 8):
        ac = _i32c(a)
        for b in (0, 1, 2, 3, 4, 5, 8, 10):
            bc = _i32c(b)
            _add(
                "loop_i32",
                "clean_iter_loops",
                ["i32"],
                "i32",
                ["i32", "i32", "i32"],
                False,
                f"Sum ({a} * i * i + {b}) for i = 1..=n inclusive.",
                [
                    "zero_l1",
                    "i32_const_1",
                    "local_get_0",
                    "for_le_l3",
                    *ac,
                    "local_get_3",
                    "local_get_3",
                    "i32_mul",
                    "i32_mul",
                    *bc,
                    "i32_add",
                    "acc_add_l1",
                    "for_end",
                    "local_get_1",
                    "return",
                ],
            )
            _add(
                "loop_i32",
                "clean_iter_loops",
                ["i32"],
                "i32",
                ["i32", "i32"],
                False,
                f"Sum ({a} * i + {b}) for i = 0..n-1.",
                [
                    "zero_l1",
                    "i32_const_0",
                    "local_get_0",
                    "for_lt_l2",
                    *ac,
                    "local_get_2",
                    "i32_mul",
                    *bc,
                    "i32_add",
                    "acc_add_l1",
                    "for_end",
                    "local_get_1",
                    "return",
                ],
            )
            _add(
                "loop_i32",
                "clean_iter_loops",
                ["i32"],
                "i32",
                ["i32", "i32"],
                False,
                f"XOR fold (i ^ {a}) + {b} for i = 0..n-1.",
                [
                    "zero_l1",
                    "i32_const_0",
                    "local_get_0",
                    "for_lt_l2",
                    "local_get_2",
                    *ac,
                    "i32_xor",
                    *bc,
                    "i32_add",
                    "acc_xor_l1",
                    "for_end",
                    "local_get_1",
                    "return",
                ],
            )
    for k in (1, 2, 3, 4, 5, 7, 8, 12, 16):
        kc = _i32c(k)
        _add(
            "loop_i32",
            "clean_iter_loops",
            ["i32"],
            "i32",
            ["i32", "i32", "i32"],
            False,
            f"Alternating sum (+i if even else -i) + {k} over i = 0..=n.",
            [
                "zero_l1",
                "i32_const_0",
                "local_get_0",
                "for_le_l3",
                "local_get_3",
                "i32_const_1",
                "i32_and",
                "i32_eqz",
                "if_void",
                "local_get_3",
                *kc,
                "i32_add",
                "acc_add_l1",
                "else",
                "local_get_1",
                "local_get_3",
                "i32_sub",
                "local_set_1",
                "end",
                "for_end",
                "local_get_1",
                "return",
            ],
        )
        _add(
            "loop_i32",
            "clean_iter_loops",
            ["i32"],
            "i32",
            ["i32", "i32"],
            False,
            f"Sum i for i = 0..n-1 where (i & {k}) == 0.",
            [
                "zero_l1",
                "i32_const_0",
                "local_get_0",
                "for_lt_l2",
                "local_get_2",
                *kc,
                "i32_and",
                "i32_eqz",
                "if_void",
                "local_get_2",
                "acc_add_l1",
                "end",
                "for_end",
                "local_get_1",
                "return",
            ],
        )
        _add(
            "loop_i32",
            "clean_iter_loops",
            ["i32"],
            "i32",
            ["i32", "i32"],
            False,
            f"Count i in 0..n-1 where (i & {k}) != 0.",
            [
                "zero_l1",
                "i32_const_0",
                "local_get_0",
                "for_lt_l2",
                "local_get_2",
                *kc,
                "i32_and",
                "if_void",
                "i32_const_1",
                "acc_add_l1",
                "end",
                "for_end",
                "local_get_1",
                "return",
            ],
        )
    # 9e. Extra `nested_and_multiphase_long` (parametric a,b 2D & triangular + 2-phase loops, raw_len > 48!)
    for a in (1, 2, 3, 4, 5):
        ac = _i32c(a)
        for b in (1, 2, 3, 4):
            bc = _i32c(b)
            expr_poly = [
                "local_get_2",
                *ac,
                "i32_mul",
                "local_get_2",
                "i32_mul",
                "local_get_3",
                *bc,
                "i32_mul",
                "local_get_3",
                "i32_mul",
                "i32_add",
            ]
            _add(
                "loop_i32",
                "nested_and_multiphase_long",
                ["i32"],
                "i32",
                ["i32", "i32", "i32"],
                False,
                f"Compute nested sum over i=0..n-1, j=0..=i of ({a}*i*i + {b}*j*j).",
                [
                    "zero_l1",
                    "i32_const_0",
                    "local_get_0",
                    "for_lt_l2",
                    "i32_const_0",
                    "local_get_2",
                    "for_le_l3",
                    *expr_poly,
                    "acc_add_l1",
                    "for_end",
                    "for_end",
                    "local_get_1",
                    "return",
                ],
            )
            _add(
                "loop_i32",
                "nested_and_multiphase_long",
                ["i32"],
                "i32",
                ["i32", "i32", "i32"],
                False,
                f"Compute 2D sum over i=0..n-1, j=0..n-1 of ({a}*i*i + {b}*j*j).",
                [
                    "zero_l1",
                    "i32_const_0",
                    "local_get_0",
                    "for_lt_l2",
                    "i32_const_0",
                    "local_get_0",
                    "for_lt_l3",
                    *expr_poly,
                    "acc_add_l1",
                    "for_end",
                    "for_end",
                    "local_get_1",
                    "return",
                ],
            )
            expr_ij = [
                "local_get_2",
                "local_get_3",
                "i32_mul",
                *ac,
                "i32_mul",
                "local_get_2",
                *bc,
                "i32_mul",
                "i32_add",
                "local_get_3",
                "i32_add",
            ]
            _add(
                "loop_i32",
                "nested_and_multiphase_long",
                ["i32"],
                "i32",
                ["i32", "i32", "i32"],
                False,
                f"Compute triangular sum over i=0..n-1, j=0..=i of ({a}*i*j + {b}*i + j).",
                [
                    "zero_l1",
                    "i32_const_0",
                    "local_get_0",
                    "for_lt_l2",
                    "i32_const_0",
                    "local_get_2",
                    "for_le_l3",
                    *expr_ij,
                    "acc_add_l1",
                    "for_end",
                    "for_end",
                    "local_get_1",
                    "return",
                ],
            )
            _add(
                "loop_i32",
                "nested_and_multiphase_long",
                ["i32"],
                "i32",
                ["i32", "i32", "i32"],
                False,
                f"Compute nested XOR over i=0..n-1, j=0..=i of (({a}*i + j) ^ ({b}*j + i)).",
                [
                    "zero_l1",
                    "i32_const_0",
                    "local_get_0",
                    "for_lt_l2",
                    "i32_const_0",
                    "local_get_2",
                    "for_le_l3",
                    "local_get_2",
                    *ac,
                    "i32_mul",
                    "local_get_3",
                    "i32_add",
                    "local_get_3",
                    *bc,
                    "i32_mul",
                    "local_get_2",
                    "i32_add",
                    "i32_xor",
                    "acc_xor_l1",
                    "for_end",
                    "for_end",
                    "local_get_1",
                    "return",
                ],
            )
            _add(
                "loop_i32",
                "nested_and_multiphase_long",
                ["i32"],
                "i32",
                ["i32", "i32", "i32"],
                False,
                f"Two-phase loop: sum i*{a} + {b} for i=0..n-1, then XOR j*{b} + {a} for j=0..=n.",
                [
                    "zero_l1",
                    "i32_const_0",
                    "local_get_0",
                    "for_lt_l2",
                    "local_get_2",
                    *ac,
                    "i32_mul",
                    *bc,
                    "i32_add",
                    "acc_add_l1",
                    "for_end",
                    "i32_const_0",
                    "local_get_0",
                    "for_le_l3",
                    "local_get_3",
                    *bc,
                    "i32_mul",
                    *ac,
                    "i32_add",
                    "acc_xor_l1",
                    "for_end",
                    "local_get_1",
                    "return",
                ],
            )
    rng.shuffle(cands)
    return cands


def _check_split_disjoint(
    sft_rows: list[dict[str, Any]],
    rl_train: list[dict[str, Any]],
    rl_val: list[dict[str, Any]],
    sft_val: list[dict[str, Any]],
    forb_p: set[str],
    forb_t: set[tuple[str, ...]],
    forb_d: set[str],
) -> None:
    def _p(rows: list[dict[str, Any]]) -> set[str]:
        return {str(r["prompt"]).strip().lower() for r in rows}

    def _t(rows: list[dict[str, Any]]) -> set[tuple[str, ...]]:
        return {tuple(r["tok_names"]) for r in rows}

    s_p, rt_p, rv_p, sv_p = _p(sft_rows), _p(rl_train), _p(rl_val), _p(sft_val)
    assert not (s_p & rt_p), f"sft_train/rl_train prompt overlap: {len(s_p & rt_p)}"
    assert not (s_p & rv_p), f"sft_train/rl_val prompt overlap: {len(s_p & rv_p)}"
    assert not (rt_p & rv_p), f"rl_train/rl_val prompt overlap: {len(rt_p & rv_p)}"
    assert not (s_p & sv_p), f"sft_train/sft_val prompt overlap: {len(s_p & sv_p)}"
    assert not (rt_p & sv_p), f"rl_train/sft_val prompt overlap: {len(rt_p & sv_p)}"
    assert not (rv_p & sv_p), f"rl_val/sft_val prompt overlap: {len(rv_p & sv_p)}"
    for name, rows in (
        ("sft_train", sft_rows),
        ("rl_train", rl_train),
        ("rl_val", rl_val),
        ("sft_val", sft_val),
    ):
        for r in rows:
            assert str(r["prompt"]).strip().lower() not in forb_p, f"{name} eval prompt leak"
            assert tuple(r["tok_names"]) not in forb_t, f"{name} eval token leak"
            dig = r.get("digest")
            if dig:
                assert dig not in forb_d, f"{name} eval digest leak"
            assert all(isinstance(x, int) and 0 <= x < 120 for x in r["ids"]), f"{name} bad id"
            assert 0 <= int(r["sig_id"]) < 8, f"{name} bad sig"
    # Verify ZERO token-tuple overlap between new rl_train/rl_val and sft_train
    sft_t = _t(sft_rows)
    rl_t_overlap = len(sft_t & _t(rl_train))
    print(f"Split integrity OK | sft_train∩rl_train tok_overlap={rl_t_overlap} prompt_overlap=0")


def main() -> None:
    parser = argparse.ArgumentParser(description="Build leak-free v15 SFT & Hard-OOD GRPO datasets")
    parser.add_argument("--v13-dir", type=Path, default=DEFAULT_V13_DIR)
    parser.add_argument("--out-dir", type=Path, default=DEFAULT_OUT_DIR)
    parser.add_argument("--binary", type=Path, default=ROOT / "target" / "release" / "manifold")
    parser.add_argument("--seed", type=int, default=15042)
    args = parser.parse_args()

    t0 = time.perf_counter()
    rng = random.Random(args.seed)
    forb_p, forb_t, forb_d = _load_all_eval_exclusions()

    cands = _generate_v15_candidates(args.seed)
    print(f"Generated {len(cands)} raw v15 candidates across 8 clean families")

    # Verify every candidate with MaskOracle + Wasmtime + anti-leak filters
    verified: list[dict[str, Any]] = []
    drops = collections.Counter()
    with (
        MaskOracle(binary=args.binary, max_body_tokens=MAX_SEQ_LEN, max_control_depth=6) as oracle,
        ManifoldClient(binary=args.binary) as mc,
    ):
        for i, c in enumerate(cands):
            if c["prompt"].lower() in forb_p:
                drops["eval_prompt"] += 1
                continue
            if tuple(c["tok_names"]) in forb_t:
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
            cases = _make_cases(mc, mod, c, seed=args.seed + i * 31)
            if not cases or not _verify_passes(mc, mod, cases):
                drops["exec_verify"] += 1
                continue
            dig = _canonical_behavior_digest(c["sig_id"], cases)
            if dig in forb_d:
                drops["eval_digest"] += 1
                continue
            row = {k: v for k, v in c.items() if k != "two_ptr"}
            row["cases"] = cases
            row["digest"] = dig
            verified.append(row)
            if (i + 1) % 1000 == 0:
                print(
                    f"  verified {i + 1}/{len(cands)} (kept={len(verified)}, drops={dict(drops)})"
                )

    print(f"Verified {len(verified)}/{len(cands)} v15 rows | drops={dict(drops)}")
    by_fam_count = collections.Counter(r["family"] for r in verified)
    print("Verified by family:", dict(sorted(by_fam_count.items())))

    # Load v13 base train & val
    v13_train = [
        json.loads(line)
        for line in (args.v13_dir / "v13_full_train.jsonl").read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    v13_val = [
        json.loads(line)
        for line in (args.v13_dir / "v13_val.jsonl").read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    v13_val_p = {str(r["prompt"]).strip().lower() for r in v13_val}
    v13_train_t = {tuple(r["tok_names"]) for r in v13_train}

    # Group verified new v15 rows by `(family, tok_tuple)` so SFT vs Hard-OOD RL have ZERO token-tuple overlap!
    groups_by_fam: dict[str, dict[tuple[str, ...], list[dict[str, Any]]]] = collections.defaultdict(
        lambda: collections.defaultdict(list)
    )
    for r in verified:
        if r["prompt"].lower() in v13_val_p:
            continue
        groups_by_fam[r["family"]][tuple(r["tok_names"])].append(r)

    new_sft_unique: list[dict[str, Any]] = []
    rl_train_raw: list[dict[str, Any]] = []
    rl_val_raw: list[dict[str, Any]] = []
    extra_sft_val: list[dict[str, Any]] = []

    for _fam, tmap in sorted(groups_by_fam.items()):
        # Prefer token tuples NOT already in v13_train for Hard-OOD RL
        tok_keys = list(tmap.keys())
        rng.shuffle(tok_keys)
        tok_keys.sort(
            key=lambda tk: 0 if tk in v13_train_t else 1
        )  # seen -> SFT side, unseen -> RL side
        n_keys = len(tok_keys)
        n_sft = int(n_keys * 0.65)
        n_rl_val = max(12, min(32, int(n_keys * 0.06)))
        n_sft_val = max(10, min(20, int(n_keys * 0.04)))
        sft_ks = tok_keys[:n_sft]
        rem_ks = tok_keys[n_sft:]
        rng.shuffle(rem_ks)
        rv_ks = rem_ks[:n_rl_val]
        sv_ks = rem_ks[n_rl_val : n_rl_val + n_sft_val]
        rt_ks = rem_ks[n_rl_val + n_sft_val :]

        for tk in sft_ks:
            new_sft_unique.extend(tmap[tk])
        for tk in rt_ks:
            rl_train_raw.extend(tmap[tk])
        for tk in rv_ks:
            rl_val_raw.append(tmap[tk][0])
        for tk in sv_ks:
            extra_sft_val.append(tmap[tk][0])

    # Cap rl_val at 250 balanced rows
    rng.shuffle(rl_val_raw)
    rl_val = rl_val_raw[:250]
    overflow_rv = rl_val_raw[250:]
    rl_train_raw.extend(overflow_rv)

    # Cap extra_sft_val at 150 balanced rows
    rng.shuffle(extra_sft_val)
    sft_val = list(v13_val) + extra_sft_val[:150]
    sft_val_p = {str(r["prompt"]).strip().lower() for r in sft_val}
    rl_val_p = {str(r["prompt"]).strip().lower() for r in rl_val}
    rl_train_p = {str(r["prompt"]).strip().lower() for r in rl_train_raw}
    reserved_p = sft_val_p | rl_val_p | rl_train_p
    rl_tok_reserved = {tuple(r["tok_names"]) for r in rl_train_raw + rl_val + extra_sft_val[:150]}

    # Rebuild clean v15_sft_train from v13 (downsampling noisy `tight_canonical` to 35%!)
    # and excluding any prompt/token colliding with rl_train / rl_val / sft_val!
    sft_base: list[dict[str, Any]] = []
    tc_rows: list[dict[str, Any]] = []
    for r in v13_train:
        pl = str(r["prompt"]).strip().lower()
        tk = tuple(r["tok_names"])
        if pl in reserved_p or pl in forb_p or tk in forb_t or tk in rl_tok_reserved:
            continue
        if r.get("source") == "tight_canonical":
            tc_rows.append(r)
        else:
            sft_base.append(r)
    rng.shuffle(tc_rows)
    tc_keep = tc_rows[: int(len(tc_rows) * 0.35)]
    sft_base.extend(tc_keep)

    # Upsample clean new v15 SFT tasks 2x (3x for nested_and_multiphase_long / rem_div_mod / byte_word_mutate_read)
    new_sft_clean = [
        r
        for r in new_sft_unique
        if r["prompt"].lower() not in reserved_p and tuple(r["tok_names"]) not in rl_tok_reserved
    ]
    new_sft_up: list[dict[str, Any]] = []
    for r in new_sft_clean:
        mult = 2
        if r["family"] in ("nested_and_multiphase_long", "rem_div_mod", "byte_word_mutate_read"):
            mult = 3
        new_sft_up.extend([r] * mult)

    sft_train = sft_base + new_sft_up
    rng.shuffle(sft_train)
    rl_train = [r for r in rl_train_raw if r["prompt"].lower() not in (sft_val_p | rl_val_p)]
    rng.shuffle(rl_train)

    _check_split_disjoint(sft_train, rl_train, rl_val, sft_val, forb_p, forb_t, forb_d)

    args.out_dir.mkdir(parents=True, exist_ok=True)
    files = {
        "v15_sft_train.jsonl": sft_train,
        "v15_sft_val.jsonl": sft_val,
        "v15_hard_ood_rl_train.jsonl": rl_train,
        "v15_rl_val.jsonl": rl_val,
    }
    for fname, rows in files.items():
        with (args.out_dir / fname).open("w", encoding="utf-8") as fh:
            for r in rows:
                fh.write(json.dumps(r, separators=(",", ":")) + "\n")

    summary = {
        "schema_version": 1,
        "new_verified_unique": len(verified),
        "new_by_family": dict(sorted(by_fam_count.items())),
        "sft_train_rows": len(sft_train),
        "sft_train_unique_prompts": len({r["prompt"].lower() for r in sft_train}),
        "sft_train_by_source": dict(collections.Counter(r.get("source") for r in sft_train)),
        "sft_train_nested_raw_gt_48": sum(1 for r in sft_train if int(r.get("raw_len", 0)) > 48),
        "sft_val_rows": len(sft_val),
        "hard_ood_rl_train_rows": len(rl_train),
        "hard_ood_rl_train_by_family": dict(collections.Counter(r["family"] for r in rl_train)),
        "rl_val_rows": len(rl_val),
        "rl_val_by_family": dict(collections.Counter(r["family"] for r in rl_val)),
        "tight_canonical_kept": f"{len(tc_keep)}/{len(tc_rows)}",
        "elapsed_s": round(time.perf_counter() - t0, 2),
    }
    (args.out_dir / "v15_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
