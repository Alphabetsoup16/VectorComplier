#!/usr/bin/env python3
"""Prepare dialect-unified, 100% MaskOracle-verified, leak-free `v16` SFT corpus & template RL bank.

Upgrades over `v15`:
  1. Kills LLVM `-Oz` dialect pollution: drops all unfolded `loop_void`/`block_void` rows from
     `qwen32b_distill`, `rustc_lifted`, and `local_rust_seed_v13`.
  2. Downsamples `tight_canonical` to `25%` to further cut shift-noise bias.
  3. Repairs missing `locals` on 100% of retained legacy rows (`5,239` train + `83` val rows in
     `v13` omitted locals used by `local_get_k`/`for_lt_lk`/`zero_lk`/`acc_*_lk`!) and verifies
     EVERY retained row through `MaskOracle(decode=True)`.
  4. Fixes `expect_memory_hex` capture (reads `memory_out_hex` from `manifold_run`).
  5. Enforces strict 0-overlap (prompt, token tuple, AND `(sig_id, digest)` + raw digest) against
     ALL 6 eval suites including sealed `benchmarks/external_transfer_v1/suite.json`.
  6. Adds 5 new high-impact clean canonical Macro-IR families targeting every `v15` failure mode:
       - `inclusive_2loc_loops` (`locs=["i32","i32"]` `1..=n` / `0..=n` via `n + 1` + `for_lt_l2`)
       - `slice_minmax_search_earlyexit` (`min`/`max`/`argmax`/`argmin`/search/two-slice/in-place)
       - `comp_dag_rich` (2-/3-helper chains & diamonds, 2-arg helper loop folds, helper+import)
       - `nested_multiphase_rich` (2D rect/tri nested loops, 2-phase scalar & slice algorithms)
       - `while_classic_cs` (clean non-`+1` iterative algorithms: popcount, ilog2, ctz, digits, GCD)
"""

from __future__ import annotations

import argparse
import collections
import json
import math
import random
import re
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
    _load_all_eval_exclusions,
    _typed_sig_id,
)
from macro_ir_codec import compress_to_macro_tokens  # noqa: E402
from prep_v15_corpus import (  # noqa: E402
    _decode_mod,
    _generate_v15_candidates,
    _helper_fn,
    _std_imp,
    _verify_passes,
)
from train_typed_v2 import TYPED_NAME_TO_ID, _canonical_behavior_digest  # noqa: E402
from vectorcompiler import ManifoldClient, MaskOracle  # noqa: E402

DEFAULT_V13_DIR = Path("/tmp/vc-cache/v13")
DEFAULT_OUT_DIR = Path("/tmp/vc-cache/v16")
MAX_SEQ_LEN = 128

_LLVM_SOURCES = frozenset({"qwen32b_distill", "rustc_lifted", "local_rust_seed_v13"})
_LOC_RE = re.compile(r"(?:local_(?:get|set)_|for_(?:lt|le)_l|zero_l|acc_(?:add|xor)_l)(\d+)$")


def _i32c(val: int) -> list[str]:
    buf: list[str] = []
    if not _emit_i32_const(val, buf):
        raise ValueError(f"cannot emit i32 const {val}")
    return buf


def _infer_macro_locals(
    tok_names: list[str], param_types: list[str], existing: list[str] | None, fill_type: str = "i32"
) -> list[str]:
    max_idx = -1
    for t in tok_names:
        m = _LOC_RE.match(t)
        if m:
            idx = int(m.group(1))
            if idx > max_idx:
                max_idx = idx
    need = max(0, (max_idx + 1) - len(param_types))
    cur = list(existing or [])
    if len(cur) >= need:
        return cur
    return cur + [fill_type] * (need - len(cur))


_IMP_NAME_RE = re.compile(r"std\.([a-z0-9_]+)::([a-z0-9_]+)", re.I)
_UNARY_IMPS = frozenset({"isqrt", "popcnt", "clz", "ctz", "abs", "bitrev", "neg", "not"})
_BINARY_IMPS = frozenset({"gcd", "lcm", "min", "max", "rotl", "rotr", "pow"})


def _infer_param_candidates(
    toks: list[str], orig_pt: list[str], orig_rt: str, prompt: str
) -> list[tuple[list[str], str]]:
    max_g = -1
    for t in toks:
        m = _LOC_RE.match(t)
        if m:
            idx = int(m.group(1))
            if t == f"local_get_{idx}":
                max_g = max(max_g, idx)
    has_i64 = any(t.startswith("i64_") or t == "load_i64_idx" for t in toks)
    has_f32 = any(t.startswith("f32_") for t in toks)
    pl = prompt.lower()
    inferred_rt = orig_rt
    if "return f32" in pl or (
        has_f32 and "i32_trunc_f32_s" not in toks and "f32_gt" not in toks and "f32_lt" not in toks
    ):
        inferred_rt = "f32"
    elif "i64" in orig_rt or (
        has_i64 and "i32_wrap_i64" not in toks and "i64_eq" not in toks and "i64_lt_s" not in toks
    ):
        inferred_rt = "i64"
    cands: list[tuple[list[str], str]] = [(list(orig_pt), orig_rt)]
    for rt in (inferred_rt, "i32", "i64", "f32"):
        for base_t in ("i32", "i64", "f32") if (has_i64 or has_f32) else ("i32",):
            if base_t == "i64" and not has_i64:
                continue
            if base_t == "f32" and not has_f32:
                continue
            for n_p in (max(len(orig_pt), 2), 2, 1, 3):
                if n_p < max(1, min(max_g + 1, 3)):
                    continue
                pair = ([base_t] * n_p, rt)
                if pair not in cands:
                    cands.append(pair)
    return cands


def _infer_helpers_candidates(
    toks: list[str], prompt: str, rtype: str
) -> list[list[dict[str, Any]]]:
    idxs = [int(t.split("_")[-1]) for t in toks if t.startswith("call_local_")]
    if not idxs:
        return [[]]
    n_h = max(idxs) + 1
    pl = prompt.lower()
    # Infer likely arities from prompt hints like `helper0(x, y)` or `two-arg local helper0`
    default_arities: list[int] = []
    for k in range(n_h):
        m2 = re.search(rf"(?:helper|h)\s*{k}\s*\([^)]*,[^)]*\)", pl)
        m1 = re.search(rf"(?:helper|h)\s*{k}\s*\([^),]+\)", pl)
        if m2 or f"two-arg local helper{k}" in pl or f"binary helper{k}" in pl:
            default_arities.append(2)
        elif m1 or f"unary local helper{k}" in pl or f"unary helper{k}" in pl:
            default_arities.append(1)
        else:
            default_arities.append(1)
    combos: list[tuple[int, ...]] = [tuple(default_arities)]
    # Fallback combinations for 1..3 helpers
    if n_h == 1:
        combos.extend([(2,), (1,)])
    elif n_h == 2:
        combos.extend([(1, 1), (2, 2), (2, 1), (1, 2)])
    else:
        combos.extend([(1,) * n_h, (2,) * n_h])
    out: list[list[dict[str, Any]]] = []
    seen: set[tuple[tuple[int, ...], str]] = set()
    for et in (rtype, "i32"):
        for cb in combos:
            key = (cb, et)
            if key in seen:
                continue
            seen.add(key)
            out.append(
                [
                    {
                        "sig": {"params": [et] * ar, "results": [et]},
                        "locals": [],
                        "body": [
                            {"op": "local_get", "index": 0},
                            {"op": "return"},
                        ],
                    }
                    for ar in cb
                ]
            )
    return out


def _infer_imports_candidates(
    toks: list[str], prompt: str, rtype: str
) -> list[list[dict[str, Any]]]:
    idxs = [int(t.split("_")[-1]) for t in toks if t.startswith("call_import_")]
    if not idxs:
        return [[]]
    n_i = max(idxs) + 1
    found = _IMP_NAME_RE.findall(prompt)
    names: list[tuple[str, str]] = []
    arities: list[int] = []
    for k in range(n_i):
        if k < len(found):
            mod_s, fn_s = f"std.{found[k][0].lower()}", found[k][1].lower()
        else:
            mod_s, fn_s = "std.math", f"imp{k}"
        names.append((mod_s, fn_s))
        if fn_s in _BINARY_IMPS:
            arities.append(2)
        elif fn_s in _UNARY_IMPS:
            arities.append(1)
        else:
            arities.append(1)
    combos: list[tuple[int, ...]] = [tuple(arities)]
    if n_i == 1:
        combos.extend([(2,), (1,)])
    elif n_i == 2:
        combos.extend([(2, 1), (1, 2), (1, 1), (2, 2)])
    else:
        combos.extend([(1,) * n_i, (2,) * n_i])
    out: list[list[dict[str, Any]]] = []
    seen: set[tuple[tuple[int, ...], str]] = set()
    for et in ("i32", rtype):
        for cb in combos:
            key = (cb, et)
            if key in seen:
                continue
            seen.add(key)
            out.append(
                [
                    {
                        "module": names[k][0],
                        "name": names[k][1],
                        "sig": {"params": [et] * cb[k], "results": [et]},
                    }
                    for k in range(n_i)
                ]
            )
    return out


def _repair_and_verify_legacy(
    oracle: MaskOracle,
    row: dict[str, Any],
) -> dict[str, Any] | None:
    toks = list(row.get("tok_names") or [])
    if not toks or len(toks) > MAX_SEQ_LEN or not all(t in TYPED_NAME_TO_ID for t in toks):
        return None
    ptypes = list(row.get("param_types") or ["i32"])
    rtype = str(row.get("result_type") or "i32")
    has_mem_tok = any(("load" in t or "store" in t) for t in toks)
    has_mem = bool(row.get("has_memory")) or (row.get("memory_pages") is not None) or has_mem_tok
    helps = list(row.get("helpers") or []) or None
    imps = list(row.get("imports") or []) or None
    orig_locs = list(row.get("locals") or [])
    prompt = str(row.get("prompt") or "")

    # Fast path: existing (ptypes, rtype, has_mem, helps, imps) + repaired locals
    def _try_spec(
        pt: list[str],
        rt: str,
        hm: bool,
        hp: list[dict[str, Any]] | None,
        im: list[dict[str, Any]] | None,
        *,
        fast_only: bool = False,
    ) -> dict[str, Any] | None:
        cand_types: list[str] = []
        for ft in ("i32", rt, "i64", "f32"):
            if ft not in cand_types:
                cand_types.append(ft)
        candidates_locs: list[list[str]] = [orig_locs]
        for ft in cand_types:
            candidates_locs.append(_infer_macro_locals(toks, pt, orig_locs, fill_type=ft))
        if rt in ("i64", "f32"):
            inf_i32 = _infer_macro_locals(toks, pt, orig_locs, fill_type="i32")
            if len(inf_i32) > len(orig_locs) and len(inf_i32) >= 2:
                candidates_locs.append(
                    list(orig_locs) + [rt] + ["i32"] * (len(inf_i32) - len(orig_locs) - 1)
                )
        tried: set[tuple[str, ...]] = set()
        for locs in candidates_locs:
            lk = tuple(locs)
            if lk in tried:
                continue
            tried.add(lk)
            # When reconstructing missing metadata, avoid bogus oversized locals on straight-line code
            if not fast_only and len(locs) > 4:
                continue
            mod = _decode_mod(
                oracle,
                toks,
                param_types=pt,
                result_type=rt,
                locs=locs,
                has_memory=hm,
                helpers=hp,
                imports=im,
            )
            if mod is not None:
                out = dict(row)
                out["param_types"] = pt
                out["result_type"] = rt
                out["locals"] = locs
                out["has_memory"] = hm
                out["memory_pages"] = 1 if hm else None
                out["helpers"] = hp or []
                out["imports"] = im or []
                out["ids"] = [TYPED_NAME_TO_ID[t] for t in toks]
                out["sig_id"] = int(_typed_sig_id(pt, rt, hm, bool(locs)))
                return out
        return None

    res = _try_spec(ptypes, rtype, has_mem, helps, imps, fast_only=True)
    if res is not None:
        return res

    # Slow path: reconstruct stripped `param_types`/`result_type`/`helpers`/`imports` (comp_v5, algo_corpus_gen)
    needs_help = (not helps) and any(t.startswith("call_local_") for t in toks)
    needs_imp = (not imps) and any(t.startswith("call_import_") for t in toks)
    pt_cands = _infer_param_candidates(toks, ptypes, rtype, prompt)
    h_cands = _infer_helpers_candidates(toks, prompt, rtype) if needs_help else [helps or []]
    i_cands = _infer_imports_candidates(toks, prompt, rtype) if needs_imp else [imps or []]

    for pt, rt in pt_cands[:12]:
        for hp in h_cands[:6]:
            for im in i_cands[:6]:
                res = _try_spec(pt, rt, has_mem, hp or None, im or None, fast_only=False)
                if res is not None:
                    return res
    return None


def _build_mem_v16(tok_names: list[str], seed: int) -> tuple[str, str]:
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


def _make_cases_v16(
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
    is_while_classic = cand["family"] == "while_classic_cs"

    cases: list[dict[str, Any]] = []
    for ci in range(n_cases):
        mem_hex: str | None = None
        ek = "u8"
        if has_mem:
            mem_hex, ek = _build_mem_v16(toks, seed + ci * 97)
            stride = {"i64": 8, "i32": 4, "f32": 4, "u8": 1}[ek]
            if is_loop:
                sl = [0, 1, 3, 4, 5, 6][ci % 6]
                targs: list[dict[str, Any]] = []
                for pi, pt in enumerate(ptypes):
                    if pt == "i32":
                        if pi == 0:
                            targs.append({"type": "i32", "value": 0})
                        elif cand.get("two_ptr") and pi == 1:
                            targs.append({"type": "i32", "value": stride * 4})
                        elif pi == 1 and len(ptypes) >= 3 and ptypes[2] == "i32":
                            if cand.get("arg1_is_len"):
                                targs.append({"type": "i32", "value": min(sl, 6)})
                            else:
                                targs.append(
                                    {"type": "i32", "value": stride * (sl if ek == "u8" else 2)}
                                )
                        elif pi == 1 or (pi == 2 and len(ptypes) == 3 and cand.get("two_ptr")):
                            targs.append(
                                {
                                    "type": "i32",
                                    "value": min(sl, 4 if ek == "i64" else sl),
                                }
                            )
                        else:
                            targs.append(
                                {"type": "i32", "value": rng.choice([1, 2, 3, 5, 7, 15, 42])}
                            )
                    elif pt == "i64":
                        targs.append({"type": "i64", "value": rng.choice(i64_pool)})
                    else:
                        targs.append({"type": "f32", "value": rng.choice(f32_pool)})
            else:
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
                    if is_while_classic:
                        val = (
                            [0, 1, 5, 12, 27, 137][ci % 6]
                            if pi == 0
                            else [0, 3, 8, 18, 9, 15][ci % 6]
                        )
                    elif is_loop:
                        val = [0, 1, 2, 4, 5, 6][ci % 6] if pi == 0 else rng.choice([1, 2, 3, 4, 5])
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
                    targs.append(
                        {
                            "type": "f32",
                            "value": rng.choice([-3.5, -1.25, 0.5, 1.5, 2.25, 4.0, -7.5]),
                        }
                    )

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
        if has_store and mem_hex is not None:
            mem_out = res.get("memory_out_hex") or res.get("memory_hex")
            if not mem_out:
                return None
            entry["expect_memory_hex"] = str(mem_out).lower()
        cases.append(entry)
    return cases if len(cases) == n_cases else None


def _generate_v16_extra_candidates(seed: int) -> list[dict[str, Any]]:
    """Generate 5 brand-new clean canonical Macro-IR families targeting every `v15` gap."""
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
                "source": "v16_clean_synth",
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

    # ------------------------------------------------------------------
    # Family 1: `inclusive_2loc_loops` (teaches `locs=["i32","i32"]` `1..=n` / `0..=n` via `n+1` + `for_lt_l2`)
    # paired alongside 3-local `for_le_l3` so `[fn(...) loc[1..2] vs loc[1..3]]` cleanly disambiguates!
    # ------------------------------------------------------------------
    for a in (1, 2, 3, 4, 5, 7, 8):
        ac = _i32c(a)
        for b in (0, 1, 2, 3, 5, 7):
            bc = _i32c(b)
            # 2-local 1..=n sum of (a*i + b)
            body_lin = (
                ["local_get_2", *ac, "i32_mul", *bc, "i32_add", "acc_add_l1"]
                if b > 0
                else ["local_get_2", *ac, "i32_mul", "acc_add_l1"]
            )
            for p in (
                f"Sum ({a}*i + {b}) for i = 1..=n inclusive.",
                f"Loop i from 1 to n inclusive accumulating wrapping i32 ({a}*i + {b}).",
                f"Compute inclusive total over i in 1..=n of {a}*i + {b}.",
            ):
                _add(
                    "loop_i32",
                    "inclusive_2loc_loops",
                    ["i32"],
                    "i32",
                    ["i32", "i32"],
                    False,
                    p,
                    [
                        "zero_l1",
                        "i32_const_1",
                        "local_get_0",
                        "i32_const_1",
                        "i32_add",
                        "for_lt_l2",
                        *body_lin,
                        "for_end",
                        "local_get_1",
                        "return",
                    ],
                )
            # 2-local 0..=n XOR of (a*i + b)
            body_xor = (
                ["local_get_2", *ac, "i32_mul", *bc, "i32_add", "acc_xor_l1"]
                if b > 0
                else ["local_get_2", *ac, "i32_mul", "acc_xor_l1"]
            )
            _add(
                "loop_i32",
                "inclusive_2loc_loops",
                ["i32"],
                "i32",
                ["i32", "i32"],
                False,
                f"For i = 0..=n inclusive, XOR-accumulate ({a}*i + {b}).",
                [
                    "zero_l1",
                    "i32_const_0",
                    "local_get_0",
                    "i32_const_1",
                    "i32_add",
                    "for_lt_l2",
                    *body_xor,
                    "for_end",
                    "local_get_1",
                    "return",
                ],
            )
            # 3-local paired contrast using `for_le_l3`!
            _add(
                "loop_i32",
                "inclusive_2loc_loops",
                ["i32"],
                "i32",
                ["i32", "i32", "i32"],
                False,
                f"Sum ({a}*i + {b}) for i = 1..=n inclusive.",
                [
                    "zero_l1",
                    "i32_const_1",
                    "local_get_0",
                    "for_le_l3",
                    "local_get_3",
                    *ac,
                    "i32_mul",
                    *bc,
                    "i32_add",
                    "acc_add_l1",
                    "for_end",
                    "local_get_1",
                    "return",
                ],
            )

    # Squares, cubes, factorial, conditional sums/counts for 1..=n (2-local!)
    for p_sq in (
        "Compute the sum of squares 1^2 + 2^2 + ... + n^2.",
        "Accumulate i*i for i = 1..=n inclusive.",
        "Return sum_{i=1}^{n} i^2 in wrapping i32.",
    ):
        _add(
            "loop_i32",
            "inclusive_2loc_loops",
            ["i32"],
            "i32",
            ["i32", "i32"],
            False,
            p_sq,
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
                "acc_add_l1",
                "for_end",
                "local_get_1",
                "return",
            ],
        )
    for k in (1, 2, 3, 4, 5, 6, 7, 8, 9, 10):
        kc = _i32c(k)
        _add(
            "loop_i32",
            "inclusive_2loc_loops",
            ["i32"],
            "i32",
            ["i32", "i32"],
            False,
            f"Compute sum of (i*i + {k}) for i = 1..=n inclusive.",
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
                *kc,
                "i32_add",
                "acc_add_l1",
                "for_end",
                "local_get_1",
                "return",
            ],
        )
        _add(
            "loop_i32",
            "inclusive_2loc_loops",
            ["i32"],
            "i32",
            ["i32", "i32"],
            False,
            f"Compute sum of (i*i*i + {k}*i) for i = 1..=n inclusive.",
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
                "local_get_2",
                *kc,
                "i32_mul",
                "i32_add",
                "acc_add_l1",
                "for_end",
                "local_get_1",
                "return",
            ],
        )
        _add(
            "loop_i32",
            "inclusive_2loc_loops",
            ["i32"],
            "i32",
            ["i32", "i32"],
            False,
            f"Compute n! * {k} using wrapping i32 product over i = 1..=n.",
            [
                *kc,
                "local_set_1",
                "i32_const_1",
                "local_get_0",
                "i32_const_1",
                "i32_add",
                "for_lt_l2",
                "local_get_1",
                "local_get_2",
                "i32_mul",
                "local_set_1",
                "for_end",
                "local_get_1",
                "return",
            ],
        )
    for mod_k in (2, 3, 4, 5, 6, 7, 8, 9, 10):
        mc_toks = _i32c(mod_k)
        for p in (
            f"Count integers i in 1..=n divisible by {mod_k}.",
            f"Return how many i from 1 to n inclusive satisfy (i % {mod_k}) == 0.",
        ):
            _add(
                "loop_i32",
                "inclusive_2loc_loops",
                ["i32"],
                "i32",
                ["i32", "i32"],
                False,
                p,
                [
                    "zero_l1",
                    "i32_const_1",
                    "local_get_0",
                    "i32_const_1",
                    "i32_add",
                    "for_lt_l2",
                    "local_get_2",
                    *mc_toks,
                    "i32_rem_u",
                    "i32_eqz",
                    "acc_add_l1",
                    "for_end",
                    "local_get_1",
                    "return",
                ],
            )
        _add(
            "loop_i32",
            "inclusive_2loc_loops",
            ["i32"],
            "i32",
            ["i32", "i32"],
            False,
            f"Sum all integers i in 1..=n where (i % {mod_k}) == 0.",
            [
                "zero_l1",
                "i32_const_1",
                "local_get_0",
                "i32_const_1",
                "i32_add",
                "for_lt_l2",
                "local_get_2",
                *mc_toks,
                "i32_rem_u",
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
            "inclusive_2loc_loops",
            ["i32"],
            "i32",
            ["i32", "i32"],
            False,
            f"Sum all integers i in 1..=n where (i % {mod_k}) != 0.",
            [
                "zero_l1",
                "i32_const_1",
                "local_get_0",
                "i32_const_1",
                "i32_add",
                "for_lt_l2",
                "local_get_2",
                *mc_toks,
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
        for m2 in (2, 3, 5):
            if m2 == mod_k:
                continue
            m2t = _i32c(m2)
            _add(
                "loop_i32",
                "inclusive_2loc_loops",
                ["i32"],
                "i32",
                ["i32", "i32"],
                False,
                f"Count integers i in 1..=n divisible by {mod_k} or {m2}.",
                [
                    "zero_l1",
                    "i32_const_1",
                    "local_get_0",
                    "i32_const_1",
                    "i32_add",
                    "for_lt_l2",
                    "local_get_2",
                    *mc_toks,
                    "i32_rem_u",
                    "i32_eqz",
                    "local_get_2",
                    *m2t,
                    "i32_rem_u",
                    "i32_eqz",
                    "i32_or",
                    "acc_add_l1",
                    "for_end",
                    "local_get_1",
                    "return",
                ],
            )
    # 2-local 1..=n odd/even & alternating sign sums
    for p_alt in (
        "Compute alternating sum over i = 1..=n: add i if odd, subtract i if even.",
        "Sum (-1)^(i+1) * i for i = 1..=n inclusive.",
    ):
        _add(
            "loop_i32",
            "inclusive_2loc_loops",
            ["i32"],
            "i32",
            ["i32", "i32"],
            False,
            p_alt,
            [
                "zero_l1",
                "i32_const_1",
                "local_get_0",
                "i32_const_1",
                "i32_add",
                "for_lt_l2",
                "local_get_2",
                "i32_const_0",
                "local_get_2",
                "i32_sub",
                "local_get_2",
                "i32_const_1",
                "i32_and",
                "select",
                "acc_add_l1",
                "for_end",
                "local_get_1",
                "return",
            ],
        )
    for k in (1, 2, 3, 5, 7):
        kc = _i32c(k)
        _add(
            "loop_i32",
            "inclusive_2loc_loops",
            ["i32"],
            "i32",
            ["i32", "i32"],
            False,
            f"Sum odd integers i in 1..=n multiplied by {k}.",
            [
                "zero_l1",
                "i32_const_1",
                "local_get_0",
                "i32_const_1",
                "i32_add",
                "for_lt_l2",
                "local_get_2",
                "i32_const_1",
                "i32_and",
                "if_void",
                "local_get_2",
                *kc,
                "i32_mul",
                "acc_add_l1",
                "end",
                "for_end",
                "local_get_1",
                "return",
            ],
        )
        _add(
            "loop_i32",
            "inclusive_2loc_loops",
            ["i32"],
            "i32",
            ["i32", "i32"],
            False,
            f"Sum even integers i in 1..=n plus {k} each.",
            [
                "zero_l1",
                "i32_const_1",
                "local_get_0",
                "i32_const_1",
                "i32_add",
                "for_lt_l2",
                "local_get_2",
                "i32_const_1",
                "i32_and",
                "i32_eqz",
                "if_void",
                "local_get_2",
                *kc,
                "i32_add",
                "acc_add_l1",
                "end",
                "for_end",
                "local_get_1",
                "return",
            ],
        )
    # 2-local arithmetic/geometric-like accumulator with param 1
    for c in (1, 2, 3, 5, 7, 11):
        cc = _i32c(c)
        _add(
            "loop_i32",
            "inclusive_2loc_loops",
            ["i32", "i32"],
            "i32",
            ["i32", "i32"],
            False,
            f"Starting with h=b, iterate i = 0..a-1 updating h = (h * {c}) + i.",
            [
                "local_get_1",
                "local_set_2",
                "i32_const_0",
                "local_get_0",
                "for_lt_l3",
                "local_get_2",
                *cc,
                "i32_mul",
                "local_get_3",
                "i32_add",
                "local_set_2",
                "for_end",
                "local_get_2",
                "return",
            ],
        )

    # ------------------------------------------------------------------
    # Family 2: `slice_minmax_search_earlyexit` (canonical `for_lt_l3` + `load_*_idx`)
    # ------------------------------------------------------------------
    # Byte slice min, max, range, argmax, argmin, rolling hash, search, count in range
    for load_op, ek_name, elem_lbl in (
        ("load_u8_idx", "u8", "unsigned byte"),
        ("load_i32_idx", "i32", "signed i32"),
    ):
        is_u8 = ek_name == "u8"
        cmp_gt = "i32_gt_u" if is_u8 else "i32_gt_s"
        cmp_lt = "i32_lt_u" if is_u8 else "i32_lt_s"
        # Max with empty-slice guard
        for p in (
            f"Find the maximum {elem_lbl} in slice (ptr, len); return 0 if len <= 0.",
            f"Return largest {elem_lbl} element from (ptr, len), or 0 for empty slice.",
        ):
            _add(
                "memory_slice",
                "slice_minmax_search_earlyexit",
                ["i32", "i32"],
                "i32",
                ["i32", "i32", "i32"],
                True,
                p,
                [
                    "local_get_1",
                    "i32_const_0",
                    "i32_gt_s",
                    "if_i32",
                    "local_get_0",
                    "i32_const_0",
                    load_op,
                    "local_set_2",
                    "i32_const_1",
                    "local_get_1",
                    "for_lt_l3",
                    "local_get_0",
                    "local_get_3",
                    load_op,
                    "local_set_4",
                    "local_get_4",
                    "local_get_2",
                    cmp_gt,
                    "if_void",
                    "local_get_4",
                    "local_set_2",
                    "end",
                    "for_end",
                    "local_get_2",
                    "else",
                    "i32_const_0",
                    "end",
                    "return",
                ],
            )
        # Min with empty-slice guard
        for p in (
            f"Find the minimum {elem_lbl} in slice (ptr, len); return 0 if len <= 0.",
            f"Return smallest {elem_lbl} value in memory slice (ptr, len), or 0 if empty.",
        ):
            _add(
                "memory_slice",
                "slice_minmax_search_earlyexit",
                ["i32", "i32"],
                "i32",
                ["i32", "i32", "i32"],
                True,
                p,
                [
                    "local_get_1",
                    "i32_const_0",
                    "i32_gt_s",
                    "if_i32",
                    "local_get_0",
                    "i32_const_0",
                    load_op,
                    "local_set_2",
                    "i32_const_1",
                    "local_get_1",
                    "for_lt_l3",
                    "local_get_0",
                    "local_get_3",
                    load_op,
                    "local_set_4",
                    "local_get_4",
                    "local_get_2",
                    cmp_lt,
                    "if_void",
                    "local_get_4",
                    "local_set_2",
                    "end",
                    "for_end",
                    "local_get_2",
                    "else",
                    "i32_const_0",
                    "end",
                    "return",
                ],
            )
        # First index == target (or -1)
        for p in (
            f"Search {elem_lbl} slice (ptr, len) for target (arg 2); return first index or -1.",
            f"Find first occurrence of target in {elem_lbl} array (ptr, len), else -1.",
        ):
            _add(
                "memory_slice",
                "slice_minmax_search_earlyexit",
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
                    load_op,
                    "local_get_2",
                    "i32_eq",
                    "local_get_3",
                    "i32_const_0",
                    "i32_lt_s",
                    "i32_and",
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
        # Count elements >= target
        for thr in (1, 4, 8, 10, 16, 32, 64, 100, 128):
            if not is_u8 and thr > 32:
                continue
            tc = _i32c(thr)
            _add(
                "memory_slice",
                "slice_minmax_search_earlyexit",
                ["i32", "i32"],
                "i32",
                ["i32", "i32"],
                True,
                f"Count {elem_lbl} elements in slice (ptr, len) that are >= {thr}.",
                [
                    "zero_l2",
                    "i32_const_0",
                    "local_get_1",
                    "for_lt_l3",
                    "local_get_0",
                    "local_get_3",
                    load_op,
                    *tc,
                    cmp_lt,
                    "i32_eqz",
                    "acc_add_l2",
                    "for_end",
                    "local_get_2",
                    "return",
                ],
            )
            _add(
                "memory_slice",
                "slice_minmax_search_earlyexit",
                ["i32", "i32"],
                "i32",
                ["i32", "i32"],
                True,
                f"Count {elem_lbl} elements in slice (ptr, len) strictly less than {thr}.",
                [
                    "zero_l2",
                    "i32_const_0",
                    "local_get_1",
                    "for_lt_l3",
                    "local_get_0",
                    "local_get_3",
                    load_op,
                    *tc,
                    cmp_lt,
                    "acc_add_l2",
                    "for_end",
                    "local_get_2",
                    "return",
                ],
            )
        # Range counts [lo..=hi]
        for lo, hi in ((1, 10), (10, 48), (32, 128), (48, 64), (16, 100), (0, 15)):
            if not is_u8 and hi > 20:
                continue
            lc, hc = _i32c(lo), _i32c(hi)
            _add(
                "memory_slice",
                "slice_minmax_search_earlyexit",
                ["i32", "i32"],
                "i32",
                ["i32", "i32", "i32"],
                True,
                f"Count {elem_lbl} items in slice (ptr, len) in inclusive range [{lo}, {hi}].",
                [
                    "zero_l2",
                    "i32_const_0",
                    "local_get_1",
                    "for_lt_l3",
                    "local_get_0",
                    "local_get_3",
                    load_op,
                    "local_set_4",
                    "local_get_4",
                    *lc,
                    cmp_lt,
                    "i32_eqz",
                    "local_get_4",
                    *hc,
                    cmp_gt,
                    "i32_eqz",
                    "i32_and",
                    "acc_add_l2",
                    "for_end",
                    "local_get_2",
                    "return",
                ],
            )
        # Rolling hashes over slices
        for mult in (3, 5, 7, 13, 17, 20, 30, 31, 32):
            mc_t = _i32c(mult)
            _add(
                "memory_slice",
                "slice_minmax_search_earlyexit",
                ["i32", "i32"],
                "i32",
                ["i32", "i32"],
                True,
                f"Compute rolling hash over {elem_lbl} slice (ptr, len): h=0; h = h*{mult} + elem.",
                [
                    "zero_l2",
                    "i32_const_0",
                    "local_get_1",
                    "for_lt_l3",
                    "local_get_2",
                    *mc_t,
                    "i32_mul",
                    "local_get_0",
                    "local_get_3",
                    load_op,
                    "i32_add",
                    "local_set_2",
                    "for_end",
                    "local_get_2",
                    "return",
                ],
            )
        # In-place byte / i32 slice mutations (verified with `expect_memory_hex` via `memory_out_hex`!)
        for val_c in (0, 1, 3, 5, 7, 15, 255):
            if not is_u8 and val_c == 255:
                continue
            vc = _i32c(val_c)
            if is_u8:
                store_seq = [
                    "local_get_0",
                    "local_get_2",
                    "i32_add",
                    "local_get_0",
                    "local_get_2",
                    "load_u8_idx",
                    *vc,
                    "i32_xor",
                    "i32_store8_0",
                ]
                fill_seq = [
                    "local_get_0",
                    "local_get_2",
                    "i32_add",
                    *vc,
                    "i32_store8_0",
                ]
                add_seq = [
                    "local_get_0",
                    "local_get_2",
                    "i32_add",
                    "local_get_0",
                    "local_get_2",
                    "load_u8_idx",
                    *vc,
                    "i32_add",
                    "i32_store8_0",
                ]
            else:
                store_seq = [
                    "local_get_0",
                    "local_get_2",
                    "i32_const_2",
                    "i32_shl",
                    "i32_add",
                    "local_get_0",
                    "local_get_2",
                    "load_i32_idx",
                    *vc,
                    "i32_xor",
                    "i32_store_0",
                ]
                fill_seq = [
                    "local_get_0",
                    "local_get_2",
                    "i32_const_2",
                    "i32_shl",
                    "i32_add",
                    *vc,
                    "i32_store_0",
                ]
                add_seq = [
                    "local_get_0",
                    "local_get_2",
                    "i32_const_2",
                    "i32_shl",
                    "i32_add",
                    "local_get_0",
                    "local_get_2",
                    "load_i32_idx",
                    *vc,
                    "i32_add",
                    "i32_store_0",
                ]
            _add(
                "memory_slice",
                "slice_minmax_search_earlyexit",
                ["i32", "i32"],
                "i32",
                ["i32"],
                True,
                f"In-place XOR every {elem_lbl} in slice (ptr, len) with {val_c} and return len.",
                [
                    "i32_const_0",
                    "local_get_1",
                    "for_lt_l2",
                    *store_seq,
                    "for_end",
                    "local_get_1",
                    "return",
                ],
            )
            _add(
                "memory_slice",
                "slice_minmax_search_earlyexit",
                ["i32", "i32"],
                "i32",
                ["i32"],
                True,
                f"Fill every {elem_lbl} element of slice (ptr, len) with constant {val_c}; return len.",
                [
                    "i32_const_0",
                    "local_get_1",
                    "for_lt_l2",
                    *fill_seq,
                    "for_end",
                    "local_get_1",
                    "return",
                ],
            )
            if val_c > 0:
                _add(
                    "memory_slice",
                    "slice_minmax_search_earlyexit",
                    ["i32", "i32"],
                    "i32",
                    ["i32"],
                    True,
                    f"Add {val_c} in-place to every {elem_lbl} in slice (ptr, len); return len.",
                    [
                        "i32_const_0",
                        "local_get_1",
                        "for_lt_l2",
                        *add_seq,
                        "for_end",
                        "local_get_1",
                        "return",
                    ],
                )
    # Two-slice ops (`ptr_a, ptr_b, len`) for `u8` and `i32`
    for load_op, elem_lbl in (("load_u8_idx", "byte"), ("load_i32_idx", "i32")):
        _add(
            "memory_slice",
            "slice_minmax_search_earlyexit",
            ["i32", "i32", "i32"],
            "i32",
            ["i32", "i32"],
            True,
            f"Count positions i in 0..len-1 where {elem_lbl} slices (a, b, len) differ (Hamming distance).",
            [
                "i32_const_0",
                "local_set_3",
                "i32_const_0",
                "local_get_2",
                "for_lt_l4",
                "local_get_0",
                "local_get_4",
                load_op,
                "local_get_1",
                "local_get_4",
                load_op,
                "i32_eq",
                "i32_eqz",
                "local_get_3",
                "i32_add",
                "local_set_3",
                "for_end",
                "local_get_3",
                "return",
            ],
            two_ptr=True,
        )
        _add(
            "memory_slice",
            "slice_minmax_search_earlyexit",
            ["i32", "i32", "i32"],
            "i32",
            ["i32", "i32"],
            True,
            f"Compute dot product of two {elem_lbl} slices (a, b, len).",
            [
                "i32_const_0",
                "local_set_3",
                "i32_const_0",
                "local_get_2",
                "for_lt_l4",
                "local_get_0",
                "local_get_4",
                load_op,
                "local_get_1",
                "local_get_4",
                load_op,
                "i32_mul",
                "local_get_3",
                "i32_add",
                "local_set_3",
                "for_end",
                "local_get_3",
                "return",
            ],
            two_ptr=True,
        )
        _add(
            "memory_slice",
            "slice_minmax_search_earlyexit",
            ["i32", "i32", "i32"],
            "i32",
            ["i32", "i32"],
            True,
            f"Return 1 if two {elem_lbl} slices (a, b, len) are identical, else 0.",
            [
                "i32_const_1",
                "local_set_3",
                "i32_const_0",
                "local_get_2",
                "for_lt_l4",
                "local_get_0",
                "local_get_4",
                load_op,
                "local_get_1",
                "local_get_4",
                load_op,
                "i32_eq",
                "i32_eqz",
                "if_void",
                "i32_const_0",
                "local_set_3",
                "end",
                "for_end",
                "local_get_3",
                "return",
            ],
            two_ptr=True,
        )
    # `i64` slice reductions (`sum`, `xor`, `count > k`) with typed `i64` accumulator local!
    for k64 in (0, 1, 5, 10):
        _add(
            "memory_slice",
            "slice_minmax_search_earlyexit",
            ["i32", "i32"],
            "i64",
            ["i64", "i32"],
            True,
            f"Compute wrapping i64 sum of slice (ptr, len) plus {k64}.",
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
                "i64_add",
                "local_set_2",
                "for_end",
                "local_get_2",
                *_i32c(k64),
                "i64_extend_i32_s",
                "i64_add",
                "return",
            ],
        )
        _add(
            "memory_slice",
            "slice_minmax_search_earlyexit",
            ["i32", "i32"],
            "i64",
            ["i64", "i32"],
            True,
            f"XOR-reduce all i64 elements in slice (ptr, len) with initial seed {k64}.",
            [
                *_i32c(k64),
                "i64_extend_i32_s",
                "local_set_2",
                "i32_const_0",
                "local_get_1",
                "for_lt_l3",
                "local_get_2",
                "local_get_0",
                "local_get_3",
                "load_i64_idx",
                "i64_xor",
                "local_set_2",
                "for_end",
                "local_get_2",
                "return",
            ],
        )

    # ------------------------------------------------------------------
    # Family 3: `comp_dag_rich` (2/3-helper chains & diamonds, 2-arg folds, helper+import)
    # ------------------------------------------------------------------
    def _h_affine(m: int, a: int) -> dict[str, Any]:
        return _helper_fn(
            ["i32"],
            "i32",
            [
                {"op": "local_get", "index": 0},
                {"op": "i32_const", "value": m},
                {"op": "i32_mul"},
                {"op": "i32_const", "value": a},
                {"op": "i32_add"},
                {"op": "return"},
            ],
        )

    def _h_bin_add_mul(m: int) -> dict[str, Any]:
        return _helper_fn(
            ["i32", "i32"],
            "i32",
            [
                {"op": "local_get", "index": 0},
                {"op": "local_get", "index": 1},
                {"op": "i32_const", "value": m},
                {"op": "i32_mul"},
                {"op": "i32_add"},
                {"op": "return"},
            ],
        )

    for m1 in (2, 3, 5, 7):
        for m2 in (1, 2, 4, 6):
            h0 = _h_affine(m1, 1)
            h1 = _h_affine(m2, 3)
            h2 = _h_bin_add_mul(2)
            # 3-helper diamond: h2(h0(x), h1(x))
            for p in (
                "Call h2 with arguments h0(x) and h1(x).",
                "Compose 3 helpers as a diamond: h2(h0(x), h1(x)).",
            ):
                _add(
                    "compositional",
                    "comp_dag_rich",
                    ["i32"],
                    "i32",
                    [],
                    False,
                    p,
                    [
                        "local_get_0",
                        "call_local_0",
                        "local_get_0",
                        "call_local_1",
                        "call_local_2",
                        "return",
                    ],
                    helpers=[h0, h1, h2],
                )
            # 3-helper chain: h2(h1(h0(a)), b)
            _add(
                "compositional",
                "comp_dag_rich",
                ["i32", "i32"],
                "i32",
                [],
                False,
                f"Return h2(h1(h0(a)), b) combining three helpers ({m1},{m2}).",
                [
                    "local_get_0",
                    "call_local_0",
                    "call_local_1",
                    "local_get_1",
                    "call_local_2",
                    "return",
                ],
                helpers=[h0, h1, h2],
            )
            # 2-helper sum/diff/xor
            for op, w in (("i32_add", "sum"), ("i32_sub", "difference"), ("i32_xor", "XOR")):
                _add(
                    "compositional",
                    "comp_dag_rich",
                    ["i32", "i32"],
                    "i32",
                    [],
                    False,
                    f"Return the {w} of h0(a) and h1(b) (scale {m1},{m2}).",
                    ["local_get_0", "call_local_0", "local_get_1", "call_local_1", op, "return"],
                    helpers=[h0, h1],
                )
            # 2-arg helper fold over 0..n-1
            for init_v in (0, 1, 3):
                _add(
                    "compositional",
                    "comp_dag_rich",
                    ["i32"],
                    "i32",
                    ["i32", "i32"],
                    False,
                    f"Fold acc starting at {init_v} for i=0..n-1 via acc = h0(acc, i) (m={m1},k={m2}).",
                    [
                        *_i32c(init_v),
                        "local_set_1",
                        "i32_const_0",
                        "local_get_0",
                        "for_lt_l2",
                        "local_get_1",
                        "local_get_2",
                        "call_local_0",
                        "local_set_1",
                        "for_end",
                        "local_get_1",
                        "return",
                    ],
                    helpers=[_h_bin_add_mul(m1 + m2)],
                )
            # Helper-mapped byte slice reduction
            _add(
                "compositional",
                "comp_dag_rich",
                ["i32", "i32"],
                "i32",
                ["i32", "i32"],
                True,
                f"Sum h0(byte) over all bytes in slice (ptr, len) (w={m1},{m2}).",
                [
                    "zero_l2",
                    "i32_const_0",
                    "local_get_1",
                    "for_lt_l3",
                    "local_get_0",
                    "local_get_3",
                    "load_u8_idx",
                    "call_local_0",
                    "acc_add_l2",
                    "for_end",
                    "local_get_2",
                    "return",
                ],
                helpers=[h0],
            )
    # Mixed helper + stdlib import compositions
    std_imps = [
        ("std.math", "gcd", ["i32", "i32"], "i32"),
        ("std.math", "min", ["i32", "i32"], "i32"),
        ("std.math", "max", ["i32", "i32"], "i32"),
        ("std.math", "abs", ["i32"], "i32"),
    ]
    for mod_n, fn_n, imp_ps, imp_r in std_imps:
        imp = _std_imp(mod_n, fn_n, imp_ps, imp_r)
        for m in (2, 3, 5, 7):
            h0 = _h_affine(m, 1)
            if len(imp_ps) == 2:
                _add(
                    "compositional",
                    "comp_dag_rich",
                    ["i32", "i32"],
                    "i32",
                    [],
                    False,
                    f"Call import {fn_n}(a, b) and pass the result to helper h0 (scale {m}).",
                    ["local_get_0", "local_get_1", "call_import_0", "call_local_0", "return"],
                    helpers=[h0],
                    imports=[imp],
                )
                _add(
                    "compositional",
                    "comp_dag_rich",
                    ["i32", "i32"],
                    "i32",
                    [],
                    False,
                    f"Compute {fn_n}(h0(a), b) using import {fn_n} and helper h0 (scale {m}).",
                    ["local_get_0", "call_local_0", "local_get_1", "call_import_0", "return"],
                    helpers=[h0],
                    imports=[imp],
                )
            else:
                _add(
                    "compositional",
                    "comp_dag_rich",
                    ["i32"],
                    "i32",
                    [],
                    False,
                    f"Return h0({fn_n}(x)) using import {fn_n} and helper h0 (scale {m}).",
                    ["local_get_0", "call_import_0", "call_local_0", "return"],
                    helpers=[h0],
                    imports=[imp],
                )
    # `i64` & `f32` helper DAGs
    for k in (1, 2, 3, 4, 5):
        h_i64 = _helper_fn(
            ["i64"],
            "i64",
            [
                {"op": "local_get", "index": 0},
                {"op": "i64_const", "value": k},
                {"op": "i64_add"},
                {"op": "return"},
            ],
        )
        _add(
            "compositional",
            "comp_dag_rich",
            ["i64", "i64"],
            "i64",
            [],
            False,
            f"Return h0(a) ^ h0(b) in 64-bit arithmetic (k={k}).",
            ["local_get_0", "call_local_0", "local_get_1", "call_local_0", "i64_xor", "return"],
            helpers=[h_i64],
        )
        h_f32 = _helper_fn(
            ["f32"],
            "f32",
            [
                {"op": "local_get", "index": 0},
                {"op": "f32_const", "value": float(k)},
                {"op": "f32_mul"},
                {"op": "return"},
            ],
        )
        _add(
            "compositional",
            "comp_dag_rich",
            ["f32", "f32"],
            "f32",
            [],
            False,
            f"Compute h0(a) + h0(b) for 32-bit floats (k={k}).",
            ["local_get_0", "call_local_0", "local_get_1", "call_local_0", "f32_add", "return"],
            helpers=[h_f32],
        )

    # ------------------------------------------------------------------
    # Family 4: `nested_multiphase_rich` (raw_len > 48 nested 2D & 2-phase scalar/slice loops)
    # ------------------------------------------------------------------
    for a in (1, 2, 3, 4, 5):
        ac = _i32c(a)
        for b in (1, 2, 3, 5):
            bc = _i32c(b)
            # 2D rectangular (a_param, b_param)
            _add(
                "loop_i32",
                "nested_multiphase_rich",
                ["i32", "i32"],
                "i32",
                ["i32", "i32", "i32"],
                False,
                f"Nested sum for i=0..a-1 and j=0..b-1 of ({a}*i + {b}*j).",
                [
                    "i32_const_0",
                    "local_set_2",
                    "i32_const_0",
                    "local_get_0",
                    "for_lt_l3",
                    "i32_const_0",
                    "local_get_1",
                    "for_lt_l4",
                    "local_get_3",
                    *ac,
                    "i32_mul",
                    "local_get_4",
                    *bc,
                    "i32_mul",
                    "i32_add",
                    "local_get_2",
                    "i32_add",
                    "local_set_2",
                    "for_end",
                    "for_end",
                    "local_get_2",
                    "return",
                ],
            )
            # 2D triangular j=0..=i
            _add(
                "loop_i32",
                "nested_multiphase_rich",
                ["i32"],
                "i32",
                ["i32", "i32", "i32"],
                False,
                f"Triangular nested sum for i=0..n-1, j=0..=i of (i*j*{a} + {b}).",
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
                    "i32_mul",
                    *ac,
                    "i32_mul",
                    *bc,
                    "i32_add",
                    "acc_add_l1",
                    "for_end",
                    "for_end",
                    "local_get_1",
                    "return",
                ],
            )
            # 2-phase sequential: sum then count/XOR using pass-1 result
            _add(
                "loop_i32",
                "nested_multiphase_rich",
                ["i32"],
                "i32",
                ["i32", "i32", "i32"],
                False,
                f"Two-phase: sum (i*{a}+{b}) for i=0..n-1 into s, then add (s ^ j) for j=0..=n.",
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
                    "local_get_1",
                    "local_get_3",
                    "i32_xor",
                    "acc_add_l1",
                    "for_end",
                    "local_get_1",
                    "return",
                ],
            )
            # 2-pass byte slice: pass 1 sum s, pass 2 count bytes where b*a > s/len or b > (s & 15)
            _add(
                "memory_slice",
                "nested_multiphase_rich",
                ["i32", "i32"],
                "i32",
                ["i32", "i32", "i32"],
                True,
                f"Two-pass byte slice (ptr, len): compute sum s, then count bytes where b * {a} + {b} > s.",
                [
                    "zero_l2",
                    "i32_const_0",
                    "local_get_1",
                    "for_lt_l3",
                    "local_get_0",
                    "local_get_3",
                    "load_u8_idx",
                    "acc_add_l2",
                    "for_end",
                    "i32_const_0",
                    "local_set_4",
                    "i32_const_0",
                    "local_get_1",
                    "for_lt_l3",
                    "local_get_0",
                    "local_get_3",
                    "load_u8_idx",
                    *ac,
                    "i32_mul",
                    *bc,
                    "i32_add",
                    "local_get_2",
                    "i32_gt_s",
                    "local_get_4",
                    "i32_add",
                    "local_set_4",
                    "for_end",
                    "local_get_4",
                    "return",
                ],
            )

    # ------------------------------------------------------------------
    # Family 5: `while_classic_cs` (clean non-`+1` iterative algorithms)
    # ------------------------------------------------------------------
    for p in (
        "Count set bits in non-negative integer x using Brian Kernighan loop.",
        "Return population count (number of 1 bits) of x via while v != 0 { v &= v-1; c += 1; }.",
    ):
        _add(
            "loop_i32",
            "while_classic_cs",
            ["i32"],
            "i32",
            ["i32", "i32"],
            False,
            p,
            [
                "local_get_0",
                "local_set_1",
                "zero_l2",
                "loop_void",
                "local_get_1",
                "if_void",
                "local_get_1",
                "local_get_1",
                "i32_const_1",
                "i32_sub",
                "i32_and",
                "local_set_1",
                "i32_const_1",
                "acc_add_l2",
                "i32_const_1",
                "br_if_1",
                "end",
                "end",
                "local_get_2",
                "return",
            ],
        )
    for shift_k in (1, 2, 3, 4):
        sk = _i32c(shift_k)
        _add(
            "loop_i32",
            "while_classic_cs",
            ["i32"],
            "i32",
            ["i32", "i32"],
            False,
            f"Count how many unsigned right shifts by {shift_k} reduce x to 0.",
            [
                "local_get_0",
                "local_set_1",
                "zero_l2",
                "loop_void",
                "local_get_1",
                "if_void",
                "local_get_1",
                *sk,
                "i32_shr_u",
                "local_set_1",
                "i32_const_1",
                "acc_add_l2",
                "i32_const_1",
                "br_if_1",
                "end",
                "end",
                "local_get_2",
                "return",
            ],
        )
        _add(
            "loop_i32",
            "while_classic_cs",
            ["i32"],
            "i32",
            ["i32", "i32"],
            False,
            f"Sum x + (x >> {shift_k}) + ... while unsigned x > 0.",
            [
                "local_get_0",
                "local_set_1",
                "zero_l2",
                "loop_void",
                "local_get_1",
                "if_void",
                "local_get_1",
                "acc_add_l2",
                "local_get_1",
                *sk,
                "i32_shr_u",
                "local_set_1",
                "i32_const_1",
                "br_if_1",
                "end",
                "end",
                "local_get_2",
                "return",
            ],
        )
    for step in (2, 3, 4, 5):
        st = _i32c(step)
        _add(
            "loop_i32",
            "while_classic_cs",
            ["i32"],
            "i32",
            ["i32", "i32"],
            False,
            f"Sum integers i = 0, {step}, {step * 2}, ... strictly less than n.",
            [
                "zero_l1",
                "zero_l2",
                "loop_void",
                "local_get_2",
                "local_get_0",
                "i32_lt_s",
                "if_void",
                "local_get_2",
                "acc_add_l1",
                *st,
                "acc_add_l2",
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
            "while_classic_cs",
            ["i32"],
            "i32",
            ["i32", "i32"],
            False,
            f"Count iterations stepping i from 1 up to <= n by {step}.",
            [
                "zero_l1",
                "i32_const_1",
                "local_set_2",
                "loop_void",
                "local_get_2",
                "local_get_0",
                "i32_gt_s",
                "i32_eqz",
                "if_void",
                "i32_const_1",
                "acc_add_l1",
                *st,
                "acc_add_l2",
                "i32_const_1",
                "br_if_1",
                "end",
                "end",
                "local_get_1",
                "return",
            ],
        )
    # Count odd digits / parity-stepped loops / subtraction GCD
    for c in (1, 2, 3, 4):
        cc = _i32c(c)
        _add(
            "loop_i32",
            "while_classic_cs",
            ["i32"],
            "i32",
            ["i32", "i32"],
            False,
            f"Repeatedly subtract {c} from positive x until x <= 0 and count steps.",
            [
                "local_get_0",
                "local_set_1",
                "zero_l2",
                "loop_void",
                "local_get_1",
                "i32_const_0",
                "i32_gt_s",
                "if_void",
                "local_get_1",
                *cc,
                "i32_sub",
                "local_set_1",
                "i32_const_1",
                "acc_add_l2",
                "i32_const_1",
                "br_if_1",
                "end",
                "end",
                "local_get_2",
                "return",
            ],
        )

    # ------------------------------------------------------------------
    # Expansion block: rich paraphrases & missing idioms across all 5 new v16 families
    # ------------------------------------------------------------------
    # (A) inclusive_2loc_loops: `a..=b`, quadratic/bitwise/weighted `1..=n`, paired 3-local `for_le_l3`
    for m in (1, 2, 3, 4, 5, 6, 7, 8, 9, 10):
        mc_ = _i32c(m)
        for p in (
            f"Return sum of i from a to b inclusive, each multiplied by {m}.",
            f"Accumulate {m} * i for i in range a..=b (wrapping i32).",
            f"Loop i = a..=b and sum i * {m}.",
        ):
            _add(
                "loop_i32",
                "inclusive_2loc_loops",
                ["i32", "i32"],
                "i32",
                ["i32", "i32"],
                False,
                p,
                [
                    "i32_const_0",
                    "local_set_2",
                    "local_get_0",
                    "local_get_1",
                    "i32_const_1",
                    "i32_add",
                    "for_lt_l3",
                    "local_get_3",
                    *mc_,
                    "i32_mul",
                    "local_get_2",
                    "i32_add",
                    "local_set_2",
                    "for_end",
                    "local_get_2",
                    "return",
                ],
            )
        for c in (1, 2, 3, 4):
            cc_ = _i32c(c)
            for p in (
                f"Compute sum over i = 1..=n of ((i * {m}) ^ {c}).",
                f"Accumulate (i*{m} XOR {c}) for inclusive i in 1..=n.",
            ):
                _add(
                    "loop_i32",
                    "inclusive_2loc_loops",
                    ["i32"],
                    "i32",
                    ["i32", "i32"],
                    False,
                    p,
                    [
                        "zero_l1",
                        "i32_const_1",
                        "local_get_0",
                        "i32_const_1",
                        "i32_add",
                        "for_lt_l2",
                        "local_get_2",
                        *mc_,
                        "i32_mul",
                        *cc_,
                        "i32_xor",
                        "acc_add_l1",
                        "for_end",
                        "local_get_1",
                        "return",
                    ],
                )
            for p in (
                f"Compute inclusive triangular-weighted sum over i = 1..=n of (i*(i+{c}) + {m}).",
                f"For i in 1..=n, add (i * (i + {c}) + {m}) to a wrapping i32 accumulator.",
            ):
                _add(
                    "loop_i32",
                    "inclusive_2loc_loops",
                    ["i32"],
                    "i32",
                    ["i32", "i32"],
                    False,
                    p,
                    [
                        "zero_l1",
                        "i32_const_1",
                        "local_get_0",
                        "i32_const_1",
                        "i32_add",
                        "for_lt_l2",
                        "local_get_2",
                        "local_get_2",
                        *cc_,
                        "i32_add",
                        "i32_mul",
                        *mc_,
                        "i32_add",
                        "acc_add_l1",
                        "for_end",
                        "local_get_1",
                        "return",
                    ],
                )
            # Paired 3-local contrast (`for_le_l3`)
            _add(
                "loop_i32",
                "inclusive_2loc_loops",
                ["i32"],
                "i32",
                ["i32", "i32", "i32"],
                False,
                f"Compute sum over i = 1..=n of ((i * {m}) ^ {c}).",
                [
                    "zero_l1",
                    "i32_const_1",
                    "local_get_0",
                    "for_le_l3",
                    "local_get_3",
                    *mc_,
                    "i32_mul",
                    *cc_,
                    "i32_xor",
                    "acc_add_l1",
                    "for_end",
                    "local_get_1",
                    "return",
                ],
            )
    # 2-local `1..=n` count & conditional sum for `i >= k` / `(i % mod) == r`
    for mod_k in (2, 3, 4, 5, 6, 7, 8, 9, 10):
        mk = _i32c(mod_k)
        for rem in (1, 2):
            if rem >= mod_k:
                continue
            rc = _i32c(rem)
            for p in (
                f"Count integers i in 1..=n where (i % {mod_k}) == {rem}.",
                f"How many i from 1 to n inclusive have remainder {rem} mod {mod_k}?",
            ):
                _add(
                    "loop_i32",
                    "inclusive_2loc_loops",
                    ["i32"],
                    "i32",
                    ["i32", "i32"],
                    False,
                    p,
                    [
                        "zero_l1",
                        "i32_const_1",
                        "local_get_0",
                        "i32_const_1",
                        "i32_add",
                        "for_lt_l2",
                        "local_get_2",
                        *mk,
                        "i32_rem_u",
                        *rc,
                        "i32_eq",
                        "acc_add_l1",
                        "for_end",
                        "local_get_1",
                        "return",
                    ],
                )
            _add(
                "loop_i32",
                "inclusive_2loc_loops",
                ["i32"],
                "i32",
                ["i32", "i32"],
                False,
                f"Sum integers i in 1..=n with (i % {mod_k}) == {rem}.",
                [
                    "zero_l1",
                    "i32_const_1",
                    "local_get_0",
                    "i32_const_1",
                    "i32_add",
                    "for_lt_l2",
                    "local_get_2",
                    *mk,
                    "i32_rem_u",
                    *rc,
                    "i32_eq",
                    "if_void",
                    "local_get_2",
                    "acc_add_l1",
                    "end",
                    "for_end",
                    "local_get_1",
                    "return",
                ],
            )
    # 2-local `0..=n` sum of `a*i + b`
    for a in (1, 2, 3, 5, 7, 8):
        ac_ = _i32c(a)
        for b in (0, 1, 2, 4, 6):
            bc_ = _i32c(b)
            body_l = (
                ["local_get_2", *ac_, "i32_mul", *bc_, "i32_add", "acc_add_l1"]
                if b > 0
                else ["local_get_2", *ac_, "i32_mul", "acc_add_l1"]
            )
            _add(
                "loop_i32",
                "inclusive_2loc_loops",
                ["i32"],
                "i32",
                ["i32", "i32"],
                False,
                f"Sum ({a} * i + {b}) over inclusive range i = 0..=n.",
                [
                    "zero_l1",
                    "i32_const_0",
                    "local_get_0",
                    "i32_const_1",
                    "i32_add",
                    "for_lt_l2",
                    *body_l,
                    "for_end",
                    "local_get_1",
                    "return",
                ],
            )

    # (B) slice_minmax_search_earlyexit: argmax, argmin, range, last_index, contains, all_gt, adj diffs, in-place clamp/scale/negate/copy
    for load_op, ek_name, elem_lbl in (
        ("load_u8_idx", "u8", "unsigned byte"),
        ("load_i32_idx", "i32", "signed i32"),
    ):
        is_u8 = ek_name == "u8"
        cmp_gt = "i32_gt_u" if is_u8 else "i32_gt_s"
        cmp_lt = "i32_lt_u" if is_u8 else "i32_lt_s"
        # argmax / argmin (returns index of max/min, or 0 if empty)
        for kind_m, cmp_op, word_m in (("max", cmp_gt, "maximum"), ("min", cmp_lt, "minimum")):
            for p in (
                f"Return index of the {word_m} {elem_lbl} in slice (ptr, len), or 0 if len <= 0.",
                f"Compute arg{kind_m} over {elem_lbl} array (ptr, len); return 0 on empty slice.",
            ):
                _add(
                    "memory_slice",
                    "slice_minmax_search_earlyexit",
                    ["i32", "i32"],
                    "i32",
                    ["i32", "i32", "i32", "i32"],
                    True,
                    p,
                    [
                        "local_get_1",
                        "i32_const_0",
                        "i32_gt_s",
                        "if_i32",
                        "local_get_0",
                        "i32_const_0",
                        load_op,
                        "local_set_2",
                        "i32_const_0",
                        "local_set_3",
                        "i32_const_1",
                        "local_get_1",
                        "for_lt_l4",
                        "local_get_0",
                        "local_get_4",
                        load_op,
                        "local_set_5",
                        "local_get_5",
                        "local_get_2",
                        cmp_op,
                        "if_void",
                        "local_get_5",
                        "local_set_2",
                        "local_get_4",
                        "local_set_3",
                        "end",
                        "for_end",
                        "local_get_3",
                        "else",
                        "i32_const_0",
                        "end",
                        "return",
                    ],
                )
        # last_index == target (or -1)
        for p in (
            f"Return last index of target (arg 2) in {elem_lbl} slice (ptr, len), or -1 if absent.",
            f"Find rightmost position matching target in {elem_lbl} array (ptr, len), else -1.",
        ):
            _add(
                "memory_slice",
                "slice_minmax_search_earlyexit",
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
                    load_op,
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
        # contains(ptr, len, target) -> 1/0
        for p in (
            f"Return 1 if {elem_lbl} slice (ptr, len) contains target (arg 2), else 0.",
            f"Check membership of target in {elem_lbl} array (ptr, len), returning 1 or 0.",
        ):
            _add(
                "memory_slice",
                "slice_minmax_search_earlyexit",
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
                    load_op,
                    "local_get_2",
                    "i32_eq",
                    "if_void",
                    "i32_const_1",
                    "local_set_3",
                    "end",
                    "for_end",
                    "local_get_3",
                    "return",
                ],
                arg1_is_len=True,
            )
        # all elements > thr / all elements >= thr
        for thr in (0, 1, 2, 4, 8, 10, 16, 32, 64):
            if not is_u8 and thr > 16:
                continue
            tc_ = _i32c(thr)
            _add(
                "memory_slice",
                "slice_minmax_search_earlyexit",
                ["i32", "i32"],
                "i32",
                ["i32", "i32"],
                True,
                f"Return 1 if every {elem_lbl} in slice (ptr, len) is strictly > {thr}, else 0.",
                [
                    "i32_const_1",
                    "local_set_2",
                    "i32_const_0",
                    "local_get_1",
                    "for_lt_l3",
                    "local_get_0",
                    "local_get_3",
                    load_op,
                    *tc_,
                    cmp_gt,
                    "i32_eqz",
                    "if_void",
                    "i32_const_0",
                    "local_set_2",
                    "end",
                    "for_end",
                    "local_get_2",
                    "return",
                ],
            )
            _add(
                "memory_slice",
                "slice_minmax_search_earlyexit",
                ["i32", "i32"],
                "i32",
                ["i32", "i32"],
                True,
                f"Return 1 if any {elem_lbl} in slice (ptr, len) equals {thr}, else 0.",
                [
                    "zero_l2",
                    "i32_const_0",
                    "local_get_1",
                    "for_lt_l3",
                    "local_get_0",
                    "local_get_3",
                    load_op,
                    *tc_,
                    "i32_eq",
                    "if_void",
                    "i32_const_1",
                    "local_set_2",
                    "end",
                    "for_end",
                    "local_get_2",
                    "return",
                ],
            )
            _add(
                "memory_slice",
                "slice_minmax_search_earlyexit",
                ["i32", "i32"],
                "i32",
                ["i32", "i32"],
                True,
                f"Sum only {elem_lbl} elements in slice (ptr, len) strictly greater than {thr}.",
                [
                    "zero_l2",
                    "i32_const_0",
                    "local_get_1",
                    "for_lt_l3",
                    "local_get_0",
                    "local_get_3",
                    load_op,
                    "local_get_0",
                    "local_get_3",
                    load_op,
                    *tc_,
                    cmp_gt,
                    "if_void",
                    "acc_add_l2",
                    "else",
                    "drop",
                    "end",
                    "for_end",
                    "local_get_2",
                    "return",
                ],
            )
        # Adjacent pair counts (`a[i] > a[i-1]`, `a[i] == a[i-1]`, `a[i] < a[i-1]`)
        for cmp_op, w_adj in ((cmp_gt, "increasing"), (cmp_lt, "decreasing"), ("i32_eq", "equal")):
            for p in (
                f"Count adjacent {w_adj} pairs (a[i] vs a[i-1]) in {elem_lbl} slice (ptr, len).",
                f"Over i = 1..len-1 in {elem_lbl} slice (ptr, len), count {w_adj} consecutive elements.",
            ):
                _add(
                    "memory_slice",
                    "slice_minmax_search_earlyexit",
                    ["i32", "i32"],
                    "i32",
                    ["i32", "i32"],
                    True,
                    p,
                    [
                        "zero_l2",
                        "i32_const_1",
                        "local_get_1",
                        "for_lt_l3",
                        "local_get_0",
                        "local_get_3",
                        load_op,
                        "local_get_0",
                        "local_get_3",
                        "i32_const_1",
                        "i32_sub",
                        load_op,
                        cmp_op,
                        "acc_add_l2",
                        "for_end",
                        "local_get_2",
                        "return",
                    ],
                )
        # Weighted positional sum (`sum (elem * (i + c))`) and XOR checksum
        for mult in (1, 2, 3, 5, 7, 11, 13):
            mc_ = _i32c(mult)
            _add(
                "memory_slice",
                "slice_minmax_search_earlyexit",
                ["i32", "i32"],
                "i32",
                ["i32", "i32"],
                True,
                f"Compute weighted sum of {elem_lbl} slice (ptr, len): sum elem[i] * (i + {mult}).",
                [
                    "zero_l2",
                    "i32_const_0",
                    "local_get_1",
                    "for_lt_l3",
                    "local_get_0",
                    "local_get_3",
                    load_op,
                    "local_get_3",
                    *mc_,
                    "i32_add",
                    "i32_mul",
                    "acc_add_l2",
                    "for_end",
                    "local_get_2",
                    "return",
                ],
            )
            _add(
                "memory_slice",
                "slice_minmax_search_earlyexit",
                ["i32", "i32"],
                "i32",
                ["i32", "i32"],
                True,
                f"Compute XOR checksum of (elem[i] ^ {mult}) over {elem_lbl} slice (ptr, len).",
                [
                    "zero_l2",
                    "i32_const_0",
                    "local_get_1",
                    "for_lt_l3",
                    "local_get_0",
                    "local_get_3",
                    load_op,
                    *mc_,
                    "i32_xor",
                    "acc_xor_l2",
                    "for_end",
                    "local_get_2",
                    "return",
                ],
            )
        # In-place scale / copy / clamp / negate
        for k_sc in (2, 3, 4, 5, 8):
            kc_ = _i32c(k_sc)
            if is_u8:
                scale_seq = [
                    "local_get_0",
                    "local_get_2",
                    "i32_add",
                    "local_get_0",
                    "local_get_2",
                    "load_u8_idx",
                    *kc_,
                    "i32_mul",
                    "i32_store8_0",
                ]
                mask_seq = [
                    "local_get_0",
                    "local_get_2",
                    "i32_add",
                    "local_get_0",
                    "local_get_2",
                    "load_u8_idx",
                    *kc_,
                    "i32_and",
                    "i32_store8_0",
                ]
            else:
                scale_seq = [
                    "local_get_0",
                    "local_get_2",
                    "i32_const_2",
                    "i32_shl",
                    "i32_add",
                    "local_get_0",
                    "local_get_2",
                    "load_i32_idx",
                    *kc_,
                    "i32_mul",
                    "i32_store_0",
                ]
                mask_seq = [
                    "local_get_0",
                    "local_get_2",
                    "i32_const_2",
                    "i32_shl",
                    "i32_add",
                    "local_get_0",
                    "local_get_2",
                    "load_i32_idx",
                    *kc_,
                    "i32_and",
                    "i32_store_0",
                ]
            _add(
                "memory_slice",
                "slice_minmax_search_earlyexit",
                ["i32", "i32"],
                "i32",
                ["i32"],
                True,
                f"Multiply every {elem_lbl} in slice (ptr, len) in-place by {k_sc}; return len.",
                [
                    "i32_const_0",
                    "local_get_1",
                    "for_lt_l2",
                    *scale_seq,
                    "for_end",
                    "local_get_1",
                    "return",
                ],
            )
            _add(
                "memory_slice",
                "slice_minmax_search_earlyexit",
                ["i32", "i32"],
                "i32",
                ["i32"],
                True,
                f"Mask every {elem_lbl} in slice (ptr, len) in-place with & {k_sc}; return len.",
                [
                    "i32_const_0",
                    "local_get_1",
                    "for_lt_l2",
                    *mask_seq,
                    "for_end",
                    "local_get_1",
                    "return",
                ],
            )
    # In-place copy src -> dst (`ptr_dst, ptr_src, len`)
    for load_op, st_op, shift_t, elem_lbl in (
        ("load_u8_idx", "i32_store8_0", [], "byte"),
        ("load_i32_idx", "i32_store_0", ["i32_const_2", "i32_shl"], "i32"),
    ):
        _add(
            "memory_slice",
            "slice_minmax_search_earlyexit",
            ["i32", "i32", "i32"],
            "i32",
            ["i32"],
            True,
            f"Copy {elem_lbl} slice from src (arg 1) to dst (arg 0) for len elements; return len.",
            [
                "i32_const_0",
                "local_get_2",
                "for_lt_l3",
                "local_get_0",
                "local_get_3",
                *shift_t,
                "i32_add",
                "local_get_1",
                "local_get_3",
                load_op,
                st_op,
                "for_end",
                "local_get_2",
                "return",
            ],
            two_ptr=True,
        )

    # (C) comp_dag_rich: 3-helper sums/chains, 2-arg helper folds over 1..=n & slices, 2-imp+1-helper
    for m1 in (2, 3, 4, 5, 7):
        for m2 in (1, 2, 3, 5, 6):
            h0 = _h_affine(m1, 1)
            h1 = _h_affine(m2, 2)
            h2 = _h_affine(m1 + m2, 0)
            hb = _h_bin_add_mul(m1 + 1)
            for p in (
                f"Return h0(x) + h1(x) + h2(x) across three helpers ({m1},{m2}).",
                f"Sum the outputs of helpers h0, h1, and h2 all applied to x ({m1},{m2}).",
            ):
                _add(
                    "compositional",
                    "comp_dag_rich",
                    ["i32"],
                    "i32",
                    [],
                    False,
                    p,
                    [
                        "local_get_0",
                        "call_local_0",
                        "local_get_0",
                        "call_local_1",
                        "i32_add",
                        "local_get_0",
                        "call_local_2",
                        "i32_add",
                        "return",
                    ],
                    helpers=[h0, h1, h2],
                )
            for p in (
                f"Apply sequential 3-helper pipeline h2(h1(h0(x))) ({m1},{m2}).",
                f"Chain helpers h0 then h1 then h2 on input x ({m1},{m2}).",
            ):
                _add(
                    "compositional",
                    "comp_dag_rich",
                    ["i32"],
                    "i32",
                    [],
                    False,
                    p,
                    [
                        "local_get_0",
                        "call_local_0",
                        "call_local_1",
                        "call_local_2",
                        "return",
                    ],
                    helpers=[h0, h1, h2],
                )
            # 2-arg helper fold over 1..=n (2-local!)
            _add(
                "compositional",
                "comp_dag_rich",
                ["i32"],
                "i32",
                ["i32", "i32"],
                False,
                f"Start acc=0 and fold i = 1..=n inclusive via acc = h0(acc, i) ({m1},{m2}).",
                [
                    "zero_l1",
                    "i32_const_1",
                    "local_get_0",
                    "i32_const_1",
                    "i32_add",
                    "for_lt_l2",
                    "local_get_1",
                    "local_get_2",
                    "call_local_0",
                    "local_set_1",
                    "for_end",
                    "local_get_1",
                    "return",
                ],
                helpers=[hb],
            )
            # 2-arg helper fold over u8 and i32 slices
            for load_op, elbl in (("load_u8_idx", "byte"), ("load_i32_idx", "i32")):
                _add(
                    "compositional",
                    "comp_dag_rich",
                    ["i32", "i32"],
                    "i32",
                    ["i32", "i32"],
                    True,
                    f"Fold acc=0 over {elbl} slice (ptr, len) via acc = h0(acc, elem) ({m1},{m2}).",
                    [
                        "zero_l2",
                        "i32_const_0",
                        "local_get_1",
                        "for_lt_l3",
                        "local_get_2",
                        "local_get_0",
                        "local_get_3",
                        load_op,
                        "call_local_0",
                        "local_set_2",
                        "for_end",
                        "local_get_2",
                        "return",
                    ],
                    helpers=[hb],
                )
            # Helper-mapped sum over i = 0..n-1 and i32 slice
            _add(
                "compositional",
                "comp_dag_rich",
                ["i32", "i32"],
                "i32",
                ["i32", "i32"],
                True,
                f"Sum h0(elem) for every i32 in slice (ptr, len) ({m1},{m2}).",
                [
                    "zero_l2",
                    "i32_const_0",
                    "local_get_1",
                    "for_lt_l3",
                    "local_get_0",
                    "local_get_3",
                    "load_i32_idx",
                    "call_local_0",
                    "acc_add_l2",
                    "for_end",
                    "local_get_2",
                    "return",
                ],
                helpers=[h0],
            )
    # 2 imports + 1 helper compositions
    imp_pairs = [
        (_std_imp("std.math", "min", ["i32", "i32"]), _std_imp("std.math", "max", ["i32", "i32"])),
        (_std_imp("std.math", "gcd", ["i32", "i32"]), _std_imp("std.math", "abs", ["i32"])),
        (_std_imp("std.math", "max", ["i32", "i32"]), _std_imp("std.math", "gcd", ["i32", "i32"])),
    ]
    for imp0, imp1 in imp_pairs:
        n0, n1 = imp0["name"], imp1["name"]
        for m in (2, 3, 5, 7, 10):
            h0 = _h_affine(m, 1)
            if len(imp1["sig"]["params"]) == 2:
                _add(
                    "compositional",
                    "comp_dag_rich",
                    ["i32", "i32"],
                    "i32",
                    [],
                    False,
                    f"Compute h0({n0}(a, b) + {n1}(a, b)) using imports and helper (m={m}).",
                    [
                        "local_get_0",
                        "local_get_1",
                        "call_import_0",
                        "local_get_0",
                        "local_get_1",
                        "call_import_1",
                        "i32_add",
                        "call_local_0",
                        "return",
                    ],
                    helpers=[h0],
                    imports=[imp0, imp1],
                )
            else:
                _add(
                    "compositional",
                    "comp_dag_rich",
                    ["i32", "i32"],
                    "i32",
                    [],
                    False,
                    f"Compute h0({n1}({n0}(a, b))) using imports and helper (m={m}).",
                    [
                        "local_get_0",
                        "local_get_1",
                        "call_import_0",
                        "call_import_1",
                        "call_local_0",
                        "return",
                    ],
                    helpers=[h0],
                    imports=[imp0, imp1],
                )

    # (D) nested_multiphase_rich: upper-triangular j=i..n-1, 2D XOR/count-pairs, 2-pass i32 slice
    for a in (1, 2, 3, 4, 5, 6):
        ac_ = _i32c(a)
        for b in (1, 2, 3, 4, 5):
            bc_ = _i32c(b)
            # Upper-triangular j = i..n-1
            for p in (
                f"Upper-triangular nested sum for i=0..n-1, j=i..n-1 of ({a}*i + {b}*j).",
                f"Double loop over 0 <= i <= j < n summing ({a}*i + {b}*j).",
            ):
                _add(
                    "loop_i32",
                    "nested_multiphase_rich",
                    ["i32"],
                    "i32",
                    ["i32", "i32", "i32"],
                    False,
                    p,
                    [
                        "zero_l1",
                        "i32_const_0",
                        "local_get_0",
                        "for_lt_l2",
                        "local_get_2",
                        "local_get_0",
                        "for_lt_l3",
                        "local_get_2",
                        *ac_,
                        "i32_mul",
                        "local_get_3",
                        *bc_,
                        "i32_mul",
                        "i32_add",
                        "acc_add_l1",
                        "for_end",
                        "for_end",
                        "local_get_1",
                        "return",
                    ],
                )
            # 2D count pairs where (i + j) % k == 0
            mod_k = (a % 4) + 2
            mk_ = _i32c(mod_k)
            _add(
                "loop_i32",
                "nested_multiphase_rich",
                ["i32", "i32"],
                "i32",
                ["i32", "i32", "i32"],
                False,
                f"Count pairs (i, j) with 0<=i<a, 0<=j<b where (i*{b}+j) % {mod_k} == 0.",
                [
                    "i32_const_0",
                    "local_set_2",
                    "i32_const_0",
                    "local_get_0",
                    "for_lt_l3",
                    "i32_const_0",
                    "local_get_1",
                    "for_lt_l4",
                    "local_get_3",
                    *bc_,
                    "i32_mul",
                    "local_get_4",
                    "i32_add",
                    *mk_,
                    "i32_rem_u",
                    "i32_eqz",
                    "local_get_2",
                    "i32_add",
                    "local_set_2",
                    "for_end",
                    "for_end",
                    "local_get_2",
                    "return",
                ],
            )
            # 2D XOR over rectangle
            _add(
                "loop_i32",
                "nested_multiphase_rich",
                ["i32", "i32"],
                "i32",
                ["i32", "i32", "i32"],
                False,
                f"Nested XOR over i=0..a-1, j=0..b-1 of (({a}*i) ^ ({b}*j)).",
                [
                    "i32_const_0",
                    "local_set_2",
                    "i32_const_0",
                    "local_get_0",
                    "for_lt_l3",
                    "i32_const_0",
                    "local_get_1",
                    "for_lt_l4",
                    "local_get_3",
                    *ac_,
                    "i32_mul",
                    "local_get_4",
                    *bc_,
                    "i32_mul",
                    "i32_xor",
                    "local_get_2",
                    "i32_xor",
                    "local_set_2",
                    "for_end",
                    "for_end",
                    "local_get_2",
                    "return",
                ],
            )
            # 2-pass i32 slice: sum -> count elements exceeding sum / linear combo
            _add(
                "memory_slice",
                "nested_multiphase_rich",
                ["i32", "i32"],
                "i32",
                ["i32", "i32", "i32"],
                True,
                f"Two-pass i32 slice (ptr, len): compute sum s, then count items where v*{a}+{b} > s.",
                [
                    "zero_l2",
                    "i32_const_0",
                    "local_get_1",
                    "for_lt_l3",
                    "local_get_0",
                    "local_get_3",
                    "load_i32_idx",
                    "acc_add_l2",
                    "for_end",
                    "i32_const_0",
                    "local_set_4",
                    "i32_const_0",
                    "local_get_1",
                    "for_lt_l3",
                    "local_get_0",
                    "local_get_3",
                    "load_i32_idx",
                    *ac_,
                    "i32_mul",
                    *bc_,
                    "i32_add",
                    "local_get_2",
                    "i32_gt_s",
                    "local_get_4",
                    "i32_add",
                    "local_set_4",
                    "for_end",
                    "local_get_4",
                    "return",
                ],
            )
            # 2-phase sequential scalar: phase1 add, phase2 conditional add
            _add(
                "loop_i32",
                "nested_multiphase_rich",
                ["i32"],
                "i32",
                ["i32", "i32", "i32"],
                False,
                f"Two-phase: sum i*{a} for i=0..n-1, then add j*{b} for j=0..=n where (j&1)==1.",
                [
                    "zero_l1",
                    "i32_const_0",
                    "local_get_0",
                    "for_lt_l2",
                    "local_get_2",
                    *ac_,
                    "i32_mul",
                    "acc_add_l1",
                    "for_end",
                    "i32_const_0",
                    "local_get_0",
                    "for_le_l3",
                    "local_get_3",
                    "i32_const_1",
                    "i32_and",
                    "if_void",
                    "local_get_3",
                    *bc_,
                    "i32_mul",
                    "acc_add_l1",
                    "end",
                    "for_end",
                    "local_get_1",
                    "return",
                ],
            )

    # (E) while_classic_cs: popcount variants, Hamming distance, bit_length, ctz, isqrt, pow, gcd, step loops
    # Popcount of (x & mask) / (x ^ y) / (x | y) / (x & y)
    for m_val in (15, 31, 63, 127, 255):
        mv = _i32c(m_val)
        for p in (
            f"Count 1-bits in (x & {m_val}) using Kernighan's loop.",
            f"Return popcount of the masked integer x & {m_val}.",
        ):
            _add(
                "loop_i32",
                "while_classic_cs",
                ["i32"],
                "i32",
                ["i32", "i32"],
                False,
                p,
                [
                    "local_get_0",
                    *mv,
                    "i32_and",
                    "local_set_1",
                    "zero_l2",
                    "loop_void",
                    "local_get_1",
                    "if_void",
                    "local_get_1",
                    "local_get_1",
                    "i32_const_1",
                    "i32_sub",
                    "i32_and",
                    "local_set_1",
                    "i32_const_1",
                    "acc_add_l2",
                    "i32_const_1",
                    "br_if_1",
                    "end",
                    "end",
                    "local_get_2",
                    "return",
                ],
            )
    for bit_op, w_b in (
        ("i32_xor", "XOR (Hamming distance)"),
        ("i32_and", "bitwise AND"),
        ("i32_or", "bitwise OR"),
    ):
        for p in (
            f"Count set bits in (a {bit_op.split('_')[1].upper()} b) ({w_b}).",
            f"Compute popcount of {w_b} between integers a and b.",
        ):
            _add(
                "loop_i32",
                "while_classic_cs",
                ["i32", "i32"],
                "i32",
                ["i32", "i32"],
                False,
                p,
                [
                    "local_get_0",
                    "local_get_1",
                    bit_op,
                    "local_set_2",
                    "i32_const_0",
                    "local_set_3",
                    "loop_void",
                    "local_get_2",
                    "if_void",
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
                    "br_if_1",
                    "end",
                    "end",
                    "local_get_3",
                    "return",
                ],
            )
    # Trailing zeros (when x != 0)
    for p in (
        "Count trailing zero bits in integer x (0 if x == 0).",
        "Return ctz(x) by shifting right while (v & 1) == 0.",
    ):
        _add(
            "loop_i32",
            "while_classic_cs",
            ["i32"],
            "i32",
            ["i32", "i32"],
            False,
            p,
            [
                "local_get_0",
                "local_set_1",
                "zero_l2",
                "local_get_1",
                "if_void",
                "loop_void",
                "local_get_1",
                "i32_const_1",
                "i32_and",
                "i32_eqz",
                "if_void",
                "local_get_1",
                "i32_const_1",
                "i32_shr_u",
                "local_set_1",
                "i32_const_1",
                "acc_add_l2",
                "i32_const_1",
                "br_if_1",
                "end",
                "end",
                "end",
                "local_get_2",
                "return",
            ],
        )
    # Integer square root floor `isqrt(n)`
    for p in (
        "Compute floor(sqrt(n)) for non-negative n by incrementing r while (r+1)*(r+1) <= n.",
        "Return the largest integer r >= 0 such that r*r <= n.",
        "Find integer square root of n iteratively.",
    ):
        _add(
            "loop_i32",
            "while_classic_cs",
            ["i32"],
            "i32",
            ["i32", "i32"],
            False,
            p,
            [
                "zero_l1",
                "loop_void",
                "local_get_1",
                "i32_const_1",
                "i32_add",
                "local_set_2",
                "local_get_2",
                "local_get_2",
                "i32_mul",
                "local_get_0",
                "i32_gt_s",
                "i32_eqz",
                "if_void",
                "local_get_2",
                "local_set_1",
                "i32_const_1",
                "br_if_1",
                "end",
                "end",
                "local_get_1",
                "return",
            ],
        )
    # Repeated power `base^exp` & `(base^exp) + c`
    for c_add in (0, 1, 2, 3, 5):
        tail = (
            ["local_get_2", "return"]
            if c_add == 0
            else ["local_get_2", *_i32c(c_add), "i32_add", "return"]
        )
        desc = "Compute base^exp" + (f" + {c_add}" if c_add else "")
        for p in (
            f"{desc} using repeated wrapping i32 multiplication.",
            "Raise integer base to exponent exp iteratively"
            + (f", then add {c_add}." if c_add else "."),
        ):
            _add(
                "loop_i32",
                "while_classic_cs",
                ["i32", "i32"],
                "i32",
                ["i32", "i32"],
                False,
                p,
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
                    *tail,
                ],
            )
    # Step-k filtered loops with `acc_add_l1` and `acc_xor_l1`
    for step in (2, 3, 4, 5, 6, 8):
        st = _i32c(step)
        for mult in (1, 2, 3, 5):
            mt = _i32c(mult)
            for acc_op, w_op in (("acc_add_l1", "Sum"), ("acc_xor_l1", "XOR")):
                _add(
                    "loop_i32",
                    "while_classic_cs",
                    ["i32"],
                    "i32",
                    ["i32", "i32"],
                    False,
                    f"{w_op} (i * {mult}) stepping i = 0, {step}, {step * 2}, ... while i < n.",
                    [
                        "zero_l1",
                        "zero_l2",
                        "loop_void",
                        "local_get_2",
                        "local_get_0",
                        "i32_lt_s",
                        "if_void",
                        "local_get_2",
                        *mt,
                        "i32_mul",
                        acc_op,
                        *st,
                        "acc_add_l2",
                        "i32_const_1",
                        "br_if_1",
                        "end",
                        "end",
                        "local_get_1",
                        "return",
                    ],
                )
    # Count / sum digits in power-of-2 bases via `i32_shr_u` & mask (`base 2,4,8,16`)
    for bits_k in (1, 2, 3, 4):
        base_k = 1 << bits_k
        bk_ = _i32c(bits_k)
        mk_ = _i32c(base_k - 1)
        for p in (
            f"Sum the base-{base_k} digits of unsigned integer x.",
            f"Loop while x > 0: add (x & {base_k - 1}) and unsigned-shift x right by {bits_k}.",
        ):
            _add(
                "loop_i32",
                "while_classic_cs",
                ["i32"],
                "i32",
                ["i32", "i32"],
                False,
                p,
                [
                    "local_get_0",
                    "local_set_1",
                    "zero_l2",
                    "loop_void",
                    "local_get_1",
                    "if_void",
                    "local_get_1",
                    *mk_,
                    "i32_and",
                    "acc_add_l2",
                    "local_get_1",
                    *bk_,
                    "i32_shr_u",
                    "local_set_1",
                    "i32_const_1",
                    "br_if_1",
                    "end",
                    "end",
                    "local_get_2",
                    "return",
                ],
            )
    # Subtraction-based GCD & Collatz-like halving/subtract
    for p in (
        "Compute gcd(a, b) for positive integers using repeated subtraction.",
        "Find greatest common divisor of positive a and b via while a != b subtraction loop.",
    ):
        _add(
            "loop_i32",
            "while_classic_cs",
            ["i32", "i32"],
            "i32",
            ["i32", "i32"],
            False,
            p,
            [
                "local_get_0",
                "local_set_2",
                "local_get_1",
                "local_set_3",
                "loop_void",
                "local_get_2",
                "local_get_3",
                "i32_eq",
                "i32_eqz",
                "local_get_2",
                "i32_const_0",
                "i32_gt_s",
                "i32_and",
                "local_get_3",
                "i32_const_0",
                "i32_gt_s",
                "i32_and",
                "if_void",
                "local_get_2",
                "local_get_3",
                "i32_gt_s",
                "if_void",
                "local_get_2",
                "local_get_3",
                "i32_sub",
                "local_set_2",
                "else",
                "local_get_3",
                "local_get_2",
                "i32_sub",
                "local_set_3",
                "end",
                "i32_const_1",
                "br_if_1",
                "end",
                "end",
                "local_get_2",
                "return",
            ],
        )

    rng.shuffle(cands)
    return cands


def _audit_v16_splits(
    sft_train: list[dict[str, Any]],
    sft_val: list[dict[str, Any]],
    template_rl: list[dict[str, Any]],
    forb_p: set[str],
    forb_t: set[tuple[str, ...]],
    forb_d: set[tuple[int, str]],
) -> None:
    raw_forb_d = {d for _, d in forb_d}

    def _p(rows: list[dict[str, Any]]) -> set[str]:
        return {str(r["prompt"]).strip().lower() for r in rows}

    tp, vp, rp = _p(sft_train), _p(sft_val), _p(template_rl)
    assert not (tp & vp), f"sft_train/sft_val prompt overlap: {len(tp & vp)}"
    assert not (tp & rp), f"sft_train/template_rl prompt overlap: {len(tp & rp)}"
    assert not (vp & rp), f"sft_val/template_rl prompt overlap: {len(vp & rp)}"

    for name, rows in (
        ("sft_train", sft_train),
        ("sft_val", sft_val),
        ("template_rl", template_rl),
    ):
        for r in rows:
            assert str(r["prompt"]).strip().lower() not in forb_p, f"{name} eval prompt leak"
            assert tuple(r["tok_names"]) not in forb_t, f"{name} eval token leak"
            dig = r.get("digest")
            if dig:
                assert (int(r["sig_id"]), str(dig)) not in forb_d, f"{name} eval digest leak"
                assert str(dig) not in raw_forb_d, f"{name} raw eval digest leak"
            if r.get("source") in _LLVM_SOURCES:
                tset = set(r["tok_names"])
                assert "loop_void" not in tset and "block_void" not in tset, (
                    f"{name} leaked LLVM raw loop from {r.get('source')}"
                )
            assert all(isinstance(x, int) and 0 <= x < 120 for x in r["ids"]), f"{name} bad id"
            assert 0 <= int(r["sig_id"]) < 8, f"{name} bad sig"
    print(
        f"Audit OK: sft_train={len(sft_train)} sft_val={len(sft_val)} "
        f"template_rl={len(template_rl)} | 0 leaks vs all 6 eval suites | 0 LLVM raw loops"
    )


def main() -> None:
    parser = argparse.ArgumentParser(description="Build unified, verified v16 SFT corpus")
    parser.add_argument("--v13-dir", type=Path, default=DEFAULT_V13_DIR)
    parser.add_argument("--out-dir", type=Path, default=DEFAULT_OUT_DIR)
    parser.add_argument("--binary", type=Path, default=ROOT / "target" / "release" / "manifold")
    parser.add_argument("--seed", type=int, default=16042)
    args = parser.parse_args()

    t0 = time.perf_counter()
    rng = random.Random(args.seed)
    forb_p, forb_t, forb_d = _load_all_eval_exclusions()
    raw_forb_d = {d for _, d in forb_d}
    print(
        f"Loaded 6-suite eval exclusions: prompts={len(forb_p)} tokens={len(forb_t)} digests={len(forb_d)}"
    )

    # 1. Generate and verify new clean canonical candidates (v15 + v16 extra)
    v15_cands = _generate_v15_candidates(args.seed)
    v16_cands = _generate_v16_extra_candidates(args.seed + 7)
    all_cands = v15_cands + v16_cands
    # Deduplicate by prompt
    dedup_cands: list[dict[str, Any]] = []
    seen_cp: set[str] = set()
    for c in all_cands:
        pl = c["prompt"].strip().lower()
        if pl not in seen_cp:
            seen_cp.add(pl)
            dedup_cands.append(c)
    print(
        f"Generated {len(dedup_cands)} unique synth candidates (v15={len(v15_cands)}, v16_extra={len(v16_cands)})"
    )

    new_verified: list[dict[str, Any]] = []
    drops = collections.Counter()
    with (
        MaskOracle(binary=args.binary, max_body_tokens=MAX_SEQ_LEN, max_control_depth=6) as oracle,
        ManifoldClient(binary=args.binary) as mc,
    ):
        for i, c in enumerate(dedup_cands):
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
            cases = _make_cases_v16(mc, mod, c, seed=args.seed + i * 31)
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
            if (i + 1) % 1500 == 0:
                print(
                    f"  synth verified {i + 1}/{len(dedup_cands)} (kept={len(new_verified)}, drops={dict(drops)})"
                )

    print(f"Synth verified {len(new_verified)}/{len(dedup_cands)} | drops={dict(drops)}")

    # 2. Load, purify, repair locals, and MaskOracle-verify legacy v13 base
    v13_train_raw = [
        json.loads(line)
        for line in (args.v13_dir / "v13_full_train.jsonl").read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    v13_val_raw = [
        json.loads(line)
        for line in (args.v13_dir / "v13_val.jsonl").read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]

    leg_drops = collections.Counter()
    repaired_locals_count = 0
    v13_train_clean: list[dict[str, Any]] = []
    v13_val_clean: list[dict[str, Any]] = []
    tc_pool: list[dict[str, Any]] = []

    with MaskOracle(binary=args.binary, max_body_tokens=MAX_SEQ_LEN, max_control_depth=6) as oracle:
        for split_name, raw_rows, out_rows in (
            ("train", v13_train_raw, v13_train_clean),
            ("val", v13_val_raw, v13_val_clean),
        ):
            for idx, r in enumerate(raw_rows):
                src = str(r.get("source") or "")
                toks = list(r.get("tok_names") or [])
                pl = str(r.get("prompt") or "").strip().lower()
                if pl in forb_p or tuple(toks) in forb_t:
                    leg_drops[f"{split_name}_eval_leak"] += 1
                    continue
                dig = r.get("digest")
                if dig and (
                    (int(r.get("sig_id", 0)), str(dig)) in forb_d or str(dig) in raw_forb_d
                ):
                    leg_drops[f"{split_name}_eval_digest"] += 1
                    continue
                if src in _LLVM_SOURCES and ("loop_void" in toks or "block_void" in toks):
                    leg_drops[f"{split_name}_llvm_raw_loop"] += 1
                    continue
                if split_name == "train" and src == "tight_canonical":
                    tc_pool.append(r)
                    continue
                old_len = len(r.get("locals") or [])
                fixed = _repair_and_verify_legacy(oracle, r)
                if fixed is None:
                    leg_drops[f"{split_name}_oracle_reject"] += 1
                    continue
                if len(fixed["locals"]) > old_len:
                    repaired_locals_count += 1
                out_rows.append(fixed)
                if split_name == "train" and (idx + 1) % 5000 == 0:
                    print(
                        f"  legacy train audited {idx + 1}/{len(v13_train_raw)} "
                        f"(kept={len(out_rows)}, repaired_locs={repaired_locals_count})"
                    )

        # Downsample & verify tight_canonical (25%)
        rng.shuffle(tc_pool)
        tc_target = int(len(tc_pool) * 0.25)
        tc_kept: list[dict[str, Any]] = []
        for r in tc_pool:
            if len(tc_kept) >= tc_target:
                break
            old_len = len(r.get("locals") or [])
            fixed = _repair_and_verify_legacy(oracle, r)
            if fixed is None:
                leg_drops["tc_oracle_reject"] += 1
                continue
            if len(fixed["locals"]) > old_len:
                repaired_locals_count += 1
            tc_kept.append(fixed)
        v13_train_clean.extend(tc_kept)

    print(
        f"Legacy audit done: train_kept={len(v13_train_clean)}/{len(v13_train_raw)} "
        f"(tc={len(tc_kept)}/{len(tc_pool)}), val_kept={len(v13_val_clean)}/{len(v13_val_raw)}, "
        f"repaired_locals={repaired_locals_count}, drops={dict(leg_drops)}"
    )

    # 3. Split new verified synth rows cleanly: SFT vs extra_sft_val vs template_rl (~400 hard token-disjoint rows)
    v13_val_p = {str(r["prompt"]).strip().lower() for r in v13_val_clean}
    v13_train_t = {tuple(r["tok_names"]) for r in v13_train_clean}

    groups_by_fam: dict[str, dict[tuple[str, ...], list[dict[str, Any]]]] = collections.defaultdict(
        lambda: collections.defaultdict(list)
    )
    for r in new_verified:
        if r["prompt"].lower() in v13_val_p:
            continue
        groups_by_fam[r["family"]][tuple(r["tok_names"])].append(r)

    new_sft_unique: list[dict[str, Any]] = []
    extra_sft_val: list[dict[str, Any]] = []
    template_rl_raw: list[dict[str, Any]] = []

    for _fam, tmap in sorted(groups_by_fam.items()):
        tkeys = list(tmap.keys())
        rng.shuffle(tkeys)
        tkeys.sort(key=lambda tk: 0 if tk in v13_train_t else 1)
        n_k = len(tkeys)
        n_sft = int(n_k * 0.80)
        n_sv = max(8, min(20, int(n_k * 0.05)))
        sft_ks = tkeys[:n_sft]
        rem_ks = tkeys[n_sft:]
        rng.shuffle(rem_ks)
        sv_ks = rem_ks[:n_sv]
        rl_ks = rem_ks[n_sv:]
        for tk in sft_ks:
            new_sft_unique.extend(tmap[tk])
        for tk in sv_ks:
            extra_sft_val.append(tmap[tk][0])
        for tk in rl_ks:
            template_rl_raw.append(tmap[tk][0])

    rng.shuffle(extra_sft_val)
    extra_sft_val = extra_sft_val[:220]
    rng.shuffle(template_rl_raw)
    template_rl = template_rl_raw[:420]

    reserved_p = (
        {str(r["prompt"]).strip().lower() for r in v13_val_clean}
        | {str(r["prompt"]).strip().lower() for r in extra_sft_val}
        | {str(r["prompt"]).strip().lower() for r in template_rl}
    )
    reserved_t = {tuple(r["tok_names"]) for r in template_rl}

    sft_base = [
        r
        for r in v13_train_clean
        if str(r["prompt"]).strip().lower() not in reserved_p
        and tuple(r["tok_names"]) not in reserved_t
    ]
    new_sft_clean = [
        r
        for r in new_sft_unique
        if str(r["prompt"]).strip().lower() not in reserved_p
        and tuple(r["tok_names"]) not in reserved_t
    ]

    # Upsample high-leverage v16 families cleanly
    new_sft_up: list[dict[str, Any]] = []
    for r in new_sft_clean:
        fam = r["family"]
        if fam in (
            "inclusive_2loc_loops",
            "slice_minmax_search_earlyexit",
            "comp_dag_rich",
            "nested_multiphase_rich",
            "while_classic_cs",
        ):
            mult = 3
        elif fam in ("nested_and_multiphase_long", "rem_div_mod", "byte_word_mutate_read"):
            mult = 2
        else:
            mult = 2
        new_sft_up.extend([r] * mult)

    sft_train = sft_base + new_sft_up
    rng.shuffle(sft_train)
    sft_val = list(v13_val_clean) + extra_sft_val

    _audit_v16_splits(sft_train, sft_val, template_rl, forb_p, forb_t, forb_d)

    args.out_dir.mkdir(parents=True, exist_ok=True)
    for fname, rows in (
        ("v16_sft_train.jsonl", sft_train),
        ("v16_sft_val.jsonl", sft_val),
        ("v16_template_rl_train.jsonl", template_rl),
    ):
        with (args.out_dir / fname).open("w", encoding="utf-8") as fh:
            for r in rows:
                fh.write(json.dumps(r, separators=(",", ":")) + "\n")

    summary = {
        "schema_version": 1,
        "synth_verified_unique": len(new_verified),
        "synth_by_family": dict(
            sorted(collections.Counter(r["family"] for r in new_verified).items())
        ),
        "legacy_drops": dict(leg_drops),
        "repaired_locals_count": repaired_locals_count,
        "tight_canonical_kept": f"{len(tc_kept)}/{len(tc_pool)}",
        "sft_train_rows": len(sft_train),
        "sft_train_unique_prompts": len({str(r["prompt"]).strip().lower() for r in sft_train}),
        "sft_train_by_source": dict(collections.Counter(r.get("source") for r in sft_train)),
        "sft_train_raw_gt_48": sum(1 for r in sft_train if int(r.get("raw_len", 0)) > 48),
        "sft_val_rows": len(sft_val),
        "template_rl_rows": len(template_rl),
        "elapsed_s": round(time.perf_counter() - t0, 2),
    }
    (args.out_dir / "v16_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
