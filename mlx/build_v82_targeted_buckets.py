#!/usr/bin/env python3
"""Build & Wasmtime-verify v8.2 targeted structural-gap training buckets.

Targets all 5 diagnosed structural gaps in canonical 160-token `Macro-IR v4`:
  a. `v82_prose`: Prose + `snake_case` domain-named argument microkernels (no embedded
     `fn(...)`), guarded + unguarded divisions, unsigned shift/negation idioms, clamps,
     brackets, and tiers.
  b. `v82_const`: Multi-token constant encoding drills using novel non-benchmark constants
     (`50..99999`) and hex bitmasks via canonical `_emit_i32_const`.
  c. `v82_long`: Long multi-phase & nested-2-loop kernels (`48..104` tokens): pair/grid
     loops, outer + inner digit/bit loops, 4-5 local recurrences, multi-branch mod dispatch.
  d. `v82_comp`: Rich compositional helper & host-import roots (2-3 helper chains, nested
     `h0(h1(...), h1(...))`, branch-select over helpers, helper-in-loop, import-in-loop,
     hybrid helper+import). Every root is asserted to use `call_local_*` or `call_import_*`.
  e. `v82_mem` & `v82_idiom`: `i64`/`i32`/`u8` linear-memory slices (with `expect_memory_hex`
     and `read_memory_len` on every mutating slice), 2-pointer swap/reverse, adjacent-pair
     scans, early-exit `find`, plus classic bit/loop idioms (`x & -x`, `x & (x - 1)`,
     nibble swap, `bit_length`, `ctz`, Kernighan bit-clear, safe midpoint).

Guarantees:
  - 0 pre-dedup normalized prompt collisions (`audit_prompt_ambiguity.audit_prompt_collisions`).
  - 0 exact/5-gram overlap against `RealWorldBench_v1`, `RealWorldBench_v2`,
    `CompositionalBench_v1`, `pilot_120`, and optional `eval_bundle_296.json`.
  - NEVER reads or touches `sealed_600`.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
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
from tools.audit_prompt_ambiguity import audit_prompt_collisions, norm_prompt_exact  # noqa: E402
from train_typed_v2 import TYPED_NAME_TO_ID  # noqa: E402
from vectorcompiler import AccelBackend  # noqa: E402

# Constants from benchmark specs that must NOT be memorized in drills.
_BENCH_FORBIDDEN_CONSTS: frozenset[int] = frozenset(
    {
        65521,
        0x811C9DC5,
        _i32(0x811C9DC5),
        0x01000193,
        0x85EBCA6B,
        _i32(0x85EBCA6B),
        0xC2B2AE35,
        _i32(0xC2B2AE35),
        0x9E3779B1,
        _i32(0x9E3779B1),
        0xEDB88320,
        _i32(0xEDB88320),
        5381,
        10000,
        5000,
    }
)


def _u32(x: int) -> int:
    return x & 0xFFFFFFFF


def _u64(x: int) -> int:
    return x & 0xFFFFFFFFFFFFFFFF


def _tdiv_s(a: int, b: int) -> int:
    a, b = _i32(a), _i32(b)
    if b == 0:
        return 0
    return _i32(int(a / b))


def _trem_s(a: int, b: int) -> int:
    a, b = _i32(a), _i32(b)
    if b == 0:
        return 0
    return _i32(a - int(a / b) * b)


def _tdiv_u(a: int, b: int) -> int:
    au, bu = _u32(a), _u32(b)
    if bu == 0:
        return 0
    return _i32(au // bu)


def _trem_u(a: int, b: int) -> int:
    au, bu = _u32(a), _u32(b)
    if bu == 0:
        return 0
    return _i32(au % bu)


def _popcnt32(x: int) -> int:
    return _u32(x).bit_count()


def _clz32(x: int) -> int:
    u = _u32(x)
    return 32 if u == 0 else 32 - u.bit_length()


def _ctz32(x: int) -> int:
    u = _u32(x)
    if u == 0:
        return 32
    return (u & -u).bit_length() - 1


def _rotl32(x: int, n: int) -> int:
    u = _u32(x)
    s = n & 31
    return _i32(((u << s) | (u >> ((32 - s) & 31))) & 0xFFFFFFFF)


def _isqrt32(x: int) -> int:
    xi = _i32(x)
    if xi <= 0:
        return 0
    return math.isqrt(xi)


def _gcd32(a: int, b: int) -> int:
    return _i32(math.gcd(abs(_i32(a)), abs(_i32(b))))


def _sat_add32(a: int, b: int) -> int:
    s = _i32(a) + _i32(b)
    return max(-0x80000000, min(0x7FFFFFFF, s))


def _sat_sub32(a: int, b: int) -> int:
    s = _i32(a) - _i32(b)
    return max(-0x80000000, min(0x7FFFFFFF, s))


def _clamp32(x: int, lo: int, hi: int) -> int:
    xi, lo_i, hi_i = _i32(x), _i32(lo), _i32(hi)
    if lo_i > hi_i:
        lo_i, hi_i = hi_i, lo_i
    return max(lo_i, min(hi_i, xi))


def _c(v: int) -> list[str]:
    out = _emit_i32_const(_i32(v), max_toks=40)
    assert out is not None, f"Failed to encode i32 constant {v}"
    return out


def _c_i64(v: int) -> list[str]:
    iv = _i64(v)
    if iv == 0:
        return ["i64_const_0"]
    if iv == 1:
        return ["i64_const_1"]
    if -0x80000000 <= iv <= 0x7FFFFFFF:
        return [*_c(iv), "i64_extend_i32_s"]
    return [*_c(_i32(iv)), "i64_extend_i32_u"]


def _g(i: int) -> str:
    return f"local_get_{i}"


def _s(i: int) -> str:
    return f"local_set_{i}"


def _for_lt(idx_l: int, bound_toks: list[str], body: list[str]) -> list[str]:
    return [
        "i32_const_0",
        _s(idx_l),
        "loop_void",
        _g(idx_l),
        *bound_toks,
        "i32_lt_s",
        "if_void",
        *body,
        _g(idx_l),
        "i32_const_1",
        "i32_add",
        _s(idx_l),
        "i32_const_1",
        "br_if_1",
        "end",
        "end",
    ]


def _sig_id_for(pt: list[str], rt: str, locs: list[str], has_mem: bool) -> int:
    if has_mem:
        return 3
    if rt == "i64" or "i64" in pt:
        return 1
    if rt == "f32" or "f32" in pt:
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
    if r.get("imports"):
        il = []
        for idx, im in enumerate(r["imports"]):
            sig = im.get("sig") or {}
            ip = ",".join(str(x) for x in (sig.get("params") or []))
            ir = str((sig.get("results") or ["i32"])[0])
            il.append(f"m{idx}={im.get('module')}::{im.get('name')}({ip})->{ir}")
        parts.append("imp:" + ";".join(il))
    full = f"[{' '.join(parts)}] {str(r.get('prompt') or '').strip()}"
    return len(re.findall(r"[A-Za-z]+|[0-9]|[^A-Za-z0-9\s]", full))


def _5grams(s: str) -> set[tuple[str, ...]]:
    toks = re.findall(r"[a-z0-9]+", str(s).lower())
    return {tuple(toks[i : i + 5]) for i in range(max(0, len(toks) - 4))}


def _norm_alnum(s: str) -> str:
    return re.sub(r"\s+", " ", re.sub(r"[^a-z0-9]+", " ", str(s).lower())).strip()


def _typed_case(
    ptypes: list[str],
    rtype: str,
    args: list[int | float] | tuple[int | float, ...],
    expect: int | float,
    *,
    memory_hex: str | None = None,
    expect_memory_hex: str | None = None,
    read_memory_len: int | None = None,
) -> dict[str, Any]:
    targs: list[dict[str, Any]] = []
    for pt, a in zip(ptypes, args, strict=True):
        if pt == "i64":
            targs.append({"type": "i64", "value": _i64(int(a))})
        elif pt == "f32":
            targs.append(
                {"type": "f32", "value": float(struct.unpack("<f", struct.pack("<f", float(a)))[0])}
            )
        else:
            targs.append({"type": "i32", "value": _i32(int(a))})
    if rtype == "i64":
        exp_d: dict[str, Any] = {"type": "i64", "value": _i64(int(expect))}
    elif rtype == "f32":
        exp_d = {
            "type": "f32",
            "value": float(struct.unpack("<f", struct.pack("<f", float(expect)))[0]),
        }
    else:
        exp_d = {"type": "i32", "value": _i32(int(expect))}
    c: dict[str, Any] = {"args": targs, "expect": exp_d}
    if memory_hex is not None:
        c["memory_hex"] = memory_hex
    if expect_memory_hex is not None:
        c["expect_memory_hex"] = expect_memory_hex
        rm = read_memory_len if read_memory_len is not None else (len(expect_memory_hex) // 2)
        c["read_memory_len"] = int(rm)
    return c


def _distinct_expect_count(cases: list[dict[str, Any]]) -> int:
    vals: set[tuple[str, str]] = set()
    for c in cases:
        ev = c.get("expect")
        sc = f"{ev.get('type')}:{ev.get('value')}" if isinstance(ev, dict) else str(ev)
        mem = str(c["expect_memory_hex"]) if c.get("expect_memory_hex") is not None else ""
        vals.add((sc, mem))
    return len(vals)


def _mk_helper(
    params: list[str], result: str, body: list[dict[str, Any]], locs: list[str] | None = None
) -> dict[str, Any]:
    return {
        "sig": {"params": list(params), "results": [result]},
        "locals": list(locs or []),
        "body": body,
    }


def _mk_imp(module: str, name: str, params: list[str], result: str = "i32") -> dict[str, Any]:
    return {
        "module": module,
        "name": name,
        "sig": {"params": list(params), "results": [result]},
    }


def load_benchmark_guards(
    *,
    eval_296_path: Path | None = None,
    extra_jsonl_paths: list[Path] | None = None,
) -> dict[str, Any]:
    """Load exact-prompt, 5-gram, token-seq, and family/digest guards (never reads sealed_600)."""
    norm_exact: set[str] = set()
    norm_alnum: set[str] = set()
    fivegrams: set[tuple[str, ...]] = set()
    tok_seqs: set[tuple[str, ...]] = set()
    behavior_digests: set[str] = set()
    forb_families: set[str] = set()

    def _add_prompt(p: str) -> None:
        if not p:
            return
        norm_exact.add(norm_prompt_exact(p))
        na = _norm_alnum(p)
        if na:
            norm_alnum.add(na)
        fivegrams.update(_5grams(p))

    for suite_rel in (
        "benchmarks/real_world_bench_v1/suite.json",
        "benchmarks/real_world_bench_v2/suite.json",
        "benchmarks/compositional_bench_v1/suite.json",
    ):
        sp = ROOT / suite_rel
        if not sp.is_file():
            continue
        data = json.loads(sp.read_text(encoding="utf-8"))
        for t in data.get("tasks") or []:
            if not isinstance(t, dict):
                continue
            if t.get("prompt"):
                _add_prompt(str(t["prompt"]))
            tn = t.get("token_names") or t.get("ref_tokens") or []
            if tn:
                tok_seqs.add(tuple(str(x) for x in tn))
            if t.get("behavior_digest"):
                behavior_digests.add(str(t["behavior_digest"]))

    p120 = ROOT / "benchmarks/research_v1/pilot_120/prompts.jsonl"
    if p120.is_file():
        for line in p120.read_text(encoding="utf-8").splitlines():
            if line.strip():
                obj = json.loads(line)
                if obj.get("prompt"):
                    _add_prompt(str(obj["prompt"]))

    e296_candidates = []
    if eval_296_path is not None:
        e296_candidates.append(eval_296_path)
    e296_candidates.extend(
        [
            ROOT / "benchmarks/eval_bundle_296.json",
            Path("/tmp/vc-v44-data/benchmarks/eval_bundle_296.json"),
        ]
    )
    e296_loaded = False
    for ep in e296_candidates:
        if ep.is_file():
            e296_loaded = True
            data = json.loads(ep.read_text(encoding="utf-8"))
            rows = data.get("tasks", data if isinstance(data, list) else [])
            for r in rows:
                if isinstance(r, dict) and r.get("prompt"):
                    _add_prompt(str(r["prompt"]))
            break

    for xp in extra_jsonl_paths or []:
        if not xp.is_file():
            continue
        for line in xp.read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            obj = json.loads(line)
            if obj.get("prompt"):
                norm_exact.add(norm_prompt_exact(str(obj["prompt"])))
            fam = str(obj.get("family") or "").strip()
            src = str(obj.get("source") or "").strip()
            if fam and (
                fam.startswith(("v44", "v81", "v82")) or src.startswith(("v44", "v81", "v82"))
            ):
                forb_families.add(fam)

    return {
        "norm_exact": norm_exact,
        "norm_alnum": norm_alnum,
        "fivegrams": fivegrams,
        "tok_seqs": tok_seqs,
        "behavior_digests": behavior_digests,
        "forb_families": forb_families,
        "eval_bundle_296_loaded": e296_loaded,
    }


def check_benchmark_leak(row: dict[str, Any], guards: dict[str, Any]) -> str | None:
    """Return a leak reason string if row overlaps any guarded benchmark, else None."""
    p = str(row.get("prompt") or "")
    np_ = norm_prompt_exact(p)
    na_ = _norm_alnum(p)
    if np_ in guards["norm_exact"] or (na_ and na_ in guards["norm_alnum"]):
        return "exact_prompt"
    fam = str(row.get("family") or "").strip()
    if fam and fam in guards["forb_families"]:
        return "forbidden_family"
    gs = _5grams(p)
    if gs:
        hit = len(gs & guards["fivegrams"])
        # Flag any 5-gram collision when >=2 shared AND >=50% overlap (matches v42/v44 policy)
        if hit >= 2 and (hit / len(gs)) >= 0.50:
            return "fivegram_overlap"
    tn = tuple(str(x) for x in (row.get("tok_names") or []))
    if tn and tn in guards["tok_seqs"]:
        return "exact_tok_seq"
    return None


def _behavior_digest(row: dict[str, Any]) -> str:
    payload = {
        "sig_id": _sig_id_for(
            row["param_types"], row["result_type"], row["locals"], bool(row["has_memory"])
        ),
        "cases": row["cases"],
    }
    return hashlib.sha256(
        json.dumps(payload, sort_keys=True, separators=(",", ":")).encode("utf-8")
    ).hexdigest()


# =============================================================================
# Bucket A: Prose + snake_case domain-named microkernels (no embedded fn(...))
# =============================================================================


def _build_bucket_a_prose(rng: random.Random) -> list[dict[str, Any]]:
    specs: list[dict[str, Any]] = []

    def _add(
        family: str,
        category: str,
        prompt: str,
        ptypes: list[str],
        rtype: str,
        locs: list[str],
        toks: list[str],
        cases: list[dict[str, Any]],
    ) -> None:
        assert "fn(" not in prompt.lower(), f"Bucket A must not embed fn(...): {prompt}"
        specs.append(
            {
                "family": family,
                "category": category,
                "prompts": [prompt],
                "param_types": ptypes,
                "result_type": rtype,
                "locals": locs,
                "has_memory": False,
                "tok_names": toks,
                "helpers": [],
                "imports": [],
                "cases": cases,
                "source": "v82_prose",
            }
        )

    # A1. Guarded vs unguarded ratio/division microkernels with novel snake_case names
    div_domains = [
        ("ledger_cents", "quota_units", "settlement ratio", 200),
        ("cargo_grams", "crate_count", "per-crate weight", 100),
        ("energy_joules", "node_slots", "wattage allocation", 250),
        ("claim_minor", "policy_days", "daily reserve", 360),
        ("packet_octets", "burst_slots", "slice budget", 512),
        ("credit_pts", "seat_count", "per-seat stipend", 1000),
        ("yield_micro", "pool_shares", "share payout", 1200),
        ("sample_sum", "frame_len", "mean sample", 256),
        ("fee_minor", "tier_span", "unit fee", 400),
        ("load_ticks", "worker_qty", "worker slice", 750),
        ("bonus_units", "team_size", "member bonus", 600),
        ("budget_cents", "phase_cnt", "phase stipend", 300),
        ("disk_sectors", "stripe_w", "stripe count", 64),
        ("queue_depth", "drain_rate", "drain intervals", 120),
        ("tax_minor", "split_ways", "equal share", 500),
        ("metric_raw", "scale_den", "scaled ratio", 1250),
        ("usage_sec", "window_sec", "window fraction", 3600),
        ("token_amt", "epoch_len", "epoch drip", 2400),
        ("bid_ticks", "lot_units", "unit bid", 800),
        ("delta_val", "span_len", "step slope", 1500),
    ]
    for idx, (num_nm, den_nm, label, scale) in enumerate(div_domains):
        # Guarded scaled ratio: if den == 0 return 0 else (num * scale) / den
        toks_g = [
            _g(1),
            "i32_eqz",
            "if_i32",
            "i32_const_0",
            "else",
            _g(0),
            *_c(scale),
            "i32_mul",
            _g(1),
            "i32_div_s",
            "end",
            "return",
        ]
        args_g = [(0, 5), (10, 0), (37, 4), (120, 7), (500, 13), (-90, 6), (25, 25)]
        cases_g = [
            _typed_case(["i32", "i32"], "i32", [n, d], 0 if d == 0 else _tdiv_s(_i32(n * scale), d))
            for n, d in args_g
        ]
        _add(
            f"v82_prose_gdiv_{idx}_{scale}",
            "financial_fixed_point",
            (
                f"Compute the {label} as signed truncating ({num_nm} * {scale}) / {den_nm}, "
                f"returning 0 whenever {den_nm} is zero."
            ),
            ["i32", "i32"],
            "i32",
            [],
            toks_g,
            cases_g,
        )

        # Unguarded scaled ratio (clearly documented non-zero divisor)
        toks_u = [_g(0), *_c(scale), "i32_mul", _g(1), "i32_div_s", "return"]
        args_u = [(1, 2), (10, 3), (45, 8), (120, 11), (300, 7), (-40, 5), (88, 4)]
        cases_u = [
            _typed_case(["i32", "i32"], "i32", [n, d], _tdiv_s(_i32(n * scale), d))
            for n, d in args_u
        ]
        _add(
            f"v82_prose_udiv_{idx}_{scale}",
            "financial_fixed_point",
            (
                f"Given a non-zero {den_nm}, return signed truncating "
                f"({num_nm} * {scale}) / {den_nm} for the {label}."
            ),
            ["i32", "i32"],
            "i32",
            [],
            toks_u,
            cases_u,
        )

        # Guarded ceiling division with minimum group floor: max(floor, (num + den - 1) / den), 0 if den <= 0
        min_grp = 1 + (idx % 4)
        toks_ceil = [
            _g(1),
            "i32_const_0",
            "i32_le_s",
            "if_i32",
            "i32_const_0",
            "else",
            _g(0),
            _g(1),
            "i32_add",
            "i32_const_1",
            "i32_sub",
            _g(1),
            "i32_div_s",
            _s(2),
            _g(2),
            *_c(min_grp),
            _g(2),
            *_c(min_grp),
            "i32_gt_s",
            "select",
            "end",
            "return",
        ]
        args_c = [(0, 4), (10, 0), (10, -3), (11, 4), (12, 4), (99, 7), (100, 10)]
        cases_c = [
            _typed_case(
                ["i32", "i32"],
                "i32",
                [n, d],
                0 if d <= 0 else max(min_grp, _tdiv_s(_i32(n + d - 1), d)),
            )
            for n, d in args_c
        ]
        _add(
            f"v82_prose_gceil_{idx}_{min_grp}",
            "financial_fixed_point",
            (
                f"Partition {num_nm} into ceiling-rounded groups of size {den_nm} "
                f"(({num_nm} + {den_nm} - 1) / {den_nm}) with a minimum of {min_grp} when "
                f"{den_nm} > 0; return 0 when {den_nm} <= 0."
            ),
            ["i32", "i32"],
            "i32",
            ["i32"],
            toks_ceil,
            cases_c,
        )

        # Guarded unsigned remainder wrap with offset: if den == 0 return 0 else (a + b) %u den
        off = 3 + (idx % 13)
        toks_rm = [
            _g(1),
            "i32_eqz",
            "if_i32",
            "i32_const_0",
            "else",
            _g(0),
            *_c(off),
            "i32_add",
            _g(1),
            "i32_rem_u",
            "end",
            "return",
        ]
        args_rm = [(0, 0), (5, 7), (12, 5), (100, 17), (250, 11), (19, 4), (77, 9)]
        cases_rm = [
            _typed_case(["i32", "i32"], "i32", [n, d], 0 if d == 0 else _trem_u(n + off, d))
            for n, d in args_rm
        ]
        _add(
            f"v82_prose_gremu_{idx}_{off}",
            "policy_agent_microkernels",
            (
                f"Advance cursor {num_nm} by {off} and wrap with unsigned remainder modulo "
                f"{den_nm}, returning 0 if {den_nm} equals 0."
            ),
            ["i32", "i32"],
            "i32",
            [],
            toks_rm,
            cases_rm,
        )

    # A2. Unsigned shift/negation idioms: (val >>u s) ^ -(val & mask)
    bit_names = [
        "raw_code",
        "tag_word",
        "wire_bits",
        "state_mask",
        "perm_bits",
        "hdr_flags",
        "pkt_field",
        "slot_word",
    ]
    for s in (1, 2, 3, 4, 5, 7, 8):
        for m_bits in (1, 3, 7, 15, 31):
            if s == 1 and m_bits == 1:
                continue  # Skip exact RWBench zigzag_decode_i32 token sequence
            nm = bit_names[(s * 3 + m_bits) % len(bit_names)]
            toks_xn = [
                _g(0),
                *_c(s),
                "i32_shr_u",
                "i32_const_0",
                _g(0),
                *_c(m_bits),
                "i32_and",
                "i32_sub",
                "i32_xor",
                "return",
            ]
            args_xn = [(0,), (1,), (7,), (19,), (64,), (255,), (12345,), (-99,)]
            cases_xn = [
                _typed_case(
                    ["i32"],
                    "i32",
                    [x],
                    _i32((_u32(x) >> s) ^ _u32(-(_u32(x) & m_bits))),
                )
                for (x,) in args_xn
            ]
            _add(
                f"v82_prose_shr_neg_{s}_{m_bits}",
                "checksum_hash_codec",
                (
                    f"Decode signed field from {nm} by shifting {nm} logically right by {s} bits "
                    f"and XORing with the two's-complement negation of ({nm} & {m_bits})."
                ),
                ["i32"],
                "i32",
                [],
                toks_xn,
                cases_xn,
            )

    # A3. Shift-left sign-mask fold: (val << s) ^ (val >>s k)
    for s in (1, 2, 3, 4, 6):
        for k in (15, 23, 27, 30, 31):
            if s == 1 and k == 31:
                continue  # Skip exact RWBench zigzag_encode_i32 token sequence
            nm = bit_names[(s + k) % len(bit_names)]
            toks_sx = [
                _g(0),
                *_c(s),
                "i32_shl",
                _g(0),
                *_c(k),
                "i32_shr_s",
                "i32_xor",
                "return",
            ]
            args_sx = [(0,), (1,), (-1,), (13,), (-42,), (2000,), (-9999,)]
            cases_sx = [
                _typed_case(
                    ["i32"],
                    "i32",
                    [x],
                    _i32(_u32(x << s) ^ _u32(_i32(x) >> k)),
                )
                for (x,) in args_sx
            ]
            _add(
                f"v82_prose_shl_shrs_{s}_{k}",
                "checksum_hash_codec",
                (
                    f"Transform signed integer {nm} by XORing ({nm} left-shifted by {s}) "
                    f"with ({nm} arithmetically right-shifted by {k})."
                ),
                ["i32"],
                "i32",
                [],
                toks_sx,
                cases_sx,
            )

    # A4. Domain clamps, brackets, grace penalties, permission masks (~200 specs)
    grace_pairs = [
        ("elapsed_secs", "grace_secs", "penalty_rate", "max_penalty"),
        ("wait_ms", "sla_ms", "surcharge_unit", "fee_ceiling"),
        ("age_hours", "free_hours", "hourly_fee", "cap_cents"),
        ("used_mb", "soft_quota", "overage_rate", "hard_cap"),
        ("late_ticks", "buffer_ticks", "tick_cost", "max_charge"),
        ("retry_cnt", "free_retries", "backoff_step", "limit_ms"),
    ]
    for gi, (x_nm, g_nm, r_nm, c_nm) in enumerate(grace_pairs):
        for mult in (1, 2, 3, 4, 5):
            for floor_v in (0, 5, 10, 25):
                # if x <= g: return floor_v; else clamp((x - g) * r * mult, floor_v, cap)
                toks_gp = [
                    _g(0),
                    _g(1),
                    "i32_le_s",
                    "if_i32",
                    *_c(floor_v),
                    "else",
                    _g(0),
                    _g(1),
                    "i32_sub",
                    _g(2),
                    "i32_mul",
                    *_c(mult),
                    "i32_mul",
                    _s(4),
                    _g(4),
                    _g(3),
                    _g(4),
                    _g(3),
                    "i32_lt_s",
                    "select",
                    _s(4),
                    _g(4),
                    *_c(floor_v),
                    _g(4),
                    *_c(floor_v),
                    "i32_gt_s",
                    "select",
                    "end",
                    "return",
                ]
                args_gp = [
                    (2, 5, 10, 100),
                    (5, 5, 10, 100),
                    (7, 5, 3, 100),
                    (9, 5, 12, 80),
                    (20, 5, 4, 90),
                    (0, 0, 15, 50),
                ]
                cases_gp = []
                for x, g, r, cap in args_gp:
                    if x <= g:
                        ans = floor_v
                    else:
                        raw = _i32(_i32((x - g) * r) * mult)
                        ans = max(floor_v, min(raw, cap))
                    cases_gp.append(
                        _typed_case(["i32", "i32", "i32", "i32"], "i32", [x, g, r, cap], ans)
                    )
                _add(
                    f"v82_prose_grace_{gi}_{mult}_{floor_v}",
                    "policy_agent_microkernels",
                    (
                        f"Evaluate an overage charge from {x_nm}, {g_nm}, {r_nm}, and {c_nm}: "
                        f"return {floor_v} if {x_nm} <= {g_nm}; otherwise multiply "
                        f"({x_nm} - {g_nm}) * {r_nm} by {mult}, cap at {c_nm}, and floor at {floor_v}."
                    ),
                    ["i32", "i32", "i32", "i32"],
                    "i32",
                    ["i32"],
                    toks_gp,
                    cases_gp,
                )

    # A5. Three-tier threshold classification with novel cutoffs & outputs
    tier_names = [
        "latency_us",
        "temp_decic",
        "score_bps",
        "pressure_kpa",
        "jitter_ms",
        "depth_rows",
        "error_ppm",
        "cpu_permille",
    ]
    cut_sets = [
        (15, 60),
        (25, 110),
        (40, 160),
        (55, 220),
        (75, 250),
        (90, 320),
        (120, 480),
        (180, 640),
        (20, 85),
        (35, 140),
        (65, 195),
        (80, 300),
    ]
    for ci, (t1, t2) in enumerate(cut_sets):
        for o0, o1, o2 in ((0, 1, 2), (1, 2, 4), (0, 2, 5), (10, 20, 30)):
            nm = tier_names[(ci + o1) % len(tier_names)]
            toks_tr = [
                _g(0),
                *_c(t1),
                "i32_le_s",
                "if_i32",
                *_c(o0),
                "else",
                _g(0),
                *_c(t2),
                "i32_le_s",
                "if_i32",
                *_c(o1),
                "else",
                *_c(o2),
                "end",
                "end",
                "return",
            ]
            args_tr = [(t1 - 5,), (t1,), (t1 + 1,), (t2,), (t2 + 1,), (t2 + 100,)]
            cases_tr = [
                _typed_case(["i32"], "i32", [v], o0 if v <= t1 else (o1 if v <= t2 else o2))
                for (v,) in args_tr
            ]
            _add(
                f"v82_prose_tier_{ci}_{t1}_{t2}_{o0}_{o1}_{o2}",
                "policy_agent_microkernels",
                (
                    f"Map {nm} to a bucket code: return {o0} when {nm} <= {t1}, "
                    f"return {o1} when {t1} < {nm} <= {t2}, and return {o2} above {t2}."
                ),
                ["i32"],
                "i32",
                [],
                toks_tr,
                cases_tr,
            )

    # A6. Two-bracket fee/tariff using domain names & novel rates (no 10%/25%)
    bracket_rates = [
        (4, 12),
        (5, 18),
        (6, 15),
        (7, 21),
        (8, 22),
        (9, 27),
        (11, 24),
        (12, 28),
        (13, 31),
        (14, 33),
        (3, 17),
        (16, 29),
    ]
    for bi, (r1, r2) in enumerate(bracket_rates):
        for denom in (100, 1000):
            toks_br = [
                _g(0),
                _g(1),
                "i32_le_s",
                "if_i32",
                _g(0),
                *_c(r1),
                "i32_mul",
                *_c(denom),
                "i32_div_s",
                "else",
                _g(1),
                *_c(r1),
                "i32_mul",
                *_c(denom),
                "i32_div_s",
                _g(0),
                _g(1),
                "i32_sub",
                *_c(r2),
                "i32_mul",
                *_c(denom),
                "i32_div_s",
                "i32_add",
                "end",
                "return",
            ]
            args_br = [
                (0, 1000),
                (800, 1000),
                (1000, 1000),
                (2200, 1000),
                (5000, 1500),
                (9500, 2000),
            ]
            cases_br = [
                _typed_case(
                    ["i32", "i32"],
                    "i32",
                    [amt, thr],
                    _tdiv_s(_i32(amt * r1), denom)
                    if amt <= thr
                    else _i32(
                        _tdiv_s(_i32(thr * r1), denom) + _tdiv_s(_i32((amt - thr) * r2), denom)
                    ),
                )
                for amt, thr in args_br
            ]
            _add(
                f"v82_prose_bracket_{bi}_{r1}_{r2}_{denom}",
                "financial_fixed_point",
                (
                    f"Calculate two-tier tariff from principal_cents and tier_cutoff using "
                    f"rate {r1}/{denom} up to tier_cutoff and {r2}/{denom} on the portion above tier_cutoff."
                ),
                ["i32", "i32"],
                "i32",
                [],
                toks_br,
                cases_br,
            )

    # A7. Bitmask policy checks (grant/deny/overlap/masked-equality) with novel arg names
    mask_pairs = [
        ("perm_bits", "req_bits"),
        ("actor_flags", "need_flags"),
        ("role_mask", "gate_mask"),
        ("cap_bits", "scope_bits"),
        ("node_tags", "rule_tags"),
        ("acl_word", "deny_word"),
        ("feature_vec", "min_vec"),
        ("grant_bits", "check_bits"),
    ]
    for mi, (a_nm, b_nm) in enumerate(mask_pairs):
        # All required bits present AND no forbidden bits in arg2
        toks_pol = [
            _g(0),
            _g(1),
            "i32_and",
            _g(1),
            "i32_eq",
            _g(0),
            _g(2),
            "i32_and",
            "i32_eqz",
            "i32_and",
            "return",
        ]
        args_pol = [
            (0b1111, 0b0101, 0b10000),
            (0b1111, 0b0101, 0b00010),
            (0b0100, 0b0101, 0b00000),
            (0xFF, 0x0F, 0x100),
            (0x1FF, 0x0F, 0x100),
            (0, 0, 1),
        ]
        cases_pol = [
            _typed_case(
                ["i32", "i32", "i32"],
                "i32",
                [u, r, d],
                1 if (((u & r) == r) and ((u & d) == 0)) else 0,
            )
            for u, r, d in args_pol
        ]
        _add(
            f"v82_prose_acl_{mi}",
            "policy_agent_microkernels",
            (
                f"Return 1 if {a_nm} includes every bit set in {b_nm} while sharing zero bits "
                f"with ban_mask; otherwise return 0."
            ),
            ["i32", "i32", "i32"],
            "i32",
            [],
            toks_pol,
            cases_pol,
        )

        # Popcount of matching required bits minus forbidden hits
        toks_sc = [
            _g(0),
            _g(1),
            "i32_and",
            "i32_popcnt",
            _g(0),
            _g(2),
            "i32_and",
            "i32_popcnt",
            "i32_sub",
            "return",
        ]
        args_sc = [
            (0b1111, 0b0111, 0b1000),
            (0b10101, 0b00111, 0b10000),
            (0xFF, 0x0F, 0xF0),
            (0x0F, 0x0F, 0x00),
            (0x00, 0xFF, 0x0F),
            (0xF0, 0x0F, 0xF0),
        ]
        cases_sc = [
            _typed_case(
                ["i32", "i32", "i32"],
                "i32",
                [u, r, d],
                _popcnt32(u & r) - _popcnt32(u & d),
            )
            for u, r, d in args_sc
        ]
        _add(
            f"v82_prose_acl_score_{mi}",
            "policy_agent_microkernels",
            (
                f"Score {a_nm} by counting bits shared with {b_nm} minus bits shared with "
                f"penalty_bits."
            ),
            ["i32", "i32", "i32"],
            "i32",
            [],
            toks_sc,
            cases_sc,
        )

    # A8. Non-RGB565 custom bitfield packing (novel widths and offsets)
    pack_cfgs = [
        (4, 4, 4, 8, 4),
        (5, 5, 5, 10, 5),
        (6, 5, 5, 10, 5),
        (4, 6, 6, 12, 6),
        (3, 5, 4, 9, 4),
        (5, 4, 6, 10, 6),
        (7, 5, 4, 9, 4),
        (4, 4, 8, 12, 8),
        (6, 6, 4, 10, 4),
        (5, 6, 4, 10, 4),
    ]
    for pi, (wb, wg, wr, sh_a, sh_b) in enumerate(pack_cfgs):
        ma, mb, mc_ = (1 << wb) - 1, (1 << wg) - 1, (1 << wr) - 1
        toks_pk = [
            _g(0),
            *_c(ma),
            "i32_and",
            *_c(sh_a),
            "i32_shl",
            _g(1),
            *_c(mb),
            "i32_and",
            *_c(sh_b),
            "i32_shl",
            "i32_or",
            _g(2),
            *_c(mc_),
            "i32_and",
            "i32_or",
            "return",
        ]
        args_pk = [(0, 0, 0), (1, 2, 3), (15, 7, 9), (31, 63, 127), (255, 128, 64), (5, 19, 11)]
        cases_pk = [
            _typed_case(
                ["i32", "i32", "i32"],
                "i32",
                [a, b, c],
                _i32(((a & ma) << sh_a) | ((b & mb) << sh_b) | (c & mc_)),
            )
            for a, b, c in args_pk
        ]
        _add(
            f"v82_prose_bitpack_{pi}_{wb}_{wg}_{wr}",
            "checksum_hash_codec",
            (
                f"Pack masked fields hi_bits ({wb}-bit), mid_bits ({wg}-bit), and lo_bits ({wr}-bit) "
                f"into one integer via ((hi_bits & {ma}) << {sh_a}) | ((mid_bits & {mb}) << {sh_b}) "
                f"| (lo_bits & {mc_})."
            ),
            ["i32", "i32", "i32"],
            "i32",
            [],
            toks_pk,
            cases_pk,
        )

    rng.shuffle(specs)
    return specs


# =============================================================================
# Bucket B: Multi-token constant encoding drills (novel 50..99999 & hex masks)
# =============================================================================


def _build_bucket_b_constants(rng: random.Random) -> list[dict[str, Any]]:
    specs: list[dict[str, Any]] = []

    def _pick_const(lo: int = 50, hi: int = 99999) -> int:
        while True:
            v = rng.randint(lo, hi)
            if v not in _BENCH_FORBIDDEN_CONSTS:
                return v

    def _pick_mask() -> int:
        while True:
            bits = rng.choice([12, 16, 20, 24])
            v = rng.randint(0x111, (1 << bits) - 1)
            if v not in _BENCH_FORBIDDEN_CONSTS and v > 255:
                return v

    def _add(
        fam: str,
        prompt: str,
        ptypes: list[str],
        locs: list[str],
        toks: list[str],
        cases: list[dict[str, Any]],
    ) -> None:
        specs.append(
            {
                "family": fam,
                "category": "constant_encoding_drills",
                "prompts": [prompt],
                "param_types": ptypes,
                "result_type": "i32",
                "locals": locs,
                "has_memory": False,
                "tok_names": toks,
                "helpers": [],
                "imports": [],
                "cases": cases,
                "source": "v82_const",
            }
        )

    seen_keys: set[str] = set()

    # B1. Affine: (x * C + D) (60 specs)
    while len(specs) < 60:
        c_val = _pick_const(101, 45000)
        d_val = _pick_const(50, 60000)
        k = f"aff_{c_val}_{d_val}"
        if k in seen_keys:
            continue
        seen_keys.add(k)
        toks = [_g(0), *_c(c_val), "i32_mul", *_c(d_val), "i32_add", "return"]
        if len(toks) > 100:
            continue
        xs = [0, 1, 2, 7, 15, -3, 100]
        cases = [_typed_case(["i32"], "i32", [x], _i32(_i32(x * c_val) + d_val)) for x in xs]
        _add(
            f"v82_const_{k}",
            f"Compute wrapping i32 affine transform (x * {c_val}) + {d_val}.",
            ["i32"],
            [],
            toks,
            cases,
        )

    # B2. Hex mask/xor: ((x ^ M) & K) (60 specs)
    while len(specs) < 120:
        m_val = _pick_mask()
        k_val = _pick_mask()
        k = f"hex_{m_val:x}_{k_val:x}"
        if k in seen_keys:
            continue
        seen_keys.add(k)
        toks = [_g(0), *_c(m_val), "i32_xor", *_c(k_val), "i32_and", "return"]
        if len(toks) > 100:
            continue
        xs = [0, 0xFF, 0x1234, 0xABCD, 0x55555, 0x7FFFF, -1]
        cases = [_typed_case(["i32"], "i32", [x], _i32((_u32(x) ^ m_val) & k_val)) for x in xs]
        _add(
            f"v82_const_{k}",
            f"XOR input x with hex mask 0x{m_val:X}, then bitwise-AND with 0x{k_val:X}.",
            ["i32"],
            [],
            toks,
            cases,
        )

    # B3. Unsigned remainder with novel multi-token modulus: (x + C) %u M (55 specs)
    while len(specs) < 175:
        c_val = _pick_const(100, 50000)
        m_val = _pick_const(127, 99991)
        k = f"mod_{c_val}_{m_val}"
        if k in seen_keys:
            continue
        seen_keys.add(k)
        toks = [_g(0), *_c(c_val), "i32_add", *_c(m_val), "i32_rem_u", "return"]
        if len(toks) > 100:
            continue
        xs = [0, 1, 50, 999, 12345, 77777, 150000]
        cases = [_typed_case(["i32"], "i32", [x], _trem_u(x + c_val, m_val)) for x in xs]
        _add(
            f"v82_const_{k}",
            f"Add {c_val} to x and compute the unsigned remainder modulo {m_val}.",
            ["i32"],
            [],
            toks,
            cases,
        )

    # B4. Clamp to novel multi-token [lo, hi] (55 specs)
    while len(specs) < 230:
        lo_val = _pick_const(50, 20000)
        hi_val = _pick_const(lo_val + 100, 99999)
        k = f"cl_{lo_val}_{hi_val}"
        if k in seen_keys:
            continue
        seen_keys.add(k)
        toks = [
            _g(0),
            *_c(lo_val),
            _g(0),
            *_c(lo_val),
            "i32_gt_s",
            "select",
            _s(1),
            _g(1),
            *_c(hi_val),
            _g(1),
            *_c(hi_val),
            "i32_lt_s",
            "select",
            "return",
        ]
        if len(toks) > 110:
            continue
        xs = [0, lo_val - 10, lo_val, (lo_val + hi_val) // 2, hi_val, hi_val + 500]
        cases = [_typed_case(["i32"], "i32", [x], max(lo_val, min(hi_val, x))) for x in xs]
        _add(
            f"v82_const_{k}",
            f"Clamp signed integer x into the closed interval [{lo_val}, {hi_val}].",
            ["i32"],
            ["i32"],
            toks,
            cases,
        )

    # B5. Two-arg threshold shift: if a >= T then a - B else a + C (55 specs)
    while len(specs) < 285:
        t_val = _pick_const(200, 50000)
        b_val = _pick_const(50, 9000)
        a_val = _pick_const(50, 9000)
        k = f"thr_{t_val}_{b_val}_{a_val}"
        if k in seen_keys:
            continue
        seen_keys.add(k)
        toks = [
            _g(0),
            *_c(t_val),
            "i32_ge_s",
            "if_i32",
            _g(0),
            *_c(b_val),
            "i32_sub",
            "else",
            _g(0),
            *_c(a_val),
            "i32_add",
            "end",
            "return",
        ]
        if len(toks) > 110:
            continue
        xs = [0, t_val - 100, t_val - 1, t_val, t_val + 1, t_val + 5000]
        cases = [
            _typed_case(["i32"], "i32", [x], _i32(x - b_val) if x >= t_val else _i32(x + a_val))
            for x in xs
        ]
        _add(
            f"v82_const_{k}",
            f"If input x >= {t_val}, return x - {b_val}; otherwise return x + {a_val}.",
            ["i32"],
            [],
            toks,
            cases,
        )

    # B6. Bitwise mix with constant shift & hex mask: ((x << s) | C) ^ M (55 specs)
    while len(specs) < 340:
        s = rng.choice([2, 3, 4, 5, 6, 7, 9])
        c_val = _pick_mask()
        m_val = _pick_mask()
        k = f"mix_{s}_{c_val:x}_{m_val:x}"
        if k in seen_keys:
            continue
        seen_keys.add(k)
        toks = [_g(0), *_c(s), "i32_shl", *_c(c_val), "i32_or", *_c(m_val), "i32_xor", "return"]
        if len(toks) > 105:
            continue
        xs = [0, 1, 13, 255, 4096, 12345, -7]
        cases = [_typed_case(["i32"], "i32", [x], _i32((_u32(x << s) | c_val) ^ m_val)) for x in xs]
        _add(
            f"v82_const_{k}",
            f"Shift x left by {s}, bitwise-OR with 0x{c_val:X}, then XOR with 0x{m_val:X}.",
            ["i32"],
            [],
            toks,
            cases,
        )

    return specs


# =============================================================================
# Bucket C: Long multi-phase & nested-2-loop kernels (48..104 tok)
# =============================================================================


def _build_bucket_c_long(rng: random.Random) -> list[dict[str, Any]]:
    specs: list[dict[str, Any]] = []

    def _add(
        fam: str,
        prompt: str,
        ptypes: list[str],
        locs: list[str],
        toks: list[str],
        cases: list[dict[str, Any]],
    ) -> None:
        assert 48 <= len(toks) <= 104, f"Bucket C {fam} len={len(toks)} outside [48, 104]"
        specs.append(
            {
                "family": fam,
                "category": "loop_and_algo",
                "prompts": [prompt],
                "param_types": ptypes,
                "result_type": "i32",
                "locals": locs,
                "has_memory": False,
                "tok_names": toks,
                "helpers": [],
                "imports": [],
                "cases": cases,
                "source": "v82_long",
            }
        )

    # C1. Nested 2-loop grid sum: sum_{i=0}^{rows-1} sum_{j=0}^{cols-1} ((a*i + b*j + bias) % mod_v)
    grid_cfgs = [
        (a, b, bias, mod_v)
        for a in (2, 3, 5, 7)
        for b in (3, 4, 6, 9)
        for bias in (1, 5)
        for mod_v in (11, 13, 17, 19)
    ]
    rng.shuffle(grid_cfgs)
    for a, b, bias, mod_v in grid_cfgs[:55]:
        # params: rows(0), cols(1); locals: acc(2), i(3), j(4)
        toks = [
            *_for_lt(
                3,
                [_g(0)],
                [
                    *_for_lt(
                        4,
                        [_g(1)],
                        [
                            _g(2),
                            _g(3),
                            *_c(a),
                            "i32_mul",
                            _g(4),
                            *_c(b),
                            "i32_mul",
                            "i32_add",
                            *_c(bias),
                            "i32_add",
                            *_c(mod_v),
                            "i32_rem_u",
                            "i32_add",
                            _s(2),
                        ],
                    )
                ],
            ),
            _g(2),
            "return",
        ]
        if not (48 <= len(toks) <= 104):
            continue
        pairs = [(0, 4), (4, 0), (1, 1), (3, 4), (5, 3), (6, 5), (7, 4)]
        cases = []
        for nr, nc in pairs:
            acc = 0
            for i in range(max(0, nr)):
                for j in range(max(0, nc)):
                    acc = _i32(acc + _trem_u(a * i + b * j + bias, mod_v))
            cases.append(_typed_case(["i32", "i32"], "i32", [nr, nc], acc))
        _add(
            f"v82_long_grid_{a}_{b}_{bias}_{mod_v}",
            (
                f"Over a grid of row_count by col_count cells (0 <= i < row_count, 0 <= j < col_count), "
                f"sum the unsigned remainder (({a} * i + {b} * j + {bias}) % {mod_v})."
            ),
            ["i32", "i32"],
            ["i32", "i32", "i32"],
            toks,
            cases,
        )

    # C2. Nested triangular pair count: count (i, j) with 0 <= j < i < n and ((i*p + j*q) & mask) == target
    tri_cfgs = [
        (p, q, mask, tgt)
        for p in (1, 2, 3, 5)
        for q in (1, 3, 5, 7)
        for mask in (3, 7)
        for tgt in (0, 1, 2, 3)
    ]
    rng.shuffle(tri_cfgs)
    for p, q, mask, tgt in tri_cfgs[:50]:
        if tgt > mask:
            continue
        # params: n(0); locals: cnt(1), i(2), j(3)
        toks = [
            *_for_lt(
                2,
                [_g(0)],
                [
                    *_for_lt(
                        3,
                        [_g(2)],
                        [
                            _g(2),
                            *_c(p),
                            "i32_mul",
                            _g(3),
                            *_c(q),
                            "i32_mul",
                            "i32_add",
                            *_c(mask),
                            "i32_and",
                            *_c(tgt),
                            "i32_eq",
                            "if_void",
                            _g(1),
                            "i32_const_1",
                            "i32_add",
                            _s(1),
                            "end",
                        ],
                    )
                ],
            ),
            _g(1),
            "return",
        ]
        if not (48 <= len(toks) <= 104):
            continue
        ns = [0, 1, 3, 5, 7, 9, 12]
        cases = []
        for n in ns:
            cnt = sum(
                1 for i in range(max(0, n)) for j in range(i) if ((i * p + j * q) & mask) == tgt
            )
            cases.append(_typed_case(["i32"], "i32", [n], cnt))
        _add(
            f"v82_long_tri_{p}_{q}_{mask}_{tgt}",
            (
                f"Count index pairs (i, j) with 0 <= j < i < limit_n where "
                f"(({p} * i + {q} * j) & {mask}) == {tgt}."
            ),
            ["i32"],
            ["i32", "i32", "i32"],
            toks,
            cases,
        )

    # C3. Outer loop + inner base-B digit sum across 1..=limit_n
    for base in (2, 3, 4, 5, 7, 8, 9, 10, 12, 16):
        for weight in (1, 2, 3, 5, 7):
            # params: limit_n(0); locals: total(1), i(2), cur(3), dsum(4)
            toks = [
                *_for_lt(
                    2,
                    [_g(0)],
                    [
                        _g(2),
                        "i32_const_1",
                        "i32_add",
                        _s(3),
                        "i32_const_0",
                        _s(4),
                        "loop_void",
                        _g(3),
                        "i32_const_0",
                        "i32_gt_s",
                        "if_void",
                        _g(4),
                        _g(3),
                        *_c(base),
                        "i32_rem_u",
                        "i32_add",
                        _s(4),
                        _g(3),
                        *_c(base),
                        "i32_div_u",
                        _s(3),
                        "i32_const_1",
                        "br_if_1",
                        "end",
                        "end",
                        _g(1),
                        _g(4),
                        *_c(weight),
                        "i32_mul",
                        "i32_add",
                        _s(1),
                    ],
                ),
                _g(1),
                "return",
            ]
            if not (48 <= len(toks) <= 104):
                continue
            ns = [0, 1, 5, 10, 17, 25, 40]
            cases = []
            for n in ns:
                tot = 0
                for k in range(1, max(0, n) + 1):
                    cur, ds = k, 0
                    while cur > 0:
                        ds += cur % base
                        cur //= base
                    tot = _i32(tot + ds * weight)
                cases.append(_typed_case(["i32"], "i32", [n], tot))
            _add(
                f"v82_long_digits_{base}_{weight}",
                (
                    f"For every integer k from 1 through limit_n inclusive, compute the sum of "
                    f"base-{base} digits of k multiplied by {weight}, and return the grand total."
                ),
                ["i32"],
                ["i32", "i32", "i32", "i32"],
                toks,
                cases,
            )

    # C4. 4-local coupled recurrence loop (seed_a, seed_b, steps)
    rec_cfgs = [
        (c1, c2, c3, bias)
        for c1 in (1, 2, 3)
        for c2 in (1, 2, 4)
        for c3 in (1, 3)
        for bias in (0, 1, 2, 5)
    ]
    rng.shuffle(rec_cfgs)
    for c1, c2, c3, bias in rec_cfgs[:45]:
        # params: seed_a(0), seed_b(1), steps(2)
        # locals: a(3), b(4), c(5), nxt(6), i(7)
        toks = [
            _g(0),
            _s(3),
            _g(1),
            _s(4),
            _g(0),
            _g(1),
            "i32_add",
            _s(5),
            *_for_lt(
                7,
                [_g(2)],
                [
                    _g(3),
                    *_c(c1),
                    "i32_mul",
                    _g(4),
                    *_c(c2),
                    "i32_mul",
                    "i32_add",
                    _g(5),
                    *_c(c3),
                    "i32_mul",
                    "i32_add",
                    *_c(bias),
                    "i32_add",
                    _s(6),
                    _g(4),
                    _s(3),
                    _g(5),
                    _s(4),
                    _g(6),
                    _s(5),
                ],
            ),
            _g(5),
            "return",
        ]
        if not (48 <= len(toks) <= 104):
            continue
        arg_list = [(1, 1, 0), (1, 2, 1), (1, 2, 3), (2, 1, 5), (0, 3, 6), (-1, 2, 4), (3, 1, 7)]
        cases = []
        for sa, sb, st in arg_list:
            a, b, c = _i32(sa), _i32(sb), _i32(sa + sb)
            for _ in range(max(0, st)):
                nxt = _i32(_i32(_i32(a * c1) + _i32(b * c2)) + _i32(c * c3) + bias)
                a, b, c = b, c, nxt
            cases.append(_typed_case(["i32", "i32", "i32"], "i32", [sa, sb, st], c))
        _add(
            f"v82_long_rec4_{c1}_{c2}_{c3}_{bias}",
            (
                f"Initialize state (a, b, c) = (seed_a, seed_b, seed_a + seed_b). Repeat step_count "
                f"times: nxt = {c1}*a + {c2}*b + {c3}*c + {bias}, then shift (a, b, c) = (b, c, nxt). "
                f"Return final c."
            ),
            ["i32", "i32", "i32"],
            ["i32", "i32", "i32", "i32", "i32"],
            toks,
            cases,
        )

    # C5. Multi-branch mod-3 / mod-4 dispatch accumulator loop
    for mod_d in (3, 4):
        for k0, k1, k2 in ((1, 2, 3), (2, 5, 1), (3, 1, 4), (4, 3, 2), (5, 2, 7), (7, 4, 1)):
            # params: n(0), scale(1); locals: acc(2), i(3), r(4)
            toks = [
                *_for_lt(
                    3,
                    [_g(0)],
                    [
                        _g(3),
                        *_c(mod_d),
                        "i32_rem_u",
                        _s(4),
                        _g(4),
                        "i32_eqz",
                        "if_void",
                        _g(2),
                        _g(1),
                        *_c(k0),
                        "i32_mul",
                        "i32_add",
                        _s(2),
                        "else",
                        _g(4),
                        "i32_const_1",
                        "i32_eq",
                        "if_void",
                        _g(2),
                        _g(3),
                        *_c(k1),
                        "i32_mul",
                        "i32_add",
                        _s(2),
                        "else",
                        _g(2),
                        _g(3),
                        *_c(k2),
                        "i32_add",
                        "i32_sub",
                        _s(2),
                        "end",
                        "end",
                    ],
                ),
                _g(2),
                "return",
            ]
            if not (48 <= len(toks) <= 104):
                continue
            arg_list = [(0, 5), (1, 7), (3, 4), (6, 2), (10, 3), (12, 6), (15, -2)]
            cases = []
            for n, sc in arg_list:
                acc = 0
                for i in range(max(0, n)):
                    r = i % mod_d
                    if r == 0:
                        acc = _i32(acc + _i32(sc * k0))
                    elif r == 1:
                        acc = _i32(acc + _i32(i * k1))
                    else:
                        acc = _i32(acc - _i32(i + k2))
                cases.append(_typed_case(["i32", "i32"], "i32", [n, sc], acc))
            _add(
                f"v82_long_moddisp_{mod_d}_{k0}_{k1}_{k2}",
                (
                    f"Iterate i from 0 to limit_n - 1 starting with acc = 0: if i % {mod_d} == 0 add "
                    f"scale * {k0}; else if i % {mod_d} == 1 add i * {k1}; else subtract (i + {k2}). "
                    f"Return acc."
                ),
                ["i32", "i32"],
                ["i32", "i32", "i32"],
                toks,
                cases,
            )

    return specs


# =============================================================================
# Bucket D: Rich compositional helper & import roots
# =============================================================================


def _build_bucket_d_compositional(rng: random.Random) -> list[dict[str, Any]]:
    specs: list[dict[str, Any]] = []

    def _add(
        fam: str,
        prompt: str,
        ptypes: list[str],
        rtype: str,
        locs: list[str],
        toks: list[str],
        helpers: list[dict[str, Any]],
        imports: list[dict[str, Any]],
        cases: list[dict[str, Any]],
    ) -> None:
        assert any(t.startswith(("call_local_", "call_import_")) for t in toks), (
            f"Compositional root {fam} missing call_local_/call_import_!"
        )
        specs.append(
            {
                "family": fam,
                "category": "compositional_dag",
                "prompts": [prompt],
                "param_types": ptypes,
                "result_type": rtype,
                "locals": locs,
                "has_memory": False,
                "tok_names": toks,
                "helpers": helpers,
                "imports": imports,
                "cases": cases,
                "source": "v82_comp",
            }
        )

    # Reusable unary & binary local helper definitions + Python refs
    unary_helpers = [
        (
            "triple_add1",
            lambda x: _i32(x * 3 + 1),
            [
                {"op": "local_get", "index": 0},
                {"op": "i32_const", "value": 3},
                {"op": "i32_mul"},
                {"op": "i32_const", "value": 1},
                {"op": "i32_add"},
                {"op": "return"},
            ],
            "3*x+1",
        ),
        (
            "sq_plus_x",
            lambda x: _i32(x * x + x),
            [
                {"op": "local_get", "index": 0},
                {"op": "local_get", "index": 0},
                {"op": "i32_mul"},
                {"op": "local_get", "index": 0},
                {"op": "i32_add"},
                {"op": "return"},
            ],
            "x*x+x",
        ),
        (
            "double_sub3",
            lambda x: _i32(x * 2 - 3),
            [
                {"op": "local_get", "index": 0},
                {"op": "i32_const", "value": 2},
                {"op": "i32_mul"},
                {"op": "i32_const", "value": 3},
                {"op": "i32_sub"},
                {"op": "return"},
            ],
            "2*x-3",
        ),
        (
            "abs_val",
            lambda x: _i32(abs(_i32(x))),
            [
                {"op": "local_get", "index": 0},
                {"op": "i32_const", "value": 0},
                {"op": "local_get", "index": 0},
                {"op": "i32_sub"},
                {"op": "local_get", "index": 0},
                {"op": "i32_const", "value": 0},
                {"op": "i32_ge_s"},
                {"op": "select"},
                {"op": "return"},
            ],
            "abs(x)",
        ),
        (
            "xor_shift2",
            lambda x: _i32(_u32(x) ^ (_u32(x) >> 2)),
            [
                {"op": "local_get", "index": 0},
                {"op": "local_get", "index": 0},
                {"op": "i32_const", "value": 2},
                {"op": "i32_shr_u"},
                {"op": "i32_xor"},
                {"op": "return"},
            ],
            "x^(x>>>2)",
        ),
        (
            "quad_add5",
            lambda x: _i32(x * 4 + 5),
            [
                {"op": "local_get", "index": 0},
                {"op": "i32_const", "value": 4},
                {"op": "i32_mul"},
                {"op": "i32_const", "value": 5},
                {"op": "i32_add"},
                {"op": "return"},
            ],
            "4*x+5",
        ),
    ]
    binary_helpers = [
        (
            "sum_mul2",
            lambda a, b: _i32((a + b) * 2),
            [
                {"op": "local_get", "index": 0},
                {"op": "local_get", "index": 1},
                {"op": "i32_add"},
                {"op": "i32_const", "value": 2},
                {"op": "i32_mul"},
                {"op": "return"},
            ],
            "2*(a+b)",
        ),
        (
            "diff_sq",
            lambda a, b: _i32((a - b) * (a - b)),
            [
                {"op": "local_get", "index": 0},
                {"op": "local_get", "index": 1},
                {"op": "i32_sub"},
                {"op": "local_get", "index": 0},
                {"op": "local_get", "index": 1},
                {"op": "i32_sub"},
                {"op": "i32_mul"},
                {"op": "return"},
            ],
            "(a-b)^2",
        ),
        (
            "weighted_2_3",
            lambda a, b: _i32(a * 2 + b * 3),
            [
                {"op": "local_get", "index": 0},
                {"op": "i32_const", "value": 2},
                {"op": "i32_mul"},
                {"op": "local_get", "index": 1},
                {"op": "i32_const", "value": 3},
                {"op": "i32_mul"},
                {"op": "i32_add"},
                {"op": "return"},
            ],
            "2*a+3*b",
        ),
        (
            "mix_xor_add",
            lambda a, b: _i32((a ^ b) + (a & b)),
            [
                {"op": "local_get", "index": 0},
                {"op": "local_get", "index": 1},
                {"op": "i32_xor"},
                {"op": "local_get", "index": 0},
                {"op": "local_get", "index": 1},
                {"op": "i32_and"},
                {"op": "i32_add"},
                {"op": "return"},
            ],
            "(a^b)+(a&b)",
        ),
        (
            "max_pair",
            lambda a, b: _i32(max(_i32(a), _i32(b))),
            [
                {"op": "local_get", "index": 0},
                {"op": "local_get", "index": 1},
                {"op": "local_get", "index": 0},
                {"op": "local_get", "index": 1},
                {"op": "i32_gt_s"},
                {"op": "select"},
                {"op": "return"},
            ],
            "max(a,b)",
        ),
        (
            "min_pair",
            lambda a, b: _i32(min(_i32(a), _i32(b))),
            [
                {"op": "local_get", "index": 0},
                {"op": "local_get", "index": 1},
                {"op": "local_get", "index": 0},
                {"op": "local_get", "index": 1},
                {"op": "i32_lt_s"},
                {"op": "select"},
                {"op": "return"},
            ],
            "min(a,b)",
        ),
    ]

    # D1. 2-helper and 3-helper chains (~60 specs)
    for ui, (_unm, ufn, ubody, udesc) in enumerate(unary_helpers):
        for bi, (_bnm, bfn, bbody, bdesc) in enumerate(binary_helpers):
            h0 = _mk_helper(["i32"], "i32", ubody)
            h1 = _mk_helper(["i32", "i32"], "i32", bbody)
            # 2-helper chain: h1(h0(a), b)
            toks2 = [_g(0), "call_local_0", _g(1), "call_local_1", "return"]
            args2 = [(0, 1), (2, 5), (-3, 4), (7, -2), (11, 3), (4, 9)]
            cases2 = [_typed_case(["i32", "i32"], "i32", [a, b], bfn(ufn(a), b)) for a, b in args2]
            _add(
                f"v82_comp_chain2_{ui}_{bi}",
                (
                    f"Call local helper h0 ({udesc}) on x, then pass (h0(x), y) into "
                    f"local helper h1 ({bdesc})."
                ),
                ["i32", "i32"],
                "i32",
                [],
                toks2,
                [h0, h1],
                [],
                cases2,
            )

    # D2. 3-helper chains: h2(h1(h0(a), b), c) (~36 specs)
    for ui, (_unm, ufn, ubody, udesc) in enumerate(unary_helpers[:6]):
        for bi, (_bnm, bfn, bbody, bdesc) in enumerate(binary_helpers[:6]):
            h2_idx = (bi + 1) % len(binary_helpers)
            _, cfn, cbody, cdesc = binary_helpers[h2_idx]
            h0 = _mk_helper(["i32"], "i32", ubody)
            h1 = _mk_helper(["i32", "i32"], "i32", bbody)
            h2 = _mk_helper(["i32", "i32"], "i32", cbody)
            toks3 = [
                _g(0),
                "call_local_0",
                _g(1),
                "call_local_1",
                _g(2),
                "call_local_2",
                "return",
            ]
            args3 = [(1, 2, 3), (0, 5, -1), (-2, 4, 6), (7, 1, 2), (4, -3, 8), (9, 2, -5)]
            cases3 = [
                _typed_case(["i32", "i32", "i32"], "i32", [a, b, c], cfn(bfn(ufn(a), b), c))
                for a, b, c in args3
            ]
            _add(
                f"v82_comp_chain3_{ui}_{bi}",
                (
                    f"Compose a 3-helper pipeline on (x, y, z): compute h2(h1(h0(x), y), z) "
                    f"where h0={udesc}, h1={bdesc}, h2={cdesc}."
                ),
                ["i32", "i32", "i32"],
                "i32",
                [],
                toks3,
                [h0, h1, h2],
                [],
                cases3,
            )

    # D3. Nested h0(h1(a, b), h1(c, d)) (~36 specs)
    for i0, (_, f0, b0, d0) in enumerate(binary_helpers):
        for i1, (_, f1, b1, d1) in enumerate(binary_helpers):
            h0 = _mk_helper(["i32", "i32"], "i32", b0)
            h1 = _mk_helper(["i32", "i32"], "i32", b1)
            toks_n = [
                _g(0),
                _g(1),
                "call_local_1",
                _g(2),
                _g(3),
                "call_local_1",
                "call_local_0",
                "return",
            ]
            args_n = [
                (1, 2, 3, 4),
                (0, 5, -2, 3),
                (7, 1, 4, 9),
                (-3, -1, 2, 6),
                (10, 2, 8, 5),
                (3, 8, 1, 7),
            ]
            cases_n = [
                _typed_case(
                    ["i32", "i32", "i32", "i32"],
                    "i32",
                    [a, b, c, d],
                    f0(f1(a, b), f1(c, d)),
                )
                for a, b, c, d in args_n
            ]
            _add(
                f"v82_comp_nest_{i0}_{i1}",
                (
                    f"Compute nested helper expression h0(h1(p0, p1), h1(p2, p3)) using "
                    f"h0(a,b)={d0} and h1(a,b)={d1}."
                ),
                ["i32", "i32", "i32", "i32"],
                "i32",
                [],
                toks_n,
                [h0, h1],
                [],
                cases_n,
            )

    # D4. Branch-select over helpers: if flag >= 0 then h0(x, y) else h1(x, y) (~30 specs)
    for i0 in range(len(binary_helpers)):
        i1 = (i0 + 2) % len(binary_helpers)
        _, f0, b0, d0 = binary_helpers[i0]
        _, f1, b1, d1 = binary_helpers[i1]
        for thr in (0, 1, 5, 10, -2):
            h0 = _mk_helper(["i32", "i32"], "i32", b0)
            h1 = _mk_helper(["i32", "i32"], "i32", b1)
            toks_br = [
                _g(2),
                *_c(thr),
                "i32_ge_s",
                "if_i32",
                _g(0),
                _g(1),
                "call_local_0",
                "else",
                _g(0),
                _g(1),
                "call_local_1",
                "end",
                "return",
            ]
            args_br = [
                (3, 5, thr),
                (3, 5, thr - 1),
                (7, 2, thr + 4),
                (-4, 6, thr - 5),
                (9, 1, thr),
                (2, 8, thr - 2),
            ]
            cases_br = [
                _typed_case(
                    ["i32", "i32", "i32"],
                    "i32",
                    [x, y, fl],
                    f0(x, y) if fl >= thr else f1(x, y),
                )
                for x, y, fl in args_br
            ]
            _add(
                f"v82_comp_br_{i0}_{i1}_{thr}",
                (
                    f"If mode_val >= {thr} return h0(left_v, right_v) ({d0}); "
                    f"otherwise return h1(left_v, right_v) ({d1})."
                ),
                ["i32", "i32", "i32"],
                "i32",
                [],
                toks_br,
                [h0, h1],
                [],
                cases_br,
            )

    # D5. Helper-in-loop: fold acc = h0(acc, i) or acc += h0(i) (~24 specs)
    for ui, (_, ufn, ubody, udesc) in enumerate(unary_helpers):
        for init_v in (0, 2, 7, 13):
            h0 = _mk_helper(["i32"], "i32", ubody)
            toks_hl = [
                *_c(init_v),
                _s(1),
                *_for_lt(
                    2,
                    [_g(0)],
                    [_g(1), _g(2), "call_local_0", "i32_add", _s(1)],
                ),
                _g(1),
                "return",
            ]
            ns = [0, 1, 2, 4, 6, 9]
            cases_hl = [
                _typed_case(
                    ["i32"],
                    "i32",
                    [n],
                    _i32(init_v + sum(ufn(i) for i in range(max(0, n)))),
                )
                for n in ns
            ]
            _add(
                f"v82_comp_hloop_{ui}_{init_v}",
                (
                    f"Starting from acc = {init_v}, loop i from 0 to count_n - 1 and add "
                    f"helper h0(i) ({udesc}) to acc."
                ),
                ["i32"],
                "i32",
                ["i32", "i32"],
                toks_hl,
                [h0],
                [],
                cases_hl,
            )

    # D6. Import-in-loop using real std.* host imports (~40 specs)
    imp_unary = [
        ("std.bits", "popcnt", _popcnt32),
        ("std.bits", "clz", _clz32),
        ("std.bits", "ctz", _ctz32),
        ("std.math", "isqrt", _isqrt32),
        ("std.math", "abs", lambda x: _i32(abs(_i32(x)))),
    ]
    for im_mod, im_nm, im_fn in imp_unary:
        for bias in (0, 1, 3, 5):
            imp0 = _mk_imp(im_mod, im_nm, ["i32"], "i32")
            toks_il = [
                *_for_lt(
                    2,
                    [_g(0)],
                    [
                        _g(1),
                        _g(2),
                        *_c(bias),
                        "i32_add",
                        "call_import_0",
                        "i32_add",
                        _s(1),
                    ],
                ),
                _g(1),
                "return",
            ]
            ns = [0, 1, 3, 6, 10, 14]
            cases_il = [
                _typed_case(
                    ["i32"],
                    "i32",
                    [n],
                    _i32(sum(im_fn(i + bias) for i in range(max(0, n)))),
                )
                for n in ns
            ]
            _add(
                f"v82_comp_iloop_{im_nm}_{bias}",
                (
                    f"Loop i from 0 to step_limit - 1 and sum host import "
                    f"{im_mod}::{im_nm}(i + {bias})."
                ),
                ["i32"],
                "i32",
                ["i32", "i32"],
                toks_il,
                [],
                [imp0],
                cases_il,
            )

    # Import-in-loop binary: gcd / sat_add / rotl
    imp_binary = [
        ("std.math", "gcd", _gcd32),
        ("std.signal", "sat_add", _sat_add32),
        ("std.bits", "rotl", _rotl32),
        ("std.hash", "djb2_step", lambda h, b: _i32(h * 33 + b)),
    ]
    for im_mod, im_nm, im_fn in imp_binary:
        for seed_k in (1, 3, 7):
            imp0 = _mk_imp(im_mod, im_nm, ["i32", "i32"], "i32")
            toks_ib = [
                _g(0),
                _s(2),
                *_for_lt(
                    3,
                    [_g(1)],
                    [
                        _g(2),
                        _g(3),
                        *_c(seed_k),
                        "i32_add",
                        "call_import_0",
                        _s(2),
                    ],
                ),
                _g(2),
                "return",
            ]
            args_ib = [(12, 0), (18, 2), (24, 4), (7, 5), (30, 6), (11, 3)]
            cases_ib = []
            for base_v, cnt in args_ib:
                acc = _i32(base_v)
                for i in range(max(0, cnt)):
                    acc = _i32(im_fn(acc, i + seed_k))
                cases_ib.append(_typed_case(["i32", "i32"], "i32", [base_v, cnt], acc))
            _add(
                f"v82_comp_ibloop_{im_nm}_{seed_k}",
                (
                    f"Fold state starting at init_val for i = 0..iters-1 via "
                    f"state = {im_mod}::{im_nm}(state, i + {seed_k})."
                ),
                ["i32", "i32"],
                "i32",
                ["i32", "i32"],
                toks_ib,
                [],
                [imp0],
                cases_ib,
            )

    # D7. Hybrid helper + host import roots (~36 specs)
    for ui, (_, ufn, ubody, udesc) in enumerate(unary_helpers):
        for im_mod, im_nm, im_fn in [*imp_unary, ("std.math", "gcd", _gcd32)]:
            h0 = _mk_helper(["i32"], "i32", ubody)
            if im_nm == "gcd":
                imp0 = _mk_imp(im_mod, im_nm, ["i32", "i32"], "i32")
                toks_hy = [
                    _g(0),
                    "call_local_0",
                    _g(1),
                    "call_import_0",
                    "return",
                ]
                args_hy = [(2, 6), (5, 12), (9, 15), (4, 18), (0, 7), (10, 21)]
                cases_hy = [
                    _typed_case(["i32", "i32"], "i32", [a, b], im_fn(ufn(a), b)) for a, b in args_hy
                ]
                prompt_hy = (
                    f"Apply local helper h0 ({udesc}) to first_arg, then return "
                    f"{im_mod}::{im_nm}(h0(first_arg), second_arg)."
                )
            else:
                imp0 = _mk_imp(im_mod, im_nm, ["i32"], "i32")
                toks_hy = [
                    _g(0),
                    "call_local_0",
                    "call_import_0",
                    _g(1),
                    "i32_add",
                    "return",
                ]
                args_hy = [(0, 1), (3, 2), (7, -1), (12, 5), (25, 0), (-4, 8)]
                cases_hy = [
                    _typed_case(["i32", "i32"], "i32", [a, b], _i32(im_fn(ufn(a)) + b))
                    for a, b in args_hy
                ]
                prompt_hy = (
                    f"Pass local helper h0(first_arg) ({udesc}) to host import "
                    f"{im_mod}::{im_nm}, then add second_arg."
                )
            _add(
                f"v82_comp_hybrid_{ui}_{im_nm}",
                prompt_hy,
                ["i32", "i32"],
                "i32",
                [],
                toks_hy,
                [h0],
                [imp0],
                cases_hy,
            )

    return specs


# =============================================================================
# Bucket E: i64/i32/u8 linear-memory slices + classic bit/loop idioms
# =============================================================================


def _build_bucket_e_mem_and_idioms(rng: random.Random) -> list[dict[str, Any]]:
    specs: list[dict[str, Any]] = []

    def _add_mem(
        fam: str,
        prompt: str,
        ptypes: list[str],
        rtype: str,
        locs: list[str],
        toks: list[str],
        cases: list[dict[str, Any]],
    ) -> None:
        specs.append(
            {
                "family": fam,
                "category": "streaming_etl_slices",
                "prompts": [prompt],
                "param_types": ptypes,
                "result_type": rtype,
                "locals": locs,
                "has_memory": True,
                "tok_names": toks,
                "helpers": [],
                "imports": [],
                "cases": cases,
                "source": "v82_mem",
            }
        )

    def _add_idiom(
        fam: str,
        prompt: str,
        ptypes: list[str],
        locs: list[str],
        toks: list[str],
        cases: list[dict[str, Any]],
    ) -> None:
        specs.append(
            {
                "family": fam,
                "category": "bit_and_loop_idioms",
                "prompts": [prompt],
                "param_types": ptypes,
                "result_type": "i32",
                "locals": locs,
                "has_memory": False,
                "tok_names": toks,
                "helpers": [],
                "imports": [],
                "cases": cases,
                "source": "v82_idiom",
            }
        )

    i64_arrays = [
        [10, 20, 30, 40],
        [-5, 12, -3, 8, 1],
        [100000, 200000, 300000],
        [0, 7, -14, 21],
        [42],
        [],
    ]
    i32_arrays = [
        [5, -12, 8, 30, -4, 15],
        [1, 2, 3, 4, 5],
        [-9, -2, -7, -1],
        [100, 50, 25, 10],
        [7],
        [],
    ]
    u8_arrays = [
        [10, 40, 120, 200, 5],
        list(b"HelloWasm!"),
        list(b"abcXYZ09"),
        [255, 128, 64, 32, 0],
        [77],
        [],
    ]

    # E1. i64 linear-memory slice reads & in-place stores (with expect_memory_hex!)
    for bias in (0, 5, 11, 25, 100):
        # i64 sum + bias
        toks_s64 = [
            *_for_lt(
                3,
                [_g(1)],
                [
                    _g(2),
                    _g(0),
                    _g(3),
                    "i32_const_3",
                    "i32_shl",
                    "i32_add",
                    "i64_load_0",
                    "i64_add",
                    _s(2),
                ],
            ),
            _g(2),
            *_c_i64(bias),
            "i64_add",
            "return",
        ]
        cases_s64 = [
            _typed_case(
                ["i32", "i32"],
                "i64",
                [0, len(arr)],
                _i64(sum(arr) + bias),
                memory_hex=_pack_i64(arr),
            )
            for arr in i64_arrays
        ]
        _add_mem(
            f"v82_mem_i64_sum_{bias}",
            f"Sum all signed i64 elements in memory slice (base_ptr, count) and add {bias}.",
            ["i32", "i32"],
            "i64",
            ["i64", "i32"],
            toks_s64,
            cases_s64,
        )

    for delta in (3, 7, 15, 32, 100, -10):
        # In-place i64 add delta, returning updated sum and verifying mutated memory!
        toks_i64m = [
            *_for_lt(
                3,
                [_g(1)],
                [
                    _g(0),
                    _g(3),
                    "i32_const_3",
                    "i32_shl",
                    "i32_add",
                    _s(4),
                    _g(4),
                    "i64_load_0",
                    *_c_i64(delta),
                    "i64_add",
                    _s(5),
                    _g(4),
                    _g(5),
                    "i64_store_0",
                    _g(2),
                    _g(5),
                    "i64_add",
                    _s(2),
                ],
            ),
            _g(2),
            "return",
        ]
        cases_i64m = []
        for arr in i64_arrays:
            mut = [_i64(x + delta) for x in arr]
            cases_i64m.append(
                _typed_case(
                    ["i32", "i32"],
                    "i64",
                    [0, len(arr)],
                    _i64(sum(mut)),
                    memory_hex=_pack_i64(arr),
                    expect_memory_hex=_pack_i64(mut),
                    read_memory_len=len(mut) * 8,
                )
            )
        _add_mem(
            f"v82_mem_i64_add_ip_{delta}",
            (
                f"Add {delta} in-place to every signed i64 element in slice (base_ptr, count) "
                f"and return the sum of the updated elements."
            ),
            ["i32", "i32"],
            "i64",
            ["i64", "i32", "i32", "i64"],
            toks_i64m,
            cases_i64m,
        )

    for scale in (2, 3, 5, 7, 11):
        # In-place i64 scale, returning final sum
        toks_i64sc = [
            *_for_lt(
                3,
                [_g(1)],
                [
                    _g(0),
                    _g(3),
                    "i32_const_3",
                    "i32_shl",
                    "i32_add",
                    _s(4),
                    _g(4),
                    "i64_load_0",
                    *_c_i64(scale),
                    "i64_mul",
                    _s(5),
                    _g(4),
                    _g(5),
                    "i64_store_0",
                    _g(2),
                    _g(5),
                    "i64_add",
                    _s(2),
                ],
            ),
            _g(2),
            "return",
        ]
        cases_i64sc = []
        for arr in i64_arrays:
            mut = [_i64(x * scale) for x in arr]
            cases_i64sc.append(
                _typed_case(
                    ["i32", "i32"],
                    "i64",
                    [0, len(arr)],
                    _i64(sum(mut)),
                    memory_hex=_pack_i64(arr),
                    expect_memory_hex=_pack_i64(mut),
                    read_memory_len=len(mut) * 8,
                )
            )
        _add_mem(
            f"v82_mem_i64_mul_ip_{scale}",
            (
                f"Multiply every signed i64 element in slice (base_ptr, count) by {scale} in-place "
                f"and return the new sum."
            ),
            ["i32", "i32"],
            "i64",
            ["i64", "i32", "i32", "i64"],
            toks_i64sc,
            cases_i64sc,
        )

    # E2. i32 in-place transforms (scale+bias, XOR mask, abs-in-place)
    for m, b in ((2, 1), (3, -2), (4, 5), (5, 3), (2, -7), (3, 9), (6, 2), (7, -1)):
        toks_i32m = [
            *_for_lt(
                3,
                [_g(1)],
                [
                    _g(0),
                    _g(3),
                    "i32_const_2",
                    "i32_shl",
                    "i32_add",
                    _s(4),
                    _g(4),
                    "i32_load_0",
                    *_c(m),
                    "i32_mul",
                    *_c(b),
                    "i32_add",
                    _s(5),
                    _g(4),
                    _g(5),
                    "i32_store_0",
                    _g(2),
                    _g(5),
                    "i32_add",
                    _s(2),
                ],
            ),
            _g(2),
            "return",
        ]
        cases_i32m = []
        for arr in i32_arrays:
            mut = [_i32(_i32(x * m) + b) for x in arr]
            cases_i32m.append(
                _typed_case(
                    ["i32", "i32"],
                    "i32",
                    [0, len(arr)],
                    _i32(sum(mut)),
                    memory_hex=_pack_i32(arr),
                    expect_memory_hex=_pack_i32(mut),
                    read_memory_len=len(mut) * 4,
                )
            )
        _add_mem(
            f"v82_mem_i32_affine_ip_{m}_{b}",
            (
                f"Transform each i32 in slice (base_ptr, count) in-place to x * {m} + ({b}) "
                f"and return the transformed sum."
            ),
            ["i32", "i32"],
            "i32",
            ["i32", "i32", "i32", "i32"],
            toks_i32m,
            cases_i32m,
        )

    for xmask in (0x0F, 0x33, 0x55, 0xAA, 0xFF, 0x123):
        toks_xm = [
            *_for_lt(
                3,
                [_g(1)],
                [
                    _g(0),
                    _g(3),
                    "i32_const_2",
                    "i32_shl",
                    "i32_add",
                    _s(4),
                    _g(4),
                    "i32_load_0",
                    *_c(xmask),
                    "i32_xor",
                    _s(5),
                    _g(4),
                    _g(5),
                    "i32_store_0",
                    _g(2),
                    _g(5),
                    "i32_xor",
                    _s(2),
                ],
            ),
            _g(2),
            "return",
        ]
        cases_xm = []
        for arr in i32_arrays:
            mut = [_i32(x ^ xmask) for x in arr]
            xr = 0
            for v in mut:
                xr = _i32(xr ^ v)
            cases_xm.append(
                _typed_case(
                    ["i32", "i32"],
                    "i32",
                    [0, len(arr)],
                    xr,
                    memory_hex=_pack_i32(arr),
                    expect_memory_hex=_pack_i32(mut),
                    read_memory_len=len(mut) * 4,
                )
            )
        _add_mem(
            f"v82_mem_i32_xor_ip_{xmask:x}",
            (
                f"XOR every i32 element in slice (base_ptr, count) in-place with 0x{xmask:X} "
                f"and return the XOR fold of the updated slice."
            ),
            ["i32", "i32"],
            "i32",
            ["i32", "i32", "i32", "i32"],
            toks_xm,
            cases_xm,
        )

    # E3. u8 in-place transforms (XOR cipher, add-mod-256, threshold binarize)
    for key_b in (0x17, 0x2A, 0x4F, 0x5A, 0x73, 0xA5, 0xC3):
        toks_ux = [
            *_for_lt(
                3,
                [_g(1)],
                [
                    _g(0),
                    _g(3),
                    "i32_add",
                    _s(4),
                    _g(4),
                    "i32_load8_u_0",
                    *_c(key_b),
                    "i32_xor",
                    "i32_const_255",
                    "i32_and",
                    _s(5),
                    _g(4),
                    _g(5),
                    "i32_store8_0",
                    _g(2),
                    _g(5),
                    "i32_add",
                    _s(2),
                ],
            ),
            _g(2),
            "return",
        ]
        cases_ux = []
        for arr in u8_arrays:
            mut = [(x ^ key_b) & 0xFF for x in arr]
            cases_ux.append(
                _typed_case(
                    ["i32", "i32"],
                    "i32",
                    [0, len(arr)],
                    sum(mut),
                    memory_hex=_pack_u8(arr),
                    expect_memory_hex=_pack_u8(mut),
                    read_memory_len=len(mut),
                )
            )
        _add_mem(
            f"v82_mem_u8_xor_ip_{key_b:x}",
            (
                f"XOR every byte in slice (base_ptr, len) in-place with 0x{key_b:02X} "
                f"and return the sum of the mutated bytes."
            ),
            ["i32", "i32"],
            "i32",
            ["i32", "i32", "i32", "i32"],
            toks_ux,
            cases_ux,
        )

    for thr in (32, 64, 96, 128, 160, 200):
        toks_ub = [
            *_for_lt(
                3,
                [_g(1)],
                [
                    _g(0),
                    _g(3),
                    "i32_add",
                    _s(4),
                    _g(4),
                    "i32_load8_u_0",
                    *_c(thr),
                    "i32_ge_u",
                    _s(5),
                    _g(4),
                    _g(5),
                    "i32_store8_0",
                    _g(2),
                    _g(5),
                    "i32_add",
                    _s(2),
                ],
            ),
            _g(2),
            "return",
        ]
        cases_ub = []
        for arr in u8_arrays:
            mut = [1 if (x & 0xFF) >= thr else 0 for x in arr]
            cases_ub.append(
                _typed_case(
                    ["i32", "i32"],
                    "i32",
                    [0, len(arr)],
                    sum(mut),
                    memory_hex=_pack_u8(arr),
                    expect_memory_hex=_pack_u8(mut),
                    read_memory_len=len(mut),
                )
            )
        _add_mem(
            f"v82_mem_u8_bin_{thr}",
            (
                f"Binarize each byte in slice (base_ptr, len) in-place to 1 if byte >= {thr} "
                f"else 0 (unsigned), returning the count of 1s."
            ),
            ["i32", "i32"],
            "i32",
            ["i32", "i32", "i32", "i32"],
            toks_ub,
            cases_ub,
        )

    # E3b. u8 in-place add-mod-256 and clamp [lo, hi]
    for add_k in (1, 5, 13, 19, 32, 47, 73, 111):
        toks_ua = [
            *_for_lt(
                3,
                [_g(1)],
                [
                    _g(0),
                    _g(3),
                    "i32_add",
                    _s(4),
                    _g(4),
                    "i32_load8_u_0",
                    *_c(add_k),
                    "i32_add",
                    "i32_const_255",
                    "i32_and",
                    _s(5),
                    _g(4),
                    _g(5),
                    "i32_store8_0",
                    _g(2),
                    _g(5),
                    "i32_add",
                    _s(2),
                ],
            ),
            _g(2),
            "return",
        ]
        cases_ua = []
        for arr in u8_arrays:
            mut = [(x + add_k) & 0xFF for x in arr]
            cases_ua.append(
                _typed_case(
                    ["i32", "i32"],
                    "i32",
                    [0, len(arr)],
                    sum(mut),
                    memory_hex=_pack_u8(arr),
                    expect_memory_hex=_pack_u8(mut),
                    read_memory_len=len(mut),
                )
            )
        _add_mem(
            f"v82_mem_u8_addmod_{add_k}",
            (
                f"Add {add_k} modulo 256 in-place to every byte in slice (base_ptr, len) "
                f"and return the updated byte sum."
            ),
            ["i32", "i32"],
            "i32",
            ["i32", "i32", "i32", "i32"],
            toks_ua,
            cases_ua,
        )

    for lo_b, hi_b in ((10, 120), (20, 200), (32, 126), (50, 180), (64, 192), (0, 150)):
        toks_uc = [
            *_for_lt(
                3,
                [_g(1)],
                [
                    _g(0),
                    _g(3),
                    "i32_add",
                    _s(4),
                    _g(4),
                    "i32_load8_u_0",
                    _s(5),
                    _g(5),
                    *_c(lo_b),
                    _g(5),
                    *_c(lo_b),
                    "i32_gt_u",
                    "select",
                    _s(5),
                    _g(5),
                    *_c(hi_b),
                    _g(5),
                    *_c(hi_b),
                    "i32_lt_u",
                    "select",
                    _s(5),
                    _g(4),
                    _g(5),
                    "i32_store8_0",
                    _g(2),
                    _g(5),
                    "i32_add",
                    _s(2),
                ],
            ),
            _g(2),
            "return",
        ]
        cases_uc = []
        for arr in u8_arrays:
            mut = [max(lo_b, min(hi_b, x & 0xFF)) for x in arr]
            cases_uc.append(
                _typed_case(
                    ["i32", "i32"],
                    "i32",
                    [0, len(arr)],
                    sum(mut),
                    memory_hex=_pack_u8(arr),
                    expect_memory_hex=_pack_u8(mut),
                    read_memory_len=len(mut),
                )
            )
        _add_mem(
            f"v82_mem_u8_clamp_{lo_b}_{hi_b}",
            (
                f"Clamp each unsigned byte in slice (base_ptr, len) in-place into "
                f"[{lo_b}, {hi_b}] and return the clamped sum."
            ),
            ["i32", "i32"],
            "i32",
            ["i32", "i32", "i32", "i32"],
            toks_uc,
            cases_uc,
        )

    # E3c. i32 in-place clamp [lo, hi] and negate-negative (abs in-place)
    for lo_i, hi_i in ((-5, 10), (0, 20), (-10, 5), (-3, 12), (2, 18), (-8, 8)):
        toks_ic = [
            *_for_lt(
                3,
                [_g(1)],
                [
                    _g(0),
                    _g(3),
                    "i32_const_2",
                    "i32_shl",
                    "i32_add",
                    _s(4),
                    _g(4),
                    "i32_load_0",
                    _s(5),
                    _g(5),
                    *_c(lo_i),
                    _g(5),
                    *_c(lo_i),
                    "i32_gt_s",
                    "select",
                    _s(5),
                    _g(5),
                    *_c(hi_i),
                    _g(5),
                    *_c(hi_i),
                    "i32_lt_s",
                    "select",
                    _s(5),
                    _g(4),
                    _g(5),
                    "i32_store_0",
                    _g(2),
                    _g(5),
                    "i32_add",
                    _s(2),
                ],
            ),
            _g(2),
            "return",
        ]
        cases_ic = []
        for arr in i32_arrays:
            mut = [max(lo_i, min(hi_i, _i32(x))) for x in arr]
            cases_ic.append(
                _typed_case(
                    ["i32", "i32"],
                    "i32",
                    [0, len(arr)],
                    _i32(sum(mut)),
                    memory_hex=_pack_i32(arr),
                    expect_memory_hex=_pack_i32(mut),
                    read_memory_len=len(mut) * 4,
                )
            )
        _add_mem(
            f"v82_mem_i32_clamp_{lo_i}_{hi_i}",
            (
                f"Clamp each signed i32 element in slice (base_ptr, count) in-place into "
                f"[{lo_i}, {hi_i}] and return the clamped sum."
            ),
            ["i32", "i32"],
            "i32",
            ["i32", "i32", "i32", "i32"],
            toks_ic,
            cases_ic,
        )

    # E3d. i64 threshold count and XOR fold
    for thr64 in (-10, -2, 0, 5, 10, 25, 1000):
        toks_c64 = [
            *_for_lt(
                3,
                [_g(1)],
                [
                    _g(0),
                    _g(3),
                    "i32_const_3",
                    "i32_shl",
                    "i32_add",
                    "i64_load_0",
                    *_c_i64(thr64),
                    "i64_gt_s",
                    "if_void",
                    _g(2),
                    "i32_const_1",
                    "i32_add",
                    _s(2),
                    "end",
                ],
            ),
            _g(2),
            "return",
        ]
        cases_c64 = [
            _typed_case(
                ["i32", "i32"],
                "i32",
                [0, len(arr)],
                sum(1 for x in arr if x > thr64),
                memory_hex=_pack_i64(arr),
            )
            for arr in i64_arrays
        ]
        _add_mem(
            f"v82_mem_i64_cnt_gt_{thr64}",
            (
                f"Count signed i64 elements in memory slice (base_ptr, count) that are "
                f"strictly greater than {thr64}."
            ),
            ["i32", "i32"],
            "i32",
            ["i32", "i32"],
            toks_c64,
            cases_c64,
        )

    # E4. 2-pointer in-place reverse (u8 & i32) with expect_memory_hex!
    toks_rev_u8 = [
        "i32_const_0",
        _s(2),
        _g(1),
        "i32_const_1",
        "i32_sub",
        _s(3),
        "loop_void",
        _g(2),
        _g(3),
        "i32_lt_s",
        "if_void",
        _g(0),
        _g(2),
        "i32_add",
        "i32_load8_u_0",
        _s(4),
        _g(0),
        _g(3),
        "i32_add",
        "i32_load8_u_0",
        _s(5),
        _g(0),
        _g(2),
        "i32_add",
        _g(5),
        "i32_store8_0",
        _g(0),
        _g(3),
        "i32_add",
        _g(4),
        "i32_store8_0",
        _g(2),
        "i32_const_1",
        "i32_add",
        _s(2),
        _g(3),
        "i32_const_1",
        "i32_sub",
        _s(3),
        "i32_const_1",
        "br_if_1",
        "end",
        "end",
        _g(1),
        "return",
    ]
    cases_rev_u8 = [
        _typed_case(
            ["i32", "i32"],
            "i32",
            [0, len(arr)],
            len(arr),
            memory_hex=_pack_u8(arr),
            expect_memory_hex=_pack_u8(list(reversed(arr))),
            read_memory_len=len(arr),
        )
        for arr in u8_arrays
    ]
    _add_mem(
        "v82_mem_u8_reverse_ip",
        "Reverse byte slice (base_ptr, len) in-place using two pointers and return len.",
        ["i32", "i32"],
        "i32",
        ["i32", "i32", "i32", "i32"],
        toks_rev_u8,
        cases_rev_u8,
    )

    toks_rev_i32 = [
        "i32_const_0",
        _s(2),
        _g(1),
        "i32_const_1",
        "i32_sub",
        _s(3),
        "loop_void",
        _g(2),
        _g(3),
        "i32_lt_s",
        "if_void",
        _g(0),
        _g(2),
        "i32_const_2",
        "i32_shl",
        "i32_add",
        _s(4),
        _g(0),
        _g(3),
        "i32_const_2",
        "i32_shl",
        "i32_add",
        _s(5),
        _g(4),
        "i32_load_0",
        _s(6),
        _g(4),
        _g(5),
        "i32_load_0",
        "i32_store_0",
        _g(5),
        _g(6),
        "i32_store_0",
        _g(2),
        "i32_const_1",
        "i32_add",
        _s(2),
        _g(3),
        "i32_const_1",
        "i32_sub",
        _s(3),
        "i32_const_1",
        "br_if_1",
        "end",
        "end",
        _g(1),
        "return",
    ]
    cases_rev_i32 = [
        _typed_case(
            ["i32", "i32"],
            "i32",
            [0, len(arr)],
            len(arr),
            memory_hex=_pack_i32(arr),
            expect_memory_hex=_pack_i32(list(reversed(arr))),
            read_memory_len=len(arr) * 4,
        )
        for arr in i32_arrays
    ]
    _add_mem(
        "v82_mem_i32_reverse_ip",
        "Reverse signed i32 slice (base_ptr, count) in-place using two pointers and return count.",
        ["i32", "i32"],
        "i32",
        ["i32", "i32", "i32", "i32", "i32"],
        toks_rev_i32,
        cases_rev_i32,
    )

    # E5. Adjacent-pair scans (strictly increasing pairs, max adjacent diff)
    for cmp_op, desc, fn in (
        ("i32_gt_s", "strictly increasing", lambda a, b: b > a),
        ("i32_lt_s", "strictly decreasing", lambda a, b: b < a),
        ("i32_eq", "equal", lambda a, b: b == a),
        ("i32_ne", "distinct", lambda a, b: b != a),
    ):
        toks_adj = [
            _g(1),
            "i32_const_1",
            "i32_le_s",
            "if_i32",
            "i32_const_0",
            "else",
            "i32_const_1",
            _s(3),
            "loop_void",
            _g(3),
            _g(1),
            "i32_lt_s",
            "if_void",
            _g(0),
            _g(3),
            "i32_const_2",
            "i32_shl",
            "i32_add",
            "i32_load_0",
            _g(0),
            _g(3),
            "i32_const_1",
            "i32_sub",
            "i32_const_2",
            "i32_shl",
            "i32_add",
            "i32_load_0",
            cmp_op,
            "if_void",
            _g(2),
            "i32_const_1",
            "i32_add",
            _s(2),
            "end",
            _g(3),
            "i32_const_1",
            "i32_add",
            _s(3),
            "i32_const_1",
            "br_if_1",
            "end",
            "end",
            _g(2),
            "end",
            "return",
        ]
        adj_sets = [
            [1, 3, 3, 2, 5, 8],
            [9, 7, 5, 5, 2],
            [4, 4, 4, 4],
            [10],
            [],
            [-5, -2, 0, 1, 1, -3],
        ]
        cases_adj = [
            _typed_case(
                ["i32", "i32"],
                "i32",
                [0, len(arr)],
                sum(1 for i in range(1, len(arr)) if fn(arr[i - 1], arr[i])),
                memory_hex=_pack_i32(arr),
            )
            for arr in adj_sets
        ]
        _add_mem(
            f"v82_mem_i32_adj_{cmp_op}",
            f"Count adjacent element pairs (a[i-1], a[i]) in i32 slice (base_ptr, count) that are {desc}.",
            ["i32", "i32"],
            "i32",
            ["i32", "i32"],
            toks_adj,
            cases_adj,
        )

    # E6. Early-exit find (first index where elem == target / >= target / > target / <= target)
    for op, label, pred in (
        ("i32_eq", "equals", lambda v, t: v == t),
        ("i32_ge_s", "is at least", lambda v, t: v >= t),
        ("i32_gt_s", "exceeds", lambda v, t: v > t),
        ("i32_lt_s", "is below", lambda v, t: v < t),
    ):
        toks_find = [
            "i32_const_-1",
            _s(4),
            "i32_const_0",
            _s(3),
            "block_void",
            "loop_void",
            _g(3),
            _g(1),
            "i32_ge_s",
            "br_if_1",
            _g(0),
            _g(3),
            "i32_const_2",
            "i32_shl",
            "i32_add",
            "i32_load_0",
            _g(2),
            op,
            "if_void",
            _g(3),
            _s(4),
            "i32_const_1",
            "br_if_2",
            "end",
            _g(3),
            "i32_const_1",
            "i32_add",
            _s(3),
            "i32_const_1",
            "br_if_0",
            "end",
            "end",
            _g(4),
            "return",
        ]
        find_cases_raw = [
            ([10, 20, 30, 40], 30),
            ([10, 20, 30, 40], 99),
            ([-5, 0, 5, 10], 0),
            ([7, 7, 7], 7),
            ([3], 1),
            ([], 5),
        ]
        cases_f = []
        for arr, tgt in find_cases_raw:
            ans = next((i for i, v in enumerate(arr) if pred(v, tgt)), -1)
            cases_f.append(
                _typed_case(
                    ["i32", "i32", "i32"], "i32", [0, len(arr), tgt], ans, memory_hex=_pack_i32(arr)
                )
            )
        _add_mem(
            f"v82_mem_i32_find_{op}",
            (
                f"Scan i32 slice (base_ptr, count) with early exit and return the first index "
                f"whose value {label} target, or -1 if none matches."
            ),
            ["i32", "i32", "i32"],
            "i32",
            ["i32", "i32"],
            toks_find,
            cases_f,
        )

    # E7. Classic bit & loop idioms (~120 specs)
    # x & -x (isolate lowest set bit)
    for post_op, post_desc, post_toks, post_fn in (
        ("raw", "lowest set bit (x & -x)", [], lambda v: v),
        ("ctz", "trailing zero count of lowest set bit", ["i32_ctz"], lambda v: _ctz32(v)),
        (
            "sub1",
            "mask of all trailing zeros below lowest set bit ((x & -x) - 1)",
            ["i32_const_1", "i32_sub"],
            lambda v: _i32(v - 1),
        ),
        ("xor", "input with lowest set bit cleared (x ^ (x & -x))", [], lambda v: v),
    ):
        for sh in (0, 1, 2, 3, 4):
            if post_op == "xor":
                toks = [_g(0), _g(0), "i32_const_0", _g(0), "i32_sub", "i32_and", "i32_xor"]
                if sh:
                    toks.extend([*_c(sh), "i32_shr_u"])
                toks.append("return")

                def fn(x: int, s: int = sh) -> int:
                    return _i32((_u32(x) ^ _u32(x & -x)) >> s)
            else:
                toks = [_g(0), "i32_const_0", _g(0), "i32_sub", "i32_and", *post_toks]
                if sh:
                    toks.extend([*_c(sh), "i32_add"])
                toks.append("return")

                def fn(x: int, pf: Any = post_fn, s: int = sh) -> int:
                    return _i32(pf(_i32(x & -x)) + s)

            xs = [0, 1, 2, 6, 12, 24, 40, 1024, -16]
            cases = [_typed_case(["i32"], "i32", [x], fn(x)) for x in xs]
            _add_idiom(
                f"v82_idiom_lsb_{post_op}_{sh}",
                f"Compute {post_desc} for x"
                + (
                    f" shifted right unsigned by {sh}."
                    if (post_op == "xor" and sh)
                    else (f" plus {sh}." if sh else ".")
                ),
                ["i32"],
                [],
                toks,
                cases,
            )

    # Kernighan bit-clear: x & (x - 1) and full loop variants
    for k_steps in (1, 2, 3):
        toks_kc = [_g(0)]
        for _ in range(k_steps):
            toks_kc = [*toks_kc, _s(1), _g(1), _g(1), "i32_const_1", "i32_sub", "i32_and"]
        toks_kc.append("return")
        xs = [0, 1, 3, 7, 15, 29, 0xFF, 0x155]

        def _kc_fn(x: int, steps: int = k_steps) -> int:
            cur = _u32(x)
            for _ in range(steps):
                cur = (cur & (cur - 1)) & 0xFFFFFFFF
            return _i32(cur)

        cases = [_typed_case(["i32"], "i32", [x], _kc_fn(x)) for x in xs]
        _add_idiom(
            f"v82_idiom_kern_clear_{k_steps}",
            f"Clear the lowest set 1-bit of x exactly {k_steps} time(s) using x = x & (x - 1).",
            ["i32"],
            ["i32"],
            toks_kc,
            cases,
        )

    # Kernighan loop: count set bits with multiplier/offset
    for mult, off in ((1, 0), (2, 1), (3, 0), (1, 10), (4, -1), (5, 2)):
        toks_kl = [
            _g(0),
            _s(1),
            "loop_void",
            _g(1),
            "if_void",
            _g(1),
            _g(1),
            "i32_const_1",
            "i32_sub",
            "i32_and",
            _s(1),
            _g(2),
            "i32_const_1",
            "i32_add",
            _s(2),
            "i32_const_1",
            "br_if_1",
            "end",
            "end",
            _g(2),
            *_c(mult),
            "i32_mul",
            *_c(off),
            "i32_add",
            "return",
        ]
        xs = [0, 1, 2, 7, 15, 42, 255, 0x10101]
        cases = [_typed_case(["i32"], "i32", [x], _i32(_popcnt32(x) * mult + off)) for x in xs]
        _add_idiom(
            f"v82_idiom_kern_loop_{mult}_{off}",
            (
                f"Count set bits in x using Kernighan's loop (x &= x - 1 until zero), "
                f"then return count * {mult} + ({off})."
            ),
            ["i32"],
            ["i32", "i32"],
            toks_kl,
            cases,
        )

    # Nibble swaps (8-bit, 16-bit, 32-bit)
    for bits in (8, 16):
        if bits == 8:
            toks_ns = [
                _g(0),
                *_c(0x0F),
                "i32_and",
                "i32_const_4",
                "i32_shl",
                _g(0),
                *_c(0xF0),
                "i32_and",
                "i32_const_4",
                "i32_shr_u",
                "i32_or",
                "return",
            ]

            def fn_ns(x: int) -> int:
                return _i32(((x & 0x0F) << 4) | ((x & 0xF0) >> 4))

            xs = [0x00, 0x12, 0x3A, 0xF0, 0x0F, 0xAB, 0xFF]
        else:
            toks_ns = [
                _g(0),
                *_c(0x0F0F),
                "i32_and",
                "i32_const_4",
                "i32_shl",
                _g(0),
                *_c(0xF0F0),
                "i32_and",
                "i32_const_4",
                "i32_shr_u",
                "i32_or",
                "return",
            ]

            def fn_ns(x: int) -> int:
                return _i32(((x & 0x0F0F) << 4) | ((x & 0xF0F0) >> 4))

            xs = [0x0000, 0x1234, 0xABCD, 0x0F0F, 0xF0F0, 0x5A3C]
        cases_ns = [_typed_case(["i32"], "i32", [x], fn_ns(x)) for x in xs]
        _add_idiom(
            f"v82_idiom_nibble_swap_{bits}",
            f"Swap the high and low 4-bit nibbles inside each byte of a {bits}-bit masked integer.",
            ["i32"],
            [],
            toks_ns,
            cases_ns,
        )

    # bit_length(x) = 32 - clz(x) (returns 0 for 0) with optional offset/scale
    for mult, add_v in ((1, 0), (1, 1), (2, 0), (4, 0), (1, -1), (8, 0)):
        toks_bl = [
            *_c(32),
            _g(0),
            "i32_clz",
            "i32_sub",
            *_c(mult),
            "i32_mul",
            *_c(add_v),
            "i32_add",
            "return",
        ]
        xs = [0, 1, 2, 3, 7, 8, 255, 1024, 65535]
        cases_bl = [
            _typed_case(["i32"], "i32", [x], _i32((32 - _clz32(x)) * mult + add_v)) for x in xs
        ]
        _add_idiom(
            f"v82_idiom_bitlen_{mult}_{add_v}",
            (
                f"Compute unsigned 32-bit bit_length (32 - clz(x), yielding 0 for x = 0), "
                f"multiplied by {mult} plus ({add_v})."
            ),
            ["i32"],
            [],
            toks_bl,
            cases_bl,
        )

    # Overflow-safe midpoints (bitwise unsigned, unsigned diff, signed diff)
    for off in (0, 1, 2, 4, 10):
        # (a & b) + ((a ^ b) >>u 1) + off
        toks_mp1 = [
            _g(0),
            _g(1),
            "i32_and",
            _g(0),
            _g(1),
            "i32_xor",
            "i32_const_1",
            "i32_shr_u",
            "i32_add",
            *_c(off),
            "i32_add",
            "return",
        ]
        pairs = [(0, 0), (2, 8), (5, 10), (100, 200), (1000, 3001), (0x40000000, 0x40000010)]
        cases_mp1 = [
            _typed_case(
                ["i32", "i32"],
                "i32",
                [a, b],
                _i32((_u32(a & b) + ((_u32(a ^ b)) >> 1)) + off),
            )
            for a, b in pairs
        ]
        _add_idiom(
            f"v82_idiom_mid_bit_{off}",
            (
                "Compute overflow-safe unsigned midpoint (a & b) + ((a ^ b) >>> 1)"
                + (f" + {off}." if off else ".")
            ),
            ["i32", "i32"],
            [],
            toks_mp1,
            cases_mp1,
        )

        # lo + ((hi - lo) >>u 1) + off
        toks_mp2 = [
            _g(0),
            _g(1),
            _g(0),
            "i32_sub",
            "i32_const_1",
            "i32_shr_u",
            "i32_add",
            *_c(off),
            "i32_add",
            "return",
        ]
        cases_mp2 = [
            _typed_case(
                ["i32", "i32"],
                "i32",
                [lo, hi],
                _i32(lo + ((_u32(hi - lo)) >> 1) + off),
            )
            for lo, hi in pairs
        ]
        _add_idiom(
            f"v82_idiom_mid_u_{off}",
            (
                "Compute overflow-safe midpoint lo + ((hi - lo) >>> 1)"
                + (f" + {off}." if off else ".")
            ),
            ["i32", "i32"],
            [],
            toks_mp2,
            cases_mp2,
        )

    # E7b. ctz variants: ctz(x ^ y), ctz(x | y), ctz(x & y), ctz(x + c)
    for op, desc, fn in (
        ("i32_xor", "x ^ y", lambda a, b: _ctz32(a ^ b)),
        ("i32_or", "x | y", lambda a, b: _ctz32(a | b)),
        ("i32_and", "x & y", lambda a, b: _ctz32(a & b)),
        ("i32_add", "x + y", lambda a, b: _ctz32(_i32(a + b))),
    ):
        for bias in (0, 1, 2, 4, 8):
            toks_cz = [_g(0), _g(1), op, "i32_ctz"]
            if bias:
                toks_cz.extend([*_c(bias), "i32_add"])
            toks_cz.append("return")
            pairs_cz = [(0, 0), (1, 0), (6, 2), (12, 4), (40, 8), (0x100, 0x200), (0xFF, 0x0F)]
            cases_cz = [
                _typed_case(["i32", "i32"], "i32", [a, b], _i32(fn(a, b) + bias))
                for a, b in pairs_cz
            ]
            _add_idiom(
                f"v82_idiom_ctz_{op}_{bias}",
                f"Compute trailing zero count ctz({desc})" + (f" plus {bias}." if bias else "."),
                ["i32", "i32"],
                [],
                toks_cz,
                cases_cz,
            )

    # E7c. Signed overflow-safe midpoint: a + ((b - a) >>s 1) + off
    for off in (0, 1, 3, 5, 7, 12):
        toks_mps = [
            _g(0),
            _g(1),
            _g(0),
            "i32_sub",
            "i32_const_1",
            "i32_shr_s",
            "i32_add",
            *_c(off),
            "i32_add",
            "return",
        ]
        pairs_mps = [(-10, 10), (-100, -20), (0, 0), (5, 11), (1000, 3000), (-50, 75)]
        cases_mps = [
            _typed_case(
                ["i32", "i32"],
                "i32",
                [a, b],
                _i32(a + (_i32(b - a) >> 1) + off),
            )
            for a, b in pairs_mps
        ]
        _add_idiom(
            f"v82_idiom_mid_s_{off}",
            "Compute signed overflow-safe midpoint a + ((b - a) >>s 1)"
            + (f" + {off}." if off else "."),
            ["i32", "i32"],
            [],
            toks_mps,
            cases_mps,
        )

    return specs


def build_v82_specs(seed: int = 82) -> list[dict[str, Any]]:
    """Return all pure v8.2 targeted spec dicts (CPU-only, no Wasmtime needed)."""
    rng = random.Random(seed)
    items = (
        _build_bucket_a_prose(rng)
        + _build_bucket_b_constants(rng)
        + _build_bucket_c_long(rng)
        + _build_bucket_d_compositional(rng)
        + _build_bucket_e_mem_and_idioms(rng)
    )
    return items


def build_and_verify_v82_rows(
    *,
    seed: int = 82,
    limit: int | None = None,
    eval_296_path: Path | None = None,
    extra_exclude_jsonl: list[Path] | None = None,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """Build, collision-audit, leak-filter, and `_vc_py` Wasmtime-verify all v8.2 rows."""
    t0 = time.perf_counter()
    raw_specs = build_v82_specs(seed=seed)
    if limit is not None:
        raw_specs = raw_specs[: max(1, int(limit))]

    coll_rep = audit_prompt_collisions(raw_specs)
    assert coll_rep["colliding_norm_prompts"] == 0, f"Pre-dedup collisions found: {coll_rep}"

    guards = load_benchmark_guards(
        eval_296_path=eval_296_path, extra_jsonl_paths=extra_exclude_jsonl
    )

    pre_ok: list[dict[str, Any]] = []
    drops: Counter[str] = Counter()
    seen_np: set[str] = set()
    for sp in raw_specs:
        toks = sp["tok_names"]
        if not toks or len(toks) > 124:
            drops[f"{sp['source']}:len"] += 1
            continue
        if any(t not in TYPED_NAME_TO_ID for t in toks):
            drops[f"{sp['source']}:vocab"] += 1
            continue
        if len(sp["cases"]) < 6 or _distinct_expect_count(sp["cases"]) < 2:
            drops[f"{sp['source']}:cases"] += 1
            continue
        for pr in sp["prompts"]:
            row = {
                "category": sp["category"],
                "family": sp["family"],
                "prompt": pr.strip(),
                "param_types": list(sp["param_types"]),
                "result_type": sp["result_type"],
                "locals": list(sp["locals"]),
                "has_memory": bool(sp["has_memory"]),
                "helpers": list(sp["helpers"]),
                "imports": list(sp["imports"]),
                "tok_names": list(toks),
                "cases": list(sp["cases"]),
                "source": sp["source"],
            }
            if _est_prompt_tokens(row) > 160:
                drops[f"{sp['source']}:prompt_len"] += 1
                continue
            leak = check_benchmark_leak(row, guards)
            if leak is not None:
                drops[f"{sp['source']}:leak_{leak}"] += 1
                continue
            np_ = norm_prompt_exact(row["prompt"])
            if np_ in seen_np:
                drops[f"{sp['source']}:dup_prompt"] += 1
                continue
            seen_np.add(np_)
            pre_ok.append(row)

    accel = AccelBackend()
    verified: list[dict[str, Any]] = []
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
                "imports": list(r["imports"] or []),
                "max_body_tokens": 128,
                "max_control_depth": 6,
                "prefix_names": r["tok_names"],
                "decode": True,
            }
            for r in chunk
        ]
        m_resps = accel.mask_step_batch(m_reqs)
        ev_items: list[dict[str, Any]] = []
        ev_reqs: list[dict[str, Any]] = []
        for r, mr in zip(chunk, m_resps, strict=True):
            inner = mr.get("result") if isinstance(mr.get("result"), dict) else mr
            mod = inner.get("module") if isinstance(inner, dict) else None
            if not mr.get("ok") or not isinstance(mod, dict):
                drops[f"{r['source']}:mask"] += 1
                continue
            if r["helpers"]:
                mod = {**mod, "helpers": list(r["helpers"])}
            if r["imports"]:
                mod = {**mod, "imports": list(r["imports"])}
            ev_items.append(r)
            ev_reqs.append({"ir": mod, "cases": r["cases"], "fuel": 300_000})

        if not ev_reqs:
            continue
        ev_resps = accel.eval_cases_batch(ev_reqs)
        for r, ev in zip(ev_items, ev_resps, strict=True):
            if not ev.get("all_passed") or ev.get("trapped"):
                drops[f"{r['source']}:wasm"] += 1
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
                    "imports": r["imports"],
                    "tok_names": r["tok_names"],
                    "ids": ids,
                    "cases": r["cases"],
                    "hidden_cases": r["cases"],
                    "source": r["source"],
                    "raw_len": len(ids),
                    "macro_len": len(ids),
                }
            )

    summary = {
        "seed": seed,
        "raw_specs": len(raw_specs),
        "pre_dedup_collisions": coll_rep["colliding_norm_prompts"],
        "verified_rows": len(verified),
        "by_source": dict(sorted(Counter(r["source"] for r in verified).items())),
        "by_category": dict(sorted(Counter(r["category"] for r in verified).items())),
        "drops": dict(sorted(drops.items())),
        "eval_bundle_296_loaded": guards["eval_bundle_296_loaded"],
        "elapsed_sec": round(time.perf_counter() - t0, 2),
    }
    return verified, summary


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--seed", type=int, default=82)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--summary-out", type=Path, default=None)
    ap.add_argument("--eval-296", type=Path, default=None)
    ap.add_argument("--exclude-jsonl", type=Path, nargs="*", default=[])
    ap.add_argument("--limit", type=int, default=None)
    args = ap.parse_args()

    rows, summary = build_and_verify_v82_rows(
        seed=args.seed,
        limit=args.limit,
        eval_296_path=args.eval_296,
        extra_exclude_jsonl=list(args.exclude_jsonl or []),
    )
    args.out.parent.mkdir(parents=True, exist_ok=True)
    with args.out.open("w", encoding="utf-8") as fh:
        for r in rows:
            fh.write(json.dumps(r, separators=(",", ":")) + "\n")
    summary["sha256_16"] = hashlib.sha256(args.out.read_bytes()).hexdigest()[:16]
    text = json.dumps(summary, indent=2)
    if args.summary_out is not None:
        args.summary_out.parent.mkdir(parents=True, exist_ok=True)
        args.summary_out.write_text(text + "\n", encoding="utf-8")
    print(text)


if __name__ == "__main__":
    main()
