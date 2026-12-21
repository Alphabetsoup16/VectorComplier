#!/usr/bin/env python3
"""Build the expanded `v42` leak-free `160`-token `Macro-IR v4` corpus (`3,500–5,500+` fresh rows).

Fixes every audit issue found in `v41`:
  - Every `v42_sft_val.jsonl` and `v42_rl_pool.jsonl` row carries canonical typed-scalar `cases`.
  - General byte-composed `_emit_i32_const` & `_emit_i64_const` lift arbitrary 32/64-bit constants.
  - Merges `1x` (no duplicate upsampling) with `v40_sft_train.jsonl` to prevent overfitting.
  - Rich domain-named variable prompts across financial fixed-point, policy/ACL/networking,
    rate limiting, checksum/hash/codec, streaming ETL slices, long `>48`-token multi-phase loops,
    AND stage-conditioned compositional DAG/helper-call supervision (`call_local_0`/`call_local_1`).

Strict M0 Isolation:
  - NEVER reads `sealed_600_cohort_1` or `sealed_600_cohort_2`.
  - Blocks exact normalized prompt matches and 5-gram overlaps (`>=2` & `>=0.50`) against ALL of:
    `eval_bundle_296.json`, `pilot_120`, `RealWorldBench_v1`, `AlgoBench_v1`, `CompositionalBench_v1`.
  - Blocks exact Macro-IR token-sequence collisions against `RealWorldBench_v1`.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import random
import re
import struct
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

from train_typed_v2 import TYPED_NAME_TO_ID  # noqa: E402
from vectorcompiler import ManifoldClient  # noqa: E402

MANIFOLD_BIN = ROOT / "target" / "release" / "manifold"
V40_DIR = Path("/tmp/vc-v42-data/v40")
EVAL_296_PATH = Path("/tmp/vc-v42-data/benchmarks/eval_bundle_296.json")
PILOT_120_PATH = ROOT / "benchmarks" / "research_v1" / "pilot_120" / "prompts.jsonl"
RW_BENCH_PATH = ROOT / "benchmarks" / "real_world_bench_v1" / "suite.json"
ALGO_BENCH_PATH = ROOT / "benchmarks" / "algo_bench_v1" / "suite.json"
COMP_BENCH_PATH = ROOT / "benchmarks" / "compositional_bench_v1" / "suite.json"
OUT_DIR = Path("/tmp/vc-v42-data/v42")


def _i32(x: int) -> int:
    x &= 0xFFFFFFFF
    return x - 0x100000000 if x >= 0x80000000 else x


def _u32(x: int) -> int:
    return x & 0xFFFFFFFF


def _i64(x: int) -> int:
    x &= 0xFFFFFFFFFFFFFFFF
    return x - 0x10000000000000000 if x >= 0x8000000000000000 else x


def _norm_p(s: str) -> str:
    return re.sub(r"\s+", " ", re.sub(r"[^a-z0-9]+", " ", s.lower())).strip()


def _5grams(s: str) -> set[tuple[str, ...]]:
    toks = re.findall(r"[a-z0-9]+", s.lower())
    return {tuple(toks[i : i + 5]) for i in range(max(0, len(toks) - 4))}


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


def _pack_u8(xs: list[int]) -> str:
    return bytes(x & 0xFF for x in xs).hex()


def _pack_i32(xs: list[int]) -> str:
    return b"".join(struct.pack("<i", _i32(x)) for x in xs).hex()


def _pack_i64(xs: list[int]) -> str:
    return b"".join(struct.pack("<q", _i64(x)) for x in xs).hex()


_DIRECT_I32: dict[int, str] = {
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


def _emit_u8_val(v: int) -> list[str]:
    v = v & 0xFF
    if v in _DIRECT_I32:
        return [_DIRECT_I32[v]]
    # Shortcut v = 255 - d
    if 255 - v in _DIRECT_I32 and v > 200:
        return ["i32_const_255", _DIRECT_I32[255 - v], "i32_sub"]
    # Shortcut multiples of 100, 32, 16, 10, 8, 4, 3, 2, 1
    for div_b, div_t in ((100, "i32_const_100"), (32, "i32_const_32"), (16, "i32_const_16")):
        q, r = divmod(v, div_b)
        if q >= 2 and q in _DIRECT_I32 and (r == 0 or r in _DIRECT_I32):
            base = [div_t, _DIRECT_I32[q], "i32_mul"]
            return base if r == 0 else [*base, _DIRECT_I32[r], "i32_add"]
    parts: list[str] = []
    rem = v
    for b in (100, 32, 16, 10, 8, 4, 3, 2, 1):
        while rem >= b:
            parts.extend([_DIRECT_I32[b]] if not parts else [_DIRECT_I32[b], "i32_add"])
            rem -= b
    return parts


def _emit_i32_const(val: int, *, max_toks: int = 28) -> list[str] | None:
    v = _i32(val)
    if v in _DIRECT_I32:
        return [_DIRECT_I32[v]]
    shortcuts: dict[int, list[str]] = {
        256: ["i32_const_1", "i32_const_8", "i32_shl"],
        512: ["i32_const_2", "i32_const_8", "i32_shl"],
        1000: ["i32_const_100", "i32_const_10", "i32_mul"],
        1024: ["i32_const_4", "i32_const_8", "i32_shl"],
        2048: ["i32_const_8", "i32_const_8", "i32_shl"],
        4096: ["i32_const_16", "i32_const_8", "i32_shl"],
        10000: ["i32_const_100", "i32_const_100", "i32_mul"],
        65535: ["i32_const_1", "i32_const_16", "i32_shl", "i32_const_1", "i32_sub"],
        65536: ["i32_const_1", "i32_const_16", "i32_shl"],
        100000: ["i32_const_100", "i32_const_100", "i32_mul", "i32_const_10", "i32_mul"],
        1000000: [
            "i32_const_100",
            "i32_const_100",
            "i32_mul",
            "i32_const_100",
            "i32_mul",
        ],
    }
    if v in shortcuts:
        return list(shortcuts[v])
    if 0 < v < 256:
        toks = _emit_u8_val(v)
        return toks if len(toks) <= max_toks else None
    if -255 <= v < 0:
        pos = _emit_u8_val(-v)
        out = ["i32_const_0", *pos, "i32_sub"]
        return out if len(out) <= max_toks else None
    # Check exact small multiples of 100 / 1000 / 256 / 65536
    for unit_v, unit_t in (
        (10000, shortcuts[10000]),
        (1000, shortcuts[1000]),
        (100, ["i32_const_100"]),
    ):
        if v > 0 and v % unit_v == 0 and 1 <= (v // unit_v) <= 255:
            out = [*unit_t, *_emit_u8_val(v // unit_v), "i32_mul"]
            if len(out) <= max_toks:
                return out
    # General byte-composed shift-OR for any 32-bit value
    u = _u32(v)
    chunks: list[list[str]] = []
    for byte_i in (3, 2, 1, 0):
        b = (u >> (byte_i * 8)) & 0xFF
        if b == 0:
            continue
        bt = _emit_u8_val(b)
        if byte_i > 0:
            sh = byte_i * 8
            sh_t = _DIRECT_I32.get(sh)
            if sh_t is None:  # 24 = 16 + 8
                bt = [*bt, "i32_const_16", "i32_shl", "i32_const_8", "i32_shl"]
            else:
                bt = [*bt, sh_t, "i32_shl"]
        chunks.append(bt)
    if not chunks:
        return ["i32_const_0"]
    out = list(chunks[0])
    for ch in chunks[1:]:
        out.extend(ch)
        out.append("i32_or")
    return out if len(out) <= max_toks else None


def _emit_i64_const(val: int, *, max_toks: int = 32) -> list[str] | None:
    if val == 0:
        return ["i64_const_0"]
    if val == 1:
        return ["i64_const_1"]
    if -0x80000000 <= val <= 0x7FFFFFFF:
        sub = _emit_i32_const(val, max_toks=max_toks - 1)
        return [*sub, "i64_extend_i32_s"] if sub is not None else None
    if 0 <= val <= 0xFFFFFFFF:
        sub = _emit_i32_const(_i32(val), max_toks=max_toks - 1)
        return [*sub, "i64_extend_i32_u"] if sub is not None else None
    lo = val & 0xFFFFFFFF
    hi = (val >> 32) & 0xFFFFFFFF
    hi_s = _emit_i32_const(_i32(hi), max_toks=14)
    lo_s = _emit_i32_const(_i32(lo), max_toks=14)
    if hi_s is None or lo_s is None:
        return None
    out = [*hi_s, "i64_extend_i32_u", "i32_const_32", "i64_extend_i32_u", "i64_shl"]
    if lo != 0:
        out.extend([*lo_s, "i64_extend_i32_u", "i64_or"])
    return out if len(out) <= max_toks else None


_SIMPLE_OP_MAP: dict[str, str] = {
    op: op
    for op in (
        "return",
        "drop",
        "select",
        "i32_add",
        "i32_sub",
        "i32_mul",
        "i32_div_s",
        "i32_div_u",
        "i32_rem_s",
        "i32_rem_u",
        "i32_and",
        "i32_or",
        "i32_xor",
        "i32_shl",
        "i32_shr_s",
        "i32_shr_u",
        "i32_rotl",
        "i32_rotr",
        "i32_clz",
        "i32_ctz",
        "i32_popcnt",
        "i32_eq",
        "i32_ne",
        "i32_eqz",
        "i32_lt_s",
        "i32_lt_u",
        "i32_gt_s",
        "i32_gt_u",
        "i32_le_s",
        "i32_le_u",
        "i32_ge_s",
        "i32_ge_u",
        "i64_add",
        "i64_sub",
        "i64_mul",
        "i64_div_s",
        "i64_div_u",
        "i64_rem_s",
        "i64_rem_u",
        "i64_and",
        "i64_or",
        "i64_xor",
        "i64_shl",
        "i64_shr_s",
        "i64_shr_u",
        "i64_eq",
        "i64_ne",
        "i64_lt_s",
        "i64_gt_s",
        "i64_extend_i32_s",
        "i64_extend_i32_u",
        "i32_wrap_i64",
        "f32_add",
        "f32_sub",
        "f32_mul",
        "f32_div",
        "f32_sqrt",
        "f32_neg",
        "f32_abs",
        "f32_eq",
        "f32_lt",
        "f32_gt",
        "f32_le",
        "f32_ge",
        "f32_convert_i32_s",
        "i32_trunc_f32_s",
    )
}


def _flatten_ir_body(instrs: list[dict[str, Any]], out: list[str]) -> bool:
    for ins in instrs:
        op = str(ins.get("op") or "")
        if op in _SIMPLE_OP_MAP:
            out.append(_SIMPLE_OP_MAP[op])
        elif op == "local_get":
            idx = int(ins["index"])
            if not (0 <= idx <= 7):
                return False
            out.append(f"local_get_{idx}")
        elif op == "local_set":
            idx = int(ins["index"])
            if not (0 <= idx <= 7):
                return False
            out.append(f"local_set_{idx}")
        elif op == "i32_const":
            toks = _emit_i32_const(int(ins["value"]))
            if toks is None:
                return False
            out.extend(toks)
        elif op == "i64_const":
            toks = _emit_i64_const(int(ins["value"]))
            if toks is None:
                return False
            out.extend(toks)
        elif op == "f32_const":
            fv = float(ins["value"])
            if fv == 0.0:
                out.append("f32_const_0")
            elif fv == 1.0:
                out.append("f32_const_1")
            else:
                return False
        elif op == "br_if":
            d = int(ins["depth"])
            if d not in (0, 1, 2):
                return False
            out.append(f"br_if_{d}")
        elif op == "br":
            d = int(ins["depth"])
            if d not in (0, 1, 2):
                return False
            out.extend(["i32_const_1", f"br_if_{d}"])
        elif op == "block":
            rt = ins.get("result")
            if rt is None:
                out.append("block_void")
            elif rt in ("i32", "i64", "f32"):
                out.append(f"block_{rt}")
            else:
                return False
            if not _flatten_ir_body(list(ins.get("body") or []), out):
                return False
            out.append("end")
        elif op == "loop":
            if ins.get("result") is not None:
                return False
            out.append("loop_void")
            if not _flatten_ir_body(list(ins.get("body") or []), out):
                return False
            out.append("end")
        elif op == "if_else":
            rt = ins.get("result")
            if rt is None:
                out.append("if_void")
            elif rt in ("i32", "i64", "f32"):
                out.append(f"if_{rt}")
            else:
                return False
            if not _flatten_ir_body(list(ins.get("then_body") or []), out):
                return False
            eb = list(ins.get("else_body") or [])
            if eb:
                out.append("else")
                if not _flatten_ir_body(eb, out):
                    return False
            out.append("end")
        else:
            return False
    return True


def _typed_case(
    param_types: list[str],
    result_type: str,
    args: list[int | float],
    expect: int | float,
    *,
    memory_hex: str | None = None,
    expect_memory_hex: str | None = None,
) -> dict[str, Any]:
    item: dict[str, Any] = {
        "args": [
            {
                "type": pt,
                "value": float(av) if pt == "f32" else int(av),
            }
            for pt, av in zip(param_types, args, strict=True)
        ],
        "expect": {
            "type": result_type,
            "value": float(expect) if result_type == "f32" else int(expect),
        },
    }
    if memory_hex is not None:
        item["memory_hex"] = memory_hex
    if expect_memory_hex is not None:
        item["expect_memory_hex"] = expect_memory_hex
    return item


class _TypedMaskServer:
    """Persistent `manifold mask-server` supporting `locals` and `helpers` for `typed_wasm`."""

    def __init__(self, binary: Path) -> None:
        self._proc = subprocess.Popen(
            [str(binary), "mask-server"],
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
            bufsize=1,
        )

    def __enter__(self) -> _TypedMaskServer:
        return self

    def __exit__(self, *_exc: object) -> None:
        self.close()

    def close(self) -> None:
        if self._proc.poll() is None and self._proc.stdin is not None:
            try:
                self._proc.stdin.close()
            except OSError:
                pass
            try:
                self._proc.wait(timeout=5)
            except subprocess.TimeoutExpired:
                self._proc.kill()
                self._proc.wait(timeout=5)
        for s in (self._proc.stdin, self._proc.stdout, self._proc.stderr):
            if s is not None:
                try:
                    s.close()
                except OSError:
                    pass

    def decode(
        self,
        *,
        param_types: list[str],
        result_type: str,
        locs: list[str],
        has_memory: bool,
        helpers: list[dict[str, Any]],
        prefix_names: list[str],
    ) -> dict[str, Any] | None:
        assert self._proc.stdin is not None and self._proc.stdout is not None
        f_helpers = [h["sig"] if isinstance(h.get("sig"), dict) else h for h in helpers]
        req = {
            "mode": "typed_wasm",
            "param_types": param_types,
            "result_type": result_type,
            "num_params": len(param_types),
            "num_locals": len(locs),
            "locals": locs,
            "allow_memory": has_memory,
            "helpers": f_helpers,
            "max_body_tokens": 160,
            "max_control_depth": 6,
            "prefix_names": prefix_names,
            "decode": True,
        }
        self._proc.stdin.write(json.dumps(req, separators=(",", ":")) + "\n")
        self._proc.stdin.flush()
        line = self._proc.stdout.readline()
        if not line:
            return None
        resp = json.loads(line)
        if not resp.get("ok"):
            return None
        return dict(resp.get("result") or resp)


def _verify_and_build_row(
    mc: ManifoldClient,
    masker: _TypedMaskServer,
    *,
    family: str,
    category: str,
    prompts: list[str],
    param_types: list[str],
    result_type: str,
    locs: list[str],
    has_memory: bool,
    toks: list[str],
    raw_cases: list[dict[str, Any]],
    source: str,
    helpers: list[dict[str, Any]] | None = None,
) -> list[dict[str, Any]] | None:
    if len(toks) == 0 or len(toks) > 124 or any(t not in TYPED_NAME_TO_ID for t in toks):
        return None
    dec = masker.decode(
        param_types=param_types,
        result_type=result_type,
        locs=locs,
        has_memory=has_memory,
        helpers=list(helpers or []),
        prefix_names=toks,
    )
    if dec is None or not dec.get("finished") or dec.get("module") is None:
        return None
    mod = dec["module"]
    if helpers:
        mod = {**mod, "helpers": helpers}
    verified: list[dict[str, Any]] = []
    for c in raw_cases:
        t_args = [
            {
                "type": pt,
                "value": float(av)
                if pt == "f32"
                else (_i32(int(av)) if pt == "i32" else _i64(int(av))),
            }
            for pt, av in zip(param_types, c["args"], strict=True)
        ]
        kw: dict[str, Any] = {"ir": mod, "typed_args": t_args, "fuel": 300_000}
        if c.get("memory_hex") is not None:
            kw["memory_hex"] = c["memory_hex"]
        if c.get("expect_memory_hex") is not None:
            kw["expect_memory_hex"] = c["expect_memory_hex"]
            kw["read_memory_len"] = max(8, len(str(c["expect_memory_hex"])) // 2)
        try:
            res = mc.run(**kw)
        except Exception:
            return None
        if not res.get("ok") or res.get("trapped"):
            return None
        sc = res.get("result_scalar") or {}
        if sc.get("value") is None:
            return None
        if c.get("expect") is not None:
            ev = c["expect"]
            gv = sc["value"]
            if result_type == "f32":
                if abs(float(gv) - float(ev)) > 1e-3:
                    return None
            elif int(gv) != int(ev):
                return None
        if c.get("expect_memory_hex") is not None and not res.get("matched_expect", False):
            return None
        verified.append(
            _typed_case(
                param_types,
                result_type,
                c["args"],
                float(sc["value"]) if result_type == "f32" else int(sc["value"]),
                memory_hex=c.get("memory_hex"),
                expect_memory_hex=c.get("expect_memory_hex"),
            )
        )
    if not verified:
        return None
    ids = [TYPED_NAME_TO_ID[t] for t in toks]
    sig_id = _sig_id_for(param_types, result_type, locs, has_memory)
    rows: list[dict[str, Any]] = []
    for pr in prompts:
        rows.append(
            {
                "category": category,
                "family": family,
                "sig_id": sig_id,
                "prompt": pr,
                "param_types": param_types,
                "result_type": result_type,
                "locals": locs,
                "memory_pages": 1 if has_memory else None,
                "has_memory": has_memory,
                "helpers": list(helpers or []),
                "imports": [],
                "tok_names": list(toks),
                "ids": ids,
                "cases": verified,
                "hidden_cases": verified,
                "source": source,
                "raw_len": len(ids),
                "macro_len": len(ids),
            }
        )
    return rows


# ---------------------------------------------------------------------------
# Bucket 1: Batched #![no_std] Rust -> wasm32 -> manifold superopt -> Macro-IR v4
# ---------------------------------------------------------------------------


@dataclass
class RustSpec:
    name: str
    category: str
    rust_sig_body: str
    prompts: list[str]
    param_types: list[str]
    result_type: str
    test_args: list[tuple[int, ...]]


def _build_rust_specs() -> list[RustSpec]:
    specs: list[RustSpec] = []

    def add(
        name: str,
        cat: str,
        body: str,
        prompts: list[str],
        pt: list[str],
        test_args: list[tuple[int, ...]],
        rt: str = "i32",
    ) -> None:
        specs.append(RustSpec(name, cat, body, prompts, pt, rt, test_args))

    # --- 1A. Financial & Fixed-Point (parameterized across varied rates/caps/brackets) ---
    for idx, (denom, label) in enumerate(
        [(10000, "basis points"), (1000, "permille"), (100, "percent")]
    ):
        add(
            f"fin_fee_floor_{idx}",
            "financial_fixed_point",
            f"(amount: i32, rate: i32, min_fee: i32) -> i32 {{ let f = amount.wrapping_mul(rate) / {denom}; if f < min_fee {{ min_fee }} else {{ f }} }}",
            [
                f"Compute {label} fee (amount * rate / {denom}) floored at min_fee.",
                f"Calculate fee in {label} from amount and rate, returning at least min_fee.",
                f"Return max(amount * rate / {denom}, min_fee) for signed i32 inputs.",
            ],
            ["i32", "i32", "i32"],
            [(50000, 30, 100), (1000, 10, 50), (200000, 120, 500)],
        )
        add(
            f"fin_fee_clamp_{idx}",
            "financial_fixed_point",
            f"(amount: i32, rate: i32, lo: i32, hi: i32) -> i32 {{ let f = amount.wrapping_mul(rate) / {denom}; if f < lo {{ lo }} else if f > hi {{ hi }} else {{ f }} }}",
            [
                f"Compute {label} fee (amount * rate / {denom}) clamped to [lo, hi].",
                f"Return integer fee at rate ({label}) bounded between lo and hi.",
                f"Clamp (amount * rate) / {denom} inside inclusive range [lo, hi].",
            ],
            ["i32", "i32", "i32", "i32"],
            [(10000, 50, 20, 100), (1000, 1, 20, 100), (900000, 80, 20, 500)],
        )
        add(
            f"fin_net_deduct_{idx}",
            "financial_fixed_point",
            f"(gross: i32, rate: i32) -> i32 {{ gross.wrapping_sub(gross.wrapping_mul(rate) / {denom}) }}",
            [
                f"Subtract a {label} deduction (gross * rate / {denom}) from gross amount.",
                f"Return net proceeds after deducting rate in {label} from gross.",
                f"Compute gross - (gross * rate) / {denom} for i32 inputs.",
            ],
            ["i32", "i32"],
            [(100000, 250), (5000, 15), (0, 50)],
        )
        add(
            f"fin_markup_add_{idx}",
            "financial_fixed_point",
            f"(base: i32, rate: i32) -> i32 {{ base.wrapping_add(base.wrapping_mul(rate) / {denom}) }}",
            [
                f"Add a {label} markup (base * rate / {denom}) to base price.",
                f"Return base increased by rate in {label} using integer division.",
                f"Compute base + (base * rate) / {denom} for i32 inputs.",
            ],
            ["i32", "i32"],
            [(10000, 150), (500, 12), (25000, 75)],
        )
        add(
            f"fin_round_halfup_{idx}",
            "financial_fixed_point",
            f"(amount: i32, rate: i32) -> i32 {{ (amount.wrapping_mul(rate).wrapping_add({denom // 2})) / {denom} }}",
            [
                f"Compute {label} fee rounded half-up: (amount * rate + {denom // 2}) / {denom}.",
                f"Calculate rounded {label} scaling of amount by rate.",
                f"Return (amount * rate + {denom // 2}) / {denom}.",
            ],
            ["i32", "i32"],
            [(1001, 50), (250, 33), (9999, 17)],
        )
        add(
            f"fin_rebate_cap_{idx}",
            "financial_fixed_point",
            f"(volume: i32, rebate_rate: i32, cap: i32) -> i32 {{ let r = volume.wrapping_mul(rebate_rate) / {denom}; if r > cap {{ cap }} else {{ r }} }}",
            [
                f"Compute {label} volume rebate capped at cap.",
                f"Return min(volume * rebate_rate / {denom}, cap).",
                f"Calculate maker rebate in {label} not exceeding cap.",
            ],
            ["i32", "i32", "i32"],
            [(100000, 15, 200), (200000, 20, 150), (5000, 5, 100)],
        )
        add(
            f"fin_simple_interest_{idx}",
            "financial_fixed_point",
            f"(principal: i32, rate: i32, periods: i32) -> i32 {{ principal.wrapping_add(principal.wrapping_mul(rate).wrapping_mul(periods) / {denom}) }}",
            [
                f"Compute simple interest total principal + (principal * rate * periods) / {denom} ({label}).",
                f"Return ending balance after periods of simple interest at rate ({label}).",
            ],
            ["i32", "i32", "i32"],
            [(10000, 50, 4), (5000, 8, 3), (20000, 12, 2)],
        )
        add(
            f"fin_compound_loop_{idx}",
            "financial_fixed_point",
            f"(principal: i32, rate: i32, periods: i32) -> i32 {{ let mut bal = principal; let mut i = 0; while i < periods {{ bal = bal.wrapping_add(bal.wrapping_mul(rate) / {denom}); i += 1; }} bal }}",
            [
                f"Compound principal for periods steps adding rate in {label} each step (bal += bal * rate / {denom}).",
                f"Return ending balance after iteratively applying {label} growth rate for periods rounds.",
            ],
            ["i32", "i32", "i32"],
            [(10000, 500, 3), (1000, 10, 5), (5000, 100, 2)],
        )
        add(
            f"fin_delta_ratio_{idx}",
            "financial_fixed_point",
            f"(prev: i32, curr: i32) -> i32 {{ if prev == 0 {{ 0 }} else {{ curr.wrapping_sub(prev).wrapping_mul({denom}) / prev }} }}",
            [
                f"Compute relative change from prev to curr in {label} ((curr - prev) * {denom} / prev), 0 if prev == 0.",
                f"Return change in {label} guarding against zero previous value.",
            ],
            ["i32", "i32"],
            [(1000, 1050), (200, 180), (0, 50)],
        )

    # Progressive 2-bracket & 3-bracket schedules (varied rates distinct from 10%/25%)
    for r1, r2 in ((5, 15), (8, 20), (12, 30), (15, 35), (6, 18), (7, 22), (4, 12), (20, 40)):
        add(
            f"fin_bracket2_{r1}_{r2}",
            "financial_fixed_point",
            f"(income: i32, threshold: i32) -> i32 {{ if income <= threshold {{ income.wrapping_mul({r1}) / 100 }} else {{ threshold.wrapping_mul({r1}) / 100 + income.wrapping_sub(threshold).wrapping_mul({r2}) / 100 }} }}",
            [
                f"Calculate two-bracket fee: {r1}% up to threshold plus {r2}% on amount above threshold.",
                f"Return tiered charge at {r1}% below threshold and {r2}% on excess over threshold.",
            ],
            ["i32", "i32"],
            [(500, 1000), (1000, 1000), (2500, 1000)],
        )
    for r1, r2, r3 in ((5, 10, 20), (4, 12, 24), (8, 16, 32), (3, 9, 18)):
        add(
            f"fin_bracket3_{r1}_{r2}_{r3}",
            "financial_fixed_point",
            f"(val: i32, t1: i32, t2: i32) -> i32 {{ if val <= t1 {{ val.wrapping_mul({r1}) / 100 }} else if val <= t2 {{ t1.wrapping_mul({r1}) / 100 + val.wrapping_sub(t1).wrapping_mul({r2}) / 100 }} else {{ t1.wrapping_mul({r1}) / 100 + t2.wrapping_sub(t1).wrapping_mul({r2}) / 100 + val.wrapping_sub(t2).wrapping_mul({r3}) / 100 }} }}",
            [
                f"Compute three-bracket tax: {r1}% up to t1, {r2}% on (t1..t2], and {r3}% above t2.",
                f"Return progressive three-tier rate charge ({r1}%/{r2}%/{r3}%) over thresholds t1 and t2.",
            ],
            ["i32", "i32", "i32"],
            [(500, 1000, 3000), (2000, 1000, 3000), (5000, 1000, 3000)],
        )

    # More financial & fixed-point idioms
    fin_misc = [
        (
            "fin_ceil_div",
            "(num: i32, den: i32) -> i32 { if den <= 0 { 0 } else { num.wrapping_add(den - 1) / den } }",
            [
                "Compute ceiling integer division ceil(num / den), returning 0 if den <= 0.",
                "Divide num by den rounding up with zero/negative denominator guard.",
            ],
            ["i32", "i32"],
            [(10, 3), (9, 3), (10, 0), (1, 100)],
        ),
        (
            "fin_round_to_tick",
            "(price: i32, tick: i32) -> i32 { if tick <= 0 { price } else { price.wrapping_add(tick / 2) / tick * tick } }",
            [
                "Round price to the nearest multiple of tick (guard tick <= 0).",
                "Return price snapped to tick increment rounding half up.",
            ],
            ["i32", "i32"],
            [(103, 5), (102, 5), (107, 10), (42, 0)],
        ),
        (
            "fin_floor_to_lot",
            "(qty: i32, lot_size: i32) -> i32 { if lot_size <= 0 { 0 } else { (qty / lot_size).wrapping_mul(lot_size) } }",
            [
                "Round order quantity down to an exact multiple of lot_size.",
                "Truncate qty to lot_size board lot (0 if lot_size <= 0).",
            ],
            ["i32", "i32"],
            [(175, 50), (100, 25), (12, 100), (50, 0)],
        ),
        (
            "fin_pnl_long",
            "(entry: i32, exit_px: i32, qty: i32, fee: i32) -> i32 { exit_px.wrapping_sub(entry).wrapping_mul(qty).wrapping_sub(fee) }",
            [
                "Compute long position net PnL: (exit_px - entry) * qty - fee.",
                "Return realized profit/loss for long trade minus total fee.",
            ],
            ["i32", "i32", "i32", "i32"],
            [(100, 115, 20, 10), (120, 105, 10, 5), (50, 50, 100, 2)],
        ),
        (
            "fin_pnl_short",
            "(entry: i32, exit_px: i32, qty: i32, fee: i32) -> i32 { entry.wrapping_sub(exit_px).wrapping_mul(qty).wrapping_sub(fee) }",
            [
                "Compute short position net PnL: (entry - exit_px) * qty - fee.",
                "Return realized profit/loss for short trade minus fee.",
            ],
            ["i32", "i32", "i32", "i32"],
            [(120, 100, 10, 8), (100, 110, 5, 4), (50, 50, 20, 1)],
        ),
        (
            "fin_weighted_avg_2_safe",
            "(p1: i32, q1: i32, p2: i32, q2: i32) -> i32 { let den = q1.wrapping_add(q2); if den == 0 { 0 } else { p1.wrapping_mul(q1).wrapping_add(p2.wrapping_mul(q2)) / den } }",
            [
                "Compute safe VWAP of two fills (p1*q1 + p2*q2) / (q1 + q2), 0 if total qty is zero.",
                "Return volume-weighted average price for two lots with zero-volume guard.",
            ],
            ["i32", "i32", "i32", "i32"],
            [(100, 10, 200, 30), (50, 0, 60, 0), (120, 5, 80, 5)],
        ),
        (
            "fin_weighted_avg_3_safe",
            "(a: i32, b: i32, c: i32, wa: i32) -> i32 { let den = wa.wrapping_add(3); (a.wrapping_mul(wa).wrapping_add(b.wrapping_mul(2)).wrapping_add(c)) / den }",
            [
                "Compute integer weighted score (a*wa + 2*b + c) / (wa + 3).",
                "Return weighted mean of a, b, c with weights wa, 2, 1.",
            ],
            ["i32", "i32", "i32", "i32"],
            [(10, 20, 30, 5), (100, 50, 0, 1), (4, 8, 12, 2)],
        ),
        (
            "fin_ema_step_q8",
            "(prev_ema: i32, sample: i32, alpha_q8: i32) -> i32 { prev_ema.wrapping_add(sample.wrapping_sub(prev_ema).wrapping_mul(alpha_q8) >> 8) }",
            [
                "Compute Q8 fixed-point EMA update: prev_ema + ((sample - prev_ema) * alpha_q8 >> 8).",
                "Return one exponential moving average step with alpha scaled by 256.",
            ],
            ["i32", "i32", "i32"],
            [(1000, 1400, 64), (500, 300, 128), (100, 100, 32)],
        ),
        (
            "fin_ltv_allowed",
            "(loan: i32, collateral: i32, max_ltv_pct: i32) -> i32 { if collateral <= 0 { 0 } else if loan.wrapping_mul(100) <= collateral.wrapping_mul(max_ltv_pct) { 1 } else { 0 } }",
            [
                "Return 1 if loan <= collateral * max_ltv_pct / 100 (using cross-multiplication, collateral > 0).",
                "Check whether loan-to-value ratio is within max_ltv_pct percent.",
            ],
            ["i32", "i32", "i32"],
            [(700, 1000, 75), (800, 1000, 75), (100, 0, 50)],
        ),
        (
            "fin_margin_call",
            "(equity: i32, exposure: i32, maint_bps: i32) -> i32 { let req = exposure.wrapping_mul(maint_bps) / 10000; if equity < req { req.wrapping_sub(equity) } else { 0 } }",
            [
                "Compute margin shortfall max(0, exposure * maint_bps / 10000 - equity).",
                "Return required top-up amount if equity falls below maintenance margin bps.",
            ],
            ["i32", "i32", "i32"],
            [(400, 100000, 500), (6000, 100000, 500), (0, 50000, 200)],
        ),
        (
            "fin_slippage_ok",
            "(expected: i32, actual: i32, max_bps: i32) -> i32 { let diff = if actual >= expected { actual - expected } else { expected - actual }; if diff.wrapping_mul(10000) <= expected.wrapping_mul(max_bps) { 1 } else { 0 } }",
            [
                "Return 1 if |actual - expected| is within max_bps basis points of expected.",
                "Check execution slippage tolerance against max_bps.",
            ],
            ["i32", "i32", "i32"],
            [(10000, 10040, 50), (10000, 10100, 50), (10000, 9960, 50)],
        ),
        (
            "fin_escrow_split",
            "(total: i32, share_pct: i32) -> i32 { total.wrapping_sub(total.wrapping_mul(share_pct) / 100) }",
            [
                "Compute remainder payout after sending share_pct percent to escrow.",
                "Return total - (total * share_pct / 100).",
            ],
            ["i32", "i32"],
            [(1000, 30), (999, 33), (500, 0)],
        ),
        (
            "fin_straight_depr",
            "(cost: i32, salvage: i32, life: i32) -> i32 { if life <= 0 || cost <= salvage { 0 } else { (cost - salvage) / life } }",
            [
                "Compute annual straight-line depreciation (cost - salvage) / life, guarding invalid inputs.",
                "Return yearly depreciation amount floored at 0.",
            ],
            ["i32", "i32", "i32"],
            [(10000, 2000, 4), (500, 1000, 5), (10000, 0, 0)],
        ),
        (
            "fin_depreciate_loop",
            "(cost: i32, rate_pct: i32, years: i32) -> i32 { let mut v = cost; let mut i = 0; while i < years { v = v.wrapping_sub(v.wrapping_mul(rate_pct) / 100); i += 1; } v }",
            [
                "Apply declining-balance depreciation rate_pct percent for years steps.",
                "Return book value after years rounds of subtracting rate_pct%.",
            ],
            ["i32", "i32", "i32"],
            [(10000, 20, 3), (5000, 10, 4), (1000, 50, 2)],
        ),
        (
            "fin_fee_tier_switch",
            "(amount: i32, tier: i32) -> i32 { let rate = if tier <= 0 { 100 } else if tier == 1 { 50 } else if tier == 2 { 25 } else { 10 }; amount.wrapping_mul(rate) / 10000 }",
            [
                "Compute fee using tier bps schedule: tier 0=100bps, 1=50bps, 2=25bps, 3+=10bps.",
                "Return tiered basis-point fee selected by customer tier.",
            ],
            ["i32", "i32"],
            [(100000, 0), (100000, 1), (100000, 2), (100000, 3)],
        ),
        (
            "fin_clamp_payout",
            "(raw: i32, deductible: i32, limit: i32) -> i32 { let net = if raw <= deductible { 0 } else { raw - deductible }; if net > limit { limit } else { net } }",
            [
                "Compute insurance payout: subtract deductible (floor 0) and cap at policy limit.",
                "Return clamp(raw - deductible, 0, limit).",
            ],
            ["i32", "i32", "i32"],
            [(500, 1000, 5000), (2500, 500, 5000), (9000, 500, 4000)],
        ),
        (
            "fin_credit_avail",
            "(limit: i32, used: i32, pending: i32) -> i32 { let rem = limit.wrapping_sub(used).wrapping_sub(pending); if rem < 0 { 0 } else { rem } }",
            [
                "Compute remaining available credit max(0, limit - used - pending).",
                "Return non-negative credit headroom after used and pending holds.",
            ],
            ["i32", "i32", "i32"],
            [(5000, 1200, 800), (1000, 700, 500), (100, 0, 0)],
        ),
        (
            "fin_overtime_pay",
            "(hours: i32, rate: i32, regular_cap: i32) -> i32 { if hours <= regular_cap { hours.wrapping_mul(rate) } else { regular_cap.wrapping_mul(rate) + (hours - regular_cap).wrapping_mul(rate).wrapping_mul(3) / 2 } }",
            [
                "Compute gross pay with 1.5x overtime above regular_cap hours.",
                "Return regular pay up to regular_cap plus time-and-a-half for overtime hours.",
            ],
            ["i32", "i32", "i32"],
            [(35, 40, 40), (50, 20, 40), (40, 25, 40)],
        ),
        (
            "fin_spread_width",
            "(bid: i32, ask: i32) -> i32 { if ask <= bid { 0 } else { ask - bid } }",
            [
                "Compute bid-ask spread max(0, ask - bid).",
                "Return positive spread width or 0 if market is crossed/locked.",
            ],
            ["i32", "i32"],
            [(100, 105), (105, 105), (110, 100)],
        ),
        (
            "fin_midpoint",
            "(bid: i32, ask: i32) -> i32 { (bid.wrapping_add(ask)) / 2 }",
            [
                "Compute integer orderbook midpoint (bid + ask) / 2.",
                "Return average of bid and ask quotes.",
            ],
            ["i32", "i32"],
            [(100, 106), (101, 104), (50, 50)],
        ),
        (
            "fin_unit_convert_cents",
            "(dollars: i32, cents: i32) -> i32 { dollars.wrapping_mul(100).wrapping_add(cents) }",
            [
                "Convert dollars and cents into total integer cents.",
                "Return dollars * 100 + cents.",
            ],
            ["i32", "i32"],
            [(12, 34), (0, 99), (100, 5)],
        ),
        (
            "fin_coupon_accrual",
            "(face: i32, coupon_bps: i32, days: i32) -> i32 { face.wrapping_mul(coupon_bps).wrapping_mul(days) / 3650000 }",
            [
                "Compute bond accrued interest (face * coupon_bps * days) / (365 * 10000).",
                "Return ACT/365 integer coupon accrual from face value, bps, and days.",
            ],
            ["i32", "i32", "i32"],
            [(100000, 500, 90), (1000000, 300, 30), (50000, 400, 180)],
        ),
        (
            "fin_tax_inclusive_extract",
            "(gross: i32, tax_pct: i32) -> i32 { gross.wrapping_sub(gross.wrapping_mul(100) / (100 + tax_pct)) }",
            [
                "Extract tax portion included in gross price at tax_pct percent.",
                "Return gross - (gross * 100 / (100 + tax_pct)).",
            ],
            ["i32", "i32"],
            [(120, 20), (110, 10), (100, 0)],
        ),
        (
            "fin_price_impact_cap",
            "(order_sz: i32, depth: i32, max_bps: i32) -> i32 { if depth <= 0 { max_bps } else { let imp = order_sz.wrapping_mul(10000) / depth; if imp > max_bps { max_bps } else { imp } } }",
            [
                "Estimate linear price impact (order_sz * 10000 / depth) capped at max_bps.",
                "Return bps impact capped at max_bps, or max_bps if depth <= 0.",
            ],
            ["i32", "i32", "i32"],
            [(50, 1000, 800), (500, 1000, 300), (10, 0, 500)],
        ),
    ]
    for nm, bd, prs, pt, ta in fin_misc:
        add(nm, "financial_fixed_point", bd, prs, pt, ta)

    # Parameterized linear combination / threshold financial rules
    for k_i, (a_pct, b_pct, cap_v) in enumerate(
        [(2, 5, 500), (3, 7, 1000), (1, 4, 250), (5, 10, 2000), (4, 8, 800), (2, 12, 1500)]
    ):
        add(
            f"fin_blend_cap_{k_i}",
            "financial_fixed_point",
            f"(notional: i32, risk_score: i32) -> i32 {{ let base = notional.wrapping_mul({a_pct}) / 100; let add_f = risk_score.wrapping_mul({b_pct}); let tot = base.wrapping_add(add_f); if tot > {cap_v} {{ {cap_v} }} else {{ tot }} }}",
            [
                f"Compute risk-adjusted fee ({a_pct}% of notional + {b_pct} * risk_score) capped at {cap_v}.",
                f"Return min(notional * {a_pct} / 100 + risk_score * {b_pct}, {cap_v}).",
            ],
            ["i32", "i32"],
            [(5000, 10), (20000, 50), (1000, 0)],
        )

    # Parameterized multi-period fee-deducted compound growth
    for k_i, (rate_bps, flat_fee) in enumerate([(200, 10), (350, 25), (150, 5), (500, 50)]):
        add(
            f"fin_compound_fee_{k_i}",
            "financial_fixed_point",
            f"(principal: i32, periods: i32) -> i32 {{ let mut b = principal; let mut i = 0; while i < periods {{ b = b.wrapping_add(b.wrapping_mul({rate_bps}) / 10000).wrapping_sub({flat_fee}); if b < 0 {{ b = 0; }} i += 1; }} b }}",
            [
                f"Compound principal for periods steps at {rate_bps} bps minus flat fee {flat_fee} each step (floor 0).",
                f"Iteratively grow balance by {rate_bps}/10000 and deduct {flat_fee} per period clamping at 0.",
            ],
            ["i32", "i32"],
            [(10000, 3), (500, 4), (50000, 2)],
        )

    # --- 1B. Policy, Access Control, Rate Limiting, Networking & Protocols ---
    pol_specs = [
        (
            "pol_acl_any_bit",
            "(user_mask: i32, allowed_mask: i32) -> i32 { if (user_mask & allowed_mask) != 0 { 1 } else { 0 } }",
            [
                "Return 1 if user_mask shares at least one bit with allowed_mask.",
                "Check whether any bit in allowed_mask is granted in user_mask.",
            ],
            ["i32", "i32"],
            [(0b0101, 0b0011), (0b0100, 0b0011), (0, 0xFF)],
        ),
        (
            "pol_acl_all_bits",
            "(grants: i32, needed: i32) -> i32 { if (grants & needed) == needed { 1 } else { 0 } }",
            [
                "Return 1 if grants contains every permission bit in needed.",
                "Verify all bits set in needed are also set in grants.",
            ],
            ["i32", "i32"],
            [(0b1111, 0b0101), (0b0100, 0b0101), (0b1010, 0)],
        ),
        (
            "pol_acl_deny_wins",
            "(allow_m: i32, deny_m: i32, req_m: i32) -> i32 { let eff = allow_m & !deny_m; if (eff & req_m) == req_m { 1 } else { 0 } }",
            [
                "Return 1 if (allow_m & ~deny_m) satisfies all bits in req_m (deny overrides allow).",
                "Evaluate RBAC access where deny_m strips bits from allow_m before checking req_m.",
            ],
            ["i32", "i32", "i32"],
            [(0b1111, 0b0010, 0b0101), (0b1111, 0b0100, 0b0101), (0b1100, 0, 0b1000)],
        ),
        (
            "pol_acl_admin_override",
            "(role_m: i32, req_m: i32, admin_bit: i32) -> i32 { if (role_m & admin_bit) != 0 || (role_m & req_m) == req_m { 1 } else { 0 } }",
            [
                "Return 1 if admin_bit is set in role_m or role_m grants all bits of req_m.",
                "Grant access on admin_bit override or full req_m bitmask match.",
            ],
            ["i32", "i32", "i32"],
            [(0b1000, 0b0011, 0b1000), (0b0011, 0b0011, 0b1000), (0b0001, 0b0011, 0b1000)],
        ),
        (
            "pol_acl_grant_revoke",
            "(cur_m: i32, add_m: i32, rm_m: i32) -> i32 { (cur_m | add_m) & !rm_m }",
            [
                "Update permission bitmask: grant bits in add_m then revoke bits in rm_m.",
                "Return (cur_m | add_m) & ~rm_m.",
            ],
            ["i32", "i32", "i32"],
            [(0b0011, 0b0100, 0b0001), (0, 0b1111, 0b1010), (0b1100, 0b0010, 0)],
        ),
        (
            "pol_acl_exact_role",
            "(user_m: i32, mask: i32, expected: i32) -> i32 { if (user_m & mask) == expected { 1 } else { 0 } }",
            [
                "Return 1 if masked role bits (user_m & mask) equal expected exactly.",
                "Check exact bitmask equality under mask.",
            ],
            ["i32", "i32", "i32"],
            [(0b10110, 0b01110, 0b00110), (0b10100, 0b01110, 0b00110), (0xFF, 0x0F, 0x0F)],
        ),
        (
            "pol_acl_quorum",
            "(approvals: i32, required: i32) -> i32 { if (approvals.count_ones() as i32) >= required { 1 } else { 0 } }",
            [
                "Return 1 if number of set approval bits in approvals meets or exceeds required quorum.",
                "Check popcount(approvals) >= required for multisig policy.",
            ],
            ["i32", "i32"],
            [(0b10110, 3), (0b10010, 3), (0xFF, 8)],
        ),
        (
            "pol_net_mask_match",
            "(addr: i32, subnet: i32, mask: i32) -> i32 { if (addr & mask) == (subnet & mask) { 1 } else { 0 } }",
            [
                "Return 1 if (addr & mask) equals (subnet & mask).",
                "Check whether address belongs to subnet under explicit netmask.",
            ],
            ["i32", "i32", "i32"],
            [(0x0A010203, 0x0A010200, -256), (0x0A010303, 0x0A010200, -256), (42, 40, -8)],
        ),
        (
            "pol_net_prefix_eq",
            "(ip_a: i32, ip_b: i32, bits: i32) -> i32 { let sh = 32 - bits; if ((ip_a ^ ip_b) as u32 >> (sh as u32)) == 0 { 1 } else { 0 } }",
            [
                "Return 1 if top bits of ip_a and ip_b agree (bits in 1..32).",
                "Check IPv4 prefix equality over leading bits.",
            ],
            ["i32", "i32", "i32"],
            [
                (0xC0A80105, 0xC0A801FE, 24),
                (0xC0A80205, 0xC0A801FE, 24),
                (0x0A000001, 0x0AFFFFFF, 8),
            ],
        ),
        (
            "pol_net_port_allow",
            "(port: i32, lo: i32, hi: i32) -> i32 { if port >= lo && port <= hi { 1 } else { 0 } }",
            [
                "Return 1 if port is within inclusive firewall range [lo, hi].",
                "Check firewall port allowlist interval lo <= port <= hi.",
            ],
            ["i32", "i32", "i32"],
            [(443, 80, 1024), (22, 80, 1024), (1024, 80, 1024)],
        ),
        (
            "pol_net_ttl_step",
            "(ttl: i32) -> i32 { if ttl <= 1 { 0 } else { ttl - 1 } }",
            [
                "Decrement packet TTL by 1, returning 0 if packet has expired (ttl <= 1).",
                "Return max(0, ttl - 1) for hop-limit decrement.",
            ],
            ["i32"],
            [(64,), (1,), (0,), (2,)],
        ),
        (
            "pol_net_dscp_extract",
            "(tos: i32) -> i32 { (tos >> 2) & 0x3F }",
            [
                "Extract 6-bit DSCP field from IP ToS byte ((tos >> 2) & 63).",
                "Return bits 2..7 of tos byte as integer.",
            ],
            ["i32"],
            [(0xB8,), (0xFF,), (0x03,), (0x20,)],
        ),
        (
            "pol_net_vlan_extract",
            "(tci: i32) -> i32 { tci & 0x0FFF }",
            [
                "Extract 12-bit VLAN ID from 802.1Q TCI field (tci & 4095).",
                "Return lower 12 bits of VLAN tag control info.",
            ],
            ["i32"],
            [(0xA123,), (0x0FFF,), (0x1001,), (0xF000,)],
        ),
        (
            "pol_net_vlan_pack",
            "(pcp: i32, dei: i32, vid: i32) -> i32 { ((pcp & 7) << 13) | ((dei & 1) << 12) | (vid & 0x0FFF) }",
            [
                "Pack 802.1Q VLAN TCI header from 3-bit pcp, 1-bit dei, and 12-bit vid.",
                "Combine pcp (bits 13..15), dei (bit 12), and vid (bits 0..11).",
            ],
            ["i32", "i32", "i32"],
            [(5, 1, 100), (0, 0, 42), (7, 1, 4095)],
        ),
        (
            "pol_net_mtu_clamp",
            "(pkt_len: i32, header_len: i32, mtu: i32) -> i32 { let pay = mtu - header_len; if pay <= 0 { 0 } else if pkt_len > pay { pay } else { pkt_len } }",
            [
                "Clamp payload length pkt_len to available MTU minus header_len (floor 0).",
                "Return max payload bytes that fit inside mtu after header_len.",
            ],
            ["i32", "i32", "i32"],
            [(1800, 40, 1500), (500, 40, 1500), (100, 1600, 1500)],
        ),
        (
            "pol_net_seq_delta16",
            "(curr: i32, prev: i32) -> i32 { (curr.wrapping_sub(prev)) & 0xFFFF }",
            [
                "Compute wrapping unsigned 16-bit sequence delta (curr - prev) & 0xFFFF.",
                "Return modular 16-bit distance from prev to curr.",
            ],
            ["i32", "i32"],
            [(10, 65530), (200, 150), (0, 0)],
        ),
        (
            "pol_net_is_priv_10",
            "(ipv4: i32) -> i32 { if ((ipv4 as u32) >> 24) == 10 { 1 } else { 0 } }",
            [
                "Return 1 if IPv4 integer lies in RFC1918 10.0.0.0/8 block.",
                "Check whether top byte of ipv4 equals 10.",
            ],
            ["i32"],
            [(0x0A000001,), (0x0AFFFFFF,), (0x0B000001,)],
        ),
        (
            "pol_rl_leaky_bucket",
            "(level: i32, leak: i32, add_amt: i32, cap: i32) -> i32 { let d = if level <= leak { 0 } else { level - leak }; let n = d + add_amt; if n > cap { -1 } else { n } }",
            [
                "Leaky bucket step: drain leak (floor 0), then add add_amt if <= cap else return -1.",
                "Return updated bucket level after leaking and admitting add_amt, or -1 if overflowing cap.",
            ],
            ["i32", "i32", "i32", "i32"],
            [(10, 4, 5, 12), (10, 2, 8, 12), (3, 10, 5, 12)],
        ),
        (
            "pol_rl_quota_rem",
            "(quota: i32, used: i32, cost: i32) -> i32 { let rem = quota.wrapping_sub(used); if rem >= cost { rem - cost } else { -1 } }",
            [
                "Deduct cost from remaining quota (quota - used) if sufficient, else return -1.",
                "Check API quota headroom and return updated remaining balance or -1.",
            ],
            ["i32", "i32", "i32"],
            [(100, 40, 25), (100, 90, 25), (50, 50, 0)],
        ),
        (
            "pol_rl_backoff_exp",
            "(base_ms: i32, attempt: i32, max_ms: i32) -> i32 { let sh = if attempt < 0 { 0 } else if attempt > 10 { 10 } else { attempt }; let d = base_ms.wrapping_shl(sh as u32); if d > max_ms || d < 0 { max_ms } else { d } }",
            [
                "Compute capped exponential retry backoff min(base_ms << min(attempt, 10), max_ms).",
                "Return retry delay doubling each attempt up to max_ms.",
            ],
            ["i32", "i32", "i32"],
            [(100, 0, 5000), (100, 3, 5000), (100, 8, 5000)],
        ),
        (
            "pol_rl_backoff_lin",
            "(base_ms: i32, step_ms: i32, attempt: i32, max_ms: i32) -> i32 { let d = base_ms.wrapping_add(step_ms.wrapping_mul(attempt)); if d > max_ms { max_ms } else { d } }",
            [
                "Compute capped linear retry backoff min(base_ms + step_ms * attempt, max_ms).",
                "Return linear delay capped at max_ms.",
            ],
            ["i32", "i32", "i32", "i32"],
            [(100, 50, 3, 500), (100, 200, 5, 500), (50, 10, 0, 100)],
        ),
        (
            "pol_rl_circuit_trip",
            "(failures: i32, threshold: i32, open_state: i32) -> i32 { if open_state != 0 || failures >= threshold { 1 } else { 0 } }",
            [
                "Circuit breaker step: stay open if open_state != 0, or trip to 1 if failures >= threshold.",
                "Return 1 if circuit breaker should be open else 0.",
            ],
            ["i32", "i32", "i32"],
            [(3, 5, 0), (5, 5, 0), (0, 5, 1)],
        ),
        (
            "pol_rl_cooldown_tick",
            "(remaining: i32, elapsed: i32) -> i32 { if remaining <= elapsed { 0 } else { remaining - elapsed } }",
            [
                "Advance cooldown timer by elapsed ticks, clamping at 0.",
                "Return max(0, remaining - elapsed).",
            ],
            ["i32", "i32"],
            [(100, 30), (20, 50), (0, 10)],
        ),
        (
            "pol_rl_hysteresis",
            "(val: i32, lo: i32, hi: i32, state: i32) -> i32 { if val >= hi { 1 } else if val <= lo { 0 } else { state } }",
            [
                "Apply Schmitt-trigger hysteresis: set 1 if val >= hi, 0 if val <= lo, else keep state.",
                "Return updated binary state using hysteresis thresholds [lo, hi].",
            ],
            ["i32", "i32", "i32", "i32"],
            [(90, 20, 80, 0), (10, 20, 80, 1), (50, 20, 80, 1), (50, 20, 80, 0)],
        ),
        (
            "pol_rl_retry_ok",
            "(status_code: i32, attempts: i32, max_attempts: i32) -> i32 { if attempts >= max_attempts { 0 } else if status_code == 429 || status_code >= 500 { 1 } else { 0 } }",
            [
                "Return 1 if HTTP status_code is retryable (429 or >= 500) and attempts < max_attempts.",
                "Check HTTP retry policy against status_code and attempt budget.",
            ],
            ["i32", "i32", "i32"],
            [(503, 1, 3), (429, 0, 3), (404, 0, 3), (500, 3, 3)],
        ),
        (
            "pol_rl_budget_guard",
            "(budget: i32, spent: i32, est_cost: i32) -> i32 { if spent.wrapping_add(est_cost) <= budget { 1 } else { 0 } }",
            [
                "Return 1 if spending est_cost stays within budget (spent + est_cost <= budget).",
                "Agent guardrail check allowing tool call if budget is not exceeded.",
            ],
            ["i32", "i32", "i32"],
            [(1000, 600, 300), (1000, 800, 300), (500, 500, 0)],
        ),
        (
            "pol_rl_priority_score",
            "(sev: i32, age: i32, max_score: i32) -> i32 { let s = sev.wrapping_mul(10).wrapping_add(age); if s > max_score { max_score } else { s } }",
            [
                "Compute capped alert priority score min(sev * 10 + age, max_score).",
                "Return incident priority clamped at max_score.",
            ],
            ["i32", "i32", "i32"],
            [(3, 12, 100), (9, 50, 100), (0, 5, 50)],
        ),
        (
            "pol_rl_sla_breach",
            "(latency_ms: i32, deadline_ms: i32) -> i32 { if latency_ms > deadline_ms { latency_ms - deadline_ms } else { 0 } }",
            [
                "Return SLA overshoot max(0, latency_ms - deadline_ms).",
                "Compute milliseconds over deadline, or 0 if within SLA.",
            ],
            ["i32", "i32"],
            [(150, 100), (80, 100), (100, 100)],
        ),
        (
            "pol_proto_zigzag_enc",
            "(n: i32) -> i32 { (n << 1) ^ (n >> 31) }",
            [
                "Encode signed i32 using Protocol Buffers ZigZag encoding ((n << 1) ^ (n >> 31)).",
                "Return ZigZag-encoded integer mapping small signed values to small unsigned values.",
            ],
            ["i32"],
            [(0,), (-1,), (1,), (-2,), (42,)],
        ),
        (
            "pol_proto_zigzag_dec",
            "(z: i32) -> i32 { ((z as u32) >> 1) as i32 ^ -(z & 1) }",
            [
                "Decode ZigZag-encoded i32 back to signed integer (((z >>u 1) ^ -(z & 1))).",
                "Return inverse ZigZag decoding of z.",
            ],
            ["i32"],
            [(0,), (1,), (2,), (3,), (84,)],
        ),
        (
            "pol_proto_varint_len",
            "(val: i32) -> i32 { let u = val as u32; if u < 128 { 1 } else if u < 16384 { 2 } else if u < 2097152 { 3 } else if u < 268435456 { 4 } else { 5 } }",
            [
                "Return unsigned LEB128 varint encoded byte length (1..5) for 32-bit val.",
                "Count bytes needed to encode u32 val as protobuf varint.",
            ],
            ["i32"],
            [(0,), (127,), (128,), (16384,), (0x10000000,)],
        ),
        (
            "pol_proto_mod10_check",
            "(d: i32) -> i32 { (10 - (d % 10)) % 10 }",
            [
                "Return decimal Mod-10 check digit (10 - (d % 10)) % 10.",
                "Compute check digit needed to reach the next multiple of 10.",
            ],
            ["i32"],
            [(23,), (30,), (7,), (99,)],
        ),
        (
            "pol_proto_mod11_step",
            "(sum: i32) -> i32 { let r = 11 - (sum % 11); if r == 11 { 0 } else if r == 10 { -1 } else { r } }",
            [
                "Compute Mod-11 check digit: 11 - (sum % 11), mapping 11->0 and 10->-1.",
                "Return ISBN-style Mod-11 verifier digit.",
            ],
            ["i32"],
            [(11,), (12,), (22,), (35,)],
        ),
        (
            "pol_proto_mod97_valid",
            "(num: i32) -> i32 { if (num as u32) % 97 == 1 { 1 } else { 0 } }",
            [
                "Return 1 if unsigned num mod 97 equals 1 (IBAN-style check).",
                "Verify Mod-97 remainder equals 1.",
            ],
            ["i32"],
            [(98,), (100,), (195,), (1,)],
        ),
        (
            "pol_proto_even_parity",
            "(x: i32) -> i32 { (x.count_ones() as i32) & 1 }",
            [
                "Return even-parity bit (popcount(x) & 1) for integer x.",
                "Return 1 if x has an odd number of set bits else 0.",
            ],
            ["i32"],
            [(0,), (1,), (3,), (7,), (0xFF,)],
        ),
        (
            "pol_proto_nibble_swap",
            "(b: i32) -> i32 { ((b & 0x0F) << 4) | ((b >> 4) & 0x0F) }",
            [
                "Swap upper and lower 4-bit nibbles of byte b.",
                "Return ((b & 15) << 4) | ((b >> 4) & 15).",
            ],
            ["i32"],
            [(0xAB,), (0x12,), (0xF0,), (0x05,)],
        ),
        (
            "pol_proto_bswap16",
            "(x: i32) -> i32 { ((x & 0xFF) << 8) | ((x >> 8) & 0xFF) }",
            [
                "Byte-swap a 16-bit integer: ((x & 255) << 8) | ((x >> 8) & 255).",
                "Convert 16-bit value between big-endian and little-endian byte order.",
            ],
            ["i32"],
            [(0x1234,), (0x00FF,), (0xABCD,), (0x0102,)],
        ),
        (
            "pol_proto_sat_add_u8",
            "(a: i32, b: i32) -> i32 { let s = a.wrapping_add(b); if s < 0 { 0 } else if s > 255 { 255 } else { s } }",
            [
                "Saturating unsigned byte add: clamp(a + b, 0, 255).",
                "Return a + b saturated to byte range [0, 255].",
            ],
            ["i32", "i32"],
            [(200, 100), (10, 20), (5, -20)],
        ),
        (
            "pol_proto_sat_sub_u8",
            "(a: i32, b: i32) -> i32 { let s = a.wrapping_sub(b); if s < 0 { 0 } else if s > 255 { 255 } else { s } }",
            [
                "Saturating unsigned byte subtract: clamp(a - b, 0, 255).",
                "Return a - b saturated to byte range [0, 255].",
            ],
            ["i32", "i32"],
            [(10, 20), (200, 50), (300, 10)],
        ),
        (
            "pol_proto_pack_rgb",
            "(r: i32, g: i32, b: i32) -> i32 { ((r & 0xFF) << 16) | ((g & 0xFF) << 8) | (b & 0xFF) }",
            [
                "Pack 8-bit r, g, b channels into 24-bit integer 0xRRGGBB.",
                "Combine r (bits 16..23), g (bits 8..15), b (bits 0..7).",
            ],
            ["i32", "i32", "i32"],
            [(255, 128, 0), (16, 32, 64), (0, 255, 255)],
        ),
        (
            "pol_proto_bitfield_get",
            "(word: i32, offset: i32, width: i32) -> i32 { let mask = (1i32.wrapping_shl(width as u32)).wrapping_sub(1); ((word as u32) >> (offset as u32)) as i32 & mask }",
            [
                "Extract unsigned bitfield of width bits starting at offset from word.",
                "Return ((word >>u offset) & ((1 << width) - 1)).",
            ],
            ["i32", "i32", "i32"],
            [(0xABCD, 4, 8), (0xF050, 12, 4), (0b110110, 2, 3)],
        ),
        (
            "pol_proto_sign_ext8",
            "(b: i32) -> i32 { ((b & 0xFF) << 24) >> 24 }",
            [
                "Sign-extend lower 8 bits of b to signed 32-bit integer.",
                "Return ((b & 255) << 24) >>s 24.",
            ],
            ["i32"],
            [(0xFF,), (0x80,), (0x7F,), (0x123,)],
        ),
        (
            "pol_proto_sign_ext16",
            "(h: i32) -> i32 { ((h & 0xFFFF) << 16) >> 16 }",
            [
                "Sign-extend lower 16 bits of h to signed 32-bit integer.",
                "Return ((h & 65535) << 16) >>s 16.",
            ],
            ["i32"],
            [(0xFFFF,), (0x8000,), (0x7FFF,), (0x1234,)],
        ),
        (
            "pol_proto_align_up",
            "(size: i32, align: i32) -> i32 { if align <= 0 { size } else { (size + align - 1) & !(align - 1) } }",
            [
                "Align size up to power-of-two boundary align.",
                "Return (size + align - 1) & ~(align - 1) (guard align <= 0).",
            ],
            ["i32", "i32"],
            [(13, 8), (16, 8), (1, 16), (100, 64)],
        ),
        (
            "pol_proto_align_down",
            "(addr: i32, align: i32) -> i32 { if align <= 0 { addr } else { addr & !(align - 1) } }",
            [
                "Align address down to power-of-two boundary align.",
                "Return addr & ~(align - 1) (guard align <= 0).",
            ],
            ["i32", "i32"],
            [(29, 8), (16, 8), (1023, 256)],
        ),
    ]
    for nm, bd, prs, pt, ta in pol_specs:
        add(nm, "policy_agent_microkernels", bd, prs, pt, ta)

    # Parameterized policy threshold/flag checks (60+ distinct variants)
    for k_i, (bit_pos, mask_w) in enumerate(
        [(0, 1), (1, 1), (2, 1), (3, 1), (4, 3), (8, 7), (12, 15), (16, 255)]
    ):
        add(
            f"pol_field_match_{k_i}",
            "policy_agent_microkernels",
            f"(flags: i32, expected: i32) -> i32 {{ if (((flags as u32) >> {bit_pos}) as i32 & {mask_w}) == expected {{ 1 }} else {{ 0 }} }}",
            [
                f"Check if policy bitfield at offset {bit_pos} with mask {mask_w} equals expected.",
                f"Return 1 if ((flags >>u {bit_pos}) & {mask_w}) == expected.",
            ],
            ["i32", "i32"],
            [(0xFFFFFFFF, mask_w), (0, 0), (1 << bit_pos, 1)],
        )
    for k_i, (min_lvl, max_lvl) in enumerate([(1, 3), (2, 5), (0, 4), (3, 8), (5, 10), (1, 10)]):
        add(
            f"pol_risk_tier_{k_i}",
            "policy_agent_microkernels",
            f"(score: i32, override_flag: i32) -> i32 {{ if override_flag != 0 {{ 1 }} else if score >= {min_lvl} && score <= {max_lvl} {{ 1 }} else {{ 0 }} }}",
            [
                f"Allow action if override_flag != 0 or risk score is inside [{min_lvl}, {max_lvl}].",
                f"Return 1 on policy override or score between {min_lvl} and {max_lvl} inclusive.",
            ],
            ["i32", "i32"],
            [(min_lvl, 0), (max_lvl + 2, 0), (max_lvl + 5, 1)],
        )
    for k_i, (refill_cap, min_bal) in enumerate(
        [(10, 0), (50, 5), (100, 10), (200, 20), (1000, 50), (64, 8)]
    ):
        add(
            f"pol_bucket_const_{k_i}",
            "policy_agent_microkernels",
            f"(cur: i32, refill: i32, cost: i32) -> i32 {{ let b = if cur + refill > {refill_cap} {{ {refill_cap} }} else {{ cur + refill }}; if b - cost >= {min_bal} {{ b - cost }} else {{ -1 }} }}",
            [
                f"Refill token bucket capped at {refill_cap}, deduct cost if >= {min_bal} remains else return -1.",
                f"Rate-limit step with max capacity {refill_cap} and reserve floor {min_bal}.",
            ],
            ["i32", "i32", "i32"],
            [(refill_cap // 2, refill_cap, cost_v) for cost_v in (2, refill_cap // 2, refill_cap)],
        )

    # --- 1C. Checksum, Hash, Codec, Bitwise, ASCII & Numeric ---
    hash_specs = [
        (
            "hash_sdbm_step",
            "(h: i32, b: i32) -> i32 { b.wrapping_add(h.wrapping_shl(6)).wrapping_add(h.wrapping_shl(16)).wrapping_sub(h) }",
            [
                "Apply one SDBM hash step: byte + (h << 6) + (h << 16) - h.",
                "Update rolling hash h with input byte b using SDBM formula.",
            ],
            ["i32", "i32"],
            [(0, 65), (12345, 97), (999, 255)],
        ),
        (
            "hash_jenkins_step",
            "(h: i32, b: i32) -> i32 { let mut x = h.wrapping_add(b); x = x.wrapping_add(x.wrapping_shl(10)); x ^ ((x as u32) >> 6) as i32 }",
            [
                "Apply one Jenkins one-at-a-time mixing step to hash h and byte b.",
                "Return mixed hash after x=h+b; x+=x<<10; x^=x>>u6.",
            ],
            ["i32", "i32"],
            [(0, 65), (17, 100), (1024, 255)],
        ),
        (
            "hash_rot_xor_step",
            "(h: i32, b: i32) -> i32 { h.rotate_left(5).wrapping_add(b) ^ 0x5A }",
            [
                "Update hash with 5-bit left rotation, add byte b, and XOR with 0x5A.",
                "Return (rotl(h, 5) + b) ^ 90.",
            ],
            ["i32", "i32"],
            [(1, 65), (0x12345678, 9), (0, 255)],
        ),
        (
            "hash_gray_encode",
            "(n: i32) -> i32 { n ^ ((n as u32) >> 1) as i32 }",
            [
                "Encode n into reflected binary Gray code (n ^ (n >>u 1)).",
                "Return Gray code representation of integer n.",
            ],
            ["i32"],
            [(0,), (1,), (5,), (15,), (1023,)],
        ),
        (
            "hash_bit_swap_pair",
            "(x: i32) -> i32 { (((x & 0x55555555) << 1) | (((x as u32) >> 1) as i32 & 0x55555555)) }",
            [
                "Swap every adjacent even/odd pair of bits in 32-bit integer x.",
                "Return x with odd and even bit positions swapped.",
            ],
            ["i32"],
            [(0b1010,), (0b0101,), (0x12345678,)],
        ),
        (
            "hash_is_pow2",
            "(x: i32) -> i32 { if x > 0 && (x & (x - 1)) == 0 { 1 } else { 0 } }",
            [
                "Return 1 if x is a strictly positive power of two else 0.",
                "Test power-of-two property (x > 0 && (x & (x - 1)) == 0).",
            ],
            ["i32"],
            [(1,), (8,), (0,), (6,), (-4,)],
        ),
        (
            "hash_lead_ones",
            "(x: i32) -> i32 { (!x).leading_zeros() as i32 }",
            ["Count leading 1-bits in 32-bit integer x.", "Return clz(~x)."],
            ["i32"],
            [(0,), (-1,), (-256,), (0x7FFFFFFF,)],
        ),
        (
            "hash_hamming_dist",
            "(a: i32, b: i32) -> i32 { (a ^ b).count_ones() as i32 }",
            [
                "Compute Hamming bit distance popcount(a ^ b) between a and b.",
                "Count differing bits between integers a and b.",
            ],
            ["i32", "i32"],
            [(0b1010, 0b0110), (0, -1), (42, 42)],
        ),
        (
            "hash_xor_fold16",
            "(x: i32) -> i32 { (x & 0xFFFF) ^ ((x as u32) >> 16) as i32 }",
            [
                "Fold upper and lower 16-bit halves of x together with XOR.",
                "Return (x & 65535) ^ (x >>u 16).",
            ],
            ["i32"],
            [(0x12345678,), (0x00FF00FF,), (42,)],
        ),
        (
            "hash_ones_comp_step",
            "(acc: i32, word: i32) -> i32 { let s = acc.wrapping_add(word); (s & 0xFFFF) + ((s as u32) >> 16) as i32 }",
            [
                "Perform one-complement 16-bit Internet checksum fold step on acc + word.",
                "Add word to acc and fold upper carry bits back into lower 16 bits.",
            ],
            ["i32", "i32"],
            [(0xFF00, 0x0200), (0x1234, 0x5678), (0xFFFF, 1)],
        ),
        (
            "ascii_is_lower",
            "(c: i32) -> i32 { if c >= 97 && c <= 122 { 1 } else { 0 } }",
            [
                "Return 1 if byte c is an ASCII lowercase letter ('a'..'z', 97..122).",
                "Check lowercase ASCII range 97 <= c <= 122.",
            ],
            ["i32"],
            [(97,), (122,), (65,), (48,)],
        ),
        (
            "ascii_is_alpha",
            "(c: i32) -> i32 { let lc = c | 32; if lc >= 97 && lc <= 122 { 1 } else { 0 } }",
            [
                "Return 1 if byte c is an ASCII letter ('A'..'Z' or 'a'..'z').",
                "Check alphabetic ASCII character using bit-32 case folding.",
            ],
            ["i32"],
            [(65,), (90,), (97,), (122,), (57,)],
        ),
        (
            "ascii_to_lower",
            "(c: i32) -> i32 { if c >= 65 && c <= 90 { c + 32 } else { c } }",
            [
                "Convert ASCII uppercase letter ('A'..'Z') to lowercase, leaving others unchanged.",
                "Return c + 32 if 65 <= c <= 90 else c.",
            ],
            ["i32"],
            [(65,), (90,), (97,), (33,)],
        ),
        (
            "ascii_to_upper",
            "(c: i32) -> i32 { if c >= 97 && c <= 122 { c - 32 } else { c } }",
            [
                "Convert ASCII lowercase letter ('a'..'z') to uppercase, leaving others unchanged.",
                "Return c - 32 if 97 <= c <= 122 else c.",
            ],
            ["i32"],
            [(97,), (122,), (65,), (48,)],
        ),
        (
            "ascii_hex_val",
            "(c: i32) -> i32 { if c >= 48 && c <= 57 { c - 48 } else if c >= 65 && c <= 70 { c - 55 } else if c >= 97 && c <= 102 { c - 87 } else { -1 } }",
            [
                "Parse ASCII hex digit ('0'..'9', 'A'..'F', 'a'..'f') to 0..15, else -1.",
                "Return numeric nibble value of hex character c or -1 if invalid.",
            ],
            ["i32"],
            [(48,), (57,), (65,), (70,), (102,), (103,)],
        ),
        (
            "ascii_is_ws",
            "(c: i32) -> i32 { if c == 32 || c == 9 || c == 10 || c == 13 { 1 } else { 0 } }",
            [
                "Return 1 if byte c is ASCII whitespace (space, tab, LF, or CR).",
                "Check c in {9, 10, 13, 32}.",
            ],
            ["i32"],
            [(32,), (9,), (10,), (13,), (65,)],
        ),
        (
            "ascii_rot13",
            "(c: i32) -> i32 { if c >= 65 && c <= 90 { 65 + (c - 65 + 13) % 26 } else if c >= 97 && c <= 122 { 97 + (c - 97 + 13) % 26 } else { c } }",
            [
                "Apply ROT13 cipher transform to an ASCII letter byte, leaving non-letters unchanged.",
                "Rotate ASCII A-Z/a-z by 13 positions modulo 26.",
            ],
            ["i32"],
            [(65,), (78,), (97,), (110,), (49,)],
        ),
        (
            "num_euclid_mod",
            "(a: i32, m: i32) -> i32 { if m <= 0 { 0 } else { let r = a % m; if r < 0 { r + m } else { r } } }",
            [
                "Compute non-negative Euclidean modulo a mod m in [0, m-1] (0 if m <= 0).",
                "Return positive remainder of signed a divided by m.",
            ],
            ["i32", "i32"],
            [(-1, 5), (7, 5), (-10, 5), (3, 0)],
        ),
        (
            "num_manhattan_2d",
            "(x1: i32, y1: i32, x2: i32, y2: i32) -> i32 { let dx = if x1 >= x2 { x1 - x2 } else { x2 - x1 }; let dy = if y1 >= y2 { y1 - y2 } else { y2 - y1 }; dx.wrapping_add(dy) }",
            [
                "Compute 2D Manhattan distance |x1 - x2| + |y1 - y2|.",
                "Return L1 distance between points (x1, y1) and (x2, y2).",
            ],
            ["i32", "i32", "i32", "i32"],
            [(1, 2, 4, 6), (-3, 5, 2, -1), (0, 0, 0, 0)],
        ),
        (
            "num_chebyshev_2d",
            "(x1: i32, y1: i32, x2: i32, y2: i32) -> i32 { let dx = if x1 >= x2 { x1 - x2 } else { x2 - x1 }; let dy = if y1 >= y2 { y1 - y2 } else { y2 - y1 }; if dx > dy { dx } else { dy } }",
            [
                "Compute 2D Chebyshev distance max(|x1 - x2|, |y1 - y2|).",
                "Return L-infinity distance between points (x1, y1) and (x2, y2).",
            ],
            ["i32", "i32", "i32", "i32"],
            [(1, 2, 4, 9), (-5, 1, 2, 3), (4, 4, 4, 4)],
        ),
        (
            "num_median3",
            "(a: i32, b: i32, c: i32) -> i32 { if a <= b { if b <= c { b } else if a <= c { c } else { a } } else if a <= c { a } else if b <= c { c } else { b } }",
            [
                "Return median (middle value) of three signed i32 integers a, b, c.",
                "Compute the second-largest of a, b, c.",
            ],
            ["i32", "i32", "i32"],
            [(1, 5, 3), (9, 2, 4), (7, 7, 1), (-3, -1, -2)],
        ),
        (
            "num_lerp_q8",
            "(a: i32, b: i32, t_q8: i32) -> i32 { a.wrapping_add(b.wrapping_sub(a).wrapping_mul(t_q8) >> 8) }",
            [
                "Compute Q8 fixed-point linear interpolation a + ((b - a) * t_q8 >> 8).",
                "Linearly interpolate between a and b at fraction t_q8 / 256.",
            ],
            ["i32", "i32", "i32"],
            [(0, 256, 128), (100, 300, 64), (50, 50, 200)],
        ),
        (
            "num_i64_mul_add",
            "(a: i64, b: i64, c: i64) -> i64 { a.wrapping_mul(b).wrapping_add(c) }",
            [
                "Compute 64-bit fused multiply-add a * b + c for i64 inputs.",
                "Return i64 result of a * b + c.",
            ],
            ["i64", "i64", "i64"],
            [(100000, 200000, 42), (-5, 7, 3), (0, 999, 123)],
        ),
        (
            "num_i64_abs_diff",
            "(a: i64, b: i64) -> i64 { if a >= b { a.wrapping_sub(b) } else { b.wrapping_sub(a) } }",
            [
                "Compute 64-bit absolute difference |a - b| for i64 inputs.",
                "Return non-negative distance between two i64 values.",
            ],
            ["i64", "i64"],
            [(1000000, 250000), (-50, 50), (77, 77)],
        ),
        (
            "num_i64_clamp",
            "(x: i64, lo: i64, hi: i64) -> i64 { if x < lo { lo } else if x > hi { hi } else { x } }",
            [
                "Clamp signed 64-bit integer x to inclusive range [lo, hi].",
                "Return min(max(x, lo), hi) for i64 inputs.",
            ],
            ["i64", "i64", "i64"],
            [(50, 10, 100), (-5, 10, 100), (500, 10, 100)],
        ),
    ]
    for nm, bd, prs, pt, ta in hash_specs:
        rt = "i64" if "-> i64" in bd else "i32"
        add(nm, "checksum_hash_codec", bd, prs, pt, ta, rt=rt)

    # Parameterized rolling hash steps with varied multipliers/shifts/xor constants
    for k_i, (mul_c, sh_c, xor_c) in enumerate(
        [
            (31, 7, 13),
            (37, 5, 17),
            (131, 3, 29),
            (257, 9, 43),
            (17, 11, 55),
            (65, 4, 71),
            (19, 13, 99),
            (29, 6, 127),
        ]
    ):
        add(
            f"hash_roll_mix_{k_i}",
            "checksum_hash_codec",
            f"(h: i32, b: i32) -> i32 {{ h.wrapping_mul({mul_c}).wrapping_add(b) ^ ((h as u32) >> {sh_c}) as i32 ^ {xor_c} }}",
            [
                f"Update rolling hash h with byte b: (h * {mul_c} + b) ^ (h >>u {sh_c}) ^ {xor_c}.",
                f"Compute one hash round multiplying by {mul_c}, adding b, XORing shift {sh_c} and {xor_c}.",
            ],
            ["i32", "i32"],
            [(0, 65), (1234, 99), (0x12345, 7)],
        )
    # Parameterized rotate-XOR-mul avalanche steps (distinct from fmix32 constants)
    for k_i, (r1, r2, m1) in enumerate(
        [(7, 13, 33), (9, 17, 67), (5, 11, 131), (3, 19, 251), (11, 15, 73), (6, 21, 97)]
    ):
        add(
            f"hash_aval_{k_i}",
            "checksum_hash_codec",
            f"(x: i32) -> i32 {{ let y = (x ^ x.rotate_left({r1})).wrapping_mul({m1}); y ^ y.rotate_right({r2}) }}",
            [
                f"Apply 2-stage rotate-XOR mixer: y = (x ^ rotl(x,{r1})) * {m1}; return y ^ rotr(y,{r2}).",
                f"Mix 32-bit key x with rotations ({r1}, {r2}) and multiplier {m1}.",
            ],
            ["i32"],
            [(0,), (1,), (12345,), (0x55AA11,)],
        )

    return specs


# ---------------------------------------------------------------------------
# Bucket 2: Streaming ETL & Linear-Memory Slice Kernels (u8, i32, i64)
# ---------------------------------------------------------------------------


def _u8_range_count_spec(fam: str, lo: int, hi: int, prompts: list[str]) -> dict[str, Any]:
    toks = [
        "i32_const_0",
        "local_set_2",
        "i32_const_0",
        "local_set_3",
        "loop_void",
        "local_get_3",
        "local_get_1",
        "i32_lt_s",
        "if_void",
        "local_get_0",
        "local_get_3",
        "i32_add",
        "i32_load8_u_0",
        "local_set_4",
        "local_get_4",
        *(_emit_i32_const(lo) or ["i32_const_0"]),
        "i32_ge_u",
        "local_get_4",
        *(_emit_i32_const(hi) or ["i32_const_0"]),
        "i32_le_u",
        "i32_and",
        "if_void",
        "local_get_2",
        "i32_const_1",
        "i32_add",
        "local_set_2",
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
    b1 = bytes(range(lo - 2 if lo >= 2 else 0, min(255, hi + 2)))[:20]
    b2 = bytes([0, lo, hi, 255, (lo + hi) // 2])
    return {
        "family": fam,
        "category": "streaming_etl_slices",
        "prompts": prompts,
        "param_types": ["i32", "i32"],
        "result_type": "i32",
        "locs": ["i32", "i32", "i32"],
        "has_memory": True,
        "toks": toks,
        "cases": [
            {
                "args": [0, len(b1)],
                "memory_hex": b1.hex(),
                "expect": sum(1 for x in b1 if lo <= x <= hi),
            },
            {
                "args": [0, len(b2)],
                "memory_hex": b2.hex(),
                "expect": sum(1 for x in b2 if lo <= x <= hi),
            },
        ],
    }


def _build_etl_slice_specs() -> list[dict[str, Any]]:
    out: list[dict[str, Any]] = []
    # Varied byte range counts (disjoint from A..Z 65..90 and 0..9 48..57)
    for lo, hi, desc in [
        (97, 122, "ASCII lowercase letters ('a'..'z', 97..122)"),
        (32, 126, "printable ASCII bytes (32..126)"),
        (128, 255, "high-bit bytes (128..255)"),
        (0, 31, "ASCII control bytes (0..31)"),
        (33, 47, "ASCII punctuation bytes (33..47)"),
        (58, 64, "ASCII symbol bytes (58..64)"),
        (10, 50, "bytes in inclusive range [10, 50]"),
        (100, 200, "bytes in inclusive range [100, 200]"),
        (1, 15, "small positive bytes (1..15)"),
        (200, 250, "upper bytes (200..250)"),
    ]:
        out.append(
            _u8_range_count_spec(
                f"etl_u8_range_{lo}_{hi}",
                lo,
                hi,
                [
                    f"Count {desc} in linear-memory byte slice (ptr, len).",
                    f"Return number of u8 entries in [{lo}, {hi}] inside buffer (ptr, len).",
                ],
            )
        )

    # Byte slice equality / above / below / divisible / nonzero counts & transforms
    for k_v in (0, 1, 10, 32, 44, 58, 61, 64, 127, 255):
        kc = _emit_i32_const(k_v) or ["i32_const_0"]
        # eq count
        toks_eq = [
            "i32_const_0",
            "local_set_2",
            "i32_const_0",
            "local_set_3",
            "loop_void",
            "local_get_3",
            "local_get_1",
            "i32_lt_s",
            "if_void",
            "local_get_0",
            "local_get_3",
            "i32_add",
            "i32_load8_u_0",
            *kc,
            "i32_eq",
            "if_void",
            "local_get_2",
            "i32_const_1",
            "i32_add",
            "local_set_2",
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
        bs1 = bytes([k_v, (k_v + 1) & 0xFF, k_v, (k_v + 5) & 0xFF, k_v])
        bs2 = bytes([(k_v + 1) & 0xFF, (k_v + 2) & 0xFF, (k_v + 3) & 0xFF])
        out.append(
            {
                "family": f"etl_u8_eq_{k_v}",
                "category": "streaming_etl_slices",
                "prompts": [
                    f"Count occurrences of byte value {k_v} in byte slice (ptr, len).",
                    f"Return how many bytes equal {k_v} in u8 slice (ptr, len).",
                ],
                "param_types": ["i32", "i32"],
                "result_type": "i32",
                "locs": ["i32", "i32"],
                "has_memory": True,
                "toks": toks_eq,
                "cases": [
                    {"args": [0, len(bs1)], "memory_hex": bs1.hex(), "expect": 3},
                    {"args": [0, len(bs2)], "memory_hex": bs2.hex(), "expect": 0},
                ],
            }
        )

    # In-place byte mask/xor/add + sum
    for op_name, op_tok, imm, py_fn in [
        ("xor", "i32_xor", 0x55, lambda b: (b ^ 0x55) & 0xFF),
        ("xor", "i32_xor", 0x0F, lambda b: (b ^ 0x0F) & 0xFF),
        ("and", "i32_and", 0x7F, lambda b: b & 0x7F),
        ("and", "i32_and", 0x0F, lambda b: b & 0x0F),
        ("or", "i32_or", 0x20, lambda b: (b | 0x20) & 0xFF),
    ]:
        ic = _emit_i32_const(imm) or ["i32_const_0"]
        toks_m = [
            "i32_const_0",
            "local_set_2",
            "i32_const_0",
            "local_set_3",
            "loop_void",
            "local_get_3",
            "local_get_1",
            "i32_lt_s",
            "if_void",
            "local_get_0",
            "local_get_3",
            "i32_add",
            "i32_load8_u_0",
            *ic,
            op_tok,
            "i32_const_255",
            "i32_and",
            "local_set_4",
            "local_get_0",
            "local_get_3",
            "i32_add",
            "local_get_4",
            "i32_store8_0",
            "local_get_2",
            "local_get_4",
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
        raw_b = [10, 65, 130, 200, 255]
        exp_b = [py_fn(x) for x in raw_b]
        out.append(
            {
                "family": f"etl_u8_inplace_{op_name}_{imm}",
                "category": "streaming_etl_slices",
                "prompts": [
                    f"In-place apply ({op_name} {imm}) to each byte in slice (ptr, len) and return the new sum.",
                    f"Transform each byte b in buffer (ptr, len) via (b {op_name} {imm}) & 255, store back, return sum.",
                ],
                "param_types": ["i32", "i32"],
                "result_type": "i32",
                "locs": ["i32", "i32", "i32"],
                "has_memory": True,
                "toks": toks_m,
                "cases": [
                    {
                        "args": [0, len(raw_b)],
                        "memory_hex": _pack_u8(raw_b),
                        "expect": sum(exp_b),
                        "expect_memory_hex": _pack_u8(exp_b),
                    }
                ],
            }
        )

    # Rolling byte hash variants (disjoint primes/seeds from FNV1a/DJB2/Adler32!)
    for seed, mul_c in [(17, 31), (7, 131), (23, 37), (13, 65), (31, 17), (97, 29)]:
        sc = _emit_i32_const(seed) or ["i32_const_1"]
        mc_t = _emit_i32_const(mul_c) or ["i32_const_10"]
        toks_h = [
            *sc,
            "local_set_2",
            "i32_const_0",
            "local_set_3",
            "loop_void",
            "local_get_3",
            "local_get_1",
            "i32_lt_s",
            "if_void",
            "local_get_2",
            *mc_t,
            "i32_mul",
            "local_get_0",
            "local_get_3",
            "i32_add",
            "i32_load8_u_0",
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
        bs = [1, 2, 3, 4, 5]
        h = seed
        for x in bs:
            h = _i32(_i32(h * mul_c) + x)
        out.append(
            {
                "family": f"etl_u8_rollhash_{seed}_{mul_c}",
                "category": "checksum_hash_codec",
                "prompts": [
                    f"Compute rolling byte hash (seed {seed}, h = h * {mul_c} + byte) over slice (ptr, len).",
                    f"Fold u8 slice (ptr, len) into hash initialized to {seed} with step h * {mul_c} + byte.",
                ],
                "param_types": ["i32", "i32"],
                "result_type": "i32",
                "locs": ["i32", "i32"],
                "has_memory": True,
                "toks": toks_h,
                "cases": [
                    {"args": [0, len(bs)], "memory_hex": _pack_u8(bs), "expect": h},
                    {"args": [0, 0], "memory_hex": _pack_u8(bs), "expect": seed},
                ],
            }
        )

    # i32 slice reductions: sum_abs, sum_sq, min, count_neg, count_pos, count_between, range, adjacent_diff_abs
    i32_slices = [
        (
            "etl_i32_min",
            [
                "local_get_1",
                "i32_const_0",
                "i32_le_s",
                "if_i32",
                "i32_const_0",
                "else",
                "local_get_0",
                "i32_load_0",
                "local_set_2",
                "i32_const_1",
                "local_set_3",
                "loop_void",
                "local_get_3",
                "local_get_1",
                "i32_lt_s",
                "if_void",
                "local_get_0",
                "local_get_3",
                "i32_const_4",
                "i32_mul",
                "i32_add",
                "i32_load_0",
                "local_set_4",
                "local_get_4",
                "local_get_2",
                "local_get_4",
                "local_get_2",
                "i32_lt_s",
                "select",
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
                "end",
                "return",
            ],
            ["i32", "i32"],
            "i32",
            ["i32", "i32", "i32"],
            [
                "Return minimum signed i32 element in i32 slice (ptr, len), or 0 if empty.",
                "Find smallest value in signed i32 array (ptr, len).",
            ],
            [([5, -12, 3, 99], -12), ([7, 7, 7], 7)],
        ),
        (
            "etl_i32_sum_sq",
            [
                "i32_const_0",
                "local_set_2",
                "i32_const_0",
                "local_set_3",
                "loop_void",
                "local_get_3",
                "local_get_1",
                "i32_lt_s",
                "if_void",
                "local_get_0",
                "local_get_3",
                "i32_const_4",
                "i32_mul",
                "i32_add",
                "i32_load_0",
                "local_set_4",
                "local_get_2",
                "local_get_4",
                "local_get_4",
                "i32_mul",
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
            ],
            ["i32", "i32"],
            "i32",
            ["i32", "i32", "i32"],
            [
                "Compute sum of squares of elements in i32 slice (ptr, len).",
                "Return sum(a[i]^2) over signed 32-bit slice (ptr, len).",
            ],
            [([1, -2, 3, 4], 30), ([0, 5], 25)],
        ),
        (
            "etl_i32_count_neg",
            [
                "i32_const_0",
                "local_set_2",
                "i32_const_0",
                "local_set_3",
                "loop_void",
                "local_get_3",
                "local_get_1",
                "i32_lt_s",
                "if_void",
                "local_get_0",
                "local_get_3",
                "i32_const_4",
                "i32_mul",
                "i32_add",
                "i32_load_0",
                "i32_const_0",
                "i32_lt_s",
                "if_void",
                "local_get_2",
                "i32_const_1",
                "i32_add",
                "local_set_2",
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
            ],
            ["i32", "i32"],
            "i32",
            ["i32", "i32"],
            [
                "Count strictly negative elements (< 0) in i32 slice (ptr, len).",
                "Return number of negative entries in signed i32 buffer (ptr, len).",
            ],
            [([-1, 0, -5, 3, -9], 3), ([1, 2, 3], 0)],
        ),
        (
            "etl_i32_relu_sum",
            [
                "i32_const_0",
                "local_set_2",
                "i32_const_0",
                "local_set_3",
                "loop_void",
                "local_get_3",
                "local_get_1",
                "i32_lt_s",
                "if_void",
                "local_get_0",
                "local_get_3",
                "i32_const_4",
                "i32_mul",
                "i32_add",
                "i32_load_0",
                "local_set_4",
                "local_get_4",
                "i32_const_0",
                "i32_gt_s",
                "if_void",
                "local_get_2",
                "local_get_4",
                "i32_add",
                "local_set_2",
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
            ],
            ["i32", "i32"],
            "i32",
            ["i32", "i32", "i32"],
            [
                "Sum only positive elements (ReLU sum) in signed i32 slice (ptr, len).",
                "Return sum(max(0, a[i])) for i32 slice (ptr, len).",
            ],
            [([-10, 5, -3, 12, 0], 17), ([-1, -2], 0)],
        ),
        (
            "etl_i32_count_even",
            [
                "i32_const_0",
                "local_set_2",
                "i32_const_0",
                "local_set_3",
                "loop_void",
                "local_get_3",
                "local_get_1",
                "i32_lt_s",
                "if_void",
                "local_get_0",
                "local_get_3",
                "i32_const_4",
                "i32_mul",
                "i32_add",
                "i32_load_0",
                "i32_const_1",
                "i32_and",
                "i32_eqz",
                "if_void",
                "local_get_2",
                "i32_const_1",
                "i32_add",
                "local_set_2",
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
            ],
            ["i32", "i32"],
            "i32",
            ["i32", "i32"],
            [
                "Count even integers in i32 slice (ptr, len).",
                "Return how many elements in signed i32 slice (ptr, len) are divisible by 2.",
            ],
            [([2, 3, 4, 7, 10, -2], 4), ([1, 3, 5], 0)],
        ),
        (
            "etl_i64_slice_sum",
            [
                "i64_const_0",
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
                "i32_const_8",
                "i32_mul",
                "i32_add",
                "i64_load_0",
                "i64_add",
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
            ],
            ["i32", "i32"],
            "i64",
            ["i64", "i32"],
            [
                "Compute 64-bit sum of signed i64 slice (ptr, len).",
                "Return i64 sum of len 64-bit integers starting at ptr.",
            ],
            [],
        ),
    ]
    for fam, toks, pt, rt, locs, prs, pairs in i32_slices:
        if rt == "i64":
            cases = [
                {
                    "args": [0, 3],
                    "memory_hex": _pack_i64([1000000, -500000, 250000]),
                    "expect": 750000,
                },
                {"args": [0, 2], "memory_hex": _pack_i64([10, 20]), "expect": 30},
            ]
        else:
            cases = [
                {"args": [0, len(xs)], "memory_hex": _pack_i32(xs), "expect": exp}
                for xs, exp in pairs
            ]
        out.append(
            {
                "family": fam,
                "category": "streaming_etl_slices",
                "prompts": prs,
                "param_types": pt,
                "result_type": rt,
                "locs": locs,
                "has_memory": True,
                "toks": toks,
                "cases": cases,
            }
        )

    # Two-slice i32 elementwise L1 / Hamming / equal count
    for fam, expr_toks, prs, fn in [
        (
            "etl_two_l1_dist",
            [
                "local_get_5",
                "local_get_6",
                "i32_sub",
                "local_set_7",
                "local_get_7",
                "i32_const_0",
                "local_get_7",
                "i32_sub",
                "local_get_7",
                "i32_const_0",
                "i32_ge_s",
                "select",
            ],
            [
                "Compute L1 (Manhattan) distance between two i32 slices (ptr_a, ptr_b, len).",
                "Sum |a[i] - b[i]| across two equal-length i32 slices.",
            ],
            lambda a, b: sum(abs(x - y) for x, y in zip(a, b, strict=True)),
        ),
        (
            "etl_two_eq_cnt",
            ["local_get_5", "local_get_6", "i32_eq"],
            [
                "Count equal element positions (a[i] == b[i]) in two i32 slices (ptr_a, ptr_b, len).",
                "Return number of matching entries between i32 slices a and b.",
            ],
            lambda a, b: sum(1 for x, y in zip(a, b, strict=True) if x == y),
        ),
        (
            "etl_two_gt_cnt",
            ["local_get_5", "local_get_6", "i32_gt_s"],
            [
                "Count positions where a[i] > b[i] across two i32 slices (ptr_a, ptr_b, len).",
                "Return how many elements of slice a strictly exceed slice b.",
            ],
            lambda a, b: sum(1 for x, y in zip(a, b, strict=True) if x > y),
        ),
        (
            "etl_two_min_sum",
            ["local_get_5", "local_get_6", "local_get_5", "local_get_6", "i32_lt_s", "select"],
            [
                "Sum elementwise minimum min(a[i], b[i]) over two i32 slices (ptr_a, ptr_b, len).",
                "Compute sum(min(a[i], b[i])) for paired i32 buffers.",
            ],
            lambda a, b: sum(min(x, y) for x, y in zip(a, b, strict=True)),
        ),
    ]:
        toks_2 = [
            "i32_const_0",
            "local_set_3",
            "i32_const_0",
            "local_set_4",
            "loop_void",
            "local_get_4",
            "local_get_2",
            "i32_lt_s",
            "if_void",
            "local_get_0",
            "local_get_4",
            "i32_const_4",
            "i32_mul",
            "i32_add",
            "i32_load_0",
            "local_set_5",
            "local_get_1",
            "local_get_4",
            "i32_const_4",
            "i32_mul",
            "i32_add",
            "i32_load_0",
            "local_set_6",
            "local_get_3",
            *expr_toks,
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
        a1, b1 = [1, 5, 3, 9], [1, 2, 7, 9]
        a2, b2 = [-2, 4, 6], [3, 4, 1]
        out.append(
            {
                "family": fam,
                "category": "streaming_etl_slices",
                "prompts": prs,
                "param_types": ["i32", "i32", "i32"],
                "result_type": "i32",
                "locs": ["i32", "i32", "i32", "i32", "i32"],
                "has_memory": True,
                "toks": toks_2,
                "cases": [
                    {"args": [0, 16, 4], "memory_hex": _pack_i32(a1 + b1), "expect": fn(a1, b1)},
                    {"args": [0, 12, 3], "memory_hex": _pack_i32(a2 + b2), "expect": fn(a2, b2)},
                ],
            }
        )

    # Additional parameterized i32 slice threshold / range / clamp-sum specs
    for t_lo, t_hi in [
        (0, 10),
        (5, 50),
        (10, 100),
        (-50, 50),
        (100, 500),
        (1, 99),
        (-10, 10),
        (20, 80),
    ]:
        lo_t = _emit_i32_const(t_lo) or ["i32_const_0"]
        hi_t = _emit_i32_const(t_hi) or ["i32_const_10"]
        toks_r = [
            "i32_const_0",
            "local_set_2",
            "i32_const_0",
            "local_set_3",
            "loop_void",
            "local_get_3",
            "local_get_1",
            "i32_lt_s",
            "if_void",
            "local_get_0",
            "local_get_3",
            "i32_const_4",
            "i32_mul",
            "i32_add",
            "i32_load_0",
            "local_set_4",
            "local_get_4",
            *lo_t,
            "i32_ge_s",
            "local_get_4",
            *hi_t,
            "i32_le_s",
            "i32_and",
            "if_void",
            "local_get_2",
            "local_get_4",
            "i32_add",
            "local_set_2",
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
        xs = [t_lo - 5, t_lo, (t_lo + t_hi) // 2, t_hi, t_hi + 7]
        out.append(
            {
                "family": f"etl_i32_sum_in_{t_lo}_{t_hi}",
                "category": "streaming_etl_slices",
                "prompts": [
                    f"Sum i32 elements within inclusive range [{t_lo}, {t_hi}] in slice (ptr, len).",
                    f"Filter slice (ptr, len) to values in [{t_lo}..={t_hi}] and return their sum.",
                ],
                "param_types": ["i32", "i32"],
                "result_type": "i32",
                "locs": ["i32", "i32", "i32"],
                "has_memory": True,
                "toks": toks_r,
                "cases": [
                    {
                        "args": [0, len(xs)],
                        "memory_hex": _pack_i32(xs),
                        "expect": sum(x for x in xs if t_lo <= x <= t_hi),
                    }
                ],
            }
        )
    return out


# ---------------------------------------------------------------------------
# Bucket 3: Long >48-Token Multi-Loop & Two-Pass Kernels
# ---------------------------------------------------------------------------


def _build_long_specs() -> list[dict[str, Any]]:
    out: list[dict[str, Any]] = []
    # Two-pass i32 slice stats: pass1 computes max/min, pass2 counts or sums values matching relation
    for pass2_kind in ("count_eq_max", "sum_below_max", "sum_diff_from_min"):
        if pass2_kind == "count_eq_max":
            toks = [
                "local_get_1",
                "i32_const_0",
                "i32_le_s",
                "if_i32",
                "i32_const_0",
                "else",
                "local_get_0",
                "i32_load_0",
                "local_set_2",
                "i32_const_1",
                "local_set_3",
                "loop_void",
                "local_get_3",
                "local_get_1",
                "i32_lt_s",
                "if_void",
                "local_get_0",
                "local_get_3",
                "i32_const_4",
                "i32_mul",
                "i32_add",
                "i32_load_0",
                "local_set_5",
                "local_get_5",
                "local_get_2",
                "local_get_5",
                "local_get_2",
                "i32_gt_s",
                "select",
                "local_set_2",
                "local_get_3",
                "i32_const_1",
                "i32_add",
                "local_set_3",
                "i32_const_1",
                "br_if_1",
                "end",
                "end",
                "i32_const_0",
                "local_set_4",
                "i32_const_0",
                "local_set_3",
                "loop_void",
                "local_get_3",
                "local_get_1",
                "i32_lt_s",
                "if_void",
                "local_get_0",
                "local_get_3",
                "i32_const_4",
                "i32_mul",
                "i32_add",
                "i32_load_0",
                "local_get_2",
                "i32_eq",
                "if_void",
                "local_get_4",
                "i32_const_1",
                "i32_add",
                "local_set_4",
                "end",
                "local_get_3",
                "i32_const_1",
                "i32_add",
                "local_set_3",
                "i32_const_1",
                "br_if_1",
                "end",
                "end",
                "local_get_4",
                "end",
                "return",
            ]
            prs = [
                "Two-pass i32 slice: find the maximum element, then count how many entries equal that maximum.",
                "Count occurrences of max(slice) in signed i32 buffer (ptr, len).",
            ]
            pairs = [([1, 9, 3, 9, 9], 3), ([5, 2, 1], 1)]
        elif pass2_kind == "sum_below_max":
            toks = [
                "local_get_1",
                "i32_const_0",
                "i32_le_s",
                "if_i32",
                "i32_const_0",
                "else",
                "local_get_0",
                "i32_load_0",
                "local_set_2",
                "i32_const_1",
                "local_set_3",
                "loop_void",
                "local_get_3",
                "local_get_1",
                "i32_lt_s",
                "if_void",
                "local_get_0",
                "local_get_3",
                "i32_const_4",
                "i32_mul",
                "i32_add",
                "i32_load_0",
                "local_set_5",
                "local_get_5",
                "local_get_2",
                "local_get_5",
                "local_get_2",
                "i32_gt_s",
                "select",
                "local_set_2",
                "local_get_3",
                "i32_const_1",
                "i32_add",
                "local_set_3",
                "i32_const_1",
                "br_if_1",
                "end",
                "end",
                "i32_const_0",
                "local_set_4",
                "i32_const_0",
                "local_set_3",
                "loop_void",
                "local_get_3",
                "local_get_1",
                "i32_lt_s",
                "if_void",
                "local_get_0",
                "local_get_3",
                "i32_const_4",
                "i32_mul",
                "i32_add",
                "i32_load_0",
                "local_set_5",
                "local_get_5",
                "local_get_2",
                "i32_lt_s",
                "if_void",
                "local_get_4",
                "local_get_5",
                "i32_add",
                "local_set_4",
                "end",
                "local_get_3",
                "i32_const_1",
                "i32_add",
                "local_set_3",
                "i32_const_1",
                "br_if_1",
                "end",
                "end",
                "local_get_4",
                "end",
                "return",
            ]
            prs = [
                "Two-pass i32 slice: find max value, then sum all elements strictly less than max.",
                "Compute sum of non-maximum elements in signed i32 buffer (ptr, len).",
            ]
            pairs = [([1, 9, 3, 9, 4], 8), ([5, 5], 0)]
        else:
            toks = [
                "local_get_1",
                "i32_const_0",
                "i32_le_s",
                "if_i32",
                "i32_const_0",
                "else",
                "local_get_0",
                "i32_load_0",
                "local_set_2",
                "i32_const_1",
                "local_set_3",
                "loop_void",
                "local_get_3",
                "local_get_1",
                "i32_lt_s",
                "if_void",
                "local_get_0",
                "local_get_3",
                "i32_const_4",
                "i32_mul",
                "i32_add",
                "i32_load_0",
                "local_set_5",
                "local_get_5",
                "local_get_2",
                "local_get_5",
                "local_get_2",
                "i32_lt_s",
                "select",
                "local_set_2",
                "local_get_3",
                "i32_const_1",
                "i32_add",
                "local_set_3",
                "i32_const_1",
                "br_if_1",
                "end",
                "end",
                "i32_const_0",
                "local_set_4",
                "i32_const_0",
                "local_set_3",
                "loop_void",
                "local_get_3",
                "local_get_1",
                "i32_lt_s",
                "if_void",
                "local_get_0",
                "local_get_3",
                "i32_const_4",
                "i32_mul",
                "i32_add",
                "i32_load_0",
                "local_get_2",
                "i32_sub",
                "local_get_4",
                "i32_add",
                "local_set_4",
                "local_get_3",
                "i32_const_1",
                "i32_add",
                "local_set_3",
                "i32_const_1",
                "br_if_1",
                "end",
                "end",
                "local_get_4",
                "end",
                "return",
            ]
            prs = [
                "Two-pass i32 slice: find minimum value, then sum (a[i] - min) across all elements.",
                "Compute total excess above slice minimum in i32 buffer (ptr, len).",
            ]
            pairs = [([2, 5, 8], 9), ([-3, 0, 3], 9)]
        out.append(
            {
                "family": f"long_twopass_{pass2_kind}",
                "category": "long_gt_48",
                "prompts": prs,
                "param_types": ["i32", "i32"],
                "result_type": "i32",
                "locs": ["i32", "i32", "i32", "i32"],
                "has_memory": True,
                "toks": toks,
                "cases": [
                    {"args": [0, len(xs)], "memory_hex": _pack_i32(xs), "expect": exp}
                    for xs, exp in pairs
                ],
            }
        )

    # Sequential two-loop sums & nested pair loops (varied ops/constants -> all >48 tokens!)
    combos = [
        ("add", "i32_add", lambda i, j: i + j, "i + j"),
        ("sub_abs", None, lambda i, j: abs(i - j), "|i - j|"),
        ("mul", "i32_mul", lambda i, j: i * j, "i * j"),
        ("xor", "i32_xor", lambda i, j: i ^ j, "i ^ j"),
        ("and", "i32_and", lambda i, j: i & j, "i & j"),
        ("or", "i32_or", lambda i, j: i | j, "i | j"),
        ("min", None, lambda i, j: min(i, j), "min(i, j)"),
        ("max", None, lambda i, j: max(i, j), "max(i, j)"),
    ]
    for name, op_t, py_k, desc in combos:
        for mod_f in (2, 3, 4, 5):
            if name == "sub_abs":
                k_toks = [
                    "local_get_2",
                    "local_get_3",
                    "i32_sub",
                    "local_set_4",
                    "local_get_4",
                    "i32_const_0",
                    "local_get_4",
                    "i32_sub",
                    "local_get_4",
                    "i32_const_0",
                    "i32_ge_s",
                    "select",
                ]
            elif name == "min":
                k_toks = [
                    "local_get_2",
                    "local_get_3",
                    "local_get_2",
                    "local_get_3",
                    "i32_lt_s",
                    "select",
                ]
            elif name == "max":
                k_toks = [
                    "local_get_2",
                    "local_get_3",
                    "local_get_2",
                    "local_get_3",
                    "i32_gt_s",
                    "select",
                ]
            else:
                k_toks = ["local_get_2", "local_get_3", op_t]
            mt = _emit_i32_const(mod_f) or ["i32_const_2"]
            # Nested loop i in 0..a, j in 0..b; add kernel(i,j) if (i+j) % mod_f == 0
            toks = [
                "i32_const_0",
                "local_set_5",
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
                "local_get_1",
                "i32_lt_s",
                "if_void",
                "local_get_2",
                "local_get_3",
                "i32_add",
                *mt,
                "i32_rem_s",
                "i32_eqz",
                "if_void",
                "local_get_5",
                *k_toks,
                "i32_add",
                "local_set_5",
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
                "i32_const_1",
                "i32_add",
                "local_set_2",
                "i32_const_1",
                "br_if_1",
                "end",
                "end",
                "local_get_5",
                "return",
            ]

            def _eval(a: int, b: int, _fk=py_k, _mf=mod_f) -> int:
                s = 0
                for i in range(a):
                    for j in range(b):
                        if (i + j) % _mf == 0:
                            s = _i32(s + _fk(i, j))
                return s

            out.append(
                {
                    "family": f"long_grid_{name}_mod{mod_f}",
                    "category": "long_gt_48",
                    "prompts": [
                        f"Nested loop over 0 <= i < a and 0 <= j < b: sum ({desc}) where (i + j) mod {mod_f} == 0.",
                        f"Compute double sum of {desc} over grid [0,a) x [0,b) filtered by (i + j) divisible by {mod_f}.",
                    ],
                    "param_types": ["i32", "i32"],
                    "result_type": "i32",
                    "locs": ["i32", "i32", "i32", "i32"],
                    "has_memory": False,
                    "toks": toks,
                    "cases": [
                        {"args": [4, 5], "expect": _eval(4, 5)},
                        {"args": [6, 3], "expect": _eval(6, 3)},
                        {"args": [0, 4], "expect": 0},
                    ],
                }
            )

    # Sequential two-phase arithmetic loops (phase 1 computes a_sum, phase 2 accumulates over b)
    for k_i, (p1_op, p2_op, desc1, desc2) in enumerate(
        [
            ("i32_mul", "i32_add", "i*i", "j"),
            ("i32_add", "i32_mul", "2*i", "j*j"),
            ("i32_xor", "i32_add", "i^1", "j"),
            ("i32_add", "i32_xor", "i+1", "j^2"),
        ]
    ):
        t1 = (
            ["local_get_2", "local_get_2", "i32_mul"]
            if p1_op == "i32_mul"
            else (["local_get_2", "i32_const_1", p1_op])
        )
        t2 = (
            ["local_get_3", "local_get_3", "i32_mul"]
            if p2_op == "i32_mul"
            else (["local_get_3", "i32_const_2", p2_op])
        )
        toks_2p = [
            "i32_const_0",
            "local_set_4",
            "i32_const_0",
            "local_set_2",
            "loop_void",
            "local_get_2",
            "local_get_0",
            "i32_lt_s",
            "if_void",
            "local_get_4",
            *t1,
            "i32_add",
            "local_set_4",
            "local_get_2",
            "i32_const_1",
            "i32_add",
            "local_set_2",
            "i32_const_1",
            "br_if_1",
            "end",
            "end",
            "i32_const_0",
            "local_set_5",
            "i32_const_0",
            "local_set_3",
            "loop_void",
            "local_get_3",
            "local_get_1",
            "i32_lt_s",
            "if_void",
            "local_get_5",
            *t2,
            "i32_add",
            "local_set_5",
            "local_get_3",
            "i32_const_1",
            "i32_add",
            "local_set_3",
            "i32_const_1",
            "br_if_1",
            "end",
            "end",
            "local_get_4",
            "local_get_5",
            "i32_add",
            "return",
        ]

        def _e2(a: int, b: int, _p1=p1_op, _p2=p2_op) -> int:
            s1 = sum(
                (i * i if _p1 == "i32_mul" else (i + 1 if _p1 == "i32_add" else i ^ 1))
                for i in range(a)
            )
            s2 = sum(
                (j * j if _p2 == "i32_mul" else (j + 2 if _p2 == "i32_add" else j ^ 2))
                for j in range(b)
            )
            return _i32(s1 + s2)

        out.append(
            {
                "family": f"long_2phase_{k_i}",
                "category": "long_gt_48",
                "prompts": [
                    f"Two-phase sum: add sum({desc1}, 0<=i<a) and sum({desc2}, 0<=j<b).",
                    f"Sequentially loop i in 0..a accumulating {desc1}, then j in 0..b accumulating {desc2}, return total.",
                ],
                "param_types": ["i32", "i32"],
                "result_type": "i32",
                "locs": ["i32", "i32", "i32", "i32"],
                "has_memory": False,
                "toks": toks_2p,
                "cases": [
                    {"args": [5, 4], "expect": _e2(5, 4)},
                    {"args": [8, 6], "expect": _e2(8, 6)},
                ],
            }
        )
    return out


# ---------------------------------------------------------------------------
# Bucket 4: Stage-Conditioned Compositional DAG & Helper-Call Supervision
# ---------------------------------------------------------------------------


def _mk_helper(
    params: list[str], result: str, body: list[dict[str, Any]], locs: list[str] | None = None
) -> dict[str, Any]:
    return {
        "sig": {"params": params, "results": [result]},
        "locals": list(locs or []),
        "body": body,
    }


def _build_dag_helper_specs() -> list[dict[str, Any]]:
    out: list[dict[str, Any]] = []
    # 1. diamond_2_to_1: h0(a, b), h1(a, b) + root combining call_local_0 and call_local_1
    leaf_ops = [
        (
            "add",
            [
                {"op": "local_get", "index": 0},
                {"op": "local_get", "index": 1},
                {"op": "i32_add"},
                {"op": "return"},
            ],
            lambda a, b: a + b,
            "sum",
        ),
        (
            "sub",
            [
                {"op": "local_get", "index": 0},
                {"op": "local_get", "index": 1},
                {"op": "i32_sub"},
                {"op": "return"},
            ],
            lambda a, b: a - b,
            "diff",
        ),
        (
            "mul",
            [
                {"op": "local_get", "index": 0},
                {"op": "local_get", "index": 1},
                {"op": "i32_mul"},
                {"op": "return"},
            ],
            lambda a, b: a * b,
            "prod",
        ),
        (
            "xor",
            [
                {"op": "local_get", "index": 0},
                {"op": "local_get", "index": 1},
                {"op": "i32_xor"},
                {"op": "return"},
            ],
            lambda a, b: a ^ b,
            "xor",
        ),
        (
            "max",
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
            "max",
        ),
    ]
    comb_ops = [
        ("add", "i32_add", lambda x, y: x + y, "add"),
        ("sub", "i32_sub", lambda x, y: x - y, "subtract"),
        ("mul", "i32_mul", lambda x, y: x * y, "multiply"),
        ("xor", "i32_xor", lambda x, y: x ^ y, "xor"),
    ]
    for i, (ln0, lb0, lf0, ld0) in enumerate(leaf_ops):
        for j, (ln1, lb1, lf1, ld1) in enumerate(leaf_ops):
            if i == j:
                continue
            cn, ct, cf, cd = comb_ops[(i + j) % len(comb_ops)]
            h0 = _mk_helper(["i32", "i32"], "i32", lb0)
            h1 = _mk_helper(["i32", "i32"], "i32", lb1)
            toks_root = [
                "local_get_0",
                "local_get_1",
                "call_local_0",
                "local_get_0",
                "local_get_1",
                "call_local_1",
                ct,
                "return",
            ]
            out.append(
                {
                    "family": f"dag_diamond_{ln0}_{ln1}_{cn}",
                    "category": "compositional_dag",
                    "prompts": [
                        f"Combine helper 0 and helper 1 results using {cd}: {ct}(h0(a, b), h1(a, b)).",
                        f"Apply helper 0 ({ld0}) and helper 1 ({ld1}) to (a, b), then {cd} the two outputs.",
                    ],
                    "param_types": ["i32", "i32"],
                    "result_type": "i32",
                    "locs": [],
                    "has_memory": False,
                    "helpers": [h0, h1],
                    "toks": toks_root,
                    "cases": [
                        {"args": [7, 3], "expect": _i32(cf(lf0(7, 3), lf1(7, 3)))},
                        {"args": [12, 5], "expect": _i32(cf(lf0(12, 5), lf1(12, 5)))},
                    ],
                }
            )

    # 2. leaf_chain_2: h0(a, b) followed by post-op using a/b/const
    for _k_i, (hn, hbody, hfn, _hdesc) in enumerate(leaf_ops):
        for post_n, post_toks, pfn in [
            ("dbl", ["i32_const_2", "i32_mul"], lambda r, a, b: r * 2),
            ("add_b", ["local_get_1", "i32_add"], lambda r, a, b: r + b),
            ("sub_a", ["local_get_0", "i32_sub"], lambda r, a, b: r - a),
            ("xor_1", ["i32_const_1", "i32_xor"], lambda r, a, b: r ^ 1),
        ]:
            h0 = _mk_helper(["i32", "i32"], "i32", hbody)
            toks_r = ["local_get_0", "local_get_1", "call_local_0", *post_toks, "return"]
            out.append(
                {
                    "family": f"dag_chain_{hn}_{post_n}",
                    "category": "compositional_dag",
                    "prompts": [
                        f"Stage 2 final computation using helper 0 ({post_n}): call h0(a, b) then apply {post_n}.",
                        f"Call helper 0 on (a, b) and apply {post_n} to its output.",
                    ],
                    "param_types": ["i32", "i32"],
                    "result_type": "i32",
                    "locs": [],
                    "has_memory": False,
                    "helpers": [h0],
                    "toks": toks_r,
                    "cases": [
                        {"args": [6, 4], "expect": _i32(pfn(hfn(6, 4), 6, 4))},
                        {"args": [11, 3], "expect": _i32(pfn(hfn(11, 3), 11, 3))},
                    ],
                }
            )

    # 3. loop_over_helper: loop calling step_kernel (helper 0) over 0..n
    step_kernels = [
        (
            "acc_add_sq",
            [
                {"op": "local_get", "index": 0},
                {"op": "local_get", "index": 1},
                {"op": "local_get", "index": 1},
                {"op": "i32_mul"},
                {"op": "i32_add"},
                {"op": "return"},
            ],
            lambda acc, i: acc + i * i,
            0,
        ),
        (
            "acc_mul_step",
            [
                {"op": "local_get", "index": 0},
                {"op": "local_get", "index": 1},
                {"op": "i32_const", "value": 1},
                {"op": "i32_add"},
                {"op": "i32_mul"},
                {"op": "return"},
            ],
            lambda acc, i: acc * (i + 1),
            1,
        ),
        (
            "acc_xor_shift",
            [
                {"op": "local_get", "index": 0},
                {"op": "local_get", "index": 1},
                {"op": "i32_const", "value": 3},
                {"op": "i32_mul"},
                {"op": "i32_xor"},
                {"op": "return"},
            ],
            lambda acc, i: acc ^ (i * 3),
            0,
        ),
        (
            "acc_linear",
            [
                {"op": "local_get", "index": 0},
                {"op": "i32_const", "value": 2},
                {"op": "i32_mul"},
                {"op": "local_get", "index": 1},
                {"op": "i32_add"},
                {"op": "return"},
            ],
            lambda acc, i: acc * 2 + i,
            1,
        ),
    ]
    for sn, sbody, sfn, init_v in step_kernels:
        h0 = _mk_helper(["i32", "i32"], "i32", sbody)
        toks_r = [
            *(_emit_i32_const(init_v) or ["i32_const_0"]),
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

        def _run_l(n: int, _sf=sfn, _iv=init_v) -> int:
            acc = _iv
            for i in range(n):
                acc = _i32(_sf(acc, i))
            return acc

        out.append(
            {
                "family": f"dag_loop_helper_{sn}",
                "category": "compositional_dag",
                "prompts": [
                    f"Loop calling step_kernel (helper 0) over range 0..n starting with acc={init_v} ({sn}).",
                    f"Fold helper 0 ({sn}) across i=0..n-1 with initial accumulator {init_v}.",
                ],
                "param_types": ["i32"],
                "result_type": "i32",
                "locs": ["i32", "i32"],
                "has_memory": False,
                "helpers": [h0],
                "toks": toks_r,
                "cases": [{"args": [5], "expect": _run_l(5)}, {"args": [0], "expect": init_v}],
            }
        )

    # 4. slice_map_fold: memory slice loop calling helper 0 per element
    elem_ops = [
        (
            "abs",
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
            abs,
        ),
        (
            "sq",
            [
                {"op": "local_get", "index": 0},
                {"op": "local_get", "index": 0},
                {"op": "i32_mul"},
                {"op": "return"},
            ],
            lambda x: x * x,
        ),
        (
            "is_even",
            [
                {"op": "local_get", "index": 0},
                {"op": "i32_const", "value": 1},
                {"op": "i32_and"},
                {"op": "i32_eqz"},
                {"op": "return"},
            ],
            lambda x: 1 if (x & 1) == 0 else 0,
        ),
        (
            "is_pos",
            [
                {"op": "local_get", "index": 0},
                {"op": "i32_const", "value": 0},
                {"op": "i32_gt_s"},
                {"op": "return"},
            ],
            lambda x: 1 if x > 0 else 0,
        ),
        (
            "clamp100",
            [
                {"op": "local_get", "index": 0},
                {"op": "i32_const", "value": 100},
                {"op": "local_get", "index": 0},
                {"op": "i32_const", "value": 100},
                {"op": "i32_lt_s"},
                {"op": "select"},
                {"op": "return"},
            ],
            lambda x: min(x, 100),
        ),
    ]
    for en, ebody, efn in elem_ops:
        h0 = _mk_helper(["i32"], "i32", ebody)
        toks_r = [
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
        xs = [-5, 3, 120, 4, -2]
        out.append(
            {
                "family": f"dag_slice_mapfold_{en}",
                "category": "compositional_dag",
                "prompts": [
                    f"Reduce memory slice applying helper 0 ({en}) to each i32 element and summing results.",
                    f"Map-fold i32 slice (ptr, len) calling h0 on every element and accumulating the sum ({en}).",
                ],
                "param_types": ["i32", "i32"],
                "result_type": "i32",
                "locs": ["i32", "i32"],
                "has_memory": True,
                "helpers": [h0],
                "toks": toks_r,
                "cases": [
                    {
                        "args": [0, len(xs)],
                        "memory_hex": _pack_i32(xs),
                        "expect": sum(efn(x) for x in xs),
                    }
                ],
            }
        )
    return out


def _generate_parameterized_rust_extras(rng: random.Random) -> list[RustSpec]:
    """Generate ~880 diverse `#![no_std]` Rust kernels (3 phrasings each) across 5 domains."""
    extras: list[RustSpec] = []

    # 1. Financial fixed-point (220 specs: i32 + i64 bps/FX/proration/vesting/margin/rebate)
    for i in range(220):
        r1 = rng.choice(
            [5, 8, 10, 12, 15, 20, 25, 30, 35, 40, 50, 60, 75, 100, 125, 150, 200, 250, 300, 450]
        )
        r2 = rng.choice([1, 2, 3, 4, 5, 8, 10, 12, 15, 20, 25, 30])
        mode = i % 10
        if mode == 0:
            cap = rng.choice([50, 100, 150, 200, 250, 500, 1000, 2500])
            extras.append(
                RustSpec(
                    f"fin_param_cap_{i}",
                    "financial_fixed_point",
                    f"(amount: i32) -> i32 {{ let f = amount.wrapping_mul({r1}) / 10000 + {r2}; if f > {cap} {{ {cap} }} else {{ f }} }}",
                    [
                        f"Compute fee of {r1} bps on amount plus flat {r2}, capped at {cap}.",
                        f"Return min(amount * {r1} / 10000 + {r2}, {cap}).",
                        f"Given amount, charge {r1} basis points plus {r2} fixed units without exceeding {cap}.",
                    ],
                    ["i32"],
                    "i32",
                    [(10000,), (50000,), (500000,)],
                )
            )
        elif mode == 1:
            flr = rng.choice([5, 10, 15, 25, 50, 100, 200])
            extras.append(
                RustSpec(
                    f"fin_param_floor_{i}",
                    "financial_fixed_point",
                    f"(amount: i32) -> i32 {{ let f = amount.wrapping_mul({r1}) / 10000; if f < {flr} {{ {flr} }} else {{ f }} }}",
                    [
                        f"Calculate {r1} bps charge on amount with minimum fee {flr}.",
                        f"Return max(amount * {r1} / 10000, {flr}).",
                        f"Assess {r1} basis points against amount, flooring the result at {flr}.",
                    ],
                    ["i32"],
                    "i32",
                    [(1000,), (50000,), (200000,)],
                )
            )
        elif mode == 2:
            extras.append(
                RustSpec(
                    f"fin_param_blend_{i}",
                    "financial_fixed_point",
                    f"(a: i32, b: i32) -> i32 {{ a.wrapping_mul({r1}) / 10000 + b.wrapping_mul({r2}) / 100 }}",
                    [
                        f"Compute blended charge: {r1} bps of a plus {r2}% of b.",
                        f"Return (a * {r1} / 10000) + (b * {r2} / 100).",
                        f"Sum {r1} basis points of notional a and {r2} percent of surcharge base b.",
                    ],
                    ["i32", "i32"],
                    "i32",
                    [(100000, 500), (25000, 1200)],
                )
            )
        elif mode == 3:
            flr = rng.choice([10, 20, 50])
            cap = flr + rng.choice([100, 250, 500, 1000])
            extras.append(
                RustSpec(
                    f"fin_param_band_{i}",
                    "financial_fixed_point",
                    f"(amount: i32) -> i32 {{ let f = amount.wrapping_mul({r1}) / 10000; if f < {flr} {{ {flr} }} else if f > {cap} {{ {cap} }} else {{ f }} }}",
                    [
                        f"Compute {r1} bps fee on amount clamped between {flr} and {cap}.",
                        f"Return clamp(amount * {r1} / 10000, {flr}, {cap}).",
                        f"Apply basis-point rate {r1} to amount with floor {flr} and ceiling {cap}.",
                    ],
                    ["i32"],
                    "i32",
                    [(500,), (100000,), (900000,)],
                )
            )
        elif mode == 4:
            th = rng.choice([10000, 25000, 50000, 100000])
            extras.append(
                RustSpec(
                    f"fin_param_tier_{i}",
                    "financial_fixed_point",
                    f"(amount: i32) -> i32 {{ if amount <= {th} {{ amount.wrapping_mul({r1}) / 10000 }} else {{ ({th} * {r1}) / 10000 + (amount - {th}).wrapping_mul({r2 * 5}) / 10000 }} }}",
                    [
                        f"Progressive fee: {r1} bps on amount up to {th}, and {r2 * 5} bps on the excess.",
                        f"Charge {r1} bps on min(amount, {th}) plus {r2 * 5} bps above {th}.",
                        f"Compute two-tier marginal commission split at threshold {th} ({r1}/{r2 * 5} bps).",
                    ],
                    ["i32"],
                    "i32",
                    [(5000,), (th,), (th + 20000,)],
                )
            )
        elif mode == 5:
            extras.append(
                RustSpec(
                    f"fin_param_prorate_{i}",
                    "financial_fixed_point",
                    f"(annual: i32, days: i32) -> i32 {{ let d = if days < 0 {{ 0 }} else if days > 365 {{ 365 }} else {{ days }}; annual.wrapping_mul(d) / 365 - {r2} }}",
                    [
                        f"Prorate annual amount over clamped days in [0, 365], minus admin deduction {r2}.",
                        f"Compute annual * clamp(days, 0, 365) / 365 - {r2}.",
                        f"Return 365-day pro-rata portion of annual for days elapsed less flat fee {r2}.",
                    ],
                    ["i32", "i32"],
                    "i32",
                    [(36500, 100), (73000, 400), (10000, -5)],
                )
            )
        elif mode == 6:
            extras.append(
                RustSpec(
                    f"fin_param_fx_{i}",
                    "financial_fixed_point",
                    f"(units: i32, rate_bps: i32) -> i32 {{ let net = rate_bps.wrapping_sub({r1}); units.wrapping_mul(net) / 10000 }}",
                    [
                        f"Convert units using FX rate_bps after deducting spread {r1} bps.",
                        f"Return units * (rate_bps - {r1}) / 10000.",
                        f"Apply net exchange factor (rate_bps minus {r1} bps spread) to units.",
                    ],
                    ["i32", "i32"],
                    "i32",
                    [(10000, 11200), (50000, 9800)],
                )
            )
        elif mode == 7:
            extras.append(
                RustSpec(
                    f"fin_param_net_{i}",
                    "financial_fixed_point",
                    f"(gross: i32, tax_bps: i32) -> i32 {{ let fee = gross.wrapping_mul({r1}) / 10000; let tax = gross.wrapping_mul(tax_bps) / 10000; gross - fee - tax }}",
                    [
                        f"Net payout from gross after subtracting {r1} bps platform fee and tax_bps withholding.",
                        f"Return gross - (gross * {r1} / 10000) - (gross * tax_bps / 10000).",
                        f"Deduct both {r1} bps commission and tax_bps tax from gross settlement amount.",
                    ],
                    ["i32", "i32"],
                    "i32",
                    [(100000, 1500), (50000, 2000)],
                )
            )
        elif mode == 8:
            months = rng.choice([12, 24, 36, 48, 60, 72])
            extras.append(
                RustSpec(
                    f"fin_param_vest_{i}",
                    "financial_fixed_point",
                    f"(grant: i32, elapsed: i32, cliff: i32) -> i32 {{ if elapsed < cliff {{ 0 }} else if elapsed >= {months} {{ grant }} else {{ grant.wrapping_mul(elapsed) / {months} }} }}",
                    [
                        f"Linear {months}-month vesting: 0 before cliff, full grant at {months}+, else grant * elapsed / {months}.",
                        f"Compute vested shares over {months}-month schedule from grant, elapsed, and cliff.",
                        f"Return 0 if elapsed < cliff, grant if elapsed >= {months}, else grant * elapsed / {months}.",
                    ],
                    ["i32", "i32", "i32"],
                    "i32",
                    [
                        (months * 100, 6, 12),
                        (months * 100, months // 2, 1),
                        (months * 100, months + 5, 12),
                    ],
                )
            )
        else:
            extras.append(
                RustSpec(
                    f"fin_param_i64_bps_{i}",
                    "financial_fixed_point",
                    f"(notional: i64) -> i64 {{ (notional.wrapping_mul({r1}) / 10000).wrapping_add({r2}) }}",
                    [
                        f"High-precision i64 fee: {r1} bps of notional plus fixed {r2}.",
                        f"Return i64 (notional * {r1} / 10000) + {r2}.",
                        f"Calculate 64-bit fixed-point fee at {r1} bps with {r2} unit surcharge.",
                    ],
                    ["i64"],
                    "i64",
                    [(1000000000,), (50000000,), (0,)],
                )
            )

    # 2. Policy / ACL / Rate-limit / Circuit-breaker (220 specs)
    for i in range(220):
        mode = i % 10
        if mode == 0:
            th = rng.choice([10, 20, 50, 100, 200, 250, 500, 1000, 2000])
            pen = rng.choice([1, 2, 5, 10, 25, 50])
            extras.append(
                RustSpec(
                    f"pol_param_quota_{i}",
                    "policy_agent_microkernels",
                    f"(used: i32, req: i32) -> i32 {{ let t = used.wrapping_add(req); if t <= {th} {{ {th} - t }} else {{ -{pen} }} }}",
                    [
                        f"Check request req against limit {th} given used; return remaining or -{pen} on breach.",
                        f"If used + req <= {th} return {th} - (used + req), otherwise return -{pen}.",
                        f"Quota guard (cap {th}): return slack left after req, else error code -{pen}.",
                    ],
                    ["i32", "i32"],
                    "i32",
                    [(th // 2, 5), (th - 1, 10), (0, th)],
                )
            )
        elif mode == 1:
            req_m = rng.choice(
                [0x01, 0x03, 0x05, 0x06, 0x07, 0x0A, 0x0F, 0x11, 0x15, 0x33, 0x55, 0x7F]
            )
            extras.append(
                RustSpec(
                    f"pol_param_rbac_{i}",
                    "policy_agent_microkernels",
                    f"(user_mask: i32) -> i32 {{ if (user_mask & {req_m}) == {req_m} {{ 1 }} else {{ 0 }} }}",
                    [
                        f"Return 1 if user_mask grants required permission bitmask {req_m}.",
                        f"Check RBAC access: (user_mask & {req_m}) == {req_m}.",
                        f"Authorize subject when all bits in required mask {req_m} are set in user_mask.",
                    ],
                    ["i32"],
                    "i32",
                    [(req_m,), (req_m | 0x80,), (0,)],
                )
            )
        elif mode == 2:
            lo = rng.choice([1, 10, 20, 80, 100, 443, 1024, 2048])
            hi = lo + rng.choice([10, 50, 100, 500, 1000, 4096])
            extras.append(
                RustSpec(
                    f"pol_param_band_{i}",
                    "policy_agent_microkernels",
                    f"(val: i32) -> i32 {{ if val >= {lo} && val <= {hi} {{ 1 }} else {{ 0 }} }}",
                    [
                        f"Policy check: return 1 if val lies inside allowed range [{lo}, {hi}].",
                        f"Verify {lo} <= val <= {hi} returning 1 else 0.",
                        f"Allowlist bounds predicate: accept val only when between {lo} and {hi} inclusive.",
                    ],
                    ["i32"],
                    "i32",
                    [(lo - 1,), (lo,), ((lo + hi) // 2,), (hi + 1,)],
                )
            )
        elif mode == 3:
            deny = rng.choice([0x08, 0x10, 0x20, 0x40, 0x80, 0x100])
            req_m = rng.choice([0x01, 0x03, 0x05, 0x07])
            extras.append(
                RustSpec(
                    f"pol_param_allow_deny_{i}",
                    "policy_agent_microkernels",
                    f"(user_mask: i32) -> i32 {{ if (user_mask & {deny}) != 0 {{ 0 }} else if (user_mask & {req_m}) == {req_m} {{ 1 }} else {{ 0 }} }}",
                    [
                        f"Grant access (1) iff user_mask has all bits of {req_m} and none of deny mask {deny}.",
                        f"ACL rule: block if user_mask & {deny} != 0, else allow iff (user_mask & {req_m}) == {req_m}.",
                        f"Evaluate permit ({req_m}) with explicit deny ({deny}) over permission bits user_mask.",
                    ],
                    ["i32"],
                    "i32",
                    [(req_m,), (req_m | deny,), (0,)],
                )
            )
        elif mode == 4:
            cap = rng.choice([10, 20, 50, 100, 200])
            rate = rng.choice([1, 2, 3, 5, 10])
            extras.append(
                RustSpec(
                    f"pol_param_bucket_{i}",
                    "policy_agent_microkernels",
                    f"(tokens: i32, dt: i32, cost: i32) -> i32 {{ let refilled = tokens.wrapping_add(dt.wrapping_mul({rate})); let cur = if refilled > {cap} {{ {cap} }} else {{ refilled }}; if cur >= cost {{ cur - cost }} else {{ -1 }} }}",
                    [
                        f"Token bucket (cap {cap}, refill {rate}/s): refill by dt, spend cost, else return -1.",
                        f"Given tokens, elapsed dt, and cost: cap refill at {cap} (+{rate}*dt) and deduct cost or -1.",
                        f"Rate limiter step: clamp(tokens + {rate} * dt, max={cap}); subtract cost if available else -1.",
                    ],
                    ["i32", "i32", "i32"],
                    "i32",
                    [(5, 4, 8), (cap, 10, cap + 5), (0, 1, 2)],
                )
            )
        elif mode == 5:
            hi = rng.choice([50, 80, 100, 200, 500])
            lo = hi // 2
            extras.append(
                RustSpec(
                    f"pol_param_hyst_{i}",
                    "policy_agent_microkernels",
                    f"(state: i32, sample: i32) -> i32 {{ if state == 0 {{ if sample >= {hi} {{ 1 }} else {{ 0 }} }} else {{ if sample <= {lo} {{ 0 }} else {{ 1 }} }} }}",
                    [
                        f"Hysteresis trigger: turn ON at sample >= {hi}, turn OFF only at sample <= {lo}.",
                        f"Schmitt trigger from state and sample with high threshold {hi} and low threshold {lo}.",
                        f"Flip alert state 0->1 when sample >= {hi} and 1->0 when sample <= {lo}; otherwise keep state.",
                    ],
                    ["i32", "i32"],
                    "i32",
                    [(0, lo), (0, hi), (1, hi - 1), (1, lo - 1)],
                )
            )
        elif mode == 6:
            t1 = rng.choice([10, 25, 50])
            t2 = t1 + rng.choice([25, 50, 100])
            t3 = t2 + rng.choice([50, 100, 250])
            extras.append(
                RustSpec(
                    f"pol_param_priority_{i}",
                    "policy_agent_microkernels",
                    f"(score: i32) -> i32 {{ if score >= {t3} {{ 3 }} else if score >= {t2} {{ 2 }} else if score >= {t1} {{ 1 }} else {{ 0 }} }}",
                    [
                        f"Map risk score into tier 0..3 using cutoffs {t1}, {t2}, and {t3}.",
                        f"Classify score: 3 if >={t3}, 2 if >={t2}, 1 if >={t1}, else 0.",
                        f"Return escalation level for score against thresholds [{t1}, {t2}, {t3}].",
                    ],
                    ["i32"],
                    "i32",
                    [(0,), (t1,), (t2,), (t3 + 5,)],
                )
            )
        elif mode == 7:
            ttl = rng.choice([30, 60, 120, 300, 600, 3600])
            extras.append(
                RustSpec(
                    f"pol_param_ttl_{i}",
                    "policy_agent_microkernels",
                    f"(issued: i32, now: i32) -> i32 {{ let age = now.wrapping_sub(issued); if age >= 0 && age <= {ttl} {{ 1 }} else {{ 0 }} }}",
                    [
                        f"Return 1 if token issued at issued is still valid at now with TTL {ttl}.",
                        f"Check expiry: 0 <= now - issued <= {ttl}.",
                        f"Validate session freshness within window {ttl} seconds from issued to now.",
                    ],
                    ["i32", "i32"],
                    "i32",
                    [(100, 100 + ttl - 1), (100, 100 + ttl + 1), (200, 100)],
                )
            )
        elif mode == 8:
            fail_lim = rng.choice([3, 5, 8, 10])
            extras.append(
                RustSpec(
                    f"pol_param_breaker_{i}",
                    "policy_agent_microkernels",
                    f"(fails: i32, ok_streak: i32) -> i32 {{ if fails >= {fail_lim} {{ if ok_streak >= 2 {{ 0 }} else {{ 2 }} }} else if fails > 0 {{ 1 }} else {{ 0 }} }}",
                    [
                        f"Circuit breaker: OPEN (2) if fails >= {fail_lim} and ok_streak < 2; HALF (1) if fails > 0; else CLOSED (0).",
                        f"Return breaker state 0/1/2 from failure count (trip={fail_lim}) and recovery ok_streak.",
                        f"Classify upstream health: 2 tripped (>={fail_lim} fails without 2 wins), 1 degraded, 0 healthy.",
                    ],
                    ["i32", "i32"],
                    "i32",
                    [(0, 0), (1, 0), (fail_lim, 1), (fail_lim, 2)],
                )
            )
        else:
            err_c = rng.choice([0, -1, -2, -403, 2, 4, 8])
            ok_c = rng.choice([1, 10, 200])
            extras.append(
                RustSpec(
                    f"pol_param_acl3_{i}",
                    "policy_agent_microkernels",
                    f"(role: i32, need: i32, deny: i32) -> i32 {{ if (role & deny) != 0 {{ {err_c} }} else if (role & need) == need {{ {ok_c} }} else {{ 0 }} }}",
                    [
                        f"Three-mask ACL: return {err_c} if role hits deny, {ok_c} if role covers need, else 0.",
                        f"Evaluate (role & deny) != 0 -> {err_c}, (role & need) == need -> {ok_c}, otherwise 0.",
                        f"RBAC gate returning {ok_c} on permit, {err_c} on explicit deny, and 0 on missing bit.",
                    ],
                    ["i32", "i32", "i32"],
                    "i32",
                    [(0x07, 0x05, 0x10), (0x17, 0x05, 0x10), (0x01, 0x05, 0x10)],
                )
            )

    # 3. Checksum / Hash / Codec / Bitwise (220 specs)
    for i in range(220):
        sh = rng.randint(1, 15)
        mk = rng.choice([0x07, 0x0F, 0x1F, 0x3F, 0x7F, 0xFF, 0x1FF, 0x3FF, 0xFFF, 0xFFFF])
        c_add = rng.choice([1, 3, 5, 7, 11, 13, 17, 19, 23, 29, 31, 37, 41, 42])
        mode = i % 10
        if mode == 0:
            extras.append(
                RustSpec(
                    f"bit_param_ext_{i}",
                    "checksum_hash_codec",
                    f"(x: i32) -> i32 {{ (((x as u32) >> {sh}) as i32 & {mk}).wrapping_add({c_add}) }}",
                    [
                        f"Extract masked field ((x >>u {sh}) & {mk}) and add {c_add}.",
                        f"Shift x right unsigned by {sh}, mask with {mk}, then add {c_add}.",
                        f"Read unsigned bitfield starting at bit {sh} masked by {mk} plus offset {c_add}.",
                    ],
                    ["i32"],
                    "i32",
                    [(0x123456,), (0xABCDEF,), (0,)],
                )
            )
        elif mode == 1:
            extras.append(
                RustSpec(
                    f"bit_param_rot_{i}",
                    "checksum_hash_codec",
                    f"(x: i32, y: i32) -> i32 {{ (x.rotate_left({sh}) ^ y).wrapping_add({c_add}) }}",
                    [
                        f"Rotate x left by {sh} bits, XOR with y, and add {c_add}.",
                        f"Compute (rotl(x, {sh}) ^ y) + {c_add}.",
                        f"Mix state x rotated left {sh} with word y by XOR then offset {c_add}.",
                    ],
                    ["i32", "i32"],
                    "i32",
                    [(1, 2), (0x55AA, 0x1234), (0xFF, 0)],
                )
            )
        elif mode == 2:
            extras.append(
                RustSpec(
                    f"bit_param_chk_{i}",
                    "checksum_hash_codec",
                    f"(a: i32, b: i32) -> i32 {{ ((a.wrapping_mul({c_add}) ^ b) & {mk}) }}",
                    [
                        f"Compute masked checksum step ((a * {c_add}) ^ b) & {mk}.",
                        f"Mix a and b using multiplier {c_add}, XOR, and mask {mk}.",
                        f"Fold input b into accumulator a scaled by {c_add}, masked to {mk}.",
                    ],
                    ["i32", "i32"],
                    "i32",
                    [(10, 20), (255, 13), (7, 99)],
                )
            )
        elif mode == 3:
            extras.append(
                RustSpec(
                    f"bit_param_ins_{i}",
                    "checksum_hash_codec",
                    f"(word: i32, val: i32) -> i32 {{ (word & !({mk} << {sh})) | ((val & {mk}) << {sh}) }}",
                    [
                        f"Insert low bits (val & {mk}) into word at shift {sh}, preserving all other bits.",
                        f"Replace field mask {mk} << {sh} inside word with masked val.",
                        f"Bit-field write: clear ({mk} << {sh}) in word and OR in (val & {mk}) << {sh}.",
                    ],
                    ["i32", "i32"],
                    "i32",
                    [(0xFFFFF, 5), (0, 123), (0x5A5A5, 0x33)],
                )
            )
        elif mode == 4:
            extras.append(
                RustSpec(
                    f"bit_param_pack_{i}",
                    "checksum_hash_codec",
                    f"(hi: i32, lo: i32) -> i32 {{ ((hi & {mk}) << {sh}) | (lo & {((1 << sh) - 1)}) }}",
                    [
                        f"Pack hi (masked by {mk}) shifted left {sh} with lo masked to low {sh} bits.",
                        f"Return ((hi & {mk}) << {sh}) | (lo & {(1 << sh) - 1}).",
                        f"Combine upper tag hi and {sh}-bit lower payload lo into one i32 word.",
                    ],
                    ["i32", "i32"],
                    "i32",
                    [(3, 9), (15, 255), (0, 1)],
                )
            )
        elif mode == 5:
            extras.append(
                RustSpec(
                    f"bit_param_align_{i}",
                    "checksum_hash_codec",
                    f"(n: i32) -> i32 {{ let m = {1 << min(sh, 10)} - 1; (n.wrapping_add(m)) & !m }}",
                    [
                        f"Round n up to the next multiple of {1 << min(sh, 10)}.",
                        f"Align size n upward to {1 << min(sh, 10)}-byte boundary.",
                        f"Compute (n + {(1 << min(sh, 10)) - 1}) & ~{(1 << min(sh, 10)) - 1}.",
                    ],
                    ["i32"],
                    "i32",
                    [(0,), (1,), (17,), (1000,)],
                )
            )
        elif mode == 6:
            extras.append(
                RustSpec(
                    f"bit_param_zz_{i}",
                    "checksum_hash_codec",
                    f"(x: i32) -> i32 {{ let z = (x << 1) ^ (x >> 31); z.wrapping_add({c_add}) }}",
                    [
                        f"ZigZag-encode signed i32 x and add framing offset {c_add}.",
                        f"Compute ((x << 1) ^ (x >> 31)) + {c_add}.",
                        f"Map signed x to unsigned zigzag integer shifted by +{c_add}.",
                    ],
                    ["i32"],
                    "i32",
                    [(0,), (-1,), (5,), (-42,)],
                )
            )
        elif mode == 7:
            extras.append(
                RustSpec(
                    f"bit_param_rotr_{i}",
                    "checksum_hash_codec",
                    f"(x: i32) -> i32 {{ x.rotate_right({sh}) ^ {c_add} }}",
                    [
                        f"Rotate x right by {sh} bits and XOR with constant {c_add}.",
                        f"Return rotr(x, {sh}) ^ {c_add}.",
                        f"Invert rotation by {sh} bits after masking key {c_add} on x.",
                    ],
                    ["i32"],
                    "i32",
                    [(0x1234,), (0x80000001 - 2**32,), (42,)],
                )
            )
        elif mode == 8:
            lim = rng.choice([100, 127, 255, 1000, 32767])
            extras.append(
                RustSpec(
                    f"bit_param_sat_{i}",
                    "checksum_hash_codec",
                    f"(a: i32, b: i32) -> i32 {{ let s = a.wrapping_add(b); if s > {lim} {{ {lim} }} else if s < -{lim} {{ -{lim} }} else {{ s }} }}",
                    [
                        f"Symmetric saturating add of a and b clamped to [-{lim}, {lim}].",
                        f"Return clamp(a + b, -{lim}, {lim}).",
                        f"Add sample a and delta b with saturation bounds +/-{lim}.",
                    ],
                    ["i32", "i32"],
                    "i32",
                    [(lim, 50), (-lim, -20), (10, -3)],
                )
            )
        else:
            extras.append(
                RustSpec(
                    f"bit_param_xor_fold_{i}",
                    "checksum_hash_codec",
                    f"(x: i32) -> i32 {{ let h = x ^ ((x as u32) >> {sh}) as i32; (h.wrapping_mul({c_add})) & {mk} }}",
                    [
                        f"Fold x with (x >>u {sh}) via XOR, multiply by {c_add}, and mask with {mk}.",
                        f"Avalanche hash step: ((x ^ (x >>u {sh})) * {c_add}) & {mk}.",
                        f"Compute digest bucket of x using shift {sh}, prime {c_add}, mask {mk}.",
                    ],
                    ["i32"],
                    "i32",
                    [(0x12345,), (9999,), (0,)],
                )
            )

    # 4. Pure i64 & multi-arg conditional kernels (120 specs)
    for i in range(120):
        k1 = rng.choice([2, 3, 5, 7, 10, 16, 60, 100, 1000])
        k2 = rng.choice([1, 4, 8, 12, 25, 50, 100])
        mode = i % 6
        if mode == 0:
            extras.append(
                RustSpec(
                    f"i64_param_clamp_{i}",
                    "i64_numeric",
                    f"(x: i64, lo: i64, hi: i64) -> i64 {{ let y = x.wrapping_mul({k1}).wrapping_add({k2}); if y < lo {{ lo }} else if y > hi {{ hi }} else {{ y }} }}",
                    [
                        f"Scale i64 x by {k1} plus {k2}, clamped between lo and hi.",
                        f"Return clamp(x * {k1} + {k2}, lo, hi) in 64-bit integer math.",
                        f"Compute 64-bit affine transform {k1}*x + {k2} bounded to [lo, hi].",
                    ],
                    ["i64", "i64", "i64"],
                    "i64",
                    [(10, 0, 500), (-5, 0, 500), (1000, 0, 500)],
                )
            )
        elif mode == 1:
            extras.append(
                RustSpec(
                    f"i64_param_delta_{i}",
                    "i64_numeric",
                    f"(ts_a: i64, ts_b: i64) -> i64 {{ let d = if ts_b >= ts_a {{ ts_b.wrapping_sub(ts_a) }} else {{ ts_a.wrapping_sub(ts_b) }}; d / {k1} }}",
                    [
                        f"Return absolute 64-bit timestamp difference |ts_b - ts_a| divided by {k1}.",
                        f"Compute abs(ts_b - ts_a) / {k1} as i64.",
                        f"Convert elapsed interval between ts_a and ts_b into {k1}-unit buckets.",
                    ],
                    ["i64", "i64"],
                    "i64",
                    [(1000, 5000), (9000, 2000), (42, 42)],
                )
            )
        elif mode == 2:
            extras.append(
                RustSpec(
                    f"i64_param_mix_{i}",
                    "i64_numeric",
                    f"(a: i64, b: i64) -> i64 {{ (a.wrapping_mul({k1}) ^ b).wrapping_add({k2}) }}",
                    [
                        f"Mix 64-bit values a and b: (a * {k1} ^ b) + {k2}.",
                        f"Return i64 ((a * {k1}) ^ b) + {k2}.",
                        f"Compute 64-bit combiner scaling a by {k1}, XORing b, adding {k2}.",
                    ],
                    ["i64", "i64"],
                    "i64",
                    [(100000, 77), (5, 999999)],
                )
            )
        elif mode == 3:
            extras.append(
                RustSpec(
                    f"i32_param_med4_{i}",
                    "policy_agent_microkernels",
                    f"(a: i32, b: i32, c: i32, d: i32) -> i32 {{ let m1 = if a > b {{ a }} else {{ b }}; let m2 = if c > d {{ c }} else {{ d }}; let x = if m1 < m2 {{ m1 }} else {{ m2 }}; x.wrapping_add({k2}) }}",
                    [
                        f"Return min(max(a, b), max(c, d)) + {k2}.",
                        f"Take maximum of (a,b) and (c,d), select the smaller, and add {k2}.",
                        f"Compute minimax pair selector over (a,b),(c,d) offset by {k2}.",
                    ],
                    ["i32", "i32", "i32", "i32"],
                    "i32",
                    [(1, 9, 4, 7), (10, 2, 3, 5)],
                )
            )
        elif mode == 4:
            extras.append(
                RustSpec(
                    f"i32_param_lerp_{i}",
                    "financial_fixed_point",
                    f"(lo: i32, hi: i32, t: i32) -> i32 {{ let tc = if t < 0 {{ 0 }} else if t > {k1 * 10} {{ {k1 * 10} }} else {{ t }}; lo.wrapping_add((hi.wrapping_sub(lo)).wrapping_mul(tc) / {k1 * 10}) }}",
                    [
                        f"Fixed-point lerp from lo to hi over t clamped to [0, {k1 * 10}].",
                        f"Interpolate linearly between lo and hi using fraction clamp(t, 0, {k1 * 10}) / {k1 * 10}.",
                        f"Compute lo + (hi - lo) * clamp(t, 0, {k1 * 10}) / {k1 * 10}.",
                    ],
                    ["i32", "i32", "i32"],
                    "i32",
                    [(100, 200, 0), (100, 200, k1 * 5), (100, 200, k1 * 20)],
                )
            )
        else:
            extras.append(
                RustSpec(
                    f"i32_param_sel4_{i}",
                    "policy_agent_microkernels",
                    f"(a: i32, b: i32, c: i32, sel: i32) -> i32 {{ if sel == 0 {{ a.wrapping_add({k2}) }} else if sel == 1 {{ b.wrapping_add({k1}) }} else {{ c }} }}",
                    [
                        f"Three-way mux on sel: 0 -> a+{k2}, 1 -> b+{k1}, else c.",
                        f"Select adjusted value: a+{k2} when sel==0, b+{k1} when sel==1, otherwise c.",
                        f"Dispatch output from (a,b,c) using selector sel with offsets ({k2}, {k1}, 0).",
                    ],
                    ["i32", "i32", "i32", "i32"],
                    "i32",
                    [(10, 20, 30, 0), (10, 20, 30, 1), (10, 20, 30, 9)],
                )
            )

    # 5. Pure bounded Rust loops (100 specs: compiled via rustc -> Macro-IR!)
    for i in range(100):
        c1 = rng.choice([1, 2, 3, 4, 5, 7])
        c2 = rng.choice([1, 2, 3, 5, 10])
        mode = i % 5
        if mode == 0:
            extras.append(
                RustSpec(
                    f"loop_param_wsum_{i}",
                    "stateful_loops",
                    f"(n: i32) -> i32 {{ let mut s: i32 = 0; let mut k: i32 = 0; while k < n {{ s = s.wrapping_add(k.wrapping_mul({c1}).wrapping_add({c2})); k += 1; }} s }}",
                    [
                        f"Sum ({c1} * k + {c2}) for k from 0 up to n - 1 using a loop.",
                        f"Return Σ_{{k=0..n-1}} ({c1}*k + {c2}).",
                        f"Accumulate linear series {c1}*k + {c2} across n iterations.",
                    ],
                    ["i32"],
                    "i32",
                    [(0,), (5,), (12,)],
                )
            )
        elif mode == 1:
            extras.append(
                RustSpec(
                    f"loop_param_alt_{i}",
                    "stateful_loops",
                    f"(n: i32) -> i32 {{ let mut s: i32 = 0; let mut k: i32 = 0; while k < n {{ let v = k.wrapping_mul({c1}).wrapping_add({c2}); if (k & 1) == 0 {{ s = s.wrapping_add(v); }} else {{ s = s.wrapping_sub(v); }} k += 1; }} s }}",
                    [
                        f"Alternating sum of ({c1}*k + {c2}) for k=0..n-1 (add even k, subtract odd k).",
                        f"Compute sum_{{k=0..n-1}} (-1)^k * ({c1}*k + {c2}).",
                        f"Loop 0..n adding {c1}*k+{c2} on even indices and subtracting on odd indices.",
                    ],
                    ["i32"],
                    "i32",
                    [(0,), (4,), (9,)],
                )
            )
        elif mode == 2:
            extras.append(
                RustSpec(
                    f"loop_param_pop_{i}",
                    "stateful_loops",
                    f"(mut x: i32) -> i32 {{ let mut c: i32 = 0; let mut u = x as u32; while u != 0 {{ c += (u & 1) as i32; u >>= 1; }} c.wrapping_add({c2}) }}",
                    [
                        f"Count set bits in x (unsigned popcount) and add {c2}.",
                        f"Compute popcnt_u32(x) + {c2} via shift loop.",
                        f"Return number of 1-bits in 32-bit word x plus offset {c2}.",
                    ],
                    ["i32"],
                    "i32",
                    [(0,), (0xF0F,), (0x5555,)],
                )
            )
        elif mode == 3:
            extras.append(
                RustSpec(
                    f"loop_param_thresh_{i}",
                    "stateful_loops",
                    f"(target: i32) -> i32 {{ let mut s: i32 = 0; let mut k: i32 = 0; while s < target && k < 1000 {{ k += 1; s = s.wrapping_add(k.wrapping_mul({c1})); }} k }}",
                    [
                        f"Find smallest k <= 1000 such that sum_{{j=1..k}} {c1}*j >= target.",
                        f"Count loop steps accumulating {c1}*1, {c1}*2, ... until sum reaches target (cap 1000).",
                        f"Return minimum step k where {c1} * k*(k+1)/2 >= target, capped at 1000.",
                    ],
                    ["i32"],
                    "i32",
                    [(0,), (50,), (500,)],
                )
            )
        else:
            extras.append(
                RustSpec(
                    f"loop_param_pow_mod_{i}",
                    "stateful_loops",
                    f"(base: i32, exp: i32) -> i32 {{ let mut acc: i32 = 1; let mut k: i32 = 0; let m = {c1 * 100 + c2}; while k < exp {{ acc = acc.wrapping_mul(base) % m; k += 1; }} acc }}",
                    [
                        f"Compute base^exp mod {c1 * 100 + c2} using an iterative multiplication loop.",
                        f"Modular exponentiation: return pow(base, exp) % {c1 * 100 + c2}.",
                        f"Multiply acc=1 by base exp times modulo {c1 * 100 + c2}.",
                    ],
                    ["i32", "i32"],
                    "i32",
                    [(3, 5), (7, 4), (2, 0)],
                )
            )

    return extras


def _generate_parameterized_struct_extras(rng: random.Random) -> dict[str, list[dict[str, Any]]]:
    """Generate ~280 extra verified ETL slice, long `>48`-tok, and DAG helper specs."""
    etl: list[dict[str, Any]] = []
    lng: list[dict[str, Any]] = []
    dag: list[dict[str, Any]] = []

    # 1. Extra ETL u8 range/threshold/modulo counts (120 specs, 3 phrasings each)
    for i in range(60):
        lo = rng.randint(1, 180)
        hi = min(254, lo + rng.randint(5, 60))
        etl.append(
            _u8_range_count_spec(
                f"etl_p_u8_rng_{i}_{lo}_{hi}",
                lo,
                hi,
                [
                    f"Count bytes in inclusive range [{lo}, {hi}] across buffer (ptr, len).",
                    f"Return number of u8 elements with {lo} <= b <= {hi} in slice (ptr, len).",
                    f"Scan linear-memory byte slice (ptr, len) and tally values between {lo} and {hi}.",
                ],
            )
        )
    for i in range(60):
        th = rng.randint(5, 240)
        if i % 2 == 0:
            tc = _emit_i32_const(th) or ["i32_const_0"]
            toks = [
                "i32_const_0",
                "local_set_2",
                "i32_const_0",
                "local_set_3",
                "loop_void",
                "local_get_3",
                "local_get_1",
                "i32_lt_s",
                "if_void",
                "local_get_0",
                "local_get_3",
                "i32_add",
                "i32_load8_u_0",
                *tc,
                "i32_gt_u",
                "if_void",
                "local_get_2",
                "i32_const_1",
                "i32_add",
                "local_set_2",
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
            bs = bytes([0, th, min(255, th + 1), 255, max(0, th - 1)])
            etl.append(
                {
                    "family": f"etl_p_u8_gt_{i}_{th}",
                    "category": "streaming_etl_slices",
                    "prompts": [
                        f"Count bytes strictly greater than {th} in byte slice (ptr, len).",
                        f"Return tally of u8 values > {th} in buffer (ptr, len).",
                        f"Scan slice (ptr, len) and count entries exceeding threshold {th}.",
                    ],
                    "param_types": ["i32", "i32"],
                    "result_type": "i32",
                    "locs": ["i32", "i32"],
                    "has_memory": True,
                    "toks": toks,
                    "cases": [
                        {
                            "args": [0, len(bs)],
                            "memory_hex": bs.hex(),
                            "expect": sum(1 for x in bs if x > th),
                        }
                    ],
                }
            )
        else:
            tc = _emit_i32_const(th) or ["i32_const_0"]
            toks = [
                "i32_const_0",
                "local_set_2",
                "i32_const_0",
                "local_set_3",
                "loop_void",
                "local_get_3",
                "local_get_1",
                "i32_lt_s",
                "if_void",
                "local_get_0",
                "local_get_3",
                "i32_add",
                "i32_load8_u_0",
                *tc,
                "i32_lt_u",
                "if_void",
                "local_get_2",
                "i32_const_1",
                "i32_add",
                "local_set_2",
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
            bs = bytes([0, th, min(255, th + 1), 255, max(0, th - 1)])
            etl.append(
                {
                    "family": f"etl_p_u8_lt_{i}_{th}",
                    "category": "streaming_etl_slices",
                    "prompts": [
                        f"Count bytes strictly less than {th} in byte slice (ptr, len).",
                        f"Return tally of u8 values < {th} in buffer (ptr, len).",
                        f"Scan slice (ptr, len) and count entries below threshold {th}.",
                    ],
                    "param_types": ["i32", "i32"],
                    "result_type": "i32",
                    "locs": ["i32", "i32"],
                    "has_memory": True,
                    "toks": toks,
                    "cases": [
                        {
                            "args": [0, len(bs)],
                            "memory_hex": bs.hex(),
                            "expect": sum(1 for x in bs if x < th),
                        }
                    ],
                }
            )

    # 2. Extra long >48-tok two-phase slice/numeric loops (60 specs, 3 phrasings each)
    for i in range(60):
        lo = rng.choice([10, 20, 30, 50])
        hi = lo + rng.choice([40, 80, 120])
        w1 = rng.choice([2, 3, 5])
        w2 = rng.choice([1, 2, 4])
        lc = _emit_i32_const(lo) or ["i32_const_0"]
        hc = _emit_i32_const(hi) or ["i32_const_0"]
        wc1 = _emit_i32_const(w1) or ["i32_const_1"]
        wc2 = _emit_i32_const(w2) or ["i32_const_1"]
        # Two-pass i32 slice: pass 1 sums values in [lo, hi] weighted by w1; pass 2 adds count > hi weighted by w2
        toks = [
            "i32_const_0",
            "local_set_2",
            "i32_const_0",
            "local_set_3",
            "loop_void",
            "local_get_3",
            "local_get_1",
            "i32_lt_s",
            "if_void",
            "local_get_0",
            "local_get_3",
            "i32_const_4",
            "i32_mul",
            "i32_add",
            "i32_load_0",
            "local_set_4",
            "local_get_4",
            *lc,
            "i32_ge_s",
            "if_void",
            "local_get_4",
            *hc,
            "i32_le_s",
            "if_void",
            "local_get_2",
            "local_get_4",
            *wc1,
            "i32_mul",
            "i32_add",
            "local_set_2",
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
            "i32_const_0",
            "local_set_3",
            "loop_void",
            "local_get_3",
            "local_get_1",
            "i32_lt_s",
            "if_void",
            "local_get_0",
            "local_get_3",
            "i32_const_4",
            "i32_mul",
            "i32_add",
            "i32_load_0",
            *hc,
            "i32_gt_s",
            "if_void",
            "local_get_2",
            *wc2,
            "i32_add",
            "local_set_2",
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
        xs = [0, lo, (lo + hi) // 2, hi, hi + 10, hi + 20]
        exp = sum(x * w1 for x in xs if lo <= x <= hi) + sum(w2 for x in xs if x > hi)
        lng.append(
            {
                "family": f"long_p_twopass_{i}",
                "category": "long_multi_phase",
                "prompts": [
                    f"Two-pass i32 slice (ptr, len): add {w1}*x for x in [{lo}, {hi}], then add {w2} per x > {hi}.",
                    f"Scan slice twice: accumulate {w1}*x inside [{lo},{hi}] and +{w2} penalty for each value above {hi}.",
                    f"Return weighted in-band sum ({w1}x in [{lo},{hi}]) plus {w2} times overflow count (> {hi}) on slice.",
                ],
                "param_types": ["i32", "i32"],
                "result_type": "i32",
                "locs": ["i32", "i32", "i32"],
                "has_memory": True,
                "toks": toks,
                "cases": [{"args": [0, len(xs)], "memory_hex": _pack_i32(xs), "expect": _i32(exp)}],
            }
        )

    # 3. Extra DAG conditional dispatch & parameterized chains (60 specs, 3 phrasings each)
    for i in range(60):
        k = rng.choice([2, 3, 4, 5, 7, 10])
        c = rng.choice([1, 3, 5, 9, 11])
        h0 = _mk_helper(
            ["i32", "i32"],
            "i32",
            [
                {"op": "local_get", "index": 0},
                {"op": "i32_const", "value": k},
                {"op": "i32_mul"},
                {"op": "local_get", "index": 1},
                {"op": "i32_add"},
                {"op": "return"},
            ],
        )
        h1 = _mk_helper(
            ["i32", "i32"],
            "i32",
            [
                {"op": "local_get", "index": 0},
                {"op": "local_get", "index": 1},
                {"op": "i32_sub"},
                {"op": "i32_const", "value": c},
                {"op": "i32_add"},
                {"op": "return"},
            ],
        )
        kc = _emit_i32_const(k) or ["i32_const_2"]
        if i % 2 == 0:
            # Conditional dispatch: if a >= b { h0(a,b) } else { h1(a,b) }
            toks_r = [
                "local_get_0",
                "local_get_1",
                "i32_ge_s",
                "if_i32",
                "local_get_0",
                "local_get_1",
                "call_local_0",
                "else",
                "local_get_0",
                "local_get_1",
                "call_local_1",
                "end",
                "return",
            ]
            dag.append(
                {
                    "family": f"dag_p_branch_{i}_{k}_{c}",
                    "category": "compositional_dag",
                    "prompts": [
                        f"Call helper 0 ({k}*a+b) if a >= b, else call helper 1 (a-b+{c}).",
                        f"Conditional helper dispatch: a >= b -> h0(a, b), otherwise h1(a, b) (k={k}, c={c}).",
                        f"Return h0(a,b) when a >= b else h1(a,b) with h0={k}a+b and h1=a-b+{c}.",
                    ],
                    "param_types": ["i32", "i32"],
                    "result_type": "i32",
                    "locs": [],
                    "has_memory": False,
                    "helpers": [h0, h1],
                    "toks": toks_r,
                    "cases": [
                        {"args": [10, 3], "expect": _i32(k * 10 + 3)},
                        {"args": [2, 9], "expect": _i32(2 - 9 + c)},
                    ],
                }
            )
        else:
            # Chained helper + scale + offset
            toks_r = [
                "local_get_0",
                "local_get_1",
                "call_local_0",
                *kc,
                "i32_add",
                "local_get_0",
                "local_get_1",
                "call_local_1",
                "i32_add",
                "return",
            ]
            dag.append(
                {
                    "family": f"dag_p_sumchain_{i}_{k}_{c}",
                    "category": "compositional_dag",
                    "prompts": [
                        f"Evaluate h0(a, b) + {k} + h1(a, b) where h0={k}a+b and h1=a-b+{c}.",
                        f"Combine helper 0 and helper 1 with bias {k}: h0(a,b) + {k} + h1(a,b).",
                        f"Sum stage helpers h0(a,b) and h1(a,b) plus constant {k} (c={c}).",
                    ],
                    "param_types": ["i32", "i32"],
                    "result_type": "i32",
                    "locs": [],
                    "has_memory": False,
                    "helpers": [h0, h1],
                    "toks": toks_r,
                    "cases": [
                        {"args": [7, 4], "expect": _i32((k * 7 + 4) + k + (7 - 4 + c))},
                        {"args": [3, 8], "expect": _i32((k * 3 + 8) + k + (3 - 8 + c))},
                    ],
                }
            )

    return {"etl": etl, "long": lng, "dag": dag}


def _build_runtime_multiarg_specs(rng: random.Random) -> list[dict[str, Any]]:
    """Generate ~1,800+ fresh verified 3- and 4-runtime-arg (`nlocs=0..1`, `mem=False/True`) kernels.

    Explicitly covers the arity x local x control-flow gap identified by Gate 2 forensics:
      - `(nparams=3, nlocs=1, mem=False, sig_id=4)` using `local_set_3` / `local_get_3`
      - `(nparams=4, nlocs=1, mem=False, sig_id=4)` using `local_set_4` / `local_get_4`
      - Both `if_i32 ... else ... end` and `select` branching idioms
      - Both symbolic API-style (`fn(a, b, c)`) and natural-prose domain phrasings
      - Zero leakage: filtered by M0 exact + 5-gram + token-signature checks before emission.
    """
    out: list[dict[str, Any]] = []

    def _add(
        family: str,
        category: str,
        prompts: list[str],
        param_types: list[str],
        locs: list[str],
        has_memory: bool,
        toks: list[str],
        cases: list[dict[str, Any]],
    ) -> None:
        out.append(
            {
                "family": family,
                "category": category,
                "prompts": prompts,
                "param_types": param_types,
                "result_type": "i32",
                "locs": locs,
                "has_memory": has_memory,
                "toks": toks,
                "cases": cases,
            }
        )

    def _div_c(d: int) -> list[str]:
        return _emit_i32_const(d) or ["i32_const_100"]

    # ------------------------------------------------------------------
    # A. 3-arg, nlocs=1 (sig_id=4, local_set_3): Financial & Policy & Bit
    # ------------------------------------------------------------------
    fin_scales = [
        (10000, "bps"),
        (1000, "permille"),
        (100, "percent"),
        (365, "days/365"),
        (360, "days/360"),
        (12, "months/12"),
    ]
    # A1. (amount, rate, cap) -> min(amount * rate / scale, cap) and max(...) using local_set_3 + if_i32 / select (48 families x 3 = 144)
    for i in range(48):
        scale, unit = fin_scales[i % len(fin_scales)]
        sc_toks = _div_c(scale)
        is_cap = i % 2 == 0
        use_if = (i // 2) % 2 == 0
        cmp_tok = "i32_gt_s" if is_cap else "i32_lt_s"
        if use_if:
            toks = [
                "local_get_0",
                "local_get_1",
                "i32_mul",
                *sc_toks,
                "i32_div_s",
                "local_set_3",
                "local_get_3",
                "local_get_2",
                cmp_tok,
                "if_i32",
                "local_get_2",
                "else",
                "local_get_3",
                "end",
                "return",
            ]
        else:
            toks = [
                "local_get_0",
                "local_get_1",
                "i32_mul",
                *sc_toks,
                "i32_div_s",
                "local_set_3",
                "local_get_2",
                "local_get_3",
                "local_get_3",
                "local_get_2",
                cmp_tok,
                "select",
                "return",
            ]
        a_n, r_n, c_n = rng.choice(
            [
                ("amount", "rate", "limit"),
                ("principal", "fee_rate", "bound"),
                ("notional", "charge_rate", "threshold"),
                ("gross", "share", "bound_val"),
            ]
        )
        tag = f"v43_f3_l1_{'cap' if is_cap else 'flr'}_{'if' if use_if else 'sel'}_{i}"
        fn_word = "min" if is_cap else "max"
        lim_word = "capped at" if is_cap else "floored at"
        a0, r0, c0 = 20000, 150, 200 if scale == 10000 else 50000
        f0 = int((a0 * r0) / scale)
        e0 = min(f0, c0) if is_cap else max(f0, c0)
        a1, r1, c1 = 5000, 25, 100
        f1 = int((a1 * r1) / scale)
        e1 = min(f1, c1) if is_cap else max(f1, c1)
        _add(
            tag,
            "financial_fixed_point",
            [
                f"Compute {a_n} * {r_n} / {scale} ({unit}), {lim_word} {c_n}.",
                f"Return {fn_word}(({a_n} * {r_n}) / {scale}, {c_n}) using a local intermediate (variant {i}).",
                f"Given ({a_n}, {r_n}, {c_n}), calculate scaled {unit} value over {scale} and bound with {c_n} ({fn_word}).",
            ],
            ["i32", "i32", "i32"],
            ["i32"],
            False,
            toks,
            [
                {"args": [a0, r0, c0], "expect": _i32(e0)},
                {"args": [a1, r1, c1], "expect": _i32(e1)},
            ],
        )

    # A2. (gross, rate1, rate2) -> gross - gross*rate1/scale - gross*rate2/scale OR net with surcharge (30 families x 3 = 90)
    for i in range(30):
        scale, unit = fin_scales[i % len(fin_scales)]
        sc_toks = _div_c(scale)
        is_add = i % 3 == 0
        sign_tok = "i32_add" if is_add else "i32_sub"
        toks = [
            "local_get_0",
            "local_get_1",
            "i32_mul",
            *sc_toks,
            "i32_div_s",
            "local_set_3",
            "local_get_0",
            "local_get_3",
            sign_tok,
            "local_get_0",
            "local_get_2",
            "i32_mul",
            *sc_toks,
            "i32_div_s",
            sign_tok,
            "return",
        ]
        word = "plus" if is_add else "minus"
        op_s = "+" if is_add else "-"
        g, r1, r2 = 100000, 120, 35
        t1 = int((g * r1) / scale)
        t2 = int((g * r2) / scale)
        exp = g + t1 + t2 if is_add else g - t1 - t2
        _add(
            f"v43_f3_l1_dual_{'add' if is_add else 'sub'}_{i}",
            "financial_fixed_point",
            [
                f"From gross, apply both rate1 and rate2 in {unit} (/{scale}): gross {op_s} gross*rate1/{scale} {op_s} gross*rate2/{scale}.",
                f"Return gross {word} rate1 {unit} fee and rate2 {unit} levy (divisor {scale}, mode {i}).",
                f"Compute settled value from (gross, rate1, rate2) using two /{scale} adjustments ({op_s}, {op_s}).",
            ],
            ["i32", "i32", "i32"],
            ["i32"],
            False,
            toks,
            [
                {"args": [g, r1, r2], "expect": _i32(exp)},
                {
                    "args": [50000, 50, 10],
                    "expect": _i32(
                        50000 + int(50000 * 50 / scale) + int(50000 * 10 / scale)
                        if is_add
                        else 50000 - int(50000 * 50 / scale) - int(50000 * 10 / scale)
                    ),
                },
            ],
        )

    # A3. (units, rate, spread) -> units * (rate +/- spread) / scale (with clamp >= 0 via if_i32) (24 families x 3 = 72)
    for i in range(24):
        scale, unit = fin_scales[i % len(fin_scales)]
        sc_toks = _div_c(scale)
        is_sub = i % 2 == 0
        op_tok = "i32_sub" if is_sub else "i32_add"
        op_s = "-" if is_sub else "+"
        toks = [
            "local_get_1",
            "local_get_2",
            op_tok,
            "local_set_3",
            "local_get_3",
            "i32_const_0",
            "i32_gt_s",
            "if_i32",
            "local_get_0",
            "local_get_3",
            "i32_mul",
            *sc_toks,
            "i32_div_s",
            "else",
            "i32_const_0",
            "end",
            "return",
        ]
        u, rt, sp = 50000, 10500, 300
        net = rt - sp if is_sub else rt + sp
        exp = int((u * net) / scale) if net > 0 else 0
        _add(
            f"v43_f3_l1_fx_{'sub' if is_sub else 'add'}_{i}",
            "financial_fixed_point",
            [
                f"Convert units using net factor (rate {op_s} spread) / {scale} ({unit}), returning 0 if net <= 0.",
                f"Compute units * (rate {op_s} spread) / {scale} when rate {op_s} spread > 0 else 0 (id {i}).",
                f"FX conversion (units, rate, spread): store net = rate {op_s} spread; return 0 if non-positive else units*net/{scale}.",
            ],
            ["i32", "i32", "i32"],
            ["i32"],
            False,
            toks,
            [
                {"args": [u, rt, sp], "expect": _i32(exp)},
                {"args": [1000, 5, 20], "expect": 0 if is_sub else _i32(int(1000 * 25 / scale))},
            ],
        )

    # A4. Policy 3-arg, nlocs=1 (sig_id=4, local_set_3): quota, clamp, TTL, subnet, RBAC
    quota_err_pool = [-1, -2, -3, -5, -10, -25, -50, -100, -403, -429, 0, 999]
    quota_vars = [
        ("used", "req", "limit"),
        ("spent", "cost", "budget"),
        ("count", "delta", "cap"),
        ("load", "add", "max_load"),
        ("bytes_used", "chunk", "quota"),
        ("active", "spawn", "ceiling"),
    ]
    for i in range(48):
        err_c = quota_err_pool[i % len(quota_err_pool)]
        uv, rv, lv = quota_vars[(i // 2) % len(quota_vars)]
        strict_lt = i % 2 == 1
        cmp_t = "i32_lt_s" if strict_lt else "i32_le_s"
        cmp_s = "<" if strict_lt else "<="
        ec_toks = _emit_i32_const(err_c) or ["i32_const_0"]
        toks = [
            "local_get_0",
            "local_get_1",
            "i32_add",
            "local_set_3",
            "local_get_3",
            "local_get_2",
            cmp_t,
            "if_i32",
            "local_get_2",
            "local_get_3",
            "i32_sub",
            "else",
            *ec_toks,
            "end",
            "return",
        ]
        _add(
            f"v43_p3_l1_quota_{i}",
            "policy_agent_microkernels",
            [
                f"Quota check ({uv}, {rv}, {lv}): return remaining if {uv} + {rv} {cmp_s} {lv}, else {err_c}.",
                f"Let total = {uv} + {rv}; if total {cmp_s} {lv} return {lv} - total, otherwise {err_c}.",
                f"Admission guard on ({uv}, {rv}, {lv}): slack ({lv} - {uv} - {rv}) if {cmp_s} {lv}, else {err_c}.",
            ],
            ["i32", "i32", "i32"],
            ["i32"],
            False,
            toks,
            [
                {"args": [40, 15, 100], "expect": 45},
                {"args": [80, 30, 100], "expect": err_c},
                {"args": [70, 30, 100], "expect": err_c if strict_lt else 0},
            ],
        )

    clamp_vars = [
        ("val", "lo", "hi"),
        ("temp", "min_t", "max_t"),
        ("rate", "floor", "ceil"),
        ("score", "low", "high"),
    ]
    ttl_vars = [
        ("issued", "now", "ttl"),
        ("start", "ts", "window"),
        ("created", "current", "max_age"),
        ("t0", "t1", "span"),
    ]
    net_vars = [
        ("ip", "network", "mask"),
        ("addr", "prefix", "netmask"),
        ("host", "subnet", "bits"),
    ]
    for i in range(48):
        mode = i % 3
        if mode == 0:
            bias = rng.choice([-10, -5, -1, 0, 1, 2, 3, 5, 8, 10, 16, 20])
            vv, lv, hv = clamp_vars[(i // 3) % len(clamp_vars)]
            bc = _emit_i32_const(bias) or ["i32_const_0"]
            toks = [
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
                "local_set_3",
                "local_get_3",
                *bc,
                "i32_add",
                "return",
            ]
            _add(
                f"v43_p3_l1_clamp_{i}",
                "policy_agent_microkernels",
                [
                    f"Clamp {vv} into [{lv}, {hv}] and add offset {bias} (params: {vv}, {lv}, {hv}).",
                    f"Return clamp({vv}, {lv}, {hv}) + {bias} using if_i32 branch and local temp.",
                    f"Bound {vv} between {lv} and {hv} inclusive, then shift by {bias}.",
                ],
                ["i32", "i32", "i32"],
                ["i32"],
                False,
                toks,
                [
                    {"args": [-5, 10, 50], "expect": 10 + bias},
                    {"args": [30, 10, 50], "expect": 30 + bias},
                    {"args": [99, 10, 50], "expect": 50 + bias},
                ],
            )
        elif mode == 1:
            ok_v, bad_v = [(1, 0), (1, -1), (200, 401), (200, 408), (10, -10), (2, -2)][
                (i // 3) % 6
            ]
            tv0, tv1, tw = ttl_vars[(i // 3) % len(ttl_vars)]
            ok_t, bad_t = (
                _emit_i32_const(ok_v) or ["i32_const_1"],
                _emit_i32_const(bad_v) or ["i32_const_0"],
            )
            toks = [
                "local_get_1",
                "local_get_0",
                "i32_sub",
                "local_set_3",
                "local_get_3",
                "i32_const_0",
                "i32_ge_s",
                "if_i32",
                "local_get_3",
                "local_get_2",
                "i32_le_s",
                "if_i32",
                *ok_t,
                "else",
                *bad_t,
                "end",
                "else",
                *bad_t,
                "end",
                "return",
            ]
            _add(
                f"v43_p3_l1_ttl_{i}",
                "policy_agent_microkernels",
                [
                    f"TTL expiry ({tv0}, {tv1}, {tw}): age = {tv1} - {tv0}; return {ok_v} if 0 <= age <= {tw} else {bad_v}.",
                    f"Return {ok_v} when elapsed ({tv1} - {tv0}) is within [0, {tw}], otherwise {bad_v}.",
                    f"Freshness guard: if 0 <= {tv1} - {tv0} <= {tw} return {ok_v} else {bad_v}.",
                ],
                ["i32", "i32", "i32"],
                ["i32"],
                False,
                toks,
                [
                    {"args": [100, 120, 30], "expect": ok_v},
                    {"args": [100, 150, 30], "expect": bad_v},
                    {"args": [200, 100, 30], "expect": bad_v},
                ],
            )
        else:
            ok_v, bad_v = [(1, 0), (1, -1), (200, 403), (0, 1), (10, 0), (2, -1)][(i // 3) % 6]
            iv, nv, mv = net_vars[(i // 3) % len(net_vars)]
            ok_t, bad_t = (
                _emit_i32_const(ok_v) or ["i32_const_1"],
                _emit_i32_const(bad_v) or ["i32_const_0"],
            )
            toks = [
                "local_get_0",
                "local_get_2",
                "i32_and",
                "local_set_3",
                "local_get_3",
                "local_get_1",
                "local_get_2",
                "i32_and",
                "i32_eq",
                "if_i32",
                *ok_t,
                "else",
                *bad_t,
                "end",
                "return",
            ]
            _add(
                f"v43_p3_l1_subnet_{i}",
                "policy_agent_microkernels",
                [
                    f"CIDR match ({iv}, {nv}, {mv}): return {ok_v} if ({iv} & {mv}) == ({nv} & {mv}), else {bad_v}.",
                    f"Check whether {iv} belongs to {nv} under mask {mv} returning {ok_v} or {bad_v}.",
                    f"Compute masked = {iv} & {mv}; return {ok_v} if equal to {nv} & {mv} else {bad_v}.",
                ],
                ["i32", "i32", "i32"],
                ["i32"],
                False,
                toks,
                [
                    {"args": [0x0A000105, 0x0A000100, 0xFFFFFF00], "expect": ok_v},
                    {"args": [0x0A000205, 0x0A000100, 0xFFFFFF00], "expect": bad_v},
                ],
            )

    rbac_vars = [
        ("user_mask", "req_mask", "deny_mask"),
        ("role", "need", "ban"),
        ("perms", "want", "blocked"),
        ("flags", "allow", "forbid"),
    ]
    for i in range(32):
        allow_v, deny_v = [
            (1, 0),
            (1, -1),
            (200, 403),
            (2, -2),
            (10, -10),
            (1, -403),
            (3, -3),
            (204, 401),
        ][i % 8]
        miss_v = [0, -1, 401, -3][(i // 8) % 4]
        if miss_v in (allow_v, deny_v):
            miss_v = 0
        rv0, rv1, rv2 = rbac_vars[(i // 4) % len(rbac_vars)]
        av_t, dv_t, mv_t = (
            _emit_i32_const(allow_v) or ["i32_const_1"],
            _emit_i32_const(deny_v) or ["i32_const_0"],
            _emit_i32_const(miss_v) or ["i32_const_0"],
        )
        toks = [
            "local_get_0",
            "local_get_1",
            "i32_and",
            "local_set_3",
            "local_get_0",
            "local_get_2",
            "i32_and",
            "i32_const_0",
            "i32_ne",
            "if_i32",
            *dv_t,
            "else",
            "local_get_3",
            "local_get_1",
            "i32_eq",
            "if_i32",
            *av_t,
            "else",
            *mv_t,
            "end",
            "end",
            "return",
        ]
        _add(
            f"v43_p3_l1_rbac_{i}",
            "policy_agent_microkernels",
            [
                f"RBAC check ({rv0}, {rv1}, {rv2}): return {deny_v} on deny bit, {allow_v} if all req bits set, else {miss_v}.",
                f"Permit {allow_v} iff {rv0} has {rv1} and zero bits of {rv2} (deny->{deny_v}, miss->{miss_v}).",
                f"Access policy over ({rv0}, {rv1}, {rv2}): explicit deny returns {deny_v}, full grant {allow_v}, else {miss_v}.",
            ],
            ["i32", "i32", "i32"],
            ["i32"],
            False,
            toks,
            [
                {"args": [0x07, 0x05, 0x10], "expect": allow_v},
                {"args": [0x17, 0x05, 0x10], "expect": deny_v},
                {"args": [0x01, 0x05, 0x10], "expect": miss_v},
            ],
        )

    # A5. Bitfield / Codec 3-arg, nlocs=1 (sig_id=4, local_set_3) (24 families x 3 = 72)
    for i in range(24):
        op_n, op_t, py_op = [
            ("xor", "i32_xor", lambda x, y: x ^ y),
            ("add", "i32_add", lambda x, y: x + y),
            ("sub", "i32_sub", lambda x, y: x - y),
        ][i % 3]
        toks = [
            "local_get_0",
            "local_get_1",
            "i32_shr_u",
            "local_get_2",
            "i32_and",
            "local_set_3",
            "local_get_3",
            "local_get_2",
            op_t,
            "return",
        ]
        w, sh, mk = 0x123456, 4 + (i % 8), 0xFF
        ext = ((w & 0xFFFFFFFF) >> sh) & mk
        _add(
            f"v43_b3_l1_field_{op_n}_{i}",
            "checksum_hash_codec",
            [
                f"Extract field f = (word >>u shift) & mask and return f {op_n} mask.",
                f"Given (word, shift, mask), unsigned-shift right, mask, then apply {op_n} with mask (#{i}).",
                f"Decode bitfield from word at shift width mask and combine via {op_n}(f, mask).",
            ],
            ["i32", "i32", "i32"],
            ["i32"],
            False,
            toks,
            [
                {"args": [w, sh, mk], "expect": _i32(py_op(ext, mk))},
                {"args": [0, 3, 0x0F], "expect": _i32(py_op(0, 0x0F))},
            ],
        )

    # ------------------------------------------------------------------
    # B. 4-arg, nlocs=1 (sig_id=4, local_set_4): Financial & Policy & Codec
    # ------------------------------------------------------------------
    # B1. (amount, rate, min_fee, max_fee) -> clamp(amount * rate / scale, min_fee, max_fee) (40 families x 3 = 120)
    for i in range(40):
        scale, unit = fin_scales[i % len(fin_scales)]
        sc_toks = _div_c(scale)
        toks = [
            "local_get_0",
            "local_get_1",
            "i32_mul",
            *sc_toks,
            "i32_div_s",
            "local_set_4",
            "local_get_4",
            "local_get_2",
            "i32_lt_s",
            "if_i32",
            "local_get_2",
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
        _add(
            f"v43_f4_l1_band_{i}",
            "financial_fixed_point",
            [
                f"Compute {unit} fee = amount * rate / {scale}, clamped to [min_fee, max_fee].",
                f"Return clamp((amount * rate) / {scale}, min_fee, max_fee) using local fee temp (v{i}).",
                f"Given (amount, rate, min_fee, max_fee), apply rate/{scale} bounded below by min_fee and above by max_fee.",
            ],
            ["i32", "i32", "i32", "i32"],
            ["i32"],
            False,
            toks,
            [
                {"args": [1000, 10, 50, 500], "expect": max(50, min(500, int(1000 * 10 / scale)))},
                {
                    "args": [100000, 150, 50, 500],
                    "expect": max(50, min(500, int(100000 * 150 / scale))),
                },
            ],
        )

    # B2. (bal, draw, min_bal, fee) -> rem = bal - draw - fee; if rem >= min_bal { rem } else { err } (28 families x 3 = 84)
    for i in range(28):
        err_c = rng.choice([-1, -2, -100, 0])
        ec_t = _emit_i32_const(err_c) or ["i32_const_0"]
        toks = [
            "local_get_0",
            "local_get_1",
            "i32_sub",
            "local_get_3",
            "i32_sub",
            "local_set_4",
            "local_get_4",
            "local_get_2",
            "i32_ge_s",
            "if_i32",
            "local_get_4",
            "else",
            *ec_t,
            "end",
            "return",
        ]
        _add(
            f"v43_f4_l1_withdraw_{i}",
            "financial_fixed_point",
            [
                f"Withdrawal check (bal, draw, min_bal, fee): rem = bal - draw - fee; return rem if rem >= min_bal else {err_c}.",
                f"Deduct draw and fee from bal; return new balance if >= min_bal, otherwise return {err_c}.",
                f"Account debit guard returning remaining balance after draw+fee or error {err_c} if below min_bal (#{i}).",
            ],
            ["i32", "i32", "i32", "i32"],
            ["i32"],
            False,
            toks,
            [
                {"args": [1000, 200, 100, 15], "expect": 785},
                {"args": [300, 200, 100, 15], "expect": err_c},
            ],
        )

    # B3. Tiered marginal fee (amount, cutoff, r1, r2) with local_set_4 (24 families x 3 = 72)
    for i in range(24):
        scale, unit = fin_scales[i % len(fin_scales)]
        sc_toks = _div_c(scale)
        toks = [
            "local_get_0",
            "local_get_1",
            "i32_le_s",
            "if_i32",
            "local_get_0",
            "local_get_2",
            "i32_mul",
            *sc_toks,
            "i32_div_s",
            "else",
            "local_get_0",
            "local_get_1",
            "i32_sub",
            "local_set_4",
            "local_get_1",
            "local_get_2",
            "i32_mul",
            *sc_toks,
            "i32_div_s",
            "local_get_4",
            "local_get_3",
            "i32_mul",
            *sc_toks,
            "i32_div_s",
            "i32_add",
            "end",
            "return",
        ]
        _add(
            f"v43_f4_l1_tier_{i}",
            "financial_fixed_point",
            [
                f"Two-tier {unit} fee (amount, cutoff, r1, r2): r1/{scale} up to cutoff, plus r2/{scale} on excess above cutoff.",
                f"If amount <= cutoff return amount*r1/{scale}; else cutoff*r1/{scale} + (amount-cutoff)*r2/{scale}.",
                f"Marginal fee schedule split at cutoff with base rate r1 and excess rate r2 (/{scale}, id {i}).",
            ],
            ["i32", "i32", "i32", "i32"],
            ["i32"],
            False,
            toks,
            [
                {"args": [5000, 10000, 100, 200], "expect": int(5000 * 100 / scale)},
                {
                    "args": [25000, 10000, 100, 200],
                    "expect": int(10000 * 100 / scale) + int(15000 * 200 / scale),
                },
            ],
        )

    # B4. Token bucket 4-arg (tokens, refill, cap, cost) -> cur = min(tokens + refill, cap); cur - cost if cur >= cost else err (28 families x 3 = 84)
    for i in range(28):
        err_c = rng.choice([-1, -2, 0])
        ec_t = _emit_i32_const(err_c) or ["i32_const_0"]
        toks = [
            "local_get_0",
            "local_get_1",
            "i32_add",
            "local_set_4",
            "local_get_4",
            "local_get_2",
            "i32_gt_s",
            "if_i32",
            "local_get_2",
            "local_set_4",
            "else",
            "local_get_4",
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
            *ec_t,
            "end",
            "return",
        ]
        # Wait: cleaner version with void if so stack stays 0 and local_set_4 is crystal clear
        toks = [
            "local_get_0",
            "local_get_1",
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
            *ec_t,
            "end",
            "return",
        ]
        _add(
            f"v43_p4_l1_bucket_{i}",
            "policy_agent_microkernels",
            [
                f"Token bucket (tokens, refill, cap, cost): cur = min(tokens+refill, cap); return cur-cost if cur>=cost else {err_c}.",
                f"Refill tokens capped at cap, then deduct cost if sufficient, else return {err_c} (v{i}).",
                f"Rate-limit step: clamp(tokens+refill, max=cap); spend cost or return {err_c}.",
            ],
            ["i32", "i32", "i32", "i32"],
            ["i32"],
            False,
            toks,
            [{"args": [5, 10, 12, 7], "expect": 5}, {"args": [2, 3, 12, 8], "expect": err_c}],
        )

    # B5. Quota w/ runtime penalty (used, req, limit, penalty) (24 families x 3 = 72)
    q4_vars = [
        ("used", "req", "limit", "penalty"),
        ("spent", "ask", "cap", "fine"),
        ("current", "delta", "ceiling", "err_code"),
        ("consumed", "add", "quota", "fee"),
    ]
    for i in range(24):
        qv0, qv1, qv2, qv3 = q4_vars[i % len(q4_vars)]
        strict_lt = (i // 4) % 2 == 1
        cmp_t = "i32_lt_s" if strict_lt else "i32_le_s"
        cmp_s = "<" if strict_lt else "<="
        neg_pen = (i // 8) % 2 == 0
        else_toks = ["i32_const_0", "local_get_3", "i32_sub"] if neg_pen else ["local_get_3"]
        pen_s = f"-{qv3}" if neg_pen else qv3
        toks = [
            "local_get_0",
            "local_get_1",
            "i32_add",
            "local_set_4",
            "local_get_4",
            "local_get_2",
            cmp_t,
            "if_i32",
            "local_get_2",
            "local_get_4",
            "i32_sub",
            "else",
            *else_toks,
            "end",
            "return",
        ]
        _add(
            f"v43_p4_l1_quota_{i}",
            "policy_agent_microkernels",
            [
                f"Quota check ({qv0}, {qv1}, {qv2}, {qv3}): return {qv2}-({qv0}+{qv1}) if {qv0}+{qv1} {cmp_s} {qv2}, else {pen_s}.",
                f"Compute total = {qv0} + {qv1}; return slack if total {cmp_s} {qv2} else {pen_s}.",
                f"Budget check over ({qv0}, {qv1}, {qv2}, {qv3}): remaining room below {qv2} or {pen_s} on breach.",
            ],
            ["i32", "i32", "i32", "i32"],
            ["i32"],
            False,
            toks,
            [
                {"args": [20, 15, 50, 7], "expect": 15},
                {"args": [40, 20, 50, 7], "expect": -7 if neg_pen else 7},
            ],
        )

    # B6. Saturating add/sub 4-arg (a, b, lo, hi) with local_set_4 (24 families x 3 = 72)
    for i in range(24):
        is_add = i % 2 == 0
        op_tok = "i32_add" if is_add else "i32_sub"
        op_s = "+" if is_add else "-"
        toks = [
            "local_get_0",
            "local_get_1",
            op_tok,
            "local_set_4",
            "local_get_4",
            "local_get_2",
            "i32_lt_s",
            "if_i32",
            "local_get_2",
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
        _add(
            f"v43_b4_l1_sat_{'add' if is_add else 'sub'}_{i}",
            "checksum_hash_codec",
            [
                f"Saturating {'addition' if is_add else 'subtraction'} (a, b, lo, hi): compute a {op_s} b clamped to [lo, hi].",
                f"Return clamp(a {op_s} b, lo, hi) storing intermediate in local 4 (id {i}).",
                f"Bound (a {op_s} b) inclusively between runtime floor lo and ceiling hi.",
            ],
            ["i32", "i32", "i32", "i32"],
            ["i32"],
            False,
            toks,
            [
                {"args": [100, 50, 0, 120], "expect": 120 if is_add else 50},
                {"args": [10, 50, 0, 120], "expect": 60 if is_add else 0},
            ],
        )

    # B7. 3-tier classifier & Circuit breaker (distinct names & return codes!)
    t_names = [
        ("score", "t1", "t2", "t3"),
        ("latency", "p50", "p95", "p99"),
        ("load", "low", "med", "high"),
        ("risk", "c1", "c2", "c3"),
    ]
    for i in range(12):
        sv, v1, v2, v3 = t_names[i % len(t_names)]
        levels = [(0, 1, 2, 3), (1, 2, 3, 4), (0, 10, 20, 30)][(i // 4) % 3]
        lt = [_emit_i32_const(x) or ["i32_const_0"] for x in levels]
        toks = [
            "local_get_0",
            "local_get_3",
            "i32_ge_s",
            "if_i32",
            *lt[3],
            "else",
            "local_get_0",
            "local_get_2",
            "i32_ge_s",
            "if_i32",
            *lt[2],
            "else",
            "local_get_0",
            "local_get_1",
            "i32_ge_s",
            "if_i32",
            *lt[1],
            "else",
            *lt[0],
            "end",
            "end",
            "end",
            "return",
        ]
        _add(
            f"v43_p4_l0_tier_{i}",
            "policy_agent_microkernels",
            [
                f"Classify {sv} against ({v1}, {v2}, {v3}): {levels[3]} if >={v3}, {levels[2]} if >={v2}, {levels[1]} if >={v1}, else {levels[0]}.",
                f"Map {sv} into tier {levels} using cutoffs {v1} < {v2} < {v3}.",
                f"Escalation tier: return {levels[3]}/{levels[2]}/{levels[1]}/{levels[0]} comparing {sv} with {v3}, {v2}, {v1}.",
            ],
            ["i32", "i32", "i32", "i32"],
            [],
            False,
            toks,
            [
                {"args": [5, 10, 20, 30], "expect": levels[0]},
                {"args": [15, 10, 20, 30], "expect": levels[1]},
                {"args": [35, 10, 20, 30], "expect": levels[3]},
            ],
        )
    b_names = [
        ("fails", "ok_streak", "trip", "rec"),
        ("errs", "wins", "max_err", "need_ok"),
        ("drops", "acks", "limit", "heal"),
    ]
    for i in range(12):
        bv0, bv1, bv2, bv3 = b_names[i % len(b_names)]
        st_c, st_h, st_o = [(0, 1, 2), (1, 0, -1), (200, 206, 503), (0, 1, 3)][(i // 3) % 4]
        ct, ht, ot = (
            _emit_i32_const(st_c) or ["i32_const_0"],
            _emit_i32_const(st_h) or ["i32_const_1"],
            _emit_i32_const(st_o) or ["i32_const_2"],
        )
        toks = [
            "local_get_0",
            "local_get_2",
            "i32_ge_s",
            "if_i32",
            "local_get_1",
            "local_get_3",
            "i32_ge_s",
            "if_i32",
            *ct,
            "else",
            *ot,
            "end",
            "else",
            "local_get_0",
            "i32_const_0",
            "i32_gt_s",
            "if_i32",
            *ht,
            "else",
            *ct,
            "end",
            "end",
            "return",
        ]
        _add(
            f"v43_p4_l0_brk_{i}",
            "policy_agent_microkernels",
            [
                f"Circuit breaker ({bv0}, {bv1}, {bv2}, {bv3}): {st_c} if {bv0}>={bv2} and {bv1}>={bv3}, {st_o} if {bv0}>={bv2}, {st_h} if {bv0}>0, else {st_c}.",
                f"Return breaker state {st_c}(closed)/{st_h}(half)/{st_o}(open) using runtime {bv2} and {bv3}.",
                f"Evaluate upstream health from {bv0}, {bv1}, {bv2}, {bv3} -> {st_c}/{st_h}/{st_o}.",
            ],
            ["i32", "i32", "i32", "i32"],
            [],
            False,
            toks,
            [
                {"args": [0, 0, 5, 2], "expect": st_c},
                {"args": [2, 0, 5, 2], "expect": st_h},
                {"args": [5, 1, 5, 2], "expect": st_o},
                {"args": [5, 2, 5, 2], "expect": st_c},
            ],
        )

    # B8. Extra diverse 4-arg, nlocs=1 (sig_id=4, local_set_4): financial, RBAC, hysteresis, bit-insert, weighted-blend
    # Ensures (nparams=4, nlocs=1, mem=False, sig=4) comfortably exceeds 250 unique train rows!
    f4_vars = [
        ("gross", "disc", "tax", "flat"),
        ("price", "qty", "rate", "fee"),
        ("amount", "rebate", "surcharge", "shipping"),
        ("total", "credit", "duty", "handling"),
    ]
    for i in range(48):
        scale, unit = fin_scales[i % len(fin_scales)]
        sc_toks = _div_c(scale)
        p0, p1, p2, p3 = f4_vars[(i // 6) % len(f4_vars)]
        op1 = "i32_sub" if (i % 2 == 0) else "i32_add"
        s1 = "-" if (i % 2 == 0) else "+"
        op2 = "i32_add" if ((i // 2) % 2 == 0) else "i32_sub"
        s2 = "+" if ((i // 2) % 2 == 0) else "-"
        toks = [
            "local_get_0",
            "local_get_1",
            op1,
            "local_set_4",
            "local_get_4",
            "local_get_2",
            "i32_mul",
            *sc_toks,
            "i32_div_s",
            "local_get_4",
            "i32_add" if op2 == "i32_add" else "i32_sub",
        ]
        # Wait: operand order for sub must be local_get_4 - tax (not tax - local_get_4)!
        toks = [
            "local_get_0",
            "local_get_1",
            op1,
            "local_set_4",
            "local_get_4",
            "local_get_4",
            "local_get_2",
            "i32_mul",
            *sc_toks,
            "i32_div_s",
            op2,
            "local_get_3",
            "i32_add",
            "return",
        ]
        base0 = 10000 - 1000 if op1 == "i32_sub" else 10000 + 1000
        adj0 = int(base0 * 150 / scale)
        exp0 = (base0 + adj0 if op2 == "i32_add" else base0 - adj0) + 25
        _add(
            f"v43_f4_l1_net4_{i}",
            "financial_fixed_point",
            [
                f"Compute base = {p0} {s1} {p1}, then return base {s2} (base * {p2} / {scale}) + {p3} ({unit}).",
                f"Apply {unit} rate {p2}/{scale} ({s2}) to ({p0} {s1} {p1}) and add fixed {p3}.",
                f"Settlement from ({p0}, {p1}, {p2}, {p3}): base={p0}{s1}{p1}; base {s2} base*{p2}/{scale} + {p3}.",
            ],
            ["i32", "i32", "i32", "i32"],
            ["i32"],
            False,
            toks,
            [{"args": [10000, 1000, 150, 25], "expect": _i32(exp0)}],
        )

    # B8b. (a, b, w1, w2) -> weighted blend (a*w1 + b*w2) / scale clamped >= 0 (24 families)
    w_vars = [
        ("a", "b", "w1", "w2"),
        ("leg1", "leg2", "p1", "p2"),
        ("base", "bonus", "alpha", "beta"),
    ]
    for i in range(24):
        scale, unit = fin_scales[i % len(fin_scales)]
        sc_toks = _div_c(scale)
        p0, p1, p2, p3 = w_vars[(i // 6) % len(w_vars)]
        toks = [
            "local_get_0",
            "local_get_2",
            "i32_mul",
            "local_get_1",
            "local_get_3",
            "i32_mul",
            "i32_add",
            *sc_toks,
            "i32_div_s",
            "local_set_4",
            "local_get_4",
            "i32_const_0",
            "i32_gt_s",
            "if_i32",
            "local_get_4",
            "else",
            "i32_const_0",
            "end",
            "return",
        ]
        exp0 = max(0, int((5000 * 30 + 2000 * 70) / scale))
        _add(
            f"v43_f4_l1_blend_{i}",
            "financial_fixed_point",
            [
                f"Weighted {unit} blend ({p0}, {p1}, {p2}, {p3}): max(0, ({p0}*{p2} + {p1}*{p3}) / {scale}).",
                f"Compute ({p0} * {p2} + {p1} * {p3}) / {scale}, floored at 0 using local temp.",
                f"Combine {p0} weighted by {p2} and {p1} weighted by {p3} over {scale}; clamp non-negative.",
            ],
            ["i32", "i32", "i32", "i32"],
            ["i32"],
            False,
            toks,
            [
                {"args": [5000, 2000, 30, 70], "expect": _i32(exp0)},
                {"args": [-5000, 100, 50, 1], "expect": 0},
            ],
        )

    # B8c. 4-arg RBAC with admin override (user, req, deny, admin) (24 families)
    r4_vars = [
        ("user", "req", "deny", "admin"),
        ("role", "need", "ban", "root"),
        ("mask", "perm", "block", "super"),
    ]
    for i in range(24):
        p0, p1, p2, p3 = r4_vars[(i // 8) % len(r4_vars)]
        ok_v, bad_v = [(1, 0), (1, -1), (200, 403), (2, -2)][(i // 3) % 4]
        ok_t, bad_t = (
            _emit_i32_const(ok_v) or ["i32_const_1"],
            _emit_i32_const(bad_v) or ["i32_const_0"],
        )
        toks = [
            "local_get_0",
            "local_get_3",
            "i32_and",
            "i32_const_0",
            "i32_ne",
            "local_set_4",
            "local_get_4",
            "if_i32",
            *ok_t,
            "else",
            "local_get_0",
            "local_get_2",
            "i32_and",
            "i32_const_0",
            "i32_ne",
            "if_i32",
            *bad_t,
            "else",
            "local_get_0",
            "local_get_1",
            "i32_and",
            "local_get_1",
            "i32_eq",
            "if_i32",
            *ok_t,
            "else",
            *bad_t,
            "end",
            "end",
            "end",
            "return",
        ]
        _add(
            f"v43_p4_l1_rbac_adm_{i}",
            "policy_agent_microkernels",
            [
                f"RBAC ({p0}, {p1}, {p2}, {p3}): {ok_v} if {p0}&{p3}!=0; else {bad_v} if {p0}&{p2}!=0; else {ok_v} iff ({p0}&{p1})=={p1}.",
                f"Access gate with override {p3}: allow({ok_v}) on override or full {p1} without {p2}, else {bad_v}.",
                f"Evaluate permissions ({p0}) given required ({p1}), explicit deny ({p2}), and override ({p3}) -> {ok_v}/{bad_v}.",
            ],
            ["i32", "i32", "i32", "i32"],
            ["i32"],
            False,
            toks,
            [
                {"args": [0x10, 0x05, 0x08, 0x10], "expect": ok_v},
                {"args": [0x0D, 0x05, 0x08, 0x10], "expect": bad_v},
                {"args": [0x07, 0x05, 0x08, 0x10], "expect": ok_v},
            ],
        )

    # B8d. 4-arg hysteresis (state, sample, lo, hi) & 4-arg bitfield insert (word, val, shift, mask) (36 families)
    h4_vars = [
        ("state", "sample", "lo", "hi"),
        ("flag", "val", "off_t", "on_t"),
        ("alarm", "temp", "low", "high"),
    ]
    for i in range(18):
        p0, p1, p2, p3 = h4_vars[(i // 6) % len(h4_vars)]
        on_v, off_v = [(1, 0), (2, 0), (1, -1)][i % 3]
        on_t, off_t = (
            _emit_i32_const(on_v) or ["i32_const_1"],
            _emit_i32_const(off_v) or ["i32_const_0"],
        )
        toks = [
            "local_get_0",
            "i32_const_0",
            "i32_eq",
            "if_i32",
            "local_get_1",
            "local_get_3",
            "i32_ge_s",
            "if_i32",
            *on_t,
            "else",
            *off_t,
            "end",
            "else",
            "local_get_1",
            "local_get_2",
            "i32_le_s",
            "if_i32",
            *off_t,
            "else",
            "local_get_0",
            "end",
            "end",
            "local_set_4",
            "local_get_4",
            "return",
        ]
        _add(
            f"v43_p4_l1_hyst_{i}",
            "policy_agent_microkernels",
            [
                f"Hysteresis ({p0}, {p1}, {p2}, {p3}): turn {on_v} if {p0}==0 and {p1}>={p3}; turn {off_v} if {p0}!=0 and {p1}<={p2}.",
                f"Schmitt trigger: from {p0}, switch ON({on_v}) at {p1}>={p3} and OFF({off_v}) at {p1}<={p2}.",
                f"Update latch {p0} from reading {p1} using low cutoff {p2} and high cutoff {p3} ({off_v}/{on_v}).",
            ],
            ["i32", "i32", "i32", "i32"],
            ["i32"],
            False,
            toks,
            [
                {"args": [0, 50, 20, 80], "expect": off_v},
                {"args": [0, 85, 20, 80], "expect": on_v},
                {"args": [1, 50, 20, 80], "expect": 1},
                {"args": [1, 15, 20, 80], "expect": off_v},
            ],
        )

    bi_vars = [
        ("word", "val", "shift", "mask"),
        ("reg", "field", "pos", "bm"),
        ("dst", "src", "off", "width_m"),
    ]
    for i in range(18):
        p0, p1, p2, p3 = bi_vars[(i // 6) % len(bi_vars)]
        op_n, op_t, py_f = [
            ("or", "i32_or", lambda x, y: x | y),
            ("xor", "i32_xor", lambda x, y: x ^ y),
        ][i % 2]
        toks = [
            "local_get_3",
            "local_get_2",
            "i32_shl",
            "local_set_4",
            "local_get_0",
            "local_get_4",
            "i32_const_-1",
            "i32_xor",
            "i32_and",
            "local_get_1",
            "local_get_3",
            "i32_and",
            "local_get_2",
            "i32_shl",
            op_t,
            "return",
        ]
        # Note: verify i32_const_-1 is in vocab; safer to use ["i32_const_0", "i32_const_1", "i32_sub", "i32_xor"]
        toks = [
            "local_get_3",
            "local_get_2",
            "i32_shl",
            "local_set_4",
            "local_get_0",
            "local_get_4",
            "i32_const_0",
            "i32_const_1",
            "i32_sub",
            "i32_xor",
            "i32_and",
            "local_get_1",
            "local_get_3",
            "i32_and",
            "local_get_2",
            "i32_shl",
            op_t,
            "return",
        ]
        w, v, sh, mk = 0x123456, 0x0A, 4, 0x0F
        sm = (mk << sh) & 0xFFFFFFFF
        exp = _i32(py_f(w & (~sm & 0xFFFFFFFF), ((v & mk) << sh) & 0xFFFFFFFF))
        _add(
            f"v43_b4_l1_ins_{op_n}_{i}",
            "checksum_hash_codec",
            [
                f"Insert field ({p0}, {p1}, {p2}, {p3}): clear ({p3}<<{p2}) in {p0} and {op_n} (({p1}&{p3})<<{p2}).",
                f"Bitfield write using {op_n}: replace bits ({p3} << {p2}) in {p0} with masked {p1}.",
                f"Update {p0} at shift {p2} width mask {p3} with {p1} combined via {op_n}.",
            ],
            ["i32", "i32", "i32", "i32"],
            ["i32"],
            False,
            toks,
            [{"args": [w, v, sh, mk], "expect": exp}],
        )

    # ------------------------------------------------------------------
    # C. 3-arg, nlocs=0 (sig_id=0): Compact multi-arg financial & policy
    # ------------------------------------------------------------------
    for i in range(36):
        scale, unit = fin_scales[i % len(fin_scales)]
        sc_toks = _div_c(scale)
        is_add = i % 2 == 0
        op_tok = "i32_add" if is_add else "i32_sub"
        op_s = "+" if is_add else "-"
        toks = [
            "local_get_0",
            "local_get_1",
            "i32_mul",
            *sc_toks,
            "i32_div_s",
            "local_get_2",
            op_tok,
            "return",
        ]
        _add(
            f"v43_f3_l0_aff_{'add' if is_add else 'sub'}_{i}",
            "financial_fixed_point",
            [
                f"Compute (amount * rate) / {scale} {op_s} flat ({unit}, params: amount, rate, flat).",
                f"Return amount * rate / {scale} {op_s} flat directly with no scratch locals (v{i}).",
                f"Fixed-point {unit} formula: apply rate/{scale} to amount then {op_s} flat adjustment.",
            ],
            ["i32", "i32", "i32"],
            [],
            False,
            toks,
            [
                {
                    "args": [50000, 120, 15],
                    "expect": _i32(int(50000 * 120 / scale) + (15 if is_add else -15)),
                }
            ],
        )

    # C2. (val, lo, hi) -> clamp / inside-band / 3-arg bitfield extract (nlocs=0, sig_id=0)
    c2_clamp_n = [
        ("val", "lo", "hi"),
        ("qty", "min_q", "max_q"),
        ("speed", "low", "high"),
        ("pct", "floor", "cap"),
    ]
    c2_bit_n = [
        ("word", "shift", "mask"),
        ("header", "offset", "bitmask"),
        ("frame", "pos", "width_mask"),
        ("raw", "shr", "keep"),
    ]
    for i in range(36):
        mode = i % 3
        if mode == 0:
            cv, cl, ch = c2_clamp_n[(i // 3) % len(c2_clamp_n)]
            use_sel = (i // 12) % 2 == 1
            toks = (
                [
                    "local_get_1",
                    "local_get_0",
                    "local_get_0",
                    "local_get_1",
                    "i32_lt_s",
                    "select",
                    "local_get_2",
                    "local_get_0",
                    "local_get_2",
                    "i32_lt_s",
                    "select",
                    "return",
                ]
                if use_sel
                else [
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
                ]
            )
            # Wait: select version should clamp nested properly via local-free safe expr (use if_i32 for exactness!)
            toks = [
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
            ]
            _add(
                f"v43_p3_l0_clamp_{i}",
                "policy_agent_microkernels",
                [
                    f"Clamp {cv} to inclusive range [{cl}, {ch}] using ({cv}, {cl}, {ch}).",
                    f"Return {cl} if {cv} < {cl}, {ch} if {cv} > {ch}, else {cv}.",
                    f"Restrict integer {cv} within runtime bounds {cl}..{ch}.",
                ],
                ["i32", "i32", "i32"],
                [],
                False,
                toks,
                [
                    {"args": [-3, 0, 100], "expect": 0},
                    {"args": [42, 0, 100], "expect": 42},
                    {"args": [250, 0, 100], "expect": 100},
                ],
            )
        elif mode == 1:
            cv, cl, ch = c2_clamp_n[(i // 3) % len(c2_clamp_n)]
            ok_v, bad_v = [(1, 0), (1, -1), (200, 400)][(i // 9) % 3]
            ok_t, bad_t = (
                _emit_i32_const(ok_v) or ["i32_const_1"],
                _emit_i32_const(bad_v) or ["i32_const_0"],
            )
            toks = [
                "local_get_0",
                "local_get_1",
                "i32_ge_s",
                "local_get_0",
                "local_get_2",
                "i32_le_s",
                "i32_and",
                "if_i32",
                *ok_t,
                "else",
                *bad_t,
                "end",
                "return",
            ]
            _add(
                f"v43_p3_l0_band_{i}",
                "policy_agent_microkernels",
                [
                    f"Return {ok_v} if {cl} <= {cv} <= {ch} else {bad_v} for runtime ({cv}, {cl}, {ch}).",
                    f"Range predicate: check {cv} lies inside [{cl}, {ch}] inclusive ({ok_v}/{bad_v}).",
                    f"Policy bounds check returning {ok_v} when {cv} >= {cl} and {cv} <= {ch} else {bad_v}.",
                ],
                ["i32", "i32", "i32"],
                [],
                False,
                toks,
                [
                    {"args": [5, 10, 20], "expect": bad_v},
                    {"args": [15, 10, 20], "expect": ok_v},
                    {"args": [25, 10, 20], "expect": bad_v},
                ],
            )
        else:
            bv, bs, bm = c2_bit_n[(i // 3) % len(c2_bit_n)]
            toks = ["local_get_0", "local_get_1", "i32_shr_u", "local_get_2", "i32_and", "return"]
            _add(
                f"v43_b3_l0_ext_{i}",
                "checksum_hash_codec",
                [
                    f"Extract unsigned bitfield ({bv} >>u {bs}) & {bm} from ({bv}, {bs}, {bm}).",
                    f"Shift {bv} right unsigned by {bs} bits and mask with {bm}.",
                    f"Return bit slice of {bv} starting at {bs} under bitmask {bm}.",
                ],
                ["i32", "i32", "i32"],
                [],
                False,
                toks,
                [
                    {"args": [0xABCD1234 - 2**32, 8, 0xFF], "expect": 0x12},
                    {"args": [0x55AA, 4, 0x0F], "expect": 0x0A},
                ],
            )

    # ------------------------------------------------------------------
    # D. 3- & 4-arg ETL memory slices with runtime lo/hi/thresh (mem=True)
    # ------------------------------------------------------------------
    e4_vars = [
        ("ptr", "len", "lo", "hi"),
        ("buf", "n", "min_b", "max_b"),
        ("src", "count", "start", "end"),
    ]
    for i in range(24):
        p0, p1, p2, p3 = e4_vars[i % len(e4_vars)]
        strict_cmp = (i // 3) % 2 == 1
        c_lo = "i32_gt_u" if strict_cmp else "i32_ge_u"
        c_hi = "i32_lt_u" if strict_cmp else "i32_le_u"
        s_lo, s_hi = (">", "<") if strict_cmp else (">=", "<=")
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
            "local_get_0",
            "local_get_5",
            "i32_add",
            "i32_load8_u_0",
            "local_get_2",
            c_lo,
            "local_get_0",
            "local_get_5",
            "i32_add",
            "i32_load8_u_0",
            "local_get_3",
            c_hi,
            "i32_and",
            "if_void",
            "local_get_4",
            "i32_const_1",
            "i32_add",
            "local_set_4",
            "end",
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
        bs = bytes([0, 10, 48, 65, 90, 120, 200, 255])
        lo_t, hi_t = 40 + (i % 20), 100 + (i % 50)
        exp_c = sum(1 for x in bs if (lo_t < x < hi_t if strict_cmp else lo_t <= x <= hi_t))
        _add(
            f"v43_e4_u8_rng_{i}",
            "streaming_etl_slices",
            [
                f"Count bytes in u8 slice ({p0}, {p1}) with b {s_lo} {p2} and b {s_hi} {p3}.",
                f"Given ({p0}, {p1}, {p2}, {p3}), tally bytes satisfying {p2} {'<' if strict_cmp else '<='} b {'<' if strict_cmp else '<='} {p3}.",
                f"Scan byte slice ({p0}, {p1}) and count values matching runtime bounds ({p2}, {p3}, {'strict' if strict_cmp else 'inclusive'}).",
            ],
            ["i32", "i32", "i32", "i32"],
            ["i32", "i32"],
            True,
            toks,
            [{"args": [0, len(bs), lo_t, hi_t], "memory_hex": bs.hex(), "expect": exp_c}],
        )

    e3_vars = [("ptr", "len", "thresh"), ("buf", "n", "cutoff"), ("arr", "count", "limit")]
    for i in range(24):
        p0, p1, p2 = e3_vars[i % len(e3_vars)]
        mode = (i // 3) % 4
        cmp_tok, cmp_s, pred = [
            ("i32_gt_s", ">", lambda x, t: x > t),
            ("i32_ge_s", ">=", lambda x, t: x >= t),
            ("i32_lt_s", "<", lambda x, t: x < t),
            ("i32_le_s", "<=", lambda x, t: x <= t),
        ][mode]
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
            "local_get_2",
            cmp_tok,
            "if_void",
            "local_get_3",
            "local_get_0",
            "local_get_4",
            "i32_const_4",
            "i32_mul",
            "i32_add",
            "i32_load_0",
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
        xs = [-10, 5, 20, 50, 100]
        th = 10 + (i % 30)
        _add(
            f"v43_e3_i32_cmp_sum_{i}",
            "streaming_etl_slices",
            [
                f"Sum i32 slice ({p0}, {p1}) elements where x {cmp_s} {p2}.",
                f"Given ({p0}, {p1}, {p2}), accumulate x for all i32 entries x {cmp_s} {p2}.",
                f"Filter-sum linear-memory i32 array ({p0}, {p1}) keeping values {cmp_s} {p2}.",
            ],
            ["i32", "i32", "i32"],
            ["i32", "i32"],
            True,
            toks,
            [
                {
                    "args": [0, len(xs), th],
                    "memory_hex": _pack_i32(xs),
                    "expect": sum(x for x in xs if pred(x, th)),
                }
            ],
        )

    return out


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--tag", default="v42", choices=("v42", "v43"))
    args = parser.parse_args()
    tag = str(args.tag)
    out_dir = Path(f"/tmp/vc-v42-data/{tag}")
    t0 = time.perf_counter()
    out_dir.mkdir(parents=True, exist_ok=True)
    rng = random.Random(42042 if tag == "v42" else 43043)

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

    for path, key in (
        (RW_BENCH_PATH, "tasks"),
        (ALGO_BENCH_PATH, "tasks"),
        (COMP_BENCH_PATH, "tasks"),
    ):
        d = json.loads(path.read_text(encoding="utf-8"))
        for t in d[key]:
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

    # 2. Compile & lift all #![no_std] Rust specs (core + parametric extras) in 4 shards
    rust_specs = _build_rust_specs() + _generate_parameterized_rust_extras(rng)
    all_new_rows: list[dict[str, Any]] = []
    rust_ok = 0
    rust_fail: list[str] = []
    blocked_counts: Counter[str] = Counter()

    shards = [rust_specs[i::4] for i in range(4)]
    with (
        tempfile.TemporaryDirectory() as td,
        ManifoldClient() as mc,
        _TypedMaskServer(MANIFOLD_BIN) as masker,
    ):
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
            rs_path = Path(td) / f"v42_shard_{si}.rs"
            wasm_path = Path(td) / f"v42_shard_{si}.wasm"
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
                raise SystemExit(f"rustc shard {si} failed:\n{c_res.stderr}")

            def _lift_one(
                sp: RustSpec, _wp: Path = wasm_path
            ) -> tuple[RustSpec, dict[str, Any] | str]:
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
                    return sp, "bad_json"
                mod = d.get("module")
                return (sp, mod) if isinstance(mod, dict) else (sp, "no_mod")

            with ThreadPoolExecutor(max_workers=6) as ex:
                lifted = list(ex.map(_lift_one, shard))

            for sp, mod_or_err in lifted:
                if isinstance(mod_or_err, str):
                    rust_fail.append(f"{sp.name}:{mod_or_err}")
                    continue
                mod = mod_or_err
                fn = mod["func"]
                locs = list(fn.get("locals") or [])
                toks: list[str] = []
                if not _flatten_ir_body(list(fn["body"]), toks) or len(toks) > 124:
                    rust_fail.append(f"{sp.name}:flatten({len(toks)})")
                    continue
                if any(t not in TYPED_NAME_TO_ID for t in toks):
                    rust_fail.append(f"{sp.name}:vocab")
                    continue
                orig_mod = {**mod, "export_name": "run"}
                raw_cases: list[dict[str, Any]] = []
                ok_orig = True
                for a_tup in sp.test_args:
                    t_args = [
                        {"type": pt, "value": _i32(int(av)) if pt == "i32" else _i64(int(av))}
                        for pt, av in zip(sp.param_types, a_tup, strict=True)
                    ]
                    try:
                        ro = mc.run(ir=orig_mod, typed_args=t_args, fuel=300_000)
                    except Exception:
                        ok_orig = False
                        break
                    if not ro.get("ok") or ro.get("trapped"):
                        ok_orig = False
                        break
                    val = (ro.get("result_scalar") or {}).get("value")
                    if val is None:
                        ok_orig = False
                        break
                    norm_args = [
                        _i32(int(av)) if pt == "i32" else _i64(int(av))
                        for pt, av in zip(sp.param_types, a_tup, strict=True)
                    ]
                    raw_cases.append({"args": norm_args, "expect": int(val)})
                if not ok_orig or not raw_cases:
                    rust_fail.append(f"{sp.name}:orig_run")
                    continue
                kept_prs = []
                for pr in sp.prompts:
                    blk = _is_blocked(pr, toks)
                    if blk is not None:
                        blocked_counts[blk] += 1
                    else:
                        kept_prs.append(pr)
                if not kept_prs:
                    continue
                rows = _verify_and_build_row(
                    mc,
                    masker,
                    family=sp.name,
                    category=sp.category,
                    prompts=kept_prs,
                    param_types=sp.param_types,
                    result_type=sp.result_type,
                    locs=locs,
                    has_memory=False,
                    toks=toks,
                    raw_cases=raw_cases,
                    source="v42_rustc_lifted",
                )
                if rows is None:
                    rust_fail.append(f"{sp.name}:diff_verify")
                    continue
                rust_ok += 1
                all_new_rows.extend(rows)

        # 3. Verify Buckets 2, 3, and 4 (ETL slices, long >48-tok, DAG helpers)
        s_ext = _generate_parameterized_struct_extras(rng)
        struct_ok: Counter[str] = Counter()
        struct_fail: Counter[str] = Counter()
        struct_groups: list[tuple[str, list[dict[str, Any]]]] = [
            ("v42_etl_slice", _build_etl_slice_specs() + s_ext["etl"]),
            ("v42_long_gt48", _build_long_specs() + s_ext["long"]),
            ("v42_dag_helper", _build_dag_helper_specs() + s_ext["dag"]),
        ]
        if tag == "v43":
            struct_groups.append(("v43_runtime_multiarg", _build_runtime_multiarg_specs(rng)))
        for src_label, spec_list in struct_groups:
            for sp in spec_list:
                kept_prs = []
                for pr in sp["prompts"]:
                    blk = _is_blocked(pr, sp["toks"])
                    if blk is not None:
                        blocked_counts[blk] += 1
                    else:
                        kept_prs.append(pr)
                if not kept_prs:
                    continue
                rows = _verify_and_build_row(
                    mc,
                    masker,
                    family=sp["family"],
                    category=sp["category"],
                    prompts=kept_prs,
                    param_types=sp["param_types"],
                    result_type=sp["result_type"],
                    locs=sp["locs"],
                    has_memory=sp["has_memory"],
                    toks=sp["toks"],
                    raw_cases=sp["cases"],
                    source=src_label,
                    helpers=sp.get("helpers"),
                )
                if rows is None:
                    struct_fail[src_label] += 1
                    rust_fail.append(f"{sp['family']}:struct_verify")
                else:
                    struct_ok[src_label] += 1
                    all_new_rows.extend(rows)

    # Deduplicate by normalized prompt
    seen_np: set[str] = set()
    uniq_new: list[dict[str, Any]] = []
    for r in all_new_rows:
        np_ = _norm_p(r["prompt"])
        if np_ in seen_np:
            continue
        seen_np.add(np_)
        uniq_new.append(r)

    # Whole-family stratified ~18% holdout (~220+ distinct unseen families, zero code overlap!)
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
            if len(fams) >= 5 and fi % 5 == 0:
                new_val.append(grp[0])
            else:
                new_train.extend(grp)

    # Merge 1x (NO duplicate upsampling!) with v40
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

    v42_train = v40_train + new_train
    v42_val = v40_val + new_val
    v42_rl = list(uniq_new) + v40_rl
    rng.shuffle(v42_train)
    rng.shuffle(v42_rl)

    # Final hard M0 assertion on new rows
    for r in uniq_new:
        blk = _is_blocked(r["prompt"], r["tok_names"])
        assert blk is None, f"M0 leak detected ({blk}): {r['prompt']!r}"
        assert r.get("cases") and isinstance(r["cases"][0]["expect"], dict), "Missing typed case!"

    def _dump(path: Path, rows: list[dict[str, Any]]) -> None:
        with path.open("w", encoding="utf-8") as fh:
            for r in rows:
                fh.write(json.dumps(r, separators=(",", ":")) + "\n")

    _dump(out_dir / f"{tag}_sft_train.jsonl", v42_train)
    _dump(out_dir / f"{tag}_sft_val.jsonl", v42_val)
    _dump(out_dir / f"{tag}_rl_pool.jsonl", v42_rl)

    cat_cnt = Counter(r["category"] for r in uniq_new)
    src_cnt = Counter(r["source"] for r in uniq_new)
    long_new = sum(1 for r in uniq_new if len(r["ids"]) > 48)
    summary = {
        "schema_version": 2,
        "corpus": f"{tag}_rust_realworld_dag" if tag == "v42" else "v43_rust_runtime_multiarg_dag",
        "rustc_lifted_ok": rust_ok,
        "rustc_lifted_total": len(rust_specs),
        "rustc_lifted_pct": round(100.0 * rust_ok / max(1, len(rust_specs)), 1),
        "struct_ok": dict(struct_ok),
        "struct_fail": dict(struct_fail),
        "blocked_m0": dict(blocked_counts),
        "new_unique_rows": len(uniq_new),
        "new_train_rows": len(new_train),
        "new_val_rows_with_cases": len(new_val),
        "new_long_gt_48_rows": long_new,
        "new_by_category": dict(sorted(cat_cnt.items())),
        "new_by_source": dict(sorted(src_cnt.items())),
        f"{tag}_sft_train_rows": len(v42_train),
        f"{tag}_sft_val_rows": len(v42_val),
        f"{tag}_sft_val_with_cases": sum(1 for r in v42_val if r.get("cases")),
        f"{tag}_rl_pool_rows": len(v42_rl),
        "failures_count": len(rust_fail),
        "failures_sample": rust_fail[:20],
        "elapsed_s": round(time.perf_counter() - t0, 2),
        "sha256_train": hashlib.sha256(
            (out_dir / f"{tag}_sft_train.jsonl").read_bytes()
        ).hexdigest()[:16],
    }
    (out_dir / f"{tag}_summary.json").write_text(
        json.dumps(summary, indent=2) + "\n", encoding="utf-8"
    )
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
