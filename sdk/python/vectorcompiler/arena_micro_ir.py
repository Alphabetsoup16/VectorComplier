"""Phase 5A: Arena-backed mutable slice, typed record/struct, and `Result<i32, i32>` Micro-IR.

Lowers directly to native `vc_ir` v2 using disjoint linear memory guarded by `0xA5` canaries
aligned to `ARENA_BASE_ADDR = 4096` (`crates/vc-ir/src/limits.rs`, zero Rust/SDK edits):
  - `[0..64)`: `0xA5` guard band
  - `[64..4032)`: strictly read-only input slice (`IN_BASE = 64`)
  - `[4032..4096)`: `0xA5` guard band
  - `[4096..8192)`: output arena (`ARENA_BASE_ADDR = 4096`: dynamic slice, struct record, or `Result`)
  - `[8192..8256)`: `0xA5` guard band

Supported `output_mode` values:
  - `"scalar"`: read-only scalar return (`i32` or `f32`)
  - `"slice"`: `out.append(expr)` writes up to `MAX_OUT_ELEMS = 256` elements; returns `out_len` (`i32`)
  - `"record"`: `return (f0, f1, ...)` writes `2..6` typed 32-bit fields; returns field count `k` (`i32`)
  - `"result_i32"`: `return ok(val)` / `return err(code)` writes `[tag, payload]`; returns `tag` (`0=Ok, 1=Err`)
"""

from __future__ import annotations

import ast
import hashlib
import json
import math
import re
import struct
from dataclasses import dataclass
from typing import Any


def _f32_round(x: float) -> float:
    """Round a Python float to IEEE-754 binary32 precision matching Wasmtime f32 stages."""
    fx = float(x)
    if math.isnan(fx):
        return math.nan
    if math.isinf(fx):
        return fx
    try:
        return float(struct.unpack("<f", struct.pack("<f", fx))[0])
    except OverflowError:
        return math.copysign(math.inf, fx)


def _i32(x: int) -> int:
    v = int(x) & 0xFFFFFFFF
    return v - 0x100000000 if v & 0x80000000 else v


def _wrap_elem(x: int | float, et: str) -> int | float:
    if et == "f32":
        return _f32_round(float(x))
    return _i32(int(x))


def _lg(idx: int) -> dict[str, Any]:
    return {"op": "local_get", "index": idx}


def _ls(idx: int) -> dict[str, Any]:
    return {"op": "local_set", "index": idx}


def _load_instr(et: str) -> dict[str, Any]:
    return {
        "op": "f32_load" if et == "f32" else ("i32_load8_u" if et == "u8" else "i32_load"),
        "offset": 0,
    }


def _store_instr(et: str) -> dict[str, Any]:
    return {
        "op": "f32_store" if et == "f32" else ("i32_store8" if et == "u8" else "i32_store"),
        "offset": 0,
    }


def elem_stride(elem_type: str) -> int:
    return 1 if elem_type == "u8" else 4


def encode_slice_bytes(vals: list[int | float], elem_type: str) -> bytes:
    if elem_type == "u8":
        return bytes(int(v) & 0xFF for v in vals)
    if elem_type == "f32":
        return b"".join(struct.pack("<f", _f32_round(float(v))) for v in vals)
    return b"".join(struct.pack("<i", _i32(int(v))) for v in vals)


IN_BASE = 64
ARENA_BASE_ADDR = 4096
TOTAL_ARENA_MEM_BYTES = 8256
IN2_BASE = 8256
SCRATCH_BASE = 12288
EXTENDED_ARENA_MEM_BYTES = 16448
CANARY_BYTE = 0xA5
MAX_OUT_ELEMS = 256
MAX_SCRATCH_ELEMS = 256
MAX_INNER_STEPS = 256
MAX_RECORD_FIELDS = 6
MAX_VARS = 20
MAX_PASSES = 6
MAX_IF_DEPTH = 6
MAX_AST_NODES = 384

_INT32_MIN = -2147483648
_INT32_MAX = 2147483647
_OUTPUT_MODES = frozenset({"scalar", "slice", "record", "result_i32"})

Expr = int | float | str | list[Any]
Stmt = dict[str, Any]


@dataclass(frozen=True)
class ArenaGuard:
    cond: Expr
    ret_expr: (
        Expr  # scalar expr, or ["ok", v]/["err", c] for result_i32, or ["tuple", ...] for record
    )


@dataclass(frozen=True)
class ArenaPass:
    start: int
    end_offset: int
    body: tuple[Stmt, ...]
    post: tuple[Stmt, ...] = ()
    kind: str = "for"  # "for" | "while"
    while_cond: Expr | None = None
    max_steps: int = 1024
    bound_expr: Expr | None = None
    start_expr: Expr | None = None


@dataclass(frozen=True)
class ArenaMicroIRSpec:
    elem_type: str  # "i32" | "u8" | "f32"
    output_mode: str  # "scalar" | "slice" | "record" | "result_i32"
    ret_type: str  # "i32" | "f32" (always "i32" for slice/record/result_i32)
    n_scalars: int  # 0 or 1
    out_elem_type: str  # "i32" | "u8" | "f32" (used when output_mode == "slice")
    record_types: tuple[str, ...]  # tuple of "i32"|"f32" (used when output_mode == "record")
    early_returns: tuple[ArenaGuard, ...]
    vars: tuple[tuple[str, str, Expr], ...]
    passes: tuple[ArenaPass, ...]
    return_expr: Expr
    post_returns: tuple[ArenaGuard, ...] = ()
    has_second_input: bool = False
    b_elem_type: str = ""
    scratch_len: int = 0
    scratch_elem_type: str = "i32"
    pre_stmts: tuple[Stmt, ...] = ()

    def to_dict(self) -> dict[str, Any]:
        out: dict[str, Any] = {
            "elem_type": self.elem_type,
            "output_mode": self.output_mode,
            "ret_type": self.ret_type,
            "n_scalars": self.n_scalars,
            "out_elem_type": self.out_elem_type,
            "record_types": list(self.record_types),
            "has_second_input": self.has_second_input,
            "b_elem_type": self.b_elem_type,
            "scratch_len": self.scratch_len,
            "scratch_elem_type": self.scratch_elem_type,
            "guards": [[g.cond, g.ret_expr] for g in self.early_returns],
            "vars": [[n, t, e] for n, t, e in self.vars],
            "passes": [
                {
                    "start": p.start,
                    "end": p.end_offset,
                    "kind": p.kind,
                    "while_cond": p.while_cond,
                    "max_steps": p.max_steps,
                    "start_expr": p.start_expr,
                    "bound_expr": p.bound_expr,
                    "body": list(p.body),
                    "post": list(p.post),
                }
                for p in self.passes
            ],
            "post_guards": [[g.cond, g.ret_expr] for g in self.post_returns],
            "return": self.return_expr,
        }
        if self.pre_stmts:
            out["pre_stmts"] = list(self.pre_stmts)
        return out


_PY_UNSAFE = (
    ast.Import,
    ast.ImportFrom,
    ast.ClassDef,
    ast.Try,
    ast.With,
    ast.AsyncWith,
    ast.AsyncFunctionDef,
    ast.AsyncFor,
    ast.Global,
    ast.Nonlocal,
    ast.Delete,
    ast.Lambda,
    ast.ListComp,
    ast.DictComp,
    ast.SetComp,
    ast.GeneratorExp,
)
_BIN_MAP: dict[type[ast.operator], str] = {
    ast.Add: "add",
    ast.Sub: "sub",
    ast.Mult: "mul",
    ast.Div: "div",
    ast.FloorDiv: "div",
    ast.Mod: "rem",
    ast.BitAnd: "and",
    ast.BitOr: "or",
    ast.BitXor: "xor",
    ast.LShift: "shl",
    ast.RShift: "shr_s",
}
_CMP_MAP: dict[type[ast.cmpop], str] = {
    ast.Eq: "eq",
    ast.NotEq: "ne",
    ast.Lt: "lt",
    ast.LtE: "le",
    ast.Gt: "gt",
    ast.GtE: "ge",
}
_UNARY_OPS = frozenset({"neg", "abs", "lnot", "to_f32", "to_i32", "sqrt"})
_ARITH_BIN = frozenset({"add", "sub", "mul", "div", "rem", "min", "max"})
_BIT_BIN = frozenset({"and", "or", "xor", "shl", "shr_s", "shr_u", "rotl", "rotr"})
_CMP_BIN = frozenset({"eq", "ne", "lt", "le", "gt", "ge"})
_LOGIC_BIN = frozenset({"land", "lor"})


def _is_int(v: Any) -> bool:
    return isinstance(v, int) and not isinstance(v, bool)


def _count_nodes_e(e: Any) -> int:
    if isinstance(e, list):
        return 1 + sum(_count_nodes_e(x) for x in e[1:])
    return 1


def _count_nodes_s(stmts: tuple[Stmt, ...] | list[Stmt]) -> int:
    tot = 0
    for s in stmts:
        tot += 1
        op = s.get("op")
        if op in ("set", "emit"):
            tot += _count_nodes_e(s.get("expr"))
        elif op == "buf_set":
            tot += _count_nodes_e(s.get("index")) + _count_nodes_e(s.get("expr"))
        elif op == "for_inner":
            tot += _count_nodes_e(s.get("start")) + _count_nodes_e(s.get("end"))
            tot += _count_nodes_s(s.get("body", []))
        elif op == "while_inner":
            tot += _count_nodes_e(s.get("cond"))
            tot += _count_nodes_s(s.get("body", []))
        elif op == "if":
            tot += _count_nodes_e(s.get("cond"))
            tot += _count_nodes_s(s.get("then", []))
            tot += _count_nodes_s(s.get("else", []))
        elif op == "ret":
            rv = s.get("expr")
            if isinstance(rv, list) and rv and rv[0] in ("ok", "err") and len(rv) == 2:
                tot += 1 + _count_nodes_e(rv[1])
            elif isinstance(rv, list) and rv and rv[0] == "tuple":
                tot += 1 + sum(_count_nodes_e(x) for x in rv[1:])
            else:
                tot += _count_nodes_e(rv)
        elif op in ("break", "continue"):
            pass
    return tot


def _effective_b_elem_type(spec: ArenaMicroIRSpec) -> str:
    return spec.b_elem_type if spec.b_elem_type else spec.elem_type


def _guard_nonempty(g: ArenaGuard) -> bool:
    c = g.cond
    if not isinstance(c, list) or len(c) != 3:
        return False
    op, a, b = c[0], c[1], c[2]
    if a == "n" and _is_int(b):
        return bool((op == "eq" and b == 0) or (op == "le" and b >= 0) or (op == "lt" and b >= 1))
    return False


def validate_arena_micro_ir(spec: ArenaMicroIRSpec) -> tuple[bool, str]:
    if spec.elem_type not in ("i32", "u8", "f32"):
        return False, f"bad_elem_type:{spec.elem_type}"
    b_et = spec.b_elem_type or spec.elem_type
    if b_et not in ("i32", "u8", "f32"):
        return False, f"bad_b_elem_type:{b_et}"
    if spec.output_mode not in _OUTPUT_MODES:
        return False, f"bad_output_mode:{spec.output_mode}"
    if spec.out_elem_type not in ("i32", "u8", "f32"):
        return False, f"bad_out_elem_type:{spec.out_elem_type}"
    if spec.scratch_len < 0 or spec.scratch_len > MAX_SCRATCH_ELEMS:
        return False, f"bad_scratch_len:{spec.scratch_len}"
    if spec.scratch_elem_type not in ("i32", "u8", "f32"):
        return False, f"bad_scratch_elem_type:{spec.scratch_elem_type}"
    if spec.output_mode != "scalar" and spec.ret_type != "i32":
        return False, "arena_mode_requires_i32_ret"
    if spec.output_mode == "record" and not (2 <= len(spec.record_types) <= MAX_RECORD_FIELDS):
        return False, f"bad_record_field_count:{len(spec.record_types)}"
    if spec.n_scalars not in (0, 1):
        return False, "bad_n_scalars"
    if not (1 <= len(spec.passes) <= MAX_PASSES):
        return False, f"bad_pass_count:{len(spec.passes)}"
    if len(spec.vars) > MAX_VARS:
        return False, f"too_many_vars:{len(spec.vars)}"

    sc_t = "f32" if spec.elem_type == "f32" else "i32"
    b_sc_t = "f32" if b_et == "f32" else "i32"
    buf_sc_t = "f32" if spec.scratch_elem_type == "f32" else "i32"
    nonempty = any(_guard_nonempty(g) for g in spec.early_returns)
    tot = sum(_count_nodes_e(g.cond) + _count_nodes_e(g.ret_expr) for g in spec.early_returns)
    tot += sum(1 + _count_nodes_e(e) for _, _, e in spec.vars)
    tot += _count_nodes_s(spec.pre_stmts)
    tot += sum(
        1
        + (0 if p.while_cond is None else _count_nodes_e(p.while_cond))
        + (0 if p.start_expr is None else _count_nodes_e(p.start_expr))
        + (0 if p.bound_expr is None else _count_nodes_e(p.bound_expr))
        + _count_nodes_s(p.body)
        + _count_nodes_s(p.post)
        for p in spec.passes
    )
    tot += sum(_count_nodes_e(g.cond) + _count_nodes_e(g.ret_expr) for g in spec.post_returns)
    tot += _count_nodes_e(spec.return_expr)
    if tot > MAX_AST_NODES:
        return False, f"ast_too_large:{tot}>{MAX_AST_NODES}"

    def _chk_e(
        e: Any, env: dict[str, str], *, in_loop: bool, start: int, end_off: int, allow_a0: bool
    ) -> tuple[str | None, str]:
        if isinstance(e, bool):
            return None, "bool_disallowed"
        if isinstance(e, int):
            return ("i32", "ok") if _INT32_MIN <= e <= _INT32_MAX else (None, "int_overflow")
        if isinstance(e, float):
            return ("f32", "ok") if math.isfinite(e) else (None, "nonfinite_float")
        if isinstance(e, str):
            if e == "n":
                return "i32", "ok"
            if e == "m":
                if spec.has_second_input:
                    return "i32", "ok"
                if "m" in env:
                    return env["m"], "ok"
                return None, "m_without_second_input"
            if e == "i":
                return ("i32", "ok") if in_loop else (None, "i_outside_loop")
            if e == "s0":
                return (sc_t, "ok") if spec.n_scalars == 1 else (None, "s0_without_scalar")
            if e == "a[0]":
                return (sc_t, "ok") if allow_a0 else (None, "a0_requires_nonempty_guard")
            if e == "a[i]":
                return (sc_t, "ok") if in_loop else (None, "ai_outside_loop")
            if e == "a[i-1]":
                return (sc_t, "ok") if (in_loop and start >= 1) else (None, "a_i_minus_1_oob")
            if e == "a[i+1]":
                return (sc_t, "ok") if (in_loop and end_off <= -1) else (None, "a_i_plus_1_oob")
            if e in env:
                return env[e], "ok"
            return None, f"undef_var:{e}"
        if not isinstance(e, list) or not e or not isinstance(e[0], str):
            return None, "bad_expr"
        op = e[0]
        if op == "at" and len(e) == 2:
            ti, er = _chk_e(
                e[1], env, in_loop=in_loop, start=start, end_off=end_off, allow_a0=allow_a0
            )
            return (sc_t, "ok") if ti == "i32" else (None, er if ti is None else "at_idx_not_i32")
        if op == "at_b" and len(e) == 2:
            if not spec.has_second_input:
                return None, "at_b_without_second_input"
            ti, er = _chk_e(
                e[1], env, in_loop=in_loop, start=start, end_off=end_off, allow_a0=allow_a0
            )
            return (
                (b_sc_t, "ok") if ti == "i32" else (None, er if ti is None else "at_b_idx_not_i32")
            )
        if op == "buf_get" and len(e) == 2:
            if spec.scratch_len <= 0:
                return None, "buf_get_without_scratch"
            ti, er = _chk_e(
                e[1], env, in_loop=in_loop, start=start, end_off=end_off, allow_a0=allow_a0
            )
            return (
                (buf_sc_t, "ok")
                if ti == "i32"
                else (None, er if ti is None else "buf_get_idx_not_i32")
            )
        if op in _UNARY_OPS and len(e) == 2:
            t1, er = _chk_e(
                e[1], env, in_loop=in_loop, start=start, end_off=end_off, allow_a0=allow_a0
            )
            if t1 is None:
                return None, er
            if op == "lnot":
                return ("i32", "ok") if t1 == "i32" else (None, "lnot_requires_i32")
            if op == "to_f32":
                return ("f32", "ok") if t1 == "i32" else (None, "to_f32_requires_i32")
            if op == "to_i32":
                return ("i32", "ok") if t1 == "f32" else (None, "to_i32_requires_f32")
            if op == "sqrt":
                return ("f32", "ok") if t1 == "f32" else (None, "sqrt_requires_f32")
            return t1, "ok"
        if op in (_ARITH_BIN | _BIT_BIN | _CMP_BIN | _LOGIC_BIN) and len(e) == 3:
            t1, er1 = _chk_e(
                e[1], env, in_loop=in_loop, start=start, end_off=end_off, allow_a0=allow_a0
            )
            t2, er2 = _chk_e(
                e[2], env, in_loop=in_loop, start=start, end_off=end_off, allow_a0=allow_a0
            )
            if t1 is None:
                return None, er1
            if t2 is None:
                return None, er2
            if t1 != t2:
                return None, f"type_mismatch:{op}:{t1}!={t2}"
            if op in (_BIT_BIN | _LOGIC_BIN) and t1 != "i32":
                return None, f"i32_only:{op}"
            if op == "rem" and t1 == "f32":
                return None, "rem_on_f32"
            return ("i32", "ok") if op in _CMP_BIN else (t1, "ok")
        if op == "select" and len(e) == 4:
            tc, erc = _chk_e(
                e[1], env, in_loop=in_loop, start=start, end_off=end_off, allow_a0=allow_a0
            )
            tt, ert = _chk_e(
                e[2], env, in_loop=in_loop, start=start, end_off=end_off, allow_a0=allow_a0
            )
            tf, erf = _chk_e(
                e[3], env, in_loop=in_loop, start=start, end_off=end_off, allow_a0=allow_a0
            )
            if tc != "i32":
                return None, erc if tc is None else "select_cond_not_i32"
            if tt is None or tf is None:
                return None, ert if tt is None else erf
            return (tt, "ok") if tt == tf else (None, "select_mismatch")
        return None, f"unknown_op:{op}"

    def _chk_ret_val(
        rv: Any, env: dict[str, str], *, in_loop: bool = False, start: int = 0, end_off: int = 0
    ) -> tuple[bool, str]:
        if spec.output_mode == "result_i32":
            if not isinstance(rv, list) or len(rv) != 2 or rv[0] not in ("ok", "err"):
                return False, "result_requires_ok_or_err"
            tv, er = _chk_e(
                rv[1], env, in_loop=in_loop, start=start, end_off=end_off, allow_a0=nonempty
            )
            return (tv == "i32"), (er if tv is None else "result_payload_must_be_i32")
        if spec.output_mode == "record":
            if (
                not isinstance(rv, list)
                or len(rv) != 1 + len(spec.record_types)
                or rv[0] != "tuple"
            ):
                return False, "record_requires_tuple_match"
            for idx, want_t in enumerate(spec.record_types):
                tv, er = _chk_e(
                    rv[1 + idx],
                    env,
                    in_loop=in_loop,
                    start=start,
                    end_off=end_off,
                    allow_a0=nonempty,
                )
                if tv != want_t:
                    return False, f"record_field_{idx}:{er if tv is None else f'{tv}!={want_t}'}"
            return True, "ok"
        if spec.output_mode == "slice":
            tv, er = _chk_e(
                rv, env, in_loop=in_loop, start=start, end_off=end_off, allow_a0=nonempty
            )
            return (tv == "i32"), (er if tv is None else "slice_ret_must_be_i32")
        tv, er = _chk_e(rv, env, in_loop=in_loop, start=start, end_off=end_off, allow_a0=nonempty)
        return (tv == spec.ret_type), (er if tv is None else f"ret_mismatch:{tv}!={spec.ret_type}")

    for g in spec.early_returns:
        tc, erc = _chk_e(g.cond, {}, in_loop=False, start=0, end_off=0, allow_a0=False)
        if tc != "i32":
            return False, f"guard_cond:{erc}"
        ok_r, err_r = _chk_ret_val(g.ret_expr, {})
        if not ok_r:
            return False, f"guard_ret:{err_r}"

    reserved = {"i", "n", "s0", "out"}
    if spec.has_second_input:
        reserved.add("m")
    env: dict[str, str] = {}
    for nm, vt, init_e in spec.vars:
        if vt not in ("i32", "f32") or nm in env or nm in reserved:
            return False, f"bad_var:{nm}"
        ti, eri = _chk_e(init_e, env, in_loop=False, start=0, end_off=0, allow_a0=nonempty)
        if ti != vt:
            return False, f"var_init:{nm}:{eri if ti is None else f'{ti}!={vt}'}"
        env[nm] = vt

    want_out_t = "f32" if spec.out_elem_type == "f32" else "i32"

    def _chk_stmts(
        stmts: tuple[Stmt, ...] | list[Stmt],
        *,
        depth: int,
        in_loop: bool,
        in_inner: bool,
        cur_env: dict[str, str],
        start: int,
        end_off: int,
    ) -> tuple[bool, str]:
        for s in stmts:
            op = s.get("op")
            if op == "set":
                vn = s.get("var")
                if not isinstance(vn, str) or vn not in cur_env:
                    return False, f"set_undef:{vn}"
                te, er = _chk_e(
                    s.get("expr"),
                    cur_env,
                    in_loop=in_loop,
                    start=start,
                    end_off=end_off,
                    allow_a0=nonempty,
                )
                if te != cur_env[vn]:
                    return False, f"set_type:{vn}:{er if te is None else f'{te}!={cur_env[vn]}'}"
            elif op == "buf_set":
                if spec.scratch_len <= 0:
                    return False, "buf_set_without_scratch"
                ti, eri = _chk_e(
                    s.get("index"),
                    cur_env,
                    in_loop=in_loop,
                    start=start,
                    end_off=end_off,
                    allow_a0=nonempty,
                )
                if ti != "i32":
                    return False, f"buf_set_idx:{eri if ti is None else 'not_i32'}"
                te, er = _chk_e(
                    s.get("expr"),
                    cur_env,
                    in_loop=in_loop,
                    start=start,
                    end_off=end_off,
                    allow_a0=nonempty,
                )
                if te != buf_sc_t:
                    return False, f"buf_set_type:{er if te is None else f'{te}!={buf_sc_t}'}"
            elif op == "emit":
                if spec.output_mode != "slice":
                    return False, "emit_requires_slice_mode"
                te, er = _chk_e(
                    s.get("expr"),
                    cur_env,
                    in_loop=in_loop,
                    start=start,
                    end_off=end_off,
                    allow_a0=nonempty,
                )
                if te != want_out_t:
                    return False, f"emit_type:{er if te is None else f'{te}!={want_out_t}'}"
            elif op == "if":
                if depth >= MAX_IF_DEPTH:
                    return False, f"if_depth:{depth + 1}"
                tc, erc = _chk_e(
                    s.get("cond"),
                    cur_env,
                    in_loop=in_loop,
                    start=start,
                    end_off=end_off,
                    allow_a0=nonempty,
                )
                if tc != "i32":
                    return False, f"if_cond:{erc}"
                ok_t, er_t = _chk_stmts(
                    s.get("then", []),
                    depth=depth + 1,
                    in_loop=in_loop,
                    in_inner=in_inner,
                    cur_env=cur_env,
                    start=start,
                    end_off=end_off,
                )
                if not ok_t:
                    return False, er_t
                ok_e, er_e = _chk_stmts(
                    s.get("else", []),
                    depth=depth + 1,
                    in_loop=in_loop,
                    in_inner=in_inner,
                    cur_env=cur_env,
                    start=start,
                    end_off=end_off,
                )
                if not ok_e:
                    return False, er_e
            elif op == "for_inner":
                if not in_loop:
                    return False, "inner_loop_outside_pass"
                if in_inner:
                    return False, "loop_nesting_too_deep"
                vn = s.get("var")
                if not isinstance(vn, str) or not vn or vn in ("i", "n", "m", "s0", "out"):
                    return False, f"bad_inner_var:{vn}"
                if vn in cur_env and cur_env[vn] != "i32":
                    return False, f"inner_var_not_i32:{vn}"
                ms = s.get("max_steps", MAX_INNER_STEPS)
                if not _is_int(ms) or not (1 <= ms <= MAX_INNER_STEPS):
                    return False, "bad_inner_max_steps"
                ts, ers = _chk_e(
                    s.get("start"),
                    cur_env,
                    in_loop=in_loop,
                    start=start,
                    end_off=end_off,
                    allow_a0=nonempty,
                )
                if ts != "i32":
                    return False, f"for_inner_start:{ers if ts is None else 'not_i32'}"
                te_b, ere = _chk_e(
                    s.get("end"),
                    cur_env,
                    in_loop=in_loop,
                    start=start,
                    end_off=end_off,
                    allow_a0=nonempty,
                )
                if te_b != "i32":
                    return False, f"for_inner_end:{ere if te_b is None else 'not_i32'}"
                inner_env = {**cur_env, vn: "i32"}
                ok_ib, er_ib = _chk_stmts(
                    s.get("body", []),
                    depth=0,
                    in_loop=True,
                    in_inner=True,
                    cur_env=inner_env,
                    start=start,
                    end_off=end_off,
                )
                if not ok_ib:
                    return False, er_ib
            elif op == "while_inner":
                if not in_loop:
                    return False, "inner_loop_outside_pass"
                if in_inner:
                    return False, "loop_nesting_too_deep"
                ms = s.get("max_steps", MAX_INNER_STEPS)
                if not _is_int(ms) or not (1 <= ms <= MAX_INNER_STEPS):
                    return False, "bad_inner_max_steps"
                tc, erc = _chk_e(
                    s.get("cond"),
                    cur_env,
                    in_loop=in_loop,
                    start=start,
                    end_off=end_off,
                    allow_a0=nonempty,
                )
                if tc != "i32":
                    return False, f"while_inner_cond:{erc if tc is None else 'not_i32'}"
                ok_ib, er_ib = _chk_stmts(
                    s.get("body", []),
                    depth=0,
                    in_loop=True,
                    in_inner=True,
                    cur_env=cur_env,
                    start=start,
                    end_off=end_off,
                )
                if not ok_ib:
                    return False, er_ib
            elif op == "ret":
                ok_rv, er_rv = _chk_ret_val(
                    s.get("expr"), cur_env, in_loop=in_loop, start=start, end_off=end_off
                )
                if not ok_rv:
                    return False, f"inloop_ret:{er_rv}"
            elif op in ("break", "continue"):
                if not in_loop:
                    return False, f"{op}_outside_loop"
            else:
                return False, f"bad_stmt:{op}"
        return True, "ok"

    ok_pre, er_pre = _chk_stmts(
        spec.pre_stmts,
        depth=0,
        in_loop=False,
        in_inner=False,
        cur_env=env,
        start=0,
        end_off=0,
    )
    if not ok_pre:
        return False, er_pre

    for p in spec.passes:
        if p.kind == "while":
            if p.while_cond is None or not (1 <= p.max_steps <= 4096):
                return False, "bad_while_pass"
            twc, erwc = _chk_e(
                p.while_cond, env, in_loop=False, start=0, end_off=0, allow_a0=nonempty
            )
            if twc != "i32":
                return False, f"while_cond:{erwc if twc is None else 'not_i32'}"
            ok_b, er_b = _chk_stmts(
                p.body,
                depth=0,
                in_loop=True,
                in_inner=False,
                cur_env=env,
                start=0,
                end_off=0,
            )
            if not ok_b:
                return False, er_b
        elif p.kind == "for":
            if p.start_expr is not None:
                tse, erse = _chk_e(
                    p.start_expr, env, in_loop=False, start=0, end_off=0, allow_a0=nonempty
                )
                if tse != "i32":
                    return False, f"pass_start_expr:{erse if tse is None else 'not_i32'}"
            elif p.start not in (0, 1):
                return False, "bad_pass_bounds"
            if p.bound_expr is not None:
                tbe, erbe = _chk_e(
                    p.bound_expr, env, in_loop=False, start=0, end_off=0, allow_a0=nonempty
                )
                if tbe != "i32":
                    return False, f"pass_bound_expr:{erbe if tbe is None else 'not_i32'}"
            elif p.end_offset not in (0, -1):
                return False, "bad_pass_bounds"
            eff_start = (
                p.start_expr
                if isinstance(p.start_expr, int) and not isinstance(p.start_expr, bool)
                else (0 if p.start_expr is not None else p.start)
            )
            bound_is_n = p.bound_expr is None or p.bound_expr == "n"
            eff_end_off = 0 if p.bound_expr is not None else p.end_offset
            ok_b, er_b = _chk_stmts(
                p.body,
                depth=0,
                in_loop=True,
                in_inner=False,
                cur_env=env,
                start=eff_start if bound_is_n else 0,
                end_off=eff_end_off,
            )
            if not ok_b:
                return False, er_b
        else:
            return False, f"bad_pass_kind:{p.kind}"
        ok_p, er_p = _chk_stmts(
            p.post, depth=0, in_loop=False, in_inner=False, cur_env=env, start=0, end_off=0
        )
        if not ok_p:
            return False, er_p

    for g in spec.post_returns:
        tc, erc = _chk_e(g.cond, env, in_loop=False, start=0, end_off=0, allow_a0=nonempty)
        if tc != "i32":
            return False, f"post_guard_cond:{erc}"
        ok_r, err_r = _chk_ret_val(g.ret_expr, env)
        if not ok_r:
            return False, f"post_guard_ret:{err_r}"

    return _chk_ret_val(spec.return_expr, env)


def _infer_t(
    e: Expr,
    vtypes: dict[str, str],
    sc_t: str,
    b_sc_t: str = "i32",
    buf_sc_t: str = "i32",
) -> str:
    if isinstance(e, float):
        return "f32"
    if isinstance(e, int):
        return "i32"
    if isinstance(e, str):
        if e in ("i", "n"):
            return "i32"
        if e == "m":
            return vtypes.get("m", "i32")
        if e in ("s0", "a[i]", "a[i-1]", "a[i+1]", "a[0]"):
            return sc_t
        return vtypes[e]
    op = e[0]
    if op == "at":
        return sc_t
    if op == "at_b":
        return b_sc_t
    if op == "buf_get":
        return buf_sc_t
    if op in (_CMP_BIN | _LOGIC_BIN | _BIT_BIN) or op in ("lnot", "to_i32"):
        return "i32"
    if op in ("to_f32", "sqrt"):
        return "f32"
    if op == "select":
        return _infer_t(e[2], vtypes, sc_t, b_sc_t, buf_sc_t)
    return _infer_t(e[1], vtypes, sc_t, b_sc_t, buf_sc_t)


def eval_arena_micro_ir_exact(
    spec: ArenaMicroIRSpec,
    arr: list[int | float],
    s0: int | float = 0,
    b: list[int | float] | None = None,
) -> tuple[int | float, bytes, Any]:
    """Exact Python reference returning `(ret_val, arena_out_bytes, decoded_value)`."""
    et = spec.elem_type
    b_et = spec.b_elem_type or et
    buf_et = spec.scratch_elem_type
    sc_t = "f32" if et == "f32" else "i32"
    b_sc_t = "f32" if b_et == "f32" else "i32"
    buf_sc_t = "f32" if buf_et == "f32" else "i32"
    vals: list[int | float] = [
        _f32_round(float(v))
        if et == "f32"
        else (int(_wrap_elem(int(v), et)) & 0xFF if et == "u8" else _i32(int(v)))
        for v in arr
    ]
    b_vals: list[int | float] = (
        [
            _f32_round(float(v))
            if b_et == "f32"
            else (int(_wrap_elem(int(v), b_et)) & 0xFF if b_et == "u8" else _i32(int(v)))
            for v in (b or [])
        ]
        if spec.has_second_input
        else []
    )
    scratch_buf: list[int | float] = [0.0 if buf_et == "f32" else 0] * spec.scratch_len
    n = len(vals)
    m = len(b_vals)
    s0_v: int | float = _f32_round(float(s0)) if et == "f32" else _i32(int(s0))
    vtypes = {nm: vt for nm, vt, _ in spec.vars}
    env: dict[str, int | float] = {}
    out_slice: list[int | float] = []

    def _ev(e: Expr, idx: int) -> int | float:
        if isinstance(e, int):
            return _i32(e)
        if isinstance(e, float):
            return _f32_round(e)
        if isinstance(e, str):
            if e == "n":
                return _i32(n)
            if e == "m" and spec.has_second_input:
                return _i32(m)
            if e == "i":
                return _i32(idx)
            if e == "s0":
                return s0_v
            if e == "a[0]":
                return vals[0]
            if e == "a[i]":
                return vals[idx]
            if e == "a[i-1]":
                return vals[idx - 1]
            if e == "a[i+1]":
                return vals[idx + 1]
            return env[e]
        op = e[0]
        if op == "at":
            ki = _i32(int(_ev(e[1], idx)))
            return vals[ki] if 0 <= ki < n else (0.0 if et == "f32" else 0)
        if op == "at_b":
            ki = _i32(int(_ev(e[1], idx)))
            return b_vals[ki] if 0 <= ki < m else (0.0 if b_et == "f32" else 0)
        if op == "buf_get":
            ki = _i32(int(_ev(e[1], idx)))
            return (
                scratch_buf[ki] if 0 <= ki < spec.scratch_len else (0.0 if buf_et == "f32" else 0)
            )
        if op == "neg":
            x = _ev(e[1], idx)
            return (
                _f32_round(-float(x))
                if _infer_t(e[1], vtypes, sc_t, b_sc_t, buf_sc_t) == "f32"
                else _i32(-int(x))
            )
        if op == "abs":
            x = _ev(e[1], idx)
            if _infer_t(e[1], vtypes, sc_t, b_sc_t, buf_sc_t) == "f32":
                return _f32_round(abs(float(x)))
            ix = _i32(int(x))
            return _i32(-ix) if ix < 0 else ix
        if op == "lnot":
            return 1 if _i32(int(_ev(e[1], idx))) == 0 else 0
        if op == "to_f32":
            return _f32_round(float(_i32(int(_ev(e[1], idx)))))
        if op == "to_i32":
            fx = _f32_round(float(_ev(e[1], idx)))
            return (
                0 if (math.isnan(fx) or fx >= 2147483648.0 or fx < -2147483648.0) else _i32(int(fx))
            )
        if op == "sqrt":
            fx = _f32_round(float(_ev(e[1], idx)))
            return _f32_round(math.sqrt(fx)) if fx >= 0.0 else 0.0
        if op == "select":
            return _ev(e[2], idx) if _i32(int(_ev(e[1], idx))) != 0 else _ev(e[3], idx)
        a, b_arg = _ev(e[1], idx), _ev(e[2], idx)
        if _infer_t(e[1], vtypes, sc_t, b_sc_t, buf_sc_t) == "f32":
            fa, fb = _f32_round(float(a)), _f32_round(float(b_arg))
            fops = {
                "add": lambda x, y: _f32_round(x + y),
                "sub": lambda x, y: _f32_round(x - y),
                "mul": lambda x, y: _f32_round(x * y),
                "div": lambda x, y: 0.0 if y == 0.0 else _f32_round(x / y),
                "min": lambda x, y: x if x < y else y,
                "max": lambda x, y: x if x > y else y,
                "eq": lambda x, y: 1 if x == y else 0,
                "ne": lambda x, y: 1 if x != y else 0,
                "lt": lambda x, y: 1 if x < y else 0,
                "le": lambda x, y: 1 if x <= y else 0,
                "gt": lambda x, y: 1 if x > y else 0,
                "ge": lambda x, y: 1 if x >= y else 0,
            }
            if op in fops:
                return float(fops[op](fa, fb))
        ia, ib = _i32(int(a)), _i32(int(b_arg))
        iops = {
            "add": lambda x, y: _i32(x + y),
            "sub": lambda x, y: _i32(x - y),
            "mul": lambda x, y: _i32(x * y),
            "div": lambda x, y: (
                0 if (y == 0 or (x == _INT32_MIN and y == -1)) else _i32(int(x / y))
            ),
            "rem": lambda x, y: (
                0 if (y == 0 or (x == _INT32_MIN and y == -1)) else _i32(x - int(x / y) * y)
            ),
            "and": lambda x, y: _i32(x & y),
            "or": lambda x, y: _i32(x | y),
            "xor": lambda x, y: _i32(x ^ y),
            "shl": lambda x, y: _i32(x << (y & 31)),
            "shr_s": lambda x, y: _i32(x >> (y & 31)),
            "shr_u": lambda x, y: _i32((x & 0xFFFFFFFF) >> (y & 31)),
            "min": lambda x, y: x if x < y else y,
            "max": lambda x, y: x if x > y else y,
            "eq": lambda x, y: 1 if x == y else 0,
            "ne": lambda x, y: 1 if x != y else 0,
            "lt": lambda x, y: 1 if x < y else 0,
            "le": lambda x, y: 1 if x <= y else 0,
            "gt": lambda x, y: 1 if x > y else 0,
            "ge": lambda x, y: 1 if x >= y else 0,
            "land": lambda x, y: 1 if (x != 0 and y != 0) else 0,
            "lor": lambda x, y: 1 if (x != 0 or y != 0) else 0,
        }
        if op in iops:
            return int(iops[op](ia, ib))
        raise ValueError(f"bad_op:{op}")

    def _pack_ret(rv: Expr, idx: int = 0) -> tuple[int | float, bytes, Any]:
        if spec.output_mode == "result_i32":
            assert isinstance(rv, list)
            tag = 0 if rv[0] == "ok" else 1
            pay = _i32(int(_ev(rv[1], idx)))
            return tag, struct.pack("<ii", tag, pay), (rv[0], pay)
        if spec.output_mode == "record":
            assert isinstance(rv, list)
            raw_b = bytearray()
            vals_out: list[int | float] = []
            for ridx, ft in enumerate(spec.record_types):
                fv = _ev(rv[1 + ridx], idx)
                if ft == "f32":
                    ff = _f32_round(float(fv))
                    raw_b.extend(struct.pack("<f", ff))
                    vals_out.append(ff)
                else:
                    fi = _i32(int(fv))
                    raw_b.extend(struct.pack("<i", fi))
                    vals_out.append(fi)
            return len(spec.record_types), bytes(raw_b), tuple(vals_out)
        if spec.output_mode == "slice":
            ob = encode_slice_bytes(out_slice, spec.out_elem_type)
            return len(out_slice), ob, list(out_slice)
        out_v = _ev(rv, idx)
        res_v = _f32_round(float(out_v)) if spec.ret_type == "f32" else _i32(int(out_v))
        return res_v, b"", res_v

    def _exec(stmts: tuple[Stmt, ...] | list[Stmt], idx: int) -> Any:
        for s in stmts:
            op = s["op"]
            if op == "set":
                env[s["var"]] = _ev(s["expr"], idx)
            elif op == "buf_set":
                bi = _i32(int(_ev(s["index"], idx)))
                if 0 <= bi < spec.scratch_len:
                    bv = _ev(s["expr"], idx)
                    if buf_et == "f32":
                        scratch_buf[bi] = _f32_round(float(bv))
                    elif buf_et == "u8":
                        scratch_buf[bi] = _i32(int(bv)) & 0xFF
                    else:
                        scratch_buf[bi] = _i32(int(bv))
            elif op == "emit":
                if len(out_slice) < MAX_OUT_ELEMS:
                    ev = _ev(s["expr"], idx)
                    if spec.out_elem_type == "f32":
                        out_slice.append(_f32_round(float(ev)))
                    elif spec.out_elem_type == "u8":
                        out_slice.append(_i32(int(ev)) & 0xFF)
                    else:
                        out_slice.append(_i32(int(ev)))
            elif op == "for_inner":
                vn = s["var"]
                ms = min(int(s.get("max_steps", MAX_INNER_STEPS)), MAX_INNER_STEPS)
                i_start = _i32(int(_ev(s["start"], idx)))
                i_end = _i32(int(_ev(s["end"], idx)))
                had_v = vn in env
                old_vt = vtypes.get(vn)
                vtypes[vn] = "i32"
                steps_in = 0
                jv = i_start
                while steps_in < ms and jv < i_end:
                    steps_in += 1
                    env[vn] = _i32(jv)
                    sig = _exec(s.get("body", []), idx)
                    if isinstance(sig, tuple) and sig[0] == "ret":
                        return sig
                    if sig == "break":
                        break
                    jv = _i32(jv + 1)
                if not had_v:
                    env.pop(vn, None)
                    if old_vt is None:
                        vtypes.pop(vn, None)
                elif old_vt is not None:
                    vtypes[vn] = old_vt
            elif op == "while_inner":
                ms = min(int(s.get("max_steps", MAX_INNER_STEPS)), MAX_INNER_STEPS)
                steps_in = 0
                while steps_in < ms and _i32(int(_ev(s["cond"], idx))) != 0:
                    steps_in += 1
                    sig = _exec(s.get("body", []), idx)
                    if isinstance(sig, tuple) and sig[0] == "ret":
                        return sig
                    if sig == "break":
                        break
            elif op == "if":
                branch = s["then"] if _i32(int(_ev(s["cond"], idx))) != 0 else s["else"]
                sig = _exec(branch, idx)
                if sig is not None:
                    return sig
            elif op == "ret":
                return ("ret", _pack_ret(s["expr"], idx))
            elif op in ("break", "continue"):
                return op
        return None

    for g in spec.early_returns:
        if _i32(int(_ev(g.cond, 0))) != 0:
            return _pack_ret(g.ret_expr)

    for nm, vt, init_e in spec.vars:
        rv = _ev(init_e, 0)
        env[nm] = _f32_round(float(rv)) if vt == "f32" else _i32(int(rv))

    sig_pre = _exec(spec.pre_stmts, 0)
    if isinstance(sig_pre, tuple) and sig_pre[0] == "ret":
        r_val_pre: tuple[int | float, bytes, Any] = sig_pre[1]
        return r_val_pre

    for p in spec.passes:
        if p.kind == "while":
            assert p.while_cond is not None
            steps = 0
            while steps < p.max_steps and _i32(int(_ev(p.while_cond, 0))) != 0:
                steps += 1
                sig = _exec(p.body, 0)
                if isinstance(sig, tuple) and sig[0] == "ret":
                    r_val: tuple[int | float, bytes, Any] = sig[1]
                    return r_val
                if sig == "break":
                    break
        else:
            p_start = _i32(int(_ev(p.start_expr, 0))) if p.start_expr is not None else p.start
            p_end = (
                _i32(int(_ev(p.bound_expr, 0))) if p.bound_expr is not None else n + p.end_offset
            )
            for idx in range(p_start, max(p_start, p_end)):
                sig = _exec(p.body, idx)
                if isinstance(sig, tuple) and sig[0] == "ret":
                    r_val_f: tuple[int | float, bytes, Any] = sig[1]
                    return r_val_f
                if sig == "break":
                    break
        sig_post = _exec(p.post, 0)
        if isinstance(sig_post, tuple) and sig_post[0] == "ret":
            r_val_p: tuple[int | float, bytes, Any] = sig_post[1]
            return r_val_p

    for g in spec.post_returns:
        if _i32(int(_ev(g.cond, 0))) != 0:
            return _pack_ret(g.ret_expr)

    return _pack_ret(spec.return_expr)


def lower_arena_micro_ir_module(spec: ArenaMicroIRSpec) -> dict[str, Any]:
    """Lower validated `ArenaMicroIRSpec` to `vc_ir` v2."""
    ok, err = validate_arena_micro_ir(spec)
    if not ok:
        raise ValueError(f"invalid_arena_micro_ir:{err}")
    et = spec.elem_type
    b_et = spec.b_elem_type or et
    buf_et = spec.scratch_elem_type
    sc_t = "f32" if et == "f32" else "i32"
    b_sc_t = "f32" if b_et == "f32" else "i32"
    buf_sc_t = "f32" if buf_et == "f32" else "i32"
    params = [
        "i32",
        "i32",
        "i32",
        *([sc_t] if spec.n_scalars == 1 else []),
        *(["i32", "i32"] if spec.has_second_input else []),
        *(["i32"] if spec.scratch_len > 0 else []),
    ]
    next_p = 3 + spec.n_scalars
    in2_ptr_l = next_p if spec.has_second_input else -1
    in2_len_l = (next_p + 1) if spec.has_second_input else -1
    if spec.has_second_input:
        next_p += 2
    scratch_ptr_l = next_p if spec.scratch_len > 0 else -1
    n_p = len(params)
    locals_t: list[str] = ["i32", "i32", spec.ret_type]  # idx, out_len, ret_l
    idx_l, olen_l, ret_l = n_p, n_p + 1, n_p + 2
    vtypes: dict[str, str] = {}
    vloc: dict[str, int] = {}
    for nm, vt, _ in spec.vars:
        vloc[nm] = n_p + len(locals_t)
        vtypes[nm] = vt
        locals_t.append(vt)

    def _tmp(ty: str) -> int:
        ti = n_p + len(locals_t)
        locals_t.append(ty)
        return ti

    def _elem_addr(ptr_i: int, idx_i: int, elem_t: str, delta: int = 0) -> list[dict[str, Any]]:
        st = elem_stride(elem_t)
        ix: list[dict[str, Any]] = [_lg(idx_i)]
        if delta != 0:
            ix.extend([{"op": "i32_const", "value": delta}, {"op": "i32_add"}])
        if st == 1:
            return [_lg(ptr_i), *ix, {"op": "i32_add"}]
        return [
            _lg(ptr_i),
            *ix,
            {"op": "i32_const", "value": st},
            {"op": "i32_mul"},
            {"op": "i32_add"},
        ]

    def _emit(e: Expr) -> tuple[list[dict[str, Any]], str]:
        if isinstance(e, int):
            return [{"op": "i32_const", "value": _i32(e)}], "i32"
        if isinstance(e, float):
            return [{"op": "f32_const", "value": _f32_round(e)}], "f32"
        if isinstance(e, str):
            if e == "n":
                return [_lg(1)], "i32"
            if e == "m" and spec.has_second_input:
                return [_lg(in2_len_l)], "i32"
            if e == "i":
                return [_lg(idx_l)], "i32"
            if e == "s0":
                return [_lg(3)], sc_t
            if e == "a[0]":
                return [_lg(0), _load_instr(et)], sc_t
            if e == "a[i]":
                return [*_elem_addr(0, idx_l, et, 0), _load_instr(et)], sc_t
            if e == "a[i-1]":
                return [*_elem_addr(0, idx_l, et, -1), _load_instr(et)], sc_t
            if e == "a[i+1]":
                return [*_elem_addr(0, idx_l, et, 1), _load_instr(et)], sc_t
            return [_lg(vloc[e])], vtypes[e]
        op = e[0]
        if op == "at":
            ck, _ = _emit(e[1])
            tk = _tmp("i32")
            to = _tmp(sc_t)
            z_op = (
                {"op": "f32_const", "value": 0.0}
                if sc_t == "f32"
                else {"op": "i32_const", "value": 0}
            )
            return [
                *ck,
                _ls(tk),
                _lg(tk),
                {"op": "i32_const", "value": 0},
                {"op": "i32_ge_s"},
                _lg(tk),
                _lg(1),
                {"op": "i32_lt_s"},
                {"op": "i32_and"},
                {
                    "op": "if_else",
                    "then_body": [*_elem_addr(0, tk, et, 0), _load_instr(et), _ls(to)],
                    "else_body": [z_op, _ls(to)],
                },
                _lg(to),
            ], sc_t
        if op == "at_b":
            ck, _ = _emit(e[1])
            tk = _tmp("i32")
            to = _tmp(b_sc_t)
            z_op = (
                {"op": "f32_const", "value": 0.0}
                if b_sc_t == "f32"
                else {"op": "i32_const", "value": 0}
            )
            return [
                *ck,
                _ls(tk),
                _lg(tk),
                {"op": "i32_const", "value": 0},
                {"op": "i32_ge_s"},
                _lg(tk),
                _lg(in2_len_l),
                {"op": "i32_lt_s"},
                {"op": "i32_and"},
                {
                    "op": "if_else",
                    "then_body": [*_elem_addr(in2_ptr_l, tk, b_et, 0), _load_instr(b_et), _ls(to)],
                    "else_body": [z_op, _ls(to)],
                },
                _lg(to),
            ], b_sc_t
        if op == "buf_get":
            ck, _ = _emit(e[1])
            tk = _tmp("i32")
            to = _tmp(buf_sc_t)
            z_op = (
                {"op": "f32_const", "value": 0.0}
                if buf_sc_t == "f32"
                else {"op": "i32_const", "value": 0}
            )
            return [
                *ck,
                _ls(tk),
                _lg(tk),
                {"op": "i32_const", "value": 0},
                {"op": "i32_ge_s"},
                _lg(tk),
                {"op": "i32_const", "value": spec.scratch_len},
                {"op": "i32_lt_s"},
                {"op": "i32_and"},
                {
                    "op": "if_else",
                    "then_body": [
                        *_elem_addr(scratch_ptr_l, tk, buf_et, 0),
                        _load_instr(buf_et),
                        _ls(to),
                    ],
                    "else_body": [z_op, _ls(to)],
                },
                _lg(to),
            ], buf_sc_t
        if op == "neg":
            c1, t1 = _emit(e[1])
            return (
                ([*c1, {"op": "f32_neg"}], "f32")
                if t1 == "f32"
                else ([{"op": "i32_const", "value": 0}, *c1, {"op": "i32_sub"}], "i32")
            )
        if op == "abs":
            c1, t1 = _emit(e[1])
            if t1 == "f32":
                return [*c1, {"op": "f32_abs"}], "f32"
            ti = _tmp("i32")
            return [
                *c1,
                _ls(ti),
                {"op": "i32_const", "value": 0},
                _lg(ti),
                {"op": "i32_sub"},
                _lg(ti),
                _lg(ti),
                {"op": "i32_const", "value": 0},
                {"op": "i32_lt_s"},
                {"op": "select"},
            ], "i32"
        if op == "lnot":
            c1, _ = _emit(e[1])
            return [*c1, {"op": "i32_eqz"}], "i32"
        if op == "to_f32":
            c1, _ = _emit(e[1])
            return [*c1, {"op": "f32_convert_i32_s"}], "f32"
        if op == "to_i32":
            c1, _ = _emit(e[1])
            tf, to = _tmp("f32"), _tmp("i32")
            return [
                *c1,
                _ls(tf),
                _lg(tf),
                _lg(tf),
                {"op": "f32_eq"},
                {"op": "i32_eqz"},
                _lg(tf),
                {"op": "f32_const", "value": 2147483648.0},
                {"op": "f32_ge"},
                {"op": "i32_or"},
                _lg(tf),
                {"op": "f32_const", "value": -2147483648.0},
                {"op": "f32_lt"},
                {"op": "i32_or"},
                {
                    "op": "if_else",
                    "then_body": [{"op": "i32_const", "value": 0}, _ls(to)],
                    "else_body": [_lg(tf), {"op": "i32_trunc_f32_s"}, _ls(to)],
                },
                _lg(to),
            ], "i32"
        if op == "sqrt":
            c1, _ = _emit(e[1])
            tf, to = _tmp("f32"), _tmp("f32")
            return [
                *c1,
                _ls(tf),
                _lg(tf),
                {"op": "f32_const", "value": 0.0},
                {"op": "f32_ge"},
                {
                    "op": "if_else",
                    "then_body": [_lg(tf), {"op": "f32_sqrt"}, _ls(to)],
                    "else_body": [{"op": "f32_const", "value": 0.0}, _ls(to)],
                },
                _lg(to),
            ], "f32"
        if op == "select":
            cc, _ = _emit(e[1])
            ct, tt = _emit(e[2])
            cf, _ = _emit(e[3])
            return [*ct, *cf, *cc, {"op": "select"}], tt
        c1, t1 = _emit(e[1])
        c2, _ = _emit(e[2])
        if t1 == "f32":
            if op in ("add", "sub", "mul"):
                return [*c1, *c2, {"op": f"f32_{op}"}], "f32"
            if op == "div":
                t_a, t_b, t_o = _tmp("f32"), _tmp("f32"), _tmp("f32")
                return [
                    *c1,
                    _ls(t_a),
                    *c2,
                    _ls(t_b),
                    _lg(t_b),
                    {"op": "f32_const", "value": 0.0},
                    {"op": "f32_eq"},
                    {
                        "op": "if_else",
                        "then_body": [{"op": "f32_const", "value": 0.0}, _ls(t_o)],
                        "else_body": [_lg(t_a), _lg(t_b), {"op": "f32_div"}, _ls(t_o)],
                    },
                    _lg(t_o),
                ], "f32"
            if op in ("min", "max"):
                t_a, t_b = _tmp("f32"), _tmp("f32")
                return [
                    *c1,
                    _ls(t_a),
                    *c2,
                    _ls(t_b),
                    _lg(t_a),
                    _lg(t_b),
                    _lg(t_a),
                    _lg(t_b),
                    {"op": "f32_lt" if op == "min" else "f32_gt"},
                    {"op": "select"},
                ], "f32"
            if op == "ne":
                return [*c1, *c2, {"op": "f32_eq"}, {"op": "i32_eqz"}], "i32"
            return [*c1, *c2, {"op": f"f32_{op}"}], "i32"
        if op in ("add", "sub", "mul", "and", "or", "xor", "shl", "shr_s", "shr_u"):
            return [*c1, *c2, {"op": f"i32_{op}"}], "i32"
        if op in ("div", "rem"):
            t_a, t_b, t_o = _tmp("i32"), _tmp("i32"), _tmp("i32")
            wop = "i32_div_s" if op == "div" else "i32_rem_s"
            return [
                *c1,
                _ls(t_a),
                *c2,
                _ls(t_b),
                _lg(t_b),
                {"op": "i32_eqz"},
                _lg(t_a),
                {"op": "i32_const", "value": _INT32_MIN},
                {"op": "i32_eq"},
                _lg(t_b),
                {"op": "i32_const", "value": -1},
                {"op": "i32_eq"},
                {"op": "i32_and"},
                {"op": "i32_or"},
                {
                    "op": "if_else",
                    "then_body": [{"op": "i32_const", "value": 0}, _ls(t_o)],
                    "else_body": [_lg(t_a), _lg(t_b), {"op": wop}, _ls(t_o)],
                },
                _lg(t_o),
            ], "i32"
        if op in ("min", "max"):
            t_a, t_b = _tmp("i32"), _tmp("i32")
            return [
                *c1,
                _ls(t_a),
                *c2,
                _ls(t_b),
                _lg(t_a),
                _lg(t_b),
                _lg(t_a),
                _lg(t_b),
                {"op": "i32_lt_s" if op == "min" else "i32_gt_s"},
                {"op": "select"},
            ], "i32"
        if op in ("eq", "ne"):
            return [*c1, *c2, {"op": f"i32_{op}"}], "i32"
        if op in ("lt", "le", "gt", "ge"):
            return [*c1, *c2, {"op": f"i32_{op}_s"}], "i32"
        if op == "land":
            return [
                *c1,
                {"op": "i32_const", "value": 0},
                {"op": "i32_ne"},
                *c2,
                {"op": "i32_const", "value": 0},
                {"op": "i32_ne"},
                {"op": "i32_and"},
            ], "i32"
        if op == "lor":
            return [
                *c1,
                {"op": "i32_const", "value": 0},
                {"op": "i32_ne"},
                *c2,
                {"op": "i32_const", "value": 0},
                {"op": "i32_ne"},
                {"op": "i32_or"},
            ], "i32"
        raise ValueError(f"lower_bad_op:{op}")

    def _emit_ret_store(rv: Expr) -> list[dict[str, Any]]:
        if spec.output_mode == "result_i32":
            assert isinstance(rv, list)
            tag = 0 if rv[0] == "ok" else 1
            cp, _ = _emit(rv[1])
            return [
                _lg(2),
                {"op": "i32_const", "value": tag},
                {"op": "i32_store", "offset": 0},
                _lg(2),
                *cp,
                {"op": "i32_store", "offset": 4},
                {"op": "i32_const", "value": tag},
                _ls(ret_l),
            ]
        if spec.output_mode == "record":
            assert isinstance(rv, list)
            ins: list[dict[str, Any]] = []
            for idx, ft in enumerate(spec.record_types):
                cf, _ = _emit(rv[1 + idx])
                ins.extend(
                    [
                        _lg(2),
                        {"op": "i32_const", "value": 4 * idx},
                        {"op": "i32_add"},
                        *cf,
                        {"op": "f32_store" if ft == "f32" else "i32_store", "offset": 0},
                    ]
                )
            ins.extend([{"op": "i32_const", "value": len(spec.record_types)}, _ls(ret_l)])
            return ins
        if spec.output_mode == "slice":
            return [_lg(olen_l), _ls(ret_l)]
        cv, _ = _emit(rv)
        return [*cv, _ls(ret_l)]

    early_flag_l = _tmp("i32")

    def _emit_stmts(
        stmts: tuple[Stmt, ...] | list[Stmt],
        *,
        loop_depth: int = 0,
        outer_break_depth: int | None = None,
        in_loop: bool = True,
    ) -> list[dict[str, Any]]:
        out: list[dict[str, Any]] = []
        for s in stmts:
            op = s["op"]
            if op == "set":
                ce, _ = _emit(s["expr"])
                out.extend([*ce, _ls(vloc[s["var"]])])
            elif op == "buf_set":
                ci, _ = _emit(s["index"])
                cv, _ = _emit(s["expr"])
                ti = _tmp("i32")
                tv = _tmp(buf_sc_t)
                out.extend(
                    [
                        *ci,
                        _ls(ti),
                        *cv,
                        _ls(tv),
                        _lg(ti),
                        {"op": "i32_const", "value": 0},
                        {"op": "i32_ge_s"},
                        _lg(ti),
                        {"op": "i32_const", "value": spec.scratch_len},
                        {"op": "i32_lt_s"},
                        {"op": "i32_and"},
                        {
                            "op": "if_else",
                            "then_body": [
                                *_elem_addr(scratch_ptr_l, ti, buf_et, 0),
                                _lg(tv),
                                _store_instr(buf_et),
                            ],
                            "else_body": [],
                        },
                    ]
                )
            elif op == "emit":
                ce, _ = _emit(s["expr"])
                out.extend(
                    [
                        _lg(olen_l),
                        {"op": "i32_const", "value": MAX_OUT_ELEMS},
                        {"op": "i32_lt_s"},
                        {
                            "op": "if_else",
                            "then_body": [
                                *_elem_addr(2, olen_l, spec.out_elem_type, 0),
                                *ce,
                                _store_instr(spec.out_elem_type),
                                _lg(olen_l),
                                {"op": "i32_const", "value": 1},
                                {"op": "i32_add"},
                                _ls(olen_l),
                            ],
                            "else_body": [],
                        },
                    ]
                )
            elif op == "for_inner":
                vn = s["var"]
                ms = min(int(s.get("max_steps", MAX_INNER_STEPS)), MAX_INNER_STEPS)
                cs, _ = _emit(s["start"])
                ce_b, _ = _emit(s["end"])
                end_l = _tmp("i32")
                step_l = _tmp("i32")
                had_v = vn in vloc
                old_vl = vloc.get(vn)
                old_vt = vtypes.get(vn)
                jl = vloc[vn] if had_v else _tmp("i32")
                vloc[vn] = jl
                vtypes[vn] = "i32"
                inner_body = _emit_stmts(
                    s.get("body", []),
                    loop_depth=0,
                    outer_break_depth=loop_depth + 5,
                )
                if not had_v:
                    vloc.pop(vn, None)
                    vtypes.pop(vn, None)
                else:
                    assert old_vl is not None and old_vt is not None
                    vloc[vn] = old_vl
                    vtypes[vn] = old_vt
                out.extend(
                    [
                        *cs,
                        _ls(jl),
                        *ce_b,
                        _ls(end_l),
                        {"op": "i32_const", "value": 0},
                        _ls(step_l),
                        {
                            "op": "block",
                            "body": [
                                {
                                    "op": "loop",
                                    "body": [
                                        _lg(step_l),
                                        {"op": "i32_const", "value": ms},
                                        {"op": "i32_ge_s"},
                                        {"op": "br_if", "depth": 1},
                                        _lg(jl),
                                        _lg(end_l),
                                        {"op": "i32_ge_s"},
                                        {"op": "br_if", "depth": 1},
                                        {"op": "block", "body": inner_body},
                                        _lg(step_l),
                                        {"op": "i32_const", "value": 1},
                                        {"op": "i32_add"},
                                        _ls(step_l),
                                        _lg(jl),
                                        {"op": "i32_const", "value": 1},
                                        {"op": "i32_add"},
                                        _ls(jl),
                                        {"op": "br", "depth": 0},
                                    ],
                                }
                            ],
                        },
                    ]
                )
            elif op == "while_inner":
                ms = min(int(s.get("max_steps", MAX_INNER_STEPS)), MAX_INNER_STEPS)
                step_l = _tmp("i32")
                cwc, _ = _emit(s["cond"])
                inner_body = _emit_stmts(
                    s.get("body", []),
                    loop_depth=0,
                    outer_break_depth=loop_depth + 5,
                )
                out.extend(
                    [
                        {"op": "i32_const", "value": 0},
                        _ls(step_l),
                        {
                            "op": "block",
                            "body": [
                                {
                                    "op": "loop",
                                    "body": [
                                        _lg(step_l),
                                        {"op": "i32_const", "value": ms},
                                        {"op": "i32_ge_s"},
                                        {"op": "br_if", "depth": 1},
                                        *cwc,
                                        {"op": "i32_eqz"},
                                        {"op": "br_if", "depth": 1},
                                        _lg(step_l),
                                        {"op": "i32_const", "value": 1},
                                        {"op": "i32_add"},
                                        _ls(step_l),
                                        {"op": "block", "body": inner_body},
                                        {"op": "br", "depth": 0},
                                    ],
                                }
                            ],
                        },
                    ]
                )
            elif op == "if":
                cc, _ = _emit(s["cond"])
                next_outer = None if outer_break_depth is None else outer_break_depth + 1
                out.extend(
                    [
                        *cc,
                        {
                            "op": "if_else",
                            "then_body": _emit_stmts(
                                s["then"],
                                loop_depth=loop_depth + 1,
                                outer_break_depth=next_outer,
                                in_loop=in_loop,
                            ),
                            "else_body": _emit_stmts(
                                s["else"],
                                loop_depth=loop_depth + 1,
                                outer_break_depth=next_outer,
                                in_loop=in_loop,
                            ),
                        },
                    ]
                )
            elif op == "ret":
                if not in_loop:
                    out.extend(
                        [
                            *_emit_ret_store(s["expr"]),
                            {"op": "i32_const", "value": 1},
                            _ls(early_flag_l),
                            {"op": "br", "depth": loop_depth},
                        ]
                    )
                else:
                    br_d = outer_break_depth if outer_break_depth is not None else loop_depth + 2
                    out.extend(
                        [
                            *_emit_ret_store(s["expr"]),
                            {"op": "i32_const", "value": 1},
                            _ls(early_flag_l),
                            {"op": "br", "depth": br_d},
                        ]
                    )
            elif op == "continue":
                out.append({"op": "br", "depth": loop_depth})
            elif op == "break":
                out.append({"op": "br", "depth": loop_depth + 2})
        return out

    main_body: list[dict[str, Any]] = [
        {"op": "i32_const", "value": 0},
        _ls(olen_l),
        {"op": "i32_const", "value": 0},
        _ls(early_flag_l),
    ]
    for nm, _vt, init_e in spec.vars:
        ci, _ = _emit(init_e)
        main_body.extend([*ci, _ls(vloc[nm])])

    def _pass_instrs(p: ArenaPass) -> list[dict[str, Any]]:
        if p.kind == "while":
            assert p.while_cond is not None
            step_l = _tmp("i32")
            cwc, _ = _emit(p.while_cond)
            return [
                {"op": "i32_const", "value": 0},
                _ls(step_l),
                {
                    "op": "block",
                    "body": [
                        {
                            "op": "loop",
                            "body": [
                                _lg(step_l),
                                {"op": "i32_const", "value": int(p.max_steps)},
                                {"op": "i32_ge_s"},
                                {"op": "br_if", "depth": 1},
                                *cwc,
                                {"op": "i32_eqz"},
                                {"op": "br_if", "depth": 1},
                                _lg(step_l),
                                {"op": "i32_const", "value": 1},
                                {"op": "i32_add"},
                                _ls(step_l),
                                {"op": "block", "body": _emit_stmts(p.body, loop_depth=0)},
                                {"op": "br", "depth": 0},
                            ],
                        }
                    ],
                },
            ]
        if p.start_expr is not None:
            start_ins, _ = _emit(p.start_expr)
            init_idx = [*start_ins, _ls(idx_l)]
        else:
            init_idx = [{"op": "i32_const", "value": p.start}, _ls(idx_l)]
        if p.bound_expr is not None:
            bound_ins, _ = _emit(p.bound_expr)
            lim_l = _tmp("i32")
            init_lim: list[dict[str, Any]] = [*bound_ins, _ls(lim_l)]
            lim: list[dict[str, Any]] = [_lg(lim_l)]
        else:
            init_lim = []
            lim = [_lg(1)]
            if p.end_offset != 0:
                lim.extend([{"op": "i32_const", "value": -p.end_offset}, {"op": "i32_sub"}])
        return [
            *init_idx,
            *init_lim,
            {
                "op": "block",
                "body": [
                    {
                        "op": "loop",
                        "body": [
                            _lg(idx_l),
                            *lim,
                            {"op": "i32_ge_s"},
                            {"op": "br_if", "depth": 1},
                            {"op": "block", "body": _emit_stmts(p.body, loop_depth=0)},
                            _lg(idx_l),
                            {"op": "i32_const", "value": 1},
                            {"op": "i32_add"},
                            _ls(idx_l),
                            {"op": "br", "depth": 0},
                        ],
                    }
                ],
            },
        ]

    # Guard each pass's post & subsequent passes on `early_flag_l == 0` so in-loop `return` exits immediately!
    tail_body = _emit_ret_store(spec.return_expr)
    for g in reversed(spec.post_returns):
        cc, _ = _emit(g.cond)
        tail_body = [
            *cc,
            {"op": "if_else", "then_body": _emit_ret_store(g.ret_expr), "else_body": tail_body},
        ]
    for p in reversed(spec.passes):
        if p.post:
            post_and_tail: list[dict[str, Any]] = [
                {"op": "block", "body": _emit_stmts(p.post, loop_depth=0, in_loop=False)},
                _lg(early_flag_l),
                {"op": "i32_eqz"},
                {"op": "if_else", "then_body": tail_body, "else_body": []},
            ]
        else:
            post_and_tail = tail_body
        tail_body = [
            *_pass_instrs(p),
            _lg(early_flag_l),
            {"op": "i32_eqz"},
            {"op": "if_else", "then_body": post_and_tail, "else_body": []},
        ]
    if spec.pre_stmts:
        main_body.append(
            {"op": "block", "body": _emit_stmts(spec.pre_stmts, loop_depth=0, in_loop=False)}
        )
        main_body.extend(
            [
                _lg(early_flag_l),
                {"op": "i32_eqz"},
                {"op": "if_else", "then_body": tail_body, "else_body": []},
            ]
        )
    else:
        main_body.extend(tail_body)

    body = main_body
    for g in reversed(spec.early_returns):
        cc, _ = _emit(g.cond)
        body = [*cc, {"op": "if_else", "then_body": _emit_ret_store(g.ret_expr), "else_body": body}]
    body.extend([_lg(ret_l), {"op": "return"}])
    return {
        "program_ir_version": 2,
        "export_name": "run",
        "memory_pages": 1,
        "helpers": [],
        "func": {
            "sig": {"params": params, "results": [spec.ret_type]},
            "locals": locals_t,
            "body": body,
        },
    }


_COMPILED_ARENA_CACHE: dict[str, Any] = {}


def _try_get_compiled_arena(mod: dict[str, Any]) -> Any | None:
    try:
        from .native_accel import _try_import_native

        vcpy = _try_import_native()
    except Exception:
        return None
    if vcpy is None:
        return None
    if not hasattr(vcpy, "CompiledArena") or not hasattr(vcpy, "compile_wasm"):
        return None
    ir_json = json.dumps(mod, sort_keys=True, separators=(",", ":"))
    ck = hashlib.sha256(ir_json.encode("utf-8")).hexdigest()
    cached = _COMPILED_ARENA_CACHE.get(ck)
    if cached is not None:
        return cached
    try:
        wb = vcpy.compile_wasm(ir_json)
        arena = vcpy.CompiledArena(wb)
    except Exception:
        return None
    if len(_COMPILED_ARENA_CACHE) >= 256:
        _COMPILED_ARENA_CACHE.clear()
    _COMPILED_ARENA_CACHE[ck] = arena
    return arena


def run_arena_micro_ir_wasm(
    mc: Any,
    mod: dict[str, Any],
    spec: ArenaMicroIRSpec,
    arr: list[int | float],
    s0: int | float = 0,
    *,
    b: list[int | float] | None = None,
    fuel: int = 2_000_000,
    prefer_native: bool = True,
) -> dict[str, Any]:
    """Execute lowered `ArenaMicroIRSpec` in Wasmtime with full `0xA5` guard-band isolation.

    Uses in-process `CompiledArena` (zero JSON-RPC subprocess IPC) when `bin_v93+` is loaded.
    """
    et = spec.elem_type
    b_et = spec.b_elem_type or et
    sc_t = "f32" if et == "f32" else "i32"
    uses_ext = bool(spec.has_second_input or spec.scratch_len > 0)
    mem_len = EXTENDED_ARENA_MEM_BYTES if uses_ext else TOTAL_ARENA_MEM_BYTES
    buf = bytearray([CANARY_BYTE]) * mem_len
    raw = encode_slice_bytes(arr, et)
    if len(raw) > (ARENA_BASE_ADDR - 128):
        raise ValueError("arena_input_exceeds_region")
    buf[IN_BASE : IN_BASE + len(raw)] = raw
    b_list: list[int | float] = list(b or []) if spec.has_second_input else []
    if spec.has_second_input:
        b_raw = encode_slice_bytes(b_list, b_et)
        if len(b_raw) > (SCRATCH_BASE - IN2_BASE - 64):
            raise ValueError("arena_second_input_exceeds_region")
        buf[IN2_BASE : IN2_BASE + len(b_raw)] = b_raw
    mem_bytes = bytes(buf)

    def _check_isolation(after: bytes, out_len: int) -> bool:
        if spec.scratch_len > 0:
            scratch_bytes = spec.scratch_len * elem_stride(spec.scratch_elem_type)
            return (
                after[:ARENA_BASE_ADDR] == mem_bytes[:ARENA_BASE_ADDR]
                and after[ARENA_BASE_ADDR + out_len : SCRATCH_BASE]
                == mem_bytes[ARENA_BASE_ADDR + out_len : SCRATCH_BASE]
                and after[SCRATCH_BASE + scratch_bytes : EXTENDED_ARENA_MEM_BYTES]
                == mem_bytes[SCRATCH_BASE + scratch_bytes : EXTENDED_ARENA_MEM_BYTES]
            )
        return (after[:ARENA_BASE_ADDR] == mem_bytes[:ARENA_BASE_ADDR]) and (
            after[ARENA_BASE_ADDR + out_len :] == mem_bytes[ARENA_BASE_ADDR + out_len :]
        )

    if prefer_native:
        arena = _try_get_compiled_arena(mod)
        if arena is not None:
            nargs: list[Any] = [IN_BASE, len(arr), ARENA_BASE_ADDR]
            if spec.n_scalars == 1:
                nargs.append(float(_f32_round(float(s0))) if sc_t == "f32" else _i32(int(s0)))
            if spec.has_second_input:
                nargs.extend([IN2_BASE, len(b_list)])
            if spec.scratch_len > 0:
                nargs.append(SCRATCH_BASE)
            try:
                ret_v, after = arena.run(nargs, mem_bytes, mem_len, "run", fuel, None)
            except Exception as exc:
                return {
                    "ok": False,
                    "error": str(exc),
                    "ret": None,
                    "out_bytes": b"",
                    "isolation_ok": False,
                }
            if len(after) != mem_len:
                return {
                    "ok": True,
                    "ret": ret_v,
                    "out_bytes": b"",
                    "isolation_ok": False,
                    "error": "mem_len_mismatch",
                }
            if spec.output_mode == "slice":
                out_len = int(ret_v) * elem_stride(spec.out_elem_type)
            elif spec.output_mode == "record":
                out_len = 4 * len(spec.record_types)
            elif spec.output_mode == "result_i32":
                out_len = 8
            else:
                out_len = 0
            out_bytes = after[ARENA_BASE_ADDR : ARENA_BASE_ADDR + out_len]
            iso_ok = _check_isolation(after, out_len)
            return {"ok": True, "ret": ret_v, "out_bytes": out_bytes, "isolation_ok": iso_ok}

    targs: list[dict[str, Any]] = [
        {"type": "i32", "value": IN_BASE},
        {"type": "i32", "value": len(arr)},
        {"type": "i32", "value": ARENA_BASE_ADDR},
    ]
    if spec.n_scalars == 1:
        targs.append(
            {
                "type": sc_t,
                "value": float(_f32_round(float(s0))) if sc_t == "f32" else _i32(int(s0)),
            }
        )
    if spec.has_second_input:
        targs.extend(
            [
                {"type": "i32", "value": IN2_BASE},
                {"type": "i32", "value": len(b_list)},
            ]
        )
    if spec.scratch_len > 0:
        targs.append({"type": "i32", "value": SCRATCH_BASE})
    res = mc.run(
        ir=mod,
        typed_args=targs,
        export="run",
        fuel=fuel,
        memory_hex=mem_bytes.hex(),
        read_memory_offset=0,
        read_memory_len=mem_len,
    )
    if not res.get("ok"):
        return {
            "ok": False,
            "error": res.get("error", "wasm_error"),
            "ret": None,
            "out_bytes": b"",
            "isolation_ok": False,
        }
    ret_v = res.get("result_i32")
    if ret_v is None and isinstance(res.get("result_scalar"), dict):
        ret_v = res["result_scalar"].get("value")
    after = bytes.fromhex(res.get("memory_out_hex") or "")
    if len(after) != mem_len:
        return {
            "ok": True,
            "ret": ret_v,
            "out_bytes": b"",
            "isolation_ok": False,
            "error": "mem_len_mismatch",
        }

    if spec.output_mode == "slice":
        out_len = int(ret_v) * elem_stride(spec.out_elem_type)
    elif spec.output_mode == "record":
        out_len = 4 * len(spec.record_types)
    elif spec.output_mode == "result_i32":
        out_len = 8
    else:
        out_len = 0

    out_bytes = after[ARENA_BASE_ADDR : ARENA_BASE_ADDR + out_len]
    # Strict guard-band isolation across all 0xA5 canary bands.
    iso_ok = _check_isolation(after, out_len)
    return {"ok": True, "ret": ret_v, "out_bytes": out_bytes, "isolation_ok": iso_ok}


def parse_python_arena_ir(
    raw_text: str,
    elem_type: str,
    output_mode: str,
    *,
    out_elem_type: str | None = None,
    has_second_input: bool | None = None,
    b_elem_type: str = "",
) -> tuple[ArenaMicroIRSpec | None, str]:
    """Compile compact Python-subset `def kernel(a, n[, b, m][, s0]):` into `ArenaMicroIRSpec`."""
    txt = str(raw_text or "").strip()
    if not txt:
        return None, "empty_output"
    if output_mode not in _OUTPUT_MODES:
        return None, f"bad_output_mode:{output_mode}"
    if b_elem_type not in ("", "i32", "u8", "f32"):
        return None, f"bad_b_elem_type:{b_elem_type}"
    m_fence = re.search(r"```(?:python|py)?\s*\n(.*?)```", txt, flags=re.I | re.S)
    if m_fence:
        txt = m_fence.group(1).strip()
    if txt.upper().startswith("ABSTAIN") or txt.upper().startswith("AMBIGUOUS:"):
        return None, "abstain"
    if re.search(r"^\s*(?:import|from)\s+[A-Za-z_]", txt, flags=re.M):
        return None, "py_disallowed:Import"
    try:
        tree = ast.parse(txt, mode="exec")
    except SyntaxError as exc:
        return None, f"py_syntax_error:{exc.msg}"
    if len(tree.body) != 1 or not isinstance(tree.body[0], ast.FunctionDef):
        return None, "expected_single_def"
    fn = tree.body[0]
    args = [a.arg for a in fn.args.args]
    arr_nm = args[0] if len(args) >= 1 else "a"
    n_nm = args[1] if len(args) >= 2 else "n"
    use_b = len(args) >= 4 if has_second_input is None else bool(has_second_input)
    if use_b:
        b_nm = args[2] if len(args) >= 3 else "b"
        m_nm = args[3] if len(args) >= 4 else "m"
        s0_nm = args[4] if len(args) >= 5 else "s0"
    else:
        b_nm = ""
        m_nm = ""
        s0_nm = args[2] if len(args) >= 3 else "s0"

    # Pre-detect optional single fixed scratch buffer declaration `buf = [0] * K` before loops.
    buf_nm = ""
    scratch_len = 0
    scratch_et = "i32"
    buf_decl_nodes: set[int] = set()
    for st in fn.body:
        if isinstance(st, (ast.For, ast.While)):
            break
        if (
            isinstance(st, ast.Assign)
            and len(st.targets) == 1
            and isinstance(st.targets[0], ast.Name)
            and isinstance(st.value, ast.BinOp)
            and isinstance(st.value.op, ast.Mult)
        ):
            left_n, right_n = st.value.left, st.value.right
            lst_n: ast.List | None = None
            k_n: ast.expr | None = None
            if isinstance(left_n, ast.List) and len(left_n.elts) == 1:
                lst_n, k_n = left_n, right_n
            elif isinstance(right_n, ast.List) and len(right_n.elts) == 1:
                lst_n, k_n = right_n, left_n
            if lst_n is not None and k_n is not None:
                el0 = lst_n.elts[0]
                if not (
                    isinstance(el0, ast.Constant)
                    and not isinstance(el0.value, bool)
                    and el0.value in (0, 0.0)
                ):
                    return None, "scratch_init_must_be_zero"
                if not (
                    isinstance(k_n, ast.Constant)
                    and not isinstance(k_n.value, bool)
                    and isinstance(k_n.value, int)
                ):
                    return None, "scratch_len_must_be_const"
                k_val = int(k_n.value)
                if not (1 <= k_val <= MAX_SCRATCH_ELEMS):
                    return None, f"bad_scratch_len:{k_val}"
                if buf_nm:
                    return None, "multiple_scratch_buffers_disallowed"
                cand_nm = st.targets[0].id
                if (cand_nm == s0_nm and cand_nm == "buf") or (
                    len(args) == 5 and args[4] == cand_nm
                ):
                    s0_nm = ""
                if cand_nm in (arr_nm, n_nm, b_nm, m_nm, s0_nm, "out"):
                    return None, f"bad_scratch_name:{cand_nm}"
                buf_nm = cand_nm
                scratch_len = k_val
                scratch_et = "f32" if isinstance(el0.value, float) else "i32"
                buf_decl_nodes.add(id(st))

    if (
        not buf_nm
        and s0_nm == "buf"
        and any(
            isinstance(nd, ast.Subscript)
            and isinstance(nd.value, ast.Name)
            and nd.value.id == "buf"
            for nd in ast.walk(fn)
        )
    ):
        buf_nm = "buf"
        scratch_len = 64
        scratch_et = "f32" if elem_type == "f32" else "i32"
        s0_nm = ""

    for nd in ast.walk(tree):
        if isinstance(nd, _PY_UNSAFE):
            return None, f"py_disallowed:{nd.__class__.__name__}"
        if isinstance(nd, ast.Assign):
            for t in nd.targets:
                if isinstance(t, ast.Subscript) and not (
                    buf_nm and isinstance(t.value, ast.Name) and t.value.id == buf_nm
                ):
                    return None, "py_memory_write_disallowed"
        if (
            isinstance(nd, ast.AugAssign)
            and isinstance(nd.target, ast.Subscript)
            and not (
                buf_nm and isinstance(nd.target.value, ast.Name) and nd.target.value.id == buf_nm
            )
        ):
            return None, "py_memory_write_disallowed"

    b_et_eff = b_elem_type if b_elem_type else elem_type
    sc_t = "f32" if elem_type == "f32" else "i32"
    b_sc_t = "f32" if b_et_eff == "f32" else "i32"
    buf_sc_t = "f32" if scratch_et == "f32" else "i32"
    uses_s0 = bool(s0_nm) and any(
        isinstance(nd, ast.Name) and nd.id == s0_nm and isinstance(nd.ctx, ast.Load)
        for nd in ast.walk(fn)
    )
    n_sc = 1 if uses_s0 else 0
    oet = out_elem_type or elem_type
    has_top_while = any(isinstance(nd, ast.While) for nd in fn.body)
    has_top_for = any(isinstance(nd, ast.For) for nd in fn.body)
    rename_map: dict[str, str] = {"i": "_wi"} if (has_top_while and not has_top_for) else {}
    reserved_var_names = {arr_nm, n_nm, s0_nm, "out"}
    if use_b:
        reserved_var_names.update((b_nm, m_nm))
    if buf_nm:
        reserved_var_names.add(buf_nm)

    var_order: list[str] = []
    var_types: dict[str, str] = {}
    var_inits: dict[str, Expr] = {}
    guards: list[ArenaGuard] = []
    passes: list[ArenaPass] = []
    pre_stmts: list[Stmt] = []
    uses_len_out = output_mode == "slice" and any(
        isinstance(nd, ast.Call)
        and isinstance(nd.func, ast.Name)
        and nd.func.id == "len"
        and len(nd.args) == 1
        and isinstance(nd.args[0], ast.Name)
        and nd.args[0].id == "out"
        for nd in ast.walk(fn)
    )
    if uses_len_out:
        var_order.append("_olen")
        var_types["_olen"] = "i32"
        var_inits["_olen"] = 0

    class _Err(Exception):
        pass

    # Pre-scan f32 variable promotions
    promoted_f32: set[str] = set()

    def _may_f(nd: ast.AST) -> bool:
        if isinstance(nd, ast.Constant) and isinstance(nd.value, float):
            return True
        if isinstance(nd, ast.Name):
            return (nd.id == s0_nm and sc_t == "f32") or (nd.id in promoted_f32)
        if isinstance(nd, ast.Subscript) and isinstance(nd.value, ast.Name):
            if nd.value.id == arr_nm:
                return sc_t == "f32"
            if use_b and nd.value.id == b_nm:
                return b_sc_t == "f32"
            if buf_nm and nd.value.id == buf_nm:
                return buf_sc_t == "f32"
        if isinstance(nd, ast.BinOp):
            return _may_f(nd.left) or _may_f(nd.right)
        if isinstance(nd, ast.Call) and isinstance(nd.func, ast.Name):
            if nd.func.id in ("float", "sqrt"):
                return True
            if nd.func.id in ("min", "max", "abs"):
                return any(_may_f(x) for x in nd.args)
        if isinstance(nd, ast.IfExp):
            return _may_f(nd.body) or _may_f(nd.orelse)
        return False

    for _ in range(6):
        ch = False
        for nd in ast.walk(fn):
            if isinstance(nd, ast.Assign) and all(isinstance(t, ast.Name) for t in nd.targets):
                if _may_f(nd.value):
                    for t in nd.targets:
                        if isinstance(t, ast.Name):
                            vn = t.id
                            if vn not in reserved_var_names and vn not in promoted_f32:
                                promoted_f32.add(vn)
                                ch = True
            elif isinstance(nd, (ast.AnnAssign, ast.AugAssign)) and isinstance(nd.target, ast.Name):
                vn = nd.target.id
                if (
                    nd.value is not None
                    and vn not in reserved_var_names
                    and vn not in promoted_f32
                    and _may_f(nd.value)
                ):
                    promoted_f32.add(vn)
                    ch = True
        if not ch:
            break

    def _pair(e1: Expr, t1: str, e2: Expr, t2: str) -> tuple[Expr, Expr, str]:
        if t1 == t2:
            return e1, e2, t1
        if t1 == "f32" and isinstance(e2, int):
            return e1, float(e2), "f32"
        if t2 == "f32" and isinstance(e1, int):
            return float(e1), e2, "f32"
        if t1 == "f32":
            return e1, ["to_f32", e2], "f32"
        return ["to_f32", e1], e2, "f32"

    def _ce(nd: ast.expr, iv: str | None) -> tuple[Expr, str]:
        if isinstance(nd, ast.Constant):
            if isinstance(nd.value, bool):
                return (1 if nd.value else 0), "i32"
            if isinstance(nd.value, int):
                return int(nd.value), "i32"
            if isinstance(nd.value, float):
                return float(nd.value), "f32"
            raise _Err(f"bad_const:{type(nd.value).__name__}")
        if isinstance(nd, ast.Name):
            if nd.id == n_nm:
                return "n", "i32"
            if use_b and nd.id == m_nm:
                return "m", "i32"
            if iv is not None and nd.id == iv:
                return "i", "i32"
            if nd.id == s0_nm and uses_s0:
                return "s0", sc_t
            rid = rename_map.get(nd.id, nd.id)
            if rid in var_types:
                return rid, var_types[rid]
            raise _Err(f"undef:{nd.id}")
        if isinstance(nd, ast.Subscript) and isinstance(nd.value, ast.Name):
            tgt_nm = nd.value.id
            sl = nd.slice
            if isinstance(sl, ast.Slice):
                raise _Err("py_slice_unsupported_use_range_loop")
            if tgt_nm == arr_nm:
                if isinstance(sl, ast.Constant) and sl.value == 0:
                    return "a[0]", sc_t
                if iv is not None and isinstance(sl, ast.Name) and sl.id == iv:
                    return "a[i]", sc_t
                if (
                    iv is not None
                    and isinstance(sl, ast.BinOp)
                    and isinstance(sl.left, ast.Name)
                    and sl.left.id == iv
                    and isinstance(sl.right, ast.Constant)
                    and sl.right.value == 1
                ):
                    if isinstance(sl.op, ast.Sub):
                        return "a[i-1]", sc_t
                    if isinstance(sl.op, ast.Add):
                        return "a[i+1]", sc_t
                idx_e, idx_t = _ce(sl, iv)
                if idx_t == "i32":
                    return ["at", idx_e], sc_t
                raise _Err("bad_subscript")
            if use_b and tgt_nm == b_nm:
                idx_e, idx_t = _ce(sl, iv)
                if idx_t == "i32":
                    return ["at_b", idx_e], b_sc_t
                raise _Err("bad_b_subscript")
            if buf_nm and tgt_nm == buf_nm:
                idx_e, idx_t = _ce(sl, iv)
                if idx_t == "i32":
                    return ["buf_get", idx_e], buf_sc_t
                raise _Err("bad_buf_subscript")
        if isinstance(nd, ast.Slice):
            raise _Err("py_slice_unsupported_use_range_loop")
        if isinstance(nd, ast.UnaryOp):
            if isinstance(nd.op, ast.USub):
                if isinstance(nd.operand, ast.Constant) and not isinstance(nd.operand.value, bool):
                    if isinstance(nd.operand.value, int):
                        return -int(nd.operand.value), "i32"
                    if isinstance(nd.operand.value, float):
                        return -float(nd.operand.value), "f32"
                e1, t1 = _ce(nd.operand, iv)
                return ["neg", e1], t1
            if isinstance(nd.op, ast.UAdd):
                return _ce(nd.operand, iv)
            if isinstance(nd.op, ast.Invert):
                e1, t1 = _ce(nd.operand, iv)
                if t1 != "i32":
                    raise _Err("bad_invert_f32")
                return ["xor", e1, -1], "i32"
            if isinstance(nd.op, ast.Not):
                e1, _ = _ce(nd.operand, iv)
                return ["lnot", e1], "i32"
        if isinstance(nd, ast.BinOp):
            if isinstance(nd.op, ast.Pow):
                if (
                    isinstance(nd.right, ast.Constant)
                    and not isinstance(nd.right.value, bool)
                    and nd.right.value in (2, 3)
                ):
                    e1, t1 = _ce(nd.left, iv)
                    if nd.right.value == 2:
                        return ["mul", e1, e1], t1
                    return ["mul", ["mul", e1, e1], e1], t1
                raise _Err("bad_binop:Pow_unsupported")
            op_n = _BIN_MAP.get(type(nd.op))
            if op_n is None:
                raise _Err(f"bad_binop:{type(nd.op).__name__}_unsupported")
            e1, t1 = _ce(nd.left, iv)
            e2, t2 = _ce(nd.right, iv)
            e1, e2, rt = _pair(e1, t1, e2, t2)
            return [op_n, e1, e2], rt
        if isinstance(nd, ast.BoolOp):
            lop = "land" if isinstance(nd.op, ast.And) else "lor"
            ae, _ = _ce(nd.values[0], iv)
            for v in nd.values[1:]:
                ve, _ = _ce(v, iv)
                ae = [lop, ae, ve]
            return ae, "i32"
        if isinstance(nd, ast.Compare):
            prev = nd.left
            parts: list[Expr] = []
            for cop, comp in zip(nd.ops, nd.comparators, strict=True):
                cn = _CMP_MAP.get(type(cop))
                if cn is None:
                    raise _Err(f"bad_cmp:{type(cop).__name__}_use_explicit_loop")
                e1, t1 = _ce(prev, iv)
                e2, t2 = _ce(comp, iv)
                e1, e2, _ = _pair(e1, t1, e2, t2)
                parts.append([cn, e1, e2])
                prev = comp
            out_c = parts[0]
            for pt in parts[1:]:
                out_c = ["land", out_c, pt]
            return out_c, "i32"
        if isinstance(nd, ast.IfExp):
            ce, _ = _ce(nd.test, iv)
            te, tt = _ce(nd.body, iv)
            fe, ft = _ce(nd.orelse, iv)
            te, fe, rt = _pair(te, tt, fe, ft)
            return ["select", ce, te, fe], rt
        if isinstance(nd, ast.Call) and isinstance(nd.func, ast.Name):
            fid = nd.func.id
            if fid == "len" and len(nd.args) == 1 and isinstance(nd.args[0], ast.Name):
                if nd.args[0].id == arr_nm:
                    return "n", "i32"
                if use_b and nd.args[0].id == b_nm:
                    return "m", "i32"
                if buf_nm and nd.args[0].id == buf_nm:
                    return scratch_len, "i32"
                if nd.args[0].id == "out" and uses_len_out:
                    return "_olen", "i32"
            if fid == "abs" and len(nd.args) == 1:
                e1, t1 = _ce(nd.args[0], iv)
                return ["abs", e1], t1
            if fid in ("min", "max") and len(nd.args) >= 2:
                acc_e, acc_t = _ce(nd.args[0], iv)
                for arg in nd.args[1:]:
                    e2, t2 = _ce(arg, iv)
                    acc_e, e2, acc_t = _pair(acc_e, acc_t, e2, t2)
                    acc_e = [fid, acc_e, e2]
                return acc_e, acc_t
            if fid == "bool" and len(nd.args) == 1:
                e1, t1 = _ce(nd.args[0], iv)
                return ["ne", e1, 0.0 if t1 == "f32" else 0], "i32"
            if fid == "float" and len(nd.args) == 1:
                arg0 = nd.args[0]
                if isinstance(arg0, ast.Constant) and isinstance(arg0.value, str):
                    sval = arg0.value.strip().lower()
                    if sval in ("inf", "+inf", "infinity", "+infinity"):
                        return 3.4028234e38, "f32"
                    if sval in ("-inf", "-infinity"):
                        return -3.4028234e38, "f32"
                e1, t1 = _ce(arg0, iv)
                return (e1, "f32") if t1 == "f32" else (["to_f32", e1], "f32")
            if fid == "int" and len(nd.args) == 1:
                e1, t1 = _ce(nd.args[0], iv)
                return (e1, "i32") if t1 == "i32" else (["to_i32", e1], "i32")
        if isinstance(nd, ast.Call):
            if isinstance(nd.func, ast.Name):
                raise _Err(f"unsupported_call:{nd.func.id}_use_loops_and_buf")
            if isinstance(nd.func, ast.Attribute):
                raise _Err(f"unsupported_method:{nd.func.attr}_use_buf_or_out_append")
        raise _Err(f"bad_expr:{nd.__class__.__name__}")

    def _ce_ret(nd: ast.expr, iv: str | None = None) -> tuple[Expr, str, tuple[str, ...]]:
        if output_mode == "result_i32":
            if (
                isinstance(nd, ast.Call)
                and isinstance(nd.func, ast.Name)
                and nd.func.id in ("ok", "err")
                and len(nd.args) == 1
            ):
                ve, _ = _ce(nd.args[0], iv)
                return [nd.func.id, ve], "i32", ()
            raise _Err("expected_ok_or_err_return")
        if output_mode == "record":
            if isinstance(nd, ast.Tuple) and 2 <= len(nd.elts) <= MAX_RECORD_FIELDS:
                elts: list[Expr] = []
                rts: list[str] = []
                for el in nd.elts:
                    ve, vt = _ce(el, iv)
                    elts.append(ve)
                    rts.append(vt)
                return ["tuple", *elts], "i32", tuple(rts)
            raise _Err("expected_tuple_return")
        ve, vt = _ce(nd, iv)
        return ve, vt, ()

    def _decl(nm: str, vt: str, init_e: Expr) -> None:
        if nm not in var_types:
            var_order.append(nm)
            var_types[nm] = vt
            var_inits[nm] = init_e

    def _decode_iter_source(
        it: ast.expr,
        iv: str | None = None,
    ) -> tuple[str, int, int, Expr | None, Expr | None, str | None, str | None]:
        """Return `(kind, s_i, e_i, st_expr, bd_expr, elem_src, elem_t)`.

        `kind == "range"` for `range(...)`, or `"seq"` for `a`, `b`, `a[:hi]`, `b[:hi]`,
        `buf[:hi]`.
        """
        if (
            isinstance(it, ast.Call)
            and isinstance(it.func, ast.Name)
            and it.func.id == "range"
            and len(it.args) in (1, 2)
        ):
            s_i, e_i = 0, 0
            st_expr: Expr | None = None
            bd_expr: Expr | None = None
            if len(it.args) == 2:
                if (
                    isinstance(it.args[0], ast.Constant)
                    and not isinstance(it.args[0].value, bool)
                    and isinstance(it.args[0].value, int)
                    and it.args[0].value in (0, 1)
                ):
                    s_i = int(it.args[0].value)
                else:
                    se_v, se_t = _ce(it.args[0], iv)
                    if se_t != "i32":
                        raise _Err("for_start_not_i32")
                    st_expr = se_v
            hi_n = it.args[-1]
            is_simple_n = isinstance(hi_n, ast.Name) and hi_n.id == n_nm
            is_simple_n_m1 = (
                isinstance(hi_n, ast.BinOp)
                and isinstance(hi_n.op, ast.Sub)
                and isinstance(hi_n.left, ast.Name)
                and hi_n.left.id == n_nm
                and isinstance(hi_n.right, ast.Constant)
                and not isinstance(hi_n.right.value, bool)
                and hi_n.right.value == 1
            )
            is_len_n = (
                isinstance(hi_n, ast.Call)
                and isinstance(hi_n.func, ast.Name)
                and hi_n.func.id == "len"
                and len(hi_n.args) == 1
                and isinstance(hi_n.args[0], ast.Name)
                and hi_n.args[0].id == arr_nm
            )
            if is_simple_n or is_len_n:
                e_i = 0
            elif is_simple_n_m1:
                e_i = -1
            else:
                be_v, be_t = _ce(hi_n, iv)
                if be_t != "i32":
                    raise _Err("for_bound_not_i32")
                bd_expr = be_v
            return ("range", s_i, e_i, st_expr, bd_expr, None, None)
        if isinstance(it, ast.Name):
            if it.id == arr_nm:
                return ("seq", 0, 0, None, None, "a", sc_t)
            if use_b and it.id == b_nm:
                return ("seq", 0, 0, None, "m", "b", b_sc_t)
            if buf_nm and it.id == buf_nm:
                return ("seq", 0, 0, None, scratch_len, "buf", buf_sc_t)
        if (
            isinstance(it, ast.Subscript)
            and isinstance(it.value, ast.Name)
            and isinstance(it.slice, ast.Slice)
            and it.slice.step is None
        ):
            st_slice = 0
            st_expr_s: Expr | None = None
            if it.slice.lower is not None:
                se_v, se_t = _ce(it.slice.lower, iv)
                if se_t != "i32":
                    raise _Err("for_start_not_i32")
                if isinstance(se_v, int) and se_v in (0, 1):
                    st_slice = se_v
                else:
                    st_expr_s = se_v
            hi_expr_s: Expr | None = None
            if it.slice.upper is not None:
                be_v, be_t = _ce(it.slice.upper, iv)
                if be_t != "i32":
                    raise _Err("for_bound_not_i32")
                hi_expr_s = be_v
            if it.value.id == arr_nm:
                eff_hi_a: Expr | None = ["min", hi_expr_s, "n"] if hi_expr_s is not None else None
                return ("seq", st_slice, 0, st_expr_s, eff_hi_a, "a", sc_t)
            if use_b and it.value.id == b_nm:
                eff_hi_b: Expr = ["min", hi_expr_s, "m"] if hi_expr_s is not None else "m"
                return ("seq", st_slice, 0, st_expr_s, eff_hi_b, "b", b_sc_t)
            if buf_nm and it.value.id == buf_nm:
                eff_hi_buf: Expr = (
                    ["min", hi_expr_s, scratch_len] if hi_expr_s is not None else scratch_len
                )
                return ("seq", st_slice, 0, st_expr_s, eff_hi_buf, "buf", buf_sc_t)
        raise _Err("bad_for")

    def _is_buf_sub(tgt: ast.expr) -> bool:
        return bool(
            isinstance(tgt, ast.Subscript)
            and buf_nm
            and isinstance(tgt.value, ast.Name)
            and tgt.value.id == buf_nm
        )

    def _emit_assign_target(
        tgt: ast.expr, ev_e: Expr, vt: str, iv: str | None, top_init: bool
    ) -> list[Stmt]:
        if isinstance(tgt, ast.Name):
            vn = rename_map.get(tgt.id, tgt.id)
            if tgt.id in promoted_f32 and vt == "i32":
                ev_e, vt = (
                    (float(ev_e), "f32") if isinstance(ev_e, int) else (["to_f32", ev_e], "f32")
                )
            if vn not in var_types:
                if top_init and not pre_stmts:
                    _decl(vn, vt, ev_e)
                    return []
                _decl(vn, vt, 0.0 if vt == "f32" else 0)
            elif var_types[vn] == "f32" and vt == "i32":
                ev_e = float(ev_e) if isinstance(ev_e, int) else ["to_f32", ev_e]
            return [{"op": "set", "var": vn, "expr": ev_e}]
        if isinstance(tgt, ast.Subscript) and _is_buf_sub(tgt):
            ie, it = _ce(tgt.slice, iv)
            if it != "i32":
                raise _Err("bad_buf_idx")
            if buf_sc_t == "f32" and vt == "i32":
                ev_e = float(ev_e) if isinstance(ev_e, int) else ["to_f32", ev_e]
            elif buf_sc_t == "i32" and vt == "f32":
                ev_e = ["to_i32", ev_e]
            return [{"op": "buf_set", "index": ie, "expr": ev_e}]
        raise _Err("bad_stmt:Assign")

    def _cs(
        stmts: list[ast.stmt],
        iv: str | None,
        top_init: bool = False,
        *,
        in_loop: bool = False,
        in_inner: bool = False,
    ) -> list[Stmt]:
        out: list[Stmt] = []
        for st in stmts:
            if isinstance(st, ast.Pass):
                continue
            if (
                isinstance(st, ast.AnnAssign)
                and st.value is not None
                and isinstance(st.target, ast.Name)
            ):
                ve, vt = _ce(st.value, iv)
                out.extend(_emit_assign_target(st.target, ve, vt, iv, top_init))
                continue
            if (
                isinstance(st, ast.Assign)
                and len(st.targets) >= 2
                and all(isinstance(t, ast.Name) or _is_buf_sub(t) for t in st.targets)
            ):
                ve, vt = _ce(st.value, iv)
                tn = f"_ch_{len(var_order)}"
                _decl(tn, vt, 0.0 if vt == "f32" else 0)
                out.append({"op": "set", "var": tn, "expr": ve})
                for tgt in st.targets:
                    out.extend(_emit_assign_target(tgt, tn, vt, iv, False))
                continue
            if isinstance(st, ast.Assign) and len(st.targets) == 1 and _is_buf_sub(st.targets[0]):
                buf_tgt = st.targets[0]
                assert isinstance(buf_tgt, ast.Subscript)
                ie, it = _ce(buf_tgt.slice, iv)
                if it != "i32":
                    raise _Err("bad_buf_idx")
                ve, vt = _ce(st.value, iv)
                if buf_sc_t == "f32" and vt == "i32":
                    ve = float(ve) if isinstance(ve, int) else ["to_f32", ve]
                elif buf_sc_t == "i32" and vt == "f32":
                    ve = ["to_i32", ve]
                out.append({"op": "buf_set", "index": ie, "expr": ve})
                continue
            if isinstance(st, ast.AugAssign) and _is_buf_sub(st.target):
                buf_atgt = st.target
                assert isinstance(buf_atgt, ast.Subscript)
                ie, it = _ce(buf_atgt.slice, iv)
                if it != "i32":
                    raise _Err("bad_buf_idx")
                op_n = _BIN_MAP.get(type(st.op))
                if op_n is None:
                    raise _Err("bad_augop")
                ve, vt = _ce(st.value, iv)
                if buf_sc_t == "f32" and vt == "i32":
                    ve = float(ve) if isinstance(ve, int) else ["to_f32", ve]
                elif buf_sc_t == "i32" and vt == "f32":
                    ve = ["to_i32", ve]
                out.append({"op": "buf_set", "index": ie, "expr": [op_n, ["buf_get", ie], ve]})
                continue
            if (
                isinstance(st, ast.Assign)
                and len(st.targets) == 1
                and isinstance(st.targets[0], (ast.Tuple, ast.List))
                and isinstance(st.value, (ast.Tuple, ast.List))
                and len(st.targets[0].elts) == len(st.value.elts)
                and len(st.targets[0].elts) >= 2
                and all(isinstance(t, ast.Name) or _is_buf_sub(t) for t in st.targets[0].elts)
            ):
                t_nodes = st.targets[0].elts
                has_buf_tgt = any(isinstance(t, ast.Subscript) for t in t_nodes)
                rhs_vals = [_ce(v, iv) for v in st.value.elts]
                rhs_names = {
                    nd.id for v in st.value.elts for nd in ast.walk(v) if isinstance(nd, ast.Name)
                }
                need_snap = has_buf_tgt or any(
                    isinstance(t, ast.Name) and t.id in rhs_names for t in t_nodes
                )
                tmp_vals: list[tuple[Expr, str]] = []
                idx_snaps: dict[int, Expr] = {}
                if need_snap:
                    for idx_t, (ve, vt) in enumerate(rhs_vals):
                        tn = f"_tu_{len(var_order)}_{idx_t}"
                        _decl(tn, vt, 0.0 if vt == "f32" else 0)
                        out.append({"op": "set", "var": tn, "expr": ve})
                        tmp_vals.append((tn, vt))
                    for idx_t, tnode in enumerate(t_nodes):
                        if isinstance(tnode, ast.Subscript):
                            ie, it = _ce(tnode.slice, iv)
                            if it != "i32":
                                raise _Err("bad_buf_idx")
                            ti_n = f"_tui_{len(var_order)}_{idx_t}"
                            _decl(ti_n, "i32", 0)
                            out.append({"op": "set", "var": ti_n, "expr": ie})
                            idx_snaps[idx_t] = ti_n
                else:
                    tmp_vals = rhs_vals
                for idx_t, (tnode, (ev_e, vt)) in enumerate(zip(t_nodes, tmp_vals, strict=True)):
                    if isinstance(tnode, ast.Subscript):
                        val_e = ev_e
                        if buf_sc_t == "f32" and vt == "i32":
                            val_e = float(val_e) if isinstance(val_e, int) else ["to_f32", val_e]
                        elif buf_sc_t == "i32" and vt == "f32":
                            val_e = ["to_i32", val_e]
                        out.append({"op": "buf_set", "index": idx_snaps[idx_t], "expr": val_e})
                    else:
                        out.extend(
                            _emit_assign_target(tnode, ev_e, vt, iv, top_init and not need_snap)
                        )
                continue
            if (
                isinstance(st, ast.Assign)
                and len(st.targets) == 1
                and isinstance(st.targets[0], ast.Name)
            ):
                if (
                    output_mode == "slice"
                    and st.targets[0].id == "out"
                    and isinstance(st.value, ast.List)
                    and not st.value.elts
                ):
                    continue
                ve, vt = _ce(st.value, iv)
                out.extend(_emit_assign_target(st.targets[0], ve, vt, iv, top_init))
            elif isinstance(st, ast.AugAssign) and isinstance(st.target, ast.Name):
                vn = rename_map.get(st.target.id, st.target.id)
                if vn not in var_types:
                    raise _Err(f"undef:{st.target.id}")
                op_n = _BIN_MAP.get(type(st.op))
                if op_n is None:
                    raise _Err("bad_augop")
                ve, vt = _ce(st.value, iv)
                if var_types[vn] == "f32" and vt == "i32":
                    ve = float(ve) if isinstance(ve, int) else ["to_f32", ve]
                out.append({"op": "set", "var": vn, "expr": [op_n, vn, ve]})
            elif isinstance(st, ast.For):
                if not in_loop or in_inner:
                    raise _Err("nested_loop_too_deep" if in_inner else "nested_for_invalid")
                if st.orelse:
                    raise _Err("for_else_unsupported")
                iter_n = st.iter
                if not isinstance(st.target, ast.Name):
                    raise _Err("bad_for_inner")
                in_raw = st.target.id
                if (
                    isinstance(iter_n, ast.Call)
                    and isinstance(iter_n.func, ast.Name)
                    and iter_n.func.id == "range"
                    and len(iter_n.args) in (1, 2)
                ):
                    if in_raw == iv or in_raw in reserved_var_names:
                        raise _Err(f"inner_loop_var_collision:{in_raw}")
                    in_vn = rename_map.get(in_raw, in_raw)
                    if in_vn in ("i", "n", "m", "s0", "out", "buf"):
                        in_vn = f"_iv_{in_raw}"
                        rename_map[in_raw] = in_vn
                    if in_vn not in var_types:
                        _decl(in_vn, "i32", 0)
                    elif var_types[in_vn] != "i32":
                        raise _Err("for_inner_var_not_i32")
                    st_e: Expr = 0
                    if len(iter_n.args) == 2:
                        st_e, st_t = _ce(iter_n.args[0], iv)
                        if st_t != "i32":
                            raise _Err("for_inner_start_not_i32")
                    hi_e, hi_t = _ce(iter_n.args[-1], iv)
                    if hi_t != "i32":
                        raise _Err("for_inner_end_not_i32")
                    ibody = _cs(st.body, iv, in_loop=True, in_inner=True)
                    out.append(
                        {
                            "op": "for_inner",
                            "var": in_vn,
                            "start": st_e,
                            "end": hi_e,
                            "max_steps": MAX_INNER_STEPS,
                            "body": ibody,
                        }
                    )
                else:
                    kind_s, s_si, _e_si, st_se, bd_se, elem_src, elem_t = _decode_iter_source(
                        iter_n, iv=iv
                    )
                    if kind_s != "seq" or elem_src is None or elem_t is None:
                        raise _Err("bad_for_inner")
                    idx_vn = f"_sji_{len(var_order)}"
                    _decl(idx_vn, "i32", 0)
                    elem_vn = rename_map.get(in_raw, in_raw)
                    if elem_vn in ("i", "n", "m", "s0", "out", "buf"):
                        elem_vn = f"_sv_{in_raw}"
                        rename_map[in_raw] = elem_vn
                    _decl(elem_vn, elem_t, 0.0 if elem_t == "f32" else 0)
                    bind_expr: Expr = (
                        ["at", idx_vn]
                        if elem_src == "a"
                        else (["at_b", idx_vn] if elem_src == "b" else ["buf_get", idx_vn])
                    )
                    end_e: Expr = bd_se if bd_se is not None else "n"
                    ibody = [
                        {"op": "set", "var": elem_vn, "expr": bind_expr},
                        *_cs(st.body, iv, in_loop=True, in_inner=True),
                    ]
                    out.append(
                        {
                            "op": "for_inner",
                            "var": idx_vn,
                            "start": st_se if st_se is not None else s_si,
                            "end": end_e,
                            "max_steps": MAX_INNER_STEPS,
                            "body": ibody,
                        }
                    )
            elif isinstance(st, ast.While):
                if not in_loop or in_inner:
                    raise _Err("nested_loop_too_deep" if in_inner else "nested_while_invalid")
                if st.orelse:
                    raise _Err("while_else_unsupported")
                wc_e, wc_t = _ce(st.test, iv)
                if wc_t != "i32":
                    raise _Err("while_inner_cond_not_i32")
                ibody = _cs(st.body, iv, in_loop=True, in_inner=True)
                out.append(
                    {
                        "op": "while_inner",
                        "cond": wc_e,
                        "max_steps": MAX_INNER_STEPS,
                        "body": ibody,
                    }
                )
            elif isinstance(st, ast.Continue):
                out.append({"op": "continue"})
            elif isinstance(st, ast.Break):
                out.append({"op": "break"})
            elif isinstance(st, ast.Return) and st.value is not None:
                re_e, _, _ = _ce_ret(st.value, iv)
                out.append({"op": "ret", "expr": re_e})
            elif (
                isinstance(st, ast.Expr)
                and isinstance(st.value, ast.Call)
                and isinstance(st.value.func, ast.Attribute)
                and isinstance(st.value.func.value, ast.Name)
                and st.value.func.value.id == "out"
                and st.value.func.attr == "append"
                and len(st.value.args) == 1
            ):
                ve, vt = _ce(st.value.args[0], iv)
                want_ot = "f32" if oet == "f32" else "i32"
                if vt != want_ot:
                    ve = (
                        float(ve)
                        if (want_ot == "f32" and isinstance(ve, int))
                        else (["to_f32", ve] if want_ot == "f32" else ["to_i32", ve])
                    )
                out.append({"op": "emit", "expr": ve})
                if uses_len_out:
                    out.append({"op": "set", "var": "_olen", "expr": ["add", "_olen", 1]})
            elif isinstance(st, ast.Expr) and isinstance(st.value, ast.Call):
                if isinstance(st.value.func, ast.Attribute):
                    raise _Err(f"unsupported_method:{st.value.func.attr}_use_buf_or_out_append")
                if isinstance(st.value.func, ast.Name):
                    raise _Err(f"unsupported_call:{st.value.func.id}_use_loops_and_buf")
                raise _Err(f"bad_stmt:{st.__class__.__name__}")
            elif isinstance(st, ast.If):
                ce, _ = _ce(st.test, iv)
                out.append(
                    {
                        "op": "if",
                        "cond": ce,
                        "then": _cs(st.body, iv, in_loop=in_loop, in_inner=in_inner),
                        "else": _cs(st.orelse, iv, in_loop=in_loop, in_inner=in_inner),
                    }
                )
            else:
                raise _Err(f"bad_stmt:{st.__class__.__name__}")
        return out

    try:
        seen_loop = False
        pending: list[ast.stmt] = []
        post_guards: list[ArenaGuard] = []
        ret_node: ast.expr | None = None

        def _flush_pending() -> None:
            nonlocal pending
            if pending and passes:
                ps = _cs(pending, None)
                lp = passes[-1]
                passes[-1] = ArenaPass(
                    start=lp.start,
                    end_offset=lp.end_offset,
                    body=lp.body,
                    post=lp.post + tuple(ps),
                    kind=lp.kind,
                    while_cond=lp.while_cond,
                    max_steps=lp.max_steps,
                    bound_expr=lp.bound_expr,
                    start_expr=lp.start_expr,
                )
                pending = []

        def _append_top_for(
            for_st: ast.For,
            later_stmts: list[ast.stmt],
            guard_var: str | None = None,
        ) -> None:
            nonlocal seen_loop
            _flush_pending()
            seen_loop = True
            if not isinstance(for_st.target, ast.Name):
                raise _Err("bad_for")
            kind_s, s_i, e_i, st_expr, bd_expr, elem_src, elem_t = _decode_iter_source(for_st.iter)
            loop_iv = for_st.target.id
            if kind_s == "seq" and elem_src is not None and elem_t is not None:
                elem_vn = rename_map.get(loop_iv, loop_iv)
                if elem_vn in ("i", "n", "m", "s0", "out", "buf"):
                    elem_vn = f"_sv_{loop_iv}"
                    rename_map[loop_iv] = elem_vn
                _decl(elem_vn, elem_t, 0.0 if elem_t == "f32" else 0)
                bind_expr: Expr = (
                    "a[i]"
                    if elem_src == "a"
                    else (["at_b", "i"] if elem_src == "b" else ["buf_get", "i"])
                )
                loop_body = [
                    {"op": "set", "var": elem_vn, "expr": bind_expr},
                    *_cs(for_st.body, None, in_loop=True),
                ]
            else:
                loop_body = _cs(for_st.body, loop_iv, in_loop=True)
                used_after = any(
                    isinstance(nd, ast.Name) and nd.id == loop_iv and isinstance(nd.ctx, ast.Load)
                    for later in later_stmts
                    for nd in ast.walk(later)
                )
                if used_after and loop_iv not in reserved_var_names:
                    iv_rn = (
                        f"_lv_{loop_iv}"
                        if loop_iv in ("i", "n", "m", "s0", "out", "buf")
                        else rename_map.get(loop_iv, loop_iv)
                    )
                    _decl(iv_rn, "i32", 0)
                    loop_body = [{"op": "set", "var": iv_rn, "expr": "i"}, *loop_body]
                    rename_map[loop_iv] = iv_rn
            if guard_var is not None:
                loop_body = [
                    {
                        "op": "if",
                        "cond": ["lnot", guard_var],
                        "then": [{"op": "break"}],
                        "else": [],
                    },
                    *loop_body,
                ]
            passes.append(
                ArenaPass(
                    start=s_i,
                    end_offset=e_i,
                    body=tuple(loop_body),
                    post=(),
                    bound_expr=bd_expr,
                    start_expr=st_expr,
                )
            )

        for idx_st, st in enumerate(fn.body):
            if id(st) in buf_decl_nodes:
                continue
            if isinstance(st, ast.While):
                if st.orelse:
                    raise _Err("while_else_unsupported")
                _flush_pending()
                seen_loop = True
                wc_e, _ = _ce(st.test, None)
                wb = _cs(st.body, None, in_loop=True)
                passes.append(
                    ArenaPass(0, 0, tuple(wb), (), kind="while", while_cond=wc_e, max_steps=1024)
                )
            elif isinstance(st, ast.For):
                _append_top_for(st, fn.body[idx_st + 1 :])
            elif isinstance(st, ast.If) and any(
                isinstance(x, (ast.For, ast.While)) for x in st.body
            ):
                if any(isinstance(x, (ast.For, ast.While)) for x in st.orelse):
                    raise _Err("if_else_loop_unsupported")
                cond_e, _ = _ce(st.test, None)
                ifc_nm = f"_ifc_{len(var_order)}"
                _decl(ifc_nm, "i32", 0)
                set_flag: Stmt = {"op": "set", "var": ifc_nm, "expr": cond_e}
                if not seen_loop:
                    pre_stmts.append(set_flag)
                else:
                    _flush_pending()
                    lp = passes[-1]
                    passes[-1] = ArenaPass(
                        start=lp.start,
                        end_offset=lp.end_offset,
                        body=lp.body,
                        post=(*lp.post, set_flag),
                        kind=lp.kind,
                        while_cond=lp.while_cond,
                        max_steps=lp.max_steps,
                        bound_expr=lp.bound_expr,
                        start_expr=lp.start_expr,
                    )
                for sub_i, sub_st in enumerate(st.body):
                    if isinstance(sub_st, ast.For):
                        _append_top_for(
                            sub_st,
                            [*st.body[sub_i + 1 :], *fn.body[idx_st + 1 :]],
                            guard_var=ifc_nm,
                        )
                    elif isinstance(sub_st, ast.While):
                        if sub_st.orelse:
                            raise _Err("while_else_unsupported")
                        _flush_pending()
                        seen_loop = True
                        wc_e, _ = _ce(sub_st.test, None)
                        wb = _cs(sub_st.body, None, in_loop=True)
                        passes.append(
                            ArenaPass(
                                0,
                                0,
                                tuple(wb),
                                (),
                                kind="while",
                                while_cond=["land", ifc_nm, wc_e],
                                max_steps=1024,
                            )
                        )
                    else:
                        g_stmts = _cs([sub_st], None)
                        if g_stmts:
                            guarded: Stmt = {
                                "op": "if",
                                "cond": ifc_nm,
                                "then": g_stmts,
                                "else": [],
                            }
                            if not seen_loop:
                                pre_stmts.append(guarded)
                            else:
                                lp = passes[-1]
                                passes[-1] = ArenaPass(
                                    start=lp.start,
                                    end_offset=lp.end_offset,
                                    body=lp.body,
                                    post=(*lp.post, guarded),
                                    kind=lp.kind,
                                    while_cond=lp.while_cond,
                                    max_steps=lp.max_steps,
                                    bound_expr=lp.bound_expr,
                                    start_expr=lp.start_expr,
                                )
                if st.orelse:
                    e_stmts = _cs(st.orelse, None)
                    if e_stmts:
                        g_else: Stmt = {
                            "op": "if",
                            "cond": ["lnot", ifc_nm],
                            "then": e_stmts,
                            "else": [],
                        }
                        if not seen_loop:
                            pre_stmts.append(g_else)
                        else:
                            lp = passes[-1]
                            passes[-1] = ArenaPass(
                                start=lp.start,
                                end_offset=lp.end_offset,
                                body=lp.body,
                                post=(*lp.post, g_else),
                                kind=lp.kind,
                                while_cond=lp.while_cond,
                                max_steps=lp.max_steps,
                                bound_expr=lp.bound_expr,
                                start_expr=lp.start_expr,
                            )
            elif isinstance(st, ast.Return) and st.value is not None:
                ret_node = st.value
                break
            elif (
                not seen_loop
                and not pre_stmts
                and isinstance(st, ast.If)
                and not st.orelse
                and len(st.body) == 1
                and isinstance(st.body[0], ast.Return)
                and st.body[0].value is not None
            ):
                ce, _ = _ce(st.test, None)
                re_e, _, _ = _ce_ret(st.body[0].value)

                def _expr_uses_local(expr: Any, vnames: dict[str, str] = var_types) -> bool:
                    if isinstance(expr, str):
                        return expr in vnames
                    if isinstance(expr, list):
                        return any(_expr_uses_local(x, vnames) for x in expr[1:])
                    return False

                if not _expr_uses_local(ce) and not _expr_uses_local(re_e):
                    guards.append(ArenaGuard(ce, re_e))
                else:
                    pre_stmts.append(
                        {"op": "if", "cond": ce, "then": [{"op": "ret", "expr": re_e}], "else": []}
                    )
            elif not seen_loop:
                pre_stmts.extend(_cs([st], None, top_init=True))
            elif (
                isinstance(st, ast.If)
                and not st.orelse
                and len(st.body) == 1
                and isinstance(st.body[0], ast.Return)
                and st.body[0].value is not None
            ):
                _flush_pending()
                ce, _ = _ce(st.test, None)
                re_e, _, _ = _ce_ret(st.body[0].value)
                post_guards.append(ArenaGuard(ce, re_e))
            else:
                pending.append(st)
        _flush_pending()
        if ret_node is None:
            raise _Err("missing_return")
        ret_e, ret_t, rec_ts = _ce_ret(ret_node)
        spec = ArenaMicroIRSpec(
            elem_type=elem_type,
            output_mode=output_mode,
            ret_type="i32" if output_mode != "scalar" else ret_t,
            n_scalars=n_sc,
            out_elem_type=oet,
            record_types=rec_ts,
            early_returns=tuple(guards),
            vars=tuple((nm, var_types[nm], var_inits[nm]) for nm in var_order),
            passes=tuple(passes),
            return_expr=ret_e,
            post_returns=tuple(post_guards),
            has_second_input=use_b,
            b_elem_type=b_et_eff if use_b else "",
            scratch_len=scratch_len,
            scratch_elem_type=scratch_et,
            pre_stmts=tuple(pre_stmts),
        )
    except _Err as exc:
        return None, str(exc)

    ok, err = validate_arena_micro_ir(spec)
    return (spec, "ok") if ok else (None, err)


def _sym_eval_arena_micro_ir(
    spec: ArenaMicroIRSpec,
    elems: list[Any],
    elems_b: list[Any],
    s0_sym: Any,
    n_len: int,
    m_len: int,
    *,
    max_out_cap: int = 8,
) -> tuple[Any, list[Any], Any] | None:
    """Symbolically evaluate `spec` over Z3 `BitVec(32)` inputs with completeness tracking."""
    import z3  # type: ignore[import-not-found]

    bw = 32
    is_slice_mode = spec.output_mode == "slice"
    out_cap = max_out_cap if is_slice_mode else 0
    z_i = z3.BitVecVal(0, bw)
    z_mask_u8 = z3.BitVecVal(0xFF, bw)
    z3_buf_cap = min(spec.scratch_len, 16)
    buf_is_u8 = spec.scratch_elem_type == "u8"
    out_is_u8 = spec.out_elem_type == "u8"
    sbuf_init = [z_i] * z3_buf_cap
    incomplete_acc: list[Any] = [z3.BoolVal(False)]

    def _mark_inc(cond: Any) -> None:
        incomplete_acc[0] = z3.Or(incomplete_acc[0], cond)

    def _sym_select(arr_syms: list[Any], k_sym: Any) -> Any:
        acc = z_i
        for pos in range(len(arr_syms)):
            acc = z3.If(k_sym == z3.BitVecVal(pos, bw), arr_syms[pos], acc)
        return acc

    def _ev(e: Expr, env: dict[str, Any], sbuf: list[Any], idx: Any, active: Any) -> Any | None:
        if isinstance(e, bool):
            return z3.BitVecVal(1 if e else 0, bw)
        if isinstance(e, int):
            return z3.BitVecVal(e & 0xFFFFFFFF, bw)
        if isinstance(e, float):
            return None
        if isinstance(e, str):
            if e == "n":
                return z3.BitVecVal(n_len, bw)
            if e == "m" and spec.has_second_input:
                return z3.BitVecVal(m_len, bw)
            if e == "i":
                return z3.BitVecVal(idx, bw) if isinstance(idx, int) else idx
            if e == "s0":
                return s0_sym
            if e == "a[0]":
                return elems[0] if n_len > 0 else z_i
            if e == "a[i]":
                return elems[idx] if isinstance(idx, int) else _sym_select(elems, idx)
            if e == "a[i-1]":
                return (
                    elems[idx - 1]
                    if isinstance(idx, int)
                    else _sym_select(elems, idx - z3.BitVecVal(1, bw))
                )
            if e == "a[i+1]":
                return (
                    elems[idx + 1]
                    if isinstance(idx, int)
                    else _sym_select(elems, idx + z3.BitVecVal(1, bw))
                )
            return env[e]
        op = e[0]
        if op == "at":
            k_sym = _ev(e[1], env, sbuf, idx, active)
            if k_sym is None:
                return None
            return _sym_select(elems, k_sym)
        if op == "at_b":
            k_sym = _ev(e[1], env, sbuf, idx, active)
            if k_sym is None:
                return None
            return _sym_select(elems_b, k_sym)
        if op == "buf_get":
            k_sym = _ev(e[1], env, sbuf, idx, active)
            if k_sym is None:
                return None
            if spec.scratch_len > z3_buf_cap:
                _mark_inc(
                    z3.And(
                        active,
                        k_sym >= z3.BitVecVal(z3_buf_cap, bw),
                        k_sym < z3.BitVecVal(spec.scratch_len, bw),
                    )
                )
            return _sym_select(sbuf, k_sym)
        if op == "neg":
            a = _ev(e[1], env, sbuf, idx, active)
            return None if a is None else (-a)
        if op == "abs":
            a = _ev(e[1], env, sbuf, idx, active)
            return None if a is None else z3.If(a < 0, -a, a)
        if op == "lnot":
            a = _ev(e[1], env, sbuf, idx, active)
            return None if a is None else z3.If(a == 0, z3.BitVecVal(1, bw), z_i)
        if op == "select":
            c = _ev(e[1], env, sbuf, idx, active)
            t = _ev(e[2], env, sbuf, idx, active)
            f = _ev(e[3], env, sbuf, idx, active)
            return None if (c is None or t is None or f is None) else z3.If(c != 0, t, f)
        a = _ev(e[1], env, sbuf, idx, active)
        b = _ev(e[2], env, sbuf, idx, active)
        if a is None or b is None:
            return None
        if op == "add":
            return a + b
        if op == "sub":
            return a - b
        if op == "mul":
            return a * b
        if op == "div":
            ovf = z3.And(a == z3.BitVecVal(-2147483648, bw), b == z3.BitVecVal(-1, bw))
            return z3.If(z3.Or(b == 0, ovf), z_i, a / b)
        if op == "rem":
            ovf = z3.And(a == z3.BitVecVal(-2147483648, bw), b == z3.BitVecVal(-1, bw))
            return z3.If(z3.Or(b == 0, ovf), z_i, z3.SRem(a, b))
        if op == "and":
            return a & b
        if op == "or":
            return a | b
        if op == "xor":
            return a ^ b
        if op == "shl":
            return a << (b & 31)
        if op == "shr_s":
            return a >> (b & 31)
        if op == "shr_u":
            return z3.LShR(a, b & 31)
        if op == "min":
            return z3.If(a < b, a, b)
        if op == "max":
            return z3.If(a > b, a, b)
        if op == "eq":
            return z3.If(a == b, z3.BitVecVal(1, bw), z_i)
        if op == "ne":
            return z3.If(a != b, z3.BitVecVal(1, bw), z_i)
        if op == "lt":
            return z3.If(a < b, z3.BitVecVal(1, bw), z_i)
        if op == "le":
            return z3.If(a <= b, z3.BitVecVal(1, bw), z_i)
        if op == "gt":
            return z3.If(a > b, z3.BitVecVal(1, bw), z_i)
        if op == "ge":
            return z3.If(a >= b, z3.BitVecVal(1, bw), z_i)
        if op == "land":
            return z3.If(z3.And(a != 0, b != 0), z3.BitVecVal(1, bw), z_i)
        if op == "lor":
            return z3.If(z3.Or(a != 0, b != 0), z3.BitVecVal(1, bw), z_i)
        return None

    def _enc_ret(
        rv: Expr,
        env: dict[str, Any],
        sbuf: list[Any],
        idx: Any,
        active: Any,
        olen_cur: Any,
        oslots_cur: list[Any],
    ) -> tuple[Any, list[Any]] | None:
        if spec.output_mode == "result_i32":
            assert isinstance(rv, list)
            tag = z3.BitVecVal(0 if rv[0] == "ok" else 1, bw)
            pay = _ev(rv[1], env, sbuf, idx, active)
            return None if pay is None else (tag, [tag, pay])
        if spec.output_mode == "record":
            assert isinstance(rv, list)
            fs: list[Any] = []
            for x in rv[1:]:
                fx = _ev(x, env, sbuf, idx, active)
                if fx is None:
                    return None
                fs.append(fx)
            return (z3.BitVecVal(len(fs), bw), fs)
        if is_slice_mode:
            return (olen_cur, list(oslots_cur))
        v = _ev(rv, env, sbuf, idx, active)
        return None if v is None else (v, [])

    def _sym_stmts(
        stmts: tuple[Stmt, ...] | list[Stmt],
        env: dict[str, Any],
        sbuf: list[Any],
        idx: Any,
        ctrl: dict[str, Any],
        outer_active: Any,
    ) -> tuple[dict[str, Any], list[Any], dict[str, Any]] | None:
        cur_env = dict(env)
        cur_buf = list(sbuf)
        cur_ctrl = dict(ctrl)
        for s in stmts:
            active = z3.And(
                outer_active,
                z3.Not(cur_ctrl["brk"]),
                z3.Not(cur_ctrl["cont"]),
                z3.Not(cur_ctrl["ret_f"]),
            )
            op = s["op"]
            if op == "set":
                ve = _ev(s["expr"], cur_env, cur_buf, idx, active)
                if ve is None:
                    return None
                cur_env[s["var"]] = z3.If(active, ve, cur_env[s["var"]])
            elif op == "buf_set":
                ke = _ev(s["index"], cur_env, cur_buf, idx, active)
                ve = _ev(s["expr"], cur_env, cur_buf, idx, active)
                if ke is None or ve is None:
                    return None
                if spec.scratch_len > z3_buf_cap:
                    _mark_inc(
                        z3.And(
                            active,
                            ke >= z3.BitVecVal(z3_buf_cap, bw),
                            ke < z3.BitVecVal(spec.scratch_len, bw),
                        )
                    )
                masked_v = (ve & z_mask_u8) if buf_is_u8 else ve
                cur_buf = [
                    z3.If(z3.And(active, ke == z3.BitVecVal(pos, bw)), masked_v, cur_buf[pos])
                    for pos in range(z3_buf_cap)
                ]
            elif op == "emit":
                if not is_slice_mode:
                    return None
                ve = _ev(s["expr"], cur_env, cur_buf, idx, active)
                if ve is None:
                    return None
                masked_ev = (ve & z_mask_u8) if out_is_u8 else ve
                ol = cur_ctrl["olen"]
                _mark_inc(z3.And(active, ol >= z3.BitVecVal(out_cap, bw)))
                can_write = z3.And(active, ol < z3.BitVecVal(out_cap, bw))
                cur_ctrl["oslots"] = [
                    z3.If(
                        z3.And(can_write, ol == z3.BitVecVal(pos, bw)),
                        masked_ev,
                        cur_ctrl["oslots"][pos],
                    )
                    for pos in range(out_cap)
                ]
                cur_ctrl["olen"] = z3.If(can_write, ol + z3.BitVecVal(1, bw), ol)
            elif op == "for_inner":
                vn = s["var"]
                st_v = _ev(s["start"], cur_env, cur_buf, idx, active)
                end_v = _ev(s["end"], cur_env, cur_buf, idx, active)
                if st_v is None or end_v is None:
                    return None
                had_v = vn in cur_env
                old_v = cur_env.get(vn, z_i)
                cur_env[vn] = z3.If(active, st_v, old_v)
                max_inner = min(
                    int(s.get("max_steps", MAX_INNER_STEPS)),
                    max(2 * max(n_len, m_len) + 4, 8),
                )
                in_ctrl = {
                    **cur_ctrl,
                    "brk": z3.BoolVal(False),
                    "cont": z3.BoolVal(False),
                    "ret_f": cur_ctrl["ret_f"],
                }
                for _istep in range(max_inner):
                    exited = z3.And(
                        z3.Not(in_ctrl["brk"]),
                        z3.Not(in_ctrl["ret_f"]),
                        cur_env[vn] >= end_v,
                    )
                    in_ctrl["brk"] = z3.Or(in_ctrl["brk"], exited)
                    in_ctrl["cont"] = z3.BoolVal(False)
                    iter_active = z3.And(active, z3.Not(in_ctrl["brk"]), z3.Not(in_ctrl["ret_f"]))
                    ir = _sym_stmts(s["body"], cur_env, cur_buf, idx, in_ctrl, iter_active)
                    if ir is None:
                        return None
                    cur_env, cur_buf, in_ctrl = ir
                    step_done = z3.And(active, z3.Not(in_ctrl["brk"]), z3.Not(in_ctrl["ret_f"]))
                    cur_env[vn] = z3.If(step_done, cur_env[vn] + z3.BitVecVal(1, bw), cur_env[vn])
                still_run = z3.And(
                    active,
                    z3.Not(in_ctrl["brk"]),
                    z3.Not(in_ctrl["ret_f"]),
                    cur_env[vn] < end_v,
                )
                _mark_inc(still_run)
                if not had_v:
                    cur_env.pop(vn, None)
                cur_ctrl["ret_f"] = in_ctrl["ret_f"]
                cur_ctrl["ret_t"] = in_ctrl["ret_t"]
                cur_ctrl["ret_fs"] = in_ctrl["ret_fs"]
                cur_ctrl["olen"] = in_ctrl["olen"]
                cur_ctrl["oslots"] = in_ctrl["oslots"]
            elif op == "while_inner":
                max_inner = min(
                    int(s.get("max_steps", MAX_INNER_STEPS)),
                    max(2 * max(n_len, m_len) + 4, 8),
                )
                in_ctrl = {
                    **cur_ctrl,
                    "brk": z3.BoolVal(False),
                    "cont": z3.BoolVal(False),
                    "ret_f": cur_ctrl["ret_f"],
                }
                for _istep in range(max_inner):
                    check_active = z3.And(active, z3.Not(in_ctrl["brk"]), z3.Not(in_ctrl["ret_f"]))
                    cv = _ev(s["cond"], cur_env, cur_buf, idx, check_active)
                    if cv is None:
                        return None
                    exited = z3.And(z3.Not(in_ctrl["brk"]), z3.Not(in_ctrl["ret_f"]), cv == 0)
                    in_ctrl["brk"] = z3.Or(in_ctrl["brk"], exited)
                    in_ctrl["cont"] = z3.BoolVal(False)
                    iter_active = z3.And(active, z3.Not(in_ctrl["brk"]), z3.Not(in_ctrl["ret_f"]))
                    ir = _sym_stmts(s["body"], cur_env, cur_buf, idx, in_ctrl, iter_active)
                    if ir is None:
                        return None
                    cur_env, cur_buf, in_ctrl = ir
                tail_active = z3.And(active, z3.Not(in_ctrl["brk"]), z3.Not(in_ctrl["ret_f"]))
                cv_after = _ev(s["cond"], cur_env, cur_buf, idx, tail_active)
                if cv_after is None:
                    return None
                _mark_inc(z3.And(tail_active, cv_after != 0))
                cur_ctrl["ret_f"] = in_ctrl["ret_f"]
                cur_ctrl["ret_t"] = in_ctrl["ret_t"]
                cur_ctrl["ret_fs"] = in_ctrl["ret_fs"]
                cur_ctrl["olen"] = in_ctrl["olen"]
                cur_ctrl["oslots"] = in_ctrl["oslots"]
            elif op == "continue":
                cur_ctrl["cont"] = z3.Or(cur_ctrl["cont"], active)
            elif op == "break":
                cur_ctrl["brk"] = z3.Or(cur_ctrl["brk"], active)
            elif op == "ret":
                pk = _enc_ret(
                    s["expr"], cur_env, cur_buf, idx, active, cur_ctrl["olen"], cur_ctrl["oslots"]
                )
                if pk is None:
                    return None
                cur_ctrl["ret_t"] = z3.If(active, pk[0], cur_ctrl["ret_t"])
                cur_ctrl["ret_fs"] = [
                    z3.If(active, pk[1][k], cur_ctrl["ret_fs"][k])
                    for k in range(len(cur_ctrl["ret_fs"]))
                ]
                cur_ctrl["ret_f"] = z3.Or(cur_ctrl["ret_f"], active)
            elif op == "if":
                cv = _ev(s["cond"], cur_env, cur_buf, idx, active)
                if cv is None:
                    return None
                c_bool = z3.And(active, cv != 0)
                e_bool = z3.And(active, cv == 0)
                sub_base = {
                    **cur_ctrl,
                    "brk": z3.BoolVal(False),
                    "cont": z3.BoolVal(False),
                    "ret_f": z3.BoolVal(False),
                }
                t_res = _sym_stmts(s["then"], cur_env, cur_buf, idx, sub_base, c_bool)
                e_res = _sym_stmts(s["else"], cur_env, cur_buf, idx, sub_base, e_bool)
                if t_res is None or e_res is None:
                    return None
                t_env, t_buf, t_c = t_res
                e_env, e_buf, e_c = e_res
                cur_env = {
                    k: z3.If(c_bool, t_env[k], z3.If(e_bool, e_env[k], cur_env[k])) for k in cur_env
                }
                cur_buf = [
                    z3.If(c_bool, t_buf[k], z3.If(e_bool, e_buf[k], cur_buf[k]))
                    for k in range(z3_buf_cap)
                ]
                cur_ctrl["brk"] = z3.Or(
                    cur_ctrl["brk"], z3.And(c_bool, t_c["brk"]), z3.And(e_bool, e_c["brk"])
                )
                cur_ctrl["cont"] = z3.Or(
                    cur_ctrl["cont"], z3.And(c_bool, t_c["cont"]), z3.And(e_bool, e_c["cont"])
                )
                take_tr = z3.And(c_bool, t_c["ret_f"])
                take_er = z3.And(e_bool, e_c["ret_f"])
                cur_ctrl["ret_t"] = z3.If(
                    take_tr, t_c["ret_t"], z3.If(take_er, e_c["ret_t"], cur_ctrl["ret_t"])
                )
                cur_ctrl["ret_fs"] = [
                    z3.If(
                        take_tr,
                        t_c["ret_fs"][k],
                        z3.If(take_er, e_c["ret_fs"][k], cur_ctrl["ret_fs"][k]),
                    )
                    for k in range(len(cur_ctrl["ret_fs"]))
                ]
                cur_ctrl["ret_f"] = z3.Or(cur_ctrl["ret_f"], take_tr, take_er)
                cur_ctrl["olen"] = z3.If(
                    c_bool, t_c["olen"], z3.If(e_bool, e_c["olen"], cur_ctrl["olen"])
                )
                cur_ctrl["oslots"] = [
                    z3.If(
                        c_bool,
                        t_c["oslots"][k],
                        z3.If(e_bool, e_c["oslots"][k], cur_ctrl["oslots"][k]),
                    )
                    for k in range(out_cap)
                ]
            else:
                return None
        return cur_env, cur_buf, cur_ctrl

    n_fs = (
        2
        if spec.output_mode == "result_i32"
        else (len(spec.record_types) if spec.output_mode == "record" else out_cap)
    )
    env0: dict[str, Any] = {nm: z_i for nm, _vt, _ie in spec.vars}
    sbuf = list(sbuf_init)
    init_ctrl: dict[str, Any] = {
        "brk": z3.BoolVal(False),
        "cont": z3.BoolVal(False),
        "ret_f": z3.BoolVal(False),
        "ret_t": z_i,
        "ret_fs": [z_i] * n_fs,
        "olen": z_i,
        "oslots": [z_i] * out_cap,
    }
    for g in spec.early_returns:
        act_g = z3.Not(init_ctrl["ret_f"])
        gc = _ev(g.cond, env0, sbuf, 0, act_g)
        gr = _enc_ret(g.ret_expr, env0, sbuf, 0, act_g, init_ctrl["olen"], init_ctrl["oslots"])
        if gc is None or gr is None:
            return None
        fire = z3.And(act_g, gc != 0)
        init_ctrl["ret_t"] = z3.If(fire, gr[0], init_ctrl["ret_t"])
        init_ctrl["ret_fs"] = [z3.If(fire, gr[1][k], init_ctrl["ret_fs"][k]) for k in range(n_fs)]
        init_ctrl["ret_f"] = z3.Or(init_ctrl["ret_f"], fire)

    init_act = z3.Not(init_ctrl["ret_f"])
    for nm, _vt, ie in spec.vars:
        iv = _ev(ie, env0, sbuf, 0, init_act)
        if iv is None:
            return None
        env0[nm] = iv

    ctrl = dict(init_ctrl)
    env = dict(env0)
    if spec.pre_stmts:
        pre_r = _sym_stmts(spec.pre_stmts, env, sbuf, 0, ctrl, z3.BoolVal(True))
        if pre_r is None:
            return None
        env, sbuf, ctrl = pre_r
    for p in spec.passes:
        if p.kind == "while":
            if p.while_cond is None:
                return None
            max_unroll = min(int(p.max_steps), max(2 * max(n_len, m_len) + 4, 8))
            p_ctrl = {**ctrl, "brk": z3.BoolVal(False), "cont": z3.BoolVal(False)}
            for _step in range(max_unroll):
                chk_act = z3.And(z3.Not(p_ctrl["brk"]), z3.Not(p_ctrl["ret_f"]))
                cv = _ev(p.while_cond, env, sbuf, 0, chk_act)
                if cv is None:
                    return None
                exited_by_cond = z3.And(chk_act, cv == 0)
                p_ctrl["brk"] = z3.Or(p_ctrl["brk"], exited_by_cond)
                p_ctrl["cont"] = z3.BoolVal(False)
                step_r = _sym_stmts(p.body, env, sbuf, 0, p_ctrl, z3.BoolVal(True))
                if step_r is None:
                    return None
                env, sbuf, p_ctrl = step_r
            tail_act = z3.And(z3.Not(p_ctrl["brk"]), z3.Not(p_ctrl["ret_f"]))
            cv_after = _ev(p.while_cond, env, sbuf, 0, tail_act)
            if cv_after is None:
                return None
            _mark_inc(z3.And(tail_act, cv_after != 0))
            ctrl = {**p_ctrl, "brk": z3.BoolVal(False), "cont": z3.BoolVal(False)}
            post_r = _sym_stmts(p.post, env, sbuf, 0, ctrl, z3.BoolVal(True))
            if post_r is None:
                return None
            env, sbuf, ctrl = post_r
            continue
        if p.start_expr is not None or p.bound_expr is not None:
            st_c = (
                p.start_expr
                if isinstance(p.start_expr, int) and not isinstance(p.start_expr, bool)
                else (p.start if p.start_expr is None else None)
            )
            hi_c = (
                m_len
                if p.bound_expr == "m" and spec.has_second_input
                else (
                    p.bound_expr
                    if isinstance(p.bound_expr, int)
                    and not isinstance(p.bound_expr, bool)
                    and 0 <= p.bound_expr <= 16
                    else (max(0, n_len + p.end_offset) if p.bound_expr is None else None)
                )
            )
            if st_c is not None and hi_c is not None and 0 <= hi_c - st_c <= 16:
                p_ctrl = {**ctrl, "brk": z3.BoolVal(False), "cont": z3.BoolVal(False)}
                for idx in range(st_c, max(st_c, hi_c)):
                    p_ctrl["cont"] = z3.BoolVal(False)
                    step_r = _sym_stmts(p.body, env, sbuf, idx, p_ctrl, z3.BoolVal(True))
                    if step_r is None:
                        return None
                    env, sbuf, p_ctrl = step_r
                ctrl = {**p_ctrl, "brk": z3.BoolVal(False), "cont": z3.BoolVal(False)}
                post_r = _sym_stmts(p.post, env, sbuf, 0, ctrl, z3.BoolVal(True))
                if post_r is None:
                    return None
                env, sbuf, ctrl = post_r
                continue
            p_act = z3.Not(ctrl["ret_f"])
            st_v = (
                _ev(p.start_expr, env, sbuf, 0, p_act)
                if p.start_expr is not None
                else z3.BitVecVal(p.start, bw)
            )
            hi_v = (
                _ev(p.bound_expr, env, sbuf, 0, p_act)
                if p.bound_expr is not None
                else z3.BitVecVal(max(0, n_len + p.end_offset), bw)
            )
            if st_v is None or hi_v is None:
                return None
            max_unroll = min(int(p.max_steps), max(max(n_len, m_len) + 4, 8))
            cur_idx = st_v
            p_ctrl = {**ctrl, "brk": z3.BoolVal(False), "cont": z3.BoolVal(False)}
            for _step in range(max_unroll):
                chk_act = z3.And(z3.Not(p_ctrl["brk"]), z3.Not(p_ctrl["ret_f"]))
                exited = z3.And(chk_act, cur_idx >= hi_v)
                p_ctrl["brk"] = z3.Or(p_ctrl["brk"], exited)
                p_ctrl["cont"] = z3.BoolVal(False)
                step_r = _sym_stmts(p.body, env, sbuf, cur_idx, p_ctrl, z3.BoolVal(True))
                if step_r is None:
                    return None
                env, sbuf, p_ctrl = step_r
                step_done = z3.And(z3.Not(p_ctrl["brk"]), z3.Not(p_ctrl["ret_f"]))
                _mark_inc(z3.And(step_done, cur_idx == z3.BitVecVal(0x7FFFFFFF, bw)))
                cur_idx = z3.If(step_done, cur_idx + z3.BitVecVal(1, bw), cur_idx)
            tail_act = z3.And(z3.Not(p_ctrl["brk"]), z3.Not(p_ctrl["ret_f"]))
            _mark_inc(z3.And(tail_act, cur_idx < hi_v))
            ctrl = {**p_ctrl, "brk": z3.BoolVal(False), "cont": z3.BoolVal(False)}
            post_r = _sym_stmts(p.post, env, sbuf, 0, ctrl, z3.BoolVal(True))
            if post_r is None:
                return None
            env, sbuf, ctrl = post_r
            continue
        p_ctrl = {**ctrl, "brk": z3.BoolVal(False), "cont": z3.BoolVal(False)}
        for idx in range(p.start, max(p.start, n_len + p.end_offset)):
            p_ctrl["cont"] = z3.BoolVal(False)
            step_r = _sym_stmts(p.body, env, sbuf, idx, p_ctrl, z3.BoolVal(True))
            if step_r is None:
                return None
            env, sbuf, p_ctrl = step_r
        ctrl = {**p_ctrl, "brk": z3.BoolVal(False), "cont": z3.BoolVal(False)}
        post_r = _sym_stmts(p.post, env, sbuf, 0, ctrl, z3.BoolVal(True))
        if post_r is None:
            return None
        env, sbuf, ctrl = post_r

    for g in spec.post_returns:
        act_g = z3.Not(ctrl["ret_f"])
        gc = _ev(g.cond, env, sbuf, 0, act_g)
        gr = _enc_ret(g.ret_expr, env, sbuf, 0, act_g, ctrl["olen"], ctrl["oslots"])
        if gc is None or gr is None:
            return None
        fire = z3.And(act_g, gc != 0)
        ctrl["ret_t"] = z3.If(fire, gr[0], ctrl["ret_t"])
        ctrl["ret_fs"] = [z3.If(fire, gr[1][k], ctrl["ret_fs"][k]) for k in range(n_fs)]
        ctrl["ret_f"] = z3.Or(ctrl["ret_f"], fire)

    fin = _enc_ret(
        spec.return_expr, env, sbuf, 0, z3.Not(ctrl["ret_f"]), ctrl["olen"], ctrl["oslots"]
    )
    if fin is None:
        return None
    active = z3.Not(ctrl["ret_f"])
    out_t = z3.If(active, fin[0], ctrl["ret_t"])
    out_fs = [z3.If(active, fin[1][k], ctrl["ret_fs"][k]) for k in range(n_fs)]
    return out_t, out_fs, incomplete_acc[0]


def find_arena_smt_witness(
    spec_a: ArenaMicroIRSpec,
    spec_b: ArenaMicroIRSpec,
    *,
    max_len: int = 4,
    timeout_ms: int = 2000,
) -> dict[str, Any]:
    """Bounded Z3 `BitVec(32)` differential witness finder for integer `ArenaMicroIRSpec` pairs.

    Returns `{status: 'sat'|'unsat_bounded'|'fallback', witness_arr, witness_s0, length, method}`.
    Only a complete solver search can return unsat_bounded. A probe miss is inconclusive.
    """
    if max_len < 0:
        raise ValueError("max_len must be nonnegative")
    if (
        spec_a.elem_type != spec_b.elem_type
        or spec_a.output_mode != spec_b.output_mode
        or spec_a.n_scalars != spec_b.n_scalars
        or spec_a.ret_type != spec_b.ret_type
        or spec_a.record_types != spec_b.record_types
        or spec_a.has_second_input != spec_b.has_second_input
        or spec_a.b_elem_type != spec_b.b_elem_type
        or spec_a.scratch_len != spec_b.scratch_len
        or spec_a.scratch_elem_type != spec_b.scratch_elem_type
        or (spec_a.output_mode == "slice" and spec_a.out_elem_type != spec_b.out_elem_type)
    ):
        raise ValueError("Witness search requires matching signatures")

    def _differs(arr: list[Any], scalar: int | float) -> bool:
        return (
            eval_arena_micro_ir_exact(spec_a, arr, scalar)[:2]
            != eval_arena_micro_ir_exact(spec_b, arr, scalar)[:2]
        )

    def _diff_fallback() -> dict[str, Any]:
        et = spec_a.elem_type
        s0_vals: list[int | float] = [0.0, 2.0, 5.0] if et == "f32" else [0, 3, 50]
        arrs: list[list[int | float]] = [[]]
        if et == "f32":
            arrs.extend([[0.0], [3.5], [-2.0, 4.0, 1.5], [10.0, -5.0, 2.0, 8.0]])
        elif et == "u8":
            arrs.extend([[44], [61], [65, 44, 66], [65, 61, 66, 44]])
        else:
            arrs.extend([[0], [-1], [128, 3, 7], [60, 70, 80, 10]])
        for a in arrs:
            if len(a) > max_len:
                continue
            for sv in s0_vals:
                if _differs(a, sv):
                    return {
                        "status": "sat",
                        "witness_arr": a,
                        "witness_s0": sv,
                        "length": len(a),
                        "method": "differential_fallback",
                    }
        return {
            "status": "fallback",
            "witness_arr": None,
            "witness_s0": None,
            "length": max_len,
            "method": "differential_fallback",
        }

    if (
        spec_a.elem_type == "f32"
        or spec_a.output_mode == "slice"
        or spec_a.has_second_input
        or spec_a.scratch_len > 0
        or spec_b.has_second_input
        or spec_b.scratch_len > 0
    ):
        return _diff_fallback()
    try:
        import z3  # type: ignore[import-not-found]
    except ImportError:
        return _diff_fallback()

    def _sym_eval(
        spec: ArenaMicroIRSpec, elems: list[Any], s0_sym: Any, n_len: int
    ) -> tuple[Any, list[Any]] | None:
        bw = 32
        z_i = z3.BitVecVal(0, bw)

        def _ev(e: Expr, env: dict[str, Any], idx: int) -> Any | None:
            if isinstance(e, bool):
                return z3.BitVecVal(1 if e else 0, bw)
            if isinstance(e, int):
                return z3.BitVecVal(e & 0xFFFFFFFF, bw)
            if isinstance(e, float):
                return None
            if isinstance(e, str):
                if e == "n":
                    return z3.BitVecVal(n_len, bw)
                if e == "i":
                    return z3.BitVecVal(idx, bw)
                if e == "s0":
                    return s0_sym
                if e == "a[0]":
                    return elems[0] if n_len > 0 else z_i
                if e == "a[i]":
                    return elems[idx]
                if e == "a[i-1]":
                    return elems[idx - 1]
                if e == "a[i+1]":
                    return elems[idx + 1]
                return env[e]
            op = e[0]
            if op == "at":
                k_sym = _ev(e[1], env, idx)
                if k_sym is None:
                    return None
                acc = z_i
                for pos in range(n_len):
                    acc = z3.If(k_sym == z3.BitVecVal(pos, bw), elems[pos], acc)
                return acc
            if op == "neg":
                a = _ev(e[1], env, idx)
                return None if a is None else (-a)
            if op == "abs":
                a = _ev(e[1], env, idx)
                return None if a is None else z3.If(a < 0, -a, a)
            if op == "lnot":
                a = _ev(e[1], env, idx)
                return None if a is None else z3.If(a == 0, z3.BitVecVal(1, bw), z_i)
            if op == "select":
                c, t, f = _ev(e[1], env, idx), _ev(e[2], env, idx), _ev(e[3], env, idx)
                return None if (c is None or t is None or f is None) else z3.If(c != 0, t, f)
            a, b = _ev(e[1], env, idx), _ev(e[2], env, idx)
            if a is None or b is None:
                return None
            if op == "add":
                return a + b
            if op == "sub":
                return a - b
            if op == "mul":
                return a * b
            if op == "div":
                ovf = z3.And(a == z3.BitVecVal(-2147483648, bw), b == z3.BitVecVal(-1, bw))
                return z3.If(z3.Or(b == 0, ovf), z_i, a / b)
            if op == "rem":
                ovf = z3.And(a == z3.BitVecVal(-2147483648, bw), b == z3.BitVecVal(-1, bw))
                return z3.If(z3.Or(b == 0, ovf), z_i, z3.SRem(a, b))
            if op == "and":
                return a & b
            if op == "or":
                return a | b
            if op == "xor":
                return a ^ b
            if op == "shl":
                return a << (b & 31)
            if op == "shr_s":
                return a >> (b & 31)
            if op == "shr_u":
                return z3.LShR(a, b & 31)
            if op == "min":
                return z3.If(a < b, a, b)
            if op == "max":
                return z3.If(a > b, a, b)
            if op == "eq":
                return z3.If(a == b, z3.BitVecVal(1, bw), z_i)
            if op == "ne":
                return z3.If(a != b, z3.BitVecVal(1, bw), z_i)
            if op == "lt":
                return z3.If(a < b, z3.BitVecVal(1, bw), z_i)
            if op == "le":
                return z3.If(a <= b, z3.BitVecVal(1, bw), z_i)
            if op == "gt":
                return z3.If(a > b, z3.BitVecVal(1, bw), z_i)
            if op == "ge":
                return z3.If(a >= b, z3.BitVecVal(1, bw), z_i)
            if op == "land":
                return z3.If(z3.And(a != 0, b != 0), z3.BitVecVal(1, bw), z_i)
            if op == "lor":
                return z3.If(z3.Or(a != 0, b != 0), z3.BitVecVal(1, bw), z_i)
            return None

        def _enc_ret(rv: Expr, env: dict[str, Any], idx: int) -> tuple[Any, list[Any]] | None:
            if spec.output_mode == "result_i32":
                assert isinstance(rv, list)
                tag = z3.BitVecVal(0 if rv[0] == "ok" else 1, bw)
                pay = _ev(rv[1], env, idx)
                return None if pay is None else (tag, [tag, pay])
            if spec.output_mode == "record":
                assert isinstance(rv, list)
                fs: list[Any] = []
                for x in rv[1:]:
                    fx = _ev(x, env, idx)
                    if fx is None:
                        return None
                    fs.append(fx)
                return (z3.BitVecVal(len(fs), bw), fs)
            v = _ev(rv, env, idx)
            return None if v is None else (v, [])

        def _sym_merge(cond: Any, st_t: dict[str, Any], st_f: dict[str, Any]) -> dict[str, Any]:
            return {k: z3.If(cond, st_t[k], st_f[k]) for k in st_t}

        def _sym_stmts(
            stmts: tuple[Stmt, ...] | list[Stmt],
            env: dict[str, Any],
            idx: int,
            ctrl: dict[str, Any],
        ) -> tuple[dict[str, Any], dict[str, Any]] | None:
            cur_env = dict(env)
            cur_ctrl = dict(ctrl)
            for s in stmts:
                active = z3.And(
                    z3.Not(cur_ctrl["brk"]), z3.Not(cur_ctrl["cont"]), z3.Not(cur_ctrl["ret_f"])
                )
                op = s["op"]
                if op == "set":
                    ve = _ev(s["expr"], cur_env, idx)
                    if ve is None:
                        return None
                    cur_env[s["var"]] = z3.If(active, ve, cur_env[s["var"]])
                elif op == "continue":
                    cur_ctrl["cont"] = z3.Or(cur_ctrl["cont"], active)
                elif op == "break":
                    cur_ctrl["brk"] = z3.Or(cur_ctrl["brk"], active)
                elif op == "ret":
                    pk = _enc_ret(s["expr"], cur_env, idx)
                    if pk is None:
                        return None
                    cur_ctrl["ret_t"] = z3.If(active, pk[0], cur_ctrl["ret_t"])
                    cur_ctrl["ret_fs"] = [
                        z3.If(active, pk[1][k], cur_ctrl["ret_fs"][k])
                        for k in range(len(cur_ctrl["ret_fs"]))
                    ]
                    cur_ctrl["ret_f"] = z3.Or(cur_ctrl["ret_f"], active)
                elif op == "if":
                    cv = _ev(s["cond"], cur_env, idx)
                    if cv is None:
                        return None
                    c_bool = z3.And(active, cv != 0)
                    e_bool = z3.And(active, cv == 0)
                    t_res = _sym_stmts(
                        s["then"],
                        cur_env,
                        idx,
                        {
                            **cur_ctrl,
                            "brk": z3.BoolVal(False),
                            "cont": z3.BoolVal(False),
                            "ret_f": z3.BoolVal(False),
                        },
                    )
                    e_res = _sym_stmts(
                        s["else"],
                        cur_env,
                        idx,
                        {
                            **cur_ctrl,
                            "brk": z3.BoolVal(False),
                            "cont": z3.BoolVal(False),
                            "ret_f": z3.BoolVal(False),
                        },
                    )
                    if t_res is None or e_res is None:
                        return None
                    t_env, t_c = t_res
                    e_env, e_c = e_res
                    cur_env = {
                        k: z3.If(c_bool, t_env[k], z3.If(e_bool, e_env[k], cur_env[k]))
                        for k in cur_env
                    }
                    cur_ctrl["brk"] = z3.Or(
                        cur_ctrl["brk"], z3.And(c_bool, t_c["brk"]), z3.And(e_bool, e_c["brk"])
                    )
                    cur_ctrl["cont"] = z3.Or(
                        cur_ctrl["cont"], z3.And(c_bool, t_c["cont"]), z3.And(e_bool, e_c["cont"])
                    )
                    take_tr = z3.And(c_bool, t_c["ret_f"])
                    take_er = z3.And(e_bool, e_c["ret_f"])
                    cur_ctrl["ret_t"] = z3.If(
                        take_tr, t_c["ret_t"], z3.If(take_er, e_c["ret_t"], cur_ctrl["ret_t"])
                    )
                    cur_ctrl["ret_fs"] = [
                        z3.If(
                            take_tr,
                            t_c["ret_fs"][k],
                            z3.If(take_er, e_c["ret_fs"][k], cur_ctrl["ret_fs"][k]),
                        )
                        for k in range(len(cur_ctrl["ret_fs"]))
                    ]
                    cur_ctrl["ret_f"] = z3.Or(cur_ctrl["ret_f"], take_tr, take_er)
                else:
                    return None
            return cur_env, cur_ctrl

        # Handle early_returns via symbolic guard chain
        n_fs = (
            2
            if spec.output_mode == "result_i32"
            else (len(spec.record_types) if spec.output_mode == "record" else 0)
        )
        init_ctrl: dict[str, Any] = {
            "brk": z3.BoolVal(False),
            "cont": z3.BoolVal(False),
            "ret_f": z3.BoolVal(False),
            "ret_t": z_i,
            "ret_fs": [z_i] * n_fs,
        }
        env0: dict[str, Any] = {}
        for g in spec.early_returns:
            gc = _ev(g.cond, env0, 0)
            gr = _enc_ret(g.ret_expr, env0, 0)
            if gc is None or gr is None:
                return None
            fire = z3.And(z3.Not(init_ctrl["ret_f"]), gc != 0)
            init_ctrl["ret_t"] = z3.If(fire, gr[0], init_ctrl["ret_t"])
            init_ctrl["ret_fs"] = [
                z3.If(fire, gr[1][k], init_ctrl["ret_fs"][k]) for k in range(n_fs)
            ]
            init_ctrl["ret_f"] = z3.Or(init_ctrl["ret_f"], fire)

        for nm, _vt, ie in spec.vars:
            iv = _ev(ie, env0, 0)
            if iv is None:
                return None
            env0[nm] = iv

        ctrl = dict(init_ctrl)
        env = dict(env0)
        if spec.pre_stmts:
            pre_r = _sym_stmts(spec.pre_stmts, env, 0, ctrl)
            if pre_r is None:
                return None
            env, ctrl = pre_r
        for p in spec.passes:
            if p.kind == "while" or p.start_expr is not None or p.bound_expr is not None:
                return None
            p_ctrl = {**ctrl, "brk": z3.BoolVal(False), "cont": z3.BoolVal(False)}
            for idx in range(p.start, max(p.start, n_len + p.end_offset)):
                p_ctrl["cont"] = z3.BoolVal(False)
                step_r = _sym_stmts(p.body, env, idx, p_ctrl)
                if step_r is None:
                    return None
                env, p_ctrl = step_r
            ctrl = {**p_ctrl, "brk": z3.BoolVal(False), "cont": z3.BoolVal(False)}
            post_r = _sym_stmts(p.post, env, 0, ctrl)
            if post_r is None:
                return None
            env, ctrl = post_r

        for g in spec.post_returns:
            gc = _ev(g.cond, env, 0)
            gr = _enc_ret(g.ret_expr, env, 0)
            if gc is None or gr is None:
                return None
            fire = z3.And(z3.Not(ctrl["ret_f"]), gc != 0)
            ctrl["ret_t"] = z3.If(fire, gr[0], ctrl["ret_t"])
            ctrl["ret_fs"] = [z3.If(fire, gr[1][k], ctrl["ret_fs"][k]) for k in range(n_fs)]
            ctrl["ret_f"] = z3.Or(ctrl["ret_f"], fire)

        fin = _enc_ret(spec.return_expr, env, 0)
        if fin is None:
            return None
        active = z3.Not(ctrl["ret_f"])
        out_t = z3.If(active, fin[0], ctrl["ret_t"])
        out_fs = [z3.If(active, fin[1][k], ctrl["ret_fs"][k]) for k in range(n_fs)]
        return out_t, out_fs

    for n_len in range(0, max_len + 1):
        slv = z3.Solver()
        slv.set("timeout", int(timeout_ms))
        elems = [z3.BitVec(f"a_{k}", 32) for k in range(n_len)]
        if spec_a.elem_type == "u8":
            for el in elems:
                slv.add(z3.ULE(el, z3.BitVecVal(255, 32)))
        s0_sym = z3.BitVec("s0", 32)
        ra = _sym_eval(spec_a, elems, s0_sym, n_len)
        rb = _sym_eval(spec_b, elems, s0_sym, n_len)
        if ra is None or rb is None:
            return _diff_fallback()
        diffs = [ra[0] != rb[0], *(ra[1][k] != rb[1][k] for k in range(len(ra[1])))]
        slv.add(z3.Or(*diffs))
        chk = slv.check()
        if chk == z3.sat:
            mdl = slv.model()

            def _to_i(v: Any, _mdl: Any = mdl) -> int:
                iv = _mdl.eval(v, model_completion=True).as_long()
                return int(
                    iv
                    if spec_a.elem_type == "u8"
                    else (iv - 0x100000000 if iv >= 0x80000000 else iv)
                )

            w_arr = [_to_i(el) for el in elems]
            sv_raw = mdl.eval(s0_sym, model_completion=True).as_long()
            w_s0 = sv_raw - 0x100000000 if sv_raw >= 0x80000000 else sv_raw
            if not _differs(w_arr, w_s0):
                return _diff_fallback()
            return {
                "status": "sat",
                "witness_arr": w_arr,
                "witness_s0": w_s0,
                "length": n_len,
                "method": "z3_bv32",
            }
        if chk != z3.unsat:
            return _diff_fallback()
    return {
        "status": "unsat_bounded",
        "witness_arr": None,
        "witness_s0": None,
        "length": max_len,
        "method": "z3_bv32",
    }
