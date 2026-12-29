"""Unified multi-mode Direct Arena v3 codec (`V=130`, `L=16`).

Exact superset of Direct Arena v2 (`0..114` unchanged) adding 15 general tokens (`115..129`)
for linear-memory control flow and multi-field records:
- `op1:sub_div`, `op1:add_div` (`a[i] - a[i]//r1`, `a[i] + a[i]//r1`)
- `rhs1:lit2`, `rhs2:lit2`, `prhs:lit2`, `prhs2:lit2`, `prhs2:lit0_mul_s0`
- `pred2:mask_all`, `pred2:mask_any`
- `aux:emit_scan_break` (running prefix scan with `break` on sentinel)
- `aux:rec_n_sum_minmax` (4-field `(n, sum, min, max)` record across `i32`/`u8`/`f32`)
- `aux:rec_two_acc_post` (4-field 2-accumulator record `(sub, acc2, post, net + post)`)
- `aux:res_streak_guard` (consecutive streak threshold -> `err(ec)` else `ok(total_hits)`)
- `aux:res_guard_count` (empty `err(-1)`, forbidden flag `err(ec)`, else `ok(count matching pred2)`)
- `aux:fold_piecewise_continue` (`continue` skip + 2-bracket piecewise fold)

Lowers directly in-memory to `ArenaMicroIRSpec` and fuel-bounded WebAssembly with zero emitted
source-code tokens.
"""

from __future__ import annotations

import re
from typing import Any

from .arena_direct_v2 import (
    _SLOT_PFX,
    D_AUX,
    D_COMB,
    D_ELEM_TYPES,
    D_FAMILIES,
    D_OET,
    D_OP1,
    D_OP2,
    D_PRED1,
    D_PRED2,
    D_PRHS1,
    D_PRHS2,
    D_RHS,
    D_STAGES,
    DIRECT_ABSTAIN_ID,
    DIRECT_BOS_ID,
    DIRECT_MAX_SEQ_LEN,
    DIRECT_PAD_ID,
    DIRECT_VOCAB,
    ArenaDirectV2Program,
    _i32_wrap,
    _lower_shared_program,
    _validate_shared_program,
    canonical_direct_v2_key,
    direct_v2_output_mode,
    direct_v2_to_arena_micro_ir,
    extract_direct_v2_literals,
    validate_direct_v2,
)
from .arena_direct_v2 import _build_cond as _build_cond_v3
from .arena_direct_v2 import _build_pred as _build_pred_v3
from .arena_direct_v2 import _res_val as _res_val_v3
from .arena_micro_ir import (
    ArenaGuard,
    ArenaMicroIRSpec,
    ArenaPass,
    Expr,
    Stmt,
    lower_arena_micro_ir_module,
    run_arena_micro_ir_wasm,
    validate_arena_micro_ir,
)

TARGET_VERSION_V3 = "arena_direct_v3"
DIRECT_V3_MAX_SEQ_LEN = DIRECT_MAX_SEQ_LEN  # 16

_V3_NEW_TOKENS: tuple[str, ...] = (
    "op1:sub_div",
    "op1:add_div",
    "rhs1:lit2",
    "rhs2:lit2",
    "prhs:lit2",
    "prhs2:lit2",
    "prhs2:lit0_mul_s0",
    "pred2:mask_all",
    "pred2:mask_any",
    "aux:emit_scan_break",
    "aux:rec_n_sum_minmax",
    "aux:rec_two_acc_post",
    "aux:res_streak_guard",
    "aux:res_guard_count",
    "aux:fold_piecewise_continue",
)

DIRECT_V3_VOCAB: tuple[str, ...] = (*DIRECT_VOCAB, *_V3_NEW_TOKENS)
DIRECT_V3_TOKEN_TO_ID: dict[str, int] = {tok: i for i, tok in enumerate(DIRECT_V3_VOCAB)}
DIRECT_V3_VOCAB_SIZE = len(DIRECT_V3_VOCAB)
assert DIRECT_V3_VOCAB_SIZE == 130, DIRECT_V3_VOCAB_SIZE

DIRECT_V3_PAD_ID = DIRECT_V3_TOKEN_TO_ID["<pad>"]
DIRECT_V3_BOS_ID = DIRECT_V3_TOKEN_TO_ID["<bos>"]
DIRECT_V3_ABSTAIN_ID = DIRECT_V3_TOKEN_TO_ID["<abstain>"]
assert (DIRECT_V3_PAD_ID, DIRECT_V3_BOS_ID, DIRECT_V3_ABSTAIN_ID) == (
    DIRECT_PAD_ID,
    DIRECT_BOS_ID,
    DIRECT_ABSTAIN_ID,
)

D3_FAMILIES = D_FAMILIES
D3_ELEM_TYPES = D_ELEM_TYPES
D3_STAGES = D_STAGES
D3_OP1: tuple[str, ...] = (*D_OP1, "sub_div", "add_div")
D3_OP2 = D_OP2
D3_RHS: tuple[str, ...] = (*D_RHS, "lit2")
D3_PRED1 = D_PRED1
D3_PRHS1: tuple[str, ...] = (*D_PRHS1, "lit2")
D3_COMB = D_COMB
D3_PRED2: tuple[str, ...] = (*D_PRED2, "mask_all", "mask_any")
D3_PRHS2: tuple[str, ...] = (*D_PRHS2, "lit2", "lit0_mul_s0")
D3_OET = D_OET
D3_AUX: tuple[str, ...] = (
    *D_AUX,
    "emit_scan_break",
    "rec_n_sum_minmax",
    "rec_two_acc_post",
    "res_streak_guard",
    "res_guard_count",
    "fold_piecewise_continue",
)

_V3_NEW_TOK_SET = frozenset(_V3_NEW_TOKENS)
_UNARY_OP1 = frozenset({"id", "abs"})
_UNARY_OP2 = frozenset({"id"})
_NO_RHS_P1 = frozenset({"always", "even", "odd"})
_CMP_PREDS = frozenset({"eq", "ne", "lt", "le", "gt", "ge"})

ArenaDirectV3Program = ArenaDirectV2Program
extract_direct_v3_literals = extract_direct_v2_literals
canonical_direct_v3_key = canonical_direct_v2_key
direct_v3_output_mode = direct_v2_output_mode


def _d3ids(pfx: str, vals: tuple[str, ...] | list[str]) -> list[int]:
    return [DIRECT_V3_TOKEN_TO_ID[f"{pfx}:{v}"] for v in vals]


def _uses_v3_only(p: ArenaDirectV3Program) -> bool:
    for pfx, val in zip(_SLOT_PFX, canonical_direct_v3_key(p), strict=True):
        if f"{pfx}:{val}" in _V3_NEW_TOK_SET:
            return True
    return False


def direct_v3_max_lit_needed(p: ArenaDirectV3Program) -> int:
    need = 0
    for nm in (p.rhs1, p.rhs2, p.prhs1, p.prhs2):
        if nm in ("lit0", "lit0_mul_s0"):
            need = max(need, 1)
        elif nm == "lit1":
            need = max(need, 2)
        elif nm == "lit2":
            need = max(need, 3)
    if p.aux in ("res_streak_guard", "res_guard_count"):
        need = max(need, 1)
    if p.aux == "fold_piecewise_continue":
        need = max(need, 3)
    return need


_FIND_STATUS = re.compile(r"\berr\s*\(\s*-[12]\s*\)", re.I)


def bind_direct_v3_literals(
    prompt: str, program: ArenaDirectV3Program, elem_type: str
) -> list[int | float]:
    """Bind a completed program without changing the frozen decoder's slot vocabulary."""
    if program.aux == "res_find_first":
        operands = _FIND_STATUS.sub(" ", prompt)
        if operands != prompt:
            operands = re.sub(r"(?<=\d)\.(?=\s|$)", " ", operands)
            compact = extract_direct_v3_literals(operands, elem_type)
            if direct_v3_max_lit_needed(program) <= len(compact):
                return compact
            raw = extract_direct_v3_literals(prompt, elem_type)
            for slot in (program.prhs1, program.prhs2):
                if slot in ("lit0", "lit1", "lit2"):
                    index = int(slot[-1])
                    if index >= len(raw) or raw[index] not in compact:
                        return compact
            return raw
    return extract_direct_v3_literals(prompt, elem_type)


def validate_direct_v3(
    p: ArenaDirectV3Program, literals: list[int | float] | None = None
) -> tuple[bool, str]:
    if not _uses_v3_only(p):
        return validate_direct_v2(p, literals=literals)

    if p.family not in D3_FAMILIES or p.elem_type not in D3_ELEM_TYPES or p.n_scalars not in (0, 1):
        return False, "bad_v3_header"
    if p.op1 not in D3_OP1 or p.rhs1 not in D3_RHS or p.op2 not in D3_OP2 or p.rhs2 not in D3_RHS:
        return False, "bad_v3_op"
    if p.pred1 not in D3_PRED1 or p.prhs1 not in D3_PRHS1 or p.comb not in D3_COMB:
        return False, "bad_v3_pred"
    if (
        p.pred2 not in D3_PRED2
        or p.prhs2 not in D3_PRHS2
        or p.out_et not in D3_OET
        or p.aux not in D3_AUX
    ):
        return False, "bad_v3_tail"
    if p.n_scalars == 0 and any(
        x in ("s0", "lit0_mul_s0") for x in (p.rhs1, p.rhs2, p.prhs1, p.prhs2)
    ):
        return False, "s0_without_scalar_param"

    if p.op1 in _UNARY_OP1 and p.rhs1 != "none":
        return False, "unary_op1_rhs1"
    if p.op1 not in _UNARY_OP1 and p.rhs1 == "none":
        return False, "binary_op1_rhs1"
    if p.op2 in _UNARY_OP2 and p.rhs2 != "none":
        return False, "unary_op2_rhs2"
    if p.op2 not in _UNARY_OP2 and p.rhs2 == "none":
        return False, "binary_op2_rhs2"
    if p.pred1 in _NO_RHS_P1 and p.prhs1 != "none":
        return False, "pred1_prhs1"
    if p.pred1 not in _NO_RHS_P1 and p.prhs1 == "none":
        return False, "pred1_needs_prhs1"

    if p.comb in ("land", "lor") and (
        p.pred1 == "always" or p.pred2 == "none" or p.prhs2 == "none"
    ):
        return False, "bad_comb_bool"
    if p.comb == "else_x" and (p.pred1 == "always" or p.pred2 != "none" or p.prhs2 != "none"):
        return False, "bad_comb_else"
    if p.comb == "none" and (p.pred2 != "none" or p.prhs2 != "none"):
        return False, "bad_comb_none"

    if p.aux == "emit_scan_break":
        if (
            p.family != "slice_emit"
            or p.elem_type == "f32"
            or p.pred1 == "always"
            or p.out_et != "same"
        ):
            return False, "bad_emit_scan_break"
        if p.stage not in ("sum", "xor", "max", "min"):
            return False, "bad_emit_scan_break_stage"
    elif p.aux == "rec_n_sum_minmax":
        if (
            p.family != "record_stats"
            or p.pred1 != "always"
            or p.out_et != "same"
            or p.op1 != "id"
            or p.op2 != "id"
        ):
            return False, "bad_rec_n_sum_minmax"
    elif p.aux == "rec_two_acc_post":
        if (
            p.family != "record_stats"
            or p.elem_type == "f32"
            or p.pred1 == "always"
            or p.out_et != "same"
        ):
            return False, "bad_rec_two_acc_post"
        if p.op1 not in ("div", "mul", "id") or p.op2 not in ("div", "mul", "id"):
            return False, "bad_rec_two_acc_post_ops"
    elif p.aux == "res_streak_guard":
        if (
            p.family != "result_check"
            or p.elem_type == "f32"
            or p.pred1 == "always"
            or p.out_et != "same"
        ):
            return False, "bad_res_streak_guard"
        if p.op1 not in ("sub", "id"):
            return False, "bad_res_streak_guard_op1"
    elif p.aux == "res_guard_count":
        if (
            p.family != "result_check"
            or p.elem_type == "f32"
            or p.comb != "land"
            or p.out_et != "same"
        ):
            return False, "bad_res_guard_count"
        if p.op1 not in ("sub", "id"):
            return False, "bad_res_guard_count_op1"
    elif p.aux == "fold_piecewise_continue":
        if (
            p.family != "scalar_fold"
            or p.elem_type == "f32"
            or p.pred1 == "always"
            or p.out_et != "same"
        ):
            return False, "bad_fold_piecewise_continue"
        if p.op1 != "div" or p.op2 != "div":
            return False, "bad_fold_piecewise_continue_ops"
    else:
        ok, msg = _validate_shared_program(p, None)
        if not ok:
            return False, msg
        if p.op1 in ("sub_div", "add_div") and p.elem_type == "f32":
            return False, "sub_div_int_only"

    if literals is not None:
        need = direct_v3_max_lit_needed(p)
        if len(literals) < need:
            return False, f"need_{need}_lits_got_{len(literals)}"
        for op_nm, rhs_nm in ((p.op1, p.rhs1), (p.op2, p.rhs2)):
            if op_nm in ("div", "sub_div", "add_div"):
                if rhs_nm == "zero":
                    return False, "div_by_zero_rhs"
                if rhs_nm == "lit0" and float(literals[0]) == 0.0:
                    return False, "div_by_zero_lit0"
                if rhs_nm == "lit1" and len(literals) > 1 and float(literals[1]) == 0.0:
                    return False, "div_by_zero_lit1"
                if rhs_nm == "lit2" and len(literals) > 2 and float(literals[2]) == 0.0:
                    return False, "div_by_zero_lit2"
    return True, "ok"


def encode_direct_v3_to_tokens(p: ArenaDirectV3Program | None) -> list[int]:
    if p is None:
        return [DIRECT_V3_BOS_ID, DIRECT_V3_ABSTAIN_ID] + [DIRECT_V3_PAD_ID] * (
            DIRECT_V3_MAX_SEQ_LEN - 2
        )
    ok, msg = validate_direct_v3(p)
    if not ok:
        raise ValueError(f"invalid_v3_program:{msg}")
    return [DIRECT_V3_BOS_ID] + [
        DIRECT_V3_TOKEN_TO_ID[f"{pfx}:{val}"]
        for pfx, val in zip(_SLOT_PFX, canonical_direct_v3_key(p), strict=True)
    ]


def decode_tokens_to_direct_v3(tokens: list[int]) -> ArenaDirectV3Program | None:
    if len(tokens) < 2 or tokens[0] != DIRECT_V3_BOS_ID:
        raise ValueError("bad_v3_bos")
    if tokens[1] == DIRECT_V3_ABSTAIN_ID:
        if any(t != DIRECT_V3_PAD_ID for t in tokens[2:]):
            raise ValueError("trailing_after_abstain")
        return None
    if len(tokens) != DIRECT_V3_MAX_SEQ_LEN:
        raise ValueError(f"bad_v3_len:{len(tokens)}")
    parts: list[str] = []
    for tid, pfx in zip(tokens[1:], _SLOT_PFX, strict=True):
        if not (0 <= tid < DIRECT_V3_VOCAB_SIZE):
            raise ValueError("oob_v3_tid")
        ts = DIRECT_V3_VOCAB[tid]
        if not ts.startswith(pfx + ":"):
            raise ValueError(f"bad_v3_slot:{ts}:want={pfx}")
        parts.append(ts.split(":", 1)[1])
    p = ArenaDirectV3Program(
        family=parts[0],
        elem_type=parts[1],
        n_scalars=int(parts[2]),
        stage=parts[3],
        op1=parts[4],
        rhs1=parts[5],
        op2=parts[6],
        rhs2=parts[7],
        pred1=parts[8],
        prhs1=parts[9],
        comb=parts[10],
        pred2=parts[11],
        prhs2=parts[12],
        out_et=parts[13],
        aux=parts[14],
    )
    ok, msg = validate_direct_v3(p)
    if not ok:
        raise ValueError(f"invalid_decoded_v3:{msg}")
    return p


def _err_code(p: ArenaDirectV3Program, lits: list[int | float], default_ec: int) -> int:
    if p.op1 == "sub" and p.rhs1 in ("lit0", "lit1", "lit2"):
        idx = {"lit0": 0, "lit1": 1, "lit2": 2}[p.rhs1]
        if len(lits) > idx:
            return -abs(int(lits[idx]))
    return default_ec


def direct_v3_to_arena_micro_ir(
    p: ArenaDirectV3Program, literals: list[int | float]
) -> ArenaMicroIRSpec:
    """Direct in-memory lowering across all 4 Arena output modes."""
    if not _uses_v3_only(p):
        return direct_v2_to_arena_micro_ir(p, literals)

    ok, msg = validate_direct_v3(p, literals=literals)
    if not ok:
        raise ValueError(f"v3_validation_failed:{msg}")

    if p.aux in D_AUX:
        return _lower_shared_program(p, literals)

    et = p.elem_type
    om = direct_v3_output_mode(p)
    oet = et if p.out_et == "same" else p.out_et
    rec_types: tuple[str, ...] = ()
    early: tuple[ArenaGuard, ...] = ()
    post: tuple[ArenaGuard, ...] = ()
    vars_t: tuple[tuple[str, str, Expr], ...] = ()
    passes: tuple[ArenaPass, ...] = ()
    ret_e: Expr = 0

    if p.aux == "emit_scan_break":
        cond = _build_cond_v3(p, literals)
        assert cond is not None
        acc_init: Expr = 0
        upd: Expr = (
            ["add", "acc", "a[i]"]
            if p.stage == "sum"
            else (["xor", "acc", "a[i]"] if p.stage == "xor" else [p.stage, "acc", "a[i]"])
        )
        if p.stage in ("max", "min"):
            early = (ArenaGuard(cond=["eq", "n", 0], ret_expr=0),)
            vars_t = (("acc", "i32", "a[0]"), ("cnt", "i32", 0))
        else:
            vars_t = (("acc", "i32", acc_init), ("cnt", "i32", 0))
        body: tuple[Stmt, ...] = (
            {"op": "if", "cond": cond, "then": [{"op": "break"}], "else": []},
            {"op": "set", "var": "acc", "expr": upd},
            {"op": "emit", "expr": "acc"},
            {"op": "set", "var": "cnt", "expr": ["add", "cnt", 1]},
        )
        passes = (ArenaPass(start=0, end_offset=0, body=body),)
        ret_e = "cnt"

    elif p.aux == "rec_n_sum_minmax":
        z0: Expr = 0.0 if et == "f32" else 0
        rec_types = ("i32", "f32", "f32", "f32") if et == "f32" else ("i32", "i32", "i32", "i32")
        vt = "f32" if et == "f32" else "i32"
        early = (ArenaGuard(cond=["eq", "n", 0], ret_expr=["tuple", 0, z0, z0, z0]),)
        vars_t = (("tot", vt, z0), ("lo", vt, "a[0]"), ("hi", vt, "a[0]"))
        passes = (
            ArenaPass(
                start=0,
                end_offset=0,
                body=(
                    {"op": "set", "var": "tot", "expr": ["add", "tot", "a[i]"]},
                    {"op": "set", "var": "lo", "expr": ["min", "lo", "a[i]"]},
                    {"op": "set", "var": "hi", "expr": ["max", "hi", "a[i]"]},
                ),
            ),
        )
        ret_e = ["tuple", "n", "tot", "lo", "hi"]

    elif p.aux == "rec_two_acc_post":
        cond = _build_cond_v3(p, literals)
        assert cond is not None
        rec_types = ("i32", "i32", "i32", "i32")
        t1_e: Expr = "a[i]" if p.op1 == "id" else [p.op1, "a[i]", _res_val_v3(p.rhs1, et, literals)]
        vars_t = (
            ("sub", "i32", 0),
            ("acc2", "i32", 0),
            ("net", "i32", 0),
            ("post", "i32", 0),
            ("tot", "i32", 0),
        )
        post_expr: Expr = (
            "net" if p.op2 == "id" else [p.op2, "net", _res_val_v3(p.rhs2, et, literals)]
        )
        passes = (
            ArenaPass(
                start=0,
                end_offset=0,
                body=(
                    {"op": "set", "var": "sub", "expr": ["add", "sub", "a[i]"]},
                    {
                        "op": "if",
                        "cond": cond,
                        "then": [{"op": "set", "var": "acc2", "expr": ["add", "acc2", t1_e]}],
                        "else": [],
                    },
                ),
                post=(
                    {"op": "set", "var": "net", "expr": ["sub", "sub", "acc2"]},
                    {"op": "set", "var": "post", "expr": post_expr},
                    {"op": "set", "var": "tot", "expr": ["add", "net", "post"]},
                ),
            ),
        )
        ret_e = ["tuple", "sub", "acc2", "post", "tot"]

    elif p.aux == "res_streak_guard":
        cond = _build_cond_v3(p, literals)
        assert cond is not None
        streak_k = _i32_wrap(int(literals[0]))
        ec = _err_code(p, literals, -4)
        vars_t = (("cur", "i32", 0), ("worst", "i32", 0), ("tot", "i32", 0))
        passes = (
            ArenaPass(
                start=0,
                end_offset=0,
                body=(
                    {
                        "op": "if",
                        "cond": cond,
                        "then": [
                            {"op": "set", "var": "cur", "expr": ["add", "cur", 1]},
                            {"op": "set", "var": "tot", "expr": ["add", "tot", 1]},
                            {"op": "set", "var": "worst", "expr": ["max", "worst", "cur"]},
                        ],
                        "else": [{"op": "set", "var": "cur", "expr": 0}],
                    },
                ),
            ),
        )
        post = (ArenaGuard(cond=["ge", "worst", streak_k], ret_expr=["err", ec]),)
        ret_e = ["ok", "tot"]

    elif p.aux == "res_guard_count":
        c_bad = _build_pred_v3(p.pred1, p.prhs1, et, literals)
        c_ok = _build_pred_v3(p.pred2, p.prhs2, et, literals)
        ec = _err_code(p, literals, -3)
        early = (ArenaGuard(cond=["eq", "n", 0], ret_expr=["err", -1]),)
        vars_t = (("bad", "i32", 0), ("ok_cnt", "i32", 0))
        passes = (
            ArenaPass(
                start=0,
                end_offset=0,
                body=(
                    {
                        "op": "if",
                        "cond": c_bad,
                        "then": [{"op": "set", "var": "bad", "expr": 1}],
                        "else": [],
                    },
                    {
                        "op": "if",
                        "cond": c_ok,
                        "then": [{"op": "set", "var": "ok_cnt", "expr": ["add", "ok_cnt", 1]}],
                        "else": [],
                    },
                ),
            ),
        )
        post = (ArenaGuard(cond=["ne", "bad", 0], ret_expr=["err", ec]),)
        ret_e = ["ok", "ok_cnt"]

    elif p.aux == "fold_piecewise_continue":
        c_skip = _build_pred_v3(p.pred1, p.prhs1, et, literals)
        split_v = _res_val_v3(p.rhs1, et, literals)
        base_v = _res_val_v3(p.prhs2, et, literals)
        div2_v = _res_val_v3(p.rhs2, et, literals)
        vars_t = (("acc", "i32", 0),)
        passes = (
            ArenaPass(
                start=0,
                end_offset=0,
                body=(
                    {"op": "if", "cond": c_skip, "then": [{"op": "continue"}], "else": []},
                    {
                        "op": "if",
                        "cond": ["le", "a[i]", split_v],
                        "then": [
                            {
                                "op": "set",
                                "var": "acc",
                                "expr": ["add", "acc", ["div", "a[i]", split_v]],
                            }
                        ],
                        "else": [
                            {
                                "op": "set",
                                "var": "acc",
                                "expr": [
                                    "add",
                                    "acc",
                                    ["add", base_v, ["div", ["sub", "a[i]", split_v], div2_v]],
                                ],
                            }
                        ],
                    },
                ),
            ),
        )
        ret_e = "acc"

    else:
        raise ValueError(f"unsupported_v3_combo:{p}")

    spec = ArenaMicroIRSpec(
        elem_type=et,
        output_mode=om,
        ret_type="i32",
        n_scalars=p.n_scalars,
        out_elem_type=oet,
        record_types=rec_types,
        early_returns=early,
        vars=vars_t,
        passes=passes,
        return_expr=ret_e,
        post_returns=post,
    )
    ok_ir, msg_ir = validate_arena_micro_ir(spec)
    if not ok_ir:
        raise ValueError(f"v3_lowered_ir_invalid:{msg_ir}")
    return spec


def compile_and_run_direct_v3_wasm(
    mc: Any,
    p: ArenaDirectV3Program,
    literals: list[int | float],
    arr: list[int | float],
    s0: int | float = 0,
) -> dict[str, Any]:
    spec = direct_v3_to_arena_micro_ir(p, literals)
    mod = lower_arena_micro_ir_module(spec)
    return run_arena_micro_ir_wasm(mc, mod, spec, arr, s0)


def _allowed_rhs_v3(
    *,
    nsc: int,
    n_lits: int | None,
    lits: list[int | float] | None,
    op: str,
    include_x: bool,
    include_lit0_mul_s0: bool = False,
) -> list[str]:
    cands = ["zero"]
    if include_x:
        cands.insert(0, "x")
    if nsc >= 1:
        cands.append("s0")
    if n_lits is None or n_lits >= 1:
        cands.append("lit0")
        if include_lit0_mul_s0 and nsc >= 1:
            cands.append("lit0_mul_s0")
    if n_lits is None or n_lits >= 2:
        cands.append("lit1")
    if n_lits is None or n_lits >= 3:
        cands.append("lit2")
    if op in ("div", "sub_div", "add_div"):
        out = []
        for c in cands:
            if c == "zero":
                continue
            if c == "lit0" and lits is not None and len(lits) >= 1 and float(lits[0]) == 0.0:
                continue
            if c == "lit1" and lits is not None and len(lits) >= 2 and float(lits[1]) == 0.0:
                continue
            if c == "lit2" and lits is not None and len(lits) >= 3 and float(lits[2]) == 0.0:
                continue
            out.append(c)
        return out
    return cands


def legal_next_direct_v3_tokens(
    prefix: list[int],
    *,
    elem_type: str | None = None,
    n_scalars: int | None = None,
    output_mode: str | None = None,
    prompt: str | None = None,
    allow_abstain: bool = True,
) -> list[int]:
    """Strict prefix-only grammar mask for `ArenaDirectV3`."""
    pos = len(prefix)
    if pos == 0 or pos >= DIRECT_V3_MAX_SEQ_LEN:
        return []
    if pos == 1:
        mode_to_fams = {
            "scalar": ["scalar_fold", "scalar_adj"],
            "slice": ["slice_emit"],
            "result_i32": ["result_check"],
            "record": ["record_stats"],
        }
        fams = (
            mode_to_fams.get(output_mode, list(D3_FAMILIES)) if output_mode else list(D3_FAMILIES)
        )
        out = _d3ids("fam", fams)
        if allow_abstain:
            out.insert(0, DIRECT_V3_ABSTAIN_ID)
        return out
    if prefix[1] == DIRECT_V3_ABSTAIN_ID:
        return []
    fam = DIRECT_V3_VOCAB[prefix[1]].split(":", 1)[1]
    if pos == 2:
        if elem_type in D3_ELEM_TYPES:
            return _d3ids("etype", [elem_type])
        if fam in ("scalar_fold", "scalar_adj", "result_check"):
            return _d3ids("etype", ["i32", "u8"])
        return _d3ids("etype", D3_ELEM_TYPES)
    et = DIRECT_V3_VOCAB[prefix[2]].split(":", 1)[1]
    if pos == 3:
        if n_scalars in (0, 1):
            return _d3ids("nsc", [str(n_scalars)])
        return _d3ids("nsc", ["0", "1"])
    nsc = int(DIRECT_V3_VOCAB[prefix[3]].split(":", 1)[1])
    lits = extract_direct_v3_literals(prompt, et) if prompt is not None else None
    nl = len(lits) if lits is not None else None

    if pos == 4:
        if fam in ("scalar_fold", "scalar_adj"):
            return _d3ids("stage", D3_STAGES)
        if fam == "slice_emit":
            return _d3ids("stage", ["count", "sum", "xor", "max", "min"])
        return _d3ids("stage", ["count"])
    if pos == 5:
        if fam == "scalar_fold":
            return _d3ids("op1", [o for o in D3_OP1 if o != "f32_clamp"])
        if fam == "slice_emit":
            return _d3ids("op1", D3_OP1 if et == "f32" else [o for o in D3_OP1 if o != "f32_clamp"])
        if fam == "result_check":
            return _d3ids("op1", ["id", "add", "sub"])
        return _d3ids("op1", ["id"] if et == "f32" else ["id", "div", "mul"])
    op1 = DIRECT_V3_VOCAB[prefix[5]].split(":", 1)[1]
    if pos == 6:
        if op1 in _UNARY_OP1:
            return _d3ids("rhs1", ["none"])
        return _d3ids(
            "rhs1",
            _allowed_rhs_v3(
                nsc=nsc, n_lits=nl, lits=lits, op=op1, include_x=(fam != "result_check")
            ),
        )
    if pos == 7:
        if fam in ("scalar_fold", "slice_emit"):
            return _d3ids("op2", D3_OP2)
        if fam == "record_stats" and et != "f32":
            return _d3ids("op2", ["id", "div", "mul"])
        return _d3ids("op2", ["id"])
    op2 = DIRECT_V3_VOCAB[prefix[7]].split(":", 1)[1]
    if pos == 8:
        if op2 in _UNARY_OP2:
            return _d3ids("rhs2", ["none"])
        return _d3ids(
            "rhs2", _allowed_rhs_v3(nsc=nsc, n_lits=nl, lits=lits, op=op2, include_x=True)
        )
    if pos == 9:
        if fam == "scalar_adj":
            return _d3ids("pred", list(_CMP_PREDS))
        if fam == "result_check":
            return _d3ids("pred", [p for p in D3_PRED1 if p != "always"])
        return _d3ids("pred", D3_PRED1)
    pred1 = DIRECT_V3_VOCAB[prefix[9]].split(":", 1)[1]
    if pos == 10:
        if pred1 in _NO_RHS_P1:
            return _d3ids("prhs", ["none"])
        return _d3ids(
            "prhs", _allowed_rhs_v3(nsc=nsc, n_lits=nl, lits=lits, op="", include_x=False)
        )
    if pos == 11:
        if pred1 == "always":
            return _d3ids("comb", ["none"])
        cands = ["none", "land", "lor"]
        if fam == "scalar_fold":
            cands.append("else_x")
        return _d3ids("comb", cands)
    comb = DIRECT_V3_VOCAB[prefix[11]].split(":", 1)[1]
    if pos == 12:
        if comb not in ("land", "lor"):
            return _d3ids("pred2", ["none"])
        return _d3ids("pred2", [p for p in D3_PRED2 if p != "none"])
    if pos == 13:
        if comb not in ("land", "lor"):
            return _d3ids("prhs2", ["none"])
        return _d3ids(
            "prhs2",
            _allowed_rhs_v3(
                nsc=nsc, n_lits=nl, lits=lits, op="", include_x=False, include_lit0_mul_s0=True
            ),
        )
    if pos == 14:
        return _d3ids("oet", D3_OET) if fam == "slice_emit" else _d3ids("oet", ["same"])
    if pos == 15:
        if fam == "scalar_fold":
            cs = ["init0", "init_a0_empty0"]
            if pred1 != "always":
                cs.append("init1_empty0")
                if op1 == "div" and op2 == "div" and (nl is None or nl >= 3):
                    cs.append("fold_piecewise_continue")
            return _d3ids("aux", cs)
        if fam == "scalar_adj":
            return _d3ids("aux", ["adj_prev", "adj_next"])
        if fam == "slice_emit":
            oet = DIRECT_V3_VOCAB[prefix[14]].split(":", 1)[1]
            cands_s = ["emit_val", "emit_idx", "emit_adj_sub", "emit_adj_avg", "emit_adj_spike_idx"]
            if et == "f32" and oet != "i32":
                cands_s = [c for c in cands_s if c not in ("emit_idx", "emit_adj_spike_idx")]
            if (
                et != "f32"
                and oet == "same"
                and pred1 != "always"
                and DIRECT_V3_VOCAB[prefix[4]].split(":", 1)[1] in ("sum", "xor", "max", "min")
            ):
                cands_s.append("emit_scan_break")
            return _d3ids("aux", cands_s)
        if fam == "result_check":
            cands_r = [
                "res_ok_n",
                "res_ok_sum",
                "res_len_guard",
                "res_find_first",
                "res_while_first",
            ]
            if nsc < 1:
                cands_r = [c for c in cands_r if c != "res_len_guard"]
            if op1 in ("sub", "id") and (nl is None or nl >= 1):
                cands_r.append("res_streak_guard")
                if comb == "land":
                    cands_r.append("res_guard_count")
            return _d3ids("aux", cands_r)
        if fam == "record_stats":
            if et == "f32":
                return _d3ids("aux", ["rec_n_sum_minmax"] if pred1 == "always" else ["rec_cnt_sum"])
            cs_rec = (
                ["rec_minmax", "rec_minmax_sum", "rec_n_sum_minmax"] if pred1 == "always" else []
            )
            if pred1 != "always" and op1 in ("div", "mul", "id") and op2 in ("div", "mul", "id"):
                cs_rec.append("rec_two_acc_post")
            return _d3ids("aux", cs_rec)
    return []


__all__ = [
    "DIRECT_V3_ABSTAIN_ID",
    "DIRECT_V3_BOS_ID",
    "DIRECT_V3_MAX_SEQ_LEN",
    "DIRECT_V3_PAD_ID",
    "DIRECT_V3_TOKEN_TO_ID",
    "DIRECT_V3_VOCAB",
    "DIRECT_V3_VOCAB_SIZE",
    "TARGET_VERSION_V3",
    "ArenaDirectV3Program",
    "bind_direct_v3_literals",
    "canonical_direct_v3_key",
    "compile_and_run_direct_v3_wasm",
    "decode_tokens_to_direct_v3",
    "direct_v3_max_lit_needed",
    "direct_v3_output_mode",
    "direct_v3_to_arena_micro_ir",
    "encode_direct_v3_to_tokens",
    "extract_direct_v3_literals",
    "legal_next_direct_v3_tokens",
    "validate_direct_v3",
]
