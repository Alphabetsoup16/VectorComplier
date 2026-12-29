"""Unified multi-mode Direct Arena v2 codec (`V=115`, `L=16`).

Covers all 4 Arena output modes (`scalar`, `slice`, `result_i32`, `record`) across
`i32`, `u8`, and `f32`, lowering directly in-memory to `ArenaMicroIRSpec` and
fuel-bounded WebAssembly with zero emitted source-code tokens.
"""

from __future__ import annotations

import math
import re
from dataclasses import dataclass
from typing import Any

from .arena_micro_ir import (
    ArenaGuard,
    ArenaMicroIRSpec,
    ArenaPass,
    Expr,
    Stmt,
    _f32_round,
    lower_arena_micro_ir_module,
    run_arena_micro_ir_wasm,
    validate_arena_micro_ir,
)

INT32_MIN = -(1 << 31)
INT32_MAX = (1 << 31) - 1
CP_PAD_ID = 0
CP_BOS_ID = 1
CP_ABSTAIN_ID = 2

_BASE_FOLD_VOCAB: tuple[str, ...] = (
    "<pad>",
    "<bos>",
    "<abstain>",
    "fam:two_pass_expr_norm",
    "fam:window2_expr_fold",
    "fam:compact_expr_map",
    "fam:nested_pair_expr_fold",
    "etype:i32",
    "etype:u8",
    "etype:f32",
    "nsc:0",
    "nsc:1",
    "stage:sum",
    "stage:max",
    "stage:min",
    "stage:xor",
    "stage:count",
    "op1:add",
    "op1:sub",
    "op1:mul",
    "op1:min",
    "op1:max",
    "op1:abs_diff",
    "op1:xor",
    "op1:and",
    "rhs1:none",
    "rhs1:stat",
    "rhs1:s0",
    "rhs1:lit0",
    "rhs1:lit1",
    "rhs1:x",
    "rhs1:zero",
    "op2:id",
    "op2:add",
    "op2:sub",
    "op2:mul",
    "op2:min",
    "op2:max",
    "op2:abs_diff",
    "op2:xor",
    "op2:and",
    "op2:abs_f32",
    "rhs2:none",
    "rhs2:stat",
    "rhs2:s0",
    "rhs2:lit0",
    "rhs2:lit1",
    "rhs2:x",
    "rhs2:zero",
    "pred:always",
    "pred:gt",
    "pred:lt",
    "pred:ge",
    "pred:le",
    "pred:eq",
    "pred:ne",
    "pred:even",
    "pred:odd",
    "prhs:none",
    "prhs:zero",
    "prhs:s0",
    "prhs:lit0",
    "prhs:lit1",
    "fam:scalar_fold",
    "stage:or",
    "op1:id",
    "op1:div",
    "op1:abs",
    "op2:div",
    "pred:mask_all",
    "pred:mask_any",
    "comb:none",
    "comb:land",
    "comb:lor",
    "comb:else_x",
    "pred2:none",
    "pred2:gt",
    "pred2:lt",
    "pred2:ge",
    "pred2:le",
    "pred2:eq",
    "pred2:ne",
    "prhs2:none",
    "prhs2:zero",
    "prhs2:s0",
    "prhs2:lit0",
    "prhs2:lit1",
)


def _i32_wrap(v: int) -> int:
    return ((int(v) + (1 << 31)) & 0xFFFFFFFF) - (1 << 31)


TARGET_VERSION_V2 = "arena_direct_v2"
DIRECT_MAX_SEQ_LEN = 16  # [BOS, fam, etype, nsc, stage, op1, rhs1, op2, rhs2, pred1, prhs1, comb, pred2, prhs2, oet, aux]

_V2_NEW_TOKENS: tuple[str, ...] = (
    "fam:scalar_adj",
    "fam:slice_emit",
    "fam:result_check",
    "fam:record_stats",
    "stage:and",
    "op1:f32_clamp",
    "oet:same",
    "oet:i32",
    "oet:u8",
    "oet:f32",
    "aux:init0",
    "aux:init_a0_empty0",
    "aux:init1_empty0",
    "aux:adj_prev",
    "aux:adj_next",
    "aux:emit_val",
    "aux:emit_idx",
    "aux:emit_adj_sub",
    "aux:emit_adj_avg",
    "aux:emit_adj_spike_idx",
    "aux:res_ok_n",
    "aux:res_ok_sum",
    "aux:res_len_guard",
    "aux:res_find_first",
    "aux:rec_minmax",
    "aux:rec_minmax_sum",
    "aux:rec_cnt_sum",
    "aux:res_while_first",
)

DIRECT_VOCAB: tuple[str, ...] = (*_BASE_FOLD_VOCAB, *_V2_NEW_TOKENS)
DIRECT_TOKEN_TO_ID: dict[str, int] = {tok: i for i, tok in enumerate(DIRECT_VOCAB)}
DIRECT_VOCAB_SIZE = len(DIRECT_VOCAB)

DIRECT_PAD_ID = DIRECT_TOKEN_TO_ID["<pad>"]
DIRECT_BOS_ID = DIRECT_TOKEN_TO_ID["<bos>"]
DIRECT_ABSTAIN_ID = DIRECT_TOKEN_TO_ID["<abstain>"]
assert (DIRECT_PAD_ID, DIRECT_BOS_ID, DIRECT_ABSTAIN_ID) == (CP_PAD_ID, CP_BOS_ID, CP_ABSTAIN_ID)

D_FAMILIES: tuple[str, ...] = (
    "scalar_fold",
    "scalar_adj",
    "slice_emit",
    "result_check",
    "record_stats",
)
D_ELEM_TYPES: tuple[str, ...] = ("i32", "u8", "f32")
D_STAGES: tuple[str, ...] = ("sum", "count", "xor", "or", "and", "max", "min")
D_OP1: tuple[str, ...] = (
    "id",
    "abs",
    "add",
    "sub",
    "mul",
    "div",
    "min",
    "max",
    "xor",
    "and",
    "f32_clamp",
)
D_OP2: tuple[str, ...] = ("id", "add", "sub", "mul", "div", "min", "max", "xor", "and")
D_RHS: tuple[str, ...] = ("none", "x", "zero", "s0", "lit0", "lit1")
D_PRED1: tuple[str, ...] = (
    "always",
    "eq",
    "ne",
    "lt",
    "le",
    "gt",
    "ge",
    "even",
    "odd",
    "mask_all",
    "mask_any",
)
D_PRHS1: tuple[str, ...] = ("none", "zero", "s0", "lit0", "lit1")
D_COMB: tuple[str, ...] = ("none", "land", "lor", "else_x")
D_PRED2: tuple[str, ...] = ("none", "gt", "lt", "ge", "le", "eq", "ne")
D_PRHS2: tuple[str, ...] = ("none", "zero", "s0", "lit0", "lit1")
D_OET: tuple[str, ...] = ("same", "i32", "u8", "f32")
D_AUX: tuple[str, ...] = (
    "init0",
    "init_a0_empty0",
    "init1_empty0",
    "adj_prev",
    "adj_next",
    "emit_val",
    "emit_idx",
    "emit_adj_sub",
    "emit_adj_avg",
    "emit_adj_spike_idx",
    "res_ok_n",
    "res_ok_sum",
    "res_len_guard",
    "res_find_first",
    "res_while_first",
    "rec_minmax",
    "rec_minmax_sum",
    "rec_cnt_sum",
)

_SLOT_PFX: tuple[str, ...] = (
    "fam",
    "etype",
    "nsc",
    "stage",
    "op1",
    "rhs1",
    "op2",
    "rhs2",
    "pred",
    "prhs",
    "comb",
    "pred2",
    "prhs2",
    "oet",
    "aux",
)
_UNARY_OP1 = frozenset({"id", "abs"})
_UNARY_OP2 = frozenset({"id"})
_NO_RHS_P1 = frozenset({"always", "even", "odd"})
_CMP_PREDS = frozenset({"eq", "ne", "lt", "le", "gt", "ge"})

_V2_LIT_STRIP_RE = re.compile(
    r"\b(?:i32|i64|u8|u32|u64|f32|f64|s0|32-bit|64-bit|8-bit|bit\s+\d+|version\s+\d+|v\d+)\b|a\[i(?:\s*[+-]\s*\d+)?\]|range\(\s*\d+",
    flags=re.I,
)
_DIRECT_SHAPE_RE = re.compile(
    r"\b(?<![.+-])(?!4-field\s+(?:\w+\s+)?tuple\b)\d+[-\u2010\u2011](?:field|tuple)\b", re.I
)
_V2_INT_RE = re.compile(r"(?<![A-Za-z0-9_.])-?\d+(?!-bit\b|[A-Za-z0-9_.])")
_V2_FLT_RE = re.compile(r"(?<![A-Za-z0-9_.])-?\d+(?:\.\d+)?(?!-bit\b|[A-Za-z0-9_])")


def extract_direct_v2_literals(prompt: str, elem_type: str = "i32") -> list[int | float]:
    """Extract unique non-zero typed literals from raw prompt (`zero` has its own IR token)."""
    # A sentence terminator is not part of a decimal or a dotted identifier.
    if elem_type != "f32" and "." in prompt:
        prompt = re.sub(r"(?<=\d)\.(?=\s|$)", " ", prompt)
    return _scan_direct_literals(_DIRECT_SHAPE_RE.sub(" ", str(prompt)), elem_type)


def _scan_direct_literals(prompt: str, elem_type: str) -> list[int | float]:
    cleaned = _V2_LIT_STRIP_RE.sub(" ", prompt)
    out: list[int | float] = []
    if elem_type == "f32":
        for tok in _V2_FLT_RE.findall(cleaned):
            try:
                fv = _f32_round(float(tok))
            except ValueError:
                continue
            if fv == 0.0:
                continue
            if not any(math.isclose(float(x), fv, rel_tol=1e-6, abs_tol=1e-6) for x in out):
                out.append(fv)
        return out
    for tok in _V2_INT_RE.findall(cleaned):
        try:
            iv = _i32_wrap(int(tok))
        except ValueError:
            continue
        if iv == 0:
            continue
        if iv not in out:
            out.append(iv)
    return out


def _dids(pfx: str, vals: tuple[str, ...] | list[str]) -> list[int]:
    return [DIRECT_TOKEN_TO_ID[f"{pfx}:{v}"] for v in vals]


@dataclass(frozen=True)
class ArenaDirectV2Program:
    family: str  # D_FAMILIES
    elem_type: str  # "i32" | "u8" | "f32"
    n_scalars: int  # 0 | 1
    stage: str  # D_STAGES
    op1: str  # D_OP1
    rhs1: str  # D_RHS
    op2: str  # D_OP2
    rhs2: str  # D_RHS
    pred1: str  # D_PRED1
    prhs1: str  # D_PRHS1
    comb: str = "none"  # D_COMB
    pred2: str = "none"  # D_PRED2
    prhs2: str = "none"  # D_PRHS2
    out_et: str = "same"  # D_OET
    aux: str = "init0"  # D_AUX


def canonical_direct_v2_key(p: ArenaDirectV2Program) -> tuple[str, ...]:
    return (
        p.family,
        p.elem_type,
        str(p.n_scalars),
        p.stage,
        p.op1,
        p.rhs1,
        p.op2,
        p.rhs2,
        p.pred1,
        p.prhs1,
        p.comb,
        p.pred2,
        p.prhs2,
        p.out_et,
        p.aux,
    )


def direct_v2_output_mode(p: ArenaDirectV2Program) -> str:
    if p.family in ("scalar_fold", "scalar_adj"):
        return "scalar"
    if p.family == "slice_emit":
        return "slice"
    if p.family == "result_check":
        return "result_i32"
    if p.family == "record_stats":
        return "record"
    raise ValueError(f"bad_family:{p.family}")


def direct_v2_max_lit_needed(p: ArenaDirectV2Program) -> int:
    need = 0
    for nm in (p.rhs1, p.rhs2, p.prhs1, p.prhs2):
        if nm == "lit0":
            need = max(need, 1)
        elif nm == "lit1":
            need = max(need, 2)
    return need


def validate_direct_v2(
    p: ArenaDirectV2Program, literals: list[int | float] | None = None
) -> tuple[bool, str]:
    if p.family not in D_FAMILIES or p.elem_type not in D_ELEM_TYPES or p.n_scalars not in (0, 1):
        return False, "bad_header"
    if (
        p.stage not in D_STAGES
        or p.op1 not in D_OP1
        or p.op2 not in D_OP2
        or p.rhs1 not in D_RHS
        or p.rhs2 not in D_RHS
        or p.comb not in D_COMB
        or p.pred1 not in D_PRED1
        or p.pred2 not in D_PRED2
        or p.prhs1 not in D_PRHS1
        or p.prhs2 not in D_PRHS2
        or p.out_et not in D_OET
    ):
        return False, "bad_v2_slot"
    return _validate_shared_program(p, literals)


def _validate_shared_program(
    p: ArenaDirectV2Program, literals: list[int | float] | None
) -> tuple[bool, str]:
    if p.n_scalars == 0 and "s0" in (p.rhs1, p.rhs2, p.prhs1, p.prhs2):
        return False, "s0_without_scalar_param"
    if p.family == "scalar_fold":
        if p.aux not in ("init0", "init_a0_empty0", "init1_empty0") or p.out_et != "same":
            return False, "bad_scalar_fold_aux_oet"
        if p.aux == "init1_empty0" and p.pred1 == "always":
            return False, "init1_empty0_needs_pred"
        if p.elem_type == "f32":
            return False, "scalar_fold_int_only"
        if p.op1 == "f32_clamp":
            return False, "f32_clamp_only_f32"
    elif p.family == "scalar_adj":
        if p.aux not in ("adj_prev", "adj_next") or p.out_et != "same" or p.elem_type == "f32":
            return False, "bad_scalar_adj"
    elif p.family == "slice_emit":
        if p.aux not in (
            "emit_val",
            "emit_idx",
            "emit_adj_sub",
            "emit_adj_avg",
            "emit_adj_spike_idx",
        ):
            return False, "bad_slice_aux"
        if (
            p.aux in ("emit_idx", "emit_adj_spike_idx")
            and p.elem_type == "f32"
            and p.out_et != "i32"
        ):
            return False, "emit_idx_type_mismatch_f32"
    elif p.family == "result_check":
        if (
            p.aux
            not in ("res_ok_n", "res_ok_sum", "res_len_guard", "res_find_first", "res_while_first")
            or p.out_et != "same"
        ):
            return False, "bad_result_aux"
        if p.aux == "res_len_guard" and p.n_scalars < 1:
            return False, "res_len_guard_requires_s0"
        if p.pred1 == "always":
            return False, "result_check_needs_pred"
        if p.elem_type == "f32":
            return False, "result_int_only"
    elif p.family == "record_stats":
        if p.aux not in ("rec_minmax", "rec_minmax_sum", "rec_cnt_sum") or p.out_et != "same":
            return False, "bad_record_aux"
        if p.aux == "rec_cnt_sum" and p.elem_type != "f32":
            return False, "rec_cnt_sum_f32_only"
        if p.aux == "rec_cnt_sum" and p.pred1 == "always":
            return False, "rec_cnt_sum_needs_pred"
        if p.aux in ("rec_minmax", "rec_minmax_sum") and p.elem_type == "f32":
            return False, "rec_minmax_int_only"
        if p.aux in ("rec_minmax", "rec_minmax_sum") and p.pred1 != "always":
            return False, "rec_minmax_always_pred"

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
        return False, "comb_none_pred2"

    for op, rhs in ((p.op1, p.rhs1), (p.op2, p.rhs2)):
        if op == "div" and rhs == "zero":
            return False, "div_by_zero"
    if literals is not None:
        need = direct_v2_max_lit_needed(p)
        if len(literals) < need:
            return False, f"literal_oob:need={need}:got={len(literals)}"
        for op, rhs in ((p.op1, p.rhs1), (p.op2, p.rhs2)):
            if op == "div":
                if rhs == "lit0" and float(literals[0]) == 0.0:
                    return False, "div_by_zero_lit0"
                if rhs == "lit1" and float(literals[1]) == 0.0:
                    return False, "div_by_zero_lit1"
    return True, "ok"


def encode_direct_v2_to_tokens(p: ArenaDirectV2Program | None) -> list[int]:
    if p is None:
        return [DIRECT_BOS_ID, DIRECT_ABSTAIN_ID] + [DIRECT_PAD_ID] * (DIRECT_MAX_SEQ_LEN - 2)
    ok, msg = validate_direct_v2(p)
    if not ok:
        raise ValueError(f"invalid_direct_v2:{msg}")
    toks = [
        DIRECT_BOS_ID,
        DIRECT_TOKEN_TO_ID[f"fam:{p.family}"],
        DIRECT_TOKEN_TO_ID[f"etype:{p.elem_type}"],
        DIRECT_TOKEN_TO_ID[f"nsc:{p.n_scalars}"],
        DIRECT_TOKEN_TO_ID[f"stage:{p.stage}"],
        DIRECT_TOKEN_TO_ID[f"op1:{p.op1}"],
        DIRECT_TOKEN_TO_ID[f"rhs1:{p.rhs1}"],
        DIRECT_TOKEN_TO_ID[f"op2:{p.op2}"],
        DIRECT_TOKEN_TO_ID[f"rhs2:{p.rhs2}"],
        DIRECT_TOKEN_TO_ID[f"pred:{p.pred1}"],
        DIRECT_TOKEN_TO_ID[f"prhs:{p.prhs1}"],
        DIRECT_TOKEN_TO_ID[f"comb:{p.comb}"],
        DIRECT_TOKEN_TO_ID[f"pred2:{p.pred2}"],
        DIRECT_TOKEN_TO_ID[f"prhs2:{p.prhs2}"],
        DIRECT_TOKEN_TO_ID[f"oet:{p.out_et}"],
        DIRECT_TOKEN_TO_ID[f"aux:{p.aux}"],
    ]
    assert len(toks) == DIRECT_MAX_SEQ_LEN
    return toks


def decode_tokens_to_direct_v2(tokens: list[int]) -> ArenaDirectV2Program | None:
    if not tokens or tokens[0] != DIRECT_BOS_ID or len(tokens) < 2:
        raise ValueError("malformed_v2_tokens")
    if tokens[1] == DIRECT_ABSTAIN_ID:
        if any(t != DIRECT_PAD_ID for t in tokens[2:]):
            raise ValueError("trailing_after_abstain")
        return None
    if len(tokens) != DIRECT_MAX_SEQ_LEN:
        raise ValueError(f"bad_v2_len:{len(tokens)}")
    parts: list[str] = []
    for tid, pfx in zip(tokens[1:], _SLOT_PFX, strict=True):
        if not (0 <= tid < DIRECT_VOCAB_SIZE):
            raise ValueError("oob_v2_tid")
        ts = DIRECT_VOCAB[tid]
        if not ts.startswith(pfx + ":"):
            raise ValueError(f"bad_v2_slot:{ts}:want={pfx}")
        parts.append(ts.split(":", 1)[1])
    p = ArenaDirectV2Program(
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
    ok, msg = validate_direct_v2(p)
    if not ok:
        raise ValueError(f"invalid_decoded_v2:{msg}")
    return p


def _res_val(kind: str, et: str, lits: list[int | float]) -> Expr:
    if kind == "x":
        return "a[i]"
    if kind == "zero":
        return 0.0 if et == "f32" else 0
    if kind == "s0":
        return "s0"
    if kind == "lit0_mul_s0":
        return ["mul", _res_val("lit0", et, lits), "s0"]
    if kind == "lit2":
        return _f32_round(float(lits[2])) if et == "f32" else _i32_wrap(int(lits[2]))
    if kind == "lit0":
        return _f32_round(float(lits[0])) if et == "f32" else _i32_wrap(int(lits[0]))
    if kind == "lit1":
        return _f32_round(float(lits[1])) if et == "f32" else _i32_wrap(int(lits[1]))
    raise ValueError(f"bad_rhs:{kind}")


def _build_pred(
    pred: str, prhs: str, et: str, lits: list[int | float], value: Expr = "a[i]"
) -> Expr:
    if pred == "even":
        return ["eq", ["and", value, 1], 0]
    if pred == "odd":
        return ["ne", ["and", value, 1], 0]
    rv = _res_val(prhs, et, lits)
    if pred == "mask_all":
        return ["eq", ["and", value, rv], rv]
    if pred == "mask_any":
        return ["ne", ["and", value, rv], 0]
    return [pred, value, rv]


def _build_cond(p: ArenaDirectV2Program, lits: list[int | float]) -> Expr | None:
    if p.pred1 == "always":
        return None
    c1 = _build_pred(p.pred1, p.prhs1, p.elem_type, lits)
    if p.comb in ("land", "lor"):
        return [p.comb, c1, _build_pred(p.pred2, p.prhs2, p.elem_type, lits)]
    return c1


def _build_val_expr(p: ArenaDirectV2Program, lits: list[int | float]) -> Expr:
    if p.op1 == "id":
        t1: Expr = "a[i]"
    elif p.op1 == "abs":
        t1 = ["abs", "a[i]"]
    elif p.op1 == "f32_clamp":
        t1 = ["min", _res_val(p.rhs1, "f32", lits), ["max", 0.0, "a[i]"]]
    elif p.op1 in ("sub_div", "add_div"):
        op = "sub" if p.op1 == "sub_div" else "add"
        t1 = [op, "a[i]", ["div", "a[i]", _res_val(p.rhs1, p.elem_type, lits)]]
    else:
        t1 = [p.op1, "a[i]", _res_val(p.rhs1, p.elem_type, lits)]
    if p.op2 == "id":
        return t1
    return [p.op2, t1, _res_val(p.rhs2, p.elem_type, lits)]


def _result_code(p: ArenaDirectV2Program, literals: list[int | float]) -> int:
    if p.rhs1 in ("lit0", "lit1", "lit2"):
        value = int(literals[int(p.rhs1[-1])])
        if p.op1 == "sub":
            return -abs(value)
        if p.op1 == "add":
            return _i32_wrap(value)
    return -1


def direct_v2_to_arena_micro_ir(
    p: ArenaDirectV2Program, literals: list[int | float]
) -> ArenaMicroIRSpec:
    """Direct in-memory lowering across all 4 Arena output modes (0 Python/JSON/parser)."""
    ok, msg = validate_direct_v2(p, literals=literals)
    if not ok:
        raise ValueError(f"v2_validation_failed:{msg}")
    return _lower_shared_program(p, literals, implicit_sum_error=True)


def _fold_update(stage: str, value: Expr) -> Stmt:
    if stage in ("max", "min"):
        cmp = "gt" if stage == "max" else "lt"
        assign = {"op": "set", "var": "acc", "expr": value}
        return {"op": "if", "cond": [cmp, value, "acc"], "then": [assign], "else": []}
    op = "add" if stage in ("sum", "count") else stage
    return {"op": "set", "var": "acc", "expr": [op, "acc", 1 if stage == "count" else value]}


def _lower_shared_program(
    p: ArenaDirectV2Program,
    literals: list[int | float],
    *,
    implicit_sum_error: bool = False,
) -> ArenaMicroIRSpec:
    """Lower validated shared control flow with operands from either Direct vocabulary."""
    et = p.elem_type
    oet = et if p.out_et == "same" else p.out_et
    om = direct_v2_output_mode(p)
    early: tuple[ArenaGuard, ...] = ()
    post: tuple[ArenaGuard, ...] = ()
    rec_types: tuple[str, ...] = ()
    vars_t: tuple[tuple[str, str, Expr], ...] = (("acc", "i32", 0),)
    ret_e: Expr = "acc"

    if p.family == "scalar_fold":
        val_e = _build_val_expr(p, literals)
        upd = _fold_update(p.stage, val_e)
        cond = _build_cond(p, literals)
        if cond is None:
            body: tuple[Stmt, ...] = (upd,)
        else:
            eb = [_fold_update(p.stage, "a[i]")] if p.comb == "else_x" else []
            body = ({"op": "if", "cond": cond, "then": [upd], "else": eb},)
        if p.aux == "init_a0_empty0":
            early = (ArenaGuard(["eq", "n", 0], 0),)
            vars_t = (("acc", "i32", "a[0]"),)
            passes = (ArenaPass(start=1, end_offset=0, body=body),)
        elif p.aux == "init1_empty0":
            early = (ArenaGuard(["eq", "n", 0], 0),)
            vars_t = (("acc", "i32", 1),)
            passes = (ArenaPass(start=0, end_offset=0, body=body),)
        else:
            passes = (ArenaPass(start=0, end_offset=0, body=body),)

    elif p.family == "scalar_adj":
        if p.aux == "adj_next":
            c_l = _build_pred(p.pred1, p.prhs1, et, literals)
            if p.comb in ("land", "lor"):
                c_l = [p.comb, c_l, _build_pred(p.pred2, p.prhs2, et, literals, "a[i+1]")]
            body = (
                {
                    "op": "if",
                    "cond": c_l,
                    "then": [{"op": "set", "var": "acc", "expr": ["add", "acc", 1]}],
                    "else": [],
                },
            )
            passes = (ArenaPass(start=0, end_offset=-1, body=body),)
        else:
            # adj_prev: range(1, n)
            if p.stage == "max":
                body = (
                    {
                        "op": "if",
                        "cond": ["gt", ["abs", ["sub", "a[i]", "a[i-1]"]], "acc"],
                        "then": [
                            {"op": "set", "var": "acc", "expr": ["abs", ["sub", "a[i]", "a[i-1]"]]}
                        ],
                        "else": [],
                    },
                )
            else:
                body = (
                    {
                        "op": "if",
                        "cond": [p.pred1, "a[i]", "a[i-1]"],
                        "then": [{"op": "set", "var": "acc", "expr": ["add", "acc", 1]}],
                        "else": [],
                    },
                )
            passes = (ArenaPass(start=1, end_offset=0, body=body),)

    elif p.family == "slice_emit":
        if p.aux == "emit_adj_sub":
            body = (
                {"op": "emit", "expr": ["sub", "a[i]", "a[i-1]"]},
                {"op": "set", "var": "acc", "expr": ["add", "acc", 1]},
            )
            passes = (ArenaPass(start=1, end_offset=0, body=body),)
        elif p.aux == "emit_adj_avg":
            body = (
                {"op": "emit", "expr": ["div", ["add", "a[i-1]", "a[i]"], 2.0]},
                {"op": "set", "var": "acc", "expr": ["add", "acc", 1]},
            )
            passes = (ArenaPass(start=1, end_offset=0, body=body),)
        elif p.aux == "emit_adj_spike_idx":
            rv = _res_val(p.prhs1, et, literals)
            body = (
                {
                    "op": "if",
                    "cond": [p.pred1, ["abs", ["sub", "a[i]", "a[i-1]"]], rv],
                    "then": [
                        {"op": "emit", "expr": "i"},
                        {"op": "set", "var": "acc", "expr": ["add", "acc", 1]},
                    ],
                    "else": [],
                },
            )
            passes = (ArenaPass(start=1, end_offset=0, body=body),)
        else:
            emit_e: Expr = "i" if p.aux == "emit_idx" else _build_val_expr(p, literals)
            cond = _build_cond(p, literals)
            st_emit: list[Stmt] = [
                {"op": "emit", "expr": emit_e},
                {"op": "set", "var": "acc", "expr": ["add", "acc", 1]},
            ]
            body = (
                tuple(st_emit)
                if cond is None
                else ({"op": "if", "cond": cond, "then": st_emit, "else": []},)
            )
            passes = (ArenaPass(start=0, end_offset=0, body=body),)

    elif p.family == "result_check":
        cond = _build_cond(p, literals)
        assert cond is not None or p.aux == "res_while_first"
        if p.aux == "res_len_guard":
            # If n==0 -> err(-1); n>s0 -> err(-2); pred -> err(-3); else ok(n)
            early = (
                ArenaGuard(["eq", "n", 0], ["err", -1]),
                ArenaGuard(["gt", "n", "s0"], ["err", -2]),
            )
            vars_t = ()
            body = (
                {
                    "op": "if",
                    "cond": cond,
                    "then": [{"op": "ret", "expr": ["err", -3]}],
                    "else": [],
                },
            )
            passes = (ArenaPass(start=0, end_offset=0, body=body),)
            ret_e = ["ok", "n"]
        elif p.aux == "res_find_first":
            early = (ArenaGuard(["eq", "n", 0], ["err", -1]),)
            vars_t = ()
            body = (
                {
                    "op": "if",
                    "cond": cond,
                    "then": [{"op": "ret", "expr": ["ok", "i"]}],
                    "else": [],
                },
            )
            passes = (ArenaPass(start=0, end_offset=0, body=body),)
            ret_e = ["err", -2]
        elif p.aux == "res_while_first":

            def _sub_wi(e: Any) -> Any:
                if e == "a[i]":
                    return ["at", "_wi"]
                if isinstance(e, list):
                    return [_sub_wi(x) for x in e]
                return e

            vars_t = (("_wi", "i32", 0), ("pos", "i32", -1))
            wcond = _sub_wi(cond) if cond is not None else ["lt", ["at", "_wi"], 0]
            body = (
                {
                    "op": "if",
                    "cond": wcond,
                    "then": [{"op": "set", "var": "pos", "expr": "_wi"}, {"op": "break"}],
                    "else": [],
                },
                {"op": "set", "var": "_wi", "expr": ["add", "_wi", 1]},
            )
            passes = (
                ArenaPass(
                    start=0, end_offset=0, body=body, kind="while", while_cond=["lt", "_wi", "n"]
                ),
            )
            post = (ArenaGuard(["lt", "pos", 0], ["err", -1]),)
            ret_e = ["ok", "pos"]
        elif p.aux == "res_ok_sum":
            err_c: Expr = _result_code(p, literals)
            if (
                implicit_sum_error
                and p.op1 == "id"
                and direct_v2_max_lit_needed(p) >= 1
                and "lit0" not in (p.prhs1, p.prhs2)
            ):
                err_c = _res_val("lit0", et, literals)
            body = (
                {
                    "op": "if",
                    "cond": cond,
                    "then": [{"op": "ret", "expr": ["err", err_c]}],
                    "else": [],
                },
                {"op": "set", "var": "acc", "expr": ["add", "acc", "a[i]"]},
            )
            passes = (ArenaPass(start=0, end_offset=0, body=body),)
            ret_e = ["ok", "acc"]
        else:  # res_ok_n
            err_c = _result_code(p, literals)
            vars_t = ()
            body = (
                {
                    "op": "if",
                    "cond": cond,
                    "then": [{"op": "ret", "expr": ["err", err_c]}],
                    "else": [],
                },
            )
            passes = (ArenaPass(start=0, end_offset=0, body=body),)
            ret_e = ["ok", "n"]

    elif p.family == "record_stats":
        if p.aux == "rec_minmax":
            rec_types = ("i32", "i32")
            early = (ArenaGuard(["eq", "n", 0], ["tuple", 0, 0]),)
            vars_t = (("mn", "i32", "a[0]"), ("mx", "i32", "a[0]"))
            body = (
                {"op": "set", "var": "mn", "expr": ["min", "mn", "a[i]"]},
                {"op": "set", "var": "mx", "expr": ["max", "mx", "a[i]"]},
            )
            passes = (ArenaPass(start=1, end_offset=0, body=body),)
            ret_e = ["tuple", "mn", "mx"]
        elif p.aux == "rec_minmax_sum":
            rec_types = ("i32", "i32", "i32")
            early = (ArenaGuard(["eq", "n", 0], ["tuple", 0, 0, 0]),)
            vars_t = (("mn", "i32", "a[0]"), ("mx", "i32", "a[0]"), ("s", "i32", "a[0]"))
            body = (
                {"op": "set", "var": "mn", "expr": ["min", "mn", "a[i]"]},
                {"op": "set", "var": "mx", "expr": ["max", "mx", "a[i]"]},
                {"op": "set", "var": "s", "expr": ["add", "s", "a[i]"]},
            )
            passes = (ArenaPass(start=1, end_offset=0, body=body),)
            ret_e = ["tuple", "mn", "mx", "s"]
        else:  # rec_cnt_sum (f32)
            rec_types = ("i32", "f32")
            vars_t = (("c", "i32", 0), ("s", "f32", 0.0))
            cond = _build_cond(p, literals)
            assert cond is not None
            body = (
                {
                    "op": "if",
                    "cond": cond,
                    "then": [
                        {"op": "set", "var": "c", "expr": ["add", "c", 1]},
                        {"op": "set", "var": "s", "expr": ["add", "s", "a[i]"]},
                    ],
                    "else": [],
                },
            )
            passes = (ArenaPass(start=0, end_offset=0, body=body),)
            ret_e = ["tuple", "c", "s"]
    else:
        raise ValueError(f"unsupported_family:{p.family}")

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
        raise ValueError(f"v2_lowered_ir_invalid:{msg_ir}")
    return spec


def compile_and_run_direct_v2_wasm(
    mc: Any,
    p: ArenaDirectV2Program,
    literals: list[int | float],
    arr: list[int | float],
    s0: int | float = 0,
) -> dict[str, Any]:
    spec = direct_v2_to_arena_micro_ir(p, literals)
    mod = lower_arena_micro_ir_module(spec)
    return run_arena_micro_ir_wasm(mc, mod, spec, arr, s0)


def _allowed_rhs_v2(
    *, nsc: int, n_lits: int | None, lits: list[int | float] | None, op: str, include_x: bool
) -> list[str]:
    cands = ["zero"]
    if include_x:
        cands.insert(0, "x")
    if nsc >= 1:
        cands.append("s0")
    if n_lits is None or n_lits >= 1:
        cands.append("lit0")
    if n_lits is None or n_lits >= 2:
        cands.append("lit1")
    if op == "div":
        out = []
        for c in cands:
            if c == "zero":
                continue
            if c == "lit0" and lits is not None and len(lits) >= 1 and float(lits[0]) == 0.0:
                continue
            if c == "lit1" and lits is not None and len(lits) >= 2 and float(lits[1]) == 0.0:
                continue
            out.append(c)
        return out
    return cands


def legal_next_direct_v2_tokens(
    prefix: list[int],
    *,
    elem_type: str | None = None,
    n_scalars: int | None = None,
    output_mode: str | None = None,
    prompt: str | None = None,
    allow_abstain: bool = True,
) -> list[int]:
    """Strict prefix-only grammar mask for `ArenaDirectV2` (zero hidden metadata!)."""
    pos = len(prefix)
    if pos == 0 or pos >= DIRECT_MAX_SEQ_LEN:
        return []
    if pos == 1:
        mode_to_fams = {
            "scalar": ["scalar_fold", "scalar_adj"],
            "slice": ["slice_emit"],
            "result_i32": ["result_check"],
            "record": ["record_stats"],
        }
        fams = mode_to_fams.get(output_mode, list(D_FAMILIES)) if output_mode else list(D_FAMILIES)
        out = _dids("fam", fams)
        if allow_abstain:
            out.insert(0, DIRECT_ABSTAIN_ID)
        return out
    if prefix[1] == DIRECT_ABSTAIN_ID:
        return []
    fam = DIRECT_VOCAB[prefix[1]].split(":", 1)[1]
    if pos == 2:
        if elem_type in D_ELEM_TYPES:
            return _dids("etype", [elem_type])
        if fam in ("scalar_fold", "scalar_adj", "result_check"):
            return _dids("etype", ["i32", "u8"])
        return _dids("etype", D_ELEM_TYPES)
    et = DIRECT_VOCAB[prefix[2]].split(":", 1)[1]
    if pos == 3:
        if n_scalars in (0, 1):
            return _dids("nsc", [str(n_scalars)])
        return _dids("nsc", ["0", "1"])
    nsc = int(DIRECT_VOCAB[prefix[3]].split(":", 1)[1])
    lits = extract_direct_v2_literals(prompt, et) if prompt is not None else None
    nl = len(lits) if lits is not None else None

    if pos == 4:
        return (
            _dids("stage", D_STAGES)
            if fam in ("scalar_fold", "scalar_adj")
            else _dids("stage", ["count"])
        )
    if pos == 5:
        if fam == "scalar_fold":
            return _dids("op1", [o for o in D_OP1 if o != "f32_clamp"])
        if fam == "slice_emit":
            return _dids("op1", D_OP1 if et == "f32" else [o for o in D_OP1 if o != "f32_clamp"])
        if fam == "result_check":
            return _dids("op1", ["id", "add", "sub"])
        return _dids("op1", ["id"])
    op1 = DIRECT_VOCAB[prefix[5]].split(":", 1)[1]
    if pos == 6:
        if op1 in _UNARY_OP1:
            return _dids("rhs1", ["none"])
        return _dids(
            "rhs1",
            _allowed_rhs_v2(
                nsc=nsc, n_lits=nl, lits=lits, op=op1, include_x=(fam != "result_check")
            ),
        )
    if pos == 7:
        return _dids("op2", D_OP2) if fam in ("scalar_fold", "slice_emit") else _dids("op2", ["id"])
    op2 = DIRECT_VOCAB[prefix[7]].split(":", 1)[1]
    if pos == 8:
        if op2 in _UNARY_OP2:
            return _dids("rhs2", ["none"])
        return _dids("rhs2", _allowed_rhs_v2(nsc=nsc, n_lits=nl, lits=lits, op=op2, include_x=True))
    if pos == 9:
        if fam == "scalar_adj":
            return _dids("pred", list(_CMP_PREDS))
        if fam == "result_check" or (fam == "record_stats" and et == "f32"):
            return _dids("pred", [p for p in D_PRED1 if p != "always"])
        if fam == "record_stats" and et != "f32":
            return _dids("pred", ["always"])
        return _dids("pred", D_PRED1)
    pred1 = DIRECT_VOCAB[prefix[9]].split(":", 1)[1]
    if pos == 10:
        if pred1 in _NO_RHS_P1:
            return _dids("prhs", ["none"])
        return _dids("prhs", _allowed_rhs_v2(nsc=nsc, n_lits=nl, lits=lits, op="", include_x=False))
    if pos == 11:
        if pred1 == "always":
            return _dids("comb", ["none"])
        cands = ["none", "land", "lor"]
        if fam == "scalar_fold":
            cands.append("else_x")
        return _dids("comb", cands)
    comb = DIRECT_VOCAB[prefix[11]].split(":", 1)[1]
    if pos == 12:
        if comb not in ("land", "lor"):
            return _dids("pred2", ["none"])
        return _dids("pred2", [p for p in D_PRED2 if p != "none"])
    if pos == 13:
        if comb not in ("land", "lor"):
            return _dids("prhs2", ["none"])
        return _dids(
            "prhs2", _allowed_rhs_v2(nsc=nsc, n_lits=nl, lits=lits, op="", include_x=False)
        )
    if pos == 14:
        return _dids("oet", D_OET) if fam == "slice_emit" else _dids("oet", ["same"])
    if pos == 15:
        if fam == "scalar_fold":
            return _dids(
                "aux",
                ["init0", "init_a0_empty0"]
                if pred1 == "always"
                else ["init0", "init_a0_empty0", "init1_empty0"],
            )
        if fam == "scalar_adj":
            return _dids("aux", ["adj_prev", "adj_next"])
        if fam == "slice_emit":
            oet = DIRECT_VOCAB[prefix[14]].split(":", 1)[1]
            cands_s = ["emit_val", "emit_idx", "emit_adj_sub", "emit_adj_avg", "emit_adj_spike_idx"]
            if et == "f32" and oet != "i32":
                cands_s = [c for c in cands_s if c not in ("emit_idx", "emit_adj_spike_idx")]
            return _dids("aux", cands_s)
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
            return _dids("aux", cands_r)
        if fam == "record_stats":
            return _dids(
                "aux", ["rec_cnt_sum"] if et == "f32" else ["rec_minmax", "rec_minmax_sum"]
            )
    return []


def greedy_direct_v2_with_confidence(
    sf: Any,
    *,
    prompt: str,
    elem_type: str | None = None,
    n_scalars: int | None = None,
    output_mode: str | None = None,
) -> dict[str, Any]:
    p1_logits = sf([[DIRECT_BOS_ID]])[0]
    p1_legal = legal_next_direct_v2_tokens(
        [DIRECT_BOS_ID],
        elem_type=elem_type,
        n_scalars=n_scalars,
        output_mode=output_mode,
        prompt=prompt,
        allow_abstain=True,
    )
    m = max(p1_logits[t] for t in p1_legal)
    exps = {t: math.exp(p1_logits[t] - m) for t in p1_legal}
    z = sum(exps.values())
    probs = {t: v / z for t, v in exps.items()}
    best_t = max(p1_legal, key=lambda t: p1_logits[t])
    if best_t == DIRECT_ABSTAIN_ID:
        return {
            "tokens": [DIRECT_BOS_ID, DIRECT_ABSTAIN_ID]
            + [DIRECT_PAD_ID] * (DIRECT_MAX_SEQ_LEN - 2),
            "program": None,
            "abstained": True,
            "min_step_prob": 0.0,
            "min_margin": 0.0,
            "mean_log_prob": -1e9,
            "abstain_prob": float(probs.get(DIRECT_ABSTAIN_ID, 0.0)),
        }
    seq = [DIRECT_BOS_ID, best_t]
    p1_sorted = sorted(probs.values(), reverse=True)
    step_probs: list[float] = [float(p1_sorted[0])]
    step_margins: list[float] = [
        float(p1_sorted[0] - (p1_sorted[1] if len(p1_sorted) > 1 else 0.0))
    ]
    step_logp: list[float] = [math.log(max(float(p1_sorted[0]), 1e-12))]
    while len(seq) < DIRECT_MAX_SEQ_LEN:
        leg = legal_next_direct_v2_tokens(
            seq,
            elem_type=elem_type,
            n_scalars=n_scalars,
            output_mode=output_mode,
            prompt=prompt,
            allow_abstain=False,
        )
        if not leg:
            break
        if len(leg) == 1:
            seq.append(leg[0])
        else:
            row_l = sf([seq])[0]
            ml = max(row_l[t] for t in leg)
            ex = {t: math.exp(row_l[t] - ml) for t in leg}
            zl = sum(ex.values())
            ps = sorted((v / zl for v in ex.values()), reverse=True)
            bt = max(leg, key=lambda t: row_l[t])
            step_probs.append(float(ps[0]))
            step_margins.append(float(ps[0] - (ps[1] if len(ps) > 1 else 0.0)))
            step_logp.append(math.log(max(float(ps[0]), 1e-12)))
            seq.append(bt)
    try:
        prog = decode_tokens_to_direct_v2(seq)
    except ValueError:
        prog = None
    return {
        "tokens": seq,
        "program": prog,
        "abstained": prog is None,
        "min_step_prob": float(min(step_probs)) if step_probs else 0.0,
        "min_margin": float(min(step_margins))
        if step_margins
        else (1.0 if prog is not None else 0.0),
        "mean_log_prob": float(sum(step_logp) / len(step_logp)) if step_logp else 0.0,
        "abstain_prob": float(probs.get(DIRECT_ABSTAIN_ID, 0.0)),
    }


__all__ = [
    "DIRECT_ABSTAIN_ID",
    "DIRECT_BOS_ID",
    "DIRECT_MAX_SEQ_LEN",
    "DIRECT_PAD_ID",
    "DIRECT_TOKEN_TO_ID",
    "DIRECT_VOCAB",
    "DIRECT_VOCAB_SIZE",
    "D_AUX",
    "D_COMB",
    "D_ELEM_TYPES",
    "D_FAMILIES",
    "D_OET",
    "D_OP1",
    "D_OP2",
    "D_PRED1",
    "D_PRED2",
    "D_PRHS1",
    "D_PRHS2",
    "D_RHS",
    "D_STAGES",
    "INT32_MAX",
    "INT32_MIN",
    "TARGET_VERSION_V2",
    "ArenaDirectV2Program",
    "canonical_direct_v2_key",
    "compile_and_run_direct_v2_wasm",
    "decode_tokens_to_direct_v2",
    "direct_v2_max_lit_needed",
    "direct_v2_output_mode",
    "direct_v2_to_arena_micro_ir",
    "encode_direct_v2_to_tokens",
    "extract_direct_v2_literals",
    "greedy_direct_v2_with_confidence",
    "legal_next_direct_v2_tokens",
    "validate_direct_v2",
]
