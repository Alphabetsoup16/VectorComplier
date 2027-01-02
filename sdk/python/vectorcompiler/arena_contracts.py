"""Declarative Z3 postcondition contracts and concrete fallback checker for `ArenaMicroIR`.

Zero-ML public module enabling contract-guided verification (Contract-CEGAR):
Z3 ``BitVec(32)`` verifies a validated ``ArenaMicroIRSpec`` against composable declarative
postconditions and returns exact counterexample inputs plus the violated clause name for repair.
When Z3 is unavailable, returns ``unknown``, or the contract/kernel uses ``f32``, verification
falls back cleanly to deterministic tuple-normalized concrete checking.
"""

from __future__ import annotations

import hashlib
import json
import math
import re
import struct
from dataclasses import dataclass
from typing import Any

from .arena_micro_ir import (
    MAX_OUT_ELEMS,
    ArenaMicroIRSpec,
    _effective_b_elem_type,
    _sym_eval_arena_micro_ir,
    elem_stride,
    eval_arena_micro_ir_exact,
)

ALLOWED_PRECONDITIONS: frozenset[str] = frozenset(
    {
        "a_non_decreasing",
        "b_non_decreasing",
        "s0_positive",
        "s0_non_negative",
    }
)

ALLOWED_CLAUSE_KINDS: frozenset[str] = frozenset(
    {
        "non_decreasing",
        "strictly_increasing",
        "same_multiset_a",
        "same_multiset_union_ab",
        "exact_distinct_common_ab",
        "count_distinct_common_ab",
        "result_err_iff_empty",
        "upper_median_a",
        "prefix_max_a",
        "window_max_s0",
        "histogram_buckets",
        "first_substring_u8",
        "mode_bucket_u8",
        "pairwise_eq_count",
        "two_sum_s0",
        "dot_product_ab",
        "house_robber_1d",
        "pair_match_record_ab",
        "weighted_clamp_sum_f32",
        "len_eq",
        "non_negative",
        "elem_bounds",
        "sum_eq",
    }
)

CLAUSE_OUTPUT_MODES: dict[str, frozenset[str]] = {
    # result_i32 clauses
    "result_err_iff_empty": frozenset({"result_i32"}),
    "upper_median_a": frozenset({"result_i32"}),
    "first_substring_u8": frozenset({"result_i32"}),
    "mode_bucket_u8": frozenset({"result_i32"}),
    "two_sum_s0": frozenset({"result_i32"}),
    # slice clauses
    "non_decreasing": frozenset({"slice"}),
    "strictly_increasing": frozenset({"slice"}),
    "same_multiset_a": frozenset({"slice"}),
    "same_multiset_union_ab": frozenset({"slice"}),
    "exact_distinct_common_ab": frozenset({"slice"}),
    "prefix_max_a": frozenset({"slice"}),
    "window_max_s0": frozenset({"slice"}),
    "histogram_buckets": frozenset({"slice"}),
    "len_eq": frozenset({"slice"}),
    "elem_bounds": frozenset({"slice"}),
    # record clauses
    "pair_match_record_ab": frozenset({"record"}),
    # scalar clauses
    "count_distinct_common_ab": frozenset({"scalar"}),
    "pairwise_eq_count": frozenset({"scalar"}),
    "dot_product_ab": frozenset({"scalar"}),
    "house_robber_1d": frozenset({"scalar"}),
    "weighted_clamp_sum_f32": frozenset({"scalar"}),
    # generic numeric clauses usable on scalar or slice
    "non_negative": frozenset({"scalar", "slice"}),
    "sum_eq": frozenset({"scalar", "slice"}),
}

TWO_INPUT_CLAUSES: frozenset[str] = frozenset(
    k for k in ALLOWED_CLAUSE_KINDS if k.endswith("_ab") or k == "first_substring_u8"
)

CLAUSE_ELEM_TYPES: dict[str, frozenset[str]] = {
    "weighted_clamp_sum_f32": frozenset({"f32"}),
    "first_substring_u8": frozenset({"u8"}),
    "mode_bucket_u8": frozenset({"u8"}),
}

GENERAL_COMPOSABLE_CLAUSES: frozenset[str] = frozenset(
    {
        "non_decreasing",
        "strictly_increasing",
        "non_negative",
        "elem_bounds",
        "len_eq",
        "result_err_iff_empty",
        "sum_eq",
    }
)

_CONCRETE_ONLY_CLAUSES: frozenset[str] = frozenset({"weighted_clamp_sum_f32"})
_BW = 32
_I32_MIN = -(1 << 31)


def _i32(x: int) -> int:
    v = int(x) & 0xFFFFFFFF
    return v - 0x100000000 if v >= 0x80000000 else v


def _f32(x: float) -> float:
    return float(struct.unpack("<f", struct.pack("<f", float(x)))[0])


def _is_json_safe(val: Any) -> bool:
    if val is None or isinstance(val, (bool, int, str)):
        return True
    if isinstance(val, float):
        return math.isfinite(val)
    if isinstance(val, list):
        return all(_is_json_safe(x) for x in val)
    if isinstance(val, dict):
        return all(isinstance(k, str) and _is_json_safe(v) for k, v in val.items())
    return False


def _decode_arena_output(
    spec: ArenaMicroIRSpec,
    ret_val: Any,
    out_bytes: bytes,
) -> tuple[str, Any]:
    """Decode raw Arena output into ``(kind, normalized_value)``.

    Records normalize to ``tuple`` and ``result_i32`` outputs normalize to ``(tag, value)``.
    """
    raw = bytes(out_bytes or b"")
    if spec.output_mode == "scalar":
        return "scalar", ret_val
    if spec.output_mode == "slice":
        count = int(ret_val) if ret_val is not None else -1
        if not 0 <= count <= MAX_OUT_ELEMS or len(raw) != count * elem_stride(spec.out_elem_type):
            raise ValueError("invalid_slice_length")
        if spec.out_elem_type == "u8":
            return "slice", list(raw[:count])
        fmt = "<" + ("f" if spec.out_elem_type == "f32" else "i") * count
        return "slice", list(struct.unpack(fmt, raw[: 4 * count])) if count > 0 else []
    if spec.output_mode == "record":
        if len(raw) != 4 * len(spec.record_types):
            raise ValueError("invalid_record_length")
        vals: list[int | float] = []
        for idx, rt in enumerate(spec.record_types):
            chunk = raw[4 * idx : 4 * (idx + 1)]
            vals.append(struct.unpack("<f" if rt == "f32" else "<i", chunk)[0])
        return "record", tuple(vals)
    if len(raw) != 8:
        raise ValueError("invalid_result_length")
    tag, payload = struct.unpack("<ii", raw)
    if tag not in (0, 1) or tag != ret_val:
        raise ValueError("invalid_result_tag")
    return "result_i32", (int(tag), int(payload))


def _normalize_decoded_value(got_kind: str, got: Any) -> Any:
    if got_kind == "record" and isinstance(got, list):
        return tuple(got)
    if got_kind == "result_i32" and isinstance(got, dict):
        return (int(got["tag"]), int(got["value"]))
    return got


@dataclass(frozen=True)
class ArenaContract:
    """Declarative preconditions and postcondition clauses for an ``ArenaMicroIRSpec``."""

    preconditions: tuple[str, ...] = ()
    clauses: tuple[dict[str, Any], ...] = ()
    description: str = ""

    def __post_init__(self) -> None:
        if not self.clauses:
            raise ValueError("contract_requires_at_least_one_clause")
        for pre in self.preconditions:
            if pre not in ALLOWED_PRECONDITIONS:
                raise ValueError(f"unknown_precondition:{pre}")
        for cl in self.clauses:
            if not isinstance(cl, dict):
                raise ValueError("contract_clause_must_be_dict")
            kind = cl.get("kind")
            if not isinstance(kind, str) or kind not in ALLOWED_CLAUSE_KINDS:
                raise ValueError(f"unknown_clause_kind:{kind}")
            if not _is_json_safe(cl):
                raise ValueError(f"clause_not_json_safe:{kind}")

    def to_dict(self) -> dict[str, Any]:
        return {
            "preconditions": list(self.preconditions),
            "clauses": [dict(c) for c in self.clauses],
            "description": str(self.description),
        }

    def sha256(self) -> str:
        raw = json.dumps(self.to_dict(), sort_keys=True, separators=(",", ":")).encode("utf-8")
        return hashlib.sha256(raw).hexdigest()

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> ArenaContract:
        if not isinstance(data, dict):
            raise ValueError("contract_must_be_dict")
        raw_pre = data.get("preconditions", [])
        if not isinstance(raw_pre, list) or not all(isinstance(x, str) for x in raw_pre):
            raise ValueError("invalid_preconditions")
        raw_clauses = data.get("clauses")
        if not isinstance(raw_clauses, list) or not raw_clauses:
            raise ValueError("contract_requires_at_least_one_clause")
        desc = data.get("description", "")
        if not isinstance(desc, str):
            raise ValueError("invalid_description")
        return cls(
            preconditions=tuple(raw_pre),
            clauses=tuple(dict(c) for c in raw_clauses),
            description=desc,
        )


def _trunc_div_i32(a: int, b: int) -> int:
    if b == 0 or (a == _I32_MIN and b == -1):
        return 0
    q = abs(a) // abs(b)
    return _i32(-q if (a < 0) ^ (b < 0) else q)


def _check_preconditions_concrete(
    preconditions: tuple[str, ...],
    arr: list[int | float],
    b_arr: list[int | float] | None,
    s0: int | float,
) -> bool:
    for pre in preconditions:
        if pre == "a_non_decreasing" and any(arr[i] > arr[i + 1] for i in range(len(arr) - 1)):
            return False
        if (
            pre == "b_non_decreasing"
            and b_arr is not None
            and any(b_arr[i] > b_arr[i + 1] for i in range(len(b_arr) - 1))
        ):
            return False
        if pre == "s0_positive" and s0 <= 0:
            return False
        if pre == "s0_non_negative" and s0 < 0:
            return False
    return True


def _eval_clause_concrete(
    cl: dict[str, Any],
    spec: ArenaMicroIRSpec,
    arr: list[int | float],
    b_arr: list[int | float] | None,
    s0: int | float,
    ret_val: Any,
    out_bytes: bytes,
) -> bool:
    kind = str(cl["kind"])
    got_kind, got_raw = _decode_arena_output(spec, ret_val, out_bytes)
    got = _normalize_decoded_value(got_kind, got_raw)
    n = len(arr)
    b = list(b_arr or [])
    m = len(b)

    if kind == "non_decreasing":
        if not isinstance(got, list):
            return False
        return all(got[i] <= got[i + 1] for i in range(len(got) - 1))
    if kind == "strictly_increasing":
        if not isinstance(got, list):
            return False
        return all(got[i] < got[i + 1] for i in range(len(got) - 1))
    if kind == "same_multiset_a":
        cap = int(cl.get("cap", 64))
        return isinstance(got, list) and sorted(got) == sorted(arr[:cap])
    if kind == "same_multiset_union_ab":
        return isinstance(got, list) and sorted(got) == sorted(list(arr) + b)
    if kind == "exact_distinct_common_ab":
        want = sorted(set(arr) & set(b))
        return isinstance(got, list) and got == want
    if kind == "count_distinct_common_ab":
        return bool(got_kind == "scalar" and got == len(set(arr) & set(b)))
    if kind == "result_err_iff_empty":
        err_c = int(cl.get("err_code", -1))
        if got_kind != "result_i32" or not isinstance(got, tuple):
            return False
        tag, payload = got
        return bool((tag == 1 and payload == err_c) if n == 0 else (tag == 0))
    if kind == "upper_median_a":
        cap = int(cl.get("cap", 64))
        err_c = int(cl.get("err_code", -1))
        if got_kind != "result_i32" or not isinstance(got, tuple):
            return False
        if n == 0:
            return got == (1, err_c)
        lim = min(n, cap)
        sa = sorted(arr[:lim])
        return got == (0, sa[lim // 2])
    if kind == "prefix_max_a":
        cap = int(cl.get("cap", 64))
        lim = min(n, cap)
        want_pm: list[int | float] = []
        cur: int | float = 0
        for i in range(lim):
            cur = arr[i] if i == 0 else max(cur, arr[i])
            want_pm.append(cur)
        return isinstance(got, list) and got == want_pm
    if kind == "window_max_s0":
        w = int(s0)
        if w <= 0 or w > n:
            return isinstance(got, list) and got == []
        want_w = [max(arr[i : i + w]) for i in range(n - w + 1)]
        return isinstance(got, list) and got == want_w
    if kind == "histogram_buckets":
        k_bk = int(cl.get("k", 8))
        w = int(s0)
        want_h = [0] * k_bk
        if w > 0:
            for x in arr:
                idx = _trunc_div_i32(int(x), w)
                idx = 0 if idx < 0 else (k_bk - 1 if idx >= k_bk else idx)
                want_h[idx] += 1
        return isinstance(got, list) and got == want_h
    if kind == "first_substring_u8":
        err_c = int(cl.get("err_code", -1))
        if got_kind != "result_i32" or not isinstance(got, tuple):
            return False
        if m == 0:
            return got == (0, 0)
        for i in range(n - m + 1):
            if arr[i : i + m] == b:
                return got == (0, i)
        return got == (1, err_c)
    if kind == "mode_bucket_u8":
        err_c = int(cl.get("err_code", -1))
        if got_kind != "result_i32" or not isinstance(got, tuple):
            return False
        if n == 0:
            return got == (1, err_c)
        cnts = [0] * 16
        for x in arr:
            cnts[int(x) & 15] += 1
        best_k = 0
        for i in range(1, 16):
            if cnts[i] > cnts[best_k]:
                best_k = i
        return got == (0, best_k)
    if kind == "pairwise_eq_count":
        c_eq = sum(1 for i in range(n) for j in range(i + 1, n) if arr[i] == arr[j])
        return bool(got_kind == "scalar" and got == _i32(c_eq))
    if kind == "two_sum_s0":
        err_c = int(cl.get("err_code", -1))
        mult = int(cl.get("pack_mult", 1000))
        if got_kind != "result_i32" or not isinstance(got, tuple):
            return False
        target = _i32(int(s0))
        for i in range(n):
            for j in range(i + 1, n):
                if _i32(int(arr[i]) + int(arr[j])) == target:
                    return got == (0, _i32(i * mult + j))
        return got == (1, err_c)
    if kind == "dot_product_ab":
        lim = min(n, m)
        acc = 0
        for i in range(lim):
            acc = _i32(acc + _i32(int(arr[i]) * int(b[i])))
        return bool(got_kind == "scalar" and got == acc)
    if kind == "house_robber_1d":
        cap = int(cl.get("cap", 64))
        lim = min(n, cap)
        if lim == 0:
            return bool(got_kind == "scalar" and got == 0)
        prev2 = 0
        prev1 = max(0, int(arr[0]))
        for i in range(1, lim):
            cur_v = max(0, int(arr[i]))
            nxt = max(prev1, _i32(prev2 + cur_v))
            prev2, prev1 = prev1, nxt
        return bool(got_kind == "scalar" and got == prev1)
    if kind == "pair_match_record_ab":
        lim = min(n, m)
        eq_c = sum(1 for i in range(lim) if arr[i] == b[i])
        return bool(got_kind == "record" and got == (lim, eq_c, lim - eq_c))
    if kind == "weighted_clamp_sum_f32":
        lim = min(n, m)
        s0_f = _f32(float(s0))
        acc_f = _f32(0.0)
        for i in range(lim):
            ai = _f32(float(arr[i]))
            bi = _f32(float(b[i]))
            cv = _f32(max(0.0, min(ai, s0_f)))
            acc_f = _f32(acc_f + _f32(cv * bi))
        return (
            got_kind == "scalar"
            and isinstance(got, (int, float))
            and abs(float(got) - acc_f) <= 1e-4 * max(1.0, abs(acc_f))
        )
    if kind == "len_eq":
        target_len = cl.get("value", "n")
        if target_len == "n":
            want_l = n
        elif target_len == "m":
            want_l = m
        elif target_len == "n+m":
            want_l = n + m
        elif target_len == "min_nm":
            want_l = min(n, m)
        else:
            want_l = int(target_len)
        return isinstance(got, list) and len(got) == want_l
    if kind == "non_negative":
        if isinstance(got, list):
            return all(x >= 0 for x in got)
        if isinstance(got, (int, float)) and not isinstance(got, bool):
            return bool(got >= 0)
        return False
    if kind == "elem_bounds":
        lo = cl.get("lo")
        hi = cl.get("hi")
        if not isinstance(got, list):
            return False
        for x in got:
            if lo is not None and x < lo:
                return False
            if hi is not None and x > hi:
                return False
        return True
    if kind == "sum_eq":
        if not isinstance(got, list):
            return False
        src = cl.get("value", "n")
        if src == "n":
            want_s = n
        elif src == "n_if_s0_pos":
            want_s = n if s0 > 0 else 0
        elif src == "sum_a":
            want_s = sum(int(x) for x in arr)
        else:
            want_s = int(src)
        return _i32(sum(int(x) for x in got)) == _i32(want_s)
    return False


def _deterministic_contract_probes(
    spec: ArenaMicroIRSpec,
    preconditions: tuple[str, ...],
) -> list[tuple[list[int | float], int | float, list[int | float] | None]]:
    et = spec.elem_type
    b_et = _effective_b_elem_type(spec)
    use_b = spec.has_second_input
    need_sort_a = "a_non_decreasing" in preconditions
    need_sort_b = "b_non_decreasing" in preconditions
    need_pos_s0 = "s0_positive" in preconditions
    need_nn_s0 = "s0_non_negative" in preconditions

    if et == "f32":
        raw_a: list[list[int | float]] = [
            [],
            [0.0],
            [2.5],
            [-3.5, 1.5],
            [1.0, 1.0, 2.0],
            [-5.0, 0.0, 4.5, 10.0],
            [9.0, -2.0, 4.0, 4.0, 1.0],
            [-1.5, -0.5, 0.5, 1.5, 2.5, 3.5],
            [100.0, 50.0, -10.0, 0.0],
        ]
        s0_pool: list[int | float] = (
            [1.0, 3.0, 5.0]
            if need_pos_s0
            else ([0.0, 2.5, 5.0] if need_nn_s0 else [-2.0, 0.0, 3.0, 6.0])
        )
    elif et == "u8":
        raw_a = [
            [],
            [0],
            [65],
            [65, 65],
            [1, 2, 1],
            [65, 66, 67, 68],
            [16, 0, 32, 48, 17],
            [5, 21, 37, 5, 21, 5],
            [255, 1, 128, 128, 1],
        ]
        s0_pool = [1, 3, 10] if need_pos_s0 else ([0, 2, 10] if need_nn_s0 else [-1, 0, 2, 10])
    else:
        raw_a = [
            [],
            [0],
            [7],
            [3, 3],
            [1, 5],
            [5, 1],
            [-5, 0, 10],
            [1, 2, 2, 3],
            [9, 7, 5, 3, 1],
            [-10, -2, -2, 0, 3, 12],
            [100, -5, 7, -5, 100, 2],
            [1, 3, 1, -3, 10, 19, 75, 200],
        ]
        s0_pool = [1, 3, 10] if need_pos_s0 else ([0, 2, 10] if need_nn_s0 else [-5, 0, 2, 3, 10])

    if use_b:
        if b_et == "f32":
            raw_b: list[list[int | float]] = [
                [],
                [1.5],
                [-2.0, 3.0],
                [1.0, 2.0, 3.0],
                [0.0, 0.0, -1.0, 4.0],
                [2.0, -1.0, 0.5, 1.5, 3.0],
            ]
        elif b_et == "u8":
            raw_b = [
                [],
                [65],
                [66, 67],
                [65, 66],
                [68, 69],
                [1, 2, 1],
            ]
        else:
            raw_b = [
                [],
                [7],
                [1, 5],
                [2, 2, 6],
                [-5, 0, 3, 10],
                [1, 3, 5, 7, 9],
                [7, -5, 2],
            ]
    else:
        raw_b = []

    probes: list[tuple[list[int | float], int | float, list[int | float] | None]] = []
    idx = 0
    while len(probes) < 25 and idx < 60:
        a = list(raw_a[idx % len(raw_a)])
        if need_sort_a:
            a.sort()
        s0 = s0_pool[idx % len(s0_pool)]
        b_item: list[int | float] | None = None
        if use_b:
            b_item = list(raw_b[(idx * 2 + idx // 3) % len(raw_b)])
            if need_sort_b:
                b_item.sort()
        idx += 1
        if not _check_preconditions_concrete(preconditions, a, b_item, s0):
            continue
        probes.append((a, s0, b_item))
    return probes


def _verify_contract_concrete(
    spec: ArenaMicroIRSpec,
    contract: ArenaContract,
    *,
    max_len: int = 0,
    fallback_reason: str = "concrete_only",
) -> dict[str, Any]:
    probes = _deterministic_contract_probes(spec, contract.preconditions)
    for arr, s0, b_arr in probes:
        rv, ob, _ = eval_arena_micro_ir_exact(spec, arr, s0, b=b_arr)
        for cl in contract.clauses:
            if not _eval_clause_concrete(cl, spec, arr, b_arr, s0, rv, ob):
                got_k, got_v = _decode_arena_output(spec, rv, ob)
                return {
                    "status": "sat",
                    "violated_clause": str(cl["kind"]),
                    "witness_arr": arr,
                    "witness_s0": s0,
                    "witness_b": b_arr,
                    "got": f"({got_k}, {got_v})",
                    "method": "concrete_25",
                    "max_len": int(max_len),
                    "preconditions": list(contract.preconditions),
                    "checked_representation": "arena_micro_ir_concrete_25",
                    "fallback_reason": fallback_reason,
                }
    return {
        "status": "concrete_passed",
        "method": "concrete_25",
        "n_probes": len(probes),
        "clauses_checked": [str(c["kind"]) for c in contract.clauses],
        "max_len": int(max_len),
        "preconditions": list(contract.preconditions),
        "checked_representation": "arena_micro_ir_concrete_25",
        "fallback_reason": fallback_reason,
    }


def _z3_encode_clause(
    z3: Any,
    cl: dict[str, Any],
    spec: ArenaMicroIRSpec,
    elems: list[Any],
    elems_b: list[Any],
    s0_sym: Any,
    n_len: int,
    m_len: int,
    ret_t: Any,
    ret_fs: list[Any],
) -> Any | None:
    """Return a Z3 BoolRef that holds iff ``cl`` is satisfied for this ``(n_len, m_len)``."""
    bw = _BW
    z0 = z3.BitVecVal(0, bw)
    z1 = z3.BitVecVal(1, bw)
    kind = str(cl["kind"])
    is_slice = spec.output_mode == "slice"
    is_res = spec.output_mode == "result_i32"
    is_rec = spec.output_mode == "record"

    def _sdiv(a: Any, b: Any) -> Any:
        ovf = z3.And(a == z3.BitVecVal(_I32_MIN, bw), b == z3.BitVecVal(-1, bw))
        return z3.If(z3.Or(b == z0, ovf), z0, a / b)

    def _max_bv(a: Any, b: Any) -> Any:
        return z3.If(a > b, a, b)

    if kind == "non_decreasing":
        if not is_slice:
            return None
        return z3.And(
            *[
                z3.Implies(z3.ULT(z3.BitVecVal(k + 1, bw), ret_t), ret_fs[k] <= ret_fs[k + 1])
                for k in range(max(0, len(ret_fs) - 1))
            ]
        )
    if kind == "strictly_increasing":
        if not is_slice:
            return None
        return z3.And(
            *[
                z3.Implies(z3.ULT(z3.BitVecVal(k + 1, bw), ret_t), ret_fs[k] < ret_fs[k + 1])
                for k in range(max(0, len(ret_fs) - 1))
            ]
        )
    if kind == "same_multiset_a":
        if not is_slice:
            return None
        cap = int(cl.get("cap", 64))
        lim = min(n_len, cap)
        src = elems[:lim]
        parts = [ret_t == z3.BitVecVal(lim, bw)]
        for i in range(lim):
            v = src[i]
            cnt_src = z3.Sum([z3.If(src[j] == v, z1, z0) for j in range(lim)]) if lim > 0 else z0
            cnt_out = (
                z3.Sum(
                    [
                        z3.If(
                            z3.And(z3.ULT(z3.BitVecVal(k, bw), ret_t), ret_fs[k] == v),
                            z1,
                            z0,
                        )
                        for k in range(len(ret_fs))
                    ]
                )
                if ret_fs
                else z0
            )
            parts.append(cnt_out == cnt_src)
        return z3.And(*parts)
    if kind == "same_multiset_union_ab":
        if not is_slice:
            return None
        src = list(elems) + list(elems_b)
        tot = len(src)
        parts = [ret_t == z3.BitVecVal(tot, bw)]
        for i in range(tot):
            v = src[i]
            cnt_src = z3.Sum([z3.If(src[j] == v, z1, z0) for j in range(tot)])
            cnt_out = z3.Sum(
                [
                    z3.If(
                        z3.And(z3.ULT(z3.BitVecVal(k, bw), ret_t), ret_fs[k] == v),
                        z1,
                        z0,
                    )
                    for k in range(len(ret_fs))
                ]
            )
            parts.append(cnt_out == cnt_src)
        return z3.And(*parts)
    if kind == "exact_distinct_common_ab":
        if not is_slice:
            return None
        inc_ok = z3.And(
            *[
                z3.Implies(z3.ULT(z3.BitVecVal(k + 1, bw), ret_t), ret_fs[k] < ret_fs[k + 1])
                for k in range(max(0, len(ret_fs) - 1))
            ]
        )
        sound_parts = []
        for k in range(len(ret_fs)):
            in_a = (
                z3.Or(*[elems[i] == ret_fs[k] for i in range(n_len)])
                if n_len > 0
                else z3.BoolVal(False)
            )
            in_b = (
                z3.Or(*[elems_b[j] == ret_fs[k] for j in range(m_len)])
                if m_len > 0
                else z3.BoolVal(False)
            )
            sound_parts.append(z3.Implies(z3.ULT(z3.BitVecVal(k, bw), ret_t), z3.And(in_a, in_b)))
        comp_parts = []
        for i in range(n_len):
            in_b = (
                z3.Or(*[elems_b[j] == elems[i] for j in range(m_len)])
                if m_len > 0
                else z3.BoolVal(False)
            )
            in_out = (
                z3.Or(
                    *[
                        z3.And(z3.ULT(z3.BitVecVal(k, bw), ret_t), ret_fs[k] == elems[i])
                        for k in range(len(ret_fs))
                    ]
                )
                if ret_fs
                else z3.BoolVal(False)
            )
            comp_parts.append(z3.Implies(in_b, in_out))
        return z3.And(inc_ok, *sound_parts, *comp_parts)
    if kind == "count_distinct_common_ab":
        if spec.output_mode != "scalar":
            return None
        if n_len == 0 or m_len == 0:
            return ret_t == z0
        terms = []
        for i in range(n_len):
            in_b = z3.Or(*[elems_b[j] == elems[i] for j in range(m_len)])
            first_i = (
                z3.And(*[elems[p] != elems[i] for p in range(i)]) if i > 0 else z3.BoolVal(True)
            )
            terms.append(z3.If(z3.And(in_b, first_i), z1, z0))
        return ret_t == z3.Sum(terms)
    if kind == "result_err_iff_empty":
        if not is_res:
            return None
        err_c = z3.BitVecVal(int(cl.get("err_code", -1)) & 0xFFFFFFFF, bw)
        if n_len == 0:
            return z3.And(ret_fs[0] == z1, ret_fs[1] == err_c)
        return ret_fs[0] == z0
    if kind == "upper_median_a":
        if not is_res:
            return None
        cap = int(cl.get("cap", 64))
        err_c = z3.BitVecVal(int(cl.get("err_code", -1)) & 0xFFFFFFFF, bw)
        lim = min(n_len, cap)
        if lim == 0:
            return z3.And(ret_fs[0] == z1, ret_fs[1] == err_c)
        src = elems[:lim]
        rank = lim // 2
        m_val = ret_fs[1]
        in_src = z3.Or(*[src[i] == m_val for i in range(lim)])
        cnt_lt = z3.Sum([z3.If(src[i] < m_val, z1, z0) for i in range(lim)])
        cnt_le = z3.Sum([z3.If(src[i] <= m_val, z1, z0) for i in range(lim)])
        return z3.And(
            ret_fs[0] == z0,
            in_src,
            cnt_lt <= z3.BitVecVal(rank, bw),
            cnt_le >= z3.BitVecVal(rank + 1, bw),
        )
    if kind == "prefix_max_a":
        if not is_slice:
            return None
        cap = int(cl.get("cap", 64))
        lim = min(n_len, cap)
        parts = [ret_t == z3.BitVecVal(lim, bw)]
        cur: Any = z0
        for i in range(lim):
            cur = elems[i] if i == 0 else _max_bv(cur, elems[i])
            parts.append(ret_fs[i] == cur)
        return z3.And(*parts)
    if kind == "window_max_s0":
        if not is_slice:
            return None
        empty_c = z3.Or(s0_sym <= z0, s0_sym > z3.BitVecVal(n_len, bw))
        out_parts = [z3.Implies(empty_c, ret_t == z0)]
        for w in range(1, n_len + 1):
            cnt_w = n_len - w + 1
            eq_list = [ret_t == z3.BitVecVal(cnt_w, bw)]
            for i in range(cnt_w):
                mx = elems[i]
                for j in range(1, w):
                    mx = _max_bv(mx, elems[i + j])
                eq_list.append(ret_fs[i] == mx)
            out_parts.append(z3.Implies(s0_sym == z3.BitVecVal(w, bw), z3.And(*eq_list)))
        return z3.And(*out_parts)
    if kind == "histogram_buckets":
        if not is_slice:
            return None
        k_bk = int(cl.get("k", 8))
        if len(ret_fs) < k_bk:
            return None
        parts = [ret_t == z3.BitVecVal(k_bk, bw)]
        for bk in range(k_bk):
            if n_len == 0:
                parts.append(ret_fs[bk] == z0)
            else:
                hits = []
                for i in range(n_len):
                    raw_k = _sdiv(elems[i], s0_sym)
                    ck = z3.If(
                        raw_k < z0,
                        z0,
                        z3.If(
                            raw_k >= z3.BitVecVal(k_bk, bw),
                            z3.BitVecVal(k_bk - 1, bw),
                            raw_k,
                        ),
                    )
                    hits.append(z3.If(ck == z3.BitVecVal(bk, bw), z1, z0))
                want_bk = z3.If(s0_sym <= z0, z0, z3.Sum(hits))
                parts.append(ret_fs[bk] == want_bk)
        return z3.And(*parts)
    if kind == "first_substring_u8":
        if not is_res:
            return None
        err_c = z3.BitVecVal(int(cl.get("err_code", -1)) & 0xFFFFFFFF, bw)
        if m_len == 0:
            return z3.And(ret_fs[0] == z0, ret_fs[1] == z0)
        if m_len > n_len:
            return z3.And(ret_fs[0] == z1, ret_fs[1] == err_c)
        expr_t: Any = z1
        expr_p: Any = err_c
        for i in range(n_len - m_len, -1, -1):
            ok_i = z3.And(*[elems[i + j] == elems_b[j] for j in range(m_len)])
            expr_t = z3.If(ok_i, z0, expr_t)
            expr_p = z3.If(ok_i, z3.BitVecVal(i, bw), expr_p)
        return z3.And(ret_fs[0] == expr_t, ret_fs[1] == expr_p)
    if kind == "mode_bucket_u8":
        if not is_res:
            return None
        err_c = z3.BitVecVal(int(cl.get("err_code", -1)) & 0xFFFFFFFF, bw)
        if n_len == 0:
            return z3.And(ret_fs[0] == z1, ret_fs[1] == err_c)
        cnts = [
            z3.Sum(
                [
                    z3.If(
                        (elems[i] & z3.BitVecVal(15, bw)) == z3.BitVecVal(bk, bw),
                        z1,
                        z0,
                    )
                    for i in range(n_len)
                ]
            )
            for bk in range(16)
        ]
        best_k = z0
        best_c = cnts[0]
        for bk in range(1, 16):
            better = cnts[bk] > best_c
            best_k = z3.If(better, z3.BitVecVal(bk, bw), best_k)
            best_c = z3.If(better, cnts[bk], best_c)
        return z3.And(ret_fs[0] == z0, ret_fs[1] == best_k)
    if kind == "pairwise_eq_count":
        if spec.output_mode != "scalar":
            return None
        terms = [
            z3.If(elems[i] == elems[j], z1, z0) for i in range(n_len) for j in range(i + 1, n_len)
        ]
        want_c = z3.Sum(terms) if terms else z0
        return ret_t == want_c
    if kind == "two_sum_s0":
        if not is_res:
            return None
        err_c = z3.BitVecVal(int(cl.get("err_code", -1)) & 0xFFFFFFFF, bw)
        mult = int(cl.get("pack_mult", 1000))
        expr_t = z1
        expr_p = err_c
        for i in range(n_len - 1, -1, -1):
            for j in range(n_len - 1, i, -1):
                hit = (elems[i] + elems[j]) == s0_sym
                code_ij = z3.BitVecVal((i * mult + j) & 0xFFFFFFFF, bw)
                expr_t = z3.If(hit, z0, expr_t)
                expr_p = z3.If(hit, code_ij, expr_p)
        return z3.And(ret_fs[0] == expr_t, ret_fs[1] == expr_p)
    if kind == "dot_product_ab":
        if spec.output_mode != "scalar":
            return None
        lim = min(n_len, m_len)
        want_d = z3.Sum([elems[i] * elems_b[i] for i in range(lim)]) if lim > 0 else z0
        return ret_t == want_d
    if kind == "house_robber_1d":
        if spec.output_mode != "scalar":
            return None
        cap = int(cl.get("cap", 64))
        lim = min(n_len, cap)
        if lim == 0:
            return ret_t == z0
        prev2 = z0
        prev1 = _max_bv(z0, elems[0])
        for i in range(1, lim):
            cur_v = _max_bv(z0, elems[i])
            nxt = _max_bv(prev1, prev2 + cur_v)
            prev2, prev1 = prev1, nxt
        return ret_t == prev1
    if kind == "pair_match_record_ab":
        if not is_rec or len(ret_fs) != 3:
            return None
        lim = min(n_len, m_len)
        eq_c = (
            z3.Sum([z3.If(elems[i] == elems_b[i], z1, z0) for i in range(lim)]) if lim > 0 else z0
        )
        ne_c = z3.BitVecVal(lim, bw) - eq_c
        return z3.And(ret_fs[0] == z3.BitVecVal(lim, bw), ret_fs[1] == eq_c, ret_fs[2] == ne_c)
    if kind == "len_eq":
        if not is_slice:
            return None
        tv = cl.get("value", "n")
        if tv == "n":
            wl = n_len
        elif tv == "m":
            wl = m_len
        elif tv == "n+m":
            wl = n_len + m_len
        elif tv == "min_nm":
            wl = min(n_len, m_len)
        else:
            wl = int(tv)
        return ret_t == z3.BitVecVal(wl, bw)
    if kind == "non_negative":
        if is_slice:
            return z3.And(
                *[
                    z3.Implies(z3.ULT(z3.BitVecVal(k, bw), ret_t), ret_fs[k] >= z0)
                    for k in range(len(ret_fs))
                ]
            )
        if spec.output_mode == "scalar":
            return ret_t >= z0
        return None
    if kind == "elem_bounds":
        if not is_slice:
            return None
        parts = []
        lo = cl.get("lo")
        hi = cl.get("hi")
        for k in range(len(ret_fs)):
            if lo is not None:
                parts.append(
                    z3.Implies(
                        z3.ULT(z3.BitVecVal(k, bw), ret_t),
                        ret_fs[k] >= z3.BitVecVal(int(lo) & 0xFFFFFFFF, bw),
                    )
                )
            if hi is not None:
                parts.append(
                    z3.Implies(
                        z3.ULT(z3.BitVecVal(k, bw), ret_t),
                        ret_fs[k] <= z3.BitVecVal(int(hi) & 0xFFFFFFFF, bw),
                    )
                )
        return z3.And(*parts) if parts else z3.BoolVal(True)
    if kind == "sum_eq":
        if not is_slice:
            return None
        src_s = cl.get("value", "n")
        tot_s = (
            z3.Sum(
                [
                    z3.If(z3.ULT(z3.BitVecVal(k, bw), ret_t), ret_fs[k], z0)
                    for k in range(len(ret_fs))
                ]
            )
            if ret_fs
            else z0
        )
        if src_s == "n":
            return tot_s == z3.BitVecVal(n_len, bw)
        if src_s == "n_if_s0_pos":
            return tot_s == z3.If(s0_sym > z0, z3.BitVecVal(n_len, bw), z0)
        if src_s == "sum_a":
            return tot_s == (z3.Sum(elems) if n_len > 0 else z0)
        return tot_s == z3.BitVecVal(int(src_s) & 0xFFFFFFFF, bw)
    return None


def verify_arena_contract_z3(
    spec: ArenaMicroIRSpec,
    contract: ArenaContract,
    *,
    max_len: int = 3,
    timeout_ms: int = 2500,
    use_probe_screen: bool = False,
) -> dict[str, Any]:
    """Verify ``spec`` against ``contract`` using Z3 ``BitVec(32)`` with concrete fallback.

    Direct bounded queries keep ``use_probe_screen=False`` by default so callers get exact
    length-bounded semantics. Synthesis loops opt in (``use_probe_screen=True``) to run the
    existing deterministic concrete probes once as a cheap rejection screen before symbolic
    solving. A ``sat`` hit returns immediately with ``method="concrete_probe_screen"`` and
    ``fallback_reason=None``. A clean screen continues through all Z3 symbolic checks unchanged
    and is reused without re-running on symbolic fallback.
    """
    b_et = _effective_b_elem_type(spec)
    use_b = spec.has_second_input
    has_concrete_only = any(str(c["kind"]) in _CONCRETE_ONLY_CLAUSES for c in contract.clauses)
    if (
        has_concrete_only
        or spec.elem_type == "f32"
        or (use_b and b_et == "f32")
        or spec.scratch_elem_type == "f32"
        or (spec.output_mode == "slice" and spec.out_elem_type == "f32")
    ):
        return _verify_contract_concrete(
            spec,
            contract,
            max_len=max_len,
            fallback_reason="f32_or_concrete_only",
        )

    probe_res: dict[str, Any] | None = None
    if use_probe_screen:
        probe_res = _verify_contract_concrete(
            spec,
            contract,
            max_len=max_len,
            fallback_reason="probe_screen",
        )
        if probe_res["status"] == "sat":
            return {
                **probe_res,
                "method": "concrete_probe_screen",
                "checked_representation": "arena_micro_ir_concrete_25",
                "fallback_reason": None,
            }

    def _concrete_fallback(reason: str) -> dict[str, Any]:
        if probe_res is not None:
            return {**probe_res, "fallback_reason": reason}
        return _verify_contract_concrete(
            spec,
            contract,
            max_len=max_len,
            fallback_reason=reason,
        )

    try:
        import z3  # type: ignore[import-not-found]
    except ImportError:
        return _concrete_fallback("z3_not_installed")

    max_out_cap = max(8, 2 * max_len + 2) if spec.output_mode == "slice" else 0
    b_lens = range(0, max_len + 1) if use_b else range(0, 1)

    for n_len in range(0, max_len + 1):
        for m_len in b_lens:
            elems = [z3.BitVec(f"a_{k}", _BW) for k in range(n_len)]
            elems_b = [z3.BitVec(f"b_{k}", _BW) for k in range(m_len)] if use_b else []
            s0_sym = z3.BitVec("s0", _BW)
            sym = _sym_eval_arena_micro_ir(
                spec,
                elems,
                elems_b,
                s0_sym,
                n_len,
                m_len,
                max_out_cap=max_out_cap,
            )
            if sym is None:
                return _concrete_fallback("sym_eval_unsupported")
            ret_t, ret_fs, inc_f = sym

            def _add_domain_and_pre(
                slv_obj: Any,
                _elems: list[Any] = elems,
                _elems_b: list[Any] = elems_b,
                _s0: Any = s0_sym,
            ) -> None:
                if spec.elem_type == "u8":
                    for el in _elems:
                        slv_obj.add(z3.ULE(el, z3.BitVecVal(255, _BW)))
                if use_b and b_et == "u8":
                    for el in _elems_b:
                        slv_obj.add(z3.ULE(el, z3.BitVecVal(255, _BW)))
                for pre in contract.preconditions:
                    if pre == "a_non_decreasing":
                        for k in range(len(_elems) - 1):
                            slv_obj.add(_elems[k] <= _elems[k + 1])
                    elif pre == "b_non_decreasing":
                        for k in range(len(_elems_b) - 1):
                            slv_obj.add(_elems_b[k] <= _elems_b[k + 1])
                    elif pre == "s0_positive":
                        slv_obj.add(_s0 > z3.BitVecVal(0, _BW))
                    elif pre == "s0_non_negative":
                        slv_obj.add(_s0 >= z3.BitVecVal(0, _BW))

            # Soundness check: if the unroll bound can be exceeded under preconditions, fall back.
            slv_inc = z3.Solver()
            slv_inc.set("timeout", int(timeout_ms))
            _add_domain_and_pre(slv_inc)
            slv_inc.add(inc_f)
            if slv_inc.check() != z3.unsat:
                return _concrete_fallback("unroll_incomplete")

            for cl in contract.clauses:
                prop = _z3_encode_clause(
                    z3, cl, spec, elems, elems_b, s0_sym, n_len, m_len, ret_t, ret_fs
                )
                if prop is None:
                    return _concrete_fallback("clause_unencodable")
                slv = z3.Solver()
                slv.set("timeout", int(timeout_ms))
                _add_domain_and_pre(slv)
                slv.add(z3.Not(prop))
                chk = slv.check()
                if chk == z3.sat:
                    mdl = slv.model()

                    def _to_i(v: Any, is_u8: bool, _mdl: Any = mdl) -> int:
                        iv = int(_mdl.eval(v, model_completion=True).as_long())
                        return iv if is_u8 else (iv - 0x100000000 if iv >= 0x80000000 else iv)

                    w_arr: list[int | float] = [_to_i(el, spec.elem_type == "u8") for el in elems]
                    w_b: list[int | float] | None = (
                        [_to_i(el, b_et == "u8") for el in elems_b] if use_b else None
                    )
                    sv_raw = int(mdl.eval(s0_sym, model_completion=True).as_long())
                    w_s0 = sv_raw - 0x100000000 if sv_raw >= 0x80000000 else sv_raw
                    rv, ob, _ = eval_arena_micro_ir_exact(spec, w_arr, w_s0, b=w_b)
                    # Confirm counterexample concretely before reporting `sat`.
                    if _eval_clause_concrete(cl, spec, w_arr, w_b, w_s0, rv, ob):
                        return _concrete_fallback("z3_witness_unconfirmed")
                    got_k, got_v = _decode_arena_output(spec, rv, ob)
                    return {
                        "status": "sat",
                        "violated_clause": str(cl["kind"]),
                        "witness_arr": w_arr,
                        "witness_s0": w_s0,
                        "witness_b": w_b,
                        "got": f"({got_k}, {got_v})",
                        "length": n_len,
                        "method": "z3_bv32",
                        "max_len": int(max_len),
                        "preconditions": list(contract.preconditions),
                        "checked_representation": "arena_micro_ir_bv32",
                        "fallback_reason": None,
                    }
                if chk != z3.unsat:
                    reason = str(slv.reason_unknown() or "").lower()
                    fb_reason = "z3_timeout" if "timeout" in reason else "z3_unknown"
                    return _concrete_fallback(fb_reason)

    return {
        "status": "unsat_bounded",
        "method": "z3_bv32",
        "clauses_proven": [str(c["kind"]) for c in contract.clauses],
        "max_len": int(max_len),
        "preconditions": list(contract.preconditions),
        "checked_representation": "arena_micro_ir_bv32",
        "fallback_reason": None,
    }


def validate_contract_for_output_mode(
    contract: ArenaContract,
    output_mode: str,
    *,
    has_second_input: bool,
    elem_type: str | None = None,
) -> tuple[bool, str]:
    """Reject clauses incompatible with the kernel's output mode, arity, or element type."""
    for cl in contract.clauses:
        kind = str(cl["kind"])
        allowed_modes = CLAUSE_OUTPUT_MODES.get(kind)
        if allowed_modes is not None and output_mode not in allowed_modes:
            return (
                False,
                f"clause_mode_mismatch:{kind}:requires_{sorted(allowed_modes)}_got_{output_mode}",
            )
        if elem_type is not None:
            allowed_ets = CLAUSE_ELEM_TYPES.get(kind)
            if allowed_ets is not None and elem_type not in allowed_ets:
                return (
                    False,
                    f"clause_elem_type_mismatch:{kind}:requires_{sorted(allowed_ets)}_got_{elem_type}",
                )
        if kind in TWO_INPUT_CLAUSES and not has_second_input:
            return False, f"clause_requires_second_input:{kind}"
    for pre in contract.preconditions:
        if pre == "b_non_decreasing" and not has_second_input:
            return False, "precondition_requires_second_input:b_non_decreasing"
    return True, "ok"


def parse_inferred_contract_json(raw_text: str) -> tuple[ArenaContract | None, str]:
    """Parse a JSON ``ArenaContract`` (optionally fenced), failing closed on empty/invalid text."""
    txt = str(raw_text or "").strip()
    if not txt:
        return None, "empty_contract"
    if txt.upper().startswith("ABSTAIN"):
        return None, "model_abstained"
    fence = re.search(r"```(?:json)?\s*(\{.*?\})\s*```", txt, flags=re.DOTALL | re.IGNORECASE)
    cand = fence.group(1) if fence else txt
    if not fence:
        start = cand.find("{")
        end = cand.rfind("}")
        if start == -1 or end <= start:
            return None, "no_json_object"
        cand = cand[start : end + 1]
    try:
        obj = json.loads(cand)
        return ArenaContract.from_dict(obj), "ok"
    except (json.JSONDecodeError, ValueError) as exc:
        return None, f"invalid_contract:{exc}"


__all__ = [
    "ALLOWED_CLAUSE_KINDS",
    "ALLOWED_PRECONDITIONS",
    "CLAUSE_ELEM_TYPES",
    "CLAUSE_OUTPUT_MODES",
    "GENERAL_COMPOSABLE_CLAUSES",
    "TWO_INPUT_CLAUSES",
    "ArenaContract",
    "parse_inferred_contract_json",
    "validate_contract_for_output_mode",
    "verify_arena_contract_z3",
]
