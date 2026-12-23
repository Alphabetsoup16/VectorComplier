"""Construct the order, slice and composition benchmark prompts."""

from __future__ import annotations

from typing import Any


def _slice_bench_prompts(slice_suite: dict[str, Any]) -> list[tuple[dict[str, Any], str]]:
    """Deterministic zero-shot NL prompts for `SliceBench_v1` tasks (never seen during training)."""
    desc: dict[str, str] = {
        "slice_01_byte_load_unsigned_highbit": "Zero-extend unsigned byte read from linear memory at offset a and return u8 as i32",
        "slice_02_byte_load_add_offset": "Read unsigned byte from slice at pointer a and sum with offset b",
        "slice_03_byte_xor_mask": "XOR unsigned byte at pointer a with byte mask b",
        "slice_04_byte_pair_sum": "Sum the two unsigned bytes stored at pointers a and b",
        "slice_05_byte_store_in_place": "Write low 8 bits of b into memory at ptr a then read byte back",
        "slice_06_byte_xor_mutate_in_place": "In-place XOR unsigned byte at ptr a with mask b and return updated value",
        "slice_07_byte_increment_in_place": "Increment unsigned byte at ptr a in-place by 1 and return new byte",
        "slice_08_byte_copy_elem": "Copy unsigned byte from address b into address a and return copied byte",
        "slice_09_i64_load_direct": "Load 64-bit signed integer directly from pointer a",
        "slice_10_i64_load_wrap_low32": "Read 64-bit value at ptr a, truncate to low 32 bits, and add b",
        "slice_11_i64_buffer_pair_sum": "Load 64-bit integers at addresses a and b and add them",
        "slice_12_i64_store_extended_in_place": "Sign-extend 32-bit value b to 64-bit, store at ptr a, then return i64",
        "slice_13_i64_increment_in_place": "Increment 64-bit integer at ptr a in-place by 1 and return stored i64",
        "slice_14_compositional_byte_helper_xor": "Read byte at ptr a and transform via local helper0 with argument b",
        "slice_15_wit_list_u8_byte_slice": "Read first byte from list<u8> at ptr a and add delta b",
        "slice_16_wit_list_s64_word_slice": "Read first 64-bit word from list<s64> at ptr a",
    }
    return [(t, desc.get(t["id"], t["id"].replace("_", " "))) for t in slice_suite["tasks"]]


def _comp_bench_prompts(comp_suite: dict[str, Any]) -> list[tuple[dict[str, Any], str]]:
    """Deterministic zero-shot NL prompts for `CompositionalBench_v1` (zero token/digest leak)."""
    desc: dict[str, str] = {
        "comp_local_01": "Call local helper0 on first i32 x and add second i32 y",
        "comp_local_02": "Apply local helper0 to i32 x and i32 y independently, then add both results",
        "comp_local_03": "Subtract i32 y from x and apply local helper0 to the difference",
        "comp_local_04": "Call local helper0(x, y) and local helper1(x, y), then return helper0(x, y) - helper1(x, y)",
        "comp_local_05": "Apply local helper0 to x and y separately, then sum the two i32 outputs",
        "comp_local_06": "Call local helper0 on x and subtract y from the result",
        "comp_local_07": "Add two 64-bit signed integers x and y, then pass their sum into local helper0",
        "comp_local_08": "Pass i64 arguments x and y to local helper0, then add x to that result",
        "comp_local_09": "Apply f32 local helper0 to float x and float y separately, then add them",
        "comp_local_10": "Apply f32 local helper0 to float x and float y separately, then subtract second from first",
        "comp_imp_01": "Call imported std.math::gcd on i32 arguments x and y",
        "comp_imp_02": "Compute std.math::gcd(x, y) via import and add x",
        "comp_imp_03": "Call imported std.math::lcm on i32 arguments x and y",
        "comp_imp_04": "Call imported std.math::isqrt on integer x and return floor square root",
        "comp_imp_05": "Bitwise XOR i32 x with y and count set bits via imported std.bits::popcnt",
        "comp_imp_06": "Count set bits in x and in y with imported std.bits::popcnt and sum the counts",
        "comp_imp_07": "Bitwise AND x with y and count leading zero bits via imported std.bits::clz",
        "comp_imp_08": "Bitwise OR x with y and count trailing zero bits via imported std.bits::ctz",
        "comp_imp_09": "Compute std.math::gcd(x, y) via import0 and pass result to std.bits::popcnt via import1",
        "comp_imp_10": "Byte-swap x with imported std.bits::bswap32 and bitwise XOR with y",
    }
    return [
        (t, desc.get(str(t["id"]), str(t["id"]).replace("_", " "))) for t in comp_suite["tasks"]
    ]


def build_order_sensitivity_suite() -> list[dict[str, Any]]:
    """10 minimal pairs (20 tasks) testing operand order, shift direction, and comparisons."""
    pairs = [
        (
            "order_sub_i32",
            "Compute signed 32-bit integer difference x - y.",
            "Compute signed 32-bit integer difference y - x.",
            ["i32", "i32"],
            "i32",
            lambda a, b: (a - b) & 0xFFFFFFFF,
            lambda a, b: (b - a) & 0xFFFFFFFF,
        ),
        (
            "order_shift_i32",
            "Shift signed 32-bit integer x left by k bits (x << k).",
            "Shift signed 32-bit integer x arithmetically right by k bits (x >> k).",
            ["i32", "i32"],
            "i32",
            lambda a, k: (a << (k & 31)) & 0xFFFFFFFF,
            lambda a, k: (a >> (k & 31)) & 0xFFFFFFFF,
        ),
        (
            "order_cmp_i32",
            "Return 1 if signed 32-bit integer x < y else 0.",
            "Return 1 if signed 32-bit integer x > y else 0.",
            ["i32", "i32"],
            "i32",
            lambda a, b: int(a < b),
            lambda a, b: int(a > b),
        ),
        (
            "order_sub_i64",
            "Compute 64-bit integer difference a - b.",
            "Compute 64-bit integer difference b - a.",
            ["i64", "i64"],
            "i64",
            lambda a, b: a - b,
            lambda a, b: b - a,
        ),
        (
            "order_sub_f32",
            "Compute IEEE f32 difference a - b.",
            "Compute IEEE f32 difference b - a.",
            ["f32", "f32"],
            "f32",
            lambda a, b: float(a - b),
            lambda a, b: float(b - a),
        ),
        (
            "order_linear_precedence",
            "Compute x * 2 + 1 for signed 32-bit integer x.",
            "Compute (x + 1) * 2 for signed 32-bit integer x.",
            ["i32"],
            "i32",
            lambda x: x * 2 + 1,
            lambda x: (x + 1) * 2,
        ),
        (
            "order_minmax_i32",
            "Return the maximum of signed 32-bit integers a and b.",
            "Return the minimum of signed 32-bit integers a and b.",
            ["i32", "i32"],
            "i32",
            lambda a, b: max(a, b),
            lambda a, b: min(a, b),
        ),
        (
            "neg_vs_abs_f32",
            "Compute negation -x for IEEE f32 float x.",
            "Compute absolute value |x| for IEEE f32 float x.",
            ["f32"],
            "f32",
            lambda x: -float(x),
            lambda x: abs(float(x)),
        ),
        (
            "order_sub_const_i32",
            "Subtract 1 from signed 32-bit integer x (x - 1).",
            "Subtract signed 32-bit integer x from 1 (1 - x).",
            ["i32"],
            "i32",
            lambda x: x - 1,
            lambda x: 1 - x,
        ),
        (
            "order_ushift_i32",
            "Compute unsigned right shift x >>> k for 32-bit integers.",
            "Compute bitwise left shift x << k for 32-bit integers.",
            ["i32", "i32"],
            "i32",
            lambda a, k: (a & 0xFFFFFFFF) >> (k & 31),
            lambda a, k: (a << (k & 31)) & 0xFFFFFFFF,
        ),
    ]

    def _to_i32(v: int) -> int:
        v &= 0xFFFFFFFF
        return v - 0x100000000 if v >= 0x80000000 else v

    def _mk_cases(ptypes: list[str], rtype: str, fn: Any) -> list[dict[str, Any]]:
        if ptypes == ["i32", "i32"]:
            pts = [(7, 2), (10, 3), (-4, 1), (0, 5)]
        elif ptypes == ["i64", "i64"]:
            pts = [(7, 2), (-5, 11), (1000000, 3), (0, 9)]
        elif ptypes == ["f32", "f32"]:
            pts = [(3.5, 1.5), (-2.0, 4.0), (0.0, 2.5), (5.0, -1.0)]
        elif ptypes == ["f32"]:
            pts = [(2.5,), (-3.5,), (0.0,), (-1.25,)]
        else:
            pts = [(3,), (-5,), (0,), (12,)]

        cases: list[dict[str, Any]] = []
        for pt in pts:
            val = fn(*pt)
            args = [{"type": t, "value": v} for t, v in zip(ptypes, pt, strict=True)]
            if rtype == "i32":
                exp = {"type": "i32", "value": _to_i32(int(val))}
            elif rtype == "i64":
                exp = {"type": "i64", "value": int(val)}
            else:
                exp = {"type": "f32", "value": float(val)}
            cases.append({"args": args, "expect": exp})
        return cases

    tasks: list[dict[str, Any]] = []
    for pid, p_a, p_b, ptypes, rtype, fn_a, fn_b in pairs:
        tasks.append(
            {
                "pair_id": pid,
                "variant": "A",
                "prompt": p_a,
                "param_types": ptypes,
                "result_type": rtype,
                "hidden_cases": _mk_cases(ptypes, rtype, fn_a),
            }
        )
        tasks.append(
            {
                "pair_id": pid,
                "variant": "B",
                "prompt": p_b,
                "param_types": ptypes,
                "result_type": rtype,
                "hidden_cases": _mk_cases(ptypes, rtype, fn_b),
            }
        )
    return tasks
