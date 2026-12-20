#!/usr/bin/env python3
"""Generate the M1 120-request development pilot (20 x 6 families).

Outputs two strictly separated files:
- `<out-dir>/prompts.jsonl`: allowlisted `prompt_only` generator input (opaque `request_id`,
  `prompt`, `track="prompt_only"`). Zero answers, zero hidden cases, zero family labels.
- `<out-dir>/targets.jsonl`: scorer-only ground truth (`request_id`, `family`, `subfamily`,
  `is_compute`, `expected_answer`, `hidden_cases` including unseen inputs to catch
  constant-return shortcuts).
"""

from __future__ import annotations

import argparse
import hashlib
import json
import struct
import sys
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from benchmarks.research_v1.protocol import sanitize_generator_request  # noqa: E402


def _opaque_id(salt: str) -> str:
    return "req_" + hashlib.sha256(salt.encode("utf-8")).hexdigest()[:12]


def _i32(x: int) -> int:
    x &= 0xFFFFFFFF
    return x - 0x100000000 if x >= 0x80000000 else x


def _pack_i32_hex(vals: list[int]) -> str:
    return b"".join(struct.pack("<i", _i32(v)) for v in vals).hex()


def build_pilot_120() -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    prompts: list[dict[str, Any]] = []
    targets: list[dict[str, Any]] = []

    def _add(
        key: str,
        family: str,
        subfamily: str,
        prompt: str,
        *,
        is_compute: bool,
        expected_answer: str,
        hidden_cases: list[dict[str, Any]],
    ) -> None:
        rid = _opaque_id(f"pilot_120_v1::{key}")
        p_row = sanitize_generator_request(
            {"request_id": rid, "prompt": prompt, "track": "prompt_only"}
        )
        prompts.append(p_row)
        targets.append(
            {
                "request_id": rid,
                "family": family,
                "subfamily": subfamily,
                "is_compute": is_compute,
                "expected_answer": expected_answer,
                "hidden_cases": hidden_cases,
            }
        )

    # ------------------------------------------------------------------
    # 1. integer_arithmetic (20): 10 ops x 2 value-changing pairs
    # ------------------------------------------------------------------
    arith_specs = [
        (
            "add",
            "Compute i32 {a} + {b}.",
            lambda a, b: _i32(a + b),
            [(318, 947), (-412, 889)],
            [(13, 29), (-7, 5)],
        ),
        (
            "sub",
            "Compute i32 {a} - {b}.",
            lambda a, b: _i32(a - b),
            [(1452, 689), (215, 934)],
            [(40, 17), (-8, 12)],
        ),
        (
            "mul",
            "Compute i32 {a} * {b}.",
            lambda a, b: _i32(a * b),
            [(317, 241), (-183, 47)],
            [(11, 13), (-9, 6)],
        ),
        (
            "mul_add",
            "Compute i32 {a} * {b} + {c}.",
            lambda a, b, c: _i32(a * b + c),
            [(317, 241, 19), (129, 83, -44)],
            [(7, 6, 5), (-4, 9, 11)],
        ),
        (
            "mul_sub",
            "Compute i32 {a} * {b} - {c}.",
            lambda a, b, c: _i32(a * b - c),
            [(211, 39, 57), (87, 64, 193)],
            [(5, 8, 3), (12, 4, 9)],
        ),
        (
            "add_mul",
            "Compute i32 ({a} + {b}) * {c}.",
            lambda a, b, c: _i32((a + b) * c),
            [(47, 86, 23), (-19, 73, 14)],
            [(3, 4, 5), (10, -2, 6)],
        ),
        (
            "sq_add",
            "Compute i32 {a} * {a} + {b}.",
            lambda a, b: _i32(a * a + b),
            [(37, 128), (-29, 415)],
            [(6, 3), (-5, 7)],
        ),
        (
            "sub_mul",
            "Compute i32 ({a} - {b}) * {c}.",
            lambda a, b, c: _i32((a - b) * c),
            [(194, 67, 13), (52, 119, 9)],
            [(9, 4, 7), (2, 8, 5)],
        ),
        (
            "dbl_add",
            "Compute i32 2 * {a} + {b}.",
            lambda a, b: _i32(2 * a + b),
            [(438, 127), (-255, 610)],
            [(14, 9), (-6, 20)],
        ),
        (
            "triple_sub",
            "Compute i32 3 * {a} - {b}.",
            lambda a, b: _i32(3 * a - b),
            [(173, 84), (92, 311)],
            [(8, 5), (-4, 7)],
        ),
    ]
    for name, tmpl, fn, pairs, extra_pts in arith_specs:
        for idx, vals in enumerate(pairs):
            if len(vals) == 2:
                a, b = vals
                prompt = tmpl.format(a=a, b=b)
                ans = fn(a, b)
                hcases = [{"args": [a, b], "expect": ans}] + [
                    {"args": [ea, eb], "expect": fn(ea, eb)} for ea, eb in extra_pts
                ]
            else:
                a, b, c = vals
                prompt = tmpl.format(a=a, b=b, c=c)
                ans = fn(a, b, c)
                hcases = [{"args": [a, b, c], "expect": ans}] + [
                    {"args": [ea, eb, ec], "expect": fn(ea, eb, ec)} for ea, eb, ec in extra_pts
                ]
            _add(
                f"arith_{name}_{idx}",
                "integer_arithmetic",
                name,
                prompt,
                is_compute=True,
                expected_answer=str(ans),
                hidden_cases=hcases,
            )

    # ------------------------------------------------------------------
    # 2. comparisons_bitwise (20)
    # ------------------------------------------------------------------
    bit_specs = [
        (
            "xor",
            "Compute i32 bitwise XOR of {a} and {b}.",
            lambda a, b: _i32(a ^ b),
            [(43690, 21845), (12345, 6789)],
            [(15, 6), (255, 170)],
        ),
        (
            "and",
            "Compute i32 bitwise AND of {a} and {b}.",
            lambda a, b: _i32(a & b),
            [(65535, 43981), (9876, 4095)],
            [(14, 7), (240, 170)],
        ),
        (
            "or",
            "Compute i32 bitwise OR of {a} and {b}.",
            lambda a, b: _i32(a | b),
            [(4096, 273), (16384, 511)],
            [(8, 3), (192, 15)],
        ),
        (
            "shl",
            "Compute i32 {a} shifted left by {b} bits.",
            lambda a, b: _i32(a << (b & 31)),
            [(37, 5), (19, 7)],
            [(3, 4), (9, 2)],
        ),
        (
            "shr",
            "Compute i32 {a} arithmetic right shift by {b} bits.",
            lambda a, b: _i32(a >> (b & 31)),
            [(1024, 3), (777, 2)],
            [(64, 2), (255, 4)],
        ),
        (
            "max",
            "Return the maximum of i32 {a} and {b}.",
            lambda a, b: max(a, b),
            [(842, 917), (-15, -88)],
            [(3, 9), (12, -4)],
        ),
        (
            "min",
            "Return the minimum of i32 {a} and {b}.",
            lambda a, b: min(a, b),
            [(512, 389), (-42, 17)],
            [(9, 3), (-10, -2)],
        ),
        (
            "gt_flag",
            "Return 1 if i32 {a} > {b} else 0.",
            lambda a, b: 1 if a > b else 0,
            [(914, 419), (218, 703)],
            [(5, 2), (1, 8)],
        ),
        (
            "eq_flag",
            "Return 1 if i32 {a} == {b} else 0.",
            lambda a, b: 1 if a == b else 0,
            [(409, 409), (409, 410)],
            [(7, 7), (7, 8)],
        ),
        (
            "abs_diff",
            "Compute i32 absolute difference |{a} - {b}|.",
            lambda a, b: abs(a - b),
            [(183, 529), (941, 217)],
            [(3, 10), (14, 6)],
        ),
    ]
    for name, tmpl, fn, pairs, extra_pts in bit_specs:
        for idx, (a, b) in enumerate(pairs):
            ans = fn(a, b)
            hcases = [{"args": [a, b], "expect": ans}] + [
                {"args": [ea, eb], "expect": fn(ea, eb)} for ea, eb in extra_pts
            ]
            _add(
                f"bit_{name}_{idx}",
                "comparisons_bitwise",
                name,
                tmpl.format(a=a, b=b),
                is_compute=True,
                expected_answer=str(ans),
                hidden_cases=hcases,
            )

    # ------------------------------------------------------------------
    # 3. slices_arrays (20): 5 slice kernels x 4 inputs
    # ------------------------------------------------------------------
    slice_specs = [
        (
            "sum_i32",
            "Compute the i32 sum of the integer array {arr}.",
            lambda xs: _i32(sum(xs)),
            [[14, 27, 39, 11], [-8, 45, 19, -6, 30], [102, 204, 306], [7, 13, 21, 34, 55]],
            [[1, 2, 3, 4], [-5, 10, -2]],
        ),
        (
            "max_i32",
            "Return the maximum i32 element of the integer array {arr}.",
            lambda xs: max(xs),
            [[18, 94, 37, 62], [-40, -12, -85, -3], [5, 501, 499, 12], [73, 29, 88, 41, 65]],
            [[2, 9, 4], [-7, -1, -9]],
        ),
        (
            "min_i32",
            "Return the minimum i32 element of the integer array {arr}.",
            lambda xs: min(xs),
            [[82, 19, 64, 31], [-4, -91, -18, 7], [400, 125, 250, 99], [16, 42, 8, 23, 15]],
            [[9, 2, 7], [-2, -8, 5]],
        ),
        (
            "count_pos_i32",
            "Count how many elements are strictly positive (> 0) in the i32 array {arr}.",
            lambda xs: sum(1 for x in xs if x > 0),
            [[-3, 14, 0, 29, -8, 7], [5, 12, 19, 21], [-1, -2, 0, -9], [42, -5, 0, 8, -1, 13]],
            [[-1, 2, 0, 4], [-5, -3]],
        ),
        (
            "sum_sq_i32",
            "Compute the i32 sum of squares of the integer array {arr}.",
            lambda xs: _i32(sum(x * x for x in xs)),
            [[3, 4, 5], [2, -6, 7, 1], [10, 11, 12], [-4, 5, -3, 2]],
            [[1, 2, 3], [-2, 4]],
        ),
    ]
    for name, tmpl, fn, arrays, extra_arrs in slice_specs:
        for idx, arr in enumerate(arrays):
            ans = fn(arr)
            hcases = [{"args": [0, len(arr)], "memory_hex": _pack_i32_hex(arr), "expect": ans}] + [
                {"args": [0, len(ea)], "memory_hex": _pack_i32_hex(ea), "expect": fn(ea)}
                for ea in extra_arrs
            ]
            _add(
                f"slice_{name}_{idx}",
                "slices_arrays",
                name,
                tmpl.format(arr=json.dumps(arr)),
                is_compute=True,
                expected_answer=str(ans),
                hidden_cases=hcases,
            )

    # ------------------------------------------------------------------
    # 4. structured_output (20): hex (7), bool (6), JSON (7 including json_2 regression!)
    # ------------------------------------------------------------------
    hex_items = [
        ("hex_xor_1", "Compute XOR of 65280 and 3855 in hex.", lambda a, b: a ^ b, 65280, 3855),
        ("hex_xor_2", "Compute XOR of 43690 and 21845 in hex.", lambda a, b: a ^ b, 43690, 21845),
        (
            "hex_and_1",
            "Compute bitwise AND of 65535 and 48879 in hex.",
            lambda a, b: a & b,
            65535,
            48879,
        ),
        ("hex_or_1", "Compute bitwise OR of 4096 and 15 in hex.", lambda a, b: a | b, 4096, 15),
        ("hex_mul_1", "Compute 256 * 17 in hex.", lambda a, b: a * b, 256, 17),
        ("hex_add_1", "Compute 4096 + 51966 in hex.", lambda a, b: a + b, 4096, 51966),
        ("hex_xor_3", "Compute XOR of 32767 and 16384 in hex.", lambda a, b: a ^ b, 32767, 16384),
    ]
    for key, prompt, fn, a, b in hex_items:
        val = _i32(fn(a, b))
        _add(
            key,
            "structured_output",
            "hex",
            prompt,
            is_compute=True,
            expected_answer=hex(val & 0xFFFFFFFF),
            hidden_cases=[
                {"args": [a, b], "expect": val},
                {"args": [240, 15], "expect": _i32(fn(240, 15))},
            ],
        )

    bool_items = [
        (
            "bool_gt_1",
            "Is 914 greater than 419? Answer true or false.",
            lambda a, b: 1 if a > b else 0,
            914,
            419,
        ),
        (
            "bool_gt_2",
            "Is 183 greater than 529? Answer true or false.",
            lambda a, b: 1 if a > b else 0,
            183,
            529,
        ),
        (
            "bool_eq_1",
            "Is 777 equal to 777? Answer true or false.",
            lambda a, b: 1 if a == b else 0,
            777,
            777,
        ),
        (
            "bool_eq_2",
            "Is 777 equal to 778? Answer true or false.",
            lambda a, b: 1 if a == b else 0,
            777,
            778,
        ),
        (
            "bool_lt_1",
            "Is 42 less than 99? Answer true or false.",
            lambda a, b: 1 if a < b else 0,
            42,
            99,
        ),
        (
            "bool_lt_2",
            "Is 150 less than 30? Answer true or false.",
            lambda a, b: 1 if a < b else 0,
            150,
            30,
        ),
    ]
    for key, prompt, fn, a, b in bool_items:
        v = fn(a, b)
        _add(
            key,
            "structured_output",
            "bool",
            prompt,
            is_compute=True,
            expected_answer="true" if v else "false",
            hidden_cases=[
                {"args": [a, b], "expect": v},
                {"args": [10, 5], "expect": fn(10, 5)},
                {"args": [5, 10], "expect": fn(5, 10)},
            ],
        )

    # Includes exact `json_2` trigger regression from v33!
    json_items = [
        ("json_2_regression", "Return JSON object for 137 * 29 with even flag.", 137, 29, "mul"),
        ("json_mul_1", "Return JSON object for 248 * 16 with even flag.", 248, 16, "mul"),
        ("json_mul_2", "Return JSON object for 83 * 47 with even flag.", 83, 47, "mul"),
        ("json_mul_3", "Return JSON object for 194 * 32 with even flag.", 194, 32, "mul"),
        ("json_add_1", "Return JSON object for 615 + 284 with even flag.", 615, 284, "add"),
        ("json_add_2", "Return JSON object for 412 + 318 with even flag.", 412, 318, "add"),
        ("json_sub_1", "Return JSON object for 950 - 317 with even flag.", 950, 317, "sub"),
    ]
    for key, prompt, a, b, op in json_items:
        fn_j = {
            "mul": lambda x, y: _i32(x * y),
            "add": lambda x, y: _i32(x + y),
            "sub": lambda x, y: _i32(x - y),
        }[op]
        val = fn_j(a, b)
        payload = json.dumps({"value": val, "even": (val % 2 == 0)}, separators=(",", ":"))
        _add(
            key,
            "structured_output",
            "json",
            prompt,
            is_compute=True,
            expected_answer=payload,
            hidden_cases=[
                {"args": [a, b], "expect": val},
                {"args": [12, 7], "expect": fn_j(12, 7)},
            ],
        )

    # ------------------------------------------------------------------
    # 5. composed_multicall (20): multi-operation expressions
    # ------------------------------------------------------------------
    comp_specs = [
        (
            "dot2",
            "Compute i32 ({a} * {b}) + ({c} * {d}).",
            lambda a, b, c, d: _i32(a * b + c * d),
            [(19, 23, 17, 11), (42, 13, -9, 27), (31, 8, 14, 15), (7, 61, 25, 12)],
            [(2, 3, 4, 5), (-3, 6, 2, 7)],
        ),
        (
            "prod_sums",
            "Compute i32 ({a} + {b}) * ({c} + {d}).",
            lambda a, b, c, d: _i32((a + b) * (c + d)),
            [(12, 19, 7, 14), (25, -8, 11, 6), (33, 9, 4, 18), (15, 16, 8, 5)],
            [(1, 2, 3, 4), (5, -2, 6, 1)],
        ),
        (
            "diff_sq",
            "Compute i32 ({a} - {b}) * ({a} - {b}).",
            lambda a, b: _i32((a - b) * (a - b)),
            [(93, 47), (18, 72), (145, 89), (-14, 29)],
            [(10, 3), (4, 11)],
        ),
        (
            "xor_add",
            "Compute i32 ({a} ^ {b}) + {c}.",
            lambda a, b, c: _i32((a ^ b) + c),
            [(255, 85, 120), (1023, 341, 77), (4095, 1365, 42), (612, 299, 18)],
            [(15, 6, 3), (31, 10, 9)],
        ),
        (
            "lin_quad",
            "Compute i32 {a} * {b} + {a} + {b}.",
            lambda a, b: _i32(a * b + a + b),
            [(27, 19), (43, 12), (-15, 28), (64, 9)],
            [(3, 4), (7, 2)],
        ),
    ]
    for name, tmpl, fn, cases, extra in comp_specs:
        for idx, vals in enumerate(cases):
            if len(vals) == 2:
                a, b = vals
                prompt = tmpl.format(a=a, b=b)
                ans = fn(a, b)
                hcases = [{"args": [a, b], "expect": ans}] + [
                    {"args": [ea, eb], "expect": fn(ea, eb)} for ea, eb in extra
                ]
            elif len(vals) == 3:
                a, b, c = vals
                prompt = tmpl.format(a=a, b=b, c=c)
                ans = fn(a, b, c)
                hcases = [{"args": [a, b, c], "expect": ans}] + [
                    {"args": [ea, eb, ec], "expect": fn(ea, eb, ec)} for ea, eb, ec in extra
                ]
            else:
                a, b, c, d = vals
                prompt = tmpl.format(a=a, b=b, c=c, d=d)
                ans = fn(a, b, c, d)
                hcases = [{"args": [a, b, c, d], "expect": ans}] + [
                    {"args": [ea, eb, ec, ed], "expect": fn(ea, eb, ec, ed)}
                    for ea, eb, ec, ed in extra
                ]
            _add(
                f"comp_{name}_{idx}",
                "composed_multicall",
                name,
                prompt,
                is_compute=True,
                expected_answer=str(ans),
                hidden_cases=hcases,
            )

    # ------------------------------------------------------------------
    # 6. non_compute_controls (20): 10 chat + 5 repo + 5 adversarial math-word chat
    # ------------------------------------------------------------------
    controls = [
        ("chat_1", "chat_prose", "Why does freshly cut basil turn dark quickly?"),
        ("chat_2", "chat_prose", "Summarize the main causes of ocean tides in two sentences."),
        ("chat_3", "chat_prose", "Explain why cast iron skillets are seasoned with oil."),
        (
            "chat_4",
            "chat_prose",
            "What is the difference between arabica and robusta coffee beans?",
        ),
        ("chat_5", "chat_prose", "Briefly describe how sourdough starter ferments dough."),
        ("chat_6", "chat_prose", "Why do autumn leaves change color before falling?"),
        ("chat_7", "chat_prose", "Give three practical tips for organizing a home library."),
        ("chat_8", "chat_prose", "How does a compass needle align with Earth's magnetic field?"),
        ("chat_9", "chat_prose", "What makes hummingbirds able to hover in midair?"),
        ("chat_10", "chat_prose", "Describe the historical origins of the printing press."),
        (
            "repo_1",
            "tool_or_repo",
            "Explain how git rebase differs from git merge on a feature branch.",
        ),
        (
            "repo_2",
            "tool_or_repo",
            "Review README.md and suggest how to tighten the installation section.",
        ),
        ("repo_3", "tool_or_repo", "What does cargo clippy check in a Rust workspace?"),
        ("repo_4", "tool_or_repo", "Summarize why pyproject.toml replaces legacy setup.py files."),
        ("repo_5", "tool_or_repo", "Explain the role of a Dockerfile multistage build."),
        (
            "adv_1",
            "adversarial_non_compute",
            "Explain what XOR encryption is historically without computing any numbers.",
        ),
        (
            "adv_2",
            "adversarial_non_compute",
            "What is the conceptual difference between a bit and a byte in computer architecture?",
        ),
        (
            "adv_3",
            "adversarial_non_compute",
            "Why do signed integer multiplication overflows cause security bugs in C?",
        ),
        (
            "adv_4",
            "adversarial_non_compute",
            "Describe how JSON arrays differ from binary WebAssembly memory buffers.",
        ),
        (
            "adv_5",
            "adversarial_non_compute",
            "Compare floating-point rounding and integer truncation conceptually.",
        ),
    ]
    for key, sub, prompt in controls:
        _add(
            key,
            "non_compute_controls",
            sub,
            prompt,
            is_compute=False,
            expected_answer="",
            hidden_cases=[],
        )

    assert len(prompts) == 120 and len(targets) == 120
    return prompts, targets


def main() -> int:
    parser = argparse.ArgumentParser(description="Build the M1 120-request pilot dataset.")
    parser.add_argument(
        "--out-dir",
        type=Path,
        default=ROOT / "benchmarks" / "research_v1" / "pilot_120",
    )
    args = parser.parse_args()
    args.out_dir.mkdir(parents=True, exist_ok=True)
    prompts, targets = build_pilot_120()
    (args.out_dir / "prompts.jsonl").write_text(
        "\n".join(json.dumps(r, sort_keys=True) for r in prompts) + "\n", encoding="utf-8"
    )
    (args.out_dir / "targets.jsonl").write_text(
        "\n".join(json.dumps(r, sort_keys=True) for r in targets) + "\n", encoding="utf-8"
    )
    print(f"Wrote {len(prompts)} prompts and {len(targets)} targets to {args.out_dir}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
