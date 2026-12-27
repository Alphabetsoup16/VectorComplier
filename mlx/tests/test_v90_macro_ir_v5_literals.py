"""Tests for v9.0 Macro-IR v5 prompt-extracted literal table and lossless rewriter."""

from __future__ import annotations

import json
import os
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]
SDK_ROOT = REPO_ROOT / "sdk" / "python"
TOOLS_ROOT = REPO_ROOT / "mlx" / "tools"
for p in (SDK_ROOT, TOOLS_ROOT):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))

from rewrite_v90_macro_ir_v5 import audit_suite, rewrite_tokens_to_macro_ir_v5  # noqa: E402
from vectorcompiler.prompt_conditioning import (  # noqa: E402
    PROMPT_CONDITIONING_SIG_HEADER_V1,
    PROMPT_CONDITIONING_SIG_HEADER_V2,
    extract_prompt_literals,
    format_row_prompt,
    format_sig_header_v1,
    format_sig_header_v2,
)


def _load_rw_v2_by_name() -> dict[str, dict]:
    suite = json.loads(
        (REPO_ROOT / "benchmarks" / "real_world_bench_v2" / "suite.json").read_text()
    )
    return {t["name"]: t for t in suite["tasks"]}


def test_extract_prompt_literals_hex_decimal_wrapping_and_skips() -> None:
    i32_l, i64_l = extract_prompt_literals(
        "Compute 32-bit FNV-1a checksum over i32/u8/f32/i64 rgb565 slice: "
        "offset 0x811C9DC5, prime 0x01000193, builtins 0 1 2 3 4 8 10 16 32 100 255 -1, "
        "dup 0x811C9DC5, big64 0x123456789ABCDEF0, neg64 -999999999999."
    )
    assert i32_l == [-2128831035, 0x01000193]
    assert i64_l == [0x123456789ABCDEF0, -999999999999]


def test_extract_prompt_literals_skips_bit_widths_and_caps_slots() -> None:
    i32_l, i64_l = extract_prompt_literals(
        "Mix 8-bit 16-bit 32-bit 64-bit values with "
        "11 12 13 14 15 17 18 19 20 21 and "
        "5000000000 5000000001 5000000002 5000000003 5000000004."
    )
    assert len(i32_l) == 8
    assert i32_l == [11, 12, 13, 14, 15, 17, 18, 19]
    assert len(i64_l) == 4
    assert i64_l == [5000000000, 5000000001, 5000000002, 5000000003]


def test_extract_prompt_literals_range_and_scaled_decimal() -> None:
    i32_l, i64_l = extract_prompt_literals(
        "Count ASCII uppercase ('A'..'Z', 65..90) with 10000-scaled + 5000."
    )
    assert i32_l == [65, 90, 10000, 5000]
    assert i64_l == []


def test_extract_prompt_literals_skips_quoted_char_literals() -> None:
    assert extract_prompt_literals(
        "Count ASCII decimal digits ('0'..'9', 48..57) in byte slice (ptr, len)."
    ) == ([48, 57], [])
    assert extract_prompt_literals(
        "Count ASCII uppercase letters ('A'..'Z', 65..90) in byte slice (ptr, len)."
    ) == ([65, 90], [])
    assert extract_prompt_literals("Check digit in '1'..'7' or value >= 1000.") == ([1000], [])
    assert extract_prompt_literals("Ignore '0x41', '123', '-9', and 42' feet; keep 456.") == (
        [456],
        [],
    )
    assert extract_prompt_literals("Compute (-123) + x - 42 with a=-99.") == (
        [-123, 42, -99],
        [],
    )
    assert extract_prompt_literals("-46 at start; don't break 42.") == ([-46, 42], [])


def test_torch_decoder_fallback_regex_matches_quoted_char_fix() -> None:
    import ast
    import re

    src = (REPO_ROOT / "mlx" / "torch_inference.py").read_text(encoding="utf-8")
    tree = ast.parse(src)
    pattern: str | None = None
    for node in tree.body:
        if (
            isinstance(node, ast.Assign)
            and len(node.targets) == 1
            and isinstance(node.targets[0], ast.Name)
            and node.targets[0].id == "_V5_LIT_RE"
            and isinstance(node.value, ast.Call)
            and node.value.args
            and isinstance(node.value.args[0], ast.Constant)
            and isinstance(node.value.args[0].value, str)
        ):
            pattern = node.value.args[0].value
            break
    assert pattern is not None, "_V5_LIT_RE pattern not found in torch_inference.py"
    rx = re.compile(pattern, re.IGNORECASE)
    for text, expected_tokens in [
        ("Count ASCII decimal digits ('0'..'9', 48..57) in byte slice (ptr, len).", ["48", "57"]),
        ("Check digit in '1'..'7' or value >= 1000.", ["1000"]),
        ("Ignore '0x41', '123', '-9', and 42' feet; keep 456.", ["456"]),
        ("Compute (-123) + x - 42 with a=-99.", ["-123", "42", "-99"]),
    ]:
        matches = [m.group(0) for m in rx.finditer(text)]
        assert matches == expected_tokens, f"Mismatch for {text!r}: {matches} != {expected_tokens}"


def test_all_40_real_world_bench_v2_prompts_no_quoted_digit_leaks() -> None:
    suite = json.loads(
        (REPO_ROOT / "benchmarks" / "real_world_bench_v2" / "suite.json").read_text()
    )
    tasks = suite["tasks"]
    assert len(tasks) == 40

    by_name = {t["name"]: t for t in tasks}
    rw_21 = tasks[21]
    assert rw_21["name"] == "ascii_digit_count"
    i32_21, i64_21 = extract_prompt_literals(rw_21["prompt"])
    assert (i32_21, i64_21) == ([48, 57], [])
    v5_21 = rewrite_tokens_to_macro_ir_v5(rw_21["token_names"], i32_21, i64_21)
    assert len(v5_21) < len(rw_21["token_names"])
    assert "i32_lit_0" in v5_21
    assert "i32_lit_1" in v5_21

    assert extract_prompt_literals(by_name["ascii_uppercase_count"]["prompt"]) == ([65, 90], [])

    import re

    for task in tasks:
        i32_l, i64_l = extract_prompt_literals(task["prompt"])
        assert len(i32_l) <= 8
        assert len(i64_l) <= 4
        # Guard against single-quoted single-digit literals like '9' leaking into slot tables.
        for quoted in re.findall(r"'(-?[0-9]+)'", task["prompt"]):
            unquoted_count = len(
                re.findall(rf"(?<!')(?<!\w){re.escape(quoted)}(?!')(?!\w)", task["prompt"])
            )
            if unquoted_count == 0:
                val = int(quoted)
                assert val not in i32_l and val not in i64_l, (
                    f"Quoted char {quoted!r} leaked in {task['name']}: {i32_l}, {i64_l}"
                )


def test_sig_header_v1_unchanged_and_v2_appends_lits() -> None:
    raw = "Compute hash with 0x811C9DC5 and 65521."
    h1 = format_sig_header_v1(raw, param_types=["i32", "i32"], result_type="i32", has_memory=True)
    assert h1 == f"[fn(i32,i32)->i32 mem] {raw}"
    h2 = format_sig_header_v2(raw, param_types=["i32", "i32"], result_type="i32", has_memory=True)
    assert h2 == f"[fn(i32,i32)->i32 mem lits:L0=-2128831035,L1=65521] {raw}"

    row = {
        "prompt": "Scale by 1000000000000 and 65521.",
        "param_types": ["i64"],
        "result_type": "i64",
    }
    assert format_row_prompt(row, PROMPT_CONDITIONING_SIG_HEADER_V1) == (
        "[fn(i64)->i64] Scale by 1000000000000 and 65521."
    )
    assert format_row_prompt(row, PROMPT_CONDITIONING_SIG_HEADER_V2) == (
        "[fn(i64)->i64 lits:L0=65521 lits64:M0=1000000000000] Scale by 1000000000000 and 65521."
    )


def test_rewriter_compresses_key_real_world_bench_v2_tasks() -> None:
    tasks = _load_rw_v2_by_name()

    for name, expected_toks in [
        ("fnv1a_byte_slice", ["i32_lit_0", "i32_lit_1"]),
        ("adler32_byte_slice", ["i32_lit_0"]),
        ("murmur3_fmix32", ["i32_lit_0", "i32_lit_1", "i32_lit_2"]),
        ("deterministic_hash_bucket", ["i32_lit_0"]),
        ("bps_fee_capped", ["i32_lit_0"]),
        ("fx_convert_fixed4", ["i32_lit_0", "i32_lit_1"]),
    ]:
        t = tasks[name]
        i32_l, i64_l = extract_prompt_literals(t["prompt"])
        v5 = rewrite_tokens_to_macro_ir_v5(t["token_names"], i32_l, i64_l)
        assert len(v5) < len(t["token_names"]), f"Expected compression for {name}"
        for tok in expected_toks:
            assert tok in v5, f"Expected {tok} in rewritten {name}: {v5}"


def test_rewriter_i64_folding() -> None:
    v4 = [
        "local_get_0",
        "i64_const_1",
        "i32_const_10",
        "i64_extend_i32_s",
        "i64_add",
        "i64_add",
        "return",
    ]
    v5 = rewrite_tokens_to_macro_ir_v5(v4, [], [11])
    assert v5 == ["local_get_0", "i64_lit_0", "i64_add", "return"]


def test_audit_suite_all_40_real_world_bench_v2_verified_when_binary_available() -> None:
    suite_path = REPO_ROOT / "benchmarks" / "real_world_bench_v2" / "suite.json"
    candidate_bin = Path(
        os.environ.get("MANIFOLD_BIN") or REPO_ROOT / "target" / "release" / "manifold"
    )
    if not candidate_bin.is_file() and not os.environ.get("MANIFOLD_BIN"):
        report = audit_suite(suite_path, verify_wasmtime=False)
        assert report["total_tasks"] == 40
        assert report["total_after"] < report["total_before"]
        return

    report = audit_suite(suite_path, manifold_bin=candidate_bin, verify_wasmtime=True)
    assert report["total_tasks"] == 40
    assert report["verified_tasks"] == 40
    assert report["total_after"] < report["total_before"]


def test_memory_check_requires_evidence() -> None:
    from unittest.mock import Mock

    from rewrite_v90_macro_ir_v5 import _verify_task_wasmtime

    client = Mock()
    client.run.return_value = {"result_i32": 0}
    assert not _verify_task_wasmtime(client, {"hidden_cases": []}, {})
    case = {"args": [], "expect": 0, "expect_memory_hex": "00", "read_memory_len": 1}
    assert not _verify_task_wasmtime(client, {"hidden_cases": [case]}, {})
    assert client.run.call_args.kwargs["expect_memory_hex"] == "00"
    case.update(expect_memory_hex="", read_memory_len=0)
    assert _verify_task_wasmtime(client, {"hidden_cases": [case]}, {})
    assert client.run.call_args.kwargs["expect_memory_hex"] is None
