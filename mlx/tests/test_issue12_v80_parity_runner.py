"""CPU-only unit tests for Issue #12 v8.0 parity & profiling harness."""

from __future__ import annotations

import ast
import sys
from pathlib import Path

import pytest

MLX_DIR = Path(__file__).resolve().parents[1]
if str(MLX_DIR) not in sys.path:
    sys.path.insert(0, str(MLX_DIR))

from tools.verify_v80_parity_and_profile import (  # noqa: E402
    build_report,
    evaluate_parity_gates,
    generate_skewed_length_pairs,
    parse_args,
    pct_ms,
)


def test_parse_args_defaults_and_flags() -> None:
    args = parse_args([])
    assert args.device == "auto"
    assert args.warmup == 10
    assert args.steps == 30
    assert args.run_self_tests is True

    args_custom = parse_args(
        ["--device", "cpu", "--warmup", "2", "--steps", "4", "--no-self-tests"]
    )
    assert args_custom.device == "cpu"
    assert args_custom.warmup == 2
    assert args_custom.steps == 4
    assert args_custom.run_self_tests is False


def test_generate_skewed_length_pairs_and_pct() -> None:
    p1 = generate_skewed_length_pairs(24, seed=11)
    p2 = generate_skewed_length_pairs(24, seed=11)
    assert p1 == p2
    assert len(p1) == 24
    assert all(8 <= p <= 140 and 6 <= w <= 110 for p, w in p1)
    with pytest.raises(ValueError):
        generate_skewed_length_pairs(0)

    assert pct_ms([], 50) is None
    assert pct_ms([10.0], 95) == 10.0
    assert pct_ms([10.0, 20.0, 30.0], 50) == 20.0


def test_evaluate_parity_gates_and_build_report() -> None:
    ok_rloo = {
        "keys_match": True,
        "max_logit_diff": 0.0,
        "max_kl_diff": 0.0,
        "max_grad_diff": 1e-7,
        "max_param_diff": 1e-7,
    }
    ok_sft = {"max_grad_diff": 1e-6, "max_param_diff": 1e-6}
    ok_lp = {"max_logp_diff": 1e-8, "max_kl_diff": 0.0}
    ok_st = {"sft_self_test": {"passed": True}, "rloo_self_test": {"passed": True}}

    passed, fails = evaluate_parity_gates(
        rloo_diffs=ok_rloo, sft_diffs=ok_sft, logp_check=ok_lp, self_tests=ok_st
    )
    assert passed is True and fails == []

    bad_rloo = dict(ok_rloo, max_logit_diff=1e-3, keys_match=False)
    passed_b, fails_b = evaluate_parity_gates(
        rloo_diffs=bad_rloo, sft_diffs=ok_sft, logp_check=ok_lp, self_tests=ok_st
    )
    assert passed_b is False and len(fails_b) == 2

    rep = build_report(
        device_name="cpu",
        args=parse_args(["--device", "cpu", "--no-self-tests"]),
        rloo_ref_bench={"diffs": ok_rloo, "measured_timings": {}, "memory": {}},
        sft_bucket_bench={"diffs": ok_sft, "measured_timings": {}, "padding_audit": {}},
        logp_check=ok_lp,
        self_tests=None,
    )
    assert rep["schema_version"] == 1
    assert rep["parity_passed"] is True


def test_harness_ast_syntax() -> None:
    path = MLX_DIR / "tools" / "verify_v80_parity_and_profile.py"
    tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
    assert tree is not None


def test_harness_end_to_end_cpu_smoke_when_torch_present() -> None:
    pytest.importorskip("torch")
    pytest.importorskip("transformers")
    import tempfile

    from tools.verify_v80_parity_and_profile import main

    with tempfile.TemporaryDirectory() as td:
        out = Path(td) / "report.json"
        rc = main(
            [
                "--device",
                "cpu",
                "--warmup",
                "1",
                "--steps",
                "2",
                "--hidden-size",
                "64",
                "--num-layers",
                "4",
                "--layer-split",
                "2",
                "--batch-size",
                "2",
                "--grad-accum",
                "2",
                "--no-self-tests",
                "--out",
                str(out),
            ]
        )
        assert rc == 0 and out.is_file()
