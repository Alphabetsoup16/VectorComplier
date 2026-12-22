"""CPU & live-Wasmtime tests for Issue #23 P1.1 stage-conditioned vertical slice."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import pytest
from vectorcompiler.client import ManifoldClient
from vectorcompiler.mlx_runtime import _QWEN_PRETOK_RE, load_qwen_bpe_tokenizer
from vectorcompiler.prompt_conditioning import extract_prompt_literals, format_row_prompt
from vectorcompiler.stage_conditioned import (
    FROZEN_PILOT_CAP,
    StageConditioningPacket,
    build_neutral_length_matched_packet,
    run_p11_vertical_slice_controls,
)

REPO_ROOT = Path(__file__).resolve().parents[3]
if str(REPO_ROOT / "mlx") not in sys.path:
    sys.path.insert(0, str(REPO_ROOT / "mlx"))


def test_p11_stage_conditioned_vertical_slice_controls_and_sentinels() -> None:
    assert FROZEN_PILOT_CAP["max_dev_tasks"] == 12
    assert FROZEN_PILOT_CAP["max_stage_candidates_per_task_per_arm"] == 12
    assert FROZEN_PILOT_CAP["launched"] is False

    pkt = StageConditioningPacket(
        upstream_stage_name="stage_0",
        upstream_semantic_id="abc123",
        param_types=("i32", "i32"),
        result_type="i32",
        effect_class="mem_read",
        guaranteed_properties=("read_only", "empty_returns_0"),
        observed_public_examples=({"args": [8, 4], "out": 20},),
    )
    neutral = build_neutral_length_matched_packet(pkt)
    assert abs(len(neutral.render_prompt_fragment()) - len(pkt.render_prompt_fragment())) <= 1
    assert neutral.guaranteed_properties == () and neutral.observed_public_examples == ()

    with ManifoldClient() as mc:
        rep = run_p11_vertical_slice_controls(mc)

    arms = rep["arm_summary"]
    assert arms["fixed_plan_checked_behavior"]["composition_hidden_wins"] == 2
    assert arms["automatic_plan_checked_behavior"]["composition_hidden_wins"] == 2
    assert arms["fixed_plan_sigs_only"]["composition_hidden_wins"] == 0
    assert arms["fixed_plan_neutral_length_matched"]["composition_hidden_wins"] == 0
    assert arms["independent_dag_sigs_only"]["composition_hidden_wins"] == 0
    # Flat controls NEVER earn a composition win!
    assert arms["flat_greedy"]["composition_hidden_wins"] == 0
    assert arms["flat_bo_matched"]["composition_hidden_wins"] == 0
    assert all(a["sentinels_intact_all"] is True for a in arms.values())

    for fam in rep["families"]:
        assert fam["downstream_invalidated_on_recovery"] is True
        assert fam["cache_key_behavior"] != fam["cache_key_sig_only"]


def test_qwen3_pretokenizer_single_digit_and_prefix_split(tmp_path: Path) -> None:
    """Verify Qwen3 pretokenizer matches HuggingFace tokenizer.json split semantics."""
    pieces = _QWEN_PRETOK_RE.findall("fn(i32)->i32=[12, 5]")
    # Digits MUST split individually ('3','2','1','2','5') rather than GPT-2 multi-digit chunks.
    assert "3" in pieces and "2" in pieces and "1" in pieces and "5" in pieces
    assert "32" not in pieces and "12" not in pieces

    vocab = {chr(c): c for c in range(32, 127)}
    tok_file = tmp_path / "tokenizer.json"
    tok_file.write_text(json.dumps({"model": {"vocab": vocab, "merges": []}}), encoding="utf-8")
    tok = load_qwen_bpe_tokenizer(tok_file)
    assert len(tok.sha256) == 64
    ids = tok.encode("a12b")
    assert tok.decode(ids) == "a12b"
    assert len(tok.encode("abcdef", max_len=3)) == 3


def test_qwen3_tokenizer_parity_issue23_counts_when_cached() -> None:
    """Reproduce exact Issue #23 pre-truncation Qwen3 token counts when tokenizer is cached."""
    tok_path = Path("/tmp/vc-cache/qwen3-14b-4bit/tokenizer.json")
    if not tok_path.is_file():
        pytest.skip("local cached Qwen3 tokenizer.json not present")

    import eval_p1_frozen_pilot_cloud as pilot

    tok = load_qwen_bpe_tokenizer(tok_path)
    assert tok.sha256 == "aeb13307a71acd8fe81861d94ad54ab689df773318809eed3cbe794b4492dae4"
    expected_counts = {
        "above_mean_count_i32": (74, 119, 143, 81, 81),
        "filter_cap_sum_i32": (91, 139, 173, 97, 97),
    }
    controls = {
        "above_mean_count_i32": (
            "returns result for the slice",
            "returns mean truncated toward zero",
        ),
        "filter_cap_sum_i32": ("processes each qualifying value", "caps each qualifying value"),
    }
    with ManifoldClient() as mc:
        for spec in pilot._build_p11_pilot_specs():
            upstream = spec["trusted_upstream"]
            passed, obs = pilot._observe_upstream_public(mc, upstream, spec["stage0_public_cases"])
            assert passed == len(spec["stage0_public_cases"])
            helper = upstream["func"]
            fid = spec["family_id"]
            pkt = StageConditioningPacket(
                upstream_stage_name="helper0",
                upstream_semantic_id="trusted",
                param_types=tuple(helper["sig"]["params"]),
                result_type="i32",
                effect_class="mem_read" if spec["stage0_task"]["has_memory"] else "pure",
                guaranteed_properties=spec["guaranteed_properties"],
                observed_public_examples=obs,
            )
            neutral = build_neutral_length_matched_packet(pkt)
            suffixes = [
                "",
                " Context: " + neutral.render_prompt_fragment(),
                " Context: " + pkt.render_prompt_fragment(),
                *(f" Helper {p}." for p in controls[fid]),
            ]
            got_counts = []
            for sfx in suffixes:
                raw = spec["stage1_base_prompt"] + sfx
                row = {
                    "prompt": raw,
                    "param_types": spec["stage1_param_types"],
                    "result_type": "i32",
                    "locals": spec["stage1_locals"],
                    "has_memory": True,
                    "memory_pages": 1,
                    "helpers": [helper],
                    "imports": [],
                }
                got_counts.append(len(tok.encode(format_row_prompt(row, "sig_header_v2"))))
            assert tuple(got_counts) == expected_counts[fid]
            assert extract_prompt_literals(
                spec["stage1_base_prompt"] + " Context: " + pkt.render_prompt_fragment()
            )[0] == ([5] if fid == "above_mean_count_i32" else [12, 5])


def test_p0_crossed_helper_fixtures_and_prompt_validation() -> None:
    """Verify 2x2 crossed matrices, equivalence control, probe MaskOracle, and fail-closed guards."""
    import eval_p1_frozen_pilot_cloud as pilot

    specs = pilot._build_crossed_helper_specs()
    assert len(specs) == 4
    with ManifoldClient() as mc:
        report = pilot._verify_crossed_fixtures_wasmtime(mc, specs)

    # Probe is solvable through MaskOracle and live Wasmtime executed+sensitive.
    probe = report["call_emit_probe_i32"]
    assert probe["mask_oracle_solvable"] is True
    assert probe["helper_execution_status"] == "executed_all_cases"
    assert probe["output_sensitivity"] == "output_sensitive"

    # Non-idempotent 2*x + 1: diagonals pass all, off-diagonals collide only at x=0 (1/4 pub, 0/6 hid).
    dp = report["double_plus_one_i32"]["matrix"]
    assert dp["identity__caller_for_identity"]["public_passed"] is True
    assert dp["identity__caller_for_identity"]["hidden_passed"] is True
    assert dp["doubler__caller_for_doubler"]["public_passed"] is True
    assert dp["doubler__caller_for_doubler"]["hidden_passed"] is True
    assert dp["identity__caller_for_doubler"]["public_count"] == 1
    assert dp["identity__caller_for_doubler"]["hidden_count"] == 0
    assert dp["doubler__caller_for_identity"]["public_count"] == 1
    assert dp["doubler__caller_for_identity"]["hidden_count"] == 0

    # Above-mean: discriminates cleanly with sentinels intact.
    am = report["above_mean_count_i32"]["matrix"]
    assert am["mean__caller_for_mean"]["public_count"] == 4
    assert am["mean__caller_for_sum"]["public_count"] == 2
    assert am["sum__caller_for_mean"]["public_count"] == 3
    assert am["sum__caller_for_sum"]["public_count"] == 4
    assert all(v["sentinels_intact"] is True for v in am.values())

    # Filter-cap-sum: explicitly labeled equivalence_control (idempotent cap).
    assert report["filter_cap_sum_i32"]["role"] == "equivalence_control"
    fc = report["filter_cap_sum_i32"]["matrix"]
    assert fc["already_capped__caller_for_already_capped"]["public_count"] == 3
    assert fc["already_capped__caller_for_uncapped"]["public_count"] == 3
    assert fc["uncapped__caller_for_already_capped"]["public_count"] == 1
    assert fc["uncapped__caller_for_uncapped"]["public_count"] == 3

    tok_path = Path("/tmp/vc-cache/qwen3-14b-4bit/tokenizer.json")
    if tok_path.is_file():
        tok = load_qwen_bpe_tokenizer(tok_path)
        audit = pilot.validate_crossed_prompt_arms(
            specs,
            encode_fn=tok.encode,
            tokenizer_sha256=tok.sha256,
            max_prompt_len=pilot.CROSSED_MAX_PROMPT_LEN,
        )
        assert audit["all_valid"] is True
        # Fail-closed check: mismatched token lengths MUST raise ValueError.
        bad_specs = pilot._build_crossed_helper_specs()
        bad_specs[1]["variants"][0]["accurate_role_suffix"] += " extra words here"
        with pytest.raises(ValueError, match="Token count mismatch"):
            pilot.validate_crossed_prompt_arms(
                bad_specs,
                encode_fn=tok.encode,
                tokenizer_sha256=tok.sha256,
                max_prompt_len=pilot.CROSSED_MAX_PROMPT_LEN,
            )
        # Fail-closed check: literal drift MUST raise ValueError.
        lit_specs = pilot._build_crossed_helper_specs()
        lit_specs[1]["variants"][0]["accurate_role_suffix"] = " Helper returns 999 value."
        with pytest.raises(ValueError, match="Literal table drift"):
            pilot.validate_crossed_prompt_arms(
                lit_specs,
                encode_fn=tok.encode,
                tokenizer_sha256=tok.sha256,
                max_prompt_len=pilot.CROSSED_MAX_PROMPT_LEN,
            )
        # Fail-closed check: clipping MUST raise ValueError.
        with pytest.raises(ValueError, match="Prompt clipping violation"):
            pilot.validate_crossed_prompt_arms(
                specs,
                encode_fn=tok.encode,
                tokenizer_sha256=tok.sha256,
                max_prompt_len=40,
            )
