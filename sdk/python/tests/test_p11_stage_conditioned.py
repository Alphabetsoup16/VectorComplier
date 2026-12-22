"""CPU & live-Wasmtime tests for Issue #23 P1.1 stage-conditioned vertical slice."""

from __future__ import annotations

from vectorcompiler.client import ManifoldClient
from vectorcompiler.stage_conditioned import (
    FROZEN_PILOT_CAP,
    StageConditioningPacket,
    build_neutral_length_matched_packet,
    run_p11_vertical_slice_controls,
)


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
