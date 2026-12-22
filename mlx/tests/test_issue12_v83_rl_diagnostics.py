"""CPU-only unit tests for Issue #12 v8.3 RL telemetry and rollout controls."""

from __future__ import annotations

import ast
import math
import sys
from pathlib import Path

import numpy as np
import pytest

MLX_DIR = Path(__file__).resolve().parents[1]
if str(MLX_DIR) not in sys.path:
    sys.path.insert(0, str(MLX_DIR))

from tools.rl_diagnostics import (  # noqa: E402
    RLDiagnosticsTracker,
    build_rollout_schedule,
    compute_proposal_logp,
    compute_raw_masked_logp,
    kish_ess,
    should_retire_all_fail_group,
)


def test_analytical_three_action_masked_and_proposal_logp() -> None:
    logits = np.array([-100.0, 1.0, 2.0, 0.0, -50.0], dtype=np.float64)
    valid_ids = [1, 2, 3]
    denom_t1 = math.exp(1.0) + math.exp(2.0) + math.exp(0.0)
    for vid in valid_ids:
        expected = logits[vid] - math.log(denom_t1)
        got = compute_raw_masked_logp(logits, valid_ids, vid)
        assert abs(got - expected) < 1e-12
        got_t1 = compute_proposal_logp(logits, valid_ids, vid, 1.0)
        assert abs(got_t1 - expected) < 1e-12

    # Greedy proposal probability is 1.0 (logp = 0.0).
    assert compute_proposal_logp(logits, valid_ids, 2, 0.0) == 0.0

    # Temperature 0.7 proposal log-prob differs predictably from raw T=1.0 log-prob.
    t = 0.7
    denom_t = sum(math.exp(logits[v] / t) for v in valid_ids)
    expected_t = logits[2] / t - math.log(denom_t)
    assert abs(compute_proposal_logp(logits, valid_ids, 2, t) - expected_t) < 1e-12


def test_masked_logp_matches_torch_when_available() -> None:
    torch = pytest.importorskip("torch")
    import train_v40_rloo_cloud as rloo_mod

    raw = np.array([-1.0, 1.5, 2.2, -0.3, 4.0], dtype=np.float32)
    valid_ids = [0, 2, 3]
    act = 2
    expected = compute_raw_masked_logp(raw, valid_ids, act)
    cur_t = torch.tensor([[raw]], dtype=torch.float32)
    ref_t = cur_t.clone()
    act_t = torch.tensor([[act]], dtype=torch.long)
    vm = torch.zeros((1, 1, 5), dtype=torch.bool)
    for v in valid_ids:
        vm[0, 0, v] = True
    tlp, kl = rloo_mod._masked_kl_and_logp(cur_t, ref_t, act_t, vm)
    assert abs(float(tlp.item()) - expected) < 1e-6
    assert abs(float(kl.item())) < 1e-6


def test_kish_ess_analytical() -> None:
    assert kish_ess([]) == 0.0
    assert kish_ess([0.0, 0.0]) == 0.0
    assert abs(kish_ess([1.0, 1.0, 1.0, 1.0]) - 4.0) < 1e-12
    assert abs(kish_ess([1.0, 0.0, 0.0, 0.0]) - 1.0) < 1e-12


def test_should_retire_all_fail_group_preserves_partial_var() -> None:
    # Legacy behavior drops all-fail groups at 80% regardless of has_var.
    assert (
        should_retire_all_fail_group(
            max_reward=0.25, has_var=True, use_hg=False, rng_val=0.5, preserve_partial_var=False
        )
        is True
    )
    # Fixed behavior keeps all-fail groups with partial-credit variance.
    assert (
        should_retire_all_fail_group(
            max_reward=0.25, has_var=True, use_hg=False, rng_val=0.5, preserve_partial_var=True
        )
        is False
    )
    # Zero-variance all-fail groups are still retired under preserve_partial_var.
    assert (
        should_retire_all_fail_group(
            max_reward=0.10, has_var=False, use_hg=False, rng_val=0.5, preserve_partial_var=True
        )
        is True
    )
    # Hard-gold groups are never retired here.
    assert (
        should_retire_all_fail_group(
            max_reward=0.0, has_var=False, use_hg=True, rng_val=0.1, preserve_partial_var=True
        )
        is False
    )


def test_build_rollout_schedule_control_vs_mixed() -> None:
    t1_c, t2_c, flex_c = build_rollout_schedule(8, 0.70, pure_masked_control=True)
    assert t1_c == [1.0] * 8
    assert t2_c == []
    assert flex_c is False

    t1_m, t2_m, flex_m = build_rollout_schedule(8, 0.70, pure_masked_control=False)
    assert t1_m == [0.0, 0.70, 0.70, 0.70]
    assert len(t2_m) == 4 and all(abs(x - 0.80) < 1e-12 for x in t2_m)
    assert flex_m is True


def test_rl_diagnostics_tracker_wave2_and_ratios() -> None:
    tr = RLDiagnosticsTracker()
    w1 = [
        {
            "tok_ids": [1, 2],
            "beh_lps": [-0.5, -0.5],
            "prop_lps": [0.0, 0.0],
            "reward": 0.1,
            "all_passed": False,
            "proposal_kind": "greedy",
        },
        {
            "tok_ids": [1, 3],
            "beh_lps": [-0.7, -0.4],
            "prop_lps": [-0.6, -0.3],
            "reward": 0.2,
            "all_passed": False,
            "proposal_kind": "temp",
        },
    ]
    w2 = [
        {
            "tok_ids": [1, 4],
            "beh_lps": [-0.9, -0.3],
            "prop_lps": [-0.8, -0.2],
            "reward": 1.0,
            "all_passed": True,
            "proposal_kind": "flex",
        }
    ]
    tr.record_group(family="fin_sl", gold_len=60, wave1_trajs=w1, wave2_trajs=w2)
    tr.record_update_ratios([1.0, 1.5, 0.7], ["greedy", "temp", "flex"])
    s = tr.summary()

    assert s["wave2_shadow"]["total_groups"] == 1
    assert s["wave2_shadow"]["groups_with_wave2"] == 1
    assert s["wave2_shadow"]["flipped_pass"] == 1
    assert s["wave2_shadow"]["new_behavior"] == 1
    assert s["wave2_shadow"]["mean_adv_var_delta"] > 0.0
    assert ">48" in s["wave2_shadow"]["by_length_bucket"]
    assert "fin_sl" in s["wave2_shadow"]["by_family"]
    assert s["by_proposal_kind"]["greedy"]["count"] == 1
    assert s["by_proposal_kind"]["temp"]["clip_fraction"] == 1.0
    assert s["by_proposal_kind"]["flex"]["clip_fraction"] == 1.0
    assert s["by_proposal_kind"]["greedy"]["clip_fraction"] == 0.0


def test_rloo_trainer_syntax_and_flags() -> None:
    src = (MLX_DIR / "train_v40_rloo_cloud.py").read_text(encoding="utf-8")
    ast.parse(src, filename="train_v40_rloo_cloud.py")
    assert '"--log-rl-diagnostics"' in src
    assert '"--pure-masked-control"' in src
    assert '"--preserve-partial-var-groups"' in src
    assert "out_prop_lps" in src
    assert "should_retire_all_fail_group" in src
