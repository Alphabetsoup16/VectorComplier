"""Tests for `v26` Async REINFORCE-K flywheel and `v28` Interleaved Latent Gate."""

from __future__ import annotations

import math
import random
from pathlib import Path
from typing import Any

import numpy as np
import pytest
from vectorcompiler import (
    AsyncReplayBuffer,
    CandidateRerankerHead,
    ExecutionResultSpec,
    InterleavedLatentExecutor,
    ResultResidualProjector,
    RolloutGroup,
    RolloutTrajectory,
    SinglePassLatentGate,
    classify_request,
    compute_rloo_advantages,
    compute_tis_importance_weights,
    encode_execution_result,
)


def _make_traj(
    reward: float,
    passed: bool,
    toks: tuple[int, ...] = (2, 3, 4),
    logps: tuple[float, ...] = (-0.4, -0.5, -0.2),
) -> RolloutTrajectory:
    return RolloutTrajectory(
        token_ids=toks,
        behavior_logps=logps,
        reward=reward,
        passed=passed,
        terminated=True,
        attempt_kind="wave1_sample",
    )


def _make_group(
    prompt: str,
    trajs: tuple[RolloutTrajectory, ...],
    *,
    actor: str = "qwen3-14b-4bit",
) -> RolloutGroup:
    return RolloutGroup(
        prompt=prompt,
        sig_id=0,
        param_types=("i32", "i32"),
        result_type="i32",
        locals=(),
        has_memory=False,
        memory_pages=None,
        helpers=(),
        imports=(),
        cases=({"args": [{"type": "i32", "value": 1}], "expect": {"type": "i32", "value": 2}},),
        family="test_family",
        trajectories=trajs,
        actor_model=actor,
        actor_ckpt="v17_sft.safetensors",
        policy_version=17,
    )


def test_rloo_advantages_exact_zero_sum_and_ties() -> None:
    advs = compute_rloo_advantages([1.0, 1.0, 0.25, 0.0])
    # Exact Leave-One-Out: A_0 = 1.0 - (1.0 + 0.25 + 0.0) / 3 = 1.0 - 5/12 = 7/12
    assert advs[0] == pytest.approx(7.0 / 12.0, abs=1e-6)
    assert advs[1] == pytest.approx(7.0 / 12.0, abs=1e-6)
    assert advs[2] == pytest.approx(0.25 - (2.0 / 3.0), abs=1e-6)
    assert advs[3] == pytest.approx(0.0 - (2.25 / 3.0), abs=1e-6)
    assert abs(sum(advs)) < 1e-6

    # Constant rewards or K < 2 yield exact zeros (no 1/std explosion).
    assert compute_rloo_advantages([1.0, 1.0, 1.0]) == [0.0, 0.0, 0.0]
    assert compute_rloo_advantages([0.0]) == [0.0]

    # Clamping bounds extreme outliers.
    clamped = compute_rloo_advantages([10.0, -10.0], clip_adv=3.0)
    assert clamped == [3.0, -3.0]


def test_tis_importance_weights_caps_and_telemetry() -> None:
    # log_diff = [log(5.0), 0.0, log(0.5)]
    learner = [math.log(5.0), -0.5, math.log(0.5)]
    behavior = [0.0, -0.5, 0.0]
    out = compute_tis_importance_weights(
        learner, behavior, clip_eps_lo=0.2, clip_eps_hi=0.28, tis_cap=2.0
    )
    assert out["ratios"][0] == pytest.approx(5.0, abs=1e-5)
    assert out["tis_ratios"][0] == pytest.approx(2.0, abs=1e-5)
    assert out["clipped_ratios"][0] == pytest.approx(1.28, abs=1e-5)
    assert out["clipped_ratios"][2] == pytest.approx(0.8, abs=1e-5)
    assert out["tis_trunc_frac"] == pytest.approx(1.0 / 3.0, abs=1e-6)
    assert out["clip_frac"] == pytest.approx(2.0 / 3.0, abs=1e-6)
    assert out["actor_learner_kl_est"] == pytest.approx(sum(learner) / 3.0 + 0.5 / 3.0, abs=1e-6)
    assert out["seq_geo_mean_rho"] == pytest.approx(math.exp(out["actor_learner_kl_est"]), abs=1e-5)


def test_async_replay_buffer_roundtrip_and_validation(tmp_path: Path) -> None:
    with pytest.raises(ValueError, match="behavior_logps length"):
        RolloutTrajectory(
            token_ids=(1, 2), behavior_logps=(-0.1,), reward=0.0, passed=False, terminated=True
        )

    buf = AsyncReplayBuffer(capacity=2)
    g_sat = _make_group("all_pass", (_make_traj(1.0, True), _make_traj(1.0, True)))
    g_mix = _make_group("mixed", (_make_traj(1.0, True), _make_traj(0.0, False)))
    g_mix2 = _make_group("mixed2", (_make_traj(1.05, True), _make_traj(0.25, False)))
    buf.add_group(g_sat)
    buf.add_group(g_mix)
    buf.add_group(g_mix2)  # evicts g_sat due to capacity=2
    assert len(buf) == 2

    out_path = tmp_path / "replay.jsonl"
    assert buf.save_jsonl(out_path) == 2
    buf2 = AsyncReplayBuffer(capacity=8)
    assert buf2.load_jsonl(out_path) == 2
    stats = buf2.stats()
    assert stats["total_groups"] == 2
    assert stats["mixed_groups"] == 2
    assert stats["total_trajectories"] == 4
    assert stats["actor_models"] == ["qwen3-14b-4bit"]
    sampled = buf2.sample_mixed_groups(1, rng=random.Random(7))
    assert len(sampled) == 1 and sampled[0].is_mixed


def test_single_pass_gate_roundtrip_and_validation(tmp_path: Path) -> None:
    gate = SinglePassLatentGate.random_init(d_model=32, hidden_dim=16, seed=11, source_model="test")
    hs = np.random.default_rng(3).normal(size=(7, 32)).astype(np.float32)
    v1 = gate.predict(hs)
    assert 0.0 <= v1.probability <= 1.0
    assert abs(sum(v1.mode_probs.values()) - 1.0) < 1e-4
    assert v1.latency_ms < 5.0

    ckpt = tmp_path / "gate.safetensors"
    gate.save(ckpt, dtype="float32")
    gate2 = SinglePassLatentGate.load(ckpt)
    v2 = gate2.predict(hs)
    assert v2.probability == pytest.approx(v1.probability, abs=1e-6)
    assert v2.mode == v1.mode

    # Float16 save/load parity check
    ckpt16 = tmp_path / "gate16.safetensors"
    gate.save(ckpt16, dtype="float16")
    v3 = SinglePassLatentGate.load(ckpt16).predict(hs)
    assert v3.probability == pytest.approx(v1.probability, abs=1e-3)

    # Reject non-finite hidden states
    bad = hs.copy()
    bad[0, 0] = float("nan")
    with pytest.raises(ValueError, match="non-finite"):
        gate.predict(bad)


def test_candidate_reranker_prefers_valid_terminated_candidate() -> None:
    rr = CandidateRerankerHead()
    cands = [
        {
            "mean_logp": -0.2,
            "min_logp": -0.8,
            "token_count": 12,
            "terminated": False,
            "wasm_valid": False,
            "has_loop": False,
            "fuel_used": 0,
            "trapped": False,
        },
        {
            "mean_logp": -0.35,
            "min_logp": -1.1,
            "token_count": 16,
            "terminated": True,
            "wasm_valid": True,
            "has_loop": True,
            "fuel_used": 120,
            "trapped": False,
        },
        {
            "mean_logp": -0.15,
            "min_logp": -0.5,
            "token_count": 10,
            "terminated": True,
            "wasm_valid": True,
            "has_loop": False,
            "fuel_used": 50,
            "trapped": True,
        },
    ]
    res = rr.rerank(cands)
    assert res.best_index == 1
    assert abs(sum(res.choice_probs) - 1.0) < 1e-5
    assert res.scores[1] > res.scores[2] > res.scores[0]


def test_result_projector_discrimination_and_roundtrip(tmp_path: Path) -> None:
    e_a = encode_execution_result(ExecutionResultSpec("i32", scalar_value=42.0, int_value=42))
    e_b = encode_execution_result(ExecutionResultSpec("i32", scalar_value=43.0, int_value=43))
    e_trap = encode_execution_result(ExecutionResultSpec("trap", verified_ok=False))
    assert float(np.linalg.norm(e_a - e_b)) > 1.0
    assert float(np.linalg.norm(e_a - e_trap)) > 1.0

    proj = ResultResidualProjector.random_init(
        d_model=32, n_inject_tokens=2, hidden_dim=16, inject_scale=0.15
    )
    hs = np.full((6, 32), 2.0, dtype=np.float32)
    inj = proj.project(ExecutionResultSpec("i32", scalar_value=42.0, int_value=42), hs)
    assert inj.shape == (2, 32)
    assert float(np.sqrt(np.mean(inj * inj))) == pytest.approx(0.3, abs=1e-4)

    ckpt = tmp_path / "proj.safetensors"
    proj.save(ckpt, dtype="float32")
    proj2 = ResultResidualProjector.load(ckpt)
    inj2 = proj2.project(ExecutionResultSpec("i32", scalar_value=42.0, int_value=42), hs)
    assert np.allclose(inj, inj2, atol=1e-5)


def test_interleaved_executor_and_router_neural_gate() -> None:
    gate = SinglePassLatentGate.random_init(d_model=16, hidden_dim=8, seed=1)
    # Force high execute logit for test determinism
    gate.w_bin.fill(0.0)
    gate.b_bin.fill(8.0)
    proj = ResultResidualProjector.random_init(d_model=16, n_inject_tokens=2, hidden_dim=8)
    hs = np.ones((4, 16), dtype=np.float32)

    calls: dict[str, Any] = {"exec": 0, "injected": None}

    def _exec_fn(prompt: str, _h: Any) -> ExecutionResultSpec:
        calls["exec"] += 1
        return ExecutionResultSpec("i32", scalar_value=9.0, int_value=9, fuel_used=20)

    def _resume_fn(_h: Any, injected: Any | None) -> dict[str, Any]:
        calls["injected"] = injected
        return {"ok": True, "injected_count": 0 if injected is None else int(injected.shape[0])}

    runner = InterleavedLatentExecutor(
        prefill_fn=lambda _p: hs,
        gate=gate,
        execute_fn=_exec_fn,
        projector=proj,
        resume_fn=_resume_fn,
    )

    out_exec = runner.run("take two numbers and return the bigger one")
    assert out_exec.triggered is True
    assert out_exec.code_tokens_emitted == 0
    assert calls["exec"] == 1
    assert out_exec.resume_output["injected_count"] == 2

    # Bypass when gate refuses execution (threshold=1.01)
    out_bypass = runner.run("explain photosynthesis", threshold=1.01)
    assert out_bypass.triggered is False
    assert out_bypass.wasm_exec_ms == 0.0
    assert calls["exec"] == 1
    assert out_bypass.resume_output["injected_count"] == 0

    # Router integration: neural gate overrides regex when provided, header/tool still win
    req_prose = {"messages": [{"role": "user", "content": "explain popcount theory"}]}
    dec_neural = classify_request(
        req_prose, route_mode="hybrid", neural_gate=gate, hidden_states=hs
    )
    assert dec_neural.target == "latent"
    assert dec_neural.reason.startswith("neural_gate_")

    gate.b_bin.fill(-8.0)
    req_compute = {"messages": [{"role": "user", "content": "compute i32 add a b"}]}
    dec_up = classify_request(req_compute, route_mode="hybrid", neural_gate=gate, hidden_states=hs)
    assert dec_up.target == "upstream"
    assert dec_up.reason.startswith("neural_gate_")

    # Header override still supersedes neural gate
    dec_hdr = classify_request(
        req_compute,
        route_mode="hybrid",
        headers={"x-vectorcompiler-route": "latent"},
        neural_gate=gate,
        hidden_states=hs,
    )
    assert dec_hdr.target == "latent"
    assert dec_hdr.reason == "header_override_latent"

    # Explicit contract still supersedes neural gate
    req_contract = {"messages": [{"role": "user", "content": "add"}], "param_types": ["i32", "i32"]}
    dec_c = classify_request(req_contract, route_mode="hybrid", neural_gate=gate, hidden_states=hs)
    assert dec_c.target == "latent"
    assert dec_c.reason == "explicit_contract"
