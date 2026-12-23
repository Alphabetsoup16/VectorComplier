"""Unit tests covering all 4 tiers of `CalibratedExecutionEngine` (Move 3)."""

from __future__ import annotations

import unittest
from typing import Any

from vectorcompiler import EvidenceRecord
from vectorcompiler.calibrated_engine import (
    CalibratedExecutionEngine,
    CalibratedPolicyConfig,
    CandidateArtifact,
    ExecOutcome,
)
from vectorcompiler.conformal_guard import (
    ConformalCalibrationSample,
    ConformalFeatures,
    SplitConformalGuard,
)
from vectorcompiler.ratchet_cache import WasmRatchetCache

_ADD_IR: dict[str, Any] = {
    "program_ir_version": 2,
    "export_name": "run",
    "func": {
        "sig": {"params": ["i32", "i32"], "results": ["i32"]},
        "locals": [],
        "body": [
            {"op": "local_get", "index": 0},
            {"op": "local_get", "index": 1},
            {"op": "i32_add"},
            {"op": "return"},
        ],
    },
}


class CalibratedEngineTest(unittest.TestCase):
    def _make_guard(self) -> SplitConformalGuard:
        samples = [
            ConformalCalibrationSample(
                features=ConformalFeatures(
                    gate_prob=0.98,
                    gate_margin=0.9,
                    first_token_margin=4.0,
                    mean_token_margin=3.5,
                    interface_confidence=0.99,
                ),
                correct=True,
            )
            for _ in range(80)
        ] + [
            ConformalCalibrationSample(
                features=ConformalFeatures(
                    gate_prob=0.55,
                    gate_margin=0.1,
                    first_token_margin=-0.5,
                    mean_token_margin=-0.2,
                    interface_confidence=0.6,
                ),
                correct=False,
            )
            for _ in range(10)
        ]
        guard = SplitConformalGuard()
        guard.calibrate(
            samples,
            alpha=0.05,
            escalate_alpha=0.15,
            mode="risk_controlled",
            calibration_source="unit_test_dev_split",
        )
        return guard

    def test_all_four_tiers_and_mandatory_exec(self) -> None:
        cache = WasmRatchetCache(max_entries=32, require_verified=True)
        guard = self._make_guard()
        engine = CalibratedExecutionEngine(
            policy=CalibratedPolicyConfig(repair_budget_ms=500.0, max_repair_attempts=2),
            ratchet_cache=cache,
            conformal_guard=guard,
        )

        hi_feat = ConformalFeatures(
            gate_prob=0.99,
            gate_margin=0.95,
            first_token_margin=4.5,
            mean_token_margin=4.0,
            interface_confidence=0.99,
        )
        lo_feat = ConformalFeatures(
            gate_prob=0.20,
            gate_margin=-0.6,
            first_token_margin=-2.0,
            mean_token_margin=-2.0,
            interface_confidence=0.2,
        )

        decode_calls = 0

        def _decode_ok() -> CandidateArtifact:
            nonlocal decode_calls
            decode_calls += 1
            return CandidateArtifact(
                ir_module=_ADD_IR,
                features=hi_feat,
                decode_ms=12.0,
                public_tests_passed=True,
                proven_contract_id="add-v1",
            )

        def _exec_sum(_ir: Any, args: Any) -> ExecOutcome:
            return ExecOutcome(ok=True, value=sum(int(a) for a in args), exec_ms=0.5)

        # Tier 1: cold fast path admits to cache
        r1 = engine.run(
            "Compute sum for a=10, b=20",
            param_types=["i32", "i32"],
            args=[10, 20],
            contract_id="add-v1",
            decode_fn=_decode_ok,
            exec_fn=_exec_sum,
        )
        self.assertEqual(r1.tier, "conformal_fast_path")
        self.assertEqual(r1.value, 30)
        self.assertEqual(decode_calls, 1)

        # Tier 0: warm cache hit skips decode but STILL executes fresh args!
        r0 = engine.run(
            "Compute sum for a=100, b=23",
            param_types=["i32", "i32"],
            args=[100, 23],
            contract_id="add-v1",
            decode_fn=_decode_ok,
            exec_fn=_exec_sum,
        )
        self.assertEqual(r0.tier, "ratchet_cache")
        self.assertTrue(r0.cache_hit)
        self.assertTrue(r0.skipped_neural_decode)
        self.assertEqual(r0.value, 123)
        self.assertEqual(decode_calls, 1)  # decode skipped!

        # Tier 2: trap triggers z_obs repair recovery
        rep_calls = 0

        def _exec_fail_first(ir: Any, _args: Any) -> ExecOutcome:
            if ir.get("export_name") == "bad":
                return ExecOutcome(ok=False, trapped=True, trap_kind="div_by_zero", exec_ms=0.4)
            return ExecOutcome(ok=True, value=42, exec_ms=0.4)

        def _repair(_cand: CandidateArtifact, _last: ExecOutcome | None) -> CandidateArtifact:
            nonlocal rep_calls
            rep_calls += 1
            return CandidateArtifact(
                ir_module=_ADD_IR, features=hi_feat, decode_ms=5.0, public_tests_passed=True
            )

        r2 = engine.run(
            "Divide carefully for a=6, b=0",
            param_types=["i32", "i32"],
            args=[6, 0],
            decode_fn=lambda: CandidateArtifact(
                ir_module={**_ADD_IR, "export_name": "bad"},
                features=hi_feat,
                decode_ms=8.0,
                public_tests_passed=True,
            ),
            exec_fn=_exec_fail_first,
            repair_fn=_repair,
        )
        self.assertEqual(r2.tier, "zobs_repair_path")
        self.assertTrue(r2.ok)
        self.assertEqual(r2.repair_attempts, 1)
        self.assertEqual(rep_calls, 1)

        # Tier 3: low-confidence conformal score cleanly abstains
        r3 = engine.run(
            "Unseen weird task",
            param_types=["i32", "i32"],
            args=[1, 2],
            decode_fn=lambda: CandidateArtifact(ir_module=_ADD_IR, features=lo_feat, decode_ms=9.0),
            exec_fn=_exec_sum,
        )
        self.assertEqual(r3.tier, "abstain")
        self.assertTrue(r3.abstained)
        self.assertFalse(r3.ok)

        self.assertEqual(
            engine.tier_counts(),
            {
                "ratchet_cache": 1,
                "conformal_fast_path": 1,
                "zobs_repair_path": 1,
                "abstain": 1,
            },
        )

    def test_policy_config_validation(self) -> None:
        for bad_budget in (-0.01, -100.0, float("nan"), float("inf"), float("-inf")):
            with self.subTest(repair_budget_ms=bad_budget), self.assertRaises(ValueError):
                CalibratedPolicyConfig(repair_budget_ms=bad_budget)
        for bad_attempts in (-1, -5):
            with self.subTest(max_repair_attempts=bad_attempts), self.assertRaises(ValueError):
                CalibratedPolicyConfig(max_repair_attempts=bad_attempts)
        # Zero values are valid and honored
        cfg = CalibratedPolicyConfig(repair_budget_ms=0.0, max_repair_attempts=0)
        self.assertEqual(cfg.repair_budget_ms, 0.0)
        self.assertEqual(cfg.max_repair_attempts, 0)

    def test_zero_max_repair_attempts_makes_zero_repair_calls(self) -> None:
        clock = [0.0]
        rep_calls = 0

        def _repair(_cand: CandidateArtifact, _last: ExecOutcome | None) -> CandidateArtifact:
            nonlocal rep_calls
            rep_calls += 1
            return CandidateArtifact(ir_module=_ADD_IR, public_tests_passed=True)

        engine = CalibratedExecutionEngine(
            policy=CalibratedPolicyConfig(repair_budget_ms=100.0, max_repair_attempts=0),
            ratchet_cache=WasmRatchetCache(max_entries=8, require_verified=True),
            clock_fn=lambda: clock[0],
        )
        res = engine.run(
            "zero attempts task",
            param_types=["i32", "i32"],
            args=[1, 2],
            decode_fn=lambda: CandidateArtifact(ir_module=_ADD_IR, public_tests_passed=False),
            exec_fn=lambda _ir, _a: ExecOutcome(ok=True, value=3),
            repair_fn=_repair,
        )
        self.assertTrue(res.abstained)
        self.assertFalse(res.ok)
        self.assertFalse(res.budget_exceeded)
        self.assertEqual(res.repair_attempts, 0)
        self.assertEqual(rep_calls, 0)

    def test_zero_repair_budget_makes_zero_repair_calls(self) -> None:
        clock = [0.0]
        rep_calls = 0

        def _repair(_cand: CandidateArtifact, _last: ExecOutcome | None) -> CandidateArtifact:
            nonlocal rep_calls
            rep_calls += 1
            return CandidateArtifact(ir_module=_ADD_IR, public_tests_passed=True)

        engine = CalibratedExecutionEngine(
            policy=CalibratedPolicyConfig(repair_budget_ms=0.0, max_repair_attempts=3),
            ratchet_cache=WasmRatchetCache(max_entries=8, require_verified=True),
            clock_fn=lambda: clock[0],
        )
        res = engine.run(
            "zero budget task",
            param_types=["i32", "i32"],
            args=[1, 2],
            decode_fn=lambda: CandidateArtifact(ir_module=_ADD_IR, public_tests_passed=False),
            exec_fn=lambda _ir, _a: ExecOutcome(ok=True, value=3),
            repair_fn=_repair,
        )
        self.assertTrue(res.abstained)
        self.assertTrue(res.budget_exceeded)
        self.assertEqual(res.abstain_reason, "repair_budget_exceeded")
        self.assertEqual(res.repair_attempts, 0)
        self.assertEqual(rep_calls, 0)

    def test_strict_budget_rejects_late_passing_repair_and_skips_cache(self) -> None:
        clock = [10.0]
        cache = WasmRatchetCache(max_entries=8, require_verified=True)
        exec_calls = 0

        def _slow_repair(_cand: CandidateArtifact, _last: ExecOutcome | None) -> CandidateArtifact:
            clock[0] += 0.025  # 25ms > 5ms budget
            return CandidateArtifact(ir_module=_ADD_IR, public_tests_passed=True)

        def _exec(_ir: Any, _a: Any) -> ExecOutcome:
            nonlocal exec_calls
            exec_calls += 1
            return ExecOutcome(ok=True, value=42)

        engine = CalibratedExecutionEngine(
            policy=CalibratedPolicyConfig(
                repair_budget_ms=5.0, max_repair_attempts=2, strict_budget=True
            ),
            ratchet_cache=cache,
            clock_fn=lambda: clock[0],
        )
        res = engine.run(
            "slow repair task",
            param_types=["i32", "i32"],
            args=[20, 22],
            decode_fn=lambda: CandidateArtifact(ir_module=_ADD_IR, public_tests_passed=False),
            exec_fn=_exec,
            repair_fn=_slow_repair,
        )
        self.assertEqual(res.tier, "abstain")
        self.assertTrue(res.abstained)
        self.assertTrue(res.budget_exceeded)
        self.assertFalse(res.cache_admitted)
        self.assertEqual(res.abstain_reason, "repair_budget_exceeded")
        self.assertEqual(exec_calls, 0)
        self.assertEqual(cache.stats()["size"], 0)

    def test_cooperative_deadline_ms_signature_dispatch(self) -> None:
        clock = [0.0]
        seen_deadlines: list[float] = []

        def _coop_repair(
            _cand: CandidateArtifact,
            _last: ExecOutcome | None,
            *,
            deadline_ms: float,
        ) -> CandidateArtifact:
            seen_deadlines.append(deadline_ms)
            clock[0] += 0.002  # 2ms within 10ms budget
            return CandidateArtifact(ir_module=_ADD_IR, public_tests_passed=True)

        engine = CalibratedExecutionEngine(
            policy=CalibratedPolicyConfig(repair_budget_ms=10.0, max_repair_attempts=2),
            ratchet_cache=WasmRatchetCache(max_entries=8, require_verified=True),
            clock_fn=lambda: clock[0],
        )
        r_coop = engine.run(
            "coop deadline task",
            param_types=["i32", "i32"],
            args=[3, 4],
            decode_fn=lambda: CandidateArtifact(ir_module=_ADD_IR, public_tests_passed=False),
            exec_fn=lambda _ir, _a: ExecOutcome(ok=True, value=7),
            repair_fn=_coop_repair,
        )
        self.assertEqual(r_coop.tier, "zobs_repair_path")
        self.assertTrue(r_coop.ok)
        self.assertTrue(r_coop.cache_admitted)
        self.assertEqual(len(seen_deadlines), 1)
        self.assertAlmostEqual(seen_deadlines[0], 10.0, places=3)

        # Two-arg repair callback must continue working without receiving deadline_ms
        seen_two_arg = 0

        def _legacy_repair(
            _cand: CandidateArtifact, _last: ExecOutcome | None
        ) -> CandidateArtifact:
            nonlocal seen_two_arg
            seen_two_arg += 1
            clock[0] += 0.001
            return CandidateArtifact(ir_module=_ADD_IR, public_tests_passed=True)

        r_leg = engine.run(
            "legacy two arg task",
            param_types=["i32", "i32"],
            args=[5, 6],
            decode_fn=lambda: CandidateArtifact(ir_module=_ADD_IR, public_tests_passed=False),
            exec_fn=lambda _ir, _a: ExecOutcome(ok=True, value=11),
            repair_fn=_legacy_repair,
        )
        self.assertEqual(r_leg.tier, "zobs_repair_path")
        self.assertEqual(seen_two_arg, 1)

    def test_slow_exec_fn_exceeds_repair_budget_and_skips_cache(self) -> None:
        clock = [0.0]
        cache = WasmRatchetCache(max_entries=8, require_verified=True)

        def _fast_repair(_cand: CandidateArtifact, _last: ExecOutcome | None) -> CandidateArtifact:
            clock[0] += 0.002  # 2ms repair
            return CandidateArtifact(ir_module=_ADD_IR, public_tests_passed=True)

        def _slow_exec(_ir: Any, _a: Any) -> ExecOutcome:
            clock[0] += 0.010  # 10ms exec -> total 12ms > 5ms budget
            return ExecOutcome(ok=True, value=99, exec_ms=10.0)

        engine = CalibratedExecutionEngine(
            policy=CalibratedPolicyConfig(
                repair_budget_ms=5.0, max_repair_attempts=2, strict_budget=True
            ),
            ratchet_cache=cache,
            clock_fn=lambda: clock[0],
        )
        res = engine.run(
            "slow exec after repair",
            param_types=["i32", "i32"],
            args=[1, 2],
            decode_fn=lambda: CandidateArtifact(ir_module=_ADD_IR, public_tests_passed=False),
            exec_fn=_slow_exec,
            repair_fn=_fast_repair,
        )
        self.assertEqual(res.tier, "abstain")
        self.assertTrue(res.abstained)
        self.assertTrue(res.budget_exceeded)
        self.assertFalse(res.cache_admitted)
        self.assertEqual(res.abstain_reason, "repair_budget_exceeded")
        self.assertEqual(cache.stats()["size"], 0)

    def test_trap_plus_budget_exhaustion(self) -> None:
        clock = [0.0]
        cache = WasmRatchetCache(max_entries=8, require_verified=True)

        def _exec(ir: Any, _a: Any) -> ExecOutcome:
            if ir.get("export_name") == "bad":
                return ExecOutcome(ok=False, trapped=True, trap_kind="div_by_zero")
            return ExecOutcome(ok=True, value=1)

        def _slow_repair(_cand: CandidateArtifact, _last: ExecOutcome | None) -> CandidateArtifact:
            clock[0] += 0.020
            return CandidateArtifact(ir_module=_ADD_IR, public_tests_passed=True)

        engine = CalibratedExecutionEngine(
            policy=CalibratedPolicyConfig(repair_budget_ms=5.0, max_repair_attempts=2),
            ratchet_cache=cache,
            clock_fn=lambda: clock[0],
        )
        res = engine.run(
            "trap then budget exhausted",
            param_types=["i32", "i32"],
            args=[1, 0],
            decode_fn=lambda: CandidateArtifact(
                ir_module={**_ADD_IR, "export_name": "bad"},
                public_tests_passed=True,
            ),
            exec_fn=_exec,
            repair_fn=_slow_repair,
        )
        self.assertTrue(res.abstained)
        self.assertTrue(res.budget_exceeded)
        self.assertFalse(res.cache_admitted)
        self.assertEqual(res.abstain_reason, "repair_budget_exceeded")
        self.assertEqual(res.trap_kind, "div_by_zero")
        self.assertEqual(cache.stats()["size"], 0)

    def test_evidence_admission_matrix(self) -> None:
        cases: list[tuple[str, bool | None, EvidenceRecord | None, bool, bool]] = [
            # (label, public_tests_passed, evidence, expect_fast_ok, expect_cached)
            ("pub_none", None, None, True, False),
            ("pub_false", False, None, False, False),
            ("pub_true", True, None, True, True),
            ("ev_untested", True, EvidenceRecord(status="untested"), True, False),
            (
                "ev_executed_only",
                True,
                EvidenceRecord(status="executed_only", tests_total=1, tests_passed=1),
                True,
                False,
            ),
            (
                "ev_failed",
                True,
                EvidenceRecord(status="failed", tests_total=3, tests_passed=2),
                True,
                False,
            ),
            (
                "ev_contract_empty",
                True,
                EvidenceRecord(status="contract_tested", tests_total=0, tests_passed=0),
                True,
                False,
            ),
            (
                "ev_contract_partial",
                True,
                EvidenceRecord(status="contract_tested", tests_total=3, tests_passed=2),
                True,
                False,
            ),
            (
                "ev_contract_full",
                None,
                EvidenceRecord(status="contract_tested", tests_total=3, tests_passed=3),
                True,
                True,
            ),
            (
                "ev_differential_full",
                None,
                EvidenceRecord(status="differential_verified", tests_total=2, tests_passed=2),
                True,
                True,
            ),
            (
                "ev_formal_proved",
                None,
                EvidenceRecord(status="formal_proved", method="smt_z3"),
                True,
                True,
            ),
        ]
        for label, pub_flag, ev, expect_ok, expect_cached in cases:
            with self.subTest(case=label):
                cache = WasmRatchetCache(max_entries=8, require_verified=True)
                engine = CalibratedExecutionEngine(
                    policy=CalibratedPolicyConfig(
                        enable_ratchet_cache=True,
                        admit_only_verified=True,
                        enable_zobs_repair=False,
                    ),
                    ratchet_cache=cache,
                )
                res = engine.run(
                    f"matrix task {label}",
                    param_types=["i32", "i32"],
                    args=[2, 3],
                    decode_fn=lambda p=pub_flag, e=ev: CandidateArtifact(
                        ir_module=_ADD_IR,
                        public_tests_passed=p,
                        evidence=e,
                    ),
                    exec_fn=lambda _ir, _a: ExecOutcome(ok=True, value=5),
                )
                self.assertEqual(res.ok, expect_ok, label)
                self.assertEqual(res.cache_admitted, expect_cached, label)
                self.assertEqual(cache.stats()["size"], 1 if expect_cached else 0, label)


if __name__ == "__main__":
    unittest.main()


def test_bounded_cache_binds_exact_call():
    engine = CalibratedExecutionEngine(
        ratchet_cache=WasmRatchetCache(require_verified=True),
        conformal_guard=CalibratedEngineTest()._make_guard(),
    )
    feat = ConformalFeatures(
        gate_prob=0.99,
        gate_margin=0.95,
        first_token_margin=4.5,
        mean_token_margin=4.0,
        interface_confidence=0.99,
    )

    def invoke(args):
        return engine.run(
            "Compute sum for a=10, b=20",
            param_types=["i32", "i32"],
            args=args,
            decode_fn=lambda: CandidateArtifact(
                ir_module=_ADD_IR, features=feat, decode_ms=1.0, public_tests_passed=True
            ),
            exec_fn=lambda ir, values: ExecOutcome(ok=True, value=sum(values)),
        )

    assert invoke(None).value == 30
    assert invoke(None).cache_hit
    changed = invoke([5, 6])
    assert changed.value == 11 and not changed.cache_hit
    warm = invoke([5, 6])
    assert warm.cache_hit and warm.value == 11
