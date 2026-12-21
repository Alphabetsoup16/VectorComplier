"""Unit tests covering all 4 tiers of `CalibratedExecutionEngine` (Move 3)."""

from __future__ import annotations

import unittest
from typing import Any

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
                ir_module=_ADD_IR, features=hi_feat, decode_ms=12.0, public_tests_passed=True
            )

        def _exec_sum(_ir: Any, args: Any) -> ExecOutcome:
            return ExecOutcome(ok=True, value=sum(int(a) for a in args), exec_ms=0.5)

        # Tier 1: cold fast path admits to cache
        r1 = engine.run(
            "Compute sum for a=10, b=20",
            param_types=["i32", "i32"],
            args=[10, 20],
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


if __name__ == "__main__":
    unittest.main()
