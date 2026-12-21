"""Unit tests for Wave 5 Pillar #4 (`SplitConformalGuard`)."""

from __future__ import annotations

import math
import tempfile
import unittest
from pathlib import Path

from vectorcompiler.conformal_guard import (
    ConformalCalibrationSample,
    ConformalFeatures,
    SplitConformalGuard,
    clopper_pearson_upper_bound,
    compute_finite_sample_quantile,
)


class ConformalQuantileMathTest(unittest.TestCase):
    def test_finite_sample_quantile_exact_formula(self) -> None:
        # n = 19 scores: [0.05, 0.10, ..., 0.95]
        scores = [round(0.05 * i, 4) for i in range(1, 20)]
        # alpha = 0.10 -> ceil(20 * 0.90) - 1 = 18 - 1 = 17 -> scores[17] = 0.90
        self.assertAlmostEqual(compute_finite_sample_quantile(scores, 0.10), 0.90, places=6)
        # alpha = 0.05 -> ceil(20 * 0.95) - 1 = 19 - 1 = 18 -> scores[18] = 0.95
        self.assertAlmostEqual(compute_finite_sample_quantile(scores, 0.05), 0.95, places=6)
        # alpha = 0.50 -> ceil(20 * 0.50) - 1 = 10 - 1 = 9 -> scores[9] = 0.50
        self.assertAlmostEqual(compute_finite_sample_quantile(scores, 0.50), 0.50, places=6)

        # Small n where ceil((n + 1) * (1 - alpha)) exceeds n -> clamped to n - 1
        small = [0.1, 0.2, 0.3]
        self.assertAlmostEqual(compute_finite_sample_quantile(small, 0.05), 0.3, places=6)
        # Single calibration sample -> returns sole score for any valid alpha
        self.assertAlmostEqual(compute_finite_sample_quantile([0.42], 0.10), 0.42, places=6)

    def test_quantile_guards_empty_and_invalid_alpha(self) -> None:
        with self.assertRaises(ValueError):
            compute_finite_sample_quantile([], 0.10)
        for bad_alpha in (0.0, -0.1, 1.0, 1.5, math.nan, math.inf):
            with self.assertRaises(ValueError):
                compute_finite_sample_quantile([0.1, 0.2], bad_alpha)


class SplitConformalGuardTest(unittest.TestCase):
    def _make_calibration_samples(self) -> list[ConformalCalibrationSample]:
        # 19 passing samples spanning low to moderate risk, plus 3 failing samples
        samples: list[ConformalCalibrationSample] = []
        for idx in range(19):
            frac = idx / 18.0
            feat = ConformalFeatures(
                gate_prob=max(0.55, 0.99 - 0.40 * frac),
                gate_margin=4.0 - 3.5 * frac,
                first_token_margin=4.5 - 3.8 * frac,
                mean_token_margin=4.0 - 3.2 * frac,
                interface_confidence=max(0.60, 0.99 - 0.35 * frac),
            )
            samples.append(ConformalCalibrationSample(features=feat, correct=True))
        for _ in range(3):
            samples.append(
                ConformalCalibrationSample(
                    features=ConformalFeatures(
                        gate_prob=0.15,
                        gate_margin=-2.5,
                        first_token_margin=-1.0,
                        mean_token_margin=-0.8,
                        interface_confidence=0.20,
                    ),
                    correct=False,
                )
            )
        return samples

    def test_nonconformity_score_is_monotone_and_bounded(self) -> None:
        guard = SplitConformalGuard()
        high_conf = ConformalFeatures(
            gate_prob=0.98,
            gate_margin=5.0,
            first_token_margin=5.0,
            mean_token_margin=4.5,
            interface_confidence=0.99,
        )
        mid_conf = ConformalFeatures(
            gate_prob=0.70,
            gate_margin=1.0,
            first_token_margin=1.0,
            mean_token_margin=1.0,
            interface_confidence=0.75,
        )
        low_conf = ConformalFeatures(
            gate_prob=0.10,
            gate_margin=-3.0,
            first_token_margin=-2.0,
            mean_token_margin=-2.0,
            interface_confidence=0.10,
        )
        s_hi = guard.nonconformity_score(high_conf)
        s_mid = guard.nonconformity_score(mid_conf)
        s_lo = guard.nonconformity_score(low_conf)
        self.assertTrue(0.0 <= s_hi < s_mid < s_lo <= 1.0)

        # Optional interface_confidence / gate_margin omitted still stays bounded in [0, 1]
        minimal = ConformalFeatures(gate_prob=0.8, first_token_margin=2.0, mean_token_margin=1.5)
        s_min = guard.nonconformity_score(minimal)
        self.assertTrue(0.0 <= s_min <= 1.0)

    def test_three_way_execute_escalate_abstain_routing(self) -> None:
        guard = SplitConformalGuard()
        samples = self._make_calibration_samples()
        guard.calibrate(
            samples,
            alpha=0.10,
            escalate_alpha=0.05,
            calibration_source="dev_val_split_v1",
            seed=42,
            calibrated_at="2026-12-21T00:00:00+00:00",
        )
        self.assertTrue(guard.is_calibrated)
        self.assertEqual(guard.calibration_n, 19)
        self.assertEqual(guard.calibration_source, "dev_val_split_v1")
        self.assertLess(guard.threshold_execute, guard.threshold_escalate)

        # High confidence -> execute
        dec_exec = guard.predict(
            ConformalFeatures(
                gate_prob=0.97,
                gate_margin=3.8,
                first_token_margin=4.2,
                mean_token_margin=3.9,
                interface_confidence=0.96,
            )
        )
        self.assertEqual(dec_exec.action, "execute")
        self.assertLessEqual(dec_exec.nonconformity_score, dec_exec.threshold_execute)

        # Borderline score between threshold_execute and threshold_escalate -> escalate_flex
        # The 19th passing sample sits at threshold_escalate (> threshold_execute)
        borderline_feat = samples[18].features
        dec_esc = guard.predict(borderline_feat)
        self.assertEqual(dec_esc.action, "escalate_flex")
        self.assertGreater(dec_esc.nonconformity_score, dec_esc.threshold_execute)
        self.assertLessEqual(dec_esc.nonconformity_score, dec_esc.threshold_escalate)

        # Low confidence -> abstain_fallback
        dec_abs = guard.predict(
            ConformalFeatures(
                gate_prob=0.12,
                gate_margin=-2.5,
                first_token_margin=-1.5,
                mean_token_margin=-1.2,
                interface_confidence=0.15,
            )
        )
        self.assertEqual(dec_abs.action, "abstain_fallback")
        self.assertGreater(dec_abs.nonconformity_score, dec_abs.threshold_escalate)

    def test_error_guards_and_uncalibrated_predict(self) -> None:
        guard = SplitConformalGuard()
        with self.assertRaises(RuntimeError):
            guard.predict(ConformalFeatures(gate_prob=0.9))

        with self.assertRaises(ValueError):
            guard.calibrate([], calibration_source="dev_val")

        # All-failing calibration set rejected
        with self.assertRaises(ValueError):
            guard.calibrate(
                [(ConformalFeatures(gate_prob=0.2), False)],
                calibration_source="dev_val",
            )

        # Invalid alpha / escalate_alpha ordering
        sample = [(ConformalFeatures(gate_prob=0.9), True)]
        with self.assertRaises(ValueError):
            guard.calibrate(sample, alpha=0.0, calibration_source="dev_val")
        with self.assertRaises(ValueError):
            guard.calibrate(sample, alpha=1.0, calibration_source="dev_val")
        with self.assertRaises(ValueError):
            guard.calibrate(sample, alpha=0.10, escalate_alpha=0.20, calibration_source="dev_val")

        # Invalid feature bounds
        with self.assertRaises(ValueError):
            ConformalFeatures(gate_prob=1.2)
        with self.assertRaises(ValueError):
            ConformalFeatures(gate_prob=0.5, interface_confidence=-0.1)

    def test_split_hygiene_rejects_sealed_cohorts(self) -> None:
        guard = SplitConformalGuard()
        sample = [(ConformalFeatures(gate_prob=0.95, first_token_margin=3.0), True)]
        for forbidden in (
            "",
            "   ",
            "sealed_600",
            "sealed_600_cohort_1",
            "path/to/sealed_600_cohort_2.jsonl",
            "SEALED-COHORT-eval",
        ):
            with self.assertRaises(ValueError):
                guard.calibrate(sample, calibration_source=forbidden)

        # Also reject tampered serialized dicts referencing sealed cohorts
        guard.calibrate(sample, calibration_source="clean_dev_cal_v1")
        tampered = guard.to_dict()
        tampered["calibration_source"] = "sealed_600_cohort_1"
        with self.assertRaises(ValueError):
            SplitConformalGuard.from_dict(tampered)

    def test_json_save_load_and_dict_roundtrip(self) -> None:
        guard = SplitConformalGuard().calibrate(
            self._make_calibration_samples(),
            alpha=0.10,
            escalate_alpha=0.05,
            calibration_source="dev_cal_2026_12",
            seed=7,
            calibrated_at="2026-12-21T01:02:03+00:00",
        )
        with tempfile.TemporaryDirectory() as tmpd:
            out_path = Path(tmpd) / "conformal_guard.json"
            guard.save(out_path)
            reloaded = SplitConformalGuard.load(out_path)

        self.assertEqual(reloaded.to_dict(), guard.to_dict())
        probe = ConformalFeatures(
            gate_prob=0.82,
            gate_margin=2.1,
            first_token_margin=2.5,
            mean_token_margin=2.0,
            interface_confidence=0.88,
        )
        self.assertEqual(reloaded.predict(probe), guard.predict(probe))

    def test_risk_controlled_mode_tightens_on_low_score_failures_and_roundtrips(self) -> None:
        # 50 clean low-risk passing samples + 10 moderate-risk passing samples
        clean_samples: list[ConformalCalibrationSample] = []
        for idx in range(50):
            frac = idx / 49.0
            clean_samples.append(
                ConformalCalibrationSample(
                    features=ConformalFeatures(
                        gate_prob=0.99 - 0.05 * frac,
                        gate_margin=5.0 - 0.5 * frac,
                        first_token_margin=5.0 - 0.5 * frac,
                        mean_token_margin=5.0 - 0.5 * frac,
                        interface_confidence=0.99,
                    ),
                    correct=True,
                )
            )
        for idx in range(10):
            frac = idx / 9.0
            clean_samples.append(
                ConformalCalibrationSample(
                    features=ConformalFeatures(
                        gate_prob=0.75 - 0.15 * frac,
                        gate_margin=1.5 - 0.8 * frac,
                        first_token_margin=1.5 - 0.8 * frac,
                        mean_token_margin=1.5 - 0.8 * frac,
                        interface_confidence=0.80,
                    ),
                    correct=True,
                )
            )

        # Clopper-Pearson UCB sanity check: 0 errors in 59 trials at delta=0.05 -> < 0.05
        self.assertLess(clopper_pearson_upper_bound(0, 59, delta=0.05), 0.05)
        self.assertAlmostEqual(clopper_pearson_upper_bound(5, 5, delta=0.05), 1.0, places=6)

        g_clean = SplitConformalGuard().calibrate(
            clean_samples,
            alpha=0.10,
            escalate_alpha=0.05,
            mode="risk_controlled",
            delta=0.05,
            calibration_source="dev_val_clean",
        )
        self.assertEqual(g_clean.mode, "risk_controlled")
        self.assertGreater(g_clean.threshold_execute, 0.0)

        # Inject failures into the moderate-risk band -> risk_controlled MUST tighten threshold_execute
        noisy_samples = list(clean_samples)
        for _ in range(8):
            noisy_samples.append(
                ConformalCalibrationSample(
                    features=ConformalFeatures(
                        gate_prob=0.72,
                        gate_margin=1.2,
                        first_token_margin=1.2,
                        mean_token_margin=1.2,
                        interface_confidence=0.78,
                    ),
                    correct=False,
                )
            )
        g_noisy = SplitConformalGuard().calibrate(
            noisy_samples,
            alpha=0.10,
            escalate_alpha=0.05,
            mode="risk_controlled",
            delta=0.05,
            calibration_source="dev_val_with_failures",
        )
        self.assertLess(g_noisy.threshold_execute, g_clean.threshold_execute)

        # If every sample fails (no prefix satisfies UCB <= alpha), falls back conservatively to 0.0
        all_fail = [
            ConformalCalibrationSample(
                features=ConformalFeatures(gate_prob=0.95, first_token_margin=4.0),
                correct=False,
            )
            for _ in range(10)
        ]
        g_fail = SplitConformalGuard().calibrate(
            all_fail,
            alpha=0.10,
            escalate_alpha=0.05,
            mode="risk_controlled",
            delta=0.05,
            calibration_source="dev_val_all_fail",
        )
        self.assertEqual(g_fail.threshold_execute, 0.0)
        self.assertEqual(g_fail.threshold_escalate, 0.0)

        # JSON save/load round-trip preserves mode, delta, and predictions
        with tempfile.TemporaryDirectory() as tmpd:
            out_path = Path(tmpd) / "risk_guard.json"
            g_noisy.save(out_path)
            reloaded = SplitConformalGuard.load(out_path)
        self.assertEqual(reloaded.mode, "risk_controlled")
        self.assertAlmostEqual(reloaded.delta, 0.05, places=6)
        self.assertEqual(reloaded.to_dict(), g_noisy.to_dict())
        probe = ConformalFeatures(gate_prob=0.72, gate_margin=1.2, first_token_margin=1.2)
        self.assertEqual(reloaded.predict(probe), g_noisy.predict(probe))

    def test_margin_scale_prevents_logit_saturation_and_roundtrips(self) -> None:
        g_unit = SplitConformalGuard(margin_scale=1.0)
        g_scaled = SplitConformalGuard(margin_scale=6.0)
        low_m = ConformalFeatures(gate_prob=0.98, first_token_margin=4.0, mean_token_margin=4.0)
        high_m = ConformalFeatures(gate_prob=0.98, first_token_margin=14.0, mean_token_margin=14.0)
        gap_unit = g_unit.nonconformity_score(low_m) - g_unit.nonconformity_score(high_m)
        gap_scaled = g_scaled.nonconformity_score(low_m) - g_scaled.nonconformity_score(high_m)
        self.assertGreater(gap_scaled, gap_unit * 5.0)

        with tempfile.TemporaryDirectory() as tmpd:
            p = Path(tmpd) / "scaled_guard.json"
            g_scaled.save(p)
            reloaded = SplitConformalGuard.load(p)
        self.assertAlmostEqual(reloaded.margin_scale, 6.0, places=6)
        self.assertAlmostEqual(
            reloaded.nonconformity_score(low_m), g_scaled.nonconformity_score(low_m), places=9
        )
        with self.assertRaises(ValueError):
            SplitConformalGuard(margin_scale=0.0)
        with self.assertRaises(ValueError):
            SplitConformalGuard(margin_scale=-2.0)


if __name__ == "__main__":
    unittest.main()
