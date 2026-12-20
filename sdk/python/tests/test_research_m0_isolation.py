"""Offline M0 tests: process-isolated harness, verdict semantics, and CI failure modes."""

from __future__ import annotations

import json
import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from benchmarks.research_v1.protocol import (  # noqa: E402
    family_clustered_bootstrap_ci,
    paired_latency_ratio_ci,
    paired_mcnemar_exact_p,
    sanitize_generator_request,
)
from benchmarks.research_v1.smoke_isolation import run_smoke  # noqa: E402


class ResearchM0IsolationTest(unittest.TestCase):
    def test_sanitize_allowlist_and_forbidden_keys(self) -> None:
        clean = sanitize_generator_request(
            {"request_id": "req_1", "prompt": "Compute 2 + 2", "track": "prompt_only"}
        )
        self.assertEqual(clean["request_id"], "req_1")
        with self.assertRaises(ValueError):
            sanitize_generator_request(
                {
                    "request_id": "req_1",
                    "prompt": "Compute 2 + 2",
                    "track": "prompt_only",
                    "hidden_cases": [{"args": [2, 2], "expect": 4}],
                }
            )
        with self.assertRaises(ValueError):
            sanitize_generator_request(
                {
                    "request_id": "req_1",
                    "prompt": "Compute 2 + 2",
                    "track": "prompt_only",
                    "signature": {"params": ["i32", "i32"], "results": ["i32"]},
                }
            )
        sig_ok = sanitize_generator_request(
            {
                "request_id": "req_1",
                "prompt": "Compute a + b",
                "track": "signature_supplied",
                "signature": {"params": ["i32", "i32"], "results": ["i32"]},
            }
        )
        self.assertIn("signature", sig_ok)

    def test_bootstrap_and_mcnemar_statistics(self) -> None:
        ci = family_clustered_bootstrap_ci(
            [("f1", 1.0), ("f1", 1.0), ("f2", 0.0), ("f2", 1.0), ("f3", 1.0)],
            n_resamples=400,
            seed=11,
        )
        self.assertGreaterEqual(ci["micro_mean"], 0.79)
        self.assertLessEqual(ci["micro_ci95_low"], ci["micro_mean"])
        self.assertGreaterEqual(ci["micro_ci95_high"], ci["micro_mean"])
        self.assertAlmostEqual(paired_mcnemar_exact_p(2, 0), 0.5, places=6)
        lat = paired_latency_ratio_ci([100.0, 120.0, 140.0], [20.0, 25.0, 30.0], n_resamples=400)
        self.assertGreater(lat["ratio"], 4.0)

    def test_legacy_manifest_references_existing_artifacts(self) -> None:
        manifest_path = ROOT / "benchmarks" / "research_v1" / "legacy_manifest.json"
        data = json.loads(manifest_path.read_text(encoding="utf-8"))
        for rel in data["artifacts"]:
            self.assertTrue((ROOT / rel).is_file(), f"Missing legacy artifact: {rel}")

    def test_end_to_end_m0_isolation_smoke(self) -> None:
        run_smoke()
