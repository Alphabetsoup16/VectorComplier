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

    def test_infer_interface_from_prompt_loops_slices_and_constants(self) -> None:
        from benchmarks.research_v1.single_stack_runner import infer_interface_from_prompt

        loop_if = infer_interface_from_prompt("Compute the sum 1 + 2 + ... + 15 iteratively.")
        self.assertEqual(loop_if.locs, ["i32", "i32", "i32"])
        self.assertEqual([a["value"] for a in loop_if.typed_args], [15])
        self.assertFalse(loop_if.has_memory)

        fib_if = infer_interface_from_prompt("Compute Fibonacci(12) with F(0)=0, F(1)=1.")
        self.assertEqual(fib_if.locs, ["i32", "i32", "i32"])
        self.assertEqual([a["value"] for a in fib_if.typed_args], [12])

        coeff_if = infer_interface_from_prompt("Compute i32 4 * 17 + 9.")
        self.assertEqual([a["value"] for a in coeff_if.typed_args], [17, 9])
        self.assertIn("4 * a + b", coeff_if.spec_prompt)

        bit_if = infer_interface_from_prompt("Compute (4321 & 255) << 8.")
        self.assertEqual([a["value"] for a in bit_if.typed_args], [4321])
        self.assertIn("& 255", bit_if.spec_prompt)
        self.assertIn("<< 8", bit_if.spec_prompt)

        slice_if = infer_interface_from_prompt("Find the maximum of [3, 9, -2, 7].")
        self.assertTrue(slice_if.has_memory)
        self.assertEqual(slice_if.locs, ["i32", "i32"])
        self.assertEqual(
            slice_if.typed_args,
            [{"type": "i32", "value": 0}, {"type": "i32", "value": 4}],
        )

        dot_if = infer_interface_from_prompt("Compute i32 (7 * 61) + (25 * 12).")
        self.assertEqual([a["value"] for a in dot_if.typed_args], [7, 61, 25, 12])

        xor_if = infer_interface_from_prompt("Compute i32 (255 ^ 85) + 120.")
        self.assertEqual(xor_if.locs, [])

        self.assertEqual(
            infer_interface_from_prompt("Compute 12 + 34 in hex.").output_format, "hex"
        )
        self.assertEqual(
            infer_interface_from_prompt("Is 9 > 4? Answer true or false.").output_format, "bool"
        )
        self.assertEqual(
            infer_interface_from_prompt(
                "Return JSON object for 11 * 13 with even flag."
            ).output_format,
            "json_even",
        )
