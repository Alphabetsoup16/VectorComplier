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
    def test_m3_paired_metrics(self) -> None:
        import runpy

        metrics = runpy.run_path(str(ROOT / "mlx" / "paired_metrics.py"))
        latency = ([8.0, 2.0, 12.0, 5.0], [2.0, 3.0, 4.0, 1.0])
        self.assertEqual(
            metrics["_paired_latency_ratio_ci"](*latency, n_resamples=100),
            paired_latency_ratio_ci(*latency, n_resamples=100),
        )
        delta = metrics["_paired_acc_delta_ci"](
            ["a", "a", "b", "b"], [True] * 4, [True, False, True, False], n_resamples=100
        )
        self.assertEqual(delta, {"delta_pp": 50.0, "ci95_low_pp": 50.0, "ci95_high_pp": 50.0})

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

        loop_if = infer_interface_from_prompt(
            "Compute the sum 1 + 2 + ... + 15 iteratively.", iter_locals=3
        )
        self.assertEqual(loop_if.locs, ["i32", "i32", "i32"])
        self.assertEqual(loop_if.sig_id, 4)
        self.assertEqual([a["value"] for a in loop_if.typed_args], [15])
        self.assertFalse(loop_if.has_memory)

        fib_if = infer_interface_from_prompt(
            "Compute Fibonacci(12) with F(0)=0, F(1)=1.", iter_locals=3
        )
        self.assertEqual(fib_if.locs, ["i32", "i32", "i32"])
        self.assertEqual(fib_if.sig_id, 4)
        self.assertEqual([a["value"] for a in fib_if.typed_args], [12])

        # Ordinal arguments stay as args while positional nouns remain literals
        ord_fib = infer_interface_from_prompt("Compute the 10th Fibonacci number.", iter_locals=3)
        self.assertEqual(ord_fib.locs, ["i32", "i32", "i32"])
        self.assertEqual(ord_fib.sig_id, 4)
        self.assertEqual([a["value"] for a in ord_fib.typed_args], [10])
        ord_tri = infer_interface_from_prompt("Compute the 12th triangular number.")
        self.assertEqual([a["value"] for a in ord_tri.typed_args], [12])
        ord_prime = infer_interface_from_prompt("Return the 15th prime number.")
        self.assertEqual([a["value"] for a in ord_prime.typed_args], [15])
        ord_fib4 = infer_interface_from_prompt("Compute the 10th Fibonacci number.", iter_locals=4)
        self.assertEqual(ord_fib4.locs, ["i32", "i32", "i32", "i32"])
        pos_byte = infer_interface_from_prompt("Return the 1st byte of value 42.")
        self.assertEqual([a["value"] for a in pos_byte.typed_args], [42])
        gcd_if = infer_interface_from_prompt("Compute gcd(48, 18).")
        self.assertEqual([a["value"] for a in gcd_if.typed_args], [48, 18])
        collatz_if = infer_interface_from_prompt("Count Collatz steps from 27 to reach 1.")
        self.assertEqual([a["value"] for a in collatz_if.typed_args], [27])
        dsum_if = infer_interface_from_prompt("Compute the digit sum of 98765.")
        self.assertEqual([a["value"] for a in dsum_if.typed_args], [98765])
        powmod_if = infer_interface_from_prompt("Compute 7^13 mod 100.", iter_locals=3)
        self.assertEqual(powmod_if.locs, ["i32", "i32", "i32"])
        self.assertEqual(powmod_if.sig_id, 4)
        self.assertEqual([a["value"] for a in powmod_if.typed_args], [7])
        self.assertIn("mod 100", powmod_if.spec_prompt)

        coeff_if = infer_interface_from_prompt("Compute i32 4 * 17 + 9.")
        self.assertEqual([a["value"] for a in coeff_if.typed_args], [17, 9])
        self.assertEqual(coeff_if.sig_id, 0)
        self.assertIn("4 * a + b", coeff_if.spec_prompt)

        bit_if = infer_interface_from_prompt("Compute (4321 & 255) << 8.")
        self.assertEqual([a["value"] for a in bit_if.typed_args], [4321])
        self.assertEqual(bit_if.sig_id, 0)
        self.assertIn("& 255", bit_if.spec_prompt)
        self.assertIn("<< 8", bit_if.spec_prompt)

        slice_if = infer_interface_from_prompt("Find the maximum of [3, 9, -2, 7].")
        self.assertTrue(slice_if.has_memory)
        self.assertEqual(slice_if.sig_id, 3)
        self.assertEqual(slice_if.locs, ["i32", "i32", "i32", "i32"])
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

    def test_all_mlx_typed_vocab_tables_match_rust_canonical_172(self) -> None:
        import ast
        import re

        rs_txt = (ROOT / "crates" / "vc-bridge" / "src" / "typed_decoder.rs").read_text(
            encoding="utf-8"
        )
        m = re.search(r"pub const TYPED_VOCAB_NAMES:.*?\[(.*?)\];", rs_txt, re.S)
        self.assertIsNotNone(m)
        assert m is not None
        rust_172 = re.findall(r'"([^"]+)"', m.group(1))
        self.assertEqual(len(rust_172), 172)
        self.assertEqual(
            rust_172[160:],
            [f"i32_lit_{i}" for i in range(8)] + [f"i64_lit_{i}" for i in range(4)],
        )

        checked: set[str] = set()
        for py_path in sorted((ROOT / "mlx").glob("*.py")):
            tree = ast.parse(py_path.read_text(encoding="utf-8"))
            for node in ast.walk(tree):
                if (
                    isinstance(node, ast.AnnAssign)
                    and getattr(node.target, "id", None) == "TYPED_VOCAB_NAMES"
                    and isinstance(node.value, (ast.Tuple, ast.List))
                ):
                    vals = list(ast.literal_eval(node.value))
                    self.assertIn(
                        len(vals),
                        (120, 127, 160, 172),
                        f"Unexpected TYPED_VOCAB_NAMES len={len(vals)} in {py_path.name}",
                    )
                    self.assertEqual(
                        vals,
                        rust_172[: len(vals)],
                        f"TYPED_VOCAB_NAMES mismatch vs Rust canonical 172 in {py_path.name}",
                    )
                    checked.add(py_path.name)
        required = {
            "typed_inference.py",
            "torch_inference.py",
            "eval_cloud_torch.py",
            "eval_m3_matched_baselines_cloud.py",
            "eval_m3_sealed_and_paired_cloud.py",
        }
        self.assertFalse(required - checked, f"Missing vocabulary tables: {required - checked}")
