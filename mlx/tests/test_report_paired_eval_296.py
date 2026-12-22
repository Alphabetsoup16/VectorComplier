"""Unit tests for `mlx/tools/report_paired_eval_296.py`."""

from __future__ import annotations

import json
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
TOOL_PATH = ROOT / "mlx" / "tools" / "report_paired_eval_296.py"
if str(TOOL_PATH.parent) not in sys.path:
    sys.path.insert(0, str(TOOL_PATH.parent))

from report_paired_eval_296 import (  # noqa: E402
    NON_ALGOBENCH_FAMILY,
    UNAVAILABLE,
    build_paired_report,
    exact_mcnemar_p,
)


class ReportPairedEval296Test(unittest.TestCase):
    def _write_fixture_suite(self, directory: Path) -> Path:
        suite = {
            "schema_version": 1,
            "tasks": [
                {"id": "t_loop_1", "family": "iter_loops_classic"},
                {"id": "t_multi_1", "family": "multi_loop_long"},
                {"id": "t_dag_1", "family": "compositional_dag"},
            ],
        }
        p = directory / "suite.json"
        p.write_text(json.dumps(suite), encoding="utf-8")
        return p

    def test_exact_mcnemar_p(self) -> None:
        self.assertEqual(exact_mcnemar_p(0, 0), 1.0)
        self.assertEqual(exact_mcnemar_p(3, 3), 1.0)
        # 6 vs 0 -> 2 * (1 / 64) = 0.03125
        self.assertAlmostEqual(exact_mcnemar_p(6, 0), 0.03125, places=8)
        self.assertAlmostEqual(exact_mcnemar_p(0, 6), 0.03125, places=8)
        # 1 vs 0 -> min(1.0, 2 * 0.5) = 1.0
        self.assertEqual(exact_mcnemar_p(1, 0), 1.0)
        with self.assertRaises(ValueError):
            exact_mcnemar_p(-1, 2)

    def test_fixture_paired_counts_union_and_unavailable(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            d = Path(td)
            suite_p = self._write_fixture_suite(d)
            r_a = d / "v8_a_results.json"
            r_b = d / "v8_b_results.json"
            r_skip = d / "v8_profile_only.json"
            r_a.write_text(
                json.dumps(
                    {
                        "backbone": "model_a",
                        "eval_296": {"flex_skipped": True, "greedy_solved": 3},
                        "m2_sealed_600_cohort_1_prompt_only": {"skipped": True},
                        "task_outcomes": {
                            "eval_296_greedy": {
                                "t_loop_1": 1,
                                "t_multi_1": True,
                                "t_dag_1": 0,
                                "t_ext_1": 1,
                            }
                        },
                    }
                ),
                encoding="utf-8",
            )
            r_b.write_text(
                json.dumps(
                    {
                        "backbone": "model_b",
                        "eval_296": {"flex_skipped": False, "flex_bo8_solved": 4},
                        "real_world_bench_v1": {"solved": 2, "tasks": 4},
                        "task_outcomes": {
                            "eval_296_greedy": {
                                "t_loop_1": 1,
                                "t_multi_1": False,
                                "t_dag_1": 1,
                                "t_ext_1": 0,
                            }
                        },
                    }
                ),
                encoding="utf-8",
            )
            r_skip.write_text(json.dumps({"parity_passed": True}), encoding="utf-8")

            report = build_paired_report([r_b, r_a, r_skip], suite_p, expected_count=4)
            self.assertEqual(
                report["skipped_files_without_eval_296_greedy"], ["v8_profile_only.json"]
            )
            self.assertEqual(report["union"]["solved"], 4)
            self.assertIn(NON_ALGOBENCH_FAMILY, report["families"])
            self.assertEqual(report["family_totals"][NON_ALGOBENCH_FAMILY], 1)

            meta_a = report["runs"][0]["meta"]
            self.assertEqual(meta_a["eval_296_flex_bo8"], UNAVAILABLE)
            self.assertEqual(meta_a["m2_c1_strict"], UNAVAILABLE)
            self.assertEqual(meta_a["real_world_bench_solved"], UNAVAILABLE)

            meta_b = report["runs"][1]["meta"]
            self.assertEqual(meta_b["eval_296_flex_bo8"], 4)
            self.assertEqual(meta_b["real_world_bench_solved"], 2)

            pw = report["pairwise"][0]
            self.assertEqual(pw["both"], 1)
            self.assertEqual(pw["only_a"], 2)
            self.assertEqual(pw["only_b"], 1)
            self.assertEqual(pw["neither"], 0)
            self.assertAlmostEqual(pw["exact_mcnemar_p"], 1.0, places=6)

    def test_mismatched_ids_and_non_binary_values_raise(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            d = Path(td)
            suite_p = self._write_fixture_suite(d)
            r_a = d / "v8_a.json"
            r_b = d / "v8_b.json"
            r_a.write_text(
                json.dumps({"task_outcomes": {"eval_296_greedy": {"t_loop_1": 1, "t_multi_1": 0}}}),
                encoding="utf-8",
            )
            r_b.write_text(
                json.dumps({"task_outcomes": {"eval_296_greedy": {"t_loop_1": 1, "t_other": 0}}}),
                encoding="utf-8",
            )
            with self.assertRaisesRegex(ValueError, "Task ID mismatch"):
                build_paired_report([r_a, r_b], suite_p, expected_count=2)

            r_bad = d / "v8_bad.json"
            r_bad.write_text(
                json.dumps({"task_outcomes": {"eval_296_greedy": {"t_loop_1": 2, "t_multi_1": 0}}}),
                encoding="utf-8",
            )
            with self.assertRaisesRegex(ValueError, "Non-binary outcome"):
                build_paired_report([r_a, r_bad], suite_p, expected_count=2)

            r_float = d / "v8_float.json"
            r_float.write_text(
                json.dumps(
                    {"task_outcomes": {"eval_296_greedy": {"t_loop_1": 1.0, "t_multi_1": 0}}}
                ),
                encoding="utf-8",
            )
            with self.assertRaisesRegex(ValueError, "Non-binary outcome"):
                build_paired_report([r_a, r_float], suite_p, expected_count=2)

    def test_real_repo_default_cli_invocation(self) -> None:
        proc = subprocess.run(
            [sys.executable, str(TOOL_PATH), "--json"],
            cwd=str(ROOT),
            check=True,
            capture_output=True,
            text=True,
        )
        data = json.loads(proc.stdout)
        self.assertEqual(data["task_count"], 296)
        self.assertGreaterEqual(len(data["runs"]), 2)
        self.assertIn("iter_loops_classic", data["families"])
        self.assertIn("multi_loop_long", data["families"])
        self.assertIn("compositional_dag", data["families"])
        self.assertIn(NON_ALGOBENCH_FAMILY, data["families"])
        self.assertEqual(sum(data["family_totals"].values()), 296)
        # Ensure determinism across two runs
        proc2 = subprocess.run(
            [sys.executable, str(TOOL_PATH), "--json"],
            cwd=str(ROOT),
            check=True,
            capture_output=True,
            text=True,
        )
        self.assertEqual(proc.stdout, proc2.stdout)


if __name__ == "__main__":
    unittest.main()
