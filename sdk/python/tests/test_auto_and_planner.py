"""Tests for `AutoExecutableModel`, `eval-suite` CLI, and `AutonomousWavefrontPlanner`."""

from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path

from vectorcompiler import (
    MODEL_ALIASES,
    AutoExecutableModel,
    AutonomousWavefrontPlanner,
    ExecutableOutput,
    ManifoldClient,
)
from vectorcompiler.cli import main as cli_main


class AutoAndPlannerTest(unittest.TestCase):
    def test_model_aliases_and_wasm_export(self) -> None:
        self.assertIn("manifold-exec-4b", MODEL_ALIASES)
        self.assertIn("manifold-exec-gemma4-12b", MODEL_ALIASES)
        with AutoExecutableModel.from_pretrained("manifold-exec-4b") as model:
            self.assertEqual(model.model_id, "manifold-exec-4b")
            out = model.run(
                "Compute i32 a * b + c",
                io="2,3,5->11; 7,4,1->29; 10,10,3->103; -3,5,2->-13; 0,9,4->4",
                param_types=["i32", "i32", "i32"],
                result_type="i32",
                args=[317, 241, 19],
                verify=True,
                effort="balanced",
            )
            self.assertIsInstance(out, ExecutableOutput)
            self.assertEqual(out.answer, 76416)
            self.assertTrue(out.z3_verified)
            self.assertEqual(out.code_tokens_emitted, 0)
            self.assertTrue(out.wasm_bytes.startswith(b"\x00asm\x01\x00\x00\x00"))
            self.assertEqual(
                out.wasmtime_command(317, 241, 19, wasm_path="k.wasm"),
                "wasmtime --invoke run k.wasm 317 241 19",
            )
            with tempfile.TemporaryDirectory() as td:
                dest = Path(td) / "kernel.wasm"
                saved = out.save_wasm(dest)
                self.assertTrue(saved.is_file())
                self.assertEqual(saved.read_bytes(), out.wasm_bytes)
            rust_src = out.decompile(lang="rust")
            self.assertIn("fn run", rust_src)

    def test_eval_suite_cli(self) -> None:
        repo_root = Path(__file__).resolve().parents[3]
        res_file = repo_root / "benchmarks" / "results" / "flagship_qwen3_4b_exec_bf16_results.json"
        if not res_file.is_file():
            self.skipTest("qwen3_4b result JSON not present")
        rc = cli_main(["eval-suite", str(res_file), "--json"])
        self.assertEqual(rc, 0)

    def test_autonomous_wavefront_planner(self) -> None:
        with ManifoldClient() as mc:
            planner = AutonomousWavefrontPlanner(mc)
            r1 = planner.plan_and_verify(
                "Evaluate quadratic polynomial x^2 + 2*x + 1 via helper stages.",
                e2e_cases=[[[0], 1], [[4], 25], [[-3], 4]],
            )
            self.assertEqual(r1.pattern, "polynomial_pipeline")
            self.assertTrue(r1.ok)
            self.assertEqual(len(r1.wavefront_levels), 2)

            r2 = planner.plan_and_verify(
                "Compute nested triangle double sum of ((i+j)^2 + i*j) for 0 <= j <= i < n.",
                e2e_cases=[[[0], 0], [[3], 41], [[5], 375]],
            )
            self.assertEqual(r2.pattern, "nested_triangular_sum")
            self.assertTrue(r2.ok)
            self.assertEqual(len(r2.wavefront_levels), 3)

            out_json = json.dumps(r2.verification)
            self.assertIn('"ok": true', out_json.lower())
