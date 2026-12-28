"""Tests for `AutoExecutableModel`, `eval-suite` CLI, and `AutonomousWavefrontPlanner`."""

from __future__ import annotations

import contextlib
import io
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
    RuntimeProvenance,
    VerificationVerdict,
)
from vectorcompiler.cli import main as cli_main


class AutoAndPlannerTest(unittest.TestCase):
    def test_model_aliases_and_wasm_export(self) -> None:
        self.assertIn("manifold-exec-4b", MODEL_ALIASES)
        self.assertIn("manifold-exec-4b-v5", MODEL_ALIASES)
        self.assertIn("manifold-exec-qwen3-8b", MODEL_ALIASES)
        self.assertIn("manifold-exec-14b", MODEL_ALIASES)
        self.assertIn("manifold-exec-14b-v5", MODEL_ALIASES)
        self.assertIn("manifold-exec-gemma4-12b", MODEL_ALIASES)
        self.assertEqual(
            MODEL_ALIASES["manifold-exec-4b-v5"]["head_file"],
            "qwen3_4b_exec_v5_ir172.safetensors",
        )
        self.assertEqual(MODEL_ALIASES["manifold-exec-4b-v5"]["vocab_size"], 172)
        self.assertEqual(MODEL_ALIASES["manifold-exec-4b-v5"]["ir_vocab_version"], "v5")
        self.assertEqual(
            MODEL_ALIASES["manifold-exec-14b-v5"]["head_file"],
            "qwen3_14b_exec_v5_ir172.safetensors",
        )
        self.assertEqual(MODEL_ALIASES["manifold-exec-14b-v5"]["vocab_size"], 172)
        self.assertEqual(MODEL_ALIASES["manifold-exec-14b-v5"]["ir_vocab_version"], "v5")
        import vectorcompiler as vc

        for sym in (
            "build_frozen_group_splits",
            "evaluate_p2_decision_gate",
            "generate_general_local_edits",
            "run_general_trace_repair",
            "run_reuse_over_time_benchmark",
        ):
            self.assertTrue(callable(getattr(vc, sym)), f"missing export: {sym}")
        self.assertEqual(
            MODEL_ALIASES["manifold-exec-4b"]["head_file"], "qwen3_4b_exec_ir160.safetensors"
        )
        self.assertEqual(
            MODEL_ALIASES["manifold-exec-4b"]["gate_file"],
            "qwen3_4b_h18_single_pass_gate.safetensors",
        )
        self.assertEqual(MODEL_ALIASES["manifold-exec-4b"]["layer_split"], 18)
        self.assertEqual(
            MODEL_ALIASES["manifold-exec-14b"]["gate_file"],
            "qwen3_14b_h20_single_pass_gate.safetensors",
        )
        self.assertEqual(
            MODEL_ALIASES["manifold-exec-14b"]["interface_extractor_file"],
            "qwen3_14b_h20_interface_extractor.safetensors",
        )
        self.assertEqual(
            MODEL_ALIASES["manifold-exec-14b"]["drafter_file"],
            "qwen3_14b_h20_ir160_drafter.safetensors",
        )
        self.assertEqual(
            MODEL_ALIASES["manifold-exec-14b"]["projector_file"],
            "qwen3_14b_h20_vocab_result_projector.safetensors",
        )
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
                budget_ms=30000,
            )
            self.assertIsInstance(out, ExecutableOutput)
            self.assertEqual(out.answer, 76416)
            # Without an independent reference_ir/safety_contract, self-check never claims proof.
            self.assertIsInstance(out.verdict, VerificationVerdict)
            assert out.verdict is not None
            self.assertTrue(out.verdict.structural_valid)
            self.assertTrue(out.verdict.test_agreement)
            self.assertTrue(out.verdict.self_check_ok)
            self.assertFalse(out.verdict.contract_proven)
            self.assertFalse(out.z3_verified)
            self.assertEqual(out.verdict.tier, "verified_cases_bounded")
            self.assertEqual(out.verdict.solver_outcome, "self_check_only")

            # Child-reported provenance must truthfully distinguish Rust MCP from neural head.
            self.assertIsInstance(out.provenance, RuntimeProvenance)
            assert out.provenance is not None
            self.assertEqual(out.provenance.requested_model_id, "manifold-exec-4b")
            self.assertEqual(out.provenance.requested_head_file, "qwen3_4b_exec_ir160.safetensors")
            self.assertEqual(out.provenance.execution_backend, "rust_manifold_mcp")
            self.assertFalse(out.provenance.child_llm_head_loaded)
            self.assertIsNone(out.provenance.child_loaded_head_file)
            self.assertIsNone(out.provenance.child_loaded_head_revision)
            self.assertIsNone(out.provenance.child_loaded_head_sha256)
            self.assertFalse(out.provenance.requested_head_matches_child)
            self.assertTrue(out.provenance.child_server_version)

            # Requesting require_neural_head=True must fail closed with pinned coordinates.
            with self.assertRaises(RuntimeError) as ctx:
                AutoExecutableModel.from_pretrained(
                    "manifold-exec-14b-v5", require_neural_head=True
                )
            msg = str(ctx.exception)
            self.assertIn("qwen3_14b_exec_v5_ir172.safetensors", msg)
            self.assertIn("f3c662e9e21c157257a9d88f5ee5a39336a7295e", msg)

            # Supplying an independent reference_ir earns `formally_proven_z3`.
            ref_ir = {
                "program_ir_version": 2,
                "export_name": "run",
                "func": {
                    "sig": {"params": ["i32", "i32", "i32"], "results": ["i32"]},
                    "locals": [],
                    "body": [
                        {"op": "local_get", "index": 0},
                        {"op": "local_get", "index": 1},
                        {"op": "i32_mul"},
                        {"op": "local_get", "index": 2},
                        {"op": "i32_add"},
                        {"op": "return"},
                    ],
                },
            }
            proven = model.run(ir=out.ir, reference_ir=ref_ir, args=[317, 241, 19], verify=True)
            assert proven.verdict is not None
            self.assertTrue(proven.verdict.contract_proven)
            self.assertTrue(proven.z3_verified)
            self.assertEqual(proven.verdict.tier, "formally_proven_z3")
            self.assertEqual(proven.verdict.solver_outcome, "proven")

            # A wrong-but-valid IR must NEVER earn contract_proven/z3_verified.
            wrong_ir = {
                "program_ir_version": 2,
                "export_name": "run",
                "func": {
                    "sig": {"params": ["i32", "i32", "i32"], "results": ["i32"]},
                    "locals": [],
                    "body": [
                        {"op": "local_get", "index": 0},
                        {"op": "local_get", "index": 1},
                        {"op": "i32_add"},
                        {"op": "local_get", "index": 2},
                        {"op": "i32_add"},
                        {"op": "return"},
                    ],
                },
            }
            wrong_self = model.run(ir=wrong_ir, args=[317, 241, 19], verify=True)
            assert wrong_self.verdict is not None
            self.assertFalse(wrong_self.verdict.contract_proven)
            self.assertFalse(wrong_self.z3_verified)
            self.assertEqual(wrong_self.verdict.tier, "valid_wasm_unverified_zero_shot")
            wrong_ref = model.run(ir=wrong_ir, reference_ir=ref_ir, verify=True)
            assert wrong_ref.verdict is not None
            self.assertFalse(wrong_ref.verdict.contract_proven)
            self.assertFalse(wrong_ref.z3_verified)
            self.assertEqual(wrong_ref.verdict.tier, "failed")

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
        results = Path(__file__).resolve().parents[3] / "benchmarks" / "results"
        flagship = results / "flagship_qwen3_4b_exec_bf16_results.json"
        if not flagship.is_file():
            self.skipTest("bundled benchmark results not present")
        with contextlib.redirect_stdout(io.StringIO()) as stdout:
            self.assertEqual(cli_main(["eval-suite", str(flagship), "--json"]), 0)
        summary = json.loads(stdout.getvalue())
        source = json.loads(flagship.read_text(encoding="utf-8"))
        self.assertEqual(summary["greedy_256"], source["totals_256"]["greedy"])
        head = source["native_wasm_head"]
        self.assertEqual(
            summary["ext_40"],
            {
                "greedy": head["external_transfer_40"]["solved"],
                "flex": head["flex_best_of_k"]["external_transfer_40"]["solved"],
                "turn2": head["turn2_flex_repair"]["external_transfer_40"]["solved"],
            },
        )
        self.assertEqual(summary["code_tokens_emitted"], 0)

        for filename in (
            "m3_sealed_and_paired_qwen3_4b_results.json",
            "m3_matched_baselines_qwen3_4b_results.json",
        ):
            with self.subTest(file=filename), contextlib.redirect_stdout(io.StringIO()) as stdout:
                self.assertEqual(cli_main(["eval-suite", str(results / filename), "--json"]), 0)
                summary = json.loads(stdout.getvalue())
                source = json.loads((results / filename).read_text(encoding="utf-8"))
                arms = source["executable_bench_136_paired_1shot_greedy"]
                self.assertEqual(summary["arms"].keys(), arms.keys())
                for name, row in summary["arms"].items():
                    self.assertEqual(row, {key: arms[name][key] for key in row})
                self.assertGreater(summary["arms"]["raw_python"]["mean_text_tokens"], 0)
                self.assertNotIn("code_tokens_emitted", summary)

    def test_eval_suite_rejects_unknown_or_invalid_json(self) -> None:
        with tempfile.TemporaryDirectory() as tmpd:
            result = Path(tmpd) / "unknown.json"
            for content in (
                "{}",
                "[]",
                "{",
                '{"schema_version":1,"totals_256":{},"native_wasm_head":{}}',
            ):
                with (
                    self.subTest(content=content),
                    contextlib.redirect_stdout(io.StringIO()) as stdout,
                    contextlib.redirect_stderr(io.StringIO()) as stderr,
                ):
                    result.write_text(content, encoding="utf-8")
                    self.assertEqual(cli_main(["eval-suite", str(result), "--json"]), 1)
                    self.assertEqual(stdout.getvalue(), "")
                    self.assertIn("cannot summarize unknown.json", stderr.getvalue())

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
