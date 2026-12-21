"""Unit & integration tests for `dag_outliner.py` (Move 1)."""

from __future__ import annotations

import tempfile
import unittest
from pathlib import Path
from typing import Any

import numpy as np
from vectorcompiler.client import ManifoldClient
from vectorcompiler.dag_outliner import (
    DAG_OUTLINER_ARCH,
    DAG_TOPOLOGIES,
    CompositionalDagExecutor,
    LearnedWavefrontOutliner,
    StageSpec,
)


class DagOutlinerTest(unittest.TestCase):
    def test_fit_save_load_and_predict(self) -> None:
        rng = np.random.default_rng(7)
        d_model = 16
        # Class 0 (flat): negative mean; Class 2 (diamond_2_to_1): positive mean
        x_flat = rng.normal(-1.0, 0.2, size=(20, 2 * d_model)).astype(np.float32)
        x_dag = rng.normal(1.0, 0.2, size=(20, 2 * d_model)).astype(np.float32)
        x = np.concatenate([x_flat, x_dag], axis=0)
        x = x / np.linalg.norm(x, axis=1, keepdims=True)
        yd = np.array([0.0] * 20 + [1.0] * 20, dtype=np.float32)
        yt = np.array([0] * 20 + [2] * 20, dtype=np.int64)
        ys = np.array([1.0] * 20 + [3.0] * 20, dtype=np.float32)

        model = LearnedWavefrontOutliner.fit(
            x, yd, yt, ys, d_model=d_model, layer_split=20, hidden_dim=32, steps=200, lr=0.05
        )
        self.assertGreater(model.param_count(), 0)
        self.assertEqual(len(DAG_TOPOLOGIES), 8)

        with tempfile.TemporaryDirectory() as tmpd:
            ckpt = Path(tmpd) / "outliner.safetensors"
            model.save(ckpt, dtype="float32")
            loaded = LearnedWavefrontOutliner.load(ckpt)
            self.assertEqual(loaded.layer_split, 20)
            self.assertEqual(loaded.d_model, d_model)

        h_flat = np.full((4, d_model), -1.0, dtype=np.float32)
        h_dag = np.full((4, d_model), 1.0, dtype=np.float32)
        p_flat = loaded.predict(h_flat)
        p_dag = loaded.predict(h_dag)
        self.assertFalse(p_flat.should_decompose)
        self.assertEqual(p_flat.topology, "flat")
        self.assertTrue(p_dag.should_decompose)
        self.assertEqual(p_dag.topology, "diamond_2_to_1")
        self.assertEqual(DAG_OUTLINER_ARCH, "vc_dag_outliner_v1")

    def test_compositional_executor_with_live_wasmtime(self) -> None:
        d_model = 8
        rng = np.random.default_rng(1)
        x = np.full((8, 2 * d_model), 1.0, dtype=np.float32)
        x /= np.linalg.norm(x, axis=1, keepdims=True)
        model = LearnedWavefrontOutliner.fit(
            x,
            np.ones(8, dtype=np.float32),
            np.full(8, 1, dtype=np.int64),
            np.full(8, 2.0, dtype=np.float32),
            d_model=d_model,
            hidden_dim=16,
            steps=120,
            lr=0.08,
            seed=int(rng.integers(0, 1000)),
        )

        def _stage_synth(sp: StageSpec, _helpers: list[dict[str, Any]]) -> dict[str, Any]:
            if sp.name == "stage_a":
                body = [
                    {"op": "local_get", "index": 0},
                    {"op": "i32_const", "value": 2},
                    {"op": "i32_mul"},
                    {"op": "return"},
                ]
            else:
                body = [
                    {"op": "local_get", "index": 0},
                    {"op": "local_get", "index": 1},
                    {"op": "call_local", "index": 0},
                    {"op": "local_get", "index": 1},
                    {"op": "i32_add"},
                    {"op": "return"},
                ]
            return {
                "program_ir_version": 2,
                "export_name": sp.name,
                "func": {
                    "sig": {"params": list(sp.params), "results": [sp.result]},
                    "locals": list(sp.locals),
                    "body": body,
                },
            }

        with ManifoldClient() as mc:
            exe = CompositionalDagExecutor(model, mc, threshold=0.5)
            res = exe.execute(
                "double x then add y",
                np.full((3, d_model), 1.0, dtype=np.float32),
                param_types=("i32", "i32"),
                stage_synth_fn=_stage_synth,
                flat_synth_fn=lambda: None,
                e2e_cases=[[[3, 5], 11], [[10, 4], 24]],
            )
            self.assertTrue(res.ok, res.reason)
            self.assertTrue(res.used_decomposition)
            self.assertFalse(res.fallback_to_flat)
            self.assertTrue(res.e2e_verified)
            self.assertEqual(res.stage_count, 2)
            self.assertGreater(res.wasm_bytes, 0)

            # Without e2e cases + require_behavioral_verify=True, must NOT discard working flat IR
            sentinel_flat = {"program_ir_version": 2, "export_name": "run", "func": {}}
            res_fb = exe.execute(
                "double x then add y",
                np.full((3, d_model), 1.0, dtype=np.float32),
                param_types=("i32", "i32"),
                stage_synth_fn=_stage_synth,
                flat_synth_fn=lambda: sentinel_flat,
                require_behavioral_verify=True,
            )
            self.assertTrue(res_fb.ok)
            self.assertFalse(res_fb.used_decomposition)
            self.assertTrue(res_fb.fallback_to_flat)
            self.assertFalse(res_fb.e2e_verified)
            self.assertEqual(res_fb.reason, "dag_link_only_no_e2e_cases")
            self.assertIs(res_fb.ir_module, sentinel_flat)

            # Typed cases must verify identically via end_to_end_typed_cases
            res_typed = exe.execute(
                "double x then add y",
                np.full((3, d_model), 1.0, dtype=np.float32),
                param_types=("i32", "i32"),
                stage_synth_fn=_stage_synth,
                flat_synth_fn=lambda: None,
                e2e_typed_cases=[
                    {
                        "args": [{"type": "i32", "value": 3}, {"type": "i32", "value": 5}],
                        "expect": {"type": "i32", "value": 11},
                    }
                ],
                require_behavioral_verify=True,
            )
            self.assertTrue(res_typed.ok, res_typed.reason)
            self.assertTrue(res_typed.used_decomposition)
            self.assertTrue(res_typed.e2e_verified)


if __name__ == "__main__":
    unittest.main()
