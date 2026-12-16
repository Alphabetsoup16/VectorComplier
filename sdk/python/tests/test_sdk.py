"""Integration & unit tests for the thin `vectorcompiler` Python SDK."""

from __future__ import annotations

import unittest

from vectorcompiler import ManifoldClient, MaskOracle, apply_mask_to_logits


class VectorCompilerSdkTest(unittest.TestCase):
    def test_mcp_synth_optimize_prove_decompile_and_schema(self) -> None:
        with ManifoldClient() as mc:
            tools = {t["name"] for t in mc.list_tools()}
            self.assertEqual(len(tools), 9)
            schema = mc.vcir_json_schema()
            self.assertEqual(schema["title"], "Program IR v2")

            synth = mc.synth("1,2->3; 40,2->42", decompile="rust")
            self.assertTrue(synth["ok"])
            self.assertEqual(synth["cases_passed"], synth["cases_total"])

            opt = mc.optimize(synth["module"])
            self.assertTrue(opt["ok"])

            proof = mc.prove_equiv(synth["module"], opt["module"])
            self.assertTrue(proof["equivalent"])

            dec = mc.decompile(opt["module"], lang="python")
            self.assertTrue(dec["ok"])
            self.assertIn("def ", dec["code"])

            run_res = mc.run([40, 2], ir=opt["module"], trace=True)
            self.assertEqual(run_res["result_i32"], 42)
            self.assertTrue(run_res["trace"])

            # Compact token-stream JSON Schema + prefix_names decode + typed i64 execution
            rf = mc.compact_token_schema(
                mode="typed_wasm",
                param_types=["i64", "i64"],
                result_type="i64",
                max_control_depth=0,
            )
            self.assertEqual(rf["type"], "json_schema")
            mod64 = mc.decode_compact_tokens(
                ["local_get_0", "local_get_1", "i64_add", "return"],
                mode="typed_wasm",
                param_types=["i64", "i64"],
                result_type="i64",
                max_control_depth=0,
            )
            res64 = mc.run(
                ir=mod64,
                typed_args=[
                    {"type": "i64", "value": 1_000_000_000_000},
                    {"type": "i64", "value": -42},
                ],
            )
            self.assertEqual(res64["result_scalar"]["type"], "i64")
            self.assertEqual(res64["result_scalar"]["value"], 999_999_999_958)

            lr = mc.latent_refine("1,2->3; 40,2->42; -5,5->0", pop_size=24, max_iters=10)
            self.assertTrue(lr["ok"])
            self.assertEqual(len(lr["z_best"]), 256)

    def test_mask_oracle_typed_wasm_and_logit_helper(self) -> None:
        with MaskOracle(mode="typed_wasm", num_params=2, max_body_tokens=16) as oracle:
            q0 = oracle.query([])
            self.assertFalse(q0["finished"])
            self.assertGreater(len(q0["valid_token_ids"]), 0)

            logits = [0.0] * len(q0["mask"])
            masked = apply_mask_to_logits(logits, q0["mask"], fill_value=-1e9)
            self.assertTrue(any(v == 0.0 for v in masked))
            self.assertTrue(any(v < -1e8 for v in masked))

            prefix: list[int] = []
            while True:
                q = oracle.query(prefix)
                if q["finished"]:
                    self.assertIsNotNone(q["module"])
                    break
                prefix.append(int(q["valid_token_ids"][0]))


if __name__ == "__main__":
    unittest.main()
