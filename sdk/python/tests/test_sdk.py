"""Integration & unit tests for the thin `vectorcompiler` Python SDK."""

from __future__ import annotations

import base64
import hashlib
import io
import json
import os
import struct
import tarfile
import tempfile
import unittest
from pathlib import Path
from unittest import mock

from vectorcompiler import (
    LatentSession,
    ManifoldClient,
    ManifoldError,
    MaskOracle,
    apply_mask_to_logits,
    encode_f16_b64,
    encode_slice_memory,
    ensure_manifold_binary,
    ensure_model_asset,
)


def _write_synthetic_direct_decoder(path: Path, d_in: int = 64) -> None:
    d, n_heads, d_ff, vocab, max_seq, max_enc, max_sigs = 32, 4, 64, 97, 12, 8, 8
    lm_bias = [-20.0] * vocab
    lm_bias[62] = 10.0  # local_get_0
    lm_bias[2] = 5.0  # return
    sig_bias = [-5.0] * max_sigs
    sig_bias[0] = 5.0

    tensors: list[tuple[str, list[int], list[float]]] = [
        ("ln_in.weight", [d_in], [1.0] * d_in),
        ("ln_in.bias", [d_in], [0.0] * d_in),
        ("in_proj.weight", [d, d_in], [0.01] * (d * d_in)),
        ("in_proj.bias", [d], [0.0] * d),
        ("enc_pos_emb", [max_enc, d], [0.0] * (max_enc * d)),
        ("kv_ln.weight", [d], [1.0] * d),
        ("kv_ln.bias", [d], [0.0] * d),
        ("sig_head.weight", [max_sigs, d], [0.0] * (max_sigs * d)),
        ("sig_head.bias", [max_sigs], sig_bias),
        ("tok_emb.weight", [vocab, d], [0.01] * (vocab * d)),
        ("dec_pos_emb.weight", [max_seq + 1, d], [0.0] * ((max_seq + 1) * d)),
        ("sig_emb.weight", [max_sigs, d], [0.0] * (max_sigs * d)),
        ("blocks.0.ln1.weight", [d], [1.0] * d),
        ("blocks.0.ln1.bias", [d], [0.0] * d),
        ("blocks.0.self_qkv.weight", [3 * d, d], [0.01] * (3 * d * d)),
        ("blocks.0.self_qkv.bias", [3 * d], [0.0] * (3 * d)),
        ("blocks.0.self_out.weight", [d, d], [0.01] * (d * d)),
        ("blocks.0.self_out.bias", [d], [0.0] * d),
        ("blocks.0.ln_cross.weight", [d], [1.0] * d),
        ("blocks.0.ln_cross.bias", [d], [0.0] * d),
        ("blocks.0.cross_q.weight", [d, d], [0.01] * (d * d)),
        ("blocks.0.cross_q.bias", [d], [0.0] * d),
        ("blocks.0.cross_kv.weight", [2 * d, d], [0.01] * (2 * d * d)),
        ("blocks.0.cross_kv.bias", [2 * d], [0.0] * (2 * d)),
        ("blocks.0.cross_out.weight", [d, d], [0.01] * (d * d)),
        ("blocks.0.cross_out.bias", [d], [0.0] * d),
        ("blocks.0.ln2.weight", [d], [1.0] * d),
        ("blocks.0.ln2.bias", [d], [0.0] * d),
        ("blocks.0.fc1.weight", [d_ff, d], [0.01] * (d_ff * d)),
        ("blocks.0.fc1.bias", [d_ff], [0.0] * d_ff),
        ("blocks.0.fc2.weight", [d, d_ff], [0.01] * (d * d_ff)),
        ("blocks.0.fc2.bias", [d], [0.0] * d),
        ("ln_f.weight", [d], [1.0] * d),
        ("ln_f.bias", [d], [0.0] * d),
        ("lm_head.weight", [vocab, d], [0.0] * (vocab * d)),
        ("lm_head.bias", [vocab], lm_bias),
    ]
    hdr: dict[str, object] = {
        "__metadata__": {
            "arch": "direct_latent_decoder_v1",
            "d_in": str(d_in),
            "d_model": str(d),
            "n_layers": "1",
            "n_heads": str(n_heads),
            "d_ff": str(d_ff),
            "vocab_size": str(vocab),
            "max_seq_len": str(max_seq),
            "max_enc_len": str(max_enc),
            "max_sigs": str(max_sigs),
        }
    }
    data = bytearray()
    for name, shape, vals in tensors:
        start = len(data)
        data.extend(struct.pack(f"<{len(vals)}f", *vals))
        end = len(data)
        hdr[name] = {"dtype": "F32", "shape": shape, "data_offsets": [start, end]}
    hdr_bytes = json.dumps(hdr).encode("utf-8")
    while len(hdr_bytes) % 8 != 0:
        hdr_bytes += b" "
    path.write_bytes(struct.pack("<Q", len(hdr_bytes)) + hdr_bytes + bytes(data))


class VectorCompilerSdkTest(unittest.TestCase):
    def test_mcp_synthesis_refreshes_typed_decoder_provenance(self) -> None:
        models = Path(__file__).resolve().parents[3] / "models"
        default = models / "typed_decoder_v2.safetensors"
        compositional = models / "typed_decoder_v3.safetensors"
        func = {
            "sig": {"params": ["i64"], "results": ["i64"]},
            "locals": [],
            "body": [{"op": "local_get", "index": 0}, {"op": "return"}],
        }
        identity = {"program_ir_version": 2, "export_name": "run", "func": func}
        cases = [
            {"args": [{"type": "i64", "value": n}], "expect": {"type": "i64", "value": n}}
            for n in (2**40, -7)
        ]
        with (
            mock.patch.dict(os.environ, {"MANIFOLD_TYPED_COMP_WEIGHTS": str(compositional)}),
            ManifoldClient(typed_weights=default) as mc,
        ):
            server = mc.server_info["serverInfo"]
            self.assertFalse(server["provenance"]["typed_weights_loaded"])
            self.assertFalse(server["provenance"]["typed_comp_weights_loaded"])

            module = {
                **identity,
                "func": {
                    **func,
                    "body": [func["body"][0], {"op": "call_local", "index": 0}, func["body"][1]],
                },
                "helpers": [func],
            }
            result = mc.synth(typed_cases=cases, candidate_ir=module, helpers=[func], effort="fast")
            self.assertTrue(result["ok"])
            comp_prov = server["provenance"]
            self.assertTrue(comp_prov["typed_comp_weights_loaded"])
            self.assertEqual(comp_prov["typed_comp_weights_file"], compositional.name)
            self.assertEqual(
                comp_prov["typed_comp_weights_sha256"],
                hashlib.sha256(compositional.read_bytes()).hexdigest(),
            )
            self.assertFalse(comp_prov["typed_weights_loaded"])
            self.assertIsNone(comp_prov["typed_weights_sha256"])

            result = mc.synth(typed_cases=cases, candidate_ir=identity, effort="fast")
            self.assertTrue(result["ok"])
            default_prov = server["provenance"]
            self.assertTrue(default_prov["typed_weights_loaded"])
            self.assertEqual(default_prov["typed_weights_file"], default.name)
            self.assertEqual(
                default_prov["typed_weights_sha256"],
                hashlib.sha256(default.read_bytes()).hexdigest(),
            )
            self.assertEqual(
                default_prov["typed_comp_weights_sha256"], comp_prov["typed_comp_weights_sha256"]
            )

    def test_mcp_synth_optimize_prove_decompile_and_schema(self) -> None:
        with ManifoldClient() as mc:
            tools = {t["name"] for t in mc.list_tools()}
            self.assertEqual(len(tools), 7)
            schema = mc.vcir_json_schema()
            self.assertEqual(schema["title"], "Program IR v2")

            synth = mc.synth("1,2->3; 40,2->42", decompile="rust")
            self.assertTrue(synth["ok"])
            self.assertEqual(synth["cases_passed"], synth["cases_total"])

            opt = mc.superopt(ir=synth["module"], prove=False, decompile="expr")
            self.assertTrue(opt["ok"])

            proof = mc.verify(synth["module"], opt["module"])
            self.assertTrue(proof["ok"])
            self.assertTrue(proof["equivalent"])

            dec = mc.decompile(opt["module"], lang="python")
            self.assertTrue(dec["ok"])
            self.assertIn("def ", dec["code"])

            shorthand_synth = mc.synth(
                "1,2->3; 40,2->42",
                candidate_tokens="arg0 arg1 add ret",
                compact=True,
            )
            self.assertTrue(shorthand_synth["ok"])
            self.assertEqual(shorthand_synth["link_strategy"], "candidate_ir")

            shorthand_run = mc.run([40, 2], ir_tokens="arg0 arg1 add ret")
            self.assertEqual(shorthand_run["result_i32"], 42)

            with tempfile.TemporaryDirectory() as td:
                wasm_file = Path(td) / "add.wasm"
                sup = mc.superopt(ir_tokens="arg0 0 + arg1 add ret", output_wasm=str(wasm_file))
                self.assertTrue(sup["changed"])
                cert = mc.certify_wasm(wasm_file, out_dir=Path(td) / "cert")
                self.assertTrue(cert["ok"])
                self.assertEqual(cert["certify_summary"]["certified"], 1)

            run_res = mc.run([40, 2], ir=opt["module"], trace=True)
            self.assertEqual(run_res["result_i32"], 42)
            self.assertTrue(run_res["trace"])

            batch_res = mc.run(
                cases=[
                    {"args": [1, 2], "expect_i32": 3},
                    {"args": [40, 2], "expect_i32": 42},
                ],
                ir=opt["module"],
            )
            self.assertTrue(batch_res["ok"])
            self.assertEqual(batch_res["cases_passed"], 2)
            self.assertEqual(batch_res["cases_total"], 2)

            cand_synth = mc.synth(
                "0->13; 1->20; -3->-8; 10->83",
                candidate_ir={
                    "program_ir_version": 2,
                    "export_name": "run",
                    "func": {
                        "sig": {"params": ["i32"], "results": ["i32"]},
                        "locals": [],
                        "body": [
                            {"op": "local_get", "index": 0},
                            {"op": "i32_const", "value": 1},
                            {"op": "i32_mul"},
                            {"op": "i32_const", "value": 0},
                            {"op": "i32_add"},
                            {"op": "return"},
                        ],
                    },
                },
            )
            self.assertTrue(cand_synth["ok"])
            self.assertEqual(cand_synth["link_strategy"], "typed_repair")

            # Trace divergence diffing + CAS patch in SDK
            mul_ir = {
                "program_ir_version": 2,
                "export_name": "run",
                "func": {
                    "sig": {"params": ["i32", "i32"], "results": ["i32"]},
                    "locals": [],
                    "body": [
                        {"op": "local_get", "index": 0},
                        {"op": "local_get", "index": 1},
                        {"op": "i32_mul"},
                        {"op": "return"},
                    ],
                },
            }
            div_run = mc.run([6, 7], ir=mul_ir, predict_trace=[6, None, 13])
            self.assertEqual(div_run["first_divergence"]["step_index"], 2)
            self.assertEqual(div_run["first_divergence"]["actual_stack_top"], 42)
            patched = mc.superopt(
                ir=mul_ir,
                prove=False,
                patch={
                    "target": {"kind": "main"},
                    "offset": 2,
                    "expected": [{"op": "i32_mul"}],
                    "replacement": [{"op": "i32_add"}],
                },
            )
            self.assertTrue(patched["patch_applied"])
            self.assertEqual(mc.run([6, 7], ir=patched["module"])["result_i32"], 13)

            comp = mc.compose_dag(
                {
                    "export_name": "run",
                    "stages": [
                        {"name": "s0_inc", "io": "0->1; 5->6; -2->-1", "depends_on": []},
                        {
                            "name": "s1_double",
                            "io": "1->2; 6->12; -1->-2",
                            "depends_on": ["s0_inc"],
                        },
                    ],
                    "end_to_end_cases": [[[0], 2], [[5], 12], [[-2], -2]],
                },
                solver="z3",
            )
            self.assertTrue(comp["ok"])
            self.assertEqual(comp["e2e_passed"], comp["e2e_total"])
            self.assertFalse(comp["all_stages_z3_proven"])
            self.assertEqual(len(comp["module"]["helpers"]), 2)

            compact_synth = mc.synth("1,2->3; 40,2->42", compact=True, decompile="rust")
            self.assertTrue(compact_synth["ok"])
            self.assertIsNone(compact_synth["module"])
            self.assertEqual(len(compact_synth["ir_sha256"]), 64)

            compact_superopt = mc.superopt(ir=opt["module"], prove=True, compact=True)
            self.assertTrue(compact_superopt["ok"])
            self.assertIsNone(compact_superopt["module"])
            self.assertEqual(len(compact_superopt["ir_sha256"]), 64)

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

            lr = mc.synth(
                "1,2->3; 40,2->42; -5,5->0",
                init_z=[0.0] * 256,
                sigma=0.75,
                pop_size=24,
                max_iters=10,
            )
            self.assertTrue(lr["ok"])
            self.assertEqual(len(lr["z_best"]), 256)

            comp_res = mc.link_search(
                query="count set bits popcnt and compute integer square root isqrt",
                top_k=2,
                complementary=True,
            )
            self.assertTrue(comp_res["ok"])
            comp_names = {m["name"] for m in comp_res["matches"]}
            self.assertIn("popcnt", comp_names)
            self.assertIn("isqrt", comp_names)

            helper_sigs = [{"params": ["i32", "i32"], "results": ["i32"]}]
            with MaskOracle(
                mode="typed_wasm", num_params=2, max_body_tokens=8, helpers=helper_sigs
            ) as h_oracle:
                hq = h_oracle.query([])
                self.assertIn("call_local_0", hq["vocab_names"])
                self.assertNotIn("call_local_0", hq["valid_token_names"])
                vocab_map = {n: i for i, n in enumerate(hq["vocab_names"])}
                fin = h_oracle.query(
                    [
                        vocab_map["local_get_0"],
                        vocab_map["local_get_1"],
                        vocab_map["call_local_0"],
                        vocab_map["return"],
                    ]
                )
                self.assertTrue(fin["finished"])
                self.assertEqual(len(fin["module"]["helpers"]), 1)

            typed_i64_synth = mc.synth(
                typed_cases=[
                    {
                        "args": [
                            {"type": "i64", "value": 1_000_000_000_000},
                            {"type": "i64", "value": 7},
                        ],
                        "expect": {"type": "i64", "value": 1_000_000_000_007},
                    },
                    {
                        "args": [{"type": "i64", "value": -42}, {"type": "i64", "value": 42}],
                        "expect": {"type": "i64", "value": 0},
                    },
                ],
                compact=True,
            )
            self.assertTrue(typed_i64_synth["ok"])
            self.assertEqual(typed_i64_synth["cases_passed"], 2)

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

    def test_ensure_manifold_binary_verifies_sha256_offline(self) -> None:
        with tempfile.TemporaryDirectory() as tmpd:
            tmp = Path(tmpd)
            stage = tmp / "manifold-v1.2.0-test"
            stage.mkdir()
            fake_bin = stage / "manifold"
            fake_bin.write_bytes(b"#!/bin/sh\necho ok\n")
            tar_path = tmp / "archive.tar.gz"
            with tarfile.open(tar_path, "w:gz") as tf:
                tf.add(fake_bin, arcname="manifold-v1.2.0-test/manifold")
            tar_bytes = tar_path.read_bytes()
            good_sha = hashlib.sha256(tar_bytes).hexdigest()

            class _Resp:
                def __init__(self, data: bytes) -> None:
                    self._data = data

                def __enter__(self) -> _Resp:
                    return self

                def __exit__(self, *_a: object) -> None:
                    return None

                def read(self) -> bytes:
                    return self._data

            def fake_urlopen(url: str, timeout: int = 30) -> _Resp:
                if url.endswith(".sha256"):
                    return _Resp(f"{good_sha}  manifold.tar.gz\n".encode())
                return _Resp(tar_bytes)

            cache_dir = tmp / "cache"
            with (
                mock.patch("vectorcompiler.client._platform_target", return_value="test-target"),
                mock.patch(
                    "vectorcompiler.client.urllib.request.urlopen", side_effect=fake_urlopen
                ),
            ):
                installed = ensure_manifold_binary(
                    version="1.2.0",
                    cache_dir=cache_dir,
                    download=True,
                    force_download=True,
                )
            self.assertTrue(installed.is_file())
            self.assertEqual(installed.read_bytes(), b"#!/bin/sh\necho ok\n")
            self.assertTrue(os.access(installed, os.X_OK))

            # Fail closed on SHA-256 mismatch
            bad_sha = "0" * 64

            def bad_urlopen(url: str, timeout: int = 30) -> _Resp:
                if url.endswith(".sha256"):
                    return _Resp(f"{bad_sha}  manifold.tar.gz\n".encode())
                return _Resp(tar_bytes)

            with (
                mock.patch("vectorcompiler.client._platform_target", return_value="test-target"),
                mock.patch("vectorcompiler.client.urllib.request.urlopen", side_effect=bad_urlopen),
                self.assertRaises(ManifoldError),
            ):
                ensure_manifold_binary(
                    version="1.2.0",
                    cache_dir=tmp / "cache2",
                    download=True,
                    force_download=True,
                )

    def test_client_accepts_typed_checkpoint_overrides(self) -> None:
        repo_root = Path(__file__).resolve().parents[3]
        enc = repo_root / "models" / "typed_spec_encoder_v1.safetensors"
        dec = repo_root / "models" / "typed_decoder_v2.safetensors"
        with ManifoldClient(typed_weights=dec, typed_encoder=enc) as client:
            res = client.synth(
                typed_cases=[
                    {
                        "args": [{"type": "i32", "value": -13}, {"type": "i32", "value": 1}],
                        "expect": {"type": "i64", "value": -12},
                    },
                    {
                        "args": [{"type": "i32", "value": -1}, {"type": "i32", "value": 2}],
                        "expect": {"type": "i64", "value": 1},
                    },
                    {
                        "args": [{"type": "i32", "value": 0}, {"type": "i32", "value": 4}],
                        "expect": {"type": "i64", "value": 4},
                    },
                    {
                        "args": [{"type": "i32", "value": 4}, {"type": "i32", "value": 42}],
                        "expect": {"type": "i64", "value": 46},
                    },
                ],
                param_types=["i32", "i32"],
                result_type="i64",
                smc_particles=24,
                pop_size=32,
                max_iters=10,
                seed=42,
            )
            self.assertTrue(res["ok"])
            self.assertIn(
                res["link_strategy"], ("typed_wasm", "typed_root_lts", "typed_intact_jump")
            )

    def test_client_zero_shot_prompt_latent_bridge(self) -> None:
        with ManifoldClient() as client:
            res = client.synth(
                prompt="Compute x + y for two i32 arguments.",
                param_types=["i32", "i32"],
                result_type="i32",
            )
            self.assertTrue(res["ok"])
            self.assertEqual(res["link_strategy"], "nl_latent_bridge")
            self.assertGreater(res["wasm_bytes"], 0)
            self.assertIsNotNone(res["module"])

    def test_client_typed_synthesis_with_wss_and_root_lts(self) -> None:
        with ManifoldClient() as client:
            res = client.synth(
                typed_cases=[
                    {
                        "args": [{"type": "i32", "value": -13}, {"type": "i32", "value": 1}],
                        "expect": {"type": "i64", "value": -12},
                    },
                    {
                        "args": [{"type": "i32", "value": -1}, {"type": "i32", "value": 2}],
                        "expect": {"type": "i64", "value": 1},
                    },
                    {
                        "args": [{"type": "i32", "value": 0}, {"type": "i32", "value": 4}],
                        "expect": {"type": "i64", "value": 4},
                    },
                    {
                        "args": [{"type": "i32", "value": 4}, {"type": "i32", "value": 42}],
                        "expect": {"type": "i64", "value": 46},
                    },
                ],
                param_types=["i32", "i32"],
                result_type="i64",
                smc_particles=16,
                pop_size=16,
                max_iters=5,
                wss_scale=0.1,
                root_lts_budget=64,
                seed=42,
            )
            self.assertTrue(res["ok"])
            self.assertIn(
                res["link_strategy"], ("typed_wasm", "typed_root_lts", "typed_intact_jump")
            )
            self.assertGreater(res["wasm_bytes"], 0)
            self.assertIsNotNone(res["module"])
            self.assertIsInstance(res.get("meter"), dict)

    def test_client_budget_meter_and_probe_firewall(self) -> None:
        with ManifoldClient() as client:
            res = client.synth(
                io="3,4->7; 10,-2->8",
                effort="fast",
                budget_ms=5000,
            )
            self.assertTrue(res["ok"])
            self.assertEqual(res["meter"]["budget_ms"], 5000)
            self.assertFalse(res["meter"]["budget_exhausted"])

            sup = client.superopt(
                ir_tokens="arg0 0 + ret",
                num_params=1,
                verify_probes=True,
            )
            self.assertTrue(sup["ok"])
            self.assertTrue(sup["firewall"]["passed"])
            self.assertEqual(sup["firewall"]["probes_run"], 16)
            self.assertEqual(sup["firewall"]["probes_agreed"], 16)

    def test_latent_session_binary_and_f16_b64_transport(self) -> None:
        with tempfile.TemporaryDirectory() as tmpd:
            dec_path = Path(tmpd) / "synth_direct.safetensors"
            _write_synthetic_direct_decoder(dec_path, d_in=64)
            hs0 = [[0.5] * 64, [-0.25] * 64, [0.1] * 64]
            b64, shape = encode_f16_b64(hs0)
            self.assertEqual(shape, [len(hs0), len(hs0[0])])

            with ManifoldClient() as client:
                res_json = client.synth(
                    hidden_states=hs0,
                    adapter_weights=str(dec_path),
                    param_types=["i32"],
                    result_type="i32",
                    effort="fast",
                )
                res_b64 = client.synth(
                    hidden_states_f16_b64=b64,
                    hidden_states_shape=shape,
                    adapter_weights=str(dec_path),
                    param_types=["i32"],
                    result_type="i32",
                    effort="fast",
                )
                self.assertTrue(res_b64["ok"])
                self.assertEqual(res_b64["link_strategy"], "direct_latent_zero_shot")
                self.assertEqual(res_b64["ir_sha256"], res_json["ir_sha256"])

            with LatentSession() as ls:
                pong = ls.ping()
                self.assertTrue(pong["ok"])
                self.assertEqual(pong["protocol"], "latent_bin_v1")

                zs = ls.synth(
                    hs0,
                    dtype="f16",
                    adapter_weights=dec_path,
                    param_types=["i32"],
                    result_type="i32",
                    effort="fast",
                )
                self.assertTrue(zs["ok"])
                self.assertEqual(zs["result"]["ir_sha256"], res_json["ir_sha256"])
                self.assertIsNone(zs["z_prior"])
                self.assertIsNone(zs["z_spec"])
                self.assertIsNone(zs["z_obs"])

                fb = ls.synth(
                    hs0,
                    dtype="f16",
                    adapter_weights=dec_path,
                    typed_cases=[
                        {
                            "args": [{"type": "i32", "value": 0}],
                            "expect": {"type": "i32", "value": 3},
                        },
                        {
                            "args": [{"type": "i32", "value": 5}],
                            "expect": {"type": "i32", "value": 8},
                        },
                        {
                            "args": [{"type": "i32", "value": -4}],
                            "expect": {"type": "i32", "value": -1},
                        },
                    ],
                    param_types=["i32"],
                    result_type="i32",
                    effort="balanced",
                )
                self.assertTrue(fb["ok"])
                self.assertTrue(fb["result"]["solved_cases"])
                self.assertEqual(len(fb["z_spec"]), 256)
                self.assertEqual(len(fb["z_obs"]), 256)

    def test_encode_slice_memory_and_emit_wit(self) -> None:
        mem_u8, args_u8 = encode_slice_memory([10, 255, 42], "u8", ptr=4)
        self.assertEqual(mem_u8, "000000000aff2a")
        self.assertEqual(args_u8, [{"type": "i32", "value": 4}, {"type": "i32", "value": 3}])

        mem_i64, args_i64 = encode_slice_memory([100_000_000_000, -2], "i64")
        self.assertEqual(mem_i64, "00e8764817000000feffffffffffffff")
        self.assertEqual(args_i64, [{"type": "i32", "value": 0}, {"type": "i32", "value": 2}])

        mem_i32, _ = encode_slice_memory([256, -1], "i32")
        self.assertEqual(mem_i32, "00010000ffffffff")

        with ManifoldClient() as mc:
            mod_bytes = mc.decode_compact_tokens(
                ["local_get_0", "i32_load8_u_0", "local_get_1", "i32_add", "return"],
                mode="typed_wasm",
                param_types=["i32", "i32"],
                result_type="i32",
                allow_memory=True,
            )
            run_res = mc.run(
                ir=mod_bytes,
                typed_args=[{"type": "i32", "value": 1}, {"type": "i32", "value": 5}],
                memory_hex=mem_u8[8:],
                read_memory_len=3,
                expect_memory_hex="0aff2a",
            )
            self.assertTrue(run_res["matched_expect"])
            self.assertTrue(run_res["memory_out_hex"].startswith("0aff2a"))
            self.assertEqual(run_res["result_scalar"]["value"], 260)

            wit_res = mc.emit_wit(
                ir=mod_bytes,
                package="vectorcompiler:sdktest@0.4.0",
                interface="codec",
                slice_params=[{"index": 0, "wit_type": "list<u8>"}],
            )
            self.assertTrue(wit_res["ok"])
            self.assertIn("package vectorcompiler:sdktest@0.4.0;", wit_res["wit"])
            self.assertIn("list<u8>", wit_res["wit"])

    def test_ensure_model_asset_and_emit_component(self) -> None:
        payload = b"synthetic-safetensors-payload"
        sha = hashlib.sha256(payload).hexdigest()
        with tempfile.TemporaryDirectory() as tmpd:
            tmp = Path(tmpd)
            mpath = tmp / "manifest.json"
            mpath.write_text(
                json.dumps(
                    {
                        "schema_version": 2,
                        "release_repo": "Alphabetsoup16/VectorComplier",
                        "release_tag": "models-v5.0.0",
                        "models": [
                            {
                                "path": "models/release_test.safetensors",
                                "sha256": sha,
                                "bytes": len(payload),
                                "arch": "direct_latent_decoder_v1",
                                "role": "default",
                                "storage": "release",
                                "asset": "release_test.safetensors",
                            }
                        ],
                    }
                ),
                encoding="utf-8",
            )
            cache = tmp / "cache"

            class _Resp(io.BytesIO):
                def __enter__(self) -> _Resp:
                    return self

                def __exit__(self, *args: object) -> None:
                    self.close()

            with mock.patch("urllib.request.urlopen", return_value=_Resp(payload)):
                out = ensure_model_asset(
                    "release_test.safetensors",
                    download=True,
                    cache_dir=cache,
                    manifest_path=mpath,
                )
            self.assertTrue(out.is_file())
            self.assertEqual(out.read_bytes(), payload)

            # Corrupted download must fail closed on SHA-256 verification.
            with (
                mock.patch(
                    "urllib.request.urlopen", return_value=_Resp(b"tampered-" + payload[9:])
                ),
                self.assertRaises(ManifoldError),
            ):
                ensure_model_asset(
                    "release_test.safetensors",
                    download=True,
                    cache_dir=tmp / "cache2",
                    manifest_path=mpath,
                )

            with ManifoldClient() as mc:
                scalar_mod = mc.decode_compact_tokens(
                    ["local_get_0", "local_get_1", "i32_add", "return"],
                    mode="typed_wasm",
                    param_types=["i32", "i32"],
                    result_type="i32",
                )
                comp_scalar = mc.emit_component(
                    ir=scalar_mod,
                    package="vectorcompiler:sdktest@0.5.0",
                    interface="math",
                    verify_component=True,
                )
                self.assertTrue(comp_scalar["ok"])
                self.assertFalse(comp_scalar["cabi_realloc"])
                self.assertTrue(comp_scalar["component_verified"])
                raw_scalar = base64.b64decode(comp_scalar["component_b64"])
                self.assertEqual(raw_scalar[:8], b"\x00asm\x0d\x00\x01\x00")
                self.assertEqual(hashlib.sha256(raw_scalar).hexdigest(), comp_scalar["sha256"])

                slice_mod = mc.decode_compact_tokens(
                    ["local_get_0", "i32_load8_u_0", "local_get_1", "i32_add", "return"],
                    mode="typed_wasm",
                    param_types=["i32", "i32"],
                    result_type="i32",
                    allow_memory=True,
                )
                comp_out = tmp / "slice.component.wasm"
                comp_list = mc.emit_component(
                    ir=slice_mod,
                    package="vectorcompiler:sdktest@0.5.0",
                    interface="codec",
                    slice_params=[{"index": 0, "wit_type": "list<u8>"}],
                    output_component=str(comp_out),
                    verify_component=True,
                )
                self.assertTrue(comp_list["ok"])
                self.assertTrue(comp_list["cabi_realloc"])
                self.assertTrue(comp_list["component_verified"])
                raw_list = base64.b64decode(comp_list["component_b64"])
                self.assertEqual(raw_list[:8], b"\x00asm\x0d\x00\x01\x00")
                self.assertEqual(comp_out.read_bytes(), raw_list)

    def test_macro_ir_v3_arena_mask_and_result_offset_readback(self) -> None:
        with MaskOracle(
            mode="typed_wasm",
            num_params=2,
            num_locals=2,
            allow_arena=True,
            memory_pages=1,
            max_body_tokens=64,
            max_control_depth=6,
        ) as oracle:
            vocab_resp = oracle.query([], decode=False)
            names = list(vocab_resp["vocab_names"])
            self.assertEqual(len(names), 141)
            for tok in (
                "arena_alloc",
                "arena_mark",
                "arena_reset",
                "arena_remaining",
                "store_u8_idx",
                "store_i32_idx",
                "store_i64_idx",
            ):
                self.assertIn(tok, names)
            seq_names = [
                "local_get_1",
                "arena_alloc",
                "local_set_2",
                "i32_const_0",
                "local_get_1",
                "for_lt_l3",
                "local_get_2",
                "local_get_3",
                "local_get_0",
                "local_get_3",
                "load_u8_idx",
                "store_u8_idx",
                "for_end",
                "local_get_2",
                "return",
            ]
            prefix = [names.index(t) for t in seq_names]
            done = oracle.query(prefix, decode=True)
            self.assertTrue(done["finished"])
            mod = done["module"]

        with ManifoldClient() as mc:
            res = mc.run(
                ir=mod,
                args=[0, 5],
                memory_hex="0a141e2832",
                read_memory_offset="result",
                read_memory_len=5,
                expect_memory_hex="0a141e2832",
                expect=4096,
            )
            self.assertTrue(res["ok"])
            self.assertEqual(res["result_i32"], 4096)
            self.assertEqual(res["memory_out_hex"], "0a141e2832")

    def test_v22_plan_module_and_hierarchical_latent_planner(self) -> None:
        from vectorcompiler import (
            HierarchicalLatentPlanner,
            ModuleOutline,
            PlannedFuncSpec,
            compute_wavefront_levels,
        )

        class _FakeBackend:
            def __init__(self) -> None:
                self.prompts: list[str] = []

            def extract_hidden_states(self, prompt: str) -> list[list[float]]:
                self.prompts.append(prompt)
                return [[1.0, 2.0]]

        outline = ModuleOutline(
            export_name="py_diamond",
            module_prompt="Build a diamond module combining left (a+b) and right (a*b)",
            functions=(
                PlannedFuncSpec(
                    name="left",
                    params=("i32", "i32"),
                    result="i32",
                    io="1,2->3; 4,5->9; 0,7->7",
                ),
                PlannedFuncSpec(
                    name="right",
                    params=("i32", "i32"),
                    result="i32",
                    io="1,2->2; 3,4->12; 5,6->30",
                ),
                PlannedFuncSpec(
                    name="combine",
                    params=("i32", "i32"),
                    result="i32",
                    depends_on=("left", "right"),
                    io="1,2->5; 3,4->19; 5,6->41",
                ),
            ),
            end_to_end_cases=[[[1, 2], 5], [[3, 4], 19], [[5, 6], 41]],
        )
        waves = compute_wavefront_levels(outline.functions)
        self.assertEqual([[f.name for f in w] for w in waves], [["left", "right"], ["combine"]])

        backend = _FakeBackend()
        seen_prior_counts: dict[str, int] = {}

        def _synth(
            spec: PlannedFuncSpec,
            shared_hidden: object,
            prior_sigs: list[dict[str, object]],
            attempt: int,
        ) -> dict[str, object] | None:
            self.assertIsNotNone(shared_hidden)
            seen_prior_counts[spec.name] = len(prior_sigs)
            if spec.name == "left" and attempt == 0:
                return None  # exercise single targeted retry
            return None

        with ManifoldClient() as mc:
            planner = HierarchicalLatentPlanner(mc, backend=backend, func_synthesizer=_synth)
            res = planner.plan_and_build(outline)
            self.assertTrue(res["ok"])
            self.assertEqual(res["parallel_waves"], 2)
            self.assertEqual(res["e2e_passed"], 3)
            self.assertEqual(res["e2e_total"], 3)
            self.assertTrue(res["planner_shared_context"])
            self.assertEqual(len(backend.prompts), 1)
            self.assertEqual(seen_prior_counts["combine"], 2)

    def test_v23_emit_and_run_component_with_host_binding(self) -> None:
        csv_ir: dict[str, object] = {
            "program_ir_version": 2,
            "export_name": "csv-field-count",
            "memory_pages": 1,
            "func": {
                "sig": {"params": ["i32", "i32"], "results": ["i32"]},
                "locals": ["i32", "i32"],
                "body": [
                    {"op": "local_get", "index": 1},
                    {"op": "i32_eqz"},
                    {
                        "op": "if_else",
                        "then_body": [
                            {"op": "i32_const", "value": 0},
                            {"op": "local_set", "index": 3},
                        ],
                        "else_body": [
                            {"op": "i32_const", "value": 1},
                            {"op": "local_set", "index": 3},
                            {"op": "i32_const", "value": 0},
                            {"op": "local_set", "index": 2},
                            {
                                "op": "block",
                                "body": [
                                    {
                                        "op": "loop",
                                        "body": [
                                            {"op": "local_get", "index": 2},
                                            {"op": "local_get", "index": 1},
                                            {"op": "i32_lt_u"},
                                            {"op": "i32_eqz"},
                                            {"op": "br_if", "depth": 1},
                                            {"op": "local_get", "index": 0},
                                            {"op": "local_get", "index": 2},
                                            {"op": "i32_add"},
                                            {"op": "i32_load8_u", "offset": 0},
                                            {"op": "i32_const", "value": 0x2C},
                                            {"op": "i32_eq"},
                                            {
                                                "op": "if_else",
                                                "then_body": [
                                                    {"op": "local_get", "index": 3},
                                                    {"op": "i32_const", "value": 1},
                                                    {"op": "i32_add"},
                                                    {"op": "local_set", "index": 3},
                                                ],
                                                "else_body": [],
                                            },
                                            {"op": "local_get", "index": 2},
                                            {"op": "i32_const", "value": 1},
                                            {"op": "i32_add"},
                                            {"op": "local_set", "index": 2},
                                            {"op": "br", "depth": 0},
                                        ],
                                    }
                                ],
                            },
                        ],
                    },
                    {"op": "local_get", "index": 3},
                    {"op": "return"},
                ],
            },
        }
        with ManifoldClient() as mc:
            emitted = mc.emit_component(
                ir=csv_ir,
                package="vc:csv@1.0.0",
                interface="parser",
                slice_params=[{"index": 0, "wit_type": "string"}],
                verify_component=True,
                host_lang="python",
            )
            self.assertTrue(emitted["ok"])
            self.assertTrue(emitted["component_verified"])
            self.assertIn("def csv_field_count(", emitted["host_binding"])

            res = mc.run_component(
                export="csv-field-count",
                component_b64=emitted["component_b64"],
                component_args=[{"type": "string", "value": "alpha,beta,gamma"}],
                expect_scalar={"type": "s32", "value": 3},
            )
            self.assertTrue(res["ok"])
            self.assertEqual(res["result"], {"type": "s32", "value": 3})

            with self.assertRaises(ManifoldError):
                mc.run_component(
                    export="csv-field-count",
                    component_b64=emitted["component_b64"],
                    component_args=[{"type": "string", "value": "a,b"}],
                    expect_scalar={"type": "s32", "value": 99},
                )

    def test_v24_certify_and_verify_contracts_dsse_ed25519(self) -> None:
        # RFC 8032 section 7.1 test vector 1 keypair.
        sk_hex = "9d61b19deffd5a60ba844af492ec2cc44449c5697b326919703bac031cae7f60"
        pk_hex = "d75a980182b10ab7d54bfed3c964073a0ee172f3daa62325af021a68f707511a"
        relu_ir: dict[str, object] = {
            "program_ir_version": 2,
            "export_name": "relu",
            "func": {
                "sig": {"params": ["i32"], "results": ["i32"]},
                "locals": [],
                "body": [
                    {"op": "local_get", "index": 0},
                    {"op": "i32_const", "value": 0},
                    {"op": "local_get", "index": 0},
                    {"op": "i32_const", "value": 0},
                    {"op": "i32_gt_s"},
                    {"op": "select"},
                    {"op": "return"},
                ],
            },
        }
        inc_ir: dict[str, object] = {
            "program_ir_version": 2,
            "export_name": "inc",
            "func": {
                "sig": {"params": ["i32"], "results": ["i32"]},
                "locals": [],
                "body": [
                    {"op": "local_get", "index": 0},
                    {"op": "i32_const", "value": 1},
                    {"op": "i32_add"},
                    {"op": "return"},
                ],
            },
        }
        with ManifoldClient() as mc:
            cert_res = mc.certify_contracts(
                ir=relu_ir,
                contracts=[{"kind": "non_negative"}, {"kind": "idempotent"}],
                cases=[{"args": [-5], "expect": 0}, {"args": [9], "expect": 9}],
                solver="z3",
                signing_key=sk_hex,
            )
            self.assertTrue(cert_res["ok"])
            self.assertTrue(cert_res["all_contracts_proven"])
            bundle = cert_res["cert_bundle"]

            verified = mc.verify_certificate(
                cert_bundle=bundle,
                public_key=pk_hex,
                ir=relu_ir,
            )
            self.assertTrue(verified["ok"])
            self.assertEqual(verified["mode"], "verify_certificate")
            self.assertTrue(verified["all_contracts_proven"])

            bad_bundle = dict(bundle)
            bad_bundle["payload"] = "AA" + bundle["payload"][2:]
            with self.assertRaises(ManifoldError):
                mc.verify_certificate(cert_bundle=bad_bundle, public_key=pk_hex)

            refuted = mc.certify_contracts(
                ir=inc_ir,
                contracts=[{"kind": "non_negative"}],
                solver="z3",
                signing_key=sk_hex,
            )
            self.assertTrue(refuted["ok"])
            self.assertFalse(refuted["all_contracts_proven"])
            self.assertIsNone(refuted["cert_bundle"])
            self.assertFalse(refuted["contracts"][0]["proven"])
            self.assertIsInstance(refuted["contracts"][0]["counterexample"], dict)


if __name__ == "__main__":
    unittest.main()
