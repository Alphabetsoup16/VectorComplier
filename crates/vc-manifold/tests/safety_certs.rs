#![allow(clippy::expect_used, clippy::unwrap_used)]

use std::fs;
use std::path::PathBuf;
use std::time::Instant;

use base64::{engine::general_purpose::STANDARD as BASE64_STD, Engine as _};
use serde_json::{json, Value};
use vc_ir::Module;
use vc_lower_wasm::lower_module;
use vc_manifold::ops::{ManifoldConfig, ManifoldEngine};
use vc_verify::generate_ed25519_keypair;

#[test]
fn cert_bench_v1_all_10_scenarios_pass_with_z3_and_dsse_ed25519() {
    let root = PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../..");
    let suite_path = root.join("benchmarks/cert_bench_v1/suite.json");
    let raw = fs::read_to_string(&suite_path).expect("read CertBench_v1 suite");
    let suite: Value = serde_json::from_str(&raw).expect("parse CertBench_v1 suite");
    let scenarios = suite["scenarios"].as_array().expect("scenarios array");
    assert_eq!(scenarios.len(), 10, "expected 10 CertBench_v1 scenarios");

    let (sk_hex, pk_hex) = generate_ed25519_keypair().expect("ed25519 keypair");
    let (_sk2_hex, pk2_hex) = generate_ed25519_keypair().expect("second ed25519 keypair");
    let engine = ManifoldEngine::new(ManifoldConfig::default());
    let t0 = Instant::now();
    let mut results = Vec::with_capacity(scenarios.len());
    let mut passed = 0usize;
    let mut proven_contracts_total = 0usize;
    let mut refuted_contracts_total = 0usize;

    for sc in scenarios {
        let id = sc["id"].as_str().expect("scenario id");
        let expect_proven = sc["expect_proven"].as_bool().expect("expect_proven");
        let is_component = sc
            .get("component")
            .and_then(Value::as_bool)
            .unwrap_or(false);
        let is_tamper = sc
            .get("tamper_check")
            .and_then(Value::as_bool)
            .unwrap_or(false);
        let s_t0 = Instant::now();

        let comp_b64 = if is_component {
            let emit = engine
                .execute(
                    "manifold_link",
                    json!({
                        "action": "emit_component",
                        "ir": sc["ir"],
                        "slice_params": sc["slice_params"],
                        "verify_component": true,
                    }),
                )
                .unwrap_or_else(|e| panic!("emit_component `{id}` failed: {e:?}"));
            Some(
                emit.structured["component_b64"]
                    .as_str()
                    .expect("component_b64")
                    .to_string(),
            )
        } else {
            None
        };

        let mut req = json!({
            "ir": sc["ir"],
            "contracts": sc["contracts"],
            "solver": "z3",
            "fuel": 100_000,
            "signing_key": sk_hex,
        });
        if let Some(ref b64) = comp_b64 {
            req["component_b64"] = json!(b64);
            req["slice_params"] = sc["slice_params"].clone();
        }
        if let Some(cases) = sc.get("cases") {
            req["cases"] = cases.clone();
        }

        let issued = engine
            .execute("manifold_verify", req)
            .unwrap_or_else(|e| panic!("manifold_verify `{id}` failed: {e:?}"));
        assert_eq!(issued.structured["mode"], json!("certificate"));
        assert_eq!(issued.structured["proof_scope"], "input_ir");
        assert_eq!(issued.structured["artifact_matches_lowering"], true);

        if expect_proven {
            assert_eq!(
                issued.structured["all_contracts_proven"],
                json!(true),
                "scenario `{id}` expected proven: {}",
                issued.structured
            );
            let bundle = issued.structured["cert_bundle"].clone();
            assert!(bundle.is_object(), "scenario `{id}` missing cert_bundle");
            let contract_count = sc["contracts"].as_array().map_or(0, Vec::len);
            proven_contracts_total += contract_count;

            // Verify valid certificate against artifact + IR + matching Ed25519 key.
            let mut verify_req = json!({
                "cert_bundle": bundle,
                "public_key": pk_hex,
                "ir": sc["ir"],
                "require_all_proven": true,
            });
            if let Some(ref b64) = comp_b64 {
                verify_req["component_b64"] = json!(b64);
                verify_req["slice_params"] = sc["slice_params"].clone();
            }
            let verified = engine
                .execute("manifold_verify", verify_req)
                .unwrap_or_else(|e| panic!("verify_certificate `{id}` failed: {e:?}"));
            assert_eq!(verified.structured["mode"], json!("verify_certificate"));
            assert_eq!(verified.structured["all_contracts_proven"], json!(true));
            assert_eq!(verified.structured["proof_scope"], "input_ir");
            assert_eq!(
                verified.structured["artifact_matches_lowering"],
                comp_b64
                    .as_ref()
                    .map(|_| true)
                    .map_or(Value::Null, Value::Bool)
            );
            if is_component {
                assert_eq!(
                    verified.structured["certificate"]["artifact_kind"],
                    json!("component_wasm")
                );
                assert_eq!(
                    verified.structured["certificate"]["execution"]["component_verified"],
                    json!(true)
                );
            }

            if is_tamper {
                // 1) Wrong public key must fail closed.
                let wrong_pk = engine.execute(
                    "manifold_verify",
                    json!({
                        "cert_bundle": bundle,
                        "public_key": pk2_hex,
                        "ir": sc["ir"],
                    }),
                );
                assert!(wrong_pk.is_err(), "wrong Ed25519 key must fail closed");

                // 2) 1-byte DSSE payload flip must fail closed.
                let mut bad_bundle = bundle.clone();
                let mut raw_payload = BASE64_STD
                    .decode(bad_bundle["payload"].as_str().expect("payload"))
                    .expect("decode payload");
                raw_payload[0] ^= 0x01;
                bad_bundle["payload"] = json!(BASE64_STD.encode(&raw_payload));
                let bad_payload = engine.execute(
                    "manifold_verify",
                    json!({
                        "cert_bundle": bad_bundle,
                        "public_key": pk_hex,
                    }),
                );
                assert!(
                    bad_payload.is_err(),
                    "tampered DSSE payload must fail closed"
                );

                // 3) 1-bit .wasm artifact flip must fail closed.
                let parsed_ir: Module = serde_json::from_value(sc["ir"].clone()).expect("ir");
                let mut wasm = lower_module(&parsed_ir).expect("lower wasm");
                let last = wasm.len() - 1;
                wasm[last] ^= 0x01;
                let tmp_wasm =
                    std::env::temp_dir().join(format!("vc_tamper_{}.wasm", std::process::id()));
                fs::write(&tmp_wasm, &wasm).expect("write tmp tampered wasm");
                let bad_wasm = engine.execute(
                    "manifold_verify",
                    json!({
                        "cert_bundle": bundle,
                        "public_key": pk_hex,
                        "wasm_path": tmp_wasm.to_string_lossy(),
                    }),
                );
                let _ = fs::remove_file(&tmp_wasm);
                assert!(bad_wasm.is_err(), "tampered .wasm binary must fail closed");
            }
        } else {
            assert_eq!(
                issued.structured["all_contracts_proven"],
                json!(false),
                "scenario `{id}` expected refutation"
            );
            assert!(
                issued.structured["cert_bundle"].is_null(),
                "refuted scenario `{id}` must NOT sign a cert_bundle"
            );
            let verdicts = issued.structured["contracts"]
                .as_array()
                .expect("contracts");
            assert!(verdicts
                .iter()
                .any(|v| v["proven"] == json!(false) && v["counterexample"].is_object()));
            refuted_contracts_total += verdicts.len();
        }

        let elapsed_ms = s_t0.elapsed().as_secs_f64() * 1000.0;
        passed += 1;
        results.push(json!({
            "id": id,
            "expect_proven": expect_proven,
            "component": is_component,
            "tamper_check": is_tamper,
            "contracts_count": sc["contracts"].as_array().map_or(0, Vec::len),
            "artifact_sha256": issued.structured["artifact_sha256"],
            "elapsed_ms": (elapsed_ms * 100.0).round() / 100.0,
        }));
    }

    let total_ms = t0.elapsed().as_secs_f64() * 1000.0;
    let summary = json!({
        "suite": "CertBench_v1",
        "scenarios_passed": passed,
        "scenarios_total": scenarios.len(),
        "proven_contracts_total": proven_contracts_total,
        "refuted_contracts_total": refuted_contracts_total,
        "tamper_checks_passed": 3,
        "tamper_checks_total": 3,
        "signature_scheme": "dsse-ed25519",
        "total_elapsed_ms": (total_ms * 100.0).round() / 100.0,
        "hf_spend_usd": 0.0,
        "scenarios": results,
    });
    let rendered = format!(
        "{}\n",
        serde_json::to_string_pretty(&summary).expect("json")
    );
    if let Some(dir) = std::env::var_os("VC_BENCH_REPORT_DIR") {
        fs::create_dir_all(&dir).expect("create results dir");
        fs::write(
            std::path::PathBuf::from(dir).join("cert_bench_v1_results.json"),
            rendered,
        )
        .expect("write benchmark report");
    }
}

#[test]
fn structurally_valid_unrelated_component_can_only_be_checked_independently() {
    let ir = |value| {
        json!({
            "program_ir_version": 2,
            "export_name": "run",
            "func": {
                "sig": {"params": [], "results": ["i32"]},
                "locals": [],
                "body": [{"op": "i32_const", "value": value}, {"op": "return"}]
            }
        })
    };
    let unrelated: Module = serde_json::from_value(ir(8)).expect("parse component fixture");
    let artifact = vc_lower_wasm::lower_component(&unrelated, None).expect("lower component");
    let mut request = json!({
        "ir": ir(7),
        "contracts": [],
        "component_b64": BASE64_STD.encode(artifact)
    });
    let engine = ManifoldEngine::new(ManifoldConfig::default());
    let error = engine
        .execute("manifold_verify", request.clone())
        .expect_err("unrelated component");
    assert!(error.message.contains("does not match the compiler output"));

    request["proof_only"] = json!(true);
    let result = engine
        .execute("manifold_verify", request)
        .expect("independent checks")
        .structured;
    assert_eq!(result["mode"], "contract_check");
    assert_eq!(result["proof_scope"], "input_ir");
    assert_eq!(result["component_verified"], true);
    assert!(result["artifact_matches_lowering"].is_null());
    assert!(result["cert_bundle"].is_null());
}
