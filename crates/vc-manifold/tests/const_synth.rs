//! Integration tests for flexible constant synthesis outside `I32_CONST_TABLE`.
#![allow(clippy::expect_used)]

use std::path::PathBuf;

use serde_json::{json, Value};
use vc_manifold::{ManifoldConfig, ManifoldEngine};

fn repo_root() -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../..")
}

#[test]
fn manifold_synthesizes_all_vectorbench_const_tasks() {
    let suite_path = repo_root().join("benchmarks/vectorbench_const/suite.json");
    let suite: Value = serde_json::from_slice(&std::fs::read(&suite_path).expect("read suite"))
        .expect("parse suite");
    let tasks = suite["tasks"].as_array().expect("tasks array");
    let eng = ManifoldEngine::new(ManifoldConfig::default());

    for task in tasks {
        let task_id = task["task_id"].as_str().expect("task_id");
        let io = task["io"].as_str().expect("io");
        let out = eng
            .execute(
                "manifold_synth",
                json!({
                    "io": io,
                    "pop_size": 16,
                    "max_iters": 4,
                    "smc_particles": 0,
                    "seed": 1
                }),
            )
            .unwrap_or_else(|e| panic!("task {task_id} failed: {e}"));
        assert_eq!(out.structured["ok"], true, "task {task_id} not ok");
        assert_eq!(
            out.structured["cases_passed"], out.structured["cases_total"],
            "task {task_id} partial pass"
        );
    }
}

#[test]
fn manifold_synth_proves_z3_equivalence_with_non_table_constants() {
    let eng = ManifoldEngine::new(ManifoldConfig::default());
    let ref_ir = json!({
        "program_ir_version": 2,
        "export_name": "run",
        "func": {
            "sig": {"params": ["i32"], "results": ["i32"]},
            "locals": [],
            "body": [
                {"op": "local_get", "index": 0},
                {"op": "i32_const", "value": 7},
                {"op": "i32_mul"},
                {"op": "i32_const", "value": 13},
                {"op": "i32_add"},
                {"op": "return"}
            ]
        }
    });
    let out = eng
        .execute(
            "manifold_synth",
            json!({
                "io": "0->13; 1->20; -2->-1; 10->83; -5->-22",
                "ref_ir": ref_ir,
                "solver": "auto",
                "pop_size": 16,
                "max_iters": 4,
                "smc_particles": 0
            }),
        )
        .expect("synth 7x+13 with Z3 proof");
    assert_eq!(out.structured["ok"], true);
    assert_eq!(out.structured["formal_equivalent"], true);
}

#[test]
fn v1_active_f16_checkpoints_load_and_decode_valid_modules() {
    let dec_v2_path = repo_root().join("models/typed_decoder_v2.safetensors");
    let dec_v3_path = repo_root().join("models/typed_decoder_v3.safetensors");
    let enc_path = repo_root().join("models/typed_spec_encoder_v1.safetensors");
    assert!(dec_v2_path.is_file(), "missing {}", dec_v2_path.display());
    assert!(dec_v3_path.is_file(), "missing {}", dec_v3_path.display());
    assert!(enc_path.is_file(), "missing {}", enc_path.display());

    let enc =
        vc_bridge::TypedSpecEncoder::from_file(&enc_path).expect("load typed_spec_encoder_v1");
    let dec_v2 =
        vc_bridge::TypedLatentDecoder::from_file(&dec_v2_path).expect("load typed_decoder_v2");
    let dec_v3 =
        vc_bridge::TypedLatentDecoder::from_file(&dec_v3_path).expect("load typed_decoder_v3");
    assert!(dec_v2.has_part_prefix());
    assert!(dec_v3.has_part_prefix());

    let sig = vc_ir::FuncSig {
        params: vec![vc_ir::ValType::I32, vc_ir::ValType::I32],
        results: vec![vc_ir::ValType::I32],
    };
    let sig_id = vc_bridge::typed_sig_id(&sig, false, false);
    let typed_cases = vec![
        vc_bridge::TypedIoCase::new(
            vec![
                vc_bridge::TypedScalar::I32(1),
                vc_bridge::TypedScalar::I32(2),
            ],
            vc_bridge::TypedScalar::I32(3),
        ),
        vc_bridge::TypedIoCase::new(
            vec![
                vc_bridge::TypedScalar::I32(40),
                vc_bridge::TypedScalar::I32(2),
            ],
            vc_bridge::TypedScalar::I32(42),
        ),
        vc_bridge::TypedIoCase::new(
            vec![
                vc_bridge::TypedScalar::I32(-1),
                vc_bridge::TypedScalar::I32(1),
            ],
            vc_bridge::TypedScalar::I32(0),
        ),
    ];
    let enc_parts = enc
        .encode_typed_cases_with_parts(&sig, sig_id, &typed_cases, false, false)
        .expect("encode typed cases with parts");
    let part_slices: Vec<&[f32]> = enc_parts.parts.iter().map(Vec::as_slice).collect();
    let cfg = vc_ir::TypedValConfig {
        params: sig.params.clone(),
        result: vc_ir::ValType::I32,
        locals: vec![],
        memory_pages: None,
        imports: vec![],
        helpers: vec![],
        max_tokens: dec_v2.config().max_seq_len,
        max_control_depth: 2,
        allow_arena: false,
        i32_lits: vec![],
        i64_lits: vec![],
    };
    let (_, module, _) = dec_v2
        .decode_typed_module_with_parts(
            &enc_parts.z_whole,
            &part_slices,
            sig_id,
            cfg.clone(),
            "run",
        )
        .expect("decode valid module");
    vc_ir::validate_module(&module).expect("typed_decoder_v2 decoded module validates");
    let particles = dec_v2
        .decode_typed_module_candidates_with_parts_scored(
            &enc_parts.z_whole,
            &part_slices,
            sig_id,
            cfg,
            "run",
            4,
            42,
        )
        .expect("smc decode particles");
    assert_ne!(particles.len(), 0);
    for (_, m, _) in &particles {
        vc_ir::validate_module(m).expect("smc particle validates");
    }
}

#[test]
fn manifold_synth_init_z_optimizes_z_and_proves_equivalence() {
    let eng = ManifoldEngine::new(ManifoldConfig::default());
    let ref_mod = json!({
        "program_ir_version": 2,
        "export_name": "run",
        "func": {
            "sig": {"params": ["i32", "i32"], "results": ["i32"]},
            "locals": [],
            "body": [
                {"op": "local_get", "index": 0},
                {"op": "local_get", "index": 1},
                {"op": "i32_add"},
                {"op": "return"}
            ]
        }
    });
    let res = eng
        .execute(
            "manifold_synth",
            json!({
                "io": "1,2->3; 40,2->42; -5,5->0; -7,12->5",
                "init_z": vec![0.0f32; 256],
                "sigma": 0.75,
                "ref_ir": ref_mod,
                "solver": "auto",
                "pop_size": 32,
                "max_iters": 15,
                "smc_particles": 16
            }),
        )
        .expect("synth init_z add");
    assert_eq!(res.structured["ok"], true);
    assert_eq!(res.structured["formal_equivalent"], true);
    assert_eq!(
        res.structured["z_best"]
            .as_array()
            .expect("z_best array")
            .len(),
        256
    );
}

#[test]
fn manifold_synth_supports_candidate_ir_repair_and_general_bittwiddle_and_xor_add() {
    let eng = ManifoldEngine::new(ManifoldConfig::default());

    // 1. Wrong-constant candidate_ir repaired cleanly and formally Z3-proven via CEGIS
    let ref_affine = json!({
        "program_ir_version": 2,
        "export_name": "run",
        "func": {
            "sig": {"params": ["i32"], "results": ["i32"]},
            "locals": [],
            "body": [
                {"op": "local_get", "index": 0},
                {"op": "i32_const", "value": 7},
                {"op": "i32_mul"},
                {"op": "i32_const", "value": 13},
                {"op": "i32_add"},
                {"op": "return"}
            ]
        }
    });
    let stale_candidate = json!({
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
                {"op": "return"}
            ]
        }
    });
    let res_cand = eng
        .execute(
            "manifold_synth",
            json!({
                "io": "0->13; 1->20; -3->-8; 10->83",
                "candidate_ir": stale_candidate,
                "ref_ir": ref_affine,
                "solver": "z3"
            }),
        )
        .expect("candidate_ir repair + z3");
    assert_eq!(res_cand.structured["ok"], true);
    assert_eq!(res_cand.structured["link_strategy"], "typed_repair");
    assert_eq!(res_cand.structured["formal_equivalent"], true);

    // 2. Masked XOR+add: ((x ^ 165) + 37) & 255
    let res_xor = eng
        .execute(
            "manifold_synth",
            json!({
                "io": "0->202; 1->201; 165->37; 255->127; 300->174",
                "pop_size": 16,
                "max_iters": 4
            }),
        )
        .expect("synth masked xor+add");
    assert_eq!(res_xor.structured["ok"], true);

    // 3. Bit-twiddling is_pow2(x): (x > 0) & ((x & (x - 1)) == 0)
    let res_pow2 = eng
        .execute(
            "manifold_synth",
            json!({
                "io": "0->0; 1->1; 2->1; 3->0; 8->1; 12->0; -8->0",
                "pop_size": 16,
                "max_iters": 4
            }),
        )
        .expect("synth is_pow2");
    assert_eq!(res_pow2.structured["ok"], true);

    // 4. Branchless/select abs_diff(a, b)
    let res_abs = eng
        .execute(
            "manifold_synth",
            json!({
                "io": "10,3->7; 3,10->7; -5,4->9; 0,0->0; -8,-2->6",
                "pop_size": 16,
                "max_iters": 4
            }),
        )
        .expect("synth abs_diff");
    assert_eq!(res_abs.structured["ok"], true);
}

#[test]
fn manifold_run_batch_cases_reports_pass_and_fail_counts() {
    let eng = ManifoldEngine::new(ManifoldConfig::default());
    let ir = json!({
        "program_ir_version": 2,
        "export_name": "run",
        "func": {
            "sig": {"params": ["i32", "i32"], "results": ["i32"]},
            "locals": [],
            "body": [
                {"op": "local_get", "index": 0},
                {"op": "local_get", "index": 1},
                {"op": "i32_add"},
                {"op": "return"}
            ]
        }
    });

    let ok_batch = eng
        .execute(
            "manifold_run",
            json!({
                "ir": ir,
                "cases": [
                    {"args": [1, 2], "expect_i32": 3},
                    {"args": [40, 2], "expect_i32": 42},
                    {"args": [-5, 5], "expect_i32": 0}
                ]
            }),
        )
        .expect("batch run ok");
    assert_eq!(ok_batch.structured["ok"], true);
    assert_eq!(ok_batch.structured["cases_passed"], 3);
    assert_eq!(ok_batch.structured["cases_total"], 3);
    assert_eq!(ok_batch.structured["matched_expect"], true);
    assert_eq!(ok_batch.structured["batch_results"][1]["result_i32"], 42);

    let partial_batch = eng
        .execute(
            "manifold_run",
            json!({
                "ir": ir,
                "cases": [
                    {"args": [1, 2], "expect_i32": 3},
                    {"args": [10, 5], "expect_i32": 99}
                ]
            }),
        )
        .expect("batch run partial reports structured failure");
    assert_eq!(partial_batch.structured["ok"], false);
    assert_eq!(partial_batch.structured["cases_passed"], 1);
    assert_eq!(partial_batch.structured["cases_total"], 2);
    assert_eq!(partial_batch.structured["matched_expect"], false);
    assert_eq!(partial_batch.structured["batch_results"][1]["ok"], false);
    assert_eq!(
        partial_batch.structured["batch_results"][1]["result_i32"],
        15
    );
}

#[test]
fn manifold_run_predict_trace_reports_compact_first_divergence() {
    let eng = ManifoldEngine::new(ManifoldConfig::default());
    let ir = json!({
        "program_ir_version": 2,
        "export_name": "run",
        "func": {
            "sig": {"params": ["i32", "i32"], "results": ["i32"]},
            "locals": [],
            "body": [
                {"op": "local_get", "index": 0},
                {"op": "local_get", "index": 1},
                {"op": "i32_mul"},
                {"op": "return"}
            ]
        }
    });

    // Expected 13 after step 2 (`i32_mul`), actual is 42 (`6 * 7`). `trace` omitted when `trace` is false.
    let res = eng
        .execute(
            "manifold_run",
            json!({
                "ir": ir,
                "args": [6, 7],
                "predict_trace": [6, null, 13]
            }),
        )
        .expect("predict_trace diff");
    assert!(res.structured["trace"].is_null());
    assert_eq!(res.structured["first_divergence"]["step_index"], 2);
    assert_eq!(res.structured["first_divergence"]["op"], "i32_mul");
    assert_eq!(res.structured["first_divergence"]["expected_stack_top"], 13);
    assert_eq!(res.structured["first_divergence"]["actual_stack_top"], 42);
}

#[test]
fn manifold_synth_writes_signed_verification_receipt() {
    let eng = ManifoldEngine::new(ManifoldConfig::default());
    let tmp = std::env::temp_dir().join(format!("vc-manifold-receipt-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&tmp);
    std::fs::create_dir_all(&tmp).expect("mkdir");
    let key_path = tmp.join("receipt.key");
    std::fs::write(&key_path, "fedcba98765432100123456789abcdef\n").expect("write key");
    let rec_path = tmp.join("kernel.vcreceipt.json");
    let wasm_path = tmp.join("kernel.wasm");

    // Scope env mutation to a dedicated key file created inside temp dir.
    std::env::set_var("VECTORC_RECEIPT_KEY_FILE", &key_path);
    let res = eng
        .execute(
            "manifold_synth",
            json!({
                "io": "0->13; 1->20; -3->-8; 10->83",
                "output_wasm": wasm_path.to_str().unwrap(),
                "receipt_out": rec_path.to_str().unwrap()
            }),
        )
        .expect("synth with receipt_out");
    std::env::remove_var("VECTORC_RECEIPT_KEY_FILE");

    assert_eq!(res.structured["ok"], true);
    assert!(res.structured["receipt_digest"].is_string());
    let rec = vc_verify::VerificationReceipt::load_json(&rec_path).expect("load receipt");
    let wasm = std::fs::read(&wasm_path).expect("read wasm");
    let key = vc_verify::resolve_receipt_key(Some(&key_path), false).expect("read key");
    rec.verify(&key, Some(&wasm)).expect("verify receipt");

    let _ = std::fs::remove_dir_all(&tmp);
}

#[test]
fn manifold_superopt_and_synth_support_cas_patch() {
    let eng = ManifoldEngine::new(ManifoldConfig::default());
    let buggy = json!({
        "program_ir_version": 2,
        "export_name": "run",
        "func": {
            "sig": {"params": ["i32", "i32"], "results": ["i32"]},
            "locals": [],
            "body": [
                {"op": "local_get", "index": 0},
                {"op": "local_get", "index": 1},
                {"op": "i32_sub"},
                {"op": "return"}
            ]
        }
    });
    let fixed_ref = json!({
        "program_ir_version": 2,
        "export_name": "run",
        "func": {
            "sig": {"params": ["i32", "i32"], "results": ["i32"]},
            "locals": [],
            "body": [
                {"op": "local_get", "index": 0},
                {"op": "local_get", "index": 1},
                {"op": "i32_add"},
                {"op": "return"}
            ]
        }
    });

    // Valid CAS patch repairs `buggy` into `a + b` and Z3-proves against `fixed_ref`.
    let repaired = eng
        .execute(
            "manifold_synth",
            json!({
                "io": "1,2->3; 40,2->42; -5,5->0",
                "candidate_ir": buggy,
                "patch": {
                    "target": {"kind": "main"},
                    "offset": 2,
                    "expected": [{"op": "i32_sub"}],
                    "replacement": [{"op": "i32_add"}]
                },
                "ref_ir": fixed_ref,
                "solver": "z3"
            }),
        )
        .expect("cas patch + z3");
    assert_eq!(repaired.structured["ok"], true);
    assert_eq!(repaired.structured["formal_equivalent"], true);

    // Mismatched `expected` slice fails closed in manifold_superopt.
    let err = eng
        .execute(
            "manifold_superopt",
            json!({
                "ir": fixed_ref,
                "prove": false,
                "patch": {
                    "target": {"kind": "main"},
                    "offset": 2,
                    "expected": [{"op": "i32_mul"}],
                    "replacement": [{"op": "i32_sub"}]
                }
            }),
        )
        .expect_err("mismatched expected must fail closed");
    assert!(err.message.contains("CAS patch failed"));

    // Valid semantics-preserving CAS patch on manifold_superopt (`prove: true` passes).
    let sup = eng
        .execute(
            "manifold_superopt",
            json!({
                "ir": fixed_ref,
                "prove": true,
                "patch": {
                    "target": {"kind": "main"},
                    "offset": 0,
                    "expected": [{"op": "local_get", "index": 0}, {"op": "local_get", "index": 1}],
                    "replacement": [{"op": "local_get", "index": 1}, {"op": "local_get", "index": 0}]
                }
            }),
        )
        .expect("commutative cas patch");
    assert_eq!(sup.structured["patch_applied"], true);
    assert_eq!(sup.structured["formal_equivalent"], true);
}
