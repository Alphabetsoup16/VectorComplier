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
fn v2_checkpoints_load_and_decode_valid_modules() {
    let dec_path = repo_root().join("models/decoder_v2.safetensors");
    let enc_path = repo_root().join("models/spec_encoder_v2.safetensors");
    assert!(dec_path.is_file(), "missing {}", dec_path.display());
    assert!(enc_path.is_file(), "missing {}", enc_path.display());

    let enc = vc_bridge::SafetensorsSpecEncoder::from_file(&enc_path).expect("load encoder v2");
    let dec = vc_bridge::SafetensorsLatentDecoder::from_file(&dec_path).expect("load decoder v2");
    let cases: &[(&[i32], i32)] = &[(&[1, 2], 3), (&[40, 2], 42), (&[-1, 1], 0)];
    let z = enc.encode_cases(2, cases).expect("encode cases");
    let module = vc_bridge::LatentDecoder::decode_z(&dec, &z).expect("decode valid module");
    vc_ir::validate_module(&module).expect("v2 decoded module validates");
    let particles = dec
        .decode_tokens_smc(&z, 2, 4, 0.8, 42)
        .expect("smc decode particles");
    assert_ne!(particles.len(), 0);
    for (toks, _) in &particles {
        let m = vc_ir::tokens::decode_tokens(toks, 2, "run").expect("decode smc particle");
        vc_ir::validate_module(&m).expect("smc particle validates");
    }
}

#[test]
fn manifold_latent_refine_optimizes_z_and_proves_equivalence() {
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
            "manifold_latent_refine",
            json!({
                "io": "1,2->3; 40,2->42; -5,5->0; -7,12->5",
                "reference_module": ref_mod,
                "solver": "auto",
                "pop_size": 32,
                "max_iters": 15,
                "smc_particles": 16
            }),
        )
        .expect("latent_refine add");
    assert_eq!(res.structured["ok"], true);
    assert_eq!(res.structured["solved"], true);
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
fn v3_checkpoints_load_and_decode_valid_modules() {
    let dec_path = repo_root().join("models/decoder_v3.safetensors");
    let enc_path = repo_root().join("models/spec_encoder_v3.safetensors");
    assert!(dec_path.is_file(), "missing {}", dec_path.display());
    assert!(enc_path.is_file(), "missing {}", enc_path.display());

    let enc = vc_bridge::SafetensorsSpecEncoder::from_file(&enc_path).expect("load encoder v3");
    let dec = vc_bridge::SafetensorsLatentDecoder::from_file(&dec_path).expect("load decoder v3");
    assert_eq!(dec.config().max_seq_len, 24);
    let cases: &[(&[i32], i32)] = &[(&[1, 2], 3), (&[40, 2], 42), (&[-1, 1], 0)];
    let z = enc.encode_cases(2, cases).expect("encode cases");
    let module = vc_bridge::LatentDecoder::decode_z(&dec, &z).expect("decode valid module");
    vc_ir::validate_module(&module).expect("v3 decoded module validates");
    let particles = dec
        .decode_tokens_smc(&z, 2, 4, 0.8, 42)
        .expect("smc decode particles");
    assert_ne!(particles.len(), 0);
    for (toks, _) in &particles {
        let m = vc_ir::tokens::decode_tokens(toks, 2, "run").expect("decode smc particle");
        vc_ir::validate_module(&m).expect("smc particle validates");
    }
}
