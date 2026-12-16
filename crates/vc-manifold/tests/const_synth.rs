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
