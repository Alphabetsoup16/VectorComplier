#![allow(clippy::expect_used, clippy::unwrap_used)]

use std::fs;
use std::path::PathBuf;
use std::time::Instant;

use serde_json::{json, Value};
use vc_manifold::ops::{ManifoldConfig, ManifoldEngine};

#[test]
fn module_bench_v1_all_12_tasks_pass_and_write_results() {
    let root = PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../..");
    let suite_path = root.join("benchmarks/module_bench_v1/suite.json");
    let raw = fs::read_to_string(&suite_path).expect("read ModuleBench_v1 suite");
    let suite: Value = serde_json::from_str(&raw).expect("parse ModuleBench_v1 suite");
    let tasks = suite["tasks"].as_array().expect("tasks array");
    assert_eq!(tasks.len(), 12, "expected 12 ModuleBench_v1 tasks");

    let engine = ManifoldEngine::new(ManifoldConfig::default());
    let t0 = Instant::now();
    let mut results = Vec::with_capacity(tasks.len());
    let mut passed = 0usize;
    let mut max_total_instrs = 0usize;
    let mut component_verified = false;
    let mut arena_interop_verified = false;

    for task in tasks {
        let id = task["id"].as_str().expect("task id");
        let expect_ok = task["expect_ok"].as_bool().expect("expect_ok");
        let args = json!({
            "action": "plan_module",
            "plan": task["plan"],
            "solver": "auto",
            "fuel": 100_000,
            "compact": false,
        });
        let call_t0 = Instant::now();
        let outcome = engine.execute("manifold_link", args);
        let elapsed_ms = call_t0.elapsed().as_secs_f64() * 1000.0;

        if expect_ok {
            let ok_out = outcome.unwrap_or_else(|e| panic!("task `{id}` failed: {e:?}"));
            let sc = &ok_out.structured;
            assert_eq!(sc["ok"], json!(true), "task `{id}` ok!=true");

            if let Some(waves) = task.get("expect_parallel_waves").and_then(Value::as_u64) {
                assert_eq!(
                    sc["parallel_waves"].as_u64(),
                    Some(waves),
                    "task `{id}` unexpected parallel_waves: {sc}"
                );
            }
            if let Some(helpers) = task.get("expect_helpers").and_then(Value::as_u64) {
                assert_eq!(
                    sc["module"]["helpers"].as_array().map(Vec::len),
                    Some(helpers as usize),
                    "task `{id}` unexpected helper count"
                );
            }
            if let Some(min_instrs) = task.get("expect_min_total_instrs").and_then(Value::as_u64) {
                let got_instrs = sc["total_instrs"].as_u64().unwrap_or(0);
                assert!(
                    got_instrs >= min_instrs,
                    "task `{id}` total_instrs={got_instrs} < {min_instrs}"
                );
            }
            if task
                .get("expect_component_verified")
                .and_then(Value::as_bool)
                .unwrap_or(false)
            {
                assert_eq!(
                    sc["component_verified"],
                    json!(true),
                    "task `{id}` component"
                );
                component_verified = true;
            }
            if task
                .get("expect_leaf_z3_proven")
                .and_then(Value::as_bool)
                .unwrap_or(false)
            {
                let reps = sc["function_reports"].as_array().expect("function_reports");
                for rep in reps {
                    if rep["level"].as_u64() == Some(0) {
                        assert_eq!(
                            rep["z3_proven"],
                            json!(true),
                            "task `{id}` leaf `{}` not Z3-proven: {rep}",
                            rep["name"]
                        );
                    }
                }
            }
            if id == "v21_arena_v22_multifunc_interop" {
                arena_interop_verified = true;
            }
            let total_i = sc["total_instrs"].as_u64().unwrap_or(0) as usize;
            max_total_instrs = max_total_instrs.max(total_i);
            passed += 1;
            results.push(json!({
                "id": id,
                "status": "pass",
                "parallel_waves": sc["parallel_waves"],
                "helpers": sc["module"]["helpers"].as_array().map_or(0, Vec::len),
                "total_instrs": total_i,
                "e2e_passed": sc["e2e_passed"],
                "e2e_total": sc["e2e_total"],
                "wasm_bytes": sc["wasm_bytes"],
                "component_verified": sc["component_verified"],
                "elapsed_ms": (elapsed_ms * 100.0).round() / 100.0,
            }));
        } else {
            assert!(
                outcome.is_err(),
                "fail-closed task `{id}` unexpectedly succeeded"
            );
            passed += 1;
            results.push(json!({
                "id": id,
                "status": "pass_rejected_fail_closed",
                "elapsed_ms": (elapsed_ms * 100.0).round() / 100.0,
            }));
        }
    }

    assert_eq!(passed, 12);
    assert!(max_total_instrs > 128, "expected >128 total_instrs task");
    assert!(component_verified, "expected Component Model verification");
    assert!(arena_interop_verified, "expected v21 arena interop");

    let out_json = json!({
        "schema_version": 1,
        "milestone": "v22",
        "suite": "ModuleBench_v1",
        "suite_path": "benchmarks/module_bench_v1/suite.json",
        "tasks": tasks.len(),
        "passed": passed,
        "max_total_instrs": max_total_instrs,
        "arena_interop_verified": arena_interop_verified,
        "component_verified": component_verified,
        "total_seconds": (t0.elapsed().as_secs_f64() * 1000.0).round() / 1000.0,
        "results": results,
    });
    let rendered = format!("{}\n", serde_json::to_string_pretty(&out_json).unwrap());
    assert!(
        !rendered.contains(concat!("/", "Users", "/"))
            && !rendered.contains(concat!("/", "home", "/"))
    );
    if let Some(dir) = std::env::var_os("VC_BENCH_REPORT_DIR") {
        fs::create_dir_all(&dir).expect("create results dir");
        fs::write(
            std::path::PathBuf::from(dir).join("module_bench_v1_results.json"),
            rendered,
        )
        .expect("write benchmark report");
    }
}
