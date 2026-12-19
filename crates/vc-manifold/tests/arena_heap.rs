#![allow(clippy::expect_used, clippy::unwrap_used)]

use std::path::PathBuf;

use serde::Deserialize;
use serde_json::{json, Value};
use vc_ir::Module;
use vc_lower_wasm::{lower_component, lower_module};
use vc_manifold::{ManifoldConfig, ManifoldEngine};
use vc_verify::{
    check_wasm_policy, CompiledComponent, ComponentArg, Limits, WasmPolicy, WasmScalar,
};

#[derive(Debug, Deserialize)]
struct ArenaSuite {
    schema_version: u32,
    name: String,
    task_count: usize,
    tasks: Vec<ArenaTask>,
}

#[derive(Debug, Deserialize)]
struct ArenaTask {
    id: String,
    param_types: Vec<String>,
    result_type: String,
    locals: Vec<String>,
    memory_pages: u32,
    token_names: Vec<String>,
    cases: Vec<ArenaCase>,
    component_args_u8: Option<Vec<u8>>,
    component_expect_i32: Option<i32>,
}

#[derive(Debug, Deserialize)]
struct ArenaCase {
    args: Vec<i32>,
    memory_hex: Option<String>,
    read_memory_offset: Option<Value>,
    read_memory_len: Option<usize>,
    expect_i32: i32,
    expect_memory_hex: Option<String>,
}

fn repo_root() -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../..")
}

#[test]
fn arena_bench_v1_validates_executes_and_interops_all_12_tasks() {
    let raw = std::fs::read_to_string(repo_root().join("benchmarks/arena_bench_v1/suite.json"))
        .expect("read ArenaBench_v1 suite");
    let suite: ArenaSuite = serde_json::from_str(&raw).expect("parse ArenaBench_v1 suite");
    assert_eq!(suite.schema_version, 1);
    assert_eq!(suite.name, "ArenaBench_v1");
    assert_eq!(suite.task_count, 12);
    assert_eq!(suite.tasks.len(), 12);

    let eng = ManifoldEngine::new(ManifoldConfig::default());
    let policy = WasmPolicy {
        allow_imports: false,
        allow_memory: true,
        allow_tables: false,
    };

    for task in &suite.tasks {
        let mask_args = json!({
            "mode": "typed_wasm",
            "param_types": task.param_types,
            "result_type": task.result_type,
            "locals": task.locals,
            "allow_arena": true,
            "memory_pages": task.memory_pages,
            "max_body_tokens": 96,
            "max_control_depth": 6,
            "prefix_names": task.token_names,
            "decode": true,
        });
        let decoded = eng
            .execute("manifold_mask", mask_args)
            .unwrap_or_else(|e| panic!("manifold_mask failed on {}: {}", task.id, e.message));
        assert_eq!(
            decoded.structured["finished"],
            json!(true),
            "task {} did not finish",
            task.id
        );
        let mod_val = decoded.structured["module"].clone();
        let module: Module = serde_json::from_value(mod_val.clone()).expect("parse module");
        vc_ir::validate_module(&module).unwrap_or_else(|e| panic!("invalid IR {}: {e}", task.id));
        let wasm =
            lower_module(&module).unwrap_or_else(|e| panic!("lower failed {}: {e}", task.id));
        check_wasm_policy(&wasm, policy)
            .unwrap_or_else(|e| panic!("policy failed {}: {e}", task.id));

        for (ci, case) in task.cases.iter().enumerate() {
            let mut run_args = json!({
                "ir": mod_val,
                "args": case.args,
                "expect": case.expect_i32,
                "fuel": 100_000,
            });
            if let Some(ref mh) = case.memory_hex {
                run_args["memory_hex"] = json!(mh);
            }
            if let Some(ref off) = case.read_memory_offset {
                run_args["read_memory_offset"] = off.clone();
            }
            if let Some(len) = case.read_memory_len {
                run_args["read_memory_len"] = json!(len);
            }
            if let Some(ref exp_mem) = case.expect_memory_hex {
                run_args["expect_memory_hex"] = json!(exp_mem);
            }
            let out = eng
                .execute("manifold_run", run_args)
                .unwrap_or_else(|e| panic!("manifold_run failed {}[{ci}]: {}", task.id, e.message));
            assert_eq!(out.structured["ok"], json!(true), "{}[{ci}]", task.id);
            assert_eq!(
                out.structured["result_i32"],
                json!(case.expect_i32),
                "{}[{ci}] result",
                task.id
            );
            if let Some(ref exp_mem) = case.expect_memory_hex {
                assert_eq!(
                    out.structured["memory_out_hex"],
                    json!(exp_mem),
                    "{}[{ci}] mem",
                    task.id
                );
            }
        }

        if let (Some(bytes), Some(expect_sum)) =
            (task.component_args_u8.as_ref(), task.component_expect_i32)
        {
            let comp_bytes = lower_component(&module, Some(&[(0, "list<u8>")]))
                .unwrap_or_else(|e| panic!("lower_component failed {}: {e}", task.id));
            let comp = CompiledComponent::new(&comp_bytes).expect("compile component");
            let (got, _fuel) = comp
                .invoke(
                    &module.export_name,
                    &[ComponentArg::ListU8(bytes.clone())],
                    Limits::default(),
                )
                .expect("invoke component");
            assert_eq!(got, WasmScalar::I32(expect_sum), "component {}", task.id);
        }
    }

    // Negative fail-closed check: mismatched expect_memory_hex at read_memory_offset="result" must fail.
    let clone_task = suite
        .tasks
        .iter()
        .find(|t| t.id == "arena_clone_u8_slice")
        .unwrap();
    let clone_dec = eng
        .execute(
            "manifold_mask",
            json!({
                "mode": "typed_wasm",
                "param_types": clone_task.param_types,
                "result_type": clone_task.result_type,
                "locals": clone_task.locals,
                "allow_arena": true,
                "memory_pages": clone_task.memory_pages,
                "max_body_tokens": 96,
                "max_control_depth": 6,
                "prefix_names": clone_task.token_names,
                "decode": true,
            }),
        )
        .unwrap();
    let bad = eng.execute(
        "manifold_run",
        json!({
            "ir": clone_dec.structured["module"],
            "args": [0, 5],
            "memory_hex": "0a141e2832",
            "read_memory_offset": "result",
            "read_memory_len": 5,
            "expect_memory_hex": "deadbeef00",
        }),
    );
    assert!(
        bad.is_err(),
        "mismatched expect_memory_hex at offset=result must fail closed"
    );

    // Verify OOM returning ptr=0 yields result_i32 == 0 (caller checks null return before trusting bytes).
    let oom_task = suite
        .tasks
        .iter()
        .find(|t| t.id == "arena_oom_negative_returns_null")
        .unwrap();
    let oom_dec = eng
        .execute(
            "manifold_mask",
            json!({
                "mode": "typed_wasm",
                "param_types": oom_task.param_types,
                "result_type": oom_task.result_type,
                "locals": oom_task.locals,
                "allow_arena": true,
                "memory_pages": oom_task.memory_pages,
                "max_body_tokens": 96,
                "max_control_depth": 6,
                "prefix_names": oom_task.token_names,
                "decode": true,
            }),
        )
        .unwrap();
    let oom_res = eng
        .execute(
            "manifold_run",
            json!({
                "ir": oom_dec.structured["module"],
                "args": [-1],
                "memory_hex": "aabbccdd",
                "read_memory_offset": "result",
                "read_memory_len": 4,
                "expect_i32": 0,
            }),
        )
        .unwrap();
    assert_eq!(oom_res.structured["result_i32"], json!(0));
    assert_eq!(oom_res.structured["memory_out_hex"], json!("aabbccdd"));
}
