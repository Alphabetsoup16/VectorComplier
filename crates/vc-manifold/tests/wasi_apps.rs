#![allow(clippy::expect_used, clippy::unwrap_used)]

use std::fs;
use std::path::PathBuf;
use std::time::Instant;

use base64::{engine::general_purpose::STANDARD as BASE64_STD, Engine as _};
use serde_json::{json, Value};
use vc_ir::{Func, FuncSig, Instr, Module, ValType, PROGRAM_IR_VERSION};
use vc_lower_wasm::lower_module;
use vc_manifold::ops::{ManifoldConfig, ManifoldEngine};

#[test]
fn wasi_apps_bench_v1_all_8_apps_and_fail_closed_checks_pass() {
    let root = PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../..");
    let suite_path = root.join("benchmarks/wasi_apps_bench_v1/suite.json");
    let raw = fs::read_to_string(&suite_path).expect("read WasiAppsBench_v1 suite");
    let suite: Value = serde_json::from_str(&raw).expect("parse WasiAppsBench_v1 suite");
    let apps = suite["apps"].as_array().expect("apps array");
    assert_eq!(apps.len(), 8, "expected 8 WasiAppsBench_v1 apps");

    let engine = ManifoldEngine::new(ManifoldConfig::default());
    let t0 = Instant::now();
    let mut app_results = Vec::with_capacity(apps.len());
    let mut total_cases = 0usize;
    let mut passed_cases = 0usize;
    let host_langs = ["rust", "python", "typescript", "go"];

    for app in apps {
        let id = app["id"].as_str().expect("app id");
        let mode = app["mode"].as_str().expect("app mode");
        let export = app["export"].as_str().expect("export");
        let package = app["package"].as_str().expect("package");
        let interface = app["interface"].as_str().expect("interface");
        let slice_params = &app["slice_params"];
        let cases = app["cases"].as_array().expect("cases");
        let app_t0 = Instant::now();

        let (comp_b64, comp_bytes, comp_sha) = if mode == "plan_module" {
            let plan_out = engine
                .execute(
                    "manifold_link",
                    json!({
                        "action": "plan_module",
                        "plan": app["plan"],
                        "solver": "auto",
                        "fuel": 100_000,
                        "compact": false,
                    }),
                )
                .unwrap_or_else(|e| panic!("plan_module `{id}` failed: {e:?}"));
            assert_eq!(plan_out.structured["component_verified"], json!(true));
            let emitted_mod = plan_out.structured["module"].clone();
            // Verify WIT + all 4 host bindings on the planned multi-function root.
            for lang in host_langs {
                let bind_out = engine
                    .execute(
                        "manifold_link",
                        json!({
                            "action": "emit_wit",
                            "ir": emitted_mod,
                            "package": package,
                            "interface": interface,
                            "slice_params": slice_params,
                            "host_lang": lang,
                        }),
                    )
                    .unwrap_or_else(|e| panic!("emit_wit `{id}` ({lang}) failed: {e:?}"));
                let hb = bind_out.structured["host_binding"]
                    .as_str()
                    .expect("host_binding string");
                assert!(!hb.is_empty(), "empty `{lang}` binding for `{id}`");
                assert!(
                    bind_out.structured["wit"]
                        .as_str()
                        .expect("wit")
                        .contains(export),
                    "wit missing export `{export}`"
                );
            }
            (
                plan_out.structured["component_b64"]
                    .as_str()
                    .expect("plan_module component_b64")
                    .to_string(),
                plan_out.structured["component_bytes"]
                    .as_u64()
                    .expect("component_bytes"),
                plan_out.structured["sha256"]
                    .as_str()
                    .expect("sha256")
                    .to_string(),
            )
        } else {
            let mut b64_opt = None;
            let mut bytes_opt = None;
            let mut sha_opt = None;
            for lang in host_langs {
                let emit_out = engine
                    .execute(
                        "manifold_link",
                        json!({
                            "action": "emit_component",
                            "ir": app["ir"],
                            "package": package,
                            "interface": interface,
                            "slice_params": slice_params,
                            "host_lang": lang,
                            "verify_component": lang == "rust",
                        }),
                    )
                    .unwrap_or_else(|e| panic!("emit_component `{id}` ({lang}) failed: {e:?}"));
                let hb = emit_out.structured["host_binding"]
                    .as_str()
                    .expect("host_binding string");
                assert!(!hb.is_empty(), "empty `{lang}` binding for `{id}`");
                assert!(
                    emit_out.structured["wit"]
                        .as_str()
                        .expect("wit")
                        .contains(export),
                    "wit missing export `{export}`"
                );
                if b64_opt.is_none() {
                    b64_opt = emit_out.structured["component_b64"]
                        .as_str()
                        .map(ToString::to_string);
                    bytes_opt = emit_out.structured["component_bytes"].as_u64();
                    sha_opt = emit_out.structured["sha256"]
                        .as_str()
                        .map(ToString::to_string);
                }
            }
            (
                b64_opt.expect("component_b64"),
                bytes_opt.expect("component_bytes"),
                sha_opt.expect("sha256"),
            )
        };

        let mut max_fuel = 0u64;
        for (ci, case) in cases.iter().enumerate() {
            total_cases += 1;
            let run_out = engine
                .execute(
                    "manifold_link",
                    json!({
                        "action": "run_component",
                        "component_b64": comp_b64,
                        "export": export,
                        "component_args": case["args"],
                        "expect_scalar": case["expect"],
                        "fuel": 100_000,
                    }),
                )
                .unwrap_or_else(|e| panic!("run_component `{id}` case {ci} failed: {e:?}"));
            assert_eq!(run_out.structured["ok"], json!(true));
            assert_eq!(run_out.structured["component_verified"], json!(true));
            assert_eq!(
                run_out.structured["sha256"].as_str(),
                Some(comp_sha.as_str())
            );
            let fuel_used = run_out.structured["fuel_used"].as_u64().unwrap_or(0);
            max_fuel = max_fuel.max(fuel_used);
            passed_cases += 1;
        }

        // Fail-closed check on first app: mismatched expect_scalar must reject.
        if id == "json-token-count" {
            let bad = engine.execute(
                "manifold_link",
                json!({
                    "action": "run_component",
                    "component_b64": comp_b64,
                    "export": export,
                    "component_args": [{"type": "string", "value": "{}"}],
                    "expect_scalar": {"type": "s32", "value": 999},
                    "fuel": 100_000,
                }),
            );
            assert!(
                bad.is_err(),
                "expected mismatched expect_scalar to fail closed"
            );
        }

        let elapsed_ms = app_t0.elapsed().as_secs_f64() * 1000.0;
        app_results.push(json!({
            "id": id,
            "mode": mode,
            "export": export,
            "component_bytes": comp_bytes,
            "sha256": comp_sha,
            "cases_passed": cases.len(),
            "cases_total": cases.len(),
            "max_fuel_used": max_fuel,
            "host_bindings": host_langs,
            "elapsed_ms": (elapsed_ms * 100.0).round() / 100.0,
        }));
    }

    // Fail-closed check #2: core .wasm module passed to `run_component` must be rejected.
    let core_mod = Module {
        program_ir_version: PROGRAM_IR_VERSION,
        export_name: "core-add".into(),
        imports: vec![],
        memory_pages: None,
        helpers: vec![],
        func: Func {
            sig: FuncSig {
                params: vec![ValType::I32, ValType::I32],
                results: vec![ValType::I32],
            },
            locals: vec![],
            body: vec![
                Instr::LocalGet { index: 0 },
                Instr::LocalGet { index: 1 },
                Instr::I32Add,
                Instr::Return,
            ],
        },
    };
    let core_wasm = lower_module(&core_mod).expect("lower core wasm");
    let reject_core = engine.execute(
        "manifold_link",
        json!({
            "action": "run_component",
            "component_b64": BASE64_STD.encode(&core_wasm),
            "export": "core-add",
            "component_args": [{"type": "s32", "value": 1}, {"type": "s32", "value": 2}],
            "fuel": 50_000,
        }),
    );
    assert!(
        reject_core.is_err(),
        "expected core .wasm passed to run_component to fail closed"
    );

    let total_ms = t0.elapsed().as_secs_f64() * 1000.0;
    assert_eq!(passed_cases, total_cases);
    let summary = json!({
        "suite": "WasiAppsBench_v1",
        "apps_passed": app_results.len(),
        "apps_total": apps.len(),
        "cases_passed": passed_cases,
        "cases_total": total_cases,
        "fail_closed_checks_passed": 2,
        "fail_closed_checks_total": 2,
        "host_languages": host_langs,
        "total_elapsed_ms": (total_ms * 100.0).round() / 100.0,
        "hf_spend_usd": 0.0,
        "apps": app_results,
    });
    let rendered = format!(
        "{}\n",
        serde_json::to_string_pretty(&summary).expect("json")
    );
    if let Some(dir) = std::env::var_os("VC_BENCH_REPORT_DIR") {
        fs::create_dir_all(&dir).expect("create results dir");
        fs::write(
            std::path::PathBuf::from(dir).join("wasi_apps_bench_v1_results.json"),
            rendered,
        )
        .expect("write benchmark report");
    }
}
