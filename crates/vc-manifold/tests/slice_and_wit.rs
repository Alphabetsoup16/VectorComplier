use std::path::PathBuf;

use base64::{engine::general_purpose::STANDARD as BASE64_STD, Engine as _};
use serde::Deserialize;
use serde_json::{json, Value};
use vc_link::{parse_wit_str, WitType};
use vc_manifold::{ManifoldConfig, ManifoldEngine};
use vc_verify::{CompiledComponent, ComponentArg, Limits, WasmScalar};

#[derive(Debug, Deserialize)]
struct SliceSuite {
    schema_version: u32,
    name: String,
    task_count: usize,
    tasks: Vec<SliceTask>,
}

#[derive(Debug, Deserialize)]
struct SliceTask {
    id: String,
    param_types: Vec<String>,
    result_type: String,
    memory_pages: Option<u32>,
    helpers: Option<Vec<Value>>,
    token_names: Vec<String>,
    typed_cases: Vec<Value>,
    wit: Option<WitSpec>,
}

#[derive(Debug, Deserialize)]
struct WitSpec {
    package: String,
    interface: String,
    slice_params: Vec<Value>,
    expect_substrings: Vec<String>,
}

fn repo_root() -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../..")
}

#[test]
fn slice_bench_v1_and_component_wit_roundtrip_all_16_tasks() {
    let raw = std::fs::read_to_string(repo_root().join("benchmarks/slice_bench_v1/suite.json"))
        .expect("read SliceBench_v1 suite");
    let suite: SliceSuite = serde_json::from_str(&raw).expect("parse SliceBench_v1 suite");
    assert_eq!(suite.schema_version, 1);
    assert_eq!(suite.name, "SliceBench_v1");
    assert_eq!(suite.task_count, 16);
    assert_eq!(suite.tasks.len(), 16);

    let eng = ManifoldEngine::new(ManifoldConfig::default());

    for task in &suite.tasks {
        let mut mask_args = json!({
            "mode": "typed_wasm",
            "param_types": task.param_types,
            "result_type": task.result_type,
            "prefix_names": task.token_names,
            "decode": true,
            "max_body_tokens": 16,
        });
        if task.memory_pages.is_some() {
            mask_args["allow_memory"] = json!(true);
        }
        if let Some(ref helpers) = task.helpers {
            let sigs: Vec<Value> = helpers
                .iter()
                .filter_map(|h| h.get("sig").cloned())
                .collect();
            mask_args["helpers"] = json!(sigs);
        }
        let decoded = eng
            .execute("manifold_mask", mask_args)
            .unwrap_or_else(|e| panic!("manifold_mask failed on {}: {}", task.id, e.message));
        let mut module_val = decoded.structured["module"].clone();
        if let Some(ref helpers) = task.helpers {
            module_val["helpers"] = json!(helpers);
        }

        // Verify `manifold_synth` validates `candidate_ir` against every `typed_cases` row
        // including `memory_hex` and `expect_memory_hex`.
        let mut synth_args = json!({
            "typed_cases": task.typed_cases,
            "param_types": task.param_types,
            "result_type": task.result_type,
            "candidate_ir": module_val,
            "effort": "fast",
            "compact": true,
        });
        if let Some(pages) = task.memory_pages {
            synth_args["memory_pages"] = json!(pages);
        }
        if let Some(ref helpers) = task.helpers {
            synth_args["helpers"] = json!(helpers);
        }
        let synth_out = eng
            .execute("manifold_synth", synth_args)
            .unwrap_or_else(|e| panic!("manifold_synth failed on {}: {}", task.id, e.message));
        assert_eq!(synth_out.structured["ok"], json!(true), "task {}", task.id);
        assert_eq!(
            synth_out.structured["cases_passed"],
            json!(task.typed_cases.len()),
            "task {} passed != total",
            task.id
        );

        // Execute every case individually via `manifold_run` with memory readback & verification.
        for (cidx, case) in task.typed_cases.iter().enumerate() {
            let mut run_args = json!({
                "ir": module_val,
                "typed_args": case["args"],
                "expect_scalar": case["expect"],
                "memory_hex": case["memory_hex"],
            });
            if let Some(exp_mem) = case.get("expect_memory_hex").and_then(Value::as_str) {
                run_args["expect_memory_hex"] = json!(exp_mem);
                run_args["read_memory_len"] = json!((exp_mem.len() / 2).max(1));
            }
            let run_out = eng.execute("manifold_run", run_args).unwrap_or_else(|e| {
                panic!(
                    "manifold_run failed on {}[{}]: {}",
                    task.id, cidx, e.message
                )
            });
            assert_eq!(run_out.structured["ok"], json!(true));
            assert_eq!(run_out.structured["result_scalar"], case["expect"]);
            if let Some(exp_mem) = case.get("expect_memory_hex").and_then(Value::as_str) {
                assert_eq!(
                    run_out.structured["matched_expect"],
                    json!(true),
                    "memory mismatch on {}[{}]",
                    task.id,
                    cidx
                );
                let out_hex = run_out.structured["memory_out_hex"]
                    .as_str()
                    .expect("memory_out_hex");
                assert!(
                    out_hex.starts_with(exp_mem),
                    "{}[{}]: memory `{out_hex}` does not start with `{exp_mem}`",
                    task.id,
                    cidx
                );
            }
        }

        // Verify Component Model WIT emission and roundtrip parsing when specified.
        if let Some(ref wit_spec) = task.wit {
            let wit_out = eng
                .execute(
                    "manifold_link",
                    json!({
                        "action": "emit_wit",
                        "ir": module_val,
                        "package": wit_spec.package,
                        "interface": wit_spec.interface,
                        "slice_params": wit_spec.slice_params,
                    }),
                )
                .unwrap_or_else(|e| panic!("emit_wit failed on {}: {}", task.id, e.message));
            assert_eq!(wit_out.structured["ok"], json!(true));
            let wit_txt = wit_out.structured["wit"].as_str().expect("wit string");
            for sub in &wit_spec.expect_substrings {
                assert!(
                    wit_txt.contains(sub),
                    "task {} emitted WIT missing `{sub}`:\n{wit_txt}",
                    task.id
                );
            }
            let parsed = parse_wit_str(wit_txt, "test");
            assert_eq!(
                parsed.len(),
                1,
                "expected 1 parsed WIT export in:\n{wit_txt}"
            );
            assert!(parsed[0].needs_memory);
            assert!(matches!(parsed[0].wit_params[0].wit_type, WitType::List(_)));
        }
    }

    // Negative fail-closed test on `expect_memory_hex` mismatch.
    let task5 = &suite.tasks[4];
    let decoded5 = eng
        .execute(
            "manifold_mask",
            json!({
                "mode": "typed_wasm",
                "param_types": task5.param_types,
                "result_type": task5.result_type,
                "allow_memory": true,
                "prefix_names": task5.token_names,
                "decode": true,
            }),
        )
        .expect("decode task5");
    let bad_run = eng.execute(
        "manifold_run",
        json!({
            "ir": decoded5.structured["module"],
            "typed_args": [{"type": "i32", "value": 0}, {"type": "i32", "value": 42}],
            "memory_hex": "11223344",
            "expect_memory_hex": "99999999",
        }),
    );
    assert!(
        bad_run.is_err(),
        "mismatched expect_memory_hex must fail closed"
    );

    // Component Model `record` + `string` + `list<u8>` WIT emission sanity check.
    let record_wit = eng
        .execute(
            "manifold_link",
            json!({
                "action": "emit_wit",
                "ir": decoded5.structured["module"],
                "package": "vectorcompiler:component@0.4.0",
                "interface": "codec",
                "slice_params": [{"index": 0, "wit_type": "string"}],
            }),
        )
        .expect("emit string WIT");
    let wit_str = record_wit.structured["wit"].as_str().expect("wit text");
    assert!(wit_str.contains("string"));
    let parsed_str = parse_wit_str(wit_str, "component");
    assert_eq!(parsed_str.len(), 1);

    // Track 3: True WebAssembly Component Model binaries (`emit_component` + `cabi_realloc`)
    // verified live through Wasmtime Canonical ABI runtime.
    let check_component = |label: &str,
                           ir: &Value,
                           slice_params: Option<Value>,
                           expect_realloc: bool,
                           live_args: &[ComponentArg],
                           expect_out: WasmScalar| {
        let out_path = std::env::temp_dir().join(format!(
            "vc_emit_comp_{}_{}.component.wasm",
            std::process::id(),
            label
        ));
        let mut req = json!({
            "action": "emit_component",
            "ir": ir,
            "package": "vectorcompiler:component@0.5.0",
            "interface": "codec",
            "output_component": out_path.to_string_lossy(),
            "verify_component": true,
        });
        if let Some(sp) = slice_params {
            req["slice_params"] = sp;
        }
        let comp_res = eng.execute("manifold_link", req).expect("emit_component");
        assert_eq!(comp_res.structured["ok"], true, "{label} ok");
        assert_eq!(
            comp_res.structured["action"], "emit_component",
            "{label} action"
        );
        assert_eq!(
            comp_res.structured["cabi_realloc"], expect_realloc,
            "{label} cabi_realloc"
        );
        assert_eq!(
            comp_res.structured["component_verified"], true,
            "{label} component_verified"
        );
        let cbytes = comp_res.structured["component_bytes"]
            .as_u64()
            .expect("component_bytes") as usize;
        assert!(cbytes > 8, "{label} component_bytes > 8");
        let b64 = comp_res.structured["component_b64"]
            .as_str()
            .expect("component_b64");
        let decoded_comp = BASE64_STD.decode(b64).expect("decode component_b64");
        assert_eq!(decoded_comp.len(), cbytes, "{label} decoded len");
        assert_eq!(
            &decoded_comp[..8],
            b"\0asm\x0d\0\x01\0",
            "{label} Component Model magic/version"
        );
        let sha = comp_res.structured["sha256"]
            .as_str()
            .expect("component sha256");
        assert_eq!(sha.len(), 64, "{label} sha256 hex length");
        assert!(
            !comp_res.structured["wit"].as_str().unwrap_or("").is_empty(),
            "{label} wit text"
        );
        let written = std::fs::read(&out_path).expect("read output_component");
        assert_eq!(written, decoded_comp, "{label} file bytes match base64");
        let _ = std::fs::remove_file(&out_path);

        let compiled = CompiledComponent::new(&decoded_comp).expect("compile component live");
        let (got_val, _) = compiled
            .invoke("run", live_args, Limits::default())
            .expect("invoke live component");
        assert_eq!(got_val, expect_out, "{label} live Canonical ABI output");
    };

    // 1. Scalar component (`cabi_realloc == false`)
    let scalar_mod = eng
        .execute(
            "manifold_mask",
            json!({
                "mode": "typed_wasm",
                "param_types": ["i32", "i32"],
                "result_type": "i32",
                "prefix_names": ["local_get_0", "local_get_1", "i32_add", "return"],
                "decode": true,
            }),
        )
        .expect("decode scalar add");
    check_component(
        "scalar",
        &scalar_mod.structured["module"],
        None,
        false,
        &[ComponentArg::S32(40), ComponentArg::S32(2)],
        WasmScalar::I32(42),
    );

    // 2. String component (`cabi_realloc == true`, task5 stores `len` at `ptr` and reads it back)
    check_component(
        "string",
        &decoded5.structured["module"],
        Some(json!([{"index": 0, "wit_type": "string"}])),
        true,
        &[ComponentArg::String("Hello!".into())],
        WasmScalar::I32(6),
    );

    // 3. `list<u8>` & `list<s64>` SliceBench components (`cabi_realloc == true`)
    for (idx, expected_sub, live_args, expect_out) in [
        (
            14usize,
            "list<u8>",
            vec![ComponentArg::ListU8(vec![0xAB, 0x10, 0x20])],
            WasmScalar::I32(0xAE),
        ),
        (
            15usize,
            "list<s64>",
            vec![ComponentArg::ListS64(vec![100_000_000_000, 9])],
            WasmScalar::I64(100_000_000_000),
        ),
    ] {
        let task = &suite.tasks[idx];
        let dec = eng
            .execute(
                "manifold_mask",
                json!({
                    "mode": "typed_wasm",
                    "param_types": task.param_types,
                    "result_type": task.result_type,
                    "allow_memory": task.memory_pages.is_some(),
                    "prefix_names": task.token_names,
                    "decode": true,
                    "max_body_tokens": 16,
                }),
            )
            .expect("decode slice task for component");
        check_component(
            &task.id,
            &dec.structured["module"],
            Some(json!([{"index": 0, "wit_type": expected_sub}])),
            true,
            &live_args,
            expect_out,
        );
    }
    assert_eq!(parsed_str[0].wit_params[0].wit_type, WitType::String);
    assert!(parsed_str[0].needs_memory);
}
