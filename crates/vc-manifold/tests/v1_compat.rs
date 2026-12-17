//! Frozen v1.0.0 backward-compatibility contract tests.
//!
//! Locks Program IR v2 serialization, the 7 consolidated MCP tool schemas, the compact token
//! shorthand grammar (including unsigned shifts/comparisons), and detached receipt signing &
//! fail-closed verification for both legacy HMAC-SHA256 and `DSSEv1` Ed25519 envelopes.

#![forbid(unsafe_code)]

use std::fs;
use std::path::PathBuf;
use std::time::{SystemTime, UNIX_EPOCH};

use anyhow::{ensure, Context, Result};
use serde_json::{json, Value};
use vc_ir::tokens::parse_token_shorthand;
use vc_ir::{validate_module, Module};
use vc_lower_wasm::lower_module;
use vc_manifold::schema::tool_catalog;
use vc_manifold::{ManifoldConfig, ManifoldEngine};
use vc_verify::{generate_ed25519_keypair, CompileLimits, CompiledModule, Limits, WasmPolicy};

fn unique_temp_dir(tag: &str) -> Result<PathBuf> {
    let nanos = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map_or(0u128, |d| d.as_nanos());
    let dir =
        std::env::temp_dir().join(format!("vc-v1-compat-{tag}-{}-{nanos}", std::process::id()));
    fs::create_dir_all(&dir)?;
    Ok(dir)
}

#[test]
fn v1_program_ir_v2_schema_roundtrip() -> Result<()> {
    let samples = [
        json!({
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
        }),
        json!({
            "program_ir_version": 2,
            "export_name": "run",
            "func": {
                "sig": {"params": ["i64", "f32", "f64"], "results": ["f64"]},
                "locals": ["i32"],
                "body": [
                    {"op": "local_get", "index": 0},
                    {"op": "i32_wrap_i64"},
                    {"op": "local_set", "index": 3},
                    {"op": "local_get", "index": 1},
                    {"op": "local_get", "index": 1},
                    {"op": "f32_lt"},
                    {"op": "if_else", "result": "f64",
                        "then_body": [{"op": "f64_const", "value": 1.0}],
                        "else_body": [{"op": "local_get", "index": 2}]
                    },
                    {"op": "return"}
                ]
            }
        }),
        json!({
            "program_ir_version": 2,
            "export_name": "run",
            "memory_pages": 1,
            "helpers": [{
                "sig": {"params": ["i32"], "results": ["i32"]},
                "locals": [],
                "body": [
                    {"op": "local_get", "index": 0},
                    {"op": "i32_const", "value": 1},
                    {"op": "i32_add"},
                    {"op": "return"}
                ]
            }],
            "func": {
                "sig": {"params": ["i32"], "results": ["i32"]},
                "locals": [],
                "body": [
                    {"op": "i32_const", "value": 0},
                    {"op": "local_get", "index": 0},
                    {"op": "call_local", "index": 0},
                    {"op": "i32_store", "offset": 0},
                    {"op": "i32_const", "value": 0},
                    {"op": "i32_load", "offset": 0},
                    {"op": "return"}
                ]
            }
        }),
    ];

    for (idx, val) in samples.iter().enumerate() {
        let m: Module =
            serde_json::from_value(val.clone()).with_context(|| format!("decode sample {idx}"))?;
        validate_module(&m).with_context(|| format!("validate sample {idx}"))?;
        let re_json = serde_json::to_value(&m)?;
        let m2: Module = serde_json::from_value(re_json)?;
        ensure!(m == m2, "round-trip mismatch at sample {idx}");
        let wasm = lower_module(&m).with_context(|| format!("lower sample {idx}"))?;
        ensure!(!wasm.is_empty(), "empty wasm at sample {idx}");
    }
    Ok(())
}

#[test]
fn v1_exact_seven_mcp_tools_and_schemas_frozen() -> Result<()> {
    let specs = tool_catalog();
    let names: Vec<&str> = specs.iter().map(|s| s.name).collect();
    ensure!(
        names
            == vec![
                "manifold_synth",
                "manifold_superopt",
                "manifold_verify",
                "manifold_decompile",
                "manifold_run",
                "manifold_link",
                "manifold_mask",
            ],
        "frozen v1.0.0 MCP tool catalog drifted: {names:?}"
    );
    for s in &specs {
        ensure!(
            s.input_schema.get("additionalProperties") == Some(&Value::Bool(false)),
            "{} must reject unknown properties",
            s.name
        );
        ensure!(
            s.output_schema
                .get("properties")
                .and_then(|p| p.get("ok"))
                .is_some(),
            "{} missing output `ok` property",
            s.name
        );
    }
    let verify = specs
        .iter()
        .find(|s| s.name == "manifold_verify")
        .context("missing manifold_verify")?;
    let v_props = verify
        .input_schema
        .get("properties")
        .and_then(Value::as_object)
        .context("verify properties")?;
    ensure!(v_props.contains_key("public_key"));
    ensure!(v_props.contains_key("signing_key_file"));
    ensure!(v_props.contains_key("key_file"));
    ensure!(v_props.contains_key("receipt_path"));
    let v_out = verify
        .output_schema
        .get("properties")
        .and_then(Value::as_object)
        .context("verify output properties")?;
    ensure!(v_out.contains_key("signature_scheme"));
    Ok(())
}

#[test]
fn v1_shorthand_grammar_including_unsigned_ops_frozen() -> Result<()> {
    let cases: [(&str, usize, [i32; 2], i32); 5] = [
        ("arg0 arg1 add ret", 2, [17, 25], 42),
        (
            "arg0 arg1 shl arg0 0 arg1 sub shr_u or ret",
            2,
            [16, 33],
            32,
        ),
        ("arg0 arg1 >>> ret", 2, [-2, 1], 0x7fff_ffff),
        ("arg0 arg1 lt_u ret", 2, [1, -1], 1),
        ("arg0 arg1 gt_u ret", 2, [-1, 1], 1),
    ];
    for (tok_str, n_params, args, expected) in cases {
        let m = parse_token_shorthand(tok_str, n_params)
            .with_context(|| format!("parse `{tok_str}`"))?;
        validate_module(&m)?;
        let wasm = lower_module(&m)?;
        let cm = CompiledModule::new_with_policy(
            &wasm,
            WasmPolicy::default(),
            CompileLimits::default(),
        )?;
        let got = cm.invoke_i32_return(
            "run",
            &args[..n_params],
            Limits {
                fuel: 50_000,
                max_wall_ms: None,
            },
        )?;
        ensure!(got == expected, "`{tok_str}` returned {got} != {expected}");
    }
    Ok(())
}

#[test]
fn v1_golden_hmac_and_dsse_ed25519_receipts_roundtrip_and_fail_closed() -> Result<()> {
    let dir = unique_temp_dir("receipts")?;
    let eng = ManifoldEngine::new(ManifoldConfig::default());

    let (sk_hex, pk_hex) = generate_ed25519_keypair()?;
    let (_other_sk, other_pk_hex) = generate_ed25519_keypair()?;
    let sk_file = dir.join("ed25519.key");
    let pk_file = dir.join("ed25519.pub");
    let hmac_key_file = dir.join("hmac.key");
    fs::write(&sk_file, format!("{sk_hex}\n"))?;
    fs::write(&pk_file, format!("{pk_hex}\n"))?;
    fs::write(
        &hmac_key_file,
        "00112233445566778899aabbccddeeff00112233445566778899aabbccddeeff\n",
    )?;

    let ref_ir = json!({
        "program_ir_version": 2,
        "export_name": "run",
        "func": {
            "sig": {"params": ["i32", "i32"], "results": ["i32"]},
            "locals": [],
            "body": [
                {"op": "local_get", "index": 0},
                {"op": "local_get", "index": 1},
                {"op": "i32_xor"},
                {"op": "return"}
            ]
        }
    });

    // 1. Ed25519 DSSEv1 receipt emission & verification (both inline `public_key` and `key_file`)
    let wasm_dsse = dir.join("xor_dsse.wasm");
    let rec_dsse = dir.join("xor_dsse.vcreceipt.json");
    let syn_dsse = eng.execute(
        "manifold_synth",
        json!({
            "io": "0,0->0; 3,5->6; -1,1->-2",
            "candidate_tokens": "arg0 arg1 xor ret",
            "ref_ir": ref_ir,
            "solver": "z3",
            "output_wasm": wasm_dsse,
            "receipt_out": rec_dsse,
            "signing_key_file": sk_file,
            "compact": true
        }),
    )?;
    ensure!(syn_dsse.structured["ok"] == true);
    let dsse_json: Value = serde_json::from_str(&fs::read_to_string(&rec_dsse)?)?;
    ensure!(
        dsse_json.get("payloadType").and_then(Value::as_str)
            == Some("application/vnd.vectorcompiler.receipt+json")
    );

    let v_inline = eng.execute(
        "manifold_verify",
        json!({
            "receipt_path": rec_dsse,
            "wasm_path": wasm_dsse,
            "public_key": pk_hex,
        }),
    )?;
    ensure!(v_inline.structured["ok"] == true);
    ensure!(v_inline.structured["signature_scheme"] == "dsse-ed25519");

    let v_pubfile = eng.execute(
        "manifold_verify",
        json!({
            "receipt_path": rec_dsse,
            "wasm_path": wasm_dsse,
            "key_file": pk_file,
        }),
    )?;
    ensure!(v_pubfile.structured["ok"] == true);

    // Wrong public key rejects
    let wrong_pk = eng.execute(
        "manifold_verify",
        json!({
            "receipt_path": rec_dsse,
            "wasm_path": wasm_dsse,
            "public_key": other_pk_hex,
        }),
    );
    ensure!(wrong_pk.is_err(), "wrong Ed25519 public key must reject");

    // 1-byte tampered wasm rejects
    let mut bad_wasm = fs::read(&wasm_dsse)?;
    if let Some(last) = bad_wasm.last_mut() {
        *last ^= 0x01;
    }
    let bad_wasm_path = dir.join("xor_bad.wasm");
    fs::write(&bad_wasm_path, &bad_wasm)?;
    let bad_wasm_res = eng.execute(
        "manifold_verify",
        json!({
            "receipt_path": rec_dsse,
            "wasm_path": bad_wasm_path,
            "public_key": pk_hex,
        }),
    );
    ensure!(bad_wasm_res.is_err(), "tampered wasm must reject");

    // 2. Legacy HMAC-SHA256 receipt emission & verification via key_file
    let wasm_hmac = dir.join("xor_hmac.wasm");
    let rec_hmac = dir.join("xor_hmac.vcreceipt.json");
    let prev_env = std::env::var_os("VECTORC_RECEIPT_KEY_FILE");
    std::env::set_var("VECTORC_RECEIPT_KEY_FILE", &hmac_key_file);
    let syn_hmac = eng.execute(
        "manifold_synth",
        json!({
            "io": "0,0->0; 3,5->6; -1,1->-2",
            "candidate_tokens": "arg0 arg1 xor ret",
            "ref_ir": ref_ir,
            "solver": "z3",
            "output_wasm": wasm_hmac,
            "receipt_out": rec_hmac,
            "compact": true
        }),
    );
    if let Some(v) = prev_env {
        std::env::set_var("VECTORC_RECEIPT_KEY_FILE", v);
    } else {
        std::env::remove_var("VECTORC_RECEIPT_KEY_FILE");
    }
    let syn_hmac = syn_hmac?;
    ensure!(syn_hmac.structured["ok"] == true);
    let v_hmac = eng.execute(
        "manifold_verify",
        json!({
            "receipt_path": rec_hmac,
            "wasm_path": wasm_hmac,
            "key_file": hmac_key_file,
        }),
    )?;
    ensure!(v_hmac.structured["ok"] == true);
    ensure!(v_hmac.structured["signature_scheme"] == "hmac-sha256");

    let _ = fs::remove_dir_all(&dir);
    Ok(())
}
