use std::process::Command;

use serde_json::Value;
use vc_ir::{Func, FuncSig, Instr, Module, ValType, PROGRAM_IR_VERSION};
use vc_lower_wasm::lower_module;

fn vectorc_bin() -> &'static str {
    env!("CARGO_BIN_EXE_vectorc")
}

#[test]
fn certify_wasm_superoptimizes_z3_proves_and_emits_verifiable_receipts() {
    let tmp = std::env::temp_dir().join(format!("vc-certify-wasm-test-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&tmp);
    std::fs::create_dir_all(&tmp).expect("create temp dir");

    let key_path = tmp.join("receipt.key");
    std::fs::write(&key_path, "0123456789abcdef0123456789abcdef\n").expect("write key");

    // Module 1: bloated f64 soft clip with double negation (`neg(neg(abs(x)))`).
    let f64_mod = Module {
        program_ir_version: PROGRAM_IR_VERSION,
        export_name: "f64_soft_clip".into(),
        imports: vec![],
        memory_pages: None,
        helpers: vec![],
        func: Func {
            sig: FuncSig {
                params: vec![ValType::F64],
                results: vec![ValType::F64],
            },
            locals: vec![],
            body: vec![
                Instr::LocalGet { index: 0 },
                Instr::LocalGet { index: 0 },
                Instr::F64Abs,
                Instr::F64Neg,
                Instr::F64Neg,
                Instr::F64Const { value: 1.0 },
                Instr::F64Add,
                Instr::F64Div,
                Instr::Return,
            ],
        },
    };
    let f64_wasm_in = tmp.join("f64_soft_clip_in.wasm");
    let f64_wasm_bytes = lower_module(&f64_mod).expect("lower f64 mod");
    std::fs::write(&f64_wasm_in, &f64_wasm_bytes).expect("write f64 wasm");

    let out_dir = tmp.join("certified");
    let cert_out = Command::new(vectorc_bin())
        .env("VECTORC_RECEIPT_KEY_FILE", &key_path)
        .args([
            "certify-wasm",
            "-i",
            f64_wasm_in.to_str().unwrap(),
            "--all-exports",
            "--out-dir",
            out_dir.to_str().unwrap(),
            "--solver",
            "z3",
            "--receipts",
            "--json",
        ])
        .output()
        .expect("run vectorc certify-wasm");
    assert!(
        cert_out.status.success(),
        "certify-wasm failed: stderr={}",
        String::from_utf8_lossy(&cert_out.stderr)
    );

    let report: Value = serde_json::from_slice(&cert_out.stdout).expect("parse certify-wasm json");
    assert_eq!(report["ok"], true);
    assert_eq!(report["certified"], 1);
    assert_eq!(report["formal_proven"], 1);
    assert_eq!(report["failed"], 0);
    assert!(
        report["exports"][0]["opt_instrs"].as_u64().unwrap()
            < report["exports"][0]["orig_instrs"].as_u64().unwrap(),
        "expected f64 double negation to be eliminated: {report}"
    );

    let cert_wasm = out_dir.join("f64_soft_clip.wasm");
    let cert_receipt = out_dir.join("f64_soft_clip.vcreceipt.json");
    assert!(cert_wasm.is_file());
    assert!(cert_receipt.is_file());

    let verify_ok = Command::new(vectorc_bin())
        .env("VECTORC_RECEIPT_KEY_FILE", &key_path)
        .args([
            "verify-receipt",
            "--receipt",
            cert_receipt.to_str().unwrap(),
            "--wasm",
            cert_wasm.to_str().unwrap(),
            "--key-file",
            key_path.to_str().unwrap(),
        ])
        .output()
        .expect("run verify-receipt");
    assert!(verify_ok.status.success());

    // Tamper 1 byte in certified wasm -> verify-receipt must fail closed.
    let mut tampered = std::fs::read(&cert_wasm).expect("read certified wasm");
    if let Some(last) = tampered.last_mut() {
        *last ^= 0x01;
    }
    let tampered_wasm = tmp.join("tampered.wasm");
    std::fs::write(&tampered_wasm, &tampered).expect("write tampered wasm");
    let verify_bad = Command::new(vectorc_bin())
        .env("VECTORC_RECEIPT_KEY_FILE", &key_path)
        .args([
            "verify-receipt",
            "--receipt",
            cert_receipt.to_str().unwrap(),
            "--wasm",
            tampered_wasm.to_str().unwrap(),
            "--key-file",
            key_path.to_str().unwrap(),
        ])
        .output()
        .expect("run verify-receipt on tampered wasm");
    assert!(!verify_bad.status.success());

    let _ = std::fs::remove_dir_all(&tmp);
}
