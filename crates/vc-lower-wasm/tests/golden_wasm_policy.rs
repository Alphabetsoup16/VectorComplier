//! First-party lowered Wasm must satisfy the default untrusted policy.

use std::path::PathBuf;

use vc_ir::Module;
use vc_lower_wasm::lower_module;
use vc_verify::{check_wasm_policy, CompiledModule, WasmPolicy};

fn repo_root() -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../..")
}

#[allow(clippy::expect_used)]
fn load_vcir(rel: &str) -> Module {
    let path = repo_root().join(rel);
    let bytes = std::fs::read(&path).expect("read vcir");
    Module::parse_json_slice(&bytes).expect("parse vcir")
}

#[test]
fn lowered_add_passes_default_policy_and_compiles() {
    let wasm = lower_module(&load_vcir("benchmarks/programs/add.vcir")).expect("lower add");
    check_wasm_policy(&wasm, WasmPolicy::default()).expect("policy scan");
    CompiledModule::new(&wasm).expect("compile");
}

#[test]
fn lowered_mul_passes_default_policy_and_compiles() {
    let wasm = lower_module(&load_vcir("benchmarks/programs/mul.vcir")).expect("lower mul");
    check_wasm_policy(&wasm, WasmPolicy::default()).expect("policy scan");
    CompiledModule::new(&wasm).expect("compile");
}

#[test]
fn lowered_max_f32_passes_default_policy_and_compiles() {
    let wasm = lower_module(&load_vcir("benchmarks/programs/max_f32.vcir")).expect("lower max_f32");
    check_wasm_policy(&wasm, WasmPolicy::default()).expect("policy scan");
    CompiledModule::new(&wasm).expect("compile");
}

#[test]
fn lowered_import_call_executes_under_host_allowlist() {
    use vc_ir::{Func, FuncSig, ImportDecl, Instr, ValType, PROGRAM_IR_VERSION};
    use vc_verify::{CompileLimits, HostRegistry, Limits};

    let m = Module {
        program_ir_version: PROGRAM_IR_VERSION,
        export_name: "run".into(),
        imports: vec![ImportDecl {
            module: "std.bits".into(),
            name: "popcnt".into(),
            sig: FuncSig {
                params: vec![ValType::I32],
                results: vec![ValType::I32],
            },
        }],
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
                Instr::I32Xor,
                Instr::CallImport { index: 0 },
                Instr::Return,
            ],
        },
    };
    let wasm = lower_module(&m).expect("lower import module");
    // Strict default policy must still reject imports.
    assert!(check_wasm_policy(&wasm, WasmPolicy::default()).is_err());

    let reg = HostRegistry::builtin_std()
        .allow_only(&[("std.bits".into(), "popcnt".into())])
        .unwrap();
    let policy = WasmPolicy {
        allow_imports: true,
        allow_memory: false,
        allow_tables: false,
    };
    let compiled =
        CompiledModule::new_with_host(&wasm, policy, CompileLimits::default(), &reg).unwrap();
    assert_eq!(
        compiled
            .invoke_i32_return_with_host("run", &[0b1100, 0b0101], Limits::default(), &reg)
            .unwrap(),
        2
    );
}
