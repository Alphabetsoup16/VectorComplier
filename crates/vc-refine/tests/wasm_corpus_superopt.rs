use vc_ir::{Func, FuncSig, Instr, Module, ValType, PROGRAM_IR_VERSION};
use vc_lower_wasm::{lift_wasm_function, lower_module};
use vc_refine::{canonicalize_module, EGraphConfig};
use vc_smt::{check_equivalence, equivalence_query_smtlib, SolverBackend};
use vc_verify::{invoke_scalar_return, Limits, WasmScalar};

fn has_formal_solver() -> bool {
    ["z3", "bitwuzla"].into_iter().any(|bin| {
        std::process::Command::new(bin)
            .arg("--version")
            .output()
            .is_ok_and(|out| out.status.success())
    })
}

#[test]
fn lifts_and_superoptimizes_multi_function_and_i64_and_f32_wasm_corpus() {
    let lim = Limits {
        fuel: 50_000,
        max_wall_ms: None,
    };

    // 1. Multi-function `.wasm` DAG where helper 0 computes bloated `(x ^ y) + (x & ~x)` (= x ^ y),
    //    called twice and XOR-cancelled inside `run(a, b)`.
    let multi_fn = Module {
        program_ir_version: PROGRAM_IR_VERSION,
        export_name: "run".into(),
        imports: vec![],
        memory_pages: None,
        helpers: vec![Func {
            sig: FuncSig {
                params: vec![ValType::I32, ValType::I32],
                results: vec![ValType::I32],
            },
            locals: vec![],
            body: vec![
                Instr::LocalGet { index: 0 },
                Instr::LocalGet { index: 1 },
                Instr::I32Xor,
                Instr::LocalGet { index: 0 },
                Instr::LocalGet { index: 0 },
                Instr::I32Const { value: -1 },
                Instr::I32Xor,
                Instr::I32And,
                Instr::I32Add,
                Instr::Return,
            ],
        }],
        func: Func {
            sig: FuncSig {
                params: vec![ValType::I32, ValType::I32],
                results: vec![ValType::I32],
            },
            locals: vec![],
            body: vec![
                Instr::LocalGet { index: 0 },
                Instr::LocalGet { index: 1 },
                Instr::CallLocal { index: 0 },
                Instr::LocalGet { index: 1 },
                Instr::I32Xor, // ((a ^ b) ^ b) -> a
                Instr::Return,
            ],
        },
    };
    let wasm = lower_module(&multi_fn).expect("lower multi-fn");
    let lifted = lift_wasm_function(&wasm, Some("run")).expect("lift multi-fn");
    let rep = canonicalize_module(&lifted, EGraphConfig::default()).expect("superopt multi-fn");
    assert!(rep.helpers_empty_or_shrunk(multi_fn.func.body.len() + multi_fn.helpers[0].body.len()));
    assert_eq!(
        rep.module.func.body,
        vec![Instr::LocalGet { index: 0 }, Instr::Return]
    );
    let eq = check_equivalence(&multi_fn, &rep.module, SolverBackend::Auto).expect("z3 multi-fn");
    assert!(eq.equivalent);
    if has_formal_solver() {
        assert!(eq.proven_formal);
    }

    // 2. Real 64-bit `i64` kernel: `(p0 | p1) - (p0 & p1)` + `(wrap64(ext32s(wrap64(p0))) ^ wrap64(p0))` etc.
    //    Specifically: ((p0 | p1) + (p0 & p1)) + ((p0 & p1) + (p0 & ~p1) - p0) == p0 + p1
    let i64_bloated = Module {
        program_ir_version: PROGRAM_IR_VERSION,
        export_name: "run64".into(),
        imports: vec![],
        memory_pages: None,
        helpers: vec![],
        func: Func {
            sig: FuncSig {
                params: vec![ValType::I64, ValType::I64],
                results: vec![ValType::I64],
            },
            locals: vec![],
            body: vec![
                Instr::LocalGet { index: 0 },
                Instr::LocalGet { index: 1 },
                Instr::I64Or,
                Instr::LocalGet { index: 0 },
                Instr::LocalGet { index: 1 },
                Instr::I64And,
                Instr::I64Add,
                Instr::LocalGet { index: 0 },
                Instr::LocalGet { index: 1 },
                Instr::I64And,
                Instr::LocalGet { index: 0 },
                Instr::LocalGet { index: 1 },
                Instr::I64Const { value: -1 },
                Instr::I64Xor,
                Instr::I64And,
                Instr::I64Add,
                Instr::LocalGet { index: 0 },
                Instr::I64Sub,
                Instr::I64Add,
                Instr::Return,
            ],
        },
    };
    let wasm64 = lower_module(&i64_bloated).expect("lower i64");
    let lifted64 = lift_wasm_function(&wasm64, Some("run64")).expect("lift i64");
    let rep64 = canonicalize_module(&lifted64, EGraphConfig::default()).expect("superopt i64");
    assert!(rep64.opt_instrs < rep64.orig_instrs);
    assert_eq!(
        rep64.module.func.body,
        vec![
            Instr::LocalGet { index: 0 },
            Instr::LocalGet { index: 1 },
            Instr::I64Add,
            Instr::Return,
        ]
    );
    let opt_wasm64 = lower_module(&rep64.module).expect("lower opt64");
    match invoke_scalar_return(
        &opt_wasm64,
        "run64",
        &[WasmScalar::I64(1_000_000_000_000), WasmScalar::I64(-42)],
        lim,
    )
    .expect("invoke i64")
    {
        WasmScalar::I64(v) => assert_eq!(v, 999_999_999_958),
        other => panic!("expected i64, got {other:?}"),
    }
    if has_formal_solver() {
        let eq64 =
            check_equivalence(&i64_bloated, &rep64.module, SolverBackend::Auto).expect("z3 i64");
        assert!(eq64.equivalent && eq64.proven_formal);
    } else {
        assert!(equivalence_query_smtlib(&i64_bloated, &rep64.module).is_ok());
    }

    // 3. Mixed 32<->64 extend+wrap roundtrip + f32 constant folding
    let ext_wrap = Module {
        program_ir_version: PROGRAM_IR_VERSION,
        export_name: "wrap_round".into(),
        imports: vec![],
        memory_pages: None,
        helpers: vec![],
        func: Func {
            sig: FuncSig {
                params: vec![ValType::I32],
                results: vec![ValType::I32],
            },
            locals: vec![],
            body: vec![
                Instr::LocalGet { index: 0 },
                Instr::I64ExtendI32S,
                Instr::I32WrapI64,
                Instr::Return,
            ],
        },
    };
    let rep_ew = canonicalize_module(&ext_wrap, EGraphConfig::default()).expect("ext wrap");
    assert_eq!(
        rep_ew.module.func.body,
        vec![Instr::LocalGet { index: 0 }, Instr::Return]
    );
    if has_formal_solver() {
        assert!(
            check_equivalence(&ext_wrap, &rep_ew.module, SolverBackend::Auto)
                .expect("z3 wrap")
                .equivalent
        );
    } else {
        assert!(equivalence_query_smtlib(&ext_wrap, &rep_ew.module).is_ok());
    }

    let f32_const_fold = Module {
        program_ir_version: PROGRAM_IR_VERSION,
        export_name: "fadd_fold".into(),
        imports: vec![],
        memory_pages: None,
        helpers: vec![],
        func: Func {
            sig: FuncSig {
                params: vec![ValType::F32],
                results: vec![ValType::F32],
            },
            locals: vec![],
            body: vec![
                Instr::LocalGet { index: 0 },
                Instr::F32Const { value: 2.5 },
                Instr::F32Const { value: 1.5 },
                Instr::F32Add,
                Instr::F32Add,
                Instr::Return,
            ],
        },
    };
    let rep_f = canonicalize_module(&f32_const_fold, EGraphConfig::default()).expect("f32 fold");
    assert!(rep_f.opt_instrs < rep_f.orig_instrs);
    let wasm_f = lower_module(&rep_f.module).expect("lower opt f32");
    match invoke_scalar_return(&wasm_f, "fadd_fold", &[WasmScalar::F32(6.0)], lim)
        .expect("run opt f32")
    {
        WasmScalar::F32(v) => assert!((v - 10.0).abs() < 1e-5),
        other => panic!("expected f32, got {other:?}"),
    }

    // 4. Structured looping linear-memory kernel with redundant address + offset ops
    let mem_loop = Module {
        program_ir_version: PROGRAM_IR_VERSION,
        export_name: "sum_mem".into(),
        imports: vec![],
        memory_pages: Some(1),
        helpers: vec![],
        func: Func {
            sig: FuncSig {
                params: vec![ValType::I32],
                results: vec![ValType::I32],
            },
            locals: vec![ValType::I32, ValType::I32],
            body: vec![
                Instr::I32Const { value: 0 },
                Instr::I32Const { value: 0 },
                Instr::I32Add,
                Instr::LocalSet { index: 1 },
                Instr::I32Const { value: 0 },
                Instr::LocalSet { index: 2 },
                Instr::Loop {
                    result: None,
                    body: vec![
                        Instr::LocalGet { index: 2 },
                        Instr::LocalGet { index: 1 },
                        Instr::I32Const { value: 4 },
                        Instr::I32Mul, // strength-reduces to (<< i 2) + folds offset 8
                        Instr::I32Const { value: 8 },
                        Instr::I32Add,
                        Instr::I32Load { offset: 0 },
                        Instr::I32Add,
                        Instr::LocalSet { index: 2 },
                        Instr::LocalGet { index: 1 },
                        Instr::I32Const { value: 1 },
                        Instr::I32Add,
                        Instr::I32Const { value: 0 },
                        Instr::I32Or,
                        Instr::LocalSet { index: 1 },
                        Instr::LocalGet { index: 1 },
                        Instr::LocalGet { index: 0 },
                        Instr::I32LtS,
                        Instr::BrIf { depth: 0 },
                    ],
                },
                Instr::LocalGet { index: 2 },
                Instr::Return,
            ],
        },
    };
    let rep_mem =
        canonicalize_module(&mem_loop, EGraphConfig::default()).expect("superopt loop mem");
    assert!(rep_mem.changed && rep_mem.opt_instrs < rep_mem.orig_instrs);
    let mem_wasm_opt = lower_module(&rep_mem.module).expect("lower opt mem loop");
    let mem_wasm_orig = lower_module(&mem_loop).expect("lower orig mem loop");
    assert!(mem_wasm_opt.len() < mem_wasm_orig.len());
    let mut mem_bytes = vec![0u8; 64];
    for (idx, val) in [10i32, 20, 30, 5].into_iter().enumerate() {
        let off = 8 + idx * 4;
        mem_bytes[off..off + 4].copy_from_slice(&val.to_le_bytes());
    }
    let policy_mem = vc_verify::WasmPolicy {
        allow_imports: false,
        allow_memory: true,
        allow_tables: false,
    };
    let orig_c = vc_verify::CompiledModule::new_with_policy(
        &mem_wasm_orig,
        policy_mem,
        vc_verify::CompileLimits::default(),
    )
    .unwrap();
    let opt_c = vc_verify::CompiledModule::new_with_policy(
        &mem_wasm_opt,
        policy_mem,
        vc_verify::CompileLimits::default(),
    )
    .unwrap();
    let (v_orig, _) = orig_c
        .invoke_i32_with_memory("sum_mem", &[4], &mem_bytes, lim, None)
        .unwrap();
    let (v_opt, _) = opt_c
        .invoke_i32_with_memory("sum_mem", &[4], &mem_bytes, lim, None)
        .unwrap();
    assert_eq!(v_orig, 65);
    assert_eq!(v_opt, 65);
}

trait ShrunkExt {
    fn helpers_empty_or_shrunk(&self, orig_total: usize) -> bool;
}
impl ShrunkExt for vc_refine::CanonicalizeReport {
    fn helpers_empty_or_shrunk(&self, orig_total: usize) -> bool {
        self.module.helpers.is_empty() && self.opt_instrs < orig_total
    }
}
