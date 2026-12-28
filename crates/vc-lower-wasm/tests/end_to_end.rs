use std::path::PathBuf;

#[test]
fn lower_and_invoke_add_fixture() {
    let manifest_dir = PathBuf::from(env!("CARGO_MANIFEST_DIR"));
    let path = manifest_dir.join("../../benchmarks/programs/add.vcir");
    let raw = std::fs::read_to_string(&path).expect("read fixture");
    let module: vc_ir::Module = serde_json::from_str(&raw).expect("parse JSON IR");
    let wasm = vc_lower_wasm::lower_module(&module).expect("lower");

    let got = vc_verify::invoke_i32_return(
        &wasm,
        "run",
        &[40, 2],
        vc_verify::Limits {
            fuel: 100_000,
            max_wall_ms: None,
        },
    )
    .expect("invoke");
    assert_eq!(got, 42);
}

#[test]
fn lower_and_invoke_mul_fixture() {
    let manifest_dir = PathBuf::from(env!("CARGO_MANIFEST_DIR"));
    let path = manifest_dir.join("../../benchmarks/programs/mul.vcir");
    let raw = std::fs::read_to_string(&path).expect("read fixture");
    let module: vc_ir::Module = serde_json::from_str(&raw).expect("parse JSON IR");
    let wasm = vc_lower_wasm::lower_module(&module).expect("lower");

    let got = vc_verify::invoke_i32_return(
        &wasm,
        "run",
        &[6, 7],
        vc_verify::Limits {
            fuel: 100_000,
            max_wall_ms: None,
        },
    )
    .expect("invoke");
    assert_eq!(got, 42);
}

#[test]
fn lower_and_invoke_max_f32_fixture() {
    let manifest_dir = PathBuf::from(env!("CARGO_MANIFEST_DIR"));
    let path = manifest_dir.join("../../benchmarks/programs/max_f32.vcir");
    let raw = std::fs::read_to_string(&path).expect("read fixture");
    let module: vc_ir::Module = serde_json::from_str(&raw).expect("parse JSON IR");
    let wasm = vc_lower_wasm::lower_module(&module).expect("lower");

    let lim = vc_verify::Limits {
        fuel: 100_000,
        max_wall_ms: None,
    };

    match vc_verify::invoke_scalar_return(
        &wasm,
        "run",
        &[
            vc_verify::WasmScalar::F32(3.0),
            vc_verify::WasmScalar::F32(5.0),
        ],
        lim,
    )
    .expect("invoke")
    {
        vc_verify::WasmScalar::F32(v) => assert!((v - 5.0).abs() < 1e-5),
        other => panic!("expected f32 result, got {other:?}"),
    }

    match vc_verify::invoke_scalar_return(
        &wasm,
        "run",
        &[
            vc_verify::WasmScalar::F32(2.0),
            vc_verify::WasmScalar::F32(1.0),
        ],
        lim,
    )
    .expect("invoke")
    {
        vc_verify::WasmScalar::F32(v) => assert!((v - 2.0).abs() < 1e-5),
        other => panic!("expected f32 result, got {other:?}"),
    }
}

#[test]
fn lower_memory_loop_execute_and_lift_roundtrip() {
    use vc_ir::{Func, FuncSig, Instr, Module, ValType, PROGRAM_IR_VERSION};
    // Sums `count` i32 elements starting at byte address 0, stores result at byte offset 64,
    // and returns the sum.
    let module = Module {
        program_ir_version: PROGRAM_IR_VERSION,
        export_name: "sum_mem".to_string(),
        imports: vec![],
        memory_pages: Some(1),
        helpers: vec![],
        func: Func {
            sig: FuncSig {
                params: vec![ValType::I32], // count
                results: vec![ValType::I32],
            },
            locals: vec![ValType::I32, ValType::I32], // local 1 = idx, local 2 = acc
            body: vec![
                Instr::I32Const { value: 0 },
                Instr::LocalSet { index: 1 },
                Instr::I32Const { value: 0 },
                Instr::LocalSet { index: 2 },
                Instr::Loop {
                    result: None,
                    body: vec![
                        Instr::LocalGet { index: 1 },
                        Instr::LocalGet { index: 0 },
                        Instr::I32LtS,
                        Instr::IfElse {
                            result: None,
                            then_body: vec![
                                Instr::LocalGet { index: 2 },
                                Instr::LocalGet { index: 1 },
                                Instr::I32Const { value: 4 },
                                Instr::I32Mul,
                                Instr::I32Load { offset: 0 },
                                Instr::I32Add,
                                Instr::LocalSet { index: 2 },
                                Instr::LocalGet { index: 1 },
                                Instr::I32Const { value: 1 },
                                Instr::I32Add,
                                Instr::LocalSet { index: 1 },
                                Instr::Br { depth: 1 },
                            ],
                            else_body: vec![],
                        },
                    ],
                },
                Instr::I32Const { value: 64 },
                Instr::LocalGet { index: 2 },
                Instr::I32Store { offset: 0 },
                Instr::LocalGet { index: 2 },
                Instr::Return,
            ],
        },
    };
    vc_ir::validate_module(&module).expect("valid looping memory module");
    let wasm = vc_lower_wasm::lower_module(&module).expect("lower looping memory module");

    let mut init_mem = vec![0u8; 128];
    for (i, val) in [10i32, 20, -3, 15].into_iter().enumerate() {
        init_mem[i * 4..(i + 1) * 4].copy_from_slice(&val.to_le_bytes());
    }
    let lim = vc_verify::Limits {
        fuel: 100_000,
        max_wall_ms: None,
    };
    let policy = vc_verify::WasmPolicy {
        allow_imports: false,
        allow_memory: true,
        allow_tables: false,
    };
    let compiled = vc_verify::CompiledModule::new_with_policy(
        &wasm,
        policy,
        vc_verify::CompileLimits::default(),
    )
    .expect("compile memory wasm");
    let (sum, out_mem) = compiled
        .invoke_i32_with_memory("sum_mem", &[4], &init_mem, lim, None)
        .expect("execute memory loop");
    assert_eq!(sum, 42);
    assert_eq!(i32::from_le_bytes(out_mem[64..68].try_into().unwrap()), 42);

    let lifted = vc_lower_wasm::lift_wasm_function(&wasm, Some("sum_mem"))
        .expect("lift looping memory wasm");
    vc_ir::validate_module(&lifted).expect("lifted module validates");
    assert_eq!(lifted.memory_pages, Some(1));
    let wasm2 = vc_lower_wasm::lower_module(&lifted).expect("re-lower lifted module");
    let compiled2 = vc_verify::CompiledModule::new_with_policy(
        &wasm2,
        policy,
        vc_verify::CompileLimits::default(),
    )
    .expect("compile lifted memory wasm");
    let (sum2, out_mem2) = compiled2
        .invoke_i32_with_memory("sum_mem", &[4], &init_mem, lim, None)
        .expect("execute re-lowered memory loop");
    assert_eq!(sum2, 42);
    assert_eq!(i32::from_le_bytes(out_mem2[64..68].try_into().unwrap()), 42);
}

#[test]
fn lift_scalar_branchy_wasm_roundtrip() {
    use vc_ir::{Func, FuncSig, Instr, Module, ValType, PROGRAM_IR_VERSION};
    let module = Module {
        program_ir_version: PROGRAM_IR_VERSION,
        export_name: "abs_diff".to_string(),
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
                Instr::I32GtS,
                Instr::IfElse {
                    result: Some(ValType::I32),
                    then_body: vec![
                        Instr::LocalGet { index: 0 },
                        Instr::LocalGet { index: 1 },
                        Instr::I32Sub,
                    ],
                    else_body: vec![
                        Instr::LocalGet { index: 1 },
                        Instr::LocalGet { index: 0 },
                        Instr::I32Sub,
                    ],
                },
                Instr::Return,
            ],
        },
    };
    let wasm = vc_lower_wasm::lower_module(&module).expect("lower");
    let lifted = vc_lower_wasm::lift_wasm_function(&wasm, Some("abs_diff")).expect("lift");
    vc_ir::validate_module(&lifted).expect("valid lifted");
    let wasm2 = vc_lower_wasm::lower_module(&lifted).expect("re-lower");
    let lim = vc_verify::Limits {
        fuel: 50_000,
        max_wall_ms: None,
    };
    for &(a, b, exp) in &[(10, 3, 7), (3, 10, 7), (-5, 4, 9), (42, 42, 0)] {
        assert_eq!(
            vc_verify::invoke_i32_return(&wasm2, "abs_diff", &[a, b], lim).unwrap(),
            exp
        );
    }
}

#[test]
fn lift_ignores_dead_instructions_after_top_level_return() {
    use wasm_encoder::{
        CodeSection, ExportKind, ExportSection, Function, FunctionSection, Instruction, Module,
        TypeSection, ValType,
    };
    let mut wasm = Module::new();
    let mut types = TypeSection::new();
    types.ty().function([], [ValType::I32]);
    wasm.section(&types);
    let mut funcs = FunctionSection::new();
    funcs.function(0);
    wasm.section(&funcs);
    let mut exports = ExportSection::new();
    exports.export("run", ExportKind::Func, 0);
    wasm.section(&exports);
    let mut code = CodeSection::new();
    let mut f = Function::new([]);
    f.instruction(&Instruction::I32Const(42));
    f.instruction(&Instruction::Return);
    f.instruction(&Instruction::I32Const(99));
    f.instruction(&Instruction::Drop);
    f.instruction(&Instruction::End);
    code.function(&f);
    wasm.section(&code);

    let bytes = wasm.finish();
    let lifted = vc_lower_wasm::lift_wasm_function(&bytes, Some("run"))
        .expect("lift wasm with dead trailing instrs");
    vc_ir::validate_module(&lifted).expect("lifted module validates");
    let relowered = vc_lower_wasm::lower_module(&lifted).expect("re-lower");
    let got = vc_verify::invoke_i32_return(
        &relowered,
        "run",
        &[],
        vc_verify::Limits {
            fuel: 10_000,
            max_wall_ms: None,
        },
    )
    .expect("invoke");
    assert_eq!(got, 42);
}

#[test]
fn lower_and_lift_multi_function_dag_helpers() {
    use vc_ir::{Func, FuncSig, Instr, Module, ValType, PROGRAM_IR_VERSION};
    // helper 0: mix(x, y) = (x ^ y) + 1
    // main run(a, b, c) = mix(a, b) * c
    let module = Module {
        program_ir_version: PROGRAM_IR_VERSION,
        export_name: "run".to_string(),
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
                Instr::I32Const { value: 1 },
                Instr::I32Add,
                Instr::Return,
            ],
        }],
        func: Func {
            sig: FuncSig {
                params: vec![ValType::I32, ValType::I32, ValType::I32],
                results: vec![ValType::I32],
            },
            locals: vec![],
            body: vec![
                Instr::LocalGet { index: 0 },
                Instr::LocalGet { index: 1 },
                Instr::CallLocal { index: 0 },
                Instr::LocalGet { index: 2 },
                Instr::I32Mul,
                Instr::Return,
            ],
        },
    };
    let wasm = vc_lower_wasm::lower_module(&module).expect("lower multi-fn");
    let lifted = vc_lower_wasm::lift_wasm_function(&wasm, Some("run")).expect("lift multi-fn");
    assert_eq!(lifted.helpers.len(), 1);
    vc_ir::validate_module(&lifted).expect("valid lifted multi-fn");
    let wasm2 = vc_lower_wasm::lower_module(&lifted).expect("re-lower multi-fn");
    let lim = vc_verify::Limits {
        fuel: 50_000,
        max_wall_ms: None,
    };
    for &(a, b, c) in &[(10, 3, 4), (7, 7, 9), (-2, 5, -3)] {
        let exp = ((a ^ b) + 1) * c;
        assert_eq!(
            vc_verify::invoke_i32_return(&wasm, "run", &[a, b, c], lim).unwrap(),
            exp
        );
        assert_eq!(
            vc_verify::invoke_i32_return(&wasm2, "run", &[a, b, c], lim).unwrap(),
            exp
        );
    }
}

#[test]
fn lifts_and_preserves_bulk_memory_fill_and_copy_in_wasmtime() {
    use wasm_encoder::{
        CodeSection, ExportKind, ExportSection, Function, FunctionSection, Instruction,
        MemorySection, MemoryType, Module, TypeSection, ValType,
    };

    let mut wm = Module::new();
    let mut types = TypeSection::new();
    // (dst, val_or_src, len) -> first_word_at_0
    types
        .ty()
        .function([ValType::I32, ValType::I32, ValType::I32], [ValType::I32]);
    wm.section(&types);

    let mut funcs = FunctionSection::new();
    funcs.function(0); // 0: mem_fill_test
    funcs.function(0); // 1: mem_copy_test
    wm.section(&funcs);

    let mut mems = MemorySection::new();
    mems.memory(MemoryType {
        minimum: 1,
        maximum: None,
        memory64: false,
        shared: false,
        page_size_log2: None,
    });
    wm.section(&mems);

    let mut exports = ExportSection::new();
    exports.export("memory", ExportKind::Memory, 0);
    exports.export("mem_fill_test", ExportKind::Func, 0);
    exports.export("mem_copy_test", ExportKind::Func, 1);
    wm.section(&exports);

    let mem0 = wasm_encoder::MemArg {
        offset: 0,
        align: 2,
        memory_index: 0,
    };

    let mut f0 = Function::new([]);
    f0.instruction(&Instruction::LocalGet(0));
    f0.instruction(&Instruction::LocalGet(1));
    f0.instruction(&Instruction::LocalGet(2));
    f0.instruction(&Instruction::MemoryFill(0));
    f0.instruction(&Instruction::LocalGet(0));
    f0.instruction(&Instruction::I32Load(mem0));
    f0.instruction(&Instruction::End);

    let mut f1 = Function::new([]);
    f1.instruction(&Instruction::LocalGet(0));
    f1.instruction(&Instruction::LocalGet(1));
    f1.instruction(&Instruction::LocalGet(2));
    f1.instruction(&Instruction::MemoryCopy {
        src_mem: 0,
        dst_mem: 0,
    });
    f1.instruction(&Instruction::LocalGet(0));
    f1.instruction(&Instruction::I32Load(mem0));
    f1.instruction(&Instruction::End);

    let mut code = CodeSection::new();
    code.function(&f0);
    code.function(&f1);
    wm.section(&code);

    let orig_wasm = wm.finish();
    let policy = vc_verify::WasmPolicy {
        allow_imports: false,
        allow_memory: true,
        allow_tables: false,
    };
    let lim = vc_verify::Limits {
        fuel: 100_000,
        max_wall_ms: None,
    };
    let orig_compiled = vc_verify::CompiledModule::new_with_policy(
        &orig_wasm,
        policy,
        vc_verify::CompileLimits::default(),
    )
    .expect("compile orig bulk-memory wasm");

    let lifted_fill = vc_lower_wasm::lift_wasm_function(&orig_wasm, Some("mem_fill_test"))
        .expect("lift memory.fill");
    vc_ir::validate_module(&lifted_fill).expect("validate memory.fill");
    let wasm_fill = vc_lower_wasm::lower_module(&lifted_fill).expect("re-lower memory.fill");
    let comp_fill = vc_verify::CompiledModule::new_with_policy(
        &wasm_fill,
        policy,
        vc_verify::CompileLimits::default(),
    )
    .expect("compile lifted memory.fill");

    let init_fill: Vec<u8> = (0..64u8)
        .map(|i| i.wrapping_mul(3).wrapping_add(1))
        .collect();
    for &(dst, val, len) in &[(8, 0x1ab, 0), (8, 0x1ab, 8), (12, 0x42, 5)] {
        let (r0, m0) = orig_compiled
            .invoke_i32_with_memory("mem_fill_test", &[dst, val, len], &init_fill, lim, None)
            .expect("orig fill");
        let (r1, m1) = comp_fill
            .invoke_i32_with_memory("mem_fill_test", &[dst, val, len], &init_fill, lim, None)
            .expect("lifted fill");
        assert_eq!(r0, r1, "fill return mismatch for dst={dst} len={len}");
        assert_eq!(m0, m1, "fill memory mismatch for dst={dst} len={len}");
    }

    let lifted_copy = vc_lower_wasm::lift_wasm_function(&orig_wasm, Some("mem_copy_test"))
        .expect("lift memory.copy");
    vc_ir::validate_module(&lifted_copy).expect("validate memory.copy");
    let wasm_copy = vc_lower_wasm::lower_module(&lifted_copy).expect("re-lower memory.copy");
    let comp_copy = vc_verify::CompiledModule::new_with_policy(
        &wasm_copy,
        policy,
        vc_verify::CompileLimits::default(),
    )
    .expect("compile lifted memory.copy");

    let init_copy: Vec<u8> = (0..64u8).map(|i| i.wrapping_add(0x10)).collect();
    // Non-overlapping, zero-len, overlapping forward (dst < src), overlapping backward (dst > src).
    for &(dst, src, len) in &[(40, 4, 8), (4, 8, 0), (4, 8, 12), (10, 6, 12), (8, 8, 6)] {
        let (r0, m0) = orig_compiled
            .invoke_i32_with_memory("mem_copy_test", &[dst, src, len], &init_copy, lim, None)
            .expect("orig copy");
        let (r1, m1) = comp_copy
            .invoke_i32_with_memory("mem_copy_test", &[dst, src, len], &init_copy, lim, None)
            .expect("lifted copy");
        assert_eq!(
            r0, r1,
            "copy return mismatch for dst={dst} src={src} len={len}"
        );
        assert_eq!(
            m0, m1,
            "copy memory mismatch for dst={dst} src={src} len={len}"
        );
    }
}

#[test]
fn control_frame_operands_agree_with_wasm_validation() {
    use vc_ir::{Instr, ValType, ValidationError};

    for (kind, invalid, valid) in [
        (
            "block",
            "i32.const 7 block drop i32.const 8 end",
            "i32.const 7 block i32.const 8 drop end",
        ),
        (
            "loop",
            "i32.const 7 loop drop i32.const 8 end",
            "i32.const 7 loop i32.const 8 drop end",
        ),
        (
            "br_if",
            "block (result i32) i32.const 7 block i32.const 1 br_if 1 end end",
            "block (result i32) i32.const 7 block i32.const 7 i32.const 1 br_if 1 drop end end",
        ),
    ] {
        let ir = |valid: bool| {
            let mut local = vec![Instr::I32Const { value: 8 }, Instr::Drop];
            if !valid {
                local.reverse();
            }
            let mut body = vec![Instr::I32Const { value: 7 }];
            match kind {
                "block" => body.push(Instr::Block {
                    result: None,
                    body: local,
                }),
                "loop" => body.push(Instr::Loop {
                    result: None,
                    body: local,
                }),
                _ => {
                    let mut inner = Vec::new();
                    if valid {
                        inner.push(Instr::I32Const { value: 7 });
                    }
                    inner.extend([Instr::I32Const { value: 1 }, Instr::BrIf { depth: 1 }]);
                    if valid {
                        inner.push(Instr::Drop);
                    }
                    body.push(Instr::Block {
                        result: None,
                        body: inner,
                    });
                    body = vec![Instr::Block {
                        result: Some(ValType::I32),
                        body,
                    }];
                }
            }
            body.push(Instr::Return);
            vc_ir::Module {
                program_ir_version: vc_ir::PROGRAM_IR_VERSION,
                export_name: "run".into(),
                imports: vec![],
                memory_pages: None,
                helpers: vec![],
                func: vc_ir::Func {
                    sig: vc_ir::FuncSig {
                        params: vec![],
                        results: vec![ValType::I32],
                    },
                    locals: vec![],
                    body,
                },
            }
        };
        let wat_module = |body| {
            wat::parse_str(format!(
                r#"(module (func (export "run") (result i32) {body} return))"#
            ))
            .expect("parse Wasm fixture")
        };
        assert!(
            wasmparser::Validator::new()
                .validate_all(&wat_module(invalid))
                .is_err(),
            "{kind}"
        );
        assert!(
            matches!(
                vc_ir::validate_module(&ir(false)),
                Err(ValidationError::StackUnderflow { .. })
            ),
            "{kind}"
        );
        wasmparser::Validator::new()
            .validate_all(&wat_module(valid))
            .expect("validate reference Wasm");
        let binary = vc_lower_wasm::lower_module(&ir(true)).expect("lower valid IR");
        wasmparser::Validator::new()
            .validate_all(&binary)
            .expect("validate compiler output");
    }
}
