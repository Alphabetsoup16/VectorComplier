//! Independent 4-decoder differential oracle:
//! 1. `vc_lower_wasm::lower_module` (`wasm-encoder`)
//! 2. `wasmparser::Validator::new().validate_all` (binary spec validator)
//! 3. `wasmprinter::print_bytes` -> `wat::parse_str` -> `wasmparser` (text disassembler + independent `wast`/`wat` parser)
//! 4. `vc_lower_wasm::lift_wasm_function` -> `lower_module` -> `vc_verify` Wasmtime execution parity.
#![allow(clippy::expect_used, clippy::unwrap_used)]

use proptest::prelude::*;
use vc_ir::tokens::StackMaskState;
use vc_ir::{validate_module, Func, FuncSig, Instr, Module, ValType, PROGRAM_IR_VERSION};
use vc_lower_wasm::{lift_wasm_function, lower_module};
use vc_verify::{CompileLimits, CompiledModule, Limits, WasmPolicy, WasmScalar};
use wasmparser::Validator;

fn scalars_bit_equal(a: &WasmScalar, b: &WasmScalar) -> bool {
    match (a, b) {
        (WasmScalar::I32(x), WasmScalar::I32(y)) => x == y,
        (WasmScalar::I64(x), WasmScalar::I64(y)) => x == y,
        (WasmScalar::F32(x), WasmScalar::F32(y)) => x.to_bits() == y.to_bits(),
        (WasmScalar::F64(x), WasmScalar::F64(y)) => x.to_bits() == y.to_bits(),
        _ => false,
    }
}

fn eval_module_wasm(
    wasm: &[u8],
    export: &str,
    has_mem: bool,
    args: &[WasmScalar],
    init_mem: &[u8],
) -> Result<(WasmScalar, Vec<u8>), String> {
    let policy = WasmPolicy {
        allow_memory: has_mem,
        ..WasmPolicy::default()
    };
    let cmp = CompiledModule::new_with_policy(wasm, policy, CompileLimits::default())
        .map_err(|e| format!("compile failed: {e:#}"))?;
    let lim = Limits {
        fuel: 50_000,
        max_wall_ms: None,
    };
    if has_mem {
        cmp.invoke_scalar_with_memory(export, args, init_mem, lim, None)
            .map_err(|e| format!("trap/err: {e:#}"))
    } else {
        cmp.invoke_scalar_return(export, args, lim)
            .map(|v| (v, Vec::new()))
            .map_err(|e| format!("trap/err: {e:#}"))
    }
}

fn assert_four_decoder_agreement(
    module: &Module,
    sample_inputs: &[Vec<WasmScalar>],
    init_mem: &[u8],
) {
    validate_module(module).expect("orig vc-ir valid");
    let has_mem = module.memory_pages.is_some();

    // Decoder 1: wasm-encoder binary
    let wasm1 = lower_module(module).expect("lower orig");
    // Decoder 2: wasmparser strict validator
    Validator::new()
        .validate_all(&wasm1)
        .expect("wasmparser validate wasm1");

    // Decoder 3: wasmprinter disassemble -> independent wat parser -> wasmparser validate
    let wat_text = wasmprinter::print_bytes(&wasm1).expect("wasmprinter disassemble");
    let wasm2 = wat::parse_str(&wat_text).expect("wat::parse_str");
    Validator::new()
        .validate_all(&wasm2)
        .expect("wasmparser validate wasm2");

    // Decoder 4: vc-lower-wasm lift on both binaries -> re-lower -> validate
    let lifted1 = lift_wasm_function(&wasm1, Some(&module.export_name)).expect("lift wasm1");
    let lifted2 = lift_wasm_function(&wasm2, Some(&module.export_name)).expect("lift wasm2");
    validate_module(&lifted1).expect("lifted1 valid");
    validate_module(&lifted2).expect("lifted2 valid");
    let wasm3 = lower_module(&lifted2).expect("re-lower lifted2");
    Validator::new()
        .validate_all(&wasm3)
        .expect("wasmparser validate wasm3");

    // Execute wasm1 & wasm3 on Wasmtime/Cranelift across all sample inputs
    for args in sample_inputs {
        let r1 = eval_module_wasm(&wasm1, &module.export_name, has_mem, args, init_mem);
        let r3 = eval_module_wasm(&wasm3, &module.export_name, has_mem, args, init_mem);
        match (r1, r3) {
            (Ok((v1, m1)), Ok((v3, m3))) => {
                assert!(
                    scalars_bit_equal(&v1, &v3),
                    "scalar mismatch across 4-decoder roundtrip: wasm1={v1:?} vs wasm3={v3:?}"
                );
                assert_eq!(m1, m3, "memory mismatch across 4-decoder roundtrip");
            }
            (Err(_), Err(_)) => {}
            (a, b) => panic!("trap mismatch across 4 decoders: wasm1={a:?} vs wasm3={b:?}"),
        }
    }
}

fn rollout_i32_module(choices: &[usize], num_params: usize) -> Module {
    let mut mask = StackMaskState::new(num_params, 20).expect("mask");
    let mut seq = Vec::new();
    for &c in choices {
        if mask.is_finished() {
            break;
        }
        let valid: Vec<usize> = mask
            .valid_mask()
            .into_iter()
            .enumerate()
            .filter_map(|(i, ok)| ok.then_some(i))
            .collect();
        let tok = valid[c % valid.len()];
        mask.step(tok).expect("step");
        seq.push(tok);
    }
    while !mask.is_finished() {
        let valid: Vec<usize> = mask
            .valid_mask()
            .into_iter()
            .enumerate()
            .filter_map(|(i, ok)| ok.then_some(i))
            .collect();
        let tok = if valid.contains(&vc_ir::tokens::RETURN_ID) {
            vc_ir::tokens::RETURN_ID
        } else {
            valid[0]
        };
        mask.step(tok).expect("finish");
        seq.push(tok);
    }
    vc_ir::tokens::decode_tokens(&seq, num_params, "run").expect("decode")
}

fn arb_typed_memory_and_loop_module() -> impl Strategy<Value = Module> {
    prop_oneof![
        // i32 control + select
        (any::<i32>(), any::<i32>()).prop_map(|(a, b)| Module {
            program_ir_version: PROGRAM_IR_VERSION,
            export_name: "run".into(),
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
                            Instr::I32Const { value: a },
                            Instr::I32Xor,
                        ],
                        else_body: vec![
                            Instr::LocalGet { index: 1 },
                            Instr::I32Const { value: b },
                            Instr::I32Add,
                        ],
                    },
                    Instr::Return,
                ],
            },
        }),
        // i64 arithmetic + shift + eq
        any::<i64>().prop_map(|k| Module {
            program_ir_version: PROGRAM_IR_VERSION,
            export_name: "run".into(),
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
                    Instr::I64Const { value: k },
                    Instr::I64Add,
                    Instr::LocalGet { index: 1 },
                    Instr::I64Xor,
                    Instr::I64Const { value: 3 },
                    Instr::I64ShrU,
                    Instr::Return,
                ],
            },
        }),
        // f32 neg/abs/mul/add
        (-50.0f32..50.0f32, -20.0f32..20.0f32).prop_map(|(w, b)| Module {
            program_ir_version: PROGRAM_IR_VERSION,
            export_name: "run".into(),
            imports: vec![],
            memory_pages: None,
            helpers: vec![],
            func: Func {
                sig: FuncSig {
                    params: vec![ValType::F32, ValType::F32],
                    results: vec![ValType::F32],
                },
                locals: vec![],
                body: vec![
                    Instr::LocalGet { index: 0 },
                    Instr::F32Abs,
                    Instr::F32Const { value: w },
                    Instr::F32Mul,
                    Instr::LocalGet { index: 1 },
                    Instr::F32Neg,
                    Instr::F32Add,
                    Instr::F32Const { value: b },
                    Instr::F32Add,
                    Instr::Return,
                ],
            },
        }),
        // Bounded loop + byte memory store/load
        (1i32..=6).prop_map(|trips| Module {
            program_ir_version: PROGRAM_IR_VERSION,
            export_name: "run".into(),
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
                    Instr::Loop {
                        result: None,
                        body: vec![
                            Instr::LocalGet { index: 1 },
                            Instr::LocalGet { index: 0 },
                            Instr::LocalGet { index: 1 },
                            Instr::I32Add,
                            Instr::I32Store8 { offset: 0 },
                            Instr::LocalGet { index: 2 },
                            Instr::LocalGet { index: 1 },
                            Instr::I32Load8U { offset: 0 },
                            Instr::I32Xor,
                            Instr::LocalSet { index: 2 },
                            Instr::LocalGet { index: 1 },
                            Instr::I32Const { value: 1 },
                            Instr::I32Add,
                            Instr::LocalSet { index: 1 },
                            Instr::LocalGet { index: 1 },
                            Instr::I32Const { value: trips },
                            Instr::I32LtS,
                            Instr::BrIf { depth: 0 },
                        ],
                    },
                    Instr::LocalGet { index: 2 },
                    Instr::Return,
                ],
            },
        }),
    ]
}

#[test]
fn dsp_checked_in_loop_kernels_agree_across_four_decoders() {
    let mut mem = vec![0u8; 4096];
    for i in 0..8usize {
        let sample = (i as f32 + 1.0) * 0.25;
        mem[i * 4..(i + 1) * 4].copy_from_slice(&sample.to_le_bytes());
    }
    for i in 0..5usize {
        let coeff = 0.2f32;
        let off = 2048 + i * 4;
        mem[off..off + 4].copy_from_slice(&coeff.to_le_bytes());
    }
    for raw in [
        include_str!("../../../benchmarks/dsp/fir_4tap.vcir"),
        include_str!("../../../benchmarks/dsp/biquad_df1.vcir"),
    ] {
        let m: Module = serde_json::from_str(raw).expect("parse dsp vcir");
        assert_four_decoder_agreement(
            &m,
            &[vec![WasmScalar::I32(1)], vec![WasmScalar::I32(4)]],
            &mem,
        );
    }
}

proptest! {
    #![proptest_config(ProptestConfig::with_cases(24))]

    #[test]
    fn four_decoder_oracle_agrees_on_masked_i32_modules(
        choices in prop::collection::vec(0usize..1000, 1..14),
        a in any::<i32>(),
        b in any::<i32>(),
    ) {
        let m = rollout_i32_module(&choices, 2);
        assert_four_decoder_agreement(
            &m,
            &[
                vec![WasmScalar::I32(0), WasmScalar::I32(0)],
                vec![WasmScalar::I32(a), WasmScalar::I32(b)],
            ],
            &[],
        );
    }

    #[test]
    fn four_decoder_oracle_agrees_on_typed_memory_and_loop_modules(m in arb_typed_memory_and_loop_module()) {
        let sample: Vec<WasmScalar> = m.func.sig.params.iter().map(|t| match t {
            ValType::I32 => WasmScalar::I32(5),
            ValType::I64 => WasmScalar::I64(42_000_000_007),
            ValType::F32 => WasmScalar::F32(1.75),
            ValType::F64 => WasmScalar::F64(1.75),
        }).collect();
        assert_four_decoder_agreement(&m, &[sample], &[0u8; 64]);
    }
}

#[test]
fn f64_and_i64_memory_compare_ops_agree_across_four_decoders() {
    let f64_mod = Module {
        program_ir_version: PROGRAM_IR_VERSION,
        export_name: "f64_clip".into(),
        imports: vec![],
        memory_pages: Some(1),
        helpers: vec![],
        func: Func {
            sig: FuncSig {
                params: vec![ValType::F64],
                results: vec![ValType::F64],
            },
            locals: vec![],
            body: vec![
                Instr::I32Const { value: 0 },
                Instr::LocalGet { index: 0 },
                Instr::F64Neg,
                Instr::F64Abs,
                Instr::F64Store { offset: 8 },
                Instr::LocalGet { index: 0 },
                Instr::I32Const { value: 0 },
                Instr::F64Load { offset: 8 },
                Instr::F64Const { value: 1.0 },
                Instr::F64Add,
                Instr::F64Div,
                Instr::Return,
            ],
        },
    };
    assert_four_decoder_agreement(
        &f64_mod,
        &[vec![WasmScalar::F64(-2.5)], vec![WasmScalar::F64(0.0)]],
        &[0u8; 64],
    );

    let i64_mod = Module {
        program_ir_version: PROGRAM_IR_VERSION,
        export_name: "i64_cmp_mem".into(),
        imports: vec![],
        memory_pages: Some(1),
        helpers: vec![],
        func: Func {
            sig: FuncSig {
                params: vec![ValType::I64, ValType::I64],
                results: vec![ValType::I64],
            },
            locals: vec![],
            body: vec![
                Instr::I32Const { value: 0 },
                Instr::LocalGet { index: 0 },
                Instr::I64Store { offset: 0 },
                Instr::I32Const { value: 0 },
                Instr::I64Load { offset: 0 },
                Instr::LocalGet { index: 1 },
                Instr::I64GtU,
                Instr::IfElse {
                    result: Some(ValType::I64),
                    then_body: vec![Instr::LocalGet { index: 0 }],
                    else_body: vec![Instr::LocalGet { index: 1 }],
                },
                Instr::Return,
            ],
        },
    };
    assert_four_decoder_agreement(
        &i64_mod,
        &[vec![WasmScalar::I64(-1), WasmScalar::I64(5)]],
        &[0u8; 64],
    );
}
