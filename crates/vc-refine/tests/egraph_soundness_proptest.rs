//! Differential soundness property tests for `egg` e-graph superoptimization (`canonicalize_module`).
#![allow(clippy::expect_used, clippy::unwrap_used)]

use proptest::prelude::*;
use vc_ir::tokens::StackMaskState;
use vc_ir::{validate_module, Func, FuncSig, Instr, Module, ValType, PROGRAM_IR_VERSION};
use vc_lower_wasm::lower_module;
use vc_refine::{canonicalize_module, EGraphConfig};
use vc_smt::{check_equivalence_with_host, SolverBackend};
use vc_verify::{CompiledModule, Limits, WasmPolicy, WasmScalar};

fn rollout_i32_module(choices: &[usize], num_params: usize) -> Module {
    let mut mask = StackMaskState::new(num_params, 20).expect("mask init");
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

fn arb_rich_module() -> impl Strategy<Value = Module> {
    prop_oneof![
        // 1. i64 redundant identities + zero adds + double xor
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
                    Instr::I64Const { value: 0 },
                    Instr::I64Add,
                    Instr::I64Const { value: k },
                    Instr::I64Xor,
                    Instr::I64Const { value: k },
                    Instr::I64Xor,
                    Instr::LocalGet { index: 1 },
                    Instr::I64Const { value: 1 },
                    Instr::I64Mul,
                    Instr::I64Add,
                    Instr::Return,
                ],
            },
        }),
        // 2. f32 algebraic identities + multiplications
        (-50.0f32..50.0f32).prop_map(|scale| Module {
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
                    Instr::F32Const { value: scale },
                    Instr::F32Mul,
                    Instr::F32Const { value: 0.0 },
                    Instr::F32Add,
                    Instr::LocalGet { index: 1 },
                    Instr::F32Const { value: 1.0 },
                    Instr::F32Mul,
                    Instr::F32Sub,
                    Instr::Return,
                ],
            },
        }),
        // 3. Structured block + if_else + helper call_local
        any::<i32>().prop_map(|k| Module {
            program_ir_version: PROGRAM_IR_VERSION,
            export_name: "run".into(),
            imports: vec![],
            memory_pages: None,
            helpers: vec![Func {
                sig: FuncSig {
                    params: vec![ValType::I32],
                    results: vec![ValType::I32],
                },
                locals: vec![],
                body: vec![
                    Instr::LocalGet { index: 0 },
                    Instr::I32Const { value: 0 },
                    Instr::I32Xor,
                    Instr::I32Const { value: k },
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
                    Instr::I32GtS,
                    Instr::IfElse {
                        result: Some(ValType::I32),
                        then_body: vec![
                            Instr::LocalGet { index: 0 },
                            Instr::CallLocal { index: 0 },
                        ],
                        else_body: vec![
                            Instr::LocalGet { index: 1 },
                            Instr::I32Const { value: 0 },
                            Instr::I32Add,
                        ],
                    },
                    Instr::Return,
                ],
            },
        }),
        // 4. Memory load with address arithmetic offset folding
        (0u32..=12, any::<i32>()).prop_map(|(off, c)| Module {
            program_ir_version: PROGRAM_IR_VERSION,
            export_name: "run".into(),
            imports: vec![],
            memory_pages: Some(1),
            helpers: vec![],
            func: Func {
                sig: FuncSig {
                    params: vec![ValType::I32, ValType::I32],
                    results: vec![ValType::I32],
                },
                locals: vec![],
                body: vec![
                    Instr::I32Const { value: 8 },
                    Instr::LocalGet { index: 0 },
                    Instr::I32Const { value: c },
                    Instr::I32Add,
                    Instr::I32Store { offset: off },
                    Instr::I32Const { value: 0 },
                    Instr::I32Const { value: 8 },
                    Instr::I32Add,
                    Instr::I32Load { offset: off },
                    Instr::LocalGet { index: 1 },
                    Instr::I32Const { value: 0 },
                    Instr::I32Xor,
                    Instr::I32Add,
                    Instr::Return,
                ],
            },
        }),
        // 5. Unsigned i32 shift/compare + Z3 equivalence
        any::<i32>().prop_map(|k| Module {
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
                    Instr::I32Const { value: 0 },
                    Instr::I32ShrU,
                    Instr::LocalGet { index: 1 },
                    Instr::I32LtU,
                    Instr::I32Eqz,
                    Instr::I32Eqz,
                    Instr::I32Const { value: k },
                    Instr::I32Const { value: k },
                    Instr::I32GtU,
                    Instr::I32Or,
                    Instr::Return,
                ],
            },
        }),
        // 6. i64 shifts & f32 neg/abs/lt identities
        (-100.0f32..100.0f32).prop_map(|bias| Module {
            program_ir_version: PROGRAM_IR_VERSION,
            export_name: "run".into(),
            imports: vec![],
            memory_pages: None,
            helpers: vec![],
            func: Func {
                sig: FuncSig {
                    params: vec![ValType::F32, ValType::F32],
                    results: vec![ValType::I32],
                },
                locals: vec![],
                body: vec![
                    Instr::LocalGet { index: 0 },
                    Instr::F32Neg,
                    Instr::F32Neg,
                    Instr::F32Abs,
                    Instr::F32Abs,
                    Instr::LocalGet { index: 1 },
                    Instr::F32Const { value: bias },
                    Instr::F32Add,
                    Instr::F32Lt,
                    Instr::Return,
                ],
            },
        }),
    ]
}

proptest! {
    #![proptest_config(ProptestConfig::with_cases(30))]

    #[test]
    fn egraph_canonicalization_matches_wasmtime_and_smt(
        choices in prop::collection::vec(0usize..1000, 1..16),
        a in any::<i32>(),
        b in any::<i32>(),
    ) {
        let orig = rollout_i32_module(&choices, 2);
        let rep = canonicalize_module(&orig, EGraphConfig::default()).expect("canonicalize");
        validate_module(&rep.module).expect("opt validates");

        let wasm1 = lower_module(&orig).expect("lower orig");
        let wasm2 = lower_module(&rep.module).expect("lower opt");
        let c1 = CompiledModule::new(&wasm1).expect("compile orig");
        let c2 = CompiledModule::new(&wasm2).expect("compile opt");
        let mut s1 = c1.prepare_invoke("run").expect("prep 1");
        let mut s2 = c2.prepare_invoke("run").expect("prep 2");
        let lim = Limits { fuel: 50_000, max_wall_ms: None };

        for (x, y) in [(0, 0), (1, -1), (a, b), (i32::MAX, i32::MIN)] {
            prop_assert_eq!(
                s1.invoke_i32_return(&[x, y], lim).ok(),
                s2.invoke_i32_return(&[x, y], lim).ok(),
            );
        }

        let eq = check_equivalence_with_host(&orig, &rep.module, SolverBackend::Auto, None)
            .expect("equiv check");
        prop_assert!(eq.equivalent, "counterexample: {:?}", eq.counterexample);
    }

    #[test]
    fn egraph_rich_ir_canonicalization_preserves_wasmtime(m in arb_rich_module()) {
        let rep = canonicalize_module(&m, EGraphConfig::default()).expect("canonicalize rich");
        validate_module(&rep.module).expect("opt rich validates");
        let wasm1 = lower_module(&m).expect("lower orig");
        let wasm2 = lower_module(&rep.module).expect("lower opt");

        let has_mem = m.memory_pages.is_some();
        let policy = WasmPolicy {
            allow_memory: has_mem,
            ..WasmPolicy::default()
        };
        let c1 = CompiledModule::new_with_policy(&wasm1, policy, vc_verify::CompileLimits::default())
            .expect("compile orig");
        let c2 = CompiledModule::new_with_policy(&wasm2, policy, vc_verify::CompileLimits::default())
            .expect("compile opt");
        let lim = Limits { fuel: 50_000, max_wall_ms: None };

        if has_mem {
            let v1 = c1.invoke_i32_with_memory("run", &[11, -3], &[0u8; 64], lim, None).expect("run 1").0;
            let v2 = c2.invoke_i32_with_memory("run", &[11, -3], &[0u8; 64], lim, None).expect("run 2").0;
            prop_assert_eq!(v1, v2);
        } else {
            let args: Vec<WasmScalar> = m.func.sig.params.iter().map(|t| match t {
                ValType::I32 => WasmScalar::I32(19),
                ValType::I64 => WasmScalar::I64(987_654_321_000),
                ValType::F32 => WasmScalar::F32(2.5),
                ValType::F64 => WasmScalar::F64(2.5),
            }).collect();
            let v1 = c1.invoke_scalar_return("run", &args, lim).expect("run 1");
            let v2 = c2.invoke_scalar_return("run", &args, lim).expect("run 2");
            match (v1, v2) {
                (WasmScalar::I32(x), WasmScalar::I32(y)) => prop_assert_eq!(x, y),
                (WasmScalar::I64(x), WasmScalar::I64(y)) => prop_assert_eq!(x, y),
                (WasmScalar::F32(x), WasmScalar::F32(y)) => {
                    prop_assert!((x - y).abs() <= 1e-4, "f32 drift {x} vs {y}");
                }
                other => prop_assert!(false, "unexpected scalar pair {other:?}"),
            }
        }
    }
}
