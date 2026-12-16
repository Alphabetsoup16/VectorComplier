//! Differential property tests for `lower_module` <-> `lift_wasm_function` Wasm roundtrips.
#![allow(clippy::expect_used, clippy::unwrap_used)]

use proptest::prelude::*;
use vc_ir::tokens::StackMaskState;
use vc_ir::{validate_module, Func, FuncSig, Instr, Module, ValType, PROGRAM_IR_VERSION};
use vc_lower_wasm::{lift_wasm_function, lower_module};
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
        mask.step(tok).expect("valid token");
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
        mask.step(tok).expect("finish token");
        seq.push(tok);
    }
    vc_ir::tokens::decode_tokens(&seq, num_params, "run").expect("decode rollout")
}

fn eval_wasm_args(
    wasm: &[u8],
    policy: WasmPolicy,
    args: &[WasmScalar],
    mem: bool,
) -> Result<WasmScalar, ()> {
    let cmp = CompiledModule::new_with_policy(wasm, policy, vc_verify::CompileLimits::default())
        .map_err(|_| ())?;
    let lim = Limits {
        fuel: 50_000,
        max_wall_ms: None,
    };
    if mem {
        let i32s: Vec<i32> = args
            .iter()
            .map(|a| match a {
                WasmScalar::I32(v) => *v,
                _ => 0,
            })
            .collect();
        let (v, _) = cmp
            .invoke_i32_with_memory("run", &i32s, &[0u8; 64], lim, None)
            .map_err(|_| ())?;
        Ok(WasmScalar::I32(v))
    } else {
        cmp.invoke_scalar_return("run", args, lim).map_err(|_| ())
    }
}

fn arb_structured_module() -> impl Strategy<Value = Module> {
    prop_oneof![
        // 1. i32 structured if_else + block + select
        (any::<i32>(), any::<i32>(), -4i32..=12).prop_map(|(a, b, k)| Module {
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
                    Instr::I32LtS,
                    Instr::IfElse {
                        result: Some(ValType::I32),
                        then_body: vec![
                            Instr::LocalGet { index: 0 },
                            Instr::I32Const { value: k },
                            Instr::I32Add,
                        ],
                        else_body: vec![Instr::Block {
                            result: Some(ValType::I32),
                            body: vec![
                                Instr::LocalGet { index: 1 },
                                Instr::I32Const { value: a ^ b },
                                Instr::I32Xor,
                            ],
                        },],
                    },
                    Instr::Return,
                ],
            },
        }),
        // 2. i64 arithmetic + extend/wrap
        (any::<i64>(), -1000i32..=1000).prop_map(|(k, bias)| Module {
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
                    Instr::LocalGet { index: 1 },
                    Instr::I64Add,
                    Instr::I64Const { value: k },
                    Instr::I64Xor,
                    Instr::I32Const { value: bias },
                    Instr::I64ExtendI32S,
                    Instr::I64Add,
                    Instr::Return,
                ],
            },
        }),
        // 3. f32 affine combination
        (-100.0f32..100.0f32, -50.0f32..50.0f32).prop_map(|(w, b)| Module {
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
                    Instr::F32Const { value: w },
                    Instr::F32Mul,
                    Instr::LocalGet { index: 1 },
                    Instr::F32Add,
                    Instr::F32Const { value: b },
                    Instr::F32Add,
                    Instr::Return,
                ],
            },
        }),
        // 4. Linear memory load/store + bounded loop
        (0u32..=16).prop_map(|off| Module {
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
                locals: vec![ValType::I32],
                body: vec![
                    Instr::I32Const { value: 0 },
                    Instr::LocalGet { index: 0 },
                    Instr::I32Const { value: 1 },
                    Instr::I32Add,
                    Instr::I32Store { offset: off },
                    Instr::I32Const { value: 0 },
                    Instr::I32Load { offset: off },
                    Instr::LocalGet { index: 1 },
                    Instr::I32Add,
                    Instr::Return,
                ],
            },
        }),
    ]
}

proptest! {
    #![proptest_config(ProptestConfig::with_cases(32))]

    #[test]
    fn masked_i32_wasm_lower_lift_roundtrip_preserves_semantics(
        choices in prop::collection::vec(0usize..1000, 1..16),
        a in any::<i32>(),
        b in any::<i32>(),
    ) {
        let orig = rollout_i32_module(&choices, 2);
        validate_module(&orig).expect("orig valid");
        let wasm1 = lower_module(&orig).expect("lower orig");
        let lifted = lift_wasm_function(&wasm1, Some("run")).expect("lift wasm");
        validate_module(&lifted).expect("lifted valid");
        let wasm2 = lower_module(&lifted).expect("re-lower lifted");

        for (x, y) in [(0, 0), (1, -1), (a, b), (i32::MAX, i32::MIN)] {
            let args = [WasmScalar::I32(x), WasmScalar::I32(y)];
            let r1 = eval_wasm_args(&wasm1, WasmPolicy::default(), &args, false);
            let r2 = eval_wasm_args(&wasm2, WasmPolicy::default(), &args, false);
            prop_assert_eq!(r1, r2);
        }
    }

    #[test]
    fn structured_typed_and_memory_roundtrip_preserves_semantics(m in arb_structured_module()) {
        validate_module(&m).expect("orig valid");
        let wasm1 = lower_module(&m).expect("lower orig");
        let lifted = lift_wasm_function(&wasm1, Some("run")).expect("lift wasm");
        validate_module(&lifted).expect("lifted valid");
        let wasm2 = lower_module(&lifted).expect("re-lower lifted");

        let has_mem = m.memory_pages.is_some();
        let policy = WasmPolicy {
            allow_memory: has_mem,
            ..WasmPolicy::default()
        };
        let args: Vec<WasmScalar> = m.func.sig.params.iter().map(|t| match t {
            ValType::I32 => WasmScalar::I32(7),
            ValType::I64 => WasmScalar::I64(1_000_000_007),
            ValType::F32 => WasmScalar::F32(3.25),
            ValType::F64 => WasmScalar::F64(3.25),
        }).collect();
        let r1 = eval_wasm_args(&wasm1, policy, &args, has_mem).expect("run wasm1");
        let r2 = eval_wasm_args(&wasm2, policy, &args, has_mem).expect("run wasm2");
        match (r1, r2) {
            (WasmScalar::I32(a), WasmScalar::I32(b)) => prop_assert_eq!(a, b),
            (WasmScalar::I64(a), WasmScalar::I64(b)) => prop_assert_eq!(a, b),
            (WasmScalar::F32(a), WasmScalar::F32(b)) => prop_assert_eq!(a.to_bits(), b.to_bits()),
            other => prop_assert!(false, "unexpected scalar pair {other:?}"),
        }
    }
}
