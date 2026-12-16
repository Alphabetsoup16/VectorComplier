//! Differential property tests verifying Rust IR eval == Wasmtime == Z3 SMT equivalence.
#![allow(clippy::expect_used, clippy::unwrap_used)]

use proptest::prelude::*;
use vc_ir::tokens::{decode_tokens, StackMaskState, RETURN_ID};
use vc_ir::Module;
use vc_lower_wasm::lower_module;
use vc_smt::{check_equivalence, CompiledI32Ir, SolverBackend};
use vc_verify::{CompiledModule, Limits};

fn rollout_module(choices: &[usize], num_params: usize) -> Module {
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
        let tok = if valid.contains(&RETURN_ID) {
            RETURN_ID
        } else {
            valid[0]
        };
        mask.step(tok).expect("finish");
        seq.push(tok);
    }
    decode_tokens(&seq, num_params, "run").expect("decode")
}

proptest! {
    #![proptest_config(ProptestConfig::with_cases(40))]

    #[test]
    fn ir_eval_matches_wasmtime_and_smt_self_equiv(
        choices in prop::collection::vec(0usize..1000, 1..16),
        a in any::<i32>(),
        b in any::<i32>(),
    ) {
        let m = rollout_module(&choices, 2);
        let ir = CompiledI32Ir::new(&m).expect("compile ir");
        let wasm = lower_module(&m).expect("lower");
        let compiled = CompiledModule::new(&wasm).expect("wasmtime compile");
        let mut sess = compiled.prepare_invoke("run").expect("prepare");
        let lim = Limits { fuel: 50_000, max_wall_ms: None };

        for (x, y) in [(0, 0), (1, -1), (a, b), (i32::MAX, i32::MIN)] {
            let got_ir = ir.eval(&[x, y]).expect("ir eval");
            let got_wasm = sess.invoke_i32_return(&[x, y], lim).expect("wasm invoke");
            prop_assert_eq!(got_ir, got_wasm);
        }

        let eq = check_equivalence(&m, &m, SolverBackend::Auto).expect("self equiv");
        prop_assert!(eq.equivalent);
    }
}
