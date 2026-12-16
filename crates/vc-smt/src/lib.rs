#![forbid(unsafe_code)]
//! Zero-FFI bitvector SMT (`QF_BV`) lowering and differential equivalence verification.

pub mod eval;
pub mod smtlib;
pub mod solver;

pub use eval::{eval_i32_module, CompiledI32Ir};
pub use smtlib::{equivalence_query_smtlib, module_to_bv32_term};
pub use solver::{
    check_equivalence, parse_get_value_args, Counterexample, EquivReport, SolverBackend,
};

#[cfg(test)]
mod tests {
    use super::*;
    use std::path::Path;
    use vc_ir::{Func, FuncSig, Instr, Module, ValType, PROGRAM_IR_VERSION};
    use vc_lower_wasm::lower_module;
    use vc_verify::{CompiledModule, Limits};

    fn make_mod(params: usize, body: Vec<Instr>) -> Module {
        Module {
            program_ir_version: PROGRAM_IR_VERSION,
            export_name: "run".into(),
            func: Func {
                sig: FuncSig {
                    params: vec![ValType::I32; params],
                    results: vec![ValType::I32],
                },
                locals: vec![],
                body,
            },
        }
    }

    #[test]
    fn parses_smt_model_bitvectors() {
        let model = "sat\n((p0 #xffffffff)\n (p1 #x80000000)\n (p2 #b00000000000000000000000000101010)\n (p3 (_ bv7 32)))";
        let args = parse_get_value_args(model, 4).expect("parse model");
        assert_eq!(args, vec![-1, i32::MIN, 42, 7]);
    }

    #[test]
    fn detects_spec_gaming_shortcut_with_counterexample() {
        // True spec: a + b
        let true_add = make_mod(
            2,
            vec![
                Instr::LocalGet { index: 0 },
                Instr::LocalGet { index: 1 },
                Instr::I32Add,
                Instr::Return,
            ],
        );
        // Spec-gaming shortcut that passes [1,2]->3, [40,2]->42, [-1,1]->0:
        // a + (b & 3)
        let cheat_add = make_mod(
            2,
            vec![
                Instr::LocalGet { index: 0 },
                Instr::LocalGet { index: 1 },
                Instr::I32Const { value: 3 },
                Instr::I32And,
                Instr::I32Add,
                Instr::Return,
            ],
        );

        let fuzz_rep =
            check_equivalence(&true_add, &cheat_add, SolverBackend::Fuzz).expect("fuzz check");
        assert!(!fuzz_rep.equivalent);
        let cx = fuzz_rep.counterexample.expect("counterexample");
        assert_ne!(cx.spec_output, cx.candidate_output);

        let auto_rep =
            check_equivalence(&true_add, &cheat_add, SolverBackend::Auto).expect("auto check");
        assert!(!auto_rep.equivalent);
        let auto_cx = auto_rep.counterexample.expect("auto counterexample");
        assert_ne!(auto_cx.spec_output, auto_cx.candidate_output);
    }

    #[test]
    fn proves_equivalence_and_matches_wasmtime() {
        // Commuted a + b == b + a
        let add_ab = make_mod(
            2,
            vec![
                Instr::LocalGet { index: 0 },
                Instr::LocalGet { index: 1 },
                Instr::I32Add,
                Instr::Return,
            ],
        );
        let add_ba = make_mod(
            2,
            vec![
                Instr::LocalGet { index: 1 },
                Instr::LocalGet { index: 0 },
                Instr::I32Add,
                Instr::Return,
            ],
        );
        let rep = check_equivalence(&add_ab, &add_ba, SolverBackend::Auto).expect("equiv check");
        assert!(rep.equivalent);
        assert!(rep.counterexample.is_none());

        // Check pure-Rust evaluator parity against Wasmtime across all checked-in i32 .vcir files.
        let prog_dir = Path::new(env!("CARGO_MANIFEST_DIR")).join("../../benchmarks/programs");
        for entry in std::fs::read_dir(&prog_dir).expect("read programs dir") {
            let path = entry.expect("entry").path();
            if path.extension().and_then(|s| s.to_str()) != Some("vcir") {
                continue;
            }
            let bytes = std::fs::read(&path).expect("read vcir");
            let m = Module::parse_json_slice(&bytes).expect("parse vcir");
            let Ok(ir) = CompiledI32Ir::new(&m) else {
                continue;
            };
            let wasm = lower_module(&m).expect("lower");
            let compiled = CompiledModule::new(&wasm).expect("compile");
            let mut sess = compiled.prepare_invoke(&m.export_name).expect("prepare");
            let sample_vals = [0i32, 1, -1, 2, -2, 42, -42, i32::MAX, i32::MIN];
            for k in 0..8 {
                let args: Vec<i32> = (0..ir.num_params())
                    .map(|p| sample_vals[(k + p * 3) % sample_vals.len()])
                    .collect();
                let got_ir = ir.eval(&args).expect("ir eval");
                let got_wasm = sess
                    .invoke_i32_return(
                        &args,
                        Limits {
                            fuel: 50_000,
                            max_wall_ms: None,
                        },
                    )
                    .expect("wasm eval");
                assert_eq!(got_ir, got_wasm, "parity mismatch in {}", path.display());
            }
        }
    }
}
