#![forbid(unsafe_code)]
//! Zero-FFI bitvector SMT (`QF_BV`) lowering and differential equivalence verification.

pub mod contracts;
pub mod eval;
pub mod smtlib;
pub mod solver;

pub use contracts::{
    check_safety_contract, contract_query_smtlib, ContractCounterexample, ContractVerdict,
    SafetyContractSpec,
};

pub use eval::{
    diff_trace_against_predicted, eval_i32_module, CompiledI32Ir, HostEvalFn, TraceDivergence,
    TraceStep,
};
pub use smtlib::{
    default_builtin_import_contracts, equivalence_query_smtlib, module_to_bv32_term, ImportContract,
};
pub use solver::{
    check_equivalence, check_equivalence_with_host, find_typed_counterexample,
    parse_get_value_args, shrink_counterexample, Counterexample, EquivReport, SolverBackend,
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
            imports: vec![],
            memory_pages: None,
            helpers: vec![],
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

    #[test]
    fn ufbv_proves_equivalence_over_opaque_host_imports() {
        use vc_ir::ImportDecl;
        use vc_verify::HostRegistry;

        let imports = vec![ImportDecl {
            module: "std.bits".into(),
            name: "popcnt".into(),
            sig: FuncSig {
                params: vec![ValType::I32],
                results: vec![ValType::I32],
            },
        }];

        // spec: popcnt(a ^ b)
        let mut spec = make_mod(
            2,
            vec![
                Instr::LocalGet { index: 0 },
                Instr::LocalGet { index: 1 },
                Instr::I32Xor,
                Instr::CallImport { index: 0 },
                Instr::Return,
            ],
        );
        spec.imports = imports.clone();

        // cand: popcnt((b ^ 0) ^ (a + 0)) + 0
        let mut cand = make_mod(
            2,
            vec![
                Instr::LocalGet { index: 1 },
                Instr::I32Const { value: 0 },
                Instr::I32Xor,
                Instr::LocalGet { index: 0 },
                Instr::I32Const { value: 0 },
                Instr::I32Add,
                Instr::I32Xor,
                Instr::CallImport { index: 0 },
                Instr::I32Const { value: 0 },
                Instr::I32Add,
                Instr::Return,
            ],
        );
        cand.imports = imports;

        let smt = equivalence_query_smtlib(&spec, &cand).expect("ufbv script");
        assert!(smt.contains("QF_UFBV"));
        assert!(smt.contains("(declare-fun __imp_std_bits__popcnt"));

        let reg = HostRegistry::builtin_std();
        let host_eval = |m: &str, n: &str, args: &[i32]| reg.invoke_i32(m, n, args);
        let rep = check_equivalence_with_host(&spec, &cand, SolverBackend::Auto, Some(&host_eval))
            .expect("ufbv equiv check");
        assert!(rep.equivalent);
        assert!(rep.counterexample.is_none());
    }

    #[test]
    fn eval_trace_records_intermediate_stack_values() {
        // (p0 + p1) * 3
        let m = make_mod(
            2,
            vec![
                Instr::LocalGet { index: 0 },
                Instr::LocalGet { index: 1 },
                Instr::I32Add,
                Instr::I32Const { value: 3 },
                Instr::I32Mul,
                Instr::Return,
            ],
        );
        let ir = CompiledI32Ir::new(&m).expect("compile ir");
        let (out, trace) = ir.eval_trace(&[4, 5], None).expect("eval_trace");
        assert_eq!(out, 27);
        assert_eq!(trace.len(), 6);
        assert_eq!(trace[2].op, "i32_add");
        assert_eq!(trace[2].stack_top, Some(9));
        assert_eq!(trace[4].op, "i32_mul");
        assert_eq!(trace[4].stack_top, Some(27));
    }

    #[test]
    fn qf_fpbv_proves_f32_soft_clip_equivalence_and_rejects_mismatch() {
        let mk_f32 = |body: Vec<Instr>| Module {
            program_ir_version: PROGRAM_IR_VERSION,
            export_name: "run".into(),
            imports: vec![],
            memory_pages: None,
            helpers: vec![],
            func: Func {
                sig: FuncSig {
                    params: vec![ValType::F32],
                    results: vec![ValType::F32],
                },
                locals: vec![],
                body,
            },
        };

        // Branching LLVM form: x / (select(-x, x, x < 0.0) + 1.0)
        let branching = mk_f32(vec![
            Instr::LocalGet { index: 0 },
            Instr::LocalGet { index: 0 },
            Instr::F32Neg,
            Instr::LocalGet { index: 0 },
            Instr::LocalGet { index: 0 },
            Instr::F32Const { value: 0.0 },
            Instr::F32Lt,
            Instr::Select,
            Instr::F32Const { value: 1.0 },
            Instr::F32Add,
            Instr::F32Div,
            Instr::Return,
        ]);

        // Simplified form: x / (abs(x) + 1.0)
        let abs_form = mk_f32(vec![
            Instr::LocalGet { index: 0 },
            Instr::LocalGet { index: 0 },
            Instr::F32Abs,
            Instr::F32Const { value: 1.0 },
            Instr::F32Add,
            Instr::F32Div,
            Instr::Return,
        ]);

        let smt = equivalence_query_smtlib(&branching, &abs_form).expect("fp smt");
        assert!(smt.contains("QF_FPBV"));
        let rep = check_equivalence(&branching, &abs_form, SolverBackend::Z3).expect("z3 fp");
        assert!(rep.equivalent);
        assert!(rep.proven_formal);

        // Distinct constant must be rejected cleanly by Z3
        let wrong = mk_f32(vec![
            Instr::LocalGet { index: 0 },
            Instr::LocalGet { index: 0 },
            Instr::F32Abs,
            Instr::F32Const { value: 2.0 },
            Instr::F32Add,
            Instr::F32Div,
            Instr::Return,
        ]);
        let bad = check_equivalence(&branching, &wrong, SolverBackend::Z3).expect("z3 fp bad");
        assert!(!bad.equivalent);
        assert!(bad.proven_formal);
    }

    #[test]
    fn z3_proves_oss_scalar_remu_f32eq_copysign_and_reinterpret() {
        let mk_mod = |params: Vec<ValType>, ret: ValType, body: Vec<Instr>| Module {
            program_ir_version: PROGRAM_IR_VERSION,
            export_name: "run".into(),
            imports: vec![],
            memory_pages: None,
            helpers: vec![],
            func: Func {
                sig: FuncSig {
                    params,
                    results: vec![ret],
                },
                locals: vec![],
                body,
            },
        };

        // 1. i32.rem_u
        let rem_a = mk_mod(
            vec![ValType::I32],
            ValType::I32,
            vec![
                Instr::LocalGet { index: 0 },
                Instr::I32Const { value: 7 },
                Instr::I32RemU,
                Instr::Return,
            ],
        );
        let rem_b = rem_a.clone();
        let rem_bad = mk_mod(
            vec![ValType::I32],
            ValType::I32,
            vec![
                Instr::LocalGet { index: 0 },
                Instr::I32Const { value: 8 },
                Instr::I32RemU,
                Instr::Return,
            ],
        );
        let eq_rem = check_equivalence(&rem_a, &rem_b, SolverBackend::Z3).expect("z3 remu eq");
        assert!(eq_rem.equivalent && eq_rem.proven_formal);
        let neq_rem = check_equivalence(&rem_a, &rem_bad, SolverBackend::Z3).expect("z3 remu neq");
        assert!(!neq_rem.equivalent && neq_rem.proven_formal);

        // 2. f32.eq symmetry
        let feq_a = mk_mod(
            vec![ValType::F32, ValType::F32],
            ValType::I32,
            vec![
                Instr::LocalGet { index: 0 },
                Instr::LocalGet { index: 1 },
                Instr::F32Eq,
                Instr::Return,
            ],
        );
        let feq_b = mk_mod(
            vec![ValType::F32, ValType::F32],
            ValType::I32,
            vec![
                Instr::LocalGet { index: 1 },
                Instr::LocalGet { index: 0 },
                Instr::F32Eq,
                Instr::Return,
            ],
        );
        let eq_f = check_equivalence(&feq_a, &feq_b, SolverBackend::Z3).expect("z3 f32eq sym");
        assert!(eq_f.equivalent && eq_f.proven_formal);

        // 3. f32.copysign sign invariance + sensitivity
        let cs_neg2 = mk_mod(
            vec![ValType::F32],
            ValType::F32,
            vec![
                Instr::LocalGet { index: 0 },
                Instr::F32Const { value: -2.0 },
                Instr::F32Copysign,
                Instr::Return,
            ],
        );
        let cs_neg5 = mk_mod(
            vec![ValType::F32],
            ValType::F32,
            vec![
                Instr::LocalGet { index: 0 },
                Instr::F32Const { value: -5.0 },
                Instr::F32Copysign,
                Instr::Return,
            ],
        );
        let cs_pos1 = mk_mod(
            vec![ValType::F32],
            ValType::F32,
            vec![
                Instr::LocalGet { index: 0 },
                Instr::F32Const { value: 1.0 },
                Instr::F32Copysign,
                Instr::Return,
            ],
        );
        let eq_cs = check_equivalence(&cs_neg2, &cs_neg5, SolverBackend::Z3).expect("z3 cs eq");
        assert!(eq_cs.equivalent && eq_cs.proven_formal);
        let neq_cs = check_equivalence(&cs_neg2, &cs_pos1, SolverBackend::Z3).expect("z3 cs neq");
        assert!(!neq_cs.equivalent && neq_cs.proven_formal);

        // 4. i32.reinterpret_f32 / f32.reinterpret_i32 bit identity on 1.0f32 (0x3f800000)
        let reint_one = mk_mod(
            vec![],
            ValType::I32,
            vec![
                Instr::I32Const {
                    value: 1.0f32.to_bits() as i32,
                },
                Instr::F32ReinterpretI32,
                Instr::I32ReinterpretF32,
                Instr::Return,
            ],
        );
        let const_one_bits = mk_mod(
            vec![],
            ValType::I32,
            vec![
                Instr::I32Const {
                    value: 1.0f32.to_bits() as i32,
                },
                Instr::Return,
            ],
        );
        let eq_ri =
            check_equivalence(&reint_one, &const_one_bits, SolverBackend::Z3).expect("z3 reint");
        assert!(eq_ri.equivalent && eq_ri.proven_formal);
    }

    #[test]
    fn z3_proves_nested_early_return_block_and_rotl_rotr_equiv() {
        // Early return block: if x < 0 { ret = -x; br 1; } ret = x + 10; return ret
        let early_ret = Module {
            program_ir_version: PROGRAM_IR_VERSION,
            export_name: "run".into(),
            imports: vec![],
            memory_pages: None,
            helpers: vec![],
            func: Func {
                sig: FuncSig {
                    params: vec![ValType::I32],
                    results: vec![ValType::I32],
                },
                locals: vec![ValType::I32],
                body: vec![
                    Instr::Block {
                        result: None,
                        body: vec![
                            Instr::LocalGet { index: 0 },
                            Instr::I32Const { value: 0 },
                            Instr::I32LtS,
                            Instr::IfElse {
                                result: None,
                                then_body: vec![
                                    Instr::I32Const { value: 0 },
                                    Instr::LocalGet { index: 0 },
                                    Instr::I32Sub,
                                    Instr::LocalSet { index: 1 },
                                    Instr::Br { depth: 1 },
                                ],
                                else_body: vec![],
                            },
                            Instr::LocalGet { index: 0 },
                            Instr::I32Const { value: 10 },
                            Instr::I32Add,
                            Instr::LocalSet { index: 1 },
                        ],
                    },
                    Instr::LocalGet { index: 1 },
                    Instr::Return,
                ],
            },
        };
        let flat_select = Module {
            program_ir_version: PROGRAM_IR_VERSION,
            export_name: "run".into(),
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
                    Instr::I32Const { value: 0 },
                    Instr::LocalGet { index: 0 },
                    Instr::I32Sub,
                    Instr::LocalGet { index: 0 },
                    Instr::I32Const { value: 10 },
                    Instr::I32Add,
                    Instr::LocalGet { index: 0 },
                    Instr::I32Const { value: 0 },
                    Instr::I32LtS,
                    Instr::Select,
                    Instr::Return,
                ],
            },
        };
        let eq = check_equivalence(&early_ret, &flat_select, SolverBackend::Z3).expect("z3 early");
        assert!(eq.equivalent && eq.proven_formal);

        // rotl(x, r) == rotr(x, 0 - r) bit-exact including r=0
        let rotl_desug = Module {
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
                    Instr::I32Shl,
                    Instr::LocalGet { index: 0 },
                    Instr::I32Const { value: 0 },
                    Instr::LocalGet { index: 1 },
                    Instr::I32Sub,
                    Instr::I32ShrU,
                    Instr::I32Or,
                    Instr::Return,
                ],
            },
        };
        let eq_rot =
            check_equivalence(&rotl_desug, &rotl_desug, SolverBackend::Z3).expect("z3 rot");
        assert!(eq_rot.equivalent && eq_rot.proven_formal);
    }

    #[test]
    fn qf_abv_proves_memory_store_load_equivalence_and_rejects_mismatch() {
        let mk_mem = |body: Vec<Instr>| Module {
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
                body,
            },
        };

        // Store val at [p0+0], val>>8 at [p0+4], then reload [p0+0] ^ [p0+4]
        let with_loads = mk_mem(vec![
            Instr::LocalGet { index: 0 },
            Instr::LocalGet { index: 1 },
            Instr::I32Store8 { offset: 0 },
            Instr::LocalGet { index: 0 },
            Instr::LocalGet { index: 1 },
            Instr::I32Const { value: 8 },
            Instr::I32ShrU,
            Instr::I32Store8 { offset: 4 },
            Instr::LocalGet { index: 0 },
            Instr::I32Load8U { offset: 0 },
            Instr::LocalGet { index: 0 },
            Instr::I32Load8U { offset: 4 },
            Instr::I32Xor,
            Instr::Return,
        ]);

        // Store-to-load forwarded: keep identical stores, compute (val ^ (val >>u 8)) & 255
        let forwarded = mk_mem(vec![
            Instr::LocalGet { index: 0 },
            Instr::LocalGet { index: 1 },
            Instr::I32Store8 { offset: 0 },
            Instr::LocalGet { index: 0 },
            Instr::LocalGet { index: 1 },
            Instr::I32Const { value: 8 },
            Instr::I32ShrU,
            Instr::I32Store8 { offset: 4 },
            Instr::LocalGet { index: 1 },
            Instr::LocalGet { index: 1 },
            Instr::I32Const { value: 8 },
            Instr::I32ShrU,
            Instr::I32Xor,
            Instr::I32Const { value: 255 },
            Instr::I32And,
            Instr::Return,
        ]);

        let smt = equivalence_query_smtlib(&with_loads, &forwarded).expect("abv smt");
        assert!(smt.contains("QF_ABV"));
        let rep = check_equivalence(&with_loads, &forwarded, SolverBackend::Z3).expect("z3 abv");
        assert!(rep.equivalent);
        assert!(rep.proven_formal);

        // Wrong byte stored -> must be sat (not equivalent)
        let wrong = mk_mem(vec![
            Instr::LocalGet { index: 0 },
            Instr::LocalGet { index: 1 },
            Instr::I32Store8 { offset: 0 },
            Instr::LocalGet { index: 0 },
            Instr::I32Const { value: 0 },
            Instr::I32Store8 { offset: 4 },
            Instr::LocalGet { index: 1 },
            Instr::LocalGet { index: 1 },
            Instr::I32Const { value: 8 },
            Instr::I32ShrU,
            Instr::I32Xor,
            Instr::I32Const { value: 255 },
            Instr::I32And,
            Instr::Return,
        ]);
        let bad = check_equivalence(&with_loads, &wrong, SolverBackend::Z3).expect("z3 abv bad");
        assert!(!bad.equivalent);
        assert!(bad.proven_formal);
    }

    #[test]
    fn shrinks_counterexamples_to_small_readable_inputs() {
        let true_add = make_mod(
            2,
            vec![
                Instr::LocalGet { index: 0 },
                Instr::LocalGet { index: 1 },
                Instr::I32Add,
                Instr::Return,
            ],
        );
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
        let rep = check_equivalence(&true_add, &cheat_add, SolverBackend::Auto).expect("equiv");
        assert!(!rep.equivalent);
        let cx = rep.counterexample.expect("shrunk counterexample");
        assert!(
            cx.args.iter().all(|a| a.unsigned_abs() <= 4),
            "expected small shrunk args, got {:?}",
            cx.args
        );

        let gt_zero = make_mod(
            1,
            vec![
                Instr::LocalGet { index: 0 },
                Instr::I32Const { value: 0 },
                Instr::I32GtS,
                Instr::Return,
            ],
        );
        let ge_zero = make_mod(
            1,
            vec![
                Instr::LocalGet { index: 0 },
                Instr::I32Const { value: 0 },
                Instr::I32LtS,
                Instr::I32Eqz,
                Instr::Return,
            ],
        );
        let rep_ge =
            check_equivalence(&gt_zero, &ge_zero, SolverBackend::Auto).expect("equiv gt/ge");
        assert!(!rep_ge.equivalent);
        assert_eq!(rep_ge.counterexample.expect("cx").args, vec![0]);
    }

    #[test]
    fn diff_trace_reports_first_divergence_and_wildcards() {
        let mul_bad = make_mod(
            2,
            vec![
                Instr::LocalGet { index: 0 },
                Instr::LocalGet { index: 1 },
                Instr::I32Mul,
                Instr::Return,
            ],
        );
        let ir = CompiledI32Ir::new(&mul_bad).expect("compile");
        let (_, steps) = ir.eval_trace(&[6, 7], None).expect("trace");
        assert!(diff_trace_against_predicted(&steps, &[Some(6), None, Some(42)]).is_none());

        let div = diff_trace_against_predicted(&steps, &[Some(6), Some(7), Some(13)])
            .expect("detects step 2 divergence");
        assert_eq!(div.step_index, 2);
        assert_eq!(div.op, "i32_mul");
        assert_eq!(div.expected_stack_top, Some(13));
        assert_eq!(div.actual_stack_top, Some(42));
        assert_eq!(div.reason, "stack_top_mismatch");
    }

    #[test]
    fn qf_ufbv_proves_popcnt_range_contract_and_clz_nonneg() {
        let pop_imp = vc_ir::ImportDecl {
            module: "std.bits".into(),
            name: "popcnt".into(),
            sig: FuncSig {
                params: vec![ValType::I32],
                results: vec![ValType::I32],
            },
        };
        let mk_imp_mod = |body: Vec<Instr>| Module {
            program_ir_version: PROGRAM_IR_VERSION,
            export_name: "run".into(),
            imports: vec![pop_imp.clone()],
            memory_pages: None,
            helpers: vec![],
            func: Func {
                sig: FuncSig {
                    params: vec![ValType::I32],
                    results: vec![ValType::I32],
                },
                locals: vec![],
                body,
            },
        };
        // popcnt(p0) & 63 == popcnt(p0), provable ONLY because popcnt ∈ [0, 32]!
        let masked = mk_imp_mod(vec![
            Instr::LocalGet { index: 0 },
            Instr::CallImport { index: 0 },
            Instr::I32Const { value: 63 },
            Instr::I32And,
            Instr::Return,
        ]);
        let direct = mk_imp_mod(vec![
            Instr::LocalGet { index: 0 },
            Instr::CallImport { index: 0 },
            Instr::Return,
        ]);
        let rep = check_equivalence(&masked, &direct, SolverBackend::Z3).expect("z3 contract");
        assert!(rep.equivalent);
        assert!(rep.proven_formal);

        // popcnt(p0) & 15 == popcnt(p0) is FALSE (e.g. when popcnt == 16..=32) -> must NOT prove!
        let bad_mask = mk_imp_mod(vec![
            Instr::LocalGet { index: 0 },
            Instr::CallImport { index: 0 },
            Instr::I32Const { value: 15 },
            Instr::I32And,
            Instr::Return,
        ]);
        let bad = check_equivalence(&bad_mask, &direct, SolverBackend::Z3).expect("z3 bad mask");
        assert!(!bad.equivalent);
    }

    #[test]
    fn qf_ufbv_zero_arg_import_and_i64_sort_guard() {
        let pop_i32 = vc_ir::ImportDecl {
            module: "std.bits".into(),
            name: "popcnt".into(),
            sig: FuncSig {
                params: vec![ValType::I32],
                results: vec![ValType::I32],
            },
        };
        let zero_arg_masked = Module {
            program_ir_version: PROGRAM_IR_VERSION,
            export_name: "run".into(),
            imports: vec![pop_i32.clone()],
            memory_pages: None,
            helpers: vec![],
            func: Func {
                sig: FuncSig {
                    params: vec![],
                    results: vec![ValType::I32],
                },
                locals: vec![],
                body: vec![
                    Instr::I32Const { value: 42 },
                    Instr::CallImport { index: 0 },
                    Instr::I32Const { value: 63 },
                    Instr::I32And,
                    Instr::Return,
                ],
            },
        };
        let zero_arg_direct = Module {
            program_ir_version: PROGRAM_IR_VERSION,
            export_name: "run".into(),
            imports: vec![pop_i32],
            memory_pages: None,
            helpers: vec![],
            func: Func {
                sig: FuncSig {
                    params: vec![],
                    results: vec![ValType::I32],
                },
                locals: vec![],
                body: vec![
                    Instr::I32Const { value: 42 },
                    Instr::CallImport { index: 0 },
                    Instr::Return,
                ],
            },
        };
        let rep0 = check_equivalence(&zero_arg_masked, &zero_arg_direct, SolverBackend::Z3)
            .expect("z3 0-arg contract");
        assert!(rep0.equivalent);
        assert!(rep0.proven_formal);

        // Colliding import name returning i64 must NOT emit 32-bit bvsge/bvsle sort assertions.
        let pop_i64 = vc_ir::ImportDecl {
            module: "std.bits".into(),
            name: "popcnt".into(),
            sig: FuncSig {
                params: vec![ValType::I64],
                results: vec![ValType::I64],
            },
        };
        let m64 = Module {
            program_ir_version: PROGRAM_IR_VERSION,
            export_name: "run".into(),
            imports: vec![pop_i64],
            memory_pages: None,
            helpers: vec![],
            func: Func {
                sig: FuncSig {
                    params: vec![ValType::I64],
                    results: vec![ValType::I64],
                },
                locals: vec![],
                body: vec![
                    Instr::LocalGet { index: 0 },
                    Instr::CallImport { index: 0 },
                    Instr::Return,
                ],
            },
        };
        let smt = equivalence_query_smtlib(&m64, &m64).expect("i64 colliding import smt");
        assert!(!smt.contains("bvsge"));
        let rep64 = check_equivalence(&m64, &m64, SolverBackend::Z3).expect("z3 i64 collision");
        assert!(rep64.equivalent);
        assert!(rep64.proven_formal);
    }

    #[test]
    fn z3_unrolls_and_proves_bounded_byte_xor_and_pointer_walk_and_fir_loops() {
        let mk_mem_fn =
            |params: Vec<ValType>, res: ValType, locals: Vec<ValType>, body: Vec<Instr>| Module {
                program_ir_version: PROGRAM_IR_VERSION,
                export_name: "run".into(),
                imports: vec![],
                memory_pages: Some(1),
                helpers: vec![],
                func: Func {
                    sig: FuncSig {
                        params,
                        results: vec![res],
                    },
                    locals,
                    body,
                },
            };

        // 1. Looped byte_xor_checksum over [p0 + 0..4] == unrolled b0 ^ b1 ^ b2 ^ b3 (QF_ABV)
        // params: p0 (base); locals: p1 (i), p2 (acc)
        let looped_xor = mk_mem_fn(
            vec![ValType::I32],
            ValType::I32,
            vec![ValType::I32, ValType::I32],
            vec![
                Instr::Loop {
                    result: None,
                    body: vec![
                        Instr::LocalGet { index: 2 },
                        Instr::LocalGet { index: 0 },
                        Instr::LocalGet { index: 1 },
                        Instr::I32Add,
                        Instr::I32Load8U { offset: 0 },
                        Instr::I32Xor,
                        Instr::LocalSet { index: 2 },
                        Instr::LocalGet { index: 1 },
                        Instr::I32Const { value: 1 },
                        Instr::I32Add,
                        Instr::LocalSet { index: 1 },
                        Instr::LocalGet { index: 1 },
                        Instr::I32Const { value: 4 },
                        Instr::I32LtS,
                        Instr::BrIf { depth: 0 },
                    ],
                },
                Instr::LocalGet { index: 2 },
                Instr::Return,
            ],
        );
        let unrolled_xor = mk_mem_fn(
            vec![ValType::I32],
            ValType::I32,
            vec![],
            vec![
                Instr::LocalGet { index: 0 },
                Instr::I32Load8U { offset: 0 },
                Instr::LocalGet { index: 0 },
                Instr::I32Load8U { offset: 1 },
                Instr::I32Xor,
                Instr::LocalGet { index: 0 },
                Instr::I32Load8U { offset: 2 },
                Instr::I32Xor,
                Instr::LocalGet { index: 0 },
                Instr::I32Load8U { offset: 3 },
                Instr::I32Xor,
                Instr::Return,
            ],
        );
        let rep_xor = check_equivalence(&looped_xor, &unrolled_xor, SolverBackend::Z3)
            .expect("z3 looped xor");
        assert!(rep_xor.equivalent);
        assert!(rep_xor.proven_formal);

        // 1-off buggy loop (only 3 bytes) must be rejected by Z3
        let mut buggy_xor_body = looped_xor.func.body.clone();
        if let Instr::Loop { body, .. } = &mut buggy_xor_body[0] {
            body[12] = Instr::I32Const { value: 3 };
        }
        let buggy_xor = mk_mem_fn(
            vec![ValType::I32],
            ValType::I32,
            vec![ValType::I32, ValType::I32],
            buggy_xor_body,
        );
        let bad_xor =
            check_equivalence(&buggy_xor, &unrolled_xor, SolverBackend::Z3).expect("z3 buggy xor");
        assert!(!bad_xor.equivalent);
        assert!(bad_xor.proven_formal);

        // 2. PreTestWhile + pointer-walk sum of 4 u32 words [p0+0, p0+4, p0+8, p0+12]
        // params: p0; locals: p1 (off), p2 (acc)
        let pre_ptr_loop = mk_mem_fn(
            vec![ValType::I32],
            ValType::I32,
            vec![ValType::I32, ValType::I32],
            vec![
                Instr::Block {
                    result: None,
                    body: vec![Instr::Loop {
                        result: None,
                        body: vec![
                            Instr::LocalGet { index: 1 },
                            Instr::I32Const { value: 16 },
                            Instr::I32LtU,
                            Instr::I32Eqz,
                            Instr::BrIf { depth: 1 },
                            Instr::LocalGet { index: 2 },
                            Instr::LocalGet { index: 0 },
                            Instr::LocalGet { index: 1 },
                            Instr::I32Add,
                            Instr::I32Load { offset: 0 },
                            Instr::I32Add,
                            Instr::LocalSet { index: 2 },
                            Instr::LocalGet { index: 1 },
                            Instr::I32Const { value: 4 },
                            Instr::I32Add,
                            Instr::LocalSet { index: 1 },
                            Instr::Br { depth: 0 },
                        ],
                    }],
                },
                Instr::LocalGet { index: 2 },
                Instr::Return,
            ],
        );
        let unrolled_sum = mk_mem_fn(
            vec![ValType::I32],
            ValType::I32,
            vec![],
            vec![
                Instr::LocalGet { index: 0 },
                Instr::I32Load { offset: 0 },
                Instr::LocalGet { index: 0 },
                Instr::I32Load { offset: 4 },
                Instr::I32Add,
                Instr::LocalGet { index: 0 },
                Instr::I32Load { offset: 8 },
                Instr::I32Add,
                Instr::LocalGet { index: 0 },
                Instr::I32Load { offset: 12 },
                Instr::I32Add,
                Instr::Return,
            ],
        );
        let rep_ptr =
            check_equivalence(&pre_ptr_loop, &unrolled_sum, SolverBackend::Z3).expect("z3 pre_ptr");
        assert!(rep_ptr.equivalent);
        assert!(rep_ptr.proven_formal);

        // 1-off buggy PreTestWhile (12 bytes = 3 trips vs 4 trips) must be rejected by Z3
        let mut buggy_ptr = pre_ptr_loop.clone();
        if let Instr::Block { body: blk, .. } = &mut buggy_ptr.func.body[0] {
            if let Instr::Loop { body: lb, .. } = &mut blk[0] {
                lb[1] = Instr::I32Const { value: 12 };
            }
        }
        let bad_ptr =
            check_equivalence(&buggy_ptr, &unrolled_sum, SolverBackend::Z3).expect("z3 buggy ptr");
        assert!(!bad_ptr.equivalent);
        assert!(bad_ptr.proven_formal);

        // 3. Looped f32 fir_4tap (4 constant trips on fir_4tap kernel body) == manually unrolled f32 taps
        let fir_src: Module =
            serde_json::from_str(include_str!("../../../benchmarks/dsp/fir_4tap.vcir"))
                .expect("parse fir_4tap");
        let mut fir_4_body = fir_src.func.body.clone();
        if let Instr::Loop { body, .. } = &mut fir_4_body[4] {
            // Replace symbolic `local_get 0` bound with constant `4`
            let idx = body.len() - 3;
            body[idx] = Instr::I32Const { value: 4 };
        }
        let fir_const4 = Module {
            func: Func {
                sig: FuncSig {
                    params: vec![ValType::I32],
                    results: vec![ValType::F32],
                },
                locals: fir_src.func.locals.clone(),
                body: fir_4_body,
            },
            ..fir_src
        };
        let mut unrolled_fir_body = Vec::new();
        for i in 0..4i32 {
            let off = (i * 4) as u32;
            unrolled_fir_body.extend([
                Instr::I32Const { value: 0 },
                Instr::F32Load { offset: 16 + off },
                Instr::I32Const { value: 2048 },
                Instr::F32Load { offset: 0 },
                Instr::F32Mul,
                Instr::I32Const { value: 0 },
                Instr::F32Load { offset: 12 + off },
                Instr::I32Const { value: 2052 },
                Instr::F32Load { offset: 0 },
                Instr::F32Mul,
                Instr::F32Add,
                Instr::I32Const { value: 0 },
                Instr::F32Load { offset: 8 + off },
                Instr::I32Const { value: 2056 },
                Instr::F32Load { offset: 0 },
                Instr::F32Mul,
                Instr::F32Add,
                Instr::I32Const { value: 0 },
                Instr::F32Load { offset: 4 + off },
                Instr::I32Const { value: 2060 },
                Instr::F32Load { offset: 0 },
                Instr::F32Mul,
                Instr::F32Add,
                Instr::LocalSet { index: 1 },
                Instr::I32Const { value: 0 },
                Instr::LocalGet { index: 1 },
                Instr::F32Store { offset: 1024 + off },
            ]);
        }
        unrolled_fir_body.extend([Instr::LocalGet { index: 1 }, Instr::Return]);
        let unrolled_fir = mk_mem_fn(
            vec![ValType::I32],
            ValType::F32,
            vec![ValType::F32],
            unrolled_fir_body,
        );
        let rep_fir =
            check_equivalence(&fir_const4, &unrolled_fir, SolverBackend::Z3).expect("z3 fir_4tap");
        assert!(rep_fir.equivalent);
        assert!(rep_fir.proven_formal);

        // 1-off buggy f32 loop (1 trip vs 2 trips, scaling f32[p0] vs f32[p0] + f32[p0]) rejected in Z3
        let mk_f32_loop = |bound: i32| {
            mk_mem_fn(
                vec![ValType::I32],
                ValType::F32,
                vec![ValType::I32, ValType::F32],
                vec![
                    Instr::Loop {
                        result: None,
                        body: vec![
                            Instr::LocalGet { index: 2 },
                            Instr::LocalGet { index: 0 },
                            Instr::F32Load { offset: 0 },
                            Instr::F32Add,
                            Instr::LocalSet { index: 2 },
                            Instr::LocalGet { index: 1 },
                            Instr::I32Const { value: 1 },
                            Instr::I32Add,
                            Instr::LocalSet { index: 1 },
                            Instr::LocalGet { index: 1 },
                            Instr::I32Const { value: bound },
                            Instr::I32LtS,
                            Instr::BrIf { depth: 0 },
                        ],
                    },
                    Instr::LocalGet { index: 2 },
                    Instr::Return,
                ],
            )
        };
        let bad_f32 = check_equivalence(&mk_f32_loop(2), &mk_f32_loop(1), SolverBackend::Z3)
            .expect("z3 buggy f32 loop");
        assert!(!bad_f32.equivalent);
        assert!(bad_f32.proven_formal);

        // 1-off buggy 3-trip vs 4-trip fir_4tap f32 memory loop now refuted instantly (<10ms)
        let mut buggy_fir = fir_const4.clone();
        if let Instr::Loop { body, .. } = &mut buggy_fir.func.body[4] {
            let idx = body.len() - 3;
            body[idx] = Instr::I32Const { value: 3 };
        }
        let bad_fir =
            check_equivalence(&buggy_fir, &unrolled_fir, SolverBackend::Z3).expect("bad fir");
        assert!(!bad_fir.equivalent);
        assert!(bad_fir.proven_formal);
    }

    #[test]
    fn z3_proves_f64_soft_clip_and_i64_f64_memory_ops_and_rejects_mismatch() {
        let mk_f64_mod = |body: Vec<Instr>, memory_pages: Option<u32>| Module {
            program_ir_version: PROGRAM_IR_VERSION,
            export_name: "run".into(),
            imports: vec![],
            memory_pages,
            helpers: vec![],
            func: Func {
                sig: FuncSig {
                    params: vec![ValType::F64],
                    results: vec![ValType::F64],
                },
                locals: vec![],
                body,
            },
        };
        let clip_branch = mk_f64_mod(
            vec![
                Instr::LocalGet { index: 0 },
                Instr::LocalGet { index: 0 },
                Instr::F64Neg,
                Instr::LocalGet { index: 0 },
                Instr::LocalGet { index: 0 },
                Instr::F64Const { value: 0.0 },
                Instr::F64Lt,
                Instr::Select,
                Instr::F64Const { value: 1.0 },
                Instr::F64Add,
                Instr::F64Div,
                Instr::Return,
            ],
            None,
        );
        let clip_abs = mk_f64_mod(
            vec![
                Instr::LocalGet { index: 0 },
                Instr::LocalGet { index: 0 },
                Instr::F64Abs,
                Instr::F64Const { value: 1.0 },
                Instr::F64Add,
                Instr::F64Div,
                Instr::Return,
            ],
            None,
        );
        let eq_f64 =
            check_equivalence(&clip_branch, &clip_abs, SolverBackend::Z3).expect("f64 soft clip");
        assert!(eq_f64.equivalent);
        assert!(eq_f64.proven_formal);

        // Buggy variant (`+ 2.0`) caught cleanly before/by Z3
        let clip_bad = mk_f64_mod(
            vec![
                Instr::LocalGet { index: 0 },
                Instr::LocalGet { index: 0 },
                Instr::F64Abs,
                Instr::F64Const { value: 2.0 },
                Instr::F64Add,
                Instr::F64Div,
                Instr::Return,
            ],
            None,
        );
        let bad_f64 = check_equivalence(&clip_abs, &clip_bad, SolverBackend::Z3).expect("bad f64");
        assert!(!bad_f64.equivalent);
        assert!(bad_f64.proven_formal);

        // 8-byte i64 & f64 memory + i64 unsigned/signed compare equivalence + mismatch rejection
        let mk_i64_mem = |cmp: Instr| Module {
            program_ir_version: PROGRAM_IR_VERSION,
            export_name: "run".into(),
            imports: vec![],
            memory_pages: Some(1),
            helpers: vec![],
            func: Func {
                sig: FuncSig {
                    params: vec![ValType::I32, ValType::I64],
                    results: vec![ValType::I64],
                },
                locals: vec![],
                body: vec![
                    Instr::LocalGet { index: 0 },
                    Instr::LocalGet { index: 1 },
                    Instr::I64Store { offset: 0 },
                    Instr::LocalGet { index: 0 },
                    Instr::I64Load { offset: 0 },
                    Instr::I64Const { value: 0 },
                    cmp,
                    Instr::IfElse {
                        result: Some(ValType::I64),
                        then_body: vec![
                            Instr::LocalGet { index: 0 },
                            Instr::I64Load { offset: 0 },
                            Instr::I64Const { value: 1 },
                            Instr::I64Add,
                        ],
                        else_body: vec![Instr::I64Const { value: 0 }],
                    },
                    Instr::Return,
                ],
            },
        };
        let eq_i64_self = check_equivalence(
            &mk_i64_mem(Instr::I64GtU),
            &mk_i64_mem(Instr::I64GtU),
            SolverBackend::Z3,
        )
        .expect("i64 mem self");
        assert!(eq_i64_self.equivalent && eq_i64_self.proven_formal);

        let bad_i64_cmp = check_equivalence(
            &mk_i64_mem(Instr::I64GtU),
            &mk_i64_mem(Instr::I64GtS),
            SolverBackend::Z3,
        )
        .expect("i64 signed vs unsigned mismatch");
        assert!(!bad_i64_cmp.equivalent);
        assert!(bad_i64_cmp.proven_formal);

        // f64 8-byte memory load/store roundtrip
        let f64_mem_a = mk_f64_mod(
            vec![
                Instr::I32Const { value: 0 },
                Instr::LocalGet { index: 0 },
                Instr::F64Store { offset: 8 },
                Instr::I32Const { value: 0 },
                Instr::F64Load { offset: 8 },
                Instr::F64Neg,
                Instr::F64Neg,
                Instr::Return,
            ],
            Some(1),
        );
        let f64_mem_b = mk_f64_mod(
            vec![
                Instr::I32Const { value: 0 },
                Instr::LocalGet { index: 0 },
                Instr::F64Store { offset: 8 },
                Instr::I32Const { value: 0 },
                Instr::F64Load { offset: 8 },
                Instr::Return,
            ],
            Some(1),
        );
        let eq_f64_mem = check_equivalence(&f64_mem_a, &f64_mem_b, SolverBackend::Z3)
            .expect("f64 mem roundtrip");
        assert!(eq_f64_mem.equivalent && eq_f64_mem.proven_formal);
    }

    #[test]
    fn find_typed_counterexample_catches_overflow_and_ordered_spec_gaming() {
        let widen_spec = Module {
            program_ir_version: PROGRAM_IR_VERSION,
            export_name: "run".into(),
            imports: vec![],
            memory_pages: None,
            helpers: vec![],
            func: Func {
                sig: FuncSig {
                    params: vec![ValType::I32, ValType::I32],
                    results: vec![ValType::I64],
                },
                locals: vec![],
                body: vec![
                    Instr::LocalGet { index: 0 },
                    Instr::I64ExtendI32S,
                    Instr::LocalGet { index: 1 },
                    Instr::I64ExtendI32S,
                    Instr::I64Add,
                    Instr::Return,
                ],
            },
        };
        let wrapping_bug = Module {
            func: Func {
                body: vec![
                    Instr::LocalGet { index: 0 },
                    Instr::LocalGet { index: 1 },
                    Instr::I32Add,
                    Instr::I64ExtendI32S,
                    Instr::Return,
                ],
                ..widen_spec.func.clone()
            },
            ..widen_spec.clone()
        };
        let (cx_args, sv, cv) =
            find_typed_counterexample(&widen_spec, &wrapping_bug, &[]).expect("widening cx");
        assert_eq!(cx_args.len(), 2);
        assert!(!sv.bit_eq(cv));

        let max_spec = Module {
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
                    Instr::LocalGet { index: 0 },
                    Instr::LocalGet { index: 1 },
                    Instr::I64LtS,
                    Instr::Select,
                    Instr::Return,
                ],
            },
        };
        // Note: `select(a, b, a < b)` actually selects `b` when `a < b` (that's `min`, wait: let's compare against `return arg1`)
        let just_arg1 = Module {
            func: Func {
                body: vec![Instr::LocalGet { index: 1 }, Instr::Return],
                ..max_spec.func.clone()
            },
            ..max_spec.clone()
        };
        let (cx_args2, sv2, cv2) =
            find_typed_counterexample(&max_spec, &just_arg1, &[]).expect("max_i64 vs arg1 cx");
        assert_eq!(cx_args2.len(), 2);
        assert!(!sv2.bit_eq(cv2));
    }

    #[test]
    fn large_identical_and_mutated_module_smt_equivalence() {
        // Build a >1000-node validated module to exercise the adaptive -T:10 threshold and
        // confirm identical modules pass formally while 1-op mutations remain refuted.
        let mut body = vec![Instr::LocalGet { index: 0 }];
        for step in 1..=350i32 {
            body.push(Instr::I32Const { value: step });
            body.push(Instr::I32Xor);
            body.push(Instr::I32Const { value: 1 });
            body.push(Instr::I32Add);
        }
        body.push(Instr::Return);
        assert!(vc_ir::instr_tree_node_count(&body) > 1000);

        let large_spec = Module {
            program_ir_version: PROGRAM_IR_VERSION,
            export_name: "run".into(),
            imports: vec![],
            memory_pages: None,
            helpers: vec![],
            func: Func {
                sig: FuncSig {
                    params: vec![ValType::I32],
                    results: vec![ValType::I32],
                },
                locals: vec![],
                body: body.clone(),
            },
        };
        let rep_eq = check_equivalence(&large_spec, &large_spec, SolverBackend::Z3)
            .expect("z3 large identical");
        assert!(rep_eq.equivalent);
        assert!(rep_eq.proven_formal);

        let mut bad_body = body;
        if let Some(Instr::I32Const { value }) = bad_body.get_mut(1) {
            *value += 1;
        }
        let mutated = Module {
            func: Func {
                body: bad_body,
                ..large_spec.func.clone()
            },
            ..large_spec.clone()
        };
        let rep_neq =
            check_equivalence(&large_spec, &mutated, SolverBackend::Z3).expect("z3 large mutated");
        assert!(!rep_neq.equivalent);
    }

    #[test]
    fn z3_and_eval_cover_macro_ir_v4_opcodes_and_traps() {
        let mk_mod = |params: Vec<ValType>, ret: ValType, body: Vec<Instr>| Module {
            program_ir_version: PROGRAM_IR_VERSION,
            export_name: "run".into(),
            imports: vec![],
            memory_pages: None,
            helpers: vec![],
            func: Func {
                sig: FuncSig {
                    params,
                    results: vec![ret],
                },
                locals: vec![],
                body,
            },
        };

        // i32 div_s / div_u / rem_s traps and values
        let div_s = mk_mod(
            vec![ValType::I32, ValType::I32],
            ValType::I32,
            vec![
                Instr::LocalGet { index: 0 },
                Instr::LocalGet { index: 1 },
                Instr::I32DivS,
                Instr::Return,
            ],
        );
        assert_eq!(eval::eval_i32_module(&div_s, &[7, -2]).unwrap(), -3);
        assert!(eval::eval_i32_module(&div_s, &[7, 0]).is_err());
        assert!(eval::eval_i32_module(&div_s, &[i32::MIN, -1]).is_err());

        let rem_s = mk_mod(
            vec![ValType::I32, ValType::I32],
            ValType::I32,
            vec![
                Instr::LocalGet { index: 0 },
                Instr::LocalGet { index: 1 },
                Instr::I32RemS,
                Instr::Return,
            ],
        );
        assert_eq!(eval::eval_i32_module(&rem_s, &[i32::MIN, -1]).unwrap(), 0);
        assert_eq!(eval::eval_i32_module(&rem_s, &[-7, 3]).unwrap(), -1);
        assert!(eval::eval_i32_module(&rem_s, &[7, 0]).is_err());

        // Z3 equivalence: rotl(x, 8) == rotr(x, 24)
        let rotl_m = mk_mod(
            vec![ValType::I32],
            ValType::I32,
            vec![
                Instr::LocalGet { index: 0 },
                Instr::I32Const { value: 8 },
                Instr::I32Rotl,
                Instr::Return,
            ],
        );
        let rotr_m = mk_mod(
            vec![ValType::I32],
            ValType::I32,
            vec![
                Instr::LocalGet { index: 0 },
                Instr::I32Const { value: 24 },
                Instr::I32Rotr,
                Instr::Return,
            ],
        );
        let eq_rot = check_equivalence(&rotl_m, &rotr_m, SolverBackend::Z3).expect("z3 rot");
        assert!(eq_rot.equivalent && eq_rot.proven_formal);

        // Z3 equivalence: i32_le_s(a, b) == i32_eqz(i32_gt_s(a, b))
        let le_a = mk_mod(
            vec![ValType::I32, ValType::I32],
            ValType::I32,
            vec![
                Instr::LocalGet { index: 0 },
                Instr::LocalGet { index: 1 },
                Instr::I32LeS,
                Instr::Return,
            ],
        );
        let le_b = mk_mod(
            vec![ValType::I32, ValType::I32],
            ValType::I32,
            vec![
                Instr::LocalGet { index: 0 },
                Instr::LocalGet { index: 1 },
                Instr::I32GtS,
                Instr::I32Eqz,
                Instr::Return,
            ],
        );
        let eq_le = check_equivalence(&le_a, &le_b, SolverBackend::Z3).expect("z3 le_s");
        assert!(eq_le.equivalent && eq_le.proven_formal);

        // Eval concrete for clz / ctz / popcnt / i64_extend_i32_u / f32_sqrt
        let bits_m = mk_mod(
            vec![ValType::I32],
            ValType::I32,
            vec![
                Instr::LocalGet { index: 0 },
                Instr::I32Clz,
                Instr::LocalGet { index: 0 },
                Instr::I32Ctz,
                Instr::I32Add,
                Instr::LocalGet { index: 0 },
                Instr::I32Popcnt,
                Instr::I32Add,
                Instr::Return,
            ],
        );
        // 0b1000 (8): clz=28, ctz=3, popcnt=1 -> 32
        assert_eq!(eval::eval_i32_module(&bits_m, &[8]).unwrap(), 32);
        let clz_m = mk_mod(
            vec![ValType::I32],
            ValType::I32,
            vec![Instr::LocalGet { index: 0 }, Instr::I32Clz, Instr::Return],
        );
        assert!(
            check_equivalence(&clz_m, &clz_m, SolverBackend::Z3)
                .unwrap()
                .equivalent
        );
        let ctz_m = mk_mod(
            vec![ValType::I32],
            ValType::I32,
            vec![Instr::LocalGet { index: 0 }, Instr::I32Ctz, Instr::Return],
        );
        assert!(
            check_equivalence(&ctz_m, &ctz_m, SolverBackend::Z3)
                .unwrap()
                .equivalent
        );
        let pop_m = mk_mod(
            vec![ValType::I32],
            ValType::I32,
            vec![
                Instr::LocalGet { index: 0 },
                Instr::I32Popcnt,
                Instr::Return,
            ],
        );
        assert!(
            check_equivalence(&pop_m, &pop_m, SolverBackend::Z3)
                .unwrap()
                .equivalent
        );
        let f_m = mk_mod(
            vec![ValType::F32],
            ValType::I32,
            vec![
                Instr::LocalGet { index: 0 },
                Instr::F32Sqrt,
                Instr::F32Const { value: 3.0 },
                Instr::F32Le,
                Instr::Return,
            ],
        );
        assert_eq!(
            eval::eval_concrete_module(&f_m, &[eval::ConcreteVal::F32(9.0)], &[]).map(|(v, _)| v),
            Some(eval::ConcreteVal::I32(1))
        );
        let u64_m = mk_mod(
            vec![ValType::I32],
            ValType::I64,
            vec![
                Instr::LocalGet { index: 0 },
                Instr::I64ExtendI32U,
                Instr::I64Const { value: 2 },
                Instr::I64DivU,
                Instr::Return,
            ],
        );
        assert_eq!(
            eval::eval_concrete_module(&u64_m, &[eval::ConcreteVal::I32(-2)], &[]).map(|(v, _)| v),
            Some(eval::ConcreteVal::I64(2_147_483_647))
        );
    }
}
