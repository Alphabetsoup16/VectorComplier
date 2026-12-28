//! Full-domain Z3/Bitwuzla safety contract proving for Program IR v2 (`v24`, Era 2).
//!
//! Lowers unary or multi-argument scalar Program IR v2 modules (including internal `call_local`
//! DAG helpers) into exact `QF_BV` / `QF_UFBV` SMT-LIB2 queries checking:
//! - [`SafetyContractSpec::OutputRange`] (`min_i32 <= f(x) <= max_i32` over all `i32^k`)
//! - [`SafetyContractSpec::OutputRangeI64`] (`min_i64 <= f(x) <= max_i64` over all `i64^k`)
//! - [`SafetyContractSpec::NonNegative`] (`f(x) >= 0` signed)
//! - [`SafetyContractSpec::Idempotent`] (`f(f(x)) == f(x)` for unary `T -> T`)
//! - [`SafetyContractSpec::FunctionalEquivalence`] (`f(x) == spec(x)` across full domain)

use std::collections::BTreeMap;
use std::fmt::Write as _;
use std::io::Write as _;
use std::process::{Command, Stdio};

use anyhow::{bail, ensure, Context, Result};
use serde::{Deserialize, Serialize};
use vc_ir::{validate_module, Module, ValType};

use crate::eval::CompiledI32Ir;
use crate::smtlib::{
    equivalence_query_smtlib, is_fp_type, module_to_smt_terms_with_ufs, smt_sort, uf_symbol_name,
    use_exact_fp,
};
use crate::solver::{check_equivalence, parse_get_value_args, SolverBackend};

/// Machine-checkable safety or functional contract over a validated Program IR v2 module.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(tag = "kind", rename_all = "snake_case")]
pub enum SafetyContractSpec {
    OutputRange { min_i32: i32, max_i32: i32 },
    OutputRangeI64 { min_i64: i64, max_i64: i64 },
    NonNegative,
    Idempotent,
    FunctionalEquivalence { spec_ir: Module },
}

impl SafetyContractSpec {
    /// Stable lowercase contract kind identifier.
    #[must_use]
    pub fn kind_name(&self) -> &'static str {
        match self {
            Self::OutputRange { .. } => "output_range",
            Self::OutputRangeI64 { .. } => "output_range_i64",
            Self::NonNegative => "non_negative",
            Self::Idempotent => "idempotent",
            Self::FunctionalEquivalence { .. } => "functional_equivalence",
        }
    }
}

/// Concrete counterexample refuting a safety contract (`sat` witness).
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct ContractCounterexample {
    pub args: Vec<i32>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub output: Option<i32>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub second_output: Option<i32>,
}

/// Formal verdict produced by [`check_safety_contract`].
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct ContractVerdict {
    pub kind: String,
    pub proven: bool,
    pub proven_formal: bool,
    pub solver: String,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub smt2: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub counterexample: Option<ContractCounterexample>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub details: Option<String>,
}

fn bv32_hex(v: i32) -> String {
    format!("#x{:08x}", v as u32)
}

fn bv64_hex(v: i64) -> String {
    format!("#x{:016x}", v as u64)
}

/// Build an SMT-LIB2 refutation query asserting that `contract` is violated on some input.
///
/// `unsat` means the contract holds across the entire bitvector domain.
pub fn contract_query_smtlib(module: &Module, contract: &SafetyContractSpec) -> Result<String> {
    validate_module(module)?;
    if let SafetyContractSpec::FunctionalEquivalence { spec_ir } = contract {
        return equivalence_query_smtlib(spec_ir, module);
    }

    ensure!(
        module.func.sig.results.len() == 1,
        "safety contract requires a single scalar result"
    );
    let ret_ty = module.func.sig.results[0];
    let params = &module.func.sig.params;

    match contract {
        SafetyContractSpec::OutputRange { min_i32, max_i32 } => {
            ensure!(
                min_i32 <= max_i32,
                "invalid output_range: min_i32 ({min_i32}) > max_i32 ({max_i32})"
            );
            ensure!(
                ret_ty == ValType::I32,
                "output_range requires i32 result (got {ret_ty:?})"
            );
        }
        SafetyContractSpec::OutputRangeI64 { min_i64, max_i64 } => {
            ensure!(
                min_i64 <= max_i64,
                "invalid output_range_i64: min_i64 ({min_i64}) > max_i64 ({max_i64})"
            );
            ensure!(
                ret_ty == ValType::I64,
                "output_range_i64 requires i64 result (got {ret_ty:?})"
            );
        }
        SafetyContractSpec::NonNegative => {
            ensure!(
                matches!(ret_ty, ValType::I32 | ValType::I64),
                "non_negative requires i32 or i64 result (got {ret_ty:?})"
            );
        }
        SafetyContractSpec::Idempotent => {
            ensure!(
                params.len() == 1 && params[0] == ret_ty,
                "idempotent requires unary T -> T signature (got {params:?} -> {ret_ty:?})"
            );
            ensure!(
                matches!(ret_ty, ValType::I32 | ValType::I64),
                "idempotent currently supports i32 or i64 signatures (got {ret_ty:?})"
            );
        }
        SafetyContractSpec::FunctionalEquivalence { .. } => unreachable!(),
    }

    let exact_fp = use_exact_fp(&[module]);
    let mut uf_decls: BTreeMap<(String, String), (String, Vec<ValType>, ValType)> = BTreeMap::new();
    let mut uf_names: BTreeMap<(String, String), String> = BTreeMap::new();
    let mut import_uses_fp = false;
    for imp in &module.imports {
        ensure!(
            imp.sig.results.len() == 1,
            "SMT import must return 1 scalar"
        );
        import_uses_fp |= !exact_fp
            && (imp.sig.params.iter().any(|p| is_fp_type(*p)) || is_fp_type(imp.sig.results[0]));
        let key = (imp.module.clone(), imp.name.clone());
        let sym = uf_symbol_name(imp);
        uf_decls.insert(
            key.clone(),
            (sym.clone(), imp.sig.params.clone(), imp.sig.results[0]),
        );
        uf_names.insert(key, sym);
    }

    let lowered = module_to_smt_terms_with_ufs(module, &uf_names, false, exact_fp, false)?;
    if lowered.uses_mem {
        ensure!(
            !matches!(contract, SafetyContractSpec::Idempotent),
            "safety contract `idempotent` does not support modules reading/writing linear memory"
        );
    }

    let uses_fp = import_uses_fp || lowered.uses_fp;
    let logic = match (uses_fp, lowered.uses_mem, uf_decls.is_empty()) {
        (true, _, _) => "ALL",
        (false, true, true) => "QF_ABV",
        (false, true, false) => "QF_AUFBV",
        (false, false, true) => "QF_BV",
        (false, false, false) => "QF_UFBV",
    };

    let ret_sort = smt_sort(ret_ty, exact_fp);
    let mut smt = String::new();
    let _ = writeln!(smt, "(set-logic {logic})");
    if lowered.uses_mem {
        smt.push_str("(declare-const mem0 (Array (_ BitVec 32) (_ BitVec 8)))\n");
    }
    for (sym, imp_params, imp_ret) in uf_decls.values() {
        let arg_sorts = imp_params
            .iter()
            .map(|t| smt_sort(*t, exact_fp))
            .collect::<Vec<_>>()
            .join(" ");
        let _ = writeln!(
            smt,
            "(declare-fun {sym} ({arg_sorts}) {})",
            smt_sort(*imp_ret, exact_fp)
        );
    }
    for (i, &pt) in params.iter().enumerate() {
        let _ = writeln!(smt, "(declare-const p{i} {})", smt_sort(pt, exact_fp));
    }
    for pred in &lowered.import_assertions {
        let _ = writeln!(smt, "(assert {pred})");
    }

    let call_expr = if params.is_empty() {
        let _ = writeln!(smt, "(define-fun __fn () {ret_sort} {})", lowered.ret_term);
        "__fn".to_string()
    } else {
        let params_sig = params
            .iter()
            .enumerate()
            .map(|(i, t)| format!("(p{i} {})", smt_sort(*t, exact_fp)))
            .collect::<Vec<_>>()
            .join(" ");
        let params_call = (0..params.len())
            .map(|i| format!("p{i}"))
            .collect::<Vec<_>>()
            .join(" ");
        let _ = writeln!(
            smt,
            "(define-fun __fn ({params_sig}) {ret_sort} {})",
            lowered.ret_term
        );
        format!("(__fn {params_call})")
    };

    let violation = match contract {
        SafetyContractSpec::OutputRange { min_i32, max_i32 } => {
            format!(
                "(or (bvslt {call_expr} {}) (bvsgt {call_expr} {}))",
                bv32_hex(*min_i32),
                bv32_hex(*max_i32)
            )
        }
        SafetyContractSpec::OutputRangeI64 { min_i64, max_i64 } => {
            format!(
                "(or (bvslt {call_expr} {}) (bvsgt {call_expr} {}))",
                bv64_hex(*min_i64),
                bv64_hex(*max_i64)
            )
        }
        SafetyContractSpec::NonNegative => {
            let zero = if ret_ty == ValType::I64 {
                bv64_hex(0)
            } else {
                bv32_hex(0)
            };
            format!("(bvslt {call_expr} {zero})")
        }
        SafetyContractSpec::Idempotent => "(not (= (__fn (__fn p0)) (__fn p0)))".to_string(),
        SafetyContractSpec::FunctionalEquivalence { .. } => unreachable!(),
    };

    // A total scalar contract must hold without trapping for every input.
    let _ = writeln!(
        smt,
        "(assert (or (distinct {} #b000) {violation}))",
        lowered.trap
    );
    smt.push_str("(check-sat)\n");
    if !params.is_empty() {
        let params_call = (0..params.len())
            .map(|i| format!("p{i}"))
            .collect::<Vec<_>>()
            .join(" ");
        let _ = writeln!(smt, "(get-value ({params_call}))");
    }
    Ok(smt)
}

fn run_contract_solver(bin: &str, args: &[&str], smt: &str) -> Result<(bool, String)> {
    let mut child = Command::new(bin)
        .args(args)
        .stdin(Stdio::piped())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .spawn()
        .with_context(|| format!("failed to spawn `{bin}`"))?;

    if let Some(mut stdin) = child.stdin.take() {
        stdin.write_all(smt.as_bytes())?;
    }
    let output = child.wait_with_output()?;
    let stdout = String::from_utf8_lossy(&output.stdout).into_owned();
    let stderr = String::from_utf8_lossy(&output.stderr);
    let first_word = stdout.lines().next().map_or("", str::trim);
    match first_word {
        "unsat" => Ok((true, stdout)),
        "sat" => Ok((false, stdout)),
        other => bail!(
            "`{bin}` returned `{other}` for safety contract (status={:?}, stderr={})",
            output.status.code(),
            stderr.trim()
        ),
    }
}

/// Formally prove or refute a [`SafetyContractSpec`] using Z3/Bitwuzla (strictly fail-closed).
pub fn check_safety_contract(
    module: &Module,
    contract: &SafetyContractSpec,
    solver: SolverBackend,
) -> Result<ContractVerdict> {
    if let SafetyContractSpec::FunctionalEquivalence { spec_ir } = contract {
        let smt2 = equivalence_query_smtlib(spec_ir, module).ok();
        let eq = check_equivalence(spec_ir, module, solver)?;
        let proven = eq.equivalent && eq.proven_formal;
        let counterexample = eq.counterexample.map(|cx| ContractCounterexample {
            args: cx.args,
            output: Some(cx.candidate_output),
            second_output: Some(cx.spec_output),
        });
        let details = if proven {
            Some("full-domain functional equivalence proven".to_string())
        } else if !eq.equivalent {
            Some("candidate differs from spec_ir".to_string())
        } else {
            Some("equivalence checked without formal SMT proof".to_string())
        };
        return Ok(ContractVerdict {
            kind: contract.kind_name().to_string(),
            proven,
            proven_formal: eq.proven_formal,
            solver: eq.solver,
            smt2,
            counterexample,
            details,
        });
    }

    if solver == SolverBackend::Fuzz {
        bail!(
            "safety contract `{}` requires a formal SMT solver (z3 or bitwuzla), not `fuzz`",
            contract.kind_name()
        );
    }

    let smt2 = contract_query_smtlib(module, contract)?;
    let z3_args: [&str; 2] = ["-in", "-T:3"];
    let bins: &[(&str, &[&str])] = match solver {
        SolverBackend::Z3 => &[("z3", &z3_args)],
        SolverBackend::Bitwuzla => &[("bitwuzla", &["--produce-models", "--smt2"])],
        SolverBackend::Auto => &[
            ("z3", &z3_args),
            ("bitwuzla", &["--produce-models", "--smt2"]),
        ],
        SolverBackend::Fuzz => unreachable!(),
    };

    let mut last_err = anyhow::anyhow!(
        "no formal SMT solver available for contract `{}`",
        contract.kind_name()
    );
    for (bin, args) in bins {
        match run_contract_solver(bin, args, &smt2) {
            Ok((true, _stdout)) => {
                return Ok(ContractVerdict {
                    kind: contract.kind_name().to_string(),
                    proven: true,
                    proven_formal: true,
                    solver: (*bin).to_string(),
                    smt2: Some(smt2),
                    counterexample: None,
                    details: Some(format!(
                        "`{}` proven unsat over full domain",
                        contract.kind_name()
                    )),
                });
            }
            Ok((false, stdout)) => {
                let all_i32 = module.func.sig.params.iter().all(|t| *t == ValType::I32)
                    && module.func.sig.results == [ValType::I32];
                let counterexample = if all_i32 {
                    parse_get_value_args(&stdout, module.func.sig.params.len())
                        .ok()
                        .map(|cx_args| {
                            let (out1, out2) = match CompiledI32Ir::new(module) {
                                Ok(ir) => {
                                    let o1 = ir.eval(&cx_args).ok();
                                    let o2 = match (contract, o1) {
                                        (SafetyContractSpec::Idempotent, Some(first)) => {
                                            ir.eval(&[first]).ok()
                                        }
                                        _ => None,
                                    };
                                    (o1, o2)
                                }
                                Err(_) => (None, None),
                            };
                            ContractCounterexample {
                                args: cx_args,
                                output: out1,
                                second_output: out2,
                            }
                        })
                } else {
                    None
                };
                return Ok(ContractVerdict {
                    kind: contract.kind_name().to_string(),
                    proven: false,
                    proven_formal: true,
                    solver: (*bin).to_string(),
                    smt2: Some(smt2),
                    counterexample,
                    details: Some(format!(
                        "`{}` refuted by `{bin}` (`sat`)",
                        contract.kind_name()
                    )),
                });
            }
            Err(e) => last_err = e,
        }
    }
    Err(last_err)
}

#[cfg(test)]
mod tests {
    use super::*;
    use vc_ir::{Func, FuncSig, Instr, PROGRAM_IR_VERSION};

    fn make_i32_mod(params: usize, body: Vec<Instr>) -> Module {
        Module {
            program_ir_version: PROGRAM_IR_VERSION,
            export_name: "fn_test".into(),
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
    fn proves_and_refutes_i32_safety_contracts_with_z3() {
        // relu(x) = x > 0 ? x : 0
        let relu = make_i32_mod(
            1,
            vec![
                Instr::LocalGet { index: 0 },
                Instr::I32Const { value: 0 },
                Instr::LocalGet { index: 0 },
                Instr::I32Const { value: 0 },
                Instr::I32GtS,
                Instr::Select,
                Instr::Return,
            ],
        );
        let nn = check_safety_contract(&relu, &SafetyContractSpec::NonNegative, SolverBackend::Z3)
            .expect("z3 non_negative");
        assert!(nn.proven && nn.proven_formal);

        let idem = check_safety_contract(&relu, &SafetyContractSpec::Idempotent, SolverBackend::Z3)
            .expect("z3 idempotent");
        assert!(idem.proven && idem.proven_formal);

        // x & 0x1ff violates [0, 255]
        let wide_mask = make_i32_mod(
            1,
            vec![
                Instr::LocalGet { index: 0 },
                Instr::I32Const { value: 0x1ff },
                Instr::I32And,
                Instr::Return,
            ],
        );
        let range = check_safety_contract(
            &wide_mask,
            &SafetyContractSpec::OutputRange {
                min_i32: 0,
                max_i32: 255,
            },
            SolverBackend::Z3,
        )
        .expect("z3 output_range refute");
        assert!(!range.proven && range.proven_formal);
        let cx = range.counterexample.expect("counterexample");
        assert!(cx.output.is_some_and(|v| !(0..=255).contains(&v)));

        // Reject fuzz backend for non-equivalence contracts.
        assert!(check_safety_contract(
            &relu,
            &SafetyContractSpec::NonNegative,
            SolverBackend::Fuzz
        )
        .is_err());
    }

    #[test]
    fn proves_bounded_loop_nonneg_qf_bv() {
        // Bounded 4-iteration loop accumulating (x & 7) -> always >= 0, no traps.
        let m = Module {
            program_ir_version: PROGRAM_IR_VERSION,
            export_name: "loop_nn".into(),
            imports: vec![],
            memory_pages: None,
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
                            Instr::LocalGet { index: 2 },
                            Instr::LocalGet { index: 0 },
                            Instr::I32Const { value: 7 },
                            Instr::I32And,
                            Instr::I32Add,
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
            },
        };
        let nn = check_safety_contract(&m, &SafetyContractSpec::NonNegative, SolverBackend::Z3)
            .expect("z3 bounded loop non_negative");
        assert!(nn.proven && nn.proven_formal);
    }

    #[test]
    fn proves_bounded_loop_linear_memory_qf_abv() {
        // 1-page memory bounded 4-byte sum at masked offset (p0 & 255): always in [0, 1020].
        let m = Module {
            program_ir_version: PROGRAM_IR_VERSION,
            export_name: "mem_sum4".into(),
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
                            Instr::LocalGet { index: 2 },
                            Instr::LocalGet { index: 0 },
                            Instr::I32Const { value: 255 },
                            Instr::I32And,
                            Instr::LocalGet { index: 1 },
                            Instr::I32Add,
                            Instr::I32Load8U { offset: 0 },
                            Instr::I32Add,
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
            },
        };
        let ok = check_safety_contract(
            &m,
            &SafetyContractSpec::OutputRange {
                min_i32: 0,
                max_i32: 1020,
            },
            SolverBackend::Z3,
        )
        .expect("z3 qf_abv prove");
        assert!(ok.proven && ok.proven_formal);

        let bad = check_safety_contract(
            &m,
            &SafetyContractSpec::OutputRange {
                min_i32: 0,
                max_i32: 100,
            },
            SolverBackend::Z3,
        )
        .expect("z3 qf_abv refute");
        assert!(!bad.proven && bad.proven_formal);
    }
}
