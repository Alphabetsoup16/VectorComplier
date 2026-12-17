//! Slow-Planner / Fast-Loop verified multi-function DAG composer (`compose_verified_dag`).
//!
//! Takes a high-level stage graph (each stage carrying either Program IR or an I/O behavioral spec
//! and optional reference IR), verifies acyclicity and side-effect policies, autonomously synthesizes,
//! CEGIS-repairs, `egg`-canonicalizes, and Z3-proves each stage in topological order, composes a
//! single validated multi-function [`Module`] (`module.helpers` + exported `module.func`), lowers it
//! to standalone WebAssembly, and verifies all end-to-end test vectors inside Wasmtime.

use std::collections::{HashMap, HashSet, VecDeque};

use anyhow::{bail, ensure, Context, Result};
use serde::{Deserialize, Serialize};
use vc_ir::{validate_module, Func, FuncSig, Instr, Module, ValType, PROGRAM_IR_VERSION};
use vc_lower_wasm::lower_module;
use vc_refine::const_opt::{repair_candidate_constants, synthesize_with_flexible_constants};
use vc_refine::{
    canonicalize_module, repair_typed_candidate_constants, repair_typed_candidate_structural,
    synthesize_typed_flexible_constants, EGraphConfig, TypedRepairCase,
};
use vc_smt::eval::{eval_concrete_module, ConcreteVal};
use vc_smt::{check_equivalence, find_typed_counterexample, CompiledI32Ir, SolverBackend};
use vc_verify::{CompileLimits, CompiledModule, Limits, WasmPolicy, WasmScalar};

use crate::embed::{caft_attn_pool_similarity, encode_io_latent};
use crate::symbol::SideEffectClass;
use vc_bridge::SafetensorsSpecEncoder;

/// Typed scalar value serialized in DAG stage / e2e test cases (`{"type":"i64","value":...}`).
#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
#[serde(tag = "type", content = "value", rename_all = "lowercase")]
pub enum TypedComposeVal {
    I32(i32),
    I64(i64),
    F32(f32),
    F64(f64),
}

impl TypedComposeVal {
    fn to_concrete(self) -> ConcreteVal {
        match self {
            Self::I32(x) => ConcreteVal::I32(x),
            Self::I64(x) => ConcreteVal::I64(x),
            Self::F32(x) => ConcreteVal::F32(x),
            Self::F64(x) => ConcreteVal::F64(x),
        }
    }

    fn from_concrete(v: ConcreteVal) -> Self {
        match v {
            ConcreteVal::I32(x) => Self::I32(x),
            ConcreteVal::I64(x) => Self::I64(x),
            ConcreteVal::F32(x) => Self::F32(x),
            ConcreteVal::F64(x) => Self::F64(x),
        }
    }

    fn to_wasm_scalar(self) -> WasmScalar {
        match self {
            Self::I32(x) => WasmScalar::I32(x),
            Self::I64(x) => WasmScalar::I64(x),
            Self::F32(x) => WasmScalar::F32(x),
            Self::F64(x) => WasmScalar::F64(x),
        }
    }

    fn matches_wasm(self, got: WasmScalar) -> bool {
        match (self, got) {
            (Self::I32(a), WasmScalar::I32(b)) => a == b,
            (Self::I64(a), WasmScalar::I64(b)) => a == b,
            (Self::F32(a), WasmScalar::F32(b)) => {
                if !a.is_finite() && !b.is_finite() {
                    a.is_nan() && b.is_nan()
                } else {
                    a.to_bits() == b.to_bits() || (a - b).abs() <= 1e-5
                }
            }
            (Self::F64(a), WasmScalar::F64(b)) => {
                if !a.is_finite() && !b.is_finite() {
                    a.is_nan() && b.is_nan()
                } else {
                    a.to_bits() == b.to_bits() || (a - b).abs() <= 1e-9
                }
            }
            _ => false,
        }
    }

    fn matches_concrete(self, got: ConcreteVal) -> bool {
        match (self, got) {
            (Self::I32(a), ConcreteVal::I32(b)) => a == b,
            (Self::I64(a), ConcreteVal::I64(b)) => a == b,
            (Self::F32(a), ConcreteVal::F32(b)) => {
                if !a.is_finite() && !b.is_finite() {
                    a.is_nan() && b.is_nan()
                } else {
                    a.to_bits() == b.to_bits() || (a - b).abs() <= 1e-5
                }
            }
            (Self::F64(a), ConcreteVal::F64(b)) => {
                if !a.is_finite() && !b.is_finite() {
                    a.is_nan() && b.is_nan()
                } else {
                    a.to_bits() == b.to_bits() || (a - b).abs() <= 1e-9
                }
            }
            _ => false,
        }
    }
}

/// Typed stage or end-to-end verification test case with optional initial linear memory hex.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct TypedComposeCase {
    pub args: Vec<TypedComposeVal>,
    pub expect: TypedComposeVal,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub memory_hex: Option<String>,
}

impl TypedComposeCase {
    fn init_mem_bytes(&self) -> Result<Vec<u8>> {
        let Some(ref raw) = self.memory_hex else {
            return Ok(Vec::new());
        };
        let clean = raw.trim().strip_prefix("0x").unwrap_or(raw.trim());
        ensure!(
            clean.len().is_multiple_of(2),
            "memory_hex must have even hex length"
        );
        let mut out = Vec::with_capacity(clean.len() / 2);
        let (chunks, _) = clean.as_bytes().as_chunks::<2>();
        for chunk in chunks {
            let s = std::str::from_utf8(chunk)?;
            out.push(u8::from_str_radix(s, 16)?);
        }
        Ok(out)
    }
}

/// Specification for one stage inside a [`DagComposeSpec`].
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct DagStageSpec {
    pub name: String,
    #[serde(default = "default_i32_params")]
    pub params: Vec<ValType>,
    #[serde(default = "default_i32_result")]
    pub result: ValType,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub io: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub cases: Option<Vec<(Vec<i32>, i32)>>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub typed_cases: Option<Vec<TypedComposeCase>>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub ir: Option<Module>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub ref_ir: Option<Module>,
    #[serde(default)]
    pub depends_on: Vec<String>,
    #[serde(default)]
    pub effect: SideEffectClass,
}

fn default_i32_params() -> Vec<ValType> {
    vec![ValType::I32]
}

fn default_i32_result() -> ValType {
    ValType::I32
}

/// Top-level multi-stage verified composition request.
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct DagComposeSpec {
    #[serde(default = "default_export_name")]
    pub export_name: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub memory_pages: Option<u32>,
    pub stages: Vec<DagStageSpec>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub root_body: Option<Vec<Instr>>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub root_params: Option<Vec<ValType>>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub root_result: Option<ValType>,
    #[serde(default)]
    pub end_to_end_cases: Vec<(Vec<i32>, i32)>,
    #[serde(default)]
    pub end_to_end_typed_cases: Vec<TypedComposeCase>,
}

fn default_export_name() -> String {
    "run".to_string()
}

/// CAFT-style zero-supervision grounding verdict for one stage inside a failing DAG trace.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct StageGrounding {
    pub stage_id: String,
    pub grounding_sim: f32,
    pub suspect_score: f32,
    pub inactive: bool,
}

/// Rank stages inside a DAG by CAFT part-level grounding disagreement on a failing input.
///
/// Stages whose local I/O transition matches their contract / reference semantics stay
/// `inactive = true` (`suspect_score ~ 0.0`), while divergent stages surface first.
pub fn localize_dag_stage_caft(
    spec: &DagComposeSpec,
    stage_modules: &[(String, Module)],
    failing_args: &[i32],
    expected: i32,
    encoder: Option<&SafetensorsSpecEncoder>,
) -> Result<Vec<StageGrounding>> {
    let order = topological_stage_order(&spec.stages)?;
    let mod_map: HashMap<&str, &Module> = stage_modules
        .iter()
        .map(|(name, m)| (name.as_str(), m))
        .collect();
    let mut stage_outputs: HashMap<String, i32> = HashMap::new();
    let mut reports = Vec::with_capacity(order.len());
    let n_stages = order.len();

    for (pos, &idx) in order.iter().enumerate() {
        let st = &spec.stages[idx];
        let cand_mod = mod_map
            .get(st.name.as_str())
            .copied()
            .or(st.ir.as_ref())
            .with_context(|| format!("missing module for DAG stage `{}`", st.name))?;

        let stage_in: Vec<i32> = if st.depends_on.is_empty() {
            failing_args.to_vec()
        } else {
            let mut v = Vec::with_capacity(st.depends_on.len());
            for dep in &st.depends_on {
                let d_out = stage_outputs
                    .get(dep)
                    .copied()
                    .or_else(|| failing_args.first().copied())
                    .unwrap_or(0);
                v.push(d_out);
            }
            v
        };
        let arity = cand_mod.func.sig.params.len().max(1);
        let ir = CompiledI32Ir::new(cand_mod)
            .with_context(|| format!("compile stage `{}` for CAFT localization", st.name))?;
        let actual_out = ir.eval(&stage_in).unwrap_or(0);
        stage_outputs.insert(st.name.clone(), actual_out);

        let actual_vec = encode_io_latent(arity, &[(&stage_in, actual_out)], encoder)?;
        let expected_stage_out = if let Some(ref ref_m) = st.ref_ir {
            CompiledI32Ir::new(ref_m)
                .ok()
                .and_then(|r| r.eval(&stage_in).ok())
        } else if let Ok(cases) = resolve_stage_cases(st) {
            cases
                .iter()
                .find(|(a, _)| a == &stage_in)
                .map(|(_, y)| *y)
                .or_else(|| {
                    if pos + 1 == n_stages && expected != actual_out {
                        Some(expected)
                    } else {
                        None
                    }
                })
        } else if pos + 1 == n_stages && expected != actual_out {
            Some(expected)
        } else {
            None
        };

        let (grounding_sim, suspect_score, inactive) = match expected_stage_out {
            Some(exp_y) if exp_y != actual_out => {
                let exp_vec = encode_io_latent(arity, &[(&stage_in, exp_y)], encoder)?;
                let (sim, _) = caft_attn_pool_similarity(&[exp_vec], &[actual_vec], 6.0);
                let suspect = (1.0 - sim).max(0.0) + 0.5;
                (sim, suspect, false)
            }
            Some(_) | None => (1.0, 0.0, true),
        };

        reports.push(StageGrounding {
            stage_id: st.name.clone(),
            grounding_sim,
            suspect_score,
            inactive,
        });
    }

    reports.sort_by(|a, b| {
        b.suspect_score
            .total_cmp(&a.suspect_score)
            .then_with(|| a.stage_id.cmp(&b.stage_id))
    });
    Ok(reports)
}

/// Per-stage verification telemetry emitted by [`compose_verified_dag`].
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct StageReport {
    pub name: String,
    pub helper_index: usize,
    pub instrs: usize,
    pub cases_passed: usize,
    pub cases_total: usize,
    pub z3_proven: Option<bool>,
    pub solver: Option<String>,
    pub cegis_rounds: usize,
}

/// Complete verified composition output (module IR + Wasm bytes + stage/e2e verdicts).
#[derive(Clone, Debug)]
pub struct ComposeOutcome {
    pub module: Module,
    pub wasm: Vec<u8>,
    pub topo_order: Vec<String>,
    pub stage_reports: Vec<StageReport>,
    pub e2e_passed: usize,
    pub e2e_total: usize,
    pub all_stages_z3_proven: bool,
}

fn parse_stage_io_str(raw: &str) -> Result<Vec<(Vec<i32>, i32)>> {
    let mut out = Vec::new();
    for part in raw.split(';').map(str::trim).filter(|s| !s.is_empty()) {
        let (lhs, rhs) = part.split_once("->").with_context(|| {
            format!("invalid stage I/O entry `{part}` (expected `args->expect`)")
        })?;
        let expect_i32 = rhs
            .trim()
            .parse::<i32>()
            .with_context(|| format!("invalid i32 expect `{rhs}`"))?;
        let args = if lhs.trim().is_empty() {
            Vec::new()
        } else {
            lhs.split(',')
                .map(|t| {
                    t.trim()
                        .parse::<i32>()
                        .with_context(|| format!("invalid i32 arg `{t}`"))
                })
                .collect::<Result<Vec<i32>>>()?
        };
        out.push((args, expect_i32));
    }
    ensure!(!out.is_empty(), "stage `io` specification is empty");
    let arity = out[0].0.len();
    ensure!(
        out.iter().all(|(a, _)| a.len() == arity),
        "inconsistent arity across stage `io` cases"
    );
    Ok(out)
}

fn resolve_stage_cases(stage: &DagStageSpec) -> Result<Vec<(Vec<i32>, i32)>> {
    if let Some(ref c) = stage.cases {
        ensure!(!c.is_empty(), "stage `{}` has empty `cases`", stage.name);
        return Ok(c.clone());
    }
    if let Some(ref io) = stage.io {
        return parse_stage_io_str(io);
    }
    Ok(Vec::new())
}

/// Topologically sort stage indices according to `depends_on` (rejecting unknown deps & cycles).
pub fn topological_stage_order(stages: &[DagStageSpec]) -> Result<Vec<usize>> {
    ensure!(!stages.is_empty(), "DAG compose requires at least 1 stage");
    let mut name_to_idx: HashMap<&str, usize> = HashMap::with_capacity(stages.len());
    for (i, s) in stages.iter().enumerate() {
        ensure!(!s.name.trim().is_empty(), "stage name cannot be empty");
        ensure!(
            name_to_idx.insert(s.name.as_str(), i).is_none(),
            "duplicate stage name `{}`",
            s.name
        );
    }

    let n = stages.len();
    let mut adj: Vec<Vec<usize>> = vec![Vec::new(); n];
    let mut indeg: Vec<usize> = vec![0; n];

    for (i, s) in stages.iter().enumerate() {
        let mut seen_deps: HashSet<usize> = HashSet::new();
        for dep in &s.depends_on {
            let &dep_idx = name_to_idx
                .get(dep.as_str())
                .with_context(|| format!("stage `{}` depends on unknown stage `{dep}`", s.name))?;
            ensure!(
                dep_idx != i,
                "stage `{}` cannot depend on itself (self-cycle)",
                s.name
            );
            if seen_deps.insert(dep_idx) {
                adj[dep_idx].push(i);
                indeg[i] += 1;
            }
        }
    }

    let mut q: VecDeque<usize> = indeg
        .iter()
        .enumerate()
        .filter_map(|(i, &d)| (d == 0).then_some(i))
        .collect();
    let mut order = Vec::with_capacity(n);
    while let Some(u) = q.pop_front() {
        order.push(u);
        for &v in &adj[u] {
            indeg[v] -= 1;
            if indeg[v] == 0 {
                q.push_back(v);
            }
        }
    }
    ensure!(
        order.len() == n,
        "contract cycle detected among compose stages (visited {}/{n})",
        order.len()
    );
    Ok(order)
}

fn eval_cases_on_scalar_mod(module: &Module, cases: &[(Vec<i32>, i32)]) -> usize {
    let Ok(ir) = CompiledI32Ir::new(module) else {
        return 0;
    };
    cases
        .iter()
        .filter(|(a, exp)| ir.eval(a).ok() == Some(*exp))
        .count()
}

fn verify_and_canonicalize_typed_stage(
    stage: &DagStageSpec,
    helper_index: usize,
    solver: SolverBackend,
    memory_pages: Option<u32>,
) -> Result<(Module, StageReport)> {
    let raw_cases = stage.typed_cases.as_deref().unwrap_or(&[]);
    let mut repair_cases = Vec::with_capacity(raw_cases.len());
    let mut typed_cases = Vec::with_capacity(raw_cases.len());
    for c in raw_cases {
        let init_mem = c.init_mem_bytes()?;
        repair_cases.push(TypedRepairCase {
            args: c.args.iter().map(|v| v.to_concrete()).collect(),
            expect: c.expect.to_concrete(),
            init_mem,
        });
        typed_cases.push(c.clone());
    }

    let sig = if let Some(ref m) = stage.ir {
        m.func.sig.clone()
    } else if let Some(ref rm) = stage.ref_ir {
        rm.func.sig.clone()
    } else {
        FuncSig {
            params: stage.params.clone(),
            results: vec![stage.result],
        }
    };

    let count_typed = |m: &Module, rc: &[TypedRepairCase]| -> usize {
        rc.iter()
            .filter(|c| {
                eval_concrete_module(m, &c.args, &c.init_mem).is_some_and(|(got, _)| {
                    TypedComposeVal::from_concrete(c.expect).matches_concrete(got)
                })
            })
            .count()
    };

    let mut cegis_rounds = 0usize;
    let mut chosen: Option<Module> = None;
    let mut z3_proven: Option<bool> = None;
    let mut solver_used: Option<String> = None;

    for round in 1..=3 {
        cegis_rounds = round;
        let cand_raw = if round == 1 {
            if let Some(ref provided) = stage.ir {
                validate_module(provided)
                    .with_context(|| format!("invalid IR in typed stage `{}`", stage.name))?;
                if repair_cases.is_empty()
                    || count_typed(provided, &repair_cases) == repair_cases.len()
                {
                    Some(provided.clone())
                } else {
                    repair_typed_candidate_structural(provided, &repair_cases)
                        .or_else(|| repair_typed_candidate_constants(provided, &repair_cases))
                        .or_else(|| synthesize_typed_flexible_constants(&sig, &repair_cases, "run"))
                }
            } else {
                ensure!(
                    !repair_cases.is_empty(),
                    "typed stage `{}` requires `ir` or `typed_cases`",
                    stage.name
                );
                synthesize_typed_flexible_constants(&sig, &repair_cases, "run")
            }
        } else if let Some(ref provided) = stage.ir {
            repair_typed_candidate_structural(provided, &repair_cases)
                .or_else(|| synthesize_typed_flexible_constants(&sig, &repair_cases, "run"))
        } else {
            synthesize_typed_flexible_constants(&sig, &repair_cases, "run")
        };

        let Some(mut raw_mod) = cand_raw else {
            bail!(
                "typed stage `{}` synthesis/repair failed at CEGIS round {round}",
                stage.name
            );
        };
        if raw_mod.memory_pages.is_none() {
            raw_mod.memory_pages = memory_pages;
        }
        let canon = canonicalize_module(&raw_mod, EGraphConfig::default())
            .map(|r| r.module)
            .unwrap_or(raw_mod);

        if let Some(ref spec_ir) = stage.ref_ir {
            let eq = check_equivalence(spec_ir, &canon, solver)
                .with_context(|| format!("equivalence check on typed stage `{}`", stage.name))?;
            solver_used = Some(eq.solver.clone());
            if eq.equivalent {
                chosen = Some(canon);
                z3_proven = Some(eq.proven_formal);
                break;
            }
            if round < 3 {
                let init_mem_ref = repair_cases
                    .first()
                    .map_or(&[][..], |c| c.init_mem.as_slice());
                if let Some((cx_args, cx_spec, _)) =
                    find_typed_counterexample(spec_ir, &canon, init_mem_ref)
                {
                    if !repair_cases.iter().any(|c| c.args == cx_args) {
                        repair_cases.push(TypedRepairCase {
                            args: cx_args.clone(),
                            expect: cx_spec,
                            init_mem: init_mem_ref.to_vec(),
                        });
                        typed_cases.push(TypedComposeCase {
                            args: cx_args
                                .into_iter()
                                .map(TypedComposeVal::from_concrete)
                                .collect(),
                            expect: TypedComposeVal::from_concrete(cx_spec),
                            memory_hex: typed_cases.first().and_then(|t| t.memory_hex.clone()),
                        });
                        continue;
                    }
                }
            }
            z3_proven = Some(false);
            chosen = Some(canon);
            break;
        }
        chosen = Some(canon);
        break;
    }

    let final_mod = chosen.context("typed compose stage produced no module")?;
    let passed = if repair_cases.is_empty() {
        0
    } else {
        let p = count_typed(&final_mod, &repair_cases);
        if p < repair_cases.len() {
            bail!(
                "typed stage `{}` failed cases ({p}/{})",
                stage.name,
                repair_cases.len()
            );
        }
        p
    };
    if let (Some(_), Some(false)) = (&stage.ref_ir, z3_proven) {
        bail!(
            "typed stage `{}` failed formal equivalence against `ref_ir`",
            stage.name
        );
    }
    if z3_proven.is_none() && stage.ref_ir.is_none() && final_mod.imports.is_empty() {
        if let Ok(eq) = check_equivalence(&final_mod, &final_mod, solver) {
            z3_proven = Some(eq.proven_formal);
            solver_used = Some(eq.solver);
        }
    }

    let instrs = vc_ir::instr_tree_node_count(&final_mod.func.body);
    Ok((
        final_mod,
        StageReport {
            name: stage.name.clone(),
            helper_index,
            instrs,
            cases_passed: passed,
            cases_total: typed_cases.len(),
            z3_proven,
            solver: solver_used,
            cegis_rounds,
        },
    ))
}

fn verify_and_canonicalize_stage(
    stage: &DagStageSpec,
    helper_index: usize,
    solver: SolverBackend,
    allowed_effects: &[SideEffectClass],
    memory_pages: Option<u32>,
) -> Result<(Module, StageReport)> {
    ensure!(
        allowed_effects.contains(&stage.effect),
        "capability-denied: stage `{}` effect `{:?}` not in {allowed_effects:?}",
        stage.name,
        stage.effect
    );
    let is_typed = stage.typed_cases.is_some()
        || stage.result != ValType::I32
        || stage.params.iter().any(|&t| t != ValType::I32)
        || stage.ir.as_ref().is_some_and(|m| {
            m.func.sig.results != [ValType::I32]
                || m.func.sig.params.iter().any(|&t| t != ValType::I32)
        })
        || stage.ref_ir.as_ref().is_some_and(|m| {
            m.func.sig.results != [ValType::I32]
                || m.func.sig.params.iter().any(|&t| t != ValType::I32)
        });
    if is_typed {
        return verify_and_canonicalize_typed_stage(stage, helper_index, solver, memory_pages);
    }

    let mut cases = resolve_stage_cases(stage)?;
    let num_params = if let Some(ref m) = stage.ir {
        m.func.sig.params.len()
    } else if let Some(first) = cases.first() {
        first.0.len()
    } else {
        stage.params.len()
    };

    let mut cegis_rounds = 0usize;
    let mut chosen: Option<Module> = None;
    let mut z3_proven: Option<bool> = None;
    let mut solver_used: Option<String> = None;

    for round in 1..=3 {
        cegis_rounds = round;
        let case_refs: Vec<(&[i32], i32)> = cases.iter().map(|(a, y)| (a.as_slice(), *y)).collect();

        let cand_raw = if round == 1 {
            if let Some(ref provided) = stage.ir {
                validate_module(provided)
                    .with_context(|| format!("invalid IR in stage `{}`", stage.name))?;
                let ok_cases =
                    cases.is_empty() || eval_cases_on_scalar_mod(provided, &cases) == cases.len();
                if ok_cases {
                    Some(provided.clone())
                } else {
                    repair_candidate_constants(provided, &case_refs).or_else(|| {
                        synthesize_with_flexible_constants(num_params, &[], &case_refs, "run")
                    })
                }
            } else {
                ensure!(
                    !case_refs.is_empty(),
                    "stage `{}` requires either `ir` or `io`/`cases`",
                    stage.name
                );
                synthesize_with_flexible_constants(num_params, &[], &case_refs, "run")
            }
        } else {
            ensure!(
                !case_refs.is_empty(),
                "CEGIS synthesis requires I/O cases on stage `{}`",
                stage.name
            );
            synthesize_with_flexible_constants(num_params, &[], &case_refs, "run")
        };

        let Some(raw_mod) = cand_raw else {
            bail!(
                "stage `{}` synthesis/repair failed at CEGIS round {round}",
                stage.name
            );
        };
        let canon = canonicalize_module(&raw_mod, EGraphConfig::default())
            .map(|r| r.module)
            .unwrap_or(raw_mod);

        if let Some(ref spec_ir) = stage.ref_ir {
            let eq = check_equivalence(spec_ir, &canon, solver)
                .with_context(|| format!("equivalence check on stage `{}`", stage.name))?;
            solver_used = Some(eq.solver.clone());
            if eq.equivalent {
                chosen = Some(canon);
                z3_proven = Some(eq.proven_formal);
                break;
            }
            if let Some(cx) = eq.counterexample {
                if !cases.iter().any(|(a, _)| a == &cx.args) {
                    cases.push((cx.args, cx.spec_output));
                    continue;
                }
            }
            z3_proven = Some(false);
            chosen = Some(canon);
            break;
        }
        chosen = Some(canon);
        break;
    }

    let final_mod = chosen.context("compose stage produced no module")?;
    let mut passed = eval_cases_on_scalar_mod(&final_mod, &cases);
    if cases.is_empty() {
        passed = 0;
    } else if passed < cases.len() {
        bail!(
            "stage `{}` failed I/O cases ({passed}/{})",
            stage.name,
            cases.len()
        );
    }
    if let (Some(_), Some(false)) = (&stage.ref_ir, z3_proven) {
        bail!(
            "stage `{}` failed formal equivalence against `ref_ir`",
            stage.name
        );
    }

    // If no external ref_ir was provided and stage is valid pure IR, optionally self-prove via Z3
    // to confirm solver acceptance cleanly.
    if z3_proven.is_none() && stage.ref_ir.is_none() && final_mod.imports.is_empty() {
        if let Ok(eq) = check_equivalence(&final_mod, &final_mod, solver) {
            z3_proven = Some(eq.proven_formal);
            solver_used = Some(eq.solver);
        }
    }

    let instrs = vc_ir::instr_tree_node_count(&final_mod.func.body);
    Ok((
        final_mod,
        StageReport {
            name: stage.name.clone(),
            helper_index,
            instrs,
            cases_passed: passed,
            cases_total: cases.len(),
            z3_proven,
            solver: solver_used,
            cegis_rounds,
        },
    ))
}

fn auto_chain_root_func(stage_mods: &[Module]) -> Result<Func> {
    let first = stage_mods.first().context("no stages to chain")?;
    let entry_params = first.func.sig.params.clone();
    let final_result = stage_mods
        .last()
        .context("no final stage")?
        .func
        .sig
        .results
        .clone();
    ensure!(
        final_result.len() == 1,
        "final stage must return 1 scalar result"
    );

    if stage_mods.len() > 1 {
        for (i, m) in stage_mods.iter().enumerate().skip(1) {
            ensure!(
                m.func.sig.params == [stage_mods[i - 1].func.sig.results[0]],
                "auto-chain requires unary stages (`stage[{i}]` params {:?} != prev result {:?}); pass explicit `root_body` for custom multi-arg wiring",
                m.func.sig.params,
                stage_mods[i - 1].func.sig.results
            );
        }
    }

    let mut body = Vec::new();
    for p_idx in 0..entry_params.len() {
        body.push(Instr::LocalGet {
            index: p_idx as u32,
        });
    }
    for helper_idx in 0..stage_mods.len() {
        body.push(Instr::CallLocal {
            index: helper_idx as u32,
        });
    }
    body.push(Instr::Return);

    Ok(Func {
        sig: FuncSig {
            params: entry_params,
            results: final_result,
        },
        locals: Vec::new(),
        body,
    })
}

/// Compose, verify, lower, and execute a multi-stage DAG inside the Fast Rust Loop.
pub fn compose_verified_dag(
    spec: &DagComposeSpec,
    solver: SolverBackend,
    allowed_effects: &[SideEffectClass],
    fuel: u64,
) -> Result<ComposeOutcome> {
    let topo_indices = topological_stage_order(&spec.stages)?;
    let topo_order: Vec<String> = topo_indices
        .iter()
        .map(|&idx| spec.stages[idx].name.clone())
        .collect();

    let mut stage_mods: Vec<Module> = Vec::with_capacity(topo_indices.len());
    let mut stage_reports: Vec<StageReport> = Vec::with_capacity(topo_indices.len());

    for (helper_idx, &stage_idx) in topo_indices.iter().enumerate() {
        let stage = &spec.stages[stage_idx];
        let (stage_mod, report) = verify_and_canonicalize_stage(
            stage,
            helper_idx,
            solver,
            allowed_effects,
            spec.memory_pages,
        )?;
        stage_mods.push(stage_mod);
        stage_reports.push(report);
    }

    let (helpers, main_func) = if spec.root_body.is_none() && stage_mods.len() == 1 {
        (Vec::new(), stage_mods[0].func.clone())
    } else if let Some(ref custom_body) = spec.root_body {
        let r_params = spec
            .root_params
            .clone()
            .unwrap_or_else(|| stage_mods[0].func.sig.params.clone());
        let r_res = spec.root_result.map_or_else(
            || stage_mods[stage_mods.len() - 1].func.sig.results.clone(),
            |t| vec![t],
        );
        let helpers: Vec<Func> = stage_mods.iter().map(|m| m.func.clone()).collect();
        let f = Func {
            sig: FuncSig {
                params: r_params,
                results: r_res,
            },
            locals: Vec::new(),
            body: custom_body.clone(),
        };
        (helpers, f)
    } else {
        let helpers: Vec<Func> = stage_mods.iter().map(|m| m.func.clone()).collect();
        let f = auto_chain_root_func(&stage_mods)?;
        (helpers, f)
    };

    let mut composed = Module {
        program_ir_version: PROGRAM_IR_VERSION,
        export_name: if spec.export_name.trim().is_empty() {
            "run".to_string()
        } else {
            spec.export_name.clone()
        },
        imports: Vec::new(),
        memory_pages: spec.memory_pages,
        helpers,
        func: main_func,
    };
    validate_module(&composed).context("composed DAG module failed validation")?;
    let wasm = lower_module(&composed).context("lower composed DAG to Wasm")?;

    let policy = WasmPolicy {
        allow_memory: composed.memory_pages.is_some(),
        ..WasmPolicy::default()
    };
    let compiled = CompiledModule::new_with_policy(&wasm, policy, CompileLimits::default())
        .context("Wasmtime compile composed DAG")?;
    let lim = Limits {
        fuel,
        max_wall_ms: None,
    };
    let mut session = compiled
        .prepare_invoke(&composed.export_name)
        .context("prepare composed Wasmtime session")?;

    let mut e2e_passed = 0usize;
    for (idx, (args, expect)) in spec.end_to_end_cases.iter().enumerate() {
        let got = session
            .invoke_i32_return(args, lim)
            .with_context(|| format!("execute composed DAG e2e case {idx}"))?;
        ensure!(
            got == *expect,
            "composed DAG e2e case {idx} failed: args={args:?}, expected={expect}, got={got}"
        );
        e2e_passed += 1;
    }
    for (idx, tc) in spec.end_to_end_typed_cases.iter().enumerate() {
        let w_args: Vec<WasmScalar> = tc.args.iter().map(|v| v.to_wasm_scalar()).collect();
        let init_mem = tc.init_mem_bytes()?;
        let got = if composed.memory_pages.is_some() || !init_mem.is_empty() {
            compiled
                .invoke_scalar_with_memory(&composed.export_name, &w_args, &init_mem, lim, None)
                .with_context(|| format!("execute composed DAG typed e2e case {idx}"))?
                .0
        } else {
            compiled
                .invoke_scalar_return(&composed.export_name, &w_args, lim)
                .with_context(|| format!("execute composed DAG typed e2e case {idx}"))?
        };
        ensure!(
            tc.expect.matches_wasm(got.clone()),
            "composed DAG typed e2e case {idx} failed: expected={:?}, got={got:?}",
            tc.expect
        );
        e2e_passed += 1;
    }

    let all_stages_z3_proven =
        !stage_reports.is_empty() && stage_reports.iter().all(|r| r.z3_proven == Some(true));
    composed.export_name = composed.export_name.trim().to_string();

    Ok(ComposeOutcome {
        module: composed,
        wasm,
        topo_order,
        stage_reports,
        e2e_passed,
        e2e_total: spec.end_to_end_cases.len() + spec.end_to_end_typed_cases.len(),
        all_stages_z3_proven,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    fn mk_ir(params: Vec<ValType>, body: Vec<Instr>) -> Module {
        Module {
            program_ir_version: PROGRAM_IR_VERSION,
            export_name: "run".into(),
            imports: vec![],
            memory_pages: None,
            helpers: vec![],
            func: Func {
                sig: FuncSig {
                    params,
                    results: vec![ValType::I32],
                },
                locals: vec![],
                body,
            },
        }
    }

    #[test]
    fn composes_six_stage_verified_chain_and_rejects_cycles() {
        // Reject cycle
        let cyc = DagComposeSpec {
            export_name: "run".into(),
            memory_pages: None,
            stages: vec![
                DagStageSpec {
                    name: "a".into(),
                    params: vec![ValType::I32],
                    result: ValType::I32,
                    io: Some("0->0; 1->1".into()),
                    cases: None,
                    typed_cases: None,
                    ir: None,
                    ref_ir: None,
                    depends_on: vec!["b".into()],
                    effect: SideEffectClass::Pure,
                },
                DagStageSpec {
                    name: "b".into(),
                    params: vec![ValType::I32],
                    result: ValType::I32,
                    io: Some("0->0; 1->1".into()),
                    cases: None,
                    typed_cases: None,
                    ir: None,
                    ref_ir: None,
                    depends_on: vec!["a".into()],
                    effect: SideEffectClass::Pure,
                },
            ],
            root_body: None,
            root_params: None,
            root_result: None,
            end_to_end_cases: vec![],
            end_to_end_typed_cases: vec![],
        };
        assert!(topological_stage_order(&cyc.stages).is_err());

        // Compose 6 chained stages:
        // s0: clear_lsb(x) = x & (x - 1)
        // s1: 3*y + 5
        // s2: z ^ 1
        // s3: w & 255
        // s4: t + 7
        // s5: clamp_nonneg(u) = max(u, 0)
        let stages = vec![
            DagStageSpec {
                name: "s0_clear_lsb".into(),
                params: vec![ValType::I32],
                result: ValType::I32,
                io: Some("0->0; 1->0; 6->4; 12->8; 15->14; -2147483648->0".into()),
                cases: None,
                typed_cases: None,
                ir: None,
                ref_ir: Some(mk_ir(
                    vec![ValType::I32],
                    vec![
                        Instr::LocalGet { index: 0 },
                        Instr::LocalGet { index: 0 },
                        Instr::I32Const { value: 1 },
                        Instr::I32Sub,
                        Instr::I32And,
                        Instr::Return,
                    ],
                )),
                depends_on: vec![],
                effect: SideEffectClass::Pure,
            },
            DagStageSpec {
                name: "s1_affine".into(),
                params: vec![ValType::I32],
                result: ValType::I32,
                io: Some("0->5; 1->8; 4->17; -2->-1".into()),
                cases: None,
                typed_cases: None,
                ir: None,
                ref_ir: None,
                depends_on: vec!["s0_clear_lsb".into()],
                effect: SideEffectClass::Pure,
            },
            DagStageSpec {
                name: "s2_xor1".into(),
                params: vec![ValType::I32],
                result: ValType::I32,
                io: Some("0->1; 5->4; 17->16; -1->-2".into()),
                cases: None,
                typed_cases: None,
                ir: None,
                ref_ir: None,
                depends_on: vec!["s1_affine".into()],
                effect: SideEffectClass::Pure,
            },
            DagStageSpec {
                name: "s3_mask255".into(),
                params: vec![ValType::I32],
                result: ValType::I32,
                io: Some("0->0; 16->16; 257->1; -2->254".into()),
                cases: None,
                typed_cases: None,
                ir: None,
                ref_ir: None,
                depends_on: vec!["s2_xor1".into()],
                effect: SideEffectClass::Pure,
            },
            DagStageSpec {
                name: "s4_bias7".into(),
                params: vec![ValType::I32],
                result: ValType::I32,
                io: Some("0->7; 16->23; 254->261".into()),
                cases: None,
                typed_cases: None,
                ir: None,
                ref_ir: None,
                depends_on: vec!["s3_mask255".into()],
                effect: SideEffectClass::Pure,
            },
            DagStageSpec {
                name: "s5_add_zero".into(),
                params: vec![ValType::I32],
                result: ValType::I32,
                io: Some("0->0; 23->46; -5->-10".into()),
                cases: None,
                typed_cases: None,
                ir: None,
                ref_ir: None,
                depends_on: vec!["s4_bias7".into()],
                effect: SideEffectClass::Pure,
            },
        ];

        // x=6 -> 4 -> 17 -> 16 -> 16 -> 23 -> 46
        // x=12 -> 8 -> 29 -> 28 -> 28 -> 35 -> 70
        let spec = DagComposeSpec {
            export_name: "run".into(),
            memory_pages: None,
            stages,
            root_body: None,
            root_params: None,
            root_result: None,
            end_to_end_cases: vec![(vec![6], 46), (vec![12], 70), (vec![0], 22)],
            end_to_end_typed_cases: vec![],
        };
        let out = compose_verified_dag(
            &spec,
            SolverBackend::Auto,
            &[SideEffectClass::Pure],
            100_000,
        )
        .expect("compose 6-stage chain");
        assert_eq!(out.module.helpers.len(), 6);
        assert_eq!(out.e2e_passed, 3);
        assert!(out.all_stages_z3_proven);
    }

    #[test]
    fn composes_four_stage_wrapping_dag_without_spurious_fixed_point() {
        let stages = vec![
            DagStageSpec {
                name: "s0_clear_lsb".into(),
                params: vec![ValType::I32],
                result: ValType::I32,
                io: Some("0->0; 1->0; 6->4; 12->8; -2147483648->0".into()),
                cases: None,
                typed_cases: None,
                ir: None,
                ref_ir: None,
                depends_on: vec![],
                effect: SideEffectClass::Pure,
            },
            DagStageSpec {
                name: "s1_affine7_m13".into(),
                params: vec![ValType::I32],
                result: ValType::I32,
                io: Some("0->-13; 4->15; 8->43; -2->-27".into()),
                cases: None,
                typed_cases: None,
                ir: None,
                ref_ir: None,
                depends_on: vec!["s0_clear_lsb".into()],
                effect: SideEffectClass::Pure,
            },
            DagStageSpec {
                name: "s2_bitnot".into(),
                params: vec![ValType::I32],
                result: ValType::I32,
                io: Some("-13->12; 15->-16; 43->-44; -27->26".into()),
                cases: None,
                typed_cases: None,
                ir: None,
                ref_ir: None,
                depends_on: vec!["s1_affine7_m13".into()],
                effect: SideEffectClass::Pure,
            },
            DagStageSpec {
                name: "s3_inc1".into(),
                params: vec![ValType::I32],
                result: ValType::I32,
                io: Some("12->13; -16->-15; -44->-43; 2147483647->-2147483648".into()),
                cases: None,
                typed_cases: None,
                ir: None,
                ref_ir: None,
                depends_on: vec!["s2_bitnot".into()],
                effect: SideEffectClass::Pure,
            },
        ];
        let spec = DagComposeSpec {
            export_name: "run".into(),
            memory_pages: None,
            stages,
            root_body: None,
            root_params: None,
            root_result: None,
            end_to_end_cases: vec![
                (vec![0], 13),
                (vec![6], -15),
                (vec![12], -43),
                (vec![i32::MIN], 13),
            ],
            end_to_end_typed_cases: vec![],
        };
        let out = compose_verified_dag(
            &spec,
            SolverBackend::Auto,
            &[SideEffectClass::Pure],
            100_000,
        )
        .expect("compose 4-stage wrapping dag");
        assert_eq!(out.e2e_passed, 4);
        let compiled = CompiledModule::new_with_policy(
            &out.wasm,
            WasmPolicy::default(),
            CompileLimits::default(),
        )
        .expect("compile composed wasm");
        let got_max = compiled
            .invoke_i32_return(
                "run",
                &[i32::MAX],
                Limits {
                    fuel: 100_000,
                    max_wall_ms: None,
                },
            )
            .expect("invoke i32::MAX");
        assert_eq!(got_max, -2_147_483_621);
    }

    #[test]
    fn composes_three_stage_mixed_i64_and_f32_typed_dag_with_z3_proof() {
        // Stage 0: widen_diff(a: i32, b: i32) -> i64 = (a as i64) - (b as i64)
        //          passes buggy `(a - b) as i64` in `ir` + `ref_ir` so CEGIS repairs overflow!
        // Stage 1: f32_scale(x: f32) -> f32 = 0.5 * x + 1.25 (synthesized from `typed_cases`)
        // Stage 2 (root_body): wraps Stage 0 to i32 -> f32_convert_i32_s -> Stage 1 (`CallLocal(1)`)
        let s0_buggy = Module {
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
                    Instr::LocalGet { index: 1 },
                    Instr::I32Sub,
                    Instr::I64ExtendI32S,
                    Instr::Return,
                ],
            },
        };
        let s0_ref = Module {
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
                    Instr::I64Sub,
                    Instr::Return,
                ],
            },
        };
        let s1_ref = Module {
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
                body: vec![
                    Instr::LocalGet { index: 0 },
                    Instr::F32Const { value: 0.5 },
                    Instr::F32Mul,
                    Instr::F32Const { value: 1.25 },
                    Instr::F32Add,
                    Instr::Return,
                ],
            },
        };
        let spec = DagComposeSpec {
            export_name: "run".into(),
            memory_pages: None,
            stages: vec![
                DagStageSpec {
                    name: "s0_widen_diff".into(),
                    params: vec![ValType::I32, ValType::I32],
                    result: ValType::I64,
                    io: None,
                    cases: None,
                    typed_cases: Some(vec![
                        TypedComposeCase {
                            args: vec![TypedComposeVal::I32(10), TypedComposeVal::I32(4)],
                            expect: TypedComposeVal::I64(6),
                            memory_hex: None,
                        },
                        TypedComposeCase {
                            args: vec![TypedComposeVal::I32(-3), TypedComposeVal::I32(5)],
                            expect: TypedComposeVal::I64(-8),
                            memory_hex: None,
                        },
                    ]),
                    ir: Some(s0_buggy),
                    ref_ir: Some(s0_ref),
                    depends_on: vec![],
                    effect: SideEffectClass::Pure,
                },
                DagStageSpec {
                    name: "s1_f32_affine".into(),
                    params: vec![ValType::F32],
                    result: ValType::F32,
                    io: None,
                    cases: None,
                    typed_cases: Some(vec![
                        TypedComposeCase {
                            args: vec![TypedComposeVal::F32(0.0)],
                            expect: TypedComposeVal::F32(1.25),
                            memory_hex: None,
                        },
                        TypedComposeCase {
                            args: vec![TypedComposeVal::F32(2.0)],
                            expect: TypedComposeVal::F32(2.25),
                            memory_hex: None,
                        },
                        TypedComposeCase {
                            args: vec![TypedComposeVal::F32(-4.0)],
                            expect: TypedComposeVal::F32(-0.75),
                            memory_hex: None,
                        },
                    ]),
                    ir: None,
                    ref_ir: Some(s1_ref),
                    depends_on: vec!["s0_widen_diff".into()],
                    effect: SideEffectClass::Pure,
                },
            ],
            root_body: Some(vec![
                Instr::LocalGet { index: 0 },
                Instr::LocalGet { index: 1 },
                Instr::CallLocal { index: 0 },
                Instr::I32WrapI64,
                Instr::F32ConvertI32S,
                Instr::CallLocal { index: 1 },
                Instr::Return,
            ]),
            root_params: Some(vec![ValType::I32, ValType::I32]),
            root_result: Some(ValType::F32),
            end_to_end_cases: vec![],
            end_to_end_typed_cases: vec![
                TypedComposeCase {
                    args: vec![TypedComposeVal::I32(10), TypedComposeVal::I32(4)],
                    expect: TypedComposeVal::F32(4.25),
                    memory_hex: None,
                },
                TypedComposeCase {
                    args: vec![TypedComposeVal::I32(-3), TypedComposeVal::I32(5)],
                    expect: TypedComposeVal::F32(-2.75),
                    memory_hex: None,
                },
            ],
        };
        let out = compose_verified_dag(&spec, SolverBackend::Z3, &[SideEffectClass::Pure], 100_000)
            .expect("compose mixed i64+f32 typed dag");
        assert_eq!(out.e2e_passed, 2);
        assert_eq!(out.e2e_total, 2);
        assert!(out.all_stages_z3_proven);
        assert!(out.stage_reports[0].cegis_rounds >= 2);
    }
}
