//! Hierarchical Multi-Function Module Planner (`v22`, Era 2).
//!
//! Turns a declarative [`ModulePlan`] (function signatures, dependency call graph, optional
//! per-function Program IR or I/O specs, optional arena/memory settings, and end-to-end checks)
//! into a wavefront-scheduled, parallel-synthesized, validated multi-function WebAssembly
//! [`Module`] (and optional Component Model binary) verified end-to-end in Wasmtime.

use std::collections::{BTreeMap, HashMap, HashSet, VecDeque};

use anyhow::{bail, ensure, Context, Result};
use serde::{Deserialize, Serialize};
use vc_ir::{
    instr_tree_node_count, validate_module, Func, FuncSig, ImportDecl, Instr, Module, ValType,
    MAX_HELPERS, PROGRAM_IR_VERSION,
};
use vc_lower_wasm::{lower_component, lower_module};
use vc_refine::const_opt::{repair_candidate_constants, synthesize_with_flexible_constants};
use vc_refine::{
    canonicalize_module, repair_typed_candidate_constants, repair_typed_candidate_structural,
    synthesize_typed_flexible_constants, EGraphConfig, TypedRepairCase,
};
use vc_smt::{check_equivalence, SolverBackend};
use vc_verify::{
    CompileLimits, CompiledComponent, CompiledModule, Limits, MemoryReadOffset, WasmPolicy,
    WasmScalar,
};

use crate::compose::TypedComposeVal;
use crate::symbol::SideEffectClass;

/// Optional linear-memory readback offset for planned test cases (`integer` or `"result"`).
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(untagged)]
pub enum MemoryReadOffsetSpec {
    Fixed(usize),
    Result(ResultOffsetTag),
}

/// Tag accepting only the literal string `"result"` for [`MemoryReadOffsetSpec::Result`].
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum ResultOffsetTag {
    Result,
}

impl MemoryReadOffsetSpec {
    /// Convert into [`vc_verify::MemoryReadOffset`].
    #[must_use]
    pub fn to_verify(self) -> MemoryReadOffset {
        match self {
            Self::Fixed(off) => MemoryReadOffset::Fixed(off),
            Self::Result(ResultOffsetTag::Result) => MemoryReadOffset::FromResultI32,
        }
    }
}

/// Typed test vector supporting optional initial memory, readback offset, and expected memory hex.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct PlannedCase {
    pub args: Vec<TypedComposeVal>,
    pub expect: TypedComposeVal,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub memory_hex: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub expect_memory_hex: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub read_memory_offset: Option<MemoryReadOffsetSpec>,
}

impl PlannedCase {
    fn decode_hex_opt(raw: Option<&str>, label: &str) -> Result<Vec<u8>> {
        let Some(raw) = raw else {
            return Ok(Vec::new());
        };
        let clean = raw.trim().strip_prefix("0x").unwrap_or(raw.trim());
        ensure!(
            clean.len().is_multiple_of(2),
            "{label} must have even hex length"
        );
        let mut out = Vec::with_capacity(clean.len() / 2);
        let (chunks, _) = clean.as_bytes().as_chunks::<2>();
        for chunk in chunks {
            let s = std::str::from_utf8(chunk)?;
            out.push(u8::from_str_radix(s, 16)?);
        }
        Ok(out)
    }

    fn init_mem_bytes(&self) -> Result<Vec<u8>> {
        Self::decode_hex_opt(self.memory_hex.as_deref(), "memory_hex")
    }

    fn expect_mem_bytes(&self) -> Result<Option<Vec<u8>>> {
        match self.expect_memory_hex.as_deref() {
            Some(s) => Ok(Some(Self::decode_hex_opt(Some(s), "expect_memory_hex")?)),
            None => Ok(None),
        }
    }
}

fn default_i32_params() -> Vec<ValType> {
    vec![ValType::I32]
}

fn default_i32_result() -> ValType {
    ValType::I32
}

fn default_export_name() -> String {
    "run".to_string()
}

/// Declarative specification for one function node inside a [`ModulePlan`].
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct PlannedFunc {
    pub name: String,
    #[serde(default = "default_i32_params")]
    pub params: Vec<ValType>,
    #[serde(default = "default_i32_result")]
    pub result: ValType,
    #[serde(default)]
    pub locals: Vec<ValType>,
    #[serde(default)]
    pub depends_on: Vec<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub prompt: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub io: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub cases: Option<Vec<(Vec<i32>, i32)>>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub typed_cases: Option<Vec<PlannedCase>>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub ir: Option<Module>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub ref_ir: Option<Module>,
    #[serde(default)]
    pub effect: SideEffectClass,
}

/// Optional `(ptr, len)` parameter pair coalesced into a Canonical ABI `list<T>` or `string`.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct SliceParamSpec {
    pub index: usize,
    pub wit_type: String,
}

/// Top-level hierarchical multi-function module plan (`action = "plan_module"`).
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct ModulePlan {
    #[serde(default = "default_export_name")]
    pub export_name: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub memory_pages: Option<u32>,
    #[serde(default)]
    pub allow_arena: bool,
    #[serde(default)]
    pub imports: Vec<ImportDecl>,
    pub functions: Vec<PlannedFunc>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub root: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub root_body: Option<Vec<Instr>>,
    #[serde(default)]
    pub end_to_end_cases: Vec<(Vec<i32>, i32)>,
    #[serde(default)]
    pub end_to_end_typed_cases: Vec<PlannedCase>,
    #[serde(default)]
    pub emit_component: bool,
    #[serde(default)]
    pub slice_params: Vec<SliceParamSpec>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub component_package: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub component_interface: Option<String>,
}

/// Per-function telemetry reported by [`synthesize_module_plan`].
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct FunctionPlanReport {
    pub name: String,
    pub level: usize,
    pub helper_index: Option<usize>,
    pub depends_on: Vec<String>,
    pub instrs: usize,
    pub cases_passed: usize,
    pub cases_total: usize,
    pub z3_proven: Option<bool>,
    pub solver: Option<String>,
    pub cegis_rounds: usize,
    pub source: String,
}

/// Verified output of [`synthesize_module_plan`].
#[derive(Clone, Debug)]
pub struct ModulePlanOutcome {
    pub module: Module,
    pub wasm: Vec<u8>,
    pub levels: Vec<Vec<String>>,
    pub topo_order: Vec<String>,
    pub call_graph: BTreeMap<String, Vec<String>>,
    pub function_reports: Vec<FunctionPlanReport>,
    pub total_instrs: usize,
    pub parallel_waves: usize,
    pub e2e_passed: usize,
    pub e2e_total: usize,
    pub all_z3_proven: bool,
    pub component_wasm: Option<Vec<u8>>,
    pub component_verified: Option<bool>,
}

/// Validate `plan` acyclicity/constraints and group function indices into parallel wavefront levels.
///
/// Returns `(levels, root_idx)`. Every function in `levels[L]` only depends on functions in
/// levels `< L`, preserving declaration order deterministically inside each level.
pub fn plan_wavefront_levels(plan: &ModulePlan) -> Result<(Vec<Vec<usize>>, usize)> {
    ensure!(!plan.functions.is_empty(), "module plan has no functions");
    if plan.allow_arena && plan.memory_pages.is_none() {
        bail!("module plan sets `allow_arena: true` without `memory_pages`");
    }

    let n = plan.functions.len();
    let mut name_to_idx: HashMap<&str, usize> = HashMap::with_capacity(n);
    for (idx, f) in plan.functions.iter().enumerate() {
        ensure!(
            !f.name.trim().is_empty(),
            "function at index {idx} has empty name"
        );
        ensure!(
            name_to_idx.insert(f.name.as_str(), idx).is_none(),
            "duplicate function name `{}` in module plan",
            f.name
        );
    }

    let mut indeg = vec![0usize; n];
    let mut outdeg = vec![0usize; n];
    let mut dependents: Vec<Vec<usize>> = vec![Vec::new(); n];
    for (idx, f) in plan.functions.iter().enumerate() {
        let mut seen_deps: HashSet<&str> = HashSet::new();
        for dep in &f.depends_on {
            let Some(&dep_idx) = name_to_idx.get(dep.as_str()) else {
                bail!("function `{}` depends on unknown function `{dep}`", f.name);
            };
            ensure!(
                dep_idx != idx,
                "self-dependency cycle detected on function `{}`",
                f.name
            );
            if seen_deps.insert(dep.as_str()) {
                indeg[idx] += 1;
                outdeg[dep_idx] += 1;
                dependents[dep_idx].push(idx);
            }
        }
    }

    let mut ready: VecDeque<usize> = (0..n).filter(|&i| indeg[i] == 0).collect();
    let mut levels: Vec<Vec<usize>> = Vec::new();
    let mut visited = 0usize;

    while !ready.is_empty() {
        let mut cur_wave: Vec<usize> = ready.drain(..).collect();
        cur_wave.sort_unstable();
        visited += cur_wave.len();
        let mut next_wave = Vec::new();
        for &u in &cur_wave {
            for &v in &dependents[u] {
                indeg[v] -= 1;
                if indeg[v] == 0 {
                    next_wave.push(v);
                }
            }
        }
        next_wave.sort_unstable();
        ready.extend(next_wave);
        levels.push(cur_wave);
    }

    ensure!(
        visited == n,
        "cycle detected in module plan dependency graph (visited {visited}/{n})"
    );

    let root_idx = if let Some(ref root_name) = plan.root {
        let Some(&idx) = name_to_idx.get(root_name.as_str()) else {
            bail!("explicit root `{root_name}` not found in module plan");
        };
        ensure!(
            outdeg[idx] == 0,
            "explicit root `{root_name}` cannot have dependent functions"
        );
        idx
    } else {
        let sinks: Vec<usize> = (0..n).filter(|&i| outdeg[i] == 0).collect();
        if sinks.len() == 1 {
            sinks[0]
        } else {
            levels
                .last()
                .and_then(|w| w.last().copied())
                .context("module plan produced no wavefront levels")?
        }
    };

    let helper_count = if plan.root_body.is_some() { n } else { n - 1 };
    ensure!(
        helper_count <= MAX_HELPERS,
        "module plan requires {helper_count} helpers, exceeding MAX_HELPERS ({MAX_HELPERS})"
    );

    Ok((levels, root_idx))
}

/// Recursively remap `Instr::CallLocal { index }` from local `0..dep_global_indices.len()` slots
/// into global `module.helpers` indices. Fails closed if any index is out of bounds.
pub fn remap_call_local_instrs(instrs: &[Instr], dep_global_indices: &[u32]) -> Result<Vec<Instr>> {
    let mut out = Vec::with_capacity(instrs.len());
    for ins in instrs {
        let mapped = match ins {
            Instr::CallLocal { index } => {
                let Some(&global_idx) = dep_global_indices.get(*index as usize) else {
                    bail!(
                        "call_local index {index} out of bounds for {} declared dependencies",
                        dep_global_indices.len()
                    );
                };
                Instr::CallLocal { index: global_idx }
            }
            Instr::Block { result, body } => Instr::Block {
                result: *result,
                body: remap_call_local_instrs(body, dep_global_indices)?,
            },
            Instr::Loop { result, body } => Instr::Loop {
                result: *result,
                body: remap_call_local_instrs(body, dep_global_indices)?,
            },
            Instr::IfElse {
                result,
                then_body,
                else_body,
            } => Instr::IfElse {
                result: *result,
                then_body: remap_call_local_instrs(then_body, dep_global_indices)?,
                else_body: remap_call_local_instrs(else_body, dep_global_indices)?,
            },
            other => other.clone(),
        };
        out.push(mapped);
    }
    Ok(out)
}

fn validate_call_local_bounds(instrs: &[Instr], helper_len: usize) -> Result<()> {
    for ins in instrs {
        match ins {
            Instr::CallLocal { index } => {
                ensure!(
                    (*index as usize) < helper_len,
                    "call_local index {index} out of bounds for {helper_len} available helpers"
                );
            }
            Instr::Block { body, .. } | Instr::Loop { body, .. } => {
                validate_call_local_bounds(body, helper_len)?;
            }
            Instr::IfElse {
                then_body,
                else_body,
                ..
            } => {
                validate_call_local_bounds(then_body, helper_len)?;
                validate_call_local_bounds(else_body, helper_len)?;
            }
            _ => {}
        }
    }
    Ok(())
}

fn rewrite_local_gets(instrs: &[Instr], remap: &HashMap<u32, u32>) -> Vec<Instr> {
    instrs
        .iter()
        .map(|ins| match ins {
            Instr::LocalGet { index } => Instr::LocalGet {
                index: remap.get(index).copied().unwrap_or(*index),
            },
            Instr::LocalSet { index } => Instr::LocalSet {
                index: remap.get(index).copied().unwrap_or(*index),
            },
            Instr::Block { result, body } => Instr::Block {
                result: *result,
                body: rewrite_local_gets(body, remap),
            },
            Instr::Loop { result, body } => Instr::Loop {
                result: *result,
                body: rewrite_local_gets(body, remap),
            },
            Instr::IfElse {
                result,
                then_body,
                else_body,
            } => Instr::IfElse {
                result: *result,
                then_body: rewrite_local_gets(then_body, remap),
                else_body: rewrite_local_gets(else_body, remap),
            },
            other => other.clone(),
        })
        .collect()
}

/// Parse signed i32 examples for synthesis, planning and DAG composition.
pub fn parse_io_str(raw: &str) -> Result<Vec<(Vec<i32>, i32)>> {
    let mut out = Vec::new();
    for part in raw.split(';').map(str::trim).filter(|s| !s.is_empty()) {
        let (lhs, rhs) = part
            .split_once("->")
            .with_context(|| format!("invalid I/O entry `{part}` (expected `args->expect`)"))?;
        let expect_i32 = rhs
            .trim()
            .parse::<i32>()
            .with_context(|| format!("invalid i32 expect `{rhs}`"))?;
        let args = if matches!(lhs.trim(), "" | "()") {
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
    ensure!(!out.is_empty(), "`io` specification is empty");
    let arity = out[0].0.len();
    ensure!(
        out.iter().all(|(a, _)| a.len() == arity),
        "inconsistent arity across `io` cases"
    );
    Ok(out)
}

#[test]
fn inline_example_grammar() {
    assert_eq!(parse_io_str("->42; ()->42").unwrap(), vec![(vec![], 42); 2]);
    assert!(parse_io_str("0->1;()->1").is_err());
    assert!(parse_io_str("2147483648->0").is_err());
    assert!(parse_io_str("0->-2147483649").is_err());
}

fn resolve_i32_cases(f: &PlannedFunc) -> Result<Vec<(Vec<i32>, i32)>> {
    if let Some(ref c) = f.cases {
        return Ok(c.clone());
    }
    if let Some(ref raw) = f.io {
        return parse_io_str(raw);
    }
    Ok(Vec::new())
}

fn scalar_from_val(v: TypedComposeVal) -> WasmScalar {
    match v {
        TypedComposeVal::I32(x) => WasmScalar::I32(x),
        TypedComposeVal::I64(x) => WasmScalar::I64(x),
        TypedComposeVal::F32(x) => WasmScalar::F32(x),
        TypedComposeVal::F64(x) => WasmScalar::F64(x),
    }
}

fn concrete_from_val(v: TypedComposeVal) -> vc_smt::eval::ConcreteVal {
    match v {
        TypedComposeVal::I32(x) => vc_smt::eval::ConcreteVal::I32(x),
        TypedComposeVal::I64(x) => vc_smt::eval::ConcreteVal::I64(x),
        TypedComposeVal::F32(x) => vc_smt::eval::ConcreteVal::F32(x),
        TypedComposeVal::F64(x) => vc_smt::eval::ConcreteVal::F64(x),
    }
}

fn val_from_wasm(v: &WasmScalar) -> TypedComposeVal {
    match v {
        WasmScalar::I32(x) => TypedComposeVal::I32(*x),
        WasmScalar::I64(x) => TypedComposeVal::I64(*x),
        WasmScalar::F32(x) => TypedComposeVal::F32(*x),
        WasmScalar::F64(x) => TypedComposeVal::F64(*x),
    }
}

fn val_type_of_scalar(v: TypedComposeVal) -> ValType {
    match v {
        TypedComposeVal::I32(_) => ValType::I32,
        TypedComposeVal::I64(_) => ValType::I64,
        TypedComposeVal::F32(_) => ValType::F32,
        TypedComposeVal::F64(_) => ValType::F64,
    }
}

fn build_module_with_helpers(
    export_name: &str,
    imports: &[ImportDecl],
    memory_pages: Option<u32>,
    helpers: &[Func],
    func: Func,
) -> Module {
    Module {
        program_ir_version: PROGRAM_IR_VERSION,
        export_name: if export_name.trim().is_empty() {
            "run".to_string()
        } else {
            export_name.trim().to_string()
        },
        imports: imports.to_vec(),
        memory_pages,
        helpers: helpers.to_vec(),
        func,
    }
}

fn verify_cases_wasmtime(
    module: &Module,
    i32_cases: &[(Vec<i32>, i32)],
    typed_cases: &[PlannedCase],
    fuel: u64,
) -> Result<usize> {
    if i32_cases.is_empty() && typed_cases.is_empty() {
        return Ok(0);
    }
    validate_module(module).context("module failed validation before Wasmtime execution")?;
    let wasm = lower_module(module).context("lower module for Wasmtime verification")?;
    let policy = WasmPolicy {
        allow_memory: module.memory_pages.is_some(),
        ..WasmPolicy::default()
    };
    let compiled = CompiledModule::new_with_policy(&wasm, policy, CompileLimits::default())
        .context("Wasmtime compile planned function/module")?;
    let lim = Limits {
        fuel,
        max_wall_ms: None,
    };
    let mut passed = 0usize;

    if !i32_cases.is_empty() {
        let mut sess = compiled
            .prepare_invoke(&module.export_name)
            .context("prepare Wasmtime i32 session")?;
        for (ci, (args, expect)) in i32_cases.iter().enumerate() {
            let got = sess
                .invoke_i32_return(args, lim)
                .with_context(|| format!("execute i32 case {ci} on `{}`", module.export_name))?;
            ensure!(
                got == *expect,
                "i32 case {ci} failed on `{}`: args={args:?}, expected={expect}, got={got}",
                module.export_name
            );
            passed += 1;
        }
    }

    for (ci, tc) in typed_cases.iter().enumerate() {
        let w_args: Vec<WasmScalar> = tc.args.iter().copied().map(scalar_from_val).collect();
        let init_mem = tc.init_mem_bytes()?;
        let expect_mem = tc.expect_mem_bytes()?;
        let need_mem = module.memory_pages.is_some()
            || !init_mem.is_empty()
            || expect_mem.is_some()
            || tc.read_memory_offset.is_some();

        let (got, mem_out) = if need_mem {
            let read_off = tc
                .read_memory_offset
                .map_or(MemoryReadOffset::Fixed(0), MemoryReadOffsetSpec::to_verify);
            let read_len = expect_mem.as_ref().map_or(0, Vec::len);
            let (val, _fuel_used, mem_bytes) = compiled
                .invoke_scalar_with_memory_readback_at(
                    &module.export_name,
                    &w_args,
                    &init_mem,
                    read_off,
                    read_len,
                    lim,
                    None,
                )
                .with_context(|| format!("execute typed case {ci} on `{}`", module.export_name))?;
            (val, Some(mem_bytes))
        } else {
            let val = compiled
                .invoke_scalar_return(&module.export_name, &w_args, lim)
                .with_context(|| format!("execute typed case {ci} on `{}`", module.export_name))?;
            (val, None)
        };

        ensure!(
            tc.expect.matches_wasm(got.clone()),
            "typed case {ci} failed on `{}`: expected={:?}, got={got:?}",
            module.export_name,
            tc.expect
        );
        if let Some(ref want_mem) = expect_mem {
            let got_mem = mem_out.as_deref().unwrap_or(&[]);
            ensure!(
                got_mem.len() >= want_mem.len()
                    && &got_mem[..want_mem.len()] == want_mem.as_slice(),
                "typed case {ci} memory mismatch on `{}`: expected prefix {}, got {}",
                module.export_name,
                hex::encode(want_mem),
                hex::encode(&got_mem[..got_mem.len().min(want_mem.len())])
            );
        }
        passed += 1;
    }

    Ok(passed)
}

fn eval_helper_wasmtime(
    helpers: &[Func],
    helper_idx: usize,
    memory_pages: Option<u32>,
    imports: &[ImportDecl],
    args: &[WasmScalar],
    init_mem: &[u8],
    fuel: u64,
) -> Result<WasmScalar> {
    let target = helpers
        .get(helper_idx)
        .with_context(|| format!("missing dependency helper index {helper_idx}"))?
        .clone();
    let wrapper =
        build_module_with_helpers("dep", imports, memory_pages, &helpers[..helper_idx], target);
    validate_module(&wrapper)?;
    let wasm = lower_module(&wrapper)?;
    let policy = WasmPolicy {
        allow_memory: memory_pages.is_some(),
        ..WasmPolicy::default()
    };
    let compiled = CompiledModule::new_with_policy(&wasm, policy, CompileLimits::default())?;
    let lim = Limits {
        fuel,
        max_wall_ms: None,
    };
    if memory_pages.is_some() || !init_mem.is_empty() {
        let (val, _) = compiled.invoke_scalar_with_memory("dep", args, init_mem, lim, None)?;
        Ok(val)
    } else {
        compiled.invoke_scalar_return("dep", args, lim)
    }
}

#[allow(clippy::too_many_arguments)]
fn build_auto_wired_func(
    pf: &PlannedFunc,
    available_helpers: &[Func],
    dep_global_indices: &[u32],
    memory_pages: Option<u32>,
    imports: &[ImportDecl],
    i32_cases: &[(Vec<i32>, i32)],
    typed_cases: &[PlannedCase],
    fuel: u64,
) -> Result<Func> {
    ensure!(
        !dep_global_indices.is_empty(),
        "auto_wired requires at least one dependency"
    );

    let dep_res_types: Vec<ValType> = dep_global_indices
        .iter()
        .map(|&gi| {
            available_helpers
                .get(gi as usize)
                .and_then(|h| h.sig.results.first().copied())
                .unwrap_or(ValType::I32)
        })
        .collect();

    let all_i32 = typed_cases.is_empty()
        && pf.result == ValType::I32
        && pf.params.iter().all(|&t| t == ValType::I32)
        && dep_res_types.iter().all(|&t| t == ValType::I32);

    let (comb_locals, comb_body) = if all_i32 {
        ensure!(
            !i32_cases.is_empty(),
            "auto_wired function `{}` requires I/O cases or explicit `ir`",
            pf.name
        );
        let mut inter_cases: Vec<(Vec<i32>, i32)> = Vec::with_capacity(i32_cases.len());
        for (args, exp) in i32_cases {
            let w_args: Vec<WasmScalar> = args.iter().map(|&v| WasmScalar::I32(v)).collect();
            let mut dep_outs = Vec::with_capacity(dep_global_indices.len());
            for &gi in dep_global_indices {
                let got = eval_helper_wasmtime(
                    available_helpers,
                    gi as usize,
                    memory_pages,
                    imports,
                    &w_args,
                    &[],
                    fuel,
                )?;
                let WasmScalar::I32(val) = got else {
                    bail!("dependency helper {gi} returned non-i32 for i32 auto-wiring");
                };
                dep_outs.push(val);
            }
            inter_cases.push((dep_outs, *exp));
        }
        let refs: Vec<(&[i32], i32)> = inter_cases
            .iter()
            .map(|(a, y)| (a.as_slice(), *y))
            .collect();
        let comb_mod =
            if dep_global_indices.len() == 1 && inter_cases.iter().all(|(a, y)| a[0] == *y) {
                build_module_with_helpers(
                    "comb",
                    &[],
                    None,
                    &[],
                    Func {
                        sig: FuncSig {
                            params: vec![ValType::I32],
                            results: vec![ValType::I32],
                        },
                        locals: Vec::new(),
                        body: vec![Instr::LocalGet { index: 0 }, Instr::Return],
                    },
                )
            } else {
                synthesize_with_flexible_constants(dep_global_indices.len(), &[], &refs, "comb")
                    .with_context(|| {
                        format!(
                            "auto_wired combinator synthesis failed for `{}` (depends_on={:?})",
                            pf.name, pf.depends_on
                        )
                    })?
            };
        let canon = canonicalize_module(&comb_mod, EGraphConfig::default())
            .map(|r| r.module)
            .unwrap_or(comb_mod);
        (canon.func.locals, canon.func.body)
    } else {
        ensure!(
            !typed_cases.is_empty(),
            "typed auto_wired function `{}` requires `typed_cases` or explicit `ir`",
            pf.name
        );
        let mut repair_cases: Vec<TypedRepairCase> = Vec::with_capacity(typed_cases.len());
        for tc in typed_cases {
            let init_mem = tc.init_mem_bytes()?;
            let w_args: Vec<WasmScalar> = tc.args.iter().copied().map(scalar_from_val).collect();
            let mut dep_outs = Vec::with_capacity(dep_global_indices.len());
            for &gi in dep_global_indices {
                let got = eval_helper_wasmtime(
                    available_helpers,
                    gi as usize,
                    memory_pages,
                    imports,
                    &w_args,
                    &init_mem,
                    fuel,
                )?;
                dep_outs.push(concrete_from_val(val_from_wasm(&got)));
            }
            repair_cases.push(TypedRepairCase {
                args: dep_outs,
                expect: concrete_from_val(tc.expect),
                init_mem: Vec::new(),
            });
        }
        let comb_sig = FuncSig {
            params: dep_res_types.clone(),
            results: vec![pf.result],
        };
        let identity = dep_global_indices.len() == 1
            && dep_res_types[0] == pf.result
            && repair_cases.iter().all(|c| c.args[0] == c.expect);
        let comb_mod = if identity {
            build_module_with_helpers(
                "comb",
                &[],
                None,
                &[],
                Func {
                    sig: comb_sig,
                    locals: Vec::new(),
                    body: vec![Instr::LocalGet { index: 0 }, Instr::Return],
                },
            )
        } else {
            synthesize_typed_flexible_constants(&comb_sig, &repair_cases, "comb").with_context(
                || {
                    format!(
                        "typed auto_wired combinator synthesis failed for `{}`",
                        pf.name
                    )
                },
            )?
        };
        let canon = canonicalize_module(&comb_mod, EGraphConfig::default())
            .map(|r| r.module)
            .unwrap_or(comb_mod);
        (canon.func.locals, canon.func.body)
    };

    // Evaluate each dependency helper exactly once into scratch locals `[np .. np + k)`.
    let np = pf.params.len() as u32;
    let k = dep_global_indices.len() as u32;
    let mut locals = dep_res_types;
    locals.extend(comb_locals.iter().copied());

    let mut body: Vec<Instr> = Vec::new();
    for (j, &gi) in dep_global_indices.iter().enumerate() {
        let dep_arity = available_helpers
            .get(gi as usize)
            .map_or(pf.params.len(), |h| h.sig.params.len());
        ensure!(
            dep_arity <= pf.params.len(),
            "auto_wired `{}` has {} params but dependency helper {gi} expects {dep_arity}",
            pf.name,
            pf.params.len()
        );
        for p_idx in 0..dep_arity {
            body.push(Instr::LocalGet {
                index: p_idx as u32,
            });
        }
        body.push(Instr::CallLocal { index: gi });
        body.push(Instr::LocalSet {
            index: np + (j as u32),
        });
    }

    // Rewrite combinator local indices: dep param j -> scratch local np + j;
    // combinator local k + l -> np + k + l.
    let mut remap: HashMap<u32, u32> = HashMap::new();
    for j in 0..k {
        remap.insert(j, np + j);
    }
    for l in 0..(comb_locals.len() as u32) {
        remap.insert(k + l, np + k + l);
    }
    body.extend(rewrite_local_gets(&comb_body, &remap));

    Ok(Func {
        sig: FuncSig {
            params: pf.params.clone(),
            results: vec![pf.result],
        },
        locals,
        body,
    })
}

fn try_z3_check(
    cand: &Module,
    ref_ir: Option<&Module>,
    solver: SolverBackend,
) -> (Option<bool>, Option<String>) {
    if !cand.imports.is_empty() {
        return (None, None);
    }
    if let Some(spec_ir) = ref_ir {
        match check_equivalence(spec_ir, cand, solver) {
            Ok(eq) => (Some(eq.proven_formal), Some(eq.solver)),
            Err(_) => (None, None),
        }
    } else if cand.memory_pages.is_none() && cand.helpers.is_empty() {
        match check_equivalence(cand, cand, solver) {
            Ok(eq) => (Some(eq.proven_formal), Some(eq.solver)),
            Err(_) => (None, None),
        }
    } else {
        (None, None)
    }
}

#[allow(clippy::too_many_arguments)]
fn build_single_function(
    pf: &PlannedFunc,
    level: usize,
    helper_index: Option<usize>,
    available_helpers: &[Func],
    dep_global_indices: &[u32],
    memory_pages: Option<u32>,
    imports: &[ImportDecl],
    solver: SolverBackend,
    allowed_effects: &[SideEffectClass],
    fuel: u64,
) -> Result<(Func, FunctionPlanReport)> {
    ensure!(
        allowed_effects.contains(&pf.effect),
        "capability-denied: function `{}` declares effect `{:?}`, allowed={allowed_effects:?}",
        pf.name,
        pf.effect
    );

    let mut i32_cases = resolve_i32_cases(pf)?;
    let typed_cases: &[PlannedCase] = pf.typed_cases.as_deref().unwrap_or(&[]);
    let mut cegis_rounds = 1usize;
    let (func, source, mut z3_proven, mut solver_used) = if let Some(ref provided) = pf.ir {
        let mut func = provided.func.clone();
        let already_global =
            !available_helpers.is_empty() && provided.helpers.len() == available_helpers.len();
        if dep_global_indices.is_empty() || already_global {
            validate_call_local_bounds(&func.body, available_helpers.len())?;
        } else {
            func.body =
                remap_call_local_instrs(&func.body, dep_global_indices).with_context(|| {
                    format!("remap call_local indices in provided IR for `{}`", pf.name)
                })?;
        }
        let assembled =
            build_module_with_helpers(&pf.name, imports, memory_pages, available_helpers, func);
        validate_module(&assembled)
            .with_context(|| format!("provided IR for `{}` failed validation", pf.name))?;
        let canon_if_pure = if assembled.helpers.is_empty()
            && assembled.memory_pages.is_none()
            && assembled.imports.is_empty()
        {
            let repaired = if !i32_cases.is_empty() {
                let refs: Vec<(&[i32], i32)> =
                    i32_cases.iter().map(|(a, y)| (a.as_slice(), *y)).collect();
                if verify_cases_wasmtime(&assembled, &i32_cases, typed_cases, fuel).is_ok() {
                    assembled
                } else {
                    repair_candidate_constants(&assembled, &refs).unwrap_or(assembled)
                }
            } else if !typed_cases.is_empty() {
                let rc: Vec<TypedRepairCase> = typed_cases
                    .iter()
                    .map(|tc| {
                        Ok(TypedRepairCase {
                            args: tc.args.iter().copied().map(concrete_from_val).collect(),
                            expect: concrete_from_val(tc.expect),
                            init_mem: tc.init_mem_bytes()?,
                        })
                    })
                    .collect::<Result<Vec<_>>>()?;
                if verify_cases_wasmtime(&assembled, &i32_cases, typed_cases, fuel).is_ok() {
                    assembled
                } else {
                    repair_typed_candidate_structural(&assembled, &rc)
                        .or_else(|| repair_typed_candidate_constants(&assembled, &rc))
                        .unwrap_or(assembled)
                }
            } else {
                assembled
            };
            canonicalize_module(&repaired, EGraphConfig::default())
                .map(|r| r.module)
                .unwrap_or(repaired)
        } else {
            assembled
        };
        let (zp, sv) = try_z3_check(&canon_if_pure, pf.ref_ir.as_ref(), solver);
        (canon_if_pure.func, "provided_ir".to_string(), zp, sv)
    } else if !dep_global_indices.is_empty() {
        let f = build_auto_wired_func(
            pf,
            available_helpers,
            dep_global_indices,
            memory_pages,
            imports,
            &i32_cases,
            typed_cases,
            fuel,
        )?;
        let assembled = build_module_with_helpers(
            &pf.name,
            imports,
            memory_pages,
            available_helpers,
            f.clone(),
        );
        let (zp, sv) = try_z3_check(&assembled, pf.ref_ir.as_ref(), solver);
        (f, "auto_wired".to_string(), zp, sv)
    } else {
        // Leaf synthesis with up to 3 CEGIS rounds when `ref_ir` is supplied.
        let is_typed = !typed_cases.is_empty()
            || pf.result != ValType::I32
            || pf.params.iter().any(|&t| t != ValType::I32)
            || pf.ref_ir.as_ref().is_some_and(|m| {
                m.func.sig.results != [ValType::I32]
                    || m.func.sig.params.iter().any(|&t| t != ValType::I32)
            });

        let mut chosen_mod: Option<Module> = None;
        let mut zp_out: Option<bool> = None;
        let mut sv_out: Option<String> = None;

        if is_typed {
            let mut rc: Vec<TypedRepairCase> = typed_cases
                .iter()
                .map(|tc| {
                    Ok(TypedRepairCase {
                        args: tc.args.iter().copied().map(concrete_from_val).collect(),
                        expect: concrete_from_val(tc.expect),
                        init_mem: tc.init_mem_bytes()?,
                    })
                })
                .collect::<Result<Vec<_>>>()?;
            ensure!(
                !rc.is_empty(),
                "typed leaf function `{}` requires `typed_cases` or `ir`",
                pf.name
            );
            let sig = FuncSig {
                params: pf.params.clone(),
                results: vec![pf.result],
            };
            for round in 1..=3 {
                cegis_rounds = round;
                let mut raw_mod = synthesize_typed_flexible_constants(&sig, &rc, &pf.name)
                    .with_context(|| {
                        format!(
                            "typed leaf synthesis failed for `{}` at round {round}",
                            pf.name
                        )
                    })?;
                if raw_mod.memory_pages.is_none() {
                    raw_mod.memory_pages = memory_pages;
                }
                let canon = canonicalize_module(&raw_mod, EGraphConfig::default())
                    .map(|r| r.module)
                    .unwrap_or(raw_mod);
                if let Some(ref spec_ir) = pf.ref_ir {
                    let eq = check_equivalence(spec_ir, &canon, solver)?;
                    sv_out = Some(eq.solver.clone());
                    if eq.equivalent {
                        zp_out = Some(eq.proven_formal);
                        chosen_mod = Some(canon);
                        break;
                    }
                    if let Some(cx) = eq.counterexample {
                        let new_args: Vec<vc_smt::eval::ConcreteVal> = cx
                            .args
                            .into_iter()
                            .map(vc_smt::eval::ConcreteVal::I32)
                            .collect();
                        let new_exp = vc_smt::eval::ConcreteVal::I32(cx.spec_output);
                        rc.push(TypedRepairCase {
                            args: new_args,
                            expect: new_exp,
                            init_mem: Vec::new(),
                        });
                        continue;
                    }
                    zp_out = Some(false);
                    chosen_mod = Some(canon);
                    break;
                }
                let (zp, sv) = try_z3_check(&canon, None, solver);
                zp_out = zp;
                sv_out = sv;
                chosen_mod = Some(canon);
                break;
            }
        } else {
            ensure!(
                !i32_cases.is_empty(),
                "leaf function `{}` requires `io`, `cases`, or `ir`",
                pf.name
            );
            for round in 1..=3 {
                cegis_rounds = round;
                let refs: Vec<(&[i32], i32)> =
                    i32_cases.iter().map(|(a, y)| (a.as_slice(), *y)).collect();
                let raw_mod =
                    synthesize_with_flexible_constants(pf.params.len(), &[], &refs, &pf.name)
                        .with_context(|| {
                            format!("leaf synthesis failed for `{}` at round {round}", pf.name)
                        })?;
                let canon = canonicalize_module(&raw_mod, EGraphConfig::default())
                    .map(|r| r.module)
                    .unwrap_or(raw_mod);
                if let Some(ref spec_ir) = pf.ref_ir {
                    let eq = check_equivalence(spec_ir, &canon, solver)?;
                    sv_out = Some(eq.solver.clone());
                    if eq.equivalent {
                        zp_out = Some(eq.proven_formal);
                        chosen_mod = Some(canon);
                        break;
                    }
                    if let Some(cx) = eq.counterexample {
                        if !i32_cases.iter().any(|(a, _)| a == &cx.args) {
                            i32_cases.push((cx.args, cx.spec_output));
                            continue;
                        }
                    }
                    zp_out = Some(false);
                    chosen_mod = Some(canon);
                    break;
                }
                let (zp, sv) = try_z3_check(&canon, None, solver);
                zp_out = zp;
                sv_out = sv;
                chosen_mod = Some(canon);
                break;
            }
        }

        let final_mod = chosen_mod.context("leaf synthesis produced no module")?;
        if pf.ref_ir.is_some() && zp_out == Some(false) {
            bail!(
                "function `{}` failed formal equivalence vs `ref_ir`",
                pf.name
            );
        }
        (final_mod.func, "synthesized".to_string(), zp_out, sv_out)
    };

    // Final Wasmtime check on this function's own cases (including memory readback / offset="result").
    let check_mod = build_module_with_helpers(
        &pf.name,
        imports,
        memory_pages,
        available_helpers,
        func.clone(),
    );
    let cases_passed = verify_cases_wasmtime(&check_mod, &i32_cases, typed_cases, fuel)?;
    let cases_total = i32_cases.len() + typed_cases.len();
    if pf.ref_ir.is_some() && z3_proven.is_none() {
        let (zp, sv) = try_z3_check(&check_mod, pf.ref_ir.as_ref(), solver);
        z3_proven = zp;
        solver_used = sv;
    }

    let instrs = instr_tree_node_count(&func.body);
    let report = FunctionPlanReport {
        name: pf.name.clone(),
        level,
        helper_index,
        depends_on: pf.depends_on.clone(),
        instrs,
        cases_passed,
        cases_total,
        z3_proven,
        solver: solver_used,
        cegis_rounds,
        source,
    };
    Ok((func, report))
}

/// Synthesize, verify, and link a hierarchical multi-function [`ModulePlan`].
///
/// Wavefront levels run in order; independent functions inside each level run in parallel via
/// `std::thread::scope`.
pub fn synthesize_module_plan(
    plan: &ModulePlan,
    solver: SolverBackend,
    allowed_effects: &[SideEffectClass],
    fuel: u64,
) -> Result<ModulePlanOutcome> {
    let (levels, root_idx) = plan_wavefront_levels(plan)?;
    let name_to_idx: HashMap<&str, usize> = plan
        .functions
        .iter()
        .enumerate()
        .map(|(i, f)| (f.name.as_str(), i))
        .collect();

    let mut helpers: Vec<Func> = Vec::new();
    let mut fn_to_helper_idx: HashMap<usize, u32> = HashMap::new();
    let mut root_func_opt: Option<Func> = None;
    let mut reports_by_idx: HashMap<usize, FunctionPlanReport> = HashMap::new();
    let mut topo_order: Vec<String> = Vec::with_capacity(plan.functions.len());
    let mut level_names: Vec<Vec<String>> = Vec::with_capacity(levels.len());
    let mut call_graph: BTreeMap<String, Vec<String>> = BTreeMap::new();

    for (level_num, wave) in levels.iter().enumerate() {
        let mut cur_names = Vec::with_capacity(wave.len());
        let wave_results: Vec<(usize, Result<(Func, FunctionPlanReport)>)> =
            std::thread::scope(|scope| {
                let mut handles = Vec::with_capacity(wave.len());
                for &fn_idx in wave {
                    let pf = &plan.functions[fn_idx];
                    cur_names.push(pf.name.clone());
                    let dep_global_indices: Vec<u32> = pf
                        .depends_on
                        .iter()
                        .filter_map(|d| name_to_idx.get(d.as_str()))
                        .filter_map(|di| fn_to_helper_idx.get(di).copied())
                        .collect();
                    let helper_slot_preview = if plan.root_body.is_none() && fn_idx == root_idx {
                        None
                    } else {
                        // Helper indices are assigned deterministically after wave finishes;
                        // report updated below.
                        Some(0usize)
                    };
                    let helpers_ref = helpers.as_slice();
                    let imports_ref = plan.imports.as_slice();
                    let mem_pages = plan.memory_pages;
                    handles.push((
                        fn_idx,
                        scope.spawn(move || {
                            build_single_function(
                                pf,
                                level_num,
                                helper_slot_preview,
                                helpers_ref,
                                &dep_global_indices,
                                mem_pages,
                                imports_ref,
                                solver,
                                allowed_effects,
                                fuel,
                            )
                        }),
                    ));
                }

                let mut out = Vec::with_capacity(handles.len());
                for (fn_idx, h) in handles {
                    let res = match h.join() {
                        Ok(r) => r,
                        Err(_) => Err(anyhow::anyhow!(
                            "worker thread panicked synthesizing function `{}`",
                            plan.functions[fn_idx].name
                        )),
                    };
                    out.push((fn_idx, res));
                }
                out
            });

        level_names.push(cur_names);
        for (fn_idx, res) in wave_results {
            let (func, mut rep) = res?;
            let pf = &plan.functions[fn_idx];
            topo_order.push(pf.name.clone());
            call_graph.insert(pf.name.clone(), pf.depends_on.clone());
            if plan.root_body.is_none() && fn_idx == root_idx {
                rep.helper_index = None;
                root_func_opt = Some(func);
            } else {
                let h_idx = helpers.len();
                helpers.push(func);
                fn_to_helper_idx.insert(fn_idx, h_idx as u32);
                rep.helper_index = Some(h_idx);
            }
            reports_by_idx.insert(fn_idx, rep);
        }
    }

    let root_func = if let Some(ref custom_body) = plan.root_body {
        let root_pf = &plan.functions[root_idx];
        let dep_globals: Vec<u32> = (0..helpers.len() as u32).collect();
        let remapped = if custom_body
            .iter()
            .any(|ins| matches!(ins, Instr::CallLocal { .. }))
        {
            validate_call_local_bounds(custom_body, helpers.len())
                .map(|()| custom_body.clone())
                .or_else(|_| remap_call_local_instrs(custom_body, &dep_globals))?
        } else {
            custom_body.clone()
        };
        Func {
            sig: FuncSig {
                params: root_pf.params.clone(),
                results: vec![root_pf.result],
            },
            locals: root_pf.locals.clone(),
            body: remapped,
        }
    } else {
        root_func_opt.context("module plan produced no root function")?
    };

    let mut function_reports: Vec<FunctionPlanReport> = Vec::with_capacity(plan.functions.len());
    for (idx, _) in plan.functions.iter().enumerate() {
        if let Some(rep) = reports_by_idx.remove(&idx) {
            function_reports.push(rep);
        }
    }

    let assembled = build_module_with_helpers(
        &plan.export_name,
        &plan.imports,
        plan.memory_pages,
        &helpers,
        root_func,
    );
    validate_module(&assembled).context("planned multi-function module failed validation")?;
    let wasm = lower_module(&assembled).context("lower planned multi-function module to Wasm")?;

    let e2e_passed = verify_cases_wasmtime(
        &assembled,
        &plan.end_to_end_cases,
        &plan.end_to_end_typed_cases,
        fuel,
    )?;
    let e2e_total = plan.end_to_end_cases.len() + plan.end_to_end_typed_cases.len();

    let (component_wasm, component_verified) = if plan.emit_component {
        let slice_refs: Vec<(usize, &str)> = plan
            .slice_params
            .iter()
            .map(|s| (s.index, s.wit_type.as_str()))
            .collect();
        let slice_opt = (!slice_refs.is_empty()).then_some(slice_refs.as_slice());
        let comp = lower_component(&assembled, slice_opt)
            .context("lower planned multi-function module to Component Model")?;
        CompiledComponent::new(&comp).context("Wasmtime verify planned Component Model binary")?;
        (Some(comp), Some(true))
    } else {
        (None, None)
    };

    let total_instrs: usize = assembled
        .helpers
        .iter()
        .map(|h| instr_tree_node_count(&h.body))
        .sum::<usize>()
        + instr_tree_node_count(&assembled.func.body);
    let all_z3_proven =
        !function_reports.is_empty() && function_reports.iter().all(|r| r.z3_proven == Some(true));
    let parallel_waves = levels.len();

    // Ensure `val_type_of_scalar` is kept honest if future typed checks inspect it.
    let _ = val_type_of_scalar;

    Ok(ModulePlanOutcome {
        module: assembled,
        wasm,
        levels: level_names,
        topo_order,
        call_graph,
        function_reports,
        total_instrs,
        parallel_waves,
        e2e_passed,
        e2e_total,
        all_z3_proven,
        component_wasm,
        component_verified,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    fn mk_plan_func(name: &str, io: Option<&str>, deps: Vec<&str>) -> PlannedFunc {
        PlannedFunc {
            name: name.to_string(),
            params: vec![ValType::I32, ValType::I32],
            result: ValType::I32,
            locals: Vec::new(),
            depends_on: deps.into_iter().map(str::to_string).collect(),
            prompt: None,
            io: io.map(str::to_string),
            cases: None,
            typed_cases: None,
            ir: None,
            ref_ir: None,
            effect: SideEffectClass::Pure,
        }
    }

    #[test]
    fn wavefront_levels_group_parallel_leaves_and_reject_cycles() {
        let plan = ModulePlan {
            export_name: "diamond".into(),
            memory_pages: None,
            allow_arena: false,
            imports: Vec::new(),
            functions: vec![
                mk_plan_func("left", Some("1,2->3; 4,5->9; 0,7->7"), vec![]),
                mk_plan_func("right", Some("1,2->2; 3,4->12; 5,6->30"), vec![]),
                mk_plan_func(
                    "combine",
                    Some("1,2->5; 3,4->19; 5,6->41"),
                    vec!["left", "right"],
                ),
            ],
            root: None,
            root_body: None,
            end_to_end_cases: vec![(vec![1, 2], 5), (vec![3, 4], 19), (vec![5, 6], 41)],
            end_to_end_typed_cases: Vec::new(),
            emit_component: false,
            slice_params: Vec::new(),
            component_package: None,
            component_interface: None,
        };
        let (levels, root_idx) = match plan_wavefront_levels(&plan) {
            Ok(v) => v,
            Err(e) => panic!("wavefront failed: {e}"),
        };
        assert_eq!(levels, vec![vec![0, 1], vec![2]]);
        assert_eq!(root_idx, 2);

        let out = match synthesize_module_plan(
            &plan,
            SolverBackend::Auto,
            &[SideEffectClass::Pure],
            50_000,
        ) {
            Ok(o) => o,
            Err(e) => panic!("synthesize_module_plan failed: {e:#}"),
        };
        assert_eq!(out.parallel_waves, 2);
        assert_eq!(out.e2e_passed, 3);
        assert_eq!(out.module.helpers.len(), 2);
        assert_eq!(out.function_reports[2].source, "auto_wired");

        let mut cyc = plan;
        cyc.functions[0].depends_on.push("combine".into());
        assert!(plan_wavefront_levels(&cyc).is_err());
    }

    #[test]
    fn arena_without_memory_pages_fails_closed() {
        let plan = ModulePlan {
            export_name: "bad".into(),
            memory_pages: None,
            allow_arena: true,
            imports: Vec::new(),
            functions: vec![mk_plan_func("f", Some("1,2->3"), vec![])],
            root: None,
            root_body: None,
            end_to_end_cases: Vec::new(),
            end_to_end_typed_cases: Vec::new(),
            emit_component: false,
            slice_params: Vec::new(),
            component_package: None,
            component_interface: None,
        };
        assert!(plan_wavefront_levels(&plan).is_err());
    }
}
