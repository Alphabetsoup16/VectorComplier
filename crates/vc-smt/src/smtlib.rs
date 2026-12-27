//! SMT-LIB2 (`QF_BV` / `QF_UFBV` / `QF_ABV` / `QF_FPBV` / `ALL`) lowering for Program IR v2.
//!
//! Pure integer functions lower into `QF_BV`; modules declaring `imports` emit
//! `QF_UFBV`; linear memory lowers into `(Array (_ BitVec 32) (_ BitVec 8))` (`QF_ABV`);
//! IEEE-754 floats lower into `Float32` / `Float64` (`QF_FPBV` / `ALL`).

use std::collections::BTreeMap;
use std::fmt::Write;

use anyhow::{anyhow, bail, ensure, Context, Result};
use vc_ir::{
    analyze_bounded_block_loop, analyze_bounded_loop, validate_module, Func, ImportDecl, Instr,
    Module, ValType,
};

const MAX_UNROLLED_INSTRS: usize = 16_384;

/// Verified quantifier-free SMT interval summary for a scalar host import.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ImportContract {
    pub module: String,
    pub name: String,
    pub result_range: Option<(i32, i32)>,
}

/// Verified range contracts for pure deterministic built-in `std.*` host symbols.
pub fn default_builtin_import_contracts() -> Vec<ImportContract> {
    vec![
        ImportContract {
            module: "std.bits".into(),
            name: "popcnt".into(),
            result_range: Some((0, 32)),
        },
        ImportContract {
            module: "std.bits".into(),
            name: "clz".into(),
            result_range: Some((0, 32)),
        },
        ImportContract {
            module: "std.bits".into(),
            name: "ctz".into(),
            result_range: Some((0, 32)),
        },
        ImportContract {
            module: "std.math".into(),
            name: "sign".into(),
            result_range: Some((-1, 1)),
        },
        ImportContract {
            module: "std.math".into(),
            name: "isqrt".into(),
            result_range: Some((0, 46_340)),
        },
    ]
}

struct SmtCtx {
    // First observable trap. SMT arithmetic and array access alone are total.
    trap: String,
    memory_bytes: u64,
    bindings: Vec<(String, String)>,
    import_assertions: Vec<String>,
    next_id: usize,
    mem: String,
    uses_fp: bool,
    exact_fp: bool,
    allow_nan_choices: bool,
    nan_choice_count: u32,
    uses_mem: bool,
    abstract_fp_div: bool,
    uses_uf_f32_div: bool,
    uses_uf_f64_div: bool,
    remaining_unroll_budget: usize,
}

impl Default for SmtCtx {
    fn default() -> Self {
        Self {
            trap: "#b000".into(),
            memory_bytes: 0,
            bindings: Vec::new(),
            import_assertions: Vec::new(),
            next_id: 0,
            mem: "mem0".to_string(),
            uses_fp: false,
            exact_fp: false,
            allow_nan_choices: false,
            nan_choice_count: 0,
            uses_mem: false,
            abstract_fp_div: false,
            uses_uf_f32_div: false,
            uses_uf_f64_div: false,
            remaining_unroll_budget: MAX_UNROLLED_INSTRS,
        }
    }
}

impl SmtCtx {
    fn record_trap(&mut self, cond: &str, code: &str) {
        let prior = &self.trap;
        self.trap = self.fresh(format!(
            "(ite (and (= {prior} #b000) {cond}) {code} {prior})"
        ));
    }

    // Failed stores and instructions following a trap have no side effects.
    fn commit_store(&mut self, updated: &str) {
        self.mem = self.fresh(format!(
            "(ite (= {} #b000) {updated} {})",
            self.trap, self.mem
        ));
    }

    fn check_access(&mut self, addr: &str, offset: u32, width: u64) {
        // Wasm adds the immediate offset without wrapping the effective address.
        let end = u64::from(offset) + width;
        if end > self.memory_bytes {
            self.record_trap("true", "#b011");
        } else {
            self.record_trap(
                &format!("(bvugt {addr} (_ bv{} 32))", self.memory_bytes - end),
                "#b011",
            );
        }
    }

    fn fresh(&mut self, expr: String) -> String {
        let name = format!("v{}", self.next_id);
        self.next_id += 1;
        self.bindings.push((name.clone(), expr));
        name
    }

    fn bind_term(&self, leaf: String) -> String {
        if self.bindings.is_empty() {
            return leaf;
        }
        let mut out = String::new();
        for (name, rhs) in &self.bindings {
            let _ = write!(out, "(let (({name} {rhs})) ");
        }
        out.push_str(&leaf);
        for _ in 0..self.bindings.len() {
            out.push(')');
        }
        out
    }
}

fn bv32_hex(v: i32) -> String {
    format!("#x{:08x}", v as u32)
}

fn bv64_hex(v: i64) -> String {
    format!("#x{:016x}", v as u64)
}

fn fp32_lit(v: f32) -> String {
    format!("((_ to_fp 8 24) #x{:08x})", v.to_bits())
}

fn fp64_lit(v: f64) -> String {
    format!("((_ to_fp 11 53) #x{:016x})", v.to_bits())
}

pub(crate) fn smt_sort(ty: ValType, exact_fp: bool) -> &'static str {
    match (ty, exact_fp) {
        (ValType::I32, _) | (ValType::F32, true) => "(_ BitVec 32)",
        (ValType::I64, _) | (ValType::F64, true) => "(_ BitVec 64)",
        (ValType::F32, false) => "Float32",
        (ValType::F64, false) => "Float64",
    }
}

fn smt_zero(ty: ValType, exact_fp: bool) -> &'static str {
    match (ty, exact_fp) {
        (ValType::I32, _) | (ValType::F32, true) => "#x00000000",
        (ValType::I64, _) | (ValType::F64, true) => "#x0000000000000000",
        (ValType::F32, false) => "((_ to_fp 8 24) #x00000000)",
        (ValType::F64, false) => "((_ to_fp 11 53) #x0000000000000000)",
    }
}

fn fp_from_bits(term: &str, wide: bool) -> String {
    let format = if wide { "11 53" } else { "8 24" };
    format!("((_ to_fp {format}) {term})")
}

fn any_instr(body: &[Instr], test: &impl Fn(&Instr) -> bool) -> bool {
    body.iter().any(|instr| {
        test(instr)
            || match instr {
                Instr::Block { body, .. } | Instr::Loop { body, .. } => any_instr(body, test),
                Instr::IfElse {
                    then_body,
                    else_body,
                    ..
                } => any_instr(then_body, test) || any_instr(else_body, test),
                _ => false,
            }
    })
}

fn may_produce_arithmetic_nan(instr: &Instr) -> bool {
    matches!(
        instr,
        Instr::F32Add
            | Instr::F32Sub
            | Instr::F32Mul
            | Instr::F32Div
            | Instr::F32Sqrt
            | Instr::F64Add
            | Instr::F64Sub
            | Instr::F64Mul
            | Instr::F64Div
    )
}

fn any_function(modules: &[&Module], test: &impl Fn(&Instr) -> bool) -> bool {
    modules.iter().any(|module| {
        std::iter::once(&module.func)
            .chain(&module.helpers)
            .any(|f| any_instr(&f.body, test))
    })
}

fn has_float_store(modules: &[&Module]) -> bool {
    any_function(modules, &|instr| {
        matches!(instr, Instr::F32Store { .. } | Instr::F64Store { .. })
    })
}

fn has_explicit_bit_observer(modules: &[&Module]) -> bool {
    modules.iter().any(|module| {
        let bit_observer = |instr: &Instr| match instr {
            Instr::F32Copysign | Instr::I32ReinterpretF32 | Instr::F32ReinterpretI32 => true,
            Instr::F32Const { value } => value.is_nan(),
            Instr::F64Const { value } => value.is_nan(),
            // Unlike float comparisons, an opaque host can distinguish NaN signs and payloads.
            Instr::CallImport { index } => module.imports.get(*index as usize).is_some_and(|imp| {
                imp.sig
                    .params
                    .iter()
                    .chain(&imp.sig.results)
                    .copied()
                    .any(is_fp_type)
            }),
            _ => false,
        };
        std::iter::once(&module.func)
            .chain(&module.helpers)
            .any(|f| any_instr(&f.body, &bit_observer))
    })
}

// SMT's floating-point sort collapses NaN signs and payloads. Keep raw bits
// wherever they can be observed, including stores, and for non-arithmetic code.
pub(crate) fn use_exact_fp(modules: &[&Module]) -> bool {
    has_explicit_bit_observer(modules)
        || has_float_store(modules)
        || !any_function(modules, &may_produce_arithmetic_nan)
}

pub(crate) fn is_fp_type(ty: ValType) -> bool {
    matches!(ty, ValType::F32 | ValType::F64)
}

fn mem_addr(addr: &str, offset: u32) -> String {
    if offset == 0 {
        addr.to_string()
    } else {
        format!("(bvadd {addr} {})", bv32_hex(offset as i32))
    }
}

fn emit_le_load(ctx: &mut SmtCtx, base_addr: &str, width_bytes: u32) -> String {
    let a0 = ctx.fresh(base_addr.to_string());
    let mut expr = format!("(select {} {a0})", ctx.mem);
    for byte_idx in 1..width_bytes {
        let b = format!("(select {} (bvadd {a0} #x{byte_idx:08x}))", ctx.mem);
        expr = format!("(concat {b} {expr})");
    }
    ctx.fresh(expr)
}

fn emit_le_store(ctx: &mut SmtCtx, base_addr: &str, bv_val: &str, width_bytes: u32) {
    let a0 = ctx.fresh(base_addr.to_string());
    for byte_idx in 0..width_bytes {
        let lo = byte_idx * 8;
        let hi = lo + 7;
        let ea = if byte_idx == 0 {
            a0.clone()
        } else {
            format!("(bvadd {a0} #x{byte_idx:08x})")
        };
        let byte_term = format!("((_ extract {hi} {lo}) {bv_val})");
        let next_mem = ctx.fresh(format!("(store {} {ea} {byte_term})", ctx.mem));
        ctx.commit_store(&next_mem);
    }
}

fn emit_le32_load(ctx: &mut SmtCtx, base_addr: &str) -> String {
    emit_le_load(ctx, base_addr, 4)
}

fn emit_le32_store(ctx: &mut SmtCtx, base_addr: &str, bv32_val: &str) {
    emit_le_store(ctx, base_addr, bv32_val, 4);
}

fn emit_le64_load(ctx: &mut SmtCtx, base_addr: &str) -> String {
    emit_le_load(ctx, base_addr, 8)
}

fn emit_le64_store(ctx: &mut SmtCtx, base_addr: &str, bv64_val: &str) {
    emit_le_store(ctx, base_addr, bv64_val, 8);
}

fn sanitize_smt_ident(s: &str) -> String {
    s.chars()
        .map(|c| if c.is_ascii_alphanumeric() { c } else { '_' })
        .collect()
}

pub(crate) fn uf_symbol_name(imp: &ImportDecl) -> String {
    format!(
        "__imp_{}__{}",
        sanitize_smt_ident(&imp.module),
        sanitize_smt_ident(&imp.name)
    )
}

struct SmtEnv<'a> {
    imports: &'a [ImportDecl],
    helpers: &'a [Func],
    uf_names: &'a BTreeMap<(String, String), String>,
}

fn body_contains_branch_outside_loops(body: &[Instr]) -> bool {
    body.iter().any(|ins| match ins {
        Instr::Br { .. } | Instr::BrIf { .. } => true,
        Instr::Block { body, .. } => body_contains_branch_outside_loops(body),
        Instr::IfElse {
            then_body,
            else_body,
            ..
        } => {
            body_contains_branch_outside_loops(then_body)
                || body_contains_branch_outside_loops(else_body)
        }
        _ => false,
    })
}

#[derive(Clone, Debug)]
enum Reach {
    Always,
    Cond(String),
    Unreachable,
}

#[derive(Clone)]
struct BlockExitFrame {
    base_stack_len: usize,
    label_ty: Option<ValType>,
    taken: Option<String>,
    exit_locals: Vec<String>,
    exit_mem: String,
    exit_val: Option<String>,
}

fn reach_and(ctx: &mut SmtCtx, base: &Reach, cond: &str) -> Reach {
    match base {
        Reach::Unreachable => Reach::Unreachable,
        Reach::Always => Reach::Cond(cond.to_string()),
        Reach::Cond(prev) => Reach::Cond(ctx.fresh(format!("(and {prev} {cond})"))),
    }
}

fn reach_or(ctx: &mut SmtCtx, a: &Reach, b: &Reach) -> Reach {
    match (a, b) {
        (Reach::Unreachable, other) | (other, Reach::Unreachable) => other.clone(),
        (Reach::Always, _) | (_, Reach::Always) => Reach::Always,
        (Reach::Cond(ca), Reach::Cond(cb)) => {
            if ca == cb {
                Reach::Cond(ca.clone())
            } else {
                Reach::Cond(ctx.fresh(format!("(or {ca} {cb})")))
            }
        }
    }
}

fn merge_edge_into_frame(
    frame: &mut BlockExitFrame,
    edge_cond: &Reach,
    locals: &[String],
    mem: &str,
    val: Option<&str>,
    ctx: &mut SmtCtx,
) {
    if matches!(edge_cond, Reach::Unreachable) {
        return;
    }
    let Some(prev) = frame.taken.clone() else {
        frame.exit_locals = locals.to_vec();
        frame.exit_mem = mem.to_string();
        frame.exit_val = val.map(str::to_string);
        frame.taken = Some(match edge_cond {
            Reach::Always => "true".to_string(),
            Reach::Cond(c) => c.clone(),
            Reach::Unreachable => unreachable!(),
        });
        return;
    };
    if prev == "true" {
        return;
    }
    let hit = match edge_cond {
        Reach::Always => ctx.fresh(format!("(not {prev})")),
        Reach::Cond(c) => ctx.fresh(format!("(and (not {prev}) {c})")),
        Reach::Unreachable => unreachable!(),
    };
    for (slot, cur) in frame.exit_locals.iter_mut().zip(locals.iter()) {
        if *slot != *cur {
            *slot = ctx.fresh(format!("(ite {hit} {cur} {slot})"));
        }
    }
    if frame.exit_mem != mem {
        frame.exit_mem = ctx.fresh(format!("(ite {hit} {mem} {})", frame.exit_mem));
    }
    if let (Some(prev_v), Some(cur_v)) = (&mut frame.exit_val, val) {
        if *prev_v != cur_v {
            *prev_v = ctx.fresh(format!("(ite {hit} {cur_v} {prev_v})"));
        }
    }
    frame.taken = Some(match edge_cond {
        Reach::Always => "true".to_string(),
        Reach::Cond(c) => ctx.fresh(format!("(or {prev} {c})")),
        Reach::Unreachable => unreachable!(),
    });
}

#[derive(Clone)]
struct BlockPath {
    reach: Reach,
    locals: Vec<String>,
    mem: String,
    val: Option<String>,
}

fn merge_two_paths(
    p_true: BlockPath,
    p_false: BlockPath,
    sel_cond: &str,
    ctx: &mut SmtCtx,
) -> BlockPath {
    let mut locals = Vec::with_capacity(p_true.locals.len());
    for (tl, fl) in p_true.locals.iter().zip(p_false.locals.iter()) {
        if tl == fl {
            locals.push(tl.clone());
        } else {
            locals.push(ctx.fresh(format!("(ite {sel_cond} {tl} {fl})")));
        }
    }
    let mem = if p_true.mem == p_false.mem {
        p_true.mem
    } else {
        ctx.fresh(format!("(ite {sel_cond} {} {})", p_true.mem, p_false.mem))
    };
    let val = match (p_true.val, p_false.val) {
        (Some(tv), Some(fv)) => Some(if tv == fv {
            tv
        } else {
            ctx.fresh(format!("(ite {sel_cond} {tv} {fv})"))
        }),
        (Some(v), None) | (None, Some(v)) => Some(v),
        (None, None) => None,
    };
    let reach = reach_or(ctx, &p_true.reach, &p_false.reach);
    BlockPath {
        reach,
        locals,
        mem,
        val,
    }
}

#[allow(clippy::too_many_arguments)]
fn finalize_frame_paths(
    frame: BlockExitFrame,
    fall: Option<BlockPath>,
    pre_locals: Vec<String>,
    pre_mem: String,
    result_ty: Option<ValType>,
    out_stack: &mut Vec<String>,
    ctx: &mut SmtCtx,
) -> (Reach, Vec<String>, String) {
    let ex_path = frame.taken.map(|tc| {
        let ex_reach = if tc == "true" {
            Reach::Always
        } else {
            Reach::Cond(tc)
        };
        BlockPath {
            reach: ex_reach,
            locals: frame.exit_locals,
            mem: frame.exit_mem,
            val: frame.exit_val,
        }
    });
    let combined = match (ex_path, fall) {
        (None, None) => None,
        (Some(p), None) | (None, Some(p)) => Some(p),
        (Some(ex), Some(fl)) => {
            let tc = match &ex.reach {
                Reach::Always => "true".to_string(),
                Reach::Cond(c) => c.clone(),
                Reach::Unreachable => "false".to_string(),
            };
            Some(merge_two_paths(ex, fl, &tc, ctx))
        }
    };
    out_stack.truncate(frame.base_stack_len);
    if let Some(p) = combined {
        if let Some(vt) = result_ty {
            if let Some(v) = p.val {
                out_stack.push(v);
            } else {
                if !ctx.exact_fp && is_fp_type(vt) {
                    ctx.uses_fp = true;
                }
                out_stack.push(smt_zero(vt, ctx.exact_fp).to_string());
            }
        }
        (p.reach, p.locals, p.mem)
    } else {
        if let Some(vt) = result_ty {
            if !ctx.exact_fp && is_fp_type(vt) {
                ctx.uses_fp = true;
            }
            out_stack.push(smt_zero(vt, ctx.exact_fp).to_string());
        }
        (Reach::Unreachable, pre_locals, pre_mem)
    }
}

#[allow(clippy::too_many_arguments)]
fn lower_block_aware_list(
    instrs: &[Instr],
    env: &SmtEnv<'_>,
    locals: &mut Vec<String>,
    const_locals: &mut BTreeMap<u32, i32>,
    stack: &mut Vec<String>,
    exits: &mut Vec<BlockExitFrame>,
    reach: &mut Reach,
    ctx: &mut SmtCtx,
) -> Result<()> {
    let mut prev_i32_const: Option<i32> = None;
    for instr in instrs {
        if matches!(reach, Reach::Unreachable) {
            break;
        }
        let prior_trap = ctx.trap.clone();
        let prior_reach = reach.clone();
        let next_prev_const = match instr {
            Instr::I32Const { value } => Some(*value),
            _ => None,
        };
        match instr {
            Instr::Br { depth } => {
                let idx = exits
                    .len()
                    .checked_sub(1 + (*depth as usize))
                    .ok_or_else(|| anyhow!("branch depth {depth} out of bounds in SMT lowering"))?;
                let top_val = if exits[idx].label_ty.is_some() {
                    Some(
                        stack
                            .pop()
                            .ok_or_else(|| anyhow!("stack underflow at typed br"))?,
                    )
                } else {
                    None
                };
                ensure!(
                    stack.len() >= exits[idx].base_stack_len,
                    "SMT lowering br underflowed target frame stack"
                );
                let mem_snap = ctx.mem.clone();
                merge_edge_into_frame(
                    &mut exits[idx],
                    reach,
                    locals,
                    &mem_snap,
                    top_val.as_deref(),
                    ctx,
                );
                *reach = Reach::Unreachable;
                break;
            }
            Instr::BrIf { depth } => {
                let cond = stack
                    .pop()
                    .ok_or_else(|| anyhow!("stack underflow at br_if"))?;
                let idx = exits
                    .len()
                    .checked_sub(1 + (*depth as usize))
                    .ok_or_else(|| anyhow!("br_if depth {depth} out of bounds in SMT lowering"))?;
                let top_val = if exits[idx].label_ty.is_some() {
                    Some(
                        stack
                            .last()
                            .cloned()
                            .ok_or_else(|| anyhow!("stack underflow at typed br_if"))?,
                    )
                } else {
                    None
                };
                ensure!(
                    stack.len() >= exits[idx].base_stack_len,
                    "SMT lowering br_if underflowed target frame stack"
                );
                let cond_nz = ctx.fresh(format!("(not (= {cond} #x00000000))"));
                let not_cond_nz = ctx.fresh(format!("(= {cond} #x00000000)"));
                let edge_cond = reach_and(ctx, reach, &cond_nz);
                let mem_snap = ctx.mem.clone();
                merge_edge_into_frame(
                    &mut exits[idx],
                    &edge_cond,
                    locals,
                    &mem_snap,
                    top_val.as_deref(),
                    ctx,
                );
                *reach = reach_and(ctx, reach, &not_cond_nz);
            }
            Instr::Block { result, body } => {
                if let Some(info) = analyze_bounded_block_loop(*result, body, const_locals) {
                    let Instr::Loop { body: lbody, .. } = &body[0] else {
                        bail!("expected inner loop in bounded block");
                    };
                    let slice = &lbody[info.body_range.clone()];
                    let work = info.trip_count.saturating_mul(slice.len());
                    ensure!(
                        work <= ctx.remaining_unroll_budget,
                        "loop unroll budget exceeded ({work} > {})",
                        ctx.remaining_unroll_budget
                    );
                    ctx.remaining_unroll_budget -= work;
                    for _ in 0..info.trip_count {
                        lower_instr_list(slice, env, locals, const_locals, stack, ctx)?;
                    }
                    const_locals.insert(info.induction_local, info.final_value);
                } else {
                    let base_len = stack.len();
                    let pre_locals = locals.clone();
                    let pre_mem = ctx.mem.clone();
                    let mut b_locals = pre_locals.clone();
                    let mut b_consts = const_locals.clone();
                    let mut b_stack = stack.clone();
                    let mut b_reach = reach.clone();
                    exits.push(BlockExitFrame {
                        base_stack_len: base_len,
                        label_ty: *result,
                        taken: None,
                        exit_locals: pre_locals.clone(),
                        exit_mem: pre_mem.clone(),
                        exit_val: None,
                    });
                    lower_block_aware_list(
                        body,
                        env,
                        &mut b_locals,
                        &mut b_consts,
                        &mut b_stack,
                        exits,
                        &mut b_reach,
                        ctx,
                    )?;
                    let Some(frame) = exits.pop() else {
                        bail!("missing BlockExitFrame on block exit");
                    };
                    let fall = if matches!(b_reach, Reach::Unreachable) {
                        None
                    } else {
                        ensure!(
                            b_stack.len() == base_len + usize::from(result.is_some()),
                            "block fallthrough stack length mismatch in SMT lowering"
                        );
                        let fval = result.and_then(|_| b_stack.last().cloned());
                        Some(BlockPath {
                            reach: b_reach,
                            locals: b_locals,
                            mem: ctx.mem.clone(),
                            val: fval,
                        })
                    };
                    let (new_reach, new_locals, new_mem) = finalize_frame_paths(
                        frame,
                        fall,
                        pre_locals.clone(),
                        pre_mem,
                        *result,
                        stack,
                        ctx,
                    );
                    *reach = new_reach;
                    *locals = new_locals;
                    ctx.mem = new_mem;
                    for (idx, (before, after)) in pre_locals.iter().zip(locals.iter()).enumerate() {
                        if before != after {
                            const_locals.remove(&(idx as u32));
                        }
                    }
                }
            }
            Instr::IfElse {
                result,
                then_body,
                else_body,
            } => {
                let cond = stack
                    .pop()
                    .ok_or_else(|| anyhow!("stack underflow at if_else cond"))?;
                let cond_nz = ctx.fresh(format!("(not (= {cond} #x00000000))"));
                let not_cond_nz = ctx.fresh(format!("(= {cond} #x00000000)"));
                let base_len = stack.len();
                let pre_locals = locals.clone();
                let pre_mem = ctx.mem.clone();
                let mut then_reach = reach_and(ctx, reach, &cond_nz);
                let mut else_reach = reach_and(ctx, reach, &not_cond_nz);

                exits.push(BlockExitFrame {
                    base_stack_len: base_len,
                    label_ty: *result,
                    taken: None,
                    exit_locals: pre_locals.clone(),
                    exit_mem: pre_mem.clone(),
                    exit_val: None,
                });

                let mut then_locals = pre_locals.clone();
                let mut then_consts = const_locals.clone();
                let mut then_stack = stack.clone();
                lower_block_aware_list(
                    then_body,
                    env,
                    &mut then_locals,
                    &mut then_consts,
                    &mut then_stack,
                    exits,
                    &mut then_reach,
                    ctx,
                )?;
                let then_mem = ctx.mem.clone();

                ctx.mem.clone_from(&pre_mem);
                let mut else_locals = pre_locals.clone();
                let mut else_consts = const_locals.clone();
                let mut else_stack = stack.clone();
                lower_block_aware_list(
                    else_body,
                    env,
                    &mut else_locals,
                    &mut else_consts,
                    &mut else_stack,
                    exits,
                    &mut else_reach,
                    ctx,
                )?;
                let else_mem = ctx.mem.clone();

                let Some(if_frame) = exits.pop() else {
                    bail!("missing BlockExitFrame on if_else exit");
                };
                let then_fall = if matches!(then_reach, Reach::Unreachable) {
                    None
                } else {
                    ensure!(
                        then_stack.len() == base_len + usize::from(result.is_some()),
                        "if_else then stack mismatch in SMT lowering"
                    );
                    let tv = result.and_then(|_| then_stack.last().cloned());
                    Some(BlockPath {
                        reach: then_reach,
                        locals: then_locals,
                        mem: then_mem,
                        val: tv,
                    })
                };
                let else_fall = if matches!(else_reach, Reach::Unreachable) {
                    None
                } else {
                    ensure!(
                        else_stack.len() == base_len + usize::from(result.is_some()),
                        "if_else else stack mismatch in SMT lowering"
                    );
                    let ev = result.and_then(|_| else_stack.last().cloned());
                    Some(BlockPath {
                        reach: else_reach,
                        locals: else_locals,
                        mem: else_mem,
                        val: ev,
                    })
                };
                let fall = match (then_fall, else_fall) {
                    (None, None) => None,
                    (Some(p), None) | (None, Some(p)) => Some(p),
                    (Some(tp), Some(ep)) => Some(merge_two_paths(tp, ep, &cond_nz, ctx)),
                };
                let (new_reach, new_locals, new_mem) = finalize_frame_paths(
                    if_frame,
                    fall,
                    pre_locals.clone(),
                    pre_mem,
                    *result,
                    stack,
                    ctx,
                );
                *reach = new_reach;
                *locals = new_locals;
                ctx.mem = new_mem;
                for (idx, (before, after)) in pre_locals.iter().zip(locals.iter()).enumerate() {
                    if before != after {
                        const_locals.remove(&(idx as u32));
                    }
                }
            }
            _ => {
                lower_instr_step(
                    instr,
                    env,
                    locals,
                    const_locals,
                    stack,
                    ctx,
                    &mut prev_i32_const,
                )?;
            }
        }
        if ctx.trap != prior_trap {
            if let Reach::Cond(path) = prior_reach {
                ctx.trap = ctx.fresh(format!("(ite {path} {} {prior_trap})", ctx.trap));
            }
        }
        prev_i32_const = next_prev_const;
    }
    Ok(())
}

fn lower_void_block_with_exits(
    body: &[Instr],
    env: &SmtEnv<'_>,
    locals: &mut Vec<String>,
    const_locals: &mut BTreeMap<u32, i32>,
    stack: &mut Vec<String>,
    ctx: &mut SmtCtx,
) -> Result<()> {
    let base_len = stack.len();
    let pre_locals = locals.clone();
    let pre_mem = ctx.mem.clone();
    let mut b_locals = pre_locals.clone();
    let mut b_consts = const_locals.clone();
    let mut b_stack = stack.clone();
    let mut b_reach = Reach::Always;
    let mut exits = vec![BlockExitFrame {
        base_stack_len: base_len,
        label_ty: None,
        taken: None,
        exit_locals: pre_locals.clone(),
        exit_mem: pre_mem.clone(),
        exit_val: None,
    }];
    lower_block_aware_list(
        body,
        env,
        &mut b_locals,
        &mut b_consts,
        &mut b_stack,
        &mut exits,
        &mut b_reach,
        ctx,
    )?;
    let Some(frame) = exits.pop() else {
        bail!("missing BlockExitFrame at void block exit");
    };
    let fall = if matches!(b_reach, Reach::Unreachable) {
        None
    } else {
        ensure!(
            b_stack.len() == base_len,
            "forward-exit block left mismatched stack depth"
        );
        Some(BlockPath {
            reach: b_reach,
            locals: b_locals,
            mem: ctx.mem.clone(),
            val: None,
        })
    };
    let (_new_reach, new_locals, new_mem) =
        finalize_frame_paths(frame, fall, pre_locals.clone(), pre_mem, None, stack, ctx);
    *locals = new_locals;
    ctx.mem = new_mem;
    for (idx, (before, after)) in pre_locals.iter().zip(locals.iter()).enumerate() {
        if before != after {
            const_locals.remove(&(idx as u32));
        }
    }
    Ok(())
}

fn lower_instr_list(
    instrs: &[Instr],
    env: &SmtEnv<'_>,
    locals: &mut Vec<String>,
    const_locals: &mut BTreeMap<u32, i32>,
    stack: &mut Vec<String>,
    ctx: &mut SmtCtx,
) -> Result<()> {
    let mut prev_i32_const: Option<i32> = None;
    for instr in instrs {
        let next_prev_const = match instr {
            Instr::I32Const { value } => Some(*value),
            _ => None,
        };
        if matches!(instr, Instr::Return) {
            break;
        }
        lower_instr_step(
            instr,
            env,
            locals,
            const_locals,
            stack,
            ctx,
            &mut prev_i32_const,
        )?;
        prev_i32_const = next_prev_const;
    }
    Ok(())
}

fn emit_float_arithmetic_bits(
    instr: &Instr,
    stack: &mut Vec<String>,
    ctx: &mut SmtCtx,
) -> Result<()> {
    let (op, opcode, wide) = match instr {
        Instr::F32Add => ("fp.add", 0, false),
        Instr::F64Add => ("fp.add", 0, true),
        Instr::F32Sub => ("fp.sub", 1, false),
        Instr::F64Sub => ("fp.sub", 1, true),
        Instr::F32Mul => ("fp.mul", 2, false),
        Instr::F64Mul => ("fp.mul", 2, true),
        Instr::F32Div => ("fp.div", 3, false),
        Instr::F64Div => ("fp.div", 3, true),
        Instr::F32Sqrt => ("fp.sqrt", 4, false),
        _ => bail!("unsupported float arithmetic instruction: {instr:?}"),
    };
    let operand = stack.pop().context("missing float arithmetic operand")?;
    let (lhs, rhs) = if opcode == 4 {
        (operand, "#x00000000".to_string())
    } else {
        (
            stack.pop().context("missing float arithmetic lhs")?,
            operand,
        )
    };
    let a = fp_from_bits(&lhs, wide);
    let fp = if opcode == 4 {
        ctx.fresh(format!("({op} RNE {a})"))
    } else {
        let b = fp_from_bits(&rhs, wide);
        ctx.fresh(format!("({op} RNE {a} {b})"))
    };
    let (width, nan, mask) = if wide {
        (64, "#x7ff8000000000000", "#x8007ffffffffffff")
    } else {
        (32, "#x7fc00000", "#x803fffff")
    };

    // Each lowered occurrence may make a separate legal NaN choice. Couple
    // corresponding operations only when their opcode and raw operands agree.
    // The abstract query may prove equivalence, but a SAT model can be spurious.
    let occurrence = ctx.nan_choice_count;
    ctx.nan_choice_count += 1;
    ctx.uses_fp = true;
    let selector =
        format!("(__wasm_nan_{width} (_ bv{opcode} 32) (_ bv{occurrence} 32) {lhs} {rhs})");
    stack.push(ctx.fresh(format!(
        "(ite (fp.isNaN {fp}) (bvor {nan} (bvand {mask} {selector})) (fp.to_ieee_bv {fp}))"
    )));
    Ok(())
}

fn lower_instr_step(
    instr: &Instr,
    env: &SmtEnv<'_>,
    locals: &mut Vec<String>,
    const_locals: &mut BTreeMap<u32, i32>,
    stack: &mut Vec<String>,
    ctx: &mut SmtCtx,
    prev_i32_const: &mut Option<i32>,
) -> Result<()> {
    if ctx.exact_fp && may_produce_arithmetic_nan(instr) {
        ensure!(
            ctx.allow_nan_choices,
            "SMT does not model arithmetic NaN payloads in bit-exact floating-point queries"
        );
        return emit_float_arithmetic_bits(instr, stack, ctx);
    }
    match instr {
        Instr::I32DivS
        | Instr::I32DivU
        | Instr::I32RemS
        | Instr::I32RemU
        | Instr::I64DivS
        | Instr::I64DivU
        | Instr::I64RemS
        | Instr::I64RemU => {
            let [.., lhs, rhs] = stack.as_slice() else {
                bail!("missing division operands")
            };
            let bits = if matches!(
                instr,
                Instr::I32DivS | Instr::I32DivU | Instr::I32RemS | Instr::I32RemU
            ) {
                32
            } else {
                64
            };
            ctx.record_trap(&format!("(= {rhs} (_ bv0 {bits}))"), "#b001");
            if matches!(instr, Instr::I32DivS | Instr::I64DivS) {
                let min = 1u64 << (bits - 1);
                ctx.record_trap(
                    &format!("(and (= {lhs} (_ bv{min} {bits})) (= {rhs} (bvnot (_ bv0 {bits}))))"),
                    "#b010",
                );
            }
        }
        _ => {}
    }
    match instr {
        Instr::I32Const { value } => {
            stack.push(bv32_hex(*value));
        }
        Instr::I64Const { value } => {
            stack.push(bv64_hex(*value));
        }
        Instr::F32Const { value } => {
            stack.push(if ctx.exact_fp {
                bv32_hex(value.to_bits() as i32)
            } else {
                ctx.uses_fp = true;
                fp32_lit(*value)
            });
        }
        Instr::F64Const { value } => {
            stack.push(if ctx.exact_fp {
                bv64_hex(value.to_bits() as i64)
            } else {
                ctx.uses_fp = true;
                fp64_lit(*value)
            });
        }
        Instr::LocalGet { index } => {
            let idx = *index as usize;
            let term = locals
                .get(idx)
                .ok_or_else(|| anyhow!("local_get index {idx} out of bounds"))?
                .clone();
            stack.push(term);
        }
        Instr::LocalSet { index } => {
            let idx = *index as usize;
            let val = stack
                .pop()
                .ok_or_else(|| anyhow!("stack underflow at local_set"))?;
            let slot = locals
                .get_mut(idx)
                .ok_or_else(|| anyhow!("local_set index {idx} out of bounds"))?;
            *slot = val;
            if let Some(c) = *prev_i32_const {
                const_locals.insert(*index, c);
            } else {
                const_locals.remove(index);
            }
        }
        Instr::I32Add => emit_bin(stack, ctx, |a, b| format!("(bvadd {a} {b})"))?,
        Instr::I32Sub => emit_bin(stack, ctx, |a, b| format!("(bvsub {a} {b})"))?,
        Instr::I32Mul => emit_bin(stack, ctx, |a, b| format!("(bvmul {a} {b})"))?,
        Instr::I32And => emit_bin(stack, ctx, |a, b| format!("(bvand {a} {b})"))?,
        Instr::I32Or => emit_bin(stack, ctx, |a, b| format!("(bvor {a} {b})"))?,
        Instr::I32Xor => emit_bin(stack, ctx, |a, b| format!("(bvxor {a} {b})"))?,
        Instr::I32Shl => emit_bin(stack, ctx, |a, b| {
            format!("(bvshl {a} (bvand {b} #x0000001f))")
        })?,
        Instr::I32ShrS => emit_bin(stack, ctx, |a, b| {
            format!("(bvashr {a} (bvand {b} #x0000001f))")
        })?,
        Instr::I32ShrU => emit_bin(stack, ctx, |a, b| {
            format!("(bvlshr {a} (bvand {b} #x0000001f))")
        })?,
        Instr::I32DivS => emit_bin(stack, ctx, |a, b| format!("(bvsdiv {a} {b})"))?,
        Instr::I32DivU => emit_bin(stack, ctx, |a, b| format!("(bvudiv {a} {b})"))?,
        Instr::I32RemS => emit_bin(stack, ctx, |a, b| format!("(bvsrem {a} {b})"))?,
        Instr::I32RemU => emit_bin(stack, ctx, |a, b| format!("(bvurem {a} {b})"))?,
        Instr::I32Rotl => emit_bin(stack, ctx, |a, b| {
            format!(
                "(let ((_s (bvand {b} #x0000001f))) (bvor (bvshl {a} _s) (bvlshr {a} (bvand (bvsub #x00000020 _s) #x0000001f))))"
            )
        })?,
        Instr::I32Rotr => emit_bin(stack, ctx, |a, b| {
            format!(
                "(let ((_s (bvand {b} #x0000001f))) (bvor (bvlshr {a} _s) (bvshl {a} (bvand (bvsub #x00000020 _s) #x0000001f))))"
            )
        })?,
        Instr::I32Clz => {
            let a = stack
                .pop()
                .ok_or_else(|| anyhow!("stack underflow at i32_clz"))?;
            let mut expr = String::from("#x00000020");
            for k in 0..32u32 {
                let lz = 31 - k;
                expr = format!("(ite (= ((_ extract {k} {k}) {a}) #b1) #x{lz:08x} {expr})");
            }
            let res = ctx.fresh(expr);
            stack.push(res);
        }
        Instr::I32Ctz => {
            let a = stack
                .pop()
                .ok_or_else(|| anyhow!("stack underflow at i32_ctz"))?;
            let mut expr = String::from("#x00000020");
            for k in (0..32u32).rev() {
                expr = format!("(ite (= ((_ extract {k} {k}) {a}) #b1) #x{k:08x} {expr})");
            }
            let res = ctx.fresh(expr);
            stack.push(res);
        }
        Instr::I32Popcnt => {
            let a = stack
                .pop()
                .ok_or_else(|| anyhow!("stack underflow at i32_popcnt"))?;
            let terms: Vec<String> = (0..32u32)
                .map(|k| format!("((_ zero_extend 31) ((_ extract {k} {k}) {a}))"))
                .collect();
            let res = ctx.fresh(format!("(bvadd {})", terms.join(" ")));
            stack.push(res);
        }
        Instr::I32Eq => emit_bin(stack, ctx, |a, b| {
            format!("(ite (= {a} {b}) #x00000001 #x00000000)")
        })?,
        Instr::I32Ne => emit_bin(stack, ctx, |a, b| {
            format!("(ite (= {a} {b}) #x00000000 #x00000001)")
        })?,
        Instr::I32LtS => emit_bin(stack, ctx, |a, b| {
            format!("(ite (bvslt {a} {b}) #x00000001 #x00000000)")
        })?,
        Instr::I32LtU => emit_bin(stack, ctx, |a, b| {
            format!("(ite (bvult {a} {b}) #x00000001 #x00000000)")
        })?,
        Instr::I32GtS => emit_bin(stack, ctx, |a, b| {
            format!("(ite (bvsgt {a} {b}) #x00000001 #x00000000)")
        })?,
        Instr::I32GtU => emit_bin(stack, ctx, |a, b| {
            format!("(ite (bvugt {a} {b}) #x00000001 #x00000000)")
        })?,
        Instr::I32LeS => emit_bin(stack, ctx, |a, b| {
            format!("(ite (bvsle {a} {b}) #x00000001 #x00000000)")
        })?,
        Instr::I32LeU => emit_bin(stack, ctx, |a, b| {
            format!("(ite (bvule {a} {b}) #x00000001 #x00000000)")
        })?,
        Instr::I32GeS => emit_bin(stack, ctx, |a, b| {
            format!("(ite (bvsge {a} {b}) #x00000001 #x00000000)")
        })?,
        Instr::I32GeU => emit_bin(stack, ctx, |a, b| {
            format!("(ite (bvuge {a} {b}) #x00000001 #x00000000)")
        })?,
        Instr::I32Eqz => {
            let a = stack
                .pop()
                .ok_or_else(|| anyhow!("stack underflow at i32_eqz"))?;
            let res = ctx.fresh(format!("(ite (= {a} #x00000000) #x00000001 #x00000000)"));
            stack.push(res);
        }
        Instr::I64Add => emit_bin(stack, ctx, |a, b| format!("(bvadd {a} {b})"))?,
        Instr::I64Sub => emit_bin(stack, ctx, |a, b| format!("(bvsub {a} {b})"))?,
        Instr::I64Mul => emit_bin(stack, ctx, |a, b| format!("(bvmul {a} {b})"))?,
        Instr::I64DivS => emit_bin(stack, ctx, |a, b| format!("(bvsdiv {a} {b})"))?,
        Instr::I64DivU => emit_bin(stack, ctx, |a, b| format!("(bvudiv {a} {b})"))?,
        Instr::I64RemS => emit_bin(stack, ctx, |a, b| format!("(bvsrem {a} {b})"))?,
        Instr::I64RemU => emit_bin(stack, ctx, |a, b| format!("(bvurem {a} {b})"))?,
        Instr::I64And => emit_bin(stack, ctx, |a, b| format!("(bvand {a} {b})"))?,
        Instr::I64Or => emit_bin(stack, ctx, |a, b| format!("(bvor {a} {b})"))?,
        Instr::I64Xor => emit_bin(stack, ctx, |a, b| format!("(bvxor {a} {b})"))?,
        Instr::I64Shl => emit_bin(stack, ctx, |a, b| {
            format!("(bvshl {a} (bvand {b} #x000000000000003f))")
        })?,
        Instr::I64ShrS => emit_bin(stack, ctx, |a, b| {
            format!("(bvashr {a} (bvand {b} #x000000000000003f))")
        })?,
        Instr::I64ShrU => emit_bin(stack, ctx, |a, b| {
            format!("(bvlshr {a} (bvand {b} #x000000000000003f))")
        })?,
        Instr::I64Eq => emit_bin(stack, ctx, |a, b| {
            format!("(ite (= {a} {b}) #x00000001 #x00000000)")
        })?,
        Instr::I64Ne => emit_bin(stack, ctx, |a, b| {
            format!("(ite (= {a} {b}) #x00000000 #x00000001)")
        })?,
        Instr::I64LtS => emit_bin(stack, ctx, |a, b| {
            format!("(ite (bvslt {a} {b}) #x00000001 #x00000000)")
        })?,
        Instr::I64LtU => emit_bin(stack, ctx, |a, b| {
            format!("(ite (bvult {a} {b}) #x00000001 #x00000000)")
        })?,
        Instr::I64GtS => emit_bin(stack, ctx, |a, b| {
            format!("(ite (bvsgt {a} {b}) #x00000001 #x00000000)")
        })?,
        Instr::I64GtU => emit_bin(stack, ctx, |a, b| {
            format!("(ite (bvugt {a} {b}) #x00000001 #x00000000)")
        })?,
        Instr::I64ExtendI32S => {
            let a = stack
                .pop()
                .ok_or_else(|| anyhow!("stack underflow at i64_extend_i32_s"))?;
            let res = ctx.fresh(format!("((_ sign_extend 32) {a})"));
            stack.push(res);
        }
        Instr::I64ExtendI32U => {
            let a = stack
                .pop()
                .ok_or_else(|| anyhow!("stack underflow at i64_extend_i32_u"))?;
            let res = ctx.fresh(format!("((_ zero_extend 32) {a})"));
            stack.push(res);
        }
        Instr::I32WrapI64 => {
            let a = stack
                .pop()
                .ok_or_else(|| anyhow!("stack underflow at i32_wrap_i64"))?;
            let res = ctx.fresh(format!("((_ extract 31 0) {a})"));
            stack.push(res);
        }
        Instr::F32Add | Instr::F64Add => {
            ctx.uses_fp = true;
            emit_bin(stack, ctx, |a, b| format!("(fp.add RNE {a} {b})"))?;
        }
        Instr::F32Sub | Instr::F64Sub => {
            ctx.uses_fp = true;
            emit_bin(stack, ctx, |a, b| format!("(fp.sub RNE {a} {b})"))?;
        }
        Instr::F32Mul | Instr::F64Mul => {
            ctx.uses_fp = true;
            emit_bin(stack, ctx, |a, b| format!("(fp.mul RNE {a} {b})"))?;
        }
        Instr::F32Div => {
            ctx.uses_fp = true;
            if ctx.abstract_fp_div {
                ctx.uses_uf_f32_div = true;
                emit_bin(stack, ctx, |a, b| format!("(__wasm_f32_div {a} {b})"))?;
            } else {
                emit_bin(stack, ctx, |a, b| format!("(fp.div RNE {a} {b})"))?;
            }
        }
        Instr::F64Div => {
            ctx.uses_fp = true;
            if ctx.abstract_fp_div {
                ctx.uses_uf_f64_div = true;
                emit_bin(stack, ctx, |a, b| format!("(__wasm_f64_div {a} {b})"))?;
            } else {
                emit_bin(stack, ctx, |a, b| format!("(fp.div RNE {a} {b})"))?;
            }
        }
        Instr::F32Neg | Instr::F64Neg | Instr::F32Abs | Instr::F64Abs => {
            let a = stack
                .pop()
                .ok_or_else(|| anyhow!("stack underflow at float sign operation"))?;
            let abs = matches!(instr, Instr::F32Abs | Instr::F64Abs);
            let wide = matches!(instr, Instr::F64Abs | Instr::F64Neg);
            let expr = if ctx.exact_fp {
                let (op, mask) = match (abs, wide) {
                    (true, false) => ("bvand", "#x7fffffff"),
                    (true, true) => ("bvand", "#x7fffffffffffffff"),
                    (false, false) => ("bvxor", "#x80000000"),
                    (false, true) => ("bvxor", "#x8000000000000000"),
                };
                format!("({op} {a} {mask})")
            } else {
                ctx.uses_fp = true;
                let op = if abs { "fp.abs" } else { "fp.neg" };
                format!("({op} {a})")
            };
            stack.push(ctx.fresh(expr));
        }
        Instr::F32Sqrt => {
            ctx.uses_fp = true;
            let a = stack
                .pop()
                .ok_or_else(|| anyhow!("stack underflow at f32_sqrt"))?;
            let res = ctx.fresh(format!("(fp.sqrt RNE {a})"));
            stack.push(res);
        }
        Instr::F32Copysign => {
            ensure!(
                ctx.exact_fp,
                "SMT copysign requires bit-exact floating-point terms"
            );
            emit_bin(stack, ctx, |a, b| {
                format!("(bvor (bvand {a} #x7fffffff) (bvand {b} #x80000000))")
            })?;
        }
        Instr::I32ReinterpretF32 | Instr::F32ReinterpretI32 => {
            ensure!(
                ctx.exact_fp,
                "SMT reinterpretation requires bit-exact floating-point terms"
            );
            // The same bitvector represents both types, including every NaN payload.
        }
        Instr::F32Eq
        | Instr::F32Gt
        | Instr::F64Gt
        | Instr::F32Lt
        | Instr::F64Lt
        | Instr::F32Le
        | Instr::F32Ge => {
            ctx.uses_fp = true;
            let exact = ctx.exact_fp;
            let wide = matches!(instr, Instr::F64Gt | Instr::F64Lt);
            let op = match instr {
                Instr::F32Eq => "fp.eq",
                Instr::F32Gt | Instr::F64Gt => "fp.gt",
                Instr::F32Lt | Instr::F64Lt => "fp.lt",
                Instr::F32Le => "fp.leq",
                _ => "fp.geq",
            };
            emit_bin(stack, ctx, |a, b| {
                let (a, b) = if exact {
                    (fp_from_bits(a, wide), fp_from_bits(b, wide))
                } else {
                    (a.to_string(), b.to_string())
                };
                format!("(ite ({op} {a} {b}) #x00000001 #x00000000)")
            })?;
        }
        Instr::F32ConvertI32S => {
            ctx.uses_fp = true;
            let a = stack
                .pop()
                .ok_or_else(|| anyhow!("stack underflow at f32_convert_i32_s"))?;
            let fp = format!("((_ to_fp 8 24) RNE {a})");
            let expr = if ctx.exact_fp {
                format!("(fp.to_ieee_bv {fp})")
            } else {
                fp
            };
            stack.push(ctx.fresh(expr));
        }
        Instr::I32TruncF32S => {
            ctx.uses_fp = true;
            let a = stack
                .pop()
                .ok_or_else(|| anyhow!("stack underflow at i32_trunc_f32_s"))?;
            let a = if ctx.exact_fp {
                fp_from_bits(&a, false)
            } else {
                a
            };
            ctx.record_trap(
                &format!(
                    "(not (and (fp.geq {a} {}) (fp.lt {a} {})))",
                    fp32_lit(-2_147_483_648.0),
                    fp32_lit(2_147_483_648.0)
                ),
                "#b100",
            );
            let res = ctx.fresh(format!("((_ fp.to_sbv 32) RTZ {a})"));
            stack.push(res);
        }
        Instr::I32Load8U { offset } => {
            ctx.uses_mem = true;
            let addr = stack
                .pop()
                .ok_or_else(|| anyhow!("stack underflow at i32_load8_u"))?;
            ctx.check_access(&addr, *offset, 1);
            let ea = mem_addr(&addr, *offset);
            let res = ctx.fresh(format!("((_ zero_extend 24) (select {} {ea}))", ctx.mem));
            stack.push(res);
        }
        Instr::I32Store8 { offset } => {
            ctx.uses_mem = true;
            let val = stack
                .pop()
                .ok_or_else(|| anyhow!("stack underflow at i32_store8 val"))?;
            let addr = stack
                .pop()
                .ok_or_else(|| anyhow!("stack underflow at i32_store8 addr"))?;
            ctx.check_access(&addr, *offset, 1);
            let ea = mem_addr(&addr, *offset);
            let next_mem = ctx.fresh(format!("(store {} {ea} ((_ extract 7 0) {val}))", ctx.mem));
            ctx.commit_store(&next_mem);
        }
        Instr::I32Load { offset } => {
            ctx.uses_mem = true;
            let addr = stack
                .pop()
                .ok_or_else(|| anyhow!("stack underflow at i32_load"))?;
            ctx.check_access(&addr, *offset, 4);
            let ea = mem_addr(&addr, *offset);
            let res = emit_le32_load(ctx, &ea);
            stack.push(res);
        }
        Instr::I32Store { offset } => {
            ctx.uses_mem = true;
            let val = stack
                .pop()
                .ok_or_else(|| anyhow!("stack underflow at i32_store val"))?;
            let addr = stack
                .pop()
                .ok_or_else(|| anyhow!("stack underflow at i32_store addr"))?;
            ctx.check_access(&addr, *offset, 4);
            let ea = mem_addr(&addr, *offset);
            emit_le32_store(ctx, &ea, &val);
        }
        Instr::F32Load { offset } => {
            ctx.uses_mem = true;
            ctx.uses_fp |= !ctx.exact_fp;
            let addr = stack
                .pop()
                .ok_or_else(|| anyhow!("stack underflow at f32_load"))?;
            ctx.check_access(&addr, *offset, 4);
            let ea = mem_addr(&addr, *offset);
            let bv = emit_le32_load(ctx, &ea);
            let res = if ctx.exact_fp {
                bv
            } else {
                ctx.fresh(fp_from_bits(&bv, false))
            };
            stack.push(res);
        }
        Instr::F32Store { offset } => {
            ctx.uses_mem = true;
            ctx.uses_fp |= !ctx.exact_fp;
            let val = stack
                .pop()
                .ok_or_else(|| anyhow!("stack underflow at f32_store val"))?;
            let addr = stack
                .pop()
                .ok_or_else(|| anyhow!("stack underflow at f32_store addr"))?;
            let bv = if ctx.exact_fp {
                val
            } else {
                ctx.fresh(format!("(fp.to_ieee_bv {val})"))
            };
            ctx.check_access(&addr, *offset, 4);
            let ea = mem_addr(&addr, *offset);
            emit_le32_store(ctx, &ea, &bv);
        }
        Instr::I64Load { offset } => {
            ctx.uses_mem = true;
            let addr = stack
                .pop()
                .ok_or_else(|| anyhow!("stack underflow at i64_load"))?;
            ctx.check_access(&addr, *offset, 8);
            let ea = mem_addr(&addr, *offset);
            let res = emit_le64_load(ctx, &ea);
            stack.push(res);
        }
        Instr::I64Store { offset } => {
            ctx.uses_mem = true;
            let val = stack
                .pop()
                .ok_or_else(|| anyhow!("stack underflow at i64_store val"))?;
            let addr = stack
                .pop()
                .ok_or_else(|| anyhow!("stack underflow at i64_store addr"))?;
            ctx.check_access(&addr, *offset, 8);
            let ea = mem_addr(&addr, *offset);
            emit_le64_store(ctx, &ea, &val);
        }
        Instr::F64Load { offset } => {
            ctx.uses_mem = true;
            ctx.uses_fp |= !ctx.exact_fp;
            let addr = stack
                .pop()
                .ok_or_else(|| anyhow!("stack underflow at f64_load"))?;
            ctx.check_access(&addr, *offset, 8);
            let ea = mem_addr(&addr, *offset);
            let bv = emit_le64_load(ctx, &ea);
            let res = if ctx.exact_fp {
                bv
            } else {
                ctx.fresh(fp_from_bits(&bv, true))
            };
            stack.push(res);
        }
        Instr::F64Store { offset } => {
            ctx.uses_mem = true;
            ctx.uses_fp |= !ctx.exact_fp;
            let val = stack
                .pop()
                .ok_or_else(|| anyhow!("stack underflow at f64_store val"))?;
            let addr = stack
                .pop()
                .ok_or_else(|| anyhow!("stack underflow at f64_store addr"))?;
            let bv = if ctx.exact_fp {
                val
            } else {
                ctx.fresh(format!("(fp.to_ieee_bv {val})"))
            };
            ctx.check_access(&addr, *offset, 8);
            let ea = mem_addr(&addr, *offset);
            emit_le64_store(ctx, &ea, &bv);
        }
        Instr::Select => {
            let cond = stack
                .pop()
                .ok_or_else(|| anyhow!("stack underflow at select cond"))?;
            let v2 = stack
                .pop()
                .ok_or_else(|| anyhow!("stack underflow at select v2"))?;
            let v1 = stack
                .pop()
                .ok_or_else(|| anyhow!("stack underflow at select v1"))?;
            let res = ctx.fresh(format!("(ite (not (= {cond} #x00000000)) {v1} {v2})"));
            stack.push(res);
        }
        Instr::Drop => {
            stack
                .pop()
                .ok_or_else(|| anyhow!("stack underflow at drop"))?;
        }
        Instr::Block { result, body } => {
            if let Some(info) = analyze_bounded_block_loop(*result, body, const_locals) {
                let Instr::Loop { body: lbody, .. } = &body[0] else {
                    bail!("expected inner loop in bounded block");
                };
                let slice = &lbody[info.body_range.clone()];
                let work = info.trip_count.saturating_mul(slice.len());
                ensure!(
                    work <= ctx.remaining_unroll_budget,
                    "loop unroll budget exceeded ({work} > {})",
                    ctx.remaining_unroll_budget
                );
                ctx.remaining_unroll_budget -= work;
                for _ in 0..info.trip_count {
                    lower_instr_list(slice, env, locals, const_locals, stack, ctx)?;
                }
                const_locals.insert(info.induction_local, info.final_value);
            } else if result.is_none() && body_contains_branch_outside_loops(body) {
                lower_void_block_with_exits(body, env, locals, const_locals, stack, ctx)?;
            } else {
                lower_instr_list(body, env, locals, const_locals, stack, ctx)?;
            }
        }
        Instr::Loop { result, body } => {
            let info = analyze_bounded_loop(*result, body, const_locals).ok_or_else(|| {
                anyhow!("unbounded or non-canonical loop is unsupported in SMT lowering")
            })?;
            let slice = &body[info.body_range.clone()];
            let work = info.trip_count.saturating_mul(slice.len());
            ensure!(
                work <= ctx.remaining_unroll_budget,
                "loop unroll budget exceeded ({work} > {})",
                ctx.remaining_unroll_budget
            );
            ctx.remaining_unroll_budget -= work;
            for _ in 0..info.trip_count {
                lower_instr_list(slice, env, locals, const_locals, stack, ctx)?;
            }
            const_locals.insert(info.induction_local, info.final_value);
        }
        Instr::IfElse {
            then_body,
            else_body,
            ..
        } => {
            let cond = stack
                .pop()
                .ok_or_else(|| anyhow!("stack underflow at if_else cond"))?;
            let cond_nz = ctx.fresh(format!("(not (= {cond} #x00000000))"));
            let pre_mem = ctx.mem.clone();
            let pre_locals = locals.clone();
            let mut then_locals = locals.clone();
            let mut then_consts = const_locals.clone();
            let mut then_stack = stack.clone();
            let pre_trap = ctx.trap.clone();
            lower_instr_list(
                then_body,
                env,
                &mut then_locals,
                &mut then_consts,
                &mut then_stack,
                ctx,
            )?;
            let then_mem = ctx.mem.clone();
            let then_trap = std::mem::replace(&mut ctx.trap, pre_trap);

            ctx.mem = pre_mem;
            let mut else_locals = locals.clone();
            let mut else_consts = const_locals.clone();
            let mut else_stack = stack.clone();
            lower_instr_list(
                else_body,
                env,
                &mut else_locals,
                &mut else_consts,
                &mut else_stack,
                ctx,
            )?;
            let else_mem = ctx.mem.clone();
            if then_trap != ctx.trap {
                ctx.trap = ctx.fresh(format!("(ite {cond_nz} {then_trap} {})", ctx.trap));
            }
            if then_mem == else_mem {
                ctx.mem = then_mem;
            } else {
                ctx.mem = ctx.fresh(format!("(ite {cond_nz} {then_mem} {else_mem})"));
            }

            ensure!(
                then_stack.len() == else_stack.len(),
                "if_else stack mismatch during SMT lowering"
            );
            let mut merged_stack = Vec::with_capacity(then_stack.len());
            for (t, e) in then_stack.iter().zip(else_stack.iter()) {
                if t == e {
                    merged_stack.push(t.clone());
                } else {
                    merged_stack.push(ctx.fresh(format!("(ite {cond_nz} {t} {e})")));
                }
            }
            *stack = merged_stack;

            for (i, slot) in locals.iter_mut().enumerate() {
                let t = &then_locals[i];
                let e = &else_locals[i];
                if *t != pre_locals[i] || *e != pre_locals[i] {
                    const_locals.remove(&(i as u32));
                }
                if t == e {
                    slot.clone_from(t);
                } else {
                    *slot = ctx.fresh(format!("(ite {cond_nz} {t} {e})"));
                }
            }
        }
        Instr::CallImport { index } => {
            let imp = env
                .imports
                .get(*index as usize)
                .ok_or_else(|| anyhow!("call_import index {index} out of bounds"))?;
            let sym = env
                .uf_names
                .get(&(imp.module.clone(), imp.name.clone()))
                .ok_or_else(|| anyhow!("missing UF symbol for `{}::{}`", imp.module, imp.name))?;
            let mut args = Vec::with_capacity(imp.sig.params.len());
            for _ in 0..imp.sig.params.len() {
                args.push(
                    stack
                        .pop()
                        .ok_or_else(|| anyhow!("stack underflow at call_import"))?,
                );
            }
            args.reverse();
            let app = if args.is_empty() {
                sym.clone()
            } else {
                format!("({sym} {})", args.join(" "))
            };
            let res = ctx.fresh(app);
            if imp.sig.results == [ValType::I32] {
                if let Some((lo, hi)) = default_builtin_import_contracts()
                    .iter()
                    .find(|c| c.module == imp.module && c.name == imp.name)
                    .and_then(|c| c.result_range)
                {
                    let pred = ctx.bind_term(format!(
                        "(and (bvsge {res} {}) (bvsle {res} {}))",
                        bv32_hex(lo),
                        bv32_hex(hi)
                    ));
                    ctx.import_assertions.push(pred);
                }
            }
            stack.push(res);
        }
        Instr::CallLocal { index } => {
            let h = env
                .helpers
                .get(*index as usize)
                .ok_or_else(|| anyhow!("call_local index {index} out of bounds"))?;
            let np = h.sig.params.len();
            let mut h_locals = Vec::with_capacity(np + h.locals.len());
            let mut h_args = Vec::with_capacity(np);
            for _ in 0..np {
                h_args.push(
                    stack
                        .pop()
                        .ok_or_else(|| anyhow!("stack underflow at call_local"))?,
                );
            }
            h_args.reverse();
            h_locals.extend(h_args);
            let mut h_const_locals = BTreeMap::new();
            for (li, &lt) in h.locals.iter().enumerate() {
                if !ctx.exact_fp && is_fp_type(lt) {
                    ctx.uses_fp = true;
                }
                if lt == ValType::I32 {
                    h_const_locals.insert((np + li) as u32, 0);
                }
                h_locals.push(smt_zero(lt, ctx.exact_fp).to_string());
            }
            let mut h_stack = Vec::new();
            let sub_env = SmtEnv {
                imports: env.imports,
                helpers: &env.helpers[..*index as usize],
                uf_names: env.uf_names,
            };
            lower_instr_list(
                &h.body,
                &sub_env,
                &mut h_locals,
                &mut h_const_locals,
                &mut h_stack,
                ctx,
            )?;
            ensure!(
                h_stack.len() == 1,
                "expected call_local result stack depth 1 in SMT lowering"
            );
            let top = h_stack
                .pop()
                .ok_or_else(|| anyhow!("stack underflow popping call_local result"))?;
            stack.push(top);
        }
        Instr::Return => {}
        other => bail!("unsupported instruction in SMT lowering: {other:?}"),
    }
    Ok(())
}

fn emit_bin(
    stack: &mut Vec<String>,
    ctx: &mut SmtCtx,
    build: impl FnOnce(&str, &str) -> String,
) -> Result<()> {
    let b = stack
        .pop()
        .ok_or_else(|| anyhow!("stack underflow popping rhs"))?;
    let a = stack
        .pop()
        .ok_or_else(|| anyhow!("stack underflow popping lhs"))?;
    let term = ctx.fresh(build(&a, &b));
    stack.push(term);
    Ok(())
}

pub(crate) struct LoweredSmt {
    pub(crate) trap: String,
    pub(crate) ret_term: String,
    pub(crate) mem_term: String,
    pub(crate) import_assertions: Vec<String>,
    pub(crate) uses_fp: bool,
    pub(crate) uses_mem: bool,
    pub(crate) uses_uf_f32_div: bool,
    pub(crate) uses_uf_f64_div: bool,
    uses_nan_choices: bool,
}

pub(crate) fn module_to_smt_terms_with_ufs(
    module: &Module,
    uf_names: &BTreeMap<(String, String), String>,
    abstract_fp_div: bool,
    exact_fp: bool,
    allow_nan_choices: bool,
) -> Result<LoweredSmt> {
    validate_module(module)?;
    ensure!(
        module.func.sig.results.len() == 1,
        "SMT lowering requires single result"
    );

    let n_params = module.func.sig.params.len();
    let mut locals: Vec<String> = (0..n_params).map(|i| format!("p{i}")).collect();
    let mut ctx = SmtCtx {
        abstract_fp_div,
        exact_fp,
        allow_nan_choices,
        memory_bytes: u64::from(module.memory_pages.unwrap_or(0)) * 65536,
        ..SmtCtx::default()
    };
    for &p in &module.func.sig.params {
        if !exact_fp && is_fp_type(p) {
            ctx.uses_fp = true;
        }
    }
    if !exact_fp && is_fp_type(module.func.sig.results[0]) {
        ctx.uses_fp = true;
    }
    let mut const_locals = BTreeMap::new();
    for (li, &lt) in module.func.locals.iter().enumerate() {
        if !ctx.exact_fp && is_fp_type(lt) {
            ctx.uses_fp = true;
        }
        if lt == ValType::I32 {
            const_locals.insert((n_params + li) as u32, 0);
        }
        locals.push(smt_zero(lt, ctx.exact_fp).to_string());
    }

    let mut stack = Vec::new();
    let env = SmtEnv {
        imports: &module.imports,
        helpers: &module.helpers,
        uf_names,
    };
    lower_instr_list(
        &module.func.body,
        &env,
        &mut locals,
        &mut const_locals,
        &mut stack,
        &mut ctx,
    )?;
    ensure!(
        stack.len() == 1,
        "expected final stack depth 1 in SMT lowering, got {}",
        stack.len()
    );
    Ok(LoweredSmt {
        trap: if ctx.trap == "#b000" {
            ctx.trap.clone()
        } else {
            ctx.bind_term(ctx.trap.clone())
        },
        ret_term: ctx.bind_term(stack[0].clone()),
        mem_term: ctx.bind_term(ctx.mem.clone()),
        import_assertions: ctx.import_assertions,
        uses_fp: ctx.uses_fp,
        uses_mem: ctx.uses_mem,
        uses_uf_f32_div: ctx.uses_uf_f32_div,
        uses_uf_f64_div: ctx.uses_uf_f64_div,
        uses_nan_choices: ctx.nan_choice_count != 0,
    })
}

/// Lower a single validated scalar [`Module`] to an SMT-LIB2 term over `p0..p{k-1}`.
pub fn module_to_bv32_term(module: &Module) -> Result<String> {
    let mut uf_names = BTreeMap::new();
    for imp in &module.imports {
        uf_names
            .entry((imp.module.clone(), imp.name.clone()))
            .or_insert_with(|| uf_symbol_name(imp));
    }
    Ok(
        module_to_smt_terms_with_ufs(module, &uf_names, false, use_exact_fp(&[module]), false)?
            .ret_term,
    )
}

/// Build an SMT-LIB2 (`QF_BV`, `QF_UFBV`, `QF_ABV`, `QF_FPBV`, or `ALL`) equivalence query.
pub fn equivalence_query_smtlib(spec: &Module, cand: &Module) -> Result<String> {
    equivalence_query_smtlib_with_options(spec, cand, false)
}

/// Build an SMT-LIB2 equivalence query, optionally abstracting `fp.div` via uninterpreted functions
/// for sound fast congruence proving.
pub fn equivalence_query_smtlib_with_options(
    spec: &Module,
    cand: &Module,
    abstract_fp_div: bool,
) -> Result<String> {
    query_with_logic(spec, cand, abstract_fp_div).map(|(smt, _)| smt)
}

pub(crate) fn query_with_logic(
    spec: &Module,
    cand: &Module,
    abstract_fp_div: bool,
) -> Result<(String, &'static str)> {
    validate_module(spec)?;
    validate_module(cand)?;
    if spec.func.sig != cand.func.sig {
        bail!(
            "signature mismatch: spec={:?}, candidate={:?}",
            spec.func.sig,
            cand.func.sig
        );
    }

    let modules = [spec, cand];
    let exact_fp = use_exact_fp(&modules);
    let allow_nan_choices = has_float_store(&modules) && !has_explicit_bit_observer(&modules);

    // Collect deduplicated imports across both modules and verify signature agreement.
    let mut uf_decls: BTreeMap<(String, String), (String, Vec<ValType>, ValType)> = BTreeMap::new();
    let mut uf_names: BTreeMap<(String, String), String> = BTreeMap::new();
    let mut collision_check: BTreeMap<String, (String, String)> = BTreeMap::new();
    let mut import_uses_fp = false;

    for imp in spec.imports.iter().chain(cand.imports.iter()) {
        for &p in &imp.sig.params {
            if !exact_fp && is_fp_type(p) {
                import_uses_fp = true;
            }
        }
        ensure!(
            imp.sig.results.len() == 1,
            "SMT import must return 1 scalar"
        );
        let ret_ty = imp.sig.results[0];
        if !exact_fp && is_fp_type(ret_ty) {
            import_uses_fp = true;
        }
        let key = (imp.module.clone(), imp.name.clone());
        if let Some((_, existing_params, existing_ret)) = uf_decls.get(&key) {
            ensure!(
                *existing_params == imp.sig.params && *existing_ret == ret_ty,
                "import `{}::{}` signature mismatch between spec and candidate",
                imp.module,
                imp.name
            );
            continue;
        }
        let mut sym = uf_symbol_name(imp);
        if let Some(prev) = collision_check.get(&sym) {
            if *prev != key {
                sym = format!("{sym}_{}", uf_decls.len());
            }
        }
        collision_check.insert(sym.clone(), key.clone());
        uf_decls.insert(key.clone(), (sym.clone(), imp.sig.params.clone(), ret_ty));
        uf_names.insert(key, sym);
    }

    let n_params = spec.func.sig.params.len();
    let ret_ty = spec.func.sig.results[0];
    let ret_sort = smt_sort(ret_ty, exact_fp);
    let spec_smt = module_to_smt_terms_with_ufs(
        spec,
        &uf_names,
        abstract_fp_div,
        exact_fp,
        allow_nan_choices,
    )?;
    let cand_smt = module_to_smt_terms_with_ufs(
        cand,
        &uf_names,
        abstract_fp_div,
        exact_fp,
        allow_nan_choices,
    )?;
    let uses_fp = import_uses_fp || spec_smt.uses_fp || cand_smt.uses_fp;
    let uses_mem = spec_smt.uses_mem || cand_smt.uses_mem;
    let uses_uf_div = spec_smt.uses_uf_f32_div
        || cand_smt.uses_uf_f32_div
        || spec_smt.uses_uf_f64_div
        || cand_smt.uses_uf_f64_div;

    let uses_nan_choices = spec_smt.uses_nan_choices || cand_smt.uses_nan_choices;
    let logic = match (
        uses_fp,
        uses_mem,
        uf_decls.is_empty() && !uses_uf_div && !uses_nan_choices,
    ) {
        (false, false, true) => "QF_BV",
        (false, false, false) => "QF_UFBV",
        (false, true, true) => "QF_ABV",
        (false, true, false) => "QF_AUFBV",
        (true, false, true) => "QF_FPBV",
        _ => "ALL",
    };

    let mut smt = String::new();
    let _ = writeln!(smt, "(set-logic {logic})");
    for (sym, params, imp_ret) in uf_decls.values() {
        let arg_sorts = params
            .iter()
            .map(|t| smt_sort(*t, exact_fp))
            .collect::<Vec<_>>()
            .join(" ");
        let rs = smt_sort(*imp_ret, exact_fp);
        let _ = writeln!(smt, "(declare-fun {sym} ({arg_sorts}) {rs})");
    }
    if spec_smt.uses_uf_f32_div || cand_smt.uses_uf_f32_div {
        smt.push_str("(declare-fun __wasm_f32_div (Float32 Float32) Float32)\n");
    }
    if spec_smt.uses_uf_f64_div || cand_smt.uses_uf_f64_div {
        smt.push_str("(declare-fun __wasm_f64_div (Float64 Float64) Float64)\n");
    }
    if uses_nan_choices {
        smt.push_str("; Arithmetic NaN encodings are abstract. SAT alone is inconclusive.\n");
        for width in [32, 64] {
            let _ = writeln!(smt, "(declare-fun __wasm_nan_{width} ((_ BitVec 32) (_ BitVec 32) (_ BitVec {width}) (_ BitVec {width})) (_ BitVec {width}))");
        }
    }
    if uses_mem {
        smt.push_str("(declare-const mem0 (Array (_ BitVec 32) (_ BitVec 8)))\n");
    }
    for (i, &pt) in spec.func.sig.params.iter().enumerate() {
        let ps = smt_sort(pt, exact_fp);
        let _ = writeln!(smt, "(declare-const p{i} {ps})");
    }

    let check_traps = spec_smt.trap != "#b000" || cand_smt.trap != "#b000";
    if check_traps {
        let _ = writeln!(
            smt,
            "(define-fun __spec_trap () (_ BitVec 3) {})",
            spec_smt.trap
        );
        let _ = writeln!(
            smt,
            "(define-fun __cand_trap () (_ BitVec 3) {})",
            cand_smt.trap
        );
    }
    let eq_ret = |a: &str, b: &str| {
        let equal = if !exact_fp && is_fp_type(ret_ty) {
            format!("(or (and (fp.isNaN {a}) (fp.isNaN {b})) (= {a} {b}))")
        } else {
            format!("(= {a} {b})")
        };
        if check_traps {
            format!("(and (= __spec_trap __cand_trap) (or (distinct __spec_trap #b000) {equal}))")
        } else {
            equal
        }
    };

    let mut seen_preds = std::collections::BTreeSet::new();
    for pred in spec_smt
        .import_assertions
        .iter()
        .chain(cand_smt.import_assertions.iter())
    {
        if seen_preds.insert(pred.as_str()) {
            let _ = writeln!(smt, "(assert {pred})");
        }
    }

    if uses_mem {
        let _ = writeln!(
            smt,
            "(define-fun __spec_ret () {ret_sort} {})",
            spec_smt.ret_term
        );
        let _ = writeln!(
            smt,
            "(define-fun __cand_ret () {ret_sort} {})",
            cand_smt.ret_term
        );
        let _ = writeln!(
            smt,
            "(define-fun __spec_mem () (Array (_ BitVec 32) (_ BitVec 8)) {})",
            spec_smt.mem_term
        );
        let _ = writeln!(
            smt,
            "(define-fun __cand_mem () (Array (_ BitVec 32) (_ BitVec 8)) {})",
            cand_smt.mem_term
        );
        let ret_cmp = eq_ret("__spec_ret", "__cand_ret");
        let _ = writeln!(
            smt,
            "(assert (not (and {ret_cmp} (= __spec_mem __cand_mem))))"
        );
        smt.push_str("(check-sat)\n");
        if n_params > 0 {
            let params_call: String = (0..n_params)
                .map(|i| format!("p{i}"))
                .collect::<Vec<_>>()
                .join(" ");
            let _ = writeln!(smt, "(get-value ({params_call}))");
        }
    } else if n_params == 0 {
        let _ = writeln!(
            smt,
            "(define-fun __spec () {ret_sort} {})",
            spec_smt.ret_term
        );
        let _ = writeln!(
            smt,
            "(define-fun __cand () {ret_sort} {})",
            cand_smt.ret_term
        );
        let ret_cmp = eq_ret("__spec", "__cand");
        let _ = writeln!(smt, "(assert (not {ret_cmp}))");
        smt.push_str("(check-sat)\n");
    } else {
        let params_sig: String = spec
            .func
            .sig
            .params
            .iter()
            .enumerate()
            .map(|(i, t)| format!("(p{i} {})", smt_sort(*t, exact_fp)))
            .collect::<Vec<_>>()
            .join(" ");
        let params_call: String = (0..n_params)
            .map(|i| format!("p{i}"))
            .collect::<Vec<_>>()
            .join(" ");
        let _ = writeln!(
            smt,
            "(define-fun __spec ({params_sig}) {ret_sort} {})",
            spec_smt.ret_term
        );
        let _ = writeln!(
            smt,
            "(define-fun __cand ({params_sig}) {ret_sort} {})",
            cand_smt.ret_term
        );
        let ret_cmp = eq_ret(
            &format!("(__spec {params_call})"),
            &format!("(__cand {params_call})"),
        );
        let _ = writeln!(smt, "(assert (not {ret_cmp}))");
        smt.push_str("(check-sat)\n");
        let _ = writeln!(smt, "(get-value ({params_call}))");
    }
    Ok((smt, logic))
}

#[cfg(test)]
mod tests {
    use crate::{check_equivalence, SolverBackend};
    use vc_ir::{Func, FuncSig, Instr, Module, ValType, PROGRAM_IR_VERSION};

    fn make_mod(body: Vec<Instr>) -> Module {
        Module {
            program_ir_version: PROGRAM_IR_VERSION,
            export_name: "run".to_string(),
            imports: vec![],
            memory_pages: None,
            helpers: vec![],
            func: Func {
                sig: FuncSig {
                    params: vec![ValType::I32, ValType::I32],
                    results: vec![ValType::I32],
                },
                locals: vec![],
                body,
            },
        }
    }

    #[test]
    fn forward_exit_block_smt_proves_equiv_and_rejects_one_off() {
        let block_mod = make_mod(vec![
            Instr::Block {
                result: None,
                body: vec![
                    Instr::LocalGet { index: 1 },
                    Instr::I32Eqz,
                    Instr::BrIf { depth: 0 },
                    Instr::LocalGet { index: 0 },
                    Instr::I32Const { value: 1 },
                    Instr::I32Add,
                    Instr::LocalSet { index: 0 },
                    Instr::LocalGet { index: 1 },
                    Instr::I32Const { value: 1 },
                    Instr::I32Eq,
                    Instr::BrIf { depth: 0 },
                    Instr::LocalGet { index: 0 },
                    Instr::I32Const { value: 2 },
                    Instr::I32Add,
                    Instr::LocalSet { index: 0 },
                ],
            },
            Instr::LocalGet { index: 0 },
            Instr::Return,
        ]);

        // Equivalent closed-form: a + (b == 0 ? 0 : (b == 1 ? 1 : 3))
        let ref_mod = make_mod(vec![
            Instr::LocalGet { index: 0 },
            Instr::LocalGet { index: 1 },
            Instr::I32Eqz,
            Instr::IfElse {
                result: Some(ValType::I32),
                then_body: vec![Instr::I32Const { value: 0 }],
                else_body: vec![
                    Instr::I32Const { value: 1 },
                    Instr::I32Const { value: 3 },
                    Instr::LocalGet { index: 1 },
                    Instr::I32Const { value: 1 },
                    Instr::I32Eq,
                    Instr::Select,
                ],
            },
            Instr::I32Add,
            Instr::Return,
        ]);

        let eq = check_equivalence(&ref_mod, &block_mod, SolverBackend::Z3).expect("z3 eq");
        assert!(eq.equivalent);
        assert!(eq.proven_formal);

        // 1-off buggy closed form must be rejected by Z3
        let buggy_mod = make_mod(vec![
            Instr::LocalGet { index: 0 },
            Instr::I32Const { value: 3 },
            Instr::I32Add,
            Instr::Return,
        ]);
        let neq = check_equivalence(&buggy_mod, &block_mod, SolverBackend::Z3).expect("z3 neq");
        assert!(!neq.equivalent);
        assert!(neq.proven_formal);
    }
}
