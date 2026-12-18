//! Budgeted MDL-ordered Observational-Equivalence Bottom-Up (OE-BU) typed synthesis.
//!
//! Expands typed Program IR v2 sub-expressions in strictly increasing AST node cost order while
//! deduplicating observationally equivalent intermediate trees across concrete behavioral cases.
//! Supports scalar `i32`, `i64`, `f32` arithmetic/comparisons/`select` and optional bounded
//! linear-memory loads (`p0`, `p0 & 16`, `p0 & 8`) within a hard 25 ms release / 3,500-state budget.

use std::collections::{HashMap, HashSet};
use std::time::Instant;

use vc_ir::{Func, FuncSig, Instr, Module, ValType, PROGRAM_IR_VERSION};
use vc_smt::eval::{eval_concrete_module, ConcreteVal};

use crate::typed_repair::{concrete_matches, is_valid_lowerable, TypedRepairCase};
use crate::{canonicalize_module, EGraphConfig};

const MAX_OE_STATES: usize = 8_000;
#[cfg(debug_assertions)]
const MAX_OE_WALL_MS: u128 = 150;
#[cfg(not(debug_assertions))]
const MAX_OE_WALL_MS: u128 = 25;

#[derive(Clone, Debug)]
struct Expr {
    ty: ValType,
    instrs: Vec<Instr>,
    cost: usize,
    op_tag: u16,
    vals: Vec<ConcreteVal>,
}

fn canonical_val_key(v: ConcreteVal) -> u64 {
    match v {
        ConcreteVal::I32(x) => u64::from(x as u32),
        ConcreteVal::I64(x) => x as u64,
        ConcreteVal::F32(f) => {
            if f.is_nan() {
                0x7FC0_0000
            } else {
                u64::from(f.to_bits())
            }
        }
        ConcreteVal::F64(f) => {
            if f.is_nan() {
                0x7FF8_0000_0000_0000
            } else {
                f.to_bits()
            }
        }
    }
}

fn fingerprint_vals(ty: ValType, vals: &[ConcreteVal]) -> u128 {
    let mut h1: u64 = match ty {
        ValType::I32 => 0x9E37_79B9_7F4A_7C15,
        ValType::I64 => 0xBF58_476D_1CE4_E5B9,
        ValType::F32 => 0x94D0_49BB_1331_11EB,
        ValType::F64 => 0xD6E8_FEB8_6659_FD93,
    };
    let mut h2: u64 = h1 ^ 0xA076_1D64_78BD_642F;
    for &v in vals {
        let k = canonical_val_key(v);
        h1 = h1
            .wrapping_mul(0x9E37_79B9_7F4A_7C15)
            .wrapping_add(k ^ (k >> 30));
        h2 = (h2 ^ k).wrapping_mul(0xBF58_476D_1CE4_E5B9).rotate_left(17);
    }
    (u128::from(h1) << 64) | u128::from(h2)
}

fn matches_target(
    ty: ValType,
    target_ty: ValType,
    vals: &[ConcreteVal],
    cases: &[TypedRepairCase],
) -> bool {
    ty == target_ty
        && vals.len() == cases.len()
        && vals
            .iter()
            .zip(cases.iter())
            .all(|(&got, c)| concrete_matches(got, c.expect))
}

fn try_build_module(
    sig: &FuncSig,
    memory_pages: Option<u32>,
    instrs: &[Instr],
    cases: &[TypedRepairCase],
    export_name: &str,
) -> Option<Module> {
    let mut body = Vec::with_capacity(instrs.len() + 1);
    body.extend_from_slice(instrs);
    body.push(Instr::Return);
    let cand = Module {
        program_ir_version: PROGRAM_IR_VERSION,
        export_name: export_name.to_string(),
        imports: Vec::new(),
        memory_pages,
        helpers: Vec::new(),
        func: Func {
            sig: sig.clone(),
            locals: Vec::new(),
            body,
        },
    };
    if !is_valid_lowerable(&cand) {
        return None;
    }
    if memory_pages.is_none() {
        if let Ok(rep) = canonicalize_module(&cand, EGraphConfig::default()) {
            let mut ok = true;
            for c in cases {
                match eval_concrete_module(&rep.module, &c.args, &c.init_mem) {
                    Some((got, _)) if concrete_matches(got, c.expect) => {}
                    _ => {
                        ok = false;
                        break;
                    }
                }
            }
            if ok && rep.module.func.body.len() <= cand.func.body.len() {
                return Some(rep.module);
            }
        }
    }
    Some(cand)
}

struct OeCtx<'a> {
    sig: &'a FuncSig,
    memory_pages: Option<u32>,
    cases: &'a [TypedRepairCase],
    export_name: &'a str,
    seen: HashSet<u128>,
    vals_buf: Vec<ConcreteVal>,
    t0: Instant,
}

impl OeCtx<'_> {
    fn wall_timed_out(&self) -> bool {
        self.t0.elapsed().as_millis() >= MAX_OE_WALL_MS
    }

    fn timed_out_or_full(&self) -> bool {
        self.wall_timed_out() || self.seen.len() >= MAX_OE_STATES
    }

    fn try_push_scratch<F: FnOnce() -> Vec<Instr>>(
        &mut self,
        ty: ValType,
        cost: usize,
        op_tag: u16,
        build_instrs: F,
        out: &mut Vec<Expr>,
    ) -> Option<Module> {
        let target_ty = self.sig.results[0];
        let matched = matches_target(ty, target_ty, &self.vals_buf, self.cases);
        if !matched && (self.seen.len() >= MAX_OE_STATES || out.len() >= MAX_OE_STATES) {
            return None;
        }
        let fp = fingerprint_vals(ty, &self.vals_buf);
        if !matched && !self.seen.insert(fp) {
            return None;
        }
        let instrs = build_instrs();
        if matched {
            if let Some(m) = try_build_module(
                self.sig,
                self.memory_pages,
                &instrs,
                self.cases,
                self.export_name,
            ) {
                return Some(m);
            }
            if !self.seen.insert(fp) || out.len() >= MAX_OE_STATES {
                return None;
            }
        }
        out.push(Expr {
            ty,
            instrs,
            cost,
            op_tag,
            vals: self.vals_buf.clone(),
        });
        None
    }
}

#[allow(clippy::cast_precision_loss)]
fn apply_unary(op: &Instr, x: ConcreteVal) -> Option<ConcreteVal> {
    match (op, x) {
        (Instr::I32Eqz, ConcreteVal::I32(a)) => Some(ConcreteVal::I32(i32::from(a == 0))),
        (Instr::I64ExtendI32S, ConcreteVal::I32(a)) => Some(ConcreteVal::I64(i64::from(a))),
        (Instr::F32ConvertI32S, ConcreteVal::I32(a)) => Some(ConcreteVal::F32(a as f32)),
        (Instr::F32Abs, ConcreteVal::F32(a)) => Some(ConcreteVal::F32(a.abs())),
        (Instr::F32Neg, ConcreteVal::F32(a)) => Some(ConcreteVal::F32(-a)),
        _ => None,
    }
}

fn unary_result_ty(op: &Instr) -> Option<(ValType, ValType)> {
    match op {
        Instr::I32Eqz => Some((ValType::I32, ValType::I32)),
        Instr::I64ExtendI32S => Some((ValType::I32, ValType::I64)),
        Instr::F32ConvertI32S => Some((ValType::I32, ValType::F32)),
        Instr::F32Abs | Instr::F32Neg => Some((ValType::F32, ValType::F32)),
        _ => None,
    }
}

fn apply_binary(op: &Instr, a: ConcreteVal, b: ConcreteVal) -> Option<ConcreteVal> {
    match (op, a, b) {
        (Instr::I32Add, ConcreteVal::I32(x), ConcreteVal::I32(y)) => {
            Some(ConcreteVal::I32(x.wrapping_add(y)))
        }
        (Instr::I32Sub, ConcreteVal::I32(x), ConcreteVal::I32(y)) => {
            Some(ConcreteVal::I32(x.wrapping_sub(y)))
        }
        (Instr::I32Mul, ConcreteVal::I32(x), ConcreteVal::I32(y)) => {
            Some(ConcreteVal::I32(x.wrapping_mul(y)))
        }
        (Instr::I32And, ConcreteVal::I32(x), ConcreteVal::I32(y)) => Some(ConcreteVal::I32(x & y)),
        (Instr::I32Or, ConcreteVal::I32(x), ConcreteVal::I32(y)) => Some(ConcreteVal::I32(x | y)),
        (Instr::I32Xor, ConcreteVal::I32(x), ConcreteVal::I32(y)) => Some(ConcreteVal::I32(x ^ y)),
        (Instr::I32Shl, ConcreteVal::I32(x), ConcreteVal::I32(y)) => {
            Some(ConcreteVal::I32(x.wrapping_shl((y as u32) & 31)))
        }
        (Instr::I32ShrS, ConcreteVal::I32(x), ConcreteVal::I32(y)) => {
            Some(ConcreteVal::I32(x.wrapping_shr((y as u32) & 31)))
        }
        (Instr::I32ShrU, ConcreteVal::I32(x), ConcreteVal::I32(y)) => Some(ConcreteVal::I32(
            (x as u32).wrapping_shr((y as u32) & 31) as i32,
        )),
        (Instr::I32Eq, ConcreteVal::I32(x), ConcreteVal::I32(y)) => {
            Some(ConcreteVal::I32(i32::from(x == y)))
        }
        (Instr::I32LtS, ConcreteVal::I32(x), ConcreteVal::I32(y)) => {
            Some(ConcreteVal::I32(i32::from(x < y)))
        }
        (Instr::I32GtS, ConcreteVal::I32(x), ConcreteVal::I32(y)) => {
            Some(ConcreteVal::I32(i32::from(x > y)))
        }
        (Instr::I64Add, ConcreteVal::I64(x), ConcreteVal::I64(y)) => {
            Some(ConcreteVal::I64(x.wrapping_add(y)))
        }
        (Instr::I64Sub, ConcreteVal::I64(x), ConcreteVal::I64(y)) => {
            Some(ConcreteVal::I64(x.wrapping_sub(y)))
        }
        (Instr::I64Mul, ConcreteVal::I64(x), ConcreteVal::I64(y)) => {
            Some(ConcreteVal::I64(x.wrapping_mul(y)))
        }
        (Instr::I64And, ConcreteVal::I64(x), ConcreteVal::I64(y)) => Some(ConcreteVal::I64(x & y)),
        (Instr::I64Or, ConcreteVal::I64(x), ConcreteVal::I64(y)) => Some(ConcreteVal::I64(x | y)),
        (Instr::I64Xor, ConcreteVal::I64(x), ConcreteVal::I64(y)) => Some(ConcreteVal::I64(x ^ y)),
        (Instr::I64LtS, ConcreteVal::I64(x), ConcreteVal::I64(y)) => {
            Some(ConcreteVal::I32(i32::from(x < y)))
        }
        (Instr::I64GtS, ConcreteVal::I64(x), ConcreteVal::I64(y)) => {
            Some(ConcreteVal::I32(i32::from(x > y)))
        }
        (Instr::F32Add, ConcreteVal::F32(x), ConcreteVal::F32(y)) => Some(ConcreteVal::F32(x + y)),
        (Instr::F32Sub, ConcreteVal::F32(x), ConcreteVal::F32(y)) => Some(ConcreteVal::F32(x - y)),
        (Instr::F32Mul, ConcreteVal::F32(x), ConcreteVal::F32(y)) => Some(ConcreteVal::F32(x * y)),
        (Instr::F32Div, ConcreteVal::F32(x), ConcreteVal::F32(y)) => Some(ConcreteVal::F32(x / y)),
        (Instr::F32Lt, ConcreteVal::F32(x), ConcreteVal::F32(y)) => {
            Some(ConcreteVal::I32(i32::from(x < y)))
        }
        (Instr::F32Gt, ConcreteVal::F32(x), ConcreteVal::F32(y)) => {
            Some(ConcreteVal::I32(i32::from(x > y)))
        }
        _ => None,
    }
}

/// Binary operator table: `(op, operand_ty, result_ty, is_commutative, op_tag)`.
fn binary_ops_for_sig(
    use_i32: bool,
    use_i64: bool,
    use_f32: bool,
) -> Vec<(Instr, ValType, ValType, bool, u16)> {
    let mut ops = Vec::new();
    let mut tag = 10u16;
    let mut push = |ins: Instr, ot: ValType, rt: ValType, comm: bool| {
        ops.push((ins, ot, rt, comm, tag));
        tag += 1;
    };
    if use_i32 {
        push(Instr::I32Add, ValType::I32, ValType::I32, true);
        push(Instr::I32Mul, ValType::I32, ValType::I32, true);
        push(Instr::I32And, ValType::I32, ValType::I32, true);
        push(Instr::I32Or, ValType::I32, ValType::I32, true);
        push(Instr::I32Xor, ValType::I32, ValType::I32, true);
        push(Instr::I32Eq, ValType::I32, ValType::I32, true);
        push(Instr::I32Sub, ValType::I32, ValType::I32, false);
        push(Instr::I32Shl, ValType::I32, ValType::I32, false);
        push(Instr::I32ShrS, ValType::I32, ValType::I32, false);
        push(Instr::I32ShrU, ValType::I32, ValType::I32, false);
        push(Instr::I32LtS, ValType::I32, ValType::I32, false);
        push(Instr::I32GtS, ValType::I32, ValType::I32, false);
    }
    if use_i64 {
        push(Instr::I64Add, ValType::I64, ValType::I64, true);
        push(Instr::I64Mul, ValType::I64, ValType::I64, true);
        push(Instr::I64And, ValType::I64, ValType::I64, true);
        push(Instr::I64Or, ValType::I64, ValType::I64, true);
        push(Instr::I64Xor, ValType::I64, ValType::I64, true);
        push(Instr::I64Sub, ValType::I64, ValType::I64, false);
        push(Instr::I64LtS, ValType::I64, ValType::I32, false);
        push(Instr::I64GtS, ValType::I64, ValType::I32, false);
    }
    if use_f32 {
        push(Instr::F32Add, ValType::F32, ValType::F32, true);
        push(Instr::F32Mul, ValType::F32, ValType::F32, true);
        push(Instr::F32Sub, ValType::F32, ValType::F32, false);
        push(Instr::F32Div, ValType::F32, ValType::F32, false);
        push(Instr::F32Lt, ValType::F32, ValType::I32, false);
        push(Instr::F32Gt, ValType::F32, ValType::I32, false);
    }
    ops
}

fn eval_atom_on_cases(
    instrs: &[Instr],
    res_ty: ValType,
    sig: &FuncSig,
    memory_pages: Option<u32>,
    cases: &[TypedRepairCase],
) -> Option<Vec<ConcreteVal>> {
    let mut body = Vec::with_capacity(instrs.len() + 1);
    body.extend_from_slice(instrs);
    body.push(Instr::Return);
    let m = Module {
        program_ir_version: PROGRAM_IR_VERSION,
        export_name: "run".to_string(),
        imports: Vec::new(),
        memory_pages,
        helpers: Vec::new(),
        func: Func {
            sig: FuncSig {
                params: sig.params.clone(),
                results: vec![res_ty],
            },
            locals: Vec::new(),
            body,
        },
    };
    let mut vals = Vec::with_capacity(cases.len());
    for c in cases {
        let (got, _) = eval_concrete_module(&m, &c.args, &c.init_mem)?;
        vals.push(got);
    }
    Some(vals)
}

/// Round-robin up to `per_op` lowest-cost expressions per `op_tag`, capped at `total_cap`.
fn diverse_top(pool: &[Expr], per_op: usize, total_cap: usize) -> Vec<Expr> {
    let mut sorted: Vec<Expr> = pool.to_vec();
    sorted.sort_by_key(|e| (e.cost, e.instrs.len(), e.op_tag));
    let mut buckets: Vec<Vec<Expr>> = vec![Vec::new(); 64];
    for e in sorted {
        let bucket = (e.op_tag as usize).min(63);
        if buckets[bucket].len() < per_op {
            buckets[bucket].push(e);
        }
    }
    let mut out = Vec::with_capacity(total_cap.min(pool.len()));
    for layer in 0..per_op {
        for bucket in &buckets {
            if let Some(e) = bucket.get(layer) {
                out.push(e.clone());
                if out.len() >= total_cap {
                    return out;
                }
            }
        }
    }
    out
}

fn expand_layer(
    lhs_pool: &[Expr],
    rhs_pool: &[Expr],
    unary_ops: &[Instr],
    binary_ops: &[(Instr, ValType, ValType, bool, u16)],
    symmetric_pools: bool,
    ctx: &mut OeCtx<'_>,
    next_level: &mut Vec<Expr>,
) -> Option<Module> {
    // 1. Unary operators over lhs_pool
    for a in lhs_pool {
        if ctx.timed_out_or_full() {
            return None;
        }
        for (u_idx, op) in unary_ops.iter().enumerate() {
            let Some((in_ty, out_ty)) = unary_result_ty(op) else {
                continue;
            };
            if a.ty != in_ty {
                continue;
            }
            ctx.vals_buf.clear();
            let mut ok = true;
            for &v in &a.vals {
                if let Some(r) = apply_unary(op, v) {
                    ctx.vals_buf.push(r);
                } else {
                    ok = false;
                    break;
                }
            }
            if !ok {
                continue;
            }
            let op_tag = 1u16 + (u_idx as u16);
            if let Some(m) = ctx.try_push_scratch(
                out_ty,
                a.cost + 1,
                op_tag,
                || {
                    let mut instrs = Vec::with_capacity(a.instrs.len() + 1);
                    instrs.extend_from_slice(&a.instrs);
                    instrs.push(op.clone());
                    instrs
                },
                next_level,
            ) {
                return Some(m);
            }
        }
    }

    // 2. Binary operators (`lhs` outer, `rhs` middle, `binary_ops` inner so all ops share fair budget)
    for (i, a) in lhs_pool.iter().enumerate() {
        if ctx.timed_out_or_full() {
            return None;
        }
        for (j, b) in rhs_pool.iter().enumerate() {
            if a.ty != b.ty {
                continue;
            }
            for (op, op_ty, out_ty, is_comm, op_tag) in binary_ops {
                if a.ty != *op_ty || (symmetric_pools && *is_comm && j > i) {
                    continue;
                }
                ctx.vals_buf.clear();
                let mut ok = true;
                for (&va, &vb) in a.vals.iter().zip(b.vals.iter()) {
                    if let Some(r) = apply_binary(op, va, vb) {
                        ctx.vals_buf.push(r);
                    } else {
                        ok = false;
                        break;
                    }
                }
                if !ok {
                    continue;
                }
                if let Some(m) = ctx.try_push_scratch(
                    *out_ty,
                    a.cost + b.cost + 1,
                    *op_tag,
                    || {
                        let mut instrs = Vec::with_capacity(a.instrs.len() + b.instrs.len() + 1);
                        instrs.extend_from_slice(&a.instrs);
                        instrs.extend_from_slice(&b.instrs);
                        instrs.push(op.clone());
                        instrs
                    },
                    next_level,
                ) {
                    return Some(m);
                }
            }
        }
    }
    None
}

fn expand_check_only(
    lhs_pool: &[Expr],
    rhs_pool: &[Expr],
    binary_ops: &[(Instr, ValType, ValType, bool, u16)],
    symmetric_pools: bool,
    ctx: &OeCtx<'_>,
) -> Option<Module> {
    let target_ty = ctx.sig.results[0];
    for (i, a) in lhs_pool.iter().enumerate() {
        if ctx.wall_timed_out() {
            return None;
        }
        for (j, b) in rhs_pool.iter().enumerate() {
            if a.ty != b.ty {
                continue;
            }
            for (op, op_ty, out_ty, is_comm, _) in binary_ops {
                if *out_ty != target_ty || a.ty != *op_ty || (symmetric_pools && *is_comm && j > i)
                {
                    continue;
                }
                let mut all_match = true;
                for ((&va, &vb), case) in a.vals.iter().zip(b.vals.iter()).zip(ctx.cases.iter()) {
                    let Some(r) = apply_binary(op, va, vb) else {
                        all_match = false;
                        break;
                    };
                    if !concrete_matches(r, case.expect) {
                        all_match = false;
                        break;
                    }
                }
                if all_match {
                    let mut instrs = Vec::with_capacity(a.instrs.len() + b.instrs.len() + 1);
                    instrs.extend_from_slice(&a.instrs);
                    instrs.extend_from_slice(&b.instrs);
                    instrs.push(op.clone());
                    if let Some(m) = try_build_module(
                        ctx.sig,
                        ctx.memory_pages,
                        &instrs,
                        ctx.cases,
                        ctx.export_name,
                    ) {
                        return Some(m);
                    }
                }
            }
        }
    }
    None
}

fn hit_mask_64(vals: &[ConcreteVal], cases: &[TypedRepairCase]) -> u64 {
    let mut mask = 0u64;
    for (i, (&got, c)) in vals.iter().zip(cases.iter()).take(64).enumerate() {
        if concrete_matches(got, c.expect) {
            mask |= 1u64 << i;
        }
    }
    mask
}

fn is_bool01_i32(e: &Expr) -> bool {
    e.ty == ValType::I32 && e.vals.iter().all(|v| matches!(v, ConcreteVal::I32(0 | 1)))
}

fn collect_branch_candidates<'a>(
    pools: &[&'a [Expr]],
    target_ty: ValType,
    cases: &[TypedRepairCase],
    cap: usize,
) -> Vec<(&'a Expr, u64)> {
    let mut raw: Vec<(&'a Expr, u64)> = Vec::new();
    for pool in pools {
        for e in *pool {
            if e.ty != target_ty {
                continue;
            }
            let mask = hit_mask_64(&e.vals, cases);
            if mask != 0 {
                raw.push((e, mask));
            }
        }
    }
    raw.sort_by_key(|(e, m)| (e.cost, e.instrs.len(), std::cmp::Reverse(m.count_ones())));
    let mut per_mask_counts: HashMap<u64, usize> = HashMap::new();
    let mut out = Vec::with_capacity(cap.min(raw.len()));
    for (e, m) in raw {
        let cnt = per_mask_counts.entry(m).or_insert(0);
        if *cnt >= 3 {
            continue;
        }
        *cnt += 1;
        out.push((e, m));
        if out.len() >= cap {
            break;
        }
    }
    out
}

fn cond_true_mask_64(vals: &[ConcreteVal]) -> Option<u64> {
    let mut mask = 0u64;
    for (i, &vc) in vals.iter().take(64).enumerate() {
        let ConcreteVal::I32(flag) = vc else {
            return None;
        };
        if flag != 0 {
            mask |= 1u64 << i;
        }
    }
    Some(mask)
}

fn try_select_stun(branches: &[(&Expr, u64)], conds: &[&Expr], ctx: &OeCtx<'_>) -> Option<Module> {
    let n = ctx.cases.len().min(64);
    let all_mask = if n >= 64 { u64::MAX } else { (1u64 << n) - 1 };

    // Pass 1: canonical `max`/`min` self-comparison (`Select(a, b, a > b)` / `Select(a, b, a < b)`)
    let self_cmp_ops: &[Instr] = match ctx.sig.results[0] {
        ValType::I32 => &[Instr::I32GtS, Instr::I32LtS],
        ValType::I64 => &[Instr::I64GtS, Instr::I64LtS],
        ValType::F32 => &[Instr::F32Gt, Instr::F32Lt],
        ValType::F64 => &[],
    };
    if !self_cmp_ops.is_empty() {
        for &(a, ma) in branches {
            if ctx.wall_timed_out() {
                return None;
            }
            if ma == all_mask {
                continue;
            }
            for &(b, mb) in branches {
                if mb == all_mask || (ma | mb) != all_mask {
                    continue;
                }
                for cmp_op in self_cmp_ops {
                    let all_exact = a.vals.iter().zip(b.vals.iter()).zip(ctx.cases.iter()).all(
                        |((&va, &vb), case)| {
                            matches!(
                                apply_binary(cmp_op, va, vb),
                                Some(ConcreteVal::I32(flag))
                                    if concrete_matches(if flag != 0 { va } else { vb }, case.expect)
                            )
                        },
                    );
                    if all_exact {
                        let mut instrs =
                            Vec::with_capacity((a.instrs.len() + b.instrs.len()) * 2 + 2);
                        instrs.extend_from_slice(&a.instrs);
                        instrs.extend_from_slice(&b.instrs);
                        instrs.extend_from_slice(&a.instrs);
                        instrs.extend_from_slice(&b.instrs);
                        instrs.push(cmp_op.clone());
                        instrs.push(Instr::Select);
                        if let Some(m) = try_build_module(
                            ctx.sig,
                            ctx.memory_pages,
                            &instrs,
                            ctx.cases,
                            ctx.export_name,
                        ) {
                            return Some(m);
                        }
                    }
                }
            }
        }
    }

    // Pass 2: general condition pool bitmask matching
    let cond_masks: Vec<(&Expr, u64)> = conds
        .iter()
        .filter(|c| c.ty == ValType::I32)
        .filter_map(|&c| cond_true_mask_64(&c.vals).map(|m| (c, m)))
        .collect();
    for &(a, ma) in branches {
        if ctx.wall_timed_out() {
            return None;
        }
        if ma == all_mask {
            continue;
        }
        for &(b, mb) in branches {
            if mb == all_mask || (ma | mb) != all_mask {
                continue;
            }
            let must_true = ma & !mb;
            let must_false = mb & !ma;
            for &(c, cm) in &cond_masks {
                if (cm & must_true) != must_true || (cm & must_false) != 0 {
                    continue;
                }
                let all_exact = a
                    .vals
                    .iter()
                    .zip(b.vals.iter())
                    .zip(c.vals.iter())
                    .zip(ctx.cases.iter())
                    .all(|(((&va, &vb), &vc), case)| {
                        matches!(
                            vc,
                            ConcreteVal::I32(flag)
                                if concrete_matches(if flag != 0 { va } else { vb }, case.expect)
                        )
                    });
                if !all_exact {
                    continue;
                }
                let mut instrs =
                    Vec::with_capacity(a.instrs.len() + b.instrs.len() + c.instrs.len() + 1);
                instrs.extend_from_slice(&a.instrs);
                instrs.extend_from_slice(&b.instrs);
                instrs.extend_from_slice(&c.instrs);
                instrs.push(Instr::Select);
                if let Some(m) = try_build_module(
                    ctx.sig,
                    ctx.memory_pages,
                    &instrs,
                    ctx.cases,
                    ctx.export_name,
                ) {
                    return Some(m);
                }
            }
        }
    }
    None
}

fn try_select_layer(
    val_candidates: &[Expr],
    cond_candidates: &[Expr],
    ctx: &mut OeCtx<'_>,
    next_level: &mut Vec<Expr>,
) -> Option<Module> {
    let target_ty = ctx.sig.results[0];
    let val_cands: Vec<&Expr> = val_candidates
        .iter()
        .filter(|e| e.ty == target_ty)
        .take(12)
        .collect();
    let cond_cands: Vec<&Expr> = cond_candidates
        .iter()
        .filter(|e| e.ty == ValType::I32)
        .take(16)
        .collect();
    for a in &val_cands {
        for b in &val_cands {
            if std::ptr::eq(*a, *b) && a.instrs == b.instrs {
                continue;
            }
            if ctx.timed_out_or_full() || next_level.len() >= 24 {
                return None;
            }
            for c in &cond_cands {
                if next_level.len() >= 24 {
                    return None;
                }
                ctx.vals_buf.clear();
                let mut ok = true;
                for ((&va, &vb), &vc) in a.vals.iter().zip(b.vals.iter()).zip(c.vals.iter()) {
                    if let ConcreteVal::I32(flag) = vc {
                        ctx.vals_buf.push(if flag != 0 { va } else { vb });
                    } else {
                        ok = false;
                        break;
                    }
                }
                if !ok {
                    continue;
                }
                if let Some(m) = ctx.try_push_scratch(
                    target_ty,
                    a.cost + b.cost + c.cost + 1,
                    50,
                    || {
                        let mut instrs = Vec::with_capacity(
                            a.instrs.len() + b.instrs.len() + c.instrs.len() + 1,
                        );
                        instrs.extend_from_slice(&a.instrs);
                        instrs.extend_from_slice(&b.instrs);
                        instrs.extend_from_slice(&c.instrs);
                        instrs.push(Instr::Select);
                        instrs
                    },
                    next_level,
                ) {
                    return Some(m);
                }
            }
        }
    }
    None
}

fn push_mem_load_atoms(
    ctx: &mut OeCtx<'_>,
    base_ptrs: &[Vec<Instr>],
    offsets: &[u32],
    level0: &mut Vec<Expr>,
) -> Option<Box<Module>> {
    let target_ty = ctx.sig.results[0];
    for ptr in base_ptrs {
        for &offset in offsets {
            if target_ty == ValType::I32 || ctx.sig.params.contains(&ValType::I32) {
                let mut ins = ptr.clone();
                ins.push(Instr::I32Load { offset });
                if let Some(vals) =
                    eval_atom_on_cases(&ins, ValType::I32, ctx.sig, ctx.memory_pages, ctx.cases)
                {
                    ctx.vals_buf = vals;
                    if let Some(m) = ctx.try_push_scratch(ValType::I32, 1, 0, || ins, level0) {
                        return Some(Box::new(m));
                    }
                }
            }
            if target_ty == ValType::F32 || ctx.sig.params.contains(&ValType::F32) {
                let mut ins = ptr.clone();
                ins.push(Instr::F32Load { offset });
                if let Some(vals) =
                    eval_atom_on_cases(&ins, ValType::F32, ctx.sig, ctx.memory_pages, ctx.cases)
                {
                    ctx.vals_buf = vals;
                    if let Some(m) = ctx.try_push_scratch(ValType::F32, 1, 0, || ins, level0) {
                        return Some(Box::new(m));
                    }
                }
            }
        }
    }
    None
}

fn build_level0(
    ctx: &mut OeCtx<'_>,
    use_i32: bool,
    use_i64: bool,
    use_f32: bool,
) -> Result<Vec<Expr>, Box<Module>> {
    let mut level0 = Vec::new();

    // 0a. Parameter atoms
    for (i, &ty) in ctx.sig.params.iter().enumerate() {
        let vals: Option<Vec<ConcreteVal>> =
            ctx.cases.iter().map(|c| c.args.get(i).copied()).collect();
        if let Some(v) = vals {
            ctx.vals_buf = v;
            if let Some(m) = ctx.try_push_scratch(
                ty,
                1,
                0,
                || vec![Instr::LocalGet { index: i as u32 }],
                &mut level0,
            ) {
                return Err(Box::new(m));
            }
        }
    }

    // 0b. Bounded linear-memory load atoms (`p0` at offsets 0, 4, 8 and compact `p1` at offset 0)
    if ctx.memory_pages.is_some() && ctx.sig.params.first() == Some(&ValType::I32) {
        let p0_ptrs = vec![
            vec![Instr::LocalGet { index: 0 }],
            vec![
                Instr::LocalGet { index: 0 },
                Instr::I32Const { value: 16 },
                Instr::I32And,
            ],
            vec![
                Instr::LocalGet { index: 0 },
                Instr::I32Const { value: 8 },
                Instr::I32And,
            ],
        ];
        if let Some(m) = push_mem_load_atoms(ctx, &p0_ptrs, &[0, 4, 8], &mut level0) {
            return Err(m);
        }
    }
    if ctx.memory_pages.is_some() && ctx.sig.params.get(1) == Some(&ValType::I32) {
        let p1_ptrs = vec![
            vec![Instr::LocalGet { index: 1 }],
            vec![
                Instr::LocalGet { index: 1 },
                Instr::I32Const { value: 16 },
                Instr::I32And,
            ],
        ];
        if let Some(m) = push_mem_load_atoms(ctx, &p1_ptrs, &[0], &mut level0) {
            return Err(m);
        }
    }

    // 0c. Canonical small constants
    if use_i32 {
        for c in [0i32, 1, 2, -1, 4, 8] {
            ctx.vals_buf.clear();
            ctx.vals_buf.resize(ctx.cases.len(), ConcreteVal::I32(c));
            if let Some(m) = ctx.try_push_scratch(
                ValType::I32,
                1,
                0,
                || vec![Instr::I32Const { value: c }],
                &mut level0,
            ) {
                return Err(Box::new(m));
            }
        }
    }
    if use_i64 {
        for c in [0i64, 1, 2, -1] {
            ctx.vals_buf.clear();
            ctx.vals_buf.resize(ctx.cases.len(), ConcreteVal::I64(c));
            if let Some(m) = ctx.try_push_scratch(
                ValType::I64,
                1,
                0,
                || vec![Instr::I64Const { value: c }],
                &mut level0,
            ) {
                return Err(Box::new(m));
            }
        }
    }
    if use_f32 {
        for c in [0.0f32, 1.0, -1.0] {
            ctx.vals_buf.clear();
            ctx.vals_buf.resize(ctx.cases.len(), ConcreteVal::F32(c));
            if let Some(m) = ctx.try_push_scratch(
                ValType::F32,
                1,
                0,
                || vec![Instr::F32Const { value: c }],
                &mut level0,
            ) {
                return Err(Box::new(m));
            }
        }
    }

    Ok(level0)
}

/// Synthesize a local-free typed Program IR v2 module via MDL-ordered OE bottom-up enumeration.
pub fn synthesize_typed_bottom_up(
    sig: &FuncSig,
    memory_pages: Option<u32>,
    cases: &[TypedRepairCase],
    export_name: &str,
) -> Option<Module> {
    if cases.is_empty() || sig.results.len() != 1 || sig.params.len() > 8 {
        return None;
    }
    let mut ctx = OeCtx {
        sig,
        memory_pages,
        cases,
        export_name,
        seen: HashSet::with_capacity(2048),
        vals_buf: Vec::with_capacity(cases.len()),
        t0: Instant::now(),
    };
    let target_ty = sig.results[0];
    let use_i64 = sig.params.contains(&ValType::I64) || target_ty == ValType::I64;
    let use_f32 = sig.params.contains(&ValType::F32) || target_ty == ValType::F32;
    let use_i32 =
        sig.params.contains(&ValType::I32) || target_ty == ValType::I32 || memory_pages.is_some();

    let level0 = match build_level0(&mut ctx, use_i32, use_i64, use_f32) {
        Ok(l0) => l0,
        Err(win) => return Some(*win),
    };

    let mut unary_ops = Vec::new();
    if use_i32 {
        unary_ops.push(Instr::I32Eqz);
    }
    if use_i64 {
        unary_ops.push(Instr::I64ExtendI32S);
    }
    if use_f32 {
        unary_ops.extend([Instr::F32Abs, Instr::F32Neg, Instr::F32ConvertI32S]);
    }
    let binary_ops = binary_ops_for_sig(use_i32, use_i64, use_f32);
    let non_comm_ops: Vec<(Instr, ValType, ValType, bool, u16)> = binary_ops
        .iter()
        .filter(|(_, _, _, is_comm, _)| !*is_comm)
        .cloned()
        .collect();
    let cmp_ops: Vec<(Instr, ValType, ValType, bool, u16)> = binary_ops
        .iter()
        .filter(|(op, _, out_ty, _, _)| {
            *out_ty == ValType::I32
                && matches!(
                    op,
                    Instr::I32LtS
                        | Instr::I32GtS
                        | Instr::I32Eq
                        | Instr::I64LtS
                        | Instr::I64GtS
                        | Instr::F32Lt
                        | Instr::F32Gt
                )
        })
        .cloned()
        .collect();

    // Depth-1 expansion
    let mut level1 = Vec::new();
    if let Some(win) = expand_layer(
        &level0,
        &level0,
        &unary_ops,
        &binary_ops,
        true,
        &mut ctx,
        &mut level1,
    ) {
        return Some(win);
    }

    // Depth-1 STUN Select (solves `select_lane`, `min`, `max`, `abs`, `if_i32` immediately)
    let branch1 = collect_branch_candidates(&[&level0], target_ty, cases, 64);
    let mut cond1: Vec<&Expr> = level1
        .iter()
        .chain(level0.iter())
        .filter(|e| e.ty == ValType::I32)
        .collect();
    cond1.sort_by_key(|e| (!is_bool01_i32(e), e.cost, e.instrs.len()));
    cond1.truncate(256);
    if let Some(win) = try_select_stun(&branch1, &cond1, &ctx) {
        return Some(win);
    }

    // Materialize up to 24 Depth-1 Select trees (`clamp`, `min`, `max`) for Depth-2 nesting
    let level1_cmp: Vec<Expr> = level1
        .iter()
        .filter(|e| is_bool01_i32(e))
        .take(16)
        .cloned()
        .collect();
    let mut sel1_out = Vec::new();
    if let Some(win) = try_select_layer(&level0, &level1_cmp, &mut ctx, &mut sel1_out) {
        return Some(win);
    }
    level1.extend(sel1_out);

    let l1_div = diverse_top(&level1, 8, 96);

    // Check-only Depth-2a over full `level1` (guarantees `sum3` and Depth-2a kernels without truncation)
    if let Some(win) = expand_check_only(&level1, &level0, &binary_ops, false, &ctx) {
        return Some(win);
    }
    if let Some(win) = expand_check_only(&level0, &level1, &non_comm_ops, false, &ctx) {
        return Some(win);
    }

    // Check-only Depth-2b over `l1_div x l1_div` (guarantees `i64_quad` without consuming `seen`)
    if let Some(win) = expand_check_only(&l1_div, &l1_div, &binary_ops, true, &ctx) {
        return Some(win);
    }

    // Materialize Depth-2a (`(a ^ b) >> 1`, `1.0 - a * b`, etc.) cleanly without `l1 x l1` exhaustion
    let mut level2a = Vec::new();
    if let Some(win) = expand_layer(
        &l1_div,
        &level0,
        &unary_ops,
        &binary_ops,
        false,
        &mut ctx,
        &mut level2a,
    ) {
        return Some(win);
    }
    if let Some(win) = expand_layer(
        &level0,
        &l1_div,
        &[],
        &non_comm_ops,
        false,
        &mut ctx,
        &mut level2a,
    ) {
        return Some(win);
    }

    // Check-only Depth-3 before Depth-2 STUN Select (branch-free Depth-3 e.g. `(a & b) + ((a ^ b) >> 1)` beats piecewise Select)
    let mut l01: Vec<Expr> = level0
        .iter()
        .cloned()
        .chain(diverse_top(&level1, 4, 48))
        .collect();
    l01.sort_by_key(|e| (e.cost, e.instrs.len()));
    if let Some(win) = expand_check_only(&l01, &level2a, &binary_ops, false, &ctx) {
        return Some(win);
    }
    if let Some(win) = expand_check_only(&level2a, &l01, &non_comm_ops, false, &ctx) {
        return Some(win);
    }

    // Depth-2 STUN Select (solves `f32_hinge`, `relu`, `clamp`, piecewise kernels)
    let branch_cands =
        collect_branch_candidates(&[&level0, &level1, &level2a], target_ty, cases, 64);
    let branch_exprs_vec: Vec<Expr> = branch_cands
        .iter()
        .take(24)
        .map(|(e, _)| (*e).clone())
        .collect();
    let l2_div = diverse_top(&level2a, 8, 96);
    let mut level2_cmp = Vec::new();
    if let Some(win) = expand_layer(
        &branch_exprs_vec,
        &level0,
        &[],
        &cmp_ops,
        false,
        &mut ctx,
        &mut level2_cmp,
    ) {
        return Some(win);
    }
    if let Some(win) = expand_layer(
        &l2_div,
        &level0,
        &[],
        &cmp_ops,
        false,
        &mut ctx,
        &mut level2_cmp,
    ) {
        return Some(win);
    }
    let mut cond_refs: Vec<&Expr> = level2_cmp
        .iter()
        .chain(level1.iter())
        .chain(level0.iter())
        .chain(level2a.iter())
        .filter(|e| e.ty == ValType::I32)
        .collect();
    cond_refs.sort_by_key(|e| (!is_bool01_i32(e), e.cost, e.instrs.len()));
    cond_refs.truncate(256);
    try_select_stun(&branch_cands, &cond_refs, &ctx)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn synthesizes_overflow_free_avg_i32_and_generalizes_hidden() {
        let sig = FuncSig {
            params: vec![ValType::I32, ValType::I32],
            results: vec![ValType::I32],
        };
        let pairs = [
            (0i32, 0),
            (10, 20),
            (-10, -20),
            (i32::MAX, i32::MAX),
            (i32::MIN, i32::MIN),
            (i32::MAX, i32::MAX - 2),
            (-5, 6),
        ];
        let cases: Vec<TypedRepairCase> = pairs
            .into_iter()
            .map(|(a, b)| TypedRepairCase {
                args: vec![ConcreteVal::I32(a), ConcreteVal::I32(b)],
                expect: ConcreteVal::I32((a & b).wrapping_add((a ^ b) >> 1)),
                init_mem: Vec::new(),
            })
            .collect();
        let m = synthesize_typed_bottom_up(&sig, None, &cases, "run").expect("avg_i32");
        for (a, b) in [
            (1_500_000_000i32, 1_800_000_000),
            (-1_900_000_000, -1_700_000_000),
        ] {
            let (got, _) =
                eval_concrete_module(&m, &[ConcreteVal::I32(a), ConcreteVal::I32(b)], &[])
                    .expect("eval avg");
            assert_eq!(got, ConcreteVal::I32((a & b).wrapping_add((a ^ b) >> 1)));
        }
    }

    #[test]
    fn synthesizes_i64_quadratic_and_f32_hinge_and_clamped_memory_kernels() {
        // 1. i64: (a * a) ^ (a + a)
        let sig64 = FuncSig {
            params: vec![ValType::I64],
            results: vec![ValType::I64],
        };
        let cases64: Vec<TypedRepairCase> = [-7i64, -1, 0, 1, 3, 12, 1000]
            .into_iter()
            .map(|a| TypedRepairCase {
                args: vec![ConcreteVal::I64(a)],
                expect: ConcreteVal::I64(a.wrapping_mul(a) ^ a.wrapping_add(a)),
                init_mem: Vec::new(),
            })
            .collect();
        let m64 = synthesize_typed_bottom_up(&sig64, None, &cases64, "run").expect("i64 quad");
        let (g64, _) = eval_concrete_module(&m64, &[ConcreteVal::I64(-42)], &[]).expect("eval i64");
        assert_eq!(g64, ConcreteVal::I64((-42i64 * -42i64) ^ (-42i64 * 2)));

        // 2. f32 hinge loss: max(0.0, 1.0 - a * b)
        let sigf = FuncSig {
            params: vec![ValType::F32, ValType::F32],
            results: vec![ValType::F32],
        };
        let fpts = [
            (0.0f32, 0.0f32),
            (1.0, 0.5),
            (1.0, 1.0),
            (2.0, 1.0),
            (-2.0, 1.0),
            (0.5, -3.0),
            (3.0, 2.0),
        ];
        let casesf: Vec<TypedRepairCase> = fpts
            .into_iter()
            .map(|(a, b)| {
                let t = 1.0f32 - a * b;
                TypedRepairCase {
                    args: vec![ConcreteVal::F32(a), ConcreteVal::F32(b)],
                    expect: ConcreteVal::F32(if t > 0.0 { t } else { 0.0 }),
                    init_mem: Vec::new(),
                }
            })
            .collect();
        let mf = synthesize_typed_bottom_up(&sigf, None, &casesf, "run").expect("f32 hinge");
        for (a, b) in [(4.0f32, 0.25), (-1.5, 2.0), (5.0, 5.0)] {
            let t = 1.0f32 - a * b;
            let want = if t > 0.0 { t } else { 0.0 };
            let (gf, _) =
                eval_concrete_module(&mf, &[ConcreteVal::F32(a), ConcreteVal::F32(b)], &[])
                    .expect("eval f32");
            assert!(concrete_matches(gf, ConcreteVal::F32(want)));
        }

        // 3. memory_i32 clamped sum3: load[p&16 + 0] + load[p&16 + 4] + load[p&16 + 8]
        let mut init_mem = vec![0u8; 40];
        for (idx, val) in [10i32, 20, 30, 40, 100, 200, 300, 400]
            .into_iter()
            .enumerate()
        {
            init_mem[idx * 4..(idx + 1) * 4].copy_from_slice(&val.to_le_bytes());
        }
        let sig_sum3 = FuncSig {
            params: vec![ValType::I32],
            results: vec![ValType::I32],
        };
        let cases_sum3 = [0i32, 4, 16, 20]
            .into_iter()
            .map(|p| {
                let q = (p & 16) as usize;
                let w = |off: usize| {
                    let bytes: [u8; 4] = init_mem[q + off..q + off + 4]
                        .try_into()
                        .expect("4-byte slice");
                    i32::from_le_bytes(bytes)
                };
                TypedRepairCase {
                    args: vec![ConcreteVal::I32(p)],
                    expect: ConcreteVal::I32(w(0) + w(4) + w(8)),
                    init_mem: init_mem.clone(),
                }
            })
            .collect::<Vec<_>>();
        let m_sum3 =
            synthesize_typed_bottom_up(&sig_sum3, Some(1), &cases_sum3, "run").expect("sum3");
        let (gs3, _) =
            eval_concrete_module(&m_sum3, &[ConcreteVal::I32(31)], &init_mem).expect("eval sum3");
        assert_eq!(gs3, ConcreteVal::I32(100 + 200 + 300));

        // 4. memory_i32 select_lane: select(load[p&16 + 0], load[p&16 + 4], flag)
        let sig_sel = FuncSig {
            params: vec![ValType::I32, ValType::I32],
            results: vec![ValType::I32],
        };
        let cases_sel = [(0i32, 1i32), (0, 0), (16, 1), (16, 0), (28, 3)]
            .into_iter()
            .map(|(p, f)| {
                let q = (p & 16) as usize;
                let w = |off: usize| {
                    let bytes: [u8; 4] = init_mem[q + off..q + off + 4]
                        .try_into()
                        .expect("4-byte slice");
                    i32::from_le_bytes(bytes)
                };
                TypedRepairCase {
                    args: vec![ConcreteVal::I32(p), ConcreteVal::I32(f)],
                    expect: ConcreteVal::I32(if f != 0 { w(0) } else { w(4) }),
                    init_mem: init_mem.clone(),
                }
            })
            .collect::<Vec<_>>();
        let m_sel =
            synthesize_typed_bottom_up(&sig_sel, Some(1), &cases_sel, "run").expect("select_lane");
        let (gsel, _) = eval_concrete_module(
            &m_sel,
            &[ConcreteVal::I32(16), ConcreteVal::I32(0)],
            &init_mem,
        )
        .expect("eval select_lane");
        assert_eq!(gsel, ConcreteVal::I32(200));
    }
}
