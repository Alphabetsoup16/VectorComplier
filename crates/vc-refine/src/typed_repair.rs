//! Typed constant optimization, structural repair, and flexible constant synthesis for Program IR v2.
//!
//! Extends arbitrary-constant search and local repair beyond scalar `i32` to full typed
//! `(i32 | i64 | f32, optional linear memory)` modules, validating every candidate through
//! [`validate_module`] and [`lower_module`].

use std::collections::BTreeSet;
use std::time::Instant;

#[cfg(debug_assertions)]
const MAX_REPAIR_WALL_MS: u128 = 200;
#[cfg(not(debug_assertions))]
const MAX_REPAIR_WALL_MS: u128 = 45;

use vc_ir::{
    instr_tree_node_count, validate_module, Func, FuncSig, Instr, Module, ValType,
    PROGRAM_IR_VERSION,
};
use vc_lower_wasm::lower_module;
use vc_smt::eval::{eval_concrete_module, ConcreteVal};

use crate::const_opt::fit_f32_linear_constants;

/// Typed behavioral test case used during typed constant repair and structural repair.
#[derive(Clone, Debug)]
pub struct TypedRepairCase {
    pub args: Vec<ConcreteVal>,
    pub expect: ConcreteVal,
    pub init_mem: Vec<u8>,
}

#[derive(Clone, Copy, Debug)]
enum ConstKind {
    I32,
    I64,
    F32,
}

#[derive(Clone, Debug)]
struct ConstSlot {
    path: Vec<usize>,
    branch: u8, // 0 = root/body, 1 = then, 2 = else
    idx: usize,
    kind: ConstKind,
}

pub(crate) fn concrete_matches(got: ConcreteVal, want: ConcreteVal) -> bool {
    match (got, want) {
        (ConcreteVal::I32(a), ConcreteVal::I32(b)) => a == b,
        (ConcreteVal::I64(a), ConcreteVal::I64(b)) => a == b,
        (ConcreteVal::F32(a), ConcreteVal::F32(b)) => {
            if !a.is_finite() && !b.is_finite() {
                a.is_nan() && b.is_nan()
            } else if !a.is_finite() || !b.is_finite() {
                false
            } else {
                a.to_bits() == b.to_bits() || (a - b).abs() <= 1e-5
            }
        }
        (ConcreteVal::F64(a), ConcreteVal::F64(b)) => {
            if !a.is_finite() && !b.is_finite() {
                a.is_nan() && b.is_nan()
            } else if !a.is_finite() || !b.is_finite() {
                false
            } else {
                a.to_bits() == b.to_bits() || (a - b).abs() <= 1e-9
            }
        }
        _ => false,
    }
}

fn count_passing(module: &Module, cases: &[TypedRepairCase]) -> usize {
    let mut pass = 0usize;
    for c in cases {
        if let Some((got, _)) = eval_concrete_module(module, &c.args, &c.init_mem) {
            if concrete_matches(got, c.expect) {
                pass += 1;
            }
        }
    }
    pass
}

fn matches_all_cases(module: &Module, cases: &[TypedRepairCase]) -> bool {
    !cases.is_empty() && count_passing(module, cases) == cases.len()
}

pub(crate) fn is_valid_lowerable(module: &Module) -> bool {
    validate_module(module).is_ok() && lower_module(module).is_ok()
}

fn collect_const_slots_in_slice(
    body: &[Instr],
    prefix: &[usize],
    branch: u8,
    out: &mut Vec<ConstSlot>,
) {
    for (i, ins) in body.iter().enumerate() {
        match ins {
            Instr::I32Const { .. } => out.push(ConstSlot {
                path: prefix.to_vec(),
                branch,
                idx: i,
                kind: ConstKind::I32,
            }),
            Instr::I64Const { .. } => out.push(ConstSlot {
                path: prefix.to_vec(),
                branch,
                idx: i,
                kind: ConstKind::I64,
            }),
            Instr::F32Const { .. } => out.push(ConstSlot {
                path: prefix.to_vec(),
                branch,
                idx: i,
                kind: ConstKind::F32,
            }),
            Instr::Block { body: sub, .. } | Instr::Loop { body: sub, .. } => {
                let mut next = prefix.to_vec();
                next.push(i);
                collect_const_slots_in_slice(sub, &next, 0, out);
            }
            Instr::IfElse {
                then_body,
                else_body,
                ..
            } => {
                let mut next = prefix.to_vec();
                next.push(i);
                collect_const_slots_in_slice(then_body, &next, 1, out);
                collect_const_slots_in_slice(else_body, &next, 2, out);
            }
            _ => {}
        }
    }
}

fn resolve_mut_slice<'a>(
    root: &'a mut [Instr],
    path: &[usize],
    branch: u8,
) -> Option<&'a mut Vec<Instr>> {
    if path.is_empty() {
        return None;
    }
    let mut cur = &mut root[path[0]];
    for &p in &path[1..] {
        cur = match cur {
            Instr::Block { body, .. } | Instr::Loop { body, .. } => body.get_mut(p)?,
            _ => return None,
        };
    }
    match cur {
        Instr::Block { body, .. } | Instr::Loop { body, .. } => Some(body),
        Instr::IfElse {
            then_body,
            else_body,
            ..
        } => Some(if branch == 2 { else_body } else { then_body }),
        _ => None,
    }
}

fn set_const_slot(root: &mut Vec<Instr>, slot: &ConstSlot, val: ConcreteVal) -> bool {
    let slice: &mut [Instr] = if slot.path.is_empty() {
        root.as_mut_slice()
    } else if let Some(s) = resolve_mut_slice(root.as_mut_slice(), &slot.path, slot.branch) {
        s.as_mut_slice()
    } else {
        return false;
    };
    let Some(target) = slice.get_mut(slot.idx) else {
        return false;
    };
    match (slot.kind, val) {
        (ConstKind::I32, ConcreteVal::I32(v)) => *target = Instr::I32Const { value: v },
        (ConstKind::I64, ConcreteVal::I64(v)) => *target = Instr::I64Const { value: v },
        (ConstKind::F32, ConcreteVal::F32(v)) => *target = Instr::F32Const { value: v },
        _ => return false,
    }
    true
}

fn extract_typed_constant_candidates(cases: &[TypedRepairCase]) -> (Vec<i32>, Vec<i64>, Vec<f32>) {
    let mut i32_set = BTreeSet::new();
    let mut i64_set = BTreeSet::new();
    let mut f32_bits = BTreeSet::new();

    for c in [
        0i32, 1, 2, -1, 3, 4, 5, 6, 7, 8, 10, 12, 15, 16, 24, 31, 32, 64, 100, 127, 128, 255, 256,
        0xFFFF,
    ] {
        i32_set.insert(c);
    }
    for c in [
        0i64,
        1,
        2,
        -1,
        3,
        4,
        5,
        7,
        8,
        16,
        31,
        32,
        42,
        63,
        64,
        100,
        255,
        256,
        1024,
        0xFFFF,
        0xFFFF_FFFF,
    ] {
        i64_set.insert(c);
    }
    for q in -16..=32 {
        let fv = (q as f32) * 0.25;
        f32_bits.insert((if fv == 0.0 { 0.0 } else { fv }).to_bits());
    }
    for extra in [
        0.1f32, 0.2, 0.3, 0.35, 0.6, 0.7, 0.9, 1.25, 3.0, 5.0, 10.0, -0.1, -0.35,
    ] {
        f32_bits.insert(extra.to_bits());
    }

    for c in cases {
        match c.expect {
            ConcreteVal::I32(y) => {
                i32_set.insert(y);
                i32_set.insert(y.wrapping_neg());
                for a in &c.args {
                    if let ConcreteVal::I32(av) = *a {
                        i32_set.insert(y.wrapping_sub(av));
                        i32_set.insert(av.wrapping_sub(y));
                        i32_set.insert(y ^ av);
                    }
                }
            }
            ConcreteVal::I64(y) => {
                i64_set.insert(y);
                i64_set.insert(y.wrapping_neg());
                for a in &c.args {
                    if let ConcreteVal::I64(av) = *a {
                        i64_set.insert(y.wrapping_sub(av));
                        i64_set.insert(av.wrapping_sub(y));
                        i64_set.insert(y ^ av);
                        if av != 0 && av != -1 && y.wrapping_rem(av) == 0 {
                            i64_set.insert(y.wrapping_div(av));
                        }
                    }
                }
            }
            ConcreteVal::F32(y) if y.is_finite() => {
                let yn = if y == 0.0 { 0.0 } else { y };
                f32_bits.insert(yn.to_bits());
                f32_bits.insert((-yn).to_bits());
                for a in &c.args {
                    if let ConcreteVal::F32(av) = *a {
                        if av.is_finite() {
                            f32_bits.insert((y - av).to_bits());
                            f32_bits.insert((av - y).to_bits());
                            if av.abs() > 1e-6 {
                                let ratio = y / av;
                                if ratio.is_finite() {
                                    f32_bits.insert(ratio.to_bits());
                                }
                            }
                        }
                    }
                }
            }
            _ => {}
        }
    }

    // 1D / 2D OLS float regression candidates
    let f_cases: Vec<(Vec<f32>, f32)> = cases
        .iter()
        .filter_map(|c| {
            let ConcreteVal::F32(y) = c.expect else {
                return None;
            };
            if !y.is_finite() {
                return None;
            }
            let xs: Option<Vec<f32>> = c
                .args
                .iter()
                .map(|a| match *a {
                    ConcreteVal::F32(v) if v.is_finite() => Some(v),
                    ConcreteVal::I32(v) => Some(v as f32),
                    _ => None,
                })
                .collect();
            Some((xs?, y))
        })
        .collect();
    if f_cases.len() >= 2 && !f_cases[0].0.is_empty() && f_cases[0].0.len() <= 3 {
        let mut x_bias = Vec::with_capacity(f_cases.len());
        let mut y_vec = Vec::with_capacity(f_cases.len());
        for (xs, y) in &f_cases {
            let mut row = xs.clone();
            row.push(1.0);
            x_bias.push(row);
            y_vec.push(*y);
        }
        if let Some(w) = fit_f32_linear_constants(&x_bias, &y_vec) {
            for val in w {
                if val.is_finite() {
                    let clean = if val.abs() < 1e-6 { 0.0 } else { val };
                    f32_bits.insert(clean.to_bits());
                    let rounded = (clean * 100.0).round() / 100.0;
                    f32_bits.insert(rounded.to_bits());
                }
            }
        }
    }

    let i32s: Vec<i32> = i32_set.into_iter().take(64).collect();
    let i64s: Vec<i64> = i64_set.into_iter().take(64).collect();
    let f32s: Vec<f32> = f32_bits.into_iter().map(f32::from_bits).take(80).collect();
    (i32s, i64s, f32s)
}

fn cands_for_kind(kind: ConstKind, i32s: &[i32], i64s: &[i64], f32s: &[f32]) -> Vec<ConcreteVal> {
    match kind {
        ConstKind::I32 => i32s.iter().copied().map(ConcreteVal::I32).collect(),
        ConstKind::I64 => i64s.iter().copied().map(ConcreteVal::I64).collect(),
        ConstKind::F32 => f32s.iter().copied().map(ConcreteVal::F32).collect(),
    }
}

/// Optimize arbitrary `i32` / `i64` / `f32` constant slots inside `candidate` to satisfy `cases`.
pub fn repair_typed_candidate_constants(
    candidate: &Module,
    cases: &[TypedRepairCase],
) -> Option<Module> {
    if cases.is_empty() || validate_module(candidate).is_err() {
        return None;
    }
    if matches_all_cases(candidate, cases) && is_valid_lowerable(candidate) {
        return Some(candidate.clone());
    }
    let mut slots = Vec::new();
    collect_const_slots_in_slice(&candidate.func.body, &[], 0, &mut slots);
    if slots.is_empty() {
        return None;
    }
    let (i32s, i64s, f32s) = extract_typed_constant_candidates(cases);

    // 1. Single-slot sweep
    for slot in &slots {
        for cv in cands_for_kind(slot.kind, &i32s, &i64s, &f32s) {
            let mut m = candidate.clone();
            if set_const_slot(&mut m.func.body, slot, cv)
                && matches_all_cases(&m, cases)
                && is_valid_lowerable(&m)
            {
                return Some(m);
            }
        }
    }

    // 2. Two-slot joint sweep (first 4 slots, bounded candidate prefix)
    let pair_slots = slots.len().min(4);
    for i in 0..pair_slots {
        for j in (i + 1)..pair_slots {
            let ci = cands_for_kind(slots[i].kind, &i32s, &i64s, &f32s);
            let cj = cands_for_kind(slots[j].kind, &i32s, &i64s, &f32s);
            for &vi in ci.iter().take(28) {
                for &vj in cj.iter().take(28) {
                    let mut m = candidate.clone();
                    if set_const_slot(&mut m.func.body, &slots[i], vi)
                        && set_const_slot(&mut m.func.body, &slots[j], vj)
                        && matches_all_cases(&m, cases)
                        && is_valid_lowerable(&m)
                    {
                        return Some(m);
                    }
                }
            }
        }
    }

    None
}

fn op_alternatives(ins: &Instr, num_params: usize) -> Vec<Instr> {
    let mut alts = Vec::new();
    match ins {
        Instr::I32Add
        | Instr::I32Sub
        | Instr::I32Mul
        | Instr::I32And
        | Instr::I32Or
        | Instr::I32Xor
        | Instr::I32Shl
        | Instr::I32ShrS
        | Instr::I32ShrU => {
            for op in [
                Instr::I32Add,
                Instr::I32Sub,
                Instr::I32Mul,
                Instr::I32And,
                Instr::I32Or,
                Instr::I32Xor,
                Instr::I32Shl,
                Instr::I32ShrS,
                Instr::I32ShrU,
            ] {
                if &op != ins {
                    alts.push(op);
                }
            }
        }
        Instr::I32Eq | Instr::I32LtS | Instr::I32LtU | Instr::I32GtS | Instr::I32GtU => {
            for op in [
                Instr::I32Eq,
                Instr::I32LtS,
                Instr::I32LtU,
                Instr::I32GtS,
                Instr::I32GtU,
            ] {
                if &op != ins {
                    alts.push(op);
                }
            }
        }
        Instr::I64Add
        | Instr::I64Sub
        | Instr::I64Mul
        | Instr::I64And
        | Instr::I64Or
        | Instr::I64Xor
        | Instr::I64Shl
        | Instr::I64ShrS
        | Instr::I64ShrU => {
            for op in [
                Instr::I64Add,
                Instr::I64Sub,
                Instr::I64Mul,
                Instr::I64And,
                Instr::I64Or,
                Instr::I64Xor,
                Instr::I64Shl,
                Instr::I64ShrS,
                Instr::I64ShrU,
            ] {
                if &op != ins {
                    alts.push(op);
                }
            }
        }
        Instr::I64Eq | Instr::I64LtS | Instr::I64LtU | Instr::I64GtS | Instr::I64GtU => {
            for op in [
                Instr::I64Eq,
                Instr::I64LtS,
                Instr::I64LtU,
                Instr::I64GtS,
                Instr::I64GtU,
            ] {
                if &op != ins {
                    alts.push(op);
                }
            }
        }
        Instr::F32Add | Instr::F32Sub | Instr::F32Mul | Instr::F32Div => {
            for op in [Instr::F32Add, Instr::F32Sub, Instr::F32Mul, Instr::F32Div] {
                if &op != ins {
                    alts.push(op);
                }
            }
        }
        Instr::F32Gt | Instr::F32Lt => {
            alts.push(if matches!(ins, Instr::F32Gt) {
                Instr::F32Lt
            } else {
                Instr::F32Gt
            });
        }
        Instr::F32Neg => alts.push(Instr::F32Abs),
        Instr::F32Abs => alts.push(Instr::F32Neg),
        Instr::I32Load { offset } => {
            for off in [0u32, 4, 8, 12] {
                if off != *offset {
                    alts.push(Instr::I32Load { offset: off });
                }
            }
        }
        Instr::I32Store { offset } => {
            for off in [0u32, 4, 8, 12] {
                if off != *offset {
                    alts.push(Instr::I32Store { offset: off });
                }
            }
        }
        Instr::F32Load { offset } => {
            for off in [0u32, 4, 8, 12] {
                if off != *offset {
                    alts.push(Instr::F32Load { offset: off });
                }
            }
        }
        Instr::F32Store { offset } => {
            for off in [0u32, 4, 8, 12] {
                if off != *offset {
                    alts.push(Instr::F32Store { offset: off });
                }
            }
        }
        Instr::LocalGet { index } => {
            for j in 0..num_params {
                if j as u32 != *index {
                    alts.push(Instr::LocalGet { index: j as u32 });
                }
            }
        }
        _ => {}
    }
    alts
}

fn generate_one_edit_neighbors(module: &Module) -> Vec<Module> {
    let mut neighbors = Vec::new();
    let np = module.func.sig.params.len();
    let body = &module.func.body;

    // 1. Single instruction op/offset/local replacements at top level & nested control frames
    for i in 0..body.len() {
        for alt in op_alternatives(&body[i], np) {
            let mut cand = module.clone();
            cand.func.body[i] = alt;
            if is_valid_lowerable(&cand) {
                neighbors.push(cand);
            }
        }
        if matches!(body[i], Instr::Select) {
            // Flip Select condition polarity (`i32_eqz` toggle)
            let mut cand = module.clone();
            if i > 0 && matches!(cand.func.body[i - 1], Instr::I32Eqz) {
                cand.func.body.remove(i - 1);
            } else {
                cand.func.body.insert(i, Instr::I32Eqz);
            }
            if is_valid_lowerable(&cand) {
                neighbors.push(cand);
            }

            // General 2-value swap immediately before Select
            let is_atom = |ins: &Instr| {
                matches!(
                    ins,
                    Instr::LocalGet { .. }
                        | Instr::I32Const { .. }
                        | Instr::I64Const { .. }
                        | Instr::F32Const { .. }
                )
            };
            if i >= 3
                && is_atom(&body[i - 3])
                && is_atom(&body[i - 2])
                && is_atom(&body[i - 1])
                && body[i - 3] != body[i - 2]
            {
                let mut swapped = module.clone();
                swapped.func.body.swap(i - 3, i - 2);
                if is_valid_lowerable(&swapped) {
                    neighbors.push(swapped);
                }
            }
            if i >= 5
                && is_atom(&body[i - 5])
                && is_atom(&body[i - 4])
                && body[i - 5] != body[i - 4]
                && is_atom(&body[i - 3])
                && is_atom(&body[i - 2])
            {
                let mut swapped = module.clone();
                swapped.func.body.swap(i - 5, i - 4);
                if is_valid_lowerable(&swapped) {
                    neighbors.push(swapped);
                }
            }
        }
        if let Instr::IfElse {
            then_body,
            else_body,
            ..
        } = &body[i]
        {
            if !else_body.is_empty() {
                let mut swapped = module.clone();
                if let Instr::IfElse {
                    then_body: tb,
                    else_body: eb,
                    ..
                } = &mut swapped.func.body[i]
                {
                    std::mem::swap(tb, eb);
                }
                if is_valid_lowerable(&swapped) {
                    neighbors.push(swapped);
                }
            }
            for (is_else, sub) in [(false, then_body), (true, else_body)] {
                for (si, sins) in sub.iter().enumerate() {
                    for alt in op_alternatives(sins, np) {
                        let mut cand = module.clone();
                        if let Instr::IfElse {
                            then_body: tb,
                            else_body: eb,
                            ..
                        } = &mut cand.func.body[i]
                        {
                            let target = if is_else { eb } else { tb };
                            target[si] = alt;
                        }
                        if is_valid_lowerable(&cand) {
                            neighbors.push(cand);
                        }
                    }
                }
            }
        }
        if let Instr::Loop { body: lbody, .. } | Instr::Block { body: lbody, .. } = &body[i] {
            for (si, sins) in lbody.iter().enumerate() {
                for alt in op_alternatives(sins, np) {
                    let mut cand = module.clone();
                    match &mut cand.func.body[i] {
                        Instr::Loop { body: lb, .. } | Instr::Block { body: lb, .. } => {
                            lb[si] = alt;
                        }
                        _ => {}
                    }
                    if is_valid_lowerable(&cand) {
                        neighbors.push(cand);
                    }
                }
            }
        }
    }

    // 2. Widening overflow bug fix: [LocalGet(a), LocalGet(b), I32Op, I64ExtendI32S] ->
    //    [LocalGet(a), I64ExtendI32S, LocalGet(b), I64ExtendI32S, I64Op]
    for w in 0..body.len().saturating_sub(3) {
        if let (
            Instr::LocalGet { index: a },
            Instr::LocalGet { index: b },
            op32 @ (Instr::I32Add | Instr::I32Sub | Instr::I32Mul),
            Instr::I64ExtendI32S,
        ) = (&body[w], &body[w + 1], &body[w + 2], &body[w + 3])
        {
            let op64 = match op32 {
                Instr::I32Add => Instr::I64Add,
                Instr::I32Sub => Instr::I64Sub,
                Instr::I32Mul => Instr::I64Mul,
                _ => continue,
            };
            let mut cand = module.clone();
            cand.func.body.splice(
                w..w + 4,
                [
                    Instr::LocalGet { index: *a },
                    Instr::I64ExtendI32S,
                    Instr::LocalGet { index: *b },
                    Instr::I64ExtendI32S,
                    op64,
                ],
            );
            if is_valid_lowerable(&cand) {
                neighbors.push(cand);
            }
        }
    }

    // 3. Suffix-combine and wrap mutations for memory_i32 and f32 near-misses.
    if body.len() >= 2 && body.last() == Some(&Instr::Return) {
        let core = &body[..body.len() - 1];
        let push_suffix = |prefix: Option<Instr>,
                           suffix: &[Instr],
                           extra_local: Option<ValType>,
                           out: &mut Vec<Module>| {
            let mut cand = module.clone();
            if let Some(vt) = extra_local {
                cand.func.locals.push(vt);
            }
            let mut new_body = Vec::with_capacity(core.len() + suffix.len() + 2);
            if let Some(p) = prefix {
                new_body.push(p);
            }
            new_body.extend_from_slice(core);
            new_body.extend_from_slice(suffix);
            new_body.push(Instr::Return);
            cand.func.body = new_body;
            if is_valid_lowerable(&cand) {
                out.push(cand);
            }
        };

        if module.memory_pages.is_some() {
            let has_ptr_mask_prologue = core.len() >= 4
                && matches!(
                    &core[..4],
                    [
                        Instr::LocalGet { index: 0 },
                        Instr::I32Const {
                            value: 4 | 8 | 12 | 16
                        },
                        Instr::I32And,
                        Instr::LocalSet { index: 0 }
                    ]
                );
            if has_ptr_mask_prologue {
                let mut cur_mask = 0;
                if let Instr::I32Const { value } = core[1] {
                    cur_mask = value;
                }
                for m in [4i32, 8, 12, 16] {
                    if m != cur_mask {
                        let mut cand = module.clone();
                        cand.func.body[1] = Instr::I32Const { value: m };
                        if is_valid_lowerable(&cand) {
                            neighbors.push(cand);
                        }
                    }
                }
                // Also try stripping the pointer-mask prologue.
                let mut stripped = module.clone();
                stripped.func.body.drain(0..4);
                if is_valid_lowerable(&stripped) {
                    neighbors.push(stripped);
                }
            } else if module.func.sig.params.first() == Some(&ValType::I32) {
                for m in [8i32, 16] {
                    let mut cand = module.clone();
                    let mut new_body = vec![
                        Instr::LocalGet { index: 0 },
                        Instr::I32Const { value: m },
                        Instr::I32And,
                        Instr::LocalSet { index: 0 },
                    ];
                    new_body.extend_from_slice(&module.func.body);
                    cand.func.body = new_body;
                    if is_valid_lowerable(&cand) {
                        neighbors.push(cand);
                    }
                }
            }
        }

        if module.memory_pages.is_some() && module.func.sig.results == [ValType::I32] {
            for offset in [0u32, 4, 8] {
                for op in [Instr::I32Add, Instr::I32Sub] {
                    push_suffix(
                        None,
                        &[Instr::LocalGet { index: 0 }, Instr::I32Load { offset }, op],
                        None,
                        &mut neighbors,
                    );
                }
            }
            for op in [Instr::I32Add, Instr::I32Sub] {
                push_suffix(
                    None,
                    &[Instr::I32Const { value: 1 }, op],
                    None,
                    &mut neighbors,
                );
            }
            if np >= 2 && module.func.sig.params.get(1) == Some(&ValType::I32) {
                for op in [Instr::I32Add, Instr::I32Sub, Instr::I32Mul] {
                    push_suffix(
                        None,
                        &[Instr::LocalGet { index: 1 }, op],
                        None,
                        &mut neighbors,
                    );
                }
            }
        }

        if module.func.sig.results == [ValType::F32] {
            push_suffix(None, &[Instr::F32Abs], None, &mut neighbors);
            push_suffix(None, &[Instr::F32Neg], None, &mut neighbors);
            let tmp = (np + module.func.locals.len()) as u32;
            push_suffix(
                None,
                &[
                    Instr::LocalSet { index: tmp },
                    Instr::LocalGet { index: tmp },
                    Instr::F32Const { value: 0.0 },
                    Instr::LocalGet { index: tmp },
                    Instr::F32Const { value: 0.0 },
                    Instr::F32Gt,
                    Instr::Select,
                ],
                Some(ValType::F32),
                &mut neighbors,
            );
            push_suffix(
                Some(Instr::F32Const { value: 1.0 }),
                &[Instr::F32Sub],
                None,
                &mut neighbors,
            );
            if np >= 2 && module.func.sig.params.get(1) == Some(&ValType::F32) {
                for op in [Instr::F32Add, Instr::F32Sub, Instr::F32Mul] {
                    push_suffix(
                        None,
                        &[Instr::LocalGet { index: 1 }, op],
                        None,
                        &mut neighbors,
                    );
                }
                for op in [Instr::F32Add, Instr::F32Sub] {
                    push_suffix(
                        None,
                        &[Instr::LocalGet { index: 1 }, Instr::F32Abs, op],
                        None,
                        &mut neighbors,
                    );
                }
            }
        }

        if module.func.sig.results == [ValType::I32] {
            push_suffix(None, &[Instr::I32Eqz], None, &mut neighbors);
        }

        if np >= 2 && module.func.sig.params[0] == module.func.sig.params[1] {
            let mut swapped = module.clone();
            let mut changed = false;
            for ins in &mut swapped.func.body {
                match ins {
                    Instr::LocalGet { index } if *index == 0 => {
                        *index = 1;
                        changed = true;
                    }
                    Instr::LocalGet { index } if *index == 1 => {
                        *index = 0;
                        changed = true;
                    }
                    _ => {}
                }
            }
            if changed && is_valid_lowerable(&swapped) {
                neighbors.push(swapped);
            }
        }
    }

    neighbors
}

fn score_repair_candidate(module: &Module, cases: &[TypedRepairCase]) -> (usize, f64, isize) {
    let mut pass = 0usize;
    let mut neg_dist = 0.0f64;
    for c in cases {
        let Some((got, _)) = eval_concrete_module(module, &c.args, &c.init_mem) else {
            neg_dist -= 25.0;
            continue;
        };
        if concrete_matches(got, c.expect) {
            pass += 1;
            continue;
        }
        let dist = match (got, c.expect) {
            (ConcreteVal::I32(a), ConcreteVal::I32(b)) => (f64::from(a) - f64::from(b)).abs(),
            (ConcreteVal::I64(a), ConcreteVal::I64(b)) => {
                (i128::from(a) - i128::from(b)).abs() as f64
            }
            (ConcreteVal::F32(a), ConcreteVal::F32(b)) if a.is_finite() && b.is_finite() => {
                f64::from((a - b).abs())
            }
            (ConcreteVal::F64(a), ConcreteVal::F64(b)) if a.is_finite() && b.is_finite() => {
                (a - b).abs()
            }
            _ => 1e9,
        };
        neg_dist -= (1.0 + dist).ln().min(20.0);
    }
    (
        pass,
        neg_dist,
        -(instr_tree_node_count(&module.func.body) as isize),
    )
}

/// Repair a near-miss typed candidate via constant optimization and minimal structural edits.
pub fn repair_typed_candidate_structural(
    candidate: &Module,
    cases: &[TypedRepairCase],
) -> Option<Module> {
    if cases.is_empty() || validate_module(candidate).is_err() {
        return None;
    }
    let t0 = Instant::now();
    if matches_all_cases(candidate, cases) && is_valid_lowerable(candidate) {
        return Some(candidate.clone());
    }
    if let Some(repaired_consts) = repair_typed_candidate_constants(candidate, cases) {
        return Some(repaired_consts);
    }

    let one_edits = generate_one_edit_neighbors(candidate);
    let mut best_full: Option<(usize, Module)> = None;
    let mut near_misses: Vec<((usize, f64, isize), Module)> = Vec::new();
    let mut smooth_fallback: Vec<((usize, f64, isize), Module)> = Vec::new();
    let half = cases.len().div_ceil(2);
    let scalar_pure = candidate.memory_pages.is_none() && candidate.func.locals.is_empty();

    for cand in one_edits {
        if t0.elapsed().as_millis() >= MAX_REPAIR_WALL_MS {
            break;
        }
        let sc = score_repair_candidate(&cand, cases);
        if sc.0 == cases.len() {
            let cost = instr_tree_node_count(&cand.func.body);
            if best_full.as_ref().is_none_or(|(bc, _)| cost < *bc) {
                best_full = Some((cost, cand));
            }
        } else if sc.0 >= half {
            near_misses.push((sc, cand));
        } else if scalar_pure {
            smooth_fallback.push((sc, cand));
        }
    }
    if let Some((_, m)) = best_full {
        return Some(m);
    }

    let cmp_score = |a: &((usize, f64, isize), Module), b: &((usize, f64, isize), Module)| {
        b.0 .0
            .cmp(&a.0 .0)
            .then_with(|| b.0 .1.total_cmp(&a.0 .1))
            .then_with(|| b.0 .2.cmp(&a.0 .2))
    };
    near_misses.sort_by(cmp_score);
    near_misses.truncate(12);

    let mut best_const_pass: Option<(usize, Module)> = None;
    for (_, nm) in near_misses.iter().take(8) {
        if t0.elapsed().as_millis() >= MAX_REPAIR_WALL_MS {
            break;
        }
        if let Some(repaired) = repair_typed_candidate_constants(nm, cases) {
            let cost = instr_tree_node_count(&repaired.func.body);
            if best_const_pass.as_ref().is_none_or(|(bc, _)| cost < *bc) {
                best_const_pass = Some((cost, repaired));
            }
        }
    }
    if best_const_pass.is_none() && near_misses.is_empty() && !smooth_fallback.is_empty() {
        smooth_fallback.sort_by(cmp_score);
        smooth_fallback.truncate(4);
        for (_, nm) in &smooth_fallback {
            if t0.elapsed().as_millis() >= MAX_REPAIR_WALL_MS {
                break;
            }
            if let Some(repaired) = repair_typed_candidate_constants(nm, cases) {
                let cost = instr_tree_node_count(&repaired.func.body);
                if best_const_pass.as_ref().is_none_or(|(bc, _)| cost < *bc) {
                    best_const_pass = Some((cost, repaired));
                }
            }
        }
    }
    if let Some((_, m)) = best_const_pass {
        return Some(m);
    }

    let mut best_two_hop: Option<(usize, Module)> = None;
    for (_, nm) in near_misses.iter().take(6) {
        if t0.elapsed().as_millis() >= MAX_REPAIR_WALL_MS {
            break;
        }
        for cand2 in generate_one_edit_neighbors(nm) {
            if t0.elapsed().as_millis() >= MAX_REPAIR_WALL_MS {
                break;
            }
            if matches_all_cases(&cand2, cases) {
                let cost = instr_tree_node_count(&cand2.func.body);
                if best_two_hop.as_ref().is_none_or(|(bc, _)| cost < *bc) {
                    best_two_hop = Some((cost, cand2));
                }
            }
        }
    }
    if let Some((_, m)) = best_two_hop {
        return Some(m);
    }

    None
}

/// Synthesize clean MDL-ordered typed `i64` / `f32` functions with arbitrary constants.
pub fn synthesize_typed_flexible_constants(
    sig: &FuncSig,
    cases: &[TypedRepairCase],
    export_name: &str,
) -> Option<Module> {
    if cases.is_empty() || sig.results.len() != 1 {
        return None;
    }
    let res = sig.results[0];
    let np = sig.params.len();
    let mk_mod = |body: Vec<Instr>| Module {
        program_ir_version: PROGRAM_IR_VERSION,
        export_name: export_name.to_string(),
        imports: Vec::new(),
        memory_pages: None,
        helpers: Vec::new(),
        func: Func {
            sig: sig.clone(),
            locals: Vec::new(),
            body,
        },
    };

    let mut skeletons: Vec<Vec<Instr>> = Vec::new();
    match (np, sig.params.as_slice(), res) {
        (1, [ValType::I64], ValType::I64) => {
            skeletons.push(vec![
                Instr::LocalGet { index: 0 },
                Instr::I64Const { value: 1 },
                Instr::I64Mul,
                Instr::I64Const { value: 0 },
                Instr::I64Add,
                Instr::Return,
            ]);
            skeletons.push(vec![
                Instr::LocalGet { index: 0 },
                Instr::I64Const { value: 0 },
                Instr::I64Add,
                Instr::I64Const { value: 1 },
                Instr::I64And,
                Instr::Return,
            ]);
        }
        (2, [ValType::I64, ValType::I64], ValType::I64) => {
            skeletons.push(vec![
                Instr::LocalGet { index: 0 },
                Instr::I64Const { value: 1 },
                Instr::I64Mul,
                Instr::LocalGet { index: 1 },
                Instr::I64Const { value: 1 },
                Instr::I64Mul,
                Instr::I64Add,
                Instr::I64Const { value: 0 },
                Instr::I64Add,
                Instr::Return,
            ]);
        }
        (2, [ValType::I32, ValType::I32], ValType::I64) => {
            for op in [Instr::I64Add, Instr::I64Sub, Instr::I64Mul] {
                skeletons.push(vec![
                    Instr::LocalGet { index: 0 },
                    Instr::I64ExtendI32S,
                    Instr::LocalGet { index: 1 },
                    Instr::I64ExtendI32S,
                    op,
                    Instr::Return,
                ]);
            }
        }
        (1, [ValType::F32], ValType::F32) => {
            // Direct linear OLS shortcut for `w0 * x + w1`
            let mut x_rows = Vec::with_capacity(cases.len());
            let mut y_vals = Vec::with_capacity(cases.len());
            let mut ok_lin = true;
            for c in cases {
                if let (Some(&ConcreteVal::F32(x)), ConcreteVal::F32(y)) =
                    (c.args.first(), c.expect)
                {
                    if x.is_finite() && y.is_finite() {
                        x_rows.push(vec![x, 1.0]);
                        y_vals.push(y);
                    } else {
                        ok_lin = false;
                    }
                } else {
                    ok_lin = false;
                }
            }
            if ok_lin {
                if let Some(w) = fit_f32_linear_constants(&x_rows, &y_vals) {
                    if w[0].is_finite() && w[1].is_finite() {
                        let m = mk_mod(vec![
                            Instr::LocalGet { index: 0 },
                            Instr::F32Const { value: w[0] },
                            Instr::F32Mul,
                            Instr::F32Const { value: w[1] },
                            Instr::F32Add,
                            Instr::Return,
                        ]);
                        if matches_all_cases(&m, cases) && is_valid_lowerable(&m) {
                            return Some(m);
                        }
                    }
                }
            }
            // Soft-clip `x / (c + abs(x))` and affine / ReLU / clamp templates
            skeletons.push(vec![
                Instr::LocalGet { index: 0 },
                Instr::F32Const { value: 1.0 },
                Instr::LocalGet { index: 0 },
                Instr::F32Abs,
                Instr::F32Add,
                Instr::F32Div,
                Instr::Return,
            ]);
            skeletons.push(vec![
                Instr::LocalGet { index: 0 },
                Instr::F32Const { value: 1.0 },
                Instr::F32Mul,
                Instr::F32Const { value: 0.0 },
                Instr::F32Add,
                Instr::Return,
            ]);
            skeletons.push(vec![
                Instr::LocalGet { index: 0 },
                Instr::F32Const { value: 0.0 },
                Instr::LocalGet { index: 0 },
                Instr::F32Const { value: 0.0 },
                Instr::F32Gt,
                Instr::Select,
                Instr::Return,
            ]);
        }
        (2, [ValType::F32, ValType::F32], ValType::F32) => {
            skeletons.push(vec![
                Instr::LocalGet { index: 0 },
                Instr::F32Const { value: 0.5 },
                Instr::F32Mul,
                Instr::LocalGet { index: 1 },
                Instr::F32Const { value: 0.5 },
                Instr::F32Mul,
                Instr::F32Add,
                Instr::Return,
            ]);
            skeletons.push(vec![
                Instr::LocalGet { index: 0 },
                Instr::LocalGet { index: 1 },
                Instr::LocalGet { index: 0 },
                Instr::LocalGet { index: 1 },
                Instr::F32Lt,
                Instr::Select,
                Instr::Return,
            ]);
        }
        _ => {}
    }

    for sk in skeletons {
        let m = mk_mod(sk);
        if let Some(solved) = repair_typed_candidate_constants(&m, cases) {
            return Some(solved);
        }
    }
    None
}

/// Kind of bounded structural region edit with safety checks (Issue #23 P1.2).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum StructuralEditKind {
    MoveAccumUpdateIntoPredicate,
    ReplaceDenominatorWithCheckedCount,
    RepairSameTypeHelperArgSwap,
}

/// Candidate produced by a single bounded structural region edit.
#[derive(Clone, Debug)]
pub struct StructuralEditCandidate {
    pub kind: StructuralEditKind,
    pub site_path: String,
    pub description: String,
    pub module: Module,
}

fn has_unknown_effects(instrs: &[Instr]) -> bool {
    for ins in instrs {
        match ins {
            Instr::I32Store { .. }
            | Instr::I32Store8 { .. }
            | Instr::I64Store { .. }
            | Instr::F32Store { .. }
            | Instr::CallLocal { .. }
            | Instr::CallImport { .. }
            | Instr::Br { .. }
            | Instr::BrIf { .. }
            | Instr::Return => return true,
            Instr::Block { body, .. } | Instr::Loop { body, .. } => {
                if has_unknown_effects(body) {
                    return true;
                }
            }
            Instr::IfElse {
                then_body,
                else_body,
                ..
            } if has_unknown_effects(then_body) || has_unknown_effects(else_body) => {
                return true;
            }
            _ => {}
        }
    }
    false
}

fn modifies_local(instrs: &[Instr], idx: u32) -> bool {
    for ins in instrs {
        match ins {
            Instr::LocalSet { index } if *index == idx => return true,
            Instr::Block { body, .. } | Instr::Loop { body, .. } if modifies_local(body, idx) => {
                return true;
            }
            Instr::IfElse {
                then_body,
                else_body,
                ..
            } if modifies_local(then_body, idx) || modifies_local(else_body, idx) => {
                return true;
            }
            _ => {}
        }
    }
    false
}

fn loop_induction_locals(loop_body: &[Instr]) -> BTreeSet<u32> {
    let mut ind = BTreeSet::new();
    for (i, ins) in loop_body.iter().enumerate() {
        if matches!(ins, Instr::BrIf { .. }) {
            let start = i.saturating_sub(3);
            for prev in &loop_body[start..i] {
                if let Instr::LocalGet { index } = prev {
                    ind.insert(*index);
                }
            }
        }
    }
    ind
}

fn local_type(module: &Module, index: u32) -> Option<ValType> {
    let idx = index as usize;
    let np = module.func.sig.params.len();
    if idx < np {
        Some(module.func.sig.params[idx])
    } else {
        module.func.locals.get(idx - np).copied()
    }
}

fn resolve_mut_slice_any<'a>(
    root: &'a mut Vec<Instr>,
    path: &[(usize, u8)],
) -> Option<&'a mut Vec<Instr>> {
    let mut cur = root;
    for &(idx, branch) in path {
        cur = match cur.get_mut(idx)? {
            Instr::Block { body, .. } | Instr::Loop { body, .. } => body,
            Instr::IfElse {
                then_body,
                else_body,
                ..
            } => {
                if branch == 2 {
                    else_body
                } else {
                    then_body
                }
            }
            _ => return None,
        };
    }
    Some(cur)
}

#[allow(clippy::too_many_arguments)]
fn collect_structural_edits_in_slice(
    root: &Module,
    body: &[Instr],
    path: &[(usize, u8)],
    site_prefix: &str,
    in_loop: bool,
    induction_locals: &BTreeSet<u32>,
    guard_checked_local: Option<u32>,
    out: &mut Vec<StructuralEditCandidate>,
) {
    for (i, ins) in body.iter().enumerate() {
        let cur_site = format!("{site_prefix}[{i}]");

        // 1. Move trailing accumulator update inside predicate `then_body`.
        if in_loop && i + 4 < body.len() {
            if let (
                Instr::IfElse {
                    result: None,
                    then_body,
                    else_body,
                },
                Instr::LocalGet { index: g_idx },
                Instr::I32Const { value: 1 },
                Instr::I32Add,
                Instr::LocalSet { index: s_idx },
            ) = (ins, &body[i + 1], &body[i + 2], &body[i + 3], &body[i + 4])
            {
                if g_idx == s_idx
                    && local_type(root, *s_idx) == Some(ValType::I32)
                    && !induction_locals.contains(s_idx)
                    && !has_unknown_effects(then_body)
                    && !has_unknown_effects(else_body)
                    && !modifies_local(then_body, *s_idx)
                    && !modifies_local(else_body, *s_idx)
                {
                    let mut cand = root.clone();
                    if let Some(parent) = resolve_mut_slice_any(&mut cand.func.body, path) {
                        let inc: Vec<Instr> = parent.drain(i + 1..i + 5).collect();
                        if let Some(Instr::IfElse { then_body: tb, .. }) = parent.get_mut(i) {
                            tb.extend(inc);
                        }
                        if is_valid_lowerable(&cand) {
                            out.push(StructuralEditCandidate {
                                kind: StructuralEditKind::MoveAccumUpdateIntoPredicate,
                                site_path: cur_site.clone(),
                                description: format!(
                                    "move local[{s_idx}] increment inside if_else.then_body"
                                ),
                                module: cand,
                            });
                        }
                    }
                }
            }
        }

        // 2. Replace division denominator with checked guard count local.
        if matches!(ins, Instr::I32DivS | Instr::I32DivU) && i >= 1 {
            if let (Some(guard_k), Instr::LocalGet { index: den_idx }) =
                (guard_checked_local, &body[i - 1])
            {
                if *den_idx != guard_k
                    && local_type(root, *den_idx) == Some(ValType::I32)
                    && local_type(root, guard_k) == Some(ValType::I32)
                {
                    let mut cand = root.clone();
                    if let Some(parent) = resolve_mut_slice_any(&mut cand.func.body, path) {
                        parent[i - 1] = Instr::LocalGet { index: guard_k };
                        if is_valid_lowerable(&cand) {
                            out.push(StructuralEditCandidate {
                                kind: StructuralEditKind::ReplaceDenominatorWithCheckedCount,
                                site_path: format!("{site_prefix}[{}]", i - 1),
                                description: format!(
                                    "replace divisor local[{den_idx}] with checked local[{guard_k}]"
                                ),
                                module: cand,
                            });
                        }
                    }
                }
            }
        }

        // 3. Repair same-type helper argument swap directly preceding `call_local`.
        if let Instr::CallLocal { index: h_idx } = ins {
            if i >= 2 {
                if let (Instr::LocalGet { index: a }, Instr::LocalGet { index: b }) =
                    (&body[i - 2], &body[i - 1])
                {
                    if a != b {
                        if let Some(helper) = root.helpers.get(*h_idx as usize) {
                            let hparams = &helper.sig.params;
                            if hparams.len() >= 2 {
                                let t_prev = hparams[hparams.len() - 2];
                                let t_last = hparams[hparams.len() - 1];
                                if t_prev == t_last
                                    && local_type(root, *a) == Some(t_last)
                                    && local_type(root, *b) == Some(t_last)
                                {
                                    let mut cand = root.clone();
                                    if let Some(parent) =
                                        resolve_mut_slice_any(&mut cand.func.body, path)
                                    {
                                        parent.swap(i - 2, i - 1);
                                        if is_valid_lowerable(&cand) {
                                            out.push(StructuralEditCandidate {
                                                kind: StructuralEditKind::RepairSameTypeHelperArgSwap,
                                                site_path: cur_site.clone(),
                                                description: format!(
                                                    "swap same-type helper[{h_idx}] args local[{a}] <-> local[{b}]"
                                                ),
                                                module: cand,
                                            });
                                        }
                                    }
                                }
                            }
                        }
                    }
                }
            }
        }

        match ins {
            Instr::Block { body: sub, .. } => {
                let mut next_path = path.to_vec();
                next_path.push((i, 0));
                collect_structural_edits_in_slice(
                    root,
                    sub,
                    &next_path,
                    &format!("{cur_site}.body"),
                    in_loop,
                    induction_locals,
                    guard_checked_local,
                    out,
                );
            }
            Instr::Loop { body: sub, .. } => {
                let mut next_path = path.to_vec();
                next_path.push((i, 0));
                let mut next_ind = induction_locals.clone();
                next_ind.extend(loop_induction_locals(sub));
                collect_structural_edits_in_slice(
                    root,
                    sub,
                    &next_path,
                    &format!("{cur_site}.body"),
                    true,
                    &next_ind,
                    guard_checked_local,
                    out,
                );
            }
            Instr::IfElse {
                then_body,
                else_body,
                ..
            } => {
                let mut then_guard = guard_checked_local;
                if i >= 3 {
                    if let (
                        Instr::LocalGet { index: k },
                        Instr::I32Const { value: 0 },
                        Instr::I32GtS | Instr::I32GtU | Instr::I32Ne,
                    ) = (&body[i - 3], &body[i - 2], &body[i - 1])
                    {
                        then_guard = Some(*k);
                    }
                }
                let mut then_path = path.to_vec();
                then_path.push((i, 1));
                collect_structural_edits_in_slice(
                    root,
                    then_body,
                    &then_path,
                    &format!("{cur_site}.then_body"),
                    in_loop,
                    induction_locals,
                    then_guard,
                    out,
                );
                let mut else_path = path.to_vec();
                else_path.push((i, 2));
                collect_structural_edits_in_slice(
                    root,
                    else_body,
                    &else_path,
                    &format!("{cur_site}.else_body"),
                    in_loop,
                    induction_locals,
                    guard_checked_local,
                    out,
                );
            }
            _ => {}
        }
    }
}

/// Generate bounded, dominance/type/effect/loop-progress-checked structural region edits.
pub fn generate_bounded_structural_edits(module: &Module) -> Vec<StructuralEditCandidate> {
    let mut out = Vec::new();
    if validate_module(module).is_err() {
        return out;
    }
    collect_structural_edits_in_slice(
        module,
        &module.func.body,
        &[],
        "body",
        false,
        &BTreeSet::new(),
        None,
        &mut out,
    );
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    fn mod_with(
        params: Vec<ValType>,
        result: ValType,
        mem: Option<u32>,
        body: Vec<Instr>,
    ) -> Module {
        Module {
            program_ir_version: PROGRAM_IR_VERSION,
            export_name: "run".to_string(),
            imports: Vec::new(),
            memory_pages: mem,
            helpers: Vec::new(),
            func: Func {
                sig: FuncSig {
                    params,
                    results: vec![result],
                },
                locals: Vec::new(),
                body,
            },
        }
    }

    #[test]
    fn repairs_arbitrary_f32_affine_constants() {
        let buggy = mod_with(
            vec![ValType::F32],
            ValType::F32,
            None,
            vec![
                Instr::LocalGet { index: 0 },
                Instr::F32Const { value: 1.0 },
                Instr::F32Mul,
                Instr::F32Const { value: 0.0 },
                Instr::F32Add,
                Instr::Return,
            ],
        );
        let cases = [-2.0f32, 0.0, 1.0, 4.0]
            .into_iter()
            .map(|x| TypedRepairCase {
                args: vec![ConcreteVal::F32(x)],
                expect: ConcreteVal::F32(0.35 * x + 1.25),
                init_mem: Vec::new(),
            })
            .collect::<Vec<_>>();
        let fixed = repair_typed_candidate_constants(&buggy, &cases).expect("repair f32");
        assert!(matches_all_cases(
            &fixed,
            &[TypedRepairCase {
                args: vec![ConcreteVal::F32(8.0)],
                expect: ConcreteVal::F32(0.35 * 8.0 + 1.25),
                init_mem: Vec::new(),
            }]
        ));
    }

    #[test]
    fn repairs_i32_to_i64_widening_overflow_bug() {
        // Buggy: (a + b) as i64 wraps at 32 bits
        let buggy = mod_with(
            vec![ValType::I32, ValType::I32],
            ValType::I64,
            None,
            vec![
                Instr::LocalGet { index: 0 },
                Instr::LocalGet { index: 1 },
                Instr::I32Add,
                Instr::I64ExtendI32S,
                Instr::Return,
            ],
        );
        let cases = vec![
            TypedRepairCase {
                args: vec![ConcreteVal::I32(-5), ConcreteVal::I32(12)],
                expect: ConcreteVal::I64(7),
                init_mem: Vec::new(),
            },
            TypedRepairCase {
                args: vec![
                    ConcreteVal::I32(2_000_000_000),
                    ConcreteVal::I32(1_500_000_000),
                ],
                expect: ConcreteVal::I64(3_500_000_000),
                init_mem: Vec::new(),
            },
        ];
        let fixed = repair_typed_candidate_structural(&buggy, &cases).expect("repair widening");
        assert!(matches_all_cases(
            &fixed,
            &[TypedRepairCase {
                args: vec![
                    ConcreteVal::I32(-2_000_000_000),
                    ConcreteVal::I32(-2_000_000_000),
                ],
                expect: ConcreteVal::I64(-4_000_000_000),
                init_mem: Vec::new(),
            }]
        ));
    }

    #[test]
    fn repairs_swapped_select_polarity_for_max_i64() {
        // Buggy computes min instead of max
        let buggy = mod_with(
            vec![ValType::I64, ValType::I64],
            ValType::I64,
            None,
            vec![
                Instr::LocalGet { index: 0 },
                Instr::LocalGet { index: 1 },
                Instr::LocalGet { index: 0 },
                Instr::LocalGet { index: 1 },
                Instr::I64LtS,
                Instr::Select,
                Instr::Return,
            ],
        );
        let cases = vec![
            TypedRepairCase {
                args: vec![ConcreteVal::I64(-10), ConcreteVal::I64(25)],
                expect: ConcreteVal::I64(25),
                init_mem: Vec::new(),
            },
            TypedRepairCase {
                args: vec![ConcreteVal::I64(100), ConcreteVal::I64(-3)],
                expect: ConcreteVal::I64(100),
                init_mem: Vec::new(),
            },
        ];
        let fixed = repair_typed_candidate_structural(&buggy, &cases).expect("repair select");
        assert!(matches_all_cases(&fixed, &cases));
    }

    #[test]
    fn repairs_memory_offset_off_by_four() {
        let buggy = mod_with(
            vec![ValType::I32],
            ValType::I32,
            Some(1),
            vec![
                Instr::LocalGet { index: 0 },
                Instr::I32Load { offset: 0 },
                Instr::Return,
            ],
        );
        let mut mem = vec![0u8; 32];
        mem[0..4].copy_from_slice(&11i32.to_le_bytes());
        mem[4..8].copy_from_slice(&42i32.to_le_bytes());
        let cases = vec![TypedRepairCase {
            args: vec![ConcreteVal::I32(0)],
            expect: ConcreteVal::I32(42),
            init_mem: mem,
        }];
        let fixed = repair_typed_candidate_structural(&buggy, &cases).expect("repair offset");
        assert!(matches_all_cases(&fixed, &cases));
    }

    #[test]
    fn synthesizes_f32_soft_clip_with_arbitrary_denominator_constant() {
        let sig = FuncSig {
            params: vec![ValType::F32],
            results: vec![ValType::F32],
        };
        let cases = [-4.0f32, 0.0, 2.0, 6.0]
            .into_iter()
            .map(|x| TypedRepairCase {
                args: vec![ConcreteVal::F32(x)],
                expect: ConcreteVal::F32(x / (2.0 + x.abs())),
                init_mem: Vec::new(),
            })
            .collect::<Vec<_>>();
        let m = synthesize_typed_flexible_constants(&sig, &cases, "run").expect("soft clip");
        assert!(matches_all_cases(
            &m,
            &[TypedRepairCase {
                args: vec![ConcreteVal::F32(-6.0)],
                expect: ConcreteVal::F32(-6.0 / (2.0 + 6.0)),
                init_mem: Vec::new(),
            }]
        ));
    }

    #[test]
    fn repairs_memory_i32_suffix_and_f32_clamp_abs_wraps() {
        // mem[0] + mem[4] missing `+ mem[4]` suffix
        let buggy_mem = mod_with(
            vec![ValType::I32],
            ValType::I32,
            Some(1),
            vec![
                Instr::LocalGet { index: 0 },
                Instr::I32Load { offset: 0 },
                Instr::Return,
            ],
        );
        let mut mem = vec![0u8; 32];
        mem[0..4].copy_from_slice(&10i32.to_le_bytes());
        mem[4..8].copy_from_slice(&25i32.to_le_bytes());
        let mem_cases = vec![TypedRepairCase {
            args: vec![ConcreteVal::I32(0)],
            expect: ConcreteVal::I32(35),
            init_mem: mem,
        }];
        let repaired_mem =
            repair_typed_candidate_structural(&buggy_mem, &mem_cases).expect("repair mem suffix");
        assert!(matches_all_cases(&repaired_mem, &mem_cases));

        // abs(a - b) missing F32Abs wrap, and max(0.0, a - b) zero-clamp wrap
        let buggy_f32 = mod_with(
            vec![ValType::F32, ValType::F32],
            ValType::F32,
            None,
            vec![
                Instr::LocalGet { index: 0 },
                Instr::LocalGet { index: 1 },
                Instr::F32Sub,
                Instr::Return,
            ],
        );
        let abs_cases = vec![
            TypedRepairCase {
                args: vec![ConcreteVal::F32(1.0), ConcreteVal::F32(4.0)],
                expect: ConcreteVal::F32(3.0),
                init_mem: Vec::new(),
            },
            TypedRepairCase {
                args: vec![ConcreteVal::F32(5.0), ConcreteVal::F32(2.0)],
                expect: ConcreteVal::F32(3.0),
                init_mem: Vec::new(),
            },
        ];
        let repaired_abs =
            repair_typed_candidate_structural(&buggy_f32, &abs_cases).expect("repair f32 abs");
        assert!(matches_all_cases(&repaired_abs, &abs_cases));

        let clamp_cases = vec![
            TypedRepairCase {
                args: vec![ConcreteVal::F32(1.0), ConcreteVal::F32(4.0)],
                expect: ConcreteVal::F32(0.0),
                init_mem: Vec::new(),
            },
            TypedRepairCase {
                args: vec![ConcreteVal::F32(5.0), ConcreteVal::F32(2.0)],
                expect: ConcreteVal::F32(3.0),
                init_mem: Vec::new(),
            },
        ];
        let repaired_clamp =
            repair_typed_candidate_structural(&buggy_f32, &clamp_cases).expect("repair f32 clamp");
        assert!(matches_all_cases(&repaired_clamp, &clamp_cases));
    }

    #[test]
    fn bounded_structural_edit_moves_accum_inside_predicate_and_rejects_unsafe() {
        // Safe: local 2 (`count`) is incremented unconditionally right after `if_else` inside loop.
        let safe_mod = Module {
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
                locals: vec![ValType::I32, ValType::I32], // 1=i, 2=count
                body: vec![
                    Instr::Block {
                        result: None,
                        body: vec![Instr::Loop {
                            result: None,
                            body: vec![
                                Instr::LocalGet { index: 1 },
                                Instr::LocalGet { index: 0 },
                                Instr::I32GeS,
                                Instr::BrIf { depth: 1 },
                                Instr::LocalGet { index: 1 },
                                Instr::I32Const { value: 1 },
                                Instr::I32And,
                                Instr::IfElse {
                                    result: None,
                                    then_body: vec![],
                                    else_body: vec![],
                                },
                                Instr::LocalGet { index: 2 },
                                Instr::I32Const { value: 1 },
                                Instr::I32Add,
                                Instr::LocalSet { index: 2 },
                                Instr::LocalGet { index: 1 },
                                Instr::I32Const { value: 1 },
                                Instr::I32Add,
                                Instr::LocalSet { index: 1 },
                                Instr::I32Const { value: 1 },
                                Instr::BrIf { depth: 0 },
                            ],
                        }],
                    },
                    Instr::LocalGet { index: 2 },
                    Instr::Return,
                ],
            },
        };
        let edits = generate_bounded_structural_edits(&safe_mod);
        let mv = edits
            .iter()
            .find(|e| e.kind == StructuralEditKind::MoveAccumUpdateIntoPredicate)
            .expect("expected move-accum edit");
        assert!(matches_all_cases(
            &mv.module,
            &[TypedRepairCase {
                args: vec![ConcreteVal::I32(6)],
                expect: ConcreteVal::I32(3),
                init_mem: Vec::new(),
            }]
        ));

        // Unsafe: moving loop induction local 1 must be rejected!
        let mut ind_mod = safe_mod.clone();
        if let Instr::Block { body, .. } = &mut ind_mod.func.body[0] {
            if let Instr::Loop { body: lbody, .. } = &mut body[0] {
                lbody.drain(8..12); // remove count++ so i++ sits directly after if_else
            }
        }
        let ind_edits = generate_bounded_structural_edits(&ind_mod);
        assert!(ind_edits
            .iter()
            .all(|e| e.kind != StructuralEditKind::MoveAccumUpdateIntoPredicate));

        // Unsafe: moving across unknown effect (`I32Store`) inside `then_body` must be rejected!
        let mut eff_mod = safe_mod.clone();
        eff_mod.memory_pages = Some(1);
        if let Instr::Block { body, .. } = &mut eff_mod.func.body[0] {
            if let Instr::Loop { body: lbody, .. } = &mut body[0] {
                if let Instr::IfElse { then_body, .. } = &mut lbody[7] {
                    then_body.push(Instr::I32Const { value: 0 });
                    then_body.push(Instr::I32Const { value: 1 });
                    then_body.push(Instr::I32Store { offset: 0 });
                }
            }
        }
        let eff_edits = generate_bounded_structural_edits(&eff_mod);
        assert!(eff_edits
            .iter()
            .all(|e| e.kind != StructuralEditKind::MoveAccumUpdateIntoPredicate));

        // Unsafe: moving count++ when then_body already writes count must be rejected!
        let mut w_mod = safe_mod.clone();
        if let Instr::Block { body, .. } = &mut w_mod.func.body[0] {
            if let Instr::Loop { body: lbody, .. } = &mut body[0] {
                if let Instr::IfElse { then_body, .. } = &mut lbody[7] {
                    then_body.push(Instr::I32Const { value: 9 });
                    then_body.push(Instr::LocalSet { index: 2 });
                }
            }
        }
        let w_edits = generate_bounded_structural_edits(&w_mod);
        assert!(w_edits
            .iter()
            .all(|e| e.kind != StructuralEditKind::MoveAccumUpdateIntoPredicate));
    }

    #[test]
    fn bounded_structural_edit_replaces_checked_denominator_only_when_guarded() {
        let guarded = Module {
            program_ir_version: PROGRAM_IR_VERSION,
            export_name: "run".into(),
            imports: vec![],
            memory_pages: None,
            helpers: vec![],
            func: Func {
                sig: FuncSig {
                    params: vec![ValType::I32, ValType::I32, ValType::I32], // sum, len, count
                    results: vec![ValType::I32],
                },
                locals: vec![],
                body: vec![
                    Instr::LocalGet { index: 2 },
                    Instr::I32Const { value: 0 },
                    Instr::I32GtS,
                    Instr::IfElse {
                        result: Some(ValType::I32),
                        then_body: vec![
                            Instr::LocalGet { index: 0 },
                            Instr::LocalGet { index: 1 },
                            Instr::I32DivS,
                        ],
                        else_body: vec![Instr::I32Const { value: 0 }],
                    },
                    Instr::Return,
                ],
            },
        };
        let edits = generate_bounded_structural_edits(&guarded);
        let div_ed = edits
            .iter()
            .find(|e| e.kind == StructuralEditKind::ReplaceDenominatorWithCheckedCount)
            .expect("expected checked-denominator edit");
        assert!(matches_all_cases(
            &div_ed.module,
            &[TypedRepairCase {
                args: vec![
                    ConcreteVal::I32(8),
                    ConcreteVal::I32(3),
                    ConcreteVal::I32(2),
                ],
                expect: ConcreteVal::I32(4),
                init_mem: Vec::new(),
            }]
        ));

        // Unguarded division has no checked guard local -> must NOT emit replacement.
        let unguarded = mod_with(
            vec![ValType::I32, ValType::I32],
            ValType::I32,
            None,
            vec![
                Instr::LocalGet { index: 0 },
                Instr::LocalGet { index: 1 },
                Instr::I32DivS,
                Instr::Return,
            ],
        );
        assert!(generate_bounded_structural_edits(&unguarded).is_empty());

        // `I32Ne` zero guard matches Python parity and must emit checked-denominator edit.
        let mut ne_guarded = guarded.clone();
        ne_guarded.func.body[2] = Instr::I32Ne;
        assert!(generate_bounded_structural_edits(&ne_guarded)
            .iter()
            .any(|e| e.kind == StructuralEditKind::ReplaceDenominatorWithCheckedCount));
    }

    #[test]
    fn bounded_structural_edit_swaps_same_type_helper_args_and_rejects_mismatched_types() {
        let same_type = Module {
            program_ir_version: PROGRAM_IR_VERSION,
            export_name: "run".into(),
            imports: vec![],
            memory_pages: None,
            helpers: vec![Func {
                sig: FuncSig {
                    params: vec![ValType::I32, ValType::I32],
                    results: vec![ValType::I32],
                },
                locals: vec![],
                body: vec![
                    Instr::LocalGet { index: 0 },
                    Instr::LocalGet { index: 1 },
                    Instr::I32Sub,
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
                    Instr::LocalGet { index: 1 },
                    Instr::LocalGet { index: 0 },
                    Instr::CallLocal { index: 0 },
                    Instr::Return,
                ],
            },
        };
        let edits = generate_bounded_structural_edits(&same_type);
        let sw = edits
            .iter()
            .find(|e| e.kind == StructuralEditKind::RepairSameTypeHelperArgSwap)
            .expect("expected same-type arg swap");
        assert!(matches_all_cases(
            &sw.module,
            &[TypedRepairCase {
                args: vec![ConcreteVal::I32(10), ConcreteVal::I32(3)],
                expect: ConcreteVal::I32(7),
                init_mem: Vec::new(),
            }]
        ));

        // Mismatched helper arg types (i32, i64) -> must NOT emit swap!
        let mixed_type = Module {
            program_ir_version: PROGRAM_IR_VERSION,
            export_name: "run".into(),
            imports: vec![],
            memory_pages: None,
            helpers: vec![Func {
                sig: FuncSig {
                    params: vec![ValType::I32, ValType::I64],
                    results: vec![ValType::I64],
                },
                locals: vec![],
                body: vec![
                    Instr::LocalGet { index: 0 },
                    Instr::I64ExtendI32S,
                    Instr::LocalGet { index: 1 },
                    Instr::I64Add,
                    Instr::Return,
                ],
            }],
            func: Func {
                sig: FuncSig {
                    params: vec![ValType::I32, ValType::I64],
                    results: vec![ValType::I64],
                },
                locals: vec![],
                body: vec![
                    Instr::LocalGet { index: 0 },
                    Instr::LocalGet { index: 1 },
                    Instr::CallLocal { index: 0 },
                    Instr::Return,
                ],
            },
        };
        assert!(generate_bounded_structural_edits(&mixed_type).is_empty());
    }
}
