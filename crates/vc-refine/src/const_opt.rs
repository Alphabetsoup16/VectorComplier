//! Flexible arbitrary-constant synthesis beyond fixed token-table immediates.
//!
//! Preserves 100% compatibility with the 31-token `vc-ir` vocabulary while solving for
//! arbitrary 32-bit integer constants (`I32Const`) and floating-point coefficients (`F32Const`)
//! via I/O residual inversion, exact integer linear regression, bitmask/shift deduction, and
//! multi-slot coordinate search over latent/CEM skeleton programs.

use std::collections::BTreeSet;

use vc_ir::{validate_module, Func, FuncSig, Instr, Module, ValType, PROGRAM_IR_VERSION};
use vc_lower_wasm::lower_module;
use vc_verify::{CompiledModule, Limits};

use crate::{canonicalize_module, EGraphConfig};

const MAX_CANDIDATE_CONSTS: usize = 96;

#[derive(Clone, Debug, PartialEq, Eq)]
struct StackEvalError;

/// Fast stack-machine evaluator for pure scalar `i32` IR bodies (no allocation when small).
fn eval_i32_body_fast(body: &[Instr], args: &[i32]) -> Result<i32, StackEvalError> {
    let mut stack: [i32; 64] = [0; 64];
    let mut sp = 0usize;
    let mut locals: [i32; 16] = [0; 16];
    let n_copy = args.len().min(locals.len());
    locals[..n_copy].copy_from_slice(&args[..n_copy]);

    for instr in body {
        match instr {
            Instr::I32Const { value } => {
                if sp >= stack.len() {
                    return Err(StackEvalError);
                }
                stack[sp] = *value;
                sp += 1;
            }
            Instr::LocalGet { index } => {
                let idx = *index as usize;
                if idx >= locals.len() || sp >= stack.len() {
                    return Err(StackEvalError);
                }
                stack[sp] = locals[idx];
                sp += 1;
            }
            Instr::LocalSet { index } => {
                let idx = *index as usize;
                if sp == 0 || idx >= locals.len() {
                    return Err(StackEvalError);
                }
                sp -= 1;
                locals[idx] = stack[sp];
            }
            Instr::I32Add
            | Instr::I32Sub
            | Instr::I32Mul
            | Instr::I32And
            | Instr::I32Or
            | Instr::I32Xor
            | Instr::I32Shl
            | Instr::I32ShrS
            | Instr::I32Eq
            | Instr::I32LtS
            | Instr::I32GtS => {
                if sp < 2 {
                    return Err(StackEvalError);
                }
                let b = stack[sp - 1];
                let a = stack[sp - 2];
                let res = match instr {
                    Instr::I32Add => a.wrapping_add(b),
                    Instr::I32Sub => a.wrapping_sub(b),
                    Instr::I32Mul => a.wrapping_mul(b),
                    Instr::I32And => a & b,
                    Instr::I32Or => a | b,
                    Instr::I32Xor => a ^ b,
                    Instr::I32Shl => a.wrapping_shl(b as u32),
                    Instr::I32ShrS => a.wrapping_shr(b as u32),
                    Instr::I32Eq => i32::from(a == b),
                    Instr::I32LtS => i32::from(a < b),
                    Instr::I32GtS => i32::from(a > b),
                    _ => unreachable!(),
                };
                stack[sp - 2] = res;
                sp -= 1;
            }
            Instr::I32Eqz => {
                if sp == 0 {
                    return Err(StackEvalError);
                }
                stack[sp - 1] = i32::from(stack[sp - 1] == 0);
            }
            Instr::Select => {
                if sp < 3 {
                    return Err(StackEvalError);
                }
                let c = stack[sp - 1];
                let v2 = stack[sp - 2];
                let v1 = stack[sp - 3];
                stack[sp - 3] = if c != 0 { v1 } else { v2 };
                sp -= 2;
            }
            Instr::Drop => {
                if sp == 0 {
                    return Err(StackEvalError);
                }
                sp -= 1;
            }
            Instr::Return => break,
            _ => return Err(StackEvalError),
        }
    }
    if sp == 1 {
        Ok(stack[0])
    } else {
        Err(StackEvalError)
    }
}

fn body_matches_all(body: &[Instr], cases: &[(&[i32], i32)]) -> bool {
    cases
        .iter()
        .all(|(args, expect)| eval_i32_body_fast(body, args) == Ok(*expect))
}

/// Extract informative candidate 32-bit constants directly from I/O observations.
pub fn extract_candidate_i32_constants(cases: &[(&[i32], i32)]) -> Vec<i32> {
    let mut primary = BTreeSet::new();
    let mut secondary = BTreeSet::new();
    // Standard anchors + small shifts + common byte/word masks
    for c in [
        0, 1, 2, -1, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 15, 16, 24, 31, 32, 42, 64, 99, 100, 127,
        128, 255, 256, 1000, 1024, 0xFFFF,
    ] {
        primary.insert(c);
    }

    // Finite-difference affine inference on 1-arg or 2-arg cases first
    if let Some((a0, y0)) = cases.first() {
        let arity = a0.len();
        if arity == 1 {
            for (aj, yj) in cases.iter().skip(1) {
                let dx = i64::from(aj[0]) - i64::from(a0[0]);
                let dy = i64::from(*yj) - i64::from(*y0);
                if dx != 0 && dy % dx == 0 {
                    if let Ok(slope) = i32::try_from(dy / dx) {
                        primary.insert(slope);
                        let b = i64::from(*y0) - i64::from(slope) * i64::from(a0[0]);
                        if let Ok(b32) = i32::try_from(b) {
                            primary.insert(b32);
                        }
                    }
                }
            }
        } else if arity == 2 {
            // Try solving any triples of points for `c0*x + c1*y + c2`
            if let Some((c0, c1, c2)) = solve_2d_affine_i32(cases) {
                primary.insert(c0);
                primary.insert(c1);
                primary.insert(c2);
            }
        }
    }

    for (args, y) in cases {
        primary.insert(*y);
        primary.insert(y.wrapping_neg());
        for &a in *args {
            primary.insert(y.wrapping_sub(a));
            primary.insert(a.wrapping_sub(*y));
            primary.insert(y.wrapping_add(a));
            primary.insert(*y ^ a);
            if a != 0 && a != -1 && y.wrapping_rem(a) == 0 {
                primary.insert(y.wrapping_div(a));
            }
            // Fixed-point `(a * mul) >> s` candidates belong in secondary tier so they
            // never evict exact differences/XORs from the candidate cap.
            for s in [4u32, 6, 8, 10, 12, 16] {
                if a > 0 {
                    let scaled = i64::from(*y) << s;
                    let q = scaled / i64::from(a);
                    if let Ok(q32) = i32::try_from(q) {
                        for d in [-1i32, 0, 1] {
                            secondary.insert(q32.wrapping_add(d));
                        }
                    }
                }
            }
        }
        secondary.insert(y.wrapping_add(1));
        secondary.insert(y.wrapping_sub(1));
    }

    let mut out: Vec<i32> = primary.iter().copied().collect();
    out.sort_by_key(|&v| (i64::from(v).abs(), v));
    for v in secondary {
        if out.len() >= MAX_CANDIDATE_CONSTS {
            break;
        }
        if !primary.contains(&v) {
            out.push(v);
        }
    }
    out.truncate(MAX_CANDIDATE_CONSTS);
    out
}

/// Exact integer Gaussian solver for `y = c0*x0 + c1*x1 + c2`.
fn solve_2d_affine_i32(cases: &[(&[i32], i32)]) -> Option<(i32, i32, i32)> {
    if cases.len() < 3 {
        return None;
    }
    let n = cases.len().min(8);
    for i in 0..n {
        for j in (i + 1)..n {
            for k in (j + 1)..n {
                let (p0, y0) = (cases[i].0, i128::from(cases[i].1));
                let (p1, y1) = (cases[j].0, i128::from(cases[j].1));
                let (p2, y2) = (cases[k].0, i128::from(cases[k].1));
                if p0.len() != 2 || p1.len() != 2 || p2.len() != 2 {
                    continue;
                }
                let (x0, u0) = (i128::from(p0[0]), i128::from(p0[1]));
                let (x1, u1) = (i128::from(p1[0]), i128::from(p1[1]));
                let (x2, u2) = (i128::from(p2[0]), i128::from(p2[1]));

                let dx1 = x1 - x0;
                let du1 = u1 - u0;
                let dy1 = y1 - y0;
                let dx2 = x2 - x0;
                let du2 = u2 - u0;
                let dy2 = y2 - y0;

                let det = dx1 * du2 - dx2 * du1;
                if det == 0 {
                    continue;
                }
                let num_a = dy1 * du2 - dy2 * du1;
                let num_b = dx1 * dy2 - dx2 * dy1;
                if num_a % det != 0 || num_b % det != 0 {
                    continue;
                }
                let a = i32::try_from(num_a / det).ok()?;
                let b = i32::try_from(num_b / det).ok()?;
                let c = i32::try_from(y0 - i128::from(a) * x0 - i128::from(b) * u0).ok()?;
                let ok_all = cases.iter().all(|(args, expect)| {
                    args.len() == 2
                        && a.wrapping_mul(args[0])
                            .wrapping_add(b.wrapping_mul(args[1]))
                            .wrapping_add(c)
                            == *expect
                });
                if ok_all {
                    return Some((a, b, c));
                }
            }
        }
    }
    None
}

fn direct_template_skeletons(num_params: usize) -> Vec<Vec<Instr>> {
    let mut skels = Vec::new();
    match num_params {
        0 => {
            skels.push(vec![Instr::I32Const { value: 0 }, Instr::Return]);
        }
        1 => {
            // 1-const templates: x + c, c - x, x ^ c, x & c, x * c
            for op in [
                Instr::I32Add,
                Instr::I32Xor,
                Instr::I32And,
                Instr::I32Or,
                Instr::I32Mul,
            ] {
                skels.push(vec![
                    Instr::LocalGet { index: 0 },
                    Instr::I32Const { value: 0 },
                    op,
                    Instr::Return,
                ]);
            }
            skels.push(vec![
                Instr::I32Const { value: 0 },
                Instr::LocalGet { index: 0 },
                Instr::I32Sub,
                Instr::Return,
            ]);
            // Exact 1-arg affine: a*x + b
            skels.push(vec![
                Instr::LocalGet { index: 0 },
                Instr::I32Const { value: 1 },
                Instr::I32Mul,
                Instr::I32Const { value: 0 },
                Instr::I32Add,
                Instr::Return,
            ]);
        }
        2 => {
            // 2-arg linear combination: a*x + b*y + c
            skels.push(vec![
                Instr::LocalGet { index: 0 },
                Instr::I32Const { value: 1 },
                Instr::I32Mul,
                Instr::LocalGet { index: 1 },
                Instr::I32Const { value: 1 },
                Instr::I32Mul,
                Instr::I32Add,
                Instr::I32Const { value: 0 },
                Instr::I32Add,
                Instr::Return,
            ]);
            // (x op y) + c, (x op y) ^ c
            for op1 in [Instr::I32Add, Instr::I32Sub, Instr::I32Mul, Instr::I32Xor] {
                for op2 in [Instr::I32Add, Instr::I32Xor] {
                    skels.push(vec![
                        Instr::LocalGet { index: 0 },
                        Instr::LocalGet { index: 1 },
                        op1.clone(),
                        Instr::I32Const { value: 0 },
                        op2,
                        Instr::Return,
                    ]);
                }
            }
        }
        _ => {}
    }
    skels
}

/// Multi-constant non-linear shift/mask templates tried only after parameter-free bit-twiddle DAGs,
/// preventing spurious fixed-point overfitting (`((x * a) + b) >> s`) on under-constrained bit-twiddles.
fn nonlinear_multi_const_skeletons(num_params: usize) -> Vec<Vec<Instr>> {
    if num_params != 1 {
        return Vec::new();
    }
    vec![
        // (x * a) >> s
        vec![
            Instr::LocalGet { index: 0 },
            Instr::I32Const { value: 1 },
            Instr::I32Mul,
            Instr::I32Const { value: 0 },
            Instr::I32ShrS,
            Instr::Return,
        ],
        // (x & mask) + bias
        vec![
            Instr::LocalGet { index: 0 },
            Instr::I32Const { value: 0 },
            Instr::I32And,
            Instr::I32Const { value: 0 },
            Instr::I32Add,
            Instr::Return,
        ],
        // (x ^ c1) + c2
        vec![
            Instr::LocalGet { index: 0 },
            Instr::I32Const { value: 0 },
            Instr::I32Xor,
            Instr::I32Const { value: 0 },
            Instr::I32Add,
            Instr::Return,
        ],
        // 3-const fixed-point affine: ((x * a) + b) >> s
        vec![
            Instr::LocalGet { index: 0 },
            Instr::I32Const { value: 1 },
            Instr::I32Mul,
            Instr::I32Const { value: 0 },
            Instr::I32Add,
            Instr::I32Const { value: 0 },
            Instr::I32ShrS,
            Instr::Return,
        ],
    ]
}

fn solve_const_slots_in_body(
    template: &[Instr],
    cases: &[(&[i32], i32)],
    candidates: &[i32],
) -> Option<Vec<Instr>> {
    let slot_indices: Vec<usize> = template
        .iter()
        .enumerate()
        .filter_map(|(i, ins)| matches!(ins, Instr::I32Const { .. }).then_some(i))
        .collect();

    if slot_indices.is_empty() {
        return body_matches_all(template, cases).then(|| template.to_vec());
    }

    let mut body = template.to_vec();
    if body_matches_all(&body, cases) {
        return Some(body);
    }

    if slot_indices.len() == 1 {
        let s0 = slot_indices[0];
        for &c in candidates {
            body[s0] = Instr::I32Const { value: c };
            if body_matches_all(&body, cases) {
                return Some(body);
            }
        }
        return None;
    }

    if slot_indices.len() == 2 {
        let (s0, s1) = (slot_indices[0], slot_indices[1]);
        // Prioritize algebraic 2-slot shortcuts when last op before Return is `I32Add` / `I32Sub` / `I32Xor`.
        let tail_op = template.len().checked_sub(2).map(|i| &template[i]);
        let search_limit = candidates.len().min(64);
        let focus = &candidates[..search_limit];
        for &c0 in focus {
            body[s0] = Instr::I32Const { value: c0 };
            // Fast 1-pass residual deduction when `s1` feeds directly into the final binary op!
            if s1 == template.len().saturating_sub(3) {
                if let Some(op) = tail_op {
                    // Evaluate prefix up to s1 on case 0 to recover c1 directly when invertible.
                    let mut prefix_only = body[..s1].to_vec();
                    prefix_only.push(Instr::Return);
                    if let Ok(base0) = eval_i32_body_fast(&prefix_only, cases[0].0) {
                        let y0 = cases[0].1;
                        let inferred = match op {
                            Instr::I32Add => Some(y0.wrapping_sub(base0)),
                            Instr::I32Sub => Some(base0.wrapping_sub(y0)),
                            Instr::I32Xor => Some(y0 ^ base0),
                            _ => None,
                        };
                        if let Some(c1) = inferred {
                            body[s1] = Instr::I32Const { value: c1 };
                            if body_matches_all(&body, cases) {
                                return Some(body);
                            }
                        }
                    }
                }
            }
            for &c1 in focus {
                body[s1] = Instr::I32Const { value: c1 };
                if body_matches_all(&body, cases) {
                    return Some(body);
                }
            }
        }
        return None;
    }

    // 3+ constant slots (e.g. `(x * mul + add) >> shift` or `a*x + b*y + c`):
    let small_focus = &candidates[..candidates.len().min(28)];
    let s_last = slot_indices[slot_indices.len() - 1];
    // For 3 slots: iterate first two over focused set + deduce/try 3rd.
    if slot_indices.len() == 3 {
        let (s0, s1, s2) = (slot_indices[0], slot_indices[1], slot_indices[2]);
        let small3 = &candidates[..candidates.len().min(18)];
        for &c0 in small_focus {
            body[s0] = Instr::I32Const { value: c0 };
            for &c1 in small3 {
                body[s1] = Instr::I32Const { value: c1 };
                for &c2 in small3 {
                    body[s2] = Instr::I32Const { value: c2 };
                    if body_matches_all(&body, cases) {
                        return Some(body);
                    }
                }
            }
        }
    } else {
        for &cl in small_focus {
            body[s_last] = Instr::I32Const { value: cl };
            if body_matches_all(&body, cases) {
                return Some(body);
            }
        }
    }

    None
}

fn build_module(num_params: usize, body: Vec<Instr>, export_name: &str) -> Module {
    Module {
        program_ir_version: PROGRAM_IR_VERSION,
        export_name: export_name.to_string(),
        imports: vec![],
        memory_pages: None,
        helpers: vec![],
        func: Func {
            sig: FuncSig {
                params: vec![ValType::I32; num_params],
                results: vec![ValType::I32],
            },
            locals: vec![],
            body,
        },
    }
}

fn confirm_wasm(module: &Module, cases: &[(&[i32], i32)]) -> bool {
    if validate_module(module).is_err() {
        return false;
    }
    let Ok(wasm) = lower_module(module) else {
        return false;
    };
    let Ok(compiled) = CompiledModule::new(&wasm) else {
        return false;
    };
    let Ok(mut sess) = compiled.prepare_invoke(&module.export_name) else {
        return false;
    };
    let lim = Limits {
        fuel: 50_000,
        max_wall_ms: None,
    };
    cases
        .iter()
        .all(|(args, expect)| sess.invoke_i32_return(args, lim).ok() == Some(*expect))
}

/// Synthesize a canonical Program IR v2 [`Module`] allowing arbitrary 32-bit `I32Const` values.
///
/// Tries exact 1-D / 2-D affine closed-form deduction first, then constant-slot solving over
/// both caller-provided CEM `skeletons` and compact algebraic templates, verifying every
/// candidate end-to-end through Wasmtime and canonicalizing with `token_vocab_only: false`.
pub fn synthesize_with_flexible_constants(
    num_params: usize,
    skeletons: &[Module],
    cases: &[(&[i32], i32)],
    export_name: &str,
) -> Option<Module> {
    if cases.is_empty() {
        return None;
    }

    // Fast path: 2-arg exact integer affine `(c0*x + c1*y + c2)`
    if num_params == 2 {
        if let Some((c0, c1, c2)) = solve_2d_affine_i32(cases) {
            let body = vec![
                Instr::LocalGet { index: 0 },
                Instr::I32Const { value: c0 },
                Instr::I32Mul,
                Instr::LocalGet { index: 1 },
                Instr::I32Const { value: c1 },
                Instr::I32Mul,
                Instr::I32Add,
                Instr::I32Const { value: c2 },
                Instr::I32Add,
                Instr::Return,
            ];
            let cand = build_module(2, body, export_name);
            let canon = canonicalize_module(
                &cand,
                EGraphConfig {
                    token_vocab_only: false,
                    ..EGraphConfig::default()
                },
            )
            .map_or(cand, |r| r.module);
            if confirm_wasm(&canon, cases) {
                return Some(canon);
            }
        }
    }

    let candidates = extract_candidate_i32_constants(cases);

    // Search caller skeletons (CEM top-k), then structural algebraic skeletons.
    let mut all_bodies: Vec<Vec<Instr>> = skeletons
        .iter()
        .filter(|m| m.imports.is_empty() && m.helpers.is_empty() && m.func.locals.is_empty())
        .map(|m| m.func.body.clone())
        .collect();
    all_bodies.extend(direct_template_skeletons(num_params));

    for skel in &all_bodies {
        if let Some(body) = solve_const_slots_in_body(skel, cases, &candidates) {
            let cand = build_module(num_params, body, export_name);
            let canon = canonicalize_or_self(&cand);
            if confirm_wasm(&canon, cases) {
                return Some(canon);
            }
        }
    }

    if num_params == 1 {
        if let Some(mod_xor_add) = solve_masked_xor_add_1d(cases, export_name) {
            return Some(mod_xor_add);
        }
    }

    if (1..=3).contains(&num_params) {
        if let Some(mod_dag) = synthesize_bittwiddle_dag(num_params, cases, export_name) {
            return Some(mod_dag);
        }
    }

    for skel in nonlinear_multi_const_skeletons(num_params) {
        if let Some(body) = solve_const_slots_in_body(&skel, cases, &candidates) {
            let cand = build_module(num_params, body, export_name);
            let canon = canonicalize_or_self(&cand);
            if confirm_wasm(&canon, cases) {
                return Some(canon);
            }
        }
    }

    None
}

fn canonicalize_or_self(cand: &Module) -> Module {
    canonicalize_module(
        cand,
        EGraphConfig {
            token_vocab_only: false,
            ..EGraphConfig::default()
        },
    )
    .map_or_else(|_| cand.clone(), |r| r.module)
}

/// Validate/repair a caller-supplied candidate [`Module`] against concrete `(args, expect)` cases.
///
/// First tests the candidate verbatim; if it fails, attempts constant-slot repair over its exact
/// instruction skeleton, then canonicalizes and confirms every case in Wasmtime.
pub fn repair_candidate_constants(candidate: &Module, cases: &[(&[i32], i32)]) -> Option<Module> {
    if cases.is_empty() || validate_module(candidate).is_err() {
        return None;
    }
    if confirm_wasm(candidate, cases) {
        let canon = canonicalize_or_self(candidate);
        if confirm_wasm(&canon, cases) {
            return Some(canon);
        }
        return Some(candidate.clone());
    }
    if !candidate.imports.is_empty()
        || !candidate.helpers.is_empty()
        || !candidate.func.locals.is_empty()
        || candidate.func.sig.results != [ValType::I32]
    {
        return None;
    }
    let num_params = candidate.func.sig.params.len();
    let mut cands = extract_candidate_i32_constants(cases);
    for ins in &candidate.func.body {
        if let Instr::I32Const { value } = ins {
            if !cands.contains(value) {
                cands.push(*value);
            }
        }
    }
    let repaired = solve_const_slots_in_body(&candidate.func.body, cases, &cands)?;
    let cand = build_module(num_params, repaired, &candidate.export_name);
    let canon = canonicalize_or_self(&cand);
    confirm_wasm(&canon, cases).then_some(canon)
}

/// General power-of-two masked XOR+add and add+XOR solver (`((x ^ c0) + c1) & M`, `((x + c0) ^ c1) & M`).
fn solve_masked_xor_add_1d(cases: &[(&[i32], i32)], export_name: &str) -> Option<Module> {
    if cases.len() < 2 || cases.iter().any(|(_, y)| *y < 0) {
        return None;
    }
    let x0 = *cases[0].0.first()?;
    let y0 = cases[0].1;
    let max_y = cases.iter().map(|(_, y)| *y).max()?;
    if max_y == 0 {
        return None;
    }
    let min_bits = (32 - max_y.leading_zeros()).max(1);
    let max_bits = (min_bits + 2).min(12);

    for bits in min_bits..=max_bits {
        let mask = (1i32 << bits) - 1;
        if cases.iter().any(|(_, y)| (*y & !mask) != 0) {
            continue;
        }
        for c0 in 0..=mask {
            let c1_xa = y0.wrapping_sub(x0 ^ c0) & mask;
            if cases
                .iter()
                .all(|(a, y)| (((a[0] ^ c0).wrapping_add(c1_xa)) & mask) == *y)
            {
                let body = vec![
                    Instr::LocalGet { index: 0 },
                    Instr::I32Const { value: c0 },
                    Instr::I32Xor,
                    Instr::I32Const { value: c1_xa },
                    Instr::I32Add,
                    Instr::I32Const { value: mask },
                    Instr::I32And,
                    Instr::Return,
                ];
                let cand = build_module(1, body, export_name);
                let canon = canonicalize_or_self(&cand);
                if confirm_wasm(&canon, cases) {
                    return Some(canon);
                }
            }
            let c1_ax = (y0 ^ (x0.wrapping_add(c0))) & mask;
            if cases
                .iter()
                .all(|(a, y)| (((a[0].wrapping_add(c0)) ^ c1_ax) & mask) == *y)
            {
                let body = vec![
                    Instr::LocalGet { index: 0 },
                    Instr::I32Const { value: c0 },
                    Instr::I32Add,
                    Instr::I32Const { value: c1_ax },
                    Instr::I32Xor,
                    Instr::I32Const { value: mask },
                    Instr::I32And,
                    Instr::Return,
                ];
                let cand = build_module(1, body, export_name);
                let canon = canonicalize_or_self(&cand);
                if confirm_wasm(&canon, cases) {
                    return Some(canon);
                }
            }
        }
    }
    None
}

#[derive(Clone)]
enum DagNode {
    Const(i32),
    Param(u32),
    Unary { op: Instr, arg: usize },
    Binary { op: Instr, lhs: usize, rhs: usize },
    Select { v1: usize, v2: usize, cond: usize },
}

fn emit_dag_node(nodes: &[DagNode], idx: usize, out: &mut Vec<Instr>) {
    match &nodes[idx] {
        DagNode::Const(v) => out.push(Instr::I32Const { value: *v }),
        DagNode::Param(p) => out.push(Instr::LocalGet { index: *p }),
        DagNode::Unary { op, arg } => {
            emit_dag_node(nodes, *arg, out);
            out.push(op.clone());
        }
        DagNode::Binary { op, lhs, rhs } => {
            emit_dag_node(nodes, *lhs, out);
            emit_dag_node(nodes, *rhs, out);
            out.push(op.clone());
        }
        DagNode::Select { v1, v2, cond } => {
            emit_dag_node(nodes, *v1, out);
            emit_dag_node(nodes, *v2, out);
            emit_dag_node(nodes, *cond, out);
            out.push(Instr::Select);
        }
    }
}

/// Depth-<=3 Meet-in-the-Middle observational-equivalence bit-twiddling & `select` synthesizer.
fn synthesize_bittwiddle_dag(
    num_params: usize,
    cases: &[(&[i32], i32)],
    export_name: &str,
) -> Option<Module> {
    use std::collections::HashMap;
    const K: usize = 12;
    const MAX_D2_NODES: usize = 6_000;

    let k = cases.len().min(K);
    if k == 0 {
        return None;
    }
    let mut target = [0i32; K];
    for (idx, (_, y)) in cases.iter().take(k).enumerate() {
        target[idx] = *y;
    }

    let mut nodes: Vec<DagNode> = Vec::new();
    let mut vals: Vec<[i32; K]> = Vec::new();
    let mut seen: HashMap<[i32; K], usize> = HashMap::new();

    let finish_node = |node_list: &[DagNode], root: usize| -> Option<Module> {
        let mut body = Vec::new();
        emit_dag_node(node_list, root, &mut body);
        body.push(Instr::Return);
        if body.len() > 28 || !body_matches_all(&body, cases) {
            return None;
        }
        let cand = build_module(num_params, body, export_name);
        let canon = canonicalize_or_self(&cand);
        confirm_wasm(&canon, cases).then_some(canon)
    };

    let push_node = |node: DagNode,
                     vec: [i32; K],
                     nodes: &mut Vec<DagNode>,
                     vals: &mut Vec<[i32; K]>,
                     seen: &mut HashMap<[i32; K], usize>|
     -> usize {
        if let Some(&existing) = seen.get(&vec) {
            return existing;
        }
        let id = nodes.len();
        nodes.push(node);
        vals.push(vec);
        seen.insert(vec, id);
        id
    };

    // Depth 0: parameters + universal bit-twiddling constants
    for p in 0..num_params {
        let mut v = [0i32; K];
        for (idx, (args, _)) in cases.iter().take(k).enumerate() {
            v[idx] = *args.get(p)?;
        }
        let id = push_node(
            DagNode::Param(p as u32),
            v,
            &mut nodes,
            &mut vals,
            &mut seen,
        );
        if v == target {
            if let Some(m) = finish_node(&nodes, id) {
                return Some(m);
            }
        }
    }
    for c in [0i32, 1, 2, -1, 31] {
        let mut v = [0i32; K];
        v[..k].fill(c);
        let id = push_node(DagNode::Const(c), v, &mut nodes, &mut vals, &mut seen);
        if v == target {
            if let Some(m) = finish_node(&nodes, id) {
                return Some(m);
            }
        }
    }
    let d0_end = nodes.len();

    let eval_bin = |op: &Instr, a: &[i32; K], b: &[i32; K]| -> [i32; K] {
        let mut out = [0i32; K];
        for i in 0..k {
            out[i] = match op {
                Instr::I32Add => a[i].wrapping_add(b[i]),
                Instr::I32Sub => a[i].wrapping_sub(b[i]),
                Instr::I32Mul => a[i].wrapping_mul(b[i]),
                Instr::I32And => a[i] & b[i],
                Instr::I32Or => a[i] | b[i],
                Instr::I32Xor => a[i] ^ b[i],
                Instr::I32Shl => a[i].wrapping_shl(b[i] as u32),
                Instr::I32ShrS => a[i].wrapping_shr(b[i] as u32),
                Instr::I32Eq => i32::from(a[i] == b[i]),
                Instr::I32LtS => i32::from(a[i] < b[i]),
                Instr::I32GtS => i32::from(a[i] > b[i]),
                _ => 0,
            };
        }
        out
    };
    let sym_ops = [
        Instr::I32Add,
        Instr::I32And,
        Instr::I32Or,
        Instr::I32Xor,
        Instr::I32Mul,
        Instr::I32Eq,
    ];
    let asym_ops = [
        Instr::I32Sub,
        Instr::I32Shl,
        Instr::I32ShrS,
        Instr::I32LtS,
        Instr::I32GtS,
    ];

    // Depth 1: unary + binary over Depth 0
    for i in 0..d0_end {
        let mut ez = [0i32; K];
        for idx in 0..k {
            ez[idx] = i32::from(vals[i][idx] == 0);
        }
        let id = push_node(
            DagNode::Unary {
                op: Instr::I32Eqz,
                arg: i,
            },
            ez,
            &mut nodes,
            &mut vals,
            &mut seen,
        );
        if ez == target {
            if let Some(m) = finish_node(&nodes, id) {
                return Some(m);
            }
        }
        for j in i..d0_end {
            for op in &sym_ops {
                let v = eval_bin(op, &vals[i], &vals[j]);
                let id = push_node(
                    DagNode::Binary {
                        op: op.clone(),
                        lhs: i,
                        rhs: j,
                    },
                    v,
                    &mut nodes,
                    &mut vals,
                    &mut seen,
                );
                if v == target {
                    if let Some(m) = finish_node(&nodes, id) {
                        return Some(m);
                    }
                }
            }
        }
        for j in 0..d0_end {
            if i == j {
                continue;
            }
            for op in &asym_ops {
                let v = eval_bin(op, &vals[i], &vals[j]);
                let id = push_node(
                    DagNode::Binary {
                        op: op.clone(),
                        lhs: i,
                        rhs: j,
                    },
                    v,
                    &mut nodes,
                    &mut vals,
                    &mut seen,
                );
                if v == target {
                    if let Some(m) = finish_node(&nodes, id) {
                        return Some(m);
                    }
                }
            }
        }
    }
    let d1_end = nodes.len();

    // Check `Select(D<=1, D<=1, bool_cond_in_D1)` immediately (`abs_diff`, `min`, `max`, `relu`)
    let bool_indices: Vec<usize> = (0..d1_end)
        .filter(|&id| vals[id][..k].iter().all(|&x| x == 0 || x == 1))
        .collect();
    for &c in &bool_indices {
        for v1 in 0..d1_end {
            for v2 in 0..d1_end {
                if v1 == v2 {
                    continue;
                }
                let mut ok = true;
                for idx in 0..k {
                    let sel = if vals[c][idx] != 0 {
                        vals[v1][idx]
                    } else {
                        vals[v2][idx]
                    };
                    if sel != target[idx] {
                        ok = false;
                        break;
                    }
                }
                if ok {
                    let root = nodes.len();
                    nodes.push(DagNode::Select { v1, v2, cond: c });
                    if let Some(m) = finish_node(&nodes, root) {
                        return Some(m);
                    }
                    nodes.pop();
                }
            }
        }
    }

    // Depth 2 Pass 2A: combine D1 with D0 (+ unary Eqz(D1)) first so idioms like `x & (x - 1)`
    // are guaranteed to be generated before any D1 x D1 combinations consume the node budget.
    for i in d0_end..d1_end {
        let mut ez = [0i32; K];
        for idx in 0..k {
            ez[idx] = i32::from(vals[i][idx] == 0);
        }
        let id = push_node(
            DagNode::Unary {
                op: Instr::I32Eqz,
                arg: i,
            },
            ez,
            &mut nodes,
            &mut vals,
            &mut seen,
        );
        if ez == target {
            if let Some(m) = finish_node(&nodes, id) {
                return Some(m);
            }
        }
        for j in 0..d0_end {
            for op in &sym_ops {
                let v = eval_bin(op, &vals[i], &vals[j]);
                let id = push_node(
                    DagNode::Binary {
                        op: op.clone(),
                        lhs: i,
                        rhs: j,
                    },
                    v,
                    &mut nodes,
                    &mut vals,
                    &mut seen,
                );
                if v == target {
                    if let Some(m) = finish_node(&nodes, id) {
                        return Some(m);
                    }
                }
            }
            for op in &asym_ops {
                for (lhs, rhs) in [(i, j), (j, i)] {
                    let v = eval_bin(op, &vals[lhs], &vals[rhs]);
                    let id = push_node(
                        DagNode::Binary {
                            op: op.clone(),
                            lhs,
                            rhs,
                        },
                        v,
                        &mut nodes,
                        &mut vals,
                        &mut seen,
                    );
                    if v == target {
                        if let Some(m) = finish_node(&nodes, id) {
                            return Some(m);
                        }
                    }
                }
            }
        }
    }

    // Depth 2 Pass 2B: combine D1 with D1 within remaining node budget.
    'd2: for i in d0_end..d1_end {
        if nodes.len() >= MAX_D2_NODES {
            break 'd2;
        }
        for j in i..d1_end {
            for op in &sym_ops {
                if nodes.len() >= MAX_D2_NODES {
                    break 'd2;
                }
                let v = eval_bin(op, &vals[i], &vals[j]);
                let id = push_node(
                    DagNode::Binary {
                        op: op.clone(),
                        lhs: i,
                        rhs: j,
                    },
                    v,
                    &mut nodes,
                    &mut vals,
                    &mut seen,
                );
                if v == target {
                    if let Some(m) = finish_node(&nodes, id) {
                        return Some(m);
                    }
                }
            }
            for op in &asym_ops {
                if nodes.len() >= MAX_D2_NODES {
                    break 'd2;
                }
                for (lhs, rhs) in [(i, j), (j, i)] {
                    if lhs == rhs {
                        continue;
                    }
                    let v = eval_bin(op, &vals[lhs], &vals[rhs]);
                    let id = push_node(
                        DagNode::Binary {
                            op: op.clone(),
                            lhs,
                            rhs,
                        },
                        v,
                        &mut nodes,
                        &mut vals,
                        &mut seen,
                    );
                    if v == target {
                        if let Some(m) = finish_node(&nodes, id) {
                            return Some(m);
                        }
                    }
                }
            }
        }
    }
    let d2_end = nodes.len();

    // Depth 3 MITM lookup: unary `Eqz(d2)`, invertible `d2 {+, -, ^} d<=1 == target`,
    // and boolean conjunction `d1_bool & Eqz(d2)` (covers `is_pow2(x)` = `(x > 0) & ((x & (x - 1)) == 0)`).
    let mut d2_eqz = Vec::with_capacity(d2_end.saturating_sub(d1_end));
    for (i, val) in vals.iter().enumerate().take(d2_end).skip(d1_end) {
        let mut ez = [0i32; K];
        for idx in 0..k {
            ez[idx] = i32::from(val[idx] == 0);
        }
        if ez == target {
            let root = nodes.len();
            nodes.push(DagNode::Unary {
                op: Instr::I32Eqz,
                arg: i,
            });
            if let Some(m) = finish_node(&nodes, root) {
                return Some(m);
            }
            nodes.pop();
        }
        d2_eqz.push((i, ez));
    }

    if target[..k].iter().all(|&x| x == 0 || x == 1) {
        for &b in &bool_indices {
            for &(d2_id, ref ez) in &d2_eqz {
                let mut ok = true;
                for idx in 0..k {
                    if (vals[b][idx] & ez[idx]) != target[idx] {
                        ok = false;
                        break;
                    }
                }
                if ok {
                    let eq_id = nodes.len();
                    nodes.push(DagNode::Unary {
                        op: Instr::I32Eqz,
                        arg: d2_id,
                    });
                    let root = nodes.len();
                    nodes.push(DagNode::Binary {
                        op: Instr::I32And,
                        lhs: b,
                        rhs: eq_id,
                    });
                    if let Some(m) = finish_node(&nodes, root) {
                        return Some(m);
                    }
                    nodes.truncate(eq_id);
                }
            }
        }
    }

    for (j, val) in vals.iter().enumerate().take(d1_end) {
        let mut need_add = [0i32; K];
        let mut need_sub_rhs = [0i32; K];
        let mut need_sub_lhs = [0i32; K];
        let mut need_xor = [0i32; K];
        for idx in 0..k {
            need_add[idx] = target[idx].wrapping_sub(val[idx]);
            need_sub_rhs[idx] = target[idx].wrapping_add(val[idx]);
            need_sub_lhs[idx] = val[idx].wrapping_sub(target[idx]);
            need_xor[idx] = target[idx] ^ val[idx];
        }
        for (need, op, lhs_is_need) in [
            (&need_add, Instr::I32Add, true),
            (&need_sub_rhs, Instr::I32Sub, true),
            (&need_sub_lhs, Instr::I32Sub, false),
            (&need_xor, Instr::I32Xor, true),
        ] {
            if let Some(&a) = seen.get(need) {
                let (lhs, rhs) = if lhs_is_need { (a, j) } else { (j, a) };
                let root = nodes.len();
                nodes.push(DagNode::Binary { op, lhs, rhs });
                if let Some(m) = finish_node(&nodes, root) {
                    return Some(m);
                }
                nodes.pop();
            }
        }
    }

    None
}

/// Ordinary least squares solver for small `f32` linear/DSP parameter vectors (`X * w = y`).
pub fn fit_f32_linear_constants(features: &[Vec<f32>], targets: &[f32]) -> Option<Vec<f32>> {
    if features.is_empty() || features.len() != targets.len() {
        return None;
    }
    let m = features[0].len();
    if m == 0 || m > 8 || features.iter().any(|r| r.len() != m) {
        return None;
    }

    // Normal equations: (X^T X + 1e-9 I) w = X^T y in f64 precision
    let mut a = vec![vec![0.0f64; m + 1]; m];
    for (i, row) in a.iter_mut().enumerate().take(m) {
        row[i] = 1e-9;
    }
    for (row, &y) in features.iter().zip(targets.iter()) {
        let yd = f64::from(y);
        for i in 0..m {
            let xi = f64::from(row[i]);
            a[i][m] += xi * yd;
            for j in 0..m {
                a[i][j] += xi * f64::from(row[j]);
            }
        }
    }

    for col in 0..m {
        let mut piv = col;
        for row in (col + 1)..m {
            if a[row][col].abs() > a[piv][col].abs() {
                piv = row;
            }
        }
        if a[piv][col].abs() < 1e-12 {
            return None;
        }
        a.swap(col, piv);
        let div = a[col][col];
        for cell in &mut a[col][col..=m] {
            *cell /= div;
        }
        for row in 0..m {
            if row == col {
                continue;
            }
            let factor = a[row][col];
            for j in col..=m {
                a[row][j] -= factor * a[col][j];
            }
        }
    }

    Some((0..m).map(|i| a[i][m] as f32).collect())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn synthesizes_non_table_1d_and_2d_constants() {
        // 7*x + 13
        let cases_1d: Vec<(&[i32], i32)> = vec![
            (&[0], 13),
            (&[1], 20),
            (&[-2], -1),
            (&[10], 83),
            (&[-5], -22),
        ];
        let m1 =
            synthesize_with_flexible_constants(1, &[], &cases_1d, "run").expect("synth 7*x + 13");
        assert!(confirm_wasm(&m1, &cases_1d));

        // 3*x + 5*y + 11
        let cases_2d: Vec<(&[i32], i32)> = vec![
            (&[0, 0], 11),
            (&[1, 0], 14),
            (&[0, 1], 16),
            (&[4, -3], 8),
            (&[-7, 2], 0),
        ];
        let m2 = synthesize_with_flexible_constants(2, &[], &cases_2d, "run")
            .expect("synth 3*x + 5*y + 11");
        assert!(confirm_wasm(&m2, &cases_2d));
    }

    #[test]
    fn fits_f32_linear_constants_cleanly() {
        let feats = vec![vec![1.0, 0.0], vec![0.0, 1.0], vec![2.0, -3.0]];
        let targets = vec![0.25, 0.75, 2.0 * 0.25 - 3.0 * 0.75];
        let w = fit_f32_linear_constants(&feats, &targets).expect("ols");
        assert!((w[0] - 0.25).abs() < 1e-5);
        assert!((w[1] - 0.75).abs() < 1e-5);
    }

    #[test]
    fn synthesizes_masked_xor_add_and_bittwiddle_dags_and_repairs_candidates() {
        // Masked XOR+add: ((x ^ 165) + 37) & 255
        let xor_inputs = [[0i32], [1], [165], [255], [300]];
        let xor_add_cases: Vec<(&[i32], i32)> = xor_inputs
            .iter()
            .map(|x| (x.as_slice(), ((x[0] ^ 0x00a5).wrapping_add(37)) & 0x00ff))
            .collect();
        let m_xor = synthesize_with_flexible_constants(1, &[], &xor_add_cases, "run")
            .expect("synth ((x ^ 165) + 37) & 255");
        assert!(confirm_wasm(&m_xor, &xor_add_cases));
        for probe in [-42i32, 0, 77, 165, 256, 9999] {
            let expected = ((probe ^ 0x00a5).wrapping_add(37)) & 0x00ff;
            assert!(confirm_wasm(&m_xor, &[(&[probe], expected)]));
        }

        // Power-of-two predicate: (x > 0) & ((x & (x - 1)) == 0)
        let pow2_cases: Vec<(&[i32], i32)> = vec![
            (&[0], 0),
            (&[1], 1),
            (&[2], 1),
            (&[3], 0),
            (&[8], 1),
            (&[12], 0),
            (&[-8], 0),
        ];
        let m_pow2 =
            synthesize_with_flexible_constants(1, &[], &pow2_cases, "run").expect("synth is_pow2");
        for probe in [-16, -4, 0, 1, 2, 4, 6, 16, 31, 64, 1024] {
            let expect = i32::from(probe > 0 && (probe & (probe - 1)) == 0);
            assert!(confirm_wasm(&m_pow2, &[(&[probe], expect)]));
        }

        // Branchless/select abs_diff(a, b)
        let abs_diff_cases: Vec<(&[i32], i32)> = vec![
            (&[10, 3], 7),
            (&[3, 10], 7),
            (&[-5, 4], 9),
            (&[0, 0], 0),
            (&[-8, -2], 6),
        ];
        let m_abs = synthesize_with_flexible_constants(2, &[], &abs_diff_cases, "run")
            .expect("synth abs_diff");
        assert!(confirm_wasm(&m_abs, &[(&[-100, 25], 125)]));

        // Candidate slot repair on an approximate sketch
        let sketch = build_module(
            1,
            vec![
                Instr::LocalGet { index: 0 },
                Instr::I32Const { value: 1 },
                Instr::I32Mul,
                Instr::I32Const { value: 2 },
                Instr::I32Add,
                Instr::Return,
            ],
            "run",
        );
        let target_1d: Vec<(&[i32], i32)> = vec![(&[0], 13), (&[1], 20), (&[-3], -8), (&[5], 48)];
        let repaired = repair_candidate_constants(&sketch, &target_1d).expect("repair candidate");
        assert!(confirm_wasm(&repaired, &[(&[10], 83)]));

        // AgentBench bit_01_clear_lsb & bit_02_is_pow2_or_zero (with INT_MIN and 9 cases)
        let clear_lsb_cases: Vec<(&[i32], i32)> = vec![
            (&[0], 0),
            (&[1], 0),
            (&[6], 4),
            (&[12], 8),
            (&[15], 14),
            (&[i32::MIN], 0),
        ];
        let m_clr = synthesize_with_flexible_constants(1, &[], &clear_lsb_cases, "run")
            .expect("synth bit_01_clear_lsb");
        assert!(confirm_wasm(
            &m_clr,
            &[(&[i32::MAX], i32::MAX - 1), (&[-1], -2)]
        ));

        let pow2_or_zero_cases: Vec<(&[i32], i32)> = vec![
            (&[0], 1),
            (&[1], 1),
            (&[2], 1),
            (&[3], 0),
            (&[4], 1),
            (&[5], 0),
            (&[6], 0),
            (&[8], 1),
            (&[12], 0),
            (&[i32::MIN], 1),
        ];
        let m_p2z = synthesize_with_flexible_constants(1, &[], &pow2_or_zero_cases, "run")
            .expect("synth bit_02_is_pow2_or_zero");
        assert!(confirm_wasm(
            &m_p2z,
            &[(&[16], 1), (&[10], 0), (&[i32::MAX], 0), (&[-4], 0)]
        ));
    }
}
