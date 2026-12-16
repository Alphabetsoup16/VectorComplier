//! Static 5-condition bounded loop analysis for canonical `Program IR v2` loops.
//!
//! Enables sound symbolic unrolling in `vc-smt` (Z3) for real DSP and memory kernels
//! without emitting unsafe unbounded SMT quantifiers.

use std::collections::BTreeMap;
use std::ops::Range;

use crate::Instr;

/// Maximum loop trip count certified for symbolic SMT unrolling.
pub const MAX_UNROLL_TRIPS: usize = 64;

/// Structural form of a certified bounded loop.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum LoopKind {
    /// Tail-tested `loop { ... step(iv); br_if 0 }` (`trip_count >= 1`).
    DoWhile,
    /// Pre-tested `block { loop { exit_guard -> br_if 1; ... step(iv); br 0 } }` (`trip_count >= 0`).
    PreTestWhile,
}

/// Static certificate describing an induction-controlled bounded loop.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct BoundedLoopInfo {
    pub kind: LoopKind,
    pub induction_local: u32,
    pub init: i32,
    pub step: i32,
    pub bound: i32,
    pub trip_count: usize,
    pub final_value: i32,
    /// Instruction slice inside the enclosing `loop.body` representing one iteration + step.
    pub body_range: Range<usize>,
}

#[derive(Clone, Copy, Debug)]
enum CmpKind {
    LtS,
    LtU,
    GtS,
    GtU,
    Eq,
    NonZero,
}

impl CmpKind {
    fn flip(self) -> Self {
        match self {
            Self::LtS => Self::GtS,
            Self::LtU => Self::GtU,
            Self::GtS => Self::LtS,
            Self::GtU => Self::LtU,
            Self::Eq => Self::Eq,
            Self::NonZero => Self::NonZero,
        }
    }

    fn eval(self, lhs: i32, bound: i32) -> bool {
        match self {
            Self::LtS => lhs < bound,
            Self::LtU => (lhs as u32) < (bound as u32),
            Self::GtS => lhs > bound,
            Self::GtU => (lhs as u32) > (bound as u32),
            Self::Eq => lhs == bound,
            Self::NonZero => lhs != 0,
        }
    }

    fn is_unsigned(self) -> bool {
        matches!(self, Self::LtU | Self::GtU)
    }
}

fn match_cmp(instr: &Instr) -> Option<CmpKind> {
    match instr {
        Instr::I32LtS => Some(CmpKind::LtS),
        Instr::I32LtU => Some(CmpKind::LtU),
        Instr::I32GtS => Some(CmpKind::GtS),
        Instr::I32GtU => Some(CmpKind::GtU),
        Instr::I32Eq => Some(CmpKind::Eq),
        _ => None,
    }
}

/// Match `[LocalGet(iv), I32Const(k), Add|Sub, LocalSet(iv)]` or `[I32Const(k), LocalGet(iv), Add, LocalSet(iv)]`.
fn match_induction_step(slice: &[Instr]) -> Option<(u32, i32)> {
    if slice.len() != 4 {
        return None;
    }
    let Instr::LocalSet { index: iv } = slice[3] else {
        return None;
    };
    let step = match (&slice[0], &slice[1], &slice[2]) {
        (Instr::LocalGet { index }, Instr::I32Const { value }, Instr::I32Add) if *index == iv => {
            *value
        }
        (Instr::I32Const { value }, Instr::LocalGet { index }, Instr::I32Add) if *index == iv => {
            *value
        }
        (Instr::LocalGet { index }, Instr::I32Const { value }, Instr::I32Sub) if *index == iv => {
            value.wrapping_neg()
        }
        _ => return None,
    };
    (step != 0).then_some((iv, step))
}

/// Match a continuation predicate `[...]` ending at the stack value consumed by `br_if`:
/// returns `(continue_cmp, bound, consumed_len, iv)` where `continue_cmp.eval(val, bound)` is true
/// iff we **continue** looping.
fn match_predicate(
    slice: &[Instr],
    expected_iv: Option<u32>,
    invert_for_exit: bool,
) -> Option<(CmpKind, i32, usize, u32)> {
    let n = slice.len();
    // Optional trailing `I32Eqz` toggles polarity of a comparison or `[LocalGet(iv)]`.
    let (core_end, inverted) = if n >= 2 && matches!(slice[n - 1], Instr::I32Eqz) {
        (n - 1, !invert_for_exit)
    } else {
        (n, invert_for_exit)
    };

    // Binary comparison `[a, b, cmp]`
    if core_end >= 3 {
        if let Some(raw_cmp) = match_cmp(&slice[core_end - 1]) {
            let (iv, bound, cmp) = match (&slice[core_end - 3], &slice[core_end - 2]) {
                (Instr::LocalGet { index }, Instr::I32Const { value }) => (*index, *value, raw_cmp),
                (Instr::I32Const { value }, Instr::LocalGet { index }) => {
                    (*index, *value, raw_cmp.flip())
                }
                _ => return None,
            };
            if expected_iv.is_some_and(|e| e != iv) {
                return None;
            }
            if inverted {
                // Supported exact negations: `!(iv == b)` / `!(iv < b)` only for Eq when inverted
                // (Wait: for `<`/`>`, `!(x < b)` means `x >= b`; map via NonZero/Lt/Gt exact helper or
                // return flipped polarity via ContinueCond below.)
                return None;
            }
            return Some((cmp, bound, n - (core_end - 3), iv));
        }
    }

    // Bare `[LocalGet(iv)]` (non-zero test; optionally inverted by `I32Eqz`)
    if core_end >= 1 {
        if let Instr::LocalGet { index } = slice[core_end - 1] {
            if expected_iv.is_some_and(|e| e != index) {
                return None;
            }
            if !inverted {
                return Some((CmpKind::NonZero, 0, n - (core_end - 1), index));
            }
        }
    }

    None
}

/// Predicate returning true iff loop continues when evaluated on `iv`.
#[derive(Clone, Copy)]
struct ContinuePred {
    cmp: CmpKind,
    bound: i32,
    negated: bool,
}

impl ContinuePred {
    fn eval(self, iv: i32) -> bool {
        let raw = self.cmp.eval(iv, self.bound);
        if self.negated {
            !raw
        } else {
            raw
        }
    }
}

/// Parse an exit-guard prefix at the start of a `PreTestWhile` loop:
/// `[cond..., BrIf { depth: 1 }]` -> returns `(ContinuePred, guard_len, iv)`.
fn match_exit_guard_prefix(lbody: &[Instr]) -> Option<(ContinuePred, usize, u32)> {
    let br_idx = lbody
        .iter()
        .position(|ins| matches!(ins, Instr::BrIf { depth: 1 }))?;
    if br_idx == 0 || br_idx > 4 {
        return None;
    }
    let cond = &lbody[..br_idx];
    let n = cond.len();
    // Case 1: `[LocalGet(iv), I32Const(bound), cmp, I32Eqz]` -> exit when `!cmp(iv, bound)`, so continue while `cmp(iv, bound)`.
    if n == 4 && matches!(cond[3], Instr::I32Eqz) {
        if let Some((cmp, bound, consumed, iv)) = match_predicate(&cond[..3], None, false) {
            if consumed == 3 {
                return Some((
                    ContinuePred {
                        cmp,
                        bound,
                        negated: false,
                    },
                    br_idx + 1,
                    iv,
                ));
            }
        }
    }
    // Case 2: `[LocalGet(iv), I32Eqz]` -> exit when `iv == 0`, so continue while `iv != 0`.
    if n == 2 && matches!(cond[1], Instr::I32Eqz) {
        if let Instr::LocalGet { index } = cond[0] {
            return Some((
                ContinuePred {
                    cmp: CmpKind::NonZero,
                    bound: 0,
                    negated: false,
                },
                br_idx + 1,
                index,
            ));
        }
    }
    // Case 3: `[LocalGet(iv), I32Const(bound), cmp]` -> exit when `cmp(iv, bound)`, so continue while `!cmp(iv, bound)`.
    if n == 3 {
        if let Some((cmp, bound, consumed, iv)) = match_predicate(cond, None, false) {
            if consumed == 3 {
                return Some((
                    ContinuePred {
                        cmp,
                        bound,
                        negated: true,
                    },
                    br_idx + 1,
                    iv,
                ));
            }
        }
    }
    None
}

/// Condition 1 & 2: ensure `instrs` never writes to `iv` and contains no nested control-flow escapes.
fn body_is_clean(instrs: &[Instr], iv: u32) -> bool {
    for ins in instrs {
        match ins {
            Instr::LocalSet { index } if *index == iv => return false,
            Instr::Loop { .. } | Instr::Br { .. } | Instr::BrIf { .. } | Instr::Return => {
                return false
            }
            Instr::Block { body, .. } if !body_is_clean(body, iv) => return false,
            Instr::IfElse {
                then_body,
                else_body,
                ..
            } if !body_is_clean(then_body, iv) || !body_is_clean(else_body, iv) => {
                return false;
            }
            _ => {}
        }
    }
    true
}

/// Condition 4 & 5: check non-wrapping progression of `iv` and compute exact `trip_count <= MAX_UNROLL_TRIPS`.
fn simulate_trips(
    kind: LoopKind,
    init: i32,
    step: i32,
    pred: ContinuePred,
) -> Option<(usize, i32)> {
    let mut cur = init;
    let mut trips = 0usize;

    if kind == LoopKind::PreTestWhile && !pred.eval(cur) {
        return Some((0, cur));
    }

    loop {
        if trips >= MAX_UNROLL_TRIPS {
            return None;
        }
        let next = cur.wrapping_add(step);
        // Condition 4: strictly monotone in arithmetic domain relevant to comparison.
        if pred.cmp.is_unsigned() {
            let c_u = cur as u32;
            let n_u = next as u32;
            if (step > 0 && n_u <= c_u) || (step < 0 && n_u >= c_u) {
                return None;
            }
        } else {
            if (step > 0 && next <= cur) || (step < 0 && next >= cur) {
                return None;
            }
            if matches!(pred.cmp, CmpKind::NonZero)
                && ((cur > 0 && (step > 0 || next < 0)) || (cur < 0 && (step < 0 || next > 0)))
            {
                return None;
            }
            if matches!(pred.cmp, CmpKind::Eq)
                && ((cur < pred.bound && (step < 0 || next > pred.bound))
                    || (cur > pred.bound && (step > 0 || next < pred.bound)))
            {
                return None;
            }
        }
        trips += 1;
        cur = next;
        if !pred.eval(cur) {
            return Some((trips, cur));
        }
    }
}

/// Statically analyze an [`Instr::Loop`] (`DoWhile`) using all 5 safety conditions.
pub fn analyze_bounded_loop(
    result: Option<crate::ValType>,
    body: &[Instr],
    const_locals: &BTreeMap<u32, i32>,
) -> Option<BoundedLoopInfo> {
    if result.is_some() || body.len() < 6 {
        return None;
    }
    if !matches!(body.last(), Some(Instr::BrIf { depth: 0 })) {
        return None;
    }
    let pred_slice = &body[..body.len() - 1];
    let (cmp, bound, pred_len, iv) = match_predicate(pred_slice, None, false)?;
    let step_end = body.len() - 1 - pred_len;
    if step_end < 4 {
        return None;
    }
    let (step_iv, step) = match_induction_step(&body[step_end - 4..step_end])?;
    if step_iv != iv {
        return None;
    }
    let &init = const_locals.get(&iv)?;
    // Inner prefix excluding the induction update itself must not mutate `iv` or branch/loop.
    if !body_is_clean(&body[..step_end - 4], iv) {
        return None;
    }
    let (trip_count, final_value) = simulate_trips(
        LoopKind::DoWhile,
        init,
        step,
        ContinuePred {
            cmp,
            bound,
            negated: false,
        },
    )?;
    Some(BoundedLoopInfo {
        kind: LoopKind::DoWhile,
        induction_local: iv,
        init,
        step,
        bound,
        trip_count,
        final_value,
        body_range: 0..step_end,
    })
}

/// Statically analyze a pre-tested [`Instr::Block`] wrapping `[Instr::Loop { .. }]` (`PreTestWhile`).
pub fn analyze_bounded_block_loop(
    result: Option<crate::ValType>,
    block_body: &[Instr],
    const_locals: &BTreeMap<u32, i32>,
) -> Option<BoundedLoopInfo> {
    if result.is_some() || block_body.len() != 1 {
        return None;
    }
    let (lres, lbody) = match &block_body[0] {
        Instr::Loop { result, body } => (*result, body.as_slice()),
        _ => return None,
    };
    if lres.is_some() || lbody.len() < 7 {
        return None;
    }
    if !matches!(lbody.last(), Some(Instr::Br { depth: 0 })) {
        return None;
    }
    let (pred, guard_len, iv) = match_exit_guard_prefix(lbody)?;
    let step_end = lbody.len() - 1;
    if step_end < guard_len + 4 {
        return None;
    }
    let (step_iv, step) = match_induction_step(&lbody[step_end - 4..step_end])?;
    if step_iv != iv {
        return None;
    }
    let &init = const_locals.get(&iv)?;
    if !body_is_clean(&lbody[guard_len..step_end - 4], iv) {
        return None;
    }
    let (trip_count, final_value) = simulate_trips(LoopKind::PreTestWhile, init, step, pred)?;
    Some(BoundedLoopInfo {
        kind: LoopKind::PreTestWhile,
        induction_local: iv,
        init,
        step,
        bound: pred.bound,
        trip_count,
        final_value,
        body_range: guard_len..step_end,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn analyzes_count_up_countdown_and_pointer_walk_do_while_loops() {
        let mut consts = BTreeMap::new();
        consts.insert(1u32, 0i32);

        // Count-up: i=0; do { body; i += 1 } while (i < 4)
        let count_up = vec![
            Instr::LocalGet { index: 1 },
            Instr::Drop,
            Instr::LocalGet { index: 1 },
            Instr::I32Const { value: 1 },
            Instr::I32Add,
            Instr::LocalSet { index: 1 },
            Instr::LocalGet { index: 1 },
            Instr::I32Const { value: 4 },
            Instr::I32LtS,
            Instr::BrIf { depth: 0 },
        ];
        let info = analyze_bounded_loop(None, &count_up, &consts).expect("count_up");
        assert_eq!(info.kind, LoopKind::DoWhile);
        assert_eq!(info.trip_count, 4);
        assert_eq!(info.final_value, 4);
        assert_eq!(info.body_range, 0..6);

        // Pointer walk: ptr=0; do { body; ptr += 4 } while (ptr <u 16)
        let ptr_walk = vec![
            Instr::LocalGet { index: 1 },
            Instr::Drop,
            Instr::LocalGet { index: 1 },
            Instr::I32Const { value: 4 },
            Instr::I32Add,
            Instr::LocalSet { index: 1 },
            Instr::LocalGet { index: 1 },
            Instr::I32Const { value: 16 },
            Instr::I32LtU,
            Instr::BrIf { depth: 0 },
        ];
        let ptr_info = analyze_bounded_loop(None, &ptr_walk, &consts).expect("ptr_walk");
        assert_eq!(ptr_info.trip_count, 4);
        assert_eq!(ptr_info.final_value, 16);

        // Countdown != 0: i=4; do { body; i -= 1 } while (i)
        consts.insert(1, 4);
        let countdown = vec![
            Instr::LocalGet { index: 1 },
            Instr::Drop,
            Instr::LocalGet { index: 1 },
            Instr::I32Const { value: 1 },
            Instr::I32Sub,
            Instr::LocalSet { index: 1 },
            Instr::LocalGet { index: 1 },
            Instr::BrIf { depth: 0 },
        ];
        let cd_info = analyze_bounded_loop(None, &countdown, &consts).expect("countdown");
        assert_eq!(cd_info.trip_count, 4);
        assert_eq!(cd_info.final_value, 0);
    }

    #[test]
    fn analyzes_pre_test_while_including_zero_trip_and_rejects_unsafe_loops() {
        let mut consts = BTreeMap::new();
        consts.insert(1u32, 0i32);

        let block_loop = vec![Instr::Loop {
            result: None,
            body: vec![
                Instr::LocalGet { index: 1 },
                Instr::I32Const { value: 3 },
                Instr::I32LtS,
                Instr::I32Eqz,
                Instr::BrIf { depth: 1 },
                Instr::LocalGet { index: 1 },
                Instr::Drop,
                Instr::LocalGet { index: 1 },
                Instr::I32Const { value: 1 },
                Instr::I32Add,
                Instr::LocalSet { index: 1 },
                Instr::Br { depth: 0 },
            ],
        }];
        let pre = analyze_bounded_block_loop(None, &block_loop, &consts).expect("pre_test");
        assert_eq!(pre.kind, LoopKind::PreTestWhile);
        assert_eq!(pre.trip_count, 3);
        assert_eq!(pre.final_value, 3);

        // Zero-trip when init == bound
        consts.insert(1, 3);
        let zero_trip = analyze_bounded_block_loop(None, &block_loop, &consts).expect("zero_trip");
        assert_eq!(zero_trip.trip_count, 0);
        assert_eq!(zero_trip.final_value, 3);

        // Reject inner mutation of induction var
        consts.insert(1, 0);
        let dirty = vec![
            Instr::I32Const { value: 9 },
            Instr::LocalSet { index: 1 },
            Instr::LocalGet { index: 1 },
            Instr::I32Const { value: 1 },
            Instr::I32Add,
            Instr::LocalSet { index: 1 },
            Instr::LocalGet { index: 1 },
            Instr::I32Const { value: 4 },
            Instr::I32LtS,
            Instr::BrIf { depth: 0 },
        ];
        assert!(analyze_bounded_loop(None, &dirty, &consts).is_none());

        // Reject > MAX_UNROLL_TRIPS
        let too_long = vec![
            Instr::LocalGet { index: 1 },
            Instr::Drop,
            Instr::LocalGet { index: 1 },
            Instr::I32Const { value: 1 },
            Instr::I32Add,
            Instr::LocalSet { index: 1 },
            Instr::LocalGet { index: 1 },
            Instr::I32Const { value: 100 },
            Instr::I32LtS,
            Instr::BrIf { depth: 0 },
        ];
        assert!(analyze_bounded_loop(None, &too_long, &consts).is_none());

        // Reject symbolic/unknown init
        consts.clear();
        assert!(analyze_bounded_loop(None, &dirty[2..], &consts).is_none());
    }
}
