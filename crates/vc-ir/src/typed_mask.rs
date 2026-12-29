//! WebAssembly single-pass typed value + control-frame stack automaton (`TypedStackMaskState`).
//!
//! Upgrades scalar depth masking (`StackMaskState`) to typed `i32` / `i64` / `f32` value stacks,
//! structured `block` / `loop` / `if` / `else` / `end` control frames, `br_if`, declared locals,
//! bounded linear memory (`i32_load` / `i32_store`), and typed `call_import`s—preserving `100.0%`
//! `validate_module` & Wasm compile validity by construction via exact finite-horizon reachability.

use crate::ast::{Func, FuncSig, ImportDecl, Instr, Module, ValType, PROGRAM_IR_VERSION};
use crate::tokens::TokenError;
use crate::validate::validate_module;

pub const MAX_I32_LITS: usize = 8;
pub const MAX_I64_LITS: usize = 4;

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct TypedValConfig {
    pub params: Vec<ValType>,
    pub result: ValType,
    pub locals: Vec<ValType>,
    pub memory_pages: Option<u32>,
    pub imports: Vec<ImportDecl>,
    pub helpers: Vec<FuncSig>,
    pub max_tokens: usize,
    pub max_control_depth: usize,
    pub allow_arena: bool,
    pub i32_lits: Vec<i32>,
    pub i64_lits: Vec<i64>,
}

impl TypedValConfig {
    pub fn total_locals(&self) -> usize {
        self.params.len() + self.locals.len()
    }

    pub fn local_type(&self, idx: u32) -> Option<ValType> {
        let i = idx as usize;
        if i < self.params.len() {
            Some(self.params[i])
        } else {
            self.locals.get(i - self.params.len()).copied()
        }
    }
}

impl Default for TypedValConfig {
    fn default() -> Self {
        Self {
            params: vec![ValType::I32, ValType::I32],
            result: ValType::I32,
            locals: vec![ValType::I32],
            memory_pages: None,
            imports: vec![],
            helpers: vec![],
            max_tokens: 48,
            max_control_depth: 3,
            allow_arena: false,
            i32_lits: Vec::new(),
            i64_lits: Vec::new(),
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum TypedControlKind {
    Block,
    Loop,
    If,
    ForLoop {
        idx_local: u32,
        bound_local: u32,
        inclusive: bool,
    },
}

#[derive(Clone, Debug, PartialEq)]
pub enum TypedToken {
    Return,
    End,
    Else,
    Block(Option<ValType>),
    Loop,
    If(Option<ValType>),
    BrIf(u32),
    LocalGet(u32),
    LocalSet(u32),
    I32Const(i32),
    I64Const(i64),
    F32Const(f32),
    I32Add,
    I32Sub,
    I32Mul,
    I32And,
    I32Or,
    I32Xor,
    I32Shl,
    I32ShrS,
    I32ShrU,
    I32DivS,
    I32DivU,
    I32RemS,
    I32RemU,
    I32Eq,
    I32Ne,
    I32Eqz,
    I32LtS,
    I32LtU,
    I32GtS,
    I32GtU,
    I32LeS,
    I32LeU,
    I32GeS,
    I32GeU,
    I32Clz,
    I32Ctz,
    I32Popcnt,
    I32Rotl,
    I32Rotr,
    I64Add,
    I64Sub,
    I64Mul,
    I64DivS,
    I64DivU,
    I64RemS,
    I64RemU,
    I64And,
    I64Or,
    I64Xor,
    I64Shl,
    I64ShrS,
    I64ShrU,
    I64Eq,
    I64Ne,
    I64LtS,
    I64GtS,
    I64ExtendI32S,
    I64ExtendI32U,
    I32WrapI64,
    F32ConvertI32S,
    I32TruncF32S,
    F32Add,
    F32Sub,
    F32Mul,
    F32Div,
    F32Eq,
    F32Gt,
    F32Lt,
    F32Le,
    F32Ge,
    F32Neg,
    F32Abs,
    F32Sqrt,
    I32Load(u32),
    I32Store(u32),
    F32Load(u32),
    F32Store(u32),
    I32Load8U(u32),
    I32Store8(u32),
    I64Load(u32),
    I64Store(u32),
    Select,
    Drop,
    CallImport(u32),
    CallLocal(u32),
    ForLt(u32),
    ForLe(u32),
    ForEnd,
    LoadU8Idx,
    LoadI32Idx,
    LoadI64Idx,
    ZeroLocal(u32),
    AccAddLocal(u32),
    AccXorLocal(u32),
    ArenaAlloc,
    ArenaMark,
    ArenaReset,
    ArenaRemaining,
    StoreU8Idx,
    StoreI32Idx,
    StoreI64Idx,
    I32Lit(u8),
    I64Lit(u8),
}

impl TypedToken {
    pub fn name(&self) -> String {
        match self {
            Self::Return => "return".into(),
            Self::End => "end".into(),
            Self::Else => "else".into(),
            Self::Block(None) => "block_void".into(),
            Self::Block(Some(ValType::I32)) => "block_i32".into(),
            Self::Block(Some(ValType::I64)) => "block_i64".into(),
            Self::Block(Some(ValType::F32)) => "block_f32".into(),
            Self::Block(Some(ValType::F64)) => "block_f64".into(),
            Self::Loop => "loop_void".into(),
            Self::If(None) => "if_void".into(),
            Self::If(Some(ValType::I32)) => "if_i32".into(),
            Self::If(Some(ValType::I64)) => "if_i64".into(),
            Self::If(Some(ValType::F32)) => "if_f32".into(),
            Self::If(Some(ValType::F64)) => "if_f64".into(),
            Self::BrIf(d) => format!("br_if_{d}"),
            Self::LocalGet(i) => format!("local_get_{i}"),
            Self::LocalSet(i) => format!("local_set_{i}"),
            Self::I32Const(v) => format!("i32_const_{v}"),
            Self::I64Const(v) => format!("i64_const_{v}"),
            Self::F32Const(v) => format!("f32_const_{v}"),
            Self::I32Add => "i32_add".into(),
            Self::I32Sub => "i32_sub".into(),
            Self::I32Mul => "i32_mul".into(),
            Self::I32And => "i32_and".into(),
            Self::I32Or => "i32_or".into(),
            Self::I32Xor => "i32_xor".into(),
            Self::I32Shl => "i32_shl".into(),
            Self::I32ShrS => "i32_shr_s".into(),
            Self::I32ShrU => "i32_shr_u".into(),
            Self::I32DivS => "i32_div_s".into(),
            Self::I32DivU => "i32_div_u".into(),
            Self::I32RemS => "i32_rem_s".into(),
            Self::I32RemU => "i32_rem_u".into(),
            Self::I32Eq => "i32_eq".into(),
            Self::I32Ne => "i32_ne".into(),
            Self::I32Eqz => "i32_eqz".into(),
            Self::I32LtS => "i32_lt_s".into(),
            Self::I32LtU => "i32_lt_u".into(),
            Self::I32GtS => "i32_gt_s".into(),
            Self::I32GtU => "i32_gt_u".into(),
            Self::I32LeS => "i32_le_s".into(),
            Self::I32LeU => "i32_le_u".into(),
            Self::I32GeS => "i32_ge_s".into(),
            Self::I32GeU => "i32_ge_u".into(),
            Self::I32Clz => "i32_clz".into(),
            Self::I32Ctz => "i32_ctz".into(),
            Self::I32Popcnt => "i32_popcnt".into(),
            Self::I32Rotl => "i32_rotl".into(),
            Self::I32Rotr => "i32_rotr".into(),
            Self::I64Add => "i64_add".into(),
            Self::I64Sub => "i64_sub".into(),
            Self::I64Mul => "i64_mul".into(),
            Self::I64DivS => "i64_div_s".into(),
            Self::I64DivU => "i64_div_u".into(),
            Self::I64RemS => "i64_rem_s".into(),
            Self::I64RemU => "i64_rem_u".into(),
            Self::I64And => "i64_and".into(),
            Self::I64Or => "i64_or".into(),
            Self::I64Xor => "i64_xor".into(),
            Self::I64Shl => "i64_shl".into(),
            Self::I64ShrS => "i64_shr_s".into(),
            Self::I64ShrU => "i64_shr_u".into(),
            Self::I64Eq => "i64_eq".into(),
            Self::I64Ne => "i64_ne".into(),
            Self::I64LtS => "i64_lt_s".into(),
            Self::I64GtS => "i64_gt_s".into(),
            Self::I64ExtendI32S => "i64_extend_i32_s".into(),
            Self::I64ExtendI32U => "i64_extend_i32_u".into(),
            Self::I32WrapI64 => "i32_wrap_i64".into(),
            Self::F32ConvertI32S => "f32_convert_i32_s".into(),
            Self::I32TruncF32S => "i32_trunc_f32_s".into(),
            Self::F32Add => "f32_add".into(),
            Self::F32Sub => "f32_sub".into(),
            Self::F32Mul => "f32_mul".into(),
            Self::F32Div => "f32_div".into(),
            Self::F32Eq => "f32_eq".into(),
            Self::F32Gt => "f32_gt".into(),
            Self::F32Lt => "f32_lt".into(),
            Self::F32Le => "f32_le".into(),
            Self::F32Ge => "f32_ge".into(),
            Self::F32Neg => "f32_neg".into(),
            Self::F32Abs => "f32_abs".into(),
            Self::F32Sqrt => "f32_sqrt".into(),
            Self::I32Load(off) => format!("i32_load_{off}"),
            Self::I32Store(off) => format!("i32_store_{off}"),
            Self::F32Load(off) => format!("f32_load_{off}"),
            Self::F32Store(off) => format!("f32_store_{off}"),
            Self::I32Load8U(off) => format!("i32_load8_u_{off}"),
            Self::I32Store8(off) => format!("i32_store8_{off}"),
            Self::I64Load(off) => format!("i64_load_{off}"),
            Self::I64Store(off) => format!("i64_store_{off}"),
            Self::Select => "select".into(),
            Self::Drop => "drop".into(),
            Self::CallImport(i) => format!("call_import_{i}"),
            Self::CallLocal(i) => format!("call_local_{i}"),
            Self::ForLt(k) => format!("for_lt_l{k}"),
            Self::ForLe(k) => format!("for_le_l{k}"),
            Self::ForEnd => "for_end".into(),
            Self::LoadU8Idx => "load_u8_idx".into(),
            Self::LoadI32Idx => "load_i32_idx".into(),
            Self::LoadI64Idx => "load_i64_idx".into(),
            Self::ZeroLocal(k) => format!("zero_l{k}"),
            Self::AccAddLocal(k) => format!("acc_add_l{k}"),
            Self::AccXorLocal(k) => format!("acc_xor_l{k}"),
            Self::ArenaAlloc => "arena_alloc".into(),
            Self::ArenaMark => "arena_mark".into(),
            Self::ArenaReset => "arena_reset".into(),
            Self::ArenaRemaining => "arena_remaining".into(),
            Self::StoreU8Idx => "store_u8_idx".into(),
            Self::StoreI32Idx => "store_i32_idx".into(),
            Self::StoreI64Idx => "store_i64_idx".into(),
            Self::I32Lit(k) => format!("i32_lit_{k}"),
            Self::I64Lit(k) => format!("i64_lit_{k}"),
        }
    }
}

#[derive(Clone, Debug)]
struct OpenFrame {
    kind: TypedControlKind,
    base_len: usize,
    result: Option<ValType>,
    in_else: bool,
    then_body: Vec<Instr>,
    body: Vec<Instr>,
}

type Transition = (Vec<ValType>, Vec<OpenFrame>, bool);

/// Finite-horizon WebAssembly typed stack + control-frame automaton.
#[derive(Clone, Debug)]
pub struct TypedStackMaskState {
    cfg: TypedValConfig,
    vocab: Vec<TypedToken>,
    stack: Vec<ValType>,
    frames: Vec<OpenFrame>,
    root_body: Vec<Instr>,
    extra_locals: Vec<ValType>,
    arena_scratch: Option<(u32, u32, u32)>,
    store_i64_scratch: Option<u32>,
    steps_taken: usize,
    finished: bool,
}

impl TypedStackMaskState {
    pub fn new(cfg: TypedValConfig) -> Result<Self, TokenError> {
        if cfg.allow_arena && cfg.memory_pages.is_none() {
            return Err(TokenError::UnsupportedInstr(
                "allow_arena requires memory_pages",
            ));
        }
        let mut vocab = vec![
            TypedToken::Return,
            TypedToken::End,
            TypedToken::Else,
            TypedToken::Block(None),
            TypedToken::Block(Some(ValType::I32)),
            TypedToken::Block(Some(ValType::I64)),
            TypedToken::Block(Some(ValType::F32)),
            TypedToken::Loop,
            TypedToken::If(None),
            TypedToken::If(Some(ValType::I32)),
            TypedToken::If(Some(ValType::I64)),
            TypedToken::If(Some(ValType::F32)),
            TypedToken::I32Const(0),
            TypedToken::I32Const(1),
            TypedToken::I32Const(2),
            TypedToken::I32Const(3),
            TypedToken::I32Const(4),
            TypedToken::I32Const(8),
            TypedToken::I32Const(10),
            TypedToken::I32Const(16),
            TypedToken::I32Const(32),
            TypedToken::I32Const(100),
            TypedToken::I32Const(255),
            TypedToken::I32Const(-1),
            TypedToken::I64Const(0),
            TypedToken::I64Const(1),
            TypedToken::F32Const(0.0),
            TypedToken::F32Const(1.0),
            TypedToken::I32Add,
            TypedToken::I32Sub,
            TypedToken::I32Mul,
            TypedToken::I32And,
            TypedToken::I32Or,
            TypedToken::I32Xor,
            TypedToken::I32Shl,
            TypedToken::I32ShrS,
            TypedToken::I32ShrU,
            TypedToken::I32DivS,
            TypedToken::I32DivU,
            TypedToken::I32RemS,
            TypedToken::I32RemU,
            TypedToken::I32Eq,
            TypedToken::I32Ne,
            TypedToken::I32Eqz,
            TypedToken::I32LtS,
            TypedToken::I32LtU,
            TypedToken::I32GtS,
            TypedToken::I32GtU,
            TypedToken::I32LeS,
            TypedToken::I32LeU,
            TypedToken::I32GeS,
            TypedToken::I32GeU,
            TypedToken::I32Clz,
            TypedToken::I32Ctz,
            TypedToken::I32Popcnt,
            TypedToken::I32Rotl,
            TypedToken::I32Rotr,
            TypedToken::I64Add,
            TypedToken::I64Sub,
            TypedToken::I64Mul,
            TypedToken::I64DivS,
            TypedToken::I64DivU,
            TypedToken::I64RemS,
            TypedToken::I64RemU,
            TypedToken::I64And,
            TypedToken::I64Or,
            TypedToken::I64Xor,
            TypedToken::I64Shl,
            TypedToken::I64ShrS,
            TypedToken::I64ShrU,
            TypedToken::I64Eq,
            TypedToken::I64Ne,
            TypedToken::I64LtS,
            TypedToken::I64GtS,
            TypedToken::I64ExtendI32S,
            TypedToken::I64ExtendI32U,
            TypedToken::I32WrapI64,
            TypedToken::F32ConvertI32S,
            TypedToken::I32TruncF32S,
            TypedToken::F32Add,
            TypedToken::F32Sub,
            TypedToken::F32Mul,
            TypedToken::F32Div,
            TypedToken::F32Eq,
            TypedToken::F32Gt,
            TypedToken::F32Lt,
            TypedToken::F32Le,
            TypedToken::F32Ge,
            TypedToken::F32Neg,
            TypedToken::F32Abs,
            TypedToken::F32Sqrt,
            TypedToken::Select,
            TypedToken::Drop,
        ];
        for i in 0..cfg.total_locals() {
            vocab.push(TypedToken::LocalGet(i as u32));
            vocab.push(TypedToken::LocalSet(i as u32));
        }
        for d in 0..cfg.max_control_depth.min(3) {
            vocab.push(TypedToken::BrIf(d as u32));
        }
        if cfg.memory_pages.is_some() {
            vocab.push(TypedToken::I32Load(0));
            vocab.push(TypedToken::I32Load(4));
            vocab.push(TypedToken::I32Load(8));
            vocab.push(TypedToken::I32Load(12));
            vocab.push(TypedToken::I32Store(0));
            vocab.push(TypedToken::I32Store(4));
            vocab.push(TypedToken::I32Store(8));
            vocab.push(TypedToken::I32Store(12));
            vocab.push(TypedToken::F32Load(0));
            vocab.push(TypedToken::F32Load(4));
            vocab.push(TypedToken::F32Store(0));
            vocab.push(TypedToken::F32Store(4));
            vocab.push(TypedToken::I32Load8U(0));
            vocab.push(TypedToken::I32Store8(0));
            vocab.push(TypedToken::I64Load(0));
            vocab.push(TypedToken::I64Store(0));
        }
        for i in 0..cfg.imports.len() {
            vocab.push(TypedToken::CallImport(i as u32));
        }
        for i in 0..cfg.helpers.len() {
            vocab.push(TypedToken::CallLocal(i as u32));
        }
        let mut has_for_macro = false;
        for k in 1u32..=4 {
            if cfg.local_type(k) == Some(ValType::I32) {
                vocab.push(TypedToken::ForLt(k));
                has_for_macro = true;
            }
        }
        if cfg.local_type(3) == Some(ValType::I32) {
            vocab.push(TypedToken::ForLe(3));
            has_for_macro = true;
        }
        if has_for_macro {
            vocab.push(TypedToken::ForEnd);
        }
        if cfg.memory_pages.is_some() {
            vocab.push(TypedToken::LoadU8Idx);
            vocab.push(TypedToken::LoadI32Idx);
            vocab.push(TypedToken::LoadI64Idx);
        }
        for k in 1u32..=2 {
            if cfg.local_type(k) == Some(ValType::I32) {
                vocab.push(TypedToken::ZeroLocal(k));
                vocab.push(TypedToken::AccAddLocal(k));
                vocab.push(TypedToken::AccXorLocal(k));
            }
        }
        if cfg.allow_arena && cfg.memory_pages.is_some() {
            vocab.push(TypedToken::ArenaAlloc);
            vocab.push(TypedToken::ArenaMark);
            vocab.push(TypedToken::ArenaReset);
            vocab.push(TypedToken::ArenaRemaining);
            vocab.push(TypedToken::StoreU8Idx);
            vocab.push(TypedToken::StoreI32Idx);
            vocab.push(TypedToken::StoreI64Idx);
        }
        for k in 0..cfg.i32_lits.len().min(MAX_I32_LITS) {
            vocab.push(TypedToken::I32Lit(k as u8));
        }
        for k in 0..cfg.i64_lits.len().min(MAX_I64_LITS) {
            vocab.push(TypedToken::I64Lit(k as u8));
        }

        let mut cfg = cfg;
        cfg.max_tokens = cfg.max_tokens.max(4);
        Ok(Self {
            cfg,
            vocab,
            stack: Vec::new(),
            frames: Vec::new(),
            root_body: Vec::new(),
            extra_locals: Vec::new(),
            arena_scratch: None,
            store_i64_scratch: None,
            steps_taken: 0,
            finished: false,
        })
    }

    pub fn vocab(&self) -> &[TypedToken] {
        &self.vocab
    }

    pub fn vocab_size(&self) -> usize {
        self.vocab.len()
    }

    pub fn stack(&self) -> &[ValType] {
        &self.stack
    }

    pub fn control_depth(&self) -> usize {
        self.frames.len()
    }

    pub fn is_finished(&self) -> bool {
        self.finished
    }

    pub fn steps_taken(&self) -> usize {
        self.steps_taken
    }

    pub fn valid_mask(&self) -> Vec<bool> {
        let Some(remaining) = self.remaining_after_step() else {
            return vec![false; self.vocab.len()];
        };
        self.vocab
            .iter()
            .map(|tok| self.viable_transition(tok, remaining).is_some())
            .collect()
    }

    pub fn step(&mut self, id: usize) -> Result<bool, TokenError> {
        let tok = self.vocab.get(id).ok_or(TokenError::InvalidTokenId(id))?;
        let transition = self
            .remaining_after_step()
            .and_then(|remaining| self.viable_transition(tok, remaining))
            .ok_or(TokenError::MaskedToken("typed_token"))?;
        self.apply_token(tok.clone(), transition)
    }

    fn remaining_after_step(&self) -> Option<usize> {
        if self.finished {
            return None;
        }
        self.cfg
            .max_tokens
            .saturating_sub(self.steps_taken)
            .checked_sub(1)
    }

    fn viable_transition(&self, tok: &TypedToken, remaining: usize) -> Option<Transition> {
        self.try_transition(tok)
            .filter(|(next_stack, next_frames, finished)| {
                *finished
                    || simulate_min_close(next_stack, next_frames, self.cfg.result) <= remaining
            })
    }

    fn current_base(&self) -> usize {
        self.frames.last().map_or(0, |f| f.base_len)
    }

    fn try_transition(&self, tok: &TypedToken) -> Option<Transition> {
        let base = self.current_base();
        let mut st = self.stack.clone();
        let mut fr = self.frames.clone();

        match tok {
            TypedToken::Return => {
                if fr.is_empty() && st == [self.cfg.result] {
                    return Some((st, fr, true));
                }
                return None;
            }
            TypedToken::Else => {
                let top = fr.last_mut()?;
                if top.kind != TypedControlKind::If || top.in_else {
                    return None;
                }
                if !excess_matches(&st[top.base_len..], top.result) {
                    return None;
                }
                st.truncate(top.base_len);
                top.in_else = true;
                return Some((st, fr, false));
            }
            TypedToken::End => {
                let top = fr.pop()?;
                if matches!(top.kind, TypedControlKind::ForLoop { .. }) {
                    return None;
                }
                if top.kind == TypedControlKind::If && !top.in_else && top.result.is_some() {
                    return None;
                }
                if !excess_matches(&st[top.base_len..], top.result) {
                    return None;
                }
                return Some((st, fr, false));
            }
            TypedToken::ForEnd => {
                let top = fr.pop()?;
                if !matches!(top.kind, TypedControlKind::ForLoop { .. }) {
                    return None;
                }
                if !excess_matches(&st[top.base_len..], None) {
                    return None;
                }
                return Some((st, fr, false));
            }
            TypedToken::ForLt(k) | TypedToken::ForLe(k) => {
                if fr.len() >= self.cfg.max_control_depth {
                    return None;
                }
                if self.cfg.local_type(*k) != Some(ValType::I32) {
                    return None;
                }
                pop_typed(&mut st, base, ValType::I32)?;
                pop_typed(&mut st, base, ValType::I32)?;
                let inclusive = matches!(tok, TypedToken::ForLe(_));
                fr.push(OpenFrame {
                    kind: TypedControlKind::ForLoop {
                        idx_local: *k,
                        bound_local: 0,
                        inclusive,
                    },
                    base_len: st.len(),
                    result: None,
                    in_else: false,
                    then_body: Vec::new(),
                    body: Vec::new(),
                });
                return Some((st, fr, false));
            }
            TypedToken::Block(res) => {
                if fr.len() >= self.cfg.max_control_depth {
                    return None;
                }
                fr.push(OpenFrame {
                    kind: TypedControlKind::Block,
                    base_len: st.len(),
                    result: *res,
                    in_else: false,
                    then_body: Vec::new(),
                    body: Vec::new(),
                });
                return Some((st, fr, false));
            }
            TypedToken::Loop => {
                if fr.len() >= self.cfg.max_control_depth {
                    return None;
                }
                fr.push(OpenFrame {
                    kind: TypedControlKind::Loop,
                    base_len: st.len(),
                    result: None,
                    in_else: false,
                    then_body: Vec::new(),
                    body: Vec::new(),
                });
                return Some((st, fr, false));
            }
            TypedToken::If(res) => {
                if fr.len() >= self.cfg.max_control_depth {
                    return None;
                }
                if st.len() <= base || *st.last()? != ValType::I32 {
                    return None;
                }
                st.pop();
                fr.push(OpenFrame {
                    kind: TypedControlKind::If,
                    base_len: st.len(),
                    result: *res,
                    in_else: false,
                    then_body: Vec::new(),
                    body: Vec::new(),
                });
                return Some((st, fr, false));
            }
            TypedToken::BrIf(depth) => {
                let d = *depth as usize;
                let target_idx = fr.len().checked_sub(1 + d)?;
                if fr[target_idx..]
                    .iter()
                    .any(|f| matches!(f.kind, TypedControlKind::ForLoop { .. }))
                {
                    return None;
                }
                if st.len() <= base || *st.last()? != ValType::I32 {
                    return None;
                }
                st.pop();
                let label_ty = match fr[target_idx].kind {
                    TypedControlKind::Loop | TypedControlKind::ForLoop { .. } => None,
                    TypedControlKind::Block | TypedControlKind::If => fr[target_idx].result,
                };
                if let Some(t) = label_ty {
                    if st.len() <= base || *st.last()? != t {
                        return None;
                    }
                }
                return Some((st, fr, false));
            }
            TypedToken::LocalGet(idx) => {
                let ty = self.cfg.local_type(*idx)?;
                st.push(ty);
            }
            TypedToken::LocalSet(idx) => {
                let want = self.cfg.local_type(*idx)?;
                pop_typed(&mut st, base, want)?;
            }
            TypedToken::I32Const(_) => st.push(ValType::I32),
            TypedToken::I64Const(_) => st.push(ValType::I64),
            TypedToken::F32Const(_) => st.push(ValType::F32),
            TypedToken::I32Lit(k) => {
                let idx = *k as usize;
                if idx >= MAX_I32_LITS || idx >= self.cfg.i32_lits.len() {
                    return None;
                }
                st.push(ValType::I32);
            }
            TypedToken::I64Lit(k) => {
                let idx = *k as usize;
                if idx >= MAX_I64_LITS || idx >= self.cfg.i64_lits.len() {
                    return None;
                }
                st.push(ValType::I64);
            }
            TypedToken::I32Add
            | TypedToken::I32Sub
            | TypedToken::I32Mul
            | TypedToken::I32And
            | TypedToken::I32Or
            | TypedToken::I32Xor
            | TypedToken::I32Shl
            | TypedToken::I32ShrS
            | TypedToken::I32ShrU
            | TypedToken::I32DivS
            | TypedToken::I32DivU
            | TypedToken::I32RemS
            | TypedToken::I32RemU
            | TypedToken::I32Rotl
            | TypedToken::I32Rotr
            | TypedToken::I32Eq
            | TypedToken::I32Ne
            | TypedToken::I32LtS
            | TypedToken::I32LtU
            | TypedToken::I32GtS
            | TypedToken::I32GtU
            | TypedToken::I32LeS
            | TypedToken::I32LeU
            | TypedToken::I32GeS
            | TypedToken::I32GeU => {
                pop_typed(&mut st, base, ValType::I32)?;
                pop_typed(&mut st, base, ValType::I32)?;
                st.push(ValType::I32);
            }
            TypedToken::I32Eqz
            | TypedToken::I32Clz
            | TypedToken::I32Ctz
            | TypedToken::I32Popcnt => {
                pop_typed(&mut st, base, ValType::I32)?;
                st.push(ValType::I32);
            }
            TypedToken::I64Add
            | TypedToken::I64Sub
            | TypedToken::I64Mul
            | TypedToken::I64DivS
            | TypedToken::I64DivU
            | TypedToken::I64RemS
            | TypedToken::I64RemU
            | TypedToken::I64And
            | TypedToken::I64Or
            | TypedToken::I64Xor
            | TypedToken::I64Shl
            | TypedToken::I64ShrS
            | TypedToken::I64ShrU => {
                pop_typed(&mut st, base, ValType::I64)?;
                pop_typed(&mut st, base, ValType::I64)?;
                st.push(ValType::I64);
            }
            TypedToken::I64Eq | TypedToken::I64Ne | TypedToken::I64LtS | TypedToken::I64GtS => {
                pop_typed(&mut st, base, ValType::I64)?;
                pop_typed(&mut st, base, ValType::I64)?;
                st.push(ValType::I32);
            }
            TypedToken::I64ExtendI32S | TypedToken::I64ExtendI32U => {
                pop_typed(&mut st, base, ValType::I32)?;
                st.push(ValType::I64);
            }
            TypedToken::I32WrapI64 => {
                pop_typed(&mut st, base, ValType::I64)?;
                st.push(ValType::I32);
            }
            TypedToken::F32ConvertI32S => {
                pop_typed(&mut st, base, ValType::I32)?;
                st.push(ValType::F32);
            }
            TypedToken::I32TruncF32S => {
                pop_typed(&mut st, base, ValType::F32)?;
                st.push(ValType::I32);
            }
            TypedToken::F32Add | TypedToken::F32Sub | TypedToken::F32Mul | TypedToken::F32Div => {
                pop_typed(&mut st, base, ValType::F32)?;
                pop_typed(&mut st, base, ValType::F32)?;
                st.push(ValType::F32);
            }
            TypedToken::F32Eq
            | TypedToken::F32Gt
            | TypedToken::F32Lt
            | TypedToken::F32Le
            | TypedToken::F32Ge => {
                pop_typed(&mut st, base, ValType::F32)?;
                pop_typed(&mut st, base, ValType::F32)?;
                st.push(ValType::I32);
            }
            TypedToken::F32Neg | TypedToken::F32Abs | TypedToken::F32Sqrt => {
                pop_typed(&mut st, base, ValType::F32)?;
                st.push(ValType::F32);
            }
            TypedToken::I32Load(_) | TypedToken::I32Load8U(_) => {
                self.cfg.memory_pages?;
                pop_typed(&mut st, base, ValType::I32)?;
                st.push(ValType::I32);
            }
            TypedToken::I32Store(_) | TypedToken::I32Store8(_) => {
                self.cfg.memory_pages?;
                pop_typed(&mut st, base, ValType::I32)?;
                pop_typed(&mut st, base, ValType::I32)?;
            }
            TypedToken::F32Load(_) => {
                self.cfg.memory_pages?;
                pop_typed(&mut st, base, ValType::I32)?;
                st.push(ValType::F32);
            }
            TypedToken::F32Store(_) => {
                self.cfg.memory_pages?;
                pop_typed(&mut st, base, ValType::F32)?;
                pop_typed(&mut st, base, ValType::I32)?;
            }
            TypedToken::I64Load(_) => {
                self.cfg.memory_pages?;
                pop_typed(&mut st, base, ValType::I32)?;
                st.push(ValType::I64);
            }
            TypedToken::I64Store(_) => {
                self.cfg.memory_pages?;
                pop_typed(&mut st, base, ValType::I64)?;
                pop_typed(&mut st, base, ValType::I32)?;
            }
            TypedToken::Select => {
                pop_typed(&mut st, base, ValType::I32)?;
                if st.len() < base + 2 {
                    return None;
                }
                let v2 = st.pop()?;
                let v1 = st.pop()?;
                if v1 != v2 {
                    return None;
                }
                st.push(v1);
            }
            TypedToken::Drop => {
                if st.len() <= base {
                    return None;
                }
                st.pop()?;
            }
            TypedToken::CallImport(idx) => {
                let imp = self.cfg.imports.get(*idx as usize)?;
                for &pty in imp.sig.params.iter().rev() {
                    pop_typed(&mut st, base, pty)?;
                }
                st.push(imp.sig.results[0]);
            }
            TypedToken::CallLocal(idx) => {
                let sig = self.cfg.helpers.get(*idx as usize)?;
                if sig.results.len() != 1 {
                    return None;
                }
                for &pty in sig.params.iter().rev() {
                    pop_typed(&mut st, base, pty)?;
                }
                st.push(sig.results[0]);
            }
            TypedToken::LoadU8Idx | TypedToken::LoadI32Idx => {
                self.cfg.memory_pages?;
                pop_typed(&mut st, base, ValType::I32)?;
                pop_typed(&mut st, base, ValType::I32)?;
                st.push(ValType::I32);
            }
            TypedToken::LoadI64Idx => {
                self.cfg.memory_pages?;
                pop_typed(&mut st, base, ValType::I32)?;
                pop_typed(&mut st, base, ValType::I32)?;
                st.push(ValType::I64);
            }
            TypedToken::ZeroLocal(k) => {
                if self.cfg.local_type(*k) != Some(ValType::I32) {
                    return None;
                }
            }
            TypedToken::AccAddLocal(k) | TypedToken::AccXorLocal(k) => {
                if self.cfg.local_type(*k) != Some(ValType::I32) {
                    return None;
                }
                pop_typed(&mut st, base, ValType::I32)?;
            }
            TypedToken::ArenaAlloc => {
                if !self.cfg.allow_arena
                    || self.cfg.memory_pages.is_none()
                    || fr.len() + 2 > crate::limits::MAX_CONTROL_DEPTH
                {
                    return None;
                }
                pop_typed(&mut st, base, ValType::I32)?;
                st.push(ValType::I32);
            }
            TypedToken::ArenaMark | TypedToken::ArenaRemaining => {
                if !self.cfg.allow_arena
                    || self.cfg.memory_pages.is_none()
                    || fr.len() + 2 > crate::limits::MAX_CONTROL_DEPTH
                {
                    return None;
                }
                st.push(ValType::I32);
            }
            TypedToken::ArenaReset => {
                if !self.cfg.allow_arena
                    || self.cfg.memory_pages.is_none()
                    || fr.len() + 2 > crate::limits::MAX_CONTROL_DEPTH
                {
                    return None;
                }
                pop_typed(&mut st, base, ValType::I32)?;
            }
            TypedToken::StoreU8Idx | TypedToken::StoreI32Idx => {
                if !self.cfg.allow_arena || self.cfg.memory_pages.is_none() {
                    return None;
                }
                pop_typed(&mut st, base, ValType::I32)?;
                pop_typed(&mut st, base, ValType::I32)?;
                pop_typed(&mut st, base, ValType::I32)?;
            }
            TypedToken::StoreI64Idx => {
                if !self.cfg.allow_arena || self.cfg.memory_pages.is_none() {
                    return None;
                }
                pop_typed(&mut st, base, ValType::I64)?;
                pop_typed(&mut st, base, ValType::I32)?;
                pop_typed(&mut st, base, ValType::I32)?;
            }
        }
        Some((st, fr, false))
    }

    fn apply_token(&mut self, tok: TypedToken, transition: Transition) -> Result<bool, TokenError> {
        let (next_st, mut next_fr, finished) = transition;
        match tok {
            TypedToken::Return => {
                self.root_body.push(Instr::Return);
                self.stack = next_st;
                self.frames = next_fr;
                self.steps_taken += 1;
                self.finished = true;
                return Ok(true);
            }
            TypedToken::Block(_) | TypedToken::Loop | TypedToken::If(_) => {
                self.stack = next_st;
                self.frames = next_fr;
            }
            TypedToken::ForLt(k) | TypedToken::ForLe(k) => {
                let inclusive = matches!(tok, TypedToken::ForLe(_));
                let bound_local = (self.cfg.total_locals() + self.extra_locals.len()) as u32;
                self.extra_locals.push(ValType::I32);
                let init_instrs = [
                    Instr::LocalSet { index: bound_local },
                    Instr::LocalSet { index: k },
                ];
                if let Some(pidx) = next_fr.len().checked_sub(2) {
                    next_fr[pidx].body.extend(init_instrs);
                } else {
                    self.root_body.extend(init_instrs);
                }
                if let Some(top) = next_fr.last_mut() {
                    top.kind = TypedControlKind::ForLoop {
                        idx_local: k,
                        bound_local,
                        inclusive,
                    };
                }
                self.stack = next_st;
                self.frames = next_fr;
            }
            TypedToken::ForEnd => {
                let closed = self
                    .frames
                    .pop()
                    .ok_or(TokenError::MaskedToken("for_end"))?;
                let TypedControlKind::ForLoop {
                    idx_local,
                    bound_local,
                    inclusive,
                } = closed.kind
                else {
                    return Err(TokenError::MaskedToken("for_end"));
                };
                let mut loop_body = Vec::with_capacity(closed.body.len() + 10);
                loop_body.push(Instr::LocalGet { index: idx_local });
                loop_body.push(Instr::LocalGet { index: bound_local });
                if inclusive {
                    loop_body.push(Instr::I32GtS);
                    loop_body.push(Instr::BrIf { depth: 1 });
                } else {
                    loop_body.push(Instr::I32LtS);
                    loop_body.push(Instr::I32Eqz);
                    loop_body.push(Instr::BrIf { depth: 1 });
                }
                loop_body.extend(closed.body);
                loop_body.push(Instr::LocalGet { index: idx_local });
                loop_body.push(Instr::I32Const { value: 1 });
                loop_body.push(Instr::I32Add);
                loop_body.push(Instr::LocalSet { index: idx_local });
                loop_body.push(Instr::Br { depth: 0 });
                let instr = Instr::Block {
                    result: None,
                    body: vec![Instr::Loop {
                        result: None,
                        body: loop_body,
                    }],
                };
                if let Some(parent) = self.frames.last_mut() {
                    parent.body.push(instr);
                } else {
                    self.root_body.push(instr);
                }
                self.stack = next_st;
            }
            TypedToken::LoadU8Idx => {
                let target = self
                    .frames
                    .last_mut()
                    .map_or(&mut self.root_body, |f| &mut f.body);
                target.extend([Instr::I32Add, Instr::I32Load8U { offset: 0 }]);
                self.stack = next_st;
            }
            TypedToken::LoadI32Idx => {
                let target = self
                    .frames
                    .last_mut()
                    .map_or(&mut self.root_body, |f| &mut f.body);
                target.extend([
                    Instr::I32Const { value: 2 },
                    Instr::I32Shl,
                    Instr::I32Add,
                    Instr::I32Load { offset: 0 },
                ]);
                self.stack = next_st;
            }
            TypedToken::LoadI64Idx => {
                let target = self
                    .frames
                    .last_mut()
                    .map_or(&mut self.root_body, |f| &mut f.body);
                target.extend([
                    Instr::I32Const { value: 3 },
                    Instr::I32Shl,
                    Instr::I32Add,
                    Instr::I64Load { offset: 0 },
                ]);
                self.stack = next_st;
            }
            TypedToken::ZeroLocal(k) => {
                let target = self
                    .frames
                    .last_mut()
                    .map_or(&mut self.root_body, |f| &mut f.body);
                target.extend([Instr::I32Const { value: 0 }, Instr::LocalSet { index: k }]);
                self.stack = next_st;
            }
            TypedToken::AccAddLocal(k) => {
                let target = self
                    .frames
                    .last_mut()
                    .map_or(&mut self.root_body, |f| &mut f.body);
                target.extend([
                    Instr::LocalGet { index: k },
                    Instr::I32Add,
                    Instr::LocalSet { index: k },
                ]);
                self.stack = next_st;
            }
            TypedToken::AccXorLocal(k) => {
                let target = self
                    .frames
                    .last_mut()
                    .map_or(&mut self.root_body, |f| &mut f.body);
                target.extend([
                    Instr::LocalGet { index: k },
                    Instr::I32Xor,
                    Instr::LocalSet { index: k },
                ]);
                self.stack = next_st;
            }
            TypedToken::ArenaMark => {
                let (_, tmp_cur, _) = self.ensure_arena_scratch();
                let limit = self.arena_limit_bytes();
                let target = self
                    .frames
                    .last_mut()
                    .map_or(&mut self.root_body, |f| &mut f.body);
                target.extend(emit_load_clamped_cursor(tmp_cur, limit));
                target.push(Instr::LocalGet { index: tmp_cur });
                self.stack = next_st;
            }
            TypedToken::ArenaRemaining => {
                let (_, tmp_cur, _) = self.ensure_arena_scratch();
                let limit = self.arena_limit_bytes();
                let target = self
                    .frames
                    .last_mut()
                    .map_or(&mut self.root_body, |f| &mut f.body);
                target.extend(emit_load_clamped_cursor(tmp_cur, limit));
                target.extend([
                    Instr::I32Const { value: limit },
                    Instr::LocalGet { index: tmp_cur },
                    Instr::I32Sub,
                ]);
                self.stack = next_st;
            }
            TypedToken::ArenaReset => {
                let (tmp_mark, tmp_cur, _) = self.ensure_arena_scratch();
                let limit = self.arena_limit_bytes();
                let arena_base = crate::limits::ARENA_BASE_ADDR as i32;
                let arena_cursor = crate::limits::ARENA_CURSOR_ADDR as i32;
                let target = self
                    .frames
                    .last_mut()
                    .map_or(&mut self.root_body, |f| &mut f.body);
                target.push(Instr::LocalSet { index: tmp_mark });
                target.extend(emit_load_clamped_cursor(tmp_cur, limit));
                target.extend([
                    Instr::LocalGet { index: tmp_mark },
                    Instr::I32Const { value: arena_base },
                    Instr::I32LtU,
                    Instr::IfElse {
                        result: None,
                        then_body: vec![
                            Instr::I32Const { value: arena_base },
                            Instr::LocalSet { index: tmp_mark },
                        ],
                        else_body: vec![
                            Instr::LocalGet { index: tmp_mark },
                            Instr::LocalGet { index: tmp_cur },
                            Instr::I32GtU,
                            Instr::IfElse {
                                result: None,
                                then_body: vec![
                                    Instr::LocalGet { index: tmp_cur },
                                    Instr::LocalSet { index: tmp_mark },
                                ],
                                else_body: Vec::new(),
                            },
                        ],
                    },
                    Instr::I32Const {
                        value: arena_cursor,
                    },
                    Instr::LocalGet { index: tmp_mark },
                    Instr::I32Store { offset: 0 },
                ]);
                self.stack = next_st;
            }
            TypedToken::ArenaAlloc => {
                let (tmp_size, tmp_cur, tmp_end) = self.ensure_arena_scratch();
                let limit = self.arena_limit_bytes();
                let align_mask = (crate::limits::ARENA_ALIGN - 1) as i32;
                let align_inv = !align_mask;
                let arena_cursor = crate::limits::ARENA_CURSOR_ADDR as i32;
                let target = self
                    .frames
                    .last_mut()
                    .map_or(&mut self.root_body, |f| &mut f.body);
                target.push(Instr::LocalSet { index: tmp_size });
                target.extend(emit_load_clamped_cursor(tmp_cur, limit));
                target.extend([
                    // Align cursor up to ARENA_ALIGN (8 bytes).
                    Instr::LocalGet { index: tmp_cur },
                    Instr::I32Const { value: align_mask },
                    Instr::I32Add,
                    Instr::I32Const { value: align_inv },
                    Instr::I32And,
                    Instr::LocalSet { index: tmp_cur },
                    // Single unsigned check catches negative sizes, wraparound, and OOM.
                    Instr::LocalGet { index: tmp_size },
                    Instr::I32Const { value: limit },
                    Instr::LocalGet { index: tmp_cur },
                    Instr::I32Sub,
                    Instr::I32GtU,
                    Instr::IfElse {
                        result: Some(ValType::I32),
                        then_body: vec![Instr::I32Const { value: 0 }],
                        else_body: vec![
                            Instr::LocalGet { index: tmp_cur },
                            Instr::LocalGet { index: tmp_size },
                            Instr::I32Const { value: align_mask },
                            Instr::I32Add,
                            Instr::I32Const { value: align_inv },
                            Instr::I32And,
                            Instr::I32Add,
                            Instr::LocalSet { index: tmp_end },
                            Instr::I32Const {
                                value: arena_cursor,
                            },
                            Instr::LocalGet { index: tmp_end },
                            Instr::I32Store { offset: 0 },
                            Instr::LocalGet { index: tmp_cur },
                        ],
                    },
                ]);
                self.stack = next_st;
            }
            TypedToken::StoreU8Idx => {
                let (tmp_val, _, _) = self.ensure_arena_scratch();
                let target = self
                    .frames
                    .last_mut()
                    .map_or(&mut self.root_body, |f| &mut f.body);
                target.extend([
                    Instr::LocalSet { index: tmp_val },
                    Instr::I32Add,
                    Instr::LocalGet { index: tmp_val },
                    Instr::I32Store8 { offset: 0 },
                ]);
                self.stack = next_st;
            }
            TypedToken::StoreI32Idx => {
                let (tmp_val, _, _) = self.ensure_arena_scratch();
                let target = self
                    .frames
                    .last_mut()
                    .map_or(&mut self.root_body, |f| &mut f.body);
                target.extend([
                    Instr::LocalSet { index: tmp_val },
                    Instr::I32Const { value: 2 },
                    Instr::I32Shl,
                    Instr::I32Add,
                    Instr::LocalGet { index: tmp_val },
                    Instr::I32Store { offset: 0 },
                ]);
                self.stack = next_st;
            }
            TypedToken::StoreI64Idx => {
                let tmp_i64 = self.ensure_store_i64_scratch();
                let target = self
                    .frames
                    .last_mut()
                    .map_or(&mut self.root_body, |f| &mut f.body);
                target.extend([
                    Instr::LocalSet { index: tmp_i64 },
                    Instr::I32Const { value: 3 },
                    Instr::I32Shl,
                    Instr::I32Add,
                    Instr::LocalGet { index: tmp_i64 },
                    Instr::I64Store { offset: 0 },
                ]);
                self.stack = next_st;
            }
            TypedToken::I32Lit(k) => {
                let idx = k as usize;
                let value = *self
                    .cfg
                    .i32_lits
                    .get(idx)
                    .filter(|_| idx < MAX_I32_LITS)
                    .ok_or(TokenError::MaskedToken("i32_lit"))?;
                let target = self
                    .frames
                    .last_mut()
                    .map_or(&mut self.root_body, |f| &mut f.body);
                target.push(Instr::I32Const { value });
                self.stack = next_st;
            }
            TypedToken::I64Lit(k) => {
                let idx = k as usize;
                let value = *self
                    .cfg
                    .i64_lits
                    .get(idx)
                    .filter(|_| idx < MAX_I64_LITS)
                    .ok_or(TokenError::MaskedToken("i64_lit"))?;
                let target = self
                    .frames
                    .last_mut()
                    .map_or(&mut self.root_body, |f| &mut f.body);
                target.push(Instr::I64Const { value });
                self.stack = next_st;
            }
            TypedToken::Else => {
                if let Some(top) = next_fr.last_mut() {
                    top.then_body = std::mem::take(&mut top.body);
                }
                self.stack = next_st;
                self.frames = next_fr;
            }
            TypedToken::End => {
                let closed = self.frames.pop().ok_or(TokenError::MaskedToken("end"))?;
                let instr = match closed.kind {
                    TypedControlKind::Block => Instr::Block {
                        result: closed.result,
                        body: closed.body,
                    },
                    TypedControlKind::Loop => Instr::Loop {
                        result: closed.result,
                        body: closed.body,
                    },
                    TypedControlKind::If => {
                        if closed.in_else {
                            Instr::IfElse {
                                result: closed.result,
                                then_body: closed.then_body,
                                else_body: closed.body,
                            }
                        } else {
                            Instr::IfElse {
                                result: closed.result,
                                then_body: closed.body,
                                else_body: Vec::new(),
                            }
                        }
                    }
                    TypedControlKind::ForLoop { .. } => {
                        return Err(TokenError::MaskedToken("end"));
                    }
                };
                if let Some(parent) = self.frames.last_mut() {
                    parent.body.push(instr);
                } else {
                    self.root_body.push(instr);
                }
                self.stack = next_st;
            }
            other => {
                let instr = typed_token_to_instr(&other)?;
                if let Some(top) = self.frames.last_mut() {
                    top.body.push(instr);
                } else {
                    self.root_body.push(instr);
                }
                self.stack = next_st;
            }
        }
        self.steps_taken += 1;
        Ok(finished)
    }

    fn arena_limit_bytes(&self) -> i32 {
        let pages = self.cfg.memory_pages.unwrap_or(1);
        (pages.saturating_mul(crate::limits::WASM_PAGE_BYTES)) as i32
    }

    fn ensure_arena_scratch(&mut self) -> (u32, u32, u32) {
        if let Some(slots) = self.arena_scratch {
            return slots;
        }
        let base = (self.cfg.total_locals() + self.extra_locals.len()) as u32;
        self.extra_locals
            .extend([ValType::I32, ValType::I32, ValType::I32]);
        let slots = (base, base + 1, base + 2);
        self.arena_scratch = Some(slots);
        slots
    }

    fn ensure_store_i64_scratch(&mut self) -> u32 {
        if let Some(slot) = self.store_i64_scratch {
            return slot;
        }
        let slot = (self.cfg.total_locals() + self.extra_locals.len()) as u32;
        self.extra_locals.push(ValType::I64);
        self.store_i64_scratch = Some(slot);
        slot
    }

    pub fn into_module(self, export_name: &str) -> Result<Module, TokenError> {
        if !self.finished {
            return Err(TokenError::MissingReturnToken);
        }
        let helpers: Vec<Func> = self
            .cfg
            .helpers
            .iter()
            .map(|sig| {
                let res_ty = sig.results.first().copied().unwrap_or(ValType::I32);
                let body = if let Some(idx) = sig.params.iter().position(|p| *p == res_ty) {
                    vec![Instr::LocalGet { index: idx as u32 }, Instr::Return]
                } else {
                    let zero = match res_ty {
                        ValType::I32 => Instr::I32Const { value: 0 },
                        ValType::I64 => Instr::I64Const { value: 0 },
                        ValType::F32 => Instr::F32Const { value: 0.0 },
                        ValType::F64 => Instr::F64Const { value: 0.0 },
                    };
                    vec![zero, Instr::Return]
                };
                Func {
                    sig: sig.clone(),
                    locals: vec![],
                    body,
                }
            })
            .collect();
        let mut locals = self.cfg.locals;
        locals.extend(self.extra_locals);
        let m = Module {
            program_ir_version: PROGRAM_IR_VERSION,
            export_name: export_name.to_string(),
            imports: self.cfg.imports,
            memory_pages: self.cfg.memory_pages,
            helpers,
            func: Func {
                sig: FuncSig {
                    params: self.cfg.params,
                    results: vec![self.cfg.result],
                },
                locals,
                body: self.root_body,
            },
        };
        validate_module(&m)?;
        Ok(m)
    }
}

pub fn decode_typed_tokens(
    cfg: TypedValConfig,
    tokens: &[usize],
    export_name: &str,
) -> Result<Module, TokenError> {
    let mut st = TypedStackMaskState::new(cfg)?;
    for &id in tokens {
        if st.step(id)? {
            return st.into_module(export_name);
        }
    }
    Err(TokenError::MissingReturnToken)
}

fn pop_typed(stack: &mut Vec<ValType>, base: usize, want: ValType) -> Option<()> {
    if stack.len() <= base {
        return None;
    }
    let got = stack.pop()?;
    (got == want).then_some(())
}

fn excess_matches(excess: &[ValType], res: Option<ValType>) -> bool {
    match res {
        None => excess.is_empty(),
        Some(t) => excess == [t],
    }
}

fn min_steps_to_balance(excess: &[ValType], target: Option<ValType>) -> usize {
    match target {
        None => excess.len(),
        Some(t) => {
            if excess == [t] {
                0
            } else if excess.first() == Some(&t) {
                excess.len() - 1
            } else {
                excess.len() + 1
            }
        }
    }
}

fn simulate_min_close(
    init_stack: &[ValType],
    frames: &[OpenFrame],
    final_result: ValType,
) -> usize {
    let mut st = init_stack.to_vec();
    let mut cost = 0usize;
    for f in frames.iter().rev() {
        cost += min_steps_to_balance(&st[f.base_len..], f.result);
        st.truncate(f.base_len);
        if let Some(t) = f.result {
            st.push(t);
        }
        if f.kind == TypedControlKind::If && !f.in_else && f.result.is_some() {
            cost += 2;
        }
        cost += 1;
    }
    cost += min_steps_to_balance(&st, Some(final_result));
    cost + 1
}

fn emit_load_clamped_cursor(tmp_cur: u32, arena_limit: i32) -> Vec<Instr> {
    let arena_cursor = crate::limits::ARENA_CURSOR_ADDR as i32;
    let arena_base = crate::limits::ARENA_BASE_ADDR as i32;
    vec![
        Instr::I32Const {
            value: arena_cursor,
        },
        Instr::I32Load { offset: 0 },
        Instr::LocalSet { index: tmp_cur },
        Instr::LocalGet { index: tmp_cur },
        Instr::I32Const { value: arena_base },
        Instr::I32LtU,
        Instr::IfElse {
            result: None,
            then_body: vec![
                Instr::I32Const { value: arena_base },
                Instr::LocalSet { index: tmp_cur },
            ],
            else_body: vec![
                Instr::LocalGet { index: tmp_cur },
                Instr::I32Const { value: arena_limit },
                Instr::I32GtU,
                Instr::IfElse {
                    result: None,
                    then_body: vec![
                        Instr::I32Const { value: arena_limit },
                        Instr::LocalSet { index: tmp_cur },
                    ],
                    else_body: Vec::new(),
                },
            ],
        },
    ]
}

fn typed_token_to_instr(tok: &TypedToken) -> Result<Instr, TokenError> {
    Ok(match tok {
        TypedToken::BrIf(depth) => Instr::BrIf { depth: *depth },
        TypedToken::LocalGet(index) => Instr::LocalGet { index: *index },
        TypedToken::LocalSet(index) => Instr::LocalSet { index: *index },
        TypedToken::I32Const(value) => Instr::I32Const { value: *value },
        TypedToken::I64Const(value) => Instr::I64Const { value: *value },
        TypedToken::F32Const(value) => Instr::F32Const { value: *value },
        TypedToken::I32Add => Instr::I32Add,
        TypedToken::I32Sub => Instr::I32Sub,
        TypedToken::I32Mul => Instr::I32Mul,
        TypedToken::I32And => Instr::I32And,
        TypedToken::I32Or => Instr::I32Or,
        TypedToken::I32Xor => Instr::I32Xor,
        TypedToken::I32Shl => Instr::I32Shl,
        TypedToken::I32ShrS => Instr::I32ShrS,
        TypedToken::I32ShrU => Instr::I32ShrU,
        TypedToken::I32DivS => Instr::I32DivS,
        TypedToken::I32DivU => Instr::I32DivU,
        TypedToken::I32RemS => Instr::I32RemS,
        TypedToken::I32RemU => Instr::I32RemU,
        TypedToken::I32Eq => Instr::I32Eq,
        TypedToken::I32Ne => Instr::I32Ne,
        TypedToken::I32Eqz => Instr::I32Eqz,
        TypedToken::I32LtS => Instr::I32LtS,
        TypedToken::I32LtU => Instr::I32LtU,
        TypedToken::I32GtS => Instr::I32GtS,
        TypedToken::I32GtU => Instr::I32GtU,
        TypedToken::I32LeS => Instr::I32LeS,
        TypedToken::I32LeU => Instr::I32LeU,
        TypedToken::I32GeS => Instr::I32GeS,
        TypedToken::I32GeU => Instr::I32GeU,
        TypedToken::I32Clz => Instr::I32Clz,
        TypedToken::I32Ctz => Instr::I32Ctz,
        TypedToken::I32Popcnt => Instr::I32Popcnt,
        TypedToken::I32Rotl => Instr::I32Rotl,
        TypedToken::I32Rotr => Instr::I32Rotr,
        TypedToken::I64Add => Instr::I64Add,
        TypedToken::I64Sub => Instr::I64Sub,
        TypedToken::I64Mul => Instr::I64Mul,
        TypedToken::I64DivS => Instr::I64DivS,
        TypedToken::I64DivU => Instr::I64DivU,
        TypedToken::I64RemS => Instr::I64RemS,
        TypedToken::I64RemU => Instr::I64RemU,
        TypedToken::I64And => Instr::I64And,
        TypedToken::I64Or => Instr::I64Or,
        TypedToken::I64Xor => Instr::I64Xor,
        TypedToken::I64Shl => Instr::I64Shl,
        TypedToken::I64ShrS => Instr::I64ShrS,
        TypedToken::I64ShrU => Instr::I64ShrU,
        TypedToken::I64Eq => Instr::I64Eq,
        TypedToken::I64Ne => Instr::I64Ne,
        TypedToken::I64LtS => Instr::I64LtS,
        TypedToken::I64GtS => Instr::I64GtS,
        TypedToken::I64ExtendI32S => Instr::I64ExtendI32S,
        TypedToken::I64ExtendI32U => Instr::I64ExtendI32U,
        TypedToken::I32WrapI64 => Instr::I32WrapI64,
        TypedToken::F32ConvertI32S => Instr::F32ConvertI32S,
        TypedToken::I32TruncF32S => Instr::I32TruncF32S,
        TypedToken::F32Add => Instr::F32Add,
        TypedToken::F32Sub => Instr::F32Sub,
        TypedToken::F32Mul => Instr::F32Mul,
        TypedToken::F32Div => Instr::F32Div,
        TypedToken::F32Eq => Instr::F32Eq,
        TypedToken::F32Gt => Instr::F32Gt,
        TypedToken::F32Lt => Instr::F32Lt,
        TypedToken::F32Le => Instr::F32Le,
        TypedToken::F32Ge => Instr::F32Ge,
        TypedToken::F32Neg => Instr::F32Neg,
        TypedToken::F32Abs => Instr::F32Abs,
        TypedToken::F32Sqrt => Instr::F32Sqrt,
        TypedToken::I32Load(offset) => Instr::I32Load { offset: *offset },
        TypedToken::I32Store(offset) => Instr::I32Store { offset: *offset },
        TypedToken::F32Load(offset) => Instr::F32Load { offset: *offset },
        TypedToken::F32Store(offset) => Instr::F32Store { offset: *offset },
        TypedToken::I32Load8U(offset) => Instr::I32Load8U { offset: *offset },
        TypedToken::I32Store8(offset) => Instr::I32Store8 { offset: *offset },
        TypedToken::I64Load(offset) => Instr::I64Load { offset: *offset },
        TypedToken::I64Store(offset) => Instr::I64Store { offset: *offset },
        TypedToken::Select => Instr::Select,
        TypedToken::Drop => Instr::Drop,
        TypedToken::CallImport(index) => Instr::CallImport { index: *index },
        TypedToken::CallLocal(index) => Instr::CallLocal { index: *index },
        TypedToken::Return
        | TypedToken::End
        | TypedToken::Else
        | TypedToken::Block(_)
        | TypedToken::Loop
        | TypedToken::If(_)
        | TypedToken::ForLt(_)
        | TypedToken::ForLe(_)
        | TypedToken::ForEnd
        | TypedToken::LoadU8Idx
        | TypedToken::LoadI32Idx
        | TypedToken::LoadI64Idx
        | TypedToken::ZeroLocal(_)
        | TypedToken::AccAddLocal(_)
        | TypedToken::AccXorLocal(_)
        | TypedToken::ArenaAlloc
        | TypedToken::ArenaMark
        | TypedToken::ArenaReset
        | TypedToken::ArenaRemaining
        | TypedToken::StoreU8Idx
        | TypedToken::StoreI32Idx
        | TypedToken::StoreI64Idx
        | TypedToken::I32Lit(_)
        | TypedToken::I64Lit(_) => {
            return Err(TokenError::UnsupportedInstr("control-frame-marker"))
        }
    })
}

fn push_body_vocab_names(body: &[Instr], out: &mut Vec<String>) -> Option<()> {
    for ins in body {
        let name: String = match ins {
            Instr::LocalGet { index } if *index <= 7 => format!("local_get_{index}"),
            Instr::LocalSet { index } if *index <= 7 => format!("local_set_{index}"),
            Instr::I32Const { value }
                if matches!(
                    *value,
                    0 | 1 | 2 | 3 | 4 | 8 | 10 | 16 | 32 | 100 | 255 | -1
                ) =>
            {
                format!("i32_const_{value}")
            }
            Instr::I64Const { value } if matches!(*value, 0 | 1) => format!("i64_const_{value}"),
            Instr::F32Const { value } if value.to_bits() == 0.0f32.to_bits() => {
                "f32_const_0".to_string()
            }
            Instr::F32Const { value } if value.to_bits() == 1.0f32.to_bits() => {
                "f32_const_1".to_string()
            }
            Instr::BrIf { depth } if *depth <= 2 => format!("br_if_{depth}"),
            Instr::I32Load { offset } if matches!(*offset, 0 | 4 | 8 | 12) => {
                format!("i32_load_{offset}")
            }
            Instr::I32Store { offset } if matches!(*offset, 0 | 4 | 8 | 12) => {
                format!("i32_store_{offset}")
            }
            Instr::F32Load { offset } if matches!(*offset, 0 | 4) => {
                format!("f32_load_{offset}")
            }
            Instr::F32Store { offset } if matches!(*offset, 0 | 4) => {
                format!("f32_store_{offset}")
            }
            Instr::I32Load8U { offset: 0 } => "i32_load8_u_0".to_string(),
            Instr::I32Store8 { offset: 0 } => "i32_store8_0".to_string(),
            Instr::I64Load { offset: 0 } => "i64_load_0".to_string(),
            Instr::I64Store { offset: 0 } => "i64_store_0".to_string(),
            Instr::Block { result, body } => {
                let tag = match result {
                    None => "block_void",
                    Some(ValType::I32) => "block_i32",
                    Some(ValType::I64) => "block_i64",
                    Some(ValType::F32) => "block_f32",
                    Some(ValType::F64) => return None,
                };
                out.push(tag.to_string());
                push_body_vocab_names(body, out)?;
                out.push("end".to_string());
                continue;
            }
            Instr::Loop { result: None, body } => {
                out.push("loop_void".to_string());
                push_body_vocab_names(body, out)?;
                out.push("end".to_string());
                continue;
            }
            Instr::IfElse {
                result,
                then_body,
                else_body,
            } => {
                let tag = match result {
                    None => "if_void",
                    Some(ValType::I32) => "if_i32",
                    Some(ValType::I64) => "if_i64",
                    Some(ValType::F32) => "if_f32",
                    Some(ValType::F64) => return None,
                };
                out.push(tag.to_string());
                push_body_vocab_names(then_body, out)?;
                if !else_body.is_empty() {
                    out.push("else".to_string());
                    push_body_vocab_names(else_body, out)?;
                }
                out.push("end".to_string());
                continue;
            }
            Instr::Return => "return".to_string(),
            Instr::I32Add => "i32_add".to_string(),
            Instr::I32Sub => "i32_sub".to_string(),
            Instr::I32Mul => "i32_mul".to_string(),
            Instr::I32And => "i32_and".to_string(),
            Instr::I32Or => "i32_or".to_string(),
            Instr::I32Xor => "i32_xor".to_string(),
            Instr::I32Shl => "i32_shl".to_string(),
            Instr::I32ShrS => "i32_shr_s".to_string(),
            Instr::I32ShrU => "i32_shr_u".to_string(),
            Instr::I32DivS => "i32_div_s".to_string(),
            Instr::I32DivU => "i32_div_u".to_string(),
            Instr::I32RemS => "i32_rem_s".to_string(),
            Instr::I32RemU => "i32_rem_u".to_string(),
            Instr::I32Eq => "i32_eq".to_string(),
            Instr::I32Ne => "i32_ne".to_string(),
            Instr::I32Eqz => "i32_eqz".to_string(),
            Instr::I32LtS => "i32_lt_s".to_string(),
            Instr::I32LtU => "i32_lt_u".to_string(),
            Instr::I32GtS => "i32_gt_s".to_string(),
            Instr::I32GtU => "i32_gt_u".to_string(),
            Instr::I32LeS => "i32_le_s".to_string(),
            Instr::I32LeU => "i32_le_u".to_string(),
            Instr::I32GeS => "i32_ge_s".to_string(),
            Instr::I32GeU => "i32_ge_u".to_string(),
            Instr::I32Clz => "i32_clz".to_string(),
            Instr::I32Ctz => "i32_ctz".to_string(),
            Instr::I32Popcnt => "i32_popcnt".to_string(),
            Instr::I32Rotl => "i32_rotl".to_string(),
            Instr::I32Rotr => "i32_rotr".to_string(),
            Instr::I64Add => "i64_add".to_string(),
            Instr::I64Sub => "i64_sub".to_string(),
            Instr::I64Mul => "i64_mul".to_string(),
            Instr::I64DivS => "i64_div_s".to_string(),
            Instr::I64DivU => "i64_div_u".to_string(),
            Instr::I64RemS => "i64_rem_s".to_string(),
            Instr::I64RemU => "i64_rem_u".to_string(),
            Instr::I64And => "i64_and".to_string(),
            Instr::I64Or => "i64_or".to_string(),
            Instr::I64Xor => "i64_xor".to_string(),
            Instr::I64Shl => "i64_shl".to_string(),
            Instr::I64ShrS => "i64_shr_s".to_string(),
            Instr::I64ShrU => "i64_shr_u".to_string(),
            Instr::I64Eq => "i64_eq".to_string(),
            Instr::I64Ne => "i64_ne".to_string(),
            Instr::I64LtS => "i64_lt_s".to_string(),
            Instr::I64GtS => "i64_gt_s".to_string(),
            Instr::I64ExtendI32S => "i64_extend_i32_s".to_string(),
            Instr::I64ExtendI32U => "i64_extend_i32_u".to_string(),
            Instr::I32WrapI64 => "i32_wrap_i64".to_string(),
            Instr::F32ConvertI32S => "f32_convert_i32_s".to_string(),
            Instr::I32TruncF32S => "i32_trunc_f32_s".to_string(),
            Instr::F32Add => "f32_add".to_string(),
            Instr::F32Sub => "f32_sub".to_string(),
            Instr::F32Mul => "f32_mul".to_string(),
            Instr::F32Div => "f32_div".to_string(),
            Instr::F32Eq => "f32_eq".to_string(),
            Instr::F32Gt => "f32_gt".to_string(),
            Instr::F32Lt => "f32_lt".to_string(),
            Instr::F32Le => "f32_le".to_string(),
            Instr::F32Ge => "f32_ge".to_string(),
            Instr::F32Neg => "f32_neg".to_string(),
            Instr::F32Abs => "f32_abs".to_string(),
            Instr::F32Sqrt => "f32_sqrt".to_string(),
            Instr::Select => "select".to_string(),
            Instr::Drop => "drop".to_string(),
            Instr::CallImport { index } if *index < 4 => format!("call_import_{index}"),
            Instr::CallLocal { index } if *index < 4 => format!("call_local_{index}"),
            _ => return None,
        };
        out.push(name);
    }
    Some(())
}

/// Convert an IR body into canonical 85-token `TYPED_VOCAB_NAMES` strings if representable.
pub fn ir_body_to_typed_token_names(body: &[Instr]) -> Option<Vec<String>> {
    let mut out = Vec::with_capacity(body.len());
    push_body_vocab_names(body, &mut out)?;
    Some(out)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn typed_step_matches_mask_through_nested_control_and_token_budget() {
        let program = [
            TypedToken::I32Const(0),
            TypedToken::If(Some(ValType::I32)),
            TypedToken::I32Lit(0),
            TypedToken::Else,
            TypedToken::I32Const(0),
            TypedToken::LocalGet(1),
            TypedToken::ForLt(2),
            TypedToken::I32Const(0),
            TypedToken::I32Const(1),
            TypedToken::I64Lit(0),
            TypedToken::StoreI64Idx,
            TypedToken::ForEnd,
            TypedToken::I32Const(1),
            TypedToken::End,
            TypedToken::I32Eqz,
            TypedToken::I32Eqz,
            TypedToken::Return,
        ];
        let cfg = TypedValConfig {
            memory_pages: Some(1),
            max_tokens: program.len(),
            allow_arena: true,
            i32_lits: vec![17],
            i64_lits: vec![99],
            ..Default::default()
        };
        let mut state = TypedStackMaskState::new(cfg.clone()).unwrap();
        let ids: Vec<_> = program
            .iter()
            .map(|token| {
                state
                    .vocab()
                    .iter()
                    .position(|other| other == token)
                    .unwrap()
            })
            .collect();

        for (step, next_id) in ids.iter().copied().map(Some).chain([None]).enumerate() {
            let mask = state.valid_mask();
            assert_eq!(state.steps_taken(), step);
            for (id, allowed) in mask.iter().copied().enumerate() {
                let token = &state.vocab()[id];
                let expected = if allowed {
                    Ok(*token == TypedToken::Return)
                } else {
                    Err(TokenError::MaskedToken("typed_token"))
                };
                assert_eq!(state.clone().step(id), expected, "step {step}, {token:?}");
            }
            let invalid = state.vocab_size();
            assert_eq!(
                state.step(invalid),
                Err(TokenError::InvalidTokenId(invalid))
            );

            if let Some(id) = next_id {
                if step == program.len() - 1 {
                    assert_eq!(mask.iter().filter(|&&allowed| allowed).count(), 1);
                }
                assert!(mask[id], "step {step}, {:?}", state.vocab()[id]);
                assert_eq!(state.step(id), Ok(step == program.len() - 1));
            } else {
                assert!(state.is_finished());
                assert!(mask.iter().all(|allowed| !allowed));
            }
        }

        let module = state.into_module("run").unwrap();
        assert_eq!(module, decode_typed_tokens(cfg, &ids, "run").unwrap());
    }

    #[test]
    fn typed_control_flow_and_memory_rollouts_always_validate() {
        let mut seed: u64 = 0x71DE_FA11_CAFE_1234;
        let mut next_u64 = || {
            seed ^= seed << 13;
            seed ^= seed >> 7;
            seed ^= seed << 17;
            seed
        };
        let configs = [
            TypedValConfig {
                params: vec![ValType::I32, ValType::I64],
                result: ValType::I32,
                locals: vec![ValType::I32, ValType::F32],
                memory_pages: Some(1),
                imports: vec![ImportDecl {
                    module: "std.bits".into(),
                    name: "popcnt".into(),
                    sig: FuncSig {
                        params: vec![ValType::I32],
                        results: vec![ValType::I32],
                    },
                }],
                helpers: vec![
                    FuncSig {
                        params: vec![ValType::I32],
                        results: vec![ValType::I32],
                    },
                    FuncSig {
                        params: vec![ValType::I32, ValType::I64],
                        results: vec![ValType::I32],
                    },
                ],
                max_tokens: 28,
                max_control_depth: 3,
                allow_arena: false,
                i32_lits: vec![],
                i64_lits: vec![],
            },
            TypedValConfig {
                params: vec![ValType::F32, ValType::F32],
                result: ValType::F32,
                locals: vec![ValType::I32],
                memory_pages: None,
                imports: vec![],
                helpers: vec![FuncSig {
                    params: vec![ValType::F32],
                    results: vec![ValType::F32],
                }],
                max_tokens: 24,
                max_control_depth: 2,
                allow_arena: false,
                i32_lits: vec![],
                i64_lits: vec![],
            },
        ];

        for trial in 0..2_000 {
            let cfg = configs[trial % configs.len()].clone();
            let mut st = TypedStackMaskState::new(cfg.clone()).unwrap();
            let mut toks = Vec::new();
            while !st.is_finished() {
                let mask = st.valid_mask();
                let allowed: Vec<usize> = mask
                    .iter()
                    .enumerate()
                    .filter_map(|(i, ok)| ok.then_some(i))
                    .collect();
                assert!(
                    !allowed.is_empty(),
                    "empty mask on trial {trial} step {} stack {:?} depth {}",
                    st.steps_taken(),
                    st.stack(),
                    st.control_depth()
                );
                let pick = allowed[(next_u64() as usize) % allowed.len()];
                toks.push(pick);
                st.step(pick).unwrap();
            }
            assert!(toks.len() <= cfg.max_tokens);
            let m = decode_typed_tokens(cfg, &toks, "run").expect("typed decode validates");
            validate_module(&m).unwrap();
        }
    }

    #[test]
    fn helper_call_local_rollouts_validate_and_decode() {
        let cfg = TypedValConfig {
            params: vec![ValType::I32, ValType::I32],
            result: ValType::I32,
            locals: vec![],
            memory_pages: None,
            imports: vec![],
            helpers: vec![FuncSig {
                params: vec![ValType::I32, ValType::I32],
                results: vec![ValType::I32],
            }],
            max_tokens: 12,
            max_control_depth: 1,
            allow_arena: false,
            i32_lits: vec![],
            i64_lits: vec![],
        };
        let mut st = TypedStackMaskState::new(cfg.clone()).unwrap();
        let names: Vec<String> = st.vocab().iter().map(TypedToken::name).collect();
        let g0 = names.iter().position(|n| n == "local_get_0").unwrap();
        let g1 = names.iter().position(|n| n == "local_get_1").unwrap();
        let call0 = names.iter().position(|n| n == "call_local_0").unwrap();
        let ret = names.iter().position(|n| n == "return").unwrap();

        // `call_local_0` must remain masked until 2 matching I32 args are on stack.
        assert!(!st.valid_mask()[call0]);
        st.step(g0).unwrap();
        assert!(!st.valid_mask()[call0]);
        st.step(g1).unwrap();
        assert!(st.valid_mask()[call0]);
        st.step(call0).unwrap();
        st.step(ret).unwrap();

        let m = st.into_module("run").expect("helper rollout module");
        assert_eq!(m.helpers.len(), 1);
        assert!(m.func.body.contains(&Instr::CallLocal { index: 0 }));
        let dec = decode_typed_tokens(cfg, &[g0, g1, call0, ret], "run").unwrap();
        assert_eq!(dec, m);
        let tok_names = ir_body_to_typed_token_names(&m.func.body).expect("call_local roundtrip");
        assert_eq!(
            tok_names,
            vec!["local_get_0", "local_get_1", "call_local_0", "return"]
        );
        let imp_names = ir_body_to_typed_token_names(&[
            Instr::LocalGet { index: 0 },
            Instr::CallImport { index: 1 },
            Instr::Return,
        ])
        .expect("call_import roundtrip");
        assert_eq!(imp_names, vec!["local_get_0", "call_import_1", "return"]);
    }

    #[test]
    fn byte_slice_and_i64_memory_tokens_roundtrip_and_validate() {
        let cfg = TypedValConfig {
            params: vec![ValType::I32, ValType::I64],
            result: ValType::I32,
            locals: vec![],
            memory_pages: Some(1),
            imports: vec![],
            helpers: vec![],
            max_tokens: 16,
            max_control_depth: 1,
            allow_arena: false,
            i32_lits: vec![],
            i64_lits: vec![],
        };
        let st = TypedStackMaskState::new(cfg.clone()).unwrap();
        let names: Vec<String> = st.vocab().iter().map(TypedToken::name).collect();
        let idx = |name: &str| names.iter().position(|n| n == name).unwrap();
        let seq = [
            idx("local_get_0"),
            idx("local_get_1"),
            idx("i64_store_0"),
            idx("local_get_0"),
            idx("i32_const_1"),
            idx("i32_store8_0"),
            idx("local_get_0"),
            idx("i32_load8_u_0"),
            idx("return"),
        ];
        let m = decode_typed_tokens(cfg, &seq, "run").expect("byte/i64 memory decode");
        validate_module(&m).expect("byte/i64 memory validates");
        let rt = ir_body_to_typed_token_names(&m.func.body).expect("roundtrip names");
        assert_eq!(
            rt,
            vec![
                "local_get_0",
                "local_get_1",
                "i64_store_0",
                "local_get_0",
                "i32_const_1",
                "i32_store8_0",
                "local_get_0",
                "i32_load8_u_0",
                "return",
            ]
        );
    }

    #[test]
    fn nested_multi_loop_gt_64_tokens_and_rem_u_validate_and_decode() {
        let cfg = TypedValConfig {
            params: vec![ValType::I32, ValType::I32],
            result: ValType::I32,
            locals: vec![ValType::I32; 4],
            memory_pages: Some(1),
            imports: vec![],
            helpers: vec![],
            max_tokens: 128,
            max_control_depth: 4,
            allow_arena: false,
            i32_lits: vec![],
            i64_lits: vec![],
        };
        let mut st = TypedStackMaskState::new(cfg.clone()).unwrap();
        let names: Vec<String> = st.vocab().iter().map(TypedToken::name).collect();
        let idx = |name: &str| {
            names
                .iter()
                .position(|n| n == name)
                .unwrap_or_else(|| panic!("missing token {name}"))
        };
        // Outer loop over bytes, inner modulo-10 reduction with locals 4 & 5 (>64 tokens, depth=3).
        let mut seq_names = vec![
            "i32_const_0",
            "local_set_2",
            "i32_const_0",
            "local_set_3",
            "loop_void",
            "local_get_3",
            "local_get_1",
            "i32_lt_s",
            "if_void",
            "local_get_0",
            "local_get_3",
            "i32_add",
            "i32_load8_u_0",
            "i32_const_255",
            "i32_and",
            "local_set_4",
            "i32_const_0",
            "local_set_5",
            "loop_void",
            "local_get_4",
            "i32_const_0",
            "i32_gt_s",
            "if_void",
            "local_get_5",
            "local_get_4",
            "i32_const_10",
            "i32_rem_u",
            "i32_add",
            "local_set_5",
            "local_get_4",
            "i32_const_1",
            "i32_shr_u",
            "local_set_4",
            "i32_const_1",
            "br_if_1",
            "end",
            "end",
            "local_get_2",
            "local_get_5",
            "i32_add",
            "local_set_2",
            "local_get_3",
            "i32_const_1",
            "i32_add",
            "local_set_3",
            "i32_const_1",
            "br_if_1",
            "end",
            "end",
        ];
        // Pad with a harmless arithmetic accumulation to comfortably exceed 64 tokens.
        for _ in 0..4 {
            seq_names.extend_from_slice(&[
                "local_get_2",
                "local_get_2",
                "i32_const_3",
                "i32_rem_u",
                "i32_add",
                "local_set_2",
            ]);
        }
        seq_names.extend_from_slice(&["local_get_2", "return"]);
        assert!(seq_names.len() > 64);

        let mut seq = Vec::with_capacity(seq_names.len());
        for tok in &seq_names {
            let tid = idx(tok);
            assert!(st.valid_mask()[tid], "token `{tok}` masked unexpectedly");
            st.step(tid).unwrap();
            seq.push(tid);
        }
        let m = st.into_module("run").expect("nested multi-loop module");
        validate_module(&m).expect("nested multi-loop validates");
        let dec = decode_typed_tokens(cfg, &seq, "run").expect("decode roundtrip");
        assert_eq!(dec, m);
        let rt = ir_body_to_typed_token_names(&m.func.body).expect("ir->token roundtrip");
        let expected: Vec<String> = seq_names.iter().map(|s| (*s).to_string()).collect();
        assert_eq!(rt, expected);
    }

    #[test]
    fn macro_ir_nested_for_loops_and_slice_ops_validate_and_roundtrip() {
        let cfg = TypedValConfig {
            params: vec![ValType::I32, ValType::I32],
            result: ValType::I32,
            locals: vec![ValType::I32; 3], // l2=i, l3=j, l4=tmp
            memory_pages: Some(1),
            imports: vec![],
            helpers: vec![],
            max_tokens: 64,
            max_control_depth: 4,
            allow_arena: false,
            i32_lits: vec![],
            i64_lits: vec![],
        };
        let mut st = TypedStackMaskState::new(cfg.clone()).unwrap();
        let names: Vec<String> = st.vocab().iter().map(TypedToken::name).collect();
        let idx = |name: &str| {
            names
                .iter()
                .position(|n| n == name)
                .unwrap_or_else(|| panic!("missing macro token {name}"))
        };

        // Nested triangular slice sum using Macro-IR (for_lt_l2 + for_le_l3 + load_u8_idx + zero_l2 + acc_add_l2).
        let seq_names = [
            "zero_l2",
            "i32_const_0",
            "local_get_1",
            "for_lt_l2",
            "i32_const_0",
            "local_get_2",
            "for_le_l3",
            "local_get_0",
            "local_get_3",
            "load_u8_idx",
            "acc_add_l2",
            "for_end",
            "for_end",
            "local_get_2",
            "return",
        ];
        let mut seq = Vec::with_capacity(seq_names.len());
        for (step, tok) in seq_names.iter().enumerate() {
            let tid = idx(tok);
            let mask = st.valid_mask();
            assert!(
                mask[tid],
                "macro token `{tok}` masked unexpectedly at step {step}"
            );
            if step == 4 {
                // Inside ForLoop: `end`, `else`, and `br_if_0` must be masked.
                assert!(!mask[idx("end")], "`end` must be masked inside ForLoop");
                assert!(!mask[idx("else")], "`else` must be masked inside ForLoop");
                assert!(
                    !mask[idx("br_if_0")],
                    "`br_if_0` must be masked inside ForLoop"
                );
            }
            st.step(tid).unwrap();
            seq.push(tid);
        }
        let m = st.into_module("run").expect("macro-ir nested loop module");
        validate_module(&m).expect("macro-ir nested loop validates");
        assert_eq!(m.func.locals.len(), 5); // 3 declared + 2 allocated loop bounds
        let dec = decode_typed_tokens(cfg, &seq, "run").expect("macro-ir decode roundtrip");
        assert_eq!(dec, m);
    }

    #[test]
    fn macro_ir_indexed_loads_i32_i64_and_acc_xor_validate() {
        let cfg = TypedValConfig {
            params: vec![ValType::I32],
            result: ValType::I32,
            locals: vec![ValType::I32, ValType::I32], // l1=acc, l2=i
            memory_pages: Some(1),
            imports: vec![],
            helpers: vec![],
            max_tokens: 48,
            max_control_depth: 3,
            allow_arena: false,
            i32_lits: Vec::new(),
            i64_lits: Vec::new(),
        };
        let mut st = TypedStackMaskState::new(cfg.clone()).unwrap();
        let names: Vec<String> = st.vocab().iter().map(TypedToken::name).collect();
        let idx = |name: &str| names.iter().position(|n| n == name).unwrap();
        let seq_names = [
            "zero_l1",
            "local_get_0",
            "i32_const_0",
            "load_i32_idx",
            "acc_xor_l1",
            "local_get_0",
            "i32_const_1",
            "load_i64_idx",
            "i32_wrap_i64",
            "acc_add_l1",
            "local_get_1",
            "return",
        ];
        let mut seq = Vec::new();
        for tok in seq_names {
            let tid = idx(tok);
            assert!(st.valid_mask()[tid], "token `{tok}` masked");
            st.step(tid).unwrap();
            seq.push(tid);
        }
        let m = st.into_module("run").expect("indexed loads module");
        validate_module(&m).expect("indexed loads validate");
        assert_eq!(decode_typed_tokens(cfg, &seq, "run").unwrap(), m);
    }

    #[test]
    fn macro_ir_v3_arena_gating_and_validation() {
        // 1. allow_arena=false strictly omits the 7 arena/store tokens.
        let base_cfg = TypedValConfig {
            params: vec![ValType::I32],
            result: ValType::I32,
            locals: vec![ValType::I32],
            memory_pages: Some(1),
            allow_arena: false,
            ..Default::default()
        };
        let base_st = TypedStackMaskState::new(base_cfg).unwrap();
        let base_names: Vec<String> = base_st.vocab().iter().map(TypedToken::name).collect();
        for forbidden in [
            "arena_alloc",
            "arena_mark",
            "arena_reset",
            "arena_remaining",
            "store_u8_idx",
            "store_i32_idx",
            "store_i64_idx",
        ] {
            assert!(
                !base_names.contains(&forbidden.to_string()),
                "token `{forbidden}` must not appear when allow_arena=false"
            );
        }

        // 2. allow_arena=true without memory_pages fails closed.
        let no_mem_cfg = TypedValConfig {
            memory_pages: None,
            allow_arena: true,
            ..Default::default()
        };
        assert!(TypedStackMaskState::new(no_mem_cfg).is_err());

        // 3. allow_arena=true with memory_pages=Some(1) validates all 7 new tokens cleanly.
        let arena_cfg = TypedValConfig {
            params: vec![ValType::I32],
            result: ValType::I32,
            locals: vec![ValType::I32, ValType::I32],
            memory_pages: Some(1),
            max_tokens: 64,
            max_control_depth: 6,
            allow_arena: true,
            ..Default::default()
        };
        let mut st = TypedStackMaskState::new(arena_cfg.clone()).unwrap();
        let names: Vec<String> = st.vocab().iter().map(TypedToken::name).collect();
        let idx = |name: &str| names.iter().position(|n| n == name).unwrap();
        let seq_names = [
            "arena_mark",
            "local_set_1",
            "arena_remaining",
            "drop",
            "local_get_0",
            "arena_alloc",
            "local_set_2",
            "local_get_2",
            "i32_const_0",
            "i32_const_10",
            "store_u8_idx",
            "local_get_2",
            "i32_const_1",
            "i32_const_255",
            "store_i32_idx",
            "local_get_2",
            "i32_const_1",
            "i64_const_1",
            "store_i64_idx",
            "local_get_1",
            "arena_reset",
            "local_get_2",
            "return",
        ];
        let mut seq = Vec::new();
        for tok in seq_names {
            let tid = idx(tok);
            assert!(st.valid_mask()[tid], "token `{tok}` unexpectedly masked");
            st.step(tid).unwrap();
            seq.push(tid);
        }
        let m = st.into_module("run").expect("arena module");
        validate_module(&m).expect("arena module validates");
        assert_eq!(decode_typed_tokens(arena_cfg, &seq, "run").unwrap(), m);
    }

    #[test]
    fn macro_ir_v4_160_tokens_roundtrip_and_validate() {
        let cfg = TypedValConfig {
            params: vec![ValType::I32, ValType::I32],
            result: ValType::I32,
            locals: vec![
                ValType::I32,
                ValType::I32,
                ValType::I32,
                ValType::I32,
                ValType::I32,
                ValType::I32,
            ],
            memory_pages: None,
            imports: vec![],
            helpers: vec![],
            max_tokens: 128,
            max_control_depth: 4,
            allow_arena: false,
            i32_lits: vec![],
            i64_lits: vec![],
        };
        let mut st = TypedStackMaskState::new(cfg.clone()).unwrap();
        let names: Vec<String> = st.vocab().iter().map(TypedToken::name).collect();
        let idx = |name: &str| {
            names
                .iter()
                .position(|n| n == name)
                .unwrap_or_else(|| panic!("missing token `{name}`"))
        };
        let seq_names = [
            "local_get_0",
            "local_get_1",
            "i32_div_s",
            "local_set_6",
            "local_get_0",
            "local_get_1",
            "i32_div_u",
            "i32_const_32",
            "i32_rotl",
            "i32_const_100",
            "i32_rotr",
            "i32_clz",
            "i32_ctz",
            "i32_popcnt",
            "local_set_7",
            "local_get_6",
            "local_get_7",
            "i32_rem_s",
            "local_get_0",
            "i32_le_s",
            "local_get_1",
            "i32_ge_s",
            "local_get_0",
            "i32_le_u",
            "local_get_1",
            "i32_ge_u",
            "local_get_0",
            "i32_ne",
            "local_get_0",
            "i64_extend_i32_u",
            "i64_const_1",
            "i64_shl",
            "i64_const_1",
            "i64_shr_s",
            "i64_const_1",
            "i64_shr_u",
            "i64_const_1",
            "i64_div_s",
            "i64_const_1",
            "i64_div_u",
            "i64_const_1",
            "i64_rem_s",
            "i64_const_1",
            "i64_rem_u",
            "local_get_0",
            "i64_extend_i32_s",
            "i64_gt_s",
            "i32_add",
            "i64_const_0",
            "i64_const_1",
            "i64_ne",
            "i32_add",
            "local_get_0",
            "f32_convert_i32_s",
            "f32_sqrt",
            "f32_const_1",
            "f32_le",
            "i32_add",
            "local_get_0",
            "f32_convert_i32_s",
            "f32_const_1",
            "f32_ge",
            "i32_add",
            "local_get_0",
            "f32_convert_i32_s",
            "f32_const_0",
            "f32_eq",
            "i32_add",
            "return",
        ];
        let mut seq = Vec::new();
        for tok in seq_names {
            let tid = idx(tok);
            assert!(st.valid_mask()[tid], "token `{tok}` unexpectedly masked");
            st.step(tid).unwrap();
            seq.push(tid);
        }
        let m = st.into_module("run").expect("macro_ir_v4 module");
        validate_module(&m).expect("macro_ir_v4 validates");
        assert_eq!(decode_typed_tokens(cfg, &seq, "run").unwrap(), m);
        let rt_names = ir_body_to_typed_token_names(&m.func.body).expect("roundtrip names");
        let want: Vec<String> = seq_names.iter().map(|s| (*s).to_string()).collect();
        assert_eq!(rt_names, want);
    }

    #[test]
    fn macro_ir_v5_prompt_literals_empty_vocab_identical_and_slots_gated() {
        let empty_cfg = TypedValConfig {
            params: vec![ValType::I32, ValType::I32],
            result: ValType::I32,
            locals: vec![ValType::I32; 6],
            memory_pages: Some(1),
            imports: vec![],
            helpers: vec![],
            max_tokens: 64,
            max_control_depth: 4,
            allow_arena: true,
            i32_lits: vec![],
            i64_lits: vec![],
        };
        let empty_st = TypedStackMaskState::new(empty_cfg).unwrap();
        let empty_names: Vec<String> = empty_st.vocab().iter().map(TypedToken::name).collect();
        for name in &empty_names {
            assert!(
                !name.starts_with("i32_lit_") && !name.starts_with("i64_lit_"),
                "empty lit config must not register `{name}`"
            );
        }

        // Partial table: only i32_lit_0..2 and i64_lit_0..1 registered.
        let partial_cfg = TypedValConfig {
            params: vec![ValType::I32],
            result: ValType::I32,
            locals: vec![],
            memory_pages: None,
            imports: vec![],
            helpers: vec![],
            max_tokens: 32,
            max_control_depth: 2,
            allow_arena: false,
            i32_lits: vec![0x811C_9DC5u32 as i32, 65521, -1_640_531_535],
            i64_lits: vec![0x1234_5678_9ABC_DEF0i64, -42],
        };
        let partial_st = TypedStackMaskState::new(partial_cfg).unwrap();
        let partial_names: Vec<String> = partial_st.vocab().iter().map(TypedToken::name).collect();
        for k in 0..3 {
            assert!(partial_names.contains(&format!("i32_lit_{k}")));
        }
        for k in 3..8 {
            assert!(!partial_names.contains(&format!("i32_lit_{k}")));
        }
        for k in 0..2 {
            assert!(partial_names.contains(&format!("i64_lit_{k}")));
        }
        for k in 2..4 {
            assert!(!partial_names.contains(&format!("i64_lit_{k}")));
        }

        // Oversized tables capped at 8 i32 and 4 i64 slots.
        let capped_cfg = TypedValConfig {
            i32_lits: (1000..1012).collect(),
            i64_lits: (2000..2008).collect(),
            ..Default::default()
        };
        let capped_st = TypedStackMaskState::new(capped_cfg).unwrap();
        let capped_names: Vec<String> = capped_st.vocab().iter().map(TypedToken::name).collect();
        assert!(capped_names.contains(&"i32_lit_7".to_string()));
        assert!(!capped_names.contains(&"i32_lit_8".to_string()));
        assert!(capped_names.contains(&"i64_lit_3".to_string()));
        assert!(!capped_names.contains(&"i64_lit_4".to_string()));
    }

    #[test]
    fn macro_ir_v5_i32_and_i64_lits_lower_validate_and_mask() {
        let i32_vals = vec![
            0x811C_9DC5u32 as i32,
            0x0100_0193,
            65521,
            10000,
            5000,
            5381,
            0x85EB_CA6Bu32 as i32,
            0xC2B2_AE35u32 as i32,
        ];
        let i64_vals = vec![
            1_000_000_000_000i64,
            0x517C_C1B7_2722_0A95i64,
            -999_999_999i64,
            i64::MAX,
        ];
        let cfg = TypedValConfig {
            params: vec![ValType::I32],
            result: ValType::I32,
            locals: vec![],
            memory_pages: None,
            imports: vec![],
            helpers: vec![],
            max_tokens: 64,
            max_control_depth: 2,
            allow_arena: false,
            i32_lits: i32_vals.clone(),
            i64_lits: i64_vals.clone(),
        };
        let mut st = TypedStackMaskState::new(cfg.clone()).unwrap();
        let names: Vec<String> = st.vocab().iter().map(TypedToken::name).collect();
        let idx = |n: &str| names.iter().position(|x| x == n).unwrap();

        // When only 1 token remains (max_tokens boundary), lit tokens must be masked out.
        let mut near_end = TypedStackMaskState::new(TypedValConfig {
            max_tokens: 4,
            i32_lits: vec![65521],
            i64_lits: vec![123_456_789],
            ..Default::default()
        })
        .unwrap();
        let ne_names: Vec<String> = near_end.vocab().iter().map(TypedToken::name).collect();
        let ne_idx = |n: &str| ne_names.iter().position(|x| x == n).unwrap();
        assert!(near_end.valid_mask()[ne_idx("i32_lit_0")]);
        assert!(near_end.valid_mask()[ne_idx("i64_lit_0")]);
        near_end.step(ne_idx("i32_lit_0")).unwrap();
        near_end.step(ne_idx("i32_lit_0")).unwrap();
        // Now 2 steps remain and stack has 2 i32s: must i32_add/drop + return, so pushing a lit is masked.
        assert!(!near_end.valid_mask()[ne_idx("i32_lit_0")]);
        assert!(!near_end.valid_mask()[ne_idx("i64_lit_0")]);

        let seq_names = [
            "i32_lit_0",
            "i32_lit_1",
            "i32_xor",
            "i32_lit_2",
            "i32_add",
            "i32_lit_3",
            "i32_add",
            "i32_lit_4",
            "i32_add",
            "i32_lit_5",
            "i32_add",
            "i32_lit_6",
            "i32_add",
            "i32_lit_7",
            "i32_add",
            "i64_lit_0",
            "i64_lit_1",
            "i64_xor",
            "i64_lit_2",
            "i64_add",
            "i64_lit_3",
            "i64_add",
            "i32_wrap_i64",
            "i32_add",
            "return",
        ];
        let mut seq = Vec::new();
        for tok in seq_names {
            let tid = idx(tok);
            assert!(st.valid_mask()[tid], "token `{tok}` masked unexpectedly");
            st.step(tid).unwrap();
            seq.push(tid);
        }
        let m = st.into_module("run").expect("v5 lit module");
        validate_module(&m).expect("v5 lit module validates");
        for v in &i32_vals {
            assert!(
                m.func.body.contains(&Instr::I32Const { value: *v }),
                "missing lowered i32 const {v}"
            );
        }
        for v in &i64_vals {
            assert!(
                m.func.body.contains(&Instr::I64Const { value: *v }),
                "missing lowered i64 const {v}"
            );
        }
        assert_eq!(decode_typed_tokens(cfg, &seq, "run").unwrap(), m);
    }
}
