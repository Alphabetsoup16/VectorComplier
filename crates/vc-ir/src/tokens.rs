//! Canonical discrete token codec and stack-state masking for Program IR v2 (`i32` scalar subset).
//!
//! Shared 1:1 with the Apple Silicon MLX decoder (`mlx/vocab.py`) and the pure-Rust
//! Safetensors transformer (`vc-bridge`). Every token sequence emitted under
//! [`StackMaskState`] is statically guaranteed to pass [`validate_module`].

use crate::ast::{Func, FuncSig, ImportDecl, Instr, Module, ValType, PROGRAM_IR_VERSION};
use crate::validate::{validate_module, ValidationError};
use thiserror::Error;

/// Total number of discrete token IDs in the shared Rust/MLX vocabulary.
pub const VOCAB_SIZE: usize = 31;

/// Maximum number of `i32` function parameters representable via `local_get_0..3`.
pub const MAX_TOKEN_PARAMS: usize = 4;

/// Fixed table of `i32` constants encoded directly in the token vocabulary.
pub const I32_CONST_TABLE: [i32; 10] = [0, 1, 2, -1, 3, 4, 8, 10, 16, 42];

/// Human-readable token names indexed by token ID `0..VOCAB_SIZE`.
pub const VOCAB_NAMES: [&str; VOCAB_SIZE] = [
    "<pad>",
    "<bos>",
    "return",
    "local_get_0",
    "local_get_1",
    "local_get_2",
    "local_get_3",
    "i32_const_0",
    "i32_const_1",
    "i32_const_2",
    "i32_const_-1",
    "i32_const_3",
    "i32_const_4",
    "i32_const_8",
    "i32_const_10",
    "i32_const_16",
    "i32_const_42",
    "i32_add",
    "i32_sub",
    "i32_mul",
    "i32_xor",
    "i32_and",
    "i32_or",
    "i32_shl",
    "i32_shr_s",
    "i32_eq",
    "i32_eqz",
    "i32_lt_s",
    "i32_gt_s",
    "select",
    "drop",
];

pub const PAD_ID: usize = 0;
pub const BOS_ID: usize = 1;
pub const RETURN_ID: usize = 2;

/// Errors returned by token encoding, decoding, or masked stepping.
#[derive(Debug, Error, PartialEq)]
pub enum TokenError {
    #[error("invalid token id {0} (vocab size {VOCAB_SIZE})")]
    InvalidTokenId(usize),
    #[error("token `{0}` is not allowed in the current stack state")]
    MaskedToken(&'static str),
    #[error("unexpected special token `{0}` inside function body")]
    UnexpectedSpecialToken(&'static str),
    #[error("token sequence ended without `return`")]
    MissingReturnToken,
    #[error("num_params {0} exceeds token codec maximum {MAX_TOKEN_PARAMS}")]
    TooManyParams(usize),
    #[error("module signature unsupported by token codec: {0}")]
    UnsupportedModule(&'static str),
    #[error("instruction `{0}` is not in the token vocabulary")]
    UnsupportedInstr(&'static str),
    #[error("unknown shorthand token `{0}`")]
    UnknownShorthandToken(String),
    #[error("i32 constant {0} is not in I32_CONST_TABLE")]
    UnsupportedConstant(i32),
    #[error("expected {expected} arguments, got {got}")]
    BadArity { expected: usize, got: usize },
    #[error("operand stack underflow during fast token evaluation")]
    StackUnderflow,
    #[error("operand stack overflow during fast token evaluation")]
    StackOverflow,
    #[error("expected stack depth 1 at return, got {0}")]
    InvalidReturnDepth(usize),
    #[error("decoded module failed validation: {0}")]
    Validation(#[from] ValidationError),
}

/// Discrete IR token corresponding to IDs `0..VOCAB_SIZE`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Token {
    Pad,
    Bos,
    Return,
    LocalGet(u32),
    I32Const(i32),
    I32Add,
    I32Sub,
    I32Mul,
    I32Xor,
    I32And,
    I32Or,
    I32Shl,
    I32ShrS,
    I32Eq,
    I32Eqz,
    I32LtS,
    I32GtS,
    Select,
    Drop,
}

impl Token {
    /// Convert token to its canonical ID in `0..VOCAB_SIZE`.
    pub const fn to_id(self) -> usize {
        match self {
            Self::Pad => 0,
            Self::Bos => 1,
            Self::Return => 2,
            Self::LocalGet(0) => 3,
            Self::LocalGet(1) => 4,
            Self::LocalGet(2) => 5,
            Self::LocalGet(3) => 6,
            Self::I32Const(0) => 7,
            Self::I32Const(1) => 8,
            Self::I32Const(2) => 9,
            Self::I32Const(-1) => 10,
            Self::I32Const(3) => 11,
            Self::I32Const(4) => 12,
            Self::I32Const(8) => 13,
            Self::I32Const(10) => 14,
            Self::I32Const(16) => 15,
            Self::I32Const(42) => 16,
            Self::I32Add => 17,
            Self::I32Sub => 18,
            Self::I32Mul => 19,
            Self::I32Xor => 20,
            Self::I32And => 21,
            Self::I32Or => 22,
            Self::I32Shl => 23,
            Self::I32ShrS => 24,
            Self::I32Eq => 25,
            Self::I32Eqz => 26,
            Self::I32LtS => 27,
            Self::I32GtS => 28,
            Self::Select => 29,
            Self::Drop => 30,
            Self::LocalGet(_) | Self::I32Const(_) => usize::MAX,
        }
    }

    /// Decode a canonical token ID in `0..VOCAB_SIZE`.
    pub const fn from_id(id: usize) -> Option<Self> {
        Some(match id {
            0 => Self::Pad,
            1 => Self::Bos,
            2 => Self::Return,
            3 => Self::LocalGet(0),
            4 => Self::LocalGet(1),
            5 => Self::LocalGet(2),
            6 => Self::LocalGet(3),
            7 => Self::I32Const(0),
            8 => Self::I32Const(1),
            9 => Self::I32Const(2),
            10 => Self::I32Const(-1),
            11 => Self::I32Const(3),
            12 => Self::I32Const(4),
            13 => Self::I32Const(8),
            14 => Self::I32Const(10),
            15 => Self::I32Const(16),
            16 => Self::I32Const(42),
            17 => Self::I32Add,
            18 => Self::I32Sub,
            19 => Self::I32Mul,
            20 => Self::I32Xor,
            21 => Self::I32And,
            22 => Self::I32Or,
            23 => Self::I32Shl,
            24 => Self::I32ShrS,
            25 => Self::I32Eq,
            26 => Self::I32Eqz,
            27 => Self::I32LtS,
            28 => Self::I32GtS,
            29 => Self::Select,
            30 => Self::Drop,
            _ => return None,
        })
    }

    /// Canonical name matching [`VOCAB_NAMES`].
    pub const fn name(self) -> &'static str {
        let id = self.to_id();
        if id < VOCAB_SIZE {
            VOCAB_NAMES[id]
        } else {
            "<invalid>"
        }
    }

    /// Stack effect `(pops, pushes)` for non-control instructions; `None` for `Pad`/`Bos`/`Return`.
    pub const fn stack_effect(self) -> Option<(usize, usize)> {
        Some(match self {
            Self::LocalGet(_) | Self::I32Const(_) => (0, 1),
            Self::I32Add
            | Self::I32Sub
            | Self::I32Mul
            | Self::I32Xor
            | Self::I32And
            | Self::I32Or
            | Self::I32Shl
            | Self::I32ShrS
            | Self::I32Eq
            | Self::I32LtS
            | Self::I32GtS => (2, 1),
            Self::I32Eqz => (1, 1),
            Self::Select => (3, 1),
            Self::Drop => (1, 0),
            Self::Pad | Self::Bos | Self::Return => return None,
        })
    }

    /// Convert an instruction token into a Program IR [`Instr`].
    pub fn to_instr(self) -> Result<Instr, TokenError> {
        Ok(match self {
            Self::Return => Instr::Return,
            Self::LocalGet(index) => Instr::LocalGet { index },
            Self::I32Const(value) => Instr::I32Const { value },
            Self::I32Add => Instr::I32Add,
            Self::I32Sub => Instr::I32Sub,
            Self::I32Mul => Instr::I32Mul,
            Self::I32Xor => Instr::I32Xor,
            Self::I32And => Instr::I32And,
            Self::I32Or => Instr::I32Or,
            Self::I32Shl => Instr::I32Shl,
            Self::I32ShrS => Instr::I32ShrS,
            Self::I32Eq => Instr::I32Eq,
            Self::I32Eqz => Instr::I32Eqz,
            Self::I32LtS => Instr::I32LtS,
            Self::I32GtS => Instr::I32GtS,
            Self::Select => Instr::Select,
            Self::Drop => Instr::Drop,
            Self::Pad => return Err(TokenError::UnexpectedSpecialToken("<pad>")),
            Self::Bos => return Err(TokenError::UnexpectedSpecialToken("<bos>")),
        })
    }

    /// Convert a Program IR [`Instr`] into its discrete [`Token`].
    pub fn from_instr(instr: &Instr) -> Result<Self, TokenError> {
        Ok(match instr {
            Instr::Return => Self::Return,
            Instr::LocalGet { index } if *index < MAX_TOKEN_PARAMS as u32 => Self::LocalGet(*index),
            Instr::LocalGet { .. } => return Err(TokenError::UnsupportedInstr("local_get>=4")),
            Instr::I32Const { value } => {
                if I32_CONST_TABLE.contains(value) {
                    Self::I32Const(*value)
                } else {
                    return Err(TokenError::UnsupportedConstant(*value));
                }
            }
            Instr::I32Add => Self::I32Add,
            Instr::I32Sub => Self::I32Sub,
            Instr::I32Mul => Self::I32Mul,
            Instr::I32Xor => Self::I32Xor,
            Instr::I32And => Self::I32And,
            Instr::I32Or => Self::I32Or,
            Instr::I32Shl => Self::I32Shl,
            Instr::I32ShrS => Self::I32ShrS,
            Instr::I32Eq => Self::I32Eq,
            Instr::I32Eqz => Self::I32Eqz,
            Instr::I32LtS => Self::I32LtS,
            Instr::I32GtS => Self::I32GtS,
            Instr::Select => Self::Select,
            Instr::Drop => Self::Drop,
            Instr::I64Const { .. }
            | Instr::F32Const { .. }
            | Instr::F64Const { .. }
            | Instr::I32TruncF32S
            | Instr::F32ConvertI32S
            | Instr::F32Add
            | Instr::F32Sub
            | Instr::F32Mul
            | Instr::F32Div
            | Instr::F32Neg
            | Instr::F32Abs
            | Instr::I32DivS
            | Instr::I32DivU
            | Instr::I32RemS
            | Instr::I32RemU
            | Instr::I32Ne
            | Instr::I32LeS
            | Instr::I32LeU
            | Instr::I32GeS
            | Instr::I32GeU
            | Instr::I32Clz
            | Instr::I32Ctz
            | Instr::I32Popcnt
            | Instr::I32Rotl
            | Instr::I32Rotr
            | Instr::F32Copysign
            | Instr::F32Eq
            | Instr::F32Le
            | Instr::F32Ge
            | Instr::F32Sqrt
            | Instr::I32ReinterpretF32
            | Instr::F32ReinterpretI32
            | Instr::F32Gt
            | Instr::F32Lt
            | Instr::I32ShrU
            | Instr::I32LtU
            | Instr::I32GtU
            | Instr::I64DivS
            | Instr::I64DivU
            | Instr::I64RemS
            | Instr::I64RemU
            | Instr::I64ExtendI32U
            | Instr::I64Ne
            | Instr::I64Shl
            | Instr::I64ShrS
            | Instr::I64ShrU
            | Instr::F64Add
            | Instr::F64Sub
            | Instr::F64Mul
            | Instr::F64Div
            | Instr::F64Neg
            | Instr::F64Abs
            | Instr::F64Gt
            | Instr::F64Lt
            | Instr::LocalSet { .. }
            | Instr::Block { .. }
            | Instr::Loop { .. }
            | Instr::Br { .. }
            | Instr::BrIf { .. }
            | Instr::IfElse { .. }
            | Instr::I64ExtendI32S
            | Instr::I32WrapI64
            | Instr::I64Add
            | Instr::I64Sub
            | Instr::I64Mul
            | Instr::I64And
            | Instr::I64Or
            | Instr::I64Xor
            | Instr::I64Eq
            | Instr::I64LtS
            | Instr::I64LtU
            | Instr::I64GtS
            | Instr::I64GtU
            | Instr::I32Load { .. }
            | Instr::I32Store { .. }
            | Instr::I32Load8U { .. }
            | Instr::I32Store8 { .. }
            | Instr::I64Load { .. }
            | Instr::I64Store { .. }
            | Instr::F32Load { .. }
            | Instr::F32Store { .. }
            | Instr::F64Load { .. }
            | Instr::F64Store { .. }
            | Instr::CallImport { .. }
            | Instr::CallLocal { .. } => {
                return Err(TokenError::UnsupportedInstr("non-i32-token-op"))
            }
        })
    }
}

/// Encode a validated `i32` Program IR v2 module into body token IDs ending in [`RETURN_ID`].
pub fn encode_module(module: &Module) -> Result<Vec<usize>, TokenError> {
    if module.program_ir_version != PROGRAM_IR_VERSION {
        return Err(TokenError::UnsupportedModule("program_ir_version != 2"));
    }
    if module.func.sig.params.len() > MAX_TOKEN_PARAMS {
        return Err(TokenError::TooManyParams(module.func.sig.params.len()));
    }
    if !module.func.sig.params.iter().all(|t| *t == ValType::I32) {
        return Err(TokenError::UnsupportedModule("non-i32 param"));
    }
    if module.func.sig.results != [ValType::I32] {
        return Err(TokenError::UnsupportedModule("results != [i32]"));
    }
    if !module.func.locals.is_empty() {
        return Err(TokenError::UnsupportedModule("locals must be empty"));
    }
    if !module.imports.is_empty() {
        return Err(TokenError::UnsupportedModule(
            "imports must be empty for fixed-vocab encode",
        ));
    }
    validate_module(module)?;

    let mut out = Vec::with_capacity(module.func.body.len());
    for instr in &module.func.body {
        out.push(Token::from_instr(instr)?.to_id());
    }
    Ok(out)
}

/// Reconstruct and validate a Program IR v2 [`Module`] from token IDs.
///
/// Accepts an optional leading [`BOS_ID`], stops at the first [`RETURN_ID`],
/// and validates the resulting module via [`validate_module`].
pub fn decode_tokens(
    tokens: &[usize],
    num_params: usize,
    export_name: &str,
) -> Result<Module, TokenError> {
    if num_params > MAX_TOKEN_PARAMS {
        return Err(TokenError::TooManyParams(num_params));
    }

    let slice = match tokens.first().copied() {
        Some(BOS_ID) => &tokens[1..],
        _ => tokens,
    };

    let mut body = Vec::with_capacity(slice.len());
    let mut saw_return = false;
    for &id in slice {
        let tok = Token::from_id(id).ok_or(TokenError::InvalidTokenId(id))?;
        let instr = tok.to_instr()?;
        let is_ret = matches!(tok, Token::Return);
        body.push(instr);
        if is_ret {
            saw_return = true;
            break;
        }
    }

    if !saw_return {
        return Err(TokenError::MissingReturnToken);
    }

    let module = Module {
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
    };
    validate_module(&module)?;
    Ok(module)
}

/// Finite-horizon stack automaton for guaranteed-valid autoregressive token decoding.
///
/// At every decoding step, [`StackMaskState::valid_mask`] enables only tokens that:
/// 1. Do not underflow the `i32` operand stack or reference an out-of-bounds parameter.
/// 2. Preserve reachability to `stack_depth == 1` within the remaining `max_body_tokens` budget.
#[derive(Clone, Debug)]
pub struct StackMaskState {
    num_params: usize,
    max_body_tokens: usize,
    stack_depth: usize,
    steps_taken: usize,
    finished: bool,
}

impl StackMaskState {
    /// Create a new mask state for `num_params` `i32` arguments and a body budget of
    /// `max_body_tokens` instructions (including the trailing `Return`; clamped to `>= 2`).
    pub fn new(num_params: usize, max_body_tokens: usize) -> Result<Self, TokenError> {
        if num_params > MAX_TOKEN_PARAMS {
            return Err(TokenError::TooManyParams(num_params));
        }
        Ok(Self {
            num_params,
            max_body_tokens: max_body_tokens.max(2),
            stack_depth: 0,
            steps_taken: 0,
            finished: false,
        })
    }

    pub fn stack_depth(&self) -> usize {
        self.stack_depth
    }

    pub fn steps_taken(&self) -> usize {
        self.steps_taken
    }

    pub fn is_finished(&self) -> bool {
        self.finished
    }

    /// Return `[bool; VOCAB_SIZE]` where `true` indicates a statically legal next token.
    pub fn valid_mask(&self) -> [bool; VOCAB_SIZE] {
        let mut mask = [false; VOCAB_SIZE];
        if self.finished {
            return mask;
        }

        let rem_non_return = (self.max_body_tokens - 1).saturating_sub(self.steps_taken);
        if self.stack_depth == 1 {
            mask[RETURN_ID] = true;
        }
        if rem_non_return == 0 {
            return mask;
        }

        let rem_after = rem_non_return - 1;
        for (id, slot) in mask.iter_mut().enumerate().skip(3) {
            let Some(tok) = Token::from_id(id) else {
                continue;
            };
            if let Token::LocalGet(idx) = tok {
                if (idx as usize) >= self.num_params {
                    continue;
                }
            }
            let Some((pops, pushes)) = tok.stack_effect() else {
                continue;
            };
            if self.stack_depth < pops {
                continue;
            }
            let next_depth = self.stack_depth - pops + pushes;
            let reachable = (next_depth >= 1 && next_depth - 1 <= rem_after)
                || (next_depth == 0 && rem_after >= 1);
            *slot = reachable;
        }
        mask
    }

    /// Advance the state by one token ID, failing closed if the token is invalid or masked out.
    pub fn step(&mut self, id: usize) -> Result<bool, TokenError> {
        let tok = Token::from_id(id).ok_or(TokenError::InvalidTokenId(id))?;
        let mask = self.valid_mask();
        if !mask[id] {
            return Err(TokenError::MaskedToken(tok.name()));
        }
        if id == RETURN_ID {
            self.steps_taken += 1;
            self.finished = true;
            return Ok(true);
        }
        let (pops, pushes) = tok
            .stack_effect()
            .ok_or(TokenError::UnexpectedSpecialToken(tok.name()))?;
        self.stack_depth = self.stack_depth - pops + pushes;
        self.steps_taken += 1;
        Ok(false)
    }
}

/// Finite-horizon stack automaton extended with typed `call_import` tokens (`id >= VOCAB_SIZE`).
///
/// Each entry `slot` in `imports` adds one discrete action at token ID `VOCAB_SIZE + slot`
/// popping `imp.sig.params.len()` `i32` operands and pushing 1 `i32` result, preserving 100%
/// static validity under [`validate_module`].
#[derive(Clone, Debug)]
pub struct DynamicStackMaskState {
    num_params: usize,
    max_body_tokens: usize,
    imports: Vec<ImportDecl>,
    stack_depth: usize,
    steps_taken: usize,
    finished: bool,
}

impl DynamicStackMaskState {
    pub fn new(
        num_params: usize,
        max_body_tokens: usize,
        imports: Vec<ImportDecl>,
    ) -> Result<Self, TokenError> {
        if num_params > MAX_TOKEN_PARAMS {
            return Err(TokenError::TooManyParams(num_params));
        }
        for imp in &imports {
            if !imp.sig.params.iter().all(|t| *t == ValType::I32)
                || imp.sig.results != [ValType::I32]
            {
                return Err(TokenError::UnsupportedModule(
                    "dynamic mask imports must be i32 -> i32",
                ));
            }
        }
        Ok(Self {
            num_params,
            max_body_tokens: max_body_tokens.max(2),
            imports,
            stack_depth: 0,
            steps_taken: 0,
            finished: false,
        })
    }

    pub fn vocab_size(&self) -> usize {
        VOCAB_SIZE + self.imports.len()
    }

    pub fn imports(&self) -> &[ImportDecl] {
        &self.imports
    }

    pub fn stack_depth(&self) -> usize {
        self.stack_depth
    }

    pub fn is_finished(&self) -> bool {
        self.finished
    }

    pub fn valid_mask(&self) -> Vec<bool> {
        let mut mask = vec![false; self.vocab_size()];
        if self.finished {
            return mask;
        }
        let rem_non_return = (self.max_body_tokens - 1).saturating_sub(self.steps_taken);
        if self.stack_depth == 1 {
            mask[RETURN_ID] = true;
        }
        if rem_non_return == 0 {
            return mask;
        }
        let rem_after = rem_non_return - 1;
        for (id, slot) in mask[..VOCAB_SIZE].iter_mut().enumerate().skip(3) {
            let Some(tok) = Token::from_id(id) else {
                continue;
            };
            if let Token::LocalGet(idx) = tok {
                if (idx as usize) >= self.num_params {
                    continue;
                }
            }
            let Some((pops, pushes)) = tok.stack_effect() else {
                continue;
            };
            if self.stack_depth < pops {
                continue;
            }
            let next_depth = self.stack_depth - pops + pushes;
            *slot = (next_depth >= 1 && next_depth - 1 <= rem_after)
                || (next_depth == 0 && rem_after >= 1);
        }
        for (slot_idx, imp) in self.imports.iter().enumerate() {
            let pops = imp.sig.params.len();
            if self.stack_depth < pops {
                continue;
            }
            let next_depth = self.stack_depth - pops + 1;
            let reachable = next_depth >= 1 && next_depth - 1 <= rem_after;
            mask[VOCAB_SIZE + slot_idx] = reachable;
        }
        mask
    }

    pub fn step(&mut self, id: usize) -> Result<bool, TokenError> {
        let mask = self.valid_mask();
        if id >= mask.len() {
            return Err(TokenError::InvalidTokenId(id));
        }
        if !mask[id] {
            if let Some(tok) = Token::from_id(id) {
                return Err(TokenError::MaskedToken(tok.name()));
            }
            return Err(TokenError::MaskedToken("call_import"));
        }
        if id == RETURN_ID {
            self.steps_taken += 1;
            self.finished = true;
            return Ok(true);
        }
        let (pops, pushes) = if id < VOCAB_SIZE {
            let tok = Token::from_id(id).ok_or(TokenError::InvalidTokenId(id))?;
            tok.stack_effect()
                .ok_or(TokenError::UnexpectedSpecialToken(tok.name()))?
        } else {
            let imp = &self.imports[id - VOCAB_SIZE];
            (imp.sig.params.len(), 1)
        };
        self.stack_depth = self.stack_depth - pops + pushes;
        self.steps_taken += 1;
        Ok(false)
    }
}

/// Reconstruct and validate a Program IR v2 [`Module`] from extended token IDs (`id >= VOCAB_SIZE`
/// maps to `Instr::CallImport { index: (id - VOCAB_SIZE) as u32 }`).
pub fn decode_dynamic_tokens(
    tokens: &[usize],
    num_params: usize,
    imports: Vec<ImportDecl>,
    export_name: &str,
) -> Result<Module, TokenError> {
    if num_params > MAX_TOKEN_PARAMS {
        return Err(TokenError::TooManyParams(num_params));
    }
    let slice = match tokens.first().copied() {
        Some(BOS_ID) => &tokens[1..],
        _ => tokens,
    };
    let mut body = Vec::with_capacity(slice.len());
    let mut saw_return = false;
    for &id in slice {
        if id >= VOCAB_SIZE {
            let slot = id - VOCAB_SIZE;
            if slot >= imports.len() {
                return Err(TokenError::InvalidTokenId(id));
            }
            body.push(Instr::CallImport { index: slot as u32 });
            continue;
        }
        let tok = Token::from_id(id).ok_or(TokenError::InvalidTokenId(id))?;
        let instr = tok.to_instr()?;
        let is_ret = matches!(tok, Token::Return);
        body.push(instr);
        if is_ret {
            saw_return = true;
            break;
        }
    }
    if !saw_return {
        return Err(TokenError::MissingReturnToken);
    }
    let module = Module {
        program_ir_version: PROGRAM_IR_VERSION,
        export_name: export_name.to_string(),
        imports,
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
    };
    validate_module(&module)?;
    Ok(module)
}

fn parse_shorthand_param_index(tok: &str) -> Option<u32> {
    let suffix = tok
        .strip_prefix("local_get_")
        .or_else(|| tok.strip_prefix("arg"))
        .or_else(|| tok.strip_prefix('p'))?;
    if suffix.is_empty() || !suffix.bytes().all(|b| b.is_ascii_digit()) {
        return None;
    }
    let idx = suffix.parse::<usize>().ok()?;
    (idx < MAX_TOKEN_PARAMS).then_some(idx as u32)
}

/// Infer the minimum `num_params` (`0..=MAX_TOKEN_PARAMS`) required by a shorthand token string.
pub fn infer_shorthand_num_params(s: &str) -> usize {
    let mut needed = 0usize;
    for raw in s.split(|c: char| c.is_ascii_whitespace() || c == ',') {
        let lower = raw.trim().to_ascii_lowercase();
        if let Some(idx) = parse_shorthand_param_index(&lower) {
            needed = needed.max(idx as usize + 1);
        }
    }
    needed
}

/// Parse a compact whitespace- or comma-separated token shorthand string
/// (e.g. `"arg0 arg1 add ret"` or `"local_get_0, local_get_1, i32_add, return"`)
/// into a validated Program IR v2 [`Module`] with `num_params` `i32` parameters.
pub fn parse_token_shorthand(s: &str, num_params: usize) -> Result<Module, TokenError> {
    if num_params > MAX_TOKEN_PARAMS {
        return Err(TokenError::TooManyParams(num_params));
    }
    let mut body = Vec::new();
    let mut saw_return = false;
    let mut first = true;

    for raw in s.split(|c: char| c.is_ascii_whitespace() || c == ',') {
        let trimmed = raw.trim();
        if trimmed.is_empty() {
            continue;
        }
        let lower = trimmed.to_ascii_lowercase();
        if first && (lower == "<bos>" || lower == "bos") {
            first = false;
            continue;
        }
        first = false;
        if lower == "<pad>" || lower == "pad" || lower == "<bos>" || lower == "bos" {
            return Err(TokenError::UnexpectedSpecialToken(
                if lower.contains("pad") {
                    "<pad>"
                } else {
                    "<bos>"
                },
            ));
        }
        if lower == "ret" || lower == "return" {
            body.push(Instr::Return);
            saw_return = true;
            break;
        }
        if let Some(idx) = parse_shorthand_param_index(&lower) {
            body.push(Instr::LocalGet { index: idx });
            continue;
        }
        if let Some(val_str) = lower
            .strip_prefix("i32_const_")
            .or_else(|| lower.strip_prefix("const_"))
        {
            let value = val_str
                .parse::<i32>()
                .map_err(|_| TokenError::UnknownShorthandToken(trimmed.to_string()))?;
            body.push(Instr::I32Const { value });
            continue;
        }
        let instr = match lower.as_str() {
            "i32_add" | "add" | "+" => Instr::I32Add,
            "i32_sub" | "sub" | "-" => Instr::I32Sub,
            "i32_mul" | "mul" | "*" => Instr::I32Mul,
            "i32_xor" | "xor" | "^" => Instr::I32Xor,
            "i32_and" | "and" | "&" => Instr::I32And,
            "i32_or" | "or" | "|" => Instr::I32Or,
            "i32_shl" | "shl" | "<<" => Instr::I32Shl,
            "i32_shr_s" | "shr_s" | "shr" | ">>" => Instr::I32ShrS,
            "i32_shr_u" | "shr_u" | ">>>" => Instr::I32ShrU,
            "i32_eq" | "eq" | "==" => Instr::I32Eq,
            "i32_eqz" | "eqz" | "!" => Instr::I32Eqz,
            "i32_lt_s" | "lt_s" | "lt" | "<" => Instr::I32LtS,
            "i32_lt_u" | "lt_u" => Instr::I32LtU,
            "i32_gt_s" | "gt_s" | "gt" | ">" => Instr::I32GtS,
            "i32_gt_u" | "gt_u" => Instr::I32GtU,
            "select" | "sel" => Instr::Select,
            "drop" => Instr::Drop,
            _ => {
                if let Ok(value) = lower.parse::<i32>() {
                    Instr::I32Const { value }
                } else {
                    return Err(TokenError::UnknownShorthandToken(trimmed.to_string()));
                }
            }
        };
        body.push(instr);
    }

    if !saw_return {
        return Err(TokenError::MissingReturnToken);
    }

    let module = Module {
        program_ir_version: PROGRAM_IR_VERSION,
        export_name: "run".to_string(),
        imports: Vec::new(),
        memory_pages: None,
        helpers: Vec::new(),
        func: Func {
            sig: FuncSig {
                params: vec![ValType::I32; num_params],
                results: vec![ValType::I32],
            },
            locals: Vec::new(),
            body,
        },
    };
    validate_module(&module)?;
    Ok(module)
}

/// Zero-allocation fast evaluator for valid 31-vocab `i32` scalar token bodies.
///
/// Matches WebAssembly two's-complement `i32` semantics without allocating a [`Module`] AST.
pub fn eval_tokens_i32_fast(
    tokens: &[usize],
    num_params: usize,
    args: &[i32],
) -> Result<i32, TokenError> {
    if num_params > MAX_TOKEN_PARAMS {
        return Err(TokenError::TooManyParams(num_params));
    }
    if args.len() != num_params {
        return Err(TokenError::BadArity {
            expected: num_params,
            got: args.len(),
        });
    }
    let slice = match tokens.first().copied() {
        Some(BOS_ID) => &tokens[1..],
        _ => tokens,
    };
    let mut stack = [0i32; 64];
    let mut sp = 0usize;

    for &id in slice {
        match id {
            0 => return Err(TokenError::UnexpectedSpecialToken("<pad>")),
            1 => return Err(TokenError::UnexpectedSpecialToken("<bos>")),
            2 => {
                if sp != 1 {
                    return Err(TokenError::InvalidReturnDepth(sp));
                }
                return Ok(stack[0]);
            }
            3..=6 => {
                let idx = id - 3;
                if idx >= num_params {
                    return Err(TokenError::UnsupportedInstr("local_get>=num_params"));
                }
                if sp >= stack.len() {
                    return Err(TokenError::StackOverflow);
                }
                stack[sp] = args[idx];
                sp += 1;
            }
            7..=16 => {
                if sp >= stack.len() {
                    return Err(TokenError::StackOverflow);
                }
                stack[sp] = I32_CONST_TABLE[id - 7];
                sp += 1;
            }
            17..=25 | 27 | 28 => {
                if sp < 2 {
                    return Err(TokenError::StackUnderflow);
                }
                let b = stack[sp - 1];
                let a = stack[sp - 2];
                stack[sp - 2] = match id {
                    17 => a.wrapping_add(b),
                    18 => a.wrapping_sub(b),
                    19 => a.wrapping_mul(b),
                    20 => a ^ b,
                    21 => a & b,
                    22 => a | b,
                    23 => a.wrapping_shl(b as u32),
                    24 => a.wrapping_shr(b as u32),
                    25 => i32::from(a == b),
                    27 => i32::from(a < b),
                    28 => i32::from(a > b),
                    _ => unreachable!(),
                };
                sp -= 1;
            }
            26 => {
                if sp == 0 {
                    return Err(TokenError::StackUnderflow);
                }
                stack[sp - 1] = i32::from(stack[sp - 1] == 0);
            }
            29 => {
                if sp < 3 {
                    return Err(TokenError::StackUnderflow);
                }
                let cond = stack[sp - 1];
                let v2 = stack[sp - 2];
                let v1 = stack[sp - 3];
                stack[sp - 3] = if cond != 0 { v1 } else { v2 };
                sp -= 2;
            }
            30 => {
                if sp == 0 {
                    return Err(TokenError::StackUnderflow);
                }
                sp -= 1;
            }
            _ => return Err(TokenError::InvalidTokenId(id)),
        }
    }
    Err(TokenError::MissingReturnToken)
}

#[cfg(test)]
mod tests {
    use super::*;
    use proptest::prelude::*;

    fn sample_module(params: usize, body: Vec<Instr>) -> Module {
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
    fn vocab_names_match_token_ids() {
        for (id, name) in VOCAB_NAMES.iter().enumerate() {
            let tok = Token::from_id(id).expect("valid id");
            assert_eq!(tok.to_id(), id);
            assert_eq!(tok.name(), *name);
        }
        assert!(Token::from_id(VOCAB_SIZE).is_none());
    }

    #[test]
    fn roundtrip_encode_decode_canonical_programs() {
        let programs = [
            (
                2,
                vec![
                    Instr::LocalGet { index: 0 },
                    Instr::LocalGet { index: 1 },
                    Instr::I32Add,
                    Instr::Return,
                ],
            ),
            (
                2,
                vec![
                    Instr::LocalGet { index: 0 },
                    Instr::LocalGet { index: 1 },
                    Instr::LocalGet { index: 0 },
                    Instr::LocalGet { index: 1 },
                    Instr::I32GtS,
                    Instr::Select,
                    Instr::Return,
                ],
            ),
            (
                1,
                vec![
                    Instr::LocalGet { index: 0 },
                    Instr::I32Const { value: 0 },
                    Instr::LocalGet { index: 0 },
                    Instr::I32Sub,
                    Instr::LocalGet { index: 0 },
                    Instr::I32Const { value: 0 },
                    Instr::I32LtS,
                    Instr::Select,
                    Instr::Return,
                ],
            ),
            (0, vec![Instr::I32Const { value: 42 }, Instr::Return]),
        ];

        for (n_params, body) in programs {
            let m = sample_module(n_params, body);
            let ids = encode_module(&m).expect("encode");
            let decoded = decode_tokens(&ids, n_params, "run").expect("decode");
            assert_eq!(decoded, m);

            let mut with_bos = vec![BOS_ID];
            with_bos.extend_from_slice(&ids);
            with_bos.push(PAD_ID);
            let decoded_bos = decode_tokens(&with_bos, n_params, "run").expect("decode with bos");
            assert_eq!(decoded_bos, m);
        }
    }

    #[test]
    fn masked_rollout_always_terminates_and_validates() {
        let mut seed: u64 = 0x9E37_79B9_7F4A_7C15;
        let mut next_u64 = || {
            seed ^= seed << 13;
            seed ^= seed >> 7;
            seed ^= seed << 17;
            seed
        };

        for trial in 0..5_000 {
            let num_params = trial % (MAX_TOKEN_PARAMS + 1);
            let max_body = 2 + (trial % 23);
            let mut st = StackMaskState::new(num_params, max_body).unwrap();
            let mut toks = Vec::new();
            while !st.is_finished() {
                let mask = st.valid_mask();
                let choices: Vec<usize> = mask
                    .iter()
                    .enumerate()
                    .filter_map(|(i, ok)| ok.then_some(i))
                    .collect();
                assert!(
                    !choices.is_empty(),
                    "empty mask at step {} depth {}",
                    st.steps_taken(),
                    st.stack_depth()
                );
                let pick = choices[(next_u64() as usize) % choices.len()];
                toks.push(pick);
                st.step(pick).expect("masked choice must succeed");
            }
            assert!(toks.len() <= max_body);
            assert_eq!(toks.last().copied(), Some(RETURN_ID));
            decode_tokens(&toks, num_params, "run").expect("decoded rollout must validate");
        }
    }

    proptest! {
        #[test]
        fn prop_random_masked_rollouts_validate(
            num_params in 0usize..=MAX_TOKEN_PARAMS,
            max_body in 2usize..=24,
            choices in proptest::collection::vec(0usize..1000, 1..30),
        ) {
            let mut st = StackMaskState::new(num_params, max_body).unwrap();
            let mut toks = Vec::new();
            let mut idx = 0usize;
            while !st.is_finished() {
                let mask = st.valid_mask();
                let allowed: Vec<usize> = mask
                    .iter()
                    .enumerate()
                    .filter_map(|(i, ok)| ok.then_some(i))
                    .collect();
                prop_assert!(!allowed.is_empty());
                let pick = allowed[choices[idx % choices.len()] % allowed.len()];
                idx += 1;
                toks.push(pick);
                st.step(pick).unwrap();
            }
            prop_assert!(toks.len() <= max_body);
            let m = decode_tokens(&toks, num_params, "run").unwrap();
            validate_module(&m).unwrap();
        }
    }

    #[test]
    fn dynamic_mask_with_imports_always_validates() {
        let imports = vec![
            ImportDecl {
                module: "std.bits".into(),
                name: "popcnt".into(),
                sig: FuncSig {
                    params: vec![ValType::I32],
                    results: vec![ValType::I32],
                },
            },
            ImportDecl {
                module: "std.math".into(),
                name: "gcd".into(),
                sig: FuncSig {
                    params: vec![ValType::I32, ValType::I32],
                    results: vec![ValType::I32],
                },
            },
        ];
        let mut seed: u64 = 0x517C_C1B7_2722_0A95;
        let mut next_u64 = || {
            seed ^= seed << 13;
            seed ^= seed >> 7;
            seed ^= seed << 17;
            seed
        };
        for trial in 0..1_000 {
            let num_params = trial % (MAX_TOKEN_PARAMS + 1);
            let max_body = 2 + (trial % 18);
            let mut st = DynamicStackMaskState::new(num_params, max_body, imports.clone()).unwrap();
            let mut toks = Vec::new();
            while !st.is_finished() {
                let mask = st.valid_mask();
                let choices: Vec<usize> = mask
                    .iter()
                    .enumerate()
                    .filter_map(|(i, ok)| ok.then_some(i))
                    .collect();
                assert_ne!(choices, [] as [usize; 0]);
                let pick = choices[(next_u64() as usize) % choices.len()];
                toks.push(pick);
                st.step(pick).unwrap();
            }
            decode_dynamic_tokens(&toks, num_params, imports.clone(), "run")
                .expect("dynamic decoded rollout must validate");
        }
    }

    #[test]
    fn parses_compact_token_shorthand_and_rejects_bad_inputs() {
        let m1 = parse_token_shorthand("arg0 arg1 add ret", 2).expect("arg shorthand");
        let m2 =
            parse_token_shorthand("local_get_0, local_get_1, i32_add, return", 2).expect("csv");
        assert_eq!(m1.func.body, m2.func.body);

        let m3 = parse_token_shorthand("arg0 -1 mul arg0 arg0 0 < select ret", 1)
            .expect("abs shorthand");
        assert_eq!(m3.func.sig.params.len(), 1);
        assert_eq!(infer_shorthand_num_params("arg0 arg2 i32_add ret"), 3);
        assert_eq!(infer_shorthand_num_params("42 ret"), 0);

        assert!(matches!(
            parse_token_shorthand("arg0 arg1 add", 2),
            Err(TokenError::MissingReturnToken)
        ));
        assert!(matches!(
            parse_token_shorthand("arg0 nope ret", 1),
            Err(TokenError::UnknownShorthandToken(_))
        ));

        let rotl = parse_token_shorthand("arg0 arg1 shl arg0 0 arg1 sub shr_u or ret", 2)
            .expect("rotl32 shorthand");
        assert!(rotl.func.body.contains(&Instr::I32ShrU));

        let ucmp = parse_token_shorthand("arg0 arg1 lt_u arg0 arg1 gt_u i32_add ret", 2)
            .expect("unsigned cmp shorthand");
        assert!(ucmp.func.body.contains(&Instr::I32LtU));
        assert!(ucmp.func.body.contains(&Instr::I32GtU));
        let ucmp_sym = parse_token_shorthand("arg0 arg1 >>> ret", 2).expect("shift right unsigned");
        assert!(ucmp_sym.func.body.contains(&Instr::I32ShrU));
    }
}
