use serde::{Deserialize, Serialize};

/// Program IR schema version (must match JSON `program_ir_version`).
///
/// **v2** adds `f32`/`f64`, structured control (`block`, `if_else`), and richer arithmetic.
pub const PROGRAM_IR_VERSION: u32 = 2;

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum ValType {
    I32,
    I64,
    F32,
    F64,
}

#[derive(Clone, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub struct FuncSig {
    pub params: Vec<ValType>,
    pub results: Vec<ValType>,
}

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(tag = "op", rename_all = "snake_case")]
pub enum Instr {
    /// Push constant i32.
    I32Const {
        value: i32,
    },
    /// Push constant i64.
    I64Const {
        value: i64,
    },
    /// IEEE-754 `f32` constant (`serde_json` number).
    F32Const {
        value: f32,
    },
    /// IEEE-754 `f64` constant.
    F64Const {
        value: f64,
    },
    I32Add,
    I32Sub,
    I32Mul,
    /// Bitwise AND on two i32 values.
    I32And,
    /// Bitwise OR on two i32 values.
    I32Or,
    /// Bitwise XOR on two i32 values.
    I32Xor,
    /// Shift left on i32 (`val, shift` → `val << (shift & 31)`).
    I32Shl,
    /// Arithmetic shift right on i32 (`val, shift` → `val >> (shift & 31)`).
    I32ShrS,
    /// Logical (unsigned) shift right on i32 (`val, shift` → `(val as u32) >> (shift & 31)`).
    I32ShrU,
    /// Signed i32 division (`lhs, rhs` → `lhs / rhs`, traps on `rhs == 0` or `i32::MIN / -1`).
    I32DivS,
    /// Unsigned i32 division (`lhs, rhs` → `(lhs as u32) / (rhs as u32)`, traps on `rhs == 0`).
    I32DivU,
    /// Signed i32 remainder (`lhs, rhs` → `lhs % rhs`, traps on `rhs == 0`, `i32::MIN % -1 == 0`).
    I32RemS,
    /// Unsigned i32 remainder (`lhs, rhs` → `(lhs as u32) % (rhs as u32)`, traps on `rhs == 0`).
    I32RemU,
    /// Not equal (`i32,i32` → `i32`, Wasm `i32.ne`): result is 1 or 0.
    I32Ne,
    /// Equal (`i32,i32` → `i32`, Wasm `i32.eq`): result is 1 or 0.
    I32Eq,
    /// Equals zero (`i32` → `i32`, Wasm `i32.eqz`).
    I32Eqz,
    /// Signed less-than (`i32,i32` → `i32`, Wasm `i32.lt_s`).
    I32LtS,
    /// Unsigned less-than (`i32,i32` → `i32`, Wasm `i32.lt_u`).
    I32LtU,
    /// Signed greater-than (`i32,i32` → `i32`, Wasm `i32.gt_s`).
    I32GtS,
    /// Unsigned greater-than (`i32,i32` → `i32`, Wasm `i32.gt_u`).
    I32GtU,
    /// Signed less-or-equal (`i32,i32` → `i32`, Wasm `i32.le_s`).
    I32LeS,
    /// Unsigned less-or-equal (`i32,i32` → `i32`, Wasm `i32.le_u`).
    I32LeU,
    /// Signed greater-or-equal (`i32,i32` → `i32`, Wasm `i32.ge_s`).
    I32GeS,
    /// Unsigned greater-or-equal (`i32,i32` → `i32`, Wasm `i32.ge_u`).
    I32GeU,
    /// Count leading zero bits (`i32` → `i32`, Wasm `i32.clz`).
    I32Clz,
    /// Count trailing zero bits (`i32` → `i32`, Wasm `i32.ctz`).
    I32Ctz,
    /// Population count (`i32` → `i32`, Wasm `i32.popcnt`).
    I32Popcnt,
    /// Rotate left (`val, shift` → `i32`, Wasm `i32.rotl`).
    I32Rotl,
    /// Rotate right (`val, shift` → `i32`, Wasm `i32.rotr`).
    I32Rotr,
    /// Select (`val1, val2, cond: i32` → `val1` if `cond != 0` else `val2`, Wasm `select`).
    Select,
    I32TruncF32S,
    F32ConvertI32S,
    I64ExtendI32S,
    I64ExtendI32U,
    I32WrapI64,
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
    I64Eq,
    I64Ne,
    I64LtS,
    I64LtU,
    I64GtS,
    I64GtU,
    I64Shl,
    I64ShrS,
    I64ShrU,
    I32Load {
        offset: u32,
    },
    I32Store {
        offset: u32,
    },
    I32Load8U {
        offset: u32,
    },
    I32Store8 {
        offset: u32,
    },
    I64Load {
        offset: u32,
    },
    I64Store {
        offset: u32,
    },
    F32Load {
        offset: u32,
    },
    F32Store {
        offset: u32,
    },
    F64Load {
        offset: u32,
    },
    F64Store {
        offset: u32,
    },
    F32Add,
    F32Sub,
    F32Mul,
    F32Div,
    F32Neg,
    F32Abs,
    F32Sqrt,
    /// Float copy sign (`mag, sign` → `f32`, Wasm `f32.copysign`).
    F32Copysign,
    /// Float equal (`f32, f32` → `i32`, Wasm `f32.eq`).
    F32Eq,
    /// Float greater-than (`f32`,`f32` → `i32`, Wasm `f32.gt`).
    F32Gt,
    /// Float less-than (`f32`,`f32` → `i32`, Wasm `f32.lt`).
    F32Lt,
    /// Float less-or-equal (`f32`,`f32` → `i32`, Wasm `f32.le`).
    F32Le,
    /// Float greater-or-equal (`f32`,`f32` → `i32`, Wasm `f32.ge`).
    F32Ge,
    /// Reinterpret IEEE-754 `f32` bits as `i32` (`f32` → `i32`, Wasm `i32.reinterpret_f32`).
    I32ReinterpretF32,
    /// Reinterpret `i32` bit pattern as IEEE-754 `f32` (`i32` → `f32`, Wasm `f32.reinterpret_i32`).
    F32ReinterpretI32,
    F64Add,
    F64Sub,
    F64Mul,
    F64Div,
    F64Neg,
    F64Abs,
    F64Gt,
    F64Lt,
    /// Drop top stack value.
    Drop,
    LocalGet {
        index: u32,
    },
    LocalSet {
        index: u32,
    },
    /// Structured block (`block … end`). Stack depth before vs after body follows Wasm block typing.
    Block {
        #[serde(default, skip_serializing_if = "Option::is_none")]
        result: Option<ValType>,
        body: Vec<Instr>,
    },
    /// Structured loop (`loop … end`; branch target depth `0` jumps to loop start with label arity `0`).
    Loop {
        #[serde(default, skip_serializing_if = "Option::is_none")]
        result: Option<ValType>,
        body: Vec<Instr>,
    },
    /// Unconditional structured branch to enclosing label `depth`.
    Br {
        depth: u32,
    },
    /// Conditional structured branch (pops `i32` cond; jumps if `cond != 0`).
    BrIf {
        depth: u32,
    },
    /// Conditional (`if … else … end`). Pops `i32` condition (0 = else branch).
    IfElse {
        #[serde(default, skip_serializing_if = "Option::is_none")]
        result: Option<ValType>,
        then_body: Vec<Instr>,
        else_body: Vec<Instr>,
    },
    /// Invoke a typed host or external-module import (`imports[index]`).
    CallImport {
        index: u32,
    },
    /// Invoke an internal pure DAG helper function defined in `module.helpers[index]`.
    CallLocal {
        index: u32,
    },
    /// Unconditional return (must leave exactly `results.len()` values on the stack).
    ///
    /// Allowed only as the **last** instruction of the function body, never inside `block` /
    /// `if_else`.
    Return,
}

/// Typed function import resolved via Latent Dynamic Linking (`call_import`).
#[derive(Clone, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub struct ImportDecl {
    /// Host or Wasm capability module namespace (e.g. `"std.bits"`, `"custom"`).
    pub module: String,
    /// Imported symbol name inside `module` (e.g. `"popcnt"`).
    pub name: String,
    /// Static WebAssembly type contract enforced by `validate_module` & `vc-verify`.
    pub sig: FuncSig,
}

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct Func {
    pub sig: FuncSig,
    /// Locals declared after parameters (Wasm ordering).
    pub locals: Vec<ValType>,
    pub body: Vec<Instr>,
}

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct Module {
    /// Schema version for forwards-compatible tooling.
    pub program_ir_version: u32,
    /// Exported Wasm function name (single export).
    pub export_name: String,
    /// Optional typed capability/library imports bound by `vc-verify` / `vc-link`.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub imports: Vec<ImportDecl>,
    /// Optional bounded linear memory size in 64 KiB Wasm pages (`<= MAX_MEMORY_PAGES`).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub memory_pages: Option<u32>,
    /// Optional internal DAG helper functions (`helpers[i]` may only call helpers `< i`).
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub helpers: Vec<Func>,
    pub func: Func,
}

impl Module {
    pub fn parse_json_slice(bytes: &[u8]) -> serde_json::Result<Self> {
        serde_json::from_slice(bytes)
    }
}
