//! Pure-Rust equality saturation (`egg`) over the `i32` Program IR v2 subset.
//!
//! Used both to canonicalize training programs (shrinking syntactic redundancy in
//! the MLX latent manifold) and as a post-search superoptimization pass that removes
//! dead instructions and algebraically redundant operations.

use std::fmt;
use std::str::FromStr;

use anyhow::{anyhow, bail, ensure, Result};
use egg::{
    rewrite, Analysis, CostFunction, DidMerge, EGraph, Extractor, Id, Language, RecExpr, Rewrite,
    Runner, Symbol,
};
use vc_ir::tokens::{decode_tokens, encode_module, I32_CONST_TABLE};
use vc_ir::{validate_module, Func, Instr, Module, ValType, PROGRAM_IR_VERSION};

/// Local parameter reference (`local_get`) distinct from integer literals in `egg` patterns.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct LocalVar(pub u32);

impl fmt::Display for LocalVar {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "@p{}", self.0)
    }
}

impl FromStr for LocalVar {
    type Err = ();

    fn from_str(s: &str) -> Result<Self, Self::Err> {
        let rest = s.strip_prefix("@p").ok_or(())?;
        let idx = rest.parse::<u32>().map_err(|_| ())?;
        Ok(LocalVar(idx))
    }
}

/// Signed 64-bit literal (`<i64>L`) distinct from `i32` literals in `egg` patterns.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct I64Lit(pub i64);

impl fmt::Display for I64Lit {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "{}L", self.0)
    }
}

impl FromStr for I64Lit {
    type Err = ();

    fn from_str(s: &str) -> Result<Self, Self::Err> {
        let rest = s.strip_suffix('L').ok_or(())?;
        let val = rest.parse::<i64>().map_err(|_| ())?;
        Ok(I64Lit(val))
    }
}

/// Bit-exact IEEE-754 `f32` literal (`f32:<u32bits>`) for `egg`.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct F32BitsLit(pub u32);

impl fmt::Display for F32BitsLit {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "f32:{}", self.0)
    }
}

impl FromStr for F32BitsLit {
    type Err = ();

    fn from_str(s: &str) -> Result<Self, Self::Err> {
        let rest = s.strip_prefix("f32:").ok_or(())?;
        let bits = rest.parse::<u32>().map_err(|_| ())?;
        Ok(F32BitsLit(bits))
    }
}

/// Bit-exact IEEE-754 `f64` literal (`f64:<u64bits>`) for `egg`.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct F64BitsLit(pub u64);

impl fmt::Display for F64BitsLit {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "f64:{}", self.0)
    }
}

impl FromStr for F64BitsLit {
    type Err = ();

    fn from_str(s: &str) -> Result<Self, Self::Err> {
        let rest = s.strip_prefix("f64:").ok_or(())?;
        let bits = rest.parse::<u64>().map_err(|_| ())?;
        Ok(F64BitsLit(bits))
    }
}

egg::define_language! {
    /// Algebraic S-expression view of stack-based `i32`, `i64`, `f32`, and `f64` Program IR expressions.
    pub enum IrLang {
        "+" = Add([Id; 2]),
        "-" = Sub([Id; 2]),
        "*" = Mul([Id; 2]),
        "&" = And([Id; 2]),
        "|" = Or([Id; 2]),
        "^" = Xor([Id; 2]),
        "<<" = Shl([Id; 2]),
        ">>" = ShrS([Id; 2]),
        ">>u" = ShrU([Id; 2]),
        "%u" = RemU([Id; 2]),
        "==" = Eq([Id; 2]),
        "eqz" = Eqz([Id; 1]),
        "<s" = LtS([Id; 2]),
        "<u" = LtU([Id; 2]),
        ">s" = GtS([Id; 2]),
        ">u" = GtU([Id; 2]),
        // 64-bit integer operations
        "+64" = Add64([Id; 2]),
        "-64" = Sub64([Id; 2]),
        "*64" = Mul64([Id; 2]),
        "&64" = And64([Id; 2]),
        "|64" = Or64([Id; 2]),
        "^64" = Xor64([Id; 2]),
        "==64" = Eq64([Id; 2]),
        "<s64" = LtS64([Id; 2]),
        "<u64" = LtU64([Id; 2]),
        ">s64" = GtS64([Id; 2]),
        ">u64" = GtU64([Id; 2]),
        "<<64" = Shl64([Id; 2]),
        ">>s64" = ShrS64([Id; 2]),
        ">>u64" = ShrU64([Id; 2]),
        "ext32s" = ExtendI32S([Id; 1]),
        "wrap64" = WrapI64([Id; 1]),
        // 32-bit float operations
        "+f" = FAdd([Id; 2]),
        "-f" = FSub([Id; 2]),
        "*f" = FMul([Id; 2]),
        "/f" = FDiv([Id; 2]),
        "negf32" = FNeg([Id; 1]),
        "absf32" = FAbs([Id; 1]),
        "copysignf32" = FCopysign([Id; 2]),
        "=f" = FEq([Id; 2]),
        "i32_from_f32_bits" = I32FromBitsF32([Id; 1]),
        "f32_from_i32_bits" = F32FromBitsI32([Id; 1]),
        ">f" = FGt([Id; 2]),
        "<f32" = FLt([Id; 2]),
        "i2f" = F32FromI32([Id; 1]),
        "f2i" = I32FromF32([Id; 1]),
        // 64-bit float operations
        "+f64" = F64Add([Id; 2]),
        "-f64" = F64Sub([Id; 2]),
        "*f64" = F64Mul([Id; 2]),
        "/f64" = F64Div([Id; 2]),
        "negf64" = F64Neg([Id; 1]),
        "absf64" = F64Abs([Id; 1]),
        ">f64" = F64Gt([Id; 2]),
        "<f64" = F64Lt([Id; 2]),
        // Argument order matches Wasm stack order: [val_true, val_false, cond].
        "select" = Select([Id; 3]),
        Num(i32),
        Num64(I64Lit),
        NumF32(F32BitsLit),
        NumF64(F64BitsLit),
        Var(LocalVar),
        Call(Symbol, Vec<Id>),
    }
}

fn import_symbol(idx: u32) -> Symbol {
    Symbol::from(format!("@imp{idx}"))
}

fn parse_import_symbol(sym: Symbol) -> Option<u32> {
    sym.as_str().strip_prefix("@imp")?.parse::<u32>().ok()
}

/// Exact scalar constant value used by e-class constant folding.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord)]
pub enum ConstVal {
    I32(i32),
    I64(i64),
    F32Bits(u32),
    F64Bits(u64),
}

/// Exact two's-complement `i32` / `i64` / `f32` constant folding e-class analysis.
#[derive(Default, Clone)]
pub struct IrConstFold;

impl Analysis<IrLang> for IrConstFold {
    type Data = Option<ConstVal>;

    fn merge(&mut self, to: &mut Self::Data, from: Self::Data) -> DidMerge {
        egg::merge_max(to, from)
    }

    fn make(egraph: &mut EGraph<IrLang, Self>, enode: &IrLang) -> Self::Data {
        let c32 = |id: &Id| match egraph[*id].data? {
            ConstVal::I32(v) => Some(v),
            _ => None,
        };
        let c64 = |id: &Id| match egraph[*id].data? {
            ConstVal::I64(v) => Some(v),
            _ => None,
        };
        let cf32 = |id: &Id| match egraph[*id].data? {
            ConstVal::F32Bits(b) => Some(f32::from_bits(b)),
            _ => None,
        };
        let cf64 = |id: &Id| match egraph[*id].data? {
            ConstVal::F64Bits(b) => Some(f64::from_bits(b)),
            _ => None,
        };
        match enode {
            IrLang::Num(v) => Some(ConstVal::I32(*v)),
            IrLang::Num64(I64Lit(v)) => Some(ConstVal::I64(*v)),
            IrLang::NumF32(F32BitsLit(b)) => Some(ConstVal::F32Bits(*b)),
            IrLang::NumF64(F64BitsLit(b)) => Some(ConstVal::F64Bits(*b)),
            IrLang::Var(_) | IrLang::Call(_, _) => None,
            IrLang::Add([a, b]) => Some(ConstVal::I32(c32(a)?.wrapping_add(c32(b)?))),
            IrLang::Sub([a, b]) => Some(ConstVal::I32(c32(a)?.wrapping_sub(c32(b)?))),
            IrLang::Mul([a, b]) => Some(ConstVal::I32(c32(a)?.wrapping_mul(c32(b)?))),
            IrLang::And([a, b]) => Some(ConstVal::I32(c32(a)? & c32(b)?)),
            IrLang::Or([a, b]) => Some(ConstVal::I32(c32(a)? | c32(b)?)),
            IrLang::Xor([a, b]) => Some(ConstVal::I32(c32(a)? ^ c32(b)?)),
            IrLang::Shl([a, b]) => Some(ConstVal::I32(c32(a)?.wrapping_shl(c32(b)? as u32))),
            IrLang::ShrS([a, b]) => Some(ConstVal::I32(c32(a)?.wrapping_shr(c32(b)? as u32))),
            IrLang::ShrU([a, b]) => Some(ConstVal::I32(
                (c32(a)? as u32).wrapping_shr(c32(b)? as u32) as i32,
            )),
            IrLang::RemU([a, b]) => {
                let av = c32(a)?;
                let bv = c32(b)?;
                (bv != 0).then(|| ConstVal::I32(((av as u32) % (bv as u32)) as i32))
            }
            IrLang::Eq([a, b]) => Some(ConstVal::I32(i32::from(c32(a)? == c32(b)?))),
            IrLang::Eqz([a]) => Some(ConstVal::I32(i32::from(c32(a)? == 0))),
            IrLang::LtS([a, b]) => Some(ConstVal::I32(i32::from(c32(a)? < c32(b)?))),
            IrLang::LtU([a, b]) => Some(ConstVal::I32(i32::from(
                (c32(a)? as u32) < (c32(b)? as u32),
            ))),
            IrLang::GtS([a, b]) => Some(ConstVal::I32(i32::from(c32(a)? > c32(b)?))),
            IrLang::GtU([a, b]) => Some(ConstVal::I32(i32::from(
                (c32(a)? as u32) > (c32(b)? as u32),
            ))),
            IrLang::Add64([a, b]) => Some(ConstVal::I64(c64(a)?.wrapping_add(c64(b)?))),
            IrLang::Sub64([a, b]) => Some(ConstVal::I64(c64(a)?.wrapping_sub(c64(b)?))),
            IrLang::Mul64([a, b]) => Some(ConstVal::I64(c64(a)?.wrapping_mul(c64(b)?))),
            IrLang::And64([a, b]) => Some(ConstVal::I64(c64(a)? & c64(b)?)),
            IrLang::Or64([a, b]) => Some(ConstVal::I64(c64(a)? | c64(b)?)),
            IrLang::Xor64([a, b]) => Some(ConstVal::I64(c64(a)? ^ c64(b)?)),
            IrLang::Eq64([a, b]) => Some(ConstVal::I32(i32::from(c64(a)? == c64(b)?))),
            IrLang::LtS64([a, b]) => Some(ConstVal::I32(i32::from(c64(a)? < c64(b)?))),
            IrLang::LtU64([a, b]) => Some(ConstVal::I32(i32::from(
                (c64(a)? as u64) < (c64(b)? as u64),
            ))),
            IrLang::GtS64([a, b]) => Some(ConstVal::I32(i32::from(c64(a)? > c64(b)?))),
            IrLang::GtU64([a, b]) => Some(ConstVal::I32(i32::from(
                (c64(a)? as u64) > (c64(b)? as u64),
            ))),
            IrLang::Shl64([a, b]) => Some(ConstVal::I64(c64(a)?.wrapping_shl(c64(b)? as u32))),
            IrLang::ShrS64([a, b]) => Some(ConstVal::I64(c64(a)?.wrapping_shr(c64(b)? as u32))),
            IrLang::ShrU64([a, b]) => Some(ConstVal::I64(
                (c64(a)? as u64).wrapping_shr(c64(b)? as u32) as i64,
            )),
            IrLang::ExtendI32S([a]) => Some(ConstVal::I64(i64::from(c32(a)?))),
            IrLang::WrapI64([a]) => Some(ConstVal::I32(c64(a)? as i32)),
            IrLang::FAdd([a, b]) => {
                let res = cf32(a)? + cf32(b)?;
                (!res.is_nan()).then(|| ConstVal::F32Bits(res.to_bits()))
            }
            IrLang::FSub([a, b]) => {
                let res = cf32(a)? - cf32(b)?;
                (!res.is_nan()).then(|| ConstVal::F32Bits(res.to_bits()))
            }
            IrLang::FMul([a, b]) => {
                let res = cf32(a)? * cf32(b)?;
                (!res.is_nan()).then(|| ConstVal::F32Bits(res.to_bits()))
            }
            IrLang::FDiv([a, b]) => {
                let res = cf32(a)? / cf32(b)?;
                (!res.is_nan()).then(|| ConstVal::F32Bits(res.to_bits()))
            }
            IrLang::FNeg([a]) => {
                let res = -cf32(a)?;
                (!res.is_nan()).then(|| ConstVal::F32Bits(res.to_bits()))
            }
            IrLang::FAbs([a]) => {
                let res = cf32(a)?.abs();
                res.is_finite().then(|| ConstVal::F32Bits(res.to_bits()))
            }
            IrLang::FCopysign([a, b]) => {
                let res = cf32(a)?.copysign(cf32(b)?);
                res.is_finite().then(|| ConstVal::F32Bits(res.to_bits()))
            }
            #[allow(clippy::float_cmp)]
            IrLang::FEq([a, b]) => Some(ConstVal::I32(i32::from(cf32(a)? == cf32(b)?))),
            IrLang::I32FromBitsF32([a]) => Some(ConstVal::I32(cf32(a)?.to_bits() as i32)),
            IrLang::F32FromBitsI32([a]) => {
                let res = f32::from_bits(c32(a)? as u32);
                res.is_finite().then(|| ConstVal::F32Bits(res.to_bits()))
            }
            IrLang::FGt([a, b]) => Some(ConstVal::I32(i32::from(cf32(a)? > cf32(b)?))),
            IrLang::FLt([a, b]) => Some(ConstVal::I32(i32::from(cf32(a)? < cf32(b)?))),
            IrLang::F32FromI32([a]) => Some(ConstVal::F32Bits((c32(a)? as f32).to_bits())),
            IrLang::I32FromF32([a]) => {
                let x = cf32(a)?;
                (x.is_finite() && (-2_147_483_648.0..2_147_483_648.0).contains(&x))
                    .then_some(ConstVal::I32(x as i32))
            }
            IrLang::F64Add([a, b]) => {
                let res = cf64(a)? + cf64(b)?;
                (!res.is_nan()).then(|| ConstVal::F64Bits(res.to_bits()))
            }
            IrLang::F64Sub([a, b]) => {
                let res = cf64(a)? - cf64(b)?;
                (!res.is_nan()).then(|| ConstVal::F64Bits(res.to_bits()))
            }
            IrLang::F64Mul([a, b]) => {
                let res = cf64(a)? * cf64(b)?;
                (!res.is_nan()).then(|| ConstVal::F64Bits(res.to_bits()))
            }
            IrLang::F64Div([a, b]) => {
                let res = cf64(a)? / cf64(b)?;
                (!res.is_nan()).then(|| ConstVal::F64Bits(res.to_bits()))
            }
            IrLang::F64Neg([a]) => {
                let res = -cf64(a)?;
                (!res.is_nan()).then(|| ConstVal::F64Bits(res.to_bits()))
            }
            IrLang::F64Abs([a]) => {
                let res = cf64(a)?.abs();
                (!res.is_nan()).then(|| ConstVal::F64Bits(res.to_bits()))
            }
            IrLang::F64Gt([a, b]) => Some(ConstVal::I32(i32::from(cf64(a)? > cf64(b)?))),
            IrLang::F64Lt([a, b]) => Some(ConstVal::I32(i32::from(cf64(a)? < cf64(b)?))),
            IrLang::Select([v1, v2, cond]) => {
                let cond_v = c32(cond)?;
                if cond_v != 0 {
                    egraph[*v1].data
                } else {
                    egraph[*v2].data
                }
            }
        }
    }

    fn modify(egraph: &mut EGraph<IrLang, Self>, id: Id) {
        if let Some(val) = egraph[id].data {
            let added = match val {
                ConstVal::I32(v) => egraph.add(IrLang::Num(v)),
                ConstVal::I64(v) => egraph.add(IrLang::Num64(I64Lit(v))),
                ConstVal::F32Bits(b) => egraph.add(IrLang::NumF32(F32BitsLit(b))),
                ConstVal::F64Bits(b) => egraph.add(IrLang::NumF64(F64BitsLit(b))),
            };
            egraph.union(id, added);
        }
    }
}

/// AST cost counting every instruction node uniformly (1 per node).
#[derive(Clone, Copy, Debug, Default)]
pub struct IrAstCost;

impl CostFunction<IrLang> for IrAstCost {
    type Cost = usize;

    fn cost<C>(&mut self, enode: &IrLang, mut costs: C) -> Self::Cost
    where
        C: FnMut(Id) -> Self::Cost,
    {
        enode.fold(1usize, |sum, id| sum.saturating_add(costs(id)))
    }
}

/// Cost function preferring shortest AST while penalizing constants outside `I32_CONST_TABLE`.
#[derive(Clone, Copy, Debug, Default)]
pub struct TokenVocabCost;

impl CostFunction<IrLang> for TokenVocabCost {
    type Cost = usize;

    fn cost<C>(&mut self, enode: &IrLang, mut costs: C) -> Self::Cost
    where
        C: FnMut(Id) -> Self::Cost,
    {
        let base = match enode {
            IrLang::Num(v) if !I32_CONST_TABLE.contains(v) => 10_000usize,
            _ => 1usize,
        };
        enode.fold(base, |sum, id| sum.saturating_add(costs(id)))
    }
}

pub fn cached_ir_rewrite_rules() -> &'static [Rewrite<IrLang, IrConstFold>] {
    static RULES: std::sync::OnceLock<Vec<Rewrite<IrLang, IrConstFold>>> =
        std::sync::OnceLock::new();
    RULES.get_or_init(build_ir_rewrite_rules)
}

/// Sound 32-bit wrapping arithmetic, bitwise, and `select` rewrite rules for Wasm `i32`.
pub fn ir_rewrite_rules() -> Vec<Rewrite<IrLang, IrConstFold>> {
    cached_ir_rewrite_rules().to_vec()
}

fn build_ir_rewrite_rules() -> Vec<Rewrite<IrLang, IrConstFold>> {
    let mut rules = vec![
        // Commutativity
        rewrite!("add-comm"; "(+ ?a ?b)" => "(+ ?b ?a)"),
        rewrite!("mul-comm"; "(* ?a ?b)" => "(* ?b ?a)"),
        rewrite!("and-comm"; "(& ?a ?b)" => "(& ?b ?a)"),
        rewrite!("or-comm"; "(| ?a ?b)" => "(| ?b ?a)"),
        rewrite!("xor-comm"; "(^ ?a ?b)" => "(^ ?b ?a)"),
        rewrite!("eq-comm"; "(== ?a ?b)" => "(== ?b ?a)"),
        // Associativity
        rewrite!("add-assoc"; "(+ (+ ?a ?b) ?c)" => "(+ ?a (+ ?b ?c))"),
        rewrite!("mul-assoc"; "(* (* ?a ?b) ?c)" => "(* ?a (* ?b ?c))"),
        rewrite!("and-assoc"; "(& (& ?a ?b) ?c)" => "(& ?a (& ?b ?c))"),
        rewrite!("or-assoc"; "(| (| ?a ?b) ?c)" => "(| ?a (| ?b ?c))"),
        rewrite!("xor-assoc"; "(^ (^ ?a ?b) ?c)" => "(^ ?a (^ ?b ?c))"),
        // Additive & subtractive ring identities (mod 2^32)
        rewrite!("add-zero"; "(+ ?a 0)" => "?a"),
        rewrite!("sub-zero"; "(- ?a 0)" => "?a"),
        rewrite!("sub-self"; "(- ?a ?a)" => "0"),
        rewrite!("double-neg"; "(- 0 (- 0 ?a))" => "?a"),
        rewrite!("add-sub-cancel"; "(+ (- ?a ?b) ?b)" => "?a"),
        rewrite!("sub-add-cancel"; "(- (+ ?a ?b) ?b)" => "?a"),
        rewrite!("sub-add-left"; "(- (+ ?a ?b) ?a)" => "?b"),
        rewrite!("sub-neg"; "(- ?a (- 0 ?b))" => "(+ ?a ?b)"),
        rewrite!("add-neg"; "(+ ?a (- 0 ?b))" => "(- ?a ?b)"),
        rewrite!("add-inv-zero"; "(+ ?a (- 0 ?a))" => "0"),
        rewrite!("neg-sub-flip"; "(- 0 (- ?a ?b))" => "(- ?b ?a)"),
        // Multiplicative identities & strength reduction
        rewrite!("mul-zero"; "(* ?a 0)" => "0"),
        rewrite!("mul-one"; "(* ?a 1)" => "?a"),
        rewrite!("mul-neg-one"; "(* ?a -1)" => "(- 0 ?a)"),
        rewrite!("mul-4-shl"; "(* ?a 4)" => "(<< ?a 2)"),
        rewrite!("mul-8-shl"; "(* ?a 8)" => "(<< ?a 3)"),
        rewrite!("mul-16-shl"; "(* ?a 16)" => "(<< ?a 4)"),
        // Bitwise identities & absorption
        rewrite!("and-zero"; "(& ?a 0)" => "0"),
        rewrite!("and-ones"; "(& ?a -1)" => "?a"),
        rewrite!("and-self"; "(& ?a ?a)" => "?a"),
        rewrite!("or-zero"; "(| ?a 0)" => "?a"),
        rewrite!("or-ones"; "(| ?a -1)" => "-1"),
        rewrite!("or-self"; "(| ?a ?a)" => "?a"),
        rewrite!("xor-zero"; "(^ ?a 0)" => "?a"),
        rewrite!("xor-self"; "(^ ?a ?a)" => "0"),
        rewrite!("xor-cancel"; "(^ (^ ?a ?b) ?b)" => "?a"),
        rewrite!("and-or-absorb"; "(& ?a (| ?a ?b))" => "?a"),
        rewrite!("or-and-absorb"; "(| ?a (& ?a ?b))" => "?a"),
        rewrite!("and-compl-zero"; "(& ?a (^ ?a -1))" => "0"),
        rewrite!("or-compl-ones"; "(| ?a (^ ?a -1))" => "-1"),
        rewrite!("xor-compl-ones"; "(^ ?a (^ ?a -1))" => "-1"),
        rewrite!("or-and-compl"; "(| ?a (& (^ ?a -1) ?b))" => "(| ?a ?b)"),
        rewrite!("and-or-compl"; "(& ?a (| (^ ?a -1) ?b))" => "(& ?a ?b)"),
        // Hacker's Delight Ch. 2 sound 32-bit wrapping identities
        rewrite!("hd-half-adder"; "(+ (^ ?a ?b) (<< (& ?a ?b) 1))" => "(+ ?a ?b)"),
        rewrite!("hd-or-and-add"; "(+ (| ?a ?b) (& ?a ?b))" => "(+ ?a ?b)"),
        rewrite!("hd-or-and-sub"; "(- (| ?a ?b) (& ?a ?b))" => "(^ ?a ?b)"),
        rewrite!("hd-or-and-xor"; "(^ (| ?a ?b) (& ?a ?b))" => "(^ ?a ?b)"),
        rewrite!("hd-mask-part-add"; "(+ (& ?a ?b) (& ?a (^ ?b -1)))" => "?a"),
        rewrite!("hd-mask-part-or"; "(| (& ?a ?b) (& ?a (^ ?b -1)))" => "?a"),
        rewrite!("hd-twos-compl-not"; "(+ (^ ?a -1) 1)" => "(- 0 ?a)"),
        rewrite!("hd-neg-one-sub"; "(- -1 ?a)" => "(^ ?a -1)"),
        rewrite!("hd-not-twos-compl"; "(^ (- 0 ?a) -1)" => "(- ?a 1)"),
        rewrite!("hd-add-not-sub"; "(+ ?a (+ (^ ?b -1) 1))" => "(- ?a ?b)"),
        // Shifts (Wasm masks shift counts by 31)
        rewrite!("shl-zero"; "(<< ?a 0)" => "?a"),
        rewrite!("shr-zero"; "(>> ?a 0)" => "?a"),
        rewrite!("zero-shl"; "(<< 0 ?a)" => "0"),
        rewrite!("zero-shr"; "(>> 0 ?a)" => "0"),
        rewrite!("ones-shr"; "(>> -1 ?a)" => "-1"),
        // Comparisons & branchless select
        rewrite!("eq-self"; "(== ?a ?a)" => "1"),
        rewrite!("lt-self"; "(<s ?a ?a)" => "0"),
        rewrite!("gt-self"; "(>s ?a ?a)" => "0"),
        rewrite!("eqz-triple"; "(eqz (eqz (eqz ?a)))" => "(eqz ?a)"),
        rewrite!("eqz-dbl-eq"; "(eqz (eqz (== ?a ?b)))" => "(== ?a ?b)"),
        rewrite!("eqz-dbl-lt"; "(eqz (eqz (<s ?a ?b)))" => "(<s ?a ?b)"),
        rewrite!("eqz-dbl-gt"; "(eqz (eqz (>s ?a ?b)))" => "(>s ?a ?b)"),
        rewrite!("select-same"; "(select ?a ?a ?c)" => "?a"),
        rewrite!("select-zero"; "(select ?a ?b 0)" => "?b"),
        rewrite!("select-one"; "(select ?a ?b 1)" => "?a"),
        rewrite!("select-eqz"; "(select ?a ?b (eqz ?c))" => "(select ?b ?a ?c)"),
        // 64-bit wrapping arithmetic, bitwise & Hacker's Delight identities
        rewrite!("add64-comm"; "(+64 ?a ?b)" => "(+64 ?b ?a)"),
        rewrite!("mul64-comm"; "(*64 ?a ?b)" => "(*64 ?b ?a)"),
        rewrite!("and64-comm"; "(&64 ?a ?b)" => "(&64 ?b ?a)"),
        rewrite!("or64-comm"; "(|64 ?a ?b)" => "(|64 ?b ?a)"),
        rewrite!("xor64-comm"; "(^64 ?a ?b)" => "(^64 ?b ?a)"),
        rewrite!("eq64-comm"; "(==64 ?a ?b)" => "(==64 ?b ?a)"),
        rewrite!("add64-zero"; "(+64 ?a 0L)" => "?a"),
        rewrite!("sub64-zero"; "(-64 ?a 0L)" => "?a"),
        rewrite!("sub64-self"; "(-64 ?a ?a)" => "0L"),
        rewrite!("dbl-neg64"; "(-64 0L (-64 0L ?a))" => "?a"),
        rewrite!("add64-sub-cancel"; "(+64 (-64 ?a ?b) ?b)" => "?a"),
        rewrite!("sub64-add-cancel"; "(-64 (+64 ?a ?b) ?b)" => "?a"),
        rewrite!("mul64-zero"; "(*64 ?a 0L)" => "0L"),
        rewrite!("mul64-one"; "(*64 ?a 1L)" => "?a"),
        rewrite!("mul64-neg1"; "(*64 ?a -1L)" => "(-64 0L ?a)"),
        rewrite!("and64-zero"; "(&64 ?a 0L)" => "0L"),
        rewrite!("and64-ones"; "(&64 ?a -1L)" => "?a"),
        rewrite!("and64-self"; "(&64 ?a ?a)" => "?a"),
        rewrite!("or64-zero"; "(|64 ?a 0L)" => "?a"),
        rewrite!("or64-ones"; "(|64 ?a -1L)" => "-1L"),
        rewrite!("or64-self"; "(|64 ?a ?a)" => "?a"),
        rewrite!("xor64-zero"; "(^64 ?a 0L)" => "?a"),
        rewrite!("xor64-self"; "(^64 ?a ?a)" => "0L"),
        rewrite!("xor64-cancel"; "(^64 (^64 ?a ?b) ?b)" => "?a"),
        rewrite!("and64-or-absorb"; "(&64 ?a (|64 ?a ?b))" => "?a"),
        rewrite!("or64-and-absorb"; "(|64 ?a (&64 ?a ?b))" => "?a"),
        rewrite!("hd64-or-and-add"; "(+64 (|64 ?a ?b) (&64 ?a ?b))" => "(+64 ?a ?b)"),
        rewrite!("hd64-or-and-sub"; "(-64 (|64 ?a ?b) (&64 ?a ?b))" => "(^64 ?a ?b)"),
        rewrite!("hd64-mask-part-add"; "(+64 (&64 ?a ?b) (&64 ?a (^64 ?b -1L)))" => "?a"),
        rewrite!("hd64-mask-part-or"; "(|64 (&64 ?a ?b) (&64 ?a (^64 ?b -1L)))" => "?a"),
        rewrite!("hd64-twos-compl-not"; "(+64 (^64 ?a -1L) 1L)" => "(-64 0L ?a)"),
        rewrite!("wrap64-ext32s"; "(wrap64 (ext32s ?a))" => "?a"),
        rewrite!("eq64-self"; "(==64 ?a ?a)" => "1"),
        rewrite!("lt64-self"; "(<s64 ?a ?a)" => "0"),
        rewrite!("shru-zero"; "(>>u ?a 0)" => "?a"),
        rewrite!("zero-shru"; "(>>u 0 ?a)" => "0"),
        rewrite!("ltu-self"; "(<u ?a ?a)" => "0"),
        rewrite!("gtu-self"; "(>u ?a ?a)" => "0"),
        rewrite!("eqz-dbl-ltu"; "(eqz (eqz (<u ?a ?b)))" => "(<u ?a ?b)"),
        rewrite!("eqz-dbl-gtu"; "(eqz (eqz (>u ?a ?b)))" => "(>u ?a ?b)"),
        rewrite!("shl64-zero"; "(<<64 ?a 0L)" => "?a"),
        rewrite!("shrs64-zero"; "(>>s64 ?a 0L)" => "?a"),
        rewrite!("shru64-zero"; "(>>u64 ?a 0L)" => "?a"),
        rewrite!("zero-shl64"; "(<<64 0L ?a)" => "0L"),
        rewrite!("zero-shrs64"; "(>>s64 0L ?a)" => "0L"),
        rewrite!("zero-shru64"; "(>>u64 0L ?a)" => "0L"),
        rewrite!("fneg-fneg"; "(negf32 (negf32 ?a))" => "?a"),
        rewrite!("fabs-fabs"; "(absf32 (absf32 ?a))" => "(absf32 ?a)"),
        rewrite!("fabs-fneg"; "(absf32 (negf32 ?a))" => "(absf32 ?a)"),
        // Wasm shift instructions implicitly mask shift amounts (& 31 for i32, & 63 for i64)
        rewrite!("wasm-shl-mask31"; "(<< ?a (& ?b 31))" => "(<< ?a ?b)"),
        rewrite!("wasm-shrs-mask31"; "(>> ?a (& ?b 31))" => "(>> ?a ?b)"),
        rewrite!("wasm-shru-mask31"; "(>>u ?a (& ?b 31))" => "(>>u ?a ?b)"),
        rewrite!("wasm-shl64-mask63"; "(<<64 ?a (&64 ?b 63L))" => "(<<64 ?a ?b)"),
        rewrite!("wasm-shrs64-mask63"; "(>>s64 ?a (&64 ?b 63L))" => "(>>s64 ?a ?b)"),
        rewrite!("wasm-shru64-mask63"; "(>>u64 ?a (&64 ?b 63L))" => "(>>u64 ?a ?b)"),
        // Mask idempotence & branchless mask-blend collapsing
        rewrite!("and-mask-idem"; "(& (& ?a ?m) ?m)" => "(& ?a ?m)"),
        rewrite!("or-mask-idem"; "(| (| ?a ?m) ?m)" => "(| ?a ?m)"),
        rewrite!("xor-and-distrib-r"; "(^ (& ?a ?m) (& ?b ?m))" => "(& (^ ?a ?b) ?m)"),
        rewrite!("or-and-distrib-r"; "(| (& ?a ?m) (& ?b ?m))" => "(& (| ?a ?b) ?m)"),
        rewrite!("and-dup-left"; "(& ?a (& ?a ?b))" => "(& ?a ?b)"),
        rewrite!("or-dup-left"; "(| ?a (| ?a ?b))" => "(| ?a ?b)"),
        rewrite!("blend-select-not"; "(| (& ?a (select -1 0 ?c)) (& ?b (^ (select -1 0 ?c) -1)))" => "(select ?a ?b ?c)"),
        rewrite!("blend-select-dual"; "(| (& ?a (select -1 0 ?c)) (& ?b (select 0 -1 ?c)))" => "(select ?a ?b ?c)"),
        // IEEE-754 f32 sound soft-clip rewrite (+1.0 absorbs -0.0 vs +0.0 sign bit)
        rewrite!("fadd32-softclip-abs-l"; "(+f (select (negf32 ?x) ?x (<f32 ?x f32:0)) f32:1065353216)" => "(+f (absf32 ?x) f32:1065353216)"),
        rewrite!("fadd32-softclip-abs-r"; "(+f f32:1065353216 (select (negf32 ?x) ?x (<f32 ?x f32:0)))" => "(+f f32:1065353216 (absf32 ?x))"),
        // IEEE-754 f64 identities & soft-clip rewrite (+1.0 absorbs -0.0 vs +0.0 sign bit)
        rewrite!("f64neg-f64neg"; "(negf64 (negf64 ?a))" => "?a"),
        rewrite!("f64abs-f64abs"; "(absf64 (absf64 ?a))" => "(absf64 ?a)"),
        rewrite!("f64abs-f64neg"; "(absf64 (negf64 ?a))" => "(absf64 ?a)"),
        rewrite!("fadd64-softclip-abs-l"; "(+f64 (select (negf64 ?x) ?x (<f64 ?x f64:0)) f64:4607182418800017408)" => "(+f64 (absf64 ?x) f64:4607182418800017408)"),
        rewrite!("fadd64-softclip-abs-r"; "(+f64 f64:4607182418800017408 (select (negf64 ?x) ?x (<f64 ?x f64:0)))" => "(+f64 f64:4607182418800017408 (absf64 ?x))"),
        rewrite!("ltu64-self"; "(<u64 ?a ?a)" => "0"),
        rewrite!("gtu64-self"; "(>u64 ?a ?a)" => "0"),
        rewrite!("gt64-self"; "(>s64 ?a ?a)" => "0"),
    ];
    rules.extend(rewrite!("mul-2-add"; "(* ?a 2)" <=> "(+ ?a ?a)"));
    rules.extend(rewrite!("eq-zero-eqz"; "(== ?a 0)" <=> "(eqz ?a)"));
    rules.extend(rewrite!("lt-gt-flip"; "(<s ?a ?b)" <=> "(>s ?b ?a)"));
    rules.extend(rewrite!("ltu-gtu-flip"; "(<u ?a ?b)" <=> "(>u ?b ?a)"));
    rules.extend(rewrite!("lt64-gt64-flip"; "(<s64 ?a ?b)" <=> "(>s64 ?b ?a)"));
    rules.extend(rewrite!("ltu64-gtu64-flip"; "(<u64 ?a ?b)" <=> "(>u64 ?b ?a)"));
    rules
}

/// Configuration for [`canonicalize_module`].
#[derive(Clone, Copy, Debug)]
pub struct EGraphConfig {
    pub node_limit: usize,
    pub iter_limit: usize,
    /// When `true`, only selects constants in [`I32_CONST_TABLE`] (for discrete token codecs).
    pub token_vocab_only: bool,
}

impl Default for EGraphConfig {
    fn default() -> Self {
        Self {
            node_limit: 4_000,
            iter_limit: 12,
            token_vocab_only: false,
        }
    }
}

/// Summary returned by [`canonicalize_module`].
#[derive(Clone, Debug, PartialEq)]
pub struct CanonicalizeReport {
    pub module: Module,
    pub orig_instrs: usize,
    pub opt_instrs: usize,
    pub changed: bool,
}

/// Convert a validated scalar (`i32`/`i64`/`f32`, including DAG `CallLocal` helpers)
/// stack-expression [`Module`] into an `egg::RecExpr`.
pub fn module_to_recexpr(module: &Module) -> Result<RecExpr<IrLang>> {
    validate_module(module)?;
    for p in &module.func.sig.params {
        if !matches!(p, ValType::I32 | ValType::I64 | ValType::F32) {
            bail!("e-graph canonicalizer only supports i32/i64/f32 parameters");
        }
    }
    if module.func.sig.results.len() != 1
        || !matches!(
            module.func.sig.results[0],
            ValType::I32 | ValType::I64 | ValType::F32
        )
    {
        bail!("e-graph canonicalizer only supports a single i32/i64/f32 result");
    }
    if !module.func.locals.is_empty() {
        bail!("e-graph canonicalizer does not support declared locals");
    }
    for h in &module.helpers {
        if !h.locals.is_empty() {
            bail!("e-graph canonicalizer does not support declared locals in helpers");
        }
    }

    let mut expr = RecExpr::default();
    let param_ids: Vec<Id> = (0..module.func.sig.params.len() as u32)
        .map(|i| expr.add(IrLang::Var(LocalVar(i))))
        .collect();
    let root = lower_func_body(
        &module.func.body,
        &param_ids,
        &module.imports,
        &module.helpers,
        &mut expr,
    )?;
    Ok(prune_to_root(&expr, root))
}

fn lower_func_body(
    body: &[Instr],
    params: &[Id],
    imports: &[vc_ir::ImportDecl],
    helpers: &[Func],
    expr: &mut RecExpr<IrLang>,
) -> Result<Id> {
    let mut stack: Vec<Id> = Vec::new();
    let mut saw_return = false;

    for instr in body {
        match instr {
            Instr::I32Const { value } => {
                stack.push(expr.add(IrLang::Num(*value)));
            }
            Instr::I64Const { value } => {
                stack.push(expr.add(IrLang::Num64(I64Lit(*value))));
            }
            Instr::F32Const { value } => {
                stack.push(expr.add(IrLang::NumF32(F32BitsLit(value.to_bits()))));
            }
            Instr::F64Const { value } => {
                stack.push(expr.add(IrLang::NumF64(F64BitsLit(value.to_bits()))));
            }
            Instr::LocalGet { index } => {
                let id = *params
                    .get(*index as usize)
                    .ok_or_else(|| anyhow!("local_get index {index} out of bounds"))?;
                stack.push(id);
            }
            Instr::I32Add => push_bin(expr, &mut stack, IrLang::Add)?,
            Instr::I32Sub => push_bin(expr, &mut stack, IrLang::Sub)?,
            Instr::I32Mul => push_bin(expr, &mut stack, IrLang::Mul)?,
            Instr::I32And => push_bin(expr, &mut stack, IrLang::And)?,
            Instr::I32Or => push_bin(expr, &mut stack, IrLang::Or)?,
            Instr::I32Xor => push_bin(expr, &mut stack, IrLang::Xor)?,
            Instr::I32Shl => push_bin(expr, &mut stack, IrLang::Shl)?,
            Instr::I32ShrS => push_bin(expr, &mut stack, IrLang::ShrS)?,
            Instr::I32ShrU => push_bin(expr, &mut stack, IrLang::ShrU)?,
            Instr::I32RemU => push_bin(expr, &mut stack, IrLang::RemU)?,
            Instr::I32Eq => push_bin(expr, &mut stack, IrLang::Eq)?,
            Instr::I32LtS => push_bin(expr, &mut stack, IrLang::LtS)?,
            Instr::I32LtU => push_bin(expr, &mut stack, IrLang::LtU)?,
            Instr::I32GtS => push_bin(expr, &mut stack, IrLang::GtS)?,
            Instr::I32GtU => push_bin(expr, &mut stack, IrLang::GtU)?,
            Instr::I32Eqz => {
                let a = stack
                    .pop()
                    .ok_or_else(|| anyhow!("stack underflow at i32_eqz"))?;
                stack.push(expr.add(IrLang::Eqz([a])));
            }
            Instr::I64Add => push_bin(expr, &mut stack, IrLang::Add64)?,
            Instr::I64Sub => push_bin(expr, &mut stack, IrLang::Sub64)?,
            Instr::I64Mul => push_bin(expr, &mut stack, IrLang::Mul64)?,
            Instr::I64And => push_bin(expr, &mut stack, IrLang::And64)?,
            Instr::I64Or => push_bin(expr, &mut stack, IrLang::Or64)?,
            Instr::I64Xor => push_bin(expr, &mut stack, IrLang::Xor64)?,
            Instr::I64Eq => push_bin(expr, &mut stack, IrLang::Eq64)?,
            Instr::I64LtS => push_bin(expr, &mut stack, IrLang::LtS64)?,
            Instr::I64LtU => push_bin(expr, &mut stack, IrLang::LtU64)?,
            Instr::I64GtS => push_bin(expr, &mut stack, IrLang::GtS64)?,
            Instr::I64GtU => push_bin(expr, &mut stack, IrLang::GtU64)?,
            Instr::I64Shl => push_bin(expr, &mut stack, IrLang::Shl64)?,
            Instr::I64ShrS => push_bin(expr, &mut stack, IrLang::ShrS64)?,
            Instr::I64ShrU => push_bin(expr, &mut stack, IrLang::ShrU64)?,
            Instr::I64ExtendI32S => {
                let a = stack
                    .pop()
                    .ok_or_else(|| anyhow!("stack underflow at i64_extend_i32_s"))?;
                stack.push(expr.add(IrLang::ExtendI32S([a])));
            }
            Instr::I32WrapI64 => {
                let a = stack
                    .pop()
                    .ok_or_else(|| anyhow!("stack underflow at i32_wrap_i64"))?;
                stack.push(expr.add(IrLang::WrapI64([a])));
            }
            Instr::F32Add => push_bin(expr, &mut stack, IrLang::FAdd)?,
            Instr::F32Sub => push_bin(expr, &mut stack, IrLang::FSub)?,
            Instr::F32Mul => push_bin(expr, &mut stack, IrLang::FMul)?,
            Instr::F32Div => push_bin(expr, &mut stack, IrLang::FDiv)?,
            Instr::F32Neg => {
                let a = stack
                    .pop()
                    .ok_or_else(|| anyhow!("stack underflow at f32_neg"))?;
                stack.push(expr.add(IrLang::FNeg([a])));
            }
            Instr::F32Abs => {
                let a = stack
                    .pop()
                    .ok_or_else(|| anyhow!("stack underflow at f32_abs"))?;
                stack.push(expr.add(IrLang::FAbs([a])));
            }
            Instr::F32Copysign => push_bin(expr, &mut stack, IrLang::FCopysign)?,
            Instr::F32Eq => push_bin(expr, &mut stack, IrLang::FEq)?,
            Instr::I32ReinterpretF32 => {
                let a = stack
                    .pop()
                    .ok_or_else(|| anyhow!("stack underflow at i32_reinterpret_f32"))?;
                stack.push(expr.add(IrLang::I32FromBitsF32([a])));
            }
            Instr::F32ReinterpretI32 => {
                let a = stack
                    .pop()
                    .ok_or_else(|| anyhow!("stack underflow at f32_reinterpret_i32"))?;
                stack.push(expr.add(IrLang::F32FromBitsI32([a])));
            }
            Instr::F32Gt => push_bin(expr, &mut stack, IrLang::FGt)?,
            Instr::F32Lt => push_bin(expr, &mut stack, IrLang::FLt)?,
            Instr::F32ConvertI32S => {
                let a = stack
                    .pop()
                    .ok_or_else(|| anyhow!("stack underflow at f32_convert_i32_s"))?;
                stack.push(expr.add(IrLang::F32FromI32([a])));
            }
            Instr::I32TruncF32S => {
                let a = stack
                    .pop()
                    .ok_or_else(|| anyhow!("stack underflow at i32_trunc_f32_s"))?;
                stack.push(expr.add(IrLang::I32FromF32([a])));
            }
            Instr::F64Add => push_bin(expr, &mut stack, IrLang::F64Add)?,
            Instr::F64Sub => push_bin(expr, &mut stack, IrLang::F64Sub)?,
            Instr::F64Mul => push_bin(expr, &mut stack, IrLang::F64Mul)?,
            Instr::F64Div => push_bin(expr, &mut stack, IrLang::F64Div)?,
            Instr::F64Neg => {
                let a = stack
                    .pop()
                    .ok_or_else(|| anyhow!("stack underflow at f64_neg"))?;
                stack.push(expr.add(IrLang::F64Neg([a])));
            }
            Instr::F64Abs => {
                let a = stack
                    .pop()
                    .ok_or_else(|| anyhow!("stack underflow at f64_abs"))?;
                stack.push(expr.add(IrLang::F64Abs([a])));
            }
            Instr::F64Gt => push_bin(expr, &mut stack, IrLang::F64Gt)?,
            Instr::F64Lt => push_bin(expr, &mut stack, IrLang::F64Lt)?,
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
                stack.push(expr.add(IrLang::Select([v1, v2, cond])));
            }
            Instr::Drop => {
                stack
                    .pop()
                    .ok_or_else(|| anyhow!("stack underflow at drop"))?;
            }
            Instr::CallImport { index } => {
                let imp = imports
                    .get(*index as usize)
                    .ok_or_else(|| anyhow!("call_import index {index} out of bounds"))?;
                if !imp
                    .sig
                    .params
                    .iter()
                    .all(|t| matches!(t, ValType::I32 | ValType::I64))
                    || imp.sig.results.len() != 1
                {
                    bail!("e-graph canonicalizer only supports scalar import signatures");
                }
                let mut args = Vec::with_capacity(imp.sig.params.len());
                for _ in 0..imp.sig.params.len() {
                    args.push(
                        stack
                            .pop()
                            .ok_or_else(|| anyhow!("stack underflow at call_import"))?,
                    );
                }
                args.reverse();
                stack.push(expr.add(IrLang::Call(import_symbol(*index), args)));
            }
            Instr::CallLocal { index } => {
                let h = helpers
                    .get(*index as usize)
                    .ok_or_else(|| anyhow!("call_local index {index} out of bounds"))?;
                let mut h_args = Vec::with_capacity(h.sig.params.len());
                for _ in 0..h.sig.params.len() {
                    h_args.push(
                        stack
                            .pop()
                            .ok_or_else(|| anyhow!("stack underflow at call_local"))?,
                    );
                }
                h_args.reverse();
                // Inline helper DAG directly into the e-graph (helpers are strictly acyclic).
                let val_id =
                    lower_func_body(&h.body, &h_args, imports, &helpers[..*index as usize], expr)?;
                stack.push(val_id);
            }
            Instr::Return => {
                saw_return = true;
                break;
            }
            other => bail!("unsupported instruction for e-graph lowering: {other:?}"),
        }
    }

    ensure!(saw_return, "module body missing return");
    ensure!(
        stack.len() == 1,
        "expected stack depth 1 at return, got {}",
        stack.len()
    );
    Ok(stack[0])
}

fn push_bin(
    expr: &mut RecExpr<IrLang>,
    stack: &mut Vec<Id>,
    ctor: fn([Id; 2]) -> IrLang,
) -> Result<()> {
    let b = stack
        .pop()
        .ok_or_else(|| anyhow!("stack underflow popping rhs"))?;
    let a = stack
        .pop()
        .ok_or_else(|| anyhow!("stack underflow popping lhs"))?;
    stack.push(expr.add(ctor([a, b])));
    Ok(())
}

fn prune_to_root(expr: &RecExpr<IrLang>, root: Id) -> RecExpr<IrLang> {
    fn copy(src: &RecExpr<IrLang>, id: Id, dst: &mut RecExpr<IrLang>) -> Id {
        let mapped = src[id].clone().map_children(|c| copy(src, c, dst));
        dst.add(mapped)
    }
    let mut out = RecExpr::default();
    copy(expr, root, &mut out);
    out
}

/// Lower an extracted `egg::RecExpr<IrLang>` back into a validated [`Module`] body.
pub fn recexpr_to_body(expr: &RecExpr<IrLang>) -> Vec<Instr> {
    fn emit(expr: &RecExpr<IrLang>, id: Id, out: &mut Vec<Instr>) {
        match &expr[id] {
            IrLang::Num(v) => out.push(Instr::I32Const { value: *v }),
            IrLang::Num64(I64Lit(v)) => out.push(Instr::I64Const { value: *v }),
            IrLang::NumF32(F32BitsLit(b)) => out.push(Instr::F32Const {
                value: f32::from_bits(*b),
            }),
            IrLang::NumF64(F64BitsLit(b)) => out.push(Instr::F64Const {
                value: f64::from_bits(*b),
            }),
            IrLang::Var(LocalVar(index)) => out.push(Instr::LocalGet { index: *index }),
            IrLang::Add([a, b]) => {
                emit(expr, *a, out);
                emit(expr, *b, out);
                out.push(Instr::I32Add);
            }
            IrLang::Sub([a, b]) => {
                emit(expr, *a, out);
                emit(expr, *b, out);
                out.push(Instr::I32Sub);
            }
            IrLang::Mul([a, b]) => {
                emit(expr, *a, out);
                emit(expr, *b, out);
                out.push(Instr::I32Mul);
            }
            IrLang::And([a, b]) => {
                emit(expr, *a, out);
                emit(expr, *b, out);
                out.push(Instr::I32And);
            }
            IrLang::Or([a, b]) => {
                emit(expr, *a, out);
                emit(expr, *b, out);
                out.push(Instr::I32Or);
            }
            IrLang::Xor([a, b]) => {
                emit(expr, *a, out);
                emit(expr, *b, out);
                out.push(Instr::I32Xor);
            }
            IrLang::Shl([a, b]) => {
                emit(expr, *a, out);
                emit(expr, *b, out);
                out.push(Instr::I32Shl);
            }
            IrLang::ShrS([a, b]) => {
                emit(expr, *a, out);
                emit(expr, *b, out);
                out.push(Instr::I32ShrS);
            }
            IrLang::ShrU([a, b]) => {
                emit(expr, *a, out);
                emit(expr, *b, out);
                out.push(Instr::I32ShrU);
            }
            IrLang::RemU([a, b]) => {
                emit(expr, *a, out);
                emit(expr, *b, out);
                out.push(Instr::I32RemU);
            }
            IrLang::Eq([a, b]) => {
                emit(expr, *a, out);
                emit(expr, *b, out);
                out.push(Instr::I32Eq);
            }
            IrLang::Eqz([a]) => {
                emit(expr, *a, out);
                out.push(Instr::I32Eqz);
            }
            IrLang::LtS([a, b]) => {
                emit(expr, *a, out);
                emit(expr, *b, out);
                out.push(Instr::I32LtS);
            }
            IrLang::LtU([a, b]) => {
                emit(expr, *a, out);
                emit(expr, *b, out);
                out.push(Instr::I32LtU);
            }
            IrLang::GtS([a, b]) => {
                emit(expr, *a, out);
                emit(expr, *b, out);
                out.push(Instr::I32GtS);
            }
            IrLang::GtU([a, b]) => {
                emit(expr, *a, out);
                emit(expr, *b, out);
                out.push(Instr::I32GtU);
            }
            IrLang::Add64([a, b]) => {
                emit(expr, *a, out);
                emit(expr, *b, out);
                out.push(Instr::I64Add);
            }
            IrLang::Sub64([a, b]) => {
                emit(expr, *a, out);
                emit(expr, *b, out);
                out.push(Instr::I64Sub);
            }
            IrLang::Mul64([a, b]) => {
                emit(expr, *a, out);
                emit(expr, *b, out);
                out.push(Instr::I64Mul);
            }
            IrLang::And64([a, b]) => {
                emit(expr, *a, out);
                emit(expr, *b, out);
                out.push(Instr::I64And);
            }
            IrLang::Or64([a, b]) => {
                emit(expr, *a, out);
                emit(expr, *b, out);
                out.push(Instr::I64Or);
            }
            IrLang::Xor64([a, b]) => {
                emit(expr, *a, out);
                emit(expr, *b, out);
                out.push(Instr::I64Xor);
            }
            IrLang::Eq64([a, b]) => {
                emit(expr, *a, out);
                emit(expr, *b, out);
                out.push(Instr::I64Eq);
            }
            IrLang::LtS64([a, b]) => {
                emit(expr, *a, out);
                emit(expr, *b, out);
                out.push(Instr::I64LtS);
            }
            IrLang::LtU64([a, b]) => {
                emit(expr, *a, out);
                emit(expr, *b, out);
                out.push(Instr::I64LtU);
            }
            IrLang::GtS64([a, b]) => {
                emit(expr, *a, out);
                emit(expr, *b, out);
                out.push(Instr::I64GtS);
            }
            IrLang::GtU64([a, b]) => {
                emit(expr, *a, out);
                emit(expr, *b, out);
                out.push(Instr::I64GtU);
            }
            IrLang::Shl64([a, b]) => {
                emit(expr, *a, out);
                emit(expr, *b, out);
                out.push(Instr::I64Shl);
            }
            IrLang::ShrS64([a, b]) => {
                emit(expr, *a, out);
                emit(expr, *b, out);
                out.push(Instr::I64ShrS);
            }
            IrLang::ShrU64([a, b]) => {
                emit(expr, *a, out);
                emit(expr, *b, out);
                out.push(Instr::I64ShrU);
            }
            IrLang::ExtendI32S([a]) => {
                emit(expr, *a, out);
                out.push(Instr::I64ExtendI32S);
            }
            IrLang::WrapI64([a]) => {
                emit(expr, *a, out);
                out.push(Instr::I32WrapI64);
            }
            IrLang::FAdd([a, b]) => {
                emit(expr, *a, out);
                emit(expr, *b, out);
                out.push(Instr::F32Add);
            }
            IrLang::FSub([a, b]) => {
                emit(expr, *a, out);
                emit(expr, *b, out);
                out.push(Instr::F32Sub);
            }
            IrLang::FMul([a, b]) => {
                emit(expr, *a, out);
                emit(expr, *b, out);
                out.push(Instr::F32Mul);
            }
            IrLang::FDiv([a, b]) => {
                emit(expr, *a, out);
                emit(expr, *b, out);
                out.push(Instr::F32Div);
            }
            IrLang::FNeg([a]) => {
                emit(expr, *a, out);
                out.push(Instr::F32Neg);
            }
            IrLang::FAbs([a]) => {
                emit(expr, *a, out);
                out.push(Instr::F32Abs);
            }
            IrLang::FCopysign([a, b]) => {
                emit(expr, *a, out);
                emit(expr, *b, out);
                out.push(Instr::F32Copysign);
            }
            IrLang::FEq([a, b]) => {
                emit(expr, *a, out);
                emit(expr, *b, out);
                out.push(Instr::F32Eq);
            }
            IrLang::I32FromBitsF32([a]) => {
                emit(expr, *a, out);
                out.push(Instr::I32ReinterpretF32);
            }
            IrLang::F32FromBitsI32([a]) => {
                emit(expr, *a, out);
                out.push(Instr::F32ReinterpretI32);
            }
            IrLang::FGt([a, b]) => {
                emit(expr, *a, out);
                emit(expr, *b, out);
                out.push(Instr::F32Gt);
            }
            IrLang::FLt([a, b]) => {
                emit(expr, *a, out);
                emit(expr, *b, out);
                out.push(Instr::F32Lt);
            }
            IrLang::F32FromI32([a]) => {
                emit(expr, *a, out);
                out.push(Instr::F32ConvertI32S);
            }
            IrLang::I32FromF32([a]) => {
                emit(expr, *a, out);
                out.push(Instr::I32TruncF32S);
            }
            IrLang::F64Add([a, b]) => {
                emit(expr, *a, out);
                emit(expr, *b, out);
                out.push(Instr::F64Add);
            }
            IrLang::F64Sub([a, b]) => {
                emit(expr, *a, out);
                emit(expr, *b, out);
                out.push(Instr::F64Sub);
            }
            IrLang::F64Mul([a, b]) => {
                emit(expr, *a, out);
                emit(expr, *b, out);
                out.push(Instr::F64Mul);
            }
            IrLang::F64Div([a, b]) => {
                emit(expr, *a, out);
                emit(expr, *b, out);
                out.push(Instr::F64Div);
            }
            IrLang::F64Neg([a]) => {
                emit(expr, *a, out);
                out.push(Instr::F64Neg);
            }
            IrLang::F64Abs([a]) => {
                emit(expr, *a, out);
                out.push(Instr::F64Abs);
            }
            IrLang::F64Gt([a, b]) => {
                emit(expr, *a, out);
                emit(expr, *b, out);
                out.push(Instr::F64Gt);
            }
            IrLang::F64Lt([a, b]) => {
                emit(expr, *a, out);
                emit(expr, *b, out);
                out.push(Instr::F64Lt);
            }
            IrLang::Select([v1, v2, cond]) => {
                emit(expr, *v1, out);
                emit(expr, *v2, out);
                emit(expr, *cond, out);
                out.push(Instr::Select);
            }
            IrLang::Call(sym, args) => {
                for a in args {
                    emit(expr, *a, out);
                }
                if let Some(index) = parse_import_symbol(*sym) {
                    out.push(Instr::CallImport { index });
                }
            }
        }
    }

    let nodes = expr.as_ref();
    let mut out = Vec::with_capacity(nodes.len() + 1);
    if !nodes.is_empty() {
        let root = Id::from(nodes.len() - 1);
        emit(expr, root, &mut out);
    }
    out.push(Instr::Return);
    out
}

fn total_module_instrs(module: &Module) -> usize {
    vc_ir::instr_tree_node_count(&module.func.body)
        + module
            .helpers
            .iter()
            .map(|h| vc_ir::instr_tree_node_count(&h.body))
            .sum::<usize>()
}

fn saturate_slice_expr(expr: &RecExpr<IrLang>, cfg: EGraphConfig) -> Vec<Instr> {
    let runner = Runner::default()
        .with_node_limit(cfg.node_limit)
        .with_iter_limit(cfg.iter_limit)
        .with_expr(expr)
        .run(cached_ir_rewrite_rules());
    let root = runner.roots[0];
    let (_cost, best) = if cfg.token_vocab_only {
        Extractor::new(&runner.egraph, TokenVocabCost).find_best(root)
    } else {
        Extractor::new(&runner.egraph, IrAstCost).find_best(root)
    };
    let mut body = recexpr_to_body(&best);
    if matches!(body.last(), Some(Instr::Return)) {
        body.pop();
    }
    body
}

fn slice_to_expr(pruned: &RecExpr<IrLang>, cfg: EGraphConfig) -> RecExpr<IrLang> {
    let runner = Runner::default()
        .with_node_limit(cfg.node_limit)
        .with_iter_limit(cfg.iter_limit)
        .with_expr(pruned)
        .run(cached_ir_rewrite_rules());
    let r = runner.roots[0];
    let (_c, best) = if cfg.token_vocab_only {
        Extractor::new(&runner.egraph, TokenVocabCost).find_best(r)
    } else {
        Extractor::new(&runner.egraph, IrAstCost).find_best(r)
    };
    best
}

fn expr_contains_call(expr: &RecExpr<IrLang>) -> bool {
    expr.as_ref()
        .iter()
        .any(|n| matches!(n, IrLang::Call(_, _)))
}

fn flush_pure_stack(
    expr: &mut RecExpr<IrLang>,
    eval_stack: &mut Vec<Id>,
    out: &mut Vec<Instr>,
    cfg: EGraphConfig,
) {
    for root in eval_stack.drain(..) {
        let pruned = prune_to_root(expr, root);
        out.extend(saturate_slice_expr(&pruned, cfg));
    }
    *expr = RecExpr::default();
}

fn split_const_offset(expr: &RecExpr<IrLang>, id: Id) -> Option<(Id, u32)> {
    match &expr[id] {
        IrLang::Add([a, b]) => {
            if let IrLang::Num(k) = expr[*b] {
                if let Ok(off) = u32::try_from(k) {
                    return Some((*a, off));
                }
            }
            if let IrLang::Num(k) = expr[*a] {
                if let Ok(off) = u32::try_from(k) {
                    return Some((*b, off));
                }
            }
            None
        }
        _ => None,
    }
}

fn optimize_instr_slice(instrs: &[Instr], cfg: EGraphConfig) -> Vec<Instr> {
    let mut out = Vec::with_capacity(instrs.len());
    let mut expr = RecExpr::default();
    let mut stack: Vec<Id> = Vec::new();

    for instr in instrs {
        match instr {
            Instr::I32Const { value } => {
                stack.push(expr.add(IrLang::Num(*value)));
            }
            Instr::I64Const { value } => {
                stack.push(expr.add(IrLang::Num64(I64Lit(*value))));
            }
            Instr::F32Const { value } => {
                stack.push(expr.add(IrLang::NumF32(F32BitsLit(value.to_bits()))));
            }
            Instr::F64Const { value } => {
                stack.push(expr.add(IrLang::NumF64(F64BitsLit(value.to_bits()))));
            }
            Instr::LocalGet { index } => {
                stack.push(expr.add(IrLang::Var(LocalVar(*index))));
            }
            Instr::I32Add => {
                if push_bin(&mut expr, &mut stack, IrLang::Add).is_err() {
                    flush_pure_stack(&mut expr, &mut stack, &mut out, cfg);
                    out.push(instr.clone());
                }
            }
            Instr::I32Sub => {
                if push_bin(&mut expr, &mut stack, IrLang::Sub).is_err() {
                    flush_pure_stack(&mut expr, &mut stack, &mut out, cfg);
                    out.push(instr.clone());
                }
            }
            Instr::I32Mul => {
                if push_bin(&mut expr, &mut stack, IrLang::Mul).is_err() {
                    flush_pure_stack(&mut expr, &mut stack, &mut out, cfg);
                    out.push(instr.clone());
                }
            }
            Instr::I32And => {
                if push_bin(&mut expr, &mut stack, IrLang::And).is_err() {
                    flush_pure_stack(&mut expr, &mut stack, &mut out, cfg);
                    out.push(instr.clone());
                }
            }
            Instr::I32Or => {
                if push_bin(&mut expr, &mut stack, IrLang::Or).is_err() {
                    flush_pure_stack(&mut expr, &mut stack, &mut out, cfg);
                    out.push(instr.clone());
                }
            }
            Instr::I32Xor => {
                if push_bin(&mut expr, &mut stack, IrLang::Xor).is_err() {
                    flush_pure_stack(&mut expr, &mut stack, &mut out, cfg);
                    out.push(instr.clone());
                }
            }
            Instr::I32Shl => {
                if push_bin(&mut expr, &mut stack, IrLang::Shl).is_err() {
                    flush_pure_stack(&mut expr, &mut stack, &mut out, cfg);
                    out.push(instr.clone());
                }
            }
            Instr::I32ShrS => {
                if push_bin(&mut expr, &mut stack, IrLang::ShrS).is_err() {
                    flush_pure_stack(&mut expr, &mut stack, &mut out, cfg);
                    out.push(instr.clone());
                }
            }
            Instr::I32ShrU => {
                if push_bin(&mut expr, &mut stack, IrLang::ShrU).is_err() {
                    flush_pure_stack(&mut expr, &mut stack, &mut out, cfg);
                    out.push(instr.clone());
                }
            }
            Instr::I32RemU => {
                if push_bin(&mut expr, &mut stack, IrLang::RemU).is_err() {
                    flush_pure_stack(&mut expr, &mut stack, &mut out, cfg);
                    out.push(instr.clone());
                }
            }
            Instr::I32Eq => {
                if push_bin(&mut expr, &mut stack, IrLang::Eq).is_err() {
                    flush_pure_stack(&mut expr, &mut stack, &mut out, cfg);
                    out.push(instr.clone());
                }
            }
            Instr::I32LtS => {
                if push_bin(&mut expr, &mut stack, IrLang::LtS).is_err() {
                    flush_pure_stack(&mut expr, &mut stack, &mut out, cfg);
                    out.push(instr.clone());
                }
            }
            Instr::I32LtU => {
                if push_bin(&mut expr, &mut stack, IrLang::LtU).is_err() {
                    flush_pure_stack(&mut expr, &mut stack, &mut out, cfg);
                    out.push(instr.clone());
                }
            }
            Instr::I32GtS => {
                if push_bin(&mut expr, &mut stack, IrLang::GtS).is_err() {
                    flush_pure_stack(&mut expr, &mut stack, &mut out, cfg);
                    out.push(instr.clone());
                }
            }
            Instr::I32GtU => {
                if push_bin(&mut expr, &mut stack, IrLang::GtU).is_err() {
                    flush_pure_stack(&mut expr, &mut stack, &mut out, cfg);
                    out.push(instr.clone());
                }
            }
            Instr::I32Eqz => {
                if let Some(a) = stack.pop() {
                    stack.push(expr.add(IrLang::Eqz([a])));
                } else {
                    out.push(instr.clone());
                }
            }
            Instr::I64Add => {
                if push_bin(&mut expr, &mut stack, IrLang::Add64).is_err() {
                    flush_pure_stack(&mut expr, &mut stack, &mut out, cfg);
                    out.push(instr.clone());
                }
            }
            Instr::I64Sub => {
                if push_bin(&mut expr, &mut stack, IrLang::Sub64).is_err() {
                    flush_pure_stack(&mut expr, &mut stack, &mut out, cfg);
                    out.push(instr.clone());
                }
            }
            Instr::I64Mul => {
                if push_bin(&mut expr, &mut stack, IrLang::Mul64).is_err() {
                    flush_pure_stack(&mut expr, &mut stack, &mut out, cfg);
                    out.push(instr.clone());
                }
            }
            Instr::I64And => {
                if push_bin(&mut expr, &mut stack, IrLang::And64).is_err() {
                    flush_pure_stack(&mut expr, &mut stack, &mut out, cfg);
                    out.push(instr.clone());
                }
            }
            Instr::I64Or => {
                if push_bin(&mut expr, &mut stack, IrLang::Or64).is_err() {
                    flush_pure_stack(&mut expr, &mut stack, &mut out, cfg);
                    out.push(instr.clone());
                }
            }
            Instr::I64Xor => {
                if push_bin(&mut expr, &mut stack, IrLang::Xor64).is_err() {
                    flush_pure_stack(&mut expr, &mut stack, &mut out, cfg);
                    out.push(instr.clone());
                }
            }
            Instr::I64Eq => {
                if push_bin(&mut expr, &mut stack, IrLang::Eq64).is_err() {
                    flush_pure_stack(&mut expr, &mut stack, &mut out, cfg);
                    out.push(instr.clone());
                }
            }
            Instr::I64LtS => {
                if push_bin(&mut expr, &mut stack, IrLang::LtS64).is_err() {
                    flush_pure_stack(&mut expr, &mut stack, &mut out, cfg);
                    out.push(instr.clone());
                }
            }
            Instr::I64LtU => {
                if push_bin(&mut expr, &mut stack, IrLang::LtU64).is_err() {
                    flush_pure_stack(&mut expr, &mut stack, &mut out, cfg);
                    out.push(instr.clone());
                }
            }
            Instr::I64GtS => {
                if push_bin(&mut expr, &mut stack, IrLang::GtS64).is_err() {
                    flush_pure_stack(&mut expr, &mut stack, &mut out, cfg);
                    out.push(instr.clone());
                }
            }
            Instr::I64GtU => {
                if push_bin(&mut expr, &mut stack, IrLang::GtU64).is_err() {
                    flush_pure_stack(&mut expr, &mut stack, &mut out, cfg);
                    out.push(instr.clone());
                }
            }
            Instr::I64Shl => {
                if push_bin(&mut expr, &mut stack, IrLang::Shl64).is_err() {
                    flush_pure_stack(&mut expr, &mut stack, &mut out, cfg);
                    out.push(instr.clone());
                }
            }
            Instr::I64ShrS => {
                if push_bin(&mut expr, &mut stack, IrLang::ShrS64).is_err() {
                    flush_pure_stack(&mut expr, &mut stack, &mut out, cfg);
                    out.push(instr.clone());
                }
            }
            Instr::I64ShrU => {
                if push_bin(&mut expr, &mut stack, IrLang::ShrU64).is_err() {
                    flush_pure_stack(&mut expr, &mut stack, &mut out, cfg);
                    out.push(instr.clone());
                }
            }
            Instr::F32Add => {
                if push_bin(&mut expr, &mut stack, IrLang::FAdd).is_err() {
                    flush_pure_stack(&mut expr, &mut stack, &mut out, cfg);
                    out.push(instr.clone());
                }
            }
            Instr::F32Sub => {
                if push_bin(&mut expr, &mut stack, IrLang::FSub).is_err() {
                    flush_pure_stack(&mut expr, &mut stack, &mut out, cfg);
                    out.push(instr.clone());
                }
            }
            Instr::F32Mul => {
                if push_bin(&mut expr, &mut stack, IrLang::FMul).is_err() {
                    flush_pure_stack(&mut expr, &mut stack, &mut out, cfg);
                    out.push(instr.clone());
                }
            }
            Instr::F32Div => {
                if push_bin(&mut expr, &mut stack, IrLang::FDiv).is_err() {
                    flush_pure_stack(&mut expr, &mut stack, &mut out, cfg);
                    out.push(instr.clone());
                }
            }
            Instr::F32Gt => {
                if push_bin(&mut expr, &mut stack, IrLang::FGt).is_err() {
                    flush_pure_stack(&mut expr, &mut stack, &mut out, cfg);
                    out.push(instr.clone());
                }
            }
            Instr::F32Lt => {
                if push_bin(&mut expr, &mut stack, IrLang::FLt).is_err() {
                    flush_pure_stack(&mut expr, &mut stack, &mut out, cfg);
                    out.push(instr.clone());
                }
            }
            Instr::F32Neg => {
                if let Some(a) = stack.pop() {
                    stack.push(expr.add(IrLang::FNeg([a])));
                } else {
                    out.push(instr.clone());
                }
            }
            Instr::F32Abs => {
                if let Some(a) = stack.pop() {
                    stack.push(expr.add(IrLang::FAbs([a])));
                } else {
                    out.push(instr.clone());
                }
            }
            Instr::F32Copysign => {
                if push_bin(&mut expr, &mut stack, IrLang::FCopysign).is_err() {
                    flush_pure_stack(&mut expr, &mut stack, &mut out, cfg);
                    out.push(instr.clone());
                }
            }
            Instr::F32Eq => {
                if push_bin(&mut expr, &mut stack, IrLang::FEq).is_err() {
                    flush_pure_stack(&mut expr, &mut stack, &mut out, cfg);
                    out.push(instr.clone());
                }
            }
            Instr::I32ReinterpretF32 => {
                if let Some(a) = stack.pop() {
                    stack.push(expr.add(IrLang::I32FromBitsF32([a])));
                } else {
                    out.push(instr.clone());
                }
            }
            Instr::F32ReinterpretI32 => {
                if let Some(a) = stack.pop() {
                    stack.push(expr.add(IrLang::F32FromBitsI32([a])));
                } else {
                    out.push(instr.clone());
                }
            }
            Instr::F32ConvertI32S => {
                if let Some(a) = stack.pop() {
                    stack.push(expr.add(IrLang::F32FromI32([a])));
                } else {
                    out.push(instr.clone());
                }
            }
            Instr::I32TruncF32S => {
                if let Some(a) = stack.pop() {
                    stack.push(expr.add(IrLang::I32FromF32([a])));
                } else {
                    out.push(instr.clone());
                }
            }
            Instr::F64Add => {
                if push_bin(&mut expr, &mut stack, IrLang::F64Add).is_err() {
                    flush_pure_stack(&mut expr, &mut stack, &mut out, cfg);
                    out.push(instr.clone());
                }
            }
            Instr::F64Sub => {
                if push_bin(&mut expr, &mut stack, IrLang::F64Sub).is_err() {
                    flush_pure_stack(&mut expr, &mut stack, &mut out, cfg);
                    out.push(instr.clone());
                }
            }
            Instr::F64Mul => {
                if push_bin(&mut expr, &mut stack, IrLang::F64Mul).is_err() {
                    flush_pure_stack(&mut expr, &mut stack, &mut out, cfg);
                    out.push(instr.clone());
                }
            }
            Instr::F64Div => {
                if push_bin(&mut expr, &mut stack, IrLang::F64Div).is_err() {
                    flush_pure_stack(&mut expr, &mut stack, &mut out, cfg);
                    out.push(instr.clone());
                }
            }
            Instr::F64Gt => {
                if push_bin(&mut expr, &mut stack, IrLang::F64Gt).is_err() {
                    flush_pure_stack(&mut expr, &mut stack, &mut out, cfg);
                    out.push(instr.clone());
                }
            }
            Instr::F64Lt => {
                if push_bin(&mut expr, &mut stack, IrLang::F64Lt).is_err() {
                    flush_pure_stack(&mut expr, &mut stack, &mut out, cfg);
                    out.push(instr.clone());
                }
            }
            Instr::F64Neg => {
                if let Some(a) = stack.pop() {
                    stack.push(expr.add(IrLang::F64Neg([a])));
                } else {
                    out.push(instr.clone());
                }
            }
            Instr::F64Abs => {
                if let Some(a) = stack.pop() {
                    stack.push(expr.add(IrLang::F64Abs([a])));
                } else {
                    out.push(instr.clone());
                }
            }
            Instr::I64ExtendI32S => {
                if let Some(a) = stack.pop() {
                    stack.push(expr.add(IrLang::ExtendI32S([a])));
                } else {
                    out.push(instr.clone());
                }
            }
            Instr::I32WrapI64 => {
                if let Some(a) = stack.pop() {
                    stack.push(expr.add(IrLang::WrapI64([a])));
                } else {
                    out.push(instr.clone());
                }
            }
            Instr::Select => {
                let Some(c) = stack.pop() else {
                    flush_pure_stack(&mut expr, &mut stack, &mut out, cfg);
                    out.push(instr.clone());
                    continue;
                };
                let Some(v2) = stack.pop() else {
                    stack.push(c);
                    flush_pure_stack(&mut expr, &mut stack, &mut out, cfg);
                    out.push(instr.clone());
                    continue;
                };
                let Some(v1) = stack.pop() else {
                    stack.push(v2);
                    stack.push(c);
                    flush_pure_stack(&mut expr, &mut stack, &mut out, cfg);
                    out.push(instr.clone());
                    continue;
                };
                stack.push(expr.add(IrLang::Select([v1, v2, c])));
            }
            Instr::Drop => {
                if let Some(top) = stack.pop() {
                    let pruned = prune_to_root(&expr, top);
                    if expr_contains_call(&pruned) {
                        out.extend(saturate_slice_expr(&pruned, cfg));
                        out.push(Instr::Drop);
                    }
                } else {
                    out.push(Instr::Drop);
                }
            }
            Instr::I32Load { offset }
            | Instr::I64Load { offset }
            | Instr::F32Load { offset }
            | Instr::F64Load { offset }
            | Instr::I32Load8U { offset } => {
                let mk_load = |off| match instr {
                    Instr::I64Load { .. } => Instr::I64Load { offset: off },
                    Instr::F32Load { .. } => Instr::F32Load { offset: off },
                    Instr::F64Load { .. } => Instr::F64Load { offset: off },
                    Instr::I32Load8U { .. } => Instr::I32Load8U { offset: off },
                    _ => Instr::I32Load { offset: off },
                };
                if let Some(addr_id) = stack.pop() {
                    let pruned_addr = prune_to_root(&expr, addr_id);
                    flush_pure_stack(&mut expr, &mut stack, &mut out, cfg);
                    let best_addr = slice_to_expr(&pruned_addr, cfg);
                    let root = Id::from(best_addr.as_ref().len() - 1);
                    if let Some((base_id, k)) = split_const_offset(&best_addr, root) {
                        if let Some(new_off) = offset.checked_add(k) {
                            let base_expr = prune_to_root(&best_addr, base_id);
                            let mut base_instrs = recexpr_to_body(&base_expr);
                            if matches!(base_instrs.last(), Some(Instr::Return)) {
                                base_instrs.pop();
                            }
                            out.extend(base_instrs);
                            out.push(mk_load(new_off));
                            continue;
                        }
                    }
                    let mut addr_instrs = recexpr_to_body(&best_addr);
                    if matches!(addr_instrs.last(), Some(Instr::Return)) {
                        addr_instrs.pop();
                    }
                    out.extend(addr_instrs);
                    out.push(mk_load(*offset));
                } else {
                    flush_pure_stack(&mut expr, &mut stack, &mut out, cfg);
                    out.push(instr.clone());
                }
            }
            Instr::Block { result, body } => {
                flush_pure_stack(&mut expr, &mut stack, &mut out, cfg);
                out.push(Instr::Block {
                    result: *result,
                    body: optimize_instr_slice(body, cfg),
                });
            }
            Instr::Loop { result, body } => {
                flush_pure_stack(&mut expr, &mut stack, &mut out, cfg);
                out.push(Instr::Loop {
                    result: *result,
                    body: optimize_instr_slice(body, cfg),
                });
            }
            Instr::IfElse {
                result,
                then_body,
                else_body,
            } => {
                flush_pure_stack(&mut expr, &mut stack, &mut out, cfg);
                out.push(Instr::IfElse {
                    result: *result,
                    then_body: optimize_instr_slice(then_body, cfg),
                    else_body: optimize_instr_slice(else_body, cfg),
                });
            }
            _ => {
                flush_pure_stack(&mut expr, &mut stack, &mut out, cfg);
                out.push(instr.clone());
            }
        }
    }

    flush_pure_stack(&mut expr, &mut stack, &mut out, cfg);
    out
}

fn canonicalize_structured_module(module: &Module, cfg: EGraphConfig) -> CanonicalizeReport {
    let orig_instrs = total_module_instrs(module);
    let mut candidate = module.clone();
    for h in &mut candidate.helpers {
        h.body = optimize_instr_slice(&h.body, cfg);
    }
    candidate.func.body = optimize_instr_slice(&candidate.func.body, cfg);
    let opt_instrs = total_module_instrs(&candidate);

    if validate_module(&candidate).is_ok() && opt_instrs <= orig_instrs {
        CanonicalizeReport {
            changed: candidate != *module,
            module: candidate,
            orig_instrs,
            opt_instrs,
        }
    } else {
        CanonicalizeReport {
            module: module.clone(),
            orig_instrs,
            opt_instrs: orig_instrs,
            changed: false,
        }
    }
}

/// Canonicalize and simplify a Program IR v2 [`Module`] using `egg` equality saturation.
pub fn canonicalize_module(module: &Module, cfg: EGraphConfig) -> Result<CanonicalizeReport> {
    let orig_instrs = total_module_instrs(module);
    let Ok(expr) = module_to_recexpr(module) else {
        validate_module(module)?;
        return Ok(canonicalize_structured_module(module, cfg));
    };
    let runner = Runner::default()
        .with_node_limit(cfg.node_limit)
        .with_iter_limit(cfg.iter_limit)
        .with_expr(&expr)
        .run(cached_ir_rewrite_rules());

    let root = runner.roots[0];
    let (_cost, best) = if cfg.token_vocab_only {
        Extractor::new(&runner.egraph, TokenVocabCost).find_best(root)
    } else {
        Extractor::new(&runner.egraph, IrAstCost).find_best(root)
    };

    let candidate_body = recexpr_to_body(&best);
    let candidate = Module {
        program_ir_version: PROGRAM_IR_VERSION,
        export_name: module.export_name.clone(),
        imports: module.imports.clone(),
        memory_pages: module.memory_pages,
        helpers: vec![],
        func: Func {
            sig: module.func.sig.clone(),
            locals: vec![],
            body: candidate_body,
        },
    };
    validate_module(&candidate)?;

    let use_original = if cfg.token_vocab_only {
        encode_module(&candidate).is_err() || candidate.func.body.len() > orig_instrs
    } else {
        candidate.func.body.len() > orig_instrs
    };

    if use_original {
        return Ok(CanonicalizeReport {
            module: module.clone(),
            orig_instrs,
            opt_instrs: orig_instrs,
            changed: false,
        });
    }

    let opt_instrs = candidate.func.body.len();
    let changed = candidate != *module;
    Ok(CanonicalizeReport {
        module: candidate,
        orig_instrs,
        opt_instrs,
        changed,
    })
}

/// Canonicalize a discrete token sequence in the 31-token IR vocabulary via `egg`.
pub fn canonicalize_tokens(tokens: &[usize], num_params: usize) -> Result<Vec<usize>> {
    let orig_mod = decode_tokens(tokens, num_params, "run")?;
    let orig_toks = encode_module(&orig_mod)?;
    let report = canonicalize_module(
        &orig_mod,
        EGraphConfig {
            token_vocab_only: true,
            ..EGraphConfig::default()
        },
    )?;
    if let Ok(opt_toks) = encode_module(&report.module) {
        if opt_toks.len() <= orig_toks.len() {
            return Ok(opt_toks);
        }
    }
    Ok(orig_toks)
}

#[cfg(test)]
mod tests {
    use super::*;
    use vc_ir::tokens::{StackMaskState, MAX_TOKEN_PARAMS};
    use vc_ir::{FuncSig, Module};
    use vc_lower_wasm::lower_module;
    use vc_verify::{CompiledModule, Limits};

    fn make_mod(params: usize, body: Vec<Instr>) -> Module {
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

    fn eval_wasm(m: &Module, args: &[i32]) -> i32 {
        let wasm = lower_module(m).expect("lower");
        let compiled = CompiledModule::new(&wasm).expect("compile");
        let mut sess = compiled.prepare_invoke(&m.export_name).expect("prepare");
        sess.invoke_i32_return(
            args,
            Limits {
                fuel: 50_000,
                max_wall_ms: None,
            },
        )
        .expect("invoke")
    }

    #[test]
    fn simplifies_identities_and_dead_drops() {
        // (p0 - p0) + p0 with a dead dropped constant 42
        let bloated = make_mod(
            1,
            vec![
                Instr::I32Const { value: 42 },
                Instr::Drop,
                Instr::LocalGet { index: 0 },
                Instr::LocalGet { index: 0 },
                Instr::I32Sub,
                Instr::LocalGet { index: 0 },
                Instr::I32Add,
                Instr::Return,
            ],
        );
        let rep = canonicalize_module(&bloated, EGraphConfig::default()).expect("canonicalize");
        assert!(rep.changed);
        assert_eq!(rep.opt_instrs, 2);
        assert_eq!(
            rep.module.func.body,
            vec![Instr::LocalGet { index: 0 }, Instr::Return]
        );
    }

    #[test]
    fn simplifies_bitwise_absorption_xor_and_select() {
        // (p0 & (p0 | p1)) ^ (p1 ^ p1) -> p0
        let bloated = make_mod(
            2,
            vec![
                Instr::LocalGet { index: 0 },
                Instr::LocalGet { index: 0 },
                Instr::LocalGet { index: 1 },
                Instr::I32Or,
                Instr::I32And,
                Instr::LocalGet { index: 1 },
                Instr::LocalGet { index: 1 },
                Instr::I32Xor,
                Instr::I32Xor,
                Instr::Return,
            ],
        );
        let rep = canonicalize_module(&bloated, EGraphConfig::default()).expect("canonicalize");
        assert_eq!(
            rep.module.func.body,
            vec![Instr::LocalGet { index: 0 }, Instr::Return]
        );

        // select(p0, p1, eqz(p0 == 0)) -> select(p1, p0, eqz(p0))
        let sel = make_mod(
            2,
            vec![
                Instr::LocalGet { index: 0 },
                Instr::LocalGet { index: 1 },
                Instr::LocalGet { index: 0 },
                Instr::I32Const { value: 0 },
                Instr::I32Eq,
                Instr::I32Eqz,
                Instr::Select,
                Instr::Return,
            ],
        );
        let sel_rep = canonicalize_module(&sel, EGraphConfig::default()).expect("canonicalize");
        assert!(sel_rep.opt_instrs < sel_rep.orig_instrs);
        for &(a, b) in &[(0, 7), (1, 7), (-1, 5), (42, -9)] {
            assert_eq!(
                eval_wasm(&sel, &[a, b]),
                eval_wasm(&sel_rep.module, &[a, b])
            );
        }
    }

    #[test]
    fn preserves_wasm_semantics_across_120_masked_rollouts() {
        let mut seed: u64 = 0x5EED_E64A_CAFE_BABEu64;
        let mut next_u64 = || {
            seed ^= seed << 13;
            seed ^= seed >> 7;
            seed ^= seed << 17;
            seed
        };

        let edge_vals = [0i32, 1, -1, 2, -2, 8, 42, -42, i32::MIN, i32::MAX];
        for trial in 0..120 {
            let np = trial % (MAX_TOKEN_PARAMS + 1);
            let max_body = 4 + (trial % 10);
            let mut st = StackMaskState::new(np, max_body).unwrap();
            let mut toks = Vec::new();
            while !st.is_finished() {
                let mask = st.valid_mask();
                let choices: Vec<usize> = mask
                    .iter()
                    .enumerate()
                    .filter_map(|(i, ok)| ok.then_some(i))
                    .collect();
                let pick = choices[(next_u64() as usize) % choices.len()];
                toks.push(pick);
                st.step(pick).unwrap();
            }

            let opt_toks = canonicalize_tokens(&toks, np).expect("canonicalize_tokens");
            assert!(opt_toks.len() <= toks.len());
            let orig_mod = decode_tokens(&toks, np, "run").unwrap();
            let opt_mod = decode_tokens(&opt_toks, np, "run").unwrap();

            for i in 0..8 {
                let mut args = Vec::with_capacity(np);
                for p in 0..np {
                    args.push(edge_vals[(trial + i + p * 3) % edge_vals.len()]);
                }
                assert_eq!(
                    eval_wasm(&orig_mod, &args),
                    eval_wasm(&opt_mod, &args),
                    "mismatch on trial {trial} orig={toks:?} opt={opt_toks:?} args={args:?}"
                );
            }
        }
    }

    #[test]
    fn canonicalizes_glue_around_call_imports() {
        use vc_ir::ImportDecl;
        // (popcnt(p0 ^ 0) + 0) ^ (popcnt(p0) - popcnt(p0)) -> popcnt(p0)
        let mut m = make_mod(
            1,
            vec![
                Instr::LocalGet { index: 0 },
                Instr::I32Const { value: 0 },
                Instr::I32Xor,
                Instr::CallImport { index: 0 },
                Instr::I32Const { value: 0 },
                Instr::I32Add,
                Instr::LocalGet { index: 0 },
                Instr::CallImport { index: 0 },
                Instr::LocalGet { index: 0 },
                Instr::CallImport { index: 0 },
                Instr::I32Sub,
                Instr::I32Xor,
                Instr::Return,
            ],
        );
        m.imports.push(ImportDecl {
            module: "std.bits".into(),
            name: "popcnt".into(),
            sig: FuncSig {
                params: vec![ValType::I32],
                results: vec![ValType::I32],
            },
        });
        let rep = canonicalize_module(&m, EGraphConfig::default()).expect("canonicalize import");
        assert!(rep.changed);
        assert_eq!(
            rep.module.func.body,
            vec![
                Instr::LocalGet { index: 0 },
                Instr::CallImport { index: 0 },
                Instr::Return,
            ]
        );
    }

    #[test]
    fn hackers_delight_rules_shrink_and_preserve_semantics() {
        // Carryless add: (p0 ^ p1) + ((p0 & p1) << 1) -> p0 + p1
        let half_adder = make_mod(
            2,
            vec![
                Instr::LocalGet { index: 0 },
                Instr::LocalGet { index: 1 },
                Instr::I32Xor,
                Instr::LocalGet { index: 0 },
                Instr::LocalGet { index: 1 },
                Instr::I32And,
                Instr::I32Const { value: 1 },
                Instr::I32Shl,
                Instr::I32Add,
                Instr::Return,
            ],
        );
        let rep = canonicalize_module(&half_adder, EGraphConfig::default()).expect("half_adder");
        assert!(rep.opt_instrs < rep.orig_instrs);
        assert_eq!(
            rep.module.func.body,
            vec![
                Instr::LocalGet { index: 0 },
                Instr::LocalGet { index: 1 },
                Instr::I32Add,
                Instr::Return,
            ]
        );

        // Two's complement: ~(p0) + 1 -> 0 - p0 (and (-1 - p0) + 1 -> 0 - p0)
        let twos_compl = make_mod(
            1,
            vec![
                Instr::LocalGet { index: 0 },
                Instr::I32Const { value: -1 },
                Instr::I32Xor,
                Instr::I32Const { value: 1 },
                Instr::I32Add,
                Instr::Return,
            ],
        );
        let rep2 = canonicalize_module(&twos_compl, EGraphConfig::default()).expect("twos_compl");
        assert!(rep2.opt_instrs < rep2.orig_instrs);
        for x in [-100i32, -1, 0, 1, 42, i32::MIN, i32::MAX] {
            assert_eq!(eval_wasm(&twos_compl, &[x]), eval_wasm(&rep2.module, &[x]));
        }
    }
}
