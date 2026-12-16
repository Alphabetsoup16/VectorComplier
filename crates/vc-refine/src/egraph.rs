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

/// Local parameter reference (`local_get`) distinct from `i32` literals in `egg` patterns.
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

egg::define_language! {
    /// Algebraic S-expression view of stack-based `i32` Program IR expressions.
    pub enum IrLang {
        "+" = Add([Id; 2]),
        "-" = Sub([Id; 2]),
        "*" = Mul([Id; 2]),
        "&" = And([Id; 2]),
        "|" = Or([Id; 2]),
        "^" = Xor([Id; 2]),
        "<<" = Shl([Id; 2]),
        ">>" = ShrS([Id; 2]),
        "==" = Eq([Id; 2]),
        "eqz" = Eqz([Id; 1]),
        "<s" = LtS([Id; 2]),
        ">s" = GtS([Id; 2]),
        // Argument order matches Wasm stack order: [val_true, val_false, cond].
        "select" = Select([Id; 3]),
        Num(i32),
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

/// Exact two's-complement `i32` constant folding e-class analysis.
#[derive(Default, Clone)]
pub struct IrConstFold;

impl Analysis<IrLang> for IrConstFold {
    type Data = Option<i32>;

    fn merge(&mut self, to: &mut Self::Data, from: Self::Data) -> DidMerge {
        egg::merge_max(to, from)
    }

    fn make(egraph: &mut EGraph<IrLang, Self>, enode: &IrLang) -> Self::Data {
        let c = |id: &Id| egraph[*id].data;
        match enode {
            IrLang::Num(v) => Some(*v),
            IrLang::Var(_) | IrLang::Call(_, _) => None,
            IrLang::Add([a, b]) => Some(c(a)?.wrapping_add(c(b)?)),
            IrLang::Sub([a, b]) => Some(c(a)?.wrapping_sub(c(b)?)),
            IrLang::Mul([a, b]) => Some(c(a)?.wrapping_mul(c(b)?)),
            IrLang::And([a, b]) => Some(c(a)? & c(b)?),
            IrLang::Or([a, b]) => Some(c(a)? | c(b)?),
            IrLang::Xor([a, b]) => Some(c(a)? ^ c(b)?),
            IrLang::Shl([a, b]) => Some(c(a)?.wrapping_shl(c(b)? as u32)),
            IrLang::ShrS([a, b]) => Some(c(a)?.wrapping_shr(c(b)? as u32)),
            IrLang::Eq([a, b]) => Some(i32::from(c(a)? == c(b)?)),
            IrLang::Eqz([a]) => Some(i32::from(c(a)? == 0)),
            IrLang::LtS([a, b]) => Some(i32::from(c(a)? < c(b)?)),
            IrLang::GtS([a, b]) => Some(i32::from(c(a)? > c(b)?)),
            IrLang::Select([v1, v2, cond]) => {
                let cond_v = c(cond)?;
                if cond_v != 0 {
                    c(v1)
                } else {
                    c(v2)
                }
            }
        }
    }

    fn modify(egraph: &mut EGraph<IrLang, Self>, id: Id) {
        if let Some(val) = egraph[id].data {
            let added = egraph.add(IrLang::Num(val));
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

/// Sound 32-bit wrapping arithmetic, bitwise, and `select` rewrite rules for Wasm `i32`.
pub fn ir_rewrite_rules() -> Vec<Rewrite<IrLang, IrConstFold>> {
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
    ];
    rules.extend(rewrite!("mul-2-add"; "(* ?a 2)" <=> "(+ ?a ?a)"));
    rules.extend(rewrite!("eq-zero-eqz"; "(== ?a 0)" <=> "(eqz ?a)"));
    rules.extend(rewrite!("lt-gt-flip"; "(<s ?a ?b)" <=> "(>s ?b ?a)"));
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

/// Convert a validated pure `i32` stack-expression [`Module`] into an `egg::RecExpr`.
pub fn module_to_recexpr(module: &Module) -> Result<RecExpr<IrLang>> {
    validate_module(module)?;
    if !module.func.sig.params.iter().all(|t| *t == ValType::I32) {
        bail!("e-graph canonicalizer only supports i32 parameters");
    }
    if module.func.sig.results != [ValType::I32] {
        bail!("e-graph canonicalizer only supports a single i32 result");
    }
    if !module.func.locals.is_empty() {
        bail!("e-graph canonicalizer does not support declared locals");
    }

    let mut expr = RecExpr::default();
    let mut stack: Vec<Id> = Vec::new();
    let mut saw_return = false;

    for instr in &module.func.body {
        match instr {
            Instr::I32Const { value } => {
                stack.push(expr.add(IrLang::Num(*value)));
            }
            Instr::LocalGet { index } => {
                stack.push(expr.add(IrLang::Var(LocalVar(*index))));
            }
            Instr::I32Add => push_bin(&mut expr, &mut stack, IrLang::Add)?,
            Instr::I32Sub => push_bin(&mut expr, &mut stack, IrLang::Sub)?,
            Instr::I32Mul => push_bin(&mut expr, &mut stack, IrLang::Mul)?,
            Instr::I32And => push_bin(&mut expr, &mut stack, IrLang::And)?,
            Instr::I32Or => push_bin(&mut expr, &mut stack, IrLang::Or)?,
            Instr::I32Xor => push_bin(&mut expr, &mut stack, IrLang::Xor)?,
            Instr::I32Shl => push_bin(&mut expr, &mut stack, IrLang::Shl)?,
            Instr::I32ShrS => push_bin(&mut expr, &mut stack, IrLang::ShrS)?,
            Instr::I32Eq => push_bin(&mut expr, &mut stack, IrLang::Eq)?,
            Instr::I32LtS => push_bin(&mut expr, &mut stack, IrLang::LtS)?,
            Instr::I32GtS => push_bin(&mut expr, &mut stack, IrLang::GtS)?,
            Instr::I32Eqz => {
                let a = stack
                    .pop()
                    .ok_or_else(|| anyhow!("stack underflow at i32_eqz"))?;
                stack.push(expr.add(IrLang::Eqz([a])));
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
                stack.push(expr.add(IrLang::Select([v1, v2, cond])));
            }
            Instr::Drop => {
                stack
                    .pop()
                    .ok_or_else(|| anyhow!("stack underflow at drop"))?;
            }
            Instr::CallImport { index } => {
                let imp = module
                    .imports
                    .get(*index as usize)
                    .ok_or_else(|| anyhow!("call_import index {index} out of bounds"))?;
                if !imp.sig.params.iter().all(|t| *t == ValType::I32)
                    || imp.sig.results != [ValType::I32]
                {
                    bail!("e-graph canonicalizer only supports i32 import signatures");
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
    // `expr` already has the root node added last or accessible via `stack[0]`.
    // Re-rebuild rooted cleanly from `stack[0]` so dead `Drop` subtrees are pruned immediately.
    Ok(prune_to_root(&expr, stack[0]))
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
            IrLang::GtS([a, b]) => {
                emit(expr, *a, out);
                emit(expr, *b, out);
                out.push(Instr::I32GtS);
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

/// Canonicalize and simplify a Program IR v2 [`Module`] using `egg` equality saturation.
pub fn canonicalize_module(module: &Module, cfg: EGraphConfig) -> Result<CanonicalizeReport> {
    let orig_instrs = module.func.body.len();
    let expr = module_to_recexpr(module)?;
    let runner = Runner::default()
        .with_node_limit(cfg.node_limit)
        .with_iter_limit(cfg.iter_limit)
        .with_expr(&expr)
        .run(&ir_rewrite_rules());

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
