//! SMT-LIB2 (`QF_BV` / `QF_UFBV`) lowering for Program IR v2 `i32` functions.
//!
//! Pure functions lower into `QF_BV`; modules declaring `imports` emit `QF_UFBV`
//! with uninterpreted functions (`(declare-fun __imp_... ...)`) enabling formal
//! equivalence proofs over surrounding algebraic glue.

use std::collections::BTreeMap;
use std::fmt::Write;

use anyhow::{anyhow, bail, ensure, Result};
use vc_ir::{validate_module, ImportDecl, Instr, Module, ValType};

#[derive(Default)]
struct SmtCtx {
    bindings: Vec<(String, String)>,
    next_id: usize,
}

impl SmtCtx {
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

fn sanitize_smt_ident(s: &str) -> String {
    s.chars()
        .map(|c| if c.is_ascii_alphanumeric() { c } else { '_' })
        .collect()
}

fn uf_symbol_name(imp: &ImportDecl) -> String {
    format!(
        "__imp_{}__{}",
        sanitize_smt_ident(&imp.module),
        sanitize_smt_ident(&imp.name)
    )
}

fn lower_instr_list(
    instrs: &[Instr],
    imports: &[ImportDecl],
    uf_names: &BTreeMap<(String, String), String>,
    locals: &mut Vec<String>,
    stack: &mut Vec<String>,
    ctx: &mut SmtCtx,
) -> Result<()> {
    for instr in instrs {
        match instr {
            Instr::I32Const { value } => {
                stack.push(bv32_hex(*value));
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
            Instr::I32Eq => emit_bin(stack, ctx, |a, b| {
                format!("(ite (= {a} {b}) #x00000001 #x00000000)")
            })?,
            Instr::I32LtS => emit_bin(stack, ctx, |a, b| {
                format!("(ite (bvslt {a} {b}) #x00000001 #x00000000)")
            })?,
            Instr::I32GtS => emit_bin(stack, ctx, |a, b| {
                format!("(ite (bvsgt {a} {b}) #x00000001 #x00000000)")
            })?,
            Instr::I32Eqz => {
                let a = stack
                    .pop()
                    .ok_or_else(|| anyhow!("stack underflow at i32_eqz"))?;
                let res = ctx.fresh(format!("(ite (= {a} #x00000000) #x00000001 #x00000000)"));
                stack.push(res);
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
            Instr::Block { body, .. } => {
                lower_instr_list(body, imports, uf_names, locals, stack, ctx)?;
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
                let mut then_locals = locals.clone();
                let mut then_stack = stack.clone();
                lower_instr_list(
                    then_body,
                    imports,
                    uf_names,
                    &mut then_locals,
                    &mut then_stack,
                    ctx,
                )?;

                let mut else_locals = locals.clone();
                let mut else_stack = stack.clone();
                lower_instr_list(
                    else_body,
                    imports,
                    uf_names,
                    &mut else_locals,
                    &mut else_stack,
                    ctx,
                )?;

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
                    if t != e {
                        *slot = ctx.fresh(format!("(ite {cond_nz} {t} {e})"));
                    } else {
                        *slot = t.clone();
                    }
                }
            }
            Instr::CallImport { index } => {
                let imp = imports
                    .get(*index as usize)
                    .ok_or_else(|| anyhow!("call_import index {index} out of bounds"))?;
                let sym = uf_names
                    .get(&(imp.module.clone(), imp.name.clone()))
                    .ok_or_else(|| {
                        anyhow!("missing UF symbol for `{}::{}`", imp.module, imp.name)
                    })?;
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
                stack.push(res);
            }
            Instr::Return => break,
            other => bail!("unsupported instruction in QF_BV lowering: {other:?}"),
        }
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

/// Lower a single validated `i32` [`Module`] to a `(_ BitVec 32)` SMT-LIB2 term over `p0..p{k-1}`.
pub fn module_to_bv32_term(module: &Module) -> Result<String> {
    let mut uf_names = BTreeMap::new();
    for imp in &module.imports {
        uf_names
            .entry((imp.module.clone(), imp.name.clone()))
            .or_insert_with(|| uf_symbol_name(imp));
    }
    module_to_bv32_term_with_ufs(module, &uf_names)
}

fn module_to_bv32_term_with_ufs(
    module: &Module,
    uf_names: &BTreeMap<(String, String), String>,
) -> Result<String> {
    validate_module(module)?;
    if !module.func.sig.params.iter().all(|t| *t == ValType::I32) {
        bail!("QF_BV lowering only supports i32 parameters");
    }
    if module.func.sig.results != [ValType::I32] {
        bail!("QF_BV lowering only supports a single i32 result");
    }
    if !module.func.locals.iter().all(|t| *t == ValType::I32) {
        bail!("QF_BV lowering only supports i32 declared locals");
    }
    for imp in &module.imports {
        if !imp.sig.params.iter().all(|t| *t == ValType::I32) || imp.sig.results != [ValType::I32] {
            bail!("QF_UFBV lowering only supports i32 import signatures");
        }
    }

    let n_params = module.func.sig.params.len();
    let mut locals: Vec<String> = (0..n_params).map(|i| format!("p{i}")).collect();
    locals.resize(
        n_params + module.func.locals.len(),
        "#x00000000".to_string(),
    );

    let mut stack = Vec::new();
    let mut ctx = SmtCtx::default();
    lower_instr_list(
        &module.func.body,
        &module.imports,
        uf_names,
        &mut locals,
        &mut stack,
        &mut ctx,
    )?;
    ensure!(
        stack.len() == 1,
        "expected final stack depth 1 in SMT lowering, got {}",
        stack.len()
    );
    Ok(ctx.bind_term(stack[0].clone()))
}

/// Build an SMT-LIB2 (`QF_BV` or `QF_UFBV`) equivalence check script asking whether `spec != cand`.
pub fn equivalence_query_smtlib(spec: &Module, cand: &Module) -> Result<String> {
    validate_module(spec)?;
    validate_module(cand)?;
    if spec.func.sig != cand.func.sig {
        bail!(
            "signature mismatch: spec={:?}, candidate={:?}",
            spec.func.sig,
            cand.func.sig
        );
    }

    // Collect deduplicated imports across both modules and verify signature agreement.
    let mut uf_decls: BTreeMap<(String, String), (String, usize)> = BTreeMap::new();
    let mut uf_names: BTreeMap<(String, String), String> = BTreeMap::new();
    let mut collision_check: BTreeMap<String, (String, String)> = BTreeMap::new();

    for imp in spec.imports.iter().chain(cand.imports.iter()) {
        if !imp.sig.params.iter().all(|t| *t == ValType::I32) || imp.sig.results != [ValType::I32] {
            bail!("QF_UFBV lowering only supports i32 import signatures");
        }
        let key = (imp.module.clone(), imp.name.clone());
        if let Some((_, existing_arity)) = uf_decls.get(&key) {
            ensure!(
                *existing_arity == imp.sig.params.len(),
                "import `{}::{}` arity mismatch between spec and candidate",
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
        uf_decls.insert(key.clone(), (sym.clone(), imp.sig.params.len()));
        uf_names.insert(key, sym);
    }

    let n_params = spec.func.sig.params.len();
    let spec_term = module_to_bv32_term_with_ufs(spec, &uf_names)?;
    let cand_term = module_to_bv32_term_with_ufs(cand, &uf_names)?;

    let mut smt = String::new();
    if uf_decls.is_empty() {
        smt.push_str("(set-logic QF_BV)\n");
    } else {
        smt.push_str("(set-logic QF_UFBV)\n");
        for (sym, arity) in uf_decls.values() {
            let arg_sorts = vec!["(_ BitVec 32)"; *arity].join(" ");
            let _ = writeln!(smt, "(declare-fun {sym} ({arg_sorts}) (_ BitVec 32))");
        }
    }
    for i in 0..n_params {
        let _ = writeln!(smt, "(declare-const p{i} (_ BitVec 32))");
    }
    if n_params == 0 {
        let _ = writeln!(smt, "(define-fun __spec () (_ BitVec 32) {spec_term})");
        let _ = writeln!(smt, "(define-fun __cand () (_ BitVec 32) {cand_term})");
        smt.push_str("(assert (not (= __spec __cand)))\n");
        smt.push_str("(check-sat)\n");
    } else {
        let params_sig: String = (0..n_params)
            .map(|i| format!("(p{i} (_ BitVec 32))"))
            .collect::<Vec<_>>()
            .join(" ");
        let params_call: String = (0..n_params)
            .map(|i| format!("p{i}"))
            .collect::<Vec<_>>()
            .join(" ");
        let _ = writeln!(
            smt,
            "(define-fun __spec ({params_sig}) (_ BitVec 32) {spec_term})"
        );
        let _ = writeln!(
            smt,
            "(define-fun __cand ({params_sig}) (_ BitVec 32) {cand_term})"
        );
        let _ = writeln!(
            smt,
            "(assert (not (= (__spec {params_call}) (__cand {params_call}))))"
        );
        smt.push_str("(check-sat)\n");
        let _ = writeln!(smt, "(get-value ({params_call}))");
    }
    Ok(smt)
}
