//! SMT-LIB2 (`QF_BV` / `QF_UFBV`) lowering for Program IR v2 `i32` functions.
//!
//! Pure functions lower into `QF_BV`; modules declaring `imports` emit `QF_UFBV`
//! with uninterpreted functions (`(declare-fun __imp_... ...)`) enabling formal
//! equivalence proofs over surrounding algebraic glue.

use std::collections::BTreeMap;
use std::fmt::Write;

use anyhow::{anyhow, bail, ensure, Result};
use vc_ir::{validate_module, Func, ImportDecl, Instr, Module, ValType};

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

fn bv64_hex(v: i64) -> String {
    format!("#x{:016x}", v as u64)
}

fn bv_sort(ty: ValType) -> Result<&'static str> {
    match ty {
        ValType::I32 => Ok("(_ BitVec 32)"),
        ValType::I64 => Ok("(_ BitVec 64)"),
        other => bail!("QF_BV lowering does not support {other:?}"),
    }
}

fn bv_zero(ty: ValType) -> Result<&'static str> {
    match ty {
        ValType::I32 => Ok("#x00000000"),
        ValType::I64 => Ok("#x0000000000000000"),
        other => bail!("QF_BV lowering does not support {other:?}"),
    }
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
    helpers: &[Func],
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
            Instr::I64Const { value } => {
                stack.push(bv64_hex(*value));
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
            Instr::I32ShrU => emit_bin(stack, ctx, |a, b| {
                format!("(bvlshr {a} (bvand {b} #x0000001f))")
            })?,
            Instr::I32Eq => emit_bin(stack, ctx, |a, b| {
                format!("(ite (= {a} {b}) #x00000001 #x00000000)")
            })?,
            Instr::I32LtS => emit_bin(stack, ctx, |a, b| {
                format!("(ite (bvslt {a} {b}) #x00000001 #x00000000)")
            })?,
            Instr::I32LtU => emit_bin(stack, ctx, |a, b| {
                format!("(ite (bvult {a} {b}) #x00000001 #x00000000)")
            })?,
            Instr::I32GtS => emit_bin(stack, ctx, |a, b| {
                format!("(ite (bvsgt {a} {b}) #x00000001 #x00000000)")
            })?,
            Instr::I32GtU => emit_bin(stack, ctx, |a, b| {
                format!("(ite (bvugt {a} {b}) #x00000001 #x00000000)")
            })?,
            Instr::I32Eqz => {
                let a = stack
                    .pop()
                    .ok_or_else(|| anyhow!("stack underflow at i32_eqz"))?;
                let res = ctx.fresh(format!("(ite (= {a} #x00000000) #x00000001 #x00000000)"));
                stack.push(res);
            }
            Instr::I64Add => emit_bin(stack, ctx, |a, b| format!("(bvadd {a} {b})"))?,
            Instr::I64Sub => emit_bin(stack, ctx, |a, b| format!("(bvsub {a} {b})"))?,
            Instr::I64Mul => emit_bin(stack, ctx, |a, b| format!("(bvmul {a} {b})"))?,
            Instr::I64And => emit_bin(stack, ctx, |a, b| format!("(bvand {a} {b})"))?,
            Instr::I64Or => emit_bin(stack, ctx, |a, b| format!("(bvor {a} {b})"))?,
            Instr::I64Xor => emit_bin(stack, ctx, |a, b| format!("(bvxor {a} {b})"))?,
            Instr::I64Shl => emit_bin(stack, ctx, |a, b| {
                format!("(bvshl {a} (bvand {b} #x000000000000003f))")
            })?,
            Instr::I64ShrS => emit_bin(stack, ctx, |a, b| {
                format!("(bvashr {a} (bvand {b} #x000000000000003f))")
            })?,
            Instr::I64ShrU => emit_bin(stack, ctx, |a, b| {
                format!("(bvlshr {a} (bvand {b} #x000000000000003f))")
            })?,
            Instr::I64Eq => emit_bin(stack, ctx, |a, b| {
                format!("(ite (= {a} {b}) #x00000001 #x00000000)")
            })?,
            Instr::I64LtS => emit_bin(stack, ctx, |a, b| {
                format!("(ite (bvslt {a} {b}) #x00000001 #x00000000)")
            })?,
            Instr::I64ExtendI32S => {
                let a = stack
                    .pop()
                    .ok_or_else(|| anyhow!("stack underflow at i64_extend_i32_s"))?;
                let res = ctx.fresh(format!("((_ sign_extend 32) {a})"));
                stack.push(res);
            }
            Instr::I32WrapI64 => {
                let a = stack
                    .pop()
                    .ok_or_else(|| anyhow!("stack underflow at i32_wrap_i64"))?;
                let res = ctx.fresh(format!("((_ extract 31 0) {a})"));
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
                lower_instr_list(body, imports, helpers, uf_names, locals, stack, ctx)?;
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
                    helpers,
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
                    helpers,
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
                    if t == e {
                        slot.clone_from(t);
                    } else {
                        *slot = ctx.fresh(format!("(ite {cond_nz} {t} {e})"));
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
            Instr::CallLocal { index } => {
                let h = helpers
                    .get(*index as usize)
                    .ok_or_else(|| anyhow!("call_local index {index} out of bounds"))?;
                let np = h.sig.params.len();
                let mut h_locals = Vec::with_capacity(np + h.locals.len());
                let mut h_args = Vec::with_capacity(np);
                for _ in 0..np {
                    h_args.push(
                        stack
                            .pop()
                            .ok_or_else(|| anyhow!("stack underflow at call_local"))?,
                    );
                }
                h_args.reverse();
                h_locals.extend(h_args);
                for &lt in &h.locals {
                    h_locals.push(bv_zero(lt)?.to_string());
                }
                let mut h_stack = Vec::new();
                lower_instr_list(
                    &h.body,
                    imports,
                    &helpers[..*index as usize],
                    uf_names,
                    &mut h_locals,
                    &mut h_stack,
                    ctx,
                )?;
                ensure!(
                    h_stack.len() == 1,
                    "expected call_local result stack depth 1 in SMT lowering"
                );
                let top = h_stack
                    .pop()
                    .ok_or_else(|| anyhow!("stack underflow popping call_local result"))?;
                stack.push(top);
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
    module_to_bv_term_with_ufs(module, &uf_names)
}

fn module_to_bv_term_with_ufs(
    module: &Module,
    uf_names: &BTreeMap<(String, String), String>,
) -> Result<String> {
    validate_module(module)?;
    for p in &module.func.sig.params {
        bv_sort(*p)?;
    }
    ensure!(
        module.func.sig.results.len() == 1,
        "QF_BV lowering requires single result"
    );
    bv_sort(module.func.sig.results[0])?;

    let n_params = module.func.sig.params.len();
    let mut locals: Vec<String> = (0..n_params).map(|i| format!("p{i}")).collect();
    for &lt in &module.func.locals {
        locals.push(bv_zero(lt)?.to_string());
    }

    let mut stack = Vec::new();
    let mut ctx = SmtCtx::default();
    lower_instr_list(
        &module.func.body,
        &module.imports,
        &module.helpers,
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

/// Build an SMT-LIB2 (`QF_BV` or `QF_UFBV`) equivalence check script across `i32` / `i64` modules.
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
    let mut uf_decls: BTreeMap<(String, String), (String, Vec<ValType>, ValType)> = BTreeMap::new();
    let mut uf_names: BTreeMap<(String, String), String> = BTreeMap::new();
    let mut collision_check: BTreeMap<String, (String, String)> = BTreeMap::new();

    for imp in spec.imports.iter().chain(cand.imports.iter()) {
        for &p in &imp.sig.params {
            bv_sort(p)?;
        }
        ensure!(
            imp.sig.results.len() == 1,
            "QF_UFBV import must return 1 scalar"
        );
        let ret_ty = imp.sig.results[0];
        bv_sort(ret_ty)?;
        let key = (imp.module.clone(), imp.name.clone());
        if let Some((_, existing_params, existing_ret)) = uf_decls.get(&key) {
            ensure!(
                *existing_params == imp.sig.params && *existing_ret == ret_ty,
                "import `{}::{}` signature mismatch between spec and candidate",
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
        uf_decls.insert(key.clone(), (sym.clone(), imp.sig.params.clone(), ret_ty));
        uf_names.insert(key, sym);
    }

    let n_params = spec.func.sig.params.len();
    let ret_sort = bv_sort(spec.func.sig.results[0])?;
    let spec_term = module_to_bv_term_with_ufs(spec, &uf_names)?;
    let cand_term = module_to_bv_term_with_ufs(cand, &uf_names)?;

    let mut smt = String::new();
    if uf_decls.is_empty() {
        smt.push_str("(set-logic QF_BV)\n");
    } else {
        smt.push_str("(set-logic QF_UFBV)\n");
        for (sym, params, ret_ty) in uf_decls.values() {
            let arg_sorts = params
                .iter()
                .map(|t| bv_sort(*t))
                .collect::<Result<Vec<_>>>()?
                .join(" ");
            let rs = bv_sort(*ret_ty)?;
            let _ = writeln!(smt, "(declare-fun {sym} ({arg_sorts}) {rs})");
        }
    }
    for (i, &pt) in spec.func.sig.params.iter().enumerate() {
        let ps = bv_sort(pt)?;
        let _ = writeln!(smt, "(declare-const p{i} {ps})");
    }
    if n_params == 0 {
        let _ = writeln!(smt, "(define-fun __spec () {ret_sort} {spec_term})");
        let _ = writeln!(smt, "(define-fun __cand () {ret_sort} {cand_term})");
        smt.push_str("(assert (not (= __spec __cand)))\n");
        smt.push_str("(check-sat)\n");
    } else {
        let params_sig: String = spec
            .func
            .sig
            .params
            .iter()
            .enumerate()
            .map(|(i, t)| Ok(format!("(p{i} {})", bv_sort(*t)?)))
            .collect::<Result<Vec<_>>>()?
            .join(" ");
        let params_call: String = (0..n_params)
            .map(|i| format!("p{i}"))
            .collect::<Vec<_>>()
            .join(" ");
        let _ = writeln!(
            smt,
            "(define-fun __spec ({params_sig}) {ret_sort} {spec_term})"
        );
        let _ = writeln!(
            smt,
            "(define-fun __cand ({params_sig}) {ret_sort} {cand_term})"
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
