//! Lazy human-readable decompiler for verified Program IR v2 (`i32` subset).
//!
//! Renders compact infix expressions, Rust functions, Python helpers, or C99
//! functions strictly on demand from validated Program IR (`vectorc decompile`).

use std::fmt::Write;
use thiserror::Error;

use crate::ast::{Instr, Module, ValType};
use crate::validate::{validate_module, ValidationError};

/// Errors returned by [`decompile_module`].
#[derive(Debug, Error)]
pub enum DecompileError {
    #[error("validation failed: {0}")]
    Validation(#[from] ValidationError),
    #[error("stack underflow at `{0}`")]
    StackUnderflow(&'static str),
    #[error("unsupported module: {0}")]
    Unsupported(&'static str),
    #[error("unexpected final stack depth {0} (expected 1)")]
    BadFinalStack(usize),
}

/// Target language for [`decompile_module`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum DecompileLang {
    Expr,
    Rust,
    Python,
    C,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum BinOp {
    Add,
    Sub,
    Mul,
    And,
    Or,
    Xor,
    Shl,
    ShrS,
    ShrU,
    RemU,
    Eq,
    LtS,
    LtU,
    GtS,
    GtU,
}

#[derive(Clone, Debug)]
enum Expr {
    Const(i32),
    Param(u32),
    Eqz(Box<Expr>),
    Bin(BinOp, Box<Expr>, Box<Expr>),
    Select {
        val_true: Box<Expr>,
        val_false: Box<Expr>,
        cond: Box<Expr>,
    },
    Call {
        module: String,
        name: String,
        args: Vec<Expr>,
    },
}

fn param_name(idx: u32) -> String {
    match idx {
        0 => "a".to_string(),
        1 => "b".to_string(),
        2 => "c".to_string(),
        3 => "d".to_string(),
        _ => format!("p{idx}"),
    }
}

fn module_to_expr(module: &Module) -> Result<Expr, DecompileError> {
    validate_module(module)?;
    if !module.func.sig.params.iter().all(|t| *t == ValType::I32) {
        return Err(DecompileError::Unsupported(
            "decompiler only supports i32 parameters",
        ));
    }
    if module.func.sig.results != [ValType::I32] {
        return Err(DecompileError::Unsupported(
            "decompiler only supports a single i32 result",
        ));
    }
    if !module.func.locals.iter().all(|t| *t == ValType::I32) {
        return Err(DecompileError::Unsupported(
            "decompiler only supports i32 declared locals",
        ));
    }

    let n_params = module.func.sig.params.len();
    let mut locals: Vec<Expr> = (0..n_params).map(|i| Expr::Param(i as u32)).collect();
    locals.resize(n_params + module.func.locals.len(), Expr::Const(0));

    let mut stack: Vec<Expr> = Vec::new();
    let mut saw_return = false;
    for instr in &module.func.body {
        match instr {
            Instr::I32Const { value } => stack.push(Expr::Const(*value)),
            Instr::LocalGet { index } => {
                let e = locals
                    .get(*index as usize)
                    .ok_or(DecompileError::StackUnderflow("local_get"))?
                    .clone();
                stack.push(e);
            }
            Instr::LocalSet { index } => {
                let v = stack
                    .pop()
                    .ok_or(DecompileError::StackUnderflow("local_set"))?;
                let slot = locals
                    .get_mut(*index as usize)
                    .ok_or(DecompileError::StackUnderflow("local_set"))?;
                *slot = v;
            }
            Instr::I32Add => push_bin(&mut stack, BinOp::Add)?,
            Instr::I32Sub => push_bin(&mut stack, BinOp::Sub)?,
            Instr::I32Mul => push_bin(&mut stack, BinOp::Mul)?,
            Instr::I32And => push_bin(&mut stack, BinOp::And)?,
            Instr::I32Or => push_bin(&mut stack, BinOp::Or)?,
            Instr::I32Xor => push_bin(&mut stack, BinOp::Xor)?,
            Instr::I32Shl => push_bin(&mut stack, BinOp::Shl)?,
            Instr::I32ShrS => push_bin(&mut stack, BinOp::ShrS)?,
            Instr::I32ShrU => push_bin(&mut stack, BinOp::ShrU)?,
            Instr::I32RemU => push_bin(&mut stack, BinOp::RemU)?,
            Instr::I32Eq => push_bin(&mut stack, BinOp::Eq)?,
            Instr::I32LtS => push_bin(&mut stack, BinOp::LtS)?,
            Instr::I32LtU => push_bin(&mut stack, BinOp::LtU)?,
            Instr::I32GtS => push_bin(&mut stack, BinOp::GtS)?,
            Instr::I32GtU => push_bin(&mut stack, BinOp::GtU)?,
            Instr::I32Eqz => {
                let a = stack
                    .pop()
                    .ok_or(DecompileError::StackUnderflow("i32_eqz"))?;
                stack.push(Expr::Eqz(Box::new(a)));
            }
            Instr::Select => {
                let cond = stack
                    .pop()
                    .ok_or(DecompileError::StackUnderflow("select cond"))?;
                let val_false = stack
                    .pop()
                    .ok_or(DecompileError::StackUnderflow("select val_false"))?;
                let val_true = stack
                    .pop()
                    .ok_or(DecompileError::StackUnderflow("select val_true"))?;
                stack.push(Expr::Select {
                    val_true: Box::new(val_true),
                    val_false: Box::new(val_false),
                    cond: Box::new(cond),
                });
            }
            Instr::Drop => {
                stack.pop().ok_or(DecompileError::StackUnderflow("drop"))?;
            }
            Instr::CallImport { index } => {
                let imp =
                    module
                        .imports
                        .get(*index as usize)
                        .ok_or(DecompileError::Unsupported(
                            "call_import index out of range",
                        ))?;
                let mut args = Vec::with_capacity(imp.sig.params.len());
                for _ in 0..imp.sig.params.len() {
                    args.push(
                        stack
                            .pop()
                            .ok_or(DecompileError::StackUnderflow("call_import"))?,
                    );
                }
                args.reverse();
                stack.push(Expr::Call {
                    module: imp.module.clone(),
                    name: imp.name.clone(),
                    args,
                });
            }
            Instr::CallLocal { index } => {
                let h = module
                    .helpers
                    .get(*index as usize)
                    .ok_or(DecompileError::Unsupported("call_local index out of range"))?;
                let mut args = Vec::with_capacity(h.sig.params.len());
                for _ in 0..h.sig.params.len() {
                    args.push(
                        stack
                            .pop()
                            .ok_or(DecompileError::StackUnderflow("call_local"))?,
                    );
                }
                args.reverse();
                stack.push(Expr::Call {
                    module: "local".to_string(),
                    name: format!("helper_{index}"),
                    args,
                });
            }
            Instr::Return => {
                saw_return = true;
                break;
            }
            _ => {
                return Err(DecompileError::Unsupported(
                    "unsupported instruction in decompiler",
                ));
            }
        }
    }
    if !saw_return {
        return Err(DecompileError::Unsupported("module missing return"));
    }
    if stack.len() != 1 {
        return Err(DecompileError::BadFinalStack(stack.len()));
    }
    stack
        .pop()
        .ok_or(DecompileError::StackUnderflow("final expression"))
}

fn push_bin(stack: &mut Vec<Expr>, op: BinOp) -> Result<(), DecompileError> {
    let rhs = stack.pop().ok_or(DecompileError::StackUnderflow("rhs"))?;
    let lhs = stack.pop().ok_or(DecompileError::StackUnderflow("lhs"))?;
    stack.push(Expr::Bin(op, Box::new(lhs), Box::new(rhs)));
    Ok(())
}

fn sanitize_ident(s: &str) -> String {
    s.chars()
        .map(|c| if c.is_ascii_alphanumeric() { c } else { '_' })
        .collect()
}

fn call_symbol_ident(module: &str, name: &str) -> String {
    format!("{}_{}", sanitize_ident(module), sanitize_ident(name))
}
fn is_bool_expr(expr: &Expr) -> bool {
    matches!(
        expr,
        Expr::Eqz(_)
            | Expr::Bin(
                BinOp::Eq | BinOp::LtS | BinOp::LtU | BinOp::GtS | BinOp::GtU,
                _,
                _
            )
    )
}

fn render_c_expr(expr: &Expr, is_root: bool) -> String {
    let wrap = |s: String| if is_root { s } else { format!("({s})") };
    match expr {
        Expr::Const(v) => v.to_string(),
        Expr::Param(idx) => param_name(*idx),
        Expr::Eqz(x) => wrap(format!("{} == 0 ? 1 : 0", render_c_expr(x, false))),
        Expr::Bin(op, a, b) => {
            let ls = render_c_expr(a, false);
            let rs = render_c_expr(b, false);
            match op {
                BinOp::ShrU => return wrap(format!("(uint32_t){ls} >> ({rs} & 31)")),
                BinOp::RemU => return wrap(format!("(uint32_t){ls} % (uint32_t){rs}")),
                BinOp::LtU => return wrap(format!("(uint32_t){ls} < (uint32_t){rs}")),
                BinOp::GtU => return wrap(format!("(uint32_t){ls} > (uint32_t){rs}")),
                _ => {}
            }
            let sym = match op {
                BinOp::Add => "+",
                BinOp::Sub => "-",
                BinOp::Mul => "*",
                BinOp::And => "&",
                BinOp::Or => "|",
                BinOp::Xor => "^",
                BinOp::Shl => "<<",
                BinOp::ShrS => ">>",
                BinOp::Eq => "==",
                BinOp::LtS => "<",
                BinOp::GtS => ">",
                BinOp::ShrU | BinOp::RemU | BinOp::LtU | BinOp::GtU => unreachable!(),
            };
            wrap(format!("{ls} {sym} {rs}"))
        }
        Expr::Select {
            val_true,
            val_false,
            cond,
        } => {
            let c = if is_bool_expr(cond) {
                match cond.as_ref() {
                    Expr::Eqz(x) => format!("{} == 0", render_c_expr(x, false)),
                    Expr::Bin(BinOp::Eq, x, y) => {
                        format!("{} == {}", render_c_expr(x, false), render_c_expr(y, false))
                    }
                    Expr::Bin(BinOp::LtS | BinOp::LtU, x, y) => {
                        format!("{} < {}", render_c_expr(x, false), render_c_expr(y, false))
                    }
                    Expr::Bin(BinOp::GtS | BinOp::GtU, x, y) => {
                        format!("{} > {}", render_c_expr(x, false), render_c_expr(y, false))
                    }
                    _ => unreachable!(),
                }
            } else {
                format!("{} != 0", render_c_expr(cond, false))
            };
            let t = render_c_expr(val_true, false);
            let f = render_c_expr(val_false, false);
            wrap(format!("{c} ? {t} : {f}"))
        }
        Expr::Call { module, name, args } => {
            let rendered_args = args
                .iter()
                .map(|a| render_c_expr(a, true))
                .collect::<Vec<_>>()
                .join(", ");
            let sym = if is_root {
                format!("{module}::{name}")
            } else {
                call_symbol_ident(module, name)
            };
            let _ = sym;
            format!("{module}::{name}({rendered_args})")
        }
    }
}

fn render_rust_cond(expr: &Expr) -> String {
    match expr {
        Expr::Eqz(x) => format!("{} == 0", render_rust_expr(x, false)),
        Expr::Bin(BinOp::Eq, a, b) => format!(
            "{} == {}",
            render_rust_expr(a, false),
            render_rust_expr(b, false)
        ),
        Expr::Bin(BinOp::LtS, a, b) => format!(
            "{} < {}",
            render_rust_expr(a, false),
            render_rust_expr(b, false)
        ),
        Expr::Bin(BinOp::GtS, a, b) => format!(
            "{} > {}",
            render_rust_expr(a, false),
            render_rust_expr(b, false)
        ),
        Expr::Bin(BinOp::LtU, a, b) => format!(
            "({} as u32) < ({} as u32)",
            render_rust_expr(a, false),
            render_rust_expr(b, false)
        ),
        Expr::Bin(BinOp::GtU, a, b) => format!(
            "({} as u32) > ({} as u32)",
            render_rust_expr(a, false),
            render_rust_expr(b, false)
        ),
        _ => format!("{} != 0", render_rust_expr(expr, false)),
    }
}

fn render_rust_expr(expr: &Expr, is_root: bool) -> String {
    let wrap = |s: String| if is_root { s } else { format!("({s})") };
    match expr {
        Expr::Const(v) => format!("{v}i32"),
        Expr::Param(idx) => param_name(*idx),
        Expr::Eqz(x) => format!("i32::from({} == 0)", render_rust_expr(x, false)),
        Expr::Bin(op, a, b) => {
            let ls = render_rust_expr(a, false);
            let rs = render_rust_expr(b, false);
            match op {
                BinOp::Add => format!("{ls}.wrapping_add({rs})"),
                BinOp::Sub => format!("{ls}.wrapping_sub({rs})"),
                BinOp::Mul => format!("{ls}.wrapping_mul({rs})"),
                BinOp::Shl => format!("{ls}.wrapping_shl(({rs}) as u32)"),
                BinOp::ShrS => format!("{ls}.wrapping_shr(({rs}) as u32)"),
                BinOp::ShrU => format!("(({ls} as u32).wrapping_shr(({rs}) as u32) as i32)"),
                BinOp::RemU => format!("(({ls} as u32).wrapping_rem(({rs}) as u32) as i32)"),
                BinOp::And => wrap(format!("{ls} & {rs}")),
                BinOp::Or => wrap(format!("{ls} | {rs}")),
                BinOp::Xor => wrap(format!("{ls} ^ {rs}")),
                BinOp::Eq => format!("i32::from({ls} == {rs})"),
                BinOp::LtS => format!("i32::from({ls} < {rs})"),
                BinOp::LtU => format!("i32::from(({ls} as u32) < ({rs} as u32))"),
                BinOp::GtS => format!("i32::from({ls} > {rs})"),
                BinOp::GtU => format!("i32::from(({ls} as u32) > ({rs} as u32))"),
            }
        }
        Expr::Select {
            val_true,
            val_false,
            cond,
        } => {
            let c = render_rust_cond(cond);
            let t = render_rust_expr(val_true, true);
            let f = render_rust_expr(val_false, true);
            format!("if {c} {{ {t} }} else {{ {f} }}")
        }
        Expr::Call { module, name, args } => {
            let rendered_args = args
                .iter()
                .map(|a| render_rust_expr(a, true))
                .collect::<Vec<_>>()
                .join(", ");
            format!("{}({rendered_args})", call_symbol_ident(module, name))
        }
    }
}

fn render_python_expr(expr: &Expr, is_root: bool) -> String {
    let wrap = |s: String| if is_root { s } else { format!("({s})") };
    match expr {
        Expr::Const(v) => v.to_string(),
        Expr::Param(idx) => param_name(*idx),
        Expr::Eqz(x) => format!("int({} == 0)", render_python_expr(x, false)),
        Expr::Bin(op, a, b) => {
            let ls = render_python_expr(a, false);
            let rs = render_python_expr(b, false);
            match op {
                BinOp::Add => wrap(format!("{ls} + {rs}")),
                BinOp::Sub => wrap(format!("{ls} - {rs}")),
                BinOp::Mul => wrap(format!("{ls} * {rs}")),
                BinOp::And => wrap(format!("{ls} & {rs}")),
                BinOp::Or => wrap(format!("{ls} | {rs}")),
                BinOp::Xor => wrap(format!("{ls} ^ {rs}")),
                BinOp::Shl => wrap(format!("{ls} << ({rs} & 31)")),
                BinOp::ShrS => wrap(format!("{ls} >> ({rs} & 31)")),
                BinOp::ShrU => wrap(format!("({ls} & 0xffffffff) >> ({rs} & 31)")),
                BinOp::RemU => wrap(format!("({ls} & 0xffffffff) % ({rs} & 0xffffffff)")),
                BinOp::Eq => format!("int({ls} == {rs})"),
                BinOp::LtS => format!("int({ls} < {rs})"),
                BinOp::LtU => format!("int(({ls} & 0xffffffff) < ({rs} & 0xffffffff))"),
                BinOp::GtS => format!("int({ls} > {rs})"),
                BinOp::GtU => format!("int(({ls} & 0xffffffff) > ({rs} & 0xffffffff))"),
            }
        }
        Expr::Select {
            val_true,
            val_false,
            cond,
        } => {
            let c = match cond.as_ref() {
                Expr::Eqz(x) => format!("{} == 0", render_python_expr(x, false)),
                Expr::Bin(BinOp::Eq, x, y) => {
                    format!(
                        "{} == {}",
                        render_python_expr(x, false),
                        render_python_expr(y, false)
                    )
                }
                Expr::Bin(BinOp::LtS, x, y) => {
                    format!(
                        "{} < {}",
                        render_python_expr(x, false),
                        render_python_expr(y, false)
                    )
                }
                Expr::Bin(BinOp::GtS, x, y) => {
                    format!(
                        "{} > {}",
                        render_python_expr(x, false),
                        render_python_expr(y, false)
                    )
                }
                _ => format!("{} != 0", render_python_expr(cond, false)),
            };
            let t = render_python_expr(val_true, true);
            let f = render_python_expr(val_false, true);
            wrap(format!("{t} if {c} else {f}"))
        }
        Expr::Call { module, name, args } => {
            let rendered_args = args
                .iter()
                .map(|a| render_python_expr(a, true))
                .collect::<Vec<_>>()
                .join(", ");
            format!("{}({rendered_args})", call_symbol_ident(module, name))
        }
    }
}

fn render_c_fn_expr(expr: &Expr, is_root: bool) -> String {
    match expr {
        Expr::Call { module, name, args } => {
            let rendered_args = args
                .iter()
                .map(|a| render_c_fn_expr(a, true))
                .collect::<Vec<_>>()
                .join(", ");
            format!("{}({rendered_args})", call_symbol_ident(module, name))
        }
        Expr::Eqz(_) | Expr::Const(_) | Expr::Param(_) => render_c_expr(expr, is_root),
        Expr::Bin(op, a, b) => {
            let wrap = |s: String| if is_root { s } else { format!("({s})") };
            let ls = render_c_fn_expr(a, false);
            let rs = render_c_fn_expr(b, false);
            let sym = match op {
                BinOp::Add => "+",
                BinOp::Sub => "-",
                BinOp::Mul => "*",
                BinOp::And => "&",
                BinOp::Or => "|",
                BinOp::Xor => "^",
                BinOp::Shl => "<<",
                BinOp::ShrS | BinOp::ShrU => ">>",
                BinOp::RemU => "%",
                BinOp::Eq => "==",
                BinOp::LtS | BinOp::LtU => "<",
                BinOp::GtS | BinOp::GtU => ">",
            };
            wrap(format!("{ls} {sym} {rs}"))
        }
        Expr::Select {
            val_true,
            val_false,
            cond,
        } => {
            let wrap = |s: String| if is_root { s } else { format!("({s})") };
            let c = if is_bool_expr(cond) {
                match cond.as_ref() {
                    Expr::Eqz(x) => format!("{} == 0", render_c_fn_expr(x, false)),
                    Expr::Bin(BinOp::Eq, x, y) => {
                        format!(
                            "{} == {}",
                            render_c_fn_expr(x, false),
                            render_c_fn_expr(y, false)
                        )
                    }
                    Expr::Bin(BinOp::LtS | BinOp::LtU, x, y) => {
                        format!(
                            "{} < {}",
                            render_c_fn_expr(x, false),
                            render_c_fn_expr(y, false)
                        )
                    }
                    Expr::Bin(BinOp::GtS | BinOp::GtU, x, y) => {
                        format!(
                            "{} > {}",
                            render_c_fn_expr(x, false),
                            render_c_fn_expr(y, false)
                        )
                    }
                    _ => unreachable!(),
                }
            } else {
                format!("{} != 0", render_c_fn_expr(cond, false))
            };
            let t = render_c_fn_expr(val_true, false);
            let f = render_c_fn_expr(val_false, false);
            wrap(format!("{c} ? {t} : {f}"))
        }
    }
}

/// Decompile a validated Program IR [`Module`] (scalar expressions or structured/looping/memory IR) into a clean human-readable view.
pub fn decompile_module(module: &Module, lang: DecompileLang) -> Result<String, DecompileError> {
    match module_to_expr(module) {
        Ok(expr) => {
            let n_params = module.func.sig.params.len();
            match lang {
                DecompileLang::Expr => Ok(render_c_expr(&expr, true)),
                DecompileLang::Rust => {
                    let params: String = (0..n_params)
                        .map(|i| format!("{}: i32", param_name(i as u32)))
                        .collect::<Vec<_>>()
                        .join(", ");
                    let body = render_rust_expr(&expr, true);
                    let mut out = String::new();
                    let _ = writeln!(out, "pub fn {}({params}) -> i32 {{", module.export_name);
                    let _ = writeln!(out, "    {body}");
                    out.push('}');
                    Ok(out)
                }
                DecompileLang::Python => {
                    let params: String = (0..n_params)
                        .map(|i| format!("{}: int", param_name(i as u32)))
                        .collect::<Vec<_>>()
                        .join(", ");
                    let body = render_python_expr(&expr, true);
                    let mut out = String::new();
                    let _ = writeln!(out, "def {}({params}) -> int:", module.export_name);
                    let _ = write!(out, "    return {body}");
                    Ok(out)
                }
                DecompileLang::C => {
                    let params = if n_params == 0 {
                        "void".to_string()
                    } else {
                        (0..n_params)
                            .map(|i| format!("int32_t {}", param_name(i as u32)))
                            .collect::<Vec<_>>()
                            .join(", ")
                    };
                    let body = render_c_fn_expr(&expr, true);
                    let mut out = String::new();
                    let _ = writeln!(out, "int32_t {}({params}) {{", module.export_name);
                    let _ = writeln!(out, "    return {body};");
                    out.push('}');
                    Ok(out)
                }
            }
        }
        Err(DecompileError::Unsupported(_)) => decompile_imperative(module, lang),
        Err(e) => Err(e),
    }
}

fn local_var_name(idx: u32, n_params: usize) -> String {
    if (idx as usize) < n_params {
        param_name(idx)
    } else {
        format!("l{}", (idx as usize) - n_params)
    }
}

fn imp_ty_name(ty: ValType, lang: DecompileLang) -> &'static str {
    match lang {
        DecompileLang::Rust | DecompileLang::Expr => match ty {
            ValType::I32 => "i32",
            ValType::I64 => "i64",
            ValType::F32 => "f32",
            ValType::F64 => "f64",
        },
        DecompileLang::Python => match ty {
            ValType::I32 | ValType::I64 => "int",
            ValType::F32 | ValType::F64 => "float",
        },
        DecompileLang::C => match ty {
            ValType::I32 => "int32_t",
            ValType::I64 => "int64_t",
            ValType::F32 => "float",
            ValType::F64 => "double",
        },
    }
}

fn format_param_sig(params: &[ValType], lang: DecompileLang) -> String {
    if matches!(lang, DecompileLang::C) && params.is_empty() {
        return "void".to_string();
    }
    params
        .iter()
        .enumerate()
        .map(|(i, ty)| match lang {
            DecompileLang::Rust | DecompileLang::Expr | DecompileLang::Python => {
                format!("{}: {}", param_name(i as u32), imp_ty_name(*ty, lang))
            }
            DecompileLang::C => format!("{} {}", imp_ty_name(*ty, lang), param_name(i as u32)),
        })
        .collect::<Vec<_>>()
        .join(", ")
}

#[derive(Clone, Copy)]
struct ImpFrame {
    is_loop: bool,
    depth_id: usize,
}

struct ImpCtx {
    module: Module,
    n_params: usize,
    lang: DecompileLang,
    lines: Vec<String>,
    frames: Vec<ImpFrame>,
    next_tmp: usize,
    next_label: usize,
}

impl ImpCtx {
    fn semi(&self) -> &'static str {
        match self.lang {
            DecompileLang::Python => "",
            _ => ";",
        }
    }

    fn emit(&mut self, indent: usize, line: impl AsRef<str>) {
        let pad = "    ".repeat(indent);
        self.lines.push(format!("{pad}{}", line.as_ref()));
    }

    fn pop_s(stack: &mut Vec<String>, what: &'static str) -> Result<String, DecompileError> {
        stack.pop().ok_or(DecompileError::StackUnderflow(what))
    }

    fn bin_s(stack: &mut Vec<String>, op: &str, what: &'static str) -> Result<(), DecompileError> {
        let b = Self::pop_s(stack, what)?;
        let a = Self::pop_s(stack, what)?;
        stack.push(format!("({a} {op} {b})"));
        Ok(())
    }

    fn emit_jump(&mut self, indent: usize, depth: u32, cond: Option<&str>) {
        let idx = self
            .frames
            .len()
            .checked_sub(1 + depth as usize)
            .map(|i| self.frames[i]);
        let stmt = match (idx, self.lang) {
            (Some(f), DecompileLang::Rust) => {
                if f.is_loop {
                    format!("continue 'blk{};", f.depth_id)
                } else {
                    format!("break 'blk{};", f.depth_id)
                }
            }
            (Some(f), _) => {
                let s = self.semi();
                if f.is_loop && depth == 0 {
                    format!("continue{s}")
                } else if !f.is_loop && depth == 0 {
                    format!("break{s}")
                } else if f.is_loop {
                    format!("/* continue depth {depth} */{s}")
                } else {
                    format!("/* break depth {depth} */{s}")
                }
            }
            (None, _) => format!("return{}", self.semi()),
        };
        match (cond, self.lang) {
            (None, _) => self.emit(indent, stmt),
            (Some(c), DecompileLang::Python) => {
                self.emit(indent, format!("if ({c}) != 0:"));
                self.emit(indent + 1, stmt);
            }
            (Some(c), _) => {
                self.emit(indent, format!("if ({c}) != 0 {{ {stmt} }}"));
            }
        }
    }

    fn emit_instrs(
        &mut self,
        instrs: &[Instr],
        stack: &mut Vec<String>,
        indent: usize,
        is_fn_body: bool,
    ) -> Result<(), DecompileError> {
        let semi = self.semi();
        for instr in instrs {
            match instr {
                Instr::I32Const { value } => stack.push(value.to_string()),
                Instr::I64Const { value } => {
                    let s = match self.lang {
                        DecompileLang::Rust => format!("{value}i64"),
                        DecompileLang::C => format!("INT64_C({value})"),
                        _ => value.to_string(),
                    };
                    stack.push(s);
                }
                Instr::F32Const { value } => stack.push(format!("{value:?}")),
                Instr::F64Const { value } => stack.push(format!("{value:?}")),
                Instr::LocalGet { index } => stack.push(local_var_name(*index, self.n_params)),
                Instr::LocalSet { index } => {
                    let v = Self::pop_s(stack, "local_set")?;
                    let name = local_var_name(*index, self.n_params);
                    self.emit(indent, format!("{name} = {v}{semi}"));
                }
                Instr::I32Add | Instr::I64Add | Instr::F32Add | Instr::F64Add => {
                    Self::bin_s(stack, "+", "add")?;
                }
                Instr::I32Sub | Instr::I64Sub | Instr::F32Sub | Instr::F64Sub => {
                    Self::bin_s(stack, "-", "sub")?;
                }
                Instr::I32Mul | Instr::I64Mul | Instr::F32Mul | Instr::F64Mul => {
                    Self::bin_s(stack, "*", "mul")?;
                }
                Instr::F32Div | Instr::F64Div => Self::bin_s(stack, "/", "div")?,
                Instr::I32DivS | Instr::I64DivS => Self::bin_s(stack, "/", "div_s")?,
                Instr::I32DivU | Instr::I64DivU => Self::bin_s(stack, "/", "div_u")?,
                Instr::I32RemS | Instr::I64RemS => Self::bin_s(stack, "%", "rem_s")?,
                Instr::I32And | Instr::I64And => Self::bin_s(stack, "&", "and")?,
                Instr::I32Or | Instr::I64Or => Self::bin_s(stack, "|", "or")?,
                Instr::I32Xor | Instr::I64Xor => Self::bin_s(stack, "^", "xor")?,
                Instr::I32Shl | Instr::I64Shl => Self::bin_s(stack, "<<", "shl")?,
                Instr::I32ShrS | Instr::I64ShrS => Self::bin_s(stack, ">>", "shr_s")?,
                Instr::I32ShrU | Instr::I64ShrU => Self::bin_s(stack, ">>", "shr_u")?,
                Instr::I32RemU | Instr::I64RemU => Self::bin_s(stack, "%", "rem_u")?,
                Instr::I32Rotl => {
                    let b = Self::pop_s(stack, "rotl rhs")?;
                    let a = Self::pop_s(stack, "rotl lhs")?;
                    stack.push(format!("rotl({a}, {b})"));
                }
                Instr::I32Rotr => {
                    let b = Self::pop_s(stack, "rotr rhs")?;
                    let a = Self::pop_s(stack, "rotr lhs")?;
                    stack.push(format!("rotr({a}, {b})"));
                }
                Instr::I32Clz => {
                    let a = Self::pop_s(stack, "clz")?;
                    stack.push(format!("clz({a})"));
                }
                Instr::I32Ctz => {
                    let a = Self::pop_s(stack, "ctz")?;
                    stack.push(format!("ctz({a})"));
                }
                Instr::I32Popcnt => {
                    let a = Self::pop_s(stack, "popcnt")?;
                    stack.push(format!("popcnt({a})"));
                }
                Instr::F32Sqrt => {
                    let a = Self::pop_s(stack, "f32_sqrt")?;
                    stack.push(format!("sqrt({a})"));
                }
                Instr::F32Neg | Instr::F64Neg => {
                    let a = Self::pop_s(stack, "float_neg")?;
                    stack.push(format!("(-{a})"));
                }
                Instr::F32Abs | Instr::F64Abs => {
                    let a = Self::pop_s(stack, "float_abs")?;
                    stack.push(format!("abs({a})"));
                }
                Instr::F32Copysign => {
                    let b = Self::pop_s(stack, "f32_copysign rhs")?;
                    let a = Self::pop_s(stack, "f32_copysign lhs")?;
                    stack.push(format!("copysign({a}, {b})"));
                }
                Instr::F32Eq => Self::bin_s(stack, "==", "f32_eq")?,
                Instr::I32ReinterpretF32 => {
                    let a = Self::pop_s(stack, "i32_reinterpret_f32")?;
                    stack.push(format!("f32::to_bits({a}) as i32"));
                }
                Instr::F32ReinterpretI32 => {
                    let a = Self::pop_s(stack, "f32_reinterpret_i32")?;
                    stack.push(format!("f32::from_bits({a} as u32)"));
                }
                Instr::I32Eq | Instr::I64Eq => {
                    let b = Self::pop_s(stack, "eq rhs")?;
                    let a = Self::pop_s(stack, "eq lhs")?;
                    stack.push(match self.lang {
                        DecompileLang::Python => format!("int({a} == {b})"),
                        DecompileLang::Rust => format!("i32::from({a} == {b})"),
                        _ => format!("({a} == {b} ? 1 : 0)"),
                    });
                }
                Instr::I32Ne | Instr::I64Ne => {
                    let b = Self::pop_s(stack, "ne rhs")?;
                    let a = Self::pop_s(stack, "ne lhs")?;
                    stack.push(match self.lang {
                        DecompileLang::Python => format!("int({a} != {b})"),
                        DecompileLang::Rust => format!("i32::from({a} != {b})"),
                        _ => format!("({a} != {b} ? 1 : 0)"),
                    });
                }
                Instr::I32Eqz => {
                    let a = Self::pop_s(stack, "eqz")?;
                    stack.push(match self.lang {
                        DecompileLang::Python => format!("int({a} == 0)"),
                        DecompileLang::Rust => format!("i32::from({a} == 0)"),
                        _ => format!("({a} == 0 ? 1 : 0)"),
                    });
                }
                Instr::I32LtS
                | Instr::I32LtU
                | Instr::I64LtS
                | Instr::I64LtU
                | Instr::F32Lt
                | Instr::F64Lt => {
                    let b = Self::pop_s(stack, "lt rhs")?;
                    let a = Self::pop_s(stack, "lt lhs")?;
                    stack.push(match self.lang {
                        DecompileLang::Python => format!("int({a} < {b})"),
                        DecompileLang::Rust => format!("i32::from({a} < {b})"),
                        _ => format!("({a} < {b} ? 1 : 0)"),
                    });
                }
                Instr::I32GtS
                | Instr::I32GtU
                | Instr::I64GtS
                | Instr::I64GtU
                | Instr::F32Gt
                | Instr::F64Gt => {
                    let b = Self::pop_s(stack, "gt rhs")?;
                    let a = Self::pop_s(stack, "gt lhs")?;
                    stack.push(match self.lang {
                        DecompileLang::Python => format!("int({a} > {b})"),
                        DecompileLang::Rust => format!("i32::from({a} > {b})"),
                        _ => format!("({a} > {b} ? 1 : 0)"),
                    });
                }
                Instr::I32LeS | Instr::I32LeU | Instr::F32Le => {
                    let b = Self::pop_s(stack, "le rhs")?;
                    let a = Self::pop_s(stack, "le lhs")?;
                    stack.push(match self.lang {
                        DecompileLang::Python => format!("int({a} <= {b})"),
                        DecompileLang::Rust => format!("i32::from({a} <= {b})"),
                        _ => format!("({a} <= {b} ? 1 : 0)"),
                    });
                }
                Instr::I32GeS | Instr::I32GeU | Instr::F32Ge => {
                    let b = Self::pop_s(stack, "ge rhs")?;
                    let a = Self::pop_s(stack, "ge lhs")?;
                    stack.push(match self.lang {
                        DecompileLang::Python => format!("int({a} >= {b})"),
                        DecompileLang::Rust => format!("i32::from({a} >= {b})"),
                        _ => format!("({a} >= {b} ? 1 : 0)"),
                    });
                }
                Instr::I64ExtendI32S => {
                    let a = Self::pop_s(stack, "i64_extend_i32_s")?;
                    stack.push(match self.lang {
                        DecompileLang::Rust => format!("i64::from({a})"),
                        DecompileLang::C => format!("((int64_t)({a}))"),
                        DecompileLang::Python => format!("int({a})"),
                        DecompileLang::Expr => format!("i64({a})"),
                    });
                }
                Instr::I64ExtendI32U => {
                    let a = Self::pop_s(stack, "i64_extend_i32_u")?;
                    stack.push(match self.lang {
                        DecompileLang::Rust => format!("(({a} as u32) as i64)"),
                        DecompileLang::C => format!("((int64_t)(uint32_t)({a}))"),
                        DecompileLang::Python => format!("(({a}) & 0xffffffff)"),
                        DecompileLang::Expr => format!("u64({a})"),
                    });
                }
                Instr::I32WrapI64 => {
                    let a = Self::pop_s(stack, "i32_wrap_i64")?;
                    stack.push(match self.lang {
                        DecompileLang::Rust => format!("({a} as i32)"),
                        DecompileLang::C => format!("((int32_t)({a}))"),
                        DecompileLang::Python => format!("(({a}) & 0xffffffff)"),
                        DecompileLang::Expr => format!("i32({a})"),
                    });
                }
                Instr::F32ConvertI32S => {
                    let a = Self::pop_s(stack, "f32_convert_i32_s")?;
                    stack.push(match self.lang {
                        DecompileLang::Rust => format!("({a} as f32)"),
                        DecompileLang::C => format!("((float)({a}))"),
                        _ => format!("float({a})"),
                    });
                }
                Instr::I32TruncF32S => {
                    let a = Self::pop_s(stack, "i32_trunc_f32_s")?;
                    stack.push(match self.lang {
                        DecompileLang::Rust => format!("({a} as i32)"),
                        DecompileLang::C => format!("((int32_t)({a}))"),
                        _ => format!("int({a})"),
                    });
                }
                Instr::Select => {
                    let cond = Self::pop_s(stack, "select cond")?;
                    let f = Self::pop_s(stack, "select false")?;
                    let t = Self::pop_s(stack, "select true")?;
                    stack.push(match self.lang {
                        DecompileLang::Python => format!("({t} if ({cond}) != 0 else {f})"),
                        DecompileLang::Rust => {
                            format!("(if ({cond}) != 0 {{ {t} }} else {{ {f} }})")
                        }
                        _ => format!("(({cond}) != 0 ? {t} : {f})"),
                    });
                }
                Instr::Drop => {
                    let v = Self::pop_s(stack, "drop")?;
                    self.emit(indent, format!("/* drop {v} */{semi}"));
                }
                Instr::I32Load { offset } => {
                    let addr = Self::pop_s(stack, "i32_load")?;
                    let full_addr = if *offset == 0 {
                        addr
                    } else {
                        format!("({addr} + {offset})")
                    };
                    stack.push(format!("mem_load_i32(&mem, {full_addr})"));
                }
                Instr::I32Store { offset } => {
                    let val = Self::pop_s(stack, "i32_store val")?;
                    let addr = Self::pop_s(stack, "i32_store addr")?;
                    let full_addr = if *offset == 0 {
                        addr
                    } else {
                        format!("({addr} + {offset})")
                    };
                    self.emit(
                        indent,
                        format!("mem_store_i32(&mut mem, {full_addr}, {val}){semi}"),
                    );
                }
                Instr::F32Load { offset } => {
                    let addr = Self::pop_s(stack, "f32_load")?;
                    let full_addr = if *offset == 0 {
                        addr
                    } else {
                        format!("({addr} + {offset})")
                    };
                    stack.push(format!("mem_load_f32(&mem, {full_addr})"));
                }
                Instr::F32Store { offset } => {
                    let val = Self::pop_s(stack, "f32_store val")?;
                    let addr = Self::pop_s(stack, "f32_store addr")?;
                    let full_addr = if *offset == 0 {
                        addr
                    } else {
                        format!("({addr} + {offset})")
                    };
                    self.emit(
                        indent,
                        format!("mem_store_f32(&mut mem, {full_addr}, {val}){semi}"),
                    );
                }
                Instr::I64Load { offset } => {
                    let addr = Self::pop_s(stack, "i64_load")?;
                    let full_addr = if *offset == 0 {
                        addr
                    } else {
                        format!("({addr} + {offset})")
                    };
                    stack.push(format!("mem_load_i64(&mem, {full_addr})"));
                }
                Instr::I64Store { offset } => {
                    let val = Self::pop_s(stack, "i64_store val")?;
                    let addr = Self::pop_s(stack, "i64_store addr")?;
                    let full_addr = if *offset == 0 {
                        addr
                    } else {
                        format!("({addr} + {offset})")
                    };
                    self.emit(
                        indent,
                        format!("mem_store_i64(&mut mem, {full_addr}, {val}){semi}"),
                    );
                }
                Instr::F64Load { offset } => {
                    let addr = Self::pop_s(stack, "f64_load")?;
                    let full_addr = if *offset == 0 {
                        addr
                    } else {
                        format!("({addr} + {offset})")
                    };
                    stack.push(format!("mem_load_f64(&mem, {full_addr})"));
                }
                Instr::F64Store { offset } => {
                    let val = Self::pop_s(stack, "f64_store val")?;
                    let addr = Self::pop_s(stack, "f64_store addr")?;
                    let full_addr = if *offset == 0 {
                        addr
                    } else {
                        format!("({addr} + {offset})")
                    };
                    self.emit(
                        indent,
                        format!("mem_store_f64(&mut mem, {full_addr}, {val}){semi}"),
                    );
                }
                Instr::I32Load8U { offset } => {
                    let addr = Self::pop_s(stack, "i32_load8_u")?;
                    let full_addr = if *offset == 0 {
                        addr
                    } else {
                        format!("({addr} + {offset})")
                    };
                    stack.push(format!("mem_load_u8(&mem, {full_addr})"));
                }
                Instr::I32Store8 { offset } => {
                    let val = Self::pop_s(stack, "i32_store8 val")?;
                    let addr = Self::pop_s(stack, "i32_store8 addr")?;
                    let full_addr = if *offset == 0 {
                        addr
                    } else {
                        format!("({addr} + {offset})")
                    };
                    self.emit(
                        indent,
                        format!("mem_store_u8(&mut mem, {full_addr}, {val}){semi}"),
                    );
                }
                Instr::CallImport { index } => {
                    let imp = self.module.imports.get(*index as usize).ok_or(
                        DecompileError::Unsupported("call_import index out of range"),
                    )?;
                    let np = imp.sig.params.len();
                    let mut cargs = Vec::with_capacity(np);
                    for _ in 0..np {
                        cargs.push(Self::pop_s(stack, "call_import")?);
                    }
                    cargs.reverse();
                    let sym = match self.lang {
                        DecompileLang::Expr => format!("{}::{}", imp.module, imp.name),
                        _ => call_symbol_ident(&imp.module, &imp.name),
                    };
                    stack.push(format!("{sym}({})", cargs.join(", ")));
                }
                Instr::CallLocal { index } => {
                    let h = self
                        .module
                        .helpers
                        .get(*index as usize)
                        .ok_or(DecompileError::Unsupported("call_local index out of range"))?;
                    let np = h.sig.params.len();
                    let mut cargs = Vec::with_capacity(np);
                    for _ in 0..np {
                        cargs.push(Self::pop_s(stack, "call_local")?);
                    }
                    cargs.reverse();
                    stack.push(format!("helper_{index}({})", cargs.join(", ")));
                }
                Instr::Block { result, body } => {
                    let lid = self.next_label;
                    self.next_label += 1;
                    self.frames.push(ImpFrame {
                        is_loop: false,
                        depth_id: lid,
                    });
                    if result.is_some() {
                        let tmp = format!("v{}", self.next_tmp);
                        self.next_tmp += 1;
                        if matches!(self.lang, DecompileLang::Rust) {
                            self.emit(indent, format!("let {tmp} = 'blk{lid}: {{"));
                            let mut inner = Vec::new();
                            self.emit_instrs(body, &mut inner, indent + 1, false)?;
                            if let Some(res) = inner.pop() {
                                self.emit(indent + 1, res);
                            }
                            self.emit(indent, "};");
                        } else {
                            let mut inner = Vec::new();
                            self.emit_instrs(body, &mut inner, indent, false)?;
                            let res = inner.pop().unwrap_or_else(|| "0".into());
                            self.emit(indent, format!("{tmp} = {res}{semi}"));
                        }
                        stack.push(tmp);
                    } else {
                        match self.lang {
                            DecompileLang::Rust | DecompileLang::Expr => {
                                self.emit(indent, format!("'blk{lid}: {{ loop {{"));
                                self.emit_instrs(body, stack, indent + 1, false)?;
                                self.emit(indent, "break; } }");
                            }
                            DecompileLang::C => {
                                self.emit(indent, "{");
                                self.emit_instrs(body, stack, indent + 1, false)?;
                                self.emit(indent, "}");
                            }
                            DecompileLang::Python => {
                                self.emit_instrs(body, stack, indent, false)?;
                            }
                        }
                    }
                    self.frames.pop();
                }
                Instr::Loop { result: _, body } => {
                    let lid = self.next_label;
                    self.next_label += 1;
                    self.frames.push(ImpFrame {
                        is_loop: true,
                        depth_id: lid,
                    });
                    match self.lang {
                        DecompileLang::Rust | DecompileLang::Expr => {
                            self.emit(indent, format!("'blk{lid}: loop {{"));
                            self.emit_instrs(body, stack, indent + 1, false)?;
                            self.emit(indent + 1, format!("break 'blk{lid};"));
                            self.emit(indent, "}");
                        }
                        DecompileLang::C => {
                            self.emit(indent, "while (1) {");
                            self.emit_instrs(body, stack, indent + 1, false)?;
                            self.emit(indent + 1, "break;");
                            self.emit(indent, "}");
                        }
                        DecompileLang::Python => {
                            self.emit(indent, "while True:");
                            self.emit_instrs(body, stack, indent + 1, false)?;
                            self.emit(indent + 1, "break");
                        }
                    }
                    self.frames.pop();
                }
                Instr::IfElse {
                    result,
                    then_body,
                    else_body,
                } => {
                    let cond = Self::pop_s(stack, "if_else cond")?;
                    let res_var = result.map(|ty| {
                        let tmp = format!("v{}", self.next_tmp);
                        self.next_tmp += 1;
                        if matches!(self.lang, DecompileLang::Rust) {
                            self.emit(
                                indent,
                                format!("let mut {tmp}: {};", imp_ty_name(ty, self.lang)),
                            );
                        } else if matches!(self.lang, DecompileLang::C) {
                            self.emit(indent, format!("{} {tmp};", imp_ty_name(ty, self.lang)));
                        }
                        tmp
                    });
                    let lid = self.next_label;
                    self.next_label += 1;
                    self.frames.push(ImpFrame {
                        is_loop: false,
                        depth_id: lid,
                    });
                    if self.lang == DecompileLang::Python {
                        self.emit(indent, format!("if ({cond}) != 0:"));
                        let mut ts = Vec::new();
                        self.emit_instrs(then_body, &mut ts, indent + 1, false)?;
                        if let (Some(ref var), Some(val)) = (&res_var, ts.pop()) {
                            self.emit(indent + 1, format!("{var} = {val}"));
                        } else if then_body.is_empty() {
                            self.emit(indent + 1, "pass");
                        }
                        if !else_body.is_empty() {
                            self.emit(indent, "else:");
                            let mut es = Vec::new();
                            self.emit_instrs(else_body, &mut es, indent + 1, false)?;
                            if let (Some(ref var), Some(val)) = (&res_var, es.pop()) {
                                self.emit(indent + 1, format!("{var} = {val}"));
                            }
                        }
                    } else {
                        self.emit(indent, format!("if ({cond}) != 0 {{"));
                        let mut ts = Vec::new();
                        self.emit_instrs(then_body, &mut ts, indent + 1, false)?;
                        if let (Some(ref var), Some(val)) = (&res_var, ts.pop()) {
                            self.emit(indent + 1, format!("{var} = {val};"));
                        }
                        if !else_body.is_empty() {
                            self.emit(indent, "} else {");
                            let mut es = Vec::new();
                            self.emit_instrs(else_body, &mut es, indent + 1, false)?;
                            if let (Some(ref var), Some(val)) = (&res_var, es.pop()) {
                                self.emit(indent + 1, format!("{var} = {val};"));
                            }
                        }
                        self.emit(indent, "}");
                    }
                    self.frames.pop();
                    if let Some(var) = res_var {
                        stack.push(var);
                    }
                }
                Instr::Br { depth } => {
                    self.emit_jump(indent, *depth, None);
                }
                Instr::BrIf { depth } => {
                    let cond = Self::pop_s(stack, "br_if cond")?;
                    self.emit_jump(indent, *depth, Some(&cond));
                }
                Instr::Return => {
                    if is_fn_body {
                        if let Some(v) = stack.pop() {
                            self.emit(indent, format!("return {v}{semi}"));
                        }
                        break;
                    }
                }
            }
        }
        Ok(())
    }
}

fn decompile_imperative(module: &Module, lang: DecompileLang) -> Result<String, DecompileError> {
    let mut ctx = ImpCtx {
        module: module.clone(),
        n_params: module.func.sig.params.len(),
        lang,
        lines: Vec::new(),
        frames: Vec::new(),
        next_tmp: 0,
        next_label: 0,
    };
    let render_fn =
        |ctx: &mut ImpCtx, name: &str, func: &crate::ast::Func| -> Result<(), DecompileError> {
            ctx.n_params = func.sig.params.len();
            let params = format_param_sig(&func.sig.params, lang);
            let ret_ty = imp_ty_name(
                func.sig.results.first().copied().unwrap_or(ValType::I32),
                lang,
            );
            match lang {
                DecompileLang::Rust | DecompileLang::Expr => {
                    ctx.emit(0, format!("pub fn {name}({params}) -> {ret_ty} {{"));
                }
                DecompileLang::Python => {
                    ctx.emit(0, format!("def {name}({params}) -> {ret_ty}:"));
                }
                DecompileLang::C => {
                    ctx.emit(0, format!("{ret_ty} {name}({params}) {{"));
                }
            }
            for (i, lty) in func.locals.iter().enumerate() {
                let lname = format!("l{i}");
                let init = match lty {
                    ValType::F32 | ValType::F64 => "0.0",
                    _ => "0",
                };
                match lang {
                    DecompileLang::Rust | DecompileLang::Expr => {
                        ctx.emit(
                            1,
                            format!("let mut {lname}: {} = {init};", imp_ty_name(*lty, lang)),
                        );
                    }
                    DecompileLang::Python => ctx.emit(1, format!("{lname} = {init}")),
                    DecompileLang::C => {
                        ctx.emit(1, format!("{} {lname} = {init};", imp_ty_name(*lty, lang)));
                    }
                }
            }
            let mut stack = Vec::new();
            ctx.emit_instrs(&func.body, &mut stack, 1, true)?;
            if !matches!(lang, DecompileLang::Python) {
                ctx.emit(0, "}");
            }
            Ok(())
        };

    for (i, h) in module.helpers.iter().enumerate() {
        render_fn(&mut ctx, &format!("helper_{i}"), h)?;
    }
    render_fn(&mut ctx, &module.export_name, &module.func)?;
    Ok(ctx.lines.join("\n"))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::ast::{Func, FuncSig, PROGRAM_IR_VERSION};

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

    #[test]
    fn decompiles_expressions_and_selects() {
        let add = make_mod(
            2,
            vec![
                Instr::LocalGet { index: 0 },
                Instr::LocalGet { index: 1 },
                Instr::I32Add,
                Instr::Return,
            ],
        );
        assert_eq!(
            decompile_module(&add, DecompileLang::Expr).unwrap(),
            "a + b"
        );
        assert!(decompile_module(&add, DecompileLang::Rust)
            .unwrap()
            .contains("a.wrapping_add(b)"));
        assert!(decompile_module(&add, DecompileLang::Python)
            .unwrap()
            .contains("return a + b"));

        let abs = make_mod(
            1,
            vec![
                Instr::I32Const { value: 99 },
                Instr::Drop,
                Instr::I32Const { value: 0 },
                Instr::LocalGet { index: 0 },
                Instr::I32Sub,
                Instr::LocalGet { index: 0 },
                Instr::LocalGet { index: 0 },
                Instr::I32Const { value: 0 },
                Instr::I32LtS,
                Instr::Select,
                Instr::Return,
            ],
        );
        assert_eq!(
            decompile_module(&abs, DecompileLang::Expr).unwrap(),
            "a < 0 ? (0 - a) : a"
        );
        assert!(decompile_module(&abs, DecompileLang::C)
            .unwrap()
            .contains("int32_t run(int32_t a)"));

        let mut linked = make_mod(
            2,
            vec![
                Instr::LocalGet { index: 0 },
                Instr::LocalGet { index: 1 },
                Instr::I32Xor,
                Instr::CallImport { index: 0 },
                Instr::Return,
            ],
        );
        linked.imports.push(crate::ast::ImportDecl {
            module: "std.bits".into(),
            name: "popcnt".into(),
            sig: FuncSig {
                params: vec![ValType::I32],
                results: vec![ValType::I32],
            },
        });
        assert_eq!(
            decompile_module(&linked, DecompileLang::Expr).unwrap(),
            "std.bits::popcnt(a ^ b)"
        );
        assert!(decompile_module(&linked, DecompileLang::Rust)
            .unwrap()
            .contains("std_bits_popcnt(a ^ b)"));
    }

    #[test]
    fn decompiles_structured_loop_memory_and_i64_modules() {
        let sum_mem = Module {
            program_ir_version: PROGRAM_IR_VERSION,
            export_name: "sum_mem".into(),
            imports: vec![],
            memory_pages: Some(1),
            helpers: vec![],
            func: Func {
                sig: FuncSig {
                    params: vec![ValType::I32],
                    results: vec![ValType::I32],
                },
                locals: vec![ValType::I32, ValType::I32],
                body: vec![
                    Instr::I32Const { value: 0 },
                    Instr::LocalSet { index: 1 },
                    Instr::I32Const { value: 0 },
                    Instr::LocalSet { index: 2 },
                    Instr::Loop {
                        result: None,
                        body: vec![
                            Instr::LocalGet { index: 2 },
                            Instr::LocalGet { index: 1 },
                            Instr::I32Const { value: 2 },
                            Instr::I32Shl,
                            Instr::I32Load { offset: 0 },
                            Instr::I32Add,
                            Instr::LocalSet { index: 2 },
                            Instr::LocalGet { index: 1 },
                            Instr::I32Const { value: 1 },
                            Instr::I32Add,
                            Instr::LocalSet { index: 1 },
                            Instr::LocalGet { index: 1 },
                            Instr::LocalGet { index: 0 },
                            Instr::I32LtS,
                            Instr::BrIf { depth: 0 },
                        ],
                    },
                    Instr::LocalGet { index: 2 },
                    Instr::Return,
                ],
            },
        };
        let rust_code = decompile_module(&sum_mem, DecompileLang::Rust).unwrap();
        assert!(rust_code.contains("loop {"));
        assert!(rust_code.contains("mem_load_i32"));
        assert!(rust_code.contains("continue 'blk"));
        let py_code = decompile_module(&sum_mem, DecompileLang::Python).unwrap();
        assert!(py_code.contains("while True:"));

        let i64_mod = Module {
            program_ir_version: PROGRAM_IR_VERSION,
            export_name: "mul64".into(),
            imports: vec![],
            memory_pages: None,
            helpers: vec![],
            func: Func {
                sig: FuncSig {
                    params: vec![ValType::I64, ValType::I64],
                    results: vec![ValType::I64],
                },
                locals: vec![],
                body: vec![
                    Instr::LocalGet { index: 0 },
                    Instr::LocalGet { index: 1 },
                    Instr::I64Add,
                    Instr::Return,
                ],
            },
        };
        let c_code = decompile_module(&i64_mod, DecompileLang::C).unwrap();
        assert!(c_code.contains("int64_t mul64(int64_t a, int64_t b)"));
    }
}
