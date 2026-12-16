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
    Eq,
    LtS,
    GtS,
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
            Instr::I32Eq => push_bin(&mut stack, BinOp::Eq)?,
            Instr::I32LtS => push_bin(&mut stack, BinOp::LtS)?,
            Instr::I32GtS => push_bin(&mut stack, BinOp::GtS)?,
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
    Ok(stack.pop().unwrap())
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
        Expr::Eqz(_) | Expr::Bin(BinOp::Eq | BinOp::LtS | BinOp::GtS, _, _)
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
                    Expr::Bin(BinOp::LtS, x, y) => {
                        format!("{} < {}", render_c_expr(x, false), render_c_expr(y, false))
                    }
                    Expr::Bin(BinOp::GtS, x, y) => {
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
                BinOp::And => wrap(format!("{ls} & {rs}")),
                BinOp::Or => wrap(format!("{ls} | {rs}")),
                BinOp::Xor => wrap(format!("{ls} ^ {rs}")),
                BinOp::Eq => format!("i32::from({ls} == {rs})"),
                BinOp::LtS => format!("i32::from({ls} < {rs})"),
                BinOp::GtS => format!("i32::from({ls} > {rs})"),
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
                BinOp::Eq => format!("int({ls} == {rs})"),
                BinOp::LtS => format!("int({ls} < {rs})"),
                BinOp::GtS => format!("int({ls} > {rs})"),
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
                BinOp::ShrS => ">>",
                BinOp::Eq => "==",
                BinOp::LtS => "<",
                BinOp::GtS => ">",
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
                    Expr::Bin(BinOp::LtS, x, y) => {
                        format!(
                            "{} < {}",
                            render_c_fn_expr(x, false),
                            render_c_fn_expr(y, false)
                        )
                    }
                    Expr::Bin(BinOp::GtS, x, y) => {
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

/// Decompile a validated `i32` Program IR [`Module`] into a clean human-readable view.
pub fn decompile_module(module: &Module, lang: DecompileLang) -> Result<String, DecompileError> {
    let expr = module_to_expr(module)?;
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
}
