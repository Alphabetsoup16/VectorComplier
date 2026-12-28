use crate::ast::{Func, FuncSig, ImportDecl, Instr, Module, ValType, PROGRAM_IR_VERSION};
use crate::limits::{
    MAX_BODY_INSTRS, MAX_CONTROL_DEPTH, MAX_DECLARED_LOCALS, MAX_EXPORT_NAME_LEN, MAX_HELPERS,
    MAX_IMPORTS, MAX_IMPORT_NAME_LEN, MAX_MEMORY_PAGES, MAX_PARAMS,
};
use crate::metrics::instr_tree_node_count;
use std::collections::HashSet;
use thiserror::Error;

#[derive(Debug, Error, PartialEq)]
pub enum ValidationError {
    #[error("unsupported program_ir_version: {0} (expected {1})")]
    UnsupportedVersion(u32, u32),
    #[error("export_name must be non-empty")]
    EmptyExportName,
    #[error("export_name length {len} exceeds maximum {max}")]
    ExportNameTooLong { len: usize, max: usize },
    #[error("parameter count {count} exceeds maximum {max}")]
    TooManyParams { count: usize, max: usize },
    #[error("declared local count {count} exceeds maximum {max}")]
    TooManyDeclaredLocals { count: usize, max: usize },
    #[error("function body instruction count {count} exceeds maximum {max}")]
    BodyTooLarge { count: usize, max: usize },
    #[error("v2 requires exactly one exported result type")]
    BadResultArity,
    #[error("local index {index} out of range (locals {total})")]
    LocalOob { index: u32, total: u32 },
    #[error("import count {count} exceeds maximum {max}")]
    TooManyImports { count: usize, max: usize },
    #[error("invalid import declaration at index {index}: {reason}")]
    InvalidImport { index: usize, reason: String },
    #[error("duplicate import `{module}::{name}`")]
    DuplicateImport { module: String, name: String },
    #[error("call_import index {index} out of range (imports {total})")]
    ImportOob { index: u32, total: u32 },
    #[error("memory_pages {pages} invalid (must be 1..={max})")]
    MemoryTooLarge { pages: u32, max: u32 },
    #[error("instruction requires declared module memory_pages")]
    MemoryRequired,
    #[error("branch depth {depth} exceeds enclosing control frame depth ({max})")]
    BranchDepthOob { depth: u32, max: usize },
    #[error("helper function count {count} exceeds maximum {max}")]
    TooManyHelpers { count: usize, max: usize },
    #[error("call_local index {index} out of range (available helpers {total})")]
    CallLocalOob { index: u32, total: u32 },
    #[error("stack underflow before {instr:?}")]
    StackUnderflow { instr: Instr },
    #[error("stack has {depth} values before return, expected {expected}")]
    BadReturnStack { depth: usize, expected: usize },
    #[error("stack type mismatch before {instr:?}: expected {expected:?}, found {actual:?}")]
    StackTypeMismatch {
        expected: ValType,
        actual: ValType,
        instr: Instr,
    },
    #[error("`return` is only allowed as the final function instruction")]
    ReturnInsideNestedControl,
    #[error("control nesting exceeds maximum depth ({max})")]
    ControlNestingTooDeep { max: usize },
    #[error("`if_else` branches leave mismatched stacks")]
    BranchStackMismatch,
    #[error(
        "`block` stack mismatch: entered at height {enter_len}, left at {leave_len}, expected delta {expected_delta}"
    )]
    InvalidBlockStack {
        enter_len: usize,
        leave_len: usize,
        expected_delta: usize,
    },
    #[error("function body must end with return")]
    MissingReturn,
}

fn stack_pop(
    stack: &mut Vec<ValType>,
    want: ValType,
    instr: &Instr,
) -> Result<(), ValidationError> {
    let got = stack.pop().ok_or_else(|| ValidationError::StackUnderflow {
        instr: instr.clone(),
    })?;
    if got != want {
        return Err(ValidationError::StackTypeMismatch {
            expected: want,
            actual: got,
            instr: instr.clone(),
        });
    }
    Ok(())
}

pub fn validate_module(module: &Module) -> Result<(), ValidationError> {
    if module.program_ir_version != PROGRAM_IR_VERSION {
        return Err(ValidationError::UnsupportedVersion(
            module.program_ir_version,
            PROGRAM_IR_VERSION,
        ));
    }
    if module.export_name.trim().is_empty() {
        return Err(ValidationError::EmptyExportName);
    }
    if module.export_name.len() > MAX_EXPORT_NAME_LEN {
        return Err(ValidationError::ExportNameTooLong {
            len: module.export_name.len(),
            max: MAX_EXPORT_NAME_LEN,
        });
    }

    let n = instr_tree_node_count(&module.func.body);
    if n > MAX_BODY_INSTRS {
        return Err(ValidationError::BodyTooLarge {
            count: n,
            max: MAX_BODY_INSTRS,
        });
    }

    if let Some(pages) = module.memory_pages {
        if pages == 0 || pages > MAX_MEMORY_PAGES {
            return Err(ValidationError::MemoryTooLarge {
                pages,
                max: MAX_MEMORY_PAGES,
            });
        }
    }

    validate_imports(&module.imports)?;
    if module.helpers.len() > MAX_HELPERS {
        return Err(ValidationError::TooManyHelpers {
            count: module.helpers.len(),
            max: MAX_HELPERS,
        });
    }
    for (idx, helper) in module.helpers.iter().enumerate() {
        let hn = instr_tree_node_count(&helper.body);
        if hn > MAX_BODY_INSTRS {
            return Err(ValidationError::BodyTooLarge {
                count: hn,
                max: MAX_BODY_INSTRS,
            });
        }
        // Strict DAG invariant: helper `idx` may only call helpers with index `< idx`.
        validate_func_with_ctx(
            &module.imports,
            &module.helpers[..idx],
            module.memory_pages.is_some(),
            &helper.sig,
            &helper.locals,
            &helper.body,
        )?;
    }
    validate_func_with_ctx(
        &module.imports,
        &module.helpers,
        module.memory_pages.is_some(),
        &module.func.sig,
        &module.func.locals,
        &module.func.body,
    )?;

    Ok(())
}

#[derive(Clone, Copy, Debug)]
struct ControlFrame {
    base_len: usize,
    label_ty: Option<ValType>,
}

fn validate_imports(imports: &[ImportDecl]) -> Result<(), ValidationError> {
    if imports.len() > MAX_IMPORTS {
        return Err(ValidationError::TooManyImports {
            count: imports.len(),
            max: MAX_IMPORTS,
        });
    }
    let mut seen: HashSet<(&str, &str)> = HashSet::with_capacity(imports.len());
    for (index, imp) in imports.iter().enumerate() {
        if imp.module.trim().is_empty() {
            return Err(ValidationError::InvalidImport {
                index,
                reason: "module name must be non-empty".into(),
            });
        }
        if imp.module.len() > MAX_IMPORT_NAME_LEN {
            return Err(ValidationError::InvalidImport {
                index,
                reason: format!("module name exceeds {MAX_IMPORT_NAME_LEN} bytes"),
            });
        }
        if imp.name.trim().is_empty() {
            return Err(ValidationError::InvalidImport {
                index,
                reason: "symbol name must be non-empty".into(),
            });
        }
        if imp.name.len() > MAX_IMPORT_NAME_LEN {
            return Err(ValidationError::InvalidImport {
                index,
                reason: format!("symbol name exceeds {MAX_IMPORT_NAME_LEN} bytes"),
            });
        }
        if imp.sig.params.len() > MAX_PARAMS {
            return Err(ValidationError::InvalidImport {
                index,
                reason: format!(
                    "param count {} exceeds maximum {MAX_PARAMS}",
                    imp.sig.params.len()
                ),
            });
        }
        if imp.sig.results.len() != 1 {
            return Err(ValidationError::InvalidImport {
                index,
                reason: format!(
                    "expected exactly 1 result type, got {}",
                    imp.sig.results.len()
                ),
            });
        }
        if !seen.insert((imp.module.as_str(), imp.name.as_str())) {
            return Err(ValidationError::DuplicateImport {
                module: imp.module.clone(),
                name: imp.name.clone(),
            });
        }
    }
    Ok(())
}

pub fn validate_func(
    sig: &FuncSig,
    locals_decl: &[ValType],
    body: &[Instr],
) -> Result<(), ValidationError> {
    validate_func_with_imports(&[], sig, locals_decl, body)
}

pub fn validate_func_with_imports(
    imports: &[ImportDecl],
    sig: &FuncSig,
    locals_decl: &[ValType],
    body: &[Instr],
) -> Result<(), ValidationError> {
    validate_func_with_ctx(imports, &[], false, sig, locals_decl, body)
}

fn validate_func_with_ctx(
    imports: &[ImportDecl],
    helpers: &[Func],
    has_memory: bool,
    sig: &FuncSig,
    locals_decl: &[ValType],
    body: &[Instr],
) -> Result<(), ValidationError> {
    if sig.params.len() > MAX_PARAMS {
        return Err(ValidationError::TooManyParams {
            count: sig.params.len(),
            max: MAX_PARAMS,
        });
    }
    if locals_decl.len() > MAX_DECLARED_LOCALS {
        return Err(ValidationError::TooManyDeclaredLocals {
            count: locals_decl.len(),
            max: MAX_DECLARED_LOCALS,
        });
    }

    if sig.results.len() != 1 {
        return Err(ValidationError::BadResultArity);
    }

    let total_locals = sig.params.len() as u32 + locals_decl.len() as u32;

    let Some(last_instr) = body.last() else {
        return Err(ValidationError::MissingReturn);
    };
    if !matches!(last_instr, Instr::Return) {
        return Err(ValidationError::MissingReturn);
    }

    let mut stack: Vec<ValType> = Vec::new();
    let mut frames: Vec<ControlFrame> = Vec::new();
    let _reachable = validate_instr_list(
        &body[..body.len() - 1],
        &mut stack,
        &mut frames,
        imports,
        helpers,
        has_memory,
        sig,
        locals_decl,
        total_locals,
        0,
    )?;

    let ret_ty = sig.results[0];
    if stack.len() != 1 {
        return Err(ValidationError::BadReturnStack {
            depth: stack.len(),
            expected: 1,
        });
    }
    stack_pop(&mut stack, ret_ty, last_instr)?;
    if !stack.is_empty() {
        return Err(ValidationError::BadReturnStack {
            depth: stack.len(),
            expected: 0,
        });
    }
    Ok(())
}

#[allow(clippy::too_many_arguments, clippy::too_many_lines)]
fn validate_instr_list(
    instrs: &[Instr],
    stack: &mut Vec<ValType>,
    frames: &mut Vec<ControlFrame>,
    imports: &[ImportDecl],
    helpers: &[Func],
    has_memory: bool,
    sig: &FuncSig,
    locals_decl: &[ValType],
    total_locals: u32,
    depth: usize,
) -> Result<bool, ValidationError> {
    if depth > MAX_CONTROL_DEPTH {
        return Err(ValidationError::ControlNestingTooDeep {
            max: MAX_CONTROL_DEPTH,
        });
    }

    let mut reachable = true;
    for instr in instrs {
        match instr {
            Instr::Return => return Err(ValidationError::ReturnInsideNestedControl),
            Instr::Block { result, body } => {
                if depth >= MAX_CONTROL_DEPTH {
                    return Err(ValidationError::ControlNestingTooDeep {
                        max: MAX_CONTROL_DEPTH,
                    });
                }
                let enter_len = stack.len();
                frames.push(ControlFrame {
                    base_len: enter_len,
                    label_ty: *result,
                });
                let res = validate_instr_list(
                    body,
                    stack,
                    frames,
                    imports,
                    helpers,
                    has_memory,
                    sig,
                    locals_decl,
                    total_locals,
                    depth + 1,
                );
                frames.pop();
                let body_reachable = res?;
                let expected_delta = usize::from(result.is_some());
                if body_reachable {
                    let leave_len = stack.len();
                    if leave_len != enter_len + expected_delta {
                        return Err(ValidationError::InvalidBlockStack {
                            enter_len,
                            leave_len,
                            expected_delta,
                        });
                    }
                    if let Some(t) = result {
                        match stack.last() {
                            Some(top) if top == t => {}
                            Some(actual) => {
                                return Err(ValidationError::StackTypeMismatch {
                                    expected: *t,
                                    actual: *actual,
                                    instr: instr.clone(),
                                });
                            }
                            None => {
                                return Err(ValidationError::StackUnderflow {
                                    instr: instr.clone(),
                                });
                            }
                        }
                    }
                } else {
                    stack.truncate(enter_len);
                    if let Some(t) = result {
                        stack.push(*t);
                    }
                }
            }
            Instr::Loop { result, body } => {
                if depth >= MAX_CONTROL_DEPTH {
                    return Err(ValidationError::ControlNestingTooDeep {
                        max: MAX_CONTROL_DEPTH,
                    });
                }
                let enter_len = stack.len();
                // Loop branch target always jumps to loop start with label arity 0.
                frames.push(ControlFrame {
                    base_len: enter_len,
                    label_ty: None,
                });
                let res = validate_instr_list(
                    body,
                    stack,
                    frames,
                    imports,
                    helpers,
                    has_memory,
                    sig,
                    locals_decl,
                    total_locals,
                    depth + 1,
                );
                frames.pop();
                let body_reachable = res?;
                let expected_delta = usize::from(result.is_some());
                if body_reachable {
                    let leave_len = stack.len();
                    if leave_len != enter_len + expected_delta {
                        return Err(ValidationError::InvalidBlockStack {
                            enter_len,
                            leave_len,
                            expected_delta,
                        });
                    }
                    if let Some(t) = result {
                        match stack.last() {
                            Some(top) if top == t => {}
                            Some(actual) => {
                                return Err(ValidationError::StackTypeMismatch {
                                    expected: *t,
                                    actual: *actual,
                                    instr: instr.clone(),
                                });
                            }
                            None => {
                                return Err(ValidationError::StackUnderflow {
                                    instr: instr.clone(),
                                });
                            }
                        }
                    }
                } else {
                    stack.truncate(enter_len);
                    if let Some(t) = result {
                        stack.push(*t);
                    }
                }
            }
            Instr::Br { depth: br_depth } => {
                let Some(idx) = frames.len().checked_sub(1 + (*br_depth as usize)) else {
                    return Err(ValidationError::BranchDepthOob {
                        depth: *br_depth,
                        max: frames.len(),
                    });
                };
                let target = frames[idx];
                if let Some(t) = target.label_ty {
                    match stack.last() {
                        Some(top) if *top == t => {}
                        Some(actual) => {
                            return Err(ValidationError::StackTypeMismatch {
                                expected: t,
                                actual: *actual,
                                instr: instr.clone(),
                            });
                        }
                        None => {
                            return Err(ValidationError::StackUnderflow {
                                instr: instr.clone(),
                            });
                        }
                    }
                } else if stack.len() < target.base_len {
                    return Err(ValidationError::StackUnderflow {
                        instr: instr.clone(),
                    });
                }
                reachable = false;
                break;
            }
            Instr::BrIf { depth: br_depth } => {
                stack_pop(stack, ValType::I32, instr)?;
                let Some(idx) = frames.len().checked_sub(1 + (*br_depth as usize)) else {
                    return Err(ValidationError::BranchDepthOob {
                        depth: *br_depth,
                        max: frames.len(),
                    });
                };
                let target = frames[idx];
                if let Some(t) = target.label_ty {
                    match stack.last() {
                        Some(top) if *top == t => {}
                        Some(actual) => {
                            return Err(ValidationError::StackTypeMismatch {
                                expected: t,
                                actual: *actual,
                                instr: instr.clone(),
                            });
                        }
                        None => {
                            return Err(ValidationError::StackUnderflow {
                                instr: instr.clone(),
                            });
                        }
                    }
                }
            }
            Instr::IfElse {
                result,
                then_body,
                else_body,
            } => {
                if depth >= MAX_CONTROL_DEPTH {
                    return Err(ValidationError::ControlNestingTooDeep {
                        max: MAX_CONTROL_DEPTH,
                    });
                }
                stack_pop(stack, ValType::I32, instr)?;
                let base_len = stack.len();
                frames.push(ControlFrame {
                    base_len,
                    label_ty: *result,
                });
                let mut then_stack = stack.clone();
                let then_res = validate_instr_list(
                    then_body,
                    &mut then_stack,
                    frames,
                    imports,
                    helpers,
                    has_memory,
                    sig,
                    locals_decl,
                    total_locals,
                    depth + 1,
                );
                let mut else_stack = stack.clone();
                let else_res = if then_res.is_ok() {
                    validate_instr_list(
                        else_body,
                        &mut else_stack,
                        frames,
                        imports,
                        helpers,
                        has_memory,
                        sig,
                        locals_decl,
                        total_locals,
                        depth + 1,
                    )
                } else {
                    Ok(false)
                };
                frames.pop();
                let then_reach = then_res?;
                let else_reach = else_res?;
                let expected_len = base_len + usize::from(result.is_some());
                let check_branch = |bs: &[ValType]| -> Result<(), ValidationError> {
                    if bs.len() != expected_len {
                        return Err(ValidationError::BranchStackMismatch);
                    }
                    if let Some(t) = result {
                        match bs.last() {
                            Some(top) if top == t => {}
                            Some(actual) => {
                                return Err(ValidationError::StackTypeMismatch {
                                    expected: *t,
                                    actual: *actual,
                                    instr: instr.clone(),
                                });
                            }
                            None => return Err(ValidationError::BranchStackMismatch),
                        }
                    }
                    Ok(())
                };
                match (then_reach, else_reach) {
                    (true, true) => {
                        if then_stack != else_stack {
                            return Err(ValidationError::BranchStackMismatch);
                        }
                        check_branch(&then_stack)?;
                        *stack = then_stack;
                    }
                    (true, false) => {
                        check_branch(&then_stack)?;
                        *stack = then_stack;
                    }
                    (false, true) => {
                        check_branch(&else_stack)?;
                        *stack = else_stack;
                    }
                    (false, false) => {
                        stack.truncate(base_len);
                        if let Some(t) = result {
                            stack.push(*t);
                        }
                        reachable = false;
                        break;
                    }
                }
            }
            Instr::I32Const { .. } => stack.push(ValType::I32),
            Instr::I64Const { .. } => stack.push(ValType::I64),
            Instr::F32Const { .. } => stack.push(ValType::F32),
            Instr::F64Const { .. } => stack.push(ValType::F64),
            Instr::I32Add
            | Instr::I32Sub
            | Instr::I32Mul
            | Instr::I32And
            | Instr::I32Or
            | Instr::I32Xor
            | Instr::I32Shl
            | Instr::I32ShrS
            | Instr::I32ShrU
            | Instr::I32DivS
            | Instr::I32DivU
            | Instr::I32RemS
            | Instr::I32RemU
            | Instr::I32Rotl
            | Instr::I32Rotr
            | Instr::I32Eq
            | Instr::I32Ne
            | Instr::I32LtS
            | Instr::I32LtU
            | Instr::I32GtS
            | Instr::I32GtU
            | Instr::I32LeS
            | Instr::I32LeU
            | Instr::I32GeS
            | Instr::I32GeU => {
                stack_pop(stack, ValType::I32, instr)?;
                stack_pop(stack, ValType::I32, instr)?;
                stack.push(ValType::I32);
            }
            Instr::Select => {
                stack_pop(stack, ValType::I32, instr)?;
                let val2 = stack.pop().ok_or_else(|| ValidationError::StackUnderflow {
                    instr: instr.clone(),
                })?;
                let val1 = stack.pop().ok_or_else(|| ValidationError::StackUnderflow {
                    instr: instr.clone(),
                })?;
                if val1 != val2 {
                    return Err(ValidationError::StackTypeMismatch {
                        expected: val2,
                        actual: val1,
                        instr: instr.clone(),
                    });
                }
                stack.push(val1);
            }
            Instr::I32Eqz | Instr::I32Clz | Instr::I32Ctz | Instr::I32Popcnt => {
                stack_pop(stack, ValType::I32, instr)?;
                stack.push(ValType::I32);
            }
            Instr::I32TruncF32S | Instr::I32ReinterpretF32 => {
                stack_pop(stack, ValType::F32, instr)?;
                stack.push(ValType::I32);
            }
            Instr::F32ConvertI32S | Instr::F32ReinterpretI32 => {
                stack_pop(stack, ValType::I32, instr)?;
                stack.push(ValType::F32);
            }
            Instr::I64ExtendI32S | Instr::I64ExtendI32U => {
                stack_pop(stack, ValType::I32, instr)?;
                stack.push(ValType::I64);
            }
            Instr::I32WrapI64 => {
                stack_pop(stack, ValType::I64, instr)?;
                stack.push(ValType::I32);
            }
            Instr::I64Add
            | Instr::I64Sub
            | Instr::I64Mul
            | Instr::I64DivS
            | Instr::I64DivU
            | Instr::I64RemS
            | Instr::I64RemU
            | Instr::I64And
            | Instr::I64Or
            | Instr::I64Xor
            | Instr::I64Shl
            | Instr::I64ShrS
            | Instr::I64ShrU => {
                stack_pop(stack, ValType::I64, instr)?;
                stack_pop(stack, ValType::I64, instr)?;
                stack.push(ValType::I64);
            }
            Instr::I64Eq
            | Instr::I64Ne
            | Instr::I64LtS
            | Instr::I64LtU
            | Instr::I64GtS
            | Instr::I64GtU => {
                stack_pop(stack, ValType::I64, instr)?;
                stack_pop(stack, ValType::I64, instr)?;
                stack.push(ValType::I32);
            }
            Instr::I32Load { .. } | Instr::I32Load8U { .. } => {
                if !has_memory {
                    return Err(ValidationError::MemoryRequired);
                }
                stack_pop(stack, ValType::I32, instr)?;
                stack.push(ValType::I32);
            }
            Instr::I32Store { .. } | Instr::I32Store8 { .. } => {
                if !has_memory {
                    return Err(ValidationError::MemoryRequired);
                }
                stack_pop(stack, ValType::I32, instr)?;
                stack_pop(stack, ValType::I32, instr)?;
            }
            Instr::I64Load { .. } => {
                if !has_memory {
                    return Err(ValidationError::MemoryRequired);
                }
                stack_pop(stack, ValType::I32, instr)?;
                stack.push(ValType::I64);
            }
            Instr::I64Store { .. } => {
                if !has_memory {
                    return Err(ValidationError::MemoryRequired);
                }
                stack_pop(stack, ValType::I64, instr)?;
                stack_pop(stack, ValType::I32, instr)?;
            }
            Instr::F32Load { .. } => {
                if !has_memory {
                    return Err(ValidationError::MemoryRequired);
                }
                stack_pop(stack, ValType::I32, instr)?;
                stack.push(ValType::F32);
            }
            Instr::F32Store { .. } => {
                if !has_memory {
                    return Err(ValidationError::MemoryRequired);
                }
                stack_pop(stack, ValType::F32, instr)?;
                stack_pop(stack, ValType::I32, instr)?;
            }
            Instr::F64Load { .. } => {
                if !has_memory {
                    return Err(ValidationError::MemoryRequired);
                }
                stack_pop(stack, ValType::I32, instr)?;
                stack.push(ValType::F64);
            }
            Instr::F64Store { .. } => {
                if !has_memory {
                    return Err(ValidationError::MemoryRequired);
                }
                stack_pop(stack, ValType::F64, instr)?;
                stack_pop(stack, ValType::I32, instr)?;
            }
            Instr::F32Add | Instr::F32Sub | Instr::F32Mul | Instr::F32Div | Instr::F32Copysign => {
                stack_pop(stack, ValType::F32, instr)?;
                stack_pop(stack, ValType::F32, instr)?;
                stack.push(ValType::F32);
            }
            Instr::F32Neg | Instr::F32Abs | Instr::F32Sqrt => {
                stack_pop(stack, ValType::F32, instr)?;
                stack.push(ValType::F32);
            }
            Instr::F32Eq | Instr::F32Gt | Instr::F32Lt | Instr::F32Le | Instr::F32Ge => {
                stack_pop(stack, ValType::F32, instr)?;
                stack_pop(stack, ValType::F32, instr)?;
                stack.push(ValType::I32);
            }
            Instr::F64Add | Instr::F64Sub | Instr::F64Mul | Instr::F64Div => {
                stack_pop(stack, ValType::F64, instr)?;
                stack_pop(stack, ValType::F64, instr)?;
                stack.push(ValType::F64);
            }
            Instr::F64Neg | Instr::F64Abs => {
                stack_pop(stack, ValType::F64, instr)?;
                stack.push(ValType::F64);
            }
            Instr::F64Gt | Instr::F64Lt => {
                stack_pop(stack, ValType::F64, instr)?;
                stack_pop(stack, ValType::F64, instr)?;
                stack.push(ValType::I32);
            }
            Instr::Drop => {
                stack.pop().ok_or_else(|| ValidationError::StackUnderflow {
                    instr: instr.clone(),
                })?;
            }
            Instr::LocalGet { index } => {
                if *index >= total_locals {
                    return Err(ValidationError::LocalOob {
                        index: *index,
                        total: total_locals,
                    });
                }
                let ty = local_type(sig, locals_decl, *index)?;
                stack.push(ty);
            }
            Instr::LocalSet { index } => {
                if *index >= total_locals {
                    return Err(ValidationError::LocalOob {
                        index: *index,
                        total: total_locals,
                    });
                }
                let ty = local_type(sig, locals_decl, *index)?;
                stack_pop(stack, ty, instr)?;
            }
            Instr::CallImport { index } => {
                let imp = imports
                    .get(*index as usize)
                    .ok_or(ValidationError::ImportOob {
                        index: *index,
                        total: imports.len() as u32,
                    })?;
                for &param_ty in imp.sig.params.iter().rev() {
                    stack_pop(stack, param_ty, instr)?;
                }
                stack.push(imp.sig.results[0]);
            }
            Instr::CallLocal { index } => {
                let h = helpers
                    .get(*index as usize)
                    .ok_or(ValidationError::CallLocalOob {
                        index: *index,
                        total: helpers.len() as u32,
                    })?;
                for &param_ty in h.sig.params.iter().rev() {
                    stack_pop(stack, param_ty, instr)?;
                }
                stack.push(h.sig.results[0]);
            }
        }
    }
    Ok(reachable)
}

fn local_type(
    sig: &FuncSig,
    locals_decl: &[ValType],
    index: u32,
) -> Result<ValType, ValidationError> {
    let pi = index as usize;
    if pi < sig.params.len() {
        return Ok(sig.params[pi]);
    }
    let li = pi - sig.params.len();
    locals_decl
        .get(li)
        .copied()
        .ok_or(ValidationError::LocalOob {
            index,
            total: sig.params.len() as u32 + locals_decl.len() as u32,
        })
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::ast::{Func, FuncSig, Module};

    #[test]
    fn validates_add_two_params() {
        let module = Module {
            program_ir_version: 2,
            export_name: "run".into(),
            imports: vec![],
            memory_pages: None,
            helpers: vec![],
            func: Func {
                sig: FuncSig {
                    params: vec![ValType::I32, ValType::I32],
                    results: vec![ValType::I32],
                },
                locals: vec![],
                body: vec![
                    Instr::LocalGet { index: 0 },
                    Instr::LocalGet { index: 1 },
                    Instr::I32Add,
                    Instr::Return,
                ],
            },
        };
        validate_module(&module).unwrap();
    }

    #[test]
    fn if_else_float_max() {
        // max(a,b) on f32 via compare + branches; returns f32.
        let module = Module {
            program_ir_version: 2,
            export_name: "run".into(),
            imports: vec![],
            memory_pages: None,
            helpers: vec![],
            func: Func {
                sig: FuncSig {
                    params: vec![ValType::F32, ValType::F32],
                    results: vec![ValType::F32],
                },
                locals: vec![],
                body: vec![
                    Instr::LocalGet { index: 0 },
                    Instr::LocalGet { index: 1 },
                    Instr::F32Gt,
                    Instr::IfElse {
                        result: Some(ValType::F32),
                        then_body: vec![Instr::LocalGet { index: 0 }],
                        else_body: vec![Instr::LocalGet { index: 1 }],
                    },
                    Instr::Return,
                ],
            },
        };
        validate_module(&module).unwrap();
    }

    #[test]
    fn rejects_missing_return() {
        let module = Module {
            program_ir_version: 2,
            export_name: "run".into(),
            imports: vec![],
            memory_pages: None,
            helpers: vec![],
            func: Func {
                sig: FuncSig {
                    params: vec![ValType::I32],
                    results: vec![ValType::I32],
                },
                locals: vec![],
                body: vec![Instr::LocalGet { index: 0 }],
            },
        };
        assert!(matches!(
            validate_module(&module),
            Err(ValidationError::MissingReturn)
        ));
    }

    fn minimal_module(
        export_name: String,
        sig: FuncSig,
        locals: Vec<ValType>,
        body: Vec<Instr>,
    ) -> Module {
        Module {
            program_ir_version: 2,
            export_name,
            imports: vec![],
            memory_pages: None,
            helpers: vec![],
            func: Func { sig, locals, body },
        }
    }

    #[test]
    fn rejects_export_name_too_long() {
        let name = "a".repeat(MAX_EXPORT_NAME_LEN + 1);
        let module = minimal_module(
            name,
            FuncSig {
                params: vec![],
                results: vec![ValType::I32],
            },
            vec![],
            vec![Instr::I32Const { value: 0 }, Instr::Return],
        );
        assert_eq!(
            validate_module(&module),
            Err(ValidationError::ExportNameTooLong {
                len: MAX_EXPORT_NAME_LEN + 1,
                max: MAX_EXPORT_NAME_LEN,
            })
        );
    }

    #[test]
    fn rejects_too_many_params() {
        let module = minimal_module(
            "run".into(),
            FuncSig {
                params: vec![ValType::I32; MAX_PARAMS + 1],
                results: vec![ValType::I32],
            },
            vec![],
            vec![Instr::I32Const { value: 0 }, Instr::Return],
        );
        assert_eq!(
            validate_module(&module),
            Err(ValidationError::TooManyParams {
                count: MAX_PARAMS + 1,
                max: MAX_PARAMS,
            })
        );
    }

    #[test]
    fn rejects_too_many_declared_locals() {
        let module = minimal_module(
            "run".into(),
            FuncSig {
                params: vec![],
                results: vec![ValType::I32],
            },
            vec![ValType::I32; MAX_DECLARED_LOCALS + 1],
            vec![Instr::I32Const { value: 0 }, Instr::Return],
        );
        assert_eq!(
            validate_module(&module),
            Err(ValidationError::TooManyDeclaredLocals {
                count: MAX_DECLARED_LOCALS + 1,
                max: MAX_DECLARED_LOCALS,
            })
        );
    }

    #[test]
    fn rejects_body_too_large_flat() {
        let mut body: Vec<Instr> = (0..MAX_BODY_INSTRS)
            .map(|i| Instr::I32Const { value: i as i32 })
            .collect();
        body.push(Instr::Drop);
        body.push(Instr::Return);
        let module = minimal_module(
            "run".into(),
            FuncSig {
                params: vec![],
                results: vec![ValType::I32],
            },
            vec![],
            body,
        );
        assert_eq!(
            validate_module(&module),
            Err(ValidationError::BodyTooLarge {
                count: MAX_BODY_INSTRS + 2,
                max: MAX_BODY_INSTRS,
            })
        );
    }

    #[test]
    fn accepts_limits_at_boundary() {
        let name = "a".repeat(MAX_EXPORT_NAME_LEN);
        let mut body = Vec::with_capacity(MAX_BODY_INSTRS);
        for _ in 0..(MAX_BODY_INSTRS - 2) / 2 {
            body.push(Instr::I64Const { value: 0 });
            body.push(Instr::Drop);
        }
        body.push(Instr::I32Const { value: 0 });
        body.push(Instr::Return);
        assert_eq!(body.len(), MAX_BODY_INSTRS);
        let module = minimal_module(
            name,
            FuncSig {
                params: vec![ValType::I32; MAX_PARAMS],
                results: vec![ValType::I32],
            },
            vec![ValType::I32; MAX_DECLARED_LOCALS],
            body,
        );
        validate_module(&module).unwrap();
    }

    #[test]
    fn validates_and_checks_typed_imports() {
        let module = Module {
            program_ir_version: 2,
            export_name: "run".into(),
            imports: vec![ImportDecl {
                module: "std.bits".into(),
                name: "popcnt".into(),
                sig: FuncSig {
                    params: vec![ValType::I32],
                    results: vec![ValType::I32],
                },
            }],
            memory_pages: None,
            helpers: vec![],
            func: Func {
                sig: FuncSig {
                    params: vec![ValType::I32, ValType::I32],
                    results: vec![ValType::I32],
                },
                locals: vec![],
                body: vec![
                    Instr::LocalGet { index: 0 },
                    Instr::LocalGet { index: 1 },
                    Instr::I32Xor,
                    Instr::CallImport { index: 0 },
                    Instr::Return,
                ],
            },
        };
        validate_module(&module).unwrap();

        let mut oob = module.clone();
        oob.func.body = vec![
            Instr::LocalGet { index: 0 },
            Instr::CallImport { index: 1 },
            Instr::Return,
        ];
        assert!(matches!(
            validate_module(&oob),
            Err(ValidationError::ImportOob { index: 1, total: 1 })
        ));
    }

    #[test]
    fn max_helpers_64_accepted_and_65_rejected() {
        let mk_helper = || Func {
            sig: FuncSig {
                params: vec![ValType::I32],
                results: vec![ValType::I32],
            },
            locals: vec![],
            body: vec![
                Instr::LocalGet { index: 0 },
                Instr::I32Const { value: 1 },
                Instr::I32Add,
                Instr::Return,
            ],
        };
        let ok_mod = Module {
            program_ir_version: 2,
            export_name: "h64".into(),
            memory_pages: None,
            imports: vec![],
            helpers: (0..MAX_HELPERS).map(|_| mk_helper()).collect(),
            func: Func {
                sig: FuncSig {
                    params: vec![ValType::I32],
                    results: vec![ValType::I32],
                },
                locals: vec![],
                body: vec![
                    Instr::LocalGet { index: 0 },
                    Instr::CallLocal { index: 0 },
                    Instr::Return,
                ],
            },
        };
        validate_module(&ok_mod).unwrap();

        let mut too_many = ok_mod;
        too_many.helpers.push(mk_helper());
        assert!(matches!(
            validate_module(&too_many),
            Err(ValidationError::TooManyHelpers { count: 65, max: 64 })
        ));
    }
}
