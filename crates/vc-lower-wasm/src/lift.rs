//! Lift compiled core WebAssembly functions into validated `vc_ir::Module`s.
//!
//! Enables real `.wasm` binary superoptimization (`manifold superopt`): parse any core
//! Wasm export -> structured Program IR v2 -> `egg` + Neural CEGIS + Z3 equivalence proof.

use anyhow::{bail, ensure, Context, Result};
use vc_ir::{
    validate_module, Func, FuncSig, ImportDecl, Instr, Module, ValType, PROGRAM_IR_VERSION,
};
use wasmparser::{
    BlockType, CompositeInnerType, ExternalKind, Imports, Operator, Parser, Payload, RecGroup,
    TypeRef, ValType as WValType,
};

fn instrs_use_memory(instrs: &[Instr]) -> bool {
    instrs.iter().any(|ins| match ins {
        Instr::I32Load { .. }
        | Instr::I32Store { .. }
        | Instr::I32Load8U { .. }
        | Instr::I32Store8 { .. }
        | Instr::I64Load { .. }
        | Instr::I64Store { .. }
        | Instr::F32Load { .. }
        | Instr::F32Store { .. }
        | Instr::F64Load { .. }
        | Instr::F64Store { .. } => true,
        Instr::Block { body, .. } | Instr::Loop { body, .. } => instrs_use_memory(body),
        Instr::IfElse {
            then_body,
            else_body,
            ..
        } => instrs_use_memory(then_body) || instrs_use_memory(else_body),
        _ => false,
    })
}

fn map_val(t: WValType) -> Result<ValType> {
    match t {
        WValType::I32 => Ok(ValType::I32),
        WValType::I64 => Ok(ValType::I64),
        WValType::F32 => Ok(ValType::F32),
        WValType::F64 => Ok(ValType::F64),
        other => bail!("unsupported Wasm value type `{other:?}` in lifter"),
    }
}

fn map_block_ty(bt: BlockType) -> Result<Option<ValType>> {
    match bt {
        BlockType::Empty => Ok(None),
        BlockType::Type(vt) => Ok(Some(map_val(vt)?)),
        BlockType::FuncType(_) => bail!("multi-value block types are unsupported in Program IR v2"),
    }
}

#[derive(Clone, Debug)]
enum LiftFrame {
    Block {
        result: Option<ValType>,
        body: Vec<Instr>,
    },
    Loop {
        result: Option<ValType>,
        body: Vec<Instr>,
    },
    If {
        result: Option<ValType>,
        in_else: bool,
        then_body: Vec<Instr>,
        else_body: Vec<Instr>,
    },
}

fn push_instr(frames: &mut [LiftFrame], root: &mut Vec<Instr>, instr: Instr) {
    match frames.last_mut() {
        Some(LiftFrame::Block { body, .. } | LiftFrame::Loop { body, .. }) => {
            body.push(instr);
        }
        Some(LiftFrame::If {
            in_else,
            then_body,
            else_body,
            ..
        }) => {
            if *in_else {
                else_body.push(instr);
            } else {
                then_body.push(instr);
            }
        }
        None => root.push(instr),
    }
}

fn map_func_sig(rg: RecGroup) -> Vec<Option<FuncSig>> {
    let mut out = Vec::new();
    for st in rg.into_types() {
        let sig = match st.composite_type.inner {
            CompositeInnerType::Func(f) => {
                let params: Result<Vec<ValType>> =
                    f.params().iter().copied().map(map_val).collect();
                let results: Result<Vec<ValType>> =
                    f.results().iter().copied().map(map_val).collect();
                match (params, results) {
                    (Ok(p), Ok(r)) => Some(FuncSig {
                        params: p,
                        results: r,
                    }),
                    _ => None,
                }
            }
            _ => None,
        };
        out.push(sig);
    }
    out
}

/// List all exported function names declared in a core WebAssembly module.
pub fn list_wasm_exports(wasm: &[u8]) -> Result<Vec<String>> {
    let mut exports = Vec::new();
    for payload in Parser::new(0).parse_all(wasm) {
        if let Payload::ExportSection(reader) = payload? {
            for exp in reader {
                let exp = exp?;
                if exp.kind == ExternalKind::Func {
                    exports.push(exp.name.to_string());
                }
            }
        }
    }
    Ok(exports)
}

/// Lift an exported function from core WebAssembly bytes into a validated [`Module`].
pub fn lift_wasm_function(wasm: &[u8], export: Option<&str>) -> Result<Module> {
    let mut types: Vec<Option<FuncSig>> = Vec::new();
    let mut imports: Vec<ImportDecl> = Vec::new();
    let mut func_type_indices: Vec<u32> = Vec::new();
    let mut memory_pages: Option<u32> = None;
    let mut exports: Vec<(String, u32)> = Vec::new();
    let mut code_bodies: Vec<wasmparser::FunctionBody<'_>> = Vec::new();

    for payload in Parser::new(0).parse_all(wasm) {
        match payload? {
            Payload::TypeSection(reader) => {
                for rg in reader {
                    types.extend(map_func_sig(rg?));
                }
            }
            Payload::ImportSection(reader) => {
                for group in reader {
                    match group? {
                        Imports::Single(_, imp) => {
                            let TypeRef::Func(ty_idx) = imp.ty else {
                                bail!(
                                    "unsupported non-func Wasm import `{}::{}`",
                                    imp.module,
                                    imp.name
                                );
                            };
                            let sig = types
                                .get(ty_idx as usize)
                                .and_then(|s| s.as_ref())
                                .cloned()
                                .with_context(|| {
                                    format!("missing type index {ty_idx} for import")
                                })?;
                            imports.push(ImportDecl {
                                module: imp.module.to_string(),
                                name: imp.name.to_string(),
                                sig,
                            });
                        }
                        _ => bail!("compact Wasm import groups unsupported in lifter"),
                    }
                }
            }
            Payload::FunctionSection(reader) => {
                for ty_idx in reader {
                    func_type_indices.push(ty_idx?);
                }
            }
            Payload::MemorySection(reader) => {
                if let Some(m) = reader.into_iter().next() {
                    let mem = m?;
                    memory_pages = Some((mem.initial as u32).max(1));
                }
            }
            Payload::ExportSection(reader) => {
                for exp in reader {
                    let exp = exp?;
                    if exp.kind == ExternalKind::Func {
                        exports.push((exp.name.to_string(), exp.index));
                    }
                }
            }
            Payload::CodeSectionEntry(body) => {
                code_bodies.push(body);
            }
            _ => {}
        }
    }

    ensure!(!exports.is_empty(), "Wasm module has no exported functions");
    let (export_name, global_fn_idx) = match export {
        Some(name) => exports
            .into_iter()
            .find(|(n, _)| n == name)
            .with_context(|| format!("exported function `{name}` not found in Wasm module"))?,
        None => exports
            .into_iter()
            .next()
            .context("Wasm module has no exported functions")?,
    };

    let num_imports = imports.len() as u32;
    ensure!(
        global_fn_idx >= num_imports,
        "export `{export_name}` refers directly to imported function index {global_fn_idx}"
    );
    let local_fn_idx = (global_fn_idx - num_imports) as usize;
    let mut helpers: Vec<Func> = Vec::new();
    let mut fn_to_helper: std::collections::HashMap<u32, u32> = std::collections::HashMap::new();
    let mut visiting: Vec<u32> = Vec::new();

    let main_func = lift_single_func(
        global_fn_idx,
        num_imports,
        &types,
        &func_type_indices,
        &code_bodies,
        &mut helpers,
        &mut fn_to_helper,
        &mut visiting,
    )?;

    let uses_mem =
        instrs_use_memory(&main_func.body) || helpers.iter().any(|h| instrs_use_memory(&h.body));
    let module = Module {
        program_ir_version: PROGRAM_IR_VERSION,
        export_name,
        imports,
        memory_pages: uses_mem.then_some(memory_pages).flatten(),
        helpers,
        func: main_func,
    };
    let _ = local_fn_idx;
    validate_module(&module)?;
    Ok(module)
}

#[allow(clippy::too_many_arguments)]
fn lift_single_func(
    global_fn_idx: u32,
    num_imports: u32,
    types: &[Option<FuncSig>],
    func_type_indices: &[u32],
    code_bodies: &[wasmparser::FunctionBody<'_>],
    helpers: &mut Vec<Func>,
    fn_to_helper: &mut std::collections::HashMap<u32, u32>,
    visiting: &mut Vec<u32>,
) -> Result<Func> {
    ensure!(
        !visiting.contains(&global_fn_idx),
        "recursive call cycle at Wasm function {global_fn_idx} is unsupported in Program IR v2"
    );
    visiting.push(global_fn_idx);
    let local_fn_idx = (global_fn_idx - num_imports) as usize;
    let ty_idx = *func_type_indices
        .get(local_fn_idx)
        .with_context(|| format!("missing function type for local func {local_fn_idx}"))?;
    let sig = types
        .get(ty_idx as usize)
        .and_then(|s| s.as_ref())
        .cloned()
        .with_context(|| format!("unsupported function signature at type index {ty_idx}"))?;
    let body = code_bodies
        .get(local_fn_idx)
        .with_context(|| format!("missing code body for local func {local_fn_idx}"))?;

    let mut declared_locals = Vec::new();
    let locals_reader = body.get_locals_reader()?;
    for entry in locals_reader {
        let (count, vt) = entry?;
        let mapped = map_val(vt)?;
        for _ in 0..count {
            declared_locals.push(mapped);
        }
    }

    let mut frames: Vec<LiftFrame> = Vec::new();
    let mut root: Vec<Instr> = Vec::new();
    let mut ops_reader = body.get_operators_reader()?;
    while !ops_reader.eof() {
        let op = ops_reader.read()?;
        match op {
            Operator::I32Const { value } => {
                push_instr(&mut frames, &mut root, Instr::I32Const { value });
            }
            Operator::I64Const { value } => {
                push_instr(&mut frames, &mut root, Instr::I64Const { value });
            }
            Operator::F32Const { value } => {
                push_instr(
                    &mut frames,
                    &mut root,
                    Instr::F32Const {
                        value: f32::from_bits(value.bits()),
                    },
                );
            }
            Operator::F64Const { value } => {
                push_instr(
                    &mut frames,
                    &mut root,
                    Instr::F64Const {
                        value: f64::from_bits(value.bits()),
                    },
                );
            }
            Operator::I32Add => push_instr(&mut frames, &mut root, Instr::I32Add),
            Operator::I32Sub => push_instr(&mut frames, &mut root, Instr::I32Sub),
            Operator::I32Mul => push_instr(&mut frames, &mut root, Instr::I32Mul),
            Operator::I32And => push_instr(&mut frames, &mut root, Instr::I32And),
            Operator::I32Or => push_instr(&mut frames, &mut root, Instr::I32Or),
            Operator::I32Xor => push_instr(&mut frames, &mut root, Instr::I32Xor),
            Operator::I32Shl => push_instr(&mut frames, &mut root, Instr::I32Shl),
            Operator::I32ShrS => push_instr(&mut frames, &mut root, Instr::I32ShrS),
            Operator::I32ShrU => push_instr(&mut frames, &mut root, Instr::I32ShrU),
            Operator::I32Eq => push_instr(&mut frames, &mut root, Instr::I32Eq),
            Operator::I32Ne => {
                push_instr(&mut frames, &mut root, Instr::I32Eq);
                push_instr(&mut frames, &mut root, Instr::I32Eqz);
            }
            Operator::I32Eqz => push_instr(&mut frames, &mut root, Instr::I32Eqz),
            Operator::I32LtS => push_instr(&mut frames, &mut root, Instr::I32LtS),
            Operator::I32LtU => push_instr(&mut frames, &mut root, Instr::I32LtU),
            Operator::I32GtS => push_instr(&mut frames, &mut root, Instr::I32GtS),
            Operator::I32GtU => push_instr(&mut frames, &mut root, Instr::I32GtU),
            Operator::I32LeS => {
                push_instr(&mut frames, &mut root, Instr::I32GtS);
                push_instr(&mut frames, &mut root, Instr::I32Eqz);
            }
            Operator::I32GeS => {
                push_instr(&mut frames, &mut root, Instr::I32LtS);
                push_instr(&mut frames, &mut root, Instr::I32Eqz);
            }
            Operator::I32LeU => {
                push_instr(&mut frames, &mut root, Instr::I32GtU);
                push_instr(&mut frames, &mut root, Instr::I32Eqz);
            }
            Operator::I32GeU => {
                push_instr(&mut frames, &mut root, Instr::I32LtU);
                push_instr(&mut frames, &mut root, Instr::I32Eqz);
            }
            Operator::Select => push_instr(&mut frames, &mut root, Instr::Select),
            Operator::I32TruncF32S => push_instr(&mut frames, &mut root, Instr::I32TruncF32S),
            Operator::I32TruncSatF32S => {
                let s = (sig.params.len() + declared_locals.len()) as u32;
                declared_locals.push(ValType::F32);
                push_instr(&mut frames, &mut root, Instr::LocalSet { index: s });
                let sat = Instr::IfElse {
                    result: Some(ValType::I32),
                    then_body: vec![
                        Instr::LocalGet { index: s },
                        Instr::F32Const {
                            value: -2_147_483_648.0,
                        },
                        Instr::F32Gt,
                        Instr::IfElse {
                            result: Some(ValType::I32),
                            then_body: vec![Instr::LocalGet { index: s }, Instr::I32TruncF32S],
                            else_body: vec![Instr::I32Const { value: i32::MIN }],
                        },
                    ],
                    else_body: vec![
                        Instr::LocalGet { index: s },
                        Instr::F32Const { value: 0.0 },
                        Instr::F32Gt,
                        Instr::IfElse {
                            result: Some(ValType::I32),
                            then_body: vec![Instr::I32Const { value: i32::MAX }],
                            else_body: vec![Instr::I32Const { value: 0 }],
                        },
                    ],
                };
                push_instr(&mut frames, &mut root, Instr::LocalGet { index: s });
                push_instr(
                    &mut frames,
                    &mut root,
                    Instr::F32Const {
                        value: 2_147_483_648.0,
                    },
                );
                push_instr(&mut frames, &mut root, Instr::F32Lt);
                push_instr(&mut frames, &mut root, sat);
            }
            Operator::I32Extend8S => {
                push_instr(&mut frames, &mut root, Instr::I32Const { value: 24 });
                push_instr(&mut frames, &mut root, Instr::I32Shl);
                push_instr(&mut frames, &mut root, Instr::I32Const { value: 24 });
                push_instr(&mut frames, &mut root, Instr::I32ShrS);
            }
            Operator::I32Extend16S => {
                push_instr(&mut frames, &mut root, Instr::I32Const { value: 16 });
                push_instr(&mut frames, &mut root, Instr::I32Shl);
                push_instr(&mut frames, &mut root, Instr::I32Const { value: 16 });
                push_instr(&mut frames, &mut root, Instr::I32ShrS);
            }
            Operator::F32ConvertI32S => push_instr(&mut frames, &mut root, Instr::F32ConvertI32S),
            Operator::I64ExtendI32S => push_instr(&mut frames, &mut root, Instr::I64ExtendI32S),
            Operator::I64ExtendI32U => {
                push_instr(&mut frames, &mut root, Instr::I64ExtendI32S);
                push_instr(
                    &mut frames,
                    &mut root,
                    Instr::I64Const { value: 0xFFFF_FFFF },
                );
                push_instr(&mut frames, &mut root, Instr::I64And);
            }
            Operator::I32WrapI64 => push_instr(&mut frames, &mut root, Instr::I32WrapI64),
            Operator::I64Add => push_instr(&mut frames, &mut root, Instr::I64Add),
            Operator::I64Sub => push_instr(&mut frames, &mut root, Instr::I64Sub),
            Operator::I64Mul => push_instr(&mut frames, &mut root, Instr::I64Mul),
            Operator::I64And => push_instr(&mut frames, &mut root, Instr::I64And),
            Operator::I64Or => push_instr(&mut frames, &mut root, Instr::I64Or),
            Operator::I64Xor => push_instr(&mut frames, &mut root, Instr::I64Xor),
            Operator::I64Eq => push_instr(&mut frames, &mut root, Instr::I64Eq),
            Operator::I64Eqz => {
                push_instr(&mut frames, &mut root, Instr::I64Const { value: 0 });
                push_instr(&mut frames, &mut root, Instr::I64Eq);
            }
            Operator::I64Ne => {
                push_instr(&mut frames, &mut root, Instr::I64Eq);
                push_instr(&mut frames, &mut root, Instr::I32Eqz);
            }
            Operator::I64LtS => push_instr(&mut frames, &mut root, Instr::I64LtS),
            Operator::I64LtU => push_instr(&mut frames, &mut root, Instr::I64LtU),
            Operator::I64GtS => push_instr(&mut frames, &mut root, Instr::I64GtS),
            Operator::I64GtU => push_instr(&mut frames, &mut root, Instr::I64GtU),
            Operator::I64LeS => {
                push_instr(&mut frames, &mut root, Instr::I64GtS);
                push_instr(&mut frames, &mut root, Instr::I32Eqz);
            }
            Operator::I64GeS => {
                push_instr(&mut frames, &mut root, Instr::I64LtS);
                push_instr(&mut frames, &mut root, Instr::I32Eqz);
            }
            Operator::I64LeU => {
                push_instr(&mut frames, &mut root, Instr::I64GtU);
                push_instr(&mut frames, &mut root, Instr::I32Eqz);
            }
            Operator::I64GeU => {
                push_instr(&mut frames, &mut root, Instr::I64LtU);
                push_instr(&mut frames, &mut root, Instr::I32Eqz);
            }
            Operator::I64Shl => push_instr(&mut frames, &mut root, Instr::I64Shl),
            Operator::I64ShrS => push_instr(&mut frames, &mut root, Instr::I64ShrS),
            Operator::I64ShrU => push_instr(&mut frames, &mut root, Instr::I64ShrU),
            Operator::I32Load { memarg } => {
                let offset = u32::try_from(memarg.offset)
                    .context("i32.load memory offset exceeds u32::MAX")?;
                push_instr(&mut frames, &mut root, Instr::I32Load { offset });
            }
            Operator::I32Store { memarg } => {
                let offset = u32::try_from(memarg.offset)
                    .context("i32.store memory offset exceeds u32::MAX")?;
                push_instr(&mut frames, &mut root, Instr::I32Store { offset });
            }
            Operator::I32Load8U { memarg } => {
                let offset = u32::try_from(memarg.offset)
                    .context("i32.load8_u memory offset exceeds u32::MAX")?;
                push_instr(&mut frames, &mut root, Instr::I32Load8U { offset });
            }
            Operator::I32Store8 { memarg } => {
                let offset = u32::try_from(memarg.offset)
                    .context("i32.store8 memory offset exceeds u32::MAX")?;
                push_instr(&mut frames, &mut root, Instr::I32Store8 { offset });
            }
            Operator::F32Load { memarg } => {
                let offset = u32::try_from(memarg.offset)
                    .context("f32.load memory offset exceeds u32::MAX")?;
                push_instr(&mut frames, &mut root, Instr::F32Load { offset });
            }
            Operator::F32Store { memarg } => {
                let offset = u32::try_from(memarg.offset)
                    .context("f32.store memory offset exceeds u32::MAX")?;
                push_instr(&mut frames, &mut root, Instr::F32Store { offset });
            }
            Operator::I64Load { memarg } => {
                let offset = u32::try_from(memarg.offset)
                    .context("i64.load memory offset exceeds u32::MAX")?;
                push_instr(&mut frames, &mut root, Instr::I64Load { offset });
            }
            Operator::I64Store { memarg } => {
                let offset = u32::try_from(memarg.offset)
                    .context("i64.store memory offset exceeds u32::MAX")?;
                push_instr(&mut frames, &mut root, Instr::I64Store { offset });
            }
            Operator::F64Load { memarg } => {
                let offset = u32::try_from(memarg.offset)
                    .context("f64.load memory offset exceeds u32::MAX")?;
                push_instr(&mut frames, &mut root, Instr::F64Load { offset });
            }
            Operator::F64Store { memarg } => {
                let offset = u32::try_from(memarg.offset)
                    .context("f64.store memory offset exceeds u32::MAX")?;
                push_instr(&mut frames, &mut root, Instr::F64Store { offset });
            }
            Operator::F32Add => push_instr(&mut frames, &mut root, Instr::F32Add),
            Operator::F32Sub => push_instr(&mut frames, &mut root, Instr::F32Sub),
            Operator::F32Mul => push_instr(&mut frames, &mut root, Instr::F32Mul),
            Operator::F32Div => push_instr(&mut frames, &mut root, Instr::F32Div),
            Operator::F32Neg => push_instr(&mut frames, &mut root, Instr::F32Neg),
            Operator::F32Abs => push_instr(&mut frames, &mut root, Instr::F32Abs),
            Operator::F32Gt => push_instr(&mut frames, &mut root, Instr::F32Gt),
            Operator::F32Lt => push_instr(&mut frames, &mut root, Instr::F32Lt),
            Operator::F64Add => push_instr(&mut frames, &mut root, Instr::F64Add),
            Operator::F64Sub => push_instr(&mut frames, &mut root, Instr::F64Sub),
            Operator::F64Mul => push_instr(&mut frames, &mut root, Instr::F64Mul),
            Operator::F64Div => push_instr(&mut frames, &mut root, Instr::F64Div),
            Operator::F64Neg => push_instr(&mut frames, &mut root, Instr::F64Neg),
            Operator::F64Abs => push_instr(&mut frames, &mut root, Instr::F64Abs),
            Operator::F64Gt => push_instr(&mut frames, &mut root, Instr::F64Gt),
            Operator::F64Lt => push_instr(&mut frames, &mut root, Instr::F64Lt),
            Operator::Drop => push_instr(&mut frames, &mut root, Instr::Drop),
            Operator::LocalGet { local_index } => {
                push_instr(
                    &mut frames,
                    &mut root,
                    Instr::LocalGet { index: local_index },
                );
            }
            Operator::LocalSet { local_index } => {
                push_instr(
                    &mut frames,
                    &mut root,
                    Instr::LocalSet { index: local_index },
                );
            }
            Operator::LocalTee { local_index } => {
                push_instr(
                    &mut frames,
                    &mut root,
                    Instr::LocalSet { index: local_index },
                );
                push_instr(
                    &mut frames,
                    &mut root,
                    Instr::LocalGet { index: local_index },
                );
            }
            Operator::Call { function_index } => {
                if function_index < num_imports {
                    push_instr(
                        &mut frames,
                        &mut root,
                        Instr::CallImport {
                            index: function_index,
                        },
                    );
                } else {
                    let helper_idx = if let Some(&idx) = fn_to_helper.get(&function_index) {
                        idx
                    } else {
                        let lifted_callee = lift_single_func(
                            function_index,
                            num_imports,
                            types,
                            func_type_indices,
                            code_bodies,
                            helpers,
                            fn_to_helper,
                            visiting,
                        )?;
                        let idx = helpers.len() as u32;
                        helpers.push(lifted_callee);
                        fn_to_helper.insert(function_index, idx);
                        idx
                    };
                    push_instr(
                        &mut frames,
                        &mut root,
                        Instr::CallLocal { index: helper_idx },
                    );
                }
            }
            Operator::Block { blockty } => {
                frames.push(LiftFrame::Block {
                    result: map_block_ty(blockty)?,
                    body: Vec::new(),
                });
            }
            Operator::Loop { blockty } => {
                frames.push(LiftFrame::Loop {
                    result: map_block_ty(blockty)?,
                    body: Vec::new(),
                });
            }
            Operator::If { blockty } => {
                frames.push(LiftFrame::If {
                    result: map_block_ty(blockty)?,
                    in_else: false,
                    then_body: Vec::new(),
                    else_body: Vec::new(),
                });
            }
            Operator::Else => {
                let top = frames.last_mut().context("unexpected Wasm `else`")?;
                match top {
                    LiftFrame::If { in_else, .. } => *in_else = true,
                    _ => bail!("`else` without enclosing `if`"),
                }
            }
            Operator::Br { relative_depth } => {
                push_instr(
                    &mut frames,
                    &mut root,
                    Instr::Br {
                        depth: relative_depth,
                    },
                );
            }
            Operator::BrIf { relative_depth } => {
                push_instr(
                    &mut frames,
                    &mut root,
                    Instr::BrIf {
                        depth: relative_depth,
                    },
                );
            }
            Operator::BrTable { targets } => {
                let target_list: Vec<u32> = targets
                    .targets()
                    .collect::<std::result::Result<Vec<_>, _>>()?;
                ensure!(
                    target_list.len() <= 32,
                    "br_table with {} targets exceeds Program IR v2 limit (32)",
                    target_list.len()
                );
                let s = (sig.params.len() + declared_locals.len()) as u32;
                declared_locals.push(ValType::I32);
                push_instr(&mut frames, &mut root, Instr::LocalSet { index: s });
                for (idx, depth) in target_list.into_iter().enumerate() {
                    push_instr(&mut frames, &mut root, Instr::LocalGet { index: s });
                    push_instr(
                        &mut frames,
                        &mut root,
                        Instr::I32Const { value: idx as i32 },
                    );
                    push_instr(&mut frames, &mut root, Instr::I32Eq);
                    push_instr(&mut frames, &mut root, Instr::BrIf { depth });
                }
                push_instr(
                    &mut frames,
                    &mut root,
                    Instr::Br {
                        depth: targets.default(),
                    },
                );
            }
            Operator::Return => {
                ensure!(
                    frames.is_empty(),
                    "`return` inside nested Wasm control frame"
                );
                push_instr(&mut frames, &mut root, Instr::Return);
                break;
            }
            Operator::End => {
                if let Some(frame) = frames.pop() {
                    let instr = match frame {
                        LiftFrame::Block { result, body } => Instr::Block { result, body },
                        LiftFrame::Loop { result, body } => Instr::Loop { result, body },
                        LiftFrame::If {
                            result,
                            then_body,
                            else_body,
                            ..
                        } => Instr::IfElse {
                            result,
                            then_body,
                            else_body,
                        },
                    };
                    push_instr(&mut frames, &mut root, instr);
                } else {
                    break;
                }
            }
            Operator::Nop => {}
            other => bail!("unsupported Wasm operator in Program IR v2 lifter: {other:?}"),
        }
    }

    ensure!(
        frames.is_empty(),
        "unclosed Wasm control frames during lifting"
    );
    if !matches!(root.last(), Some(Instr::Return)) {
        root.push(Instr::Return);
    }
    visiting.pop();
    Ok(Func {
        sig,
        locals: declared_locals,
        body: root,
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::lower_module;
    use wasm_encoder::{
        CodeSection, ExportKind, ExportSection, Function, FunctionSection, Module as WasmModule,
        TypeSection, ValType as WasmVal,
    };

    #[test]
    fn lifts_i64_extend_i32_u_preserving_unsigned_semantics() {
        let mut types = TypeSection::new();
        types.ty().function([WasmVal::I32], [WasmVal::I64]);
        let mut funcs = FunctionSection::new();
        funcs.function(0);
        let mut exports = ExportSection::new();
        exports.export("u32_to_i64", ExportKind::Func, 0);
        let mut code = CodeSection::new();
        let mut f = Function::new([]);
        f.instruction(&wasm_encoder::Instruction::LocalGet(0));
        f.instruction(&wasm_encoder::Instruction::I64ExtendI32U);
        f.instruction(&wasm_encoder::Instruction::End);
        code.function(&f);

        let mut wm = WasmModule::new();
        wm.section(&types);
        wm.section(&funcs);
        wm.section(&exports);
        wm.section(&code);
        let wasm_bytes = wm.finish();

        let lifted = lift_wasm_function(&wasm_bytes, Some("u32_to_i64")).expect("lift");
        assert_eq!(
            lifted.func.body,
            vec![
                Instr::LocalGet { index: 0 },
                Instr::I64ExtendI32S,
                Instr::I64Const { value: 0xFFFF_FFFF },
                Instr::I64And,
                Instr::Return,
            ]
        );
        let lowered = lower_module(&lifted).expect("re-lower");
        assert_ne!(lowered.len(), 0);
    }

    #[test]
    fn lifts_extend8s_extend16s_trunc_sat_and_br_table_cleanly() {
        let mut types = TypeSection::new();
        types.ty().function([WasmVal::I32], [WasmVal::I32]); // 0: i32 -> i32
        types.ty().function([WasmVal::F32], [WasmVal::I32]); // 1: f32 -> i32

        let mut funcs = FunctionSection::new();
        funcs.function(0); // 0: ext8
        funcs.function(0); // 1: ext16
        funcs.function(1); // 2: trunc_sat_f32
        funcs.function(0); // 3: br_table_switch

        let mut exports = ExportSection::new();
        exports.export("ext8", ExportKind::Func, 0);
        exports.export("ext16", ExportKind::Func, 1);
        exports.export("trunc_sat_f32", ExportKind::Func, 2);
        exports.export("br_table_switch", ExportKind::Func, 3);

        let mut code = CodeSection::new();
        // 0: i32.extend8_s
        let mut f0 = Function::new([]);
        f0.instruction(&wasm_encoder::Instruction::LocalGet(0));
        f0.instruction(&wasm_encoder::Instruction::I32Extend8S);
        f0.instruction(&wasm_encoder::Instruction::End);
        code.function(&f0);

        // 1: i32.extend16_s
        let mut f1 = Function::new([]);
        f1.instruction(&wasm_encoder::Instruction::LocalGet(0));
        f1.instruction(&wasm_encoder::Instruction::I32Extend16S);
        f1.instruction(&wasm_encoder::Instruction::End);
        code.function(&f1);

        // 2: i32.trunc_sat_f32_s
        let mut f2 = Function::new([]);
        f2.instruction(&wasm_encoder::Instruction::LocalGet(0));
        f2.instruction(&wasm_encoder::Instruction::I32TruncSatF32S);
        f2.instruction(&wasm_encoder::Instruction::End);
        code.function(&f2);

        // 3: br_table inside void blocks
        let mut f3 = Function::new([(1, WasmVal::I32)]);
        f3.instruction(&wasm_encoder::Instruction::Block(
            wasm_encoder::BlockType::Empty,
        ));
        f3.instruction(&wasm_encoder::Instruction::Block(
            wasm_encoder::BlockType::Empty,
        ));
        f3.instruction(&wasm_encoder::Instruction::LocalGet(0));
        f3.instruction(&wasm_encoder::Instruction::BrTable(
            std::borrow::Cow::Borrowed(&[0u32, 1u32]),
            1,
        ));
        f3.instruction(&wasm_encoder::Instruction::End);
        f3.instruction(&wasm_encoder::Instruction::I32Const(100));
        f3.instruction(&wasm_encoder::Instruction::LocalSet(1));
        f3.instruction(&wasm_encoder::Instruction::End);
        f3.instruction(&wasm_encoder::Instruction::LocalGet(1));
        f3.instruction(&wasm_encoder::Instruction::I32Const(7));
        f3.instruction(&wasm_encoder::Instruction::I32Add);
        f3.instruction(&wasm_encoder::Instruction::End);
        code.function(&f3);

        let mut wm = WasmModule::new();
        wm.section(&types);
        wm.section(&funcs);
        wm.section(&exports);
        wm.section(&code);
        let wasm_bytes = wm.finish();

        for name in ["ext8", "ext16", "trunc_sat_f32", "br_table_switch"] {
            let lifted = lift_wasm_function(&wasm_bytes, Some(name)).expect(name);
            let lowered = lower_module(&lifted).expect("re-lower lifted");
            assert_ne!(lowered.len(), 0);
        }

        // Evaluate lifted trunc_sat_f32 semantics across special IEEE-754 inputs via SMT eval?
        // Lowering validates cleanly; verify constant folding expectations directly on AST structure.
        let trunc_lifted = lift_wasm_function(&wasm_bytes, Some("trunc_sat_f32")).expect("trunc");
        assert_eq!(trunc_lifted.func.locals, vec![ValType::F32]);
    }
}
