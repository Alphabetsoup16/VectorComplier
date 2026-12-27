//! Lift compiled core WebAssembly functions into validated `vc_ir::Module`s.
//!
//! Enables real `.wasm` binary superoptimization (`manifold superopt`): parse any core
//! Wasm export -> structured Program IR v2 -> `egg` + Neural CEGIS + Z3 equivalence proof.

use anyhow::{bail, ensure, Context, Result};
use vc_ir::{
    validate_module, Func, FuncSig, ImportDecl, Instr, Module, ValType, PROGRAM_IR_VERSION,
};
use wasmparser::{
    BlockType, CompositeInnerType, DataKind, Encoding, ExternalKind, Imports, MemArg, Operator,
    Parser, Payload, RecGroup, TypeRef, ValType as WValType, Validator,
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

fn memory_offset(memarg: MemArg) -> Result<u32> {
    ensure!(
        memarg.memory == 0,
        "Wasm memory index {} is unsupported in Program IR v2",
        memarg.memory
    );
    u32::try_from(memarg.offset).context("Wasm memory offset exceeds u32::MAX")
}

// Check the complete unsigned range before an instruction is decomposed into byte writes.
// Even zero-length operations trap if their start is past the memory's end.
fn memory_range_check(memory_pages: Option<u32>, range_end: Vec<Instr>) -> Result<Vec<Instr>> {
    let pages = memory_pages.context("Wasm memory instruction requires declared memory")?;
    let mut check = range_end;
    check.extend([
        Instr::I64Const {
            value: i64::from(pages) * 65_536,
        },
        Instr::I64GtU,
        Instr::IfElse {
            result: None,
            then_body: vec![
                Instr::I32Const { value: -1 },
                Instr::I32Load8U { offset: 0 },
                Instr::Drop,
            ],
            else_body: vec![],
        },
    ]);
    Ok(check)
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

/// Lift one exported function and its reachable helpers from validated core Wasm.
///
/// The lifted kernel models fresh instances and memory at its declared initial size.
/// Program IR has no shared mutable global state, start function, or data initialization.
pub fn lift_wasm_function(wasm: &[u8], export: Option<&str>) -> Result<Module> {
    Validator::new()
        .validate_all(wasm)
        .context("invalid core Wasm")?;
    let mut types: Vec<Option<FuncSig>> = Vec::new();
    let mut imports: Vec<ImportDecl> = Vec::new();
    let mut func_type_indices: Vec<u32> = Vec::new();
    let mut memory_pages: Option<u32> = None;
    let mut mutable_globals = Vec::new();
    let mut exports: Vec<(String, u32)> = Vec::new();
    let mut code_bodies: Vec<wasmparser::FunctionBody<'_>> = Vec::new();

    for payload in Parser::new(0).parse_all(wasm) {
        match payload? {
            Payload::Version { encoding, .. } => {
                ensure!(encoding == Encoding::Module, "expected core Wasm module");
            }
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
                ensure!(
                    reader.count() <= 1,
                    "multiple Wasm memories are unsupported in Program IR v2"
                );
                for memory in reader {
                    let mem = memory?;
                    ensure!(
                        !mem.memory64 && !mem.shared && mem.page_size_log2.is_none(),
                        "memory64, shared memory and custom Wasm page sizes are unsupported in Program IR v2"
                    );
                    ensure!(
                        mem.initial != 0,
                        "zero-page Wasm memory is unsupported in Program IR v2"
                    );
                    memory_pages = Some(
                        u32::try_from(mem.initial)
                            .context("Wasm memory minimum exceeds u32::MAX")?,
                    );
                }
            }
            Payload::GlobalSection(reader) => {
                for global in reader {
                    mutable_globals.push(global?.ty.mutable);
                }
            }
            Payload::ExportSection(reader) => {
                for exp in reader {
                    let exp = exp?;
                    match exp.kind {
                        ExternalKind::Func => exports.push((exp.name.to_string(), exp.index)),
                        ExternalKind::Global if mutable_globals[exp.index as usize] => {
                            bail!(
                                "exported mutable Wasm global `{}` is unsupported in Program IR v2",
                                exp.name
                            )
                        }
                        _ => {}
                    }
                }
            }
            Payload::StartSection { .. } => {
                bail!("Wasm start functions are unsupported in Program IR v2")
            }
            Payload::DataCountSection { .. } => {
                bail!("Wasm data count sections are unsupported in Program IR v2")
            }
            Payload::DataSection(reader) => {
                if let Some(data) = reader.into_iter().next() {
                    let kind = match data?.kind {
                        DataKind::Active { .. } => "active",
                        DataKind::Passive => "passive",
                    };
                    bail!("{kind} Wasm data segments are unsupported in Program IR v2");
                }
            }
            Payload::TableSection(reader) if reader.count() != 0 => {
                bail!("Wasm tables are unsupported in Program IR v2")
            }
            Payload::TagSection(reader) if reader.count() != 0 => {
                bail!("Wasm tags are unsupported in Program IR v2")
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
        memory_pages,
        &mut visiting,
    )?;

    let uses_mem =
        instrs_use_memory(&main_func.body) || helpers.iter().any(|h| instrs_use_memory(&h.body));
    let module = Module {
        program_ir_version: PROGRAM_IR_VERSION,
        export_name,
        imports,
        memory_pages: memory_pages.filter(|_| uses_mem),
        helpers,
        func: main_func,
    };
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
    memory_pages: Option<u32>,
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
    let mut early_ret_local: Option<u32> = None;
    let mut dead_depth: Option<usize> = None;
    let mut fallthrough_already_returned = false;
    let mut ops_reader = body.get_operators_reader()?;
    while !ops_reader.eof() {
        let op = ops_reader.read()?;
        if let Some(d) = dead_depth {
            match op {
                Operator::Block { .. } | Operator::Loop { .. } | Operator::If { .. } => {
                    dead_depth = Some(d + 1);
                }
                Operator::Else if d == 0 => {
                    let top = frames.last_mut().context("unexpected Wasm `else`")?;
                    match top {
                        LiftFrame::If { in_else, .. } => *in_else = true,
                        _ => bail!("`else` without enclosing `if`"),
                    }
                    dead_depth = None;
                }
                Operator::End => {
                    if d > 0 {
                        dead_depth = Some(d - 1);
                    } else if let Some(frame) = frames.pop() {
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
                        dead_depth = None;
                    } else {
                        break;
                    }
                }
                _ => {}
            }
            continue;
        }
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
            Operator::I32DivS => push_instr(&mut frames, &mut root, Instr::I32DivS),
            Operator::I32DivU => push_instr(&mut frames, &mut root, Instr::I32DivU),
            Operator::I32RemS => push_instr(&mut frames, &mut root, Instr::I32RemS),
            Operator::I32RemU => push_instr(&mut frames, &mut root, Instr::I32RemU),
            Operator::I32Clz => push_instr(&mut frames, &mut root, Instr::I32Clz),
            Operator::I32Ctz => push_instr(&mut frames, &mut root, Instr::I32Ctz),
            Operator::I32Popcnt => push_instr(&mut frames, &mut root, Instr::I32Popcnt),
            Operator::I32Rotl => push_instr(&mut frames, &mut root, Instr::I32Rotl),
            Operator::I32Rotr => push_instr(&mut frames, &mut root, Instr::I32Rotr),
            Operator::I32Eq => push_instr(&mut frames, &mut root, Instr::I32Eq),
            Operator::I32Ne => push_instr(&mut frames, &mut root, Instr::I32Ne),
            Operator::I32Eqz => push_instr(&mut frames, &mut root, Instr::I32Eqz),
            Operator::I32LtS => push_instr(&mut frames, &mut root, Instr::I32LtS),
            Operator::I32LtU => push_instr(&mut frames, &mut root, Instr::I32LtU),
            Operator::I32GtS => push_instr(&mut frames, &mut root, Instr::I32GtS),
            Operator::I32GtU => push_instr(&mut frames, &mut root, Instr::I32GtU),
            Operator::I32LeS => push_instr(&mut frames, &mut root, Instr::I32LeS),
            Operator::I32GeS => push_instr(&mut frames, &mut root, Instr::I32GeS),
            Operator::I32LeU => push_instr(&mut frames, &mut root, Instr::I32LeU),
            Operator::I32GeU => push_instr(&mut frames, &mut root, Instr::I32GeU),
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
            Operator::I64ExtendI32U => push_instr(&mut frames, &mut root, Instr::I64ExtendI32U),
            Operator::I32WrapI64 => push_instr(&mut frames, &mut root, Instr::I32WrapI64),
            Operator::I64Add => push_instr(&mut frames, &mut root, Instr::I64Add),
            Operator::I64Sub => push_instr(&mut frames, &mut root, Instr::I64Sub),
            Operator::I64Mul => push_instr(&mut frames, &mut root, Instr::I64Mul),
            Operator::I64DivS => push_instr(&mut frames, &mut root, Instr::I64DivS),
            Operator::I64DivU => push_instr(&mut frames, &mut root, Instr::I64DivU),
            Operator::I64RemS => push_instr(&mut frames, &mut root, Instr::I64RemS),
            Operator::I64RemU => push_instr(&mut frames, &mut root, Instr::I64RemU),
            Operator::I64And => push_instr(&mut frames, &mut root, Instr::I64And),
            Operator::I64Or => push_instr(&mut frames, &mut root, Instr::I64Or),
            Operator::I64Xor => push_instr(&mut frames, &mut root, Instr::I64Xor),
            Operator::I64Eq => push_instr(&mut frames, &mut root, Instr::I64Eq),
            Operator::I64Eqz => {
                push_instr(&mut frames, &mut root, Instr::I64Const { value: 0 });
                push_instr(&mut frames, &mut root, Instr::I64Eq);
            }
            Operator::I64Ne => push_instr(&mut frames, &mut root, Instr::I64Ne),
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
            Operator::I64Rotl => {
                let sx = (sig.params.len() + declared_locals.len()) as u32;
                let sr = sx + 1;
                declared_locals.push(ValType::I64);
                declared_locals.push(ValType::I64);
                push_instr(&mut frames, &mut root, Instr::LocalSet { index: sr });
                push_instr(&mut frames, &mut root, Instr::LocalSet { index: sx });
                push_instr(&mut frames, &mut root, Instr::LocalGet { index: sx });
                push_instr(&mut frames, &mut root, Instr::LocalGet { index: sr });
                push_instr(&mut frames, &mut root, Instr::I64Shl);
                push_instr(&mut frames, &mut root, Instr::LocalGet { index: sx });
                push_instr(&mut frames, &mut root, Instr::I64Const { value: 0 });
                push_instr(&mut frames, &mut root, Instr::LocalGet { index: sr });
                push_instr(&mut frames, &mut root, Instr::I64Sub);
                push_instr(&mut frames, &mut root, Instr::I64ShrU);
                push_instr(&mut frames, &mut root, Instr::I64Or);
            }
            Operator::I64Rotr => {
                let sx = (sig.params.len() + declared_locals.len()) as u32;
                let sr = sx + 1;
                declared_locals.push(ValType::I64);
                declared_locals.push(ValType::I64);
                push_instr(&mut frames, &mut root, Instr::LocalSet { index: sr });
                push_instr(&mut frames, &mut root, Instr::LocalSet { index: sx });
                push_instr(&mut frames, &mut root, Instr::LocalGet { index: sx });
                push_instr(&mut frames, &mut root, Instr::LocalGet { index: sr });
                push_instr(&mut frames, &mut root, Instr::I64ShrU);
                push_instr(&mut frames, &mut root, Instr::LocalGet { index: sx });
                push_instr(&mut frames, &mut root, Instr::I64Const { value: 0 });
                push_instr(&mut frames, &mut root, Instr::LocalGet { index: sr });
                push_instr(&mut frames, &mut root, Instr::I64Sub);
                push_instr(&mut frames, &mut root, Instr::I64Shl);
                push_instr(&mut frames, &mut root, Instr::I64Or);
            }
            Operator::I32Load8S { memarg } => {
                let offset = memory_offset(memarg)?;
                push_instr(&mut frames, &mut root, Instr::I32Load8U { offset });
                push_instr(&mut frames, &mut root, Instr::I32Const { value: 24 });
                push_instr(&mut frames, &mut root, Instr::I32Shl);
                push_instr(&mut frames, &mut root, Instr::I32Const { value: 24 });
                push_instr(&mut frames, &mut root, Instr::I32ShrS);
            }
            Operator::I32Load16U { memarg } => {
                let offset = memory_offset(memarg)?;
                let offset1 = offset
                    .checked_add(1)
                    .context("i32.load16_u offset + 1 overflows u32::MAX")?;
                let sa = (sig.params.len() + declared_locals.len()) as u32;
                declared_locals.push(ValType::I32);
                push_instr(&mut frames, &mut root, Instr::LocalSet { index: sa });
                push_instr(&mut frames, &mut root, Instr::LocalGet { index: sa });
                push_instr(&mut frames, &mut root, Instr::I32Load8U { offset });
                push_instr(&mut frames, &mut root, Instr::LocalGet { index: sa });
                push_instr(&mut frames, &mut root, Instr::I32Load8U { offset: offset1 });
                push_instr(&mut frames, &mut root, Instr::I32Const { value: 8 });
                push_instr(&mut frames, &mut root, Instr::I32Shl);
                push_instr(&mut frames, &mut root, Instr::I32Or);
            }
            Operator::I32Load16S { memarg } => {
                let offset = memory_offset(memarg)?;
                let offset1 = offset
                    .checked_add(1)
                    .context("i32.load16_s offset + 1 overflows u32::MAX")?;
                let sa = (sig.params.len() + declared_locals.len()) as u32;
                declared_locals.push(ValType::I32);
                push_instr(&mut frames, &mut root, Instr::LocalSet { index: sa });
                push_instr(&mut frames, &mut root, Instr::LocalGet { index: sa });
                push_instr(&mut frames, &mut root, Instr::I32Load8U { offset });
                push_instr(&mut frames, &mut root, Instr::LocalGet { index: sa });
                push_instr(&mut frames, &mut root, Instr::I32Load8U { offset: offset1 });
                push_instr(&mut frames, &mut root, Instr::I32Const { value: 8 });
                push_instr(&mut frames, &mut root, Instr::I32Shl);
                push_instr(&mut frames, &mut root, Instr::I32Or);
                push_instr(&mut frames, &mut root, Instr::I32Const { value: 16 });
                push_instr(&mut frames, &mut root, Instr::I32Shl);
                push_instr(&mut frames, &mut root, Instr::I32Const { value: 16 });
                push_instr(&mut frames, &mut root, Instr::I32ShrS);
            }
            Operator::I32Store16 { memarg } => {
                let offset = memory_offset(memarg)?;
                let offset1 = offset
                    .checked_add(1)
                    .context("i32.store16 offset + 1 overflows u32::MAX")?;
                let sv = (sig.params.len() + declared_locals.len()) as u32;
                let sa = sv + 1;
                declared_locals.push(ValType::I32);
                declared_locals.push(ValType::I32);
                push_instr(&mut frames, &mut root, Instr::LocalSet { index: sv });
                push_instr(&mut frames, &mut root, Instr::LocalSet { index: sa });
                for instr in memory_range_check(
                    memory_pages,
                    vec![
                        Instr::LocalGet { index: sa },
                        Instr::I64ExtendI32U,
                        Instr::I64Const {
                            value: i64::from(offset) + 2,
                        },
                        Instr::I64Add,
                    ],
                )? {
                    push_instr(&mut frames, &mut root, instr);
                }
                push_instr(&mut frames, &mut root, Instr::LocalGet { index: sa });
                push_instr(&mut frames, &mut root, Instr::LocalGet { index: sv });
                push_instr(&mut frames, &mut root, Instr::I32Store8 { offset });
                push_instr(&mut frames, &mut root, Instr::LocalGet { index: sa });
                push_instr(&mut frames, &mut root, Instr::LocalGet { index: sv });
                push_instr(&mut frames, &mut root, Instr::I32Const { value: 8 });
                push_instr(&mut frames, &mut root, Instr::I32ShrU);
                push_instr(&mut frames, &mut root, Instr::I32Store8 { offset: offset1 });
            }
            Operator::I32Load { memarg } => {
                let offset = memory_offset(memarg)?;
                push_instr(&mut frames, &mut root, Instr::I32Load { offset });
            }
            Operator::I32Store { memarg } => {
                let offset = memory_offset(memarg)?;
                push_instr(&mut frames, &mut root, Instr::I32Store { offset });
            }
            Operator::I32Load8U { memarg } => {
                let offset = memory_offset(memarg)?;
                push_instr(&mut frames, &mut root, Instr::I32Load8U { offset });
            }
            Operator::I32Store8 { memarg } => {
                let offset = memory_offset(memarg)?;
                push_instr(&mut frames, &mut root, Instr::I32Store8 { offset });
            }
            Operator::F32Load { memarg } => {
                let offset = memory_offset(memarg)?;
                push_instr(&mut frames, &mut root, Instr::F32Load { offset });
            }
            Operator::F32Store { memarg } => {
                let offset = memory_offset(memarg)?;
                push_instr(&mut frames, &mut root, Instr::F32Store { offset });
            }
            Operator::I64Load { memarg } => {
                let offset = memory_offset(memarg)?;
                push_instr(&mut frames, &mut root, Instr::I64Load { offset });
            }
            Operator::I64Store { memarg } => {
                let offset = memory_offset(memarg)?;
                push_instr(&mut frames, &mut root, Instr::I64Store { offset });
            }
            Operator::F64Load { memarg } => {
                let offset = memory_offset(memarg)?;
                push_instr(&mut frames, &mut root, Instr::F64Load { offset });
            }
            Operator::F64Store { memarg } => {
                let offset = memory_offset(memarg)?;
                push_instr(&mut frames, &mut root, Instr::F64Store { offset });
            }
            Operator::MemoryFill { mem } => {
                ensure!(
                    mem == 0,
                    "multi-memory memory.fill (mem={mem}) not supported"
                );
                let s_len = (sig.params.len() + declared_locals.len()) as u32;
                let s_val = s_len + 1;
                let s_dst = s_len + 2;
                declared_locals.extend([ValType::I32, ValType::I32, ValType::I32]);
                push_instr(&mut frames, &mut root, Instr::LocalSet { index: s_len });
                push_instr(&mut frames, &mut root, Instr::LocalSet { index: s_val });
                push_instr(&mut frames, &mut root, Instr::LocalSet { index: s_dst });
                let addr = s_dst;
                for instr in memory_range_check(
                    memory_pages,
                    vec![
                        Instr::LocalGet { index: addr },
                        Instr::I64ExtendI32U,
                        Instr::LocalGet { index: s_len },
                        Instr::I64ExtendI32U,
                        Instr::I64Add,
                    ],
                )? {
                    push_instr(&mut frames, &mut root, instr);
                }
                let fill_block = Instr::Block {
                    result: None,
                    body: vec![Instr::Loop {
                        result: None,
                        body: vec![
                            Instr::LocalGet { index: s_len },
                            Instr::I32Eqz,
                            Instr::BrIf { depth: 1 },
                            Instr::LocalGet { index: s_dst },
                            Instr::LocalGet { index: s_val },
                            Instr::I32Store8 { offset: 0 },
                            Instr::LocalGet { index: s_dst },
                            Instr::I32Const { value: 1 },
                            Instr::I32Add,
                            Instr::LocalSet { index: s_dst },
                            Instr::LocalGet { index: s_len },
                            Instr::I32Const { value: 1 },
                            Instr::I32Sub,
                            Instr::LocalSet { index: s_len },
                            Instr::Br { depth: 0 },
                        ],
                    }],
                };
                push_instr(&mut frames, &mut root, fill_block);
            }
            Operator::MemoryCopy { dst_mem, src_mem } => {
                ensure!(
                    dst_mem == 0 && src_mem == 0,
                    "multi-memory memory.copy ({dst_mem}, {src_mem}) not supported"
                );
                let s_len = (sig.params.len() + declared_locals.len()) as u32;
                let s_src = s_len + 1;
                let s_dst = s_len + 2;
                declared_locals.extend([ValType::I32, ValType::I32, ValType::I32]);
                push_instr(&mut frames, &mut root, Instr::LocalSet { index: s_len });
                push_instr(&mut frames, &mut root, Instr::LocalSet { index: s_src });
                push_instr(&mut frames, &mut root, Instr::LocalSet { index: s_dst });
                for addr in [s_dst, s_src] {
                    for instr in memory_range_check(
                        memory_pages,
                        vec![
                            Instr::LocalGet { index: addr },
                            Instr::I64ExtendI32U,
                            Instr::LocalGet { index: s_len },
                            Instr::I64ExtendI32U,
                            Instr::I64Add,
                        ],
                    )? {
                        push_instr(&mut frames, &mut root, instr);
                    }
                }
                let backward_block = Instr::Block {
                    result: None,
                    body: vec![Instr::Loop {
                        result: None,
                        body: vec![
                            Instr::LocalGet { index: s_len },
                            Instr::I32Eqz,
                            Instr::BrIf { depth: 1 },
                            Instr::LocalGet { index: s_dst },
                            Instr::LocalGet { index: s_len },
                            Instr::I32Add,
                            Instr::I32Const { value: 1 },
                            Instr::I32Sub,
                            Instr::LocalGet { index: s_src },
                            Instr::LocalGet { index: s_len },
                            Instr::I32Add,
                            Instr::I32Const { value: 1 },
                            Instr::I32Sub,
                            Instr::I32Load8U { offset: 0 },
                            Instr::I32Store8 { offset: 0 },
                            Instr::LocalGet { index: s_len },
                            Instr::I32Const { value: 1 },
                            Instr::I32Sub,
                            Instr::LocalSet { index: s_len },
                            Instr::Br { depth: 0 },
                        ],
                    }],
                };
                let forward_block = Instr::Block {
                    result: None,
                    body: vec![Instr::Loop {
                        result: None,
                        body: vec![
                            Instr::LocalGet { index: s_len },
                            Instr::I32Eqz,
                            Instr::BrIf { depth: 1 },
                            Instr::LocalGet { index: s_dst },
                            Instr::LocalGet { index: s_src },
                            Instr::I32Load8U { offset: 0 },
                            Instr::I32Store8 { offset: 0 },
                            Instr::LocalGet { index: s_dst },
                            Instr::I32Const { value: 1 },
                            Instr::I32Add,
                            Instr::LocalSet { index: s_dst },
                            Instr::LocalGet { index: s_src },
                            Instr::I32Const { value: 1 },
                            Instr::I32Add,
                            Instr::LocalSet { index: s_src },
                            Instr::LocalGet { index: s_len },
                            Instr::I32Const { value: 1 },
                            Instr::I32Sub,
                            Instr::LocalSet { index: s_len },
                            Instr::Br { depth: 0 },
                        ],
                    }],
                };
                push_instr(&mut frames, &mut root, Instr::LocalGet { index: s_dst });
                push_instr(&mut frames, &mut root, Instr::LocalGet { index: s_src });
                push_instr(&mut frames, &mut root, Instr::I32GtU);
                push_instr(
                    &mut frames,
                    &mut root,
                    Instr::IfElse {
                        result: None,
                        then_body: vec![backward_block],
                        else_body: vec![forward_block],
                    },
                );
            }
            Operator::F32Add => push_instr(&mut frames, &mut root, Instr::F32Add),
            Operator::F32Sub => push_instr(&mut frames, &mut root, Instr::F32Sub),
            Operator::F32Mul => push_instr(&mut frames, &mut root, Instr::F32Mul),
            Operator::F32Div => push_instr(&mut frames, &mut root, Instr::F32Div),
            Operator::F32Neg => push_instr(&mut frames, &mut root, Instr::F32Neg),
            Operator::F32Abs => push_instr(&mut frames, &mut root, Instr::F32Abs),
            Operator::F32Sqrt => push_instr(&mut frames, &mut root, Instr::F32Sqrt),
            Operator::F32Copysign => push_instr(&mut frames, &mut root, Instr::F32Copysign),
            Operator::F32Eq => push_instr(&mut frames, &mut root, Instr::F32Eq),
            Operator::F32Ne => {
                push_instr(&mut frames, &mut root, Instr::F32Eq);
                push_instr(&mut frames, &mut root, Instr::I32Eqz);
            }
            Operator::F32Le => push_instr(&mut frames, &mut root, Instr::F32Le),
            Operator::F32Ge => push_instr(&mut frames, &mut root, Instr::F32Ge),
            Operator::I32ReinterpretF32 => {
                push_instr(&mut frames, &mut root, Instr::I32ReinterpretF32);
            }
            Operator::F32ReinterpretI32 => {
                push_instr(&mut frames, &mut root, Instr::F32ReinterpretI32);
            }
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
                            memory_pages,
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
            Operator::GlobalGet { global_index } | Operator::GlobalSet { global_index } => {
                bail!("access to Wasm global {global_index} is unsupported in Program IR v2")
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
                if (relative_depth as usize) == frames.len() {
                    ensure!(
                        sig.results.len() == 1,
                        "early return branch requires single result function"
                    );
                    let ret_idx = *early_ret_local.get_or_insert_with(|| {
                        let i = (sig.params.len() + declared_locals.len()) as u32;
                        declared_locals.push(sig.results[0]);
                        i
                    });
                    push_instr(&mut frames, &mut root, Instr::LocalSet { index: ret_idx });
                    if frames.is_empty() {
                        fallthrough_already_returned = true;
                        break;
                    }
                    push_instr(
                        &mut frames,
                        &mut root,
                        Instr::Br {
                            depth: relative_depth,
                        },
                    );
                    dead_depth = Some(0);
                } else {
                    push_instr(
                        &mut frames,
                        &mut root,
                        Instr::Br {
                            depth: relative_depth,
                        },
                    );
                    if !frames.is_empty() {
                        dead_depth = Some(0);
                    }
                }
            }
            Operator::BrIf { relative_depth } => {
                if (relative_depth as usize) == frames.len() {
                    ensure!(
                        sig.results.len() == 1,
                        "conditional return branch requires single result function"
                    );
                    let ret_idx = *early_ret_local.get_or_insert_with(|| {
                        let i = (sig.params.len() + declared_locals.len()) as u32;
                        declared_locals.push(sig.results[0]);
                        i
                    });
                    let cond_idx = (sig.params.len() + declared_locals.len()) as u32;
                    declared_locals.push(ValType::I32);
                    push_instr(&mut frames, &mut root, Instr::LocalSet { index: cond_idx });
                    push_instr(&mut frames, &mut root, Instr::LocalGet { index: cond_idx });
                    push_instr(
                        &mut frames,
                        &mut root,
                        Instr::IfElse {
                            result: None,
                            then_body: vec![
                                Instr::LocalSet { index: ret_idx },
                                Instr::Br {
                                    depth: relative_depth + 1,
                                },
                            ],
                            else_body: vec![],
                        },
                    );
                } else {
                    push_instr(
                        &mut frames,
                        &mut root,
                        Instr::BrIf {
                            depth: relative_depth,
                        },
                    );
                }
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
                if !frames.is_empty() {
                    dead_depth = Some(0);
                }
            }
            Operator::Return => {
                if frames.is_empty() {
                    if let Some(ret_idx) = early_ret_local {
                        push_instr(&mut frames, &mut root, Instr::LocalSet { index: ret_idx });
                        fallthrough_already_returned = true;
                    } else {
                        push_instr(&mut frames, &mut root, Instr::Return);
                    }
                    break;
                }
                ensure!(
                    sig.results.len() == 1,
                    "nested `return` requires single-result function"
                );
                let ret_idx = *early_ret_local.get_or_insert_with(|| {
                    let i = (sig.params.len() + declared_locals.len()) as u32;
                    declared_locals.push(sig.results[0]);
                    i
                });
                push_instr(&mut frames, &mut root, Instr::LocalSet { index: ret_idx });
                let depth = frames.len() as u32;
                push_instr(&mut frames, &mut root, Instr::Br { depth });
                dead_depth = Some(0);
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
    if let Some(ret_idx) = early_ret_local {
        if !fallthrough_already_returned {
            if matches!(root.last(), Some(Instr::Return)) {
                root.pop();
            }
            root.push(Instr::LocalSet { index: ret_idx });
        }
        root = vec![
            Instr::Block {
                result: None,
                body: root,
            },
            Instr::LocalGet { index: ret_idx },
            Instr::Return,
        ];
    } else if !matches!(root.last(), Some(Instr::Return)) {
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
    fn rejects_wasm_state_the_kernel_cannot_represent() {
        let cases = [
            (
                r#"(module (memory 1) (data (i32.const 0) "A")
                    (func (export "run") (result i32) (i32.load8_u (i32.const 0))))"#,
                "active Wasm data segments",
            ),
            (
                r#"(module (memory 1) (func $start (i32.store8 (i32.const 0) (i32.const 65)))
                    (start $start) (func (export "run") (result i32) (i32.load8_u (i32.const 0))))"#,
                "Wasm start functions",
            ),
            (
                r#"(module (memory 0)
                    (func (export "run") (result i32) (i32.load8_u (i32.const 0))))"#,
                "zero-page Wasm memory",
            ),
            (
                r#"(module (memory 1) (memory $second 1)
                    (func (export "run") (result i32) (i32.load8_u $second (i32.const 0))))"#,
                "multiple Wasm memories",
            ),
            (
                r#"(module (global (export "state") (mut i32) (i32.const 7))
                    (func (export "run") (result i32) (i32.const 0)))"#,
                "exported mutable Wasm global",
            ),
        ];
        for (source, message) in cases {
            let wasm = wat::parse_str(source).expect("synthetic Wasm fixture");
            let error = lift_wasm_function(&wasm, Some("run")).expect_err(message);
            assert!(error.to_string().contains(message), "{error:#}");
        }
    }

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
                Instr::I64ExtendI32U,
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

    #[test]
    fn lifts_scalar_ops_but_rejects_stateful_shadow_stack() {
        use wasm_encoder::{ConstExpr, GlobalSection, GlobalType, MemorySection, MemoryType};

        let mut types = TypeSection::new();
        types
            .ty()
            .function([WasmVal::I32, WasmVal::I32], [WasmVal::I32]); // 0: rem_u
        types
            .ty()
            .function([WasmVal::F32, WasmVal::F32], [WasmVal::F32]); // 1: copysign
        types
            .ty()
            .function([WasmVal::F32, WasmVal::F32], [WasmVal::I32]); // 2: ne/le/ge
        types.ty().function([WasmVal::F32], [WasmVal::I32]); // 3: reinterpret

        let mut funcs = FunctionSection::new();
        funcs.function(0); // 0: remu
        funcs.function(1); // 1: cs
        funcs.function(2); // 2: f32_cmp
        funcs.function(3); // 3: reinterpret_rt
        funcs.function(0); // 4: shadow_stack

        let mut mems = MemorySection::new();
        mems.memory(MemoryType {
            minimum: 2,
            maximum: None,
            memory64: false,
            shared: false,
            page_size_log2: None,
        });

        let mut globals = GlobalSection::new();
        globals.global(
            GlobalType {
                val_type: WasmVal::I32,
                mutable: true,
                shared: false,
            },
            &ConstExpr::i32_const(65536),
        );

        let mut exports = ExportSection::new();
        exports.export("remu", ExportKind::Func, 0);
        exports.export("cs", ExportKind::Func, 1);
        exports.export("f32_cmp", ExportKind::Func, 2);
        exports.export("reinterpret_rt", ExportKind::Func, 3);
        exports.export("shadow_stack", ExportKind::Func, 4);

        let mut code = CodeSection::new();
        // 0: rem_u
        let mut f0 = Function::new([]);
        f0.instruction(&wasm_encoder::Instruction::LocalGet(0));
        f0.instruction(&wasm_encoder::Instruction::LocalGet(1));
        f0.instruction(&wasm_encoder::Instruction::I32RemU);
        f0.instruction(&wasm_encoder::Instruction::End);
        code.function(&f0);

        // 1: f32.copysign
        let mut f1 = Function::new([]);
        f1.instruction(&wasm_encoder::Instruction::LocalGet(0));
        f1.instruction(&wasm_encoder::Instruction::LocalGet(1));
        f1.instruction(&wasm_encoder::Instruction::F32Copysign);
        f1.instruction(&wasm_encoder::Instruction::End);
        code.function(&f1);

        // 2: (a != b) | (a <= b) | (a >= b)
        let mut f2 = Function::new([]);
        f2.instruction(&wasm_encoder::Instruction::LocalGet(0));
        f2.instruction(&wasm_encoder::Instruction::LocalGet(1));
        f2.instruction(&wasm_encoder::Instruction::F32Ne);
        f2.instruction(&wasm_encoder::Instruction::LocalGet(0));
        f2.instruction(&wasm_encoder::Instruction::LocalGet(1));
        f2.instruction(&wasm_encoder::Instruction::F32Le);
        f2.instruction(&wasm_encoder::Instruction::LocalGet(0));
        f2.instruction(&wasm_encoder::Instruction::LocalGet(1));
        f2.instruction(&wasm_encoder::Instruction::F32Ge);
        f2.instruction(&wasm_encoder::Instruction::I32Or);
        f2.instruction(&wasm_encoder::Instruction::I32Or);
        f2.instruction(&wasm_encoder::Instruction::End);
        code.function(&f2);

        // 3: i32.reinterpret_f32(f32.reinterpret_i32(i32.reinterpret_f32(x)))
        let mut f3 = Function::new([]);
        f3.instruction(&wasm_encoder::Instruction::LocalGet(0));
        f3.instruction(&wasm_encoder::Instruction::I32ReinterpretF32);
        f3.instruction(&wasm_encoder::Instruction::F32ReinterpretI32);
        f3.instruction(&wasm_encoder::Instruction::I32ReinterpretF32);
        f3.instruction(&wasm_encoder::Instruction::End);
        code.function(&f3);

        // 4: leaf shadow-stack allocation via global 0
        let mut f4 = Function::new([(1, WasmVal::I32)]);
        f4.instruction(&wasm_encoder::Instruction::GlobalGet(0));
        f4.instruction(&wasm_encoder::Instruction::I32Const(16));
        f4.instruction(&wasm_encoder::Instruction::I32Sub);
        f4.instruction(&wasm_encoder::Instruction::LocalTee(2));
        f4.instruction(&wasm_encoder::Instruction::GlobalSet(0));
        f4.instruction(&wasm_encoder::Instruction::LocalGet(2));
        f4.instruction(&wasm_encoder::Instruction::LocalGet(0));
        f4.instruction(&wasm_encoder::Instruction::LocalGet(1));
        f4.instruction(&wasm_encoder::Instruction::I32Add);
        f4.instruction(&wasm_encoder::Instruction::I32Store(wasm_encoder::MemArg {
            offset: 0,
            align: 2,
            memory_index: 0,
        }));
        f4.instruction(&wasm_encoder::Instruction::LocalGet(2));
        f4.instruction(&wasm_encoder::Instruction::I32Load(wasm_encoder::MemArg {
            offset: 0,
            align: 2,
            memory_index: 0,
        }));
        f4.instruction(&wasm_encoder::Instruction::LocalGet(2));
        f4.instruction(&wasm_encoder::Instruction::I32Const(16));
        f4.instruction(&wasm_encoder::Instruction::I32Add);
        f4.instruction(&wasm_encoder::Instruction::GlobalSet(0));
        f4.instruction(&wasm_encoder::Instruction::End);
        code.function(&f4);

        let mut wm = WasmModule::new();
        wm.section(&types);
        wm.section(&funcs);
        wm.section(&mems);
        wm.section(&globals);
        wm.section(&exports);
        wm.section(&code);
        let wasm_bytes = wm.finish();

        for name in ["remu", "cs", "f32_cmp", "reinterpret_rt"] {
            let lifted = lift_wasm_function(&wasm_bytes, Some(name)).expect(name);
            let lowered = lower_module(&lifted).expect("re-lower lifted");
            assert_ne!(lowered.len(), 0);
        }
        let error = lift_wasm_function(&wasm_bytes, Some("shadow_stack")).unwrap_err();
        assert!(error.to_string().contains("access to Wasm global 0"));
    }

    #[test]
    fn lifts_nested_return_rotl_rotr_and_load16_store16() {
        use wasm_encoder::{MemorySection, MemoryType};

        let mut types = TypeSection::new();
        types.ty().function([WasmVal::I32], [WasmVal::I32]); // 0: nested return
        types
            .ty()
            .function([WasmVal::I32, WasmVal::I32], [WasmVal::I32]); // 1: rot / mem16

        let mut funcs = FunctionSection::new();
        funcs.function(0); // 0: nested_ret
        funcs.function(1); // 1: rotl32
        funcs.function(1); // 2: load16s_store16

        let mut mems = MemorySection::new();
        mems.memory(MemoryType {
            minimum: 1,
            maximum: None,
            memory64: false,
            shared: false,
            page_size_log2: None,
        });

        let mut exports = ExportSection::new();
        exports.export("nested_ret", ExportKind::Func, 0);
        exports.export("rotl32", ExportKind::Func, 1);
        exports.export("load16s_store16", ExportKind::Func, 2);

        let mut code = CodeSection::new();
        // 0: if (x < 0) { return -x; } else { x + 10 }
        let mut f0 = Function::new([]);
        f0.instruction(&wasm_encoder::Instruction::LocalGet(0));
        f0.instruction(&wasm_encoder::Instruction::I32Const(0));
        f0.instruction(&wasm_encoder::Instruction::I32LtS);
        f0.instruction(&wasm_encoder::Instruction::If(
            wasm_encoder::BlockType::Empty,
        ));
        f0.instruction(&wasm_encoder::Instruction::I32Const(0));
        f0.instruction(&wasm_encoder::Instruction::LocalGet(0));
        f0.instruction(&wasm_encoder::Instruction::I32Sub);
        f0.instruction(&wasm_encoder::Instruction::Return);
        f0.instruction(&wasm_encoder::Instruction::End);
        f0.instruction(&wasm_encoder::Instruction::LocalGet(0));
        f0.instruction(&wasm_encoder::Instruction::I32Const(10));
        f0.instruction(&wasm_encoder::Instruction::I32Add);
        f0.instruction(&wasm_encoder::Instruction::End);
        code.function(&f0);

        // 1: i32.rotl(a, b) ^ i32.rotr(b, a)
        let mut f1 = Function::new([]);
        f1.instruction(&wasm_encoder::Instruction::LocalGet(0));
        f1.instruction(&wasm_encoder::Instruction::LocalGet(1));
        f1.instruction(&wasm_encoder::Instruction::I32Rotl);
        f1.instruction(&wasm_encoder::Instruction::LocalGet(1));
        f1.instruction(&wasm_encoder::Instruction::LocalGet(0));
        f1.instruction(&wasm_encoder::Instruction::I32Rotr);
        f1.instruction(&wasm_encoder::Instruction::I32Xor);
        f1.instruction(&wasm_encoder::Instruction::End);
        code.function(&f1);

        // 2: mem16[p] = v; return load16_s(p)
        let mut f2 = Function::new([]);
        f2.instruction(&wasm_encoder::Instruction::LocalGet(0));
        f2.instruction(&wasm_encoder::Instruction::LocalGet(1));
        f2.instruction(&wasm_encoder::Instruction::I32Store16(
            wasm_encoder::MemArg {
                offset: 2,
                align: 1,
                memory_index: 0,
            },
        ));
        f2.instruction(&wasm_encoder::Instruction::LocalGet(0));
        f2.instruction(&wasm_encoder::Instruction::I32Load16S(
            wasm_encoder::MemArg {
                offset: 2,
                align: 1,
                memory_index: 0,
            },
        ));
        f2.instruction(&wasm_encoder::Instruction::End);
        code.function(&f2);

        let mut wm = WasmModule::new();
        wm.section(&types);
        wm.section(&funcs);
        wm.section(&mems);
        wm.section(&exports);
        wm.section(&code);
        let wasm_bytes = wm.finish();

        for name in ["nested_ret", "rotl32", "load16s_store16"] {
            let lifted = lift_wasm_function(&wasm_bytes, Some(name)).expect(name);
            let lowered = lower_module(&lifted).expect("re-lower lifted");
            assert_ne!(lowered.len(), 0);
        }
    }
}
