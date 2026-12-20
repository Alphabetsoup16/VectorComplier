use thiserror::Error;
use vc_ir::{Instr as IrInstr, Module as IrModule, ValType};
use wasm_encoder::{
    BlockType, CodeSection, EntityType, ExportKind, ExportSection, Function, FunctionSection,
    ImportSection, Instruction as WasmInstr, MemArg, MemorySection, MemoryType,
    Module as WasmModule, TypeSection, ValType as WasmValType,
};

#[derive(Debug, Error)]
pub enum LowerError {
    #[error(transparent)]
    Validation(#[from] vc_ir::ValidationError),
    #[error("lower internal error: function body must end with return")]
    MissingReturn,
    #[error("component lowering error: {0}")]
    Component(String),
}

fn map_valtype(t: ValType) -> WasmValType {
    match t {
        ValType::I32 => WasmValType::I32,
        ValType::I64 => WasmValType::I64,
        ValType::F32 => WasmValType::F32,
        ValType::F64 => WasmValType::F64,
    }
}

fn map_block_type(result: Option<ValType>) -> BlockType {
    match result {
        None => BlockType::Empty,
        Some(t) => BlockType::Result(map_valtype(t)),
    }
}

fn wasm_local_groups(locals: &[ValType]) -> Vec<(u32, WasmValType)> {
    if locals.is_empty() {
        return vec![];
    }

    let mut out: Vec<(u32, WasmValType)> = vec![];
    let mut cur_ty = locals[0];
    let mut cur_count = 1u32;
    for &ty in &locals[1..] {
        if ty == cur_ty {
            cur_count += 1;
        } else {
            out.push((cur_count, map_valtype(cur_ty)));
            cur_ty = ty;
            cur_count = 1;
        }
    }
    out.push((cur_count, map_valtype(cur_ty)));
    out
}

fn lower_instr_list(
    instrs: &[IrInstr],
    func: &mut Function,
    num_imports: u32,
) -> Result<(), LowerError> {
    for instr in instrs {
        match instr {
            IrInstr::I32Const { value } => {
                func.instruction(&WasmInstr::I32Const(*value));
            }
            IrInstr::I64Const { value } => {
                func.instruction(&WasmInstr::I64Const(*value));
            }
            IrInstr::F32Const { value } => {
                func.instruction(&WasmInstr::F32Const((*value).into()));
            }
            IrInstr::F64Const { value } => {
                func.instruction(&WasmInstr::F64Const((*value).into()));
            }
            IrInstr::I32Add => {
                func.instruction(&WasmInstr::I32Add);
            }
            IrInstr::I32Sub => {
                func.instruction(&WasmInstr::I32Sub);
            }
            IrInstr::I32Mul => {
                func.instruction(&WasmInstr::I32Mul);
            }
            IrInstr::I32And => {
                func.instruction(&WasmInstr::I32And);
            }
            IrInstr::I32Or => {
                func.instruction(&WasmInstr::I32Or);
            }
            IrInstr::I32Xor => {
                func.instruction(&WasmInstr::I32Xor);
            }
            IrInstr::I32Shl => {
                func.instruction(&WasmInstr::I32Shl);
            }
            IrInstr::I32ShrS => {
                func.instruction(&WasmInstr::I32ShrS);
            }
            IrInstr::I32ShrU => {
                func.instruction(&WasmInstr::I32ShrU);
            }
            IrInstr::I32DivS => {
                func.instruction(&WasmInstr::I32DivS);
            }
            IrInstr::I32DivU => {
                func.instruction(&WasmInstr::I32DivU);
            }
            IrInstr::I32RemS => {
                func.instruction(&WasmInstr::I32RemS);
            }
            IrInstr::I32RemU => {
                func.instruction(&WasmInstr::I32RemU);
            }
            IrInstr::I32Ne => {
                func.instruction(&WasmInstr::I32Ne);
            }
            IrInstr::I32Eq => {
                func.instruction(&WasmInstr::I32Eq);
            }
            IrInstr::I32Eqz => {
                func.instruction(&WasmInstr::I32Eqz);
            }
            IrInstr::I32LtS => {
                func.instruction(&WasmInstr::I32LtS);
            }
            IrInstr::I32LtU => {
                func.instruction(&WasmInstr::I32LtU);
            }
            IrInstr::I32GtS => {
                func.instruction(&WasmInstr::I32GtS);
            }
            IrInstr::I32GtU => {
                func.instruction(&WasmInstr::I32GtU);
            }
            IrInstr::I32LeS => {
                func.instruction(&WasmInstr::I32LeS);
            }
            IrInstr::I32LeU => {
                func.instruction(&WasmInstr::I32LeU);
            }
            IrInstr::I32GeS => {
                func.instruction(&WasmInstr::I32GeS);
            }
            IrInstr::I32GeU => {
                func.instruction(&WasmInstr::I32GeU);
            }
            IrInstr::I32Clz => {
                func.instruction(&WasmInstr::I32Clz);
            }
            IrInstr::I32Ctz => {
                func.instruction(&WasmInstr::I32Ctz);
            }
            IrInstr::I32Popcnt => {
                func.instruction(&WasmInstr::I32Popcnt);
            }
            IrInstr::I32Rotl => {
                func.instruction(&WasmInstr::I32Rotl);
            }
            IrInstr::I32Rotr => {
                func.instruction(&WasmInstr::I32Rotr);
            }
            IrInstr::Select => {
                func.instruction(&WasmInstr::Select);
            }
            IrInstr::I32TruncF32S => {
                func.instruction(&WasmInstr::I32TruncF32S);
            }
            IrInstr::F32ConvertI32S => {
                func.instruction(&WasmInstr::F32ConvertI32S);
            }
            IrInstr::I64ExtendI32S => {
                func.instruction(&WasmInstr::I64ExtendI32S);
            }
            IrInstr::I64ExtendI32U => {
                func.instruction(&WasmInstr::I64ExtendI32U);
            }
            IrInstr::I32WrapI64 => {
                func.instruction(&WasmInstr::I32WrapI64);
            }
            IrInstr::I64Add => {
                func.instruction(&WasmInstr::I64Add);
            }
            IrInstr::I64Sub => {
                func.instruction(&WasmInstr::I64Sub);
            }
            IrInstr::I64Mul => {
                func.instruction(&WasmInstr::I64Mul);
            }
            IrInstr::I64DivS => {
                func.instruction(&WasmInstr::I64DivS);
            }
            IrInstr::I64DivU => {
                func.instruction(&WasmInstr::I64DivU);
            }
            IrInstr::I64RemS => {
                func.instruction(&WasmInstr::I64RemS);
            }
            IrInstr::I64RemU => {
                func.instruction(&WasmInstr::I64RemU);
            }
            IrInstr::I64And => {
                func.instruction(&WasmInstr::I64And);
            }
            IrInstr::I64Or => {
                func.instruction(&WasmInstr::I64Or);
            }
            IrInstr::I64Xor => {
                func.instruction(&WasmInstr::I64Xor);
            }
            IrInstr::I64Eq => {
                func.instruction(&WasmInstr::I64Eq);
            }
            IrInstr::I64Ne => {
                func.instruction(&WasmInstr::I64Ne);
            }
            IrInstr::I64LtS => {
                func.instruction(&WasmInstr::I64LtS);
            }
            IrInstr::I64LtU => {
                func.instruction(&WasmInstr::I64LtU);
            }
            IrInstr::I64GtS => {
                func.instruction(&WasmInstr::I64GtS);
            }
            IrInstr::I64GtU => {
                func.instruction(&WasmInstr::I64GtU);
            }
            IrInstr::I64Shl => {
                func.instruction(&WasmInstr::I64Shl);
            }
            IrInstr::I64ShrS => {
                func.instruction(&WasmInstr::I64ShrS);
            }
            IrInstr::I64ShrU => {
                func.instruction(&WasmInstr::I64ShrU);
            }
            IrInstr::I32Load { offset } => {
                func.instruction(&WasmInstr::I32Load(MemArg {
                    offset: u64::from(*offset),
                    align: 2,
                    memory_index: 0,
                }));
            }
            IrInstr::I32Store { offset } => {
                func.instruction(&WasmInstr::I32Store(MemArg {
                    offset: u64::from(*offset),
                    align: 2,
                    memory_index: 0,
                }));
            }
            IrInstr::I32Load8U { offset } => {
                func.instruction(&WasmInstr::I32Load8U(MemArg {
                    offset: u64::from(*offset),
                    align: 0,
                    memory_index: 0,
                }));
            }
            IrInstr::I32Store8 { offset } => {
                func.instruction(&WasmInstr::I32Store8(MemArg {
                    offset: u64::from(*offset),
                    align: 0,
                    memory_index: 0,
                }));
            }
            IrInstr::F32Load { offset } => {
                func.instruction(&WasmInstr::F32Load(MemArg {
                    offset: u64::from(*offset),
                    align: 2,
                    memory_index: 0,
                }));
            }
            IrInstr::F32Store { offset } => {
                func.instruction(&WasmInstr::F32Store(MemArg {
                    offset: u64::from(*offset),
                    align: 2,
                    memory_index: 0,
                }));
            }
            IrInstr::I64Load { offset } => {
                func.instruction(&WasmInstr::I64Load(MemArg {
                    offset: u64::from(*offset),
                    align: 3,
                    memory_index: 0,
                }));
            }
            IrInstr::I64Store { offset } => {
                func.instruction(&WasmInstr::I64Store(MemArg {
                    offset: u64::from(*offset),
                    align: 3,
                    memory_index: 0,
                }));
            }
            IrInstr::F64Load { offset } => {
                func.instruction(&WasmInstr::F64Load(MemArg {
                    offset: u64::from(*offset),
                    align: 3,
                    memory_index: 0,
                }));
            }
            IrInstr::F64Store { offset } => {
                func.instruction(&WasmInstr::F64Store(MemArg {
                    offset: u64::from(*offset),
                    align: 3,
                    memory_index: 0,
                }));
            }
            IrInstr::F32Add => {
                func.instruction(&WasmInstr::F32Add);
            }
            IrInstr::F32Sub => {
                func.instruction(&WasmInstr::F32Sub);
            }
            IrInstr::F32Mul => {
                func.instruction(&WasmInstr::F32Mul);
            }
            IrInstr::F32Div => {
                func.instruction(&WasmInstr::F32Div);
            }
            IrInstr::F32Neg => {
                func.instruction(&WasmInstr::F32Neg);
            }
            IrInstr::F32Abs => {
                func.instruction(&WasmInstr::F32Abs);
            }
            IrInstr::F32Sqrt => {
                func.instruction(&WasmInstr::F32Sqrt);
            }
            IrInstr::F32Copysign => {
                func.instruction(&WasmInstr::F32Copysign);
            }
            IrInstr::F32Eq => {
                func.instruction(&WasmInstr::F32Eq);
            }
            IrInstr::F32Le => {
                func.instruction(&WasmInstr::F32Le);
            }
            IrInstr::F32Ge => {
                func.instruction(&WasmInstr::F32Ge);
            }
            IrInstr::I32ReinterpretF32 => {
                func.instruction(&WasmInstr::I32ReinterpretF32);
            }
            IrInstr::F32ReinterpretI32 => {
                func.instruction(&WasmInstr::F32ReinterpretI32);
            }
            IrInstr::F32Gt => {
                func.instruction(&WasmInstr::F32Gt);
            }
            IrInstr::F32Lt => {
                func.instruction(&WasmInstr::F32Lt);
            }
            IrInstr::F64Add => {
                func.instruction(&WasmInstr::F64Add);
            }
            IrInstr::F64Sub => {
                func.instruction(&WasmInstr::F64Sub);
            }
            IrInstr::F64Mul => {
                func.instruction(&WasmInstr::F64Mul);
            }
            IrInstr::F64Div => {
                func.instruction(&WasmInstr::F64Div);
            }
            IrInstr::F64Neg => {
                func.instruction(&WasmInstr::F64Neg);
            }
            IrInstr::F64Abs => {
                func.instruction(&WasmInstr::F64Abs);
            }
            IrInstr::F64Gt => {
                func.instruction(&WasmInstr::F64Gt);
            }
            IrInstr::F64Lt => {
                func.instruction(&WasmInstr::F64Lt);
            }
            IrInstr::Drop => {
                func.instruction(&WasmInstr::Drop);
            }
            IrInstr::LocalGet { index } => {
                func.instruction(&WasmInstr::LocalGet(*index));
            }
            IrInstr::LocalSet { index } => {
                func.instruction(&WasmInstr::LocalSet(*index));
            }
            IrInstr::Block { result, body } => {
                func.instruction(&WasmInstr::Block(map_block_type(*result)));
                lower_instr_list(body, func, num_imports)?;
                func.instruction(&WasmInstr::End);
            }
            IrInstr::Loop { result, body } => {
                func.instruction(&WasmInstr::Loop(map_block_type(*result)));
                lower_instr_list(body, func, num_imports)?;
                func.instruction(&WasmInstr::End);
            }
            IrInstr::Br { depth } => {
                func.instruction(&WasmInstr::Br(*depth));
            }
            IrInstr::BrIf { depth } => {
                func.instruction(&WasmInstr::BrIf(*depth));
            }
            IrInstr::IfElse {
                result,
                then_body,
                else_body,
            } => {
                func.instruction(&WasmInstr::If(map_block_type(*result)));
                lower_instr_list(then_body, func, num_imports)?;
                func.instruction(&WasmInstr::Else);
                lower_instr_list(else_body, func, num_imports)?;
                func.instruction(&WasmInstr::End);
            }
            IrInstr::CallImport { index } => {
                func.instruction(&WasmInstr::Call(*index));
            }
            IrInstr::CallLocal { index } => {
                func.instruction(&WasmInstr::Call(num_imports + *index));
            }
            IrInstr::Return => {
                return Err(LowerError::MissingReturn);
            }
        }
    }
    Ok(())
}

fn lower_cabi_realloc_fn() -> Function {
    // Signature: (old_ptr: i32, old_size: i32, align: i32, new_size: i32) -> i32
    // Stores bump cursor at linear memory address 4092 (starting at 4096 if < 4096)
    // so core modules require zero Wasm globals or data sections under strict firewalls.
    // Local 4 = ptr, Local 5 = end, Local 6 = cur_cursor
    let mut f = Function::new([(3, WasmValType::I32)]);
    let cursor_mem = MemArg {
        offset: 0,
        align: 2,
        memory_index: 0,
    };

    // Reject new_size < 0 or align <= 0 or (align & (align - 1)) != 0
    f.instruction(&WasmInstr::LocalGet(3));
    f.instruction(&WasmInstr::I32Const(0));
    f.instruction(&WasmInstr::I32LtS);
    f.instruction(&WasmInstr::LocalGet(2));
    f.instruction(&WasmInstr::I32Const(0));
    f.instruction(&WasmInstr::I32LeS);
    f.instruction(&WasmInstr::I32Or);
    f.instruction(&WasmInstr::LocalGet(2));
    f.instruction(&WasmInstr::LocalGet(2));
    f.instruction(&WasmInstr::I32Const(1));
    f.instruction(&WasmInstr::I32Sub);
    f.instruction(&WasmInstr::I32And);
    f.instruction(&WasmInstr::I32Const(0));
    f.instruction(&WasmInstr::I32Ne);
    f.instruction(&WasmInstr::I32Or);
    f.instruction(&WasmInstr::If(BlockType::Empty));
    f.instruction(&WasmInstr::Unreachable);
    f.instruction(&WasmInstr::End);

    // cur_cursor = max(mem[ARENA_CURSOR_ADDR], ARENA_BASE_ADDR) using unsigned comparison
    f.instruction(&WasmInstr::I32Const(vc_ir::ARENA_CURSOR_ADDR as i32));
    f.instruction(&WasmInstr::I32Load(cursor_mem));
    f.instruction(&WasmInstr::LocalTee(6));
    f.instruction(&WasmInstr::I32Const(vc_ir::ARENA_BASE_ADDR as i32));
    f.instruction(&WasmInstr::I32LtU);
    f.instruction(&WasmInstr::If(BlockType::Result(WasmValType::I32)));
    f.instruction(&WasmInstr::I32Const(vc_ir::ARENA_BASE_ADDR as i32));
    f.instruction(&WasmInstr::Else);
    f.instruction(&WasmInstr::LocalGet(6));
    f.instruction(&WasmInstr::End);

    // ptr = (cur_cursor + (align - 1)) & !(align - 1)
    f.instruction(&WasmInstr::LocalGet(2));
    f.instruction(&WasmInstr::I32Const(1));
    f.instruction(&WasmInstr::I32Sub);
    f.instruction(&WasmInstr::I32Add);
    f.instruction(&WasmInstr::LocalGet(2));
    f.instruction(&WasmInstr::I32Const(1));
    f.instruction(&WasmInstr::I32Sub);
    f.instruction(&WasmInstr::I32Const(-1));
    f.instruction(&WasmInstr::I32Xor);
    f.instruction(&WasmInstr::I32And);
    f.instruction(&WasmInstr::LocalTee(4));

    // end = ptr + new_size; trap on u32 wraparound
    f.instruction(&WasmInstr::LocalGet(3));
    f.instruction(&WasmInstr::I32Add);
    f.instruction(&WasmInstr::LocalTee(5));
    f.instruction(&WasmInstr::LocalGet(4));
    f.instruction(&WasmInstr::I32LtU);
    f.instruction(&WasmInstr::If(BlockType::Empty));
    f.instruction(&WasmInstr::Unreachable);
    f.instruction(&WasmInstr::End);

    // Grow memory if end > (memory.size << 16)
    f.instruction(&WasmInstr::LocalGet(5));
    f.instruction(&WasmInstr::MemorySize(0));
    f.instruction(&WasmInstr::I32Const(16));
    f.instruction(&WasmInstr::I32Shl);
    f.instruction(&WasmInstr::I32GtU);
    f.instruction(&WasmInstr::If(BlockType::Empty));
    f.instruction(&WasmInstr::LocalGet(5));
    f.instruction(&WasmInstr::MemorySize(0));
    f.instruction(&WasmInstr::I32Const(16));
    f.instruction(&WasmInstr::I32Shl);
    f.instruction(&WasmInstr::I32Sub);
    f.instruction(&WasmInstr::I32Const(65535));
    f.instruction(&WasmInstr::I32Add);
    f.instruction(&WasmInstr::I32Const(16));
    f.instruction(&WasmInstr::I32ShrU);
    f.instruction(&WasmInstr::MemoryGrow(0));
    f.instruction(&WasmInstr::I32Const(-1));
    f.instruction(&WasmInstr::I32Eq);
    f.instruction(&WasmInstr::If(BlockType::Empty));
    f.instruction(&WasmInstr::Unreachable);
    f.instruction(&WasmInstr::End);
    f.instruction(&WasmInstr::End);

    // mem[ARENA_CURSOR_ADDR] = end; return ptr
    f.instruction(&WasmInstr::I32Const(vc_ir::ARENA_CURSOR_ADDR as i32));
    f.instruction(&WasmInstr::LocalGet(5));
    f.instruction(&WasmInstr::I32Store(cursor_mem));
    f.instruction(&WasmInstr::LocalGet(4));
    f.instruction(&WasmInstr::Return);
    f.instruction(&WasmInstr::End);
    f
}

pub fn lower_module(module: &IrModule) -> Result<Vec<u8>, LowerError> {
    lower_module_internal(module, false, false)
}

pub(crate) fn lower_module_with_cabi_realloc(
    module: &IrModule,
    force_memory: bool,
) -> Result<Vec<u8>, LowerError> {
    lower_module_internal(module, true, force_memory)
}

fn lower_module_internal(
    module: &IrModule,
    include_cabi_realloc: bool,
    force_memory: bool,
) -> Result<Vec<u8>, LowerError> {
    vc_ir::validate_module(module)?;

    let sig = &module.func.sig;
    let num_imports = module.imports.len() as u32;
    let num_helpers = module.helpers.len() as u32;
    let mem_pages = module
        .memory_pages
        .or_else(|| (include_cabi_realloc && force_memory).then_some(1));
    let emit_realloc = include_cabi_realloc && mem_pages.is_some();

    let mut wasm_mod = WasmModule::new();

    let mut types = TypeSection::new();
    for imp in &module.imports {
        let p: Vec<WasmValType> = imp.sig.params.iter().copied().map(map_valtype).collect();
        let r: Vec<WasmValType> = imp.sig.results.iter().copied().map(map_valtype).collect();
        types.ty().function(p, r);
    }
    for h in &module.helpers {
        let p: Vec<WasmValType> = h.sig.params.iter().copied().map(map_valtype).collect();
        let r: Vec<WasmValType> = h.sig.results.iter().copied().map(map_valtype).collect();
        types.ty().function(p, r);
    }
    let params_wasm: Vec<WasmValType> = sig.params.iter().copied().map(map_valtype).collect();
    let results_wasm: Vec<WasmValType> = sig.results.iter().copied().map(map_valtype).collect();
    types.ty().function(params_wasm, results_wasm);
    if emit_realloc {
        types.ty().function(
            [
                WasmValType::I32,
                WasmValType::I32,
                WasmValType::I32,
                WasmValType::I32,
            ],
            [WasmValType::I32],
        );
    }
    wasm_mod.section(&types);

    if !module.imports.is_empty() {
        let mut imports_sec = ImportSection::new();
        for (i, imp) in module.imports.iter().enumerate() {
            imports_sec.import(&imp.module, &imp.name, EntityType::Function(i as u32));
        }
        wasm_mod.section(&imports_sec);
    }

    let mut funcs = FunctionSection::new();
    for i in 0..num_helpers {
        funcs.function(num_imports + i);
    }
    funcs.function(num_imports + num_helpers);
    if emit_realloc {
        funcs.function(num_imports + num_helpers + 1);
    }
    wasm_mod.section(&funcs);

    if let Some(pages) = mem_pages {
        let mut memories = MemorySection::new();
        let max_pages = if emit_realloc {
            u64::from(pages.max(4))
        } else {
            u64::from(pages)
        };
        memories.memory(MemoryType {
            minimum: u64::from(pages),
            maximum: Some(max_pages),
            memory64: false,
            shared: false,
            page_size_log2: None,
        });
        wasm_mod.section(&memories);
    }

    let mut exports = ExportSection::new();
    exports.export(
        module.export_name.as_str(),
        ExportKind::Func,
        num_imports + num_helpers,
    );
    if mem_pages.is_some() {
        exports.export("memory", ExportKind::Memory, 0);
    }
    if emit_realloc {
        exports.export(
            "cabi_realloc",
            ExportKind::Func,
            num_imports + num_helpers + 1,
        );
    }
    wasm_mod.section(&exports);

    let mut codes = CodeSection::new();
    for h in &module.helpers {
        let h_locals = wasm_local_groups(&h.locals);
        let mut hf = Function::new(h_locals);
        let (ret, main) = h.body.split_last().ok_or(LowerError::MissingReturn)?;
        if !matches!(ret, IrInstr::Return) {
            return Err(LowerError::MissingReturn);
        }
        lower_instr_list(main, &mut hf, num_imports)?;
        hf.instruction(&WasmInstr::Return);
        hf.instruction(&WasmInstr::End);
        codes.function(&hf);
    }

    let local_groups = wasm_local_groups(&module.func.locals);
    let mut func = Function::new(local_groups);

    let body = &module.func.body;
    let (ret, main) = body.split_last().ok_or(LowerError::MissingReturn)?;
    if !matches!(ret, IrInstr::Return) {
        return Err(LowerError::MissingReturn);
    }

    lower_instr_list(main, &mut func, num_imports)?;
    func.instruction(&WasmInstr::Return);
    func.instruction(&WasmInstr::End);
    codes.function(&func);

    if emit_realloc {
        codes.function(&lower_cabi_realloc_fn());
    }

    wasm_mod.section(&codes);

    Ok(wasm_mod.finish())
}
