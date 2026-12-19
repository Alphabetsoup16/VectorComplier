//! Auto-vectorizing WebAssembly SIMD (`v128`, 4-lane `f32x4`/`i32x4`) lowerer (`v27`).
//!
//! Emits runtime aliasing guards for array-writing kernels (`dst == src || disjoint`),
//! a 4-wide `v128` main loop (`while i + 4 <= len`), horizontal lane reduction for
//! `sum`/`dot_product`, and an exact scalar epilogue for any trailing `len % 4` elements.

use serde::{Deserialize, Serialize};
use vc_ir::Module as IrModule;
use wasm_encoder::{
    BlockType, CodeSection, ExportKind, ExportSection, Function, FunctionSection,
    Instruction as WasmInstr, MemArg, MemorySection, MemoryType, Module as WasmModule, TypeSection,
    ValType as WasmValType,
};
use wasmparser::{Validator, WasmFeatures};

use crate::lower::{lower_module, LowerError};
use crate::vectorize::{analyze_vectorizable_kernel, ElemType, VectorKernelKind, VectorKernelPlan};

const V128_MEMARG: MemArg = MemArg {
    offset: 0,
    align: 2, // 4-byte alignment (safe for arbitrary i32/f32 slices)
    memory_index: 0,
};

const SCALAR_MEMARG: MemArg = MemArg {
    offset: 0,
    align: 2,
    memory_index: 0,
};

/// Result of lowering a Program IR v2 module with SIMD (`v128`) auto-vectorization.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct SimdLowerReport {
    pub wasm: Vec<u8>,
    pub vectorized: bool,
    pub pattern: Option<String>,
    pub lanes: usize,
    pub simd_opcodes: Vec<String>,
}

fn emit_ptr_addr(func: &mut Function, ptr_param: u32, idx_local: u32) {
    func.instruction(&WasmInstr::LocalGet(ptr_param));
    func.instruction(&WasmInstr::LocalGet(idx_local));
    func.instruction(&WasmInstr::I32Const(2));
    func.instruction(&WasmInstr::I32Shl);
    func.instruction(&WasmInstr::I32Add);
}

fn emit_no_overlap_check(
    func: &mut Function,
    dst: u32,
    src: u32,
    len_param: u32,
    byte_len_local: u32,
) {
    // `(dst == src) | (dst >=u src + byte_len) | (src >=u dst + byte_len)`
    func.instruction(&WasmInstr::LocalGet(len_param));
    func.instruction(&WasmInstr::I32Const(2));
    func.instruction(&WasmInstr::I32Shl);
    func.instruction(&WasmInstr::LocalSet(byte_len_local));

    func.instruction(&WasmInstr::LocalGet(dst));
    func.instruction(&WasmInstr::LocalGet(src));
    func.instruction(&WasmInstr::I32Eq);

    func.instruction(&WasmInstr::LocalGet(dst));
    func.instruction(&WasmInstr::LocalGet(src));
    func.instruction(&WasmInstr::LocalGet(byte_len_local));
    func.instruction(&WasmInstr::I32Add);
    func.instruction(&WasmInstr::I32GeU);
    func.instruction(&WasmInstr::I32Or);

    func.instruction(&WasmInstr::LocalGet(src));
    func.instruction(&WasmInstr::LocalGet(dst));
    func.instruction(&WasmInstr::LocalGet(byte_len_local));
    func.instruction(&WasmInstr::I32Add);
    func.instruction(&WasmInstr::I32GeU);
    func.instruction(&WasmInstr::I32Or);
}

fn map_ir_valtype(ty: vc_ir::ValType) -> WasmValType {
    match ty {
        vc_ir::ValType::I32 => WasmValType::I32,
        vc_ir::ValType::I64 => WasmValType::I64,
        vc_ir::ValType::F32 => WasmValType::F32,
        vc_ir::ValType::F64 => WasmValType::F64,
    }
}

fn build_simd_map_func(module: &IrModule, plan: &VectorKernelPlan) -> (Function, Vec<String>) {
    let n_params = module.func.sig.params.len() as u32;
    let idx_local = n_params;
    let byte_len_local = n_params + 1;
    let no_alias_local = n_params + 2;
    let mut locals = vec![(3u32, WasmValType::I32)];
    let splat_local = match plan.kind {
        VectorKernelKind::F32Saxpy { .. }
        | VectorKernelKind::F32Relu
        | VectorKernelKind::I32Relu
        | VectorKernelKind::I32XorMask { .. } => {
            locals.push((1u32, WasmValType::V128));
            Some(n_params + 3)
        }
        VectorKernelKind::F32ScaleBias { .. } => {
            locals.push((2u32, WasmValType::V128));
            Some(n_params + 3)
        }
        _ => None,
    };

    let mut f = Function::new(locals);
    let mut ops = vec!["v128.load".to_string(), "v128.store".to_string()];

    let dst = plan.dst_param.unwrap_or(plan.src_a_param);
    let src_a = plan.src_a_param;
    let len_p = plan.len_param;

    // Runtime aliasing guard (safe in-place when dst == src, or strictly disjoint).
    emit_no_overlap_check(&mut f, dst, src_a, len_p, byte_len_local);
    if let Some(src_b) = plan.src_b_param {
        if src_b != src_a {
            f.instruction(&WasmInstr::LocalSet(no_alias_local));
            emit_no_overlap_check(&mut f, dst, src_b, len_p, byte_len_local);
            f.instruction(&WasmInstr::LocalGet(no_alias_local));
            f.instruction(&WasmInstr::I32And);
        }
    }
    f.instruction(&WasmInstr::LocalSet(no_alias_local));

    f.instruction(&WasmInstr::I32Const(0));
    f.instruction(&WasmInstr::LocalSet(idx_local));

    // Guarded 4-wide SIMD loop.
    f.instruction(&WasmInstr::LocalGet(no_alias_local));
    f.instruction(&WasmInstr::If(BlockType::Empty));
    match (plan.kind, splat_local) {
        (VectorKernelKind::F32Saxpy { alpha_param }, Some(v0)) => {
            f.instruction(&WasmInstr::LocalGet(alpha_param));
            f.instruction(&WasmInstr::F32x4Splat);
            f.instruction(&WasmInstr::LocalSet(v0));
            ops.extend(["f32x4.splat".into(), "f32x4.mul".into(), "f32x4.add".into()]);
        }
        (VectorKernelKind::F32Relu, Some(v0)) => {
            f.instruction(&WasmInstr::V128Const(0));
            f.instruction(&WasmInstr::LocalSet(v0));
            ops.push("f32x4.max".into());
        }
        (VectorKernelKind::I32Relu, Some(v0)) => {
            f.instruction(&WasmInstr::V128Const(0));
            f.instruction(&WasmInstr::LocalSet(v0));
            ops.push("i32x4.max_s".into());
        }
        (VectorKernelKind::I32XorMask { mask_param }, Some(v0)) => {
            f.instruction(&WasmInstr::LocalGet(mask_param));
            f.instruction(&WasmInstr::I32x4Splat);
            f.instruction(&WasmInstr::LocalSet(v0));
            ops.extend(["i32x4.splat".into(), "v128.xor".into()]);
        }
        (
            VectorKernelKind::F32ScaleBias {
                scale_param,
                bias_param,
            },
            Some(v0),
        ) => {
            f.instruction(&WasmInstr::LocalGet(scale_param));
            f.instruction(&WasmInstr::F32x4Splat);
            f.instruction(&WasmInstr::LocalSet(v0));
            f.instruction(&WasmInstr::LocalGet(bias_param));
            f.instruction(&WasmInstr::F32x4Splat);
            f.instruction(&WasmInstr::LocalSet(v0 + 1));
            ops.extend(["f32x4.splat".into(), "f32x4.mul".into(), "f32x4.add".into()]);
        }
        (VectorKernelKind::F32VecAdd, _) => ops.push("f32x4.add".into()),
        (VectorKernelKind::F32VecSub, _) => ops.push("f32x4.sub".into()),
        (VectorKernelKind::F32VecMul, _) => ops.push("f32x4.mul".into()),
        (VectorKernelKind::I32VecAdd, _) => ops.push("i32x4.add".into()),
        (VectorKernelKind::I32VecSub, _) => ops.push("i32x4.sub".into()),
        (VectorKernelKind::I32VecMul, _) => ops.push("i32x4.mul".into()),
        (VectorKernelKind::I32VecXor, _) => ops.push("v128.xor".into()),
        _ => {}
    }

    f.instruction(&WasmInstr::Block(BlockType::Empty));
    f.instruction(&WasmInstr::Loop(BlockType::Empty));
    // Exit if `i + 4 >u len`
    f.instruction(&WasmInstr::LocalGet(idx_local));
    f.instruction(&WasmInstr::I32Const(4));
    f.instruction(&WasmInstr::I32Add);
    f.instruction(&WasmInstr::LocalGet(len_p));
    f.instruction(&WasmInstr::I32GtU);
    f.instruction(&WasmInstr::BrIf(1));

    emit_ptr_addr(&mut f, dst, idx_local);
    match (plan.kind, plan.src_b_param, splat_local) {
        (VectorKernelKind::F32VecAdd, Some(sb), _) => {
            emit_ptr_addr(&mut f, src_a, idx_local);
            f.instruction(&WasmInstr::V128Load(V128_MEMARG));
            emit_ptr_addr(&mut f, sb, idx_local);
            f.instruction(&WasmInstr::V128Load(V128_MEMARG));
            f.instruction(&WasmInstr::F32x4Add);
        }
        (VectorKernelKind::F32VecSub, Some(sb), _) => {
            emit_ptr_addr(&mut f, src_a, idx_local);
            f.instruction(&WasmInstr::V128Load(V128_MEMARG));
            emit_ptr_addr(&mut f, sb, idx_local);
            f.instruction(&WasmInstr::V128Load(V128_MEMARG));
            f.instruction(&WasmInstr::F32x4Sub);
        }
        (VectorKernelKind::F32VecMul, Some(sb), _) => {
            emit_ptr_addr(&mut f, src_a, idx_local);
            f.instruction(&WasmInstr::V128Load(V128_MEMARG));
            emit_ptr_addr(&mut f, sb, idx_local);
            f.instruction(&WasmInstr::V128Load(V128_MEMARG));
            f.instruction(&WasmInstr::F32x4Mul);
        }
        (VectorKernelKind::I32VecAdd, Some(sb), _) => {
            emit_ptr_addr(&mut f, src_a, idx_local);
            f.instruction(&WasmInstr::V128Load(V128_MEMARG));
            emit_ptr_addr(&mut f, sb, idx_local);
            f.instruction(&WasmInstr::V128Load(V128_MEMARG));
            f.instruction(&WasmInstr::I32x4Add);
        }
        (VectorKernelKind::I32VecSub, Some(sb), _) => {
            emit_ptr_addr(&mut f, src_a, idx_local);
            f.instruction(&WasmInstr::V128Load(V128_MEMARG));
            emit_ptr_addr(&mut f, sb, idx_local);
            f.instruction(&WasmInstr::V128Load(V128_MEMARG));
            f.instruction(&WasmInstr::I32x4Sub);
        }
        (VectorKernelKind::I32VecMul, Some(sb), _) => {
            emit_ptr_addr(&mut f, src_a, idx_local);
            f.instruction(&WasmInstr::V128Load(V128_MEMARG));
            emit_ptr_addr(&mut f, sb, idx_local);
            f.instruction(&WasmInstr::V128Load(V128_MEMARG));
            f.instruction(&WasmInstr::I32x4Mul);
        }
        (VectorKernelKind::I32VecXor, Some(sb), _) => {
            emit_ptr_addr(&mut f, src_a, idx_local);
            f.instruction(&WasmInstr::V128Load(V128_MEMARG));
            emit_ptr_addr(&mut f, sb, idx_local);
            f.instruction(&WasmInstr::V128Load(V128_MEMARG));
            f.instruction(&WasmInstr::V128Xor);
        }
        (VectorKernelKind::F32Saxpy { .. }, Some(sb), Some(v0)) => {
            emit_ptr_addr(&mut f, src_a, idx_local);
            f.instruction(&WasmInstr::V128Load(V128_MEMARG));
            f.instruction(&WasmInstr::LocalGet(v0));
            f.instruction(&WasmInstr::F32x4Mul);
            emit_ptr_addr(&mut f, sb, idx_local);
            f.instruction(&WasmInstr::V128Load(V128_MEMARG));
            f.instruction(&WasmInstr::F32x4Add);
        }
        (VectorKernelKind::F32Relu, None, Some(v0)) => {
            emit_ptr_addr(&mut f, src_a, idx_local);
            f.instruction(&WasmInstr::V128Load(V128_MEMARG));
            f.instruction(&WasmInstr::LocalGet(v0));
            f.instruction(&WasmInstr::F32x4Max);
        }
        (VectorKernelKind::I32Relu, None, Some(v0)) => {
            emit_ptr_addr(&mut f, src_a, idx_local);
            f.instruction(&WasmInstr::V128Load(V128_MEMARG));
            f.instruction(&WasmInstr::LocalGet(v0));
            f.instruction(&WasmInstr::I32x4MaxS);
        }
        (VectorKernelKind::I32XorMask { .. }, None, Some(v0)) => {
            emit_ptr_addr(&mut f, src_a, idx_local);
            f.instruction(&WasmInstr::V128Load(V128_MEMARG));
            f.instruction(&WasmInstr::LocalGet(v0));
            f.instruction(&WasmInstr::V128Xor);
        }
        (VectorKernelKind::F32ScaleBias { .. }, None, Some(v0)) => {
            emit_ptr_addr(&mut f, src_a, idx_local);
            f.instruction(&WasmInstr::V128Load(V128_MEMARG));
            f.instruction(&WasmInstr::LocalGet(v0));
            f.instruction(&WasmInstr::F32x4Mul);
            f.instruction(&WasmInstr::LocalGet(v0 + 1));
            f.instruction(&WasmInstr::F32x4Add);
        }
        _ => {}
    }
    f.instruction(&WasmInstr::V128Store(V128_MEMARG));

    f.instruction(&WasmInstr::LocalGet(idx_local));
    f.instruction(&WasmInstr::I32Const(4));
    f.instruction(&WasmInstr::I32Add);
    f.instruction(&WasmInstr::LocalSet(idx_local));
    f.instruction(&WasmInstr::Br(0));
    f.instruction(&WasmInstr::End); // loop
    f.instruction(&WasmInstr::End); // block
    f.instruction(&WasmInstr::End); // if no_alias

    // Exact scalar epilogue (runs trailing len % 4, or entire loop if aliasing detected).
    f.instruction(&WasmInstr::Block(BlockType::Empty));
    f.instruction(&WasmInstr::Loop(BlockType::Empty));
    f.instruction(&WasmInstr::LocalGet(idx_local));
    f.instruction(&WasmInstr::LocalGet(len_p));
    f.instruction(&WasmInstr::I32GeU);
    f.instruction(&WasmInstr::BrIf(1));

    emit_ptr_addr(&mut f, dst, idx_local);
    match (plan.kind, plan.src_b_param) {
        (VectorKernelKind::F32VecAdd, Some(sb)) => {
            emit_ptr_addr(&mut f, src_a, idx_local);
            f.instruction(&WasmInstr::F32Load(SCALAR_MEMARG));
            emit_ptr_addr(&mut f, sb, idx_local);
            f.instruction(&WasmInstr::F32Load(SCALAR_MEMARG));
            f.instruction(&WasmInstr::F32Add);
            f.instruction(&WasmInstr::F32Store(SCALAR_MEMARG));
        }
        (VectorKernelKind::F32VecSub, Some(sb)) => {
            emit_ptr_addr(&mut f, src_a, idx_local);
            f.instruction(&WasmInstr::F32Load(SCALAR_MEMARG));
            emit_ptr_addr(&mut f, sb, idx_local);
            f.instruction(&WasmInstr::F32Load(SCALAR_MEMARG));
            f.instruction(&WasmInstr::F32Sub);
            f.instruction(&WasmInstr::F32Store(SCALAR_MEMARG));
        }
        (VectorKernelKind::F32VecMul, Some(sb)) => {
            emit_ptr_addr(&mut f, src_a, idx_local);
            f.instruction(&WasmInstr::F32Load(SCALAR_MEMARG));
            emit_ptr_addr(&mut f, sb, idx_local);
            f.instruction(&WasmInstr::F32Load(SCALAR_MEMARG));
            f.instruction(&WasmInstr::F32Mul);
            f.instruction(&WasmInstr::F32Store(SCALAR_MEMARG));
        }
        (VectorKernelKind::I32VecAdd, Some(sb)) => {
            emit_ptr_addr(&mut f, src_a, idx_local);
            f.instruction(&WasmInstr::I32Load(SCALAR_MEMARG));
            emit_ptr_addr(&mut f, sb, idx_local);
            f.instruction(&WasmInstr::I32Load(SCALAR_MEMARG));
            f.instruction(&WasmInstr::I32Add);
            f.instruction(&WasmInstr::I32Store(SCALAR_MEMARG));
        }
        (VectorKernelKind::I32VecSub, Some(sb)) => {
            emit_ptr_addr(&mut f, src_a, idx_local);
            f.instruction(&WasmInstr::I32Load(SCALAR_MEMARG));
            emit_ptr_addr(&mut f, sb, idx_local);
            f.instruction(&WasmInstr::I32Load(SCALAR_MEMARG));
            f.instruction(&WasmInstr::I32Sub);
            f.instruction(&WasmInstr::I32Store(SCALAR_MEMARG));
        }
        (VectorKernelKind::I32VecMul, Some(sb)) => {
            emit_ptr_addr(&mut f, src_a, idx_local);
            f.instruction(&WasmInstr::I32Load(SCALAR_MEMARG));
            emit_ptr_addr(&mut f, sb, idx_local);
            f.instruction(&WasmInstr::I32Load(SCALAR_MEMARG));
            f.instruction(&WasmInstr::I32Mul);
            f.instruction(&WasmInstr::I32Store(SCALAR_MEMARG));
        }
        (VectorKernelKind::I32VecXor, Some(sb)) => {
            emit_ptr_addr(&mut f, src_a, idx_local);
            f.instruction(&WasmInstr::I32Load(SCALAR_MEMARG));
            emit_ptr_addr(&mut f, sb, idx_local);
            f.instruction(&WasmInstr::I32Load(SCALAR_MEMARG));
            f.instruction(&WasmInstr::I32Xor);
            f.instruction(&WasmInstr::I32Store(SCALAR_MEMARG));
        }
        (VectorKernelKind::F32Saxpy { alpha_param }, Some(sb)) => {
            f.instruction(&WasmInstr::LocalGet(alpha_param));
            emit_ptr_addr(&mut f, src_a, idx_local);
            f.instruction(&WasmInstr::F32Load(SCALAR_MEMARG));
            f.instruction(&WasmInstr::F32Mul);
            emit_ptr_addr(&mut f, sb, idx_local);
            f.instruction(&WasmInstr::F32Load(SCALAR_MEMARG));
            f.instruction(&WasmInstr::F32Add);
            f.instruction(&WasmInstr::F32Store(SCALAR_MEMARG));
        }
        (VectorKernelKind::F32Relu, None) => {
            emit_ptr_addr(&mut f, src_a, idx_local);
            f.instruction(&WasmInstr::F32Load(SCALAR_MEMARG));
            f.instruction(&WasmInstr::F32Const(0.0.into()));
            emit_ptr_addr(&mut f, src_a, idx_local);
            f.instruction(&WasmInstr::F32Load(SCALAR_MEMARG));
            f.instruction(&WasmInstr::F32Const(0.0.into()));
            f.instruction(&WasmInstr::F32Gt);
            f.instruction(&WasmInstr::Select);
            f.instruction(&WasmInstr::F32Store(SCALAR_MEMARG));
        }
        (VectorKernelKind::I32Relu, None) => {
            emit_ptr_addr(&mut f, src_a, idx_local);
            f.instruction(&WasmInstr::I32Load(SCALAR_MEMARG));
            f.instruction(&WasmInstr::I32Const(0));
            emit_ptr_addr(&mut f, src_a, idx_local);
            f.instruction(&WasmInstr::I32Load(SCALAR_MEMARG));
            f.instruction(&WasmInstr::I32Const(0));
            f.instruction(&WasmInstr::I32GtS);
            f.instruction(&WasmInstr::Select);
            f.instruction(&WasmInstr::I32Store(SCALAR_MEMARG));
        }
        (VectorKernelKind::I32XorMask { mask_param }, None) => {
            emit_ptr_addr(&mut f, src_a, idx_local);
            f.instruction(&WasmInstr::I32Load(SCALAR_MEMARG));
            f.instruction(&WasmInstr::LocalGet(mask_param));
            f.instruction(&WasmInstr::I32Xor);
            f.instruction(&WasmInstr::I32Store(SCALAR_MEMARG));
        }
        (
            VectorKernelKind::F32ScaleBias {
                scale_param,
                bias_param,
            },
            None,
        ) => {
            emit_ptr_addr(&mut f, src_a, idx_local);
            f.instruction(&WasmInstr::F32Load(SCALAR_MEMARG));
            f.instruction(&WasmInstr::LocalGet(scale_param));
            f.instruction(&WasmInstr::F32Mul);
            f.instruction(&WasmInstr::LocalGet(bias_param));
            f.instruction(&WasmInstr::F32Add);
            f.instruction(&WasmInstr::F32Store(SCALAR_MEMARG));
        }
        _ => {}
    }

    f.instruction(&WasmInstr::LocalGet(idx_local));
    f.instruction(&WasmInstr::I32Const(1));
    f.instruction(&WasmInstr::I32Add);
    f.instruction(&WasmInstr::LocalSet(idx_local));
    f.instruction(&WasmInstr::Br(0));
    f.instruction(&WasmInstr::End); // loop
    f.instruction(&WasmInstr::End); // block

    f.instruction(&WasmInstr::LocalGet(len_p));
    f.instruction(&WasmInstr::Return);
    f.instruction(&WasmInstr::End);
    (f, ops)
}

fn build_simd_reduction_func(
    module: &IrModule,
    plan: &VectorKernelPlan,
) -> (Function, Vec<String>) {
    let n_params = module.func.sig.params.len() as u32;
    let idx_local = n_params;
    let acc_local = n_params + 1;
    let vacc_local = n_params + 2;
    let acc_wt = match plan.elem_type {
        ElemType::F32 => WasmValType::F32,
        ElemType::I32 => WasmValType::I32,
    };
    let mut f = Function::new(vec![
        (1u32, WasmValType::I32),
        (1u32, acc_wt),
        (1u32, WasmValType::V128),
    ]);
    let mut ops = vec!["v128.const".to_string(), "v128.load".to_string()];

    let src_a = plan.src_a_param;
    let len_p = plan.len_param;

    f.instruction(&WasmInstr::I32Const(0));
    f.instruction(&WasmInstr::LocalSet(idx_local));
    f.instruction(&WasmInstr::V128Const(0));
    f.instruction(&WasmInstr::LocalSet(vacc_local));

    match plan.kind {
        VectorKernelKind::F32Sum => ops.extend(["f32x4.add".into(), "f32x4.extract_lane".into()]),
        VectorKernelKind::I32Sum => ops.extend(["i32x4.add".into(), "i32x4.extract_lane".into()]),
        VectorKernelKind::F32DotProduct => ops.extend([
            "f32x4.mul".into(),
            "f32x4.add".into(),
            "f32x4.extract_lane".into(),
        ]),
        VectorKernelKind::I32DotProduct => ops.extend([
            "i32x4.mul".into(),
            "i32x4.add".into(),
            "i32x4.extract_lane".into(),
        ]),
        _ => {}
    }

    // 4-wide SIMD accumulation loop.
    f.instruction(&WasmInstr::Block(BlockType::Empty));
    f.instruction(&WasmInstr::Loop(BlockType::Empty));
    f.instruction(&WasmInstr::LocalGet(idx_local));
    f.instruction(&WasmInstr::I32Const(4));
    f.instruction(&WasmInstr::I32Add);
    f.instruction(&WasmInstr::LocalGet(len_p));
    f.instruction(&WasmInstr::I32GtU);
    f.instruction(&WasmInstr::BrIf(1));

    f.instruction(&WasmInstr::LocalGet(vacc_local));
    emit_ptr_addr(&mut f, src_a, idx_local);
    f.instruction(&WasmInstr::V128Load(V128_MEMARG));
    match (plan.kind, plan.src_b_param) {
        (VectorKernelKind::F32Sum, _) => {
            f.instruction(&WasmInstr::F32x4Add);
        }
        (VectorKernelKind::I32Sum, _) => {
            f.instruction(&WasmInstr::I32x4Add);
        }
        (VectorKernelKind::F32DotProduct, Some(sb)) => {
            emit_ptr_addr(&mut f, sb, idx_local);
            f.instruction(&WasmInstr::V128Load(V128_MEMARG));
            f.instruction(&WasmInstr::F32x4Mul);
            f.instruction(&WasmInstr::F32x4Add);
        }
        (VectorKernelKind::I32DotProduct, Some(sb)) => {
            emit_ptr_addr(&mut f, sb, idx_local);
            f.instruction(&WasmInstr::V128Load(V128_MEMARG));
            f.instruction(&WasmInstr::I32x4Mul);
            f.instruction(&WasmInstr::I32x4Add);
        }
        _ => {}
    }
    f.instruction(&WasmInstr::LocalSet(vacc_local));

    f.instruction(&WasmInstr::LocalGet(idx_local));
    f.instruction(&WasmInstr::I32Const(4));
    f.instruction(&WasmInstr::I32Add);
    f.instruction(&WasmInstr::LocalSet(idx_local));
    f.instruction(&WasmInstr::Br(0));
    f.instruction(&WasmInstr::End); // loop
    f.instruction(&WasmInstr::End); // block

    // Horizontal reduction across the 4 SIMD lanes.
    match plan.elem_type {
        ElemType::F32 => {
            f.instruction(&WasmInstr::LocalGet(vacc_local));
            f.instruction(&WasmInstr::F32x4ExtractLane(0));
            for lane in 1u8..4 {
                f.instruction(&WasmInstr::LocalGet(vacc_local));
                f.instruction(&WasmInstr::F32x4ExtractLane(lane));
                f.instruction(&WasmInstr::F32Add);
            }
            f.instruction(&WasmInstr::LocalSet(acc_local));
        }
        ElemType::I32 => {
            f.instruction(&WasmInstr::LocalGet(vacc_local));
            f.instruction(&WasmInstr::I32x4ExtractLane(0));
            for lane in 1u8..4 {
                f.instruction(&WasmInstr::LocalGet(vacc_local));
                f.instruction(&WasmInstr::I32x4ExtractLane(lane));
                f.instruction(&WasmInstr::I32Add);
            }
            f.instruction(&WasmInstr::LocalSet(acc_local));
        }
    }

    // Exact scalar tail loop for remaining `len % 4` elements.
    f.instruction(&WasmInstr::Block(BlockType::Empty));
    f.instruction(&WasmInstr::Loop(BlockType::Empty));
    f.instruction(&WasmInstr::LocalGet(idx_local));
    f.instruction(&WasmInstr::LocalGet(len_p));
    f.instruction(&WasmInstr::I32GeU);
    f.instruction(&WasmInstr::BrIf(1));

    f.instruction(&WasmInstr::LocalGet(acc_local));
    emit_ptr_addr(&mut f, src_a, idx_local);
    match (plan.kind, plan.src_b_param) {
        (VectorKernelKind::F32Sum, _) => {
            f.instruction(&WasmInstr::F32Load(SCALAR_MEMARG));
            f.instruction(&WasmInstr::F32Add);
        }
        (VectorKernelKind::I32Sum, _) => {
            f.instruction(&WasmInstr::I32Load(SCALAR_MEMARG));
            f.instruction(&WasmInstr::I32Add);
        }
        (VectorKernelKind::F32DotProduct, Some(sb)) => {
            f.instruction(&WasmInstr::F32Load(SCALAR_MEMARG));
            emit_ptr_addr(&mut f, sb, idx_local);
            f.instruction(&WasmInstr::F32Load(SCALAR_MEMARG));
            f.instruction(&WasmInstr::F32Mul);
            f.instruction(&WasmInstr::F32Add);
        }
        (VectorKernelKind::I32DotProduct, Some(sb)) => {
            f.instruction(&WasmInstr::I32Load(SCALAR_MEMARG));
            emit_ptr_addr(&mut f, sb, idx_local);
            f.instruction(&WasmInstr::I32Load(SCALAR_MEMARG));
            f.instruction(&WasmInstr::I32Mul);
            f.instruction(&WasmInstr::I32Add);
        }
        _ => {}
    }
    f.instruction(&WasmInstr::LocalSet(acc_local));

    f.instruction(&WasmInstr::LocalGet(idx_local));
    f.instruction(&WasmInstr::I32Const(1));
    f.instruction(&WasmInstr::I32Add);
    f.instruction(&WasmInstr::LocalSet(idx_local));
    f.instruction(&WasmInstr::Br(0));
    f.instruction(&WasmInstr::End); // loop
    f.instruction(&WasmInstr::End); // block

    f.instruction(&WasmInstr::LocalGet(acc_local));
    f.instruction(&WasmInstr::Return);
    f.instruction(&WasmInstr::End);
    (f, ops)
}

/// Lower a validated Program IR v2 module to WebAssembly SIMD (`v128`) when it matches a
/// vectorizable canonical kernel, or fall back cleanly to scalar lowering otherwise.
pub fn lower_module_simd(module: &IrModule) -> Result<SimdLowerReport, LowerError> {
    vc_ir::validate_module(module)?;
    let Some(plan) = analyze_vectorizable_kernel(module) else {
        let wasm = lower_module(module)?;
        return Ok(SimdLowerReport {
            wasm,
            vectorized: false,
            pattern: None,
            lanes: 1,
            simd_opcodes: Vec::new(),
        });
    };

    let mut wasm_mod = WasmModule::new();
    let mut types = TypeSection::new();
    let params: Vec<WasmValType> = module
        .func
        .sig
        .params
        .iter()
        .copied()
        .map(map_ir_valtype)
        .collect();
    let results: Vec<WasmValType> = module
        .func
        .sig
        .results
        .iter()
        .copied()
        .map(map_ir_valtype)
        .collect();
    types.ty().function(params, results);
    wasm_mod.section(&types);

    let mut funcs = FunctionSection::new();
    funcs.function(0);
    wasm_mod.section(&funcs);

    let mut mems = MemorySection::new();
    mems.memory(MemoryType {
        minimum: u64::from(plan.memory_pages),
        maximum: Some(u64::from(plan.memory_pages)),
        memory64: false,
        shared: false,
        page_size_log2: None,
    });
    wasm_mod.section(&mems);

    let mut exports = ExportSection::new();
    exports.export(&plan.export_name, ExportKind::Func, 0);
    exports.export("memory", ExportKind::Memory, 0);
    wasm_mod.section(&exports);

    let (func_body, simd_opcodes) = if plan.kind.is_reduction() {
        build_simd_reduction_func(module, &plan)
    } else {
        build_simd_map_func(module, &plan)
    };
    let mut code = CodeSection::new();
    code.function(&func_body);
    wasm_mod.section(&code);

    let bytes = wasm_mod.finish();
    let mut validator = Validator::new_with_features(WasmFeatures::default() | WasmFeatures::SIMD);
    validator
        .validate_all(&bytes)
        .map_err(|e| LowerError::Component(format!("SIMD v128 validation failed: {e}")))?;

    Ok(SimdLowerReport {
        wasm: bytes,
        vectorized: true,
        pattern: Some(plan.pattern_name.to_string()),
        lanes: 4,
        simd_opcodes,
    })
}
