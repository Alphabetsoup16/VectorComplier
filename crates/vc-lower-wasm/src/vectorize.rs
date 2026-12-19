//! Canonical loop recognizer for auto-vectorizing Program IR v2 numerical kernels (`v27`).
//!
//! Identifies pure single-loop linear-memory kernels (`ptr + (i << 2)`) that lower soundly
//! to 4-wide WebAssembly SIMD (`v128`) as well as Apple Metal and WebGPU (`WGSL`) compute shaders.

use serde::{Deserialize, Serialize};
use vc_ir::{Instr, Module, ValType};

/// Element scalar type of a vectorizable kernel.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum ElemType {
    F32,
    I32,
}

impl ElemType {
    /// Name used in JSON/telemetry.
    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::F32 => "f32",
            Self::I32 => "i32",
        }
    }
}

/// Recognized vectorizable kernel computation.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(tag = "kind", rename_all = "snake_case")]
pub enum VectorKernelKind {
    F32VecAdd,
    F32VecSub,
    F32VecMul,
    F32Saxpy { alpha_param: u32 },
    F32Relu,
    F32ScaleBias { scale_param: u32, bias_param: u32 },
    I32VecAdd,
    I32VecSub,
    I32VecMul,
    I32VecXor,
    I32XorMask { mask_param: u32 },
    I32Relu,
    I32Sum,
    F32Sum,
    I32DotProduct,
    F32DotProduct,
}

impl VectorKernelKind {
    /// Stable lowercase pattern identifier.
    #[must_use]
    pub const fn pattern_name(self) -> &'static str {
        match self {
            Self::F32VecAdd => "f32_vec_add",
            Self::F32VecSub => "f32_vec_sub",
            Self::F32VecMul => "f32_vec_mul",
            Self::F32Saxpy { .. } => "f32_saxpy",
            Self::F32Relu => "f32_relu",
            Self::F32ScaleBias { .. } => "f32_scale_bias",
            Self::I32VecAdd => "i32_vec_add",
            Self::I32VecSub => "i32_vec_sub",
            Self::I32VecMul => "i32_vec_mul",
            Self::I32VecXor => "i32_vec_xor",
            Self::I32XorMask { .. } => "i32_xor_mask",
            Self::I32Relu => "i32_relu",
            Self::I32Sum => "i32_sum",
            Self::F32Sum => "f32_sum",
            Self::I32DotProduct => "i32_dot_product",
            Self::F32DotProduct => "f32_dot_product",
        }
    }

    /// True if this kernel reduces array(s) into a single scalar return value.
    #[must_use]
    pub const fn is_reduction(self) -> bool {
        matches!(
            self,
            Self::I32Sum | Self::F32Sum | Self::I32DotProduct | Self::F32DotProduct
        )
    }

    /// Element type (`f32` or `i32`).
    #[must_use]
    pub const fn elem_type(self) -> ElemType {
        match self {
            Self::F32VecAdd
            | Self::F32VecSub
            | Self::F32VecMul
            | Self::F32Saxpy { .. }
            | Self::F32Relu
            | Self::F32ScaleBias { .. }
            | Self::F32Sum
            | Self::F32DotProduct => ElemType::F32,
            Self::I32VecAdd
            | Self::I32VecSub
            | Self::I32VecMul
            | Self::I32VecXor
            | Self::I32XorMask { .. }
            | Self::I32Relu
            | Self::I32Sum
            | Self::I32DotProduct => ElemType::I32,
        }
    }
}

/// Complete lowering plan extracted from a canonical loop kernel.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct VectorKernelPlan {
    pub kind: VectorKernelKind,
    pub elem_type: ElemType,
    pub pattern_name: &'static str,
    pub src_a_param: u32,
    pub src_b_param: Option<u32>,
    pub dst_param: Option<u32>,
    pub len_param: u32,
    pub export_name: String,
    pub memory_pages: u32,
}

fn match_addr(slice: &[Instr], iv: u32) -> Option<u32> {
    if slice.len() != 5 {
        return None;
    }
    match (&slice[0], &slice[1], &slice[2], &slice[3], &slice[4]) {
        (
            Instr::LocalGet { index: ptr },
            Instr::LocalGet { index: idx },
            Instr::I32Const { value: 2 },
            Instr::I32Shl,
            Instr::I32Add,
        ) if *idx == iv => Some(*ptr),
        (
            Instr::LocalGet { index: idx },
            Instr::I32Const { value: 2 },
            Instr::I32Shl,
            Instr::LocalGet { index: ptr },
            Instr::I32Add,
        ) if *idx == iv => Some(*ptr),
        _ => None,
    }
}

fn match_load(slice: &[Instr], iv: u32, elem: ElemType) -> Option<u32> {
    if slice.len() != 6 {
        return None;
    }
    let ptr = match_addr(&slice[..5], iv)?;
    let ok = matches!(
        (elem, &slice[5]),
        (ElemType::F32, Instr::F32Load { offset: 0 })
            | (ElemType::I32, Instr::I32Load { offset: 0 })
    );
    ok.then_some(ptr)
}

fn match_zero_init(instrs: &[Instr]) -> Vec<(u32, ElemType)> {
    let mut out = Vec::new();
    let mut i = 0usize;
    while i + 1 < instrs.len() {
        match (&instrs[i], &instrs[i + 1]) {
            (Instr::I32Const { value: 0 }, Instr::LocalSet { index }) => {
                out.push((*index, ElemType::I32));
                i += 2;
            }
            (Instr::F32Const { value }, Instr::LocalSet { index }) if *value == 0.0 => {
                out.push((*index, ElemType::F32));
                i += 2;
            }
            _ => return Vec::new(),
        }
    }
    if i != instrs.len() {
        return Vec::new();
    }
    out
}

fn mk_plan(
    module: &Module,
    kind: VectorKernelKind,
    src_a_param: u32,
    src_b_param: Option<u32>,
    dst_param: Option<u32>,
    len_param: u32,
    memory_pages: u32,
) -> VectorKernelPlan {
    VectorKernelPlan {
        kind,
        elem_type: kind.elem_type(),
        pattern_name: kind.pattern_name(),
        src_a_param,
        src_b_param,
        dst_param,
        len_param,
        export_name: module.export_name.clone(),
        memory_pages,
    }
}

/// Analyze a validated Program IR v2 [`Module`] and return a [`VectorKernelPlan`] if it matches
/// a canonical single-loop 4-byte-element numerical kernel.
pub fn analyze_vectorizable_kernel(module: &Module) -> Option<VectorKernelPlan> {
    let memory_pages = module.memory_pages?;
    if !module.imports.is_empty() || !module.helpers.is_empty() {
        return None;
    }
    let body = &module.func.body;
    if body.len() < 3 || !matches!(body.last(), Some(Instr::Return)) {
        return None;
    }
    let ret_local = match &body[body.len() - 2] {
        Instr::LocalGet { index } => *index,
        _ => return None,
    };
    let block_idx = body.len() - 3;
    let Instr::Block {
        result: None,
        body: block_body,
    } = &body[block_idx]
    else {
        return None;
    };
    if block_body.len() != 1 {
        return None;
    }
    let Instr::Loop {
        result: None,
        body: lbody,
    } = &block_body[0]
    else {
        return None;
    };
    // Need guard (5) + core (>= 1) + step (4) + br 0 (1).
    if lbody.len() < 11 {
        return None;
    }

    let inits = match_zero_init(&body[..block_idx]);
    if inits.is_empty() {
        return None;
    }

    let (iv, len_param) = match (&lbody[0], &lbody[1], &lbody[2], &lbody[3], &lbody[4]) {
        (
            Instr::LocalGet { index: iv },
            Instr::LocalGet { index: len_p },
            Instr::I32LtU | Instr::I32LtS,
            Instr::I32Eqz,
            Instr::BrIf { depth: 1 },
        ) => (*iv, *len_p),
        _ => return None,
    };
    let sl = lbody.len();
    let step_ok = matches!(
        (
            &lbody[sl - 5],
            &lbody[sl - 4],
            &lbody[sl - 3],
            &lbody[sl - 2],
            &lbody[sl - 1]
        ),
        (
            Instr::LocalGet { index: g },
            Instr::I32Const { value: 1 },
            Instr::I32Add,
            Instr::LocalSet { index: s },
            Instr::Br { depth: 0 }
        ) if *g == iv && *s == iv
    );
    if !step_ok
        || !inits
            .iter()
            .any(|(idx, ty)| *idx == iv && *ty == ValType::I32.to_elem())
    {
        return None;
    }

    let params = &module.func.sig.params;
    let res_ty = *module.func.sig.results.first()?;
    let n_params = params.len() as u32;
    if len_param >= n_params || params[len_param as usize] != ValType::I32 {
        return None;
    }
    let core = &lbody[5..sl - 5];

    // Case A: Map kernels returning `len_param` (`i32`).
    if ret_local == len_param && res_ty == ValType::I32 {
        if core.len() < 7 {
            return None;
        }
        let dst = match_addr(&core[..5], iv)?;
        if dst >= n_params || params[dst as usize] != ValType::I32 {
            return None;
        }
        let store_instr = core.last()?;
        let elem = match store_instr {
            Instr::F32Store { offset: 0 } => ElemType::F32,
            Instr::I32Store { offset: 0 } => ElemType::I32,
            _ => return None,
        };
        let expr = &core[5..core.len() - 1];

        // Binary elementwise: load(a), load(b), op (len = 13)
        if expr.len() == 13 {
            let a = match_load(&expr[..6], iv, elem)?;
            let b = match_load(&expr[6..12], iv, elem)?;
            let kind = match (elem, &expr[12]) {
                (ElemType::F32, Instr::F32Add) => VectorKernelKind::F32VecAdd,
                (ElemType::F32, Instr::F32Sub) => VectorKernelKind::F32VecSub,
                (ElemType::F32, Instr::F32Mul) => VectorKernelKind::F32VecMul,
                (ElemType::I32, Instr::I32Add) => VectorKernelKind::I32VecAdd,
                (ElemType::I32, Instr::I32Sub) => VectorKernelKind::I32VecSub,
                (ElemType::I32, Instr::I32Mul) => VectorKernelKind::I32VecMul,
                (ElemType::I32, Instr::I32Xor) => VectorKernelKind::I32VecXor,
                _ => return None,
            };
            return Some(mk_plan(
                module,
                kind,
                a,
                Some(b),
                Some(dst),
                len_param,
                memory_pages,
            ));
        }

        // SAXPY: `alpha * a[i] + b[i]` (len = 15)
        if elem == ElemType::F32 && expr.len() == 15 {
            if let (Instr::LocalGet { index: alpha_p }, Instr::F32Mul, Instr::F32Add) =
                (&expr[0], &expr[7], &expr[14])
            {
                let a = match_load(&expr[1..7], iv, ElemType::F32)?;
                let b = match_load(&expr[8..14], iv, ElemType::F32)?;
                if (*alpha_p as usize) < params.len() && params[*alpha_p as usize] == ValType::F32 {
                    return Some(mk_plan(
                        module,
                        VectorKernelKind::F32Saxpy {
                            alpha_param: *alpha_p,
                        },
                        a,
                        Some(b),
                        Some(dst),
                        len_param,
                        memory_pages,
                    ));
                }
            }
            if let (Instr::LocalGet { index: alpha_p }, Instr::F32Mul, Instr::F32Add) =
                (&expr[6], &expr[7], &expr[14])
            {
                let a = match_load(&expr[..6], iv, ElemType::F32)?;
                let b = match_load(&expr[8..14], iv, ElemType::F32)?;
                if (*alpha_p as usize) < params.len() && params[*alpha_p as usize] == ValType::F32 {
                    return Some(mk_plan(
                        module,
                        VectorKernelKind::F32Saxpy {
                            alpha_param: *alpha_p,
                        },
                        a,
                        Some(b),
                        Some(dst),
                        len_param,
                        memory_pages,
                    ));
                }
            }
        }

        // Scalar-broadcast XOR mask: `load(a), local_get(mask), i32_xor` (len = 8)
        if elem == ElemType::I32 && expr.len() == 8 {
            if let (Instr::LocalGet { index: mask_p }, Instr::I32Xor) = (&expr[6], &expr[7]) {
                let a = match_load(&expr[..6], iv, ElemType::I32)?;
                if (*mask_p as usize) < params.len() && params[*mask_p as usize] == ValType::I32 {
                    return Some(mk_plan(
                        module,
                        VectorKernelKind::I32XorMask {
                            mask_param: *mask_p,
                        },
                        a,
                        None,
                        Some(dst),
                        len_param,
                        memory_pages,
                    ));
                }
            }
        }

        // Scale+Bias: `load(a), local_get(scale), f32_mul, local_get(bias), f32_add` (len = 10)
        if elem == ElemType::F32 && expr.len() == 10 {
            if let (
                Instr::LocalGet { index: scale_p },
                Instr::F32Mul,
                Instr::LocalGet { index: bias_p },
                Instr::F32Add,
            ) = (&expr[6], &expr[7], &expr[8], &expr[9])
            {
                let a = match_load(&expr[..6], iv, ElemType::F32)?;
                if (*scale_p as usize) < params.len()
                    && (*bias_p as usize) < params.len()
                    && params[*scale_p as usize] == ValType::F32
                    && params[*bias_p as usize] == ValType::F32
                {
                    return Some(mk_plan(
                        module,
                        VectorKernelKind::F32ScaleBias {
                            scale_param: *scale_p,
                            bias_param: *bias_p,
                        },
                        a,
                        None,
                        Some(dst),
                        len_param,
                        memory_pages,
                    ));
                }
            }
        }

        // ReLU: `load(a), 0, load(a), 0, gt, select` (len = 16)
        if expr.len() == 16 && matches!(&expr[15], Instr::Select) {
            let a1 = match_load(&expr[..6], iv, elem)?;
            let a2 = match_load(&expr[7..13], iv, elem)?;
            if a1 == a2 {
                let is_f32_relu = elem == ElemType::F32
                    && matches!(&expr[6], Instr::F32Const { value } if *value == 0.0)
                    && matches!(&expr[13], Instr::F32Const { value } if *value == 0.0)
                    && matches!(&expr[14], Instr::F32Gt);
                let is_i32_relu = elem == ElemType::I32
                    && matches!(&expr[6], Instr::I32Const { value: 0 })
                    && matches!(&expr[13], Instr::I32Const { value: 0 })
                    && matches!(&expr[14], Instr::I32GtS);
                if is_f32_relu {
                    return Some(mk_plan(
                        module,
                        VectorKernelKind::F32Relu,
                        a1,
                        None,
                        Some(dst),
                        len_param,
                        memory_pages,
                    ));
                }
                if is_i32_relu {
                    return Some(mk_plan(
                        module,
                        VectorKernelKind::I32Relu,
                        a1,
                        None,
                        Some(dst),
                        len_param,
                        memory_pages,
                    ));
                }
            }
        }
        return None;
    }

    // Case B: Reduction kernels returning accumulator `ret_local`.
    let acc_elem = match res_ty {
        ValType::I32 => ElemType::I32,
        ValType::F32 => ElemType::F32,
        _ => return None,
    };
    if !inits
        .iter()
        .any(|(idx, ty)| *idx == ret_local && *ty == acc_elem)
    {
        return None;
    }
    if core.len() < 9 {
        return None;
    }
    if !matches!(&core[0], Instr::LocalGet { index } if *index == ret_local)
        || !matches!(core.last(), Some(Instr::LocalSet { index }) if *index == ret_local)
    {
        return None;
    }
    let acc_expr = &core[1..core.len() - 1];

    // Sum: `load(a), add` (len = 7)
    if acc_expr.len() == 7 {
        let a = match_load(&acc_expr[..6], iv, acc_elem)?;
        let kind = match (acc_elem, &acc_expr[6]) {
            (ElemType::I32, Instr::I32Add) => VectorKernelKind::I32Sum,
            (ElemType::F32, Instr::F32Add) => VectorKernelKind::F32Sum,
            _ => return None,
        };
        return Some(mk_plan(
            module,
            kind,
            a,
            None,
            None,
            len_param,
            memory_pages,
        ));
    }

    // Dot product: `load(a), load(b), mul, add` (len = 14)
    if acc_expr.len() == 14 {
        let a = match_load(&acc_expr[..6], iv, acc_elem)?;
        let b = match_load(&acc_expr[6..12], iv, acc_elem)?;
        let kind = match (acc_elem, &acc_expr[12], &acc_expr[13]) {
            (ElemType::I32, Instr::I32Mul, Instr::I32Add) => VectorKernelKind::I32DotProduct,
            (ElemType::F32, Instr::F32Mul, Instr::F32Add) => VectorKernelKind::F32DotProduct,
            _ => return None,
        };
        return Some(mk_plan(
            module,
            kind,
            a,
            Some(b),
            None,
            len_param,
            memory_pages,
        ));
    }

    None
}

trait ToElem {
    fn to_elem(self) -> ElemType;
}

impl ToElem for ValType {
    fn to_elem(self) -> ElemType {
        match self {
            ValType::F32 | ValType::F64 => ElemType::F32,
            ValType::I32 | ValType::I64 => ElemType::I32,
        }
    }
}
