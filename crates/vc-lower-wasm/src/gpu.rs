//! Apple Metal and WebGPU (`WGSL`) compute shader emitter for vectorizable Program IR v2 (`v27`).
//!
//! Emits standalone `.metal` shaders (`#include <metal_stdlib>`), MLX `mx.fast.metal_kernel`
//! body strings for live execution on Apple Silicon GPU, and WebGPU `@compute` WGSL shaders.

use std::fmt::Write as _;

use serde::{Deserialize, Serialize};
use vc_ir::Module as IrModule;

use crate::lower::LowerError;
use crate::vectorize::{analyze_vectorizable_kernel, ElemType, VectorKernelKind};

/// Target GPU shading language.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum GpuTarget {
    Metal,
    Wgsl,
}

impl GpuTarget {
    /// Parse case-insensitive target name (`metal` or `wgsl`/`webgpu`).
    #[must_use]
    pub fn parse_name(raw: &str) -> Option<Self> {
        match raw.trim().to_ascii_lowercase().as_str() {
            "metal" | "msl" => Some(Self::Metal),
            "wgsl" | "webgpu" => Some(Self::Wgsl),
            _ => None,
        }
    }

    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Metal => "metal",
            Self::Wgsl => "wgsl",
        }
    }
}

/// Generated GPU compute shader artifact paired with optional MLX live kernel metadata.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct GpuShaderArtifact {
    pub target: String,
    pub kernel_name: String,
    pub pattern: String,
    pub elem_type: String,
    pub workgroup_size: u32,
    pub shader_source: String,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub mlx_kernel_body: Option<String>,
    pub input_names: Vec<String>,
    pub output_names: Vec<String>,
}

fn sanitize_ident(raw: &str) -> String {
    let mut s: String = raw
        .chars()
        .map(|c| {
            if c.is_ascii_alphanumeric() || c == '_' {
                c
            } else {
                '_'
            }
        })
        .collect();
    if s.is_empty() || s.starts_with(|c: char| c.is_ascii_digit()) {
        s.insert_str(0, "vc_");
    }
    s
}

fn metal_type(elem: ElemType) -> &'static str {
    match elem {
        ElemType::F32 => "float",
        ElemType::I32 => "int",
    }
}

fn wgsl_type(elem: ElemType) -> &'static str {
    match elem {
        ElemType::F32 => "f32",
        ElemType::I32 => "i32",
    }
}

fn emit_metal(
    kernel_name: &str,
    kind: VectorKernelKind,
) -> (String, String, Vec<String>, Vec<String>) {
    let elem = kind.elem_type();
    let ty = metal_type(elem);
    let mut src = String::new();
    let _ = writeln!(src, "#include <metal_stdlib>");
    let _ = writeln!(src, "using namespace metal;");
    let _ = writeln!(src);

    let (inputs, outputs, mlx_body) = match kind {
        VectorKernelKind::F32VecAdd => {
            let _ = writeln!(
                src,
                "kernel void {kernel_name}(device const float* a [[buffer(0)]], device const float* b [[buffer(1)]], device float* out [[buffer(2)]], constant uint& n [[buffer(3)]], uint i [[thread_position_in_grid]]) {{ if (i < n) out[i] = a[i] + b[i]; }}"
            );
            (
                vec!["a".into(), "b".into()],
                vec!["out".into()],
                "uint i = thread_position_in_grid.x; out[i] = a[i] + b[i];".into(),
            )
        }
        VectorKernelKind::F32VecSub => {
            let _ = writeln!(
                src,
                "kernel void {kernel_name}(device const float* a [[buffer(0)]], device const float* b [[buffer(1)]], device float* out [[buffer(2)]], constant uint& n [[buffer(3)]], uint i [[thread_position_in_grid]]) {{ if (i < n) out[i] = a[i] - b[i]; }}"
            );
            (
                vec!["a".into(), "b".into()],
                vec!["out".into()],
                "uint i = thread_position_in_grid.x; out[i] = a[i] - b[i];".into(),
            )
        }
        VectorKernelKind::F32VecMul => {
            let _ = writeln!(
                src,
                "kernel void {kernel_name}(device const float* a [[buffer(0)]], device const float* b [[buffer(1)]], device float* out [[buffer(2)]], constant uint& n [[buffer(3)]], uint i [[thread_position_in_grid]]) {{ if (i < n) out[i] = a[i] * b[i]; }}"
            );
            (
                vec!["a".into(), "b".into()],
                vec!["out".into()],
                "uint i = thread_position_in_grid.x; out[i] = a[i] * b[i];".into(),
            )
        }
        VectorKernelKind::F32Saxpy { .. } => {
            let _ = writeln!(
                src,
                "kernel void {kernel_name}(device const float* a [[buffer(0)]], device const float* b [[buffer(1)]], device const float* alpha [[buffer(2)]], device float* out [[buffer(3)]], constant uint& n [[buffer(4)]], uint i [[thread_position_in_grid]]) {{ if (i < n) out[i] = alpha[0] * a[i] + b[i]; }}"
            );
            (
                vec!["a".into(), "b".into(), "alpha".into()],
                vec!["out".into()],
                "uint i = thread_position_in_grid.x; out[i] = alpha[0] * a[i] + b[i];".into(),
            )
        }
        VectorKernelKind::F32Relu => {
            let _ = writeln!(
                src,
                "kernel void {kernel_name}(device const float* a [[buffer(0)]], device float* out [[buffer(1)]], constant uint& n [[buffer(2)]], uint i [[thread_position_in_grid]]) {{ if (i < n) out[i] = a[i] > 0.0f ? a[i] : 0.0f; }}"
            );
            (
                vec!["a".into()],
                vec!["out".into()],
                "uint i = thread_position_in_grid.x; out[i] = a[i] > 0.0f ? a[i] : 0.0f;".into(),
            )
        }
        VectorKernelKind::F32ScaleBias { .. } => {
            let _ = writeln!(
                src,
                "kernel void {kernel_name}(device const float* a [[buffer(0)]], device const float* scale [[buffer(1)]], device const float* bias [[buffer(2)]], device float* out [[buffer(3)]], constant uint& n [[buffer(4)]], uint i [[thread_position_in_grid]]) {{ if (i < n) out[i] = a[i] * scale[0] + bias[0]; }}"
            );
            (
                vec!["a".into(), "scale".into(), "bias".into()],
                vec!["out".into()],
                "uint i = thread_position_in_grid.x; out[i] = a[i] * scale[0] + bias[0];".into(),
            )
        }
        VectorKernelKind::I32VecAdd => {
            let _ = writeln!(
                src,
                "kernel void {kernel_name}(device const int* a [[buffer(0)]], device const int* b [[buffer(1)]], device int* out [[buffer(2)]], constant uint& n [[buffer(3)]], uint i [[thread_position_in_grid]]) {{ if (i < n) out[i] = a[i] + b[i]; }}"
            );
            (
                vec!["a".into(), "b".into()],
                vec!["out".into()],
                "uint i = thread_position_in_grid.x; out[i] = a[i] + b[i];".into(),
            )
        }
        VectorKernelKind::I32VecSub => {
            let _ = writeln!(
                src,
                "kernel void {kernel_name}(device const int* a [[buffer(0)]], device const int* b [[buffer(1)]], device int* out [[buffer(2)]], constant uint& n [[buffer(3)]], uint i [[thread_position_in_grid]]) {{ if (i < n) out[i] = a[i] - b[i]; }}"
            );
            (
                vec!["a".into(), "b".into()],
                vec!["out".into()],
                "uint i = thread_position_in_grid.x; out[i] = a[i] - b[i];".into(),
            )
        }
        VectorKernelKind::I32VecMul => {
            let _ = writeln!(
                src,
                "kernel void {kernel_name}(device const int* a [[buffer(0)]], device const int* b [[buffer(1)]], device int* out [[buffer(2)]], constant uint& n [[buffer(3)]], uint i [[thread_position_in_grid]]) {{ if (i < n) out[i] = a[i] * b[i]; }}"
            );
            (
                vec!["a".into(), "b".into()],
                vec!["out".into()],
                "uint i = thread_position_in_grid.x; out[i] = a[i] * b[i];".into(),
            )
        }
        VectorKernelKind::I32VecXor => {
            let _ = writeln!(
                src,
                "kernel void {kernel_name}(device const int* a [[buffer(0)]], device const int* b [[buffer(1)]], device int* out [[buffer(2)]], constant uint& n [[buffer(3)]], uint i [[thread_position_in_grid]]) {{ if (i < n) out[i] = a[i] ^ b[i]; }}"
            );
            (
                vec!["a".into(), "b".into()],
                vec!["out".into()],
                "uint i = thread_position_in_grid.x; out[i] = a[i] ^ b[i];".into(),
            )
        }
        VectorKernelKind::I32XorMask { .. } => {
            let _ = writeln!(
                src,
                "kernel void {kernel_name}(device const int* a [[buffer(0)]], device const int* mask [[buffer(1)]], device int* out [[buffer(2)]], constant uint& n [[buffer(3)]], uint i [[thread_position_in_grid]]) {{ if (i < n) out[i] = a[i] ^ mask[0]; }}"
            );
            (
                vec!["a".into(), "mask".into()],
                vec!["out".into()],
                "uint i = thread_position_in_grid.x; out[i] = a[i] ^ mask[0];".into(),
            )
        }
        VectorKernelKind::I32Relu => {
            let _ = writeln!(
                src,
                "kernel void {kernel_name}(device const int* a [[buffer(0)]], device int* out [[buffer(1)]], constant uint& n [[buffer(2)]], uint i [[thread_position_in_grid]]) {{ if (i < n) out[i] = a[i] > 0 ? a[i] : 0; }}"
            );
            (
                vec!["a".into()],
                vec!["out".into()],
                "uint i = thread_position_in_grid.x; out[i] = a[i] > 0 ? a[i] : 0;".into(),
            )
        }
        VectorKernelKind::I32Sum | VectorKernelKind::F32Sum => {
            let _ = writeln!(
                src,
                "kernel void {kernel_name}(device const {ty}* a [[buffer(0)]], device {ty}* out [[buffer(1)]], constant uint& n [[buffer(2)]], uint tid [[thread_position_in_threadgroup]], uint tg [[threads_per_threadgroup]]) {{"
            );
            let _ = writeln!(src, "    threadgroup {ty} shared[256];");
            let _ = writeln!(src, "    {ty} acc = 0;");
            let _ = writeln!(src, "    for (uint i = tid; i < n; i += tg) acc += a[i];");
            let _ = writeln!(src, "    shared[tid] = acc;");
            let _ = writeln!(src, "    threadgroup_barrier(mem_flags::mem_threadgroup);");
            let _ = writeln!(src, "    for (uint s = tg / 2; s > 0; s >>= 1) {{");
            let _ = writeln!(src, "        if (tid < s) shared[tid] += shared[tid + s];");
            let _ = writeln!(
                src,
                "        threadgroup_barrier(mem_flags::mem_threadgroup);"
            );
            let _ = writeln!(src, "    }}");
            let _ = writeln!(src, "    if (tid == 0) out[0] = shared[0];");
            let _ = writeln!(src, "}}");
            let body = format!(
                "uint tid = thread_position_in_threadgroup.x; uint tg = threads_per_threadgroup.x; uint n = n_buf[0]; threadgroup {ty} shared[256]; {ty} acc = 0; for (uint i = tid; i < n; i += tg) {{ acc += a[i]; }} shared[tid] = acc; threadgroup_barrier(mem_flags::mem_threadgroup); for (uint s = tg >> 1; s > 0; s >>= 1) {{ if (tid < s) shared[tid] += shared[tid + s]; threadgroup_barrier(mem_flags::mem_threadgroup); }} if (tid == 0) out[0] = shared[0];"
            );
            (vec!["a".into(), "n_buf".into()], vec!["out".into()], body)
        }
        VectorKernelKind::I32DotProduct | VectorKernelKind::F32DotProduct => {
            let _ = writeln!(
                src,
                "kernel void {kernel_name}(device const {ty}* a [[buffer(0)]], device const {ty}* b [[buffer(1)]], device {ty}* out [[buffer(2)]], constant uint& n [[buffer(3)]], uint tid [[thread_position_in_threadgroup]], uint tg [[threads_per_threadgroup]]) {{"
            );
            let _ = writeln!(src, "    threadgroup {ty} shared[256];");
            let _ = writeln!(src, "    {ty} acc = 0;");
            let _ = writeln!(
                src,
                "    for (uint i = tid; i < n; i += tg) acc += a[i] * b[i];"
            );
            let _ = writeln!(src, "    shared[tid] = acc;");
            let _ = writeln!(src, "    threadgroup_barrier(mem_flags::mem_threadgroup);");
            let _ = writeln!(src, "    for (uint s = tg / 2; s > 0; s >>= 1) {{");
            let _ = writeln!(src, "        if (tid < s) shared[tid] += shared[tid + s];");
            let _ = writeln!(
                src,
                "        threadgroup_barrier(mem_flags::mem_threadgroup);"
            );
            let _ = writeln!(src, "    }}");
            let _ = writeln!(src, "    if (tid == 0) out[0] = shared[0];");
            let _ = writeln!(src, "}}");
            let body = format!(
                "uint tid = thread_position_in_threadgroup.x; uint tg = threads_per_threadgroup.x; uint n = n_buf[0]; threadgroup {ty} shared[256]; {ty} acc = 0; for (uint i = tid; i < n; i += tg) {{ acc += a[i] * b[i]; }} shared[tid] = acc; threadgroup_barrier(mem_flags::mem_threadgroup); for (uint s = tg >> 1; s > 0; s >>= 1) {{ if (tid < s) shared[tid] += shared[tid + s]; threadgroup_barrier(mem_flags::mem_threadgroup); }} if (tid == 0) out[0] = shared[0];"
            );
            (
                vec!["a".into(), "b".into(), "n_buf".into()],
                vec!["out".into()],
                body,
            )
        }
    };

    (src, mlx_body, inputs, outputs)
}

fn emit_wgsl(kernel_name: &str, kind: VectorKernelKind) -> (String, Vec<String>, Vec<String>) {
    let elem = kind.elem_type();
    let ty = wgsl_type(elem);
    let mut src = String::new();

    if kind.is_reduction() {
        let two_in = matches!(
            kind,
            VectorKernelKind::I32DotProduct | VectorKernelKind::F32DotProduct
        );
        let _ = writeln!(
            src,
            "@group(0) @binding(0) var<storage, read> a: array<{ty}>;"
        );
        if two_in {
            let _ = writeln!(
                src,
                "@group(0) @binding(1) var<storage, read> b: array<{ty}>;"
            );
            let _ = writeln!(
                src,
                "@group(0) @binding(2) var<storage, read_write> out: array<{ty}>;"
            );
            let _ = writeln!(src, "@group(0) @binding(3) var<uniform> n: u32;");
        } else {
            let _ = writeln!(
                src,
                "@group(0) @binding(1) var<storage, read_write> out: array<{ty}>;"
            );
            let _ = writeln!(src, "@group(0) @binding(2) var<uniform> n: u32;");
        }
        let _ = writeln!(src, "var<workgroup> shared_acc: array<{ty}, 64>;");
        let _ = writeln!(src, "@compute @workgroup_size(64)");
        let _ = writeln!(
            src,
            "fn {kernel_name}(@builtin(local_invocation_id) lid: vec3<u32>) {{"
        );
        let _ = writeln!(src, "    let tid = lid.x;");
        let _ = writeln!(src, "    var acc: {ty} = {ty}(0);");
        let expr = if two_in { "a[i] * b[i]" } else { "a[i]" };
        let _ = writeln!(
            src,
            "    for (var i = tid; i < n; i = i + 64u) {{ acc = acc + {expr}; }}"
        );
        let _ = writeln!(src, "    shared_acc[tid] = acc;");
        let _ = writeln!(src, "    workgroupBarrier();");
        let _ = writeln!(
            src,
            "    for (var s = 32u; s > 0u; s = s >> 1u) {{ if (tid < s) {{ shared_acc[tid] = shared_acc[tid] + shared_acc[tid + s]; }} workgroupBarrier(); }}"
        );
        let _ = writeln!(src, "    if (tid == 0u) {{ out[0] = shared_acc[0]; }}");
        let _ = writeln!(src, "}}");
        let inputs = if two_in {
            vec!["a".into(), "b".into(), "n".into()]
        } else {
            vec!["a".into(), "n".into()]
        };
        return (src, inputs, vec!["out".into()]);
    }

    let (header, body_expr, inputs) = match kind {
        VectorKernelKind::F32VecAdd => (
            "@group(0) @binding(0) var<storage, read> a: array<f32>;\n@group(0) @binding(1) var<storage, read> b: array<f32>;\n@group(0) @binding(2) var<storage, read_write> out: array<f32>;\n@group(0) @binding(3) var<uniform> n: u32;",
            "out[i] = a[i] + b[i];",
            vec!["a".into(), "b".into()],
        ),
        VectorKernelKind::F32VecSub => (
            "@group(0) @binding(0) var<storage, read> a: array<f32>;\n@group(0) @binding(1) var<storage, read> b: array<f32>;\n@group(0) @binding(2) var<storage, read_write> out: array<f32>;\n@group(0) @binding(3) var<uniform> n: u32;",
            "out[i] = a[i] - b[i];",
            vec!["a".into(), "b".into()],
        ),
        VectorKernelKind::F32VecMul => (
            "@group(0) @binding(0) var<storage, read> a: array<f32>;\n@group(0) @binding(1) var<storage, read> b: array<f32>;\n@group(0) @binding(2) var<storage, read_write> out: array<f32>;\n@group(0) @binding(3) var<uniform> n: u32;",
            "out[i] = a[i] * b[i];",
            vec!["a".into(), "b".into()],
        ),
        VectorKernelKind::F32Saxpy { .. } => (
            "@group(0) @binding(0) var<storage, read> a: array<f32>;\n@group(0) @binding(1) var<storage, read> b: array<f32>;\n@group(0) @binding(2) var<storage, read> alpha: array<f32>;\n@group(0) @binding(3) var<storage, read_write> out: array<f32>;\n@group(0) @binding(4) var<uniform> n: u32;",
            "out[i] = alpha[0] * a[i] + b[i];",
            vec!["a".into(), "b".into(), "alpha".into()],
        ),
        VectorKernelKind::F32Relu => (
            "@group(0) @binding(0) var<storage, read> a: array<f32>;\n@group(0) @binding(1) var<storage, read_write> out: array<f32>;\n@group(0) @binding(2) var<uniform> n: u32;",
            "out[i] = select(0.0, a[i], a[i] > 0.0);",
            vec!["a".into()],
        ),
        VectorKernelKind::F32ScaleBias { .. } => (
            "@group(0) @binding(0) var<storage, read> a: array<f32>;\n@group(0) @binding(1) var<storage, read> scale: array<f32>;\n@group(0) @binding(2) var<storage, read> bias: array<f32>;\n@group(0) @binding(3) var<storage, read_write> out: array<f32>;\n@group(0) @binding(4) var<uniform> n: u32;",
            "out[i] = a[i] * scale[0] + bias[0];",
            vec!["a".into(), "scale".into(), "bias".into()],
        ),
        VectorKernelKind::I32VecAdd => (
            "@group(0) @binding(0) var<storage, read> a: array<i32>;\n@group(0) @binding(1) var<storage, read> b: array<i32>;\n@group(0) @binding(2) var<storage, read_write> out: array<i32>;\n@group(0) @binding(3) var<uniform> n: u32;",
            "out[i] = a[i] + b[i];",
            vec!["a".into(), "b".into()],
        ),
        VectorKernelKind::I32VecSub => (
            "@group(0) @binding(0) var<storage, read> a: array<i32>;\n@group(0) @binding(1) var<storage, read> b: array<i32>;\n@group(0) @binding(2) var<storage, read_write> out: array<i32>;\n@group(0) @binding(3) var<uniform> n: u32;",
            "out[i] = a[i] - b[i];",
            vec!["a".into(), "b".into()],
        ),
        VectorKernelKind::I32VecMul => (
            "@group(0) @binding(0) var<storage, read> a: array<i32>;\n@group(0) @binding(1) var<storage, read> b: array<i32>;\n@group(0) @binding(2) var<storage, read_write> out: array<i32>;\n@group(0) @binding(3) var<uniform> n: u32;",
            "out[i] = a[i] * b[i];",
            vec!["a".into(), "b".into()],
        ),
        VectorKernelKind::I32VecXor => (
            "@group(0) @binding(0) var<storage, read> a: array<i32>;\n@group(0) @binding(1) var<storage, read> b: array<i32>;\n@group(0) @binding(2) var<storage, read_write> out: array<i32>;\n@group(0) @binding(3) var<uniform> n: u32;",
            "out[i] = a[i] ^ b[i];",
            vec!["a".into(), "b".into()],
        ),
        VectorKernelKind::I32XorMask { .. } => (
            "@group(0) @binding(0) var<storage, read> a: array<i32>;\n@group(0) @binding(1) var<storage, read> mask: array<i32>;\n@group(0) @binding(2) var<storage, read_write> out: array<i32>;\n@group(0) @binding(3) var<uniform> n: u32;",
            "out[i] = a[i] ^ mask[0];",
            vec!["a".into(), "mask".into()],
        ),
        VectorKernelKind::I32Relu => (
            "@group(0) @binding(0) var<storage, read> a: array<i32>;\n@group(0) @binding(1) var<storage, read_write> out: array<i32>;\n@group(0) @binding(2) var<uniform> n: u32;",
            "out[i] = select(0, a[i], a[i] > 0);",
            vec!["a".into()],
        ),
        VectorKernelKind::I32Sum
        | VectorKernelKind::F32Sum
        | VectorKernelKind::I32DotProduct
        | VectorKernelKind::F32DotProduct => unreachable!(),
    };
    let _ = writeln!(src, "{header}");
    let _ = writeln!(src, "@compute @workgroup_size(64)");
    let _ = writeln!(
        src,
        "fn {kernel_name}(@builtin(global_invocation_id) gid: vec3<u32>) {{"
    );
    let _ = writeln!(src, "    let i = gid.x;");
    let _ = writeln!(src, "    if (i < n) {{ {body_expr} }}");
    let _ = writeln!(src, "}}");
    (src, inputs, vec!["out".into()])
}

/// Emit an Apple Metal or WebGPU (`WGSL`) compute shader for a vectorizable Program IR v2 module.
pub fn emit_gpu_shader(
    module: &IrModule,
    target: GpuTarget,
) -> Result<GpuShaderArtifact, LowerError> {
    vc_ir::validate_module(module)?;
    let plan = analyze_vectorizable_kernel(module).ok_or_else(|| {
        LowerError::Component(
            "module does not match a vectorizable single-loop numerical kernel for GPU emission"
                .into(),
        )
    })?;
    let kernel_name = sanitize_ident(&plan.export_name);
    let (shader_source, mlx_kernel_body, input_names, output_names, workgroup_size) = match target {
        GpuTarget::Metal => {
            let (s, body, ins, outs) = emit_metal(&kernel_name, plan.kind);
            (s, Some(body), ins, outs, 256u32)
        }
        GpuTarget::Wgsl => {
            let (s, ins, outs) = emit_wgsl(&kernel_name, plan.kind);
            (s, None, ins, outs, 64u32)
        }
    };
    Ok(GpuShaderArtifact {
        target: target.as_str().to_string(),
        kernel_name,
        pattern: plan.pattern_name.to_string(),
        elem_type: plan.elem_type.as_str().to_string(),
        workgroup_size,
        shader_source,
        mlx_kernel_body,
        input_names,
        output_names,
    })
}
