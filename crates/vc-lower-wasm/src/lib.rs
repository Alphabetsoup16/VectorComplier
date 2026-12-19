#![forbid(unsafe_code)]
//! Wasm lowering, SIMD `v128` auto-vectorization, Metal/WGSL shader emission, and core `.wasm` lifting for Program IR v2.

pub mod component;
pub mod gpu;
pub mod lift;
mod lower;
pub mod simd;
pub mod vectorize;

pub use component::lower_component;
pub use gpu::{emit_gpu_shader, GpuShaderArtifact, GpuTarget};
pub use lift::{lift_wasm_function, list_wasm_exports};
pub use lower::{lower_module, LowerError};
pub use simd::{lower_module_simd, SimdLowerReport};
pub use vectorize::{analyze_vectorizable_kernel, ElemType, VectorKernelKind, VectorKernelPlan};
