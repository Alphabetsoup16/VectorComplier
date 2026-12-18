#![forbid(unsafe_code)]
//! Wasm lowering and core `.wasm` binary lifting for Program IR v2.

pub mod component;
pub mod lift;
mod lower;

pub use component::lower_component;
pub use lift::{lift_wasm_function, list_wasm_exports};
pub use lower::{lower_module, LowerError};
