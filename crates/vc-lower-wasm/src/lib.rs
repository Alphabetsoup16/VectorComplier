#![forbid(unsafe_code)]
//! Wasm lowering and core `.wasm` binary lifting for Program IR v2.

pub mod lift;
mod lower;

pub use lift::lift_wasm_function;
pub use lower::{lower_module, LowerError};
