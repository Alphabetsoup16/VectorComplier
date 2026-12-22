#![forbid(unsafe_code)]
//! `VectorCompiler` intermediate representation (Program IR).
//!
//! **v2:** single exported function, Wasm-aligned types including floats, structured control flow.

mod ast;
pub mod decompile;
pub mod diagnostics;
mod limits;
pub mod loops;
pub mod metrics;
pub mod patch;
pub mod tokens;
pub mod typed_mask;
mod validate;

pub use ast::{Func, FuncSig, ImportDecl, Instr, Module, ValType, PROGRAM_IR_VERSION};
pub use decompile::{decompile_module, DecompileLang};
pub use diagnostics::{
    all_explain_entries, explain_code, fix_plan, parse_summary, validate_report, Diagnostic,
    DiagnosticCode, ExplainEntry, FixPlan, ParseSummary, RepairHint, ValidateReport,
};
pub use limits::{
    ARENA_ALIGN, ARENA_BASE_ADDR, ARENA_CURSOR_ADDR, MAX_BODY_INSTRS, MAX_CONTROL_DEPTH,
    MAX_DECLARED_LOCALS, MAX_EXPORT_NAME_LEN, MAX_HELPERS, MAX_IMPORTS, MAX_IMPORT_NAME_LEN,
    MAX_MEMORY_PAGES, MAX_PARAMS, WASM_PAGE_BYTES,
};
pub use loops::{
    analyze_bounded_block_loop, analyze_bounded_loop, BoundedLoopInfo, LoopKind, MAX_UNROLL_TRIPS,
};
pub use metrics::{instr_tree_node_count, max_control_nesting_depth};
pub use patch::{apply_cas_patch, IrPatch, PatchError, PatchOutcome, PatchTarget};
pub use serde_json;
pub use tokens::{eval_tokens_i32_fast, infer_shorthand_num_params, parse_token_shorthand};
pub use typed_mask::{
    decode_typed_tokens, ir_body_to_typed_token_names, TypedControlKind, TypedStackMaskState,
    TypedToken, TypedValConfig, MAX_I32_LITS, MAX_I64_LITS,
};
pub use validate::{validate_func, validate_func_with_imports, validate_module, ValidationError};
