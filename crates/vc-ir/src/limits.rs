//! Tier-1 resource limits for Program IR v2 (validation only).

/// Maximum instructions in a function body (including the final `return`).
pub const MAX_BODY_INSTRS: usize = 16_384;
/// Maximum function parameters.
pub const MAX_PARAMS: usize = 16;
/// Maximum locals declared after parameters (Wasm `locals` section).
pub const MAX_DECLARED_LOCALS: usize = 1024;
/// Maximum byte length of `Module::export_name` (UTF-8).
pub const MAX_EXPORT_NAME_LEN: usize = 128;

/// Maximum nesting depth for `block` / `if_else` trees (`Instr` tree depth).
pub const MAX_CONTROL_DEPTH: usize = 32;
/// Maximum typed capability/library imports per module.
pub const MAX_IMPORTS: usize = 32;
/// Maximum byte length of an import `module` or `name` identifier (UTF-8).
pub const MAX_IMPORT_NAME_LEN: usize = 128;
/// Maximum bounded Wasm linear memory pages (16 × 64 KiB = 1 MiB, matching rustc wasm32 stack).
pub const MAX_MEMORY_PAGES: u32 = 16;
/// Maximum internal DAG helper functions per module.
pub const MAX_HELPERS: usize = 16;
