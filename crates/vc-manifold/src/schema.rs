//! Single-source-of-truth MCP & CLI tool definitions (`tool_catalog`).
//!
//! Both `manifold` CLI subcommands (`CLI_SUBCOMMANDS`) and the MCP server's
//! `tools/list` + `tools/call` schemas read directly from this registry so
//! tool names, enums, parameter schemas, and `outputSchema` stay in lockstep.

use serde::Serialize;
use serde_json::{json, Value};

/// Subcommands corresponding 1:1 with [`tool_catalog()`] (verified by integration tests).
pub const CLI_SUBCOMMANDS: [&str; 6] = [
    "synth",
    "optimize",
    "prove-equiv",
    "decompile",
    "run",
    "link",
];

#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize)]
#[serde(rename_all = "camelCase")]
pub struct ToolAnnotations {
    pub read_only_hint: bool,
    pub destructive_hint: bool,
    pub idempotent_hint: bool,
    pub open_world_hint: bool,
}

#[derive(Clone, Debug, PartialEq, Serialize)]
pub struct ToolDef {
    pub name: &'static str,
    pub cli_subcommand: &'static str,
    pub title: &'static str,
    pub description: &'static str,
    pub input_schema: Value,
    pub output_schema: Value,
    pub annotations: ToolAnnotations,
}

/// Complete, context-efficient catalog of `manifold` tools.
pub fn tool_catalog() -> Vec<ToolDef> {
    vec![
        ToolDef {
            name: "manifold_synth",
            cli_subcommand: "synth",
            title: "Synthesize Verified Wasm Kernel",
            description: "Synthesize a minimal, statically valid WebAssembly i32 kernel from I/O examples, \
                          simplify it via egg equality saturation, optionally prove full-domain equivalence against a \
                          reference module via Z3 CEGIS, and optionally link host/Wasm capabilities (set link_builtin=true \
                          for ops like popcnt, gcd, isqrt, crc32, or Hamming distance). Use `decompile` for a human-readable view.",
            input_schema: json!({
                "type": "object",
                "additionalProperties": false,
                "properties": {
                    "io": {
                        "type": "string",
                        "description": "Inline I/O examples, e.g. \"1,2->3; 40,2->42\" or unary \"-5->0; 0->0; 7->7\" or zero-arg \"->42\". Provide `io` or `cases`."
                    },
                    "cases": {
                        "type": "array",
                        "description": "Structured I/O examples if not using `io` string.",
                        "items": {
                            "type": "object",
                            "additionalProperties": false,
                            "required": ["args", "expect_i32"],
                            "properties": {
                                "args": { "type": "array", "items": { "type": "integer" } },
                                "expect_i32": { "type": "integer" }
                            }
                        }
                    },
                    "ref_ir": { "type": "object", "description": "Optional reference Program IR v2 JSON object to enforce formal CEGIS equivalence." },
                    "ref_ir_path": { "type": "string", "description": "Optional path to reference `.vcir` JSON file for formal CEGIS equivalence." },
                    "solver": { "type": "string", "enum": ["auto", "z3", "bitwuzla", "fuzz"], "default": "auto" },
                    "link_builtin": { "type": "boolean", "default": false, "description": "Allow Latent Dynamic Linking to std.math/std.bits/std.hash/std.signal host packs." },
                    "link_table": { "type": "string", "description": "Optional path to an indexed `.vlst.json` latent symbol table." },
                    "decompile": { "type": "string", "enum": ["expr", "rust", "python", "c"], "description": "Optional lazy human-readable rendering language." },
                    "output_vcir": { "type": "string", "description": "Optional file path to write canonical Program IR JSON." },
                    "output_wasm": { "type": "string", "description": "Optional file path to write compiled `.wasm` bytes." },
                    "pop_size": { "type": "integer", "minimum": 8, "maximum": 256, "default": 48 },
                    "max_iters": { "type": "integer", "minimum": 1, "maximum": 100, "default": 25 },
                    "smc_particles": { "type": "integer", "minimum": 0, "maximum": 128, "default": 16 },
                    "seed": { "type": "integer", "minimum": 0, "default": 0 }
                }
            }),
            output_schema: json!({
                "type": "object",
                "required": ["ok", "cases_passed", "cases_total", "wasm_bytes", "module"],
                "properties": {
                    "ok": { "type": "boolean" },
                    "solved_cases": { "type": "boolean" },
                    "link_strategy": { "type": ["string", "null"] },
                    "formal_equivalent": { "type": ["boolean", "null"] },
                    "solver": { "type": ["string", "null"] },
                    "cegis_rounds": { "type": "integer" },
                    "evaluations": { "type": "integer" },
                    "cases_passed": { "type": "integer" },
                    "cases_total": { "type": "integer" },
                    "wasm_bytes": { "type": "integer" },
                    "decompiled": { "type": ["string", "null"] },
                    "module": { "type": "object" }
                }
            }),
            annotations: ToolAnnotations {
                read_only_hint: false,
                destructive_hint: false,
                idempotent_hint: true,
                open_world_hint: false,
            },
        },
        ToolDef {
            name: "manifold_optimize",
            cli_subcommand: "optimize",
            title: "E-Graph Superoptimize Program IR",
            description: "Canonicalize and shrink a Program IR v2 module (including opaque call_import nodes) via \
                          sound 32-bit wrapping `egg` equality saturation, returning instruction/byte reductions.",
            input_schema: json!({
                "type": "object",
                "additionalProperties": false,
                "properties": {
                    "ir": { "type": "object", "description": "Program IR v2 module JSON object (supply `ir` or `ir_path`)." },
                    "ir_path": { "type": "string", "description": "Path to a `.vcir` Program IR JSON file." },
                    "token_vocab": { "type": "boolean", "default": false, "description": "Restrict extracted constants to the 31-token neural vocabulary." },
                    "decompile": { "type": "string", "enum": ["expr", "rust", "python", "c"], "description": "Optional lazy rendering of the optimized IR." }
                }
            }),
            output_schema: json!({
                "type": "object",
                "required": ["ok", "changed", "orig_instrs", "opt_instrs", "orig_wasm_bytes", "opt_wasm_bytes", "module"],
                "properties": {
                    "ok": { "type": "boolean" },
                    "changed": { "type": "boolean" },
                    "orig_instrs": { "type": "integer" },
                    "opt_instrs": { "type": "integer" },
                    "orig_wasm_bytes": { "type": "integer" },
                    "opt_wasm_bytes": { "type": "integer" },
                    "decompiled": { "type": ["string", "null"] },
                    "module": { "type": "object" }
                }
            }),
            annotations: ToolAnnotations {
                read_only_hint: true,
                destructive_hint: false,
                idempotent_hint: true,
                open_world_hint: false,
            },
        },
        ToolDef {
            name: "manifold_prove_equiv",
            cli_subcommand: "prove-equiv",
            title: "Formally Prove Equivalence (SMT QF_BV / QF_UFBV)",
            description: "Prove full-domain bitvector equivalence (or produce an exact distinguishing counterexample) \
                          between two Program IR v2 modules using Z3, Bitwuzla, or differential fuzzing. Automatically \
                          uses QF_UFBV when imports are present.",
            input_schema: json!({
                "type": "object",
                "additionalProperties": false,
                "properties": {
                    "spec_ir": { "type": "object", "description": "Specification Program IR v2 JSON object." },
                    "spec_ir_path": { "type": "string", "description": "Path to specification `.vcir` file." },
                    "cand_ir": { "type": "object", "description": "Candidate Program IR v2 JSON object." },
                    "cand_ir_path": { "type": "string", "description": "Path to candidate `.vcir` file." },
                    "solver": { "type": "string", "enum": ["auto", "z3", "bitwuzla", "fuzz"], "default": "auto" },
                    "emit_smt2": { "type": "boolean", "default": false, "description": "If true, return the SMT-LIB2 query string without running the solver." },
                    "link_builtin": { "type": "boolean", "default": false, "description": "Supply std.* host implementations for QF_UFBV counterexample confirmation/fuzzing." },
                    "link_table": { "type": "string", "description": "Optional `.vlst.json` symbol table for QF_UFBV host confirmation." }
                }
            }),
            output_schema: json!({
                "type": "object",
                "required": ["equivalent", "proven_formal", "solver"],
                "properties": {
                    "equivalent": { "type": "boolean" },
                    "proven_formal": { "type": "boolean" },
                    "solver": { "type": "string" },
                    "counterexample": { "type": ["object", "null"] },
                    "cases_checked": { "type": ["integer", "null"] },
                    "smt2": { "type": ["string", "null"] }
                }
            }),
            annotations: ToolAnnotations {
                read_only_hint: true,
                destructive_hint: false,
                idempotent_hint: true,
                open_world_hint: false,
            },
        },
        ToolDef {
            name: "manifold_decompile",
            cli_subcommand: "decompile",
            title: "Decompile Program IR to Human View",
            description: "Lazily render a validated Program IR v2 module (including imports and locals) into clean \
                          infix expressions, Rust, Python, or C99 source code for human review.",
            input_schema: json!({
                "type": "object",
                "additionalProperties": false,
                "properties": {
                    "ir": { "type": "object", "description": "Program IR v2 module JSON object (supply `ir` or `ir_path`)." },
                    "ir_path": { "type": "string", "description": "Path to `.vcir` JSON file." },
                    "lang": { "type": "string", "enum": ["expr", "rust", "python", "c"], "default": "rust" },
                    "optimize": { "type": "boolean", "default": true, "description": "Simplify with `egg` e-graphs before rendering." }
                }
            }),
            output_schema: json!({
                "type": "object",
                "required": ["ok", "lang", "optimized", "code"],
                "properties": {
                    "ok": { "type": "boolean" },
                    "lang": { "type": "string" },
                    "optimized": { "type": "boolean" },
                    "code": { "type": "string" }
                }
            }),
            annotations: ToolAnnotations {
                read_only_hint: true,
                destructive_hint: false,
                idempotent_hint: true,
                open_world_hint: false,
            },
        },
        ToolDef {
            name: "manifold_run",
            cli_subcommand: "run",
            title: "Run Kernel in Fuel-Metered Wasmtime Sandbox",
            description: "Execute a Program IR v2 module or compiled `.wasm` binary inside Wasmtime under hard \
                          fuel limits, epoch wall-clock preemption, and zero-trust capability allowlists.",
            input_schema: json!({
                "type": "object",
                "additionalProperties": false,
                "required": ["args"],
                "properties": {
                    "ir": { "type": "object", "description": "Inline Program IR v2 JSON object (supply `ir`, `ir_path`, or `wasm_path`)." },
                    "ir_path": { "type": "string", "description": "Path to `.vcir` JSON file." },
                    "wasm_path": { "type": "string", "description": "Path to compiled `.wasm` file." },
                    "export": { "type": "string", "default": "run" },
                    "args": { "type": "array", "items": { "type": "integer" }, "description": "i32 arguments matching function arity." },
                    "fuel": { "type": "integer", "minimum": 1, "default": 50000 },
                    "wall_ms": { "type": "integer", "minimum": 1, "description": "Optional guest wall-clock timeout in ms." },
                    "expect": { "type": "integer", "description": "Optional expected i32 return value assertion." },
                    "link_builtin": { "type": "boolean", "default": false, "description": "Bind std.* host capabilities when running imported Wasm." },
                    "link_table": { "type": "string", "description": "Optional `.vlst.json` symbol table when running linked `.wasm`." }
                }
            }),
            output_schema: json!({
                "type": "object",
                "required": ["ok", "result_i32", "wasm_bytes"],
                "properties": {
                    "ok": { "type": "boolean" },
                    "result_i32": { "type": "integer" },
                    "matched_expect": { "type": ["boolean", "null"] },
                    "wasm_bytes": { "type": "integer" }
                }
            }),
            annotations: ToolAnnotations {
                read_only_hint: true,
                destructive_hint: false,
                idempotent_hint: true,
                open_world_hint: false,
            },
        },
        ToolDef {
            name: "manifold_link",
            cli_subcommand: "link",
            title: "Latent Dynamic Linking Search & Index",
            description: "Discover, search semantically or behaviorally in R^256 latent space, or index external \
                          `.wasm` libraries, `.wit` interfaces, and built-in `std.*` host capabilities into a `.vlst.json` table.",
            input_schema: json!({
                "type": "object",
                "additionalProperties": false,
                "required": ["action"],
                "properties": {
                    "action": {
                        "type": "string",
                        "enum": ["list_builtin", "search", "index"],
                        "description": "`list_builtin` lists compact docs/sigs; `search` retrieves top-k symbols by `query` or `io`; `index` builds a `.vlst.json` file."
                    },
                    "query": { "type": "string", "description": "Natural-language intent query for `action=search`." },
                    "io": { "type": "string", "description": "Behavioral I/O spec (`48,18->6; 100,25->25`) for `action=search`." },
                    "table_path": { "type": "string", "description": "Optional `.vlst.json` path (defaults to built-in std.* packs when omitted in search)." },
                    "out_path": { "type": "string", "description": "Output `.vlst.json` path required for `action=index`." },
                    "builtin": { "type": "boolean", "default": true, "description": "Include std.* built-in packs." },
                    "wasms": { "type": "array", "items": { "type": "string" }, "description": "External Wasm specs formatted `NAMESPACE=PATH.wasm` for `action=index`." },
                    "wits": { "type": "array", "items": { "type": "string" }, "description": "Paths to `.wit` files for `action=index`." },
                    "fuel": { "type": "integer", "minimum": 1, "default": 50000 },
                    "top_k": { "type": "integer", "minimum": 1, "maximum": 50, "default": 5 }
                }
            }),
            output_schema: json!({
                "type": "object",
                "required": ["ok", "action"],
                "properties": {
                    "ok": { "type": "boolean" },
                    "action": { "type": "string" },
                    "total_symbols": { "type": ["integer", "null"] },
                    "out_path": { "type": ["string", "null"] },
                    "matches": { "type": ["array", "null"] },
                    "symbols": { "type": ["array", "null"] }
                }
            }),
            annotations: ToolAnnotations {
                read_only_hint: false,
                destructive_hint: false,
                idempotent_hint: true,
                open_world_hint: false,
            },
        },
    ]
}
