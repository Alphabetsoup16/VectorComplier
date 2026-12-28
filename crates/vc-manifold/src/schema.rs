//! Single-source-of-truth MCP & CLI tool definitions (`tool_catalog`).
//!
//! Both `manifold` CLI subcommands (`CLI_SUBCOMMANDS`) and the MCP server's
//! `tools/list` + `tools/call` schemas read directly from this registry so
//! tool names, enums, parameter schemas, and `outputSchema` stay in lockstep.

use serde::Serialize;
use serde_json::{json, Value};

/// Subcommands corresponding 1:1 with [`tool_catalog()`] (verified by integration tests).
pub const CLI_SUBCOMMANDS: [&str; 7] = [
    "synth",
    "superopt",
    "verify",
    "decompile",
    "run",
    "link",
    "mask",
];

#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize)]
#[serde(rename_all = "camelCase")]
pub struct ToolAnnotations {
    pub read_only_hint: bool,
    pub destructive_hint: bool,
    pub idempotent_hint: bool,
    pub open_world_hint: bool,
}

fn cas_patch_schema() -> Value {
    json!({
        "type": "object",
        "description": "Transactional Compare-and-Swap (CAS) instruction-span patch applied before optimization/verification.",
        "additionalProperties": false,
        "required": ["target", "offset", "expected", "replacement"],
        "properties": {
            "target": {
                "type": "object",
                "additionalProperties": false,
                "required": ["kind"],
                "properties": {
                    "kind": { "type": "string", "enum": ["main", "helper"] },
                    "index": { "type": "integer", "minimum": 0 }
                }
            },
            "offset": { "type": "integer", "minimum": 0 },
            "expected": { "type": "array", "items": { "type": "object" } },
            "replacement": { "type": "array", "items": { "type": "object" } }
        }
    })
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
                    "typed_cases": {
                        "type": "array",
                        "description": "Typed Wasm I/O examples (`i32` / `i64` / `f32`, optional `memory_hex`) activating end-to-end `typed_wasm` neural synthesis.",
                        "items": {
                            "type": "object",
                            "additionalProperties": false,
                            "required": ["args", "expect"],
                            "properties": {
                                "args": {
                                    "type": "array",
                                    "items": {
                                        "type": "object",
                                        "additionalProperties": false,
                                        "required": ["type", "value"],
                                        "properties": {
                                            "type": { "type": "string", "enum": ["i32", "i64", "f32"] },
                                            "value": { "type": "number" }
                                        }
                                    }
                                },
                                "expect": {
                                    "type": "object",
                                    "additionalProperties": false,
                                    "required": ["type", "value"],
                                    "properties": {
                                        "type": { "type": "string", "enum": ["i32", "i64", "f32"] },
                                        "value": { "type": "number" }
                                    }
                                },
                                "memory_hex": { "type": "string" },
                                "expect_memory_hex": { "type": "string", "description": "Optional expected prefix of linear memory after execution (for in-place byte/slice mutations)." }
                            }
                        }
                    },
                    "param_types": {
                        "type": "array",
                        "items": { "type": "string", "enum": ["i32", "i64", "f32"] },
                        "description": "Optional explicit parameter types for `typed_wasm` synthesis."
                    },
                    "result_type": {
                        "type": "string",
                        "enum": ["i32", "i64", "f32"],
                        "description": "Optional explicit result type for `typed_wasm` synthesis."
                    },
                    "locals": {
                        "type": "array",
                        "items": { "type": "string", "enum": ["i32", "i64", "f32"] },
                        "description": "Optional local variable types for `typed_wasm` loops/accumulators."
                    },
                    "memory_pages": {
                        "type": "integer",
                        "minimum": 1,
                        "maximum": 4,
                        "description": "Optional linear memory page count (64 KiB each) for `typed_wasm` synthesis."
                    },
                    "helpers": {
                        "type": "array",
                        "description": "Optional compositional helper functions callable via `call_local_0..3`.",
                        "items": { "type": "object" }
                    },
                    "imports": {
                        "type": "array",
                        "description": "Optional typed import declarations (`{module, name, sig}`) callable via `call_import_0..3`.",
                        "items": { "type": "object" }
                    },
                    "ref_ir": { "type": "object", "description": "Optional reference Program IR v2 JSON object to enforce formal CEGIS equivalence." },
                    "ref_ir_path": { "type": "string", "description": "Optional path to reference `.vcir` JSON file for formal CEGIS equivalence." },
                    "candidate_ir": { "type": "object", "description": "Optional candidate Program IR v2 JSON sketch to validate, repair constants if needed, e-graph simplify, and Z3-prove via CEGIS (falls back to CEM + constant solver if sketch cannot fit all cases)." },
                    "candidate_tokens": { "type": "string", "description": "Compact token shorthand candidate sketch (e.g. \"arg0 arg1 add ret\" or \"local_get_0, local_get_1, i32_add, return\"). Ultra-low-token alternative to `candidate_ir`." },
                    "patch": cas_patch_schema(),
                    "solver": { "type": "string", "enum": ["auto", "z3", "bitwuzla", "fuzz"], "default": "auto" },
                    "link_builtin": { "type": "boolean", "default": false, "description": "Allow Latent Dynamic Linking to std.math/std.bits/std.hash/std.signal host packs." },
                    "link_table": { "type": "string", "description": "Optional path to an indexed `.vlst.json` latent symbol table." },
                    "decompile": { "type": "string", "enum": ["expr", "rust", "python", "c"], "description": "Optional lazy human-readable rendering language." },
                    "output_vcir": { "type": "string", "description": "Optional file path to write canonical Program IR JSON." },
                    "output_wasm": { "type": "string", "description": "Optional file path to write compiled `.wasm` bytes." },
                    "receipt_out": { "type": "string", "description": "Optional file path to write a detached HMAC-SHA256 or Ed25519 DSSE `.vcreceipt.json`." },
                    "signing_key_file": { "type": "string", "description": "Optional Ed25519 private signing key file (32-byte hex/base64) to emit a `DSSEv1` envelope when `receipt_out` is set." },
                    "compact": { "type": "boolean", "default": false, "description": "When true, omit verbose `module` IR JSON in response (sets `module: null` and returns `ir_sha256`) to minimize agent context tokens." },
                    "effort": {
                        "type": "string",
                        "enum": ["fast", "balanced", "thorough"],
                        "description": "Unified synthesis search budget preset (`fast`, `balanced`, or `thorough`). Individual low-level knobs (`pop_size`, `max_iters`, `smc_particles`, `wss_scale`, `root_lts_budget`, `intact_jump`) override preset defaults when supplied."
                    },
                    "pop_size": { "type": "integer", "minimum": 8, "maximum": 256, "default": 48 },
                    "max_iters": { "type": "integer", "minimum": 1, "maximum": 100, "default": 25 },
                    "smc_particles": { "type": "integer", "minimum": 0, "maximum": 128, "default": 16 },
                    "seed": { "type": "integer", "minimum": 0, "default": 0 },
                    "init_z": {
                        "type": "array",
                        "items": { "type": "number" },
                        "minItems": 256,
                        "maxItems": 256,
                        "description": "Optional starting 256-d latent vector for direct continuous latent refinement (defaults to the specification encoder)."
                    },
                    "sigma": {
                        "type": "number",
                        "minimum": 0.05,
                        "maximum": 2.5,
                        "default": 0.75,
                        "description": "Initial Gaussian exploration scale when refining around `init_z` or encoder output."
                    },
                    "prompt": {
                        "type": "string",
                        "description": "Optional natural-language intent prompt projected into latent space for zero-shot synthesis or ambiguous-I/O disambiguation."
                    },
                    "hidden_state": {
                        "type": "array",
                        "items": { "type": "number" },
                        "description": "Optional single-vector LLM residual-stream state projected through the configured latent adapter."
                    },
                    "hidden_states": {
                        "type": "array",
                        "minItems": 1,
                        "items": {
                            "type": "array",
                            "items": { "type": "number" }
                        },
                        "description": "Optional multi-token LLM residual-stream sequence (`T x d_in`) projected through the multi-slot latent resampler."
                    },
                    "hidden_states_f16_b64": {
                        "type": "string",
                        "description": "Optional compact IEEE-754 little-endian binary16 (`f16`) base64-encoded tensor (`T x d_in`) paired with `hidden_states_shape` (alternative to JSON `hidden_states`)."
                    },
                    "hidden_states_shape": {
                        "type": "array",
                        "minItems": 2,
                        "maxItems": 2,
                        "items": { "type": "integer", "minimum": 1 },
                        "description": "Two-element `[tokens, d_in]` dimensions required when passing `hidden_states_f16_b64`."
                    },
                    "adapter_weights": {
                        "type": "string",
                        "description": "Optional Safetensors path overriding the default latent adapter, resampler, or prompt encoder checkpoint."
                    },
                    "wss_scale": {
                        "type": "number",
                        "minimum": 0.0,
                        "maximum": 0.5,
                        "description": "Optional weight-perturbation scale during latent candidate sampling (prefer `--effort`)."
                    },
                    "root_lts_budget": {
                        "type": "integer",
                        "minimum": 0,
                        "maximum": 1024,
                        "description": "Optional tree-search expansion budget for typed synthesis (prefer `--effort`)."
                    },
                    "intact_jump": {
                        "type": "boolean",
                        "default": true,
                        "description": "Enable one-step predictive latent jumping toward execution-satisfying states during typed synthesis (prefer `--effort`)."
                    },
                    "budget_ms": {
                        "type": "integer",
                        "minimum": 10,
                        "maximum": 60000,
                        "description": "Optional wall-clock budget in milliseconds returning `meter` telemetry (`elapsed_ms`, `phase_stop`, `evaluations`, `budget_exhausted`)."
                    }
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
                    "receipt_digest": { "type": ["string", "null"] },
                    "ir_sha256": { "type": ["string", "null"] },
                    "decompiled": { "type": ["string", "null"] },
                    "z_init_norm": { "type": ["number", "null"] },
                    "z_best": { "type": ["array", "null"], "items": { "type": "number" } },
                    "z_delta_l2": { "type": ["number", "null"] },
                    "meter": { "type": ["object", "null"] },
                    "module": { "type": ["object", "null"] }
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
            name: "manifold_superopt",
            cli_subcommand: "superopt",
            title: "Lift, Superoptimize & Certify Program IR or Wasm",
            description: "Lift a core `.wasm` binary (or load Program IR / token shorthand), run sound `egg` equality-saturation \
                          superoptimization, compare instruction counts, `.wasm` byte sizes, and Wasmtime fuel consumed, and \
                          optionally prove equivalence via Z3 (`QF_BV` / `QF_UFBV`) or emit signed receipts.",
            input_schema: json!({
                "type": "object",
                "additionalProperties": false,
                "properties": {
                    "wasm_path": { "type": "string", "description": "Path to core `.wasm` file to lift into Program IR v2 and superoptimize." },
                    "ir": { "type": "object", "description": "Inline Program IR v2 JSON object." },
                    "ir_path": { "type": "string", "description": "Path to `.vcir` JSON file." },
                    "ir_tokens": { "type": "string", "description": "Compact token shorthand Program IR (e.g. \"arg0 0 + ret\")." },
                    "num_params": { "type": "integer", "minimum": 0, "maximum": 4, "description": "Optional i32 parameter count when using `ir_tokens` (inferred if omitted)." },
                    "export": { "type": "string", "description": "Exported Wasm function name to lift/run (defaults to first export or `run`)." },
                    "all_exports": { "type": "boolean", "default": false, "description": "Certify all supported exports in `wasm_path`." },
                    "exports": { "type": "array", "items": { "type": "string" }, "description": "Specific export names in `wasm_path` to superoptimize and certify." },
                    "out_dir": { "type": "string", "description": "Optional output directory to write certified `<export>.{vcir,wasm,vcreceipt.json}` artifacts." },
                    "receipts": { "type": "boolean", "default": false, "description": "Emit fail-closed signed receipts alongside certified artifacts (requires `out_dir`)." },
                    "key_file": { "type": "string", "description": "Optional HMAC receipt key file path when `receipts=true`." },
                    "signing_key_file": { "type": "string", "description": "Optional Ed25519 private signing key file (32-byte hex/base64) to emit `DSSEv1` receipts when `receipt_out` or `receipts=true` is set." },
                    "args": { "type": "array", "items": { "type": "integer" }, "description": "Optional sample i32 args to measure orig vs opt Wasmtime fuel." },
                    "fuel": { "type": "integer", "minimum": 1, "default": 50000 },
                    "prove": { "type": "boolean", "default": true, "description": "Prove full-domain equivalence between original and superoptimized IR (pass false for fast canonicalize-only mode)." },
                    "token_vocab": { "type": "boolean", "default": false, "description": "Restrict extracted constants to the 31-token neural vocabulary." },
                    "decompile": { "type": "string", "enum": ["expr", "rust", "python", "c"], "description": "Optional lazy rendering of the optimized IR." },
                    "solver": { "type": "string", "enum": ["auto", "z3", "bitwuzla", "fuzz"], "default": "auto" },
                    "link_builtin": { "type": "boolean", "default": false },
                    "link_table": { "type": "string" },
                    "output_vcir": { "type": "string" },
                    "output_wasm": { "type": "string" },
                    "receipt_out": { "type": "string", "description": "Optional file path to write a detached signed `.vcreceipt.json`." },
                    "compact": { "type": "boolean", "default": false, "description": "When true, omit verbose `module` IR JSON in response (sets `module: null` and returns `ir_sha256`)." },
                    "verify_probes": { "type": "boolean", "default": true, "description": "Behavioral Firewall: run 16 original-first behavioral & fuel verification probes across original and optimized Wasm." },
                    "patch": cas_patch_schema()
                }
            }),
            output_schema: json!({
                "type": "object",
                "required": ["ok", "lifted_from_wasm", "orig_instrs", "opt_instrs", "orig_wasm_bytes", "opt_wasm_bytes", "changed", "module"],
                "properties": {
                    "ok": { "type": "boolean" },
                    "lifted_from_wasm": { "type": "boolean" },
                    "orig_instrs": { "type": "integer" },
                    "opt_instrs": { "type": "integer" },
                    "orig_wasm_bytes": { "type": "integer" },
                    "opt_wasm_bytes": { "type": "integer" },
                    "orig_fuel_used": { "type": ["integer", "null"] },
                    "opt_fuel_used": { "type": ["integer", "null"] },
                    "formal_equivalent": { "type": ["boolean", "null"] },
                    "proven_formal": { "type": ["boolean", "null"] },
                    "changed": { "type": "boolean" },
                    "patch_applied": { "type": "boolean" },
                    "receipt_digest": { "type": ["string", "null"] },
                    "ir_sha256": { "type": ["string", "null"] },
                    "certify_summary": { "type": ["object", "null"] },
                    "firewall": { "type": ["object", "null"] },
                    "decompiled": { "type": ["string", "null"] },
                    "module": { "type": ["object", "null"] }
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
            name: "manifold_verify",
            cli_subcommand: "verify",
            title: "Formally Prove Equivalence or Verify Detached Receipts",
            description: "Prove full-domain bitvector equivalence (`QF_BV` / `QF_UFBV`) between two Program IR v2 modules via Z3/Bitwuzla/fuzz (with optional SMT-LIB2 emission and signed receipt output), OR verify a detached `.vcreceipt.json` against `.wasm` bytes and HMAC/Ed25519 keys.",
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
                    "link_table": { "type": "string", "description": "Optional `.vlst.json` symbol table for QF_UFBV host confirmation." },
                    "receipt_out": { "type": "string", "description": "Optional file path to write a detached signed `.vcreceipt.json`." },
                    "signing_key_file": { "type": "string", "description": "Optional Ed25519 private signing key file (32-byte hex/base64) for `DSSEv1` signing." },
                    "receipt_path": { "type": "string", "description": "Path to `.vcreceipt.json` when verifying an existing detached verification receipt." },
                    "wasm_path": { "type": "string", "description": "Optional `.wasm` artifact path to check SHA-256 digest against the receipt or safety certificate." },
                    "key_file": { "type": "string", "description": "Optional HMAC key or Ed25519 public-key file path for receipt/certificate verification." },
                    "public_key": { "type": "string", "description": "Optional Ed25519 public key (32-byte hex or base64) for verifying `DSSEv1` envelopes or certificates." },
                    "ir": { "type": "object", "description": "Inline Program IR v2 module JSON for `mode=certificate` issuance or `mode=verify_certificate` IR-digest binding." },
                    "ir_path": { "type": "string", "description": "Path to `.vcir` Program IR v2 JSON file for `mode=certificate` or `mode=verify_certificate`." },
                    "contracts": {
                        "type": "array",
                        "description": "Formal safety/equivalence contracts (`output_range`, `output_range_i64`, `non_negative`, `idempotent`, `functional_equivalence`) to prove with Z3/Bitwuzla and bind into a signed `DSSEv1` certificate bundle.",
                        "items": { "type": "object" }
                    },
                    "component_b64": { "type": "string", "description": "Optional base64 WebAssembly Component Model binary to bind into or verify against a safety certificate." },
                    "component_path": { "type": "string", "description": "Optional path to a `.component.wasm` binary to bind into or verify against a safety certificate." },
                    "slice_params": {
                        "type": "array",
                        "description": "Use the same Canonical ABI slice annotations as emit_component to reproduce the component bytes during safety certificate issuance or verification.",
                        "items": {
                            "type": "object",
                            "required": ["index", "wit_type"],
                            "properties": {
                                "index": { "type": "integer", "minimum": 0 },
                                "wit_type": { "type": "string" }
                            }
                        }
                    },
                    "cases": {
                        "type": "array",
                        "description": "Optional concrete `{args: [i32], expect: i32}` Wasmtime execution checks recorded inside `SafetyCertificate.execution`.",
                        "items": {
                            "type": "object",
                            "required": ["args", "expect"],
                            "properties": {
                                "args": { "type": "array", "items": { "type": "integer" } },
                                "expect": { "type": "integer" }
                            }
                        }
                    },
                    "fuel": { "type": "integer", "minimum": 1, "default": 50000 },
                    "cert_out": { "type": "string", "description": "Optional file path to write a signed `DSSEv1` Ed25519 `.vccert.json` safety certificate bundle." },
                    "signing_key": { "type": "string", "description": "Optional inline Ed25519 private signing key (32-byte hex/base64) for `DSSEv1` certificate signing." },
                    "cert_path": { "type": "string", "description": "Path to `.vccert.json` when verifying an existing signed safety certificate bundle." },
                    "cert_bundle": { "type": "object", "description": "Inline `DSSEv1` Ed25519 safety certificate bundle object to verify." },
                    "proof_only": { "type":"boolean", "default":false, "description":"Return contract verdicts without issuing a certificate. Incompatible with explicit signing options." },
                    "require_all_proven": { "type": "boolean", "default": true, "description": "When true, fail closed if any safety contract is unproven or non-formal." }
                }
            }),
            output_schema: json!({
                "type": "object",
                "required": ["ok", "mode"],
                "properties": {
                    "ok": { "type": "boolean" },
                    "logic": { "type": ["string", "null"] },
                    "mode": { "type": "string", "enum": ["equivalence", "smt2", "receipt", "certificate", "verify_certificate", "contract_check"] },
                    "signature_scheme": { "type": ["string", "null"] },
                    "equivalent": { "type": ["boolean", "null"] },
                    "proven_formal": { "type": ["boolean", "null"] },
                    "solver": { "type": ["string", "null"] },
                    "counterexample": { "type": ["object", "null"] },
                    "cases_checked": { "type": ["integer", "null"] },
                    "smt2": { "type": ["string", "null"] },
                    "receipt_digest": { "type": ["string", "null"] },
                    "schema_version": { "type": ["integer", "null"] },
                    "wasm_sha256": { "type": ["string", "null"] },
                    "artifact_sha256": { "type": ["string", "null"] },
                    "ir_sha256": { "type": ["string", "null"] },
                    "formal_equivalent": { "type": ["boolean", "null"] },
                    "hmac_sha256": { "type": ["string", "null"] },
                    "all_contracts_proven": { "type": ["boolean", "null"] },
                    "proof_scope": { "type": "string", "enum": ["input_ir"] },
                    "artifact_matches_lowering": { "type": ["boolean", "null"] },
                    "component_verified": { "type": "boolean" },
                    "contracts": { "type": ["array", "null"] },
                    "certificate": { "type": ["object", "null"] },
                    "cert_bundle": { "type": ["object", "null"] }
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
            title: "Decompile Program IR or Wasm to Human View",
            description: "Lazily lift `.wasm` (when `wasm_path` is provided) or validate Program IR v2 and render \
                          clean infix expressions, Rust, Python, or C99 source code for human review.",
            input_schema: json!({
                "type": "object",
                "additionalProperties": false,
                "properties": {
                    "ir": { "type": "object", "description": "Program IR v2 module JSON object (supply `ir`, `ir_path`, or `wasm_path`)." },
                    "ir_path": { "type": "string", "description": "Path to `.vcir` JSON file." },
                    "wasm_path": { "type": "string", "description": "Optional `.wasm` binary path to lift into Program IR v2 before decompiling." },
                    "export": { "type": "string", "description": "Exported function name when lifting from `wasm_path` (defaults to first export)." },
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
                "properties": {
                    "ir": { "type": "object", "description": "Inline Program IR v2 JSON object (supply `ir`, `ir_path`, `ir_tokens`, or `wasm_path`)." },
                    "ir_path": { "type": "string", "description": "Path to `.vcir` JSON file." },
                    "ir_tokens": { "type": "string", "description": "Compact token shorthand Program IR (e.g. \"arg0 arg1 add ret\")." },
                    "num_params": { "type": "integer", "minimum": 0, "maximum": 4, "description": "Optional i32 parameter count when using `ir_tokens` (inferred if omitted)." },
                    "wasm_path": { "type": "string", "description": "Path to compiled `.wasm` file." },
                    "export": { "type": "string", "description": "Override the declared IR export. Raw Wasm defaults to run." },
                    "args": { "type": "array", "items": { "type": "integer" }, "description": "i32 arguments matching function arity (supply `args` or `typed_args`)." },
                    "typed_args": {
                        "type": "array",
                        "description": "Typed scalar arguments (`i32`, `i64`, `f32`, `f64`) for non-i32 functions.",
                        "items": {
                            "type": "object",
                            "additionalProperties": false,
                            "required": ["type", "value"],
                            "properties": {
                                "type": { "type": "string", "enum": ["i32", "i64", "f32", "f64"] },
                                "value": { "type": "number" }
                            }
                        }
                    },
                    "fuel": { "type": "integer", "minimum": 1, "default": 50000 },
                    "wall_ms": { "type": "integer", "minimum": 1, "description": "Optional guest wall-clock timeout in ms." },
                    "expect": { "type": "integer", "description": "Optional expected i32 return value assertion." },
                    "link_builtin": { "type": "boolean", "default": false, "description": "Bind std.* host capabilities when running imported Wasm." },
                    "link_table": { "type": "string", "description": "Optional `.vlst.json` symbol table when running linked `.wasm`." },
                    "trace": { "type": "boolean", "default": false, "description": "Record exact intermediate i32 execution trace steps (`CompiledI32Ir::eval_trace`)." },
                    "predict_trace": {
                        "type": "array",
                        "description": "Optional predicted stack-top values (`null` skips step) to return only the compact `first_divergence` without dumping the full trace.",
                        "items": { "type": ["integer", "null"] }
                    },
                    "memory_hex": { "type": "string", "description": "Optional hex-encoded initial linear memory bytes for bounded memory modules." },
                    "read_memory_offset": {
                        "description": "Optional byte offset for linear memory readback (non-negative integer or \"result\" to read from the returned i32 pointer).",
                        "oneOf": [
                            { "type": "integer", "minimum": 0 },
                            { "type": "string", "const": "result" }
                        ]
                    },
                    "read_memory_len": { "type": "integer", "minimum": 1, "maximum": 65536, "description": "Optional byte count to capture in `memory_out_hex` when executing memory-enabled modules." },
                    "compact_memory": { "type": "boolean", "description": "When true in batch mode, omit per-case `memory_out_hex` when it matches `memory_hex` verbatim and set `memory_unchanged: true`." },
                    "expect_memory_hex": { "type": "string", "description": "Optional expected prefix of linear memory after execution (fails closed on mismatch)." },
                    "continue_on_error": { "type": "boolean", "description": "Keep batch results for every row on input or execution errors. Failed rows include error and trapped." },
                    "cases": {
                        "type": "array",
                        "minItems": 1,
                        "description": "Batch execution cases (compiles Wasm module once). Supply `cases` or top-level `args`/`typed_args`.",
                        "items": {
                            "type": "object",
                            "additionalProperties": false,
                            "properties": {
                                "args": { "type": "array", "items": { "type": "integer" } },
                                "typed_args": {
                                    "type": "array",
                                    "items": {
                                        "type": "object",
                                        "additionalProperties": false,
                                        "required": ["type", "value"],
                                        "properties": {
                                            "type": { "type": "string", "enum": ["i32", "i64", "f32", "f64"] },
                                            "value": { "type": "number" }
                                        }
                                    }
                                },
                                "expect_i32": { "type": "integer" }
                            }
                        }
                    }
                }
            }),
            output_schema: json!({
                "type": "object",
                "required": ["ok", "result_scalar", "wasm_bytes"],
                "properties": {
                    "ok": { "type": "boolean" },
                    "result_i32": { "type": ["integer", "null"] },
                    "result_scalar": { "type": ["object", "null"] },
                    "matched_expect": { "type": ["boolean", "null"] },
                    "wasm_bytes": { "type": "integer" },
                    "fuel_used": { "type": ["integer", "null"] },
                    "trace": { "type": ["array", "null"] },
                    "first_divergence": { "type": ["object", "null"] },
                    "memory_out_hex": { "type": ["string", "null"] },
                    "batch_results": { "type": ["array", "null"] },
                    "cases_passed": { "type": ["integer", "null"] },
                    "cases_total": { "type": ["integer", "null"] }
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
            title: "Latent Dynamic Linking Search, Index, Mine & Compose",
            description: "Discover, search semantically or behaviorally in R^256 latent space, index external \
                          `.wasm`/`.wit` libraries, mine subroutines, or compose a verified multi-function DAG (`action=compose`).",
            input_schema: json!({
                "type": "object",
                "additionalProperties": false,
                "required": ["action"],
                "properties": {
                    "action": {
                        "type": "string",
                        "enum": ["list_builtin", "search", "index", "mine", "compose", "plan_module", "emit_wit", "emit_component", "run_component", "emit_simd", "emit_gpu"],
                        "description": "`list_builtin` lists compact docs/sigs; `search` retrieves top-k symbols; `index` builds `.vlst.json`; `mine` extracts repeated subroutines; `compose` synthesizes, Z3-verifies, and links a multi-stage DAG into one `.wasm`; `plan_module` schedules a wavefront-parallel hierarchical multi-function `ModulePlan` into one verified `.wasm` (or Component Model binary); `emit_wit` generates a Component Model `.wit` interface from IR; `emit_component` emits a validated Component Model `.wasm` binary with `cabi_realloc`; `run_component` executes a validated Component Model binary inside Wasmtime's Canonical ABI sandbox; `emit_simd` auto-vectorizes canonical loops to Wasm SIMD (`v128`); `emit_gpu` emits Apple Metal or WebGPU (`WGSL`) compute shaders."
                    },
                    "query": { "type": "string", "description": "Natural-language intent query for `action=search`." },
                    "io": { "type": "string", "description": "Behavioral I/O spec (`48,18->6; 100,25->25`) for `action=search`." },
                    "table_path": { "type": "string", "description": "Optional `.vlst.json` path (defaults to built-in std.* packs when omitted in search)." },
                    "out_path": { "type": "string", "description": "Output `.vlst.json` path required for `action=index` (optional for `action=mine`)." },
                    "builtin": { "type": "boolean", "default": true, "description": "Include std.* built-in packs." },
                    "wasms": { "type": "array", "items": { "type": "string" }, "description": "External Wasm specs formatted `NAMESPACE=PATH.wasm` for `action=index`." },
                    "wits": { "type": "array", "items": { "type": "string" }, "description": "Paths to `.wit` files for `action=index`." },
                    "ir_paths": { "type": "array", "items": { "type": "string" }, "description": "Paths to `.vcir` files for `action=mine` (library subroutine mining)." },
                    "out_wasm_dir": { "type": "string", "description": "Optional directory to save mined `.wasm` files and `mined_library.vlst.json`." },
                    "min_freq": { "type": "integer", "minimum": 2, "default": 2, "description": "Minimum occurrence count for `action=mine`." },
                    "max_extracts": { "type": "integer", "minimum": 1, "maximum": 32, "default": 5, "description": "Maximum mined subroutines to extract." },
                    "dag": { "type": "object", "description": "Multi-stage `DagComposeSpec` JSON object for `action=compose`." },
                    "dag_path": { "type": "string", "description": "Path to JSON `DagComposeSpec` file for `action=compose`." },
                    "plan": { "type": "object", "description": "Hierarchical multi-function `ModulePlan` JSON object for `action=plan_module`." },
                    "plan_path": { "type": "string", "description": "Path to JSON `ModulePlan` file for `action=plan_module`." },
                    "ir": { "type": "object", "description": "Inline Program IR v2 JSON object for `action=emit_wit`." },
                    "ir_path": { "type": "string", "description": "Path to `.vcir` JSON file for `action=emit_wit`." },
                    "package": { "type": "string", "default": "vectorcompiler:kernel@0.4.0", "description": "WIT package header for `action=emit_wit`." },
                    "interface": { "type": "string", "default": "exports", "description": "WIT interface name for `action=emit_wit`." },
                    "slice_params": {
                        "type": "array",
                        "description": "Optional `(ptr, len)` parameter pair annotations for `action=emit_wit` (e.g. `[{\"index\": 0, \"wit_type\": \"list<u8>\"}]`).",
                        "items": {
                            "type": "object",
                            "additionalProperties": false,
                            "required": ["index", "wit_type"],
                            "properties": {
                                "index": { "type": "integer", "minimum": 0 },
                                "wit_type": { "type": "string" }
                            }
                        }
                    },
                    "solver": { "type": "string", "enum": ["auto", "z3", "bitwuzla", "fuzz"], "default": "auto" },
                    "output_vcir": { "type": "string", "description": "Optional file path to write composed multi-function `.vcir`." },
                    "output_wasm": { "type": "string", "description": "Optional file path to write composed `.wasm`." },
                    "output_component": { "type": "string", "description": "Optional file path to write validated WebAssembly Component Model `.wasm` for `action=emit_component` or `action=plan_module`." },
                    "verify_component": { "type": "boolean", "default": false, "description": "When true with `action=emit_component`, also compile the emitted Component Model binary through Wasmtime's Canonical ABI runtime." },
                    "verify_simd": { "type": "boolean", "default": true, "description": "When true with `action=emit_simd`, compile the emitted SIMD `v128` module through Wasmtime." },
                    "gpu_target": { "type": "string", "enum": ["metal", "wgsl"], "default": "metal", "description": "Target shading language for `action=emit_gpu`." },
                    "output_shader": { "type": "string", "description": "Optional file path to write emitted `.metal` or `.wgsl` shader source." },
                    "host_lang": { "type": "string", "enum": ["rust", "python", "typescript", "go"], "description": "Optional host glue language to emit alongside WIT/Component in `emit_wit` / `emit_component`." },
                    "component_path": { "type": "string", "description": "Path to a validated WebAssembly Component Model `.wasm` binary for `action=run_component`." },
                    "component_b64": { "type": "string", "description": "Base64-encoded WebAssembly Component Model binary for `action=run_component`." },
                    "export": { "type": "string", "description": "Exported component function name (kebab-case) for `action=run_component`." },
                    "component_args": {
                        "type": "array",
                        "description": "Typed Canonical ABI arguments (`{type, value}` with type in `s32|s64|f32|f64|list<u8>|list<s32>|list<s64>|list<f32>|string`).",
                        "items": {
                            "type": "object",
                            "required": ["type", "value"],
                            "properties": {
                                "type": { "type": "string" },
                                "value": {}
                            }
                        }
                    },
                    "expect_scalar": {
                        "type": "object",
                        "description": "Optional expected scalar `{type, value}` assertion for `action=run_component` (fails closed on mismatch).",
                        "required": ["type", "value"],
                        "properties": {
                            "type": { "type": "string" },
                            "value": { "type": "number" }
                        }
                    },
                    "receipt_out": { "type": "string", "description": "Optional file path to write a detached HMAC-SHA256 or Ed25519 DSSE `.vcreceipt.json` for `action=compose`." },
                    "signing_key_file": { "type": "string", "description": "Optional Ed25519 private signing key file (32-byte hex/base64) for `DSSEv1` compose receipt signing." },
                    "compact": { "type": "boolean", "default": false, "description": "When true, omit verbose `module` IR JSON in `action=compose` response (sets `module: null` and returns `ir_sha256`)." },
                    "fuel": { "type": "integer", "minimum": 1, "default": 50000 },
                    "top_k": { "type": "integer", "minimum": 1, "maximum": 50, "default": 5 },
                    "complementary": { "type": "boolean", "default": false, "description": "When true with `action=search` and `query`, select complementary symbols covering distinct query clauses." }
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
                    "symbols": { "type": ["array", "null"] },
                    "mined": { "type": ["array", "null"] },
                    "topo_order": { "type": ["array", "null"] },
                    "levels": { "type": ["array", "null"] },
                    "call_graph": { "type": ["object", "null"] },
                    "parallel_waves": { "type": ["integer", "null"] },
                    "total_instrs": { "type": ["integer", "null"] },
                    "function_reports": { "type": ["array", "null"] },
                    "stage_reports": { "type": ["array", "null"] },
                    "e2e_passed": { "type": ["integer", "null"] },
                    "e2e_total": { "type": ["integer", "null"] },
                    "all_stages_z3_proven": { "type": ["boolean", "null"] },
                    "wasm_bytes": { "type": ["integer", "null"] },
                    "receipt_digest": { "type": ["string", "null"] },
                    "ir_sha256": { "type": ["string", "null"] },
                    "wit": { "type": ["string", "null"] },
                    "host_binding": { "type": ["string", "null"] },
                    "result": { "type": ["object", "null"] },
                    "fuel_used": { "type": ["integer", "null"] },
                    "component_bytes": { "type": ["integer", "null"] },
                    "component_b64": { "type": ["string", "null"] },
                    "sha256": { "type": ["string", "null"] },
                    "cabi_realloc": { "type": ["boolean", "null"] },
                    "component_verified": { "type": ["boolean", "null"] },
                    "vectorized": { "type": ["boolean", "null"] },
                    "pattern": { "type": ["string", "null"] },
                    "lanes": { "type": ["integer", "null"] },
                    "simd_opcodes": { "type": ["array", "null"], "items": { "type": "string" } },
                    "wasm_b64": { "type": ["string", "null"] },
                    "gpu_target": { "type": ["string", "null"] },
                    "kernel_name": { "type": ["string", "null"] },
                    "elem_type": { "type": ["string", "null"] },
                    "workgroup_size": { "type": ["integer", "null"] },
                    "shader_source": { "type": ["string", "null"] },
                    "mlx_kernel_body": { "type": ["string", "null"] },
                    "input_names": { "type": ["array", "null"], "items": { "type": "string" } },
                    "output_names": { "type": ["array", "null"], "items": { "type": "string" } },
                    "module": { "type": ["object", "null"] }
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
            name: "manifold_mask",
            cli_subcommand: "mask",
            title: "Constrained Logit-Mask Oracle for Latent & LLM Decoding",
            description: "Query exact valid next-token grammar/stack/type/branch masks over `vc-ir` (`i32_core` \
                          with imports or `typed_wasm` with loops, `i64`, and linear memory) and optionally decode \
                          finished prefixes into validated Program IR v2.",
            input_schema: json!({
                "type": "object",
                "additionalProperties": false,
                "properties": {
                    "mode": {
                        "type": "string",
                        "enum": ["i32_core", "typed_wasm"],
                        "default": "i32_core",
                        "description": "`i32_core` uses DynamicStackMaskState; `typed_wasm` uses TypedStackMaskState (loops, i64, bounded memory)."
                    },
                    "num_params": { "type": "integer", "minimum": 0, "maximum": 4, "default": 2 },
                    "num_locals": { "type": "integer", "minimum": 0, "maximum": 4, "default": 0 },
                    "locals": { "type": "array", "maxItems": 4, "items": { "type": "string", "enum": ["i32", "i64", "f32"] } },
                    "param_types": {
                        "type": "array",
                        "items": { "type": "string", "enum": ["i32", "i64", "f32"] },
                        "description": "Optional explicit parameter types for `typed_wasm` mode."
                    },
                    "result_type": {
                        "type": "string",
                        "enum": ["i32", "i64", "f32"],
                        "default": "i32",
                        "description": "Result type for `typed_wasm` mode."
                    },
                    "allow_memory": { "type": "boolean", "default": false },
                    "allow_arena": { "type": "boolean", "default": false, "description": "Enable Macro-IR v3 deterministic bump-arena tokens (`arena_alloc`, `arena_mark`, `arena_reset`, `arena_remaining`, `store_*_idx`); implies linear memory." },
                    "i32_lits": { "type": "array", "maxItems": 8, "items": { "type": "integer" }, "description": "Optional Macro-IR v5 prompt-extracted i32 literal slots (max 8; signed i32 or unsigned u32 wrapping)." },
                    "i64_lits": { "type": "array", "maxItems": 4, "items": { "type": "integer" }, "description": "Optional Macro-IR v5 prompt-extracted i64 literal slots (max 4; signed i64 or unsigned u64 wrapping)." },
                    "memory_pages": { "type": "integer", "minimum": 1, "maximum": 16, "description": "Optional linear memory pages (64 KiB each) for `typed_wasm` mode." },
                    "max_body_tokens": { "type": "integer", "minimum": 4, "maximum": 128, "default": 16 },
                    "max_control_depth": { "type": "integer", "minimum": 0, "maximum": 6, "default": 2 },
                    "imports": {
                        "type": "array",
                        "description": "Optional host imports for extended vocabulary slots.",
                        "items": {
                            "type": "object",
                            "additionalProperties": false,
                            "required": ["module", "name", "params"],
                            "properties": {
                                "module": { "type": "string" },
                                "name": { "type": "string" },
                                "params": { "type": "integer", "minimum": 0, "maximum": 4 },
                                "result": { "type": "string", "enum": ["i32", "i64"], "default": "i32" }
                            }
                        }
                    },
                    "helpers": {
                        "type": "array",
                        "description": "Optional internal DAG helper signatures (`typed_wasm` mode) unlocking `call_local_<i>` tokens.",
                        "items": {
                            "type": "object",
                            "additionalProperties": false,
                            "required": ["params", "results"],
                            "properties": {
                                "params": { "type": "array", "items": { "type": "string", "enum": ["i32", "i64", "f32", "f64"] } },
                                "results": { "type": "array", "minItems": 1, "maxItems": 1, "items": { "type": "string", "enum": ["i32", "i64", "f32", "f64"] } }
                            }
                        }
                    },
                    "prefix_tokens": {
                        "type": "array",
                        "items": { "type": "integer", "minimum": 0 },
                        "default": []
                    },
                    "prefix_names": {
                        "type": "array",
                        "items": { "type": "string" },
                        "description": "Optional compact token names (alternative to numeric `prefix_tokens`), e.g. [\"local_get_0\", \"local_get_1\", \"i32_add\", \"return\"]."
                    },
                    "emit_json_schema": {
                        "type": "boolean",
                        "default": false,
                        "description": "When true, include a strict `response_format` JSON Schema restricting `tokens` to the active vocabulary."
                    },
                    "decode": { "type": "boolean", "default": true }
                }
            }),
            output_schema: json!({
                "type": "object",
                "required": ["ok", "mode", "vocab_size", "finished", "stack_depth", "valid_token_ids", "valid_token_names", "mask"],
                "properties": {
                    "ok": { "type": "boolean" },
                    "mode": { "type": "string" },
                    "vocab_size": { "type": "integer" },
                    "finished": { "type": "boolean" },
                    "stack_depth": { "type": "integer" },
                    "valid_token_ids": { "type": "array", "items": { "type": "integer" } },
                    "valid_token_names": { "type": "array", "items": { "type": "string" } },
                    "vocab_names": { "type": "array", "items": { "type": "string" } },
                    "mask": { "type": "array", "items": { "type": "boolean" } },
                    "json_schema": { "type": ["object", "null"] },
                    "module": { "type": ["object", "null"] }
                }
            }),
            annotations: ToolAnnotations {
                read_only_hint: true,
                destructive_hint: false,
                idempotent_hint: true,
                open_world_hint: false,
            },
        },
    ]
}
