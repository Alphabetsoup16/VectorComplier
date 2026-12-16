//! MCP Resources & Prompts exposed by `manifold` (read-only domain knowledge & reusable workflows).

use anyhow::{bail, Result};
use serde::Serialize;
use serde_json::{json, Value};
use vc_ir::all_explain_entries;
use vc_verify::HostRegistry;

const PROGRAM_IR_V2_SCHEMA: &str = include_str!("../../../schemas/program_ir_v2.schema.json");

#[derive(Clone, Debug, Serialize)]
#[serde(rename_all = "camelCase")]
pub struct ResourceDef {
    pub uri: &'static str,
    pub name: &'static str,
    pub title: &'static str,
    pub description: &'static str,
    pub mime_type: &'static str,
}

#[derive(Clone, Debug, Serialize)]
pub struct PromptArgDef {
    pub name: &'static str,
    pub description: &'static str,
    pub required: bool,
}

#[derive(Clone, Debug, Serialize)]
pub struct PromptDef {
    pub name: &'static str,
    pub title: &'static str,
    pub description: &'static str,
    pub arguments: Vec<PromptArgDef>,
}

pub fn list_resources() -> Vec<ResourceDef> {
    vec![
        ResourceDef {
            uri: "manifold://capabilities/builtin",
            name: "builtin_capabilities",
            title: "Built-in Latent Dynamic Linking Capabilities",
            description: "Compact catalog of all deterministic O(1) std.* host capabilities available via link_builtin=true.",
            mime_type: "application/json",
        },
        ResourceDef {
            uri: "manifold://ir/schema",
            name: "program_ir_v2_schema",
            title: "Program IR v2 JSON Schema",
            description: "Authoritative JSON Schema 2020-12 contract for vc_ir::Module including imports and call_import.",
            mime_type: "application/schema+json",
        },
        ResourceDef {
            uri: "manifold://diagnostics/catalog",
            name: "vcir_diagnostics_catalog",
            title: "VCIR_* Validation Diagnostics Catalog",
            description: "Machine-stable diagnostic codes (VCIR_VER001..VCIR_IMP004) with deterministic repair hints.",
            mime_type: "application/json",
        },
    ]
}

pub fn read_resource(uri: &str) -> Result<(String, &'static str)> {
    match uri {
        "manifold://capabilities/builtin" => {
            let reg = HostRegistry::builtin_std();
            let items: Vec<Value> = reg
                .list_meta()
                .into_iter()
                .map(|m| {
                    json!({
                        "module": m.module,
                        "name": m.name,
                        "params": m.params,
                        "result": m.result,
                        "doc": m.doc,
                    })
                })
                .collect();
            Ok((serde_json::to_string_pretty(&items)?, "application/json"))
        }
        "manifold://ir/schema" => Ok((PROGRAM_IR_V2_SCHEMA.to_string(), "application/schema+json")),
        "manifold://diagnostics/catalog" => {
            let entries = all_explain_entries();
            Ok((serde_json::to_string_pretty(&entries)?, "application/json"))
        }
        other => bail!("unknown manifold resource URI `{other}`"),
    }
}

pub fn list_prompts() -> Vec<PromptDef> {
    vec![
        PromptDef {
            name: "synthesize_verified_kernel",
            title: "Synthesize & Verify Wasm Kernel",
            description: "Guide the agent through synthesizing a Wasm kernel with optional Latent Dynamic Linking, proving equivalence via Z3, and returning human-readable code.",
            arguments: vec![
                PromptArgDef {
                    name: "goal",
                    description: "Short plain-English description of what the kernel should compute.",
                    required: true,
                },
                PromptArgDef {
                    name: "io_examples",
                    description: "Semicolon-separated I/O examples, e.g. \"10,12->2; 15,0->4; 42,42->0\".",
                    required: true,
                },
                PromptArgDef {
                    name: "lang",
                    description: "Target decompile view (expr | rust | python | c; defaults to rust).",
                    required: false,
                },
            ],
        },
        PromptDef {
            name: "superoptimize_and_prove",
            title: "Superoptimize & Prove IR Equivalence",
            description: "Shrink a Program IR v2 module via egg e-graphs and formally prove full-domain equivalence against the original via Z3.",
            arguments: vec![PromptArgDef {
                name: "ir_json",
                description: "Program IR v2 JSON string or file path to optimize and prove.",
                required: true,
            }],
        },
    ]
}

pub fn get_prompt(name: &str, args: Option<&serde_json::Map<String, Value>>) -> Result<Value> {
    let get_str = |k: &str| -> String {
        args.and_then(|m| m.get(k))
            .and_then(Value::as_str)
            .unwrap_or("")
            .to_string()
    };
    match name {
        "synthesize_verified_kernel" => {
            let goal = get_str("goal");
            let io_ex = get_str("io_examples");
            let lang = {
                let s = get_str("lang");
                if s.is_empty() {
                    "rust".to_string()
                } else {
                    s
                }
            };
            let text = format!(
                "Task: Synthesize a verified WebAssembly kernel for `{goal}`.\n\
                 1. First call `manifold_link` (action=`search`, query=`{goal}` or io=`{io_ex}`) if specialized math/bits/hash/signal primitives may help.\n\
                 2. Call `manifold_synth` with `io=\"{io_ex}\"`, `decompile=\"{lang}\"`, and `link_builtin=true` if host capabilities apply.\n\
                 3. Inspect `structuredContent.module` and verify edge inputs with `manifold_run` or formal proof via `manifold_prove_equiv`."
            );
            Ok(json!({
                "description": "Guided verified kernel synthesis via Manifold",
                "messages": [{
                    "role": "user",
                    "content": { "type": "text", "text": text }
                }]
            }))
        }
        "superoptimize_and_prove" => {
            let ir_json = get_str("ir_json");
            let text = format!(
                "Optimize and formally prove equivalence for:\n{ir_json}\n\
                 1. Call `manifold_optimize` with the IR (`decompile=\"rust\"`).\n\
                 2. Call `manifold_prove_equiv` comparing the original IR (`spec_ir`) against the optimized IR (`cand_ir`) with `solver=\"auto\"`."
            );
            Ok(json!({
                "description": "E-graph superoptimization + formal SMT equivalence proof",
                "messages": [{
                    "role": "user",
                    "content": { "type": "text", "text": text }
                }]
            }))
        }
        other => bail!("unknown manifold prompt `{other}`"),
    }
}
