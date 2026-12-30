//! Spec-compliant zero-dependency MCP stdio JSON-RPC 2.0 transport (`manifold mcp`).

use std::io::{self, BufRead, BufWriter, Write};

use serde::Deserialize;
use serde_json::{json, Value};

use crate::cli::Profile;
use crate::models;
use crate::ops::{ManifoldConfig, ManifoldEngine, OpError};
use crate::resources::{get_prompt, list_prompts, list_resources, read_resource};

pub const SUPPORTED_PROTOCOLS: [&str; 3] = ["2025-06-18", "2025-03-26", "2024-11-05"];

const SERVER_INSTRUCTIONS: &str = "\
Manifold is VectorCompiler's verified latent synthesis, egg e-graph superoptimization, Z3 SMT prover, \
constrained logit-masking oracle, and capability-gated Wasmtime execution server.\n\
- Use `manifold_synth` to synthesize guaranteed-valid Wasm from I/O examples (set `link_builtin: true` \
for math/bits/hash/signal primitives like popcnt, gcd, isqrt, crc32, or Hamming distance, or pass `init_z`/`sigma` for continuous latent refinement).\n\
- Use `manifold_link` to discover semantic/behavioral symbols (`search`), mine repeated verified subroutines (`mine`), or compose verified DAGs (`compose`).\n\
- Use `manifold_superopt` to lift `.wasm` or IR, shrink via egg e-graphs, and prove Z3 equivalence (pass `prove: false` for fast canonicalization).\n\
- Use `manifold_verify` to prove equivalence between two Program IR modules or verify a detached `.vcreceipt.json`.\n\
- Use `manifold_mask` (or `manifold mask-server`) for valid-by-construction next-token logit masks (`i32_core` and `typed_wasm`).\n\
- Use `manifold_decompile` on demand for human-readable Rust/Python/C/expr views from IR or `.wasm`.";

#[derive(Debug, Deserialize)]
struct JsonRpcReq {
    jsonrpc: Option<String>,
    #[serde(default)]
    id: Option<Value>,
    method: Option<String>,
    #[serde(default)]
    params: Option<Value>,
}

pub struct McpServer {
    engine: ManifoldEngine,
    catalog: Vec<crate::schema::ToolDef>,
    attached: bool,
    instructions: &'static str,
}

impl McpServer {
    pub fn new(cfg: ManifoldConfig) -> Self {
        Self::with_tools(cfg, Profile::default())
    }

    fn with_tools(cfg: ManifoldConfig, profile: Profile) -> Self {
        Self {
            engine: ManifoldEngine::new(cfg),
            catalog: models::catalog(profile),
            attached: profile.attached,
            instructions: if profile.exec_14b {
                "Use manifold_execute_array for typed array predictions. Use manifold_solve for known scalar operations when offered. Respect abstention and failed checks."
            } else if profile.compact {
                "Use manifold_solve first for known integer operations. Only use manifold_execute if offered and prediction is needed."
            } else if profile.bits_only {
                "Use manifold_bits for a single bounded postfix program."
            } else {
                SERVER_INSTRUCTIONS
            },
        }
    }

    /// Process one trimmed JSON-RPC line. Returns `None` for notifications (no response permitted).
    pub fn handle_line(&self, raw_line: &str) -> Option<String> {
        let trimmed = raw_line.trim();
        if trimmed.is_empty() {
            return None;
        }
        let req: JsonRpcReq = match serde_json::from_str(trimmed) {
            Ok(r) => r,
            Err(e) => {
                return Some(
                    jsonrpc_err(&Value::Null, -32700, format!("parse error: {e}")).to_string(),
                );
            }
        };

        let is_notification = req.id.is_none();
        let id = req.id.clone().unwrap_or(Value::Null);

        if req.jsonrpc.as_deref() != Some("2.0") {
            return (!is_notification).then(|| {
                jsonrpc_err(&id, -32600, "invalid request: jsonrpc must be \"2.0\"").to_string()
            });
        }

        let Some(method) = req.method.as_deref() else {
            return (!is_notification)
                .then(|| jsonrpc_err(&id, -32600, "invalid request: missing method").to_string());
        };

        if method.starts_with("notifications/") || is_notification {
            return None;
        }

        let resp = self.dispatch_request(&id, method, req.params.as_ref());
        Some(resp.to_string())
    }

    fn dispatch_request(&self, id: &Value, method: &str, params: Option<&Value>) -> Value {
        match method {
            "initialize" => {
                let requested = params
                    .and_then(|p| p.get("protocolVersion"))
                    .and_then(Value::as_str)
                    .unwrap_or(SUPPORTED_PROTOCOLS[0]);
                let protocol = if SUPPORTED_PROTOCOLS.contains(&requested) {
                    requested
                } else {
                    SUPPORTED_PROTOCOLS[0]
                };
                jsonrpc_ok(
                    id,
                    &json!({
                        "protocolVersion": protocol,
                        "capabilities": {
                            "tools": { "listChanged": false },
                            "resources": { "subscribe": false, "listChanged": false },
                            "prompts": { "listChanged": false },
                            "experimental": { "vectorcompiler/run_case_errors": {} }
                        },
                        "serverInfo": {
                            "name": "manifold",
                            "title": "Manifold — VectorCompiler Verified Compute & Latent Linker",
                            "version": env!("CARGO_PKG_VERSION"),
                            "provenance": self.engine.runtime_provenance()
                        },
                        "instructions": self.instructions
                    }),
                )
            }
            "ping" => jsonrpc_ok(id, &json!({})),
            "tools/list" => {
                let tools: Vec<Value> = self
                    .catalog
                    .iter()
                    .map(|t| {
                        json!({
                            "name": t.name,
                            "title": t.title,
                            "description": t.description,
                            "inputSchema": t.input_schema,
                            "outputSchema": t.output_schema,
                            "annotations": t.annotations,
                        })
                    })
                    .collect();
                jsonrpc_ok(id, &json!({ "tools": tools }))
            }
            "tools/call" => self.handle_tool_call(id, params),
            "resources/list" => jsonrpc_ok(id, &json!({ "resources": list_resources() })),
            "resources/read" => {
                let Some(uri) = params.and_then(|p| p.get("uri")).and_then(Value::as_str) else {
                    return jsonrpc_err(id, -32602, "resources/read requires params.uri");
                };
                match read_resource(uri) {
                    Ok((text, mime)) => jsonrpc_ok(
                        id,
                        &json!({
                            "contents": [{
                                "uri": uri,
                                "mimeType": mime,
                                "text": text,
                            }]
                        }),
                    ),
                    Err(e) => jsonrpc_err(id, -32602, e.to_string()),
                }
            }
            "prompts/list" => jsonrpc_ok(id, &json!({ "prompts": list_prompts() })),
            "prompts/get" => {
                let Some(name) = params.and_then(|p| p.get("name")).and_then(Value::as_str) else {
                    return jsonrpc_err(id, -32602, "prompts/get requires params.name");
                };
                let args = params
                    .and_then(|p| p.get("arguments"))
                    .and_then(Value::as_object);
                match get_prompt(name, args) {
                    Ok(res) => jsonrpc_ok(id, &res),
                    Err(e) => jsonrpc_err(id, -32602, e.to_string()),
                }
            }
            other => jsonrpc_err(id, -32601, format!("method `{other}` not found")),
        }
    }

    fn handle_tool_call(&self, id: &Value, params: Option<&Value>) -> Value {
        let Some(pobj) = params.and_then(Value::as_object) else {
            return jsonrpc_err(id, -32602, "tools/call requires JSON object params");
        };
        let Some(tool_name) = pobj.get("name").and_then(Value::as_str) else {
            return jsonrpc_err(id, -32602, "tools/call requires params.name");
        };
        let catalog = &self.catalog;
        let Some(def) = catalog.iter().find(|t| t.name == tool_name) else {
            return jsonrpc_err(
                id,
                -32602,
                format!(
                    "unknown tool `{tool_name}`; available: {}",
                    catalog
                        .iter()
                        .map(|t| t.name)
                        .collect::<Vec<_>>()
                        .join(", ")
                ),
            );
        };
        let mut raw_args = pobj.get("arguments").cloned().unwrap_or_else(|| json!({}));
        if let Err(err) = validate_strict_keys(&raw_args, &def.input_schema) {
            return jsonrpc_ok(
                id,
                &json!({
                    "content": [{ "type": "text", "text": err.format_agent() }],
                    "_meta":{"vectorcompiler/error":err.diagnostic()},
                    "isError": true
                }),
            );
        }

        // The host supplies data on this call only. Never retain it in server state.
        if let Some(input) = pobj
            .get("_meta")
            .and_then(|m| m.get("vectorcompiler/input"))
        {
            if tool_name != "manifold_solve"
                || !raw_args.is_object()
                || raw_args.get("input").is_some()
            {
                return jsonrpc_err(
                    id,
                    -32602,
                    "Attach input only to manifold_solve without inline input",
                );
            }
            if !input.as_array().is_some_and(|rows| {
                (1..=64).contains(&rows.len())
                    && rows
                        .iter()
                        .all(|r| r.as_array().is_some_and(|a| (1..=4).contains(&a.len())))
            }) {
                return jsonrpc_err(id, -32602, "Attach 1–64 rows of 1–4 integers each");
            }
            raw_args["input"] = input.clone();
        } else if self.attached && tool_name == "manifold_solve" {
            return jsonrpc_err(
                id,
                -32602,
                "Host must supply params._meta[vectorcompiler/input] for this call",
            );
        }

        let mut result = match self.engine.execute(tool_name, raw_args) {
            Ok(outcome) => json!({
                "content": [{ "type": "text", "text": outcome.summary }],
                "structuredContent": outcome.structured,
                "isError": false
            }),
            Err(err) => json!({
                "content": [{ "type": "text", "text": err.format_agent() }],
                "_meta":{"vectorcompiler/error":err.diagnostic()},
                "isError": true
            }),
        };
        if tool_name == "manifold_synth" {
            // The decoder may have loaded after the initialization handshake.
            result["_meta"]["vectorcompiler/provenance"] = self.engine.runtime_provenance();
        }
        jsonrpc_ok(id, &result)
    }
}

fn validate_strict_keys(args: &Value, input_schema: &Value) -> Result<(), OpError> {
    let obj = args.as_object().ok_or_else(|| {
        OpError::new(
            "tool arguments must be a JSON object",
            "Pass a JSON object matching the tool inputSchema.",
        )
    })?;
    let allowed: Vec<&str> = input_schema
        .get("properties")
        .and_then(Value::as_object)
        .map(|m| m.keys().map(String::as_str).collect())
        .unwrap_or_default();

    for key in obj.keys() {
        if !allowed.contains(&key.as_str()) {
            return Err(OpError::new(
                format!("unexpected parameter `{key}`"),
                format!("Allowed parameters: {}.", allowed.join(", ")),
            ));
        }
    }
    if let Some(reqs) = input_schema.get("required").and_then(Value::as_array) {
        for r in reqs.iter().filter_map(Value::as_str) {
            if !obj.contains_key(r) {
                return Err(OpError::new(
                    format!("missing required parameter `{r}`"),
                    format!("Provide `{r}`. Allowed parameters: {}.", allowed.join(", ")),
                ));
            }
        }
    }
    Ok(())
}

fn jsonrpc_ok(id: &Value, result: &Value) -> Value {
    json!({
        "jsonrpc": "2.0",
        "id": id,
        "result": result,
    })
}

fn jsonrpc_err(id: &Value, code: i64, message: impl Into<String>) -> Value {
    json!({
        "jsonrpc": "2.0",
        "id": id,
        "error": {
            "code": code,
            "message": message.into(),
        }
    })
}

/// Run the line-delimited JSON-RPC 2.0 MCP server on `stdin`/`stdout` until EOF.
pub fn run_mcp_stdio(cfg: ManifoldConfig) -> anyhow::Result<()> {
    serve(cfg, Profile::default())
}

pub(crate) fn serve(cfg: ManifoldConfig, profile: Profile) -> anyhow::Result<()> {
    let server = McpServer::with_tools(cfg, profile);
    let stdin = io::stdin();
    let stdout = io::stdout();
    let mut out = BufWriter::new(stdout.lock());
    for line in stdin.lock().lines() {
        let line = line?;
        if let Some(resp) = server.handle_line(&line) {
            writeln!(out, "{resp}")?;
            out.flush()?;
        }
    }
    Ok(())
}
