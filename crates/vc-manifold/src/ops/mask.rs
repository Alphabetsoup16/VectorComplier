//! Constrained decoding oracle (`manifold_mask`) and persistent `mask-server` stdio loop.

use std::io::{self, BufRead, Write};

use serde::Deserialize;
use serde_json::{json, Value};
use vc_ir::tokens::{
    decode_dynamic_tokens, decode_tokens, DynamicStackMaskState, VOCAB_NAMES, VOCAB_SIZE,
};
use vc_ir::{FuncSig, ImportDecl, TypedStackMaskState, TypedValConfig, ValType, MAX_MEMORY_PAGES};

use super::common::ir_err;
use super::{OpError, OpOutcome};

#[derive(Deserialize)]
struct MaskImportInput {
    module: String,
    name: String,
    params: usize,
    #[serde(default = "default_i32_str")]
    result: String,
}

fn default_i32_str() -> String {
    "i32".to_string()
}

pub(crate) fn op_mask(args: &serde_json::Map<String, Value>) -> Result<OpOutcome, OpError> {
    let out = evaluate_mask_request(args)?;
    let vocab_size = out["vocab_size"].as_u64().unwrap_or(0);
    let stack_depth = out["stack_depth"].as_u64().unwrap_or(0);
    let finished = out["finished"].as_bool().unwrap_or(false);
    let valid_n = out["valid_token_ids"].as_array().map_or(0, Vec::len);
    Ok(OpOutcome {
        summary: format!(
            "mask mode={} vocab={} valid={} depth={} finished={}",
            out["mode"].as_str().unwrap_or("i32_core"),
            vocab_size,
            valid_n,
            stack_depth,
            finished
        ),
        structured: out,
    })
}

fn parse_mask_imports(args: &serde_json::Map<String, Value>) -> Result<Vec<ImportDecl>, OpError> {
    match args.get("imports") {
        Some(v) => {
            let parsed: Vec<MaskImportInput> = serde_json::from_value(v.clone()).map_err(|e| {
                OpError::new(
                    format!("invalid `imports`: {e}"),
                    "Pass imports as `[{\"module\":\"std.bits\",\"name\":\"popcnt\",\"params\":1}]`.",
                )
            })?;
            Ok(parsed
                .into_iter()
                .map(|i| ImportDecl {
                    module: i.module,
                    name: i.name,
                    sig: FuncSig {
                        params: vec![ValType::I32; i.params],
                        results: vec![if i.result == "i64" {
                            ValType::I64
                        } else {
                            ValType::I32
                        }],
                    },
                })
                .collect())
        }
        None => Ok(Vec::new()),
    }
}

fn parse_val_type_str(s: &str) -> Result<ValType, OpError> {
    match s {
        "i32" => Ok(ValType::I32),
        "i64" => Ok(ValType::I64),
        "f32" => Ok(ValType::F32),
        "f64" => Ok(ValType::F64),
        other => Err(OpError::new(
            format!("unsupported scalar type `{other}`"),
            "Use `i32`, `i64`, `f32`, or `f64`.",
        )),
    }
}

fn parse_mask_helpers(args: &serde_json::Map<String, Value>) -> Result<Vec<FuncSig>, OpError> {
    match args.get("helpers") {
        Some(v) => {
            let parsed: Vec<FuncSig> = serde_json::from_value(v.clone()).map_err(|e| {
                OpError::new(
                    format!("invalid `helpers`: {e}"),
                    "Pass helpers as `[{\"params\":[\"i32\",\"i32\"],\"results\":[\"i32\"]}]`.",
                )
            })?;
            for (idx, sig) in parsed.iter().enumerate() {
                if sig.results.len() != 1 {
                    return Err(OpError::new(
                        format!("helper[{idx}] must have exactly 1 scalar result"),
                        "Set `results` to a 1-element scalar array such as `[\"i32\"]`.",
                    ));
                }
            }
            Ok(parsed)
        }
        None => Ok(Vec::new()),
    }
}

fn compact_tokens_json_schema(enum_names: &[String], max_body: usize) -> Value {
    json!({
        "type": "json_schema",
        "json_schema": {
            "name": "vcir_compact_tokens",
            "strict": true,
            "schema": {
                "type": "object",
                "additionalProperties": false,
                "required": ["tokens"],
                "properties": {
                    "tokens": {
                        "type": "array",
                        "minItems": 2,
                        "maxItems": max_body,
                        "items": {
                            "type": "string",
                            "enum": enum_names
                        }
                    }
                }
            }
        }
    })
}

fn parse_i32_lits(args: &serde_json::Map<String, Value>) -> Result<Vec<i32>, OpError> {
    match args.get("i32_lits") {
        None | Some(Value::Null) => Ok(Vec::new()),
        Some(Value::Array(arr)) => arr
            .iter()
            .take(vc_ir::MAX_I32_LITS)
            .map(|v| {
                if let Some(u) = v.as_u64() {
                    if let Ok(u32_val) = u32::try_from(u) {
                        return Ok(u32_val as i32);
                    }
                    return Err(OpError::new(
                        format!("i32_lits entry `{u}` out of i32/u32 range"),
                        "Pass signed i32 or unsigned u32 integers in `i32_lits` (max 8).",
                    ));
                }
                if let Some(i) = v.as_i64() {
                    if let Ok(i32_val) = i32::try_from(i) {
                        return Ok(i32_val);
                    }
                    return Err(OpError::new(
                        format!("i32_lits entry `{i}` out of i32/u32 range"),
                        "Pass signed i32 or unsigned u32 integers in `i32_lits` (max 8).",
                    ));
                }
                Err(OpError::new(
                    "i32_lits entries must be integers",
                    "Pass an array of up to 8 integers in `i32_lits`.",
                ))
            })
            .collect(),
        Some(_) => Err(OpError::new(
            "`i32_lits` must be an array of integers",
            "Pass an array of up to 8 integers in `i32_lits`.",
        )),
    }
}

fn parse_i64_lits(args: &serde_json::Map<String, Value>) -> Result<Vec<i64>, OpError> {
    match args.get("i64_lits") {
        None | Some(Value::Null) => Ok(Vec::new()),
        Some(Value::Array(arr)) => arr
            .iter()
            .take(vc_ir::MAX_I64_LITS)
            .map(|v| {
                if let Some(i) = v.as_i64() {
                    return Ok(i);
                }
                if let Some(u) = v.as_u64() {
                    return Ok(u as i64);
                }
                Err(OpError::new(
                    "i64_lits entries must be integers",
                    "Pass an array of up to 4 integers in `i64_lits`.",
                ))
            })
            .collect(),
        Some(_) => Err(OpError::new(
            "`i64_lits` must be an array of integers",
            "Pass an array of up to 4 integers in `i64_lits`.",
        )),
    }
}

fn parse_mask_locals(
    obj: &serde_json::Map<String, Value>,
    fallback_count: usize,
) -> Result<Vec<ValType>, OpError> {
    match obj.get("locals").and_then(Value::as_array) {
        Some(arr) => arr
            .iter()
            .map(|v| parse_val_type_str(v.as_str().unwrap_or("")))
            .collect(),
        None => Ok(vec![ValType::I32; fallback_count]),
    }
}

pub(crate) fn evaluate_mask_request(
    args: &serde_json::Map<String, Value>,
) -> Result<Value, OpError> {
    let mode = args
        .get("mode")
        .and_then(Value::as_str)
        .unwrap_or("i32_core");
    let num_params = args.get("num_params").and_then(Value::as_u64).unwrap_or(2) as usize;
    let num_locals = args.get("num_locals").and_then(Value::as_u64).unwrap_or(0) as usize;
    let allow_memory = args
        .get("allow_memory")
        .and_then(Value::as_bool)
        .unwrap_or(false);
    let allow_arena = args
        .get("allow_arena")
        .and_then(Value::as_bool)
        .unwrap_or(false);
    let requested_pages = args
        .get("memory_pages")
        .and_then(Value::as_u64)
        .map(|p| (p as u32).clamp(1, MAX_MEMORY_PAGES));
    let memory_pages = if allow_arena || allow_memory || requested_pages.is_some() {
        Some(requested_pages.unwrap_or(1))
    } else {
        None
    };
    let max_body = args
        .get("max_body_tokens")
        .and_then(Value::as_u64)
        .unwrap_or(16) as usize;
    let max_ctrl = args
        .get("max_control_depth")
        .and_then(Value::as_u64)
        .unwrap_or(2) as usize;
    let want_decode = args.get("decode").and_then(Value::as_bool).unwrap_or(true);
    let emit_json_schema = args
        .get("emit_json_schema")
        .and_then(Value::as_bool)
        .unwrap_or(false);
    let mut prefix: Vec<usize> = args
        .get("prefix_tokens")
        .and_then(Value::as_array)
        .map(|arr| {
            arr.iter()
                .filter_map(|v| v.as_u64().map(|n| n as usize))
                .collect()
        })
        .unwrap_or_default();
    let prefix_names: Vec<String> = args
        .get("prefix_names")
        .and_then(Value::as_array)
        .map(|arr| {
            arr.iter()
                .filter_map(|v| v.as_str().map(ToString::to_string))
                .collect()
        })
        .unwrap_or_default();

    let imports_val = parse_mask_imports(args)?;
    let helpers_val = parse_mask_helpers(args)?;

    match mode {
        "i32_core" => {
            let mut st = DynamicStackMaskState::new(num_params, max_body, imports_val.clone())
                .map_err(|e| {
                    OpError::new(
                        format!("invalid mask config: {e}"),
                        "Check `num_params` (0..=4).",
                    )
                })?;
            let mut vocab_names: Vec<String> =
                VOCAB_NAMES.iter().map(|s| (*s).to_string()).collect();
            for imp in st.imports() {
                vocab_names.push(format!("call_import:{}::{}", imp.module, imp.name));
            }
            if !prefix_names.is_empty() {
                prefix.clear();
                for name in &prefix_names {
                    let id = if let Some(pos) = vocab_names.iter().position(|n| n == name) {
                        pos
                    } else if let Some(raw_idx) = name.strip_prefix("call_import_") {
                        let imp_idx: usize = raw_idx.parse().map_err(|_| {
                            OpError::new(
                                format!("invalid token name `{name}`"),
                                "Use names from `vocab_names`.",
                            )
                        })?;
                        VOCAB_SIZE + imp_idx
                    } else {
                        return Err(OpError::new(
                            format!("unknown i32_core token name `{name}`"),
                            "Use names from `vocab_names` (e.g. `local_get_0`, `i32_add`, `return`).",
                        ));
                    };
                    prefix.push(id);
                }
            }
            for &id in &prefix {
                st.step(id).map_err(|e| {
                    OpError::new(
                        format!("invalid token id {id} in prefix: {e}"),
                        "Query step-by-step mask and pick only from `valid_token_ids`.",
                    )
                })?;
            }
            let mask = st.valid_mask();
            let mut valid_ids = Vec::new();
            let mut valid_names = Vec::new();
            for (idx, ok) in mask.iter().copied().enumerate() {
                if ok {
                    valid_ids.push(idx);
                    valid_names.push(vocab_names[idx].clone());
                }
            }
            let schema_obj = emit_json_schema.then(|| {
                let mut enum_names: Vec<String> = Vec::new();
                for (idx, name) in vocab_names.iter().enumerate() {
                    if idx == 0 || idx == 1 {
                        continue;
                    }
                    if (3..=6).contains(&idx) && (idx - 3) >= num_params {
                        continue;
                    }
                    enum_names.push(name.clone());
                }
                compact_tokens_json_schema(&enum_names, max_body)
            });
            let finished = st.is_finished();
            let mod_val = if finished && want_decode {
                if imports_val.is_empty() {
                    let m = decode_tokens(&prefix, num_params, "run").map_err(ir_err)?;
                    Some(serde_json::to_value(m).map_err(ir_err)?)
                } else {
                    let m = decode_dynamic_tokens(&prefix, num_params, imports_val, "run")
                        .map_err(ir_err)?;
                    Some(serde_json::to_value(m).map_err(ir_err)?)
                }
            } else {
                None
            };
            Ok(json!({
                "ok": true,
                "mode": "i32_core",
                "vocab_size": st.vocab_size(),
                "vocab_names": vocab_names,
                "finished": finished,
                "stack_depth": st.stack_depth(),
                "valid_token_ids": valid_ids,
                "valid_token_names": valid_names,
                "mask": mask,
                "json_schema": schema_obj,
                "module": mod_val,
            }))
        }
        "typed_wasm" => {
            let params = match args.get("param_types").and_then(Value::as_array) {
                Some(arr) => arr
                    .iter()
                    .map(|v| parse_val_type_str(v.as_str().unwrap_or("")))
                    .collect::<Result<Vec<_>, _>>()?,
                None => vec![ValType::I32; num_params],
            };
            let result = match args.get("result_type").and_then(Value::as_str) {
                Some(r) => parse_val_type_str(r)?,
                None => ValType::I32,
            };
            let has_i64 = params.contains(&ValType::I64)
                || result == ValType::I64
                || imports_val
                    .iter()
                    .any(|i| i.sig.results.contains(&ValType::I64));
            let has_f32 = params.contains(&ValType::F32) || result == ValType::F32;

            let cfg = TypedValConfig {
                params,
                result,
                locals: parse_mask_locals(args, num_locals)?,
                memory_pages,
                imports: imports_val,
                helpers: helpers_val,
                max_tokens: max_body,
                max_control_depth: max_ctrl,
                allow_arena,
                i32_lits: parse_i32_lits(args)?,
                i64_lits: parse_i64_lits(args)?,
            };
            let mut st = TypedStackMaskState::new(cfg).map_err(|e| {
                OpError::new(
                    format!("invalid typed_wasm mask config: {e}"),
                    "Check `num_params` (0..=4) and `num_locals` (0..=4).",
                )
            })?;
            let vocab_names: Vec<String> = st.vocab().iter().map(vc_ir::TypedToken::name).collect();
            if !prefix_names.is_empty() {
                prefix.clear();
                for name in &prefix_names {
                    let id = vocab_names.iter().position(|n| n == name).ok_or_else(|| {
                        OpError::new(
                            format!("unknown typed_wasm token name `{name}`"),
                            "Use names from `vocab_names` (e.g. `local_get_0`, `i64_add`, `loop_void`, `return`).",
                        )
                    })?;
                    prefix.push(id);
                }
            }
            for &id in &prefix {
                st.step(id).map_err(|e| {
                    OpError::new(
                        format!("invalid typed_wasm token id {id} in prefix: {e}"),
                        "Pick only from `valid_token_ids`.",
                    )
                })?;
            }
            let mask = st.valid_mask();
            let mut valid_ids = Vec::new();
            let mut valid_names = Vec::new();
            for (idx, ok) in mask.iter().copied().enumerate() {
                if ok {
                    valid_ids.push(idx);
                    valid_names.push(vocab_names[idx].clone());
                }
            }
            let schema_obj = emit_json_schema.then(|| {
                let enum_names: Vec<String> = vocab_names
                    .iter()
                    .filter(|n| {
                        let s = n.as_str();
                        if !has_i64
                            && (s.starts_with("i64_")
                                || s == "block_i64"
                                || s == "if_i64"
                                || s == "i32_wrap_i64")
                        {
                            return false;
                        }
                        if !has_f32
                            && (s.starts_with("f32_")
                                || s == "block_f32"
                                || s == "if_f32"
                                || s == "i32_trunc_f32_s")
                        {
                            return false;
                        }
                        if max_ctrl == 0
                            && (s.starts_with("block_")
                                || s.starts_with("if_")
                                || s == "loop_void"
                                || s == "else"
                                || s == "end"
                                || s.starts_with("br_if_"))
                        {
                            return false;
                        }
                        true
                    })
                    .cloned()
                    .collect();
                compact_tokens_json_schema(&enum_names, max_body)
            });
            let finished = st.is_finished();
            let vocab_size = st.vocab_size();
            let stack_depth = st.stack().len();
            let mod_val = if finished && want_decode {
                let m = st.into_module("run").map_err(ir_err)?;
                Some(serde_json::to_value(m).map_err(ir_err)?)
            } else {
                None
            };
            Ok(json!({
                "ok": true,
                "mode": "typed_wasm",
                "vocab_size": vocab_size,
                "vocab_names": vocab_names,
                "finished": finished,
                "stack_depth": stack_depth,
                "valid_token_ids": valid_ids,
                "valid_token_names": valid_names,
                "mask": mask,
                "json_schema": schema_obj,
                "module": mod_val,
            }))
        }
        other => Err(OpError::new(
            format!("unknown mask mode `{other}`"),
            "Use `mode`: `i32_core` or `typed_wasm`.",
        )),
    }
}

/// Persistent newline-delimited JSON constrained decoding oracle server (`manifold mask-server`).
///
/// Keeps a zero-overhead `vc-ir` mask state oracle open over stdio so Python/MLX LLMs can query
/// exact valid next-token bitmasks across rollouts without spawning processes per token.
pub fn run_mask_server_stdio() -> anyhow::Result<()> {
    let stdin = io::stdin();
    let stdout = io::stdout();
    let mut out = io::BufWriter::new(stdout.lock());
    for line_res in stdin.lock().lines() {
        let line = line_res?;
        let trimmed = line.trim();
        if trimmed.is_empty() {
            continue;
        }
        let resp = match serde_json::from_str::<Value>(trimmed) {
            Ok(Value::Object(mut obj)) => {
                let op = obj
                    .remove("op")
                    .and_then(|v| v.as_str().map(str::to_string))
                    .unwrap_or_else(|| "mask".to_string());
                match op.as_str() {
                    "vocab" => {
                        let mode = obj
                            .get("mode")
                            .and_then(Value::as_str)
                            .unwrap_or("i32_core")
                            .to_string();
                        let imports_val = match parse_mask_imports(&obj) {
                            Ok(v) => v,
                            Err(e) => {
                                let err_resp = json!({ "ok": false, "error": e.format_agent() });
                                writeln!(out, "{err_resp}")?;
                                out.flush()?;
                                continue;
                            }
                        };
                        let helpers_val = match parse_mask_helpers(&obj) {
                            Ok(v) => v,
                            Err(e) => {
                                let err_resp = json!({ "ok": false, "error": e.format_agent() });
                                writeln!(out, "{err_resp}")?;
                                out.flush()?;
                                continue;
                            }
                        };
                        match evaluate_mask_request(&obj) {
                            Ok(res) => {
                                let names: Vec<String> = if mode == "typed_wasm" {
                                    let allow_arena_v = obj
                                        .get("allow_arena")
                                        .and_then(Value::as_bool)
                                        .unwrap_or(false);
                                    let req_pages_v = obj
                                        .get("memory_pages")
                                        .and_then(Value::as_u64)
                                        .map(|p| (p as u32).clamp(1, MAX_MEMORY_PAGES));
                                    let allow_mem_v = obj
                                        .get("allow_memory")
                                        .and_then(Value::as_bool)
                                        .unwrap_or(false);
                                    let mem_pages_v =
                                        if allow_arena_v || allow_mem_v || req_pages_v.is_some() {
                                            Some(req_pages_v.unwrap_or(1))
                                        } else {
                                            None
                                        };
                                    let cfg = TypedValConfig {
                                        params: vec![
                                            ValType::I32;
                                            obj.get("num_params")
                                                .and_then(Value::as_u64)
                                                .unwrap_or(2)
                                                as usize
                                        ],
                                        result: ValType::I32,
                                        locals: parse_mask_locals(
                                            &obj,
                                            obj.get("num_locals")
                                                .and_then(Value::as_u64)
                                                .unwrap_or(0)
                                                as usize,
                                        )
                                        .unwrap_or_default(),
                                        memory_pages: mem_pages_v,
                                        imports: imports_val,
                                        helpers: helpers_val,
                                        max_tokens: obj
                                            .get("max_body_tokens")
                                            .and_then(Value::as_u64)
                                            .unwrap_or(16)
                                            as usize,
                                        max_control_depth: obj
                                            .get("max_control_depth")
                                            .and_then(Value::as_u64)
                                            .unwrap_or(2)
                                            as usize,
                                        allow_arena: allow_arena_v,
                                        i32_lits: parse_i32_lits(&obj).unwrap_or_default(),
                                        i64_lits: parse_i64_lits(&obj).unwrap_or_default(),
                                    };
                                    TypedStackMaskState::new(cfg)
                                        .map(|s| {
                                            s.vocab().iter().map(vc_ir::TypedToken::name).collect()
                                        })
                                        .unwrap_or_default()
                                } else {
                                    let mut names: Vec<String> =
                                        VOCAB_NAMES.iter().map(|s| (*s).to_string()).collect();
                                    for imp in &imports_val {
                                        names.push(format!(
                                            "call_import:{}::{}",
                                            imp.module, imp.name
                                        ));
                                    }
                                    names
                                };
                                json!({
                                    "ok": true,
                                    "mode": res["mode"],
                                    "vocab_size": res["vocab_size"],
                                    "vocab": names,
                                })
                            }
                            Err(e) => json!({ "ok": false, "error": e.format_agent() }),
                        }
                    }
                    "mask" => match evaluate_mask_request(&obj) {
                        Ok(res) => res,
                        Err(e) => json!({ "ok": false, "error": e.format_agent() }),
                    },
                    other => json!({
                        "ok": false,
                        "error": format!("unknown mask-server op `{other}`; expected `vocab` or `mask`")
                    }),
                }
            }
            Ok(_) => json!({ "ok": false, "error": "request must be a JSON object" }),
            Err(e) => json!({ "ok": false, "error": format!("invalid JSON: {e}") }),
        };
        writeln!(out, "{resp}")?;
        out.flush()?;
    }
    Ok(())
}
