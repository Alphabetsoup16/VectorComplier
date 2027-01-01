//! Opt-in standalone PyO3 `abi3-py310` bindings for VectorCompiler hot paths.
//!
//! Exposes direct in-process access to:
//! - `mask_step`: typed Wasm stack-automaton step & valid-token mask (`vc-ir`)
//! - `mask_step_batch`: GIL-released parallel batch masking & optional IR decoding
//! - `compile_wasm`: IR JSON validation + Wasm lowering (`vc-ir`, `vc-lower-wasm`)
//! - `execute_wasm`: sandboxed Wasmtime execution with fuel & wall-clock limits (`vc-verify`)
//! - `CompiledI32`: reuse compiled code across batches with isolated invocations
//! - `CompiledWindow`: reusable isolated Wasmtime worker pool with input-immutability check
//! - `eval_cases_batch`: GIL-released parallel compile-once multi-case verification
//! - `generate_ed25519_keypair`, `sign_dsse_ed25519`, `verify_dsse_ed25519`: generic Ed25519 `DSSEv1` signing and strict verification
//! - `supported_protocols`: MCP protocol versions exported by `vc-manifold`

use std::sync::OnceLock;

use pyo3::exceptions::{PyRuntimeError, PyValueError};
use pyo3::prelude::*;
use pyo3::types::{PyBytes, PyDict, PyFloat, PyInt, PyList, PyString, PyTuple};
use serde_json::{json, Map, Value};
use vc_ir::{
    validate_module, FuncSig, ImportDecl, Module, TypedStackMaskState, TypedValConfig, ValType,
    MAX_MEMORY_PAGES,
};
use vc_link::{index_builtin_packs, LatentSymbolTable};
use vc_lower_wasm::{lower_component, lower_module};
use vc_manifold::SUPPORTED_PROTOCOLS;
use vc_verify::{
    CompileLimits, CompiledComponent as NativeCompiledComponent, CompiledModule, ComponentArg,
    HostRegistry, Limits, WasmPolicy, WasmScalar,
};

static BUILTIN_HOST_REG: OnceLock<Result<HostRegistry, String>> = OnceLock::new();

fn builtin_host_registry() -> Result<&'static HostRegistry, String> {
    BUILTIN_HOST_REG
        .get_or_init(|| {
            let mut table = LatentSymbolTable::new();
            index_builtin_packs(&mut table, None)
                .map_err(|err| format!("failed to index builtin packs: {err:#}"))?;
            table
                .build_host_registry(None, 300_000)
                .map_err(|err| format!("failed to build builtin host registry: {err:#}"))
        })
        .as_ref()
        .map_err(Clone::clone)
}

fn parse_val_type(raw: &str) -> PyResult<ValType> {
    parse_val_type_str(raw).map_err(PyValueError::new_err)
}

fn parse_i32_lit_value(v: &Value) -> Result<i32, String> {
    if let Some(u) = v.as_u64() {
        if let Ok(u32_val) = u32::try_from(u) {
            return Ok(u32_val as i32);
        }
        return Err(format!("i32_lits entry `{u}` out of i32/u32 range"));
    }
    if let Some(i) = v.as_i64() {
        if let Ok(i32_val) = i32::try_from(i) {
            return Ok(i32_val);
        }
        return Err(format!("i32_lits entry `{i}` out of i32/u32 range"));
    }
    Err("i32_lits entries must be integers".to_string())
}

fn parse_i32_lits_value(val: Option<&Value>) -> Result<Vec<i32>, String> {
    match val {
        None | Some(Value::Null) => Ok(Vec::new()),
        Some(Value::Array(arr)) => arr
            .iter()
            .take(vc_ir::MAX_I32_LITS)
            .map(parse_i32_lit_value)
            .collect(),
        Some(_) => Err("`i32_lits` must be an array of integers".to_string()),
    }
}

fn parse_i64_lit_value(v: &Value) -> Result<i64, String> {
    if let Some(i) = v.as_i64() {
        return Ok(i);
    }
    if let Some(u) = v.as_u64() {
        return Ok(u as i64);
    }
    Err("i64_lits entries must be integers".to_string())
}

fn parse_i64_lits_value(val: Option<&Value>) -> Result<Vec<i64>, String> {
    match val {
        None | Some(Value::Null) => Ok(Vec::new()),
        Some(Value::Array(arr)) => arr
            .iter()
            .take(vc_ir::MAX_I64_LITS)
            .map(parse_i64_lit_value)
            .collect(),
        Some(_) => Err("`i64_lits` must be an array of integers".to_string()),
    }
}

fn parse_val_type_str(raw: &str) -> Result<ValType, String> {
    match raw.trim().to_ascii_lowercase().as_str() {
        "i32" => Ok(ValType::I32),
        "i64" => Ok(ValType::I64),
        "f32" => Ok(ValType::F32),
        "f64" => Ok(ValType::F64),
        other => Err(format!(
            "unsupported Wasm value type `{other}`; expected i32, i64, f32, or f64"
        )),
    }
}

fn parse_helpers_value(val: Option<&Value>) -> Result<Vec<FuncSig>, String> {
    let Some(arr) = val.and_then(Value::as_array) else {
        return Ok(Vec::new());
    };
    let mut out = Vec::with_capacity(arr.len());
    for (idx, item) in arr.iter().enumerate() {
        let sig_val = item
            .as_object()
            .and_then(|obj| obj.get("sig"))
            .unwrap_or(item);
        let sig: FuncSig = serde_json::from_value(sig_val.clone())
            .map_err(|err| format!("invalid helper[{idx}]: {err}"))?;
        if sig.results.len() != 1 {
            return Err(format!("helper[{idx}] must have exactly 1 scalar result"));
        }
        out.push(sig);
    }
    Ok(out)
}

fn parse_imports_value(val: Option<&Value>) -> Result<Vec<ImportDecl>, String> {
    let Some(arr) = val.and_then(Value::as_array) else {
        return Ok(Vec::new());
    };
    let mut out = Vec::with_capacity(arr.len());
    for (idx, item) in arr.iter().enumerate() {
        let Some(obj) = item.as_object() else {
            return Err(format!("import[{idx}] must be an object"));
        };
        if let Some(params_n) = obj.get("params").and_then(Value::as_u64) {
            let module = obj
                .get("module")
                .and_then(Value::as_str)
                .ok_or_else(|| format!("import[{idx}] missing `module`"))?;
            let name = obj
                .get("name")
                .and_then(Value::as_str)
                .ok_or_else(|| format!("import[{idx}] missing `name`"))?;
            let res_ty = obj
                .get("result")
                .and_then(Value::as_str)
                .map(parse_val_type_str)
                .transpose()?
                .unwrap_or(ValType::I32);
            out.push(ImportDecl {
                module: module.to_string(),
                name: name.to_string(),
                sig: FuncSig {
                    params: vec![ValType::I32; params_n as usize],
                    results: vec![res_ty],
                },
            });
        } else {
            let imp: ImportDecl = serde_json::from_value(item.clone())
                .map_err(|err| format!("invalid import[{idx}]: {err}"))?;
            out.push(imp);
        }
    }
    Ok(out)
}

fn eval_single_mask_request(req: &Value) -> Value {
    match eval_single_mask_request_inner(req) {
        Ok(val) => val,
        Err(err) => json!({ "ok": false, "error": err }),
    }
}

fn eval_single_mask_request_inner(req: &Value) -> Result<Value, String> {
    let obj = req
        .as_object()
        .ok_or_else(|| "mask request must be a JSON object".to_string())?;

    let params: Vec<ValType> = match obj.get("param_types").and_then(Value::as_array) {
        Some(arr) => arr
            .iter()
            .map(|v| parse_val_type_str(v.as_str().unwrap_or("")))
            .collect::<Result<Vec<_>, _>>()?,
        None => {
            let n = obj.get("num_params").and_then(Value::as_u64).unwrap_or(2) as usize;
            vec![ValType::I32; n]
        }
    };

    let result = match obj.get("result_type").and_then(Value::as_str) {
        Some(r) => parse_val_type_str(r)?,
        None => ValType::I32,
    };

    let locals: Vec<ValType> = match obj.get("locals").and_then(Value::as_array) {
        Some(arr) => arr
            .iter()
            .map(|v| parse_val_type_str(v.as_str().unwrap_or("")))
            .collect::<Result<Vec<_>, _>>()?,
        None => {
            let n = obj.get("num_locals").and_then(Value::as_u64).unwrap_or(0) as usize;
            vec![ValType::I32; n]
        }
    };

    let allow_memory = obj
        .get("allow_memory")
        .and_then(Value::as_bool)
        .unwrap_or(false);
    let allow_arena = obj
        .get("allow_arena")
        .and_then(Value::as_bool)
        .unwrap_or(false);
    let requested_pages = obj
        .get("memory_pages")
        .and_then(Value::as_u64)
        .map(|p| (p as u32).clamp(1, MAX_MEMORY_PAGES));
    let memory_pages = if allow_arena || allow_memory || requested_pages.is_some() {
        Some(requested_pages.unwrap_or(1))
    } else {
        None
    };

    let max_tokens = obj
        .get("max_body_tokens")
        .or_else(|| obj.get("max_tokens"))
        .and_then(Value::as_u64)
        .unwrap_or(48) as usize;
    let max_control_depth = obj
        .get("max_control_depth")
        .and_then(Value::as_u64)
        .unwrap_or(6) as usize;
    let want_decode = obj.get("decode").and_then(Value::as_bool).unwrap_or(false);

    let helpers_raw = obj.get("helpers").filter(|v| v.is_array());
    let imports_raw = obj.get("imports").filter(|v| v.is_array());
    let helpers_sig = parse_helpers_value(helpers_raw)?;
    let imports_decl = parse_imports_value(imports_raw)?;
    let i32_lits = parse_i32_lits_value(obj.get("i32_lits"))?;
    let i64_lits = parse_i64_lits_value(obj.get("i64_lits"))?;

    let cfg = TypedValConfig {
        params,
        result,
        locals,
        memory_pages,
        imports: imports_decl,
        helpers: helpers_sig,
        max_tokens,
        max_control_depth,
        allow_arena,
        i32_lits,
        i64_lits,
    };

    let mut state = TypedStackMaskState::new(cfg)
        .map_err(|err| format!("failed to initialize mask state: {err}"))?;
    let vocab_names: Vec<String> = state.vocab().iter().map(vc_ir::TypedToken::name).collect();

    let mut token_ids: Vec<usize> = Vec::new();
    if let Some(pnames) = obj.get("prefix_names").and_then(Value::as_array) {
        for v in pnames {
            let name = v
                .as_str()
                .ok_or_else(|| "prefix_names entries must be strings".to_string())?;
            let id = vocab_names
                .iter()
                .position(|n| n == name)
                .ok_or_else(|| format!("unknown typed_wasm token name `{name}`"))?;
            token_ids.push(id);
        }
    } else if let Some(tids) = obj.get("token_ids").and_then(Value::as_array) {
        for v in tids {
            let id = v
                .as_u64()
                .ok_or_else(|| "token_ids entries must be non-negative integers".to_string())?
                as usize;
            token_ids.push(id);
        }
    }

    for (idx, tok_id) in token_ids.into_iter().enumerate() {
        state
            .step(tok_id)
            .map_err(|err| format!("invalid token id {tok_id} at step {idx}: {err}"))?;
    }

    let valid_mask = state.valid_mask();
    let mut valid_token_ids = Vec::new();
    let mut valid_token_names = Vec::new();
    for (idx, ok) in valid_mask.iter().copied().enumerate() {
        if ok {
            valid_token_ids.push(idx);
            valid_token_names.push(vocab_names[idx].clone());
        }
    }
    let vocab_size = state.vocab_size();
    let is_finished = state.is_finished();
    let steps_taken = state.steps_taken();
    let control_depth = state.control_depth();

    let module_val = if want_decode && is_finished {
        let m = state
            .into_module("run")
            .map_err(|err| format!("IR decode failed: {err}"))?;
        let mut mv =
            serde_json::to_value(m).map_err(|err| format!("IR serialization failed: {err}"))?;
        if let Value::Object(ref mut map) = mv {
            if let Some(h) = helpers_raw {
                if !h.as_array().is_some_and(Vec::is_empty) {
                    map.insert("helpers".to_string(), h.clone());
                }
            }
            if let Some(imp) = imports_raw {
                if !imp.as_array().is_some_and(Vec::is_empty) {
                    map.insert("imports".to_string(), imp.clone());
                }
            }
        }
        Some(mv)
    } else {
        None
    };

    Ok(json!({
        "ok": true,
        "valid_token_ids": valid_token_ids,
        "valid_token_names": valid_token_names,
        "valid_mask": valid_mask,
        "vocab_size": vocab_size,
        "is_finished": is_finished,
        "steps_taken": steps_taken,
        "control_depth": control_depth,
        "module": module_val,
    }))
}

fn parse_scalar_arg(val: &Value) -> Result<WasmScalar, String> {
    if let Some(obj) = val.as_object() {
        if let (Some(ty), Some(inner)) = (obj.get("type").and_then(Value::as_str), obj.get("value"))
        {
            return match ty {
                "i32" => inner
                    .as_i64()
                    .ok_or_else(|| "i32 arg value must be integer".to_string())
                    .and_then(|n| i32::try_from(n).map_err(|_| "i32 arg out of range".to_string()))
                    .map(WasmScalar::I32),
                "i64" => inner
                    .as_i64()
                    .ok_or_else(|| "i64 arg value must be integer".to_string())
                    .map(WasmScalar::I64),
                "f32" => inner
                    .as_f64()
                    .ok_or_else(|| "f32 arg value must be number".to_string())
                    .map(|x| WasmScalar::F32(x as f32)),
                "f64" => inner
                    .as_f64()
                    .ok_or_else(|| "f64 arg value must be number".to_string())
                    .map(WasmScalar::F64),
                other => Err(format!("unsupported scalar arg type `{other}`")),
            };
        }
    }
    if let Some(n) = val.as_i64().and_then(|v| i32::try_from(v).ok()) {
        return Ok(WasmScalar::I32(n));
    }
    Err(format!("unsupported arg value: {val}"))
}

fn scalar_matches_expect(got: WasmScalar, want: Option<&Value>) -> bool {
    let Some(want) = want else {
        return false;
    };
    if let Some(obj) = want.as_object() {
        if let (Some(ty), Some(wv)) = (obj.get("type").and_then(Value::as_str), obj.get("value")) {
            return match (got, ty) {
                (WasmScalar::I32(gv), "i32") => wv.as_i64().is_some_and(|w| i64::from(gv) == w),
                (WasmScalar::I64(gv), "i64") => wv.as_i64().is_some_and(|w| gv == w),
                (WasmScalar::F32(gv), "f32") => wv.as_f64().is_some_and(|w| {
                    !gv.is_nan() && !w.is_nan() && (f64::from(gv) - w).abs() <= 1e-4
                }),
                (WasmScalar::F64(gv), "f64") => wv
                    .as_f64()
                    .is_some_and(|w| !gv.is_nan() && !w.is_nan() && (gv - w).abs() <= 1e-4),
                _ => false,
            };
        }
    }
    if let Some(w_int) = want.as_i64() {
        return match got {
            WasmScalar::I32(gv) => i64::from(gv) == w_int,
            WasmScalar::I64(gv) => gv == w_int,
            WasmScalar::F32(gv) => !gv.is_nan() && f64::from(gv) == w_int as f64,
            WasmScalar::F64(gv) => !gv.is_nan() && gv == w_int as f64,
        };
    }
    if let Some(w_flt) = want.as_f64() {
        return match got {
            WasmScalar::I32(gv) => f64::from(gv) == w_flt,
            WasmScalar::I64(gv) => gv as f64 == w_flt,
            WasmScalar::F32(gv) => !gv.is_nan() && !w_flt.is_nan() && f64::from(gv) == w_flt,
            WasmScalar::F64(gv) => !gv.is_nan() && !w_flt.is_nan() && gv == w_flt,
        };
    }
    false
}

fn eval_single_cases_request(req: &Value) -> Value {
    let empty_cases: &[Value] = &[];
    let Some(obj) = req.as_object() else {
        return json!({
            "all_passed": false,
            "pass_rate": 0.0,
            "trapped": false,
            "passed": 0,
            "total": 0
        });
    };
    let cases = obj
        .get("cases")
        .and_then(Value::as_array)
        .map(Vec::as_slice)
        .unwrap_or(empty_cases);
    let total = cases.len();
    if total == 0 {
        return json!({
            "all_passed": false,
            "pass_rate": 0.0,
            "trapped": false,
            "passed": 0,
            "total": 0
        });
    }
    let Some(ir_val) = obj.get("ir").filter(|v| v.is_object()) else {
        return json!({
            "all_passed": false,
            "pass_rate": 0.0,
            "trapped": false,
            "passed": 0,
            "total": total
        });
    };
    let module: Module = match serde_json::from_value(ir_val.clone()) {
        Ok(m) => m,
        Err(_) => {
            return json!({
                "all_passed": false,
                "pass_rate": 0.0,
                "trapped": false,
                "passed": 0,
                "total": total
            });
        }
    };
    let export = obj.get("export").map_or(module.export_name.as_str(), |v| {
        v.as_str().unwrap_or_default()
    });
    // A lookup failure is not a Wasm trap.
    if export != module.export_name || validate_module(&module).is_err() {
        return json!({
            "all_passed": false,
            "pass_rate": 0.0,
            "trapped": false,
            "passed": 0,
            "total": total
        });
    }
    let wasm = match lower_module(&module) {
        Ok(w) => w,
        Err(_) => {
            return json!({
                "all_passed": false,
                "pass_rate": 0.0,
                "trapped": false,
                "passed": 0,
                "total": total
            });
        }
    };
    let has_imports = !module.imports.is_empty();
    let policy = WasmPolicy {
        allow_imports: has_imports,
        allow_memory: module.memory_pages.is_some(),
        allow_tables: false,
    };
    let compiled = match CompiledModule::new_with_policy(&wasm, policy, CompileLimits::default()) {
        Ok(c) => c,
        Err(_) => {
            return json!({
                "all_passed": false,
                "pass_rate": 0.0,
                "trapped": false,
                "passed": 0,
                "total": total
            });
        }
    };

    let fuel = obj.get("fuel").and_then(Value::as_u64).unwrap_or(300_000);
    let max_wall_ms = obj
        .get("max_wall_ms")
        .and_then(|v| if v.is_null() { None } else { v.as_u64() })
        .or_else(|| {
            if obj.contains_key("max_wall_ms") {
                None
            } else {
                Some(5_000)
            }
        });
    let limits = Limits { fuel, max_wall_ms };

    let reg_opt: Option<&HostRegistry> = if has_imports {
        match builtin_host_registry() {
            Ok(reg) => Some(reg),
            Err(_) => {
                return json!({
                    "all_passed": false,
                    "pass_rate": 0.0,
                    "trapped": false,
                    "passed": 0,
                    "total": total
                });
            }
        }
    } else {
        None
    };

    let mut session = if cases.len() > 1 {
        compiled.prepare_stateless_invoke(export)
    } else {
        None
    };
    let mut passed = 0usize;
    let mut trapped = false;
    for case in cases {
        let Some(cobj) = case.as_object() else {
            continue;
        };
        let raw_args = cobj
            .get("args")
            .and_then(Value::as_array)
            .map(Vec::as_slice)
            .unwrap_or(&[]);
        let args: Vec<WasmScalar> = match raw_args.iter().map(parse_scalar_arg).collect() {
            Ok(a) => a,
            Err(_) => continue,
        };
        let mem_hex_opt = cobj.get("memory_hex").and_then(Value::as_str);
        let exp_mem_opt = cobj.get("expect_memory_hex").and_then(Value::as_str);
        let read_mem_len_opt = cobj.get("read_memory_len").and_then(Value::as_u64);
        let wants_mem = compiled.has_memory()
            || mem_hex_opt.is_some()
            || exp_mem_opt.is_some()
            || read_mem_len_opt.is_some();

        if wants_mem {
            let init_mem = match mem_hex_opt {
                Some(h) => match vc_manifold::ops::common::decode_hex_bytes(h) {
                    Ok(b) => b,
                    Err(_) => continue,
                },
                None => Vec::new(),
            };
            let exp_mem_bytes = match exp_mem_opt {
                Some(h) => match vc_manifold::ops::common::decode_hex_bytes(h) {
                    Ok(b) if !b.is_empty() => Some(b),
                    _ => continue,
                },
                None => None,
            };
            let read_len = if let Some(n) = read_mem_len_opt {
                n as usize
            } else if let Some(ref eb) = exp_mem_bytes {
                eb.len().max(8)
            } else {
                init_mem.len()
            };
            match compiled.invoke_scalar_with_memory_readback(
                export, &args, &init_mem, read_len, limits, reg_opt,
            ) {
                Ok((got, _fuel_used, out_mem)) => {
                    let scalar_ok = scalar_matches_expect(got, cobj.get("expect"));
                    let mem_ok = match exp_mem_bytes {
                        Some(ref eb) => out_mem.len() >= eb.len() && out_mem[..eb.len()] == eb[..],
                        None => true,
                    };
                    if scalar_ok && mem_ok {
                        passed += 1;
                    }
                }
                Err(_) => {
                    trapped = true;
                }
            }
        } else {
            let exec_res = if let Some(session) = session.as_mut() {
                session.invoke_scalar_return(&args, limits)
            } else if let Some(reg) = reg_opt {
                compiled.invoke_scalar_return_with_host(export, &args, limits, reg)
            } else {
                compiled.invoke_scalar_return(export, &args, limits)
            };
            match exec_res {
                Ok(got) => {
                    if scalar_matches_expect(got, cobj.get("expect")) {
                        passed += 1;
                    }
                }
                Err(_) => {
                    trapped = true;
                }
            }
        }
    }

    json!({
        "all_passed": passed == total,
        "pass_rate": (passed as f64) / (total as f64),
        "trapped": trapped,
        "passed": passed,
        "total": total,
    })
}

fn map_batch_parallel<F>(items: &[Value], min_parallel: usize, f: F) -> Vec<Value>
where
    F: Fn(&Value) -> Value + Sync,
{
    if items.len() < min_parallel {
        return items.iter().map(f).collect();
    }
    let max_threads = std::thread::available_parallelism()
        .map(std::num::NonZeroUsize::get)
        .unwrap_or(1)
        .min(8)
        .min(items.len());
    if max_threads <= 1 {
        return items.iter().map(f).collect();
    }
    let chunk_size = items.len().div_ceil(max_threads);
    let mut results = vec![Value::Object(Map::new()); items.len()];
    std::thread::scope(|scope| {
        let mut handles = Vec::with_capacity(max_threads);
        for (in_chunk, out_chunk) in items.chunks(chunk_size).zip(results.chunks_mut(chunk_size)) {
            let f_ref = &f;
            handles.push(scope.spawn(move || {
                for (inp, out) in in_chunk.iter().zip(out_chunk.iter_mut()) {
                    *out = f_ref(inp);
                }
            }));
        }
        for handle in handles {
            let _ = handle.join();
        }
    });
    results
}

/// Replay `token_ids` through `vc_ir::TypedStackMaskState` and return the next valid mask & state.
#[pyfunction]
#[pyo3(signature = (
    param_types,
    result_type,
    token_ids,
    locals = None,
    memory_pages = None,
    max_tokens = 48,
    max_control_depth = 3,
    allow_arena = false,
    i32_lits = None,
    i64_lits = None
))]
#[allow(clippy::too_many_arguments)] // Preserve the Python call signature.
fn mask_step<'py>(
    py: Python<'py>,
    param_types: Vec<String>,
    result_type: String,
    token_ids: Vec<usize>,
    locals: Option<Vec<String>>,
    memory_pages: Option<u32>,
    max_tokens: usize,
    max_control_depth: usize,
    allow_arena: bool,
    i32_lits: Option<Vec<i64>>,
    i64_lits: Option<Vec<i64>>,
) -> PyResult<Bound<'py, PyDict>> {
    let params = param_types
        .iter()
        .map(|s| parse_val_type(s))
        .collect::<PyResult<Vec<_>>>()?;
    let result = parse_val_type(&result_type)?;
    let parsed_locals = locals
        .unwrap_or_default()
        .iter()
        .map(|s| parse_val_type(s))
        .collect::<PyResult<Vec<_>>>()?;
    let parsed_i32_lits: Vec<i32> = i32_lits
        .unwrap_or_default()
        .into_iter()
        .take(vc_ir::MAX_I32_LITS)
        .map(|v| {
            if let Ok(i32_val) = i32::try_from(v) {
                Ok(i32_val)
            } else if let Ok(u32_val) = u32::try_from(v) {
                Ok(u32_val as i32)
            } else {
                Err(PyValueError::new_err(format!(
                    "i32_lits entry `{v}` out of i32/u32 range"
                )))
            }
        })
        .collect::<PyResult<Vec<_>>>()?;
    let parsed_i64_lits: Vec<i64> = i64_lits
        .unwrap_or_default()
        .into_iter()
        .take(vc_ir::MAX_I64_LITS)
        .collect();

    let cfg = TypedValConfig {
        params,
        result,
        locals: parsed_locals,
        memory_pages,
        imports: Vec::new(),
        helpers: Vec::new(),
        max_tokens,
        max_control_depth,
        allow_arena,
        i32_lits: parsed_i32_lits,
        i64_lits: parsed_i64_lits,
    };

    let mut state = TypedStackMaskState::new(cfg)
        .map_err(|err| PyValueError::new_err(format!("failed to initialize mask state: {err}")))?;

    for (idx, tok_id) in token_ids.into_iter().enumerate() {
        state.step(tok_id).map_err(|err| {
            PyValueError::new_err(format!("invalid token id {tok_id} at step {idx}: {err}"))
        })?;
    }

    let out = PyDict::new(py);
    out.set_item("valid_mask", state.valid_mask())?;
    out.set_item("vocab_size", state.vocab_size())?;
    out.set_item("is_finished", state.is_finished())?;
    out.set_item("steps_taken", state.steps_taken())?;
    out.set_item("control_depth", state.control_depth())?;
    Ok(out)
}

/// Evaluate a JSON batch of typed mask requests in parallel with the Python GIL released.
#[pyfunction]
fn mask_step_batch(py: Python<'_>, requests_json: &str) -> PyResult<String> {
    let parsed: Vec<Value> = serde_json::from_str(requests_json)
        .map_err(|err| PyValueError::new_err(format!("invalid requests JSON array: {err}")))?;
    let out = py.allow_threads(move || map_batch_parallel(&parsed, 8, eval_single_mask_request));
    serde_json::to_string(&out).map_err(|err| {
        PyRuntimeError::new_err(format!("failed to serialize batch response: {err}"))
    })
}

/// Validate a Program IR v2 JSON string and lower it into core WebAssembly bytes.
#[pyfunction]
fn compile_wasm<'py>(py: Python<'py>, ir_json: &str) -> PyResult<Bound<'py, PyBytes>> {
    let module: Module = serde_json::from_str(ir_json)
        .map_err(|err| PyValueError::new_err(format!("invalid Program IR JSON: {err}")))?;
    validate_module(&module)
        .map_err(|err| PyValueError::new_err(format!("IR validation failed: {err}")))?;
    let wasm_bytes = lower_module(&module)
        .map_err(|err| PyRuntimeError::new_err(format!("Wasm lowering failed: {err}")))?;
    Ok(PyBytes::new(py, &wasm_bytes))
}

/// Compile and execute a core Wasm module in Wasmtime with deterministic fuel & wall limits.
#[pyfunction]
#[pyo3(signature = (wasm_bytes, args, export = "run", fuel = 50_000, max_wall_ms = Some(5_000)))]
fn execute_wasm(
    py: Python<'_>,
    wasm_bytes: &[u8],
    args: Vec<i32>,
    export: &str,
    fuel: u64,
    max_wall_ms: Option<u64>,
) -> PyResult<i32> {
    let wasm_owned = wasm_bytes.to_vec();
    let export_owned = export.to_string();
    let limits = Limits { fuel, max_wall_ms };

    py.allow_threads(move || {
        let compiled = CompiledModule::new(&wasm_owned)?;
        compiled.invoke_i32_return(&export_owned, &args, limits)
    })
    .map_err(|err| PyRuntimeError::new_err(format!("Wasmtime execution failed: {err}")))
}

type ChunkJob = (
    Vec<u8>,
    i32,
    i32,
    std::sync::mpsc::Sender<Result<i32, String>>,
);

/// Each worker shares only compiled code. A fresh limited store owns each chunk.
#[pyclass(frozen, module = "vectorcompiler._vc_py")]
struct CompiledWindow {
    module: std::sync::Arc<CompiledModule>,
    workers: Vec<std::sync::mpsc::SyncSender<ChunkJob>>,
}

fn run_chunk(module: &CompiledModule, data: &[u8], count: i32, offset: i32) -> Result<i32, String> {
    let limits = Limits {
        fuel: 20_000_000,
        max_wall_ms: Some(5000),
    };
    let (out, memory) = module
        .invoke_i32_with_memory("run", &[0, count, offset], data, limits, None)
        .map_err(|e| e.to_string())?;
    if memory != data {
        return Err("window modified input".into());
    }
    Ok(out)
}

#[pymethods]
impl CompiledWindow {
    #[new]
    fn new(py: Python<'_>, wasm: &[u8], workers: usize) -> PyResult<Self> {
        if !(1..=8).contains(&workers) {
            return Err(PyValueError::new_err("expected 1..8 workers"));
        }
        let policy = WasmPolicy {
            allow_imports: false,
            allow_memory: true,
            allow_tables: false,
        };
        let module = std::sync::Arc::new(
            py.allow_threads(|| {
                CompiledModule::new_with_policy(wasm, policy, CompileLimits::default())
            })
            .map_err(|err| PyValueError::new_err(format!("window compilation failed: {err}")))?,
        );
        let mut pool = Vec::new();
        for _ in 1..workers {
            let compiled = module.clone();
            let (tx, rx) = std::sync::mpsc::sync_channel::<ChunkJob>(1);
            // Dropping the executor closes the bounded queues and exits the workers.
            std::thread::Builder::new()
                .name("vc-window".into())
                .spawn(move || {
                    for (data, count, offset, reply) in rx {
                        let _ = reply.send(run_chunk(&compiled, &data, count, offset));
                    }
                })?;
            pool.push(tx);
        }
        Ok(Self {
            module,
            workers: pool,
        })
    }

    #[pyo3(signature = (data, stride, ranges, context=None))]
    fn run(
        &self,
        py: Python<'_>,
        data: &[u8],
        stride: usize,
        ranges: Vec<(usize, usize)>,
        context: Option<i32>,
    ) -> PyResult<Vec<i32>> {
        if !matches!(stride, 1 | 4)
            || data.len() > 8 * 65536 + stride
            || !data.len().is_multiple_of(stride)
            || ranges.is_empty()
            || ranges.len() > self.workers.len() + 1
            || ranges
                .iter()
                .any(|&(lo, hi)| lo > hi || hi > data.len() / stride || (hi - lo) * stride > 65536)
        {
            return Err(PyValueError::new_err("invalid window ranges"));
        }
        py.allow_threads(|| {
            let stopped = || PyRuntimeError::new_err("window worker stopped");
            let mut replies = Vec::new();
            for (&(lo, hi), worker) in ranges[1..].iter().zip(&self.workers) {
                let (tx, rx) = std::sync::mpsc::channel();
                worker
                    .send((
                        data[lo * stride..hi * stride].to_vec(),
                        (hi - lo) as i32,
                        context.unwrap_or(lo as i32),
                        tx,
                    ))
                    .map_err(|_| stopped())?;
                replies.push(rx);
            }
            let (lo, hi) = ranges[0];
            let mut results = vec![run_chunk(
                &self.module,
                &data[lo * stride..hi * stride],
                (hi - lo) as i32,
                context.unwrap_or(lo as i32),
            )];
            for rx in replies {
                results.push(rx.recv().map_err(|_| stopped())?);
            }
            results
                .into_iter()
                .collect::<Result<Vec<_>, _>>()
                .map_err(PyRuntimeError::new_err)
        })
    }
}

/// Reuse Wasmtime compilation and stateless instances with independent fuel per call.
#[pyclass(frozen, module = "vectorcompiler._vc_py")]
struct CompiledI32 {
    module: CompiledModule,
}

#[pymethods]
impl CompiledI32 {
    #[new]
    fn new(py: Python<'_>, wasm_bytes: &[u8]) -> PyResult<Self> {
        py.allow_threads(|| CompiledModule::new(wasm_bytes))
            .map(|module| Self { module })
            .map_err(|err| PyValueError::new_err(format!("Wasmtime compilation failed: {err}")))
    }

    /// Return results in order. Limits apply per row. A trap aborts the entire batch.
    #[pyo3(signature = (rows, export = "run", fuel = 50_000, max_wall_ms = Some(5_000)))]
    fn run_batch(
        &self,
        py: Python<'_>,
        rows: Vec<Vec<i32>>,
        export: &str,
        fuel: u64,
        max_wall_ms: Option<u64>,
    ) -> PyResult<Vec<i32>> {
        let limits = Limits { fuel, max_wall_ms };
        py.allow_threads(|| {
            self.module
                .invoke_i32_batch_parallel(export, &rows, limits, 1)
                .map_err(|err| {
                    let message = match err.chain().nth(1) {
                        Some(cause) => format!("{err}: {cause}"),
                        None => err.to_string(),
                    };
                    PyRuntimeError::new_err(message)
                })
        })
    }

    /// Execute rows across isolated scoped worker threads with GIL released.
    #[pyo3(signature = (rows, export = "run", fuel = 50_000, max_wall_ms = None, workers = 0))]
    fn run_batch_parallel(
        &self,
        py: Python<'_>,
        rows: Vec<Vec<i32>>,
        export: &str,
        fuel: u64,
        max_wall_ms: Option<u64>,
        workers: usize,
    ) -> PyResult<Vec<i32>> {
        let limits = Limits { fuel, max_wall_ms };
        py.allow_threads(|| {
            self.module
                .invoke_i32_batch_parallel(export, &rows, limits, workers)
        })
        .map_err(|err| PyRuntimeError::new_err(format!("parallel batch failed: {err}")))
    }
}

/// Zero-JSON converter from Python values into typed `ComponentArg`.
fn py_to_component_arg(obj: &Bound<'_, PyAny>) -> PyResult<ComponentArg> {
    if obj.is_instance_of::<PyInt>() {
        return Ok(ComponentArg::S32(obj.extract::<i32>()?));
    }
    if obj.is_instance_of::<PyFloat>() {
        return Ok(ComponentArg::F32(obj.extract::<f32>()?));
    }
    if obj.is_instance_of::<PyString>() {
        return Ok(ComponentArg::String(obj.extract::<String>()?));
    }
    if obj.is_instance_of::<PyBytes>() {
        return Ok(ComponentArg::ListU8(
            obj.downcast::<PyBytes>()?.as_bytes().to_vec(),
        ));
    }
    if let Ok(lst) = obj.downcast::<PyList>() {
        if let Some(first) = lst.iter().next() {
            if first.is_instance_of::<PyFloat>() {
                return Ok(ComponentArg::ListF32(lst.extract::<Vec<f32>>()?));
            }
        }
        return Ok(ComponentArg::ListS32(lst.extract::<Vec<i32>>()?));
    }
    if let Ok(tup) = obj.downcast::<PyTuple>() {
        if tup.len() == 2 {
            let ty: String = tup.get_item(0)?.extract()?;
            let val = tup.get_item(1)?;
            return match ty.as_str() {
                "s32" => Ok(ComponentArg::S32(val.extract::<i32>()?)),
                "s64" => Ok(ComponentArg::S64(val.extract::<i64>()?)),
                "f32" => Ok(ComponentArg::F32(val.extract::<f32>()?)),
                "f64" => Ok(ComponentArg::F64(val.extract::<f64>()?)),
                "string" => Ok(ComponentArg::String(val.extract::<String>()?)),
                "list<u8>" => {
                    if let Ok(b) = val.downcast::<PyBytes>() {
                        Ok(ComponentArg::ListU8(b.as_bytes().to_vec()))
                    } else {
                        Ok(ComponentArg::ListU8(val.extract::<Vec<u8>>()?))
                    }
                }
                "list<s32>" => Ok(ComponentArg::ListS32(val.extract::<Vec<i32>>()?)),
                "list<s64>" => Ok(ComponentArg::ListS64(val.extract::<Vec<i64>>()?)),
                "list<f32>" => Ok(ComponentArg::ListF32(val.extract::<Vec<f32>>()?)),
                other => Err(PyValueError::new_err(format!(
                    "unsupported component arg type: {other}"
                ))),
            };
        }
    }
    Err(PyValueError::new_err(
        "component arg must be int, float, str, bytes, list, or (type, value)",
    ))
}

fn scalar_to_py(py: Python<'_>, scalar: WasmScalar) -> PyObject {
    match scalar {
        WasmScalar::I32(v) => v.into_pyobject(py).unwrap().into_any().unbind(),
        WasmScalar::I64(v) => v.into_pyobject(py).unwrap().into_any().unbind(),
        WasmScalar::F32(v) => v.into_pyobject(py).unwrap().into_any().unbind(),
        WasmScalar::F64(v) => v.into_pyobject(py).unwrap().into_any().unbind(),
    }
}

fn py_to_wasm_scalar(obj: &Bound<'_, PyAny>) -> PyResult<WasmScalar> {
    if obj.is_instance_of::<PyInt>() {
        return Ok(WasmScalar::I32(obj.extract::<i32>()?));
    }
    if obj.is_instance_of::<PyFloat>() {
        return Ok(WasmScalar::F32(obj.extract::<f32>()?));
    }
    if let Ok(tup) = obj.downcast::<PyTuple>() {
        if tup.len() == 2 {
            let ty: String = tup.get_item(0)?.extract()?;
            let val = tup.get_item(1)?;
            return match ty.as_str() {
                "i32" | "s32" => Ok(WasmScalar::I32(val.extract::<i32>()?)),
                "i64" | "s64" => Ok(WasmScalar::I64(val.extract::<i64>()?)),
                "f32" => Ok(WasmScalar::F32(val.extract::<f32>()?)),
                "f64" => Ok(WasmScalar::F64(val.extract::<f64>()?)),
                other => Err(PyValueError::new_err(format!(
                    "unsupported scalar arg type: {other}"
                ))),
            };
        }
    }
    Err(PyValueError::new_err(
        "scalar arg must be int, float, or (type, value)",
    ))
}

/// Reusable linear-memory arena module for zero-IPC in-process execution.
#[pyclass(frozen, module = "vectorcompiler._vc_py")]
struct CompiledArena {
    module: CompiledModule,
}

#[pymethods]
impl CompiledArena {
    #[new]
    fn new(py: Python<'_>, wasm_bytes: &[u8]) -> PyResult<Self> {
        let policy = WasmPolicy {
            allow_imports: false,
            allow_memory: true,
            allow_tables: false,
        };
        py.allow_threads(|| {
            CompiledModule::new_with_policy(wasm_bytes, policy, CompileLimits::default())
        })
        .map(|module| Self { module })
        .map_err(|err| PyValueError::new_err(format!("arena compilation failed: {err}")))
    }

    #[pyo3(signature = (args, memory, read_len, export = "run", fuel = 200_000, max_wall_ms = None))]
    #[allow(clippy::too_many_arguments)] // Preserve the Python call signature.
    fn run(
        &self,
        py: Python<'_>,
        args: Vec<PyObject>,
        memory: &[u8],
        read_len: usize,
        export: &str,
        fuel: u64,
        max_wall_ms: Option<u64>,
    ) -> PyResult<(PyObject, Py<PyBytes>)> {
        let parsed: Vec<WasmScalar> = args
            .iter()
            .map(|o| py_to_wasm_scalar(o.bind(py)))
            .collect::<PyResult<Vec<_>>>()?;
        let limits = Limits { fuel, max_wall_ms };
        let (scalar, _used, mem_out) = py
            .allow_threads(|| {
                self.module.invoke_scalar_with_memory_readback(
                    export, &parsed, memory, read_len, limits, None,
                )
            })
            .map_err(|err| PyRuntimeError::new_err(format!("arena invoke failed: {err}")))?;
        let slice_end = read_len.min(mem_out.len());
        Ok((
            scalar_to_py(py, scalar),
            PyBytes::new(py, &mem_out[..slice_end]).unbind(),
        ))
    }
}

/// Validate a Program IR v2 JSON string and lower it into a WebAssembly Component Model binary.
///
/// `slice_params_json` is an optional JSON array of `[param_idx, wit_type]` pairs
/// (e.g. `[[0, "list<s32>"], [2, "string"]]`).
#[pyfunction]
#[pyo3(signature = (ir_json, slice_params_json = None))]
fn compile_component<'py>(
    py: Python<'py>,
    ir_json: &str,
    slice_params_json: Option<&str>,
) -> PyResult<Bound<'py, PyBytes>> {
    let module: Module = serde_json::from_str(ir_json)
        .map_err(|err| PyValueError::new_err(format!("invalid Program IR JSON: {err}")))?;
    validate_module(&module)
        .map_err(|err| PyValueError::new_err(format!("IR validation failed: {err}")))?;
    let owned_slices: Vec<(usize, String)> = match slice_params_json {
        None | Some("") => Vec::new(),
        Some(raw) => serde_json::from_str(raw)
            .map_err(|err| PyValueError::new_err(format!("invalid slice_params_json: {err}")))?,
    };
    let slice_refs: Vec<(usize, &str)> =
        owned_slices.iter().map(|(i, t)| (*i, t.as_str())).collect();
    let opt_slices = if slice_refs.is_empty() {
        None
    } else {
        Some(slice_refs.as_slice())
    };
    let comp_bytes = lower_component(&module, opt_slices)
        .map_err(|err| PyRuntimeError::new_err(format!("Component lowering failed: {err}")))?;
    Ok(PyBytes::new(py, &comp_bytes))
}

fn parse_component_arg(v: &Value) -> Result<ComponentArg, String> {
    if let Some(i) = v.as_i64() {
        return Ok(ComponentArg::S32(i as i32));
    }
    if let Some(s) = v.as_str() {
        return Ok(ComponentArg::String(s.to_string()));
    }
    if let Some(arr) = v.as_array() {
        let vals: Result<Vec<i32>, String> = arr
            .iter()
            .map(|x| {
                x.as_i64()
                    .map(|n| n as i32)
                    .ok_or_else(|| "array element must be integer".to_string())
            })
            .collect();
        return Ok(ComponentArg::ListS32(vals?));
    }
    let Some(obj) = v.as_object() else {
        return Err("component arg must be int, string, list, or typed object".to_string());
    };
    let ty = obj
        .get("type")
        .and_then(Value::as_str)
        .ok_or_else(|| "typed component arg missing `type`".to_string())?;
    let val = obj
        .get("value")
        .ok_or_else(|| "typed component arg missing `value`".to_string())?;
    match ty {
        "s32" => val
            .as_i64()
            .map(|n| ComponentArg::S32(n as i32))
            .ok_or_else(|| "s32 arg must be integer".to_string()),
        "s64" => val
            .as_i64()
            .map(ComponentArg::S64)
            .ok_or_else(|| "s64 arg must be integer".to_string()),
        "f32" => val
            .as_f64()
            .map(|f| ComponentArg::F32(f as f32))
            .ok_or_else(|| "f32 arg must be number".to_string()),
        "f64" => val
            .as_f64()
            .map(ComponentArg::F64)
            .ok_or_else(|| "f64 arg must be number".to_string()),
        "string" => val
            .as_str()
            .map(|s| ComponentArg::String(s.to_string()))
            .ok_or_else(|| "string arg must be string".to_string()),
        "list<u8>" => {
            let items = val
                .as_array()
                .ok_or_else(|| "list<u8> must be array".to_string())?
                .iter()
                .map(|x| {
                    x.as_u64()
                        .map(|n| (n & 0xFF) as u8)
                        .ok_or_else(|| "list<u8> element must be uint".to_string())
                })
                .collect::<Result<Vec<_>, _>>()?;
            Ok(ComponentArg::ListU8(items))
        }
        "list<s32>" => {
            let items = val
                .as_array()
                .ok_or_else(|| "list<s32> must be array".to_string())?
                .iter()
                .map(|x| {
                    x.as_i64()
                        .map(|n| n as i32)
                        .ok_or_else(|| "list<s32> element must be int".to_string())
                })
                .collect::<Result<Vec<_>, _>>()?;
            Ok(ComponentArg::ListS32(items))
        }
        "list<s64>" => {
            let items = val
                .as_array()
                .ok_or_else(|| "list<s64> must be array".to_string())?
                .iter()
                .map(|x| {
                    x.as_i64()
                        .ok_or_else(|| "list<s64> element must be int".to_string())
                })
                .collect::<Result<Vec<_>, _>>()?;
            Ok(ComponentArg::ListS64(items))
        }
        "list<f32>" => {
            let items = val
                .as_array()
                .ok_or_else(|| "list<f32> must be array".to_string())?
                .iter()
                .map(|x| {
                    x.as_f64()
                        .map(|f| f as f32)
                        .ok_or_else(|| "list<f32> element must be number".to_string())
                })
                .collect::<Result<Vec<_>, _>>()?;
            Ok(ComponentArg::ListF32(items))
        }
        other => Err(format!("unsupported component arg type `{other}`")),
    }
}

fn scalar_to_json(s: WasmScalar) -> Value {
    match s {
        WasmScalar::I32(v) => json!({"type": "i32", "value": v}),
        WasmScalar::I64(v) => json!({"type": "i64", "value": v}),
        WasmScalar::F32(v) => json!({"type": "f32", "value": v}),
        WasmScalar::F64(v) => json!({"type": "f64", "value": v}),
    }
}

/// Pre-compiled WebAssembly Component Model binary reused across isolated invocations.
#[pyclass(frozen, module = "vectorcompiler._vc_py")]
struct CompiledComponent {
    component: NativeCompiledComponent,
}

#[pymethods]
impl CompiledComponent {
    #[new]
    fn new(py: Python<'_>, component_bytes: &[u8]) -> PyResult<Self> {
        py.allow_threads(|| NativeCompiledComponent::new(component_bytes))
            .map(|component| Self { component })
            .map_err(|err| PyValueError::new_err(format!("Component compilation failed: {err}")))
    }

    /// Instantiate with zero host imports and invoke `export` with typed JSON args.
    #[pyo3(signature = (export, args_json, fuel = 50_000, max_wall_ms = Some(5_000)))]
    fn invoke(
        &self,
        py: Python<'_>,
        export: &str,
        args_json: &str,
        fuel: u64,
        max_wall_ms: Option<u64>,
    ) -> PyResult<String> {
        let raw_args: Vec<Value> = serde_json::from_str(args_json)
            .map_err(|err| PyValueError::new_err(format!("invalid args_json: {err}")))?;
        let parsed: Vec<ComponentArg> = raw_args
            .iter()
            .map(parse_component_arg)
            .collect::<Result<Vec<_>, _>>()
            .map_err(PyValueError::new_err)?;
        let limits = Limits { fuel, max_wall_ms };
        let (scalar, fuel_used) = py
            .allow_threads(|| self.component.invoke(export, &parsed, limits))
            .map_err(|err| PyRuntimeError::new_err(format!("component invoke failed: {err}")))?;
        let out = json!({"ok": true, "result": scalar_to_json(scalar), "fuel_used": fuel_used});
        serde_json::to_string(&out)
            .map_err(|err| PyRuntimeError::new_err(format!("failed to serialize result: {err}")))
    }

    /// Invoke `export` over a JSON array of argument arrays with GIL released.
    #[pyo3(signature = (export, rows_json, fuel = 50_000, max_wall_ms = Some(5_000)))]
    fn invoke_batch(
        &self,
        py: Python<'_>,
        export: &str,
        rows_json: &str,
        fuel: u64,
        max_wall_ms: Option<u64>,
    ) -> PyResult<String> {
        let raw_rows: Vec<Vec<Value>> = serde_json::from_str(rows_json)
            .map_err(|err| PyValueError::new_err(format!("invalid rows_json: {err}")))?;
        let parsed_rows: Vec<Vec<ComponentArg>> = raw_rows
            .iter()
            .map(|row| {
                row.iter()
                    .map(parse_component_arg)
                    .collect::<Result<Vec<_>, _>>()
            })
            .collect::<Result<Vec<_>, _>>()
            .map_err(PyValueError::new_err)?;
        let limits = Limits { fuel, max_wall_ms };
        let results: Vec<Value> = py
            .allow_threads(|| {
                parsed_rows
                    .iter()
                    .enumerate()
                    .map(|(i, args)| {
                        self.component
                            .invoke(export, args, limits)
                            .map(|(s, f)| json!({"ok": true, "result": scalar_to_json(s), "fuel_used": f}))
                            .map_err(|err| PyRuntimeError::new_err(format!("row {i}: {err}")))
                    })
                    .collect::<PyResult<Vec<_>>>()
            })?;
        serde_json::to_string(&results)
            .map_err(|err| PyRuntimeError::new_err(format!("failed to serialize batch: {err}")))
    }

    /// Zero-JSON fast invoke returning `(scalar_value, fuel_used)` directly.
    #[pyo3(signature = (export, args, fuel = 50_000, max_wall_ms = None))]
    fn invoke_fast(
        &self,
        py: Python<'_>,
        export: &str,
        args: Vec<PyObject>,
        fuel: u64,
        max_wall_ms: Option<u64>,
    ) -> PyResult<(PyObject, u64)> {
        let parsed: Vec<ComponentArg> = args
            .iter()
            .map(|o| py_to_component_arg(o.bind(py)))
            .collect::<PyResult<Vec<_>>>()?;
        let limits = Limits { fuel, max_wall_ms };
        let (scalar, used) = py
            .allow_threads(|| self.component.invoke(export, &parsed, limits))
            .map_err(|err| {
                PyRuntimeError::new_err(format!("component invoke_fast failed: {err}"))
            })?;
        Ok((scalar_to_py(py, scalar), used))
    }

    /// Zero-JSON parallel batch invoke returning `[(scalar_value, fuel_used), ...]`.
    #[pyo3(signature = (export, rows, fuel = 50_000, max_wall_ms = None, workers = 0))]
    fn invoke_batch_fast(
        &self,
        py: Python<'_>,
        export: &str,
        rows: Vec<Vec<PyObject>>,
        fuel: u64,
        max_wall_ms: Option<u64>,
        workers: usize,
    ) -> PyResult<Vec<(PyObject, u64)>> {
        let parsed_rows: Vec<Vec<ComponentArg>> = rows
            .iter()
            .map(|row| {
                row.iter()
                    .map(|o| py_to_component_arg(o.bind(py)))
                    .collect::<PyResult<Vec<_>>>()
            })
            .collect::<PyResult<Vec<_>>>()?;
        let limits = Limits { fuel, max_wall_ms };
        let raw = py
            .allow_threads(|| {
                self.component
                    .invoke_batch_parallel(export, &parsed_rows, limits, workers)
            })
            .map_err(|err| {
                PyRuntimeError::new_err(format!("component invoke_batch_fast failed: {err}"))
            })?;
        Ok(raw
            .into_iter()
            .map(|(s, used)| (scalar_to_py(py, s), used))
            .collect())
    }
}

/// Compile once and verify a JSON batch of candidate IR modules across all cases with GIL released.
#[pyfunction]
fn eval_cases_batch(py: Python<'_>, requests_json: &str) -> PyResult<String> {
    let parsed: Vec<Value> = serde_json::from_str(requests_json)
        .map_err(|err| PyValueError::new_err(format!("invalid requests JSON array: {err}")))?;
    let out = py.allow_threads(move || map_batch_parallel(&parsed, 4, eval_single_cases_request));
    serde_json::to_string(&out).map_err(|err| {
        PyRuntimeError::new_err(format!("failed to serialize batch response: {err}"))
    })
}

/// Return MCP protocol versions supported by the linked `vc-manifold` crate.
#[pyfunction]
fn supported_protocols() -> Vec<String> {
    SUPPORTED_PROTOCOLS
        .iter()
        .map(|s| (*s).to_string())
        .collect()
}

/// Return the PyO3 extension ABI version marker.
#[pyfunction]
fn abi_version() -> &'static str {
    "abi3-py310-v2"
}

/// Generate a fresh Ed25519 keypair returning lowercase hex `(signing_seed_hex, verifying_key_hex)`.
#[pyfunction]
fn generate_ed25519_keypair() -> PyResult<(String, String)> {
    vc_verify::generate_ed25519_keypair().map_err(|err| PyRuntimeError::new_err(err.to_string()))
}

/// Sign arbitrary bytes into a canonical `DSSEv1` Ed25519 envelope JSON string.
#[pyfunction]
fn sign_dsse_ed25519(
    payload_type: &str,
    payload: &[u8],
    signing_key_hex: &str,
) -> PyResult<String> {
    let sk = vc_verify::parse_ed25519_signing_key(signing_key_hex)
        .map_err(|err| PyValueError::new_err(err.to_string()))?;
    let env = vc_verify::DsseEnvelope::sign_bytes_ed25519(payload_type, payload, &sk)
        .map_err(|err| PyValueError::new_err(err.to_string()))?;
    serde_json::to_string(&env).map_err(|err| PyRuntimeError::new_err(err.to_string()))
}

/// Strict-verify a `DSSEv1` Ed25519 envelope JSON string and return raw decoded payload bytes.
#[pyfunction]
fn verify_dsse_ed25519<'py>(
    py: Python<'py>,
    envelope_json: &str,
    verifying_key_hex: &str,
    expected_payload_type: &str,
) -> PyResult<Bound<'py, PyBytes>> {
    let env: vc_verify::DsseEnvelope = serde_json::from_str(envelope_json)
        .map_err(|err| PyValueError::new_err(format!("invalid DSSE envelope JSON: {err}")))?;
    let pk = vc_verify::parse_ed25519_verifying_key(verifying_key_hex)
        .map_err(|err| PyValueError::new_err(err.to_string()))?;
    let decoded = env
        .verify_bytes_ed25519(&pk, expected_payload_type)
        .map_err(|err| PyValueError::new_err(err.to_string()))?;
    Ok(PyBytes::new(py, &decoded))
}

#[pymodule]
fn _vc_py(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_function(wrap_pyfunction!(generate_ed25519_keypair, m)?)?;
    m.add_function(wrap_pyfunction!(sign_dsse_ed25519, m)?)?;
    m.add_function(wrap_pyfunction!(verify_dsse_ed25519, m)?)?;
    m.add_function(wrap_pyfunction!(mask_step, m)?)?;
    m.add_function(wrap_pyfunction!(mask_step_batch, m)?)?;
    m.add_function(wrap_pyfunction!(compile_wasm, m)?)?;
    m.add_function(wrap_pyfunction!(compile_component, m)?)?;
    m.add_function(wrap_pyfunction!(execute_wasm, m)?)?;
    m.add_class::<CompiledI32>()?;
    m.add_class::<CompiledWindow>()?;
    m.add_class::<CompiledComponent>()?;
    m.add_class::<CompiledArena>()?;
    m.add_function(wrap_pyfunction!(eval_cases_batch, m)?)?;
    m.add_function(wrap_pyfunction!(supported_protocols, m)?)?;
    m.add_function(wrap_pyfunction!(abi_version, m)?)?;
    Ok(())
}
