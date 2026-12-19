//! Direct Wasm execution, e-graph optimization, Z3 equivalence proof, and decompilation ops.

use std::path::Path;

use serde_json::{json, Value};
use vc_ir::decompile::decompile_module;
use vc_lower_wasm::{lift_wasm_function, lower_module};
use vc_refine::{canonicalize_module, EGraphConfig};
use vc_smt::{
    check_equivalence_with_host, diff_trace_against_predicted, equivalence_query_smtlib,
    CompiledI32Ir,
};
use vc_verify::{
    verify_receipt_path, CompileLimits, CompiledModule, HostRegistry, Limits, MemoryReadOffset,
    WasmPolicy, WasmScalar,
};

use super::common::{
    decode_hex_bytes, encode_hex_bytes, load_link_context, load_single_module, parse_lang,
    parse_module_path, parse_module_value, parse_solver, read_bounded_bytes,
    write_verification_receipt,
};
use super::{OpError, OpOutcome};

pub(crate) fn op_verify(args: &serde_json::Map<String, Value>) -> Result<OpOutcome, OpError> {
    if let Some(rec_path) = args.get("receipt_path").and_then(Value::as_str) {
        let key_path = args.get("key_file").and_then(Value::as_str).map(Path::new);
        let public_key = args.get("public_key").and_then(Value::as_str);
        let wasm_bytes = match args.get("wasm_path").and_then(Value::as_str) {
            Some(wp) => Some(read_bounded_bytes(Path::new(wp))?),
            None => None,
        };
        let (rec, scheme, digest_or_sig) =
            verify_receipt_path(Path::new(rec_path), key_path, public_key, wasm_bytes.as_deref())
                .map_err(|e| {
                    OpError::new(
                        format!("receipt verification failed: {e:#}"),
                        "Ensure `.vcreceipt.json`, optional `.wasm`, and matching HMAC key or Ed25519 `public_key` match cleanly.",
                    )
                })?;
        let summary = format!(
            "VERIFIED receipt={} scheme={} wasm={} equiv={:?}",
            rec_path,
            scheme,
            &rec.wasm_sha256[..12.min(rec.wasm_sha256.len())],
            rec.formal_equivalent
        );
        return Ok(OpOutcome {
            summary,
            structured: json!({
                "ok": true,
                "mode": "receipt",
                "signature_scheme": scheme,
                "equivalent": Value::Null,
                "proven_formal": rec.formal_equivalent,
                "solver": rec.solver,
                "counterexample": Value::Null,
                "cases_checked": Value::Null,
                "smt2": Value::Null,
                "receipt_digest": digest_or_sig,
                "schema_version": rec.schema_version,
                "wasm_sha256": rec.wasm_sha256,
                "ir_sha256": rec.ir_sha256,
                "formal_equivalent": rec.formal_equivalent,
                "hmac_sha256": rec.hmac_sha256,
            }),
        });
    }

    let spec_mod = load_single_module(args, "spec_ir", "spec_ir_path")?;
    let cand_mod = load_single_module(args, "cand_ir", "cand_ir_path")?;
    let solver = parse_solver(args.get("solver").and_then(Value::as_str))?;
    let emit_smt2 = args
        .get("emit_smt2")
        .and_then(Value::as_bool)
        .unwrap_or(false);
    let link_builtin = args
        .get("link_builtin")
        .and_then(Value::as_bool)
        .unwrap_or(false);
    let link_table = args.get("link_table").and_then(Value::as_str);

    if emit_smt2 {
        let smt = equivalence_query_smtlib(&spec_mod, &cand_mod).map_err(|e| {
            OpError::new(
                format!("SMT lowering failed: {e:#}"),
                "Ensure both modules share identical signatures and use supported i32/call_import ops.",
            )
        })?;
        return Ok(OpOutcome {
            summary: smt.clone(),
            structured: json!({
                "ok": true,
                "mode": "smt2",
                "equivalent": false,
                "proven_formal": false,
                "solver": "smt2",
                "counterexample": Value::Null,
                "cases_checked": Value::Null,
                "smt2": smt,
                "receipt_digest": Value::Null,
                "schema_version": Value::Null,
                "wasm_sha256": Value::Null,
                "ir_sha256": Value::Null,
                "formal_equivalent": Value::Null,
                "hmac_sha256": Value::Null,
            }),
        });
    }

    let report = if link_builtin || link_table.is_some() {
        let (_tbl, reg) = load_link_context(link_table.map(Path::new), link_builtin, None, 50_000)
            .map_err(|e| {
                OpError::new(
                    format!("link context failed: {e:#}"),
                    "Check link_table path.",
                )
            })?;
        let host_eval = |m: &str, n: &str, a: &[i32]| reg.invoke_i32(m, n, a);
        check_equivalence_with_host(&spec_mod, &cand_mod, solver, Some(&host_eval))
    } else {
        check_equivalence_with_host(&spec_mod, &cand_mod, solver, None)
    }
    .map_err(|e| {
        OpError::new(
            format!("equivalence check failed: {e:#}"),
            "Ensure signatures match. If modules use `call_import` and you want counterexample confirmation/fuzzing, pass `link_builtin: true` or `link_table`.",
        )
    })?;

    let summary = if report.equivalent {
        format!(
            "EQUIVALENT (solver={}, formal={})",
            report.solver, report.proven_formal
        )
    } else if let Some(cx) = &report.counterexample {
        format!(
            "NOT EQUIVALENT (solver={}): args={:?} spec={} candidate={}",
            report.solver, cx.args, cx.spec_output, cx.candidate_output
        )
    } else {
        format!("NOT EQUIVALENT (solver={})", report.solver)
    };
    let receipt_digest = if let Some(out_path) = args.get("receipt_out").and_then(Value::as_str) {
        let wasm = lower_module(&cand_mod).map_err(|e| {
            OpError::new(
                format!("lower candidate IR for receipt failed: {e:#}"),
                "Ensure candidate IR lowers to Wasm.",
            )
        })?;
        let total = report.cases_checked.unwrap_or(1);
        let passed = if report.equivalent { total } else { 0 };
        write_verification_receipt(
            Some(out_path),
            &wasm,
            &cand_mod,
            Some(&spec_mod),
            Some(report.equivalent),
            Some(&report.solver),
            passed,
            total,
            50_000,
            args.get("signing_key_file").and_then(Value::as_str),
        )?
    } else {
        None
    };

    let structured = json!({
        "ok": true,
        "mode": "equivalence",
        "equivalent": report.equivalent,
        "proven_formal": report.proven_formal,
        "solver": report.solver,
        "counterexample": report.counterexample,
        "cases_checked": report.cases_checked,
        "smt2": Value::Null,
        "receipt_digest": receipt_digest,
        "schema_version": Value::Null,
        "wasm_sha256": Value::Null,
        "ir_sha256": Value::Null,
        "formal_equivalent": report.equivalent,
        "hmac_sha256": Value::Null,
    });
    Ok(OpOutcome {
        summary,
        structured,
    })
}

pub(crate) fn op_decompile(args: &serde_json::Map<String, Value>) -> Result<OpOutcome, OpError> {
    let mut module = if let Some(wp) = args.get("wasm_path").and_then(Value::as_str) {
        let bytes = read_bounded_bytes(Path::new(wp))?;
        let export_opt = args.get("export").and_then(Value::as_str);
        lift_wasm_function(&bytes, export_opt).map_err(|e| {
            OpError::new(
                format!("lift `.wasm` `{wp}` failed: {e:#}"),
                "Ensure the core Wasm export uses supported instructions.",
            )
        })?
    } else {
        load_single_module(args, "ir", "ir_path")?
    };
    let lang_str = args.get("lang").and_then(Value::as_str).unwrap_or("rust");
    let lang = parse_lang(lang_str)?;
    let optimize = args
        .get("optimize")
        .and_then(Value::as_bool)
        .unwrap_or(true);
    if optimize {
        if let Ok(rep) = canonicalize_module(&module, EGraphConfig::default()) {
            module = rep.module;
        }
    }
    let code = decompile_module(&module, lang).map_err(|e| {
        OpError::new(
            format!("decompile failed: {e}"),
            "Ensure the module is valid Program IR v2 with i32 parameters and result.",
        )
    })?;
    Ok(OpOutcome {
        summary: code.clone(),
        structured: json!({
            "ok": true,
            "lang": lang_str.to_ascii_lowercase(),
            "optimized": optimize,
            "code": code,
        }),
    })
}

fn parse_typed_args_value(v: &Value) -> Result<Vec<WasmScalar>, OpError> {
    let arr = v.as_array().ok_or_else(|| {
        OpError::new(
            "`typed_args` must be an array",
            "Pass `[{\"type\":\"i64\",\"value\":123}]`.",
        )
    })?;
    let mut out = Vec::with_capacity(arr.len());
    for item in arr {
        let ty = item.get("type").and_then(Value::as_str).unwrap_or("i32");
        let val = item.get("value").ok_or_else(|| {
            OpError::new("`typed_args` element missing `value`", "Include `value`.")
        })?;
        let scalar = match ty {
            "i32" => WasmScalar::I32(
                val.as_i64()
                    .and_then(|n| i32::try_from(n).ok())
                    .ok_or_else(|| OpError::new("invalid i32 typed arg", "Use i32."))?,
            ),
            "i64" => WasmScalar::I64(
                val.as_i64()
                    .ok_or_else(|| OpError::new("invalid i64 typed arg", "Use i64."))?,
            ),
            "f32" => WasmScalar::F32(
                val.as_f64()
                    .map(|f| f as f32)
                    .ok_or_else(|| OpError::new("invalid f32 typed arg", "Use number."))?,
            ),
            "f64" => WasmScalar::F64(
                val.as_f64()
                    .ok_or_else(|| OpError::new("invalid f64 typed arg", "Use number."))?,
            ),
            other => {
                return Err(OpError::new(
                    format!("unsupported scalar type `{other}`"),
                    "Use `i32`, `i64`, `f32`, or `f64`.",
                ));
            }
        };
        out.push(scalar);
    }
    Ok(out)
}

fn parse_i32_args_value(v: &Value) -> Result<Vec<i32>, OpError> {
    v.as_array()
        .ok_or_else(|| {
            OpError::new(
                "missing required `args` (or `typed_args`) array",
                "Provide `args` as an array of i32 integers matching the function arity, e.g. `[40, 2]`.",
            )
        })?
        .iter()
        .map(|item| {
            item.as_i64()
                .and_then(|n| i32::try_from(n).ok())
                .ok_or_else(|| {
                    OpError::new(
                        format!("invalid i32 argument `{item}`"),
                        "All entries in `args` must fit in signed 32-bit integer range.",
                    )
                })
        })
        .collect()
}

struct RunCaseSpec {
    typed_args: Option<Vec<WasmScalar>>,
    arg_vals: Vec<i32>,
    expect: Option<i32>,
}

fn parse_run_case(
    typed_val: Option<&Value>,
    args_val: Option<&Value>,
    expect_val: Option<&Value>,
) -> Result<RunCaseSpec, OpError> {
    let typed_args = match typed_val {
        Some(v) => Some(parse_typed_args_value(v)?),
        None => None,
    };
    let arg_vals = if typed_args.is_some() {
        Vec::new()
    } else {
        let v = args_val.ok_or_else(|| {
            OpError::new(
                "missing required `args` (or `typed_args`) array",
                "Provide `args` as an array of i32 integers matching the function arity, e.g. `[40, 2]`.",
            )
        })?;
        parse_i32_args_value(v)?
    };
    let expect = expect_val
        .and_then(Value::as_i64)
        .and_then(|n| i32::try_from(n).ok());
    Ok(RunCaseSpec {
        typed_args,
        arg_vals,
        expect,
    })
}

fn scalar_i32_value(scalar: &WasmScalar) -> Option<i32> {
    match scalar {
        WasmScalar::I32(v) => Some(*v),
        _ => None,
    }
}

fn scalar_to_json(scalar: &WasmScalar) -> Value {
    match scalar {
        WasmScalar::I32(v) => json!({"type": "i32", "value": v}),
        WasmScalar::I64(v) => json!({"type": "i64", "value": v}),
        WasmScalar::F32(v) => json!({"type": "f32", "value": v}),
        WasmScalar::F64(v) => json!({"type": "f64", "value": v}),
    }
}

fn scalar_to_display(scalar: &WasmScalar) -> String {
    match scalar {
        WasmScalar::I32(v) => v.to_string(),
        WasmScalar::I64(v) => format!("{v}i64"),
        WasmScalar::F32(v) => format!("{v}"),
        WasmScalar::F64(v) => format!("{v}"),
    }
}

type ExecuteCaseOutput = (WasmScalar, Option<u64>, Option<String>, Vec<u8>);

#[allow(clippy::too_many_arguments)]
fn execute_case(
    compiled: &CompiledModule,
    export: &str,
    spec: &RunCaseSpec,
    init_mem: Option<&[u8]>,
    read_offset: MemoryReadOffset,
    read_mem_len: usize,
    limits: Limits,
    reg_opt: Option<&HostRegistry>,
) -> Result<ExecuteCaseOutput, OpError> {
    if init_mem.is_some() || compiled.has_memory() {
        let mem_in = init_mem.unwrap_or(&[]);
        let sargs: Vec<WasmScalar> = match spec.typed_args {
            Some(ref v) => v.clone(),
            None => spec.arg_vals.iter().copied().map(WasmScalar::I32).collect(),
        };
        let (val, used, mem_out) = compiled
            .invoke_scalar_with_memory_readback_at(
                export,
                &sargs,
                mem_in,
                read_offset,
                read_mem_len,
                limits,
                reg_opt,
            )
            .map_err(|e| {
                OpError::new(
                    format!("Wasm memory execution failed: {e:#}"),
                    "Check memory bounds, `export` name, or increase `fuel`.",
                )
            })?;
        let out_len = match read_offset {
            MemoryReadOffset::Fixed(0) => mem_in.len().max(read_mem_len).min(mem_out.len()),
            _ => mem_out.len(),
        };
        Ok((
            val,
            Some(used),
            Some(encode_hex_bytes(&mem_out[..out_len])),
            mem_out,
        ))
    } else if let Some(ref sargs) = spec.typed_args {
        let val = if let Some(reg) = reg_opt {
            compiled.invoke_scalar_return_with_host(export, sargs, limits, reg)
        } else {
            compiled.invoke_scalar_return(export, sargs, limits)
        }
        .map_err(|e| {
            OpError::new(
                format!("typed Wasm execution failed: {e:#}"),
                "Check `typed_args` types matching function signature.",
            )
        })?;
        Ok((val, None, None, Vec::new()))
    } else {
        let (val, used) = compiled
            .invoke_i32_return_with_fuel_used(export, &spec.arg_vals, limits, reg_opt)
            .map_err(|e| {
                OpError::new(
                    format!("Wasm execution failed: {e:#}"),
                    "Check `export` name, `args` arity, or increase `fuel`.",
                )
            })?;
        Ok((WasmScalar::I32(val), Some(used), None, Vec::new()))
    }
}

pub(crate) fn op_run(args: &serde_json::Map<String, Value>) -> Result<OpOutcome, OpError> {
    let default_expect = args
        .get("expect")
        .and_then(Value::as_i64)
        .and_then(|n| i32::try_from(n).ok());

    let batch_cases: Option<Vec<RunCaseSpec>> = match args.get("cases") {
        Some(v) => {
            let arr = v.as_array().ok_or_else(|| {
                OpError::new(
                    "`cases` must be a non-empty array",
                    "Pass `cases` as `[{\"args\":[...],\"expect_i32\":...}]`.",
                )
            })?;
            if arr.is_empty() {
                return Err(OpError::new(
                    "`cases` must be non-empty",
                    "Provide at least one case or omit `cases` and pass `args`.",
                ));
            }
            let mut specs = Vec::with_capacity(arr.len());
            for item in arr {
                let mut spec = parse_run_case(
                    item.get("typed_args"),
                    item.get("args"),
                    item.get("expect_i32"),
                )?;
                if spec.expect.is_none() {
                    spec.expect = default_expect;
                }
                specs.push(spec);
            }
            Some(specs)
        }
        None => None,
    };

    let single_case = if batch_cases.is_none() {
        Some(parse_run_case(
            args.get("typed_args"),
            args.get("args"),
            args.get("expect"),
        )?)
    } else {
        None
    };

    let export = args.get("export").and_then(Value::as_str).unwrap_or("run");
    let fuel = args
        .get("fuel")
        .and_then(Value::as_u64)
        .unwrap_or(50_000)
        .max(1);
    let wall_ms = args.get("wall_ms").and_then(Value::as_u64);
    let link_builtin = args
        .get("link_builtin")
        .and_then(Value::as_bool)
        .unwrap_or(false);
    let link_table = args.get("link_table").and_then(Value::as_str);
    let want_trace = args.get("trace").and_then(Value::as_bool).unwrap_or(false);
    let predict_trace: Option<Vec<Option<i32>>> = match args.get("predict_trace") {
        Some(v) => {
            let arr = v.as_array().ok_or_else(|| {
                OpError::new(
                    "`predict_trace` must be an array",
                    "Pass integers or `null` wildcards, e.g. `[6, null, 13]`.",
                )
            })?;
            let mut out = Vec::with_capacity(arr.len());
            for item in arr {
                if item.is_null() {
                    out.push(None);
                } else {
                    let n = item
                        .as_i64()
                        .and_then(|x| i32::try_from(x).ok())
                        .ok_or_else(|| {
                            OpError::new(
                                format!("invalid `predict_trace` entry `{item}`"),
                                "Entries must be 32-bit signed integers or `null`.",
                            )
                        })?;
                    out.push(Some(n));
                }
            }
            Some(out)
        }
        None => None,
    };
    let memory_hex = args.get("memory_hex").and_then(Value::as_str);
    let init_mem = match memory_hex {
        Some(h) => Some(decode_hex_bytes(h)?),
        None => None,
    };
    let expect_mem = match args.get("expect_memory_hex").and_then(Value::as_str) {
        Some(h) => Some(decode_hex_bytes(h)?),
        None => None,
    };
    let read_offset = match args.get("read_memory_offset") {
        None | Some(Value::Null) => MemoryReadOffset::Fixed(0),
        Some(Value::String(s)) if s == "result" => MemoryReadOffset::FromResultI32,
        Some(Value::Number(n)) => {
            let Some(u) = n.as_u64() else {
                return Err(OpError::new(
                    format!("invalid `read_memory_offset` integer `{n}`"),
                    "Pass a non-negative integer offset or `\"result\"`.",
                ));
            };
            MemoryReadOffset::Fixed(u as usize)
        }
        Some(other) => {
            return Err(OpError::new(
                format!("invalid `read_memory_offset` value `{other}`"),
                "Pass a non-negative integer offset or `\"result\"`.",
            ));
        }
    };
    let read_mem_len = args
        .get("read_memory_len")
        .and_then(Value::as_u64)
        .map_or_else(
            || expect_mem.as_ref().map_or(64, Vec::len).max(64),
            |n| (n as usize).clamp(1, 65_536),
        );

    let (parsed_module, wasm_bytes) = match (
        args.get("ir"),
        args.get("ir_path").and_then(Value::as_str),
        args.get("ir_tokens").and_then(Value::as_str),
        args.get("wasm_path").and_then(Value::as_str),
    ) {
        (Some(v), _, _, _) => {
            let m = parse_module_value(v)?;
            let w = lower_module(&m)
                .map_err(|e| OpError::new(format!("lower failed: {e:#}"), "Check IR validity."))?;
            (Some(m), w)
        }
        (None, Some(p), _, _) => {
            let m = parse_module_path(p)?;
            let w = lower_module(&m).map_err(|e| {
                OpError::new(format!("lower failed: {e:#}"), "Check IR file validity.")
            })?;
            (Some(m), w)
        }
        (None, None, Some(toks), _) => {
            let np = args
                .get("num_params")
                .and_then(Value::as_u64)
                .map(|n| n as usize)
                .or_else(|| {
                    single_case
                        .as_ref()
                        .filter(|c| c.typed_args.is_none())
                        .map(|c| c.arg_vals.len())
                })
                .or_else(|| {
                    batch_cases
                        .as_ref()
                        .and_then(|v| v.first())
                        .filter(|c| c.typed_args.is_none())
                        .map(|c| c.arg_vals.len())
                })
                .unwrap_or_else(|| vc_ir::infer_shorthand_num_params(toks));
            let m = vc_ir::parse_token_shorthand(toks, np).map_err(|e| {
                OpError::new(
                    format!("invalid `ir_tokens` shorthand: {e}"),
                    "Use space/comma-separated VOCAB_NAMES or aliases like `arg0 arg1 add ret`.",
                )
            })?;
            let w = lower_module(&m).map_err(|e| {
                OpError::new(format!("lower failed: {e:#}"), "Check token IR validity.")
            })?;
            (Some(m), w)
        }
        (None, None, None, Some(wpath)) => (None, read_bounded_bytes(Path::new(wpath))?),
        (None, None, None, None) => {
            return Err(OpError::new(
                "missing module input",
                "Supply one of `ir` (inline JSON object), `ir_path` (.vcir file), `ir_tokens` (shorthand), or `wasm_path` (.wasm file).",
            ));
        }
    };

    let allow_memory = init_mem.is_some()
        || parsed_module
            .as_ref()
            .is_some_and(|m| m.memory_pages.is_some());
    let allow_imports = link_builtin || link_table.is_some();
    let limits = Limits {
        fuel,
        max_wall_ms: wall_ms,
    };

    let reg_opt = if allow_imports {
        let (_tbl, reg) = load_link_context(link_table.map(Path::new), link_builtin, None, fuel)
            .map_err(|e| {
                OpError::new(
                    format!("host link failed: {e:#}"),
                    "Verify `link_table` or `link_builtin`.",
                )
            })?;
        Some(reg)
    } else {
        None
    };

    let policy = WasmPolicy {
        allow_imports,
        allow_memory,
        allow_tables: false,
    };
    let compiled = if let Some(ref reg) = reg_opt {
        CompiledModule::new_with_host(&wasm_bytes, policy, CompileLimits::default(), reg)
    } else {
        CompiledModule::new_with_policy(&wasm_bytes, policy, CompileLimits::default())
    }
    .map_err(|e| {
        OpError::new(
            format!("Wasm compile/policy failed: {e:#}"),
            "Check Wasm policy or supply `link_builtin: true`, `link_table`, or `memory_hex`.",
        )
    })?;

    let trace_args = match (&single_case, &batch_cases) {
        (Some(sc), _) => &sc.arg_vals,
        (None, Some(bc)) => &bc[0].arg_vals,
        (None, None) => {
            return Err(OpError::new(
                "missing execution inputs",
                "Supply `args`, `typed_args`, or `cases`.",
            ));
        }
    };

    let (trace_val, first_divergence) = if want_trace || predict_trace.is_some() {
        let mod_ref = parsed_module.as_ref().ok_or_else(|| {
            OpError::new(
                "`trace` / `predict_trace` requires `ir` or `ir_path`",
                "Pass Program IR (`ir` or `ir_path`), or omit trace options for raw `.wasm` execution.",
            )
        })?;
        let ir = CompiledI32Ir::new(mod_ref).map_err(|e| {
            OpError::new(
                format!("trace evaluator unsupported for module: {e:#}"),
                "Trace mode supports scalar i32 IR modules without linear memory/loops.",
            )
        })?;
        let host_cb = |m: &str, n: &str, cargs: &[i32]| {
            let Some(ref r) = reg_opt else {
                anyhow::bail!("missing host registry");
            };
            r.invoke_i32(m, n, cargs)
        };
        let (_, steps) = ir
            .eval_trace(trace_args, reg_opt.as_ref().map(|_| &host_cb as _))
            .map_err(|e| OpError::new(format!("eval_trace failed: {e:#}"), "Check inputs."))?;
        let div = predict_trace
            .as_deref()
            .and_then(|pred| diff_trace_against_predicted(&steps, pred))
            .map(|d| serde_json::to_value(d).unwrap_or(Value::Null));
        let tr = if want_trace {
            Some(serde_json::to_value(steps).unwrap_or(Value::Null))
        } else {
            None
        };
        (tr, div)
    } else {
        (None, None)
    };

    if let Some(specs) = batch_cases {
        let total = specs.len();
        let mut passed = 0usize;
        let mut any_expect = false;
        let mut all_matched = true;
        let mut batch_results = Vec::with_capacity(total);
        let mut first_scalar = WasmScalar::I32(0);
        let mut first_fuel = None;
        let mut first_mem_hex = None;

        for (index, spec) in specs.iter().enumerate() {
            let (got_scalar, fuel_used, memory_out_hex, raw_mem_out) = execute_case(
                &compiled,
                export,
                spec,
                init_mem.as_deref(),
                read_offset,
                read_mem_len,
                limits,
                reg_opt.as_ref(),
            )?;
            let mem_ok = expect_mem.as_ref().is_none_or(|exp| {
                raw_mem_out.len() >= exp.len() && &raw_mem_out[..exp.len()] == exp.as_slice()
            });
            let got_i32 = scalar_i32_value(&got_scalar);
            let scalar_json = scalar_to_json(&got_scalar);
            let matched = spec
                .expect
                .and_then(|e| got_i32.map(|g| g == e && mem_ok))
                .or_else(|| expect_mem.as_ref().map(|_| mem_ok));
            if spec.expect.is_some() || expect_mem.is_some() {
                any_expect = true;
                if matched != Some(true) {
                    all_matched = false;
                }
            }
            let case_ok = matched.unwrap_or(true);
            if case_ok {
                passed += 1;
            }
            if index == 0 {
                first_scalar = got_scalar.clone();
                first_fuel = fuel_used;
                first_mem_hex.clone_from(&memory_out_hex);
            }
            batch_results.push(json!({
                "index": index,
                "ok": case_ok,
                "result_i32": got_i32,
                "result_scalar": scalar_json,
                "matched_expect": matched,
                "fuel_used": fuel_used,
                "memory_out_hex": memory_out_hex,
            }));
        }

        let all_ok = passed == total;
        let summary = format!(
            "batch {passed}/{total} cases ok; first={}{}",
            scalar_to_display(&first_scalar),
            first_fuel
                .map(|u| format!(" (fuel={u})"))
                .unwrap_or_default()
        );
        return Ok(OpOutcome {
            summary,
            structured: json!({
                "ok": all_ok,
                "result_i32": scalar_i32_value(&first_scalar),
                "result_scalar": scalar_to_json(&first_scalar),
                "matched_expect": if any_expect { Some(all_matched) } else { None },
                "wasm_bytes": wasm_bytes.len(),
                "fuel_used": first_fuel,
                "trace": trace_val,
                "first_divergence": first_divergence,
                "memory_out_hex": first_mem_hex,
                "batch_results": batch_results,
                "cases_passed": passed,
                "cases_total": total,
            }),
        });
    }

    let spec = single_case.ok_or_else(|| {
        OpError::new(
            "missing execution inputs",
            "Supply `args`, `typed_args`, or `cases`.",
        )
    })?;
    let (got_scalar, fuel_used, memory_out_hex, raw_mem_out) = execute_case(
        &compiled,
        export,
        &spec,
        init_mem.as_deref(),
        read_offset,
        read_mem_len,
        limits,
        reg_opt.as_ref(),
    )?;

    let got_i32 = scalar_i32_value(&got_scalar);
    let scalar_json = scalar_to_json(&got_scalar);
    let scalar_display = scalar_to_display(&got_scalar);
    let mem_ok = expect_mem.as_ref().is_none_or(|exp| {
        raw_mem_out.len() >= exp.len() && &raw_mem_out[..exp.len()] == exp.as_slice()
    });
    if let Some(ref exp_bytes) = expect_mem {
        if !mem_ok {
            return Err(OpError::new(
                format!(
                    "linear memory prefix mismatch: expected {} byte(s) ({}), got {}",
                    exp_bytes.len(),
                    encode_hex_bytes(exp_bytes),
                    memory_out_hex.as_deref().unwrap_or("<none>")
                ),
                "Inspect linear memory offsets or increase `read_memory_len`.",
            ));
        }
    }

    let matched_expect = match (spec.expect, expect_mem.as_ref()) {
        (Some(e), _) => got_i32.map(|g| g == e && mem_ok),
        (None, Some(_)) => Some(mem_ok),
        (None, None) => None,
    };
    if let Some(exp) = spec.expect {
        if matched_expect == Some(false) {
            return Err(OpError::new(
                format!("execution returned {scalar_display}, expected {exp}"),
                "Inspect inputs or use `manifold_verify` / `manifold_synth` to diagnose mismatch.",
            ));
        }
    }

    Ok(OpOutcome {
        summary: format!(
            "{scalar_display}{}",
            fuel_used
                .map(|u| format!(" (fuel={u})"))
                .unwrap_or_default()
        ),
        structured: json!({
            "ok": true,
            "result_i32": got_i32,
            "result_scalar": scalar_json,
            "matched_expect": matched_expect,
            "wasm_bytes": wasm_bytes.len(),
            "fuel_used": fuel_used,
            "trace": trace_val,
            "first_divergence": first_divergence,
            "memory_out_hex": memory_out_hex,
            "batch_results": Value::Null,
            "cases_passed": Value::Null,
            "cases_total": Value::Null,
        }),
    })
}
