//! Direct Wasm execution, e-graph optimization, Z3 equivalence proof, and decompilation ops.

use std::path::Path;

use serde_json::{json, Value};
use vc_ir::decompile::decompile_module;
use vc_lower_wasm::lower_module;
use vc_refine::{canonicalize_module, EGraphConfig};
use vc_smt::{check_equivalence_with_host, equivalence_query_smtlib, CompiledI32Ir};
use vc_verify::{CompileLimits, CompiledModule, Limits, WasmPolicy, WasmScalar};

use super::common::{
    decode_hex_bytes, encode_hex_bytes, load_link_context, load_single_module, parse_lang,
    parse_module_path, parse_module_value, parse_opt_lang, parse_solver, read_bounded_bytes,
};
use super::{OpError, OpOutcome};

pub(crate) fn op_optimize(args: &serde_json::Map<String, Value>) -> Result<OpOutcome, OpError> {
    let module = load_single_module(args, "ir", "ir_path")?;
    let token_vocab = args
        .get("token_vocab")
        .and_then(Value::as_bool)
        .unwrap_or(false);
    let decompile_lang = parse_opt_lang(args.get("decompile").and_then(Value::as_str))?;

    let orig_wasm = lower_module(&module).map_or(0, |w| w.len());
    let rep = canonicalize_module(
        &module,
        EGraphConfig {
            token_vocab_only: token_vocab,
            ..EGraphConfig::default()
        },
    )
    .map_err(|e| OpError::new(format!("optimize failed: {e:#}"), "e-graph canonicalization supports pure scalar i32 IR (including call_import); control flow blocks/floats are not rewritten."))?;
    let opt_wasm = lower_module(&rep.module).map_err(|e| {
        OpError::new(
            format!("Wasm lowering failed: {e:#}"),
            "Optimized module failed lowering.",
        )
    })?;
    let decompiled = match decompile_lang {
        Some(lang) => Some(
            decompile_module(&rep.module, lang)
                .map_err(|e| OpError::new(e.to_string(), "Decompiler error"))?,
        ),
        None => None,
    };

    let mut summary = format!(
        "optimize: instrs {} -> {}, wasm {}B -> {}B (changed={})",
        rep.orig_instrs,
        rep.opt_instrs,
        orig_wasm,
        opt_wasm.len(),
        rep.changed
    );
    if let Some(code) = &decompiled {
        summary.push('\n');
        summary.push_str(code);
    }
    let structured = json!({
        "ok": true,
        "changed": rep.changed,
        "orig_instrs": rep.orig_instrs,
        "opt_instrs": rep.opt_instrs,
        "orig_wasm_bytes": orig_wasm,
        "opt_wasm_bytes": opt_wasm.len(),
        "decompiled": decompiled,
        "module": rep.module,
    });
    Ok(OpOutcome {
        summary,
        structured,
    })
}

pub(crate) fn op_prove_equiv(args: &serde_json::Map<String, Value>) -> Result<OpOutcome, OpError> {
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
                "equivalent": false,
                "proven_formal": false,
                "solver": "smt2",
                "counterexample": Value::Null,
                "cases_checked": Value::Null,
                "smt2": smt,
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
    let structured = json!({
        "equivalent": report.equivalent,
        "proven_formal": report.proven_formal,
        "solver": report.solver,
        "counterexample": report.counterexample,
        "cases_checked": report.cases_checked,
        "smt2": Value::Null,
    });
    Ok(OpOutcome {
        summary,
        structured,
    })
}

pub(crate) fn op_decompile(args: &serde_json::Map<String, Value>) -> Result<OpOutcome, OpError> {
    let mut module = load_single_module(args, "ir", "ir_path")?;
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

pub(crate) fn op_run(args: &serde_json::Map<String, Value>) -> Result<OpOutcome, OpError> {
    let typed_args: Option<Vec<WasmScalar>> = match args.get("typed_args") {
        Some(v) => {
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
            Some(out)
        }
        None => None,
    };

    let arg_vals: Vec<i32> = if typed_args.is_some() {
        Vec::new()
    } else {
        args.get("args")
            .and_then(Value::as_array)
            .ok_or_else(|| OpError::new("missing required `args` (or `typed_args`) array", "Provide `args` as an array of i32 integers matching the function arity, e.g. `[40, 2]`."))?
            .iter()
            .map(|v| {
                v.as_i64()
                    .and_then(|n| i32::try_from(n).ok())
                    .ok_or_else(|| OpError::new(format!("invalid i32 argument `{v}`"), "All entries in `args` must fit in signed 32-bit integer range."))
            })
            .collect::<Result<Vec<i32>, OpError>>()?
    };

    let export = args.get("export").and_then(Value::as_str).unwrap_or("run");
    let fuel = args
        .get("fuel")
        .and_then(Value::as_u64)
        .unwrap_or(50_000)
        .max(1);
    let wall_ms = args.get("wall_ms").and_then(Value::as_u64);
    let expect = args
        .get("expect")
        .and_then(Value::as_i64)
        .and_then(|n| i32::try_from(n).ok());
    let link_builtin = args
        .get("link_builtin")
        .and_then(Value::as_bool)
        .unwrap_or(false);
    let link_table = args.get("link_table").and_then(Value::as_str);
    let want_trace = args.get("trace").and_then(Value::as_bool).unwrap_or(false);
    let memory_hex = args.get("memory_hex").and_then(Value::as_str);
    let init_mem = match memory_hex {
        Some(h) => Some(decode_hex_bytes(h)?),
        None => None,
    };

    let (parsed_module, wasm_bytes) = match (
        args.get("ir"),
        args.get("ir_path").and_then(Value::as_str),
        args.get("wasm_path").and_then(Value::as_str),
    ) {
        (Some(v), _, _) => {
            let m = parse_module_value(v)?;
            let w = lower_module(&m)
                .map_err(|e| OpError::new(format!("lower failed: {e:#}"), "Check IR validity."))?;
            (Some(m), w)
        }
        (None, Some(p), _) => {
            let m = parse_module_path(p)?;
            let w = lower_module(&m).map_err(|e| {
                OpError::new(format!("lower failed: {e:#}"), "Check IR file validity.")
            })?;
            (Some(m), w)
        }
        (None, None, Some(wpath)) => (None, read_bounded_bytes(Path::new(wpath))?),
        (None, None, None) => {
            return Err(OpError::new(
                "missing module input",
                "Supply one of `ir` (inline JSON object), `ir_path` (.vcir file), or `wasm_path` (.wasm file).",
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

    let (got_scalar, fuel_used, memory_out_hex) = if let Some(ref sargs) = typed_args {
        if init_mem.is_some() {
            return Err(OpError::new(
                "`typed_args` cannot be combined with `memory_hex` yet",
                "Use `args` with `memory_hex`.",
            ));
        }
        let val = if let Some(ref reg) = reg_opt {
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
        (val, None, None)
    } else if let Some(ref mem_in) = init_mem {
        let (val, mem_out) = compiled
            .invoke_i32_with_memory(export, &arg_vals, mem_in, limits, reg_opt.as_ref())
            .map_err(|e| {
                OpError::new(
                    format!("Wasm memory execution failed: {e:#}"),
                    "Check memory bounds, `export` name, or increase `fuel`.",
                )
            })?;
        let out_len = mem_in.len().max(64).min(mem_out.len());
        (
            WasmScalar::I32(val),
            None,
            Some(encode_hex_bytes(&mem_out[..out_len])),
        )
    } else {
        let (val, used) = compiled
            .invoke_i32_return_with_fuel_used(export, &arg_vals, limits, reg_opt.as_ref())
            .map_err(|e| {
                OpError::new(
                    format!("Wasm execution failed: {e:#}"),
                    "Check `export` name, `args` arity, or increase `fuel`.",
                )
            })?;
        (WasmScalar::I32(val), Some(used), None)
    };

    let trace_val = if want_trace {
        let mod_ref = parsed_module.as_ref().ok_or_else(|| {
            OpError::new(
                "`trace: true` requires `ir` or `ir_path`",
                "Pass Program IR (`ir` or `ir_path`), or omit `trace: true` for raw `.wasm` execution.",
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
            .eval_trace(&arg_vals, reg_opt.as_ref().map(|_| &host_cb as _))
            .map_err(|e| OpError::new(format!("eval_trace failed: {e:#}"), "Check inputs."))?;
        Some(serde_json::to_value(steps).unwrap_or(Value::Null))
    } else {
        None
    };

    let got_i32 = match got_scalar {
        WasmScalar::I32(v) => Some(v),
        _ => None,
    };
    let scalar_json = match got_scalar {
        WasmScalar::I32(v) => json!({"type": "i32", "value": v}),
        WasmScalar::I64(v) => json!({"type": "i64", "value": v}),
        WasmScalar::F32(v) => json!({"type": "f32", "value": v}),
        WasmScalar::F64(v) => json!({"type": "f64", "value": v}),
    };
    let scalar_display = match got_scalar {
        WasmScalar::I32(v) => v.to_string(),
        WasmScalar::I64(v) => format!("{v}i64"),
        WasmScalar::F32(v) => format!("{v}"),
        WasmScalar::F64(v) => format!("{v}"),
    };

    let matched_expect = expect.and_then(|e| got_i32.map(|g| g == e));
    if let Some(exp) = expect {
        if matched_expect == Some(false) {
            return Err(OpError::new(
                format!("execution returned {scalar_display}, expected {exp}"),
                "Inspect inputs or use `manifold_prove_equiv` / `manifold_synth` to diagnose mismatch.",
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
            "memory_out_hex": memory_out_hex,
        }),
    })
}
