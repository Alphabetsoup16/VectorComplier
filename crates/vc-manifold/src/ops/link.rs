//! Latent Dynamic Linking (`manifold_link`) and full-pipeline Wasm superoptimization (`manifold_superopt`).

use std::fs;
use std::path::Path;

use base64::{engine::general_purpose::STANDARD as BASE64_STD, Engine as _};
use serde_json::{json, Value};
use vc_ir::decompile::decompile_module;
use vc_ir::{apply_cas_patch, IrPatch, ValType};
use vc_link::{
    compose_verified_dag, emit_host_binding, emit_wit_for_module, index_builtin_packs,
    index_wasm_library, index_wit_file, mine_verified_library, search_behavioral,
    search_complementary_semantic, search_semantic, synthesize_module_plan, DagComposeSpec,
    HostLang, LatentSymbolTable, ModulePlan, SideEffectClass,
};
use vc_lower_wasm::{
    emit_gpu_shader, lift_wasm_function, lower_component, lower_module, lower_module_simd,
    GpuTarget,
};
use vc_refine::{superoptimize_module, EGraphConfig};
use vc_smt::check_equivalence_with_host;
use vc_verify::{
    sha256_hex, CompileLimits, CompiledComponent, CompiledModule, ComponentArg, Limits, WasmPolicy,
    WasmScalar,
};

use super::common::{
    ir_err, load_link_context_cached, load_single_module, parse_inline_io, parse_module_path,
    parse_module_value, parse_opt_lang, parse_solver, read_bounded_bytes,
    write_verification_receipt,
};
use super::{ManifoldEngine, OpError, OpOutcome};

impl ManifoldEngine {
    pub(crate) fn op_link(
        &self,
        args: &serde_json::Map<String, Value>,
    ) -> Result<OpOutcome, OpError> {
        let action = args.get("action").and_then(Value::as_str).ok_or_else(|| {
            OpError::new(
                "missing required `action`",
                "Use `action`: `list_builtin`, `search`, or `index`.",
            )
        })?;
        let enc = self.load_typed_encoder();

        match action {
            "list_builtin" => {
                let table = if let Some(cached) = self.cached_builtin_table() {
                    cached.clone()
                } else {
                    let mut t = LatentSymbolTable::new();
                    index_builtin_packs(&mut t, None).map_err(|e| {
                        OpError::new(e.to_string(), "Failed to inspect builtin registry.")
                    })?;
                    t
                };
                let n = table.symbols.len();
                let compact: Vec<Value> = table
                    .symbols
                    .iter()
                    .map(|s| {
                        json!({
                            "module": s.module,
                            "name": s.name,
                            "params": s.sig.params.len(),
                            "doc": s.doc,
                        })
                    })
                    .collect();
                let summary_lines: Vec<String> = table
                    .symbols
                    .iter()
                    .map(|s| format!("{}({}) — {}", s.qualified_name(), s.sig.params.len(), s.doc))
                    .collect();
                Ok(OpOutcome {
                    summary: format!("Builtin capabilities ({n}):\n{}", summary_lines.join("\n")),
                    structured: json!({
                        "ok": true,
                        "action": "list_builtin",
                        "total_symbols": n,
                        "out_path": Value::Null,
                        "matches": Value::Null,
                        "symbols": compact,
                    }),
                })
            }
            "search" => {
                let top_k = args
                    .get("top_k")
                    .and_then(Value::as_u64)
                    .unwrap_or(5)
                    .clamp(1, 50) as usize;
                let table_path = args.get("table_path").and_then(Value::as_str);
                let use_builtin = args
                    .get("builtin")
                    .and_then(Value::as_bool)
                    .unwrap_or(table_path.is_none());
                let (table, _) = load_link_context_cached(
                    table_path.map(Path::new),
                    use_builtin,
                    enc,
                    self.cached_builtin_table(),
                    50_000,
                )
                .map_err(|e| {
                    OpError::new(
                        format!("load symbol table failed: {e:#}"),
                        "Pass a valid `table_path` or set `builtin: true`.",
                    )
                })?;

                let complementary = args
                    .get("complementary")
                    .and_then(Value::as_bool)
                    .unwrap_or(false);
                let matches = if let Some(q) = args.get("query").and_then(Value::as_str) {
                    if complementary {
                        search_complementary_semantic(&table, q, top_k)
                    } else {
                        search_semantic(&table, q, top_k)
                    }
                } else if let Some(io_raw) = args.get("io").and_then(Value::as_str) {
                    let cases = parse_inline_io(io_raw)?;
                    let arity = cases[0].args.len();
                    let refs: Vec<(&[i32], i32)> = cases
                        .iter()
                        .map(|c| (c.args.as_slice(), c.expect_i32))
                        .collect();
                    search_behavioral(&table, arity, &refs, enc, top_k).map_err(|e| {
                        OpError::new(
                            e.to_string(),
                            "Check `io` formatting like `48,18->6; 100,25->25`.",
                        )
                    })?
                } else {
                    return Err(OpError::new(
                        "`action=search` requires `query` or `io`",
                        "Pass `query: \"count bits\"` for semantic search or `io: \"48,18->6; 100,25->25\"` for behavioral search.",
                    ));
                };

                let match_json: Vec<Value> = matches
                    .iter()
                    .map(|m| {
                        json!({
                            "module": m.symbol.module,
                            "name": m.symbol.name,
                            "score": m.score,
                            "reason": m.reason,
                            "params": m.symbol.sig.params.len(),
                            "doc": m.symbol.doc,
                        })
                    })
                    .collect();
                let summary_lines: Vec<String> = matches
                    .iter()
                    .enumerate()
                    .map(|(i, m)| {
                        format!(
                            "{}. {} ({:.3}, {}) — {}",
                            i + 1,
                            m.symbol.qualified_name(),
                            m.score,
                            m.reason,
                            m.symbol.doc
                        )
                    })
                    .collect();
                Ok(OpOutcome {
                    summary: summary_lines.join("\n"),
                    structured: json!({
                        "ok": true,
                        "action": "search",
                        "total_symbols": table.symbols.len(),
                        "out_path": Value::Null,
                        "matches": match_json,
                        "symbols": Value::Null,
                    }),
                })
            }
            "index" => {
                let out_path = args
                    .get("out_path")
                    .and_then(Value::as_str)
                    .ok_or_else(|| {
                        OpError::new(
                            "`action=index` requires `out_path`",
                            "Provide `out_path`, e.g. `/tmp/symbols.vlst.json`.",
                        )
                    })?;
                let builtin = args
                    .get("builtin")
                    .and_then(Value::as_bool)
                    .unwrap_or(false);
                let fuel = args
                    .get("fuel")
                    .and_then(Value::as_u64)
                    .unwrap_or(50_000)
                    .max(1);
                let wasms: Vec<&str> = args
                    .get("wasms")
                    .and_then(Value::as_array)
                    .map(|arr| arr.iter().filter_map(Value::as_str).collect())
                    .unwrap_or_default();
                let wits: Vec<&str> = args
                    .get("wits")
                    .and_then(Value::as_array)
                    .map(|arr| arr.iter().filter_map(Value::as_str).collect())
                    .unwrap_or_default();

                if !builtin && wasms.is_empty() && wits.is_empty() {
                    return Err(OpError::new(
                        "nothing to index",
                        "Set `builtin: true` and/or provide `wasms` (`[\"ns=path.wasm\"]`) or `wits` (`[\"path.wit\"]`).",
                    ));
                }

                let mut table = LatentSymbolTable::new();
                if builtin {
                    if let Some(cached) = self.cached_builtin_table() {
                        table.symbols.extend(cached.symbols.iter().cloned());
                    } else {
                        index_builtin_packs(&mut table, enc).map_err(|e| {
                            OpError::new(e.to_string(), "Failed indexing builtins.")
                        })?;
                    }
                }
                for spec in wasms {
                    let (ns, raw_p) = spec.split_once('=').ok_or_else(|| {
                        OpError::new(
                            format!("invalid wasm spec `{spec}`"),
                            "Use `NAMESPACE=PATH.wasm` format, e.g. `ext.dsp=./lib.wasm`.",
                        )
                    })?;
                    index_wasm_library(&mut table, Path::new(raw_p.trim()), ns.trim(), enc, fuel)
                        .map_err(|e| {
                        OpError::new(
                            format!("failed indexing `{spec}`: {e:#}"),
                            "Ensure the `.wasm` file compiles under pure core Wasm policy.",
                        )
                    })?;
                }
                for wp in wits {
                    index_wit_file(&mut table, Path::new(wp)).map_err(|e| {
                        OpError::new(
                            format!("failed indexing WIT `{wp}`: {e:#}"),
                            "Check `.wit` file path and syntax.",
                        )
                    })?;
                }
                table.save_json(Path::new(out_path)).map_err(|e| {
                    OpError::new(
                        format!("save `{out_path}` failed: {e:#}"),
                        "Check output directory permissions.",
                    )
                })?;

                Ok(OpOutcome {
                    summary: format!("Indexed {} symbols -> {out_path}", table.symbols.len()),
                    structured: json!({
                        "ok": true,
                        "action": "index",
                        "total_symbols": table.symbols.len(),
                        "out_path": out_path,
                        "matches": Value::Null,
                        "symbols": Value::Null,
                        "mined": Value::Null,
                    }),
                })
            }
            "mine" => {
                let ir_paths: Vec<String> = args
                    .get("ir_paths")
                    .and_then(Value::as_array)
                    .map(|arr| {
                        arr.iter()
                            .filter_map(|v| v.as_str().map(str::to_string))
                            .collect()
                    })
                    .unwrap_or_default();
                if ir_paths.is_empty() {
                    return Err(OpError::new(
                        "`action=mine` requires `ir_paths`",
                        "Provide `ir_paths` array of `.vcir` Program IR file paths to mine repeated verified subroutines.",
                    ));
                }
                let mut modules = Vec::with_capacity(ir_paths.len());
                for p in &ir_paths {
                    modules.push(parse_module_path(p)?);
                }
                let out_wasm_dir = args.get("out_wasm_dir").and_then(Value::as_str);
                let out_path = args.get("out_path").and_then(Value::as_str);
                let min_freq = args.get("min_freq").and_then(Value::as_u64).unwrap_or(2) as usize;
                let max_extracts = args
                    .get("max_extracts")
                    .and_then(Value::as_u64)
                    .unwrap_or(5) as usize;

                let report = mine_verified_library(
                    &modules,
                    out_wasm_dir.map(Path::new),
                    enc,
                    min_freq,
                    max_extracts,
                )
                .map_err(|e| {
                    OpError::new(format!("mine failed: {e:#}"), "Check `.vcir` inputs.")
                })?;

                if let Some(op) = out_path {
                    report.symbol_table.save_json(Path::new(op)).map_err(|e| {
                        OpError::new(
                            format!("save `{op}` failed: {e:#}"),
                            "Check output directory permissions.",
                        )
                    })?;
                }

                let compact_symbols: Vec<Value> = report
                    .symbol_table
                    .symbols
                    .iter()
                    .map(|s| {
                        json!({
                            "module": s.module,
                            "name": s.name,
                            "params": s.sig.params.len(),
                            "doc": s.doc,
                        })
                    })
                    .collect();

                Ok(OpOutcome {
                    summary: format!(
                        "Mined {} verified subroutines from {} modules",
                        report.mined.len(),
                        report.corpus_size
                    ),
                    structured: json!({
                        "ok": true,
                        "action": "mine",
                        "total_symbols": report.symbol_table.symbols.len(),
                        "out_path": out_path,
                        "matches": Value::Null,
                        "symbols": compact_symbols,
                        "mined": report.mined,
                    }),
                })
            }
            "compose" => {
                let dag_val = if let Some(v) = args.get("dag") {
                    v.clone()
                } else if let Some(p) = args.get("dag_path").and_then(Value::as_str) {
                    let bytes = read_bounded_bytes(Path::new(p))?;
                    serde_json::from_slice(&bytes).map_err(|e| {
                        OpError::new(
                            format!("parse `--dag` file `{p}` failed: {e}"),
                            "Provide a valid JSON `DagComposeSpec`.",
                        )
                    })?
                } else {
                    return Err(OpError::new(
                        "`action=compose` requires `dag` JSON object (or `dag_path`)",
                        "Pass `dag: { stages: [...], end_to_end_cases: [...] }`.",
                    ));
                };
                let spec: DagComposeSpec = serde_json::from_value(dag_val).map_err(|e| {
                    OpError::new(
                        format!("invalid `dag` specification: {e}"),
                        "Check stage `name`, `io`/`ir`, `depends_on`, and `end_to_end_cases`.",
                    )
                })?;
                let fuel = args
                    .get("fuel")
                    .and_then(Value::as_u64)
                    .unwrap_or(100_000)
                    .max(1);
                let solver = parse_solver(args.get("solver").and_then(Value::as_str))?;
                let outcome = compose_verified_dag(&spec, solver, &[SideEffectClass::Pure], fuel)
                    .map_err(|e| {
                    OpError::new(
                        format!("DAG compose failed: {e:#}"),
                        "Verify stage acyclicity, I/O specs, `ref_ir` equivalence, and e2e cases.",
                    )
                })?;

                if let Some(vcir_out) = args.get("output_vcir").and_then(Value::as_str) {
                    let txt = serde_json::to_string_pretty(&outcome.module)
                        .map_err(|e| OpError::new(e.to_string(), "Failed serializing IR"))?;
                    fs::write(vcir_out, format!("{txt}\n")).map_err(|e| {
                        OpError::new(
                            format!("write `{vcir_out}` failed: {e}"),
                            "Check output directory permissions.",
                        )
                    })?;
                }
                if let Some(wasm_out) = args.get("output_wasm").and_then(Value::as_str) {
                    fs::write(wasm_out, &outcome.wasm).map_err(|e| {
                        OpError::new(
                            format!("write `{wasm_out}` failed: {e}"),
                            "Check output directory permissions.",
                        )
                    })?;
                }
                let receipt_digest = write_verification_receipt(
                    args.get("receipt_out").and_then(Value::as_str),
                    &outcome.wasm,
                    &outcome.module,
                    None,
                    None, // Per-stage evidence cannot certify the assembled program.
                    None,
                    outcome.e2e_passed,
                    outcome.e2e_total,
                    fuel,
                    args.get("signing_key_file").and_then(Value::as_str),
                )?;

                let compact = args
                    .get("compact")
                    .and_then(Value::as_bool)
                    .unwrap_or(false);
                let ir_bytes = serde_json::to_vec(&outcome.module).map_err(ir_err)?;
                let ir_sha256 = sha256_hex(&ir_bytes);
                let module_val = if compact {
                    Value::Null
                } else {
                    serde_json::to_value(&outcome.module).map_err(ir_err)?
                };

                Ok(OpOutcome {
                    summary: format!(
                        "Composed {} stages ({} helpers), e2e {}/{}, wasm={}B, all_z3={}",
                        outcome.stage_reports.len(),
                        outcome.module.helpers.len(),
                        outcome.e2e_passed,
                        outcome.e2e_total,
                        outcome.wasm.len(),
                        outcome.all_stages_z3_proven
                    ),
                    structured: json!({
                        "ok": true,
                        "action": "compose",
                        "topo_order": outcome.topo_order,
                        "stage_reports": outcome.stage_reports,
                        "e2e_passed": outcome.e2e_passed,
                        "e2e_total": outcome.e2e_total,
                        "all_stages_z3_proven": outcome.all_stages_z3_proven,
                        "wasm_bytes": outcome.wasm.len(),
                        "receipt_digest": receipt_digest,
                        "ir_sha256": ir_sha256,
                        "module": module_val,
                        "total_symbols": Value::Null,
                        "out_path": Value::Null,
                        "matches": Value::Null,
                        "symbols": Value::Null,
                        "mined": Value::Null,
                    }),
                })
            }
            "plan_module" => {
                let plan_val = if let Some(v) = args.get("plan") {
                    v.clone()
                } else if let Some(p) = args.get("plan_path").and_then(Value::as_str) {
                    let bytes = read_bounded_bytes(Path::new(p))?;
                    serde_json::from_slice(&bytes).map_err(|e| {
                        OpError::new(
                            format!("parse `--plan` file `{p}` failed: {e}"),
                            "Provide a valid JSON `ModulePlan`.",
                        )
                    })?
                } else {
                    return Err(OpError::new(
                        "`action=plan_module` requires `plan` JSON object (or `plan_path`)",
                        "Pass `plan: { functions: [...], end_to_end_cases: [...] }`.",
                    ));
                };
                let plan: ModulePlan = serde_json::from_value(plan_val).map_err(|e| {
                    OpError::new(
                        format!("invalid `plan` specification: {e}"),
                        "Check `functions`, `depends_on`, `memory_pages`, and `end_to_end_*`.",
                    )
                })?;
                let fuel = args
                    .get("fuel")
                    .and_then(Value::as_u64)
                    .unwrap_or(100_000)
                    .max(1);
                let solver = parse_solver(args.get("solver").and_then(Value::as_str))?;
                let allowed_effects: Vec<SideEffectClass> = if plan.memory_pages.is_some() {
                    vec![
                        SideEffectClass::Pure,
                        SideEffectClass::MemRead,
                        SideEffectClass::MemWrite,
                    ]
                } else {
                    vec![SideEffectClass::Pure]
                };
                let outcome =
                    synthesize_module_plan(&plan, solver, &allowed_effects, fuel).map_err(|e| {
                        OpError::new(
                            format!("plan_module failed: {e:#}"),
                            "Verify acyclicity, effects, arena memory_pages, and function specs.",
                        )
                    })?;

                if let Some(vcir_out) = args.get("output_vcir").and_then(Value::as_str) {
                    let txt = serde_json::to_string_pretty(&outcome.module)
                        .map_err(|e| OpError::new(e.to_string(), "Failed serializing IR"))?;
                    fs::write(vcir_out, format!("{txt}\n")).map_err(|e| {
                        OpError::new(
                            format!("write `{vcir_out}` failed: {e}"),
                            "Check output directory permissions.",
                        )
                    })?;
                }
                if let Some(wasm_out) = args.get("output_wasm").and_then(Value::as_str) {
                    fs::write(wasm_out, &outcome.wasm).map_err(|e| {
                        OpError::new(
                            format!("write `{wasm_out}` failed: {e}"),
                            "Check output directory permissions.",
                        )
                    })?;
                }
                let mut comp_bytes_len: Option<usize> = None;
                let mut comp_sha: Option<String> = None;
                let mut comp_b64: Option<String> = None;
                if let Some(ref comp) = outcome.component_wasm {
                    comp_bytes_len = Some(comp.len());
                    comp_sha = Some(sha256_hex(comp));
                    comp_b64 = Some(BASE64_STD.encode(comp));
                    if let Some(out_p) = args.get("output_component").and_then(Value::as_str) {
                        fs::write(out_p, comp).map_err(|e| {
                            OpError::new(
                                format!("write `{out_p}` failed: {e}"),
                                "Check output path directory permissions.",
                            )
                        })?;
                    }
                }
                let receipt_digest = write_verification_receipt(
                    args.get("receipt_out").and_then(Value::as_str),
                    &outcome.wasm,
                    &outcome.module,
                    None,
                    None, // Per-stage evidence cannot certify the assembled program.
                    None,
                    outcome.e2e_passed,
                    outcome.e2e_total,
                    fuel,
                    args.get("signing_key_file").and_then(Value::as_str),
                )?;
                let compact = args
                    .get("compact")
                    .and_then(Value::as_bool)
                    .unwrap_or(false);
                let ir_bytes = serde_json::to_vec(&outcome.module).map_err(ir_err)?;
                let ir_sha256 = sha256_hex(&ir_bytes);
                let module_val = if compact {
                    Value::Null
                } else {
                    serde_json::to_value(&outcome.module).map_err(ir_err)?
                };
                Ok(OpOutcome {
                    summary: format!(
                        "Planned {} funcs ({} helpers, {} waves, {} instrs), e2e {}/{}, wasm={}B, all_z3={}",
                        outcome.function_reports.len(),
                        outcome.module.helpers.len(),
                        outcome.parallel_waves,
                        outcome.total_instrs,
                        outcome.e2e_passed,
                        outcome.e2e_total,
                        outcome.wasm.len(),
                        outcome.all_z3_proven
                    ),
                    structured: json!({
                        "ok": true,
                        "action": "plan_module",
                        "topo_order": outcome.topo_order,
                        "levels": outcome.levels,
                        "call_graph": outcome.call_graph,
                        "parallel_waves": outcome.parallel_waves,
                        "total_instrs": outcome.total_instrs,
                        "function_reports": outcome.function_reports,
                        "e2e_passed": outcome.e2e_passed,
                        "e2e_total": outcome.e2e_total,
                        "all_stages_z3_proven": outcome.all_z3_proven,
                        "wasm_bytes": outcome.wasm.len(),
                        "component_bytes": comp_bytes_len,
                        "component_b64": comp_b64,
                        "sha256": comp_sha,
                        "component_verified": outcome.component_verified,
                        "receipt_digest": receipt_digest,
                        "ir_sha256": ir_sha256,
                        "module": module_val,
                        "total_symbols": Value::Null,
                        "out_path": Value::Null,
                        "matches": Value::Null,
                        "symbols": Value::Null,
                        "mined": Value::Null,
                    }),
                })
            }
            "emit_wit" | "emit_component" => {
                let is_component = action == "emit_component";
                let module = match (
                    args.get("ir"),
                    args.get("ir_path").and_then(Value::as_str),
                ) {
                    (Some(v), _) => parse_module_value(v)?,
                    (None, Some(p)) => parse_module_path(p)?,
                    (None, None) => {
                        return Err(OpError::new(
                            format!("`action={action}` requires `ir` or `ir_path`"),
                            "Provide a Program IR v2 JSON object or file path.",
                        ));
                    }
                };
                let package = args
                    .get("package")
                    .and_then(Value::as_str)
                    .unwrap_or("vectorcompiler:kernel@0.5.0");
                let interface = args
                    .get("interface")
                    .and_then(Value::as_str)
                    .unwrap_or("exports");
                let mut owned_slices: Vec<(usize, String)> = Vec::new();
                if let Some(arr) = args.get("slice_params").and_then(Value::as_array) {
                    for item in arr {
                        let idx = item
                            .get("index")
                            .and_then(Value::as_u64)
                            .and_then(|n| usize::try_from(n).ok())
                            .ok_or_else(|| {
                                OpError::new(
                                    "`slice_params[].index` must be a non-negative integer",
                                    "Pass `[{\"index\": 0, \"wit_type\": \"list<u8>\"}]`.",
                                )
                            })?;
                        let wit_ty = item
                            .get("wit_type")
                            .and_then(Value::as_str)
                            .ok_or_else(|| {
                                OpError::new(
                                    "`slice_params[].wit_type` must be a string",
                                    "Use `list<u8>`, `list<s32>`, `list<s64>`, `list<f32>`, or `string`.",
                                )
                            })?;
                        owned_slices.push((idx, wit_ty.to_string()));
                    }
                }
                let slice_refs: Vec<(usize, &str)> =
                    owned_slices.iter().map(|(i, s)| (*i, s.as_str())).collect();
                let slice_opt = (!slice_refs.is_empty()).then_some(slice_refs.as_slice());
                let wit = emit_wit_for_module(&module, package, interface, slice_opt);
                let host_binding: Option<String> = match args
                    .get("host_lang")
                    .and_then(Value::as_str)
                {
                    Some(raw_lang) => {
                        let lang = HostLang::parse_name(raw_lang).ok_or_else(|| {
                            OpError::new(
                                format!("unsupported `host_lang` `{raw_lang}`"),
                                "Use `rust`, `python`, `typescript`, or `go`.",
                            )
                        })?;
                        Some(emit_host_binding(
                            &module, package, interface, slice_opt, lang,
                        ))
                    }
                    None => None,
                };
                if is_component {
                    let comp_bytes = lower_component(&module, slice_opt).map_err(|e| {
                        OpError::new(
                            format!("component lowering failed: {e:#}"),
                            "Ensure IR has no external host imports and valid `slice_params` indices.",
                        )
                    })?;
                    let comp_sha = sha256_hex(&comp_bytes);
                    let comp_b64 = BASE64_STD.encode(&comp_bytes);
                    let cabi_realloc = module.memory_pages.is_some() || slice_opt.is_some();
                    let verify_component = args
                        .get("verify_component")
                        .and_then(Value::as_bool)
                        .unwrap_or(false);
                    if verify_component {
                        CompiledComponent::new(&comp_bytes).map_err(|e| {
                            OpError::new(
                                format!("component Wasmtime verification failed: {e:#}"),
                                "Ensure exported signature and slice_params conform to Canonical ABI.",
                            )
                        })?;
                    }
                    if let Some(out_p) = args.get("output_component").and_then(Value::as_str) {
                        fs::write(out_p, &comp_bytes).map_err(|e| {
                            OpError::new(
                                format!("write `{out_p}` failed: {e}"),
                                "Check output path directory permissions.",
                            )
                        })?;
                    }
                    Ok(OpOutcome {
                        summary: format!(
                            "component(ok): {}B sha256={} cabi_realloc={cabi_realloc} verified={verify_component}",
                            comp_bytes.len(),
                            &comp_sha[..16]
                        ),
                        structured: json!({
                            "ok": true,
                            "action": "emit_component",
                            "wit": wit,
                            "host_binding": host_binding,
                            "component_bytes": comp_bytes.len(),
                            "component_b64": comp_b64,
                            "sha256": comp_sha,
                            "cabi_realloc": cabi_realloc,
                            "component_verified": verify_component,
                            "out_path": args.get("output_component").and_then(Value::as_str),
                            "total_symbols": Value::Null,
                            "matches": Value::Null,
                            "symbols": Value::Null,
                            "mined": Value::Null,
                        }),
                    })
                } else {
                    Ok(OpOutcome {
                        summary: wit.clone(),
                        structured: json!({
                            "ok": true,
                            "action": "emit_wit",
                            "wit": wit,
                            "host_binding": host_binding,
                            "total_symbols": Value::Null,
                            "out_path": Value::Null,
                            "matches": Value::Null,
                            "symbols": Value::Null,
                            "mined": Value::Null,
                        }),
                    })
                }
            }
            "run_component" => {
                let comp_bytes = if let Some(b64) =
                    args.get("component_b64").and_then(Value::as_str)
                {
                    BASE64_STD.decode(b64.trim()).map_err(|e| {
                        OpError::new(
                            format!("invalid `component_b64`: {e}"),
                            "Pass valid standard base64 Component Model bytes.",
                        )
                    })?
                } else if let Some(cp) = args.get("component_path").and_then(Value::as_str) {
                    read_bounded_bytes(Path::new(cp))?
                } else {
                    return Err(OpError::new(
                        "`action=run_component` requires `component_b64` or `component_path`",
                        "Pass a compiled Component Model binary produced by `emit_component` or `plan_module`.",
                    ));
                };
                let export = args.get("export").and_then(Value::as_str).ok_or_else(|| {
                    OpError::new(
                        "`action=run_component` requires `export`",
                        "Provide the kebab-case exported component function name.",
                    )
                })?;
                let fuel = args
                    .get("fuel")
                    .and_then(Value::as_u64)
                    .unwrap_or(50_000)
                    .max(1);
                let comp_args = parse_component_args(args.get("component_args"))?;
                let comp = CompiledComponent::new(&comp_bytes).map_err(|e| {
                    OpError::new(
                        format!("component validation/compile failed: {e:#}"),
                        "Ensure bytes are a valid Component Model binary (`0x0d` version header), not a core `.wasm` module.",
                    )
                })?;
                let (scalar, fuel_used) = comp
                    .invoke(
                        export,
                        &comp_args,
                        Limits {
                            fuel,
                            max_wall_ms: Some(5_000),
                        },
                    )
                    .map_err(|e| {
                        OpError::new(
                            format!("component invocation `{export}` failed: {e:#}"),
                            "Verify export name, Canonical ABI argument types/arity, and fuel limit.",
                        )
                    })?;
                if let Some(exp) = args.get("expect_scalar") {
                    verify_expected_scalar(&scalar, exp)?;
                }
                let sha = sha256_hex(&comp_bytes);
                let res_json = scalar_to_json(&scalar);
                Ok(OpOutcome {
                    summary: format!(
                        "run_component({export}): {} fuel={fuel_used}",
                        res_json["value"]
                    ),
                    structured: json!({
                        "ok": true,
                        "action": "run_component",
                        "sha256": sha,
                        "component_bytes": comp_bytes.len(),
                        "component_verified": true,
                        "fuel_used": fuel_used,
                        "result": res_json,
                        "total_symbols": Value::Null,
                        "out_path": args.get("component_path").and_then(Value::as_str),
                        "matches": Value::Null,
                        "symbols": Value::Null,
                        "mined": Value::Null,
                    }),
                })
            }
            "emit_simd" => {
                let module = load_single_module(args, "ir", "ir_path")?;
                let report = lower_module_simd(&module).map_err(|e| {
                    OpError::new(
                        format!("SIMD v128 lowering failed: {e:#}"),
                        "Ensure IR is valid Program IR v2.",
                    )
                })?;
                let verify_simd = args
                    .get("verify_simd")
                    .and_then(Value::as_bool)
                    .unwrap_or(true);
                if verify_simd {
                    let policy = WasmPolicy {
                        allow_imports: !module.imports.is_empty(),
                        allow_memory: module.memory_pages.is_some(),
                        allow_tables: false,
                    };
                    CompiledModule::new_with_policy(&report.wasm, policy, CompileLimits::default())
                        .map_err(|e| {
                            OpError::new(
                                format!("Wasmtime SIMD compile failed: {e:#}"),
                                "Ensure host Wasmtime engine supports SIMD v128.",
                            )
                        })?;
                }
                if let Some(wasm_out) = args.get("output_wasm").and_then(Value::as_str) {
                    fs::write(wasm_out, &report.wasm).map_err(|e| {
                        OpError::new(
                            format!("write `{wasm_out}` failed: {e}"),
                            "Check output directory permissions.",
                        )
                    })?;
                }
                let sha = sha256_hex(&report.wasm);
                Ok(OpOutcome {
                    summary: format!(
                        "emit_simd(ok): vectorized={} pattern={:?} lanes={} {}B sha256={}",
                        report.vectorized,
                        report.pattern,
                        report.lanes,
                        report.wasm.len(),
                        &sha[..16]
                    ),
                    structured: json!({
                        "ok": true,
                        "action": "emit_simd",
                        "vectorized": report.vectorized,
                        "pattern": report.pattern,
                        "lanes": report.lanes,
                        "simd_opcodes": report.simd_opcodes,
                        "wasm_bytes": report.wasm.len(),
                        "wasm_b64": BASE64_STD.encode(&report.wasm),
                        "sha256": sha,
                        "out_path": args.get("output_wasm").and_then(Value::as_str),
                    }),
                })
            }
            "emit_gpu" => {
                let module = load_single_module(args, "ir", "ir_path")?;
                let raw_target = args
                    .get("gpu_target")
                    .and_then(Value::as_str)
                    .unwrap_or("metal");
                let target = GpuTarget::parse_name(raw_target).ok_or_else(|| {
                    OpError::new(
                        format!("unsupported `gpu_target` `{raw_target}`"),
                        "Use `metal` or `wgsl`.",
                    )
                })?;
                let artifact = emit_gpu_shader(&module, target).map_err(|e| {
                    OpError::new(
                        format!("GPU shader emission failed: {e:#}"),
                        "Provide a canonical single-loop numerical kernel (`f32`/`i32` map or reduction).",
                    )
                })?;
                if let Some(out_p) = args.get("output_shader").and_then(Value::as_str) {
                    fs::write(out_p, &artifact.shader_source).map_err(|e| {
                        OpError::new(
                            format!("write `{out_p}` failed: {e}"),
                            "Check output directory permissions.",
                        )
                    })?;
                }
                let sha = sha256_hex(artifact.shader_source.as_bytes());
                Ok(OpOutcome {
                    summary: format!(
                        "emit_gpu({}): pattern={} kernel={} wg={} {}B",
                        artifact.target,
                        artifact.pattern,
                        artifact.kernel_name,
                        artifact.workgroup_size,
                        artifact.shader_source.len()
                    ),
                    structured: json!({
                        "ok": true,
                        "action": "emit_gpu",
                        "gpu_target": artifact.target,
                        "kernel_name": artifact.kernel_name,
                        "pattern": artifact.pattern,
                        "elem_type": artifact.elem_type,
                        "workgroup_size": artifact.workgroup_size,
                        "shader_source": artifact.shader_source,
                        "mlx_kernel_body": artifact.mlx_kernel_body,
                        "input_names": artifact.input_names,
                        "output_names": artifact.output_names,
                        "sha256": sha,
                        "out_path": args.get("output_shader").and_then(Value::as_str),
                    }),
                })
            }
            other => Err(OpError::new(
                format!("unknown link action `{other}`"),
                "Use `action`: `list_builtin`, `search`, `index`, `mine`, `compose`, `plan_module`, `emit_wit`, `emit_component`, `run_component`, `emit_simd`, or `emit_gpu`.",
            )),
        }
    }

    pub(crate) fn op_superopt(
        &self,
        args: &serde_json::Map<String, Value>,
    ) -> Result<OpOutcome, OpError> {
        let all_exports = args
            .get("all_exports")
            .and_then(Value::as_bool)
            .unwrap_or(false);
        let exports_list: Vec<String> = args
            .get("exports")
            .and_then(Value::as_array)
            .map(|arr| {
                arr.iter()
                    .filter_map(Value::as_str)
                    .map(ToString::to_string)
                    .collect()
            })
            .unwrap_or_default();
        let out_dir = args
            .get("out_dir")
            .and_then(Value::as_str)
            .map(std::path::PathBuf::from);
        let receipts = args
            .get("receipts")
            .and_then(Value::as_bool)
            .unwrap_or(false);
        let key_file = args
            .get("key_file")
            .and_then(Value::as_str)
            .map(std::path::PathBuf::from);
        let verify_probes = args
            .get("verify_probes")
            .and_then(Value::as_bool)
            .unwrap_or(true);

        if all_exports || !exports_list.is_empty() || out_dir.is_some() || receipts {
            let wp = args
                .get("wasm_path")
                .and_then(Value::as_str)
                .ok_or_else(|| {
                    OpError::new(
                        "`all_exports` / `exports` / `out_dir` / `receipts` require `wasm_path`",
                        "Provide `wasm_path` when certifying multiple exports of a `.wasm` binary.",
                    )
                })?;
            let fuel = args
                .get("fuel")
                .and_then(Value::as_u64)
                .unwrap_or(100_000)
                .max(1);
            let solver = parse_solver(args.get("solver").and_then(Value::as_str))?;
            let signing_key_file = args
                .get("signing_key_file")
                .and_then(Value::as_str)
                .map(std::path::PathBuf::from);
            let exports = if exports_list.is_empty() && !all_exports {
                args.get("export")
                    .and_then(Value::as_str)
                    .map(str::to_owned)
                    .into_iter()
                    .collect()
            } else {
                exports_list
            };
            let cfg = crate::certify::CertifyWasmConfig {
                input: std::path::PathBuf::from(wp),
                exports,
                all_exports,
                out_dir,
                solver,
                receipts,
                key_file,
                signing_key_file,
                fuel,
                verify_probes,
            };
            let summary = crate::certify::certify_wasm_file(&cfg).map_err(|e| {
                OpError::new(
                    format!("certify-wasm failed: {e:#}"),
                    "Check `wasm_path`, `out_dir`, or export list.",
                )
            })?;
            if summary.failed > 0 || (!all_exports && summary.certified == 0) {
                let reasons = summary
                    .exports
                    .iter()
                    .filter_map(|report| {
                        report
                            .reason
                            .as_ref()
                            .map(|reason| format!("{}: {reason}", report.export))
                    })
                    .collect::<Vec<_>>()
                    .join(", ");
                return Err(OpError::new(
                    format!(
                        "certify-wasm failed: {}/{} certified, {} failed. {reasons}",
                        summary.certified, summary.total_targets, summary.failed
                    ),
                    "Inspect the export status and verification details.",
                ));
            }
            let orig_instrs: usize = summary.exports.iter().filter_map(|e| e.orig_instrs).sum();
            let opt_instrs: usize = summary.exports.iter().filter_map(|e| e.opt_instrs).sum();
            let opt_wasm_bytes: usize = summary
                .exports
                .iter()
                .filter_map(|e| e.opt_wasm_bytes)
                .sum();
            let changed = summary
                .exports
                .iter()
                .any(|e| e.orig_instrs.is_some() && e.orig_instrs != e.opt_instrs);
            let formal_equiv = summary.certified > 0 && summary.failed == 0;
            let formal_proven = summary.certified > 0 && summary.formal_proven == summary.certified;
            let summary_val = serde_json::to_value(&summary).map_err(ir_err)?;
            let ir_sha256 = sha256_hex(summary_val.to_string().as_bytes());
            return Ok(OpOutcome {
                summary: format!(
                    "Certify Wasm ({wp}): {}/{} certified ({} formal Z3, {} skipped, {} failed)",
                    summary.certified,
                    summary.total_targets,
                    summary.formal_proven,
                    summary.skipped,
                    summary.failed
                ),
                structured: json!({
                    "ok": summary.ok,
                    "lifted_from_wasm": true,
                    "orig_instrs": orig_instrs,
                    "opt_instrs": opt_instrs,
                    "orig_wasm_bytes": summary.input_bytes,
                    "opt_wasm_bytes": opt_wasm_bytes,
                    "orig_fuel_used": Value::Null,
                    "opt_fuel_used": Value::Null,
                    "formal_equivalent": formal_equiv,
                    "proven_formal": formal_proven,
                    "proof_scope": formal_proven.then_some("lifted_ir"),
                    "changed": changed,
                    "patch_applied": false,
                    "receipt_digest": Value::Null,
                    "ir_sha256": ir_sha256,
                    "certify_summary": summary_val,
                    "firewall": Value::Null,
                    "decompiled": Value::Null,
                    "module": Value::Null,
                }),
            });
        }

        let export_opt = args.get("export").and_then(Value::as_str);
        let (source_wasm, orig_mod) = if let Some(wp) =
            args.get("wasm_path").and_then(Value::as_str)
        {
            let bytes = read_bounded_bytes(Path::new(wp))?;
            let m = lift_wasm_function(&bytes, export_opt).map_err(|e| {
                OpError::new(
                    format!("lift `.wasm` `{wp}` failed: {e:#}"),
                    "Ensure the core Wasm export uses supported instructions (i32/i64/f32/f64/blocks/loops/memory).",
                )
            })?;
            (Some(bytes), m)
        } else if let Some(toks) = args.get("ir_tokens").and_then(Value::as_str) {
            let np = args
                .get("num_params")
                .and_then(Value::as_u64)
                .map(|n| n as usize)
                .or_else(|| args.get("args").and_then(Value::as_array).map(Vec::len))
                .unwrap_or_else(|| vc_ir::infer_shorthand_num_params(toks));
            let m = vc_ir::parse_token_shorthand(toks, np).map_err(|e| {
                OpError::new(
                    format!("invalid `ir_tokens` shorthand: {e}"),
                    "Use space/comma-separated VOCAB_NAMES or aliases like `arg0 arg1 add ret`.",
                )
            })?;
            (None, m)
        } else {
            let m = load_single_module(args, "ir", "ir_path")?;
            (None, m)
        };

        let (patched_mod, patch_applied) = if let Some(patch_v) = args.get("patch") {
            let patch: IrPatch = serde_json::from_value(patch_v.clone()).map_err(|e| {
                OpError::new(
                    format!("invalid `patch` object: {e}"),
                    "Provide `{target:{kind:\"main\"}, offset, expected, replacement}`.",
                )
            })?;
            let outcome = apply_cas_patch(&orig_mod, &patch).map_err(|e| {
                OpError::new(
                    format!("CAS patch failed: {e}"),
                    "Verify `offset`, `expected` instruction slice, and static validity.",
                )
            })?;
            (outcome.module, true)
        } else {
            (orig_mod.clone(), false)
        };

        let token_vocab = args
            .get("token_vocab")
            .and_then(Value::as_bool)
            .unwrap_or(false);
        let decompile_lang = parse_opt_lang(args.get("decompile").and_then(Value::as_str))?;

        let rep = superoptimize_module(
            &patched_mod,
            EGraphConfig {
                token_vocab_only: token_vocab,
                ..EGraphConfig::default()
            },
        )
        .map_err(|e| {
            OpError::new(
                format!("e-graph superoptimization unsupported/failed: {e:#}"),
                "Ensure the target module is a scalar IR kernel supported by equality saturation.",
            )
        })?;

        let orig_wasm = match (&source_wasm, patch_applied) {
            (Some(source), false) => std::borrow::Cow::Borrowed(source.as_slice()),
            _ => std::borrow::Cow::Owned(lower_module(&patched_mod).map_err(|e| {
                OpError::new(
                    format!("lower comparison baseline failed: {e:#}"),
                    "Check orig IR.",
                )
            })?),
        };
        let original_wasm_len = source_wasm.as_ref().map_or(orig_wasm.len(), Vec::len);
        let opt_wasm = lower_module(&rep.module)
            .map_err(|e| OpError::new(format!("lower opt failed: {e:#}"), "Check opt IR."))?;

        let link_builtin = args
            .get("link_builtin")
            .and_then(Value::as_bool)
            .unwrap_or(false)
            || !orig_mod.imports.is_empty();
        let link_table = args.get("link_table").and_then(Value::as_str);
        let fuel = args
            .get("fuel")
            .and_then(Value::as_u64)
            .unwrap_or(50_000)
            .max(1);

        let reg_opt = if !orig_mod.imports.is_empty() || link_builtin || link_table.is_some() {
            let (_tbl, reg) = load_link_context_cached(
                link_table.map(Path::new),
                link_builtin,
                self.load_typed_encoder(),
                self.cached_builtin_table(),
                fuel,
            )
            .map_err(|e| {
                OpError::new(format!("host link failed: {e:#}"), "Verify `link_table`.")
            })?;
            Some(reg)
        } else {
            None
        };

        let mut orig_fuel_used = None;
        let mut opt_fuel_used = None;
        if orig_mod.memory_pages.is_none()
            && orig_mod.func.sig.params.iter().all(|t| *t == ValType::I32)
            && orig_mod.func.sig.results == [ValType::I32]
        {
            let sample_args: Vec<i32> =
                if let Some(arr) = args.get("args").and_then(Value::as_array) {
                    arr.iter()
                        .filter_map(|v| v.as_i64().and_then(|n| i32::try_from(n).ok()))
                        .collect()
                } else {
                    vec![7i32; orig_mod.func.sig.params.len()]
                };
            if sample_args.len() == orig_mod.func.sig.params.len() {
                let policy = WasmPolicy {
                    allow_imports: !orig_mod.imports.is_empty(),
                    allow_memory: false,
                    allow_tables: false,
                };
                let lim = Limits {
                    fuel,
                    max_wall_ms: None,
                };
                let c_orig = CompiledModule::new_for_source_probe(
                    &orig_wasm,
                    WasmPolicy {
                        allow_memory: source_wasm.is_some() && !patch_applied,
                        ..policy
                    },
                    CompileLimits::default(),
                    reg_opt.as_ref(),
                );
                let c_opt = if let Some(ref reg) = reg_opt {
                    CompiledModule::new_with_host(&opt_wasm, policy, CompileLimits::default(), reg)
                } else {
                    CompiledModule::new_with_policy(&opt_wasm, policy, CompileLimits::default())
                };
                if let (Ok(co), Ok(cp)) = (c_orig, c_opt) {
                    if let (Ok((vo, fo)), Ok((vp, fp))) = (
                        co.invoke_i32_return_with_fuel_used(
                            &orig_mod.export_name,
                            &sample_args,
                            lim,
                            reg_opt.as_ref(),
                        ),
                        cp.invoke_i32_return_with_fuel_used(
                            &rep.module.export_name,
                            &sample_args,
                            lim,
                            reg_opt.as_ref(),
                        ),
                    ) {
                        if vo != vp {
                            return Err(OpError::new(
                                format!("superoptimized output {vp} disagreed with original {vo} on sample args {sample_args:?}"),
                                "Report unsound rewrite rule.",
                            ));
                        }
                        orig_fuel_used = Some(fo);
                        opt_fuel_used = Some(fp);
                    }
                }
            }
        }

        let mut source_firewall = None;
        let firewall_report =
            if verify_probes
                && patched_mod.func.sig.results.len() == 1
                && (patched_mod.imports.is_empty() || reg_opt.is_some())
            {
                if let Some(source) = source_wasm.as_ref().filter(|_| patch_applied) {
                    let unpatched = lower_module(&orig_mod).map_err(|e| {
                        OpError::new(
                            format!("lower unpatched input failed: {e:#}"),
                            "Check source export.",
                        )
                    })?;
                    let fw = crate::certify::run_probe_firewall(
                        &orig_mod,
                        source,
                        &unpatched,
                        &orig_mod.export_name,
                        fuel,
                        reg_opt.as_ref(),
                    )
                    .map_err(|e| {
                        OpError::new(
                            format!("source probe execution failed: {e:#}"),
                            "Verify the original Wasm export.",
                        )
                    })?;
                    if !fw.passed {
                        return Err(OpError::new(
                            format!(
                                "lifted export disagreed with source Wasm: {}",
                                fw.first_mismatch
                                    .as_deref()
                                    .unwrap_or("source probe mismatch")
                            ),
                            "Report the Wasm lifting mismatch.",
                        ));
                    }
                    source_firewall = Some(serde_json::to_value(&fw).map_err(ir_err)?);
                }
                let fw = crate::certify::run_probe_firewall(
                    &patched_mod,
                    &orig_wasm,
                    &opt_wasm,
                    &patched_mod.export_name,
                    fuel,
                    reg_opt.as_ref(),
                )
                .map_err(|e| {
                    OpError::new(
                        format!("behavioral firewall execution failed: {e:#}"),
                        "Verify sample probe execution or pass `verify_probes: false`.",
                    )
                })?;
                if !fw.passed {
                    return Err(OpError::new(
                        format!(
                        "behavioral firewall rejected superoptimization ({}/{} probes agreed): {}",
                        fw.probes_agreed,
                        fw.probes_run,
                        fw.first_mismatch.as_deref().unwrap_or("behavioral mismatch")
                    ),
                        "Report unsound rewrite rule or inspect `verify_probes` probe mismatch.",
                    ));
                }
                Some(fw)
            } else {
                None
            };
        let firewall_val = match firewall_report {
            Some(ref fw) => serde_json::to_value(fw).map_err(ir_err)?,
            None => Value::Null,
        };

        let want_prove = args.get("prove").and_then(Value::as_bool).unwrap_or(true);
        let solver = parse_solver(args.get("solver").and_then(Value::as_str))?;
        let mut formal_equivalent = None;
        let mut proven_formal = None;
        let mut actual_solver = None;
        if want_prove {
            let host_cb = |m: &str, n: &str, cargs: &[i32]| {
                let Some(ref r) = reg_opt else {
                    anyhow::bail!("missing host registry");
                };
                r.invoke_i32(m, n, cargs)
            };
            let eq = check_equivalence_with_host(
                &patched_mod,
                &rep.module,
                solver,
                reg_opt.as_ref().map(|_| &host_cb as _),
            )
            .map_err(|e| {
                OpError::new(
                    format!("formal proof check failed: {e:#}"),
                    "Ensure `solver` binary (`z3` / `bitwuzla`) is available or pass `prove: false` / `solver: \"fuzz\"`.",
                )
            })?;
            if !eq.equivalent {
                return Err(OpError::new(
                    format!(
                        "formal proof rejected optimization: counterexample {:?}",
                        eq.counterexample
                    ),
                    "Check rewrite soundness.",
                ));
            }
            formal_equivalent = eq.formal_equivalence();
            actual_solver = Some(eq.solver);
            proven_formal = Some(eq.proven_formal);
        }

        if let Some(p) = args.get("output_vcir").and_then(Value::as_str) {
            fs::write(p, serde_json::to_vec_pretty(&rep.module).map_err(ir_err)?).map_err(|e| {
                OpError::new(format!("write `{p}` failed: {e}"), "Verify output path.")
            })?;
        }
        if let Some(p) = args.get("output_wasm").and_then(Value::as_str) {
            fs::write(p, &opt_wasm).map_err(|e| {
                OpError::new(format!("write `{p}` failed: {e}"), "Verify output path.")
            })?;
        }

        let receipt_digest = write_verification_receipt(
            args.get("receipt_out").and_then(Value::as_str),
            &opt_wasm,
            &rep.module,
            Some(&patched_mod),
            formal_equivalent,
            actual_solver.as_deref(),
            usize::from(opt_fuel_used.is_some()),
            usize::from(opt_fuel_used.is_some()),
            fuel,
            args.get("signing_key_file").and_then(Value::as_str),
        )?;
        let compact = args
            .get("compact")
            .and_then(Value::as_bool)
            .unwrap_or(false);
        let ir_bytes = serde_json::to_vec(&rep.module).map_err(ir_err)?;
        let ir_sha256 = sha256_hex(&ir_bytes);
        let decompiled =
            match decompile_lang {
                Some(lang) => Some(decompile_module(&rep.module, lang).map_err(|e| {
                    OpError::new(format!("decompile failed: {e}"), "Decompiler error")
                })?),
                None => None,
            };
        let mod_val = if compact {
            Value::Null
        } else {
            serde_json::to_value(&rep.module).map_err(ir_err)?
        };
        let mut summary = format!(
            "Superopt{} instrs {} -> {}, wasm {}B -> {}{} | equiv={}",
            if source_wasm.is_some() {
                " (lifted .wasm)"
            } else {
                ""
            },
            rep.orig_instrs,
            rep.opt_instrs,
            original_wasm_len,
            opt_wasm.len(),
            match (orig_fuel_used, opt_fuel_used) {
                (Some(a), Some(b)) => format!(", fuel {a} -> {b}"),
                _ => String::new(),
            },
            formal_equivalent.map_or_else(
                || "skipped".to_string(),
                |b| if proven_formal == Some(true) {
                    format!("{b} (Z3/formal)")
                } else {
                    format!("{b} (diff)")
                }
            ),
        );
        if let Some(code) = &decompiled {
            summary.push('\n');
            summary.push_str(code);
        }
        Ok(OpOutcome {
            summary,
            structured: json!({
                "ok": true,
                "lifted_from_wasm": source_wasm.is_some(),
                "orig_instrs": rep.orig_instrs,
                "opt_instrs": rep.opt_instrs,
                "orig_wasm_bytes": original_wasm_len,
                "baseline_wasm_bytes": orig_wasm.len(),
                "opt_wasm_bytes": opt_wasm.len(),
                "orig_fuel_used": orig_fuel_used,
                "opt_fuel_used": opt_fuel_used,
                "formal_equivalent": formal_equivalent,
                "solver": actual_solver,
                "proven_formal": proven_formal,
                "proof_scope": actual_solver.as_ref().map(|_| if patch_applied { "patched_ir" } else if source_wasm.is_some() { "lifted_ir" } else { "input_ir" }),
                "changed": rep.changed,
                "patch_applied": patch_applied,
                "receipt_digest": receipt_digest,
                "ir_sha256": ir_sha256,
                "certify_summary": Value::Null,
                "firewall": firewall_val,
                "source_firewall": source_firewall,
                "decompiled": decompiled,
                "module": mod_val,
            }),
        })
    }
}

fn parse_component_args(raw: Option<&Value>) -> Result<Vec<ComponentArg>, OpError> {
    let Some(val) = raw else {
        return Ok(Vec::new());
    };
    let arr = val.as_array().ok_or_else(|| {
        OpError::new(
            "`component_args` must be an array",
            "Pass `[{\"type\": \"string\", \"value\": \"hello\"}]`.",
        )
    })?;
    let mut out = Vec::with_capacity(arr.len());
    for (idx, item) in arr.iter().enumerate() {
        let ty = item.get("type").and_then(Value::as_str).ok_or_else(|| {
            OpError::new(
                format!("`component_args[{idx}]` missing `type`"),
                "Specify `s32`, `s64`, `f32`, `f64`, `list<u8>`, `list<s32>`, `list<s64>`, `list<f32>`, or `string`.",
            )
        })?;
        let v = item.get("value").ok_or_else(|| {
            OpError::new(
                format!("`component_args[{idx}]` missing `value`"),
                "Include a `value` matching the declared Canonical ABI type.",
            )
        })?;
        let arg = match ty.trim() {
            "s32" | "i32" => {
                ComponentArg::S32(v.as_i64().and_then(|n| i32::try_from(n).ok()).ok_or_else(
                    || {
                        OpError::new(
                            format!("`component_args[{idx}]` invalid s32 value"),
                            "Use a signed 32-bit integer.",
                        )
                    },
                )?)
            }
            "s64" | "i64" => ComponentArg::S64(v.as_i64().ok_or_else(|| {
                OpError::new(
                    format!("`component_args[{idx}]` invalid s64 value"),
                    "Use a signed 64-bit integer.",
                )
            })?),
            "f32" => ComponentArg::F32(v.as_f64().map(|f| f as f32).ok_or_else(|| {
                OpError::new(
                    format!("`component_args[{idx}]` invalid f32 value"),
                    "Use a JSON number.",
                )
            })?),
            "f64" => ComponentArg::F64(v.as_f64().ok_or_else(|| {
                OpError::new(
                    format!("`component_args[{idx}]` invalid f64 value"),
                    "Use a JSON number.",
                )
            })?),
            "string" => ComponentArg::String(
                v.as_str()
                    .ok_or_else(|| {
                        OpError::new(
                            format!("`component_args[{idx}]` invalid string value"),
                            "Use a JSON string.",
                        )
                    })?
                    .to_string(),
            ),
            "list<u8>" => {
                let items = v.as_array().ok_or_else(|| {
                    OpError::new(
                        format!("`component_args[{idx}]` list<u8> must be an integer array"),
                        "Pass byte values `0..=255`.",
                    )
                })?;
                let mut bytes = Vec::with_capacity(items.len());
                for b in items {
                    let u = b
                        .as_u64()
                        .and_then(|n| u8::try_from(n).ok())
                        .ok_or_else(|| {
                            OpError::new(
                                format!("`component_args[{idx}]` byte out of 0..=255"),
                                "Each `list<u8>` element must be an integer in 0..=255.",
                            )
                        })?;
                    bytes.push(u);
                }
                ComponentArg::ListU8(bytes)
            }
            "list<s32>" | "list<i32>" => {
                let items = v.as_array().ok_or_else(|| {
                    OpError::new(
                        format!("`component_args[{idx}]` list<s32> must be an array"),
                        "Pass an array of i32 integers.",
                    )
                })?;
                let mut xs = Vec::with_capacity(items.len());
                for x in items {
                    let n = x
                        .as_i64()
                        .and_then(|n| i32::try_from(n).ok())
                        .ok_or_else(|| {
                            OpError::new(
                                format!("`component_args[{idx}]` invalid i32 element"),
                                "Each `list<s32>` element must fit in i32.",
                            )
                        })?;
                    xs.push(n);
                }
                ComponentArg::ListS32(xs)
            }
            "list<s64>" | "list<i64>" => {
                let items = v.as_array().ok_or_else(|| {
                    OpError::new(
                        format!("`component_args[{idx}]` list<s64> must be an array"),
                        "Pass an array of i64 integers.",
                    )
                })?;
                let mut xs = Vec::with_capacity(items.len());
                for x in items {
                    let n = x.as_i64().ok_or_else(|| {
                        OpError::new(
                            format!("`component_args[{idx}]` invalid i64 element"),
                            "Each `list<s64>` element must fit in i64.",
                        )
                    })?;
                    xs.push(n);
                }
                ComponentArg::ListS64(xs)
            }
            "list<f32>" => {
                let items = v.as_array().ok_or_else(|| {
                    OpError::new(
                        format!("`component_args[{idx}]` list<f32> must be an array"),
                        "Pass an array of numbers.",
                    )
                })?;
                let mut xs = Vec::with_capacity(items.len());
                for x in items {
                    let n = x.as_f64().map(|f| f as f32).ok_or_else(|| {
                        OpError::new(
                            format!("`component_args[{idx}]` invalid f32 element"),
                            "Each `list<f32>` element must be a number.",
                        )
                    })?;
                    xs.push(n);
                }
                ComponentArg::ListF32(xs)
            }
            other => {
                return Err(OpError::new(
                    format!("unsupported Canonical ABI arg type `{other}`"),
                    "Use `s32`, `s64`, `f32`, `f64`, `list<u8>`, `list<s32>`, `list<s64>`, `list<f32>`, or `string`.",
                ));
            }
        };
        out.push(arg);
    }
    Ok(out)
}

fn scalar_to_json(s: &WasmScalar) -> Value {
    match *s {
        WasmScalar::I32(v) => json!({ "type": "s32", "value": v }),
        WasmScalar::I64(v) => json!({ "type": "s64", "value": v }),
        WasmScalar::F32(v) => json!({ "type": "f32", "value": v }),
        WasmScalar::F64(v) => json!({ "type": "f64", "value": v }),
    }
}

fn verify_expected_scalar(actual: &WasmScalar, expected: &Value) -> Result<(), OpError> {
    let ty = expected
        .get("type")
        .and_then(Value::as_str)
        .unwrap_or("s32");
    let v = expected.get("value").ok_or_else(|| {
        OpError::new(
            "`expect_scalar` missing `value`",
            "Pass `{\"type\": \"s32\", \"value\": 42}`.",
        )
    })?;
    let ok = match (actual, ty.trim()) {
        (WasmScalar::I32(got), "s32" | "i32") => {
            v.as_i64().and_then(|n| i32::try_from(n).ok()) == Some(*got)
        }
        (WasmScalar::I64(got), "s64" | "i64") => v.as_i64() == Some(*got),
        (WasmScalar::F32(got), "f32") => v.as_f64().is_some_and(|e| {
            (e as f32).is_nan() && got.is_nan() || (*got - e as f32).abs() <= 1e-5
        }),
        (WasmScalar::F64(got), "f64") => v
            .as_f64()
            .is_some_and(|e| e.is_nan() && got.is_nan() || (*got - e).abs() <= 1e-5),
        _ => false,
    };
    if !ok {
        return Err(OpError::new(
            format!("component scalar mismatch: expected {expected}, got {actual:?}"),
            "Check component logic or `expect_scalar` assertion.",
        ));
    }
    Ok(())
}
