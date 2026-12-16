//! Single shared execution engine backing both the `manifold` CLI and MCP server.
//!
//! All domain operations produce concise summaries (for chat/CLI humans) paired
//! with typed `serde_json::Value` payloads (`structuredContent` / `--json`), plus
//! actionable error hints so coding agents can self-correct on first retry.

use std::collections::HashSet;
use std::fs;
use std::path::{Path, PathBuf};

use serde::Deserialize;
use serde_json::{json, Value};
use vc_bridge::{SafetensorsLatentDecoder, SafetensorsSpecEncoder, EMBEDDING_DIM};
use vc_ir::decompile::{decompile_module, DecompileLang};
use vc_ir::tokens::decode_tokens;
use vc_ir::Module;
use vc_link::{
    index_builtin_packs, index_wasm_library, index_wit_file, search_behavioral, search_semantic,
    synthesize_linked, LatentSymbolTable, SynthLinkedConfig,
};
use vc_lower_wasm::lower_module;
use vc_refine::{canonicalize_module, EGraphConfig};
use vc_smt::{check_equivalence_with_host, equivalence_query_smtlib, CompiledI32Ir, SolverBackend};
use vc_verify::{CompileLimits, CompiledModule, HostRegistry, Limits, WasmPolicy, MAX_WASM_BYTES};

const MAX_READ_BYTES: u64 = 16 * 1024 * 1024;

#[derive(Clone, Debug, Default)]
pub struct ManifoldConfig {
    pub weights_path: Option<PathBuf>,
    pub encoder_path: Option<PathBuf>,
}

#[derive(Clone, Debug)]
pub struct OpOutcome {
    pub summary: String,
    pub structured: Value,
}

#[derive(Clone, Debug)]
pub struct OpError {
    pub message: String,
    pub hint: String,
}

impl OpError {
    pub fn new(message: impl Into<String>, hint: impl Into<String>) -> Self {
        Self {
            message: message.into(),
            hint: hint.into(),
        }
    }

    pub fn format_agent(&self) -> String {
        format!("{}\nHint: {}", self.message, self.hint)
    }
}

impl std::fmt::Display for OpError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "{}", self.format_agent())
    }
}

impl std::error::Error for OpError {}

#[derive(Clone, Debug, Deserialize)]
struct IoCaseInput {
    args: Vec<i32>,
}

#[derive(Clone, Debug)]
struct CasePair {
    args: Vec<i32>,
    expect_i32: i32,
}

pub struct ManifoldEngine {
    weights_path: Option<PathBuf>,
    encoder_path: Option<PathBuf>,
}

impl ManifoldEngine {
    pub fn new(cfg: ManifoldConfig) -> Self {
        let weights_path = resolve_model_file(
            cfg.weights_path.as_deref(),
            "MANIFOLD_WEIGHTS",
            "models/decoder_v1.safetensors",
        );
        let encoder_path = resolve_model_file(
            cfg.encoder_path.as_deref(),
            "MANIFOLD_ENCODER",
            "models/spec_encoder_v1.safetensors",
        );
        Self {
            weights_path,
            encoder_path,
        }
    }

    /// Single shared dispatcher called by BOTH `manifold` CLI and MCP `tools/call`.
    pub fn execute(&self, tool_name: &str, args: Value) -> Result<OpOutcome, OpError> {
        let obj = args.as_object().ok_or_else(|| {
            OpError::new(
                format!("tool `{tool_name}` arguments must be a JSON object"),
                "Pass a JSON object matching the tool's inputSchema.",
            )
        })?;
        match tool_name {
            "manifold_synth" => self.op_synth(obj),
            "manifold_optimize" => self.op_optimize(obj),
            "manifold_prove_equiv" => self.op_prove_equiv(obj),
            "manifold_decompile" => self.op_decompile(obj),
            "manifold_run" => self.op_run(obj),
            "manifold_link" => self.op_link(obj),
            other => Err(OpError::new(
                format!("unknown manifold tool `{other}`"),
                "Call tools/list (or `manifold tools`) for available tools: manifold_synth, manifold_optimize, manifold_prove_equiv, manifold_decompile, manifold_run, manifold_link.",
            )),
        }
    }

    fn load_decoder(&self) -> Result<SafetensorsLatentDecoder, OpError> {
        let p = self.weights_path.as_ref().ok_or_else(|| {
            OpError::new(
                "decoder checkpoint `models/decoder_v1.safetensors` not found",
                "Pass `--weights <path>` or set `MANIFOLD_WEIGHTS=/path/to/decoder_v1.safetensors`.",
            )
        })?;
        SafetensorsLatentDecoder::from_file(p).map_err(|e| {
            OpError::new(
                format!("failed to load decoder weights `{}`: {e:#}", p.display()),
                "Verify `--weights` / `MANIFOLD_WEIGHTS` points to a valid Safetensors decoder checkpoint.",
            )
        })
    }

    fn load_encoder(&self) -> Option<SafetensorsSpecEncoder> {
        self.encoder_path
            .as_ref()
            .and_then(|p| SafetensorsSpecEncoder::from_file(p).ok())
    }

    fn op_synth(&self, args: &serde_json::Map<String, Value>) -> Result<OpOutcome, OpError> {
        let mut cases = parse_synth_cases(args)?;
        let num_params = cases[0].args.len();
        let ref_mod = match (
            args.get("ref_ir"),
            args.get("ref_ir_path").and_then(Value::as_str),
        ) {
            (Some(v), _) => Some(parse_module_value(v)?),
            (None, Some(p)) => Some(parse_module_path(p)?),
            (None, None) => None,
        };
        let solver = parse_solver(args.get("solver").and_then(Value::as_str))?;
        let link_builtin = args
            .get("link_builtin")
            .and_then(Value::as_bool)
            .unwrap_or(false);
        let link_table = args.get("link_table").and_then(Value::as_str);
        let decompile_lang = parse_opt_lang(args.get("decompile").and_then(Value::as_str))?;
        let pop_size = args
            .get("pop_size")
            .and_then(Value::as_u64)
            .unwrap_or(48)
            .clamp(8, 256) as usize;
        let max_iters = args
            .get("max_iters")
            .and_then(Value::as_u64)
            .unwrap_or(25)
            .clamp(1, 100) as usize;
        let smc_particles = args
            .get("smc_particles")
            .and_then(Value::as_u64)
            .unwrap_or(16)
            .clamp(0, 128) as usize;
        let seed = args.get("seed").and_then(Value::as_u64).unwrap_or(0);
        let fuel = 100_000u64;
        let export_name = "run".to_string();

        let decoder = self.load_decoder()?;
        let spec_encoder = self.load_encoder();
        let link_ctx = if link_builtin || link_table.is_some() {
            Some(
                load_link_context(link_table.map(Path::new), link_builtin, spec_encoder.as_ref(), fuel)
                    .map_err(|e| OpError::new(format!("failed to load link context: {e:#}"), "Verify `link_table` points to a valid `.vlst.json` symbol table or use `link_builtin: true`."))?,
            )
        } else {
            None
        };

        let max_rounds = if ref_mod.is_some() { 5 } else { 1 };
        let mut total_evals = 0usize;
        let mut cegis_rounds = 0usize;
        let mut counterexamples = Vec::new();
        let mut seen_args: HashSet<Vec<i32>> = cases.iter().map(|c| c.args.clone()).collect();
        let z_public = spec_encoder.as_ref().and_then(|enc| {
            let pairs: Vec<(&[i32], i32)> = cases
                .iter()
                .map(|c| (c.args.as_slice(), c.expect_i32))
                .collect();
            enc.encode_cases(num_params, &pairs).ok()
        });
        let mut cur_mu = z_public.clone();
        let mut final_module: Option<Module> = None;
        let mut formal_equiv: Option<bool> = None;
        let mut solver_used: Option<String> = None;
        let mut solved_cases = false;
        let mut link_strategy: Option<String> = None;

        for rnd in 1..=max_rounds {
            cegis_rounds = rnd;
            let sigma = if rnd == 1 { 0.85 } else { 0.95 };
            let round_init: Option<Vec<f32>> = if rnd == 1 || (rnd >= 3 && rnd % 2 == 1) {
                z_public.clone()
            } else {
                match (&cur_mu, &z_public) {
                    (Some(prev), Some(pub_z)) => Some(
                        prev.iter()
                            .zip(pub_z.iter())
                            .map(|(&a, &b)| 0.5 * a + 0.5 * b)
                            .collect(),
                    ),
                    (Some(prev), None) => Some(prev.clone()),
                    _ => None,
                }
            };

            let mut solved_via_link = false;
            if let Some((ref sym_table, ref host_reg)) = link_ctx {
                let pure_1shot = round_init.as_deref().and_then(|mu| {
                    let toks = decoder.decode_tokens_with_params(mu, num_params).ok()?;
                    let sc = score_pure_tokens(&toks, num_params, &cases);
                    (sc.0 >= 1.0).then_some(toks)
                });
                if let Some(toks) = pure_1shot {
                    total_evals += 1;
                    let decoded = decode_tokens(&toks, num_params, &export_name).map_err(ir_err)?;
                    let canon = canonicalize_module(
                        &decoded,
                        EGraphConfig {
                            token_vocab_only: true,
                            ..EGraphConfig::default()
                        },
                    )
                    .map_err(|e| OpError::new(e.to_string(), "Retry synth with more iterations."))?
                    .module;
                    final_module = Some(canon);
                    solved_cases = true;
                    link_strategy = None;
                    solved_via_link = true;
                } else {
                    let case_pairs: Vec<(Vec<i32>, i32)> = cases
                        .iter()
                        .map(|c| (c.args.clone(), c.expect_i32))
                        .collect();
                    let lcfg = SynthLinkedConfig {
                        pop_size: pop_size.min(48),
                        max_iters: max_iters.min(16),
                        smc_particles,
                        fuel,
                        seed: seed.wrapping_add((rnd as u64) * 31),
                        export_name: export_name.clone(),
                        ..SynthLinkedConfig::default()
                    };
                    if let Ok(linked) = synthesize_linked(
                        sym_table,
                        host_reg,
                        Some(&decoder),
                        spec_encoder.as_ref(),
                        &case_pairs,
                        &lcfg,
                    ) {
                        total_evals += linked.evaluations;
                        final_module = Some(linked.module);
                        solved_cases = true;
                        link_strategy = Some(linked.strategy);
                        solved_via_link = true;
                    }
                }
            }

            if !solved_via_link {
                let (toks, best_z, used, solved) = cem_search(
                    &decoder,
                    num_params,
                    &cases,
                    round_init.as_deref(),
                    sigma,
                    pop_size,
                    max_iters,
                    smc_particles,
                    seed.wrapping_add((rnd as u64) * 31),
                )
                .map_err(|e| {
                    OpError::new(
                        e.to_string(),
                        "Try increasing pop_size/max_iters or adding clarifying I/O examples.",
                    )
                })?;
                total_evals += used;
                cur_mu = Some(best_z);
                let decoded = decode_tokens(&toks, num_params, &export_name).map_err(ir_err)?;
                let canon = canonicalize_module(
                    &decoded,
                    EGraphConfig {
                        token_vocab_only: true,
                        ..EGraphConfig::default()
                    },
                )
                .map_err(|e| OpError::new(e.to_string(), "e-graph optimization failed"))?
                .module;
                final_module = Some(canon);
                solved_cases = solved;
                link_strategy = None;
            }

            if !solved_cases {
                break;
            }
            let Some(ref spec_mod) = ref_mod else {
                break;
            };
            let canon = final_module.as_ref().expect("final_module set");
            let eq = if let Some((_, ref host_reg)) = link_ctx {
                let host_eval = |m: &str, n: &str, a: &[i32]| host_reg.invoke_i32(m, n, a);
                check_equivalence_with_host(spec_mod, canon, solver, Some(&host_eval))
            } else {
                check_equivalence_with_host(spec_mod, canon, solver, None)
            }
            .map_err(|e| {
                OpError::new(
                    format!("SMT equivalence check failed: {e:#}"),
                    "Check reference signature matches target arity.",
                )
            })?;
            solver_used = Some(eq.solver.clone());
            formal_equiv = Some(eq.equivalent);
            if eq.equivalent {
                break;
            }
            let Some(cx) = eq.counterexample else {
                break;
            };
            if !seen_args.insert(cx.args.clone()) {
                break;
            }
            counterexamples.push(json!({
                "args": cx.args,
                "expect_i32": cx.spec_output,
                "got_i32": cx.candidate_output,
            }));
            cases.push(CasePair {
                args: cx.args,
                expect_i32: cx.spec_output,
            });
        }

        let module = final_module.ok_or_else(|| {
            OpError::new(
                "synthesis produced no candidate",
                "Check I/O example consistency or set `link_builtin: true` if external operations like popcnt/gcd are needed.",
            )
        })?;
        let wasm = lower_module(&module).map_err(|e| {
            OpError::new(
                format!("Wasm lowering failed: {e:#}"),
                "Inspect Program IR validity.",
            )
        })?;
        let passed = verify_wasm_cases(
            &module,
            &wasm,
            &cases,
            fuel,
            link_ctx.as_ref().map(|(_, r)| r),
        )?;

        if let Some(vcir_out) = args.get("output_vcir").and_then(Value::as_str) {
            let txt = serde_json::to_string_pretty(&module)
                .map_err(|e| OpError::new(e.to_string(), "Failed to serialize IR"))?;
            fs::write(vcir_out, format!("{txt}\n")).map_err(|e| {
                OpError::new(
                    format!("write `{vcir_out}` failed: {e}"),
                    "Check output directory permissions.",
                )
            })?;
        }
        if let Some(wasm_out) = args.get("output_wasm").and_then(Value::as_str) {
            fs::write(wasm_out, &wasm).map_err(|e| {
                OpError::new(
                    format!("write `{wasm_out}` failed: {e}"),
                    "Check output directory permissions.",
                )
            })?;
        }

        let decompiled = match decompile_lang {
            Some(lang) => Some(decompile_module(&module, lang).map_err(|e| {
                OpError::new(
                    format!("decompile failed: {e}"),
                    "Synthesized IR contains constructs outside decompiler subset.",
                )
            })?),
            None => None,
        };

        let all_ok = (passed == cases.len()) && formal_equiv.unwrap_or(true);
        let structured = json!({
            "ok": all_ok,
            "solved_cases": solved_cases,
            "link_strategy": link_strategy,
            "formal_equivalent": formal_equiv,
            "solver": solver_used,
            "cegis_rounds": cegis_rounds,
            "counterexamples": counterexamples,
            "evaluations": total_evals,
            "cases_passed": passed,
            "cases_total": cases.len(),
            "wasm_bytes": wasm.len(),
            "decompiled": decompiled,
            "module": module,
        });

        let mut summary = format!(
            "synth: ok={all_ok} cases={passed}/{} evals={total_evals} wasm={}B{}{}",
            cases.len(),
            wasm.len(),
            link_strategy
                .as_deref()
                .map(|s| format!(" link={s}"))
                .unwrap_or_default(),
            formal_equiv
                .map(|eq| format!(" equiv={eq} ({})", solver_used.as_deref().unwrap_or("auto")))
                .unwrap_or_default()
        );
        if let Some(code) = &decompiled {
            summary.push('\n');
            summary.push_str(code);
        }

        if !all_ok {
            return Err(OpError::new(
                format!(
                    "synthesis failed to satisfy all constraints ({passed}/{} passed, formal_equiv={formal_equiv:?})",
                    cases.len()
                ),
                "Try `link_builtin: true`, add 1-2 boundary I/O examples, or increase `pop_size`/`max_iters`. Note: `vc-ir` synthesis currently targets scalar `i32` functions.",
            ));
        }
        Ok(OpOutcome {
            summary,
            structured,
        })
    }

    fn op_optimize(&self, args: &serde_json::Map<String, Value>) -> Result<OpOutcome, OpError> {
        let module = load_single_module(args, "ir", "ir_path")?;
        let token_vocab = args
            .get("token_vocab")
            .and_then(Value::as_bool)
            .unwrap_or(false);
        let decompile_lang = parse_opt_lang(args.get("decompile").and_then(Value::as_str))?;

        let orig_wasm = lower_module(&module).map(|w| w.len()).unwrap_or(0);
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

    fn op_prove_equiv(&self, args: &serde_json::Map<String, Value>) -> Result<OpOutcome, OpError> {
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
                OpError::new(format!("SMT lowering failed: {e:#}"), "Ensure both modules share identical signatures and use supported i32/call_import ops.")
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
            let (_tbl, reg) =
                load_link_context(link_table.map(Path::new), link_builtin, None, 50_000)
                    .map_err(|e| OpError::new(format!("link context failed: {e:#}"), "Check link_table path."))?;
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

    fn op_decompile(&self, args: &serde_json::Map<String, Value>) -> Result<OpOutcome, OpError> {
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

    fn op_run(&self, args: &serde_json::Map<String, Value>) -> Result<OpOutcome, OpError> {
        let arg_vals: Vec<i32> = args
            .get("args")
            .and_then(Value::as_array)
            .ok_or_else(|| OpError::new("missing required `args` array", "Provide `args` as an array of i32 integers matching the function arity, e.g. `[40, 2]`."))?
            .iter()
            .map(|v| {
                v.as_i64()
                    .and_then(|n| i32::try_from(n).ok())
                    .ok_or_else(|| OpError::new(format!("invalid i32 argument `{v}`"), "All entries in `args` must fit in signed 32-bit integer range."))
            })
            .collect::<Result<Vec<i32>, OpError>>()?;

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

        let wasm_bytes = match (
            args.get("ir"),
            args.get("ir_path").and_then(Value::as_str),
            args.get("wasm_path").and_then(Value::as_str),
        ) {
            (Some(v), _, _) => {
                let m = parse_module_value(v)?;
                lower_module(&m).map_err(|e| {
                    OpError::new(format!("lower failed: {e:#}"), "Check IR validity.")
                })?
            }
            (None, Some(p), _) => {
                let m = parse_module_path(p)?;
                lower_module(&m).map_err(|e| {
                    OpError::new(format!("lower failed: {e:#}"), "Check IR file validity.")
                })?
            }
            (None, None, Some(wpath)) => read_bounded_bytes(Path::new(wpath))?,
            (None, None, None) => {
                return Err(OpError::new(
                    "missing module input",
                    "Supply one of `ir` (inline JSON object), `ir_path` (.vcir file), or `wasm_path` (.wasm file).",
                ));
            }
        };

        let limits = Limits {
            fuel,
            max_wall_ms: wall_ms,
        };
        let got = if link_builtin || link_table.is_some() {
            let (_tbl, reg) =
                load_link_context(link_table.map(Path::new), link_builtin, None, fuel).map_err(
                    |e| {
                        OpError::new(
                            format!("host link failed: {e:#}"),
                            "Verify `link_table` or `link_builtin`.",
                        )
                    },
                )?;
            let compiled = CompiledModule::new_with_host(
                &wasm_bytes,
                WasmPolicy {
                    allow_imports: true,
                    allow_memory: false,
                    allow_tables: false,
                },
                CompileLimits::default(),
                &reg,
            )
            .map_err(|e| {
                OpError::new(
                    format!("Wasm compile/policy failed: {e:#}"),
                    "Check Wasm policy or supply missing capabilities.",
                )
            })?;
            compiled
                .invoke_i32_return_with_host(export, &arg_vals, limits, &reg)
                .map_err(|e| {
                    OpError::new(
                        format!("Wasm trap/error: {e:#}"),
                        "Check `export` name, `args` arity, or increase `fuel`.",
                    )
                })?
        } else {
            CompiledModule::new(&wasm_bytes)
                .map_err(|e| {
                    OpError::new(
                        format!("Wasm compile/policy failed: {e:#}"),
                        "If this Wasm declares host imports, pass `link_builtin: true` or `link_table`.",
                    )
                })?
                .invoke_i32_return(export, &arg_vals, limits)
                .map_err(|e| OpError::new(format!("Wasm execution failed: {e:#}"), "Check `export` name, `args` arity, or increase `fuel`."))?
        };

        let matched_expect = expect.map(|e| got == e);
        if matched_expect == Some(false) {
            return Err(OpError::new(
                format!("execution returned {got}, expected {}", expect.unwrap()),
                "Inspect inputs or use `manifold_prove_equiv` / `manifold_synth` to diagnose mismatch.",
            ));
        }

        Ok(OpOutcome {
            summary: format!("{got}"),
            structured: json!({
                "ok": true,
                "result_i32": got,
                "matched_expect": matched_expect,
                "wasm_bytes": wasm_bytes.len(),
            }),
        })
    }

    fn op_link(&self, args: &serde_json::Map<String, Value>) -> Result<OpOutcome, OpError> {
        let action = args.get("action").and_then(Value::as_str).ok_or_else(|| {
            OpError::new(
                "missing required `action`",
                "Use `action`: `list_builtin`, `search`, or `index`.",
            )
        })?;
        let enc = self.load_encoder();

        match action {
            "list_builtin" => {
                let mut table = LatentSymbolTable::new();
                let n = index_builtin_packs(&mut table, None).map_err(|e| {
                    OpError::new(e.to_string(), "Failed to inspect builtin registry.")
                })?;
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
                let (table, _) =
                    load_link_context(table_path.map(Path::new), use_builtin, enc.as_ref(), 50_000)
                        .map_err(|e| {
                            OpError::new(
                                format!("load symbol table failed: {e:#}"),
                                "Pass a valid `table_path` or set `builtin: true`.",
                            )
                        })?;

                let matches = if let Some(q) = args.get("query").and_then(Value::as_str) {
                    search_semantic(&table, q, top_k)
                } else if let Some(io_raw) = args.get("io").and_then(Value::as_str) {
                    let cases = parse_inline_io(io_raw)?;
                    let arity = cases[0].args.len();
                    let refs: Vec<(&[i32], i32)> = cases
                        .iter()
                        .map(|c| (c.args.as_slice(), c.expect_i32))
                        .collect();
                    search_behavioral(&table, arity, &refs, enc.as_ref(), top_k).map_err(|e| {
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
                    index_builtin_packs(&mut table, enc.as_ref())
                        .map_err(|e| OpError::new(e.to_string(), "Failed indexing builtins."))?;
                }
                for spec in wasms {
                    let (ns, raw_p) = spec.split_once('=').ok_or_else(|| {
                        OpError::new(
                            format!("invalid wasm spec `{spec}`"),
                            "Use `NAMESPACE=PATH.wasm` format, e.g. `ext.dsp=./lib.wasm`.",
                        )
                    })?;
                    index_wasm_library(
                        &mut table,
                        Path::new(raw_p.trim()),
                        ns.trim(),
                        enc.as_ref(),
                        fuel,
                    )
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
                    }),
                })
            }
            other => Err(OpError::new(
                format!("unknown link action `{other}`"),
                "Use `action`: `list_builtin`, `search`, or `index`.",
            )),
        }
    }
}

fn resolve_model_file(
    explicit: Option<&Path>,
    env_key: &str,
    rel_default: &str,
) -> Option<PathBuf> {
    if let Some(p) = explicit {
        return Some(p.to_path_buf());
    }
    if let Ok(env_val) = std::env::var(env_key) {
        let p = PathBuf::from(env_val);
        if p.is_file() {
            return Some(p);
        }
    }
    let rel = PathBuf::from(rel_default);
    if rel.is_file() {
        return Some(rel);
    }
    if let Ok(exe) = std::env::current_exe() {
        for ancestor in exe.ancestors().skip(1) {
            let cand = ancestor.join(rel_default);
            if cand.is_file() {
                return Some(cand);
            }
        }
    }
    let manifest_cand = Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("../..")
        .join(rel_default);
    if manifest_cand.is_file() {
        return Some(manifest_cand);
    }
    None
}

fn read_bounded_bytes(path: &Path) -> Result<Vec<u8>, OpError> {
    use std::io::Read;
    let f = fs::File::open(path).map_err(|e| {
        OpError::new(
            format!("cannot open `{}`: {e}", path.display()),
            "Verify the file path exists and is readable.",
        )
    })?;
    let mut buf = Vec::new();
    f.take(MAX_READ_BYTES + 1)
        .read_to_end(&mut buf)
        .map_err(|e| {
            OpError::new(
                format!("failed reading `{}`: {e}", path.display()),
                "Check permissions.",
            )
        })?;
    if buf.len() > MAX_WASM_BYTES {
        return Err(OpError::new(
            format!(
                "file `{}` exceeds {MAX_WASM_BYTES} byte limit",
                path.display()
            ),
            "Use smaller Program IR or Wasm modules.",
        ));
    }
    Ok(buf)
}

fn parse_module_value(val: &Value) -> Result<Module, OpError> {
    let module: Module = serde_json::from_value(val.clone()).map_err(|e| {
        OpError::new(
            format!("invalid Program IR JSON: {e}"),
            "Read resource `manifold://ir/schema` for the exact Program IR v2 JSON schema.",
        )
    })?;
    vc_ir::validate_module(&module).map_err(ir_err)?;
    Ok(module)
}

fn parse_module_path(raw: &str) -> Result<Module, OpError> {
    let bytes = read_bounded_bytes(Path::new(raw))?;
    let module = Module::parse_json_slice(&bytes).map_err(|e| {
        OpError::new(
            format!("invalid Program IR JSON in `{raw}`: {e}"),
            "Read resource `manifold://ir/schema` for the exact Program IR v2 JSON schema.",
        )
    })?;
    vc_ir::validate_module(&module).map_err(ir_err)?;
    Ok(module)
}

fn load_single_module(
    args: &serde_json::Map<String, Value>,
    inline_key: &str,
    path_key: &str,
) -> Result<Module, OpError> {
    match (args.get(inline_key), args.get(path_key).and_then(Value::as_str)) {
        (Some(v), _) => parse_module_value(v),
        (None, Some(p)) => parse_module_path(p),
        (None, None) => Err(OpError::new(
            format!("missing `{inline_key}` or `{path_key}`"),
            format!("Provide either an inline `{inline_key}` Program IR v2 JSON object or `{path_key}` file path."),
        )),
    }
}

fn ir_err<E: std::fmt::Display>(err: E) -> OpError {
    OpError::new(
        format!("IR validation error: {err}"),
        "Check resource `manifold://ir/schema` or `manifold://diagnostics/catalog` for VCIR_* repair steps.",
    )
}

fn parse_opt_lang(raw: Option<&str>) -> Result<Option<DecompileLang>, OpError> {
    match raw {
        Some(s) => Ok(Some(parse_lang(s)?)),
        None => Ok(None),
    }
}

fn parse_lang(raw: &str) -> Result<DecompileLang, OpError> {
    match raw.trim().to_ascii_lowercase().as_str() {
        "expr" => Ok(DecompileLang::Expr),
        "rust" => Ok(DecompileLang::Rust),
        "python" => Ok(DecompileLang::Python),
        "c" => Ok(DecompileLang::C),
        other => Err(OpError::new(
            format!("unsupported decompile language `{other}`"),
            "Use one of: `expr`, `rust`, `python`, `c`.",
        )),
    }
}

fn parse_solver(raw: Option<&str>) -> Result<SolverBackend, OpError> {
    let s = raw.unwrap_or("auto");
    SolverBackend::parse_name(s).ok_or_else(|| {
        OpError::new(
            format!("unsupported SMT solver `{s}`"),
            "Use one of: `auto`, `z3`, `bitwuzla`, `fuzz`.",
        )
    })
}

fn parse_inline_io(raw: &str) -> Result<Vec<CasePair>, OpError> {
    let mut cases = Vec::new();
    for entry in raw.split(';').map(str::trim).filter(|s| !s.is_empty()) {
        let (lhs, rhs) = entry.split_once("->").ok_or_else(|| {
            OpError::new(
                format!("malformed `--io` entry `{entry}`"),
                "Format entries as `a,b->out; ...` (or `->42` for 0-arg constants).",
            )
        })?;
        let expect_i32 = rhs.trim().parse::<i32>().map_err(|_| {
            OpError::new(
                format!("invalid i32 expectation `{}` in `{entry}`", rhs.trim()),
                "Output expectations must fit in signed 32-bit integers.",
            )
        })?;
        let lhs_trim = lhs.trim();
        let args = if lhs_trim.is_empty() || lhs_trim == "()" {
            Vec::new()
        } else {
            lhs_trim
                .split(',')
                .map(|tok| {
                    tok.trim().parse::<i32>().map_err(|_| {
                        OpError::new(
                            format!("invalid i32 argument `{tok}` in `{entry}`"),
                            "Comma-separated input args must fit in i32.",
                        )
                    })
                })
                .collect::<Result<Vec<i32>, OpError>>()?
        };
        cases.push(CasePair { args, expect_i32 });
    }
    if cases.is_empty() {
        return Err(OpError::new(
            "`io` specification is empty",
            "Provide at least one `args->expect_i32` example, e.g. \"1,2->3; 40,2->42\".",
        ));
    }
    let arity = cases[0].args.len();
    for (i, c) in cases.iter().enumerate() {
        if c.args.len() != arity {
            return Err(OpError::new(
                format!(
                    "inconsistent input arity at case {i}: got {}, expected {arity}",
                    c.args.len()
                ),
                "Every I/O example must have the same number of input arguments.",
            ));
        }
    }
    Ok(cases)
}

fn parse_synth_cases(args: &serde_json::Map<String, Value>) -> Result<Vec<CasePair>, OpError> {
    if let Some(io_raw) = args.get("io").and_then(Value::as_str) {
        return parse_inline_io(io_raw);
    }
    if let Some(arr) = args.get("cases").and_then(Value::as_array) {
        let mut out = Vec::with_capacity(arr.len());
        for item in arr {
            let args_val = item
                .get("args")
                .and_then(|v| serde_json::from_value::<IoCaseInput>(json!({ "args": v })).ok())
                .ok_or_else(|| {
                    OpError::new(
                        "invalid `cases` item",
                        "Each item needs `{args: [i32...], expect_i32: i32}`.",
                    )
                })?;
            let exp = item
                .get("expect_i32")
                .and_then(Value::as_i64)
                .and_then(|n| i32::try_from(n).ok())
                .ok_or_else(|| {
                    OpError::new(
                        "missing/invalid `expect_i32` in case",
                        "Each case requires signed 32-bit `expect_i32`.",
                    )
                })?;
            out.push(CasePair {
                args: args_val.args,
                expect_i32: exp,
            });
        }
        if out.is_empty() {
            return Err(OpError::new(
                "`cases` cannot be empty",
                "Provide at least one I/O example.",
            ));
        }
        let arity = out[0].args.len();
        if !out.iter().all(|c| c.args.len() == arity) {
            return Err(OpError::new(
                "inconsistent arity across `cases`",
                "Ensure every case has identical `args` length.",
            ));
        }
        return Ok(out);
    }
    Err(OpError::new(
        "missing behavioral specification (`io` or `cases`)",
        "Pass `io: \"1,2->3; 40,2->42\"` or structured `cases: [{args: [1,2], expect_i32: 3}]`.",
    ))
}

fn load_link_context(
    table_path: Option<&Path>,
    include_builtin: bool,
    encoder: Option<&SafetensorsSpecEncoder>,
    fuel_per_call: u64,
) -> anyhow::Result<(LatentSymbolTable, HostRegistry)> {
    let mut table = match table_path {
        Some(p) => LatentSymbolTable::load_json(p)?,
        None => LatentSymbolTable::new(),
    };
    if include_builtin {
        index_builtin_packs(&mut table, encoder)?;
    }
    let base_dir = table_path.and_then(|p| p.parent());
    let registry = table.build_host_registry(base_dir, fuel_per_call)?;
    Ok((table, registry))
}

fn verify_wasm_cases(
    module: &Module,
    wasm: &[u8],
    cases: &[CasePair],
    fuel: u64,
    host_reg: Option<&HostRegistry>,
) -> Result<usize, OpError> {
    let (compiled, allow_keys) = if module.imports.is_empty() {
        (
            CompiledModule::new(wasm)
                .map_err(|e| OpError::new(e.to_string(), "Wasm compile failed"))?,
            None,
        )
    } else {
        let reg = host_reg.ok_or_else(|| {
            OpError::new(
                "imported module lacks host registry",
                "Pass `link_builtin: true` or `link_table`.",
            )
        })?;
        let keys: Vec<(String, String)> = module
            .imports
            .iter()
            .map(|i| (i.module.clone(), i.name.clone()))
            .collect();
        let least_priv = reg
            .allow_only(&keys)
            .map_err(|e| OpError::new(e.to_string(), "Host capability missing."))?;
        let c = CompiledModule::new_with_host(
            wasm,
            WasmPolicy {
                allow_imports: true,
                allow_memory: false,
                allow_tables: false,
            },
            CompileLimits::default(),
            &least_priv,
        )
        .map_err(|e| OpError::new(e.to_string(), "Wasm host compile failed"))?;
        (c, Some(least_priv))
    };

    let mut sess = match &allow_keys {
        Some(least_priv) => compiled.prepare_invoke_with_host(&module.export_name, least_priv),
        None => compiled.prepare_invoke(&module.export_name),
    }
    .map_err(|e| OpError::new(e.to_string(), "Wasm instantiate failed"))?;

    let mut passed = 0usize;
    for c in cases {
        if let Ok(got) = sess.invoke_i32_return(
            &c.args,
            Limits {
                fuel,
                max_wall_ms: None,
            },
        ) {
            if got == c.expect_i32 {
                passed += 1;
            }
        }
    }
    Ok(passed)
}

struct SplitMix64(u64);
impl SplitMix64 {
    fn next_u64(&mut self) -> u64 {
        self.0 = self.0.wrapping_add(0x9E37_79B9_7F4A_7C15);
        let mut z = self.0;
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        z ^ (z >> 31)
    }
    fn next_norm_pair(&mut self) -> (f32, f32) {
        let u1 = (((self.next_u64() >> 11) as f64 + 0.5) / ((1u64 << 53) as f64)).max(1e-12);
        let u2 = ((self.next_u64() >> 11) as f64) / ((1u64 << 53) as f64);
        let r = (-2.0 * u1.ln()).sqrt();
        let theta = 2.0 * std::f64::consts::PI * u2;
        ((r * theta.cos()) as f32, (r * theta.sin()) as f32)
    }
}

fn score_pure_tokens(toks: &[usize], num_params: usize, cases: &[CasePair]) -> (f64, f64, isize) {
    let Ok(m) = decode_tokens(toks, num_params, "run") else {
        return (0.0, -1e9, -(toks.len() as isize));
    };
    let Ok(ir) = CompiledI32Ir::new(&m) else {
        return (0.0, -1e9, -(toks.len() as isize));
    };
    let mut passed = 0usize;
    let mut err = 0.0f64;
    for c in cases {
        match ir.eval(&c.args) {
            Ok(got) => {
                if got == c.expect_i32 {
                    passed += 1;
                }
                err += (1.0 + (got as i64 - c.expect_i32 as i64).abs() as f64).ln();
            }
            Err(_) => err += 50.0,
        }
    }
    let n = cases.len().max(1) as f64;
    (passed as f64 / n, -(err / n), -(toks.len() as isize))
}

#[allow(clippy::too_many_arguments)]
fn cem_search(
    decoder: &SafetensorsLatentDecoder,
    num_params: usize,
    cases: &[CasePair],
    init_mu: Option<&[f32]>,
    init_sigma: f32,
    pop_size: usize,
    max_iters: usize,
    smc_particles: usize,
    seed: u64,
) -> anyhow::Result<(Vec<usize>, Vec<f32>, usize, bool)> {
    let pop_n = pop_size.max(8);
    let elite_k = (pop_n / 5).max(3).min(pop_n);
    let mut mu = init_mu
        .map(|v| v.to_vec())
        .unwrap_or_else(|| vec![0.0f32; EMBEDDING_DIM]);
    let mut sigma = vec![init_sigma; EMBEDDING_DIM];
    let mut rng = SplitMix64(seed ^ 0xA5A5_5A5A_1234_5678);
    let mut seen: HashSet<Vec<usize>> = HashSet::new();
    let mut best_score = (-1.0f64, -1e9f64, isize::MIN);
    let mut best_tokens = Vec::new();
    let mut best_z = mu.clone();
    let mut evals = 0usize;

    if smc_particles > 0 {
        if let Ok(particles) = decoder.decode_tokens_smc(&mu, num_params, smc_particles, 1.0, seed)
        {
            for (toks, _) in particles {
                if seen.insert(toks.clone()) {
                    evals += 1;
                    let sc = score_pure_tokens(&toks, num_params, cases);
                    if sc > best_score {
                        best_score = sc;
                        best_tokens = toks;
                        best_z = mu.clone();
                    }
                    if sc.0 >= 1.0 {
                        return Ok((best_tokens, best_z, evals, true));
                    }
                }
            }
        }
    }

    for _ in 0..max_iters.max(1) {
        let mut pop = Vec::with_capacity(pop_n);
        pop.push(mu.clone());
        while pop.len() < pop_n {
            let mut z = Vec::with_capacity(EMBEDDING_DIM);
            let mut d = 0;
            while d < EMBEDDING_DIM {
                let (n0, n1) = rng.next_norm_pair();
                z.push((mu[d] + sigma[d] * n0).clamp(-4.0, 4.0));
                if d + 1 < EMBEDDING_DIM {
                    z.push((mu[d + 1] + sigma[d + 1] * n1).clamp(-4.0, 4.0));
                }
                d += 2;
            }
            pop.push(z);
        }

        let mut scored = Vec::with_capacity(pop_n);
        for (idx, z) in pop.iter().enumerate() {
            let toks = decoder.decode_tokens_with_params(z, num_params)?;
            if seen.insert(toks.clone()) {
                evals += 1;
            }
            let sc = score_pure_tokens(&toks, num_params, cases);
            if sc > best_score {
                best_score = sc;
                best_tokens = toks.clone();
                best_z = z.clone();
            }
            scored.push((sc, idx));
        }

        if best_score.0 >= 1.0 {
            return Ok((best_tokens, best_z, evals, true));
        }

        scored.sort_by(|a, b| {
            b.0 .0
                .total_cmp(&a.0 .0)
                .then_with(|| b.0 .1.total_cmp(&a.0 .1))
                .then_with(|| b.0 .2.cmp(&a.0 .2))
        });

        let inv_k = 1.0 / (elite_k as f32);
        let mut new_mu = vec![0.0f32; EMBEDDING_DIM];
        for &(_, idx) in &scored[..elite_k] {
            for d in 0..EMBEDDING_DIM {
                new_mu[d] += pop[idx][d];
            }
        }
        for m in &mut new_mu {
            *m *= inv_k;
        }
        let mut new_var = vec![0.0f32; EMBEDDING_DIM];
        for &(_, idx) in &scored[..elite_k] {
            for d in 0..EMBEDDING_DIM {
                let diff = pop[idx][d] - new_mu[d];
                new_var[d] += diff * diff;
            }
        }
        for d in 0..EMBEDDING_DIM {
            mu[d] = 0.7 * new_mu[d] + 0.3 * mu[d];
            sigma[d] =
                (0.7 * ((new_var[d] * inv_k).sqrt() + 0.08) + 0.3 * sigma[d]).clamp(0.08, 0.90);
        }
    }

    Ok((best_tokens, best_z, evals, best_score.0 >= 1.0))
}
