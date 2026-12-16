//! Zero-Python pure-Rust latent program synthesis (`vectorc synth`):
//! inline I/O specs -> Safetensors CEM + SMC decoding -> fast in-process evaluation ->
//! `egg` e-graph canonicalization -> optional `vc-smt` CEGIS proof -> Wasmtime check ->
//! optional lazy human-readable decompilation.

use std::collections::HashSet;
use std::path::PathBuf;

use anyhow::{bail, Context, Result};
use clap::Args;
use vc_bridge::{SafetensorsLatentDecoder, SafetensorsSpecEncoder};
use vc_ir::decompile::{decompile_module, DecompileLang};
use vc_ir::tokens::decode_tokens;
use vc_ir::Module;
use vc_link::{synthesize_linked, SynthLinkedConfig};
use vc_manifold::ops::common::{parse_inline_io as parse_manifold_io, CasePair};
use vc_manifold::ops::synth::{cem_search, score_pure_tokens};
use vc_refine::const_opt::synthesize_with_flexible_constants;
use vc_refine::{canonicalize_module, EGraphConfig};
use vc_smt::{check_equivalence_with_host, SolverBackend};
use vc_verify::{CompiledModule, Limits, WasmPolicy};

use crate::link::load_link_context;
use crate::oracle::{evaluate_module, read_bounded, BenchCase, CheckSummary};
use crate::{ensure_wasm_emit_size, load_check_cases, DecompileLangCli, SolverBackendCli};

#[derive(Args)]
pub struct SynthArgs {
    /// Inline I/O shorthand, e.g. `"1,2->3; 40,2->42; -1,1->0"`.
    #[arg(long, allow_hyphen_values = true, conflicts_with_all = ["spec", "manifest"])]
    pub io: Option<String>,
    /// Behavioral spec JSON (`cases` array).
    #[arg(long, conflicts_with_all = ["io", "manifest"])]
    pub spec: Option<PathBuf>,
    /// Benchmark manifest JSON (`cases`, `export`, `fuel`).
    #[arg(short = 'm', long, conflicts_with_all = ["io", "spec"])]
    pub manifest: Option<PathBuf>,
    /// Safetensors decoder checkpoint path.
    #[arg(long, default_value = "models/decoder_v1.safetensors")]
    pub weights: PathBuf,
    /// Optional Safetensors `SpecEncoder` checkpoint (auto-loaded if present for fast 1-shot prior).
    #[arg(long, default_value = "models/spec_encoder_v1.safetensors")]
    pub encoder: PathBuf,
    /// Optional reference `.vcir` to enable formal CEGIS equivalence checking (`vc-smt`).
    #[arg(long = "ref-ir")]
    pub ref_ir: Option<PathBuf>,
    /// Equivalence solver backend when `--ref-ir` is provided.
    #[arg(long, value_enum, default_value_t = SolverBackendCli::Auto)]
    pub solver: SolverBackendCli,
    /// Population size per CEM iteration.
    #[arg(long, default_value_t = 48)]
    pub pop_size: usize,
    /// Maximum CEM iterations per CEGIS round.
    #[arg(long, default_value_t = 25)]
    pub max_iters: usize,
    /// SMC particle count on top candidates (0 disables SMC warm-start).
    #[arg(long, default_value_t = 16)]
    pub smc_particles: usize,
    /// PRNG seed for deterministic search.
    #[arg(long, default_value_t = 0)]
    pub seed: u64,
    /// Optional human-readable decompilation language (`expr`, `rust`, `python`, `c`).
    #[arg(long, value_enum)]
    pub decompile: Option<DecompileLangCli>,
    /// Enable Latent Dynamic Linking against built-in capability packs (`std.math`, `std.bits`, `std.hash`, `std.signal`).
    #[arg(long = "link-builtin")]
    pub link_builtin: bool,
    /// Enable Latent Dynamic Linking against an indexed `.vlst.json` latent symbol table.
    #[arg(long = "link")]
    pub link_table: Option<PathBuf>,
    /// Write synthesized canonical `.vcir` here.
    #[arg(short = 'o', long)]
    pub output: Option<PathBuf>,
    /// Also compile and write verified `.wasm` here.
    #[arg(long)]
    pub wasm_out: Option<PathBuf>,
    /// Machine-readable JSON output.
    #[arg(long)]
    pub json: bool,
}

/// Parse inline `--io "1,2->3; 40,2->42; -1,1->0"` or zero-arg `"->42"`.
pub fn parse_inline_io(raw: &str) -> Result<Vec<BenchCase>> {
    let pairs = parse_manifold_io(raw).map_err(|e| anyhow::anyhow!("{e}"))?;
    Ok(pairs
        .into_iter()
        .map(|p| BenchCase {
            args: p.args,
            expect_i32: p.expect_i32,
        })
        .collect())
}

fn to_case_pairs(cases: &[BenchCase]) -> Vec<CasePair> {
    cases
        .iter()
        .map(|c| CasePair {
            args: c.args.clone(),
            expect_i32: c.expect_i32,
        })
        .collect()
}

pub fn run_synth(args: &SynthArgs) -> Result<()> {
    let (export_name, fuel, mut cases) = if let Some(io_raw) = args.io.as_deref() {
        ("run".to_string(), 100_000u64, parse_inline_io(io_raw)?)
    } else {
        load_check_cases(args.spec.as_deref(), args.manifest.as_deref())?
    };

    let ref_module: Option<Module> = if let Some(ref_path) = args.ref_ir.as_ref() {
        let bytes = read_bounded(ref_path)?;
        Some(
            Module::parse_json_slice(&bytes)
                .with_context(|| format!("parse --ref-ir {}", ref_path.display()))?,
        )
    } else {
        None
    };

    let num_params = cases[0].args.len();
    let decoder = SafetensorsLatentDecoder::from_file(&args.weights)
        .with_context(|| format!("load weights {}", args.weights.display()))?;
    let spec_encoder = if args.encoder.is_file() {
        Some(
            SafetensorsSpecEncoder::from_file(&args.encoder)
                .with_context(|| format!("load encoder {}", args.encoder.display()))?,
        )
    } else {
        None
    };
    let link_ctx = if args.link_builtin || args.link_table.is_some() {
        Some(load_link_context(
            args.link_table.as_deref(),
            args.link_builtin,
            spec_encoder.as_ref(),
            fuel,
        )?)
    } else {
        None
    };
    let backend: SolverBackend = args.solver.into();

    let max_rounds = if ref_module.is_some() { 5 } else { 1 };
    let mut total_evals = 0usize;
    let mut cegis_rounds = 0usize;
    let mut counterexamples = Vec::new();
    let mut seen_args: HashSet<Vec<i32>> = cases.iter().map(|c| c.args.clone()).collect();

    let mut cur_mu: Option<Vec<f32>> = if let Some(enc) = spec_encoder.as_ref() {
        let pairs: Vec<(&[i32], i32)> = cases
            .iter()
            .map(|c| (c.args.as_slice(), c.expect_i32))
            .collect();
        Some(enc.encode_cases(num_params, &pairs)?)
    } else {
        None
    };
    let z_public = cur_mu.clone();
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

        let case_pairs_struct = to_case_pairs(&cases);
        let mut solved_via_link = false;
        if let Some((ref sym_table, ref host_reg)) = link_ctx {
            // Fast 1-shot check: if pure latent decoding already solves all cases without imports, prefer self-contained IR.
            let pure_1shot = round_init.as_deref().and_then(|mu| {
                let toks = decoder.decode_tokens_with_params(mu, num_params).ok()?;
                let sc = score_pure_tokens(&toks, num_params, &case_pairs_struct);
                (sc.0 >= 1.0).then_some(toks)
            });
            if let Some(toks) = pure_1shot {
                total_evals += 1;
                let decoded = decode_tokens(&toks, num_params, &export_name)?;
                let canon = canonicalize_module(
                    &decoded,
                    EGraphConfig {
                        token_vocab_only: true,
                        ..EGraphConfig::default()
                    },
                )?
                .module;
                final_module = Some(canon.clone());
                solved_cases = true;
                link_strategy = None;
                solved_via_link = true;
            } else {
                let case_pairs: Vec<(Vec<i32>, i32)> = cases
                    .iter()
                    .map(|c| (c.args.clone(), c.expect_i32))
                    .collect();
                let lcfg = SynthLinkedConfig {
                    pop_size: args.pop_size.min(48),
                    max_iters: args.max_iters.min(16),
                    smc_particles: args.smc_particles,
                    fuel,
                    seed: args.seed.wrapping_add((rnd as u64) * 31),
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
                    final_module = Some(linked.module.clone());
                    solved_cases = true;
                    link_strategy = Some(linked.strategy);
                    solved_via_link = true;
                }
            }
        }

        if !solved_via_link {
            let res = cem_search(
                &decoder,
                num_params,
                &case_pairs_struct,
                round_init.as_deref(),
                sigma,
                args.pop_size,
                args.max_iters,
                args.smc_particles,
                args.seed.wrapping_add((rnd as u64) * 31),
            )?;
            total_evals += res.evaluations;
            cur_mu = Some(res.z.clone());

            let decoded = decode_tokens(&res.tokens, num_params, &export_name)?;
            let canon = canonicalize_module(
                &decoded,
                EGraphConfig {
                    token_vocab_only: true,
                    ..EGraphConfig::default()
                },
            )?
            .module;
            if res.solved {
                final_module = Some(canon);
                solved_cases = true;
                link_strategy = None;
            } else {
                let case_refs: Vec<(&[i32], i32)> = cases
                    .iter()
                    .map(|c| (c.args.as_slice(), c.expect_i32))
                    .collect();
                if let Some(flex) = synthesize_with_flexible_constants(
                    num_params,
                    std::slice::from_ref(&canon),
                    &case_refs,
                    &export_name,
                ) {
                    final_module = Some(flex);
                    solved_cases = true;
                    link_strategy = Some("const_opt".to_string());
                } else {
                    final_module = Some(canon);
                    solved_cases = false;
                    link_strategy = None;
                }
            }
        }

        if !solved_cases {
            break;
        }
        let Some(ref spec_mod) = ref_module else {
            break;
        };
        let Some(canon) = final_module.as_ref() else {
            break;
        };

        let eq = if let Some((_, ref host_reg)) = link_ctx {
            let host_eval =
                |m: &str, n: &str, call_args: &[i32]| host_reg.invoke_i32(m, n, call_args);
            check_equivalence_with_host(spec_mod, canon, backend, Some(&host_eval))?
        } else {
            check_equivalence_with_host(spec_mod, canon, backend, None)?
        };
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
        counterexamples.push(serde_json::json!({
            "args": cx.args,
            "expect_i32": cx.spec_output,
            "got_i32": cx.candidate_output,
        }));
        cases.push(BenchCase {
            args: cx.args,
            expect_i32: cx.spec_output,
        });
    }

    let module = final_module.ok_or_else(|| anyhow::anyhow!("synth produced no candidate"))?;
    let wasm = vc_lower_wasm::lower_module(&module)?;
    ensure_wasm_emit_size(&wasm)?;
    let wasm_summary = if module.imports.is_empty() {
        evaluate_module(&module, &export_name, fuel, None, &cases)
    } else {
        let (_, host_reg) = link_ctx
            .as_ref()
            .context("imported module requires link context")?;
        let allow_keys: Vec<(String, String)> = module
            .imports
            .iter()
            .map(|i| (i.module.clone(), i.name.clone()))
            .collect();
        let least_priv = host_reg.allow_only(&allow_keys)?;
        let compiled = CompiledModule::new_with_host(
            &wasm,
            WasmPolicy {
                allow_imports: true,
                allow_memory: false,
                allow_tables: false,
            },
            vc_verify::CompileLimits::default(),
            &least_priv,
        )?;
        let mut sess = compiled.prepare_invoke_with_host(&export_name, &least_priv)?;
        let mut passed = 0usize;
        let mut errors = Vec::new();
        for c in &cases {
            match sess.invoke_i32_return(
                &c.args,
                Limits {
                    fuel,
                    max_wall_ms: None,
                },
            ) {
                Ok(g) if g == c.expect_i32 => passed += 1,
                Ok(g) => errors.push(format!(
                    "args={:?}: expected {}, got {g}",
                    c.args, c.expect_i32
                )),
                Err(e) => errors.push(format!("args={:?}: {e:#}", c.args)),
            }
        }
        CheckSummary {
            parse_ok: true,
            validate_ok: true,
            compile_ok: true,
            run_ok: errors.is_empty(),
            cases_passed: passed,
            cases_total: cases.len(),
            ok: passed == cases.len(),
            validation_code: None,
            failed_case_index: None,
            failed_case: None,
            errors,
        }
    };

    if let Some(out_path) = args.output.as_ref() {
        let encoded = serde_json::to_string_pretty(&module)?;
        std::fs::write(out_path, format!("{encoded}\n"))
            .with_context(|| format!("write {}", out_path.display()))?;
    }
    if let Some(wasm_path) = args.wasm_out.as_ref() {
        std::fs::write(wasm_path, &wasm)
            .with_context(|| format!("write {}", wasm_path.display()))?;
    }

    let decompiled = match args.decompile {
        Some(lang_cli) => {
            let lang: DecompileLang = lang_cli.into();
            Some(decompile_module(&module, lang)?)
        }
        None => None,
    };

    let all_ok = wasm_summary.ok && formal_equiv.unwrap_or(true);
    if args.json {
        let report = serde_json::json!({
            "ok": all_ok,
            "solved_cases": solved_cases,
            "link_strategy": link_strategy,
            "formal_equivalent": formal_equiv,
            "solver": solver_used,
            "cegis_rounds": cegis_rounds,
            "counterexamples": counterexamples,
            "evaluations": total_evals,
            "cases_passed": wasm_summary.cases_passed,
            "cases_total": wasm_summary.cases_total,
            "wasm_bytes": wasm.len(),
            "decompiled": decompiled,
            "module": module,
        });
        println!("{}", serde_json::to_string_pretty(&report)?);
    } else {
        println!(
            "synth: ok={} cases={}/{} evals={} wasm={}B{}{}",
            all_ok,
            wasm_summary.cases_passed,
            wasm_summary.cases_total,
            total_evals,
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
            println!("{code}");
        }
    }

    if !all_ok {
        bail!(
            "synth did not satisfy all constraints ({}/{})",
            wasm_summary.cases_passed,
            wasm_summary.cases_total
        );
    }
    Ok(())
}
