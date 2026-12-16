//! Zero-Python pure-Rust latent program synthesis (`vectorc synth`):
//! inline I/O specs -> Safetensors CEM + SMC decoding -> fast in-process evaluation ->
//! `egg` e-graph canonicalization -> optional `vc-smt` CEGIS proof -> Wasmtime check ->
//! optional lazy human-readable decompilation.

use std::collections::HashSet;
use std::path::PathBuf;

use anyhow::{bail, ensure, Context, Result};
use clap::Args;
use vc_bridge::{SafetensorsLatentDecoder, SafetensorsSpecEncoder, EMBEDDING_DIM};
use vc_ir::decompile::{decompile_module, DecompileLang};
use vc_ir::tokens::decode_tokens;
use vc_ir::Module;
use vc_link::{synthesize_linked, SynthLinkedConfig};
use vc_refine::{canonicalize_module, EGraphConfig};
use vc_smt::{check_equivalence_with_host, CompiledI32Ir, SolverBackend};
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
    /// Optional Safetensors SpecEncoder checkpoint (auto-loaded if present for fast 1-shot prior).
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
    let mut cases = Vec::new();
    for entry in raw.split(';').map(str::trim).filter(|s| !s.is_empty()) {
        let (lhs, rhs) = entry
            .split_once("->")
            .with_context(|| format!("expected `<args>-><expect_i32>` in `--io` item `{entry}`"))?;
        let expect_i32 = rhs
            .trim()
            .parse::<i32>()
            .with_context(|| format!("invalid i32 expectation in `{entry}`"))?;
        let lhs_trim = lhs.trim();
        let args = if lhs_trim.is_empty() || lhs_trim == "()" {
            Vec::new()
        } else {
            lhs_trim
                .split(',')
                .map(|tok| {
                    tok.trim()
                        .parse::<i32>()
                        .with_context(|| format!("invalid i32 arg `{tok}` in `{entry}`"))
                })
                .collect::<Result<Vec<i32>>>()?
        };
        cases.push(BenchCase { args, expect_i32 });
    }
    ensure!(
        !cases.is_empty(),
        "--io must contain at least one `args->expect` case"
    );
    let arity = cases[0].args.len();
    for (i, c) in cases.iter().enumerate() {
        ensure!(
            c.args.len() == arity,
            "--io case {i} has {} args, expected {arity}",
            c.args.len()
        );
    }
    Ok(cases)
}

#[derive(Clone, Copy)]
struct SplitMix64(u64);

impl SplitMix64 {
    fn next_u64(&mut self) -> u64 {
        self.0 = self.0.wrapping_add(0x9E37_79B9_7F4A_7C15);
        let mut z = self.0;
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        z ^ (z >> 31)
    }

    fn next_normal_pair(&mut self) -> (f32, f32) {
        let u1 = (((self.next_u64() >> 11) as f64 + 0.5) / ((1u64 << 53) as f64)).max(1e-12);
        let u2 = ((self.next_u64() >> 11) as f64) / ((1u64 << 53) as f64);
        let r = (-2.0 * u1.ln()).sqrt();
        let theta = 2.0 * std::f64::consts::PI * u2;
        ((r * theta.cos()) as f32, (r * theta.sin()) as f32)
    }
}

fn score_tokens(toks: &[usize], num_params: usize, cases: &[BenchCase]) -> (f64, f64, isize) {
    let Ok(m) = decode_tokens(toks, num_params, "run") else {
        return (0.0, -1e9, -(toks.len() as isize));
    };
    let Ok(ir) = CompiledI32Ir::new(&m) else {
        return (0.0, -1e9, -(toks.len() as isize));
    };
    let mut passed = 0usize;
    let mut err_sum = 0.0f64;
    for case in cases {
        match ir.eval(&case.args) {
            Ok(got) => {
                if got == case.expect_i32 {
                    passed += 1;
                }
                let diff = (got as i64 - case.expect_i32 as i64).abs() as f64;
                err_sum += (1.0 + diff).ln();
            }
            Err(_) => {
                err_sum += 50.0;
            }
        }
    }
    let n = cases.len().max(1) as f64;
    ((passed as f64) / n, -(err_sum / n), -(toks.len() as isize))
}

#[derive(Clone, Debug)]
struct CemOutcome {
    solved: bool,
    tokens: Vec<usize>,
    z: Vec<f32>,
    evaluations: usize,
}

#[allow(clippy::too_many_arguments)]
fn cem_search_rust(
    decoder: &SafetensorsLatentDecoder,
    num_params: usize,
    cases: &[BenchCase],
    init_mu: Option<&[f32]>,
    init_sigma: f32,
    pop_size: usize,
    max_iters: usize,
    smc_particles: usize,
    seed: u64,
) -> Result<CemOutcome> {
    let pop_n = pop_size.max(8);
    let elite_k = (pop_n / 5).max(3).min(pop_n);
    let mut mu = match init_mu {
        Some(v) => v.to_vec(),
        None => vec![0.0f32; EMBEDDING_DIM],
    };
    let mut sigma = vec![init_sigma; EMBEDDING_DIM];
    let mut rng = SplitMix64(seed ^ 0xA5A5_5A5A_1234_5678);

    let mut seen: HashSet<Vec<usize>> = HashSet::new();
    let mut best_score = (-1.0f64, -1e9f64, isize::MIN);
    let mut best_tokens = Vec::new();
    let mut best_z = mu.clone();
    let mut evals = 0usize;

    // Optional initial SMC burst around mu (eliminates naive greedy collapse).
    if smc_particles > 0 {
        if let Ok(particles) = decoder.decode_tokens_smc(&mu, num_params, smc_particles, 1.0, seed)
        {
            for (toks, _) in particles {
                if seen.insert(toks.clone()) {
                    evals += 1;
                    let sc = score_tokens(&toks, num_params, cases);
                    if sc > best_score {
                        best_score = sc;
                        best_tokens = toks;
                        best_z = mu.clone();
                    }
                    if sc.0 >= 1.0 {
                        return Ok(CemOutcome {
                            solved: true,
                            tokens: best_tokens,
                            z: best_z,
                            evaluations: evals,
                        });
                    }
                }
            }
        }
    }

    for _it in 0..max_iters.max(1) {
        let mut pop = Vec::with_capacity(pop_n);
        pop.push(mu.clone());
        while pop.len() < pop_n {
            let mut z = Vec::with_capacity(EMBEDDING_DIM);
            let mut d = 0usize;
            while d < EMBEDDING_DIM {
                let (n0, n1) = rng.next_normal_pair();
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
            let is_new = seen.insert(toks.clone());
            if is_new {
                evals += 1;
            }
            let sc = score_tokens(&toks, num_params, cases);
            if sc > best_score {
                best_score = sc;
                best_tokens = toks.clone();
                best_z = z.clone();
            }
            scored.push((sc, idx));
        }

        if best_score.0 >= 1.0 {
            return Ok(CemOutcome {
                solved: true,
                tokens: best_tokens,
                z: best_z,
                evaluations: evals,
            });
        }

        scored.sort_by(|a, b| {
            b.0 .0
                .total_cmp(&a.0 .0)
                .then_with(|| b.0 .1.total_cmp(&a.0 .1))
                .then_with(|| b.0 .2.cmp(&a.0 .2))
        });
        let mut new_mu = vec![0.0f32; EMBEDDING_DIM];
        for &(_, idx) in &scored[..elite_k] {
            for d in 0..EMBEDDING_DIM {
                new_mu[d] += pop[idx][d];
            }
        }
        let inv_k = 1.0 / (elite_k as f32);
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
            let std_d = (new_var[d] * inv_k).sqrt() + 0.08;
            sigma[d] = (0.7 * std_d + 0.3 * sigma[d]).clamp(0.08, 0.90);
        }
    }

    Ok(CemOutcome {
        solved: best_score.0 >= 1.0,
        tokens: best_tokens,
        z: best_z,
        evaluations: evals,
    })
}

pub fn run_synth(args: SynthArgs) -> Result<()> {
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

        let mut solved_via_link = false;
        if let Some((ref sym_table, ref host_reg)) = link_ctx {
            // Fast 1-shot check: if pure latent decoding already solves all cases without imports, prefer self-contained IR.
            let pure_1shot = round_init.as_deref().and_then(|mu| {
                let toks = decoder.decode_tokens_with_params(mu, num_params).ok()?;
                let sc = score_tokens(&toks, num_params, &cases);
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
            let res = cem_search_rust(
                &decoder,
                num_params,
                &cases,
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
            final_module = Some(canon);
            solved_cases = res.solved;
            link_strategy = None;
        }

        if !solved_cases {
            break;
        }
        let Some(ref spec_mod) = ref_module else {
            break;
        };
        let canon = final_module.as_ref().expect("final_module set");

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
            .expect("imported module requires link context");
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
