//! Pure-Rust latent CEM + SMC program synthesis engine shared by `manifold` and `vectorc synth`.

use std::collections::{HashMap, HashSet};
use std::fs;
use std::path::Path;
use std::time::Instant;

use serde_json::{json, Value};
use vc_bridge::{
    search_typed_root_lts, typed_sig_id, IntactJumpOperator, LatentProjector, LatentResampler,
    ProjectedLatent, PromptLatentBridge, RootLtsConfig, SafetensorsLatentDecoder, SplitMix64,
    TypedIoCase, TypedLatentDecoder, TypedScalar, TypedSpecEncoder, EMBEDDING_DIM,
};
use vc_ir::decompile::decompile_module;
use vc_ir::eval_tokens_i32_fast;
use vc_ir::tokens::decode_tokens;
use vc_ir::{
    apply_cas_patch, instr_tree_node_count, FuncSig, IrPatch, Module, TypedValConfig, ValType,
};
use vc_link::{synthesize_linked, SynthLinkedConfig};
use vc_lower_wasm::lower_module;
use vc_refine::const_opt::{repair_candidate_constants, synthesize_with_flexible_constants};
use vc_refine::{
    canonicalize_module, repair_typed_candidate_structural, synthesize_typed_bottom_up,
    synthesize_typed_flexible_constants, EGraphConfig, TypedRepairCase,
};
use vc_smt::eval::{eval_concrete_module, ConcreteVal};
use vc_smt::{check_equivalence_with_host, find_typed_counterexample};
use vc_verify::{
    sha256_hex, CompileLimits, CompiledModule, HostRegistry, Limits, WasmPolicy, WasmScalar,
};

use super::common::{
    decode_hex_bytes, ir_err, load_link_context_cached, parse_module_path, parse_module_value,
    parse_opt_lang, parse_solver, parse_synth_cases, verify_wasm_cases, write_verification_receipt,
    CasePair,
};
use super::{ManifoldEngine, OpError, OpOutcome};

/// Outcome returned by [`cem_search`].
#[derive(Clone, Debug)]
pub struct CemSearchResult {
    pub solved: bool,
    pub tokens: Vec<usize>,
    pub z: Vec<f32>,
    pub evaluations: usize,
}

/// Score a token sequence by pass rate, log error, and parsimony against `cases`.
pub fn score_pure_tokens(
    toks: &[usize],
    num_params: usize,
    cases: &[CasePair],
) -> (f64, f64, isize) {
    let mut passed = 0usize;
    let mut err = 0.0f64;
    for c in cases {
        match eval_tokens_i32_fast(toks, num_params, &c.args) {
            Ok(got) => {
                if got == c.expect_i32 {
                    passed += 1;
                }
                err += (1.0 + (i64::from(got) - i64::from(c.expect_i32)).abs() as f64).ln();
            }
            Err(_) => {
                return (0.0, -1e9, -(toks.len() as isize));
            }
        }
    }
    let n = cases.len().max(1) as f64;
    (passed as f64 / n, -(err / n), -(toks.len() as isize))
}

type ScoredBatch = Vec<(Vec<usize>, (f64, f64, isize))>;

/// Pure-Rust parallel Cross-Entropy Method + Sequential Monte Carlo latent search.
#[allow(clippy::too_many_arguments)]
pub fn cem_search(
    decoder: &SafetensorsLatentDecoder,
    num_params: usize,
    cases: &[CasePair],
    init_mu: Option<&[f32]>,
    init_sigma: f32,
    pop_size: usize,
    max_iters: usize,
    smc_particles: usize,
    seed: u64,
) -> anyhow::Result<CemSearchResult> {
    cem_search_with_parts(
        decoder,
        &[],
        num_params,
        cases,
        init_mu,
        init_sigma,
        pop_size,
        max_iters,
        smc_particles,
        seed,
    )
}

/// Pure-Rust parallel CEM + SMC latent search with optional CAFT multi-part I/O prefix.
#[allow(clippy::too_many_arguments)]
pub fn cem_search_with_parts(
    decoder: &SafetensorsLatentDecoder,
    parts: &[&[f32]],
    num_params: usize,
    cases: &[CasePair],
    init_mu: Option<&[f32]>,
    init_sigma: f32,
    pop_size: usize,
    max_iters: usize,
    smc_particles: usize,
    seed: u64,
) -> anyhow::Result<CemSearchResult> {
    let pop_n = pop_size.max(8);
    let elite_k = (pop_n / 5).max(3).min(pop_n);
    let mut mu = init_mu.map_or_else(|| vec![0.0f32; EMBEDDING_DIM], <[f32]>::to_vec);
    let mut sigma = vec![init_sigma; EMBEDDING_DIM];
    let mut rng = SplitMix64::from_seed(seed, 0xA5A5_5A5A_1234_5678);
    let mut seen: HashSet<Vec<usize>> = HashSet::new();
    let mut best_score = (-1.0f64, -1e9f64, isize::MIN);
    let mut best_tokens = Vec::new();
    let mut best_z = mu.clone();
    let mut evals = 0usize;

    if smc_particles > 0 {
        if let Ok(particles) =
            decoder.decode_tokens_smc_with_parts(&mu, parts, num_params, smc_particles, 1.0, seed)
        {
            for (toks, _) in particles {
                if seen.insert(toks.clone()) {
                    evals += 1;
                    let sc = score_pure_tokens(&toks, num_params, cases);
                    if sc > best_score {
                        best_score = sc;
                        best_tokens = toks;
                        best_z.clone_from(&mu);
                    }
                    if sc.0 >= 1.0 {
                        return Ok(CemSearchResult {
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

        let threads = std::thread::available_parallelism()
            .map_or(1, usize::from)
            .clamp(1, 8)
            .min(pop_n);
        let chunk_size = pop_n.div_ceil(threads);
        let chunk_results: Vec<anyhow::Result<ScoredBatch>> = std::thread::scope(|scope| {
            let mut handles = Vec::with_capacity(threads);
            for chunk in pop.chunks(chunk_size) {
                handles.push(scope.spawn(move || {
                    let mut local = Vec::with_capacity(chunk.len());
                    for z in chunk {
                        let toks = decoder.decode_tokens_with_parts(z, parts, num_params)?;
                        let sc = score_pure_tokens(&toks, num_params, cases);
                        local.push((toks, sc));
                    }
                    Ok(local)
                }));
            }
            handles
                .into_iter()
                .map(|h| {
                    h.join()
                        .map_err(|_| anyhow::anyhow!("cem_search worker thread panicked"))?
                })
                .collect()
        });

        let mut scored = Vec::with_capacity(pop_n);
        let mut idx = 0usize;
        for batch in chunk_results {
            for (toks, sc) in batch? {
                if seen.insert(toks.clone()) {
                    evals += 1;
                }
                if sc > best_score {
                    best_score = sc;
                    best_tokens.clone_from(&toks);
                    best_z.clone_from(&pop[idx]);
                }
                scored.push((sc, idx));
                idx += 1;
            }
        }

        if best_score.0 >= 1.0 {
            return Ok(CemSearchResult {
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

    Ok(CemSearchResult {
        solved: best_score.0 >= 1.0,
        tokens: best_tokens,
        z: best_z,
        evaluations: evals,
    })
}

struct DisambigCluster {
    sig_bits: Vec<u64>,
    from_nl: bool,
    best_logp: f32,
    best_nodes: usize,
    best_mod: Module,
    io_cases: Vec<TypedIoCase>,
}

type NlSampleSource<'a> = (&'a [f32], &'a [&'a [f32]], u64, bool);

impl ManifoldEngine {
    pub(crate) fn op_synth(
        &self,
        args: &serde_json::Map<String, Value>,
    ) -> Result<OpOutcome, OpError> {
        let t0 = Instant::now();
        if args.contains_key("typed_cases") {
            return self.op_synth_typed(args);
        }
        let has_latent_intent = args.contains_key("prompt")
            || args.contains_key("hidden_state")
            || args.contains_key("hidden_states");
        let has_io = args.contains_key("io") || args.contains_key("cases");
        if !has_io && has_latent_intent {
            return self.op_synth_latent_zero_shot(args);
        }
        if has_latent_intent
            && has_io
            && !args
                .get("link_builtin")
                .and_then(Value::as_bool)
                .unwrap_or(false)
            && !args.contains_key("link_table")
            && !args.contains_key("candidate_ir")
            && !args.contains_key("candidate_tokens")
            && !args.contains_key("patch")
        {
            let scalar_cases = parse_synth_cases(args)?;
            validate_no_contradictory_i32_cases(&scalar_cases)?;
            let mut synthetic_args = args.clone();
            let tc_val: Vec<Value> = scalar_cases
                .iter()
                .map(|c| {
                    json!({
                        "args": c.args.iter().map(|&v| json!({"type": "i32", "value": v})).collect::<Vec<_>>(),
                        "expect": {"type": "i32", "value": c.expect_i32},
                    })
                })
                .collect();
            synthetic_args.insert("typed_cases".into(), Value::Array(tc_val));
            return self.op_synth_typed(&synthetic_args);
        }
        let mut cases = parse_synth_cases(args)?;
        validate_no_contradictory_i32_cases(&cases)?;
        let budget_ms = parse_budget_ms(args)?;
        let mut phase_stop = "cem";
        let num_params = cases[0].args.len();
        let ref_mod = match (
            args.get("ref_ir"),
            args.get("ref_ir_path").and_then(Value::as_str),
        ) {
            (Some(v), _) => Some(parse_module_value(v)?),
            (None, Some(p)) => Some(parse_module_path(p)?),
            (None, None) => None,
        };
        let candidate_mod = match (
            args.get("candidate_ir"),
            args.get("candidate_tokens").and_then(Value::as_str),
        ) {
            (Some(v), _) => Some(parse_module_value(v)?),
            (None, Some(toks)) => {
                let m = vc_ir::parse_token_shorthand(toks, num_params).map_err(|e| {
                    OpError::new(
                        format!("invalid `candidate_tokens` shorthand: {e}"),
                        "Use space/comma-separated VOCAB_NAMES or aliases like `arg0 arg1 add ret`.",
                    )
                })?;
                Some(m)
            }
            (None, None) => None,
        };
        let candidate_mod = match (candidate_mod, args.get("patch")) {
            (Some(cand_m), Some(patch_v)) => {
                let patch: IrPatch = serde_json::from_value(patch_v.clone()).map_err(|e| {
                    OpError::new(
                        format!("invalid `patch` object: {e}"),
                        "Provide `{target:{kind:\"main\"}, offset, expected, replacement}`.",
                    )
                })?;
                let outcome = apply_cas_patch(&cand_m, &patch).map_err(|e| {
                    OpError::new(
                        format!("CAS patch failed: {e}"),
                        "Verify `offset`, `expected` instruction slice, and resulting stack validity.",
                    )
                })?;
                Some(outcome.module)
            }
            (None, Some(_)) => {
                return Err(OpError::new(
                    "`patch` requires `candidate_ir`",
                    "Provide `candidate_ir` alongside `patch` in `manifold_synth`.",
                ));
            }
            (cand_opt, None) => cand_opt,
        };
        let solver = parse_solver(args.get("solver").and_then(Value::as_str))?;
        let link_builtin = args
            .get("link_builtin")
            .and_then(Value::as_bool)
            .unwrap_or(false);
        let link_table = args.get("link_table").and_then(Value::as_str);
        let decompile_lang = parse_opt_lang(args.get("decompile").and_then(Value::as_str))?;
        let eff = resolve_effort_params(args, 0.22)?;
        let pop_size = eff.pop_size;
        let max_iters = eff.max_iters;
        let smc_particles = eff.smc_particles;
        let seed = args.get("seed").and_then(Value::as_u64).unwrap_or(0);
        let init_z_opt: Option<Vec<f32>> = match args.get("init_z") {
            Some(v) => {
                let arr = v.as_array().ok_or_else(|| {
                    OpError::new(
                        "`init_z` must be a 256-float array",
                        "Pass a 256-float array for `init_z` or omit it to use SpecEncoderV2.",
                    )
                })?;
                if arr.len() != EMBEDDING_DIM {
                    return Err(OpError::new(
                        format!(
                            "`init_z` length {} != EMBEDDING_DIM ({EMBEDDING_DIM})",
                            arr.len()
                        ),
                        "Omit `init_z` to auto-encode with SpecEncoderV2, or pass a 256-float vector.",
                    ));
                }
                let mut out = Vec::with_capacity(EMBEDDING_DIM);
                for (i, item) in arr.iter().enumerate() {
                    let f = item.as_f64().ok_or_else(|| {
                        OpError::new(
                            format!("`init_z[{i}]` must be a number"),
                            "Pass finite floating-point numbers in `init_z`.",
                        )
                    })?;
                    if !f.is_finite() {
                        return Err(OpError::new(
                            format!("`init_z[{i}]` is non-finite"),
                            "All `init_z` coordinates must be finite.",
                        ));
                    }
                    out.push(f as f32);
                }
                Some(out)
            }
            None => None,
        };
        let base_sigma = args
            .get("sigma")
            .and_then(Value::as_f64)
            .map(|s| (s as f32).clamp(0.05, 2.5));
        let want_z_telemetry = init_z_opt.is_some() || base_sigma.is_some();
        let fuel = 100_000u64;
        let export_name = "run".to_string();

        let decoder = self.load_decoder()?;
        let spec_encoder = self.load_encoder();
        let link_ctx = if link_builtin || link_table.is_some() {
            Some(
                load_link_context_cached(
                    link_table.map(Path::new),
                    link_builtin,
                    spec_encoder,
                    self.cached_builtin_table(),
                    fuel,
                )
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
        let z_enc_with_parts = if init_z_opt.is_some() {
            None
        } else {
            spec_encoder.and_then(|enc| {
                let pairs: Vec<(&[i32], i32)> = cases
                    .iter()
                    .map(|c| (c.args.as_slice(), c.expect_i32))
                    .collect();
                enc.encode_cases_with_parts(num_params, &pairs).ok()
            })
        };
        let z_public = init_z_opt
            .clone()
            .or_else(|| z_enc_with_parts.as_ref().map(|e| e.z_whole.clone()));
        let mut cur_mu = z_public.clone();
        let mut final_module: Option<Module> = None;
        let mut formal_equiv: Option<bool> = None;
        let mut solver_used: Option<String> = None;
        let mut solved_cases = false;
        let mut link_strategy: Option<String> = None;

        for rnd in 1..=max_rounds {
            cegis_rounds = rnd;
            let sigma = if let Some(s) = base_sigma {
                if rnd == 1 {
                    s
                } else {
                    (s * 1.15).clamp(0.05, 2.5)
                }
            } else if rnd == 1 {
                0.85
            } else {
                0.95
            };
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

            let mut solved_via_candidate = false;
            if let Some(ref cand_m) = candidate_mod {
                let case_refs: Vec<(&[i32], i32)> = cases
                    .iter()
                    .map(|c| (c.args.as_slice(), c.expect_i32))
                    .collect();
                if let Some(mut repaired) = repair_candidate_constants(cand_m, &case_refs) {
                    repaired.export_name.clone_from(&export_name);
                    total_evals += 1;
                    final_module = Some(repaired);
                    solved_cases = true;
                    link_strategy = Some("candidate_ir".to_string());
                    solved_via_candidate = true;
                }
            }

            let part_slices: Vec<&[f32]> = z_enc_with_parts
                .as_ref()
                .map(|e| e.parts.iter().map(Vec::as_slice).collect())
                .unwrap_or_default();

            let mut solved_via_link = solved_via_candidate;
            if !solved_via_link {
                if let Some((ref sym_table, ref host_reg)) = link_ctx {
                    let pure_1shot = round_init.as_deref().and_then(|mu| {
                        let toks = decoder
                            .decode_tokens_with_parts(mu, &part_slices, num_params)
                            .ok()?;
                        let sc = score_pure_tokens(&toks, num_params, &cases);
                        (sc.0 >= 1.0).then_some(toks)
                    });
                    if let Some(toks) = pure_1shot {
                        total_evals += 1;
                        let decoded =
                            decode_tokens(&toks, num_params, &export_name).map_err(ir_err)?;
                        let canon = canonicalize_module(
                            &decoded,
                            EGraphConfig {
                                token_vocab_only: true,
                                ..EGraphConfig::default()
                            },
                        )
                        .map_err(|e| {
                            OpError::new(e.to_string(), "Retry synth with more iterations.")
                        })?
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
                            Some(decoder),
                            spec_encoder,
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
            }

            if !solved_via_link && !solved_cases {
                if budget_exhausted_now(&t0, budget_ms) {
                    phase_stop = "budget_exhausted";
                    break;
                }
                let cem_out = cem_search_with_parts(
                    decoder,
                    &part_slices,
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
                total_evals += cem_out.evaluations;
                cur_mu = Some(cem_out.z);
                let decoded =
                    decode_tokens(&cem_out.tokens, num_params, &export_name).map_err(ir_err)?;
                let canon = canonicalize_module(
                    &decoded,
                    EGraphConfig {
                        token_vocab_only: true,
                        ..EGraphConfig::default()
                    },
                )
                .map_err(|e| OpError::new(e.to_string(), "e-graph optimization failed"))?
                .module;
                if cem_out.solved {
                    final_module = Some(canon);
                    solved_cases = true;
                    link_strategy = None;
                    phase_stop = "cem";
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
                        phase_stop = "const_opt";
                    } else {
                        final_module = Some(canon);
                        solved_cases = false;
                        link_strategy = None;
                        phase_stop = if budget_exhausted_now(&t0, budget_ms) {
                            "budget_exhausted"
                        } else {
                            "incomplete"
                        };
                    }
                }
            }

            if !solved_cases {
                break;
            }
            let Some(ref spec_mod) = ref_mod else {
                break;
            };
            let Some(canon) = final_module.as_ref() else {
                break;
            };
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

        let all_ok = (passed == cases.len()) && formal_equiv.unwrap_or(true);
        if !all_ok {
            let timed_out = budget_exhausted_now(&t0, budget_ms);
            let budget_note = match budget_ms {
                Some(ms) if timed_out => format!(" (budget_ms={ms} exhausted)"),
                _ => String::new(),
            };
            let hint = if timed_out {
                "Increase `budget_ms` or `pop_size`/`max_iters`."
            } else {
                "Try `link_builtin: true`, add 1-2 boundary I/O examples, or increase `pop_size`/`max_iters`. Note: `vc-ir` synthesis currently targets scalar `i32` functions."
            };
            return Err(OpError::new(
                format!(
                    "synthesis failed to satisfy all constraints ({passed}/{} passed, formal_equiv={formal_equiv:?}){budget_note}",
                    cases.len()
                ),
                hint,
            ));
        }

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

        let receipt_digest = write_verification_receipt(
            args.get("receipt_out").and_then(Value::as_str),
            &wasm,
            &module,
            ref_mod.as_ref(),
            formal_equiv,
            solver_used.as_deref(),
            passed,
            cases.len(),
            fuel,
            args.get("signing_key_file").and_then(Value::as_str),
        )?;
        let compact = args
            .get("compact")
            .and_then(Value::as_bool)
            .unwrap_or(false);
        let ir_bytes = serde_json::to_vec(&module).map_err(ir_err)?;
        let ir_sha256 = sha256_hex(&ir_bytes);
        let module_val = if compact {
            Value::Null
        } else {
            serde_json::to_value(&module).map_err(ir_err)?
        };
        let (z_init_norm_val, z_best_val, z_delta_l2_val) = if want_z_telemetry {
            let z0 = z_public
                .as_deref()
                .unwrap_or(&[0.0f32; EMBEDDING_DIM])
                .to_vec();
            let z1 = cur_mu.unwrap_or_else(|| z0.clone());
            let z_init_norm = z0
                .iter()
                .map(|&v| f64::from(v) * f64::from(v))
                .sum::<f64>()
                .sqrt();
            let z_delta_l2 = z0
                .iter()
                .zip(z1.iter())
                .map(|(&a, &b)| {
                    let d = f64::from(b) - f64::from(a);
                    d * d
                })
                .sum::<f64>()
                .sqrt();
            let z_best: Vec<f64> = z1
                .iter()
                .map(|&v| (f64::from(v) * 1e6).round() / 1e6)
                .collect();
            (
                json!((z_init_norm * 1e6).round() / 1e6),
                json!(z_best),
                json!((z_delta_l2 * 1e6).round() / 1e6),
            )
        } else {
            (Value::Null, Value::Null, Value::Null)
        };
        if let Some(ref s) = link_strategy {
            phase_stop = match s.as_str() {
                "candidate_ir" => "candidate_ir",
                "flow_value" => "flow_value",
                "const_opt" => "const_opt",
                _ => "linked",
            };
        }
        let meter = build_meter_json(
            budget_ms,
            t0.elapsed().as_secs_f64() * 1000.0,
            phase_stop,
            total_evals,
            false,
        );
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
            "receipt_digest": receipt_digest,
            "ir_sha256": ir_sha256,
            "decompiled": decompiled,
            "z_init_norm": z_init_norm_val,
            "z_best": z_best_val,
            "z_delta_l2": z_delta_l2_val,
            "meter": meter,
            "module": module_val,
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

        Ok(OpOutcome {
            summary,
            structured,
        })
    }

    fn consensus_probe_inputs(sig: &FuncSig, has_memory: bool) -> (Vec<Vec<ConcreteVal>>, Vec<u8>) {
        const I32_P: [i32; 8] = [-17, 0, 1, 7, -256, 1024, 65535, -3];
        const I64_P: [i64; 8] = [
            -17,
            0,
            1,
            1_000_000_007,
            -99,
            123_456_789,
            2_147_483_660,
            -7,
        ];
        const F32_P: [f32; 8] = [-2.5, 0.0, 1.5, 3.25, -0.5, 7.0, 12.5, -1.25];

        let mut mem = Vec::new();
        if has_memory {
            for word in [5i32, -9, 12, 3, 7, -4, 1, 2] {
                mem.extend_from_slice(&word.to_le_bytes());
            }
        }
        let mut probes = Vec::with_capacity(8);
        for p_idx in 0..8 {
            let mut args = Vec::with_capacity(sig.params.len());
            for (slot, &vt) in sig.params.iter().enumerate() {
                let pick = (p_idx + slot * 3) % 8;
                args.push(match vt {
                    ValType::I32 => ConcreteVal::I32(I32_P[pick]),
                    ValType::I64 => ConcreteVal::I64(I64_P[pick]),
                    ValType::F32 => ConcreteVal::F32(F32_P[pick]),
                    ValType::F64 => ConcreteVal::F64(f64::from(F32_P[pick])),
                });
            }
            probes.push(args);
        }
        (probes, mem)
    }

    fn concrete_val_bits(v: ConcreteVal) -> u64 {
        match v {
            ConcreteVal::I32(x) => u64::from(x as u32),
            ConcreteVal::I64(x) => x as u64,
            ConcreteVal::F32(x) => u64::from(if x == 0.0 {
                0.0f32.to_bits()
            } else {
                x.to_bits()
            }),
            ConcreteVal::F64(x) => {
                if x == 0.0 {
                    0.0f64.to_bits()
                } else {
                    x.to_bits()
                }
            }
        }
    }

    fn resolve_latent_prior(
        &self,
        args: &serde_json::Map<String, Value>,
    ) -> Result<Option<(ProjectedLatent, &'static str)>, OpError> {
        let adapter_path = args.get("adapter_weights").and_then(Value::as_str);
        if let Some(hss_val) = args.get("hidden_states") {
            let seq_arr = hss_val.as_array().ok_or_else(|| {
                OpError::new(
                    "`hidden_states` must be a non-empty 2D float array",
                    "Pass a T x d_in matrix of LLM residual-stream vectors in `hidden_states`.",
                )
            })?;
            if seq_arr.is_empty() {
                return Err(OpError::new(
                    "`hidden_states` must not be empty",
                    "Provide at least one hidden-state token vector in `hidden_states`.",
                ));
            }
            let mut seq_vecs: Vec<Vec<f32>> = Vec::with_capacity(seq_arr.len());
            for (t, row_v) in seq_arr.iter().enumerate() {
                let row_arr = row_v.as_array().ok_or_else(|| {
                    OpError::new(
                        format!("`hidden_states[{t}]` must be a float array"),
                        "Each entry in `hidden_states` must be a finite numeric vector.",
                    )
                })?;
                let mut row = Vec::with_capacity(row_arr.len());
                for (i, item) in row_arr.iter().enumerate() {
                    let f = item.as_f64().ok_or_else(|| {
                        OpError::new(
                            format!("`hidden_states[{t}][{i}]` must be numeric"),
                            "Pass finite floating-point numbers in `hidden_states`.",
                        )
                    })?;
                    if !f.is_finite() {
                        return Err(OpError::new(
                            format!("`hidden_states[{t}][{i}]` is non-finite"),
                            "Pass finite floating-point numbers in `hidden_states`.",
                        ));
                    }
                    row.push(f as f32);
                }
                seq_vecs.push(row);
            }
            let refs: Vec<&[f32]> = seq_vecs.iter().map(Vec::as_slice).collect();
            let proj = if let Some(p) = adapter_path {
                let resampler = LatentResampler::from_file(Path::new(p)).map_err(|e| {
                    OpError::new(
                        format!("load resampler `adapter_weights` `{p}` failed: {e:#}"),
                        "Provide a valid `latent_resampler_v1` Safetensors checkpoint.",
                    )
                })?;
                resampler.project_sequence(&refs)
            } else {
                let resampler = self.load_resampler().ok_or_else(|| {
                    OpError::new(
                        "latent resampler `models/latent_resampler_v1.safetensors` not found",
                        "Set `MANIFOLD_RESAMPLER=/path/to/latent_resampler_v1.safetensors` or pass `adapter_weights`.",
                    )
                })?;
                resampler.project_sequence(&refs)
            }
            .map_err(|e| {
                OpError::new(
                    format!("hidden_states resampler projection failed: {e:#}"),
                    "Ensure every `hidden_states[t]` vector matches the resampler `d_in`.",
                )
            })?;
            return Ok(Some((proj, "latent_resampler")));
        }
        if let Some(hs_val) = args.get("hidden_state") {
            let arr = hs_val.as_array().ok_or_else(|| {
                OpError::new(
                    "`hidden_state` must be a float array",
                    "Pass an LLM residual-stream float vector in `hidden_state`.",
                )
            })?;
            let mut hidden = Vec::with_capacity(arr.len());
            for (i, v) in arr.iter().enumerate() {
                let f = v.as_f64().ok_or_else(|| {
                    OpError::new(
                        format!("`hidden_state[{i}]` must be numeric"),
                        "Pass finite floating-point numbers.",
                    )
                })?;
                if !f.is_finite() {
                    return Err(OpError::new(
                        format!("`hidden_state[{i}]` is non-finite"),
                        "Pass finite floating-point numbers.",
                    ));
                }
                hidden.push(f as f32);
            }
            let p = adapter_path.ok_or_else(|| {
                OpError::new(
                    "`hidden_state` requires `adapter_weights` path",
                    "Pass `adapter_weights: \"/path/to/llm_latent_adapter_v1.safetensors\"`.",
                )
            })?;
            let projector = LatentProjector::from_file(Path::new(p)).map_err(|e| {
                OpError::new(
                    format!("load adapter_weights `{p}` failed: {e:#}"),
                    "Provide a valid `llm_latent_adapter_v1` Safetensors checkpoint.",
                )
            })?;
            let proj = projector.project(&hidden).map_err(|e| {
                OpError::new(
                    format!("hidden_state projection failed: {e:#}"),
                    "Ensure `hidden_state` length matches adapter `d_in`.",
                )
            })?;
            return Ok(Some((proj, "llm_latent_adapter")));
        }

        if let Some(prompt) = args.get("prompt").and_then(Value::as_str) {
            if let Some(p) = adapter_path {
                let bridge = PromptLatentBridge::from_file(Path::new(p)).map_err(|e| {
                    OpError::new(
                        format!("load prompt bridge `{p}` failed: {e:#}"),
                        "Provide a valid `nl_latent_bridge_v1` Safetensors checkpoint.",
                    )
                })?;
                let proj = bridge.encode_prompt(prompt).map_err(|e| {
                    OpError::new(
                        format!("prompt projection failed: {e:#}"),
                        "Provide a valid UTF-8 intent prompt.",
                    )
                })?;
                return Ok(Some((proj, "nl_latent_bridge")));
            }
            let bridge = self.load_nl_bridge().ok_or_else(|| {
                OpError::new(
                    "NL latent bridge `models/nl_latent_bridge_v1.safetensors` not found",
                    "Set `MANIFOLD_NL_BRIDGE=/path/to/nl_latent_bridge_v1.safetensors` or pass `adapter_weights`.",
                )
            })?;
            let proj = bridge.encode_prompt(prompt).map_err(|e| {
                OpError::new(
                    format!("prompt projection failed: {e:#}"),
                    "Provide a valid UTF-8 intent prompt.",
                )
            })?;
            return Ok(Some((proj, "nl_latent_bridge")));
        }

        Ok(None)
    }

    fn op_synth_latent_zero_shot(
        &self,
        args: &serde_json::Map<String, Value>,
    ) -> Result<OpOutcome, OpError> {
        let t0 = Instant::now();
        let budget_ms = parse_budget_ms(args)?;
        let (prompt_ints, prompt_floats) = args
            .get("prompt")
            .and_then(Value::as_str)
            .map(extract_prompt_literals)
            .unwrap_or_default();
        let Some((proj, link_strategy)) = self.resolve_latent_prior(args)? else {
            return Err(OpError::new(
                "missing synthesis specification",
                "Provide `io`/`cases`/`typed_cases`, or `prompt`/`hidden_state` for zero-shot latent synthesis.",
            ));
        };
        let typed_dec = self.load_typed_decoder()?;
        let explicit_params = parse_val_types_opt(args.get("param_types"))?;
        let explicit_result = match args.get("result_type").and_then(Value::as_str) {
            Some(s) => Some(parse_val_type_str(s)?),
            None => None,
        };
        let explicit_locals = parse_val_types_opt(args.get("locals"))?;
        let explicit_mem_pages = args
            .get("memory_pages")
            .and_then(Value::as_u64)
            .map(|n| (n as u32).clamp(1, 4));
        let eff = resolve_effort_params(args, 0.15)?;
        let wss_s = eff.wss_scale;

        let (def_params, def_res, def_locs, def_mem) = match proj.predicted_sig_id {
            1 => (
                vec![ValType::I64, ValType::I64],
                ValType::I64,
                Vec::new(),
                None,
            ),
            2 => (
                vec![ValType::F32, ValType::F32],
                ValType::F32,
                Vec::new(),
                None,
            ),
            3 => (
                vec![ValType::I32, ValType::I32],
                ValType::I32,
                Vec::new(),
                Some(1),
            ),
            4 => (vec![ValType::I32], ValType::I32, vec![ValType::I32], None),
            _ => (
                vec![ValType::I32, ValType::I32],
                ValType::I32,
                Vec::new(),
                None,
            ),
        };
        let param_types = explicit_params.unwrap_or(def_params);
        let result_type = explicit_result.unwrap_or(def_res);
        let locals = explicit_locals.unwrap_or(def_locs);
        let memory_pages = explicit_mem_pages.or(def_mem);

        let sig = FuncSig {
            params: param_types.clone(),
            results: vec![result_type],
        };
        let sig_id = typed_sig_id(&sig, memory_pages.is_some(), !locals.is_empty());
        let typed_cfg = TypedValConfig {
            params: param_types,
            result: result_type,
            locals: locals.clone(),
            memory_pages,
            imports: Vec::new(),
            helpers: Vec::new(),
            max_tokens: typed_dec.config().max_seq_len,
            max_control_depth: 2,
        };
        let part_refs: Vec<&[f32]> = proj.parts.iter().map(Vec::as_slice).collect();
        let export_name = "run";
        let (greedy_toks, mut greedy_mod, greedy_logp) = typed_dec
            .decode_typed_module_with_parts(
                &proj.z_whole,
                &part_refs,
                sig_id,
                typed_cfg.clone(),
                export_name,
            )
            .map_err(|e| {
                OpError::new(
                    format!("zero-shot latent decode failed: {e:#}"),
                    "Check `param_types`, `result_type`, and `adapter_weights`.",
                )
            })?;
        if memory_pages.is_none() && locals.is_empty() {
            if let Ok(rep) = canonicalize_module(&greedy_mod, EGraphConfig::default()) {
                greedy_mod = rep.module;
            }
        }
        let mut seen_toks: HashSet<Vec<usize>> = HashSet::new();
        seen_toks.insert(greedy_toks);
        let mut total_evals = 1usize;
        let greedy_bonus = literal_match_bonus(&greedy_mod, &prompt_ints, &prompt_floats);
        let mut pool = vec![(greedy_mod.clone(), greedy_logp + 0.25 + greedy_bonus)];
        let run_wss = wss_s > 0.0
            && !(greedy_logp >= -0.25 && prompt_ints.is_empty() && prompt_floats.is_empty());
        let mut hit_budget = budget_exhausted_now(&t0, budget_ms);
        if run_wss && !hit_budget {
            if let Ok(wss_samples) = typed_dec.decode_typed_module_wss_with_parts_scored(
                &proj.z_whole,
                &part_refs,
                sig_id,
                typed_cfg.clone(),
                export_name,
                8,
                wss_s,
                0.0,
                0,
            ) {
                for (toks, mut cand_m, avg_logp) in wss_samples {
                    if !seen_toks.insert(toks) {
                        continue;
                    }
                    total_evals += 1;
                    if memory_pages.is_none() && locals.is_empty() {
                        if let Ok(rep) = canonicalize_module(&cand_m, EGraphConfig::default()) {
                            cand_m = rep.module;
                        }
                    }
                    let bonus = literal_match_bonus(&cand_m, &prompt_ints, &prompt_floats);
                    pool.push((cand_m, avg_logp + bonus));
                }
            }
        }
        hit_budget = hit_budget || budget_exhausted_now(&t0, budget_ms);
        let n_gumbel = if run_wss { 4 } else { 8 };
        if !hit_budget {
            if let Ok(samples) = typed_dec.decode_typed_module_candidates_with_parts_scored(
                &proj.z_whole,
                &part_refs,
                sig_id,
                typed_cfg,
                export_name,
                n_gumbel,
                0,
            ) {
                for (toks, mut cand_m, avg_logp) in samples {
                    if !seen_toks.insert(toks) {
                        continue;
                    }
                    total_evals += 1;
                    if memory_pages.is_none() && locals.is_empty() {
                        if let Ok(rep) = canonicalize_module(&cand_m, EGraphConfig::default()) {
                            cand_m = rep.module;
                        }
                    }
                    let bonus = literal_match_bonus(&cand_m, &prompt_ints, &prompt_floats);
                    pool.push((cand_m, avg_logp + bonus));
                }
            }
        } else if wss_s > 0.0 {
            hit_budget = true;
        }
        let phase_stop = if hit_budget {
            "budget_exhausted"
        } else {
            link_strategy
        };
        let module = Self::select_consensus_typed_winner(pool, &sig, memory_pages.is_some())
            .unwrap_or(greedy_mod);
        let wasm = lower_module(&module).map_err(|e| {
            OpError::new(
                format!("zero-shot Wasm lowering failed: {e:#}"),
                "Try providing explicit `param_types`/`result_type` or I/O examples.",
            )
        })?;
        let policy = WasmPolicy {
            allow_imports: false,
            allow_memory: module.memory_pages.is_some(),
            allow_tables: false,
        };
        CompiledModule::new_with_policy(&wasm, policy, CompileLimits::default()).map_err(|e| {
            OpError::new(
                format!("zero-shot Wasmtime compile failed: {e:#}"),
                "Add clarifying `typed_cases` alongside `prompt`.",
            )
        })?;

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

        let decompiled = match parse_opt_lang(args.get("decompile").and_then(Value::as_str))? {
            Some(lang) => decompile_module(&module, lang).ok(),
            None => None,
        };
        let receipt_digest = write_verification_receipt(
            args.get("receipt_out").and_then(Value::as_str),
            &wasm,
            &module,
            None,
            None,
            None,
            0,
            0,
            100_000,
            args.get("signing_key_file").and_then(Value::as_str),
        )?;
        let compact = args
            .get("compact")
            .and_then(Value::as_bool)
            .unwrap_or(false);
        let ir_bytes = serde_json::to_vec(&module).map_err(ir_err)?;
        let ir_sha256 = sha256_hex(&ir_bytes);
        let module_val = if compact {
            Value::Null
        } else {
            serde_json::to_value(&module).map_err(ir_err)?
        };
        let z_best: Vec<f64> = proj
            .z_whole
            .iter()
            .map(|&v| (f64::from(v) * 1e6).round() / 1e6)
            .collect();
        let z_norm = (proj
            .z_whole
            .iter()
            .map(|&v| f64::from(v) * f64::from(v))
            .sum::<f64>()
            .sqrt()
            * 1e6)
            .round()
            / 1e6;

        let mut summary = format!(
            "synth(zero-shot): ok=true wasm={}B link={link_strategy} sig_id={sig_id}",
            wasm.len()
        );
        if let Some(code) = &decompiled {
            summary.push('\n');
            summary.push_str(code);
        }

        let meter = build_meter_json(
            budget_ms,
            t0.elapsed().as_secs_f64() * 1000.0,
            phase_stop,
            total_evals,
            false,
        );
        Ok(OpOutcome {
            summary,
            structured: json!({
                "ok": true,
                "solved_cases": false,
                "link_strategy": link_strategy,
                "formal_equivalent": Value::Null,
                "solver": Value::Null,
                "cegis_rounds": 0,
                "counterexamples": [],
                "evaluations": total_evals,
                "cases_passed": 0,
                "cases_total": 0,
                "wasm_bytes": wasm.len(),
                "receipt_digest": receipt_digest,
                "ir_sha256": ir_sha256,
                "decompiled": decompiled,
                "z_init_norm": z_norm,
                "z_best": z_best,
                "z_delta_l2": 0.0,
                "meter": meter,
                "module": module_val,
            }),
        })
    }

    #[allow(clippy::too_many_arguments)]
    fn select_nl_disambiguated_winner(
        passing_pool: Vec<(Module, f32, bool)>,
        z_nl: &[f32],
        typed_enc: Option<&TypedSpecEncoder>,
        sig: &FuncSig,
        sig_id: usize,
        has_memory: bool,
        has_locals: bool,
    ) -> Option<Module> {
        if passing_pool.len() <= 1 {
            return passing_pool.into_iter().next().map(|(m, _, _)| m);
        }
        let (probes, init_mem) = Self::consensus_probe_inputs(sig, has_memory);
        let mut clusters: Vec<DisambigCluster> = Vec::new();
        for (m, avg_logp, from_nl) in passing_pool {
            let mut sig_bits = Vec::with_capacity(probes.len() + usize::from(has_memory));
            let mut io_cases = Vec::with_capacity(probes.len());
            let mut trapped = false;
            let mut last_mem: Vec<u8> = Vec::new();
            for p_args in &probes {
                if let Some((out, mem_after)) = eval_concrete_module(&m, p_args, &init_mem) {
                    sig_bits.push(Self::concrete_val_bits(out));
                    if has_memory {
                        last_mem = mem_after;
                    }
                    if let (Some(targs), Some(tout)) = (
                        p_args
                            .iter()
                            .copied()
                            .map(concrete_to_typed_scalar)
                            .collect::<Option<Vec<_>>>(),
                        concrete_to_typed_scalar(out),
                    ) {
                        io_cases.push(
                            TypedIoCase {
                                args: targs,
                                expect: tout,
                                has_memory,
                                mem_in_nonzero_frac: 0.0,
                                mem_out_delta_frac: 0.0,
                                mem_words: [0; 4],
                            }
                            .with_memory(&init_mem),
                        );
                    }
                } else {
                    trapped = true;
                    break;
                }
            }
            if trapped {
                sig_bits.push(0xDEAD_BEEF_CAFE_0001);
            } else if has_memory {
                let mem_hash = last_mem.iter().take(32).fold(0u64, |acc, &b| {
                    acc.wrapping_mul(131).wrapping_add(u64::from(b))
                });
                sig_bits.push(mem_hash);
            }
            let nodes = instr_tree_node_count(&m.func.body);
            if let Some(cls) = clusters.iter_mut().find(|c| c.sig_bits == sig_bits) {
                cls.from_nl |= from_nl;
                if avg_logp > cls.best_logp {
                    cls.best_logp = avg_logp;
                }
                if nodes < cls.best_nodes {
                    cls.best_nodes = nodes;
                    cls.best_mod = m;
                }
            } else {
                clusters.push(DisambigCluster {
                    sig_bits,
                    from_nl,
                    best_logp: avg_logp,
                    best_nodes: nodes,
                    best_mod: m,
                    io_cases,
                });
            }
        }

        let z_nl_norm = z_nl
            .iter()
            .map(|&v| f64::from(v) * f64::from(v))
            .sum::<f64>()
            .sqrt()
            .max(1e-6);

        clusters
            .into_iter()
            .max_by(|a, b| {
                let cos_for = |io_c: &[TypedIoCase]| -> f64 {
                    let Some(enc) = typed_enc else {
                        return 0.0;
                    };
                    if io_c.is_empty() {
                        return 0.0;
                    }
                    let Ok(enc_res) = enc
                        .encode_typed_cases_with_parts(sig, sig_id, io_c, has_memory, has_locals)
                    else {
                        return 0.0;
                    };
                    let dot: f64 = enc_res
                        .z_whole
                        .iter()
                        .zip(z_nl.iter())
                        .map(|(&x, &y)| f64::from(x) * f64::from(y))
                        .sum();
                    let z_norm = enc_res
                        .z_whole
                        .iter()
                        .map(|&v| f64::from(v) * f64::from(v))
                        .sum::<f64>()
                        .sqrt()
                        .max(1e-6);
                    dot / (z_norm * z_nl_norm)
                };
                let sa = cos_for(&a.io_cases) + if a.from_nl { 0.08 } else { 0.0 }
                    - 0.035 * (a.best_nodes as f64)
                    + 0.01 * f64::from(a.best_logp);
                let sb = cos_for(&b.io_cases) + if b.from_nl { 0.08 } else { 0.0 }
                    - 0.035 * (b.best_nodes as f64)
                    + 0.01 * f64::from(b.best_logp);
                sa.total_cmp(&sb)
                    .then_with(|| b.best_nodes.cmp(&a.best_nodes))
            })
            .map(|c| c.best_mod)
    }

    fn select_consensus_typed_winner(
        passing_pool: Vec<(Module, f32)>,
        sig: &FuncSig,
        has_memory: bool,
    ) -> Option<Module> {
        if passing_pool.len() <= 1 {
            return passing_pool.into_iter().next().map(|(m, _)| m);
        }
        let (probes, init_mem) = Self::consensus_probe_inputs(sig, has_memory);
        // Group identical 8-probe behavioral signatures, accumulating probability mass `sum(exp(logp))`.
        let mut clusters: Vec<(Vec<u64>, f64, f32, usize, Module)> = Vec::new();
        for (m, avg_logp) in passing_pool {
            let mut sig_bits = Vec::with_capacity(probes.len() + usize::from(has_memory));
            let mut trapped = false;
            let mut last_mem: Vec<u8> = Vec::new();
            for p_args in &probes {
                if let Some((out, mem_after)) = eval_concrete_module(&m, p_args, &init_mem) {
                    sig_bits.push(Self::concrete_val_bits(out));
                    if has_memory {
                        last_mem = mem_after;
                    }
                } else {
                    trapped = true;
                    break;
                }
            }
            if trapped {
                sig_bits.push(0xDEAD_BEEF_CAFE_0001);
            } else if has_memory {
                let mem_hash = last_mem.iter().take(32).fold(0u64, |acc, &b| {
                    acc.wrapping_mul(131).wrapping_add(u64::from(b))
                });
                sig_bits.push(mem_hash);
            }
            let nodes = instr_tree_node_count(&m.func.body);
            // Gentle MDL parsimony bonus curbs bloated spec-gaming candidates on ties/clusters.
            let weight = (f64::from(avg_logp.clamp(-20.0, 4.0))
                - 0.08 * f64::from(u32::try_from(nodes).unwrap_or(u32::MAX)))
            .exp();
            if let Some((_, w_sum, best_lp, best_nodes, best_m)) =
                clusters.iter_mut().find(|(k, _, _, _, _)| *k == sig_bits)
            {
                *w_sum += weight;
                if avg_logp > *best_lp {
                    *best_lp = avg_logp;
                }
                if nodes < *best_nodes {
                    *best_nodes = nodes;
                    *best_m = m;
                }
            } else {
                clusters.push((sig_bits, weight, avg_logp, nodes, m));
            }
        }
        clusters
            .into_iter()
            .max_by(|a, b| {
                a.1.total_cmp(&b.1)
                    .then_with(|| a.2.total_cmp(&b.2))
                    .then_with(|| b.3.cmp(&a.3))
            })
            .map(|(_, _, _, _, m)| m)
    }

    fn op_synth_typed(&self, args: &serde_json::Map<String, Value>) -> Result<OpOutcome, OpError> {
        let t0 = Instant::now();
        let budget_ms = parse_budget_ms(args)?;
        let eff = resolve_effort_params(args, 0.22)?;
        let use_intact_jump = eff.intact_jump;
        let mut cases = parse_typed_synth_cases(args)?;
        validate_no_contradictory_typed_cases(&cases)?;
        let param_types = parse_val_types_opt(args.get("param_types"))?
            .unwrap_or_else(|| cases[0].args.iter().map(|s| s.val_type()).collect());
        let result_type = match args.get("result_type").and_then(Value::as_str) {
            Some(s) => parse_val_type_str(s)?,
            None => cases[0].expect.val_type(),
        };
        let locals = parse_val_types_opt(args.get("locals"))?.unwrap_or_default();
        let explicit_mem_pages = args
            .get("memory_pages")
            .and_then(Value::as_u64)
            .map(|n| (n as u32).clamp(1, 4));
        let has_mem_hex = cases.iter().any(|c| !c.init_mem.is_empty());
        let memory_pages = explicit_mem_pages.or(has_mem_hex.then_some(1));

        let sig = FuncSig {
            params: param_types.clone(),
            results: vec![result_type],
        };
        for (i, c) in cases.iter().enumerate() {
            if c.args.len() != param_types.len() {
                return Err(OpError::new(
                    format!(
                        "typed_cases[{i}] arity {} != param_types length {}",
                        c.args.len(),
                        param_types.len()
                    ),
                    "Ensure all `typed_cases` share consistent arity.",
                ));
            }
        }

        let ref_mod = match (
            args.get("ref_ir"),
            args.get("ref_ir_path").and_then(Value::as_str),
        ) {
            (Some(v), _) => Some(parse_module_value(v)?),
            (None, Some(p)) => Some(parse_module_path(p)?),
            (None, None) => None,
        };
        let candidate_mod = match args.get("candidate_ir") {
            Some(v) => Some(parse_module_value(v)?),
            None => None,
        };
        let candidate_mod = match (candidate_mod, args.get("patch")) {
            (Some(cand_m), Some(patch_v)) => {
                let patch: IrPatch = serde_json::from_value(patch_v.clone()).map_err(|e| {
                    OpError::new(
                        format!("invalid `patch` object: {e}"),
                        "Provide `{target:{kind:\"main\"}, offset, expected, replacement}`.",
                    )
                })?;
                let outcome = apply_cas_patch(&cand_m, &patch).map_err(|e| {
                    OpError::new(
                        format!("CAS patch failed: {e}"),
                        "Verify `offset`, `expected` slice, and static stack validity.",
                    )
                })?;
                Some(outcome.module)
            }
            (None, Some(_)) => {
                return Err(OpError::new(
                    "`patch` requires `candidate_ir`",
                    "Provide `candidate_ir` alongside `patch`.",
                ));
            }
            (cand_opt, None) => cand_opt,
        };

        let solver = parse_solver(args.get("solver").and_then(Value::as_str))?;
        let link_builtin = args
            .get("link_builtin")
            .and_then(Value::as_bool)
            .unwrap_or(false);
        let link_table = args.get("link_table").and_then(Value::as_str);
        let decompile_lang = parse_opt_lang(args.get("decompile").and_then(Value::as_str))?;
        let pop_size = eff.pop_size;
        let max_iters = eff.max_iters;
        let smc_particles = eff.smc_particles;
        let seed = args.get("seed").and_then(Value::as_u64).unwrap_or(0);
        let wss_s = eff.wss_scale;
        let lts_budget = eff.root_lts_budget;
        let init_z_opt = parse_opt_init_z(args.get("init_z"))?;
        let base_sigma = args
            .get("sigma")
            .and_then(Value::as_f64)
            .map(|s| (s as f32).clamp(0.05, 2.5));
        let want_z_telemetry = init_z_opt.is_some() || base_sigma.is_some();
        let fuel = 100_000u64;
        let export_name = "run".to_string();

        let link_ctx = if link_builtin || link_table.is_some() {
            Some(
                load_link_context_cached(
                    link_table.map(Path::new),
                    link_builtin,
                    self.load_encoder(),
                    self.cached_builtin_table(),
                    fuel,
                )
                .map_err(|e| {
                    OpError::new(
                        format!("failed to load link context: {e:#}"),
                        "Verify `link_table` points to a valid `.vlst.json` symbol table or use `link_builtin: true`.",
                    )
                })?,
            )
        } else {
            None
        };

        let nl_prior = self.resolve_latent_prior(args)?;
        let typed_dec = self.load_typed_decoder()?;
        let typed_enc = self.load_typed_encoder();
        let sig_id = typed_sig_id(&sig, memory_pages.is_some(), !locals.is_empty());

        let typed_cfg = TypedValConfig {
            params: param_types.clone(),
            result: result_type,
            locals: locals.clone(),
            memory_pages,
            imports: Vec::new(),
            helpers: Vec::new(),
            max_tokens: typed_dec.config().max_seq_len,
            max_control_depth: 2,
        };

        let mut total_evals = 0usize;
        let mut z_init = vec![0.0f32; EMBEDDING_DIM];
        let mut cur_mu = vec![0.0f32; EMBEDDING_DIM];
        let max_cegis_rounds = if ref_mod.is_some() { 4usize } else { 1usize };
        let mut cegis_rounds_run = 0usize;
        let mut counterexamples_json: Vec<Value> = Vec::new();
        let mut final_module: Option<Module> = None;
        let mut final_wasm: Vec<u8> = Vec::new();
        let mut final_passed = 0usize;
        let mut final_strategy = "typed_wasm".to_string();
        let mut phase_stop = "typed_wasm";
        let mut intact_jump_used = false;
        let mut formal_equiv: Option<bool> = None;
        let mut solver_used: Option<String> = None;

        for round in 1..=max_cegis_rounds {
            cegis_rounds_run = round;
            let io_cases: Vec<TypedIoCase> = cases
                .iter()
                .map(|c| {
                    let nz = if c.init_mem.is_empty() {
                        0.0
                    } else {
                        c.init_mem.iter().filter(|&&b| b != 0).count() as f32
                            / (c.init_mem.len().max(1) as f32)
                    };
                    TypedIoCase {
                        args: c.args.clone(),
                        expect: c.expect,
                        has_memory: memory_pages.is_some(),
                        mem_in_nonzero_frac: nz,
                        mem_out_delta_frac: 0.0,
                        mem_words: [0; 4],
                    }
                    .with_memory(&c.init_mem)
                })
                .collect();
            let enc_out = if round == 1 {
                if let Some(ref iz) = init_z_opt {
                    Some(vc_bridge::SpecEncodingWithParts {
                        z_whole: iz.clone(),
                        parts: Vec::new(),
                    })
                } else {
                    typed_enc.and_then(|enc| {
                        enc.encode_typed_cases_with_parts(
                            &sig,
                            sig_id,
                            &io_cases,
                            memory_pages.is_some(),
                            !locals.is_empty(),
                        )
                        .ok()
                    })
                }
            } else {
                typed_enc.and_then(|enc| {
                    enc.encode_typed_cases_with_parts(
                        &sig,
                        sig_id,
                        &io_cases,
                        memory_pages.is_some(),
                        !locals.is_empty(),
                    )
                    .ok()
                })
            };
            let (round_z, round_parts) = match enc_out {
                Some(e) => (e.z_whole, e.parts),
                None => (
                    if round == 1 {
                        vec![0.0f32; EMBEDDING_DIM]
                    } else {
                        cur_mu.clone()
                    },
                    Vec::new(),
                ),
            };
            let part_refs: Vec<&[f32]> = round_parts.iter().map(Vec::as_slice).collect();
            if round == 1 {
                z_init.clone_from(&round_z);
            }
            cur_mu.clone_from(&round_z);

            let repair_cases: Vec<TypedRepairCase> = cases
                .iter()
                .map(|c| TypedRepairCase {
                    args: c.args.iter().copied().map(typed_to_concrete).collect(),
                    expect: typed_to_concrete(c.expect),
                    init_mem: c.init_mem.clone(),
                })
                .collect();

            let mut best_module: Option<Module> = None;
            let mut best_score = (-1.0f64, -1e9f64, isize::MIN);
            let mut link_strategy = "typed_wasm".to_string();
            let mut near_misses: Vec<((f64, f64, isize), Module)> = Vec::new();
            let record_near_miss =
                |pool: &mut Vec<((f64, f64, isize), Module)>, sc: (f64, f64, isize), m: &Module| {
                    if sc.0 < 0.5 || sc.0 >= 1.0 {
                        return;
                    }
                    if pool.iter().any(|(_, ex)| ex.func.body == m.func.body) {
                        return;
                    }
                    pool.push((sc, m.clone()));
                    pool.sort_by(|a, b| {
                        b.0 .0
                            .total_cmp(&a.0 .0)
                            .then_with(|| b.0 .1.total_cmp(&a.0 .1))
                            .then_with(|| b.0 .2.cmp(&a.0 .2))
                    });
                    if pool.len() > 12 {
                        pool.truncate(12);
                    }
                };

            if let Some(ref cand) = candidate_mod {
                total_evals += 1;
                let sc = score_typed_module(cand, &cases);
                best_score = sc;
                best_module = Some(cand.clone());
                if sc.0 >= 1.0 {
                    link_strategy = "candidate_ir".to_string();
                    phase_stop = "candidate_ir";
                } else if let Some(repaired) =
                    repair_typed_candidate_structural(cand, &repair_cases)
                {
                    let r_cost = -(instr_tree_node_count(&repaired.func.body) as isize);
                    best_score = (1.0, 0.0, r_cost);
                    best_module = Some(repaired);
                    link_strategy = "typed_repair".to_string();
                    phase_stop = "typed_repair";
                }
            }

            if best_score.0 < 1.0 && memory_pages.is_none() && locals.is_empty() {
                if let Some((ref sym_table, ref host_reg)) = link_ctx {
                    let all_i32 = sig.params.iter().all(|&t| t == ValType::I32)
                        && sig.results.as_slice() == [ValType::I32];
                    if all_i32 {
                        let case_pairs: Vec<(Vec<i32>, i32)> = cases
                            .iter()
                            .filter_map(|c| {
                                let args_i32: Option<Vec<i32>> = c
                                    .args
                                    .iter()
                                    .map(|s| match s {
                                        TypedScalar::I32(v) => Some(*v),
                                        _ => None,
                                    })
                                    .collect();
                                let exp_i32 = match c.expect {
                                    TypedScalar::I32(v) => Some(v),
                                    _ => None,
                                };
                                args_i32.zip(exp_i32)
                            })
                            .collect();
                        if case_pairs.len() == cases.len() {
                            let lcfg = SynthLinkedConfig {
                                pop_size: pop_size.min(48),
                                max_iters: max_iters.min(16),
                                smc_particles,
                                fuel,
                                seed: seed.wrapping_add((round as u64).wrapping_mul(31)),
                                export_name: export_name.clone(),
                                ..SynthLinkedConfig::default()
                            };
                            if let Ok(linked) = synthesize_linked(
                                sym_table,
                                host_reg,
                                self.load_decoder().ok(),
                                self.load_encoder(),
                                &case_pairs,
                                &lcfg,
                            ) {
                                total_evals += linked.evaluations;
                                best_score = (
                                    1.0,
                                    0.0,
                                    -(instr_tree_node_count(&linked.module.func.body) as isize),
                                );
                                best_module = Some(linked.module);
                                link_strategy = linked.strategy;
                                phase_stop = "latent_link";
                            }
                        }
                    }
                }
            }

            if best_score.0 < 1.0 {
                if let Some((ref nlp, prior_src)) = nl_prior {
                    let is_latent_sensor =
                        matches!(prior_src, "latent_resampler" | "llm_latent_adapter");
                    let unambiguous_io = cases.len() >= 3;
                    let nlp_parts: Vec<&[f32]> = nlp.parts.iter().map(Vec::as_slice).collect();
                    let mut passing_pool: Vec<(Module, f32, bool)> = Vec::new();
                    let mut neural_passes: usize = 0;
                    if memory_pages.is_none() {
                        for (m, evals) in collect_typed_tier0_matches(&sig, &export_name, &cases) {
                            total_evals += evals.min(1);
                            passing_pool.push((m, -0.5, false));
                        }
                    }
                    let mut nl_greedy_body = None;
                    let mut nl_failed_mod: Option<Module> = None;
                    if let Ok((_, mut nl_greedy, lp)) = typed_dec.decode_typed_module_with_parts(
                        &nlp.z_whole,
                        &nlp_parts,
                        sig_id,
                        typed_cfg.clone(),
                        &export_name,
                    ) {
                        total_evals += 1;
                        let mut sc = score_typed_module(&nl_greedy, &cases);
                        if sc.0 >= 1.0 && memory_pages.is_none() && locals.is_empty() {
                            if let Ok(rep) =
                                canonicalize_module(&nl_greedy, EGraphConfig::default())
                            {
                                if score_typed_module(&rep.module, &cases).0 >= 1.0
                                    && instr_tree_node_count(&rep.module.func.body)
                                        < instr_tree_node_count(&nl_greedy.func.body)
                                {
                                    nl_greedy = rep.module;
                                }
                            }
                        }
                        sc.2 = -(instr_tree_node_count(&nl_greedy.func.body) as isize);
                        if sc.0 >= 1.0 {
                            nl_greedy_body = Some(nl_greedy.func.body.clone());
                            neural_passes += 1;
                            passing_pool.push((nl_greedy, lp, true));
                        } else {
                            record_near_miss(&mut near_misses, sc, &nl_greedy);
                            if sc > best_score {
                                best_score = sc;
                                best_module = Some(nl_greedy.clone());
                            }
                            nl_failed_mod = Some(nl_greedy);
                        }
                    }

                    let mut fast_resolved = false;
                    if unambiguous_io && nl_greedy_body.is_some() {
                        if let Some(winner) = Self::select_nl_disambiguated_winner(
                            std::mem::take(&mut passing_pool),
                            &nlp.z_whole,
                            typed_enc,
                            &sig,
                            sig_id,
                            memory_pages.is_some(),
                            !locals.is_empty(),
                        ) {
                            best_score = (
                                1.0,
                                0.0,
                                -(instr_tree_node_count(&winner.func.body) as isize),
                            );
                            let strat = if is_latent_sensor {
                                "latent_zero_shot"
                            } else {
                                "nl_hybrid_fusion"
                            };
                            link_strategy = strat.to_string();
                            phase_stop = strat;
                            best_module = Some(winner);
                            fast_resolved = true;
                        }
                    }

                    if !fast_resolved {
                        let blend_z: Vec<f32> = nlp
                            .z_whole
                            .iter()
                            .zip(round_z.iter())
                            .map(|(&a, &b)| 0.5 * a + 0.5 * b)
                            .collect();
                        let blend_parts: Vec<Vec<f32>> =
                            if !nlp.parts.is_empty() && !round_parts.is_empty() {
                                nlp.parts
                                    .iter()
                                    .zip(round_parts.iter())
                                    .map(|(ap, bp)| {
                                        ap.iter()
                                            .zip(bp.iter())
                                            .map(|(&a, &b)| 0.5 * a + 0.5 * b)
                                            .collect()
                                    })
                                    .collect()
                            } else {
                                Vec::new()
                            };
                        // Closed-loop latent execution feedback when 0-shot decode failed
                        let mut z_corr: Vec<f32> = Vec::new();
                        let mut z_jump: Vec<f32> = Vec::new();
                        let mut concat_parts: Vec<Vec<f32>> = Vec::new();
                        if let (Some(fail_m), Some(tenc)) = (nl_failed_mod.as_ref(), typed_enc) {
                            if nlp.parts.len() >= 4 && round_parts.len() >= 4 {
                                concat_parts.extend(nlp.parts.iter().take(4).cloned());
                                concat_parts.extend(round_parts.iter().take(4).cloned());
                            }
                            if let Some(z_obs) = encode_candidate_behavior(
                                fail_m,
                                &cases,
                                tenc,
                                &sig,
                                sig_id,
                                memory_pages.is_some(),
                                !locals.is_empty(),
                            ) {
                                z_corr = round_z
                                    .iter()
                                    .zip(z_obs.iter())
                                    .map(|(&target, &obs)| {
                                        (target + 0.5 * (target - obs)).clamp(-4.0, 4.0)
                                    })
                                    .collect();
                                if use_intact_jump {
                                    if let Some(intact) = self.load_intact_jump() {
                                        if let Ok(pred) = intact.predict(&z_obs, &round_z, sig_id) {
                                            intact_jump_used = true;
                                            z_jump = z_obs
                                                .iter()
                                                .zip(pred.delta_mu.iter())
                                                .map(|(&a, &d)| (a + d).clamp(-4.0, 4.0))
                                                .collect();
                                        }
                                    }
                                }
                            }
                        }
                        let blend_refs: Vec<&[f32]> =
                            blend_parts.iter().map(Vec::as_slice).collect();
                        let concat_refs: Vec<&[f32]> = if concat_parts.is_empty() {
                            blend_refs.clone()
                        } else {
                            concat_parts.iter().map(Vec::as_slice).collect()
                        };
                        let mut feedback_solved = false;
                        for (fb_z, fb_parts) in [(&z_corr, &concat_refs), (&z_jump, &blend_refs)] {
                            if fb_z.is_empty() {
                                continue;
                            }
                            if let Ok((_, mut fb_mod, fb_lp)) = typed_dec
                                .decode_typed_module_with_parts(
                                    fb_z,
                                    fb_parts,
                                    sig_id,
                                    typed_cfg.clone(),
                                    &export_name,
                                )
                            {
                                total_evals += 1;
                                let mut sc = score_typed_module(&fb_mod, &cases);
                                if sc.0 >= 1.0 && memory_pages.is_none() && locals.is_empty() {
                                    if let Ok(rep) =
                                        canonicalize_module(&fb_mod, EGraphConfig::default())
                                    {
                                        if score_typed_module(&rep.module, &cases).0 >= 1.0
                                            && instr_tree_node_count(&rep.module.func.body)
                                                < instr_tree_node_count(&fb_mod.func.body)
                                        {
                                            fb_mod = rep.module;
                                        }
                                    }
                                }
                                sc.2 = -(instr_tree_node_count(&fb_mod.func.body) as isize);
                                if sc.0 >= 1.0 {
                                    feedback_solved = true;
                                    neural_passes += 1;
                                    passing_pool.push((fb_mod, fb_lp, true));
                                } else {
                                    record_near_miss(&mut near_misses, sc, &fb_mod);
                                    if sc > best_score {
                                        best_score = sc;
                                        best_module = Some(fb_mod);
                                    }
                                }
                            }
                        }

                        if unambiguous_io && feedback_solved {
                            if let Some(winner) = Self::select_nl_disambiguated_winner(
                                passing_pool,
                                &nlp.z_whole,
                                typed_enc,
                                &sig,
                                sig_id,
                                memory_pages.is_some(),
                                !locals.is_empty(),
                            ) {
                                best_score = (
                                    1.0,
                                    0.0,
                                    -(instr_tree_node_count(&winner.func.body) as isize),
                                );
                                let strat = if is_latent_sensor {
                                    "latent_feedback"
                                } else {
                                    "nl_hybrid_fusion"
                                };
                                link_strategy = strat.to_string();
                                phase_stop = strat;
                                best_module = Some(winner);
                            }
                        } else {
                            let remory_proj: Option<ProjectedLatent> = if prior_src
                                == "nl_latent_bridge"
                            {
                                args.get("prompt").and_then(Value::as_str).and_then(|pr| {
                                    if let Some(p) =
                                        args.get("adapter_weights").and_then(Value::as_str)
                                    {
                                        PromptLatentBridge::from_file(Path::new(p)).ok().and_then(
                                            |b| {
                                                b.encode_prompt_with_context(pr, Some(&round_z))
                                                    .ok()
                                            },
                                        )
                                    } else {
                                        self.load_nl_bridge().and_then(|b| {
                                            b.encode_prompt_with_context(pr, Some(&round_z)).ok()
                                        })
                                    }
                                })
                            } else {
                                None
                            };
                            let mut hybrid_parts: Vec<Vec<f32>> = Vec::new();
                            if let Some(ref rem_p) = remory_proj {
                                if round_parts.len() >= 2 && rem_p.parts.len() >= 2 {
                                    hybrid_parts.push(round_parts[0].clone());
                                    hybrid_parts.push(round_parts[1].clone());
                                    hybrid_parts.push(rem_p.parts[0].clone());
                                    hybrid_parts.push(rem_p.parts[1].clone());
                                }
                            }
                            let hybrid_refs: Vec<&[f32]> =
                                hybrid_parts.iter().map(Vec::as_slice).collect();
                            let nl_budget_ms = budget_ms.map(|ms| (ms * 60 / 100).max(150));
                            let n_p = smc_particles.clamp(8, 12);
                            let mut sample_sources: Vec<NlSampleSource<'_>> =
                                if nl_failed_mod.is_some() {
                                    let mut srcs: Vec<NlSampleSource<'_>> =
                                        vec![(&blend_z, &blend_refs, 23_337, false)];
                                    if !z_corr.is_empty() {
                                        srcs.push((&z_corr, &concat_refs, 43_337, true));
                                    }
                                    if !z_jump.is_empty() {
                                        srcs.push((&z_jump, &blend_refs, 53_337, true));
                                    }
                                    srcs.push((&nlp.z_whole, &nlp_parts, 13_337, false));
                                    srcs.push((&round_z, &part_refs, 0, false));
                                    if !hybrid_refs.is_empty() {
                                        srcs.push((&blend_z, &hybrid_refs, 33_337, false));
                                    }
                                    srcs
                                } else {
                                    let mut srcs: Vec<NlSampleSource<'_>> = vec![
                                        (&nlp.z_whole, &nlp_parts, 13_337, false),
                                        (&blend_z, &blend_refs, 23_337, false),
                                        (&round_z, &part_refs, 0, false),
                                    ];
                                    if !hybrid_refs.is_empty() {
                                        srcs.push((&blend_z, &hybrid_refs, 33_337, false));
                                    }
                                    srcs
                                };
                            for (src_idx, (src_z, src_parts, salt, from_nl)) in
                                sample_sources.drain(..).enumerate()
                            {
                                let have_enough = if unambiguous_io {
                                    neural_passes >= 1 || (!passing_pool.is_empty() && src_idx >= 1)
                                } else {
                                    neural_passes >= 3 && passing_pool.len() >= 4
                                };
                                if have_enough || budget_exhausted_now(&t0, nl_budget_ms) {
                                    break;
                                }
                                let s_seed = seed
                                    .wrapping_add((round as u64 - 1).wrapping_mul(10_007))
                                    .wrapping_add(salt);
                                let eff_wss = if salt == 0 {
                                    wss_s
                                } else if neural_passes == 0 {
                                    wss_s * 0.5
                                } else {
                                    0.0
                                };
                                let combined_cands = collect_additive_typed_candidates(
                                    typed_dec,
                                    src_z,
                                    src_parts,
                                    sig_id,
                                    &typed_cfg,
                                    &export_name,
                                    n_p,
                                    eff_wss,
                                    s_seed,
                                );
                                for (_toks, mut mod_cand, avg_logp) in combined_cands {
                                    total_evals += 1;
                                    let mut sc = score_typed_module(&mod_cand, &cases);
                                    if sc.0 >= 1.0 && memory_pages.is_none() && locals.is_empty() {
                                        if let Ok(rep) =
                                            canonicalize_module(&mod_cand, EGraphConfig::default())
                                        {
                                            if score_typed_module(&rep.module, &cases).0 >= 1.0
                                                && instr_tree_node_count(&rep.module.func.body)
                                                    < instr_tree_node_count(&mod_cand.func.body)
                                            {
                                                mod_cand = rep.module;
                                            }
                                        }
                                    }
                                    sc.2 = -(instr_tree_node_count(&mod_cand.func.body) as isize);
                                    if sc.0 >= 1.0 {
                                        if from_nl && nl_failed_mod.is_some() {
                                            feedback_solved = true;
                                        }
                                        neural_passes += 1;
                                        passing_pool.push((mod_cand, avg_logp, from_nl));
                                    } else {
                                        record_near_miss(&mut near_misses, sc, &mod_cand);
                                        if sc > best_score {
                                            best_score = sc;
                                            best_module = Some(mod_cand);
                                        }
                                    }
                                }
                            }
                            if let Some(winner) = Self::select_nl_disambiguated_winner(
                                passing_pool,
                                &nlp.z_whole,
                                typed_enc,
                                &sig,
                                sig_id,
                                memory_pages.is_some(),
                                !locals.is_empty(),
                            ) {
                                best_score = (
                                    1.0,
                                    0.0,
                                    -(instr_tree_node_count(&winner.func.body) as isize),
                                );
                                if is_latent_sensor
                                    && nl_greedy_body
                                        .as_ref()
                                        .is_some_and(|b| *b == winner.func.body)
                                {
                                    link_strategy = "latent_zero_shot".to_string();
                                    phase_stop = "latent_zero_shot";
                                } else if is_latent_sensor
                                    && (feedback_solved || nl_failed_mod.is_some())
                                {
                                    link_strategy = "latent_feedback".to_string();
                                    phase_stop = "latent_feedback";
                                } else {
                                    link_strategy = "nl_hybrid_fusion".to_string();
                                    phase_stop = "nl_hybrid_fusion";
                                }
                                best_module = Some(winner);
                            }
                        }
                    }
                } else {
                    if best_score.0 < 1.0 && memory_pages.is_none() {
                        if let Some((m, evals)) =
                            probe_typed_tier0_templates(&sig, &export_name, &cases)
                        {
                            total_evals += evals;
                            best_score = (1.0, 0.0, -(m.func.body.len() as isize));
                            best_module = Some(m);
                            link_strategy = "typed_tier0".to_string();
                            phase_stop = "typed_tier0";
                        }
                    }

                    // Evaluate all Gumbel SMC particles plus additive Norm-Layer WSS draws (`arXiv:2612.27227` Sec 4.2).
                    if best_score.0 < 1.0
                        && smc_particles > 0
                        && !budget_exhausted_now(&t0, budget_ms)
                    {
                        let s_seed = seed.wrapping_add((round as u64 - 1).wrapping_mul(10_007));
                        let combined_cands = collect_additive_typed_candidates(
                            typed_dec,
                            &round_z,
                            &part_refs,
                            sig_id,
                            &typed_cfg,
                            &export_name,
                            smc_particles,
                            wss_s,
                            s_seed,
                        );
                        if !combined_cands.is_empty() {
                            let mut passing_pool: Vec<(Module, f32)> = Vec::new();
                            for (_toks, mut mod_cand, avg_logp) in combined_cands {
                                total_evals += 1;
                                let mut sc = score_typed_module(&mod_cand, &cases);
                                if sc.0 >= 1.0 && memory_pages.is_none() && locals.is_empty() {
                                    if let Ok(rep) =
                                        canonicalize_module(&mod_cand, EGraphConfig::default())
                                    {
                                        let canon_sc = score_typed_module(&rep.module, &cases);
                                        if canon_sc.0 >= 1.0
                                            && instr_tree_node_count(&rep.module.func.body)
                                                < instr_tree_node_count(&mod_cand.func.body)
                                        {
                                            mod_cand = rep.module;
                                        }
                                    }
                                }
                                sc.2 = -(instr_tree_node_count(&mod_cand.func.body) as isize);
                                if sc.0 >= 1.0 {
                                    passing_pool.push((mod_cand, avg_logp));
                                } else {
                                    record_near_miss(&mut near_misses, sc, &mod_cand);
                                    if sc > best_score {
                                        best_score = sc;
                                        best_module = Some(mod_cand);
                                    }
                                }
                            }
                            if let Some(winner) = Self::select_consensus_typed_winner(
                                passing_pool,
                                &sig,
                                memory_pages.is_some(),
                            ) {
                                best_score = (
                                    1.0,
                                    0.0,
                                    -(instr_tree_node_count(&winner.func.body) as isize),
                                );
                                best_module = Some(winner);
                                phase_stop = "typed_smc_wss";
                            }
                        }
                    }
                }

                if best_score.0 < 1.0 && lts_budget > 0 && !budget_exhausted_now(&t0, budget_ms) {
                    let lts_cfg = RootLtsConfig {
                        expansion_budget: lts_budget,
                        top_k_actions: 6,
                        visit_slack: 1.5,
                        soft_prune_gamma: 0.25,
                        max_depth: typed_cfg.max_tokens,
                    };
                    if let Ok(lts_res) = search_typed_root_lts(
                        typed_dec,
                        &round_z,
                        &part_refs,
                        sig_id,
                        typed_cfg.clone(),
                        &export_name,
                        self.load_rerooter(),
                        &lts_cfg,
                        |m| score_typed_module(m, &cases),
                    ) {
                        total_evals += lts_res.evaluations;
                        for (sc, nm) in lts_res.near_misses {
                            record_near_miss(&mut near_misses, sc, &nm);
                        }
                        if lts_res.solved {
                            if let Some(mut m) = lts_res.module {
                                if memory_pages.is_none() && locals.is_empty() {
                                    if let Ok(rep) =
                                        canonicalize_module(&m, EGraphConfig::default())
                                    {
                                        if score_typed_module(&rep.module, &cases).0 >= 1.0
                                            && instr_tree_node_count(&rep.module.func.body)
                                                < instr_tree_node_count(&m.func.body)
                                        {
                                            m = rep.module;
                                        }
                                    }
                                }
                                best_score =
                                    (1.0, 0.0, -(instr_tree_node_count(&m.func.body) as isize));
                                best_module = Some(m);
                                link_strategy = "typed_root_lts".to_string();
                                phase_stop = "typed_root_lts";
                            }
                        } else if let Some(nm) = lts_res.module {
                            if lts_res.best_score > best_score {
                                best_score = lts_res.best_score;
                                best_module = Some(nm);
                            }
                        }
                    }
                }
            }

            let mut cem_mu_override: Option<Vec<f32>> = None;
            let mut cem_sigma_override: Option<Vec<f32>> = None;
            if best_score.0 < 1.0 && use_intact_jump && !budget_exhausted_now(&t0, budget_ms) {
                if let (Some(intact), Some(tenc), Some(seed_cand)) = (
                    self.load_intact_jump(),
                    typed_enc,
                    best_module
                        .clone()
                        .or_else(|| near_misses.first().map(|(_, m)| m.clone())),
                ) {
                    if let Some((z_jump, jump_sigma, jump_evals, solved_mod, improved)) =
                        probe_intact_jump(
                            intact,
                            tenc,
                            typed_dec,
                            &seed_cand,
                            &cases,
                            &sig,
                            sig_id,
                            &typed_cfg,
                            &round_z,
                            &part_refs,
                            &export_name,
                            wss_s,
                            seed.wrapping_add((round as u64 - 1).wrapping_mul(10_007)),
                            memory_pages.is_none(),
                            locals.is_empty(),
                            &mut near_misses,
                            best_score,
                        )
                    {
                        intact_jump_used = true;
                        total_evals += jump_evals;
                        if let Some((jm, jsc)) = solved_mod {
                            best_score = jsc;
                            best_module = Some(jm);
                            cur_mu.clone_from(&z_jump);
                            link_strategy = "typed_intact_jump".to_string();
                            phase_stop = "typed_intact_jump";
                        } else {
                            if let Some((bm, bsc)) = improved {
                                best_score = bsc;
                                best_module = Some(bm);
                            }
                            cem_mu_override = Some(z_jump);
                            cem_sigma_override = Some(jump_sigma);
                        }
                    }
                }
            }

            if best_score.0 < 1.0 && max_iters > 0 && !budget_exhausted_now(&t0, budget_ms) {
                let pop_n = pop_size.max(8);
                let elite_k = (pop_n / 5).max(3).min(pop_n);
                let had_intact_seed = cem_mu_override.is_some();
                let mut mu = cem_mu_override.unwrap_or_else(|| round_z.clone());
                let mut sigma = match (base_sigma, cem_sigma_override) {
                    (Some(s), _) => vec![s; EMBEDDING_DIM],
                    (None, Some(js)) => js,
                    (None, None) => vec![0.85; EMBEDDING_DIM],
                };
                let mut rng = SplitMix64::from_seed(
                    seed.wrapping_add((round as u64 - 1).wrapping_mul(31_337)),
                    0x71DE_CE15_2026_0001,
                );
                let mut seen: HashSet<Vec<usize>> = HashSet::new();

                for iter_idx in 0..max_iters.max(1) {
                    if budget_exhausted_now(&t0, budget_ms) {
                        phase_stop = "budget_exhausted";
                        break;
                    }
                    let mut pop = Vec::with_capacity(pop_n);
                    pop.push(mu.clone());
                    if iter_idx == 0 && had_intact_seed && pop.len() < pop_n {
                        pop.push(round_z.clone());
                    }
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

                    let threads = std::thread::available_parallelism()
                        .map_or(1, usize::from)
                        .clamp(1, 8)
                        .min(pop_n);
                    let chunk_size = pop_n.div_ceil(threads);
                    let chunk_res = std::thread::scope(|scope| {
                        let mut handles = Vec::with_capacity(threads);
                        for chunk in pop.chunks(chunk_size) {
                            let cfg_c = typed_cfg.clone();
                            let sig_c = sig.clone();
                            let cases_r = &cases;
                            let parts_r = &part_refs;
                            let exp_r = export_name.as_str();
                            let no_locals = locals.is_empty();
                            handles.push(scope.spawn(move || {
                                let mut local = Vec::with_capacity(chunk.len());
                                for z in chunk {
                                    if let Ok((toks, mut m, logp)) = typed_dec
                                        .decode_typed_module_with_parts(
                                            z,
                                            parts_r,
                                            sig_id,
                                            cfg_c.clone(),
                                            exp_r,
                                        )
                                    {
                                        let mut sc = score_typed_module(&m, cases_r);
                                        if sc.0 >= 1.0 && memory_pages.is_none() && no_locals {
                                            if let Ok(rep) =
                                                canonicalize_module(&m, EGraphConfig::default())
                                            {
                                                let canon_sc =
                                                    score_typed_module(&rep.module, cases_r);
                                                if canon_sc.0 >= 1.0
                                                    && instr_tree_node_count(&rep.module.func.body)
                                                        < instr_tree_node_count(&m.func.body)
                                                {
                                                    m = rep.module;
                                                }
                                            }
                                        }
                                        sc.2 = -(instr_tree_node_count(&m.func.body) as isize);
                                        local.push((toks, m, sc, logp));
                                    } else {
                                        local.push((
                                            Vec::new(),
                                            Module {
                                                program_ir_version: vc_ir::PROGRAM_IR_VERSION,
                                                export_name: exp_r.to_string(),
                                                imports: vec![],
                                                memory_pages: None,
                                                helpers: vec![],
                                                func: vc_ir::Func {
                                                    sig: sig_c.clone(),
                                                    locals: vec![],
                                                    body: vec![vc_ir::Instr::Return],
                                                },
                                            },
                                            (0.0, -1e9, isize::MIN),
                                            0.0f32,
                                        ));
                                    }
                                }
                                local
                            }));
                        }
                        handles
                            .into_iter()
                            .filter_map(|h| h.join().ok())
                            .collect::<Vec<_>>()
                    });

                    let mut scored = Vec::with_capacity(pop_n);
                    let mut cem_passing: Vec<(Module, f32, usize)> = Vec::new();
                    let mut idx = 0usize;
                    for batch in chunk_res {
                        for (toks, m, sc, logp) in batch {
                            if !toks.is_empty() && seen.insert(toks) {
                                total_evals += 1;
                            }
                            record_near_miss(&mut near_misses, sc, &m);
                            if sc.0 >= 1.0 {
                                cem_passing.push((m.clone(), logp, idx));
                            }
                            if sc > best_score && sc.1 > -1e8 {
                                best_score = sc;
                                best_module = Some(m);
                                cur_mu.clone_from(&pop[idx]);
                            }
                            scored.push((sc, idx));
                            idx += 1;
                        }
                    }
                    if !cem_passing.is_empty() {
                        let win_m = if cem_passing.len() == 1 {
                            cem_passing[0].0.clone()
                        } else {
                            let pool = cem_passing
                                .iter()
                                .map(|(m, lp, _)| (m.clone(), *lp))
                                .collect::<Vec<_>>();
                            Self::select_consensus_typed_winner(pool, &sig, memory_pages.is_some())
                                .unwrap_or_else(|| cem_passing[0].0.clone())
                        };
                        let win_idx = cem_passing
                            .iter()
                            .find(|(m, _, _)| m.func.body == win_m.func.body)
                            .map_or(cem_passing[0].2, |(_, _, wi)| *wi);
                        best_score = (
                            1.0,
                            0.0,
                            -(instr_tree_node_count(&win_m.func.body) as isize),
                        );
                        best_module = Some(win_m);
                        cur_mu.clone_from(&pop[win_idx]);
                        phase_stop = "typed_cem";
                        break;
                    }
                    scored.sort_by(|a, b| {
                        b.0 .0
                            .total_cmp(&a.0 .0)
                            .then_with(|| b.0 .1.total_cmp(&a.0 .1))
                            .then_with(|| b.0 .2.cmp(&a.0 .2))
                    });
                    let inv_k = 1.0 / (elite_k as f32);
                    let mut new_mu = vec![0.0f32; EMBEDDING_DIM];
                    for &(_, elite_idx) in &scored[..elite_k] {
                        for d in 0..EMBEDDING_DIM {
                            new_mu[d] += pop[elite_idx][d];
                        }
                    }
                    for m in &mut new_mu {
                        *m *= inv_k;
                    }
                    let mut new_var = vec![0.0f32; EMBEDDING_DIM];
                    for &(_, elite_idx) in &scored[..elite_k] {
                        for d in 0..EMBEDDING_DIM {
                            let diff = pop[elite_idx][d] - new_mu[d];
                            new_var[d] += diff * diff;
                        }
                    }
                    for d in 0..EMBEDDING_DIM {
                        mu[d] = 0.7 * new_mu[d] + 0.3 * mu[d];
                        sigma[d] = (0.7 * ((new_var[d] * inv_k).sqrt() + 0.08) + 0.3 * sigma[d])
                            .clamp(0.08, 0.90);
                    }
                    cur_mu.clone_from(&mu);
                }
            }

            // Top-K near-miss structural + constant repair across best neural candidates
            if best_score.0 < 1.0 {
                if let Some(ref bm) = best_module {
                    record_near_miss(&mut near_misses, best_score, bm);
                    if near_misses.is_empty()
                        && memory_pages.is_none()
                        && locals.is_empty()
                        && best_score.1 > -1e8
                    {
                        near_misses.push((best_score, bm.clone()));
                    }
                }
                let mut best_repair: Option<(usize, Module)> = None;
                let mut extra_checks = 0usize;
                let t_rep = Instant::now();
                for (_, nm) in &near_misses {
                    if t_rep.elapsed().as_millis() >= 120 || budget_exhausted_now(&t0, budget_ms) {
                        break;
                    }
                    if best_repair.is_some() {
                        if extra_checks >= 2 {
                            break;
                        }
                        extra_checks += 1;
                    }
                    if let Some(mut repaired) = repair_typed_candidate_structural(nm, &repair_cases)
                    {
                        if memory_pages.is_none() && locals.is_empty() {
                            if let Ok(rep) = canonicalize_module(&repaired, EGraphConfig::default())
                            {
                                if score_typed_module(&rep.module, &cases).0 >= 1.0
                                    && instr_tree_node_count(&rep.module.func.body)
                                        < instr_tree_node_count(&repaired.func.body)
                                {
                                    repaired = rep.module;
                                }
                            }
                        }
                        let cost = instr_tree_node_count(&repaired.func.body);
                        if best_repair.as_ref().is_none_or(|(bc, _)| cost < *bc) {
                            best_repair = Some((cost, repaired));
                        }
                    }
                }
                if let Some((cost, repaired)) = best_repair {
                    best_score = (1.0, 0.0, -(cost as isize));
                    best_module = Some(repaired);
                    link_strategy = "typed_repair".to_string();
                    phase_stop = "typed_repair";
                }
            }
            if best_score.0 < 1.0 && max_iters > 0 && !budget_exhausted_now(&t0, budget_ms) {
                if memory_pages.is_none()
                    && locals.is_empty()
                    && sig.params.iter().all(|t| *t == ValType::I32)
                    && sig.results == [ValType::I32]
                {
                    let mut i32_cases: Vec<(Vec<i32>, i32)> = Vec::with_capacity(cases.len());
                    let mut ok_i32 = true;
                    for c in &cases {
                        let mut row = Vec::with_capacity(c.args.len());
                        for a in &c.args {
                            if let TypedScalar::I32(v) = a {
                                row.push(*v);
                            } else {
                                ok_i32 = false;
                            }
                        }
                        if let TypedScalar::I32(exp) = c.expect {
                            i32_cases.push((row, exp));
                        } else {
                            ok_i32 = false;
                        }
                    }
                    if ok_i32 {
                        let case_refs: Vec<(&[i32], i32)> =
                            i32_cases.iter().map(|(a, e)| (a.as_slice(), *e)).collect();
                        let skeletons: Vec<Module> =
                            near_misses.iter().take(8).map(|(_, m)| m.clone()).collect();
                        if let Some(m) = synthesize_with_flexible_constants(
                            sig.params.len(),
                            &skeletons,
                            &case_refs,
                            &export_name,
                        ) {
                            best_score =
                                (1.0, 0.0, -(instr_tree_node_count(&m.func.body) as isize));
                            best_module = Some(m);
                            link_strategy = "typed_const_opt".to_string();
                            phase_stop = "typed_const_opt";
                        }
                    }
                }
                if best_score.0 < 1.0 && memory_pages.is_none() && locals.is_empty() {
                    if let Some(m) =
                        synthesize_typed_flexible_constants(&sig, &repair_cases, &export_name)
                    {
                        best_score = (1.0, 0.0, -(instr_tree_node_count(&m.func.body) as isize));
                        best_module = Some(m);
                        link_strategy = "typed_const_opt".to_string();
                        phase_stop = "typed_const_opt";
                    }
                }
                if best_score.0 < 1.0 && locals.is_empty() {
                    if let Some(m) =
                        synthesize_typed_bottom_up(&sig, memory_pages, &repair_cases, &export_name)
                    {
                        best_module = Some(m);
                        link_strategy = "typed_oe_bu".to_string();
                        phase_stop = "typed_oe_bu";
                    }
                }
            }
            if best_score.0 >= 1.0
                && link_strategy == "typed_repair"
                && ref_mod.is_none()
                && memory_pages.is_none()
                && locals.is_empty()
                && max_iters > 0
                && !budget_exhausted_now(&t0, budget_ms)
            {
                let cur_cost = best_module
                    .as_ref()
                    .map_or(usize::MAX, |m| instr_tree_node_count(&m.func.body));
                if cur_cost > 6 {
                    if let Some(m) =
                        synthesize_typed_bottom_up(&sig, memory_pages, &repair_cases, &export_name)
                    {
                        let oe_cost = instr_tree_node_count(&m.func.body);
                        if oe_cost < cur_cost {
                            best_module = Some(m);
                            link_strategy = "typed_oe_bu".to_string();
                            phase_stop = "typed_oe_bu";
                        }
                    }
                }
            }

            let cand_mod = best_module.ok_or_else(|| {
                OpError::new(
                    "typed synthesis produced no candidate module",
                    "Verify `typed_cases`, `param_types`, and `result_type`.",
                )
            })?;
            let wasm = lower_module(&cand_mod).map_err(|e| {
                OpError::new(
                    format!("typed Wasm lowering failed: {e:#}"),
                    "Inspect synthesized typed IR.",
                )
            })?;
            let passed = verify_typed_wasm_cases(
                &cand_mod,
                &wasm,
                &cases,
                fuel,
                link_ctx.as_ref().map(|(_, r)| r),
            )?;

            final_module = Some(cand_mod.clone());
            final_wasm = wasm;
            final_passed = passed;
            final_strategy.clone_from(&link_strategy);

            let Some(ref spec_mod) = ref_mod else {
                break;
            };
            let eq = if let Some((_, ref host_reg)) = link_ctx {
                let host_eval = |m: &str, n: &str, a: &[i32]| host_reg.invoke_i32(m, n, a);
                check_equivalence_with_host(spec_mod, &cand_mod, solver, Some(&host_eval))
            } else {
                check_equivalence_with_host(spec_mod, &cand_mod, solver, None)
            }
            .map_err(|e| {
                OpError::new(
                    format!("typed SMT equivalence check failed: {e:#}"),
                    "Ensure reference IR signature matches typed parameters and result.",
                )
            })?;
            formal_equiv = Some(eq.equivalent);
            solver_used = Some(eq.solver.clone());
            if eq.equivalent {
                break;
            }
            if round < max_cegis_rounds {
                let init_mem_ref = cases.first().map_or(&[][..], |c| c.init_mem.as_slice());
                if let Some((cx_args, cx_spec, cx_cand)) =
                    find_typed_counterexample(spec_mod, &cand_mod, init_mem_ref)
                {
                    let Some(s_args) = cx_args
                        .iter()
                        .copied()
                        .map(concrete_to_typed_scalar)
                        .collect::<Option<Vec<_>>>()
                    else {
                        break;
                    };
                    let Some(s_exp) = concrete_to_typed_scalar(cx_spec) else {
                        break;
                    };
                    let s_cand_v = concrete_to_typed_scalar(cx_cand).map(typed_scalar_json);
                    counterexamples_json.push(json!({
                        "round": round,
                        "args": s_args.iter().copied().map(typed_scalar_json).collect::<Vec<_>>(),
                        "spec_output": typed_scalar_json(s_exp),
                        "candidate_output": s_cand_v,
                    }));
                    cases.push(TypedSynthCase {
                        args: s_args,
                        expect: s_exp,
                        init_mem: init_mem_ref.to_vec(),
                    });
                    continue;
                }
            }
            break;
        }

        let module = final_module.ok_or_else(|| {
            OpError::new(
                "typed synthesis produced no candidate module",
                "Verify `typed_cases`, `param_types`, and `result_type`.",
            )
        })?;
        let wasm = final_wasm;
        let passed = final_passed;
        let link_strategy = final_strategy;

        let all_ok = (passed == cases.len()) && formal_equiv.unwrap_or(true);
        if !all_ok {
            let timed_out = budget_exhausted_now(&t0, budget_ms);
            let budget_note = match budget_ms {
                Some(ms) if timed_out => format!(" (budget_ms={ms} exhausted)"),
                _ => String::new(),
            };
            let hint = if timed_out {
                "Increase `budget_ms` or `pop_size`/`max_iters`."
            } else {
                "Add boundary `typed_cases` or increase `pop_size`/`max_iters`."
            };
            return Err(OpError::new(
                format!(
                    "typed synthesis failed to satisfy all constraints ({passed}/{} passed, formal_equiv={formal_equiv:?}){budget_note}",
                    cases.len()
                ),
                hint,
            ));
        }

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
            Some(lang) => decompile_module(&module, lang).ok(),
            None => None,
        };
        let receipt_digest = write_verification_receipt(
            args.get("receipt_out").and_then(Value::as_str),
            &wasm,
            &module,
            ref_mod.as_ref(),
            formal_equiv,
            solver_used.as_deref(),
            passed,
            cases.len(),
            fuel,
            args.get("signing_key_file").and_then(Value::as_str),
        )?;
        let compact = args
            .get("compact")
            .and_then(Value::as_bool)
            .unwrap_or(false);
        let ir_bytes = serde_json::to_vec(&module).map_err(ir_err)?;
        let ir_sha256 = sha256_hex(&ir_bytes);
        let module_val = if compact {
            Value::Null
        } else {
            serde_json::to_value(&module).map_err(ir_err)?
        };
        let (z_init_norm_val, z_best_val, z_delta_l2_val) = if want_z_telemetry {
            let z_init_norm = z_init
                .iter()
                .map(|&v| f64::from(v) * f64::from(v))
                .sum::<f64>()
                .sqrt();
            let z_delta_l2 = z_init
                .iter()
                .zip(cur_mu.iter())
                .map(|(&a, &b)| {
                    let d = f64::from(b) - f64::from(a);
                    d * d
                })
                .sum::<f64>()
                .sqrt();
            let z_best: Vec<f64> = cur_mu
                .iter()
                .map(|&v| (f64::from(v) * 1e6).round() / 1e6)
                .collect();
            (
                json!((z_init_norm * 1e6).round() / 1e6),
                json!(z_best),
                json!((z_delta_l2 * 1e6).round() / 1e6),
            )
        } else {
            (Value::Null, Value::Null, Value::Null)
        };

        let mut summary = format!(
            "synth(typed): ok={all_ok} cases={passed}/{} evals={total_evals} wasm={}B link={link_strategy}{}",
            cases.len(),
            wasm.len(),
            formal_equiv
                .map(|eq| format!(" equiv={eq} ({})", solver_used.as_deref().unwrap_or("auto")))
                .unwrap_or_default()
        );
        if let Some(code) = &decompiled {
            summary.push('\n');
            summary.push_str(code);
        }

        if !all_ok && budget_exhausted_now(&t0, budget_ms) {
            phase_stop = "budget_exhausted";
        }
        let meter = build_meter_json(
            budget_ms,
            t0.elapsed().as_secs_f64() * 1000.0,
            phase_stop,
            total_evals,
            intact_jump_used,
        );
        Ok(OpOutcome {
            summary,
            structured: json!({
                "ok": all_ok,
                "solved_cases": true,
                "link_strategy": link_strategy,
                "formal_equivalent": formal_equiv,
                "solver": solver_used,
                "cegis_rounds": cegis_rounds_run,
                "counterexamples": counterexamples_json,
                "evaluations": total_evals,
                "cases_passed": passed,
                "cases_total": cases.len(),
                "wasm_bytes": wasm.len(),
                "receipt_digest": receipt_digest,
                "ir_sha256": ir_sha256,
                "decompiled": decompiled,
                "z_init_norm": z_init_norm_val,
                "z_best": z_best_val,
                "z_delta_l2": z_delta_l2_val,
                "meter": meter,
                "module": module_val,
            }),
        })
    }
}

fn validate_no_contradictory_i32_cases(cases: &[CasePair]) -> Result<(), OpError> {
    let mut seen: HashMap<&[i32], i32> = HashMap::with_capacity(cases.len());
    for (idx, c) in cases.iter().enumerate() {
        if let Some(&prev) = seen.get(c.args.as_slice()) {
            if prev != c.expect_i32 {
                return Err(OpError::new(
                    format!(
                        "contradictory I/O specification at case {idx}: args {:?} map to both {prev} and {}",
                        c.args, c.expect_i32
                    ),
                    "Ensure every duplicate input tuple in `io`/`cases` specifies the same expected output.",
                ));
            }
        } else {
            seen.insert(c.args.as_slice(), c.expect_i32);
        }
    }
    Ok(())
}

fn typed_scalar_key(s: TypedScalar) -> (u8, u64) {
    match s {
        TypedScalar::I32(v) => (0, u64::from(v as u32)),
        TypedScalar::I64(v) => (1, v as u64),
        TypedScalar::F32(v) => (
            2,
            u64::from(if v == 0.0 {
                0.0f32.to_bits()
            } else if v.is_nan() {
                0x7fc0_0000
            } else {
                v.to_bits()
            }),
        ),
    }
}

fn validate_no_contradictory_typed_cases(cases: &[TypedSynthCase]) -> Result<(), OpError> {
    type TypedCaseKey<'a> = (Vec<(u8, u64)>, &'a [u8]);
    let mut seen: HashMap<TypedCaseKey<'_>, (u8, u64)> = HashMap::with_capacity(cases.len());
    for (idx, c) in cases.iter().enumerate() {
        let akey: Vec<(u8, u64)> = c.args.iter().copied().map(typed_scalar_key).collect();
        let exp_key = typed_scalar_key(c.expect);
        if let Some(&prev) = seen.get(&(akey.clone(), c.init_mem.as_slice())) {
            if prev != exp_key {
                return Err(OpError::new(
                    format!("contradictory `typed_cases` specification at case {idx}: duplicate input maps to conflicting outputs"),
                    "Ensure every duplicate `(args, memory_hex)` entry in `typed_cases` maps to one unique expected output.",
                ));
            }
        } else {
            seen.insert((akey, c.init_mem.as_slice()), exp_key);
        }
    }
    Ok(())
}

struct EffortParams {
    pop_size: usize,
    max_iters: usize,
    smc_particles: usize,
    wss_scale: f32,
    root_lts_budget: usize,
    intact_jump: bool,
}

fn resolve_effort_params(
    args: &serde_json::Map<String, Value>,
    default_wss: f32,
) -> Result<EffortParams, OpError> {
    let (p_pop, p_iters, p_smc, p_wss, p_lts, p_jump) = match args.get("effort") {
        None => (48usize, 25usize, 24usize, default_wss, usize::MAX, true),
        Some(v) => {
            let s = v.as_str().ok_or_else(|| {
                OpError::new(
                    "`effort` must be a string",
                    "Use `fast`, `balanced`, or `thorough`.",
                )
            })?;
            match s {
                "fast" => (8, 0, 16, 0.0, 0, true),
                "balanced" => (32, 6, 24, 0.15, 64, true),
                "thorough" => (48, 12, 32, 0.20, 128, true),
                other => {
                    return Err(OpError::new(
                        format!("unsupported `effort` preset `{other}`"),
                        "Use `fast`, `balanced`, or `thorough`.",
                    ));
                }
            }
        }
    };
    let pop_size = args
        .get("pop_size")
        .and_then(Value::as_u64)
        .map_or(p_pop, |v| v as usize)
        .clamp(8, 256);
    let max_iters = args
        .get("max_iters")
        .and_then(Value::as_u64)
        .map_or(p_iters, |v| v as usize)
        .clamp(0, 100);
    let smc_particles = args
        .get("smc_particles")
        .and_then(Value::as_u64)
        .map_or(p_smc, |v| v as usize)
        .clamp(0, 128);
    let wss_scale = args
        .get("wss_scale")
        .and_then(Value::as_f64)
        .map_or(p_wss, |v| v as f32)
        .clamp(0.0, 0.5);
    let default_lts = if p_lts == usize::MAX {
        if max_iters > 0 {
            96
        } else {
            0
        }
    } else {
        p_lts
    };
    let root_lts_budget = args
        .get("root_lts_budget")
        .and_then(Value::as_u64)
        .map_or(default_lts, |v| v as usize)
        .clamp(0, 1024);
    let intact_jump = args
        .get("intact_jump")
        .and_then(Value::as_bool)
        .unwrap_or(p_jump);
    Ok(EffortParams {
        pop_size,
        max_iters,
        smc_particles,
        wss_scale,
        root_lts_budget,
        intact_jump,
    })
}

fn parse_budget_ms(args: &serde_json::Map<String, Value>) -> Result<Option<u64>, OpError> {
    let Some(v) = args.get("budget_ms") else {
        return Ok(None);
    };
    let n = v.as_u64().ok_or_else(|| {
        OpError::new(
            "`budget_ms` must be a positive integer",
            "Pass `budget_ms` in [10, 60000] milliseconds.",
        )
    })?;
    Ok(Some(n.clamp(10, 60_000)))
}

fn budget_exhausted_now(t0: &Instant, budget_ms: Option<u64>) -> bool {
    budget_ms.is_some_and(|ms| {
        let cap_ms = f64::from(u32::try_from(ms).unwrap_or(60_000));
        t0.elapsed().as_secs_f64() * 1000.0 >= cap_ms
    })
}

fn build_meter_json(
    budget_ms: Option<u64>,
    elapsed_ms: f64,
    phase_stop: &str,
    evaluations: usize,
    intact_jump_used: bool,
) -> Value {
    let budget_exhausted = budget_ms.is_some_and(|ms| {
        let cap_ms = f64::from(u32::try_from(ms).unwrap_or(60_000));
        elapsed_ms >= cap_ms || phase_stop == "budget_exhausted"
    });
    let elapsed_val = budget_ms.map(|_| (elapsed_ms * 100.0).round() / 100.0);
    json!({
        "elapsed_ms": elapsed_val,
        "budget_ms": budget_ms,
        "budget_exhausted": budget_exhausted,
        "phase_stop": phase_stop,
        "evaluations": evaluations,
        "intact_jump_used": intact_jump_used,
    })
}

fn encode_candidate_behavior(
    cand_mod: &Module,
    cases: &[TypedSynthCase],
    typed_enc: &TypedSpecEncoder,
    sig: &FuncSig,
    sig_id: usize,
    has_memory: bool,
    has_locals: bool,
) -> Option<Vec<f32>> {
    let mut io_cases = Vec::with_capacity(cases.len());
    for c in cases {
        let cargs: Vec<ConcreteVal> = c.args.iter().copied().map(typed_to_concrete).collect();
        let (got, mem_after) = eval_concrete_module(cand_mod, &cargs, &c.init_mem)?;
        let expect = concrete_to_typed_scalar(got)?;
        let nz = if c.init_mem.is_empty() {
            0.0
        } else {
            c.init_mem.iter().filter(|&&b| b != 0).count() as f32 / (c.init_mem.len().max(1) as f32)
        };
        let delta_frac = if has_memory && !c.init_mem.is_empty() {
            let cmp_len = c.init_mem.len().min(mem_after.len());
            let diffs = c.init_mem[..cmp_len]
                .iter()
                .zip(mem_after[..cmp_len].iter())
                .filter(|(a, b)| a != b)
                .count();
            diffs as f32 / (cmp_len.max(1) as f32)
        } else {
            0.0
        };
        io_cases.push(
            TypedIoCase {
                args: c.args.clone(),
                expect,
                has_memory,
                mem_in_nonzero_frac: nz,
                mem_out_delta_frac: delta_frac,
                mem_words: [0; 4],
            }
            .with_memory(&c.init_mem),
        );
    }
    typed_enc
        .encode_typed_cases_with_parts(sig, sig_id, &io_cases, has_memory, has_locals)
        .ok()
        .map(|e| e.z_whole)
}

#[allow(clippy::too_many_arguments, clippy::type_complexity)]
fn probe_intact_jump(
    intact: &IntactJumpOperator,
    typed_enc: &TypedSpecEncoder,
    typed_dec: &TypedLatentDecoder,
    seed_cand: &Module,
    cases: &[TypedSynthCase],
    sig: &FuncSig,
    sig_id: usize,
    typed_cfg: &TypedValConfig,
    round_z: &[f32],
    part_refs: &[&[f32]],
    export_name: &str,
    wss_s: f32,
    seed: u64,
    no_memory: bool,
    no_locals: bool,
    near_misses: &mut Vec<((f64, f64, isize), Module)>,
    best_score: (f64, f64, isize),
) -> Option<(
    Vec<f32>,
    Vec<f32>,
    usize,
    Option<(Module, (f64, f64, isize))>,
    Option<(Module, (f64, f64, isize))>,
)> {
    let z_cur = encode_candidate_behavior(
        seed_cand, cases, typed_enc, sig, sig_id, !no_memory, !no_locals,
    )?;

    let mut evals = 0usize;
    let mut cur_best_sc = best_score;
    let mut cur_best_mod: Option<Module> = None;

    let eval_cand = |mut m: Module,
                     evals: &mut usize,
                     cur_best_sc: &mut (f64, f64, isize),
                     cur_best_mod: &mut Option<Module>,
                     nm_pool: &mut Vec<((f64, f64, isize), Module)>|
     -> Option<(Module, (f64, f64, isize))> {
        *evals += 1;
        let mut sc = score_typed_module(&m, cases);
        if sc.0 >= 1.0 && no_memory && no_locals {
            if let Ok(rep) = canonicalize_module(&m, EGraphConfig::default()) {
                if score_typed_module(&rep.module, cases).0 >= 1.0
                    && instr_tree_node_count(&rep.module.func.body)
                        < instr_tree_node_count(&m.func.body)
                {
                    m = rep.module;
                }
            }
        }
        sc.2 = -(instr_tree_node_count(&m.func.body) as isize);
        if sc.0 >= 1.0 {
            return Some((m, sc));
        }
        if sc.0 >= 0.5 && !nm_pool.iter().any(|(_, ex)| ex.func.body == m.func.body) {
            nm_pool.push((sc, m.clone()));
            nm_pool.sort_by(|a, b| {
                b.0 .0
                    .total_cmp(&a.0 .0)
                    .then_with(|| b.0 .1.total_cmp(&a.0 .1))
                    .then_with(|| b.0 .2.cmp(&a.0 .2))
            });
            nm_pool.truncate(16);
        }
        if sc > *cur_best_sc {
            *cur_best_sc = sc;
            *cur_best_mod = Some(m);
        }
        None
    };

    let decode_jump_target =
        |z_target: &[f32],
         salt: u64,
         evals: &mut usize,
         cur_best_sc: &mut (f64, f64, isize),
         cur_best_mod: &mut Option<Module>,
         nm_pool: &mut Vec<((f64, f64, isize), Module)>| {
            if let Ok((_, jm, _)) = typed_dec.decode_typed_module_with_parts(
                z_target,
                part_refs,
                sig_id,
                typed_cfg.clone(),
                export_name,
            ) {
                if let Some(win) = eval_cand(jm, evals, cur_best_sc, cur_best_mod, nm_pool) {
                    return Some(win);
                }
            }
            let cands = collect_additive_typed_candidates(
                typed_dec,
                z_target,
                part_refs,
                sig_id,
                typed_cfg,
                export_name,
                6,
                wss_s * 0.5,
                seed.wrapping_add(salt),
            );
            let mut passing: Vec<(Module, f32)> = Vec::new();
            for (_toks, mod_cand, avg_logp) in cands {
                if let Some((win_m, _)) =
                    eval_cand(mod_cand, evals, cur_best_sc, cur_best_mod, nm_pool)
                {
                    passing.push((win_m, avg_logp));
                }
            }
            ManifoldEngine::select_consensus_typed_winner(passing, sig, !no_memory).map(|win| {
                let sc = (1.0, 0.0, -(instr_tree_node_count(&win.func.body) as isize));
                (win, sc)
            })
        };

    let pred1 = intact.predict(&z_cur, round_z, sig_id).ok()?;
    let z_jump1: Vec<f32> = z_cur
        .iter()
        .zip(pred1.delta_mu.iter())
        .map(|(&a, &d)| (a + d).clamp(-4.0, 4.0))
        .collect();
    let jump_sigma1: Vec<f32> = pred1.sigma.iter().map(|&s| s.clamp(0.15, 0.85)).collect();

    if let Some(win1) = decode_jump_target(
        &z_jump1,
        77_773,
        &mut evals,
        &mut cur_best_sc,
        &mut cur_best_mod,
        near_misses,
    ) {
        return Some((z_jump1, jump_sigma1, evals, Some(win1), None));
    }

    let z_step2_in = cur_best_mod
        .as_ref()
        .and_then(|m| {
            encode_candidate_behavior(m, cases, typed_enc, sig, sig_id, !no_memory, !no_locals)
        })
        .unwrap_or_else(|| z_jump1.clone());
    if let Ok(pred2) = intact.predict(&z_step2_in, round_z, sig_id) {
        let z_jump2: Vec<f32> = z_step2_in
            .iter()
            .zip(pred2.delta_mu.iter())
            .map(|(&a, &d)| (a + d).clamp(-4.0, 4.0))
            .collect();
        let jump_sigma2: Vec<f32> = pred2.sigma.iter().map(|&s| s.clamp(0.15, 0.85)).collect();
        if let Some(win2) = decode_jump_target(
            &z_jump2,
            88_887,
            &mut evals,
            &mut cur_best_sc,
            &mut cur_best_mod,
            near_misses,
        ) {
            return Some((z_jump2, jump_sigma2, evals, Some(win2), None));
        }
    }

    let improved = cur_best_mod.map(|m| (m, cur_best_sc));
    Some((z_jump1, jump_sigma1, evals, None, improved))
}

#[allow(clippy::too_many_arguments)]
fn collect_additive_typed_candidates(
    typed_dec: &TypedLatentDecoder,
    z: &[f32],
    parts: &[&[f32]],
    sig_id: usize,
    typed_cfg: &TypedValConfig,
    export_name: &str,
    n_tok: usize,
    wss_scale: f32,
    seed: u64,
) -> Vec<(Vec<usize>, Module, f32)> {
    let mut combined: Vec<(Vec<usize>, Module, f32)> = Vec::new();
    let mut seen: HashSet<Vec<usize>> = HashSet::new();

    if let Ok(tok_cands) = typed_dec.decode_typed_module_candidates_with_parts_scored(
        z,
        parts,
        sig_id,
        typed_cfg.clone(),
        export_name,
        n_tok,
        seed,
    ) {
        for item in tok_cands {
            if seen.insert(item.0.clone()) {
                combined.push(item);
            }
        }
    }

    if wss_scale > 0.0 && n_tok > 0 {
        let n_wss = (n_tok / 2).clamp(4, 12);
        if let Ok(wss_cands) = typed_dec.decode_typed_module_wss_with_parts_scored(
            z,
            parts,
            sig_id,
            typed_cfg.clone(),
            export_name,
            n_wss,
            wss_scale,
            0.35,
            seed,
        ) {
            for item in wss_cands {
                if seen.insert(item.0.clone()) {
                    combined.push(item);
                }
            }
        }
    }
    combined
}

#[derive(Clone, Debug)]
struct TypedSynthCase {
    args: Vec<TypedScalar>,
    expect: TypedScalar,
    init_mem: Vec<u8>,
}

fn parse_opt_init_z(v: Option<&Value>) -> Result<Option<Vec<f32>>, OpError> {
    let Some(val) = v else {
        return Ok(None);
    };
    let arr = val.as_array().ok_or_else(|| {
        OpError::new(
            "`init_z` must be a 256-float array",
            "Pass a 256-float array for `init_z`.",
        )
    })?;
    if arr.len() != EMBEDDING_DIM {
        return Err(OpError::new(
            format!(
                "`init_z` length {} != EMBEDDING_DIM ({EMBEDDING_DIM})",
                arr.len()
            ),
            "Pass a 256-float vector for `init_z`.",
        ));
    }
    let mut out = Vec::with_capacity(EMBEDDING_DIM);
    for (i, item) in arr.iter().enumerate() {
        let f = item.as_f64().ok_or_else(|| {
            OpError::new(
                format!("`init_z[{i}]` must be a number"),
                "Pass finite floats.",
            )
        })?;
        if !f.is_finite() {
            return Err(OpError::new(
                format!("`init_z[{i}]` is non-finite"),
                "All `init_z` entries must be finite.",
            ));
        }
        out.push(f as f32);
    }
    Ok(Some(out))
}

fn parse_val_type_str(s: &str) -> Result<ValType, OpError> {
    match s {
        "i32" => Ok(ValType::I32),
        "i64" => Ok(ValType::I64),
        "f32" => Ok(ValType::F32),
        other => Err(OpError::new(
            format!("unsupported typed synth ValType `{other}`"),
            "Use `i32`, `i64`, or `f32`.",
        )),
    }
}

fn parse_val_types_opt(val: Option<&Value>) -> Result<Option<Vec<ValType>>, OpError> {
    let Some(v) = val else {
        return Ok(None);
    };
    let arr = v.as_array().ok_or_else(|| {
        OpError::new(
            "`param_types`/`locals` must be arrays",
            "Use `[\"i64\", \"i64\"]`.",
        )
    })?;
    let mut out = Vec::with_capacity(arr.len());
    for item in arr {
        let s = item.as_str().ok_or_else(|| {
            OpError::new(
                "type array entries must be strings",
                "Use `i32`, `i64`, or `f32`.",
            )
        })?;
        out.push(parse_val_type_str(s)?);
    }
    Ok(Some(out))
}

fn parse_typed_scalar_json(item: &Value) -> Result<TypedScalar, OpError> {
    let ty = item.get("type").and_then(Value::as_str).ok_or_else(|| {
        OpError::new(
            "typed value missing `type`",
            "Use `{type: \"i64\", value: 123}`.",
        )
    })?;
    let val = item.get("value").ok_or_else(|| {
        OpError::new(
            "typed value missing `value`",
            "Use `{type: \"i64\", value: 123}`.",
        )
    })?;
    match ty {
        "i32" => Ok(TypedScalar::I32(
            val.as_i64()
                .and_then(|n| i32::try_from(n).ok())
                .ok_or_else(|| OpError::new("invalid i32 typed value", "Use 32-bit int."))?,
        )),
        "i64" => Ok(TypedScalar::I64(val.as_i64().ok_or_else(|| {
            OpError::new("invalid i64 typed value", "Use 64-bit int.")
        })?)),
        "f32" => Ok(TypedScalar::F32(
            val.as_f64()
                .map(|f| f as f32)
                .ok_or_else(|| OpError::new("invalid f32 typed value", "Use number."))?,
        )),
        other => Err(OpError::new(
            format!("unsupported typed scalar `{other}`"),
            "Use `i32`, `i64`, or `f32`.",
        )),
    }
}

fn parse_typed_synth_cases(
    args: &serde_json::Map<String, Value>,
) -> Result<Vec<TypedSynthCase>, OpError> {
    let arr = args
        .get("typed_cases")
        .and_then(Value::as_array)
        .ok_or_else(|| {
            OpError::new(
                "`typed_cases` must be a non-empty array",
                "Pass `typed_cases: [{args:[{type:\"i64\",value:1}], expect:{type:\"i64\",value:1}}]`.",
            )
        })?;
    if arr.is_empty() {
        return Err(OpError::new(
            "`typed_cases` cannot be empty",
            "Provide at least one typed I/O example.",
        ));
    }
    let mut out = Vec::with_capacity(arr.len());
    for item in arr {
        let a_arr = item.get("args").and_then(Value::as_array).ok_or_else(|| {
            OpError::new("`typed_cases` item missing `args` array", "Include `args`.")
        })?;
        let mut s_args = Vec::with_capacity(a_arr.len());
        for a in a_arr {
            s_args.push(parse_typed_scalar_json(a)?);
        }
        let exp_v = item.get("expect").ok_or_else(|| {
            OpError::new("`typed_cases` item missing `expect`", "Include `expect`.")
        })?;
        let expect = parse_typed_scalar_json(exp_v)?;
        let init_mem = match item.get("memory_hex").and_then(Value::as_str) {
            Some(mh) => decode_hex_bytes(mh)?,
            None => Vec::new(),
        };
        out.push(TypedSynthCase {
            args: s_args,
            expect,
            init_mem,
        });
    }
    Ok(out)
}

fn typed_to_concrete(s: TypedScalar) -> ConcreteVal {
    match s {
        TypedScalar::I32(v) => ConcreteVal::I32(v),
        TypedScalar::I64(v) => ConcreteVal::I64(v),
        TypedScalar::F32(v) => ConcreteVal::F32(v),
    }
}

fn typed_to_wasm(s: TypedScalar) -> WasmScalar {
    match s {
        TypedScalar::I32(v) => WasmScalar::I32(v),
        TypedScalar::I64(v) => WasmScalar::I64(v),
        TypedScalar::F32(v) => WasmScalar::F32(v),
    }
}

fn concrete_to_typed_scalar(c: ConcreteVal) -> Option<TypedScalar> {
    match c {
        ConcreteVal::I32(v) => Some(TypedScalar::I32(v)),
        ConcreteVal::I64(v) => Some(TypedScalar::I64(v)),
        ConcreteVal::F32(v) => Some(TypedScalar::F32(v)),
        ConcreteVal::F64(_) => None,
    }
}

fn typed_scalar_json(s: TypedScalar) -> Value {
    match s {
        TypedScalar::I32(v) => json!({"type": "i32", "value": v}),
        TypedScalar::I64(v) => json!({"type": "i64", "value": v}),
        TypedScalar::F32(v) => json!({"type": "f32", "value": f64::from(v)}),
    }
}

fn concrete_match_error(got: ConcreteVal, want: ConcreteVal) -> Option<(bool, f64)> {
    match (got, want) {
        (ConcreteVal::I32(a), ConcreteVal::I32(b)) => Some((
            a == b,
            (1.0 + (i64::from(a) - i64::from(b)).abs() as f64).ln(),
        )),
        (ConcreteVal::I64(a), ConcreteVal::I64(b)) => {
            let diff = (i128::from(a) - i128::from(b))
                .abs()
                .min(i128::from(i64::MAX)) as f64;
            Some((a == b, (1.0 + diff).ln()))
        }
        (ConcreteVal::F32(a), ConcreteVal::F32(b)) => {
            if !a.is_finite() && !b.is_finite() {
                Some((a.is_nan() && b.is_nan(), 0.0))
            } else if !a.is_finite() || !b.is_finite() {
                Some((false, 50.0))
            } else {
                let diff = f64::from((a - b).abs());
                let eq = a.to_bits() == b.to_bits() || diff <= 1e-5;
                Some((eq, (1.0 + diff).ln()))
            }
        }
        _ => None,
    }
}

fn score_typed_module(module: &Module, cases: &[TypedSynthCase]) -> (f64, f64, isize) {
    let mut passed = 0usize;
    let mut err = 0.0f64;
    for c in cases {
        let cargs: Vec<ConcreteVal> = c.args.iter().copied().map(typed_to_concrete).collect();
        let want = typed_to_concrete(c.expect);
        let Some((got, _)) = eval_concrete_module(module, &cargs, &c.init_mem) else {
            return (0.0, -1e9, -(module.func.body.len() as isize));
        };
        let Some((matched, e)) = concrete_match_error(got, want) else {
            return (0.0, -1e9, -(module.func.body.len() as isize));
        };
        if matched {
            passed += 1;
        }
        err += e;
    }
    let n = cases.len().max(1) as f64;
    (
        passed as f64 / n,
        -(err / n),
        -(module.func.body.len() as isize),
    )
}

fn collect_typed_tier0_matches(
    sig: &FuncSig,
    export_name: &str,
    cases: &[TypedSynthCase],
) -> Vec<(Module, usize)> {
    use vc_ir::Instr as I;
    use vc_ir::ValType as V;

    let mut out = Vec::new();
    let Some(res_t) = sig.results.first().copied() else {
        return out;
    };
    let unary_bodies: Vec<Vec<I>> = match (sig.params.as_slice(), res_t) {
        ([V::I32], V::I32) => vec![
            vec![I::LocalGet { index: 0 }, I::Return],
            vec![
                I::LocalGet { index: 0 },
                I::LocalGet { index: 0 },
                I::I32Add,
                I::Return,
            ],
            vec![
                I::LocalGet { index: 0 },
                I::LocalGet { index: 0 },
                I::I32Mul,
                I::Return,
            ],
            vec![
                I::LocalGet { index: 0 },
                I::I32Const { value: 1 },
                I::I32And,
                I::Return,
            ],
            vec![
                I::LocalGet { index: 0 },
                I::I32Const { value: 0 },
                I::LocalGet { index: 0 },
                I::I32Const { value: 0 },
                I::I32GtS,
                I::Select,
                I::Return,
            ],
            vec![I::LocalGet { index: 0 }, I::I32Eqz, I::Return],
        ],
        ([V::I64], V::I64) => vec![
            vec![I::LocalGet { index: 0 }, I::Return],
            vec![
                I::LocalGet { index: 0 },
                I::LocalGet { index: 0 },
                I::I64Add,
                I::Return,
            ],
            vec![
                I::LocalGet { index: 0 },
                I::LocalGet { index: 0 },
                I::I64Mul,
                I::Return,
            ],
            vec![
                I::LocalGet { index: 0 },
                I::I64Const { value: 1 },
                I::I64And,
                I::Return,
            ],
        ],
        ([V::F32], V::F32) => vec![
            vec![I::LocalGet { index: 0 }, I::Return],
            vec![I::LocalGet { index: 0 }, I::F32Neg, I::Return],
            vec![I::LocalGet { index: 0 }, I::F32Abs, I::Return],
            vec![
                I::LocalGet { index: 0 },
                I::LocalGet { index: 0 },
                I::F32Add,
                I::Return,
            ],
            vec![
                I::LocalGet { index: 0 },
                I::LocalGet { index: 0 },
                I::F32Mul,
                I::Return,
            ],
        ],
        _ => Vec::new(),
    };
    let mut evals = 0usize;
    for body in unary_bodies {
        let m = Module {
            program_ir_version: vc_ir::PROGRAM_IR_VERSION,
            export_name: export_name.to_string(),
            imports: Vec::new(),
            memory_pages: None,
            helpers: Vec::new(),
            func: vc_ir::Func {
                sig: sig.clone(),
                locals: Vec::new(),
                body,
            },
        };
        evals += 1;
        if score_typed_module(&m, cases).0 >= 1.0 {
            out.push((m, evals));
        }
    }
    if let Some((ops, orderings)) = typed_tier0_ops(sig) {
        for ord in orderings {
            for op in ops {
                let mut body = Vec::with_capacity(ord.len() + 2);
                for &idx in *ord {
                    body.push(I::LocalGet { index: idx });
                }
                body.push(op.clone());
                body.push(I::Return);
                let m = Module {
                    program_ir_version: vc_ir::PROGRAM_IR_VERSION,
                    export_name: export_name.to_string(),
                    imports: Vec::new(),
                    memory_pages: None,
                    helpers: Vec::new(),
                    func: vc_ir::Func {
                        sig: sig.clone(),
                        locals: Vec::new(),
                        body,
                    },
                };
                evals += 1;
                if score_typed_module(&m, cases).0 >= 1.0 {
                    out.push((m, evals));
                }
            }
        }
    }
    out
}

fn typed_tier0_ops(sig: &FuncSig) -> Option<(&'static [vc_ir::Instr], &'static [&'static [u32]])> {
    use vc_ir::Instr as I;
    use vc_ir::ValType as V;

    let res_t = sig.results.first().copied()?;
    let ops: &'static [I] = match (sig.params.as_slice(), res_t) {
        ([V::I32], V::I32) => &[I::I32Eqz],
        ([V::I64], V::I32) => &[I::I32WrapI64],
        ([V::F32], V::I32) => &[I::I32TruncF32S],
        ([V::I32], V::I64) => &[I::I64ExtendI32S],
        ([V::I32], V::F32) => &[I::F32ConvertI32S],
        ([V::F32], V::F32) => &[I::F32Neg, I::F32Abs],
        ([V::I32, V::I32], V::I32) => &[
            I::I32Add,
            I::I32Sub,
            I::I32Mul,
            I::I32And,
            I::I32Or,
            I::I32Xor,
            I::I32Shl,
            I::I32ShrS,
            I::I32ShrU,
            I::I32LtS,
            I::I32LtU,
            I::I32GtS,
            I::I32GtU,
            I::I32Eq,
        ],
        ([V::I64, V::I64], V::I64) => &[
            I::I64Add,
            I::I64Sub,
            I::I64Mul,
            I::I64And,
            I::I64Or,
            I::I64Xor,
            I::I64Shl,
            I::I64ShrS,
            I::I64ShrU,
        ],
        ([V::I64, V::I64], V::I32) => &[I::I64Eq, I::I64LtS, I::I64LtU, I::I64GtS, I::I64GtU],
        ([V::F32, V::F32], V::F32) => &[I::F32Add, I::F32Sub, I::F32Mul, I::F32Div],
        ([V::F32, V::F32], V::I32) => &[I::F32Gt, I::F32Lt],
        _ => return None,
    };
    let orderings: &'static [&'static [u32]] = match sig.params.len() {
        1 => &[&[0]],
        2 => &[&[0, 1], &[1, 0]],
        _ => return None,
    };
    Some((ops, orderings))
}

fn probe_typed_tier0_templates(
    sig: &FuncSig,
    export_name: &str,
    cases: &[TypedSynthCase],
) -> Option<(Module, usize)> {
    let (ops, orderings) = typed_tier0_ops(sig)?;
    let mut evals = 0usize;
    for ord in orderings {
        for op in ops {
            let mut body = Vec::with_capacity(ord.len() + 2);
            for &idx in *ord {
                body.push(vc_ir::Instr::LocalGet { index: idx });
            }
            body.push(op.clone());
            body.push(vc_ir::Instr::Return);
            let m = Module {
                program_ir_version: vc_ir::PROGRAM_IR_VERSION,
                export_name: export_name.to_string(),
                imports: Vec::new(),
                memory_pages: None,
                helpers: Vec::new(),
                func: vc_ir::Func {
                    sig: sig.clone(),
                    locals: Vec::new(),
                    body,
                },
            };
            evals += 1;
            if score_typed_module(&m, cases).0 >= 1.0 {
                return Some((m, evals));
            }
        }
    }
    None
}

fn verify_typed_wasm_cases(
    module: &Module,
    wasm: &[u8],
    cases: &[TypedSynthCase],
    fuel: u64,
    host_reg: Option<&HostRegistry>,
) -> Result<usize, OpError> {
    let limits = Limits {
        fuel,
        max_wall_ms: None,
    };
    if !module.imports.is_empty() {
        let reg = host_reg.ok_or_else(|| {
            OpError::new(
                "imported typed module lacks host registry",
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
        let policy = WasmPolicy {
            allow_imports: true,
            allow_memory: module.memory_pages.is_some(),
            allow_tables: false,
        };
        let compiled =
            CompiledModule::new_with_host(wasm, policy, CompileLimits::default(), &least_priv)
                .map_err(|e| {
                    OpError::new(
                        format!("typed Wasm host compile failed: {e:#}"),
                        "Check IR.",
                    )
                })?;
        let mut sess = compiled
            .prepare_invoke_with_host(&module.export_name, &least_priv)
            .map_err(|e| {
                OpError::new(
                    format!("typed Wasm host instantiate failed: {e:#}"),
                    "Check IR.",
                )
            })?;
        let mut passed = 0usize;
        for c in cases {
            let mut i32_args = Vec::with_capacity(c.args.len());
            for a in &c.args {
                if let TypedScalar::I32(v) = *a {
                    i32_args.push(v);
                }
            }
            if i32_args.len() != c.args.len() {
                continue;
            }
            if let (Ok(got), TypedScalar::I32(exp)) =
                (sess.invoke_i32_return(&i32_args, limits), c.expect)
            {
                if got == exp {
                    passed += 1;
                }
            }
        }
        return Ok(passed);
    }

    let policy = WasmPolicy {
        allow_imports: false,
        allow_memory: module.memory_pages.is_some(),
        allow_tables: false,
    };
    let compiled = CompiledModule::new_with_policy(wasm, policy, CompileLimits::default())
        .map_err(|e| OpError::new(format!("typed Wasm compile failed: {e:#}"), "Check IR."))?;
    let mut passed = 0usize;
    for c in cases {
        let wargs: Vec<WasmScalar> = c.args.iter().copied().map(typed_to_wasm).collect();
        let res = if module.memory_pages.is_some() {
            compiled
                .invoke_scalar_with_memory(&module.export_name, &wargs, &c.init_mem, limits, None)
                .map(|(v, _)| v)
        } else {
            compiled.invoke_scalar_return(&module.export_name, &wargs, limits)
        };
        if let Ok(got) = res {
            let ok = match (got, c.expect) {
                (WasmScalar::I32(a), TypedScalar::I32(b)) => a == b,
                (WasmScalar::I64(a), TypedScalar::I64(b)) => a == b,
                (WasmScalar::F32(a), TypedScalar::F32(b)) => {
                    (a.is_nan() && b.is_nan()) || (a - b).abs() <= 1e-5
                }
                _ => false,
            };
            if ok {
                passed += 1;
            }
        }
    }
    Ok(passed)
}

fn extract_prompt_literals(prompt: &str) -> (Vec<i64>, Vec<f32>) {
    let mut ints = Vec::new();
    let mut floats = Vec::new();
    let mut float_bits = Vec::new();

    let push_int =
        |v: i64, ints: &mut Vec<i64>, floats: &mut Vec<f32>, float_bits: &mut Vec<u32>| {
            if !ints.contains(&v) {
                ints.push(v);
            }
            if v.abs() <= 1_000_000 {
                let fv = v as f32;
                let b = fv.to_bits();
                if !float_bits.contains(&b) {
                    float_bits.push(b);
                    floats.push(fv);
                }
            }
        };

    for raw in prompt.split(|c: char| {
        c.is_whitespace()
            || matches!(
                c,
                ',' | ';'
                    | '('
                    | ')'
                    | '['
                    | ']'
                    | '{'
                    | '}'
                    | ':'
                    | '='
                    | '+'
                    | '/'
                    | '*'
                    | '<'
                    | '>'
                    | '!'
                    | '?'
                    | '"'
                    | '\''
            )
    }) {
        let tok = raw
            .trim_start_matches(['(', '[', '{', '"', '\''])
            .trim_end_matches(['.', ',', ';', ':', '!', '?', ')', ']', '}', '"', '\'']);
        if tok.is_empty() {
            continue;
        }
        if let Some(hex_body) = tok.strip_prefix("0x").or_else(|| tok.strip_prefix("0X")) {
            if let Ok(u) = u64::from_str_radix(hex_body, 16) {
                if let Ok(s64) = i64::try_from(u) {
                    push_int(s64, &mut ints, &mut floats, &mut float_bits);
                }
                if let Ok(u32v) = u32::try_from(u) {
                    push_int(
                        i64::from(u32v as i32),
                        &mut ints,
                        &mut floats,
                        &mut float_bits,
                    );
                }
            }
            continue;
        }
        if let Some(neg_hex) = tok.strip_prefix("-0x").or_else(|| tok.strip_prefix("-0X")) {
            if let Ok(u) = i64::from_str_radix(neg_hex, 16) {
                push_int(-u, &mut ints, &mut floats, &mut float_bits);
            }
            continue;
        }
        if tok.contains('.') || tok.contains('e') || tok.contains('E') {
            if let Ok(fv) = tok.parse::<f32>() {
                if fv.is_finite() {
                    let b = fv.to_bits();
                    if !float_bits.contains(&b) {
                        float_bits.push(b);
                        floats.push(fv);
                    }
                }
            }
            continue;
        }
        if let Ok(iv) = tok.parse::<i64>() {
            push_int(iv, &mut ints, &mut floats, &mut float_bits);
        }
    }
    (ints, floats)
}

fn collect_body_literals(body: &[vc_ir::Instr], ints: &mut Vec<i64>, float_bits: &mut Vec<u32>) {
    for ins in body {
        match ins {
            vc_ir::Instr::I32Const { value } => {
                let v = i64::from(*value);
                if !ints.contains(&v) {
                    ints.push(v);
                }
            }
            vc_ir::Instr::I64Const { value } => {
                if !ints.contains(value) {
                    ints.push(*value);
                }
            }
            vc_ir::Instr::F32Const { value } => {
                if value.is_finite() {
                    let b = value.to_bits();
                    if !float_bits.contains(&b) {
                        float_bits.push(b);
                    }
                }
            }
            vc_ir::Instr::Block { body, .. } | vc_ir::Instr::Loop { body, .. } => {
                collect_body_literals(body, ints, float_bits);
            }
            vc_ir::Instr::IfElse {
                then_body,
                else_body,
                ..
            } => {
                collect_body_literals(then_body, ints, float_bits);
                collect_body_literals(else_body, ints, float_bits);
            }
            _ => {}
        }
    }
}

fn literal_match_bonus(module: &Module, prompt_ints: &[i64], prompt_floats: &[f32]) -> f32 {
    let mut mod_ints = Vec::new();
    let mut mod_float_bits = Vec::new();
    collect_body_literals(&module.func.body, &mut mod_ints, &mut mod_float_bits);

    let mut score = 0.0f32;
    for v in mod_ints {
        if prompt_ints.contains(&v) {
            score += if v == 0 || v == 1 { 0.05 } else { 0.45 };
        } else if v != 0 && v != 1 {
            score -= 0.15;
        }
    }
    for b in mod_float_bits {
        let fv = f32::from_bits(b);
        let is_triv = (fv - 0.0).abs() < 1e-6 || (fv - 1.0).abs() < 1e-6;
        if prompt_floats.iter().any(|&pf| (fv - pf).abs() <= 1e-4) {
            score += if is_triv { 0.05 } else { 0.45 };
        } else if !is_triv {
            score -= 0.15;
        }
    }
    score.clamp(-0.6, 1.5)
}

#[cfg(test)]
mod tests {
    use super::*;
    use vc_ir::{Func, FuncSig, Instr, PROGRAM_IR_VERSION};

    fn mk_test_mod(body: Vec<Instr>) -> Module {
        Module {
            program_ir_version: PROGRAM_IR_VERSION,
            export_name: "run".to_string(),
            imports: Vec::new(),
            memory_pages: None,
            helpers: Vec::new(),
            func: Func {
                sig: FuncSig {
                    params: vec![ValType::I32],
                    results: vec![ValType::I32],
                },
                locals: Vec::new(),
                body,
            },
        }
    }

    #[test]
    fn extract_prompt_literals_handles_signed_hex_and_floats() {
        let (ints, floats) =
            extract_prompt_literals("Return (x & 0xff) + -5 or clamp to 2.5 and 1.0.");
        assert!(ints.contains(&255));
        assert!(ints.contains(&-5));
        assert!(floats.iter().any(|&f| (f - 2.5).abs() < 1e-5));
        assert!(floats.iter().any(|&f| (f - 1.0).abs() < 1e-5));
        // Identifier words like `i32` or `arg0` must never produce spurious numbers.
        let (clean_i, clean_f) = extract_prompt_literals("Take i32 arg0 and compute abs_diff.");
        assert_eq!(clean_i, Vec::<i64>::new());
        assert_eq!(clean_f, Vec::<f32>::new());
    }

    #[test]
    fn literal_match_bonus_rewards_prompt_constants_and_penalizes_spurious() {
        let (ints, floats) = extract_prompt_literals("Return x + 42.");
        let good = mk_test_mod(vec![
            Instr::LocalGet { index: 0 },
            Instr::I32Const { value: 42 },
            Instr::I32Add,
            Instr::Return,
        ]);
        let wrong = mk_test_mod(vec![
            Instr::LocalGet { index: 0 },
            Instr::I32Const { value: 99 },
            Instr::I32Add,
            Instr::Return,
        ]);
        assert!((literal_match_bonus(&good, &ints, &floats) - 0.45).abs() < 1e-5);
        assert!((literal_match_bonus(&wrong, &ints, &floats) + 0.15).abs() < 1e-5);
    }
}
