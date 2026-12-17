//! Pure-Rust latent CEM + SMC program synthesis engine shared by `manifold` and `vectorc synth`.

use std::collections::HashSet;
use std::fs;
use std::path::Path;

use serde_json::{json, Value};
use vc_bridge::{SafetensorsLatentDecoder, SplitMix64, EMBEDDING_DIM};
use vc_ir::decompile::decompile_module;
use vc_ir::eval_tokens_i32_fast;
use vc_ir::tokens::decode_tokens;
use vc_ir::{apply_cas_patch, IrPatch, Module};
use vc_link::{synthesize_linked, SynthLinkedConfig};
use vc_lower_wasm::lower_module;
use vc_refine::const_opt::{repair_candidate_constants, synthesize_with_flexible_constants};
use vc_refine::{canonicalize_module, EGraphConfig};
use vc_smt::check_equivalence_with_host;
use vc_verify::sha256_hex;

use super::common::{
    ir_err, load_link_context_cached, parse_module_path, parse_module_value, parse_opt_lang,
    parse_solver, parse_synth_cases, verify_wasm_cases, write_verification_receipt, CasePair,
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

impl ManifoldEngine {
    pub(crate) fn op_synth(
        &self,
        args: &serde_json::Map<String, Value>,
    ) -> Result<OpOutcome, OpError> {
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
        let z_enc_with_parts = spec_encoder.and_then(|enc| {
            let pairs: Vec<(&[i32], i32)> = cases
                .iter()
                .map(|c| (c.args.as_slice(), c.expect_i32))
                .collect();
            enc.encode_cases_with_parts(num_params, &pairs).ok()
        });
        let z_public = z_enc_with_parts.as_ref().map(|e| e.z_whole.clone());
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

            if !solved_via_link {
                // π1 Flow+Value screen: sample 8 conditional rectified-flow latents, re-rank with
                // the CAFT-enabled distributional value expert, and test top-4 greedily before CEM.
                if let (Some(enc_out), Some(flow), Some(critic)) = (
                    &z_enc_with_parts,
                    self.load_flow(),
                    self.load_value_expert(),
                ) {
                    if let Ok(props) = flow.sample_latents(
                        &enc_out.z_whole,
                        8,
                        8,
                        seed.wrapping_add((rnd as u64) * 97),
                    ) {
                        if let Ok(ranked) =
                            critic.rank_latents_with_parts(&props, &enc_out.z_whole, &enc_out.parts)
                        {
                            for &(p_idx, _) in ranked.iter().take(4) {
                                if let Ok(toks) = decoder.decode_tokens_with_parts(
                                    &props[p_idx],
                                    &part_slices,
                                    num_params,
                                ) {
                                    total_evals += 1;
                                    let sc = score_pure_tokens(&toks, num_params, &cases);
                                    if sc.0 >= 1.0 {
                                        let decoded =
                                            decode_tokens(&toks, num_params, &export_name)
                                                .map_err(ir_err)?;
                                        let canon = canonicalize_module(
                                            &decoded,
                                            EGraphConfig {
                                                token_vocab_only: true,
                                                ..EGraphConfig::default()
                                            },
                                        )
                                        .map_err(|e| {
                                            OpError::new(
                                                e.to_string(),
                                                "e-graph optimization failed",
                                            )
                                        })?
                                        .module;
                                        cur_mu = Some(props[p_idx].clone());
                                        final_module = Some(canon);
                                        solved_cases = true;
                                        link_strategy = Some("flow_value".to_string());
                                        break;
                                    }
                                }
                            }
                        }
                    }
                }
                if !solved_cases {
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
            return Err(OpError::new(
                format!(
                    "synthesis failed to satisfy all constraints ({passed}/{} passed, formal_equiv={formal_equiv:?})",
                    cases.len()
                ),
                "Try `link_builtin: true`, add 1-2 boundary I/O examples, or increase `pop_size`/`max_iters`. Note: `vc-ir` synthesis currently targets scalar `i32` functions.",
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

    pub(crate) fn op_latent_refine(
        &self,
        args: &serde_json::Map<String, Value>,
    ) -> Result<OpOutcome, OpError> {
        let mut cases = parse_synth_cases(args)?;
        let num_params = cases[0].args.len();
        let decoder = self.load_decoder()?;
        let spec_encoder = self.load_encoder();

        let z_init: Vec<f32> = if let Some(arr) = args.get("init_z").and_then(Value::as_array) {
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
            for (i, v) in arr.iter().enumerate() {
                let f = v.as_f64().ok_or_else(|| {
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
            out
        } else if let Some(enc) = spec_encoder {
            let pairs: Vec<(&[i32], i32)> = cases
                .iter()
                .map(|c| (c.args.as_slice(), c.expect_i32))
                .collect();
            enc.encode_cases(num_params, &pairs)
                .unwrap_or_else(|_| vec![0.0f32; EMBEDDING_DIM])
        } else {
            vec![0.0f32; EMBEDDING_DIM]
        };

        let sigma = args
            .get("sigma")
            .and_then(Value::as_f64)
            .map_or(0.75f32, |s| (s as f32).clamp(0.05, 2.5));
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
        let solver = parse_solver(args.get("solver").and_then(Value::as_str))?;
        let decompile_lang = parse_opt_lang(args.get("decompile").and_then(Value::as_str))?;
        let ref_mod = match (
            args.get("reference_module").or_else(|| args.get("ref_ir")),
            args.get("ref_ir_path").and_then(Value::as_str),
        ) {
            (Some(v), _) => Some(parse_module_value(v)?),
            (None, Some(p)) => Some(parse_module_path(p)?),
            (None, None) => None,
        };

        let max_rounds = if ref_mod.is_some() { 5 } else { 1 };
        let mut cegis_rounds = 0usize;
        let mut total_evals = 0usize;
        let mut counterexamples = Vec::new();
        let mut seen_args: HashSet<Vec<i32>> = cases.iter().map(|c| c.args.clone()).collect();
        let mut cur_z = z_init.clone();
        let mut final_module: Option<Module> = None;
        let mut solved_cases = false;
        let mut formal_equiv: Option<bool> = None;
        let mut solver_used: Option<String> = None;

        for rnd in 1..=max_rounds {
            cegis_rounds = rnd;
            let round_init = if rnd == 1 {
                z_init.clone()
            } else if let Some(enc) = spec_encoder {
                let pairs: Vec<(&[i32], i32)> = cases
                    .iter()
                    .map(|c| (c.args.as_slice(), c.expect_i32))
                    .collect();
                let z_enc = enc
                    .encode_cases(num_params, &pairs)
                    .unwrap_or_else(|_| z_init.clone());
                if rnd % 2 == 1 {
                    z_enc
                } else {
                    cur_z
                        .iter()
                        .zip(z_enc.iter())
                        .map(|(&a, &b)| 0.5 * a + 0.5 * b)
                        .collect()
                }
            } else {
                cur_z.clone()
            };
            let round_sigma = if rnd == 1 {
                sigma
            } else {
                (sigma * 1.15).clamp(0.05, 2.5)
            };

            let search = cem_search(
                decoder,
                num_params,
                &cases,
                Some(&round_init),
                round_sigma,
                pop_size,
                max_iters,
                smc_particles,
                seed.wrapping_add((rnd as u64) * 31),
            )
            .map_err(|e| {
                OpError::new(format!("latent CEM search failed: {e:#}"), "Check inputs.")
            })?;

            total_evals += search.evaluations;
            cur_z = search.z;
            let decoded = decode_tokens(&search.tokens, num_params, "run").map_err(ir_err)?;
            let canon = canonicalize_module(&decoded, EGraphConfig::default())
                .map_or(decoded, |r| r.module);
            if search.solved {
                final_module = Some(canon);
                solved_cases = true;
            } else {
                let case_refs: Vec<(&[i32], i32)> = cases
                    .iter()
                    .map(|c| (c.args.as_slice(), c.expect_i32))
                    .collect();
                if let Some(flex) = synthesize_with_flexible_constants(
                    num_params,
                    std::slice::from_ref(&canon),
                    &case_refs,
                    "run",
                ) {
                    final_module = Some(flex);
                    solved_cases = true;
                } else {
                    final_module = Some(canon);
                    solved_cases = false;
                }
            }

            if !solved_cases {
                break;
            }
            let Some(ref spec_m) = ref_mod else {
                break;
            };
            let Some(ref cand_m) = final_module else {
                break;
            };
            let eq = check_equivalence_with_host(spec_m, cand_m, solver, None).map_err(|e| {
                OpError::new(
                    format!("formal proof check failed: {e:#}"),
                    "Ensure solver (`z3` / `bitwuzla`) is installed or pass `solver: \"fuzz\"`.",
                )
            })?;
            formal_equiv = Some(eq.equivalent);
            solver_used = Some(eq.solver);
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
                "latent refinement produced no candidate",
                "Check I/O cases or increase `pop_size`/`max_iters`.",
            )
        })?;
        let wasm = lower_module(&module).map_err(|e| {
            OpError::new(
                format!("Wasm lowering failed: {e:#}"),
                "Inspect synthesized Program IR.",
            )
        })?;
        let passed = verify_wasm_cases(&module, &wasm, &cases, 100_000, None)?;

        let z_init_norm = z_init
            .iter()
            .map(|&v| f64::from(v) * f64::from(v))
            .sum::<f64>()
            .sqrt();
        let z_delta_l2 = z_init
            .iter()
            .zip(cur_z.iter())
            .map(|(&a, &b)| {
                let d = f64::from(b) - f64::from(a);
                d * d
            })
            .sum::<f64>()
            .sqrt();

        let decompiled = match decompile_lang {
            Some(lang) => Some(decompile_module(&module, lang).map_err(|e| {
                OpError::new(
                    format!("decompile failed: {e}"),
                    "Synthesized IR outside decompiler subset.",
                )
            })?),
            None => None,
        };

        let all_ok = solved_cases && passed == cases.len() && formal_equiv.unwrap_or(true);
        let z_best: Vec<f64> = cur_z
            .iter()
            .map(|&v| (f64::from(v) * 1e6).round() / 1e6)
            .collect();
        let structured = json!({
            "ok": all_ok,
            "solved": solved_cases && passed == cases.len(),
            "z_init_norm": (z_init_norm * 1e6).round() / 1e6,
            "z_best": z_best,
            "z_delta_l2": (z_delta_l2 * 1e6).round() / 1e6,
            "cases_passed": passed,
            "cases_total": cases.len(),
            "evaluations": total_evals,
            "wasm_bytes": wasm.len(),
            "formal_equivalent": formal_equiv,
            "solver": solver_used,
            "cegis_rounds": cegis_rounds,
            "counterexamples": counterexamples,
            "decompiled": decompiled,
            "module": module,
        });

        let summary = format!(
            "latent-refine: ok={all_ok} cases={passed}/{} evals={total_evals} z_delta_l2={z_delta_l2:.4} wasm={}B{}",
            cases.len(),
            wasm.len(),
            formal_equiv
                .map(|eq| format!(" equiv={eq}"))
                .unwrap_or_default()
        );
        Ok(OpOutcome {
            summary,
            structured,
        })
    }
}
