//! Pure-Rust latent CEM + SMC program synthesis engine shared by `manifold` and `vectorc synth`.

use std::collections::HashSet;
use std::fs;
use std::path::Path;

use serde_json::{json, Value};
use vc_bridge::{
    typed_sig_id, SafetensorsLatentDecoder, SplitMix64, TypedIoCase, TypedScalar, EMBEDDING_DIM,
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
    canonicalize_module, repair_typed_candidate_constants, repair_typed_candidate_structural,
    synthesize_typed_flexible_constants, EGraphConfig, TypedRepairCase,
};
use vc_smt::eval::{eval_concrete_module, ConcreteVal};
use vc_smt::{check_equivalence_with_host, find_typed_counterexample};
use vc_verify::{sha256_hex, CompileLimits, CompiledModule, Limits, WasmPolicy, WasmScalar};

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

impl ManifoldEngine {
    pub(crate) fn op_synth(
        &self,
        args: &serde_json::Map<String, Value>,
    ) -> Result<OpOutcome, OpError> {
        if args.contains_key("typed_cases") {
            return self.op_synth_typed(args);
        }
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
            .clamp(0, 100) as usize;
        let smc_particles = args
            .get("smc_particles")
            .and_then(Value::as_u64)
            .unwrap_or(24)
            .clamp(0, 128) as usize;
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

    fn op_synth_typed(&self, args: &serde_json::Map<String, Value>) -> Result<OpOutcome, OpError> {
        let mut cases = parse_typed_synth_cases(args)?;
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
            .clamp(0, 100) as usize;
        let smc_particles = args
            .get("smc_particles")
            .and_then(Value::as_u64)
            .unwrap_or(24)
            .clamp(0, 128) as usize;
        let seed = args.get("seed").and_then(Value::as_u64).unwrap_or(0);
        let init_z_opt = parse_opt_init_z(args.get("init_z"))?;
        let base_sigma = args
            .get("sigma")
            .and_then(Value::as_f64)
            .map(|s| (s as f32).clamp(0.05, 2.5));
        let want_z_telemetry = init_z_opt.is_some() || base_sigma.is_some();
        let fuel = 100_000u64;
        let export_name = "run".to_string();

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
                    }
                })
                .collect();
            let round_z = if round == 1 {
                if let Some(ref iz) = init_z_opt {
                    iz.clone()
                } else if let Some(enc) = typed_enc {
                    enc.encode_typed_cases(
                        &sig,
                        sig_id,
                        &io_cases,
                        memory_pages.is_some(),
                        !locals.is_empty(),
                    )
                    .unwrap_or_else(|_| vec![0.0f32; EMBEDDING_DIM])
                } else {
                    vec![0.0f32; EMBEDDING_DIM]
                }
            } else if let Some(enc) = typed_enc {
                enc.encode_typed_cases(
                    &sig,
                    sig_id,
                    &io_cases,
                    memory_pages.is_some(),
                    !locals.is_empty(),
                )
                .unwrap_or_else(|_| cur_mu.clone())
            } else {
                cur_mu.clone()
            };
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

            if let Some(ref cand) = candidate_mod {
                total_evals += 1;
                let sc = score_typed_module(cand, &cases);
                best_score = sc;
                best_module = Some(cand.clone());
                if sc.0 >= 1.0 {
                    link_strategy = "candidate_ir".to_string();
                } else if let Some(repaired) =
                    repair_typed_candidate_structural(cand, &repair_cases)
                {
                    let r_cost = -(instr_tree_node_count(&repaired.func.body) as isize);
                    best_score = (1.0, 0.0, r_cost);
                    best_module = Some(repaired);
                    link_strategy = "typed_repair".to_string();
                }
            }

            if best_score.0 < 1.0 && memory_pages.is_none() {
                if let Some((m, evals)) = probe_typed_tier0_templates(&sig, &export_name, &cases) {
                    total_evals += evals;
                    best_score = (1.0, 0.0, -(m.func.body.len() as isize));
                    best_module = Some(m);
                    link_strategy = "typed_tier0".to_string();
                }
            }

            // Evaluate ALL SMC particles and pick the shortest / MDL passing program.
            if best_score.0 < 1.0 && smc_particles > 0 {
                if let Ok(cands) = typed_dec.decode_typed_module_candidates(
                    &round_z,
                    sig_id,
                    typed_cfg.clone(),
                    &export_name,
                    smc_particles,
                    seed.wrapping_add((round as u64 - 1).wrapping_mul(10_007)),
                ) {
                    for (_toks, mut mod_cand) in cands {
                        total_evals += 1;
                        let mut sc = score_typed_module(&mod_cand, &cases);
                        if sc.0 >= 1.0 && memory_pages.is_none() && locals.is_empty() {
                            if let Ok(rep) = canonicalize_module(&mod_cand, EGraphConfig::default())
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
                        if sc > best_score {
                            best_score = sc;
                            best_module = Some(mod_cand);
                        }
                    }
                }
            }

            if best_score.0 < 1.0 && max_iters > 0 {
                let pop_n = pop_size.max(8);
                let elite_k = (pop_n / 5).max(3).min(pop_n);
                let mut mu = round_z.clone();
                let mut sigma = vec![base_sigma.unwrap_or(0.85); EMBEDDING_DIM];
                let mut rng = SplitMix64::from_seed(
                    seed.wrapping_add((round as u64 - 1).wrapping_mul(31_337)),
                    0x71DE_CE15_2026_0001,
                );
                let mut seen: HashSet<Vec<usize>> = HashSet::new();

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
                    let chunk_res = std::thread::scope(|scope| {
                        let mut handles = Vec::with_capacity(threads);
                        for chunk in pop.chunks(chunk_size) {
                            let cfg_c = typed_cfg.clone();
                            let sig_c = sig.clone();
                            let cases_r = &cases;
                            handles.push(scope.spawn(move || {
                                let mut local = Vec::with_capacity(chunk.len());
                                for z in chunk {
                                    if let Ok((toks, m)) = typed_dec.decode_typed_module(
                                        z,
                                        sig_id,
                                        cfg_c.clone(),
                                        "run",
                                    ) {
                                        let mut sc = score_typed_module(&m, cases_r);
                                        sc.2 = -(instr_tree_node_count(&m.func.body) as isize);
                                        local.push((toks, m, sc));
                                    } else {
                                        local.push((
                                            Vec::new(),
                                            Module {
                                                program_ir_version: vc_ir::PROGRAM_IR_VERSION,
                                                export_name: "run".into(),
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
                    let mut idx = 0usize;
                    for batch in chunk_res {
                        for (toks, m, sc) in batch {
                            if !toks.is_empty() && seen.insert(toks) {
                                total_evals += 1;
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
                    if best_score.0 >= 1.0 {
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

            // Near-miss constant repair and flexible typed constant fallback (when CEM enabled)
            if best_score.0 >= 0.5 && best_score.0 < 1.0 {
                if let Some(ref bm) = best_module {
                    if let Some(repaired) = repair_typed_candidate_constants(bm, &repair_cases) {
                        best_score = (
                            1.0,
                            0.0,
                            -(instr_tree_node_count(&repaired.func.body) as isize),
                        );
                        best_module = Some(repaired);
                        link_strategy = "typed_repair".to_string();
                    }
                }
            }
            if best_score.0 < 1.0 && memory_pages.is_none() && locals.is_empty() && max_iters > 0 {
                if let Some(m) =
                    synthesize_typed_flexible_constants(&sig, &repair_cases, &export_name)
                {
                    best_module = Some(m);
                    link_strategy = "typed_const_opt".to_string();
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
            let passed = verify_typed_wasm_cases(&cand_mod, &wasm, &cases, fuel)?;

            final_module = Some(cand_mod.clone());
            final_wasm = wasm;
            final_passed = passed;
            final_strategy.clone_from(&link_strategy);

            let Some(ref spec_mod) = ref_mod else {
                break;
            };
            let eq =
                check_equivalence_with_host(spec_mod, &cand_mod, solver, None).map_err(|e| {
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
            return Err(OpError::new(
                format!(
                    "typed synthesis failed to satisfy all constraints ({passed}/{} passed, formal_equiv={formal_equiv:?})",
                    cases.len()
                ),
                "Add boundary `typed_cases` or increase `pop_size`/`max_iters`.",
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
                "module": module_val,
            }),
        })
    }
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

fn probe_typed_tier0_templates(
    sig: &FuncSig,
    export_name: &str,
    cases: &[TypedSynthCase],
) -> Option<(Module, usize)> {
    use vc_ir::Instr as I;
    use vc_ir::ValType as V;

    let res_t = sig.results.first().copied()?;
    let ops: &[I] = match (sig.params.as_slice(), res_t) {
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

    let mut evals = 0usize;
    let arity = sig.params.len();
    let orderings: &[&[u32]] = if arity == 1 {
        &[&[0]]
    } else if arity == 2 {
        &[&[0, 1], &[1, 0]]
    } else {
        return None;
    };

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
) -> Result<usize, OpError> {
    let policy = WasmPolicy {
        allow_imports: false,
        allow_memory: module.memory_pages.is_some(),
        allow_tables: false,
    };
    let compiled = CompiledModule::new_with_policy(wasm, policy, CompileLimits::default())
        .map_err(|e| OpError::new(format!("typed Wasm compile failed: {e:#}"), "Check IR."))?;
    let limits = Limits {
        fuel,
        max_wall_ms: None,
    };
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
