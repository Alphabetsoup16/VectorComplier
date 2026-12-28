//! Typed Wasm synthesis (`i32` / `i64` / `f32` / memory / control flow) + closed-loop latent feedback.

use std::collections::HashSet;
use std::fs;
use std::path::Path;
use std::time::Instant;

use serde_json::{json, Value};
use vc_bridge::{
    search_typed_root_lts, typed_sig_id, IntactJumpOperator, ProjectedLatent, PromptLatentBridge,
    RootLtsConfig, SplitMix64, TypedIoCase, TypedLatentDecoder, TypedScalar, TypedSpecEncoder,
    EMBEDDING_DIM,
};
use vc_ir::decompile::decompile_module;
use vc_ir::{
    apply_cas_patch, instr_tree_node_count, parse_token_shorthand, Func, FuncSig, ImportDecl,
    IrPatch, Module, TypedValConfig, ValType,
};
use vc_link::{synthesize_linked, SynthLinkedConfig};
use vc_lower_wasm::lower_module;
use vc_refine::const_opt::synthesize_with_flexible_constants;
use vc_refine::{
    canonicalize_module, repair_typed_candidate_structural, synthesize_typed_bottom_up,
    synthesize_typed_flexible_constants, EGraphConfig, TypedRepairCase,
};
use vc_smt::eval::{eval_concrete_module, ConcreteVal};
use vc_smt::{check_equivalence_with_host, find_typed_counterexample};
use vc_verify::{
    sha256_hex, CompileLimits, CompiledModule, HostRegistry, Limits, WasmPolicy, WasmScalar,
};

use super::super::common::{
    decode_hex_bytes, ir_err, load_link_context_cached, parse_module_path, parse_module_value,
    parse_opt_lang, parse_solver, write_verification_receipt,
};
use super::super::{ManifoldEngine, OpError, OpOutcome};
use super::latent::{encode_candidate_behavior, extract_hidden_states_sequence};
use super::{
    budget_exhausted_now, build_meter_json, concrete_to_typed_scalar, parse_budget_ms,
    parse_opt_init_z, parse_val_type_str, parse_val_types_opt, resolve_effort_params,
    typed_to_concrete, typed_to_wasm, validate_no_contradictory_typed_cases, LatentFeedbackTensors,
    TypedSynthCase,
};

type NlSampleSource<'a> = (&'a [f32], &'a [&'a [f32]], u64, bool);

#[allow(clippy::too_many_arguments)]
fn eval_direct_candidate_batch(
    cands: Vec<vc_bridge::DirectDecodedCandidate>,
    strat_name: &'static str,
    parsed_helpers: &[Func],
    parsed_imports: &[ImportDecl],
    memory_pages: Option<u32>,
    locals: &[ValType],
    cases: &[TypedSynthCase],
    host_reg: Option<&HostRegistry>,
    total_evals: &mut usize,
    best_score: &mut (f64, f64, isize),
    best_module: &mut Option<Module>,
    link_strategy: &mut String,
    phase_stop: &mut &'static str,
    near_misses: &mut Vec<((f64, f64, isize), Module)>,
) {
    let is_compositional = !parsed_helpers.is_empty() || !parsed_imports.is_empty();
    let mut seen_toks: HashSet<Vec<usize>> = HashSet::new();
    for (toks, mut cand_m, _lp) in cands {
        if !seen_toks.insert(toks) {
            continue;
        }
        attach_comp(&mut cand_m, parsed_helpers, parsed_imports);
        *total_evals += 1;
        let mut sc = score_typed_module_ctx(&cand_m, cases, host_reg);
        if sc.0 >= 1.0 && memory_pages.is_none() && locals.is_empty() && !is_compositional {
            if let Ok(rep) = canonicalize_module(&cand_m, EGraphConfig::default()) {
                if score_typed_module_ctx(&rep.module, cases, host_reg).0 >= 1.0
                    && instr_tree_node_count(&rep.module.func.body)
                        < instr_tree_node_count(&cand_m.func.body)
                {
                    cand_m = rep.module;
                }
            }
        }
        sc.2 = -(instr_tree_node_count(&cand_m.func.body) as isize);
        if sc.0 >= 1.0 {
            if sc > *best_score {
                *best_score = sc;
                *best_module = Some(cand_m);
                *link_strategy = strat_name.to_string();
                *phase_stop = strat_name;
            }
        } else {
            if sc.0 >= 0.5
                && !near_misses
                    .iter()
                    .any(|(_, ex)| ex.func.body == cand_m.func.body)
            {
                near_misses.push((sc, cand_m.clone()));
                near_misses.sort_by(|a, b| {
                    b.0 .0
                        .total_cmp(&a.0 .0)
                        .then_with(|| b.0 .1.total_cmp(&a.0 .1))
                        .then_with(|| b.0 .2.cmp(&a.0 .2))
                });
                if near_misses.len() > 12 {
                    near_misses.truncate(12);
                }
            }
            if sc > *best_score {
                *best_score = sc;
                *best_module = Some(cand_m);
            }
        }
    }
}

impl ManifoldEngine {
    #[allow(clippy::too_many_lines)]
    pub(super) fn op_synth_typed(
        &self,
        args: &serde_json::Map<String, Value>,
        raw_hidden_states: Option<&[Vec<f32>]>,
    ) -> Result<(OpOutcome, LatentFeedbackTensors), OpError> {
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
        let parsed_helpers: Vec<Func> = match args.get("helpers") {
            Some(v) => serde_json::from_value(v.clone()).map_err(|e| {
                OpError::new(
                    format!("invalid `helpers` array: {e}"),
                    "Pass `helpers` as an array of `{sig: {params, results}, locals, body}` Func objects.",
                )
            })?,
            None => Vec::new(),
        };
        let parsed_imports: Vec<ImportDecl> = match args.get("imports") {
            Some(v) => serde_json::from_value(v.clone()).map_err(|e| {
                OpError::new(
                    format!("invalid `imports` array: {e}"),
                    "Pass `imports` as an array of `{module, name, sig}` objects.",
                )
            })?,
            None => Vec::new(),
        };
        let is_compositional = !parsed_helpers.is_empty() || !parsed_imports.is_empty();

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
        let candidate_mod = match (
            args.get("candidate_ir"),
            args.get("candidate_tokens").and_then(Value::as_str),
        ) {
            (Some(v), _) => Some(parse_module_value(v)?),
            (None, Some(toks)) => {
                let m = parse_token_shorthand(toks, param_types.len()).map_err(|e| {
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

        let link_ctx = if link_builtin || link_table.is_some() || !parsed_imports.is_empty() {
            Some(
                load_link_context_cached(
                    link_table.map(Path::new),
                    link_builtin || !parsed_imports.is_empty(),
                    self.load_typed_encoder(),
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
        let host_reg = link_ctx.as_ref().map(|(_, r)| r);

        let direct_prior = match extract_hidden_states_sequence(args, raw_hidden_states)? {
            Some(seq_vecs) => self
                .resolve_direct_decoder_for_seq(args, &seq_vecs)?
                .map(|dec| (dec, seq_vecs)),
            None => None,
        };
        let nl_prior = if direct_prior.is_none() {
            self.resolve_latent_prior_with_raw(args, raw_hidden_states)?
        } else {
            None
        };
        let z_prior = nl_prior
            .as_ref()
            .map(|(nlp, _)| nlp.z_whole.clone())
            .unwrap_or_default();
        let typed_dec = self.load_typed_decoder_for(is_compositional)?;
        let typed_enc = self.load_typed_encoder();
        let sig_id = typed_sig_id(&sig, memory_pages.is_some(), !locals.is_empty());

        let typed_cfg = TypedValConfig {
            params: param_types.clone(),
            result: result_type,
            locals: locals.clone(),
            memory_pages,
            imports: parsed_imports.clone(),
            helpers: parsed_helpers.iter().map(|h| h.sig.clone()).collect(),
            max_tokens: typed_dec.config().max_seq_len,
            max_control_depth: 2,
            allow_arena: false,
            i32_lits: vec![],
            i64_lits: vec![],
        };

        let mut total_evals = 0usize;
        let mut z_init = vec![0.0f32; EMBEDDING_DIM];
        let mut cur_mu = vec![0.0f32; EMBEDDING_DIM];
        let max_cegis_rounds = if ref_mod.is_some() { 4usize } else { 1usize };
        let mut cegis_rounds_run = 0usize;
        let mut counterexamples_json: Vec<Value> = Vec::new();
        let mut z_spec = Vec::new();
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
                Some(e) => {
                    z_spec.clone_from(&e.z_whole);
                    (e.z_whole, e.parts)
                }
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

            if best_score.0 < 1.0
                && memory_pages.is_none()
                && locals.is_empty()
                && !is_compositional
            {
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
                                Some(typed_dec),
                                typed_enc,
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

            if best_score.0 < 1.0 && round == 1 {
                if let Some((ref direct_handle, ref seq_vecs)) = direct_prior {
                    let direct_dec = direct_handle.as_decoder();
                    let mut direct_cfg = typed_cfg.clone();
                    direct_cfg.max_tokens = direct_dec.config().max_seq_len;

                    if let Ok((cands, _)) = direct_dec.decode_candidates(
                        seq_vecs,
                        Some(sig_id),
                        direct_cfg.clone(),
                        &export_name,
                        16,
                        seed,
                    ) {
                        eval_direct_candidate_batch(
                            cands,
                            "direct_latent_zero_shot",
                            &parsed_helpers,
                            &parsed_imports,
                            memory_pages,
                            &locals,
                            &cases,
                            host_reg,
                            &mut total_evals,
                            &mut best_score,
                            &mut best_module,
                            &mut link_strategy,
                            &mut phase_stop,
                            &mut near_misses,
                        );
                    }

                    // Turn-2 in-latent execution feedback directly through cross-attention soft tokens.
                    let turn2_seq = if best_score.0 < 1.0 && !z_spec.is_empty() {
                        if let (Some(fb_proj), Some(enc), Some(ref best_mod)) =
                            (self.load_direct_feedback_proj(), typed_enc, &best_module)
                        {
                            if seq_vecs.first().is_some_and(|v| v.len() == fb_proj.d_out()) {
                                encode_candidate_behavior(
                                    best_mod,
                                    &cases,
                                    enc,
                                    &sig,
                                    sig_id,
                                    memory_pages.is_some(),
                                    !locals.is_empty(),
                                )
                                .and_then(|z_obs| {
                                    fb_proj.project(&z_obs, &z_spec, best_score.0 as f32).ok()
                                })
                                .map(|fb_tokens| {
                                    let keep = direct_dec
                                        .config()
                                        .max_enc_len
                                        .saturating_sub(fb_tokens.len());
                                    let start = seq_vecs.len().saturating_sub(keep);
                                    let mut seq_t2 = Vec::with_capacity(
                                        (seq_vecs.len() - start) + fb_tokens.len(),
                                    );
                                    seq_t2.extend_from_slice(&seq_vecs[start..]);
                                    seq_t2.extend(fb_tokens);
                                    seq_t2
                                })
                            } else {
                                None
                            }
                        } else {
                            None
                        }
                    } else {
                        None
                    };
                    if let Some(ref seq_turn2) = turn2_seq {
                        if let Ok((cands_t2, _)) = direct_dec.decode_candidates(
                            seq_turn2,
                            Some(sig_id),
                            direct_cfg,
                            &export_name,
                            16,
                            seed.wrapping_add(17),
                        ) {
                            eval_direct_candidate_batch(
                                cands_t2,
                                "direct_latent_feedback",
                                &parsed_helpers,
                                &parsed_imports,
                                memory_pages,
                                &locals,
                                &cases,
                                host_reg,
                                &mut total_evals,
                                &mut best_score,
                                &mut best_module,
                                &mut link_strategy,
                                &mut phase_stop,
                                &mut near_misses,
                            );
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
                    if memory_pages.is_none() && !is_compositional {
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
                        attach_comp(&mut nl_greedy, &parsed_helpers, &parsed_imports);
                        total_evals += 1;
                        let mut sc = score_typed_module_ctx(&nl_greedy, &cases, host_reg);
                        if sc.0 >= 1.0
                            && memory_pages.is_none()
                            && locals.is_empty()
                            && !is_compositional
                        {
                            if let Ok(rep) =
                                canonicalize_module(&nl_greedy, EGraphConfig::default())
                            {
                                if score_typed_module_ctx(&rep.module, &cases, host_reg).0 >= 1.0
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
                                attach_comp(&mut fb_mod, &parsed_helpers, &parsed_imports);
                                total_evals += 1;
                                let mut sc = score_typed_module_ctx(&fb_mod, &cases, host_reg);
                                if sc.0 >= 1.0
                                    && memory_pages.is_none()
                                    && locals.is_empty()
                                    && !is_compositional
                                {
                                    if let Ok(rep) =
                                        canonicalize_module(&fb_mod, EGraphConfig::default())
                                    {
                                        if score_typed_module_ctx(&rep.module, &cases, host_reg).0
                                            >= 1.0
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
                                    attach_comp(&mut mod_cand, &parsed_helpers, &parsed_imports);
                                    total_evals += 1;
                                    let mut sc =
                                        score_typed_module_ctx(&mod_cand, &cases, host_reg);
                                    if sc.0 >= 1.0
                                        && memory_pages.is_none()
                                        && locals.is_empty()
                                        && !is_compositional
                                    {
                                        if let Ok(rep) =
                                            canonicalize_module(&mod_cand, EGraphConfig::default())
                                        {
                                            if score_typed_module_ctx(&rep.module, &cases, host_reg)
                                                .0
                                                >= 1.0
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
                    if best_score.0 < 1.0 && memory_pages.is_none() && !is_compositional {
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
                                attach_comp(&mut mod_cand, &parsed_helpers, &parsed_imports);
                                total_evals += 1;
                                let mut sc = score_typed_module_ctx(&mod_cand, &cases, host_reg);
                                if sc.0 >= 1.0
                                    && memory_pages.is_none()
                                    && locals.is_empty()
                                    && !is_compositional
                                {
                                    if let Ok(rep) =
                                        canonicalize_module(&mod_cand, EGraphConfig::default())
                                    {
                                        let canon_sc =
                                            score_typed_module_ctx(&rep.module, &cases, host_reg);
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
                                !locals.is_empty(),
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
                        |m| {
                            let mut cloned = m.clone();
                            attach_comp(&mut cloned, &parsed_helpers, &parsed_imports);
                            score_typed_module_ctx(&cloned, &cases, host_reg)
                        },
                    ) {
                        total_evals += lts_res.evaluations;
                        for (sc, mut nm) in lts_res.near_misses {
                            attach_comp(&mut nm, &parsed_helpers, &parsed_imports);
                            record_near_miss(&mut near_misses, sc, &nm);
                        }
                        if lts_res.solved {
                            if let Some(mut m) = lts_res.module {
                                attach_comp(&mut m, &parsed_helpers, &parsed_imports);
                                if memory_pages.is_none() && locals.is_empty() && !is_compositional
                                {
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
                            let helpers_r = &parsed_helpers;
                            let imports_r = &parsed_imports;
                            let hreg_r = host_reg;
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
                                        attach_comp(&mut m, helpers_r, imports_r);
                                        let mut sc = score_typed_module_ctx(&m, cases_r, hreg_r);
                                        if sc.0 >= 1.0
                                            && memory_pages.is_none()
                                            && no_locals
                                            && helpers_r.is_empty()
                                            && imports_r.is_empty()
                                        {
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
                            Self::select_consensus_typed_winner(
                                pool,
                                &sig,
                                memory_pages.is_some(),
                                !locals.is_empty(),
                            )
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
                if best_score.0 < 1.0
                    && memory_pages.is_none()
                    && locals.is_empty()
                    && !is_compositional
                {
                    if let Some(m) =
                        synthesize_typed_flexible_constants(&sig, &repair_cases, &export_name)
                    {
                        best_score = (1.0, 0.0, -(instr_tree_node_count(&m.func.body) as isize));
                        best_module = Some(m);
                        link_strategy = "typed_const_opt".to_string();
                        phase_stop = "typed_const_opt";
                    }
                }
                if best_score.0 < 1.0 && locals.is_empty() && !is_compositional {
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
                && !is_compositional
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
            formal_equiv = eq.formal_equivalence();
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
                        expect_mem: None,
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
        let z_obs = typed_enc
            .and_then(|tenc| {
                encode_candidate_behavior(
                    &module,
                    &cases,
                    tenc,
                    &sig,
                    sig_id,
                    memory_pages.is_some(),
                    !locals.is_empty(),
                )
            })
            .unwrap_or_default();
        let feedback = LatentFeedbackTensors {
            z_prior,
            z_spec,
            z_obs,
        };
        Ok((
            OpOutcome {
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
            },
            feedback,
        ))
    }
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
            ManifoldEngine::select_consensus_typed_winner(passing, sig, !no_memory, !no_locals).map(
                |win| {
                    let sc = (1.0, 0.0, -(instr_tree_node_count(&win.func.body) as isize));
                    (win, sc)
                },
            )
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
        let expect_mem = match item.get("expect_memory_hex").and_then(Value::as_str) {
            Some(mh) => Some(decode_hex_bytes(mh)?),
            None => None,
        };
        out.push(TypedSynthCase {
            args: s_args,
            expect,
            init_mem,
            expect_mem,
        });
    }
    Ok(out)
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
                let eq = if a == 0.0 && b == 0.0 {
                    a.to_bits() == b.to_bits()
                } else {
                    diff <= 1e-5
                };
                Some((eq, (1.0 + diff).ln()))
            }
        }
        _ => None,
    }
}

fn attach_comp(m: &mut Module, helpers: &[Func], imports: &[ImportDecl]) {
    if !helpers.is_empty() {
        m.helpers = helpers.to_vec();
    }
    if !imports.is_empty() {
        m.imports = imports.to_vec();
    }
}

fn score_typed_module_ctx(
    module: &Module,
    cases: &[TypedSynthCase],
    host_reg: Option<&HostRegistry>,
) -> (f64, f64, isize) {
    if module.imports.is_empty() {
        return score_typed_module(module, cases);
    }
    let Ok(wasm) = lower_module(module) else {
        return (0.0, -1e9, -(module.func.body.len() as isize));
    };
    let Ok(passed) = verify_typed_wasm_cases(module, &wasm, cases, 50_000, host_reg) else {
        return (0.0, -1e9, -(module.func.body.len() as isize));
    };
    let n = cases.len().max(1) as f64;
    let rate = passed as f64 / n;
    let err = if passed == cases.len() {
        0.0
    } else {
        -10.0 * (1.0 - rate)
    };
    (rate, err, -(module.func.body.len() as isize))
}

fn score_typed_module(module: &Module, cases: &[TypedSynthCase]) -> (f64, f64, isize) {
    let mut passed = 0usize;
    let mut err = 0.0f64;
    for c in cases {
        let cargs: Vec<ConcreteVal> = c.args.iter().copied().map(typed_to_concrete).collect();
        let want = typed_to_concrete(c.expect);
        let Some((got, out_mem)) = eval_concrete_module(module, &cargs, &c.init_mem) else {
            return (0.0, -1e9, -(module.func.body.len() as isize));
        };
        let Some((matched, e)) = concrete_match_error(got, want) else {
            return (0.0, -1e9, -(module.func.body.len() as isize));
        };
        let mem_ok = match c.expect_mem {
            Some(ref exp_mem) => {
                out_mem.len() >= exp_mem.len() && &out_mem[..exp_mem.len()] == exp_mem.as_slice()
            }
            None => true,
        };
        if matched && mem_ok {
            passed += 1;
        }
        err += e + if mem_ok { 0.0 } else { 10.0 };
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
            let wargs: Vec<WasmScalar> = c.args.iter().copied().map(typed_to_wasm).collect();
            if let Ok(got) = sess.invoke_scalar_return(&wargs, limits) {
                let ok = match (got, c.expect) {
                    (WasmScalar::I32(a), TypedScalar::I32(b)) => a == b,
                    (WasmScalar::I64(a), TypedScalar::I64(b)) => a == b,
                    (WasmScalar::F32(a), TypedScalar::F32(b)) => {
                        concrete_match_error(ConcreteVal::F32(a), ConcreteVal::F32(b))
                            .is_some_and(|(matched, _)| matched)
                    }
                    _ => false,
                };
                if ok {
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
            let read_len = c.expect_mem.as_ref().map_or(c.init_mem.len(), Vec::len);
            compiled
                .invoke_scalar_with_memory_readback(
                    &module.export_name,
                    &wargs,
                    &c.init_mem,
                    read_len,
                    limits,
                    None,
                )
                .map(|(v, _, out_mem)| (v, Some(out_mem)))
        } else {
            compiled
                .invoke_scalar_return(&module.export_name, &wargs, limits)
                .map(|v| (v, None))
        };
        if let Ok((got, out_mem_opt)) = res {
            let ok = match (got, c.expect) {
                (WasmScalar::I32(a), TypedScalar::I32(b)) => a == b,
                (WasmScalar::I64(a), TypedScalar::I64(b)) => a == b,
                (WasmScalar::F32(a), TypedScalar::F32(b)) => {
                    concrete_match_error(ConcreteVal::F32(a), ConcreteVal::F32(b))
                        .is_some_and(|(matched, _)| matched)
                }
                _ => false,
            };
            let mem_ok = match (&c.expect_mem, out_mem_opt) {
                (Some(exp), Some(got_mem)) => {
                    got_mem.len() >= exp.len() && &got_mem[..exp.len()] == exp.as_slice()
                }
                (Some(_), None) => false,
                (None, _) => true,
            };
            if ok && mem_ok {
                passed += 1;
            }
        }
    }
    Ok(passed)
}
