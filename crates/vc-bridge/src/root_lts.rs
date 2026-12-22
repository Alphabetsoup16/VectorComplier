//! Rerooting Levin Tree Search ($\sqrt{\mathrm{LTS}}$, `arXiv:2612.27053`) for typed Wasm decoding.
//!
//! Combines `TypedLatentDecoder` token priors and `TypedStackMaskState` legal-action masking with:
//! - Time-shared virtual LTS instances rooted at visited intermediate nodes (`Eq. 5`),
//! - Robustness weight normalization `w_t = v_t / v_{\le t}` (`Eq. 6`) preserving worst-case LTS bounds,
//! - Pareto subroot pruning (`Appendix B, Lemmas 16 & 18`) for $O(1)$ amortized cost evaluation,
//! - Soft duplicate dampening (`gamma^m`) over abstract Wasm stack/control states (`Section 5.4`),
//! - A learnable sparse context rerooter trained with the exact convex surrogate loss (`Eq. 9 & 11`).

#![allow(clippy::cast_lossless)]

use std::cmp::Ordering;
use std::collections::{BinaryHeap, HashMap};
use std::fs;
use std::path::Path;

use anyhow::{ensure, Context, Result};
use serde_json::{json, Value};
use vc_ir::typed_mask::TypedStackMaskState;
use vc_ir::{Module, TypedValConfig, ValType};

use crate::transformer::{transformer_step_logits_with_norms_into, FlatKvCache, StepScratch};
use crate::typed_decoder::{
    map_local_by_canon, typed_token_id_by_name, TypedLatentDecoder, TYPED_BOS_ID, TYPED_VOCAB_SIZE,
};

pub const CONTEXT_DIM: usize = 512;
/// Symmetric parameter clamp $\ln(10^4)$ from `arXiv:2612.27053` Section 4.
pub const BETA_MAX: f64 = 9.210_340_371_976_184;

/// Configuration for $\sqrt{\mathrm{LTS}}$ tree search over `TypedLatentDecoder`.
#[derive(Clone, Debug)]
pub struct RootLtsConfig {
    pub expansion_budget: usize,
    pub top_k_actions: usize,
    pub visit_slack: f64,
    pub soft_prune_gamma: f64,
    pub max_depth: usize,
}

impl Default for RootLtsConfig {
    fn default() -> Self {
        Self {
            expansion_budget: 96,
            top_k_actions: 6,
            visit_slack: 1.0,
            soft_prune_gamma: 0.25,
            max_depth: 48,
        }
    }
}

/// Sparse context features and policy step probability along a solution trajectory.
#[derive(Clone, Debug, PartialEq)]
pub struct RootLtsStepRecord {
    pub contexts: [usize; 5],
    pub depth: usize,
    pub log_action_prob: f64,
}

/// Search trace captured for convex surrogate rerooter training (`Section 4 & Appendix C`).
#[derive(Clone, Debug, PartialEq)]
pub struct RootLtsTrace {
    pub solution_path: Vec<RootLtsStepRecord>,
    pub all_visited: Vec<([usize; 5], usize)>,
    pub expansions: usize,
    pub branching_factor: f64,
}

/// Outcome returned by [`search_typed_root_lts`] / [`search_typed_root_lts_with_trace`].
#[derive(Clone, Debug)]
pub struct RootLtsResult {
    pub solved: bool,
    pub tokens: Vec<usize>,
    pub module: Option<Module>,
    pub best_score: (f64, f64, isize),
    pub evaluations: usize,
    pub expansions: usize,
    pub near_misses: Vec<((f64, f64, isize), Module)>,
    pub trace: Option<RootLtsTrace>,
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub(crate) struct Subroot {
    pub(crate) depth: usize,
    pub(crate) log_pi_over_w: f64,
}

/// Evaluate exact $\sqrt{\mathrm{LTS}}$ log-cost and prune dominated subroots per `Appendix B Lemma 18`.
pub(crate) fn eval_and_filter_subroots(
    subroots: &[Subroot],
    depth: usize,
    log_pi: f64,
) -> (f64, Vec<Subroot>) {
    let mut best_log_cost = f64::INFINITY;
    let mut filtered = Vec::with_capacity(subroots.len());
    // Subroots arrive ordered by increasing subroot depth, hence strictly decreasing `(log_pi_k - log_w_k)` (Lemma 16).
    for &sr in subroots {
        let step_diff = depth.saturating_sub(sr.depth).max(1) as f64;
        let cost = step_diff.ln() + sr.log_pi_over_w - log_pi;
        if cost < best_log_cost {
            best_log_cost = cost;
            filtered.push(sr);
        }
    }
    (best_log_cost, filtered)
}

/// Update parent subroots with a newly opened subroot per `Appendix B Lemma 16`.
pub(crate) fn insert_subroot_lemma16(
    subroots: &[Subroot],
    depth: usize,
    log_pi: f64,
    log_w: f64,
) -> Vec<Subroot> {
    let new_ratio = log_pi - log_w;
    let mut out = Vec::with_capacity(subroots.len() + 1);
    for &sr in subroots {
        if sr.log_pi_over_w < new_ratio {
            out.push(sr);
        }
    }
    out.push(Subroot {
        depth,
        log_pi_over_w: new_ratio,
    });
    out
}

/// Compute robust weights `w_t = v_t / sum_{j <= t} v_j` (`Eq. 6`).
pub fn apply_robust_normalization(raw_vs: &[f64]) -> Vec<f64> {
    let mut out = Vec::with_capacity(raw_vs.len());
    let mut v_sum = 0.0f64;
    for (idx, &v) in raw_vs.iter().enumerate() {
        let eff = if idx == 0 { 1.0 } else { v.clamp(0.0, 1.0) };
        v_sum += eff;
        out.push((eff / v_sum.max(1e-300)).clamp(0.0, 1.0));
    }
    out
}

#[inline]
fn stable_log_sigmoid(x: f64) -> f64 {
    if x >= 0.0 {
        -(1.0 + (-x).exp()).ln()
    } else {
        x - (1.0 + x.exp()).ln()
    }
}

#[inline]
fn stable_sigmoid(x: f64) -> f64 {
    let c = x.clamp(-30.0, 30.0);
    1.0 / (1.0 + (-c).exp())
}

#[inline]
fn lse_alpha(xs: &[f64], alpha: f64) -> (f64, Vec<f64>) {
    if xs.is_empty() {
        return (0.0, Vec::new());
    }
    let mut max_ax = f64::NEG_INFINITY;
    for &x in xs {
        let ax = alpha * x;
        if ax > max_ax {
            max_ax = ax;
        }
    }
    let mut exps = Vec::with_capacity(xs.len());
    let mut sum_e = 0.0f64;
    for &x in xs {
        let e = (alpha * x - max_ax).exp();
        exps.push(e);
        sum_e += e;
    }
    let inv = 1.0 / sum_e.max(1e-300);
    for w in &mut exps {
        *w *= inv;
    }
    let lse = (max_ax + sum_e.max(1e-300).ln()) / alpha;
    (lse, exps)
}

/// Sparse linear-in-logit rerooter trained via $\sqrt{\mathrm{LTS}}$ convex surrogate loss (`Section 4`).
#[derive(Clone, Debug, PartialEq)]
pub struct RootLtsRerooter {
    pub beta: Vec<f64>,
    pub beta_depth: f64,
    pub budget_bias: f64,
}

impl Default for RootLtsRerooter {
    fn default() -> Self {
        Self::wasm_structural_prior()
    }
}

impl RootLtsRerooter {
    /// Zero-bias baseline where all non-root rerooting logits equal `-ln B - beta_depth * ln d`.
    #[must_use]
    pub fn uniform_prior() -> Self {
        Self {
            beta: vec![0.0; CONTEXT_DIM],
            beta_depth: 2.0,
            budget_bias: 512.0,
        }
    }

    /// Plain Levin Tree Search baseline (`v_t = 0` for every `t > 1`, so root `n_1` is the only LTS instance).
    #[must_use]
    pub fn plain_lts() -> Self {
        let mut r = Self::uniform_prior();
        r.beta.fill(-BETA_MAX * 0.25);
        r.budget_bias = 1.0e12;
        r
    }

    /// Conservative structural prior encouraging rerooting only at genuine multi-step Wasm subtask boundaries.
    #[must_use]
    pub fn wasm_structural_prior() -> Self {
        let mut beta = vec![0.0; CONTEXT_DIM];
        let boundary_tokens = [
            "end",
            "loop_void",
            "local_set_0",
            "local_set_1",
            "local_set_2",
            "local_set_3",
            "select",
            "i64_extend_i32_s",
            "i32_wrap_i64",
            "f32_convert_i32_s",
        ];
        for name in boundary_tokens {
            if let Some(id) = typed_token_id_by_name(name) {
                beta[id] = 0.8;
            }
        }
        // State slots in 341..421 with stack_len == 1 and top_matches_result == true
        for control_depth in 0..=3usize {
            let slot3 = 341 + ((8 + control_depth * 2 + 1) % 80);
            beta[slot3] = 0.5;
        }
        Self {
            beta,
            beta_depth: 2.0,
            budget_bias: 512.0,
        }
    }

    /// Extract 5 disjoint active sparse context indices in `0..CONTEXT_DIM` for a search node.
    #[must_use]
    #[allow(clippy::too_many_arguments)]
    pub fn extract_contexts(
        sig_id: usize,
        prev_tok: usize,
        last_tok: usize,
        stack_len: usize,
        control_depth: usize,
        top_matches_result: bool,
        entropy_bin: usize,
        margin_bin: usize,
    ) -> [usize; 5] {
        let lt = last_tok.min(TYPED_VOCAB_SIZE - 1);
        let pt = prev_tok.min(TYPED_VOCAB_SIZE - 1);
        let c0 = lt;
        let c1 = 85 + ((sig_id.wrapping_mul(97) ^ lt) % 128);
        let c2 = 213 + ((pt.wrapping_mul(131) ^ lt.wrapping_mul(17)) % 128);
        let c3 = 341
            + ((stack_len.min(7) * 8 + control_depth.min(3) * 2 + usize::from(top_matches_result))
                % 80);
        let c4 = 421
            + (((sig_id % 16) * 32
                + entropy_bin.min(3) * 8
                + margin_bin.min(3) * 2
                + usize::from(top_matches_result))
                % 91);
        [c0, c1, c2, c3, c4]
    }

    #[must_use]
    pub fn raw_log_u(&self, contexts: &[usize], depth: usize) -> f64 {
        let ctx_sum: f64 = contexts.iter().filter_map(|&c| self.beta.get(c)).sum();
        ctx_sum - self.budget_bias.max(1.0).ln() - self.beta_depth * (depth.max(1) as f64).ln()
    }

    /// Predict unnormalized rerooting weight `v_t` in `[0, 1]` (`Eq. 8`).
    #[must_use]
    pub fn raw_weight(&self, contexts: &[usize], depth: usize) -> f64 {
        if self.budget_bias >= 1.0e11 {
            return 0.0;
        }
        stable_sigmoid(self.raw_log_u(contexts, depth))
    }

    /// Evaluate the normalized $\sqrt{\mathrm{LTS}}$ convex surrogate loss (`Eq. 9 & 11`) over `traces`.
    #[must_use]
    pub fn surrogate_loss(&self, traces: &[RootLtsTrace]) -> f64 {
        if traces.is_empty() {
            return 0.0;
        }
        let e_bar = (traces.iter().map(|t| t.expansions.max(1)).sum::<usize>() as f64)
            / (traces.len() as f64);
        let mut total = 0.0f64;
        for tr in traces {
            let mut log_us_visited = Vec::with_capacity(tr.all_visited.len() + 1);
            log_us_visited.push(0.0); // u_1 = 1 (root)
            for &(ref ctxs, d) in &tr.all_visited {
                if d > 0 {
                    log_us_visited.push(self.raw_log_u(ctxs, d));
                }
            }
            let (ln_u_cap, _) = lse_alpha(&log_us_visited, 1.0);

            let mut xs = Vec::with_capacity(tr.solution_path.len());
            for step in &tr.solution_path {
                let log_v = if step.depth == 0 {
                    0.0
                } else {
                    stable_log_sigmoid(self.raw_log_u(&step.contexts, step.depth))
                };
                xs.push(-log_v - step.log_action_prob);
            }
            let alpha = 1.0 / tr.branching_factor.max(2.0).ln();
            let (lse_sol, _) = lse_alpha(&xs, alpha);
            let w_trace = (tr.expansions.max(1) as f64) / e_bar.max(1.0);
            total += w_trace * (ln_u_cap + lse_sol);
        }
        total / (traces.len() as f64)
    }

    /// Optimize `beta` and `beta_depth` with full-batch gradient descent (`Appendix C`).
    pub fn fit_convex_surrogate(
        &mut self,
        traces: &[RootLtsTrace],
        lr: f64,
        steps: usize,
        l2_reg: f64,
    ) -> f64 {
        if traces.is_empty() || steps == 0 {
            return self.surrogate_loss(traces);
        }
        let e_bar = (traces.iter().map(|t| t.expansions.max(1)).sum::<usize>() as f64)
            / (traces.len() as f64);
        let n_tr = traces.len() as f64;
        let mut grad_beta = vec![0.0f64; self.beta.len()];

        for _ in 0..steps {
            grad_beta.fill(0.0);
            let mut grad_depth = 0.0f64;

            for tr in traces {
                let w_trace = ((tr.expansions.max(1) as f64) / e_bar.max(1.0)) / n_tr;

                // 1. U = 1 + sum_{t>1 in visited} u_t (Eq. 9 & Appendix C)
                let mut log_us = Vec::with_capacity(tr.all_visited.len() + 1);
                let mut visited_nonroot = Vec::with_capacity(tr.all_visited.len());
                log_us.push(0.0);
                for &(ctxs, d) in &tr.all_visited {
                    if d > 0 {
                        log_us.push(self.raw_log_u(&ctxs, d));
                        visited_nonroot.push((ctxs, d));
                    }
                }
                let (_, p_u) = lse_alpha(&log_us, 1.0);
                for ((ctxs, d), &pu) in visited_nonroot.iter().zip(p_u[1..].iter()) {
                    let g = w_trace * pu;
                    for &c in ctxs {
                        if let Some(slot) = grad_beta.get_mut(c) {
                            *slot += g;
                        }
                    }
                    grad_depth -= g * (*d as f64).ln();
                }

                // 2. Solution path LSE_alpha (Appendix C Eq. 19 & 20)
                let mut xs = Vec::with_capacity(tr.solution_path.len());
                let mut one_minus_vs = Vec::with_capacity(tr.solution_path.len());
                for step in &tr.solution_path {
                    let (log_v, omv) = if step.depth == 0 {
                        (0.0, 0.0)
                    } else {
                        let lu = self.raw_log_u(&step.contexts, step.depth);
                        let v = stable_sigmoid(lu);
                        (stable_log_sigmoid(lu), 1.0 - v)
                    };
                    xs.push(-log_v - step.log_action_prob);
                    one_minus_vs.push(omv);
                }
                let alpha = 1.0 / tr.branching_factor.max(2.0).ln();
                let (_, ys) = lse_alpha(&xs, alpha);
                for ((step, &y_t), &omv) in tr
                    .solution_path
                    .iter()
                    .zip(ys.iter())
                    .zip(one_minus_vs.iter())
                {
                    if step.depth == 0 {
                        continue;
                    }
                    let g = -w_trace * y_t * omv;
                    for &c in &step.contexts {
                        if let Some(slot) = grad_beta.get_mut(c) {
                            *slot += g;
                        }
                    }
                    grad_depth -= g * (step.depth as f64).ln();
                }
            }

            for (b, &g) in self.beta.iter_mut().zip(grad_beta.iter()) {
                *b = (*b - lr * (g + l2_reg * *b)).clamp(-BETA_MAX, BETA_MAX);
            }
            self.beta_depth = (self.beta_depth - lr * grad_depth).clamp(0.0, BETA_MAX);
        }

        self.surrogate_loss(traces)
    }

    /// Serialize rerooter parameters into compact JSON.
    #[must_use]
    pub fn to_json(&self) -> Value {
        json!({
            "schema_version": 1,
            "arch": "root_lts_rerooter_v1",
            "context_dim": self.beta.len(),
            "beta_depth": self.beta_depth,
            "budget_bias": self.budget_bias,
            "beta": self.beta,
        })
    }

    /// Deserialize rerooter parameters with strict shape & finite checks.
    pub fn from_json(v: &Value) -> Result<Self> {
        let arch = v
            .get("arch")
            .and_then(Value::as_str)
            .context("rerooter missing `arch`")?;
        ensure!(
            arch == "root_lts_rerooter_v1",
            "unsupported rerooter arch `{arch}`"
        );
        let beta_depth = v
            .get("beta_depth")
            .and_then(Value::as_f64)
            .context("rerooter missing `beta_depth`")?;
        let budget_bias = v
            .get("budget_bias")
            .and_then(Value::as_f64)
            .context("rerooter missing `budget_bias`")?;
        let beta_arr = v
            .get("beta")
            .and_then(Value::as_array)
            .context("rerooter missing `beta` array")?;
        ensure!(
            beta_arr.len() == CONTEXT_DIM,
            "rerooter beta length {} != CONTEXT_DIM ({CONTEXT_DIM})",
            beta_arr.len()
        );
        let mut beta = Vec::with_capacity(CONTEXT_DIM);
        for item in beta_arr {
            let f = item.as_f64().context("rerooter beta must be float")?;
            ensure!(f.is_finite(), "rerooter beta contains non-finite value");
            beta.push(f.clamp(-BETA_MAX, BETA_MAX));
        }
        ensure!(
            beta_depth.is_finite() && budget_bias.is_finite() && budget_bias >= 1.0,
            "invalid rerooter scalar parameters"
        );
        Ok(Self {
            beta,
            beta_depth,
            budget_bias,
        })
    }

    pub fn from_file(path: &Path) -> Result<Self> {
        let raw = fs::read_to_string(path)
            .with_context(|| format!("read rerooter `{}`", path.display()))?;
        let val: Value = serde_json::from_str(&raw)
            .with_context(|| format!("parse rerooter json `{}`", path.display()))?;
        Self::from_json(&val)
    }

    pub fn save_file(&self, path: &Path) -> Result<()> {
        if let Some(parent) = path.parent() {
            fs::create_dir_all(parent)?;
        }
        let body = serde_json::to_string_pretty(&self.to_json())?;
        fs::write(path, format!("{body}\n"))?;
        Ok(())
    }
}

#[derive(Clone)]
struct ArenaNode {
    parent: Option<usize>,
    prev_tok: usize,
    edge_log_pi: f64,
    tokens: Vec<usize>,
    mask_state: TypedStackMaskState,
    log_pi: f64,
    subroots: Vec<Subroot>,
    contexts: [usize; 5],
    state_hash: u64,
    post_step_kv: Option<(Vec<f32>, Vec<f32>)>,
}

#[derive(Clone, Copy)]
struct QueueEntry {
    log_cost: f64,
    depth: usize,
    node_id: usize,
}

impl PartialEq for QueueEntry {
    fn eq(&self, other: &Self) -> bool {
        self.node_id == other.node_id && self.log_cost.to_bits() == other.log_cost.to_bits()
    }
}

impl Eq for QueueEntry {}

impl Ord for QueueEntry {
    fn cmp(&self, other: &Self) -> Ordering {
        other
            .log_cost
            .total_cmp(&self.log_cost)
            .then_with(|| other.depth.cmp(&self.depth))
            .then_with(|| other.node_id.cmp(&self.node_id))
    }
}

impl PartialOrd for QueueEntry {
    fn partial_cmp(&self, other: &Self) -> Option<Ordering> {
        Some(self.cmp(other))
    }
}

#[inline]
fn val_type_tag(ty: ValType) -> u64 {
    match ty {
        ValType::I32 => 1,
        ValType::I64 => 2,
        ValType::F32 => 3,
        ValType::F64 => 4,
    }
}

#[inline]
fn hash_abstract_state(
    sig_id: usize,
    last_tok: usize,
    mask_state: &TypedStackMaskState,
    bucket_len: usize,
) -> u64 {
    let mut h = 0x517C_C1B7_2722_0A95u64 ^ (sig_id as u64);
    h = h.wrapping_mul(0x9E37_79B9_7F4A_7C15) ^ (last_tok as u64);
    h = h.wrapping_mul(0x9E37_79B9_7F4A_7C15) ^ (mask_state.control_depth() as u64);
    h = h.wrapping_mul(0x9E37_79B9_7F4A_7C15) ^ ((bucket_len as u64) << 3);
    for &ty in mask_state.stack() {
        h = h.wrapping_mul(131).wrapping_add(val_type_tag(ty));
    }
    h
}

fn push_near_miss(pool: &mut Vec<((f64, f64, isize), Module)>, sc: (f64, f64, isize), m: Module) {
    if sc.0 < 0.5 || sc.0 >= 1.0 {
        return;
    }
    if pool.iter().any(|(_, ex)| ex.func.body == m.func.body) {
        return;
    }
    pool.push((sc, m));
    pool.sort_by(|a, b| {
        b.0 .0
            .total_cmp(&a.0 .0)
            .then_with(|| b.0 .1.total_cmp(&a.0 .1))
            .then_with(|| b.0 .2.cmp(&a.0 .2))
    });
    if pool.len() > 4 {
        pool.truncate(4);
    }
}

/// Run $\sqrt{\mathrm{LTS}}$ tree search over `TypedLatentDecoder` and return candidate / solution.
#[allow(clippy::too_many_arguments)]
pub fn search_typed_root_lts<F>(
    decoder: &TypedLatentDecoder,
    z: &[f32],
    parts: &[&[f32]],
    sig_id: usize,
    typed_cfg: TypedValConfig,
    export_name: &str,
    rerooter: &RootLtsRerooter,
    cfg: &RootLtsConfig,
    mut eval_module: F,
) -> Result<RootLtsResult>
where
    F: FnMut(&Module) -> (f64, f64, isize),
{
    search_typed_root_lts_inner(
        decoder,
        z,
        parts,
        sig_id,
        typed_cfg,
        export_name,
        rerooter,
        cfg,
        false,
        &mut eval_module,
    )
}

/// Run $\sqrt{\mathrm{LTS}}$ tree search while recording full `RootLtsTrace` for convex bootstrapping.
#[allow(clippy::too_many_arguments)]
pub fn search_typed_root_lts_with_trace<F>(
    decoder: &TypedLatentDecoder,
    z: &[f32],
    parts: &[&[f32]],
    sig_id: usize,
    typed_cfg: TypedValConfig,
    export_name: &str,
    rerooter: &RootLtsRerooter,
    cfg: &RootLtsConfig,
    mut eval_module: F,
) -> Result<RootLtsResult>
where
    F: FnMut(&Module) -> (f64, f64, isize),
{
    search_typed_root_lts_inner(
        decoder,
        z,
        parts,
        sig_id,
        typed_cfg,
        export_name,
        rerooter,
        cfg,
        true,
        &mut eval_module,
    )
}

type BestSolCandidate = (usize, usize, Vec<usize>, Module, (f64, f64, isize));
type BestPartialCandidate = (Vec<usize>, Module, (f64, f64, isize));

#[allow(clippy::too_many_arguments)]
fn search_typed_root_lts_inner<F>(
    decoder: &TypedLatentDecoder,
    z: &[f32],
    parts: &[&[f32]],
    sig_id: usize,
    mut typed_cfg: TypedValConfig,
    export_name: &str,
    rerooter: &RootLtsRerooter,
    cfg: &RootLtsConfig,
    collect_trace: bool,
    eval_module: &mut F,
) -> Result<RootLtsResult>
where
    F: FnMut(&Module) -> (f64, f64, isize),
{
    decoder.check_inputs(z, sig_id)?;
    let max_tokens = typed_cfg
        .max_tokens
        .min(decoder.cfg.max_seq_len)
        .min(cfg.max_depth.max(4));
    typed_cfg.max_tokens = max_tokens;
    let target_res = typed_cfg.result;
    let root_mask = TypedStackMaskState::new(typed_cfg)?;
    let local_by_canon = map_local_by_canon(&root_mask);
    let return_canon = typed_token_id_by_name("return").unwrap_or(2);

    if cfg.expansion_budget == 0 {
        return Ok(RootLtsResult {
            solved: false,
            tokens: Vec::new(),
            module: None,
            best_score: (-1.0, -1e9, isize::MIN),
            evaluations: 0,
            expansions: 0,
            near_misses: Vec::new(),
            trace: None,
        });
    }

    let p_count = if decoder.has_part_prefix() {
        parts.len().min(decoder.cfg.max_part_tokens)
    } else {
        0
    };
    let max_steps = decoder.cfg.max_seq_len + 1 + p_count;
    let mut scratch = StepScratch::new_with_dims(
        decoder.cfg.d_model,
        decoder.cfg.d_ff,
        decoder.cfg.vocab_size,
        max_steps,
    );
    let mut base_kv = FlatKvCache::new(decoder.cfg.n_layers, max_steps, decoder.cfg.d_model);
    decoder.prime_prefix_into_kv(z, parts, sig_id, &mut scratch, &mut base_kv)?;
    let prefix_len = base_kv.current_len();
    let mut work_kv = FlatKvCache::new(decoder.cfg.n_layers, max_steps, decoder.cfg.d_model);
    let pos_base = 1 + decoder.cfg.max_part_tokens;

    let step_floats = decoder.cfg.n_layers * decoder.cfg.d_model;
    let mut arena = Vec::with_capacity(cfg.expansion_budget.saturating_mul(2) + 8);
    let root_ctx =
        RootLtsRerooter::extract_contexts(sig_id, TYPED_BOS_ID, TYPED_BOS_ID, 0, 0, false, 1, 1);
    let root_hash = hash_abstract_state(sig_id, TYPED_BOS_ID, &root_mask, 0);
    arena.push(ArenaNode {
        parent: None,
        prev_tok: TYPED_BOS_ID,
        edge_log_pi: 0.0,
        tokens: Vec::new(),
        mask_state: root_mask,
        log_pi: 0.0,
        subroots: Vec::new(),
        contexts: root_ctx,
        state_hash: root_hash,
        post_step_kv: None,
    });

    let mut queue = BinaryHeap::new();
    queue.push(QueueEntry {
        log_cost: 0.0,
        depth: 0,
        node_id: 0,
    });

    let mut budget = cfg.expansion_budget;
    let mut expansions = 0usize;
    let mut evaluations = 0usize;
    let mut v_sum = 0.0f64;
    let mut dup_counts: HashMap<u64, u32> = HashMap::new();
    let mut visited_trace: Vec<([usize; 5], usize)> = Vec::new();
    let mut best_sol: Option<BestSolCandidate> = None;
    let mut best_partial: Option<BestPartialCandidate> = None;
    let mut near_misses = Vec::new();
    let mut chain = Vec::with_capacity(max_tokens);
    let mut legal_logits: Vec<(usize, usize, f32)> = Vec::with_capacity(TYPED_VOCAB_SIZE);
    let mut child_probs: Vec<(usize, usize, f64)> = Vec::with_capacity(cfg.top_k_actions.max(2));
    let mut total_children_pushed = 0usize;
    let mut expanded_internal = 0usize;

    while let Some(entry) = queue.pop() {
        if expansions >= budget {
            break;
        }
        expansions += 1;
        let node_id = entry.node_id;

        if arena[node_id].mask_state.is_finished() {
            continue;
        }

        let depth = arena[node_id].tokens.len();
        if depth >= max_tokens {
            continue;
        }
        expanded_internal += 1;

        let seen_cnt = dup_counts.entry(arena[node_id].state_hash).or_insert(0);
        let prev_dups = *seen_cnt;
        *seen_cnt = seen_cnt.saturating_add(1);

        let raw_v = if expansions == 1 {
            1.0
        } else {
            let base_v = rerooter.raw_weight(&arena[node_id].contexts, depth);
            let damp = if prev_dups == 0 {
                1.0
            } else {
                cfg.soft_prune_gamma
                    .clamp(0.0, 1.0)
                    .powi(prev_dups.min(16) as i32)
            };
            (base_v * damp).clamp(0.0, 1.0)
        };
        v_sum += raw_v;
        if collect_trace {
            visited_trace.push((arena[node_id].contexts, depth));
        }

        // Reconstruct prefix + ancestor KV chain into reusable workspace `work_kv`.
        work_kv.copy_from_prefix(&base_kv);
        chain.clear();
        let mut cur_anc = arena[node_id].parent;
        while let Some(pid) = cur_anc {
            chain.push(pid);
            cur_anc = arena[pid].parent;
        }
        for &anc_id in chain.iter().rev() {
            if let Some((ref sk, ref sv)) = arena[anc_id].post_step_kv {
                work_kv.push_step_all_layers(sk, sv);
            }
        }

        decoder.fill_tok_emb(arena[node_id].prev_tok, pos_base + depth, &mut scratch.x);
        transformer_step_logits_with_norms_into(
            &decoder.blocks,
            &decoder.ln_f,
            &decoder.lm_head,
            decoder.cfg.d_model,
            decoder.cfg.n_heads,
            &mut scratch,
            &mut work_kv,
            None,
        );
        let mut step_k = vec![0.0f32; step_floats];
        let mut step_v = vec![0.0f32; step_floats];
        work_kv.read_step_all_layers(prefix_len + depth, &mut step_k, &mut step_v);
        arena[node_id].post_step_kv = Some((step_k, step_v));

        let local_mask = arena[node_id].mask_state.valid_mask();
        legal_logits.clear();
        let mut return_entry: Option<(usize, usize, f32)> = None;
        for (canon_id, local_opt) in local_by_canon.iter().enumerate().take(scratch.logits.len()) {
            let Some(local_id) = *local_opt else {
                continue;
            };
            if !local_mask.get(local_id).copied().unwrap_or(false) {
                continue;
            }
            let logit = scratch.logits[canon_id];
            if canon_id == return_canon {
                return_entry = Some((canon_id, local_id, logit));
            }
            legal_logits.push((canon_id, local_id, logit));
        }
        if legal_logits.is_empty() {
            continue;
        }
        legal_logits.sort_by(|a, b| b.2.total_cmp(&a.2));

        // Uncertainty & margin features over all legal tokens before top-k truncation.
        let max_l = f64::from(legal_logits[0].2);
        let sum_all: f64 = legal_logits
            .iter()
            .map(|&(_, _, l)| (f64::from(l) - max_l).exp())
            .sum::<f64>()
            .max(1e-12);
        let mut entropy = 0.0f64;
        for &(_, _, l) in &legal_logits {
            let p = (f64::from(l) - max_l).exp() / sum_all;
            if p > 1e-12 {
                entropy -= p * p.ln();
            }
        }
        let margin = if legal_logits.len() >= 2 {
            f64::from(legal_logits[0].2 - legal_logits[1].2)
        } else {
            10.0
        };
        let entropy_bin = if entropy < 0.35 {
            0
        } else if entropy < 0.9 {
            1
        } else if entropy < 1.6 {
            2
        } else {
            3
        };
        let margin_bin = if margin > 2.5 {
            0
        } else if margin > 1.0 {
            1
        } else if margin > 0.3 {
            2
        } else {
            3
        };

        let keep_k = cfg.top_k_actions.max(1).min(legal_logits.len());
        let mut selected: Vec<(usize, usize, f32)> = legal_logits[..keep_k].to_vec();
        if keep_k > 1 {
            if let Some(ret_e) = return_entry {
                if !selected.iter().any(|&(cid, _, _)| cid == return_canon) {
                    selected[keep_k - 1] = ret_e;
                }
            }
        }

        // Exact softmax normalization over selected branch actions so policy sums to 1.0.
        let sel_max = selected
            .iter()
            .map(|&(_, _, l)| f64::from(l))
            .fold(f64::NEG_INFINITY, f64::max);
        let sel_sum: f64 = selected
            .iter()
            .map(|&(_, _, l)| (f64::from(l) - sel_max).exp())
            .sum::<f64>()
            .max(1e-300);
        child_probs.clear();
        for &(cid, lid, l) in &selected {
            let lp = (f64::from(l) - sel_max) - sel_sum.ln();
            child_probs.push((cid, lid, lp));
        }
        total_children_pushed += child_probs.len();

        let parent_subroots = if raw_v <= 0.0 {
            arena[node_id].subroots.clone()
        } else {
            let w_t = (raw_v / v_sum.max(1e-300)).clamp(1e-300, 1.0);
            let log_w = w_t.ln();
            insert_subroot_lemma16(
                &arena[node_id].subroots,
                depth,
                arena[node_id].log_pi,
                log_w,
            )
        };
        let parent_log_pi = arena[node_id].log_pi;
        let parent_tokens = arena[node_id].tokens.clone();
        let parent_mask = arena[node_id].mask_state.clone();
        let prev_of_parent = arena[node_id].prev_tok;

        for &(canon_id, local_id, log_pa) in &child_probs {
            let mut child_mask = parent_mask.clone();
            let Ok(finished) = child_mask.step(local_id) else {
                continue;
            };
            let child_log_pi = parent_log_pi + log_pa;
            let (log_cost, filtered_subroots) =
                eval_and_filter_subroots(&parent_subroots, depth + 1, child_log_pi);
            let mut child_tokens = Vec::with_capacity(parent_tokens.len() + 1);
            child_tokens.extend_from_slice(&parent_tokens);
            child_tokens.push(canon_id);

            let top_matches = child_mask.stack().len() == 1
                && child_mask.stack().first().copied() == Some(target_res);
            let child_ctx = RootLtsRerooter::extract_contexts(
                sig_id,
                prev_of_parent,
                canon_id,
                child_mask.stack().len(),
                child_mask.control_depth(),
                top_matches,
                entropy_bin,
                margin_bin,
            );
            let child_hash = hash_abstract_state(sig_id, canon_id, &child_mask, (depth + 1) / 3);
            let child_id = arena.len();
            if finished {
                let leaf_mask = child_mask.clone();
                arena.push(ArenaNode {
                    parent: Some(node_id),
                    prev_tok: canon_id,
                    edge_log_pi: log_pa,
                    tokens: child_tokens.clone(),
                    mask_state: child_mask,
                    log_pi: child_log_pi,
                    subroots: filtered_subroots,
                    contexts: child_ctx,
                    state_hash: child_hash,
                    post_step_kv: None,
                });
                if let Ok(module) = leaf_mask.into_module(export_name) {
                    evaluations += 1;
                    let sc = eval_module(&module);
                    let leaf_depth = child_tokens.len();
                    if sc.0 >= 1.0 {
                        if best_sol.is_none() {
                            let slack_budget =
                                ((cfg.visit_slack.max(1.0)) * (expansions as f64)).ceil() as usize;
                            budget = budget.min(slack_budget.max(expansions));
                        }
                        let replace = best_sol.as_ref().is_none_or(|(_, best_d, _, _, best_sc)| {
                            leaf_depth < *best_d || (leaf_depth == *best_d && sc > *best_sc)
                        });
                        if replace {
                            best_sol = Some((child_id, leaf_depth, child_tokens, module, sc));
                        }
                    } else {
                        push_near_miss(&mut near_misses, sc, module.clone());
                        if best_partial.as_ref().is_none_or(|(_, _, bs)| sc > *bs) {
                            best_partial = Some((child_tokens, module, sc));
                        }
                    }
                }
                continue;
            }
            arena.push(ArenaNode {
                parent: Some(node_id),
                prev_tok: canon_id,
                edge_log_pi: log_pa,
                tokens: child_tokens,
                mask_state: child_mask,
                log_pi: child_log_pi,
                subroots: filtered_subroots,
                contexts: child_ctx,
                state_hash: child_hash,
                post_step_kv: None,
            });
            queue.push(QueueEntry {
                log_cost,
                depth: depth + 1,
                node_id: child_id,
            });
        }
    }

    let trace = if collect_trace {
        best_sol.as_ref().map(|(sol_id, _, _, _, _)| {
            let mut rev_nodes = Vec::new();
            let mut cur = Some(*sol_id);
            while let Some(id) = cur {
                rev_nodes.push(id);
                cur = arena[id].parent;
            }
            rev_nodes.reverse();
            let mut sol_path = Vec::new();
            for win in rev_nodes.windows(2) {
                let anc = &arena[win[0]];
                let child = &arena[win[1]];
                sol_path.push(RootLtsStepRecord {
                    contexts: anc.contexts,
                    depth: anc.tokens.len(),
                    log_action_prob: child.edge_log_pi,
                });
            }
            let bf = if expanded_internal > 0 {
                (total_children_pushed as f64 / (expanded_internal as f64)).max(2.0)
            } else {
                2.0
            };
            RootLtsTrace {
                solution_path: sol_path,
                all_visited: visited_trace,
                expansions: expansions.max(1),
                branching_factor: bf,
            }
        })
    } else {
        None
    };

    if let Some((_, _, toks, module, sc)) = best_sol {
        Ok(RootLtsResult {
            solved: true,
            tokens: toks,
            module: Some(module),
            best_score: sc,
            evaluations,
            expansions,
            near_misses,
            trace,
        })
    } else if let Some((toks, module, sc)) = best_partial {
        Ok(RootLtsResult {
            solved: false,
            tokens: toks,
            module: Some(module),
            best_score: sc,
            evaluations,
            expansions,
            near_misses,
            trace: None,
        })
    } else {
        Ok(RootLtsResult {
            solved: false,
            tokens: Vec::new(),
            module: None,
            best_score: (-1.0, -1e9, isize::MIN),
            evaluations,
            expansions,
            near_misses,
            trace: None,
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::decoder::EMBEDDING_DIM;
    use std::path::PathBuf;

    fn brute_force_log_cost(
        chain: &[(usize, f64, f64)],
        target_depth: usize,
        target_log_pi: f64,
    ) -> f64 {
        let mut best = f64::INFINITY;
        for &(k_depth, k_log_pi, k_log_w) in chain {
            let d_diff = target_depth.saturating_sub(k_depth).max(1) as f64;
            let c = d_diff.ln() + (k_log_pi - k_log_w) - target_log_pi;
            if c < best {
                best = c;
            }
        }
        best
    }

    #[test]
    fn lemma16_and_lemma18_match_brute_force_min_cost() {
        // Test across deterministic pseudo-random ancestor paths.
        let mut state: u64 = 0xDEAD_BEEF_1234_5678;
        let mut next_unit = || -> f64 {
            state = state
                .wrapping_mul(6_364_136_223_846_793_005)
                .wrapping_add(1);
            ((state >> 11) as f64) / ((1u64 << 53) as f64)
        };

        for _trial in 0..40 {
            let mut full_chain: Vec<(usize, f64, f64)> = Vec::new();
            let mut filtered: Vec<Subroot> = Vec::new();
            let mut log_pi = 0.0f64;

            for depth in 0..24usize {
                let raw_w = if depth == 0 {
                    1.0
                } else {
                    0.01 + 0.98 * next_unit()
                };
                let log_w = raw_w.ln();
                full_chain.push((depth, log_pi, log_w));
                let after_insert = insert_subroot_lemma16(&filtered, depth, log_pi, log_w);

                // Step to child at depth + 1
                let child_step_lp = -0.1 - 2.5 * next_unit();
                let child_log_pi = log_pi + child_step_lp;
                let (pareto_cost, next_filtered) =
                    eval_and_filter_subroots(&after_insert, depth + 1, child_log_pi);
                let exact_cost = brute_force_log_cost(&full_chain, depth + 1, child_log_pi);

                assert!(
                    (pareto_cost - exact_cost).abs() < 1e-11,
                    "pareto mismatch at depth {depth}: pareto={pareto_cost} exact={exact_cost}"
                );
                filtered = next_filtered;
                log_pi = child_log_pi;
            }
        }
    }

    #[test]
    fn robustness_weights_preserve_worst_case_lts_bound() {
        let raw = vec![0.4, 0.9, 0.1, 0.8, 0.25];
        let w = apply_robust_normalization(&raw);
        assert_eq!(w[0], 1.0, "root must take w_0 = 1.0");
        assert!(w.iter().all(|&x| (0.0..=1.0).contains(&x)));
        // Monotone denominator ensures w_t == v_t / v_{<= t}
        let mut s = 1.0f64;
        for (idx, (&ri, &wi)) in raw.iter().zip(w.iter()).enumerate().skip(1) {
            s += ri;
            assert!((wi - (ri / s)).abs() < 1e-12, "mismatch at {idx}");
        }
    }

    #[test]
    fn convex_surrogate_trainer_reduces_loss_and_learns_boundaries() {
        // Synthetic subtask trace: node at boundary depth 3 has high child prob from depth 3 onward,
        // whereas off-path nodes have misleading contexts.
        let sol_ctx = [10usize, 100, 220, 350, 430];
        let off_ctx = [20usize, 101, 221, 342, 431];
        let trace = RootLtsTrace {
            solution_path: vec![
                RootLtsStepRecord {
                    contexts: [0, 85, 213, 341, 421],
                    depth: 0,
                    log_action_prob: -1.8,
                },
                RootLtsStepRecord {
                    contexts: [11, 102, 222, 344, 422],
                    depth: 1,
                    log_action_prob: -1.8,
                },
                RootLtsStepRecord {
                    contexts: sol_ctx,
                    depth: 2,
                    log_action_prob: -0.4,
                },
            ],
            all_visited: vec![
                ([11, 102, 222, 344, 422], 1),
                (sol_ctx, 2),
                (off_ctx, 2),
                (off_ctx, 3),
                (off_ctx, 3),
            ],
            expansions: 12,
            branching_factor: 4.0,
        };

        let mut rr = RootLtsRerooter::uniform_prior();
        let initial_loss = rr.surrogate_loss(std::slice::from_ref(&trace));
        let final_loss = rr.fit_convex_surrogate(std::slice::from_ref(&trace), 0.25, 40, 1e-4);
        assert!(
            final_loss < initial_loss,
            "surrogate loss did not decrease: {initial_loss} -> {final_loss}"
        );
        assert!(
            rr.raw_weight(&sol_ctx, 2) > rr.raw_weight(&off_ctx, 2),
            "learned rerooter should assign higher weight to solution boundary than off-path node"
        );

        let rt = RootLtsRerooter::from_json(&rr.to_json()).unwrap();
        assert_eq!(rt, rr);
    }

    #[test]
    fn root_lts_outperforms_plain_lts_on_subtask_chain() {
        // Digicode-style chain of K=2 subtask segments (each branching 6 with uniform pi=1/6),
        // separated by an observable boundary node where rerooter predicts high v_t.
        // Total path length = 6 (first segment length 3 -> prob 6^-3, second segment length 3 -> prob 6^-3).
        // Plain LTS must expand all 6^6 / ~46k prefix combinations up to cost d / pi(root->goal) = 6 * 6^6 = 279,936,
        // whereas RootLTS rerooting at depth 3 sees subpath cost 3 / (w * 6^-3) ~ O(1000) expansions!
        const BRANCH: usize = 6;
        const SEG: usize = 3;
        const BOUNDARY_CTX: [usize; 5] = [5, 90, 218, 355, 440];
        const NON_BOUNDARY_CTX: [usize; 5] = [1, 86, 214, 342, 422];

        fn run_toy(reroot_at_boundary: bool, max_exp: usize) -> (bool, usize) {
            #[derive(Clone)]
            struct ToyNode {
                depth: usize,
                is_goal_prefix: bool,
                log_pi: f64,
                subroots: Vec<Subroot>,
            }
            let mut heap = BinaryHeap::new();
            let mut arena = vec![ToyNode {
                depth: 0,
                is_goal_prefix: true,
                log_pi: 0.0,
                subroots: Vec::new(),
            }];
            heap.push(QueueEntry {
                log_cost: 0.0,
                depth: 0,
                node_id: 0,
            });
            let step_lp = -(BRANCH as f64).ln();
            let mut rr = RootLtsRerooter::uniform_prior();
            rr.budget_bias = 8.0;
            rr.beta[BOUNDARY_CTX[0]] = 5.0;
            let mut exps = 0usize;
            let mut v_sum = 0.0f64;

            while let Some(e) = heap.pop() {
                if exps >= max_exp {
                    return (false, exps);
                }
                exps += 1;
                let node = arena[e.node_id].clone();
                if node.depth == 2 * SEG && node.is_goal_prefix {
                    return (true, exps);
                }
                if node.depth >= 2 * SEG {
                    continue;
                }
                let raw_v = if exps == 1 {
                    1.0
                } else if reroot_at_boundary && node.depth == SEG && node.is_goal_prefix {
                    rr.raw_weight(&BOUNDARY_CTX, node.depth)
                } else if reroot_at_boundary {
                    rr.raw_weight(&NON_BOUNDARY_CTX, node.depth) * 0.01
                } else {
                    0.0
                };
                v_sum += raw_v;
                let log_w = (raw_v / v_sum).max(1e-300).ln();
                let next_sr = if raw_v > 0.0 {
                    insert_subroot_lemma16(&node.subroots, node.depth, node.log_pi, log_w)
                } else {
                    node.subroots.clone()
                };
                for b in 0..BRANCH {
                    let cid = arena.len();
                    let child_lp = node.log_pi + step_lp;
                    let (cost, fsr) = eval_and_filter_subroots(&next_sr, node.depth + 1, child_lp);
                    arena.push(ToyNode {
                        depth: node.depth + 1,
                        is_goal_prefix: node.is_goal_prefix && b == 0,
                        log_pi: child_lp,
                        subroots: fsr,
                    });
                    heap.push(QueueEntry {
                        log_cost: cost,
                        depth: node.depth + 1,
                        node_id: cid,
                    });
                }
            }
            (false, exps)
        }

        let (plain_ok, plain_exps) = run_toy(false, 2_000);
        let (root_ok, root_exps) = run_toy(true, 2_000);
        assert!(root_ok, "RootLTS must solve within 2000 expansions");
        assert!(
            !plain_ok && root_exps < plain_exps,
            "RootLTS ({root_exps}) must vastly outperform plain LTS ({plain_exps}, solved={plain_ok})"
        );
    }

    #[test]
    fn typed_decoder_root_lts_produces_100pct_valid_deterministic_wasm() {
        let model_path = PathBuf::from(env!("CARGO_MANIFEST_DIR"))
            .join("../../models/typed_decoder_v2.safetensors");
        let dec = TypedLatentDecoder::from_file(&model_path).unwrap();
        let z = vec![0.15f32; EMBEDDING_DIM];
        let cfg = TypedValConfig {
            params: vec![ValType::I64, ValType::I64],
            result: ValType::I64,
            locals: vec![],
            memory_pages: None,
            imports: vec![],
            helpers: vec![],
            max_tokens: 24,
            max_control_depth: 2,
            allow_arena: false,
            i32_lits: vec![],
            i64_lits: vec![],
        };
        let rr = RootLtsRerooter::wasm_structural_prior();
        let search_cfg = RootLtsConfig {
            expansion_budget: 48,
            top_k_actions: 4,
            visit_slack: 1.0,
            soft_prune_gamma: 0.25,
            max_depth: 24,
        };

        // Pick first non-trivial leaf (at least 3 tokens) as target to force real tree search.
        let mut target_toks = Vec::new();
        let res = search_typed_root_lts_with_trace(
            &dec,
            &z,
            &[],
            1,
            cfg.clone(),
            "run",
            &rr,
            &search_cfg,
            |m| {
                vc_ir::validate_module(m).expect("RootLTS module validates");
                let wasm = vc_lower_wasm::lower_module(m).expect("RootLTS module lowers");
                assert_ne!(wasm.len(), 0);
                if target_toks.is_empty() && m.func.body.len() >= 3 {
                    target_toks.push(m.func.body.len());
                    (1.0, 0.0, -(m.func.body.len() as isize))
                } else {
                    (0.5, -1.0, -(m.func.body.len() as isize))
                }
            },
        )
        .unwrap();
        assert!(res.expansions >= 1);
        assert!(res.evaluations >= 1);
        if res.solved {
            let tr = res.trace.expect("trace populated on solved run");
            assert_ne!(tr.all_visited.len(), 0);
        }

        // Fixed seed / deterministic tree check
        let r1 = search_typed_root_lts(
            &dec,
            &z,
            &[],
            1,
            cfg.clone(),
            "run",
            &rr,
            &search_cfg,
            |_| (0.5, -1.0, -4),
        )
        .unwrap();
        let r2 = search_typed_root_lts(&dec, &z, &[], 1, cfg, "run", &rr, &search_cfg, |_| {
            (0.5, -1.0, -4)
        })
        .unwrap();
        assert_eq!(r1.tokens, r2.tokens);
        assert_eq!(r1.expansions, r2.expansions);
    }
}
