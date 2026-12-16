//! Pure-Rust causal Transformer decoder (`latent_program_transformer_v1`) loaded from
//! `.safetensors` weights and paired with [`vc_ir::tokens::StackMaskState`] for 100%-valid
//! autoregressive Program IR generation.

use crate::decoder::{LatentDecoder, EMBEDDING_DIM};
use crate::safetensors::SafeTensors;
use anyhow::{bail, ensure, Context, Result};
use std::path::Path;
use vc_ir::tokens::{
    decode_tokens, StackMaskState, BOS_ID, MAX_TOKEN_PARAMS, RETURN_ID, VOCAB_SIZE,
};
use vc_ir::Module;

const EXPECTED_ARCH: &str = "latent_program_transformer_v1";
const LN_EPS: f32 = 1e-5;

/// Architecture hyperparameters read from `.safetensors` `__metadata__`.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct TransformerConfig {
    pub z_dim: usize,
    pub vocab_size: usize,
    pub max_seq_len: usize,
    pub d_model: usize,
    pub n_heads: usize,
    pub n_layers: usize,
    pub d_ff: usize,
    pub max_params: usize,
}

impl TransformerConfig {
    fn from_metadata(st: &SafeTensors) -> Result<Self> {
        let meta = st.metadata();
        let arch = meta
            .get("arch")
            .context("safetensors `__metadata__` missing `arch`")?;
        ensure!(
            arch == EXPECTED_ARCH,
            "unsupported safetensors `arch`: expected `{EXPECTED_ARCH}`, got `{arch}`"
        );

        let parse_usize = |key: &str| -> Result<usize> {
            let raw = meta
                .get(key)
                .with_context(|| format!("safetensors `__metadata__` missing `{key}`"))?;
            raw.parse::<usize>()
                .with_context(|| format!("invalid integer in metadata `{key}`: `{raw}`"))
        };

        let cfg = Self {
            z_dim: parse_usize("z_dim")?,
            vocab_size: parse_usize("vocab_size")?,
            max_seq_len: parse_usize("max_seq_len")?,
            d_model: parse_usize("d_model")?,
            n_heads: parse_usize("n_heads")?,
            n_layers: parse_usize("n_layers")?,
            d_ff: parse_usize("d_ff")?,
            max_params: parse_usize("max_params")?,
        };

        ensure!(
            cfg.z_dim == EMBEDDING_DIM,
            "model z_dim ({}) != workspace EMBEDDING_DIM ({EMBEDDING_DIM})",
            cfg.z_dim
        );
        ensure!(
            cfg.vocab_size == VOCAB_SIZE,
            "model vocab_size ({}) != workspace VOCAB_SIZE ({VOCAB_SIZE})",
            cfg.vocab_size
        );
        ensure!(
            cfg.max_seq_len >= 4 && cfg.max_seq_len <= 512,
            "max_seq_len {} out of bounds (4..=512)",
            cfg.max_seq_len
        );
        ensure!(
            cfg.d_model > 0 && cfg.n_heads > 0 && cfg.d_model.is_multiple_of(cfg.n_heads),
            "d_model ({}) must be a positive multiple of n_heads ({})",
            cfg.d_model,
            cfg.n_heads
        );
        ensure!(
            cfg.n_layers >= 1 && cfg.n_layers <= 24,
            "n_layers {} out of bounds (1..=24)",
            cfg.n_layers
        );
        ensure!(cfg.d_ff > 0, "d_ff must be positive");
        ensure!(
            cfg.max_params <= MAX_TOKEN_PARAMS,
            "max_params ({}) exceeds token codec MAX_TOKEN_PARAMS ({MAX_TOKEN_PARAMS})",
            cfg.max_params
        );

        Ok(cfg)
    }
}

#[derive(Clone, Debug)]
pub(crate) struct Linear {
    pub(crate) out_features: usize,
    pub(crate) in_features: usize,
    pub(crate) weight: Vec<f32>, // [out_features, in_features]
    pub(crate) bias: Vec<f32>,   // [out_features]
}

impl Linear {
    pub(crate) fn load(
        st: &SafeTensors,
        prefix: &str,
        out_features: usize,
        in_features: usize,
    ) -> Result<Self> {
        let weight = st.tensor_f32(&format!("{prefix}.weight"), &[out_features, in_features])?;
        let bias = st.tensor_f32(&format!("{prefix}.bias"), &[out_features])?;
        Ok(Self {
            out_features,
            in_features,
            weight,
            bias,
        })
    }

    pub(crate) fn forward(&self, x: &[f32]) -> Vec<f32> {
        debug_assert_eq!(x.len(), self.in_features);
        let mut out = Vec::with_capacity(self.out_features);
        for (row, &b) in self
            .weight
            .chunks_exact(self.in_features)
            .zip(self.bias.iter())
        {
            // 4-way independent accumulators encourage LLVM SIMD auto-vectorization.
            let mut s0 = 0.0f32;
            let mut s1 = 0.0f32;
            let mut s2 = 0.0f32;
            let mut s3 = 0.0f32;
            let (r_chunks, r_rem) = row.as_chunks::<4>();
            let (x_chunks, x_rem) = x.as_chunks::<4>();
            for (rc, xc) in r_chunks.iter().zip(x_chunks.iter()) {
                s0 += rc[0] * xc[0];
                s1 += rc[1] * xc[1];
                s2 += rc[2] * xc[2];
                s3 += rc[3] * xc[3];
            }
            let mut acc = b + (s0 + s1) + (s2 + s3);
            for (&w, &xi) in r_rem.iter().zip(x_rem.iter()) {
                acc += w * xi;
            }
            out.push(acc);
        }
        out
    }
}

#[derive(Clone, Debug)]
pub(crate) struct LayerNorm {
    pub(crate) dim: usize,
    pub(crate) weight: Vec<f32>,
    pub(crate) bias: Vec<f32>,
}

impl LayerNorm {
    pub(crate) fn load(st: &SafeTensors, prefix: &str, dim: usize) -> Result<Self> {
        let weight = st.tensor_f32(&format!("{prefix}.weight"), &[dim])?;
        let bias = st.tensor_f32(&format!("{prefix}.bias"), &[dim])?;
        Ok(Self { dim, weight, bias })
    }

    pub(crate) fn forward(&self, x: &[f32]) -> Vec<f32> {
        debug_assert_eq!(x.len(), self.dim);
        let n = self.dim as f32;
        let mean = x.iter().sum::<f32>() / n;
        let var = x.iter().map(|&v| (v - mean) * (v - mean)).sum::<f32>() / n;
        let inv_std = 1.0 / (var + LN_EPS).sqrt();
        x.iter()
            .zip(self.weight.iter())
            .zip(self.bias.iter())
            .map(|((&xi, &w), &b)| (xi - mean) * inv_std * w + b)
            .collect()
    }
}

#[derive(Clone, Debug)]
struct TransformerBlock {
    ln1: LayerNorm,
    qkv: Linear,
    out_proj: Linear,
    ln2: LayerNorm,
    fc1: Linear,
    fc2: Linear,
}

impl TransformerBlock {
    fn load(st: &SafeTensors, idx: usize, cfg: &TransformerConfig) -> Result<Self> {
        let p = format!("blocks.{idx}");
        Ok(Self {
            ln1: LayerNorm::load(st, &format!("{p}.ln1"), cfg.d_model)?,
            qkv: Linear::load(st, &format!("{p}.qkv"), 3 * cfg.d_model, cfg.d_model)?,
            out_proj: Linear::load(st, &format!("{p}.out_proj"), cfg.d_model, cfg.d_model)?,
            ln2: LayerNorm::load(st, &format!("{p}.ln2"), cfg.d_model)?,
            fc1: Linear::load(st, &format!("{p}.fc1"), cfg.d_ff, cfg.d_model)?,
            fc2: Linear::load(st, &format!("{p}.fc2"), cfg.d_model, cfg.d_ff)?,
        })
    }
}

/// Tanh-approximation GELU matching `mlx.nn.gelu_approx` / `PyTorch` `approximate="tanh"`.
#[inline]
pub(crate) fn gelu_tanh(x: f32) -> f32 {
    const SQRT_2_OVER_PI: f32 = 0.797_884_6;
    0.5 * x * (1.0 + (SQRT_2_OVER_PI * (x + 0.044_715 * x * x * x)).tanh())
}

/// Pure-Rust latent-conditioned causal Transformer backed by `.safetensors` weights.
#[derive(Clone, Debug)]
pub struct SafetensorsLatentDecoder {
    cfg: TransformerConfig,
    z_proj: Linear,
    param_emb: Vec<f32>, // [(max_params + 1) * d_model]
    z_ln: LayerNorm,
    tok_emb: Vec<f32>, // [vocab_size * d_model]
    pos_emb: Vec<f32>, // [(max_seq_len + 1) * d_model]
    blocks: Vec<TransformerBlock>,
    ln_f: LayerNorm,
    lm_head: Linear,
    adv_embed: Option<Vec<f32>>, // optional [2 * z_dim] advantage conditioning
}

impl SafetensorsLatentDecoder {
    /// Load and validate decoder weights from a `.safetensors` file.
    pub fn from_file(path: &Path) -> Result<Self> {
        let st = SafeTensors::from_file(path)?;
        Self::from_safetensors(&st)
    }

    /// Load and validate decoder weights from `.safetensors` bytes in memory.
    pub fn from_bytes(bytes: &[u8]) -> Result<Self> {
        let st = SafeTensors::from_bytes(bytes)?;
        Self::from_safetensors(&st)
    }

    /// Construct from a parsed [`SafeTensors`] archive.
    pub fn from_safetensors(st: &SafeTensors) -> Result<Self> {
        let cfg = TransformerConfig::from_metadata(st)?;
        let d = cfg.d_model;
        let z_proj = Linear::load(st, "z_proj", d, cfg.z_dim)?;
        let param_emb = st.tensor_f32("param_emb.weight", &[cfg.max_params + 1, d])?;
        let z_ln = LayerNorm::load(st, "z_ln", d)?;
        let tok_emb = st.tensor_f32("tok_emb.weight", &[cfg.vocab_size, d])?;
        let pos_emb = st.tensor_f32("pos_emb.weight", &[cfg.max_seq_len + 1, d])?;

        let mut blocks = Vec::with_capacity(cfg.n_layers);
        for i in 0..cfg.n_layers {
            blocks.push(TransformerBlock::load(st, i, &cfg)?);
        }

        let ln_f = LayerNorm::load(st, "ln_f", d)?;
        let lm_head = Linear::load(st, "lm_head", cfg.vocab_size, d)?;
        let adv_embed = if st.contains("adv_embed.weight") {
            Some(st.tensor_f32("adv_embed.weight", &[2, cfg.z_dim])?)
        } else {
            None
        };

        Ok(Self {
            cfg,
            z_proj,
            param_emb,
            z_ln,
            tok_emb,
            pos_emb,
            blocks,
            ln_f,
            lm_head,
            adv_embed,
        })
    }

    pub fn has_advantage_conditioning(&self) -> bool {
        self.adv_embed.is_some()
    }

    fn apply_advantage(&self, z: &[f32], high_advantage: bool) -> Vec<f32> {
        let Some(ref tab) = self.adv_embed else {
            return z.to_vec();
        };
        let d = self.cfg.z_dim;
        let off = if high_advantage { d } else { 0 };
        z.iter()
            .zip(&tab[off..off + d])
            .map(|(&a, &b)| a + b)
            .collect()
    }

    pub fn config(&self) -> &TransformerConfig {
        &self.cfg
    }

    fn embedding_row<'a>(&self, table: &'a [f32], row: usize) -> &'a [f32] {
        let d = self.cfg.d_model;
        let start = row * d;
        &table[start..start + d]
    }

    fn z_prefix_embedding(&self, z: &[f32], num_params: usize) -> Vec<f32> {
        let proj = self.z_proj.forward(z);
        let p_emb = self.embedding_row(&self.param_emb, num_params);
        let sum: Vec<f32> = proj
            .iter()
            .zip(p_emb.iter())
            .map(|(&a, &b)| a + b)
            .collect();
        let normed = self.z_ln.forward(&sum);
        let pos0 = self.embedding_row(&self.pos_emb, 0);
        normed
            .iter()
            .zip(pos0.iter())
            .map(|(&a, &b)| a + b)
            .collect()
    }

    fn token_embedding(&self, tok_id: usize, pos: usize) -> Vec<f32> {
        let tok = self.embedding_row(&self.tok_emb, tok_id);
        let pe = self.embedding_row(&self.pos_emb, pos);
        tok.iter().zip(pe.iter()).map(|(&a, &b)| a + b).collect()
    }

    /// Run one incremental KV-cached transformer step, returning logits `[vocab_size]`.
    fn step_logits(
        &self,
        mut x: Vec<f32>,
        k_cache: &mut [Vec<Vec<f32>>],
        v_cache: &mut [Vec<Vec<f32>>],
    ) -> Vec<f32> {
        let d = self.cfg.d_model;
        let h = self.cfg.n_heads;
        let hd = d / h;
        let scale = 1.0 / (hd as f32).sqrt();

        for (layer_idx, block) in self.blocks.iter().enumerate() {
            let h1 = block.ln1.forward(&x);
            let qkv = block.qkv.forward(&h1);
            let q = &qkv[0..d];
            let k = qkv[d..2 * d].to_vec();
            let v = qkv[2 * d..3 * d].to_vec();

            k_cache[layer_idx].push(k);
            v_cache[layer_idx].push(v);

            let t_len = k_cache[layer_idx].len();
            let mut attn_cat = vec![0.0f32; d];

            for head in 0..h {
                let off = head * hd;
                let q_h = &q[off..off + hd];
                let mut scores = Vec::with_capacity(t_len);
                let mut max_score = f32::NEG_INFINITY;
                for kt in &k_cache[layer_idx] {
                    let k_h = &kt[off..off + hd];
                    let mut dot = 0.0f32;
                    for j in 0..hd {
                        dot += q_h[j] * k_h[j];
                    }
                    let s = dot * scale;
                    if s > max_score {
                        max_score = s;
                    }
                    scores.push(s);
                }

                let mut exp_sum = 0.0f32;
                for s in &mut scores {
                    let e = (*s - max_score).exp();
                    *s = e;
                    exp_sum += e;
                }
                let inv_sum = 1.0 / exp_sum;
                for (w, vt) in scores.iter().zip(v_cache[layer_idx].iter()) {
                    let p = *w * inv_sum;
                    let v_h = &vt[off..off + hd];
                    for j in 0..hd {
                        attn_cat[off + j] += p * v_h[j];
                    }
                }
            }

            let attn_out = block.out_proj.forward(&attn_cat);
            for (xi, &ai) in x.iter_mut().zip(attn_out.iter()) {
                *xi += ai;
            }

            let h2 = block.ln2.forward(&x);
            let mut hidden = block.fc1.forward(&h2);
            for val in &mut hidden {
                *val = gelu_tanh(*val);
            }
            let mlp_out = block.fc2.forward(&hidden);
            for (xi, &mi) in x.iter_mut().zip(mlp_out.iter()) {
                *xi += mi;
            }
        }

        let final_h = self.ln_f.forward(&x);
        self.lm_head.forward(&final_h)
    }

    /// Greedily decode a latent vector `z` into discrete body token IDs under [`StackMaskState`].
    pub fn decode_tokens_with_params(&self, z: &[f32], num_params: usize) -> Result<Vec<usize>> {
        self.decode_tokens_with_advantage(z, num_params, self.adv_embed.is_some())
    }

    /// Greedily decode `z` with explicit low (`false`) or high (`true`) advantage conditioning.
    pub fn decode_tokens_with_advantage(
        &self,
        z: &[f32],
        num_params: usize,
        high_advantage: bool,
    ) -> Result<Vec<usize>> {
        ensure!(
            z.len() == self.cfg.z_dim,
            "expected z.len() == {}, got {}",
            self.cfg.z_dim,
            z.len()
        );
        ensure!(
            z.iter().all(|v| v.is_finite()),
            "latent vector z contains non-finite values"
        );
        ensure!(
            num_params <= self.cfg.max_params,
            "num_params ({num_params}) exceeds model max_params ({})",
            self.cfg.max_params
        );

        let mut k_cache = vec![Vec::new(); self.cfg.n_layers];
        let mut v_cache = vec![Vec::new(); self.cfg.n_layers];

        let z_eff = self.apply_advantage(z, high_advantage);
        // Position 0: latent condition token (updates KV cache only).
        let z_emb = self.z_prefix_embedding(&z_eff, num_params);
        let _ = self.step_logits(z_emb, &mut k_cache, &mut v_cache);

        let mut mask_state = StackMaskState::new(num_params, self.cfg.max_seq_len)
            .context("initialize StackMaskState")?;
        let mut prev_tok = BOS_ID;
        let mut body_tokens = Vec::with_capacity(self.cfg.max_seq_len);

        for step in 0..self.cfg.max_seq_len {
            let pos = step + 1;
            let x = self.token_embedding(prev_tok, pos);
            let logits = self.step_logits(x, &mut k_cache, &mut v_cache);
            let mask = mask_state.valid_mask();

            let mut best_id: Option<usize> = None;
            let mut best_score = f32::NEG_INFINITY;
            for (id, (&logit, &allowed)) in logits.iter().zip(mask.iter()).enumerate() {
                if allowed && logit > best_score {
                    best_score = logit;
                    best_id = Some(id);
                }
            }
            let Some(chosen) = best_id else {
                bail!("StackMaskState produced no valid token at step {step}");
            };
            body_tokens.push(chosen);
            let done = mask_state.step(chosen)?;
            if done {
                break;
            }
            prev_tok = chosen;
        }

        ensure!(
            body_tokens.last().copied() == Some(RETURN_ID),
            "decoded token sequence did not terminate with `return`"
        );
        Ok(body_tokens)
    }

    /// Sequential Monte Carlo (SMC) particle decoding under [`StackMaskState`].
    ///
    /// Maintains `num_particles` trajectories with KV caches, reweighting by the exact
    /// unmasked vs. proposal log-probability ratio `log p_model(tok) - log q_temp(tok)`
    /// (reducing to `log Z_t` when `temperature == 1.0`) and systematically resampling
    /// whenever `ESS < num_particles / 2`. Returns deduplicated `(tokens, weight)` pairs
    /// sorted by posterior weight descending.
    pub fn decode_tokens_smc(
        &self,
        z: &[f32],
        num_params: usize,
        num_particles: usize,
        temperature: f32,
        seed: u64,
    ) -> Result<Vec<(Vec<usize>, f32)>> {
        use std::collections::BTreeMap;

        #[derive(Clone)]
        struct Particle {
            k_cache: Vec<Vec<Vec<f32>>>,
            v_cache: Vec<Vec<Vec<f32>>>,
            mask_state: StackMaskState,
            prev_tok: usize,
            tokens: Vec<usize>,
            log_w: f32,
        }

        ensure!(
            z.len() == self.cfg.z_dim,
            "expected z.len() == {}, got {}",
            self.cfg.z_dim,
            z.len()
        );
        ensure!(
            z.iter().all(|v| v.is_finite()),
            "latent vector z contains non-finite values"
        );
        ensure!(
            num_params <= self.cfg.max_params,
            "num_params ({num_params}) exceeds model max_params ({})",
            self.cfg.max_params
        );

        let n = num_particles.max(1);
        let temp = temperature.max(1e-3);

        let z_eff = self.apply_advantage(z, self.adv_embed.is_some());
        let mut base_k = vec![Vec::new(); self.cfg.n_layers];
        let mut base_v = vec![Vec::new(); self.cfg.n_layers];
        let z_emb = self.z_prefix_embedding(&z_eff, num_params);
        let _ = self.step_logits(z_emb, &mut base_k, &mut base_v);

        let base_mask = StackMaskState::new(num_params, self.cfg.max_seq_len)
            .context("initialize StackMaskState")?;
        let mut particles = vec![
            Particle {
                k_cache: base_k,
                v_cache: base_v,
                mask_state: base_mask,
                prev_tok: BOS_ID,
                tokens: Vec::with_capacity(self.cfg.max_seq_len),
                log_w: 0.0,
            };
            n
        ];

        let mut rng_state = seed ^ 0x9E37_79B9_7F4A_7C15;
        let mut next_unit = || -> f32 {
            rng_state = rng_state.wrapping_add(0x9E37_79B9_7F4A_7C15);
            let mut x = rng_state;
            x = (x ^ (x >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
            x = (x ^ (x >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
            x ^= x >> 31;
            ((x >> 40) as f32) / ((1u32 << 24) as f32)
        };

        for step in 0..self.cfg.max_seq_len {
            if particles.iter().all(|p| p.mask_state.is_finished()) {
                break;
            }
            let pos = step + 1;

            for p in &mut particles {
                if p.mask_state.is_finished() {
                    continue;
                }
                let x = self.token_embedding(p.prev_tok, pos);
                let logits = self.step_logits(x, &mut p.k_cache, &mut p.v_cache);
                let mask = p.mask_state.valid_mask();

                let model_lp = log_softmax(&logits);
                let mut valid_ids = Vec::new();
                let mut scaled_logits = Vec::new();
                for (id, (&logit, &ok)) in logits.iter().zip(mask.iter()).enumerate() {
                    if ok {
                        valid_ids.push(id);
                        scaled_logits.push(logit / temp);
                    }
                }
                ensure!(
                    !valid_ids.is_empty(),
                    "StackMaskState produced no valid token at step {step}"
                );
                let prop_lp = log_softmax(&scaled_logits);

                // Sample from proposal q_temp over valid tokens.
                let u = next_unit();
                let mut cdf = 0.0f32;
                let mut chosen_pos = valid_ids.len() - 1;
                for (i, &lp) in prop_lp.iter().enumerate() {
                    cdf += lp.exp();
                    if u <= cdf {
                        chosen_pos = i;
                        break;
                    }
                }
                let chosen = valid_ids[chosen_pos];
                p.log_w += model_lp[chosen] - prop_lp[chosen_pos];
                p.tokens.push(chosen);
                p.mask_state.step(chosen)?;
                p.prev_tok = chosen;
            }

            // Systematic resampling when Effective Sample Size (ESS) drops below N / 2.
            if n > 1 && !particles.iter().all(|p| p.mask_state.is_finished()) {
                let norm = normalize_log_weights(particles.iter().map(|p| p.log_w));
                let ess = 1.0 / norm.iter().map(|&w| w * w).sum::<f32>().max(1e-12);
                if ess < (n as f32) * 0.5 {
                    let u0 = next_unit() / (n as f32);
                    let mut resampled = Vec::with_capacity(n);
                    let mut cdf = norm[0];
                    let mut idx = 0usize;
                    for k in 0..n {
                        let target = u0 + (k as f32) / (n as f32);
                        while idx + 1 < n && target > cdf {
                            idx += 1;
                            cdf += norm[idx];
                        }
                        let mut cloned = particles[idx].clone();
                        cloned.log_w = 0.0;
                        resampled.push(cloned);
                    }
                    particles = resampled;
                }
            }
        }

        let norm = normalize_log_weights(particles.iter().map(|p| p.log_w));
        let mut by_seq: BTreeMap<Vec<usize>, f32> = BTreeMap::new();
        for (p, w) in particles.into_iter().zip(norm) {
            ensure!(
                p.tokens.last().copied() == Some(RETURN_ID),
                "SMC particle failed to terminate with `return`"
            );
            *by_seq.entry(p.tokens).or_insert(0.0) += w;
        }
        let mut out: Vec<(Vec<usize>, f32)> = by_seq.into_iter().collect();
        out.sort_by(|a, b| b.1.total_cmp(&a.1));
        Ok(out)
    }

    /// SMC particle decoding returning validated [`Module`]s and normalized weights.
    pub fn decode_z_smc(
        &self,
        z: &[f32],
        num_params: usize,
        num_particles: usize,
        temperature: f32,
        seed: u64,
    ) -> Result<Vec<(Module, f32)>> {
        let weighted = self.decode_tokens_smc(z, num_params, num_particles, temperature, seed)?;
        let mut modules = Vec::with_capacity(weighted.len());
        for (toks, w) in weighted {
            modules.push((decode_tokens(&toks, num_params, "run")?, w));
        }
        Ok(modules)
    }
}

fn log_softmax(logits: &[f32]) -> Vec<f32> {
    let max_l = logits.iter().copied().fold(f32::NEG_INFINITY, f32::max);
    let mut sum_exp = 0.0f32;
    for &l in logits {
        sum_exp += (l - max_l).exp();
    }
    let lse = max_l + sum_exp.ln();
    logits.iter().map(|&l| l - lse).collect()
}

fn normalize_log_weights(log_ws: impl Iterator<Item = f32>) -> Vec<f32> {
    let vals: Vec<f32> = log_ws.collect();
    let max_lw = vals.iter().copied().fold(f32::NEG_INFINITY, f32::max);
    let mut weights: Vec<f32> = vals.iter().map(|&lw| (lw - max_lw).exp()).collect();
    let sum: f32 = weights.iter().sum::<f32>().max(1e-12);
    for w in &mut weights {
        *w /= sum;
    }
    weights
}

impl LatentDecoder for SafetensorsLatentDecoder {
    fn decode_z(&self, z: &[f32]) -> Result<Module> {
        self.decode_z_with_params(z, 2.min(self.cfg.max_params))
    }

    fn decode_z_with_params(&self, z: &[f32], num_params: usize) -> Result<Module> {
        let tokens = self.decode_tokens_with_params(z, num_params)?;
        let module = decode_tokens(&tokens, num_params, "run")?;
        Ok(module)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::safetensors::encode_test_safetensors;
    use std::collections::BTreeMap;

    fn build_synthetic_model_bytes(
        d_model: usize,
        n_heads: usize,
        n_layers: usize,
        d_ff: usize,
        max_seq_len: usize,
    ) -> Vec<u8> {
        let mut meta = BTreeMap::new();
        meta.insert("arch".into(), EXPECTED_ARCH.into());
        meta.insert("z_dim".into(), EMBEDDING_DIM.to_string());
        meta.insert("vocab_size".into(), VOCAB_SIZE.to_string());
        meta.insert("max_seq_len".into(), max_seq_len.to_string());
        meta.insert("d_model".into(), d_model.to_string());
        meta.insert("n_heads".into(), n_heads.to_string());
        meta.insert("n_layers".into(), n_layers.to_string());
        meta.insert("d_ff".into(), d_ff.to_string());
        meta.insert("max_params".into(), MAX_TOKEN_PARAMS.to_string());

        let mut seed: u32 = 0x1234_5678;
        let mut pseudo_rand = |len: usize, scale: f32| -> Vec<f32> {
            let mut v = Vec::with_capacity(len);
            for _ in 0..len {
                seed = seed.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
                let u = ((seed >> 8) as f32) / ((1u32 << 24) as f32);
                v.push((u * 2.0 - 1.0) * scale);
            }
            v
        };

        let mut tensors: Vec<(String, Vec<usize>, Vec<f32>)> = vec![
            (
                "z_proj.weight".into(),
                vec![d_model, EMBEDDING_DIM],
                pseudo_rand(d_model * EMBEDDING_DIM, 0.1),
            ),
            ("z_proj.bias".into(), vec![d_model], vec![0.0; d_model]),
            (
                "param_emb.weight".into(),
                vec![MAX_TOKEN_PARAMS + 1, d_model],
                pseudo_rand((MAX_TOKEN_PARAMS + 1) * d_model, 0.1),
            ),
            ("z_ln.weight".into(), vec![d_model], vec![1.0; d_model]),
            ("z_ln.bias".into(), vec![d_model], vec![0.0; d_model]),
            (
                "tok_emb.weight".into(),
                vec![VOCAB_SIZE, d_model],
                pseudo_rand(VOCAB_SIZE * d_model, 0.1),
            ),
            (
                "pos_emb.weight".into(),
                vec![max_seq_len + 1, d_model],
                pseudo_rand((max_seq_len + 1) * d_model, 0.1),
            ),
        ];

        for i in 0..n_layers {
            tensors.push((
                format!("blocks.{i}.ln1.weight"),
                vec![d_model],
                vec![1.0; d_model],
            ));
            tensors.push((
                format!("blocks.{i}.ln1.bias"),
                vec![d_model],
                vec![0.0; d_model],
            ));
            tensors.push((
                format!("blocks.{i}.qkv.weight"),
                vec![3 * d_model, d_model],
                pseudo_rand(3 * d_model * d_model, 0.1),
            ));
            tensors.push((
                format!("blocks.{i}.qkv.bias"),
                vec![3 * d_model],
                vec![0.0; 3 * d_model],
            ));
            tensors.push((
                format!("blocks.{i}.out_proj.weight"),
                vec![d_model, d_model],
                pseudo_rand(d_model * d_model, 0.1),
            ));
            tensors.push((
                format!("blocks.{i}.out_proj.bias"),
                vec![d_model],
                vec![0.0; d_model],
            ));
            tensors.push((
                format!("blocks.{i}.ln2.weight"),
                vec![d_model],
                vec![1.0; d_model],
            ));
            tensors.push((
                format!("blocks.{i}.ln2.bias"),
                vec![d_model],
                vec![0.0; d_model],
            ));
            tensors.push((
                format!("blocks.{i}.fc1.weight"),
                vec![d_ff, d_model],
                pseudo_rand(d_ff * d_model, 0.1),
            ));
            tensors.push((format!("blocks.{i}.fc1.bias"), vec![d_ff], vec![0.0; d_ff]));
            tensors.push((
                format!("blocks.{i}.fc2.weight"),
                vec![d_model, d_ff],
                pseudo_rand(d_model * d_ff, 0.1),
            ));
            tensors.push((
                format!("blocks.{i}.fc2.bias"),
                vec![d_model],
                vec![0.0; d_model],
            ));
        }

        tensors.push(("ln_f.weight".into(), vec![d_model], vec![1.0; d_model]));
        tensors.push(("ln_f.bias".into(), vec![d_model], vec![0.0; d_model]));
        tensors.push((
            "lm_head.weight".into(),
            vec![VOCAB_SIZE, d_model],
            pseudo_rand(VOCAB_SIZE * d_model, 0.1),
        ));
        tensors.push((
            "lm_head.bias".into(),
            vec![VOCAB_SIZE],
            vec![0.0; VOCAB_SIZE],
        ));

        let refs: Vec<(&str, Vec<usize>, Vec<f32>)> = tensors
            .iter()
            .map(|(n, s, v)| (n.as_str(), s.clone(), v.clone()))
            .collect();
        encode_test_safetensors(&meta, &refs)
    }

    #[test]
    fn random_z_decodes_to_100pct_valid_modules_under_stack_mask() {
        let bytes = build_synthetic_model_bytes(16, 2, 2, 32, 16);
        let dec = SafetensorsLatentDecoder::from_bytes(&bytes).expect("load synthetic safetensors");

        for i in 0..50 {
            let num_params = i % 3;
            let z: Vec<f32> = (0..EMBEDDING_DIM)
                .map(|j| (((i * 31 + j * 17) % 200) as f32 - 100.0) / 100.0)
                .collect();
            let module = dec
                .decode_z_with_params(&z, num_params)
                .expect("masked decode must always produce valid module");
            vc_ir::validate_module(&module).expect("validate decoded module");
            assert_eq!(module.func.sig.params.len(), num_params);
        }
    }

    #[test]
    fn rejects_invalid_z_and_bad_num_params() {
        let bytes = build_synthetic_model_bytes(16, 2, 1, 32, 8);
        let dec = SafetensorsLatentDecoder::from_bytes(&bytes).unwrap();
        assert!(dec.decode_z_with_params(&[0.0; 4], 2).is_err());
        let mut nan_z = vec![0.0f32; EMBEDDING_DIM];
        nan_z[0] = f32::NAN;
        assert!(dec.decode_z_with_params(&nan_z, 2).is_err());
        assert!(dec
            .decode_z_with_params(&vec![0.0; EMBEDDING_DIM], MAX_TOKEN_PARAMS + 1)
            .is_err());
    }

    #[test]
    fn smc_particle_decoding_yields_valid_diverse_modules() {
        let bytes = build_synthetic_model_bytes(16, 2, 2, 32, 16);
        let dec = SafetensorsLatentDecoder::from_bytes(&bytes).unwrap();
        let z: Vec<f32> = (0..EMBEDDING_DIM)
            .map(|j| ((j % 19) as f32 - 9.0) * 0.1)
            .collect();

        let out_a = dec.decode_tokens_smc(&z, 2, 24, 1.0, 42).unwrap();
        let out_b = dec.decode_tokens_smc(&z, 2, 24, 1.0, 42).unwrap();
        assert_eq!(out_a, out_b, "fixed seed must be deterministic");
        assert!(out_a.len() >= 2, "expected multiple distinct particles");
        let w_sum: f32 = out_a.iter().map(|(_, w)| *w).sum();
        assert!((w_sum - 1.0).abs() < 1e-4, "weights sum to 1 (got {w_sum})");

        let mods = dec.decode_z_smc(&z, 2, 16, 1.0, 7).unwrap();
        for (m, _) in mods {
            vc_ir::validate_module(&m).expect("every SMC particle validates");
        }
    }
}
