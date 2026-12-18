//! Pure-Rust causal Transformer decoder (`latent_program_transformer_v1`) loaded from
//! `.safetensors` weights and paired with [`vc_ir::tokens::StackMaskState`] for 100%-valid
//! autoregressive Program IR generation.

use crate::decoder::{LatentDecoder, EMBEDDING_DIM};
use crate::prng::SplitMix64;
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
    pub max_part_tokens: usize,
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

        let max_part_tokens = meta
            .get("max_part_tokens")
            .map(|raw| {
                raw.parse::<usize>().with_context(|| {
                    format!("invalid integer in metadata `max_part_tokens`: `{raw}`")
                })
            })
            .transpose()?
            .unwrap_or(0);

        let cfg = Self {
            z_dim: parse_usize("z_dim")?,
            vocab_size: parse_usize("vocab_size")?,
            max_seq_len: parse_usize("max_seq_len")?,
            d_model: parse_usize("d_model")?,
            n_heads: parse_usize("n_heads")?,
            n_layers: parse_usize("n_layers")?,
            d_ff: parse_usize("d_ff")?,
            max_params: parse_usize("max_params")?,
            max_part_tokens,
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
        let mut out = vec![0.0f32; self.out_features];
        self.forward_into(x, &mut out);
        out
    }

    #[inline]
    fn dot_row_4acc(row: &[f32], bias: f32, x: &[f32]) -> f32 {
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
        let mut acc = bias + (s0 + s1) + (s2 + s3);
        for (&w, &xi) in r_rem.iter().zip(x_rem.iter()) {
            acc += w * xi;
        }
        acc
    }

    pub(crate) fn forward_into(&self, x: &[f32], out: &mut [f32]) {
        debug_assert_eq!(x.len(), self.in_features);
        debug_assert_eq!(out.len(), self.out_features);
        let in_f = self.in_features;
        let row_blocks = self.out_features / 4;
        for rb in 0..row_blocks {
            let base = rb * 4;
            let r0 = &self.weight[base * in_f..(base + 1) * in_f];
            let r1 = &self.weight[(base + 1) * in_f..(base + 2) * in_f];
            let r2 = &self.weight[(base + 2) * in_f..(base + 3) * in_f];
            let r3 = &self.weight[(base + 3) * in_f..(base + 4) * in_f];
            let mut s0 = [0.0f32; 4];
            let mut s1 = [0.0f32; 4];
            let (xc, xr) = x.as_chunks::<4>();
            let (r0c, r0r) = r0.as_chunks::<4>();
            let (r1c, r1r) = r1.as_chunks::<4>();
            let (r2c, r2r) = r2.as_chunks::<4>();
            let (r3c, r3r) = r3.as_chunks::<4>();
            for (i, xv) in xc.iter().enumerate() {
                let c0 = r0c[i];
                let c1 = r1c[i];
                let c2 = r2c[i];
                let c3 = r3c[i];
                s0[0] += c0[0] * xv[0] + c0[1] * xv[1];
                s1[0] += c0[2] * xv[2] + c0[3] * xv[3];
                s0[1] += c1[0] * xv[0] + c1[1] * xv[1];
                s1[1] += c1[2] * xv[2] + c1[3] * xv[3];
                s0[2] += c2[0] * xv[0] + c2[1] * xv[1];
                s1[2] += c2[2] * xv[2] + c2[3] * xv[3];
                s0[3] += c3[0] * xv[0] + c3[1] * xv[1];
                s1[3] += c3[2] * xv[2] + c3[3] * xv[3];
            }
            for o in 0..4 {
                let mut acc = self.bias[base + o] + s0[o] + s1[o];
                let rr = [r0r, r1r, r2r, r3r][o];
                for (&w, &xi) in rr.iter().zip(xr.iter()) {
                    acc += w * xi;
                }
                out[base + o] = acc;
            }
        }
        let tail_start = row_blocks * 4;
        for (o, (row, &b)) in self.weight[tail_start * in_f..]
            .chunks_exact(in_f)
            .zip(self.bias[tail_start..].iter())
            .enumerate()
        {
            out[tail_start + o] = Self::dot_row_4acc(row, b, x);
        }
    }

    #[inline]
    fn accumulate_tile<const K: usize>(&self, xs_tile: &[f32], outs_tile: &mut [f32]) {
        let in_f = self.in_features;
        let out_f = self.out_features;
        debug_assert_eq!(xs_tile.len(), K * in_f);
        debug_assert_eq!(outs_tile.len(), K * out_f);
        let x_rows: [&[f32]; K] = std::array::from_fn(|k| &xs_tile[k * in_f..(k + 1) * in_f]);
        let (xc, xr): ([&[[f32; 4]]; K], [&[f32]; K]) = {
            let mut cs: [&[[f32; 4]]; K] = [&[]; K];
            let mut rs: [&[f32]; K] = [&[]; K];
            for k in 0..K {
                let (c, r) = x_rows[k].as_chunks::<4>();
                cs[k] = c;
                rs[k] = r;
            }
            (cs, rs)
        };

        for (o, (row, &b)) in self
            .weight
            .chunks_exact(in_f)
            .zip(self.bias.iter())
            .enumerate()
        {
            let mut s0 = [0.0f32; K];
            let mut s1 = [0.0f32; K];
            let (rc, rr) = row.as_chunks::<4>();
            for (i, &w4) in rc.iter().enumerate() {
                for k in 0..K {
                    let xv = xc[k][i];
                    s0[k] += w4[0] * xv[0] + w4[1] * xv[1];
                    s1[k] += w4[2] * xv[2] + w4[3] * xv[3];
                }
            }
            for k in 0..K {
                let mut acc = b + s0[k] + s1[k];
                for (&w, &xi) in rr.iter().zip(xr[k].iter()) {
                    acc += w * xi;
                }
                outs_tile[k * out_f + o] = acc;
            }
        }
    }

    /// Multiply `[batch, in_features]` rows against weights into `[batch, out_features]`,
    /// tiling across `batch` in chunks of 8/4/2/1 to reuse each weight row across L1 registers.
    pub(crate) fn forward_batch_into(&self, xs: &[f32], batch: usize, outs: &mut [f32]) {
        if batch == 0 {
            return;
        }
        if batch == 1 {
            self.forward_into(&xs[..self.in_features], &mut outs[..self.out_features]);
            return;
        }
        let in_f = self.in_features;
        let out_f = self.out_features;
        debug_assert_eq!(xs.len(), batch * in_f);
        debug_assert_eq!(outs.len(), batch * out_f);

        let mut b = 0usize;
        while b + 8 <= batch {
            self.accumulate_tile::<8>(
                &xs[b * in_f..(b + 8) * in_f],
                &mut outs[b * out_f..(b + 8) * out_f],
            );
            b += 8;
        }
        while b + 4 <= batch {
            self.accumulate_tile::<4>(
                &xs[b * in_f..(b + 4) * in_f],
                &mut outs[b * out_f..(b + 4) * out_f],
            );
            b += 4;
        }
        while b + 2 <= batch {
            self.accumulate_tile::<2>(
                &xs[b * in_f..(b + 2) * in_f],
                &mut outs[b * out_f..(b + 2) * out_f],
            );
            b += 2;
        }
        if b < batch {
            self.forward_into(
                &xs[b * in_f..(b + 1) * in_f],
                &mut outs[b * out_f..(b + 1) * out_f],
            );
        }
    }
}

/// Compute Root-Mean-Square (`sqrt(mean(x_i^2))`) of a slice.
pub(crate) fn rms_f32(slice: &[f32]) -> f32 {
    if slice.is_empty() {
        return 0.0;
    }
    let sum_sq: f32 = slice.iter().map(|&v| v * v).sum();
    (sum_sq / (slice.len() as f32)).sqrt()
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

    fn perturb_slice(slice: &[f32], scale: f32, rng: &mut SplitMix64) -> Vec<f32> {
        let rms = rms_f32(slice);
        if scale <= 0.0 || rms <= 0.0 {
            return slice.to_vec();
        }
        let sigma = scale * rms;
        let mut out = Vec::with_capacity(slice.len());
        let mut i = 0usize;
        while i < slice.len() {
            let (n0, n1) = rng.next_norm_pair();
            out.push(slice[i] + sigma * n0);
            if i + 1 < slice.len() {
                out.push(slice[i + 1] + sigma * n1);
            }
            i += 2;
        }
        out
    }

    /// Sample an RMS-scaled isotropic Gaussian perturbation (`W + scale * RMS(W) * eps`).
    pub(crate) fn perturbed(&self, scale: f32, rng: &mut SplitMix64) -> Self {
        if scale <= 0.0 {
            return self.clone();
        }
        Self {
            dim: self.dim,
            weight: Self::perturb_slice(&self.weight, scale, rng),
            bias: Self::perturb_slice(&self.bias, scale, rng),
        }
    }

    pub(crate) fn forward(&self, x: &[f32]) -> Vec<f32> {
        let mut out = vec![0.0f32; self.dim];
        self.forward_into(x, &mut out);
        out
    }

    pub(crate) fn forward_into(&self, x: &[f32], out: &mut [f32]) {
        debug_assert_eq!(x.len(), self.dim);
        debug_assert_eq!(out.len(), self.dim);
        let n = self.dim as f32;
        let mean = x.iter().sum::<f32>() / n;
        let var = x.iter().map(|&v| (v - mean) * (v - mean)).sum::<f32>() / n;
        let inv_std = 1.0 / (var + LN_EPS).sqrt();
        for (((&xi, &w), &b), dst) in x
            .iter()
            .zip(self.weight.iter())
            .zip(self.bias.iter())
            .zip(out.iter_mut())
        {
            *dst = (xi - mean) * inv_std * w + b;
        }
    }
}

/// Contiguous preallocated KV cache across `[layer][seq_pos][d_model]`.
#[derive(Clone)]
pub(crate) struct FlatKvCache {
    k: Vec<f32>,
    v: Vec<f32>,
    lens: Vec<usize>,
    max_steps: usize,
    d_model: usize,
}

impl FlatKvCache {
    pub(crate) fn new(n_layers: usize, max_steps: usize, d_model: usize) -> Self {
        let total = n_layers * max_steps * d_model;
        Self {
            k: vec![0.0f32; total],
            v: vec![0.0f32; total],
            lens: vec![0usize; n_layers],
            max_steps,
            d_model,
        }
    }

    pub(crate) fn push_and_slices(&mut self, layer: usize, k_src: &[f32], v_src: &[f32]) -> usize {
        let t = self.lens[layer];
        debug_assert!(t < self.max_steps);
        let base = (layer * self.max_steps + t) * self.d_model;
        self.k[base..base + self.d_model].copy_from_slice(k_src);
        self.v[base..base + self.d_model].copy_from_slice(v_src);
        self.lens[layer] = t + 1;
        t + 1
    }

    pub(crate) fn layer_k(&self, layer: usize, t_len: usize) -> &[f32] {
        let start = layer * self.max_steps * self.d_model;
        &self.k[start..start + t_len * self.d_model]
    }

    pub(crate) fn layer_v(&self, layer: usize, t_len: usize) -> &[f32] {
        let start = layer * self.max_steps * self.d_model;
        &self.v[start..start + t_len * self.d_model]
    }

    pub(crate) fn current_len(&self) -> usize {
        self.lens.first().copied().unwrap_or(0)
    }

    pub(crate) fn copy_from_prefix(&mut self, src: &Self) {
        debug_assert_eq!(self.lens.len(), src.lens.len());
        debug_assert_eq!(self.d_model, src.d_model);
        for (layer, &t_len) in src.lens.iter().enumerate() {
            let copy_len = t_len.min(self.max_steps);
            let n_floats = copy_len * self.d_model;
            let dst_start = layer * self.max_steps * self.d_model;
            let src_start = layer * src.max_steps * src.d_model;
            self.k[dst_start..dst_start + n_floats]
                .copy_from_slice(&src.k[src_start..src_start + n_floats]);
            self.v[dst_start..dst_start + n_floats]
                .copy_from_slice(&src.v[src_start..src_start + n_floats]);
            self.lens[layer] = copy_len;
        }
    }

    pub(crate) fn push_step_all_layers(&mut self, step_k: &[f32], step_v: &[f32]) {
        let d = self.d_model;
        for (layer, len_slot) in self.lens.iter_mut().enumerate() {
            let t = *len_slot;
            debug_assert!(t < self.max_steps);
            let dst = (layer * self.max_steps + t) * d;
            let src = layer * d;
            self.k[dst..dst + d].copy_from_slice(&step_k[src..src + d]);
            self.v[dst..dst + d].copy_from_slice(&step_v[src..src + d]);
            *len_slot = t + 1;
        }
    }

    pub(crate) fn read_step_all_layers(
        &self,
        step_idx: usize,
        step_k_out: &mut [f32],
        step_v_out: &mut [f32],
    ) {
        let d = self.d_model;
        for layer in 0..self.lens.len() {
            debug_assert!(step_idx < self.lens[layer]);
            let src = (layer * self.max_steps + step_idx) * d;
            let dst = layer * d;
            step_k_out[dst..dst + d].copy_from_slice(&self.k[src..src + d]);
            step_v_out[dst..dst + d].copy_from_slice(&self.v[src..src + d]);
        }
    }
}

/// Preallocated activation workspace reused across all token decode steps.
pub(crate) struct StepScratch {
    pub(crate) x: Vec<f32>,
    pub(crate) h1: Vec<f32>,
    pub(crate) qkv: Vec<f32>,
    pub(crate) attn_cat: Vec<f32>,
    pub(crate) scores: Vec<f32>,
    pub(crate) proj: Vec<f32>,
    pub(crate) h2: Vec<f32>,
    pub(crate) hidden: Vec<f32>,
    pub(crate) logits: Vec<f32>,
    pub(crate) model_lp: Vec<f32>,
}

impl StepScratch {
    pub(crate) fn new_with_dims(
        d_model: usize,
        d_ff: usize,
        vocab_size: usize,
        max_steps: usize,
    ) -> Self {
        Self {
            x: vec![0.0f32; d_model],
            h1: vec![0.0f32; d_model],
            qkv: vec![0.0f32; d_model * 3],
            attn_cat: vec![0.0f32; d_model],
            scores: Vec::with_capacity(max_steps),
            proj: vec![0.0f32; d_model],
            h2: vec![0.0f32; d_model],
            hidden: vec![0.0f32; d_ff],
            logits: vec![0.0f32; vocab_size],
            model_lp: vec![0.0f32; vocab_size],
        }
    }

    fn new(cfg: &TransformerConfig, max_steps: usize) -> Self {
        Self::new_with_dims(cfg.d_model, cfg.d_ff, cfg.vocab_size, max_steps)
    }
}

#[derive(Clone, Debug)]
pub(crate) struct TransformerBlock {
    pub(crate) ln1: LayerNorm,
    pub(crate) qkv: Linear,
    pub(crate) out_proj: Linear,
    pub(crate) ln2: LayerNorm,
    pub(crate) fc1: Linear,
    pub(crate) fc2: Linear,
}

impl TransformerBlock {
    pub(crate) fn load_block(
        st: &SafeTensors,
        idx: usize,
        d_model: usize,
        d_ff: usize,
    ) -> Result<Self> {
        let p = format!("blocks.{idx}");
        Ok(Self {
            ln1: LayerNorm::load(st, &format!("{p}.ln1"), d_model)?,
            qkv: Linear::load(st, &format!("{p}.qkv"), 3 * d_model, d_model)?,
            out_proj: Linear::load(st, &format!("{p}.out_proj"), d_model, d_model)?,
            ln2: LayerNorm::load(st, &format!("{p}.ln2"), d_model)?,
            fc1: Linear::load(st, &format!("{p}.fc1"), d_ff, d_model)?,
            fc2: Linear::load(st, &format!("{p}.fc2"), d_model, d_ff)?,
        })
    }

    fn load(st: &SafeTensors, idx: usize, cfg: &TransformerConfig) -> Result<Self> {
        Self::load_block(st, idx, cfg.d_model, cfg.d_ff)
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
    part_proj: Option<Linear>,
    part_ln: Option<LayerNorm>,
    param_emb: Vec<f32>, // [(max_params + 1) * d_model]
    z_ln: LayerNorm,
    tok_emb: Vec<f32>, // [vocab_size * d_model]
    pos_emb: Vec<f32>, // [(max_seq_len + 1 + max_part_tokens) * d_model]
    blocks: Vec<TransformerBlock>,
    ln_f: LayerNorm,
    lm_head: Linear,
    adv_embed: Option<Vec<f32>>, // optional [2 * z_dim] advantage conditioning
}

/// Parameter-efficient Norm-Layer Weight-Space Sampling overrides (`arXiv:2612.27227`).
///
/// Copies only normalization affine weights (~11 KB) while sharing all projection and
/// embedding matrices read-only across perturbed top-1 trajectories.
#[derive(Clone, Debug)]
pub(crate) struct TransformerNormOverrides {
    pub(crate) z_ln: LayerNorm,
    pub(crate) part_ln: Option<LayerNorm>,
    pub(crate) block_lns: Vec<(LayerNorm, LayerNorm)>,
    pub(crate) ln_f: LayerNorm,
}

impl TransformerNormOverrides {
    pub(crate) fn sample(
        z_ln: &LayerNorm,
        part_ln: Option<&LayerNorm>,
        blocks: &[TransformerBlock],
        ln_f: &LayerNorm,
        scale: f32,
        rng: &mut SplitMix64,
    ) -> Self {
        Self {
            z_ln: z_ln.perturbed(scale, rng),
            part_ln: part_ln.map(|ln| ln.perturbed(scale, rng)),
            block_lns: blocks
                .iter()
                .map(|b| (b.ln1.perturbed(scale, rng), b.ln2.perturbed(scale, rng)))
                .collect(),
            ln_f: ln_f.perturbed(scale, rng),
        }
    }
}

/// Run one zero-allocation causal transformer step through `blocks` + `ln_f` into `scratch.h1`.
#[allow(clippy::too_many_arguments)]
pub(crate) fn transformer_step_hidden_into(
    blocks: &[TransformerBlock],
    ln_f: &LayerNorm,
    d_model: usize,
    n_heads: usize,
    scratch: &mut StepScratch,
    kv: &mut FlatKvCache,
) {
    transformer_step_hidden_with_norms_into(blocks, ln_f, d_model, n_heads, scratch, kv, None);
}

/// Zero-allocation causal transformer step with optional Norm-Layer WSS overrides.
#[allow(clippy::too_many_arguments)]
pub(crate) fn transformer_step_hidden_with_norms_into(
    blocks: &[TransformerBlock],
    ln_f: &LayerNorm,
    d_model: usize,
    n_heads: usize,
    scratch: &mut StepScratch,
    kv: &mut FlatKvCache,
    norm_overrides: Option<&TransformerNormOverrides>,
) {
    let d = d_model;
    let h = n_heads;
    let hd = d / h;
    let scale = 1.0 / (hd as f32).sqrt();

    for (layer_idx, block) in blocks.iter().enumerate() {
        let ln1 = norm_overrides
            .and_then(|o| o.block_lns.get(layer_idx).map(|pair| &pair.0))
            .unwrap_or(&block.ln1);
        let ln2 = norm_overrides
            .and_then(|o| o.block_lns.get(layer_idx).map(|pair| &pair.1))
            .unwrap_or(&block.ln2);
        ln1.forward_into(&scratch.x, &mut scratch.h1);
        block.qkv.forward_into(&scratch.h1, &mut scratch.qkv);
        let q = &scratch.qkv[0..d];
        let k = &scratch.qkv[d..2 * d];
        let v = &scratch.qkv[2 * d..3 * d];

        let t_len = kv.push_and_slices(layer_idx, k, v);
        let k_all = kv.layer_k(layer_idx, t_len);
        let v_all = kv.layer_v(layer_idx, t_len);
        scratch.attn_cat.fill(0.0);

        for head in 0..h {
            let off = head * hd;
            let q_h = &q[off..off + hd];
            scratch.scores.clear();
            let mut max_score = f32::NEG_INFINITY;
            for kt in k_all.chunks_exact(d) {
                let k_h = &kt[off..off + hd];
                let mut dot = 0.0f32;
                for j in 0..hd {
                    dot += q_h[j] * k_h[j];
                }
                let s = dot * scale;
                if s > max_score {
                    max_score = s;
                }
                scratch.scores.push(s);
            }

            let mut exp_sum = 0.0f32;
            for s in &mut scratch.scores {
                let e = (*s - max_score).exp();
                *s = e;
                exp_sum += e;
            }
            let inv_sum = 1.0 / exp_sum;
            for (&w, vt) in scratch.scores.iter().zip(v_all.chunks_exact(d)) {
                let p = w * inv_sum;
                let v_h = &vt[off..off + hd];
                for j in 0..hd {
                    scratch.attn_cat[off + j] += p * v_h[j];
                }
            }
        }

        block
            .out_proj
            .forward_into(&scratch.attn_cat, &mut scratch.proj);
        for (xi, &ai) in scratch.x.iter_mut().zip(scratch.proj.iter()) {
            *xi += ai;
        }

        ln2.forward_into(&scratch.x, &mut scratch.h2);
        block.fc1.forward_into(&scratch.h2, &mut scratch.hidden);
        for val in &mut scratch.hidden {
            *val = gelu_tanh(*val);
        }
        block.fc2.forward_into(&scratch.hidden, &mut scratch.proj);
        for (xi, &mi) in scratch.x.iter_mut().zip(scratch.proj.iter()) {
            *xi += mi;
        }
    }

    let out_ln = norm_overrides.map_or(ln_f, |o| &o.ln_f);
    out_ln.forward_into(&scratch.x, &mut scratch.h1);
}

/// Zero-allocation causal transformer step with optional Norm-Layer WSS overrides.
#[allow(clippy::too_many_arguments)]
pub(crate) fn transformer_step_logits_with_norms_into(
    blocks: &[TransformerBlock],
    ln_f: &LayerNorm,
    lm_head: &Linear,
    d_model: usize,
    n_heads: usize,
    scratch: &mut StepScratch,
    kv: &mut FlatKvCache,
    norm_overrides: Option<&TransformerNormOverrides>,
) {
    transformer_step_hidden_with_norms_into(
        blocks,
        ln_f,
        d_model,
        n_heads,
        scratch,
        kv,
        norm_overrides,
    );
    lm_head.forward_into(&scratch.h1, &mut scratch.logits);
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
        let pos_emb = st.tensor_f32(
            "pos_emb.weight",
            &[cfg.max_seq_len + 1 + cfg.max_part_tokens, d],
        )?;

        let (part_proj, part_ln) = if st.contains("part_proj.weight") {
            ensure!(
                cfg.max_part_tokens > 0,
                "part_proj.weight present but `max_part_tokens` metadata is missing or zero"
            );
            (
                Some(Linear::load(st, "part_proj", d, cfg.z_dim)?),
                Some(LayerNorm::load(st, "part_ln", d)?),
            )
        } else {
            (None, None)
        };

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
            part_proj,
            part_ln,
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

    pub fn has_part_prefix(&self) -> bool {
        self.part_proj.is_some() && self.part_ln.is_some()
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

    fn fill_z_prefix_embedding_with_norms(
        &self,
        z: &[f32],
        num_params: usize,
        scratch: &mut StepScratch,
        norm_overrides: Option<&TransformerNormOverrides>,
    ) {
        self.z_proj.forward_into(z, &mut scratch.proj);
        let p_emb = self.embedding_row(&self.param_emb, num_params);
        for (h, &pe) in scratch.proj.iter_mut().zip(p_emb.iter()) {
            *h += pe;
        }
        let z_ln = norm_overrides.map_or(&self.z_ln, |o| &o.z_ln);
        z_ln.forward_into(&scratch.proj, &mut scratch.x);
        let pos0 = self.embedding_row(&self.pos_emb, 0);
        for (dst, &pe) in scratch.x.iter_mut().zip(pos0.iter()) {
            *dst += pe;
        }
    }

    fn fill_token_embedding(&self, tok_id: usize, pos: usize, x: &mut [f32]) {
        let tok = self.embedding_row(&self.tok_emb, tok_id);
        let pe = self.embedding_row(&self.pos_emb, pos);
        for ((dst, &tk), &p) in x.iter_mut().zip(tok.iter()).zip(pe.iter()) {
            *dst = tk + p;
        }
    }

    /// Run one zero-allocation incremental KV-cached transformer step into `scratch.logits`.
    fn step_logits_into(&self, scratch: &mut StepScratch, kv: &mut FlatKvCache) {
        transformer_step_logits_with_norms_into(
            &self.blocks,
            &self.ln_f,
            &self.lm_head,
            self.cfg.d_model,
            self.cfg.n_heads,
            scratch,
            kv,
            None,
        );
    }

    fn fill_part_prefix_embedding_with_norms(
        &self,
        part: &[f32],
        pos: usize,
        scratch: &mut StepScratch,
        norm_overrides: Option<&TransformerNormOverrides>,
    ) -> Result<()> {
        let proj = self.part_proj.as_ref().context("missing part_proj")?;
        let ln = norm_overrides
            .and_then(|o| o.part_ln.as_ref())
            .or(self.part_ln.as_ref())
            .context("missing part_ln")?;
        ensure!(
            part.len() == self.cfg.z_dim,
            "part embedding len ({}) != z_dim ({})",
            part.len(),
            self.cfg.z_dim
        );
        proj.forward_into(part, &mut scratch.proj);
        ln.forward_into(&scratch.proj, &mut scratch.x);
        let pe = self.embedding_row(&self.pos_emb, pos);
        for (dst, &p) in scratch.x.iter_mut().zip(pe.iter()) {
            *dst += p;
        }
        Ok(())
    }

    fn prime_prefix_into_kv(
        &self,
        z: &[f32],
        parts: &[&[f32]],
        num_params: usize,
        high_advantage: bool,
        scratch: &mut StepScratch,
        kv: &mut FlatKvCache,
    ) -> Result<()> {
        self.prime_prefix_into_kv_with_norms(
            z,
            parts,
            num_params,
            high_advantage,
            scratch,
            kv,
            None,
        )
    }

    #[allow(clippy::too_many_arguments)]
    fn prime_prefix_into_kv_with_norms(
        &self,
        z: &[f32],
        parts: &[&[f32]],
        num_params: usize,
        high_advantage: bool,
        scratch: &mut StepScratch,
        kv: &mut FlatKvCache,
        norm_overrides: Option<&TransformerNormOverrides>,
    ) -> Result<()> {
        let z_eff = self.apply_advantage(z, high_advantage);
        self.fill_z_prefix_embedding_with_norms(&z_eff, num_params, scratch, norm_overrides);
        transformer_step_logits_with_norms_into(
            &self.blocks,
            &self.ln_f,
            &self.lm_head,
            self.cfg.d_model,
            self.cfg.n_heads,
            scratch,
            kv,
            norm_overrides,
        );

        if self.has_part_prefix() {
            let p_count = parts.len().min(self.cfg.max_part_tokens);
            for (idx, part) in parts.iter().take(p_count).enumerate() {
                self.fill_part_prefix_embedding_with_norms(part, 1 + idx, scratch, norm_overrides)?;
                transformer_step_logits_with_norms_into(
                    &self.blocks,
                    &self.ln_f,
                    &self.lm_head,
                    self.cfg.d_model,
                    self.cfg.n_heads,
                    scratch,
                    kv,
                    norm_overrides,
                );
            }
        }
        Ok(())
    }

    /// Return raw logits for the first body step (`<bos>`) after priming `z` (+ optional `parts`).
    pub fn first_step_logits_with_parts(
        &self,
        z: &[f32],
        parts: &[&[f32]],
        num_params: usize,
    ) -> Result<Vec<f32>> {
        ensure!(
            z.len() == self.cfg.z_dim,
            "expected z.len() == {}, got {}",
            self.cfg.z_dim,
            z.len()
        );
        ensure!(
            num_params <= self.cfg.max_params,
            "num_params ({num_params}) exceeds model max_params ({})",
            self.cfg.max_params
        );
        let p_count = if self.has_part_prefix() {
            parts.len().min(self.cfg.max_part_tokens)
        } else {
            0
        };
        let max_steps = self.cfg.max_seq_len + 1 + p_count;
        let mut scratch = StepScratch::new(&self.cfg, max_steps);
        let mut kv = FlatKvCache::new(self.cfg.n_layers, max_steps, self.cfg.d_model);
        self.prime_prefix_into_kv(
            z,
            parts,
            num_params,
            self.adv_embed.is_some(),
            &mut scratch,
            &mut kv,
        )?;
        let pos0 = 1 + self.cfg.max_part_tokens;
        self.fill_token_embedding(BOS_ID, pos0, &mut scratch.x);
        self.step_logits_into(&mut scratch, &mut kv);
        Ok(scratch.logits)
    }

    /// Greedily decode a latent vector `z` into discrete body token IDs under [`StackMaskState`].
    pub fn decode_tokens_with_params(&self, z: &[f32], num_params: usize) -> Result<Vec<usize>> {
        self.decode_tokens_with_advantage_and_parts(z, &[], num_params, self.adv_embed.is_some())
    }

    /// Greedily decode `(z, parts)` into discrete body token IDs under [`StackMaskState`].
    pub fn decode_tokens_with_parts(
        &self,
        z: &[f32],
        parts: &[&[f32]],
        num_params: usize,
    ) -> Result<Vec<usize>> {
        self.decode_tokens_with_advantage_and_parts(z, parts, num_params, self.adv_embed.is_some())
    }

    /// Greedily decode `z` with explicit low (`false`) or high (`true`) advantage conditioning.
    pub fn decode_tokens_with_advantage(
        &self,
        z: &[f32],
        num_params: usize,
        high_advantage: bool,
    ) -> Result<Vec<usize>> {
        self.decode_tokens_with_advantage_and_parts(z, &[], num_params, high_advantage)
    }

    /// Greedily decode `(z, parts)` with explicit advantage flag.
    pub fn decode_tokens_with_advantage_and_parts(
        &self,
        z: &[f32],
        parts: &[&[f32]],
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

        let p_count = if self.has_part_prefix() {
            parts.len().min(self.cfg.max_part_tokens)
        } else {
            0
        };
        let max_steps = self.cfg.max_seq_len + 1 + p_count;
        let mut scratch = StepScratch::new(&self.cfg, max_steps);
        let mut kv = FlatKvCache::new(self.cfg.n_layers, max_steps, self.cfg.d_model);

        self.prime_prefix_into_kv(z, parts, num_params, high_advantage, &mut scratch, &mut kv)?;

        let mut mask_state = StackMaskState::new(num_params, self.cfg.max_seq_len)
            .context("initialize StackMaskState")?;
        let mut prev_tok = BOS_ID;
        let mut body_tokens = Vec::with_capacity(self.cfg.max_seq_len);
        let tok_pos_base = 1 + self.cfg.max_part_tokens;

        for step in 0..self.cfg.max_seq_len {
            let pos = tok_pos_base + step;
            self.fill_token_embedding(prev_tok, pos, &mut scratch.x);
            self.step_logits_into(&mut scratch, &mut kv);
            let mask = mask_state.valid_mask();

            let mut best_id: Option<usize> = None;
            let mut best_score = f32::NEG_INFINITY;
            for (id, (&logit, &allowed)) in scratch.logits.iter().zip(mask.iter()).enumerate() {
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

    pub fn decode_tokens_smc(
        &self,
        z: &[f32],
        num_params: usize,
        num_particles: usize,
        temperature: f32,
        seed: u64,
    ) -> Result<Vec<(Vec<usize>, f32)>> {
        self.decode_tokens_smc_with_parts(z, &[], num_params, num_particles, temperature, seed)
    }

    /// Sequential Monte Carlo (SMC) particle decoding under [`StackMaskState`] with optional part prefix.
    ///
    /// Maintains `num_particles` trajectories with KV caches, reweighting by the exact
    /// unmasked vs. proposal log-probability ratio `log p_model(tok) - log q_temp(tok)`
    /// (reducing to `log Z_t` when `temperature == 1.0`) and systematically resampling
    /// whenever `ESS < num_particles / 2`. Returns deduplicated `(tokens, weight)` pairs
    /// sorted by posterior weight descending.
    pub fn decode_tokens_smc_with_parts(
        &self,
        z: &[f32],
        parts: &[&[f32]],
        num_params: usize,
        num_particles: usize,
        temperature: f32,
        seed: u64,
    ) -> Result<Vec<(Vec<usize>, f32)>> {
        use std::collections::BTreeMap;

        #[derive(Clone)]
        struct Particle {
            kv: FlatKvCache,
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
        let p_count = if self.has_part_prefix() {
            parts.len().min(self.cfg.max_part_tokens)
        } else {
            0
        };
        let max_steps = self.cfg.max_seq_len + 1 + p_count;
        let mut scratch = StepScratch::new(&self.cfg, max_steps);
        let mut base_kv = FlatKvCache::new(self.cfg.n_layers, max_steps, self.cfg.d_model);

        self.prime_prefix_into_kv(
            z,
            parts,
            num_params,
            self.adv_embed.is_some(),
            &mut scratch,
            &mut base_kv,
        )?;

        let base_mask = StackMaskState::new(num_params, self.cfg.max_seq_len)
            .context("initialize StackMaskState")?;
        let mut particles = vec![
            Particle {
                kv: base_kv,
                mask_state: base_mask,
                prev_tok: BOS_ID,
                tokens: Vec::with_capacity(self.cfg.max_seq_len),
                log_w: 0.0,
            };
            n
        ];

        let mut rng = SplitMix64::from_seed(seed, 0x9E37_79B9_7F4A_7C15);
        let tok_pos_base = 1 + self.cfg.max_part_tokens;

        for step in 0..self.cfg.max_seq_len {
            if particles.iter().all(|p| p.mask_state.is_finished()) {
                break;
            }
            let pos = tok_pos_base + step;

            for p in &mut particles {
                if p.mask_state.is_finished() {
                    continue;
                }
                self.fill_token_embedding(p.prev_tok, pos, &mut scratch.x);
                self.step_logits_into(&mut scratch, &mut p.kv);
                let mask = p.mask_state.valid_mask();

                fill_log_softmax(&scratch.logits, &mut scratch.model_lp);
                let mut valid_ids = Vec::with_capacity(self.cfg.vocab_size);
                let mut scaled_logits = Vec::with_capacity(self.cfg.vocab_size);
                for (id, (&logit, &ok)) in scratch.logits.iter().zip(mask.iter()).enumerate() {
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
                let u = rng.next_unit_f32();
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
                p.log_w += scratch.model_lp[chosen] - prop_lp[chosen_pos];
                p.tokens.push(chosen);
                p.mask_state.step(chosen)?;
                p.prev_tok = chosen;
            }

            // Systematic resampling when Effective Sample Size (ESS) drops below N / 2.
            if n > 1 && !particles.iter().all(|p| p.mask_state.is_finished()) {
                let norm = normalize_log_weights(particles.iter().map(|p| p.log_w));
                let ess = 1.0 / norm.iter().map(|&w| w * w).sum::<f32>().max(1e-12);
                if ess < (n as f32) * 0.5 {
                    let u0 = rng.next_unit_f32() / (n as f32);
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

    fn decode_tokens_greedy_with_norms(
        &self,
        z: &[f32],
        parts: &[&[f32]],
        num_params: usize,
        high_advantage: bool,
        norm_overrides: Option<&TransformerNormOverrides>,
    ) -> Result<(Vec<usize>, f32)> {
        let p_count = if self.has_part_prefix() {
            parts.len().min(self.cfg.max_part_tokens)
        } else {
            0
        };
        let max_steps = self.cfg.max_seq_len + 1 + p_count;
        let mut scratch = StepScratch::new(&self.cfg, max_steps);
        let mut kv = FlatKvCache::new(self.cfg.n_layers, max_steps, self.cfg.d_model);

        self.prime_prefix_into_kv_with_norms(
            z,
            parts,
            num_params,
            high_advantage,
            &mut scratch,
            &mut kv,
            norm_overrides,
        )?;

        let mut mask_state = StackMaskState::new(num_params, self.cfg.max_seq_len)
            .context("initialize StackMaskState")?;
        let mut prev_tok = BOS_ID;
        let mut body_tokens = Vec::with_capacity(self.cfg.max_seq_len);
        let mut logp_sum = 0.0f32;
        let tok_pos_base = 1 + self.cfg.max_part_tokens;

        for step in 0..self.cfg.max_seq_len {
            let pos = tok_pos_base + step;
            self.fill_token_embedding(prev_tok, pos, &mut scratch.x);
            transformer_step_logits_with_norms_into(
                &self.blocks,
                &self.ln_f,
                &self.lm_head,
                self.cfg.d_model,
                self.cfg.n_heads,
                &mut scratch,
                &mut kv,
                norm_overrides,
            );
            let mask = mask_state.valid_mask();

            let mut max_l = f32::NEG_INFINITY;
            let mut best_id: Option<usize> = None;
            let mut best_score = f32::NEG_INFINITY;
            for (id, (&logit, &allowed)) in scratch.logits.iter().zip(mask.iter()).enumerate() {
                if allowed {
                    max_l = max_l.max(logit);
                    if logit > best_score {
                        best_score = logit;
                        best_id = Some(id);
                    }
                }
            }
            let Some(chosen) = best_id else {
                bail!("StackMaskState produced no valid token at step {step}");
            };
            let sum_e: f32 = scratch
                .logits
                .iter()
                .zip(mask.iter())
                .filter(|(_, &allowed)| allowed)
                .map(|(&logit, _)| (logit - max_l).exp())
                .sum();
            logp_sum += best_score - (max_l + sum_e.max(1e-12).ln());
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
        let avg_logp = logp_sum / (body_tokens.len().max(1) as f32);
        Ok((body_tokens, avg_logp))
    }

    /// Parameter-efficient Norm-Layer Weight-Space Sampling (`arXiv:2612.27227`) for `i32_core`.
    ///
    /// Includes unperturbed greedy decoding first, followed by `n_samples` deterministic
    /// normalization-perturbed top-1 trajectories under [`StackMaskState`], deduplicated by token sequence.
    pub fn decode_tokens_wss_with_parts(
        &self,
        z: &[f32],
        parts: &[&[f32]],
        num_params: usize,
        n_samples: usize,
        wss_scale: f32,
        seed: u64,
    ) -> Result<Vec<(Vec<usize>, f32)>> {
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

        let high_adv = self.adv_embed.is_some();
        let mut out: Vec<(Vec<usize>, f32)> = Vec::new();
        if let Ok(greedy) =
            self.decode_tokens_greedy_with_norms(z, parts, num_params, high_adv, None)
        {
            out.push(greedy);
        }

        if n_samples == 0 || wss_scale <= 0.0 {
            return Ok(out);
        }

        for idx in 0..n_samples {
            let sample_seed =
                seed.wrapping_add((idx as u64 + 1).wrapping_mul(0x9E37_79B9_7F4A_7C15));
            let mut rng = SplitMix64::from_seed(sample_seed, 0x5753_5331_2026_0001);
            let overrides = TransformerNormOverrides::sample(
                &self.z_ln,
                self.part_ln.as_ref(),
                &self.blocks,
                &self.ln_f,
                wss_scale,
                &mut rng,
            );
            if let Ok((toks, avg_lp)) = self.decode_tokens_greedy_with_norms(
                z,
                parts,
                num_params,
                high_adv,
                Some(&overrides),
            ) {
                if !out.iter().any(|(existing, _)| existing == &toks) {
                    out.push((toks, avg_lp));
                }
            }
        }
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

    /// Decode `(z, parts)` into a statically validated [`Module`] via greedy decoding.
    pub fn decode_z_with_parts(
        &self,
        z: &[f32],
        parts: &[&[f32]],
        num_params: usize,
    ) -> Result<Module> {
        let tokens = self.decode_tokens_with_parts(z, parts, num_params)?;
        let module = decode_tokens(&tokens, num_params, "run")?;
        Ok(module)
    }

    /// SMC particle decoding with optional part prefix returning validated [`Module`]s.
    pub fn decode_z_smc_with_parts(
        &self,
        z: &[f32],
        parts: &[&[f32]],
        num_params: usize,
        num_particles: usize,
        temperature: f32,
        seed: u64,
    ) -> Result<Vec<(Module, f32)>> {
        let weighted = self.decode_tokens_smc_with_parts(
            z,
            parts,
            num_params,
            num_particles,
            temperature,
            seed,
        )?;
        let mut modules = Vec::with_capacity(weighted.len());
        for (toks, w) in weighted {
            modules.push((decode_tokens(&toks, num_params, "run")?, w));
        }
        Ok(modules)
    }
}

pub(crate) fn fill_log_softmax(logits: &[f32], out: &mut [f32]) {
    let max_l = logits.iter().copied().fold(f32::NEG_INFINITY, f32::max);
    let mut sum_exp = 0.0f32;
    for &l in logits {
        sum_exp += (l - max_l).exp();
    }
    let lse = max_l + sum_exp.ln();
    for (dst, &l) in out.iter_mut().zip(logits.iter()) {
        *dst = l - lse;
    }
}

fn log_softmax(logits: &[f32]) -> Vec<f32> {
    let mut out = vec![0.0f32; logits.len()];
    fill_log_softmax(logits, &mut out);
    out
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

    #[test]
    fn multipart_prefix_decoder_loads_and_decodes_valid_modules() {
        let d_model = 16usize;
        let max_seq_len = 12usize;
        let max_part_tokens = 4usize;
        let mut meta = BTreeMap::new();
        meta.insert("arch".into(), EXPECTED_ARCH.into());
        meta.insert("z_dim".into(), EMBEDDING_DIM.to_string());
        meta.insert("vocab_size".into(), VOCAB_SIZE.to_string());
        meta.insert("max_seq_len".into(), max_seq_len.to_string());
        meta.insert("d_model".into(), d_model.to_string());
        meta.insert("n_heads".into(), "2".into());
        meta.insert("n_layers".into(), "1".into());
        meta.insert("d_ff".into(), "32".into());
        meta.insert("max_params".into(), MAX_TOKEN_PARAMS.to_string());
        meta.insert("max_part_tokens".into(), max_part_tokens.to_string());

        let mut tensors: Vec<(String, Vec<usize>, Vec<f32>)> = vec![
            (
                "z_proj.weight".into(),
                vec![d_model, EMBEDDING_DIM],
                vec![0.02; d_model * EMBEDDING_DIM],
            ),
            ("z_proj.bias".into(), vec![d_model], vec![0.0; d_model]),
            (
                "part_proj.weight".into(),
                vec![d_model, EMBEDDING_DIM],
                vec![0.015; d_model * EMBEDDING_DIM],
            ),
            ("part_proj.bias".into(), vec![d_model], vec![0.0; d_model]),
            ("part_ln.weight".into(), vec![d_model], vec![1.0; d_model]),
            ("part_ln.bias".into(), vec![d_model], vec![0.0; d_model]),
            (
                "param_emb.weight".into(),
                vec![MAX_TOKEN_PARAMS + 1, d_model],
                vec![0.01; (MAX_TOKEN_PARAMS + 1) * d_model],
            ),
            ("z_ln.weight".into(), vec![d_model], vec![1.0; d_model]),
            ("z_ln.bias".into(), vec![d_model], vec![0.0; d_model]),
            (
                "tok_emb.weight".into(),
                vec![VOCAB_SIZE, d_model],
                vec![0.01; VOCAB_SIZE * d_model],
            ),
            (
                "pos_emb.weight".into(),
                vec![max_seq_len + 1 + max_part_tokens, d_model],
                vec![0.01; (max_seq_len + 1 + max_part_tokens) * d_model],
            ),
            (
                "blocks.0.ln1.weight".into(),
                vec![d_model],
                vec![1.0; d_model],
            ),
            (
                "blocks.0.ln1.bias".into(),
                vec![d_model],
                vec![0.0; d_model],
            ),
            (
                "blocks.0.qkv.weight".into(),
                vec![3 * d_model, d_model],
                vec![0.01; 3 * d_model * d_model],
            ),
            (
                "blocks.0.qkv.bias".into(),
                vec![3 * d_model],
                vec![0.0; 3 * d_model],
            ),
            (
                "blocks.0.out_proj.weight".into(),
                vec![d_model, d_model],
                vec![0.01; d_model * d_model],
            ),
            (
                "blocks.0.out_proj.bias".into(),
                vec![d_model],
                vec![0.0; d_model],
            ),
            (
                "blocks.0.ln2.weight".into(),
                vec![d_model],
                vec![1.0; d_model],
            ),
            (
                "blocks.0.ln2.bias".into(),
                vec![d_model],
                vec![0.0; d_model],
            ),
            (
                "blocks.0.fc1.weight".into(),
                vec![32, d_model],
                vec![0.01; 32 * d_model],
            ),
            ("blocks.0.fc1.bias".into(), vec![32], vec![0.0; 32]),
            (
                "blocks.0.fc2.weight".into(),
                vec![d_model, 32],
                vec![0.01; d_model * 32],
            ),
            (
                "blocks.0.fc2.bias".into(),
                vec![d_model],
                vec![0.0; d_model],
            ),
            ("ln_f.weight".into(), vec![d_model], vec![1.0; d_model]),
            ("ln_f.bias".into(), vec![d_model], vec![0.0; d_model]),
            (
                "lm_head.weight".into(),
                vec![VOCAB_SIZE, d_model],
                vec![0.01; VOCAB_SIZE * d_model],
            ),
            (
                "lm_head.bias".into(),
                vec![VOCAB_SIZE],
                vec![0.0; VOCAB_SIZE],
            ),
        ];
        let refs: Vec<(&str, Vec<usize>, Vec<f32>)> = tensors
            .drain(..)
            .map(|(n, s, v)| (Box::leak(n.into_boxed_str()) as &str, s, v))
            .collect();
        let bytes = encode_test_safetensors(&meta, &refs);
        let dec = SafetensorsLatentDecoder::from_bytes(&bytes).unwrap();
        assert!(dec.has_part_prefix());
        let z = vec![0.25f32; EMBEDDING_DIM];
        let p0 = vec![0.1f32; EMBEDDING_DIM];
        let p1 = vec![-0.1f32; EMBEDDING_DIM];
        let m = dec.decode_z_with_parts(&z, &[&p0, &p1], 2).unwrap();
        vc_ir::validate_module(&m).expect("multipart module validates");
        let smc = dec
            .decode_z_smc_with_parts(&z, &[&p0], 2, 4, 1.0, 9)
            .unwrap();
        assert_ne!(smc.len(), 0);
    }

    #[test]
    fn rms_and_wss_i32_decoding_are_valid_and_deterministic() {
        let rms = rms_f32(&[3.0, 4.0]);
        assert!((rms - (12.5f32).sqrt()).abs() < 1e-5);
        assert_eq!(rms_f32(&[]), 0.0);

        let bytes = build_synthetic_model_bytes(16, 2, 2, 32, 16);
        let dec = SafetensorsLatentDecoder::from_bytes(&bytes).unwrap();
        let z = vec![0.2f32; EMBEDDING_DIM];

        let greedy = dec.decode_tokens_with_parts(&z, &[], 2).unwrap();
        let wss_zero = dec
            .decode_tokens_wss_with_parts(&z, &[], 2, 4, 0.0, 77)
            .unwrap();
        assert_eq!(wss_zero.len(), 1);
        assert_eq!(wss_zero[0].0, greedy);

        let w1 = dec
            .decode_tokens_wss_with_parts(&z, &[], 2, 12, 0.12, 77)
            .unwrap();
        let w2 = dec
            .decode_tokens_wss_with_parts(&z, &[], 2, 12, 0.12, 77)
            .unwrap();
        assert_eq!(w1, w2);
        assert!(
            w1.len() >= 2,
            "expected WSS to produce diverse trajectories"
        );
        for (toks, avg_lp) in w1 {
            assert!(avg_lp.is_finite() && avg_lp <= 0.0);
            let m = decode_tokens(&toks, 2, "run").unwrap();
            vc_ir::validate_module(&m).unwrap();
        }
    }
}
