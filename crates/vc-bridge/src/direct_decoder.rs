//! Direct Cross-Attention Latent Wasm Decoder (`direct_latent_decoder_v1`).
//!
//! Decodes variable-length LLM residual hidden states `H ∈ R^{T x d_in}` directly into
//! stack/type-masked WebAssembly token sequences (`vocab_size <= TYPED_VOCAB_SIZE`) without an
//! intermediate `256`-d bottleneck, while preserving `100.0%` structural Wasm validity.

use std::path::Path;

use anyhow::{bail, ensure, Context, Result};
use vc_ir::typed_mask::{TypedStackMaskState, TypedValConfig};
use vc_ir::Module;

use crate::prng::SplitMix64;
use crate::safetensors::SafeTensors;
use crate::transformer::{gelu_tanh, FlatKvCache, LayerNorm, Linear};
use crate::typed_decoder::{
    map_local_by_canon, TYPED_BOS_ID, TYPED_VOCAB_SIZE, TYPED_VOCAB_SIZE_V2, TYPED_VOCAB_SIZE_V3,
    TYPED_VOCAB_SIZE_V4, TYPED_VOCAB_SIZE_V5, TYPED_VOCAB_SIZE_V6, TYPED_VOCAB_SIZE_V7,
    TYPED_VOCAB_SIZE_V8,
};

pub const DIRECT_DECODER_ARCH: &str = "direct_latent_decoder_v1";

pub type DirectDecodedCandidate = (Vec<usize>, Module, f32);
pub type DirectMaskedCandidate = (Vec<usize>, Module, f32, Vec<[u32; 5]>);

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct DirectDecoderConfig {
    pub d_in: usize,
    pub d_model: usize,
    pub n_layers: usize,
    pub n_heads: usize,
    pub d_ff: usize,
    pub vocab_size: usize,
    pub max_seq_len: usize,
    pub max_enc_len: usize,
    pub max_sigs: usize,
}

impl DirectDecoderConfig {
    fn from_metadata(st: &SafeTensors) -> Result<Self> {
        let meta = st.metadata();
        let arch = meta
            .get("arch")
            .context("safetensors `__metadata__` missing `arch`")?;
        ensure!(
            arch == DIRECT_DECODER_ARCH,
            "unsupported safetensors `arch`: expected `{DIRECT_DECODER_ARCH}`, got `{arch}`"
        );
        let parse_usize = |key: &str| -> Result<usize> {
            let raw = meta
                .get(key)
                .with_context(|| format!("safetensors `__metadata__` missing `{key}`"))?;
            raw.parse::<usize>()
                .with_context(|| format!("invalid integer in metadata `{key}`: `{raw}`"))
        };
        let cfg = Self {
            d_in: parse_usize("d_in")?,
            d_model: parse_usize("d_model")?,
            n_layers: parse_usize("n_layers")?,
            n_heads: parse_usize("n_heads")?,
            d_ff: parse_usize("d_ff")?,
            vocab_size: parse_usize("vocab_size")?,
            max_seq_len: parse_usize("max_seq_len")?,
            max_enc_len: parse_usize("max_enc_len")?,
            max_sigs: parse_usize("max_sigs")?,
        };
        ensure!(
            cfg.d_in >= 64 && cfg.d_in <= 8192,
            "direct decoder d_in {} out of bounds (64..=8192)",
            cfg.d_in
        );
        ensure!(
            cfg.d_model > 0 && cfg.n_heads > 0 && cfg.d_model.is_multiple_of(cfg.n_heads),
            "invalid d_model/n_heads ({}/{})",
            cfg.d_model,
            cfg.n_heads
        );
        ensure!(
            cfg.n_layers >= 1 && cfg.n_layers <= 24,
            "n_layers {} out of bounds",
            cfg.n_layers
        );
        ensure!(
            matches!(
                cfg.vocab_size,
                TYPED_VOCAB_SIZE_V2
                    | TYPED_VOCAB_SIZE_V3
                    | TYPED_VOCAB_SIZE_V4
                    | TYPED_VOCAB_SIZE_V5
                    | TYPED_VOCAB_SIZE_V6
                    | TYPED_VOCAB_SIZE_V7
                    | TYPED_VOCAB_SIZE_V8
                    | TYPED_VOCAB_SIZE
            ),
            "unexpected vocab_size {} for direct decoder",
            cfg.vocab_size
        );
        ensure!(
            cfg.max_seq_len >= 4 && cfg.max_seq_len <= 256,
            "max_seq_len {} out of bounds",
            cfg.max_seq_len
        );
        ensure!(
            cfg.max_enc_len >= 4 && cfg.max_enc_len <= 256,
            "max_enc_len {} out of bounds",
            cfg.max_enc_len
        );
        ensure!(cfg.max_sigs >= 1, "max_sigs must be >= 1");
        Ok(cfg)
    }
}

#[derive(Clone, Debug)]
struct DirectDecoderBlock {
    ln1: LayerNorm,
    self_qkv: Linear,
    self_out: Linear,
    ln_cross: LayerNorm,
    cross_q: Linear,
    cross_kv: Linear,
    cross_out: Linear,
    ln2: LayerNorm,
    fc1: Linear,
    fc2: Linear,
}

impl DirectDecoderBlock {
    fn load(st: &SafeTensors, idx: usize, d_model: usize, d_ff: usize) -> Result<Self> {
        let p = format!("blocks.{idx}");
        Ok(Self {
            ln1: LayerNorm::load(st, &format!("{p}.ln1"), d_model)?,
            self_qkv: Linear::load(st, &format!("{p}.self_qkv"), 3 * d_model, d_model)?,
            self_out: Linear::load(st, &format!("{p}.self_out"), d_model, d_model)?,
            ln_cross: LayerNorm::load(st, &format!("{p}.ln_cross"), d_model)?,
            cross_q: Linear::load(st, &format!("{p}.cross_q"), d_model, d_model)?,
            cross_kv: Linear::load(st, &format!("{p}.cross_kv"), 2 * d_model, d_model)?,
            cross_out: Linear::load(st, &format!("{p}.cross_out"), d_model, d_model)?,
            ln2: LayerNorm::load(st, &format!("{p}.ln2"), d_model)?,
            fc1: Linear::load(st, &format!("{p}.fc1"), d_ff, d_model)?,
            fc2: Linear::load(st, &format!("{p}.fc2"), d_model, d_ff)?,
        })
    }
}

/// Pre-projected cross-attention memory and signature prediction for `DirectLatentWasmDecoder`.
pub struct EncodedMemory {
    sig_id: usize,
    t_len: usize,
    // Per-block (k_mem [t_len * d_model], v_mem [t_len * d_model])
    kv_per_block: Vec<(Vec<f32>, Vec<f32>)>,
}

impl EncodedMemory {
    /// Signature ID predicted from mean-pooled projected hidden states.
    pub fn sig_id(&self) -> usize {
        self.sig_id
    }
}

/// Pure-Rust cross-attention Transformer mapping LLM hidden-state sequences `[T, d_in]`
/// directly into stack/type-masked WebAssembly token sequences (`Module`).
#[derive(Clone, Debug)]
pub struct DirectLatentWasmDecoder {
    cfg: DirectDecoderConfig,
    ln_in: LayerNorm,
    in_proj: Linear,
    enc_pos_emb: Vec<f32>,
    kv_ln: LayerNorm,
    sig_head: Linear,
    tok_emb: Vec<f32>,
    dec_pos_emb: Vec<f32>,
    sig_emb: Vec<f32>,
    blocks: Vec<DirectDecoderBlock>,
    ln_f: LayerNorm,
    lm_head: Linear,
}

fn dot_f32(a: &[f32], b: &[f32]) -> f32 {
    debug_assert_eq!(a.len(), b.len());
    let mut s = [0.0f32; 8];
    let (ac, ar) = a.as_chunks::<8>();
    let (bc, br) = b.as_chunks::<8>();
    for (x, y) in ac.iter().zip(bc.iter()) {
        for i in 0..8 {
            s[i] += x[i] * y[i];
        }
    }
    let mut acc = ((s[0] + s[1]) + (s[2] + s[3])) + ((s[4] + s[5]) + (s[6] + s[7]));
    for (&x, &y) in ar.iter().zip(br.iter()) {
        acc += x * y;
    }
    acc
}

#[allow(clippy::too_many_arguments)]
fn mha_single_query(
    q: &[f32],
    k_flat: &[f32],
    v_flat: &[f32],
    t_len: usize,
    d_model: usize,
    n_heads: usize,
    scores: &mut Vec<f32>,
    out: &mut [f32],
) {
    let head_dim = d_model / n_heads;
    let scale = 1.0 / (head_dim as f32).sqrt();
    out.fill(0.0);
    scores.resize(t_len, 0.0);
    for h in 0..n_heads {
        let off = h * head_dim;
        let qh = &q[off..off + head_dim];
        let mut max_s = f32::NEG_INFINITY;
        for t in 0..t_len {
            let kt = &k_flat[t * d_model + off..t * d_model + off + head_dim];
            let s = dot_f32(qh, kt) * scale;
            scores[t] = s;
            if s > max_s {
                max_s = s;
            }
        }
        let mut sum_e = 0.0f32;
        for sc in scores.iter_mut() {
            let e = (*sc - max_s).exp();
            *sc = e;
            sum_e += e;
        }
        let inv = if sum_e > 0.0 { 1.0 / sum_e } else { 0.0 };
        let dst_h = &mut out[off..off + head_dim];
        for (t, &w_raw) in scores.iter().enumerate() {
            let w = w_raw * inv;
            let vt = &v_flat[t * d_model + off..t * d_model + off + head_dim];
            let (dc, dr) = dst_h.as_chunks_mut::<4>();
            let (vc, vr) = vt.as_chunks::<4>();
            for (d4, &v4) in dc.iter_mut().zip(vc.iter()) {
                d4[0] += w * v4[0];
                d4[1] += w * v4[1];
                d4[2] += w * v4[2];
                d4[3] += w * v4[3];
            }
            for (d, &vv) in dr.iter_mut().zip(vr.iter()) {
                *d += w * vv;
            }
        }
    }
}

impl DirectLatentWasmDecoder {
    pub fn from_file(path: &Path) -> Result<Self> {
        let st = SafeTensors::from_file(path)?;
        Self::from_safetensors(&st)
    }

    pub fn from_bytes(bytes: &[u8]) -> Result<Self> {
        let st = SafeTensors::from_bytes(bytes)?;
        Self::from_safetensors(&st)
    }

    pub fn from_safetensors(st: &SafeTensors) -> Result<Self> {
        let cfg = DirectDecoderConfig::from_metadata(st)?;
        let d = cfg.d_model;
        let ln_in = LayerNorm::load(st, "ln_in", cfg.d_in)?;
        let in_proj = Linear::load(st, "in_proj", d, cfg.d_in)?;
        let enc_pos_emb = st.tensor_f32("enc_pos_emb", &[cfg.max_enc_len, d])?;
        let kv_ln = LayerNorm::load(st, "kv_ln", d)?;
        let sig_head = Linear::load(st, "sig_head", cfg.max_sigs, d)?;
        let tok_emb = st.tensor_f32("tok_emb.weight", &[cfg.vocab_size, d])?;
        let dec_pos_emb = st.tensor_f32("dec_pos_emb.weight", &[cfg.max_seq_len + 1, d])?;
        let sig_emb = st.tensor_f32("sig_emb.weight", &[cfg.max_sigs, d])?;
        let mut blocks = Vec::with_capacity(cfg.n_layers);
        for i in 0..cfg.n_layers {
            blocks.push(DirectDecoderBlock::load(st, i, d, cfg.d_ff)?);
        }
        let ln_f = LayerNorm::load(st, "ln_f", d)?;
        let lm_head = Linear::load(st, "lm_head", cfg.vocab_size, d)?;
        Ok(Self {
            cfg,
            ln_in,
            in_proj,
            enc_pos_emb,
            kv_ln,
            sig_head,
            tok_emb,
            dec_pos_emb,
            sig_emb,
            blocks,
            ln_f,
            lm_head,
        })
    }

    pub fn config(&self) -> &DirectDecoderConfig {
        &self.cfg
    }

    fn encode_memory_prefix(&self, hidden_states: &[Vec<f32>]) -> Result<(usize, usize, Vec<f32>)> {
        ensure!(!hidden_states.is_empty(), "hidden_states must be non-empty");
        let start = hidden_states.len().saturating_sub(self.cfg.max_enc_len);
        let slice = &hidden_states[start..];
        let t_len = slice.len();
        let d_in = self.cfg.d_in;
        let d = self.cfg.d_model;

        let mut tmp_in_all = vec![0.0f32; t_len * d_in];
        for (t, row) in slice.iter().enumerate() {
            ensure!(
                row.len() == d_in,
                "hidden_states[{t}] width {} != d_in ({d_in})",
                row.len(),
            );
            ensure!(
                row.iter().all(|v| v.is_finite()),
                "hidden_states[{t}] contains non-finite values"
            );
            self.ln_in
                .forward_into(row, &mut tmp_in_all[t * d_in..(t + 1) * d_in]);
        }

        let mut tmp_d_all = vec![0.0f32; t_len * d];
        self.in_proj
            .forward_batch_into(&tmp_in_all, t_len, &mut tmp_d_all);

        let mut kv_mem = vec![0.0f32; t_len * d];
        let mut mean_kv = vec![0.0f32; d];
        for t in 0..t_len {
            let td = &mut tmp_d_all[t * d..(t + 1) * d];
            let pos = &self.enc_pos_emb[t * d..(t + 1) * d];
            for (dst, &p) in td.iter_mut().zip(pos.iter()) {
                *dst += p;
            }
            let out_row = &mut kv_mem[t * d..(t + 1) * d];
            self.kv_ln.forward_into(td, out_row);
            for (m, &v) in mean_kv.iter_mut().zip(out_row.iter()) {
                *m += v;
            }
        }
        let inv_t = 1.0 / (t_len as f32);
        for m in &mut mean_kv {
            *m *= inv_t;
        }
        let sig_logits = self.sig_head.forward(&mean_kv);
        let mut best_sig = 0usize;
        let mut best_val = f32::NEG_INFINITY;
        for (i, &s) in sig_logits.iter().enumerate() {
            if s > best_val {
                best_val = s;
                best_sig = i;
            }
        }
        Ok((best_sig, t_len, kv_mem))
    }

    /// Project variable-length LLM hidden states into reusable per-layer cross-attention K/V memory.
    pub fn encode_sequence(&self, hidden_states: &[Vec<f32>]) -> Result<EncodedMemory> {
        let (best_sig, t_len, kv_mem) = self.encode_memory_prefix(hidden_states)?;
        let d = self.cfg.d_model;
        let mut kv_per_block = Vec::with_capacity(self.cfg.n_layers);
        let mut kv_2d_all = vec![0.0f32; t_len * 2 * d];
        for blk in &self.blocks {
            blk.cross_kv
                .forward_batch_into(&kv_mem, t_len, &mut kv_2d_all);
            let mut ks = vec![0.0f32; t_len * d];
            let mut vs = vec![0.0f32; t_len * d];
            for t in 0..t_len {
                let row = &kv_2d_all[t * 2 * d..(t + 1) * 2 * d];
                ks[t * d..(t + 1) * d].copy_from_slice(&row[..d]);
                vs[t * d..(t + 1) * d].copy_from_slice(&row[d..]);
            }
            kv_per_block.push((ks, vs));
        }

        Ok(EncodedMemory {
            sig_id: best_sig,
            t_len,
            kv_per_block,
        })
    }

    /// Predict the canonical signature ID (`0..max_sigs`) from LLM hidden states without projecting block K/Vs.
    pub fn predict_sig_id(&self, hidden_states: &[Vec<f32>]) -> Result<usize> {
        Ok(self.encode_memory_prefix(hidden_states)?.0)
    }

    fn step_block_and_logits(
        &self,
        enc: &EncodedMemory,
        x: &mut [f32],
        kv_self: &mut FlatKvCache,
        scratch: &mut DirectScratch,
        compute_logits: bool,
    ) {
        let d = self.cfg.d_model;
        let n_heads = self.cfg.n_heads;

        for (li, blk) in self.blocks.iter().enumerate() {
            blk.ln1.forward_into(x, &mut scratch.h1);
            blk.self_qkv.forward_into(&scratch.h1, &mut scratch.qkv);
            let q = &scratch.qkv[..d];
            let k = &scratch.qkv[d..2 * d];
            let v = &scratch.qkv[2 * d..3 * d];
            let cur_len = kv_self.push_and_slices(li, k, v);
            mha_single_query(
                q,
                kv_self.layer_k(li, cur_len),
                kv_self.layer_v(li, cur_len),
                cur_len,
                d,
                n_heads,
                &mut scratch.scores,
                &mut scratch.attn_out,
            );
            blk.self_out
                .forward_into(&scratch.attn_out, &mut scratch.proj);
            for (dst, &p) in x.iter_mut().zip(scratch.proj.iter()) {
                *dst += p;
            }

            blk.ln_cross.forward_into(x, &mut scratch.h1);
            blk.cross_q.forward_into(&scratch.h1, &mut scratch.cq);
            let (ref kc, ref vc) = enc.kv_per_block[li];
            mha_single_query(
                &scratch.cq,
                kc,
                vc,
                enc.t_len,
                d,
                n_heads,
                &mut scratch.scores,
                &mut scratch.attn_out,
            );
            blk.cross_out
                .forward_into(&scratch.attn_out, &mut scratch.proj);
            for (dst, &p) in x.iter_mut().zip(scratch.proj.iter()) {
                *dst += p;
            }

            blk.ln2.forward_into(x, &mut scratch.h2);
            blk.fc1.forward_into(&scratch.h2, &mut scratch.hidden);
            for v in &mut scratch.hidden {
                *v = gelu_tanh(*v);
            }
            blk.fc2.forward_into(&scratch.hidden, &mut scratch.proj);
            for (dst, &p) in x.iter_mut().zip(scratch.proj.iter()) {
                *dst += p;
            }
        }

        if compute_logits {
            self.ln_f.forward_into(x, &mut scratch.h1);
            self.lm_head.forward_into(&scratch.h1, &mut scratch.logits);
        }
    }

    fn prime_prefix(
        &self,
        enc: &EncodedMemory,
        sig_id: usize,
        kv_self: &mut FlatKvCache,
        scratch: &mut DirectScratch,
    ) {
        let d = self.cfg.d_model;
        let sid = sig_id.min(self.cfg.max_sigs - 1);
        let mut x = self.sig_emb[sid * d..(sid + 1) * d].to_vec();
        for (dst, &p) in x.iter_mut().zip(self.dec_pos_emb[..d].iter()) {
            *dst += p;
        }
        self.step_block_and_logits(enc, &mut x, kv_self, scratch, false);
    }

    /// Return unmasked first-step logits (`[vocab_size]`) for parity verification against MLX.
    pub fn first_step_logits(
        &self,
        hidden_states: &[Vec<f32>],
        sig_id_override: Option<usize>,
    ) -> Result<Vec<f32>> {
        let enc = self.encode_sequence(hidden_states)?;
        let sid = sig_id_override.unwrap_or(enc.sig_id);
        let d = self.cfg.d_model;
        let max_steps = self.cfg.max_seq_len + 1;
        let mut scratch = DirectScratch::new(
            d,
            self.cfg.d_ff,
            self.cfg.vocab_size,
            enc.t_len.max(max_steps),
        );
        let mut kv_self = FlatKvCache::new(self.cfg.n_layers, max_steps, d);
        self.prime_prefix(&enc, sid, &mut kv_self, &mut scratch);

        scratch
            .x
            .copy_from_slice(&self.tok_emb[TYPED_BOS_ID * d..(TYPED_BOS_ID + 1) * d]);
        for (dst, &p) in scratch.x.iter_mut().zip(self.dec_pos_emb[d..2 * d].iter()) {
            *dst += p;
        }
        let mut x = scratch.x.clone();
        self.step_block_and_logits(&enc, &mut x, &mut kv_self, &mut scratch, true);
        Ok(scratch.logits.clone())
    }

    fn masked_log_prob(
        logits: &[f32],
        local_by_canon: &[Option<usize>; TYPED_VOCAB_SIZE],
        local_mask: &[bool],
        chosen_canon: usize,
    ) -> f32 {
        let mut max_v = f32::NEG_INFINITY;
        for (cid, loc_opt) in local_by_canon.iter().enumerate().take(logits.len()) {
            if let Some(lid) = *loc_opt {
                if local_mask.get(lid).copied().unwrap_or(false) && logits[cid] > max_v {
                    max_v = logits[cid];
                }
            }
        }
        if !max_v.is_finite() {
            return -10.0;
        }
        let mut sum_e = 0.0f32;
        for (cid, loc_opt) in local_by_canon.iter().enumerate().take(logits.len()) {
            if let Some(lid) = *loc_opt {
                if local_mask.get(lid).copied().unwrap_or(false) {
                    sum_e += (logits[cid] - max_v).exp();
                }
            }
        }
        (logits[chosen_canon] - max_v) - sum_e.max(1e-12).ln()
    }

    fn pack_valid_mask_u32(
        vocab_size: usize,
        local_by_canon: &[Option<usize>; TYPED_VOCAB_SIZE],
        local_mask: &[bool],
    ) -> [u32; 5] {
        let mut words = [0u32; 5];
        for (cid, loc_opt) in local_by_canon.iter().enumerate().take(vocab_size.min(160)) {
            if let Some(lid) = *loc_opt {
                if local_mask.get(lid).copied().unwrap_or(false) {
                    words[cid / 32] |= 1u32 << (cid % 32);
                }
            }
        }
        words
    }

    fn select_masked_token(
        logits: &[f32],
        vocab_size: usize,
        local_by_canon: &[Option<usize>; TYPED_VOCAB_SIZE],
        local_mask: &[bool],
        token_temp: f32,
        mut rng: Option<&mut SplitMix64>,
    ) -> Option<(usize, usize)> {
        let mut best: Option<(usize, usize, f32)> = None;
        for (canon_id, local_opt) in local_by_canon.iter().enumerate().take(vocab_size) {
            let Some(local_id) = *local_opt else {
                continue;
            };
            if !local_mask.get(local_id).copied().unwrap_or(false) {
                continue;
            }
            let score = if token_temp > 0.0 {
                if let Some(r) = rng.as_deref_mut() {
                    let u = r.next_unit_f32().clamp(1e-6, 1.0 - 1e-6);
                    let gumbel = -(-u.ln()).ln();
                    logits[canon_id] + token_temp * gumbel
                } else {
                    logits[canon_id]
                }
            } else {
                logits[canon_id]
            };
            if best.is_none_or(|(_, _, bs)| score > bs) {
                best = Some((canon_id, local_id, score));
            }
        }
        best.map(|(cid, lid, _)| (cid, lid))
    }

    #[allow(clippy::too_many_arguments)]
    fn step_batch_and_logits(
        &self,
        enc: &EncodedMemory,
        x_batch: &mut [f32],
        active_idxs: &[usize],
        kv_caches: &mut [FlatKvCache],
        scratch: &mut DirectBatchScratch,
    ) {
        let m = active_idxs.len();
        let d = self.cfg.d_model;
        let n_heads = self.cfg.n_heads;
        let d_ff = self.cfg.d_ff;

        for (li, blk) in self.blocks.iter().enumerate() {
            for b in 0..m {
                blk.ln1.forward_into(
                    &x_batch[b * d..(b + 1) * d],
                    &mut scratch.h1[b * d..(b + 1) * d],
                );
            }
            blk.self_qkv
                .forward_batch_into(&scratch.h1[..m * d], m, &mut scratch.qkv[..m * 3 * d]);
            for (b, &pidx) in active_idxs.iter().enumerate() {
                let qkv_b = &scratch.qkv[b * 3 * d..(b + 1) * 3 * d];
                let q = &qkv_b[..d];
                let k = &qkv_b[d..2 * d];
                let v = &qkv_b[2 * d..3 * d];
                let cache = &mut kv_caches[pidx];
                let cur_len = cache.push_and_slices(li, k, v);
                mha_single_query(
                    q,
                    cache.layer_k(li, cur_len),
                    cache.layer_v(li, cur_len),
                    cur_len,
                    d,
                    n_heads,
                    &mut scratch.scores,
                    &mut scratch.attn_out[b * d..(b + 1) * d],
                );
            }
            blk.self_out.forward_batch_into(
                &scratch.attn_out[..m * d],
                m,
                &mut scratch.proj[..m * d],
            );
            for (dst, &p) in x_batch[..m * d]
                .iter_mut()
                .zip(scratch.proj[..m * d].iter())
            {
                *dst += p;
            }

            for b in 0..m {
                blk.ln_cross.forward_into(
                    &x_batch[b * d..(b + 1) * d],
                    &mut scratch.h1[b * d..(b + 1) * d],
                );
            }
            blk.cross_q
                .forward_batch_into(&scratch.h1[..m * d], m, &mut scratch.cq[..m * d]);
            let (ref kc, ref vc) = enc.kv_per_block[li];
            for b in 0..m {
                mha_single_query(
                    &scratch.cq[b * d..(b + 1) * d],
                    kc,
                    vc,
                    enc.t_len,
                    d,
                    n_heads,
                    &mut scratch.scores,
                    &mut scratch.attn_out[b * d..(b + 1) * d],
                );
            }
            blk.cross_out.forward_batch_into(
                &scratch.attn_out[..m * d],
                m,
                &mut scratch.proj[..m * d],
            );
            for (dst, &p) in x_batch[..m * d]
                .iter_mut()
                .zip(scratch.proj[..m * d].iter())
            {
                *dst += p;
            }

            for b in 0..m {
                blk.ln2.forward_into(
                    &x_batch[b * d..(b + 1) * d],
                    &mut scratch.h2[b * d..(b + 1) * d],
                );
            }
            blk.fc1
                .forward_batch_into(&scratch.h2[..m * d], m, &mut scratch.hidden[..m * d_ff]);
            for v in &mut scratch.hidden[..m * d_ff] {
                *v = gelu_tanh(*v);
            }
            blk.fc2
                .forward_batch_into(&scratch.hidden[..m * d_ff], m, &mut scratch.proj[..m * d]);
            for (dst, &p) in x_batch[..m * d]
                .iter_mut()
                .zip(scratch.proj[..m * d].iter())
            {
                *dst += p;
            }
        }

        for b in 0..m {
            self.ln_f.forward_into(
                &x_batch[b * d..(b + 1) * d],
                &mut scratch.h1[b * d..(b + 1) * d],
            );
        }
        let vocab = self.cfg.vocab_size;
        self.lm_head
            .forward_batch_into(&scratch.h1[..m * d], m, &mut scratch.logits[..m * vocab]);
    }

    #[allow(clippy::too_many_arguments)]
    fn decode_single_inner(
        &self,
        enc: &EncodedMemory,
        sig_id: usize,
        template_state: &TypedStackMaskState,
        local_by_canon: &[Option<usize>; TYPED_VOCAB_SIZE],
        export_name: &str,
        token_temp: f32,
        mut rng: Option<&mut SplitMix64>,
        capture_masks: bool,
    ) -> Result<DirectMaskedCandidate> {
        let d = self.cfg.d_model;
        let mut mask_state = template_state.clone();
        let max_steps = self.cfg.max_seq_len + 1;
        let mut scratch = DirectScratch::new(
            d,
            self.cfg.d_ff,
            self.cfg.vocab_size,
            enc.t_len.max(max_steps),
        );
        let mut kv_self = FlatKvCache::new(self.cfg.n_layers, max_steps, d);
        self.prime_prefix(enc, sig_id, &mut kv_self, &mut scratch);

        let mut prev_canon = TYPED_BOS_ID;
        let mut canon_tokens = Vec::with_capacity(self.cfg.max_seq_len);
        let mut masks = if capture_masks {
            Vec::with_capacity(self.cfg.max_seq_len)
        } else {
            Vec::new()
        };
        let mut logp_sum = 0.0f32;
        let mut x = vec![0.0f32; d];

        for step in 0..self.cfg.max_seq_len {
            let pos = step + 1;
            x.copy_from_slice(&self.tok_emb[prev_canon * d..(prev_canon + 1) * d]);
            for (dst, &p) in x
                .iter_mut()
                .zip(self.dec_pos_emb[pos * d..(pos + 1) * d].iter())
            {
                *dst += p;
            }
            self.step_block_and_logits(enc, &mut x, &mut kv_self, &mut scratch, true);

            let local_mask = mask_state.valid_mask();
            let Some((chosen_canon, chosen_local)) = Self::select_masked_token(
                &scratch.logits,
                self.cfg.vocab_size,
                local_by_canon,
                &local_mask,
                token_temp,
                rng.as_deref_mut(),
            ) else {
                bail!("TypedStackMaskState produced no representable valid token at step {step}");
            };
            if capture_masks {
                masks.push(Self::pack_valid_mask_u32(
                    self.cfg.vocab_size,
                    local_by_canon,
                    &local_mask,
                ));
            }
            logp_sum +=
                Self::masked_log_prob(&scratch.logits, local_by_canon, &local_mask, chosen_canon);
            canon_tokens.push(chosen_canon);
            let done = mask_state.step(chosen_local)?;
            if done {
                let module = mask_state.into_module(export_name)?;
                let avg_logp = logp_sum / (canon_tokens.len().max(1) as f32);
                return Ok((canon_tokens, module, avg_logp, masks));
            }
            prev_canon = chosen_canon;
        }
        bail!("direct latent decoder did not terminate with `return` within max_seq_len")
    }

    /// Decode `(tokens, Module, avg_log_prob)` greedily from raw LLM hidden states.
    pub fn decode_module(
        &self,
        hidden_states: &[Vec<f32>],
        sig_id_override: Option<usize>,
        mut typed_cfg: TypedValConfig,
        export_name: &str,
    ) -> Result<(Vec<usize>, Module, f32, usize)> {
        let enc = self.encode_sequence(hidden_states)?;
        let sid = sig_id_override.unwrap_or(enc.sig_id);
        typed_cfg.max_tokens = typed_cfg.max_tokens.min(self.cfg.max_seq_len);
        let mask_state = TypedStackMaskState::new(typed_cfg)?;
        let local_by_canon = map_local_by_canon(&mask_state);
        let (toks, module, lp, _) = self.decode_single_inner(
            &enc,
            sid,
            &mask_state,
            &local_by_canon,
            export_name,
            0.0,
            None,
            false,
        )?;
        Ok((toks, module, lp, enc.sig_id))
    }

    /// Sample up to `n_particles` diverse valid Wasm modules directly from LLM hidden states.
    pub fn decode_candidates(
        &self,
        hidden_states: &[Vec<f32>],
        sig_id_override: Option<usize>,
        typed_cfg: TypedValConfig,
        export_name: &str,
        n_particles: usize,
        seed: u64,
    ) -> Result<(Vec<DirectDecodedCandidate>, usize)> {
        self.decode_candidates_with_temp(
            hidden_states,
            sig_id_override,
            typed_cfg,
            export_name,
            n_particles,
            0.35,
            seed,
        )
    }

    /// Sample up to `n_particles` diverse valid Wasm modules using an explicit Gumbel temperature.
    #[allow(clippy::too_many_arguments)]
    pub fn decode_candidates_with_temp(
        &self,
        hidden_states: &[Vec<f32>],
        sig_id_override: Option<usize>,
        typed_cfg: TypedValConfig,
        export_name: &str,
        n_particles: usize,
        token_temp: f32,
        seed: u64,
    ) -> Result<(Vec<DirectDecodedCandidate>, usize)> {
        let enc = self.encode_sequence(hidden_states)?;
        self.decode_candidates_from_encoded(
            &enc,
            sig_id_override,
            typed_cfg,
            export_name,
            n_particles,
            token_temp,
            seed,
        )
    }

    /// Sample up to `n_particles` valid Wasm modules from pre-encoded K/V memory using batched GEMM.
    #[allow(clippy::too_many_arguments)]
    pub fn decode_candidates_from_encoded(
        &self,
        enc: &EncodedMemory,
        sig_id_override: Option<usize>,
        typed_cfg: TypedValConfig,
        export_name: &str,
        n_particles: usize,
        token_temp: f32,
        seed: u64,
    ) -> Result<(Vec<DirectDecodedCandidate>, usize)> {
        let (masked, sig) = self.decode_candidates_with_masks_from_encoded(
            enc,
            sig_id_override,
            typed_cfg,
            export_name,
            n_particles,
            token_temp,
            seed,
            false,
        )?;
        let out = masked.into_iter().map(|(t, m, lp, _)| (t, m, lp)).collect();
        Ok((out, sig))
    }

    /// Sample `1 + n_particles` valid Wasm modules in parallel across active particles,
    /// optionally capturing per-step `[u32; 5]` canonical valid-token bitmasks for on-policy RL.
    #[allow(clippy::too_many_arguments)]
    pub fn decode_candidates_with_masks_from_encoded(
        &self,
        enc: &EncodedMemory,
        sig_id_override: Option<usize>,
        mut typed_cfg: TypedValConfig,
        export_name: &str,
        n_particles: usize,
        token_temp: f32,
        seed: u64,
        capture_masks: bool,
    ) -> Result<(Vec<DirectMaskedCandidate>, usize)> {
        let sid = sig_id_override.unwrap_or(enc.sig_id);
        typed_cfg.max_tokens = typed_cfg.max_tokens.min(self.cfg.max_seq_len);
        let template_state = TypedStackMaskState::new(typed_cfg)?;
        let local_by_canon = map_local_by_canon(&template_state);

        if n_particles == 0 {
            let mut out = Vec::with_capacity(1);
            if let Ok(greedy) = self.decode_single_inner(
                enc,
                sid,
                &template_state,
                &local_by_canon,
                export_name,
                0.0,
                None,
                capture_masks,
            ) {
                out.push(greedy);
            }
            return Ok((out, enc.sig_id));
        }

        let total_k = 1 + n_particles;
        let d = self.cfg.d_model;
        let max_steps = self.cfg.max_seq_len + 1;

        // Compute `prime_prefix` (pos=0) + `step=0` (BOS at pos=1) once across all K particles.
        let mut s_scratch = DirectScratch::new(
            d,
            self.cfg.d_ff,
            self.cfg.vocab_size,
            enc.t_len.max(max_steps),
        );
        let mut base_kv = FlatKvCache::new(self.cfg.n_layers, max_steps, d);
        self.prime_prefix(enc, sid, &mut base_kv, &mut s_scratch);
        s_scratch
            .x
            .copy_from_slice(&self.tok_emb[TYPED_BOS_ID * d..(TYPED_BOS_ID + 1) * d]);
        for (dst, &p) in s_scratch
            .x
            .iter_mut()
            .zip(self.dec_pos_emb[d..2 * d].iter())
        {
            *dst += p;
        }
        let mut x0 = s_scratch.x.clone();
        self.step_block_and_logits(enc, &mut x0, &mut base_kv, &mut s_scratch, true);

        let template_valid0 = template_state.valid_mask();
        let mask0_u32 = if capture_masks {
            Some(Self::pack_valid_mask_u32(
                self.cfg.vocab_size,
                &local_by_canon,
                &template_valid0,
            ))
        } else {
            None
        };

        let mut kv_caches: Vec<FlatKvCache> = Vec::with_capacity(total_k);
        let mut mask_states: Vec<TypedStackMaskState> = Vec::with_capacity(total_k);
        let mut rngs: Vec<Option<SplitMix64>> = Vec::with_capacity(total_k);
        let mut toks_all: Vec<Vec<usize>> = Vec::with_capacity(total_k);
        let mut masks_all: Vec<Vec<[u32; 5]>> = Vec::with_capacity(total_k);
        let mut logp_sums = vec![0.0f32; total_k];
        let mut prev_canons = vec![TYPED_BOS_ID; total_k];
        let mut active = vec![false; total_k];
        let mut results: Vec<Option<DirectMaskedCandidate>> = (0..total_k).map(|_| None).collect();

        for p in 0..total_k {
            let mut kv = FlatKvCache::new(self.cfg.n_layers, max_steps, d);
            kv.copy_from_prefix(&base_kv);
            kv_caches.push(kv);
            let mut ms = template_state.clone();
            let mut rng = if p == 0 {
                None
            } else {
                Some(SplitMix64::from_seed(
                    seed,
                    0xD1EC_7DE0_C0DE_4000 ^ ((p as u64).wrapping_mul(0x9E37_79B9_7F4A_7C15)),
                ))
            };
            let temp = if p == 0 { 0.0 } else { token_temp };
            let mut ptoks = Vec::with_capacity(self.cfg.max_seq_len);
            let mut pmasks = if capture_masks {
                Vec::with_capacity(self.cfg.max_seq_len)
            } else {
                Vec::new()
            };
            if let Some((cid, lid)) = Self::select_masked_token(
                &s_scratch.logits,
                self.cfg.vocab_size,
                &local_by_canon,
                &template_valid0,
                temp,
                rng.as_mut(),
            ) {
                logp_sums[p] += Self::masked_log_prob(
                    &s_scratch.logits,
                    &local_by_canon,
                    &template_valid0,
                    cid,
                );
                ptoks.push(cid);
                if let Some(m0) = mask0_u32 {
                    pmasks.push(m0);
                }
                if let Ok(done) = ms.step(lid) {
                    if done {
                        if let Ok(module) = std::mem::replace(&mut ms, template_state.clone())
                            .into_module(export_name)
                        {
                            results[p] =
                                Some((ptoks.clone(), module, logp_sums[p], pmasks.clone()));
                        }
                    } else {
                        prev_canons[p] = cid;
                        active[p] = true;
                    }
                }
            }
            mask_states.push(ms);
            rngs.push(rng);
            toks_all.push(ptoks);
            masks_all.push(pmasks);
        }

        let mut batch_scratch = DirectBatchScratch::new(
            total_k,
            d,
            self.cfg.d_ff,
            self.cfg.vocab_size,
            enc.t_len.max(max_steps),
        );
        let mut x_batch = vec![0.0f32; total_k * d];
        let mut active_idxs = Vec::with_capacity(total_k);
        let vocab = self.cfg.vocab_size;

        for step in 1..self.cfg.max_seq_len {
            active_idxs.clear();
            for (p, &is_act) in active.iter().enumerate() {
                if is_act {
                    active_idxs.push(p);
                }
            }
            if active_idxs.is_empty() {
                break;
            }
            let pos = step + 1;
            let pos_emb = &self.dec_pos_emb[pos * d..(pos + 1) * d];
            for (b, &p) in active_idxs.iter().enumerate() {
                let pc = prev_canons[p];
                let dst = &mut x_batch[b * d..(b + 1) * d];
                dst.copy_from_slice(&self.tok_emb[pc * d..(pc + 1) * d]);
                for (di, &pe) in dst.iter_mut().zip(pos_emb.iter()) {
                    *di += pe;
                }
            }

            self.step_batch_and_logits(
                enc,
                &mut x_batch,
                &active_idxs,
                &mut kv_caches,
                &mut batch_scratch,
            );

            for (b, &p) in active_idxs.iter().enumerate() {
                let logits_b = &batch_scratch.logits[b * vocab..(b + 1) * vocab];
                let local_mask = mask_states[p].valid_mask();
                let temp = if p == 0 { 0.0 } else { token_temp };
                let Some((cid, lid)) = Self::select_masked_token(
                    logits_b,
                    vocab,
                    &local_by_canon,
                    &local_mask,
                    temp,
                    rngs[p].as_mut(),
                ) else {
                    active[p] = false;
                    continue;
                };
                logp_sums[p] += Self::masked_log_prob(logits_b, &local_by_canon, &local_mask, cid);
                toks_all[p].push(cid);
                if capture_masks {
                    masks_all[p].push(Self::pack_valid_mask_u32(
                        vocab,
                        &local_by_canon,
                        &local_mask,
                    ));
                }
                match mask_states[p].step(lid) {
                    Ok(true) => {
                        active[p] = false;
                        // Move finished state via clone-less swap by replacing with template clone only on finalize
                        let finished_state =
                            std::mem::replace(&mut mask_states[p], template_state.clone());
                        if let Ok(module) = finished_state.into_module(export_name) {
                            let avg_logp = logp_sums[p] / (toks_all[p].len().max(1) as f32);
                            results[p] = Some((
                                std::mem::take(&mut toks_all[p]),
                                module,
                                avg_logp,
                                std::mem::take(&mut masks_all[p]),
                            ));
                        }
                    }
                    Ok(false) => {
                        prev_canons[p] = cid;
                    }
                    Err(_) => {
                        active[p] = false;
                    }
                }
            }
        }

        let out: Vec<DirectMaskedCandidate> = results.into_iter().flatten().collect();
        Ok((out, enc.sig_id))
    }
}

struct DirectBatchScratch {
    h1: Vec<f32>,
    qkv: Vec<f32>,
    cq: Vec<f32>,
    attn_out: Vec<f32>,
    scores: Vec<f32>,
    proj: Vec<f32>,
    h2: Vec<f32>,
    hidden: Vec<f32>,
    logits: Vec<f32>,
}

impl DirectBatchScratch {
    fn new(
        max_batch: usize,
        d_model: usize,
        d_ff: usize,
        vocab_size: usize,
        max_scores: usize,
    ) -> Self {
        Self {
            h1: vec![0.0f32; max_batch * d_model],
            qkv: vec![0.0f32; max_batch * 3 * d_model],
            cq: vec![0.0f32; max_batch * d_model],
            attn_out: vec![0.0f32; max_batch * d_model],
            scores: Vec::with_capacity(max_scores),
            proj: vec![0.0f32; max_batch * d_model],
            h2: vec![0.0f32; max_batch * d_model],
            hidden: vec![0.0f32; max_batch * d_ff],
            logits: vec![0.0f32; max_batch * vocab_size],
        }
    }
}

struct DirectScratch {
    x: Vec<f32>,
    h1: Vec<f32>,
    qkv: Vec<f32>,
    cq: Vec<f32>,
    attn_out: Vec<f32>,
    scores: Vec<f32>,
    proj: Vec<f32>,
    h2: Vec<f32>,
    hidden: Vec<f32>,
    logits: Vec<f32>,
}

impl DirectScratch {
    fn new(d_model: usize, d_ff: usize, vocab_size: usize, max_scores: usize) -> Self {
        Self {
            x: vec![0.0f32; d_model],
            h1: vec![0.0f32; d_model],
            qkv: vec![0.0f32; 3 * d_model],
            cq: vec![0.0f32; d_model],
            attn_out: vec![0.0f32; d_model],
            scores: Vec::with_capacity(max_scores),
            proj: vec![0.0f32; d_model],
            h2: vec![0.0f32; d_model],
            hidden: vec![0.0f32; d_ff],
            logits: vec![0.0f32; vocab_size],
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::safetensors::SafeTensors;
    use crate::typed_decoder::typed_token_id_by_name;
    use vc_ir::validate_module;
    use vc_lower_wasm::lower_module;

    fn encode_test_safetensors(
        meta: Vec<(&str, String)>,
        tensors: Vec<(String, Vec<usize>, Vec<f32>)>,
    ) -> Vec<u8> {
        let mut header = serde_json::Map::new();
        let mut meta_obj = serde_json::Map::new();
        for (k, v) in meta {
            meta_obj.insert(k.into(), serde_json::Value::String(v));
        }
        header.insert("__metadata__".into(), serde_json::Value::Object(meta_obj));
        let mut data = Vec::new();
        for (name, shape, vals) in tensors {
            let start = data.len();
            for v in vals {
                data.extend_from_slice(&v.to_le_bytes());
            }
            let end = data.len();
            header.insert(
                name,
                serde_json::json!({
                    "dtype": "F32",
                    "shape": shape,
                    "data_offsets": [start, end],
                }),
            );
        }
        let mut hdr_bytes = serde_json::to_vec(&header).unwrap();
        while !hdr_bytes.len().is_multiple_of(8) {
            hdr_bytes.push(b' ');
        }
        let mut out = (hdr_bytes.len() as u64).to_le_bytes().to_vec();
        out.extend_from_slice(&hdr_bytes);
        out.extend_from_slice(&data);
        out
    }

    #[test]
    fn synthetic_direct_decoder_predicts_sig_and_emits_valid_wasm() {
        let d_in = 64usize;
        let d = 32usize;
        let n_heads = 4usize;
        let n_layers = 1usize;
        let d_ff = 64usize;
        let vocab = TYPED_VOCAB_SIZE;
        let max_seq = 12usize;
        let max_enc = 8usize;
        let max_sigs = 8usize;

        let mut lm_bias = vec![-20.0f32; vocab];
        lm_bias[typed_token_id_by_name("local_get_0").unwrap()] = 10.0;
        lm_bias[typed_token_id_by_name("return").unwrap()] = 5.0;

        let mut sig_bias = vec![-5.0f32; max_sigs];
        sig_bias[0] = 5.0;

        let tensors = vec![
            ("ln_in.weight".into(), vec![d_in], vec![1.0; d_in]),
            ("ln_in.bias".into(), vec![d_in], vec![0.0; d_in]),
            ("in_proj.weight".into(), vec![d, d_in], vec![0.01; d * d_in]),
            ("in_proj.bias".into(), vec![d], vec![0.0; d]),
            (
                "enc_pos_emb".into(),
                vec![max_enc, d],
                vec![0.0; max_enc * d],
            ),
            ("kv_ln.weight".into(), vec![d], vec![1.0; d]),
            ("kv_ln.bias".into(), vec![d], vec![0.0; d]),
            (
                "sig_head.weight".into(),
                vec![max_sigs, d],
                vec![0.0; max_sigs * d],
            ),
            ("sig_head.bias".into(), vec![max_sigs], sig_bias),
            (
                "tok_emb.weight".into(),
                vec![vocab, d],
                vec![0.01; vocab * d],
            ),
            (
                "dec_pos_emb.weight".into(),
                vec![max_seq + 1, d],
                vec![0.0; (max_seq + 1) * d],
            ),
            (
                "sig_emb.weight".into(),
                vec![max_sigs, d],
                vec![0.0; max_sigs * d],
            ),
            ("blocks.0.ln1.weight".into(), vec![d], vec![1.0; d]),
            ("blocks.0.ln1.bias".into(), vec![d], vec![0.0; d]),
            (
                "blocks.0.self_qkv.weight".into(),
                vec![3 * d, d],
                vec![0.01; 3 * d * d],
            ),
            (
                "blocks.0.self_qkv.bias".into(),
                vec![3 * d],
                vec![0.0; 3 * d],
            ),
            (
                "blocks.0.self_out.weight".into(),
                vec![d, d],
                vec![0.01; d * d],
            ),
            ("blocks.0.self_out.bias".into(), vec![d], vec![0.0; d]),
            ("blocks.0.ln_cross.weight".into(), vec![d], vec![1.0; d]),
            ("blocks.0.ln_cross.bias".into(), vec![d], vec![0.0; d]),
            (
                "blocks.0.cross_q.weight".into(),
                vec![d, d],
                vec![0.01; d * d],
            ),
            ("blocks.0.cross_q.bias".into(), vec![d], vec![0.0; d]),
            (
                "blocks.0.cross_kv.weight".into(),
                vec![2 * d, d],
                vec![0.01; 2 * d * d],
            ),
            (
                "blocks.0.cross_kv.bias".into(),
                vec![2 * d],
                vec![0.0; 2 * d],
            ),
            (
                "blocks.0.cross_out.weight".into(),
                vec![d, d],
                vec![0.01; d * d],
            ),
            ("blocks.0.cross_out.bias".into(), vec![d], vec![0.0; d]),
            ("blocks.0.ln2.weight".into(), vec![d], vec![1.0; d]),
            ("blocks.0.ln2.bias".into(), vec![d], vec![0.0; d]),
            (
                "blocks.0.fc1.weight".into(),
                vec![d_ff, d],
                vec![0.01; d_ff * d],
            ),
            ("blocks.0.fc1.bias".into(), vec![d_ff], vec![0.0; d_ff]),
            (
                "blocks.0.fc2.weight".into(),
                vec![d, d_ff],
                vec![0.01; d * d_ff],
            ),
            ("blocks.0.fc2.bias".into(), vec![d], vec![0.0; d]),
            ("ln_f.weight".into(), vec![d], vec![1.0; d]),
            ("ln_f.bias".into(), vec![d], vec![0.0; d]),
            (
                "lm_head.weight".into(),
                vec![vocab, d],
                vec![0.0; vocab * d],
            ),
            ("lm_head.bias".into(), vec![vocab], lm_bias),
        ];

        let raw = encode_test_safetensors(
            vec![
                ("arch", DIRECT_DECODER_ARCH.into()),
                ("d_in", d_in.to_string()),
                ("d_model", d.to_string()),
                ("n_layers", n_layers.to_string()),
                ("n_heads", n_heads.to_string()),
                ("d_ff", d_ff.to_string()),
                ("vocab_size", vocab.to_string()),
                ("max_seq_len", max_seq.to_string()),
                ("max_enc_len", max_enc.to_string()),
                ("max_sigs", max_sigs.to_string()),
            ],
            tensors,
        );
        let st = SafeTensors::from_bytes(&raw).unwrap();
        let dec = DirectLatentWasmDecoder::from_safetensors(&st).unwrap();
        let seq = vec![vec![0.5f32; d_in], vec![-0.25f32; d_in], vec![0.1f32; d_in]];
        assert_eq!(dec.predict_sig_id(&seq).unwrap(), 0);
        let logits = dec.first_step_logits(&seq, Some(0)).unwrap();
        assert_eq!(logits.len(), vocab);

        let cfg = TypedValConfig {
            params: vec![vc_ir::ValType::I32],
            result: vc_ir::ValType::I32,
            locals: vec![],
            memory_pages: None,
            imports: vec![],
            helpers: vec![],
            max_tokens: max_seq,
            max_control_depth: 1,
            allow_arena: false,
            i32_lits: vec![],
            i64_lits: vec![],
        };
        let (toks, module, _lp, pred_sig) =
            dec.decode_module(&seq, None, cfg.clone(), "run").unwrap();
        assert_eq!(pred_sig, 0);
        assert_ne!(toks, [] as [usize; 0]);
        validate_module(&module).unwrap();
        assert_ne!(lower_module(&module).unwrap(), [] as [u8; 0]);

        let (cands, _) = dec.decode_candidates(&seq, None, cfg, "run", 4, 7).unwrap();
        assert_ne!(cands.len(), 0);
        for (_, m, _) in cands {
            validate_module(&m).unwrap();
        }
    }

    #[test]
    fn direct_latent_decoder_supports_7b_3584_and_128_tokens() {
        let d_in = 3584usize;
        let d = 16usize;
        let n_layers = 1usize;
        let n_heads = 2usize;
        let d_ff = 32usize;
        let vocab = TYPED_VOCAB_SIZE;
        let max_seq = 128usize;
        let max_enc = 8usize;
        let max_sigs = 5usize;

        let mut lm_bias = vec![0.0f32; vocab];
        if let Some(id) = typed_token_id_by_name("i32_const_10") {
            lm_bias[id] = 5.0;
        }
        if let Some(id) = typed_token_id_by_name("return") {
            lm_bias[id] = 1.0;
        }

        let tensors = vec![
            ("ln_in.weight".into(), vec![d_in], vec![1.0; d_in]),
            ("ln_in.bias".into(), vec![d_in], vec![0.0; d_in]),
            (
                "in_proj.weight".into(),
                vec![d, d_in],
                vec![0.005; d * d_in],
            ),
            ("in_proj.bias".into(), vec![d], vec![0.0; d]),
            (
                "enc_pos_emb".into(),
                vec![max_enc, d],
                vec![0.0; max_enc * d],
            ),
            ("kv_ln.weight".into(), vec![d], vec![1.0; d]),
            ("kv_ln.bias".into(), vec![d], vec![0.0; d]),
            (
                "sig_head.weight".into(),
                vec![max_sigs, d],
                vec![0.0; max_sigs * d],
            ),
            (
                "sig_head.bias".into(),
                vec![max_sigs],
                vec![2.0, 0.0, 0.0, 0.0, 0.0],
            ),
            (
                "tok_emb.weight".into(),
                vec![vocab, d],
                vec![0.01; vocab * d],
            ),
            (
                "dec_pos_emb.weight".into(),
                vec![max_seq + 1, d],
                vec![0.01; (max_seq + 1) * d],
            ),
            (
                "sig_emb.weight".into(),
                vec![max_sigs, d],
                vec![0.01; max_sigs * d],
            ),
            ("blocks.0.ln1.weight".into(), vec![d], vec![1.0; d]),
            ("blocks.0.ln1.bias".into(), vec![d], vec![0.0; d]),
            (
                "blocks.0.self_qkv.weight".into(),
                vec![3 * d, d],
                vec![0.01; 3 * d * d],
            ),
            (
                "blocks.0.self_qkv.bias".into(),
                vec![3 * d],
                vec![0.0; 3 * d],
            ),
            (
                "blocks.0.self_out.weight".into(),
                vec![d, d],
                vec![0.01; d * d],
            ),
            ("blocks.0.self_out.bias".into(), vec![d], vec![0.0; d]),
            ("blocks.0.ln_cross.weight".into(), vec![d], vec![1.0; d]),
            ("blocks.0.ln_cross.bias".into(), vec![d], vec![0.0; d]),
            (
                "blocks.0.cross_q.weight".into(),
                vec![d, d],
                vec![0.01; d * d],
            ),
            ("blocks.0.cross_q.bias".into(), vec![d], vec![0.0; d]),
            (
                "blocks.0.cross_kv.weight".into(),
                vec![2 * d, d],
                vec![0.01; 2 * d * d],
            ),
            (
                "blocks.0.cross_kv.bias".into(),
                vec![2 * d],
                vec![0.0; 2 * d],
            ),
            (
                "blocks.0.cross_out.weight".into(),
                vec![d, d],
                vec![0.01; d * d],
            ),
            ("blocks.0.cross_out.bias".into(), vec![d], vec![0.0; d]),
            ("blocks.0.ln2.weight".into(), vec![d], vec![1.0; d]),
            ("blocks.0.ln2.bias".into(), vec![d], vec![0.0; d]),
            (
                "blocks.0.fc1.weight".into(),
                vec![d_ff, d],
                vec![0.01; d_ff * d],
            ),
            ("blocks.0.fc1.bias".into(), vec![d_ff], vec![0.0; d_ff]),
            (
                "blocks.0.fc2.weight".into(),
                vec![d, d_ff],
                vec![0.01; d * d_ff],
            ),
            ("blocks.0.fc2.bias".into(), vec![d], vec![0.0; d]),
            ("ln_f.weight".into(), vec![d], vec![1.0; d]),
            ("ln_f.bias".into(), vec![d], vec![0.0; d]),
            (
                "lm_head.weight".into(),
                vec![vocab, d],
                vec![0.0; vocab * d],
            ),
            ("lm_head.bias".into(), vec![vocab], lm_bias),
        ];
        let raw = encode_test_safetensors(
            vec![
                ("arch", DIRECT_DECODER_ARCH.into()),
                ("d_in", d_in.to_string()),
                ("d_model", d.to_string()),
                ("n_layers", n_layers.to_string()),
                ("n_heads", n_heads.to_string()),
                ("d_ff", d_ff.to_string()),
                ("vocab_size", vocab.to_string()),
                ("max_seq_len", max_seq.to_string()),
                ("max_enc_len", max_enc.to_string()),
                ("max_sigs", max_sigs.to_string()),
            ],
            tensors,
        );
        let st = SafeTensors::from_bytes(&raw).unwrap();
        let dec = DirectLatentWasmDecoder::from_safetensors(&st).unwrap();
        let seq = vec![vec![0.1f32; d_in], vec![-0.1f32; d_in]];
        let cfg = TypedValConfig {
            params: vec![vc_ir::ValType::I32],
            result: vc_ir::ValType::I32,
            locals: vec![vc_ir::ValType::I32; 4],
            memory_pages: None,
            imports: vec![],
            helpers: vec![],
            max_tokens: 128,
            max_control_depth: 4,
            allow_arena: false,
            i32_lits: vec![],
            i64_lits: vec![],
        };
        let (toks, module, _lp, _sig) = dec.decode_module(&seq, None, cfg.clone(), "run").unwrap();
        assert_ne!(toks, [] as [usize; 0]);
        validate_module(&module).unwrap();
        assert_ne!(lower_module(&module).unwrap(), [] as [u8; 0]);

        let (cands, _) = dec
            .decode_candidates(&seq, None, cfg.clone(), "run", 10, 7)
            .unwrap();
        assert_ne!(cands.len(), 0);
        assert_eq!(
            cands[0].0, toks,
            "particle 0 must match greedy decode_module"
        );

        let enc = dec.encode_sequence(&seq).unwrap();
        let (mcands, _) = dec
            .decode_candidates_with_masks_from_encoded(&enc, None, cfg, "run", 5, 0.5, 9, true)
            .unwrap();
        assert_ne!(mcands.len(), 0);
        for (ctoks, _, _, cmasks) in &mcands {
            assert_eq!(ctoks.len(), cmasks.len());
            for (&cid, m) in ctoks.iter().zip(cmasks.iter()) {
                assert_ne!(m[cid / 32] & (1u32 << (cid % 32)), 0);
            }
        }
    }

    #[test]
    fn linear_forward_batch_into_matches_single_vector_parity() {
        let lin = Linear {
            out_features: 11,
            in_features: 19,
            weight: (0..(11 * 19))
                .map(|i| ((i % 13) as f32 - 6.0) * 0.05)
                .collect(),
            bias: (0..11).map(|i| (i as f32) * 0.02 - 0.1).collect(),
        };
        for batch in [1usize, 2, 3, 4, 7, 8, 11] {
            let xs: Vec<f32> = (0..(batch * 19))
                .map(|i| ((i % 17) as f32 - 8.0) * 0.11)
                .collect();
            let mut batched_out = vec![0.0f32; batch * 11];
            lin.forward_batch_into(&xs, batch, &mut batched_out);
            for b in 0..batch {
                let single = lin.forward(&xs[b * 19..(b + 1) * 19]);
                for o in 0..11 {
                    let diff = (batched_out[b * 11 + o] - single[o]).abs();
                    assert!(diff < 1e-5, "batch={batch} b={b} o={o} diff={diff}");
                }
            }
        }
    }
}
