//! Pure-Rust residual-stream -> latent Wasm bridge (`LatentProjector` & `PromptLatentBridge`).
//!
//! Enables direct single-pass projection from continuous LLM hidden states (`h ∈ R^{d_llm}`)
//! or compact byte-level NL intent strings (`nl_latent_bridge_v1`) straight into the typed Wasm
//! latent space `(z_whole ∈ R^256, parts ∈ R^{K×256}, sig_id)` with zero text-code generation.

use std::path::Path;

use anyhow::{bail, ensure, Context, Result};

use crate::decoder::EMBEDDING_DIM;
use crate::safetensors::SafeTensors;
use crate::transformer::{
    gelu_tanh, transformer_step_hidden_into, FlatKvCache, LayerNorm, Linear, StepScratch,
    TransformerBlock,
};
use crate::typed_encoder::MAX_TYPED_SIGS;

pub const ADAPTER_ARCH: &str = "llm_latent_adapter_v1";
pub const RESAMPLER_ARCH: &str = "latent_resampler_v1";
pub const FEEDBACK_PROJ_ARCH: &str = "latent_feedback_proj_v1";
pub const BRIDGE_ARCH: &str = "nl_latent_bridge_v1";
pub const NL_VOCAB_SIZE: usize = 128;

/// Projected latent bundle ready for `TypedLatentDecoder::decode_typed_module_with_parts`.
#[derive(Clone, Debug, PartialEq)]
pub struct ProjectedLatent {
    pub z_whole: Vec<f32>,
    pub parts: Vec<Vec<f32>>,
    pub sig_logits: [f32; MAX_TYPED_SIGS],
    pub predicted_sig_id: usize,
}

/// Residual-stream projection head (`h ∈ R^{d_in}` -> `(z_whole, parts, sig_logits)`).
#[derive(Clone, Debug)]
pub struct LatentProjector {
    d_in: usize,
    z_dim: usize,
    max_sigs: usize,
    num_parts: usize,
    ln_in: LayerNorm,
    fc1: Linear,
    fc2: Linear,
    ln_out: LayerNorm,
    sig_head: Linear,
    part_head: Option<Linear>,
}

impl LatentProjector {
    pub fn from_file(path: &Path) -> Result<Self> {
        let st = SafeTensors::from_file(path)?;
        Self::from_safetensors(&st, "")
    }

    pub fn from_bytes(bytes: &[u8]) -> Result<Self> {
        let st = SafeTensors::from_bytes(bytes)?;
        Self::from_safetensors(&st, "")
    }

    pub fn from_safetensors(st: &SafeTensors, prefix: &str) -> Result<Self> {
        let meta = st.metadata();
        if prefix.is_empty() {
            let arch = meta
                .get("arch")
                .context("adapter safetensors missing `arch`")?;
            ensure!(
                arch == ADAPTER_ARCH,
                "unsupported adapter `arch`: expected `{ADAPTER_ARCH}`, got `{arch}`"
            );
        }
        let parse_usize = |key: &str, default: Option<usize>| -> Result<usize> {
            match meta.get(key) {
                Some(raw) => raw
                    .parse::<usize>()
                    .with_context(|| format!("invalid integer in metadata `{key}`: `{raw}`")),
                None => default.with_context(|| format!("safetensors missing `{key}`")),
            }
        };
        let d_in = if prefix.is_empty() {
            parse_usize("d_in", None)?
        } else {
            parse_usize("d_model", None)?
        };
        let d_hid = parse_usize("d_hid", Some(256))?;
        let z_dim = parse_usize("z_dim", Some(EMBEDDING_DIM))?;
        let max_sigs = parse_usize("max_sigs", Some(MAX_TYPED_SIGS))?;
        let num_parts = parse_usize("num_parts", Some(4))?;

        ensure!(
            z_dim == EMBEDDING_DIM,
            "projector z_dim ({z_dim}) != EMBEDDING_DIM ({EMBEDDING_DIM})"
        );
        ensure!(
            max_sigs == MAX_TYPED_SIGS,
            "projector max_sigs ({max_sigs}) != MAX_TYPED_SIGS ({MAX_TYPED_SIGS})"
        );
        let p = if prefix.is_empty() {
            String::new()
        } else {
            format!("{prefix}.")
        };
        let ln_in = LayerNorm::load(st, &format!("{p}ln_in"), d_in)?;
        let fc1 = Linear::load(st, &format!("{p}fc1"), d_hid, d_in)?;
        let fc2 = Linear::load(st, &format!("{p}fc2"), z_dim, d_hid)?;
        let ln_out = LayerNorm::load(st, &format!("{p}ln_out"), z_dim)?;
        let sig_head = Linear::load(st, &format!("{p}sig_head"), max_sigs, z_dim)?;
        let part_w = format!("{p}part_head.weight");
        let part_head = if num_parts > 0 && st.contains(&part_w) {
            Some(Linear::load(
                st,
                &format!("{p}part_head"),
                num_parts * z_dim,
                z_dim,
            )?)
        } else {
            None
        };
        Ok(Self {
            d_in,
            z_dim,
            max_sigs,
            num_parts,
            ln_in,
            fc1,
            fc2,
            ln_out,
            sig_head,
            part_head,
        })
    }

    pub fn d_in(&self) -> usize {
        self.d_in
    }

    /// Project a residual-stream hidden state `h ∈ R^{d_in}` directly into `(z_whole, parts, sig)`.
    pub fn project(&self, hidden: &[f32]) -> Result<ProjectedLatent> {
        ensure!(
            hidden.len() == self.d_in,
            "hidden_state len ({}) != expected d_in ({})",
            hidden.len(),
            self.d_in
        );
        ensure!(
            hidden.iter().all(|v| v.is_finite()),
            "hidden_state contains non-finite values"
        );
        let h_ln = self.ln_in.forward(hidden);
        let mut mid = self.fc1.forward(&h_ln);
        for v in &mut mid {
            *v = gelu_tanh(*v);
        }
        let raw_z = self.fc2.forward(&mid);
        let z_whole = self.ln_out.forward(&raw_z);
        let s_vec = self.sig_head.forward(&z_whole);
        let mut sig_logits = [0.0f32; MAX_TYPED_SIGS];
        sig_logits.copy_from_slice(&s_vec[..MAX_TYPED_SIGS]);
        let predicted_sig_id = sig_logits
            .iter()
            .enumerate()
            .max_by(|a, b| a.1.total_cmp(b.1))
            .map_or(0, |(idx, _)| idx.min(self.max_sigs - 1));

        let mut parts = Vec::new();
        if let Some(ref ph) = self.part_head {
            let flat = ph.forward(&z_whole);
            for chunk in flat.chunks_exact(self.z_dim).take(self.num_parts) {
                parts.push(chunk.to_vec());
            }
        }
        Ok(ProjectedLatent {
            z_whole,
            parts,
            sig_logits,
            predicted_sig_id,
        })
    }

    pub fn num_parts(&self) -> usize {
        self.num_parts
    }

    pub fn z_dim(&self) -> usize {
        self.z_dim
    }
}

#[derive(Clone, Debug)]
struct RemoryMemoryHead {
    num_parts: usize,
    d_model: usize,
    z_dim: usize,
    queries: Vec<f32>,
    cond_proj: Linear,
    k_proj: Linear,
    v_proj: Linear,
    out_proj: Linear,
    ln_out: LayerNorm,
    gate: Linear,
}

impl RemoryMemoryHead {
    fn load(st: &SafeTensors, num_parts: usize, d_model: usize, z_dim: usize) -> Result<Self> {
        let queries = st.tensor_f32("remory.queries", &[num_parts, d_model])?;
        let cond_proj = Linear::load(st, "remory.cond_proj", d_model, z_dim)?;
        let k_proj = Linear::load(st, "remory.k_proj", d_model, d_model)?;
        let v_proj = Linear::load(st, "remory.v_proj", d_model, d_model)?;
        let out_proj = Linear::load(st, "remory.out_proj", z_dim, d_model)?;
        let ln_out = LayerNorm::load(st, "remory.ln_out", z_dim)?;
        let gate = Linear::load(st, "remory.gate", z_dim, z_dim)?;
        Ok(Self {
            num_parts,
            d_model,
            z_dim,
            queries,
            cond_proj,
            k_proj,
            v_proj,
            out_proj,
            ln_out,
            gate,
        })
    }

    fn refine_parts(
        &self,
        h_seq: &[f32],
        seq_len: usize,
        z_cond: &[f32],
        base_parts: &[Vec<f32>],
    ) -> Vec<Vec<f32>> {
        let d = self.d_model;
        let c = self.cond_proj.forward(z_cond);
        let mut ks = Vec::with_capacity(seq_len);
        let mut vs = Vec::with_capacity(seq_len);
        for t in 0..seq_len {
            let ht = &h_seq[t * d..(t + 1) * d];
            ks.push(self.k_proj.forward(ht));
            vs.push(self.v_proj.forward(ht));
        }

        let inv_sqrt_d = 1.0f32 / (d as f32).sqrt();
        let mut out_parts = Vec::with_capacity(self.num_parts);
        let mut scores = vec![0.0f32; seq_len];
        for k in 0..self.num_parts {
            let q_base = &self.queries[k * d..(k + 1) * d];
            let mut max_s = f32::NEG_INFINITY;
            for (t, kt) in ks.iter().enumerate() {
                let mut dot = 0.0f32;
                for j in 0..d {
                    dot += (q_base[j] + c[j]) * kt[j];
                }
                let s = dot * inv_sqrt_d;
                scores[t] = s;
                if s > max_s {
                    max_s = s;
                }
            }
            let mut sum_w = 0.0f32;
            for s in &mut scores {
                let w = (*s - max_s).exp();
                *s = w;
                sum_w += w;
            }
            let inv_sum = 1.0f32 / sum_w.max(1e-12);
            let mut ctx = vec![0.0f32; d];
            for (&w, vt) in scores.iter().zip(vs.iter()) {
                let aw = w * inv_sum;
                for (dst, &v_val) in ctx.iter_mut().zip(vt.iter()) {
                    *dst += aw * v_val;
                }
            }
            let r = self.ln_out.forward(&self.out_proj.forward(&ctx));
            let g = self.gate.forward(&r);
            let mut part = vec![0.0f32; self.z_dim];
            for j in 0..self.z_dim {
                let sig = 1.0f32 / (1.0f32 + (-g[j]).exp());
                let base_v = base_parts
                    .get(k)
                    .and_then(|bp| bp.get(j).copied())
                    .unwrap_or(0.0);
                part[j] = base_v + sig * r[j];
            }
            out_parts.push(part);
        }
        out_parts
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum PoolMode {
    Last,
    MeanLast,
}

/// Compact causal byte Transformer mapping NL intent -> residual state -> `(z_whole, parts, sig_id)`.
#[derive(Clone, Debug)]
pub struct PromptLatentBridge {
    max_prompt_len: usize,
    d_model: usize,
    n_heads: usize,
    d_ff: usize,
    pool: PoolMode,
    tok_emb: Vec<f32>,
    pos_emb: Vec<f32>,
    blocks: Vec<TransformerBlock>,
    ln_f: LayerNorm,
    projector: LatentProjector,
    remory: Option<RemoryMemoryHead>,
}

impl PromptLatentBridge {
    pub fn from_file(path: &Path) -> Result<Self> {
        let st = SafeTensors::from_file(path)?;
        Self::from_safetensors(&st)
    }

    pub fn from_bytes(bytes: &[u8]) -> Result<Self> {
        let st = SafeTensors::from_bytes(bytes)?;
        Self::from_safetensors(&st)
    }

    pub fn from_safetensors(st: &SafeTensors) -> Result<Self> {
        let meta = st.metadata();
        let arch = meta
            .get("arch")
            .context("bridge safetensors missing `arch`")?;
        ensure!(
            arch == BRIDGE_ARCH,
            "unsupported bridge `arch`: expected `{BRIDGE_ARCH}`, got `{arch}`"
        );
        let parse_usize = |key: &str| -> Result<usize> {
            let raw = meta
                .get(key)
                .with_context(|| format!("bridge safetensors missing `{key}`"))?;
            raw.parse::<usize>()
                .with_context(|| format!("invalid integer `{key}`: `{raw}`"))
        };
        let vocab_size = parse_usize("vocab_size")?;
        let max_prompt_len = parse_usize("max_prompt_len")?;
        let d_model = parse_usize("d_model")?;
        let n_heads = parse_usize("n_heads")?;
        let n_layers = parse_usize("n_layers")?;
        let d_ff = parse_usize("d_ff")?;
        let pool = match meta.get("pool").map(String::as_str) {
            None | Some("last") => PoolMode::Last,
            Some("mean_last") => PoolMode::MeanLast,
            Some(other) => bail!("unsupported bridge `pool`: `{other}`"),
        };
        ensure!(vocab_size == NL_VOCAB_SIZE);
        ensure!(max_prompt_len >= 8 && d_model > 0 && d_model.is_multiple_of(n_heads));

        let tok_emb = st.tensor_f32("tok_emb.weight", &[vocab_size, d_model])?;
        let pos_emb = st.tensor_f32("pos_emb.weight", &[max_prompt_len, d_model])?;
        let mut blocks = Vec::with_capacity(n_layers);
        for i in 0..n_layers {
            blocks.push(TransformerBlock::load_block(st, i, d_model, d_ff)?);
        }
        let ln_f = LayerNorm::load(st, "ln_f", d_model)?;
        let projector = LatentProjector::from_safetensors(st, "proj")?;
        let remory = if st.contains("remory.queries") && projector.num_parts() > 0 {
            Some(RemoryMemoryHead::load(
                st,
                projector.num_parts(),
                d_model,
                projector.z_dim(),
            )?)
        } else {
            None
        };
        Ok(Self {
            max_prompt_len,
            d_model,
            n_heads,
            d_ff,
            pool,
            tok_emb,
            pos_emb,
            blocks,
            ln_f,
            projector,
            remory,
        })
    }

    pub fn encode_prompt(&self, prompt: &str) -> Result<ProjectedLatent> {
        self.encode_prompt_with_context(prompt, None)
    }

    /// Project a prompt into `(z_whole, parts, sig_logits)` with optional I/O summary conditioning
    /// for REMORY cross-attention residual parts (`arXiv:2610.11287`).
    pub fn encode_prompt_with_context(
        &self,
        prompt: &str,
        z_io_opt: Option<&[f32]>,
    ) -> Result<ProjectedLatent> {
        if let Some(z_io) = z_io_opt {
            ensure!(
                z_io.len() == self.projector.z_dim(),
                "z_io len ({}) != expected z_dim ({})",
                z_io.len(),
                self.projector.z_dim()
            );
            ensure!(
                z_io.iter().all(|v| v.is_finite()),
                "z_io contains non-finite values"
            );
        }

        let mut byte_ids: Vec<usize> = prompt
            .trim()
            .as_bytes()
            .iter()
            .take(self.max_prompt_len)
            .map(|&b| usize::from(if b < 128 { b } else { b'?' }))
            .collect();
        if byte_ids.is_empty() {
            byte_ids.push(usize::from(b' '));
        }
        let seq_len = byte_ids.len();
        let mut scratch = StepScratch::new_with_dims(self.d_model, self.d_ff, 1, seq_len);
        let mut kv = FlatKvCache::new(self.blocks.len(), seq_len, self.d_model);
        let d = self.d_model;
        let mut sum_h = if self.pool == PoolMode::MeanLast {
            vec![0.0f32; d]
        } else {
            Vec::new()
        };
        let mut h_seq = if self.remory.is_some() {
            Vec::with_capacity(seq_len * d)
        } else {
            Vec::new()
        };
        for (pos, &tok) in byte_ids.iter().enumerate() {
            let te = &self.tok_emb[tok * d..(tok + 1) * d];
            let pe = &self.pos_emb[pos * d..(pos + 1) * d];
            for ((dst, &t), &p) in scratch.x.iter_mut().zip(te.iter()).zip(pe.iter()) {
                *dst = t + p;
            }
            transformer_step_hidden_into(
                &self.blocks,
                &self.ln_f,
                self.d_model,
                self.n_heads,
                &mut scratch,
                &mut kv,
            );
            if self.pool == PoolMode::MeanLast {
                for (acc, &val) in sum_h.iter_mut().zip(scratch.h1.iter()) {
                    *acc += val;
                }
            }
            if self.remory.is_some() {
                h_seq.extend_from_slice(&scratch.h1);
            }
        }
        let mut proj = match self.pool {
            PoolMode::Last => self.projector.project(&scratch.h1)?,
            PoolMode::MeanLast => {
                let inv_len = 1.0f32 / (seq_len as f32);
                for (acc, &last_v) in sum_h.iter_mut().zip(scratch.h1.iter()) {
                    *acc = 0.5 * (*acc * inv_len) + 0.5 * last_v;
                }
                self.projector.project(&sum_h)?
            }
        };
        if let Some(ref rem) = self.remory {
            let z_cond = z_io_opt.unwrap_or(&proj.z_whole);
            proj.parts = rem.refine_parts(&h_seq, seq_len, z_cond, &proj.parts);
        }
        Ok(proj)
    }
}

#[allow(clippy::too_many_arguments)]
fn resampler_mha(
    q_seqs: &[Vec<f32>],
    kv_seqs: &[Vec<f32>],
    n_heads: usize,
    d_model: usize,
    q_proj: &Linear,
    k_proj: &Linear,
    v_proj: &Linear,
    o_proj: &Linear,
) -> Vec<Vec<f32>> {
    let q_len = q_seqs.len();
    let kv_len = kv_seqs.len();
    let d_head = d_model / n_heads;
    let scale = 1.0f32 / (d_head as f32).sqrt();

    let qs: Vec<Vec<f32>> = q_seqs.iter().map(|x| q_proj.forward(x)).collect();
    let ks: Vec<Vec<f32>> = kv_seqs.iter().map(|x| k_proj.forward(x)).collect();
    let vs: Vec<Vec<f32>> = kv_seqs.iter().map(|x| v_proj.forward(x)).collect();

    let mut out = Vec::with_capacity(q_len);
    for q_row in &qs {
        let mut cat = vec![0.0f32; d_model];
        for head in 0..n_heads {
            let off = head * d_head;
            let q_h = &q_row[off..off + d_head];
            let mut weights = Vec::with_capacity(kv_len);
            let mut max_s = f32::NEG_INFINITY;
            for k_row in &ks {
                let k_h = &k_row[off..off + d_head];
                let mut dot = 0.0f32;
                for m in 0..d_head {
                    dot += q_h[m] * k_h[m];
                }
                let s = dot * scale;
                if s > max_s {
                    max_s = s;
                }
                weights.push(s);
            }
            let mut sum_e = 0.0f32;
            for w in &mut weights {
                *w = (*w - max_s).exp();
                sum_e += *w;
            }
            let inv = 1.0 / sum_e.max(1e-12);
            for (w, v_row) in weights.iter().zip(vs.iter()) {
                let p = *w * inv;
                let v_h = &v_row[off..off + d_head];
                for m in 0..d_head {
                    cat[off + m] += p * v_h[m];
                }
            }
        }
        out.push(o_proj.forward(&cat));
    }
    out
}

#[derive(Clone, Debug)]
struct ResamplerBlock {
    ln_cross_q: LayerNorm,
    cross_q: Linear,
    cross_k: Linear,
    cross_v: Linear,
    cross_o: Linear,
    ln_self: LayerNorm,
    self_q: Linear,
    self_k: Linear,
    self_v: Linear,
    self_o: Linear,
    ln_ff: LayerNorm,
    ff_up: Linear,
    ff_down: Linear,
}

impl ResamplerBlock {
    fn load(st: &SafeTensors, prefix: &str, d_model: usize, d_ff: usize) -> Result<Self> {
        Ok(Self {
            ln_cross_q: LayerNorm::load(st, &format!("{prefix}.ln_cross_q"), d_model)?,
            cross_q: Linear::load(st, &format!("{prefix}.cross_q"), d_model, d_model)?,
            cross_k: Linear::load(st, &format!("{prefix}.cross_k"), d_model, d_model)?,
            cross_v: Linear::load(st, &format!("{prefix}.cross_v"), d_model, d_model)?,
            cross_o: Linear::load(st, &format!("{prefix}.cross_o"), d_model, d_model)?,
            ln_self: LayerNorm::load(st, &format!("{prefix}.ln_self"), d_model)?,
            self_q: Linear::load(st, &format!("{prefix}.self_q"), d_model, d_model)?,
            self_k: Linear::load(st, &format!("{prefix}.self_k"), d_model, d_model)?,
            self_v: Linear::load(st, &format!("{prefix}.self_v"), d_model, d_model)?,
            self_o: Linear::load(st, &format!("{prefix}.self_o"), d_model, d_model)?,
            ln_ff: LayerNorm::load(st, &format!("{prefix}.ln_ff"), d_model)?,
            ff_up: Linear::load(st, &format!("{prefix}.ff_up"), d_ff, d_model)?,
            ff_down: Linear::load(st, &format!("{prefix}.ff_down"), d_model, d_ff)?,
        })
    }
}

/// Multi-token cross-attention resampler mapping `H[0..T] ∈ R^{T × d_in}` into `(z_whole, parts[K], sig)`.
#[derive(Clone, Debug)]
pub struct LatentResampler {
    d_in: usize,
    d_model: usize,
    num_slots: usize,
    n_heads: usize,
    max_seq_len: usize,
    max_sigs: usize,
    ln_in: LayerNorm,
    in_proj: Linear,
    pos_emb: Vec<f32>,
    kv_ln: LayerNorm,
    slot_queries: Vec<f32>,
    blocks: Vec<ResamplerBlock>,
    parts_ln: LayerNorm,
    part_out_proj: Linear,
    whole_proj: Linear,
    sig_head: Linear,
}

impl LatentResampler {
    pub fn from_file(path: &Path) -> Result<Self> {
        let st = SafeTensors::from_file(path)?;
        Self::from_safetensors(&st)
    }

    pub fn from_bytes(bytes: &[u8]) -> Result<Self> {
        let st = SafeTensors::from_bytes(bytes)?;
        Self::from_safetensors(&st)
    }

    pub fn from_safetensors(st: &SafeTensors) -> Result<Self> {
        let meta = st.metadata();
        let arch = meta
            .get("arch")
            .context("resampler safetensors missing `arch`")?;
        ensure!(
            arch == RESAMPLER_ARCH,
            "unsupported resampler `arch`: expected `{RESAMPLER_ARCH}`, got `{arch}`"
        );
        let parse_usize = |key: &str, default: Option<usize>| -> Result<usize> {
            match meta.get(key) {
                Some(raw) => raw
                    .parse::<usize>()
                    .with_context(|| format!("invalid integer in metadata `{key}`: `{raw}`")),
                None => default.with_context(|| format!("safetensors missing `{key}`")),
            }
        };
        let d_in = parse_usize("d_in", None)?;
        let d_model = parse_usize("d_model", Some(EMBEDDING_DIM))?;
        let num_slots = parse_usize("num_slots", Some(8))?;
        let n_layers = parse_usize("n_layers", Some(2))?;
        let n_heads = parse_usize("n_heads", Some(4))?;
        let d_ff = parse_usize("d_ff", Some(512))?;
        let max_seq_len = parse_usize("max_seq_len", Some(64))?;
        let max_sigs = parse_usize("max_sigs", Some(MAX_TYPED_SIGS))?;

        ensure!(
            d_model == EMBEDDING_DIM,
            "resampler d_model ({d_model}) != EMBEDDING_DIM ({EMBEDDING_DIM})"
        );
        ensure!(
            n_heads > 0 && d_model.is_multiple_of(n_heads),
            "d_model ({d_model}) must be divisible by n_heads ({n_heads})"
        );
        ensure!(
            (1..=32).contains(&num_slots),
            "num_slots ({num_slots}) out of bounds (1..=32)"
        );
        ensure!(
            (1..=8).contains(&n_layers),
            "n_layers ({n_layers}) out of bounds (1..=8)"
        );
        ensure!(
            (1..=512).contains(&max_seq_len),
            "max_seq_len ({max_seq_len}) out of bounds (1..=512)"
        );
        ensure!(
            max_sigs == MAX_TYPED_SIGS,
            "resampler max_sigs ({max_sigs}) != MAX_TYPED_SIGS ({MAX_TYPED_SIGS})"
        );

        let ln_in = LayerNorm::load(st, "ln_in", d_in)?;
        let in_proj = Linear::load(st, "in_proj", d_model, d_in)?;
        let pos_emb = st.tensor_f32("pos_emb", &[max_seq_len, d_model])?;
        let kv_ln = LayerNorm::load(st, "kv_ln", d_model)?;
        let slot_queries = st.tensor_f32("slot_queries", &[num_slots, d_model])?;
        let mut blocks = Vec::with_capacity(n_layers);
        for li in 0..n_layers {
            blocks.push(ResamplerBlock::load(
                st,
                &format!("blocks.{li}"),
                d_model,
                d_ff,
            )?);
        }
        let parts_ln = LayerNorm::load(st, "parts_ln", d_model)?;
        let part_out_proj = Linear::load(st, "part_out_proj", d_model, d_model)?;
        let whole_proj = Linear::load(st, "whole_proj", d_model, d_model)?;
        let sig_head = Linear::load(st, "sig_head", max_sigs, d_model)?;

        Ok(Self {
            d_in,
            d_model,
            num_slots,
            n_heads,
            max_seq_len,
            max_sigs,
            ln_in,
            in_proj,
            pos_emb,
            kv_ln,
            slot_queries,
            blocks,
            parts_ln,
            part_out_proj,
            whole_proj,
            sig_head,
        })
    }

    pub fn d_in(&self) -> usize {
        self.d_in
    }

    pub fn num_slots(&self) -> usize {
        self.num_slots
    }

    pub fn max_seq_len(&self) -> usize {
        self.max_seq_len
    }

    /// Project a multi-token sequence `hidden_seq[0..T]` (`R^{d_in}`) into `(z_whole, parts, sig)`.
    pub fn project_sequence(&self, hidden_seq: &[&[f32]]) -> Result<ProjectedLatent> {
        ensure!(
            !hidden_seq.is_empty(),
            "hidden_states sequence must be non-empty"
        );
        let seq_len = hidden_seq.len().min(self.max_seq_len);
        let d_model = self.d_model;
        let mut kv = Vec::with_capacity(seq_len);
        for (t, &tok) in hidden_seq.iter().take(seq_len).enumerate() {
            ensure!(
                tok.len() == self.d_in,
                "hidden_states[{t}] len ({}) != expected d_in ({})",
                tok.len(),
                self.d_in
            );
            ensure!(
                tok.iter().all(|v| v.is_finite()),
                "hidden_states[{t}] contains non-finite values"
            );
            let h_n = self.ln_in.forward(tok);
            let mut proj = self.in_proj.forward(&h_n);
            let pos = &self.pos_emb[t * d_model..(t + 1) * d_model];
            for (dst, &pe) in proj.iter_mut().zip(pos.iter()) {
                *dst += pe;
            }
            kv.push(self.kv_ln.forward(&proj));
        }

        let mut q: Vec<Vec<f32>> = self
            .slot_queries
            .chunks_exact(d_model)
            .map(<[f32]>::to_vec)
            .collect();

        for block in &self.blocks {
            let qn: Vec<Vec<f32>> = q.iter().map(|s| block.ln_cross_q.forward(s)).collect();
            let cross_delta = resampler_mha(
                &qn,
                &kv,
                self.n_heads,
                d_model,
                &block.cross_q,
                &block.cross_k,
                &block.cross_v,
                &block.cross_o,
            );
            for (dst, delta) in q.iter_mut().zip(cross_delta.iter()) {
                for (a, &b) in dst.iter_mut().zip(delta.iter()) {
                    *a += b;
                }
            }

            let qs: Vec<Vec<f32>> = q.iter().map(|s| block.ln_self.forward(s)).collect();
            let self_delta = resampler_mha(
                &qs,
                &qs,
                self.n_heads,
                d_model,
                &block.self_q,
                &block.self_k,
                &block.self_v,
                &block.self_o,
            );
            for (dst, delta) in q.iter_mut().zip(self_delta.iter()) {
                for (a, &b) in dst.iter_mut().zip(delta.iter()) {
                    *a += b;
                }
            }

            for slot in &mut q {
                let fn_in = block.ln_ff.forward(slot);
                let mut mid = block.ff_up.forward(&fn_in);
                for v in &mut mid {
                    *v = gelu_tanh(*v);
                }
                let ff_delta = block.ff_down.forward(&mid);
                for (a, &b) in slot.iter_mut().zip(ff_delta.iter()) {
                    *a += b;
                }
            }
        }

        let q_norm: Vec<Vec<f32>> = q.iter().map(|s| self.parts_ln.forward(s)).collect();
        let parts: Vec<Vec<f32>> = q_norm
            .iter()
            .map(|s| self.part_out_proj.forward(s))
            .collect();
        let mut mean_q = vec![0.0f32; d_model];
        let inv_slots = 1.0f32 / (self.num_slots as f32);
        for slot in &q_norm {
            for (dst, &v) in mean_q.iter_mut().zip(slot.iter()) {
                *dst += v * inv_slots;
            }
        }
        let z_whole = self.whole_proj.forward(&mean_q);
        let s_vec = self.sig_head.forward(&z_whole);
        let mut sig_logits = [0.0f32; MAX_TYPED_SIGS];
        sig_logits.copy_from_slice(&s_vec[..MAX_TYPED_SIGS]);
        let predicted_sig_id = sig_logits
            .iter()
            .enumerate()
            .max_by(|a, b| a.1.total_cmp(b.1))
            .map_or(0, |(idx, _)| idx.min(self.max_sigs - 1));

        Ok(ProjectedLatent {
            z_whole,
            parts,
            sig_logits,
            predicted_sig_id,
        })
    }
}

/// Projects Wasm execution feedback `(z_obs, z_spec, pass_rate)` into LLM residual soft tokens.
///
/// Produces `num_tokens` soft embeddings in `R^{d_out}` (`4 × 896` by default) injected
/// directly into the LLM mid-layer hidden sequence (`H_8`) for in-latent Turn-2 refinement.
#[derive(Clone, Debug)]
pub struct LatentFeedbackProjector {
    z_dim: usize,
    d_hid: usize,
    d_out: usize,
    num_tokens: usize,
    ln_in: LayerNorm,
    fc1: Linear,
    fc2: Linear,
    fc_out: Linear,
    pos_emb: Vec<f32>,
    ln_out: LayerNorm,
}

impl LatentFeedbackProjector {
    pub fn from_file(path: impl AsRef<Path>) -> Result<Self> {
        let st = SafeTensors::from_file(path.as_ref())?;
        Self::from_safetensors(&st)
    }

    pub fn from_bytes(bytes: &[u8]) -> Result<Self> {
        let st = SafeTensors::from_bytes(bytes)?;
        Self::from_safetensors(&st)
    }

    pub fn from_safetensors(st: &SafeTensors) -> Result<Self> {
        let meta = st.metadata();
        let arch = meta.get("arch").map_or("", String::as_str);
        ensure!(
            arch == FEEDBACK_PROJ_ARCH,
            "unexpected LatentFeedbackProjector arch `{arch}` (expected `{FEEDBACK_PROJ_ARCH}`)"
        );
        let parse_usize = |key: &str, default: usize| -> Result<usize> {
            match meta.get(key) {
                Some(raw) => raw
                    .parse::<usize>()
                    .with_context(|| format!("invalid integer in metadata `{key}`: `{raw}`")),
                None => Ok(default),
            }
        };
        let z_dim = parse_usize("z_dim", EMBEDDING_DIM)?;
        let d_hid = parse_usize("d_hid", 512)?;
        let d_out = parse_usize("d_out", 896)?;
        let num_tokens = parse_usize("num_tokens", 4)?;
        ensure!(
            z_dim == EMBEDDING_DIM,
            "LatentFeedbackProjector z_dim ({z_dim}) != EMBEDDING_DIM ({EMBEDDING_DIM})"
        );
        ensure!(
            d_hid > 0 && d_out > 0 && num_tokens > 0,
            "dimensions must be positive"
        );

        let d_in = 3 * z_dim + 1;
        let ln_in = LayerNorm::load(st, "ln_in", d_in)?;
        let fc1 = Linear::load(st, "fc1", d_hid, d_in)?;
        let fc2 = Linear::load(st, "fc2", d_hid, d_hid)?;
        let fc_out = Linear::load(st, "fc_out", num_tokens * d_out, d_hid)?;
        let pos_emb = st.tensor_f32("pos_emb", &[num_tokens, d_out])?;
        let ln_out = LayerNorm::load(st, "ln_out", d_out)?;

        Ok(Self {
            z_dim,
            d_hid,
            d_out,
            num_tokens,
            ln_in,
            fc1,
            fc2,
            fc_out,
            pos_emb,
            ln_out,
        })
    }

    pub fn z_dim(&self) -> usize {
        self.z_dim
    }

    pub fn d_hid(&self) -> usize {
        self.d_hid
    }

    pub fn d_out(&self) -> usize {
        self.d_out
    }

    pub fn num_tokens(&self) -> usize {
        self.num_tokens
    }

    /// Map `(z_obs, z_spec, pass_rate)` into `[num_tokens][d_out]` soft tokens for `H_8`.
    pub fn project(&self, z_obs: &[f32], z_spec: &[f32], pass_rate: f32) -> Result<Vec<Vec<f32>>> {
        ensure!(
            z_obs.len() == self.z_dim,
            "z_obs len ({}) != expected z_dim ({})",
            z_obs.len(),
            self.z_dim
        );
        ensure!(
            z_spec.len() == self.z_dim,
            "z_spec len ({}) != expected z_dim ({})",
            z_spec.len(),
            self.z_dim
        );
        ensure!(
            pass_rate.is_finite()
                && z_obs.iter().all(|v| v.is_finite())
                && z_spec.iter().all(|v| v.is_finite()),
            "feedback projector inputs must be finite"
        );

        let mut x = Vec::with_capacity(3 * self.z_dim + 1);
        x.extend_from_slice(z_obs);
        x.extend_from_slice(z_spec);
        for (&s, &o) in z_spec.iter().zip(z_obs.iter()) {
            x.push(s - o);
        }
        x.push(pass_rate);

        let h0 = self.ln_in.forward(&x);
        let mut h1 = self.fc1.forward(&h0);
        for v in &mut h1 {
            *v = gelu_tanh(*v);
        }
        let mut h2 = self.fc2.forward(&h1);
        for v in &mut h2 {
            *v = gelu_tanh(*v);
        }
        let flat = self.fc_out.forward(&h2);

        let mut tokens = Vec::with_capacity(self.num_tokens);
        for k in 0..self.num_tokens {
            let chunk = &flat[k * self.d_out..(k + 1) * self.d_out];
            let pos = &self.pos_emb[k * self.d_out..(k + 1) * self.d_out];
            let mut sum = Vec::with_capacity(self.d_out);
            for (&c, &p) in chunk.iter().zip(pos.iter()) {
                sum.push(c + p);
            }
            tokens.push(self.ln_out.forward(&sum));
        }
        Ok(tokens)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::safetensors::encode_test_safetensors;
    use std::collections::BTreeMap;

    #[test]
    fn synthetic_llm_latent_adapter_and_prompt_bridge_project_valid_latents() {
        // 1. Test standalone LatentProjector with d_in = 2048 (Qwen4 residual dim)
        let d_in = 2048usize;
        let d_hid = 256usize;
        let z_dim = EMBEDDING_DIM;
        let mut a_meta = BTreeMap::new();
        a_meta.insert("arch".into(), ADAPTER_ARCH.into());
        a_meta.insert("d_in".into(), d_in.to_string());
        a_meta.insert("d_hid".into(), d_hid.to_string());
        a_meta.insert("z_dim".into(), z_dim.to_string());
        a_meta.insert("max_sigs".into(), MAX_TYPED_SIGS.to_string());
        a_meta.insert("num_parts".into(), "4".into());
        let a_tensors: Vec<(&str, Vec<usize>, Vec<f32>)> = vec![
            ("ln_in.weight", vec![d_in], vec![1.0; d_in]),
            ("ln_in.bias", vec![d_in], vec![0.0; d_in]),
            ("fc1.weight", vec![d_hid, d_in], vec![0.005; d_hid * d_in]),
            ("fc1.bias", vec![d_hid], vec![0.0; d_hid]),
            ("fc2.weight", vec![z_dim, d_hid], vec![0.01; z_dim * d_hid]),
            ("fc2.bias", vec![z_dim], vec![0.0; z_dim]),
            ("ln_out.weight", vec![z_dim], vec![1.0; z_dim]),
            ("ln_out.bias", vec![z_dim], vec![0.0; z_dim]),
            (
                "sig_head.weight",
                vec![MAX_TYPED_SIGS, z_dim],
                vec![0.02; MAX_TYPED_SIGS * z_dim],
            ),
            (
                "sig_head.bias",
                vec![MAX_TYPED_SIGS],
                vec![0.0; MAX_TYPED_SIGS],
            ),
            (
                "part_head.weight",
                vec![4 * z_dim, z_dim],
                vec![0.01; 4 * z_dim * z_dim],
            ),
            ("part_head.bias", vec![4 * z_dim], vec![0.0; 4 * z_dim]),
        ];
        let a_bytes = encode_test_safetensors(&a_meta, &a_tensors);
        let proj = LatentProjector::from_bytes(&a_bytes).expect("load qwen4-dim adapter");
        assert_eq!(proj.d_in(), 2048);
        let h_llm: Vec<f32> = (0..d_in).map(|i| ((i % 17) as f32 - 8.0) * 0.1).collect();
        let out = proj.project(&h_llm).expect("project hidden state");
        assert_eq!(out.z_whole.len(), EMBEDDING_DIM);
        assert_eq!(out.parts.len(), 4);
        assert!(out.z_whole.iter().all(|v| v.is_finite()));

        // 2. Test PromptLatentBridge byte transformer -> projected latent
        let d_model = 16usize;
        let d_ff = 32usize;
        let max_prompt_len = 24usize;
        let mut b_meta = BTreeMap::new();
        b_meta.insert("arch".into(), BRIDGE_ARCH.into());
        b_meta.insert("vocab_size".into(), NL_VOCAB_SIZE.to_string());
        b_meta.insert("max_prompt_len".into(), max_prompt_len.to_string());
        b_meta.insert("d_model".into(), d_model.to_string());
        b_meta.insert("n_heads".into(), "2".into());
        b_meta.insert("n_layers".into(), "1".into());
        b_meta.insert("d_ff".into(), d_ff.to_string());
        b_meta.insert("d_hid".into(), "32".into());
        b_meta.insert("z_dim".into(), z_dim.to_string());
        b_meta.insert("max_sigs".into(), MAX_TYPED_SIGS.to_string());
        b_meta.insert("num_parts".into(), "4".into());
        let vary = |n: usize, scale: f32| -> Vec<f32> {
            (0..n)
                .map(|i| (((i * 7 + 3) % 19) as f32 - 9.0) * scale)
                .collect()
        };
        let b_tensors: Vec<(&str, Vec<usize>, Vec<f32>)> = vec![
            (
                "tok_emb.weight",
                vec![NL_VOCAB_SIZE, d_model],
                vary(NL_VOCAB_SIZE * d_model, 0.02),
            ),
            (
                "pos_emb.weight",
                vec![max_prompt_len, d_model],
                vary(max_prompt_len * d_model, 0.01),
            ),
            ("blocks.0.ln1.weight", vec![d_model], vec![1.0; d_model]),
            ("blocks.0.ln1.bias", vec![d_model], vec![0.0; d_model]),
            (
                "blocks.0.qkv.weight",
                vec![3 * d_model, d_model],
                vary(3 * d_model * d_model, 0.01),
            ),
            (
                "blocks.0.qkv.bias",
                vec![3 * d_model],
                vec![0.0; 3 * d_model],
            ),
            (
                "blocks.0.out_proj.weight",
                vec![d_model, d_model],
                vary(d_model * d_model, 0.01),
            ),
            ("blocks.0.out_proj.bias", vec![d_model], vec![0.0; d_model]),
            ("blocks.0.ln2.weight", vec![d_model], vec![1.0; d_model]),
            ("blocks.0.ln2.bias", vec![d_model], vec![0.0; d_model]),
            (
                "blocks.0.fc1.weight",
                vec![d_ff, d_model],
                vary(d_ff * d_model, 0.01),
            ),
            ("blocks.0.fc1.bias", vec![d_ff], vec![0.0; d_ff]),
            (
                "blocks.0.fc2.weight",
                vec![d_model, d_ff],
                vary(d_model * d_ff, 0.01),
            ),
            ("blocks.0.fc2.bias", vec![d_model], vec![0.0; d_model]),
            ("ln_f.weight", vec![d_model], vec![1.0; d_model]),
            ("ln_f.bias", vec![d_model], vec![0.0; d_model]),
            ("proj.ln_in.weight", vec![d_model], vec![1.0; d_model]),
            ("proj.ln_in.bias", vec![d_model], vec![0.0; d_model]),
            (
                "proj.fc1.weight",
                vec![32, d_model],
                vary(32 * d_model, 0.02),
            ),
            ("proj.fc1.bias", vec![32], vec![0.0; 32]),
            ("proj.fc2.weight", vec![z_dim, 32], vary(z_dim * 32, 0.01)),
            ("proj.fc2.bias", vec![z_dim], vec![0.0; z_dim]),
            ("proj.ln_out.weight", vec![z_dim], vec![1.0; z_dim]),
            ("proj.ln_out.bias", vec![z_dim], vec![0.0; z_dim]),
            (
                "proj.sig_head.weight",
                vec![MAX_TYPED_SIGS, z_dim],
                vary(MAX_TYPED_SIGS * z_dim, 0.01),
            ),
            (
                "proj.sig_head.bias",
                vec![MAX_TYPED_SIGS],
                vec![0.0; MAX_TYPED_SIGS],
            ),
            (
                "proj.part_head.weight",
                vec![4 * z_dim, z_dim],
                vary(4 * z_dim * z_dim, 0.01),
            ),
            ("proj.part_head.bias", vec![4 * z_dim], vec![0.0; 4 * z_dim]),
        ];
        let b_bytes = encode_test_safetensors(&b_meta, &b_tensors);
        let bridge = PromptLatentBridge::from_bytes(&b_bytes).expect("load prompt bridge");
        let proj_a = bridge
            .encode_prompt("add two i64 integers")
            .expect("encode prompt a");
        let proj_b = bridge
            .encode_prompt("add two i64 integers")
            .expect("encode prompt b");
        assert_eq!(proj_a, proj_b);
        assert_eq!(proj_a.z_whole.len(), EMBEDDING_DIM);
        assert_eq!(proj_a.parts.len(), 4);

        // 3. Test PromptLatentBridge with `"pool": "mean_last"`
        b_meta.insert("pool".into(), "mean_last".into());
        let b_mean_bytes = encode_test_safetensors(&b_meta, &b_tensors);
        let bridge_mean =
            PromptLatentBridge::from_bytes(&b_mean_bytes).expect("load mean_last bridge");
        let proj_m1 = bridge_mean
            .encode_prompt("add two i64 integers")
            .expect("encode prompt mean_last 1");
        let proj_m2 = bridge_mean
            .encode_prompt("add two i64 integers")
            .expect("encode prompt mean_last 2");
        assert_eq!(proj_m1, proj_m2);
        assert_eq!(proj_m1.z_whole.len(), EMBEDDING_DIM);
        assert_eq!(proj_m1.parts.len(), 4);
        assert!(proj_m1.z_whole.iter().all(|v| v.is_finite()));
        assert_ne!(proj_m1.z_whole, proj_a.z_whole);

        // 4. Test REMORY cross-attention residual prefix head
        let mut r_tensors = b_tensors;
        r_tensors.extend(vec![
            ("remory.queries", vec![4, d_model], vary(4 * d_model, 0.03)),
            (
                "remory.cond_proj.weight",
                vec![d_model, z_dim],
                vary(d_model * z_dim, 0.02),
            ),
            ("remory.cond_proj.bias", vec![d_model], vec![0.0; d_model]),
            (
                "remory.k_proj.weight",
                vec![d_model, d_model],
                vary(d_model * d_model, 0.02),
            ),
            ("remory.k_proj.bias", vec![d_model], vec![0.0; d_model]),
            (
                "remory.v_proj.weight",
                vec![d_model, d_model],
                vary(d_model * d_model, 0.02),
            ),
            ("remory.v_proj.bias", vec![d_model], vec![0.0; d_model]),
            (
                "remory.out_proj.weight",
                vec![z_dim, d_model],
                vary(z_dim * d_model, 0.02),
            ),
            ("remory.out_proj.bias", vec![z_dim], vec![0.0; z_dim]),
            ("remory.ln_out.weight", vec![z_dim], vec![1.0; z_dim]),
            ("remory.ln_out.bias", vec![z_dim], vec![0.0; z_dim]),
            (
                "remory.gate.weight",
                vec![z_dim, z_dim],
                vary(z_dim * z_dim, 0.01),
            ),
            ("remory.gate.bias", vec![z_dim], vec![0.0; z_dim]),
        ]);
        let r_bytes = encode_test_safetensors(&b_meta, &r_tensors);
        let bridge_rem = PromptLatentBridge::from_bytes(&r_bytes).expect("load remory bridge");
        let z_io: Vec<f32> = (0..z_dim).map(|i| ((i % 11) as f32 - 5.0) * 0.25).collect();
        let rem_a = bridge_rem
            .encode_prompt("add two i64 integers")
            .expect("remory prompt zs");
        let rem_b = bridge_rem
            .encode_prompt_with_context("add two i64 integers", Some(&z_io))
            .expect("remory prompt io");
        let rem_c = bridge_rem
            .encode_prompt_with_context("add two i64 integers", Some(&z_io))
            .expect("remory prompt io repeat");
        assert_eq!(rem_b, rem_c);
        assert_eq!(rem_b.parts.len(), 4);
        assert!(rem_b.parts.iter().flatten().all(|v| v.is_finite()));
        assert_ne!(rem_a.parts, rem_b.parts);
    }

    #[test]
    fn synthetic_latent_resampler_projects_variable_length_sequences_deterministically() {
        let d_in = 16usize;
        let d_model = EMBEDDING_DIM;
        let num_slots = 8usize;
        let n_heads = 4usize;
        let d_ff = 64usize;
        let max_seq_len = 12usize;
        let mut meta = BTreeMap::new();
        meta.insert("arch".into(), RESAMPLER_ARCH.into());
        meta.insert("d_in".into(), d_in.to_string());
        meta.insert("d_model".into(), d_model.to_string());
        meta.insert("num_slots".into(), num_slots.to_string());
        meta.insert("n_layers".into(), "1".into());
        meta.insert("n_heads".into(), n_heads.to_string());
        meta.insert("d_ff".into(), d_ff.to_string());
        meta.insert("max_seq_len".into(), max_seq_len.to_string());
        meta.insert("max_sigs".into(), MAX_TYPED_SIGS.to_string());

        let vary = |n: usize, scale: f32| -> Vec<f32> {
            (0..n)
                .map(|i| (((i * 11 + 5) % 23) as f32 - 11.0) * scale)
                .collect()
        };
        let tensors: Vec<(&str, Vec<usize>, Vec<f32>)> = vec![
            ("ln_in.weight", vec![d_in], vec![1.0; d_in]),
            ("ln_in.bias", vec![d_in], vec![0.0; d_in]),
            (
                "in_proj.weight",
                vec![d_model, d_in],
                vary(d_model * d_in, 0.02),
            ),
            ("in_proj.bias", vec![d_model], vec![0.0; d_model]),
            (
                "pos_emb",
                vec![max_seq_len, d_model],
                vary(max_seq_len * d_model, 0.01),
            ),
            ("kv_ln.weight", vec![d_model], vec![1.0; d_model]),
            ("kv_ln.bias", vec![d_model], vec![0.0; d_model]),
            (
                "slot_queries",
                vec![num_slots, d_model],
                vary(num_slots * d_model, 0.03),
            ),
            (
                "blocks.0.ln_cross_q.weight",
                vec![d_model],
                vec![1.0; d_model],
            ),
            (
                "blocks.0.ln_cross_q.bias",
                vec![d_model],
                vec![0.0; d_model],
            ),
            (
                "blocks.0.cross_q.weight",
                vec![d_model, d_model],
                vary(d_model * d_model, 0.01),
            ),
            ("blocks.0.cross_q.bias", vec![d_model], vec![0.0; d_model]),
            (
                "blocks.0.cross_k.weight",
                vec![d_model, d_model],
                vary(d_model * d_model, 0.01),
            ),
            ("blocks.0.cross_k.bias", vec![d_model], vec![0.0; d_model]),
            (
                "blocks.0.cross_v.weight",
                vec![d_model, d_model],
                vary(d_model * d_model, 0.01),
            ),
            ("blocks.0.cross_v.bias", vec![d_model], vec![0.0; d_model]),
            (
                "blocks.0.cross_o.weight",
                vec![d_model, d_model],
                vary(d_model * d_model, 0.01),
            ),
            ("blocks.0.cross_o.bias", vec![d_model], vec![0.0; d_model]),
            ("blocks.0.ln_self.weight", vec![d_model], vec![1.0; d_model]),
            ("blocks.0.ln_self.bias", vec![d_model], vec![0.0; d_model]),
            (
                "blocks.0.self_q.weight",
                vec![d_model, d_model],
                vary(d_model * d_model, 0.01),
            ),
            ("blocks.0.self_q.bias", vec![d_model], vec![0.0; d_model]),
            (
                "blocks.0.self_k.weight",
                vec![d_model, d_model],
                vary(d_model * d_model, 0.01),
            ),
            ("blocks.0.self_k.bias", vec![d_model], vec![0.0; d_model]),
            (
                "blocks.0.self_v.weight",
                vec![d_model, d_model],
                vary(d_model * d_model, 0.01),
            ),
            ("blocks.0.self_v.bias", vec![d_model], vec![0.0; d_model]),
            (
                "blocks.0.self_o.weight",
                vec![d_model, d_model],
                vary(d_model * d_model, 0.01),
            ),
            ("blocks.0.self_o.bias", vec![d_model], vec![0.0; d_model]),
            ("blocks.0.ln_ff.weight", vec![d_model], vec![1.0; d_model]),
            ("blocks.0.ln_ff.bias", vec![d_model], vec![0.0; d_model]),
            (
                "blocks.0.ff_up.weight",
                vec![d_ff, d_model],
                vary(d_ff * d_model, 0.01),
            ),
            ("blocks.0.ff_up.bias", vec![d_ff], vec![0.0; d_ff]),
            (
                "blocks.0.ff_down.weight",
                vec![d_model, d_ff],
                vary(d_model * d_ff, 0.01),
            ),
            ("blocks.0.ff_down.bias", vec![d_model], vec![0.0; d_model]),
            ("parts_ln.weight", vec![d_model], vec![1.0; d_model]),
            ("parts_ln.bias", vec![d_model], vec![0.0; d_model]),
            (
                "part_out_proj.weight",
                vec![d_model, d_model],
                vary(d_model * d_model, 0.01),
            ),
            ("part_out_proj.bias", vec![d_model], vec![0.0; d_model]),
            (
                "whole_proj.weight",
                vec![d_model, d_model],
                vary(d_model * d_model, 0.01),
            ),
            ("whole_proj.bias", vec![d_model], vec![0.0; d_model]),
            (
                "sig_head.weight",
                vec![MAX_TYPED_SIGS, d_model],
                vary(MAX_TYPED_SIGS * d_model, 0.02),
            ),
            (
                "sig_head.bias",
                vec![MAX_TYPED_SIGS],
                vec![0.0; MAX_TYPED_SIGS],
            ),
        ];

        let bytes = encode_test_safetensors(&meta, &tensors);
        let resampler = LatentResampler::from_bytes(&bytes).expect("load resampler");
        assert_eq!(resampler.d_in(), d_in);
        assert_eq!(resampler.num_slots(), num_slots);
        assert_eq!(resampler.max_seq_len(), max_seq_len);

        let tok0 = vec![0.3f32; d_in];
        let tok1 = (0..d_in).map(|i| (i as f32) * 0.05).collect::<Vec<_>>();
        let out_a = resampler
            .project_sequence(&[tok0.as_slice(), tok1.as_slice()])
            .expect("project seq a");
        let out_b = resampler
            .project_sequence(&[tok0.as_slice(), tok1.as_slice()])
            .expect("project seq b");
        assert_eq!(out_a, out_b);
        assert_eq!(out_a.z_whole.len(), d_model);
        assert_eq!(out_a.parts.len(), num_slots);
        assert!(out_a.z_whole.iter().all(|v| v.is_finite()));

        // Reversing tokens must change output because pos_emb + attention are order-sensitive
        let out_rev = resampler
            .project_sequence(&[tok1.as_slice(), tok0.as_slice()])
            .expect("project rev");
        assert_ne!(out_a.z_whole, out_rev.z_whole);

        // 6. Test synthetic LatentFeedbackProjector
        let fb_z_dim = EMBEDDING_DIM;
        let fb_hid = 16usize;
        let fb_out = 32usize;
        let fb_tok = 4usize;
        let fb_in = 3 * fb_z_dim + 1;
        let mut fb_meta = std::collections::BTreeMap::new();
        fb_meta.insert("arch".into(), FEEDBACK_PROJ_ARCH.into());
        fb_meta.insert("z_dim".into(), fb_z_dim.to_string());
        fb_meta.insert("d_hid".into(), fb_hid.to_string());
        fb_meta.insert("d_out".into(), fb_out.to_string());
        fb_meta.insert("num_tokens".into(), fb_tok.to_string());
        let fb_tensors = vec![
            ("ln_in.weight", vec![fb_in], vec![1.0; fb_in]),
            ("ln_in.bias", vec![fb_in], vec![0.0; fb_in]),
            (
                "fc1.weight",
                vec![fb_hid, fb_in],
                vary(fb_hid * fb_in, 0.02),
            ),
            ("fc1.bias", vec![fb_hid], vec![0.0; fb_hid]),
            (
                "fc2.weight",
                vec![fb_hid, fb_hid],
                vary(fb_hid * fb_hid, 0.03),
            ),
            ("fc2.bias", vec![fb_hid], vec![0.0; fb_hid]),
            (
                "fc_out.weight",
                vec![fb_tok * fb_out, fb_hid],
                vary(fb_tok * fb_out * fb_hid, 0.02),
            ),
            (
                "fc_out.bias",
                vec![fb_tok * fb_out],
                vec![0.0; fb_tok * fb_out],
            ),
            ("pos_emb", vec![fb_tok, fb_out], vary(fb_tok * fb_out, 0.05)),
            ("ln_out.weight", vec![fb_out], vec![1.0; fb_out]),
            ("ln_out.bias", vec![fb_out], vec![0.0; fb_out]),
        ];
        let fb_bytes = encode_test_safetensors(&fb_meta, &fb_tensors);
        let fb_proj = LatentFeedbackProjector::from_bytes(&fb_bytes).expect("load fb projector");
        assert_eq!(fb_proj.z_dim(), fb_z_dim);
        assert_eq!(fb_proj.d_hid(), fb_hid);
        assert_eq!(fb_proj.d_out(), fb_out);
        assert_eq!(fb_proj.num_tokens(), fb_tok);

        let z_obs_a = vec![0.1f32; fb_z_dim];
        let z_spec = (0..fb_z_dim).map(|i| (i as f32) * 0.01).collect::<Vec<_>>();
        let t_a1 = fb_proj
            .project(&z_obs_a, &z_spec, 0.25)
            .expect("fb project a1");
        let t_a2 = fb_proj
            .project(&z_obs_a, &z_spec, 0.25)
            .expect("fb project a2");
        assert_eq!(t_a1, t_a2);
        assert_eq!(t_a1.len(), fb_tok);
        assert!(t_a1
            .iter()
            .all(|row| row.len() == fb_out && row.iter().all(|v| v.is_finite())));
        let z_obs_b = vec![-0.4f32; fb_z_dim];
        let t_b = fb_proj
            .project(&z_obs_b, &z_spec, 1.0)
            .expect("fb project b");
        assert_ne!(t_a1, t_b);
    }
}
