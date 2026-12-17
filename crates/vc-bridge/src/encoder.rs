//! Pure-Rust specification encoder (`spec_encoder_v1` `DeepSets` & `spec_encoder_v2` Set-Transformer).
//!
//! Mirrors `SpecEncoder` / `SpecEncoderV2` in `mlx/model.py` 1:1 so zero-Python
//! `vectorc synth` starts latent search directly from the learned basin.

use std::path::Path;

use anyhow::{bail, ensure, Result};
use vc_ir::tokens::MAX_TOKEN_PARAMS;

use crate::decoder::EMBEDDING_DIM;
use crate::safetensors::SafeTensors;
use crate::transformer::{gelu_tanh, LayerNorm, Linear};

pub const MAX_SPEC_PAIRS: usize = 16;
pub const PAIR_FEAT_DIM: usize = 41;
pub(crate) const HIDDEN: usize = 256;
const V2_HEADS: usize = 4;

fn scalar_features(v: i32) -> [f32; 11] {
    let sign: f32 = match v.cmp(&0) {
        std::cmp::Ordering::Greater => 1.0,
        std::cmp::Ordering::Less => -1.0,
        std::cmp::Ordering::Equal => 0.0,
    };
    let abs_f = i64::from(v).abs() as f64;
    let slog = (f64::from(sign) * abs_f.ln_1p() / 22.0) as f32;
    let small = (f64::from(v) / 50.0).clamp(-2.0, 2.0) as f32;
    let mut out = [sign, slog, small, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0];
    for b in 0..8 {
        out[3 + b] = ((v >> b) & 1) as f32;
    }
    out
}

/// Featurize up to `MAX_SPEC_PAIRS` `(args, expect_i32)` pairs matching `mlx/model.py`.
pub fn encode_spec_pairs(
    num_params: usize,
    cases: &[(&[i32], i32)],
) -> (Vec<[f32; PAIR_FEAT_DIM]>, Vec<bool>) {
    let mut feats = vec![[0.0f32; PAIR_FEAT_DIM]; MAX_SPEC_PAIRS];
    let mut mask = vec![false; MAX_SPEC_PAIRS];
    let has_p0 = if num_params >= 1 { 1.0 } else { 0.0 };
    let has_p1 = if num_params >= 2 { 1.0 } else { 0.0 };

    for (idx, &(args, yi)) in cases.iter().take(MAX_SPEC_PAIRS).enumerate() {
        let a = args.first().copied().unwrap_or(0);
        let b = args.get(1).copied().unwrap_or(0);
        let fa = scalar_features(a);
        let fb = scalar_features(b);
        let fy = scalar_features(yi);
        let mut row = [0.0f32; PAIR_FEAT_DIM];
        row[0..11].copy_from_slice(&fa);
        row[11..22].copy_from_slice(&fb);
        row[22..33].copy_from_slice(&fy);
        row[33] = if yi == a { 1.0 } else { 0.0 };
        row[34] = if yi == b { 1.0 } else { 0.0 };
        row[35] = if yi == 0 { 1.0 } else { 0.0 };
        row[36] = if a < b { 1.0 } else { 0.0 };
        row[37] = if a == b { 1.0 } else { 0.0 };
        row[38] = if yi < 0 { 1.0 } else { 0.0 };
        row[39] = has_p0;
        row[40] = has_p1;
        feats[idx] = row;
        mask[idx] = true;
    }
    (feats, mask)
}

#[derive(Clone, Debug)]
pub(crate) struct EncoderAttnBlock {
    ln1: LayerNorm,
    qkv: Linear,
    out_proj: Linear,
    ln2: LayerNorm,
    fc1: Linear,
    fc2: Linear,
}

impl EncoderAttnBlock {
    pub(crate) fn load(st: &SafeTensors, prefix: &str) -> Result<Self> {
        Ok(Self {
            ln1: LayerNorm::load(st, &format!("{prefix}.ln1"), HIDDEN)?,
            qkv: Linear::load(st, &format!("{prefix}.qkv"), 3 * HIDDEN, HIDDEN)?,
            out_proj: Linear::load(st, &format!("{prefix}.out_proj"), HIDDEN, HIDDEN)?,
            ln2: LayerNorm::load(st, &format!("{prefix}.ln2"), HIDDEN)?,
            fc1: Linear::load(st, &format!("{prefix}.fc1"), HIDDEN * 2, HIDDEN)?,
            fc2: Linear::load(st, &format!("{prefix}.fc2"), HIDDEN, HIDDEN * 2)?,
        })
    }

    fn forward(&self, seq: &[[f32; HIDDEN]], mask: &[bool]) -> Vec<[f32; HIDDEN]> {
        let t = seq.len();
        let hd = HIDDEN / V2_HEADS;
        let scale = 1.0 / (hd as f32).sqrt();

        let mut qkvs = Vec::with_capacity(t);
        for tok in seq {
            let h1 = self.ln1.forward(tok);
            qkvs.push(self.qkv.forward(&h1));
        }

        let mut out_seq = vec![[0.0f32; HIDDEN]; t];
        for i in 0..t {
            let mut attn_cat = vec![0.0f32; HIDDEN];
            for head in 0..V2_HEADS {
                let off = head * hd;
                let q = &qkvs[i][off..off + hd];
                let mut scores = Vec::with_capacity(t);
                let mut max_s = f32::NEG_INFINITY;
                for (j, qkv_j) in qkvs.iter().enumerate() {
                    let k = &qkv_j[HIDDEN + off..HIDDEN + off + hd];
                    let mut dot = 0.0f32;
                    for m in 0..hd {
                        dot += q[m] * k[m];
                    }
                    let mut s = dot * scale;
                    if !mask[j] {
                        s -= 1e9;
                    }
                    if s > max_s {
                        max_s = s;
                    }
                    scores.push(s);
                }
                let mut sum_e = 0.0f32;
                for s in &mut scores {
                    *s = (*s - max_s).exp();
                    sum_e += *s;
                }
                let inv = 1.0 / sum_e;
                for (w, qkv_j) in scores.iter().zip(qkvs.iter()) {
                    let p = *w * inv;
                    let v = &qkv_j[2 * HIDDEN + off..2 * HIDDEN + off + hd];
                    for m in 0..hd {
                        attn_cat[off + m] += p * v[m];
                    }
                }
            }
            let proj = self.out_proj.forward(&attn_cat);
            let mut x1 = [0.0f32; HIDDEN];
            for d in 0..HIDDEN {
                x1[d] = seq[i][d] + proj[d];
            }
            let h2 = self.ln2.forward(&x1);
            let mut hid = self.fc1.forward(&h2);
            for v in &mut hid {
                *v = gelu_tanh(*v);
            }
            let mlp = self.fc2.forward(&hid);
            for d in 0..HIDDEN {
                out_seq[i][d] = x1[d] + mlp[d];
            }
        }
        out_seq
    }
}

/// Hierarchical spec encoding containing both the global latent `z_whole ∈ R^256` and
/// per-case sub-spec embeddings `parts` (`[K_active][256]`).
#[derive(Clone, Debug, PartialEq)]
pub struct SpecEncodingWithParts {
    pub z_whole: Vec<f32>,
    pub parts: Vec<Vec<f32>>,
}

#[derive(Clone, Debug)]
pub(crate) struct CaftPartAdapter {
    pub(crate) sub_fc: Linear,
    pub(crate) sub_ln: LayerNorm,
    pub(crate) adapter_fc1: Linear,
    pub(crate) adapter_fc2: Linear,
    pub(crate) adapter_ln: LayerNorm,
}

impl CaftPartAdapter {
    pub(crate) fn load(st: &SafeTensors, hidden: usize) -> Result<Self> {
        Ok(Self {
            sub_fc: Linear::load(st, "sub_fc", hidden, hidden)?,
            sub_ln: LayerNorm::load(st, "sub_ln", hidden)?,
            adapter_fc1: Linear::load(st, "adapter_fc1", hidden, hidden)?,
            adapter_fc2: Linear::load(st, "adapter_fc2", hidden, hidden)?,
            adapter_ln: LayerNorm::load(st, "adapter_ln", hidden)?,
        })
    }

    pub(crate) fn forward_pair(&self, h0: &[f32], hidden: usize) -> (Vec<f32>, [f32; HIDDEN]) {
        let mut s_sub = self.sub_fc.forward(h0);
        for v in &mut s_sub {
            *v = gelu_tanh(*v);
        }
        let s_sub = self.sub_ln.forward(&s_sub);
        let mut ad1 = self.adapter_fc1.forward(&s_sub);
        for v in &mut ad1 {
            *v = gelu_tanh(*v);
        }
        let ad2 = self.adapter_fc2.forward(&ad1);
        let mut sum = vec![0.0f32; hidden];
        for d in 0..hidden {
            sum[d] = s_sub[d] + ad2[d];
        }
        let ln = self.adapter_ln.forward(&sum);
        let mut arr = [0.0f32; HIDDEN];
        arr.copy_from_slice(&ln);
        (s_sub, arr)
    }
}

#[derive(Clone, Debug)]
pub(crate) struct WholeTransformerHead {
    pub(crate) attn1: EncoderAttnBlock,
    pub(crate) attn2: EncoderAttnBlock,
    pub(crate) attn_pool: Linear,
    pub(crate) param_emb: Vec<f32>,
    pub(crate) out_fc1: Linear,
    pub(crate) out_ln1: LayerNorm,
    pub(crate) out_fc2: Linear,
    pub(crate) out_ln2: LayerNorm,
}

impl WholeTransformerHead {
    pub(crate) fn load(st: &SafeTensors, param_emb: Vec<f32>, z_dim: usize) -> Result<Self> {
        Ok(Self {
            attn1: EncoderAttnBlock::load(st, "attn1")?,
            attn2: EncoderAttnBlock::load(st, "attn2")?,
            attn_pool: Linear::load(st, "attn_pool", 1, HIDDEN)?,
            param_emb,
            out_fc1: Linear::load(st, "out_fc1", HIDDEN, HIDDEN * 4)?,
            out_ln1: LayerNorm::load(st, "out_ln1", HIDDEN)?,
            out_fc2: Linear::load(st, "out_fc2", z_dim, HIDDEN)?,
            out_ln2: LayerNorm::load(st, "out_ln2", z_dim)?,
        })
    }
}

#[derive(Clone, Debug)]
struct EncoderV1Head {
    pair_fc1: Linear,
    pair_fc2: Linear,
    pair_fc3: Linear,
    param_emb: Vec<f32>,
    out_fc1: Linear,
    out_ln1: LayerNorm,
    out_fc2: Linear,
    out_ln2: LayerNorm,
}

#[derive(Clone, Debug)]
enum EncoderImpl {
    V1(Box<EncoderV1Head>),
    V2 {
        pair_fc1: Linear,
        pair_ln: LayerNorm,
        whole: Box<WholeTransformerHead>,
    },
    CaftV1 {
        pair_fc1: Linear,
        pair_ln: LayerNorm,
        adapter: Box<CaftPartAdapter>,
        whole: Box<WholeTransformerHead>,
    },
}

pub(crate) fn pool_transformer_to_latent(
    seq0: &[[f32; HIDDEN]],
    mask: &[bool],
    slot_idx: usize,
    z_dim: usize,
    head: &WholeTransformerHead,
) -> Result<(Vec<f32>, Vec<[f32; HIDDEN]>)> {
    let active_count = mask.iter().filter(|&&m| m).count().max(1) as f32;
    let seq = head.attn1.forward(seq0, mask);
    let seq = head.attn2.forward(&seq, mask);

    let mut mean_pool = [0.0f32; HIDDEN];
    let mut max_pool = [f32::NEG_INFINITY; HIDDEN];
    let mut gate_scores = Vec::with_capacity(MAX_SPEC_PAIRS);
    let mut max_g = f32::NEG_INFINITY;
    for (tok, &ok) in seq.iter().zip(mask.iter()) {
        let g = head.attn_pool.forward(tok)[0] + if ok { 0.0 } else { -1e9 };
        if g > max_g {
            max_g = g;
        }
        gate_scores.push(g);
        if ok {
            for d in 0..HIDDEN {
                mean_pool[d] += tok[d];
                if tok[d] > max_pool[d] {
                    max_pool[d] = tok[d];
                }
            }
        }
    }
    for m in &mut mean_pool {
        *m /= active_count;
    }
    if !mask.iter().any(|&ok| ok) {
        max_pool = [0.0f32; HIDDEN];
    }
    let mut sum_e = 0.0f32;
    for g in &mut gate_scores {
        *g = (*g - max_g).exp();
        sum_e += *g;
    }
    let inv_sum = if sum_e > 0.0 { 1.0 / sum_e } else { 1.0 };
    let mut attn_pooled = [0.0f32; HIDDEN];
    for (tok, g) in seq.iter().zip(gate_scores.iter()) {
        let w = *g * inv_sum;
        for d in 0..HIDDEN {
            attn_pooled[d] += w * tok[d];
        }
    }

    let p_off = slot_idx * HIDDEN;
    let mut cat = Vec::with_capacity(HIDDEN * 4);
    cat.extend_from_slice(&attn_pooled);
    cat.extend_from_slice(&mean_pool);
    cat.extend_from_slice(&max_pool);
    cat.extend_from_slice(&head.param_emb[p_off..p_off + HIDDEN]);

    let mut z = head.out_fc1.forward(&cat);
    for v in &mut z {
        *v = gelu_tanh(*v);
    }
    let z = head.out_ln1.forward(&z);
    let z = head.out_fc2.forward(&z);
    let out = head.out_ln2.forward(&z);
    ensure!(out.len() == z_dim);
    Ok((out, seq))
}

/// Zero-FFI `.safetensors` `SpecEncoder` mapping I/O examples -> `z in R^256`.
#[derive(Clone, Debug)]
pub struct SafetensorsSpecEncoder {
    z_dim: usize,
    inner: EncoderImpl,
}

impl SafetensorsSpecEncoder {
    pub fn from_file(path: &Path) -> Result<Self> {
        let st = SafeTensors::from_file(path)?;
        Self::from_safetensors(&st)
    }

    pub fn from_safetensors(st: &SafeTensors) -> Result<Self> {
        let meta = st.metadata();
        let arch = meta.get("arch").map_or("spec_encoder_v1", String::as_str);
        let z_dim = meta
            .get("z_dim")
            .and_then(|s| s.parse::<usize>().ok())
            .unwrap_or(EMBEDDING_DIM);
        ensure!(
            z_dim == EMBEDDING_DIM,
            "encoder z_dim ({z_dim}) != EMBEDDING_DIM ({EMBEDDING_DIM})"
        );
        let param_emb = st.tensor_f32("param_emb.weight", &[MAX_TOKEN_PARAMS + 1, HIDDEN])?;

        let inner = match arch {
            "spec_encoder_v1" => EncoderImpl::V1(Box::new(EncoderV1Head {
                pair_fc1: Linear::load(st, "pair_fc1", 128, PAIR_FEAT_DIM)?,
                pair_fc2: Linear::load(st, "pair_fc2", HIDDEN, 128)?,
                pair_fc3: Linear::load(st, "pair_fc3", HIDDEN, HIDDEN)?,
                param_emb,
                out_fc1: Linear::load(st, "out_fc1", HIDDEN, HIDDEN * 3)?,
                out_ln1: LayerNorm::load(st, "out_ln1", HIDDEN)?,
                out_fc2: Linear::load(st, "out_fc2", z_dim, HIDDEN)?,
                out_ln2: LayerNorm::load(st, "out_ln2", z_dim)?,
            })),
            "spec_encoder_v2" => EncoderImpl::V2 {
                pair_fc1: Linear::load(st, "pair_fc1", HIDDEN, PAIR_FEAT_DIM)?,
                pair_ln: LayerNorm::load(st, "pair_ln", HIDDEN)?,
                whole: Box::new(WholeTransformerHead::load(st, param_emb, z_dim)?),
            },
            "spec_encoder_caft_v1" => EncoderImpl::CaftV1 {
                pair_fc1: Linear::load(st, "pair_fc1", HIDDEN, PAIR_FEAT_DIM)?,
                pair_ln: LayerNorm::load(st, "pair_ln", HIDDEN)?,
                adapter: Box::new(CaftPartAdapter::load(st, HIDDEN)?),
                whole: Box::new(WholeTransformerHead::load(st, param_emb, z_dim)?),
            },
            other => bail!("unsupported spec encoder arch `{other}`"),
        };

        Ok(Self { z_dim, inner })
    }

    pub fn encode_cases(&self, num_params: usize, cases: &[(&[i32], i32)]) -> Result<Vec<f32>> {
        Ok(self.encode_cases_with_parts(num_params, cases)?.z_whole)
    }

    /// Encode `cases` into both a global latent `z_whole` and active per-case embeddings `parts`.
    pub fn encode_cases_with_parts(
        &self,
        num_params: usize,
        cases: &[(&[i32], i32)],
    ) -> Result<SpecEncodingWithParts> {
        ensure!(
            num_params <= MAX_TOKEN_PARAMS,
            "num_params ({num_params}) exceeds MAX_TOKEN_PARAMS ({MAX_TOKEN_PARAMS})"
        );
        let (feats, mask) = encode_spec_pairs(num_params, cases);
        let active_count = mask.iter().filter(|&&m| m).count().max(1) as f32;

        match &self.inner {
            EncoderImpl::V1(v1) => {
                let mut mean_pool = [0.0f32; HIDDEN];
                let mut max_pool = [f32::NEG_INFINITY; HIDDEN];
                let mut parts = Vec::new();
                for (row, &ok) in feats.iter().zip(mask.iter()) {
                    let mut h = v1.pair_fc1.forward(row);
                    for v in &mut h {
                        *v = gelu_tanh(*v);
                    }
                    let mut h2 = v1.pair_fc2.forward(&h);
                    for v in &mut h2 {
                        *v = gelu_tanh(*v);
                    }
                    let h3 = v1.pair_fc3.forward(&h2);
                    if ok {
                        for d in 0..HIDDEN {
                            mean_pool[d] += h3[d];
                            if h3[d] > max_pool[d] {
                                max_pool[d] = h3[d];
                            }
                        }
                        parts.push(h3);
                    }
                }
                for m in &mut mean_pool {
                    *m /= active_count;
                }
                if parts.is_empty() {
                    max_pool = [0.0f32; HIDDEN];
                }
                let p_off = num_params * HIDDEN;
                let mut cat = Vec::with_capacity(HIDDEN * 3);
                cat.extend_from_slice(&mean_pool);
                cat.extend_from_slice(&max_pool);
                cat.extend_from_slice(&v1.param_emb[p_off..p_off + HIDDEN]);
                let mut z = v1.out_fc1.forward(&cat);
                for v in &mut z {
                    *v = gelu_tanh(*v);
                }
                let z = v1.out_ln1.forward(&z);
                let z = v1.out_fc2.forward(&z);
                Ok(SpecEncodingWithParts {
                    z_whole: v1.out_ln2.forward(&z),
                    parts,
                })
            }
            EncoderImpl::V2 {
                pair_fc1,
                pair_ln,
                whole,
            } => {
                let mut seq = Vec::with_capacity(MAX_SPEC_PAIRS);
                for row in &feats {
                    let mut h = pair_fc1.forward(row);
                    for v in &mut h {
                        *v = gelu_tanh(*v);
                    }
                    let ln = pair_ln.forward(&h);
                    let mut arr = [0.0f32; HIDDEN];
                    arr.copy_from_slice(&ln);
                    seq.push(arr);
                }
                let (z_whole, post_seq) =
                    pool_transformer_to_latent(&seq, &mask, num_params, self.z_dim, whole)?;
                let mut parts = Vec::new();
                for (tok, &ok) in post_seq.iter().zip(mask.iter()) {
                    if ok {
                        parts.push(tok.to_vec());
                    }
                }
                Ok(SpecEncodingWithParts { z_whole, parts })
            }
            EncoderImpl::CaftV1 {
                pair_fc1,
                pair_ln,
                adapter,
                whole,
            } => {
                let mut s_tilde_seq = Vec::with_capacity(MAX_SPEC_PAIRS);
                let mut parts = Vec::new();
                for (row, &ok) in feats.iter().zip(mask.iter()) {
                    let mut h0 = pair_fc1.forward(row);
                    for v in &mut h0 {
                        *v = gelu_tanh(*v);
                    }
                    let h0 = pair_ln.forward(&h0);
                    let (s_sub, arr) = adapter.forward_pair(&h0, HIDDEN);
                    if ok {
                        parts.push(s_sub);
                    }
                    s_tilde_seq.push(arr);
                }
                let (z_whole, _) =
                    pool_transformer_to_latent(&s_tilde_seq, &mask, num_params, self.z_dim, whole)?;
                Ok(SpecEncodingWithParts { z_whole, parts })
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::path::PathBuf;

    #[test]
    fn active_caft_v2_encoder_produces_deterministic_bounded_parts() {
        let manifest_dir = PathBuf::from(env!("CARGO_MANIFEST_DIR"));
        let enc_path = manifest_dir.join("../../models/spec_encoder_caft_v2.safetensors");
        if !enc_path.is_file() {
            return;
        }
        let enc = SafetensorsSpecEncoder::from_file(&enc_path).expect("load spec_encoder_caft_v2");
        let a = [1, 2];
        let b = [40, 2];
        let c = [-1, 1];
        let d = [10, 20];
        let cases: [(&[i32], i32); 4] = [(&a, 3), (&b, 42), (&c, 0), (&d, 30)];
        let z = enc.encode_cases(2, &cases).expect("encode cases");
        assert_eq!(z.len(), EMBEDDING_DIM);
        assert!(z.iter().all(|v| v.is_finite()));
        let norm: f32 = z.iter().map(|v| v * v).sum::<f32>().sqrt();
        assert!(
            norm > 0.1,
            "expected non-degenerate latent norm, got {norm}"
        );
        let parts = enc
            .encode_cases_with_parts(2, &cases)
            .expect("encode with parts");
        assert_eq!(parts.z_whole, z);
        assert_ne!(parts.parts.len(), 0);
    }

    #[test]
    fn synthetic_caft_v1_encoder_returns_whole_and_active_parts() {
        let h = HIDDEN;
        let z_dim = EMBEDDING_DIM;
        let mut tensors: Vec<(String, Vec<usize>, Vec<f32>)> = vec![
            (
                "pair_fc1.weight".into(),
                vec![h, PAIR_FEAT_DIM],
                vec![0.01; h * PAIR_FEAT_DIM],
            ),
            ("pair_fc1.bias".into(), vec![h], vec![0.0; h]),
            ("pair_ln.weight".into(), vec![h], vec![1.0; h]),
            ("pair_ln.bias".into(), vec![h], vec![0.0; h]),
            ("sub_fc.weight".into(), vec![h, h], vec![0.005; h * h]),
            ("sub_fc.bias".into(), vec![h], vec![0.0; h]),
            ("sub_ln.weight".into(), vec![h], vec![1.0; h]),
            ("sub_ln.bias".into(), vec![h], vec![0.0; h]),
            ("adapter_fc1.weight".into(), vec![h, h], vec![0.002; h * h]),
            ("adapter_fc1.bias".into(), vec![h], vec![0.0; h]),
            ("adapter_fc2.weight".into(), vec![h, h], vec![0.002; h * h]),
            ("adapter_fc2.bias".into(), vec![h], vec![0.0; h]),
            ("adapter_ln.weight".into(), vec![h], vec![1.0; h]),
            ("adapter_ln.bias".into(), vec![h], vec![0.0; h]),
            ("attn_pool.weight".into(), vec![1, h], vec![0.01; h]),
            ("attn_pool.bias".into(), vec![1], vec![0.0]),
            (
                "param_emb.weight".into(),
                vec![MAX_TOKEN_PARAMS + 1, h],
                vec![0.02; (MAX_TOKEN_PARAMS + 1) * h],
            ),
            (
                "out_fc1.weight".into(),
                vec![h, h * 4],
                vec![0.002; h * h * 4],
            ),
            ("out_fc1.bias".into(), vec![h], vec![0.0; h]),
            ("out_ln1.weight".into(), vec![h], vec![1.0; h]),
            ("out_ln1.bias".into(), vec![h], vec![0.0; h]),
            (
                "out_fc2.weight".into(),
                vec![z_dim, h],
                vec![0.005; z_dim * h],
            ),
            ("out_fc2.bias".into(), vec![z_dim], vec![0.0; z_dim]),
            ("out_ln2.weight".into(), vec![z_dim], vec![1.0; z_dim]),
            ("out_ln2.bias".into(), vec![z_dim], vec![0.0; z_dim]),
        ];
        for p in ["attn1", "attn2"] {
            tensors.push((format!("{p}.ln1.weight"), vec![h], vec![1.0; h]));
            tensors.push((format!("{p}.ln1.bias"), vec![h], vec![0.0; h]));
            tensors.push((
                format!("{p}.qkv.weight"),
                vec![3 * h, h],
                vec![0.001; 3 * h * h],
            ));
            tensors.push((format!("{p}.qkv.bias"), vec![3 * h], vec![0.0; 3 * h]));
            tensors.push((
                format!("{p}.out_proj.weight"),
                vec![h, h],
                vec![0.001; h * h],
            ));
            tensors.push((format!("{p}.out_proj.bias"), vec![h], vec![0.0; h]));
            tensors.push((format!("{p}.ln2.weight"), vec![h], vec![1.0; h]));
            tensors.push((format!("{p}.ln2.bias"), vec![h], vec![0.0; h]));
            tensors.push((
                format!("{p}.fc1.weight"),
                vec![2 * h, h],
                vec![0.001; 2 * h * h],
            ));
            tensors.push((format!("{p}.fc1.bias"), vec![2 * h], vec![0.0; 2 * h]));
            tensors.push((
                format!("{p}.fc2.weight"),
                vec![h, 2 * h],
                vec![0.001; h * 2 * h],
            ));
            tensors.push((format!("{p}.fc2.bias"), vec![h], vec![0.0; h]));
        }
        let mut header_map = serde_json::Map::new();
        header_map.insert(
            "__metadata__".into(),
            serde_json::json!({ "arch": "spec_encoder_caft_v1", "z_dim": z_dim.to_string() }),
        );
        let mut data = Vec::new();
        for (name, shape, vals) in tensors {
            let start = data.len();
            for v in vals {
                data.extend_from_slice(&v.to_le_bytes());
            }
            let end = data.len();
            header_map.insert(
                name,
                serde_json::json!({ "dtype": "F32", "shape": shape, "data_offsets": [start, end] }),
            );
        }
        let header_bytes = serde_json::to_vec(&header_map).expect("json");
        let mut blob = Vec::with_capacity(8 + header_bytes.len() + data.len());
        blob.extend_from_slice(&(header_bytes.len() as u64).to_le_bytes());
        blob.extend_from_slice(&header_bytes);
        blob.extend_from_slice(&data);
        let st = SafeTensors::from_bytes(&blob).expect("parse");
        let enc = SafetensorsSpecEncoder::from_safetensors(&st).expect("load caft encoder");
        let c1 = [1, 2];
        let c2 = [-5, 3];
        let cases: [(&[i32], i32); 2] = [(&c1, 3), (&c2, -2)];
        let out = enc
            .encode_cases_with_parts(2, &cases)
            .expect("encode_with_parts");
        assert_eq!(out.z_whole.len(), EMBEDDING_DIM);
        assert_eq!(out.parts.len(), 2);
        assert_eq!(out.parts[0].len(), EMBEDDING_DIM);
        assert!(out.z_whole.iter().all(|v| v.is_finite()));
        assert_eq!(
            out.z_whole,
            enc.encode_cases(2, &cases).expect("encode_cases")
        );
    }
}
