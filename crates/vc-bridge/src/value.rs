//! Pure-Rust distributional value expert (`value_expert_v1`) backed by `.safetensors`.
//!
//! Scores latent proposals `(z, z_cond)` over 5 discrete quality bins
//! `[0.0, 0.25, 0.45, 0.85, 1.0]` spanning failed, spec-gaming, Z3-verbose, and Z3-parsimonious programs.

use std::path::Path;

use anyhow::{ensure, Context, Result};

use crate::decoder::EMBEDDING_DIM;
use crate::safetensors::SafeTensors;
use crate::transformer::{gelu_tanh, LayerNorm, Linear};

const ARCH_V1: &str = "value_expert_v1";
const ARCH_CAFT_V1: &str = "value_expert_caft_v1";
pub const VALUE_BINS: usize = 5;
pub const VALUE_BIN_WEIGHTS: [f32; VALUE_BINS] = [0.0, 0.25, 0.45, 0.85, 1.0];

/// CAFT-style per-spec-part grounding & inactivation report over program latent slots.
#[derive(Clone, Debug, PartialEq)]
pub struct PartGroundingReport {
    pub part_index: usize,
    pub grounding_sim: f32,
    pub peak_slot: usize,
    pub attention_weights: Vec<f32>,
    pub inactive: bool,
}

/// Hyperparameters parsed from a `value_expert_v1` or `value_expert_caft_v1` archive.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ValueExpertConfig {
    pub arch: String,
    pub z_dim: usize,
    pub hidden_dim: usize,
    pub num_bins: usize,
    pub num_prog_slots: usize,
    pub part_dim: usize,
}

impl ValueExpertConfig {
    fn from_safetensors(st: &SafeTensors) -> Result<Self> {
        let meta = st.metadata();
        let arch = meta
            .get("arch")
            .context("safetensors `__metadata__` missing `arch`")?
            .clone();
        ensure!(
            arch == ARCH_V1 || arch == ARCH_CAFT_V1,
            "unsupported safetensors `arch`: expected `{ARCH_V1}` or `{ARCH_CAFT_V1}`, got `{arch}`"
        );
        let parse_usize = |k: &str| -> Result<usize> {
            meta.get(k)
                .with_context(|| format!("missing metadata `{k}`"))?
                .parse::<usize>()
                .with_context(|| format!("invalid metadata int `{k}`"))
        };
        let (num_prog_slots, part_dim) = if arch == ARCH_CAFT_V1 {
            let slots = parse_usize("num_prog_slots")?;
            let pdim = parse_usize("part_dim")?;
            ensure!(
                slots > 0 && pdim > 0,
                "num_prog_slots/part_dim must be positive"
            );
            (slots, pdim)
        } else {
            (0, 0)
        };
        let cfg = Self {
            arch,
            z_dim: parse_usize("z_dim")?,
            hidden_dim: parse_usize("hidden_dim")?,
            num_bins: parse_usize("num_bins")?,
            num_prog_slots,
            part_dim,
        };
        ensure!(cfg.z_dim == EMBEDDING_DIM, "value z_dim mismatch");
        ensure!(cfg.hidden_dim > 0, "hidden_dim must be positive");
        ensure!(
            cfg.num_bins == VALUE_BINS,
            "value num_bins must be {VALUE_BINS}"
        );
        Ok(cfg)
    }
}

#[derive(Clone, Debug)]
struct ValueHeadMlp {
    fc1: Linear,
    ln1: LayerNorm,
    fc2: Linear,
    ln2: LayerNorm,
    head: Linear,
}

impl ValueHeadMlp {
    fn load(st: &SafeTensors, in_dim: usize, h: usize, num_bins: usize) -> Result<Self> {
        Ok(Self {
            fc1: Linear::load(st, "fc1", h, in_dim)?,
            ln1: LayerNorm::load(st, "ln1", h)?,
            fc2: Linear::load(st, "fc2", h, h)?,
            ln2: LayerNorm::load(st, "ln2", h)?,
            head: Linear::load(st, "head", num_bins, h)?,
        })
    }

    fn forward_probs(&self, x: &[f32]) -> [f32; VALUE_BINS] {
        let h1 = self.ln1.forward(&self.fc1.forward(x));
        let a1: Vec<f32> = h1.into_iter().map(gelu_tanh).collect();
        let h2 = self.ln2.forward(&self.fc2.forward(&a1));
        let a2: Vec<f32> = h2.into_iter().map(gelu_tanh).collect();
        let logits = self.head.forward(&a2);
        let max_l = logits.iter().copied().fold(f32::NEG_INFINITY, f32::max);
        let mut probs = [0.0f32; VALUE_BINS];
        let mut sum = 0.0f32;
        for (dst, &l) in probs.iter_mut().zip(logits.iter()) {
            let e = (l - max_l).exp();
            *dst = e;
            sum += e;
        }
        let inv = if sum > 0.0 { 1.0 / sum } else { 1.0 };
        for p in &mut probs {
            *p *= inv;
        }
        probs
    }
}

#[derive(Clone, Debug)]
struct CaftValueAttention {
    prog_parts_proj: Linear,
    prog_parts_ln: LayerNorm,
    spec_q_proj: Linear,
    spec_q_ln: LayerNorm,
    mlp: ValueHeadMlp,
}

#[derive(Clone, Debug)]
enum ValueExpertImpl {
    V1 { mlp: Box<ValueHeadMlp> },
    CaftV1(Box<CaftValueAttention>),
}

struct PartAttnOut {
    tg_vecs: Vec<Vec<f32>>,
    sims: Vec<f32>,
    weights_all: Vec<Vec<f32>>,
}

fn cosine_slice(a: &[f32], b: &[f32]) -> f32 {
    let mut dot = 0.0f32;
    let mut na = 0.0f32;
    let mut nb = 0.0f32;
    for (&x, &y) in a.iter().zip(b.iter()) {
        dot += x * y;
        na += x * x;
        nb += y * y;
    }
    let denom = na.sqrt() * nb.sqrt();
    if denom > 1e-8 {
        dot / denom
    } else {
        0.0
    }
}

/// Distributional critic predicting a 5-bin expected quality score for `(z, z_cond)` and
/// optional CAFT-style per-spec-part `AttnPool` grounding.
#[derive(Clone, Debug)]
pub struct SafetensorsValueExpert {
    cfg: ValueExpertConfig,
    inner: ValueExpertImpl,
}

impl SafetensorsValueExpert {
    pub fn load_file(path: &Path) -> Result<Self> {
        let st = SafeTensors::from_file(path)?;
        Self::from_safetensors(&st)
    }

    pub fn from_bytes(bytes: &[u8]) -> Result<Self> {
        let st = SafeTensors::from_bytes(bytes)?;
        Self::from_safetensors(&st)
    }

    pub fn from_safetensors(st: &SafeTensors) -> Result<Self> {
        let cfg = ValueExpertConfig::from_safetensors(st)?;
        let h = cfg.hidden_dim;
        let inner = if cfg.arch == ARCH_CAFT_V1 {
            let m = cfg.num_prog_slots;
            let dp = cfg.part_dim;
            let in_dim = cfg.z_dim * 3 + dp * 2 + 4;
            ValueExpertImpl::CaftV1(Box::new(CaftValueAttention {
                prog_parts_proj: Linear::load(st, "prog_parts_proj", m * dp, cfg.z_dim)?,
                prog_parts_ln: LayerNorm::load(st, "prog_parts_ln", dp)?,
                spec_q_proj: Linear::load(st, "spec_q_proj", dp, cfg.z_dim)?,
                spec_q_ln: LayerNorm::load(st, "spec_q_ln", dp)?,
                mlp: ValueHeadMlp::load(st, in_dim, h, cfg.num_bins)?,
            }))
        } else {
            let in_dim = cfg.z_dim * 3;
            ValueExpertImpl::V1 {
                mlp: Box::new(ValueHeadMlp::load(st, in_dim, h, cfg.num_bins)?),
            }
        };
        Ok(Self { cfg, inner })
    }

    pub fn config(&self) -> &ValueExpertConfig {
        &self.cfg
    }

    fn caft_part_attention(
        cfg: &ValueExpertConfig,
        caft: &CaftValueAttention,
        z: &[f32],
        spec_parts: &[Vec<f32>],
    ) -> Result<PartAttnOut> {
        let m_slots = cfg.num_prog_slots;
        let dp = cfg.part_dim;
        let raw_slots = caft.prog_parts_proj.forward(z);
        let mut p_fine = Vec::with_capacity(m_slots);
        for slot in 0..m_slots {
            let mut slice: Vec<f32> = raw_slots[slot * dp..(slot + 1) * dp]
                .iter()
                .map(|&v| gelu_tanh(v))
                .collect();
            slice = caft.prog_parts_ln.forward(&slice);
            p_fine.push(slice);
        }

        let scale = 1.0 / (dp as f32).sqrt();
        let mut tg_vecs = Vec::with_capacity(spec_parts.len());
        let mut sims = Vec::with_capacity(spec_parts.len());
        let mut weights_all = Vec::with_capacity(spec_parts.len());
        for s in spec_parts {
            ensure!(
                s.len() == cfg.z_dim && s.iter().all(|v| v.is_finite()),
                "invalid spec part vector"
            );
            let q_act: Vec<f32> = caft
                .spec_q_proj
                .forward(s)
                .into_iter()
                .map(gelu_tanh)
                .collect();
            let q_k = caft.spec_q_ln.forward(&q_act);
            let mut logits = Vec::with_capacity(m_slots);
            let mut max_l = f32::NEG_INFINITY;
            for p_m in &p_fine {
                let mut dot = 0.0f32;
                for d in 0..dp {
                    dot += q_k[d] * p_m[d];
                }
                let l = dot * scale;
                if l > max_l {
                    max_l = l;
                }
                logits.push(l);
            }
            let mut sum_e = 0.0f32;
            for l in &mut logits {
                *l = (*l - max_l).exp();
                sum_e += *l;
            }
            let inv = if sum_e > 0.0 { 1.0 / sum_e } else { 1.0 };
            let mut tg = vec![0.0f32; dp];
            for (alpha_m, p_m) in logits.iter_mut().zip(p_fine.iter()) {
                *alpha_m *= inv;
                for d in 0..dp {
                    tg[d] += *alpha_m * p_m[d];
                }
            }
            let sim = cosine_slice(&tg, &q_k);
            tg_vecs.push(tg);
            sims.push(sim);
            weights_all.push(logits);
        }
        Ok(PartAttnOut {
            tg_vecs,
            sims,
            weights_all,
        })
    }

    /// Return the 5-bin probability distribution over quality outcomes.
    pub fn predict_distribution(&self, z: &[f32], z_cond: &[f32]) -> Result<[f32; VALUE_BINS]> {
        self.predict_distribution_with_parts(z, z_cond, &[])
    }

    /// Return the 5-bin probability distribution using per-case `spec_parts` for CAFT `AttnPool`.
    pub fn predict_distribution_with_parts(
        &self,
        z: &[f32],
        z_cond: &[f32],
        spec_parts: &[Vec<f32>],
    ) -> Result<[f32; VALUE_BINS]> {
        ensure!(z.len() == self.cfg.z_dim, "z length mismatch");
        ensure!(z_cond.len() == self.cfg.z_dim, "z_cond length mismatch");
        ensure!(
            z.iter().all(|v| v.is_finite()) && z_cond.iter().all(|v| v.is_finite()),
            "non-finite input to value expert"
        );
        let d = self.cfg.z_dim;
        match &self.inner {
            ValueExpertImpl::V1 { mlp } => {
                let mut x = vec![0.0f32; d * 3];
                x[..d].copy_from_slice(z);
                x[d..2 * d].copy_from_slice(z_cond);
                for i in 0..d {
                    x[2 * d + i] = (z[i] - z_cond[i]).abs();
                }
                Ok(mlp.forward_probs(&x))
            }
            ValueExpertImpl::CaftV1(caft) => {
                let dp = self.cfg.part_dim;
                let fallback = if spec_parts.is_empty() {
                    Some(vec![z_cond.to_vec()])
                } else {
                    None
                };
                let queries = fallback.as_deref().unwrap_or(spec_parts);
                let out = Self::caft_part_attention(&self.cfg, caft, z, queries)?;
                let sims = out.sims;
                let tg_vecs = out.tg_vecs;
                let k = sims.len().max(1) as f32;
                let mean_sim = sims.iter().sum::<f32>() / k;
                let mut min_idx = 0usize;
                let mut min_sim = f32::INFINITY;
                let mut max_sim = f32::NEG_INFINITY;
                for (idx, &s) in sims.iter().enumerate() {
                    if s < min_sim {
                        min_sim = s;
                        min_idx = idx;
                    }
                    if s > max_sim {
                        max_sim = s;
                    }
                }
                let var_sim = sims
                    .iter()
                    .map(|&s| {
                        let diff = s - mean_sim;
                        diff * diff
                    })
                    .sum::<f32>()
                    / k;
                let std_sim = var_sim.max(1e-8).sqrt();

                let mut tg_mean = vec![0.0f32; dp];
                for v in &tg_vecs {
                    for j in 0..dp {
                        tg_mean[j] += v[j];
                    }
                }
                for j in &mut tg_mean {
                    *j /= k;
                }
                let tg_worst = tg_vecs
                    .get(min_idx)
                    .map_or_else(|| vec![0.0f32; dp], Clone::clone);

                let mut x = Vec::with_capacity(d * 3 + dp * 2 + 4);
                x.extend_from_slice(z);
                x.extend_from_slice(z_cond);
                for i in 0..d {
                    x.push((z[i] - z_cond[i]).abs());
                }
                x.extend_from_slice(&tg_mean);
                x.extend_from_slice(&tg_worst);
                x.push(min_sim);
                x.push(mean_sim);
                x.push(std_sim);
                x.push(max_sim);
                Ok(caft.mlp.forward_probs(&x))
            }
        }
    }

    /// Expected quality score in `[0.0, 1.0]` computed from the distributional bins.
    pub fn expected_value(&self, z: &[f32], z_cond: &[f32]) -> Result<f32> {
        self.expected_value_with_parts(z, z_cond, &[])
    }

    /// Expected quality score in `[0.0, 1.0]` conditioned on per-case `spec_parts`.
    pub fn expected_value_with_parts(
        &self,
        z: &[f32],
        z_cond: &[f32],
        spec_parts: &[Vec<f32>],
    ) -> Result<f32> {
        let probs = self.predict_distribution_with_parts(z, z_cond, spec_parts)?;
        Ok(probs
            .iter()
            .zip(VALUE_BIN_WEIGHTS.iter())
            .map(|(&p, &w)| p * w)
            .sum())
    }

    /// Rank candidate latents by descending expected value `(candidate_index, score)`.
    pub fn rank_latents(
        &self,
        candidates: &[Vec<f32>],
        z_cond: &[f32],
    ) -> Result<Vec<(usize, f32)>> {
        self.rank_latents_with_parts(candidates, z_cond, &[])
    }

    /// Rank candidate latents using CAFT part-grounded expected value.
    pub fn rank_latents_with_parts(
        &self,
        candidates: &[Vec<f32>],
        z_cond: &[f32],
        spec_parts: &[Vec<f32>],
    ) -> Result<Vec<(usize, f32)>> {
        let mut scored = Vec::with_capacity(candidates.len());
        for (idx, z) in candidates.iter().enumerate() {
            scored.push((idx, self.expected_value_with_parts(z, z_cond, spec_parts)?));
        }
        scored.sort_by(|a, b| b.1.total_cmp(&a.1));
        Ok(scored)
    }

    /// Produce per-spec-part attention & inactivation diagnostics over candidate `z`.
    pub fn localize_spec_parts(
        &self,
        z: &[f32],
        spec_parts: &[Vec<f32>],
    ) -> Result<Vec<PartGroundingReport>> {
        ensure!(z.len() == self.cfg.z_dim, "z length mismatch");
        ensure!(
            z.iter().all(|v| v.is_finite()),
            "non-finite candidate latent"
        );
        if spec_parts.is_empty() {
            return Ok(Vec::new());
        }
        match &self.inner {
            ValueExpertImpl::V1 { .. } => {
                let mut out = Vec::with_capacity(spec_parts.len());
                for (part_index, s) in spec_parts.iter().enumerate() {
                    ensure!(
                        s.len() == self.cfg.z_dim && s.iter().all(|v| v.is_finite()),
                        "invalid spec part vector"
                    );
                    let sim = cosine_slice(z, s);
                    out.push(PartGroundingReport {
                        part_index,
                        grounding_sim: sim,
                        peak_slot: 0,
                        attention_weights: vec![1.0],
                        inactive: sim < 0.1,
                    });
                }
                Ok(out)
            }
            ValueExpertImpl::CaftV1(caft) => {
                let attn_out = Self::caft_part_attention(&self.cfg, caft, z, spec_parts)?;
                let mut out = Vec::with_capacity(attn_out.sims.len());
                for (part_index, (sim, weights)) in attn_out
                    .sims
                    .into_iter()
                    .zip(attn_out.weights_all)
                    .enumerate()
                {
                    let mut peak_slot = 0usize;
                    let mut best_w = f32::NEG_INFINITY;
                    for (slot, &w) in weights.iter().enumerate() {
                        if w > best_w {
                            best_w = w;
                            peak_slot = slot;
                        }
                    }
                    out.push(PartGroundingReport {
                        part_index,
                        grounding_sim: sim,
                        peak_slot,
                        attention_weights: weights,
                        inactive: sim < 0.1,
                    });
                }
                Ok(out)
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn synthetic_value_bytes() -> Vec<u8> {
        let z_dim = EMBEDDING_DIM;
        let h = 256usize;
        let mut tensors: Vec<(&str, Vec<usize>, Vec<f32>)> = vec![
            ("fc1.weight", vec![h, z_dim * 3], vec![0.001; h * z_dim * 3]),
            ("fc1.bias", vec![h], vec![0.0; h]),
            ("ln1.weight", vec![h], vec![1.0; h]),
            ("ln1.bias", vec![h], vec![0.0; h]),
            ("fc2.weight", vec![h, h], vec![0.001; h * h]),
            ("fc2.bias", vec![h], vec![0.0; h]),
            ("ln2.weight", vec![h], vec![1.0; h]),
            ("ln2.bias", vec![h], vec![0.0; h]),
            (
                "head.weight",
                vec![VALUE_BINS, h],
                vec![0.01; VALUE_BINS * h],
            ),
            (
                "head.bias",
                vec![VALUE_BINS],
                vec![-1.0, -0.5, 0.0, 0.5, 1.5],
            ),
        ];

        let mut header_map = serde_json::Map::new();
        header_map.insert(
            "__metadata__".into(),
            serde_json::json!({
                "arch": ARCH_V1,
                "z_dim": z_dim.to_string(),
                "hidden_dim": h.to_string(),
                "num_bins": VALUE_BINS.to_string()
            }),
        );
        let mut data = Vec::new();
        for (name, shape, vals) in tensors.drain(..) {
            let start = data.len();
            for v in vals {
                data.extend_from_slice(&v.to_le_bytes());
            }
            let end = data.len();
            header_map.insert(
                name.into(),
                serde_json::json!({"dtype": "F32", "shape": shape, "data_offsets": [start, end]}),
            );
        }
        let header_bytes = serde_json::to_vec(&header_map).expect("json");
        let mut blob = Vec::with_capacity(8 + header_bytes.len() + data.len());
        blob.extend_from_slice(&(header_bytes.len() as u64).to_le_bytes());
        blob.extend_from_slice(&header_bytes);
        blob.extend_from_slice(&data);
        blob
    }

    #[test]
    fn scores_and_ranks_candidates_with_synthetic_value_expert() {
        let bytes = synthetic_value_bytes();
        let critic = SafetensorsValueExpert::from_bytes(&bytes).expect("load synthetic value");
        let z_cond = vec![0.1f32; EMBEDDING_DIM];
        let z1 = vec![0.1f32; EMBEDDING_DIM];
        let z2 = vec![-0.4f32; EMBEDDING_DIM];
        let dist = critic.predict_distribution(&z1, &z_cond).expect("dist");
        assert!((dist.iter().sum::<f32>() - 1.0).abs() < 1e-5);
        let ranked = critic.rank_latents(&[z1, z2], &z_cond).expect("rank");
        assert_eq!(ranked.len(), 2);
        assert!(ranked[0].1 >= ranked[1].1);
    }

    #[test]
    fn synthetic_caft_v1_value_expert_scores_and_localizes_parts() {
        let z_dim = EMBEDDING_DIM;
        let h = 128usize;
        let m_slots = 8usize;
        let dp = 64usize;
        let in_dim = z_dim * 3 + dp * 2 + 4;
        let mut tensors: Vec<(&str, Vec<usize>, Vec<f32>)> = vec![
            (
                "prog_parts_proj.weight",
                vec![m_slots * dp, z_dim],
                vec![0.01; m_slots * dp * z_dim],
            ),
            (
                "prog_parts_proj.bias",
                vec![m_slots * dp],
                vec![0.0; m_slots * dp],
            ),
            ("prog_parts_ln.weight", vec![dp], vec![1.0; dp]),
            ("prog_parts_ln.bias", vec![dp], vec![0.0; dp]),
            (
                "spec_q_proj.weight",
                vec![dp, z_dim],
                vec![0.01; dp * z_dim],
            ),
            ("spec_q_proj.bias", vec![dp], vec![0.0; dp]),
            ("spec_q_ln.weight", vec![dp], vec![1.0; dp]),
            ("spec_q_ln.bias", vec![dp], vec![0.0; dp]),
            ("fc1.weight", vec![h, in_dim], vec![0.002; h * in_dim]),
            ("fc1.bias", vec![h], vec![0.0; h]),
            ("ln1.weight", vec![h], vec![1.0; h]),
            ("ln1.bias", vec![h], vec![0.0; h]),
            ("fc2.weight", vec![h, h], vec![0.002; h * h]),
            ("fc2.bias", vec![h], vec![0.0; h]),
            ("ln2.weight", vec![h], vec![1.0; h]),
            ("ln2.bias", vec![h], vec![0.0; h]),
            (
                "head.weight",
                vec![VALUE_BINS, h],
                vec![0.01; VALUE_BINS * h],
            ),
            (
                "head.bias",
                vec![VALUE_BINS],
                vec![-1.0, -0.5, 0.0, 0.5, 1.5],
            ),
        ];
        let mut header_map = serde_json::Map::new();
        header_map.insert(
            "__metadata__".into(),
            serde_json::json!({
                "arch": ARCH_CAFT_V1,
                "z_dim": z_dim.to_string(),
                "hidden_dim": h.to_string(),
                "num_bins": VALUE_BINS.to_string(),
                "num_prog_slots": m_slots.to_string(),
                "part_dim": dp.to_string(),
            }),
        );
        let mut data = Vec::new();
        for (name, shape, vals) in tensors.drain(..) {
            let start = data.len();
            for v in vals {
                data.extend_from_slice(&v.to_le_bytes());
            }
            let end = data.len();
            header_map.insert(
                name.into(),
                serde_json::json!({"dtype": "F32", "shape": shape, "data_offsets": [start, end]}),
            );
        }
        let header_bytes = serde_json::to_vec(&header_map).expect("json");
        let mut blob = Vec::with_capacity(8 + header_bytes.len() + data.len());
        blob.extend_from_slice(&(header_bytes.len() as u64).to_le_bytes());
        blob.extend_from_slice(&header_bytes);
        blob.extend_from_slice(&data);
        let critic = SafetensorsValueExpert::from_bytes(&blob).expect("load caft value");
        let z = vec![0.2f32; EMBEDDING_DIM];
        let z_cond = vec![0.2f32; EMBEDDING_DIM];
        let parts = vec![vec![0.3f32; EMBEDDING_DIM], vec![-0.1f32; EMBEDDING_DIM]];
        let dist = critic
            .predict_distribution_with_parts(&z, &z_cond, &parts)
            .expect("caft dist");
        assert!((dist.iter().sum::<f32>() - 1.0).abs() < 1e-5);
        let rep = critic.localize_spec_parts(&z, &parts).expect("localize");
        assert_eq!(rep.len(), 2);
        for r in &rep {
            assert_eq!(r.attention_weights.len(), m_slots);
            let w_sum: f32 = r.attention_weights.iter().sum();
            assert!((w_sum - 1.0).abs() < 1e-5);
            assert!(r.grounding_sim.is_finite());
        }
    }
}
