//! Pure-Rust distributional value expert (`value_expert_v1`) backed by `.safetensors`.
//!
//! Scores latent proposals `(z, z_cond)` over 5 discrete quality bins
//! `[0.0, 0.25, 0.45, 0.85, 1.0]` spanning failed, spec-gaming, Z3-verbose, and Z3-parsimonious programs.

use std::path::Path;

use anyhow::{ensure, Context, Result};

use crate::decoder::EMBEDDING_DIM;
use crate::safetensors::SafeTensors;
use crate::transformer::{gelu_tanh, LayerNorm, Linear};

const EXPECTED_ARCH: &str = "value_expert_v1";
pub const VALUE_BINS: usize = 5;
pub const VALUE_BIN_WEIGHTS: [f32; VALUE_BINS] = [0.0, 0.25, 0.45, 0.85, 1.0];

/// Hyperparameters parsed from a `value_expert_v1` `.safetensors` archive.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ValueExpertConfig {
    pub z_dim: usize,
    pub hidden_dim: usize,
    pub num_bins: usize,
}

impl ValueExpertConfig {
    fn from_safetensors(st: &SafeTensors) -> Result<Self> {
        let meta = st.metadata();
        let arch = meta
            .get("arch")
            .context("safetensors `__metadata__` missing `arch`")?;
        ensure!(
            arch == EXPECTED_ARCH,
            "unsupported safetensors `arch`: expected `{EXPECTED_ARCH}`, got `{arch}`"
        );
        let parse_usize = |k: &str| -> Result<usize> {
            meta.get(k)
                .with_context(|| format!("missing metadata `{k}`"))?
                .parse::<usize>()
                .with_context(|| format!("invalid metadata int `{k}`"))
        };
        let cfg = Self {
            z_dim: parse_usize("z_dim")?,
            hidden_dim: parse_usize("hidden_dim")?,
            num_bins: parse_usize("num_bins")?,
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

/// Distributional critic predicting a 5-bin expected quality score for `(z, z_cond)`.
#[derive(Clone, Debug)]
pub struct SafetensorsValueExpert {
    cfg: ValueExpertConfig,
    fc1: Linear,
    ln1: LayerNorm,
    fc2: Linear,
    ln2: LayerNorm,
    head: Linear,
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
        let in_dim = cfg.z_dim * 3;
        Ok(Self {
            fc1: Linear::load(st, "fc1", h, in_dim)?,
            ln1: LayerNorm::load(st, "ln1", h)?,
            fc2: Linear::load(st, "fc2", h, h)?,
            ln2: LayerNorm::load(st, "ln2", h)?,
            head: Linear::load(st, "head", cfg.num_bins, h)?,
            cfg,
        })
    }

    pub fn config(&self) -> &ValueExpertConfig {
        &self.cfg
    }

    /// Return the 5-bin probability distribution over quality outcomes.
    pub fn predict_distribution(&self, z: &[f32], z_cond: &[f32]) -> Result<[f32; VALUE_BINS]> {
        ensure!(z.len() == self.cfg.z_dim, "z length mismatch");
        ensure!(z_cond.len() == self.cfg.z_dim, "z_cond length mismatch");
        ensure!(
            z.iter().all(|v| v.is_finite()) && z_cond.iter().all(|v| v.is_finite()),
            "non-finite input to value expert"
        );
        let d = self.cfg.z_dim;
        let mut x = vec![0.0f32; d * 3];
        x[..d].copy_from_slice(z);
        x[d..2 * d].copy_from_slice(z_cond);
        for i in 0..d {
            x[2 * d + i] = (z[i] - z_cond[i]).abs();
        }

        let h1 = self.ln1.forward(&self.fc1.forward(&x));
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
        Ok(probs)
    }

    /// Expected quality score in `[0.0, 1.0]` computed from the distributional bins.
    pub fn expected_value(&self, z: &[f32], z_cond: &[f32]) -> Result<f32> {
        let probs = self.predict_distribution(z, z_cond)?;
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
        let mut scored = Vec::with_capacity(candidates.len());
        for (idx, z) in candidates.iter().enumerate() {
            scored.push((idx, self.expected_value(z, z_cond)?));
        }
        scored.sort_by(|a, b| b.1.total_cmp(&a.1));
        Ok(scored)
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
                "arch": EXPECTED_ARCH,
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
}
