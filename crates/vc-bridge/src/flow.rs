//! Pure-Rust conditional rectified latent flow (`latent_flow_v1`) backed by `.safetensors`.
//!
//! Generates diverse, multi-modal continuous latent proposals `z ∈ R^256` conditioned on
//! `z_cond` (`SpecEncoderV3`) via Euler integration of `v_theta(z_t, z_cond, t)`.

use std::path::Path;

use anyhow::{ensure, Context, Result};

use crate::decoder::EMBEDDING_DIM;
use crate::safetensors::SafeTensors;
use crate::transformer::{gelu_tanh, LayerNorm, Linear};

const EXPECTED_ARCH: &str = "latent_flow_v1";

/// Hyperparameters parsed from a `latent_flow_v1` `.safetensors` archive.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct FlowConfig {
    pub z_dim: usize,
    pub t_dim: usize,
    pub hidden_dim: usize,
    pub n_steps: usize,
}

impl FlowConfig {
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
            t_dim: parse_usize("t_dim")?,
            hidden_dim: parse_usize("hidden_dim")?,
            n_steps: parse_usize("n_steps")?,
        };
        ensure!(cfg.z_dim == EMBEDDING_DIM, "flow z_dim mismatch");
        ensure!(
            cfg.t_dim >= 2 && cfg.t_dim.is_multiple_of(2),
            "t_dim must be positive even"
        );
        ensure!(cfg.hidden_dim > 0, "hidden_dim must be positive");
        ensure!(
            cfg.n_steps >= 1 && cfg.n_steps <= 64,
            "n_steps out of bounds"
        );
        Ok(cfg)
    }
}

#[derive(Clone, Debug)]
struct FlowSplitMix64(u64);

impl FlowSplitMix64 {
    fn next_u64(&mut self) -> u64 {
        self.0 = self.0.wrapping_add(0x9E37_79B9_7F4A_7C15);
        let mut z = self.0;
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        z ^ (z >> 31)
    }

    fn next_norm_pair(&mut self) -> (f32, f32) {
        let u1 = (((self.next_u64() >> 11) as f64 + 0.5) / ((1u64 << 53) as f64)).max(1e-12);
        let u2 = ((self.next_u64() >> 11) as f64) / ((1u64 << 53) as f64);
        let r = (-2.0 * u1.ln()).sqrt();
        let theta = 2.0 * std::f64::consts::PI * u2;
        ((r * theta.cos()) as f32, (r * theta.sin()) as f32)
    }
}

fn time_sin_cos(t: f32, t_dim: usize, out: &mut [f32]) {
    let half = t_dim / 2;
    for k in 0..half {
        let freq = (k as f32 + 1.0) * std::f32::consts::PI;
        out[k] = (t * freq).sin();
        out[half + k] = (t * freq).cos();
    }
}

/// Conditional rectified flow velocity network generating latent proposals from `z_cond`.
#[derive(Clone, Debug)]
pub struct SafetensorsLatentFlow {
    cfg: FlowConfig,
    in_proj: Linear,
    ln1: LayerNorm,
    res1_fc1: Linear,
    res1_fc2: Linear,
    ln2: LayerNorm,
    res2_fc1: Linear,
    res2_fc2: Linear,
    out_ln: LayerNorm,
    out_proj: Linear,
}

impl SafetensorsLatentFlow {
    pub fn load_file(path: &Path) -> Result<Self> {
        let st = SafeTensors::from_file(path)?;
        Self::from_safetensors(&st)
    }

    pub fn from_bytes(bytes: &[u8]) -> Result<Self> {
        let st = SafeTensors::from_bytes(bytes)?;
        Self::from_safetensors(&st)
    }

    pub fn from_safetensors(st: &SafeTensors) -> Result<Self> {
        let cfg = FlowConfig::from_safetensors(st)?;
        let in_dim = cfg.z_dim * 2 + cfg.t_dim;
        let h = cfg.hidden_dim;
        Ok(Self {
            in_proj: Linear::load(st, "in_proj", h, in_dim)?,
            ln1: LayerNorm::load(st, "ln1", h)?,
            res1_fc1: Linear::load(st, "res1_fc1", h, h)?,
            res1_fc2: Linear::load(st, "res1_fc2", h, h)?,
            ln2: LayerNorm::load(st, "ln2", h)?,
            res2_fc1: Linear::load(st, "res2_fc1", h, h)?,
            res2_fc2: Linear::load(st, "res2_fc2", h, h)?,
            out_ln: LayerNorm::load(st, "out_ln", h)?,
            out_proj: Linear::load(st, "out_proj", cfg.z_dim, h)?,
            cfg,
        })
    }

    pub fn config(&self) -> &FlowConfig {
        &self.cfg
    }

    /// Predict velocity `v_theta(z_t, z_cond, t) ∈ R^z_dim`.
    pub fn velocity(&self, z_t: &[f32], z_cond: &[f32], t: f32) -> Result<Vec<f32>> {
        ensure!(z_t.len() == self.cfg.z_dim, "z_t length mismatch");
        ensure!(z_cond.len() == self.cfg.z_dim, "z_cond length mismatch");
        let z_dim = self.cfg.z_dim;
        let mut x = vec![0.0f32; z_dim * 2 + self.cfg.t_dim];
        x[..z_dim].copy_from_slice(z_t);
        x[z_dim..2 * z_dim].copy_from_slice(z_cond);
        time_sin_cos(t, self.cfg.t_dim, &mut x[2 * z_dim..]);

        let mut h = self.in_proj.forward(&x);
        for v in &mut h {
            *v = gelu_tanh(*v);
        }

        let n1 = self.ln1.forward(&h);
        let mut r1 = self.res1_fc1.forward(&n1);
        for v in &mut r1 {
            *v = gelu_tanh(*v);
        }
        let r1_out = self.res1_fc2.forward(&r1);
        for (hi, ri) in h.iter_mut().zip(r1_out.iter()) {
            *hi += *ri;
        }

        let n2 = self.ln2.forward(&h);
        let mut r2 = self.res2_fc1.forward(&n2);
        for v in &mut r2 {
            *v = gelu_tanh(*v);
        }
        let r2_out = self.res2_fc2.forward(&r2);
        for (hi, ri) in h.iter_mut().zip(r2_out.iter()) {
            *hi += *ri;
        }

        let out_n = self.out_ln.forward(&h);
        Ok(self.out_proj.forward(&out_n))
    }

    /// Generate `n_samples` diverse latent proposals by Euler flow integration from Gaussian starts
    /// (sample 0 starts deterministically at `z_0 = 0`, matching mean ODE transport).
    pub fn sample_latents(
        &self,
        z_cond: &[f32],
        n_samples: usize,
        steps: usize,
        seed: u64,
    ) -> Result<Vec<Vec<f32>>> {
        ensure!(z_cond.len() == self.cfg.z_dim, "z_cond length mismatch");
        ensure!(
            z_cond.iter().all(|v| v.is_finite()),
            "z_cond contains non-finite values"
        );
        let count = n_samples.max(1);
        let n_steps = if steps == 0 { self.cfg.n_steps } else { steps };
        let dt = 1.0f32 / (n_steps as f32);
        let mut rng = FlowSplitMix64(seed ^ 0xA5A5_5A5A_1234_5678);
        let mut out = Vec::with_capacity(count);

        for sample_idx in 0..count {
            let mut z = vec![0.0f32; self.cfg.z_dim];
            if sample_idx > 0 {
                let noise_scale = 0.35f32;
                let mut i = 0usize;
                while i + 1 < self.cfg.z_dim {
                    let (a, b) = rng.next_norm_pair();
                    z[i] = a * noise_scale;
                    z[i + 1] = b * noise_scale;
                    i += 2;
                }
                if i < self.cfg.z_dim {
                    z[i] = rng.next_norm_pair().0 * noise_scale;
                }
            }
            for step in 0..n_steps {
                let t = (step as f32) * dt;
                let v = self.velocity(&z, z_cond, t)?;
                for (zi, vi) in z.iter_mut().zip(v.iter()) {
                    *zi += dt * *vi;
                }
            }
            out.push(z);
        }
        Ok(out)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn synthetic_flow_bytes() -> Vec<u8> {
        let z_dim = EMBEDDING_DIM;
        let t_dim = 16usize;
        let h = 384usize;
        let in_dim = z_dim * 2 + t_dim;
        let mut tensors: Vec<(&str, Vec<usize>, Vec<f32>)> = vec![
            ("in_proj.weight", vec![h, in_dim], vec![0.001; h * in_dim]),
            ("in_proj.bias", vec![h], vec![0.0; h]),
            ("ln1.weight", vec![h], vec![1.0; h]),
            ("ln1.bias", vec![h], vec![0.0; h]),
            ("res1_fc1.weight", vec![h, h], vec![0.001; h * h]),
            ("res1_fc1.bias", vec![h], vec![0.0; h]),
            ("res1_fc2.weight", vec![h, h], vec![0.001; h * h]),
            ("res1_fc2.bias", vec![h], vec![0.0; h]),
            ("ln2.weight", vec![h], vec![1.0; h]),
            ("ln2.bias", vec![h], vec![0.0; h]),
            ("res2_fc1.weight", vec![h, h], vec![0.001; h * h]),
            ("res2_fc1.bias", vec![h], vec![0.0; h]),
            ("res2_fc2.weight", vec![h, h], vec![0.001; h * h]),
            ("res2_fc2.bias", vec![h], vec![0.0; h]),
            ("out_ln.weight", vec![h], vec![1.0; h]),
            ("out_ln.bias", vec![h], vec![0.0; h]),
            ("out_proj.weight", vec![z_dim, h], vec![0.01; z_dim * h]),
            ("out_proj.bias", vec![z_dim], vec![0.125; z_dim]),
        ];

        let mut header_map = serde_json::Map::new();
        header_map.insert(
            "__metadata__".into(),
            serde_json::json!({
                "arch": EXPECTED_ARCH,
                "z_dim": z_dim.to_string(),
                "t_dim": t_dim.to_string(),
                "hidden_dim": h.to_string(),
                "n_steps": "4"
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
    fn loads_and_samples_synthetic_flow_safetensors() {
        let bytes = synthetic_flow_bytes();
        let flow = SafetensorsLatentFlow::from_bytes(&bytes).expect("load synthetic flow");
        let z_cond = vec![0.25f32; EMBEDDING_DIM];
        let samples = flow.sample_latents(&z_cond, 3, 4, 7).expect("sample");
        assert_eq!(samples.len(), 3);
        assert!(samples
            .iter()
            .all(|s| s.len() == EMBEDDING_DIM && s.iter().all(|v| v.is_finite())));
        assert_ne!(samples[0], samples[1]);
    }

    #[test]
    fn trained_v4_flow_value_and_adv_decoder_checkpoints_load_and_decode() {
        let root = Path::new(env!("CARGO_MANIFEST_DIR")).join("../..");
        let flow_p = root.join("models/latent_flow_v1.safetensors");
        let val_p = root.join("models/value_expert_v1.safetensors");
        let dec4_p = root.join("models/decoder_v4.safetensors");
        if !flow_p.is_file() || !val_p.is_file() || !dec4_p.is_file() {
            return;
        }
        let flow = SafetensorsLatentFlow::load_file(&flow_p).expect("load latent_flow_v1");
        let critic =
            crate::SafetensorsValueExpert::load_file(&val_p).expect("load value_expert_v1");
        let dec4 = crate::SafetensorsLatentDecoder::from_file(&dec4_p).expect("load decoder_v4");
        assert!(dec4.has_advantage_conditioning());

        let z_cond = vec![0.05f32; EMBEDDING_DIM];
        let props = flow
            .sample_latents(&z_cond, 8, 8, 42)
            .expect("flow sample_latents");
        let ranked = critic.rank_latents(&props, &z_cond).expect("rank latents");
        assert_eq!(ranked.len(), 8);
        assert!(ranked[0].1 >= ranked[7].1);

        let top_z = &props[ranked[0].0];
        let toks_hi = dec4
            .decode_tokens_with_advantage(top_z, 2, true)
            .expect("decode adv=high");
        let toks_lo = dec4
            .decode_tokens_with_advantage(top_z, 2, false)
            .expect("decode adv=low");
        let m_hi = vc_ir::tokens::decode_tokens(&toks_hi, 2, "run").expect("valid IR hi");
        let m_lo = vc_ir::tokens::decode_tokens(&toks_lo, 2, "run").expect("valid IR lo");
        vc_ir::validate_module(&m_hi).expect("m_hi valid");
        vc_ir::validate_module(&m_lo).expect("m_lo valid");
    }
}
