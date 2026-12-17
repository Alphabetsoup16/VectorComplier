//! Pure-Rust INTACT isomorphic intent-to-action operator (`intact_jump_v1`, `arXiv:2607.26056`).
//!
//! Learns direct residual latent jumps `delta_mu = G(z_cur, z_goal - z_cur, z_cur * m, sig)`
//! paired with diagonal exploration scale `sigma` so typed synthesis can jump directly toward
//! target specifications or seed local prior-guided CEM instead of blind isotropic restarts.

use std::path::Path;

use anyhow::{ensure, Context, Result};

use crate::decoder::EMBEDDING_DIM;
use crate::safetensors::SafeTensors;
use crate::transformer::{gelu_tanh, LayerNorm, Linear};
use crate::typed_encoder::MAX_TYPED_SIGS;

pub const INTACT_ARCH: &str = "intact_jump_v1";

/// Predicted mean latent jump and diagonal Gaussian exploration scale.
#[derive(Clone, Debug, PartialEq)]
pub struct IntactJumpPrediction {
    pub delta_mu: Vec<f32>,
    pub sigma: Vec<f32>,
}

/// Pure-Rust inference runtime for `intact_jump_v1` checkpoints.
#[derive(Clone, Debug)]
pub struct IntactJumpOperator {
    z_dim: usize,
    sig_dim: usize,
    max_sigs: usize,
    log_std_min: f32,
    log_std_max: f32,
    sig_emb: Vec<f32>,
    ln_in: LayerNorm,
    fc1: Linear,
    ln_mid: LayerNorm,
    fc2: Linear,
    ln_out: LayerNorm,
    mu_head: Linear,
    log_std_head: Linear,
}

impl IntactJumpOperator {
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
            .context("intact safetensors missing `arch`")?;
        ensure!(
            arch == INTACT_ARCH,
            "unsupported intact `arch`: expected `{INTACT_ARCH}`, got `{arch}`"
        );
        let parse_usize = |key: &str, default: Option<usize>| -> Result<usize> {
            match meta.get(key) {
                Some(raw) => raw
                    .parse::<usize>()
                    .with_context(|| format!("invalid integer `{key}`: `{raw}`")),
                None => default.with_context(|| format!("intact safetensors missing `{key}`")),
            }
        };
        let parse_f32 = |key: &str, default: f32| -> Result<f32> {
            match meta.get(key) {
                Some(raw) => raw
                    .parse::<f32>()
                    .with_context(|| format!("invalid float `{key}`: `{raw}`")),
                None => Ok(default),
            }
        };

        let z_dim = parse_usize("z_dim", Some(EMBEDDING_DIM))?;
        let sig_dim = parse_usize("sig_dim", Some(32))?;
        let max_sigs = parse_usize("max_sigs", Some(MAX_TYPED_SIGS))?;
        let hidden_dim = parse_usize("hidden_dim", Some(256))?;
        let log_std_min = parse_f32("log_std_min", -4.0)?;
        let log_std_max = parse_f32("log_std_max", 0.5)?;

        ensure!(
            z_dim == EMBEDDING_DIM,
            "intact z_dim ({z_dim}) != EMBEDDING_DIM ({EMBEDDING_DIM})"
        );
        ensure!(
            max_sigs == MAX_TYPED_SIGS,
            "intact max_sigs ({max_sigs}) != MAX_TYPED_SIGS ({MAX_TYPED_SIGS})"
        );
        ensure!(sig_dim > 0 && hidden_dim > 0, "intact dims must be > 0");
        ensure!(
            log_std_min.is_finite() && log_std_max.is_finite() && log_std_min <= log_std_max,
            "invalid log_std bounds [{log_std_min}, {log_std_max}]"
        );

        let in_dim = 3 * z_dim + sig_dim;
        let sig_emb = st.tensor_f32("sig_emb.weight", &[max_sigs, sig_dim])?;
        let ln_in = LayerNorm::load(st, "ln_in", in_dim)?;
        let fc1 = Linear::load(st, "fc1", hidden_dim, in_dim)?;
        let ln_mid = LayerNorm::load(st, "ln_mid", hidden_dim)?;
        let fc2 = Linear::load(st, "fc2", hidden_dim, hidden_dim)?;
        let ln_out = LayerNorm::load(st, "ln_out", hidden_dim)?;
        let mu_head = Linear::load(st, "mu_head", z_dim, hidden_dim)?;
        let log_std_head = Linear::load(st, "log_std_head", z_dim, hidden_dim)?;

        Ok(Self {
            z_dim,
            sig_dim,
            max_sigs,
            log_std_min,
            log_std_max,
            sig_emb,
            ln_in,
            fc1,
            ln_mid,
            fc2,
            ln_out,
            mu_head,
            log_std_head,
        })
    }

    /// Predict the direct residual latent jump `delta_mu` and Gaussian std `sigma`.
    pub fn predict(
        &self,
        z_cur: &[f32],
        z_goal: &[f32],
        sig_id: usize,
    ) -> Result<IntactJumpPrediction> {
        ensure!(
            z_cur.len() == self.z_dim && z_goal.len() == self.z_dim,
            "z_cur ({}) / z_goal ({}) length must equal z_dim ({})",
            z_cur.len(),
            z_goal.len(),
            self.z_dim
        );
        ensure!(
            z_cur.iter().chain(z_goal.iter()).all(|v| v.is_finite()),
            "z_cur or z_goal contains non-finite values"
        );

        let d = self.z_dim;
        let mut x = Vec::with_capacity(3 * d + self.sig_dim);
        x.extend_from_slice(z_cur);
        for (&cur, &goal) in z_cur.iter().zip(z_goal.iter()) {
            x.push(goal - cur);
        }
        for (&cur, &goal) in z_cur.iter().zip(z_goal.iter()) {
            x.push(cur * (goal - cur));
        }
        let sid = sig_id.min(self.max_sigs - 1);
        x.extend_from_slice(&self.sig_emb[sid * self.sig_dim..(sid + 1) * self.sig_dim]);

        let x_ln = self.ln_in.forward(&x);
        let mut h1 = self.fc1.forward(&x_ln);
        for v in &mut h1 {
            *v = gelu_tanh(*v);
        }
        let h_mid = self.ln_mid.forward(&h1);
        let mut h2 = self.fc2.forward(&h_mid);
        for (dst, &res) in h2.iter_mut().zip(h1.iter()) {
            *dst = gelu_tanh(*dst) + res;
        }
        let h3 = self.ln_out.forward(&h2);

        let mut delta_mu = self.mu_head.forward(&h3);
        for v in &mut delta_mu {
            *v = v.clamp(-2.5, 2.5);
        }
        let mut sigma = self.log_std_head.forward(&h3);
        for v in &mut sigma {
            *v = v.clamp(self.log_std_min, self.log_std_max).exp();
        }
        Ok(IntactJumpPrediction { delta_mu, sigma })
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::safetensors::encode_test_safetensors;
    use std::collections::BTreeMap;

    #[test]
    fn synthetic_intact_jump_operator_loads_and_predicts_deterministically() {
        let z_dim = EMBEDDING_DIM;
        let sig_dim = 16usize;
        let hid = 32usize;
        let in_dim = 3 * z_dim + sig_dim;
        let vary = |n: usize, scale: f32| -> Vec<f32> {
            (0..n)
                .map(|i| (((i * 11 + 5) % 23) as f32 - 11.0) * scale)
                .collect()
        };

        let mut meta = BTreeMap::new();
        meta.insert("arch".into(), INTACT_ARCH.into());
        meta.insert("z_dim".into(), z_dim.to_string());
        meta.insert("sig_dim".into(), sig_dim.to_string());
        meta.insert("max_sigs".into(), MAX_TYPED_SIGS.to_string());
        meta.insert("hidden_dim".into(), hid.to_string());
        meta.insert("log_std_min".into(), "-4.0".into());
        meta.insert("log_std_max".into(), "0.5".into());

        let tensors: Vec<(&str, Vec<usize>, Vec<f32>)> = vec![
            (
                "sig_emb.weight",
                vec![MAX_TYPED_SIGS, sig_dim],
                vary(MAX_TYPED_SIGS * sig_dim, 0.05),
            ),
            ("ln_in.weight", vec![in_dim], vec![1.0; in_dim]),
            ("ln_in.bias", vec![in_dim], vec![0.0; in_dim]),
            ("fc1.weight", vec![hid, in_dim], vary(hid * in_dim, 0.01)),
            ("fc1.bias", vec![hid], vec![0.0; hid]),
            ("ln_mid.weight", vec![hid], vec![1.0; hid]),
            ("ln_mid.bias", vec![hid], vec![0.0; hid]),
            ("fc2.weight", vec![hid, hid], vary(hid * hid, 0.02)),
            ("fc2.bias", vec![hid], vec![0.0; hid]),
            ("ln_out.weight", vec![hid], vec![1.0; hid]),
            ("ln_out.bias", vec![hid], vec![0.0; hid]),
            ("mu_head.weight", vec![z_dim, hid], vary(z_dim * hid, 0.02)),
            ("mu_head.bias", vec![z_dim], vec![0.0; z_dim]),
            (
                "log_std_head.weight",
                vec![z_dim, hid],
                vary(z_dim * hid, 0.01),
            ),
            ("log_std_head.bias", vec![z_dim], vec![-1.0; z_dim]),
        ];

        let bytes = encode_test_safetensors(&meta, &tensors);
        let op = IntactJumpOperator::from_bytes(&bytes).expect("load synthetic intact op");

        let z_cur: Vec<f32> = (0..z_dim).map(|i| ((i % 7) as f32 - 3.0) * 0.2).collect();
        let z_goal: Vec<f32> = (0..z_dim).map(|i| ((i % 5) as f32 - 2.0) * 0.3).collect();
        let z_goal_alt: Vec<f32> = (0..z_dim).map(|i| ((i % 9) as f32 - 4.0) * 0.15).collect();

        let p1 = op.predict(&z_cur, &z_goal, 0).expect("predict 1");
        let p2 = op.predict(&z_cur, &z_goal, 0).expect("predict 2");
        let p3 = op.predict(&z_cur, &z_goal_alt, 2).expect("predict alt");

        assert_eq!(p1, p2);
        assert_eq!(p1.delta_mu.len(), z_dim);
        assert_eq!(p1.sigma.len(), z_dim);
        assert!(p1.delta_mu.iter().all(|v| v.is_finite() && v.abs() <= 2.5));
        assert!(p1.sigma.iter().all(|v| v.is_finite() && *v > 0.0));
        assert_ne!(p1.delta_mu, p3.delta_mu);
    }
}
