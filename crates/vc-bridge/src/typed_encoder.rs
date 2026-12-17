//! Pure-Rust typed WebAssembly specification encoder (`typed_spec_encoder_v1`).
//!
//! Encodes typed `(i32 | i64 | f32, optional linear memory)` I/O pairs into `z ∈ R^256`
//! paired 1:1 with [`crate::typed_decoder::TypedLatentDecoder`].

use std::path::Path;

use anyhow::{ensure, Result};
use vc_ir::{FuncSig, ValType};

use crate::decoder::EMBEDDING_DIM;
use crate::encoder::{pool_transformer_to_latent, WholeTransformerHead, HIDDEN};
use crate::safetensors::SafeTensors;
use crate::transformer::{gelu_tanh, LayerNorm, Linear};

pub const MAX_TYPED_PAIRS: usize = 16;
pub const TYPED_PAIR_FEAT_DIM: usize = 48;
pub const MAX_TYPED_SIGS: usize = 8;

const TYPED_ENCODER_ARCH: &str = "typed_spec_encoder_v1";

/// Typed scalar value used in behavioral I/O specifications.
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum TypedScalar {
    I32(i32),
    I64(i64),
    F32(f32),
}

impl TypedScalar {
    pub fn val_type(self) -> ValType {
        match self {
            Self::I32(_) => ValType::I32,
            Self::I64(_) => ValType::I64,
            Self::F32(_) => ValType::F32,
        }
    }
}

/// One typed behavioral I/O example `(args -> expect)` with optional linear memory flags.
#[derive(Clone, Debug, PartialEq)]
pub struct TypedIoCase {
    pub args: Vec<TypedScalar>,
    pub expect: TypedScalar,
    pub has_memory: bool,
    pub mem_in_nonzero_frac: f32,
    pub mem_out_delta_frac: f32,
}

impl TypedIoCase {
    pub fn new(args: Vec<TypedScalar>, expect: TypedScalar) -> Self {
        Self {
            args,
            expect,
            has_memory: false,
            mem_in_nonzero_frac: 0.0,
            mem_out_delta_frac: 0.0,
        }
    }
}

/// Canonical signature bucket aligned 1:1 with `CAT_TO_SIG` in `mlx/train_typed_v2.py`.
pub fn typed_sig_id(sig: &FuncSig, has_memory: bool, has_loop: bool) -> usize {
    if has_memory {
        3
    } else if has_loop {
        4
    } else if sig.results.first().copied() == Some(ValType::F32)
        || sig.params.contains(&ValType::F32)
    {
        2
    } else {
        usize::from(
            sig.results.first().copied() == Some(ValType::I64)
                || sig.params.contains(&ValType::I64),
        )
    }
}

fn encode_scalar_slot(v: TypedScalar) -> [f32; 8] {
    match v {
        TypedScalar::I32(x) => {
            let xf = f64::from(x);
            let slog = (xf.signum() * xf.abs().ln_1p() / 25.0) as f32;
            let small = (xf / 8.0).tanh() as f32;
            let is_zero = if x == 0 { 1.0 } else { 0.0 };
            let is_neg = if x < 0 { 1.0 } else { 0.0 };
            let pop = (x as u32).count_ones() as f32 / 32.0;
            [1.0, 0.0, 0.0, slog, small, is_zero, is_neg, pop]
        }
        TypedScalar::I64(x) => {
            let xf = x as f64;
            let slog = (xf.signum() * xf.abs().ln_1p() / 45.0) as f32;
            let small = (xf / 8.0).tanh() as f32;
            let is_zero = if x == 0 { 1.0 } else { 0.0 };
            let is_neg = if x < 0 { 1.0 } else { 0.0 };
            let pop = (x as u64).count_ones() as f32 / 64.0;
            [0.0, 1.0, 0.0, slog, small, is_zero, is_neg, pop]
        }
        TypedScalar::F32(x) => {
            if !x.is_finite() {
                return [
                    0.0,
                    0.0,
                    1.0,
                    0.0,
                    0.0,
                    0.0,
                    if x.is_sign_negative() { 1.0 } else { 0.0 },
                    1.0,
                ];
            }
            let xf = f64::from(x);
            let slog = (xf.signum() * xf.abs().ln_1p() / 25.0) as f32;
            let small = (xf / 8.0).tanh() as f32;
            let is_zero = if x == 0.0 { 1.0 } else { 0.0 };
            let is_neg = if x.is_sign_negative() { 1.0 } else { 0.0 };
            [0.0, 0.0, 1.0, slog, small, is_zero, is_neg, 0.0]
        }
    }
}

/// Featurize up to `MAX_TYPED_PAIRS` typed I/O cases matching `mlx/train_typed_v2.py` bit-for-bit.
pub fn encode_typed_pairs(
    sig: &FuncSig,
    cases: &[TypedIoCase],
    has_memory: bool,
    has_locals: bool,
) -> (Vec<[f32; TYPED_PAIR_FEAT_DIM]>, Vec<bool>) {
    let mut feats = vec![[0.0f32; TYPED_PAIR_FEAT_DIM]; MAX_TYPED_PAIRS];
    let mut mask = vec![false; MAX_TYPED_PAIRS];

    let arity_norm = (sig.params.len().min(4) as f32) / 4.0;
    let res_ty = sig.results.first().copied().unwrap_or(ValType::I32);
    let r_i32 = if res_ty == ValType::I32 { 1.0 } else { 0.0 };
    let r_i64 = if res_ty == ValType::I64 { 1.0 } else { 0.0 };
    let r_f32 = if res_ty == ValType::F32 { 1.0 } else { 0.0 };
    let locals_flag = if has_locals { 1.0 } else { 0.0 };

    for (idx, c) in cases.iter().take(MAX_TYPED_PAIRS).enumerate() {
        let mut row = [0.0f32; TYPED_PAIR_FEAT_DIM];
        for (slot_i, arg) in c.args.iter().take(4).enumerate() {
            let s = encode_scalar_slot(*arg);
            row[slot_i * 8..(slot_i + 1) * 8].copy_from_slice(&s);
        }
        let exp_s = encode_scalar_slot(c.expect);
        row[32..40].copy_from_slice(&exp_s);
        row[40] = arity_norm;
        row[41] = r_i32;
        row[42] = r_i64;
        row[43] = r_f32;
        row[44] = if has_memory || c.has_memory { 1.0 } else { 0.0 };
        row[45] = c.mem_in_nonzero_frac.clamp(0.0, 1.0);
        row[46] = c.mem_out_delta_frac.clamp(0.0, 1.0);
        row[47] = locals_flag;
        feats[idx] = row;
        mask[idx] = true;
    }
    (feats, mask)
}

/// Pure-Rust typed specification Set-Transformer mapping typed I/O pairs -> `z ∈ R^256`.
#[derive(Clone, Debug)]
pub struct TypedSpecEncoder {
    z_dim: usize,
    pair_fc1: Linear,
    pair_ln: LayerNorm,
    whole: WholeTransformerHead,
}

impl TypedSpecEncoder {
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
        let arch = meta.get("arch").map_or(TYPED_ENCODER_ARCH, String::as_str);
        ensure!(
            arch == TYPED_ENCODER_ARCH,
            "expected `{TYPED_ENCODER_ARCH}`, got `{arch}`"
        );
        let z_dim = meta
            .get("z_dim")
            .and_then(|s| s.parse::<usize>().ok())
            .unwrap_or(EMBEDDING_DIM);
        ensure!(
            z_dim == EMBEDDING_DIM,
            "typed encoder z_dim ({z_dim}) != EMBEDDING_DIM ({EMBEDDING_DIM})"
        );
        let sig_emb = st.tensor_f32("sig_emb.weight", &[MAX_TYPED_SIGS, HIDDEN])?;
        Ok(Self {
            z_dim,
            pair_fc1: Linear::load(st, "pair_fc1", HIDDEN, TYPED_PAIR_FEAT_DIM)?,
            pair_ln: LayerNorm::load(st, "pair_ln", HIDDEN)?,
            whole: WholeTransformerHead::load(st, sig_emb, z_dim)?,
        })
    }

    pub fn encode_typed_cases(
        &self,
        sig: &FuncSig,
        sig_id: usize,
        cases: &[TypedIoCase],
        has_memory: bool,
        has_locals: bool,
    ) -> Result<Vec<f32>> {
        ensure!(
            sig_id < MAX_TYPED_SIGS,
            "sig_id ({sig_id}) >= MAX_TYPED_SIGS ({MAX_TYPED_SIGS})"
        );
        let (feats, mask) = encode_typed_pairs(sig, cases, has_memory, has_locals);
        let mut seq0 = Vec::with_capacity(MAX_TYPED_PAIRS);
        for row in &feats {
            let mut h = self.pair_fc1.forward(row);
            for v in &mut h {
                *v = gelu_tanh(*v);
            }
            let h = self.pair_ln.forward(&h);
            let mut arr = [0.0f32; HIDDEN];
            arr.copy_from_slice(&h);
            seq0.push(arr);
        }
        let (z, _) = pool_transformer_to_latent(&seq0, &mask, sig_id, self.z_dim, &self.whole)?;
        Ok(z)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn typed_pair_features_are_bounded_and_deterministic() {
        let sig = FuncSig {
            params: vec![ValType::I64, ValType::F32],
            results: vec![ValType::F32],
        };
        let cases = vec![
            TypedIoCase::new(
                vec![TypedScalar::I64(i64::MIN), TypedScalar::F32(-1.5)],
                TypedScalar::F32(f32::NAN),
            ),
            TypedIoCase::new(
                vec![TypedScalar::I64(42), TypedScalar::F32(0.0)],
                TypedScalar::F32(3.25),
            ),
        ];
        let (feats, mask) = encode_typed_pairs(&sig, &cases, false, true);
        assert_eq!(feats.len(), MAX_TYPED_PAIRS);
        assert_eq!(mask.iter().filter(|&&b| b).count(), 2);
        for row in &feats {
            assert!(row.iter().all(|v| v.is_finite()));
        }
        assert_eq!(typed_sig_id(&sig, false, false), 2);
    }
}
