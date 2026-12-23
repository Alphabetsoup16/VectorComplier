//! Pure-Rust typed WebAssembly specification encoder (`typed_spec_encoder_v1`).
//!
//! Encodes typed `(i32 | i64 | f32, optional linear memory)` I/O pairs into `z ∈ R^256`
//! paired 1:1 with [`crate::typed_decoder::TypedLatentDecoder`].

use std::path::Path;

use anyhow::{bail, ensure, Result};
use vc_ir::{FuncSig, ValType};

use crate::decoder::EMBEDDING_DIM;
use crate::encoder::{
    pool_transformer_to_latent, CaftPartAdapter, SpecEncodingWithParts, WholeTransformerHead,
    HIDDEN,
};
use crate::safetensors::SafeTensors;
use crate::transformer::{gelu_tanh, LayerNorm, Linear};

pub const MAX_TYPED_PAIRS: usize = 16;
pub const MAX_TYPED_PREFIX_PARTS: usize = 8;
pub const TYPED_PAIR_FEAT_DIM: usize = 48;
pub const TYPED_PAIR_FEAT_DIM_V2: usize = 56;
pub const MAX_TYPED_SIGS: usize = 8;

const TYPED_ENCODER_ARCH_V1: &str = "typed_spec_encoder_v1";
const TYPED_ENCODER_ARCH_CAFT_V2: &str = "typed_spec_encoder_caft_v2";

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
    pub mem_words: [u32; 4],
}

impl TypedIoCase {
    pub fn new(args: Vec<TypedScalar>, expect: TypedScalar) -> Self {
        Self {
            args,
            expect,
            has_memory: false,
            mem_in_nonzero_frac: 0.0,
            mem_out_delta_frac: 0.0,
            mem_words: [0; 4],
        }
    }

    /// Populate first-4 linear-memory word summary features (`offsets 0, 4, 8, 12`) from bytes.
    #[must_use]
    pub fn with_memory(mut self, init_mem: &[u8]) -> Self {
        self.has_memory = !init_mem.is_empty();
        for (w, dst) in self.mem_words.iter_mut().enumerate() {
            let off = w * 4;
            let mut b = [0u8; 4];
            if off < init_mem.len() {
                let take = (init_mem.len() - off).min(4);
                b[..take].copy_from_slice(&init_mem[off..off + take]);
            }
            *dst = u32::from_le_bytes(b);
        }
        self
    }
}

/// Canonical signature bucket aligned 1:1 with `CAT_TO_SIG` in `mlx/typed_inference.py`.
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

/// Featurize up to `MAX_TYPED_PAIRS` typed I/O cases matching `mlx/typed_inference.py` bit-for-bit.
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

/// Featurize up to `MAX_TYPED_PAIRS` typed I/O cases with 4-word linear memory content (`56` dims).
pub fn encode_typed_pairs_v2(
    sig: &FuncSig,
    cases: &[TypedIoCase],
    has_memory: bool,
    has_locals: bool,
) -> (Vec<[f32; TYPED_PAIR_FEAT_DIM_V2]>, Vec<bool>) {
    let (base, mask) = encode_typed_pairs(sig, cases, has_memory, has_locals);
    let mut feats = vec![[0.0f32; TYPED_PAIR_FEAT_DIM_V2]; MAX_TYPED_PAIRS];
    for (idx, (b_row, &ok)) in base.iter().zip(mask.iter()).enumerate() {
        feats[idx][..TYPED_PAIR_FEAT_DIM].copy_from_slice(b_row);
        if ok && idx < cases.len() {
            for (w, &bits) in cases[idx].mem_words.iter().enumerate() {
                let xi = bits as i32;
                let xf = f64::from(xi);
                feats[idx][48 + w] = if xi == 0 {
                    0.0
                } else {
                    (xf.signum() * xf.abs().ln_1p() / 25.0) as f32
                };
                let ff = f32::from_bits(bits);
                feats[idx][52 + w] = if ff.is_finite() && ff != 0.0 {
                    let fd = f64::from(ff);
                    (fd.signum() * fd.abs().ln_1p() / 25.0) as f32
                } else {
                    0.0
                };
            }
        }
    }
    (feats, mask)
}

#[derive(Clone, Debug)]
enum TypedEncoderImpl {
    V1 {
        pair_fc1: Linear,
        pair_ln: LayerNorm,
        whole: Box<WholeTransformerHead>,
    },
    CaftV2 {
        pair_fc1: Linear,
        pair_ln: LayerNorm,
        adapter: Box<CaftPartAdapter>,
        whole: Box<WholeTransformerHead>,
    },
}

/// Pure-Rust typed specification Set-Transformer mapping typed I/O pairs -> `z ∈ R^256` (+ parts).
#[derive(Clone, Debug)]
pub struct TypedSpecEncoder {
    z_dim: usize,
    inner: TypedEncoderImpl,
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
        let arch = meta
            .get("arch")
            .map_or(TYPED_ENCODER_ARCH_V1, String::as_str);
        let z_dim = meta
            .get("z_dim")
            .and_then(|s| s.parse::<usize>().ok())
            .unwrap_or(EMBEDDING_DIM);
        ensure!(
            z_dim == EMBEDDING_DIM,
            "typed encoder z_dim ({z_dim}) != EMBEDDING_DIM ({EMBEDDING_DIM})"
        );
        let sig_emb = st.tensor_f32("sig_emb.weight", &[MAX_TYPED_SIGS, HIDDEN])?;
        let inner = match arch {
            TYPED_ENCODER_ARCH_V1 => TypedEncoderImpl::V1 {
                pair_fc1: Linear::load(st, "pair_fc1", HIDDEN, TYPED_PAIR_FEAT_DIM)?,
                pair_ln: LayerNorm::load(st, "pair_ln", HIDDEN)?,
                whole: Box::new(WholeTransformerHead::load(st, sig_emb, z_dim)?),
            },
            TYPED_ENCODER_ARCH_CAFT_V2 => TypedEncoderImpl::CaftV2 {
                pair_fc1: Linear::load(st, "pair_fc1", HIDDEN, TYPED_PAIR_FEAT_DIM_V2)?,
                pair_ln: LayerNorm::load(st, "pair_ln", HIDDEN)?,
                adapter: Box::new(CaftPartAdapter::load(st, HIDDEN)?),
                whole: Box::new(WholeTransformerHead::load(st, sig_emb, z_dim)?),
            },
            other => bail!("unsupported typed encoder arch `{other}`"),
        };
        Ok(Self { z_dim, inner })
    }

    pub fn has_caft_parts(&self) -> bool {
        matches!(self.inner, TypedEncoderImpl::CaftV2 { .. })
    }

    pub fn encode_typed_cases(
        &self,
        sig: &FuncSig,
        sig_id: usize,
        cases: &[TypedIoCase],
        has_memory: bool,
        has_locals: bool,
    ) -> Result<Vec<f32>> {
        Ok(self
            .encode_typed_cases_with_parts(sig, sig_id, cases, has_memory, has_locals)?
            .z_whole)
    }

    /// Encode typed cases into global latent `z_whole ∈ R^256` and active per-case CAFT parts.
    pub fn encode_typed_cases_with_parts(
        &self,
        sig: &FuncSig,
        sig_id: usize,
        cases: &[TypedIoCase],
        has_memory: bool,
        has_locals: bool,
    ) -> Result<SpecEncodingWithParts> {
        ensure!(
            sig_id < MAX_TYPED_SIGS,
            "sig_id ({sig_id}) >= MAX_TYPED_SIGS ({MAX_TYPED_SIGS})"
        );
        match &self.inner {
            TypedEncoderImpl::V1 {
                pair_fc1,
                pair_ln,
                whole,
            } => {
                let (feats, mask) = encode_typed_pairs(sig, cases, has_memory, has_locals);
                let mut seq0 = Vec::with_capacity(MAX_TYPED_PAIRS);
                for row in &feats {
                    let mut h = pair_fc1.forward(row);
                    for v in &mut h {
                        *v = gelu_tanh(*v);
                    }
                    let h = pair_ln.forward(&h);
                    let mut arr = [0.0f32; HIDDEN];
                    arr.copy_from_slice(&h);
                    seq0.push(arr);
                }
                let (z_whole, _) =
                    pool_transformer_to_latent(&seq0, &mask, sig_id, self.z_dim, whole)?;
                Ok(SpecEncodingWithParts {
                    z_whole,
                    parts: Vec::new(),
                })
            }
            TypedEncoderImpl::CaftV2 {
                pair_fc1,
                pair_ln,
                adapter,
                whole,
            } => {
                let (feats, mask) = encode_typed_pairs_v2(sig, cases, has_memory, has_locals);
                let mut s_tilde_seq = Vec::with_capacity(MAX_TYPED_PAIRS);
                let mut parts = Vec::new();
                for (row, &ok) in feats.iter().zip(mask.iter()) {
                    let mut h0 = pair_fc1.forward(row);
                    for v in &mut h0 {
                        *v = gelu_tanh(*v);
                    }
                    let h0 = pair_ln.forward(&h0);
                    let (s_sub, arr) = adapter.forward_pair(&h0, HIDDEN);
                    if ok && parts.len() < MAX_TYPED_PREFIX_PARTS {
                        parts.push(s_sub);
                    }
                    s_tilde_seq.push(arr);
                }
                let (z_whole, _) =
                    pool_transformer_to_latent(&s_tilde_seq, &mask, sig_id, self.z_dim, whole)?;
                Ok(SpecEncodingWithParts { z_whole, parts })
            }
        }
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
