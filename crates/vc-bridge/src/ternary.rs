//! Packed 1.58-bit ternary (`{-1, 0, +1}`) MatMul-free linear layer kernel.
//!
//! Stores 4 ternary weights per byte using LSB-first 2-bit encoding:
//! - `0b00` -> `0`
//! - `0b01` -> `+1`
//! - `0b10` -> `-1`
//! - `0b11` -> `0` (reserved)
//!
//! Inner accumulation performs strictly addition/subtraction (zero floating-point
//! multiplications), applying a single per-row absmean scale and optional bias at
//! the end of each output row. Matches `sdk/python/vectorcompiler/ternary.py` bit-for-bit.

use anyhow::{ensure, Result};

use crate::safetensors::SafeTensors;

/// Byte-packed 1.58-bit ternary linear layer (`y = (W_trit @ x) * scale + bias`).
#[derive(Clone, Debug)]
pub struct TernaryLinear {
    pub out_features: usize,
    pub in_features: usize,
    pub row_bytes: usize,
    pub packed: Vec<u8>,
    pub scales: Vec<f32>,
    pub bias: Option<Vec<f32>>,
}

#[inline]
fn accum_trit(acc: &mut f32, code: u8, xv: f32) {
    match code {
        0b01 => *acc += xv,
        0b10 => *acc -= xv,
        _ => {}
    }
}

impl TernaryLinear {
    /// Quantize a dense row-major `[out_features, in_features]` `f32` matrix using
    /// `BitNet` b1.58 per-row absmean scaling (`s = mean(|w_row|).max(1e-8)`).
    pub fn from_dense_absmean(
        weight: &[f32],
        bias: Option<&[f32]>,
        out_features: usize,
        in_features: usize,
    ) -> Result<Self> {
        ensure!(
            weight.len() == out_features.saturating_mul(in_features),
            "weight len {} != out*in ({}*{})",
            weight.len(),
            out_features,
            in_features
        );
        if let Some(b) = bias {
            ensure!(
                b.len() == out_features,
                "bias len {} != out_features {}",
                b.len(),
                out_features
            );
        }
        let row_bytes = in_features.div_ceil(4);
        let mut packed = vec![0u8; out_features * row_bytes];
        let mut scales = Vec::with_capacity(out_features);
        let inv_in = 1.0f32 / (in_features.max(1) as f32);

        for r in 0..out_features {
            let row = &weight[r * in_features..(r + 1) * in_features];
            let abs_sum: f32 = row.iter().map(|v| v.abs()).sum();
            let scale = (abs_sum * inv_in).max(1e-8);
            let inv_scale = 1.0f32 / scale;
            scales.push(scale);

            let dst = &mut packed[r * row_bytes..(r + 1) * row_bytes];
            for (c, &w) in row.iter().enumerate() {
                let q = (w * inv_scale).round().clamp(-1.0, 1.0) as i8;
                let code: u8 = match q {
                    1 => 0b01,
                    -1 => 0b10,
                    _ => 0b00,
                };
                dst[c >> 2] |= code << ((c & 3) << 1);
            }
        }
        Ok(Self {
            out_features,
            in_features,
            row_bytes,
            packed,
            scales,
            bias: bias.map(<[f32]>::to_vec),
        })
    }

    /// Construct from already-packed 2-bit bytes and per-row `f32` scales.
    pub fn from_packed(
        packed: Vec<u8>,
        scales: Vec<f32>,
        bias: Option<Vec<f32>>,
        out_features: usize,
        in_features: usize,
    ) -> Result<Self> {
        let row_bytes = in_features.div_ceil(4);
        ensure!(
            packed.len() == out_features.saturating_mul(row_bytes),
            "packed len {} != out*row_bytes ({}*{})",
            packed.len(),
            out_features,
            row_bytes
        );
        ensure!(
            scales.len() == out_features,
            "scales len {} != out_features {}",
            scales.len(),
            out_features
        );
        if let Some(ref b) = bias {
            ensure!(
                b.len() == out_features,
                "bias len {} != out_features {}",
                b.len(),
                out_features
            );
        }
        Ok(Self {
            out_features,
            in_features,
            row_bytes,
            packed,
            scales,
            bias,
        })
    }

    /// Load `{prefix}.w_packed` (`U8`), `{prefix}.scale` (`F32`), and optional `{prefix}.bias` (`F32`).
    pub fn load(
        st: &SafeTensors,
        prefix: &str,
        out_features: usize,
        in_features: usize,
    ) -> Result<Self> {
        let row_bytes = in_features.div_ceil(4);
        let packed = st.tensor_u8(&format!("{prefix}.w_packed"), &[out_features, row_bytes])?;
        let scales = st.tensor_f32(&format!("{prefix}.scale"), &[out_features])?;
        let bias_name = format!("{prefix}.bias");
        let bias = if st.contains(&bias_name) {
            Some(st.tensor_f32(&bias_name, &[out_features])?)
        } else {
            None
        };
        Self::from_packed(packed, scales, bias, out_features, in_features)
    }

    /// Total in-memory weight footprint in bytes (packed trits + per-row scales + optional bias).
    #[must_use]
    pub fn packed_bytes(&self) -> usize {
        self.packed.len()
            + self.scales.len() * std::mem::size_of::<f32>()
            + self
                .bias
                .as_ref()
                .map_or(0, |b| b.len() * std::mem::size_of::<f32>())
    }

    /// Unpack a single weight `(row, col)` to `-1`, `0`, or `+1`.
    #[must_use]
    pub fn unpack_trit(&self, row: usize, col: usize) -> i8 {
        let b = self.packed[row * self.row_bytes + (col >> 2)];
        match (b >> ((col & 3) << 1)) & 0b11 {
            0b01 => 1,
            0b10 => -1,
            _ => 0,
        }
    }

    /// MatMul-free forward pass (`y = (W_trit @ x) * scale + bias`).
    ///
    /// Uses 4 independent accumulators per row with zero multiplications inside the
    /// inner loop; applies one `scale` multiply and optional `bias` add per row.
    pub fn forward_vec(&self, x: &[f32], out: &mut [f32]) {
        assert_eq!(x.len(), self.in_features, "input dim mismatch");
        assert_eq!(out.len(), self.out_features, "output dim mismatch");

        let full_groups = self.in_features / 4;
        let rem = self.in_features % 4;
        let x_full = &x[..full_groups * 4];
        let x_tail = &x[full_groups * 4..];

        for (r, out_val) in out.iter_mut().enumerate() {
            let row = &self.packed[r * self.row_bytes..(r + 1) * self.row_bytes];
            let mut a0 = 0.0f32;
            let mut a1 = 0.0f32;
            let mut a2 = 0.0f32;
            let mut a3 = 0.0f32;

            for (g, &byte) in row[..full_groups].iter().enumerate() {
                let base = g * 4;
                accum_trit(&mut a0, byte & 0b11, x_full[base]);
                accum_trit(&mut a1, (byte >> 2) & 0b11, x_full[base + 1]);
                accum_trit(&mut a2, (byte >> 4) & 0b11, x_full[base + 2]);
                accum_trit(&mut a3, (byte >> 6) & 0b11, x_full[base + 3]);
            }
            if rem > 0 {
                let byte = row[full_groups];
                for (k, &xv) in x_tail.iter().enumerate().take(rem) {
                    accum_trit(&mut a0, (byte >> (k * 2)) & 0b11, xv);
                }
            }
            let sum = (a0 + a1) + (a2 + a3);
            let mut y = sum * self.scales[r];
            if let Some(ref b) = self.bias {
                y += b[r];
            }
            *out_val = y;
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn ternary_pack_encoding_matches_python_spec() -> Result<()> {
        // [0, +1, -1, +1] -> (0b00) | (0b01 << 2) | (0b10 << 4) | (0b01 << 6) = 0x64
        let w = [0.0f32, 1.0, -1.0, 1.0];
        let tl = TernaryLinear::from_dense_absmean(&w, None, 1, 4)?;
        assert_eq!(tl.packed, vec![0x64]);
        assert_eq!(tl.unpack_trit(0, 0), 0);
        assert_eq!(tl.unpack_trit(0, 1), 1);
        assert_eq!(tl.unpack_trit(0, 2), -1);
        assert_eq!(tl.unpack_trit(0, 3), 1);
        // Reserved 0b11 decodes to 0
        let res = TernaryLinear::from_packed(vec![0xFF], vec![2.0], None, 1, 4)?;
        let mut out = [0.0f32; 1];
        res.forward_vec(&[3.0, 5.0, 7.0, 11.0], &mut out);
        assert_eq!(out[0], 0.0);
        Ok(())
    }

    #[test]
    fn ternary_forward_matches_dense_reference_and_compresses() -> Result<()> {
        let out_f = 64usize;
        let in_f = 1025usize; // non-multiple of 4 exercises tail path
        let mut w = Vec::with_capacity(out_f * in_f);
        let mut bias = Vec::with_capacity(out_f);
        for i in 0..(out_f * in_f) {
            let v = ((i as f32 * 0.137).sin()) * 0.5;
            w.push(v);
        }
        for r in 0..out_f {
            bias.push((r as f32 - 32.0) * 0.01);
        }
        let tl = TernaryLinear::from_dense_absmean(&w, Some(&bias), out_f, in_f)?;

        // Verify ~15x weight compression vs dense f32
        let dense_bytes = out_f * in_f * 4 + out_f * 4;
        let ratio = (dense_bytes as f64) / (tl.packed_bytes() as f64);
        assert!(ratio > 14.0, "expected >14x compression, got {ratio:.2}x");

        let x: Vec<f32> = (0..in_f).map(|i| (i as f32 * 0.071).cos()).collect();
        let mut got = vec![0.0f32; out_f];
        tl.forward_vec(&x, &mut got);

        for r in 0..out_f {
            let mut acc = 0.0f32;
            for (c, &xv) in x.iter().enumerate() {
                acc += f32::from(tl.unpack_trit(r, c)) * xv;
            }
            let want = acc * tl.scales[r] + bias[r];
            assert!(
                (got[r] - want).abs() < 1e-4,
                "row {r}: got {} want {want}",
                got[r]
            );
        }
        Ok(())
    }
}
