//! Zero-dependency, `#![forbid(unsafe_code)]` parser for Hugging Face `.safetensors` files.
//!
//! Layout:
//! - `[0..8]`: `u64` little-endian header length `N` (`N <= MAX_HEADER_BYTES`).
//! - `[8..8+N]`: UTF-8 JSON mapping tensor names to `{dtype, shape, data_offsets}` plus
//!   optional `"__metadata__"` string-to-string map.
//! - `[8+N..]`: tightly packed little-endian tensor payloads.

use anyhow::{bail, ensure, Context, Result};
use serde_json::Value;
use std::collections::BTreeMap;
use std::fs::File;
use std::io::Read;
use std::path::Path;

/// Maximum `.safetensors` JSON header size (4 MiB).
pub const MAX_SAFETENSORS_HEADER_BYTES: usize = 4 * 1024 * 1024;

/// Maximum `.safetensors` file size accepted by `vc-bridge` (64 MiB).
pub const MAX_SAFETENSORS_FILE_BYTES: usize = 64 * 1024 * 1024;

#[derive(Clone, Debug)]
struct TensorEntry {
    dtype: String,
    shape: Vec<usize>,
    start: usize,
    end: usize,
}

/// Parsed `.safetensors` archive with validated offsets and metadata.
#[derive(Clone, Debug)]
pub struct SafeTensors {
    metadata: BTreeMap<String, String>,
    tensors: BTreeMap<String, TensorEntry>,
    data: Vec<u8>,
}

/// Pure-Rust IEEE-754 binary16 (`F16`) to `f32` conversion.
#[must_use]
pub fn f16_to_f32(bits: u16) -> f32 {
    let sign = u32::from(bits & 0x8000) << 16;
    let exp = u32::from((bits >> 10) & 0x1F);
    let mant = u32::from(bits & 0x03FF);
    let f32_bits = if exp == 0 {
        if mant == 0 {
            sign
        } else {
            // Subnormal half -> normalize into binary32.
            let mut m = mant;
            let mut e: u32 = 127 - 15 + 1;
            while (m & 0x0400) == 0 {
                m <<= 1;
                e -= 1;
            }
            m &= 0x03FF;
            sign | (e << 23) | (m << 13)
        }
    } else if exp == 0x1F {
        sign | (0xFF << 23) | (mant << 13)
    } else {
        sign | ((exp + (127 - 15)) << 23) | (mant << 13)
    };
    f32::from_bits(f32_bits)
}

/// Pure-Rust bfloat16 (`BF16`) to `f32` conversion.
#[must_use]
pub fn bf16_to_f32(bits: u16) -> f32 {
    f32::from_bits(u32::from(bits) << 16)
}

impl SafeTensors {
    /// Load and validate a `.safetensors` file with bounded read.
    pub fn from_file(path: &Path) -> Result<Self> {
        Self::from_bytes(&Self::read_bounded(path)?)
    }

    /// Read once when callers also need the exact artifact bytes for provenance.
    pub fn read_bounded(path: &Path) -> Result<Vec<u8>> {
        let f = File::open(path)
            .with_context(|| format!("open safetensors file {}", path.display()))?;
        let mut bytes = Vec::new();
        f.take((MAX_SAFETENSORS_FILE_BYTES as u64) + 1)
            .read_to_end(&mut bytes)
            .with_context(|| format!("read safetensors file {}", path.display()))?;
        ensure!(
            bytes.len() <= MAX_SAFETENSORS_FILE_BYTES,
            "safetensors file {} exceeds max size ({} bytes, limit {})",
            path.display(),
            bytes.len(),
            MAX_SAFETENSORS_FILE_BYTES
        );
        Ok(bytes)
    }

    /// Parse and validate `.safetensors` bytes in memory.
    pub fn from_bytes(bytes: &[u8]) -> Result<Self> {
        ensure!(
            bytes.len() >= 8,
            "safetensors buffer too small ({} bytes < 8-byte header length)",
            bytes.len()
        );
        ensure!(
            bytes.len() <= MAX_SAFETENSORS_FILE_BYTES,
            "safetensors buffer exceeds max size ({} bytes > {})",
            bytes.len(),
            MAX_SAFETENSORS_FILE_BYTES
        );

        let header_len_bytes: [u8; 8] = bytes
            .get(0..8)
            .and_then(|s| s.try_into().ok())
            .context("safetensors buffer missing 8-byte header length")?;
        let header_len_u64 = u64::from_le_bytes(header_len_bytes);
        let header_len = usize::try_from(header_len_u64)
            .context("safetensors header length does not fit usize")?;
        ensure!(
            header_len > 0 && header_len <= MAX_SAFETENSORS_HEADER_BYTES,
            "safetensors header length {header_len} out of bounds (1..={MAX_SAFETENSORS_HEADER_BYTES})"
        );
        let data_start = 8usize
            .checked_add(header_len)
            .context("safetensors header end overflow")?;
        ensure!(
            data_start <= bytes.len(),
            "safetensors truncated: header requires {data_start} bytes, got {}",
            bytes.len()
        );

        let header_str = std::str::from_utf8(&bytes[8..data_start])
            .context("safetensors header is not valid UTF-8")?;
        let root: Value =
            serde_json::from_str(header_str).context("safetensors header is not valid JSON")?;
        let obj = root
            .as_object()
            .context("safetensors header root must be a JSON object")?;

        let data = bytes[data_start..].to_vec();
        let mut metadata = BTreeMap::new();
        let mut tensors = BTreeMap::new();

        for (key, val) in obj {
            if key == "__metadata__" {
                let meta_obj = val
                    .as_object()
                    .context("safetensors `__metadata__` must be a JSON object")?;
                for (mk, mv) in meta_obj {
                    let s = mv
                        .as_str()
                        .with_context(|| format!("metadata key `{mk}` must be a string"))?;
                    metadata.insert(mk.clone(), s.to_string());
                }
                continue;
            }

            let entry_obj = val
                .as_object()
                .with_context(|| format!("tensor `{key}` header entry must be a JSON object"))?;
            let dtype = entry_obj
                .get("dtype")
                .and_then(Value::as_str)
                .with_context(|| format!("tensor `{key}` missing string `dtype`"))?
                .to_string();
            let shape_arr = entry_obj
                .get("shape")
                .and_then(Value::as_array)
                .with_context(|| format!("tensor `{key}` missing array `shape`"))?;
            let mut shape = Vec::with_capacity(shape_arr.len());
            for dim_val in shape_arr {
                let d_u64 = dim_val
                    .as_u64()
                    .with_context(|| format!("tensor `{key}` shape dim must be integer"))?;
                let d = usize::try_from(d_u64)
                    .with_context(|| format!("tensor `{key}` shape dim overflow"))?;
                shape.push(d);
            }

            let offsets = entry_obj
                .get("data_offsets")
                .and_then(Value::as_array)
                .with_context(|| format!("tensor `{key}` missing `data_offsets`"))?;
            ensure!(
                offsets.len() == 2,
                "tensor `{key}` `data_offsets` must have length 2"
            );
            let start = usize::try_from(
                offsets[0]
                    .as_u64()
                    .with_context(|| format!("tensor `{key}` start offset must be u64"))?,
            )
            .context("start offset overflow")?;
            let end = usize::try_from(
                offsets[1]
                    .as_u64()
                    .with_context(|| format!("tensor `{key}` end offset must be u64"))?,
            )
            .context("end offset overflow")?;

            ensure!(
                start <= end && end <= data.len(),
                "tensor `{key}` offsets [{start}, {end}) out of data bounds ({})",
                data.len()
            );

            tensors.insert(
                key.clone(),
                TensorEntry {
                    dtype,
                    shape,
                    start,
                    end,
                },
            );
        }

        Ok(Self {
            metadata,
            tensors,
            data,
        })
    }

    pub fn metadata(&self) -> &BTreeMap<String, String> {
        &self.metadata
    }

    pub fn contains(&self, name: &str) -> bool {
        self.tensors.contains_key(name)
    }

    /// Extract a contiguous `U8` tensor as raw bytes.
    pub fn tensor_u8(&self, name: &str, expected_shape: &[usize]) -> Result<Vec<u8>> {
        let entry = self
            .tensors
            .get(name)
            .with_context(|| format!("missing tensor `{name}` in safetensors"))?;
        ensure!(
            entry.dtype == "U8",
            "tensor `{name}` dtype must be U8 (got `{}`)",
            entry.dtype
        );
        ensure!(
            entry.shape == expected_shape,
            "tensor `{name}` shape mismatch: expected {:?}, got {:?}",
            expected_shape,
            entry.shape
        );
        let expected_bytes = expected_shape
            .iter()
            .try_fold(1usize, |acc, &d| acc.checked_mul(d))
            .context("tensor element count overflow")?;
        let actual_bytes = entry.end - entry.start;
        ensure!(
            actual_bytes == expected_bytes,
            "tensor `{name}` byte length mismatch: expected {expected_bytes}, got {actual_bytes}"
        );
        Ok(self.data[entry.start..entry.end].to_vec())
    }

    /// Extract a contiguous `F32`, `F16`, or `BF16` tensor as finite `f32` values.
    pub fn tensor_f32(&self, name: &str, expected_shape: &[usize]) -> Result<Vec<f32>> {
        let entry = self
            .tensors
            .get(name)
            .with_context(|| format!("missing tensor `{name}` in safetensors"))?;
        let elem_bytes = match entry.dtype.as_str() {
            "F32" => 4usize,
            "F16" | "BF16" => 2usize,
            other => bail!("tensor `{name}` dtype must be F32, F16, or BF16 (got `{other}`)"),
        };
        ensure!(
            entry.shape == expected_shape,
            "tensor `{name}` shape mismatch: expected {:?}, got {:?}",
            expected_shape,
            entry.shape
        );

        let numel = expected_shape
            .iter()
            .try_fold(1usize, |acc, &d| acc.checked_mul(d))
            .context("tensor element count overflow")?;
        let expected_bytes = numel
            .checked_mul(elem_bytes)
            .context("tensor byte count overflow")?;
        let actual_bytes = entry.end - entry.start;
        ensure!(
            actual_bytes == expected_bytes,
            "tensor `{name}` byte length mismatch: expected {expected_bytes}, got {actual_bytes}"
        );

        let slice = &self.data[entry.start..entry.end];
        let mut out = Vec::with_capacity(numel);
        match entry.dtype.as_str() {
            "F32" => {
                let (chunks, _) = slice.as_chunks::<4>();
                for chunk in chunks {
                    let v = f32::from_le_bytes(*chunk);
                    if !v.is_finite() {
                        bail!("tensor `{name}` contains non-finite weight ({v})");
                    }
                    out.push(v);
                }
            }
            "F16" => {
                let (chunks, _) = slice.as_chunks::<2>();
                for chunk in chunks {
                    let v = f16_to_f32(u16::from_le_bytes(*chunk));
                    if !v.is_finite() {
                        bail!("tensor `{name}` contains non-finite F16 weight ({v})");
                    }
                    out.push(v);
                }
            }
            "BF16" => {
                let (chunks, _) = slice.as_chunks::<2>();
                for chunk in chunks {
                    let v = bf16_to_f32(u16::from_le_bytes(*chunk));
                    if !v.is_finite() {
                        bail!("tensor `{name}` contains non-finite BF16 weight ({v})");
                    }
                    out.push(v);
                }
            }
            _ => unreachable!(),
        }
        Ok(out)
    }
}

#[cfg(test)]
pub(crate) fn encode_test_safetensors(
    metadata: &BTreeMap<String, String>,
    tensors: &[(&str, Vec<usize>, Vec<f32>)],
) -> Vec<u8> {
    let mut header = serde_json::Map::new();
    if !metadata.is_empty() {
        let mut meta_map = serde_json::Map::new();
        for (k, v) in metadata {
            meta_map.insert(k.clone(), Value::String(v.clone()));
        }
        header.insert("__metadata__".into(), Value::Object(meta_map));
    }

    let mut payload = Vec::new();
    for (name, shape, values) in tensors {
        let start = payload.len();
        for &v in values {
            payload.extend_from_slice(&v.to_le_bytes());
        }
        let end = payload.len();
        header.insert(
            (*name).to_string(),
            serde_json::json!({
                "dtype": "F32",
                "shape": shape,
                "data_offsets": [start, end],
            }),
        );
    }

    let header_bytes = serde_json::to_vec(&Value::Object(header)).unwrap();
    let mut out = Vec::with_capacity(8 + header_bytes.len() + payload.len());
    out.extend_from_slice(&(header_bytes.len() as u64).to_le_bytes());
    out.extend_from_slice(&header_bytes);
    out.extend_from_slice(&payload);
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn roundtrip_and_fail_closed_validation() {
        let mut meta = BTreeMap::new();
        meta.insert("arch".into(), "test".into());
        let raw = encode_test_safetensors(&meta, &[("w", vec![2, 2], vec![1.0, 2.0, 3.0, 4.0])]);
        let st = SafeTensors::from_bytes(&raw).unwrap();
        assert_eq!(st.metadata().get("arch").map(String::as_str), Some("test"));
        assert_eq!(
            st.tensor_f32("w", &[2, 2]).unwrap(),
            vec![1.0, 2.0, 3.0, 4.0]
        );

        // Shape mismatch fails closed.
        assert!(st.tensor_f32("w", &[4]).is_err());
        // Missing tensor fails closed.
        assert!(st.tensor_f32("missing", &[2, 2]).is_err());
        // Truncated bytes fail closed.
        assert!(SafeTensors::from_bytes(&raw[..raw.len() - 1]).is_err());
        assert!(SafeTensors::from_bytes(&[0u8; 4]).is_err());

        // Non-finite weight fails closed.
        let bad_nan = encode_test_safetensors(&meta, &[("w", vec![1], vec![f32::NAN])]);
        let st_nan = SafeTensors::from_bytes(&bad_nan).unwrap();
        assert!(st_nan.tensor_f32("w", &[1]).is_err());
    }

    #[test]
    fn f16_and_bf16_tensors_decode_and_reject_non_finite() {
        let mk_raw_u16 = |dtype: &str, vals: &[u16]| {
            let mut payload = Vec::new();
            for &v in vals {
                payload.extend_from_slice(&v.to_le_bytes());
            }
            let header = serde_json::json!({
                "w": {
                    "dtype": dtype,
                    "shape": [vals.len()],
                    "data_offsets": [0, payload.len()],
                }
            });
            let hb = serde_json::to_vec(&header).unwrap();
            let mut raw = Vec::with_capacity(8 + hb.len() + payload.len());
            raw.extend_from_slice(&(hb.len() as u64).to_le_bytes());
            raw.extend_from_slice(&hb);
            raw.extend_from_slice(&payload);
            raw
        };

        // F16: 0.0, 1.0, -2.5, 0.5, smallest positive subnormal (2^-24)
        let f16_raw = mk_raw_u16("F16", &[0x0000, 0x3C00, 0xC100, 0x3800, 0x0001]);
        let f16_st = SafeTensors::from_bytes(&f16_raw).unwrap();
        let dec16 = f16_st.tensor_f32("w", &[5]).unwrap();
        assert_eq!(dec16[0], 0.0);
        assert_eq!(dec16[1], 1.0);
        assert_eq!(dec16[2], -2.5);
        assert_eq!(dec16[3], 0.5);
        assert!((dec16[4] - 2.0f32.powi(-24)).abs() < 1e-10);

        // F16 Inf rejected
        let f16_inf = SafeTensors::from_bytes(&mk_raw_u16("F16", &[0x7C00])).unwrap();
        assert!(f16_inf.tensor_f32("w", &[1]).is_err());

        // BF16: 1.0 (0x3F80), -3.5 (0xC060)
        let bf16_st = SafeTensors::from_bytes(&mk_raw_u16("BF16", &[0x3F80, 0xC060])).unwrap();
        assert_eq!(bf16_st.tensor_f32("w", &[2]).unwrap(), vec![1.0, -3.5]);

        // BF16 NaN rejected
        let bf16_nan = SafeTensors::from_bytes(&mk_raw_u16("BF16", &[0x7FC0])).unwrap();
        assert!(bf16_nan.tensor_f32("w", &[1]).is_err());
    }
}
