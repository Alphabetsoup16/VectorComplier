//! Binary tensor transport server (`manifold latent-server`) eliminating JSON float arrays.
//!
//! Framing protocol (`latent_bin_v1`):
//! - Request frame:
//!   `[meta_len: u32 LE][meta_json: UTF-8][raw_tensor_bytes?: f16/f32 LE]`
//!   where `meta_json` is `{"op":"ping"|"synth","shape":[T,D]?,"dtype":"f16"|"f32"?,"args":{...}?}`.
//!   EOF or `meta_len == 0` closes the stream gracefully.
//! - Response frame:
//!   `[meta_len: u32 LE][tensor_len: u32 LE][meta_json: UTF-8][feedback_f32_le_bytes]`
//!   where `feedback_layout` maps `"z_prior"`/`"z_spec"`/`"z_obs"` -> `[byte_offset, byte_len]`.

use std::io::{BufReader, BufWriter, ErrorKind, Read, Write};
use std::time::Instant;

use anyhow::Context as _;
use serde::Deserialize;
use serde_json::{json, Map, Value};
use vc_bridge::{bf16_to_f32, f16_to_f32};

use crate::ops::{LatentFeedbackTensors, ManifoldConfig, ManifoldEngine, OpError};

pub const LATENT_BIN_PROTOCOL: &str = "latent_bin_v1";
const MAX_META_BYTES: usize = 4 * 1024 * 1024;
const MAX_SEQ_TOKENS: usize = 256;
const MAX_HIDDEN_DIM: usize = 8192;

#[derive(Debug, Deserialize)]
struct LatentFrameReq {
    #[serde(default)]
    op: Value,
    #[serde(default)]
    shape: Option<[usize; 2]>,
    #[serde(default)]
    dtype: Option<String>,
    #[serde(default)]
    args: Option<Value>,
}

#[derive(Copy, Clone, Debug, Eq, PartialEq)]
enum TensorDtype {
    F16,
    Bf16,
    F32,
}

impl TensorDtype {
    fn parse(raw: Option<&str>) -> Result<Self, OpError> {
        match raw.unwrap_or("f16") {
            "f16" | "float16" => Ok(Self::F16),
            "bf16" | "bfloat16" => Ok(Self::Bf16),
            "f32" | "float32" => Ok(Self::F32),
            other => Err(OpError::new(
                format!("unsupported tensor dtype `{other}`"),
                "Use `f16`, `bf16`, or `f32`.",
            )),
        }
    }

    const fn elem_bytes(self) -> usize {
        match self {
            Self::F16 | Self::Bf16 => 2,
            Self::F32 => 4,
        }
    }
}

fn read_exact_or_eof<R: Read>(reader: &mut R, buf: &mut [u8]) -> std::io::Result<bool> {
    let mut read_so_far = 0usize;
    while read_so_far < buf.len() {
        match reader.read(&mut buf[read_so_far..]) {
            Ok(0) => {
                if read_so_far == 0 {
                    return Ok(false);
                }
                return Err(std::io::Error::new(
                    ErrorKind::UnexpectedEof,
                    "truncated latent-server frame header",
                ));
            }
            Ok(n) => read_so_far += n,
            Err(e) if e.kind() == ErrorKind::Interrupted => {}
            Err(e) => return Err(e),
        }
    }
    Ok(true)
}

fn decode_raw_hidden_states(
    raw: &[u8],
    shape: [usize; 2],
    dtype: TensorDtype,
) -> Result<Vec<Vec<f32>>, OpError> {
    let [t, d] = shape;
    let mut seq = Vec::with_capacity(t);
    match dtype {
        TensorDtype::F16 => {
            let (pairs, rem) = raw.as_chunks::<2>();
            if !rem.is_empty() {
                return Err(OpError::new(
                    "unaligned f16 tensor byte buffer",
                    "Send exact `T * D * 2` little-endian f16 bytes.",
                ));
            }
            for row_pairs in pairs.chunks_exact(d) {
                let mut row = Vec::with_capacity(d);
                for &pair in row_pairs {
                    let v = f16_to_f32(u16::from_le_bytes(pair));
                    if !v.is_finite() {
                        return Err(OpError::new(
                            "binary hidden_states contains non-finite f16 value",
                            "Send finite float16 values.",
                        ));
                    }
                    row.push(v);
                }
                seq.push(row);
            }
        }
        TensorDtype::Bf16 => {
            let (pairs, rem) = raw.as_chunks::<2>();
            if !rem.is_empty() {
                return Err(OpError::new(
                    "unaligned bf16 tensor byte buffer",
                    "Send exact `T * D * 2` little-endian bf16 bytes.",
                ));
            }
            for row_pairs in pairs.chunks_exact(d) {
                let mut row = Vec::with_capacity(d);
                for &pair in row_pairs {
                    let v = bf16_to_f32(u16::from_le_bytes(pair));
                    if !v.is_finite() {
                        return Err(OpError::new(
                            "binary hidden_states contains non-finite bf16 value",
                            "Send finite bfloat16 values.",
                        ));
                    }
                    row.push(v);
                }
                seq.push(row);
            }
        }
        TensorDtype::F32 => {
            let (quads, rem) = raw.as_chunks::<4>();
            if !rem.is_empty() {
                return Err(OpError::new(
                    "unaligned f32 tensor byte buffer",
                    "Send exact `T * D * 4` little-endian f32 bytes.",
                ));
            }
            for row_quads in quads.chunks_exact(d) {
                let mut row = Vec::with_capacity(d);
                for &quad in row_quads {
                    let v = f32::from_le_bytes(quad);
                    if !v.is_finite() {
                        return Err(OpError::new(
                            "binary hidden_states contains non-finite f32 value",
                            "Send finite float32 values.",
                        ));
                    }
                    row.push(v);
                }
                seq.push(row);
            }
        }
    }
    Ok(seq)
}

fn write_response_frame<W: Write>(
    writer: &mut W,
    meta: &Value,
    tensor_bytes: &[u8],
) -> anyhow::Result<()> {
    let meta_bytes = serde_json::to_vec(meta).context("serialize latent-server response")?;
    let meta_len = u32::try_from(meta_bytes.len())
        .map_err(|_| anyhow::anyhow!("response metadata exceeds u32 frame limit"))?;
    let tensor_len = u32::try_from(tensor_bytes.len())
        .map_err(|_| anyhow::anyhow!("response tensor exceeds u32 frame limit"))?;
    writer.write_all(&meta_len.to_le_bytes())?;
    writer.write_all(&tensor_len.to_le_bytes())?;
    writer.write_all(&meta_bytes)?;
    if !tensor_bytes.is_empty() {
        writer.write_all(tensor_bytes)?;
    }
    writer.flush()?;
    Ok(())
}

fn pack_feedback_tensors(fb: &LatentFeedbackTensors) -> (Value, Vec<u8>) {
    let mut layout = Map::new();
    let mut bytes = Vec::new();
    for (name, vec) in [
        ("z_prior", &fb.z_prior),
        ("z_spec", &fb.z_spec),
        ("z_obs", &fb.z_obs),
    ] {
        if vec.is_empty() {
            continue;
        }
        let off = bytes.len();
        let blen = vec.len() * 4;
        bytes.reserve(blen);
        for &v in vec {
            bytes.extend_from_slice(&v.to_le_bytes());
        }
        layout.insert(name.into(), json!([off, blen]));
    }
    (Value::Object(layout), bytes)
}

/// Serve binary `latent_bin_v1` requests over any `Read`/`Write` pair until EOF or `meta_len == 0`.
pub fn serve_latent_stream<R: Read, W: Write>(
    engine: &ManifoldEngine,
    reader: R,
    writer: W,
) -> anyhow::Result<()> {
    let mut rdr = BufReader::new(reader);
    let mut wtr = BufWriter::new(writer);

    loop {
        let mut hdr = [0u8; 4];
        if !read_exact_or_eof(&mut rdr, &mut hdr)? {
            break;
        }
        let meta_len = u32::from_le_bytes(hdr) as usize;
        if meta_len == 0 {
            break;
        }
        if meta_len > MAX_META_BYTES {
            let err = json!({
                "ok": false,
                "error": format!("request metadata length {meta_len} exceeds {MAX_META_BYTES} bytes"),
                "hint": "Keep request metadata under 4 MiB and send tensors in the binary payload.",
            });
            write_response_frame(&mut wtr, &err, &[])?;
            anyhow::bail!("latent-server frame metadata exceeded maximum size");
        }
        let mut meta_buf = vec![0u8; meta_len];
        rdr.read_exact(&mut meta_buf)
            .context("read latent-server request metadata")?;

        let req: LatentFrameReq = match serde_json::from_slice(&meta_buf) {
            Ok(r) => r,
            Err(e) => {
                let err = json!({
                    "ok": false,
                    "error": format!("invalid request metadata JSON: {e}"),
                    "hint": "Send JSON matching `{op, shape?, dtype?, args?}`.",
                });
                write_response_frame(&mut wtr, &err, &[])?;
                anyhow::bail!("unknown latent-server frame boundary");
            }
        };

        // Drain the binary payload upfront when `shape` is specified so framing stays synchronized.
        let mut raw_seq: Option<Vec<Vec<f32>>> = None;
        let mut tensor_err: Option<OpError> = None;
        if let Some([t, d]) = req.shape {
            if !(1..=MAX_SEQ_TOKENS).contains(&t) || !(1..=MAX_HIDDEN_DIM).contains(&d) {
                let err = json!({
                    "ok": false,
                    "error": format!("invalid binary tensor shape [{t}, {d}]"),
                    "hint": "Use `shape: [tokens, d_in]` with 1 <= tokens <= 256 and 1 <= d_in <= 8192.",
                });
                write_response_frame(&mut wtr, &err, &[])?;
                anyhow::bail!("invalid latent-server tensor shape [{t}, {d}]");
            }
            let dtype = match TensorDtype::parse(req.dtype.as_deref()) {
                Ok(dt) => dt,
                Err(e) => {
                    let err = json!({
                        "ok": false,
                        "error": e.message,
                        "hint": e.hint,
                    });
                    write_response_frame(&mut wtr, &err, &[])?;
                    anyhow::bail!("invalid latent-server dtype");
                }
            };
            let byte_len = t
                .checked_mul(d)
                .and_then(|n| n.checked_mul(dtype.elem_bytes()))
                .ok_or_else(|| anyhow::anyhow!("tensor byte length overflow"))?;
            let mut raw = vec![0u8; byte_len];
            rdr.read_exact(&mut raw)
                .context("read latent-server binary tensor payload")?;
            match decode_raw_hidden_states(&raw, [t, d], dtype) {
                Ok(seq) => raw_seq = Some(seq),
                Err(e) => tensor_err = Some(e),
            }
        }

        if let Some(err) = tensor_err {
            let body = json!({
                "ok": false,
                "error": err.message,
                "hint": err.hint,
            });
            write_response_frame(&mut wtr, &body, &[])?;
            continue;
        }

        let t0 = Instant::now();
        // Only validate the operation after consuming its complete tensor.
        let args = match req.args {
            Some(Value::Object(args)) => args,
            None => Map::new(),
            Some(_) => {
                write_response_frame(
                    &mut wtr,
                    &json!({"ok": false, "error": "args must be an object"}),
                    &[],
                )?;
                continue;
            }
        };
        match req.op.as_str().unwrap_or_default() {
            "ping" => {
                let resp = json!({
                    "ok": true,
                    "protocol": LATENT_BIN_PROTOCOL,
                    "version": env!("CARGO_PKG_VERSION"),
                    "max_seq_tokens": MAX_SEQ_TOKENS,
                    "dtypes": ["f16", "bf16", "f32"],
                    "server_ms": (t0.elapsed().as_secs_f64() * 1000.0 * 1000.0).round() / 1000.0,
                });
                write_response_frame(&mut wtr, &resp, &[])?;
            }
            "synth" => match engine.op_synth_with_raw_hidden_states(&args, raw_seq.as_deref()) {
                Ok((outcome, fb)) => {
                    let (fb_layout, tensor_bytes) = pack_feedback_tensors(&fb);
                    let resp = json!({
                        "ok": true,
                        "result": outcome.structured,
                        "feedback_layout": fb_layout,
                        "server_ms": (t0.elapsed().as_secs_f64() * 1000.0 * 1000.0).round() / 1000.0,
                    });
                    write_response_frame(&mut wtr, &resp, &tensor_bytes)?;
                }
                Err(e) => {
                    let resp = json!({
                        "ok": false,
                        "error": e.message,
                        "hint": e.hint,
                        "server_ms": (t0.elapsed().as_secs_f64() * 1000.0 * 1000.0).round() / 1000.0,
                    });
                    write_response_frame(&mut wtr, &resp, &[])?;
                }
            },
            "rollout" => {
                match engine.op_rollout_with_raw_hidden_states(&args, raw_seq.as_deref()) {
                    Ok(res) => {
                        let resp = json!({
                            "ok": true,
                            "result": res,
                            "server_ms": (t0.elapsed().as_secs_f64() * 1000.0 * 1000.0).round() / 1000.0,
                        });
                        write_response_frame(&mut wtr, &resp, &[])?;
                    }
                    Err(e) => {
                        let resp = json!({
                            "ok": false,
                            "error": e.message,
                            "hint": e.hint,
                            "server_ms": (t0.elapsed().as_secs_f64() * 1000.0 * 1000.0).round() / 1000.0,
                        });
                        write_response_frame(&mut wtr, &resp, &[])?;
                    }
                }
            }
            other => {
                let resp = json!({
                    "ok": false,
                    "error": format!("unsupported latent-server op `{other}`"),
                    "hint": "Supported ops are `ping`, `synth`, and `rollout`.",
                });
                write_response_frame(&mut wtr, &resp, &[])?;
            }
        }
    }
    Ok(())
}

/// Run the persistent binary tensor server over stdio (`stdin` -> `stdout`).
pub fn run_latent_server_stdio(cfg: ManifoldConfig) -> anyhow::Result<()> {
    let engine = ManifoldEngine::new(cfg);
    let stdin = std::io::stdin();
    let stdout = std::io::stdout();
    serve_latent_stream(&engine, stdin.lock(), stdout.lock())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn decodes_bf16_and_rejects_non_finite() {
        // 1.0f32 = 0x3f80_0000 -> bf16 0x3f80; -2.5f32 = 0xc020_0000 -> bf16 0xc020.
        let mut raw = Vec::new();
        raw.extend_from_slice(&0x3f80u16.to_le_bytes());
        raw.extend_from_slice(&0xc020u16.to_le_bytes());
        let decoded = decode_raw_hidden_states(&raw, [1, 2], TensorDtype::Bf16);
        assert!(decoded.is_ok());
        if let Ok(rows) = decoded {
            assert_eq!(rows.len(), 1);
            assert!((rows[0][0] - 1.0).abs() < 1e-6);
            assert!((rows[0][1] + 2.5).abs() < 1e-6);
        }

        // +Inf in bf16 is 0x7f80.
        let inf_raw = 0x7f80u16.to_le_bytes();
        assert!(decode_raw_hidden_states(&inf_raw, [1, 1], TensorDtype::Bf16).is_err());
        assert_eq!(
            TensorDtype::parse(Some("bfloat16")).ok(),
            Some(TensorDtype::Bf16)
        );
    }
}
