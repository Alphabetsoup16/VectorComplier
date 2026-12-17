//! Benchmark pure-Rust CPU Safetensors decoding latency & throughput across model widths/depths.
#![allow(clippy::expect_used)]

use std::path::PathBuf;
use std::time::Instant;

use serde_json::json;
use vc_bridge::{SafetensorsLatentDecoder, EMBEDDING_DIM};

fn main() -> anyhow::Result<()> {
    let args: Vec<String> = std::env::args().collect();
    let path = args.get(1).map_or_else(
        || PathBuf::from("models/decoder_v6_caft.safetensors"),
        PathBuf::from,
    );
    let iters: usize = args
        .get(2)
        .and_then(|s| s.parse().ok())
        .unwrap_or(64)
        .max(1);

    let decoder = SafetensorsLatentDecoder::from_file(&path)?;
    let cfg = decoder.config().clone();

    // Deterministic latent probe vectors + warmup
    let mut vectors = Vec::with_capacity(iters);
    let mut seed = 0x9E37_79B9_7F4A_7C15u64;
    for _ in 0..iters {
        let mut z = Vec::with_capacity(EMBEDDING_DIM);
        for _ in 0..EMBEDDING_DIM {
            seed = seed
                .wrapping_mul(6_364_136_223_846_793_005)
                .wrapping_add(1_442_695_040_888_963_407);
            let u = ((seed >> 40) as f32) / 16_777_216.0;
            z.push(u * 2.0 - 1.0);
        }
        vectors.push(z);
    }

    for z in vectors.iter().take(4) {
        let _ = decoder.decode_tokens_with_params(z, 2)?;
    }

    let mut latencies_ms = Vec::with_capacity(iters);
    let mut total_tokens = 0usize;
    let t_start = Instant::now();
    for z in &vectors {
        let t0 = Instant::now();
        let toks = decoder.decode_tokens_with_params(z, 2)?;
        total_tokens += toks.len();
        latencies_ms.push(t0.elapsed().as_secs_f64() * 1000.0);
    }
    let total_s = t_start.elapsed().as_secs_f64().max(1e-9);
    latencies_ms.sort_by(f64::total_cmp);
    let p50 = latencies_ms[latencies_ms.len() / 2];
    let p95 = latencies_ms[(latencies_ms.len() * 95 / 100).min(latencies_ms.len() - 1)];
    let mean = latencies_ms.iter().sum::<f64>() / (latencies_ms.len() as f64);

    println!(
        "{}",
        json!({
            "path": path.display().to_string(),
            "d_model": cfg.d_model,
            "n_layers": cfg.n_layers,
            "n_heads": cfg.n_heads,
            "d_ff": cfg.d_ff,
            "iters": iters,
            "mean_ms": (mean * 1000.0).round() / 1000.0,
            "p50_ms": (p50 * 1000.0).round() / 1000.0,
            "p95_ms": (p95 * 1000.0).round() / 1000.0,
            "decodes_per_sec": ((iters as f64 / total_s) * 10.0).round() / 10.0,
            "tokens_per_sec": ((total_tokens as f64 / total_s) * 10.0).round() / 10.0,
        })
    );
    Ok(())
}
