use std::path::PathBuf;

use anyhow::{Context, Result};
use serde::Deserialize;
use vc_bridge::LatentProjector;

#[derive(Debug, Deserialize)]
struct AdapterParityFixture {
    schema_version: u32,
    arch: String,
    source_layer: String,
    d_in: usize,
    samples: Vec<AdapterParitySample>,
}

#[derive(Debug, Deserialize)]
struct AdapterParitySample {
    category: String,
    prompt: String,
    hidden_state: Vec<f32>,
    predicted_sig_id: usize,
    sig_logits: Vec<f32>,
    z_whole: Vec<f32>,
    parts: Vec<Vec<f32>>,
}

#[test]
fn qwen4_layer0_adapter_matches_mlx_parity() -> Result<()> {
    let crate_dir = PathBuf::from(env!("CARGO_MANIFEST_DIR"));
    let root = crate_dir
        .parent()
        .and_then(|p| p.parent())
        .context("locate repo root")?;
    let weights_path = root.join("models/qwen4_latent_adapter_v1.safetensors");
    let fixture_path = root.join("benchmarks/fixtures/qwen4_latent_adapter_parity.json");

    let fixture: AdapterParityFixture =
        serde_json::from_str(&std::fs::read_to_string(&fixture_path)?)?;
    assert_eq!(fixture.schema_version, 1);
    assert_eq!(fixture.arch, "llm_latent_adapter_v1");
    assert_eq!(fixture.source_layer, "0_token_embd");
    assert_eq!(fixture.d_in, 2048);
    assert!(!fixture.samples.is_empty());

    let projector = LatentProjector::from_file(&weights_path)?;
    assert_eq!(projector.d_in(), 2048);

    for sample in &fixture.samples {
        let proj = projector.project(&sample.hidden_state)?;
        assert_eq!(
            proj.predicted_sig_id, sample.predicted_sig_id,
            "sig_id mismatch on `{}` ({})",
            sample.category, sample.prompt
        );

        let max_z_diff = proj
            .z_whole
            .iter()
            .zip(sample.z_whole.iter())
            .map(|(&a, &b)| (a - b).abs())
            .fold(0.0f32, f32::max);
        assert!(
            max_z_diff < 1e-3,
            "z_whole parity diff {max_z_diff} >= 1e-3 on `{}`",
            sample.category
        );

        let max_sig_diff = proj
            .sig_logits
            .iter()
            .zip(sample.sig_logits.iter())
            .map(|(&a, &b)| (a - b).abs())
            .fold(0.0f32, f32::max);
        assert!(
            max_sig_diff < 1e-3,
            "sig_logits parity diff {max_sig_diff} >= 1e-3 on `{}`",
            sample.category
        );

        assert_eq!(proj.parts.len(), sample.parts.len());
        let mut max_part_diff = 0.0f32;
        for (rp, mp) in proj.parts.iter().zip(sample.parts.iter()) {
            for (&a, &b) in rp.iter().zip(mp.iter()) {
                max_part_diff = max_part_diff.max((a - b).abs());
            }
        }
        assert!(
            max_part_diff < 1e-3,
            "parts parity diff {max_part_diff} >= 1e-3 on `{}`",
            sample.category
        );
    }

    Ok(())
}
