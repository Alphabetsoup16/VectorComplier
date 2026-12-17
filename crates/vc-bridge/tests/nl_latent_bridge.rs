use std::path::PathBuf;

use anyhow::{Context, Result};
use serde::Deserialize;
use vc_bridge::PromptLatentBridge;

#[derive(Debug, Deserialize)]
struct ParityFixture {
    schema_version: u32,
    arch: String,
    samples: Vec<ParitySample>,
}

#[derive(Debug, Deserialize)]
struct ParitySample {
    category: String,
    prompt: String,
    predicted_sig_id: usize,
    sig_logits: Vec<f32>,
    z_whole: Vec<f32>,
    parts: Vec<Vec<f32>>,
}

#[test]
fn nl_latent_bridge_matches_mlx_parity() -> Result<()> {
    let crate_dir = PathBuf::from(env!("CARGO_MANIFEST_DIR"));
    let root = crate_dir
        .parent()
        .and_then(|p| p.parent())
        .context("locate repo root")?;
    let weights_path = root.join("models/nl_latent_bridge_v1.safetensors");
    let fixture_path = root.join("benchmarks/fixtures/nl_latent_bridge_parity.json");

    let fixture: ParityFixture = serde_json::from_str(&std::fs::read_to_string(&fixture_path)?)?;
    assert_eq!(fixture.schema_version, 1);
    assert_eq!(fixture.arch, "nl_latent_bridge_v1");
    assert_ne!(fixture.samples.len(), 0);

    let bridge = PromptLatentBridge::from_file(&weights_path)?;

    for sample in &fixture.samples {
        let proj = bridge.encode_prompt(&sample.prompt)?;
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
