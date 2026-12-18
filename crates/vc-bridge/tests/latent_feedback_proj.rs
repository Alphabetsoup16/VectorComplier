use std::path::PathBuf;

use anyhow::{Context, Result};
use serde::Deserialize;
use vc_bridge::{LatentFeedbackProjector, EMBEDDING_DIM, FEEDBACK_PROJ_ARCH};

#[derive(Debug, Deserialize)]
struct FeedbackProjectorParityFixture {
    schema_version: u32,
    arch: String,
    z_dim: usize,
    d_out: usize,
    num_tokens: usize,
    samples: Vec<FeedbackParitySample>,
}

#[derive(Debug, Deserialize)]
struct FeedbackParitySample {
    label: String,
    pass_rate: f32,
    z_obs: Vec<f32>,
    z_spec: Vec<f32>,
    soft_tokens: Vec<Vec<f32>>,
}

#[test]
fn latent_feedback_projector_matches_mlx_parity() -> Result<()> {
    let crate_dir = PathBuf::from(env!("CARGO_MANIFEST_DIR"));
    let root = crate_dir
        .parent()
        .and_then(|p| p.parent())
        .context("locate repo root")?;
    let weights_path = root.join("models/latent_feedback_proj_v1.safetensors");
    let fixture_path = root.join("benchmarks/fixtures/latent_feedback_proj_parity_v1.json");

    let fixture: FeedbackProjectorParityFixture =
        serde_json::from_str(&std::fs::read_to_string(&fixture_path)?)?;
    assert_eq!(fixture.schema_version, 1);
    assert_eq!(fixture.arch, FEEDBACK_PROJ_ARCH);
    assert_eq!(fixture.z_dim, EMBEDDING_DIM);
    assert_eq!(fixture.d_out, 896);
    assert_eq!(fixture.num_tokens, 4);
    assert_ne!(fixture.samples.len(), 0);

    let projector = LatentFeedbackProjector::from_file(&weights_path)?;
    assert_eq!(projector.z_dim(), fixture.z_dim);
    assert_eq!(projector.d_out(), fixture.d_out);
    assert_eq!(projector.num_tokens(), fixture.num_tokens);

    for sample in &fixture.samples {
        let out = projector.project(&sample.z_obs, &sample.z_spec, sample.pass_rate)?;
        assert_eq!(out.len(), sample.soft_tokens.len());
        let mut max_diff = 0.0f32;
        for (row_r, row_m) in out.iter().zip(sample.soft_tokens.iter()) {
            assert_eq!(row_r.len(), row_m.len());
            for (&a, &b) in row_r.iter().zip(row_m.iter()) {
                assert!(a.is_finite(), "non-finite output on `{}`", sample.label);
                max_diff = max_diff.max((a - b).abs());
            }
        }
        assert!(
            max_diff < 1e-3,
            "soft_tokens parity diff {max_diff} >= 1e-3 on `{}`",
            sample.label
        );
    }

    Ok(())
}
