use std::path::PathBuf;

use anyhow::{Context, Result};
use serde::Deserialize;
use vc_bridge::IntactJumpOperator;

#[derive(Debug, Deserialize)]
struct ParityFixture {
    schema_version: u32,
    arch: String,
    samples: Vec<ParitySample>,
}

#[derive(Debug, Deserialize)]
struct ParitySample {
    category: String,
    sig_id: usize,
    z_cur: Vec<f32>,
    z_goal: Vec<f32>,
    delta_mu: Vec<f32>,
    sigma: Vec<f32>,
}

#[test]
fn intact_jump_matches_mlx_parity() -> Result<()> {
    let crate_dir = PathBuf::from(env!("CARGO_MANIFEST_DIR"));
    let root = crate_dir
        .parent()
        .and_then(|p| p.parent())
        .context("locate repo root")?;
    let weights_path = root.join("models/intact_jump_v1.safetensors");
    let fixture_path = root.join("benchmarks/fixtures/intact_jump_parity.json");

    let fixture: ParityFixture = serde_json::from_str(&std::fs::read_to_string(&fixture_path)?)?;
    assert_eq!(fixture.schema_version, 1);
    assert_eq!(fixture.arch, "intact_jump_v1");
    assert_ne!(fixture.samples.len(), 0);

    let op = IntactJumpOperator::from_file(&weights_path)?;

    for sample in &fixture.samples {
        let pred = op.predict(&sample.z_cur, &sample.z_goal, sample.sig_id)?;
        let max_mu_diff = pred
            .delta_mu
            .iter()
            .zip(sample.delta_mu.iter())
            .map(|(&a, &b)| (a - b).abs())
            .fold(0.0f32, f32::max);
        assert!(
            max_mu_diff < 1e-3,
            "delta_mu parity diff {max_mu_diff} >= 1e-3 on `{}`",
            sample.category
        );

        let max_sig_diff = pred
            .sigma
            .iter()
            .zip(sample.sigma.iter())
            .map(|(&a, &b)| (a - b).abs())
            .fold(0.0f32, f32::max);
        assert!(
            max_sig_diff < 1e-3,
            "sigma parity diff {max_sig_diff} >= 1e-3 on `{}`",
            sample.category
        );
    }

    Ok(())
}
