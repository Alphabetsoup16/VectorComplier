use std::path::PathBuf;

use anyhow::{Context, Result};
use serde::Deserialize;
use vc_bridge::{LatentFeedbackProjector, EMBEDDING_DIM, FEEDBACK_PROJ_ARCH};

#[derive(Debug, Deserialize)]
struct DirectFeedbackParityFixture {
    schema_version: u32,
    arch: String,
    d_out: usize,
    num_tokens: usize,
    samples: Vec<DirectFeedbackParitySample>,
}

#[derive(Debug, Deserialize)]
struct DirectFeedbackParitySample {
    pass_rate: f32,
    z_obs: Vec<f32>,
    z_spec: Vec<f32>,
    tokens: Vec<Vec<f32>>,
}

fn resolve_cached_or_local(root: &std::path::Path, fname: &str) -> Option<PathBuf> {
    let local = root.join("models").join(fname);
    if local.is_file() {
        return Some(local);
    }
    let home = std::env::var_os("HOME")?;
    let cached = PathBuf::from(home)
        .join(".cache")
        .join("vectorcompiler")
        .join("models")
        .join(fname);
    cached.is_file().then_some(cached)
}

#[test]
fn direct_feedback_projector_matches_mlx_parity() -> Result<()> {
    let crate_dir = PathBuf::from(env!("CARGO_MANIFEST_DIR"));
    let root = crate_dir
        .parent()
        .and_then(|p| p.parent())
        .context("locate repo root")?;
    let fixture_path = root.join("benchmarks/fixtures/direct_feedback_proj_parity_v1.json");
    let Some(weights_path) = resolve_cached_or_local(root, "direct_feedback_proj_v1.safetensors")
    else {
        eprintln!(
            "skipping direct_feedback_proj parity test (not present in models/ or ~/.cache/vectorcompiler/models/)"
        );
        return Ok(());
    };
    if !fixture_path.is_file() {
        eprintln!(
            "skipping direct_feedback_proj parity test (fixture missing: {})",
            fixture_path.display()
        );
        return Ok(());
    }

    let fixture: DirectFeedbackParityFixture =
        serde_json::from_str(&std::fs::read_to_string(&fixture_path)?)?;
    assert_eq!(fixture.schema_version, 1);
    assert_eq!(fixture.arch, FEEDBACK_PROJ_ARCH);
    assert!(!fixture.samples.is_empty());

    let proj = LatentFeedbackProjector::from_file(&weights_path)?;
    assert_eq!(proj.z_dim(), EMBEDDING_DIM);
    assert_eq!(proj.d_out(), fixture.d_out);
    assert_eq!(proj.num_tokens(), fixture.num_tokens);

    for (idx, sample) in fixture.samples.iter().enumerate() {
        let got = proj.project(&sample.z_obs, &sample.z_spec, sample.pass_rate)?;
        assert_eq!(got.len(), sample.tokens.len());
        let mut max_diff = 0.0f32;
        for (row_g, row_e) in got.iter().zip(sample.tokens.iter()) {
            assert_eq!(row_g.len(), row_e.len());
            for (&a, &b) in row_g.iter().zip(row_e.iter()) {
                max_diff = max_diff.max((a - b).abs());
            }
        }
        assert!(
            max_diff < 1e-3,
            "direct_feedback_proj sample {idx} parity diff {max_diff} >= 1e-3"
        );
    }
    Ok(())
}

#[test]
fn synthetic_direct_feedback_projector_roundtrip() -> Result<()> {
    let z_dim = EMBEDDING_DIM;
    let d_hid = 16usize;
    let d_out = 64usize;
    let num_tokens = 4usize;
    let d_in = 3 * z_dim + 1;

    let vary = |len: usize, scale: f32| -> Vec<f32> {
        (0..len)
            .map(|i| (((i * 31) % 23) as f32 - 11.0) * scale)
            .collect()
    };

    let tensors: Vec<(&str, Vec<usize>, Vec<f32>)> = vec![
        ("ln_in.weight", vec![d_in], vec![1.0; d_in]),
        ("ln_in.bias", vec![d_in], vec![0.0; d_in]),
        ("fc1.weight", vec![d_hid, d_in], vary(d_hid * d_in, 0.02)),
        ("fc1.bias", vec![d_hid], vec![0.0; d_hid]),
        ("fc2.weight", vec![d_hid, d_hid], vary(d_hid * d_hid, 0.03)),
        ("fc2.bias", vec![d_hid], vec![0.0; d_hid]),
        (
            "fc_out.weight",
            vec![num_tokens * d_out, d_hid],
            vary(num_tokens * d_out * d_hid, 0.02),
        ),
        (
            "fc_out.bias",
            vec![num_tokens * d_out],
            vec![0.0; num_tokens * d_out],
        ),
        (
            "pos_emb",
            vec![num_tokens, d_out],
            vary(num_tokens * d_out, 0.05),
        ),
        ("ln_out.weight", vec![d_out], vec![1.0; d_out]),
        ("ln_out.bias", vec![d_out], vec![0.0; d_out]),
    ];

    let mut hdr = serde_json::Map::new();
    let mut meta = serde_json::Map::new();
    for (k, v) in [
        ("arch", FEEDBACK_PROJ_ARCH.to_string()),
        ("z_dim", z_dim.to_string()),
        ("d_hid", d_hid.to_string()),
        ("d_out", d_out.to_string()),
        ("num_tokens", num_tokens.to_string()),
    ] {
        meta.insert(k.into(), serde_json::Value::String(v));
    }
    hdr.insert("__metadata__".into(), serde_json::Value::Object(meta));
    let mut data = Vec::new();
    for (name, shape, vals) in tensors {
        let start = data.len();
        for f in vals {
            data.extend_from_slice(&f.to_le_bytes());
        }
        let end = data.len();
        hdr.insert(
            name.into(),
            serde_json::json!({
                "dtype": "F32",
                "shape": shape,
                "data_offsets": [start, end],
            }),
        );
    }
    let mut hdr_bytes = serde_json::to_vec(&serde_json::Value::Object(hdr))?;
    while !hdr_bytes.len().is_multiple_of(8) {
        hdr_bytes.push(b' ');
    }
    let mut raw = (hdr_bytes.len() as u64).to_le_bytes().to_vec();
    raw.extend_from_slice(&hdr_bytes);
    raw.extend_from_slice(&data);

    let proj = LatentFeedbackProjector::from_bytes(&raw)?;
    let z_obs = vec![0.25f32; z_dim];
    let z_spec = vec![-0.15f32; z_dim];
    let t1 = proj.project(&z_obs, &z_spec, 0.5)?;
    let t2 = proj.project(&z_obs, &z_spec, 0.5)?;
    assert_eq!(t1, t2);
    assert_eq!(t1.len(), num_tokens);
    assert!(t1
        .iter()
        .all(|r| r.len() == d_out && r.iter().all(|v| v.is_finite())));
    let t3 = proj.project(&vec![0.8f32; z_dim], &z_spec, 0.0)?;
    assert_ne!(t1, t3);
    Ok(())
}
