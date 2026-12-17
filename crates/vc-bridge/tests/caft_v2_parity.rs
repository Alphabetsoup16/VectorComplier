use anyhow::{Context, Result};
use serde::Deserialize;
use std::path::PathBuf;
use vc_bridge::{SafetensorsLatentDecoder, SafetensorsSpecEncoder};
use vc_ir::tokens::decode_tokens;

#[derive(Debug, Deserialize)]
struct ParityFile {
    schema_version: u32,
    cases: Vec<ParityCase>,
}

#[derive(Debug, Deserialize)]
struct ParityCase {
    num_params: usize,
    cases: Vec<IoCase>,
    mlx_z: Vec<f32>,
    mlx_parts_count: usize,
    mlx_tokens: Vec<usize>,
    mlx_step0_logits: Vec<f32>,
}

#[derive(Debug, Deserialize)]
struct IoCase {
    args: Vec<i32>,
    expect_i32: i32,
}

#[test]
fn caft_v2_joint_encoder_and_multipart_decoder_match_mlx_parity_within_1e3() -> Result<()> {
    let root = PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .parent()
        .and_then(|p| p.parent())
        .context("locate workspace root")?
        .to_path_buf();

    let enc =
        SafetensorsSpecEncoder::from_file(&root.join("models/spec_encoder_caft_v2.safetensors"))?;
    let dec =
        SafetensorsLatentDecoder::from_file(&root.join("models/decoder_v6_caft.safetensors"))?;
    anyhow::ensure!(
        dec.has_part_prefix(),
        "decoder_v6_caft.safetensors must enable multi-part prefix"
    );

    let fixture_raw = std::fs::read_to_string(root.join("benchmarks/fixtures/caft_v2_parity.json"))
        .context("read benchmarks/fixtures/caft_v2_parity.json")?;
    let fixture: ParityFile = serde_json::from_str(&fixture_raw)?;
    anyhow::ensure!(fixture.schema_version == 1);
    anyhow::ensure!(!fixture.cases.is_empty());

    let mut max_z_diff = 0.0f32;
    let mut max_logit_diff = 0.0f32;

    for (idx, item) in fixture.cases.iter().enumerate() {
        let pairs: Vec<(&[i32], i32)> = item
            .cases
            .iter()
            .map(|c| (c.args.as_slice(), c.expect_i32))
            .collect();
        let encoded = enc.encode_cases_with_parts(item.num_params, &pairs)?;
        anyhow::ensure!(encoded.z_whole.len() == item.mlx_z.len());
        anyhow::ensure!(encoded.parts.len() == item.mlx_parts_count);

        for (&a, &b) in encoded.z_whole.iter().zip(item.mlx_z.iter()) {
            max_z_diff = max_z_diff.max((a - b).abs());
        }

        let part_slices: Vec<&[f32]> = encoded.parts.iter().map(Vec::as_slice).collect();
        let step0_logits =
            dec.first_step_logits_with_parts(&encoded.z_whole, &part_slices, item.num_params)?;
        anyhow::ensure!(step0_logits.len() == item.mlx_step0_logits.len());
        for (&a, &b) in step0_logits.iter().zip(item.mlx_step0_logits.iter()) {
            max_logit_diff = max_logit_diff.max((a - b).abs());
        }

        let toks = dec.decode_tokens_with_parts(&encoded.z_whole, &part_slices, item.num_params)?;
        anyhow::ensure!(
            toks == item.mlx_tokens,
            "case {idx}: Rust tokens {toks:?} != MLX tokens {:?}",
            item.mlx_tokens
        );
        let module = decode_tokens(&toks, item.num_params, "run")?;
        vc_ir::validate_module(&module)?;
    }

    anyhow::ensure!(max_z_diff < 1e-3, "encoder max_z_diff {max_z_diff} >= 1e-3");
    anyhow::ensure!(
        max_logit_diff < 1e-3,
        "decoder step0 max_logit_diff {max_logit_diff} >= 1e-3"
    );
    Ok(())
}
