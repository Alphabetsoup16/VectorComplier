use std::path::PathBuf;

use anyhow::{Context, Result};
use serde::Deserialize;
use vc_bridge::{LatentResampler, TypedLatentDecoder, RESAMPLER_ARCH};
use vc_ir::{validate_module, TypedValConfig, ValType};
use vc_lower_wasm::lower_module;

#[derive(Debug, Deserialize)]
struct LatentResamplerParityFixture {
    schema_version: u32,
    arch: String,
    source_model: String,
    source_layer: String,
    d_in: usize,
    num_slots: usize,
    samples: Vec<ResamplerParitySample>,
}

#[derive(Debug, Deserialize)]
struct ResamplerParitySample {
    category: String,
    prompt: String,
    sig_id: usize,
    hidden_states: Vec<Vec<f32>>,
    predicted_sig_id: usize,
    sig_logits: Vec<f32>,
    z_whole: Vec<f32>,
    parts: Vec<Vec<f32>>,
}

fn sample_typed_cfg(sig_id: usize, max_tokens: usize) -> TypedValConfig {
    let (params, result, locals, memory_pages) = match sig_id {
        1 => (vec![ValType::I64, ValType::I64], ValType::I64, vec![], None),
        2 => (vec![ValType::F32, ValType::F32], ValType::F32, vec![], None),
        3 => (
            vec![ValType::I32, ValType::I32],
            ValType::I32,
            vec![],
            Some(1),
        ),
        4 => (
            vec![ValType::I32],
            ValType::I32,
            vec![ValType::I32, ValType::I32],
            None,
        ),
        _ => (vec![ValType::I32, ValType::I32], ValType::I32, vec![], None),
    };
    TypedValConfig {
        params,
        result,
        locals,
        memory_pages,
        imports: vec![],
        helpers: vec![],
        max_tokens,
        max_control_depth: 2,
    }
}

#[test]
fn latent_resampler_matches_mlx_parity_and_decodes_valid_wasm() -> Result<()> {
    let crate_dir = PathBuf::from(env!("CARGO_MANIFEST_DIR"));
    let root = crate_dir
        .parent()
        .and_then(|p| p.parent())
        .context("locate repo root")?;
    let weights_path = root.join("models/latent_resampler_v1.safetensors");
    let dec_path = root.join("models/typed_decoder_v2.safetensors");
    let fixture_path = root.join("benchmarks/fixtures/latent_resampler_parity_v1.json");

    let fixture: LatentResamplerParityFixture =
        serde_json::from_str(&std::fs::read_to_string(&fixture_path)?)?;
    assert_eq!(fixture.schema_version, 1);
    assert_eq!(fixture.arch, RESAMPLER_ARCH);
    assert_eq!(fixture.source_model, "Qwen2.5-Coder-0.5B-Instruct-4bit");
    assert_ne!(fixture.source_layer, "");
    assert_eq!(fixture.d_in, 896);
    assert_eq!(fixture.num_slots, 8);
    assert_ne!(fixture.samples.len(), 0);

    let resampler = LatentResampler::from_file(&weights_path)?;
    assert_eq!(resampler.d_in(), fixture.d_in);
    assert_eq!(resampler.num_slots(), fixture.num_slots);

    let typed_dec = TypedLatentDecoder::from_file(&dec_path)?;

    for sample in &fixture.samples {
        let refs: Vec<&[f32]> = sample.hidden_states.iter().map(Vec::as_slice).collect();
        let proj = resampler.project_sequence(&refs)?;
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

        let part_refs: Vec<&[f32]> = proj.parts.iter().map(Vec::as_slice).collect();
        let cfg = sample_typed_cfg(sample.sig_id, typed_dec.config().max_seq_len);
        let (toks, mod_ir, _logp) = typed_dec.decode_typed_module_with_parts(
            &proj.z_whole,
            &part_refs,
            sample.sig_id,
            cfg,
            "run",
        )?;
        assert_ne!(toks.len(), 0);
        validate_module(&mod_ir)?;
        let wasm = lower_module(&mod_ir)?;
        assert_ne!(wasm.len(), 0, "empty wasm for `{}`", sample.category);
    }

    Ok(())
}
