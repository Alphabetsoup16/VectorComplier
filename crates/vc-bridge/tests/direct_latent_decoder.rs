use std::path::PathBuf;

use anyhow::{Context, Result};
use serde::Deserialize;
use vc_bridge::{DirectLatentWasmDecoder, DIRECT_DECODER_ARCH};
use vc_ir::{validate_module, TypedValConfig, ValType};
use vc_lower_wasm::lower_module;

#[derive(Debug, Deserialize)]
struct DirectParityFixture {
    schema_version: u32,
    arch: String,
    source_model: String,
    source_layer: String,
    d_in: usize,
    vocab_size: usize,
    samples: Vec<DirectParitySample>,
}

#[derive(Debug, Deserialize)]
struct DirectParitySample {
    category: String,
    prompt: String,
    hidden_states: Vec<Vec<f32>>,
    predicted_sig_id: usize,
    first_step_logits: Vec<f32>,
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
        4 => (vec![ValType::I32], ValType::I32, vec![ValType::I32], None),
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
fn direct_latent_decoder_matches_mlx_parity_and_emits_valid_wasm() -> Result<()> {
    let crate_dir = PathBuf::from(env!("CARGO_MANIFEST_DIR"));
    let root = crate_dir
        .parent()
        .and_then(|p| p.parent())
        .context("locate repo root")?;
    let weights_path = root.join("models/direct_latent_decoder_v1.safetensors");
    let fixture_path = root.join("benchmarks/fixtures/direct_latent_decoder_parity_v1.json");
    if !weights_path.is_file() || !fixture_path.is_file() {
        eprintln!(
            "skipping direct_latent_decoder parity test (not promoted on disk: {} / {})",
            weights_path.display(),
            fixture_path.display()
        );
        return Ok(());
    }

    let fixture: DirectParityFixture =
        serde_json::from_str(&std::fs::read_to_string(&fixture_path)?)?;
    assert_eq!(fixture.schema_version, 1);
    assert_eq!(fixture.arch, DIRECT_DECODER_ARCH);
    assert_ne!(fixture.source_model, "");
    assert_ne!(fixture.source_layer, "");
    assert_ne!(fixture.samples.len(), 0);

    let dec = DirectLatentWasmDecoder::from_file(&weights_path)?;
    assert_eq!(dec.config().d_in, fixture.d_in);
    assert_eq!(dec.config().vocab_size, fixture.vocab_size);

    for sample in &fixture.samples {
        let pred_sig = dec.predict_sig_id(&sample.hidden_states)?;
        assert_eq!(
            pred_sig, sample.predicted_sig_id,
            "sig_id mismatch on `{}` ({})",
            sample.category, sample.prompt
        );

        let logits = dec.first_step_logits(&sample.hidden_states, Some(pred_sig))?;
        assert_eq!(logits.len(), sample.first_step_logits.len());
        let max_diff = logits
            .iter()
            .zip(sample.first_step_logits.iter())
            .map(|(&a, &b)| (a - b).abs())
            .fold(0.0f32, f32::max);
        assert!(
            max_diff < 1e-3,
            "first_step_logits parity diff {max_diff} >= 1e-3 on `{}`",
            sample.category
        );

        let cfg = sample_typed_cfg(pred_sig, dec.config().max_seq_len);
        let (toks, mod_greedy, _, _) =
            dec.decode_module(&sample.hidden_states, Some(pred_sig), cfg.clone(), "run")?;
        assert_ne!(toks, [] as [usize; 0]);
        validate_module(&mod_greedy)?;
        let wasm = lower_module(&mod_greedy)?;
        assert_ne!(wasm, [] as [u8; 0]);

        let (cands1, _) = dec.decode_candidates(
            &sample.hidden_states,
            Some(pred_sig),
            cfg.clone(),
            "run",
            4,
            7,
        )?;
        let (cands2, _) =
            dec.decode_candidates(&sample.hidden_states, Some(pred_sig), cfg, "run", 4, 7)?;
        assert_ne!(cands1.len(), 0);
        assert_eq!(cands1.len(), cands2.len());
        for (a, b) in cands1.iter().zip(cands2.iter()) {
            assert_eq!(a.0, b.0, "decode_candidates must be deterministic");
            validate_module(&a.1)?;
        }
    }
    Ok(())
}
