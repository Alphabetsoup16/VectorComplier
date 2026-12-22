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
        allow_arena: false,
        i32_lits: vec![],
        i64_lits: vec![],
    }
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

fn verify_direct_parity_fixture(weights_fname: &str, fixture_relpath: &str) -> Result<()> {
    let crate_dir = PathBuf::from(env!("CARGO_MANIFEST_DIR"));
    let root = crate_dir
        .parent()
        .and_then(|p| p.parent())
        .context("locate repo root")?;
    let fixture_path = root.join(fixture_relpath);
    let Some(weights_path) = resolve_cached_or_local(root, weights_fname) else {
        eprintln!(
            "skipping direct_latent_decoder parity test ({weights_fname} not present in models/ or ~/.cache/vectorcompiler/models/)"
        );
        return Ok(());
    };
    if !fixture_path.is_file() {
        eprintln!(
            "skipping direct_latent_decoder parity test (fixture missing: {})",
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

#[test]
fn direct_latent_decoder_matches_mlx_parity_and_emits_valid_wasm() -> Result<()> {
    verify_direct_parity_fixture(
        "direct_latent_decoder_v1.safetensors",
        "benchmarks/fixtures/direct_latent_decoder_parity_v1.json",
    )
}

#[test]
fn direct_latent_decoder_7b_matches_mlx_parity_and_emits_valid_wasm() -> Result<()> {
    verify_direct_parity_fixture(
        "direct_latent_decoder_7b_v1.safetensors",
        "benchmarks/fixtures/direct_latent_decoder_7b_parity_v1.json",
    )
}

#[test]
fn direct_latent_decoder_supports_calibrated_temperature_override() -> Result<()> {
    use vc_bridge::{typed_token_id_by_name, SafeTensors, TYPED_VOCAB_SIZE};

    let d_in = 64usize;
    let d = 32usize;
    let n_heads = 4usize;
    let d_ff = 64usize;
    let vocab = TYPED_VOCAB_SIZE;
    let max_seq = 12usize;
    let max_enc = 8usize;
    let max_sigs = 8usize;

    let mut lm_bias = vec![-20.0f32; vocab];
    lm_bias[typed_token_id_by_name("local_get_0").context("local_get_0")?] = 10.0;
    lm_bias[typed_token_id_by_name("return").context("return")?] = 5.0;
    let mut sig_bias = vec![-5.0f32; max_sigs];
    sig_bias[0] = 5.0;

    let tensors: Vec<(&str, Vec<usize>, Vec<f32>)> = vec![
        ("ln_in.weight", vec![d_in], vec![1.0; d_in]),
        ("ln_in.bias", vec![d_in], vec![0.0; d_in]),
        ("in_proj.weight", vec![d, d_in], vec![0.01; d * d_in]),
        ("in_proj.bias", vec![d], vec![0.0; d]),
        ("enc_pos_emb", vec![max_enc, d], vec![0.0; max_enc * d]),
        ("kv_ln.weight", vec![d], vec![1.0; d]),
        ("kv_ln.bias", vec![d], vec![0.0; d]),
        (
            "sig_head.weight",
            vec![max_sigs, d],
            vec![0.0; max_sigs * d],
        ),
        ("sig_head.bias", vec![max_sigs], sig_bias),
        ("tok_emb.weight", vec![vocab, d], vec![0.01; vocab * d]),
        (
            "dec_pos_emb.weight",
            vec![max_seq + 1, d],
            vec![0.0; (max_seq + 1) * d],
        ),
        ("sig_emb.weight", vec![max_sigs, d], vec![0.0; max_sigs * d]),
        ("blocks.0.ln1.weight", vec![d], vec![1.0; d]),
        ("blocks.0.ln1.bias", vec![d], vec![0.0; d]),
        (
            "blocks.0.self_qkv.weight",
            vec![3 * d, d],
            vec![0.01; 3 * d * d],
        ),
        ("blocks.0.self_qkv.bias", vec![3 * d], vec![0.0; 3 * d]),
        ("blocks.0.self_out.weight", vec![d, d], vec![0.01; d * d]),
        ("blocks.0.self_out.bias", vec![d], vec![0.0; d]),
        ("blocks.0.ln_cross.weight", vec![d], vec![1.0; d]),
        ("blocks.0.ln_cross.bias", vec![d], vec![0.0; d]),
        ("blocks.0.cross_q.weight", vec![d, d], vec![0.01; d * d]),
        ("blocks.0.cross_q.bias", vec![d], vec![0.0; d]),
        (
            "blocks.0.cross_kv.weight",
            vec![2 * d, d],
            vec![0.01; 2 * d * d],
        ),
        ("blocks.0.cross_kv.bias", vec![2 * d], vec![0.0; 2 * d]),
        ("blocks.0.cross_out.weight", vec![d, d], vec![0.01; d * d]),
        ("blocks.0.cross_out.bias", vec![d], vec![0.0; d]),
        ("blocks.0.ln2.weight", vec![d], vec![1.0; d]),
        ("blocks.0.ln2.bias", vec![d], vec![0.0; d]),
        ("blocks.0.fc1.weight", vec![d_ff, d], vec![0.01; d_ff * d]),
        ("blocks.0.fc1.bias", vec![d_ff], vec![0.0; d_ff]),
        ("blocks.0.fc2.weight", vec![d, d_ff], vec![0.01; d * d_ff]),
        ("blocks.0.fc2.bias", vec![d], vec![0.0; d]),
        ("ln_f.weight", vec![d], vec![1.0; d]),
        ("ln_f.bias", vec![d], vec![0.0; d]),
        ("lm_head.weight", vec![vocab, d], vec![0.0; vocab * d]),
        ("lm_head.bias", vec![vocab], lm_bias),
    ];

    let mut hdr = serde_json::Map::new();
    let mut meta = serde_json::Map::new();
    for (k, v) in [
        ("arch", DIRECT_DECODER_ARCH.to_string()),
        ("d_in", d_in.to_string()),
        ("d_model", d.to_string()),
        ("n_layers", "1".into()),
        ("n_heads", n_heads.to_string()),
        ("d_ff", d_ff.to_string()),
        ("vocab_size", vocab.to_string()),
        ("max_seq_len", max_seq.to_string()),
        ("max_enc_len", max_enc.to_string()),
        ("max_sigs", max_sigs.to_string()),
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

    let st = SafeTensors::from_bytes(&raw)?;
    let dec = DirectLatentWasmDecoder::from_safetensors(&st)?;
    let seq = vec![vec![0.5f32; d_in], vec![-0.25f32; d_in]];
    let cfg = sample_typed_cfg(0, max_seq);
    let (c1, _) = dec.decode_candidates_with_temp(&seq, Some(0), cfg.clone(), "run", 4, 0.35, 7)?;
    let (c2, _) = dec.decode_candidates_with_temp(&seq, Some(0), cfg, "run", 4, 0.35, 7)?;
    assert_eq!(c1.len(), c2.len());
    assert_ne!(c1.len(), 0);
    for ((t1, m1, _), (t2, _, _)) in c1.iter().zip(c2.iter()) {
        assert_eq!(t1, t2);
        validate_module(m1)?;
    }
    Ok(())
}
