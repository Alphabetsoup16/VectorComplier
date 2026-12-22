use std::path::PathBuf;

use anyhow::{Context, Result};
use serde::Deserialize;
use vc_bridge::{TypedIoCase, TypedLatentDecoder, TypedScalar, TypedSpecEncoder, EMBEDDING_DIM};
use vc_ir::{Func, FuncSig, ImportDecl, TypedValConfig, ValType};
use vc_lower_wasm::lower_module;

#[derive(Debug, Deserialize)]
struct V3ParityFixture {
    schema_version: u32,
    vocab_size: usize,
    cases: Vec<V3ParityCase>,
}

#[derive(Debug, Deserialize)]
struct ScalarFix {
    #[serde(rename = "type")]
    ty: String,
    value: serde_json::Value,
}

#[derive(Debug, Deserialize)]
struct CaseFix {
    args: Vec<ScalarFix>,
    expect: ScalarFix,
}

#[derive(Debug, Deserialize)]
struct V3ParityCase {
    id: String,
    sig_id: usize,
    param_types: Vec<String>,
    result_type: String,
    #[serde(default)]
    helpers: Vec<Func>,
    #[serde(default)]
    imports: Vec<ImportDecl>,
    public_cases: Vec<CaseFix>,
    z: Vec<f32>,
    parts: Vec<Vec<f32>>,
    mlx_step0_logits: Vec<f32>,
}

fn parse_vt(s: &str) -> Result<ValType> {
    match s {
        "i32" => Ok(ValType::I32),
        "i64" => Ok(ValType::I64),
        "f32" => Ok(ValType::F32),
        other => anyhow::bail!("unsupported ValType `{other}`"),
    }
}

fn parse_sc(s: &ScalarFix) -> Result<TypedScalar> {
    match s.ty.as_str() {
        "i32" => Ok(TypedScalar::I32(
            s.value
                .as_i64()
                .and_then(|n| i32::try_from(n).ok())
                .context("i32")?,
        )),
        "i64" => Ok(TypedScalar::I64(s.value.as_i64().context("i64")?)),
        "f32" => Ok(TypedScalar::F32(s.value.as_f64().context("f32")? as f32)),
        other => anyhow::bail!("unsupported scalar `{other}`"),
    }
}

#[test]
fn typed_decoder_v3_matches_mlx_parity_and_lowers_compositional_wasm() -> Result<()> {
    let crate_dir = PathBuf::from(env!("CARGO_MANIFEST_DIR"));
    let root = crate_dir
        .parent()
        .and_then(|p| p.parent())
        .context("locate repo root")?;
    let enc = TypedSpecEncoder::from_file(&root.join("models/typed_spec_encoder_v1.safetensors"))?;
    let dec = TypedLatentDecoder::from_file(&root.join("models/typed_decoder_v3.safetensors"))?;
    let fixture: V3ParityFixture = serde_json::from_str(&std::fs::read_to_string(
        root.join("benchmarks/fixtures/typed_decoder_v3_parity.json"),
    )?)?;

    assert_eq!(fixture.schema_version, 1);
    assert_eq!(dec.config().vocab_size, fixture.vocab_size);
    assert_eq!(fixture.vocab_size, 93);
    assert!(!fixture.cases.is_empty());

    for item in &fixture.cases {
        let ptypes: Vec<ValType> = item
            .param_types
            .iter()
            .map(|s| parse_vt(s))
            .collect::<Result<_>>()?;
        let rtype = parse_vt(&item.result_type)?;
        let sig = FuncSig {
            params: ptypes.clone(),
            results: vec![rtype],
        };
        let io_cases: Vec<TypedIoCase> = item
            .public_cases
            .iter()
            .map(|c| {
                let args = c.args.iter().map(parse_sc).collect::<Result<_>>()?;
                let expect = parse_sc(&c.expect)?;
                Ok(TypedIoCase {
                    args,
                    expect,
                    has_memory: false,
                    mem_in_nonzero_frac: 0.0,
                    mem_out_delta_frac: 0.0,
                    mem_words: [0; 4],
                })
            })
            .collect::<Result<_>>()?;
        let enc_out =
            enc.encode_typed_cases_with_parts(&sig, item.sig_id, &io_cases, false, false)?;
        let max_z_diff = enc_out
            .z_whole
            .iter()
            .zip(item.z.iter())
            .map(|(&a, &b)| (a - b).abs())
            .fold(0.0f32, f32::max);
        assert!(
            max_z_diff < 1e-3,
            "encoder z diff {max_z_diff} >= 1e-3 on {}",
            item.id
        );

        let part_refs: Vec<&[f32]> = item.parts.iter().map(Vec::as_slice).collect();
        assert_eq!(enc_out.z_whole.len(), EMBEDDING_DIM);
        let logits = dec.first_step_logits_with_parts(&item.z, &part_refs, item.sig_id)?;
        assert_eq!(logits.len(), item.mlx_step0_logits.len());
        let max_l_diff = logits
            .iter()
            .zip(item.mlx_step0_logits.iter())
            .map(|(&a, &b)| (a - b).abs())
            .fold(0.0f32, f32::max);
        assert!(
            max_l_diff < 1e-3,
            "decoder v3 logits diff {max_l_diff} >= 1e-3 on {}",
            item.id
        );

        let cfg = TypedValConfig {
            params: ptypes,
            result: rtype,
            locals: vec![],
            memory_pages: None,
            imports: item.imports.clone(),
            helpers: item.helpers.iter().map(|h| h.sig.clone()).collect(),
            max_tokens: dec.config().max_seq_len,
            max_control_depth: 2,
            allow_arena: false,
            i32_lits: vec![],
            i64_lits: vec![],
        };
        let (toks, mut m, _) =
            dec.decode_typed_module_with_parts(&item.z, &part_refs, item.sig_id, cfg, "run")?;
        assert_ne!(toks, [] as [usize; 0]);
        if !item.helpers.is_empty() {
            m.helpers.clone_from(&item.helpers);
        }
        vc_ir::validate_module(&m)?;
        let wasm = lower_module(&m)?;
        assert!(!wasm.is_empty(), "empty wasm on {}", item.id);
    }
    Ok(())
}
