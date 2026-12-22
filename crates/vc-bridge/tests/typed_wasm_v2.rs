use anyhow::{Context, Result};
use serde::Deserialize;
use std::path::PathBuf;
use vc_bridge::{TypedIoCase, TypedLatentDecoder, TypedScalar, TypedSpecEncoder, EMBEDDING_DIM};
use vc_ir::{FuncSig, TypedValConfig, ValType};

#[derive(Debug, Deserialize)]
struct TypedParityFile {
    schema_version: u32,
    cases: Vec<TypedParityCase>,
}

#[derive(Debug, Deserialize)]
struct TypedScalarFixture {
    #[serde(rename = "type")]
    ty: String,
    value: serde_json::Value,
}

#[derive(Debug, Deserialize)]
struct TypedIoCaseFixture {
    args: Vec<TypedScalarFixture>,
    expect: TypedScalarFixture,
}

#[derive(Debug, Deserialize)]
struct TypedParityCase {
    category: String,
    sig_id: usize,
    cfg: TypedCfgFixture,
    io_cases: Vec<TypedIoCaseFixture>,
    z: Vec<f32>,
    #[serde(default)]
    parts: Vec<Vec<f32>>,
    mlx_step0_logits: Vec<f32>,
}

#[derive(Debug, Deserialize)]
struct TypedCfgFixture {
    params: Vec<String>,
    result: String,
    locals: Vec<String>,
    memory_pages: Option<u32>,
    max_control_depth: usize,
}

fn parse_vt(s: &str) -> Result<ValType> {
    match s {
        "i32" => Ok(ValType::I32),
        "i64" => Ok(ValType::I64),
        "f32" => Ok(ValType::F32),
        "f64" => Ok(ValType::F64),
        other => anyhow::bail!("unsupported ValType `{other}`"),
    }
}

fn parse_scalar(s: &TypedScalarFixture) -> Result<TypedScalar> {
    match s.ty.as_str() {
        "i32" => {
            let v = s
                .value
                .as_i64()
                .and_then(|n| i32::try_from(n).ok())
                .context("invalid i32 fixture")?;
            Ok(TypedScalar::I32(v))
        }
        "i64" => {
            let v = s.value.as_i64().context("invalid i64 fixture")?;
            Ok(TypedScalar::I64(v))
        }
        "f32" => {
            let v = s.value.as_f64().context("invalid f32 fixture")? as f32;
            Ok(TypedScalar::F32(v))
        }
        other => anyhow::bail!("unsupported scalar type `{other}`"),
    }
}

#[test]
fn typed_encoder_and_decoder_v2_match_mlx_parity_and_emit_100pct_valid_wasm() -> Result<()> {
    let root = PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .parent()
        .and_then(|p| p.parent())
        .context("locate workspace root")?
        .to_path_buf();

    let enc = TypedSpecEncoder::from_file(&root.join("models/typed_spec_encoder_v1.safetensors"))?;
    let dec = TypedLatentDecoder::from_file(&root.join("models/typed_decoder_v2.safetensors"))?;
    let raw = std::fs::read_to_string(root.join("benchmarks/fixtures/typed_v2_parity.json"))
        .context("read benchmarks/fixtures/typed_v2_parity.json")?;
    let fixture: TypedParityFile = serde_json::from_str(&raw)?;
    anyhow::ensure!(fixture.schema_version == 2);
    anyhow::ensure!(!fixture.cases.is_empty());

    let mut max_z_diff = 0.0f32;
    let mut max_part_diff = 0.0f32;
    let mut max_logit_diff = 0.0f32;
    for case in &fixture.cases {
        let params: Vec<ValType> = case
            .cfg
            .params
            .iter()
            .map(|s| parse_vt(s))
            .collect::<Result<Vec<_>>>()?;
        let result = parse_vt(&case.cfg.result)?;
        let locals: Vec<ValType> = case
            .cfg
            .locals
            .iter()
            .map(|s| parse_vt(s))
            .collect::<Result<Vec<_>>>()?;
        let io_cases: Vec<TypedIoCase> = case
            .io_cases
            .iter()
            .map(|ic| {
                let args = ic
                    .args
                    .iter()
                    .map(parse_scalar)
                    .collect::<Result<Vec<_>>>()?;
                let expect = parse_scalar(&ic.expect)?;
                Ok(TypedIoCase::new(args, expect))
            })
            .collect::<Result<Vec<_>>>()?;
        let sig = FuncSig {
            params: params.clone(),
            results: vec![result],
        };

        let encoded = enc.encode_typed_cases_with_parts(
            &sig,
            case.sig_id,
            &io_cases,
            case.cfg.memory_pages.is_some(),
            !locals.is_empty(),
        )?;
        let rust_z = encoded.z_whole;
        anyhow::ensure!(rust_z.len() == case.z.len());
        for (&a, &b) in rust_z.iter().zip(case.z.iter()) {
            max_z_diff = max_z_diff.max((a - b).abs());
        }
        if !case.parts.is_empty() {
            anyhow::ensure!(encoded.parts.len() == case.parts.len());
            for (rp, mp) in encoded.parts.iter().zip(case.parts.iter()) {
                for (&a, &b) in rp.iter().zip(mp.iter()) {
                    max_part_diff = max_part_diff.max((a - b).abs());
                }
            }
        }

        let part_refs: Vec<&[f32]> = case.parts.iter().map(Vec::as_slice).collect();
        let logits = dec.first_step_logits_with_parts(&case.z, &part_refs, case.sig_id)?;
        anyhow::ensure!(logits.len() == case.mlx_step0_logits.len());
        for (&a, &b) in logits.iter().zip(case.mlx_step0_logits.iter()) {
            max_logit_diff = max_logit_diff.max((a - b).abs());
        }

        let cfg = TypedValConfig {
            params,
            result,
            locals,
            memory_pages: case.cfg.memory_pages,
            imports: Vec::new(),
            helpers: Vec::new(),
            max_tokens: dec.config().max_seq_len,
            max_control_depth: case.cfg.max_control_depth,
            allow_arena: false,
            i32_lits: vec![],
            i64_lits: vec![],
        };
        let rust_part_refs: Vec<&[f32]> = encoded.parts.iter().map(Vec::as_slice).collect();
        let (toks, module, _) =
            dec.decode_typed_module_with_parts(&rust_z, &rust_part_refs, case.sig_id, cfg, "run")?;
        anyhow::ensure!(!toks.is_empty(), "{}: empty decode", case.category);
        vc_ir::validate_module(&module)?;
        let wasm = vc_lower_wasm::lower_module(&module)?;
        anyhow::ensure!(!wasm.is_empty(), "{}: empty lowered wasm", case.category);
    }

    anyhow::ensure!(
        max_z_diff < 1e-3,
        "typed_spec_encoder max_z_diff {max_z_diff} >= 1e-3"
    );
    anyhow::ensure!(
        max_part_diff < 1e-3,
        "typed_spec_encoder max_part_diff {max_part_diff} >= 1e-3"
    );
    anyhow::ensure!(
        max_logit_diff < 1e-2,
        "typed_decoder step0 max_logit_diff {max_logit_diff} >= 1e-2"
    );

    // Fuzz 50 random z vectors across all 5 typed categories -> 100% valid Wasm
    let configs = [
        (0, TypedValConfig::default()),
        (
            1,
            TypedValConfig {
                params: vec![ValType::I64, ValType::I64],
                result: ValType::I64,
                locals: vec![ValType::I32],
                memory_pages: None,
                imports: vec![],
                helpers: vec![],
                max_tokens: 48,
                max_control_depth: 3,
                allow_arena: false,
                i32_lits: vec![],
                i64_lits: vec![],
            },
        ),
        (
            2,
            TypedValConfig {
                params: vec![ValType::F32, ValType::F32],
                result: ValType::F32,
                locals: vec![],
                memory_pages: None,
                imports: vec![],
                helpers: vec![],
                max_tokens: 48,
                max_control_depth: 3,
                allow_arena: false,
                i32_lits: vec![],
                i64_lits: vec![],
            },
        ),
        (
            3,
            TypedValConfig {
                params: vec![ValType::I32, ValType::I32],
                result: ValType::I32,
                locals: vec![],
                memory_pages: Some(1),
                imports: vec![],
                helpers: vec![],
                max_tokens: 48,
                max_control_depth: 2,
                allow_arena: false,
                i32_lits: vec![],
                i64_lits: vec![],
            },
        ),
        (
            4,
            TypedValConfig {
                params: vec![ValType::I32, ValType::I32],
                result: ValType::I32,
                locals: vec![ValType::I32],
                memory_pages: None,
                imports: vec![],
                helpers: vec![],
                max_tokens: 48,
                max_control_depth: 2,
                allow_arena: false,
                i32_lits: vec![],
                i64_lits: vec![],
            },
        ),
    ];
    for i in 0..50usize {
        let (sig_id, cfg) = configs[i % configs.len()].clone();
        let z: Vec<f32> = (0..EMBEDDING_DIM)
            .map(|j| (((i * 29 + j * 13) % 200) as f32 - 100.0) / 100.0)
            .collect();
        let (_toks, module) = dec.decode_typed_module(&z, sig_id, cfg, "run")?;
        vc_ir::validate_module(&module)?;
        let wasm = vc_lower_wasm::lower_module(&module)?;
        anyhow::ensure!(!wasm.is_empty());
    }

    Ok(())
}
