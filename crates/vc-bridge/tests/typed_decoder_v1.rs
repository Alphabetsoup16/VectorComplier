use anyhow::{Context, Result};
use serde::Deserialize;
use std::path::PathBuf;
use vc_bridge::{TypedLatentDecoder, EMBEDDING_DIM};
use vc_ir::{TypedValConfig, ValType};

#[derive(Debug, Deserialize)]
struct TypedParityFile {
    schema_version: u32,
    cases: Vec<TypedParityCase>,
}

#[derive(Debug, Deserialize)]
struct TypedParityCase {
    category: String,
    sig_id: usize,
    cfg: TypedCfgFixture,
    z: Vec<f32>,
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

#[test]
fn typed_decoder_v1_matches_mlx_parity_and_emits_100pct_valid_wasm() -> Result<()> {
    let root = PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .parent()
        .and_then(|p| p.parent())
        .context("locate workspace root")?
        .to_path_buf();

    let dec = TypedLatentDecoder::from_file(&root.join("models/typed_decoder_v1.safetensors"))?;
    let raw = std::fs::read_to_string(root.join("benchmarks/fixtures/typed_v1_parity.json"))
        .context("read benchmarks/fixtures/typed_v1_parity.json")?;
    let fixture: TypedParityFile = serde_json::from_str(&raw)?;
    anyhow::ensure!(fixture.schema_version == 1);
    anyhow::ensure!(!fixture.cases.is_empty());

    let mut max_logit_diff = 0.0f32;
    for case in &fixture.cases {
        let logits = dec.first_step_logits(&case.z, case.sig_id)?;
        anyhow::ensure!(logits.len() == case.mlx_step0_logits.len());
        for (&a, &b) in logits.iter().zip(case.mlx_step0_logits.iter()) {
            max_logit_diff = max_logit_diff.max((a - b).abs());
        }

        let cfg = TypedValConfig {
            params: case
                .cfg
                .params
                .iter()
                .map(|s| parse_vt(s))
                .collect::<Result<Vec<_>>>()?,
            result: parse_vt(&case.cfg.result)?,
            locals: case
                .cfg
                .locals
                .iter()
                .map(|s| parse_vt(s))
                .collect::<Result<Vec<_>>>()?,
            memory_pages: case.cfg.memory_pages,
            imports: Vec::new(),
            helpers: Vec::new(),
            max_tokens: dec.config().max_seq_len,
            max_control_depth: case.cfg.max_control_depth,
        };
        let (toks, module) = dec.decode_typed_module(&case.z, case.sig_id, cfg, "run")?;
        anyhow::ensure!(!toks.is_empty(), "{}: empty decode", case.category);
        vc_ir::validate_module(&module)?;
        let wasm = vc_lower_wasm::lower_module(&module)?;
        anyhow::ensure!(!wasm.is_empty(), "{}: empty lowered wasm", case.category);
    }

    anyhow::ensure!(
        max_logit_diff < 1e-3,
        "typed_decoder_v1 step0 max_logit_diff {max_logit_diff} >= 1e-3"
    );

    // Fuzz 50 random z vectors across i32 / i64 / f32 / memory configs -> 100% valid Wasm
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
            },
        ),
        (
            3,
            TypedValConfig {
                params: vec![ValType::I32],
                result: ValType::I32,
                locals: vec![ValType::I32],
                memory_pages: Some(1),
                imports: vec![],
                helpers: vec![],
                max_tokens: 48,
                max_control_depth: 2,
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
