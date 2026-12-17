//! Parity tests between Apple Silicon MLX CAFT models and pure-Rust `vc-bridge`.

#![forbid(unsafe_code)]

use std::fs;
use std::path::PathBuf;

use anyhow::{Context, Result};
use serde_json::Value;
use vc_bridge::{SafetensorsSpecEncoder, SafetensorsValueExpert, EMBEDDING_DIM};

fn workspace_root() -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../..")
}

fn as_f32_vec(val: &Value) -> Result<Vec<f32>> {
    val.as_array()
        .context("expected JSON array of floats")?
        .iter()
        .map(|v| Ok(v.as_f64().context("expected float")? as f32))
        .collect()
}

fn as_i32_vec(val: &Value) -> Result<Vec<i32>> {
    val.as_array()
        .context("expected JSON array of ints")?
        .iter()
        .map(|v| {
            let n = v.as_i64().context("expected int")?;
            Ok(i32::try_from(n)?)
        })
        .collect()
}

#[test]
fn caft_v1_encoder_and_value_expert_match_mlx_parity_within_1e3() -> Result<()> {
    let root = workspace_root();
    let enc_path = root.join("models/spec_encoder_caft_v1.safetensors");
    let val_path = root.join("models/value_expert_caft_v1.safetensors");
    let fix_path = root.join("benchmarks/fixtures/caft_v1_parity.json");
    if !enc_path.is_file() || !val_path.is_file() || !fix_path.is_file() {
        return Ok(());
    }

    let enc = SafetensorsSpecEncoder::from_file(&enc_path)?;
    let critic = SafetensorsValueExpert::load_file(&val_path)?;
    let fixture: Value = serde_json::from_str(&fs::read_to_string(&fix_path)?)?;

    let specs = fixture["specs"].as_array().context("specs array")?;
    assert_eq!(specs.len(), 2);

    for spec in specs {
        let name = spec["name"].as_str().context("spec name")?;
        let num_params = usize::try_from(spec["num_params"].as_u64().context("num_params")?)?;
        let raw_cases = spec["cases"].as_array().context("cases")?;
        let mut decoded_cases = Vec::with_capacity(raw_cases.len());
        for c in raw_cases {
            let args = as_i32_vec(&c["args"])?;
            let y = i32::try_from(c["expect_i32"].as_i64().context("expect_i32")?)?;
            decoded_cases.push((args, y));
        }
        let refs: Vec<(&[i32], i32)> = decoded_cases
            .iter()
            .map(|(a, y)| (a.as_slice(), *y))
            .collect();

        let out = enc.encode_cases_with_parts(num_params, &refs)?;
        assert_eq!(out.z_whole.len(), EMBEDDING_DIM);

        let want_z = as_f32_vec(&spec["z_whole"])?;
        for (i, (&got, &want)) in out.z_whole.iter().zip(want_z.iter()).enumerate() {
            assert!(
                (got - want).abs() < 1e-3,
                "{name} z_whole[{i}] rust={got} mlx={want}"
            );
        }

        let want_heads = spec["parts_head"].as_array().context("parts_head")?;
        assert_eq!(out.parts.len(), want_heads.len());
        for (p_idx, (part, wh_val)) in out.parts.iter().zip(want_heads.iter()).enumerate() {
            let want_head = as_f32_vec(wh_val)?;
            for (d, (&got, &want)) in part[..want_head.len()]
                .iter()
                .zip(want_head.iter())
                .enumerate()
            {
                assert!(
                    (got - want).abs() < 1e-3,
                    "{name} part[{p_idx}][{d}] rust={got} mlx={want}"
                );
            }
        }

        let matched = &spec["matched_value"];
        let want_probs = as_f32_vec(&matched["probs"])?;
        let got_probs =
            critic.predict_distribution_with_parts(&out.z_whole, &out.z_whole, &out.parts)?;
        for (i, (&got, &want)) in got_probs.iter().zip(want_probs.iter()).enumerate() {
            assert!(
                (got - want).abs() < 1e-3,
                "{name} matched prob[{i}] rust={got} mlx={want}"
            );
        }

        let want_ev = matched["expected_value"].as_f64().context("ev")? as f32;
        let got_ev = critic.expected_value_with_parts(&out.z_whole, &out.z_whole, &out.parts)?;
        assert!(
            (got_ev - want_ev).abs() < 1e-3,
            "{name} matched ev rust={got_ev} mlx={want_ev}"
        );

        let want_sims = as_f32_vec(&matched["grounding_sims"])?;
        let want_alphas = matched["attention_weights"]
            .as_array()
            .context("attention_weights")?;
        let loc = critic.localize_spec_parts(&out.z_whole, &out.parts)?;
        assert_eq!(loc.len(), want_sims.len());
        for (k, (rep, &want_sim)) in loc.iter().zip(want_sims.iter()).enumerate() {
            assert!(
                (rep.grounding_sim - want_sim).abs() < 1e-3,
                "{name} matched sim[{k}] rust={} mlx={want_sim}",
                rep.grounding_sim
            );
            let want_w = as_f32_vec(&want_alphas[k])?;
            for (s, (&got_a, &want_a)) in
                rep.attention_weights.iter().zip(want_w.iter()).enumerate()
            {
                assert!(
                    (got_a - want_a).abs() < 1e-3,
                    "{name} matched alpha[{k}][{s}] rust={got_a} mlx={want_a}"
                );
            }
        }

        let bad = &spec["mismatched_value"];
        let z_bad = as_f32_vec(&bad["z_candidate"])?;
        let bad_probs = critic.predict_distribution_with_parts(&z_bad, &out.z_whole, &out.parts)?;
        for (i, (&got, &want)) in bad_probs
            .iter()
            .zip(as_f32_vec(&bad["probs"])?.iter())
            .enumerate()
        {
            assert!(
                (got - want).abs() < 1e-3,
                "{name} mismatched prob[{i}] rust={got} mlx={want}"
            );
        }
        let want_bad_ev = bad["expected_value"].as_f64().context("bad ev")? as f32;
        let bad_ev = critic.expected_value_with_parts(&z_bad, &out.z_whole, &out.parts)?;
        assert!(
            (bad_ev - want_bad_ev).abs() < 1e-3,
            "{name} mismatched ev rust={bad_ev} mlx={want_bad_ev}"
        );
        let want_bad_sims = as_f32_vec(&bad["grounding_sims"])?;
        let bad_loc = critic.localize_spec_parts(&z_bad, &out.parts)?;
        for (k, (rep, &want_sim)) in bad_loc.iter().zip(want_bad_sims.iter()).enumerate() {
            assert!(
                (rep.grounding_sim - want_sim).abs() < 1e-3,
                "{name} mismatched sim[{k}] rust={} mlx={want_sim}",
                rep.grounding_sim
            );
        }
    }
    Ok(())
}
