//! Integration tests verifying pure-Rust loading & evaluation of the `v0.8.0` RECAP checkpoints.

#![forbid(unsafe_code)]

use std::path::PathBuf;

use vc_bridge::{
    LatentDecoder, SafetensorsLatentDecoder, SafetensorsLatentFlow, SafetensorsValueExpert,
    EMBEDDING_DIM, VALUE_BINS,
};

fn workspace_root() -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../..")
}

#[test]
fn loads_and_evaluates_v080_recap_checkpoints() {
    let root = workspace_root();
    let z: Vec<f32> = (0..EMBEDDING_DIM)
        .map(|i| ((i % 17) as f32 - 8.0) * 0.05)
        .collect();
    let z_cond: Vec<f32> = (0..EMBEDDING_DIM)
        .map(|i| ((i % 13) as f32 - 6.0) * 0.04)
        .collect();

    let value_path = root.join("models/value_expert_v2.safetensors");
    let critic =
        SafetensorsValueExpert::load_file(&value_path).expect("load value_expert_v2.safetensors");
    let probs = critic
        .predict_distribution(&z, &z_cond)
        .expect("predict_distribution");
    assert_eq!(probs.len(), VALUE_BINS);
    assert!(probs.iter().all(|p| p.is_finite() && *p >= 0.0));
    let sum: f32 = probs.iter().sum();
    assert!((sum - 1.0).abs() < 1e-4, "probs sum = {sum}");
    let ev = critic.expected_value(&z, &z_cond).expect("expected_value");
    assert!(ev.is_finite() && (0.0..=1.0).contains(&ev), "ev = {ev}");

    let flow_path = root.join("models/latent_flow_v1.safetensors");
    let flow =
        SafetensorsLatentFlow::load_file(&flow_path).expect("load latent_flow_v1.safetensors");
    let proposals = flow
        .sample_latents(&z_cond, 4, 4, 42)
        .expect("sample_latents");
    assert_eq!(proposals.len(), 4);
    for p in &proposals {
        assert_eq!(p.len(), EMBEDDING_DIM);
        assert!(p.iter().all(|v| v.is_finite()));
    }

    let dec_path = root.join("models/decoder_v6_caft.safetensors");
    let dec =
        SafetensorsLatentDecoder::from_file(&dec_path).expect("load decoder_v6_caft.safetensors");
    let module = dec
        .decode_z_with_params(&z, 2)
        .expect("decode_z_with_params");
    vc_ir::validate_module(&module).expect("decoded v6_caft module validates");

    let smc = dec.decode_z_smc(&z, 2, 4, 1.0, 7).expect("decode_z_smc");
    assert_ne!(smc.len(), 0);
    for (m, w) in smc {
        assert!(w.is_finite() && w > 0.0);
        vc_ir::validate_module(&m).expect("every v6_caft SMC particle validates");
    }
}
