//! Integration tests verifying pure-Rust loading & evaluation of default scalar decoder checkpoints.

#![forbid(unsafe_code)]

use std::path::PathBuf;

use vc_bridge::{LatentDecoder, SafetensorsLatentDecoder, EMBEDDING_DIM};

fn workspace_root() -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../..")
}

#[test]
fn loads_and_evaluates_v080_recap_checkpoints() {
    let root = workspace_root();
    let z: Vec<f32> = (0..EMBEDDING_DIM)
        .map(|i| ((i % 17) as f32 - 8.0) * 0.05)
        .collect();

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
