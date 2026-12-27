# vc-bridge

Owns checkpoint parsing and model inference in Rust. Encoders map behavioral examples or model hidden states into latent representations. Decoders turn the supported model inputs into constrained token sequences and Program IR. The token grammar lives in [vc-ir](../vc-ir/README.md).

| Input or task | Entry point |
| --- | --- |
| Classic 256-element latent vector | [`LatentDecoder`](src/decoder.rs) with the deterministic golden fixture, stub, or [`SafetensorsLatentDecoder`](src/transformer.rs) for the learned model |
| Typed behavioral examples | [`TypedSpecEncoder`](src/typed_encoder.rs) and [`TypedLatentDecoder`](src/typed_decoder.rs) |
| Hidden-state tensor or latent adapter | [`DirectLatentWasmDecoder`](src/direct_decoder.rs) and [latent adapters](src/latent_adapter.rs) |
| Checkpoint parsing and architecture metadata | [`SafeTensors`](src/safetensors.rs) and the [model manifest](../../models/manifest.json) |

Run `cargo test --locked -p vc-bridge`. Use the [typed decoder parity tests](tests/typed_wasm_v2.rs), [direct decoder fixtures](tests/direct_latent_decoder.rs) or [parser properties](tests/safetensors_proptest.rs) for focused changes. See the [MLX tooling guide](../../mlx/README.md) for evaluator and model-side code.
