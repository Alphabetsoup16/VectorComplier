# Fuzz targets

This standalone Cargo workspace covers [IR parsing](fuzz_targets/vc_ir_parse_validate.rs), [Wasm lifting and verification](fuzz_targets/wasm_lift_verify.rs), [Wasm round trips](fuzz_targets/wasm_third_decoder_roundtrip.rs), [Safetensors parsing](fuzz_targets/safetensors_parse.rs) and [MCP request handling](fuzz_targets/manifold_mcp_rpc.rs). See [Cargo.toml](Cargo.toml) for target registration.

With nightly Rust and `cargo-fuzz`, build the targets from this directory.

```bash
cargo +nightly fuzz build
```

The [CI workflow](../.github/workflows/ci.yml) builds all targets. Keep reproducible fixes covered by a regression in the owning [crate](../crates/README.md).
