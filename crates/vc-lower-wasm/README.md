# vc-lower-wasm

Translates between Program IR v2 and supported WebAssembly. `lower_module(&module)` validates the IR before emitting bytes with `wasm-encoder`. It emits the declared export, helper functions, imports and bounded memory when present. Runtime policy and execution belong to [vc-verify](../vc-verify/README.md).

| Task | Entry point |
| --- | --- |
| Emit core Wasm from IR | [`lower_module`](src/lower.rs) |
| Lift a selected export from core Wasm | [`lift_wasm_function` and `list_wasm_exports`](src/lift.rs). Lifting supports the subset expressible as Program IR. Preserve the original bytes for behavior comparisons. |
| Emit a Wasm component | [`lower_component`](src/component.rs) |
| Emit accelerated output for a supported kernel | [`analyze_vectorizable_kernel`](src/vectorize.rs), [`lower_module_simd`](src/simd.rs) and [`emit_gpu_shader`](src/gpu.rs) |

Run `cargo test --locked -p vc-lower-wasm`. Start with [Wasm policy fixtures](tests/golden_wasm_policy.rs), [end-to-end execution](tests/end_to_end.rs) or [round-trip properties](tests/roundtrip_proptest.rs).
