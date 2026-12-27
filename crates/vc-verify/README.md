# vc-verify

Owns sandboxed Wasm execution and artifact evidence. Its runtime accepts Wasm bytes, typed arguments, an export name and execution limits. Changes to Program IR or formal IR equivalence belong in [vc-ir](../vc-ir/README.md) or [vc-smt](../vc-smt/README.md).

| Task | Entry point |
| --- | --- |
| Inspect a Wasm module before execution | [`check_wasm_policy` and `WasmPolicy`](src/lib.rs) |
| Compile and invoke core Wasm | [`CompiledModule`, `InvokeSession` and `Limits`](src/lib.rs) cover fuel, optional wall time, scalar results and memory readback. |
| Bind permitted imports or invoke a component | [`HostRegistry`](src/host.rs) and [`CompiledComponent`](src/component.rs) |
| Read or check artifact evidence | [`receipt.rs`](src/receipt.rs) and [`certificate.rs`](src/certificate.rs) |

Run `cargo test --locked -p vc-verify`. Start with [invocation checks](tests/invoke_checks.rs) for limits and runtime behavior or [DSP fixtures](tests/dsp_kernels.rs) for typed kernels. See the [runtime security model](../../docs/SECURITY.md).
