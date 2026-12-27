# Rust crates

Use this map to find the owner of a change and the closest tests. [Architecture](../docs/ARCHITECTURE.md) describes how the layers fit together.

| Crate | Ownership | Start here |
| --- | --- | --- |
| [`vc-ir`](vc-ir/README.md) | Program IR types, validation, diagnostics, decompilation and token masks | [AST](vc-ir/src/ast.rs), [validator tests](vc-ir/tests/validator_boundaries.rs) |
| [`vc-lower-wasm`](vc-lower-wasm/README.md) | IR-to-Wasm encoding, Wasm lifting, component and vectorized output | [Public API](vc-lower-wasm/src/lib.rs), [round-trip tests](vc-lower-wasm/tests/roundtrip_proptest.rs) |
| [`vc-verify`](vc-verify/README.md) | Wasm policy, Wasmtime invocation, host bindings and artifact evidence | [Runtime](vc-verify/src/lib.rs), [invocation tests](vc-verify/tests/invoke_checks.rs) |
| [`vc-smt`](vc-smt/README.md) | SMT equivalence, scalar contracts and concrete IR evaluation | [Solver](vc-smt/src/solver.rs), [differential tests](vc-smt/tests/differential_proptest.rs) |
| [`vc-refine`](vc-refine/README.md) | Candidate search, typed repair and IR optimization | [Public API](vc-refine/src/lib.rs), [rewrite tests](vc-refine/tests/egraph_soundness_proptest.rs) |
| [`vc-bridge`](vc-bridge/README.md) | Rust checkpoint parsing, latent encoders and constrained decoders | [Public API](vc-bridge/src/lib.rs), [typed parity tests](vc-bridge/tests/typed_wasm_v2.rs) |
| [`vc-link`](vc-link/README.md) | Typed capability linking, symbol tables, WIT and composition | [Public API](vc-link/src/lib.rs), [symbol identity tests](vc-link/tests/stable_helper_identity.rs) |
| [`vc-manifold`](vc-manifold/README.md) | `manifold` CLI, MCP and persistent mask/tensor servers | [Dispatcher](vc-manifold/src/ops/mod.rs), [CLI and MCP tests](vc-manifold/tests/sync_and_mcp.rs) |
| [`vc-cli`](vc-cli/README.md) | `vectorc` compiler, Wasm runner, corpus and evaluation oracle | [CLI](vc-cli/src/main.rs), [smoke tests](vc-cli/tests/cli_smoke.rs) |
| [`vc-py`](vc-py/README.md) | Optional PyO3 acceleration for the Python SDK | [Extension](vc-py/src/lib.rs), [SDK parity tests](../sdk/python/tests/test_native_accel.py) |

Run focused checks from the repository root with `cargo test --locked -p <crate>` for workspace packages. The [native Python extension](vc-py/README.md) uses its own workspace and checks. See the [development guide](../docs/DEVELOPMENT.md) for toolchain setup and CI coverage.
