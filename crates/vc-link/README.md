# vc-link

Owns Latent Dynamic Linking. It indexes typed Wasm exports, WIT declarations and built-in host capabilities, searches their semantic or behavioral representations, and links them into Program IR. Runtime import dispatch and sandbox limits are in [vc-verify](../vc-verify/README.md).

| Task | Entry point |
| --- | --- |
| Maintain symbol identity, contracts and provider metadata | [`LatentSymbolTable` and `RoutineContract`](src/symbol.rs) |
| Index, retrieve or link a capability | [`index_wasm_library`, `index_wit_file` and `synthesize_linked`](src/resolver.rs) |
| Compose or plan a group of functions | [`compose_verified_dag`](src/compose.rs), [`synthesize_module_plan`](src/plan.rs) and [`mine_verified_library`](src/mine.rs) |
| Read or emit a WIT interface | [`parse_wit_str` and `emit_wit_for_module`](src/wit.rs) |

Run `cargo test --locked -p vc-link` with Z3 on `PATH`. Use the [symbol identity tests](tests/stable_helper_identity.rs) for key stability. The [linking guide](../../docs/LATENT_DYNAMIC_LINKING.md) covers the `manifold link` interface and provider model.
