# Tier-1 limits (Program IR v2)

IR limits are enforced by `validate_module` before lowering. See the [Rust limit definitions](../crates/vc-ir/src/limits.rs) for the complete list.

| Limit | Value |
|-------|------:|
| `MAX_PARAMS` | 16 |
| `MAX_DECLARED_LOCALS` | 1024 |
| `MAX_BODY_INSTRS` (tree nodes) | 16384 |
| `MAX_CONTROL_DEPTH` | 32 |
| `MAX_EXPORT_NAME_LEN` (UTF-8 bytes) | 128 |
| CLI / Wasm read cap | 16 MiB |

Guest execution uses Wasmtime fuel and optional `--wall-ms`. Wasm compilation defaults to a 30-second wall-time budget in [vc-verify](../crates/vc-verify/README.md).
