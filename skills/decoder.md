# Latent decoder contract (v1)

| Item | Contract |
|---|---|
| Input | `z`: `f32[256]` (`EMBEDDING_DIM = 256`) |
| Weights | `.safetensors` (`F32`, `arch = "latent_program_transformer_v1"`) |
| Decoding | Autoregressive 31-token Transformer masked by `vc_ir::tokens::StackMaskState` |
| Post-decode | `vc_ir::tokens::decode_tokens` and `validate_module` |

The classic decoder is a [Rust library entry point](../crates/vc-bridge/README.md). For user-facing synthesis, use [`manifold synth`](../docs/MANIFOLD_MCP.md#exposed-mcp-surface--cli-parity). Use [`vectorc eval`](../crates/vc-cli/README.md) to score the resulting `.vcir` against a suite and task.
