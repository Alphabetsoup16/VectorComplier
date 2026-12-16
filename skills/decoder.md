# Latent decoder contract (v1)

| Item | Contract |
|---|---|
| Input | `z`: `f32[256]` (`EMBEDDING_DIM = 256`) |
| Weights | `.safetensors` (`F32`, `arch = "latent_program_transformer_v1"`) |
| Decoding | Autoregressive 31-token Transformer masked by `vc_ir::tokens::StackMaskState` |
| Post-decode | `vc_ir::tokens::decode_tokens` + `validate_module` (100% valid by construction) |

Run in Rust:
`vectorc decode-z -z benchmarks/fixtures/z_add.json -o /tmp/out.vcir --decoder safetensors --weights models/decoder_v1.safetensors --params 2`

Score with `vectorc eval --suite benchmarks/vectorbench_v1/suite.json --task <id> --json` (`execute_rate` is the primary metric).
