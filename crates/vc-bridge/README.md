# vc-bridge

**Latent → Program IR:** maps continuous latent vectors `z` (`f32[256]`) into validated `vc_ir::Module`s in `#![forbid(unsafe_code)]` Rust.

```mermaid
flowchart LR
  Z["z [256]"] --> DEC["SafetensorsLatentDecoder"]
  MASK["StackMaskState"] --> DEC
  DEC --> TOK["31-token IR sequence"]
  TOK --> VAL["decode_tokens + validate_module"]
```

## Decoders

| Implementation | Behavior |
|---|---|
| `StubLatentDecoder` | Validates `z.len() == 256` then errors until a learned decoder is selected |
| `GoldenLatentDecoder` | Deterministic `add` IR for pipeline smoke tests |
| `SafetensorsLatentDecoder` | Zero-dependency `.safetensors` parser + KV-cached causal Transformer masked by `StackMaskState` |

## CLI usage

```bash
cargo run --locked -p vc-cli -- decode-z \
  -z benchmarks/fixtures/z_add.json \
  -o /tmp/out.vcir \
  --decoder safetensors \
  --weights models/typed_decoder_v2.safetensors \
  --params 2
```

## Docs

- [ARCHITECTURE.md](../../docs/ARCHITECTURE.md)
- [MLX_AND_LATENT_SEARCH.md](../../docs/MLX_AND_LATENT_SEARCH.md)
- [PROGRAM_IR.md](../../docs/PROGRAM_IR.md)
