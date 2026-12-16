# vc-ir

**Program IR v2** — the semantic contract between latent decoders, lowering, and verification tooling. Includes JSON parsing, static stack validation, `VCIR_*` diagnostics, and the 31-token `StackMaskState` automaton. **No Wasm dependency.**

## Surface

| Item | Purpose |
|---|---|
| `ast.rs` | `Module`, `Func`, `Instr`, `ValType`, `PROGRAM_IR_VERSION = 2` |
| `validate.rs` | Stack typing, control-flow balance, tier-1 size caps |
| `diagnostics.rs` | `VCIR_*` codes, `FixPlan`, `explain_code`, `validate_report` |
| `tokens.rs` | 31-token `i32` codec (`encode_module`, `decode_tokens`, `StackMaskState`) |
| `limits.rs` / `metrics.rs` | Static bounds and AST metrics |

## Docs

- [PROGRAM_IR.md](../../docs/PROGRAM_IR.md)
- [ARCHITECTURE.md](../../docs/ARCHITECTURE.md)
- [AGENT_INTERFACE.md](../../docs/AGENT_INTERFACE.md)
