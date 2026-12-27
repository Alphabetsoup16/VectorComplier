# vc-ir

Owns Program IR v2, the typed instruction format shared by decoding, lowering and verification. A `.vcir` file is a JSON `Module` with an exported function, optional helper functions, typed imports and optional bounded linear memory. This crate works on IR without a Wasm runtime.

| Change | Entry point |
| --- | --- |
| Types and instruction semantics | [`ast.rs`](src/ast.rs) defines `Module`, `Func`, `Instr`, `ValType` and `PROGRAM_IR_VERSION`. |
| Typing, control flow and limits | [`validate_module`](src/validate.rs) checks stack types, control flow, calls and bounds. [`limits.rs`](src/limits.rs) and [`metrics.rs`](src/metrics.rs) define limits and structural metrics. |
| Diagnostics and editing | [`diagnostics.rs`](src/diagnostics.rs) owns `VCIR_*`, `validate_report` and repair plans. [`patch.rs`](src/patch.rs) applies compare-and-swap edits. [`decompile.rs`](src/decompile.rs) renders readable source. |
| Token grammar | [`tokens.rs`](src/tokens.rs) implements the 31-token `i32` codec and stack mask. [`typed_mask.rs`](src/typed_mask.rs) owns typed token modes and masks. |

Run `cargo test --locked -p vc-ir`. Start with the [validator boundary tests](tests/validator_boundaries.rs) and [validation properties](tests/validate_proptest.rs). Update the [IR format guide](../../docs/PROGRAM_IR.md) and [v2 schema](../../schemas/program_ir_v2.schema.json) when changing the wire format.
