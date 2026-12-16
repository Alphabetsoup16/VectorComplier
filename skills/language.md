# Program IR v2 (agent language guide)

VectorCompiler’s executable waist is **Program IR v2** (`.vcir` JSON). Authority: `validate_module` in `vc-ir` + `schemas/program_ir_v2.schema.json`.

## Module shape

```json
{
  "program_ir_version": 2,
  "export_name": "run",
  "func": {
    "sig": { "params": ["i32", "i32"], "results": ["i32"] },
    "locals": [],
    "body": [
      { "op": "local_get", "index": 0 },
      { "op": "local_get", "index": 1 },
      { "op": "i32_add" },
      { "op": "return" }
    ]
  }
}
```

- **One** exported function; **one** scalar result in `sig.results`.
- `body` must end with a top-level **`return`** (never nested inside `block` / `if_else`).
- Types: `i32`, `i64`, `f32`, `f64` (Wasm scalars).

## Common instructions

| Kind | JSON | Stack effect (summary) |
|---|---|---|
| `local_get` | `{"op":"local_get","index":0}` | `→ value` |
| `local_set` | `{"op":"local_set","index":0}` | `value →` |
| `i32_const` | `{"op":"i32_const","value":42}` | `→ i32` |
| `i32_add` / `sub` / `mul` / `and` / `or` / `xor` / `shl` / `shr_s` | `{"op":"i32_add"}` | `i32, i32 → i32` |
| `i32_eq` / `lt_s` / `gt_s` | `{"op":"i32_lt_s"}` | `i32, i32 → i32` |
| `i32_eqz` | `{"op":"i32_eqz"}` | `i32 → i32` |
| `select` | `{"op":"select"}` | `T, T, i32 → T` |
| `return` | `{"op":"return"}` | (ends function) |
| `block` | `{"op":"block","body":[...]}` | structured control |
| `if_else` | `{"op":"if_else","then_body":[...],"else_body":[...]}` | branches must match stacks |

## Agent workflow

1. Emit or edit `.vcir` JSON.
2. `vectorc validate -i prog.vcir --json` — structured diagnostics (`VCIR_*` codes).
3. `vectorc explain VCIR_STK001 --json` / `vectorc fix --plan -i prog.vcir --json`.
4. `vectorc compile` → Wasm; `vectorc check` / `vectorc eval` for behavioral oracle.
5. Latent path: `z` (`f32[256]`) → `vectorc decode-z --decoder safetensors --weights models/decoder_v1.safetensors` → 100%-valid Program IR via `StackMaskState`.
