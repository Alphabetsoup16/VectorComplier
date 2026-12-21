# Program IR v2 & Stack-Masked Tokenization

**Program IR v2** (`.vcir` JSON) is the semantic waist of VectorCompiler. Its schema is defined in [`schemas/program_ir_v2.schema.json`](../schemas/program_ir_v2.schema.json) and enforced authoritatively by `vc_ir::validate_module` in [`crates/vc-ir/src/validate.rs`](../crates/vc-ir/src/validate.rs).

---

## Module Structure

A Program IR v2 module defines a single exported function (`export_name`) with scalar Wasm-aligned parameters/locals and exactly one scalar return value:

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
      { "op": "local_get", "index": 0 },
      { "op": "local_get", "index": 1 },
      { "op": "i32_gt_s" },
      { "op": "select" },
      { "op": "return" }
    ]
  }
}
```

### Supported Instruction Set (`vc_ir::Instr`)

| Category | Instructions | Stack Effect |
|---|---|---|
| **Constants** | `i32_const`, `i64_const`, `f32_const`, `f64_const` | `→ T` |
| **i32 Arithmetic & Bitwise** | `i32_add`, `i32_sub`, `i32_mul`, `i32_and`, `i32_or`, `i32_xor`, `i32_shl`, `i32_shr_s` | `i32, i32 → i32` |
| **i32 Predicates** | `i32_eq`, `i32_lt_s`, `i32_gt_s` (`i32, i32 → i32`) · `i32_eqz` (`i32 → i32`) | `→ i32 (0 or 1)` |
| **i64 & Conversions** | `i64_add`, `i64_sub`, `i64_mul`, `i64_and`, `i64_or`, `i64_xor`, `i64_eq`, `i64_lt_s`, `i64_extend_i32_s`, `i32_wrap_i64` | Wasm `i64`/conversion rules |
| **Float & Conversions** | `f32_add/sub/mul/div`, `f32_gt`, `f64_add/sub/mul/div`, `i32_trunc_f32_s`, `f32_convert_i32_s` | Wasm scalar rules |
| **Branchless Conditional** | `select` (returns `val1` if `cond != 0` else `val2`) | `T, T, i32 → T` |
| **Locals, Calls & Memory** | `local_get`, `local_set`, `drop`, `call_import`, `call_local`, `i32_load`, `i32_load8_u`, `i32_store`, `i32_store8`, `i64_load`, `i64_store`, `f32_load`, `f32_store` (guarded by `memory_pages <= 16`, acyclic `helpers` DAG) | Wasm local/call/linear-memory rules |
| **Structured Control** | `block`, `loop`, `if_else`, `br`, `br_if`, trailing top-level `return` | Type- & branch-label-checked stacks |

### Tier-1 Static Caps (`crates/vc-ir/src/limits.rs`)

| Cap | Value | Diagnostic Code |
|---|---:|---|
| `MAX_PARAMS` | 16 | `VCIR_LIM001` |
| `MAX_DECLARED_LOCALS` | 1024 | `VCIR_LIM002` |
| `MAX_BODY_INSTRS` (AST tree nodes) | 16384 | `VCIR_LIM003` |
| `MAX_HELPERS` (DAG internal functions) | 16 | `VCIR_LIM004` |
| `MAX_CONTROL_DEPTH` | 32 | `VCIR_CTL002` |
| `MAX_MEMORY_PAGES` | 16 | `VCIR_MEM001` |
| `MAX_EXPORT_NAME_LEN` (UTF-8 bytes) | 128 | `VCIR_EXP002` |

---

## Discrete Token Vocabulary (`vc_ir::tokens`)

For neural decoding (`vc-bridge` and `mlx/vocab.py`), the `i32` scalar subset maps 1:1 to a canonical **31-token vocabulary** (`VOCAB_SIZE = 31`):

| IDs | Tokens | Notes |
|---|---|---|
| `0..=2` | `<pad>`, `<bos>`, `return` | Special / termination (`return` acts as EOS) |
| `3..=6` | `local_get_0` .. `local_get_3` | Parameter reads (`i < num_params`) |
| `7..=16` | `i32_const_{0,1,2,-1,3,4,8,10,16,42}` | Inline integer constants |
| `17..=28` | `i32_add`, `i32_sub`, `i32_mul`, `i32_xor`, `i32_and`, `i32_or`, `i32_shl`, `i32_shr_s`, `i32_eq`, `i32_eqz`, `i32_lt_s`, `i32_gt_s` | Binary / unary `i32` operations |
| `29..=30` | `select`, `drop` | Branchless conditional & stack pop |

---

## Stack-State Masking (`StackMaskState`)

![Stack-State Masking](assets/stack-masking.svg)

Given parameter count `num_params` and remaining non-return token budget `rem_after`, [`StackMaskState::valid_mask`](../crates/vc-ir/src/tokens.rs) permits a token with stack effect `(pops, pushes)` iff:

1. `stack_depth >= pops` (no stack underflow),
2. `idx < num_params` for `local_get_{idx}`, and
3. `next_depth = stack_depth - pops + pushes` satisfies the **reachability invariant**:
   ```text
   (next_depth >= 1 && next_depth - 1 <= rem_after) || (next_depth == 0 && rem_after >= 1)
   ```

**Why this guarantees termination:** Since every legal binary/ternary instruction reduces stack depth by at least 1, maintaining `depth - 1 <= rem_non_return` guarantees that when `rem_non_return == 0`, `stack_depth` **must equal `1`**, making `return` always legal and valid.

In addition, [`TypedStackMaskState`](../crates/vc-ir/src/typed_mask.rs) generalizes finite-horizon reachability across **multi-type value stacks (`i32`, `i64`, `f32`)**, **nested `block`/`loop`/`if_else`/`else`/`end` control labels**, **`br_if` targets**, **bounded linear memory (`97`-token typed vocabulary including `i32_load8_u_0`, `i32_store8_0`, `i64_load_0`, `i64_store_0`)**, and **compositional helper/host calls**—exposed to external LLMs, `DirectLatentWasmDecoder`, and RL policies via `manifold_mask` (supporting both numeric `prefix_tokens`, compact `prefix_names`, and strict `emit_json_schema` for Splash/`llguidance`) and `manifold mask-server` (`38,977.5` queries/sec).

**Structured Macro-IR (`120`-token vocabulary, backward-compatible with `85/93/97/105`):** [`crates/vc-ir/src/typed_mask.rs`](../crates/vc-ir/src/typed_mask.rs) and [`mlx/macro_ir_codec.py`](../mlx/macro_ir_codec.py) extend `TypedToken` at IDs `105..120` with 15 macro tokens (`ForLt(1..=4)`, `ForLe(3)`, `ForEnd`, `LoadU8Idx`, `LoadI32Idx`, `LoadI64Idx`, `ZeroLocal(1..=2)`, `AccAddLocal(1..=2)`, `AccXorLocal(1..=2)`) backed by `TypedControlKind::ForLoop` and automatic `extra_locals`. Both Rust decoders accept legacy `V2|V3|V4|V5|V6(120)|127` checkpoints seamlessly. Across `AlgoBench_v1` (`160/160` exact Wasmtime equivalence, `0` fallbacks), Macro-IR compresses mean program length **`24.0 -> 17.5` (`1.37x` shorter)**, `slice_byte_scan` **`32.4 -> 19.8` (`1.64x`)**, `slice_i32_i64_algo` **`38.8 -> 22.3` (`1.74x`)**, `compositional_dag` **`17.3 -> 12.2` (`1.42x`)**, and `long_gt_48` (`n=23`) **`52.6 -> 39.7` (`1.32x`, max `52`)**.

**`Macro-IR v3` Deterministic Arena / Bump Heap (`127`-token vocabulary, `v21`):** Opt-in via `TypedValConfig::allow_arena = true` (`allow_arena: true` in `manifold_mask` / `mask-server` / `MaskOracle`; requires `memory_pages >= 1`, capped at `MAX_MEMORY_PAGES = 16`). When `allow_arena` is `false` (default), the 7 new tokens are strictly omitted from `TypedStackMaskState::vocab`, keeping all `120`-vocab checkpoints (`v12–v18`) bit-exact. The allocator shares one linear-memory ABI with Component Model `cabi_realloc` (`ARENA_CURSOR_ADDR = 4092`, `ARENA_BASE_ADDR = 4096`, `ARENA_ALIGN = 8`, `WASM_PAGE_BYTES = 65_536`) and exposes IDs `120..127`: `arena_alloc` (`size -> ptr | 0`), `arena_mark` (`-> cursor`), `arena_reset` (`mark -> ()`, clamped into `[4096, cur]`), `arena_remaining` (`-> bytes`), `store_u8_idx`, `store_i32_idx`, and `store_i64_idx`. All 4 safety invariants (bounds/alignment, consecutive disjointness, mark/reset reclamation, hostile-mark clamping + untouched memory outside `4092..4096`) are formally Z3 `QF_ABV`-proven in [`crates/vc-smt/tests/arena_safety.rs`](../crates/vc-smt/tests/arena_safety.rs) (`0.03s`), and [`ArenaBench_v1`](../benchmarks/arena_bench_v1/suite.json) (`12/12`, `0.13s`) verifies dynamic slices, `rle_encode_u8`, `i64` buffers, `read_memory_offset="result"`, and live `CompiledComponent` `cabi_realloc` + `arena_alloc` interop.

**`Macro-IR v4` Full WebAssembly MVP (`160`-token vocabulary, `[u32; 5]` masks):** Extends canonical `TYPED_VOCAB_NAMES` from `127` → `160` tokens (`0..126` 100% preserved, backward-compatible across `85/93/97/105/120/127/160` checkpoints) with 33 opcodes at IDs `127..159`: `i32_div_s`, `i32_div_u`, `i32_rem_s`, `i32_rem_u`, `i32_ne`, `i32_le_s`, `i32_le_u`, `i32_ge_s`, `i32_ge_u`, `i32_clz`, `i32_ctz`, `i32_popcnt`, `i32_rotl`, `i32_rotr`, `i32_const_32`, `i32_const_100`, `local_get_6`, `local_set_6`, `local_get_7`, `local_set_7`, `i64_div_s`, `i64_rem_s`, `i64_shl`, `i64_shr_s`, `i64_shr_u`, `i64_gt_s`, `i64_extend_i32_u`, `i64_ne`, `f32_sqrt`, `f32_eq`, `f32_le`, `f32_ge` (verified exact Rust/Python parity via CI AST test `test_all_mlx_typed_vocab_tables_match_rust_canonical_120`). Notice `local_6..7` unlock 4-local iterative loops and multi-accumulator algorithms in native WebAssembly.

Both `vc-ir::decompile` and `vc-refine::egraph` handle pure scalar DAGs **and** structured imperative modules (`locals`, `loop`/`br_if`/`if_else`, `i32_load`/`i32_store` with constant offset folding, `i64`/`f32`, and `helpers` DAGs), while [`vc-lower-wasm`](../crates/vc-lower-wasm/src/component.rs) lowers validated modules to both core `.wasm` (`lower_module`) and Canonical-ABI **Component Model `.component.wasm`** binaries (`lower_component` + `cabi_realloc` for `list<T>` / `string`).
