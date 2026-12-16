# Architecture

VectorCompiler splits **learning/search** from **verification/execution** around a single typed narrow waist (**Program IR v2**) and two clean, zero-FFI interchange contracts (`.safetensors` weights and the NDJSON `serve-oracle` protocol).

![Dual-Loop Architecture](assets/architecture-pipeline.svg)

---

## Workspace Crate Graph

```mermaid
flowchart BT
  CLI[vc-cli / vectorc]
  BR[vc-bridge]
  REF[vc-refine / egg]
  SMT[vc-smt / QF_BV]
  IR[vc-ir]
  LOW[vc-lower-wasm]
  VER[vc-verify]

  CLI --> BR
  CLI --> IR
  CLI --> LOW
  CLI --> REF
  CLI --> SMT
  CLI --> VER
  BR --> IR
  LOW --> IR
  REF --> IR
  REF --> LOW
  REF --> VER
  SMT --> IR
```

| Crate | Responsibility | Key Types / Entrypoints |
|---|---|---|
| **`vc-ir`** | Semantic contract: Program IR v2 AST, JSON parser, stack validator, `VCIR_*` diagnostics, discrete token codec & `StackMaskState` | `Module`, `validate_module`, `tokens::StackMaskState` |
| **`vc-lower-wasm`** | Deterministic, import-free lowering from validated `Module` to Wasm MVP bytes (`wasm-encoder`) | `lower_module` |
| **`vc-verify`** | Sandboxed Wasmtime runtime: static `WasmPolicy`, fuel metering, cooperative epoch wall-clock watchdog | `CompiledModule`, `InvokeSession`, `WasmPolicy`, `Limits` |
| **`vc-bridge`** | Latent decoder trait + zero-dependency `.safetensors` parser + KV-cached stack-masked Transformer (`#![forbid(unsafe_code)]`) | `LatentDecoder`, `SafeTensors`, `SafetensorsLatentDecoder` |
| **`vc-refine`** | `egg` equality saturation (`egraph`, `canonicalize_module`, `canonicalize_tokens`) + heuristic random IR mutation (`vectorc synthesize`) | `canonicalize_module`, `ProgramRefiner`, `RandomIrRefiner`, `Spec` |
| **`vc-smt`** | Zero-FFI `QF_BV` SMT-LIB2 lowering, Z3/Bitwuzla drivers, and exact `i32` differential fuzzer for equivalence & counterexamples | `check_equivalence`, `equivalence_query_smtlib`, `EquivReport`, `SolverBackend` |
| **`vc-cli`** | Unified `vectorc` binary: `decode-z`, `compile`, `optimize`, `equiv`, `eval`, `check`, `validate`, `fix`, `agent-repair`, `run`, `serve-oracle` | `oracle::run_serve_oracle`, `repair::run_agent_repair` |

---

## Architectural Invariants

1. **Validated IR before Wasm** — `lower_module` invokes `validate_module` on every path; invalid IR fails closed before any Wasm bytes are emitted.
2. **Valid by construction in neural decoding** — `SafetensorsLatentDecoder` enforces `vc_ir::tokens::StackMaskState` at every token step, guaranteeing `validate_module` passes for any finite latent vector $z \in \mathbb{R}^{256}$.
3. **Execution ignorance of IR** — `vc-verify` sees only raw Wasm bytes, `WasmPolicy`, and `Limits` (fuel + optional `max_wall_ms`).
4. **Exact MLX ↔ Rust parity** — Both [`mlx/model.py`](../mlx/model.py) and [`crates/vc-bridge/src/transformer.rs`](../crates/vc-bridge/src/transformer.rs) implement identical LayerNorm ($\epsilon = 10^{-5}$), tanh-approximation GELU, positional indexing, and `StackMaskState` rules.
5. **Single behavioral oracle** — `check`, `eval`, `agent-repair`, and `serve-oracle` all share [`crates/vc-cli/src/oracle.rs`](../crates/vc-cli/src/oracle.rs).

---

## Pure-Rust `.safetensors` Transformer (`vc-bridge`)

[`crates/vc-bridge/src/safetensors.rs`](../crates/vc-bridge/src/safetensors.rs) parses Hugging Face `.safetensors` archives in ~200 lines of safe Rust (`serde_json` + little-endian `f32` decoding, capped at 64 MiB total file size and 4 MiB header, rejecting non-finite weights).

[`SafetensorsLatentDecoder`](../crates/vc-bridge/src/transformer.rs) reads `arch = "latent_program_transformer_v1"` metadata and executes an incremental KV-cached causal Transformer:

- **Position `0`:** `LayerNorm(Linear(z) + param_emb[num_params]) + pos_emb[0]`
- **Position `1`:** `tok_emb[BOS] + pos_emb[1]` → predicts body token `0`
- **Position `t + 1`:** `tok_emb[tok_{t-1}] + pos_emb[t + 1]` → masks logits with `StackMaskState`, picks `argmax`, stops at `return`

---

## Persistent Oracle Daemon (`vectorc serve-oracle`)

To avoid subprocess spawn overhead during dataset generation and CEM latent search, `vectorc serve-oracle` runs a persistent line-buffered NDJSON loop over `stdin`/`stdout`:

| Request `op` | Payload | Response |
|---|---|---|
| `vocab` | `{"op":"vocab"}` | `vocab_size`, `tokens`, `embedding_dim` |
| `eval_tokens_batch` | `{"op":"eval_tokens_batch","items":[{"num_params":2,"tokens":[...],"cases":[...],"fuel":50000}]}` | Per-item `{ok, validate_ok, compile_ok, cases_passed, cases_total, execute_rate, outputs, error}` |
| `eval_ir` | `{"op":"eval_ir","module":{...},"inputs":[[40,2]]}` | Same summary + raw `i32` outputs |
| `canonicalize_tokens_batch` | `{"op":"canonicalize_tokens_batch","items":[{"num_params":2,"tokens":[...]}]}` | Rust `egg` canonicalized `{tokens, orig_len, opt_len, changed}` |
| `check_equiv` | `{"op":"check_equiv","num_params":2,"cand_tokens":[...],"spec_module":{...},"solver":"auto"}` | `{equivalent, proven_formal, solver, counterexample}` |

In local benchmarks, `serve-oracle` processes **~5,000 full Wasm compiles and 75,000+ Wasm invocations per second** (78,348 candidates evaluated across 16 inputs in 16.6s).
