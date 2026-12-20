# Architecture

VectorCompiler splits **learning/search** from **verification/execution** around a single typed narrow waist (**Program IR v2**) and three zero-FFI interchange contracts: `.safetensors` weights, the NDJSON `serve-oracle` protocol, and the length-prefixed binary `latent-server` (`latent_bin_v1`) tensor channel.

![Dual-Loop Architecture](assets/architecture-pipeline.svg)

---

## Workspace Crate Graph

```mermaid
flowchart BT
  CLI[vc-cli / vectorc]
  MCP[vc-manifold / manifold CLI+MCP]
  LNK[vc-link]
  BR[vc-bridge]
  REF[vc-refine / egg]
  SMT[vc-smt / QF_BV + QF_UFBV]
  IR[vc-ir]
  LOW[vc-lower-wasm]
  VER[vc-verify / HostRegistry]

  CLI --> LNK
  CLI --> MCP
  CLI --> BR
  CLI --> IR
  CLI --> LOW
  CLI --> REF
  CLI --> SMT
  CLI --> VER
  MCP --> LNK
  MCP --> BR
  MCP --> IR
  MCP --> LOW
  MCP --> REF
  MCP --> SMT
  MCP --> VER
  LNK --> BR
  LNK --> IR
  LNK --> LOW
  LNK --> REF
  LNK --> VER
  BR --> IR
  LOW --> IR
  REF --> IR
  REF --> LOW
  REF --> VER
  SMT --> IR
```

| Crate | Responsibility | Key Types / Entrypoints |
|---|---|---|
| **`vc-ir`** | Semantic contract: Program IR v2 AST (`helpers` multi-function DAGs & `call_local`, `imports`, `loop`/`br`/`br_if`, `i64`/`f32`, `i32_load`/`i32_store`), validator, lazy decompiler (`expr`/`rust`/`python`/`c`), `StackMaskState`, `DynamicStackMaskState` & `TypedStackMaskState` | `Module`, `ImportDecl`, `Instr::CallLocal`, `validate_module`, `decompile_module`, `DynamicStackMaskState`, `TypedStackMaskState` |
| **`vc-lower-wasm`** | Deterministic compiler, Component Model builder (`lower_component` + `cabi_realloc`), & `.wasm` binary lifter (`wasm-encoder` + `wasmparser`) supporting multi-function call DAGs, imports, loops, `i64`/`f32`, & linear memory | `lower_module`, `lower_component`, `lift_wasm_function` |
| **`vc-verify`** | Sandboxed Wasmtime runtime: `WasmPolicy` allowlists, memory readback, **`CompiledComponent` live Component Model ABI**, `HostRegistry`, fuel & watchdog | `CompiledModule`, `CompiledComponent`, `ComponentArg`, `invoke_scalar_with_memory_readback` |
| **`vc-bridge`** | Latent trait, `.safetensors` parser, `DirectLatentWasmDecoder`, `TypedSpecEncoder`, `TypedLatentDecoder`, `LatentFeedbackProjector` | `DirectLatentWasmDecoder`, `TypedSpecEncoder`, `TypedLatentDecoder`, `LatentFeedbackProjector` |
| **`vc-refine`** | `egg` equality saturation (`egraph`, Hacker's Delight identities, `i64` & `f32` rules, `CallLocal` inlining, opaque `call_import` nodes) + `superopt_25` & `.wasm` corpus superopt | `canonicalize_module`, `ProgramRefiner`, `RandomIrRefiner`, `Spec` |
| **`vc-smt`** | Zero-FFI `QF_BV` (32/64-bit) & `QF_UFBV` SMT-LIB2 lowering, Z3/Bitwuzla drivers, exact `eval_trace` interpreter (`TraceStep`, helper inlining), & host-confirmed fuzzer | `check_equivalence_with_host`, `CompiledI32Ir::eval_trace`, `TraceStep` |
| **`vc-link`** | Latent Dynamic Linking: `.wasm`/Component Model `.wit` (`record`/`list`/`string`) indexing, `emit_wit_for_module`, subroutine mining, & verified DAGs | `LatentSymbolTable`, `emit_wit_for_module`, `parse_wit_str`, `synthesize_linked` |
| **`vc-manifold`** | Single-source-of-truth **`manifold` CLI, MCP stdio server, `mask-server`, & binary `latent-server` (`latent_bin_v1`)** backed by unified typed [`ops/synth/`](../crates/vc-manifold/src/ops/synth/mod.rs) (`mod`, `latent`, `typed`) across 7 strict synced tools | `ManifoldEngine`, `tool_catalog`, `McpServer`, `run_mask_server_stdio`, `run_latent_server_stdio` |
| **`vc-cli`** | Unified `vectorc` binary: `synth`, `link`, `decompile`, `serve-mcp`, `decode-z`, `compile`, `optimize`, `equiv`, `eval`, `check`, `run`, `serve-oracle` | `synth::run_synth`, `link::run_link`, `oracle::run_serve_oracle` |

---

## Architectural Invariants

1. **Validated IR before Wasm** — `lower_module` invokes `validate_module` on every path; invalid IR fails closed before any Wasm bytes are emitted.
2. **All 9 workspace crates `#![forbid(unsafe_code)]`** — zero `unsafe` blocks anywhere in IR, lowering, Wasmtime sandboxing, `.safetensors` inference, e-graphs, or MCP dispatch.
3. **Valid by construction in neural decoding** — `SafetensorsLatentDecoder` enforces `vc_ir::tokens::StackMaskState` at every token step, guaranteeing `validate_module` passes for any finite latent vector $z \in \mathbb{R}^{256}$.
4. **Execution ignorance & pooled runtime** — `vc-verify` shares a process-wide `wasmtime::Engine` (`OnceLock`) with a 0%-idle singleton epoch ticker thread (`Condvar`), enforcing `WasmPolicy` and `Limits` (fuel + optional `max_wall_ms`).
5. **Exact MLX ↔ Rust parity** — Both [`mlx/model.py`](../mlx/model.py) and [`crates/vc-bridge/src/transformer.rs`](../crates/vc-bridge/src/transformer.rs) implement identical LayerNorm ($\epsilon = 10^{-5}$), tanh-approximation GELU, positional indexing, and `StackMaskState` rules.
6. **Single cached engine (`manifold`)** — `ManifoldEngine` caches loaded `.safetensors` models, built-in `LatentSymbolTable` packs, and `egg` rewrite rules in `OnceLock` (`0.24 ms` median MCP `run`, `20.91 ms` cached `synth`, `38,977.5` `mask-server` queries/sec).

---

## Drop-In Executable Head Architecture

Beyond the standalone Rust compiler, the Python SDK (`sdk/python/vectorcompiler/`) packages a standardized 4-component executable head (`schemas/executable_head_spec_v1.schema.json`, [`docs/EXECUTABLE_HEAD_SPEC.md`](EXECUTABLE_HEAD_SPEC.md)) occupying **`0.30%–0.38%`** of backbone parameters (`Qwen3-4B`: `15.34M` / `30.7 MB`; `Llama-3.1-8B`: `24.13M` / `50.05 MB`; `Qwen3-14B`: `53.20M` / `114.44 MB`):
- **`SinglePassLatentGate` (`vc_single_pass_gate_v1`):** `0.0918 ms` learned decision gate over `H_split` (`latent_bin_v1` supporting `f16`/`bf16`/`f32`, `T <= 256`).
- **Native Wasm Head (`qwen25_native_wasm_head_v1`) + optional `direct_latent_decoder_v1` drafter:** grammar-masked `120`-tok (or arena-gated `127`-tok) Macro-IR emitting `100%` valid Wasm, `.component.wasm`, SIMD `v128`, Metal, and WGSL (`0` code tokens).
- **`BackboneVocabResultProjector` (`vc_vocab_result_projector_v1`, `5.04 MB` F32) & `AlignedResultProjector` (`vc_aligned_result_projector_v2`, `15.42 MB` F32):** enable `stream_interleaved_readout()` to inject exact Wasmtime outputs straight into frozen upper layers (**`20/20`** multi-type vs. `3/20` base, **`4/4`** prose-wrapped, **`4/4`** dual-step, **`10/10`** counterfactuals, **`6/6`** `0.0`-diff bypass).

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
| `eval_trace` | `{"op":"eval_trace","module":{...},"inputs":[[40,2]]}` | Intermediate `TraceStep` stack states (`pc`, `op`, `stack_top`, `stack_depth`) for ExeDec |
| `canonicalize_tokens_batch` | `{"op":"canonicalize_tokens_batch","items":[{"num_params":2,"tokens":[...]}]}` | Rust `egg` canonicalized `{tokens, orig_len, opt_len, changed}` |
| `check_equiv` | `{"op":"check_equiv","num_params":2,"cand_tokens":[...],"spec_module":{...},"solver":"auto"}` | `{equivalent, proven_formal, solver, counterexample}` |

In local benchmarks, `serve-oracle` processes **~5,000 full Wasm compiles and 75,000+ Wasm invocations per second** (78,348 candidates evaluated across 16 inputs in 16.6s).
