# Architecture

An execution head can select typed instructions without writing source code. The compiler validates those instructions and lowers them to WebAssembly. A caller can also supply an Arena program and a contract. Report the program’s origin, the properties checked on the IR and the behavior observed in Wasm separately.

## Reuse first

Start with the [crate map](../crates/README.md) and a failing example. Extend an existing implementation when it fits. Otherwise evaluate a maintained library against that example before writing a replacement. Keep adapters small and preserve the existing interface.

| Decision | Owner |
| --- | --- |
| Which operation, operands, order or control flow does the request imply? | The execution head learns these choices. |
| Is the program representable, well typed and valid? | The codec and compiler enforce the grammar, types and lowering rules. |
| Which implementation may run, with what permissions and limits? | The linker resolves approved dependencies. The application and runtime enforce access, resource limits and side effects. |
| Did the program work? | Independent checks measure behavior. Keep test cases, proof assumptions and reference answers separate from model input. |

First replay a known correct program through the codec, compiler and runtime. Fix failures there in code. If the replay succeeds but the head chooses incorrectly, isolate the decision on fresh development examples before changing training. A correct prediction rejected by a confidence gate calls for a separate calibration check.

For a substantial addition, compare correctness, safety, license, maintenance and measured build or runtime cost. Keep custom code when an upstream option misses a documented requirement. When replacing a path, test both on the same fixtures, retain regression cases and remove the superseded implementation after parity. Revisit duplicate paths during periodic PR reviews.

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
  LNK --> SMT
  LNK --> VER
  BR --> IR
  LOW --> IR
  REF --> IR
  REF --> LOW
  REF --> SMT
  REF --> VER
  SMT --> IR
```

See the [crate map](../crates/README.md) for ownership, entry points and tests. The [optional PyO3 extension](../crates/vc-py/README.md) builds in its own workspace for the Python SDK.

---

## Architectural Invariants

1. **Validated IR before Wasm** — `lower_module` calls `validate_module` before emitting bytes.
2. **Unsafe Rust at the process boundary** — the IR, lowering and verification libraries forbid unsafe Rust. `vectorc` uses platform calls for Unix subprocess isolation. See [the isolation implementation](../crates/vc-cli/src/isolate.rs).
3. **Grammar-constrained decoding** — `SafetensorsLatentDecoder` uses `StackMaskState` at each token step and validates the decoded IR.
4. **Pooled execution** — `vc-verify` shares a process-wide Wasmtime engine and uses an epoch ticker for optional wall-time limits. The runtime applies `WasmPolicy` and fuel limits.
5. **Shared MLX and Rust decoder conventions** — Both [`mlx/model.py`](../mlx/model.py) and [`crates/vc-bridge/src/transformer.rs`](../crates/vc-bridge/src/transformer.rs) implement identical LayerNorm ($\epsilon = 10^{-5}$), tanh-approximation GELU, positional indexing, and `StackMaskState` rules.
6. **Single cached engine (`manifold`)** — `ManifoldEngine` caches loaded `.safetensors` models, built-in `LatentSymbolTable` packs, and `egg` rewrite rules in `OnceLock` (`0.24 ms` median MCP `run`, `20.91 ms` cached `synth`, `38,977.5` `mask-server` queries/sec).

---

## Declarative Arena Contracts & Z3 Contract-CEGAR (`v6.18.0`)

The zero-ML module [`sdk/python/vectorcompiler/arena_contracts.py`](../sdk/python/vectorcompiler/arena_contracts.py) pairs `ArenaMicroIRSpec` with declarative postconditions (`ArenaContract`) and bounded Z3 `BitVec(32)` verification (`verify_arena_contract_z3`):

- **Probe-first rejection screening:** direct bounded queries keep `use_probe_screen=False` by default for exact length-bounded semantics; synthesis loops opt in (`use_probe_screen=True`) to run deterministic concrete probes once as a cheap pre-filter before symbolic solving. A `sat` hit returns immediately with `method="concrete_probe_screen"` and `fallback_reason=None`. Clean screens continue through all Z3 symbolic checks unchanged and are reused without re-running on symbolic fallback (`f32_or_concrete_only`, `z3_not_installed`, `sym_eval_unsupported`, `unroll_incomplete`, `clause_unencodable`, `z3_witness_unconfirmed`, `z3_timeout`, `z3_unknown`).
- **Element-type and signature guards:** `validate_contract_for_output_mode` checks output mode, input arity, and element type (`CLAUSE_ELEM_TYPES`).
- **Honest proof scopes and receipts:** `execute_and_attest_arena` records `formal_proven`, `property_and_example_checked`, `inferred_contract_proven`, or `example_checked` along with explicit receipt fields (`smtMaxLen`, `smtMethod`, `smtFallbackReason`, `checkedRepresentation`, and `contractPreconditions`). See [`examples/contract_cegar_demo.py`](../examples/contract_cegar_demo.py) for a runnable end-to-end example.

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
