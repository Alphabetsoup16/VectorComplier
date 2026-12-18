# Roadmap (`v5.0.0`)

VectorCompiler's mission is **true in-latent compilation**: letting models hypothesize, execute, debug, and link verified WebAssembly binaries inside continuous residual space with **0 code tokens emitted** unless a human explicitly requests decompilation.

```mermaid
flowchart LR
  P1["Phase 1: v2.4.0 (Done)<br/>Binary Latent Transport"] --> P2["Phase 2: v2.5.0 (Done)<br/>Multi-Turn In-Latent Loop"]
  P2 --> P3["Phase 3: v3.0.0 (Done)<br/>Multi-Function IR & Unified Stack"]
  P3 --> P4["Phase 4: v4.0.0 (Done)<br/>Direct Cross-Attn + Slices + WIT"]
  P4 --> P5["Phase 5: v5.0.0 (Done)<br/>Turn-2 Feedback + Component Binaries + Release Assets"]
```

---

## Phase 1 (`v2.4.0`) — Binary Tensor Transport & Modular Architecture ✅

**Goal:** Eliminate JSON float-array serialization bottlenecks and untangle `synth.rs` into clean subsystems so multi-turn LLM↔Manifold training and inference run at native speed.

- **Binary Tensor Channel (`manifold latent-server` / `latent_bin_v1`):** Length-prefixed binary stdio transport accepting raw little-endian `f16`/`f32` `hidden_states` and returning binary `z_prior`, `z_spec`, and `z_obs` (`f32`) feedback tensors (`0.01 ms` ping, `4.69x` smaller wire payload, `100%` exact IR agreement vs JSON — [`latent_transport_v1_results.json`](../benchmarks/results/latent_transport_v1_results.json)).
- **Compact JSON Interop (`hidden_states_f16_b64` + `hidden_states_shape`):** `3.51x` wire compression over MCP JSON-RPC, wrapped in `LatentSession` & `encode_f16_b64` in [`sdk/python`](../sdk/python/README.md).
- **Modular Synthesis Engine:** Split monolithic `ops/synth.rs` (4,232 LOC) into [`crates/vc-manifold/src/ops/synth/`](../crates/vc-manifold/src/ops/synth/mod.rs) (`mod.rs`, `latent.rs`, `typed.rs`, `i32_legacy.rs`) and pruned superseded `mlx/` scripts and `AGENT_INTERFACE.md`.

---

## Phase 2 (`v2.5.0`) — True Multi-Turn In-Latent LLM Refinement ✅

**Goal:** Keep the transformer in continuous latent space *across debugging turns* (feeding Wasmtime execution observations back as soft latent tokens) and establish counterfactual operand-order contrast.

1. **In-Latent Multi-Turn Feedback Loop (`LatentFeedbackProjector`, `models/latent_feedback_proj_v1.safetensors`):**
   - Implemented pure-Rust [`LatentFeedbackProjector`](../crates/vc-bridge/src/latent_adapter.rs) (`latent_feedback_proj_v1`, `< 1e-3` MLX-CPU/Rust parity in `latent_feedback_projector_matches_mlx_parity`) mapping `[z_obs, z_spec, z_spec - z_obs, pass_rate]` into **`4 × 896` soft residual tokens** injected immediately after prompt tokens `0..L` in `H_8` before Qwen layers `8..11` LoRA (`H_12^(2)`).
   - Trained in [`mlx/train_in_latent_feedback.py`](../mlx/train_in_latent_feedback.py) on `1,600` real Turn-1 Wasm rollouts (`1,297` failures + `303` pass anchors): on `PromptLatentBench_v1` (`40` tasks, `0` code tokens — [`in_latent_multiturn_v1_results.json`](../benchmarks/results/in_latent_multiturn_v1_results.json)), **Turn-2 Pure-Neural In-Latent** reaches **`23 / 40` (`57.5%`, `+3` fixed / `0` regressions, `75.6 ms` median)** with `+2` probes and **`22 / 40` (`55.0%`)** with `+4` probes vs Turn-1 `20 / 40` and Raw Qwen2.5 2-turn Python retry (**`20 / 40`**, `64.1` tokens, `154.0 ms`), while **Turn-2 Closed-Loop** reaches **`30 / 40` (`75.0%`)** at `+2` probes and **`37 / 40` (`92.5%`, `224.9 ms`)** at `+4` probes.
2. **Accelerated Channel Training & Minimal-Pair Order Contrast ([`latent_channel_v250_ablation.json`](../benchmarks/results/latent_channel_v250_ablation.json)):**
   - Added `113` counterfactual minimal pairs + directional contrast loss, precomputed `f16` frozen teachers, `mx.compile`, and disk sequence caching (`5m 07s` total sweep). `Ablation B` doubled `OrderSensitivity` from `6 / 20` (`30%`) to **`11 / 20` (`55%`)** (`9 / 10` disambig) with `17 / 40` thorough / `18 / 40` fast zero-shot, cleanly retaining the `20 / 40` `v2.3.0` checkpoint under the strict non-regression gate (`14+/20` Order without ZS trade-off transfers cleanly to Phase 3's `1.5B/3B` speaker scale-up).

---

## Phase 3 (`v3.0.0`) — Compositional Multi-Function Neural Wasm & Unified Stack ✅

**Goal:** Graduate from single leaf functions to compositional multi-function/imported Wasm programs, benchmark larger open-weight speakers under strict gates, and retire all `i32`-only legacy codepaths.

1. **Multi-Function Compositional IR (`models/typed_decoder_v3.safetensors`):**
   - Activated `TYPED_VOCAB_SIZE = 93` (`call_import_0..3` + `call_local_0..3` in `vc-ir` / `vc-bridge` / `mlx/train_compositional_v3.py`, `< 1e-3` MLX-CPU / Rust parity), solving **`14 / 20` (`70.0%`)** on `CompositionalBench_v1` (`call_local=8/10`, `call_import=6/10`, `611.53 ms` median) while preserving `74 / 80` (`82.5%` hidden) leaf accuracy via `typed_decoder_v2`.
2. **Stronger Open-Weight Speaker (`Qwen2.5-Coder-1.5B-Instruct-4bit`, `d_in = 1536`, layers `10..14`):**
   - Dynamically generalized `mlx/train_latent_channel.py` and `mlx/train_in_latent_feedback.py` across speaker dims/depths. `1.5B` Ablation B scored `15 / 40` ZS (`8 / 20` order, `8 / 10` disambig, `76.72 ms`) vs raw `1.5B` Python (`24 / 40`); the strict non-regression gate cleanly retained promoted `0.5B` checkpoints (`20 / 40` ZS, `23 / 40` pure-neural Turn-2) and recorded honest results in [`latent_channel_v300_15b_ablation.json`](../benchmarks/results/latent_channel_v300_15b_ablation.json).
3. **Full Typed Unification & Legacy Retirement:**
   - Migrated `vc-link` (`embed`, `resolver`, `mine`, `compose`) onto `TypedSpecEncoder` + `TypedLatentDecoder`, routed all plain `io`/`cases` calls through `op_synth_typed`, deleted `crates/vc-manifold/src/ops/synth/i32_legacy.rs`, retired `i32`-only checkpoints (`decoder_v6_caft`, `spec_encoder_caft_v2`, `llm_contextual_adapter_v1`), and released `v3.0.0`.

---

## Phase 4 (`v4.0.0`) — Breaking the Latent Bottleneck + Memory Slices & Component WIT ✅

**Goal:** Replace the `256`-d bottleneck on larger speakers with direct sequence cross-attention, expand linear-memory/Component-Model expressivity, and overhaul documentation & visuals.

1. **Direct Cross-Attention Decoder (`DirectLatentWasmDecoder`, `models/direct_latent_decoder_v1.safetensors`):**
   - Implemented pure-Rust [`DirectLatentWasmDecoder`](../crates/vc-bridge/src/direct_decoder.rs) (`6L · 8H · d=320 · d_ff=1024 · 97` tokens, `< 1e-3` MLX-CPU / Rust parity) cross-attending directly over variable-length `Qwen2.5-Coder-1.5B-Instruct-4bit` `H_14` sequences (`T × 1536`).
   - Stage 1 frozen `H_14` won the promotion gate without requiring LoRA (`val_tok=0.9206`, `val_sig=1.0000`), leaping from `v3.0.0`'s `15 / 40` ZS / `8 / 20` Order to **`29 / 40` (`72.5%`, `56.92 ms` median, `10 / 10` disambiguation, `fast`)** zero-shot (**beating raw `1.5B` Python text `24 / 40`**) and **`14 / 20` (`70.0%`)** `OrderSensitivity` (`thorough`) — [`direct_latent_decoder_v1_results.json`](../benchmarks/results/direct_latent_decoder_v1_results.json).
2. **Byte/`i64` Slices, Memory Readback & Component Model WIT (`TYPED_VOCAB_SIZE = 97`):**
   - Added `i32_load8_u_0`, `i32_store8_0`, `i64_load_0`, `i64_store_0`, fail-closed `expect_memory_hex` / `read_memory_len` readback, `encode_slice_memory`, Component Model `record`/`list<T>`/`string` WIT parsing + `manifold_link action=emit_wit`, achieving **`16 / 16` (`100.0%`)** on [`SliceBench_v1`](../benchmarks/slice_bench_v1/suite.json).
3. **Documentation & Visual Overhaul:**
   - Redesigned `docs/assets/*.svg` (`hero-banner`, `architecture-pipeline`, `benchmark-results`, `latent-vs-text`), rewrote `README.md`, and shipped `v4.0.0`.

---

## Phase 5 (`v5.0.0`) — Turn-2 Direct Feedback, Wasm Components & Lean Release Assets ✅

**Goal:** Calibrate `DirectLatentWasmDecoder v2` across compositional/slice tasks with pure-Rust Turn-2 cross-attention feedback, emit validated Component Model binaries (`cabi_realloc`), and slim git checkouts by hosting large checkpoints on GitHub Releases.

1. **`DirectLatentWasmDecoder v2` & Pure-Rust `1.5B` Turn-2 Feedback ([`direct_v2_and_feedback_v500_results.json`](../benchmarks/results/direct_v2_and_feedback_v500_results.json)):**
   - Calibrated decoding temperature (`0.7 -> 0.35`) and promoted `DirectLatentWasmDecoder v2` to **`33 / 40` (`82.5%` thorough)** / **`30 / 40` (`75.0%` fast)** zero-shot on `PromptLatentBench_v1`, **`14 / 20` (`70.0%`)** `OrderSensitivity` in *both* modes, `4 / 16` zero-shot `SliceBench_v1`, and `1 / 20` zero-shot `CompositionalBench_v1` (`100%` valid Wasm, `0` code tokens).
   - Trained `direct_feedback_proj_v1` (`LatentFeedbackProjector`, `d_out=1536, num_tokens=4`, `< 1e-3` parity in `crates/vc-bridge/tests/direct_feedback_proj.rs`) on `1,500` mined Turn-1 rollouts and wired `MANIFOLD_DIRECT_FEEDBACK` (`direct_latent_feedback`) into `op_synth_typed`: **Turn-2 Pure-Neural** reaches `31 / 40` (`0` search, `0` code tokens) and **Pure-Rust Closed-Loop Turn-2** reaches **`37 / 40` (`92.5%`)** at `+2` probes and **`39 / 40` (`97.5%`)** at `+4` probes.
2. **True WebAssembly Component Model Binaries (`crates/vc-lower-wasm/src/component.rs`):**
   - Implemented `lower_module_with_cabi_realloc` (`WasmPolicy`-compliant linear-memory bump cursor at `4092`) + `lower_component` (`ComponentBuilder`, `CanonicalOption::{Memory, Realloc, UTF8}`, fail-closed `wasmparser` `COMPONENT_MODEL` validation) exposed via `manifold_link action=emit_component` & `ManifoldClient.emit_component`.
3. **Lean Git Checkouts & SHA-256 Auto-Fetch (`schema_version: 2`, GitHub Release `models-v5.0.0`):**
   - Retired `4` superseded checkpoints (`qwen4_latent_adapter_v1`, `qwen25_latent_lora_v1`, `latent_resampler_v1`, `latent_feedback_proj_v1`), moved `direct_latent_decoder_v1` + `direct_feedback_proj_v1` to GitHub Release `models-v5.0.0` (`MANIFOLD_AUTO_DOWNLOAD=1`, `ensure_model_asset`, `./scripts/dev.py fetch-models`), shrank `models/` to `~12 MB` (`5` core files), and converted all transport tests to offline synthetic Safetensors fixtures.
