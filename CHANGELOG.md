# Changelog

All notable changes to VectorCompiler (`manifold` + `vectorc` + `vectorcompiler` Python SDK) are documented in this file.

## [6.0.0 - v30 Complete] - 2026-12-19

### Roadmap Eras 1–4 Complete (`v17–v30`)
- **Era 1 (`v17–v20`):** `ArtRL` + `FLEx` + `think=8` `Qwen3-14B` (`140/256` greedy, `40/40` spec parity), `ReST-EM` `v18` (`162/256` `FLEx-Bo8`, `163/256` Turn-2, **`25/40` sealed `ExternalTransfer_40`**), and cross-backbone `Meta-Llama-3.1-8B-Instruct` `v19` (`127/256` greedy, `154/256` `FLEx-Bo8`, `19/40` `Ext_40` greedy).
- **Era 2 (`v21–v24`, `Macro-IR v3`):** Arena bump heap (`ArenaBench_v1 12/12`, `4/4` Z3 `QF_ABV`), wavefront-parallel multi-function planner (`ModuleBench_v1 12/12`, `173` instrs), WASI Component Model apps (`WasiAppsBench_v1 8/8`, `25/25` Canonical-ABI, 4-lang bindings), and formal Z3/DSSE certificates (`CertBench_v1 10/10`, `13` proven contracts, `3/3` tamper checks).
- **Era 3 (`v25–v27`):** `latent_bin_v1` `bf16`/`f16`/`f32` `T<=256` + `vLLM`/`SGLang`/`MLX` taps (`EngineTapBench_v1`, `1.38x` KV speedup, `0.999995` cos), async 4-bit→`bf16` `REINFORCE-K` flywheel (`v26`: `rl_val 16/150`, `sft_val_nll 0.1621`, `159/256` `FLEx-Bo8`, `160/256` T2, `Algo 70/160`), and aliasing-guarded Wasm SIMD `v128` + live Apple Metal / WGSL (`SimdGpuBench_v1`, `4.01x` fuel speedup, `8/8` Metal at `64K`).
- **Era 4 (`v28–v30`):** Single-pass `H_32` decision gate (`InterleavedBench_v1 60/60`, `20/20` vs `6/20` regex-adversarial, `0.0918 ms`, `12/12` reranker, `8/8` E2E), end-to-end aligned `AlignedResultProjector` + dual-KV streaming readout (`InterleavedReadout_v29`: **`20/20` exact verbatim** vs `0/20` baseline, **`10/10` counterfactual**, **`6/6` `0.0`-diff bypass**, `ep=5 mean_ce=0.0010`), and standardized `v30` drop-in modality spec (`schemas/executable_head_spec_v1.schema.json`, `executable_head.py`, `inspect-head` / `benchmark-card` CLI, `docs/EXECUTABLE_HEAD_SPEC.md`, `docs/BENCHMARK_CARD_V30.md`: **`53.20M` params / `0.360%` of `Qwen3-14B`**, **`24.13M` / `0.301%` of `Llama-3.1-8B`**).

## [6.0.0] - 2026-12-18

### Added & Verified
- **Local-LLM-First Live Latent Runtime & OpenAI-Compatible HTTP Server ([`docs/LOCAL_LLM_RUNTIME.md`](docs/LOCAL_LLM_RUNTIME.md)):**
  - Implemented `LocalLatentRuntime`, `MlxQwenResidualBackend`, `ResidualExtractor` (`sdk/python/vectorcompiler/mlx_runtime.py`), and zero-dependency `ThreadingHTTPServer` (`sdk/python/vectorcompiler/server.py`, `GET /health`, `GET /v1/models`, `POST /v1/latent/compile`, `POST /v1/chat/completions`, `usage.completion_tokens = 0`).
  - Live-tested end-to-end against 4-bit `Qwen2.5-Coder-1.5B-Instruct` on Apple Silicon Metal (`MlxQwenResidualBackend` -> `latent_bin_v1` -> `DirectLatentWasmDecoder` -> live Wasmtime `CompiledComponent`, `code_tokens_emitted: 0`), plus 18/18 offline SDK/HTTP/property tests (`pytest`, `mypy`, `ruff`).
- **Live WebAssembly Component Model Execution (`crates/vc-verify/src/component.rs`):**
  - Enabled `wasmtime` `component-model` feature in `Cargo.toml` and implemented `#![forbid(unsafe_code)]` `CompiledComponent` & `ComponentArg` (`S32`/`S64`/`F32`/`F64`/`ListU8`/`ListS32`/`ListS64`/`ListF32`/`String`) with fuel & epoch watchdogs.
  - Added optional `verify_component` (`component_verified`) to `manifold_link action=emit_component` (`crates/vc-manifold`) and `ManifoldClient.emit_component`, and proved live Canonical-ABI execution (`cabi_realloc` + memory lifting) across scalar, `list<u8>`, `list<s64>`, and `string` components in `crates/vc-lower-wasm/src/component.rs` and `crates/vc-manifold/tests/slice_and_wit.rs`.
- **Zero-Shot Arbitrary Prompt-Literal Grounding (`crates/vc-manifold/src/ops/synth/latent.rs`):**
  - Added `ground_prompt_literal_candidates` substituting unambiguous non-vocabulary integer prompt literals (`42`, etc.) into top direct decoded candidates alongside standard scoring.
- **`DirectLatentWasmDecoder v3` (Scaled 2,292+ New Slice & Compositional Rows) + True In-LLM `1.5B` Turn-2 Feedback ([`direct_v3_and_in_llm_feedback_v600_results.json`](benchmarks/results/direct_v3_and_in_llm_feedback_v600_results.json)):**
  - Generated `1,509` leak-free slice rows + `783` leak-free compositional rows (`11,899` total `H_10/H_14` sequences) and warm-started Stage A with a `0.70 * KL` anchor on scalar categories (`val_tok=0.9292`, `val_sig=1.0000`, `stage_a_promoted=true`):
    - Zero-shot `fast`: **`32 / 40` (`80.0%`, `50.39 ms` median, `+2` vs `v5.0.0`, `0` code tokens)**, `14 / 20` (`70.0%`) `OrderSensitivity`.
    - Zero-shot **`CompositionalBench_v1`**: **`1 / 20 -> 9 / 20` (`45.0%` — 9x jump!)**, `4 / 16` zero-shot `SliceBench_v1` (`16/16` valid Wasm).
  - Kept the promoted `DirectLatentWasmDecoder v3` **100% frozen** during Stage B (`0` Turn-1 regressions) and trained `direct_in_llm_feedback_proj_v1.safetensors` + `qwen25_15b_feedback_lora_v1.safetensors` (`layers 10..14`) injecting `4 × 1536` feedback tokens into `H_10` -> `H_14^(2)` (`in_llm_feedback_promoted=true`):
    - **Turn-2 Pure-Neural In-LLM (`0` search, `0` code tokens):** **`33 / 40` (`82.5%`)** on both `+2` and `+4` probes (`2.66 ms` in-LLM forward), beating **`Qwen2.5-Coder-1.5B` 2-Turn Python Retry (`24 / 40 = 60.0%`, `25.23` mean code tokens)** by **+22.5 pp**.
    - **Turn-2 Closed-Loop In-LLM:** **`37 / 40` (`92.5%`)** at `+2` probes and **`38 / 40` (`95.0%`)** at `+4` probes.
  - Updated `models/manifest.json` (`schema_version: 2`, `release_tag: "models-v6.0.0"`) hosting all 4 large checkpoints on GitHub Releases while keeping git checkout `models/` at `~12 MB`.

## [5.0.0] - 2026-12-18

### Added & Verified
- **DirectLatentWasmDecoder v2 + Calibrated Sampling (`temp = 0.35`, `mlx/train_direct_v2_and_feedback.py`):**
  - Calibrated default sampling temperature (`0.7 -> 0.35`) in `crates/vc-bridge/src/direct_decoder.rs` (`decode_candidates_with_temp`, `decode_candidates`) and trained `DirectLatentWasmDecoder v2` across leak-free `typed_corpus_v5`, order-contrastive pairs, compositional `call_local`/`call_import` rows, and lifted `#![no_std]` Rust `wasm32` slice kernels.
  - **Benchmarks ([`direct_v2_and_feedback_v500_results.json`](benchmarks/results/direct_v2_and_feedback_v500_results.json)):** **`33 / 40` (`82.5%`, `195.41 ms` median)** `thorough` and **`30 / 40` (`75.0%`, `53.86 ms` median)** `fast` zero-shot on `PromptLatentBench_v1` (`100%` valid Wasm, `10 / 10` disambiguation, `0` code tokens), **`14 / 20` (`70.0%`)** `OrderSensitivity` in *both* `fast` and `thorough` modes, `4 / 16` zero-shot on `SliceBench_v1`, and `1 / 20` zero-shot on `CompositionalBench_v1`.
- **Pure-Rust 1.5B Turn-2 Cross-Attention Feedback (`direct_feedback_proj_v1`, `crates/vc-manifold/src/ops/synth/typed.rs`):**
  - Added pure-Rust `direct_feedback_proj_v1.safetensors` (`LatentFeedbackProjector`, `z_dim=256, d_hid=512, d_out=1536, num_tokens=4`, `< 1e-3` MLX/Rust parity in `crates/vc-bridge/tests/direct_feedback_proj.rs`) + Turn-2 soft-token cross-attention feedback (`MANIFOLD_DIRECT_FEEDBACK` -> `direct_latent_feedback`) directly in `op_synth_typed`.
  - Mined `1,500` leak-free Turn-1 rollouts (`518` selected: `318` failures + `200` pass anchors): paired with `DirectLatentWasmDecoder v2`, pure-neural Turn-2 improves `30/40 -> 31/40` (`77.5%`, `0` search, `0` code tokens) and **Pure-Rust Closed-Loop Turn-2 reaches `37 / 40` (`92.5%`) with +2 probes and `39 / 40` (`97.5%`) with +4 probes**.
- **True WebAssembly Component Model Binaries (`crates/vc-lower-wasm/src/component.rs`, `manifold_link action=emit_component`):**
  - Implemented `lower_module_with_cabi_realloc` (monotonic bump allocator using linear memory cursor at `4092` initialized `>= 4096`, preserving `WasmPolicy` global-free sandboxing) and `lower_component` (`wasm_encoder::ComponentBuilder` + `CanonicalOption::{Memory, Realloc, UTF8}` + fail-closed `wasmparser` `COMPONENT_MODEL` validation).
  - Exposed `manifold_link action="emit_component"` (`output_component`) across CLI, MCP (`crates/vc-manifold`), and Python SDK (`ManifoldClient.emit_component`), verified on scalar, `list<u8>`, `list<s64>`, and `string` interfaces in `crates/vc-manifold/tests/slice_and_wit.rs` and `sdk/python/tests/test_sdk.py`.
- **Auto-Fetched GitHub Release Model Assets & Lean Git Checkout (`schema_version: 2`):**
  - Upgraded `models/manifest.json` (`schema_version: 2`) to distinguish core `local` checkpoints (`5` files, `~12 MB` total in git: `typed_decoder_v2`, `typed_decoder_v3`, `typed_spec_encoder_v1`, `nl_latent_bridge_v1`, `intact_jump_v1`) from release-hosted `direct_latent_decoder_v1` & `direct_feedback_proj_v1` assets on GitHub Release `models-v5.0.0`, fetched on demand with SHA-256 verification via `MANIFOLD_AUTO_DOWNLOAD=1`, `ensure_model_asset(...)`, and `./scripts/dev.py fetch-models`.
  - Retired the 4 superseded checkpoints (`qwen4_latent_adapter_v1`, `qwen25_latent_lora_v1`, `latent_resampler_v1`, `latent_feedback_proj_v1`) + their fixtures/parity tests, and converted all Rust/Python transport tests to synthetic offline fixtures (`0` dependency on external checkpoints in offline CI).

## [4.0.0] - 2026-12-18

### Added & Changed
- **Direct Cross-Attention Latent Wasm Decoder (`direct_latent_decoder_v1`, `crates/vc-bridge/src/direct_decoder.rs`, `mlx/train_direct_decoder.py`):**
  - Eliminated the `256`-d single-vector compression bottleneck by cross-attending directly over variable-length `Qwen2.5-Coder-1.5B-Instruct-4bit` layer-`14` residual streams (`T × 1536`) in a `6L · 8H · d=320 · d_ff=1024 · vocab=97` pure-Rust Transformer (`models/direct_latent_decoder_v1.safetensors`, `18 MB` hybrid-F16, registered in [`models/manifest.json`](models/manifest.json) — `10` active checkpoints, `42.40 MB` total) with `< 1e-3` MLX-CPU / Rust parity verified in `crates/vc-bridge/tests/direct_latent_decoder.rs`.
  - Automatically co-hosted in `crates/vc-manifold` (`ops/{mod.rs,synth/latent.rs,synth/typed.rs}`) alongside `0.5B` `LatentResampler` routing by `d_in` dimension or explicit `adapter_weights`.
  - **Benchmarks ([`direct_latent_decoder_v1_results.json`](benchmarks/results/direct_latent_decoder_v1_results.json)):** Unmodified frozen `1.5B` `H_14` Stage 1 won the strict non-regression & promotion gate (`val_tok=0.9206`, `val_sig=1.0000`, NO LoRA needed at inference), leaping to **`29 / 40` (`72.5%`, `56.92 ms` median, `10/10` disambiguation, `0` code tokens)** zero-shot `fast` (**beating raw `1.5B` Python text `24 / 40`** and **`+35.0 pp`** over `v3.0.0`'s `15 / 40` `256`-d bottleneck) and **`14 / 20` (`70.0%`)** on `OrderSensitivity` (`thorough`, **`+30.0 pp`** vs `8 / 20`). Stage 2 LoRA co-training reached `29/40` fast / `28/40` thorough ZS with `12/20` order, leaving Stage 1 frozen as the clean winner.
- **Expanded Byte/`i64` Slices, Memory Readback Verification & Component Model WIT (`SliceBench_v1`, `TYPED_VOCAB_SIZE = 97`):**
  - Added `i32_load8_u_0`, `i32_store8_0`, `i64_load_0`, and `i64_store_0` across `vc-ir/src/typed_mask.rs`, `vc-bridge/src/typed_decoder.rs` (`85 | 93 | 97` vocab backward compatibility), and `mlx/train_typed_v2.py`.
  - Added `CompiledModule::has_memory` and `invoke_scalar_with_memory_readback` in `crates/vc-verify/src/lib.rs`, fail-closed `expect_memory_hex` and `read_memory_len` in `manifold_run` & `typed_cases` (`crates/vc-manifold`), and Python `encode_slice_memory` (`u8`/`i32`/`i64`/`f32`).
  - Upgraded `crates/vc-link/src/wit.rs` (`WitType`, `WitParam`, `WitRecordDecl`, `emit_wit_for_module`) with Component Model `record`, `list<T>`, and `string` support plus `manifold_link action=emit_wit` & `ManifoldClient.emit_wit`.
  - **Verification:** **`16 / 16` (`100.0%`)** on [`SliceBench_v1`](benchmarks/slice_bench_v1/suite.json) (`crates/vc-manifold/tests/slice_and_wit.rs`) and **`9 / 9`** Python SDK tests passing.
- **Documentation & Visual Overhaul:**
  - Redesigned `docs/assets/{hero-banner,architecture-pipeline,benchmark-results,latent-vs-text}.svg`, rewrote `README.md`, and synchronized `CHANGELOG.md` and `docs/*.md` for `v4.0.0`.

## [3.0.0] - 2026-12-18

### Added & Changed
- **Compositional Multi-Function IR Decoding (`TYPED_VOCAB_SIZE = 93`, `models/typed_decoder_v3.safetensors`):**
  - Activated `call_import_0..3` and `call_local_0..3` (`crates/vc-ir/src/typed_mask.rs`, `crates/vc-bridge/src/typed_decoder.rs`, `mlx/train_typed_v2.py`) plus concrete helper evaluation (`crates/vc-smt/src/eval.rs`) and `helpers`/`imports` synthesis in `vc-manifold` (`crates/vc-manifold/src/ops/synth/{typed.rs,latent.rs}` & `schema.rs`).
  - Trained `models/typed_decoder_v3.safetensors` (`mlx/train_compositional_v3.py`, warm-started from `v2` with KL/MSE logit preservation) and verified `< 1e-3` MLX-CPU / Rust parity (`typed_decoder_v3_matches_mlx_parity_and_lowers_compositional_wasm`).
  - **Benchmarks:** **`14 / 20` (`70.0%`)** hidden pass on **`CompositionalBench_v1`** (`call_local=8/10`, `call_import=6/10`, `comp_ops=11/20`, `611.53 ms` median — [`compositional_bench_v1_results.json`](benchmarks/results/compositional_bench_v1_results.json)), while routing leaf tasks to `typed_decoder_v2` preserves strict non-regression on **`TypedBench_v2`** (**`74 / 80` (`92.5%`, `82.5%` hidden)**).
- **Dynamic Speaker Scaling & `Qwen2.5-Coder-1.5B` Ablation ([`latent_channel_v300_15b_ablation.json`](benchmarks/results/latent_channel_v300_15b_ablation.json)):**
  - Dynamically generalized `mlx/train_latent_channel.py` and `mlx/train_in_latent_feedback.py` across model width/depth (`d_in = ext.d_model`, `mid_slice = [n_layers // 2 - 4, n_layers // 2]`, `--model-name`).
  - Evaluated `Qwen2.5-Coder-1.5B-Instruct-4bit` (`1536`-d, layers `10..14`): Ablation B reached `15 / 40` (`37.5%`) zero-shot Wasm (`8 / 20` order sensitivity, `+2` vs 0.5B's `6 / 20`, `8 / 10` disambig, `76.72 ms` median, `0` code tokens) vs raw `1.5B` Python codegen (`24 / 40`, `19 / 20` order). Under the strict non-regression gate (`cand_zs >= 20`), promoted `0.5B` checkpoints (`20 / 40` ZS, **`23 / 40` pure-neural Turn-2**, **`37 / 40` closed-loop**) were cleanly retained while shipping the full `1.5B` ablation data.
- **Full Typed Stack Unification (`vc-link` & `vc-manifold`):**
  - Migrated `crates/vc-link` (`embed.rs`, `resolver.rs`, `mine.rs`, `compose.rs`) onto `TypedSpecEncoder` (`models/typed_spec_encoder_v1.safetensors`) + `TypedLatentDecoder` (`models/typed_decoder_v2.safetensors`), adding exact canonical probe tie-breaking and greedy all-candidate residual pre-scoring.
  - Routed all plain `io`/`cases` synthesis requests in `crates/vc-manifold/src/ops/synth/mod.rs` through `op_synth_typed` and deleted legacy `crates/vc-manifold/src/ops/synth/i32_legacy.rs` along with legacy `decoder_cache` / `encoder_cache` fields in `ManifoldEngine`.

### Removed
- **Retired Legacy `i32`-Only Checkpoints (`models/` `11 -> 9` `.safetensors` checkpoints, `22.27 MB` total):**
  - Removed obsolete `i32`-only `models/decoder_v6_caft.safetensors`, `models/spec_encoder_caft_v2.safetensors`, and `models/llm_contextual_adapter_v1.safetensors` alongside legacy parity tests (`caft_v2_parity.rs`, `v080_checkpoints.rs`, `llm_contextual_adapter.rs`), regenerating [`models/manifest.json`](models/manifest.json) and updating [`crates/vc-bridge/examples/bench_decode_scale.rs`](crates/vc-bridge/examples/bench_decode_scale.rs).

## [2.5.0] - 2026-12-18

### Added & Verified
- **True Multi-Turn In-Latent LLM Refinement (`LatentFeedbackProjector`, `crates/vc-bridge/src/latent_adapter.rs`, `mlx/train_in_latent_feedback.py`):**
  - Added pure-Rust `LatentFeedbackProjector` (`FEEDBACK_PROJ_ARCH = "latent_feedback_proj_v1"`, `models/latent_feedback_proj_v1.safetensors`, registered in [`models/manifest.json`](models/manifest.json) — `11` checkpoints, `25.30 MB` total) mapping Turn-1 Wasm execution feedback `[z_obs, z_spec, z_spec - z_obs, pass_rate]` into **`4 × 896` soft residual tokens** appended directly after prompt tokens `0..L` in Qwen2.5 `H_8` (preserving prompt RoPE positions through layers `8..11` LoRA -> `H_12^(2)` -> `LatentResampler`). Verified `< 1e-3` MLX-CPU / Rust parity (`latent_feedback_projector_matches_mlx_parity`).
  - Trained exclusively on `1,600` mined leak-free `typed_corpus_v5` Turn-1 execution rollouts (`1,297` real failures + `303` Turn-1 passing anchors) and evaluated on `PromptLatentBench_v1` (`40` tasks, **`0` code tokens emitted** — [`in_latent_multiturn_v1_results.json`](benchmarks/results/in_latent_multiturn_v1_results.json)):
    - **Turn-1 Zero-Shot:** **`20 / 40` (`50.0%`)**.
    - **Turn-2 Pure-Neural In-Latent (`0` search, `+2` probes):** **`23 / 40` (`57.5%`)**, **`+3` fixed / `0` regressions**, **`75.6 ms` median**, beating unmodified Qwen2.5 2-turn Python retry (**`20 / 40` (`50.0%`)**, `64.08` mean code tokens, `154.03 ms` median).
    - **Turn-2 Pure-Neural In-Latent (`0` search, `+4` probes):** **`22 / 40` (`55.0%`)**, `+3` fixed / `1` regression, `75.49 ms` median (vs Qwen2.5 2-turn Python retry `20 / 40`, `64.12` tokens).
    - **Turn-2 Closed-Loop In-Latent (`H_12^(2)` + Wasm search):** **`30 / 40` (`75.0%`)** at `+2` probes (`412.83 ms` median) and **`37 / 40` (`92.5%`)** held-out & all-hidden at `+4` probes (`224.87 ms` median).
- **Accelerated Training & Minimal-Pair Order Contrast Ablation ([`latent_channel_v250_ablation.json`](benchmarks/results/latent_channel_v250_ablation.json)):**
  - Upgraded `mlx/train_latent_channel.py` and `mlx/eval_latent_feedback.py` with `f16` precomputed frozen teachers, `mx.compile`, sequence disk caching (`0.90 s` reload for `11,578` prompts), parallel binary `LatentSession` evaluation (`eval_latent_feedback.py` wall time `13.21 s` across `4` modes, matching `20/40` ZS, `29/40` +2 I/O, **`37/40 = 92.5%`** +4 I/O vs `17/40` I/O-only control — [`latent_feedback_v2_results.json`](benchmarks/results/latent_feedback_v2_results.json)), and `113` counterfactual minimal pairs with paired directional hinge + difference-vector alignment loss (`v2.5.0` training sweep completed in `5m 07s`).
  - `Ablation B` nearly doubled `OrderSensitivity` from `6 / 20` (`30.0%`) to **`11 / 20` (`55.0%`)** (`9 / 10` disambiguation) alongside `17 / 40` (`42.5%` thorough, `18 / 40` fast) zero-shot Wasm; under the strict non-regression gate (`>= 20/40` ZS), promoted `v2.3.0` `20 / 40` checkpoints were cleanly retained for zero-shot while `latent_feedback_proj_v1` adds Turn-2 pure-neural gains (`23 / 40`).

## [2.4.0] - 2026-12-18

### Added & Changed
- **Binary Latent Tensor Transport (`manifold latent-server` / `latent_bin_v1`, `crates/vc-manifold/src/latent_server.rs`, `sdk/python/vectorcompiler/latent.py`):**
  - Added persistent length-prefixed binary stdio transport (`manifold latent-server`) accepting raw little-endian `f16`/`f32` `[T, d_in]` hidden states and returning binary `f32` `z_prior`, `z_spec`, and `z_obs` feedback tensors without JSON float arrays.
  - Added compact `hidden_states_f16_b64` + `hidden_states_shape` (`3.51x` wire reduction) to `manifold_synth` schema (`crates/vc-manifold/src/schema.rs`) and `ManifoldClient.synth`, plus `LatentSession` and `encode_f16_b64` in the Python SDK (`14/14` SDK tests passing).
  - **Transport Benchmark ([`latent_transport_v1_results.json`](benchmarks/results/latent_transport_v1_results.json), `5` real Qwen2.5 `H_12` sequences × `6` repeats):** **`0.01 ms` (`10 µs`)** median binary `ping`; **`4.69x`** wire reduction (`177,044.8 B → 37,756.0 B`) with `0.13 ms` IPC overhead (`46.10 ms` client / `45.97 ms` server vs `49.54 ms` JSON); **`5/5` (`100%`)** exact IR agreement across all three transports.
- **Modular Synthesis Engine & `v3.0.0` Roadmap (`crates/vc-manifold/src/ops/synth/`, [`docs/ROADMAP.md`](docs/ROADMAP.md)):**
  - Refactored monolithic 4,232-line `ops/synth.rs` into focused submodules (`mod.rs`, `latent.rs`, `typed.rs`, `i32_legacy.rs`) exposing `op_synth_with_raw_hidden_states`, `LatentFeedbackTensors`, and `vc_bridge::f16_to_f32`.
  - Published the 3-phase [`docs/ROADMAP.md`](docs/ROADMAP.md) to `v3.0.0` and synchronized `docs/{VISION,ARCHITECTURE,MANIFOLD_MCP}.md` and `README.md`.

### Removed & Consolidated
- Deleted `Makefile` in favor of [`scripts/dev.py`](scripts/dev.py) (`check`, `bump`, `sync-bin`, `clean` — zero external deps) and added [`mlx/vc_mlx/experiment.py`](mlx/vc_mlx/experiment.py) (`precompute_typed_teacher`, `parallel_eval_tasks`, `write_clean_json`).
- Deleted 4 superseded `mlx/` benchmark scripts (`bench_dsp_kernels.py`, `bench_rustc_wasm.py`, `bench_intact_v1.py`, `bench_search_wss_lts_v1.py`) and obsolete `docs/AGENT_INTERFACE.md` (updated `crates/{vc-ir,vc-cli}/README.md` to reference `docs/MANIFOLD_MCP.md` and refreshed `scripts/README.md` & `docs/DEVELOPMENT.md`).

## [2.3.0] - 2026-12-18

### Changed & Improved
- **Zero-Shot Latent Resampler Rebalance & LoRA Co-Training ([`latent_channel_v1_results.json`](benchmarks/results/latent_channel_v1_results.json), `mlx/train_latent_channel.py`):**
  - Rebalanced the `LatentResampler v1` + Qwen2.5 layers `8..11` LoRA (`r=8`, `147,456` params) objective toward frozen-decoder token cross-entropy (`2.5 * l_tok`, `0.65 * l_nce_within`, `0.5 * l_mse`), added training-only FFN `Dropout(0.05)`, fixed pad-token masking, fixed raw-L2 vs shuffled-target grounding telemetry, and upsampled order-contrast pairs `4x` behind a strict non-regression promotion gate (after an intermediate output-`LayerNorm` `v2` test regressed to `6/40`).
  - **Ablation A (Frozen `H_12` + `LatentResampler v1`):** `0.7366` val tok acc, **`14 / 40` (`35.0%`)** zero-shot Wasm (`2x` `v2.1.0`'s `7/40`), **`7 / 20` (`35.0%`)** `OrderSensitivity` (`10 / 20` `fast`), **`9 / 10`** disambiguation, `51.7 ms` median.
  - **Promoted Ablation B (Co-Trained Qwen2.5 Layers `8..11` LoRA + `LatentResampler v1`):** **`0.7634`** val tok acc (`ret@1=0.4013`, `dL2=41.65%` vs scrambled control `0.5422` / `0.0093` / `14.12%`), **`20 / 40` (`50.0%`)** zero-shot Wasm (`40 / 40` valid Wasm, **`52.77 ms` median**, **`0` code tokens** — matching raw Qwen2.5-Coder-0.5B-Instruct-4bit greedy Python codegen `20 / 40` at `87.71 ms` & `41.27` mean code tokens), **`6 / 20` (`30.0%`)** `OrderSensitivity` (**`3x`** `v2.1.0`'s `2/20`), and **`8 / 10` (`80.0%`)** disambiguation. Verified `< 1e-3` Rust/MLX CPU parity (`latent_resampler_matches_mlx_parity_and_decodes_valid_wasm`) and `20 / 20` (`9.0 ms` median) non-regression on `RepairBench_v1`.
- **4.3x–9.8x Faster Closed-Loop Latent Execution Feedback (`crates/vc-manifold/src/ops/synth.rs`, [`latent_feedback_v2_results.json`](benchmarks/results/latent_feedback_v2_results.json)):**
  - Added unambiguous (`>= 3` cases) greedy fast-paths, separate `neural_passes` tracking so Tier-0 hits never prematurely halt neural SMC, feedback-first sample ordering (`blend_z`, `z_corr`, `z_jump`) when zero-shot misses, a `60%` `nl_budget_ms` cap, compact `smc_particles.clamp(8, 12)`, secondary `0.5x` WSS only when needed, and high-confidence zero-shot WSS skipping (`greedy_logp >= -0.25` with no prompt literals).
  - **`PromptLatentBench_v1` Held-Out Latency & Rescue (`0` code tokens):**
    - `0-shot hidden_states` (`0` cases): **`20 / 40` (`50.0%`)**, **`53.0 ms` median** (`40/40` valid Wasm).
    - `Closed-loop hidden_states + 2 cases`: **`29 / 40` (`72.5%`)** at **`215.77 ms` median** (**`4.27x` faster** than `v2.2.0`'s `920.87 ms`; **`+25.0 pp`** over `io_only_2cases_control` `19 / 40` = `47.5%`).
    - `Closed-loop hidden_states + 4 cases`: **`37 / 40` (`92.5%`, up from `35/40`)** at **`103.29 ms` median** (**`9.76x` faster** than `v2.2.0`'s `1007.87 ms`).

### Removed
- **Legacy Module, Script & Alias Cleanup:**
  - Deleted retired `crates/vc-bridge/src/{flow.rs,value.rs}`, removed dead `ValueExpertV1` / `LatentFlowV1` / `ValueExpertCaftV1` helpers in `mlx/vc_mlx/`, renamed internal `NanolizeFirewallReport` -> `ProbeFirewallReport` & `run_nanolize_firewall` -> `run_probe_firewall`, removed deprecated `freeze_firewall` schema/SDK alias (standardized on `verify_probes`), deleted 8 superseded `mlx/` scripts (`bench_agent_v5.py`, `bench_oss_crates.py`, `bench_adversarial_v1.py`, `bench_gates_v1.py`, `bench_horizon_v1.py`, `cegis.py`, `gen_dataset.py`, `train_v7_caft_joint.py`), and fixed stale documentation links.

## [2.2.0] - 2026-12-18

### Added & Verified
- **Closed-Loop Latent Execution Feedback (`crates/vc-manifold/src/ops/synth.rs`, `mlx/eval_latent_feedback.py`):**
  - When a zero-shot candidate decoded from `hidden_states` / `hidden_state` / `prompt` fails any constraint, `op_synth_typed` now executes the failing module in Wasmtime to encode its observed behavior `z_obs`, computes residual-extrapolated corrective latent `z_corr = z_spec + 0.5 * (z_spec - z_obs)`, invokes `intact_jump_v1` toward `z_spec`, forms 8-slot split parts (`[nlp.parts[..4], spec_parts[..4]]`), and logs `"latent_zero_shot"` vs `"latent_feedback"` telemetry while preserving `"nl_hybrid_fusion"` compatibility for prompt priors.
  - **`PromptLatentBench_v1` Held-Out Generalization ([`latent_feedback_v1_results.json`](benchmarks/results/latent_feedback_v1_results.json), `40` tasks, `0` code tokens):**
    - `0-shot hidden_states` (`0` cases): **`11 / 40` (`27.5%`)**, `55.7 ms` median (`40/40` valid Wasm).
    - `I/O-only control` (`2` cases, no latent prior): `18 / 40` (`45.0%`), `154.7 ms` median.
    - **`Closed-loop hidden_states + 2 cases`**: **`29 / 40` (`72.5%`)** held-out pass (**`+45.0 pp`** over 0-shot, **`+27.5 pp`** over 2-case I/O alone).
    - **`Closed-loop hidden_states + 4 cases`**: **`35 / 40` (`87.5%`)** held-out pass (`latent_feedback: 29`, `latent_zero_shot: 5`, `typed_repair: 1`).
- **Typed Library Linking (`crates/vc-manifold/src/ops/synth.rs`, `crates/vc-manifold/tests/sync_and_mcp.rs`):**
  - Added `link_builtin` / `link_table` (`vc_link::synthesize_linked`) support inside `op_synth_typed` and upgraded `verify_typed_wasm_cases` + SMT equivalence checks with least-privilege `HostRegistry` import verification (tested `std.math::gcd` in `manifold_synth_hidden_states_feedback_and_typed_link_builtin`).
- **Merged `typed_corpus_v5 + v9` Distillation Ablation ([`typed_v220_ablation.json`](benchmarks/results/typed_v220_ablation.json)):**
  - Generated `102,445` new typed programs (`typed_corpus_v9`) and trained 14-epoch warm-started SFT + 600-prompt RLVR (`148,558` deduplicated rows, `sft_val=0.7009`, `rlvr_verified=253/600`). Lifted `TypedBench_v1` `50/60 → 53/60` (`88.3%`, hidden `34/60 → 37/60`), while `TypedBench_v2` scored `73/80` (`91.2%`) / `63.7%` neural-only below the `74/80` / `71.25%` gate; retained `v1.6.0` checkpoints cleanly under the strict non-regression policy.

## [2.1.0] - 2026-12-18

### Added
- **Multi-Token `LatentResampler` & Co-Trained Qwen2.5 Mid-Layer LoRA (`crates/vc-bridge/src/latent_adapter.rs`, `crates/vc-manifold/src/ops/`, `mlx/train_latent_channel.py`):**
  - Implemented pure-Rust `LatentResampler` (`RESAMPLER_ARCH = "latent_resampler_v1"`, cross-attention + slot self-attention over `<= 64` residual tokens into `8` part slots + `z_whole` + 8-way signature logits) and wired multi-token `hidden_states` + `MANIFOLD_RESAMPLER` / `models/latent_resampler_v1.safetensors` end-to-end into `ManifoldEngine` (`op_synth_latent_zero_shot` & `op_synth_typed`).
  - Trained controlled ablations across `12,361` leak-free Qwen2.5-Coder-0.5B-Instruct-4bit sequences (`layers 8..11` LoRA `r=8, alpha=16`, `147,456` params, **co-trained end-to-end into `LatentResampler` -> frozen `TypedLatentDecoder`**):
    - **Ablation B (Co-Trained Qwen Layers `8..11` LoRA + `LatentResampler`) vs Ablation A (Frozen `H_12` + `LatentResampler`) vs Scrambled Control:**
      - Val token acc **`0.7332`** (`0.7345` ep 25) / cosine **`0.8422`** / retrieval@1 **`0.4040`** (vs frozen `H_12`: `0.7231` / `0.8312` / `0.3693`; scrambled control: `0.5343` / `0.6418` / `0.0093`).
      - **`PromptLatentBench_v1` Zero-Shot Wasm:** **`11 / 40` (`27.5%`, `+57%` over frozen `H_12` `7/40`)**, `40 / 40` (`100%`) valid Wasm, `8 / 10` (`80%`) disambiguation, `2 / 20` order sensitivity, **`0` code tokens emitted**, **`57.72 ms` median latency** — compared against unmodified Qwen2.5-Coder-0.5B-Instruct-4bit greedy Python codegen (`20/40 = 50.0%` solved, `37/40` valid Python, **`41.27` mean code tokens**, **`87.71 ms` median**, `9/10` disambiguation, `18/20` order sensitivity).
    - Promoted `models/latent_resampler_v1.safetensors` (`3.78 MB`) and `models/qwen25_latent_lora_v1.safetensors` (`0.28 MB`) into [`models/manifest.json`](models/manifest.json) (`10` active checkpoints, **`20.51 MB`** total), with `< 1e-3` MLX-CPU / Rust parity and lowered Wasm validation verified in `latent_resampler_matches_mlx_parity_and_decodes_valid_wasm`.

## [2.0.0] - 2026-12-18

### Changed & Unified
- **Unified Compiler Surface (`--effort fast|balanced|thorough`, `--verify-probes`, `hidden_states`):**
  - Added unified `effort` presets (`fast`, `balanced`, `thorough`) across `manifold_synth` MCP schema, `manifold synth` CLI, and `ManifoldClient.synth`, keeping low-level search knobs optional overrides.
  - Added primary `verify_probes` (`--verify-probes`) Behavioral Firewall parameter to `manifold_superopt` / `superopt` / `certify_wasm` (retaining `freeze_firewall` as a deprecated compatibility alias) and added multi-token `hidden_states` schema support ahead of `v2.1.0`.
  - Scrubbed research-paper jargon (`arXiv:...`, algorithm codenames) from MCP tool descriptions and schema help text.
- **Retired Unused Legacy Checkpoints (`models/` `10 -> 8` checkpoints, `19.03 MB -> 16.45 MB`):**
  - Removed unused `i32`-only `models/latent_flow_v1.safetensors` and `models/value_expert_v2.safetensors` plus legacy pre-CEM flow/value screening hooks in `vc-manifold` (`vc-bridge::flow` and `vc-bridge::value` library modules preserved), regenerating [`models/manifest.json`](models/manifest.json).
- **Documentation Reorganization:**
  - Refactored [`README.md`](README.md) around the 4-stage pipeline (`Encode → Synthesize → Certify → Link`), rewrote [`docs/VISION.md`](docs/VISION.md) around true in-latent compilation, cleaned [`docs/MANIFOLD_MCP.md`](docs/MANIFOLD_MCP.md), and consolidated all academic citations into [`docs/REFERENCES.md`](docs/REFERENCES.md).

## [1.9.0] - 2026-12-18

### Added
- **Typed OE-BU Synthesis, STUN Bitmask `Select`, Smooth 2-Edit Repair, & `92.5%` `TypedBench_v2` (`crates/vc-refine/src/typed_enum.rs`, `typed_repair.rs`, `crates/vc-manifold/src/ops/synth.rs`):**
  - Added budgeted MDL-ordered Observational-Equivalence Bottom-Up synthesis (`synthesize_typed_bottom_up`) with semantic AST cost, round-robin `diverse_top` bucket sampling, bounded `p0`/`p1` linear-memory load atoms, zero-allocation Depth-2/3 check-only expansion (`expand_check_only`), and **STUN bitmask-unified `Select` synthesis** (`try_select_stun`, prioritizing canonical `max`/`min` self-comparisons before general condition masks).
  - Upgraded `vc-refine::typed_repair` with smooth log-distance near-miss scoring, 2-value swaps before `Select`, wall-clock bounds (`MAX_REPAIR_WALL_MS = 45 ms` release / `200 ms` debug), and restored `>= half` 2-hop generalization guards; wired flexible `i32` constant optimization (`synthesize_with_flexible_constants`), a `120 ms` / `sc.0 >= 0.5` repair cap, and post-repair MDL simplification (`ref_mod.is_none() && memory_pages.is_none()`) in `op_synth_typed`.
  - **`TypedBench_v2` ([`typed_bench_v2_v190.json`](benchmarks/results/typed_bench_v2_v190.json), `80` tasks):** Full Neural+CEM jumps **`64/80` (`80.0%`) → `74/80` (`92.5%`)** and hidden pass **`56/80` (`70.0%`) → `66/80` (`82.5%`, `overfit: 8`, `neural_only: 71.25%`, `oe_bu: 9`, `repair: 4`, `const_opt: 3`, `rust_kernels: 21/23`, `formal: 40/72`)**, while cutting mean latency **`450.65 ms → 383.48 ms`** (`fast_smc16: 61/80 = 76.2%`, `hidden: 53/80`, `200.15 ms` mean).
  - **`TypedBench_v1` ([`typed_bench_v1_v190.json`](benchmarks/results/typed_bench_v1_v190.json), `60` tasks):** Full Neural+CEM jumps **`43/60` (`71.7%`) → `50/60` (`83.3%`, `hidden: 34/60 = 56.7%`, `overfit: 16`, `rust_kernels: 16/16`)**; Fast SMC-16 `39/60` (`65.0%`, `272.64 ms`).
  - **`RepairBench_v1` ([`repair_bench_v1_v190.json`](benchmarks/results/repair_bench_v1_v190.json), `20` tasks):** **`20/20` (`100.0%`)** solved, **`20/20`** hidden, **`20/20`** Z3-proven, **`9.43 ms`** median latency.
- **`layer_12_mean` Contextual Residual-Stream Adapter (`models/llm_contextual_adapter_v1.safetensors`, `1.36 MB`, `mlx/train_contextual_adapter.py`, `crates/vc-bridge/tests/llm_contextual_adapter.rs`):**
  - Expanded `train_contextual_adapter.py` into a 5-representation 35-epoch ablation across `Qwen2.5-Coder-0.5B-Instruct-4bit` (`12,303` unique prompts extracted, `1,625` leaks filtered; `layer_0_mean`, `layer_12_last`, `layer_12_mean`, `layer_12_mean_last` `1792-d`, `layer_0_12_mean_last` `2688-d`, with dynamic `d_in` support in `vc-bridge`).
  - Promoted **`layer_12_mean`** ([`llm_contextual_adapter_v1_results.json`](benchmarks/results/llm_contextual_adapter_v1_results.json)): **`0.7119`** val token acc, **`1.0000`** val sig acc, **`0.6846`** mean cosine to `z_beh`, **`-28.84%`** delta L2 vs random (`0.2868` ret@1 vs scrambled `-2.58%` / `0.0124`), **`12/40` (`30.0%`)** zero-shot hidden (`9/40` exact IR), **`8/10` (`80.0%`)** disambiguation, **`8/20` (`40.0%`)** order sensitivity, `< 1e-3` MLX/Rust parity (`llm_contextual_adapter_matches_mlx_parity`).
- **STaR Replay-Mixed CAFT v2 Trainer (`mlx/train_typed_v2.py`) & CI Fix:**
  - Added `--star-replay-ratio` (`0.75`) balanced winner/replay batching + Stage-2 best-val snapshot protection in `train_typed_v2.py` and `oe_bu_count` telemetry in `eval_typed_v1.py`. On `76,000`-program `typed_corpus_v8`, Stage 1 SFT reached `0.7065` held-out token acc (`74/80` Full / `64/80` hidden / `59/80` Fast on `TypedBench_v2`; `52/60` Full / `33/60` Fast on `TypedBench_v1`), cleanly retaining `v1.6.0` neural weights (`19.03 MB` across 10 checkpoints) under the strict non-regression gate.
  - Added explicit `--target x86_64-unknown-linux-gnu` to `fuzz-build` in `.github/workflows/ci.yml`.

## [1.8.0] - 2026-12-17

### Added
- **`29/29` (`100.0%`) `OSS_Crates_v2` Certification Including `sha2::compress256`, Bulk-Memory `MemoryFill`/`MemoryCopy` Lifting, & 16k-Instr / 1024-Local Limits (`vc-ir`, `vc-lower-wasm`, `vc-smt`, `vc-manifold`, `schemas/program_ir_v2.schema.json`):**
  - Raised `MAX_BODY_INSTRS` and `MAX_UNROLLED_INSTRS` (`4,096 -> 16,384`), `MAX_DECLARED_LOCALS` (`64 -> 1024`, needed by LLVM-unrolled 64-round `sha2::compress256` with 771 locals), and concrete evaluator fuel (`8,192 -> 32,768`).
  - Added SMT-unrollable bit-exact `vc-lower-wasm` desugarings for bulk-memory `Operator::MemoryFill` and `Operator::MemoryCopy` (non-overlapping, overlapping forward `dst <= src`, and overlapping backward `dst > src`) verified byte-for-byte in Wasmtime (`crates/vc-lower-wasm/tests/end_to_end.rs`).
  - Added adaptive Z3 `-T:10` timeout (`max_nodes > 1000`) plus sound `z3+reflexive-ast` (`spec == cand` after validated SMT lowering) in `vc-smt::solver` and fail-closed unverified-rewrite fallback in `vc-manifold::certify::certify_wasm_file`.
  - **`OSS_Crates_v1` ([`oss_crates_v1_results.json`](benchmarks/results/oss_crates_v1_results.json)):** `18/18` (`100.0%`) certified, `18/18` Z3-proven, `18/18` DSSE receipts, `0` skipped, `0` failed.
  - **`OSS_Crates_v2` ([`oss_crates_v2_results.json`](benchmarks/results/oss_crates_v2_results.json)):** **`29/29` (`100.0%`)** certified across all 10 offline crates (`adler2`, `base64`, `byteorder`, `crc32fast`, `fnv`, `hex`, `leb128fmt`, `libm`, `sha2-0.10.9`, `subtle`), `29/29` formally Z3-proven, `29/29` Nanolize 16-probe firewall verified, `29/29` `DSSEv1` Ed25519 receipts verified, `0` skipped, `0` failed — certifying `sha2_compress_first_word` (`7,110` instrs, `13,907 B` Wasm, `solver: z3`).
- **Contextual Residual-Stream LLM Adapter Ablation (`models/llm_contextual_adapter_v1.safetensors`, `1.08 MB`, `mlx/train_contextual_adapter.py`, `crates/vc-bridge/tests/llm_contextual_adapter.rs`):**
  - Added pure-MLX 4-bit `Qwen2.5-Coder-0.5B-Instruct-4bit` (`d_model=896`, 24 layers, GQA `14q/2kv`) hidden-state extractor and Layer 0 mean (`0.6620` val tok, `12/40` zero-shot `PromptLatentBench_v1`, `9/10` disambig) vs Layer 12 last (`0.5798` val tok, `6/40` zero-shot, `7/10` disambig, centered order cos `0.7731` vs Layer-0 `0.9778`, scrambled control `-1.93%` delta L2) vs Layer 24 last (`0.6061` val tok, `5/40` zero-shot) ablation ([`llm_contextual_adapter_v1_results.json`](benchmarks/results/llm_contextual_adapter_v1_results.json)).
  - Promoted `layer_12_last` as `llm_contextual_adapter_v1.safetensors` (`10` total hybrid-F16 checkpoints = `18.74 MB` in `models/`, `< 1e-3` MLX/Rust parity in `llm_contextual_adapter_matches_mlx_parity`).
- **Continual CAFT v2 Warm-Start, MDL Consensus, & Pointer-Mask Structural Repair (`mlx/train_typed_v2.py`, `crates/vc-manifold/src/ops/synth.rs`, `crates/vc-refine/src/typed_repair.rs`, `crates/vc-cli/src/gen_corpus.rs`):**
  - Added repeatable `--extra-corpus-dir` canonical deduplication + `--init-enc`/`--init-dec` warm-starting in `train_typed_v2.py`, MDL node-parsimony weighting (`- 0.08 * nodes`) in `select_consensus_typed_winner`, `memory_i32` pointer-mask prefix mutations + `I32Eqz` wrap + 2-param `LocalGet` swaps in `typed_repair`, and enriched `gen_corpus` bitwise-carry/pointer-clamping/piecewise patterns (`76,142` programs at `seed=180`).
  - Under the strict promotion gate, updated search/repair matched `v1.6.0` with zero regressions (`TypedBench_v2` `64/80` Full / `56/80` Hidden, `TypedBench_v1` `43/60` Full, `RepairBench_v1` `20/20`, `mean_latency_ms` `450.65 -> 426.89`), while warm-started RLVR reached `61/80` Full on `TypedBench_v2` and `42/60` on `TypedBench_v1`, keeping `v1.6.0` checkpoints intact.
- **CI/CD & Packaging Efficiency (`.github/workflows/ci.yml`, `.github/workflows/release.yml`, `packaging/homebrew/manifold.rb`):**
  - Consolidated `.github/workflows/ci.yml` (`concurrency` cancel-in-progress, 4 fast Linux jobs building release binaries once per PR + manual `rust-macos`), parallelized `release.yml`, and synced Homebrew packaging via `scripts/sync-packaging.sh`.

## [1.7.0] - 2026-12-17

### Added
- **`18/18` `OSS_Crates_v1` & `OSS_Crates_v2` Offline `#![no_std]` Crypto/Encoding Certifier (`vc-ir`, `vc-smt`, `vc-lower-wasm`, `mlx/bench_oss_crates_v2.py`):**
  - Added stack-polymorphic `Br` reachability tracking in `vc-ir::validate`, block operand drainage on `Branch(0)` in `vc-smt::eval`, generalized multi-level forward-exit void block lowering in `vc-smt::smtlib`, nested `Return`/`Br`/`BrIf` early-return unwinding in `vc-lower-wasm::lift`, and bit-exact pure-lifter desugarings for `I32Rotl`/`I32Rotr`/`I64Rotl`/`I64Rotr`/`I32Load8S`/`I32Load16U`/`I32Load16S`/`I32Store16`.
  - **`OSS_Crates_v1` ([`oss_crates_v1_results.json`](benchmarks/results/oss_crates_v1_results.json)):** Reaches **`18/18` (`100.0%`)** certified & formally Z3-proven (`18/18` `DSSEv1` Ed25519 receipts verified, `0` skipped, `0` failed), lifting remaining `libm_ceilf` and `libm_floorf`.
  - **`OSS_Crates_v2` ([`oss_crates_v2_results.json`](benchmarks/results/oss_crates_v2_results.json)):** Certifies **`28/29`** exports across 9 offline cached crates (`adler2-2.0.1` `2/2`, `base64-0.22.1` `2/2`, `byteorder-1.5.0` `3/3`, `crc32fast-1.5.6` `1/1`, `fnv-1.0.7` `3/3`, `hex-0.4.3` `2/2`, `leb128fmt-0.1.0` `3/3`, `libm-0.2.16` `8/8`, `subtle-2.6.1` `4/4`) with `28/28` Z3 formal proofs, Nanolize 16-probe firewall checks, and verified Ed25519 `DSSEv1` receipts (`sha2-0.10.9::compress256` cleanly fail-closed skipped for exceeding the `4,096`-instr lifter limit; `0` failures).
- **Enriched Compositional Corpus Generator & Strict Promotion Gate (`crates/vc-cli/src/gen_corpus.rs`):**
  - Expanded `vectorc gen-corpus --mode typed` with compositional `memory_i32` (`1–3` params, pointer-mask prologue, store-reload-postop, branchless `select`), `typed_f32` (`local_set` piecewise and `|a| op |b|`), and `i32_core` (SWAR/bitmask, 3-arg `select`, Horner-style polynomials), generating `66,534` deduplicated typed programs (`seed=170`).
  - Under the strict no-regression promotion gate, a candidate CAFT v2 retrain reached `61/80` Full / `52/80` hidden on `TypedBench_v2` and `40/60` on `TypedBench_v1` (below `v1.6.0`'s `64/80` Full / `56/80` hidden and `43/60`), so `v1.6.0` checkpoints were retained untouched.
- **Qwen4 Layer-0 Latent Adapter (`models/qwen4_latent_adapter_v1.safetensors`, `1.65 MB`) & Live `10/10` `AgentBench v6` (`mlx/train_qwen4_adapter.py`, `mlx/bench_agent_v6.py`, `crates/vc-bridge/tests/qwen4_latent_adapter.rs`):**
  - Trained standalone `llm_latent_adapter_v1` projecting Qwen4-35B-A3B-NVFP4 Layer-0 `token_embd.weight` (`GGML_TYPE_Q8_0`, mean-pooled 2048-d vectors, recorded in metadata as `source_layer = "0_token_embd"`) into the typed Wasm latent space (`< 1e-3` Rust/MLX CPU parity in `LatentProjector`).
  - [`qwen4_adapter_v1_results.json`](benchmarks/results/qwen4_adapter_v1_results.json): Achieves `0.6952` cosine / `-30.63%` delta L2 vs random (`scrambled_control: -1.9%`), lifting `PromptLatentBench_v1` zero-shot hidden solved from **`5/40` (`12.5%`, `2/40` exact IR)** with byte-level `nl_latent_bridge_v1` to **`12/40` (`30.0%`, `7/40` exact IR, `40/40` valid Wasm, `0.625` retrieval@1)** alongside `8/10` (`80.0%`) disambiguation.
  - **Live Qwen4 `AgentBench v6` ([`agent_bench_v6_results.json`](benchmarks/results/agent_bench_v6_results.json)):** `qwen4_plus_manifold` solves **`10/10` (`100.0%`, `9` Z3-proven)** across SWAR bitmasks, `i64` multiply-sub, `f32` affine, linear-memory store-reload-postop, loops, `f32` IR repair, crypto rotate superopt, NL disambiguation, mixed DAGs, and `f32` memory blend vs `raw_qwen4` **`5/10` (`50.0%`, `0` Z3)**.
- **Packaging Automation, CI Release Fixes, & Interactive Demo (`.github/workflows/publish-pypi.yml`, `scripts/sync-packaging.sh`, `scripts/demo.sh`):**
  - Verified wheel builds and fresh-venv imports in `publish-pypi.yml`, attached Python `sdist`/`wheel` assets to tag GitHub Releases, gated OIDC PyPI publishing behind `vars.PYPI_TRUSTED_PUBLISHER_ENABLED == 'true'`, added `scripts/sync-packaging.sh` (synced `packaging/homebrew/manifold.rb` to verified `v1.6.0` digests prior to `v1.7.0` tag push), and added end-to-end 30-second `scripts/demo.sh` (`synth -> Z3 -> superopt+Nanolize+DSSE -> verify -> run`).

## [1.6.0] - 2026-12-17

### Added
- **5 Wasm Scalar Instructions, IEEE-754 Compare Desugarings, & Leaf Shadow-Stack Lifting (`vc-ir`, `vc-lower-wasm`, `vc-smt`, `vc-refine`, `vc-cli`, `schemas/program_ir_v2.schema.json`):**
  - Added `I32RemU`, `F32Eq`, `F32Copysign`, `I32ReinterpretF32`, and `F32ReinterpretI32` cleanly across Program IR v2 AST/validator/decompiler/diagnostics/JSON schema, Wasm lowering & lifting, concrete evaluator, Z3 SMT-LIB2 (`bvurem`, `fp.eq`, `fp.to_ieee_bv`, `(_ to_fp 8 24)`), and `egg` e-graph IR (keeping `TYPED_VOCAB_SIZE = 85` unchanged).
  - Added bit-exact Wasm lifter desugarings for `F32Ne`, `F32Le`, and `F32Ge` plus leaf mutable `i32` `GlobalGet(0)` / `GlobalSet(0)` shadow-stack frame lifting (`Payload::GlobalSection` initializer check, transitive call-safety guard, entry SP initialization, and page-count floor).
  - **OSS Crates Certification (`OSS_Crates_v1`, [`oss_crates_v1_results.json`](benchmarks/results/oss_crates_v1_results.json)):** Lifts certified offline `#![no_std]` upstream exports from **`6/18` → `16/18` (`88.9%`)** (`adler2-2.0.1` `2/2`, `crc32fast-1.5.6` `1/1`, `fnv-1.0.7` `3/3`, `libm-0.2.16` `6/8`, `subtle-2.6.1` `4/4`), with **`16/16`** formal Z3 proofs, **`16/16`** `DSSEv1` Ed25519 receipts verified, `0` failed, and `2` clean skips (`libm_ceilf`/`libm_floorf` nested `return`).
- **2-Step Chained INTACT Jump, CEM-Batch Behavioral Consensus, Lexical Literal Grounding, & Typed Suffix/Wrap Repair (`crates/vc-manifold/src/ops/synth.rs`, `crates/vc-refine/src/typed_repair.rs`):**
  - Added Step 2 chained INTACT probe in `probe_intact_jump` (retaining calibrated `(z_jump1, jump_sigma1)` as CEM seed when Step 2 does not directly solve), CEM-batch 8-probe behavioral consensus (`select_consensus_typed_winner`), 16-entry near-miss pool + shortest canonical repair selection, and general lexical numeric-literal grounding (`extract_prompt_literals` + `literal_match_bonus`) in `op_synth_latent_zero_shot`.
  - Extended `generate_one_edit_neighbors` (`vc-refine/src/typed_repair.rs`) with `memory_i32` suffix-combine loads/arithmetic and `f32` `abs`/`neg`/zero-clamp/`1.0 - v` wrap mutations.
  - **Measured synthesis & repair (`target/release/manifold`):**
    - [`TypedBench_v2`](benchmarks/results/typed_bench_v2_v160.json) (`80` tasks): Full Neural+CEM **`63/80` (`78.8%`) → `64/80` (`80.0%`, `neural: 71.2%`, `hidden: 56/80 = 70.0%`, `rust_kernels: 14/23`, `formal: 37/62`)**; Fast SMC-16 **`61/80` (`76.2%`, `hidden: 53/80 = 66.2%`)**.
    - [`TypedBench_v1`](benchmarks/results/typed_bench_v1_v160.json) (`60` tasks): Fast SMC-16 **`38/60` → `39/60` (`65.0%`)**, Full Neural+CEM **`43/60` (`71.7%`, `14/16` Rust kernels)**.
    - [`intact_jump_v160_results.json`](benchmarks/results/intact_jump_v160_results.json): `fast_intact_on` `61/80` (`164.84 ms -> 221.22 ms`), `full_intact_on` **`64/80` (`80.0%`, `hidden: 70.0%`, `458.08 ms` mean)**.
    - [`PromptLatentBench_v1`](benchmarks/results/prompt_latent_v1_v160.json): Zero-shot **`40/40` (`100.0%`)** valid Wasm, **`4/40` → `5/40` (`12.5%`)** hidden pass, `0.7234` opcode Jaccard, `2/40` exact IR (`43.63 ms` median); Ambiguous-I/O Disambiguation `3/10 → 9/10 (90.0%)`.
    - [`RepairBench_v1`](benchmarks/results/repair_bench_v1_v160.json): **`20/20` (`100.0%`)** solved, **`20/20`** hidden, **`20/20`** Z3-proven (`10.56 ms` median).

## [1.5.0] - 2026-12-17

### Added
- **INTACT Direct Latent Jump + Prior-Guided Local CEM (`arXiv:2607.26056`, `crates/vc-bridge/src/intact.rs`, `mlx/train_intact_jump.py`):**
  - Implemented pure-Rust & MLX `IntactJumpOperator` (`models/intact_jump_v1.safetensors`, `0.78 MB` hybrid `F16`, `< 1e-3` MLX/Rust CPU parity via `crates/vc-bridge/tests/intact_jump.rs`) predicting residual latent jumps `delta_mu` and per-dimension scales `sigma` from `(z_cur, z_goal - z_cur, z_cur * (z_goal - z_cur), sig_id)`.
  - Wired `intact_jump` (`default: true`) into `manifold_synth` (`schema.rs`, `cli.rs`, `ops/synth.rs`, `ManifoldClient.synth`) after √LTS (`link_strategy: "typed_intact_jump"`) and as prior-guided seed `(mu = z_jump, sigma)` for local CEM while preserving original `round_z`.
  - **Measured ablation ([`intact_jump_v1_results.json`](benchmarks/results/intact_jump_v1_results.json), `TypedBench_v2` `80` tasks):** Fast SMC-16 **`58/80` (`72.5%`, hidden `62.5%`) → `61/80` (`76.2%`, hidden `66.2%`)** (`4` direct INTACT jumps, `214.04 ms` mean); Full Neural+CEM **`62/80` (`77.5%`, hidden `68.8%`) → `63/80` (`78.8%`, hidden `70.0%`)**. [`TypedBench_v2`](benchmarks/results/typed_bench_v2_v150.json) (`457.02 ms` full mean, `neural: 70.0%`, `rust_kernels: 13/23`); [`TypedBench_v1`](benchmarks/results/typed_bench_v1_v150.json) (`60` tasks) Fast SMC-16 **`38/60` (`63.3%`, hidden `36.7%`)**, Full Neural+CEM **`43/60` (`71.7%`, `rust_kernels: 14/16`)**.
- **REMORY I/O-Conditioned Prompt Memory Head (`arXiv:2610.11287`) & Code2Skill Corpus Filtering (`arXiv:2609.05571`, `crates/vc-bridge/src/latent_adapter.rs`, `mlx/train_latent_bridge.py`):**
  - Added backward-compatible `RemoryMemoryHead` (`remory.*` byte cross-attention conditioned on optional `z_io` summary + `PromptLatentBridge::encode_prompt_with_context`), hybrid `[round_parts[..2], remory_parts[..2]]` fusion in `op_synth_typed`, deterministic MLX seeding + 2-epoch linear LR warmup, colliding-prompt pre-filtering (`2,298` ambiguous rows dropped), and epoch-6 outlier-capped (`mean + 2σ`, `<= 5%`, skipping `< 2,000`-row categories) blind pruning (`536` rows dropped, `loop_i32=0`).
  - **Measured grounding ([`nl_bridge_grounding_control_v1.json`](benchmarks/results/nl_bridge_grounding_control_v1.json)):** `val` (`n=929`) **`tok=0.6495`**, **`sig=1.0000`**, `cos=0.7008`, **`wc_top1=0.2045`** (`15.9×` vs scrambled `0.0129`, `delta_l2=-27.99%`); [`PromptLatentBench_v1`](benchmarks/results/prompt_latent_v1_v150.json) Zero-Shot (`40` tasks): **`40/40` (`100.0%`)** valid Wasm, **`4/40` (`10.0%`)** hidden pass, **`2/40`** exact IR, **`0.7318`** mean opcode Jaccard (`45.28 ms` median), **`97.5%`** bench `sig_acc`; **Ambiguous-I/O Disambiguation (`10` tasks):** `IO-only=3/10 (30.0%)` → **`Prompt+IO=9/10 (90.0%)`**.
- **Nanolize Frozen 16-Probe Behavioral & Fuel Firewall (`arXiv:2612.10354`, `crates/vc-verify/src/lib.rs`, `crates/vc-manifold/src/certify.rs`, `ops/link.rs`):**
  - Added `invoke_scalar_return_with_fuel_used` & `invoke_scalar_with_memory_and_fuel_used` in `vc-verify`, plus `run_nanolize_firewall` (`freeze_firewall`, default `true` in `manifold_superopt` & `certify_wasm_file`) freezing 16 deterministic `i32`/`i64`/`f32`/`f64`/memory probe outputs & fuel counts on the original binary first before asserting bit-for-bit agreement on every non-trapping probe and recording `fuel_ratio` & `orig/opt_bytes`.
  - Certified [`OSS_Crates_v1`](benchmarks/results/oss_crates_v1_results.json) with Nanolize firewall enabled by default (`6/18` pure scalar exports certified & Z3-proven, `6/6` DSSE Ed25519 receipts verified, `0` failures).
- **Freehand (`arXiv:2612.02442`) + TokenEconomizer (`arXiv:2610.22732`) Wall-Clock `budget_ms`, `"meter"` Telemetry, & Contradiction Guard (`crates/vc-manifold/src/ops/synth.rs`):**
  - Added fail-closed duplicate-input contradiction checks (`validate_no_contradictory_i32_cases` / `validate_no_contradictory_typed_cases`) and `budget_ms` (`10..=60000`) enforcement + `"meter"` telemetry (`phase_stop`, `evaluations`, `intact_jump_used`, `budget_ms`, `budget_exhausted`, and non-null `elapsed_ms` when budgeted so default CLI/MCP parity stays deterministic).

## [1.4.0] - 2026-12-17

### Added
- **Norm-Layer Weight-Space Sampling (`wss_scale`, `arXiv:2612.27227`) & Rerooting Levin Tree Search (`RootLtsRerooter`, `root_lts_budget`, `arXiv:2612.27053`):**
  - Added pure-Rust + MLX `wss_scale` decoding over transformer RMS/LayerNorm weights (`vc-bridge`), `RootLtsRerooter` structural prior (`models/root_lts_rerooter_v1.json`), and additive hybrid WSS + √LTS search into `manifold_synth`, lifting `TypedBench_v2` to **`58/80` (`72.5%`)** fast and **`62/80` (`77.5%`, hidden `68.8%`)** full.
- **Semantic Behavioral Grounding & Scrambled-Semantics Control (`arXiv:2612.26993`):**
  - Upgraded `PromptLatentBridge` pooling (`mean_last`) and `--run-scrambled-control` validation in `mlx/train_latent_bridge.py`, lifting `PromptLatentBench_v1` to `4/40` zero-shot, `0.6018` opcode Jaccard, `0.825` sig accuracy, and `7/10` Ambiguous-I/O Disambiguation.

## [1.3.0] - 2026-12-17

### Added
- **Multi-Part Typed CAFT Architecture (`typed_spec_encoder_caft_v2` + `typed_program_transformer_caft_v2`) (`vc-bridge`, `vc-manifold`):**
  - Extended [`TypedIoCase`](crates/vc-bridge/src/typed_encoder.rs) (`with_memory`, 56-dim memory-word feature encoding) and added multi-part KV prefix projection (`CaftPartAdapter`) + cross-attended typed transformer decoding (`decode_typed_module_candidates_with_parts_scored`) with exact `< 1e-3` MLX/Rust CPU parity (`crates/vc-bridge/tests/typed_wasm_v2.rs`).
  - Wired behavioral 8-probe consensus + probability-mass winner selection and Top-4 near-miss structural/constant repair into `op_synth_typed` (`crates/vc-manifold/src/ops/synth.rs`).
- **Typed Synthesis v3 Promotion (`88,312`-Program Corpus v5):** Trained 24-epoch multi-part typed CAFT on clean `typed_corpus_v5` (with branchless `min`/`max`/`clamp`/`hinge`/blend and multi-word memory templates in `crates/vc-cli/src/gen_corpus.rs`), improving [`TypedBench_v2`](benchmarks/results/typed_bench_v2_v130.json) (`80` tasks) Fast SMC-16 **`48.8%` → `68.8%` (`55/80`, `hidden: 42.5% → 60.0%`)**, Full Neural+CEM **`75.0%` → `76.2%` (`61/80`, `hidden: 66.2% → 68.8%`, `neural: 66.2%`, `Rust kernels: 13/23`)**, held-out clean val token accuracy **`0.6912 → 0.7008`**, frozen [`TypedBench_v1`](benchmarks/results/typed_bench_v1_v130.json) Fast SMC-16 **`40.0% → 53.3%`** (`41/60` Full), and [`RepairBench_v1`](benchmarks/results/repair_bench_v1_v130.json) at **`20 / 20` (`100.0%`)** (`20/20` Z3-proven, `9.55 ms` median).
- **107 / 109 Lifted `#![no_std]` Rust→Wasm Kernels (`vc-lower-wasm`, `vc-smt`):** Added bit-exact lifting for `I32Extend8S`, `I32Extend16S`, `I32TruncSatF32S`, and `BrTable` (`<= 32` targets) in `crates/vc-lower-wasm/src/lift.rs`, plus forward-exit `Block` SMT lowering in `crates/vc-smt/src/smtlib.rs`, lifting & Wasmtime-verifying **`107 / 109`** kernels and Z3-certifying **`107 / 109`** exports (`0` failed, `2` unbounded loop skips, [`certify_kernels_v130.json`](benchmarks/results/certify_kernels_v130.json)).
- **Typed Multi-Function DAGs & Offline `#![no_std]` OSS Crates Certifier (`vc-link`, `mlx/bench_oss_crates.py`):**
  - Extended `compose_verified_dag` (`crates/vc-link/src/compose.rs`) with `TypedComposeVal` / `TypedComposeCase` (`i32`/`i64`/`f32`/linear memory), typed CEGIS stage repair, mixed-type root wiring, and `DSSEv1` Ed25519 receipt signing (`manifold_link compose`).
  - Added [`bench_oss_crates.py`](mlx/bench_oss_crates.py) compiling real offline `#![no_std]` upstream crates (`subtle-2.6.1`, `fnv-1.0.7`, `adler2-2.0.1`, `crc32fast-1.5.6`, `libm-0.2.16`) to `wasm32-unknown-unknown`, certifying & Z3-proving **`6 / 18`** pure scalar exports (`3/3 fnv`, `1/1 crc32fast`, `2/8 libm::fabs/fabsf`; `12` fail-closed unsupported skips, `0` failures) with **`6 / 6`** `DSSEv1` Ed25519 receipts verified ([`oss_crates_v1_results.json`](benchmarks/results/oss_crates_v1_results.json)).
- **Residual-Stream & Natural-Language Latent Bridge (`nl_latent_bridge_v1` & `llm_latent_adapter_v1`, [`latent_adapter.rs`](crates/vc-bridge/src/latent_adapter.rs)):**
  - Implemented zero-FFI pure-Rust `LatentProjector` and 4-layer causal `PromptLatentBridge` (`models/nl_latent_bridge_v1.safetensors`, `2.38 MB` hybrid `F16`, total `models/` **`15M`**) with `< 1e-3` MLX/Rust CPU parity (`crates/vc-bridge/tests/nl_latent_bridge.rs`).
  - Wired optional `prompt`, `hidden_state`, and `adapter_weights` into `manifold_synth` (`schema.rs`, `cli.rs`, `ops/synth.rs`, `ManifoldClient.synth`) for zero-shot `prompt -> Wasm` projection (`40/40 = 100%` valid compiled Wasm on [`PromptLatentBench_v1`](benchmarks/results/prompt_latent_bench_v1_results.json), `0.4377` opcode Jaccard, `2/40` exact held-out hidden pass) and hybrid **Ambiguous-I/O Disambiguation** (`2/10 = 20.0%` I/O-only → **`6/10 = 60.0%`** Prompt+I/O).
- **Live `local/qwen4-nvfp4` `AgentBench v5` ([`bench_agent_v5.py`](mlx/bench_agent_v5.py), [`agent_bench_v5_results.json`](benchmarks/results/agent_bench_v5_results.json)):** On 8 hard typed `i64`/`f32`/memory, repair, mixed typed DAG compose, superopt, NL+I/O disambiguation, and conditional tasks, `qwen4_plus_manifold` reaches **`8 / 8` (`100.0%`) passed & `7` Z3-proven** vs `raw_qwen4` **`2 / 8` (`25.0%`, `0` Z3)**.

## [1.2.0] - 2026-12-17

### Added
- **Typed CEGIS Loop, MDL Shortest-First Selection, Typed `const_opt`, & Pure-Rust Typed Repair (`vc-smt`, `vc-refine`, `vc-manifold`):**
  - Exported `find_typed_counterexample` (`crates/vc-smt/src/solver.rs`) with a 64-probe anti-spec-gaming concrete battery across `i32`, `i64`, `f32`, and linear memory, driving up to 4 typed CEGIS rounds (`cegis_rounds` telemetry) inside `op_synth_typed` (`crates/vc-manifold/src/ops/synth.rs`).
  - Created `crates/vc-refine/src/typed_repair.rs` (`repair_typed_candidate_constants`, `repair_typed_candidate_structural`, `synthesize_typed_flexible_constants`) supporting 1-edit & 2-edit AST/opcode/`select` polarity/`if_else` swap/memory offset/widening overflow repairs and arbitrary continuous `f32`/`i64` constant OLS fitting (`typed_repair` and `typed_const_opt` strategies).
  - Updated `op_synth_typed` to score all SMC particles under MDL (shortest canonical instruction count) and apply near-miss constant repair + flexible constant synthesis.
- **Expanded 105 Lifted `#![no_std]` Rust→Wasm Kernels (`benchmarks/typed_kernels/`):** Added `Operator::I64ExtendI32U` bit-exact lifting in `crates/vc-lower-wasm/src/lift.rs`, expanded `benchmarks/typed_kernels/kernels.rs` to 109 functions, lifted & Wasmtime-verified **`105`** kernels (`63 → 105`), and Z3-certified **`102 / 102`** exports (`0` failed, [`certify_kernels_v120.json`](benchmarks/results/certify_kernels_v120.json)).
- **`TypedBench v2` & `RepairBench v1` Suites ([`benchmarks/typed_bench_v2/suite.json`](benchmarks/typed_bench_v2/suite.json), [`benchmarks/repair_bench_v1/suite.json`](benchmarks/repair_bench_v1/suite.json)):** Added an 80-task clean zero-`drop` anti-spec-gaming `TypedBench v2` suite (`16`/category, `23` held-out Rust kernels + `57` disjoint clean eval tasks) and a 20-task `RepairBench v1` buggy-IR repair suite (`mlx/eval_repair_v1.py`).

### Changed
- **Strictly Deterministic `TypedLatentDecoder` (`crates/vc-bridge/src/typed_decoder.rs`):** Eliminated `HashMap` iteration nondeterminism in `decode_typed_module` and `decode_typed_module_candidates` using fixed-order `[Option<usize>; TYPED_VOCAB_SIZE]` tables, locked by a fixed-seed determinism test.
- **Clean Zero-`drop` Canonical Corpus & Anti-Spec-Gaming Probes (`crates/vc-cli/src/gen_corpus.rs`, `mlx/extract_wasm_kernels.py`):** Replaced monotonic `arg0 < arg1` probe zipping with interleaved anti-spec-gaming `SLOT_PERM` probes (`a < b`, `a > b`, `a == b`, negatives, overflow boundaries) and added bottom-up canonical AST generation (`canonicalize_module` + zero-`drop` filter via `ir_body_to_typed_token_names`), generating **`89,220`** unique zero-`drop` typed programs.
- **Clean-Corpus Stage 1 SFT Checkpoint Promotion (`models/`):** Trained 24-epoch balanced SFT on the clean `89,220`-program corpus + `48` non-heldout kernels (`×10`, [`typed_v2_results.json`](benchmarks/results/typed_v2_results.json)), raising:
  - Held-out clean validation token accuracy **`0.4003 → 0.6912`** (`i32_core 0.5208`, `typed_i64 0.6499`, `typed_f32 0.6939`, `memory_i32 0.7514`, `loop_i32 0.9131`);
  - `TypedBench v2` (`80` tasks): Fast SMC-16 **`8.8%` (`7/80`) → `48.8%` (`39/80`)** (`hidden`: `7.5% → 42.5%`), Full Neural+CEM **`33.8%` (`27/80`) → `75.0%` (`60/80`)** (`neural`: `23.8% → 72.5%`, `hidden`: **`30.0% → 66.2%`**, Rust kernels **`7/23 → 13/23`**, formal Z3 **`39/59`**, `loop_i32 93.8%`, `typed_i64 81.2%`);
  - Frozen `TypedBench v1` (`60` tasks): **`73.3%` (`44/60`)** Full Neural+CEM (`14/16` Rust kernels, `40.0%` Fast SMC-16);
  - `RepairBench v1` (`20` tasks): **`20 / 20` (`100.0%`)** solved, **`20 / 20` (`100.0%`)** hidden pass, **`20 / 20` (`100.0%`)** Z3-proven equivalent (`19` via `typed_repair`, **`8.51 ms`** median latency);
  - Retains **`12M`** hybrid `F16` size across `models/`, `< 1e-2` MLX/Rust parity, and `100.0%` valid Wasm lowering.

## [1.1.0] - 2026-12-17

### Added
- **Frozen `TypedBench_v1` Benchmark Suite ([`benchmarks/typed_bench_v1/suite.json`](benchmarks/typed_bench_v1/suite.json)):** 60 strictly held-out multi-op (`>= 5` tokens) typed synthesis tasks balanced across all 5 categories (`12`/category: `16` held-out `#![no_std]` Rust→Wasm kernels + `44` disjoint corpus tasks with hidden generalization holdouts), evaluated cleanly via `mlx/eval_typed_v1.py`.
- **Real `#![no_std]` Rust→Wasm Kernel Scale-Up (`23 → 63` kernels):** Expanded `benchmarks/typed_kernels/kernels.rs` and `mlx/extract_wasm_kernels.py` across `i32_core` (18), `typed_i64` (15), `typed_f32` (14), `memory_i32`/`f32` (11), and `loop_i32` (5), compiled via `rustc --target wasm32-unknown-unknown` and Wasmtime-verified into `lifted_kernels.json`.
- **Pure-Rust Multi-Op & SDK Tests:** Added cross-type `(i32, i32) -> i64` widening pure neural `typed_wasm` synthesis + overflowing 64-bit execution test in `crates/vc-manifold/tests/sync_and_mcp.rs` and `typed_weights`/`typed_encoder` test in `sdk/python/tests/test_sdk.py`.

### Changed
- **7.1× Typed Corpus & Execution-Verified RLVR (`typed_spec_encoder_v1` + `typed_decoder_v2`):**
  - Scaled `vectorc gen-corpus --mode typed` (`crates/vc-cli/src/gen_corpus.rs`) to **`69,742`** deduplicated typed programs (`15,776` `i32_core`, `5,600` `typed_i64`, `5,083` `typed_f32`, `39,424` `memory_i32`/`f32`, `3,859` `loop_i32`) with multi-arity / cross-type templates and float linear memory support.
  - Upgraded `mlx/train_typed_v2.py` with anti-leakage filtering, balanced per-category epoch sampling, warmup+cosine LR, label smoothing (`0.02`), I/O case subset dropout, and Stage 2 pure-Rust Wasmtime-verified RLVR (`275/500 = 55.0%` verified trajectories, `43` strictly shorter, KL-anchored), re-quantized to hybrid `F16` (`12M` total across `models/`, `< 1e-2` Rust/MLX parity, `100.0%` valid Wasm lowering).
  - Lifts held-out validation token accuracy from **`0.4181` → `0.6551`** (and `0.328 → 0.6551` vs `v1.0.0` `typed_v2_results.json`), `TypedBench v1` Fast SMC-16 solve rate from **`25.0%` (`15/60`) → `46.7%` (`28/60`)** (`hidden`: `13.3% → 28.3%`), and Full Neural+CEM solve rate from **`40.0%` (`24/60`) → `75.0%` (`45/60`)** (`hidden`: `26.7% → 48.3%`: `i32_core` `25.0% → 66.7%`, `memory_i32` `16.7% → 66.7%`, `loop_i32` `25.0% → 91.7%`).
- **Typed Synthesis Ergonomics (`vc-manifold`, `sdk/python`):** `op_synth_typed` now honors exact `smc_particles` (default `24`) and supports `max_iters=0` for 0-CEM pure neural SMC decoding; Python `ManifoldClient` accepts per-client `typed_weights` and `typed_encoder` overrides.

## [1.0.0] - 2026-12-16

### Added
- **Ed25519 DSSE (`DSSEv1` PAE) Proof-Carrying Receipts (`vc-verify`, `manifold`):** Detached verification receipts now support asymmetric `DSSEv1` (`payloadType = "application/vnd.vectorcompiler.receipt+json"`) Ed25519 signing (`--signing-key-file` / `VECTORC_SIGNING_KEY_FILE`) and verification (`--public-key`, `--key-file`, or `VECTORC_PUBLIC_KEY`) alongside backward-compatible HMAC-SHA256 receipts (`verify_receipt_path` auto-detection).
- **End-to-End Typed Wasm Neural Synthesis (`typed_wasm v2`, `vc-ir`, `vc-bridge`, `manifold_synth`):** Expanded `TypedToken` / `TYPED_VOCAB_SIZE = 85`, added `vectorc gen-corpus --mode typed` (`9,807` deduplicated programs across `i32`, `i64`, `f32`, linear memory, and loops), compiled & lifted `23` Apache-2.0 `#![no_std]` Rust→Wasm kernels (`benchmarks/typed_kernels/`), trained `typed_spec_encoder_v1` + `typed_decoder_v2` (100% valid Wasm across 50 random latents, `< 1e-2` F16 parity), and wired `typed_cases` end-to-end through `manifold_synth` and `ManifoldClient.synth`.
- **Token Shorthand Completeness (`vc-ir`):** Added `i32_shr_u` / `shr_u` / `>>>`, `i32_lt_u` / `lt_u`, and `i32_gt_u` / `gt_u` to `parse_token_shorthand` without altering scalar `VOCAB_SIZE = 31`.
- **Frozen `v1.0.0` Compatibility Suite (`crates/vc-manifold/tests/v1_compat.rs`):** Locks Program IR v2 JSON schema round-trip, the 7 MCP tools (`inputSchema` / `outputSchema`), shorthand grammar, and HMAC-SHA256 + Ed25519 DSSE receipt verification.

### Changed
- **Consolidated `manifold` Tool Surface (`9 → 7` tools):** Unified `manifold_synth` (absorbing `manifold_latent_refine`), `manifold_superopt` (absorbing `manifold_optimize`), `manifold_verify` (replacing `manifold_prove_equiv` + adding `receipt_path` / `public_key` verification), and `manifold_decompile` (`wasm_path` + `ir_path`), alongside `manifold_run`, `manifold_link`, and `manifold_mask`.
- **Pruned Low-Level `vectorc` CLI (`25 → 10` commands):** Scoped `vectorc` (`vc-cli`) to core IR/Wasm/training primitives (`compile`, `run`, `validate`, `inspect`, `digest`, `check`, `eval`, `bench`, `serve-oracle`, `gen-corpus`), decoupling `vc-cli` from `vc-bridge` and `vc-manifold`.
- **Bit-Twiddle MDL Ordering (`vc-refine::const_opt`):** Prioritized parameter-free bit-twiddle DAG synthesis (`x & (x - 1)`) ahead of multi-constant shift/affine templates, fixing `adv_07_four_stage_wrapping_dag` generalization and reaching **`8 / 8` (`100%`, `8 / 8` Z3-proven)** on live `local/qwen4-nvfp4` `AgentBench v4` (`benchmarks/results/adversarial_v3_results.json`, vs raw Qwen4 `4 / 8` / `0` Z3).
- **Hybrid `F16` Checkpoint Slimming & Legacy Cleanup (`models/`):** Quantized 2D+ weights to `float16` across the **6 active `v1.0.0` checkpoints** (`23.78 MB → 11.97 MB`) with `< 2.3e-3` max logit delta (`models/manifest.json`), extracted shared `mlx/vc_mlx/data.py`, and deleted 15 superseded checkpoints + legacy training/helper scripts.

## [0.9.0] - 2026-12-16
- Zero-alloc KV cache inference (`vc-bridge`), compact shorthand IR (`parse_token_shorthand`), unified `certify-wasm`, multi-part prefix CAFT decoder (`decoder_v6_caft` + `spec_encoder_caft_v2`), and `typed_decoder_v1` prototype.

## [0.8.0] - 2026-12-16
- Whole-module `.wasm` certifier (`certify-wasm`), `f64`/`i64` IR v2 ops, `AgentBench v4`, helper-aware masks, and online RECAP (`value_expert_v2`).
