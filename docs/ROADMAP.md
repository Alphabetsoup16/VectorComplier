# Roadmap (`v6.0.0` & Frontier Integration Path)

VectorCompiler's mission is **true in-latent compilation**: letting models hypothesize, execute, debug, and link verified WebAssembly binaries inside continuous residual space with **0 code tokens emitted** unless a human explicitly requests decompilation. We build **local-LLM-first** today while designing the binary ABI and Component Model verification layer for frontier lab serving stacks.

```mermaid
flowchart LR
  P4["Phase 4: v4.0.0 (Done)<br/>Direct Cross-Attn + Slices"] --> P5["Phase 5: v5.0.0 (Done)<br/>Components + Release Assets"]
  P5 --> P6["Phase 6: v6.0.0 (Done)<br/>Local LLM Runtime + In-LLM T2"]
  P6 --> P7["Phase 7: Next / Frontier<br/>vLLM & Serving Engine Hooks"]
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

---

## Phase 6 (`v6.0.0`) — Local-LLM Live Runtime, Component ABI Execution & Scaled Direct v3 ✅

**Goal:** Deliver a real end-to-end local-LLM latent serving runtime, verify Component Model binaries live in Wasmtime, scale slice/compositional data by 100x, and keep Turn-1 frozen while teaching the 1.5B backbone Turn-2 soft-token refinement.

1. **Local-LLM-First Live Runtime & HTTP Server ([`LOCAL_LLM_RUNTIME.md`](LOCAL_LLM_RUNTIME.md)):**
   - Built [`mlx_runtime.py`](../sdk/python/vectorcompiler/mlx_runtime.py) (`LocalLatentRuntime`, `MlxQwenResidualBackend`, `ResidualExtractor`) and OpenAI-compatible [`server.py`](../sdk/python/vectorcompiler/server.py) (`POST /v1/chat/completions`, `/v1/latent/compile`), verified live on 4-bit `Qwen2.5-Coder-1.5B-Instruct` with `0` completion tokens and live verified Component Model output.
2. **Live Wasmtime Component Execution & Arbitrary Literal Grounding (`vc-verify`, `vc-manifold`):**
   - Added [`CompiledComponent`](../crates/vc-verify/src/component.rs) (`wasmtime::component::Component`, `verify_component`), proving live Canonical-ABI invocation (`cabi_realloc` + memory lifting) across scalar, `list<u8>`, `list<s64>`, and `string` components, plus `ground_prompt_literal_candidates` in `latent.rs`.
3. **Scaled `DirectLatentWasmDecoder v3` + In-LLM `1.5B` Turn-2 ([`direct_v3_and_in_llm_feedback_v600_results.json`](../benchmarks/results/direct_v3_and_in_llm_feedback_v600_results.json)):**
   - Added `1,509` slice + `783` compositional rows (`11,899` total `H_10/H_14` sequences) with `0.70 * KL` scalar anchoring (`val_tok=0.9292`): boosted `fast` zero-shot to **`32/40` (`80.0%`, `50.39 ms`)**, held `14/20` `OrderSensitivity`, and leaped **`1/20 -> 9/20` (`45.0%`) zero-shot compositional**.
   - Kept the decoder frozen in Stage B (`0` Turn-1 regressions) and trained `direct_in_llm_feedback_proj_v1` + `qwen25_15b_feedback_lora_v1` (`H_10 -> H_14^(2)`): **Turn-2 Pure-Neural In-LLM** hits **`33/40` (`82.5%`, `0` search, `0` code tokens)** vs. `1.5B` 2-turn Python text retry **`24/40` (`60.0%`, `25.23` mean tokens)**, with **`38/40` (`95%`)** Turn-2 closed-loop, published on GitHub Release `models-v6.0.0`.

---

## Phase 7 (`In Progress`) — Publish Roadmap & Frontier Serving Path ([Issue #8](https://github.com/Alphabetsoup16/VectorComplier/issues/8))

To move from our verified `v6.0.0` technical proof-of-concept (+ MLX/`manifold` **`< 30 ms`** warm runtime optimization pass, [`mlx_optimizations_v610_results.json`](../benchmarks/results/mlx_optimizations_v610_results.json)) to a full top-tier research publication and production serving stacks (`vLLM`, `SGLang`, `llama.cpp`):

1. **Controlled Fine-Tuned & Constrained-Grammar Text Baseline (Issue #8, Pillar 1 — Completed ✅):** Head-to-head 5-arm comparison (`mlx/eval_controlled_text_baselines_v7.py`) on `Qwen2.5-Coder-1.5B-Instruct-4bit` (`14,983` leak-free prompts, [`controlled_text_baselines_v7_results.json`](../benchmarks/results/controlled_text_baselines_v7_results.json)):
   - Warm `DirectLatentWasmDecoder v3` (`32/40`, **`22.79 ms` median**, `53.44 ms` p95, `0` code tokens, `100%` valid Wasm) outperforms **Grammar-Constrained `LoRA-Wasm`** via `MaskOracle` BPE trie (`30/40` Turn-1, `146.21 ms` median, `521.41 ms` p95, `53.85` mean BPE tokens -> **`6.4x` faster median latency / `9.8x` p95**), **`LoRA-Wasm Unconstrained`** (`28/40`, `31/40` valid, `192.39 ms`), **`LoRA-Python`** (`20/40`, `8` memory tasks incompatible), and **`Raw 1.5B Python`** (`24/40`, `50.5 ms`), while quantifying where full 28-layer causal LoRA-Wasm still leads (`SliceBench_v1` `12/16`, `CompositionalBench_v1` `16/20`, `Order` `18/20`).
2. **Model Scale & Cross-Family Generalization (Issue #8, Pillar 2 — Flagship `7B` + Mid-LoRA + Turn-2 Completed ✅; Second Family Next):**
   - **Flagship `Qwen2.5-Coder-7B-Instruct-4bit` Stack ([`train_flagship_7b.py`](../mlx/train_flagship_7b.py), [`flagship_7b_v8_results.json`](../benchmarks/results/flagship_7b_v8_results.json)):** Upgraded the unified IR/decoder ceiling to `128` tokens (`vocab = 105`, `max_control_depth = 6`) with co-trained `QwenMidLoraBlocks` (`layers 10..14`) + Stage 3 In-LLM `H_10` soft-token Turn-2 refinement (`< 1e-3` Rust CPU parity), achieving **`31/40` fast (`27.98 ms`) / `32/40` (`80%`) thorough `PLB`**, **`17/20` (`85%`) `OrderSensitivity`**, **`12/16` (`75%`) `SliceBench_v1`**, **`13/20` `CompositionalBench_v1`** (`15/20 = 75%` Stage-1), and In-LLM Turn-2 **`33/40` (`82.5%`, `4.72 ms`) pure-neural / `37/40` (`92.5%`) closed-loop** (beating `Raw 7B Python` `30/40` T1 / `32/40` T2 at `207.24 ms`). Also recorded `16/20 Comp` / `18/20 Ord` in the initial `7B` scaling ablation ([`qwen7b_scaling_v7_results.json`](../benchmarks/results/qwen7b_scaling_v7_results.json)).
   - **`#10` `7B` Runtime, Anthropic `/v1/messages`, `manifold launch` & MLX Buffer Tuning (Completed ✅):** Added `POST /v1/messages` (JSON & SSE), automatic `7B`/`1.5B` checkpoint discovery, `manifold launch <claude|codex|hermes|aider|openai>` (`vectorcompiler-launch`), `head_dim >= 64` `shapeless=True` guard ([`test_mlx_assumptions.py`](../sdk/python/tests/test_mlx_assumptions.py)), opt-in `configure_mlx_metal_env` ([`mlx_buffer_tuning_v81_results.json`](../benchmarks/results/mlx_buffer_tuning_v81_results.json): `1.0019x`), and GitHub Release `models-v7.0.0`.
   - Next: `14B` scaling, a non-Qwen family (`Llama-3` / `Gemma-3`), and depth / soft-token / KL ablations.
3. **External Benchmark Scale (`AlgoBench_v1`, 160 Tasks ✅) & Multi-Loop Program Complexity (`7B v9` Breakthrough 🚀):**
   - Lifted [`vc-ir`](../crates/vc-ir/src/typed_mask.rs), [`vc-bridge`](../crates/vc-bridge/src/typed_decoder.rs), [`vc-manifold`](../crates/vc-manifold/src/ops/mask.rs), and [`train_typed_v2.py`](../mlx/train_typed_v2.py) to **`105` vocab tokens**, **`128` max sequence length**, and `max_control_depth = 6`, and built **`AlgoBench_v1`** ([`benchmarks/algo_bench_v1/suite.json`](../benchmarks/algo_bench_v1/suite.json), **`160` tasks across `8 × 20` families, `23` kernels `>48` tokens**, verified via `MaskOracle` + Wasmtime).
   - **Flagship `7B v9` ([`distill_rust_wasm_corpus.py`](../mlx/distill_rust_wasm_corpus.py), [`flagship_7b_v9_results.json`](../benchmarks/results/flagship_7b_v9_results.json)):** Added real `#![no_std]` `rustc -Oz -C link-arg=-zstack-size=4096` -> Wasm distillation (`706` verified leak-free distilled rows) and fixed bounded loop/slice consensus probes & parsimony in `crates/vc-manifold/src/ops/synth/`, leaping on `AlgoBench_v1` to `30/160` thorough T1 -> `34/160` pure T2 (`+6`) -> `46/160` (`28.75%`) T2 closed at `0` code tokens and `100%` valid Wasm.
   - **Flagship `7B v10`, Hybrid Router & Rattle-Inspired Security Audit (`8L d=384`, `models-v8.0.0`, [`flagship_7b_v10_results.json`](../benchmarks/results/flagship_7b_v10_results.json)):**
     - Scaled `DirectLatentWasmDecoder` to `d_model=384, n_layers=8, n_heads=6, d_ff=1280` (`~37.96 MB` f16, zero Rust decoder edits needed) and scaled `distill_rust_wasm_corpus.py` to **`4,425` verified leak-free twin rows** (`972` `long>48`, `2,023` `with_helpers`, `463` `with_imports`, `162` single-mem `(2,0)`, `12` Wasmtime cases/row). Promoted Stage 1 + Stage 3 (`models-v8.0.0`, `< 1e-3` Rust parity) beats `v9` overall (`(101, 0, 51, 96, 32)` vs `(97, 0, 58, 93, 31)`), setting bests on **`PLB_40` (`32/40` fast zero-shot, `33/40` T2 pure, `40/40` T2 closed)**, **`OrderSensitivity` (`16/20` fast / `18/20` thorough)**, **`SliceBench_v1` (`10/16` thorough, +67%)**, **`CompositionalBench_v1` (`15/20` thorough)**, and cracking first `AlgoBench_v1` **`compositional_dag 1/20`** (`26/160` T1 / `30/160` T2 pure / `39/160` T2 closed, `100%` valid).
     - Added fast Rust KV-cached `manifold latent-server` `"rollout"` (`LatentSession.rollout`) and evaluated Stage 1.5 Wasmtime GRPO + exact KL + ReST-EM (`Order` fast `18/20`, `cand_exact 0.915 -> 0.698` due to masked-Rust vs unmasked-MLX log-prob mismatch; the non-regression gate cleanly retained Stage 1 CE — next `v11`: export step-level masks from Rust during rollout and train on harder OOD multi-loop specs).
     - Shipped the **Hybrid Agent Router** ([`router.py`](../sdk/python/vectorcompiler/router.py), `--route-mode hybrid/auto/latent_only`, `--upstream-url`, `X-VectorCompiler-Route`, fail-closed `upstream_fallback`, MLX single-thread executor HTTP stream fix), Rattle-inspired `verdict_assumptions`, [`docs/THREAT_MODEL.md`](THREAT_MODEL.md), and [`skills/vectorcompiler/SKILL.md`](../skills/vectorcompiler/SKILL.md).
4. **Rust Batched-GEMM Speedup & Exact-Masked Online RL (`v11` Completed ✅):**
   - Implemented `#![forbid(unsafe_code)]` 4-row unrolled `Linear::forward_into`, `8/4/2/1`-tiled `Linear::forward_batch_into`, and batched active-particle decoding (`decode_candidates_with_masks_from_encoded`) in `vc-bridge`, speeding up `7B` (`8L d=384`, `models-v8.0.0`) `PLB_40` **`1.93x` fast (`44.68 ms -> 23.14 ms`)** and **`2.55x` thorough (`308.67 ms -> 121.14 ms`)** (`20.72 ms` solo fast parity).
   - Exported per-step `[u32; 4]` bitmasks via `LatentSession.rollout(..., include_masks=True)` (`masked_logp_parity_max_diff = 0.007576`), generated `2,036` leak-free OOD twin specs (`606` `long>48`, `0` rejected, [`gen_ood_rl_specs.py`](../mlx/gen_ood_rl_specs.py)), and trained 4 masked GRPO+ReST-EM rounds ([`flagship_7b_v11_results.json`](../benchmarks/results/flagship_7b_v11_results.json)): `PLB` reached **`34/40` (`85%`)**, `Disambiguation` **`10/10` (`100%`)**, and `SliceBench_v1` `thorough` **`12/16` (`75%`)**, while `AlgoBench_v1` (`23/160`, `long_gt_48 = 0/23`) kept `models-v8.0.0` (`v10`) under the strict gate — proving pure pass@8 RL cannot bootstrap from `0%` on `>48`-token loops without prior supervised SFT / DAgger distillation.
5. **Structured Macro-IR (`120`-tok), Real MBPP Distillation & Native `120`-Token Wasm Head (`v12` Completed ✅; Cloud `v13` & Serving Hooks Next):**
   - Added 15 backward-compatible Macro-IR tokens (`vc-ir`/`vc-bridge`/`mlx/macro_ir_codec.py`, **`160/160` exact Wasmtime parity**, `24.0 -> 17.5` mean tokens, `long_gt_48 52.6 -> 39.7`).
   - Built [`probe_flagship_7b_diagnostics.py`](../mlx/probe_flagship_7b_diagnostics.py) (`layer_14=8.96 ms`, `layer_22=13.99 ms`, `layer_28=18.37 ms`) and [`distill_real_algorithms.py`](../mlx/distill_real_algorithms.py) (**`6,497` verified leak-free Macro-IR rows** including `36` real MBPP tasks generated by 28L 7B -> `rustc wasm32` -> Wasmtime).
   - Built `QwenNativeWasmHeadMLX` + Speculative Latent Decoding ([`train_native_wasm_head_7b.py`](../mlx/train_native_wasm_head_7b.py)), runtime metadata validation ([`mlx_runtime.py`](../sdk/python/vectorcompiler/mlx_runtime.py)), and portable cloud `bf16` PyTorch/CUDA trainer ([`train_cloud_torch.py`](../mlx/train_cloud_torch.py)): **3 SFT epochs (`bfloat16`, `val_tok = 0.8213`)** achieved **`40/40` exact greedy speculative parity**, new high **`CompositionalBench_v1 16/20`** (`+1` vs `v10`), **`mbpp_bitwise 7/20`** (`2.3x` vs `v10`'s `3/20`), and **`AlgoBench_v1 23/160` in `185.52 ms`** (`10.3x` faster than `v10` thorough), while `v12_total = 91` vs `v10_total = 101` (slice/loop macros need full corpus + RL) cleanly retained `models-v8.0.0`.
   - **Cloud `Qwen3-14B` Scaling & Execution-Verified GRPO (`v13`/`v14` Completed ✅; Hard-OOD `v15` Next):**
     - Added full `Qwen3` (`q_norm`/`k_norm`, explicit `head_dim`) + all-7-proj LoRA support across [`mlx_runtime.py`](../sdk/python/vectorcompiler/mlx_runtime.py), [`train_contextual_adapter.py`](../mlx/train_contextual_adapter.py), [`train_native_wasm_head_7b.py`](../mlx/train_native_wasm_head_7b.py), and [`train_cloud_torch.py`](../mlx/train_cloud_torch.py), plus `Qwen2.5-Coder-32B-Instruct` HF distillation ([`hf_distill_32b.py`](../mlx/hf_distill_32b.py), [`prep_v13_datasets.py`](../mlx/prep_v13_datasets.py): `1,823/4,557` compiled -> `565` Wasmtime-verified Macro-IR rows, `27,027` leak-free train rows) and Wasmtime-in-the-loop cloud GRPO ([`prep_v14_rl_dataset.py`](../mlx/prep_v14_rl_dataset.py), [`train_grpo_cloud_torch.py`](../mlx/train_grpo_cloud_torch.py) using Linux `manifold` on HF `rtx-pro-6000`).
     - Evaluated locally on 4-bit `mlx-community/Qwen3-14B-4bit` (`256/256` valid Wasm, `0` code tokens): **`v13` SFT** ([`flagship_qwen3_14b_v13_results.json`](../benchmarks/results/flagship_qwen3_14b_v13_results.json)) reached **`94/256` greedy** and a new all-time high **`119/256` shared-KV Best-of-8** (`PLB 34/40`, `Ord 16/20`, `Slice 12/16`, `Comp 19/20`, `Algo 38/160` vs `v10`'s `101/256`); **`v14` GRPO** ([`flagship_qwen3_14b_v14_grpo_results.json`](../benchmarks/results/flagship_qwen3_14b_v14_grpo_results.json)) lifted held-out `rl_val` `90% -> 94%` (`180 -> 188/200`) and improved greedy **`94 -> 96/256`** (`PLB 33/40` at `45.76 ms`, `Slice 11/16`, `Comp 15/20`) and Best-of-8 `Ord 19/20` / `Slice 13/16` (`117/256` total). `models-v8.0.0` remains promoted on the single-shot greedy gate while `v15` targets clean natural-English idioms (`i32_rem_u`, `i32_store8_0`, clean helper calls, nested `for_lt_l2`+`for_le_l3` stack discipline) and a strictly unseen hard-OOD GRPO bank.
   - Next (`v15` & serving hooks): clean-idiom `Qwen3-14B` SFT + strictly unseen hard-OOD GRPO with spiral penalty (`> 110/256` greedy & `long_gt_48 > 0/23`), non-Qwen family (`Llama-3` / `Gemma-3`), and shared-memory / CUDA IPC hidden-state tapping hooks for `vLLM` / `SGLang` / `llama.cpp` worker pools.
