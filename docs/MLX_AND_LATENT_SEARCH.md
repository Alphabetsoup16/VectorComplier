# Apple Silicon MLX Training & Latent Program Search

VectorCompiler uses **Apple Silicon MLX** (`mlx/`) for dataset generation, joint VAE + `SpecEncoder` training, and Cross-Entropy Method (CEM) search in $z \in \mathbb{R}^{256}$, exporting plain `.safetensors` weights with zero ONNX dependencies.

---

## Why MLX + `.safetensors` (and Not ONNX)

- **Unified Memory:** MLX runs batched Transformer inference on the Apple GPU (`Device(gpu, 0)`) while `vectorc serve-oracle` compiles and executes Wasm on CPU in parallel without graph-export or opset friction.
- **Zero-FFI Deployment:** MLX saves raw `F32` tensors and string `__metadata__` via `mx.save_safetensors`. Rust (`vc-bridge`) loads that exact file with zero C++ runtimes.
- **Token-Level Masking:** Autoregressive decoding applies `StackMaskState` directly to logits at every step—impossible to express cleanly in static single-shot JSON byte exports.

---

## 1. Deduplicated Typed Corpus Generation (`vectorc gen-corpus`)

`vectorc gen-corpus` enumerates canonical benchmarks, systematic expressions, control flow, linear-memory ops, and bounded loops across typed signatures (`i32`, `i64`, `f32`, `memory_i32`, `loop_i32`), evaluates every candidate in pure-Rust Wasmtime, and deduplicates by `(sig_id, behavior_digest)` keeping the shortest canonical IR per behavior:

```bash
cargo build --release --locked --bin vectorc
target/release/vectorc gen-corpus --mode typed --target 120000 --seed 220 --out mlx/data/typed_corpus_v9
```

---

## 2. Joint Encoder + Stack-Masked Decoder Training (`mlx/train_typed_v2.py`, `mlx/model.py`)

Training solely `SpecEncoder → z → Decoder` on 1-to-16 I/O pairs risks collapsing `z`-space. Instead, `train_mlx.py` optimizes a **three-term joint objective**:

1. **Program Autoencoder (VAE-style):** `IREncoder(tokens) → z_prog`, inject Gaussian noise ($\sigma = 0.10$), reconstruct `tokens` via `LatentProgramTransformer` ($\mathcal{L}_{\text{AE}}$). This ensures neighborhoods around latent points smoothly decode into valid programs.
2. **Spec-to-Program Alignment:** `SpecEncoder` embeds $K \in [1, 16]$ `(args, expect_i32)` pairs (41 sign-log, linear, low-bit, and relational features per pair) via DeepSets mean+max pooling → $z_{\text{spec}}$, trained with $\|z_{\text{spec}} - \text{sg}(z_{\text{prog}})\|_2^2$.
3. **End-to-End Spec Decoding:** `LatentProgramTransformer(z_spec + 0.04 ε)` cross-entropy loss ($\mathcal{L}_{\text{spec}}$).

```bash
mlx/.venv/bin/python mlx/train_typed_v2.py --corpus-dir mlx/data/typed_corpus_v5 --val-dir mlx/data/typed_eval_raw_v3 --arch caft_v2
```

This produces:
- [`models/decoder_v1.safetensors`](../models/decoder_v1.safetensors) (~2.2 MiB, checked in)
- [`models/spec_encoder_v1.safetensors`](../models/spec_encoder_v1.safetensors) (~1.6 MiB, checked in)

### `.safetensors` Contract (`latent_program_transformer_v1`)

Required `__metadata__` keys validated at load time by `vc-bridge`:
`arch="latent_program_transformer_v1"`, `z_dim="256"`, `vocab_size="31"`, `max_seq_len="16"`, `d_model="128"`, `n_heads="4"`, `n_layers="4"`, `d_ff="256"`, `max_params="4"`.

---

## 3. CEM Latent Program Search (`mlx/latent_search.py`)

Given an I/O spec `cases` at inference time:

1. Compute initial latent mean $\mu_0 = \text{SpecEncoder}(\text{cases}) \in \mathbb{R}^{256}$, $\sigma_0 = 0.85$.
2. Sample $N = 96$ latent vectors $z_i \sim \mathcal{N}(\mu_t, \sigma_t^2)$, decode all 96 in one batched MLX GPU pass under `StackMaskState`, and evaluate unique candidate programs in one `serve-oracle` batch.
3. Rank by `(execute_rate, -mean_log1p_error)`, keep top `elite_k = 12`, update $(\mu, \sigma)$, and stop immediately when `execute_rate == 1.0`.

---

## 4. Phase 2 Upgrades: Set-Transformer `SpecEncoderV2`, `NeuralExecutionSurrogate`, SMC & Hybrid Search

- **`SpecEncoderV2` (`spec_encoder_v2`, [`mlx/model.py`](../mlx/model.py) & [`crates/vc-bridge/src/encoder.rs`](../crates/vc-bridge/src/encoder.rs)):** Replaces DeepSets mean+max pooling with a 2-layer permutation-invariant Set-Transformer over I/O pairs + attention pooling, jumping 1-shot validation accuracy from `16/659` (`0.3057`) to **`146/659` (`0.6259`)** and 150-task held-out exact accuracy from `6/150` (`31.4%`) to **`50/150` (`68.42%`)**.
- **SMC Particle Decoding (`decode_smc_masked` / `decode_tokens_smc`):** Reweights $N=32$ parallel masked trajectories by the exact unmasked-vs-proposal log-probability ratio with systematic resampling when $\text{ESS} < N/2$, reaching **`109/150` (`89.50%`)** exact unseen solves with zero CEM iterations.
- **Differentiable Execution Surrogate $E_\phi(z, x)$ + Hybrid Search (`mlx/hybrid_search.py`):** Predicts signed-log scalar outputs and 10 bit/sign logits directly from $(z, \text{args})$. Running 20–24 LPN-style Adam gradient steps on $z$ before SMC + CEM cuts mean oracle evaluations by **41%** (`81.4 → 47.8` evals on 150 unseen tasks, solving `94/150` before CEM even starts).
- **Latent Search & Closed-Loop Execution:** [`crates/vc-manifold/src/ops/synth.rs`](../crates/vc-manifold/src/ops/synth.rs) combines neural SMC + Norm-Layer WSS draws, `intact_jump_v1` trajectory jumps, residual closed-loop feedback from failing Wasmtime traces, and SMT counterexample-guided synthesis.

## 5. MLX 0.32+ Training & Optimization Stack

All active trainers (`train_direct_decoder.py`, `train_direct_v3_and_in_llm_feedback.py`, `train_latent_channel.py`, `train_in_latent_feedback.py`, `train_contextual_adapter.py`) use Apple Silicon Metal optimizations benchmarked in [`mlx/bench_mlx_optimizations.py`](../mlx/bench_mlx_optimizations.py) ([`mlx_optimizations_v610_results.json`](../benchmarks/results/mlx_optimizations_v610_results.json)):

- **Packed `.safetensors` Sequence Caches (`save_packed_sequence_cache` / `load_packed_sequence_cache`):** Replaces 24,000-key `.npz` zip archives with contiguous offset-indexed `.safetensors` loaded via zero-copy `np.array(..., copy=False)` views (**`22.33x` faster loads**: `140.86 ms -> 6.31 ms` across 2,000 sequences, **`1.84x` faster saves**, `0.0` diff).
- **Fused SDPA (`mx.fast.scaled_dot_product_attention`):** Used natively across `DirectLatentWasmDecoderMLX` (`mask="causal"`, `7.3e-6` fixture parity), `LatentResamplerMLX`, and GQA `QwenMidLoraBlocks` (eliminating `mx.repeat` copies).
- **Vectorized Compiled Stage B + `mx.async_eval`:** Replaces Python list slicing inside `loss_fn` with `_inject_h8_batch_vec`, compiles the joint `fb_proj` + `QwenMidLoraBlocks` + frozen `DirectLatentWasmDecoderMLX` step (`1.29x` faster: `72.20 ms -> 55.92 ms/step` at `B=32, d=1536`, `5.2e-5` loss diff), and overlaps CPU batch packing with Metal GPU execution via `mx.async_eval`.
- **GPU Validation Counts & Selective Extraction:** Evaluates teacher-forced token/sig accuracy directly on GPU with 3 scalar transfers per batch, and adds optional `max_layer` partial loading + `ensure_full_weights()` on `Qwen25CoderExtractor`.

---

## 6. Verifying Parity, Controlled Baselines & Model Scaling

- **Controlled 5-Arm Baselines (`mlx/eval_controlled_text_baselines_v7.py`, [`controlled_text_baselines_v7_results.json`](../benchmarks/results/controlled_text_baselines_v7_results.json)):** Benchmarks `Raw 1.5B Python`, `LoRA-Python` (layers 14..27, `9,490` scalar/loop pairs), `LoRA-Wasm Unconstrained` (`14,692` pairs), `LoRA-Wasm Grammar-Constrained` (`MaskOracle` BPE Trie), and live warm `DirectLatentWasmDecoder v3` on `PromptLatentBench_v1`, `OrderSensitivity`, `SliceBench_v1`, and `CompositionalBench_v1`. `Direct v3` solves `32/40` (`22.79 ms` median, `0` tokens) vs Grammar-Constrained `LoRA-Wasm` `30/40` (`146.21 ms` median, `53.85` BPE tokens) while full 28-layer LoRA-Wasm leads `Slice`/`Comp` (`12/16`, `16/20`).
- **7B Backbone Scaling & Flagship `128`-Token Stack (`mlx/train_direct_7b_scaling.py`, `mlx/train_flagship_7b.py`, [`qwen7b_scaling_v7_results.json`](../benchmarks/results/qwen7b_scaling_v7_results.json), [`flagship_7b_v8_results.json`](../benchmarks/results/flagship_7b_v8_results.json)):** Scales `Qwen25CoderExtractor` (with `drop_upper_layers`, generalized `act_dtype` LoRA, and untied `lm_head_logits`) + `DirectLatentWasmDecoder` (`d_in = 3584`, `vocab_size = 105`, `max_seq_len = 128`, `max_control_depth = 6`) to `Qwen2.5-Coder-7B-Instruct-4bit`. Stage 2 Mid-LoRA (`layers 10..14`) hits `17/20` (`85%`) `OrderSensitivity`, `12/16` (`75%`) `SliceBench_v1`, `13/20` (`65%`) `Comp` (`15/20` Stage-1), `31/40` fast (`27.98 ms`) / `32/40` thorough `PLB`, and Stage 3 In-LLM Turn-2 hits `33/40` (`82.5%`, `4.72 ms`) pure-neural / `37/40` (`92.5%`) closed-loop (`24/160` -> `33/160` on external `AlgoBench_v1`, with OOD multi-loop `long_gt_48 = 0/23` Turn-1 motivating real Rust/C->Wasm distillation).

- **Flagship `7B v9` (`#![no_std]` Rust->Wasm Distillation + Consensus Fixes, [`distill_rust_wasm_corpus.py`](../mlx/distill_rust_wasm_corpus.py), [`flagship_7b_v9_results.json`](../benchmarks/results/flagship_7b_v9_results.json)):** Compiles real `#![no_std]` Rust functions with `rustc -C opt-level=z -C link-arg=-zstack-size=4096` and lifts/canonicalizes them through `vc-lower-wasm`, `MaskOracle`, and Wasmtime equivalence checks (`87.9%` yield -> `706` leak-free distilled rows), paired with safe bounded loop/slice consensus probes & parsimony in `vc-manifold`. Promoted Stage-1 (`frozen H_14`) + Stage-3 Turn-2 (`models-v7.0.0`) achieves `31/40` fast (`26.54 ms`) / `40/40` (`100%`) Turn-2 closed (`n=4`) `PLB`, `16/20` `OrderSensitivity`, `14/20` `Comp`, `6/16` `Slice`, and `30/160` T1 -> `34/160` pure T2 (`+6`) -> `46/160` (`28.75%`) T2 closed on `AlgoBench_v1`, with `< 1e-3` Rust CPU parity.
- **Flagship `7B v10` (`8L d=384` Scale-Up + `4,425`-Row Twin Corpus + Stage 1.5 Wasmtime GRPO RL Ablation, [`flagship_7b_v10_results.json`](../benchmarks/results/flagship_7b_v10_results.json)):** Scaled `DirectLatentWasmDecoder` to `d_model=384, n_layers=8, n_heads=6, d_ff=1280` (`37.96 MB` f16, zero Rust decoder edits needed), expanded `distill_rust_wasm_corpus.py` to **`4,425` verified leak-free rows** (`972` `long>48`, `2,023` `with_helpers`, `463` `with_imports`, `162` single-mem `(2,0)`, `12` Wasmtime twin cases/row -> `2,332` standalone + `2,093` comp DAG across `20,568` prompts), and exposed KV-cached un-deduplicated candidate sampling via `manifold latent-server` `"rollout"` (`LatentSession.rollout`). Promoted Stage 1 (`models-v8.0.0`, `< 1e-3` Rust parity) beats `v9` overall (`(101, 0, 51, 96, 32)` vs `(97, 0, 58, 93, 31)`), setting new bests on **`PLB_40` (`32/40` fast zero-shot at `44.68 ms`, `33/40` T2 pure, `40/40` T2 closed)**, **`OrderSensitivity` (`16/20` fast / `18/20` thorough)**, **`SliceBench_v1` (`9/16` fast / `10/16` thorough, +67%)**, and **`CompositionalBench_v1` (`14/20` fast / `15/20` thorough)** while cracking the first `AlgoBench_v1` **`compositional_dag = 1/20`** (`26/160` T1 / `30/160` T2 pure / `39/160` T2 closed, `100%` valid). In the Stage 1.5 RL ablation (`3` rounds × `360` prompts × `G=8`), `Order` fast rose to `18/20` while `cand_exact` drifted `0.9149 -> 0.6976` (`PLB=27/40`, `Algo=8/160`) because `LatentSession.rollout` sampled masked Gumbel trajectories while MLX GRPO computed unmasked full-vocab log-probabilities; the non-regression gate cleanly retained Stage 1 CE.
- **Rust Batched-GEMM Decoding & Exact-Masked `7B v11` RL ([`direct_decoder.rs`](../crates/vc-bridge/src/direct_decoder.rs), [`transformer.rs`](../crates/vc-bridge/src/transformer.rs), [`gen_ood_rl_specs.py`](../mlx/gen_ood_rl_specs.py), [`flagship_7b_v11_results.json`](../benchmarks/results/flagship_7b_v11_results.json)):** Added `#![forbid(unsafe_code)]` 4-row unrolled `Linear::forward_into`, `8/4/2/1`-tiled `Linear::forward_batch_into`, and batched active-particle decoding (`decode_candidates_with_masks_from_encoded`) in `vc-bridge`, cutting `7B` (`8L d=384`, `models-v8.0.0`) `PLB_40` median latency **`44.68 ms -> 23.14 ms` (`1.93x`)** fast (`20.72 ms` solo) and **`308.67 ms -> 121.14 ms` (`2.55x`)** thorough MCTS. Exported per-step `[u32; 4]` bitmasks via `LatentSession.rollout(..., include_masks=True)` and verified exact Rust-vs-MLX Stage 1.5 RL masked log-prob parity (**`max_diff = 0.007576`**, `mean_diff = 0.00045` over `2,144` trajectories). Generating `2,036` leak-free 12-case Wasmtime twin specs (`606` `long>48`, `0` rejected) and running `4` masked GRPO+ReST-EM rounds climbed cleanly (`mean_reward 0.278 -> 0.389`, `cand_exact 17.7% -> 27.2%`, `401` ReST-EM hits), boosting `PLB_40` to **`34/40` (`85%`)**, `Disambiguation` to **`10/10` (`100%`)**, and `SliceBench_v1` `thorough` to **`12/16` (`75%`)**, while `AlgoBench_v1` dipped `26 -> 23/160` (`long_gt_48 = 0/23` due to zero pass@8 bootstrap hits on `multi_loop_long`), so the strict promotion gate retained `models-v8.0.0` (`v10`) — confirming that closing `>48`-token multi-loop gaps requires supervised trajectory distillation / DAgger before online RL refinement.
- **Structured Macro-IR, Real MBPP Distillation & Native `120`-Token Wasm Head (`7B v12`, [`macro_ir_codec.py`](../mlx/macro_ir_codec.py), [`probe_flagship_7b_diagnostics.py`](../mlx/probe_flagship_7b_diagnostics.py), [`distill_real_algorithms.py`](../mlx/distill_real_algorithms.py), [`train_native_wasm_head_7b.py`](../mlx/train_native_wasm_head_7b.py), [`train_cloud_torch.py`](../mlx/train_cloud_torch.py), [`flagship_7b_diagnostic_probe_v12.json`](../benchmarks/results/flagship_7b_diagnostic_probe_v12.json), [`flagship_7b_v12_results.json`](../benchmarks/results/flagship_7b_v12_results.json)):**
  - **Track 1 (Macro-IR `120`-tok):** Extended `TypedToken` with 15 lossless loop/slice/accumulator macro tokens (`160/160` exact Wasmtime parity on `AlgoBench_v1`, `24.0 -> 17.5` mean tokens, `slice_i32_i64_algo 38.8 -> 22.3`, `long_gt_48 52.6 -> 39.7`, backward-compatible with `85/93/97/105`).
  - **Track 2 (Diagnostic Probe, `T=24`):** Measured 7B 4-bit prefill latencies **`layer_14 = 8.96 ms`, `layer_22 = 13.99 ms`, `layer_28 = 18.37 ms`**; `H_22` and `Fused(14,28)` outperformed `H_14` on Macro-IR (`PLB 0.4262 / 0.4430` vs `0.3591`; `Algo 0.3042 / 0.3074` vs `0.2636`). *(Caveat: the `v10_algobench_autopsy` section recorded `mean_pred_len: 0.0` because `lat.synth` omitted top-level `"tokens"`, so its `loop_idiom_or_len_mismatch: 106` bucket overcounts non-zero-length misses; only `exact_pass: 25` and short-kernel mismatch counts are reliable.)*
  - **Track 3 (Real MBPP/Rust Distillation):** Synthesized **`6,497` verified leak-free `120`-token Macro-IR rows** (`27.3 -> 18.3` mean tokens, `0` fallbacks, `2` leaks dropped), including `36` real MBPP tasks generated by unmodified 28L 7B -> `rustc wasm32` -> Wasmtime (`220` prompts -> `144` parsed Rust -> `79` compiled -> `38` verified).
  - **Track 4 (Native `120`-Token Head + Speculative Decoding + Cloud PyTorch Trainer):** One frozen `H_20` extraction (`layers 0..19`) feeds both an 18-epoch companion `8L d=384` Macro-IR Rust drafter (`val_tok = 0.8148`, peak `0.8204`) and `QwenNativeWasmHeadMLX` (`layers 20..27` + rank-16 attention LoRA + `wasm_emb`/`sig_emb`/`wasm_head`, trained in `bfloat16` to eliminate `fp16` backward gradient overflow + diagonal self-attention on left-padded query rows). In just **3 SFT epochs (`13,595` balanced rows, `0` RL/feedback, `val_tok = 0.8213`)**, speculative latent decoding achieved **`40/40` (`100%`) exact greedy parity** against standalone KV-cached decoding, set a new all-time high on **`CompositionalBench_v1` (`16/20` vs `v10`'s `15/20`)**, tied **`OrderSensitivity_20` (`14/20`, `37.08 ms`, `accept = 0.67`)**, scored **`30/40` `PLB_40` (`50.18 ms`, `accept = 0.33`)**, and scored **`23/160` `AlgoBench_v1` (`185.52 ms` — `10.3x` faster than `v10` thorough `1905.34 ms`; `mbpp_bitwise 7/20` vs `v10`'s `3/20`, `compositional_dag 2/20` vs `1/20`)**. Because `slice_byte_scan` (`0/20` vs `4/20`), `SliceBench_v1` (`8/16` vs `10/16`), and `long_gt_48` (`0/23`) trailed with only 3 SFT epochs (`v12_total = 91` vs `v10_total = 101`, standalone Macro-IR drafter `80` fast / `78` thorough), the strict gate retained `models-v8.0.0` (`v10`). [`mlx/train_cloud_torch.py`](../mlx/train_cloud_torch.py) mirrors the exact `.safetensors` schema in `bf16` PyTorch/CUDA (`Qwen2.5-Coder` / `Llama-3` / `Gemma-3`) for full-corpus + RL cloud runs (`v13`).
- **Cloud `Qwen3-14B` Scaling, `32B` Rust Distillation & Online Execution-Verified GRPO (`v13`/`v14`, [`hf_distill_32b.py`](../mlx/hf_distill_32b.py), [`prep_v13_datasets.py`](../mlx/prep_v13_datasets.py), [`prep_v14_rl_dataset.py`](../mlx/prep_v14_rl_dataset.py), [`train_grpo_cloud_torch.py`](../mlx/train_grpo_cloud_torch.py), [`flagship_qwen3_14b_v13_results.json`](../benchmarks/results/flagship_qwen3_14b_v13_results.json), [`flagship_qwen3_14b_v14_grpo_results.json`](../benchmarks/results/flagship_qwen3_14b_v14_grpo_results.json)):**
  - Extended `MlxQwenResidualBackend`, `Qwen25CoderExtractor`, `QwenNativeWasmHeadMLX`, and `train_cloud_torch.py` to support `Qwen3` (`q_norm`/`k_norm`, explicit `head_dim`, `bfloat16` `H_split` caching) and all-7-projection (`q/k/v/o/gate/up/down`) LoRA (`lora_targets` metadata).
  - Distilled `1,792` leak-free prompts with `Qwen2.5-Coder-32B-Instruct` on HF `rtx-pro-6000` (`4,557` unique Rust candidates -> `1,823` compiled -> `565` Wasmtime-verified Macro-IR rows, `0` fallbacks, `0` leaks) and merged into `27,027` rows (`21,178` unique prompts). Training `Qwen/Qwen3-14B` (`layer_split=32/40`, rank-32 all-7-proj LoRA, `26.96M` trainable params, `14` epochs, `val_tok=0.8164`) and evaluating locally on 4-bit `mlx-community/Qwen3-14B-4bit` (`256/256` valid Wasm) reached **`94/256` greedy** (`PLB 33/40` `54.23 ms`, `Ord 14/20`, `Slice 9/16`, `Comp 14/20`, `Algo 24/160`) and a new all-time high **`119/256` shared-KV Best-of-8** (`PLB 34/40`, `Ord 16/20`, `Slice 12/16`, `Comp 19/20`, `Algo 38/160`).
  - Built a Debian Bookworm Linux `manifold 6.0.0` binary on HF `cpu-upgrade` and ran Wasmtime-in-the-loop online GRPO (`train_grpo_cloud_torch.py`, `0.00e+00` native parity / `2.38e-07` KV parity, exact analytical masked KL to frozen SFT reference + hard-task SFT anchor) across `500` steps (`32,000` rollouts): held-out `rl_val` jumped **`90.0% -> 94.0%` (`180 -> 188/200`)**, local greedy climbed **`94 -> 96/256`** (`PLB 33/40` at `45.76 ms`, `Slice 11/16`, `Comp 15/20`, `Algo 23/160`), and Best-of-8 reached **`117/256`** (`Ord 19/20`, `Slice 13/16`, `PLB typed_f32 8/8`). Failure analysis showed `v14_rl_train` overlapped `v13` SFT (`92.5–98.4%` rollout pass) and exposed synthetic prompt biases (`i32_shl`, missing `i32_store8_0`/`i32_rem_u`, nested-loop stack-depth spirals), motivating `v15`.
- **Clean-Idiom `Qwen3-14B` Breakthrough (`v15`, [`prep_v15_corpus.py`](../mlx/prep_v15_corpus.py), [`flagship_qwen3_14b_v15_sft_results.json`](../benchmarks/results/flagship_qwen3_14b_v15_sft_results.json)):**
  - Verified `4,303/4,391` clean-idiom Macro-IR tasks across 8 diagnosed failure families (`rem_div_mod: 807`, `clean_cmp_order_select: 807`, `clean_comp_helpers_imports: 638`, `nested_and_multiphase_long: 510`, `poly_align_bitwise: 499`, `clean_iter_loops: 357`, `slice_scans_u8_i32_i64: 347`, `byte_word_mutate_read: 338`; `79` token + `2` prompt leaks blocked). Downsampled noisy `tight_canonical` (`5,644 -> 1,975`) into `30,091` leak-free SFT rows (`22,035` unique prompts, `2,960` `raw_len > 48`) and partitioned `1,066` strictly token-disjoint hard-OOD RL rows + `189` unseen `rl_val` rows.
  - Training `Qwen/Qwen3-14B` (`10` ep, `rtx-pro-6000`, `21m 25s`) set a new validation best (`val_tok = 0.8350`, `val_nll = 0.8269`). Local 4-bit `mlx-community/Qwen3-14B-4bit` evaluation (`256/256` valid Wasm, `0` code tokens) jumped to **`116/256` single-shot greedy** (`+22` vs `v13`, `+15` vs `v10` thorough `101/256`; `PLB 31/40` `49.71 ms`, `Ord 18/20`, `Slice 9/16`, `Comp 17/20`, `Algo 41/160` at `125.15 ms`, `mbpp_i32_math 13/20`, first **`long_gt_48 1/23`**) and **`130/256` shared-KV Best-of-8** (`+11` vs `v13`, `+29` vs `v10`; `PLB 33/40`, `Ord 19/20`, `Slice 13/16` w/ **`byte_slice_mutate 4/4`**, `Comp 19/20`, `Algo 46/160`). Stage 2 GRPO (`--spiral-penalty 0.25`, `--skip-all-pass-retries 2`) hit `187/189` (`98.94%`) zero-shot on unseen `v15_rl_val` at step 0 (`rollout_pass` climbed `0.932 -> 0.998`), cleanly keeping `best_step=0` (`v15` SFT).
- **Metal Buffer Tuning & `shapeless=True` Guard ([`bench_mlx_buffer_tuning.py`](../mlx/bench_mlx_buffer_tuning.py), [`mlx_buffer_tuning_v81_results.json`](../benchmarks/results/mlx_buffer_tuning_v81_results.json)):** Swept `(MLX_MAX_OPS_PER_BUFFER, MLX_MAX_MB_PER_BUFFER)` across single-pass `7B` 14-layer prefill (`1.0019x` best delta at `12.282 ms` vs default `12.305 ms`, `0.0` diff, keeping MLX defaults and exposing opt-in `configure_mlx_metal_env()`), and pinned `head_dim >= 64` for compiled causal SDPA in [`test_mlx_assumptions.py`](../sdk/python/tests/test_mlx_assumptions.py).

```bash
mlx/.venv/bin/python mlx/eval_typed_v1.py --suite benchmarks/typed_bench_v2/suite.json --raw-dir mlx/data/typed_eval_raw_v3
mlx/.venv/bin/python mlx/train_latent_channel.py --binary target/release/manifold
mlx/.venv/bin/python mlx/bench_mlx_optimizations.py --binary target/release/manifold
mlx/.venv/bin/python mlx/bench_mlx_buffer_tuning.py --model-dir /path/to/qwen25-coder-7b
mlx/.venv/bin/python mlx/distill_rust_wasm_corpus.py --self-distill-7b
mlx/.venv/bin/python mlx/eval_controlled_text_baselines_v7.py --steps 800
mlx/.venv/bin/python mlx/build_algo_bench_v1.py
mlx/.venv/bin/python mlx/train_flagship_7b.py --distilled-corpus distilled_rust_wasm_corpus.jsonl
```
