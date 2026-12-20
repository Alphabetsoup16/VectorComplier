<div align="center">

![VectorCompiler v6.0.0 Hero Banner](docs/assets/hero-banner.svg)

[![CI](https://github.com/Alphabetsoup16/VectorComplier/actions/workflows/ci.yml/badge.svg)](https://github.com/Alphabetsoup16/VectorComplier/actions/workflows/ci.yml)
[![Rust](https://img.shields.io/badge/Rust-1.97%2B-orange?logo=rust)](rust-toolchain.toml)
[![Apple MLX](https://img.shields.io/badge/Apple%20Silicon-MLX%20%2B%20Safetensors-blue?logo=apple)](mlx/)
[![License](https://img.shields.io/badge/license-Apache--2.0-green.svg)](LICENSE)

**Local-LLM-first latent Wasm compiler — turning continuous LLM hidden states into 100% valid, Z3-proven WebAssembly Components without generating source code text.**

[`manifold` CLI & MCP](docs/MANIFOLD_MCP.md) · [**Executable Head Spec (`v30`)**](docs/EXECUTABLE_HEAD_SPEC.md) · [**Benchmark Card (`v30`)**](docs/BENCHMARK_CARD_V30.md) · [Local LLM Runtime](docs/LOCAL_LLM_RUNTIME.md) · [`vectorc` Toolchain](crates/vc-cli/README.md) · [Python SDK](sdk/python/README.md) · [Architecture](docs/ARCHITECTURE.md)

</div>

---

## Why VectorCompiler?

Traditional AI coding loops force a neural network to dump rich continuous hidden states into verbose Python or Rust text, parse it back into an AST, and run untrusted code in containers. **VectorCompiler eliminates the text roundtrip — starting with local open-weight models today, and designed as a drop-in compiler sidecar for frontier inference engines:**

- **Local-LLM-First Live Runtime & Hybrid Router ([`docs/LOCAL_LLM_RUNTIME.md`](docs/LOCAL_LLM_RUNTIME.md)):** Run `python -m vectorcompiler.server` (`Anthropic /v1/messages` JSON/SSE + `OpenAI /v1/chat/completions` + `/v1/latent/compile`), `LocalLatentRuntime`, or one-command `manifold launch <claude|codex|hermes|aider|openai>` (`vectorcompiler-launch`) with `--route-mode hybrid --upstream-url ...` routing chat/repo/`tool_use` turns upstream (`X-VectorCompiler-Route: upstream`) while compiling pure compute kernels in latent space (`X-VectorCompiler-Route: latent`, `0` completion tokens) with fail-closed `upstream_fallback`, automatic `7B` vs `1.5B` checkpoint discovery, selective half-model loading (`50–62.5%` RAM saved), single-thread pinned MLX Metal runtime (`11.8–15.2 ms` on `7B`), live Turn-2 soft-token refinement, and single-pass cached Rust decoding.
- **Direct Latent Compilation (`128`-token / `105`-vocab Grammar) + True In-LLM Turn-2 (`7B v10`):** `DirectLatentWasmDecoder` (`d_model=384`, `8L`, `6H`, `d_ff=1280`, `~37.96 MB` f16, `models-v8.0.0`) cross-attends directly over variable-length `H_14` (`T × 3584`) into a **`105`-token / `128`-step** stack/type/memory-masked WebAssembly grammar using `8/4/2/1`-tiled pure-Rust batched GEMM decoding (**`23.14 ms`** fast / **`121.14 ms`** thorough `PLB` median — **`1.93x` / `2.55x`** faster) — **`7B v10`** hits **`32/40` (`80.0%`) fast `PLB`**, **`33/40` Turn-2 pure (`4.65 ms`)**, and **`40/40` (`100.0%`)** Turn-2 closed-loop (`n=4`, vs `Raw 7B Python` `30/40` T1 / `32/40` T2 at `207.24 ms`), **`18/20` (`90%`) `OrderSensitivity`** (`16/20` fast), **`15/20` (`75%`) `CompositionalBench_v1`** (`14/20` fast), **`10/16` (`62.5%`) `SliceBench_v1`** (`+67%` vs `v9`'s `6/16`), and **`26/160` T1 / `30/160` pure T2 / `39/160` T2 closed-loop** on external `AlgoBench_v1` (first `compositional_dag 1/20`), with **`100%` valid Wasm**.
- **Guaranteed Valid & Live Canonical-ABI Execution ([`docs/THREAT_MODEL.md`](docs/THREAT_MODEL.md)):** `TypedStackMaskState` enforces stack types, control frames, bounded linear memory slices, and helper DAGs (`100.0%` valid Wasm); **`CompiledComponent`** executes emitted `.component.wasm` (`cabi_realloc` + `list<T>`/`string`) live in Wasmtime alongside `egg` optimization, full-domain **Z3 SMT**, explicit `verdict_assumptions` (TCB tier, foreign `host_import_axioms`, fuel/memory bounds, anti-gaming checks), and signed **`DSSEv1` Ed25519** receipts — all in **`#![forbid(unsafe_code)]`** Rust.
- **Lazy Human Audit + Publish Roadmap ([Issue #8](https://github.com/Alphabetsoup16/VectorComplier/issues/8) & [`SKILL.md`](skills/vectorcompiler/SKILL.md)):** Render any module to `rust`, `python`, `c`, or `expr` *only* when a human wants to read it, while [`docs/ROADMAP.md`](docs/ROADMAP.md) and [Issue #8](https://github.com/Alphabetsoup16/VectorComplier/issues/8) track `7B+`/cross-family scaling, exact-masked RL (`v11`, `0.0076` max Rust/MLX log-prob parity diff), multi-loop Wasm supervision, and `vLLM` / `SGLang` / `llama.cpp` serving hooks.

![Latent Compilation vs Text Codegen](docs/assets/latent-vs-text.svg)

---

## Headline Verified Benchmarks (`v6.0.0`)

![VectorCompiler v6.0.0 Benchmark Results](docs/assets/benchmark-results.svg)

| Benchmark | Result | What It Proves | Report |
|---|---:|---|---|
| **In-LLM 1.5B Turn-2 (`H_10` Soft Tokens, 0 search)** | **33 / 40 (82.5%)** | In-LLM soft-token retry beats **`1.5B` 2-turn Python text (`24/40`, `25.23` tok)** by **+22.5 pp** with **`0` code tokens** (`2.66 ms` overhead); **`38/40` (`95%`)** closed-loop | [`direct_v3_and_in_llm_feedback_v600_results.json`](benchmarks/results/direct_v3_and_in_llm_feedback_v600_results.json) |
| **Direct Latent v3 Zero-Shot (`PromptLatentBench_v1`)** | **32 / 40 (80.0%)** | `fast`: **`50.39 ms`** median (`+2` vs `v5.0.0`), **`14/20` (`70%`) `OrderSensitivity`**, `100%` valid Wasm, `0` code tokens (`31/40` thorough; `39/40` pure-Rust closed-loop in `v5.0.0`) | [`direct_v3_and_in_llm_feedback_v600_results.json`](benchmarks/results/direct_v3_and_in_llm_feedback_v600_results.json) |
| **Zero-Shot Compositional (`Direct v3` + Hybrid `v3`)** | **9 / 20 · 14 / 20** | **`9/20` (`45.0%`) zero-shot neural** (`9x` `v5.0.0`'s `1/20` after 2,292+ scaled rows); **`14/20` (`70%`)** hybrid (`typed_decoder_v3`) | [`direct_v3_and_in_llm_feedback_v600_results.json`](benchmarks/results/direct_v3_and_in_llm_feedback_v600_results.json) |
| **Byte/i64 Slices & Live Wasmtime Component ABI (`16`)** | **16 / 16 (100.0%)** | `97`-token slices, fail-closed `expect_memory_hex`, `emit_wit`, & **live Wasmtime `CompiledComponent`** Canonical-ABI execution (`cabi_realloc` + `list<u8>`/`list<s64>`/`string`) | [`slice_bench_v1/suite.json`](benchmarks/slice_bench_v1/suite.json) |
| **`Macro-IR v3` Arena Heap (`ArenaBench_v1`, 12 tasks + 4 Z3)** | **12 / 12 · 4 / 4 Z3** | Gated `127`-token bump arena (`4092` cursor / `4096` base, `8`-byte align, `allow_arena: false` keeps `v12–v18` `120`-vocab intact), `read_memory_offset="result"`, **`4/4` full-domain Z3 `QF_ABV` proofs (`0.03s`)**, & live `CompiledComponent` `cabi_realloc` + `arena_alloc` interop (`0.13s`) | [`arena_bench_v1_results.json`](benchmarks/results/arena_bench_v1_results.json) |
| **Hierarchical Multi-Function Planner (`ModuleBench_v1`, `v22`)** | **12 / 12 (`173` instrs)** | Wavefront-parallel `ModulePlan` (`plan_module`, `std::thread::scope`, `HierarchicalLatentPlanner`, `0.553s`): breaks single-function `128`-tok cap (`173` instrs, 5 helpers), live `v21` arena interop (`read_memory_offset="result"`), out-of-order `call_local` remap, Z3-proven leaves, live `CompiledComponent`, & 3/3 fail-closed rejections | [`module_bench_v1_results.json`](benchmarks/results/module_bench_v1_results.json) |
| **WASI Component Apps (`WasiAppsBench_v1`, `v23`)** | **8 / 8 · 25 / 25 ABI** | Live Canonical-ABI Wasmtime apps (`json-token-count`, `csv-field-count`, dual-`string` `glob-prefix-match`, `fnv1a-checksum`, `adler32-checksum`, `ascii-hex-parse`, dual-`list<s64>` `tabular-i64-dot`, `v22` `multifunc-ast-bracket-balance`) in `334.64 ms`, `Rust`/`Python`/`TypeScript`/`Go` host bindings, `run_component`, & `2/2` fail-closed rejections | [`wasi_apps_bench_v1_results.json`](benchmarks/results/wasi_apps_bench_v1_results.json) |
| **Formal Safety Certificates (`CertBench_v1`, `v24`)** | **10 / 10 · 13 Z3 + DSSE** | Full-domain Z3 `QF_BV` contract prover (`non_negative`, `idempotent`, `output_range`, `functional_equivalence`, incl. `v22` `call_local`) + `v23` `.component.wasm` attestation + **`2` Z3 refutations w/ concrete counterexamples** + **`3/3` fail-closed `DSSEv1` Ed25519 tamper checks** (`199.06 ms`) | [`cert_bench_v1_results.json`](benchmarks/results/cert_bench_v1_results.json) |
| **Native Engine Tap (`EngineTapBench_v1`, `v25`)** | **1.38x KV · `0.999995` cos** | Live `Qwen3-14B-4bit` (`layers 0..32`, `d=5120`) LRU prefix KV-cache tap (**`1.32x–1.46x`**, `57.34 → 39.24 ms`, `0.36s` load) + `latent_bin_v1` `bf16`/`f16`/`f32` `T≤256` (**`f16 1.08 ms` / `f32 0.76 ms`** at `[96,5120]`) + `vLLM`/`SGLang` prefill-only hooks | [`engine_tap_bench_v1_results.json`](benchmarks/results/engine_tap_bench_v1_results.json) |
| **Wasm SIMD `v128` + Metal/WGSL (`SimdGpuBench_v1`, `v27`)** | **4.01x Fuel · 8/8 Metal** | Auto-vectorized `v128` (`8/8` kernels, `0..1024` edge lengths, `2/2` overlap aliasing guards, **`f32_relu 5.11x`**) + `8/8` WGSL + **`8/8` live Apple Silicon Metal GPU** at `64K` (`0.149–0.407 ms`, `0.00` `i32` / `≤6.10e-5` `f32` diff) | [`simd_gpu_bench_v1_results.json`](benchmarks/results/simd_gpu_bench_v1_results.json) |
| **Async `REINFORCE-K` Flywheel (`Qwen3-14B`, `v26`)** | **159/256 `FLEx` · 160 T2 · `0.1621` NLL** | Real 4-bit serving rollouts (`153` mixed groups, `1,280` trajs, `$0`) decoupled from `bf16` cloud learner via [`reinforce_k.py`](sdk/python/vectorcompiler/reinforce_k.py) (`RLOO` + asymmetric Dual-Clip + `TIS`, `986s`): **`rl_val_pass=0.1067 (16/150)`**, **`sft_val_nll=0.1621`** (beats `v17_sft` & `v17_grpo`!), local 4-bit **`138/256` greedy (`Ord 20/20`) / `159/256` `FLEx-Bo8` (`Algo 70/160`, `+2` vs SFT, `+3` vs GRPO) / `160/256` T2**, `100%` valid, `40/40` parity | [`flagship_qwen3_14b_v26_reinforce_k_results.json`](benchmarks/results/flagship_qwen3_14b_v26_reinforce_k_results.json) |
| **Interleaved Latent Gate (`InterleavedBench_v1`, `v28`)** | **20/20 Adv · `0.09 ms` · 8/8 E2E** | [`latent_gate.py`](sdk/python/vectorcompiler/latent_gate.py) single-pass `H_32` decision gate (`Qwen3-14B-4bit`, `layers 0..40`, `0.43s` load): **`60/60` (`F1=1.0000`)** vs regex `46/60`, **`20/20` vs `6/20` regex-adversarial**, **`0.0918 ms`** median, **`12/12` `CandidateRerankerHead` (`0.0264 ms`)**, & **`8/8` live `layers 0..32 → gate → Wasmtime (0.783 ms) → ResultResidualProjector → layers 32..40`** (`0` code tok, `0.0` bypass diff) | [`interleaved_bench_v1_results.json`](benchmarks/results/interleaved_bench_v1_results.json) |
| **Aligned Interleaved Readout (`v29`, `Qwen3-14B-4bit`)** | **20/20 · 10/10 · 6/6** | `AlignedResultProjector` (`vc_aligned_result_projector_v2`, `4.04M` params, `15.42 MB` F32, `rt_diff=0.0`, `ep=5 mean_ce=0.0010` via `0.3s` prototype warm-start, `$0`): **`20/20` exact verbatim** multi-digit Wasmtime readout vs **`0/20` baseline** (`0.765 ms` Wasmtime, `0` code tok), **`10/10` opaque counterfactual switches**, **`6/6` `0.0`-diff bypass** | [`interleaved_readout_v29_results.json`](benchmarks/results/interleaved_readout_v29_results.json) |
| **Universal Executable Head (`v30`, Eras 1–4 Complete)** | **`0.36%` Qwen3 · `0.30%` Llama** | Formal [`executable_head_spec_v1`](schemas/executable_head_spec_v1.schema.json) (`attach_executable_head`, `inspect-head`, `benchmark-card`): **`53.20M` params (`114.44 MB`)** on `Qwen3-14B` (`0.360%`) and **`24.13M` params (`50.05 MB`)** on `Llama-3.1-8B` (`0.301%`), full Eras 1–4 programmatic card | [`BENCHMARK_CARD_V30.md`](docs/BENCHMARK_CARD_V30.md) · [`EXECUTABLE_HEAD_SPEC.md`](docs/EXECUTABLE_HEAD_SPEC.md) |
| **Typed Wasm Synthesis (`TypedBench_v2`, 80 tasks)** | **74 / 80 (92.5%)** | `66/80` (`82.5%`) hidden pass across `i32`/`i64`/`f32`/`loop`/memory, `21/23` Rust kernels, `383.48 ms` mean | [`typed_bench_v2_v190.json`](benchmarks/results/typed_bench_v2_v190.json) |
| **Compositional Multi-Function Wasm (`CompositionalBench_v1`, 20)** | **14 / 20 (70.0%)** | `call_local=8/10`, `call_import=6/10` (`typed_decoder_v3`, `611.53 ms` median); `1/20` zero-shot via `DirectLatentWasmDecoder v2` | [`compositional_bench_v1_results.json`](benchmarks/results/compositional_bench_v1_results.json) |
| **Buggy IR Repair (`RepairBench_v1`, 20 tasks)** | **20 / 20 (100.0%)** | `20/20` hidden pass, **`20/20` Z3-proven**, `9.00 ms` median | [`repair_bench_v1_results.json`](benchmarks/results/repair_bench_v1_results.json) |
| **Offline Rust Crate Certification (`OSS_Crates_v2`, 29)** | **29 / 29 (100.0%)** | `sha2::compress256` (`7,110` instrs), `libm`, `adler2`, `base64`, `crc32fast`, `subtle` (`29/29` Z3 + `DSSEv1`) | [`oss_crates_v2_results.json`](benchmarks/results/oss_crates_v2_results.json) |
| **Controlled Text & Grammar Baselines (`1.5B` Same Corpus)** | **32/40 vs 30/40** | Warm `Direct v3` (`22.79 ms` med, `53.44 ms` p95, `0` tok) beats **Grammar-Constrained `LoRA-Wasm`** (`30/40`, `146.21 ms`, `53.85` BPE tok — **6.4x** faster) & **`LoRA-Python`** (`20/40`) on PLB Turn-1; 28-layer LoRA leads `Slice`/`Comp` (`12/16`, `16/20`) | [`controlled_text_baselines_v7_results.json`](benchmarks/results/controlled_text_baselines_v7_results.json) |
| **Flagship `7B v10` Stack (`d=384, 8L, 128`-tok, `105`-vocab)** | **32/40 T1 · 40/40 T2** | Frozen-`H_14` Stage-1 + In-LLM `7B` Turn-2 (`models-v8.0.0`, `~37.96 MB` f16) hits **`32/40` fast (`23.14 ms` w/ batched GEMM vs `44.68 ms` prior) `PLB`**, **`33/40` (`4.65 ms`)** T2 pure / **`40/40` (`100%`)** T2 closed (`n=4`), **`18/20` (`90%`) `Ord`**, **`15/20` (`75%`) `Comp`**, **`10/16` (`62.5%`) `Slice`** (`+67%` vs `v9`) at `0` code tok vs `Raw 7B Python` `30/40` T1 / `32/40` T2 (`207.24 ms`) | [`flagship_7b_v10_results.json`](benchmarks/results/flagship_7b_v10_results.json) |
| **Batched GEMM + Exact-Masked RL (`7B v11`)** | **2.55x faster · 34/40 PLB** | Pure-Rust `8/4/2/1` tiled GEMM cuts `7B` thorough `PLB` **`308.67 ms -> 121.14 ms` (`2.55x`)**; `[u32; 4]` bitmask export achieves **`0.0076`** max Rust/MLX parity diff across `2,036` OOD twin specs, lifting `PLB` `34/40` (`85%`) & `Slice` `12/16` (`75%`) while `v10` is retained on `AlgoBench` | [`flagship_7b_v11_results.json`](benchmarks/results/flagship_7b_v11_results.json) |
| **Native `120`-Tok Macro-IR Head (`7B v12`, 3 ep SFT)** | **16/20 Comp · 40/40 Parity** | Macro-IR `120`-tok vocab (`1.37x` shorter, `160/160` Wasmtime parity) + `6,497` real MBPP/Rust rows + `QwenNativeWasmHeadMLX` (`layers 20..27` `bf16` LoRA) w/ speculative decoding: **`40/40` exact greedy parity**, **`Comp 16/20`**, **`mbpp_bitwise 7/20` (`2.3x` vs `v10`)**, **`Algo 23/160` in `185.52 ms`** (`10.3x` faster than `v10` thorough); `v10` (`101`) retained over 3-ep `v12` (`91`) | [`flagship_7b_v12_results.json`](benchmarks/results/flagship_7b_v12_results.json) |
| **Cloud `Qwen3-14B` Native Head + Online GRPO (`v13`/`v14`)** | **119/256 Bo8 · 96/256 Greedy** | `Qwen/Qwen3-14B` (`d=5120`, `layer_split=32/40`, all-7-proj rank-32 LoRA) trained on HF `rtx-pro-6000` with `32B`-distilled Rust-Wasm (`27,027` rows) + Linux `manifold` Wasmtime-in-the-loop GRPO (`rl_val 90% -> 94%`), evaluated locally on 4-bit MLX (`256/256` valid Wasm, `0` code tok): **`119/256` Best-of-8 (`v13`: `Comp 19/20`, `Algo 38/160`, `PLB 34/40`)** and **`117/256` Bo8 / `96/256` Greedy (`v14`: `PLB 33/40` at `45.76 ms`, `Slice 11/16` greedy / `13/16` Bo8, `Ord 19/20` Bo8)** | [`flagship_qwen3_14b_v13_results.json`](benchmarks/results/flagship_qwen3_14b_v13_results.json) · [`flagship_qwen3_14b_v14_grpo_results.json`](benchmarks/results/flagship_qwen3_14b_v14_grpo_results.json) |
| **Clean-Idiom `Qwen3-14B` (`v15` SFT)** | **116/256 Greedy · 130/256 Bo8** | `4,303` clean-idiom verified tasks across 8 failure families (`30,091` leak-free rows, `val_tok=0.8350`): **`116/256` greedy** (`Ord 18/20`, `Comp 17/20`, `Algo 41/160` at `125.15 ms`, first `long_gt_48 1/23`), **`130/256` Bo8** (`Slice 13/16` w/ `byte_slice_mutate 4/4`), sealed `ExternalTransfer_40` **`9/40` greedy / `11/40` Bo8** | [`flagship_qwen3_14b_v15_sft_results.json`](benchmarks/results/flagship_qwen3_14b_v15_sft_results.json) |
| **Unified `sig_header_v1` + `<think>` `Qwen3-14B` (`v16.1` SFT & `v16` GRPO)** | **124/256 Greedy · 149/256 T2 · 20/40 Ext** | `[fn(...) loc[...]:...]` header + `4` silent latent `<think>` tokens + dialect-unified `30,843`-row corpus (`val_tok=0.9651`) + free-form `32B` GRPO (`rl_val 7.3%→9.3%`), `100%` valid Wasm, `0` code tok: **`v16.1` SFT `124/256` greedy / `139/256` Bo8** (`Ext 14/17`) · **`v16` GRPO `124/256` greedy / `137/256` Bo8** (`Algo 104.71 ms`, `Ext 15/17`) · **`$0` `FLEx-Bo8` `146/256` (`Ext 20/40`) / Turn-2 `FLEx (8+8)` `149/256` (`Ext 20/40`)** | [`flagship_qwen3_14b_v16_sft_results.json`](benchmarks/results/flagship_qwen3_14b_v16_sft_results.json) · [`flagship_qwen3_14b_v16_grpo_results.json`](benchmarks/results/flagship_qwen3_14b_v16_grpo_results.json) · [`flagship_qwen3_14b_v16_grpo_flex_results.json`](benchmarks/results/flagship_qwen3_14b_v16_grpo_flex_results.json) |
| **`ArtRL` + `FLEx` + `think=8` `Qwen3-14B` (`v17` SFT & GRPO)** | **140/256 Greedy · 162/256 T2 · 24/40 Ext** | Clean `think=8` `sig_header_v1` SFT (`32,664` rows, `val_tok=0.9667`, `0` leaks) + `Qwen3-Coder-30B-A3B` `ArtRL` frontier expansion (`915` OOD + `495` rewrites -> `143` active `1..6/8` tasks) + 2-wave `FLEx`-clipped GRPO (`max_gen_len=128`, `best_step=210`, `rl_val 8.7%→10.0%`) + Rust speculative drafter (`max_enc=96`, **`40/40` exact parity**), `256/256` & `40/40` valid, `0` code tok: **`v17` SFT `140/256` greedy (`PLB 35` `49.06 ms`, `Ord 20/20`, `Ext 18/40`) / `157/256` `FLEx-Bo8` (`Ext 23/40`) / `162/256` Turn-2 `FLEx (8+8)` (`PLB 39/40`, `Ord 20/20`, `Slice 13/16`, `Comp 19/20`, `Algo 71/160`, sealed `Ext 24/40` [`60.0%`])** · **`v17` GRPO `137/256` greedy (`47.92 ms`) / `156/256` `FLEx-Bo8` (`Slice 14/16` record!) / `158/256` Turn-2 (`Slice 14/16`, `Ext 24/40`)** | [`flagship_qwen3_14b_v17_sft_results.json`](benchmarks/results/flagship_qwen3_14b_v17_sft_results.json) · [`flagship_qwen3_14b_v17_sft_turn2_results.json`](benchmarks/results/flagship_qwen3_14b_v17_sft_turn2_results.json) · [`flagship_qwen3_14b_v17_grpo_results.json`](benchmarks/results/flagship_qwen3_14b_v17_grpo_results.json) |
| **`ReST-EM` + Long-Loop `Qwen3-14B` (`v18` SFT, Best `FLEx`/T2/`Ext`)** | **162/256 `FLEx` · 163/256 T2 · 25/40 Ext** | Local `FLEx-Bo4` `ReST-EM` (`76` kept unique) + 6 verified loop/recurrence families (`331/331` -> `33,693` SFT rows, `0` leaks) + warm-start 5-ep SFT (`val_tok=0.9677`), `100%` valid Wasm, `0` code tok, `40/40` speculative parity: `126/256` greedy (`PLB 28/40` `48.93 ms`, `Algo 58/160` [**`multi_loop_long 3/20`**, **`long_gt_48 3/23`**], `Ext 20/40`), **`162/256` `FLEx-Bo8` (`Algo 75/160`, `Ext 25/40` [`62.5%`])**, **`163/256` Turn-2 `FLEx (8+8)` (`Algo 76/160`, `Ext 25/40`)**; linear soup `v17+v18` (`alpha=0.35`) hit `132/256` greedy & **`21/40` `Ext` greedy** (`v17` SFT retained for greedy `140/256`) | [`flagship_qwen3_14b_v18_sft_results.json`](benchmarks/results/flagship_qwen3_14b_v18_sft_results.json) |
| **Cross-Backbone `Llama-3.1-8B` (`v19` SFT, Non-Qwen Proof)** | **127/256 Greedy · 154/256 `FLEx` · 19/40 Ext** | Exact same `qwen25_native_wasm_head_v1` (`think=8`, `sig_header_v1`, `layer_split=24/32`, `d=4096`, `add_special_tokens=True`) trained on the identical `v17` `32,664`-row corpus (`val_tok=0.9639`, `ep=10`), cloud 6-suite eval (`296/296` valid Wasm, `0` code tok, `0` local download): **`127/256` greedy (`Algo 59/160` ties `Qwen3-14B v17`, sealed `Ext 19/40` beats `18/40`)** / **`154/256` `FLEx-Bo8` & Turn-2 (`Ord 20/20`, `Slice 13/16` beats `12/16`, `Algo 68/160` [`mbpp_bitwise 16/20`], `Ext 22/40`)** | [`flagship_llama31_8b_v19_sft_results.json`](benchmarks/results/flagship_llama31_8b_v19_sft_results.json) |
| **External `AlgoBench_v1` (`160` tasks, `23` `>48` tok)** | **30/160 (`v9`) · 26/160 (`v10`)** | `7B v9`: **`30/160`** T1 / **`34/160`** T2 pure / **`46/160` (`28.75%`)** T2 closed (`706` distilled rows); `7B v10` (`4,425` distilled + DAG twin rows, `8L d=384`): **`26/160`** T1 / **`30/160`** T2 pure / **`39/160`** T2 closed, cracking first `compositional_dag 1/20` & `slice_byte_scan 4/20` (`100%` valid) | [`flagship_7b_v10_results.json`](benchmarks/results/flagship_7b_v10_results.json) |
| **Model Scaling (`Qwen2.5-Coder-7B-4bit` Initial S1/S2)** | **16/20 Comp · 18/20 Ord** | Half-model `7B` (`2,044 MB` active, `11.83 ms` extract) lifts frozen-`H_14` zero-shot `Comp` `9/20 -> 16/20` (`80%`, `+7`) & `OrderSensitivity` `14/20 -> 18/20` (`90%`, `+4`) | [`qwen7b_scaling_v7_results.json`](benchmarks/results/qwen7b_scaling_v7_results.json) |
| **Live Agent Benchmark (`AgentBench v6`, Qwen4 + Manifold)** | **10 / 10 (100.0%)** | `9/10` formally Z3-proven vs unmodified Qwen4 `5/10` (`0` Z3) | [`agent_bench_v6_results.json`](benchmarks/results/agent_bench_v6_results.json) |
| **Binary Latent Tensor Transport (`latent_bin_v1`)** | **4.69x smaller** | `37,756 B` vs `177,045 B` JSON, **`0.01 ms`** `ping`, `5/5` (`100%`) exact IR parity | [`latent_transport_v1_results.json`](benchmarks/results/latent_transport_v1_results.json) |
| **Release Rust Engine Throughput** | **5,506.9 / sec** | `88,110.8` Wasmtime calls/s, `38,977.5` mask queries/s, `0.24 ms` median MCP `run` | [`crates/vc-verify`](crates/vc-verify) |

---

## Architecture

VectorCompiler cleanly separates **Apple Silicon MLX training** from **`#![forbid(unsafe_code)]` Rust execution**, coupled strictly via SHA-256-verified `.safetensors` weights (`< 1e-3` CPU parity) and length-prefixed binary latent frames:

![Dual-Loop Architecture](docs/assets/architecture-pipeline.svg)

---

## Quickstart

### 1. Build or Install Binaries

```bash
# Install SHA-256-verified release binaries (macOS arm64 / Linux x86_64)
curl -fsSL https://raw.githubusercontent.com/Alphabetsoup16/VectorComplier/main/scripts/install.sh | sh

# Or build from source (Rust 1.97+) and optionally pre-fetch release-hosted 1.5B checkpoints
cargo build --release --locked --bin manifold --bin vectorc
python3 scripts/dev.py fetch-models  # or set MANIFOLD_AUTO_DOWNLOAD=1 at runtime

# Run the 30-second end-to-end verification walkthrough
bash scripts/demo.sh
```

### 2. CLI Examples (`manifold`)

```bash
# Synthesize & Z3-prove from I/O examples, lazily decompiled for human review
manifold synth --io "0->13; 1->20; -2->-1; 10->83" --effort balanced --decompile rust

# Superoptimize & certify a compiled Rust wasm32 binary with 16-probe firewall + DSSEv1 receipt
manifold superopt --wasm app.wasm --all-exports --verify-probes true --receipts --out-dir ./certified

# Emit a Component Model .wit interface or compiled .component.wasm binary
manifold link --action emit_wit --ir-path module.vcir --package vectorcompiler:kernel@0.5.0 --interface exports
manifold link --action emit_component --ir-path slice.vcir --package vectorcompiler:kernel@0.5.0 --interface codec --output-component slice.component.wasm
```

### 3. Local-LLM Live Serving (`mlx_runtime` + OpenAI/Anthropic HTTP) & Agent Launcher

```bash
# Pre-fetch SHA-256-verified 1.5B + Flagship 7B v10 checkpoints & verify local coprocessor
python3 scripts/dev.py fetch-models
PYTHONPATH=sdk/python python3 -m vectorcompiler.cli doctor
PYTHONPATH=sdk/python python3 -m vectorcompiler.cli inspect-head models/executable_head_qwen3_14b_v30.json
PYTHONPATH=sdk/python python3 -m vectorcompiler.cli benchmark-card

# Serve local Qwen (1.5B/7B/14B) or Llama-3.1-8B in hybrid mode (latent kernels + upstream chat/tool_use)
PYTHONPATH=sdk/python python3 -m vectorcompiler.server --model-dir /path/to/Qwen2.5-Coder-7B-Instruct-4bit --route-mode hybrid --upstream-url https://api.openai.com --port 8787

# Or one-command launch any coding agent against localhost server (/v1/messages or /v1/chat/completions)
manifold launch claude --model-dir /path/to/Qwen2.5-Coder-7B-Instruct-4bit --route-mode hybrid --upstream-url http://127.0.0.1:8000 -- -p "Return i32 a + b"
```

```python
from vectorcompiler import ManifoldClient, LocalLatentRuntime, MlxQwenResidualBackend, encode_slice_memory

with ManifoldClient() as mc:
    s = mc.synth("1,2->3; 40,2->42", effort="balanced", decompile="rust")
    cert = mc.superopt(ir=s["module"], verify_probes=True)
    comp = mc.emit_component(ir=s["module"], package="demo:math@0.6.0", interface="ops", verify_component=True)

    # Pack typed linear-memory slices and verify mutations with fail-closed memory readback
    mem_hex, slice_args = encode_slice_memory([10, 255, 42], "u8", ptr=0)
    run = mc.run(ir=mod, typed_args=[slice_args[0], {"type": "i32", "value": 4}],
                 memory_hex=mem_hex, read_memory_len=3, expect_memory_hex="0aff2a")
```

### 4. MCP Server Integration (Claude Code / Cursor / Antigravity)

```bash
claude mcp add manifold -- /path/to/VectorComplier/target/release/manifold mcp
```

One schema source of truth powers **7 strictly validated tools** (`manifold_synth`, `manifold_superopt`, `manifold_verify`, `manifold_decompile`, `manifold_run`, `manifold_link`, `manifold_mask`). See [`docs/MANIFOLD_MCP.md`](docs/MANIFOLD_MCP.md).

---

## Workspace Structure

| Component | Path | Purpose |
|---|---|---|
| **IR & Stack Masks** | [`crates/vc-ir`](crates/vc-ir) | Program IR v2, `127`-token `Macro-IR v3` `TypedStackMaskState` (gated arena heap, backward-compatible `85/93/97/105/120`), validator, & lazy decompiler (`rust`/`python`/`c`/`expr`) |
| **Wasm Lowering & Lifter** | [`crates/vc-lower-wasm`](crates/vc-lower-wasm) | Deterministic Wasm MVP lowering + multi-function/memory `.wasm` binary lifting |
| **Latent Neural Runtime** | [`crates/vc-bridge`](crates/vc-bridge) | Pure-Rust `.safetensors` inference (`DirectLatentWasmDecoder`, `LatentResampler`, `TypedLatentDecoder`, LTS) |
| **Superopt & Search** | [`crates/vc-refine`](crates/vc-refine) | `egg` equality saturation, constant fitting, structural repair, & typed bottom-up synthesis |
| **Formal SMT Prover** | [`crates/vc-smt`](crates/vc-smt) | Zero-FFI `QF_BV` / `QF_UFBV` / `QF_FPBV` / `QF_ABV` Z3 verification & trace interpreter |
| **Wasmtime & Receipts** | [`crates/vc-verify`](crates/vc-verify) | Fuel/epoch/memory-isolated execution with `invoke_scalar_with_memory_readback` & `DSSEv1` receipts |
| **Dynamic Linker & WIT** | [`crates/vc-link`](crates/vc-link) | Behavioral/semantic symbol search, DAG composition, & Component Model WIT parser/emitter (`record`/`list`/`string`) |
| **Unified CLI & MCP** | [`crates/vc-manifold`](crates/vc-manifold) | `manifold`: 7-tool CLI/MCP (`mcp`), `mask-server`, binary `latent-server` (`latent_bin_v1`), & agent `launch` presets |
| **Oracle & Corpus CLI** | [`crates/vc-cli`](crates/vc-cli) | `vectorc`: batch NDJSON `serve-oracle` & parallel `gen-corpus` |
| **Python SDK & Server** | [`sdk/python/`](sdk/python/README.md) | `vectorcompiler`: `LocalLatentRuntime`, hybrid router (`router.py`), `OpenAI`/`Anthropic` `server.py`, `launch.py`, `ManifoldClient`, `LatentSession`, `MaskOracle`, `encode_slice_memory` |
| **Apple Silicon MLX** | [`mlx/`](mlx/) | MLX GPU trainers, `#![no_std]` Rust->Wasm + DAG twin distillation & Metal buffer sweep (`train_flagship_7b.py`, `distill_rust_wasm_corpus.py`, `bench_mlx_buffer_tuning.py`, `eval_controlled_text_baselines_v7.py`) |
| **Checkpoints** | [`models/`](models/manifest.json) | **`schema_version: 2`:** `5` lean local checkpoints (`~12 MB` in git) + `7` release-hosted checkpoints (`models-v8.0.0`: `4` `1.5B` + `3` `7B` `v10` SHA-256 auto-fetched to `~/.cache/vectorcompiler/models`) |

---

## Documentation

- [**Roadmap (`v6.0.0` + Frontier Path)**](docs/ROADMAP.md) · [**Local LLM Runtime**](docs/LOCAL_LLM_RUNTIME.md) · [**Agent Skill (`SKILL.md`)**](skills/vectorcompiler/SKILL.md) · [**Architecture**](docs/ARCHITECTURE.md)
- [**`manifold` CLI & MCP Guide**](docs/MANIFOLD_MCP.md) · [**Program IR v2 & Masking**](docs/PROGRAM_IR.md) · [**Latent Dynamic Linking**](docs/LATENT_DYNAMIC_LINKING.md)
- [**MLX Training & Search**](docs/MLX_AND_LATENT_SEARCH.md) · [**Security & Sandboxing**](docs/SECURITY.md) · [**Threat Model & TCB**](docs/THREAT_MODEL.md) · [**Development & CI**](docs/DEVELOPMENT.md)
- [**Research Bibliography**](docs/REFERENCES.md) · [**Changelog (`v0.1.0`–`v6.0.0`)**](CHANGELOG.md)

Licensed under the [Apache License, Version 2.0](LICENSE) ([`NOTICE`](NOTICE)).
