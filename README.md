<div align="center">

<img src="docs/assets/logo.svg" alt="VectorCompiler Logo" width="84" height="84"/>

![VectorCompiler Hero Banner](docs/assets/hero-banner.svg)

[![CI](https://github.com/Alphabetsoup16/VectorComplier/actions/workflows/ci.yml/badge.svg)](https://github.com/Alphabetsoup16/VectorComplier/actions/workflows/ci.yml)
[![PyPI](https://img.shields.io/pypi/v/vectorcompiler?color=0EA5E9&logo=pypi&logoColor=white)](https://pypi.org/project/vectorcompiler/)
[![HF Collection](https://img.shields.io/badge/Hugging%20Face-Collection-FFD21E?logo=huggingface&logoColor=000)](https://huggingface.co/collections/swolf616/vectorcompiler-manifold-execution-models-6b2811d1bb87699af0535365)
[![Live Demo](https://img.shields.io/badge/Live%20Demo-Gradio%20Space-10B981?logo=huggingface&logoColor=white)](https://huggingface.co/spaces/swolf616/vectorcompiler-demo)
[![Rust](https://img.shields.io/badge/Rust-1.97%2B-orange?logo=rust)](rust-toolchain.toml)
[![License](https://img.shields.io/badge/license-Apache--2.0-10B981.svg)](LICENSE)
[![Code Tokens](https://img.shields.io/badge/emitted%20code%20tokens-0-6366F1)](docs/BENCHMARK_CARD_V30.md)

### **Give any open-weight LLM a native, verified CPU inside its forward pass.**

A tiny **`30 MB` drop-in add-on** that lets frozen LLMs compile and run safe WebAssembly directly from their internal activations — in **`<1 ms`**, with **zero code written**, and **zero effect on normal chat**.

[**Live Demo**](https://huggingface.co/spaces/swolf616/vectorcompiler-demo) · [**HF Collection**](https://huggingface.co/collections/swolf616/vectorcompiler-manifold-execution-models-6b2811d1bb87699af0535365) · [**HF Checkpoints**](https://huggingface.co/swolf616/vectorcompiler) · [**ExecutableBench-296**](https://huggingface.co/datasets/swolf616/executable-bench-296) · [**PyPI**](https://pypi.org/project/vectorcompiler/) · [**Roadmap**](docs/ROADMAP.md#upcoming-public-release-milestones) · [**Benchmark Card**](docs/BENCHMARK_CARD_V30.md) · [`manifold` CLI & MCP](docs/MANIFOLD_MCP.md) · [Python SDK](sdk/python/README.md)

</div>

---

## What Does This Actually Do?

LLMs are great at language, **terrible at exact computation** — unless you stop generation, have the model write Python, spin up a slow container, run untrusted code, and feed the output back in.

**VectorCompiler skips that entire detour.** It plugs a small add-on head into an existing open-weight model (`Qwen3`, `Llama-3.1`, `Qwen2.5-Coder`) without retraining the base weights. When a prompt needs exact math, bit-ops, array logic, or structured data, the model computes it silently in a sandboxed WebAssembly engine and keeps writing its answer — like a built-in calculator fused into its brain.

| Prompt | Unmodified `Qwen3-14B` | `Qwen3-14B` + VectorCompiler |
|---|---|---|
| `Compute i32 317 * 241 + 19.` | `317 * 241 = 76357, then 7…` ❌ *(wrong)* | **`76416`** ✅ *(`1.3 ms`, `0` code tokens)* |
| `Compute XOR of 65280 and 3855 in hex.` | `0x______.` ❌ *(stalls)* | **`0xf00f`** ✅ *(`0.71 ms`, `0` code tokens)* |
| `JSON for 137 * 29 with even flag.` | `137 * 29 = 4, 000 - 13…` ❌ *(wrong)* | **`{"value":3973,"even":false}`** ✅ *(`0.71 ms`, `0` code tokens)* |
| `Why does freshly cut basil turn dark?` | Normal answer | **Exact same answer** *(`0.0` logit diff — untouched)* |

*Across 20 held-out multi-type tasks (integers, booleans, hex, arrays, JSON), unmodified `Qwen3-14B` gets **`3/20`**. With VectorCompiler attached, it gets **`20/20`** (`0.72 ms` median execution) with **`0` code tokens emitted**.*

---

## How It Works (in 3 Steps)

1. **Decide (`0.09 ms`):** Mid-way through the model, a tiny router checks whether the prompt needs exact computation. Normal chat, writing, and repo questions pass straight through completely untouched (`0.0` logit diff).
2. **Compile & Run (`<1 ms`, `0` code tokens):** For compute tasks, a small plug-in head (`0.30%–0.38%` of base model size) turns the model's internal activations directly into valid, sandboxed WebAssembly — optionally proven correct with Z3 — and executes it in Wasmtime.
3. **Answer Directly — or Save `.wasm`:** Either inject the exact result straight back into the model's sentence (`numbers`, `hex`, `booleans`, `arrays`, `JSON`, `prose`), **or** export a tiny standalone `.wasm` file once and run it anywhere with stock [`wasmtime`](https://docs.wasmtime.dev/cli.html):
   ```bash
   python3 scripts/demo_wasmtime.py
   # Artifact : /private/tmp/vc_kernel_demo.wasm (46 bytes, magic=\0asm v1)
   # Z3 Proof : equivalent=True (solver=z3, mode=synthesized, 421.29 ms)
   # Tokens   : 0 code tokens emitted
   wasmtime --invoke run /private/tmp/vc_kernel_demo.wasm 317 241 19
   # 76416  (stock wasmtime 51.0.2, wall=5.39 ms)
   ```

![Latent Compilation vs Text Codegen](docs/assets/latent-vs-text.svg)

---

## Where This Shines — and What It's Not

> **Vision encoders gave LLMs eyes. VectorCompiler gives LLMs a native, formally verified CPU.**

| Use Case | Why It Matters in Plain English | Verified Result |
|---|---|---|
| **Built-In Calculator & Logic Unit** | No more hallucinated math, hex, booleans, or JSON — the model executes silently mid-sentence with zero impact on regular chat. | **`20/20`** multi-type (vs. `3/20` base) · **`4/4`** prose · **`4/4`** dual-step · **`6/6`** `0.0`-diff bypass |
| **Safe, Reusable Micro-Functions** | Turn a request into a tiny, fuel-limited, mathematically proven `.wasm` binary (checksums, parsers, filters, UDFs) you can run millions of times without `exec()`. | `8/8` WASI apps (`390–601 B`) · `29/29` real Rust crates · `88,110` execs/s |
| **Offline & Local LLMs (No Docker)** | On laptops or edge devices, you can't spin up cloud sandboxes. A **`30.7 MB`** add-on gives local `Qwen3-4B` fast, exact execution in one lightweight Rust binary. | **`Qwen3-4B` `136/256` `bf16` greedy** (`180/296` total) · `6.4×` faster vs. grammar LoRA |

**What it's NOT:**
- VectorCompiler does **not** replace coding agents building 50-file web apps. It handles **pure, self-contained deterministic computation** natively up to ~`40–60` IR tokens (and composes helpers up to `173` instructions via wavefront DAGs + WASI host imports for I/O).
- Need human-readable code to audit later? Run `manifold decompile` to lazily render the verified binary as **Rust, Python, C, or WAT**.

<details>
<summary><strong>Technical Summary (for ML &amp; Systems Engineers)</strong></summary>

- **Drop-In Universal Executable Modality (`0.30%–0.55%` Params):** Modular `.safetensors` heads attach to frozen backbones (`Qwen3-4B`: `15.34M` params / `30.7 MB`; `Llama-3.1-8B`: `24.13M` core / `50.05 MB`; `Qwen3-8B` 50%-depth `160`-tok: `45.02M` / `85.88 MB`; `Qwen3-14B` 50%-depth `160`-tok: `65.95M` / `125.78 MB`) with zero base-weight retraining and `100.0%` valid Wasm output.
- **Interleaved Mid-Pass Execution:** A `2.64M`-param single-pass decision gate (`0.092 ms`) intercepts mid-layer residual states, routing prose/repo prompts untouched (`0.0` diff) while executing compute prompts in Wasmtime (`0.72 ms` median) and projecting results via a `5.04 MB` F32 full-vocab adapter (`20/20` G1, `10/10` counterfactuals, `6/6` bypass, `4/4` dual-KV, `4/4` prose-wrapped).
- **Formally Verified, Zero-`unsafe` Rust Stack:** Pure `#![forbid(unsafe_code)]` Rust powers stack/frame-masked `160`-token WebAssembly MVP Macro-IR (`38,978` masks/s, native `div`/`rem`, direct comparisons, bit intrinsics, `i64`/`f32`, `8` local slots), Z3 SMT proofs (`QF_BV`/`QF_ABV`/`QF_FPBV`), `egg` equality saturation, deterministic bump-arena memory, wavefront multi-function modules (`173` instrs), WASI Preview 2 Component apps (`Rust`/`Python`/`TypeScript`/`Go`), signed `DSSEv1` Ed25519 receipts, aliasing-guarded Wasm SIMD `v128` (`4.01×` fuel), and live Apple Silicon Metal / WGSL kernels.
- **Local-First Runtime & Engine Taps:** Serve locally via `python -m vectorcompiler.server` (OpenAI + Anthropic SSE) or `manifold launch <claude|codex|hermes|aider|openai>`, or tap directly into `vLLM`, `SGLang`, and `MLX` with shared-prefix KV reuse (`1.38×`, `min_cos=0.999995`) and length-prefixed `latent_bin_v1` frames (`4.69×` smaller than JSON).

</details>

---

## Verified Benchmarks

Every number below comes directly from committed JSON reports — with **`0` source-code tokens emitted** and **`100%` valid WebAssembly** across all latent runs.

![VectorCompiler Benchmark Results](docs/assets/benchmark-results.svg)

### 1. Exact Computation Inside a Frozen LLM

Does attaching the `5.04 MB` full-vocabulary adapter + `0.09 ms` router actually fix hallucinated math and structured data **without breaking normal chat**?

| Test | Unmodified `Qwen3-14B` | With VectorCompiler | Report |
|---|---:|---:|---|
| **Exact Math & JSON (`Qwen3-4B`, `2.5 MB`)** | `0 / 20` unmodified `Qwen3-4B` | **`20 / 20`** *(`1.24 ms`, `0` code tokens, `6/6` `0.0`-diff chat bypass)* | [`readout_4b`](benchmarks/results/interleaved_readout_qwen3_4b_v36_results.json) |
| **Multi-type live computation (`14B`, `5.0 MB`)** *(ints, bools, hex, arrays, JSON)* | `3 / 20` | **`20 / 20`** *(`0.72 ms` median)* | [`interleaved_readout_v33`](benchmarks/results/interleaved_readout_v33_results.json) |
| **Natural prose answers** *(e.g. `"The checksum is 0x7eba."`)* | — | **`4 / 4`** *(`0` code tokens)* | [`interleaved_readout_v33`](benchmarks/results/interleaved_readout_v33_results.json) |
| **Multi-step computation** *(two Wasm calls in one answer)* | — | **`4 / 4`** *(`0` code tokens)* | [`interleaved_readout_v33`](benchmarks/results/interleaved_readout_v33_results.json) |
| **Swapped-value sanity check** *(same prompt, different output)* | — | **`10 / 10`** *(exact switch)* | [`interleaved_readout_v33`](benchmarks/results/interleaved_readout_v33_results.json) |
| **Normal chat & coding questions** *(should be untouched)* | Baseline | **`6 / 6` exact `0.0` logit diff** *(`60/60` router acc., `0.09 ms`)* | [`interleaved_bench_v1`](benchmarks/results/interleaved_bench_v1_results.json) |

### 2. Drop-In Model Ladder *(296-Task Program Synthesis Suite)*

How well does a tiny plug-in head compile natural-language requests directly into working WebAssembly across different frozen open-weight LLMs?

| Base Model *(Frozen)* | Add-On Size | Single-Pass *(256 core)* | With Search & Retry *(256 core)* | Unseen Harder Tasks *(40 OOD)* | Total *(296)* | Report |
|---|---:|---:|---:|---:|---:|---|
| **`Qwen3-4B`** *(RLOO, `bf16`)* | **`30.7 MB`** | **`136 / 256`** | `157 / 256` | **`23 / 40`** | **`180 / 296`** | [`qwen3_4b_rloo`](benchmarks/results/flagship_qwen3_4b_exec_rloo_bf16_results.json) |
| **`Qwen3-4B`** *(SFT, `bf16`)* | **`30.7 MB`** | `135 / 256` | `157 / 256` | `22 / 40` | `179 / 296` | [`qwen3_4b_bf16`](benchmarks/results/flagship_qwen3_4b_exec_bf16_results.json) |
| **`Llama-3.1-8B`** *(`bf16`)* | `50.05 MB` | `127 / 256` | `154 / 256` | `22 / 40` | **`176 / 296`** | [`llama31_8b_bf16`](benchmarks/results/flagship_llama31_8b_v19_sft_results.json) |
| **`Qwen3-14B`** *(`bf16`)* | `104.06 MB` | `130 / 256` | `161 / 256` | `23 / 40` | **`184 / 296`** | [`qwen3_14b_bf16`](benchmarks/results/flagship_qwen3_14b_v17_sft_bf16_results.json) |
| **`Qwen3-14B`** *(4-bit MLX)* | `104.06 MB` | `140 / 256`* | `163 / 256` | `25 / 40` | `188 / 296` | [`v31_rloo`](benchmarks/results/flagship_qwen3_14b_v31_unified_rloo_results.json) |
| **`Qwen3-8B`** *(50% depth, 160-tok, `bf16`)* | `85.90 MB` | `161 / 256` | `190 / 256` | `26 / 40` | **`219 / 296`** | [`qwen3_8b_exec_ir160`](benchmarks/results/flagship_qwen3_8b_v39_depth18_ir160_sft_results.json) |
| **`Qwen3-14B`** *(50% depth, 160-tok, `bf16`, RLOO)* | `125.81 MB` | **`171 / 256`** | `189 / 256` | `25 / 40` | **`218 / 296`** | [`qwen3_14b_exec_ir160`](benchmarks/results/flagship_qwen3_14b_v39_depth20_ir160_rloo_results.json) |

<sub>*`140/256` single-pass is the `120`-token SFT checkpoint ([`v17_sft`](benchmarks/results/flagship_qwen3_14b_v17_sft_results.json)); `163/256` + `25/40` = `188/296` is tied by both the self-distilled and RL-refined `120`-token checkpoints. The `160`-token WebAssembly MVP **`Qwen3-14B` RLOO** (`20/40` layers, `0.45%` of backbone, `qwen3_14b_exec_ir160.safetensors`) reaches **`196/296` (`66.2%`) single-pass** and **`218/296` (`73.6%`) `FLEx-Bo8`** (`20/20` `Order_20`, `20/20` `Comp_20`, **`14/16` greedy / `16/16` `FLEx` `Slice_16`**, `83/160` greedy / `95/160` `FLEx` `Algo_160`, **`242.8 ms` p50**, `0` code tokens, `100%` valid Wasm). The **`Qwen3-8B` SFT** (`18/36` layers, `0.55%` of backbone, `qwen3_8b_exec_ir160.safetensors`) reaches **`187/296` (`63.2%`) single-pass** and **`219/296` (`74.0%`) `FLEx-Bo8`** (`26/40` greedy / `29/40` `FLEx` unseen `ExternalTransfer_40`). On a controlled `1.5B` comparison using the **exact same training data**, latent compilation also beat grammar-constrained text codegen: **`32/40` vs. `30/40`** at **`6.4×` lower median latency (`9.8×` p95)** ([`controlled_text_baselines_v7`](benchmarks/results/controlled_text_baselines_v7_results.json)).</sub>

### 3. Speed, Safety & Real-World Compilation

| Capability | Verified Result | What It Proves | Report |
|---|---:|---|---|
| **Autonomous multi-function planner** | **`10 / 10`** *(0.27 s)* | Multi-phase requests compiled to acyclic WebAssembly modules and executed in Wasmtime (`0` code tokens) | [`autonomous_planner`](benchmarks/results/autonomous_planner_v36_results.json) |
| **32K KL speculative drafter (`Qwen3-14B`)** | **`56.6%` accept** *(+7.4 pp)* | `40/40` exact greedy parity (`50.5 ms` median, promoted over `49.2%` baseline) | [`drafter_v36`](benchmarks/results/speculative_drafter_v36_results.json) |
| **Real `no_std` Rust crates** | **`29 / 29`** *(100%)* | `sha2`, `libm`, `adler2`, `crc32fast`, `base64`, `hex`, `byteorder`, `fnv`, `subtle` — Z3-proven with signed receipts | [`oss_crates_v2`](benchmarks/results/oss_crates_v2_results.json) |
| **WASI apps & safety certificates** | **`8 / 8` apps · `10 / 10` certs** | Tiny `.component.wasm` binaries (`390–601 B`) with Rust/Python/TS/Go bindings; `13` Z3 proofs, `3/3` tamper rejections | [`wasi_apps`](benchmarks/results/wasi_apps_bench_v1_results.json) · [`cert_bench`](benchmarks/results/cert_bench_v1_results.json) |
| **Memory & multi-function modules** | **`12 / 12` · `12 / 12` · `6 / 6`** | Proven bump-arena memory, composed modules up to `173` instructions, and `6/6` complex multi-loop programs | [`arena`](benchmarks/results/arena_bench_v1_results.json) · [`module`](benchmarks/results/module_bench_v1_results.json) · [`wavefront`](benchmarks/results/wavefront_decompose_v35_results.json) |
| **Vectorized SIMD & Apple Metal GPU** | **`4.01×` SIMD · `8 / 8` Metal** | Aliasing-guarded Wasm SIMD `v128` (`f32_relu 5.11×`) and live Metal GPU kernels at `64K` elements (`0.15–0.41 ms`) | [`simd_gpu`](benchmarks/results/simd_gpu_bench_v1_results.json) |
| **Pure-Rust engine speed** | **`88,111` execs/s · `1.38×` KV** | `5,507` compiles/s, `38,978` stack masks/s, `0.24 ms` median MCP run, and KV-cache prefix reuse (`0.999995` cosine sim.) | [`engine_tap`](benchmarks/results/engine_tap_bench_v1_results.json) · [`crates/vc-verify`](crates/vc-verify) |

### 4. Controlled `research_v1` Evaluation ([Protocol](docs/RESEARCH_PROTOCOL.md) · [Issue #9](https://github.com/Alphabetsoup16/VectorComplier/issues/9))

Separate OS-process generator/scorer evaluation with **zero hidden-test search**, **zero supplied IR/args** on `prompt_only`, and exact latency timers:

| Study | Verified Result | What It Shows | Report |
|---|---|---|---|
| **Matched `Qwen3-4B` `bf16` baselines** *(136 paired tasks, CUDA)* | **`83/136` (`79.13 ms`)** vs. `72/136` Python (`698.79 ms`), `57/136` LoRA Python (`819.72 ms`), `34/136` constrained Wasm text (`1079.25 ms`), `29/136` unconstrained (`821.76 ms`) | **Paired 95% CIs pass M3 threshold vs. all 3 LoRA text arms:** `+36.03 pp` (`[24.1, 49.6]`, **`13.68×`**, `p<1e-6`), `+39.71 pp` (`10.37×`, `p<1e-6`), `+19.12 pp` (`[0.7, 39.0]`, **`10.34×`**, `p=0.000156`); vs. `raw_python`: `+8.09 pp` (`[-17.6, 32.4]`, **`8.83×`**, `p=0.177`, CI crosses `-2 pp`) | [`m3_sealed_and_paired`](benchmarks/results/m3_sealed_and_paired_qwen3_4b_results.json) |
| **Left-padded CUDA concurrency** *(`Qwen3-4B`, 32 tasks, zero warnings)* | **`28.54×`** *(c=1)* · **`11.16×`** *(c=4)* · **`3.13×`** *(c=16)* | Native head `15.44–23.94 req/s` vs. 64-tok left-padded text `0.54–7.66 req/s` (`tokenizer.padding_side="left"`) | [`m3_sealed_and_paired`](benchmarks/results/m3_sealed_and_paired_qwen3_4b_results.json) |
| **Leak-free `prompt_only` `M2` Cohorts 1 & 2 (`Qwen3-4B` `bf16`)** | **`86/500` & `89/500` strict** (`118/500` & `123/500` ans) vs. `det_calc` **`76/500` & `81/500`** | Beats `det_calc` (`sup=107/111`) and `lora_wasm_constrained` (`6/60` & `10/60`, **`12.4×` faster**); **honest gap:** trails concrete-arg `raw_python` (`46/60` & `53/60`) and `schema_tool_caller` (`43/60` & `44/60`) on 60-family slice | [`m3_sealed_and_paired`](benchmarks/results/m3_sealed_and_paired_qwen3_4b_results.json) |
| **Unified `Qwen3-4B` single-stack (`v37` `5.04 MB` gate)** *(1,320 reqs)* | **`1,100/1,100` routed · `220/220` bypass (`0.0` diff)** · `pilot_120`: **`68%` vs. `43%` base** (`p=0.00155`) | `0` false triggers across `pilot_120` (`60%` strict), Cohort 1 (`16.2%` strict / `22.2%` ans vs. `31.6%` base), Cohort 2 (`17.2%` strict / `24.0%` ans vs. `30.8%` base) | [`m1_m2_4b`](benchmarks/results/m1_m2_single_stack_qwen3_4b_results.json) |
| **Live single-stack pilot (`14B`, `v37` gate)** *(120 prompt-only reqs)* | **`82%` ans / `78%` strict** vs. **`43%` base** *(McNemar p = 4.59×10⁻⁷)* | **`100/100`** compute routed, **`20/20`** bit-exact bypass, **`1.71×`** faster median (`381.7` vs. `637.9 ms`) | [`m1_pilot_120`](benchmarks/results/m1_pilot_120_qwen3_14b_results.json) |
| **Dual sealed 600-req cohorts (`14B`, 70 families, `0` leaks)** | **C1 v2: `30.0%` ans / `21.2%` strict** · **C2: `30.6%` ans / `21.2%` strict** vs. base `28.8%` / `29.2%` | Syntactic loop/const fix lifted C1 **`+4.2 pp` ans / `+6.0 pp` strict** (`scalar_arith` `3→26/108`, `bitwise` `5→18/104`); independent C2 replicated identically (`106/500`, **`1.54×` faster**, `100/100` bypass); **open gap:** `loops` `0–1/96` vs. `48–50/96` base | [`m2_c1_v2`](benchmarks/results/m2_sealed600_c1_v2_qwen3_14b_mlx_results.json) · [`m2_c2`](benchmarks/results/m2_sealed600_c2_qwen3_14b_mlx_results.json) |
| **`M4` `FLEx` real-failure `z_obs` reranker (`Qwen3-4B`, `K=8`)** | **`19/48` live `z_obs`** *(100% of oracle `pass@8`)* vs. **`16/48`** no-feedback, **`15/48`** greedy, **`10/48`** shuffled | Public-only `FLEx` (`alpha=2.2`) lifted mixed pools **`5→53/120`** (`7.48/8` unique); live vs. shuffled **`9 vs 0`, exact `p=0.00391`** (vs. `3 vs 0`, `p=0.25` vs. logprob) | [`m4_flex_rerank`](benchmarks/results/m4_flex_rerank_qwen3_4b_results.json) |
| **3-seed multi-size scaling (`4B` / `8B` / `14B`, `23,181` dedup tasks)** | **`4B`: `31.0%`** (`89/92/94`) · **`8B`: `32.5%`** (`95/96/98`) · **`14B`: `30.0%`** (`88/94/84`) | Data-bound at `10%` (`2.7–3.0%`) & `30%` (`20.2–20.3%`); at `100%`, **`Qwen3-8B` beats all 3 `4B` seeds** (`+7.13 pp`/doubling); fixed `rank=32` / `lr=2.5e-4` shows higher variance at `14B` *(note: `think=2/4` beat `0`; `sig_header_v1` `+8` tasks; OOS Stitch `9.16%`, `912/912` lossless)* | [`m4_4b`](benchmarks/results/m4_scaling_and_ablations_qwen3_4b_results.json) · [`m4_8b`](benchmarks/results/m4_stageb_scaling_qwen3_8b_results.json) · [`m4_14b`](benchmarks/results/m4_stageb_scaling_qwen3_14b_results.json) |
| **Layer-depth & multi-tap ablation (`Qwen3-8B` `bf16`, `23,181` tasks, 6/6 complete)** | **`6/36`: `133G / 53s`** → **`8/36`: `135G / 84s`** → **`8/36+multitap`: `134G / 76s`** → **`12/36`: `144G / 132s`** → **`18/36`: `171G / 193F · 167s/229e`** (`226.0 ms`) → **`36/36`: `173G / 197F · 178s/234e`** (`487.4 ms`) | Upper-layer compute depth (not shallow taps alone) drives accuracy; **`50%` depth (`18/36`, `85.3 MB`) captures `98.8%` of full-depth greedy (`171` vs. `173`) and `97.9%` of sealed exact (`229` vs. `234`) at `2.16×` faster latency and `2×` smaller adapter** | [`m5_layer_depth`](benchmarks/results/m5_layer_depth_ablation_qwen3_8b_results.json) |
| **50%-depth `160`-token WebAssembly MVP flagships (`Qwen3-8B` & `Qwen3-14B`)** | **`8B` (`18/36L`, `85.90 MB`, SFT): `187G / 219F / 296`**, sealed `prompt_only` **C1 `208s/258e/500`** & **C2 `213s/263e/500`** (`421s/521e / 1,000`) · **`14B` (`20/40L`, `125.81 MB`, RLOO): `196G / 218F / 296`**, sealed **C1 `239s/286e/500`** & **C2 `243s/290e/500`** (`242.8 ms` p50) | Combined `14B` sealed `1,000`-task `prompt_only`: **`482/1,000` strict (`48.2%`) / `576/1,000` exact (`57.6%`)**, **`loops` `43s/48e` C1 & `42s/48e` C2 (`50.0%` exact on loops vs. `48–50/96` base LLM!)**, **`0/1,000` traps, `100%` valid Wasm**; local Apple Silicon MLX `pilot_120`: **`81%` ans / `77%` strict, `100/100` routed, `20/20` `0.0`-diff bypass** (`476.8 ms` p50) | [`flagship_8b_ir160`](benchmarks/results/flagship_qwen3_8b_v39_depth18_ir160_sft_results.json) · [`flagship_14b_ir160`](benchmarks/results/flagship_qwen3_14b_v39_depth20_ir160_rloo_results.json) · [`m1_pilot_120_ir160`](benchmarks/results/m1_pilot_120_qwen3_14b_d20_ir160_results.json) |
| **1.58-bit ternary MatMul-free gate & drafter (`Qwen3-14B`, Rust + MLX QAT)** | **Gate: `673.3 KB` (`15.31×`), `1,320/1,320` (`100%`)** · **Drafter: `5.82 MB` (`6.75×`), `40/40` parity (`249/309`, `60.19 ms`)** | Zero false triggers on gate; QAT drafter recovers `val_tok=0.9038` (vs. `0.9153` FP16 / `0.8152` PTQ); `#![forbid(unsafe_code)]` Rust `TernaryLinear` delivers **`14.81–15.95×` compression** (`0.505–0.534×` scalar CPU speed vs. auto-vectorized NEON `f32`) | [`ternary_qat`](benchmarks/results/ternary_qat_v38_results.json) |

<details>
<summary><strong>Full Research, RL &amp; Historical Benchmark Archive</strong></summary>

See [`docs/BENCHMARK_CARD_V30.md`](docs/BENCHMARK_CARD_V30.md) for the auto-generated parameter budget & matrix summary.

| Experiment / Suite | Result | Report |
|---|---:|---|
| Universal head parameter budget (`v30`) | `0.360%` `Qwen3-14B` (`53.20M` / `114.44 MB`) · `0.301%` `Llama-3.1-8B` (`24.13M` / `50.05 MB`) | [`BENCHMARK_CARD_V30.md`](docs/BENCHMARK_CARD_V30.md) |
| Unified KL-RLOO (`v31`, 4-bit `Qwen3-14B`) | `127/256` greedy · `161/256` `FLEx-Bo8` · `163/256` T2 + `25/40` OOD (`188/296`) | [`flagship_qwen3_14b_v31_unified_rloo_results.json`](benchmarks/results/flagship_qwen3_14b_v31_unified_rloo_results.json) |
| Async `REINFORCE-K` flywheel (`v26`) | `138/256` G · `159/256` `FLEx-Bo8` · `160/256` T2 (`1.92×` faster than online GRPO, `0.1621` NLL) | [`flagship_qwen3_14b_v26_reinforce_k_results.json`](benchmarks/results/flagship_qwen3_14b_v26_reinforce_k_results.json) |
| Wavefront, `z_obs` repair & Stitch motifs (`v35`) | `6/6` `multi_loop_long` · `19/22` (`86.4%`) repair vs. `4/22` blind · `30.7%` `long_gt_48` compression | [`wavefront_decompose_v35_results.json`](benchmarks/results/wavefront_decompose_v35_results.json) |
| Scalar interleaved readout (`v29`, `15.42 MB`) | `20/20` exact (vs. `0/20` base `14B`), `10/10` counterfactuals, `6/6` `0.0`-diff bypass | [`interleaved_readout_v29_results.json`](benchmarks/results/interleaved_readout_v29_results.json) |
| `Qwen3-14B` `v34` KL drafter ablation (`500` prompts) | `PLB 0.289` vs. `v17 0.494` (`40/40` parity, `v17` retained) | [`speculative_drafter_v34_results.json`](benchmarks/results/speculative_drafter_v34_results.json) |
| `Qwen3-14B` `v17` / `v18` (SFT, GRPO, ReST-EM) | `140/157/162` (`v17` SFT) · `137/156/158` (`v17` GRPO) · `126/162/163` (`v18`, `Ext 25/40`) | [`v17_sft`](benchmarks/results/flagship_qwen3_14b_v17_sft_results.json) · [`v17_grpo`](benchmarks/results/flagship_qwen3_14b_v17_grpo_results.json) · [`v18_sft`](benchmarks/results/flagship_qwen3_14b_v18_sft_results.json) |
| `Qwen3-14B` `v13`–`v16` progression | `94/119` (`v13`) · `96/117` (`v14`) · `116/130` (`v15`) · `124/139` (`v16.1`) · `146/149` (`v16`) | [`v13`](benchmarks/results/flagship_qwen3_14b_v13_results.json) · [`v14`](benchmarks/results/flagship_qwen3_14b_v14_grpo_results.json) · [`v15`](benchmarks/results/flagship_qwen3_14b_v15_sft_results.json) · [`v16`](benchmarks/results/flagship_qwen3_14b_v16_grpo_flex_results.json) |
| In-LLM `1.5B` Turn-2 (`H_10` soft tokens) | `33/40` pure (`38/40` closed) vs. `24/40` Python | [`direct_v3_and_in_llm_feedback_v600_results.json`](benchmarks/results/direct_v3_and_in_llm_feedback_v600_results.json) |
| `Qwen2.5-Coder-7B` `v10` / `v11` / `v12` | `32/40` (`v10`, `23.14 ms`) · `34/40` (`v11`, `12/16` Slice) · `16/20` Comp (`v12`) | [`v10`](benchmarks/results/flagship_7b_v10_results.json) · [`v11`](benchmarks/results/flagship_7b_v11_results.json) · [`v12`](benchmarks/results/flagship_7b_v12_results.json) |
| `TypedBench_v2` (80) · `RepairBench_v1` (20) · `Comp` (20) · `Agent v6` (10) | `74/80` · `20/20` · `14/20` · `10/10` (`9/10` Z3-proven) | [`typed_v2`](benchmarks/results/typed_bench_v2_v190.json) · [`repair`](benchmarks/results/repair_bench_v1_results.json) · [`comp`](benchmarks/results/compositional_bench_v1_results.json) · [`agent_v6`](benchmarks/results/agent_bench_v6_results.json) |
| `Qwen2.5-Coder-7B` half-model `mmap` & `latent_bin_v1` | `50.0%` RAM saved (`2,044 MB`) · `4.69×` smaller frames (`0.01 ms` ping) | [`qwen7b`](benchmarks/results/qwen7b_scaling_v7_results.json) · [`transport`](benchmarks/results/latent_transport_v1_results.json) |

</details>

---

## Architecture

VectorCompiler cleanly separates **neural hypothesis generation** (Apple Silicon MLX or PyTorch/CUDA) from **trusted compilation, formal proving, and sandboxing** (`#![forbid(unsafe_code)]` Rust), coupled via SHA-256-verified `.safetensors` weights and `latent_bin_v1` binary tensor frames:

![Dual-Loop Architecture](docs/assets/architecture-pipeline.svg)

---

## Quickstart

### 1. Install in One Command (`pip install vectorcompiler`)

```bash
# Zero-dependency Python SDK (includes AutoExecutableModel, ManifoldClient & CLI)
pip install vectorcompiler

# Or install SHA-256-verified Rust release binaries (macOS arm64 / Linux x86_64)
curl -fsSL https://raw.githubusercontent.com/Alphabetsoup16/VectorComplier/main/scripts/install.sh | sh

# Or build from source (Rust 1.97+) and pre-fetch SHA-256-verified checkpoints
cargo build --release --locked --bin manifold --bin vectorc
python3 scripts/dev.py fetch-models

# Run the 30-second end-to-end verification walkthrough
bash scripts/demo.sh
```

```python
from vectorcompiler import AutoExecutableModel

with AutoExecutableModel.from_pretrained("manifold-exec-4b") as model:
    out = model.run("Compute i32 a * b + c", io="2,3,5->11; 7,4,1->29; 0,9,4->4", args=[317, 241, 19])
    print(out.answer)          # 76416
    out.save_wasm("kernel.wasm")
    print(out.wasmtime_command(317, 241, 19))
```

### 2. Inspect Heads, Benchmark Suite & Synthesize via CLI

```bash
# Inspect drop-in Executable Head manifests & score any evaluation JSON
vectorcompiler doctor
vectorcompiler inspect-head models/executable_head_qwen3_14b_v30.json
vectorcompiler eval-suite benchmarks/results/flagship_qwen3_4b_exec_rloo_bf16_results.json
vectorcompiler benchmark-card

# Synthesize, Z3-prove, and lazily decompile from I/O examples
manifold synth --io "0->13; 1->20; -2->-1; 10->83" --effort balanced --decompile rust

# Certify a compiled Rust wasm32 binary with 16-probe firewall + DSSEv1 Ed25519 receipt
manifold superopt --wasm app.wasm --all-exports --verify-probes true --receipts --out-dir ./certified

# Emit a WASI Component Model .wit interface or .component.wasm binary
manifold link --action emit_component --ir-path slice.vcir --package vectorcompiler:kernel@0.6.0 --interface codec --output-component slice.component.wasm
```

### 3. Attach Locally & Serve OpenAI / Anthropic Endpoints

```bash
# Serve local Qwen (1.5B/7B/14B) or Llama-3.1-8B in hybrid mode (latent kernels + upstream chat/tool_use)
PYTHONPATH=sdk/python python3 -m vectorcompiler.server \
  --model-dir /path/to/Qwen3-14B-4bit --route-mode hybrid --upstream-url https://api.openai.com --port 8787

# One-command launch any coding agent against the local coprocessor
manifold launch claude --model-dir /path/to/Qwen3-14B-4bit --route-mode hybrid --upstream-url http://127.0.0.1:8000 -- -p "Return i32 a + b"
```

```python
from vectorcompiler import ManifoldClient, ExecutableHeadSpec, SinglePassLatentGate, encode_slice_memory

spec = ExecutableHeadSpec.load("models/executable_head_qwen3_14b_v30.json")
with ManifoldClient() as mc:
    s = mc.synth("1,2->3; 40,2->42", effort="balanced", decompile="rust")
    cert = mc.superopt(ir=s["module"], verify_probes=True)
    comp = mc.emit_component(ir=s["module"], package="demo:math@0.6.0", interface="ops", verify_component=True)

    # Pack typed linear-memory slices and verify mutations with fail-closed readback
    mem_hex, slice_args = encode_slice_memory([10, 255, 42], "u8", ptr=0)
    run = mc.run(ir=comp["module"], typed_args=[slice_args[0], {"type": "i32", "value": 4}],
                 memory_hex=mem_hex, read_memory_len=3, expect_memory_hex="0aff2a")
```

### 4. MCP Server Integration (Claude Code / Cursor / Antigravity)

```bash
claude mcp add manifold -- /path/to/VectorComplier/target/release/manifold mcp
```

One schema source of truth powers **7 strictly validated tools**: `manifold_synth`, `manifold_superopt`, `manifold_verify`, `manifold_decompile`, `manifold_run`, `manifold_link`, and `manifold_mask`. See [`docs/MANIFOLD_MCP.md`](docs/MANIFOLD_MCP.md).

---

## Workspace Structure

| Component | Path | Purpose |
|---|---|---|
| **IR & Stack Masks** | [`crates/vc-ir`](crates/vc-ir) | Program IR v2, `160`-token `Macro-IR v4` WebAssembly MVP `TypedStackMaskState` (backward-compatible `85/93/97/105/120/127`), lazy decompiler (`rust`/`python`/`c`/`expr`) |
| **Wasm, SIMD & GPU** | [`crates/vc-lower-wasm`](crates/vc-lower-wasm) | Wasm MVP lowering/lifting, loop vectorizer, aliasing-guarded SIMD `v128`, Metal & WGSL emitters |
| **Latent Neural Runtime** | [`crates/vc-bridge`](crates/vc-bridge) | Pure-Rust `.safetensors` inference (`DirectLatentWasmDecoder`, `LatentResampler`, `TypedLatentDecoder`, `bf16` support) |
| **Superopt & Search** | [`crates/vc-refine`](crates/vc-refine) | `egg` equality saturation, constant fitting, structural repair, & typed bottom-up synthesis |
| **Formal SMT Prover** | [`crates/vc-smt`](crates/vc-smt) | Zero-FFI `QF_BV` / `QF_UFBV` / `QF_FPBV` / `QF_ABV` Z3 verification & safety contract prover |
| **Wasmtime & Receipts** | [`crates/vc-verify`](crates/vc-verify) | Fuel/epoch/memory-isolated execution, memory readback, & `DSSEv1` Ed25519 safety certificates |
| **Dynamic Linker & WIT** | [`crates/vc-link`](crates/vc-link) | Wavefront-parallel `ModulePlan` linker, Component Model WIT emitter, & `Rust`/`Python`/`TS`/`Go` bindings |
| **Unified CLI & MCP** | [`crates/vc-manifold`](crates/vc-manifold) | `manifold`: 7-tool CLI/MCP (`mcp`), `mask-server`, binary `latent-server` (`latent_bin_v1`), & agent `launch` |
| **Oracle & Corpus CLI** | [`crates/vc-cli`](crates/vc-cli) | `vectorc`: batch NDJSON `serve-oracle` & parallel `gen-corpus` |
| **Python SDK & Server** | [`sdk/python/`](sdk/python/README.md) | `vectorcompiler`: `executable_head`, `latent_gate`, `engine_tap`, `reinforce_k`, `planner`, `gpu`, `server`, `router`, `ManifoldClient` |
| **MLX & Cloud Training** | [`mlx/`](mlx/) | MLX Apple Silicon trainers, PyTorch/CUDA `train_cloud_torch.py`, `train_grpo_cloud_torch.py` (`RLOO`+Dual-Clip+`TIS`), & `eval_cloud_torch.py` |
| **Specs & Checkpoints** | [`models/`](models/manifest.json) | `executable_head_*_v30.json` manifests, `schema_version: 2` lean checkpoints, & SHA-256 auto-fetch release assets |

---

## Documentation

- [**Roadmap**](docs/ROADMAP.md) · [**Executable Head Spec**](docs/EXECUTABLE_HEAD_SPEC.md) · [**Benchmark Card**](docs/BENCHMARK_CARD_V30.md) · [**Local LLM Runtime**](docs/LOCAL_LLM_RUNTIME.md)
- [**`manifold` CLI & MCP**](docs/MANIFOLD_MCP.md) · [**Program IR v2 & Masking**](docs/PROGRAM_IR.md) · [**Latent Dynamic Linking**](docs/LATENT_DYNAMIC_LINKING.md) · [**Architecture**](docs/ARCHITECTURE.md)
- [**MLX Training & Search**](docs/MLX_AND_LATENT_SEARCH.md) · [**Security & Sandboxing**](docs/SECURITY.md) · [**Threat Model & TCB**](docs/THREAT_MODEL.md) · [**Development & CI**](docs/DEVELOPMENT.md)
- [**Agent Skill (`SKILL.md`)**](skills/vectorcompiler/SKILL.md) · [**Research Bibliography**](docs/REFERENCES.md) · [**Changelog**](CHANGELOG.md)

## Contributing, Citation & License

- **Roadmap & Live Hub:** See [`docs/ROADMAP.md`](docs/ROADMAP.md#upcoming-public-release-milestones) and [Issue #9](https://github.com/Alphabetsoup16/VectorComplier/issues/9) for upcoming research milestones. Live public releases: [PyPI (`vectorcompiler`)](https://pypi.org/project/vectorcompiler/) · [HF Checkpoints (`swolf616/vectorcompiler`)](https://huggingface.co/swolf616/vectorcompiler) · [`ExecutableBench-296`](https://huggingface.co/datasets/swolf616/executable-bench-296) · [Live Gradio Demo](https://huggingface.co/spaces/swolf616/vectorcompiler-demo).
- **Contributing:** PRs and issues welcome — please use the templates in [`.github/`](.github/) and verify `python3 scripts/dev.py check` passes (all 11 gates). See [`CONTRIBUTING.md`](CONTRIBUTING.md) and [`CODE_OF_CONDUCT.md`](CODE_OF_CONDUCT.md).
- **Citation:** Use GitHub's **"Cite this repository"** button or [`CITATION.cff`](CITATION.cff).
- **License:** [Apache License, Version 2.0](LICENSE) ([`NOTICE`](NOTICE)).

<sub>Brand assets: [`logo.svg`](docs/assets/logo.svg) · [`logo.png`](docs/assets/logo.png) · [`social-preview.png`](docs/assets/social-preview.png) (`1280×640`).</sub>
