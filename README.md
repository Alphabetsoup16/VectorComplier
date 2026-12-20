<div align="center">

<img src="docs/assets/logo.svg" alt="VectorCompiler Logo" width="84" height="84"/>

![VectorCompiler Hero Banner](docs/assets/hero-banner.svg)

[![CI](https://github.com/Alphabetsoup16/VectorComplier/actions/workflows/ci.yml/badge.svg)](https://github.com/Alphabetsoup16/VectorComplier/actions/workflows/ci.yml)
[![Rust](https://img.shields.io/badge/Rust-1.97%2B-orange?logo=rust)](rust-toolchain.toml)
[![Apple MLX](https://img.shields.io/badge/Apple%20Silicon-MLX%20%2B%20Safetensors-0EA5E9?logo=apple)](mlx/)
[![PyTorch bf16](https://img.shields.io/badge/PyTorch-bf16%20%2B%20CUDA-EE4C2C?logo=pytorch)](mlx/train_cloud_torch.py)
[![License](https://img.shields.io/badge/license-Apache--2.0-10B981.svg)](LICENSE)
[![Code Tokens](https://img.shields.io/badge/emitted%20code%20tokens-0-6366F1)](docs/BENCHMARK_CARD_V30.md)

**A `0.30%–0.36%` drop-in Executable Modality for open-weight LLMs — compiling continuous residual streams directly into 100% valid, Z3-proven WebAssembly Components with zero source-code tokens emitted.**

[**`vEnd` Launch Roadmap**](docs/ROADMAP.md#vend-public-launch-sprint-next--from-research-complete-to-plug-and-play-release) · [**Executable Head Spec**](docs/EXECUTABLE_HEAD_SPEC.md) · [**Benchmark Card**](docs/BENCHMARK_CARD_V30.md) · [Local Runtime](docs/LOCAL_LLM_RUNTIME.md) · [`manifold` CLI & MCP](docs/MANIFOLD_MCP.md) · [Architecture](docs/ARCHITECTURE.md) · [Python SDK](sdk/python/README.md)

</div>

---

## Why VectorCompiler?

Traditional agentic coding loops force an LLM to serialize continuous hidden states into verbose Python or Rust text, re-parse that text into an AST, execute untrusted code inside heavyweight containers, and re-tokenize textual stack traces. **VectorCompiler removes the text roundtrip entirely** — sitting beside vision and audio heads as a compact, pluggable executable modality:

- **Drop-In Universal Executable Modality (`0.30%–0.36%` Params):** Attach four modular `.safetensors` heads (`53.20M` params / `114.44 MB` on `Qwen3-14B`, `24.13M` core params / `50.05 MB` on `Llama-3.1-8B`) to a frozen Transformer with zero backbone retraining. Works identically across `Qwen3`, `Llama-3.1`, and `Qwen2.5-Coder` (`100.0%` valid Wasm, `0` emitted code tokens).
- **Mid-Forward-Pass Interleaved Execution (`0.092 ms` Gate, `0.0` Bypass Diff):** A `2.64M`-param single-pass decision gate intercepts mid-layer residual states — routing prose/repo prompts straight through the frozen upper layers with exact `0.0` logit difference, while sending compute prompts through Wasmtime (`<1 ms`) and an aligned result projector (`20/20` exact multi-digit readouts vs. `0/20` unmodified `Qwen3-14B`, `10/10` opaque counterfactual switches).
- **Formally Verified, Zero-`unsafe` Rust Software Stack:** Pure `#![forbid(unsafe_code)]` Rust powers stack/frame-masked Macro-IR (`38,978` masks/s), Z3 SMT proofs (`QF_BV`/`QF_ABV`/`QF_FPBV`), `egg` equality saturation, deterministic bump-arena memory, wavefront multi-function modules (`173` instrs), WASI Preview 2 Component apps (`Rust`/`Python`/`TypeScript`/`Go`), signed `DSSEv1` Ed25519 attestations, aliasing-guarded Wasm SIMD `v128` (`4.01×` fuel), and live Apple Silicon Metal / WGSL kernels.
- **Local-LLM-First Runtime + Native Serving-Engine Taps:** Serve locally on Apple Silicon via `python -m vectorcompiler.server` (OpenAI + Anthropic SSE) or `manifold launch <claude|codex|hermes|aider|openai>`, or tap directly into `vLLM`, `SGLang`, and `MLX` with shared-prefix KV reuse (`1.38×`, `min_cos=0.999995`) and length-prefixed `latent_bin_v1` frames (`4.69×` smaller than JSON).

![Latent Compilation vs Text Codegen](docs/assets/latent-vs-text.svg)

---

## What Is an Execution Model? *(Where This Shines — and What It's Not)*

> **Vision heads gave LLMs eyes. Decision models gave LLMs fast routing. Execution models give LLMs a native, formally verified CPU inside the forward pass.**

VectorCompiler does **not** try to replace text-based coding agents building 50-file web apps. Like Jev-style decision models carved out fast single-pass routing instead of rewriting essays, **Execution Models** replace the slow, error-prone, insecure text roundtrip on **pure deterministic computation**:

| Sweet Spot | Why Execution Models Win | Verified Proof |
|---|---|---|
| **Built-In Verified ALU Inside Everyday LLMs** | Even frontier LLMs hallucinate multi-digit arithmetic, bitwise logic, unit conversions, and JSON/hex transforms unless they stop talking and spin up a slow Python/Docker container. An attached `0.36%` head executes silently mid-sentence in `<1 ms` with `0` code tokens and `0.0` degradation on normal chat. | **`20/20`** multi-type (`3/20` base) · **`4/4`** prose · **`4/4`** dual-KV · **`6/6`** `0.0`-diff bypass |
| **High-Frequency Edge & Data Micro-Kernels** | Production pipelines run small pure functions millions of times/day: JSON/CSV parsing, glob filters, checksums (`fnv1a`, `adler32`, `crc32`), numeric aggregations, database/Worker UDFs. Emitting fuel-bounded, zero-`unsafe`, Z3-proven `.component.wasm` binaries beats `exec()` on both safety and speed. | `8/8` WASI apps (`390–601 B`) · `29/29` real Rust crates · `88,110` execs/s · `DSSEv1` Ed25519 receipts |
| **On-Device & Local LLMs (No Docker)** | On laptops, phones, or robots, cloud sandboxes aren't an option. A **`30.7 MB`** (`Qwen3-4B`) to `114 MB` (`Qwen3-14B`) drop-in head gives an offline local LLM exact computation, SIMD vectorization, and Metal GPU dispatch inside one lightweight Rust runtime. | **`Qwen3-4B` `135/256` `bf16` greedy** (`179/296` total) · `6.4×` faster vs. grammar LoRA · `4.01×` SIMD `v128` |

**Scope & How It Runs:**
- **Honest ceiling:** Single self-contained pure functions natively up to ~`40–60` Macro-IR tokens (`173` instructions across composed helpers via `ModulePlan` wavefront DAGs + WASI Component Model host imports for I/O, DBs, and HTTP).
- **Three execution modes:**
  1. **Inline (automatic):** Prompt includes inputs → in-process Wasmtime executes in `<1 ms` → exact result injected straight back into the frozen LLM (`0` code tokens).
  2. **Compile-once, call-many (standard Wasm):** Export `kernel.wasm` once and run it anywhere with arbitrary new inputs — including stock, unmodified [`wasmtime` CLI](https://docs.wasmtime.dev/cli.html) (reproduce with `python3 scripts/demo_wasmtime.py`, or `--fast` without 14B weights):
     ```bash
     python3 scripts/demo_wasmtime.py
     # Artifact : /private/tmp/vc_kernel_demo.wasm (46 bytes, magic=\0asm v1)
     # Z3 Proof : equivalent=True (solver=z3, mode=synthesized, 421.29 ms)
     # Tokens   : 0 code tokens emitted
     wasmtime --invoke run /private/tmp/vc_kernel_demo.wasm 317 241 19
     # 76416  (stock wasmtime 51.0.2, wall=5.39 ms)
     ```
  3. **Lazy decompilation (on demand):** Render readable Rust, Python, C, or WAT via `manifold decompile` only when a human wants to inspect or audit the verified binary.

---

## Flagship Verified Benchmarks

![VectorCompiler Benchmark Results](docs/assets/benchmark-results.svg)

| Capability | Headline Result | Proof Summary | Report |
|---|---:|---|---|
| **Universal Executable Modality (`v30`)** | **`0.360%` Qwen3 · `0.301%` Llama** | `53.20M` params (`114.44 MB`) on `Qwen3-14B`; `24.13M` (`50.05 MB`) core on `Llama-3.1-8B`; Draft-07 schema enforced in CI | [`BENCHMARK_CARD_V30.md`](docs/BENCHMARK_CARD_V30.md) |
| **Compact Laptop Head (`Manifold-Exec-4B`)** | **`135/256` G · `157` T2 · `179/296`** | `Qwen3-4B` (`15.34M` params / **`30.7 MB`**): sets **`bf16` greedy `256` high** (`PLB 37/40`, `Ord 19/20`, `Slice 12/16`, `Algo 58/160`, `Ext 18/22/22`); beats `Llama-3.1-8B` (`176/296`) at half the backbone size | [`flagship_qwen3_4b_exec_bf16_results.json`](benchmarks/results/flagship_qwen3_4b_exec_bf16_results.json) |
| **Multi-Type Interleaved Readout (`v33`, Frozen 14B)** | **`20/20` · `10/10` · `6/6` · `4/4` · `4/4`** | `5.04 MB` full-vocab adapter (`3.06×` smaller than `v29`, `2,000` train rows): **perfect sweep** across int/bool/hex/array/JSON (`base 3/20`, `0.724 ms` Wasmtime), counterfactuals, `0.0`-diff bypass, dual-KV, **and natural prose-wrapped output** | [`interleaved_readout_v33_results.json`](benchmarks/results/interleaved_readout_v33_results.json) |
| **Wavefront Decomp, `z_obs` Repair & Motifs (`v35`)** | **`6/6` · `19/22` (`86%`) · `30.7%`** | `6/6` `multi_loop_long` (`48/48` cases, `0` tok); leak-free `z_obs` repair `19/22` vs. `4/22` blind; Stitch motifs `long_gt_48 1,209 → 838` (`160/160` lossless) | [`wavefront_decompose_v35_results.json`](benchmarks/results/wavefront_decompose_v35_results.json) |
| **Unified KL-RLOO (`v31`) & `bf16` Parity (`v32`)** | **`188/296` T2 · `bf16` `+8` vs. Llama** | `v31` (`--ref-ckpt v17`): `161/256` `FLEx`, **`163/256` T2 + `25/40` OOD = `188/296`** (`40/40` parity); `v32` `bf16`: `130/160/161` (`184/296`) vs. `Llama-3.1-8B` `127/154/154` (`176/296`) | [`v31`](benchmarks/results/flagship_qwen3_14b_v31_unified_rloo_results.json) · [`v32`](benchmarks/results/flagship_qwen3_14b_v17_sft_bf16_results.json) |
| **Interleaved Exact Readout (`v29`, Frozen 14B)** | **`20/20` · `10/10` · `6/6`** | Exact multi-digit Wasmtime readouts vs. **`0/20` unmodified `Qwen3-14B`** (`0.765 ms` Wasmtime, `0` code tok), `10/10` counterfactuals, `6/6` exact `0.0`-diff bypasses | [`interleaved_readout_v29_results.json`](benchmarks/results/interleaved_readout_v29_results.json) |
| **Single-Pass Latent Gate (`v28`)** | **`60/60` · `20/20` adv. · `0.092 ms`** | `F1=1.000` vs. regex `46/60` (`6/20` adversarial); `12/12` reranker (`0.026 ms`); `8/8` live E2E (`0.0` bypass diff) | [`interleaved_bench_v1_results.json`](benchmarks/results/interleaved_bench_v1_results.json) |
| **Async `REINFORCE-K` Flywheel (`v26`, 4-bit→`bf16`)** | **`159/256` `FLEx` · `160` T2 · `0.1621` NLL** | Strictly Pareto-dominates `Online-GRPO` (`16/150` vs. `15/150` RL val, `0.1621` vs. `0.1679` NLL, `986 s` vs. `1,898 s` = **`1.92×` faster**); `Algo 70/160`, `40/40` parity | [`flagship_qwen3_14b_v26_reinforce_k_results.json`](benchmarks/results/flagship_qwen3_14b_v26_reinforce_k_results.json) |
| **Peak `Qwen3-14B` Synthesis (`v17` & `v18`)** | **`140/256` G · `163/256` T2 · `25/40` OOD** | `v17 SFT`: `140/256` greedy (`PLB 35`, `Ord 20/20`, `40/40` parity) / `162` T2; `v18 ReST-EM`: `162` `FLEx-Bo8` / **`163/256` T2** (`Algo 76/160`, `long_gt_48 3/23`, sealed `Ext 25/40`) | [`v17_sft`](benchmarks/results/flagship_qwen3_14b_v17_sft_results.json) · [`v18_sft`](benchmarks/results/flagship_qwen3_14b_v18_sft_results.json) |
| **Cross-Backbone Transfer (`v19`, `Llama-3.1-8B`)** | **`127/256` G · `154/256` `FLEx` · `19/40` OOD** | Identical head & `32,664`-row corpus (`val_tok=0.9639`, `57%` params): ties `AlgoBench` (`59 G / 68 Bo8`), beats `Qwen3-14B` on `SliceBench` (`13/16`) & OOD greedy (`19/40`) | [`flagship_llama31_8b_v19_sft_results.json`](benchmarks/results/flagship_llama31_8b_v19_sft_results.json) |
| **Controlled 5-Arm Baseline (`1.5B` Same Corpus)** | **`32/40` vs. `30/40` (**`6.4×`** faster)** | Warm `Direct Latent` (`22.79 ms` med, `53.44 ms` p95, `0` tok) beats grammar-constrained `LoRA-Wasm` (`146.21 ms`, `53.85` tok — **`9.8×` p95 speedup**) | [`controlled_text_baselines_v7_results.json`](benchmarks/results/controlled_text_baselines_v7_results.json) |
| **Bump Arena & Multi-Function Modules (`v21`/`v22`)** | **`12/12` Arena · `12/12` Module (`173` instrs)** | `4/4` Z3 `QF_ABV` arena proofs (`0.03 s`); wavefront-parallel `ModulePlan` (`0.27 s`) breaks single-function `128`-tok cap; `3/3` fail-closed rejections | [`arena`](benchmarks/results/arena_bench_v1_results.json) · [`module`](benchmarks/results/module_bench_v1_results.json) |
| **WASI Preview 2 Apps & Formal Certs (`v23`/`v24`)** | **`8/8` Apps (`25/25`) · `10/10` Certs** | Live `.component.wasm` (`390–601 B`) with `Rust`/`Python`/`TS`/`Go` bindings; `13` Z3-proven contracts, `2` refutations, `3/3` `DSSEv1` Ed25519 tamper rejections | [`wasi`](benchmarks/results/wasi_apps_bench_v1_results.json) · [`cert`](benchmarks/results/cert_bench_v1_results.json) |
| **Engine Taps, SIMD `v128` & Metal GPU (`v25`/`v27`)** | **`1.38×` KV · `4.01×` SIMD · `8/8` Metal** | `MLX`/`vLLM`/`SGLang` taps (`min_cos=0.999995`), `latent_bin_v1` `4.69×` smaller than JSON; `8/8` Wasm SIMD `v128` (`f32_relu 5.11×`) + live Metal at `64K` (`0.149–0.407 ms`) | [`engine_tap`](benchmarks/results/engine_tap_bench_v1_results.json) · [`simd_gpu`](benchmarks/results/simd_gpu_bench_v1_results.json) |
| **Real `no_std` Rust Crates (`OSS_Crates_v2`)** | **`29 / 29` (100.0%)** | `sha2::compress256`, `libm`, `adler2`, `crc32fast`, `base64`, `hex`, `byteorder`, `leb128fmt`, `fnv`, `subtle` — `29/29` Z3 + firewall + signed receipts | [`oss_crates_v2_results.json`](benchmarks/results/oss_crates_v2_results.json) |
| **Pure-Rust Engine Throughput** | **`5,506.9 / s` synth · `88,110.8 / s` Wasm** | `38,977.5` mask queries/s, `0.24 ms` median MCP `run`, `0.01 ms` binary `ping` | [`crates/vc-verify`](crates/vc-verify) |

<details>
<summary><strong>Full Historical Benchmark Archive (1.5B, 7B & Early 14B Progression)</strong></summary>

| Benchmark | Result | Report |
|---|---:|---|
| In-LLM `1.5B` Turn-2 (`H_10` soft tokens) | `33/40` pure (`38/40` closed) vs. `24/40` Python | [`direct_v3_and_in_llm_feedback_v600_results.json`](benchmarks/results/direct_v3_and_in_llm_feedback_v600_results.json) |
| Flagship `7B v10` (`105`-vocab, batched GEMM) | `32/40` fast (`23.14 ms`), `33/40` T2 pure, `40/40` T2 closed | [`flagship_7b_v10_results.json`](benchmarks/results/flagship_7b_v10_results.json) |
| Exact-Masked RL `7B v11` (`[u32; 4]` bitmasks) | `34/40` PLB, `12/16` Slice, `2.55×` thorough speedup | [`flagship_7b_v11_results.json`](benchmarks/results/flagship_7b_v11_results.json) |
| Macro-IR `120`-tok `7B v12` | `16/20` Comp, `40/40` speculative parity | [`flagship_7b_v12_results.json`](benchmarks/results/flagship_7b_v12_results.json) |
| `Qwen3-14B` `v13` / `v14` (base SFT & GRPO) | `94/119` (`v13`) · `96/117` (`v14`) | [`v13`](benchmarks/results/flagship_qwen3_14b_v13_results.json) · [`v14`](benchmarks/results/flagship_qwen3_14b_v14_grpo_results.json) |
| `Qwen3-14B` `v15` (clean-idiom SFT) | `116/130` (`Ext 9/11`) | [`v15`](benchmarks/results/flagship_qwen3_14b_v15_sft_results.json) |
| `Qwen3-14B` `v16.1` / `v16` (`sig_header_v1`, `think=4`) | `124/139` (`v16.1`) · `146/149` `FLEx`/T2 (`v16`) | [`v16_sft`](benchmarks/results/flagship_qwen3_14b_v16_sft_results.json) · [`v16_flex`](benchmarks/results/flagship_qwen3_14b_v16_grpo_flex_results.json) |
| `Qwen3-14B` `v17 GRPO` (online 2-wave) | `137/156/158` (`Slice 14/16`, `Ext 24/40`) | [`v17_grpo`](benchmarks/results/flagship_qwen3_14b_v17_grpo_results.json) |
| `Qwen3-14B` `v34` KL Drafter Ablation (`500` prompts) | `PLB 0.289` vs. `v17 0.494` (`40/40` parity, `v17` kept) | [`v34_drafter`](benchmarks/results/speculative_drafter_v34_results.json) |
| `TypedBench_v2` (80) · `SliceBench_v1` (16) · `RepairBench_v1` (20) | `74/80` · `16/16` · `20/20` (Z3-proven) | [`typed_v2`](benchmarks/results/typed_bench_v2_v190.json) · [`repair`](benchmarks/results/repair_bench_v1_results.json) |
| `CompositionalBench_v1` (20) · `AgentBench v6` (10) | `14/20` · `10/10` (`9/10` Z3-proven) | [`comp`](benchmarks/results/compositional_bench_v1_results.json) · [`agent_v6`](benchmarks/results/agent_bench_v6_results.json) |
| `Qwen2.5-Coder-7B` half-model `mmap` | `50.0%` RAM saved (`2,044 MB`), `11.83 ms` extract | [`qwen7b_scaling_v7_results.json`](benchmarks/results/qwen7b_scaling_v7_results.json) |
| Binary Tensor Transport (`latent_bin_v1`) | `4.69×` smaller (`37,756 B`), `0.01 ms` ping | [`latent_transport_v1_results.json`](benchmarks/results/latent_transport_v1_results.json) |

</details>

---

## Architecture

VectorCompiler cleanly separates **neural hypothesis generation** (Apple Silicon MLX or PyTorch/CUDA) from **trusted compilation, formal proving, and sandboxing** (`#![forbid(unsafe_code)]` Rust), coupled via SHA-256-verified `.safetensors` weights and `latent_bin_v1` binary tensor frames:

![Dual-Loop Architecture](docs/assets/architecture-pipeline.svg)

---

## Quickstart

### 1. Install or Build from Source

```bash
# Install SHA-256-verified release binaries (macOS arm64 / Linux x86_64)
curl -fsSL https://raw.githubusercontent.com/Alphabetsoup16/VectorComplier/main/scripts/install.sh | sh

# Or build from source (Rust 1.97+) and pre-fetch SHA-256-verified checkpoints
cargo build --release --locked --bin manifold --bin vectorc
python3 scripts/dev.py fetch-models

# Run the 30-second end-to-end verification walkthrough
bash scripts/demo.sh
```

### 2. Inspect Heads, Benchmark Card & Synthesize via CLI

```bash
# Inspect drop-in Executable Head manifests & regenerate the verified benchmark card
PYTHONPATH=sdk/python python3 -m vectorcompiler.cli doctor
PYTHONPATH=sdk/python python3 -m vectorcompiler.cli inspect-head models/executable_head_qwen3_14b_v30.json
PYTHONPATH=sdk/python python3 -m vectorcompiler.cli benchmark-card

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
| **IR & Stack Masks** | [`crates/vc-ir`](crates/vc-ir) | Program IR v2, `127`-token `Macro-IR v3` `TypedStackMaskState` (gated arena heap, backward-compatible `85/93/97/105/120`), lazy decompiler (`rust`/`python`/`c`/`expr`) |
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

- [**Roadmap (`Eras 1–5`)**](docs/ROADMAP.md) · [**Executable Head Spec**](docs/EXECUTABLE_HEAD_SPEC.md) · [**Benchmark Card**](docs/BENCHMARK_CARD_V30.md) · [**Local LLM Runtime**](docs/LOCAL_LLM_RUNTIME.md)
- [**`manifold` CLI & MCP**](docs/MANIFOLD_MCP.md) · [**Program IR v2 & Masking**](docs/PROGRAM_IR.md) · [**Latent Dynamic Linking**](docs/LATENT_DYNAMIC_LINKING.md) · [**Architecture**](docs/ARCHITECTURE.md)
- [**MLX Training & Search**](docs/MLX_AND_LATENT_SEARCH.md) · [**Security & Sandboxing**](docs/SECURITY.md) · [**Threat Model & TCB**](docs/THREAT_MODEL.md) · [**Development & CI**](docs/DEVELOPMENT.md)
- [**Agent Skill (`SKILL.md`)**](skills/vectorcompiler/SKILL.md) · [**Research Bibliography**](docs/REFERENCES.md) · [**Changelog**](CHANGELOG.md)

## Contributing, Citation & License

- **Roadmap & Launch Sprint:** See [`docs/ROADMAP.md`](docs/ROADMAP.md#vend-public-launch-sprint-next--from-research-complete-to-plug-and-play-release) for the `vEnd` public release plan (`pip install`, HF model collection, benchmark dataset, interactive Space, and paper).
- **Contributing:** PRs and issues welcome — please use the templates in [`.github/`](.github/) and verify `python3 scripts/dev.py check` passes (all 11 gates). See [`CONTRIBUTING.md`](CONTRIBUTING.md) and [`CODE_OF_CONDUCT.md`](CODE_OF_CONDUCT.md).
- **Citation:** Use GitHub's **"Cite this repository"** button or [`CITATION.cff`](CITATION.cff).
- **License:** [Apache License, Version 2.0](LICENSE) ([`NOTICE`](NOTICE)).

<sub>Brand assets: [`logo.svg`](docs/assets/logo.svg) · [`logo.png`](docs/assets/logo.png) · [`social-preview.png`](docs/assets/social-preview.png) (`1280×640`, ready for GitHub Settings → General → Social Preview).</sub>
