<div align="center">

![VectorCompiler Hero Banner](docs/assets/hero-banner.svg)

[![CI](https://github.com/Alphabetsoup16/VectorComplier/actions/workflows/ci.yml/badge.svg)](https://github.com/Alphabetsoup16/VectorComplier/actions/workflows/ci.yml)
[![Rust](https://img.shields.io/badge/Rust-1.97%2B-orange?logo=rust)](rust-toolchain.toml)
[![Apple MLX](https://img.shields.io/badge/Apple%20Silicon-MLX%20%2B%20Safetensors-blue?logo=apple)](mlx/)
[![License](https://img.shields.io/badge/license-Apache--2.0-green.svg)](LICENSE)

**A stack-masked latent WebAssembly compiler, formal Z3 certifier, and Model Context Protocol (MCP) engine.**  
Encode specs or LLM hidden states in continuous latent space, synthesize **100% valid WebAssembly** via stack/type masking, and prove equivalence with **Z3 + `egg` + Wasmtime** in **`#![forbid(unsafe_code)]` Rust**.

</div>

---

## One Unified 4-Stage Pipeline

VectorCompiler (`manifold` + `vectorc` + `vectorcompiler` Python SDK) separates neural exploration from deterministic verification cleanly through a verified **Program IR v2 → WebAssembly MVP** narrow waist:

```
  Specs / Prompts / LLM Hidden States
                 │
                 ▼
   1. ENCODE     Latent Encoders (`TypedSpecEncoder`, `PromptLatentBridge`, `LatentProjector`)
                 │
                 ▼  (z ∈ ℝ²⁵⁶ + K prefix parts)
   2. SYNTHESIZE Constrained Transformer (`100%` valid `StackMaskState`) + Guided Latent Search & Repair
                 │
                 ▼  (Program IR v2)
   3. CERTIFY    `egg` Superoptimization → 16-Probe Behavioral Firewall → Z3 Proof → Signed DSSEv1 Receipt → Wasmtime
                 │
                 ▼  (.wasm / IR)
   4. LINK       Latent Symbol Indexing, Subroutine Mining & Verified Multi-Stage DAG Composition (`vc-link`)
```

![Dual-Loop Architecture](docs/assets/architecture-pipeline.svg)

> **Human source is lazy & optional:** Call `manifold decompile --lang rust|python|c|expr` only when a human wants to audit verified `.wasm` or IR. Background papers & algorithms are cataloged in [`docs/REFERENCES.md`](docs/REFERENCES.md).

---

## Headline Verified Benchmarks (`v2.5.0`)

| Benchmark | Result | Details | Report |
|---|---:|---|---|
| **Typed Wasm Synthesis (`TypedBench_v2`, 80 tasks)** | **74 / 80 (92.5%)** | **66 / 80 (82.5%) hidden pass**, `21/23` Rust kernels, `overfit: 8`, `383.48 ms` mean | [`typed_bench_v2_v190.json`](benchmarks/results/typed_bench_v2_v190.json) |
| **Typed Wasm Synthesis (`TypedBench_v1`, 60 tasks)** | **50 / 60 (83.3%)** | `34/60` (`56.7%`) hidden pass, **`16/16` Rust kernels** | [`typed_bench_v1_v190.json`](benchmarks/results/typed_bench_v1_v190.json) |
| **Multi-Turn Pure-Neural In-Latent (`PromptLatentBench_v1`)** | **23 / 40 (57.5%) pure · 30–37/40 closed** | **Turn-2 `0`-search `H_8` soft tokens (+2 probes): `+3` fixed, `0` regressed, `75.6 ms`, `0` tokens** vs Qwen2.5 2-turn Python `20/40` (`64.1` tokens); **`37/40 (92.5%)`** closed-loop (+4 probes) | [`in_latent_multiturn_v1_results.json`](benchmarks/results/in_latent_multiturn_v1_results.json) |
| **Closed-Loop Latent Channel (`PromptLatentBench_v1`)** | **29/40 (+2 I/O) · 37/40 (+4 I/O)** | **`92.5%` held-out (`231.9 ms` median, `0` code tokens)**; **`+30 pp`** over I/O-only control (`17/40`), `13.21 s` binary eval | [`latent_feedback_v2_results.json`](benchmarks/results/latent_feedback_v2_results.json) |
| **Co-Trained Multi-Token Latent Zero-Shot (`PromptLatentBench_v1`)** | **20 / 40 (50.0%)** | Matches Qwen2.5 text baseline (`20/40`, `87.7 ms`, `41.3` tokens) in **`52.8 ms` / `0` code tokens** (`6/20` order; `11/20` in [`v2.5.0` contrast ablation](benchmarks/results/latent_channel_v250_ablation.json)) | [`latent_channel_v1_results.json`](benchmarks/results/latent_channel_v1_results.json) |
| **Binary Latent Tensor Transport (`latent_bin_v1`)** | **4.69x smaller · 0.01 ms ping** | `37,756 B` vs `177,045 B` JSON (`46.10 ms` client / `45.97 ms` server), **`5/5` (`100%`)** exact IR parity | [`latent_transport_v1_results.json`](benchmarks/results/latent_transport_v1_results.json) |
| **Buggy IR Repair (`RepairBench_v1`, 20 tasks)** | **20 / 20 (100.0%)** | `20/20` hidden pass, **`20/20` Z3-proven**, `9.00 ms` median | [`repair_bench_v1_results.json`](benchmarks/results/repair_bench_v1_results.json) |
| **Real Offline Rust Crate Certification (`OSS_Crates_v2`)** | **29 / 29 (100.0%)** | `sha2::compress256` (`7,110` instrs), `libm`, `adler2`, `base64`, `crc32fast`, `subtle`, etc. (`29/29` Z3 + `DSSEv1`) | [`oss_crates_v2_results.json`](benchmarks/results/oss_crates_v2_results.json) |
| **Live Agent Benchmark (`AgentBench v6`, Qwen4-35B + Manifold)** | **10 / 10 (100.0%)** | `9/10` formally Z3-proven vs raw Qwen4 `5/10` (`0` Z3) | [`agent_bench_v6_results.json`](benchmarks/results/agent_bench_v6_results.json) |
| **Mean-Pooled LLM Adapter (`PromptLatentBench_v1`)** | **12 / 40 (30.0%)** | `9/40` exact IR, `40/40` valid Wasm, `8/10` disambig, `Qwen2.5-Coder` `layer_12_mean` (`1.36 MB`) | [`llm_contextual_adapter_v1_results.json`](benchmarks/results/llm_contextual_adapter_v1_results.json) |
| **Release Engine Throughput** | **5,506.9 compiles/s** | `88,110.8` Wasmtime invokes/s, `38,977.5` mask queries/s, `0.24 ms` median MCP `run` | [`crates/vc-verify`](crates/vc-verify) |

---

## Quickstart

```bash
# 1. Install prebuilt SHA-256-verified binaries (macOS arm64 / Linux x86_64)
curl -fsSL https://raw.githubusercontent.com/Alphabetsoup16/VectorComplier/main/scripts/install.sh | sh
# or build from source:
cargo build --release --locked --bin manifold --bin vectorc

# 2. Run the 30-second end-to-end verification demo (synth -> Z3 -> superopt + firewall -> DSSE -> Wasmtime)
bash scripts/demo.sh

# 3. Synthesize & Z3-prove from I/O with unified `--effort` presets (`fast`, `balanced`, `thorough`)
manifold synth --io "0->13; 1->20; -2->-1; 10->83" --effort balanced --decompile rust

# 4. Certify & superoptimize a compiled Rust wasm32 module with behavioral probes & Ed25519 receipts
manifold superopt --wasm app.wasm --all-exports --verify-probes true --receipts --out-dir ./certified
```

**Python SDK (`sdk/python/`):**

```python
from vectorcompiler import ManifoldClient

with ManifoldClient() as mc:
    s = mc.synth("1,2->3; 40,2->42", effort="balanced", decompile="rust", budget_ms=5000)
    cert = mc.superopt(ir=s["module"], verify_probes=True)
    print(s["decompiled"], cert["firewall"]["passed"], cert["formal_equivalent"])
```

---

## Workspace Layout

| Component | Path | Responsibility |
|---|---|---|
| **IR & Stack Masks** | [`crates/vc-ir`](crates/vc-ir) | Program IR v2 AST, validator, shorthands, & `StackMaskState` / `TypedStackMaskState` |
| **Wasm Lowering & Lifter** | [`crates/vc-lower-wasm`](crates/vc-lower-wasm) | Bidirectional Wasm MVP lowering + bulk-memory/control-flow `.wasm` lifting |
| **Latent Neural Runtime** | [`crates/vc-bridge`](crates/vc-bridge) | Pure-Rust zero-FFI `.safetensors` inference (encoders, decoders, adapters, tree search, latent jumps) |
| **Superopt, Search & Repair** | [`crates/vc-refine`](crates/vc-refine) | `egg` equality saturation, constant fitting, structural repair, & budgeted typed OE-BU |
| **Formal SMT Prover** | [`crates/vc-smt`](crates/vc-smt) | `QF_BV` / `QF_UFBV` / `QF_FPBV` / `QF_ABV` Z3/Bitwuzla verification + shrunk counterexamples |
| **Wasmtime Sandbox & Receipts** | [`crates/vc-verify`](crates/vc-verify) | Fuel/epoch/memory-isolated execution & Ed25519 `DSSEv1` / HMAC-SHA256 receipts |
| **Latent Dynamic Linker** | [`crates/vc-link`](crates/vc-link) | Semantic + behavioral library indexing, subroutine mining, & verified multi-stage DAGs |
| **Unified CLI & MCP Server** | [`crates/vc-manifold`](crates/vc-manifold) | Single-engine 7-tool CLI + stdio MCP server (`synth`, `superopt`, `verify`, `decompile`, `run`, `link`, `mask`) |
| **Oracle / Corpus CLI** | [`crates/vc-cli`](crates/vc-cli) | `vectorc`: low-level compile, inspect, certifier, oracle server, & parallel corpus generator |
| **Python SDK** | [`sdk/python/`](sdk/python/README.md) | `vectorcompiler`: persistent `ManifoldClient` + `MaskOracle` + Hypothesis property tests |
| **MLX Training & Eval** | [`mlx/`](mlx/) | Apple Silicon MLX training, co-trained LLM latent adapters, & benchmark harnesses |
| **Model Checkpoints** | [`models/`](models/manifest.json) | **11 active hybrid-F16 checkpoints (`25.30 MB` total)**, SHA-256 verified |

---

## Documentation & Release History

- [**Vision & Mission**](docs/VISION.md) · [**`v3.0.0` Roadmap**](docs/ROADMAP.md) · [**`manifold` CLI & MCP Guide**](docs/MANIFOLD_MCP.md) · [**Latent Dynamic Linking**](docs/LATENT_DYNAMIC_LINKING.md) · [**Architecture**](docs/ARCHITECTURE.md)
- [**Program IR v2 & Masking**](docs/PROGRAM_IR.md) · [**MLX & Latent Search**](docs/MLX_AND_LATENT_SEARCH.md) · [**Security & Sandboxing**](docs/SECURITY.md) · [**Development & CI**](docs/DEVELOPMENT.md)
- [**Research Bibliography**](docs/REFERENCES.md) · [**Full Changelog (`v0.1.0`–`v2.5.0`)**](CHANGELOG.md)

Licensed under the [Apache License, Version 2.0](LICENSE) ([`NOTICE`](NOTICE)).
