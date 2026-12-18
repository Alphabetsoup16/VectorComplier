<div align="center">

![VectorCompiler v5.0.0 Hero Banner](docs/assets/hero-banner.svg)

[![CI](https://github.com/Alphabetsoup16/VectorComplier/actions/workflows/ci.yml/badge.svg)](https://github.com/Alphabetsoup16/VectorComplier/actions/workflows/ci.yml)
[![Rust](https://img.shields.io/badge/Rust-1.97%2B-orange?logo=rust)](rust-toolchain.toml)
[![Apple MLX](https://img.shields.io/badge/Apple%20Silicon-MLX%20%2B%20Safetensors-blue?logo=apple)](mlx/)
[![License](https://img.shields.io/badge/license-Apache--2.0-green.svg)](LICENSE)

**Compile continuous LLM hidden states and specs straight into 100% valid, Z3-proven WebAssembly — without generating source code text.**

[`manifold` CLI & MCP](docs/MANIFOLD_MCP.md) · [`vectorc` Toolchain](crates/vc-cli/README.md) · [Python SDK](sdk/python/README.md) · [Architecture](docs/ARCHITECTURE.md)

</div>

---

## Why VectorCompiler?

Traditional AI coding loops force a neural network to dump rich continuous hidden states into verbose Python or Rust text, parse it back into an AST, and run untrusted code in containers. **VectorCompiler eliminates the text roundtrip:**

- **Direct Latent Compilation (`direct_latent_decoder_v1` v2 + `temp=0.35`):** Cross-attends directly over variable-length Qwen2.5-Coder-1.5B residual streams (`H_14`, `T × 1536`) into a **97-token** stack/type/memory-masked WebAssembly grammar — reaching **`33/40` (`82.5%` thorough) / `30/40` (`75.0%` fast)** zero-shot (**beating raw `1.5B` Python codegen `24/40`**) and **`39/40` (`97.5%`)** Turn-2 closed-loop with `0` code tokens emitted.
- **Guaranteed Valid by Construction:** `TypedStackMaskState` enforces stack types (`i32`, `i64`, `f32`), structured control flow (`block`/`loop`/`if`), linear memory slices (`u8`/`i32`/`i64`), and DAG helper calls at every step (`100.0%` valid `.wasm`).
- **Mathematically Certified & Sandboxed:** Every binary passes `egg` equality saturation, a 16-probe behavioral firewall, full-domain **Z3 SMT** proof (`QF_BV`/`QF_UFBV`/`QF_FPBV`/`QF_ABV`), bounded **Wasmtime** execution with byte/i64 memory readback, and signed **`DSSEv1` Ed25519** receipts — all in **`#![forbid(unsafe_code)]`** Rust.
- **Lazy Human Audit + True WebAssembly Components:** Decompile any module to `rust`, `python`, `c`, or `expr` *only* when a human wants to read it, or emit `.wit` interfaces & validated **Component Model `.component.wasm`** binaries (`emit_component` + `cabi_realloc` for `list<T>` / `string`).

![Latent Compilation vs Text Codegen](docs/assets/latent-vs-text.svg)

---

## Headline Verified Benchmarks (`v5.0.0`)

![VectorCompiler v5.0.0 Benchmark Results](docs/assets/benchmark-results.svg)

| Benchmark | Result | What It Proves | Report |
|---|---:|---|---|
| **Direct Latent Zero-Shot (`PromptLatentBench_v1`, 1.5B v2)** | **33 / 40 (82.5%)** | `thorough`: **`195.4 ms`** median (`fast`: **`30/40 = 75.0%`**, `53.86 ms`), **`0` code tokens**, `100%` valid Wasm; **beats `1.5B` Python text (`24/40`)**; `10/10` disambiguation (`fast`) | [`direct_v2_and_feedback_v500_results.json`](benchmarks/results/direct_v2_and_feedback_v500_results.json) |
| **Operand Order Sensitivity (`direct_latent_decoder_v1` v2)** | **14 / 20 (70.0%)** | Matched across *both* `fast` and `thorough` on frozen `H_14` (`+30 pp` over `v3.0.0` bottleneck `8/20`), preserving asymmetric operands | [`direct_v2_and_feedback_v500_results.json`](benchmarks/results/direct_v2_and_feedback_v500_results.json) |
| **Turn-2 In-Latent & Closed-Loop (`direct_feedback_proj_v1`)** | **39 / 40 (97.5%)** | Pure-neural Turn-2 (`0` search, `0` code tokens) improves `30->31/40`; Pure-Rust Closed-Loop hits **`37/40` (+2 probes)** and **`39/40` (+4 probes)** | [`direct_v2_and_feedback_v500_results.json`](benchmarks/results/direct_v2_and_feedback_v500_results.json) |
| **Byte/i64 Slices & Component Model (`SliceBench_v1`, 16)** | **16 / 16 (100.0%)** | `97`-token slices, fail-closed `expect_memory_hex`, `emit_wit`, & validated **`emit_component` + `cabi_realloc`** (`scalar`/`list<u8>`/`list<s64>`/`string`) | [`slice_bench_v1/suite.json`](benchmarks/slice_bench_v1/suite.json) |
| **Typed Wasm Synthesis (`TypedBench_v2`, 80 tasks)** | **74 / 80 (92.5%)** | `66/80` (`82.5%`) hidden pass across `i32`/`i64`/`f32`/`loop`/memory, `21/23` Rust kernels, `383.48 ms` mean | [`typed_bench_v2_v190.json`](benchmarks/results/typed_bench_v2_v190.json) |
| **Compositional Multi-Function Wasm (`CompositionalBench_v1`, 20)** | **14 / 20 (70.0%)** | `call_local=8/10`, `call_import=6/10` (`typed_decoder_v3`, `611.53 ms` median); `1/20` zero-shot via `DirectLatentWasmDecoder v2` | [`compositional_bench_v1_results.json`](benchmarks/results/compositional_bench_v1_results.json) |
| **Buggy IR Repair (`RepairBench_v1`, 20 tasks)** | **20 / 20 (100.0%)** | `20/20` hidden pass, **`20/20` Z3-proven**, `9.00 ms` median | [`repair_bench_v1_results.json`](benchmarks/results/repair_bench_v1_results.json) |
| **Offline Rust Crate Certification (`OSS_Crates_v2`, 29)** | **29 / 29 (100.0%)** | `sha2::compress256` (`7,110` instrs), `libm`, `adler2`, `base64`, `crc32fast`, `subtle` (`29/29` Z3 + `DSSEv1`) | [`oss_crates_v2_results.json`](benchmarks/results/oss_crates_v2_results.json) |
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

### 3. Python SDK (`sdk/python/`)

```python
from vectorcompiler import ManifoldClient, LatentSession, encode_slice_memory

with ManifoldClient() as mc:
    s = mc.synth("1,2->3; 40,2->42", effort="balanced", decompile="rust")
    cert = mc.superopt(ir=s["module"], verify_probes=True)
    wit = mc.emit_wit(ir=s["module"], package="demo:math@0.5.0", interface="ops")
    comp = mc.emit_component(ir=s["module"], package="demo:math@0.5.0", interface="ops")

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
| **IR & Stack Masks** | [`crates/vc-ir`](crates/vc-ir) | Program IR v2, `97`-token `TypedStackMaskState`, validator, & lazy decompiler (`rust`/`python`/`c`/`expr`) |
| **Wasm Lowering & Lifter** | [`crates/vc-lower-wasm`](crates/vc-lower-wasm) | Deterministic Wasm MVP lowering + multi-function/memory `.wasm` binary lifting |
| **Latent Neural Runtime** | [`crates/vc-bridge`](crates/vc-bridge) | Pure-Rust `.safetensors` inference (`DirectLatentWasmDecoder`, `LatentResampler`, `TypedLatentDecoder`, LTS) |
| **Superopt & Search** | [`crates/vc-refine`](crates/vc-refine) | `egg` equality saturation, constant fitting, structural repair, & typed bottom-up synthesis |
| **Formal SMT Prover** | [`crates/vc-smt`](crates/vc-smt) | Zero-FFI `QF_BV` / `QF_UFBV` / `QF_FPBV` / `QF_ABV` Z3 verification & trace interpreter |
| **Wasmtime & Receipts** | [`crates/vc-verify`](crates/vc-verify) | Fuel/epoch/memory-isolated execution with `invoke_scalar_with_memory_readback` & `DSSEv1` receipts |
| **Dynamic Linker & WIT** | [`crates/vc-link`](crates/vc-link) | Behavioral/semantic symbol search, DAG composition, & Component Model WIT parser/emitter (`record`/`list`/`string`) |
| **Unified CLI & MCP** | [`crates/vc-manifold`](crates/vc-manifold) | `manifold`: 7-tool CLI, MCP stdio server, `mask-server`, & binary `latent-server` (`latent_bin_v1`) |
| **Oracle & Corpus CLI** | [`crates/vc-cli`](crates/vc-cli) | `vectorc`: batch NDJSON `serve-oracle` & parallel `gen-corpus` |
| **Python SDK** | [`sdk/python/`](sdk/python/README.md) | `vectorcompiler`: `ManifoldClient`, `LatentSession`, `MaskOracle`, `encode_slice_memory`, Hypothesis tests |
| **Apple Silicon MLX** | [`mlx/`](mlx/) | MLX GPU trainers (`train_direct_decoder.py`, `train_compositional_v3.py`, `train_in_latent_feedback.py`) |
| **Checkpoints** | [`models/`](models/manifest.json) | **`schema_version: 2`:** `5` lean local checkpoints (`~12 MB` in git) + `2` release-hosted checkpoints (`models-v5.0.0`, SHA-256 auto-fetched to `~/.cache/vectorcompiler/models`) |

---

## Documentation

- [**Roadmap (`v5.0.0`)**](docs/ROADMAP.md) · [**Vision & Thesis**](docs/VISION.md) · [**Architecture**](docs/ARCHITECTURE.md)
- [**`manifold` CLI & MCP Guide**](docs/MANIFOLD_MCP.md) · [**Program IR v2 & Masking**](docs/PROGRAM_IR.md) · [**Latent Dynamic Linking**](docs/LATENT_DYNAMIC_LINKING.md)
- [**MLX Training & Search**](docs/MLX_AND_LATENT_SEARCH.md) · [**Security & Sandboxing**](docs/SECURITY.md) · [**Development & CI**](docs/DEVELOPMENT.md)
- [**Research Bibliography**](docs/REFERENCES.md) · [**Changelog (`v0.1.0`–`v5.0.0`)**](CHANGELOG.md)

Licensed under the [Apache License, Version 2.0](LICENSE) ([`NOTICE`](NOTICE)).
