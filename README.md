<div align="center">

![VectorCompiler Hero Banner](docs/assets/hero-banner.svg)

[![CI](https://github.com/Alphabetsoup16/VectorComplier/actions/workflows/ci.yml/badge.svg)](https://github.com/Alphabetsoup16/VectorComplier/actions/workflows/ci.yml)
[![Rust](https://img.shields.io/badge/Rust-1.97%2B-orange?logo=rust)](rust-toolchain.toml)
[![Apple MLX](https://img.shields.io/badge/Apple%20Silicon-MLX%20%2B%20Safetensors-blue?logo=apple)](mlx/)
[![License](https://img.shields.io/badge/license-Apache--2.0-green.svg)](LICENSE)

**A stack-masked latent program synthesis compiler & sandboxed WebAssembly oracle.**  
Train and search in continuous latent space on Apple Silicon (**MLX**), then decode and execute deterministically in **zero-FFI pure Rust** (**`.safetensors` → Program IR v2 → Wasmtime**).

</div>

---

## Why VectorCompiler?

Neural models reason naturally in continuous latent space ($z \in \mathbb{R}^{256}$), but raw text or JSON generation is brittle: a single misplaced character breaks parsing or typechecking, and executing arbitrary generated code requires heavy container sandboxes.

VectorCompiler resolves both bottlenecks with a **two-part narrow waist**:

1. **Guaranteed-Valid Decoding (`vc_ir::tokens::StackMaskState`)** — Instead of emitting fragile raw JSON bytes, a causal Transformer predicts discrete Program IR tokens (`VOCAB_SIZE = 31`). At every autoregressive step, a finite-horizon stack automaton masks out underflows, out-of-bounds parameter reads, and unreachable stack depths—guaranteeing **`100.0%` static validity and Wasm compilation by construction**.
2. **Zero-FFI Safetensors + Fuel-Metered Wasmtime** — `vc-bridge` loads `.safetensors` weights directly in `#![forbid(unsafe_code)]` Rust (zero ONNX Runtime, zero Python at deploy time), lowers validated IR into import-free Wasm MVP, and executes in `vc-verify` under hard **fuel**, **epoch wall-clock**, and **capability** bounds at **~5,000+ compiles/sec** via `vectorc serve-oracle`.

![Dual-Loop Architecture](docs/assets/architecture-pipeline.svg)

---

## Stack-State Masking by Construction

![Stack-State Masking](docs/assets/stack-masking.svg)

Every discrete token sequence emitted under [`StackMaskState`](crates/vc-ir/src/tokens.rs) maintains the finite-horizon reachability invariant `depth - 1 <= remaining_steps` (and `depth == 1` at `return`). Verified across 5,000+ `proptest` rollouts and every MLX/Rust decode run: **zero parse failures, zero stack errors**.

---

## Measured Benchmark Results

Evaluated on **VectorBench v1** (10 tasks spanning arithmetic, bitwise masks, comparisons, and branchless `select` conditionals) and **150 held-out unseen functions** from [`benchmarks/results/vectorbench_v1_results.json`](benchmarks/results/vectorbench_v1_results.json) on Apple Silicon (`Device(gpu, 0)`):

![Benchmark Results](docs/assets/benchmark-results.svg)

| Method | VectorBench v1 Solved | `validate_rate` | `compile_rate` | `execute_rate` | Median Latency |
|---|---:|---:|---:|---:|---:|
| `SpecEncoder → Masked Transformer` (1-shot greedy) | 1 / 10 | **100.0%** | **100.0%** | 33.7% | **5.07 ms** |
| `Random Mutation` (`vc-refine`, 400 steps) | 4 / 10 | **100.0%** | **100.0%** | 40.0% | 27.75 ms |
| **`SpecEncoder → CEM Latent Search`** (MLX + `serve-oracle`) | **8 / 10** | **100.0%** | **100.0%** | **92.5%** | 59.26 ms |

- **Held-out unseen functions (150 tasks):** Greedy masked decode hits **31.4%** (`6/150` exact); CEM search in $z \in \mathbb{R}^{256}$ reaches **75.5%** `execute_rate` (**62 / 150** exact unseen programs solved).
- **Phase 1 — Anti-Spec-Gaming (`VectorBench v2`, 16 tasks + 64 hidden holdout cases) & E-Graph Superoptimization** ([`benchmarks/results/phase1_results.json`](benchmarks/results/phase1_results.json)):
  - **Naive CEM (public cases only):** passes **11 / 16** public specs, but only **4 / 16** generalize to 64 hidden holdouts (`0.6025` mean holdout) or pass formal equivalence (e.g., `add_i32` cheats with `a + (b & 3)`).
  - **Neural CEGIS + Rust `egg` E-Graph (`mlx/cegis.py` + `vc-smt`):** Z3 counterexamples eliminate spec gaming—**10 / 16** pass **100% of 64 hidden holdouts AND are formally proven equivalent by Z3** across all $2^{32}/2^{64}$ inputs (`add_i32` `0.19 → 1.00`, `max_i32` `0.80 → 1.00`, `relu_i32` `0.97 → 1.00`, `neg_i32` `0.98 → 1.00`, `clear_lsb_i32` `0.33 → 1.00`, `sign_mask_i32` `0.55 → 1.00` discovering tighter `a >> -1`).
  - **`egg` E-Graph Wasm Superoptimization:** 6 / 6 bloated IR benchmarks shrunk (**12→4**, **8→2** instructions) with **100% Z3 formal equivalence proofs** (`vectorc optimize` + `vectorc equiv`); offline canonicalization compressed **4,196** programs in `dataset_v2.json` (**1,870** tokens saved).
- **MLX ↔ Pure-Rust parity:** **100% exact** token-for-token agreement across all 6 checked-in latent fixtures (`z_add.json`, `z_mul.json`, `z_const42.json`, `z_max_i32.json`, `z_relu_i32.json`, `z_abs_i32.json`).

---

## Quickstart (5 Minutes)

### 1. Pure-Rust Latent Decode → Wasm → Execute

Requires Rust `1.97+` (pinned via [`rust-toolchain.toml`](rust-toolchain.toml)). Runs with the checked-in trained checkpoint [`models/decoder_v1.safetensors`](models/decoder_v1.safetensors):

```bash
# Decode a latent vector z ∈ R^256 into validated Program IR + Wasm (pure Rust, zero FFI)
cargo run --locked -p vc-cli -- decode-z \
  -z benchmarks/fixtures/z_add.json \
  -o /tmp/decoded_add.vcir \
  --wasm-out /tmp/decoded_add.wasm \
  --decoder safetensors \
  --weights models/decoder_v1.safetensors \
  --params 2

# Execute the lowered Wasm under fuel metering
cargo run --locked -p vc-cli -- run -i /tmp/decoded_add.wasm -e run -f 100000 -a 40,2 --expect 42

# Score against VectorBench v1
cargo run --locked -p vc-cli -- eval \
  -i /tmp/decoded_add.vcir \
  --suite benchmarks/vectorbench_v1/suite.json \
  --task add_i32 --json
```

### 2. Apple Silicon MLX Training & CEM Latent Search

Requires Apple Silicon macOS and Python 3.10–3.14 (Python 3.13 recommended):

```bash
# Build release vectorc for fast NDJSON serve-oracle throughput
cargo build --release -p vc-cli --locked

# Set up MLX environment
python3.13 -m venv mlx/.venv
mlx/.venv/bin/pip install -r mlx/requirements.txt

# 1) Generate semantically deduplicated dataset via Wasmtime (~12s for 12.7k programs)
mlx/.venv/bin/python mlx/gen_dataset.py

# 2) Train SpecEncoder + IREncoder VAE + LatentProgramTransformer on Metal GPU (~2 min)
mlx/.venv/bin/python mlx/train_mlx.py --epochs 90 --batch-size 128

# 3) Verify MLX <-> Rust parity & benchmark VectorBench v1 + held-out test split
mlx/.venv/bin/python mlx/eval_mlx.py
```

---

## Workspace Map

| Component | Path | Role |
|---|---|---|
| Semantic IR & Mask | [`crates/vc-ir`](crates/vc-ir/README.md) | Program IR v2 AST, stack validator, `VCIR_*` diagnostics, 31-token `StackMaskState` |
| Wasm Lowering | [`crates/vc-lower-wasm`](crates/vc-lower-wasm/README.md) | Deterministic, import-free IR → Wasm MVP emitter (`wasm-encoder`) |
| Wasmtime Sandbox | [`crates/vc-verify`](crates/vc-verify/README.md) | `WasmPolicy` preflight, fuel metering, epoch wall-clock preemption |
| Neural Bridge | [`crates/vc-bridge`](crates/vc-bridge/README.md) | Zero-dependency `.safetensors` parser & KV-cached `SafetensorsLatentDecoder` |
| Search & E-Graph | [`crates/vc-refine`](crates/vc-refine/README.md) | `egg` equality saturation (`vectorc optimize`) + random IR mutation baseline (`vectorc synthesize`) |
| SMT & Fuzz Oracle | `crates/vc-smt` | Zero-FFI `QF_BV` SMT-LIB2 lowering (Z3/Bitwuzla CLI) + deterministic bitvector fuzzer (`vectorc equiv`) |
| Operator CLI | [`crates/vc-cli`](crates/vc-cli/README.md) | `vectorc`: `decode-z`, `compile`, `optimize`, `equiv`, `eval`, `check`, `agent-repair`, `serve-oracle` |
| Apple MLX Stack | [`mlx/`](mlx/) | Canonicalized dataset gen, DeepSets `SpecEncoder`, VAE, CEM, Neural CEGIS (`cegis.py`), SOAR Hindsight replay |
| Trained Weights | [`models/`](models/) | Checked-in `decoder_v1.safetensors` (2.2 MiB) & `spec_encoder_v1.safetensors` |

---

## Documentation

| Guide | Contents |
|---|---|
| [Architecture](docs/ARCHITECTURE.md) | Dual-loop boundaries, `.safetensors` Transformer layout, `serve-oracle` NDJSON protocol |
| [Program IR v2 & Token Masking](docs/PROGRAM_IR.md) | Complete IR v2 instruction set, 31-token vocabulary, `StackMaskState` invariant |
| [MLX Training & Latent Search](docs/MLX_AND_LATENT_SEARCH.md) | Dataset generation, joint VAE + `SpecEncoder` training, CEM search, Rust parity |
| [VectorBench & Results](docs/VECTORBENCH.md) | VectorBench v0 & v1 task suites, metrics (`execute_rate`), full experimental breakdown |
| [Agent Compiler Interface](docs/AGENT_INTERFACE.md) | Machine-readable JSON contracts (`validate`, `explain`, `fix --plan`, `agent-repair`) |
| [Security & Sandboxing](docs/SECURITY.md) | Threat model, `WasmPolicy`, fuel/epoch limits, fail-closed Safetensors parsing |
| [Development & CI](docs/DEVELOPMENT.md) | Local setup (Rust 1.91 + Python 3.13 MLX), scripts, schema validation, CI jobs |
| [Vision & Scope](docs/VISION.md) | Why narrow verifiable waists matter and honest limits of latent program synthesis |

---

## License

Licensed under the [Apache License, Version 2.0](LICENSE). See [NOTICE](NOTICE) for attribution.
