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
| `SpecEncoderV2 → Masked Transformer` (1-shot greedy) | 3 / 10 | **100.0%** | **100.0%** | 64.3% | **6.11 ms** |
| `Random Mutation` (`vc-refine`, 400 steps) | 4 / 10 | **100.0%** | **100.0%** | 40.0% | 28.93 ms |
| **`SpecEncoderV2 → CEM Latent Search`** (MLX + `serve-oracle`) | **9 / 10** | **100.0%** | **100.0%** | **95.0%** | 40.73 ms |

- **Held-out unseen functions (150 tasks, Phase 2 Set-Transformer + Differentiable Execution Surrogate, [`phase2_results.json`](benchmarks/results/phase2_results.json)):**
  - **1-shot greedy:** jumped from `31.4%` (`6/150`) → **`68.42%`** (**50 / 150** exact unseen functions, +8.3×)
  - **SMC Particle Decoding (`N=32`, zero CEM):** **`89.50%`** (**109 / 150** exact)
  - **`SpecEncoderV2 → CEM`:** jumped from `75.5%` (`62/150`) → **`98.58%`** (**140 / 150** exact unseen functions)
  - **Hybrid LPN Gradient Warm-Start ($E_\phi$) + SMC + CEM:** **`96.13%`** (**132 / 150** exact) in **`47.8` mean oracle evals** (**41% fewer evals** than CEM's `81.4`)
- **Phase 1 & 2 — Anti-Spec-Gaming (`VectorBench v2`, 16 tasks + 64 hidden holdout cases) & E-Graph Superoptimization** ([`benchmarks/results/phase1_results.json`](benchmarks/results/phase1_results.json)):
  - **Naive CEM (public cases only):** passes `13 / 16` public specs, but only `6 / 16` generalize to 64 hidden holdouts (`70.70%` mean holdout) or pass formal equivalence (e.g., `add_i32` spec-games with `a + (b & 3)`).
  - **Neural CEGIS + Rust `egg` E-Graph (`mlx/cegis.py` + `vc-smt`):** Z3 counterexamples eliminate spec gaming—**`11 / 16`** pass **100% of 64 hidden holdouts (`85.55%` mean holdout) AND are formally proven equivalent by Z3** across all $2^{32}/2^{64}$ inputs (`135.02 ms` median latency).
  - **Constrained LLM Logit-Masking (`manifold mask-server` + `mlx/llm_constrained.py`):** **100.0%** (`60/60`) valid IR across both `i32_core` with imports (vs `3.3%` unconstrained) and `typed_wasm` loops/`i64`/linear memory (vs `0.0%` unconstrained, **100.0%** Wasmtime compilation).
  - **`egg` + Z3 *Hacker's Delight* Superoptimization (`benchmarks/superopt_25.json`):** **25 / 25** bloated kernels + `call_import` glue strictly shrunk (`opt_fuel <= orig_fuel`) with **100% Z3 `QF_BV`/`QF_UFBV` formal equivalence**, plus bidirectional core `.wasm` lifting (`lift_wasm_function` / `manifold superopt`).
  - **LILO/Stitch Mining & Neural `ExeDec` ([`phase3_results.json`](benchmarks/results/phase3_results.json)):** `mine_verified_library` extracts and SHA-256-verifies repeated subroutines into `mined.lib`; training `ExeDecPolicy` (`models/exedec_v1.safetensors`) on `23,552` depth-0/depth-1 stack traces raises `EXEDEC_COMPOSITE_TASKS` Z3-proven solve rate from **`1 / 6` → `3 / 6`** (`0 / 6` greedy baseline), including neural depth-1 continuation shrinking `((p0 ^ p1) + (p0 & p1)) * p2` from 10 → 6 tokens `(p0 | p1) * p2`; PPO-clipped GRPO keeps KL `<= 0.027`.
  - **Multi-Function `.wasm` Corpus, Python SDK, & Live `local/qwen4-nvfp4` / Hermes Benchmark ([`phase4_results.json`](benchmarks/results/phase4_results.json), [`phase5_results.json`](benchmarks/results/phase5_results.json)):** Multi-function `helpers` DAG lifting (`CallLocal`), regional `egg` superopt & imperative decompilation over loops/linear memory/locals, typed `i64`/`f32` execution in `manifold_run`, **`sep-CMA-ES` (`27 / 30` held-out unseen, `0.9812` mean execute rate)** & `MAP-Elites`, pure-Python SDK (`sdk/python/`), and compact `manifold_mask` token-stream A/B on live `local/qwen4-nvfp4` achieving **`4 / 4` verified** (`vs 3/4` verbose JSON) with **`3.07×–7.98×` fewer tokens** (`0.42s` for `i64` in 63 tokens).
  - **Release Throughput (`mlx/bench_rust_perf.py`):** Shared Wasmtime `Engine` + 0%-idle epoch ticker + cached `OnceLock` `egg` rules & Safetensors weights sustain **`5,506.9` Wasm compiles/sec**, **`88,110.8` Wasmtime invokes/sec**, **`38,977.5` `mask-server` queries/sec**, and **`0.24 ms`** median MCP `run` latency under `#![forbid(unsafe_code)]` across all 9 workspace crates.
  - **Flexible Constant Synthesis (`vc-refine::const_opt`, [`benchmarks/vectorbench_const/`](benchmarks/vectorbench_const/suite.json)):** Solves arbitrary 32-bit `I32Const` and continuous `F32Const` parameters beyond the 10-entry `I32_CONST_TABLE` (`8 / 8` tasks on `vectorbench_const` with **Z3 formal equivalence**).
  - **250k+ Corpus & Rust Decode Scaling (`vectorc gen-corpus`, [`scale_profile_250k.json`](benchmarks/results/scale_profile_250k.json)):** Pure-Rust parallel corpus generator synthesizes & behaviorally deduplicates **`250,000`** unique IR v2 programs across `0–3` params / arbitrary constants / `i64` / `f32` / loops / memory in **`3.73 s`** (`67,050 unique/sec`), MLX scales at **`7,221 examples/sec`**, and `vc-bridge` CPU decode runs **`0.72 ms`** (`d=128/2L`) → **`1.11 ms`** (`d=128/4L`) → **`8.21 ms`** (`d=256/4L`) → **`23.85 ms`** (`d=384/6L`).
  - **Verified DSP & Audio Kernels (`benchmarks/dsp/`, [`dsp_kernels_results.json`](benchmarks/results/dsp_kernels_results.json)):** `f32_load`/`f32_store` linear-memory ops power 6 Wasmtime-verified kernels (`one_pole_lpf`, `biquad_df1`, `fir_4tap`, `soft_clip`, `rms_energy`, `q15_gain_sat`), matching analytical Butterworth/1-pole transfer functions within `< 1e-4` magnitude error (0.0 error on impulse/step/steady-state LS) + Z3-proven `q15_gain_sat`.
  - **Z3-Verified RLVR `decoder_v3` + `spec_encoder_v3` & Solver Upgrades ([`decoder_v3_results.json`](benchmarks/results/decoder_v3_results.json)):** Direct `v2`-anchored Z3-verified + parsimony PPO-GRPO RLVR on `57,020` `egg`-canonicalized programs (`max_seq_len=24`) lifts held-out `corpus_val` greedy Z3 exact from **`14.0%` → `15.0%`** (`16.4%` → `17.6%` greedy exact) and `dataset_v2` test from **`26.2%` → `26.8%`** greedy (`49.8%` → `50.2%` SMC-8; **`46.6%` → `47.4%`** SMC-8 Z3-proven). Paired with `candidate_ir` repair+CEGIS in `manifold_synth`, multi-round Z3 CEGIS in `manifold_latent_refine`, batch `manifold_run(cases=...)`, and depth-3 MITM bit-twiddling + masked XOR-add synthesis in `vc-refine::const_opt`.
  - **Formal Z3 `QF_FPBV`/`QF_ABV` & Real `rustc` `wasm32-unknown-unknown` Superoptimization ([`rustc_wasm_superopt_results.json`](benchmarks/results/rustc_wasm_superopt_results.json)):** Lifts and Wasmtime-verifies **`10 / 10`** real `#![no_std]` `rustc` kernels (`opt-level=1` & `opt-level=2`; supporting `QF_FPBV` IEEE-754 `f32`, `QF_ABV` byte linear memory + store-to-load forwarding, shift-mask elimination, and `cdylib` stripping), proving **`10 / 10` formally equivalent via Z3** (including `byte_xor_checksum` and `dsp_soft_clip_f32`), shrinking an `883 B` `cdylib` to **`68.4 B` mean** standalone Wasm (`dsp_soft_clip_f32`: `12 → 7` instrs, `62 B`).
  - **Continuous Latent Refinement & Live Qwen4 `AgentBench` ([`agent_bench_results.json`](benchmarks/results/agent_bench_results.json)):** Head-to-head 16-task evaluation on live `local/qwen4-nvfp4` shows `raw_qwen4` passes `15/16` (`0/16` Z3 proofs, `4,075` tokens, `1.82 s`) while `qwen4_plus_manifold` (`v0.4.0`) improves to **`12/16` passed (`12/16` formally Z3-proven**, including `bit_03_sign_mask`, `bit_04_abs_diff`, `4/4` superopt, and `dsp_01..03` including IEEE-754 `QF_FPBV` `dsp_03_soft_clip_f32`) with `14.6%` fewer tokens (`21,934 → 18,739`) and `7.57 s` mean latency.
  - **Shrunk Counterexamples, Trace-Diff Repair, Proof-Carrying Receipts, `QF_UFBV` Contracts, & CAS `IrPatch` (`v0.5.0`, [`gates_v1_results.json`](benchmarks/results/gates_v1_results.json)):** Adds Z3 counterexample coordinate-shrinking, `manifold_run(..., predict_trace=...)` `first_divergence` diffs, fail-closed HMAC-SHA256 `.vcreceipt.json` (`vectorc verify-receipt`), topological `RoutineContract` DAGs + quantifier-free `QF_UFBV` range axioms (`std.bits::{popcnt,clz,ctz}`, `std.math::{sign,isqrt}`), and transactional Compare-and-Swap `IrPatch` AST edits. Live 4-Gate `AgentBench v2` (`local/qwen4-nvfp4`) clears **4 / 4 gates** (`0` hidden wrong answers): Gate 1 **`14 / 16` Z3-proven**, Gate 2 **`3 / 3` CAS edits + `2 / 2` invalid rejected**, Gate 3 **`3 / 3` trace-diff live Z3 repair**, and Gate 4 **`3 / 3` `QF_UFBV` contract Z3 proofs + receipt-verified + `1 / 1` tamper rejected** (`188.33 s`).
  - **Bounded Loop Z3 Unrolling, 4-Decoder Oracle, & `15 / 16` Z3-Proven `AgentBench` (`v0.6.0`, [`loops.rs`](crates/vc-ir/src/loops.rs), [`third_decoder_oracle.rs`](crates/vc-lower-wasm/tests/third_decoder_oracle.rs)):** Adds 5-condition static bounded loop analysis (`DoWhile` + `PreTestWhile`, `MAX_UNROLL_TRIPS = 64`) with symbolic SSA unrolling in `vc-smt` proving looped `byte_xor_checksum`, pointer-walk sums, and `f32` `fir_4tap` formally equivalent in Z3 (and rejecting 1-off buggy loops); cross-verifies `wasm-encoder ↔ wasmparser ↔ wasmprinter/wat ↔ lift_wasm_function ↔ Wasmtime` bit-exact across 4 decoders (+ 5th libFuzzer target); and fixes Depth-2 `d1 × d0` priority in `vc-refine::const_opt`, lifting live `local/qwen4-nvfp4` `qwen4_plus_manifold` parity with `raw_qwen4` at `15 / 16` (`93.75%`) passed & `15 / 16` formally Z3-proven (`v0.6.0`).
  - **Value-Guided Latent Flow, Multi-Type/Memory Concrete SMT Screening, & Verified Program Horizon (`v0.7.0`, [`compose.rs`](crates/vc-link/src/compose.rs), [`flow.rs`](crates/vc-bridge/src/flow.rs), [`value.rs`](crates/vc-bridge/src/value.rs), [`horizon_v1_results.json`](benchmarks/results/horizon_v1_results.json), [`pi1_v4_results.json`](benchmarks/results/pi1_v4_results.json)):**
    - Replaces scalar-only SMT quick-rejection with `eval_concrete_module` / `check_concrete_typed_mismatch` across `i32`, `i64`, `f32`, and linear memory (catching 1-off `fir_4tap` loop mismatches before Z3) and enforces turn-0 `tool_choice="required"` in `AgentBench`.
    - Adds `π1`-inspired pure-Rust `.safetensors` inference: `latent_flow_v1` (3.4M), `value_expert_v1` (1.0M, **0.7906 ROC-AUC** / **0.5537 Spearman** on 11,000 trajectories), and opt-in advantage-conditioned `decoder_v4` (`decoder_v3` remains default after leading greedy Z3 `25.4%` vs `22.4%`); pre-CEM **`flow_value`** top-4 screening solves **`32.2%` (`161/500`) exact / `31.2%` (`156/500`) Z3-exact** on `dataset_v2` in **4 oracle evals/task**.
    - Ships `manifold link compose` (`compose_verified_dag` across CLI, MCP, Python SDK, and Hermes) plus `AgentBench v3 — Verified Program Horizon` on live `local/qwen4-nvfp4`: **`4 / 4` (`100%`) passed & Z3-proven**, reaching **`max_verified_horizon = 6` chained stages** with trace localization/repair and tamper-resistant `.vcreceipt.json` receipts (`v0.7.0` `gates_v1`: Gate 1 `14/16` Z3-proven vs raw `15/16` passed / `0` Z3, Gate 2 `3/3` CAS + `2/2` rejected, Gate 3 `2/3` trace repair, Gate 4 `3/3` contract receipts + tamper reject).
  - **Whole-Module `.wasm` Certifier (`vectorc certify-wasm`), `f64`/`i64` IR v2, `AgentBench v4` Adversarial Edge Cases, Helper-Aware Masks, & Online RECAP (`v0.8.0`, [`certify.rs`](crates/vc-cli/src/certify.rs), [`certify_wasm_v1_results.json`](benchmarks/results/certify_wasm_v1_results.json), [`adversarial_v1_results.json`](benchmarks/results/adversarial_v1_results.json), [`recap_v5_results.json`](benchmarks/results/recap_v5_results.json)):**
    - Adds 11 `f64`/`i64` IR v2 ops (`I64{GtS,LtU,GtU,Load,Store}`, `F64{Load,Store,Neg,Abs,Gt,Lt}`) + Z3 `QF_FPBV`/`QF_ABV` lowering and ships `vectorc certify-wasm`: certifies **`14 / 14` (`14 / 14` formally Z3-proven)** exports compiled from `#![no_std]` `rustc --target wasm32-unknown-unknown` (including IEEE-754 `f64_soft_clip` shrinking `12 → 7` instrs, `62 B`, via `z3 (fp-div congruence)`).
    - Adds compact `manifold_synth`/`superopt`/`link` output (`compact: true` + `ir_sha256`), lifts live `local/qwen4-nvfp4` `gates_v1` to **`4 / 4` gates cleared** with **`3 / 3`** Gate 3 trace repair (`all_gates_passed: true`), and debuts `AgentBench v4` (`adversarial_v1.json`): `qwen4_plus_manifold` passes **`7 / 8` (`87.5%`) & `8 / 8` Z3-proven** vs `raw_qwen4` **`6 / 8` (`75.0%`) & `0 / 8` Z3-proven** (`raw_qwen4` fails `i32` overflow-safe midpoint and IEEE-754 `f64` NaN/negative-zero soft clip).
    - Extends `TypedStackMaskState` with helper-aware `CallLocal` masking across Rust/CLI/MCP/Python SDK (`VOCAB_SIZE = 31` unchanged), trains online RECAP on **`20,534`** trajectories (`mlx/train_v5_recap.py`), and promotes **`value_expert_v2`** as the default critic (**`0.8659` ROC-AUC / `0.5886` Spearman** vs `v1` `0.7906` / `0.5537`), while retaining `latent_flow_v1` (`0.356` vs `0.318`) and `decoder_v3` (`0.478` vs `0.462` SMC-8) under strict held-out promotion gates.
  - **Zero-Alloc Inference, Compact Shorthand IR, Unified `certify-wasm`, & CAFT Joint Decoder (`v0.9.0`, [`transformer.rs`](crates/vc-bridge/src/transformer.rs), [`typed_decoder.rs`](crates/vc-bridge/src/typed_decoder.rs), [`caft_v2_joint_results.json`](benchmarks/results/caft_v2_joint_results.json), [`adversarial_v2_results.json`](benchmarks/results/adversarial_v2_results.json)):**
    - Consolidates `vc-bridge` (`SplitMix64`, `F16`/`BF16` Safetensors decoding, zero-alloc `FlatKvCache`/`StepScratch`), adds `[i32; 64]` stack-only `eval_tokens_i32_fast` + parallel `cem_search` (speeding up `const_synth` from `16.01s → 2.92s`), splits `vc-cli` (`bench_cmd`, `diag_cmd`), extracts shared `mlx/vc_mlx/`, and tracks SHA-256 digests for every checkpoint in [`models/manifest.json`](models/manifest.json).
    - Ships `parse_token_shorthand` (`candidate_tokens`/`ir_tokens`, e.g. `"arg0 arg1 add ret"`) across `vc-ir`, `manifold` CLI/MCP, and `vectorcompiler` Python SDK alongside unified `vc_manifold::certify::certify_wasm_file` (`manifold superopt --all-exports` / `ManifoldClient.certify_wasm`); reduces live `local/qwen4-nvfp4` `AgentBench v4` completion tokens by **`30.96%`** (`11,628 → 8,028`) and mean latency from `9.64s → 6.88s`.
    - Ships **Frontier 1** multi-part prefix CAFT cross-attention (`spec_encoder_caft_v2` + `decoder_v6_caft`), lifting held-out 500-spec greedy solve rate **`23.6% → 27.2%`** and SMC rate **`46.0% → 53.0%`** (promoted default under strict promotion gate with `< 1e-3` MLX/Rust parity).
  - **`v1.0.0` GA — 7 Consolidated Tools, Typed Wasm v2 (`i64`/`f32`/Memory), `8/8` `AgentBench v4`, 11.97 MB F16 Checkpoints, & Ed25519 DSSE Receipts ([`v1_compat.rs`](crates/vc-manifold/tests/v1_compat.rs), [`typed_v2_results.json`](benchmarks/results/typed_v2_results.json), [`adversarial_v3_results.json`](benchmarks/results/adversarial_v3_results.json), [`CHANGELOG.md`](CHANGELOG.md)):**
    - Consolidates `manifold` MCP & CLI to **7 tools** (`synth`, `superopt`, `verify`, `decompile`, `run`, `link`, `mask`) and scopes `vectorc` to **10** low-level oracle/compiler/corpus subcommands.
    - Ships end-to-end **Typed Wasm v2 (`typed_wasm`)** synthesis (`TypedSpecEncoder` + `TypedLatentDecoder`, `TYPED_VOCAB_SIZE = 85`, `typed_cases` in `manifold_synth`, `9,807`-program corpus, and `23` lifted `#![no_std]` Rust→Wasm kernels), generating **`100.0%` valid lowered Wasm** across 50 random latents with `< 1e-2` F16 parity.
    - Completes shorthand (`shr_u`/`>>>`, `lt_u`, `gt_u`) and MDL bit-twiddle priority in `vc-refine::const_opt`, taking live `local/qwen4-nvfp4` on `AgentBench v4` to **`8 / 8` (`100%`) passed & `8 / 8` formally Z3-proven** (`20.13%` fewer completion tokens than v1, vs `raw_qwen4` `4 / 8` / `0` Z3).
    - Slims the **6 active checkpoints** to hybrid `F16` (`23.78 MB → 11.97 MB` total across `models/`) and adds asymmetric **`DSSEv1` Ed25519** signing/verification alongside backward-compatible HMAC-SHA256 receipts, locked under `v1_compat.rs`.
  - **Hardened Verification Stack (`proptest` + `hypothesis` + `libFuzzer` + strict lints):** Workspace `clippy::pedantic`, `deny(unwrap_used, expect_used, unsafe_code)`, differential `proptest` across `lower ↔ lift`, `egg` ↔ Wasmtime/Z3, and `.safetensors`/JSON-RPC/Wasm-text fuzzing (5 `libFuzzer` targets + Python `ruff` + `mypy` + `hypothesis` CI).
  - **`v1.1.0` — Typed Wasm Scale-Up, 63 Lifted Rust Kernels, `TypedBench v1`, & Verified RLVR ([`eval_typed_v1.py`](mlx/eval_typed_v1.py), [`suite.json`](benchmarks/typed_bench_v1/suite.json), [`typed_bench_v1_baseline_v100.json`](benchmarks/results/typed_bench_v1_baseline_v100.json), [`typed_bench_v1_v110.json`](benchmarks/results/typed_bench_v1_v110.json)):**
    - Scales `vectorc gen-corpus --mode typed` `7.1×` (`9,807 → 69,742` unique typed programs) and `#![no_std]` Rust→Wasm `lifted_kernels.json` (`23 → 63` Wasmtime-verified kernels across `i32`, `i64`, `f32`, linear memory, and loops).
    - Trains `typed_spec_encoder_v1` + `typed_decoder_v2` via Stage 1 balanced SFT (24 epochs, I/O subset dropout) + Stage 2 pure-Rust Wasmtime-verified RLVR (`275/500` verified winners, KL-anchored) while keeping hybrid `F16` weights at **`12M`** total (`< 1e-2` F16 parity, `100.0%` valid Wasm lowering).
    - Lifts held-out token accuracy **`0.4181 → 0.6551`**, frozen 60-task multi-op `TypedBench v1` Fast SMC-16 **`25.0% → 46.7%`**, and Full Neural+CEM **`40.0% → 75.0%`** (`45/60`, hidden generalization `26.7% → 48.3%`; `loop_i32` `25.0% → 91.7%`, `memory_i32` `16.7% → 66.7%`, `i32_core` `25.0% → 66.7%`).
  - **`v1.2.0` — Deterministic Typed Synthesis, Clean Canonical Corpus, Typed CEGIS + Repair, 105 Rust Kernels, `TypedBench v2`, & `RepairBench v1` ([`typed_repair.rs`](crates/vc-refine/src/typed_repair.rs), [`typed_bench_v2_v120.json`](benchmarks/results/typed_bench_v2_v120.json), [`repair_bench_v1_results.json`](benchmarks/results/repair_bench_v1_results.json), [`typed_v2_results.json`](benchmarks/results/typed_v2_results.json)):**
    - Fixes `HashMap` nondeterminism in [`typed_decoder.rs`](crates/vc-bridge/src/typed_decoder.rs), replaces ordered probe bias with anti-spec-gaming `SLOT_PERM` probes, adds bit-exact `I64ExtendI32U` lifting, and regenerates a zero-`drop` **`89,220`**-program clean canonical typed corpus.
    - Adds 4-round typed CEGIS (`find_typed_counterexample`), MDL shortest-first particle selection, flexible typed `f32`/`i64` constant fitting (`typed_const_opt`), and pure-Rust structural/constant repair (`typed_repair`).
    - Expands `benchmarks/typed_kernels/lifted_kernels.json` (`63 → 105` Wasmtime-verified Rust kernels; **`102 / 102`** Z3-certified exports, `0` failed) and promotes clean-corpus 24-epoch SFT weights (`12M` hybrid `F16`): **`0.4003 → 0.6912`** clean val token accuracy; **`TypedBench v2`** (`80` clean tasks) Fast SMC-16 **`8.8% → 48.8%`**, Full Neural+CEM **`33.8% → 75.0%`** (`60/80`, hidden **`30.0% → 66.2%`**, Rust kernels **`7/23 → 13/23`**, formal Z3 **`39/59`**); frozen `TypedBench v1` **`73.3%`** (`14/16` Rust kernels); and **`RepairBench v1`** **`20 / 20` (`100.0%`)** solved & Z3-proven (`8.51 ms` median latency).
  - **`v1.3.0` — Typed CAFT v2, `107/109` Kernels, Typed Mixed DAGs, Offline OSS Crate Certifier, `nl_latent_bridge_v1`, & `8/8` `AgentBench v5` ([`typed_bench_v2_v130.json`](benchmarks/results/typed_bench_v2_v130.json), [`certify_kernels_v130.json`](benchmarks/results/certify_kernels_v130.json), [`oss_crates_v1_results.json`](benchmarks/results/oss_crates_v1_results.json), [`prompt_latent_bench_v1_results.json`](benchmarks/results/prompt_latent_bench_v1_results.json), [`agent_bench_v5_results.json`](benchmarks/results/agent_bench_v5_results.json)):**
    - Lifts `I32Extend8S`, `I32Extend16S`, `I32TruncSatF32S`, `BrTable`, and forward-exit `Block`s (`107 / 109` Rust kernels lifted & formally Z3-certified, `0` failed); promotes `typed_program_transformer_caft_v2` multi-part KV typed decoder on `88,312`-program corpus v5 (`TypedBench v2` Fast SMC-16 **`48.8% → 68.8%`**, Full Neural+CEM **`76.2%` (`61/80`), `hidden: 68.8%`**, `RepairBench v1` **`20/20`**).
    - Extends `compose_verified_dag` (`vc-link` + `manifold_link compose`) to mixed `i32`/`i64`/`f32`/memory DAGs with Ed25519 DSSE receipts, certifies **`6 / 18`** scalar exports (`6/6` Z3-proven & DSSE-verified, `12` clean skips, `0` failures) across offline `#![no_std]` upstream crates (`subtle`, `fnv`, `adler2`, `crc32fast`, `libm`), ships `nl_latent_bridge_v1` (`15M` total `models/`, `100%` valid 0-shot Wasm, triple Ambiguous-I/O Disambiguation **`20.0% → 60.0%`**), and clears **`8 / 8` (`100.0%`, `7` Z3-proven)** on live `local/qwen4-nvfp4` `AgentBench v5` vs `raw_qwen4` **`2 / 8` (`25.0%`, `0` Z3)**.
  - **`v1.4.0` — Norm-Layer Weight-Space Sampling & Rerooting Levin Tree Search ([`search_wss_lts_v1_results.json`](benchmarks/results/search_wss_lts_v1_results.json), [`typed_bench_v2_v140.json`](benchmarks/results/typed_bench_v2_v140.json), [`prompt_latent_v1_v140.json`](benchmarks/results/prompt_latent_v1_v140.json), `models/root_lts_rerooter_v1.json`):**
    - Adds Norm-Layer Weight-Space Sampling (`arXiv:2612.27227`) + √LTS tree search (`arXiv:2612.27053`) into `typed_wasm` synthesis, lifting `TypedBench_v2` to **`58/80` (`72.5%`)** Fast SMC-16 and **`62/80` (`77.5%`, `68.8%` hidden)** Full Neural+CEM, and upgrades `nl_latent_bridge_v1` (`mean_last` pooling + scrambled-semantics control `arXiv:2612.26993`) to `4/40` zero-shot / `0.6018` opcode Jaccard / `7/10` Ambiguous-I/O Disambiguation.
  - **`v1.5.0` — INTACT Latent Jumps, REMORY Prompt Cross-Attention + Code2Skill Pruning, Nanolize 16-Probe Firewall, & Budget Metering ([`intact_jump_v1_results.json`](benchmarks/results/intact_jump_v1_results.json), [`prompt_latent_v1_v150.json`](benchmarks/results/prompt_latent_v1_v150.json), [`typed_bench_v1_v150.json`](benchmarks/results/typed_bench_v1_v150.json), [`typed_bench_v2_v150.json`](benchmarks/results/typed_bench_v2_v150.json), [`nl_bridge_grounding_control_v1.json`](benchmarks/results/nl_bridge_grounding_control_v1.json), [`oss_crates_v1_results.json`](benchmarks/results/oss_crates_v1_results.json)):**
    - **INTACT (`arXiv:2607.26056`):** Trains pure-Rust `IntactJumpOperator` (`models/intact_jump_v1.safetensors`, `0.78 MB`) for Direct Latent Jumps + Prior-Guided Local CEM; lifts `TypedBench_v2` Fast SMC-16 **`58/80 → 61/80` (`76.2%`, hidden `62.5% → 66.2%`)** (`4` direct INTACT jumps) and Full Neural+CEM **`62/80 → 63/80` (`78.8%`, hidden `68.8% → 70.0%`)**, while frozen `TypedBench_v1` (`60` tasks) reaches **`38/60` (`63.3%`)** Fast / **`43/60` (`71.7%`, `14/16` Rust kernels)** Full.
    - **REMORY (`arXiv:2610.11287`) + Code2Skill (`arXiv:2609.05571`):** Adds `RemoryMemoryHead` I/O-conditioned byte cross-attention + colliding/outlier prompt pruning (`models/nl_latent_bridge_v1.safetensors`, `2.77 MB`), reaching **`0.6495` val token acc / `1.0000` sig acc / `0.2045` within-cat retrieval@1 (`15.9×` vs scrambled control `0.0129`)**, **`0.7318` zero-shot opcode Jaccard (`40/40` valid Wasm, `4/40` hidden pass, `2/40` exact IR, `45.28 ms` median)**, and **`9/10` (`90.0%`) Ambiguous-I/O Disambiguation** (vs `3/10` I/O-only).
    - **Nanolize (`arXiv:2612.10354`) & Freehand/TokenEconomizer (`budget_ms` + `"meter"`):** Adds original-first 16-probe behavioral + fuel/size firewall (`freeze_firewall`, `6/18` OSS crates certified & DSSE-verified, `0` failed), wall-clock `budget_ms` + `"meter"` telemetry, and fail-closed duplicate-input contradiction guards.
  - **`v1.6.0` — `16/18` Certified OSS Crates (`subtle`/`adler2`/`libm`), Chained INTACT + CEM Consensus, Lexical Literal Grounding, & `80.0%` `TypedBench v2` ([`oss_crates_v1_results.json`](benchmarks/results/oss_crates_v1_results.json), [`intact_jump_v160_results.json`](benchmarks/results/intact_jump_v160_results.json), [`typed_bench_v1_v160.json`](benchmarks/results/typed_bench_v1_v160.json), [`typed_bench_v2_v160.json`](benchmarks/results/typed_bench_v2_v160.json), [`prompt_latent_v1_v160.json`](benchmarks/results/prompt_latent_v1_v160.json), [`repair_bench_v1_v160.json`](benchmarks/results/repair_bench_v1_v160.json)):**
    - **Expanded Core Wasm Scalar & Leaf Shadow-Stack Lifting (`vc-ir`, `vc-lower-wasm`, `vc-smt`, `vc-refine`):** Adds `I32RemU`, `F32Eq`, `F32Copysign`, `I32ReinterpretF32`, `F32ReinterpretI32`, bit-exact `F32Ne`/`F32Le`/`F32Ge` desugarings, and leaf mutable `i32` `GlobalGet/Set(0)` shadow-stack frame lifting while keeping `TYPED_VOCAB_SIZE = 85` unchanged; lifts **`OSS_Crates_v1` from `6/18` → `16/18` (`88.9%`)** certified & formally Z3-proven with `16/16` Ed25519 DSSE receipts and `0` failures (`adler2` `2/2`, `crc32fast` `1/1`, `fnv` `3/3`, `subtle` `4/4`, `libm` `6/8`).
    - **Search, Chained INTACT, Consensus, & Suffix/Wrap Repair:** Adds Step 2 chained INTACT probe, CEM-batch 8-probe consensus, lexical numeric-literal grounding (`extract_prompt_literals`), shortest canonical near-miss repair, and `memory_i32`/`f32` suffix/wrap repair mutations — reaching **`64/80` (`80.0%`, `neural: 71.2%`, `hidden: 56/80 = 70.0%`, `14/23` Rust kernels)** on `TypedBench_v2`, **`39/60` (`65.0%`) Fast / `43/60` (`71.7%`) Full** on `TypedBench_v1`, **`5/40` (`12.5%`, `40/40` valid Wasm, `9/10` disambig)** on `PromptLatentBench_v1`, and **`20/20` (`100.0%`, `10.56 ms` median)** on `RepairBench_v1`.
  - **`v1.7.0` — `18/18` `OSS_Crates_v1`, `28/29` `OSS_Crates_v2`, Qwen4 Layer-0 Adapter (`12/40` Zero-Shot), & `10/10` Live `AgentBench v6` ([`oss_crates_v1_results.json`](benchmarks/results/oss_crates_v1_results.json), [`oss_crates_v2_results.json`](benchmarks/results/oss_crates_v2_results.json), [`qwen4_adapter_v1_results.json`](benchmarks/results/qwen4_adapter_v1_results.json), [`agent_bench_v6_results.json`](benchmarks/results/agent_bench_v6_results.json)):**
    - **Full `18/18` `OSS_Crates_v1` & Expanded `OSS_Crates_v2`:** Generalized multi-level void block lowering (`vc-smt`), nested `return`/`br` unwinding + bit-exact `rotl`/`rotr`/`load8_s`/`load16`/`store16` lifting (`vc-lower-wasm`) push `OSS_Crates_v1` to **`18/18` (`100.0%`, `0` skipped)** and certify **`28/29`** exports across 9 offline crates (`adler2`, `base64`, `byteorder`, `crc32fast`, `fnv`, `hex`, `leb128fmt`, `libm`, `subtle`, plus clean fail-closed skip on `sha2::compress256` `7110 > 4096`), with `100%` Z3 + Nanolize + DSSE on all certified exports.
    - **Qwen4 Layer-0 Latent Adapter & Live `AgentBench v6`:** Maps Qwen4 `token_embd.weight` (`Q8_0`, 2048-d Layer-0) directly into typed Wasm latent space (`models/qwen4_latent_adapter_v1.safetensors`, `1.65 MB`, `< 1e-3` Rust parity), lifting `PromptLatentBench_v1` zero-shot solve rate **`5/40 → 12/40` (`30.0%`, `7/40` exact IR)** with scrambled control `-30.63%` vs `-1.9%`; live Splash `qwen4_plus_manifold` reaches **`10/10` (`100.0%`, `9` Z3-proven)** on `AgentBench v6` vs `raw_qwen4` **`5/10` (`50.0%`, `0` Z3)**.
  - **`v1.8.0` — `29/29` (`100%`) `OSS_Crates_v2` (`sha2::compress256`), Bulk-Memory `MemoryFill`/`MemoryCopy` Lifting, Qwen2.5-Coder Contextual Adapter Ablation, & Streamlined CI ([`oss_crates_v2_results.json`](benchmarks/results/oss_crates_v2_results.json), [`llm_contextual_adapter_v1_results.json`](benchmarks/results/llm_contextual_adapter_v1_results.json), [`train_typed_v2.py`](mlx/train_typed_v2.py)):**
    - **Full `29/29` (`100.0%`) `OSS_Crates_v2`:** Raises `MAX_BODY_INSTRS`/`MAX_UNROLLED_INSTRS` (`4,096 → 16,384`) and `MAX_DECLARED_LOCALS` (`64 → 1,024`), adds SMT-unrollable bit-exact `MemoryFill`/`MemoryCopy` desugarings verified byte-for-byte in Wasmtime, adds adaptive Z3 `-T:10` + sound `z3+reflexive-ast` + fail-closed rewrite fallback, and certifies all **`29/29`** offline exports (`18/18` `OSS_Crates_v1` + `10/10` crates in `v2` including `7,110`-instr `sha2_compress_first_word` proved formally by Z3 with Nanolize firewall & Ed25519 `DSSEv1` receipt, `0` skipped, `0` failed).
    - **Contextual Residual-Stream Adapter Ablation:** Trains pure-MLX 4-bit `Qwen2.5-Coder-0.5B-Instruct-4bit` contextual adapter across Layer 0 mean (`0.6620` val tok, `12/40` zero-shot), Layer 12 last (`0.5798` val tok, `6/40` zero-shot, centered order cosine `0.7731` vs Layer-0 `0.9778`, promoted as `models/llm_contextual_adapter_v1.safetensors`, `1.08 MB`, `< 1e-3` Rust parity), and Layer 24 last (`0.6061` val tok, `5/40` zero-shot).
    - **Continual CAFT v2 Warm-Start, Search/Repair, & Faster CI:** Adds `--extra-corpus-dir` dedup + `--init-enc`/`--init-dec` warm-starting in `train_typed_v2.py`, MDL parsimony consensus weighting + pointer-mask repair (matching `v1.6.0`'s `64/80` `TypedBench_v2` / `43/60` `TypedBench_v1` / `20/20` `RepairBench_v1` with zero regressions, retaining `v1.6.0` checkpoints under the strict promotion gate), and streamlined single-build CI/Release workflows.
  - **`v1.9.0` — `92.5%` `TypedBench_v2` (`82.5%` Hidden), Typed OE-BU + STUN `Select`, `layer_12_mean` Contextual Adapter, & STaR Replay Trainer ([`typed_enum.rs`](crates/vc-refine/src/typed_enum.rs), [`typed_bench_v2_v190.json`](benchmarks/results/typed_bench_v2_v190.json), [`typed_bench_v1_v190.json`](benchmarks/results/typed_bench_v1_v190.json), [`repair_bench_v1_v190.json`](benchmarks/results/repair_bench_v1_v190.json), [`llm_contextual_adapter_v1_results.json`](benchmarks/results/llm_contextual_adapter_v1_results.json)):**
    - **Budgeted Typed OE-BU, STUN `Select`, & Bounded Smooth Repair:** Adds MDL-ordered Observational-Equivalence Bottom-Up synthesis (`synthesize_typed_bottom_up`) with bitmask-unified `try_select_stun` (canonical `max`/`min` self-comparison pass + general condition masks), check-only Depth-2/3 evaluation, bounded `p0`/`p1` memory loads, smooth wall-clock-bounded 2-edit repair (`45 ms` release), and post-repair MDL simplification — lifting **`TypedBench_v2` (`80` tasks) Full Neural+CEM from `64/80` (`80.0%`) → `74/80` (`92.5%`)** and **hidden pass `56/80` (`70.0%`) → `66/80` (`82.5%`, `overfit: 8`, `21/23` Rust kernels)** while cutting mean latency **`450.65 ms → 383.48 ms`** (`Fast SMC-16: 61/80 = 76.2%, 200.15 ms`), **`TypedBench_v1` Full `43/60 → 50/60` (`83.3%`, `16/16` Rust kernels, `56.7%` hidden)**, and **`RepairBench_v1` at `20/20` (`100.0%`, `9.43 ms` median)**.
    - **`layer_12_mean` Contextual Adapter & Verified STaR Replay Trainer:** Runs 5-representation 35-epoch ablation across `Qwen2.5-Coder-0.5B-Instruct-4bit` (`12,303` prompts) and promotes **`layer_12_mean`** (`models/llm_contextual_adapter_v1.safetensors`, `1.36 MB`, `0.7119` val tok acc, `12/40` zero-shot / `9/40` exact IR, `8/10` disambig, `8/20` order sensitivity); adds `--star-replay-ratio 0.75` + Stage-2 snapshot protection to `train_typed_v2.py` while retaining `v1.6.0` neural weights under the strict non-regression promotion gate.
- **MLX ↔ Pure-Rust parity:** **100% exact** token-for-token agreement across all 6 checked-in latent fixtures (`z_add.json`, `z_mul.json`, `z_const42.json`, `z_max_i32.json`, `z_relu_i32.json`, `z_abs_i32.json`) and `< 1e-3` Set-Transformer encoder parity (`SafetensorsSpecEncoder`).

---

## Quickstart (5 Minutes)

### 0. Install in 10 Seconds (`curl`, `Homebrew`, or `Python SDK`)

```bash
# Direct SHA-256-verified installer (macOS arm64 & Linux x86_64)
curl -fsSL https://raw.githubusercontent.com/Alphabetsoup16/VectorComplier/main/scripts/install.sh | sh

# Or install via Homebrew tap
brew install Alphabetsoup16/tap/manifold

# 30-second interactive demo (`synth -> Z3 -> superopt + Nanolize + DSSE -> verify -> Wasmtime run`)
bash scripts/demo.sh

# Synthesize + Z3-prove + candidate_ir/tokens repair + typed synthesis + superoptimize real rustc .wasm
manifold synth --io "0->13; 1->20; -2->-1; 10->83" --decompile rust
manifold run --ir kernel.vcir --cases-json '[{"args":[1,2],"expect_i32":3},{"args":[40,2],"expect_i32":42}]'
manifold synth --io "1,2->3; 40,2->42; -5,5->0" --candidate-tokens "arg0 arg1 add ret" --solver z3
manifold superopt --wasm target/wasm32-unknown-unknown/release/kernels.wasm --export u32_hash_mix --json
manifold verify --receipt kernel.vcreceipt.json --wasm kernel.wasm --public-key "<ed25519-hex-or-b64>"
```

```bash
# Python SDK (set MANIFOLD_AUTO_DOWNLOAD=1 to fetch the verified GitHub Release binary automatically)
pip install -e sdk/python
```

### 1. Zero-Python Single-Binary Latent Synthesis (`vectorc synth` & `decompile`)

Requires Rust `1.97+` (pinned via [`rust-toolchain.toml`](rust-toolchain.toml)). Uses the checked-in `.safetensors` weights directly in pure Rust—zero Python, zero ONNX, zero containers:

```bash
# One-liner pure-Rust synthesis + egg optimization + optional CEGIS + lazy Rust view
cargo run --release --locked -p vc-cli -- synth \
  --io "3,4->12; -2,5->-10; 0,9->0; 6,7->42" \
  --ref-ir benchmarks/programs/mul.vcir \
  --decompile rust

# Decode a saved latent vector z ∈ R^256 into validated Program IR + Wasm
cargo run --locked -p vc-manifold -- synth --io "1,2->3; 40,2->42" --wasm-out /tmp/decoded_add.wasm --out /tmp/decoded_add.vcir

# Render a lazy human-readable view (expr | rust | python | c) from any .vcir module
cargo run --locked -p vc-cli -- decompile -i benchmarks/programs/clear_lsb_i32.vcir --lang rust

# Latent Dynamic Linking: synthesize Hamming distance (std.bits::popcnt(a ^ b)) & run capability-gated Wasm
cargo run --locked -p vc-manifold -- synth --link-builtin --io "10,12->2; 15,0->4; 42,42->0; 255,15->4" --decompile rust --wasm-out /tmp/hamming.wasm
cargo run --locked -p vc-cli -- run -i /tmp/hamming.wasm --link-builtin -a 15,240 --expect 8

# Execute lowered Wasm under fuel metering
cargo run --locked -p vc-cli -- run -i /tmp/decoded_add.wasm -e run -f 100000 -a 40,2 --expect 42

# Standalone `manifold` CLI & Model Context Protocol (MCP) stdio server (shared engine)
cargo run --locked -p vc-manifold -- synth --link-builtin --io "10,12->2; 15,0->4; 42,42->0; 255,15->4" --decompile rust
cargo run --locked -p vc-manifold -- mcp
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
| Semantic IR & Mask | [`crates/vc-ir`](crates/vc-ir/README.md) | Program IR v2 AST (`imports`, `loop`/`br`/`br_if`, `i64`, `f32`, `i32_load`/`i32_store`, `f32_load`/`f32_store`), validator, `decompile`, `StackMaskState`, `DynamicStackMaskState` & `TypedStackMaskState` |
| Wasm Lowering | [`crates/vc-lower-wasm`](crates/vc-lower-wasm/README.md) | Bidirectional IR ↔ core `.wasm` compiler & lifter (`wasm-encoder` + `wasmparser`) with imports, loops, `i64`, `f32`, & memory |
| Wasmtime Sandbox | [`crates/vc-verify`](crates/vc-verify/README.md) | `WasmPolicy` allowlists (imports + bounded memory), `HostRegistry`, fuel-used metering, `Condvar` watchdog, & HMAC-SHA256 / `DSSEv1` Ed25519 receipts |
| Neural Bridge | [`crates/vc-bridge`](crates/vc-bridge/README.md) | Zero-dependency `.safetensors` parser (`F32`/`F16`/`BF16`), `SafetensorsSpecEncoder` (CAFT), `TypedSpecEncoder`, `SafetensorsLatentDecoder`, & `TypedLatentDecoder` |
| Search & E-Graph | [`crates/vc-refine`](crates/vc-refine/README.md) | `egg` equality saturation (`superopt_25`), `const_opt` flexible arbitrary-constant & MDL bit-twiddle synthesis, `call_import` nodes, & IR refiner |
| SMT & Fuzz Oracle | `crates/vc-smt` | Zero-FFI `QF_BV`, `QF_UFBV`, `QF_FPBV`, & `QF_ABV` SMT-LIB2 lowering (Z3/Bitwuzla), `eval_trace` (`TraceStep`), & host-aware fuzzer |
| Latent Linker | `crates/vc-link` | **Latent Dynamic Linking:** `.wasm`/`.wit`/`std.*` indexing, LILO/Stitch `mine_verified_library`, residual synthesis, & verified multi-stage `compose` DAGs |
| CLI & MCP Server | `crates/vc-manifold` | **`manifold` CLI + MCP stdio server + `mask-server`:** consolidated 7-tool engine (`synth`, `superopt`, `verify`, `decompile`, `run`, `link`, `mask`), strict schemas, resources & prompts |
| Operator CLI | [`crates/vc-cli`](crates/vc-cli/README.md) | `vectorc`: `compile`, `run`, `validate`, `inspect`, `digest`, `check`, `eval`, `bench`, `serve-oracle`, `gen-corpus` |
| Python SDK & Releases | [`sdk/python/`](sdk/python/README.md) | Pure-Python `vectorcompiler` (`ManifoldClient`, `MaskOracle`, `ensure_manifold_binary`, `apply_mask_to_logits`), `hypothesis` suite & [`Alphabetsoup16/homebrew-tap`](https://github.com/Alphabetsoup16/homebrew-tap) |
| Apple MLX Stack | [`mlx/`](mlx/) | Shared `vc_mlx/`, `train_v7_caft_joint`, `train_typed_v2`, `bench_adversarial_v1`, `bench_gates_v1`, `bench_horizon_v1`, `quantize_f16` |
| Trained Weights | [`models/`](models/) | Checked-in **10 hybrid-F16 checkpoints (`19.03 MB` total)**: `spec_encoder_caft_v2`, `decoder_v6_caft`, `latent_flow_v1`, `value_expert_v2`, `typed_spec_encoder_v1`, `typed_decoder_v2`, `nl_latent_bridge_v1`, `intact_jump_v1`, `qwen4_latent_adapter_v1`, & `llm_contextual_adapter_v1` (plus `root_lts_rerooter_v1.json`; SHA-256 tracked in `models/manifest.json`) |

---

## Documentation

| Guide | Contents |
|---|---|
| [Architecture](docs/ARCHITECTURE.md) | Dual-loop boundaries, `.safetensors` Transformer layout, `serve-oracle` NDJSON protocol |
| [Latent Dynamic Linking](docs/LATENT_DYNAMIC_LINKING.md) | `.wasm`/`.wit`/`std.*` latent indexing, compositional residual linking, `QF_UFBV` proofs & allowlists |
| [`manifold` CLI & MCP Server](docs/MANIFOLD_MCP.md) | Single-source-of-truth `manifold` CLI + stdio MCP server config, schemas, resources & prompts |
| [Program IR v2 & Token Masking](docs/PROGRAM_IR.md) | Complete IR v2 instruction set, 31-token vocabulary, `StackMaskState` invariant |
| [MLX Training & Latent Search](docs/MLX_AND_LATENT_SEARCH.md) | Dataset generation, joint VAE + `SpecEncoder` training, CEM search, Rust parity |
| [VectorBench & Results](docs/VECTORBENCH.md) | VectorBench v0 & v1 task suites, metrics (`execute_rate`), full experimental breakdown |
| [Agent Compiler Interface](docs/AGENT_INTERFACE.md) | Machine-readable JSON contracts (`validate`, `explain`, `fix --plan`, `agent-repair`) |
| [Security & Sandboxing](docs/SECURITY.md) | Threat model, `WasmPolicy`, fuel/epoch limits, fail-closed Safetensors parsing |
| [Development & CI](docs/DEVELOPMENT.md) | Local setup (Rust 1.91 + Python 3.13 MLX), scripts, schema validation, CI jobs |
| [Vision & Scope](docs/VISION.md) | Why narrow verifiable waists matter and honest limits of latent program synthesis |

---

## Roadmap

- **Completed (`v0.1.0` – `v1.9.0`):** Deterministic stack-masked Wasm synthesis (`vc-ir` + `vc-lower-wasm` + `vc-verify`), `egg` superoptimization & `QF_BV`/`QF_UFBV`/`QF_FPBV`/`QF_ABV` Z3 proofs (`vc-smt`), CAFT multi-part typed models, Latent Dynamic Linking & multi-stage DAGs (`vc-link`), consolidated 7-tool `manifold` CLI/MCP + `vectorcompiler` Python SDK, √LTS + Norm-Layer WSS (`v1.4.0`), INTACT + REMORY + Nanolize + `budget_ms` (`v1.5.0`), `16/18` OSS crates + chained INTACT (`v1.6.0`), `18/18` `OSS_Crates_v1` + Qwen4 Layer-0 adapter + `10/10` live `AgentBench v6` (`v1.7.0`), `29/29` (`100%`) `OSS_Crates_v2` + `MemoryFill`/`MemoryCopy` bulk-memory lifting (`v1.8.0`), and **`92.5%` (`74/80`) `TypedBench_v2` (`82.5%` hidden, `383.48 ms` mean) + typed OE-BU / STUN `Select` / smooth bounded repair + `layer_12_mean` contextual adapter + STaR replay trainer (`v1.9.0`)**.
- **Next (`v1.10.0+`):** Multi-token pooling (`mean_last`) contextual hooking across decoder layers during live generation, compositional inter-function subroutine outlining on >16k-instr Wasm binaries, GitHub Actions certifier Action, and closed-loop online INTACT + REMORY distillation from verified Wasmtime receipts.

---

## License

Licensed under the [Apache License, Version 2.0](LICENSE). See [NOTICE](NOTICE) for attribution.
