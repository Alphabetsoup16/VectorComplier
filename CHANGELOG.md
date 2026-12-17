# Changelog

All notable changes to VectorCompiler (`manifold` + `vectorc` + `vectorcompiler` Python SDK) are documented in this file.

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
