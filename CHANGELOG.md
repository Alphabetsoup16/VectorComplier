# Changelog

All notable changes to VectorCompiler (`manifold` + `vectorc` + `vectorcompiler` Python SDK) are documented in this file.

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
