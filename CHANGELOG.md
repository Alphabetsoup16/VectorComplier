# Changelog

All notable changes to VectorCompiler (`manifold` + `vectorc` + `vectorcompiler` Python SDK) are documented in this file.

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
