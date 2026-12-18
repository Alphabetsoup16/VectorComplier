# Roadmap to `v3.0.0`

VectorCompiler's mission is **true in-latent compilation**: letting models hypothesize, execute, debug, and link verified WebAssembly binaries inside continuous residual space with **0 code tokens emitted** unless a human explicitly requests decompilation.

```mermaid
flowchart LR
  P1["Phase 1: v2.4.0 (Done)<br/>Binary Latent Transport +<br/>Modular synth Engine"] --> P2["Phase 2: v2.5.0 (Done)<br/>True Multi-Turn In-Latent Loop +<br/>Order Contrast Ablation"]
  P2 --> P3["Phase 3: v3.0.0 (Next)<br/>Multi-Function IR Calls +<br/>Stronger Speaker + Unified Typed Stack"]
```

---

## Phase 1 (`v2.4.0`) — Binary Tensor Transport & Modular Architecture ✅

**Goal:** Eliminate JSON float-array serialization bottlenecks and untangle `synth.rs` into clean subsystems so multi-turn LLM↔Manifold training and inference run at native speed.

- **Binary Tensor Channel (`manifold latent-server` / `latent_bin_v1`):** Length-prefixed binary stdio transport accepting raw little-endian `f16`/`f32` `hidden_states` and returning binary `z_prior`, `z_spec`, and `z_obs` (`f32`) feedback tensors (`0.01 ms` ping, `4.69x` smaller wire payload, `100%` exact IR agreement vs JSON — [`latent_transport_v1_results.json`](../benchmarks/results/latent_transport_v1_results.json)).
- **Compact JSON Interop (`hidden_states_f16_b64` + `hidden_states_shape`):** `3.51x` wire compression over MCP JSON-RPC, wrapped in `LatentSession` & `encode_f16_b64` in [`sdk/python`](../sdk/python/README.md).
- **Modular Synthesis Engine:** Split monolithic `ops/synth.rs` (4,232 LOC) into [`crates/vc-manifold/src/ops/synth/`](../crates/vc-manifold/src/ops/synth/mod.rs) (`mod.rs`, `latent.rs`, `typed.rs`, `i32_legacy.rs`) and pruned superseded `mlx/` scripts and `AGENT_INTERFACE.md`.

---

## Phase 2 (`v2.5.0`) — True Multi-Turn In-Latent LLM Refinement ✅

**Goal:** Keep the transformer in continuous latent space *across debugging turns* (feeding Wasmtime execution observations back as soft latent tokens) and establish counterfactual operand-order contrast.

1. **In-Latent Multi-Turn Feedback Loop (`LatentFeedbackProjector`, `models/latent_feedback_proj_v1.safetensors`):**
   - Implemented pure-Rust [`LatentFeedbackProjector`](../crates/vc-bridge/src/latent_adapter.rs) (`latent_feedback_proj_v1`, `< 1e-3` MLX-CPU/Rust parity in `latent_feedback_projector_matches_mlx_parity`) mapping `[z_obs, z_spec, z_spec - z_obs, pass_rate]` into **`4 × 896` soft residual tokens** injected immediately after prompt tokens `0..L` in `H_8` before Qwen layers `8..11` LoRA (`H_12^(2)`).
   - Trained in [`mlx/train_in_latent_feedback.py`](../mlx/train_in_latent_feedback.py) on `1,600` real Turn-1 Wasm rollouts (`1,297` failures + `303` pass anchors): on `PromptLatentBench_v1` (`40` tasks, `0` code tokens — [`in_latent_multiturn_v1_results.json`](../benchmarks/results/in_latent_multiturn_v1_results.json)), **Turn-2 Pure-Neural In-Latent** reaches **`23 / 40` (`57.5%`, `+3` fixed / `0` regressions, `75.6 ms` median)** with `+2` probes and **`22 / 40` (`55.0%`)** with `+4` probes vs Turn-1 `20 / 40` and Raw Qwen2.5 2-turn Python retry (**`20 / 40`**, `64.1` tokens, `154.0 ms`), while **Turn-2 Closed-Loop** reaches **`30 / 40` (`75.0%`)** at `+2` probes and **`37 / 40` (`92.5%`, `224.9 ms`)** at `+4` probes.
2. **Accelerated Channel Training & Minimal-Pair Order Contrast ([`latent_channel_v250_ablation.json`](../benchmarks/results/latent_channel_v250_ablation.json)):**
   - Added `113` counterfactual minimal pairs + directional contrast loss, precomputed `f16` frozen teachers, `mx.compile`, and disk sequence caching (`5m 07s` total sweep). `Ablation B` doubled `OrderSensitivity` from `6 / 20` (`30%`) to **`11 / 20` (`55%`)** (`9 / 10` disambig) with `17 / 40` thorough / `18 / 40` fast zero-shot, cleanly retaining the `20 / 40` `v2.3.0` checkpoint under the strict non-regression gate (`14+/20` Order without ZS trade-off transfers cleanly to Phase 3's `1.5B/3B` speaker scale-up).

---

## Phase 3 (`v3.0.0`) — Compositional Multi-Function Neural Wasm & Unified Stack

**Goal:** Graduate from single leaf functions to full compositional `#![no_std]` Rust/Wasm programs generated from stronger open-weight models, and retire all `i32`-only legacy codepaths.

1. **Multi-Function Compositional IR (`typed_decoder_v3`):**
   - Activate `TYPED_VOCAB_SIZE = 93` (`call_import_0..3` + `call_local_0..3`), leveraging `vc-ir`'s `TypedValConfig.imports` / `helpers` stack-mask support.
   - Curate a lifted `#![no_std]` Rust + `vc-link` mined subroutine training corpus and evaluate on a new `CompositionalBench_v1` suite.
2. **Stronger Open-Weight Speaker (`Qwen2.5-Coder-1.5B` / `3B`):**
   - Scale mid-layer LoRA + `LatentResampler` (dynamic `d_in`) co-training to generalize zero-shot synthesis across natural developer phrasing, keeping strict non-regression gates.
3. **Full Typed Unification & Legacy Retirement:**
   - Migrate `vc-link::synthesize_linked` and legacy `i32` callers onto the typed encoder/decoder pipeline, retiring `i32`-only checkpoints (`decoder_v6_caft`, `spec_encoder_caft_v2`, `llm_contextual_adapter_v1`) and removing `crates/vc-manifold/src/ops/synth/i32_legacy.rs`.
   - Ship synchronized `v3.0.0` Rust crates, Python SDK wheels (`vectorcompiler`), Homebrew formula, and installer scripts.
