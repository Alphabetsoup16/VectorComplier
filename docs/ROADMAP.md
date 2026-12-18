# Roadmap to `v3.0.0`

VectorCompiler's mission is **true in-latent compilation**: letting models hypothesize, execute, debug, and link verified WebAssembly binaries inside continuous residual space with **0 code tokens emitted** unless a human explicitly requests decompilation.

```mermaid
flowchart LR
  P1["Phase 1: v2.4.0 (Done)<br/>Binary Latent Transport +<br/>Modular synth Engine"] --> P2["Phase 2: v2.5.0 (Next)<br/>True Multi-Turn In-Latent Loop +<br/>Expanded Order Contrast"]
  P2 --> P3["Phase 3: v3.0.0 (Target)<br/>Multi-Function IR Calls +<br/>Stronger Speaker + Unified Typed Stack"]
```

---

## Phase 1 (`v2.4.0`) — Binary Tensor Transport & Modular Architecture ✅

**Goal:** Eliminate JSON float-array serialization bottlenecks and untangle `synth.rs` into clean subsystems so multi-turn LLM↔Manifold training and inference run at native speed.

- **Binary Tensor Channel (`manifold latent-server` / `latent_bin_v1`):** Length-prefixed binary stdio transport accepting raw little-endian `f16`/`f32` `hidden_states` and returning binary `z_prior`, `z_spec`, and `z_obs` (`f32`) feedback tensors (`0.01 ms` ping, `4.69x` smaller wire payload, `100%` exact IR agreement vs JSON — [`latent_transport_v1_results.json`](../benchmarks/results/latent_transport_v1_results.json)).
- **Compact JSON Interop (`hidden_states_f16_b64` + `hidden_states_shape`):** `3.51x` wire compression over MCP JSON-RPC, wrapped in `LatentSession` & `encode_f16_b64` in [`sdk/python`](../sdk/python/README.md).
- **Modular Synthesis Engine:** Split monolithic `ops/synth.rs` (4,232 LOC) into [`crates/vc-manifold/src/ops/synth/`](../crates/vc-manifold/src/ops/synth/mod.rs) (`mod.rs`, `latent.rs`, `typed.rs`, `i32_legacy.rs`) and pruned superseded `mlx/` scripts and `AGENT_INTERFACE.md`.

---

## Phase 2 (`v2.5.0`) — True Multi-Turn In-Latent LLM Refinement & Order Sensitivity

**Goal:** Keep the transformer in continuous latent space *across debugging turns* (feeding Wasmtime execution observations back as soft latent tokens) and close the remaining operand-order gap (`OrderSensitivity`: `6/20` → `14+/20`).

1. **Expanded Leak-Free Minimal-Pair Order Contrast (`40` → `400+` pairs):**
   - Generate asymmetric swapped-operand, shift-direction, unsigned/signed compare, memory-offset, and precedence pairs across `i32`, `i64`, `f32`, and `memory` (excluding all benchmark prompts/IRs).
   - Add an explicit paired directional ranking/cosine margin loss in [`mlx/train_latent_channel.py`](../mlx/train_latent_channel.py) so swapped prompts (`x - y` vs `y - x`) separate reliably inside `LatentResampler` + Qwen LoRA.
2. **In-Latent Multi-Turn Feedback Loop (`LatentFeedbackProjector`):**
   - When Turn 1 fails public cases or Z3 checks over `LatentSession`, map `[z_obs, z_spec - z_obs, pass_rate]` through a tiny projector into `4` soft residual tokens prepended/appended into Qwen layers `8..11` to produce Turn 2 `H_12^(2)` — **zero text tokens emitted between turns**.
   - Benchmark 2-turn in-latent compilation (`0` code tokens) head-to-head against 2-turn raw Qwen text retry on `PromptLatentBench_v1` and `OrderSensitivity`.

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
