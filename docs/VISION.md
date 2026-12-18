# Vision & Scope

## The Core Thesis

LLMs reason naturally in continuous hidden states, yet whenever they need deterministic computation we force them to leave latent space, serialize fragile syntax trees token by token into Python/JSON/C text, parse that text back into ASTs, and spin up heavy container sandboxes to run untrusted code.

VectorCompiler / **`manifold`** asks: **what if models stayed in continuous latent space as long as possible, and emitted executable WebAssembly directly through a verifiable compiler waist?**

---

## Why a Narrow Verifiable Wasm Waist Works

Instead of unconstrained code generation, Manifold forces every continuous latent representation through a small, statically typed **Program IR v2 → WebAssembly MVP** bottleneck:

1. **Guaranteed Validity by Construction (`StackMaskState` / `TypedStackMaskState`):** Single-pass stack, type, control-frame, and memory masking ensures **`100.0%` valid IR and Wasm lowering** on every sampled vector — zero parse errors or ill-typed stacks.
2. **Formal Proof + Sandbox Execution (`egg` → Z3 → Wasmtime):** Every candidate or lifted `.wasm` export passes equality-saturation optimization, an adversarial 16-probe behavioral & fuel firewall (`verify_probes`), full-domain Z3 SMT equivalence (`QF_BV` / `QF_UFBV` / `QF_FPBV` / `QF_ABV`), and import/fuel/wall-clock-bounded Wasmtime execution (**5,500+ compiles/sec**, **`0.24 ms`** median `run` roundtrip), emitting signed `DSSEv1` Ed25519 proof receipts.
3. **Human Readability Remains Lazy & Optional:** Source code (`rust`, `python`, `c`, `expr`) is rendered via `manifold decompile` *only* for human inspection and audit.

---

## Honest Status at `v2.0`

- **The verifiable Wasm compiler & hybrid synthesizer work today:** Manifold achieves **`74/80` (`92.5%`, `82.5%` hidden)** on [`TypedBench_v2`](benchmarks/results/typed_bench_v2_v190.json), **`20/20` (`100%`)** Z3-proven repairs on [`RepairBench_v1`](benchmarks/results/repair_bench_v1_v190.json), **`29/29` (`100%`)** certified real offline Rust crates in [`OSS_Crates_v2`](benchmarks/results/oss_crates_v2_results.json) (including `sha2::compress256`), and **`10/10` (`100%`)** end-to-end tasks on live Qwen4 [`AgentBench v6`](benchmarks/results/agent_bench_v6_results.json).
- **Direct frozen-LLM latent → Wasm is still early (`12/40` = `30.0%`):** Mean-pooling mid-layer residual states from a frozen `Qwen2.5-Coder-0.5B` proves the latent signal is real (stronger than context-free Layer-0 embeddings and far above scrambled controls), but crushing a prompt into one vector from an unaware model hits an information bottleneck.

---

## The Path to True In-Latent Compilation (`v2.1+`)

1. **Multi-Token Latent Channel (`LatentResampler`):** Replace single-vector pooling with an $8$-slot transformer resampler extracting compositional `(z_whole, parts)` directly from full hidden-state sequences.
2. **Co-Trained LLM Speaker (`Qwen` LoRA + Wasmtime/Z3 Rewards):** Fine-tune mid-layer LLM adapters jointly with the resampler through the frozen Wasm decoder so the LLM actively organizes its residual stream for Manifold.
3. **Closed-Loop Latent Execution Feedback + Real-Code Distillation:** Route execution failures back as continuous latent deltas (`intact_jump` + `(z_prior, z_spec)` blending) rather than text retries, and scale decoder training with real lifted `#![no_std]` Rust/Wasm functions and `vc-link` capability composition.
