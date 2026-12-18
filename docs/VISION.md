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

## Verified Status at `v2.4.0`

- **Verifiable Wasm compiler & hybrid synthesizer:** Manifold achieves **`74/80` (`92.5%`, `82.5%` hidden)** on [`TypedBench_v2`](../benchmarks/results/typed_bench_v2_v190.json), **`20/20` (`100%`)** Z3-proven repairs in `9.0 ms` median on [`RepairBench_v1`](../benchmarks/results/repair_bench_v1_results.json), **`29/29` (`100%`)** certified real offline Rust crates in [`OSS_Crates_v2`](../benchmarks/results/oss_crates_v2_results.json) (including `sha2::compress256`), and **`10/10` (`100%`)** end-to-end tasks on live Qwen4 [`AgentBench v6`](../benchmarks/results/agent_bench_v6_results.json).
- **Direct LLM-Latent → Wasm at parity with text codegen (`0` code tokens):** Rebalanced co-training of `LatentResampler v1` + Qwen2.5-Coder-0.5B layers `8..11` LoRA reaches **`20/40` (`50.0%`)** zero-shot Wasm (`40/40` valid) at **`52.8 ms`** median vs unmodified Qwen2.5 text codegen (`20/40`, `37/40` valid Python, `87.7 ms`, `41.3` mean tokens) — and closed-loop latent feedback climbs to **`29/40` (`72.5%`, `215.8 ms`)** with `+2` I/O cases and **`37/40` (`92.5%`, `103.3 ms`)** with `+4` I/O cases ([`latent_channel_v1_results.json`](../benchmarks/results/latent_channel_v1_results.json), [`latent_feedback_v2_results.json`](../benchmarks/results/latent_feedback_v2_results.json)).
- **Zero-JSON binary tensor channel (`latent_bin_v1`):** `manifold latent-server` streams binary `f16`/`f32` hidden states and binary `z_prior`/`z_spec`/`z_obs` feedback tensors with **`0.01 ms`** ping overhead, **`4.69x`** smaller wire payloads, and **`100%` exact IR agreement** ([`latent_transport_v1_results.json`](../benchmarks/results/latent_transport_v1_results.json)).

---

## Path to `v3.0.0` (See [`docs/ROADMAP.md`](ROADMAP.md))

1. **In-Latent Multi-Turn Loop & Order Contrast (`v2.5.0`):** Feed `[z_obs, z_spec - z_obs]` back into the LLM forward pass as soft latent tokens instead of leaving latent space on retries, and close `OrderSensitivity` (`6/20` → `14+/20`).
2. **Compositional Multi-Function IR (`v3.0.0`):** Enable `call_import` / `call_local` neural decoding (`TYPED_VOCAB_SIZE 85 → 93`), train on real lifted `#![no_std]` Rust crates, and scale to stronger open-weight speakers (`Qwen2.5-Coder-1.5B/3B`).
3. **Full Typed Unification:** Consolidate `vc-link` and legacy `i32` codepaths onto the unified typed stack.
