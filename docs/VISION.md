# Vision & Honest Scope

VectorCompiler explores a practical middle ground between continuous neural reasoning and deterministic systems execution: **keep representation and search continuous ($z \in \mathbb{R}^{256}$), but force every executable action through a narrow, statically typed, capability-free IR waist.**

---

## What Works vs. What Does Not

Revisiting the early draft of this repo surfaced two crucial engineering lessons:

1. **Single-shot raw JSON byte prediction does not work.** Expecting a feed-forward network to emit 300+ exact UTF-8 JSON bytes in one pass fails catastrophically on a single misplaced character ($0.99^{320} \approx 4\%$). Replacing raw byte prediction with a **stack-masked token Transformer (`StackMaskState`)** eliminates syntax and type errors completely (`validate_rate = 100.0%`).
2. **A fixed 256-d vector is an index/search manifold, not a general-purpose replacement for source files.** A single $z \in \mathbb{R}^{256}$ works remarkably well for **bounded DSLs and latent program synthesis** (solving **8/10 VectorBench v1 tasks** and **75.5% `execute_rate` on unseen functions** when paired with CEM search over a VAE-structured latent space), whereas general large-scale software still requires compositional source/AST representations for human review, tooling, and legal accountability.

---

## Where This Architecture Shines

- **Latent Program Search (`LEAPS`-style):** Smooth `IREncoder` VAE manifolds + `SpecEncoder` warm-starts + fast Wasmtime evaluation (`serve-oracle` at 5,000+ compiles/sec).
- **Zero-Trust Micro-Compute for Agents:** An ultra-fast, capability-free Wasm sandbox (`vc-ir` + `vc-lower-wasm` + `vc-verify`) for agent-generated numeric/predicate kernels with microsecond invocation overhead and zero container sprawl.
- **Execution-Grounded RL Environments:** Clean `execute_rate` rewards over deterministic, sandboxed Wasm execution with zero sandbox-escape risk.
