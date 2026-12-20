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

## Current Capabilities & Verification Status

- **Universal Drop-In Executable Modality (`0.301%–0.38%` Params):** Modular `.safetensors` heads attach to frozen open-weight backbones (`15.34M` params / `30.7 MB` on `Qwen3-4B`; `24.13M` core / `50.05 MB` on `Llama-3.1-8B`; `53.20M` full / `114.44 MB` on `Qwen3-14B`) with zero backbone retraining ([`EXECUTABLE_HEAD_SPEC.md`](EXECUTABLE_HEAD_SPEC.md), [`BENCHMARK_CARD_V30.md`](BENCHMARK_CARD_V30.md)).
- **Matched Cross-Backbone & Readout Proof:** On identical `1.5B` prompts, direct latent compilation beats grammar-constrained `LoRA-Wasm` (`32/40` vs. `30/40`) at **`6.4×` lower median latency (`9.8×` p95)** and `0` code tokens. In matched `bf16` evaluation on the 296-task suite, compact `Qwen3-4B` RLOO sets a new `bf16` greedy high (**`136/256`**, `19/23/23` OOD, **`180/296` total**), `Llama-3.1-8B` reaches **`176/296`** (`127/154/154`), and `Qwen3-14B` hits **`184/296`** (`130/160/161`, peaking at **`188/296`** in 4-bit Turn-2).
- **Exact Mid-Forward-Pass Interleaved Readout (`100%` Frozen Backbones):** Single-pass decision gate (`0.092 ms`, `60/60`, `20/20` adversarial) pairs with full-vocabulary adapters on both `Qwen3-4B` (**`2.52 MiB`**, **`20/20` vs. `0/20` base**, `9/10` counterfactual, `6/6` `0.0`-diff bypass, `4/4` dual-KV, `4/4` prose) and `Qwen3-14B` (**`5.04 MB`**, **`20/20` vs. `3/20` base**, `10/10` counterfactual, `6/6` bypass, `4/4` dual-KV, `4/4` prose), plus a promoted `32K` KL speculative drafter (**`56.6%` accept**, `+7.4 pp`, `40/40` parity).
- **Formally Verified Software, Repair & Hardware Stack:** `#![forbid(unsafe_code)]` Rust powers Z3 bump arenas (`12/12`), wavefront multi-function modules (`12/12`, `173` instrs; `6/6` `multi_loop_long`), leak-free `z_obs` repair (`19/22 = 86.4%` vs. `18.2%` blind), Stitch motif compression (`-37.2%` lossless), WASI Preview 2 Component apps (`8/8`, 4 host langs), `DSSEv1` Ed25519 attestations (`10/10`), `vLLM`/`SGLang`/`MLX` KV taps (`1.38×`), aliasing-guarded Wasm SIMD `v128` (`4.01×`), live Metal GPU (`8/8` @ `64K`), and `29/29` certified real Rust crates.
- **Strategic Positioning:** Solve the hard problem locally first (`0`-token Wasm synthesis on Apple Silicon), while keeping the latent ABI (`latent_bin_v1` + `ResidualExtractor` + `.safetensors`) engine-agnostic for frontier labs and public Hugging Face distribution ([`ROADMAP.md`](ROADMAP.md)).

---

## Public Release Roadmap (See [`docs/ROADMAP.md`](ROADMAP.md#upcoming-public-release-milestones))

Core research, formal verification, cross-backbone transfer, and full-vocabulary interleaved readout are complete. Upcoming public release milestones cover the PyPI package and one-command loader, public Hugging Face model ladder, reproducible benchmark dataset, interactive live demo Space, and technical paper.
