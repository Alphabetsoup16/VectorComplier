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

## Verified Status at `v4.0.0`

- **Direct Latent Wasm Scaling (`DirectLatentWasmDecoder`, `1.5B` frozen `H_14`, `0` code tokens):** Breaking the `256`-d single-vector bottleneck boosts `Qwen2.5-Coder-1.5B-Instruct-4bit` (`H_14`) from `v3.0.0`'s `15/40` ZS / `8/20` Order to **`29/40` (`72.5%`, `56.92 ms` median, `10/10` disambiguation, `fast`)** zero-shot — **beating raw `1.5B` Python text (`24/40`)** — and **`14/20` (`70.0%`)** `OrderSensitivity` (`thorough`) with zero LoRA weights required ([`direct_latent_decoder_v1_results.json`](../benchmarks/results/direct_latent_decoder_v1_results.json)).
- **Byte/`i64` Slices & Component Model WIT:** `97`-token `TypedStackMaskState` (`i32_load8_u_0`/`i32_store8_0`/`i64_load_0`/`i64_store_0`), fail-closed `expect_memory_hex`/`read_memory_len` memory readback, and Component Model `record`/`list<T>`/`string` WIT emission score **`16/16` (`100.0%`)** on [`SliceBench_v1`](../benchmarks/slice_bench_v1/suite.json).
- **Verifiable Wasm compiler & compositional hybrid synthesizer:** Manifold achieves **`74/80` (`92.5%`, `82.5%` hidden)** on [`TypedBench_v2`](../benchmarks/results/typed_bench_v2_v190.json), **`14/20` (`70.0%`)** hidden on [`CompositionalBench_v1`](../benchmarks/results/compositional_bench_v1_results.json) (`call_local=8/10`, `call_import=6/10` with `typed_decoder_v3`), **`20/20` (`100%`)** Z3-proven repairs in `9.0 ms` median on [`RepairBench_v1`](../benchmarks/results/repair_bench_v1_results.json), **`29/29` (`100%`)** certified real offline Rust crates in [`OSS_Crates_v2`](../benchmarks/results/oss_crates_v2_results.json) (including `sha2::compress256`), and **`10/10` (`100%`)** end-to-end tasks on live Qwen4 [`AgentBench v6`](../benchmarks/results/agent_bench_v6_results.json).
- **Multi-Turn In-Latent & Binary Tensor Channel:** With `LatentFeedbackProjector` (`latent_feedback_proj_v1`), **Turn-2 Pure-Neural In-Latent** (`0.5B`) reaches **`23/40` (`57.5%`, `75.6 ms` median)** and closed-loop feedback reaches **`37/40` (`92.5%`)** ([`in_latent_multiturn_v1_results.json`](../benchmarks/results/in_latent_multiturn_v1_results.json)), while `manifold latent-server` (`latent_bin_v1`) delivers `0.01 ms` ping and `4.69x` smaller wire payloads ([`latent_transport_v1_results.json`](../benchmarks/results/latent_transport_v1_results.json)).

---

## Roadmap Archive (See [`docs/ROADMAP.md`](ROADMAP.md))

Phases `1` (`v2.4.0`), `2` (`v2.5.0`), `3` (`v3.0.0`), and `4` (`v4.0.0`) are shipped on the unified typed stack (`10` active hybrid-F16 checkpoints, `42.40 MB` total).
