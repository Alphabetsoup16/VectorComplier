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

## Verified Status at `v5.0.0`

- **Direct Latent Wasm Scaling (`DirectLatentWasmDecoder` v2 + `direct_feedback_proj_v1`, `1.5B` `H_14`, `0` code tokens):** Breaking the `256`-d single-vector bottleneck + calibrating `temp=0.35` brings `Qwen2.5-Coder-1.5B-Instruct-4bit` (`H_14`) to **`33/40` (`82.5%` thorough, `195.4 ms`)** / **`30/40` (`75.0%` fast, `53.9 ms`, `10/10` disambiguation)** zero-shot — **beating raw `1.5B` Python text (`24/40`)** — with **`14/20` (`70.0%`)** `OrderSensitivity` in both modes, **`31/40`** Turn-2 pure-neural (`direct_feedback_proj_v1`), and **`39/40` (`97.5%`)** pure-Rust closed-loop at +4 probes ([`direct_v2_and_feedback_v500_results.json`](../benchmarks/results/direct_v2_and_feedback_v500_results.json)).
- **Byte/`i64` Slices & True Component Model Binaries:** `97`-token `TypedStackMaskState` (`i32_load8_u_0`/`i32_store8_0`/`i64_load_0`/`i64_store_0`), fail-closed `expect_memory_hex`/`read_memory_len` memory readback, Component Model `record`/`list<T>`/`string` WIT emission, and validated `.component.wasm` binaries (`lower_component` + `cabi_realloc`) score **`16/16` (`100.0%`)** on [`SliceBench_v1`](../benchmarks/slice_bench_v1/suite.json).
- **Verifiable Wasm compiler & compositional hybrid synthesizer:** Manifold achieves **`74/80` (`92.5%`, `82.5%` hidden)** on [`TypedBench_v2`](../benchmarks/results/typed_bench_v2_v190.json), **`14/20` (`70.0%`)** hidden on [`CompositionalBench_v1`](../benchmarks/results/compositional_bench_v1_results.json) (`call_local=8/10`, `call_import=6/10` with `typed_decoder_v3`), **`20/20` (`100%`)** Z3-proven repairs in `9.0 ms` median on [`RepairBench_v1`](../benchmarks/results/repair_bench_v1_results.json), **`29/29` (`100%`)** certified real offline Rust crates in [`OSS_Crates_v2`](../benchmarks/results/oss_crates_v2_results.json) (including `sha2::compress256`), and **`10/10` (`100%`)** end-to-end tasks on live Qwen4 [`AgentBench v6`](../benchmarks/results/agent_bench_v6_results.json).
- **Binary Tensor Channel & Lean Release Assets:** `manifold latent-server` (`latent_bin_v1`) delivers `0.01 ms` ping and `4.69x` smaller wire payloads ([`latent_transport_v1_results.json`](../benchmarks/results/latent_transport_v1_results.json)), while `models/manifest.json` (`schema_version: 2`) keeps git checkouts to `~12 MB` (`5` compact local checkpoints) and SHA-256 auto-fetches larger `1.5B` checkpoints from GitHub Release `models-v5.0.0`.

---

## Roadmap Archive (See [`docs/ROADMAP.md`](ROADMAP.md))

Phases `1` (`v2.4.0`), `2` (`v2.5.0`), `3` (`v3.0.0`), `4` (`v4.0.0`), and `5` (`v5.0.0`) are shipped on the unified typed stack (`5` compact local checkpoints ~`12 MB` in git + `2` release-hosted `1.5B` assets on `models-v5.0.0`).
