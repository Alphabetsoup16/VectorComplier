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

## Verified Status at `v6.0.0`

- **Local-LLM-First Live Runtime ([`LOCAL_LLM_RUNTIME.md`](LOCAL_LLM_RUNTIME.md)):** VectorCompiler runs live against local 4-bit MLX models (`MlxQwenResidualBackend` -> `latent_bin_v1` -> `DirectLatentWasmDecoder` -> live Wasmtime `CompiledComponent`) via `LocalLatentRuntime` and `python -m vectorcompiler.server` (`/v1/chat/completions` & `/v1/latent/compile`), emitting **`0` code tokens** by default and decompiling only on request.
- **Direct Latent v3 + In-LLM `1.5B` Turn-2 (`0` code tokens):** Scaled (`11,899` prompts, `2,292+` new slice/compositional rows) KL-anchored training pushes `fast` zero-shot to **`32/40` (`80.0%`, `50.39 ms` median)**, **`9/20` (`45.0%`) zero-shot compositional** (9x `v5.0.0`), and **`33/40` (`82.5%`) In-LLM `H_10` Turn-2** (`0` search, **`+22.5 pp` over `1.5B` 2-turn Python retry `24/40`**), reaching **`38/40` (`95%`)** Turn-2 In-LLM closed-loop and **`39/40` (`97.5%`)** pure-Rust closed-loop ([`direct_v3_and_in_llm_feedback_v600_results.json`](../benchmarks/results/direct_v3_and_in_llm_feedback_v600_results.json)).
- **Live Component Model Execution & Formal Proof:** `CompiledComponent` executes `lower_component` Canonical-ABI binaries (`cabi_realloc` + `list<u8>`/`list<s64>`/`string`) live in Wasmtime (`16/16` `SliceBench_v1`), alongside **`74/80` (`92.5%`)** `TypedBench_v2`, **`20/20`** `RepairBench_v1` (`9 ms`), and **`29/29`** Z3+`DSSEv1` certified real offline Rust crates (`OSS_Crates_v2`).
- **Strategic Positioning:** Solve the hard problem locally first (`0`-token Wasm synthesis on Apple Silicon), while keeping the latent ABI (`latent_bin_v1` + `ResidualExtractor` + `SafeTensors`) engine-agnostic for frontier labs (`vLLM`, `SGLang`, `llama.cpp`, native server hooks — see [`ROADMAP.md`](ROADMAP.md)).

---

## Roadmap Archive (See [`docs/ROADMAP.md`](ROADMAP.md))

Phases `1` (`v2.4.0`), `2` (`v2.5.0`), `3` (`v3.0.0`), `4` (`v4.0.0`), `5` (`v5.0.0`), and `6` (`v6.0.0`) are shipped on the unified typed stack (`5` compact local checkpoints ~`12 MB` in git + `4` release-hosted `1.5B` assets on `models-v6.0.0`).
