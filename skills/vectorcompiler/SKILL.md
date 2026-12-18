---
name: vectorcompiler
description: Compile, formally verify, superoptimize, and run functions in WebAssembly via VectorCompiler (`manifold` CLI/MCP, hybrid LLM HTTP server, and Python SDK) without lowering contracts or skipping verification.
license: Apache-2.0
---

# Using VectorCompiler Safely & Effectively

VectorCompiler bridges natural-language / latent hidden states and verified WebAssembly (`vc-ir` -> `vc-lower-wasm` -> `wasmtime` + `Z3`), keeping runtime guarantees explicit via `verdict_assumptions`.

## Core Workflow

1. **Choose the right execution mode:**
   - **I/O or Formal Verification (`manifold` CLI / MCP):** Use `manifold synth`, `manifold superopt`, `manifold verify`, `manifold run`, or `manifold link` (`emit_component`, `compose`).
   - **Hybrid Coding Agent Session (`manifold launch`):** Route multi-file repo/tool-use turns to your primary upstream LLM while compiling pure compute kernels locally in latent space (`0` code tokens):
     ```bash
     manifold launch claude --model-dir /path/to/Qwen2.5-Coder-7B-Instruct-4bit \
       --route-mode hybrid --upstream-url https://api.anthropic.com
     ```
2. **Always supply executable contracts when correctness matters:**
   - Pass `typed_cases` (covering boundary values: `0`, `-1`, negatives, overflow/saturation edges, and empty/short slices) so the Wasmtime oracle verifies behavior before accepting a candidate.
   - For linear-memory byte/`i32`/`i64`/`f32` functions, pack inputs with `encode_slice_memory(...)` / `slice_input` and verify mutated memory via `read_memory_len` + `expect_memory_hex`.
   - For WebAssembly Component Model outputs, request `emit_component: true` and `verify_component: true` to validate live `wasmtime::component::Component` instantiation.
3. **Inspect `verdict_assumptions` before trusting a result:**
   - `tier == "formally_proven_z3"`: full-domain `Z3` equivalence checked against bounded arithmetic/memory model.
   - `tier == "verified_cases_bounded"`: passed all supplied `typed_cases` under Wasmtime fuel/memory bounds (strong as your test coverage).
   - `tier == "valid_wasm_unverified_zero_shot"`: guaranteed structurally valid Wasm (`TypedStackMaskState` + `wasmparser`), *not* functionally proven against a spec.
   - `host_import_axioms`: external host functions are trusted axioms; review every listed import.

## Iron Rules (Never Cheat the Verifier)

- Never declare success from syntactic validity alone when a functional spec or `typed_cases` was requested.
- Never weaken contracts, drop edge-case probes, bypass `MaskOracle`, or omit `verify_component` to make a failing module pass.
- In `hybrid` routing, trust fail-closed `upstream_fallback`: if latent compilation fails or misses `typed_cases`, let upstream handle the turn or inspect the minimal diff via `decompile`.
- See `docs/THREAT_MODEL.md` for exact guarantees, Trusted Computing Base, and resource-bound assumptions.
