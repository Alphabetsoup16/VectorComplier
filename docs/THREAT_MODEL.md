# Threat Model & Verification Assumptions

VectorCompiler separates **untrusted neural proposal** (LLM residual states, direct cross-attention decoders, latent feedback projectors, stochastic/search proposals) from **fail-closed verification** (`TypedStackMaskState`, `wasmparser`, `Z3` SMT, and sandboxed `wasmtime` execution + `DSSEv1` Ed25519 receipts). A neural decoder never enters the Trusted Computing Base (TCB).

---

## 1. What Verified Output Guarantees

Every response carrying `verdict_assumptions` classifies its exact guarantee tier:

| Tier (`verdict_assumptions.tier`) | Meaning & Guarantees |
|---|---|
| `formally_proven_z3` | Validated by `vc-ir`, lowered deterministically, verified by `wasmparser`, and proven equivalent across the bounded bitvector/memory domain by `vc-smt` (`Z3`). |
| `verified_cases_bounded` | Structurally valid Wasm that executed in `vc-verify` (`wasmtime`) and matched every supplied public/hidden test case (`cases_passed == cases_total`) within configured fuel and linear-memory limits, with fail-closed memory readback where specified. |
| `valid_wasm_unverified_zero_shot` | Zero-shot neural Wasm accepted under `TypedStackMaskState`, `WasmPolicy`, and `wasmparser`. **Memory/type/control safe in Wasmtime, NOT functionally proven against an external spec.** |
| `failed` | Synthesis or verification failed closed (`ok == false` or `solved_cases == false`). No signed receipt is emitted; in `hybrid` router mode with an upstream LLM configured, the request fails over (`X-VectorCompiler-Route: upstream_fallback`). |

Every executed Wasm module enforces:
- **No Undefined Behavior / Uncaught Memory Corruption:** Strict typed operand stacks (`TypedStackMaskState`), bounded structured control frames (`max_control_depth <= 6`), `WasmPolicy` (zero tables/indirect calls/threads unless explicitly allowed), and `wasmparser` validation.
- **Bounded Resource Usage:** Wasmtime fuel metering (`fuel_bounded: true`) and bounded linear memory pages (`memory_bounded: true`). Note that exceeding fuel or trapping on out-of-bounds memory fails closed rather than silently corrupting host memory.

---

## 2. Trusted Computing Base (TCB)

To trust a certified artifact (with `DSSEv1` receipt and `tier == "formally_proven_z3"`), you trust:
1. **`vc-ir` & `TypedStackMaskState`:** Type, stack, control-frame, and memory-offset mask rules.
2. **`vc-lower-wasm`:** Deterministic lowering from Program IR v2 into core Wasm and Component Model (`cabi_realloc`) binaries.
3. **`wasmparser` & `wasmtime` (`vc-verify`, `#![forbid(unsafe_code)]`):** Wasm validation and isolated runtime execution.
4. **`vc-smt` (`Z3`):** Translation of Program IR v2 into `QF_BV` / `QF_UFBV` / `QF_FPBV` / `QF_ABV` constraints (bounded loop unrolling as configured for SMT checking).
5. **Cryptographic Receipt Verification (`DSSEv1` Ed25519 / HMAC):** Receipt digests over canonical IR SHA-256 and public keys held outside untrusted inputs.
6. **Safetensors & Model Manifest SHA-256 (`vc-bridge`):** Weight files loaded via fail-closed byte-length and SHA-256 checks against `models/manifest.json`.

**Explicitly NOT Trusted:** Qwen/MLX hidden states, `DirectLatentWasmDecoder`, `LatentFeedbackProjector`, candidate search heuristics, or upstream HTTP responses.

---

### Safety certificate scope

The safety-contract solver proves properties of Program IR v2 and reports
`proof_scope: input_ir`. Certificate issuance requires byte-for-byte agreement
with deterministic lowering of that IR. For a component, pass the same
`slice_params` used by `emit_component`. Applying the IR contract to the
artifact relies on the trusted compiler and, for components, its Canonical ABI
adapter. Component validation checks the binary structure separately.

When verifying a bundle, pass both the IR and artifact to check their signed
digests and reproduce the lowering. `artifact_matches_lowering` is true when
the bytes match the current compiler, false when reproduction fails, and null
when either input is absent. A valid signature on a legacy bundle alone
establishes the signer's attestation. With `proof_only`, supplied artifacts
are checked independently and the result has no signed bundle.

## 3. Foreign / Host Import Axioms

When a synthesized or composed module imports host functions (`module.imports` / `call_import_*`), those host functions are outside Wasm self-contained semantics:
- Their input/output behavior is treated as an **axiom** supplied by the host runtime (`verdict_assumptions.host_import_axioms`).
- A dishonest or buggy host import implementation voids downstream semantic theorems across call boundaries even if Wasm type safety still holds.
- Review `host_import_axioms` whenever composing or shipping modules that rely on imports.

---

## 4. Progress, Anti-Gaming & Known Limitations

- **Trapping & Resource Exhaustion Are Not Proofs:** In synthesis, `manifold` applies steep penalties to Wasm traps and fuel exhaustion so a degenerate infinite loop or OOB trap cannot outscore an imperfect candidate (`anti_gaming: true`). During `hybrid` HTTP serving, missing any supplied `typed_cases` never masks failure as success — the router falls back to upstream when configured or returns the explicit `solved_cases: false` verdict.
- **Zero-Shot Unverified Outputs:** Without `typed_cases` or a reference Wasm module (`manifold superopt` / `verify`), neural Wasm guarantees structural safety and sandbox isolation only — always attach `typed_cases` or run `Z3` equivalence before trusting functional semantics.
- **Component & Server Network Scope:** `UpstreamForwarder` proxies prompts to configured `--upstream-url` endpoints when running in `hybrid` mode; keep `--upstream-api-key` in environment variables (`OPENAI_API_KEY` / `ANTHROPIC_API_KEY`) rather than committing secrets, and run `vectorcompiler.server` bound to `127.0.0.1` on untrusted machines.
