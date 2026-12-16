# Latent Dynamic Linking (`vc-link`)

`VectorCompiler` avoids the **Library Gravity Well** — trying to force neural networks to re-invent `stdlib`, hashes, cryptography, or third-party packages from raw IR instructions — by separating **latent capability selection** from **deterministic compiled execution**.

Instead of stuffing megabytes of source code into latent space (lossy compression) or 50,000 tokens of documentation into an LLM prompt, **Latent Dynamic Linking** projects *what each external function does and when to use it* into `VectorCompiler`'s $\mathbb{R}^{256}$ latent space, while keeping the library's actual implementation in a verified host table or SHA-256-pinned WebAssembly module.

```mermaid
flowchart LR
  PKG["External Packages<br/>(.wasm / .wit / Host Builtins)"] --> PROBE["1. Probe + Parse<br/>Canonical I/O + Sig + Docs"]
  PKG --> HASH["SHA-256 Pinning &<br/>WasmPolicy Default Check"]
  PROBE --> IDX["Latent Symbol Table (.vlst.json)<br/>z_behavior (SpecEncoderV2) + z_semantic"]
  SPEC["Behavioral Spec / Intent<br/>e.g. Hamming distance IO"] --> SEARCH["Latent Search + Residual Solver<br/>Direct / Pre-Compose / Post-Compose / Neural CEM"]
  IDX --> SEARCH
  SEARCH --> IR["Program IR v2<br/>(imports + call_import)"]
  IR --> EGG["egg E-Graph Simplify<br/>+ QF_UFBV Z3 Proof"]
  EGG --> WASM["Core Wasm Module<br/>(ImportSection + Call)"]
  HASH --> LINKER["Wasmtime HostRegistry<br/>(Least-Privilege allow_only)"]
  WASM --> LINKER
```

---

## Core Mechanism

1. **Dual $\mathbb{R}^{256}$ Projection (`vc-link/src/embed.rs`)**
   - **`z_behavior`:** Probes pure scalar functions against 16 canonical inputs and encodes `(args -> output)` through [`SafetensorsSpecEncoder`](../crates/vc-bridge/src/encoder.rs) (`SpecEncoderV2` 2-layer Set-Transformer) into the exact same normalized $\mathbb{R}^{256}$ behavioral basin used by `VectorCompiler`'s decoder.
   - **`z_semantic`:** Projects the module namespace, split identifier tokens, char 3-grams, type arity, tags, and `.wit`/host docstrings into a deterministic $\mathbb{R}^{256}$ semantic retrieval vector.
2. **Latent Retrieval & Compositional Linking (`vc-link/src/resolver.rs`)**
   - Ranks symbols against behavioral specs or natural-language queries (`vectorc link search`).
   - Synthesizes **direct calls** (`gcd(a, b)`), **pre-compositions** (`popcnt(a ^ b)` for Hamming distance), **algebraic post-compositions** (`isqrt(a) * 2`), and **neural residual glue** (running `SpecEncoderV2` + `SafetensorsLatentDecoder` SMC/CEM over residual spec `(args..., u) -> y` and splicing `CallImport` into IR — e.g., `a + popcnt(a)`).
3. **Opaque `egg` E-Graphs + `QF_UFBV` SMT (`vc-refine`, `vc-smt`)**
   - `egg` models `call_import` as an opaque congruence node (`@imp<idx>`), folding redundant glue around linked library calls (`popcnt(a ^ 0) + 0 -> popcnt(a)`).
   - `vc-smt` switches automatically from `QF_BV` to **`QF_UFBV`** (Uninterpreted Functions + Bitvectors) so Z3 formally proves surrounding glue equivalence without needing internal source code of host/library calls, while confirming concrete counterexamples against live `HostRegistry` execution.
4. **Zero-Trust Capability Sandboxing (`vc-verify/src/host.rs`)**
   - Default untrusted policy (`WasmPolicy::default()`) **still rejects all Wasm imports**.
   - Linked execution requires explicit `allow_imports: true` AND passes `check_wasm_policy_with_allowlist` with **least-privilege `HostRegistry::allow_only`** restricted strictly to `module.imports`.
   - External `.wasm` library modules indexed via `vectorc link index --wasm ns=lib.wasm` are compiled with zero ambient permissions (`WasmPolicy::default()`), metered per call via Wasmtime fuel, and verified against their indexed **SHA-256 digest** before instantiation.

---

## Quickstart CLI Examples

### 1. Index built-in capability packs (`std.math`, `std.bits`, `std.hash`, `std.signal`) & search

```bash
# Build a persistent .vlst.json latent symbol table
cargo run --locked -p vc-cli -- link index \
  --builtin \
  -o /tmp/builtin.vlst.json

# Semantic retrieval via z_semantic
cargo run --locked -p vc-cli -- link search \
  --table /tmp/builtin.vlst.json \
  --query "count set bits hamming weight"

# Behavioral retrieval via SpecEncoderV2 (from raw I/O pairs)
cargo run --locked -p vc-cli -- link search \
  --table /tmp/builtin.vlst.json \
  --io "48,18->6; 100,25->25; 17,13->1"
```

### 2. Synthesize linked Wasm from pure I/O specs (`vectorc synth --link-builtin`)

```bash
# Synthesize Hamming distance popcnt(a ^ b), optimize, verify in Wasmtime, decompile to Rust
cargo run --locked -p vc-cli -- synth \
  --link-builtin \
  --io "10,12->2; 15,0->4; 42,42->0; 255,15->4" \
  --decompile rust \
  --wasm-out /tmp/hamming.wasm

# Execute under explicit host capability gating (omitting --link-builtin fails closed)
cargo run --locked -p vc-cli -- run \
  -i /tmp/hamming.wasm \
  --link-builtin \
  -a 15,240 \
  --expect 8
```

### 3. Index your own external `.wasm` library & `.wit` interface

```bash
cargo run --locked -p vc-cli -- link index \
  --wasm ext.dsp=./my_dsp_lib.wasm \
  --wit ./my_dsp.wit \
  -o /tmp/custom.vlst.json

cargo run --locked -p vc-cli -- synth \
  --link /tmp/custom.vlst.json \
  --io "10,3->16; 0,0->7; 42,17->1128" \
  --decompile rust
```
