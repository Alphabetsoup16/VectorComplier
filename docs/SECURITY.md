# Security & Sandboxing

VectorCompiler is built around **small, auditable programs**, **fail-closed Safetensors parsing**, and **host-controlled Wasmtime execution**.

---

## Trust Boundaries

```mermaid
flowchart LR
  subgraph untrusted["Untrusted inputs"]
    Z["z vector JSON / .safetensors weights"]
    IR[".vcir JSON"]
    WASM["External .wasm"]
  end
  subgraph boundary["Fail-closed Rust boundaries"]
    BR["vc-bridge (no unsafe, bounded read)"]
    VAL["vc-ir validate_module"]
    POL["vc-verify WasmPolicy + Fuel + Epoch"]
  end
  Z --> BR --> VAL
  IR --> VAL
  VAL --> POL
  WASM --> POL
```

1. **`.safetensors` weights (`vc-bridge`):** Loaded in `#![forbid(unsafe_code)]` Rust using [`SafeTensors`](../crates/vc-bridge/src/safetensors.rs). Enforces a **64 MiB** total file cap, **4 MiB** JSON header cap, exact offset bounds, `F32`-only dtype checks, exact shape checks, and finite-weight (`is_finite()`) verification before running any math. Unlike C++ ONNX Runtime graphs, `.safetensors` contains **zero executable ops or arbitrary code**.
2. **Program IR (`.vcir`):** Read with a **16 MiB** CLI cap (`MAX_CLI_FILE_BYTES`) and validated via `vc_ir::validate_module` before Wasm lowering.
3. **Wasm execution (`vc-verify`):** Runs inside Wasmtime with `WasmPolicy::default()`, fuel metering, and optional cooperative epoch interruption.

---

## Wasmtime Sandbox Controls (`vc-verify`)

### Static Bytecode Policy (`WasmPolicy::default`)

Before `Module::from_binary`, `check_wasm_policy` scans Wasm sections with `wasmparser` and **rejects**:

- Imports (`allow_imports = false`) — no WASI, no filesystem, no network, no host FFI
- Linear memories (`allow_memory = false`) and tables (`allow_tables = false`)
- `start` functions, globals, tags, element segments, data segments, nested modules, and Component Model encodings

### Fuel, Epoch Watchdogs & Process Isolation

- **Fuel (`Limits::fuel`):** Bounds abstract Wasm execution steps (`OutOfFuel` traps cleanly as `Err`).
- **Guest wall-clock (`--wall-ms` / `Limits::max_wall_ms`):** Arms Wasmtime epoch interruption (`Engine::increment_epoch` from a watchdog thread).
- **Compile timeout (`CompileLimits::max_wall_ms`):** Defaults to `30,000 ms`, bounded by a global cap (`MAX_ACTIVE_COMPILE_THREADS = 32`) on detached compile worker threads.
- **Subprocess isolation (`vectorc run --isolate`):** Runs Cranelift compile + Wasm invocation in a child process in its own Unix process group and terminates the group with `SIGKILL` if `--isolate-timeout-ms` expires.

---

## Explicit Verdict Assumptions & Threat Model

See [`THREAT_MODEL.md`](THREAT_MODEL.md) for the full trusted computing base (TCB) boundary, foreign host-import axioms (`host_import_axioms`), fuel/memory bounds (`resource_bounds`), and anti-gaming rules. HTTP responses from `/v1/latent/compile`, `/v1/chat/completions`, and `/v1/messages` expose these fields directly under `verdict_assumptions` alongside fail-closed `upstream_fallback` in hybrid routing mode.

---

## Supply-Chain Checks

For code changes and weekly runs, CI checks both `cargo audit` (RustSec advisories) and `cargo deny check licenses bans` (license allowlist + duplicate crate bans in [`deny.toml`](../deny.toml)). Full and fuzz-target runs compile all targets with `cargo fuzz build` in [`fuzz/`](../fuzz/).
