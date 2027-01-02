# SDK examples

The [4-stage stateful Telemetry & SLA pipeline](verified_pipeline_demo.py) chains `validate` (`Result<i32, i32>`) -> `baseline_drift` (multi-input `(a, b, s0)`) -> `sort_spikes` (mutable scratch `buf` + bounded `while_inner`) -> `sla_summary` (`record<4xi32>`) at `1,387 B` total with `0` host imports. It exercises the `v6.17.0` extended `ArenaMicroIRSpec` (dual inputs, scratch memory, nested loops, and 5-band `320 B` `0xA5` memory canary verification on extended stages), bit-for-bit Python parity checks, capability-scoped host import checks, honest Ed25519 `DSSEv1` provenance receipts, 1-bit tamper rejection, and zero-ambient `.component.wasm` export. Release `v6.18.0` ships the hardened stateful/multi-input `ArenaMicroIR` parser (`pre_stmts`, guarded loops, swaps, slice bounds, local-`m` handling, and `_expr_uses_local`) alongside declarative Z3 Contract-CEGAR verification.

The [Contract-CEGAR bounded sort demo](contract_cegar_demo.py) runs zero-LLM declarative verification on `bounded_insertion_sort` using `vectorcompiler.arena_contracts`: it rejects a buggy descending candidate with a `sat` counterexample witness (`violated_clause`, input, got output), verifies the repaired ascending kernel (`unsat_bounded` with Z3 or honest `concrete_passed` fallback), compiles a zero-import `.component.wasm`, checks live Wasmtime `0xA5` canary isolation and Python parity, and signs/strict-verifies an Ed25519 `DSSEv1` receipt when `_vc_py` is installed.

The [local workflow example](real_world_workflows.py) exercises a fee kernel, linear-memory slice processing and a cached policy function. It uses local Manifold and the [Python SDK](../sdk/python/README.md).

The [multi-tenant serving simulation](vllm_sglang_multi_tenant_demo.py) shows hidden-state capture, tenant-scoped reuse and fallback. It uses NumPy and simulated serving hooks.

For the interactive browser demo, visit [GitHub Pages](https://alphabetsoup16.github.io/VectorComplier/#demo). For test fixtures and measured results, see [benchmarks](../benchmarks/README.md).
