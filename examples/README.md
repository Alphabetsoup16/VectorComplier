# SDK examples

The [4-stage stateful verified Telemetry & SLA pipeline](verified_pipeline_demo.py) chains `Result<i32, i32> -> multi-input baseline_drift (a, b, s0) -> scratch sort_spikes (buf + while_inner) -> record<4xi32>` with bit-for-bit Python parity checks, 5-band `0xA5` memory canary verification (`320/320` on extended stages), native Ed25519 `DSSEv1` DAG receipts, tamper rejection, and zero-ambient `.component.wasm` export.

The [local workflow example](real_world_workflows.py) exercises a fee kernel, linear-memory slice processing and a cached policy function. It uses local Manifold and the [Python SDK](../sdk/python/README.md).

The [multi-tenant serving simulation](vllm_sglang_multi_tenant_demo.py) shows hidden-state capture, tenant-scoped reuse and fallback. It uses NumPy and simulated serving hooks.

For the interactive browser demo, visit [GitHub Pages](https://alphabetsoup16.github.io/VectorComplier/#pipeline). For test fixtures and measured results, see [benchmarks](../benchmarks/README.md).
