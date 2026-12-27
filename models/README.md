# Model assets

[`manifest.json`](manifest.json) records asset paths, digests, architecture identifiers and storage. This directory includes small model assets and executable-head manifests. The [head format guide](../docs/EXECUTABLE_HEAD_SPEC.md) documents compatibility metadata.

Use the [Manifold model commands](../docs/MANIFOLD_MCP.md#manage-local-weights) for managed runtime assets. See [vc-bridge](../crates/vc-bridge/README.md) for Rust readers, the [Python SDK](../sdk/python/README.md) for local model execution and the [MLX tooling](../mlx/README.md) for evaluation. Run `bash scripts/validate-schemas.sh` from the root after editing an executable-head manifest.
