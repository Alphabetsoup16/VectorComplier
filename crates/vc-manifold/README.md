# vc-manifold (`manifold`)

Owns the public `manifold` CLI and agent protocols for synthesis, verification, execution, linking and token masking. The CLI and MCP call the same `ManifoldEngine` dispatcher. Put shared behavior in operations and keep transport parsing at the corresponding boundary.

| Interface | Entry point |
| --- | --- |
| One-shot commands such as `run`, `verify`, `synth`, `superopt` and `link` | [`cli.rs`](src/cli.rs) |
| JSON-RPC MCP over stdio | [`mcp.rs`](src/mcp.rs) and the [tool catalog](src/schema.rs) |
| Shared operations and mask NDJSON server | [`ops/mod.rs`](src/ops/mod.rs), [`ops/run.rs`](src/ops/run.rs), [`ops/mask.rs`](src/ops/mask.rs) and [`ops/synth/`](src/ops/synth/) |
| `latent_bin_v1` tensor channel and artifact certification | [`latent_server.rs`](src/latent_server.rs) and [`certify.rs`](src/certify.rs) |

MCP reports loaded decoder digests after synthesis. A configured path alone does not prove that a decoder loaded. For explicit sequence adapters, the process caches up to eight checkpoints by path, modification time and size. Use a new path or restart the process when replacing a checkpoint with the same size and timestamp.

Run these from the repository root.

```bash
cargo run --locked -p vc-manifold -- run --ir benchmarks/programs/add.vcir -a 40,2 --expect 42
cargo test --locked -p vc-manifold
```

Install Z3 for formal verification tests. Start with [CLI/MCP parity](tests/sync_and_mcp.rs), [RPC properties](tests/rpc_proptest.rs) or [certificate tests](tests/safety_certs.rs). See the [MCP guide](../../docs/MANIFOLD_MCP.md) for request shapes, binary tensor framing and Python clients.
