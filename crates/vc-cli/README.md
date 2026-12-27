# vc-cli (`vectorc`)

Owns the low-level command line for compiling `.vcir`, running Wasm and measuring behavior against test manifests. Synthesis, linking and agent-facing commands are documented with [manifold](../vc-manifold/README.md).

| Command | Inputs and behavior |
| --- | --- |
| `compile` | Program IR JSON to `.wasm`, with optional `--print-digest` |
| `run` | A Wasm export with `i32` arguments, a fuel limit and optional `--expect`, wall time or subprocess isolation |
| `validate`, `inspect`, `digest` | IR diagnostics, an IR summary or a file digest |
| `check`, `eval`, `bench` | I/O cases against one program, a task from a VectorBench suite or a benchmark manifest |
| `serve-oracle`, `gen-corpus` | Persistent JSON Lines evaluation and offline training corpus generation |

[`main.rs`](src/main.rs) defines the CLI. [`oracle.rs`](src/oracle.rs) handles stdin/stdout requests, [`bench_cmd.rs`](src/bench_cmd.rs) owns suite scoring, and [`gen_corpus.rs`](src/gen_corpus.rs) owns corpus generation. Diagnostic logs go to stderr. Use `--json` on commands that advertise machine-readable output.

```bash
cargo run --locked -p vc-cli -- compile -i benchmarks/programs/add.vcir -o /tmp/vc-add.wasm
cargo run --locked -p vc-cli -- run -i /tmp/vc-add.wasm -a 40,2 --expect 42
cargo test --locked -p vc-cli
```

Start with [CLI smoke tests](tests/cli_smoke.rs) or the [benchmark map](../../benchmarks/README.md).
