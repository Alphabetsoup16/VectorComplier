# vc-cli (`vectorc`)

Operator binary for the full **latent → IR → Wasm → verify** pipeline. Logs route to **stderr** (`RUST_LOG`); stdout carries machine-readable `--json` outputs and NDJSON `serve-oracle` responses.

## Commands

| Command | Purpose |
|---|---|
| `decode-z` | `z` → `.vcir` (+ optional `.wasm`); `--decoder stub\|golden\|safetensors` |
| `compile` | `.vcir` → `.wasm`; `--print-digest` |
| `digest` | SHA-256 hex of any bounded file |
| `inspect` | Human summary or `--json` AST metrics |
| `validate` / `parse` | Static IR validation (`VCIR_*` codes) or syntax summary |
| `explain` / `fix --plan` / `skills` | Diagnostic reference, repair plans, bundled agent guides |
| `check` / `eval` / `bench` | Behavioral Wasmtime execution against manifests or VectorBench suites |
| `agent-repair` | Bounded check → fix-plan → optional `vc-refine` synthesis loop |
| `run` | Execute `.wasm` under fuel + optional `--wall-ms` / `--isolate` |
| `synthesize` | Random IR mutation baseline (`vc-refine`) |
| `serve-oracle` | Persistent NDJSON stdin/stdout oracle for MLX & search loops |

## Docs

- [ARCHITECTURE.md](../../docs/ARCHITECTURE.md)
- [VECTORBENCH.md](../../docs/VECTORBENCH.md)
- [AGENT_INTERFACE.md](../../docs/AGENT_INTERFACE.md)
- [DEVELOPMENT.md](../../docs/DEVELOPMENT.md)
