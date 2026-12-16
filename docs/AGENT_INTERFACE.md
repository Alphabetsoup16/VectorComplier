# Agent Compiler Interface

Structured, machine-readable compiler outputs on **stdout** (`--json`), with human logs routed to **stderr** (`RUST_LOG`).

---

## Commands

| Command | Role |
|---|---|
| `vectorc validate -i FILE.vcir --json` | Static IR validation + `VCIR_*` diagnostic codes |
| `vectorc parse -i FILE.vcir --json` | Syntax-only parse summary |
| `vectorc explain CODE --json` / `--all` | Full catalog of `VCIR_*` diagnostic codes |
| `vectorc fix -i FILE.vcir --plan --json` | Typed repair plan (no file edits) |
| `vectorc skills list` / `skills get <name>` | Version-matched bundled agent guides |
| `vectorc inspect -i FILE.vcir --json` | Instruction tree metrics & opcode histogram |
| `vectorc check -i FILE.vcir -m MANIFEST --json` | Parse → validate → compile → run behavioral spec |
| `vectorc agent-repair -i FILE.vcir -m MANIFEST --synthesize --json` | Bounded check → fix-plan → optional `vc-refine` synthesis |
| `vectorc eval -i FILE.vcir --suite SUITE --task TASK --json` | VectorBench evaluation (`execute_rate`, `validate_rate`) |
| `vectorc serve-oracle` | Persistent NDJSON stdin/stdout oracle for MLX/search loops |

---

## Diagnostic & Repair Shapes

`vectorc validate --json` returns structured `VCIR_*` diagnostics when IR fails static checks:

```json
{
  "code": "VCIR_CTL001",
  "message": "`return` is only allowed as the final function instruction",
  "expected": "return only as final top-level instruction",
  "actual": "return inside block/if_else",
  "severity": "error",
  "repair": {
    "id": "move-return-to-function-end",
    "safety": "safe",
    "summary": "Only the final top-level instruction may be return; use block values instead."
  }
}
```

`vectorc check --json` adds behavioral counterexamples (`failed_case_index`, `failed_case`) when compiled Wasm returns a wrong `i32` or traps.

---

## Conformance Fixture

Test invalid-IR diagnostics and repair plans directly:

```bash
cargo run --locked -p vc-cli -- validate -i benchmarks/conformance/invalid/return_inside_block.vcir --json
cargo run --locked -p vc-cli -- fix -i benchmarks/conformance/invalid/return_inside_block.vcir --plan --json
```
