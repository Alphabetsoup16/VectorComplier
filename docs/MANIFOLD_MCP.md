# `manifold` — Unified CLI & Model Context Protocol (MCP) Server

**`manifold`** exposes VectorCompiler's latent synthesis, Latent Dynamic Linking (`vc-link`), `egg` equality saturation, `QF_BV`/`QF_UFBV` Z3 prover, lazy decompiler, and fuel-metered Wasmtime sandbox through **both a standalone human CLI and an MCP stdio server backed by one single-source-of-truth engine**.

```mermaid
flowchart TB
  CLI["manifold CLI<br/>synth · optimize · superopt · prove-equiv · decompile · run · link · mask"] --> DISPATCH["vc-manifold::ManifoldEngine::execute(tool_name, json)"]
  MCP["MCP Client (Claude Code / Desktop / Cursor / Antigravity)<br/>stdio JSON-RPC 2.0: manifold mcp | vectorc serve-mcp"] --> DISPATCH
  CATALOG["Single Schema Catalog<br/>crates/vc-manifold/src/schema.rs"] -. "1:1 sync (inputSchema + outputSchema + annotations)" .-> CLI
  CATALOG -. "tools/list + runtime key guard" .-> MCP
  DISPATCH --> CORE["vc-link + vc-bridge + vc-refine (egg) + vc-smt (Z3) + vc-verify (Wasmtime)"]
```

---

## Quick Setup for MCP Clients

First, build the release binary (models in `models/` are auto-discovered relative to CWD or the binary path, or via `MANIFOLD_WEIGHTS` / `MANIFOLD_ENCODER`):

```bash
cargo build --release --locked -p vc-manifold
```

### Claude Code

```bash
claude mcp add manifold -- /path/to/VectorComplier/target/release/manifold mcp
```

### Claude Desktop / Cursor / Antigravity (`mcpServers` JSON)

```json
{
  "mcpServers": {
    "manifold": {
      "command": "/path/to/VectorComplier/target/release/manifold",
      "args": ["mcp"],
      "env": {
        "MANIFOLD_WEIGHTS": "/path/to/VectorComplier/models/decoder_v1.safetensors",
        "MANIFOLD_ENCODER": "/path/to/VectorComplier/models/spec_encoder_v1.safetensors"
      }
    }
  }
}
```

*(You can equivalently run `vectorc serve-mcp` from the `vc-cli` binary.)*

---

## Exposed MCP Surface & CLI Parity

Every MCP tool maps 1:1 to a `manifold <subcommand>` and enforces strict JSON Schemas (`additionalProperties: false`), MCP `annotations`, `outputSchema` + `structuredContent`, concise text summaries, and actionable `isError: true` recovery hints.

| MCP Tool | CLI Subcommand | What It Does | Annotations |
|---|---|---|---|
| `manifold_synth` | `manifold synth` | Synthesize minimal Wasm from `--io` (or structured `cases`), simplify with `egg`, prove with Z3 CEGIS, optionally link `std.*` / `.vlst.json`, optionally decompile | `idempotent` |
| `manifold_optimize` | `manifold optimize` | Run sound 32-bit `egg` equality saturation on Program IR v2 (including `call_import` nodes) | `readOnly`, `idempotent` |
| `manifold_prove_equiv` | `manifold prove-equiv` | Formally prove full-domain `QF_BV` / `QF_UFBV` equivalence via Z3/Bitwuzla or fuzzer | `readOnly`, `idempotent` |
| `manifold_decompile` | `manifold decompile` | Render validated Program IR v2 lazily to `expr`, `rust`, `python`, or `c` | `readOnly`, `idempotent` |
| `manifold_run` | `manifold run` | Run `.vcir` / inline IR / `.wasm` inside Wasmtime under hard fuel, wall-clock, bounded linear memory (`--memory-hex`), exact `eval_trace` (`--trace`), & `allow_only` caps | `readOnly`, `idempotent` |
| `manifold_link` | `manifold link` | List `std.*` packs, search `.wasm`/`.wit`/`std.*` in $\mathbb{R}^{256}$, index `.vlst.json`, or `mine` frequent verified subroutines (LILO/Stitch) | `idempotent` |
| `manifold_superopt` | `manifold superopt` | Lift core `.wasm` (or load IR), superoptimize via `egg` + Hacker's Delight rules, compare byte size & Wasmtime fuel, and formally prove Z3 equivalence | `idempotent` |
| `manifold_mask` | `manifold mask` | Query valid next-token stack/type/branch/memory logit masks over `vc-ir` (`i32_core` or `typed_wasm`) or run persistent `manifold mask-server` | `readOnly`, `idempotent` |

### MCP Resources & Prompts

- **Resources (`resources/list` / `resources/read`):**
  - `manifold://capabilities/builtin` — compact signatures & docstrings for all 28 `std.*` host capabilities.
  - `manifold://ir/schema` — authoritative [Program IR v2 JSON Schema](../schemas/program_ir_v2.schema.json).
  - `manifold://diagnostics/catalog` — full `VCIR_*` diagnostic catalog with repair plans.
- **Prompts (`prompts/list` / `prompts/get`):**
  - `synthesize_verified_kernel`
  - `superoptimize_and_prove`

---

## Standalone `manifold` CLI Examples

```bash
./target/release/manifold tools
./target/release/manifold synth --link-builtin --io "10,12->2; 15,0->4; 42,42->0; 255,15->4" --decompile rust --json
./target/release/manifold link search --query "count set bits popcnt"
./target/release/manifold link search --io "48,18->6; 100,25->25; 17,13->1"
./target/release/manifold optimize -i benchmarks/programs/add.vcir --decompile expr
./target/release/manifold superopt --wasm /tmp/bloated.wasm --args 11,31 --json
./target/release/manifold prove-equiv --spec-ir benchmarks/programs/add.vcir --cand-ir benchmarks/programs/add.vcir
./target/release/manifold run --ir benchmarks/programs/add.vcir -a 40,2 --expect 42 --trace
./target/release/manifold mask --mode typed-wasm --num-params 2 --allow-memory --json
./target/release/manifold mask-server   # Persistent NDJSON logit-mask oracle for LLMs
```

---

## Python SDK, Homebrew Packaging, & Hermes Integration

- **Thin Python SDK ([`sdk/python/`](../sdk/python/README.md)):** Pure-Python `ManifoldClient` (persistent `manifold mcp` JSON-RPC 2.0, including `compact_token_schema`, `decode_compact_tokens`, and `typed_args` for `i64`/`f32`/`f64`) and `MaskOracle` (`manifold mask-server` + `step_logits` / `apply_mask_to_logits`):
  ```bash
  pip install -e sdk/python
  python -m unittest discover -s sdk/python/tests -v
  ```
- **Compact LLM Token-Stream Schema (`manifold_mask` `emit_json_schema` + `prefix_names`):** Emits a strict Splash/`llguidance` or OpenAI `response_format` JSON Schema over discrete IR token names and decodes `prefix_names` into validated Program IR v2 — cutting live `local/qwen4-nvfp4` output tokens **3.07×–7.98×** vs raw IR JSON (`4/4` verified including looping linear memory).
- **Imperative Decompiler & Loop/Memory Superoptimization:** `manifold_optimize`, `manifold_superopt`, and `manifold_decompile` now support structured `loop`/`br_if`/`if_else`/`i32_load`/`i32_store`, `i64`/`f32`, and multi-function `helpers` DAGs (`0.24 ms` median MCP `run` roundtrip).
- **Release Packaging:** Homebrew formula at [`packaging/homebrew/manifold.rb`](../packaging/homebrew/manifold.rb) and multi-arch release workflow at [`.github/workflows/release.yml`](../.github/workflows/release.yml) (`aarch64-apple-darwin` & `x86_64-unknown-linux-gnu`).
- **Hermes / Splash (`local/qwen4-nvfp4`):** Registered as a schema-strict, read-only/compute-only 6-tool `manifold` plugin in Hermes (`additionalProperties: false`, zero host file-write args, 16 KiB output cap), verified live in [`mlx/qwen4_manifold_bench.py`](../mlx/qwen4_manifold_bench.py) and [`mlx/qwen4_compact_bench.py`](../mlx/qwen4_compact_bench.py).
