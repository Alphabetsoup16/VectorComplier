# `manifold` — Unified CLI & Model Context Protocol (MCP) Server

**`manifold`** exposes VectorCompiler's latent synthesis, Latent Dynamic Linking (`vc-link`), `egg` equality saturation, `QF_BV`/`QF_UFBV` Z3 prover, lazy decompiler, and fuel-metered Wasmtime sandbox through **both a standalone human CLI and an MCP stdio server backed by one single-source-of-truth engine**.

```mermaid
flowchart TB
  CLI["manifold CLI<br/>synth · superopt · verify · decompile · run · link · mask"] --> DISPATCH["vc-manifold::ManifoldEngine::execute(tool_name, json)"]
  MCP["MCP Client (Claude Code / Desktop / Cursor / Antigravity)<br/>stdio JSON-RPC 2.0: manifold mcp"] --> DISPATCH
  CATALOG["Single Schema Catalog<br/>crates/vc-manifold/src/schema.rs"] -. "1:1 sync (inputSchema + outputSchema + annotations)" .-> CLI
  CATALOG -. "tools/list + runtime key guard" .-> MCP
  DISPATCH --> CORE["vc-link + vc-bridge + vc-refine (egg) + vc-smt (Z3) + vc-verify (Wasmtime)"]
```

---

## Quick Setup for MCP Clients

First, build the release binary (all 10 hybrid-F16 checkpoints including `qwen4_latent_adapter_v1` & `llm_contextual_adapter_v1` + `root_lts_rerooter_v1.json` in `models/` are auto-discovered relative to CWD or the binary path, or overridden via `MANIFOLD_*` env vars / `adapter_weights`):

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
      "args": ["mcp"]
    }
  }
}
```

---

## Exposed MCP Surface & CLI Parity

Every MCP tool maps 1:1 to a `manifold <subcommand>` across **7 consolidated tools** and enforces strict JSON Schemas (`additionalProperties: false`), MCP `annotations`, `outputSchema` + `structuredContent`, concise text summaries, and actionable `isError: true` recovery hints.

| MCP Tool | CLI Subcommand | What It Does | Annotations |
|---|---|---|---|
| `manifold_synth` | `manifold synth` | Synthesize minimal Wasm from `--io`/`cases`/`typed_cases` or zero-shot `--prompt`/`hidden_state`, search via CAFT + Norm-Layer WSS (`wss_scale`), √LTS (`root_lts_budget`), REMORY hybrid disambiguation, and INTACT jumps (`intact_jump`), enforce wall-clock `budget_ms` + `"meter"` telemetry, prove with Z3 CEGIS, and optionally link or decompile | `idempotent` |
| `manifold_superopt` | `manifold superopt` | Lift core `.wasm` (`--all-exports`/`--exports` or single export) / load IR / shorthand, superoptimize via `egg`, run the 16-probe Nanolize behavioral + fuel firewall (`freeze_firewall` + `"firewall"` telemetry), prove Z3 equivalence, and optionally emit signed `DSSEv1`/HMAC receipts | `idempotent` |
| `manifold_verify` | `manifold verify` | Formally prove full-domain `QF_BV`/`QF_UFBV`/`QF_FPBV`/`QF_ABV` equivalence via Z3/Bitwuzla/fuzzer, emit SMT-LIB2, or verify `.vcreceipt.json` against `.wasm` | `readOnly`, `idempotent` |
| `manifold_decompile` | `manifold decompile` | Render validated Program IR v2 or lifted `.wasm` lazily to `expr`, `rust`, `python`, or `c` | `readOnly`, `idempotent` |
| `manifold_run` | `manifold run` | Run `.vcir` / inline IR / `.wasm` / `ir_tokens` inside Wasmtime under hard fuel, wall-clock, bounded linear memory (`--memory-hex`), exact `eval_trace` (`--trace` / `predict_trace`), & `allow_only` caps | `readOnly`, `idempotent` |
| `manifold_link` | `manifold link` | List `std.*` packs, search `.wasm`/`.wit`/`std.*` in $\mathbb{R}^{256}$, index `.vlst.json`, `mine` frequent verified subroutines, or `compose` verified typed DAGs | `idempotent` |
| `manifold_mask` | `manifold mask` | Query valid next-token stack/type/branch/memory logit masks over `vc-ir` (`i32_core` or `typed_wasm`, including `helpers` / `emit_json_schema` / `prefix_names`) or run persistent `manifold mask-server` | `readOnly`, `idempotent` |

### Key `v1.4.0`–`v1.9.0` Synthesis & Superopt Behavior

- **`manifold_synth` (`manifold synth`):** `prompt`, `hidden_state`, `adapter_weights` (tested with `models/qwen4_latent_adapter_v1.safetensors` for Layer-0 2048-d embeddings and `models/llm_contextual_adapter_v1.safetensors` for `Qwen2.5-Coder-0.5B` `layer_12_mean` 896-d contextual states in `< 1e-3` Rust/MLX parity), `wss_scale` (`--wss-scale`, `0.0..=0.5`), `root_lts_budget` (`--root-lts-budget`, `0..=1024`), `intact_jump` (`--intact-jump`, default `true`, with Step 2 chained probe + `z_jump1` CEM seed fallback), `budget_ms` (`--budget-ms`, `10..=60000`, returns `"meter"` telemetry with `phase_stop`, `evaluations`, `intact_jump_used`, and `budget_exhausted`), lexical numeric-literal grounding on zero-shot prompts, CEM-batch behavioral consensus (`- 0.08 * nodes` MDL parsimony), wall-clock-bounded smooth structural/constant repair, flexible `i32` constant fitting, and budgeted MDL typed OE-BU + STUN bitmask `Select` synthesis (with post-repair MDL simplification for I/O-only scalar tasks). Duplicate conflicting inputs fail closed.
- **`manifold_superopt` (`manifold superopt`):** `freeze_firewall` (`--freeze-firewall`, default `true`) runs original-first 16-probe Nanolize behavioral + fuel verification and emits `"firewall"` (`probes_run`, `probes_agreed`, `orig_fuel_total`, `opt_fuel_total`, `fuel_ratio`, `orig_bytes`, `opt_bytes`), alongside expanded Wasm lifting (`MAX_BODY_INSTRS = 16_384`, `MAX_DECLARED_LOCALS = 1024`) for `I32RemU`, `F32Eq`/`F32Ne`/`F32Le`/`F32Ge`, `F32Copysign`, `I32ReinterpretF32`/`F32ReinterpretI32`, `I32/I64` rotations (`Rotl`/`Rotr`), subword loads/stores (`I32Load8S`/`Load16`/`Store16`), bulk-memory `MemoryFill`/`MemoryCopy` desugaring, nested `return`/`br` control-frame unwinding, leaf `GlobalGet/Set(0)` shadow stacks, adaptive Z3 `-T:10` (`max_nodes > 1000`) + sound `z3+reflexive-ast`, and fail-closed unverified-rewrite fallback (`29/29` `OSS_Crates_v2` certified).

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
