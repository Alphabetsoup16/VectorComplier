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

First, build the release binary (the 10 hybrid-F16 checkpoints including `direct_latent_decoder_v1`, `typed_decoder_v2`, `typed_decoder_v3`, `typed_spec_encoder_v1`, `latent_feedback_proj_v1`, `latent_resampler_v1`, `qwen25_latent_lora_v1`, & `qwen4_latent_adapter_v1` + `root_lts_rerooter_v1.json` in `models/` are auto-discovered relative to CWD or the binary path, or overridden via `MANIFOLD_*` env vars / `adapter_weights`):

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
| `manifold_synth` | `manifold synth` | Synthesize minimal Wasm from `--io`/`cases`/`typed_cases` or zero-shot `--prompt`/`--hidden-state`/`hidden_states` using unified `--effort fast\|balanced\|thorough` presets (backed by constrained decoding, tree search, latent jumps, smooth repair, and symbolic fallback), enforce wall-clock `budget_ms` + `"meter"` telemetry, prove with Z3 CEGIS, and optionally link or decompile | `idempotent` |
| `manifold_superopt` | `manifold superopt` | Lift core `.wasm` (`--all-exports`/`--exports` or single export) / load IR / shorthand, superoptimize via `egg`, run the 16-probe Behavioral Firewall (`--verify-probes` + `"firewall"` telemetry), prove Z3 equivalence, and optionally emit signed `DSSEv1`/HMAC receipts | `idempotent` |
| `manifold_verify` | `manifold verify` | Formally prove full-domain `QF_BV`/`QF_UFBV`/`QF_FPBV`/`QF_ABV` equivalence via Z3/Bitwuzla/fuzzer, emit SMT-LIB2, or verify `.vcreceipt.json` against `.wasm` | `readOnly`, `idempotent` |
| `manifold_decompile` | `manifold decompile` | Render validated Program IR v2 or lifted `.wasm` lazily to `expr`, `rust`, `python`, or `c` | `readOnly`, `idempotent` |
| `manifold_run` | `manifold run` | Run `.vcir` / inline IR / `.wasm` / `ir_tokens` inside Wasmtime under hard fuel, wall-clock, bounded linear memory (`--memory-hex`), `read_memory_len` / fail-closed `expect_memory_hex` verification, exact `eval_trace` (`--trace` / `predict_trace`), & `allow_only` caps | `readOnly`, `idempotent` |
| `manifold_link` | `manifold link` | List `std.*` packs, search `.wasm`/`.wit`/`std.*` in $\mathbb{R}^{256}$, index `.vlst.json`, `mine` frequent verified subroutines, `compose` verified typed DAGs, or `emit_wit` Component Model `.wit` interfaces | `idempotent` |
| `manifold_mask` | `manifold mask` | Query valid next-token stack/type/branch/memory logit masks over `vc-ir` (`i32_core` or `typed_wasm`, including `helpers` / `emit_json_schema` / `prefix_names`) or run persistent `manifold mask-server` | `readOnly`, `idempotent` |

### Unified `v3.0.0` Compiler Controls & Execution Pipeline

- **`manifold_synth` (`manifold synth`):** Accepts `--effort fast|balanced|thorough` (plus optional overrides `wss_scale`, `root_lts_budget`, `intact_jump`, `pop_size`, `max_iters`, `smc_particles`), `prompt`, `hidden_state`, multi-token `hidden_states` (`T x d_in` JSON) or compact **`hidden_states_f16_b64` + `hidden_states_shape`** (`3.51x` smaller wire payload), (`LatentResampler` `models/latent_resampler_v1.safetensors` / `MANIFOLD_RESAMPLER` + co-trained `qwen25_latent_lora_v1.safetensors`, **`20/40` 0-shot** at `52.8 ms` / `0` code tokens), closed-loop latent execution feedback (`z_corr` + `intact_jump_v1` + 8-slot parts, **`37/40 = 92.5%` at `231.9 ms`** with +4 I/O and **`29/40 = 72.5%` at `377.2 ms`** with +2 I/O via `LatentSession` + **`23/40 = 57.5%`** pure-neural Turn-2 via `latent_feedback_proj_v1`), typed `link_builtin` / `link_table` synthesis with least-privilege `HostRegistry` verification, `adapter_weights` (`< 1e-3` Rust/MLX parity), `budget_ms` (`10..=60000`, returning `"meter"` telemetry), lexical numeric-literal grounding, behavioral consensus (`- 0.08 * nodes`), bounded 2-edit structural/constant repair, and budgeted MDL typed enumeration. Duplicate conflicting inputs fail closed.
- **`manifold latent-server` (`latent_bin_v1`):** Persistent binary stdio server bypassing JSON float serialization altogether (`[u32 meta_len][JSON meta][raw f16/f32 bytes]` -> `[u32 meta_len][u32 tensor_len][JSON meta][raw f32 z_prior/z_spec/z_obs]`), delivering `0.01 ms` ping roundtrips and **`4.69x`** smaller wire payloads vs JSON `hidden_states` with `100%` exact IR parity.
- **`manifold_superopt` (`manifold superopt`):** `verify_probes` (`--verify-probes`, default `true`) runs the 16-probe behavioral firewall and emits `"firewall"` (`probes_run`, `probes_agreed`, `orig_fuel_total`, `opt_fuel_total`, `fuel_ratio`, `orig_bytes`, `opt_bytes`), alongside expanded Wasm lifting (`MAX_BODY_INSTRS = 16_384`, `MAX_DECLARED_LOCALS = 1024`, bulk-memory `MemoryFill`/`MemoryCopy` desugaring, adaptive Z3 `-T:10`, and `29/29` `OSS_Crates_v2` certification).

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
./target/release/manifold mask-server     # Persistent NDJSON logit-mask oracle for LLMs
./target/release/manifold latent-server   # Persistent binary tensor server (`latent_bin_v1`)
```

---

## Python SDK, Homebrew Packaging, & Hermes Integration

- **Thin Python SDK ([`sdk/python/`](../sdk/python/README.md)):** Pure-Python `ManifoldClient` (persistent `manifold mcp` JSON-RPC 2.0, including `hidden_states_f16_b64`, `compact_token_schema`, `decode_compact_tokens`, and `typed_args` for `i64`/`f32`/`f64`), **`LatentSession` / `encode_f16_b64`** (`manifold latent-server` binary tensor session returning `z_prior`, `z_spec`, `z_obs`), and `MaskOracle` (`manifold mask-server` + `step_logits` / `apply_mask_to_logits`):
  ```bash
  pip install -e sdk/python
  python -m unittest discover -s sdk/python/tests -v
  ```
- **Compact LLM Token-Stream Schema (`manifold_mask` `emit_json_schema` + `prefix_names`):** Emits a strict Splash/`llguidance` or OpenAI `response_format` JSON Schema over discrete IR token names and decodes `prefix_names` into validated Program IR v2 — cutting live `local/qwen4-nvfp4` output tokens **3.07×–7.98×** vs raw IR JSON (`4/4` verified including looping linear memory).
- **Imperative Decompiler & Loop/Memory Superoptimization:** `manifold_optimize`, `manifold_superopt`, and `manifold_decompile` now support structured `loop`/`br_if`/`if_else`/`i32_load`/`i32_store`, `i64`/`f32`, and multi-function `helpers` DAGs (`0.24 ms` median MCP `run` roundtrip).
- **Release Packaging:** Homebrew formula at [`packaging/homebrew/manifold.rb`](../packaging/homebrew/manifold.rb) and multi-arch release workflow at [`.github/workflows/release.yml`](../.github/workflows/release.yml) (`aarch64-apple-darwin` & `x86_64-unknown-linux-gnu`).
- **Hermes / Qwen Verification:** Registered as a schema-strict, read-only/compute-only toolset (`additionalProperties: false`, zero host file-write args, 16 KiB output cap), verified live in [`mlx/bench_agent_v6.py`](../mlx/bench_agent_v6.py) and [`mlx/train_latent_channel.py`](../mlx/train_latent_channel.py).
