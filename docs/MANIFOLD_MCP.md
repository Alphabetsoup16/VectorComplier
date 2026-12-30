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

## Start here for agents

Run `manifold doctor --json` to inspect the local version, Z3 path detection,
matching Python SDK, MLX availability, model installation and worker state. This
does not install weights, start inference or test model accuracy. The optional
SDK can be absent while deterministic calculations still work.

| If you have | Use |
| --- | --- |
| A known signed integer expression or batch | `solve` |
| A short scalar task that needs a model prediction | `execute` with independent examples |
| Examples and no program | `synth` |
| Existing Wasm or Program IR | `run` |
| Two programs to compare | `verify` |

```sh
manifold solve 'Count the differing bits between x and y' --input '[215,107]' --json
manifold solve 'x y xor popcnt' --input '[[215,107],[7,7]]' --json
manifold tools --compact --exec-4b --brief --json
manifold tools --compact --name solve --json
```

The first result is 5. The second is `[5,0]`. A batch compiles one function and
executes each row in order. Supply up to 64 rows of the same width. Bind up to
four signed i32 operands as `x y z w` and use every supplied operand. A flat input
returns one integer. Nested inputs return an array even for a single row.

Write a formula such as `(x+y)*z` or `popcount(x ^ y)`. From highest to lowest
precedence the operators are `~`, `*`, `+ -`, `<< >>`, `&`, `^`, `|`. Binary
operators associate left. Use signed decimal i32 constants. Arithmetic wraps,
right shifts are logical and shift counts use the low five bits. Division and
floating point are unsupported. Formulas compile to the same bounded postfix
programs as before. Postfix, simple word operators such as `x xor y` and
whole phrases such as `hamming distance between x and y` still work.
Inspect the returned `program`. Successful execution leaves `verified` false.

### Send a table separately

For a row-by-row calculation, let the host supply the data and ask the model
only for the formula. Keep the column meanings in the request. Use the regular
interface when the model needs to inspect individual values, filter or aggregate.
Check that intermediate results fit i32 unless wrapping is intended.

```sh
echo '[[4,300,50],[2,125,10]]' | manifold solve 'x*y-z' --input - --json
manifold tools --compact --attached --json
```

The pipe accepts one JSON value up to 16 KiB. The example returns
`[1150,240]` for quantity times price minus discount.

Run `manifold mcp --compact --attached` for a prompt-only solver. On every
`tools/call`, the host supplies a nonempty matrix in request metadata.
The model supplies only `arguments`. A missing attachment or an inline
override fails. No data carries over between calls.

```json
{"jsonrpc":"2.0","id":1,"method":"tools/call","params":{"name":"manifold_solve","arguments":{"prompt":"x*y-z"},"_meta":{"vectorcompiler/input":[[4,300,50],[2,125,10]]}}}
```

```python
from vectorcompiler.client import AttachedRows, ManifoldClient

batch = AttachedRows([[4, 300, 50], [2, 125, 10]])
question = "Columns are quantity, unit price and discount. Find net totals. " + batch.context
effort = batch.effort(simple_arithmetic=True)
with ManifoldClient(attached=True) as client:
    # The host sends question, client.list_tools() and effort to its model.
    arguments = {"prompt": "x*y-z"}  # Example model response
    result = client.call_tool("manifold_solve", arguments, attachment=batch)
    assert result["result"] == [1150, 240]
```

Effort is an optional host hint. It defaults to high. Opt in to low effort for
known simple arithmetic on up to three columns. Use high for bit operations,
ambiguous requests and retries (`retry=True`). The server never changes model
settings. Keep metadata out of the model prompt and protect transport logs.
The solver returns computed values to the model.

### Compact MCP setup

```json
{"mcpServers":{"manifold":{"command":"manifold","args":["mcp","--compact","--exec-4b"]}}}
```

This exposes `manifold_solve` and `manifold_execute` on one persistent connection.
Omit `--exec-4b` for just the solver. The default seven-tool catalog is unchanged.
Use `tools` with the same flags as `mcp` to inspect that profile. The CLI accepts
`--brief` for names and `--name` for a single schema. Restart the client after
upgrading. The MCP configuration does not enable downloads.

Call `manifold_solve` with `{"prompt":"x y xor popcnt","input":[215,107]}`.
Choose `manifold_execute` explicitly for a neural prediction. Do not retry a
rejected prediction with weaker checks.

### Handling failures

In CLI JSON mode, check the exit status. Handled failures write an `error` object
to stderr with `code`, `message`, `hint` and `retryable`. Codes include
`invalid_arguments`, `invalid_json`, `operation_failed` and `command_failed`.
Read the hint and change the request before trying again. MCP tool failures
retain their text and expose the same diagnostic fields under
`result._meta["vectorcompiler/error"]` with `isError: true`. JSON-RPC protocol
errors keep their standard envelope.

A completed `run` batch retains every row even on an expectation mismatch.
Check the aggregate `ok` and each row’s `matched_expect` even when the CLI exits
successfully or MCP returns a normal tool response. A null match means execution
only. Use a signed i32 `expect` at the top level or `expect_i32` on a batch row.
Malformed assertions fail the request.

For composition, `all_stages_z3_proven` requires a reference for every stage.
Stage comparisons and end-to-end examples do not establish a formal proof for
the assembled program.

## One call for bit operations

Use `manifold bits` when you know the operations. The agent can compose them in one
request, without sending intermediate answers back through the model. For example,
57 XOR 22 gives 47. Keeping the low four bits leaves 15, which has four set bits.

```sh
manifold bits '57 22 xor 15 and popcnt' --json
# {"backend":"wasmtime","program":"57 22 xor 15 and popcnt","result":4}
manifold tools --bits-only --json
manifold mcp --bits-only
```

To expose only this tool, configure an MCP client with the following server.

```json
{"mcpServers":{"bits":{"command":"manifold","args":["mcp","--bits-only"]}}}
```

Call `manifold_bits` with `{"program":"57 22 xor 15 and popcnt"}`.
Write each operator after its operands. Use decimal signed i32 literals and
`and or xor not shl shr popcnt add sub mul`. Arithmetic wraps at 32 bits.
`shr` fills with zeros. Shifts use the low five bits of the count. The result
is signed. Use `--` before a program starting with a negative literal.
Programs are limited to 512 bytes and 64 tokens and must leave one result.

The CLI and MCP compile this expression to the existing IR and run it in Wasmtime.
The agent chooses the expression. A valid expression can still misinterpret the task.
This mode uses no neural inference and is separate from `--exec-4b`. The default
catalog is unchanged.

## Typed arrays with exec-14b

Use this opt-in model to predict a WebAssembly program from a short description
of an array computation. Keep `solve` for known formulas and `exec-4b` for
scalar predictions. Build both binaries and install the SDK from this checkout
in a virtual environment. Allow ~30 GB for the BF16 model plus runtime memory.

```sh
cargo build --release --locked --bin manifold --bin vectorc
export PATH="$PWD/target/release:$PATH"
python -m pip install './sdk/python[torch]'
export MANIFOLD_PYTHON="$(python -c 'import sys; print(sys.executable)')"
manifold models pull exec-14b
manifold models status exec-14b
manifold execute --model exec-14b 'Count i32 values strictly greater than s0. Return a wrapping i32.' --elem-type i32 --s0 8 --input '[6,12,18,20]' \
  --cases '[{"input":[8,9],"s0":8,"expect":1}]' --json
manifold mcp --compact --exec-14b
```

Pass the same `MANIFOLD_PYTHON` and binary path to the MCP host. Call
`manifold_execute_array` with the following arguments.

```json
{"prompt":"Count i32 values strictly greater than s0. Return a wrapping i32.","elem_type":"i32","s0":8,"input":[6,12,18,20],"cases":[{"input":[8,9],"s0":8,"expect":1}]}
```

- State the element type in the prompt. Use `--elem-type` or `elem_type`
  to enforce it before execution. Supply up to 256 values (`i32`, `u8`
  or finite `f32`). Use `--s0` or the numeric `s0` field if the program takes
  a scalar parameter. Prompts are limited to 512 characters and 192 tokens.
- The model sees the prompt alone. The SDK applies the released calibration
  gates automatically. An abstention returns no result. Look at `reason`
  and, when available, `step` and `decision`. For example, `fam` means program
  family and `op1` means the first transformation. Explicit
  failures abort the call. Never drop a failed check to get an answer.
- Up to 32 distinct examples, separate from the requested input, run after
  prediction. Expected values are compared exactly. Scalars return numbers,
  slices and records return arrays, and guarded results return
  `[tag, payload]` (0 for success, 1 for error). Predictions stay unverified.
- CLI and MCP reuse one local worker per model for five idle minutes.
  `manifold models unload exec-14b` releases memory. Only explicit pull
  downloads the pinned model. Shared Hugging Face files stay in the cache.
  Use Hugging Face's cache manager for disk cleanup. Model management is
  unavailable over MCP. Add `--exec-4b` to offer both tools.

## Optional local execution model

On Apple silicon, `exec-4b` uses Qwen3-4B in MLX 4-bit with a v5 execution head.
It predicts a small Wasm function from a description and runs it locally. It can be wrong
even when the program compiles. Give the operands names and supply independent examples.
Use `run` for existing code or `synth` to build from examples.

Install matching `manifold` and `vectorc` binaries in the same directory. In a Python
3.13 virtual environment, install the matching SDK. For a source checkout, use
`python -m pip install './sdk/python[mlx]'` instead of the PyPI command below.

```sh
python -m pip install "vectorcompiler[mlx]==$(manifold --version | cut -d' ' -f2)"
export MANIFOLD_PYTHON="$(python -c 'import sys; print(sys.executable)')"
manifold models pull exec-4b
manifold execute 'Return x + y.' --input '[20,22]' \
  --cases '[{"args":[2,3],"expect_i32":5},{"args":[-5,4],"expect_i32":-1}]' --json
```

The expected result is 42. Input supplies one to four signed 32-bit arguments.
The output is a single i32. Arrays, helper calls and memory are outside this CLI interface.
Use up to 32 distinct examples with inputs different from the requested input.
The worker checks them after prediction. A mismatch or trap rejects
the result. Even passing cases leave `verified` false. Inspect the returned IR, reuse it
with `manifold run` or compare against a trusted reference with `manifold verify`.
Zero code tokens describes prediction by the execution head. Agent tool calls still use tokens.

### Short bit operations

For signed i32 inputs, send one of these exact expressions directly to the CLI or
`manifold_execute`. Use a calculator for ordinary arithmetic.

```sh
manifold execute 'x XOR y' --input '[12,10]' --json
manifold execute 'popcount(x)' --input '[-1]' --json
```

These return 6 and 32 respectively when accepted. The model still predicts Wasm.
The CLI and MCP compare the requested result with Rust's bit operations and supply
three or four independent examples when cases are omitted or empty. Explicit cases
replace the generated examples. Other prompts have no automatic reference check.
On rejection, switch methods. Avoid repeating the same prediction or weakening tests.
Use `instruction_count` to inspect the size of the returned function body.

### Connect an agent

Start `manifold mcp --exec-4b`. The CLI and MCP first use `MANIFOLD_PYTHON`, then
`~/.local/share/vectorcompiler/sdk/<version>/bin/python` if installed, then `python3` on PATH.
Use the versioned virtual environment for agents that start outside your shell.
Inspect `manifold tools --exec-4b --json` for the schema. Call `manifold_execute` with
`prompt`, `input` and optional `cases` as JSON values. The default MCP catalog still has
seven tools. MCP has no installation or deletion tools.

### Manage local weights

The first pull downloads about 2.35 GB to `~/.cache/vectorcompiler/models/exec-4b`.
The SDK can reuse these files with `AutoExecutableModel.from_pretrained("exec-4b", backend="mlx")`.
CLI and MCP share one local worker per user, serialize requests and unload after five idle minutes.
The first request checks file hashes and loads the model. Inference works offline.

| Command | Effect |
| --- | --- |
| `manifold models list` or `status` | Show local pins and worker state |
| `manifold models check` | Read the public update manifest without installing |
| `manifold models update` | Switch to a promoted compatible head if available |
| `manifold models pull exec-4b` | Restore or repair the SDK-pinned version |
| `manifold models unload` | Release memory and retain files |
| `manifold models remove exec-4b` | Remove the managed pack including previous heads |
| `manifold models pull core` | Install the small decoder and encoder for example-based synthesis outside a checkout |

### Promote a new head

Benchmark the candidate before promotion. Upload `qwen3_4b_exec_v5_ir172.safetensors`
to `swolf616/vectorcompiler`. Record the full Hub commit containing the weights and the
file's SHA-256. In a second commit publish `exec-4b-v1.json` at the root of the same
repository on `main`. Use exactly these two keys, replacing the example values together.

```json
{"revision":"aadbdf10579a312a60a1bcbc8b201fce824a6ad4","sha256":"717f19a4c391b23b2ca15672ba163385a579d36babd4a544b2d007ba55e898d7"}
```

The client trusts the repository owner to select the revision. Hashes check file integrity.
The client checks head metadata before replacing the active pin. Old heads remain on disk
until removal. A missing manifest means no update. New backbones or incompatible IR
versions require a new SDK release. Restart independent SDK sessions to pick up changes.


## Quick Setup for MCP Clients

First, build the release binary (`5` compact local checkpoints `typed_decoder_v2`, `typed_decoder_v3`, `typed_spec_encoder_v1`, `nl_latent_bridge_v1`, `intact_jump_v1` + `root_lts_rerooter_v1.json` live in `models/`; release-hosted `direct_latent_decoder_v1`, `direct_feedback_proj_v1`, `direct_in_llm_feedback_proj_v1`, & `qwen25_15b_feedback_lora_v1` live in `~/.cache/vectorcompiler/models/` via `./scripts/dev.py fetch-models` or `MANIFOLD_AUTO_DOWNLOAD=1`, or via `MANIFOLD_*` env vars / `adapter_weights`):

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

Each of the **seven default tools** maps to a `manifold <subcommand>` and enforces strict JSON Schemas (`additionalProperties: false`), MCP `annotations`, `outputSchema` + `structuredContent`, concise text summaries, and actionable `isError: true` recovery hints.

| MCP Tool | CLI Subcommand | What It Does | Annotations |
|---|---|---|---|
| `manifold_synth` | `manifold synth` | Synthesize minimal Wasm from `--io`/`cases`/`typed_cases` or zero-shot `--prompt`/`--hidden-state`/`hidden_states` using unified `--effort fast\|balanced\|thorough` presets (backed by constrained decoding, tree search, latent jumps, smooth repair, and symbolic fallback), enforce wall-clock `budget_ms` + `"meter"` telemetry, prove with Z3 CEGIS, and optionally link or decompile | `idempotent` |
| `manifold_superopt` | `manifold superopt` | Lift core `.wasm` (`--all-exports`/`--exports` or single export) / load IR / shorthand, superoptimize via `egg`, run the 16-probe Behavioral Firewall (`--verify-probes` + `"firewall"` telemetry), prove Z3 equivalence, and optionally emit signed `DSSEv1`/HMAC receipts | `idempotent` |
| `manifold_verify` | `manifold verify` | Formally prove full-domain `QF_BV`/`QF_UFBV`/`QF_FPBV`/`QF_ABV` equivalence via Z3/Bitwuzla/fuzzer, emit SMT-LIB2, or verify `.vcreceipt.json` against `.wasm` | `readOnly`, `idempotent` |
| `manifold_decompile` | `manifold decompile` | Render validated Program IR v2 or lifted `.wasm` lazily to `expr`, `rust`, `python`, or `c` | `readOnly`, `idempotent` |
| `manifold_run` | `manifold run` | Run `.vcir` / inline IR / `.wasm` / `ir_tokens` inside Wasmtime under hard fuel, wall-clock, bounded linear memory (`--memory-hex`), `read_memory_len` / fail-closed `expect_memory_hex` verification, exact `eval_trace` (`--trace` / `predict_trace`), & `allow_only` caps | `readOnly`, `idempotent` |
| `manifold_link` | `manifold link` | List `std.*` packs, search `.wasm`/`.wit`/`std.*` in $\mathbb{R}^{256}$, index `.vlst.json`, `mine` frequent verified subroutines, `compose` verified typed DAGs, `emit_wit` Component Model `.wit` interfaces, or `emit_component` compiled `.component.wasm` binaries | `idempotent` |
| `manifold_mask` | `manifold mask` | Query valid next-token stack/type/branch/memory logit masks over `vc-ir` (`i32_core` or `typed_wasm`, including `helpers` / `emit_json_schema` / `prefix_names`) or run persistent `manifold mask-server` | `readOnly`, `idempotent` |

### Unified `v6.0.0` Compiler Controls & Execution Pipeline

- **`manifold_synth` (`manifold synth`):** Accepts `--effort fast|balanced|thorough` (plus optional overrides `wss_scale`, `root_lts_budget`, `intact_jump`, `pop_size`, `max_iters`, `smc_particles`), `prompt`, `hidden_state`, multi-token `hidden_states` (`T x d_in` JSON) or compact **`hidden_states_f16_b64` + `hidden_states_shape`** (`3.51x` smaller wire payload) via **`DirectLatentWasmDecoder` (`direct_latent_decoder_v1` v3, `32/40 = 80.0%` fast `50.4 ms` / `9/20 = 45%` compositional 0-shot, `0` code tokens)**, In-LLM `H_10` Turn-2 (`direct_in_llm_feedback_proj_v1` + `qwen25_15b_feedback_lora_v1` -> **`33/40 = 82.5%` pure-neural, `38/40 = 95%` closed-loop**), pure-Rust offline Turn-2 (`direct_feedback_proj_v1` / `MANIFOLD_DIRECT_FEEDBACK`), live `CompiledComponent` verification (`emit_component` `verify_component=true`), arbitrary single prompt-literal grounding, typed `link_builtin` / `link_table` synthesis, `adapter_weights`, `budget_ms` (`10..=60000`), and bounded MDL typed enumeration. Duplicate conflicting inputs fail closed.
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
- **Hermes / Qwen Verification:** Registered as a schema-strict, read-only/compute-only toolset (`additionalProperties: false`, zero host file-write args, 16 KiB output cap).
