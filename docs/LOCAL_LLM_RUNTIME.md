# Local-LLM Latent Runtime & OpenAI / Anthropic Server

VectorCompiler ships **local-LLM-first** on Apple Silicon MLX and open-weight coding backbones — **`Qwen3-14B-4bit`** (`layer_split=20`, `160`-tok `Macro-IR v4`, `qwen3_14b_exec_ir160.safetensors` + unified `H_20` gate, extractor, drafter, and projector), **`Qwen3-8B`** (`layer_split=18`, `160`-tok `qwen3_8b_exec_ir160.safetensors`), **`Qwen3-4B`** (`layer_split=18`, `160`-tok `qwen3_4b_exec_ir160.safetensors` + `H_18` gate), and **`Llama-3.1-8B`** (`layer_split=24`, `llama31_8b_v19_sft.safetensors`) — plus legacy `Qwen2.5-Coder` compatibility, letting local agents compile natural-language requests from continuous hidden states directly into verified WebAssembly modules and Canonical-ABI **Component Model `.component.wasm`** binaries with **`0` code tokens emitted**.

Use `AutoExecutableModel.from_pretrained("manifold-exec-14b")` (or `"manifold-exec-qwen3-8b"`, `"manifold-exec-4b"`, `"manifold-exec-8b"`) for the high-level Python loader, or `LocalLatentRuntime` below for low-level MLX runtime control.

---

## Architecture Overview

```mermaid
flowchart LR
  APP["Local Agent (Claude/Codex/Hermes/Aider)<br/>manifold launch / Anthropic & OpenAI HTTP"] --> SRV["vectorcompiler.server<br/>/v1/messages, /v1/chat/completions, /v1/latent/compile"]
  SRV --> RT["LocalLatentRuntime<br/>sdk/python/vectorcompiler/mlx_runtime.py"]
  RT --> MLX["MlxQwenResidualBackend<br/>Qwen2.5-Coder 7B / 1.5B 4-bit H_14 (f16)"]
  MLX -- "latent_bin_v1 binary stdio (0.01 ms ping)" --> MAN["manifold latent-server<br/>DirectLatentWasmDecoder + Wasmtime + Z3"]
  MAN --> OUT["Verified .wasm + Component (.component.wasm)<br/>+ optional Rust decompilation"]
```

---

## 1. Python SDK (`LocalLatentRuntime`)

```python
from vectorcompiler import LocalLatentRuntime, MlxQwenResidualBackend

backend = MlxQwenResidualBackend("/path/to/Qwen2.5-Coder-1.5B-Instruct-4bit")

with LocalLatentRuntime(backend, auto_download_models=True) as rt:
    res = rt.compile_from_prompt(
        "Compute the sum of two signed 32-bit integers a and b",
        param_types=["i32", "i32"],
        result_type="i32",
        effort="fast",
        decompile="rust",
        emit_component=True,
        verify_component=True,
    )
    print(res["wasm_bytes"], res["component"]["component_verified"])
    print(res["decompile"])  # Lazy human-readable Rust preview
```

### Key Options (`compile_from_prompt`)

- **`param_types` / `result_type` / `locals` / `memory_pages`:** Optional explicit typed signature (auto-predicted by `DirectLatentWasmDecoder` when omitted).
- **`typed_cases`:** Optional closed-loop execution cases (`MANIFOLD_DIRECT_FEEDBACK` + Z3/Wasmtime search).
- **`slice_input=(values, elem_kind)`:** Packs typed `u8`/`i32`/`i64`/`f32` linear-memory test buffers automatically via `encode_slice_memory`.
- **`emit_component=True` + `verify_component=True`:** Emits a validated Component Model binary (`cabi_realloc` + `list<T>`/`string`) and verifies instantiation live via `wasmtime::component::Component`.
- **`decompile="rust"|"python"|"c"|"expr"`:** Lazy source rendering strictly *after* Wasm verification (`telemetry["code_tokens_emitted"] == 0`).

---

## 2. OpenAI & Anthropic Local HTTP Server (`server.py`) & Agent Launcher (`launch.py`)

Start the zero-dependency HTTP bridge on localhost (`detect_model_profile` identifies active `gemma4`, `llama8b`, `14b`, `8b`, and `4b` backbone profiles from `config.json`; pass `--native-head-weights` or explicit checkpoint overrides via `resolve_server_assets`):

```bash
# Pre-fetch SHA-256-verified 1.5B + Flagship 7B v10 checkpoints (models-v8.0.0)
python3 scripts/dev.py fetch-models

# Start the server (supports /v1/messages JSON+SSE, /v1/chat/completions, /v1/latent/compile)
PYTHONPATH=sdk/python python3 -m vectorcompiler.server \
  --model-dir /path/to/Qwen2.5-Coder-7B-Instruct-4bit \
  --route-mode auto \
  --upstream-url http://127.0.0.1:8000 \
  --auto-download \
  --host 127.0.0.1 \
  --port 8787

# Or one-command launch any coding agent preset (claude | codex | hermes | aider | openai)
manifold launch claude --model-dir /path/to/Qwen2.5-Coder-7B-Instruct-4bit --route-mode hybrid --upstream-url http://127.0.0.1:8000 -- -p "Return i32 a + b"
manifold launch codex --url http://127.0.0.1:8787 --dry-run
```

### Hybrid Agent Router (`router.py`) & `verdict_assumptions`

- **Route Modes (`--route-mode`):** `auto` enables `hybrid` whenever `--upstream-url` is supplied (`latent_only` otherwise). In `hybrid` mode, `classify_request()` routes `tool_use`/chat/repo requests to `--upstream-url` (`--upstream-api-key`, `--upstream-model`), while pure compute kernels (`explicit_contract` or `kernel_spec_detected`) execute in latent space (`X-VectorCompiler-Route: latent`, `0` completion tokens). Clients can override per request via `X-VectorCompiler-Route: latent|upstream`, and failed or unsolved `hybrid` latent compilations fail closed to `--upstream-url` with `X-VectorCompiler-Route: upstream_fallback`.
- **Explicit TCB & Threat Model ([`THREAT_MODEL.md`](THREAT_MODEL.md), [`SKILL.md`](../skills/vectorcompiler/SKILL.md)):** Every `/v1/latent/compile` and latent `/v1/chat/completions` / `/v1/messages` response attaches `verdict_assumptions` (`tier`: `formally_proven_z3` | `verified_cases_bounded` | `valid_wasm_unverified_zero_shot` | `failed`, `structural_valid_wasm`, `z3_formal_equivalent`, `cases_passed`/`cases_total`, `host_import_axioms`, `resource_bounds`, `anti_gaming`).
- **Thread-Safe MLX Stream Affinity:** `MlxQwenResidualBackend` materializes weights via `mx.eval(...)` on load and pins MLX `mx.compile` + Metal evaluations onto a dedicated `vc-mlx` single-thread executor so concurrent `ThreadingHTTPServer` request threads never hit MLX cross-thread `Stream(cpu, k)` errors.

### Endpoints

| Method & Path | Purpose |
|---|---|
| `GET /health` | Readiness, `version`, `route_mode`, `upstream_configured`, `route_counts`, `native_head`, and `capabilities` |
| `GET /v1/models` | OpenAI `/v1/models` listing `vectorcompiler/local-latent` |
| `POST /v1/latent/compile` | Direct JSON latent compilation + `verdict_assumptions` + optional `.component.wasm` emission |
| `POST /v1/latent/plan` | Wavefront-parallel hierarchical multi-function `ModulePlan` synthesis & Wasmtime verification (`code_tokens_emitted = 0`) |
| `POST /v1/chat/completions` | OpenAI Chat Completions using JSON or SSE with `stream: true`, with upstream pass-through in hybrid mode |
| `POST /v1/messages` | Anthropic Messages router/wrapper (JSON & `stream: true` SSE `text/event-stream`, `?beta=true`, upstream pass-through) |

The local Chat Completions route compiles the request and then sends the rendered answer in a single content delta. The final choice chunk carries `vectorcompiler` and `verdict_assumptions`. Set `stream_options.include_usage` to receive zero-token usage in a separate chunk before `[DONE]`.

### Example Request (`curl`)

```bash
curl -s http://127.0.0.1:8787/v1/messages \
  -H "Content-Type: application/json" \
  -d '{
    "model": "vectorcompiler/local-latent",
    "max_tokens": 128,
    "messages": [{"role": "user", "content": "Return the greater of i32 x and y"}],
    "param_types": ["i32", "i32"],
    "result_type": "i32"
  }'
```

- **`--warmup` / `--no-warmup`:** `python3 -m vectorcompiler.server` (and `LocalLatentRuntime.warmup()`) pre-warms Metal shaders and pings `manifold latent-server` before serving requests (pass `--no-warmup` to skip startup warmup).
- **Mid-LoRA and `H_10` feedback:** `MlxQwenResidualBackend` accepts optional `lora_weights`, `feedback_proj_weights`, and `feedback_lora_weights` checkpoints. The bundled `manifold latent-server` reports a typed synthesis miss as an error with a hint and no feedback tensors. `LocalLatentRuntime.compile_from_prompt` raises `ManifoldError` for that request. The second-pass hook is available to compatible servers that return a successful reply with `solved_cases: false`. Built-in refinement also requires `z_spec` and `z_obs` in that reply.
- **Native `120`-Token Wasm Head Metadata (`qwen25_native_wasm_head_v1`):** `MlxQwenResidualBackend` also accepts optional `native_wasm_head_weights`, validated via `load_native_wasm_head_metadata(path)` (including `lora_targets` for attention-only or all-7-projection LoRA and `Qwen3` `q_norm`/`k_norm` + explicit `head_dim`) and exposed on `.native_head_metadata` (backward-compatible when `None`). See the [MLX checkpoint loader](../mlx/native_head_mlx.py) for the supported tensor layout.
- **Benchmark summaries:** Run `vectorcompiler eval-suite <result.json> [--json]` for the flagship v1 or research v1 M3 paired 136-task reports. The flagship summary includes greedy, FLEx and Turn-2 counts plus external transfer. Its code token total covers the reported greedy suites. M3 summaries show exactness, validity, latency and mean text and IR tokens for each paired arm. Other report formats exit with an error.
- **Local Coprocessor CLI (`vectorcompiler`), Backbone Profiles & Hierarchical Planner (`v20`, `v22`):** Run `vectorcompiler doctor [--json]` (checks `manifold`, live Wasmtime `20+22=42` probe, cached checkpoints, and `mlx`/`numpy`), `vectorcompiler mcp-config --client <claude|cursor|json>`, or `vectorcompiler plan <plan.json>`. `detect_model_profile()` recognizes `4b`, `8b`, `14b`, `llama8b`, and `gemma4`, `--native-head-weights` loads `qwen25_native_wasm_head_v1` metadata (including `add_special_tokens` and `source_model`), and [`HierarchicalLatentPlanner`](../sdk/python/vectorcompiler/planner.py) shares one `H_split` context across parallel wavefront function syntheses before linking via `ManifoldClient.plan_module`.
- **Single-Pass Neural Gate & Upper-Layer Resume (`v28`):** `MlxQwenResidualBackend(..., load_upper_tail=True)` optionally keeps `layers[layer_end..n_layers)`, `model.norm.weight`, and `lm_head` resident (`0.43s` load on `Qwen3-14B-4bit`) and exposes `resume_upper_layers(h_split, injected_tokens=None)` + `decode_token_id()`. Paired with [`latent_gate.py`](../sdk/python/vectorcompiler/latent_gate.py) (`SinglePassLatentGate` `0.0918 ms`, `CandidateRerankerHead` `0.0264 ms`, `ResultResidualProjector`, `InterleavedLatentExecutor`) and optional `neural_gate` / `hidden_states` args on [`router.py`](../sdk/python/vectorcompiler/router.py) (`classify_request`), requests route semantically from `H_split` while preserving header/tool/contract precedence and cleanly executing Wasmtime in `0.783 ms` mid-forward-pass (`interleaved_bench_v1_results.json`, `8/8`, `0` code tokens).
- **Aligned Result Projector, Streaming Readout & Drop-In `v30` Spec (`v29`, `v30`):** `AlignedResultProjector` (`vc_aligned_result_projector_v2`, `4.04M` params, `15.42 MB` F32) + dual-KV-cached `stream_interleaved_readout()` / `decode_token_ids()` achieve **`20/20`** exact verbatim multi-digit Wasmtime readout (vs `0/20` unmodified `Qwen3-14B-4bit`), **`10/10`** counterfactual switches, and **`6/6`** `0.0`-diff bypasses ([`interleaved_readout_v29_results.json`](../benchmarks/results/interleaved_readout_v29_results.json)). [`executable_head.py`](../sdk/python/vectorcompiler/executable_head.py) (`attach_executable_head`, `inspect_checkpoint_header`, `ExecutableHeadSpec`) plus `vectorcompiler inspect-head` / `vectorcompiler benchmark-card` package the entire stack (`53.20M` params / `0.360%` of `Qwen3-14B`, `24.13M` / `0.301%` of `Llama-3.1-8B`) under [`schemas/executable_head_spec_v1.schema.json`](../schemas/executable_head_spec_v1.schema.json).
- **MLX Metal Assumptions & Buffer Tuning:** `mx.compile(..., shapeless=True)` is automatically gated on `head_dim >= 64` (verified in [`test_mlx_assumptions.py`](../sdk/python/tests/test_mlx_assumptions.py) for `mlx 0.32.5` compiled SDPA). `configure_mlx_metal_env()` exposes opt-in `MLX_MAX_OPS_PER_BUFFER` / `MLX_MAX_MB_PER_BUFFER` tuning (`--max-ops-per-buffer`, `--max-mb-per-buffer`), while [`mlx_buffer_tuning_v81_results.json`](../benchmarks/results/mlx_buffer_tuning_v81_results.json) confirms MLX defaults already saturate single-pass 14-layer `7B` prefill (`1.0019x` delta: `12.305 ms -> 12.282 ms`, `0.0` numerical diff).

---

## 3. Apple Silicon MLX + Rust Performance Profile

Measured on Apple Silicon GPU (`mlx 0.32.5`, `Device(gpu, 0)`) against `Qwen2.5-1.5B-4bit` ([`mlx_optimizations_v610_results.json`](../benchmarks/results/mlx_optimizations_v610_results.json)) and `Qwen2.5-Coder-7B-Instruct-4bit` (`d_in = 3584`, `untied_lm_head = True`, [`qwen7b_scaling_v7_results.json`](../benchmarks/results/qwen7b_scaling_v7_results.json), [`flagship_7b_v8_results.json`](../benchmarks/results/flagship_7b_v8_results.json)):

| Stage | Before / Full | After / Selective Half | Gain / Parity |
|---|---|---|---|
| **1.5B Half-Model Load + Row Embed** | `26.80 ms` · `1,276.3 MB` | **`13.66 ms` · `478.2 MB`** | **`1.96x` load · `798.1 MB` saved (`62.5%`)**, `0.0` embed diff |
| **1.5B 14-Layer Forward (`mx.compile` + `"causal"` SDPA)** | `3.30–4.85 ms` eager | **`2.59–3.39 ms`** | Up to **`1.43x`** faster (`T=32`), **`0.0`** f16 diff |
| **7B Selective Half-Model (`367` tensors, `layers 0..13`)** | `4,089.84 MB` active (`173.12 ms` Python gen) | **`2,044.45 MB` active · `11.83–15.22 ms`** | **`50.0%` RAM saved · `11–14.6x` faster extraction** (incl. live Mid-LoRA) |
| **Rust Direct Decoder (`LatentSession` warm median)** | `44.68 ms` fast / `308.67 ms` thorough (`7B` pre-GEMM) | **`23.14 ms` (`1.93x`) fast · `121.14 ms` (`2.55x`) thorough** (`7B`) | `8/4/2/1` tiled `Linear::forward_batch_into` + 4-row unrolled MatVec + cached `encode_sequence` (`20.72 ms` solo parity) |
| **Warm End-to-End Local Compile (MLX + Rust `fast`)** | ~`38+ ms` (`1.5B`) / `146.21 ms` LoRA-Wasm | **`22.79 ms` (`1.5B`) · `~35–38 ms` (`7B`)** | **`6.4x` faster median** (`9.8x` p95) vs Grammar-Constrained `LoRA-Wasm` |

Key runtime optimizations in [`mlx_runtime.py`](../sdk/python/vectorcompiler/mlx_runtime.py), [`latent.py`](../sdk/python/vectorcompiler/latent.py), and [`crates/vc-manifold`](../crates/vc-manifold/src/ops/synth/latent.rs):
- **Half-Model `load_safetensors_selective`:** Filters weights via native C++ `mx.load` mmap to load only `embed_tokens` + `layers.0..layer_end-1` (supporting both single-file and sharded `.safetensors.index.json` checkpoints).
- **Row-Only Quantized Embedding Lookup:** Dequantizes only the `T` prompt token rows (`~100 KB`) rather than the entire `151,936 × d_model` vocabulary matrix.
- **Compiled Shapeless FlashAttention:** Wraps all `layer_end` blocks in `mx.compile(..., shapeless=True)` with `mx.unflatten` / `mx.flatten` and `mx.fast.scaled_dot_product_attention(..., mask="causal")`.
- **Single-Pass `DirectLatentWasmDecoder` & Path Cache:** Encodes `H_14` cross-attention K/V memory once per request (`encode_memory_prefix` / `encode_sequence`) and caches explicit `adapter_weights` paths on `ManifoldEngine`.

- **DFlash-v2 Parallel Block Speculative Decoding, `vc-py` & Calibrated 4-Tier Engine:**
  - **DFlash-v2 (`qwen3_14b_h20_dflash_drafter.safetensors`, `10.90M` params, `B=8`):** Uses `QwenNativeWasmHeadMLX.forward_kv_block_step` for incremental parallel block verification (`dflash_h20_ir160_results.json`): **`40/40` exact greedy parity**, `34/40` solved, **`80.57 ms` median vs `184.18 ms` greedy (`2.286×`) and `110.90 ms` AR speculative (`1.661×`)**, `1.98` mean rounds, `26` motif-accepted tokens.
  - **In-Process PyO3 Accelerator (`crates/vc-py`, `vectorcompiler.native_accel`):** Optional `abi3-py310` wheel accelerating `mask_step` (`0.0936 → 0.0022 ms`, **`42.55×`**), `compile_wasm_arith` (`3.5278 → 0.0038 ms`, **`928.37×`**), `execute_wasm_arith` (**`2.89×`**), and `execute_wasm_loop` (**`2.54×`**) with transparent `ManifoldClient` fallback (`vc_py_native_accel_results.json`).
  - **Lower-KV Prefix Reuse, `WasmRatchetCache` & `CalibratedExecutionEngine`:** Live MLX `pilot_120` (`wave5_phase3_runtime_mlx_results.json`, `calibrated_closed_loop_v41_results.json`): `LowerKvPrefixCache` `1.377×` p50 / `1.63×` p95 lower prefill (`0` mismatches); `CompiledStepBudgetCache` (`256 MiB`) `99.56%` hit rate / `0.999×` decode (memory-bandwidth bound); `WasmRatchetCache` `40/40` warm hits (`0.358 ms` p50, `0` neural decodes, `100%` Wasmtime re-exec); leak-free `CalibratedExecutionEngine` (`SplitConformalGuard(margin_scale=6.0)`) + `qwen3_14b_h20_zobs_repair_head.safetensors` (`94.51%` cond. acc. on `pilot_120` with **`11` live `z_obs` rescues**; **`72.73%`** cond. acc. on `RealWorldBench_v1` via `72.5%` honest abstention + `2` rescues).
  - **Learned Wavefront DAG Outliner (`qwen3_14b_h20_dag_outliner.safetensors`, `2.63 MB`) & `StitchMotifCodec` (`models/stitch_motifs_ir160_v1.json`):** `95.83%` binary / `93.33%` topology val acc, `17.87%` lossless compression on `long_gt_48`, and strict typed-case `require_behavioral_verify=True` non-regression fallback (`learned_dag_and_motifs_v41_results.json`).

---

## 4. Custom Backends (`ResidualExtractor`)

`LocalLatentRuntime` accepts any object implementing `extract_hidden_states(prompt: str) -> array[T, d_in]` (`Protocol` [`ResidualExtractor`](../sdk/python/vectorcompiler/mlx_runtime.py)). Plugging in custom `llama.cpp`, `vLLM`, `SGLang`, or frontier-model serving hooks requires no changes to the Rust `manifold` binary or `latent_bin_v1` wire protocol.
