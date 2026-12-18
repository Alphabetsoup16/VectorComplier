# Local-LLM Latent Runtime & OpenAI-Compatible Server

VectorCompiler ships **local-LLM-first** on Apple Silicon MLX and open-weight coding backbones (`Qwen2.5-Coder-1.5B-Instruct-4bit`), letting local agents compile natural-language requests from continuous hidden states (`H_14`) directly into verified WebAssembly modules and Canonical-ABI **Component Model `.component.wasm`** binaries with **`0` code tokens emitted**.

---

## Architecture Overview

```mermaid
flowchart LR
  APP["Local Agent / IDE / curl<br/>OpenAI API or Python SDK"] --> SRV["vectorcompiler.server<br/>/v1/chat/completions & /v1/latent/compile"]
  SRV --> RT["LocalLatentRuntime<br/>sdk/python/vectorcompiler/mlx_runtime.py"]
  RT --> MLX["MlxQwenResidualBackend<br/>Qwen2.5-Coder 1.5B 4-bit H_14 (f16)"]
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

## 2. OpenAI-Compatible Local HTTP Server

Start the zero-dependency HTTP bridge on localhost:

```bash
# Pre-fetch release-hosted 1.5B checkpoints into ~/.cache/vectorcompiler/models
python3 scripts/dev.py fetch-models

# Start the server
PYTHONPATH=sdk/python python3 -m vectorcompiler.server \
  --model-dir /path/to/Qwen2.5-Coder-1.5B-Instruct-4bit \
  --auto-download \
  --host 127.0.0.1 \
  --port 8787
```

### Endpoints

| Method & Path | Purpose |
|---|---|
| `GET /health` | Readiness & runtime identifier (`vectorcompiler-local-latent`) |
| `GET /v1/models` | OpenAI `/v1/models` listing `vectorcompiler/local-latent` |
| `POST /v1/latent/compile` | Direct JSON latent compilation + optional `.component.wasm` emission |
| `POST /v1/chat/completions` | OpenAI Chat Completions wrapper compiling the latest user prompt via `H_14`, returning `usage.completion_tokens = 0` + `vectorcompiler` metadata |

### Example Request (`curl`)

```bash
curl -s http://127.0.0.1:8787/v1/chat/completions \
  -H "Content-Type: application/json" \
  -d '{
    "model": "vectorcompiler/local-latent",
    "messages": [{"role": "user", "content": "Return the greater of i32 x and y"}],
    "param_types": ["i32", "i32"],
    "result_type": "i32",
    "emit_component": true,
    "verify_component": true
  }'
```

- **`--warmup` / `--no-warmup`:** `python3 -m vectorcompiler.server` (and `LocalLatentRuntime.warmup()`) pre-warms Metal shaders and pings `manifold latent-server` before serving requests (pass `--no-warmup` to skip startup warmup).
- **Mid-LoRA & `H_10` Turn-2 Refinement:** `MlxQwenResidualBackend` accepts optional `lora_weights`, `feedback_proj_weights`, and `feedback_lora_weights` checkpoints (`layer_start..layer_end` metadata inferred automatically), applies Turn-1 LoRA inside the compiled `_forward_layers` slice, retains `H_{layer_start}` via `extract_mid_pair()` / `cached_h_start()`, and provides `project_feedback_tokens()` + `refine_turn2_hidden()` for in-LLM soft-token refinement.

---

## 3. Apple Silicon MLX + Rust Performance Profile

Measured on Apple Silicon GPU (`mlx 0.32.5`, `Device(gpu, 0)`) against `Qwen2.5-1.5B-4bit` ([`mlx_optimizations_v610_results.json`](../benchmarks/results/mlx_optimizations_v610_results.json)) and `Qwen2.5-Coder-7B-Instruct-4bit` (`d_in = 3584`, `untied_lm_head = True`, [`qwen7b_scaling_v7_results.json`](../benchmarks/results/qwen7b_scaling_v7_results.json), [`flagship_7b_v8_results.json`](../benchmarks/results/flagship_7b_v8_results.json)):

| Stage | Before / Full | After / Selective Half | Gain / Parity |
|---|---|---|---|
| **1.5B Half-Model Load + Row Embed** | `26.80 ms` · `1,276.3 MB` | **`13.66 ms` · `478.2 MB`** | **`1.96x` load · `798.1 MB` saved (`62.5%`)**, `0.0` embed diff |
| **1.5B 14-Layer Forward (`mx.compile` + `"causal"` SDPA)** | `3.30–4.85 ms` eager | **`2.59–3.39 ms`** | Up to **`1.43x`** faster (`T=32`), **`0.0`** f16 diff |
| **7B Selective Half-Model (`367` tensors, `layers 0..13`)** | `4,089.84 MB` active (`173.12 ms` Python gen) | **`2,044.45 MB` active · `11.83–15.22 ms`** | **`50.0%` RAM saved · `11–14.6x` faster extraction** (incl. live Mid-LoRA) |
| **Rust Direct Decoder (`LatentSession` warm median)** | `33.90 ms` (`env`) / `+13 ms` reload | **`25.14 ms`** (`1.5B`) · **`27.98 ms`** (`7B`, `105`-tok) | Single-pass `encode_sequence` + per-path cache (`0` code tokens) |
| **Warm End-to-End Local Compile (MLX + Rust `fast`)** | ~`38+ ms` (`1.5B`) / `146.21 ms` LoRA-Wasm | **`22.79 ms` (`1.5B`) · `~32.9–43 ms` (`7B`)** | **`6.4x` faster median** (`9.8x` p95) vs Grammar-Constrained `LoRA-Wasm` |

Key runtime optimizations in [`mlx_runtime.py`](../sdk/python/vectorcompiler/mlx_runtime.py), [`latent.py`](../sdk/python/vectorcompiler/latent.py), and [`crates/vc-manifold`](../crates/vc-manifold/src/ops/synth/latent.rs):
- **Half-Model `load_safetensors_selective`:** Filters weights via native C++ `mx.load` mmap to load only `embed_tokens` + `layers.0..layer_end-1` (supporting both single-file and sharded `.safetensors.index.json` checkpoints).
- **Row-Only Quantized Embedding Lookup:** Dequantizes only the `T` prompt token rows (`~100 KB`) rather than the entire `151,936 × d_model` vocabulary matrix.
- **Compiled Shapeless FlashAttention:** Wraps all `layer_end` blocks in `mx.compile(..., shapeless=True)` with `mx.unflatten` / `mx.flatten` and `mx.fast.scaled_dot_product_attention(..., mask="causal")`.
- **Single-Pass `DirectLatentWasmDecoder` & Path Cache:** Encodes `H_14` cross-attention K/V memory once per request (`encode_memory_prefix` / `encode_sequence`) and caches explicit `adapter_weights` paths on `ManifoldEngine`.

---

## 4. Custom Backends (`ResidualExtractor`)

`LocalLatentRuntime` accepts any object implementing `extract_hidden_states(prompt: str) -> array[T, d_in]` (`Protocol` [`ResidualExtractor`](../sdk/python/vectorcompiler/mlx_runtime.py)). Plugging in custom `llama.cpp`, `vLLM`, `SGLang`, or frontier-model serving hooks requires no changes to the Rust `manifold` binary or `latent_bin_v1` wire protocol.
