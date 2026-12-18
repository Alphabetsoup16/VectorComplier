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

---

## 3. Custom Backends (`ResidualExtractor`)

`LocalLatentRuntime` accepts any object implementing `extract_hidden_states(prompt: str) -> array[T, d_in]` (`Protocol` [`ResidualExtractor`](../sdk/python/vectorcompiler/mlx_runtime.py)). Plugging in custom `llama.cpp`, `vLLM`, `SGLang`, or frontier-model serving hooks requires no changes to the Rust `manifold` binary or `latent_bin_v1` wire protocol.
