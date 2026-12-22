# `vectorcompiler` Python SDK

**Executable Models** for frozen open-weight LLMs: compile hidden states directly to verified **WebAssembly** with **`0` emitted code tokens**, formal **Z3** equivalence proofs, and sandboxed **Wasmtime** execution.

The core `vectorcompiler` package has **zero mandatory runtime dependencies** and connects cleanly to the `manifold` Rust MCP server, binary tensor channel (`manifold latent-server`), and constrained logit-masking oracle.

## Install

```bash
# Zero-dependency core SDK (MCP client, LatentSession, MaskOracle, CLI, ExecutableHeadSpec)
pip install vectorcompiler

# With NumPy (SinglePassLatentGate, BackboneVocabResultProjector, WavefrontDecomposer)
pip install "vectorcompiler[numpy]"

# With Apple Silicon MLX runtime
pip install "vectorcompiler[mlx]"
```

## Quick Start

### 1. Exact `v9.4` (`Macro-IR v5`) Neural Checkpoint Reproduction (Pinned)

To reproduce the `Qwen3-14B v9.4` (`Macro-IR v5`, `172`-token) weights reported on the model card (`204/296` `eval_296`, `1,091/1,206` `val_1206`, `15/40` `RealWorldBench_v2`), download the **pinned** checkpoint revision and verify its SHA-256 before loading with the PyTorch/MLX runner:

```python
import hashlib
from pathlib import Path
from huggingface_hub import hf_hub_download

ckpt = Path(
    hf_hub_download(
        repo_id="swolf616/vectorcompiler",
        filename="qwen3_14b_exec_v5_ir172.safetensors",
        revision="f3c662e9e21c157257a9d88f5ee5a39336a7295e",
    )
)
sha = hashlib.sha256(ckpt.read_bytes()).hexdigest()
assert sha == "d59a62e9b6255f8a026cd4878a479a545a2c348f225379ea97983c6bfb49bba7", sha
print("Verified pinned v9.4 head:", ckpt.name, sha[:16])
```

Run evaluation with `Qwen/Qwen3-14B` via the repository's PyTorch evaluator (`mlx/train_v40_sft_cloud.py --epochs 0 --backbone Qwen/Qwen3-14B --layer-split 20 --ir-vocab-version v5 --init-repo swolf616/vectorcompiler --init-ckpt qwen3_14b_exec_v5_ir172.safetensors ...`).

### 2. Zero-Dependency Rust/Wasmtime SDK (`AutoExecutableModel` + `manifold`)

> **Provenance note:** `AutoExecutableModel` talks to the local Rust `manifold mcp` server (`execution_backend="rust_manifold_mcp"`). It runs VectorCompiler's Rust synthesizer, Z3 prover, and Wasmtime sandbox — it does **not** download or load `Qwen3` or `qwen3_*_exec_*.safetensors` weights. Always inspect `out.provenance` (or pass `require_neural_head=True` to fail closed if you require neural-head execution).

```python
from vectorcompiler import AutoExecutableModel

with AutoExecutableModel.from_pretrained("manifold-exec-14b-v5") as model:
    out = model.run(
        "Compute i32 a * b + c", io="2,3,5->11; 7,4,1->29; 0,9,4->4", args=[317, 241, 19]
    )
    print(out.answer)  # 76416
    print(out.provenance.to_dict())  # backend="rust_manifold_mcp", child_llm_head_loaded=False
    out.save_wasm("kernel.wasm")
    print(out.wasmtime_command(317, 241, 19))
```

### 2. Synthesize, superoptimize, and Z3-verify via `manifold`

```python
from vectorcompiler import ManifoldClient

with ManifoldClient() as mc:
    synth = mc.synth("1,2->3; 40,2->42", decompile="rust", effort="balanced", budget_ms=5000)
    opt = mc.superopt(ir=synth["module"], verify_probes=True)
    assert opt["firewall"]["passed"]
    proof = mc.verify(synth["module"], opt["module"])
    assert proof["equivalent"]

    # Hybrid natural-language + I/O disambiguation
    hyb = mc.synth(prompt="Compute x + x for 32-bit integer x.", io="0->0; 2->4")
    assert hyb["ok"]
```

### 2. Zero-JSON binary tensor channel (`LatentSession`)

```python
from vectorcompiler import LatentSession

with LatentSession() as ls:
    out = ls.synth(
        hidden_states, dtype="f16", param_types=["i32"], result_type="i32", effort="fast"
    )
    assert out["ok"] and len(out["z_prior"]) == 256
```

### 3. Type-safe constrained logit masking (`MaskOracle`)

```python
from vectorcompiler import MaskOracle

with MaskOracle(mode="typed_wasm", num_params=2, allow_memory=True) as oracle:
    res = oracle.query(prefix_tokens=[])
    assert res["mask"][3]  # local_get_0 allowed
```

### 4. Inspect & execute standalone `.wasm` with stock `wasmtime`

Every compiled kernel is standard WebAssembly that runs anywhere — including stock `wasmtime`:

```bash
wasmtime --invoke run kernel.wasm 317 241 19
# 76416
```

### 5. Drop-in Universal Executable Head (`0.30%–0.55%` of backbone params)

Inspect any `executable_head_spec_v1` manifest or `.safetensors` head checkpoint without loading gigabytes of weights:

```python
from vectorcompiler import ExecutableHeadSpec, inspect_checkpoint_header

info = inspect_checkpoint_header("qwen3_14b_exec_ir160.safetensors")
print(info.head_type, info.layer_split, info.num_params)
```

## Links

- **Repository:** https://github.com/Alphabetsoup16/VectorComplier
- **PyPI:** https://pypi.org/project/vectorcompiler/
- **Hugging Face Checkpoints:** https://huggingface.co/swolf616/vectorcompiler
- **ExecutableBench-296 Dataset:** https://huggingface.co/datasets/swolf616/executable-bench-296
- **Live Interactive Demo Space:** https://huggingface.co/spaces/swolf616/vectorcompiler-demo
- **Executable Head Spec:** https://github.com/Alphabetsoup16/VectorComplier/blob/main/docs/EXECUTABLE_HEAD_SPEC.md
- **Benchmark Card:** https://github.com/Alphabetsoup16/VectorComplier/blob/main/docs/BENCHMARK_CARD_V30.md
- **License:** Apache-2.0
