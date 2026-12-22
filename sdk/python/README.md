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

### 1. Three-Line Quickstart (`AutoExecutableModel`)

```python
from vectorcompiler import AutoExecutableModel

# Aliases: "manifold-exec-14b", "manifold-exec-14b-v5", "manifold-exec-qwen3-8b", "manifold-exec-4b", "manifold-exec-4b-v5", "manifold-exec-8b"
with AutoExecutableModel.from_pretrained("manifold-exec-14b") as model:
    out = model.run(
        "Compute i32 a * b + c", io="2,3,5->11; 7,4,1->29; 0,9,4->4", args=[317, 241, 19]
    )
    print(out.answer)  # 76416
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
