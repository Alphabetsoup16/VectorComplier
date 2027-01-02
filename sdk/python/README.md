# `vectorcompiler` Python SDK

Compile typed programs to WebAssembly and run them in Wasmtime. Direct execution heads can select programs with zero source-code tokens. The [contract example](../../examples/contract_cegar_demo.py) shows how to check a supplied program. Read each result with its assumptions and bounds.

The core `vectorcompiler` package has **zero mandatory runtime dependencies** and connects cleanly to the `manifold` Rust MCP server, binary tensor channel (`manifold latent-server`), and constrained logit-masking oracle.

[Run the optional local 4B execution model from the CLI, MCP or SDK](../../docs/MANIFOLD_MCP.md#optional-local-execution-model)

## Install

```bash
# Zero-dependency core SDK (MCP client, LatentSession, MaskOracle, CLI, ExecutableHeadSpec)
pip install vectorcompiler

# With NumPy (SinglePassLatentGate, BackboneVocabResultProjector, WavefrontDecomposer)
pip install "vectorcompiler[numpy]"

# With Apple Silicon MLX runtime
pip install "vectorcompiler[mlx]"
```

## Current release (`v6.18.0`)

Current release `v6.18.0` adds declarative Arena postcondition contracts (`vectorcompiler.arena_contracts`), the Z3 `BitVec(32)` Contract-CEGAR verifier with opt-in probe-first concrete rejection screening (`use_probe_screen=True` for synthesis loops, `False` by default for direct bounded queries, deduplicated symbolic fallback), element-type clause validation (`CLAUSE_ELEM_TYPES`), explicit `max_len`, `fallback_reason`, and `checked_representation` metadata, `PROOF_SCOPE_INFERRED_CONTRACT_PROVEN` receipt attestation, `examples/contract_cegar_demo.py`, and the hardened `ArenaMicroIR` parser (`pre_stmts`, guarded loops, swaps, slice bounds, local-`m` handling, and `_expr_uses_local`), alongside the pinned Direct Arena v3 (`Qwen3-14B`) calibrated 3-head consensus ensemble.

```python
from vectorcompiler import ArenaContract, verify_arena_contract_z3
from vectorcompiler.arena_micro_ir import parse_python_arena_ir

spec, err = parse_python_arena_ir(
    "def kernel(a, n):\n    out = []\n    for i in range(n):\n        if a[i] >= 0:\n            out.append(a[i])\n    return len(out)\n",
    "i32",
    "slice",
    out_elem_type="i32",
)
assert spec is not None and err == "ok"
ver = verify_arena_contract_z3(
    spec,
    ArenaContract(clauses=({"kind": "non_negative"},)),
    max_len=3,
)
print(ver["status"], ver["method"], ver["fallback_reason"])
```

See [`examples/contract_cegar_demo.py`](../../examples/contract_cegar_demo.py) for the zero-LLM Contract-CEGAR bounded sort demo and [`examples/verified_pipeline_demo.py`](../../examples/verified_pipeline_demo.py) for the 4-stage Stateful & Multi-Input Telemetry & SLA Pipeline (`validate`, `baseline_drift`, `sort_spikes`, `sla_summary`; `1,387 B` total, `0` imports).

## Quick Start

### 1. Legacy Single-Head Neural Execution (`Macro-IR v5`, Pinned for Compatibility)

For backward compatibility with the earlier single-head `Macro-IR v5` (`172`-token) API (`204/296` `eval_296`, `1,091/1,206` `val_1206`, `15/40` `RealWorldBench_v2`), load the pinned `manifold-exec-14b-v5` checkpoint with SHA-256 verification and truthful `RuntimeProvenance`. For new `Qwen3-14B` deployments, prefer Direct Arena v3 (Section 8).

```python
from vectorcompiler import AutoExecutableModel

# Downloads pinned revision f3c662e9e21c157257a9d88f5ee5a39336a7295e and verifies SHA-256
# d59a62e9b6255f8a026cd4878a479a545a2c348f225379ea97983c6bfb49bba7 before loading.
with AutoExecutableModel.from_pretrained(
    "manifold-exec-14b-v5",
    backend="mlx",  # or backend="torch"
    backbone_path="/path/to/qwen3-14b-4bit",  # omit for backend="torch" HF download
    require_neural_head=True,
) as model:
    out = model.run("Given i32 a and b, return a * b + 17.", args=[12, 10])
    print(out.answer)  # 137
    print(out.provenance.to_dict())  # child_llm_head_loaded=True, requested_head_matches_child=True
```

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

### 3. Synthesize, superoptimize, and Z3-verify via `manifold`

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

### 4. Zero-JSON binary tensor channel (`LatentSession`)

```python
from vectorcompiler import LatentSession

with LatentSession() as ls:
    out = ls.synth(
        hidden_states, dtype="f16", param_types=["i32"], result_type="i32", effort="fast"
    )
    assert out["ok"] and len(out["z_prior"]) == 256
```

### 5. Type-safe constrained logit masking (`MaskOracle`)

```python
from vectorcompiler import MaskOracle

with MaskOracle(mode="typed_wasm", num_params=2, allow_memory=True) as oracle:
    res = oracle.query(prefix_tokens=[])
    assert res["mask"][3]  # local_get_0 allowed
```

### 6. Inspect & execute standalone `.wasm` with stock `wasmtime`

Every compiled kernel is standard WebAssembly that runs anywhere — including stock `wasmtime`:

```bash
wasmtime --invoke run kernel.wasm 317 241 19
# 76416
```

### 7. Drop-in Universal Executable Head (`0.30%–0.55%` of backbone params)

Inspect any `executable_head_spec_v1` manifest or `.safetensors` head checkpoint without loading gigabytes of weights:

```python
from vectorcompiler import ExecutableHeadSpec, inspect_checkpoint_header

info = inspect_checkpoint_header("qwen3_14b_exec_ir160.safetensors")
print(info.head_type, info.layer_split, info.num_params)
```

### 8. Direct Arena v3 · Calibrated 3-Head Consensus (`Qwen3-14B`, `0` Source Tokens)

For the high-level API, install the SDK and both binaries from the same checkout.
Use Python 3.10+ and a machine that can hold the BF16 backbone (~30 GB of
weights plus runtime memory). CUDA is preferred. The loader also supports
explicit `device="cpu"` or `device="mps"` on compatible hardware.

```sh
python -m pip install './sdk/python[torch]'
export MANIFOLD_PYTHON="$(python -c 'import sys; print(sys.executable)')"
manifold models pull exec-14b
```

Only the pull step downloads weights. Python users can call `ExecutionModel.pull()`
instead. Both use the same pinned Hugging Face cache.

```python
from vectorcompiler import ExecutionModel

model = ExecutionModel.from_pretrained("exec-14b")
reply = model.execute(
    "Count i32 values strictly greater than s0. Return a wrapping i32.",
    [6, 12, 18, 20],
    s0=8,
    elem_type="i32",
    cases=[{"input": [8, 9], "s0": 8, "expect": 1}],
)
if reply["abstained"]:
    print(reply["reason"], reply.get("decision"))
else:
    print(reply["result"], reply["cases_passed"])
```

To reuse a prediction, call `program = model.compile(prompt)` once. It returns
`None` on abstention. Otherwise inspect `program.spec`, test `program.run(values, s0=8)`
on independent examples and export `program.wasm()` as bytes. This uses the
[arena ABI](vectorcompiler/arena_micro_ir.py) with input, length and output
pointers and optional scalar. The program can run without the model.
The SDK, CLI and MCP compare expected float outputs at Wasm `f32` precision.
Integer outputs remain exact. Passing examples checks those inputs only. A mismatch raises an exception.
See [CLI and MCP](../../docs/MANIFOLD_MCP.md#typed-arrays-with-exec-14b) for limits.

#### Low-level decoder

Load the pinned `Qwen/Qwen3-14B` (`40c069824f4251a91eefaf281ebe4c544efd3e18`) Direct Arena v3 calibrated consensus ensemble (`swolf616/vectorcompiler`, revision `92dd08c6d03f3f64061d2ea5e503ab4f179dce1b`) with SHA-256 verification and pass the manifest's `pinned_operating_point` (`cal_p95_jsd05`) explicitly (`decode_consensus_fast` defaults to ungated thresholds when omitted):

```python
from vectorcompiler import (
    ARENA_DIRECT_V3_PUBLIC_RELEASE,
    load_arena_direct_v3_consensus,
)

runner, manifest = load_arena_direct_v3_consensus(
    "/path/to/qwen3_14b_arena_direct_v3_consensus.json", device="cuda"
)
op = manifest["pinned_operating_point"]  # cal_p95_jsd05
pred = runner.decode_consensus_fast(
    enc_stack,
    enc_pad_mask,
    prompt=prompt,
    temperatures=op["temperatures"],
    tau_cal_prob=float(op["tau_cal_prob"]),  # 0.95
    tau_max_jsd=float(op["tau_max_jsd"]),  # 0.05
    tau_abstain=float(op["tau_abstain"]),  # 0.05
    early_exit=bool(op["early_exit"]),  # True
)
# Verified at 0/730 wrong-emits, 268/268 safety abstention, 0 boundary failures, 542/730 PO (35.89 ms decode).
```

> **Scope note:** On the release benchmark, `cal_p95_jsd05` recorded zero wrong emissions in 730 executable tasks and abstained on all 268 negative requests (`34/60` on the disjoint 60-task suite, `70/128` on Unseen Contract Suite C). For `interface_given` mode, supply `manifest["calibration"]["interface_given_temperatures"]`. See `ARENA_DIRECT_V3_PUBLIC_RELEASE` for pinned SHA-256 digests. Release `v6.17.0` keeps this pinned ensemble (`92dd08c6`); earlier Direct Arena v3 weights (`536/730` PO, `529/730` IG) remain archived at `fdf76479`.

### 9. Direct Arena v2 · Fast 3-Head Consensus (`Qwen3-14B`, Backward Compatibility)

> **Install:** `vectorcompiler.arena_consensus` (`load_arena_direct_v2_consensus`, `FastConsensusArenaV2Runner`) is part of the current release (earlier Direct Arena v2 API kept for backward compatibility):
> ```bash
> pip install "vectorcompiler>=6.18.0"
> ```

Load the pinned `Qwen/Qwen3-14B` Direct Arena v2 consensus ensemble (`swolf616/vectorcompiler`, revision `95c01e041d5eed433749309f2f6d3aaf835fa86a`) with SHA-256 verification and pass the manifest's `pinned_operating_point` explicitly (`decode_consensus_fast` defaults to `tau_prob=0.0`, ungated, when omitted):

```python
from vectorcompiler import (
    ARENA_DIRECT_V2_PUBLIC_RELEASE,
    direct_v2_to_arena_micro_ir,
    extract_direct_v2_literals,
    load_arena_direct_v2_consensus,
    lower_arena_micro_ir_module,
)

runner, manifest = load_arena_direct_v2_consensus(
    "/path/to/qwen3_14b_arena_direct_v2_consensus.json", device="cuda"
)
op = manifest[
    "pinned_operating_point"
]  # tau_prob=0.97, tau_margin=0.0, dtype="float32", early_exit=True
pred = runner.decode_consensus_fast(
    enc_stack,
    enc_pad_mask,
    prompt=prompt,
    tau_prob=float(op["tau_prob"]),  # 0.970 (defaults to 0.0 if omitted)
    tau_margin=float(op["tau_margin"]),  # 0.0
    early_exit=bool(op["early_exit"]),  # True
)
# Verified at 0 wrong-emits, 100% safety abstention, 36-42 ms total cold latency on L40S.
```

> **Scope note:** At `tau_prob=0.970`, recall on unseen contract phrasings with compositional constructs is conservative (`7/128`, vs `51/128` ungated; `20/60` on the disjoint 60-task suite; `126/156` on held-out Arena v2). See `ARENA_DIRECT_V2_PUBLIC_RELEASE` for pinned SHA-256 digests.

## Source and tests

| Surface | Entry point |
| --- | --- |
| Manifold MCP requests and local subprocess selection | [`client.py`](vectorcompiler/client.py) |
| Token masking and binary tensor transport | [`mask.py`](vectorcompiler/mask.py) and [`latent.py`](vectorcompiler/latent.py) |
| Model execution and verification results | [`auto.py`](vectorcompiler/auto.py), [`neural.py`](vectorcompiler/neural.py) and [`exec4b.py`](vectorcompiler/exec4b.py) |
| Optional in-process acceleration | [`native_accel.py`](vectorcompiler/native_accel.py) and [the PyO3 extension](../../crates/vc-py/README.md) |

Build matching `manifold` and `vectorc` binaries for tests that exercise the Rust subprocesses. Run the [SDK tests](tests/) from the repository root.

```bash
PYTHONPATH="$PWD/sdk/python" python -m pytest -q sdk/python/tests
```

See the [development guide](../../docs/DEVELOPMENT.md) for binary overrides and the [MLX tooling guide](../../mlx/README.md) for research-side evaluators.

## Links

- **Repository:** https://github.com/Alphabetsoup16/VectorComplier
- **PyPI:** https://pypi.org/project/vectorcompiler/
- **Hugging Face Checkpoints:** https://huggingface.co/swolf616/vectorcompiler
- **ExecutableBench-296 Dataset:** https://huggingface.co/datasets/swolf616/executable-bench-296
- [Prepared execution examples](https://huggingface.co/spaces/swolf616/vectorcompiler-demo) · Download Wasm and replay locally. No live inference.
- **Executable Head Spec:** https://github.com/Alphabetsoup16/VectorComplier/blob/main/docs/EXECUTABLE_HEAD_SPEC.md
- **Benchmark Card:** https://github.com/Alphabetsoup16/VectorComplier/blob/main/docs/BENCHMARK_CARD_V30.md
- **License:** Apache-2.0

### Execution and proof boundaries

For local Torch inference, install `vectorcompiler[torch]` and supply compatible Qwen3 and head weights. The SDK includes the decoder. Neural calls accept explicit `param_types`, `result_type`, `locals_`, `helpers`, `imports`, `memory_pages` and execution `memory_hex`. Omit the result type to allow inference. Use the synthesis backend for `io`, `effort` and `budget_ms`. Neural decoding rejects these options.

For an existing scalar output, run several independent inputs with one compilation per batch. The client must run locally and have access to the temporary Wasm file.

```python
from vectorcompiler.client import ManifoldClient

# out is an ExecutableOutput for a two-argument function.
with ManifoldClient() as client:
    rows = out.run_batch([[2, 3], [5, 7]], client=client)
    print([row["result_scalar"]["value"] for row in rows])
```

The SDK uses the module's declared export name for single and batch calls. For memory-backed modules, pass `memory_hex` to `run_batch` to seed each row with the same bytes. By default each row starts with the module's initial memory. A trap aborts the batch. Subsequent calls can reuse the client.

For candidate verification, `AccelBackend.eval_cases_batch` keeps a result for each request even when a case fails. Compatible Manifold servers compile once per consecutive group with the same memory settings. Older servers run one case at a time. The SDK detects support automatically and forwards the guest deadline on both paths.

Direct callers of `ManifoldClient.run(cases=...)` can set `continue_on_error=True` on servers advertising `vectorcompiler/run_case_errors` to inspect failed rows by index. Check each row's `ok` before reading its result. A module or request error still fails the whole call.

A concrete input that disproves equivalence is reported as `concrete refutation` when found before SMT solving. An abstract host mismatch has no concrete output values. When explicit SMT verification with a linked host produces matching replay outputs, the check raises an inconclusive error. No mismatch receipt is issued for that check.

A sampled match leaves `formal_equivalent` unset or null. A counterexample makes it false. Check the solver and the independent reference or contract before relying on a positive proof. A self-check alone only checks the candidate against itself.

The calibrated engine gives explicit arguments precedence over prompt literals on every path. By default, cache reuse requires the same prompt and bound inputs. For a verified function that covers every input of its signature, a trusted caller can supply the same versioned `contract_id` on requests and `proven_contract_id` on the candidate. These identifiers are caller attestations. Never derive them from passing examples or model output. Change them when dependencies or assumptions change.

Passing `safety_contract` to `model.run` checks the property without issuing a certificate. For the lower-level API use `client.certify_contracts(ir, [contract], proof_only=True)` and inspect `all_contracts_proven`. Signed issuance remains the default for `certify_contracts` and requires a signing key. Use matching SDK and Manifold builds.

### Check a fast candidate before trying a fallback

`run_public_verified_cascade` checks Program IR against the examples you supply.
Use `result.selected_output` for the checked IR. It returns a fresh copy or
`None` when both attempts fail. Read `result.selected_tier` for the winner and
`result.verified_artifact` for the verifier and case count. Raw runner outputs
are diagnostic only. Example checks do not prove equivalence or validate
separately supplied Wasm bytes.

Register reusable helpers with their exact input conditions. Local helper IDs
include nested code. Old snapshots remain readable. Replacing a custom ID with
different code requires an explicit replacement and updated evidence.

### Capability firewall, stateful Arena IR, and honest receipts (`artifact_security` & `verified_arena`)

`vectorcompiler.artifact_security` provides zero-dependency runtime security primitives for Wasm artifacts: `CapabilityPolicy`, `inspect_core_wasm_imports`, `inspect_wit_imports`, and `check_capability_policy` reject unauthorized imports before instantiation; `ContentAddressedArtifactCache` and SQLite-backed `DiskArtifactCache` enforce monotonic `proof_scope` ordering (`unverified < sampled_pass < cegar_blackbox < formal_proven`); and `PooledArtifactRunner` gates optional `vectorcompiler._vc_py.{CompiledWindow, CompiledI32}` pools behind the firewall policy.

`vectorcompiler.arena_micro_ir` (extended `ArenaMicroIRSpec`) supports dual inputs (`IN2_BASE=8256`), mutable scratch memory (`SCRATCH_BASE=12288`, `MAX_SCRATCH_ELEMS=256`), depth-2 nested loops, and 5-band `320 B` `0xA5` canary guard bands; `main` further hardens the parser with `pre_stmts`, guarded loops, swaps, and slice bounds (PR #117). `vectorcompiler.arena_contracts` adds zero-ML declarative postcondition contracts (`ArenaContract`, `validate_contract_for_output_mode`, `parse_inferred_contract_json`, `verify_arena_contract_z3`) with Z3 `BitVec(32)` verification and automatic tuple-normalized concrete fallback when Z3 is unavailable, returns `unknown`, or the kernel uses `f32`. `vectorcompiler.verified_arena` pairs this with optional `contract` / `contract_mode` receipt attestation (`PROOF_SCOPE_INFERRED_CONTRACT_PROVEN` strictly ordered below `property_and_example_checked` and `formal_proven`), capability-scoped host import checks (`inspect_wasm_imports`, `validate_import_allowlist`, rejecting duplicate Wasm import sections), and honest Ed25519 `DSSEv1` provenance receipts (`execute_and_attest_arena_dag`, `verify_arena_dag_receipt`, `execute_and_attest_hosted_module`, `verify_hosted_module_receipt`, `export_verified_component`, `verify_component_receipt`). See [`examples/contract_cegar_demo.py`](../../examples/contract_cegar_demo.py) for a runnable zero-LLM Contract-CEGAR loop.
