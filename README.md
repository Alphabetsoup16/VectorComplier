# VectorCompiler · Execution Models for WebAssembly

[![VectorCompiler. AI that builds programs without writing source code.](docs/assets/execution-models.svg)](https://alphabetsoup16.github.io/VectorComplier/#studio)

**40 hours × $25 + a $75 bonus = $1,075.** Qwen3-4B and VectorCompiler turned that calculation into a 46-byte program. Change the inputs and run it again without another model call.

VectorCompiler explores how AI can build small tools directly. An **execution model** chooses operations and their inputs. The compiler turns those choices into WebAssembly (Wasm), a portable program. **Zero source-code tokens.** Reading the request and choosing instructions still take computation.

**[Compare build times →](https://alphabetsoup16.github.io/VectorComplier/#results) · [Replay the model outputs →](https://alphabetsoup16.github.io/VectorComplier/#studio)** · [Run locally](#try-the-compiler) · [Python SDK](sdk/python/README.md) · [Models](https://huggingface.co/swolf616/vectorcompiler)

## Run the same calculation in Wasm and Python

[Run a million paychecks](https://alphabetsoup16.github.io/VectorComplier/#payroll). We combined five model-built functions with a handwritten Wasm loop. Change the overtime rule, compare Wasm and JavaScript on your device or download the equivalent Python.

[Turn 2,880 server readings into a monthly credit](https://alphabetsoup16.github.io/VectorComplier/#pipeline). Add a spike on day 30 and watch the credit rise by $50. Download the Python script to replay your edited month.

| Try it in your browser | What to look for |
| --- | --- |
| [Follow the calculation](https://alphabetsoup16.github.io/VectorComplier/#trace) | Four Wasm modules check readings, find unusual jumps, sort them and calculate daily credits. Select a step to inspect the matching Python function. |
| [Live invoice rule compiler](https://alphabetsoup16.github.io/VectorComplier/#demo) | Edit the rule (20% -> 30% off) to rebuild both Wasm and Python side by side; total drops from $451 to $401.50. |
| [Catch a boundary bug](https://alphabetsoup16.github.io/VectorComplier/#verify) | See why “over $100” and “at least $100” can pass the same test and disagree at the boundary. |
| [Compare a million invoices](https://alphabetsoup16.github.io/VectorComplier/#scale) | Recorded median runtime: `150.62 ms` in CPython vs `10.54 ms` in Wasm (`14.3×`). |

These are **prepared WebAssembly examples** and a fixed invoice template. Your browser runs the compiled programs locally. The [model results](#what-the-tests-show) measure what the model built from prompts.

Run the same 4-stage pipeline locally with native Ed25519 `DSSEv1` receipts and zero-ambient `.component.wasm` export:

```sh
MANIFOLD_BIN="$PWD/target/release/manifold" python3 examples/verified_pipeline_demo.py
```

Current release `v6.17.0` pairs the extended `ArenaMicroIRSpec` (dual inputs, scratch memory, nested loops, and 5-band 320 B `0xA5` canary guards) with capability-scoped host import checks and honest Ed25519 `DSSEv1` provenance receipts. `main` additionally includes the hardened stateful/multi-input `ArenaMicroIR` parser from PR #117 (`pre_stmts`, guarded loops, swaps, and slice bounds).

For single-function decompilation, supported modules can be inspected as Python **after** compilation:

```sh
manifold decompile --wasm module.wasm --export run --lang python
```

```python
def run(a: int, b: int, c: int) -> int:
    return (a * b) + c
```

More complex modules can produce pseudocode that needs editing. Decompilation cannot restore original names or comments.

## How well does the model work?

Our goal is for one model to turn an unfamiliar request into a reusable WebAssembly program with zero source-code tokens.

- On the [14B release benchmark](#what-the-tests-show), 542 of 730 executable tasks produced programs that passed the checks. The model declined the other 188 and all 268 safety requests. New requests can still produce incorrect programs.
- On [136 tasks with Qwen3-4B](#what-the-tests-show), VectorCompiler passed **83/136** in a median **79 ms** per task. Python generation passed **72/136** in **699 ms**. Timing includes generation and testing.

## From a request to an answer

1. A language model reads a request like [“Compute i32 317 * 241 + 19.”](benchmarks/research_v1/pilot_120/prompts.jsonl#L7)
2. The **execution head**, a trained part of the model, reads the model’s internal state and selects [instructions](docs/PROGRAM_IR.md) such as multiply and add.
3. VectorCompiler’s Rust code builds a WebAssembly (Wasm) file. [Wasmtime](https://wasmtime.dev/) runs it with a work limit.

VectorCompiler can [optimize supported programs](docs/MANIFOLD_MCP.md) and prove the optimized version behaves like the original. Tests check the output against your examples.

[Architecture](docs/ARCHITECTURE.md) · [Rust crate map](crates/README.md) · [Model components](docs/EXECUTABLE_HEAD_SPEC.md) · [Inference](docs/MLX_AND_LATENT_SEARCH.md) · [Local model setup](docs/LOCAL_LLM_RUNTIME.md)

## Try the compiler

Install Git, Rust via rustup, Python 3.10+, Z3 and the Wasmtime CLI.

```sh
git clone https://github.com/Alphabetsoup16/VectorComplier.git
cd VectorComplier
cargo build --release --locked --bin manifold --bin vectorc
python3 scripts/demo_wasmtime.py --fast --out mul-add.wasm

wasmtime --invoke run mul-add.wasm 8 6 2
# 50
wasmtime --invoke run mul-add.wasm 12 6 2
# 74
```

The [fast demo](scripts/demo_wasmtime.py) uses five examples instead of model inference. Look for `equivalent=True` and check the mode. `synthesized` means the compiler found a candidate. `ref_ir` means it used the built-in reference. Z3 checks equivalence to that reference under 32-bit integer arithmetic.

### Give an agent one calculation

How many switches changed between two readings? Each bit represents one switch.
Compare two pairs of readings in a single call.

```sh
./target/release/manifold solve 'Count the differing bits between x and y' \
  --input '[[215,107],[7,7]]' --json
# result: [5, 0]
```

This example runs a known operation in Wasmtime. It needs no weights. Start with
`manifold doctor --json` to inspect your installation or
[connect an agent with a compact tool menu](docs/MANIFOLD_MCP.md#start-here-for-agents).

For a loop over text, fee calculations and cached permission checks, run [the SDK examples](examples/real_world_workflows.py) from the same directory.

```sh
MANIFOLD_BIN="$PWD/target/release/manifold" python3 examples/real_world_workflows.py
```

## What the tests show

### Direct Arena v3 · Calibrated 3-Head Consensus (`Qwen3-14B`, `v6.17.0`)

A frozen `Qwen/Qwen3-14B` (`40c069824f4251a91eefaf281ebe4c544efd3e18`) paired with three lightweight execution heads (`3 × 36.7 MB` fp32 safetensors, `V=130`, `L=16`) compiles `i32`/`u8`/`f32` folds, slices, result guards, and 4-field records directly to sandboxed WebAssembly with **zero source-code tokens**. At the pinned `cal_p95_jsd05` operating point (`tau_cal_prob=0.95`, `tau_max_jsd=0.05`, `tau_abstain=0.05`):

| Suite (`998` tasks total) | `prompt_only` | Wrong emits | Safety abstain | Boundary failures |
| --- | ---: | ---: | ---: | ---: |
| Unseen Contract Suite A (`160` exec + `64` neg) | **`120 / 160`** | **`0`** | **`64 / 64`** | **`0`** |
| Unseen Contract Suite B (`160` exec + `64` neg) | **`122 / 160`** | **`0`** | **`64 / 64`** | **`0`** |
| Unseen Contract Suite C (`128` exec + `64` neg) | **`70 / 128`** | **`0`** | **`64 / 64`** | **`0`** |
| Disjoint 60-Task Suite (`60` exec + `12` neg) | **`34 / 60`** | **`0`** | **`12 / 12`** | **`0`** |
| Contrast 36-Task Suite (`36` exec) | **`31 / 36`** | **`0`** | n/a | **`0`** |
| Held-Out Arena v3 (`186` exec + `64` neg) | **`165 / 186`** | **`0`** | **`64 / 64`** | **`0`** |
| **TOTAL (`730` exec + `268` neg)** | **`542 / 730` (`74.2%`)** | **`0 / 730`** | **`268 / 268`** | **`0`** |

- **Additional contrast robustness (`0` wrong emits gated):** Slice wording (`38/48` gated, `48/48` ungated), single-factor phrasing (`95/96` gated, `96/96` ungated), within-scan stage selection (`30/32` gated, `32/32` ungated), clamp and relation symmetry (`17/32` gated, `32/32` ungated), and enterprise contrasts (`102/137` gated, `120/137` ungated).
- **Latency (`float32` stacked KV runner + early exit, excludes backbone prefill):** **`35.89 ms`** head decode · **`0.087 ms`** IR lowering · **`1.89 ms`** first / **`1.86 ms`** warm Wasm execution (`24 / 24` fast-vs-sequential parity, `max_abs_diff = 1.10e-5`).
- **Order and metadata.** Changing the order and evaluation metadata preserved results across all six suites in both `prompt_only` and `interface_given` modes. Release `v6.17.0` ships this pinned Direct Arena v3 ensemble (`92dd08c6`); earlier Direct Arena v3 weights (`536/730` PO, `529/730` IG) remain archived at `fdf76479`.
- **Scope.** The three heads must agree and meet confidence checks. Passing the release checks does not guarantee correctness on other inputs. See the [Python SDK guide](sdk/python/README.md) and [pinned Hugging Face weights](https://huggingface.co/swolf616/vectorcompiler/tree/92dd08c6d03f3f64061d2ea5e503ab4f179dce1b).

### Earlier Paired Baseline (`Qwen3-4B`, `136` tasks)

On 136 small tasks, the Qwen3-4B execution model produced 136 programs that passed structural checks. **83 passed every supplied test.** [Try finding a wrong answer yourself.](https://alphabetsoup16.github.io/VectorComplier/#verify)

[![Tasks solved and median time to generate and test a program. Execution model 83 in 79 ms, Python 72 in 699 ms, constrained Wasm text 34 in 1079 ms.](docs/assets/decoder-comparison.svg)](https://alphabetsoup16.github.io/VectorComplier/#results)

Each method got one attempt and knew the input and output types. The [paired evaluation](benchmarks/results/m3_sealed_and_paired_qwen3_4b_results.json) measured six methods on one GPU. The chart shows three. [Timing](mlx/eval_m3_sealed_and_paired_cloud.py#L1518-L1599) excludes warmup and chat. The execution model averaged 18.37 internal instruction tokens.

Results depend on the task. Python with supplied arguments did better on a separate 60-task test. The earlier `v10` [12-task pilot](docs/ROADMAP.md#generalization) solved only 2 of 12 tasks with 14B search, which motivated Direct Arena v3 above.

[All results](benchmarks/results) · [Evaluation protocol](docs/RESEARCH_PROTOCOL.md) · [Verification limits](docs/THREAT_MODEL.md) · [Dataset](https://huggingface.co/datasets/swolf616/executable-bench-296)

## What comes next

Can the model build longer programs, handle unfamiliar wording and answer more requests without accepting more mistakes? See the [research roadmap](docs/ROADMAP.md).

## Build on VectorCompiler

- **Developers** can connect the [Python SDK](sdk/python/README.md) or use the [CLI and MCP server](docs/MANIFOLD_MCP.md).
- **Contributors** can start with the [development guide](docs/DEVELOPMENT.md), [contribution guidelines](CONTRIBUTING.md) and [design guide](docs/DESIGN.md).
- **Researchers** can browse the [references](docs/REFERENCES.md), [changelog](CHANGELOG.md) and [citation](CITATION.cff).

[Apache 2.0](LICENSE) · [Code of conduct](CODE_OF_CONDUCT.md) · [Notices](NOTICE)
