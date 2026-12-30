# VectorCompiler · Execution Models for WebAssembly

[![VectorCompiler. AI that builds programs without writing source code.](docs/assets/execution-models.svg)](https://alphabetsoup16.github.io/VectorComplier/#signal)

An execution head reads a model’s internal state and chooses instructions. The compiler turns those instructions into WebAssembly. **Zero source-code tokens.** The model still processes the prompt and makes decisions.

**[Try the signal explorer →](https://alphabetsoup16.github.io/VectorComplier/#signal)** · [Run locally](#try-the-compiler) · [Python SDK](sdk/python/README.md) · [Models](https://huggingface.co/swolf616/vectorcompiler)

[See a real optimization](https://alphabetsoup16.github.io/VectorComplier/#verify). VectorCompiler reduced the monthly profit example from **71 to 46 bytes**. Z3 proved that the two calculations agree at the instruction level. That proof covers this optimization. You still need to check that the original rule matches your intent.

## A 137-byte Wasm loop for a 30-year mortgage

[Change the loan or pay extra →](https://alphabetsoup16.github.io/VectorComplier/#mortgage) For a $350,000 loan at 6.25%, $2,155.02 a month clears the balance in 30 years. Pay **one cent less** and 12 cents remain.

The browser searches for the payment. A [prepared program](docs/mortgage.vcir) compiled by VectorCompiler calculates every month. A separate calculation checks each balance and interest charge. The module has **zero imports** and runs in the browser’s built-in sandbox. No Python installation, separate sandbox or model server required.

This example measures the compiled calculation only. The browser supplies the search, checks and chart. It illustrates fixed monthly payments with interest rounded to cents, excluding taxes, insurance and fees.

## Find a sudden change in 96 readings

[Draw on the signal](https://alphabetsoup16.github.io/VectorComplier/#signal). A 197-byte program compares each reading with its neighbor and flags changes greater than 25. Switch programs to calculate four statistics or filter the readings.

These are **prepared WebAssembly examples** compiled with the public SDK. Your browser runs the actual files. No model runs on the page.

### Can I read the code?

Yes, for supported programs. The source view comes **after** compilation. Download [the ticket example](https://alphabetsoup16.github.io/VectorComplier/#tickets) and run this command.

```sh
manifold decompile --wasm mul-add.wasm --export run --lang python
```

```python
def run(a: int, b: int, c: int) -> int:
    return (a * b) + c
```

This reconstructed Python calculates the ticket total. More complex modules can produce pseudocode that needs editing. Decompilation cannot restore original names or comments.

## How well does the model work?

Our goal is for one model to turn an unfamiliar request into a reusable WebAssembly program with zero source-code tokens.

- On the [14B release benchmark](#what-the-tests-show), 542 of 730 executable tasks produced programs that passed the checks. The model declined the other 188 and all 268 safety requests. New requests can still produce incorrect programs.
- On [136 tasks with Qwen3-4B](#what-the-tests-show), median time to generate and test a program was **79 ms** with VectorCompiler and **699 ms** with Python generation.

### More browser examples

[Build an invoice calculator](https://alphabetsoup16.github.io/VectorComplier/#demo), [catch a boundary mistake](https://alphabetsoup16.github.io/VectorComplier/#verify) or [compare Python and Wasm on a million invoices](https://alphabetsoup16.github.io/VectorComplier/#scale). The calculator accepts a fixed English pattern.

| Try it | What to look for |
| --- | --- |
| [Cap a fee](https://alphabetsoup16.github.io/VectorComplier/#fee) | Double the amount and watch the fee stop at $10. |
| [Compare permissions](https://alphabetsoup16.github.io/VectorComplier/#flags) | See exactly which settings changed. |
| [Search text](https://alphabetsoup16.github.io/VectorComplier/#search) | Count the letter “a” in your own text. |
| [Add a list](https://alphabetsoup16.github.io/VectorComplier/#sum) | Change the daily sales and see the new total. |
| [Combine functions](https://alphabetsoup16.github.io/VectorComplier/#combine) | Subtract costs, then multiply by the number of months. |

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

### Direct Arena v3 · Calibrated 3-Head Consensus (`Qwen3-14B`, `v6.16.0`)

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
- **Order and metadata.** Changing the order and evaluation metadata preserved results across all six suites in both `prompt_only` and `interface_given` modes. Prior `v6.15.0` weights (`536/730` PO, `529/730` IG) remain archived at `fdf76479`.
- **Scope.** The three heads must agree and meet confidence checks. Passing the release checks does not guarantee correctness on other inputs. See the [Python SDK guide](sdk/python/README.md) and [pinned Hugging Face weights](https://huggingface.co/swolf616/vectorcompiler/tree/92dd08c6d03f3f64061d2ea5e503ab4f179dce1b).

### Earlier Paired Baseline (`Qwen3-4B`, `136` tasks)

On 136 small tasks, the Qwen3-4B execution model produced 136 programs that passed structural checks. **83 passed every supplied test.** [Try finding a wrong answer yourself.](https://alphabetsoup16.github.io/VectorComplier/#verify)

[![Tasks solved and median time to generate and test a program. Execution model 83 in 79 ms, Python 72 in 699 ms, constrained Wasm text 34 in 1079 ms.](docs/assets/decoder-comparison.svg)](https://alphabetsoup16.github.io/VectorComplier/#results)

Each method got one attempt and knew the input and output types. The [paired evaluation](benchmarks/results/m3_sealed_and_paired_qwen3_4b_results.json) measured six methods on one GPU. The chart shows three. [Timing](mlx/eval_m3_sealed_and_paired_cloud.py#L1518-L1599) excludes warmup and chat. The execution model averaged 18.37 internal instruction tokens.

Results depend on the task. Python with supplied arguments did better on a separate 60-task test. The earlier `v10` [12-task pilot](docs/ROADMAP.md#generalization) solved only 2 of 12 tasks with 14B search — the baseline that motivated Direct Arena v3 above.

[All results](benchmarks/results) · [Evaluation protocol](docs/RESEARCH_PROTOCOL.md) · [Verification limits](docs/THREAT_MODEL.md) · [Dataset](https://huggingface.co/datasets/swolf616/executable-bench-296)

## What comes next

Direct Arena v3 now covers multi-mode `i32`/`u8`/`f32` folds, slices, result guards, and 4-field records with calibrated zero-wrong-emit gating. Longer multi-function programs and higher recall without relaxing the zero-wrong-emit boundary remain open [research questions](docs/ROADMAP.md).

## Build on VectorCompiler

- **Developers** can connect the [Python SDK](sdk/python/README.md) or use the [CLI and MCP server](docs/MANIFOLD_MCP.md).
- **Contributors** can start with the [development guide](docs/DEVELOPMENT.md), [contribution guidelines](CONTRIBUTING.md) and [design guide](docs/DESIGN.md).
- **Researchers** can browse the [references](docs/REFERENCES.md), [changelog](CHANGELOG.md) and [citation](CITATION.cff).

[Apache 2.0](LICENSE) · [Code of conduct](CODE_OF_CONDUCT.md) · [Notices](NOTICE)
