# VectorCompiler · Execution Models for WebAssembly

[![VectorCompiler. AI that builds programs without writing source code.](docs/assets/execution-models.svg)](https://alphabetsoup16.github.io/VectorComplier/)

A language model chooses the steps. VectorCompiler turns them into a small program you can download and run again without the model.

**[Try the playground →](https://alphabetsoup16.github.io/VectorComplier/#demo)** · [Run locally](#try-the-compiler) · [Results](#what-the-tests-show) · [Python SDK](sdk/python/README.md) · [Models](https://huggingface.co/swolf616/vectorcompiler)

## Build once. Run offline.

[Build an invoice calculator](https://alphabetsoup16.github.io/VectorComplier/#demo) by editing one English sentence. Change the discount to build a new file. Change a price to reuse the same file. [Catch a boundary mistake](https://alphabetsoup16.github.io/VectorComplier/#verify) or [run a million invoices](https://alphabetsoup16.github.io/VectorComplier/#scale) on your device.

This browser demo uses a fixed sentence pattern. No AI runs here. Ordinary compiled code also runs offline. Our research asks whether a model can skip writing source code in the first place.

## One program, two orders

Eight tickets at $6 each, plus a single $2 booking fee, cost **$50**. Change the count to twelve and the same 46-byte program returns **$74**.

[![The same 46-byte Wasm file calculates $50 for eight tickets and $74 for twelve.](docs/assets/reuse.svg)](https://alphabetsoup16.github.io/VectorComplier/#tickets)

[Change the order](https://alphabetsoup16.github.io/VectorComplier/#tickets), inspect the instructions or download the file. Your browser runs **prepared WebAssembly examples**. No AI runs in the playground.

| Try it | What to look for |
| --- | --- |
| [Cap a fee](https://alphabetsoup16.github.io/VectorComplier/#fee) | Double the amount and watch the fee stop at $10. |
| [Compare permissions](https://alphabetsoup16.github.io/VectorComplier/#flags) | See exactly which settings changed. |
| [Search text](https://alphabetsoup16.github.io/VectorComplier/#search) | Count the letter “a” in your own text. |
| [Add a list](https://alphabetsoup16.github.io/VectorComplier/#sum) | Change the daily sales and see the new total. |
| [Combine functions](https://alphabetsoup16.github.io/VectorComplier/#combine) | Subtract costs, then multiply by the number of months. |

## From a request to an answer

Most coding assistants write source code in small pieces called tokens. An **execution model** chooses operations directly.

1. A language model reads a request like [“Compute i32 317 * 241 + 19.”](benchmarks/research_v1/pilot_120/prompts.jsonl#L7)
2. A trained component reads the model’s internal state and selects [instructions](docs/PROGRAM_IR.md) such as multiply and add.
3. VectorCompiler’s Rust code builds a WebAssembly (Wasm) file. [Wasmtime](https://wasmtime.dev/) runs it with a work limit.

**Zero source-code tokens** means the model skips writing source text. Processing the request, choosing instructions and running the program still take work.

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

On 136 small tasks, the Qwen3-4B execution model produced 136 programs that passed structural checks. **83 passed every supplied test.** [Try finding a wrong answer yourself.](https://alphabetsoup16.github.io/VectorComplier/#verify)

[![Tasks solved and median time to generate and test a program. Execution model 83 in 79 ms, Python 72 in 699 ms, constrained Wasm text 34 in 1079 ms.](docs/assets/decoder-comparison.svg)](https://alphabetsoup16.github.io/VectorComplier/#results)

Each method got one attempt and knew the input and output types. The [paired evaluation](benchmarks/results/m3_sealed_and_paired_qwen3_4b_results.json) measured six methods on one GPU. The chart shows three. [Timing](mlx/eval_m3_sealed_and_paired_cloud.py#L1518-L1599) excludes warmup and chat. The execution model averaged 18.37 internal instruction tokens.

Results depend on the task. Python with supplied arguments did better on a separate 60-task test. On a [12-task pilot](docs/ROADMAP.md#generalization), even trying eight candidates solved only two tasks with the 14B model.

[All results](benchmarks/results) · [Evaluation protocol](docs/RESEARCH_PROTOCOL.md) · [Verification limits](docs/THREAT_MODEL.md) · [Dataset](https://huggingface.co/datasets/swolf616/executable-bench-296)

## What comes next

Today’s models handle small calculations and some loops. Longer programs and unfamiliar tasks remain open [research questions](docs/ROADMAP.md).

## Build on VectorCompiler

- **Developers** can connect the [Python SDK](sdk/python/README.md) or use the [CLI and MCP server](docs/MANIFOLD_MCP.md).
- **Contributors** can start with the [development guide](docs/DEVELOPMENT.md), [contribution guidelines](CONTRIBUTING.md) and [design guide](docs/DESIGN.md).
- **Researchers** can browse the [references](docs/REFERENCES.md), [changelog](CHANGELOG.md) and [citation](CITATION.cff).

[Apache 2.0](LICENSE) · [Code of conduct](CODE_OF_CONDUCT.md) · [Notices](NOTICE)
