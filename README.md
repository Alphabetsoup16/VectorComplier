# VectorCompiler · Execution Models for WebAssembly

[![VectorCompiler. Runnable WebAssembly with zero source-code tokens. Try the interactive demo.](docs/assets/execution-models.svg)](https://alphabetsoup16.github.io/VectorComplier/)

**A language model can give you a program you can keep.** VectorCompiler turns the model’s internal decisions into a small WebAssembly (Wasm) file. Change the inputs and run that file again, even on a machine without the model.

**[Try it in your browser →](https://alphabetsoup16.github.io/VectorComplier/#demo)** · [Build locally](#try-the-compiler) · [Benchmarks](#what-the-tests-show) · [Python SDK](sdk/python/README.md) · [Models](https://huggingface.co/swolf616/vectorcompiler)

## One program, two orders

You sell eight tickets at $6 each and add a $2 booking fee. The answer is **$50**. Tomorrow someone buys twelve tickets. Do you need to ask the model again?

[![One 46-byte Wasm file computes 8 × 6 + 2 = 50 and 12 × 6 + 2 = 74. Run it in the browser.](docs/assets/reuse.svg)](https://alphabetsoup16.github.io/VectorComplier/#tickets)

The reusable part is the rule, **quantity × price + fee**. The [interactive demo](https://alphabetsoup16.github.io/VectorComplier/#tickets) runs a prepared program on your device. Change the numbers, download the file and run it offline. No model weights or API key required.

| Try a different rule | What to change | What to watch |
| --- | --- | --- |
| [Cap a transaction fee](https://alphabetsoup16.github.io/VectorComplier/#fee) | Double the amount from $2,500 to $5,000 | At 0.35%, the fee goes from $8.75 to the $10 cap. |
| [Compare settings](https://alphabetsoup16.github.io/VectorComplier/#flags) | Change one permission switch | The program identifies exactly which bits changed using XOR. |

## From a request to an answer

We call this an **Execution Model**. A trained component reads a frozen language model’s internal state and chooses [typed instructions](docs/PROGRAM_IR.md) directly. The Rust compiler builds a Wasm module, and [Wasmtime](https://wasmtime.dev/) runs it with a work limit.

For example, the [pilot](benchmarks/research_v1/pilot_120/prompts.jsonl#L7) asks `Compute i32 317 * 241 + 19.` The useful program takes three integers, multiplies the first two and adds the third. The ticket example illustrates that same operation. Understanding arbitrary business requests is still a research problem.

**What does zero mean?** The model emits **zero source-code tokens** to build the program. Reading the prompt, selecting instructions and running the program still cost compute. A written reply still uses text tokens.

[Architecture](docs/ARCHITECTURE.md) · [Model components](docs/EXECUTABLE_HEAD_SPEC.md) · [Inference](docs/MLX_AND_LATENT_SEARCH.md) · [Local model setup](docs/LOCAL_LLM_RUNTIME.md)

## Try the compiler

With Git, Rust via rustup, Python 3.10+, Z3 and the Wasmtime CLI installed, run the following commands. On macOS, `brew install z3 wasmtime` supplies the last two.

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

For a loop over text, fee calculations and cached permission checks, run [the SDK examples](examples/real_world_workflows.py) from the same directory.

```sh
MANIFOLD_BIN="$PWD/target/release/manifold" python3 examples/real_world_workflows.py
```

## What the tests show

### How fast can the model build and test a program?

On **136 tasks** with known input and output types, the Qwen3-4B Execution Model solved **83** on its first attempt. Generating and testing constrained Wasm text took **13.68× as long** at the median. Plain Python was a stronger accuracy baseline at **72** solved.

![Qwen3-4B on 136 tasks. Execution Model, constrained Wasm text and Python solved 83, 34 and 72. Median generation and test times were 79, 1079 and 699 milliseconds.](docs/assets/decoder-comparison.svg)

All 136 Execution Model programs passed structural validation. Only 83 passed every supplied test. **A program can run and still be wrong.**

<details>
<summary>Measurement details and limitations</summary>

The [paired evaluation](benchmarks/results/m3_sealed_and_paired_qwen3_4b_results.json) compares six methods on one GPU. The figure shows three. The [timer](mlx/eval_m3_sealed_and_paired_cloud.py#L1518-L1599) covers generation and test execution after five warmups. It excludes conversation. The ratio of medians uses the average of the two middle values, while the chart displays the lower middle time. The 95% interval for the ratio was 10.17–20.20×. The Execution Model averaged 18.37 internal instruction tokens.

This comparison does not establish a clear accuracy advantage over Python. In two separate 60-task evaluations, Python supplied with arguments and a tool caller given a schema both did better. The [earlier 1.5B study](benchmarks/results/controlled_text_baselines_v7_results.json) also favored constrained text.

</details>

### Does the program work on new inputs?

A program that always returns 50 passes the first ticket example. The next order exposes the mistake. In a [separate 1,000-task Qwen3-14B evaluation](benchmarks/results/flagship_qwen3_14b_v40_depth20_ir160_rloo_results.json), 583 programs got the first answer right. Only 483 passed every available check.

The **v10** results show how performance changes with the task. Each cell counts programs that passed in one attempt.

| Model | ExecutableBench-296 | RealWorldBench v2 |
| --- | ---: | ---: |
| [Qwen3-4B](benchmarks/results/v10_4b_v5_sft_results.json) | 208 / 296 | 13 / 40 |
| [Qwen3-14B](benchmarks/results/v10_14b_v5_sft_results.json) | 202 / 296 | 14 / 40 |

Tests cover specific inputs. A proof checks a stated property. Neither establishes that the specification captured the user’s intent. [Verification assumptions](docs/THREAT_MODEL.md) · [Security](docs/SECURITY.md) · [Evaluation protocol](docs/RESEARCH_PROTOCOL.md)

### How well did it work on Apple Silicon?

In a [separate Qwen3-14B pilot](benchmarks/results/m1_pilot_120_qwen3_14b_d20_ir160_results.json), 96 of 100 compute requests returned the right answer and 94 passed the stricter checks. Median compute request time was 457 ms. All 20 ordinary chat prompts skipped execution.

[All benchmark records](benchmarks/results) · [Dataset](https://huggingface.co/datasets/swolf616/executable-bench-296) · [Prepared examples on Hugging Face](https://huggingface.co/spaces/swolf616/vectorcompiler-demo)

## What comes next

The hardest cases involve longer programs and unfamiliar tasks. On a [12-task pilot](docs/ROADMAP.md#generalization), even trying eight candidates solved only two tasks with the 14B model. See the [roadmap](docs/ROADMAP.md) for ways to test the limits.

## Build on VectorCompiler

- **Developers** can connect the [Python SDK](sdk/python/README.md) or use the [CLI and MCP server](docs/MANIFOLD_MCP.md).
- **Contributors** can start with the [development guide](docs/DEVELOPMENT.md) and [contribution guidelines](CONTRIBUTING.md).
- **Researchers** can browse the [references](docs/REFERENCES.md), [changelog](CHANGELOG.md) and [citation](CITATION.cff).

[Apache 2.0](LICENSE) · [Code of conduct](CODE_OF_CONDUCT.md) · [Notices](NOTICE)
