![VectorCompiler — Execution Models. Runnable WebAssembly. Zero source-code tokens.](docs/assets/execution-models.svg)

# Execution Models generate programs with zero source-code tokens

**VectorCompiler** lets a language model produce a runnable [WebAssembly](https://webassembly.org/) program without writing out the code in its text response. We call this kind of system an **Execution Model**.

How? A trained decoder reads the model’s internal state and picks instructions like multiply and add. The compiler turns those choices into a program you can save, test and run again **without calling the model**.

**What does zero mean?** On [40 programming tasks](benchmarks/results/controlled_text_baselines_v7_results.json), the text decoder used **53.85 output tokens per program** on average to spell out instructions. The direct decoder used **0** for that step. It still selects instructions internally, and any written answer still uses tokens.

**Research preview** · [Rust compiler](crates/vc-lower-wasm) · [Python SDK](sdk/python/README.md) · [Apache 2.0](LICENSE)

| I want to… | Start here |
| --- | --- |
| See an example without installing anything | [Explore prepared examples](https://huggingface.co/spaces/swolf616/vectorcompiler-demo) |
| Run a program on my machine | [Try the local demo](#try-the-compiler) |
| See how an Execution Model works | [Follow a request](#from-a-request-to-an-answer) |
| Check the evidence | [Read the results](#what-the-tests-show) · [Evaluation protocol](docs/RESEARCH_PROTOCOL.md) |
| Connect an app or coding agent | [Python](sdk/python/README.md) · [Command line and MCP](docs/MANIFOLD_MCP.md) · [Local serving](docs/LOCAL_LLM_RUNTIME.md) |

## Try the compiler

Eight tickets at six dollars each plus a two-dollar fee cost **$50**. The useful part is the rule you can keep for tomorrow’s orders, `quantity × price + fee`.

Our local compiler demo produced a **46-byte program** for that rule. Start with the inputs from a [research prompt](benchmarks/research_v1/pilot_120/prompts.jsonl#L7), then run the ticket order on the same file.

![The same mul-add.wasm file computes 317 × 241 + 19 = 76416 and 8 × 6 + 2 = 50.](docs/assets/execution-trace.svg)

You'll need Git, Rust via rustup ([pinned toolchain](rust-toolchain.toml)), Python 3.10+, Z3 and the Wasmtime CLI. On macOS with Homebrew, `brew install z3 wasmtime` supplies the last two. This **compiler demo** uses examples instead of model weights. The [model experiment](#from-a-request-to-an-answer) starts from a prompt.

```sh
git clone https://github.com/Alphabetsoup16/VectorComplier.git
cd VectorComplier
cargo build --release --locked --bin manifold --bin vectorc
python3 scripts/demo_wasmtime.py --fast --out mul-add.wasm
```

Look for `0 code tokens emitted` and the output `76416`. Now run the ticket order and two [pilot test cases](benchmarks/research_v1/pilot_120/targets.jsonl#L7) with the same file.

```sh
wasmtime --invoke run mul-add.wasm 8 6 2
# 50
wasmtime --invoke run mul-add.wasm 7 6 5
# 47
wasmtime --invoke run mul-add.wasm -4 9 11
# -25
```

**Check the mode in the Z3 line.** The [demo script](scripts/demo_wasmtime.py) tries to infer the program from five input/output examples. `mode=synthesized` means it found a candidate. If synthesis fails, `mode=ref_ir` means it used the built-in reference. In both cases Z3 checks equivalence to that reference under 32-bit integer arithmetic.

## From a request to an answer

The [Execution Model pilot](benchmarks/research_v1/single_stack_runner.py) adds trained components to Qwen3 while keeping its original weights fixed. Its prompts are deliberately precise. One asks `Compute i32 317 * 241 + 19.` Here `i32` means a 32-bit integer. The ticket order is an illustration of that arithmetic.

1. **Decide whether to calculate.** A routing model looks at the language model’s internal state. Ordinary conversation can skip execution.
2. **Build a program.** The system infers the inputs and their types. A decoder selects [typed instructions](docs/PROGRAM_IR.md) one at a time. For example, it can only add integers when two compatible values are available.
3. **Run and report.** Wasmtime runs the program with a work limit. An adapter passes the formatted result back to the model so it can finish the answer.

The same approach is being tested on bit operations, loops and arrays. The hard part is choosing a rule that still works when the inputs change.

[Architecture](docs/ARCHITECTURE.md) · [Model components](docs/EXECUTABLE_HEAD_SPEC.md) · [Training and search](docs/MLX_AND_LATENT_SEARCH.md) · [Checkpoints](https://huggingface.co/swolf616/vectorcompiler)

## What the tests show

### How much time does skipping source code save?

In the [40-task comparison](benchmarks/results/controlled_text_baselines_v7_results.json) with Qwen2.5-Coder-1.5B, the direct decoder produced valid WebAssembly on **40 of 40** first attempts and solved **32** tasks. Grammar-constrained Wasm text also produced 40 valid programs and solved **30**.

![On 40 tasks, direct generation averaged zero code tokens and took 22.79 ms at the median, versus 53.85 tokens and 146.21 ms for constrained text. Direct solved 32 versus 30. Across four suites, direct solved 59 versus 76.](docs/assets/decoder-comparison.svg)

The median time for the text method was **6.4 times** that of the warm direct decoder on those 40 tasks. The timing and token counts cover that suite only. Across all four suites, including the original 40 tasks, text led **76/96 to 59/96**. The next challenge is keeping the speed advantage as accuracy improves.

### Does the program work on new inputs?

A program that always returns `76416` gets the first answer right and every other example above wrong. That’s why we test the generated program on additional inputs.

| Qwen3-14B experiment | Matched the answer | Passed stricter checks |
| --- | ---: | ---: |
| [Local pilot, 100 compute requests](benchmarks/results/m1_pilot_120_qwen3_14b_d20_ir160_results.json) | 81 / 100 | 77 / 100 |
| [Two larger groups, 500 compute requests each](benchmarks/results/flagship_qwen3_14b_v39_depth20_ir160_rloo_results.json) | 576 / 1,000 | 482 / 1,000 |

- **Local pilot.** The scorer accepts the expected answer inside a sentence. The [strict score](benchmarks/research_v1/scorer_worker.py) requires the right route, valid live execution, an answer match and all available hidden checks without fallback. All 20 additional conversation controls bypassed execution. Median compute request time was **477 ms** on Apple Silicon with 4-bit weights.
- **Larger evaluation.** This [separate test](mlx/train_v39_rloo_cloud.py) scores the formatted output of the generated program directly. It skips the language model’s final response, so the rows measure different things.

**What does verification guarantee?** Validation checks the program’s structure. Tests check specific inputs. Z3 can prove a stated property, such as equivalence to a reference function. Choosing the right reference for a request remains a separate problem. [Verification assumptions](docs/THREAT_MODEL.md) · [Sandbox and security](docs/SECURITY.md)

[Benchmark records](benchmarks/results) · [ExecutableBench-296](https://huggingface.co/datasets/swolf616/executable-bench-296)

## What comes next

Of the 576 programs that gave the right first answer in the larger evaluation, **94 failed on new inputs**. One goal is to close that gap. Another is to measure how long it takes to get a correct program when we count retries and verification.

![Research goals include answering without fallback, handling unseen inputs, measuring speed at equal accuracy and isolating which components help as models grow.](docs/assets/research-questions.svg)

Follow the [research roadmap](https://github.com/Alphabetsoup16/VectorComplier/issues/9) for the proposed experiments and criteria for success.

## Build on VectorCompiler

The [Python package](https://pypi.org/project/vectorcompiler/) connects to the separate `manifold` executable. For local model experiments, follow the [runtime guide](docs/LOCAL_LLM_RUNTIME.md) for weights and hardware requirements.

See the [development guide](docs/DEVELOPMENT.md) for setup and checks, [contributing guide](CONTRIBUTING.md) for pull requests and [roadmap](docs/ROADMAP.md) for open work.

[Research references](docs/REFERENCES.md) · [Changelog](CHANGELOG.md) · [Cite this repository](CITATION.cff) · [Code of conduct](CODE_OF_CONDUCT.md) · [Notices](NOTICE)
