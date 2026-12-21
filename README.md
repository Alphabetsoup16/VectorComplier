![VectorCompiler — From language models to runnable programs.](docs/assets/hero-banner.svg)

# Can a language model build a program without writing source code?

Ask a model to multiply two numbers and add a third. What if you could keep the calculation, change the numbers and run it again without asking the model?

**VectorCompiler** turns a supported language model’s internal signals into a small [WebAssembly](https://webassembly.org/) program. A trained decoder selects instructions like multiply and add. The compiler checks them, and Wasmtime runs the program in a sandbox. You can save the program as a reusable `.wasm` file.

**Research preview** · [Rust compiler](crates/vc-lower-wasm) · [Python SDK](sdk/python/README.md) · [Apache 2.0](LICENSE)

| I want to… | Start here |
| --- | --- |
| See an example without installing anything | [Explore prepared examples](https://huggingface.co/spaces/swolf616/vectorcompiler-demo) |
| Run a program on my machine | [Try the local demo](#one-program-two-calculations) |
| Understand what the model learns | [Follow a request](#from-a-request-to-an-answer) |
| Check the evidence | [Read the results](#what-the-tests-show) · [Evaluation protocol](docs/RESEARCH_PROTOCOL.md) |
| Connect an app or coding agent | [Python](sdk/python/README.md) · [Command line and MCP](docs/MANIFOLD_MCP.md) · [Local serving](docs/LOCAL_LLM_RUNTIME.md) |

## One program, two calculations

Give the compiler a few examples of a rule, then run the program it produces. Here the rule is `a × b + c`.

![The same mul-add.wasm file computes 317 × 241 + 19 = 76416 and 8 × 6 + 2 = 50.](docs/assets/execution-trace.svg)

You'll need Git, Rust via rustup ([pinned toolchain](rust-toolchain.toml)), Python 3.10+, Z3 and the Wasmtime CLI. On macOS with Homebrew, `brew install z3 wasmtime` supplies the last two. This demo uses the SDK in the checkout and skips model weights.

```sh
git clone https://github.com/Alphabetsoup16/VectorComplier.git
cd VectorComplier
cargo build --release --locked --bin manifold --bin vectorc
python3 scripts/demo_wasmtime.py --fast --out mul-add.wasm
```

Look for `76416` on the output line. Now give the same file three different numbers.

```sh
wasmtime --invoke run mul-add.wasm 8 6 2
# 50
```

**Check the mode in the Z3 line.** The [demo script](scripts/demo_wasmtime.py) tries to infer the program from five input/output examples. `mode=synthesized` means it found a candidate. If synthesis fails, `mode=ref_ir` means it used the built-in reference. In both cases Z3 checks equivalence to that reference under 32-bit integer arithmetic.

## From a request to an answer

The [language model experiment](benchmarks/research_v1/single_stack_runner.py) starts with a prompt. It adds trained components to a model whose original weights stay fixed.

1. **Decide whether to calculate.** A routing model looks at the language model’s internal state. Ordinary conversation can skip execution.
2. **Build a program.** The system infers the inputs and their types. A decoder selects [typed instructions](docs/PROGRAM_IR.md) one at a time. For example, it can only add integers when two compatible values are available.
3. **Run and report.** Wasmtime runs the program with a work limit. An adapter passes the formatted result back to the model so it can finish the answer.

The decoder skips spelling out source code as text. It still makes a sequence of decisions, and a valid program can implement the wrong rule.

[Architecture](docs/ARCHITECTURE.md) · [Model components](docs/EXECUTABLE_HEAD_SPEC.md) · [Training and search](docs/MLX_AND_LATENT_SEARCH.md) · [Checkpoints](https://huggingface.co/swolf616/vectorcompiler)

## What the tests show

Getting one answer right and learning a reusable rule are different tests. A program that always returns `76416` would pass the first example above and fail the second.

| Qwen3-14B experiment | Matched the answer | Passed stricter checks |
| --- | ---: | ---: |
| [Local pilot, 100 compute requests](benchmarks/results/m1_pilot_120_qwen3_14b_d20_ir160_results.json) | 81 / 100 | 77 / 100 |
| [Two larger groups, 500 compute requests each](benchmarks/results/flagship_qwen3_14b_v39_depth20_ir160_rloo_results.json) | 576 / 1,000 | 482 / 1,000 |

- **Local pilot.** The scorer accepts the expected answer inside a sentence. The [strict score](benchmarks/research_v1/scorer_worker.py) requires the right route, valid live execution, an answer match and all available hidden checks without fallback. All 20 additional conversation controls bypassed execution. Median compute request time was **477 ms** on Apple Silicon with 4-bit weights.
- **Larger evaluation.** This [separate test](mlx/train_v39_rloo_cloud.py) scores the formatted output of the generated program directly. Of the 576 matches, 94 failed additional hidden cases. It skips the language model’s final response, so the rows measure different things.

**What does verification guarantee?** Validation checks the program’s structure. Tests check specific inputs. Z3 can prove a stated property, such as equivalence to a reference function. Choosing the right reference for a request remains a separate problem. [Verification assumptions](docs/THREAT_MODEL.md) · [Sandbox and security](docs/SECURITY.md)

[Benchmark records](benchmarks/results) · [ExecutableBench-296](https://huggingface.co/datasets/swolf616/executable-bench-296) · [Research roadmap](https://github.com/Alphabetsoup16/VectorComplier/issues/9)

## Build on VectorCompiler

The [Python package](https://pypi.org/project/vectorcompiler/) connects to the separate `manifold` executable. For local model experiments, follow the [runtime guide](docs/LOCAL_LLM_RUNTIME.md) for weights and hardware requirements.

See the [development guide](docs/DEVELOPMENT.md) for setup and checks, [contributing guide](CONTRIBUTING.md) for pull requests and [roadmap](docs/ROADMAP.md) for open work.

[Research references](docs/REFERENCES.md) · [Changelog](CHANGELOG.md) · [Cite this repository](CITATION.cff) · [Code of conduct](CODE_OF_CONDUCT.md) · [Notices](NOTICE)
