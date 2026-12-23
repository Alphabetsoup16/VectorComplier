![VectorCompiler — Execution Models. Runnable WebAssembly. Zero source-code tokens.](docs/assets/execution-models.svg)

# Execution Models generate programs with zero source-code tokens

**VectorCompiler** lets a language model produce a runnable [WebAssembly](https://webassembly.org/) program without writing out the code in its text response. We call this kind of system an **Execution Model**.

How? A trained decoder reads the model’s internal state and picks instructions like multiply and add. The compiler turns those choices into a program you can save, test and run again **without calling the model**.

On [136 programming tasks](#what-the-tests-show), the Execution Model produced **136 valid programs** and solved **83** on the first try. The same base model trained to write WebAssembly instructions as text solved **34**. The text method took **13.68× as long** to generate and test a program at the median.

**What does zero mean?** The Execution Model emitted **0 text tokens** to write each program. It still selected instructions internally, averaging 18.37 internal tokens per program. A written reply still uses text tokens.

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

[Architecture](docs/ARCHITECTURE.md) · [Model components](docs/EXECUTABLE_HEAD_SPEC.md) · [Inference and evaluation](docs/MLX_AND_LATENT_SEARCH.md) · [Checkpoints](https://huggingface.co/swolf616/vectorcompiler)

## What the tests show

### How fast can the model build and test a program?

We gave each method the same 136 tasks, including the input and output types, and one attempt per task. All three used Qwen3-4B on the same GPU. **Valid** means the program passed a structural check. **Solved** means it also passed every supplied test.

![Execution Model, constrained Wasm text and base Python averaged 0, 91.3 and 27.99 text tokens. Their median times were 79.13, 1,079.25 and 698.79 ms. They produced 136, 98 and 134 valid programs and solved 83, 34 and 72 tasks respectively.](docs/assets/decoder-comparison.svg)

The Execution Model took **79 ms** at the median. The text model, which followed rules for writing valid instructions, took **1.08 seconds**. Asking the original model to write Python gave a stronger comparison. It solved **72 tasks**, close enough that this test cannot establish a clear accuracy advantage over Python.

<details>
<summary>How we measured speed and accuracy</summary>

The [paired evaluation](benchmarks/results/m3_sealed_and_paired_qwen3_4b_results.json) covers six methods. The chart shows three. The [timer](mlx/eval_m3_sealed_and_paired_cloud.py#L1518-L1599) includes generation and test execution after five warmups. It excludes a conversational reply. The ratio of medians for grammar-constrained Wasm text versus the native RLOO head was **13.68×** (95% confidence interval **10.17–20.20×**). The chart uses the lower of the two middle times for p50. The ratio uses their average, so dividing the displayed times gives a slightly different result.

On a separate 60-task subset in each of two evaluations, Python given concrete arguments and a tool caller given a schema both outscored the 4B Execution Model. The [earlier 1.5B study](benchmarks/results/controlled_text_baselines_v7_results.json) also favored constrained text across four suites, 76/96 versus 59/96.

</details>

### Does the program work on new inputs?

A program that always returns `50` gets the ticket order right once. Change the number of tickets and it fails. To catch that mistake, we tested a larger model, **Qwen3-14B**, on [two groups of 500 unseen tasks](benchmarks/results/flagship_qwen3_14b_v40_depth20_ir160_rloo_results.json). We scored the program’s output directly.

![Of 1,000 tasks, 483 passed all available checks, 100 matched the first answer but failed on new inputs, and 417 missed the first answer.](docs/assets/unseen-tasks.svg)

**583 programs matched the first answer.** Of those, **483** also passed every available hidden check. The [evaluation record](benchmarks/results/flagship_qwen3_14b_v40_depth20_ir160_rloo_results.json) reports **zero WebAssembly traps** on the 1,000 initial runs. Using the same 50%-depth recipe, [Qwen3-4B](benchmarks/results/flagship_qwen3_4b_v43_depth18_ir160_rloo_results.json) matched **550** (**477** strict, **`200/225`** on ExecutableBench-296) and [Qwen3-8B](benchmarks/results/flagship_qwen3_8b_v40_depth18_ir160_rloo_results.json) matched **546** (**457** strict), each with zero traps. A program can run successfully and still give the wrong answer.

### How well did it work on Apple Silicon?

In a [separate Apple Silicon pilot](benchmarks/results/m1_pilot_120_qwen3_14b_d20_ir160_results.json), the 4-bit Qwen3-14B single-pass stack answered **96 of 100** compute requests correctly. **94** passed the [stricter checks](benchmarks/research_v1/scorer_worker.py), including live execution without fallback and zero traps. Median compute request time was **457 ms** (**238 ms** with direct output serialization, identical accuracy). All 20 ordinary conversation prompts skipped execution with `0.0` logit difference.

| Acceleration / Runtime Layer | Verified Measurement | Source |
| --- | --- | --- |
| **DFlash 4-layer parallel block drafter** (`B=8`, `10.9M` params) | **`40/40` exact parity** · `80.57 ms` vs `184.18 ms` greedy (**`2.286×`**) & `110.90 ms` AR spec (`1.661×`), `1.98` mean rounds | [`dflash_h20_ir160_results.json`](benchmarks/results/dflash_h20_ir160_results.json) |
| **In-process PyO3 bridge (`vc-py`)** | `mask_step` **`42.55×`** (`0.0022 ms`) · `compile_wasm` **`928.37×`** (`0.0038 ms`) · Wasm exec `2.54–2.89×` | [`vc_py_native_accel_results.json`](benchmarks/results/vc_py_native_accel_results.json) |
| **Parameterized `WasmRatchetCache`** | **`40/40` warm hits** · `0` neural decodes · `100%` Wasmtime re-exec · **`0.358 ms` p50** (`0.537 ms` p95) | [`wave5_phase3_runtime_mlx_results.json`](benchmarks/results/wave5_phase3_runtime_mlx_results.json) |
| **Calibrated 4-tier engine** (`pilot_120`, leak-free observable margins) | `86` correct / `5` wrong / `9` abstained (**`94.51%` cond. acc.**) · **`11` live `z_obs` rescues** · `20/20` warm cache hits | [`calibrated_closed_loop_v41_results.json`](benchmarks/results/calibrated_closed_loop_v41_results.json) |
| **`RealWorldBench_v1`** (`40` production-domain tasks, [`examples/real_world_workflows.py`](examples/real_world_workflows.py)) | Promoted `14B`: **`8/40`** (`20.0%`, `40/40` valid) · Calibrated `14B`: **`8` correct** (`+2` `z_obs` rescues), `29` abstained (**`72.73%` cond. acc.**) · Promoted `4B`: **`7/40`** MLX 4-bit (**`9/40`** bf16) | [`real_world_bench_v1_results.json`](benchmarks/results/real_world_bench_v1_results.json) |
| **Macro-IR v5 (`172`-tok) public models** (`swolf616/vectorcompiler`) | `14B v9.4` (`126.04 MiB`, promoted): **`204/296`** (`68.92%`), `val_1206` **`1,091/1,206`**, **`RW_v2` `15/40` (`37.5%`)** · `4B v9.2` (`64.78 MiB`): **`208/296`**, `val_1206` **`1,121/1,206`**, `RW_v2` `8/40` (`AlgoBench` `94→107/160` `bo8`, `p=0.000244`; 2-seed `4B v9.4` replicated `10/40` `RW_v2`, `s101` **`212/296`**) | [`v94_14b`](benchmarks/results/v94_14b_v5_sft_results.json) · [`v92_4b`](benchmarks/results/v92_4b_v5_sft_results.json) · [`v94_4b_s101`](benchmarks/results/v94_4b_v5_sft_s101_results.json) · [`conf2`](benchmarks/results/confirmation_v2_frozen_results.json) |
| **P1b 20-project reuse over time** (`240` live Wasmtime calls) | `incremental_edits` avoided **`460` (`54.8%`)** node syntheses (`24` vs `84` evictions) · bounded `helper_reuse` **`590` (`70.2%`)** · **`0` wrong reuse** | [`p1b_reuse_over_time_benchmark.json`](benchmarks/results/p1b_reuse_over_time_benchmark.json) |
| **[Execution trace pilot](docs/ROADMAP.md#what-works-today) & `confirmation_v2` baseline** | Dev12 live-trace pilot: **`12/12` fidelity**, `4/12` ranking changed, `0/12` solved, `0/2` P1.1 (`0` wrong accepts) · One-shot `confirmation_v2` (`12` unfamiliar tasks, `0/0` overlap): `0–2/12` (`4B s101` `1G/2bo8`, `14B v9.4` `0G/0bo8`, `0` wrong accepts) | [`p1_pilot`](benchmarks/results/p1_frozen_4b_v92_capped_pilot_results.json) · [`p2_gate`](benchmarks/results/p2_decision_gate_report.json) |

**What does verification guarantee?** Validation checks the program’s structure. Tests check specific inputs. Z3 can prove a stated property, such as equivalence to a reference function. Choosing the right reference for a request remains a separate problem. [Verification assumptions](docs/THREAT_MODEL.md) · [Sandbox and security](docs/SECURITY.md)

[Benchmark records](benchmarks/results) · [ExecutableBench-296](https://huggingface.co/datasets/swolf616/executable-bench-296)

## What comes next

Longer programs are the next challenge. On [ExecutableBench-296](benchmarks/results/flagship_qwen3_14b_v40_depth20_ir160_rloo_results.json), Qwen3-14B solved **196 of 296** tasks in one try. Checking up to eight candidates against the tests raised that to **218**. On the 23 tasks whose reference programs exceeded 48 internal tokens, Qwen3-14B solved **1 of 23** in one try and **2 of 23** with search. Qwen3-8B solved **4 of 23** with search.

![Research goals include answering without fallback, handling unseen inputs, measuring speed at equal accuracy and isolating which components help as models grow.](docs/assets/research-questions.svg)

See the [public roadmap](docs/ROADMAP.md) for results on unfamiliar tasks, limitations and ways to help.

## Build on VectorCompiler

The [Python package](https://pypi.org/project/vectorcompiler/) connects to the separate `manifold` executable. For local model experiments, follow the [runtime guide](docs/LOCAL_LLM_RUNTIME.md) for weights and hardware requirements.

See the [development guide](docs/DEVELOPMENT.md) for setup and checks, [contributing guide](CONTRIBUTING.md) for pull requests and [roadmap](docs/ROADMAP.md) for open work.

[Research references](docs/REFERENCES.md) · [Changelog](CHANGELOG.md) · [Cite this repository](CITATION.cff) · [Code of conduct](CODE_OF_CONDUCT.md) · [Notices](NOTICE)
