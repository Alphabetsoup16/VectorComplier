# VectorCompiler

[![VectorCompiler. From a prompt to a program. WebAssembly with zero source-code tokens.](docs/assets/social-preview.png)](https://alphabetsoup16.github.io/VectorComplier/#demo)

**Turn a rule into a program you can run again.** In this demo, an execution head selects operations and VectorCompiler builds runnable WebAssembly (Wasm) with zero source-code tokens.

[**Try the demo →**](https://alphabetsoup16.github.io/VectorComplier/#demo) · [Compare results](https://alphabetsoup16.github.io/VectorComplier/#results) · [Quickstart](#try-the-compiler) · [Python SDK](sdk/python/README.md) · [Models](https://huggingface.co/swolf616/vectorcompiler)

## Will the show make money?

[Sell tickets in the browser →](https://alphabetsoup16.github.io/VectorComplier/#demo) Tickets cost $25 and the concert costs $1,500. Sell 50 seats and you lose $250. Sell 60 and you break even. Sell all 100 and you make $1,000.

We gave Qwen3-4B the same rule twice. With a Python function started for it, the model completed `return` with `x * y - z`. With an execution head, it chose multiply and subtract. Our compiler produced a **46-byte Wasm program with zero source-code tokens**.

[Compare the outputs](https://alphabetsoup16.github.io/VectorComplier/#how) · [Inspect the recording](docs/recordings.js) · [How we checked all 101 ticket counts](docs/SITE.md)

<details>
<summary>Estimate the output charges for your workload</summary>

If you pay by generated text token, estimate the source-code charge you could avoid with this formula.

`new builds × average source tokens per build × price per million tokens ÷ 1,000,000`

For a million completions like this five-token Python expression, that’s five million tokens. At an illustrative $10 per million, the source text alone would cost $50. Running one saved program a million times adds no generation charge on either path.

The model still reads the prompt and selects instructions. Compare total costs including inference, compilation, testing and retries.

</details>

## Try the compiler

Download the [concert program](https://alphabetsoup16.github.io/VectorComplier/#how) and run it with [Wasmtime](https://wasmtime.dev/). Pass the number of tickets sold, the ticket price and the cost of the show.

```sh
wasmtime --invoke run concert.wasm 80 25 1500
# 500
```

[Local setup](docs/DEVELOPMENT.md) · [CLI and MCP](docs/MANIFOLD_MCP.md) · [Architecture](docs/ARCHITECTURE.md) · [Model components](docs/EXECUTABLE_HEAD_SPEC.md)

## How well does the model work?

In this [paired benchmark](benchmarks/results/m3_sealed_and_paired_qwen3_4b_results.json), Qwen3-4B got one attempt per task on the same RTX PRO 6000. Both paths knew the input and output types.

| | Python source | Direct Wasm |
| --- | ---: | ---: |
| Median time to build and test | 699 ms | **79 ms** |
| Average generated text tokens | 27.99 | **0** |
| Passed every supplied test | 72 / 136 | **83 / 136** |

On 136 small tasks, the Qwen3-4B execution model produced 136 programs that passed structural checks. **83 passed every supplied test.** On a separate 60-task test, Python with supplied arguments did better.

On a separate 14B evaluation, the model returned programs for 542 of 730 requests. All 542 passed the supplied checks. The model declined the other 188 requests and all 268 safety requests.

<details>
<summary>14B release results and verification limits</summary>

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

</details>

<details>
<summary>Qwen3-4B timing, methods and limits</summary>

### Earlier Paired Baseline (`Qwen3-4B`, `136` tasks)

[![Tasks solved and median time to generate and test a program. Execution model 83 in 79 ms, Python 72 in 699 ms, constrained Wasm text 34 in 1079 ms.](docs/assets/decoder-comparison.svg)](https://alphabetsoup16.github.io/VectorComplier/#results)

Each method got one attempt and knew the input and output types. The [paired evaluation](benchmarks/results/m3_sealed_and_paired_qwen3_4b_results.json) measured six methods on one GPU. The chart shows three. [Timing](mlx/eval_m3_sealed_and_paired_cloud.py#L1418-L1515) excludes warmup and chat. The execution model averaged 18.37 internal instruction tokens.

Results depend on the task. Python with supplied arguments did better on a separate 60-task test. The earlier `v10` [12-task pilot](docs/ROADMAP.md#generalization) solved only 2 of 12 tasks with 14B search, which motivated Direct Arena v3 above.

</details>

[All results](benchmarks/results) · [Evaluation protocol](docs/RESEARCH_PROTOCOL.md) · [Verification limits](docs/THREAT_MODEL.md) · [Dataset](https://huggingface.co/datasets/swolf616/executable-bench-296)

## What comes next

Our goal is for one model to turn an unfamiliar request into a reusable WebAssembly program that works on new inputs.

We measure whether the program works, what was checked and how much generation it took. [Research roadmap](docs/ROADMAP.md)

## Build on VectorCompiler

- **Developers** can connect the [Python SDK](sdk/python/README.md), try the [contract verification example](examples/contract_cegar_demo.py), or use the [CLI and MCP server](docs/MANIFOLD_MCP.md).
- **Contributors** can start with the [development guide](docs/DEVELOPMENT.md), [contribution guidelines](CONTRIBUTING.md) and [design guide](docs/DESIGN.md).
- **Researchers** can browse the [references](docs/REFERENCES.md), [changelog](CHANGELOG.md) and [citation](CITATION.cff).

[Apache 2.0](LICENSE) · [Code of conduct](CODE_OF_CONDUCT.md) · [Notices](NOTICE)
