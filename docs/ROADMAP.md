# VectorCompiler roadmap

Can a language model solve an unfamiliar programming task without writing source code one token at a time? VectorCompiler turns model activations into executable instructions. **Zero code tokens** describes how the program is produced. The model still does work, and a program that runs can still give the wrong answer.

## What works today

| Question | Published observation | What it tells us |
| --- | --- | --- |
| Does trying more programs help? | On [AlgoBench-160](../benchmarks/results/p1a_4b_v92_algobench160_repair_results.json), Qwen3-4B v9.2 passed hidden tests on 94 of 160 tasks in one try and 107 of 160 with up to eight candidates. | Search helped on this suite. Three candidates accepted by the public checks still failed hidden tests. |
| Can we trust a trace? | In the [12-task pilot](../benchmarks/results/p1_frozen_4b_v92_capped_pilot_results.json), all 12 traces matched the reference execution. Rankings changed on four tasks and no additional tasks were solved. | A trace can show what happened without telling us how to fix it. |
| Can we reuse verified work? | The [240-request simulation](../benchmarks/results/p1b_reuse_over_time_benchmark.json) avoided synthesizing 70.24% of program nodes. | This counts work skipped in a simulation. A real application still needs a timing comparison. |

## Generalization

The [frozen confirmation_v3 evaluation](../benchmarks/results/confirmation_v3_frozen_results.json) has already been scored. On 12 reserved tasks, Qwen3-14B v10 passed hidden tests on **1 of 12** in one try and **2 of 12** with up to eight candidates. Qwen3-4B v10 scored **0 of 12** in both settings.

These are different tasks from AlgoBench-160. The small sample cannot establish how well the model handles entirely new families of algorithms. Future claims need fresh tasks and a clear account of what the model saw before evaluation.

## Upcoming public release milestones

These priorities describe what contributors can help verify. They carry no release dates or promised scores.

- **Make failures reproducible.** Give readers a small example they can run, the expected result and the observed result. Include cases where a program runs successfully but returns the wrong value.
- **Explain longer programs.** Report results by program length and show where execution first diverges from a known correct example. Keep first-try results separate from search.
- **Measure end-to-end cost.** Compare systems at similar accuracy on the same hardware. Include unsuccessful attempts, checks and retries. For reuse, report both cold and warm timings.

## Evaluation history

| Topic | How to read the evidence |
| --- | --- |
| [Controlled comparisons](../benchmarks/results/controlled_text_baselines_v7_results.json) | Check which text baseline, model and task set were used before comparing speed or accuracy. |
| [Independent evaluation](RESEARCH_PROTOCOL.md) | Separate the information available to the solver from the tests used to judge its answer. Report fallback and abstention separately. |
| [Training efficiency](../benchmarks/results/v80_parity_and_profile_qwen3_4b_cuda.json) | Check that a faster implementation preserves results. A faster training step alone says little about the cost of reaching a given accuracy. |
| [Helper reuse and execution feedback](#what-works-today) | Count incorrect reuse and additional tasks solved alongside work saved. |

For shipped changes, see the [changelog](../CHANGELOG.md). To contribute a synthetic example, a platform reproduction or a documentation fix, start with the [contributing guide](../CONTRIBUTING.md).
