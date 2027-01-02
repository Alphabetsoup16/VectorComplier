# VectorCompiler roadmap

Our goal is for one model to turn an unfamiliar request into a reusable WebAssembly program that works on new inputs.

The execution head can select instructions with zero source-code tokens. VectorCompiler also checks supplied programs against declared properties. Those checks can catch mistakes even when the program compiles. A property such as “sorted” still needs a separate check that all original values survived.

Compare paths on the same requests. Track correct answers, wrong answers, abstentions, construction cost and repeat execution separately. Keep zero source-code generation as a goal for the direct path.

## What works today

| Question | Published observation | What it tells us |
| --- | --- | --- |
| Can calibrated consensus reach zero wrong-emits? | With **Direct Arena v3** (`v6.16.0`, `Qwen/Qwen3-14B` @ `40c069824f4251a91eefaf281ebe4c544efd3e18`, `cal_p95_jsd05`, [weights @ `92dd08c6`](https://huggingface.co/swolf616/vectorcompiler/tree/92dd08c6d03f3f64061d2ea5e503ab4f179dce1b)), 3-head consensus accepted **`542 / 730` (`74.2%`)** `prompt_only` across 6 unseen/disjoint suites (`998` tasks) with **`0 / 730` wrong-emits**, **`268 / 268` safety abstention**, **`0` boundary-witness failures**, and **`35.89 ms`** decode / **`1.86 ms`** warm Wasm (excluding prefill). Prior `v6.15.0` (`536/730` PO, `529/730` IG) remains archived at `fdf76479`. | Temperature-calibrated consensus + JSD disagreement guarding holds zero wrong-emits across multi-mode `i32`/`u8`/`f32` folds, slices, result guards, and 4-field records while improving robustness across wording, scan, clamp, and symmetry probes. |
| Can we check Arena program properties without a model? | With **`v6.18.0`**, [`vectorcompiler.arena_contracts`](../sdk/python/vectorcompiler/arena_contracts.py) verifies validated `ArenaMicroIRSpec` programs against declarative `ArenaContract` postconditions using probe-first concrete rejection screening plus bounded Z3 `BitVec(32)` solving, explicit `fallback_reason` / `checked_representation` metadata, and Ed25519 `DSSEv1` receipts ([demo](../examples/contract_cegar_demo.py)). | Fast concrete rejection avoids unnecessary symbolic calls on obvious bugs while preserving full bounded Z3 verification and honest proof scopes (`formal_proven` vs `inferred_contract_proven` vs `property_and_example_checked`). |
| Does trying more programs help? | On [AlgoBench-160](../benchmarks/results/p1a_4b_v92_algobench160_repair_results.json), Qwen3-4B v9.2 passed hidden tests on 94 of 160 tasks in one try and 107 of 160 with up to eight candidates. | Search helped on this suite. Three candidates accepted by the public checks still failed hidden tests. |
| Can we trust a trace? | In the [12-task pilot](../benchmarks/results/p1_frozen_4b_v92_capped_pilot_results.json), all 12 traces matched the reference execution. Rankings changed on four tasks and no additional tasks were solved. | A trace can show what happened without telling us how to fix it. |
| Can we reuse verified work? | The [240-request simulation](../benchmarks/results/p1b_reuse_over_time_benchmark.json) avoided synthesizing 70.24% of program nodes. | This counts work skipped in a simulation. A real application still needs a timing comparison. |

## Generalization

**Direct Arena v3 (`v6.16.0`, `Qwen/Qwen3-14B`, `cal_p95_jsd05`)** marks a major jump beyond the earlier `v10` pilot: across 6 unseen and disjoint evaluation suites (`730` executable + `268` safety-negative = `998` tasks total), calibrated 3-head consensus achieved **`542 / 730` (`74.2%`)** `prompt_only`, **`0 / 730` wrong-emits**, **`268 / 268` safety abstention**, and **`0` boundary-witness failures** (`shuffle_invariant=True`, `metadata_invariant=True` across both modes, `24 / 24` fast-vs-sequential parity, `1.10e-5` max diff). Full per-suite breakdown is in the [root README](../README.md#what-the-tests-show) and [Hugging Face model card](https://huggingface.co/swolf616/vectorcompiler/tree/92dd08c6d03f3f64061d2ea5e503ab4f179dce1b). Prior `v6.15.0` weights (`536/730` PO, `529/730` IG) remain archived at `fdf76479`.

For historical comparison, the earlier [frozen confirmation_v3 evaluation](../benchmarks/results/confirmation_v3_frozen_results.json) (12 reserved tasks) passed hidden tests on **1 of 12** in one try and **2 of 12** with up to eight candidates on Qwen3-14B v10 (**0 of 12** on Qwen3-4B v10). Future claims should continue to use fresh unseen suites and keep abstention, wrong-emits, and latency boundaries explicit.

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
