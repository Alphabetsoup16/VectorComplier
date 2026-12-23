# Research Evaluation Protocol (`research_v1`)

This protocol freezes the measurement boundary, isolation guarantees, verdict semantics, and statistical reporting standards for the [independent evaluation milestones](ROADMAP.md#evaluation-history) (`M0–M5`).

**Research Question:** *Can a frozen language model with a typed execution head answer unfamiliar computational requests more efficiently at comparable accuracy than strong text and tool baselines, without access to the answer or hidden tests?*

> **Milestone `M5` note:** All 6/6 `Qwen3-8B` layer-depth ablations, `160`-token `Macro-IR v4` WebAssembly MVP evaluations (`ExecutableBench-296` + dual sealed 500-compute cohorts across `4B`/`8B`/`14B`), unified `H_20` single-pass local Apple Silicon MLX `M1` `pilot_120` checks (`96%` ans / `94%` strict, `0/100` parser mismatches, `0` traps), and `H_20` `160`-tok Rust speculative drafter parity checks (`40/40`, `89.8%` accept, `1.64×` speedup) follow the exact same process-isolated rules (`0` `sealed_600` reads in any corpus builder, fixed `expect_memory_hex` `read_memory_len` execution verification, and strict non-regression selection).

---

## 1. Legacy Artifact Classification (Immutable)

All committed JSON records under `benchmarks/results/` from `v1–v36` remain **strictly immutable**. Their provenance is indexed in [`benchmarks/research_v1/legacy_manifest.json`](../benchmarks/research_v1/legacy_manifest.json) under explicit categories:

| Category | Scope | Interpretation |
|---|---|---|
| `checker_assisted_legacy` | `flagship_*_results.json` (`v13–v36` `FLEx-Bo8` & Turn-2) | Multi-attempt search used exported test cases during candidate selection and repair scheduling. Keep `188/296` as a historical checker-assisted upper bound, never as hidden-test-free autonomous accuracy. |
| `component_diagnostic` | `interleaved_readout_*`, `interleaved_bench_v1`, `wavefront_decompose_v35`, `autonomous_planner_v36`, `engine_tap_bench_v1`, `simd_gpu_bench_v1` | Isolated component benchmarks (routing, readout fidelity with supplied IR, static outline verification, KV cache parity, SIMD fuel). |
| `controlled_15b_baseline` | `controlled_text_baselines_v7_results.json` | Five-arm `Qwen2.5-Coder-1.5B` comparison with unequal training exposure and per-harness timers; superseded for frontier claims by `M3` matched-backbone runs. |

---

## 2. Process-Isolated Generator / Scorer Boundary (`M0`)

Every `research_v1` evaluation splits execution into **two separate OS processes**:

1. **Generator Process (`benchmarks/research_v1/generator_worker.py`):**
   - Receives **only** an allowlisted JSONL input file (`request_id`, `prompt`, `track`, optional `signature` exclusively on `signature_supplied`, optional `public_examples` exclusively on `public_feedback`).
   - Fails closed (`ValueError`) if any forbidden key (`expected_answer`, `hidden_cases`, `reference_ir`, `gold_args`, `gold_route`, `answer`, `solution`, `family_answer`) appears anywhere in the input schema.
   - Has zero access to hidden target files, reference implementations, verifier secrets, or scorer responses.
   - Writes an immutable **Prediction Manifest** (`predictions.jsonl` + `run_meta.json`) containing:
     - `predictions_sha256`, `input_sha256`, `protocol_version`, `git_sha`, `seed`, `checkpoint_id`, `checkpoint_sha256`, `actual_backend`, `hardware`, `dependency_versions`, and exact `command`.
   - Emits one audited row per request/attempt recording `route`, `route_reason`, `signature_source`, `args_source`, `program_ir_sha256`, `wasm_sha256`, `validation_status`, `trap_reason`, `fuel_used`, `selected_candidate_index`, `result_provenance`, `raw_wasm_output`, `final_response`, `used_fallback`, `stage_timings_ms`, `failure_reason`, and `terminal_outcome`.

2. **Scorer Process (`benchmarks/research_v1/scorer_worker.py`):**
   - Runs in a separate process with separate storage for hidden targets/cases.
   - Verifies `sha256(predictions.jsonl) == run_meta.json["predictions_sha256"]` before reading any scoreable content (fails closed on tampering or malformed JSON).
   - Joins strictly by opaque `request_id` (`req_<hash>`).
   - Enforces **score-once lock** on locked cohorts (refuses to overwrite an existing `scores.jsonl` unless `--allow-dev-rescore` is passed on development data).
   - Reconciles every input request to **exactly one terminal outcome** (`solved`, `wrong_answer`, `invalid_ir`, `trap`, `timeout`, `missing_asset`, `route_missed`, `bypass_ok`, `bypass_false_trigger`, `upstream_fallback`, `malformed_output`, `error`).

---

## 3. Tracks & Permitted Information

| Track | Permitted Generator Inputs | Public Repair Allowed? | Hidden Tests Accessible? |
|---|---|---|---|
| `prompt_only` *(Primary)* | `request_id`, `prompt`, `track` | No | Never |
| `signature_supplied` *(Secondary)* | `request_id`, `prompt`, `track`, `signature` | No | Never |
| `public_feedback` *(Explicit Search)* | `request_id`, `prompt`, `track`, `signature`, `public_examples` | Public examples only | Never |

---

## 4. Metrics & Strict Autonomous Success

For compute requests, we report **both**:
- **`answer_exact_match` / `answer_semantic_match`**: Whether `final_response` matches the hidden ground truth (counted separately when `used_fallback=True` as `upstream_rescue`).
- **`strict_autonomous_success`**: Requires **all six** conditions simultaneously:
  1. Correct route (`route == "latent_wasm"`),
  2. Structurally valid generated program (`validation_status == "valid"` and non-empty `wasm_sha256`),
  3. Live Wasmtime execution with intended inputs (`result_provenance == "live_wasmtime"`, no trap),
  4. All hidden unit tests pass (`hidden_cases_passed == hidden_cases_total`, catching constant-return shortcuts via unseen inputs / value-changing prompt pairs),
  5. Correct computed value and correct final answer,
  6. Zero upstream rescue (`used_fallback == False`).

For non-compute controls (`chat_prose` / `tool_or_repo`):
- Track false-trigger rate (`route == "latent_wasm"`), abstention rate, and `bypass_exact_zero_diff` (first-token / distribution parity vs. unmodified base model).

---

## 5. Verdict Semantics (`sdk/python/vectorcompiler/auto.py`)

Aligned with [`docs/THREAT_MODEL.md`](THREAT_MODEL.md), `ExecutableOutput.verdict` (`schema_version = 2`) separates:
- `structural_valid`: Wasm magic header and compiler validation passed.
- `test_agreement`: Supplied I/O test cases passed (`None` if none supplied).
- `self_check_ok`: Reflexive `Z3(ir == ir)` sanity check only — **never** sets `contract_proven` or `z3_verified`.
- `contract_proven` (and `z3_verified`): `True` **only** when an independent `reference_ir` or `safety_contract` is supplied and proven by Z3 (`stated_property`, `domain`, `solver_outcome`).

---

## 6. Frozen Statistical & Claim Thresholds

- **Seeds:** Confirmatory runs use at least 3 independent seeds (`[11, 29, 47]`).
- **Uncertainty:** Report micro and family-macro accuracy with **family-clustered 95% bootstrap confidence intervals** (`2,000` resamples) and paired McNemar / paired-bootstrap latency ratio intervals.
- **Locked Efficiency Claim Threshold (`M3`):** Lower 95% CI bound on accuracy delta vs. strongest eligible baseline `> -2.0 pp` AND lower 95% CI bound on paired baseline-to-native median latency ratio `> 1.5×`, with no p95 regression. If inconclusive, report the exact interval and scope claims to supported strata.
- **Stopping & Retirement Rules:** Sealed cohorts are scored once per locked candidate; any exposed cohort immediately retires to regression status. Failed runs and negative findings are published alongside positive runs.
