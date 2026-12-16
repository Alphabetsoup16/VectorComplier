# VectorBench & Measured Results

**VectorBench** measures whether decoded or synthesized programs actually **validate, lower to Wasm, and pass behavioral I/O specs** under fuel metering—rather than measuring JSON byte perplexity.

---

## Suites

- **VectorBench v0** ([`benchmarks/vectorbench_v0/suite.json`](../benchmarks/vectorbench_v0/suite.json)): Original 3 baseline tasks (`add_i32`, `mul_i32`, `const42_i32`).
- **VectorBench v1** ([`benchmarks/vectorbench_v1/suite.json`](../benchmarks/vectorbench_v1/suite.json)): Expanded **10-task `i32` suite** covering arithmetic, bitwise operations, signed comparisons, and branchless `select` conditionals.
- **VectorBench v2** ([`benchmarks/vectorbench_v2/suite.json`](../benchmarks/vectorbench_v2/suite.json)): **16-task anti-spec-gaming + Hacker's Delight bit-manipulation suite** (the 10 v1 tasks plus `neg_i32`, `clear_lsb_i32`, `sign_mask_i32`, `is_pow2_or_zero_i32`, `sat_sub_pos_i32`, and `abs_diff_i32`) evaluated against **64 hidden edge + random holdout cases per task** ([`holdout_cases.json`](../benchmarks/vectorbench_v2/holdout_cases.json)) and formal `vc-smt` (Z3) equivalence.

| `task_id` | Params | Reference Behavior | Manifest |
|---|---:|---|---|
| `add_i32` | 2 | `a + b` | [`add.json`](../benchmarks/manifests/add.json) |
| `sub_i32` | 2 | `a - b` | [`sub.json`](../benchmarks/manifests/sub.json) |
| `mul_i32` | 2 | `a * b` | [`mul.json`](../benchmarks/manifests/mul.json) |
| `const42_i32` | 0 | `42` | [`const42.json`](../benchmarks/manifests/const42.json) |
| `max_i32` | 2 | `a > b ? a : b` | [`max_i32.json`](../benchmarks/manifests/max_i32.json) |
| `min_i32` | 2 | `a < b ? a : b` | [`min_i32.json`](../benchmarks/manifests/min_i32.json) |
| `abs_i32` | 1 | `a < 0 ? -a : a` | [`abs_i32.json`](../benchmarks/manifests/abs_i32.json) |
| `relu_i32` | 1 | `a > 0 ? a : 0` | [`relu_i32.json`](../benchmarks/manifests/relu_i32.json) |
| `diff_sq_i32` | 2 | `(a - b) * (a - b)` | [`diff_sq_i32.json`](../benchmarks/manifests/diff_sq_i32.json) |
| `is_even_i32` | 1 | `(a & 1) == 0` | [`is_even_i32.json`](../benchmarks/manifests/is_even_i32.json) |

---

## Measured Results (`vectorbench_v1_results.json`)

![Benchmark Results](assets/benchmark-results.svg)

### Per-Task CEM Latent Search Breakdown

From [`benchmarks/results/vectorbench_v1_results.json`](../benchmarks/results/vectorbench_v1_results.json):

| Task | Greedy `execute_rate` | CEM `execute_rate` | CEM Iters | Unique Programs Evaluated |
|---|---:|---:|---:|---:|
| `add_i32` | 0.67 | **1.00** | 2 | 148 |
| `sub_i32` | 0.00 | **1.00** | 3 | 198 |
| `mul_i32` | 0.25 | **1.00** | 1 | 80 |
| `const42_i32` | 0.00 | **1.00** | 1 | 80 |
| `max_i32` | 0.50 | **1.00** | 2 | 141 |
| `min_i32` | 0.25 | **1.00** | 1 | 80 |
| `abs_i32` | 0.50 | 0.75 | 35 | 358 |
| `relu_i32` | **1.00** | **1.00** | 1 | 80 |
| `diff_sq_i32` | 0.00 | 0.50 | 35 | 853 |
| `is_even_i32` | 0.20 | **1.00** | 1 | 80 |
| **Overall** | **0.337** (1/10) | **0.925** (8/10) | — | — |

### Held-Out Unseen Functions (150 Tasks)

On 150 behavioral functions completely held out from training (`split == "test"`, Phase 2 `SpecEncoderV2` + `decoder_v1`):

- **Greedy `SpecEncoderV2 → Decoder`:** `validate_rate = 1.000`, `execute_rate = 0.6842` (**50 / 150** exact; up from `6 / 150` in v1)
- **CEM Latent Search:** `validate_rate = 1.000`, `execute_rate = 0.9858` (**140 / 150** exact unseen programs; up from `62 / 150` in v1)

---

## VectorBench v2 & Phase 2 Ablations (`phase1_results.json`, `phase2_results.json`)

From [`benchmarks/results/phase1_results.json`](../benchmarks/results/phase1_results.json) (16 tasks, 64 hidden holdout cases per task, Z3 5.5.0 formal prover) and [`benchmarks/results/phase2_results.json`](../benchmarks/results/phase2_results.json):

| Method | Public Solved | 64-Case Holdout Solved | Mean Holdout Rate | Formally Equivalent (Z3) | Median Latency |
|---|---:|---:|---:|---:|---:|
| Naive CEM (public cases only) | 13 / 16 | 6 / 16 | 70.70% | 6 / 16 | 34.5 ms |
| **Neural CEGIS + Rust `egg` E-Graph** | 11 / 16 | **11 / 16** | **85.55%** | **11 / 16** | 135.0 ms |

### Phase 2 Ablations (150 Held-Out Unseen Functions)

| Decoding / Search Strategy | `execute_rate` | Exact Solved | Mean Oracle Evals |
|---|---:|---:|---:|
| Baseline v1 (`SpecEncoder` DeepSets, Greedy) | 31.37% | 6 / 150 | 1 |
| **Phase 2 `SpecEncoderV2` Set-Transformer (Greedy)** | **68.42%** | **50 / 150** | 1 |
| Naive Masked Sampling (`N=32`, no CEM) | 89.58% | 108 / 150 | <= 32 |
| **SMC Particle Decoding (`N=32`, no CEM)** | **89.50%** | **109 / 150** | <= 32 |
| **Hybrid LPN Gradient Warm-Start ($E_\phi$) + SMC + CEM** | **96.13%** | **132 / 150** | **47.8** |
| **`SpecEncoderV2 → CEM` Latent Search** | **98.58%** | **140 / 150** | 81.4 |

Zero-Python pure-Rust `vectorc synth --ref-ir ... --decompile rust` solved and Z3-proved **5 / 5** core benchmarks (`add_i32` 996.9 ms, `sub_i32` 478.7 ms, `mul_i32` 233.8 ms, `neg_i32` 265.0 ms, `relu_i32` 250.6 ms).

Highlights where CEGIS defeated public spec gaming and discovered canonical Wasm:
- `add_i32`: Naive CEM gamed 3 public cases with `a + (b & 3)` (**18.75%** holdout); CEGIS resolved 2 Z3 counterexamples + `egg` compressed `9 → 4` tokens (`a + b`, **100% holdout, Z3-proven**).
- `sign_mask_i32`: CEGIS synthesized and Z3-proved `a >> -1` (**4 tokens**, tighter than the 6-token `0 - (a < 0)` reference).
- `relu_i32`, `max_i32`, `neg_i32`, `clear_lsb_i32`: All repaired from spec-gaming shortcuts to **100% holdout + Z3 formal equivalence**.
- **Wasm Superoptimization (`vectorc optimize` + `vectorc equiv`):** **6 / 6** bloated test modules simplified (up to `12 → 4` instructions, `54B → 39–42B` Wasm) and formally verified equivalent by Z3.

---

## Phase 3 Extensions (`superopt_25` & [`phase3_results.json`](../benchmarks/results/phase3_results.json))

- **Hacker's Delight & Wasm Peephole Superoptimizer (`benchmarks/superopt_25.json`):** **25 / 25** bloated kernels (including `call_import` glue around `std.bits::popcnt`) strictly shrunk via expanded 32-bit `egg` rewrite rules, ran with `opt_fuel <= orig_fuel` in Wasmtime, and passed full-domain Z3 `QF_BV` / `QF_UFBV` equivalence.
- **Constrained LLM Logit Masking (`mlx/llm_constrained.py` + `manifold mask-server`, 60 trials/suite):**
  - `i32_core` + linked `std.bits::popcnt` import (`vocab_size=32`): unconstrained `3.33%` (`0.0333`) → constrained **`100.0%` valid** (`18` rollouts using `call_import`).
  - `typed_wasm` (`Loop`, `Br`, `BrIf`, `i64`, bounded linear memory `i32_load`/`i32_store`, `vocab_size=63`): unconstrained `0.0%` → constrained **`100.0%` valid AND `100.0%` Wasmtime compilation** via `manifold mcp` (`28` rollouts exercising loops/`i64`/memory).
- **ExeDec Execution-Trace Subgoal Decomposition (`mlx/exedec_refine.py` + `eval_trace`):** solves composite depth task `exedec_03_shift_xor_mask4` (`((p0 << 2) ^ p1) + (p0 & 3)`) via 2-subgoal `eval_trace` decomposition + `egg` + Z3 formal equivalence (`1 / 6` solved vs `0 / 6` greedy baseline on the 2× depth challenge suite).
- **PPO-Clipped GRPO + Frozen `SpecEncoderV2` (`mlx/train_grpo_ppo.py`):** freezing `SpecEncoderV2` + `ref_decoder`, PPO clip `[0.9, 1.1]`, K3 KL penalty (`kl_beta=0.35`), and supervised CE anchor (`0.25`) held KL bounded (`0.0075–0.0265`) with `post_val = 0.6116` (`post_test = 0.6213`) vs Stage-1 `pre_val = 0.6259` (`promoted=false`, preventing the prior unclipped `0.3675` collapse).

---

## Phase 4 Extensions (`exedec_v1`, `.wasm` Corpus Superopt, Python SDK, & Live Qwen4/Hermes [`phase4_results.json`](../benchmarks/results/phase4_results.json))

- **Multi-Function `helpers` DAGs, `i64`/`f32` `egg` Superopt, & 64-bit `QF_BV` Proofs (`crates/vc-refine/tests/wasm_corpus_superopt.rs`):** Lifts multi-function `.wasm` modules with internal `CallLocal` DAGs, `i64` arithmetic/wrap/extend identities, and `f32` constant folding, shrinks instruction/byte counts via `egg`, and proves 32-bit/64-bit equivalence via Z3.
- **Neural `ExeDec` Execution-Trace Subgoal Policy (`mlx/exedec_model.py`, `mlx/train_exedec.py` → `models/exedec_v1.safetensors`):** Trained on `23,552` depth-0 and depth-1 stack-trace transition tuples (`9,453` depth-1, `6,109` 3-parameter tuples, strictly leak-filtered against held-out `EXEDEC_COMPOSITE_TASKS`). Raises `mlx/exedec_refine.py` Z3-proven solve rate on the 6-task `EXEDEC_COMPOSITE_TASKS` suite from **`1 / 6` → `3 / 6`** (`0 / 6` 1-shot greedy baseline), including neural depth-1 continuation solving `exedec_01_sum_xor_mask` (`((p0 ^ p1) + (p0 & p1)) * p2`) cleanly in **6 canonical tokens** `(p0 | p1) * p2`.
- **Thin Python SDK (`sdk/python/`):** `ManifoldClient` (`manifold mcp`) and `MaskOracle` (`manifold mask-server`) pass `sdk/python/tests/test_sdk.py` (`2 / 2` OK, `0.24s`).
- **Live Local `local/qwen4-nvfp4` + Hermes Benchmark (`mlx/qwen4_manifold_bench.py`, [`phase4_results.json`](../benchmarks/results/phase4_results.json)):**
  - Splash + `llguidance` strict Program IR v2 JSON Schema + `ManifoldClient`: **`4 / 4` schema-valid and verified passing** (`qwen4_01_i32_bitwise` shrunk `10 → 8` instrs / `51B → 48B` with Z3 proof; `qwen4_02_imported_popcnt` `QF_UFBV` Z3 proof; `qwen4_03_i64_wrap_mul` 64-bit `QF_BV` Z3 proof; `qwen4_04_memory_loop` compiled & verified `[4]->65, [2]->30` in bounded linear memory).
  - Live Hermes `mac` profile `--oneshot` smoke turn with the sandboxed `manifold` plugin (`manifold_run`) executed cleanly (`exit 0`, `42`, `6.59s`).

---

## Phase 5 Upgrades (`sep-CMA-ES`, Compact Token Schema A/B, & Release Perf [`phase5_results.json`](../benchmarks/results/phase5_results.json))

- **Latent Search Algorithms (`mlx/bench_search_algorithms.py`, equal budget `pop_size=64, max_iters=25`):**
  - **VectorBench v1 (10 tasks):** CEM (`9/10`, `24.29 ms`, `114.6` evals), **`sep-CMA-ES`** (`9/10`, **`22.63 ms`**, **`108.2` evals**), MAP-Elites (`9/10`, `23.13 ms`, `140.5` evals).
  - **Held-out 30 unseen functions (`split == "test"`):** CEM (`26/30`, `0.9542` mean execute rate, `177.5` evals), **`sep-CMA-ES`** (**`27/30`**, **`0.9812` mean execute rate**, **`156.3` evals**), MAP-Elites (`23/30`, `0.9708` mean execute rate).
- **Live Qwen4 Compact Token Stream vs Verbose JSON A/B (`mlx/qwen4_compact_bench.py`, `local/qwen4-nvfp4`):**
  - **`ab_01_i32_bitwise`:** Verbose `911` tok (`4.68s`) → Compact **`297` tok (`2.01s`, `3.07×` fewer tokens)**, Z3-proven.
  - **`ab_02_imported_popcnt`:** Verbose `831` tok (`4.33s`) → Compact **`154` tok (`0.93s`, `5.40×` fewer tokens)**, `QF_UFBV` Z3-proven.
  - **`ab_03_i64_wrap_mul`:** Verbose `503` tok (`2.65s`) → Compact **`63` tok (`0.42s`, `7.98×` fewer tokens)**, executed via typed `i64` `manifold_run` & 64-bit `QF_BV` Z3-proven.
  - **`ab_04_memory_loop`:** Verbose failed (`content: None`) → Compact **`593` tok (`2.91s`)**, decoded 23 `typed_wasm` tokens, passed Wasmtime `[4]->65, [2]->30`, structured regional `egg` superopt (`22` instrs), and imperative `manifold_decompile`.
- **Release Rust Throughput (`mlx/bench_rust_perf.py`, shared Wasmtime `Engine`, cached `OnceLock` rules & weights):**
  - `serve-oracle`: **`5,506.9` Wasm compiles/sec** (`88,110.8` invokes/sec; `2,000` compiles / `32,000` invokes in `0.363s`).
  - `mask-server`: **`38,977.5` NDJSON mask queries/sec** (`400` queries in `0.010s`).
  - Persistent `manifold mcp`: **`0.24 ms`** median `manifold_run` RPC roundtrip, **`20.91 ms`** median cached `manifold_synth`, **`980.5`** `egg` canonicalizations/sec.

---

## CLI Usage

```bash
# Score a single .vcir against one VectorBench v1 task
cargo run --locked -p vc-cli --quiet -- eval \
  -i benchmarks/programs/max_i32.vcir \
  --suite benchmarks/vectorbench_v1/suite.json \
  --task max_i32 --json

# Run decode-z -> compile -> run scoreboard with trained Safetensors weights
DECODER=safetensors WEIGHTS=models/decoder_v1.safetensors \
  Z_JSON=benchmarks/fixtures/z_add.json PARAMS=2 \
  bash scripts/eval-decode-scoreboard.sh benchmarks/manifests/add.json
```
