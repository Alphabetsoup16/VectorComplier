# VectorCompiler `v30` Universal Benchmark Card

Generated programmatically by [`benchmarks/v30_benchmark_card/generate_card.py`](../benchmarks/v30_benchmark_card/generate_card.py) from committed result JSONs (`0` code tokens emitted across all latent runs).

## Headline Summary

| Metric | Verified Result | Source |
|---|---|---|
| **Peak Greedy (256)** | 140/256 (v17 SFT, Qwen3-14B-4bit) | `flagship_qwen3_14b_v17_sft_turn2_results.json` |
| **Peak FLEx-Bo8 / Turn-2 (256)** | 162/256 / 163/256 (v18 SFT) | `flagship_qwen3_14b_v18_sft_results.json` |
| **Peak Sealed ExternalTransfer_40** | 25/40 (62.5%, v18 SFT) | `flagship_qwen3_14b_v18_sft_results.json` |
| **Cross-Backbone (Llama-3.1-8B v19)** | 127/256 greedy · 154/256 FLEx-Bo8 · 19/40 Ext greedy | `flagship_llama31_8b_v19_sft_results.json` |
| **Compact Laptop Head (Qwen3-4B RLOO, `30.7 MB`)** | **136/256 greedy** · 155/256 FLEx-Bo8 · 157/256 T2 · 19/23/23 Ext (**180/296**) | `flagship_qwen3_4b_exec_rloo_bf16_results.json` |
| **Compact Laptop Head (Qwen3-4B SFT, `30.7 MB`)** | 135/256 greedy · 157/256 FLEx-Bo8/T2 · 18/22/22 Ext (`179/296`) | `flagship_qwen3_4b_exec_bf16_results.json` |
| **Compact Full-Vocab Readout (Qwen3-4B, `2.52 MiB`)** | G1 20/20 (base 0/20) · G2 9/10 · G3 6/6 (`0.0` diff) · G4 4/4 · G5 4/4 | `interleaved_readout_qwen3_4b_v36_results.json` |
| **Scaled Full-Vocab Readout (Qwen3-14B, `5.04 MB`)** | G1 20/20 (base 3/20) · G2 10/10 · G3 6/6 · G4 4/4 · G5 4/4 | `interleaved_readout_v33_results.json` |
| **32K KL Speculative Drafter (Qwen3-14B, `39.3 MB`)** | **56.59% accept** (+7.41 pp vs 49.18%) · 50.54 ms · 40/40 parity | `speculative_drafter_v36_results.json` |
| **Autonomous Wavefront Planner (`v36`)** | **10/10** multi-function plans verified in Wasmtime (`0.27s`, `0` code tok) | `autonomous_planner_v36_results.json` |
| **Async REINFORCE-K Flywheel (v26)** | 138/256 greedy · 159/256 FLEx-Bo8 · 160/256 T2 (Algo 70/160) | `flagship_qwen3_14b_v26_reinforce_k_results.json` |
| **Arena / Multi-Fn / WASI / Cert (Structured Software)** | Arena 12/12 · Module 12/12 · WASI 8/8 apps · Cert 10/10 | `arena/module/wasi_apps/cert_bench_v1_results.json` |
| **Engine Tap & SIMD/Metal (Serving & Hardware)** | KV tap 1.38x (cos 0.99999458) · SIMD 4.01x · Metal 8/8 | `engine_tap_bench_v1_results.json / simd_gpu_bench_v1_results.json` |
| **Single-Pass Gate (v28)** | 60/60 (F1=1.0), 20/20 vs 6/20 adv, 0.0918 ms | `interleaved_bench_v1_results.json` |
| **Aligned Interleaved Readout (v29)** | Gate1 20/20 (base 0/20) · Gate2 10/10 · Gate3 6/6 | `interleaved_readout_v29_results.json` |
| **Drop-In Head Budget (v30)** | Qwen3-14B: 53,203,197 params (0.360%) · Llama-3.1-8B: 24,130,941 params (0.301%) | `models/executable_head_*_v30.json` |

## Native Executable Head Matrix (`256` Core + Sealed `ExternalTransfer_40`)

| Checkpoint | Backbone | Valid | Greedy `256` | `FLEx-Bo8` | Turn-2 `8+8` | `PLB_40` | `Ord_20` | `Slice_16` | `Comp_20` | `Algo_160` | `Ext_40` (G / F / T2) |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **v13 SFT** | `Qwen3-14B-4bit` | 256/256 | 94/256 | 119/256 | — | 33/40 | 14/20 | 9/16 | 14/20 | 24/160 | — / — / — |
| **v15 SFT** | `Qwen3-14B-4bit` | 256/256 | 116/256 | 130/256 | — | 31/40 | 18/20 | 9/16 | 17/20 | 41/160 | — / — / — |
| **v16 GRPO+FLEx** | `Qwen3-14B-4bit` | 256/256 | 0/256 | 146/256 | 149/256 | 0/40 | 0/20 | 0/16 | 0/20 | 0/160 | — / 20/40 / 20/40 |
| **v17 SFT** | `Qwen3-14B-4bit` | 256/256 | 0/256 | 157/256 | 162/256 | 0/40 | 0/20 | 0/16 | 0/20 | 0/160 | — / 23/40 / 24/40 |
| **v17 GRPO** | `Qwen3-14B-4bit` | 256/256 | 137/256 | 156/256 | 158/256 | 35/40 | 19/20 | 10/16 | 15/20 | 58/160 | 17/40 / 23/40 / 24/40 |
| **v18 ReST-EM SFT** | `Qwen3-14B-4bit` | 256/256 | 126/256 | 162/256 | 163/256 | 28/40 | 18/20 | 8/16 | 14/20 | 58/160 | 20/40 / 25/40 / 25/40 |
| **v19 SFT (Cross-Backbone)** | `Llama-3.1-8B-Instruct` | 256/256 | 127/256 | 154/256 | 154/256 | 30/40 | 19/20 | 6/16 | 13/20 | 59/160 | 19/40 / 22/40 / 22/40 |
| **Manifold-Exec-4B RLOO (`bf16`)** | `Qwen/Qwen3-4B` (`30.7 MB`) | 296/296 | **136/256** | 155/256 | 157/256 | 36/40 | 19/20 | **12/16** | 10/20 | 59/160 | 19/40 / 23/40 / 23/40 |
| **Manifold-Exec-4B SFT (`bf16`)** | `Qwen/Qwen3-4B` (`30.7 MB`) | 296/296 | 135/256 | 157/256 | 157/256 | **37/40** | 19/20 | **12/16** | 9/20 | 58/160 | 18/40 / 22/40 / 22/40 |
| **v26 Async REINFORCE-K** | `Qwen3-14B-4bit` | 256/256 | 138/256 | 159/256 | 160/256 | 35/40 | 20/20 | 10/16 | 15/20 | 58/160 | 16/40 / 22/40 / 22/40 |

## `v29` Interleaved Exact-Match Readout (`Qwen3-14B-4bit`, `0` Code Tokens)

- **Projector:** `vc_aligned_result_projector_v2` (`4,043,264` params, `15.42 MB`, `roundtrip_max_diff=0.0`)
- **Gate 1 (20 held-out multi-digit Wasmtime tasks):** `20/20` interleaved vs `0/20` unmodified `Qwen3-14B-4bit` (gate `20/20`, median Wasmtime `0.765 ms`)
- **Gate 2 (10 opaque counterfactual pairs):** `10/10` verbatim switches on the exact same prompt
- **Gate 3 (6 chat/repo bypass prompts):** `6/6` exact `0.0` first-token logit diff

## Drop-In Parameter Budget (`executable_head_spec_v1`)

- **`Qwen3-14B` (`v30`):** `53,203,197` params (`0.360%` of `14.8B`, `114.44 MB`)
- **`Llama-3.1-8B-Instruct` (`v30`):** `24,130,941` params (`0.301%` of `8.0B`, `50.05 MB`)

See [`docs/EXECUTABLE_HEAD_SPEC.md`](EXECUTABLE_HEAD_SPEC.md) for attachment recipes across `MLX`, `vLLM`, and `SGLang`.
