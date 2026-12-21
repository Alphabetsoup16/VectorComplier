# VectorCompiler `v30` Universal Benchmark Card

Generated programmatically by [`benchmarks/v30_benchmark_card/generate_card.py`](../benchmarks/v30_benchmark_card/generate_card.py) from committed result JSONs (`0` code tokens emitted across all latent runs).

## Headline Summary (Eras 1–4 Complete)

| Metric | Verified Result | Source |
|---|---|---|
| **Flagship 14B d20 RLOO (160-tok, Promoted)** | 196G / 218F /296 · Sealed 1,000: 483s/583e (0 traps, 238.84 ms) | `flagship_qwen3_14b_v40_depth20_ir160_rloo_results.json` |
| **Compact 4B d18 RLOO (160-tok, Promoted)** | 200G / 225F /296 · Sealed 1,000: 477s/550e (0 traps, 205.22 ms) | `flagship_qwen3_4b_v43_depth18_ir160_rloo_results.json` |
| **Mid 8B d18 RLOO (160-tok, Promoted)** | 183G / 213F /296 · Sealed 1,000: 457s/546e (0 traps, 252.68 ms) | `flagship_qwen3_8b_v40_depth18_ir160_rloo_results.json` |
| **Local MLX M1 pilot_120 (H20 single-pass)** | 96% ans / 94% strict · 100/100 routed · 20/20 0.0-diff bypass · 0 traps · 457.33 ms p50 (`237.65 ms` direct) | `m1_pilot_120_qwen3_14b_d20_ir160_results.json` |
| **H20 DFlash-v2 4L Parallel Block Drafter (`B=8`)** | 40/40 parity · 34/40 PLB_40 · **80.57 ms vs 184.18 ms greedy (2.286×)** · 1.98 rounds · 26 motif tokens | `dflash_h20_ir160_results.json` |
| **PyO3 Native Bridge (`crates/vc-py`)** | `mask_step` 42.55× (0.0022 ms) · `compile_wasm` 928.37× (0.0038 ms) · exec 2.54–2.89× (100% equiv.) | `vc_py_native_accel_results.json` |
| **MLX Runtime Stack (`pilot_120`, `Qwen3-14B-4bit`)** | Lower-KV 1.377× p50 / 1.63× p95 prefill (0 diff) · `mx.compile` 0.999× · Ratchet 40/40 hits (0.358 ms p50) | `wave5_phase3_runtime_mlx_results.json` |
| **Calibrated 4-Tier Engine (`n=240` dev, `margin_scale=6.0`)** | `pilot_120`: 86 ok / 5 wrong / 9 abstain (**94.51%** cond acc, **11 rescues**) · `RW_v1`: 8 ok / 3 wrong / 29 abstain (**72.73%** cond acc, 2 rescues) | `calibrated_closed_loop_v41_results.json` |
| **DAG Outliner & Stitch Motifs (train-only)** | 95.83% bin / 93.33% topo (2.63 MB) · 16 motifs: 23/23 lossless `long_gt_48` (**17.87%**, 1.218×) · 0 regressions | `learned_dag_and_motifs_v41_results.json` |
| **`RealWorldBench_v1` (40 production tasks)** | Promoted `14B`: **8/40** (20.0%) · `14B v43 SFT` (private archive, 600e / 454s): **11/40** MLX / **10/40** bf16 · Promoted `4B`: **7/40** MLX / **9/40** bf16 (prev `6/40`) | `real_world_bench_v1_results.json` |
| **H20 160-tok Rust Speculative Drafter** | 40/40 parity · 89.8% accept (273/304) · 34/40 PLB_40 · 1.64× speedup (173.5 → 106.0 ms) | `speculative_h20_ir160_results.json` |
| **H20 Auxiliary Heads (FP32/Ternary Gate, Extractor, Projector)** | Gates 1,320/1,320 (0.062 / 0.682 ms) · Extractor 1.91 MiB (sig 98.25%, fmt 100%) · Projector 30/30 | `h20_single_pass_aux_heads_v40_results.json` |
| **M5 Depth Curve (Qwen3-8B, 6/6)** | 18/36L (50%): 171G/193F, 229e, 226.033 ms vs 36/36L: 173G/197F, 234e, 487.44 ms | `m5_layer_depth_ablation_qwen3_8b_results.json` |
| **1.58-Bit Ternary QAT (Gate & Drafter)** | Gate 673.3 KB (15.31x, 1100/1100 routed) · Drafter 5.82 MB (6.75x, 40/40 parity, 249/309) | `ternary_qat_v38_results.json` |
| **Full-Vocab Readout (14B v33 / 4B v36)** | 14B (5.04 MB): G1 20/20 (base 3/20) · 4B (2.52 MiB): G1 20/20 (base 0/20) | `interleaved_readout_v33_results.json / interleaved_readout_qwen3_4b_v36_results.json` |
| **Legacy 120-tok Peak Greedy (256)** | 140/256 (v17 SFT, Qwen3-14B-4bit) | `flagship_qwen3_14b_v17_sft_turn2_results.json` |
| **Peak FLEx-Bo8 / Turn-2 (256)** | 162/256 / 163/256 (v18 SFT) | `flagship_qwen3_14b_v18_sft_results.json` |
| **Peak Sealed ExternalTransfer_40** | 25/40 (62.5%, v18 SFT) | `flagship_qwen3_14b_v18_sft_results.json` |
| **Cross-Backbone (Llama-3.1-8B v19)** | 127/256 greedy · 154/256 FLEx-Bo8 · 19/40 Ext greedy | `flagship_llama31_8b_v19_sft_results.json` |
| **Async REINFORCE-K Flywheel (v26)** | 138/256 greedy · 159/256 FLEx-Bo8 · 160/256 T2 (Algo 70/160) | `flagship_qwen3_14b_v26_reinforce_k_results.json` |
| **Arena / Multi-Fn / WASI / Cert (Era 2)** | Arena 12/12 · Module 12/12 · WASI 8/8 apps · Cert 10/10 | `arena/module/wasi_apps/cert_bench_v1_results.json` |
| **Engine Tap & SIMD/Metal (Era 3)** | KV tap 1.38x (cos 0.99999458) · SIMD 4.01x · Metal 8/8 | `engine_tap_bench_v1_results.json / simd_gpu_bench_v1_results.json` |
| **Single-Pass Gate (v28)** | 60/60 (F1=1.0), 20/20 vs 6/20 adv, 0.0918 ms | `interleaved_bench_v1_results.json` |
| **Aligned Interleaved Readout (v29)** | Gate1 20/20 (base 0/20) · Gate2 10/10 · Gate3 6/6 | `interleaved_readout_v29_results.json` |
| **Drop-In Head Budget (v30)** | Qwen3-14B: 69,904,933 params (0.473%) · Llama-3.1-8B: 24,130,941 params (0.301%) | `models/executable_head_*_v30.json` |

## Flagship 50%-Depth `160`-Token WebAssembly MVP Heads (`Macro-IR v4`)

| Checkpoint | Backbone | Valid | Greedy `256` | `FLEx-Bo8` | Sealed C1 | `PLB_40` | `Ord_20` | `Slice_16` | `Comp_20` | `Algo_160` | `Ext_40` / Sealed C2 |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **Qwen3-14B d20 RLOO (160-tok, promoted)** | `Qwen/Qwen3-14B (20/40L)` | 296/296 | 171/256 | 189/256 | C1 238s/288e | 34/40 (39F) | 20/20 (20F) | 14/16 (16F) | 20/20 (20F) | 83/160 (94F) | 25/40/29/40 · C2 245s/295e |
| **Qwen3-4B d18 RLOO (160-tok, promoted v43)** | `Qwen/Qwen3-4B (18/36L)` | 296/296 | 174/256 | 195/256 | C1 237s/274e | 38/40 (40F) | 20/20 (20F) | 12/16 (14F) | 20/20 (20F) | 84/160 (101F) | 26/40/30/40 · C2 240s/276e |
| **Qwen3-14B d20 SFT (160-tok, private v43 archive)** | `Qwen/Qwen3-14B (20/40L)` | 296/296 | 175/256 | 196/256 | C1 226s/301e | 36/40 (38F) | 20/20 (20F) | 12/16 (15F) | 20/20 (20F) | 87/160 (103F) | 26/40/28/40 · C2 228s/299e |
| **Qwen3-4B d18 RLOO (prior v40)** | `Qwen/Qwen3-4B (18/36L)` | 296/296 | 172/256 | 189/256 | C1 236s/277e | 39/40 (39F) | 19/20 (19F) | 11/16 (12F) | 18/20 (20F) | 85/160 (99F) | 28/40/29/40 · C2 240s/278e |
| **Qwen3-8B d18 RLOO (160-tok, promoted)** | `Qwen/Qwen3-8B (18/36L)` | 296/296 | 159/256 | 186/256 | C1 228s/276e | 35/40 (37F) | 20/20 (20F) | 11/16 (15F) | 14/20 (19F) | 79/160 (95F) | 24/40/27/40 · C2 229s/270e |
| **Qwen3-14B d20 RLOO (prior v39)** | `Qwen/Qwen3-14B (20/40L)` | 296/296 | 171/256 | 189/256 | C1 239s/286e | 34/40 (38F) | 20/20 (20F) | 14/16 (16F) | 20/20 (20F) | 83/160 (95F) | 25/40/29/40 · C2 243s/290e |
| **Qwen3-8B d18 SFT (prior v39)** | `Qwen/Qwen3-8B (18/36L)` | 296/296 | 161/256 | 190/256 | C1 208s/258e | 35/40 (38F) | 20/20 (20F) | 12/16 (14F) | 13/20 (19F) | 81/160 (99F) | 26/40/29/40 · C2 213s/263e |

## Legacy `120`-Token Native Executable Head Matrix (`256` Core + Sealed `ExternalTransfer_40`)

| Checkpoint | Backbone | Valid | Greedy `256` | `FLEx-Bo8` | Turn-2 `8+8` | `PLB_40` | `Ord_20` | `Slice_16` | `Comp_20` | `Algo_160` | `Ext_40` (G / F / T2) |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **v13 SFT** | `Qwen3-14B-4bit` | 256/256 | 94/256 | 119/256 | — | 33/40 | 14/20 | 9/16 | 14/20 | 24/160 | — / — / — |
| **v15 SFT** | `Qwen3-14B-4bit` | 256/256 | 116/256 | 130/256 | — | 31/40 | 18/20 | 9/16 | 17/20 | 41/160 | — / — / — |
| **v16 GRPO+FLEx** | `Qwen3-14B-4bit` | 256/256 | 0/256 | 146/256 | 149/256 | 0/40 | 0/20 | 0/16 | 0/20 | 0/160 | — / 20/40 / 20/40 |
| **v17 SFT** | `Qwen3-14B-4bit` | 256/256 | 0/256 | 157/256 | 162/256 | 0/40 | 0/20 | 0/16 | 0/20 | 0/160 | — / 23/40 / 24/40 |
| **v17 GRPO** | `Qwen3-14B-4bit` | 256/256 | 137/256 | 156/256 | 158/256 | 35/40 | 19/20 | 10/16 | 15/20 | 58/160 | 17/40 / 23/40 / 24/40 |
| **v18 ReST-EM SFT** | `Qwen3-14B-4bit` | 256/256 | 126/256 | 162/256 | 163/256 | 28/40 | 18/20 | 8/16 | 14/20 | 58/160 | 20/40 / 25/40 / 25/40 |
| **v19 SFT (Cross-Backbone)** | `Llama-3.1-8B-Instruct` | 256/256 | 127/256 | 154/256 | 154/256 | 30/40 | 19/20 | 6/16 | 13/20 | 59/160 | 19/40 / 22/40 / 22/40 |
| **v26 Async REINFORCE-K** | `Qwen3-14B-4bit` | 256/256 | 138/256 | 159/256 | 160/256 | 35/40 | 20/20 | 10/16 | 15/20 | 58/160 | 16/40 / 22/40 / 22/40 |

## `v29` Interleaved Exact-Match Readout (`Qwen3-14B-4bit`, `0` Code Tokens)

- **Projector:** `vc_aligned_result_projector_v2` (`4,043,264` params, `15.42 MB`, `roundtrip_max_diff=0.0`)
- **Gate 1 (20 held-out multi-digit Wasmtime tasks):** `20/20` interleaved vs `0/20` unmodified `Qwen3-14B-4bit` (gate `20/20`, median Wasmtime `0.765 ms`)
- **Gate 2 (10 opaque counterfactual pairs):** `10/10` verbatim switches on the exact same prompt
- **Gate 3 (6 chat/repo bypass prompts):** `6/6` exact `0.0` first-token logit diff

## Drop-In Parameter Budget (`executable_head_spec_v1`)

- **`Qwen3-14B` (`160`-tok, `layer_split=20`):** `69,904,933` params (`0.473%` of `14.8B`, `140.91 MB`)
- **`Llama-3.1-8B-Instruct` (`v30`):** `24,130,941` params (`0.301%` of `8.0B`, `50.05 MB`)

See [`docs/EXECUTABLE_HEAD_SPEC.md`](EXECUTABLE_HEAD_SPEC.md) for attachment recipes across `MLX`, `vLLM`, and `SGLang`.
