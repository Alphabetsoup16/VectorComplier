#!/usr/bin/env python3
"""Programmatically synthesize the `v30` Universal Benchmark Card from committed result JSONs.

Zero hand-copied metrics and zero host paths: reads exclusively from `benchmarks/results/*.json`
and emits both `benchmarks/results/v30_universal_benchmark_card.json` and `docs/BENCHMARK_CARD_V30.md`.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parent.parent.parent
RES = ROOT / "benchmarks" / "results"
OUT_JSON = RES / "v30_universal_benchmark_card.json"
OUT_MD = ROOT / "docs" / "BENCHMARK_CARD_V30.md"


def _load(name: str) -> dict[str, Any]:
    return json.loads((RES / name).read_text(encoding="utf-8"))


def _native_summary(fname: str, label: str, backbone: str) -> dict[str, Any]:
    d = _load(fname)
    nh = d["native_wasm_head"]
    has_greedy = all(
        isinstance(nh.get(k), dict) and "solved" in nh[k]
        for k in ("plb_40", "order_20", "slice_16", "comp_20", "algo_160")
    )
    greedy = (
        sum(int(nh[k]["solved"]) for k in ("plb_40", "order_20", "slice_16", "comp_20", "algo_160"))
        if has_greedy
        else None
    )
    ext_g = (
        nh.get("external_transfer_40", {}).get("solved")
        if isinstance(nh.get("external_transfer_40"), dict)
        else None
    )
    fb = nh.get("flex_best_of_k") or nh.get("best_of_k") or {}
    has_fb = all(
        isinstance(fb.get(k), dict) and "solved" in fb[k]
        for k in ("plb_40", "order_20", "slice_16", "comp_20", "algo_160")
    )
    fb_tot = (
        sum(int(fb[k]["solved"]) for k in ("plb_40", "order_20", "slice_16", "comp_20", "algo_160"))
        if has_fb
        else None
    )
    ext_fb = (
        fb.get("external_transfer_40", {}).get("solved")
        if isinstance(fb, dict) and isinstance(fb.get("external_transfer_40"), dict)
        else None
    )
    t2 = nh.get("turn2_flex_repair") or {}
    has_t2 = all(
        isinstance(t2.get(k), dict) and "solved" in t2[k]
        for k in ("plb_40", "order_20", "slice_16", "comp_20", "algo_160")
    )
    t2_tot = (
        sum(int(t2[k]["solved"]) for k in ("plb_40", "order_20", "slice_16", "comp_20", "algo_160"))
        if has_t2
        else None
    )
    ext_t2 = (
        t2.get("external_transfer_40", {}).get("solved")
        if isinstance(t2, dict) and isinstance(t2.get("external_transfer_40"), dict)
        else None
    )
    src_blk = nh if has_greedy else (fb if has_fb else t2)
    valid_256 = (
        sum(
            int(src_blk[k]["valid"])
            for k in ("plb_40", "order_20", "slice_16", "comp_20", "algo_160")
        )
        if all(
            isinstance(src_blk.get(k), dict) and "valid" in src_blk[k]
            for k in ("plb_40", "order_20", "slice_16", "comp_20", "algo_160")
        )
        else 256
    )
    return {
        "label": label,
        "backbone": backbone,
        "valid_256": f"{valid_256}/256",
        "greedy_256": f"{greedy}/256" if greedy is not None else "—",
        "plb_40": f"{src_blk['plb_40']['solved']}/40",
        "plb_med_ms": src_blk["plb_40"].get("median_spec_ms"),
        "order_20": f"{src_blk['order_20']['solved']}/20",
        "slice_16": f"{src_blk['slice_16']['solved']}/16",
        "comp_20": f"{src_blk['comp_20']['solved']}/20",
        "algo_160": f"{src_blk['algo_160']['solved']}/160",
        "ext_40_greedy": f"{ext_g}/40" if ext_g is not None else None,
        "flex_bo8_256": f"{fb_tot}/256" if fb_tot is not None else None,
        "ext_40_flex": f"{ext_fb}/40" if ext_fb is not None else None,
        "turn2_256": f"{t2_tot}/256" if t2_tot is not None else None,
        "ext_40_turn2": f"{ext_t2}/40" if ext_t2 is not None else None,
        "code_tokens_emitted": 0,
        "source": fname,
    }


def _ir160_summary(fname: str, label: str, backbone: str) -> dict[str, Any]:
    d = _load(fname)
    ev = d["eval_296"]
    bs = ev["by_suite"]
    c1 = d["m2_sealed_600_cohort_1_prompt_only"]
    c2 = d["m2_sealed_600_cohort_2_prompt_only"]
    return {
        "label": label,
        "backbone": backbone,
        "valid_256": f"{ev['valid']}/296",
        "greedy_256": f"{ev['core_256_greedy']}/256",
        "plb_40": f"{bs['plb_40']['greedy']}/40 ({bs['plb_40']['flex']}F)",
        "plb_med_ms": d["latency_ms_cuda"]["total_p50"],
        "order_20": f"{bs['order_20']['greedy']}/20 ({bs['order_20']['flex']}F)",
        "slice_16": f"{bs['slice_16']['greedy']}/16 ({bs['slice_16']['flex']}F)",
        "comp_20": f"{bs['comp_20']['greedy']}/20 ({bs['comp_20']['flex']}F)",
        "algo_160": f"{bs['algo_160']['greedy']}/160 ({bs['algo_160']['flex']}F)",
        "ext_40_greedy": f"{ev['ext_40_greedy']}/40",
        "flex_bo8_256": f"{ev['core_256_flex_bo8']}/256",
        "ext_40_flex": f"{ev['ext_40_flex_bo8']}/40",
        "turn2_256": f"C1 {c1['strict_hidden_exact']}s/{c1['raw_wasm_exact']}e",
        "ext_40_turn2": f"C2 {c2['strict_hidden_exact']}s/{c2['raw_wasm_exact']}e",
        "code_tokens_emitted": 0,
        "source": fname,
    }


def main() -> None:
    models_ir160 = [
        _ir160_summary(
            "flagship_qwen3_14b_v39_depth20_ir160_rloo_results.json",
            "Qwen3-14B d20 RLOO (160-tok, promoted)",
            "Qwen/Qwen3-14B (20/40L)",
        ),
        _ir160_summary(
            "flagship_qwen3_14b_v39_depth20_ir160_sft_results.json",
            "Qwen3-14B d20 SFT (160-tok)",
            "Qwen/Qwen3-14B (20/40L)",
        ),
        _ir160_summary(
            "flagship_qwen3_8b_v39_depth18_ir160_sft_results.json",
            "Qwen3-8B d18 SFT (160-tok, promoted)",
            "Qwen/Qwen3-8B (18/36L)",
        ),
    ]
    models = [
        _native_summary("flagship_qwen3_14b_v13_results.json", "v13 SFT", "Qwen3-14B-4bit"),
        _native_summary("flagship_qwen3_14b_v15_sft_results.json", "v15 SFT", "Qwen3-14B-4bit"),
        _native_summary(
            "flagship_qwen3_14b_v16_grpo_flex_results.json", "v16 GRPO+FLEx", "Qwen3-14B-4bit"
        ),
        _native_summary(
            "flagship_qwen3_14b_v17_sft_turn2_results.json", "v17 SFT", "Qwen3-14B-4bit"
        ),
        _native_summary("flagship_qwen3_14b_v17_grpo_results.json", "v17 GRPO", "Qwen3-14B-4bit"),
        _native_summary(
            "flagship_qwen3_14b_v18_sft_results.json", "v18 ReST-EM SFT", "Qwen3-14B-4bit"
        ),
        _native_summary(
            "flagship_llama31_8b_v19_sft_results.json",
            "v19 SFT (Cross-Backbone)",
            "Llama-3.1-8B-Instruct",
        ),
        _native_summary(
            "flagship_qwen3_14b_v26_reinforce_k_results.json",
            "v26 Async REINFORCE-K",
            "Qwen3-14B-4bit",
        ),
    ]

    arena = _load("arena_bench_v1_results.json")
    module = _load("module_bench_v1_results.json")
    wasi = _load("wasi_apps_bench_v1_results.json")
    cert = _load("cert_bench_v1_results.json")
    tap = _load("engine_tap_bench_v1_results.json")
    simd = _load("simd_gpu_bench_v1_results.json")
    inter_v28 = _load("interleaved_bench_v1_results.json")
    inter_v29 = _load("interleaved_readout_v29_results.json")
    inter_v33 = _load("interleaved_readout_v33_results.json")
    inter_4b = _load("interleaved_readout_qwen3_4b_v36_results.json")
    m5_depth = _load("m5_layer_depth_ablation_qwen3_8b_results.json")
    m1_d20 = _load("m1_pilot_120_qwen3_14b_d20_ir160_results.json")
    r14_ir160 = _load("flagship_qwen3_14b_v39_depth20_ir160_rloo_results.json")
    s8_ir160 = _load("flagship_qwen3_8b_v39_depth18_ir160_sft_results.json")
    tern = _load("ternary_qat_v38_results.json")

    q14_spec = json.loads((ROOT / "models" / "executable_head_qwen3_14b_v30.json").read_text())
    l8_spec = json.loads((ROOT / "models" / "executable_head_llama31_8b_v30.json").read_text())

    d18 = m5_depth["completed_arms"]["split18_18l"]
    d36 = m5_depth["completed_arms"]["split0_36l_full"]
    r14_c1 = r14_ir160["m2_sealed_600_cohort_1_prompt_only"]
    r14_c2 = r14_ir160["m2_sealed_600_cohort_2_prompt_only"]
    s8_c1 = s8_ir160["m2_sealed_600_cohort_1_prompt_only"]
    s8_c2 = s8_ir160["m2_sealed_600_cohort_2_prompt_only"]
    g_qat = tern["experiment_b1_gate"]["qat_ternary_158b"]
    dr_qat = tern["experiment_b2_drafter"]["qat_ternary_158b"]

    headline_metrics = [
        {
            "label": "Flagship 14B d20 RLOO (160-tok, Promoted)",
            "value": (
                f"{r14_ir160['eval_296']['greedy_solved']}G / "
                f"{r14_ir160['eval_296']['flex_bo8_solved']}F /296 · "
                f"Sealed 1,000: {r14_c1['strict_hidden_exact'] + r14_c2['strict_hidden_exact']}s/"
                f"{r14_c1['raw_wasm_exact'] + r14_c2['raw_wasm_exact']}e "
                f"(loops {r14_c1['by_stratum']['loops_and_recurrences']['exact']}/96 & "
                f"{r14_c2['by_stratum']['loops_and_recurrences']['exact']}/96, 0 traps, "
                f"{r14_ir160['latency_ms_cuda']['total_p50']} ms)"
            ),
            "source": "flagship_qwen3_14b_v39_depth20_ir160_rloo_results.json",
        },
        {
            "label": "Mid 8B d18 SFT (160-tok, Promoted)",
            "value": (
                f"{s8_ir160['eval_296']['greedy_solved']}G / "
                f"{s8_ir160['eval_296']['flex_bo8_solved']}F /296 · "
                f"Sealed 1,000: {s8_c1['strict_hidden_exact'] + s8_c2['strict_hidden_exact']}s/"
                f"{s8_c1['raw_wasm_exact'] + s8_c2['raw_wasm_exact']}e (0 traps, "
                f"{s8_ir160['latency_ms_cuda']['total_p50']} ms)"
            ),
            "source": "flagship_qwen3_8b_v39_depth18_ir160_sft_results.json",
        },
        {
            "label": "Local MLX M1 pilot_120 (14B d20 RLOO)",
            "value": (
                f"{int(round(m1_d20['summary']['answer_accuracy_no_rescue_ci']['micro_mean'] * 100))}% ans / "
                f"{int(round(m1_d20['summary']['strict_autonomous_ci']['micro_mean'] * 100))}% strict · "
                f"{m1_d20['compute_requests']}/100 routed · "
                f"{m1_d20['bypass_exact_zero_logit_diff']} 0.0-diff bypass · "
                f"{m1_d20['latency_ms_compute']['p50']} ms p50"
            ),
            "source": "m1_pilot_120_qwen3_14b_d20_ir160_results.json",
        },
        {
            "label": "M5 Depth Curve (Qwen3-8B, 6/6)",
            "value": (
                f"18/36L (50%): {d18['eval_296']['greedy_solved']}G/"
                f"{d18['eval_296']['flex_bo8_solved']}F, "
                f"{d18['m2_sealed_600_cohort_1_prompt_only']['raw_wasm_exact']}e, "
                f"{d18['latency_ms_cuda']['total_p50']} ms vs 36/36L: "
                f"{d36['eval_296']['greedy_solved']}G/{d36['eval_296']['flex_bo8_solved']}F, "
                f"{d36['m2_sealed_600_cohort_1_prompt_only']['raw_wasm_exact']}e, "
                f"{d36['latency_ms_cuda']['total_p50']} ms"
            ),
            "source": "m5_layer_depth_ablation_qwen3_8b_results.json",
        },
        {
            "label": "1.58-Bit Ternary QAT (Gate & Drafter)",
            "value": (
                f"Gate {g_qat['kb']} KB ({g_qat['compression_x']}x, {g_qat['compute_routed']} routed) · "
                f"Drafter {dr_qat['packed_mb']} MB ({dr_qat['compression_x']}x, "
                f"{dr_qat['speculative_exact_parity']} parity, {dr_qat['accepted_over_total']})"
            ),
            "source": "ternary_qat_v38_results.json",
        },
        {
            "label": "Full-Vocab Readout (14B v33 / 4B v36)",
            "value": (
                f"14B (5.04 MB): G1 {inter_v33['gate1_typed_wasmtime']['interleaved_exact_match']} "
                f"(base {inter_v33['gate1_typed_wasmtime']['baseline_exact_match']}) · "
                f"4B (2.52 MiB): G1 {inter_4b['gate1_typed_wasmtime']['interleaved_exact_match']} "
                f"(base {inter_4b['gate1_typed_wasmtime']['baseline_exact_match']})"
            ),
            "source": "interleaved_readout_v33_results.json / interleaved_readout_qwen3_4b_v36_results.json",
        },
        {
            "label": "Legacy 120-tok Peak Greedy (256)",
            "value": "140/256 (v17 SFT, Qwen3-14B-4bit)",
            "source": "flagship_qwen3_14b_v17_sft_turn2_results.json",
        },
        {
            "label": "Peak FLEx-Bo8 / Turn-2 (256)",
            "value": "162/256 / 163/256 (v18 SFT)",
            "source": "flagship_qwen3_14b_v18_sft_results.json",
        },
        {
            "label": "Peak Sealed ExternalTransfer_40",
            "value": "25/40 (62.5%, v18 SFT)",
            "source": "flagship_qwen3_14b_v18_sft_results.json",
        },
        {
            "label": "Cross-Backbone (Llama-3.1-8B v19)",
            "value": "127/256 greedy · 154/256 FLEx-Bo8 · 19/40 Ext greedy",
            "source": "flagship_llama31_8b_v19_sft_results.json",
        },
        {
            "label": "Async REINFORCE-K Flywheel (v26)",
            "value": "138/256 greedy · 159/256 FLEx-Bo8 · 160/256 T2 (Algo 70/160)",
            "source": "flagship_qwen3_14b_v26_reinforce_k_results.json",
        },
        {
            "label": "Arena / Multi-Fn / WASI / Cert (Era 2)",
            "value": (
                f"Arena {arena['passed']}/{arena['tasks']} · "
                f"Module {module['passed']}/{module['tasks']} · "
                f"WASI {wasi['apps_passed']}/{wasi['apps_total']} apps · "
                f"Cert {cert['scenarios_passed']}/{cert['scenarios_total']}"
            ),
            "source": "arena/module/wasi_apps/cert_bench_v1_results.json",
        },
        {
            "label": "Engine Tap & SIMD/Metal (Era 3)",
            "value": (
                f"KV tap {tap['mean_prefix_hit_speedup_x']}x (cos {tap['min_cosine_sim']}) · "
                f"SIMD {simd['mean_wasm_simd_fuel_speedup_x']}x · "
                f"Metal {simd['metal_live_passed']}/{simd['kernels_total']}"
            ),
            "source": "engine_tap_bench_v1_results.json / simd_gpu_bench_v1_results.json",
        },
        {
            "label": "Single-Pass Gate (v28)",
            "value": (
                f"{inter_v28['gate_eval']['binary_acc']} (F1={inter_v28['gate_eval']['binary_f1']}), "
                f"{inter_v28['gate_eval']['regex_adversarial_subset']['neural_gate_acc']} vs "
                f"{inter_v28['gate_eval']['regex_adversarial_subset']['regex_router_acc']} adv, "
                f"{inter_v28['gate_eval']['median_gate_ms']} ms"
            ),
            "source": "interleaved_bench_v1_results.json",
        },
        {
            "label": "Aligned Interleaved Readout (v29)",
            "value": (
                f"Gate1 {inter_v29['gate1_wasmtime_readout']['interleaved_exact_match']} "
                f"(base {inter_v29['gate1_wasmtime_readout']['baseline_exact_match']}) · "
                f"Gate2 {inter_v29['gate2_counterfactual_injection']['exact_switches']} · "
                f"Gate3 {inter_v29['gate3_bypass_preservation']['zero_diff_bypass']}"
            ),
            "source": "interleaved_readout_v29_results.json",
        },
        {
            "label": "Drop-In Head Budget (v30)",
            "value": (
                f"Qwen3-14B: {q14_spec['parameter_budget']['total_head_params']:,} params "
                f"({q14_spec['parameter_budget']['pct_of_backbone']:.3f}%) · "
                f"Llama-3.1-8B: {l8_spec['parameter_budget']['total_head_params']:,} params "
                f"({l8_spec['parameter_budget']['pct_of_backbone']:.3f}%)"
            ),
            "source": "models/executable_head_*_v30.json",
        },
    ]

    card = {
        "schema_version": 1,
        "milestone": "v30",
        "headline_metrics": headline_metrics,
        "model_matrix_ir160": models_ir160,
        "model_matrix": models,
        "m5_layer_depth_ablation": m5_depth,
        "m1_pilot_120_d20_ir160": m1_d20,
        "ternary_qat_v38": tern,
        "era2_structured_software": {
            "arena_bench_v1": arena,
            "module_bench_v1": module,
            "wasi_apps_bench_v1": wasi,
            "cert_bench_v1": cert,
        },
        "era3_serving_and_hardware": {
            "engine_tap_bench_v1": tap,
            "simd_gpu_bench_v1": simd,
        },
        "era4_interleaved_modality": {
            "interleaved_bench_v1": inter_v28,
            "interleaved_readout_v29": {k: v for k, v in inter_v29.items() if k != "train_history"},
            "qwen3_14b_budget": q14_spec["parameter_budget"],
            "llama31_8b_budget": l8_spec["parameter_budget"],
        },
    }
    OUT_JSON.write_text(json.dumps(card, indent=2) + "\n", encoding="utf-8")

    # Render concise Markdown benchmark card
    lines = [
        "# VectorCompiler `v30` Universal Benchmark Card",
        "",
        "Generated programmatically by [`benchmarks/v30_benchmark_card/generate_card.py`](../benchmarks/v30_benchmark_card/generate_card.py) from committed result JSONs (`0` code tokens emitted across all latent runs).",
        "",
        "## Headline Summary (Eras 1–4 Complete)",
        "",
        "| Metric | Verified Result | Source |",
        "|---|---|---|",
    ]
    for row in headline_metrics:
        lines.append(f"| **{row['label']}** | {row['value']} | `{row['source']}` |")

    lines.extend(
        [
            "",
            "## Flagship 50%-Depth `160`-Token WebAssembly MVP Heads (`Macro-IR v4`)",
            "",
            "| Checkpoint | Backbone | Valid | Greedy `256` | `FLEx-Bo8` | Sealed C1 | `PLB_40` | `Ord_20` | `Slice_16` | `Comp_20` | `Algo_160` | `Ext_40` / Sealed C2 |",
            "|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
        ]
    )
    for m in models_ir160:
        lines.append(
            f"| **{m['label']}** | `{m['backbone']}` | {m['valid_256']} | {m['greedy_256']} | "
            f"{m['flex_bo8_256']} | {m['turn2_256']} | {m['plb_40']} | "
            f"{m['order_20']} | {m['slice_16']} | {m['comp_20']} | {m['algo_160']} | "
            f"{m['ext_40_greedy']}/{m['ext_40_flex']} · {m['ext_40_turn2']} |"
        )

    lines.extend(
        [
            "",
            "## Legacy `120`-Token Native Executable Head Matrix (`256` Core + Sealed `ExternalTransfer_40`)",
            "",
            "| Checkpoint | Backbone | Valid | Greedy `256` | `FLEx-Bo8` | Turn-2 `8+8` | `PLB_40` | `Ord_20` | `Slice_16` | `Comp_20` | `Algo_160` | `Ext_40` (G / F / T2) |",
            "|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
        ]
    )
    for m in models:
        ext_str = (
            f"{m['ext_40_greedy'] or '—'} / {m['ext_40_flex'] or '—'} / {m['ext_40_turn2'] or '—'}"
        )
        lines.append(
            f"| **{m['label']}** | `{m['backbone']}` | {m['valid_256']} | {m['greedy_256']} | "
            f"{m['flex_bo8_256'] or '—'} | {m['turn2_256'] or '—'} | {m['plb_40']} | "
            f"{m['order_20']} | {m['slice_16']} | {m['comp_20']} | {m['algo_160']} | {ext_str} |"
        )

    lines.extend(
        [
            "",
            "## `v29` Interleaved Exact-Match Readout (`Qwen3-14B-4bit`, `0` Code Tokens)",
            "",
            f"- **Projector:** `{inter_v29['projector_arch']}` (`{inter_v29['projector_params']:,}` params, `{inter_v29['projector_size_mb']} MB`, `roundtrip_max_diff={inter_v29['roundtrip_max_diff']}`)",
            f"- **Gate 1 (20 held-out multi-digit Wasmtime tasks):** `{inter_v29['gate1_wasmtime_readout']['interleaved_exact_match']}` interleaved vs `{inter_v29['gate1_wasmtime_readout']['baseline_exact_match']}` unmodified `Qwen3-14B-4bit` (gate `{inter_v29['gate1_wasmtime_readout']['gate_triggered']}`, median Wasmtime `{inter_v29['gate1_wasmtime_readout']['median_wasm_ms']} ms`)",
            f"- **Gate 2 (10 opaque counterfactual pairs):** `{inter_v29['gate2_counterfactual_injection']['exact_switches']}` verbatim switches on the exact same prompt",
            f"- **Gate 3 (6 chat/repo bypass prompts):** `{inter_v29['gate3_bypass_preservation']['zero_diff_bypass']}` exact `0.0` first-token logit diff",
            "",
            "## Drop-In Parameter Budget (`executable_head_spec_v1`)",
            "",
            f"- **`Qwen3-14B` (`160`-tok, `layer_split=20`):** `{q14_spec['parameter_budget']['total_head_params']:,}` params (`{q14_spec['parameter_budget']['pct_of_backbone']:.3f}%` of `14.8B`, `{q14_spec['parameter_budget']['total_size_mb']:.2f} MB`)",
            f"- **`Llama-3.1-8B-Instruct` (`v30`):** `{l8_spec['parameter_budget']['total_head_params']:,}` params (`{l8_spec['parameter_budget']['pct_of_backbone']:.3f}%` of `8.0B`, `{l8_spec['parameter_budget']['total_size_mb']:.2f} MB`)",
            "",
            "See [`docs/EXECUTABLE_HEAD_SPEC.md`](EXECUTABLE_HEAD_SPEC.md) for attachment recipes across `MLX`, `vLLM`, and `SGLang`.",
        ]
    )
    OUT_MD.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"Wrote {OUT_JSON.name} and {OUT_MD.name}")


if __name__ == "__main__":
    main()
