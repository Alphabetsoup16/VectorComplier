#!/usr/bin/env python3
"""Issue #8 (Pillar 2): Scale-Up Benchmark on Qwen2.5-Coder-7B-Instruct-4bit (d_in = 3584).

Measures the exact scaling curve from `0.5B` (v2.5.0) -> `1.5B` (v6.0.0) -> `7B` (v7.0):
  1. Verifies 7B forward faithfulness (`run_sanity_checks` with untied `lm_head`), then
     benchmarks Raw 7B Python Text (Turn-1 & Turn-2 `n_public=4`) on `PromptLatentBench_v1`,
     `OrderSensitivity`, and `Disambiguation`.
  2. Drops upper transformer layers (`ext.drop_upper_layers(14)`) to reclaim GPU RAM and
     benchmarks warm 7B `MlxQwenResidualBackend` 14-layer extraction latency & memory.
  3. Extracts `H_14` (`T x 3584`) across all leak-free prompts (`build_v6_direct_dataset`)
     into a packed `.safetensors` cache, trains `DirectLatentWasmDecoder 7B` (`d_in=3584`),
     and evaluates end-to-end through `target/release/manifold` (`LatentSession`) on
     `PromptLatentBench_v1`, `OrderSensitivity`, `Disambiguation`, `SliceBench_v1`, and
     `CompositionalBench_v1`.
"""

from __future__ import annotations

import argparse
import gc
import hashlib
import sys
import time
from pathlib import Path
from typing import Any

import mlx.core as mx
import numpy as np

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT / "mlx") not in sys.path:
    sys.path.insert(0, str(ROOT / "mlx"))
if str(ROOT / "sdk" / "python") not in sys.path:
    sys.path.insert(0, str(ROOT / "sdk" / "python"))

from train_contextual_adapter import Qwen25CoderExtractor, run_sanity_checks  # noqa: E402
from train_direct_decoder import (  # noqa: E402
    DIRECT_MAX_ENC_LEN,
    DirectLatentWasmDecoderMLX,
    _load_direct_weights_cpu,
    _save_direct_checkpoint,
    _train_direct_stage,
    _verify_batched_parity,
)
from train_direct_v2_and_feedback import _eval_slice_and_comp_zero_shot  # noqa: E402
from train_direct_v3_and_in_llm_feedback import (  # noqa: E402
    _train_stage_a_kl_anchored,
    build_v6_direct_dataset,
)
from train_in_latent_feedback import _eval_qwen_python_2turn  # noqa: E402
from train_latent_channel import (  # noqa: E402
    _eval_manifold_resampler_e2e,
    _eval_qwen_text_baseline,
    extract_mid_sequences,
)
from vc_mlx import (  # noqa: E402
    load_packed_sequence_cache,
    save_packed_sequence_cache,
    write_clean_json,
)
from vectorcompiler import MlxQwenResidualBackend  # noqa: E402

DEFAULT_7B_DIR = Path("/tmp/vc-cache/qwen25-coder-7b")
CACHE_MODELS_DIR = Path.home() / ".cache" / "vectorcompiler" / "models"


def _benchmark_7b_runtime(model_dir: Path, prompts: list[str]) -> dict[str, Any]:
    """Measure 7B selective half-model active GPU RAM and compiled 14-layer latency."""
    gc.collect()
    mx.clear_cache()
    mx.reset_peak_memory()
    base_mem = mx.get_active_memory()
    t0 = time.perf_counter()
    backend = MlxQwenResidualBackend(model_dir, layer_start=10, layer_end=14, max_enc_len=64)
    backend.warmup()
    warm_ms = (time.perf_counter() - t0) * 1000.0
    active_mb = (mx.get_active_memory() - base_mem) / (1024.0**2)
    peak_mb = mx.get_peak_memory() / (1024.0**2)

    latencies: list[float] = []
    for pr in prompts:
        ts = time.perf_counter()
        arr = backend.extract_hidden_states(pr)
        assert arr.dtype == np.float16 and arr.shape[1] == 3584
        latencies.append((time.perf_counter() - ts) * 1000.0)
    tensor_count = len(backend._weights)
    del backend
    gc.collect()
    mx.clear_cache()
    return {
        "half_model_tensors": tensor_count,
        "warmup_load_ms": round(warm_ms, 2),
        "half_model_active_mb": round(active_mb, 2),
        "half_model_peak_mb": round(peak_mb, 2),
        "extract_14layer_median_ms": round(float(np.median(latencies)), 2),
        "extract_14layer_p95_ms": round(float(np.percentile(latencies, 95)), 2),
    }


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Scale DirectLatentWasmDecoder to Qwen2.5-Coder-7B (v7)"
    )
    parser.add_argument("--model-dir", type=Path, default=DEFAULT_7B_DIR)
    parser.add_argument("--model-name", type=str, default="Qwen2.5-Coder-7B-Instruct-4bit")
    parser.add_argument("--binary", type=Path, default=ROOT / "target" / "release" / "manifold")
    parser.add_argument("--corpus-dir", type=Path, default=Path("/tmp/vc-cache/typed_corpus_v5"))
    parser.add_argument("--cache-dir", type=Path, default=Path("/tmp/vc-cache"))
    parser.add_argument("--epochs-base", type=int, default=24)
    parser.add_argument("--epochs-kl", type=int, default=14)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--lr-base", type=float, default=8e-4)
    parser.add_argument("--lr-kl", type=float, default=2e-4)
    parser.add_argument(
        "--out",
        type=Path,
        default=ROOT / "benchmarks" / "results" / "qwen7b_scaling_v7_results.json",
    )
    args = parser.parse_args()

    t_start = time.perf_counter()
    print(f"Loading 4-bit 7B extractor from {args.model_dir} ({args.model_name})...")
    ext = Qwen25CoderExtractor(args.model_dir)
    d_in = int(ext.d_model)
    layer_end = ext.n_layers // 2
    layer_start = max(0, layer_end - 4)
    print(
        f"7B speaker dims: d_model={d_in}, n_layers={ext.n_layers}, mid_slice={layer_start}..{layer_end}, "
        f"untied_lm_head={'lm_head.weight' in ext.weights}"
    )

    sanity = run_sanity_checks(ext)
    centered = sanity.get("order_pair_centered_cosine", {})
    if not (
        float(sanity.get("batch_parity_cosine", 0.0)) >= 0.999
        and float(centered.get("layer_12_last", 1.0)) < float(centered.get("layer_0_mean", 0.0))
    ):
        raise RuntimeError(f"7B contextual sanity failed: {sanity}")

    ds = build_v6_direct_dataset(args.binary, args.corpus_dir)
    plb_suite = ds["plb_suite"]
    order_tasks = ds["order_tasks"]
    slice_pairs = ds["slice_pairs"]
    comp_pairs = ds["comp_pairs"]
    train_corpus = ds["train_corpus"]
    train_comp = ds["train_comp"]
    val_rows = ds["val_rows"]
    all_prompts = ds["all_prompts"]

    print("\n=== Step 1: Raw 7B Python Text Baseline (Turn-1 & Turn-2 n=4) ===")
    raw_7b_t1 = _eval_qwen_text_baseline(ext, plb_suite, order_tasks)
    raw_7b_t2_n4 = _eval_qwen_python_2turn(ext, list(plb_suite["zero_shot_tasks"]), n_public=4)
    print(
        f"Raw 7B Python: T1={raw_7b_t1['zero_shot_solved']}/40 ({raw_7b_t1['zero_shot_median_ms']} ms) "
        f"| T2(n=4)={raw_7b_t2_n4['turn2_solved']}/40 ({raw_7b_t2_n4['mean_total_code_tokens']} mean tok) "
        f"| Ord={raw_7b_t1['order_sensitivity_solved']}/20 Dis={raw_7b_t1['disambiguation_solved']}/10"
    )

    full_active_mb = mx.get_active_memory() / (1024.0**2)
    ext.drop_upper_layers(layer_end)
    after_drop_mb = mx.get_active_memory() / (1024.0**2)
    print(
        f"Dropped 7B upper layers (>= {layer_end}): active GPU RAM {full_active_mb:.1f} -> {after_drop_mb:.1f} MB"
    )

    prompt_sig = hashlib.sha256(
        (f"{args.model_dir.name}:{len(all_prompts)}\n" + "\n".join(all_prompts)).encode("utf-8")
    ).hexdigest()[:16]
    h14_cache_st = args.cache_dir / f"direct_7b_{prompt_sig}_l{layer_end}_d{d_in}.safetensors"
    if h14_cache_st.is_file():
        print(f"Loading packed 7B H_{layer_end} cache from {h14_cache_st}...")
        h14_list = load_packed_sequence_cache(h14_cache_st, ("he",))["he"]
    else:
        print(f"Extracting 7B H_{layer_end} (d_in={d_in}) for {len(all_prompts)} prompts...")
        t_ex = time.perf_counter()
        _, h14_list = extract_mid_sequences(
            ext,
            all_prompts,
            batch_size=32,
            max_seq_len=DIRECT_MAX_ENC_LEN,
            layer_start=layer_start,
            layer_end=layer_end,
        )
        print(
            f"Extracted {len(all_prompts)} 7B H_{layer_end} sequences in {time.perf_counter() - t_ex:.1f}s"
        )
        save_packed_sequence_cache(h14_cache_st, {"he": h14_list})
    h14_map = dict(zip(all_prompts, h14_list, strict=True))

    del ext
    gc.collect()
    mx.clear_cache()

    print("\n=== Step 2: Benchmark 7B MlxQwenResidualBackend Latency & Memory ===")
    rt_7b_stats = _benchmark_7b_runtime(
        args.model_dir,
        [str(t["prompt"]) for t in plb_suite["zero_shot_tasks"][:16]],
    )
    print(
        f"7B Selective Runtime: {rt_7b_stats['half_model_active_mb']} MB active, "
        f"{rt_7b_stats['extract_14layer_median_ms']} ms median 14-layer extract"
    )

    print(
        f"\n=== Step 3A: Stage 1 Base DirectLatentWasmDecoder 7B (d_in={d_in}, {args.epochs_base} epochs) ==="
    )
    slice_comp_prompts = {
        str(r["prompt"]) for r in ds["scaled_slice_rows"] + ds["scaled_comp_rows"]
    }
    train_comp_base = {
        c: [r for r in rows if str(r["prompt"]) not in slice_comp_prompts]
        for c, rows in train_comp.items()
    }

    mx.random.seed(7700)
    dec_7b_base = DirectLatentWasmDecoderMLX(d_in=d_in)
    mx.eval(dec_7b_base.parameters())
    _verify_batched_parity(dec_7b_base, d_in)

    train_info_base = _train_direct_stage(
        tag="direct_7b_stage1_base",
        dec=dec_7b_base,
        lora=None,
        extractor=None,
        train_corpus=train_corpus,
        train_comp=train_comp_base,
        val_rows=val_rows,
        seq_map=h14_map,
        epochs=args.epochs_base,
        batch_size=args.batch_size,
        lr=args.lr_base,
        seed=7701,
    )

    cand_7b_base = args.cache_dir / "direct_latent_decoder_7b_base.safetensors"
    _save_direct_checkpoint(
        dec_7b_base,
        cand_7b_base,
        source_model=args.model_name,
        source_layer=f"layer_{layer_end}_seq",
    )

    e2e_7b_base = _eval_manifold_resampler_e2e(
        args.binary,
        cand_7b_base,
        h14_map,
        plb_suite=plb_suite,
        order_tasks=order_tasks,
    )
    sc_7b_base = _eval_slice_and_comp_zero_shot(
        args.binary, cand_7b_base, h14_map, slice_pairs, comp_pairs, effort="fast"
    )
    print(
        f"7B Stage 1 Base E2E: fast ZS={e2e_7b_base['fast']['zero_shot_solved']}/40 "
        f"Ord={e2e_7b_base['fast']['order_sensitivity_solved']}/20 "
        f"| thorough ZS={e2e_7b_base['thorough']['zero_shot_solved']}/40 "
        f"Ord={e2e_7b_base['thorough']['order_sensitivity_solved']}/20 "
        f"| Slice={sc_7b_base['slice_solved']}/16 Comp={sc_7b_base['comp_solved']}/20"
    )

    print(
        f"\n=== Step 3B: Stage 2 KL-Anchored DirectLatentWasmDecoder 7B ({args.epochs_kl} epochs) ==="
    )
    mx.random.seed(7702)
    ref_dec = _load_direct_weights_cpu(cand_7b_base)
    dec_7b = _load_direct_weights_cpu(cand_7b_base)
    mx.eval(ref_dec.parameters(), dec_7b.parameters())

    train_info = _train_stage_a_kl_anchored(
        dec=dec_7b,
        ref_dec=ref_dec,
        train_corpus=train_corpus,
        train_comp=train_comp,
        val_rows=val_rows,
        seq_map=h14_map,
        epochs=args.epochs_kl,
        batch_size=args.batch_size,
        lr=args.lr_kl,
        seed=7702,
    )

    cand_7b_path = args.cache_dir / "direct_latent_decoder_7b_v1.safetensors"
    _save_direct_checkpoint(
        dec_7b,
        cand_7b_path,
        source_model=args.model_name,
        source_layer=f"layer_{layer_end}_seq",
    )

    print("\n=== Step 4: End-to-End 7B Stage 2 (KL-v3) Evaluation through Rust manifold ===")
    e2e_7b = _eval_manifold_resampler_e2e(
        args.binary,
        cand_7b_path,
        h14_map,
        plb_suite=plb_suite,
        order_tasks=order_tasks,
    )
    sc_7b_fast = _eval_slice_and_comp_zero_shot(
        args.binary, cand_7b_path, h14_map, slice_pairs, comp_pairs, effort="fast"
    )
    print(
        f"7B Stage 2 KL-v3 E2E: fast ZS={e2e_7b['fast']['zero_shot_solved']}/40 "
        f"Ord={e2e_7b['fast']['order_sensitivity_solved']}/20 "
        f"| thorough ZS={e2e_7b['thorough']['zero_shot_solved']}/40 "
        f"Ord={e2e_7b['thorough']['order_sensitivity_solved']}/20 "
        f"| Slice={sc_7b_fast['slice_solved']}/16 Comp={sc_7b_fast['comp_solved']}/20"
    )

    promoted_local = (
        int(e2e_7b["fast"]["zero_shot_solved"]) >= 32
        and int(e2e_7b["fast"]["order_sensitivity_solved"]) >= 14
    )
    if promoted_local:
        CACHE_MODELS_DIR.mkdir(parents=True, exist_ok=True)
        (CACHE_MODELS_DIR / "direct_latent_decoder_7b_v1.safetensors").write_bytes(
            cand_7b_path.read_bytes()
        )

    payload = {
        "schema_version": 1,
        "arch": "qwen7b_scaling_v7",
        "source_model": args.model_name,
        "d_in": d_in,
        "layer_range": [layer_start, layer_end],
        "dataset": {
            "unique_prompts": len(all_prompts),
            "filtered_leaks": ds["filtered_leaks"],
            "val_rows": len(val_rows),
        },
        "sanity_checks": sanity,
        "runtime_7b_profile": {
            "full_active_mb_before_drop": round(full_active_mb, 2),
            "active_mb_after_drop_upper": round(after_drop_mb, 2),
            **rt_7b_stats,
        },
        "raw_7b_python_baseline": {
            "turn1": raw_7b_t1,
            "turn2_n4": raw_7b_t2_n4,
        },
        "direct_7b_stage1_base": {
            "training": train_info_base,
            "e2e": e2e_7b_base,
            "slice_comp_fast": sc_7b_base,
        },
        "direct_7b_stage2_kl_v3": {
            "training": train_info,
            "e2e": e2e_7b,
            "slice_comp_fast": sc_7b_fast,
        },
        "direct_7b_training": train_info,
        "direct_7b_e2e": e2e_7b,
        "direct_7b_slice_comp_fast": sc_7b_fast,
        "cached_7b_decoder": promoted_local,
        "scaling_comparison": {
            "qwen_0_5b_v250_bottleneck": {
                "zero_shot_fast": 20,
                "order_sensitivity": 11,
                "raw_python_t2": 20,
            },
            "qwen_1_5b_v600_direct_v3": {
                "zero_shot_fast": 32,
                "order_sensitivity": 14,
                "comp_zero_shot": 9,
                "slice_zero_shot": 4,
                "raw_python_t2": 24,
            },
            "qwen_7b_v700_direct": {
                "zero_shot_fast": e2e_7b["fast"]["zero_shot_solved"],
                "zero_shot_thorough": e2e_7b["thorough"]["zero_shot_solved"],
                "order_sensitivity_fast": e2e_7b["fast"]["order_sensitivity_solved"],
                "order_sensitivity_thorough": e2e_7b["thorough"]["order_sensitivity_solved"],
                "disambiguation_fast": e2e_7b["fast"]["disambiguation_solved"],
                "comp_zero_shot": sc_7b_fast["comp_solved"],
                "slice_zero_shot": sc_7b_fast["slice_solved"],
                "raw_python_t1": raw_7b_t1["zero_shot_solved"],
                "raw_python_t2": raw_7b_t2_n4["turn2_solved"],
            },
        },
        "total_seconds": round(time.perf_counter() - t_start, 2),
    }
    write_clean_json(args.out, payload)
    print(
        f"\nSaved Pillar 2 (7B scaling) results -> {args.out} ({time.perf_counter() - t_start:.1f}s)"
    )


if __name__ == "__main__":
    main()
