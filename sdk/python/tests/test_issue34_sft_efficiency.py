"""CPU-only verification tests for GitHub Issue #34 SFT efficiency (P0, P1a, P2)."""

from __future__ import annotations

import ast
import math
import py_compile
import sys
from pathlib import Path

import numpy as np
import pytest

REPO_ROOT = Path(__file__).resolve().parents[3]
MLX_DIR = REPO_ROOT / "mlx"
if str(MLX_DIR) not in sys.path:
    sys.path.insert(0, str(MLX_DIR))

from tools.packed_batch import (  # noqa: E402
    REQUIRED_MANIFEST_KEYS,
    audit_batch_shapes,
    block_causal_mask_2d,
    build_packed_batch_layout,
    probe_packed_attention_backend,
    summarize_historical_profile,
    validate_run_manifest,
    verify_packed_vs_dense_attention_parity,
)

RESULTS_4B = REPO_ROOT / "benchmarks" / "results" / "v94_4b_v5_sft_s101_results.json"
RESULTS_14B = REPO_ROOT / "benchmarks" / "results" / "v94_14b_v5_sft_results.json"
TRAINER_PY = REPO_ROOT / "mlx" / "train_v40_sft_cloud.py"
PACKED_MOD_PY = REPO_ROOT / "mlx" / "tools" / "packed_batch.py"


def test_historical_profile_4b_reproduces_issue34_numbers() -> None:
    summary = summarize_historical_profile(RESULTS_4B)
    assert summary["backbone"] == "Qwen/Qwen3-4B"
    assert summary["seed"] == 101
    assert summary["batch_size"] == 16
    assert summary["grad_accum"] == 2
    assert summary["wall_seconds"] == 941.15
    assert summary["cache_seconds"] == 92.18
    assert summary["train_seconds"] == 733.26
    assert summary["eval_seconds"] == 95.92
    assert summary["ckpt_upload_seconds"] == 2.75
    assert summary["train_fraction_pct"] == 77.91
    assert summary["useful_target_toks_per_sec"] == 1841.18
    assert summary["useful_positions"] == 6795407
    assert summary["allocated_positions"] == 12435916
    assert summary["padding_fraction_pct"] == 45.36
    assert summary["opt_step_ms_p50"] == 6.56
    assert summary["train_step_ms_p50"] == 283.358
    assert summary["opt_to_step_pct"] == 2.32
    assert summary["cost_status"] == "unavailable"
    assert summary["wall_cost_usd"] is None
    assert summary["train_cost_usd"] is None
    assert summary["cost_per_million_target_tokens_usd"] is None
    assert summary["train_cost_per_million_target_tokens_usd"] is None


def test_historical_profile_14b_reproduces_issue34_numbers() -> None:
    summary = summarize_historical_profile(RESULTS_14B)
    assert summary["backbone"] == "Qwen/Qwen3-14B"
    assert summary["seed"] == 44
    assert summary["batch_size"] == 8
    assert summary["grad_accum"] == 4
    assert summary["wall_seconds"] == 1990.85
    assert summary["cache_seconds"] == 208.61
    assert summary["train_seconds"] == 1615.32
    assert summary["eval_seconds"] == 125.91
    assert summary["ckpt_upload_seconds"] == 12.09
    assert summary["train_fraction_pct"] == 81.14
    assert summary["useful_target_toks_per_sec"] == 835.82
    assert summary["useful_positions"] == 6792326
    assert summary["allocated_positions"] == 11164434
    assert summary["padding_fraction_pct"] == 39.16
    assert summary["opt_step_ms_p50"] == 8.673
    assert summary["train_step_ms_p50"] == 625.113
    assert summary["opt_to_step_pct"] == 1.39
    assert summary["cost_status"] == "unavailable"
    assert summary["cost_per_million_target_tokens_usd"] is None


def test_historical_profile_cost_and_edge_cases() -> None:
    # Valid positive price produces exact deterministic cost per million target tokens
    priced = summarize_historical_profile(RESULTS_4B, hourly_price_usd=4.0)
    assert priced["cost_status"] == "ok"
    expected_wall_usd = (941.15 / 3600.0) * 4.0
    expected_per_m = expected_wall_usd / (1350061 / 1_000_000.0)
    assert math.isclose(priced["wall_cost_usd"], expected_wall_usd, rel_tol=1e-5)
    assert math.isclose(priced["cost_per_million_target_tokens_usd"], expected_per_m, rel_tol=1e-5)

    # Missing, zero, negative, or NaN price must never fabricate numbers
    for bad_price in (None, 0.0, -3.5, float("nan"), float("inf")):
        out = summarize_historical_profile(RESULTS_4B, hourly_price_usd=bad_price)
        assert out["cost_status"] == "unavailable"
        assert out["cost_per_million_target_tokens_usd"] is None
        assert out["wall_cost_usd"] is None

    # Zero qualified / non-ignored target tokens fails cost denominator cleanly
    zero_tok = summarize_historical_profile(
        {
            "wall_seconds": 120.0,
            "train_seconds": 90.0,
            "cache_seconds": 20.0,
            "eval_seconds": 10.0,
            "ckpt_upload_seconds": 0.0,
            "train_tokens": 0,
        },
        hourly_price_usd=3.6,
    )
    assert zero_tok["cost_status"] == "zero_target_tokens"
    assert zero_tok["cost_per_million_target_tokens_usd"] is None
    assert zero_tok["train_cost_per_million_target_tokens_usd"] is None
    assert math.isclose(zero_tok["wall_cost_usd"], 0.12, rel_tol=1e-6)


def test_run_manifest_completeness_and_invariants() -> None:
    good_manifest = {
        "git_sha": "ed91bd7c8c90259b7dd3b17451b961b80f5a6991",
        "gpu_name": "NVIDIA A100-SXM4-80GB",
        "gpu_vram_gb": 80.0,
        "cuda_version": "12.4",
        "torch_version": "2.7.0",
        "num_think_requested": 16,
        "num_think_resolved": 16,
        "max_prompt_len_requested": 256,
        "max_prompt_len_resolved": 256,
        "pinned_transfers": True,
        "pack_sequences": True,
        "packed_attention_backend": "block_causal_sdpa",
        "useful_positions_total": 1000,
        "allocated_positions_total": 1000,
        "padding_fraction": 0.0,
        "effective_updates": 25,
        "non_ignored_target_tokens": 420,
    }
    assert validate_run_manifest(good_manifest) == []

    # Missing key detected
    incomplete = dict(good_manifest)
    del incomplete["packed_attention_backend"]
    assert "missing:packed_attention_backend" in validate_run_manifest(incomplete)

    # Non-nullable field set to None detected
    null_bad = dict(good_manifest)
    null_bad["gpu_name"] = None
    assert "null:gpu_name" in validate_run_manifest(null_bad)

    # Useful > allocated invariant detected
    bad_pos = dict(good_manifest)
    bad_pos["useful_positions_total"] = 1200
    bad_pos["allocated_positions_total"] = 1000
    assert "invariant:useful_exceeds_allocated" in validate_run_manifest(bad_pos)


def test_audit_batch_shapes_proxies_and_truncations() -> None:
    pairs = [(32, 12), (180, 48), (270, 95), (64, 15), (140, 22), (24, 8)]
    audit_160 = audit_batch_shapes(
        pairs, batch_size=3, grad_accum=2, num_think=8, max_prompt_len=160, max_target_len=128
    )
    audit_256 = audit_batch_shapes(
        pairs, batch_size=3, grad_accum=2, num_think=16, max_prompt_len=256, max_target_len=128
    )
    assert audit_160["prompt_truncations"] == 2
    assert audit_256["prompt_truncations"] == 1
    assert audit_160["packed_padding_fraction"] == 0.0
    assert 0.0 < audit_160["dense_padding_fraction"] < 1.0
    assert audit_160["packed_attention_cells_proxy"] < audit_160["dense_attention_cells_proxy"]
    assert audit_160["effective_updates"] == 1


@pytest.mark.parametrize(
    ("prompt_lens", "target_lens", "num_think"),
    [
        ([17], [9], 8),
        ([12, 160, 45, 7], [5, 88, 21, 1], 8),
        ([256, 19, 112], [64, 3, 41], 16),
        ([160, 256], [128, 12], 16),
        ([8, 15, 23], [4, 7, 11], 0),
    ],
)
def test_build_packed_batch_layout_invariants(
    prompt_lens: list[int], target_lens: list[int], num_think: int
) -> None:
    layout = build_packed_batch_layout(prompt_lens, target_lens, num_think=num_think)
    bsz = len(prompt_lens)
    assert layout.cu_seqlens.dtype == np.int32
    assert layout.position_ids.dtype == np.int32
    assert layout.target_gather_indices.dtype == np.int32
    assert layout.cu_seqlens.shape == (bsz + 1,)
    assert int(layout.cu_seqlens[0]) == 0
    assert int(layout.cu_seqlens[-1]) == layout.total_tokens

    expected_lens = [lp + 1 + num_think + lw for lp, lw in zip(prompt_lens, target_lens)]
    assert layout.seq_lens.tolist() == expected_lens
    assert layout.max_seqlen == max(expected_lens)
    assert layout.total_tokens == sum(expected_lens)

    # Row-relative position_ids restart at 0 for each sequence
    expected_pos = np.concatenate([np.arange(t, dtype=np.int32) for t in expected_lens])
    assert np.array_equal(layout.position_ids, expected_pos)

    # Target gather indices point exactly to shifted program inputs for each sequence
    expected_gather: list[int] = []
    expected_sample_ids: list[int] = []
    for i, (lp, lw) in enumerate(zip(prompt_lens, target_lens)):
        start = int(layout.cu_seqlens[i])
        w_start = start + lp + 1 + num_think
        expected_gather.extend(range(w_start, w_start + lw))
        expected_sample_ids.extend([i] * lw)
    assert layout.target_gather_indices.tolist() == expected_gather
    assert layout.target_sample_ids.tolist() == expected_sample_ids

    # Block-causal mask has zero cross-request attention and strict intra-request causality
    mask = block_causal_mask_2d(layout.cu_seqlens)
    assert mask.shape == (layout.total_tokens, layout.total_tokens)
    assert mask.dtype == np.bool_
    assert np.all(np.diag(mask))
    cross = layout.sample_ids[:, None] != layout.sample_ids[None, :]
    assert not np.any(mask[cross])
    for i in range(bsz):
        s, e = int(layout.cu_seqlens[i]), int(layout.cu_seqlens[i + 1])
        sub = mask[s:e, s:e]
        assert np.array_equal(sub, np.tril(np.ones((e - s, e - s), dtype=bool)))


def test_build_packed_batch_layout_validation_errors() -> None:
    with pytest.raises(ValueError):
        build_packed_batch_layout([], [], num_think=8)
    with pytest.raises(ValueError):
        build_packed_batch_layout([10, 12], [5], num_think=8)
    with pytest.raises(ValueError):
        build_packed_batch_layout([0], [5], num_think=8)
    with pytest.raises(ValueError):
        build_packed_batch_layout([10], [0], num_think=8)
    with pytest.raises(ValueError):
        build_packed_batch_layout([10], [5], num_think=-1)


@pytest.mark.parametrize(
    ("prompt_lens", "target_lens", "num_think", "dtype", "tol"),
    [
        ([15], [7], 8, np.float64, 1e-12),
        ([11, 47, 5, 29], [4, 19, 2, 13], 8, np.float64, 1e-12),
        ([29, 5, 47, 11], [13, 2, 19, 4], 8, np.float64, 1e-12),
        ([16, 63, 9], [8, 25, 3], 16, np.float64, 1e-12),
        ([160, 19], [24, 5], 8, np.float32, 1e-6),
        ([256, 21], [18, 7], 16, np.float32, 1e-6),
    ],
)
def test_packed_vs_dense_attention_parity_and_perturbation_invariance(
    prompt_lens: list[int],
    target_lens: list[int],
    num_think: int,
    dtype: type[np.floating],
    tol: float,
) -> None:
    report = verify_packed_vs_dense_attention_parity(
        prompt_lens,
        target_lens,
        num_think=num_think,
        d_model=24,
        n_heads=4,
        n_kv_heads=2,
        head_dim=6,
        seed=17,
        dtype=dtype,
    )
    assert report["position_ids_match"] is True
    assert report["cross_request_attention_leakage"] == 0.0
    assert report["max_abs_diff"] < tol, f"parity drift too large: {report}"
    if len(prompt_lens) >= 2:
        assert report["perturbation_forward_max_diff"] == 0.0
        assert report["perturbation_grad_max_diff"] == 0.0


def test_packed_permutation_invariance_per_sequence() -> None:
    """Permuting batch order must preserve packed target outputs per sequence."""
    prompt_lens = [14, 37, 9]
    target_lens = [6, 15, 3]
    perm = [2, 0, 1]

    # Verify each individual sample matches its singleton packed/dense output regardless of peers
    r_orig = verify_packed_vs_dense_attention_parity(
        prompt_lens, target_lens, num_think=16, seed=42, dtype=np.float64
    )
    r_perm = verify_packed_vs_dense_attention_parity(
        [prompt_lens[i] for i in perm],
        [target_lens[i] for i in perm],
        num_think=16,
        seed=42,
        dtype=np.float64,
    )
    assert r_orig["max_abs_diff"] < 1e-12
    assert r_perm["max_abs_diff"] < 1e-12
    assert r_orig["total_tokens"] == r_perm["total_tokens"]
    assert r_orig["perturbation_forward_max_diff"] == 0.0
    assert r_perm["perturbation_forward_max_diff"] == 0.0


def test_probe_packed_attention_backend_cpu_safe() -> None:
    probe = probe_packed_attention_backend("cpu")
    assert set(probe.keys()) >= {
        "torch_available",
        "varlen_available",
        "block_causal_sdpa_available",
        "selected_backend",
        "reason",
    }
    if not probe["torch_available"]:
        assert probe["selected_backend"] == "unavailable"
    else:
        assert probe["selected_backend"] == "block_causal_sdpa"


def test_trainer_py_compile_sync_free_loop_and_manifest_wiring() -> None:
    py_compile.compile(str(TRAINER_PY), doraise=True)
    py_compile.compile(str(PACKED_MOD_PY), doraise=True)

    src = TRAINER_PY.read_text(encoding="utf-8")
    tree = ast.parse(src, filename=str(TRAINER_PY))

    # 1. Verify no .item() calls exist inside the inner microbatch loop
    mb_loops = [
        node
        for node in ast.walk(tree)
        if isinstance(node, ast.For)
        and isinstance(node.iter, ast.Call)
        and isinstance(node.iter.func, ast.Name)
        and node.iter.func.id == "enumerate"
        and node.iter.args
        and isinstance(node.iter.args[0], ast.Name)
        and node.iter.args[0].id == "microbatches"
    ]
    assert len(mb_loops) == 1, "expected exactly one microbatch training loop"
    inner_item_calls = [
        node
        for node in ast.walk(mb_loops[0])
        if isinstance(node, ast.Call)
        and isinstance(node.func, ast.Attribute)
        and node.func.attr == "item"
    ]
    assert not inner_item_calls, "found per-microbatch .item() sync stall inside training loop"

    # 2. Verify epoch-level on-device scalar accumulator and CLI flags exist
    assert "ep_loss_t = torch.zeros((), device=device, dtype=torch.float32)" in src
    assert "ep_loss_t.add_(" in src
    assert 'parser.add_argument("--pinned-transfers", action="store_true")' in src
    assert 'parser.add_argument("--pack-sequences", action="store_true")' in src
    assert "forward_batch_packed" in src

    # 3. Verify explicit requested/resolved metadata and all run_manifest keys are wired
    for key in (
        "num_think_tokens_requested",
        "num_think_tokens_resolved",
        "max_prompt_len_requested",
        "max_prompt_len_resolved",
        "run_manifest",
        *REQUIRED_MANIFEST_KEYS,
    ):
        assert f'"{key}"' in src, f"missing expected JSON/manifest key in trainer: {key}"


def test_new_issue34_files_hygiene() -> None:
    host_prefix = "/" + "Users/"
    priv_a = "vectorcompiler-" + "v13"
    priv_b = "vectorcompiler-data-" + "v13"
    for path in (PACKED_MOD_PY, Path(__file__).resolve()):
        raw = path.read_text(encoding="utf-8")
        assert host_prefix not in raw, f"host path leak in {path}"
        assert priv_a not in raw, f"private repo leak in {path}"
        assert priv_b not in raw, f"private dataset leak in {path}"
