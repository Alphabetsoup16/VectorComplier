"""Packed BF16 sequence layout, historical profile reproducer, and parity verifier.

Pure Python + NumPy at module import time (no mandatory ``torch`` import at top level)
so CPU unit tests run cleanly in minimal environments without PyTorch installed.
PyTorch capability probing is performed lazily inside :func:`probe_packed_attention_backend`.
"""

from __future__ import annotations

import inspect
import json
import math
import random
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np

REQUIRED_MANIFEST_KEYS: tuple[str, ...] = (
    "git_sha",
    "gpu_name",
    "gpu_vram_gb",
    "cuda_version",
    "torch_version",
    "num_think_requested",
    "num_think_resolved",
    "max_prompt_len_requested",
    "max_prompt_len_resolved",
    "pinned_transfers",
    "pack_sequences",
    "packed_attention_backend",
    "useful_positions_total",
    "allocated_positions_total",
    "padding_fraction",
    "effective_updates",
    "non_ignored_target_tokens",
)

_NULLABLE_MANIFEST_KEYS: frozenset[str] = frozenset({"git_sha", "cuda_version", "padding_fraction"})


def validate_run_manifest(manifest: dict[str, Any]) -> list[str]:
    """Return missing or invalid field descriptions for a training ``run_manifest``."""
    errors: list[str] = []
    for key in REQUIRED_MANIFEST_KEYS:
        if key not in manifest:
            errors.append(f"missing:{key}")
            continue
        val = manifest[key]
        if val is None and key not in _NULLABLE_MANIFEST_KEYS:
            errors.append(f"null:{key}")
    for key in (
        "num_think_requested",
        "num_think_resolved",
        "max_prompt_len_requested",
        "max_prompt_len_resolved",
        "useful_positions_total",
        "allocated_positions_total",
        "effective_updates",
        "non_ignored_target_tokens",
    ):
        val = manifest.get(key)
        if isinstance(val, bool) or not isinstance(val, int) or val < 0:
            errors.append(f"invalid_int:{key}")
    useful = manifest.get("useful_positions_total")
    allocated = manifest.get("allocated_positions_total")
    if (
        isinstance(useful, int)
        and not isinstance(useful, bool)
        and isinstance(allocated, int)
        and not isinstance(allocated, bool)
        and allocated > 0
        and useful > allocated
    ):
        errors.append("invariant:useful_exceeds_allocated")
    return errors


def _as_optional_float(value: Any) -> float | None:
    if value is None or isinstance(value, bool):
        return None
    try:
        out = float(value)
    except (TypeError, ValueError):
        return None
    return out if math.isfinite(out) else None


def _as_optional_int(value: Any) -> int | None:
    if value is None or isinstance(value, bool):
        return None
    try:
        return int(value)
    except (TypeError, ValueError):
        return None


def summarize_historical_profile(
    source: Path | str | dict[str, Any],
    *,
    hourly_price_usd: float | None = None,
) -> dict[str, Any]:
    """Deterministically recompute timing, padding, step ratio, and cost metrics.

    Accepts either a path to a committed benchmark results JSON (such as
    ``benchmarks/results/v94_4b_v5_sft_s101_results.json``) or an in-memory dict.
    Never fabricates cost numbers: if ``hourly_price_usd`` is absent or non-positive,
    cost fields are ``None`` and ``cost_status`` is ``"unavailable"``. If non-ignored
    target tokens are zero, per-token cost fields are ``None`` and ``cost_status`` is
    ``"zero_target_tokens"``.
    """
    if isinstance(source, dict):
        data = source
        source_name = str(source.get("source_name") or "<dict>")
    else:
        path = Path(source)
        data = json.loads(path.read_text(encoding="utf-8"))
        source_name = path.name

    prof_raw = data.get("profile")
    prof: dict[str, Any] = prof_raw if isinstance(prof_raw, dict) else {}

    wall_s = _as_optional_float(data.get("wall_seconds"))
    cache_s = _as_optional_float(
        data.get("cache_seconds")
        if data.get("cache_seconds") is not None
        else prof.get("cache_seconds")
    )
    train_s = _as_optional_float(
        data.get("train_seconds")
        if data.get("train_seconds") is not None
        else prof.get("train_seconds")
    )
    eval_s = _as_optional_float(
        data.get("eval_seconds")
        if data.get("eval_seconds") is not None
        else prof.get("eval_seconds")
    )
    upload_s = _as_optional_float(
        data.get("ckpt_upload_seconds")
        if data.get("ckpt_upload_seconds") is not None
        else prof.get("ckpt_upload_seconds")
    )

    other_s: float | None = None
    if wall_s is not None and all(v is not None for v in (cache_s, train_s, eval_s, upload_s)):
        assert (
            cache_s is not None
            and train_s is not None
            and eval_s is not None
            and upload_s is not None
        )
        other_s = round(wall_s - (cache_s + train_s + eval_s + upload_s), 2)

    train_fraction: float | None = None
    train_fraction_pct: float | None = None
    if wall_s is not None and wall_s > 0.0 and train_s is not None and train_s >= 0.0:
        train_fraction = round(train_s / wall_s, 6)
        train_fraction_pct = round(100.0 * (train_s / wall_s), 2)

    train_tokens = _as_optional_int(data.get("train_tokens"))
    train_rows = _as_optional_int(data.get("train_rows"))
    optimizer_steps = _as_optional_int(data.get("optimizer_steps"))

    useful_target_toks_per_sec: float | None = None
    if train_tokens is not None and train_s is not None and train_s > 0.0:
        useful_target_toks_per_sec = round(float(train_tokens) / train_s, 2)

    useful_positions = _as_optional_int(prof.get("useful_positions"))
    allocated_positions = _as_optional_int(
        prof.get("allocated_positions")
        if prof.get("allocated_positions") is not None
        else prof.get("padded_positions")
    )
    padding_fraction: float | None = None
    padding_fraction_pct: float | None = None
    if (
        useful_positions is not None
        and allocated_positions is not None
        and allocated_positions > 0
        and 0 <= useful_positions <= allocated_positions
    ):
        raw_pad = 1.0 - float(useful_positions) / float(allocated_positions)
        padding_fraction = round(raw_pad, 5)
        padding_fraction_pct = round(100.0 * raw_pad, 2)

    opt_step_ms_p50 = _as_optional_float(prof.get("opt_step_ms_p50"))
    train_step_ms_p50 = _as_optional_float(prof.get("train_step_ms_p50"))
    opt_to_step_ratio: float | None = None
    opt_to_step_pct: float | None = None
    if (
        opt_step_ms_p50 is not None
        and train_step_ms_p50 is not None
        and train_step_ms_p50 > 0.0
        and opt_step_ms_p50 >= 0.0
    ):
        raw_ratio = opt_step_ms_p50 / train_step_ms_p50
        opt_to_step_ratio = round(raw_ratio, 5)
        opt_to_step_pct = round(100.0 * raw_ratio, 2)

    resolved_price = (
        _as_optional_float(hourly_price_usd)
        if hourly_price_usd is not None
        else _as_optional_float(data.get("hourly_price_usd"))
    )

    wall_cost_usd: float | None = None
    train_cost_usd: float | None = None
    cost_per_million_target_tokens_usd: float | None = None
    train_cost_per_million_target_tokens_usd: float | None = None
    if resolved_price is None or resolved_price <= 0.0:
        cost_status = "unavailable"
        resolved_price = None
    else:
        if wall_s is not None and wall_s >= 0.0:
            wall_cost_usd = round((wall_s / 3600.0) * resolved_price, 6)
        if train_s is not None and train_s >= 0.0:
            train_cost_usd = round((train_s / 3600.0) * resolved_price, 6)
        if train_tokens is None or train_tokens <= 0:
            cost_status = "zero_target_tokens"
        else:
            millions = float(train_tokens) / 1_000_000.0
            if wall_cost_usd is not None and wall_s is not None:
                cost_per_million_target_tokens_usd = round(
                    ((wall_s / 3600.0) * resolved_price) / millions, 6
                )
            if train_cost_usd is not None and train_s is not None:
                train_cost_per_million_target_tokens_usd = round(
                    ((train_s / 3600.0) * resolved_price) / millions, 6
                )
            cost_status = "ok"

    return {
        "source": source_name,
        "backbone": data.get("backbone"),
        "seed": _as_optional_int(data.get("seed")),
        "epochs": _as_optional_int(data.get("epochs")),
        "batch_size": _as_optional_int(data.get("batch_size")),
        "grad_accum": _as_optional_int(data.get("grad_accum")),
        "length_bucket_mode": data.get("length_bucket_mode"),
        "wall_seconds": wall_s,
        "cache_seconds": cache_s,
        "train_seconds": train_s,
        "eval_seconds": eval_s,
        "ckpt_upload_seconds": upload_s,
        "other_seconds": other_s,
        "train_fraction": train_fraction,
        "train_fraction_pct": train_fraction_pct,
        "train_rows": train_rows,
        "train_tokens": train_tokens,
        "optimizer_steps": optimizer_steps,
        "useful_target_toks_per_sec": useful_target_toks_per_sec,
        "useful_positions": useful_positions,
        "allocated_positions": allocated_positions,
        "padding_fraction": padding_fraction,
        "padding_fraction_pct": padding_fraction_pct,
        "opt_step_ms_p50": opt_step_ms_p50,
        "train_step_ms_p50": train_step_ms_p50,
        "opt_to_step_ratio": opt_to_step_ratio,
        "opt_to_step_pct": opt_to_step_pct,
        "hourly_price_usd": resolved_price,
        "cost_status": cost_status,
        "wall_cost_usd": wall_cost_usd,
        "train_cost_usd": train_cost_usd,
        "cost_per_million_target_tokens_usd": cost_per_million_target_tokens_usd,
        "train_cost_per_million_target_tokens_usd": train_cost_per_million_target_tokens_usd,
    }


def _length_summary(values: Sequence[int]) -> dict[str, float | int]:
    arr = np.asarray(values, dtype=np.int64)
    return {
        "min": int(np.min(arr)),
        "p50": round(float(np.percentile(arr, 50)), 2),
        "p95": round(float(np.percentile(arr, 95)), 2),
        "max": int(np.max(arr)),
        "mean": round(float(np.mean(arr)), 2),
    }


def audit_batch_shapes(
    length_pairs: Sequence[tuple[int, int] | Sequence[int]],
    *,
    batch_size: int = 16,
    grad_accum: int = 2,
    num_think: int = 8,
    max_prompt_len: int | None = None,
    max_target_len: int | None = None,
    seed: int = 42,
) -> dict[str, Any]:
    """Audit sequence-length distributions, dense padding waste, and packed work proxies.

    Separates linear token work (``sum(T)``) from the quadratic attention cell proxy
    (``sum(T^2)``) and never equates either proxy directly to GPU seconds.
    """
    if not length_pairs:
        raise ValueError("length_pairs must be non-empty")
    if batch_size < 1 or grad_accum < 1 or num_think < 0:
        raise ValueError("invalid batch_size, grad_accum, or num_think")

    prompts: list[int] = []
    targets: list[int] = []
    prompt_truncs = 0
    target_truncs = 0
    for pair in length_pairs:
        if len(pair) != 2:
            raise ValueError("each entry must be a (prompt_len, target_len) pair")
        p_raw, w_raw = int(pair[0]), int(pair[1])
        if p_raw < 1 or w_raw < 1:
            raise ValueError("prompt_len and target_len must be >= 1")
        if max_prompt_len is not None and p_raw > max_prompt_len:
            prompt_truncs += 1
            p_raw = max_prompt_len
        if max_target_len is not None and w_raw > max_target_len:
            target_truncs += 1
            w_raw = max_target_len
        prompts.append(p_raw)
        targets.append(w_raw)

    order = list(range(len(prompts)))
    random.Random(seed).shuffle(order)

    dense_positions = 0
    dense_attn_cells = 0
    useful_positions = 0
    packed_attn_cells = 0
    for bi in range(0, len(order), batch_size):
        chunk = order[bi : bi + batch_size]
        max_p = max(prompts[i] for i in chunk)
        max_w = max(targets[i] for i in chunk)
        t_dense = max_p + 1 + num_think + max_w
        dense_positions += len(chunk) * t_dense
        dense_attn_cells += len(chunk) * (t_dense * t_dense)
        for i in chunk:
            t_i = prompts[i] + 1 + num_think + targets[i]
            useful_positions += t_i
            packed_attn_cells += t_i * t_i

    pad_frac = 1.0 - float(useful_positions) / float(dense_positions)
    attn_reduction = 1.0 - float(packed_attn_cells) / float(dense_attn_cells)
    return {
        "rows": len(prompts),
        "batch_size": batch_size,
        "grad_accum": grad_accum,
        "num_think": num_think,
        "effective_updates": math.ceil(len(prompts) / (batch_size * grad_accum)),
        "prompt_len_stats": _length_summary(prompts),
        "target_len_stats": _length_summary(targets),
        "prompt_truncations": prompt_truncs,
        "target_truncations": target_truncs,
        "useful_positions": useful_positions,
        "dense_allocated_positions": dense_positions,
        "dense_padding_fraction": round(pad_frac, 5),
        "packed_allocated_positions": useful_positions,
        "packed_padding_fraction": 0.0,
        "dense_attention_cells_proxy": dense_attn_cells,
        "packed_attention_cells_proxy": packed_attn_cells,
        "attention_cells_reduction_fraction": round(attn_reduction, 5),
    }


@dataclass(frozen=True)
class PackedBatchLayout:
    """Exact index and offset plan for a packed microbatch.

    Each sequence ``i`` is laid out contiguously as::

        [valid_prompt (L_p) | sig (1) | think (num_think) | shifted_program_inputs (L_w)]

    with total length ``T_i = L_p + 1 + num_think + L_w``.
    """

    cu_seqlens: np.ndarray
    seq_lens: np.ndarray
    position_ids: np.ndarray
    sample_ids: np.ndarray
    max_seqlen: int
    total_tokens: int
    target_gather_indices: np.ndarray
    target_sample_ids: np.ndarray
    prompt_lens: tuple[int, ...]
    target_lens: tuple[int, ...]
    num_think: int


def build_packed_batch_layout(
    prompt_lens: Sequence[int],
    target_lens: Sequence[int],
    num_think: int = 8,
) -> PackedBatchLayout:
    """Build packed sequence offsets, row-relative positions, and target gather indices."""
    if len(prompt_lens) != len(target_lens):
        raise ValueError("prompt_lens and target_lens must have the same length")
    if len(prompt_lens) == 0:
        raise ValueError("batch must contain at least one sequence")
    if num_think < 0:
        raise ValueError("num_think must be >= 0")

    p_tuple = tuple(int(x) for x in prompt_lens)
    w_tuple = tuple(int(x) for x in target_lens)
    for idx, (lp, lw) in enumerate(zip(p_tuple, w_tuple)):
        if lp < 1:
            raise ValueError(f"prompt_lens[{idx}] must be >= 1, got {lp}")
        if lw < 1:
            raise ValueError(f"target_lens[{idx}] must be >= 1, got {lw}")

    bsz = len(p_tuple)
    seq_lens = np.empty((bsz,), dtype=np.int32)
    cu_seqlens = np.empty((bsz + 1,), dtype=np.int32)
    cu_seqlens[0] = 0
    for i in range(bsz):
        t_i = p_tuple[i] + 1 + num_think + w_tuple[i]
        seq_lens[i] = t_i
        cu_seqlens[i + 1] = cu_seqlens[i] + t_i

    total_tokens = int(cu_seqlens[-1])
    max_seqlen = int(np.max(seq_lens))
    position_ids = np.empty((total_tokens,), dtype=np.int32)
    sample_ids = np.empty((total_tokens,), dtype=np.int32)

    total_targets = sum(w_tuple)
    target_gather_indices = np.empty((total_targets,), dtype=np.int32)
    target_sample_ids = np.empty((total_targets,), dtype=np.int32)

    tgt_cursor = 0
    for i in range(bsz):
        start = int(cu_seqlens[i])
        end = int(cu_seqlens[i + 1])
        t_i = end - start
        position_ids[start:end] = np.arange(t_i, dtype=np.int32)
        sample_ids[start:end] = i

        w_start = start + p_tuple[i] + 1 + num_think
        w_len = w_tuple[i]
        target_gather_indices[tgt_cursor : tgt_cursor + w_len] = np.arange(
            w_start, w_start + w_len, dtype=np.int32
        )
        target_sample_ids[tgt_cursor : tgt_cursor + w_len] = i
        tgt_cursor += w_len

    return PackedBatchLayout(
        cu_seqlens=cu_seqlens,
        seq_lens=seq_lens,
        position_ids=position_ids,
        sample_ids=sample_ids,
        max_seqlen=max_seqlen,
        total_tokens=total_tokens,
        target_gather_indices=target_gather_indices,
        target_sample_ids=target_sample_ids,
        prompt_lens=p_tuple,
        target_lens=w_tuple,
        num_think=int(num_think),
    )


def block_causal_mask_2d(cu_seqlens: np.ndarray | Sequence[int]) -> np.ndarray:
    """Build a 2D boolean block-causal attention mask ``[total_tokens, total_tokens]``.

    Position ``q`` in sample ``i`` attends to key ``k`` iff ``k`` is in the same sample
    ``i`` and ``k <= q``. Guarantees zero cross-request attention leakage.
    """
    cu = np.asarray(cu_seqlens, dtype=np.int64)
    if cu.ndim != 1 or cu.shape[0] < 2 or cu[0] != 0:
        raise ValueError("cu_seqlens must be a 1D array starting at 0 with length >= 2")
    if np.any(np.diff(cu) <= 0):
        raise ValueError("cu_seqlens must be strictly increasing")
    total_tokens = int(cu[-1])
    sample_ids = np.empty((total_tokens,), dtype=np.int32)
    for i in range(cu.shape[0] - 1):
        sample_ids[int(cu[i]) : int(cu[i + 1])] = i
    idx = np.arange(total_tokens, dtype=np.int32)
    same_sample = sample_ids[:, None] == sample_ids[None, :]
    causal = idx[None, :] <= idx[:, None]
    mask: np.ndarray = np.logical_and(same_sample, causal)
    return mask


def _np_rotate_half(x: np.ndarray) -> np.ndarray:
    half = x.shape[-1] // 2
    return np.concatenate([-x[..., half:], x[..., :half]], axis=-1)


def _np_rope_cos_sin(
    positions: np.ndarray, head_dim: int, *, theta: float = 1_000_000.0, dtype: Any = np.float64
) -> tuple[np.ndarray, np.ndarray]:
    inv_freq = 1.0 / (theta ** (np.arange(0, head_dim, 2, dtype=np.float64) / float(head_dim)))
    freqs = positions[..., None].astype(np.float64) * inv_freq
    emb = np.concatenate([freqs, freqs], axis=-1)
    return np.cos(emb).astype(dtype), np.sin(emb).astype(dtype)


def _np_sdpa_forward_backward(
    q: np.ndarray,
    k: np.ndarray,
    v: np.ndarray,
    allow_mask: np.ndarray,
    grad_out: np.ndarray | None = None,
) -> tuple[np.ndarray, np.ndarray, tuple[np.ndarray, np.ndarray, np.ndarray] | None]:
    """Reference SDPA forward (and optional analytical backward) in NumPy.

    Shapes:
      q, k, v: ``(..., H, T, D)``
      allow_mask: boolean broadcastable to ``(..., H, T, T)``
    """
    head_dim = q.shape[-1]
    scale = 1.0 / math.sqrt(float(head_dim))
    scores = np.matmul(q, np.swapaxes(k, -1, -2)) * scale
    neg_inf = np.array(-1e9 if q.dtype == np.float32 else -1e30, dtype=q.dtype)
    masked = np.where(allow_mask, scores, neg_inf)
    shifted = masked - np.max(masked, axis=-1, keepdims=True)
    exp_s = np.where(allow_mask, np.exp(shifted), np.zeros_like(shifted))
    probs = exp_s / np.sum(exp_s, axis=-1, keepdims=True)
    out = np.matmul(probs, v)

    grads: tuple[np.ndarray, np.ndarray, np.ndarray] | None = None
    if grad_out is not None:
        dv = np.matmul(np.swapaxes(probs, -1, -2), grad_out)
        dp = np.matmul(grad_out, np.swapaxes(v, -1, -2))
        dot = np.sum(probs * dp, axis=-1, keepdims=True)
        ds = probs * (dp - dot)
        dq = np.matmul(ds, k) * scale
        dk = np.matmul(np.swapaxes(ds, -1, -2), q) * scale
        grads = (dq, dk, dv)
    return out, probs, grads


def verify_packed_vs_dense_attention_parity(
    prompt_lens: Sequence[int],
    target_lens: Sequence[int],
    *,
    num_think: int = 8,
    d_model: int = 32,
    n_heads: int = 4,
    n_kv_heads: int = 2,
    head_dim: int = 8,
    seed: int = 0,
    dtype: Any = np.float64,
    perturb_index: int = 1,
    perturb_scale: float = 5.0,
) -> dict[str, Any]:
    """Pure-NumPy verifier comparing dense left-padded SDPA vs packed block-causal SDPA.

    Checks:
      1. Exact row-relative RoPE position parity between dense left-padded and packed layouts.
      2. Numerical parity of valid target attention outputs (including GQA KV-head repeat).
      3. Zero cross-request attention weight leakage.
      4. Perturbation invariance (both forward outputs and analytical ``dQ/dK/dV`` gradients
         on unperturbed rows change by ``0.0`` when another sequence is perturbed).
    """
    if n_heads % n_kv_heads != 0 or head_dim % 2 != 0:
        raise ValueError("n_heads must be a multiple of n_kv_heads and head_dim must be even")
    layout = build_packed_batch_layout(prompt_lens, target_lens, num_think=num_think)
    bsz = len(layout.prompt_lens)
    max_p = max(layout.prompt_lens)
    max_w = max(layout.target_lens)
    n_rep = n_heads // n_kv_heads

    rng = np.random.default_rng(seed)
    wq = (rng.standard_normal((d_model, n_heads * head_dim)) * 0.1).astype(dtype)
    wk = (rng.standard_normal((d_model, n_kv_heads * head_dim)) * 0.1).astype(dtype)
    wv = (rng.standard_normal((d_model, n_kv_heads * head_dim)) * 0.1).astype(dtype)
    wo = (rng.standard_normal((n_heads * head_dim, d_model)) * 0.1).astype(dtype)

    prompts = [rng.standard_normal((lp, d_model)).astype(dtype) for lp in layout.prompt_lens]
    sigs = [rng.standard_normal((1, d_model)).astype(dtype) for _ in range(bsz)]
    think = (
        rng.standard_normal((num_think, d_model)).astype(dtype)
        if num_think > 0
        else np.zeros((0, d_model), dtype=dtype)
    )
    winps = [rng.standard_normal((lw, d_model)).astype(dtype) for lw in layout.target_lens]

    # --- Dense left-padded prompt + right-padded program inputs (exact trainer semantics) ---
    tail_len = 1 + num_think + max_w
    t_dense = max_p + tail_len
    x_dense = np.zeros((bsz, t_dense, d_model), dtype=dtype)
    valid_p = np.zeros((bsz, max_p), dtype=bool)
    for i in range(bsz):
        lp = layout.prompt_lens[i]
        lw = layout.target_lens[i]
        x_dense[i, max_p - lp : max_p] = prompts[i]
        valid_p[i, max_p - lp :] = True
        x_dense[i, max_p : max_p + 1] = sigs[i]
        if num_think > 0:
            x_dense[i, max_p + 1 : max_p + 1 + num_think] = think
        x_dense[i, max_p + 1 + num_think : max_p + 1 + num_think + lw] = winps[i]

    valid_k = np.concatenate([valid_p, np.ones((bsz, tail_len), dtype=bool)], axis=1)
    ar = np.arange(t_dense)
    causal_dense = ar[None, :] <= ar[:, None]
    allow_dense = (causal_dense[None, :, :] & valid_k[:, None, :]) | np.eye(t_dense, dtype=bool)[
        None, :, :
    ]
    pos_dense = np.maximum(np.cumsum(valid_k.astype(np.int32), axis=1) - 1, 0)

    # Check row-relative positions match between dense valid tokens and packed layout
    dense_valid_positions: list[np.ndarray] = []
    for i in range(bsz):
        lp = layout.prompt_lens[i]
        lw = layout.target_lens[i]
        p_pos = pos_dense[i, max_p - lp : max_p + 1 + num_think + lw]
        dense_valid_positions.append(p_pos)
    pos_match = bool(np.array_equal(np.concatenate(dense_valid_positions), layout.position_ids))

    cos_d, sin_d = _np_rope_cos_sin(pos_dense, head_dim, dtype=dtype)
    cos_d = cos_d[:, None, :, :]
    sin_d = sin_d[:, None, :, :]

    qd = (x_dense @ wq).reshape(bsz, t_dense, n_heads, head_dim).transpose(0, 2, 1, 3)
    kd = (x_dense @ wk).reshape(bsz, t_dense, n_kv_heads, head_dim).transpose(0, 2, 1, 3)
    vd = (x_dense @ wv).reshape(bsz, t_dense, n_kv_heads, head_dim).transpose(0, 2, 1, 3)
    qd = (qd * cos_d) + (_np_rotate_half(qd) * sin_d)
    kd = (kd * cos_d) + (_np_rotate_half(kd) * sin_d)
    kd_rep = np.repeat(kd, n_rep, axis=1)
    vd_rep = np.repeat(vd, n_rep, axis=1)
    att_d, _, _ = _np_sdpa_forward_backward(qd, kd_rep, vd_rep, allow_dense[:, None, :, :])
    out_d = att_d.transpose(0, 2, 1, 3).reshape(bsz, t_dense, n_heads * head_dim) @ wo

    dense_targets_list = [
        out_d[i, max_p + 1 + num_think : max_p + 1 + num_think + layout.target_lens[i]]
        for i in range(bsz)
    ]
    dense_targets = np.concatenate(dense_targets_list, axis=0)

    # --- Packed block-causal path ---
    mask_2d = block_causal_mask_2d(layout.cu_seqlens)
    cos_p, sin_p = _np_rope_cos_sin(layout.position_ids, head_dim, dtype=dtype)
    cos_p = cos_p[None, :, :]
    sin_p = sin_p[None, :, :]

    def _run_packed(
        p_list: list[np.ndarray],
        w_list: list[np.ndarray],
        grad_att: np.ndarray | None = None,
    ) -> tuple[np.ndarray, np.ndarray, tuple[np.ndarray, np.ndarray, np.ndarray] | None]:
        parts: list[np.ndarray] = []
        for i in range(bsz):
            parts.append(p_list[i])
            parts.append(sigs[i])
            if num_think > 0:
                parts.append(think)
            parts.append(w_list[i])
        x_pack = np.concatenate(parts, axis=0)
        t_tot = x_pack.shape[0]
        qp = (x_pack @ wq).reshape(t_tot, n_heads, head_dim).transpose(1, 0, 2)
        kp = (x_pack @ wk).reshape(t_tot, n_kv_heads, head_dim).transpose(1, 0, 2)
        vp = (x_pack @ wv).reshape(t_tot, n_kv_heads, head_dim).transpose(1, 0, 2)
        qp = (qp * cos_p) + (_np_rotate_half(qp) * sin_p)
        kp = (kp * cos_p) + (_np_rotate_half(kp) * sin_p)
        kp_rep = np.repeat(kp, n_rep, axis=0)
        vp_rep = np.repeat(vp, n_rep, axis=0)
        att_p, probs_p, grads_p = _np_sdpa_forward_backward(
            qp, kp_rep, vp_rep, mask_2d[None, :, :], grad_out=grad_att
        )
        out_p = att_p.transpose(1, 0, 2).reshape(t_tot, n_heads * head_dim) @ wo
        return out_p, probs_p, grads_p

    grad_att_probe = rng.standard_normal((n_heads, layout.total_tokens, head_dim)).astype(dtype)
    out_packed, probs_packed, grads_packed = _run_packed(prompts, winps, grad_att=grad_att_probe)
    packed_targets = out_packed[layout.target_gather_indices]

    diff = np.abs(packed_targets - dense_targets)
    max_abs_diff = float(diff.max())
    mean_abs_diff = float(diff.mean())

    # Cross-request attention leakage check
    cross_req_mask = layout.sample_ids[:, None] != layout.sample_ids[None, :]
    if np.any(cross_req_mask):
        cross_leakage = float(np.abs(probs_packed[:, cross_req_mask]).max())
    else:
        cross_leakage = 0.0

    # Single-sequence perturbation invariance (forward + analytical backward gradients)
    perturb_fwd_diff: float | None = None
    perturb_grad_diff: float | None = None
    if bsz >= 2:
        p_idx = perturb_index % bsz
        prompts_pert = [p.copy() for p in prompts]
        winps_pert = [w.copy() for w in winps]
        prompts_pert[p_idx] = prompts_pert[p_idx] + (
            perturb_scale * rng.standard_normal(prompts_pert[p_idx].shape).astype(dtype)
        )
        winps_pert[p_idx] = winps_pert[p_idx] + (
            perturb_scale * rng.standard_normal(winps_pert[p_idx].shape).astype(dtype)
        )
        out_pert, _, grads_pert = _run_packed(prompts_pert, winps_pert, grad_att=grad_att_probe)
        unperturbed_tok_mask = layout.sample_ids != p_idx
        perturb_fwd_diff = float(
            np.abs(out_pert[unperturbed_tok_mask] - out_packed[unperturbed_tok_mask]).max()
        )
        assert grads_packed is not None and grads_pert is not None
        grad_diffs = [
            float(np.abs(gp[:, unperturbed_tok_mask, :] - g0[:, unperturbed_tok_mask, :]).max())
            for g0, gp in zip(grads_packed, grads_pert)
        ]
        perturb_grad_diff = max(grad_diffs)

    dense_positions = bsz * t_dense
    return {
        "max_abs_diff": max_abs_diff,
        "mean_abs_diff": mean_abs_diff,
        "cross_request_attention_leakage": cross_leakage,
        "position_ids_match": pos_match,
        "perturbation_forward_max_diff": perturb_fwd_diff,
        "perturbation_grad_max_diff": perturb_grad_diff,
        "total_tokens": layout.total_tokens,
        "dense_positions": dense_positions,
        "padding_fraction": round(1.0 - float(layout.total_tokens) / float(dense_positions), 5),
    }


def probe_packed_attention_backend(device_type: str = "cpu") -> dict[str, Any]:
    """Capability-probe PyTorch varlen attention vs block-causal SDPA fallback.

    Imports ``torch`` lazily so this module stays usable in pure-CPU environments.
    Never silently falls back to dense padded attention; always returns an explicit
    backend identifier and probe reason for ``run_manifest`` telemetry.
    """
    try:
        import torch  # type: ignore[import-not-found]
    except Exception as exc:  # pragma: no cover - exercised when torch is absent
        return {
            "torch_available": False,
            "varlen_available": False,
            "block_causal_sdpa_available": False,
            "selected_backend": "unavailable",
            "causal_kwarg": None,
            "reason": f"torch import failed: {exc}",
        }

    varlen_fn: Any = None
    causal_kwarg: str | None = None
    varlen_reason = ""
    try:
        from torch.nn.attention import varlen as _varlen_mod  # type: ignore[import-not-found]

        varlen_fn = getattr(_varlen_mod, "varlen_attn", None)
        if callable(varlen_fn):
            sig = inspect.signature(varlen_fn)
            if "window_size" in sig.parameters:
                causal_kwarg = "window_size"
            elif "is_causal" in sig.parameters:
                causal_kwarg = "is_causal"
            else:
                varlen_reason = "varlen_attn lacks causal parameter (window_size/is_causal)"
                varlen_fn = None
        else:
            varlen_reason = "torch.nn.attention.varlen.varlen_attn not callable"
    except Exception as exc:
        varlen_reason = f"torch.nn.attention.varlen unavailable: {exc}"

    if varlen_fn is not None and device_type == "cuda" and torch.cuda.is_available():
        try:
            dev = torch.device("cuda")
            q = torch.randn((6, 4, 32), device=dev, dtype=torch.bfloat16, requires_grad=True)
            k = torch.randn((6, 4, 32), device=dev, dtype=torch.bfloat16, requires_grad=True)
            v = torch.randn((6, 4, 32), device=dev, dtype=torch.bfloat16, requires_grad=True)
            cu = torch.tensor([0, 2, 6], dtype=torch.int32, device=dev)
            kwargs: dict[str, Any] = (
                {"window_size": (-1, 0)} if causal_kwarg == "window_size" else {"is_causal": True}
            )
            out = varlen_fn(q, k, v, cu, cu, 4, 4, **kwargs)
            if isinstance(out, tuple):
                out = out[0]
            out.sum().backward()
            return {
                "torch_available": True,
                "varlen_available": True,
                "block_causal_sdpa_available": True,
                "selected_backend": "varlen_attn",
                "causal_kwarg": causal_kwarg,
                "reason": f"CUDA varlen_attn forward+backward verified ({causal_kwarg})",
            }
        except Exception as exc:
            varlen_reason = f"CUDA varlen_attn probe failed: {exc}"
    elif varlen_fn is not None and device_type != "cuda":
        varlen_reason = f"varlen_attn requires cuda (got device_type={device_type})"

    return {
        "torch_available": True,
        "varlen_available": False,
        "block_causal_sdpa_available": True,
        "selected_backend": "block_causal_sdpa",
        "causal_kwarg": None,
        "reason": varlen_reason or "using explicit 2D block-causal SDPA fallback",
    }
