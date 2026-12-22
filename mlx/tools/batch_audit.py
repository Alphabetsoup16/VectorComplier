"""Sequence-length padding audit and zero-drift same-step microbatch planner.

Zero external dependencies (Python 3.10+ stdlib only). Pass (prompt_len, target_len)
pairs after trainer filtering/truncation. CLI input is JSON ``[[p, w], ...]`` recorded
in ``train_rows`` order. No prompt text or labels are required.
"""

from __future__ import annotations

import argparse
import json
import math
import random
from pathlib import Path
from typing import Any


def _chunks(seq: list[int], size: int) -> list[list[int]]:
    return [seq[i : i + size] for i in range(0, len(seq), size)]


def _batch_cost(rows: list[tuple[int, int]], group: list[int], think: int) -> int:
    return max(rows[i][0] for i in group) + max(rows[i][1] for i in group) + think + 1


def _choose_block_grouping(
    rows: list[tuple[int, int]],
    block: list[int],
    batch_size: int,
    rng: random.Random,
    *,
    think: int = 8,
) -> list[list[int]]:
    keys = [
        lambda i: rows[i][0],
        lambda i: rows[i][1],
        lambda i: (rows[i][0] // 8, rows[i][1]),
        lambda i: (rows[i][1] // 8, rows[i][0]),
        lambda i: rows[i][0] + rows[i][1],
    ]
    options = [_chunks(block, batch_size)] + [
        _chunks(sorted(block, key=kfn), batch_size) for kfn in keys
    ]
    chosen = min(
        options,
        key=lambda gs: sum(len(g) * _batch_cost(rows, g, think) for g in gs),
    )
    chosen_copy = [list(g) for g in chosen]
    rng.shuffle(chosen_copy)
    return chosen_copy


def build_same_step_microbatches(
    lengths: list[tuple[int, int]],
    order: list[int],
    batch_size: int,
    grad_accum: int,
    rng: random.Random,
    *,
    think: int = 8,
) -> tuple[list[list[int]], dict[int, float]]:
    """Regroup examples within each optimizer step to reduce padding with zero drift.

    Returns ``(microbatches, example_token_weights)`` where each example's token weight
    is ``1.0 / (orig_mb_active_toks * grad_accum)``, matching the exact per-token weight
    of unbucketed microbatch-mean cross-entropy accumulation. Every optimizer step sees
    the exact same set of examples (including a partial final step).
    """
    if batch_size < 1 or grad_accum < 1 or think < 0:
        raise ValueError("invalid batch_size, grad_accum, or think")
    if not order:
        return [], {}
    step_size = batch_size * grad_accum
    orig_mbs = _chunks(order, batch_size)
    orig_weights: dict[int, float] = {}
    for mb in orig_mbs:
        mb_toks = sum(max(1, int(lengths[i][1])) for i in mb)
        w = 1.0 / float(mb_toks * grad_accum)
        for i in mb:
            orig_weights[i] = w

    new_mbs: list[list[int]] = []
    for block in _chunks(order, step_size):
        grouped = _choose_block_grouping(lengths, block, batch_size, rng, think=think)
        new_mbs.extend(grouped)
    return new_mbs, orig_weights


def build_same_step_token_mean_microbatches(
    lengths: list[tuple[int, int]],
    order: list[int],
    batch_size: int,
    grad_accum: int,
    rng: random.Random,
    *,
    think: int = 8,
) -> tuple[list[list[int]], dict[int, float]]:
    """Regroup within each optimizer step using true per-step active-token mean.

    Unlike :func:`build_same_step_microbatches`, every active target token inside an
    optimizer step receives equal weight ``1.0 / step_active_toks``. This changes the
    training objective relative to microbatch-mean accumulation and should be baselined
    separately.
    """
    if batch_size < 1 or grad_accum < 1 or think < 0:
        raise ValueError("invalid batch_size, grad_accum, or think")
    if not order:
        return [], {}
    step_size = batch_size * grad_accum
    weights: dict[int, float] = {}
    new_mbs: list[list[int]] = []
    for block in _chunks(order, step_size):
        step_toks = sum(max(1, int(lengths[i][1])) for i in block)
        w = 1.0 / float(step_toks)
        for i in block:
            weights[i] = w
        grouped = _choose_block_grouping(lengths, block, batch_size, rng, think=think)
        new_mbs.extend(grouped)
    return new_mbs, weights


def build_windowed_microbatches(
    lengths: list[tuple[int, int]],
    order: list[int],
    batch_size: int,
    grad_accum: int,
    rng: random.Random,
    *,
    window: int = 32,
    think: int = 8,
) -> tuple[list[list[int]], dict[int, float]]:
    """Regroup examples across a multi-step window to minimize padding.

    Splits ``order`` into windows of ``window * batch_size`` examples, groups each
    window into length-matched microbatches, and assigns every active target token in
    the window equal weight ``1.0 / mean_step_toks`` where ``mean_step_toks`` is the
    window's total active target tokens divided by the number of optimizer steps in
    the window (so the average optimizer-step weight sum is exactly ``1.0``).
    """
    if batch_size < 1 or grad_accum < 1 or window < 1 or think < 0:
        raise ValueError("invalid batch_size, grad_accum, window, or think")
    if not order:
        return [], {}
    win_size = window * batch_size
    new_mbs: list[list[int]] = []
    weights: dict[int, float] = {}
    for block in _chunks(order, win_size):
        grouped = _choose_block_grouping(lengths, block, batch_size, rng, think=think)
        total_toks = sum(max(1, int(lengths[i][1])) for i in block)
        n_steps = max(1, math.ceil(len(grouped) / grad_accum))
        mean_step_toks = float(total_toks) / float(n_steps)
        w = 1.0 / mean_step_toks
        for i in block:
            weights[i] = w
        new_mbs.extend(grouped)
    return new_mbs, weights


def dump_length_pairs(
    h_list: list[Any],
    rows: list[dict[str, Any]],
    out_path: Path,
    *,
    max_seq_len: int = 128,
    vocab_size: int = 160,
) -> list[list[int]]:
    """Write ``[[prompt_len, target_len], ...]`` JSON without exporting prompts or labels."""
    pairs = [
        [
            int(h.shape[0]),
            max(1, min(max_seq_len, sum(2 <= int(x) < vocab_size for x in r["ids"]))),
        ]
        for h, r in zip(h_list, rows, strict=True)
    ]
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(pairs), encoding="utf-8")
    return pairs


def plan(
    rows: list[list[int]] | list[tuple[int, int]],
    batch: int = 8,
    accum: int = 4,
    seed: int = 42,
    window: int = 32,
    think: int = 8,
) -> dict[str, Any]:
    """Simulate first-epoch padding statistics for shuffled, same_step, and windowed plans."""
    if not rows or min(batch, accum, window) < 1 or think < 0:
        raise ValueError("invalid size")
    if any(len(r) != 2 or not all(type(x) is int and x > 0 for x in r) for r in rows):
        raise ValueError("expected positive integer length pairs")
    pair_rows: list[tuple[int, int]] = [(int(r[0]), int(r[1])) for r in rows]
    rng = random.Random(seed)
    ids = list(range(len(pair_rows)))
    rng.shuffle(ids)
    orig = _chunks(ids, batch)

    def _build(nb: int) -> list[list[int]]:
        result: list[list[int]] = []
        for block in _chunks(ids, nb * batch):
            result.extend(_choose_block_grouping(pair_rows, block, batch, rng, think=think))
        assert sorted(i for g in result for i in g) == list(range(len(pair_rows)))
        return result

    def _stats(gs: list[list[int]]) -> dict[str, Any]:
        positions = sum(len(g) * _batch_cost(pair_rows, g, think) for g in gs)
        useful = sum(p + w + think + 1 for p, w in pair_rows)
        return {
            "positions": positions,
            "attention_cells": sum(len(g) * _batch_cost(pair_rows, g, think) ** 2 for g in gs),
            "padding_fraction": round(1.0 - useful / positions, 5),
            "max_batch_positions": max(len(g) * _batch_cost(pair_rows, g, think) for g in gs),
        }

    same = _build(accum)
    for x, y in zip(_chunks(orig, accum), _chunks(same, accum), strict=True):
        assert sorted(i for g in x for i in g) == sorted(i for g in y for i in g)
    return {
        "rows": len(pair_rows),
        "steps": math.ceil(len(pair_rows) / (batch * accum)),
        "shuffled": _stats(orig),
        "same_step": _stats(same),
        "windowed": _stats(_build(window)),
    }


def main() -> None:
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("lengths", type=argparse.FileType("r"))
    for key, default in [("batch", 8), ("accum", 4), ("seed", 42), ("window", 32), ("think", 8)]:
        cli.add_argument(f"--{key}", type=int, default=default)
    opts = vars(cli.parse_args())
    print(json.dumps(plan(json.load(opts.pop("lengths")), **opts), indent=2))


if __name__ == "__main__":
    main()
