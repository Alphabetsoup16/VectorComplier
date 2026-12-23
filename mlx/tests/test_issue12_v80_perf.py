"""Check batch planning, example coverage and sequence lengths."""

from __future__ import annotations

import json
import random
import sys
from pathlib import Path

import pytest

MLX_DIR = Path(__file__).resolve().parents[1]
if str(MLX_DIR) not in sys.path:
    sys.path.insert(0, str(MLX_DIR))

from tools.batch_audit import (  # noqa: E402
    build_same_step_microbatches,
    build_same_step_token_mean_microbatches,
    dump_length_pairs,
    plan,
)


def test_batch_audit_plan_and_validation() -> None:
    rng = random.Random(123)
    rows = [[rng.randint(8, 120), rng.randint(4, 96)] for _ in range(73)]
    res = plan(rows, batch=8, accum=4, seed=42, window=16, think=8)
    assert res["rows"] == 73
    assert res["steps"] == 3
    assert res["same_step"]["positions"] <= res["shuffled"]["positions"]
    assert res["windowed"]["positions"] <= res["same_step"]["positions"]
    assert 0.0 <= res["same_step"]["padding_fraction"] < 1.0

    # Single-row edge case
    single = plan([[10, 5]], batch=4, accum=2, seed=1, window=4, think=8)
    assert single["rows"] == 1
    assert single["steps"] == 1
    assert single["shuffled"]["padding_fraction"] == 0.0

    with pytest.raises(ValueError):
        plan([], batch=4, accum=2)
    with pytest.raises(ValueError):
        plan([[0, 5]], batch=4, accum=2)
    with pytest.raises(ValueError):
        plan([[10, 5]], batch=0, accum=2)


def test_same_step_preserves_example_sets_and_partial_last_step() -> None:
    lengths = [(i % 20 + 5, (i * 3) % 18 + 3) for i in range(19)]
    order = list(range(len(lengths)))
    random.Random(99).shuffle(order)
    mbs, weights = build_same_step_microbatches(
        lengths, order, batch_size=3, grad_accum=2, rng=random.Random(5), think=2
    )
    assert sorted(i for mb in mbs for i in mb) == sorted(order)
    # Every optimizer step block (step_size=6) must have exact same example set.
    orig_steps = [order[i : i + 6] for i in range(0, len(order), 6)]
    new_steps = [[idx for mb in mbs[i : i + 2] for idx in mb] for i in range(0, len(mbs), 2)]
    assert len(orig_steps) == len(new_steps)
    for o_blk, n_blk in zip(orig_steps, new_steps, strict=True):
        assert sorted(o_blk) == sorted(n_blk)
    assert set(weights.keys()) == set(order)

    # Verify exact token-weight sums per original microbatch equal 1/grad_accum.
    for bi in range(0, len(order), 3):
        orig_mb = order[bi : bi + 3]
        mb_w_sum = sum(weights[i] * lengths[i][1] for i in orig_mb)
        assert abs(mb_w_sum - 0.5) < 1e-9

    # Token-mean mode weights sum to 1.0 per optimizer step block.
    tm_mbs, tm_w = build_same_step_token_mean_microbatches(
        lengths, order, batch_size=3, grad_accum=2, rng=random.Random(5), think=2
    )
    assert sorted(i for mb in tm_mbs for i in mb) == sorted(order)
    for blk in orig_steps:
        step_sum = sum(tm_w[i] * lengths[i][1] for i in blk)
        assert abs(step_sum - 1.0) < 1e-9


def test_dump_length_pairs(tmp_path: Path) -> None:
    class _FakeTensor:
        def __init__(self, n: int) -> None:
            self.shape = (n, 8)

    hs = [_FakeTensor(7), _FakeTensor(15)]
    rows = [{"ids": [1, 10, 20, 2, 0]}, {"ids": [1, 5, 6, 7, 8, 9, 2]}]
    out = tmp_path / "lens.json"
    pairs = dump_length_pairs(hs, rows, out, max_seq_len=128, vocab_size=160)
    assert pairs == [[7, 3], [15, 6]]
    assert json.loads(out.read_text(encoding="utf-8")) == [[7, 3], [15, 6]]
