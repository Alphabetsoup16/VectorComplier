"""Unit tests for v8.0b batched greedy eval and windowed length bucketing.

Pure-Python ``build_windowed_microbatches`` tests run anywhere. PyTorch parity
tests verify ``decode_greedy_batch`` matches single-item ``_prefill_kv`` +
``_decode_from_kv`` token-for-token with active-row compaction across heterogeneous
prompt and output lengths.
"""

from __future__ import annotations

import math
import random
import sys
from pathlib import Path
from typing import Any

import pytest

MLX_DIR = Path(__file__).resolve().parents[1]
if str(MLX_DIR) not in sys.path:
    sys.path.insert(0, str(MLX_DIR))

from tools.batch_audit import build_windowed_microbatches, plan  # noqa: E402


def test_windowed_microbatches_coverage_weights_and_padding() -> None:
    rng = random.Random(2026)
    lengths = [(rng.randint(6, 96), rng.randint(4, 80)) for _ in range(131)]
    order = list(range(len(lengths)))
    rng.shuffle(order)

    mbs, weights = build_windowed_microbatches(
        lengths, order, batch_size=8, grad_accum=2, rng=random.Random(7), window=8, think=8
    )
    assert sorted(i for mb in mbs for i in mb) == sorted(order)
    assert set(weights.keys()) == set(order)

    # Every example inside each window has equal per-token weight, and total window
    # weighted active tokens equals the exact number of optimizer steps in that window.
    win_size = 8 * 8
    mb_cursor = 0
    for start in range(0, len(order), win_size):
        block = order[start : start + win_size]
        n_mbs = math.ceil(len(block) / 8)
        n_steps = max(1, math.ceil(n_mbs / 2))
        ws = {weights[i] for i in block}
        assert len(ws) == 1
        weighted_sum = sum(weights[i] * lengths[i][1] for i in block)
        assert abs(weighted_sum - float(n_steps)) < 1e-9
        win_mbs = mbs[mb_cursor : mb_cursor + n_mbs]
        assert sorted(i for g in win_mbs for i in g) == sorted(block)
        mb_cursor += n_mbs
    assert mb_cursor == len(mbs)

    # Skewed lengths: windowed must substantially cut padded positions vs shuffled.
    shuf_pos = sum(
        len(order[i : i + 8])
        * (
            max(lengths[j][0] for j in order[i : i + 8])
            + max(lengths[j][1] for j in order[i : i + 8])
            + 9
        )
        for i in range(0, len(order), 8)
    )
    win_pos = sum(
        len(g) * (max(lengths[j][0] for j in g) + max(lengths[j][1] for j in g) + 9) for g in mbs
    )
    assert win_pos < shuf_pos

    with pytest.raises(ValueError):
        build_windowed_microbatches(lengths, order, batch_size=8, grad_accum=2, rng=rng, window=0)


def test_windowed_empty_and_cli_flags_present() -> None:
    mbs, weights = build_windowed_microbatches(
        [], [], batch_size=4, grad_accum=2, rng=random.Random(1)
    )
    assert mbs == [] and weights == {}

    src = (MLX_DIR / "train_v40_sft_cloud.py").read_text(encoding="utf-8")
    assert '"--eval-batch-size"' in src
    assert '"--length-bucket-window"' in src
    assert '"windowed"' in src
    assert "def decode_greedy_batch(" in src
    assert "def _prefill_kv_batch(" in src


def test_decode_greedy_batch_exact_parity_and_compaction() -> None:
    torch = pytest.importorskip("torch")
    np = pytest.importorskip("numpy")
    transformers = pytest.importorskip("transformers")
    import train_v40_sft_cloud as sft_mod

    torch.manual_seed(13)
    cfg = transformers.Qwen2Config(
        vocab_size=256,
        hidden_size=64,
        intermediate_size=128,
        num_hidden_layers=4,
        num_attention_heads=4,
        num_key_value_heads=2,
        max_position_embeddings=128,
    )
    base = transformers.Qwen2ForCausalLM(cfg).to(torch.device("cpu"))
    base.eval()
    for p in base.parameters():
        p.requires_grad_(False)
    head = sft_mod._DepthAwareNativeHead(
        base,
        layer_split=2,
        rank=4,
        alpha=8.0,
        num_think=2,
        use_ckpt=False,
        device=torch.device("cpu"),
        act_dtype=torch.float32,
    )
    # Give head non-zero weights so logits meaningfully vary across steps & prompts.
    with torch.no_grad():
        head.wasm_head.weight.normal_(std=0.2)
        head.wasm_emb.weight.normal_(std=0.2)
    head.eval()

    class _FakePool:
        def __init__(self, max_lens: list[int]) -> None:
            self._max_lens = max_lens

        def query_mask_batch(
            self, items: list[tuple[dict[str, Any], list[str], bool]]
        ) -> list[Any]:
            return [self.query_mask(t, p, decode=d) for t, p, d in items]

        def query_mask(
            self, task: dict[str, Any], prefix_names: list[str], *, decode: bool
        ) -> tuple[list[int], dict[str, Any] | None]:
            if decode:
                return [], {"len": len(prefix_names)}
            step = len(prefix_names)
            limit = self._max_lens[task["idx"]]
            if step >= limit:
                return [2], None  # Force return token for heterogeneous lengths.
            return [14, 15, 16, 17, 25, 26, 27], None

    p_lens = [3, 17, 6, 14, 4, 11, 9, 5]
    max_lens = [2, 18, 5, 12, 1, 9, 15, 3]
    h_prompts = [torch.randn(L, 64) for L in p_lens]
    sig_ids = [i % 5 for i in range(len(p_lens))]
    tasks = [{"idx": i} for i in range(len(p_lens))]
    pool = _FakePool(max_lens)

    single_res = []
    single_l0 = []
    for hi, si, tk in zip(h_prompts, sig_ids, tasks, strict=True):
        ikv, l0, t_tot = head._prefill_kv(hi.unsqueeze(0), si)
        ids_s, mod_s = head._decode_from_kv(ikv, l0, t_tot, tk, pool)
        single_res.append((ids_s, mod_s))
        single_l0.append(l0)

    batch_res, batch_l0 = head.decode_greedy_batch(
        h_prompts, sig_ids, tasks, pool, batch_size=8, return_first_logits=True
    )
    max_diff = max(float(np.max(np.abs(a - b))) for a, b in zip(single_l0, batch_l0, strict=True))
    assert max_diff < 1e-4, f"max_l0_diff={max_diff}"
    for i, ((s_ids, s_mod), (b_ids, b_mod)) in enumerate(zip(single_res, batch_res, strict=True)):
        assert s_ids == b_ids, f"item {i} token mismatch: {s_ids} vs {b_ids}"
        assert s_mod == b_mod

    # Also test chunked batch_size=3 with remainder chunk=2.
    batch3_res = head.decode_greedy_batch(h_prompts, sig_ids, tasks, pool, batch_size=3)
    for i, ((s_ids, _), (b_ids, _)) in enumerate(zip(single_res, batch3_res, strict=True)):
        assert s_ids == b_ids, f"chunked item {i} token mismatch: {s_ids} vs {b_ids}"

    # Verify windowed training microbatches run cleanly through forward/backward.
    head.train()
    lengths = [(p, m + 1) for p, m in zip(p_lens, max_lens, strict=True)]
    mbs, w_map = build_windowed_microbatches(
        lengths,
        list(range(len(lengths))),
        batch_size=2,
        grad_accum=2,
        rng=random.Random(3),
        window=2,
        think=2,
    )
    assert len(mbs) == 4
    for mb in mbs:
        max_p = max(int(h_prompts[i].shape[0]) for i in mb)
        hp = torch.zeros((len(mb), max_p, 64), dtype=torch.float32)
        vp = torch.zeros((len(mb), max_p), dtype=torch.bool)
        max_w = max(lengths[i][1] for i in mb)
        winp = torch.zeros((len(mb), max_w), dtype=torch.long)
        wtgt = torch.full((len(mb), max_w), -100, dtype=torch.long)
        for j, idx in enumerate(mb):
            L = int(h_prompts[idx].shape[0])
            hp[j, max_p - L :, :] = h_prompts[idx]
            vp[j, max_p - L :] = True
            wl = lengths[idx][1]
            winp[j, :wl] = 1
            wtgt[j, :wl] = 2
        lg = head.forward_batch(hp, vp, torch.tensor([sig_ids[i] for i in mb]), winp)
        loss = sft_mod._compute_weighted_ce_loss(lg, wtgt, [w_map[i] for i in mb])
        assert torch.isfinite(loss)
        loss.backward()


def test_plan_windowed_matches_expected_keys() -> None:
    rows = [[10, 5], [50, 40], [12, 6], [48, 36], [11, 4], [52, 42], [9, 5], [47, 38]]
    res = plan(rows, batch=2, accum=2, seed=42, window=4, think=8)
    assert res["windowed"]["positions"] <= res["shuffled"]["positions"]
