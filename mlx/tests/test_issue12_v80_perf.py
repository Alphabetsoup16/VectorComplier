"""Unit tests for Issue #12 v8.0 efficiency, parity, and profiling.

Pure-Python ``batch_audit`` tests run in any environment. PyTorch forward/backward
parity tests automatically run when ``torch`` and ``transformers`` are installed
(e.g., on HF cloud training containers) and skip cleanly otherwise.
"""

from __future__ import annotations

import json
import random
import sys
from pathlib import Path
from typing import Any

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


def _tiny_backbone() -> Any:
    torch = pytest.importorskip("torch")
    transformers = pytest.importorskip("transformers")
    torch.manual_seed(7)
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
    return base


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


def test_sft_and_rloo_trainer_syntax_and_skipped_schema_ast() -> None:
    import ast

    for name in ("train_v40_sft_cloud.py", "train_v40_rloo_cloud.py"):
        src = (MLX_DIR / name).read_text(encoding="utf-8")
        tree = ast.parse(src, filename=name)
        assert tree is not None
    sft_src = (MLX_DIR / "train_v40_sft_cloud.py").read_text(encoding="utf-8")
    rloo_src = (MLX_DIR / "train_v40_rloo_cloud.py").read_text(encoding="utf-8")
    assert '"--eval-mode"' in sft_src and '"--length-bucket-mode"' in sft_src
    assert '"--profile-steps"' in sft_src and '"--dump-lengths-out"' in sft_src
    assert '"--ref-adapter-device"' in rloo_src and '"--profile-steps"' in rloo_src
    assert "forward_batch_with_ref_state" in rloo_src
    assert "self.named_parameters()" in rloo_src


def test_sft_same_step_exact_gradient_and_update_parity() -> None:
    torch = pytest.importorskip("torch")
    F = pytest.importorskip("torch.nn.functional")
    import train_v40_sft_cloud as sft_mod

    base = _tiny_backbone()
    device = torch.device("cpu")
    torch.manual_seed(11)
    head_ref = sft_mod._DepthAwareNativeHead(
        base,
        layer_split=2,
        rank=4,
        alpha=8.0,
        num_think=2,
        use_ckpt=False,
        device=device,
        act_dtype=torch.float32,
    )
    head_bkt = sft_mod._DepthAwareNativeHead(
        base,
        layer_split=2,
        rank=4,
        alpha=8.0,
        num_think=2,
        use_ckpt=False,
        device=device,
        act_dtype=torch.float32,
    )
    head_bkt.load_state_dict(head_ref.state_dict())
    with torch.no_grad():
        for h in (head_ref, head_bkt):
            for name, p in h.named_parameters():
                if name.endswith(".1.weight"):
                    torch.manual_seed(sum(ord(c) for c in name))
                    p.normal_(std=0.05)

    p_lens = [3, 19, 5, 17, 4, 15, 8, 12]
    w_lens = [4, 24, 5, 20, 6, 18, 7, 11]
    h_tr = [torch.randn(L, 64) for L in p_lens]
    rows = [
        {"ids": [1, *[(i * 7 + j) % 100 + 3 for j in range(w - 1)], 2]}
        for i, w in enumerate(w_lens)
    ]
    lengths = list(zip(p_lens, w_lens, strict=True))
    order = list(range(len(rows)))
    batch_size = 2
    grad_accum = 4

    def _pack_mb(mb: list[int]) -> tuple[Any, Any, Any, Any, Any]:
        max_p = max(int(h_tr[i].shape[0]) for i in mb)
        tlist = [[1, *[int(x) for x in rows[i]["ids"] if 2 <= int(x) < 160]] for i in mb]
        max_w = max(len(t) for t in tlist)
        hp = torch.zeros((len(mb), max_p, 64), dtype=torch.float32)
        vp = torch.zeros((len(mb), max_p), dtype=torch.bool)
        winp = torch.zeros((len(mb), max_w - 1), dtype=torch.long)
        wtgt = torch.full((len(mb), max_w - 1), -100, dtype=torch.long)
        sids = torch.tensor([i % 4 for i in mb], dtype=torch.long)
        for j, idx in enumerate(mb):
            L = int(h_tr[idx].shape[0])
            hp[j, max_p - L :, :] = h_tr[idx]
            vp[j, max_p - L :] = True
            tk = tlist[j]
            wl = len(tk) - 1
            winp[j, :wl] = torch.tensor(tk[:-1], dtype=torch.long)
            wtgt[j, :wl] = torch.tensor(tk[1:], dtype=torch.long)
        return hp, vp, sids, winp, wtgt

    head_ref.train()
    opt_ref = torch.optim.AdamW(head_ref.parameters(), lr=1e-3)
    opt_ref.zero_grad(set_to_none=True)
    for bi in range(0, len(order), batch_size):
        hp, vp, sids, winp, wtgt = _pack_mb(order[bi : bi + batch_size])
        lg = head_ref.forward_batch(hp, vp, sids, winp)
        loss = F.cross_entropy(lg.reshape(-1, 160), wtgt.reshape(-1), ignore_index=-100)
        (loss / float(grad_accum)).backward()

    head_bkt.train()
    opt_bkt = torch.optim.AdamW(head_bkt.parameters(), lr=1e-3)
    opt_bkt.zero_grad(set_to_none=True)
    mbs, w_map = build_same_step_microbatches(
        lengths, order, batch_size, grad_accum, random.Random(17), think=2
    )
    for mb in mbs:
        hp, vp, sids, winp, wtgt = _pack_mb(mb)
        lg = head_bkt.forward_batch(hp, vp, sids, winp)
        loss = sft_mod._compute_weighted_ce_loss(lg, wtgt, [w_map[i] for i in mb])
        loss.backward()

    max_grad_diff = 0.0
    for (n1, p1), (n2, p2) in zip(
        head_ref.named_parameters(), head_bkt.named_parameters(), strict=True
    ):
        assert n1 == n2
        if not p1.requires_grad:
            continue
        assert p1.grad is not None and p2.grad is not None
        diff = float((p1.grad - p2.grad).abs().max().item())
        max_grad_diff = max(max_grad_diff, diff)
    assert max_grad_diff < 1e-5, f"max_grad_diff={max_grad_diff}"

    opt_ref.step()
    opt_bkt.step()
    max_param_diff = 0.0
    for p1, p2 in zip(head_ref.parameters(), head_bkt.parameters(), strict=True):
        if p1.requires_grad:
            max_param_diff = max(max_param_diff, float((p1 - p2).abs().max().item()))
    assert max_param_diff < 1e-5, f"max_param_diff={max_param_diff}"


def test_rloo_device_ref_adapter_exact_parity_and_snapshot_keys() -> None:
    torch = pytest.importorskip("torch")
    import train_v40_rloo_cloud as rloo_mod

    base = _tiny_backbone()
    device = torch.device("cpu")
    torch.manual_seed(21)
    head = rloo_mod._DepthAwareNativeHead(
        base,
        layer_split=2,
        rank=4,
        alpha=8.0,
        num_think=2,
        use_ckpt=True,
        device=device,
        act_dtype=torch.float32,
    )
    old_keys = {k for k in head.state_dict() if not k.startswith("inner.")}
    snap_cpu = head.snapshot_trainable_cpu()
    snap_dev = head.snapshot_trainable_device()
    assert set(snap_cpu.keys()) == old_keys
    assert set(snap_dev.keys()) == old_keys

    with torch.no_grad():
        for name, p in head.named_parameters():
            if not name.startswith("inner."):
                p.add_(torch.randn_like(p) * 0.05)

    hp = torch.randn(2, 6, 64)
    vp = torch.tensor([[False, True, True, True, True, True], [True] * 6])
    sids = torch.tensor([1, 2], dtype=torch.long)
    winp = torch.tensor([[1, 127, 159], [1, 148, 2]], dtype=torch.long)
    acts = torch.tensor([[127, 159, 2], [148, 2, 0]], dtype=torch.long)
    vm = torch.zeros((2, 3, 160), dtype=torch.bool)
    vm[:, :, :10] = True
    vm[0, 0, 127] = True
    vm[0, 1, 159] = True
    vm[0, 2, 2] = True
    vm[1, 0, 148] = True
    vm[1, 1, 2] = True
    sm = torch.tensor([[1.0, 1.0, 1.0], [1.0, 1.0, 0.0]])
    adv = torch.tensor([[1.0], [-1.0]])

    head.train()
    cur_state = head.snapshot_trainable_cpu()
    head.restore_trainable_cpu(snap_cpu)
    head.eval()
    with torch.no_grad():
        ref_log_cpu = head.forward_batch(hp, vp, sids, winp).detach()
    head.restore_trainable_cpu(cur_state)
    head.train()

    was_training = head.training
    ref_log_dev = head.forward_batch_with_ref_state(snap_dev, hp, vp, sids, winp)
    assert head.training == was_training
    assert torch.equal(ref_log_cpu, ref_log_dev)

    for k, p in head.named_parameters():
        if not k.startswith("inner."):
            assert torch.equal(p.detach(), cur_state[k])

    def _step_grads(ref_log: Any) -> dict[str, Any]:
        head.zero_grad(set_to_none=True)
        cur_log = head.forward_batch(hp, vp, sids, winp)
        tlp, kl = rloo_mod._masked_kl_and_logp(cur_log, ref_log, acts, vm)
        loss = (-(tlp * adv * sm).sum() + 0.06 * (kl * sm).sum()) / sm.sum()
        loss.backward()
        return {
            k: p.grad.detach().clone()
            for k, p in head.named_parameters()
            if not k.startswith("inner.") and p.grad is not None
        }

    g_cpu = _step_grads(ref_log_cpu)
    g_dev = _step_grads(ref_log_dev)
    assert set(g_cpu.keys()) == set(g_dev.keys())
    for k in g_cpu:
        assert torch.equal(g_cpu[k], g_dev[k]), f"grad mismatch on {k}"


def test_eval_mode_skipped_fields_never_fake_zeros_or_copy_greedy() -> None:
    sft_mod = pytest.importorskip("train_v40_sft_cloud")
    by_suite = {
        "core_a": {"greedy": 5, "flex": None, "total": 10},
        "external_transfer_40": {"greedy": 2, "flex": None, "total": 40},
    }
    ev_dev, cg, cf, eg, ef = sft_mod._format_eval_296_result(
        eval_296_total=50,
        valid_296=48,
        greedy_296=7,
        flex_296=None,
        by_suite=by_suite,
        by_family={},
        by_len={},
        flex_skipped=True,
    )
    assert ev_dev["skipped"] is False
    assert ev_dev["flex_skipped"] is True
    assert ev_dev["flex_bo8_solved"] is None
    assert ev_dev["flex_bo8_acc"] is None
    assert cg == 5 and cf is None and eg == 2 and ef is None

    lat = sft_mod._format_latency_result(None, [10.0, 20.0, 30.0], prefill_skipped=True)
    assert lat["prefill_skipped"] is True
    assert lat["prefill_p50"] is None
    assert lat["total_p50"] is None
    assert lat["wasm_decode_p50"] is not None

    m2 = sft_mod._build_skipped_m2()
    assert m2["skipped"] is True
    assert m2["strict_hidden_exact"] is None
    assert m2["raw_wasm_exact"] is None
    assert m2["compute_total"] is None
