"""Tests for public Direct Arena v3 IR, codec, literal binding, and calibrated consensus runner."""

from __future__ import annotations

import math
import re
import struct

import pytest
from vectorcompiler.arena_consensus import (
    ARENA_DIRECT_V3_PUBLIC_RELEASE,
    FastConsensusArenaV3Runner,
    NonfiniteLegalLogit,
    build_arena_direct_v3_head,
    compute_step_signals,
)
from vectorcompiler.arena_direct_v3 import (
    DIRECT_V3_ABSTAIN_ID,
    DIRECT_V3_BOS_ID,
    DIRECT_V3_MAX_SEQ_LEN,
    DIRECT_V3_VOCAB_SIZE,
    ArenaDirectV3Program,
    bind_direct_v3_literals,
    decode_tokens_to_direct_v3,
    direct_v3_to_arena_micro_ir,
    encode_direct_v3_to_tokens,
    legal_next_direct_v3_tokens,
    validate_direct_v3,
)
from vectorcompiler.arena_micro_ir import (
    eval_arena_micro_ir_exact,
    lower_arena_micro_ir_module,
    validate_arena_micro_ir,
)

_HEX40_RE = re.compile(r"^[0-9a-f]{40}$")
_HEX64_RE = re.compile(r"^[0-9a-f]{64}$")


def test_public_v3_release_manifest_is_pinned() -> None:
    assert _HEX40_RE.fullmatch(ARENA_DIRECT_V3_PUBLIC_RELEASE["hf_revision"])
    assert _HEX40_RE.fullmatch(ARENA_DIRECT_V3_PUBLIC_RELEASE["backbone_revision"])
    op = ARENA_DIRECT_V3_PUBLIC_RELEASE["pinned_operating_point"]
    assert op["policy_name"] == "cal_p95_jsd05"
    assert op["tau_cal_prob"] == 0.95
    assert op["tau_max_jsd"] == 0.05
    assert op["tau_abstain"] == 0.05
    assert op["early_exit"] is True
    assert len(op["temperatures"]) == 3
    heads = ARENA_DIRECT_V3_PUBLIC_RELEASE["heads"]
    assert len(heads) == 3
    for h in heads:
        assert _HEX64_RE.fullmatch(h["sha256"])
        assert h["bytes"] == 36667884


def test_v3_roundtrip_all_six_aux_families() -> None:
    assert DIRECT_V3_VOCAB_SIZE == 130
    assert DIRECT_V3_MAX_SEQ_LEN == 16
    assert DIRECT_V3_BOS_ID == 1
    assert DIRECT_V3_ABSTAIN_ID == 2

    cases = [
        (
            ArenaDirectV3Program(
                "slice_emit",
                "i32",
                0,
                "sum",
                "id",
                "none",
                "id",
                "none",
                "lt",
                "zero",
                aux="emit_scan_break",
            ),
            [],
            [2, 3, -1, 5],
            0,
            2,
            (2, 5),
        ),
        (
            ArenaDirectV3Program(
                "record_stats",
                "i32",
                0,
                "count",
                "id",
                "none",
                "id",
                "none",
                "always",
                "none",
                aux="rec_n_sum_minmax",
            ),
            [],
            [4, -2, 7],
            0,
            4,
            (3, 9, -2, 7),
        ),
        (
            ArenaDirectV3Program(
                "record_stats",
                "i32",
                0,
                "count",
                "div",
                "lit0",
                "div",
                "lit1",
                "gt",
                "lit2",
                aux="rec_two_acc_post",
            ),
            [2, 4, 10],
            [4, 20],
            0,
            4,
            (24, 10, 3, 17),
        ),
        (
            ArenaDirectV3Program(
                "result_check",
                "i32",
                0,
                "count",
                "sub",
                "lit1",
                "id",
                "none",
                "lt",
                "zero",
                aux="res_streak_guard",
            ),
            [2, 4],
            [-1, -2, 3],
            0,
            1,
            (1, -4),
        ),
        (
            ArenaDirectV3Program(
                "result_check",
                "i32",
                0,
                "count",
                "sub",
                "lit2",
                "id",
                "none",
                "lt",
                "zero",
                "land",
                "gt",
                "lit1",
                aux="res_guard_count",
            ),
            [0, 5, 3],
            [1, 6, 9],
            0,
            0,
            (0, 2),
        ),
        (
            ArenaDirectV3Program(
                "scalar_fold",
                "i32",
                0,
                "sum",
                "div",
                "lit0",
                "div",
                "lit1",
                "lt",
                "zero",
                "land",
                "eq",
                "lit2",
                aux="fold_piecewise_continue",
            ),
            [10, 5, 2],
            [-1, 10, 20],
            0,
            5,
            (),
        ),
    ]

    for prog, lits, arr, s0, want_ret, want_out in cases:
        ok, why = validate_direct_v3(prog, literals=lits)
        assert ok, why
        toks = encode_direct_v3_to_tokens(prog)
        assert len(toks) == DIRECT_V3_MAX_SEQ_LEN
        assert decode_tokens_to_direct_v3(toks) == prog
        for pos in range(1, len(toks)):
            leg = legal_next_direct_v3_tokens(toks[:pos], allow_abstain=(pos == 1))
            assert toks[pos] in leg, (prog, pos, toks[pos], leg)
        spec = direct_v3_to_arena_micro_ir(prog, lits)
        ok_ir, why_ir = validate_arena_micro_ir(spec)
        assert ok_ir, why_ir
        mod = lower_arena_micro_ir_module(spec)
        assert isinstance(mod, dict)
        ret, out_b, _ = eval_arena_micro_ir_exact(spec, arr, s0)
        assert ret == want_ret
        unpacked = struct.unpack("<" + "i" * (len(out_b) // 4), out_b) if out_b else ()
        assert unpacked == want_out


def test_v3_new_ops_and_literal_binding() -> None:
    p_sub = ArenaDirectV3Program(
        "scalar_fold",
        "i32",
        0,
        "sum",
        "sub_div",
        "lit0",
        "id",
        "none",
        "gt",
        "zero",
    )
    ok, why = validate_direct_v3(p_sub, literals=[10])
    assert ok, why
    spec = direct_v3_to_arena_micro_ir(p_sub, [10])
    ret, _, _ = eval_arena_micro_ir_exact(spec, [100, -5], 0)
    assert ret == 90

    p_add = ArenaDirectV3Program(
        "scalar_fold",
        "i32",
        0,
        "sum",
        "add_div",
        "lit0",
        "id",
        "none",
        "gt",
        "zero",
    )
    spec_add = direct_v3_to_arena_micro_ir(p_add, [10])
    ret_add, _, _ = eval_arena_micro_ir_exact(spec_add, [100, -5], 0)
    assert ret_add == 110

    p_mask = ArenaDirectV3Program(
        "scalar_fold",
        "u8",
        1,
        "count",
        "id",
        "none",
        "id",
        "none",
        "gt",
        "zero",
        "land",
        "mask_all",
        "lit0_mul_s0",
    )
    ok_m, why_m = validate_direct_v3(p_mask, literals=[2])
    assert ok_m, why_m
    spec_m = direct_v3_to_arena_micro_ir(p_mask, [2])
    ret_m, _, _ = eval_arena_micro_ir_exact(spec_m, [0, 6, 4, 2], 3)
    assert ret_m == 1

    p_find = ArenaDirectV3Program(
        "result_check",
        "i32",
        0,
        "count",
        "id",
        "none",
        "id",
        "none",
        "eq",
        "lit0",
        aux="res_find_first",
    )
    bound = bind_direct_v3_literals(
        "Empty err(-1); miss err(-2); return first a[i] == 7.", p_find, "i32"
    )
    assert bound == [7]


def test_compute_step_signals_and_nonfinite_guard() -> None:
    sig = compute_step_signals(
        [[10.0, 0.0, 0.0], [10.0, 0.0, 0.0], [10.0, 0.0, 0.0]],
        [0, 1, 2],
        pos=2,
        temperatures=[1.0, 2.0, 2.0],
    )
    assert sig["chosen_ids"] == [0, 0, 0]
    assert sig["cal_min_prob"] < sig["raw_min_prob"]
    assert sig["step_jsd"] >= 0.0
    assert math.isclose(sig["min_logit_margin"], 10.0, abs_tol=1e-6)

    with pytest.raises(NonfiniteLegalLogit):
        compute_step_signals([[float("nan"), 0.0]], [0, 1], pos=1)


def test_fast_v3_consensus_runner_parity_and_early_exit() -> None:
    torch = pytest.importorskip("torch")

    torch.manual_seed(0)
    nets = [
        build_arena_direct_v3_head(
            32, 3, d_model=32, n_layers=2, nhead=4, dim_feedforward=64
        ).eval()
        for _ in range(3)
    ]
    enc = torch.randn(1, 3, 5, 32)
    mask = torch.zeros(1, 5, dtype=torch.bool)
    runner = FastConsensusArenaV3Runner(nets, dtype=torch.float32)

    with torch.no_grad():
        cross_kv, mem_mask = runner.encode_prompt_kv(enc, mask)
        self_k = [
            torch.empty((3, 4, DIRECT_V3_MAX_SEQ_LEN, 8), dtype=torch.float32) for _ in range(2)
        ]
        self_v = [
            torch.empty((3, 4, DIRECT_V3_MAX_SEQ_LEN, 8), dtype=torch.float32) for _ in range(2)
        ]
        seq_mems = [n.encode_memory(enc) for n in nets]
        probe = [DIRECT_V3_BOS_ID, 63, 7, 10]
        max_diff = 0.0
        for pos, tok in enumerate(probe):
            fl = runner.step_chunk([tok], pos, self_k, self_v, cross_kv, mem_mask)
            tgt = torch.tensor([probe[: pos + 1]], dtype=torch.long)
            for ki, n in enumerate(nets):
                sl = n.decode_from_memory(tgt, seq_mems[ki], mask)[0, -1, :]
                max_diff = max(max_diff, float((fl[ki] - sl).abs().max().item()))
        assert max_diff < 1e-4, f"parity diff too large: {max_diff}"

        out = runner.decode_consensus_fast(
            enc,
            mask,
            prompt="Sum i32 values > 5",
            temperatures=[1.2, 1.3, 1.25],
            tau_cal_prob=0.9999,
            early_exit=True,
        )
        assert out["abstained"] is True
        assert out["early_exit_step"] is not None

        with pytest.raises(ValueError, match="finite"):
            runner.decode_consensus_fast(
                enc,
                mask,
                prompt="Sum i32 values > 5",
                tau_mean_cal_logp=float("-inf"),
                early_exit=True,
            )
