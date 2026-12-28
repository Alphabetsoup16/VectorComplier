"""Tests for public Direct Arena v2 IR, codec, literal extraction, and fast consensus runner."""

from __future__ import annotations

import math
import re
import struct

import pytest
from vectorcompiler.arena_consensus import (
    ARENA_DIRECT_V2_PUBLIC_RELEASE,
    FastConsensusArenaV2Runner,
    build_arena_direct_v2_head,
)
from vectorcompiler.arena_direct_v2 import (
    DIRECT_ABSTAIN_ID,
    DIRECT_BOS_ID,
    DIRECT_MAX_SEQ_LEN,
    DIRECT_VOCAB_SIZE,
    ArenaDirectV2Program,
    decode_tokens_to_direct_v2,
    direct_v2_output_mode,
    direct_v2_to_arena_micro_ir,
    encode_direct_v2_to_tokens,
    extract_direct_v2_literals,
    legal_next_direct_v2_tokens,
    validate_direct_v2,
)
from vectorcompiler.arena_micro_ir import (
    eval_arena_micro_ir_exact,
    lower_arena_micro_ir_module,
    validate_arena_micro_ir,
)

_HEX40_RE = re.compile(r"^[0-9a-f]{40}$")
_HEX64_RE = re.compile(r"^[0-9a-f]{64}$")


def test_public_release_manifest_is_pinned() -> None:
    assert _HEX40_RE.fullmatch(ARENA_DIRECT_V2_PUBLIC_RELEASE["hf_revision"])
    heads = ARENA_DIRECT_V2_PUBLIC_RELEASE["heads"]
    assert len(heads) == 3
    for h in heads:
        assert _HEX64_RE.fullmatch(h["sha256"])
        assert h["bytes"] == 36629424


def test_roundtrip_all_four_output_modes() -> None:
    programs = [
        (
            ArenaDirectV2Program(
                "scalar_fold", "i32", 0, "sum", "id", "none", "id", "none", "gt", "lit0"
            ),
            [5],
            "scalar",
            [1, 6, 10, 3],
            0,
            16,
            (),
        ),
        (
            ArenaDirectV2Program(
                "slice_emit",
                "i32",
                0,
                "count",
                "id",
                "none",
                "id",
                "none",
                "ge",
                "lit0",
                aux="emit_val",
            ),
            [4],
            "slice",
            [1, 4, 2, 7],
            0,
            2,
            (4, 7),
        ),
        (
            ArenaDirectV2Program(
                "result_check",
                "u8",
                0,
                "count",
                "id",
                "none",
                "id",
                "none",
                "eq",
                "zero",
                aux="res_ok_n",
            ),
            [],
            "result_i32",
            [1, 2, 3],
            0,
            0,
            (0, 3),
        ),
        (
            ArenaDirectV2Program(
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
                aux="rec_minmax",
            ),
            [],
            "record",
            [8, -2, 5],
            0,
            2,
            (-2, 8),
        ),
    ]
    assert DIRECT_VOCAB_SIZE == 115
    assert DIRECT_MAX_SEQ_LEN == 16
    assert DIRECT_BOS_ID == 1
    assert DIRECT_ABSTAIN_ID == 2

    for prog, lits, want_mode, arr, s0, want_ret, want_out in programs:
        ok, why = validate_direct_v2(prog)
        assert ok, why
        assert direct_v2_output_mode(prog) == want_mode
        toks = encode_direct_v2_to_tokens(prog)
        assert len(toks) == DIRECT_MAX_SEQ_LEN
        assert decode_tokens_to_direct_v2(toks) == prog

        # Grammar mask allows every gold token step by step
        for pos in range(1, len(toks)):
            leg = legal_next_direct_v2_tokens(toks[:pos], allow_abstain=(pos == 1))
            assert toks[pos] in leg, (prog, pos, toks[pos], leg)

        spec = direct_v2_to_arena_micro_ir(prog, lits)
        ok_ir, why_ir = validate_arena_micro_ir(spec)
        assert ok_ir, why_ir
        mod = lower_arena_micro_ir_module(spec)
        assert isinstance(mod, dict)
        ret, out_b, _ = eval_arena_micro_ir_exact(spec, arr, s0)
        assert ret == want_ret
        unpacked = struct.unpack("<" + "i" * (len(out_b) // 4), out_b) if out_b else ()
        assert unpacked == want_out


def test_raw_prompt_literal_extraction_skips_zero() -> None:
    lits = extract_direct_v2_literals("If n == 0 return err(-1); reject a[i] > 12", "i32")
    assert lits == [-1, 12]
    flits = extract_direct_v2_literals("Clamp f32 readings to [0.0, 2.5]", "f32")
    assert len(flits) == 1 and math.isclose(float(flits[0]), 2.5, rel_tol=1e-5)


def test_fast_consensus_runner_parity_with_sequential() -> None:
    torch = pytest.importorskip("torch")

    torch.manual_seed(0)
    nets = [
        build_arena_direct_v2_head(
            32, 3, d_model=32, n_layers=2, nhead=4, dim_feedforward=64
        ).eval()
        for _ in range(3)
    ]
    enc = torch.randn(1, 3, 5, 32)
    mask = torch.zeros(1, 5, dtype=torch.bool)
    runner = FastConsensusArenaV2Runner(nets, dtype=torch.float32)

    with torch.no_grad():
        cross_kv, mem_mask = runner.encode_prompt_kv(enc, mask)
        self_k = [torch.empty((3, 4, DIRECT_MAX_SEQ_LEN, 8), dtype=torch.float32) for _ in range(2)]
        self_v = [torch.empty((3, 4, DIRECT_MAX_SEQ_LEN, 8), dtype=torch.float32) for _ in range(2)]
        seq_mems = [n.encode_memory(enc) for n in nets]
        probe = [DIRECT_BOS_ID, 63, 7, 10]
        max_diff = 0.0
        for pos, tok in enumerate(probe):
            fl = runner.step_chunk([tok], pos, self_k, self_v, cross_kv, mem_mask)
            tgt = torch.tensor([probe[: pos + 1]], dtype=torch.long)
            for ki, n in enumerate(nets):
                sl = n.decode_from_memory(tgt, seq_mems[ki], mask)[0, -1, :]
                max_diff = max(max_diff, float((fl[ki] - sl).abs().max().item()))
        assert max_diff < 1e-4, f"parity diff too large: {max_diff}"

        out = runner.decode_consensus_fast(enc, mask, prompt="Sum i32 values > 5", early_exit=False)
        assert "tokens" in out and "dec_ms" in out and "decoder_calls" in out
