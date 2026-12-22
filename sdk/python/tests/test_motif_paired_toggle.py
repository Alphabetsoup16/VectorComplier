"""Pure-CPU tests for DFlash motif paired toggle, integrity, and validation (Issue #22 P2)."""

from __future__ import annotations

import ast
import hashlib
import json
import unittest
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

from vectorcompiler.adaptive_spec import AdaptiveDraftController, MacroPrefixMotifTable
from vectorcompiler.block_drafter import (
    BlockDraftConfig,
    autoregressive_masked_greedy_decode,
    block_speculative_decode,
)
from vectorcompiler.motif_codec import CodecMotif, StitchMotifCodec

ROOT = Path(__file__).resolve().parents[3]
MOTIF_PATH = ROOT / "models" / "stitch_motifs_ir160_v1.json"
RWB1_PATH = ROOT / "benchmarks" / "real_world_bench_v1" / "suite.json"
EVAL_DFLASH_PATH = ROOT / "mlx" / "eval_dflash_h20_ir160.py"

FROZEN_MOTIF_SHA256 = "5666e7ef2cc6e71ff1fbe4e729774f91bea0a50cbc1f8a2b80c9281839d8955f"


def _validate_motif_table_strict(
    raw: Mapping[str, Any],
    *,
    max_expansion_len: int = 32,
) -> None:
    """Reject duplicate IDs, cycles/self-references, unknown tokens, and oversized expansions."""
    base_vocab = int(raw.get("base_vocab_size", 160))
    motifs = raw.get("motifs", [])
    seen_ids: set[int] = set()
    by_id: dict[int, tuple[int, ...]] = {}

    for entry in motifs:
        mid = int(entry["macro_id"])
        if mid in seen_ids:
            raise ValueError(f"Duplicate macro_id {mid}")
        if mid < base_vocab:
            raise ValueError(f"macro_id {mid} collides with base_vocab_size {base_vocab}")
        tok_ids = tuple(int(t) for t in entry["token_ids"])
        if len(tok_ids) == 0:
            raise ValueError(f"Motif {mid} has empty expansion")
        if len(tok_ids) > max_expansion_len:
            raise ValueError(
                f"Motif {mid} expansion length {len(tok_ids)} exceeds max_expansion_len={max_expansion_len}"
            )
        seen_ids.add(mid)
        by_id[mid] = tok_ids

    # Validate token references and detect self-reference / cycles.
    for mid, tok_ids in by_id.items():
        for tid in tok_ids:
            if tid < 0 or (tid >= base_vocab and tid not in by_id):
                raise ValueError(f"Motif {mid} references unknown expansion token {tid}")

    visiting: set[int] = set()
    visited: set[int] = set()

    def _dfs(mid: int) -> None:
        if mid in visiting:
            raise ValueError(f"Cycle / self-reference detected involving macro_id {mid}")
        if mid in visited:
            return
        visiting.add(mid)
        for tid in by_id[mid]:
            if tid in by_id:
                _dfs(tid)
        visiting.remove(mid)
        visited.add(mid)

    for mid in by_id:
        _dfs(mid)


class _CountingStubVerifier:
    """Deterministic causal stub verifier matching `block_drafter.py` AR & block contracts."""

    def __init__(self, target_ids: Sequence[int], vocab_size: int = 160, bos_id: int = 1) -> None:
        self.target = tuple(int(t) for t in target_ids)
        self.vocab_size = int(vocab_size)
        self.bos_id = int(bos_id)
        self.forward_passes = 0

    def _row_for(self, prefix: Sequence[int]) -> list[float]:
        # prefix starts with BOS, so index into target is len(prefix) - 1
        idx = max(0, len(prefix) - 1)
        logits = [-10.0] * self.vocab_size
        if idx < len(self.target):
            logits[self.target[idx]] = 10.0
        else:
            logits[2] = 10.0  # return/EOS
        return logits

    def ar_verifier(self, seq: Sequence[int]) -> list[list[float]]:
        self.forward_passes += 1
        return [self._row_for(seq)]

    def make_block_verifier(self) -> Any:
        def _verify(full_seq: Sequence[int]) -> list[list[float]]:
            self.forward_passes += 1
            # Return rows predicting every position after prefix length 1..len(full_seq)
            return [self._row_for(full_seq[: pos + 1]) for pos in range(len(full_seq))]

        return _verify


def _run_block_with_exact_verifier(
    drafter_fn: Any,
    verifier: _CountingStubVerifier,
    cfg: BlockDraftConfig,
    *,
    sig_id: int,
    adaptive_controller: AdaptiveDraftController | None = None,
    motif_table: MacroPrefixMotifTable | None = None,
) -> Any:
    # Wrap block_speculative_decode while passing exact committed length into verifier slice
    committed_len = [1]  # starts with [BOS]

    def _tracking_drafter(prefix: Sequence[int], k: int) -> Sequence[int]:
        # Prefix starts at committed prefix (possibly extended by motif_tokens); keep max committed
        return drafter_fn(prefix, k)

    def _verify(full_seq: Sequence[int]) -> list[list[float]]:
        verifier.forward_passes += 1
        p_len = committed_len[0]
        b = len(full_seq) - p_len
        if b < 0:
            p_len = 1
            b = len(full_seq) - 1
        rows = [verifier._row_for(full_seq[: p_len + j]) for j in range(b + 1)]
        # Advance pointer conservatively after each round by counting matching target prefix.
        emitted = 0
        for j in range(b):
            tok = int(max(range(len(rows[j])), key=lambda t: rows[j][t]))
            emitted += 1
            if tok != int(full_seq[p_len + j]) or tok == cfg.eos_id:
                break
        else:
            emitted += 1  # bonus token
        committed_len[0] = p_len + emitted
        return rows

    return block_speculative_decode(
        _tracking_drafter,
        _verify,
        cfg,
        sig_id=sig_id,
        adaptive_controller=adaptive_controller,
        motif_table=motif_table,
    )


class MotifPairedToggleTest(unittest.TestCase):
    def test_frozen_motif_sha256_and_rwb1_roundtrip(self) -> None:
        raw_bytes = MOTIF_PATH.read_bytes()
        digest = hashlib.sha256(raw_bytes).hexdigest()
        self.assertEqual(digest, FROZEN_MOTIF_SHA256)

        raw_json = json.loads(raw_bytes.decode("utf-8"))
        _validate_motif_table_strict(raw_json, max_expansion_len=32)

        codec = StitchMotifCodec.load(MOTIF_PATH)
        suite = json.loads(RWB1_PATH.read_text(encoding="utf-8"))
        seqs = [list(t["ids"]) for t in suite["tasks"]]

        stats = codec.compression_stats(seqs)
        shorter = sum(1 for s in seqs if len(codec.compress_ids(s)) < len(s))

        self.assertEqual(stats["programs"], 40)
        self.assertEqual(stats["raw_tokens"], 1146)
        self.assertEqual(stats["compressed_tokens"], 1061)
        self.assertEqual(stats["tokens_saved"], 85)
        self.assertEqual(shorter, 15)
        self.assertEqual(stats["roundtrip_ok"], 40)
        self.assertTrue(stats["roundtrip_lossless"])

    def test_malformed_motif_table_rejected(self) -> None:
        # 1. Duplicate macro_id (both StitchMotifCodec and strict validator reject)
        dup_motifs = [
            CodecMotif(160, "m0", ("a", "b"), (10, 11), 5, 5),
            CodecMotif(160, "m1", ("c", "d"), (12, 13), 5, 5),
        ]
        with self.assertRaisesRegex(ValueError, "Duplicate macro_id"):
            StitchMotifCodec(dup_motifs, base_vocab_size=160)
        with self.assertRaisesRegex(ValueError, "Duplicate macro_id"):
            _validate_motif_table_strict(
                {
                    "base_vocab_size": 160,
                    "motifs": [m.to_dict() for m in dup_motifs],
                }
            )

        # 2. Base-vocab collision
        with self.assertRaisesRegex(ValueError, "collides"):
            StitchMotifCodec([CodecMotif(10, "bad", ("a",), (5,), 1, 0)], base_vocab_size=160)

        # 3. Self-reference
        with self.assertRaisesRegex(ValueError, "Cycle / self-reference"):
            _validate_motif_table_strict(
                {
                    "base_vocab_size": 160,
                    "motifs": [{"macro_id": 160, "token_ids": [14, 160]}],
                }
            )

        # 4. Mutual cycle (160 -> 161 -> 160)
        with self.assertRaisesRegex(ValueError, "Cycle / self-reference"):
            _validate_motif_table_strict(
                {
                    "base_vocab_size": 160,
                    "motifs": [
                        {"macro_id": 160, "token_ids": [14, 161]},
                        {"macro_id": 161, "token_ids": [15, 160]},
                    ],
                }
            )

        # 5. Unknown expansion token
        with self.assertRaisesRegex(ValueError, "unknown expansion token"):
            _validate_motif_table_strict(
                {
                    "base_vocab_size": 160,
                    "motifs": [{"macro_id": 160, "token_ids": [14, 999]}],
                }
            )
        with self.assertRaisesRegex(ValueError, "unknown expansion token"):
            _validate_motif_table_strict(
                {
                    "base_vocab_size": 160,
                    "motifs": [{"macro_id": 160, "token_ids": [-1, 15]}],
                }
            )

        # 6. Oversized expansion
        with self.assertRaisesRegex(ValueError, "exceeds max_expansion_len"):
            _validate_motif_table_strict(
                {
                    "base_vocab_size": 160,
                    "motifs": [{"macro_id": 160, "token_ids": [14] * 33}],
                },
                max_expansion_len=32,
            )

    def test_paired_prefix_drafting_off_vs_on_exact_greedy_parity(self) -> None:
        # Target sequence contains repeated stitch motif spans (including trailing return=2).
        target = [
            14,
            62,
            106,  # stitch_motif_01
            67,
            9,
            66,
            62,
            131,
            10,  # stitch_motif_02
            15,
            71,
            3,
            3,  # stitch_motif_00
            110,
            64,
            2,  # stitch_motif_04 (ends with return=2)
        ]
        cfg = BlockDraftConfig(vocab_size=160, bos_id=1, eos_id=2, block_size=8, max_seq_len=64)

        # Reference AR greedy baseline
        v_greedy = _CountingStubVerifier(target, vocab_size=160)
        greedy_out = autoregressive_masked_greedy_decode(v_greedy.ar_verifier, cfg)
        self.assertEqual(list(greedy_out), target)

        # Deliberately weak neural stub drafter (emits wrong token 99 so motif wins)
        drafter_calls_off = 0
        drafter_calls_on = 0

        def _draft_off(_prefix: Sequence[int], k: int) -> list[int]:
            nonlocal drafter_calls_off
            drafter_calls_off += 1
            return [99] * k

        def _draft_on(_prefix: Sequence[int], k: int) -> list[int]:
            nonlocal drafter_calls_on
            drafter_calls_on += 1
            return [99] * k

        # Arm A: motifs=OFF
        v_off = _CountingStubVerifier(target, vocab_size=160)
        ctrl_off = AdaptiveDraftController(k_initial=6, k_min=2, k_max=8)
        res_off = _run_block_with_exact_verifier(
            _draft_off,
            v_off,
            cfg,
            sig_id=0,
            adaptive_controller=ctrl_off,
            motif_table=None,
        )

        # Arm B: motifs=ON (loaded directly from frozen StitchMotifCodec)
        motif_table = StitchMotifCodec.load(MOTIF_PATH).to_prefix_motif_table()
        v_on = _CountingStubVerifier(target, vocab_size=160)
        ctrl_on = AdaptiveDraftController(k_initial=6, k_min=2, k_max=8)
        res_on = _run_block_with_exact_verifier(
            _draft_on,
            v_on,
            cfg,
            sig_id=0,
            adaptive_controller=ctrl_on,
            motif_table=motif_table,
        )

        # Bit-identical greedy parity across all 3 arms!
        self.assertEqual(res_off.token_ids, greedy_out)
        self.assertEqual(res_on.token_ids, greedy_out)

        # Counters tracked separately and accurately.
        self.assertEqual(res_off.motif_hits, 0)
        self.assertEqual(res_off.motif_accepted_tokens, 0)
        self.assertGreater(res_on.motif_hits, 0)
        self.assertGreater(res_on.motif_accepted_tokens, 0)
        self.assertGreater(res_on.accepted_tokens, res_off.accepted_tokens)
        self.assertLess(v_on.forward_passes, v_off.forward_passes)
        self.assertLess(v_on.forward_passes, v_greedy.forward_passes)
        self.assertEqual(res_on.rounds, v_on.forward_passes)
        self.assertEqual(res_off.rounds, v_off.forward_passes)
        self.assertGreater(res_off.drafted_tokens, 0)
        self.assertGreater(res_on.drafted_tokens, 0)
        self.assertLessEqual(drafter_calls_on, drafter_calls_off)

    def test_mismatched_motif_rejected_without_parity_loss(self) -> None:
        # Target diverges midway inside a known motif prefix [14, 62, 106].
        target = [14, 62, 44, 64, 2]
        cfg = BlockDraftConfig(vocab_size=160, bos_id=1, eos_id=2, block_size=6, max_seq_len=32)

        table = MacroPrefixMotifTable(
            min_prefix_len=2, max_prefix_len=4, min_count=1, min_confidence=0.9
        )
        table.ingest(0, (14, 62, 106, 67, 9))  # wrong continuation after (14, 62)

        v_ref = _CountingStubVerifier(target, vocab_size=160)
        expected = autoregressive_masked_greedy_decode(v_ref.ar_verifier, cfg)

        v_on = _CountingStubVerifier(target, vocab_size=160)
        res = _run_block_with_exact_verifier(
            lambda _p, k: [99] * k,
            v_on,
            cfg,
            sig_id=0,
            motif_table=table,
        )
        self.assertEqual(res.token_ids, expected)
        self.assertEqual(res.motif_hits, 1)
        self.assertEqual(res.motif_accepted_tokens, 0)
        self.assertEqual(res.rounds, v_on.forward_passes)

    def test_eval_dflash_cli_has_paired_toggle_flags(self) -> None:
        src = EVAL_DFLASH_PATH.read_text(encoding="utf-8")
        tree = ast.parse(src)
        func_names = {node.name for node in tree.body if isinstance(node, ast.FunctionDef)}
        self.assertIn("_summarize_dflash_arm", func_names)
        self.assertIn("_build_motif_ablation_summary", func_names)
        for token in (
            "--disable-motifs",
            "--motif-ablation",
            "proposed_tokens",
            "accepted_tokens",
            "motif_accepted_tokens",
            "verifier_forward_passes",
            "wall_ms",
            "greedy_parity_ok",
            "motif_ablation",
        ):
            self.assertIn(token, src)


if __name__ == "__main__":
    unittest.main()
