"""Unit tests for Wave 5 Pillar #1 (`block_drafter.py`) — greedy parity & integrations."""

from __future__ import annotations

import math
import random
import unittest
from collections.abc import Callable, Sequence

from vectorcompiler.adaptive_spec import AdaptiveDraftController, MacroPrefixMotifTable
from vectorcompiler.block_drafter import (
    BlockDraftConfig,
    autoregressive_masked_greedy_decode,
    block_speculative_decode,
    masked_greedy_argmax,
    verify_block_greedy,
)


class _CausalMockHarness:
    """Pairs an exact causal logit oracle with both autoregressive and parallel block verifiers."""

    def __init__(
        self,
        vocab_size: int = 24,
        *,
        seed: int = 1,
        eos_id: int = 0,
        eos_at_step: int | None = None,
        adversarial_ties: bool = False,
        dynamic_mask: bool = True,
    ) -> None:
        self.vocab_size = vocab_size
        self.seed = seed
        self.eos_id = eos_id
        self.eos_at_step = eos_at_step
        self.adversarial_ties = adversarial_ties
        self.dynamic_mask = dynamic_mask
        self.verifier_calls = 0

    def row_for(self, prefix: Sequence[int]) -> list[float]:
        t = tuple(int(x) for x in prefix)
        rng = random.Random((self.seed * 1_000_003) ^ hash(t))
        row = [rng.uniform(-4.0, 4.0) for _ in range(self.vocab_size)]
        if self.adversarial_ties and self.vocab_size >= 6:
            row[2] = 6.0
            row[4] = 6.0
            row[5] = math.nan
        if self.eos_at_step is not None and (len(t) - 1) >= self.eos_at_step:
            row[self.eos_id] = 100.0
        return row

    def mask_for(self, prefix: Sequence[int]) -> list[bool] | None:
        if not self.dynamic_mask:
            return None
        # Dynamic stack-like mask depending on sequence length and last token parity
        step = len(prefix)
        last = int(prefix[-1]) if prefix else 0
        mask = [
            (idx % 2 == (step + last) % 2) or idx == self.eos_id for idx in range(self.vocab_size)
        ]
        # Disallow EOS before step 3 unless eos_at_step overrides
        if step < 3 and (self.eos_at_step is None or step - 1 < self.eos_at_step):
            mask[self.eos_id] = False
        return mask

    def ar_verifier(self, seq: Sequence[int]) -> list[list[float]]:
        return [self.row_for(seq)]

    def make_parallel_verifier(
        self, committed_ref: list[int]
    ) -> Callable[[Sequence[int]], list[list[float]]]:
        def _verify(full_seq: Sequence[int]) -> list[list[float]]:
            self.verifier_calls += 1
            p_len = committed_ref[0]
            b = len(full_seq) - p_len
            return [self.row_for(full_seq[: p_len + j]) for j in range(b + 1)]

        return _verify


class BlockDrafterParityTest(unittest.TestCase):
    def test_verify_block_full_partial_zero_and_early_eos(self) -> None:
        harness = _CausalMockHarness(
            vocab_size=16, seed=7, eos_id=0, eos_at_step=12, dynamic_mask=True
        )
        cfg = BlockDraftConfig(block_size=4, max_seq_len=20, vocab_size=16, bos_id=1, eos_id=0)
        gold = autoregressive_masked_greedy_decode(
            harness.ar_verifier, cfg, mask_fn=harness.mask_for
        )
        self.assertGreaterEqual(len(gold), 6)

        prefix = (1,)

        def _parallel(full_seq: Sequence[int]) -> list[list[float]]:
            b = len(full_seq) - len(prefix)
            return [harness.row_for(full_seq[: len(prefix) + j]) for j in range(b + 1)]

        # 1. Full acceptance -> emits B + 1 = 5 tokens in ONE verifier pass!
        step_full = verify_block_greedy(
            prefix,
            gold[:4],
            verifier_fn=_parallel,
            mask_fn=harness.mask_for,
            eos_id=0,
        )
        self.assertEqual(step_full.accepted_draft_tokens, 4)
        self.assertTrue(step_full.bonus_emitted)
        self.assertEqual(step_full.emitted_tokens, gold[:5])

        # 2. Partial acceptance (first 2 match, 3rd mismatches) -> emits 3 tokens (2 + correction)
        bad_3rd = (gold[2] + 1) % 16
        step_partial = verify_block_greedy(
            prefix,
            (gold[0], gold[1], bad_3rd, gold[3]),
            verifier_fn=_parallel,
            mask_fn=harness.mask_for,
            eos_id=0,
        )
        self.assertEqual(step_partial.accepted_draft_tokens, 2)
        self.assertFalse(step_partial.bonus_emitted)
        self.assertEqual(step_partial.emitted_tokens, gold[:3])

        # 3. Zero acceptance -> emits 1 exact verifier token
        bad_0 = (gold[0] + 1) % 16
        step_zero = verify_block_greedy(
            prefix,
            (bad_0, bad_0, bad_0, bad_0),
            verifier_fn=_parallel,
            mask_fn=harness.mask_for,
            eos_id=0,
        )
        self.assertEqual(step_zero.accepted_draft_tokens, 0)
        self.assertEqual(step_zero.emitted_tokens, gold[:1])

        # 4. Early EOS inside block -> stops immediately without emitting bonus tokens past EOS
        eos_harness = _CausalMockHarness(
            vocab_size=16, seed=9, eos_id=0, eos_at_step=2, dynamic_mask=True
        )
        eos_gold = autoregressive_masked_greedy_decode(
            eos_harness.ar_verifier, cfg, mask_fn=eos_harness.mask_for
        )
        self.assertEqual(eos_gold[-1], 0)
        self.assertEqual(len(eos_gold), 3)

        def _eos_parallel(full_seq: Sequence[int]) -> list[list[float]]:
            b = len(full_seq) - len(prefix)
            return [eos_harness.row_for(full_seq[: len(prefix) + j]) for j in range(b + 1)]

        step_eos = verify_block_greedy(
            prefix,
            (*eos_gold, 5, 6),
            verifier_fn=_eos_parallel,
            mask_fn=eos_harness.mask_for,
            eos_id=0,
        )
        self.assertTrue(step_eos.stopped)
        self.assertFalse(step_eos.bonus_emitted)
        self.assertEqual(step_eos.emitted_tokens, eos_gold)

    def test_exhaustive_greedy_parity_across_random_and_adversarial_drafters(self) -> None:
        for seed in range(1, 13):
            vocab_size = 20
            cfg = BlockDraftConfig(
                block_size=4 + (seed % 5),
                max_seq_len=24,
                vocab_size=vocab_size,
                bos_id=1,
                eos_id=0,
            )
            harness = _CausalMockHarness(
                vocab_size=vocab_size,
                seed=seed,
                eos_id=0,
                eos_at_step=18 if seed % 2 == 0 else None,
                adversarial_ties=(seed % 3 == 0),
                dynamic_mask=True,
            )
            reference = autoregressive_masked_greedy_decode(
                harness.ar_verifier, cfg, mask_fn=harness.mask_for
            )

            # Test 4 distinct drafter behaviors: oracle, noisy-50%, adversarial-invalid, random
            for mode in ("oracle", "noisy", "adversarial_masked_out", "random"):
                rng = random.Random(seed * 97 + hash(mode))
                committed_len = [1]

                def _drafter(
                    prefix: Sequence[int],
                    k: int,
                    _mode: str = mode,
                    _rng: random.Random = rng,
                    _ref: tuple[int, ...] = reference,
                    _clen: list[int] = committed_len,
                    _harness: _CausalMockHarness = harness,
                    _vocab: int = vocab_size,
                ) -> list[int]:
                    _clen[0] = len(prefix)
                    pos = len(prefix) - 1
                    if _mode == "oracle":
                        return [_ref[pos + j] for j in range(k) if (pos + j) < len(_ref)]
                    if _mode == "noisy":
                        return [
                            (
                                _ref[pos + j]
                                if ((pos + j) < len(_ref) and _rng.random() < 0.6)
                                else _rng.randrange(_vocab)
                            )
                            for j in range(k)
                        ]
                    if _mode == "adversarial_masked_out":
                        # Deliberately propose tokens forbidden by mask_for
                        out: list[int] = []
                        m = _harness.mask_for(prefix) or [True] * _vocab
                        bad = next((i for i, ok in enumerate(m) if not ok), 0)
                        out.extend([bad] * k)
                        return out
                    return [_rng.randrange(_vocab) for _ in range(k)]

                res = block_speculative_decode(
                    _drafter,
                    harness.make_parallel_verifier(committed_len),
                    cfg,
                    mask_fn=harness.mask_for,
                )
                self.assertEqual(
                    res.token_ids,
                    reference,
                    f"Parity mismatch for seed={seed}, mode={mode}",
                )
                if mode == "oracle" and len(reference) >= cfg.block_size + 1:
                    self.assertGreater(res.emitted_per_round, 2.0)
                    self.assertGreaterEqual(res.accept_rate, 0.99)

    def test_adaptive_controller_and_motif_table_integration(self) -> None:
        cfg = BlockDraftConfig(block_size=4, max_seq_len=20, vocab_size=24, bos_id=1, eos_id=0)
        harness = _CausalMockHarness(
            vocab_size=24, seed=42, eos_id=0, eos_at_step=16, dynamic_mask=True
        )
        reference = autoregressive_masked_greedy_decode(
            harness.ar_verifier, cfg, mask_fn=harness.mask_for
        )

        # Seed motif table with the exact program prefix for sig_id=3
        motif_table = MacroPrefixMotifTable(max_prefix_len=4, min_count=2, min_confidence=0.9)
        full_prog = (1, *reference)
        motif_table.ingest(sig_id=3, token_ids=full_prog)
        motif_table.ingest(sig_id=3, token_ids=full_prog)

        ctrl = AdaptiveDraftController(
            k_min=2,
            k_max=8,
            k_initial=3,
            cooldown_steps=1,
            min_updates=1,
        )

        drafter_calls = 0
        committed_len = [1]

        def _tracking_verifier(full_seq: Sequence[int]) -> list[list[float]]:
            p_len = committed_len[0]
            b = len(full_seq) - p_len
            return [harness.row_for(full_seq[: p_len + j]) for j in range(b + 1)]

        def _drafter(prefix: Sequence[int], k: int) -> list[int]:
            nonlocal drafter_calls
            drafter_calls += 1
            return [0] * k

        # Wrap mask_fn to also record exact committed prefix length at start of each block
        # (since motif hits may skip calling _drafter completely!).
        orig_suggest = motif_table.suggest

        def _suggest_hook(
            sig_id: int, prefix: Sequence[int], max_tokens: int = 8
        ) -> tuple[int, ...]:
            committed_len[0] = len(prefix)
            return orig_suggest(sig_id, prefix, max_tokens=max_tokens)

        motif_table.suggest = _suggest_hook  # type: ignore[method-assign]
        res = block_speculative_decode(
            _drafter,
            _tracking_verifier,
            cfg,
            mask_fn=harness.mask_for,
            sig_id=3,
            adaptive_controller=ctrl,
            motif_table=motif_table,
        )

        self.assertEqual(res.token_ids, reference)
        self.assertGreater(res.motif_hits, 0)
        self.assertGreater(res.motif_accepted_tokens, 0)
        # Motif table covered full K on most/all rounds -> minimal or zero neural drafter calls
        self.assertLessEqual(drafter_calls, 1)
        # AdaptiveDraftController grew K upward due to 100% acceptance
        self.assertGreater(ctrl.current_k, 3)
        self.assertGreater(motif_table.stats()["accepted_tokens"], 0)

    def test_masked_greedy_argmax_guards(self) -> None:
        self.assertEqual(masked_greedy_argmax([1.0, 5.0, 5.0], [True, True, True]), 1)
        self.assertEqual(masked_greedy_argmax([1.0, 9.0, 2.0], [True, False, True]), 2)
        with self.assertRaises(ValueError):
            masked_greedy_argmax([1.0, 2.0], [False, False])
        with self.assertRaises(ValueError):
            masked_greedy_argmax([1.0, 2.0], [True])


if __name__ == "__main__":
    unittest.main()
