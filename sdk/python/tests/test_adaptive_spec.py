"""Unit tests for Wave 5 Pillar #2 (`AdaptiveDraftController` & `MacroPrefixMotifTable`)."""

from __future__ import annotations

import unittest

from vectorcompiler.adaptive_spec import AdaptiveDraftController, MacroPrefixMotifTable


class AdaptiveDraftControllerTest(unittest.TestCase):
    def test_ema_hysteresis_cooldown_and_bounds(self) -> None:
        ctrl = AdaptiveDraftController(
            k_min=2,
            k_max=6,
            k_initial=4,
            alpha_ema=0.5,
            up_threshold=0.75,
            down_threshold=0.45,
            cooldown_steps=2,
            min_updates=2,
        )
        self.assertEqual(ctrl.current_k, 4)

        # First update below min_updates does not adjust K even at 100% acceptance
        self.assertEqual(ctrl.update(4, 4), 4)
        self.assertAlmostEqual(ctrl.ema_accept_rate or 0.0, 1.0, places=6)

        # Second update meets min_updates + cooldown -> increments K to 5
        self.assertEqual(ctrl.update(4, 4), 5)

        # Immediately next step is inside cooldown (steps_since_change == 1 < 2) -> stays 5
        self.assertEqual(ctrl.update(5, 5), 5)

        # Next step exits cooldown -> increments K to k_max = 6
        self.assertEqual(ctrl.update(5, 5), 6)

        # Further high acceptance remains bounded at k_max = 6
        self.assertEqual(ctrl.update(6, 6), 6)
        self.assertEqual(ctrl.update(6, 6), 6)
        self.assertEqual(ctrl.current_k, 6)

        # Deadband hysteresis: bring EMA into (0.45, 0.75) -> K stays 6
        # EMA was 1.0; step_rate=0.25 -> EMA = 0.5*0.25 + 0.5*1.0 = 0.625 (in deadband)
        self.assertEqual(ctrl.update(1, 4), 6)
        self.assertAlmostEqual(ctrl.ema_accept_rate or 0.0, 0.625, places=6)
        # Another 0.50 step -> EMA = 0.5625 (still in deadband)
        self.assertEqual(ctrl.update(2, 4), 6)

        # Sustained low acceptance drops EMA <= 0.45 and decrements down to k_min = 2
        for _ in range(12):
            ctrl.update(0, 4)
        self.assertEqual(ctrl.current_k, 2)
        stats = ctrl.stats()
        self.assertGreater(stats["increases"], 0)
        self.assertGreater(stats["decreases"], 0)

        # Reset restores initial state
        ctrl.reset()
        self.assertEqual(ctrl.current_k, 4)
        self.assertIsNone(ctrl.ema_accept_rate)
        self.assertEqual(ctrl.stats()["updates"], 0)

    def test_latency_ceilings_clamp_and_block_growth(self) -> None:
        # Hard max_verify_ms ceiling immediately steps K down despite 100% acceptance
        hard = AdaptiveDraftController(
            k_min=1,
            k_max=8,
            k_initial=4,
            cooldown_steps=3,
            min_updates=3,
            max_verify_ms=10.0,
        )
        self.assertEqual(hard.update(4, 4, verify_ms=15.0), 3)
        self.assertEqual(hard.stats()["latency_clamps"], 1)

        # Soft target_latency_ms blocks growth when EMA verify_ms exceeds target
        soft = AdaptiveDraftController(
            k_min=1,
            k_max=8,
            k_initial=4,
            alpha_ema=0.5,
            cooldown_steps=1,
            min_updates=1,
            target_latency_ms=10.0,
        )
        # 11.0ms > 10.0ms target (but <= 12.5ms) -> blocks K increase at 100% acceptance
        self.assertEqual(soft.update(4, 4, verify_ms=11.0), 4)
        self.assertEqual(soft.update(4, 4, verify_ms=11.0), 4)
        # Exceeding 1.25x target triggers downward adjustment
        self.assertEqual(soft.update(4, 4, verify_ms=20.0), 3)
        self.assertEqual(soft.stats()["latency_clamps"], 1)

    def test_validation_and_dict_roundtrip(self) -> None:
        with self.assertRaises(ValueError):
            AdaptiveDraftController(k_min=0)
        with self.assertRaises(ValueError):
            AdaptiveDraftController(k_min=4, k_max=2)
        with self.assertRaises(ValueError):
            AdaptiveDraftController(down_threshold=0.8, up_threshold=0.6)

        ctrl = AdaptiveDraftController(
            k_min=1, k_max=6, k_initial=3, cooldown_steps=1, min_updates=1
        )
        ctrl.update(3, 3, verify_ms=4.5)
        ctrl.update(3, 3, verify_ms=4.0)
        restored = AdaptiveDraftController.from_dict(ctrl.to_dict())
        self.assertEqual(restored.stats(), ctrl.stats())
        self.assertEqual(restored.update(1, 4, verify_ms=5.0), ctrl.update(1, 4, verify_ms=5.0))


class MacroPrefixMotifTableTest(unittest.TestCase):
    def test_deterministic_motif_continuation_and_sig_isolation(self) -> None:
        table = MacroPrefixMotifTable(max_prefix_len=4, min_count=3, min_confidence=0.8)
        for _ in range(4):
            table.ingest(sig_id=7, token_ids=[10, 20, 30, 40, 50])

        # Exact deterministic continuation
        self.assertEqual(table.suggest(7, [10, 20], max_tokens=8), (30, 40, 50))
        # Respects max_tokens truncation
        self.assertEqual(table.suggest(7, [10, 20], max_tokens=2), (30, 40))
        # Isolated by sig_id
        self.assertEqual(table.suggest(8, [10, 20], max_tokens=8), ())

    def test_min_count_min_confidence_and_longest_prefix_precedence(self) -> None:
        table = MacroPrefixMotifTable(max_prefix_len=3, min_count=3, min_confidence=0.75)

        # Only 2 observations -> below min_count=3
        table.ingest_many([(1, [1, 2, 3]), {"sig_id": 1, "token_ids": [1, 2, 3]}])
        self.assertEqual(table.suggest(1, [1, 2]), ())

        # 3rd observation activates motif
        table.ingest(1, [1, 2, 3])
        self.assertEqual(table.suggest(1, [1, 2]), (3,))

        # Pollute shorter prefix (1, 2) with 2 conflicting paths so conf = 3/5 = 0.60 < 0.75
        table.ingest(1, [1, 2, 9])
        table.ingest(1, [1, 2, 9])
        self.assertEqual(table.suggest(1, [1, 2]), ())

        # More specific longer prefix (99, 1, 2) with 3 consistent hits still predicts 3
        for _ in range(3):
            table.ingest(1, [99, 1, 2, 3, 4])
        self.assertEqual(table.suggest(1, [99, 1, 2]), (3, 4))

    def test_deterministic_tie_breaking_and_cycle_bound(self) -> None:
        table = MacroPrefixMotifTable(max_prefix_len=2, min_count=2, min_confidence=0.5)
        table.ingest(0, [5, 20])
        table.ingest(0, [5, 10])
        # Exact 50/50 tie at min_confidence=0.5 -> smallest token ID (10) deterministically wins
        self.assertEqual(table.suggest(0, [5], max_tokens=1), (10,))

        # Cyclic sequence bounded cleanly by max_tokens
        cyc = MacroPrefixMotifTable(max_prefix_len=2, min_count=2, min_confidence=0.9)
        for _ in range(3):
            cyc.ingest(0, [1, 2, 1, 2, 1, 2])
        out = cyc.suggest(0, [1, 2], max_tokens=5)
        self.assertEqual(out, (1, 2, 1, 2, 1))

    def test_accounting_and_dict_roundtrip(self) -> None:
        table = MacroPrefixMotifTable(max_prefix_len=4, min_count=2, min_confidence=0.8)
        table.ingest_many([(3, [1, 2, 3, 4]), (3, [1, 2, 3, 4])])

        hit_tokens = table.suggest(3, [1, 2], max_tokens=4)
        self.assertEqual(hit_tokens, (3, 4))
        table.record_outcome(hit_tokens, [3, 4])

        miss_tokens = table.suggest(3, [99, 100], max_tokens=4)
        self.assertEqual(miss_tokens, ())
        table.record_outcome(2, 1)

        st = table.stats()
        self.assertEqual(st["lookups"], 2)
        self.assertEqual(st["hits"], 1)
        self.assertEqual(st["misses"], 1)
        self.assertAlmostEqual(st["hit_rate"], 0.5, places=6)
        self.assertEqual(st["accepted_tokens"], 3)
        self.assertAlmostEqual(st["acceptance_rate"], 0.75, places=6)

        reloaded = MacroPrefixMotifTable.from_dict(table.to_dict())
        self.assertEqual(reloaded.stats(), table.stats())
        self.assertEqual(reloaded.suggest(3, [1, 2], max_tokens=4), (3, 4))


if __name__ == "__main__":
    unittest.main()
