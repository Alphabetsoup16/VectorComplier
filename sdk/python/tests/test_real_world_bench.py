"""Tests for `RealWorldBench_v1`, `StitchMotifCodec`, and `examples/real_world_workflows.py`."""

from __future__ import annotations

import json
import unittest
from pathlib import Path

from vectorcompiler.motif_codec import StitchMotifCodec

ROOT = Path(__file__).resolve().parents[3]


class RealWorldBenchTest(unittest.TestCase):
    def test_suite_structure_and_categories(self) -> None:
        suite_path = ROOT / "benchmarks" / "real_world_bench_v1" / "suite.json"
        self.assertTrue(suite_path.is_file(), f"Missing {suite_path}")
        suite = json.loads(suite_path.read_text(encoding="utf-8"))
        self.assertEqual(suite["total_tasks"], 40)
        self.assertTrue(suite["all_verified_wasmtime"])
        self.assertEqual(suite["vocab_size"], 160)
        self.assertEqual(
            suite["categories"],
            {
                "financial_fixed_point": 10,
                "checksum_hash_codec": 10,
                "streaming_etl_slices": 10,
                "policy_agent_microkernels": 10,
            },
        )
        for task in suite["tasks"]:
            self.assertGreater(len(task["hidden_cases"]), 0)
            self.assertTrue(all(0 <= tid < 160 for tid in task["ids"]))

    def test_motif_codec_lossless_roundtrip_and_prefix_table(self) -> None:
        vocab = [f"tok_{i}" for i in range(160)]
        seqs = [[10, 11, 12, 13, 14, 15]] * 20 + [[10, 11, 12, 20, 21, 10, 11, 12]] * 15
        codec = StitchMotifCodec.mine_from_id_sequences(
            seqs, vocab, num_motifs=4, min_len=3, max_len=6, min_count=5, source="unit_test"
        )
        self.assertGreater(len(codec.motifs), 0)
        stats = codec.compression_stats(seqs)
        self.assertTrue(stats["roundtrip_lossless"])
        self.assertGreater(stats["tokens_saved"], 0)
        table = codec.to_prefix_motif_table()
        self.assertIsNotNone(table.suggest(0, (10, 11), max_tokens=4))


if __name__ == "__main__":
    unittest.main()
