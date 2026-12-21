"""CPU-only unit tests for Wave 5 Pillar #3 (`CompiledStepBudgetCache` & `LowerKvPrefixCache`)."""

from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path
from typing import Any

from vectorcompiler.mlx_runtime import (
    CompiledStepBudgetCache,
    LowerKvPrefixCache,
    MlxQwenResidualBackend,
)


class _MockTensor:
    """Pure-stdlib multi-dim tensor supporting `.shape` and axis-1/axis-2 slicing."""

    def __init__(self, data: list[Any], shape: tuple[int, ...]) -> None:
        self.data = data
        self.shape = shape

    def __getitem__(self, key: Any) -> _MockTensor:
        if len(self.shape) == 4:
            # Slice [:, :, :p_len, :] along axis 2
            _, _, s_t, _ = key
            assert isinstance(s_t, slice)
            b, h, _t, d = self.shape
            sliced = [[[row for row in head[s_t]] for head in batch] for batch in self.data]
            new_t = len(sliced[0][0]) if b > 0 and h > 0 else 0
            return _MockTensor(sliced, (b, h, new_t, d))
        if len(self.shape) == 3:
            # Slice [:, :p_len, :] along axis 1
            _, s_t, _ = key
            assert isinstance(s_t, slice)
            b, _t, d = self.shape
            sliced = [[row for row in batch[s_t]] for batch in self.data]
            new_t = len(sliced[0]) if b > 0 else 0
            return _MockTensor(sliced, (b, new_t, d))
        raise AssertionError(f"Unsupported mock tensor rank {len(self.shape)}")


def _make_kv_tensor(seq: list[int], *, layer: int, kind: int) -> _MockTensor:
    # Shape [1, 2, T, 2] where each position encodes (tok, layer * 10 + kind)
    t_len = len(seq)
    heads = [[[tok + head * 100, layer * 10 + kind] for tok in seq] for head in range(2)]
    return _MockTensor([heads], (1, 2, t_len, 2))


def _make_h_tensor(seq: list[int], *, layer_end: int) -> _MockTensor:
    # Shape [1, T, 2]
    rows = [[tok, layer_end] for tok in seq]
    return _MockTensor([rows], (1, len(seq), 2))


class CompiledStepBudgetCacheTest(unittest.TestCase):
    def test_byte_budget_lru_eviction_and_recency(self) -> None:
        cache = CompiledStepBudgetCache(max_bytes=100)
        compile_calls: list[str] = []

        def _make(name: str) -> Any:
            def _factory() -> str:
                compile_calls.append(name)
                return f"fn:{name}"

            return _factory

        self.assertEqual(cache.get_or_compile("k1", 40, _make("k1")), "fn:k1")
        self.assertEqual(cache.get_or_compile("k2", 40, _make("k2")), "fn:k2")
        self.assertEqual(cache.used_bytes, 80)

        # Hit k1 refreshes recency so k2 is now LRU
        self.assertEqual(cache.get_or_compile("k1", 40, _make("k1")), "fn:k1")
        self.assertEqual(compile_calls, ["k1", "k2"])

        # Adding k3 (50 bytes) exceeds 100 -> evicts k2 (40 bytes), keeping k1 + k3 = 90 bytes
        self.assertEqual(cache.get_or_compile("k3", 50, _make("k3")), "fn:k3")
        self.assertEqual(cache.used_bytes, 90)
        st = cache.stats()
        self.assertEqual(st["hits"], 1)
        self.assertEqual(st["misses"], 3)
        self.assertEqual(st["evictions"], 1)
        self.assertEqual(st["evicted_bytes"], 40)
        self.assertEqual(st["peak_bytes"], 90)

        # Oversized item (> max_bytes) bypasses cache without evicting existing entries
        self.assertEqual(cache.get_or_compile("huge", 150, _make("huge")), "fn:huge")
        self.assertEqual(cache.used_bytes, 90)
        self.assertEqual(len(cache), 2)
        self.assertEqual(cache.stats()["oversized_bypasses"], 1)

        # Invalidate and clear
        self.assertTrue(cache.invalidate("k1"))
        self.assertEqual(cache.used_bytes, 50)
        cache.clear()
        self.assertEqual(cache.used_bytes, 0)

    def test_from_megabytes_and_validation(self) -> None:
        c = CompiledStepBudgetCache.from_megabytes(2.0)
        self.assertEqual(c.max_bytes, 2 * 1024 * 1024)
        with self.assertRaises(ValueError):
            CompiledStepBudgetCache(0)
        with self.assertRaises(ValueError):
            CompiledStepBudgetCache.from_megabytes(-1.0)


class LowerKvPrefixCacheTest(unittest.TestCase):
    def test_prefix_matching_slicing_and_equivalence(self) -> None:
        cache = LowerKvPrefixCache()
        layer_end = 3
        prompt_a = [10, 20, 30, 40, 50]
        kv_a = [
            (
                _make_kv_tensor(prompt_a, layer=li, kind=0),
                _make_kv_tensor(prompt_a, layer=li, kind=1),
            )
            for li in range(layer_end)
        ]
        h_a = _make_h_tensor(prompt_a, layer_end=layer_end)
        cache.store(prompt_a, kv_a, layer_end=layer_end, h_lo=h_a, has_lora=False)

        # Incoming prompt shares first 3 tokens [10, 20, 30]
        prompt_b = [10, 20, 30, 99, 100]
        sliced_kv, sliced_h, p_len = cache.match(prompt_b, layer_end=layer_end)
        self.assertEqual(p_len, 3)
        assert sliced_kv is not None and sliced_h is not None
        self.assertEqual(len(sliced_kv), layer_end)
        self.assertEqual(sliced_kv[0][0].shape, (1, 2, 3, 2))
        self.assertEqual(sliced_h.shape, (1, 3, 2))

        # Verify numerical equivalence with running full prompt_b from scratch:
        # suffix runs ONLY on prompt_b[3:] = [99, 100] and concatenates with sliced prefix
        suffix = prompt_b[p_len:]
        h_suffix = _make_h_tensor(suffix, layer_end=layer_end)
        reused_h_rows = sliced_h.data[0] + h_suffix.data[0]
        fresh_h_rows = _make_h_tensor(prompt_b, layer_end=layer_end).data[0]
        self.assertEqual(reused_h_rows, fresh_h_rows)

        for li in range(layer_end):
            k_suf = _make_kv_tensor(suffix, layer=li, kind=0)
            reused_k_head0 = sliced_kv[li][0].data[0][0] + k_suf.data[0][0]
            fresh_k_head0 = _make_kv_tensor(prompt_b, layer=li, kind=0).data[0][0]
            self.assertEqual(reused_k_head0, fresh_k_head0)

        # Disjoint prompt misses cleanly
        miss_kv, miss_h, miss_p = cache.match([7, 8, 9], layer_end=layer_end)
        self.assertIsNone(miss_kv)
        self.assertIsNone(miss_h)
        self.assertEqual(miss_p, 0)

        # Layer mismatch misses cleanly
        _, _, wrong_layer_p = cache.match(prompt_b, layer_end=layer_end + 1)
        self.assertEqual(wrong_layer_p, 0)

        st = cache.stats()
        self.assertEqual(st["hits"], 1)
        self.assertEqual(st["misses"], 2)
        self.assertEqual(st["reused_tokens"], 3)

    def test_lora_guard_and_backend_opt_in_defaults(self) -> None:
        cache = LowerKvPrefixCache()
        ids = [1, 2, 3]
        kv = [(_make_kv_tensor(ids, layer=0, kind=0), _make_kv_tensor(ids, layer=0, kind=1))]
        cache.store(ids, kv, layer_end=1, h_lo=_make_h_tensor(ids, layer_end=1), has_lora=True)

        # Default require_no_lora=True refuses LoRA-polluted lower KV for base-model readout
        _, _, p_strict = cache.match(ids, layer_end=1, require_no_lora=True)
        self.assertEqual(p_strict, 0)
        # Opting out allows matching
        _, _, p_relaxed = cache.match(ids, layer_end=1, require_no_lora=False)
        self.assertEqual(p_relaxed, 3)

        cache.clear()
        self.assertEqual(cache.stats()["cached_tokens"], 0)

        # Backend defaults remain 100% opt-in (zero MLX import triggered at __init__)
        default_be = MlxQwenResidualBackend("/nonexistent/model")
        self.assertIsNone(default_be.lower_kv_cache)
        self.assertIsNone(default_be.compile_budget_cache)

        optin_be = MlxQwenResidualBackend(
            "/nonexistent/model",
            reuse_lower_kv=True,
            compile_decode_budget_mb=4.0,
        )
        self.assertIsNotNone(optin_be.lower_kv_cache)
        self.assertIsNotNone(optin_be.compile_budget_cache)
        assert optin_be.compile_budget_cache is not None
        self.assertEqual(optin_be.compile_budget_cache.max_bytes, 4 * 1024 * 1024)

    def test_split_kv_persistence_roundtrip_dedup_and_tamper(self) -> None:
        with tempfile.TemporaryDirectory() as tmpd:
            kv_dir = Path(tmpd) / "lower_kv"
            ids = [10, 20, 30, 40]
            kv = [
                (_make_kv_tensor(ids, layer=0, kind=0), _make_kv_tensor(ids, layer=0, kind=1)),
                (_make_kv_tensor(ids, layer=1, kind=0), _make_kv_tensor(ids, layer=1, kind=1)),
            ]
            h = _make_h_tensor(ids, layer_end=2)
            cache = LowerKvPrefixCache(persist_dir=kv_dir, auto_persist=True)
            cache.store(ids, kv, layer_end=2, h_lo=h, has_lora=False)

            meta_path = kv_dir / "meta.json"
            self.assertTrue(meta_path.is_file())
            bins = list((kv_dir / "data").glob("*.bin"))
            self.assertEqual(len(bins), 1)
            ino = bins[0].stat().st_ino

            # Storing identical tensors skips rewriting the immutable blob
            cache.save_split()
            self.assertEqual(bins[0].stat().st_ino, ino)

            # Fresh instance auto-loads persisted state
            reloaded = LowerKvPrefixCache(persist_dir=kv_dir)
            self.assertEqual(reloaded.stats()["cached_tokens"], 4)
            self.assertEqual(reloaded.stats()["layer_end"], 2)

            # Tamper blob -> fail-closed invalidation
            bins[0].write_bytes(b"TAMPERED")
            bad = LowerKvPrefixCache(persist_dir=kv_dir)
            self.assertEqual(bad.stats()["cached_tokens"], 0)
            self.assertEqual(bad.stats()["invalidations"], 1)

            # Tamper meta.json -> fail-closed invalidation
            meta = json.loads(meta_path.read_text(encoding="utf-8"))
            meta["token_ids"] = [99, 99, 99]
            meta_path.write_text(json.dumps(meta), encoding="utf-8")
            bad2 = LowerKvPrefixCache(persist_dir=kv_dir)
            self.assertEqual(bad2.stats()["cached_tokens"], 0)
            self.assertEqual(bad2.stats()["invalidations"], 1)


if __name__ == "__main__":
    unittest.main()
