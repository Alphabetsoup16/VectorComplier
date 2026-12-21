#!/usr/bin/env python3
"""Benchmark 3FS-inspired split `data/ + meta.json` persistence vs monolithic JSON."""

from __future__ import annotations

import json
import statistics
import sys
import tempfile
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT / "sdk" / "python") not in sys.path:
    sys.path.insert(0, str(ROOT / "sdk" / "python"))

from vectorcompiler.mlx_runtime import LowerKvPrefixCache  # noqa: E402
from vectorcompiler.ratchet_cache import WasmRatchetCache  # noqa: E402


def _dir_size(path: Path) -> int:
    return sum(p.stat().st_size for p in path.rglob("*") if p.is_file())


def main() -> None:
    with tempfile.TemporaryDirectory() as tmpd:
        base = Path(tmpd)

        # 1. WasmRatchetCache: 128 cached artifacts + incremental update write amplification
        rc_json_path = base / "ratchet.json"
        rc_split_dir = base / "ratchet_split"
        rc = WasmRatchetCache(max_entries=256, require_verified=True)
        for idx in range(128):
            ir = {
                "program_ir_version": 2,
                "export_name": "run",
                "kernel_id": idx,
                "func": {
                    "sig": {"params": ["i32", "i32"], "results": ["i32"]},
                    "locals": [],
                    "body": [
                        {"op": "local_get", "index": 0},
                        {"op": "local_get", "index": 1},
                        {"op": "i32_add"},
                        {"op": "return"},
                    ],
                },
            }
            wasm = b"\x00asm\x01\x00\x00\x00" + (f"kernel-{idx:04d}".encode() * 12)
            rc.put(
                f"Compute kernel_{idx}(10, 20)",
                ir_module=ir,
                wasm_bytes=wasm,
                verified=True,
                decode_ms=150.0,
            )

        rc.save(rc_json_path)
        rc.save_split(rc_split_dir)
        json_size = rc_json_path.stat().st_size
        split_meta_size = (rc_split_dir / "meta.json").stat().st_size
        split_total_size = _dir_size(rc_split_dir)

        json_save_ms, split_save_ms = [], []
        json_load_ms, split_load_ms = [], []
        for _ in range(10):
            # Incremental single-entry update write cost
            t0 = time.perf_counter()
            rc.save(rc_json_path)
            json_save_ms.append((time.perf_counter() - t0) * 1000.0)

            t0 = time.perf_counter()
            rc.save_split(rc_split_dir)
            split_save_ms.append((time.perf_counter() - t0) * 1000.0)

            r_j = WasmRatchetCache(max_entries=256, require_verified=True)
            t0 = time.perf_counter()
            assert r_j.load(rc_json_path) == 128
            json_load_ms.append((time.perf_counter() - t0) * 1000.0)

            r_s = WasmRatchetCache(max_entries=256, require_verified=True)
            t0 = time.perf_counter()
            assert r_s.load_split(rc_split_dir) == 128
            split_load_ms.append((time.perf_counter() - t0) * 1000.0)

        # 2. LowerKvPrefixCache: 20-layer Qwen3-14B-shaped KV cache (scaled seq=48, kv_heads=8, hd=128 f16)
        rng = np.random.default_rng(7)
        kv_dir = base / "lower_kv"
        layer_end = 20
        seq_len = 48
        tok_ids = list(range(100, 100 + seq_len))
        kv_lower = [
            (
                rng.standard_normal((1, 8, seq_len, 128)).astype(np.float16),
                rng.standard_normal((1, 8, seq_len, 128)).astype(np.float16),
            )
            for _ in range(layer_end)
        ]
        h_lo = rng.standard_normal((1, seq_len, 5120)).astype(np.float16)

        kvc = LowerKvPrefixCache()
        kvc.store(tok_ids, kv_lower, layer_end=layer_end, h_lo=h_lo, has_lora=False)
        t0 = time.perf_counter()
        kvc.save_split(kv_dir)
        kv_cold_save_ms = (time.perf_counter() - t0) * 1000.0

        t0 = time.perf_counter()
        kvc.save_split(kv_dir)
        kv_dedup_save_ms = (time.perf_counter() - t0) * 1000.0

        kv_load_ms = []
        for _ in range(10):
            kvc2 = LowerKvPrefixCache()
            t0 = time.perf_counter()
            assert kvc2.load_split(kv_dir)
            kv_load_ms.append((time.perf_counter() - t0) * 1000.0)

        kv_total_bytes = _dir_size(kv_dir)
        kv_meta_bytes = (kv_dir / "meta.json").stat().st_size

    report = {
        "schema_version": 1,
        "suite": "split_persistence_3fs_benchmark",
        "ratchet_cache_128_entries": {
            "json_file_bytes": json_size,
            "split_meta_bytes": split_meta_size,
            "split_total_bytes": split_total_size,
            "json_save_p50_ms": round(statistics.median(json_save_ms), 3),
            "split_save_dedup_p50_ms": round(statistics.median(split_save_ms), 3),
            "json_load_p50_ms": round(statistics.median(json_load_ms), 3),
            "split_load_p50_ms": round(statistics.median(split_load_ms), 3),
            "save_speedup_x": round(
                statistics.median(json_save_ms) / statistics.median(split_save_ms), 2
            ),
            "meta_size_reduction_x": round(json_size / max(1, split_meta_size), 2),
        },
        "lower_kv_prefix_20L_seq48_f16": {
            "total_bytes": kv_total_bytes,
            "meta_bytes": kv_meta_bytes,
            "cold_save_ms": round(kv_cold_save_ms, 3),
            "dedup_save_ms": round(kv_dedup_save_ms, 3),
            "load_p50_ms": round(statistics.median(kv_load_ms), 3),
        },
    }
    out_path = ROOT / "benchmarks" / "results" / "split_persistence_3fs_results.json"
    out_path.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
