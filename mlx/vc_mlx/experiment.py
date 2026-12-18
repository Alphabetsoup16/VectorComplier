"""Shared MLX experiment acceleration: precomputed teachers, parallel binary eval, and leak-free I/O."""

from __future__ import annotations

import json
import re
from collections.abc import Callable
from concurrent.futures import ThreadPoolExecutor
from contextlib import ExitStack
from pathlib import Path
from queue import Queue
from typing import Any, TypeVar

import mlx.core as mx
import numpy as np

T = TypeVar("T")
R = TypeVar("R")


def write_clean_json(path: Path, payload: Any) -> None:
    """Serialize JSON and fail closed if any host home/user path leaked into output."""
    raw = json.dumps(payload, indent=2) + "\n"
    if re.search(r"/(Users|home)/", raw):
        raise ValueError(f"Refusing to write {path.name} containing host path")
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(raw, encoding="utf-8")


def precompute_typed_teacher(
    rows: list[dict[str, Any]],
    enc: Any,
    *,
    num_slots: int = 8,
    batch_size: int = 256,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Run frozen `TypedSpecEncoder` once across `rows` returning compact `f16` `(z, parts, mask)`."""
    n = len(rows)
    if n == 0:
        return (
            np.zeros((0, 256), dtype=np.float16),
            np.zeros((0, num_slots, 256), dtype=np.float16),
            np.zeros((0, num_slots), dtype=np.float32),
        )
    z_chunks: list[np.ndarray] = []
    parts_chunks: list[np.ndarray] = []
    mask_chunks: list[np.ndarray] = []
    for s in range(0, n, batch_size):
        sub = rows[s : s + batch_size]
        feats = np.stack([x["feats"] for x in sub], axis=0)
        fmask = np.stack([x["mask"] for x in sub], axis=0)
        sigs = np.asarray([x["sig_id"] for x in sub], dtype=np.int32)
        z_t, parts_t = enc.encode_with_parts(mx.array(feats), mx.array(fmask), mx.array(sigs))
        mx.eval(z_t, parts_t)
        z_chunks.append(np.array(z_t.astype(mx.float16)))
        parts_chunks.append(np.array(parts_t[:, :num_slots, :].astype(mx.float16)))
        mask_chunks.append(fmask[:, :num_slots].astype(np.float32))
    return (
        np.concatenate(z_chunks, axis=0),
        np.concatenate(parts_chunks, axis=0),
        np.concatenate(mask_chunks, axis=0),
    )


def parallel_eval_tasks(
    tasks: list[T],
    worker_fn: Callable[[Any, int, T], R],
    *,
    client_factory: Callable[[], Any],
    max_workers: int = 6,
) -> list[R]:
    """Evaluate `tasks` concurrently across a bounded pool of persistent Manifold/Latent sessions."""
    if not tasks:
        return []
    n_workers = max(1, min(max_workers, len(tasks)))
    results: list[R | None] = [None] * len(tasks)
    with ExitStack() as stack:
        pool: Queue[Any] = Queue()
        for _ in range(n_workers):
            pool.put(stack.enter_context(client_factory()))

        def _run_one(item: tuple[int, T]) -> None:
            idx, task = item
            client = pool.get()
            try:
                results[idx] = worker_fn(client, idx, task)
            finally:
                pool.put(client)

        with ThreadPoolExecutor(max_workers=n_workers) as ex:
            list(ex.map(_run_one, enumerate(tasks)))

    return [r for r in results if r is not None]
