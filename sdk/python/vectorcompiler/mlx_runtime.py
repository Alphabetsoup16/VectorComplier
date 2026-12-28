"""Local-LLM-first live latent compilation runtime (Apple Silicon MLX -> Manifold binary IPC)."""

from __future__ import annotations

import concurrent.futures
import hashlib
import itertools
import json
import math
import os
import re
import tempfile
import threading
import time
from collections import OrderedDict
from collections.abc import Callable, Hashable, Sequence
from pathlib import Path
from typing import Any, Protocol, TypeVar

from .client import ManifoldClient, ManifoldError, encode_slice_memory, ensure_model_asset
from .latent import LatentSession

_QWEN_PRETOK_RE = re.compile(
    r"(?i:'s|'t|'re|'ve|'m|'ll|'d)"
    r"|[^\r\nA-Za-z0-9]?[A-Za-z]+"
    r"|[0-9]"
    r"| ?[^\sA-Za-z0-9]+[\r\n]*"
    r"|\s*[\r\n]+"
    r"|\s+(?!\S)"
    r"|\s+"
)


def _qwen_bytes_to_unicode() -> dict[int, str]:
    bs = (
        list(range(ord("!"), ord("~") + 1))
        + list(range(ord("¡"), ord("¬") + 1))
        + list(range(ord("®"), ord("ÿ") + 1))
    )
    cs = bs[:]
    n = 0
    for b in range(256):
        if b not in bs:
            bs.append(b)
            cs.append(256 + n)
            n += 1
    return {b: chr(c) for b, c in zip(bs, cs, strict=True)}


class QwenBpeTokenizer:
    """Lightweight pure-Python Qwen3 byte-level BPE tokenizer (no `transformers` dep)."""

    def __init__(self, tokenizer_json_path: Path) -> None:
        raw_bytes = Path(tokenizer_json_path).read_bytes()
        self.sha256: str = hashlib.sha256(raw_bytes).hexdigest()
        tok_data = json.loads(raw_bytes.decode("utf-8"))
        vocab = tok_data["model"]["vocab"]
        merges_raw = tok_data["model"]["merges"]
        self._vocab: dict[str, int] = {str(k): int(v) for k, v in vocab.items()}
        self._inv_vocab: dict[int, str] = {v: k for k, v in self._vocab.items()}
        self._merges: dict[tuple[str, str], int] = {}
        for rank, entry in enumerate(merges_raw):
            parts = entry.split(" ") if isinstance(entry, str) else list(entry)
            if len(parts) == 2:
                self._merges[(parts[0], parts[1])] = rank
        self._byte_to_unicode: dict[int, str] = _qwen_bytes_to_unicode()
        self._unicode_to_byte: dict[str, int] = {v: k for k, v in self._byte_to_unicode.items()}
        self._bpe_cache: dict[str, list[str]] = {}

    def _bpe(self, token: str) -> list[str]:
        cached = self._bpe_cache.get(token)
        if cached is not None:
            return cached
        word = tuple(token)
        if len(word) <= 1:
            return list(word)
        while True:
            best_pair: tuple[str, str] | None = None
            best_rank = 10**9
            for a, b in itertools.pairwise(word):
                rk = self._merges.get((a, b))
                if rk is not None and rk < best_rank:
                    best_rank = rk
                    best_pair = (a, b)
            if best_pair is None:
                break
            first, second = best_pair
            merged: list[str] = []
            i = 0
            while i < len(word):
                if i + 1 < len(word) and word[i] == first and word[i + 1] == second:
                    merged.append(first + second)
                    i += 2
                else:
                    merged.append(word[i])
                    i += 1
            word = tuple(merged)
            if len(word) == 1:
                break
        res = list(word)
        self._bpe_cache[token] = res
        return res

    def encode(self, text: str, *, max_len: int | None = None) -> list[int]:
        ids: list[int] = []
        for piece in _QWEN_PRETOK_RE.findall(text):
            encoded = "".join(self._byte_to_unicode[b] for b in piece.encode("utf-8"))
            for tok in self._bpe(encoded):
                tid = self._vocab.get(tok)
                if tid is not None:
                    ids.append(int(tid))
        return ids[:max_len] if max_len is not None else ids

    def decode(self, ids: Sequence[int]) -> str:
        buf = bytearray()
        for tid in ids:
            piece = self._inv_vocab.get(int(tid))
            if piece is None:
                continue
            for ch in piece:
                b = self._unicode_to_byte.get(ch)
                if b is not None:
                    buf.append(b)
        return buf.decode("utf-8", errors="replace")


def load_qwen_bpe_tokenizer(tokenizer_json_path: Path) -> QwenBpeTokenizer:
    """Load a pure-Python Qwen3 BPE tokenizer from a local `tokenizer.json` file."""
    return QwenBpeTokenizer(tokenizer_json_path)


def configure_mlx_metal_env(
    max_ops_per_buffer: int | None = None,
    max_mb_per_buffer: int | None = None,
) -> dict[str, str]:
    """Configure optional MLX Metal command-buffer env vars before `import mlx.core`.

    Benchmarking on 4-bit Qwen2.5-Coder-7B (14-layer compiled causal prefill) showed
    MLX defaults are already within `0.2%` of optimal (`recommend_default=False`), so
    this stays opt-in unless explicit overrides or environment variables are supplied.
    """
    applied: dict[str, str] = {}
    if max_ops_per_buffer is not None:
        val = str(int(max_ops_per_buffer))
        os.environ["MLX_MAX_OPS_PER_BUFFER"] = val
        applied["MLX_MAX_OPS_PER_BUFFER"] = val
    elif "MLX_MAX_OPS_PER_BUFFER" in os.environ:
        applied["MLX_MAX_OPS_PER_BUFFER"] = os.environ["MLX_MAX_OPS_PER_BUFFER"]

    if max_mb_per_buffer is not None:
        val = str(int(max_mb_per_buffer))
        os.environ["MLX_MAX_MB_PER_BUFFER"] = val
        applied["MLX_MAX_MB_PER_BUFFER"] = val
    elif "MLX_MAX_MB_PER_BUFFER" in os.environ:
        applied["MLX_MAX_MB_PER_BUFFER"] = os.environ["MLX_MAX_MB_PER_BUFFER"]
    return applied


def _load_safetensors_file_selective(
    file_path: Path,
    *,
    keep_keys: set[str] | None = None,
    keep_predicate: Callable[[str], bool] | None = None,
) -> dict[str, Any]:
    import mlx.core as mx

    raw = mx.load(str(file_path))
    weights = raw[0] if isinstance(raw, tuple) else raw
    assert isinstance(weights, dict)
    tensors: dict[str, Any] = {}
    for key, val in weights.items():
        if keep_keys is not None and key not in keep_keys:
            continue
        if keep_predicate is not None and not keep_predicate(key):
            continue
        tensors[key] = val
    del raw, weights
    return tensors


def load_safetensors_selective(
    path_or_dir: str | Path,
    *,
    keep_predicate: Callable[[str], bool] | None = None,
) -> dict[str, Any]:
    """Load matching tensors via zero-dependency `mmap` from single or sharded `.safetensors`."""
    p = Path(path_or_dir)
    if p.is_file():
        return _load_safetensors_file_selective(p, keep_predicate=keep_predicate)

    single = p / "model.safetensors"
    if single.is_file():
        return _load_safetensors_file_selective(single, keep_predicate=keep_predicate)

    index_path = p / "model.safetensors.index.json"
    if not index_path.is_file():
        raise FileNotFoundError(f"missing safetensors file or index at {p}")

    index_data = json.loads(index_path.read_text(encoding="utf-8"))
    weight_map: dict[str, str] = dict(index_data.get("weight_map") or {})
    by_shard: dict[str, set[str]] = {}
    for key, shard_name in weight_map.items():
        if keep_predicate is not None and not keep_predicate(key):
            continue
        by_shard.setdefault(str(shard_name), set()).add(str(key))

    merged: dict[str, Any] = {}
    for shard_name, keys in sorted(by_shard.items()):
        shard_path = p / shard_name
        merged.update(_load_safetensors_file_selective(shard_path, keep_keys=keys))
    return merged


_T = TypeVar("_T")


class CompiledStepBudgetCache:
    """Thread-safe byte-budget LRU manager for shape/bucket-keyed compiled decode steps."""

    def __init__(self, max_bytes: int) -> None:
        if max_bytes < 1:
            raise ValueError(f"max_bytes must be >= 1, got {max_bytes}")
        self._max_bytes = int(max_bytes)
        self._lock = threading.RLock()
        self._entries: OrderedDict[Hashable, tuple[Any, int]] = OrderedDict()
        self._used_bytes = 0
        self._peak_bytes = 0
        self._hits = 0
        self._misses = 0
        self._compiles = 0
        self._evictions = 0
        self._evicted_bytes = 0
        self._oversized_bypasses = 0

    @classmethod
    def from_megabytes(cls, budget_mb: float) -> CompiledStepBudgetCache:
        if not math.isfinite(budget_mb) or budget_mb <= 0.0:
            raise ValueError(f"budget_mb must be finite and > 0, got {budget_mb!r}")
        return cls(max(1, round(budget_mb * 1024.0 * 1024.0)))

    @property
    def max_bytes(self) -> int:
        return self._max_bytes

    @property
    def used_bytes(self) -> int:
        with self._lock:
            return self._used_bytes

    def __len__(self) -> int:
        with self._lock:
            return len(self._entries)

    def get_or_compile(
        self,
        key: Hashable,
        estimated_bytes: int,
        factory: Callable[[], _T],
    ) -> _T:
        """Return a cached compiled callable for `key`, compiling and LRU-evicting on miss."""
        est = int(estimated_bytes)
        if est < 0:
            raise ValueError(f"estimated_bytes must be >= 0, got {estimated_bytes}")
        with self._lock:
            existing = self._entries.get(key)
            if existing is not None:
                self._entries.move_to_end(key)
                self._hits += 1
                fn: _T = existing[0]
                return fn
            self._misses += 1

        compiled = factory()
        with self._lock:
            self._compiles += 1
            if est > self._max_bytes:
                self._oversized_bypasses += 1
                return compiled
            prev = self._entries.pop(key, None)
            if prev is not None:
                self._used_bytes -= prev[1]
            while self._entries and (self._used_bytes + est) > self._max_bytes:
                _ev_key, (_ev_fn, ev_bytes) = self._entries.popitem(last=False)
                self._used_bytes -= ev_bytes
                self._evictions += 1
                self._evicted_bytes += ev_bytes
            self._entries[key] = (compiled, est)
            self._used_bytes += est
            if self._used_bytes > self._peak_bytes:
                self._peak_bytes = self._used_bytes
        return compiled

    def invalidate(self, key: Hashable) -> bool:
        with self._lock:
            removed = self._entries.pop(key, None)
            if removed is None:
                return False
            self._used_bytes -= removed[1]
            return True

    def clear(self) -> None:
        with self._lock:
            self._entries.clear()
            self._used_bytes = 0

    def stats(self) -> dict[str, Any]:
        with self._lock:
            total = self._hits + self._misses
            hit_rate = (self._hits / total) if total > 0 else 0.0
            return {
                "hits": self._hits,
                "misses": self._misses,
                "compiles": self._compiles,
                "evictions": self._evictions,
                "evicted_bytes": self._evicted_bytes,
                "oversized_bypasses": self._oversized_bypasses,
                "entries": len(self._entries),
                "used_bytes": self._used_bytes,
                "peak_bytes": self._peak_bytes,
                "max_bytes": self._max_bytes,
                "hit_rate": round(hit_rate, 6),
            }


class LowerKvPrefixCache:
    """Gate-to-readout lower-layer KV prefix cache (`0..layer_end-1`).

    Computes the longest common token prefix ``p_len`` between a cached lower-KV
    prompt and an incoming readout prompt, returning axis-2 sliced KV tensors
    ``(k[:, :, :p_len, :], v[:, :, :p_len, :])`` plus sliced lower hidden states
    ``h_lo[:, :p_len, :]`` when available.
    """

    def __init__(
        self,
        *,
        persist_dir: str | Path | None = None,
        auto_persist: bool = False,
    ) -> None:
        self._lock = threading.RLock()
        self._token_ids: tuple[int, ...] = ()
        self._kv_lower: list[tuple[Any, Any]] | None = None
        self._h_lo: Any | None = None
        self._layer_end: int = 0
        self._has_lora: bool = False
        self._persist_dir: Path | None = Path(persist_dir) if persist_dir is not None else None
        self._auto_persist: bool = bool(auto_persist)
        self._stores: int = 0
        self._hits: int = 0
        self._misses: int = 0
        self._invalidations: int = 0
        self._reused_tokens: int = 0
        if self._persist_dir is not None and (self._persist_dir / "meta.json").is_file():
            self.load_split(self._persist_dir)

    @staticmethod
    def longest_common_prefix(cached_ids: Sequence[int], incoming_ids: Sequence[int]) -> int:
        limit = min(len(cached_ids), len(incoming_ids))
        p_len = 0
        while p_len < limit and int(cached_ids[p_len]) == int(incoming_ids[p_len]):
            p_len += 1
        return p_len

    def store(
        self,
        token_ids: Sequence[int],
        kv_lower: Sequence[tuple[Any, Any]],
        *,
        layer_end: int,
        h_lo: Any | None = None,
        has_lora: bool = False,
    ) -> None:
        if layer_end < 0:
            raise ValueError(f"layer_end must be >= 0, got {layer_end}")
        if len(kv_lower) != layer_end:
            raise ValueError(
                f"kv_lower length ({len(kv_lower)}) must equal layer_end ({layer_end})"
            )
        with self._lock:
            self._token_ids = tuple(int(t) for t in token_ids)
            self._kv_lower = [(k, v) for k, v in kv_lower]
            self._h_lo = h_lo
            self._layer_end = int(layer_end)
            self._has_lora = bool(has_lora)
            self._stores += 1
            if self._auto_persist and self._persist_dir is not None:
                self.save_split(self._persist_dir)

    def match(
        self,
        incoming_ids: Sequence[int],
        *,
        layer_end: int,
        require_no_lora: bool = True,
    ) -> tuple[list[tuple[Any, Any]] | None, Any | None, int]:
        """Return ``(sliced_kv_lower, sliced_h_lo, p_len)`` for the longest matching prefix."""
        with self._lock:
            if (
                self._kv_lower is None
                or self._layer_end != int(layer_end)
                or len(self._kv_lower) != int(layer_end)
                or (require_no_lora and self._has_lora)
            ):
                self._misses += 1
                return None, None, 0

            p_len = self.longest_common_prefix(self._token_ids, incoming_ids)
            if p_len > 0 and self._kv_lower:
                k0 = self._kv_lower[0][0]
                shape = getattr(k0, "shape", None)
                if shape is not None and len(shape) >= 3:
                    p_len = min(p_len, int(shape[2]))
            if p_len > 0 and self._h_lo is not None:
                h_shape = getattr(self._h_lo, "shape", None)
                if h_shape is not None and len(h_shape) >= 2:
                    p_len = min(p_len, int(h_shape[1]))

            if p_len <= 0:
                self._misses += 1
                return None, None, 0

            sliced_kv: list[tuple[Any, Any]] = [
                (k[:, :, :p_len, :], v[:, :, :p_len, :]) for k, v in self._kv_lower
            ]
            sliced_h = self._h_lo[:, :p_len, :] if self._h_lo is not None else None
            self._hits += 1
            self._reused_tokens += p_len
            return sliced_kv, sliced_h, p_len

    def clear(self) -> None:
        with self._lock:
            self._token_ids = ()
            self._kv_lower = None
            self._h_lo = None
            self._layer_end = 0
            self._has_lora = False

    invalidate = clear

    def stats(self) -> dict[str, Any]:
        with self._lock:
            total = self._hits + self._misses
            hit_rate = (self._hits / total) if total > 0 else 0.0
            return {
                "stores": self._stores,
                "hits": self._hits,
                "misses": self._misses,
                "invalidations": self._invalidations,
                "hit_rate": round(hit_rate, 6),
                "reused_tokens": self._reused_tokens,
                "cached_tokens": len(self._token_ids),
                "layer_end": self._layer_end,
            }

    @staticmethod
    def _atomic_write_bytes(target: Path, data: bytes) -> None:
        target.parent.mkdir(parents=True, exist_ok=True)
        fd, tmp_name = tempfile.mkstemp(
            prefix=f".{target.name}.", suffix=".tmp", dir=str(target.parent)
        )
        try:
            with os.fdopen(fd, "wb") as fh:
                fh.write(data)
                fh.flush()
                os.fsync(fh.fileno())
            os.replace(tmp_name, target)
        except BaseException:
            try:
                os.unlink(tmp_name)
            except OSError:
                pass
            raise

    @staticmethod
    def _compute_manifest_sha256(
        *,
        token_ids: list[int],
        layer_end: int,
        has_lora: bool,
        blob_sha256: str,
        encoding: str,
        tensors: list[dict[str, Any]],
    ) -> str:
        payload = json.dumps(
            {
                "token_ids": token_ids,
                "layer_end": layer_end,
                "has_lora": bool(has_lora),
                "blob_sha256": blob_sha256.lower(),
                "encoding": encoding,
                "tensors": tensors,
            },
            sort_keys=True,
            separators=(",", ":"),
            ensure_ascii=True,
        ).encode("utf-8")
        return hashlib.sha256(payload).hexdigest()

    def save_split(self, dir_path: str | Path | None = None, *, gc_orphans: bool = True) -> Path:
        """Persist lower-layer KV tensors to immutable ``data/<sha256>.bin`` + atomic ``meta.json``."""
        target_dir = Path(dir_path) if dir_path is not None else self._persist_dir
        if target_dir is None:
            raise ValueError("No persistence directory provided and persist_dir is not configured")
        data_dir = target_dir / "data"
        data_dir.mkdir(parents=True, exist_ok=True)

        with self._lock:
            if self._kv_lower is None:
                raise ValueError("Cannot persist empty LowerKvPrefixCache")
            named_tensors: list[tuple[str, Any]] = []
            for li, (k, v) in enumerate(self._kv_lower):
                named_tensors.append((f"k_{li}", k))
                named_tensors.append((f"v_{li}", v))
            if self._h_lo is not None:
                named_tensors.append(("h_lo", self._h_lo))

            encoding = "numpy_bin"
            np_mod: Any = None
            try:
                import numpy as _np

                np_mod = _np
            except ImportError:
                np_mod = None

            arrays: list[tuple[str, Any]] = []
            if np_mod is not None:
                try:
                    for name, ten in named_tensors:
                        arr = np_mod.ascontiguousarray(np_mod.asarray(ten))
                        if arr.dtype == object:
                            raise TypeError("object array unsupported for numpy_bin")
                        arrays.append((name, arr))
                except Exception:
                    encoding = "json_raw"
            else:
                encoding = "json_raw"

            chunks: list[bytes] = []
            tensor_meta: list[dict[str, Any]] = []
            offset = 0
            if encoding == "numpy_bin":
                for name, arr in arrays:
                    raw_b = arr.tobytes()
                    tensor_meta.append(
                        {
                            "name": name,
                            "shape": [int(d) for d in arr.shape],
                            "dtype": str(arr.dtype),
                            "offset": offset,
                            "nbytes": len(raw_b),
                        }
                    )
                    chunks.append(raw_b)
                    offset += len(raw_b)
            else:
                for name, ten in named_tensors:
                    raw_data = ten.tolist() if hasattr(ten, "tolist") else ten.data
                    raw_b = json.dumps(raw_data, separators=(",", ":"), ensure_ascii=True).encode(
                        "utf-8"
                    )
                    shape = [int(d) for d in getattr(ten, "shape", ())]
                    tensor_meta.append(
                        {
                            "name": name,
                            "shape": shape,
                            "dtype": "json",
                            "offset": offset,
                            "nbytes": len(raw_b),
                        }
                    )
                    chunks.append(raw_b)
                    offset += len(raw_b)

            blob_bytes = b"".join(chunks)
            blob_sha = hashlib.sha256(blob_bytes).hexdigest().lower()
            blob_name = f"{blob_sha}.bin"
            blob_path = data_dir / blob_name
            skip_write = blob_path.is_file() and blob_path.stat().st_size == len(blob_bytes)
            if not skip_write:
                self._atomic_write_bytes(blob_path, blob_bytes)

            tok_list = [int(t) for t in self._token_ids]
            entry_sha = self._compute_manifest_sha256(
                token_ids=tok_list,
                layer_end=self._layer_end,
                has_lora=self._has_lora,
                blob_sha256=blob_sha,
                encoding=encoding,
                tensors=tensor_meta,
            )
            meta = {
                "version": 1,
                "format": "split_kv_v1",
                "token_ids": tok_list,
                "layer_end": self._layer_end,
                "has_lora": bool(self._has_lora),
                "blob_file": f"data/{blob_name}",
                "blob_sha256": blob_sha,
                "encoding": encoding,
                "tensors": tensor_meta,
                "entry_sha256": entry_sha,
            }
            meta_bytes = (json.dumps(meta, indent=2, sort_keys=True) + "\n").encode("utf-8")
            self._atomic_write_bytes(target_dir / "meta.json", meta_bytes)

            if gc_orphans:
                for p in data_dir.glob("*.bin"):
                    if p.name != blob_name:
                        p.unlink(missing_ok=True)
        return target_dir

    def load_split(self, dir_path: str | Path | None = None, *, as_mlx: bool = False) -> bool:
        """Load persisted lower-KV cache with fail-closed SHA-256 verification."""
        source_dir = Path(dir_path) if dir_path is not None else self._persist_dir
        if source_dir is None:
            raise ValueError("No persistence directory provided and persist_dir is not configured")
        meta_path = source_dir / "meta.json"

        def _fail() -> bool:
            with self._lock:
                self.clear()
                self._invalidations += 1
            return False

        try:
            raw = json.loads(meta_path.read_text(encoding="utf-8"))
            if not isinstance(raw, dict) or raw.get("format") != "split_kv_v1":
                return _fail()
            tok_list = [int(t) for t in raw["token_ids"]]
            layer_end = int(raw["layer_end"])
            has_lora = bool(raw["has_lora"])
            blob_sha = str(raw["blob_sha256"]).lower()
            encoding = str(raw["encoding"])
            tensors_meta = list(raw["tensors"])
            expected_entry = self._compute_manifest_sha256(
                token_ids=tok_list,
                layer_end=layer_end,
                has_lora=has_lora,
                blob_sha256=blob_sha,
                encoding=encoding,
                tensors=tensors_meta,
            )
            if str(raw.get("entry_sha256", "")).lower() != expected_entry:
                return _fail()
            blob_path = (source_dir / str(raw["blob_file"])).resolve()
            if source_dir.resolve() not in blob_path.parents or not blob_path.is_file():
                return _fail()
            blob_bytes = blob_path.read_bytes()
            if hashlib.sha256(blob_bytes).hexdigest().lower() != blob_sha:
                return _fail()

            mx_mod: Any = None
            if as_mlx:
                import mlx.core as _mx

                mx_mod = _mx

            loaded: dict[str, Any] = {}
            if encoding == "numpy_bin":
                import numpy as np

                for spec in tensors_meta:
                    off = int(spec["offset"])
                    nb = int(spec["nbytes"])
                    shape = tuple(int(d) for d in spec["shape"])
                    dtype = np.dtype(str(spec["dtype"]))
                    arr = (
                        np.frombuffer(blob_bytes[off : off + nb], dtype=dtype).reshape(shape).copy()
                    )
                    loaded[str(spec["name"])] = mx_mod.array(arr) if mx_mod is not None else arr
            elif encoding == "json_raw":
                for spec in tensors_meta:
                    off = int(spec["offset"])
                    nb = int(spec["nbytes"])
                    data = json.loads(blob_bytes[off : off + nb].decode("utf-8"))
                    if mx_mod is not None:
                        import numpy as np

                        loaded[str(spec["name"])] = mx_mod.array(np.asarray(data))
                    else:
                        loaded[str(spec["name"])] = data
            else:
                return _fail()

            kv_lower = [(loaded[f"k_{li}"], loaded[f"v_{li}"]) for li in range(layer_end)]
            h_lo = loaded.get("h_lo")
        except Exception:
            return _fail()

        with self._lock:
            self._token_ids = tuple(tok_list)
            self._kv_lower = kv_lower
            self._h_lo = h_lo
            self._layer_end = layer_end
            self._has_lora = has_lora
        return True


class ResidualExtractor(Protocol):
    """Protocol implemented by local LLM backends exposing hidden-state sequences."""

    def extract_hidden_states(self, prompt: str) -> Any:
        """Return a `[T, d_in]` residual-stream matrix for `prompt`."""
        ...


def load_native_wasm_head_metadata(path: str | Path) -> dict[str, Any]:
    """Read and validate `qwen25_native_wasm_head_v1` safetensors header metadata without MLX."""
    p = Path(path)
    if not p.is_file():
        raise FileNotFoundError(f"missing native Wasm head weights: {p}")
    with p.open("rb") as fh:
        raw_len = fh.read(8)
        if len(raw_len) != 8:
            raise ValueError(f"truncated safetensors header: {p}")
        hdr_len = int.from_bytes(raw_len, "little")
        hdr = json.loads(fh.read(hdr_len).decode("utf-8"))
    meta = dict(hdr.get("__metadata__") or {})
    if meta.get("arch") != "qwen25_native_wasm_head_v1":
        raise ValueError(
            f"unexpected native Wasm head arch: {meta.get('arch')!r} (expected 'qwen25_native_wasm_head_v1')"
        )
    raw_targets = str(meta.get("lora_targets", "q_proj,k_proj,v_proj,o_proj"))
    lora_targets = [t.strip() for t in raw_targets.split(",") if t.strip()]
    return {
        "arch": str(meta["arch"]),
        "backbone_family": str(meta.get("backbone_family", "qwen2")),
        "d_model": int(meta["d_model"]),
        "layer_split": int(meta["layer_split"]),
        "n_layers": int(meta["n_layers"]),
        "vocab_size": int(meta["vocab_size"]),
        "max_sigs": int(meta.get("max_sigs", 8)),
        "lora_rank": int(meta.get("lora_rank", 16)),
        "lora_alpha": float(meta.get("lora_alpha", 32.0)),
        "lora_targets": lora_targets,
        "num_think_tokens": int(meta.get("num_think_tokens", 0)),
        "prompt_conditioning": str(meta.get("prompt_conditioning", "none")),
        "max_prompt_len": int(meta.get("max_prompt_len", 64)),
        "add_special_tokens": str(meta.get("add_special_tokens", "false")).lower() == "true",
        "source_model": str(meta.get("source_model", "")),
        "ir_vocab_version": str(
            meta.get("ir_vocab_version", "v5" if int(meta["vocab_size"]) >= 172 else "v4")
        ),
    }


class MlxQwenResidualBackend:
    """Lazy-loading pure-MLX backend for Qwen2.5-Coder 4-bit residual extraction (+ Mid/Turn-2 LoRA)."""

    def __init__(
        self,
        model_dir: str | Path,
        *,
        layer_start: int | None = None,
        layer_end: int | None = None,
        max_enc_len: int = 64,
        feedback_proj_weights: str | Path | None = None,
        lora_weights: str | Path | None = None,
        feedback_lora_weights: str | Path | None = None,
        native_wasm_head_weights: str | Path | None = None,
        load_upper_tail: bool = False,
        reuse_lower_kv: bool = False,
        lower_kv_persist_dir: str | Path | None = None,
        compile_decode_budget_mb: float | None = None,
    ) -> None:
        self.model_dir = Path(model_dir)
        self.max_enc_len = max_enc_len
        self.feedback_proj_weights = (
            Path(feedback_proj_weights) if feedback_proj_weights is not None else None
        )
        self.lora_weights = Path(lora_weights) if lora_weights is not None else None
        self.feedback_lora_weights = (
            Path(feedback_lora_weights) if feedback_lora_weights is not None else None
        )
        self.native_wasm_head_weights = (
            Path(native_wasm_head_weights) if native_wasm_head_weights is not None else None
        )
        self._native_head_meta: dict[str, Any] | None = (
            load_native_wasm_head_metadata(self.native_wasm_head_weights)
            if self.native_wasm_head_weights is not None
            else None
        )
        if self._native_head_meta is not None:
            self.max_enc_len = max(
                int(self.max_enc_len), int(self._native_head_meta.get("max_prompt_len", 64))
            )
        self._layer_start = layer_start
        self._layer_end = layer_end
        self._load_upper_tail = bool(load_upper_tail)
        self._reuse_lower_kv = bool(reuse_lower_kv)
        self._lower_kv_persist_dir = (
            Path(lower_kv_persist_dir) if lower_kv_persist_dir is not None else None
        )
        self._lower_kv_cache: LowerKvPrefixCache | None = (
            LowerKvPrefixCache(
                persist_dir=self._lower_kv_persist_dir,
                auto_persist=self._lower_kv_persist_dir is not None,
            )
            if self._reuse_lower_kv
            else None
        )
        self._compile_budget_cache: CompiledStepBudgetCache | None = (
            CompiledStepBudgetCache.from_megabytes(compile_decode_budget_mb)
            if compile_decode_budget_mb is not None
            else None
        )
        self._tie_word_embeddings = False
        self._loaded = False
        self._id_to_tok: dict[int, str] | None = None
        self._run_block: Any = None
        self._qlinear_fn: Any = None
        self._ext: Any = None
        self._mx: Any = None
        self._np: Any = None
        self._compiled_forward: Any = None
        self._turn2_forward: Any = None
        self._turn1_lora: tuple[dict[int, dict[str, tuple[Any, Any]]], float] = ({}, 1.0)
        self._turn2_lora: tuple[dict[int, dict[str, tuple[Any, Any]]], float] = ({}, 1.0)
        self._fb_proj: dict[str, Any] | None = None
        self._last_prompt: str | None = None
        self._last_h_start: Any = None
        self._executor_lock = threading.Lock()
        self._mlx_executor: concurrent.futures.ThreadPoolExecutor | None = None
        self._mlx_thread_id: int | None = None

    def _run_on_mlx_thread(self, fn: Callable[[], _T]) -> _T:
        """Pin MLX graph compilation and Metal evals to one dedicated thread so HTTP threads share streams."""
        if self._mlx_thread_id is not None and threading.get_ident() == self._mlx_thread_id:
            return fn()
        with self._executor_lock:
            if self._mlx_executor is None:
                self._mlx_executor = concurrent.futures.ThreadPoolExecutor(
                    max_workers=1, thread_name_prefix="vc-mlx"
                )
            executor = self._mlx_executor

        def _invoke() -> _T:
            self._mlx_thread_id = threading.get_ident()
            return fn()

        return executor.submit(_invoke).result()

    def close(self) -> None:
        """Release the dedicated MLX worker thread cleanly."""
        if self._lower_kv_cache is not None:
            self._lower_kv_cache.clear()
        if self._compile_budget_cache is not None:
            self._compile_budget_cache.clear()
        with self._executor_lock:
            executor = self._mlx_executor
            self._mlx_executor = None
            self._mlx_thread_id = None
        if executor is not None:
            executor.shutdown(wait=True)

    @property
    def lower_kv_cache(self) -> LowerKvPrefixCache | None:
        return self._lower_kv_cache

    @property
    def compile_budget_cache(self) -> CompiledStepBudgetCache | None:
        return self._compile_budget_cache

    def clear_lower_kv_cache(self) -> None:
        if self._lower_kv_cache is not None:
            self._lower_kv_cache.clear()

    @staticmethod
    def _load_mid_lora_state(
        mx: Any,
        path: Path,
        *,
        expected_start: int,
        expected_end: int,
    ) -> tuple[dict[int, dict[str, tuple[Any, Any]]], float]:
        if not path.is_file():
            raise FileNotFoundError(f"missing mid-LoRA weights: {path}")
        raw = mx.load(str(path), return_metadata=True)
        tensors, meta = raw if isinstance(raw, tuple) else (raw, {})
        meta_dict = dict(meta or {})
        ls = int(meta_dict.get("layer_start", expected_start))
        le = int(meta_dict.get("layer_end", expected_end))
        if ls != expected_start or le != expected_end:
            raise ValueError(
                f"LoRA layers [{ls}, {le}) do not match backend layers [{expected_start}, {expected_end})"
            )
        rank = max(1, int(meta_dict.get("rank", 8)))
        alpha = float(meta_dict.get("alpha", 16.0))
        scale = alpha / float(rank)

        by_layer: dict[int, dict[str, tuple[Any, Any]]] = {}
        prefix = "layer_adapters."
        for offset in range(le - ls):
            li = ls + offset
            layer_projs: dict[str, tuple[Any, Any]] = {}
            for proj in ("q_proj", "v_proj", "o_proj"):
                ka = f"{prefix}{offset}.{proj}.lora_a"
                kb = f"{prefix}{offset}.{proj}.lora_b"
                if ka in tensors and kb in tensors:
                    layer_projs[proj] = (
                        tensors[ka].astype(mx.float32),
                        tensors[kb].astype(mx.float32),
                    )
            if layer_projs:
                by_layer[li] = layer_projs
        return by_layer, scale

    @staticmethod
    def _load_feedback_proj_state(mx: Any, path: Path) -> dict[str, Any]:
        if not path.is_file():
            raise FileNotFoundError(f"missing feedback projector weights: {path}")
        raw = mx.load(str(path), return_metadata=True)
        tensors, meta = raw if isinstance(raw, tuple) else (raw, {})
        meta_dict = dict(meta or {})
        arch = meta_dict.get("arch")
        if arch is not None and arch != "latent_feedback_proj_v1":
            raise ValueError(f"unexpected feedback projector arch: {arch!r}")
        state: dict[str, Any] = {k: v.astype(mx.float32) for k, v in tensors.items()}
        pos_emb = state["pos_emb"]
        state["_num_tokens"] = int(meta_dict.get("num_tokens", pos_emb.shape[0]))
        state["_d_out"] = int(meta_dict.get("d_out", pos_emb.shape[1]))
        return state

    @staticmethod
    def _layer_norm_f32(mx: Any, x: Any, w: Any, b: Any, eps: float = 1e-5) -> Any:
        mean = mx.mean(x, axis=-1, keepdims=True)
        var = mx.var(x, axis=-1, keepdims=True)
        return ((x - mean) * mx.rsqrt(var + eps)) * w + b

    @staticmethod
    def _gelu_tanh(mx: Any, x: Any) -> Any:
        k = math.sqrt(2.0 / math.pi)
        return 0.5 * x * (1.0 + mx.tanh(k * (x + 0.044715 * (x * x * x))))

    def _ensure_loaded(self) -> None:
        if self._loaded:
            return
        self._run_on_mlx_thread(self._ensure_loaded_on_thread)

    def _ensure_loaded_on_thread(self) -> None:
        if self._loaded:
            return
        import mlx.core as mx
        import mlx.nn as nn
        import numpy as np

        cfg_path = self.model_dir / "config.json"
        w_path = self.model_dir / "model.safetensors"
        w_index = self.model_dir / "model.safetensors.index.json"
        tok_path = self.model_dir / "tokenizer.json"
        if not cfg_path.is_file():
            raise FileNotFoundError(f"missing local MLX model artifact: {cfg_path}")
        if not w_path.is_file() and not w_index.is_file():
            raise FileNotFoundError(f"missing local MLX model artifact: {w_path}")
        if not tok_path.is_file():
            raise FileNotFoundError(f"missing local MLX model artifact: {tok_path}")

        # Infer default layer bounds from Turn-1/Turn-2 LoRA metadata if not explicitly provided.
        meta_lora_path = self.lora_weights or self.feedback_lora_weights
        if (
            (self._layer_start is None or self._layer_end is None)
            and meta_lora_path is not None
            and meta_lora_path.is_file()
        ):
            raw_l = mx.load(str(meta_lora_path), return_metadata=True)
            lmeta_d: dict[str, Any] = (
                dict(raw_l[1]) if isinstance(raw_l, tuple) and isinstance(raw_l[1], dict) else {}
            )
            if self._layer_start is None and "layer_start" in lmeta_d:
                self._layer_start = int(lmeta_d["layer_start"])
            if self._layer_end is None and "layer_end" in lmeta_d:
                self._layer_end = int(lmeta_d["layer_end"])

        cfg = json.loads(cfg_path.read_text(encoding="utf-8"))
        qcfg = cfg.get("quantization", {"group_size": 64, "bits": 4})
        self._group_size = int(qcfg.get("group_size", 64))
        self._bits = int(qcfg.get("bits", 4))
        self._d_model = int(cfg["hidden_size"])
        self._n_layers = int(cfg["num_hidden_layers"])
        self._n_heads = int(cfg["num_attention_heads"])
        self._n_kv_heads = int(cfg["num_key_value_heads"])
        self._head_dim = int(cfg.get("head_dim", self._d_model // self._n_heads))
        self._rms_eps = float(cfg["rms_norm_eps"])
        self._scale = 1.0 / math.sqrt(float(self._head_dim))
        self._layer_end = self._layer_end if self._layer_end is not None else (self._n_layers // 2)
        if self._layer_end < 1:
            raise ValueError(f"layer_end must be >= 1, got {self._layer_end}")
        self._layer_start = (
            self._layer_start if self._layer_start is not None else max(0, self._layer_end - 4)
        )

        tok_data = json.loads(tok_path.read_text(encoding="utf-8"))
        vocab = tok_data["model"]["vocab"]
        merges_raw = tok_data["model"]["merges"]
        self._vocab: dict[str, int] = dict(vocab)
        self._merges: dict[tuple[str, str], int] = {}
        for rank, entry in enumerate(merges_raw):
            parts = entry.split(" ") if isinstance(entry, str) else list(entry)
            if len(parts) == 2:
                self._merges[(parts[0], parts[1])] = rank
        self._byte_to_unicode = self._bytes_to_unicode()
        self._bpe_cache: dict[str, list[str]] = {}

        max_layer = self._n_layers if self._load_upper_tail else self._layer_end
        self._tie_word_embeddings = bool(cfg.get("tie_word_embeddings", False))

        def _keep_mid_key(key: str) -> bool:
            if key.startswith("model.embed_tokens."):
                return True
            if self._load_upper_tail and (key == "model.norm.weight" or key.startswith("lm_head.")):
                return True
            if key.startswith("model.layers."):
                rest = key[len("model.layers.") :]
                dot = rest.find(".")
                if dot > 0 and rest[:dot].isdigit():
                    return int(rest[:dot]) < max_layer
            return False

        weights_map = load_safetensors_selective(self.model_dir, keep_predicate=_keep_mid_key)
        self._weights: dict[str, Any] = weights_map
        self._rope = nn.RoPE(self._head_dim, traditional=False, base=float(cfg["rope_theta"]))

        # Match activation dtype cleanly to quantized scales (avoids f16/bf16 mixed upcast to f32).
        ref_t = weights_map.get("model.embed_tokens.scales")
        if ref_t is None:
            ref_t = weights_map.get("model.layers.0.input_layernorm.weight")
        if ref_t is None:
            ref_t = weights_map["model.embed_tokens.weight"]
        self._act_dtype = mx.bfloat16 if ref_t.dtype == mx.bfloat16 else mx.float16
        self._embed_quantized = (
            "model.embed_tokens.scales" in weights_map
            and "model.embed_tokens.biases" in weights_map
        )

        self._turn1_lora = (
            self._load_mid_lora_state(
                mx,
                self.lora_weights,
                expected_start=self._layer_start,
                expected_end=self._layer_end,
            )
            if self.lora_weights is not None
            else ({}, 1.0)
        )
        self._turn2_lora = (
            self._load_mid_lora_state(
                mx,
                self.feedback_lora_weights,
                expected_start=self._layer_start,
                expected_end=self._layer_end,
            )
            if self.feedback_lora_weights is not None
            else ({}, 1.0)
        )
        self._fb_proj = (
            self._load_feedback_proj_state(mx, self.feedback_proj_weights)
            if self.feedback_proj_weights is not None
            else None
        )

        to_eval: list[Any] = list(weights_map.values())
        for adp_map, _ in (self._turn1_lora, self._turn2_lora):
            for layer_projs in adp_map.values():
                for la, lb in layer_projs.values():
                    to_eval.extend((la, lb))
        if self._fb_proj is not None:
            for k, v in self._fb_proj.items():
                if not k.startswith("_"):
                    to_eval.append(v)
        mx.eval(to_eval)

        self._mx = mx
        self._nn = nn
        self._np = np

        w_map = self._weights
        rope = self._rope
        act_dtype = self._act_dtype
        embed_quantized = self._embed_quantized
        group_size = self._group_size
        bits = self._bits
        n_heads = self._n_heads
        n_kv_heads = self._n_kv_heads
        head_dim = self._head_dim
        rms_eps = self._rms_eps
        scale = self._scale
        layer_start = self._layer_start
        layer_end = self._layer_end
        t1_lora_map, t1_lora_scale = self._turn1_lora
        t2_lora_map, t2_lora_scale = self._turn2_lora

        def _qlinear_fn(x: Any, prefix: str, *, with_bias: bool = False) -> Any:
            if f"{prefix}.scales" not in w_map:
                y = x @ w_map[f"{prefix}.weight"].T
            else:
                y = mx.quantized_matmul(
                    x,
                    w_map[f"{prefix}.weight"],
                    w_map[f"{prefix}.scales"],
                    w_map[f"{prefix}.biases"],
                    transpose=True,
                    group_size=group_size,
                    bits=bits,
                )
            if with_bias and f"{prefix}.bias" in w_map:
                y = y + w_map[f"{prefix}.bias"]
            return y

        def _proj_with_lora(
            x: Any,
            attn_prefix: str,
            proj_name: str,
            *,
            with_bias: bool,
            adp: dict[str, tuple[Any, Any]] | None,
            l_scale: float,
        ) -> Any:
            y = _qlinear_fn(x, f"{attn_prefix}.{proj_name}", with_bias=with_bias)
            if adp is not None and proj_name in adp:
                la, lb = adp[proj_name]
                delta = ((x.astype(mx.float32) @ la.T) @ lb.T) * l_scale
                y = y + delta.astype(act_dtype)
            return y

        def _run_block(
            h: Any,
            li: int,
            lora_map: dict[int, dict[str, tuple[Any, Any]]],
            l_scale: float,
        ) -> Any:
            lp = f"model.layers.{li}"
            adp = lora_map.get(li)
            hn = mx.fast.rms_norm(h, w_map[f"{lp}.input_layernorm.weight"], rms_eps)
            attn_p = f"{lp}.self_attn"
            q = mx.unflatten(
                _proj_with_lora(hn, attn_p, "q_proj", with_bias=True, adp=adp, l_scale=l_scale),
                -1,
                (n_heads, head_dim),
            ).transpose(0, 2, 1, 3)
            k = mx.unflatten(
                _qlinear_fn(hn, f"{attn_p}.k_proj", with_bias=True),
                -1,
                (n_kv_heads, head_dim),
            ).transpose(0, 2, 1, 3)
            v = mx.unflatten(
                _proj_with_lora(hn, attn_p, "v_proj", with_bias=True, adp=adp, l_scale=l_scale),
                -1,
                (n_kv_heads, head_dim),
            ).transpose(0, 2, 1, 3)
            qn_w = w_map.get(f"{attn_p}.q_norm.weight")
            kn_w = w_map.get(f"{attn_p}.k_norm.weight")
            if qn_w is not None:
                q = mx.fast.rms_norm(q, qn_w, rms_eps)
            if kn_w is not None:
                k = mx.fast.rms_norm(k, kn_w, rms_eps)
            q = rope(q)
            k = rope(k)
            att = mx.fast.scaled_dot_product_attention(q, k, v, scale=scale, mask="causal")
            att = mx.flatten(att.transpose(0, 2, 1, 3), -2, -1)
            h = h + _proj_with_lora(
                att, attn_p, "o_proj", with_bias=False, adp=adp, l_scale=l_scale
            )

            mn = mx.fast.rms_norm(h, w_map[f"{lp}.post_attention_layernorm.weight"], rms_eps)
            gate = nn.silu(_qlinear_fn(mn, f"{lp}.mlp.gate_proj", with_bias=False))
            up = _qlinear_fn(mn, f"{lp}.mlp.up_proj", with_bias=False)
            return h + _qlinear_fn(gate * up, f"{lp}.mlp.down_proj", with_bias=False)

        def _run_block_with_kv(
            h: Any,
            li: int,
            lora_map: dict[int, dict[str, tuple[Any, Any]]],
            l_scale: float,
            offset: int,
            past_layer_kv: tuple[Any, Any] | None,
        ) -> tuple[Any, tuple[Any, Any]]:
            lp = f"model.layers.{li}"
            adp = lora_map.get(li)
            hn = mx.fast.rms_norm(h, w_map[f"{lp}.input_layernorm.weight"], rms_eps)
            attn_p = f"{lp}.self_attn"
            q = mx.unflatten(
                _proj_with_lora(hn, attn_p, "q_proj", with_bias=True, adp=adp, l_scale=l_scale),
                -1,
                (n_heads, head_dim),
            ).transpose(0, 2, 1, 3)
            k = mx.unflatten(
                _qlinear_fn(hn, f"{attn_p}.k_proj", with_bias=True),
                -1,
                (n_kv_heads, head_dim),
            ).transpose(0, 2, 1, 3)
            v = mx.unflatten(
                _proj_with_lora(hn, attn_p, "v_proj", with_bias=True, adp=adp, l_scale=l_scale),
                -1,
                (n_kv_heads, head_dim),
            ).transpose(0, 2, 1, 3)
            qn_w = w_map.get(f"{attn_p}.q_norm.weight")
            kn_w = w_map.get(f"{attn_p}.k_norm.weight")
            if qn_w is not None:
                q = mx.fast.rms_norm(q, qn_w, rms_eps)
            if kn_w is not None:
                k = mx.fast.rms_norm(k, kn_w, rms_eps)
            q = rope(q, offset=offset)
            k = rope(k, offset=offset)
            if past_layer_kv is not None and offset > 0:
                k_cat = mx.concatenate([past_layer_kv[0][:, :, :offset, :], k], axis=2)
                v_cat = mx.concatenate([past_layer_kv[1][:, :, :offset, :], v], axis=2)
            else:
                k_cat = k
                v_cat = v
            att = mx.fast.scaled_dot_product_attention(q, k_cat, v_cat, scale=scale, mask="causal")
            att = mx.flatten(att.transpose(0, 2, 1, 3), -2, -1)
            h = h + _proj_with_lora(
                att, attn_p, "o_proj", with_bias=False, adp=adp, l_scale=l_scale
            )

            mn = mx.fast.rms_norm(h, w_map[f"{lp}.post_attention_layernorm.weight"], rms_eps)
            gate = nn.silu(_qlinear_fn(mn, f"{lp}.mlp.gate_proj", with_bias=False))
            up = _qlinear_fn(mn, f"{lp}.mlp.up_proj", with_bias=False)
            return h + _qlinear_fn(gate * up, f"{lp}.mlp.down_proj", with_bias=False), (
                k_cat,
                v_cat,
            )

        self._run_block_with_kv = _run_block_with_kv
        self._run_block = _run_block
        self._qlinear_fn = _qlinear_fn

        def _forward_layers(tok_ids: Any) -> tuple[Any, Any]:
            if embed_quantized:
                h = mx.dequantize(
                    w_map["model.embed_tokens.weight"][tok_ids],
                    w_map["model.embed_tokens.scales"][tok_ids],
                    w_map["model.embed_tokens.biases"][tok_ids],
                    group_size=group_size,
                    bits=bits,
                ).astype(act_dtype)
            else:
                h = w_map["model.embed_tokens.weight"][tok_ids].astype(act_dtype)

            h_start = h
            for li in range(layer_start):
                h = _run_block(h, li, {}, 1.0)
            if layer_start > 0:
                h_start = h
            for li in range(layer_start, layer_end):
                h = _run_block(h, li, t1_lora_map, t1_lora_scale)
            return h_start, h

        def _turn2_mid_slice(h_aug: Any) -> Any:
            h = h_aug.astype(act_dtype)
            for li in range(layer_start, layer_end):
                h = _run_block(h, li, t2_lora_map, t2_lora_scale)
            return h

        self._eager_forward = _forward_layers
        if head_dim >= 64:
            self._compiled_forward = mx.compile(_forward_layers, shapeless=True)
            self._turn2_forward = mx.compile(_turn2_mid_slice, shapeless=True)
        else:
            # MLX shapeless causal SDPA specializes mask shapes when head_dim < 64.
            self._compiled_forward = _forward_layers
            self._turn2_forward = _turn2_mid_slice
        self._loaded = True

    @staticmethod
    def _bytes_to_unicode() -> dict[int, str]:
        return _qwen_bytes_to_unicode()

    def _bpe(self, token: str) -> list[str]:
        if token in self._bpe_cache:
            return self._bpe_cache[token]
        word = tuple(token)
        if len(word) <= 1:
            return list(word)
        while True:
            best_pair: tuple[str, str] | None = None
            best_rank = 10**9
            for a, b in itertools.pairwise(word):
                rk = self._merges.get((a, b))
                if rk is not None and rk < best_rank:
                    best_rank = rk
                    best_pair = (a, b)
            if best_pair is None:
                break
            first, second = best_pair
            merged: list[str] = []
            i = 0
            while i < len(word):
                if i + 1 < len(word) and word[i] == first and word[i + 1] == second:
                    merged.append(first + second)
                    i += 2
                else:
                    merged.append(word[i])
                    i += 1
            word = tuple(merged)
            if len(word) == 1:
                break
        res = list(word)
        self._bpe_cache[token] = res
        return res

    def _encode_prompt(self, text: str) -> list[int]:
        ids: list[int] = []
        for piece in _QWEN_PRETOK_RE.findall(text):
            encoded = "".join(self._byte_to_unicode[b] for b in piece.encode("utf-8"))
            for tok in self._bpe(encoded):
                tid = self._vocab.get(tok)
                if tid is not None:
                    ids.append(int(tid))
        if not ids:
            ids.append(0)
        return ids[: self.max_enc_len]

    def _embed_rows(self, tok_ids: Any) -> Any:
        self._ensure_loaded()
        mx = self._mx
        if self._embed_quantized:
            return mx.dequantize(
                self._weights["model.embed_tokens.weight"][tok_ids],
                self._weights["model.embed_tokens.scales"][tok_ids],
                self._weights["model.embed_tokens.biases"][tok_ids],
                group_size=self._group_size,
                bits=self._bits,
            ).astype(self._act_dtype)
        return self._weights["model.embed_tokens.weight"][tok_ids].astype(self._act_dtype)

    def _qlinear(self, x: Any, prefix: str, *, with_bias: bool = False) -> Any:
        if f"{prefix}.scales" not in self._weights:
            y = x @ self._weights[f"{prefix}.weight"].T
        else:
            y = self._mx.quantized_matmul(
                x,
                self._weights[f"{prefix}.weight"],
                self._weights[f"{prefix}.scales"],
                self._weights[f"{prefix}.biases"],
                transpose=True,
                group_size=self._group_size,
                bits=self._bits,
            )
        if with_bias and f"{prefix}.bias" in self._weights:
            y = y + self._weights[f"{prefix}.bias"]
        return y

    def extract_mid_pair(self, prompt: str) -> tuple[Any, Any]:
        """Extract `(H_{layer_start}, H_{layer_end})` float16 `[T, d_model]` sequences via compiled Metal."""
        return self._run_on_mlx_thread(lambda: self._extract_mid_pair_on_thread(prompt))

    def extract_mid_pair_with_kv(
        self, prompt: str
    ) -> tuple[Any, Any, list[tuple[Any, Any]], list[int]]:
        """Extract `(H_{layer_start}, H_{layer_end}, kv_lower, token_ids)` and populate lower-KV cache when enabled."""
        return self._run_on_mlx_thread(lambda: self._extract_mid_pair_with_kv_on_thread(prompt))

    def _extract_mid_pair_with_kv_on_thread(
        self, prompt: str
    ) -> tuple[Any, Any, list[tuple[Any, Any]], list[int]]:
        self._ensure_loaded_on_thread()
        mx = self._mx
        np = self._np
        ids = self._encode_prompt(prompt)
        tok_mx = mx.array([ids], dtype=mx.int32)
        h = self._embed_rows(tok_mx)
        layer_start = int(self._layer_start) if self._layer_start is not None else 0
        layer_end = int(self._layer_end) if self._layer_end is not None else 0
        t1_map, t1_scale = self._turn1_lora
        h_start = h
        kv_lower: list[tuple[Any, Any]] = []
        for li in range(layer_end):
            adp_map = {} if li < layer_start else t1_map
            adp_scale = 1.0 if li < layer_start else t1_scale
            h, kv_l = self._run_block_with_kv(h, li, adp_map, adp_scale, 0, None)
            kv_lower.append(kv_l)
            if li + 1 == layer_start:
                h_start = h
        hs_f16 = h_start[0].astype(mx.float16)
        he_f16 = h[0].astype(mx.float16)
        eval_items: list[Any] = [h, hs_f16, he_f16]
        for k_t, v_t in kv_lower:
            eval_items.extend((k_t, v_t))
        mx.eval(eval_items)
        if self._lower_kv_cache is not None:
            self._lower_kv_cache.store(
                ids,
                kv_lower,
                layer_end=layer_end,
                h_lo=h,
                has_lora=bool(t1_map),
            )
        hs_np = np.ascontiguousarray(np.array(hs_f16, copy=False), dtype=np.float16)
        he_np = np.ascontiguousarray(np.array(he_f16, copy=False), dtype=np.float16)
        self._last_prompt = prompt
        self._last_h_start = hs_np
        return hs_np, he_np, kv_lower, ids

    def tokenize_prompt(self, prompt: str) -> list[int]:
        """Encode `prompt` using the loaded tokenizer truncated to `max_enc_len`."""
        self._ensure_loaded()
        return list(self._encode_prompt(prompt))

    def extract_mid_with_kv(
        self,
        prompt: str,
        *,
        past_kv: list[tuple[Any, Any]] | None = None,
        prefix_token_ids: list[int] | None = None,
        prefix_h_end: Any | None = None,
    ) -> tuple[Any, list[tuple[Any, Any]], list[int], int]:
        """Extract `H_{layer_end}` reusing cached prefix K/V states across shared token prefixes.

        Returns `(h_end_f16_np, new_kv_list, token_ids, cached_prefix_tokens)`.
        """
        return self._run_on_mlx_thread(
            lambda: self._extract_mid_with_kv_on_thread(
                prompt,
                past_kv=past_kv,
                prefix_token_ids=prefix_token_ids,
                prefix_h_end=prefix_h_end,
            )
        )

    def _extract_mid_with_kv_on_thread(
        self,
        prompt: str,
        *,
        past_kv: list[tuple[Any, Any]] | None = None,
        prefix_token_ids: list[int] | None = None,
        prefix_h_end: Any | None = None,
    ) -> tuple[Any, list[tuple[Any, Any]], list[int], int]:
        self._ensure_loaded_on_thread()
        mx = self._mx
        np = self._np
        ids = self._encode_prompt(prompt)

        p_len = 0
        if (
            past_kv is not None
            and prefix_token_ids is not None
            and prefix_h_end is not None
            and len(past_kv) == self._layer_end
        ):
            limit = min(len(ids), len(prefix_token_ids), int(prefix_h_end.shape[0]))
            while p_len < limit and ids[p_len] == prefix_token_ids[p_len]:
                p_len += 1

        if p_len == len(ids) and prefix_h_end is not None and past_kv is not None:
            return np.ascontiguousarray(prefix_h_end[:p_len]), past_kv, ids, p_len

        suffix_ids = ids[p_len:]
        tok_mx = mx.array([suffix_ids], dtype=mx.int32)
        h = self._embed_rows(tok_mx)
        layer_start = int(self._layer_start) if self._layer_start is not None else 0
        layer_end = int(self._layer_end) if self._layer_end is not None else 0
        t1_map, t1_scale = self._turn1_lora
        new_kv: list[tuple[Any, Any]] = []
        for li in range(layer_end):
            layer_kv = past_kv[li] if (past_kv is not None and p_len > 0) else None
            adp_map = {} if li < layer_start else t1_map
            adp_scale = 1.0 if li < layer_start else t1_scale
            h, kv_out = self._run_block_with_kv(h, li, adp_map, adp_scale, p_len, layer_kv)
            new_kv.append(kv_out)

        he_suf_f16 = h[0].astype(mx.float16)
        eval_items: list[Any] = [he_suf_f16]
        for k_t, v_t in new_kv:
            eval_items.append(k_t)
            eval_items.append(v_t)
        mx.eval(eval_items)
        he_suf_np = np.ascontiguousarray(np.array(he_suf_f16, copy=False), dtype=np.float16)
        if p_len > 0 and prefix_h_end is not None:
            he_full = np.ascontiguousarray(
                np.concatenate([prefix_h_end[:p_len], he_suf_np], axis=0), dtype=np.float16
            )
        else:
            he_full = he_suf_np
        return he_full, new_kv, ids, p_len

    def _extract_mid_pair_on_thread(self, prompt: str) -> tuple[Any, Any]:
        self._ensure_loaded_on_thread()
        mx = self._mx
        np = self._np
        ids = self._encode_prompt(prompt)
        tok_mx = mx.array([ids], dtype=mx.int32)
        h_start, h_end = self._compiled_forward(tok_mx)
        hs_f16 = h_start[0].astype(mx.float16)
        he_f16 = h_end[0].astype(mx.float16)
        mx.eval(hs_f16, he_f16)
        hs_np = np.array(hs_f16, copy=False)
        he_np = np.array(he_f16, copy=False)
        self._last_prompt = prompt
        self._last_h_start = hs_np
        return hs_np, he_np

    def cached_h_start(self, prompt: str) -> Any | None:
        """Return cached `H_{layer_start}` float16 `[T, d_model]` when `prompt` was last extracted."""
        return self._last_h_start if self._last_prompt == prompt else None

    def decode_token_id(self, tid: int) -> str:
        """Return tokenizer vocabulary string for `tid` (lazy inverse map)."""
        self._ensure_loaded()
        if self._id_to_tok is None:
            self._id_to_tok = {v: k for k, v in self._vocab.items()}
        return self._id_to_tok.get(int(tid), f"<tok:{int(tid)}>")

    def decode_token_ids(self, token_ids: Sequence[int]) -> str:
        """Decode BPE token IDs back to UTF-8 text via inverse byte-level mapping."""
        self._ensure_loaded()
        if self._id_to_tok is None:
            self._id_to_tok = {v: k for k, v in self._vocab.items()}
        inv_b2u = {v: k for k, v in self._byte_to_unicode.items()}
        buf = bytearray()
        for tid in token_ids:
            piece = self._id_to_tok.get(int(tid), "")
            if piece.startswith("<|") and piece.endswith("|>"):
                continue
            for ch in piece:
                bv = inv_b2u.get(ch)
                if bv is not None:
                    buf.append(bv)
                else:
                    buf.extend(ch.encode("utf-8", errors="ignore"))
        return buf.decode("utf-8", errors="replace")

    def stream_interleaved_readout(
        self,
        prompt: str,
        injected_tokens: Any | None = None,
        *,
        max_new_tokens: int = 16,
        stop_token_ids: Sequence[int] = (198,),
    ) -> dict[str, Any]:
        """Full dual-KV-cached streaming generation with optional mid-forward-pass injection."""
        return self._run_on_mlx_thread(
            lambda: self._stream_interleaved_readout_on_thread(
                prompt,
                injected_tokens=injected_tokens,
                max_new_tokens=max_new_tokens,
                stop_token_ids=stop_token_ids,
            )
        )

    def _lm_head_logits(self, h_last: Any) -> Any:
        mx = self._mx
        h_norm = mx.fast.rms_norm(h_last, self._weights["model.norm.weight"], self._rms_eps)
        if "lm_head.scales" in self._weights:
            return self._qlinear_fn(h_norm, "lm_head", with_bias=False)[0, 0, :]
        if "lm_head.weight" in self._weights:
            return (h_norm @ self._weights["lm_head.weight"].T)[0, 0, :]
        if self._tie_word_embeddings and "model.embed_tokens.scales" in self._weights:
            return self._qlinear_fn(h_norm, "model.embed_tokens", with_bias=False)[0, 0, :]
        return (h_norm @ self._weights["model.embed_tokens.weight"].T)[0, 0, :]

    def extract_layer_split_token_prototypes(self, text: str) -> Any:
        """Encode arbitrary text through frozen `layers 0..layer_end-1` into `[K, d_model]` prototypes."""
        return self._run_on_mlx_thread(lambda: self._extract_prototypes_on_thread(text))

    def _extract_prototypes_on_thread(self, text: str) -> Any:
        self._ensure_loaded_on_thread()
        mx = self._mx
        np = self._np
        layer_end = int(self._layer_end) if self._layer_end is not None else 0
        ids = self._encode_prompt(text)
        if not ids:
            raise ValueError("text encoded to empty token sequence")
        tok_mx = mx.array([ids], dtype=mx.int32)
        h_lo = self._embed_rows(tok_mx)
        for li in range(layer_end):
            h_lo, _ = self._run_block_with_kv(h_lo, li, {}, 1.0, 0, None)
        h_f32 = h_lo[0].astype(mx.float32)
        mx.eval(h_f32)
        return np.asarray(np.array(h_f32, copy=False), dtype=np.float32)

    def stream_multi_trigger_interleaved(
        self,
        segments: Sequence[tuple[str, Any | None]],
        *,
        max_new_tokens_per_seg: int = 24,
        stop_token_ids: Sequence[int] = (198,),
    ) -> dict[str, Any]:
        """Stream one unified answer across multiple silent Wasmtime injection points.

        Each element in `segments` is `(prompt_or_bridge_text, injected_tokens_or_None)`.
        Maintains continuous dual KV caches (lower + upper) across every trigger so later
        segments attend to all prior prompts and injected execution results with 0 code tokens.
        """
        return self._run_on_mlx_thread(
            lambda: self._stream_multi_trigger_on_thread(
                segments,
                max_new_tokens_per_seg=max_new_tokens_per_seg,
                stop_token_ids=stop_token_ids,
            )
        )

    def _stream_multi_trigger_on_thread(
        self,
        segments: Sequence[tuple[str, Any | None]],
        *,
        max_new_tokens_per_seg: int = 24,
        stop_token_ids: Sequence[int] = (198,),
    ) -> dict[str, Any]:
        if not self._load_upper_tail:
            raise RuntimeError(
                "stream_multi_trigger_interleaved requires "
                "MlxQwenResidualBackend(..., load_upper_tail=True)"
            )
        if not segments:
            raise ValueError("segments must be non-empty")
        self._ensure_loaded_on_thread()
        t_start = time.perf_counter()
        mx = self._mx
        np = self._np

        layer_end = int(self._layer_end) if self._layer_end is not None else 0
        stop_set = {int(t) for t in stop_token_ids}
        stop_set.update((151645, 151643))

        kv_lower: list[tuple[Any, Any]] | None = None
        kv_upper: list[tuple[Any, Any]] | None = None
        lo_offset = 0
        up_offset = 0
        seg_outputs: list[dict[str, Any]] = []
        total_injected = 0
        all_finite = True

        for seg_idx, (seg_text, injected_tokens) in enumerate(segments):
            ids = self._encode_prompt(seg_text)
            if ids:
                tok_mx = mx.array([ids], dtype=mx.int32)
                h_lo = self._embed_rows(tok_mx)
                new_kv_lower: list[tuple[Any, Any]] = []
                for li in range(layer_end):
                    prev_l = None if kv_lower is None else kv_lower[li]
                    h_lo, kv_l = self._run_block_with_kv(h_lo, li, {}, 1.0, lo_offset, prev_l)
                    new_kv_lower.append(kv_l)
                kv_lower = new_kv_lower
                lo_offset += len(ids)
                x_in = h_lo
            else:
                x_in = None

            inj_count = 0
            if injected_tokens is not None:
                inj_np = np.asarray(injected_tokens, dtype=np.float32)
                if inj_np.ndim == 1:
                    inj_np = inj_np[None, :]
                if inj_np.ndim == 3 and inj_np.shape[0] == 1:
                    inj_np = inj_np[0]
                if inj_np.ndim != 2 or inj_np.shape[1] != self._d_model:
                    raise ValueError(
                        f"injected_tokens must have shape [K, {self._d_model}], got {inj_np.shape}"
                    )
                inj_count = int(inj_np.shape[0])
                total_injected += inj_count
                inj_mx = mx.array(inj_np[None, :, :], dtype=self._act_dtype)
                x_in = inj_mx if x_in is None else mx.concatenate([x_in, inj_mx], axis=1)

            if x_in is None or kv_lower is None:
                raise ValueError(f"segment {seg_idx} produced no tokens to feed")

            new_kv_upper: list[tuple[Any, Any]] = []
            x_up = x_in
            for idx, li in enumerate(range(layer_end, self._n_layers)):
                prev_u = None if kv_upper is None else kv_upper[idx]
                x_up, kv_u = self._run_block_with_kv(x_up, li, {}, 1.0, up_offset, prev_u)
                new_kv_upper.append(kv_u)
            kv_upper = new_kv_upper
            up_offset += int(x_in.shape[1])

            logits_0 = self._lm_head_logits(x_up[:, -1:, :]).astype(mx.float32)
            eval_list: list[Any] = [logits_0]
            for k_t, v_t in kv_lower:
                eval_list.extend((k_t, v_t))
            for k_t, v_t in kv_upper:
                eval_list.extend((k_t, v_t))
            mx.eval(eval_list)
            ls_np = np.asarray(np.array(logits_0, copy=False), dtype=np.float32)
            if not bool(np.isfinite(ls_np).all()):
                all_finite = False
                seg_outputs.append(
                    {"segment": seg_idx, "text": "", "token_ids": [], "injected": inj_count}
                )
                break

            gen: list[int] = []
            cur_tok = int(np.argmax(ls_np))
            for step in range(max(0, int(max_new_tokens_per_seg))):
                if cur_tok < 0 or cur_tok in stop_set:
                    break
                gen.append(cur_tok)
                if step + 1 >= int(max_new_tokens_per_seg):
                    break
                step_mx = self._embed_rows(mx.array([[cur_tok]], dtype=mx.int32))
                new_kvl2: list[tuple[Any, Any]] = []
                for li in range(layer_end):
                    step_mx, kv_l = self._run_block_with_kv(
                        step_mx, li, {}, 1.0, lo_offset, kv_lower[li]
                    )
                    new_kvl2.append(kv_l)
                kv_lower = new_kvl2
                lo_offset += 1

                new_kvu2: list[tuple[Any, Any]] = []
                for idx, li in enumerate(range(layer_end, self._n_layers)):
                    step_mx, kv_u = self._run_block_with_kv(
                        step_mx, li, {}, 1.0, up_offset, kv_upper[idx]
                    )
                    new_kvu2.append(kv_u)
                kv_upper = new_kvu2
                up_offset += 1

                logits_s = self._lm_head_logits(step_mx).astype(mx.float32)
                mx.eval(logits_s)
                lstep_np = np.asarray(np.array(logits_s, copy=False), dtype=np.float32)
                if not bool(np.isfinite(lstep_np).all()):
                    all_finite = False
                    break
                cur_tok = int(np.argmax(lstep_np))

            seg_outputs.append(
                {
                    "segment": seg_idx,
                    "text": self.decode_token_ids(gen),
                    "token_ids": gen,
                    "injected": inj_count,
                }
            )

        return {
            "segments": seg_outputs,
            "combined_text": " | ".join(s["text"] for s in seg_outputs),
            "total_injected": total_injected,
            "all_finite": all_finite,
            "total_ms": round((time.perf_counter() - t_start) * 1000.0, 3),
        }

    def _stream_interleaved_readout_on_thread(
        self,
        prompt: str,
        *,
        injected_tokens: Any | None = None,
        max_new_tokens: int = 16,
        stop_token_ids: Sequence[int] = (198,),
    ) -> dict[str, Any]:
        if not self._load_upper_tail:
            raise RuntimeError(
                "stream_interleaved_readout requires "
                "MlxQwenResidualBackend(..., load_upper_tail=True)"
            )
        self._ensure_loaded_on_thread()
        t_start = time.perf_counter()
        mx = self._mx
        np = self._np

        layer_end = int(self._layer_end) if self._layer_end is not None else 0
        ids = self._encode_prompt(prompt)
        p_len = len(ids)

        # 1. Lower prefill (layers 0..layer_end-1) with optional lower-KV prefix reuse
        t_lo = time.perf_counter()
        lower_kv_reused_tokens = 0
        reused_kv: list[tuple[Any, Any]] | None = None
        reused_h_prefix: Any | None = None
        if self._lower_kv_cache is not None:
            reused_kv, reused_h_prefix, candidate_p = self._lower_kv_cache.match(
                ids, layer_end=layer_end, require_no_lora=True
            )
            if reused_kv is not None and reused_h_prefix is not None and candidate_p > 0:
                lower_kv_reused_tokens = candidate_p

        if (
            lower_kv_reused_tokens == p_len
            and reused_kv is not None
            and reused_h_prefix is not None
        ):
            h_lo = reused_h_prefix
            kv_lower = reused_kv
        else:
            suffix_ids = ids[lower_kv_reused_tokens:]
            tok_mx = mx.array([suffix_ids], dtype=mx.int32)
            h_suf = self._embed_rows(tok_mx)
            kv_lower = []
            for li in range(layer_end):
                past_layer_kv = (
                    reused_kv[li]
                    if (reused_kv is not None and lower_kv_reused_tokens > 0)
                    else None
                )
                h_suf, kv_l = self._run_block_with_kv(
                    h_suf, li, {}, 1.0, lower_kv_reused_tokens, past_layer_kv
                )
                kv_lower.append(kv_l)
            h_lo = (
                mx.concatenate([reused_h_prefix, h_suf], axis=1)
                if (reused_h_prefix is not None and lower_kv_reused_tokens > 0)
                else h_suf
            )
            eval_lo: list[Any] = [h_lo]
            for k_t, v_t in kv_lower:
                eval_lo.extend((k_t, v_t))
            mx.eval(eval_lo)
            if self._lower_kv_cache is not None:
                self._lower_kv_cache.store(
                    ids, kv_lower, layer_end=layer_end, h_lo=h_lo, has_lora=False
                )
        prefill_lower_ms = (time.perf_counter() - t_lo) * 1000.0

        # 2. Optional mid-forward-pass injection + upper prefill (layers layer_end..n_layers-1)
        t_up = time.perf_counter()
        inj_count = 0
        if injected_tokens is not None:
            inj_np = np.asarray(injected_tokens, dtype=np.float32)
            if inj_np.ndim == 1:
                inj_np = inj_np[None, :]
            if inj_np.ndim == 3 and inj_np.shape[0] == 1:
                inj_np = inj_np[0]
            if inj_np.ndim != 2 or inj_np.shape[1] != self._d_model:
                raise ValueError(
                    f"injected_tokens must have shape [K, {self._d_model}], got {inj_np.shape}"
                )
            if not bool(np.isfinite(inj_np).all()):
                raise ValueError("injected_tokens contains non-finite values")
            inj_count = int(inj_np.shape[0])
            inj_mx = mx.array(inj_np[None, :, :], dtype=self._act_dtype)
            x_up = mx.concatenate([h_lo, inj_mx], axis=1)
        else:
            x_up = h_lo

        kv_upper: list[tuple[Any, Any]] = []
        for li in range(layer_end, self._n_layers):
            x_up, kv_u = self._run_block_with_kv(x_up, li, {}, 1.0, 0, None)
            kv_upper.append(kv_u)
        logits_0_f32 = self._lm_head_logits(x_up[:, -1:, :]).astype(mx.float32)
        eval_up: list[Any] = [logits_0_f32]
        for k_t, v_t in kv_upper:
            eval_up.extend((k_t, v_t))
        mx.eval(eval_up)
        prefill_upper_ms = (time.perf_counter() - t_up) * 1000.0

        first_logits_np = np.asarray(np.array(logits_0_f32, copy=False), dtype=np.float32)
        all_finite = bool(np.isfinite(first_logits_np).all())

        stop_set = {int(t) for t in stop_token_ids}
        for special_end in (151645, 151643):
            stop_set.add(special_end)

        # 3. Streaming autoregressive decode maintaining BOTH lower & upper KV caches
        t_dec = time.perf_counter()
        generated: list[int] = []
        stop_reason = "max_tokens"
        cur_tok = int(np.argmax(first_logits_np)) if all_finite else -1
        compile_budget_cache = self._compile_budget_cache
        n_upper_layers = max(0, int(self._n_layers) - int(layer_end))
        for step in range(max(0, int(max_new_tokens))):
            if cur_tok < 0 or cur_tok in stop_set:
                stop_reason = "stop_token"
                break
            generated.append(cur_tok)
            if step + 1 >= int(max_new_tokens):
                break
            step_tok_mx = mx.array([[cur_tok]], dtype=mx.int32)
            hs = self._embed_rows(step_tok_mx)
            lo_offset = p_len + step
            new_kv_lower: list[tuple[Any, Any]] = []
            for li in range(layer_end):
                hs, kv_l = self._run_block_with_kv(hs, li, {}, 1.0, lo_offset, kv_lower[li])
                new_kv_lower.append(kv_l)
            kv_lower = new_kv_lower

            up_offset = p_len + inj_count + step
            if compile_budget_cache is not None and n_upper_layers > 0:
                kv_bucket_pow2 = 1 << max(4, (up_offset + 1).bit_length())
                c_key = (int(layer_end), int(self._n_layers), kv_bucket_pow2)
                est_bytes = max(1, n_upper_layers * 256 * 1024)

                def _make_upper_step(
                    _layer_end: int = int(layer_end),
                    _n_layers: int = int(self._n_layers),
                ) -> Any:
                    def _step_fn(
                        h_in: Any,
                        off_val: Any,
                        *flat_kv: Any,
                    ) -> tuple[Any, ...]:
                        cur_h = h_in
                        out_kv: list[Any] = []
                        for u_idx, u_li in enumerate(range(_layer_end, _n_layers)):
                            cur_h, (kn, vn) = self._run_block_with_kv(
                                cur_h,
                                u_li,
                                {},
                                1.0,
                                off_val,
                                (flat_kv[2 * u_idx], flat_kv[2 * u_idx + 1]),
                            )
                            out_kv.extend((kn, vn))
                        return (cur_h, *out_kv)

                    return mx.compile(_step_fn)

                compiled_upper = compile_budget_cache.get_or_compile(
                    c_key, est_bytes, _make_upper_step
                )
                flat_past: list[Any] = []
                for k_u, v_u in kv_upper:
                    flat_past.extend((k_u, v_u))
                try:
                    c_out = compiled_upper(hs, up_offset, *flat_past)
                    hs = c_out[0]
                    kv_upper = [
                        (c_out[1 + 2 * u_idx], c_out[2 + 2 * u_idx])
                        for u_idx in range(n_upper_layers)
                    ]
                except Exception:
                    compile_budget_cache.invalidate(c_key)
                    new_kv_upper_fb: list[tuple[Any, Any]] = []
                    for idx, li in enumerate(range(layer_end, self._n_layers)):
                        hs, kv_u = self._run_block_with_kv(
                            hs, li, {}, 1.0, up_offset, kv_upper[idx]
                        )
                        new_kv_upper_fb.append(kv_u)
                    kv_upper = new_kv_upper_fb
            else:
                new_kv_upper: list[tuple[Any, Any]] = []
                for idx, li in enumerate(range(layer_end, self._n_layers)):
                    hs, kv_u = self._run_block_with_kv(hs, li, {}, 1.0, up_offset, kv_upper[idx])
                    new_kv_upper.append(kv_u)
                kv_upper = new_kv_upper

            logits_s_f32 = self._lm_head_logits(hs).astype(mx.float32)
            mx.eval(logits_s_f32)
            ls_np = np.asarray(np.array(logits_s_f32, copy=False), dtype=np.float32)
            if not bool(np.isfinite(ls_np).all()):
                all_finite = False
                stop_reason = "non_finite"
                break
            cur_tok = int(np.argmax(ls_np))
        decode_ms = (time.perf_counter() - t_dec) * 1000.0
        total_ms = (time.perf_counter() - t_start) * 1000.0

        out_payload: dict[str, Any] = {
            "text": self.decode_token_ids(generated),
            "token_ids": generated,
            "stop_reason": stop_reason,
            "injected_count": inj_count,
            "lower_kv_reused_tokens": lower_kv_reused_tokens,
            "first_logits_last": first_logits_np,
            "all_finite": all_finite,
            "prefill_lower_ms": round(prefill_lower_ms, 3),
            "prefill_upper_ms": round(prefill_upper_ms, 3),
            "decode_ms": round(decode_ms, 3),
            "total_ms": round(total_ms, 3),
        }
        if compile_budget_cache is not None:
            out_payload["compile_cache_stats"] = compile_budget_cache.stats()
        return out_payload

    def resume_upper_layers(
        self,
        h_split: Any,
        injected_tokens: Any | None = None,
        *,
        top_k: int = 8,
    ) -> dict[str, Any]:
        """Resume layers `[layer_end, n_layers) -> norm -> lm_head` from `H_{layer_end}`.

        When `injected_tokens` (`[K_inj, d_model]`) is provided, appends those projected
        execution-result embeddings straight into the residual stream before upper layers run.
        """
        return self._run_on_mlx_thread(
            lambda: self._resume_upper_layers_on_thread(
                h_split, injected_tokens=injected_tokens, top_k=top_k
            )
        )

    def _resume_upper_layers_on_thread(
        self,
        h_split: Any,
        *,
        injected_tokens: Any | None = None,
        top_k: int = 8,
    ) -> dict[str, Any]:
        if not self._load_upper_tail:
            raise RuntimeError(
                "resume_upper_layers requires MlxQwenResidualBackend(..., load_upper_tail=True)"
            )
        self._ensure_loaded_on_thread()
        t0 = time.perf_counter()
        mx = self._mx
        np = self._np

        hs_np = np.asarray(h_split, dtype=np.float32)
        if hs_np.ndim == 3 and hs_np.shape[0] == 1:
            hs_np = hs_np[0]
        if hs_np.ndim != 2 or hs_np.shape[1] != self._d_model:
            raise ValueError(f"h_split must have shape [T, {self._d_model}], got {hs_np.shape}")
        if not bool(np.isfinite(hs_np).all()):
            raise ValueError("h_split contains non-finite values")
        rms_in = float(np.sqrt(np.mean(hs_np * hs_np)))

        inj_count = 0
        if injected_tokens is not None:
            inj_np = np.asarray(injected_tokens, dtype=np.float32)
            if inj_np.ndim == 1:
                inj_np = inj_np[None, :]
            if inj_np.ndim == 3 and inj_np.shape[0] == 1:
                inj_np = inj_np[0]
            if inj_np.ndim != 2 or inj_np.shape[1] != self._d_model:
                raise ValueError(
                    f"injected_tokens must have shape [K, {self._d_model}], got {inj_np.shape}"
                )
            if not bool(np.isfinite(inj_np).all()):
                raise ValueError("injected_tokens contains non-finite values")
            inj_count = int(inj_np.shape[0])
            seq_np = np.concatenate([hs_np, inj_np], axis=0)
        else:
            seq_np = hs_np

        h = mx.array(seq_np[None, :, :], dtype=self._act_dtype)
        layer_end = int(self._layer_end) if self._layer_end is not None else 0
        for li in range(layer_end, self._n_layers):
            h = self._run_block(h, li, {}, 1.0)
        h_last = mx.fast.rms_norm(h[:, -1:, :], self._weights["model.norm.weight"], self._rms_eps)
        if "lm_head.scales" in self._weights:
            logits = self._qlinear_fn(h_last, "lm_head", with_bias=False)[0, 0, :]
        elif "lm_head.weight" in self._weights:
            logits = (h_last @ self._weights["lm_head.weight"].T)[0, 0, :]
        elif self._tie_word_embeddings and "model.embed_tokens.scales" in self._weights:
            logits = self._qlinear_fn(h_last, "model.embed_tokens", with_bias=False)[0, 0, :]
        else:
            logits = (h_last @ self._weights["model.embed_tokens.weight"].T)[0, 0, :]

        logits_f32 = logits.astype(mx.float32)
        h_last_f32 = h_last[0, 0, :].astype(mx.float32)
        mx.eval(logits_f32, h_last_f32)
        logits_np = np.asarray(np.array(logits_f32, copy=False), dtype=np.float32)
        h_last_np = np.asarray(np.array(h_last_f32, copy=False), dtype=np.float32)
        upper_ms = (time.perf_counter() - t0) * 1000.0
        all_finite = bool(np.isfinite(logits_np).all())
        rms_out = float(np.sqrt(np.mean(h_last_np * h_last_np))) if all_finite else float("nan")

        k = max(1, min(int(top_k), int(logits_np.shape[0])))
        probs_top_k: list[dict[str, Any]] = []
        if all_finite:
            lmax = float(np.max(logits_np))
            ex = np.exp(logits_np.astype(np.float64) - lmax)
            probs = ex / np.sum(ex)
            top_idx = np.argpartition(probs, -k)[-k:]
            top_idx = top_idx[np.argsort(probs[top_idx])[::-1]]
            for ti in top_idx:
                tid = int(ti)
                probs_top_k.append(
                    {
                        "token_id": tid,
                        "token": self.decode_token_id(tid),
                        "prob": round(float(probs[tid]), 6),
                        "logit": round(float(logits_np[tid]), 4),
                    }
                )
        return {
            "logits_last": logits_np,
            "probs_top_k": probs_top_k,
            "upper_ms": round(upper_ms, 3),
            "seq_len": int(seq_np.shape[0]),
            "injected_count": inj_count,
            "all_finite": all_finite,
            "rms_in": round(rms_in, 4),
            "rms_out": round(rms_out, 4),
        }

    def project_feedback_tokens(
        self,
        z_obs: Any,
        z_spec: Any,
        pass_rate: float,
    ) -> Any:
        """Project `(z_obs, z_spec, pass_rate)` into `[num_tokens, d_out]` float32 soft tokens."""
        return self._run_on_mlx_thread(
            lambda: self._project_feedback_tokens_on_thread(z_obs, z_spec, pass_rate)
        )

    def _project_feedback_tokens_on_thread(
        self,
        z_obs: Any,
        z_spec: Any,
        pass_rate: float,
    ) -> Any:
        self._ensure_loaded_on_thread()
        if self._fb_proj is None:
            raise ValueError("`feedback_proj_weights` was not configured on MlxQwenResidualBackend")
        mx = self._mx
        np = self._np
        fb = self._fb_proj
        zo = mx.array(np.asarray(z_obs, dtype=np.float32).reshape(1, -1), dtype=mx.float32)
        zs = mx.array(np.asarray(z_spec, dtype=np.float32).reshape(1, -1), dtype=mx.float32)
        pr = mx.array([[float(pass_rate)]], dtype=mx.float32)
        x = mx.concatenate([zo, zs, zs - zo, pr], axis=-1)
        x = self._layer_norm_f32(mx, x, fb["ln_in.weight"], fb["ln_in.bias"])
        h = self._gelu_tanh(mx, x @ fb["fc1.weight"].T + fb["fc1.bias"])
        h = self._gelu_tanh(mx, h @ fb["fc2.weight"].T + fb["fc2.bias"])
        flat = (h @ fb["fc_out.weight"].T + fb["fc_out.bias"]).reshape(
            fb["_num_tokens"], fb["_d_out"]
        )
        out = self._layer_norm_f32(mx, flat + fb["pos_emb"], fb["ln_out.weight"], fb["ln_out.bias"])
        mx.eval(out)
        return np.ascontiguousarray(np.array(out, copy=False), dtype=np.float32)

    def refine_turn2_hidden(self, prompt: str, soft_tokens: Any) -> Any:
        """Append `soft_tokens` after `H_{layer_start}` and re-run layers `[layer_start, layer_end)`."""
        return self._run_on_mlx_thread(
            lambda: self._refine_turn2_hidden_on_thread(prompt, soft_tokens)
        )

    def _refine_turn2_hidden_on_thread(self, prompt: str, soft_tokens: Any) -> Any:
        self._ensure_loaded_on_thread()
        mx = self._mx
        np = self._np
        h_start = self.cached_h_start(prompt)
        if h_start is None:
            h_start, _ = self._extract_mid_pair_on_thread(prompt)
        soft_np = np.asarray(soft_tokens, dtype=np.float32)
        if soft_np.ndim == 3:
            soft_np = soft_np[0]
        if soft_np.ndim != 2 or int(soft_np.shape[1]) != self._d_model:
            raise ValueError(
                f"soft_tokens must have shape [num_tokens, {self._d_model}], got {soft_np.shape}"
            )
        max_keep = max(1, self.max_enc_len - int(soft_np.shape[0]))
        h_trim = mx.array(np.asarray(h_start[:max_keep], dtype=np.float32), dtype=self._act_dtype)
        soft_mx = mx.array(soft_np, dtype=self._act_dtype)
        h_aug = mx.concatenate([h_trim, soft_mx], axis=0)[None, :, :]
        h_t2 = self._turn2_forward(h_aug)[0].astype(mx.float16)
        mx.eval(h_t2)
        return np.ascontiguousarray(np.array(h_t2, copy=False), dtype=np.float16)

    def extract_hidden_states(self, prompt: str) -> Any:
        """Extract `H_{layer_end}` float16 sequence `[T, d_model]` cleanly via Metal."""
        _, he_np = self.extract_mid_pair(prompt)
        return he_np

    def warmup(self) -> None:
        """Load partial weights once and compile shapeless Metal kernels."""
        self._run_on_mlx_thread(self._warmup_on_thread)

    @property
    def native_head_metadata(self) -> dict[str, Any] | None:
        """Return validated `qwen25_native_wasm_head_v1` metadata when configured."""
        return dict(self._native_head_meta) if self._native_head_meta is not None else None

    def _warmup_on_thread(self) -> None:
        self._ensure_loaded_on_thread()
        self._extract_mid_pair_on_thread("warmup prompt")
        self._extract_mid_pair_on_thread("warmup")


class LocalLatentRuntime:
    """In-process local LLM residual extractor + persistent binary `LatentSession` + `ManifoldClient`."""

    def __init__(
        self,
        backend: ResidualExtractor,
        *,
        decoder_weights: str | Path | None = None,
        manifold_bin: str | Path | None = None,
        auto_download_models: bool = False,
        turn2_fn: Any = None,
    ) -> None:
        self.backend = backend
        self._turn2_fn = turn2_fn
        if decoder_weights is not None:
            self.decoder_weights: str | None = str(decoder_weights)
        elif auto_download_models:
            self.decoder_weights = str(
                ensure_model_asset("direct_latent_decoder_v1.safetensors", download=True)
            )
        else:
            self.decoder_weights = None
        self._session_decoder_weights = self.decoder_weights
        session_env = (
            {"MANIFOLD_DIRECT_DECODER": self.decoder_weights}
            if self.decoder_weights is not None
            else None
        )
        self._latent = LatentSession(binary=manifold_bin, env=session_env)
        self._mcp = ManifoldClient(binary=manifold_bin)

    def warmup(self) -> dict[str, Any]:
        """Warm local Metal kernels and persistent `manifold latent-server` before traffic."""
        ping_info = self._latent.ping()
        warm_fn = getattr(self.backend, "warmup", None)
        if callable(warm_fn):
            warm_fn()
        return ping_info

    def __enter__(self) -> LocalLatentRuntime:
        self._latent.__enter__()
        self._mcp.__enter__()
        return self

    def __exit__(self, exc_type: object, exc: object, tb: object) -> None:
        self._latent.__exit__(exc_type, exc, tb)
        self._mcp.__exit__(exc_type, exc, tb)
        close_fn = getattr(self.backend, "close", None)
        if callable(close_fn):
            close_fn()

    def close(self) -> None:
        self._latent.close()
        self._mcp.close()
        close_fn = getattr(self.backend, "close", None)
        if callable(close_fn):
            close_fn()

    def compile_from_prompt(
        self,
        prompt: str,
        *,
        param_types: list[str] | None = None,
        result_type: str | None = None,
        typed_cases: list[dict[str, Any]] | None = None,
        slice_input: tuple[list[int] | list[float], str] | None = None,
        locals: list[str] | None = None,
        memory_pages: int | None = None,
        effort: str = "fast",
        budget_ms: int = 3000,
        decompile: str | None = None,
        emit_component: bool = False,
        verify_component: bool = False,
        package: str = "vectorcompiler:local@0.6.0",
        interface: str = "exports",
        slice_params: list[dict[str, Any]] | None = None,
    ) -> dict[str, Any]:
        """Compile local LLM hidden states to Wasm and return available verification evidence.

        The bundled latent server raises ManifoldError for typed misses. A second
        pass requires a compatible server to return a successful unsolved result.
        """
        if not prompt.strip():
            raise ManifoldError("`prompt` must be a non-empty string")

        t0 = time.perf_counter()
        hidden = self.backend.extract_hidden_states(prompt)
        llm_ms = round((time.perf_counter() - t0) * 1000.0, 2)

        eff_cases = list(typed_cases) if typed_cases is not None else None
        if slice_input is not None and eff_cases is None:
            values, elem_kind = slice_input
            mem_hex, sargs = encode_slice_memory(values, elem_kind)
            eff_cases = [
                {
                    "args": sargs,
                    "expect": {"type": result_type or "i32", "value": 0},
                    "memory_hex": mem_hex,
                }
            ]

        t1 = time.perf_counter()
        eff_adapter = (
            None if self.decoder_weights == self._session_decoder_weights else self.decoder_weights
        )
        synth_resp = self._latent.synth(
            hidden,
            dtype="f16",
            adapter_weights=eff_adapter,
            param_types=param_types,
            result_type=result_type,
            typed_cases=eff_cases,
            locals=locals,
            memory_pages=memory_pages,
            effort=effort,
            budget_ms=budget_ms,
            decompile=decompile,
        )
        res = synth_resp.get("result") or {}
        turn2_used = False

        # Compatibility path for successful unsolved replies. The bundled server
        # reports typed misses as error frames without feedback and raises above.
        if eff_cases and res.get("ok") is True and res.get("solved_cases") is False:
            h_turn2: Any | None = None
            if self._turn2_fn is not None:
                h_turn2 = self._turn2_fn(prompt, hidden, res, eff_cases)
            else:
                z_obs = synth_resp.get("z_obs")
                z_spec = synth_resp.get("z_spec")
                has_obs = z_obs is not None and len(z_obs) > 0
                has_spec = z_spec is not None and len(z_spec) > 0
                proj_fn = getattr(self.backend, "project_feedback_tokens", None)
                refine_fn = getattr(self.backend, "refine_turn2_hidden", None)
                has_fb = getattr(self.backend, "_fb_proj", None) is not None
                if has_fb and callable(proj_fn) and callable(refine_fn) and has_obs and has_spec:
                    total = float(res.get("cases_total") or len(eff_cases) or 0)
                    pass_rate = float(res.get("cases_passed", 0)) / total if total > 0 else 0.0
                    soft_tokens = proj_fn(z_obs, z_spec, pass_rate)
                    h_turn2 = refine_fn(prompt, soft_tokens)
            if h_turn2 is not None:
                turn2_used = True
                synth_resp = self._latent.synth(
                    h_turn2,
                    dtype="f16",
                    adapter_weights=eff_adapter,
                    param_types=param_types,
                    result_type=result_type,
                    typed_cases=eff_cases,
                    locals=locals,
                    memory_pages=memory_pages,
                    effort=effort,
                    budget_ms=budget_ms,
                    decompile=decompile,
                )
                res = synth_resp.get("result") or {}

        manifold_ms = round((time.perf_counter() - t1) * 1000.0, 2)

        comp_info: dict[str, Any] | None = None
        if emit_component and isinstance(res.get("module"), dict):
            comp_info = self._mcp.emit_component(
                ir=res["module"],
                package=package,
                interface=interface,
                slice_params=slice_params,
                verify_component=verify_component,
            )

        out: dict[str, Any] = {
            "ok": bool(res.get("ok", False)),
            "module": res.get("module"),
            "wasm_bytes": res.get("wasm_bytes"),
            "ir_sha256": res.get("ir_sha256"),
            "link_strategy": res.get("link_strategy"),
            "solved_cases": res.get("solved_cases"),
            "cases_passed": res.get("cases_passed"),
            "cases_total": res.get("cases_total"),
            "formal_equivalent": res.get("formal_equivalent"),
            "decompile": res.get("decompiled"),
            "telemetry": {
                "llm_ms": llm_ms,
                "manifold_ms": manifold_ms,
                "turn2_used": turn2_used,
                "code_tokens_emitted": 0,
            },
        }
        for key in ("solver", "proven_formal", "equivalent", "receipt_digest"):
            if key in res:
                out[key] = res[key]
        if comp_info is not None:
            out["component"] = comp_info
        return out
