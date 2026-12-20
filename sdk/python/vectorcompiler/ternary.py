"""Packed 1.58-bit ternary (`{-1, 0, +1}`) quantization and MatMul-free gate inference.

Bit-level layout matches `crates/vc-bridge/src/ternary.rs` (`LSB-first` 2-bit per weight):
- `0b00` -> `0`
- `0b01` -> `+1`
- `0b10` -> `-1`
- `0b11` -> `0` (reserved)
"""

from __future__ import annotations

import json
import math
import time
from collections.abc import Mapping
from pathlib import Path
from typing import TYPE_CHECKING, Any, Literal

from .latent_gate import GATE_MODES, GateVerdict, _gelu_tanh, _sigmoid, _softmax, _validate_h_split

if TYPE_CHECKING:
    import numpy as np
else:
    try:
        import numpy as np
    except ImportError:  # pragma: no cover - optional dependency
        np = None  # type: ignore[assignment]

TERNARY_GATE_ARCH = "vc_single_pass_gate_ternary_v1"


def _require_numpy() -> Any:
    if np is None:
        raise ImportError(
            "numpy is required for vectorcompiler.ternary; "
            "install with `pip install 'vectorcompiler[numpy]'`."
        )
    return np


def quantize_absmean_ternary(w: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Quantize a 2D weight matrix `[out, in]` via BitNet b1.58 per-row absmean scaling."""
    _require_numpy()
    arr = np.asarray(w, dtype=np.float32)
    if arr.ndim != 2:
        raise ValueError(f"expected 2D weight matrix, got shape {arr.shape}")
    scales = np.maximum(np.mean(np.abs(arr), axis=1), 1e-8).astype(np.float32)
    trits = np.clip(np.rint(arr / scales[:, None]), -1.0, 1.0).astype(np.int8)
    return trits, scales


def pack_ternary_2bit(w_trit: np.ndarray) -> np.ndarray:
    """Pack a 2D `{-1, 0, +1}` array `[out, in]` into `uint8` `[out, ceil(in / 4)]`."""
    _require_numpy()
    arr = np.asarray(w_trit, dtype=np.int8)
    if arr.ndim != 2:
        raise ValueError(f"expected 2D trit matrix, got shape {arr.shape}")
    out_f, in_f = arr.shape
    row_bytes = (in_f + 3) // 4
    padded_in = row_bytes * 4
    if padded_in != in_f:
        padded = np.zeros((out_f, padded_in), dtype=np.int8)
        padded[:, :in_f] = arr
    else:
        padded = arr
    codes = np.zeros_like(padded, dtype=np.uint8)
    codes[padded == 1] = 0b01
    codes[padded == -1] = 0b10
    codes4 = codes.reshape(out_f, row_bytes, 4)
    packed = (
        codes4[:, :, 0]
        | (codes4[:, :, 1] << np.uint8(2))
        | (codes4[:, :, 2] << np.uint8(4))
        | (codes4[:, :, 3] << np.uint8(6))
    ).astype(np.uint8, copy=False)
    return np.ascontiguousarray(packed)


def unpack_ternary_2bit(packed: np.ndarray, shape: tuple[int, int]) -> np.ndarray:
    """Unpack `uint8` `[out, ceil(in / 4)]` back to `int8` `{-1, 0, +1}` `[out, in]`."""
    _require_numpy()
    out_f, in_f = int(shape[0]), int(shape[1])
    row_bytes = (in_f + 3) // 4
    arr = np.asarray(packed, dtype=np.uint8)
    if arr.shape != (out_f, row_bytes):
        raise ValueError(f"expected packed shape {(out_f, row_bytes)}, got {arr.shape}")
    lut = np.array([0, 1, -1, 0], dtype=np.int8)
    c0 = lut[arr & np.uint8(0b11)]
    c1 = lut[(arr >> np.uint8(2)) & np.uint8(0b11)]
    c2 = lut[(arr >> np.uint8(4)) & np.uint8(0b11)]
    c3 = lut[(arr >> np.uint8(6)) & np.uint8(0b11)]
    unpacked = np.stack([c0, c1, c2, c3], axis=-1).reshape(out_f, row_bytes * 4)
    return np.ascontiguousarray(unpacked[:, :in_f])


def _save_mixed_safetensors_np(
    path: str | Path,
    tensors: Mapping[str, np.ndarray],
    metadata: Mapping[str, str],
) -> None:
    _require_numpy()
    dtype_map = {
        np.dtype("uint8"): "U8",
        np.dtype("float16"): "F16",
        np.dtype("float32"): "F32",
    }
    dest = Path(path)
    dest.parent.mkdir(parents=True, exist_ok=True)
    header: dict[str, Any] = {"__metadata__": {str(k): str(v) for k, v in metadata.items()}}
    blobs: list[bytes] = []
    offset = 0
    for name in sorted(tensors):
        arr = np.ascontiguousarray(tensors[name])
        st_dt = dtype_map.get(arr.dtype)
        if st_dt is None:
            raise ValueError(f"unsupported dtype {arr.dtype} for tensor {name!r}")
        raw = arr.tobytes()
        header[name] = {
            "dtype": st_dt,
            "shape": list(arr.shape),
            "data_offsets": [offset, offset + len(raw)],
        }
        blobs.append(raw)
        offset += len(raw)
    hdr_bytes = json.dumps(header, separators=(",", ":")).encode("utf-8")
    pad = (8 - (len(hdr_bytes) % 8)) % 8
    if pad:
        hdr_bytes += b" " * pad
    with dest.open("wb") as fh:
        fh.write(len(hdr_bytes).to_bytes(8, "little"))
        fh.write(hdr_bytes)
        for blob in blobs:
            fh.write(blob)


def _load_mixed_safetensors_np(path: str | Path) -> tuple[dict[str, np.ndarray], dict[str, str]]:
    _require_numpy()
    st_to_np = {"U8": np.uint8, "F16": np.float16, "F32": np.float32}
    src = Path(path)
    with src.open("rb") as fh:
        raw_len = fh.read(8)
        if len(raw_len) != 8:
            raise ValueError(f"truncated safetensors header: {src}")
        hdr_len = int.from_bytes(raw_len, "little")
        hdr = json.loads(fh.read(hdr_len).decode("utf-8"))
        data = fh.read()
    meta = {str(k): str(v) for k, v in (hdr.get("__metadata__") or {}).items()}
    tensors: dict[str, np.ndarray] = {}
    for name, info in hdr.items():
        if name == "__metadata__":
            continue
        dt = st_to_np.get(str(info["dtype"]))
        if dt is None:
            raise ValueError(f"unsupported safetensors dtype {info['dtype']!r} for {name!r}")
        start, end = int(info["data_offsets"][0]), int(info["data_offsets"][1])
        shape = tuple(int(d) for d in info["shape"])
        arr = np.frombuffer(
            data, dtype=dt, count=(end - start) // np.dtype(dt).itemsize, offset=start
        )
        tensors[name] = np.array(arr.reshape(shape), dtype=dt, copy=True)
    return tensors, meta


class TernarySinglePassGate:
    """Packed 1.58-bit ternary `SinglePassLatentGate` matching `GateVerdict` identically."""

    def __init__(
        self,
        *,
        d_model: int,
        hidden_dim: int,
        pool_q: np.ndarray,
        norm_w: np.ndarray,
        w1_packed: np.ndarray,
        w1_scale: np.ndarray,
        b1: np.ndarray,
        w_bin_packed: np.ndarray,
        w_bin_scale: np.ndarray,
        b_bin: np.ndarray,
        w_mode_packed: np.ndarray,
        w_mode_scale: np.ndarray,
        b_mode: np.ndarray,
        threshold: float = 0.5,
        layer_split: int = 32,
        source_model: str = "",
    ) -> None:
        _require_numpy()
        self.d_model = int(d_model)
        self.hidden_dim = int(hidden_dim)
        self.threshold = float(threshold)
        self.layer_split = int(layer_split)
        self.source_model = str(source_model)
        self.pool_q = np.ascontiguousarray(pool_q, dtype=np.float32)
        self.norm_w = np.ascontiguousarray(norm_w, dtype=np.float32)
        self.w1_packed = np.ascontiguousarray(w1_packed, dtype=np.uint8)
        self.w1_scale = np.ascontiguousarray(w1_scale, dtype=np.float32)
        self.b1 = np.ascontiguousarray(b1, dtype=np.float32)
        self.w_bin_packed = np.ascontiguousarray(w_bin_packed, dtype=np.uint8)
        self.w_bin_scale = np.ascontiguousarray(w_bin_scale, dtype=np.float32)
        self.b_bin = np.ascontiguousarray(b_bin, dtype=np.float32)
        self.w_mode_packed = np.ascontiguousarray(w_mode_packed, dtype=np.uint8)
        self.w_mode_scale = np.ascontiguousarray(w_mode_scale, dtype=np.float32)
        self.b_mode = np.ascontiguousarray(b_mode, dtype=np.float32)
        # Unpacked int8 view for fast vectorized NumPy evaluation
        self._w1_trit = unpack_ternary_2bit(self.w1_packed, (self.hidden_dim, 2 * self.d_model))
        self._w_bin_trit = unpack_ternary_2bit(self.w_bin_packed, (1, self.hidden_dim))
        self._w_mode_trit = unpack_ternary_2bit(self.w_mode_packed, (3, self.hidden_dim))

    @classmethod
    def from_dense(
        cls,
        *,
        d_model: int,
        hidden_dim: int,
        pool_q: np.ndarray,
        norm_w: np.ndarray,
        w1: np.ndarray,
        b1: np.ndarray,
        w_bin: np.ndarray,
        b_bin: np.ndarray,
        w_mode: np.ndarray,
        b_mode: np.ndarray,
        threshold: float = 0.5,
        layer_split: int = 32,
        source_model: str = "",
    ) -> TernarySinglePassGate:
        t1, s1 = quantize_absmean_ternary(w1)
        tb, sb = quantize_absmean_ternary(w_bin)
        tm, sm = quantize_absmean_ternary(w_mode)
        return cls(
            d_model=d_model,
            hidden_dim=hidden_dim,
            pool_q=pool_q,
            norm_w=norm_w,
            w1_packed=pack_ternary_2bit(t1),
            w1_scale=s1,
            b1=b1,
            w_bin_packed=pack_ternary_2bit(tb),
            w_bin_scale=sb,
            b_bin=b_bin,
            w_mode_packed=pack_ternary_2bit(tm),
            w_mode_scale=sm,
            b_mode=b_mode,
            threshold=threshold,
            layer_split=layer_split,
            source_model=source_model,
        )

    def _pool(self, h_split: np.ndarray) -> np.ndarray:
        scores = (h_split @ self.pool_q) / math.sqrt(float(self.d_model))
        weights = _softmax(scores)
        attn_pool = weights @ h_split
        last_tok = h_split[-1]
        feat = np.concatenate([attn_pool, last_tok], axis=0)
        rms = float(np.sqrt(np.mean(feat * feat) + 1e-6))
        return np.asarray((feat / rms) * self.norm_w, dtype=np.float32)

    def predict(self, h_split: Any, *, threshold: float | None = None) -> GateVerdict:
        t0 = time.perf_counter()
        eff_thresh = self.threshold if threshold is None else float(threshold)
        hs = _validate_h_split(h_split, self.d_model)
        x = self._pool(hs)
        h = _gelu_tanh(((self._w1_trit.astype(np.float32) @ x) * self.w1_scale) + self.b1)
        bin_logit = float(
            ((self._w_bin_trit.astype(np.float32) @ h) * self.w_bin_scale + self.b_bin)[0]
        )
        prob = _sigmoid(bin_logit)
        mode_logits = (self._w_mode_trit.astype(np.float32) @ h) * self.w_mode_scale + self.b_mode
        mode_probs_arr = _softmax(mode_logits)
        mode_idx = int(np.argmax(mode_probs_arr))
        mode: Literal["chat_prose", "tool_or_repo", "latent_compute"] = GATE_MODES[mode_idx]
        lat_ms = (time.perf_counter() - t0) * 1000.0
        return GateVerdict(
            should_execute=(prob >= eff_thresh and mode == "latent_compute"),
            probability=prob,
            mode=mode,
            mode_probs={m: float(mode_probs_arr[i]) for i, m in enumerate(GATE_MODES)},
            latency_ms=lat_ms,
        )

    def decide(self, h_split: Any) -> GateVerdict:
        return self.predict(h_split)

    def save(
        self, path: str | Path, *, vec_dtype: Literal["float16", "float32"] = "float16"
    ) -> None:
        vdt = np.float16 if vec_dtype == "float16" else np.float32
        tensors: dict[str, np.ndarray] = {
            "pool_q": self.pool_q.astype(vdt),
            "norm_w": self.norm_w.astype(vdt),
            "w1.w_packed": self.w1_packed,
            "w1.scale": self.w1_scale.astype(np.float32),
            "w1.bias": self.b1.astype(np.float32),
            "w_bin.w_packed": self.w_bin_packed,
            "w_bin.scale": self.w_bin_scale.astype(np.float32),
            "w_bin.bias": self.b_bin.astype(np.float32),
            "w_mode.w_packed": self.w_mode_packed,
            "w_mode.scale": self.w_mode_scale.astype(np.float32),
            "w_mode.bias": self.b_mode.astype(np.float32),
        }
        meta = {
            "arch": TERNARY_GATE_ARCH,
            "d_model": str(self.d_model),
            "hidden_dim": str(self.hidden_dim),
            "threshold": str(self.threshold),
            "layer_split": str(self.layer_split),
            "source_model": self.source_model,
            "encoding": "lsb_2bit_00=0_01=+1_10=-1",
        }
        _save_mixed_safetensors_np(path, tensors, meta)

    @classmethod
    def load(cls, path: str | Path) -> TernarySinglePassGate:
        tensors, meta = _load_mixed_safetensors_np(path)
        if meta.get("arch") != TERNARY_GATE_ARCH:
            raise ValueError(
                f"unexpected arch {meta.get('arch')!r} (expected {TERNARY_GATE_ARCH!r})"
            )
        return cls(
            d_model=int(meta["d_model"]),
            hidden_dim=int(meta["hidden_dim"]),
            pool_q=tensors["pool_q"].astype(np.float32),
            norm_w=tensors["norm_w"].astype(np.float32),
            w1_packed=tensors["w1.w_packed"],
            w1_scale=tensors["w1.scale"].astype(np.float32),
            b1=tensors["w1.bias"].astype(np.float32),
            w_bin_packed=tensors["w_bin.w_packed"],
            w_bin_scale=tensors["w_bin.scale"].astype(np.float32),
            b_bin=tensors["w_bin.bias"].astype(np.float32),
            w_mode_packed=tensors["w_mode.w_packed"],
            w_mode_scale=tensors["w_mode.scale"].astype(np.float32),
            b_mode=tensors["w_mode.bias"].astype(np.float32),
            threshold=float(meta.get("threshold", "0.5")),
            layer_split=int(meta.get("layer_split", "32")),
            source_model=str(meta.get("source_model", "")),
        )
