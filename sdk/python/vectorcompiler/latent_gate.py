"""`v28` Interleaved Latent Execution & Nemotron-Decision-style single-pass gate.

Provides:
- `SinglePassLatentGate`: `<0.2 ms` learned attention-pool + MLP binary (`noul`/execute)
  and 3-class (`chat_prose` / `tool_or_repo` / `latent_compute`) router over frozen `H_split`.
- `CandidateRerankerHead`: test-free `choice`/`score` reranker for `FLEx-Bo8` candidates.
- `ResultResidualProjector`: projects sandboxed Wasmtime execution results straight back
  into the LLM residual stream before upper layers resume (zero code tokens emitted).
- `InterleavedLatentExecutor`: end-to-end mid-forward-pass orchestration.
"""

from __future__ import annotations

import json
import math
import time
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING, Any, Literal

if TYPE_CHECKING:
    import numpy as np
else:
    try:
        import numpy as np
    except ImportError:  # pragma: no cover - optional dependency
        np = None  # type: ignore[assignment]


def _require_numpy() -> Any:
    if np is None:
        raise ImportError(
            "numpy is required for vectorcompiler.latent_gate; "
            "install with `pip install 'vectorcompiler[numpy]'`."
        )
    return np


GATE_MODES: tuple[Literal["chat_prose", "tool_or_repo", "latent_compute"], ...] = (
    "chat_prose",
    "tool_or_repo",
    "latent_compute",
)
_VALUE_KINDS: tuple[Literal["i32", "i64", "f32", "f64", "bytes", "trap"], ...] = (
    "i32",
    "i64",
    "f32",
    "f64",
    "bytes",
    "trap",
)
RESULT_FEATURE_DIM = 64
RESULT_SYMBOLS: tuple[str, ...] = (
    "<PAD>",
    "<START>",
    "<END>",
    "-",
    ".",
    "0",
    "1",
    "2",
    "3",
    "4",
    "5",
    "6",
    "7",
    "8",
    "9",
    "<TRAP>",
)
_RESULT_SYM_TO_ID: dict[str, int] = {sym: idx for idx, sym in enumerate(RESULT_SYMBOLS)}


def _save_safetensors_np(
    path: str | Path,
    tensors: Mapping[str, np.ndarray],
    metadata: Mapping[str, str],
) -> None:
    """Write a spec-compliant `.safetensors` file with zero external runtime dependencies."""
    _require_numpy()
    np_to_st_dtype = {
        np.dtype("float32"): "F32",
        np.dtype("float16"): "F16",
    }
    dest = Path(path)
    dest.parent.mkdir(parents=True, exist_ok=True)
    header: dict[str, Any] = {"__metadata__": {str(k): str(v) for k, v in metadata.items()}}
    blobs: list[bytes] = []
    offset = 0
    for name in sorted(tensors):
        arr = np.ascontiguousarray(tensors[name])
        st_dtype = np_to_st_dtype.get(arr.dtype)
        if st_dtype is None:
            arr = arr.astype(np.float32, copy=False)
            st_dtype = "F32"
        raw = arr.tobytes()
        header[name] = {
            "dtype": st_dtype,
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


def _load_safetensors_np(path: str | Path) -> tuple[dict[str, np.ndarray], dict[str, str]]:
    """Read a `.safetensors` file (`F32`/`F16`) with zero external runtime dependencies."""
    _require_numpy()
    st_to_np_dtype = {
        "F32": np.float32,
        "F16": np.float16,
    }
    src = Path(path)
    with src.open("rb") as fh:
        len_raw = fh.read(8)
        if len(len_raw) != 8:
            raise ValueError(f"truncated safetensors header: {src}")
        hdr_len = int.from_bytes(len_raw, "little")
        hdr = json.loads(fh.read(hdr_len).decode("utf-8"))
        data = fh.read()
    meta = {str(k): str(v) for k, v in (hdr.get("__metadata__") or {}).items()}
    tensors: dict[str, np.ndarray] = {}
    for name, info in hdr.items():
        if name == "__metadata__":
            continue
        dt_name = str(info["dtype"])
        np_dt = st_to_np_dtype.get(dt_name)
        if np_dt is None:
            raise ValueError(f"unsupported safetensors dtype {dt_name!r} for tensor {name!r}")
        start, end = int(info["data_offsets"][0]), int(info["data_offsets"][1])
        shape = tuple(int(d) for d in info["shape"])
        arr = np.frombuffer(
            data, dtype=np_dt, count=(end - start) // np.dtype(np_dt).itemsize, offset=start
        )
        tensors[name] = np.array(arr.reshape(shape), dtype=np.float32, copy=True)
    return tensors, meta


def _sigmoid(x: float) -> float:
    if x >= 0.0:
        z = math.exp(-min(x, 60.0))
        return 1.0 / (1.0 + z)
    z = math.exp(max(x, -60.0))
    return z / (1.0 + z)


def _softmax(xs: np.ndarray) -> np.ndarray:
    m = float(np.max(xs))
    ex = np.exp(xs.astype(np.float64) - m)
    return np.asarray(ex / np.sum(ex), dtype=np.float32)


def _gelu_tanh(x: np.ndarray) -> np.ndarray:
    k = math.sqrt(2.0 / math.pi)
    out = 0.5 * x * (1.0 + np.tanh(k * (x + 0.044715 * (x * x * x))))
    return np.asarray(out, dtype=np.float32)


def _validate_h_split(h_split: Any, expected_d_model: int) -> np.ndarray:
    arr = np.asarray(h_split, dtype=np.float32)
    if arr.ndim == 3 and arr.shape[0] == 1:
        arr = arr[0]
    if arr.ndim != 2 or arr.shape[0] < 1 or arr.shape[1] != expected_d_model:
        raise ValueError(f"h_split must have shape [T, {expected_d_model}], got {arr.shape}")
    if not bool(np.isfinite(arr).all()):
        raise ValueError("h_split contains non-finite values")
    return arr


@dataclass(frozen=True, slots=True)
class GateVerdict:
    """Single-pass neural gate decision over frozen `H_split`."""

    should_execute: bool
    probability: float
    mode: Literal["chat_prose", "tool_or_repo", "latent_compute"]
    mode_probs: dict[str, float]
    latency_ms: float


class SinglePassLatentGate:
    """Single-pass zero-text decision head (`noul` execute gate + 3-way mode classifier)."""

    def __init__(
        self,
        *,
        d_model: int,
        hidden_dim: int = 256,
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
    ) -> None:
        self.d_model = int(d_model)
        self.hidden_dim = int(hidden_dim)
        self.threshold = float(threshold)
        self.layer_split = int(layer_split)
        self.source_model = str(source_model)
        self.pool_q = np.ascontiguousarray(pool_q, dtype=np.float32)
        self.norm_w = np.ascontiguousarray(norm_w, dtype=np.float32)
        self.w1 = np.ascontiguousarray(w1, dtype=np.float32)
        self.b1 = np.ascontiguousarray(b1, dtype=np.float32)
        self.w_bin = np.ascontiguousarray(w_bin, dtype=np.float32)
        self.b_bin = np.ascontiguousarray(b_bin, dtype=np.float32)
        self.w_mode = np.ascontiguousarray(w_mode, dtype=np.float32)
        self.b_mode = np.ascontiguousarray(b_mode, dtype=np.float32)
        if self.pool_q.shape != (self.d_model,):
            raise ValueError(f"pool_q shape mismatch: {self.pool_q.shape}")
        if self.norm_w.shape != (2 * self.d_model,):
            raise ValueError(f"norm_w shape mismatch: {self.norm_w.shape}")
        if self.w1.shape != (self.hidden_dim, 2 * self.d_model):
            raise ValueError(f"w1 shape mismatch: {self.w1.shape}")
        if self.w_bin.shape != (1, self.hidden_dim):
            raise ValueError(f"w_bin shape mismatch: {self.w_bin.shape}")
        if self.w_mode.shape != (3, self.hidden_dim):
            raise ValueError(f"w_mode shape mismatch: {self.w_mode.shape}")

    @classmethod
    def random_init(
        cls,
        d_model: int,
        hidden_dim: int = 256,
        *,
        seed: int = 28042,
        threshold: float = 0.5,
        layer_split: int = 32,
        source_model: str = "",
    ) -> SinglePassLatentGate:
        rng = np.random.default_rng(seed)
        s1 = 1.0 / math.sqrt(float(2 * d_model))
        s2 = 1.0 / math.sqrt(float(hidden_dim))
        return cls(
            d_model=d_model,
            hidden_dim=hidden_dim,
            pool_q=rng.normal(0.0, 0.02, size=(d_model,)).astype(np.float32),
            norm_w=np.ones((2 * d_model,), dtype=np.float32),
            w1=rng.normal(0.0, s1, size=(hidden_dim, 2 * d_model)).astype(np.float32),
            b1=np.zeros((hidden_dim,), dtype=np.float32),
            w_bin=rng.normal(0.0, s2, size=(1, hidden_dim)).astype(np.float32),
            b_bin=np.zeros((1,), dtype=np.float32),
            w_mode=rng.normal(0.0, s2, size=(3, hidden_dim)).astype(np.float32),
            b_mode=np.zeros((3,), dtype=np.float32),
            threshold=threshold,
            layer_split=layer_split,
            source_model=source_model,
        )

    def extract_features(self, h_split: Any) -> np.ndarray:
        """Attention-pool `H_split[T, d_model]`, concat last token, and RMSNorm -> `[2*d_model]`."""
        hs = _validate_h_split(h_split, self.d_model)
        # Scale scores cleanly against large transformer outlier norms.
        scores = (hs @ self.pool_q) / math.sqrt(float(self.d_model))
        weights = _softmax(scores)
        pooled = weights @ hs
        feat = np.concatenate([pooled, hs[-1]], axis=0)
        rms = float(np.sqrt(np.mean(feat * feat) + 1e-6))
        return np.asarray((feat / rms) * self.norm_w, dtype=np.float32)

    def predict(self, h_split: Any, *, threshold: float | None = None) -> GateVerdict:
        """Execute a single zero-text routing decision pass over `H_split`."""
        t0 = time.perf_counter()
        feat = self.extract_features(h_split)
        hidden = _gelu_tanh(self.w1 @ feat + self.b1)
        logit_bin = float((self.w_bin @ hidden + self.b_bin)[0])
        prob_exec = _sigmoid(logit_bin)
        mode_probs_arr = _softmax(self.w_mode @ hidden + self.b_mode)
        best_idx = int(np.argmax(mode_probs_arr))
        mode_label = GATE_MODES[best_idx]
        thresh = self.threshold if threshold is None else float(threshold)
        mode_probs: dict[str, float] = {
            str(GATE_MODES[i]): round(float(mode_probs_arr[i]), 6) for i in range(3)
        }
        return GateVerdict(
            should_execute=(prob_exec >= thresh),
            probability=prob_exec,
            mode=mode_label,
            mode_probs=mode_probs,
            latency_ms=(time.perf_counter() - t0) * 1000.0,
        )

    def save(self, path: str | Path, *, dtype: str = "float32") -> None:
        np_dt = np.float16 if dtype == "float16" else np.float32
        tensors = {
            "pool_q": self.pool_q.astype(np_dt),
            "norm_w": self.norm_w.astype(np_dt),
            "w1": self.w1.astype(np_dt),
            "b1": self.b1.astype(np_dt),
            "w_bin": self.w_bin.astype(np_dt),
            "b_bin": self.b_bin.astype(np_dt),
            "w_mode": self.w_mode.astype(np_dt),
            "b_mode": self.b_mode.astype(np_dt),
        }
        meta = {
            "arch": "vc_single_pass_gate_v1",
            "d_model": str(self.d_model),
            "hidden_dim": str(self.hidden_dim),
            "threshold": f"{self.threshold:.6f}",
            "layer_split": str(self.layer_split),
            "source_model": self.source_model,
        }
        _save_safetensors_np(path, tensors, meta)

    @classmethod
    def load(cls, path: str | Path) -> SinglePassLatentGate:
        tensors, meta = _load_safetensors_np(path)
        if meta.get("arch") != "vc_single_pass_gate_v1":
            raise ValueError(
                f"unexpected gate arch {meta.get('arch')!r} (expected 'vc_single_pass_gate_v1')"
            )
        return cls(
            d_model=int(meta["d_model"]),
            hidden_dim=int(meta["hidden_dim"]),
            pool_q=tensors["pool_q"],
            norm_w=tensors["norm_w"],
            w1=tensors["w1"],
            b1=tensors["b1"],
            w_bin=tensors["w_bin"],
            b_bin=tensors["b_bin"],
            w_mode=tensors["w_mode"],
            b_mode=tensors["b_mode"],
            threshold=float(meta.get("threshold", "0.5")),
            layer_split=int(meta.get("layer_split", "32")),
            source_model=str(meta.get("source_model", "")),
        )


@dataclass(frozen=True, slots=True)
class RerankResult:
    """Output of test-free `choice`/`score` candidate reranking."""

    best_index: int
    scores: tuple[float, ...]
    choice_probs: tuple[float, ...]
    latency_ms: float


class CandidateRerankerHead:
    """Nemotron-style test-free `choice`/`score` reranker for `FLEx-Bo8` candidate groups."""

    def __init__(self, weights: Sequence[float] | None = None, *, bias: float = -0.3) -> None:
        default_w = (
            1.45,  # mean_logp (higher is better, typically negative)
            0.55,  # min_logp
            -0.35,  # len_norm (mild parsimony preference)
            1.65,  # terminated
            2.40,  # wasm_valid
            0.15,  # has_loop (tiny preference when prompt needs iteration)
            -0.40,  # fuel_norm (lower fuel preferred)
            -3.20,  # trapped
        )
        arr = np.asarray(default_w if weights is None else weights, dtype=np.float32)
        if arr.shape != (8,):
            raise ValueError(f"weights must have length 8, got {arr.shape}")
        self.weights = arr
        self.bias = float(bias)

    @staticmethod
    def extract_candidate_features(cand: Mapping[str, Any]) -> np.ndarray:
        tok_len = float(cand.get("token_count", len(cand.get("token_ids") or [])))
        fuel_used = float(cand.get("fuel_used", 0.0))
        return np.array(
            [
                max(-6.0, min(0.0, float(cand.get("mean_logp", -1.5)))),
                max(-10.0, min(0.0, float(cand.get("min_logp", -3.0)))),
                min(2.0, tok_len / 64.0),
                1.0 if cand.get("terminated", False) else 0.0,
                1.0 if cand.get("wasm_valid", False) else 0.0,
                1.0 if cand.get("has_loop", False) else 0.0,
                math.log1p(max(0.0, fuel_used)) / 10.0,
                1.0 if cand.get("trapped", False) else 0.0,
            ],
            dtype=np.float32,
        )

    def rerank(self, candidates: Sequence[Mapping[str, Any]]) -> RerankResult:
        if not candidates:
            raise ValueError("candidates must be non-empty")
        t0 = time.perf_counter()
        raw_logits = np.array(
            [
                float(self.weights @ self.extract_candidate_features(c)) + self.bias
                for c in candidates
            ],
            dtype=np.float32,
        )
        scores = tuple(_sigmoid(float(x)) for x in raw_logits)
        probs = _softmax(raw_logits)
        best_idx = int(np.argmax(probs))
        return RerankResult(
            best_index=best_idx,
            scores=scores,
            choice_probs=tuple(float(p) for p in probs),
            latency_ms=(time.perf_counter() - t0) * 1000.0,
        )


@dataclass(frozen=True, slots=True)
class ExecutionResultSpec:
    """Structured outcome returned by sandboxed Wasmtime execution for residual injection."""

    value_kind: Literal["i32", "i64", "f32", "f64", "bytes", "trap"]
    scalar_value: float = 0.0
    int_value: int = 0
    byte_len: int = 0
    checksum_u32: int = 0
    verified_ok: bool = True
    fuel_used: int = 0
    elapsed_ms: float = 0.0


def encode_execution_result(spec: ExecutionResultSpec) -> np.ndarray:
    """Deterministically encode an `ExecutionResultSpec` into a 64-dim float32 vector."""
    feat = np.zeros((RESULT_FEATURE_DIM,), dtype=np.float32)
    kind_idx = _VALUE_KINDS.index(spec.value_kind)
    feat[kind_idx] = 1.0
    feat[6] = 1.0 if spec.verified_ok else 0.0
    feat[7] = 1.0 if spec.value_kind == "trap" else 0.0

    val = float(spec.scalar_value)
    if not math.isfinite(val):
        val = 0.0
    feat[8] = -1.0 if val < 0.0 else (1.0 if val > 0.0 else 0.0)
    feat[9] = float(math.log1p(abs(val))) / 16.0
    feat[10] = float(math.tanh(val / 100.0))

    # 32 signed bit-planes of int_value (low 32 bits) for exact integer discrimination.
    bits_u32 = int(spec.int_value) & 0xFFFFFFFF
    for b in range(32):
        feat[11 + b] = 1.0 if ((bits_u32 >> b) & 1) else -1.0

    feat[43] = float(math.log1p(max(0, int(spec.byte_len)))) / 12.0
    cs = int(spec.checksum_u32) & 0xFFFFFFFF
    feat[44] = float((cs >> 0) & 0xFF) / 255.0
    feat[45] = float((cs >> 8) & 0xFF) / 255.0
    feat[46] = float((cs >> 16) & 0xFF) / 255.0
    feat[47] = float((cs >> 24) & 0xFF) / 255.0
    feat[48] = float(math.log1p(max(0, int(spec.fuel_used)))) / 14.0
    feat[49] = float(math.log1p(max(0.0, float(spec.elapsed_ms)))) / 6.0

    # High-order integer magnitude / signedness & scaled fractional channels.
    high_int = int(spec.int_value) >> 32
    feat[50] = float(math.tanh(float(high_int) / 1024.0))
    frac = val - math.floor(val)
    feat[51] = float(frac)
    feat[52] = float(math.sin(val * 0.01))
    feat[53] = float(math.cos(val * 0.01))
    return feat


class ResultResidualProjector:
    """Projects 64-dim Wasmtime result encodings into `[n_inject_tokens, d_model]` soft tokens."""

    def __init__(
        self,
        *,
        d_model: int,
        n_inject_tokens: int = 2,
        hidden_dim: int = 256,
        inject_scale: float = 0.15,
        w1: np.ndarray,
        b1: np.ndarray,
        w2: np.ndarray,
        b2: np.ndarray,
        source_model: str = "",
    ) -> None:
        self.d_model = int(d_model)
        self.n_inject_tokens = int(n_inject_tokens)
        self.hidden_dim = int(hidden_dim)
        self.inject_scale = float(inject_scale)
        self.source_model = str(source_model)
        self.w1 = np.ascontiguousarray(w1, dtype=np.float32)
        self.b1 = np.ascontiguousarray(b1, dtype=np.float32)
        self.w2 = np.ascontiguousarray(w2, dtype=np.float32)
        self.b2 = np.ascontiguousarray(b2, dtype=np.float32)
        if self.w1.shape != (self.hidden_dim, RESULT_FEATURE_DIM):
            raise ValueError(f"w1 shape mismatch: {self.w1.shape}")
        if self.w2.shape != (self.n_inject_tokens * self.d_model, self.hidden_dim):
            raise ValueError(f"w2 shape mismatch: {self.w2.shape}")

    @classmethod
    def random_init(
        cls,
        d_model: int,
        *,
        n_inject_tokens: int = 2,
        hidden_dim: int = 256,
        inject_scale: float = 0.15,
        seed: int = 28142,
        source_model: str = "",
    ) -> ResultResidualProjector:
        rng = np.random.default_rng(seed)
        s1 = 1.0 / math.sqrt(float(RESULT_FEATURE_DIM))
        s2 = 1.0 / math.sqrt(float(hidden_dim))
        return cls(
            d_model=d_model,
            n_inject_tokens=n_inject_tokens,
            hidden_dim=hidden_dim,
            inject_scale=inject_scale,
            w1=rng.normal(0.0, s1, size=(hidden_dim, RESULT_FEATURE_DIM)).astype(np.float32),
            b1=np.zeros((hidden_dim,), dtype=np.float32),
            w2=rng.normal(0.0, s2, size=(n_inject_tokens * d_model, hidden_dim)).astype(np.float32),
            b2=np.zeros((n_inject_tokens * d_model,), dtype=np.float32),
            source_model=source_model,
        )

    def project(self, spec: ExecutionResultSpec, h_split: Any) -> np.ndarray:
        """Project `spec` into RMS-bounded `[n_inject_tokens, d_model]` residual embeddings."""
        hs = _validate_h_split(h_split, self.d_model)
        target_rms = self.inject_scale * float(np.sqrt(np.mean(hs * hs) + 1e-6))
        feat = encode_execution_result(spec)
        h = _gelu_tanh(self.w1 @ feat + self.b1)
        out = (self.w2 @ h + self.b2).reshape(self.n_inject_tokens, self.d_model)
        out_rms = float(np.sqrt(np.mean(out * out) + 1e-12))
        return np.asarray((out / out_rms) * target_rms, dtype=np.float32)

    def save(self, path: str | Path, *, dtype: str = "float16") -> None:
        np_dt = np.float16 if dtype == "float16" else np.float32
        tensors = {
            "w1": self.w1.astype(np_dt),
            "b1": self.b1.astype(np_dt),
            "w2": self.w2.astype(np_dt),
            "b2": self.b2.astype(np_dt),
        }
        meta = {
            "arch": "vc_result_projector_v1",
            "d_model": str(self.d_model),
            "n_inject_tokens": str(self.n_inject_tokens),
            "hidden_dim": str(self.hidden_dim),
            "inject_scale": f"{self.inject_scale:.6f}",
            "source_model": self.source_model,
        }
        _save_safetensors_np(path, tensors, meta)

    @classmethod
    def load(cls, path: str | Path) -> ResultResidualProjector:
        tensors, meta = _load_safetensors_np(path)
        if meta.get("arch") != "vc_result_projector_v1":
            raise ValueError(
                f"unexpected projector arch {meta.get('arch')!r} "
                "(expected 'vc_result_projector_v1')"
            )
        return cls(
            d_model=int(meta["d_model"]),
            n_inject_tokens=int(meta.get("n_inject_tokens", "2")),
            hidden_dim=int(meta.get("hidden_dim", "256")),
            inject_scale=float(meta.get("inject_scale", "0.15")),
            w1=tensors["w1"],
            b1=tensors["b1"],
            w2=tensors["w2"],
            b2=tensors["b2"],
            source_model=str(meta.get("source_model", "")),
        )


def encode_result_symbol_ids(
    spec: ExecutionResultSpec,
    *,
    max_slots: int = 16,
) -> list[int]:
    """Deterministically encode an `ExecutionResultSpec` into structured runtime symbol IDs."""
    if max_slots < 3:
        raise ValueError(f"max_slots must be >= 3, got {max_slots!r}")
    start_id = _RESULT_SYM_TO_ID["<START>"]
    end_id = _RESULT_SYM_TO_ID["<END>"]
    trap_id = _RESULT_SYM_TO_ID["<TRAP>"]
    if spec.value_kind == "trap":
        return [start_id, trap_id, end_id]
    if spec.value_kind in ("i32", "i64"):
        raw = str(int(spec.int_value))
    elif spec.value_kind == "bytes":
        raw = str(max(0, int(spec.byte_len)))
    else:
        val = float(spec.scalar_value)
        raw = f"{val:.6g}" if math.isfinite(val) else "0"
    body: list[int] = [_RESULT_SYM_TO_ID[ch] for ch in raw if ch in _RESULT_SYM_TO_ID]
    max_body = max_slots - 2
    if len(body) > max_body:
        body = body[:max_body]
    return [start_id, *body, end_id]


class AlignedResultProjector:
    """`v29` factored global+value-slot projector aligned to frozen upper transformer layers.

    Produces `[n_global + M, d_model]` soft tokens (`arch="vc_aligned_result_projector_v2"`):
      - `n_global` summary tokens encoded from `encode_execution_result(spec)` (64-dim).
      - `M` positional symbol-slot tokens encoded from `encode_result_symbol_ids(spec)`.
      - Learnable per-channel alignment vector `out_scale [d_model]`.
    """

    def __init__(
        self,
        *,
        d_model: int,
        n_global: int = 2,
        max_slots: int = 16,
        hidden_dim: int = 256,
        g_w1: np.ndarray,
        g_b1: np.ndarray,
        g_w2: np.ndarray,
        g_b2: np.ndarray,
        sym_emb: np.ndarray,
        pos_emb: np.ndarray,
        v_w1: np.ndarray,
        v_b1: np.ndarray,
        v_w2: np.ndarray,
        v_b2: np.ndarray,
        out_scale: np.ndarray,
        source_model: str = "",
    ) -> None:
        self.d_model = int(d_model)
        self.n_global = int(n_global)
        self.max_slots = int(max_slots)
        self.hidden_dim = int(hidden_dim)
        self.source_model = str(source_model)
        self.g_w1 = np.ascontiguousarray(g_w1, dtype=np.float32)
        self.g_b1 = np.ascontiguousarray(g_b1, dtype=np.float32)
        self.g_w2 = np.ascontiguousarray(g_w2, dtype=np.float32)
        self.g_b2 = np.ascontiguousarray(g_b2, dtype=np.float32)
        self.sym_emb = np.ascontiguousarray(sym_emb, dtype=np.float32)
        self.pos_emb = np.ascontiguousarray(pos_emb, dtype=np.float32)
        self.v_w1 = np.ascontiguousarray(v_w1, dtype=np.float32)
        self.v_b1 = np.ascontiguousarray(v_b1, dtype=np.float32)
        self.v_w2 = np.ascontiguousarray(v_w2, dtype=np.float32)
        self.v_b2 = np.ascontiguousarray(v_b2, dtype=np.float32)
        self.out_scale = np.ascontiguousarray(out_scale, dtype=np.float32)
        if self.g_w1.shape != (self.hidden_dim, RESULT_FEATURE_DIM):
            raise ValueError(f"g_w1 shape mismatch: {self.g_w1.shape}")
        if self.g_w2.shape != (self.n_global * self.d_model, self.hidden_dim):
            raise ValueError(f"g_w2 shape mismatch: {self.g_w2.shape}")
        if self.sym_emb.shape != (len(RESULT_SYMBOLS), self.hidden_dim):
            raise ValueError(f"sym_emb shape mismatch: {self.sym_emb.shape}")
        if self.pos_emb.shape != (self.max_slots, self.hidden_dim):
            raise ValueError(f"pos_emb shape mismatch: {self.pos_emb.shape}")
        if self.v_w1.shape != (self.hidden_dim, self.hidden_dim):
            raise ValueError(f"v_w1 shape mismatch: {self.v_w1.shape}")
        if self.v_w2.shape != (self.d_model, self.hidden_dim):
            raise ValueError(f"v_w2 shape mismatch: {self.v_w2.shape}")
        if self.out_scale.shape != (self.d_model,):
            raise ValueError(f"out_scale shape mismatch: {self.out_scale.shape}")

    @property
    def param_count(self) -> int:
        return int(
            self.g_w1.size
            + self.g_b1.size
            + self.g_w2.size
            + self.g_b2.size
            + self.sym_emb.size
            + self.pos_emb.size
            + self.v_w1.size
            + self.v_b1.size
            + self.v_w2.size
            + self.v_b2.size
            + self.out_scale.size
        )

    @classmethod
    def random_init(
        cls,
        d_model: int,
        *,
        n_global: int = 2,
        max_slots: int = 16,
        hidden_dim: int = 256,
        init_scale: float = 1.0,
        seed: int = 29042,
        source_model: str = "",
    ) -> AlignedResultProjector:
        rng = np.random.default_rng(seed)
        sg1 = 1.0 / math.sqrt(float(RESULT_FEATURE_DIM))
        sh = 1.0 / math.sqrt(float(hidden_dim))
        return cls(
            d_model=d_model,
            n_global=n_global,
            max_slots=max_slots,
            hidden_dim=hidden_dim,
            g_w1=rng.normal(0.0, sg1, size=(hidden_dim, RESULT_FEATURE_DIM)).astype(np.float32),
            g_b1=np.zeros((hidden_dim,), dtype=np.float32),
            g_w2=rng.normal(0.0, sh, size=(n_global * d_model, hidden_dim)).astype(np.float32),
            g_b2=np.zeros((n_global * d_model,), dtype=np.float32),
            sym_emb=rng.normal(0.0, 0.05, size=(len(RESULT_SYMBOLS), hidden_dim)).astype(
                np.float32
            ),
            pos_emb=rng.normal(0.0, 0.02, size=(max_slots, hidden_dim)).astype(np.float32),
            v_w1=rng.normal(0.0, sh, size=(hidden_dim, hidden_dim)).astype(np.float32),
            v_b1=np.zeros((hidden_dim,), dtype=np.float32),
            v_w2=rng.normal(0.0, sh, size=(d_model, hidden_dim)).astype(np.float32),
            v_b2=np.zeros((d_model,), dtype=np.float32),
            out_scale=np.full((d_model,), float(init_scale), dtype=np.float32),
            source_model=source_model,
        )

    def project(self, spec: ExecutionResultSpec, h_split: Any) -> np.ndarray:
        """Project `spec` into `[n_global + M, d_model]` aligned residual embeddings."""
        _validate_h_split(h_split, self.d_model)
        g_feat = encode_execution_result(spec)
        gh = _gelu_tanh(self.g_w1 @ g_feat + self.g_b1)
        g_toks = (self.g_w2 @ gh + self.g_b2).reshape(self.n_global, self.d_model)

        sym_ids = encode_result_symbol_ids(spec, max_slots=self.max_slots)
        slot_in = self.sym_emb[sym_ids] + self.pos_emb[: len(sym_ids)]
        vh = _gelu_tanh(slot_in @ self.v_w1.T + self.v_b1[None, :])
        v_toks = vh @ self.v_w2.T + self.v_b2[None, :]

        out = np.concatenate([g_toks, v_toks], axis=0) * self.out_scale[None, :]
        return np.asarray(out, dtype=np.float32)

    def save(self, path: str | Path, *, dtype: str = "float16") -> None:
        np_dt = np.float16 if dtype == "float16" else np.float32
        tensors: dict[str, np.ndarray] = {
            "g_w1": np.asarray(self.g_w1, dtype=np_dt),
            "g_b1": np.asarray(self.g_b1, dtype=np_dt),
            "g_w2": np.asarray(self.g_w2, dtype=np_dt),
            "g_b2": np.asarray(self.g_b2, dtype=np_dt),
            "sym_emb": np.asarray(self.sym_emb, dtype=np_dt),
            "pos_emb": np.asarray(self.pos_emb, dtype=np_dt),
            "v_w1": np.asarray(self.v_w1, dtype=np_dt),
            "v_b1": np.asarray(self.v_b1, dtype=np_dt),
            "v_w2": np.asarray(self.v_w2, dtype=np_dt),
            "v_b2": np.asarray(self.v_b2, dtype=np_dt),
            "out_scale": np.asarray(self.out_scale, dtype=np.float32),
        }
        meta = {
            "arch": "vc_aligned_result_projector_v2",
            "d_model": str(self.d_model),
            "n_global": str(self.n_global),
            "max_slots": str(self.max_slots),
            "hidden_dim": str(self.hidden_dim),
            "vocab_size": str(len(RESULT_SYMBOLS)),
            "source_model": self.source_model,
        }
        _save_safetensors_np(path, tensors, meta)

    @classmethod
    def load(cls, path: str | Path) -> AlignedResultProjector:
        tensors, meta = _load_safetensors_np(path)
        if meta.get("arch") != "vc_aligned_result_projector_v2":
            raise ValueError(
                f"unexpected projector arch {meta.get('arch')!r} "
                "(expected 'vc_aligned_result_projector_v2')"
            )
        return cls(
            d_model=int(meta["d_model"]),
            n_global=int(meta.get("n_global", "2")),
            max_slots=int(meta.get("max_slots", "16")),
            hidden_dim=int(meta.get("hidden_dim", "256")),
            g_w1=tensors["g_w1"],
            g_b1=tensors["g_b1"],
            g_w2=tensors["g_w2"],
            g_b2=tensors["g_b2"],
            sym_emb=tensors["sym_emb"],
            pos_emb=tensors["pos_emb"],
            v_w1=tensors["v_w1"],
            v_b1=tensors["v_b1"],
            v_w2=tensors["v_w2"],
            v_b2=tensors["v_b2"],
            out_scale=tensors["out_scale"],
            source_model=str(meta.get("source_model", "")),
        )


class BackboneVocabResultProjector:
    """`v33` identity-initialized low-rank residual adapter over the full backbone vocabulary.

    Unlike `AlignedResultProjector` (fixed 16-symbol numeric alphabet), this adapter operates
    directly on frozen layer-`S` prototype representations of *any* tokenized Wasmtime payload
    (integers, floats, booleans, hex strings, arrays, JSON, or trap diagnostics), preserving
    exact geometry across all tokens in the backbone's vocabulary (`arch="vc_vocab_result_projector_v1"`).
    """

    def __init__(
        self,
        *,
        d_model: int,
        rank: int = 128,
        w_down: np.ndarray,
        b_down: np.ndarray,
        w_up: np.ndarray,
        b_up: np.ndarray,
        out_scale: np.ndarray,
        source_model: str = "",
    ) -> None:
        self.d_model = int(d_model)
        self.rank = int(rank)
        self.source_model = str(source_model)
        self.w_down = np.ascontiguousarray(w_down, dtype=np.float32)
        self.b_down = np.ascontiguousarray(b_down, dtype=np.float32)
        self.w_up = np.ascontiguousarray(w_up, dtype=np.float32)
        self.b_up = np.ascontiguousarray(b_up, dtype=np.float32)
        self.out_scale = np.ascontiguousarray(out_scale, dtype=np.float32)
        if self.w_down.shape != (self.rank, self.d_model):
            raise ValueError(f"w_down shape mismatch: {self.w_down.shape}")
        if self.b_down.shape != (self.rank,):
            raise ValueError(f"b_down shape mismatch: {self.b_down.shape}")
        if self.w_up.shape != (self.d_model, self.rank):
            raise ValueError(f"w_up shape mismatch: {self.w_up.shape}")
        if self.b_up.shape != (self.d_model,):
            raise ValueError(f"b_up shape mismatch: {self.b_up.shape}")
        if self.out_scale.shape != (self.d_model,):
            raise ValueError(f"out_scale shape mismatch: {self.out_scale.shape}")

    @classmethod
    def identity_init(
        cls,
        d_model: int,
        *,
        rank: int = 128,
        seed: int = 33142,
        source_model: str = "",
    ) -> BackboneVocabResultProjector:
        """Create an exact identity-at-init adapter (`w_up=0`, `b_up=0`, `out_scale=1`)."""
        rng = np.random.default_rng(seed)
        s_down = 1.0 / math.sqrt(float(d_model))
        return cls(
            d_model=d_model,
            rank=rank,
            w_down=rng.normal(0.0, s_down, size=(rank, d_model)).astype(np.float32),
            b_down=np.zeros((rank,), dtype=np.float32),
            w_up=np.zeros((d_model, rank), dtype=np.float32),
            b_up=np.zeros((d_model,), dtype=np.float32),
            out_scale=np.ones((d_model,), dtype=np.float32),
            source_model=source_model,
        )

    def param_count(self) -> int:
        return int(
            self.w_down.size
            + self.b_down.size
            + self.w_up.size
            + self.b_up.size
            + self.out_scale.size
        )

    def project_prototypes(self, h_proto: Any) -> np.ndarray:
        """Adapt `[K, d_model]` layer-`S` payload prototypes through the residual adapter."""
        arr = _validate_h_split(h_proto, self.d_model)
        hidden = _gelu_tanh(arr @ self.w_down.T + self.b_down[None, :])
        delta = hidden @ self.w_up.T + self.b_up[None, :]
        return np.asarray((arr + delta) * self.out_scale[None, :], dtype=np.float32)

    def save(self, path: str | Path, *, dtype: str = "float32") -> None:
        np_dt = np.float16 if dtype == "float16" else np.float32
        tensors = {
            "w_down": self.w_down.astype(np_dt),
            "b_down": self.b_down.astype(np_dt),
            "w_up": self.w_up.astype(np_dt),
            "b_up": self.b_up.astype(np_dt),
            "out_scale": self.out_scale.astype(np_dt),
        }
        meta = {
            "arch": "vc_vocab_result_projector_v1",
            "d_model": str(self.d_model),
            "rank": str(self.rank),
            "param_count": str(self.param_count()),
            "source_model": self.source_model,
        }
        _save_safetensors_np(path, tensors, meta)

    @classmethod
    def load(cls, path: str | Path) -> BackboneVocabResultProjector:
        tensors, meta = _load_safetensors_np(path)
        if meta.get("arch") != "vc_vocab_result_projector_v1":
            raise ValueError(
                f"unexpected projector arch {meta.get('arch')!r} "
                "(expected 'vc_vocab_result_projector_v1')"
            )
        return cls(
            d_model=int(meta["d_model"]),
            rank=int(meta.get("rank", "128")),
            w_down=tensors["w_down"],
            b_down=tensors["b_down"],
            w_up=tensors["w_up"],
            b_up=tensors["b_up"],
            out_scale=tensors["out_scale"],
            source_model=str(meta.get("source_model", "")),
        )


@dataclass(frozen=True, slots=True)
class InterleavedRunResult:
    """Telemetry and output from a single mid-forward-pass interleaved execution."""

    triggered: bool
    gate_verdict: GateVerdict
    exec_spec: ExecutionResultSpec | None
    resume_output: dict[str, Any]
    prefill_ms: float
    gate_ms: float
    wasm_exec_ms: float
    project_ms: float
    upper_resume_ms: float
    total_ms: float
    code_tokens_emitted: int = 0


class InterleavedLatentExecutor:
    """Mid-forward-pass `prefill -> single-pass gate -> Wasmtime -> residual inject -> resume`."""

    def __init__(
        self,
        *,
        prefill_fn: Callable[[str], Any],
        gate: SinglePassLatentGate,
        execute_fn: Callable[[str, Any], ExecutionResultSpec],
        projector: ResultResidualProjector | AlignedResultProjector,
        resume_fn: Callable[[Any, Any | None], dict[str, Any]],
    ) -> None:
        self._prefill_fn = prefill_fn
        self.gate = gate
        self._execute_fn = execute_fn
        self.projector = projector
        self._resume_fn = resume_fn

    def run(
        self,
        prompt: str,
        *,
        h_split: Any | None = None,
        threshold: float | None = None,
    ) -> InterleavedRunResult:
        t_start = time.perf_counter()
        t_pre = time.perf_counter()
        hs = self._prefill_fn(prompt) if h_split is None else h_split
        prefill_ms = (time.perf_counter() - t_pre) * 1000.0 if h_split is None else 0.0

        verdict = self.gate.predict(hs, threshold=threshold)
        gate_ms = verdict.latency_ms

        exec_spec: ExecutionResultSpec | None = None
        injected: np.ndarray | None = None
        wasm_exec_ms = 0.0
        project_ms = 0.0
        if verdict.should_execute:
            t_ex = time.perf_counter()
            exec_spec = self._execute_fn(prompt, hs)
            wasm_exec_ms = (time.perf_counter() - t_ex) * 1000.0
            t_pr = time.perf_counter()
            injected = self.projector.project(exec_spec, hs)
            project_ms = (time.perf_counter() - t_pr) * 1000.0

        t_up = time.perf_counter()
        resume_out = self._resume_fn(hs, injected)
        upper_resume_ms = (time.perf_counter() - t_up) * 1000.0
        total_ms = (time.perf_counter() - t_start) * 1000.0
        return InterleavedRunResult(
            triggered=verdict.should_execute,
            gate_verdict=verdict,
            exec_spec=exec_spec,
            resume_output=resume_out,
            prefill_ms=prefill_ms,
            gate_ms=gate_ms,
            wasm_exec_ms=wasm_exec_ms,
            project_ms=project_ms,
            upper_resume_ms=upper_resume_ms,
            total_ms=total_ms,
            code_tokens_emitted=0,
        )
