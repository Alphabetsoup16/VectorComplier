"""Native inference-engine hidden-state taps (`v25`, Era 3).

Provides zero-text prefill taps for:
- Apple Silicon MLX (`MlxPrefillTap` with automatic LRU prefix KV-cache reuse)
- vLLM (`VllmHiddenStateTap` handling fused `(hidden_states, residual)` layer outputs)
- SGLang (`SglangHiddenStateTap` respecting `forward_batch.forward_mode.is_extend()`)

All taps emit compact contiguous `bf16` / `f16` / `f32` bytes ready for `LatentSession.synth`.
"""

from __future__ import annotations

import time
from collections import OrderedDict
from dataclasses import dataclass
from typing import Any

from .latent import LatentSession, _pack_hidden_states_bytes


@dataclass(frozen=True)
class EngineTapConfig:
    """Configuration for a mid-layer prefill hidden-state tap."""

    engine: str
    layer_split: int
    dtype: str = "bf16"
    max_tokens: int = 96
    tap_prefill_only: bool = True


@dataclass(frozen=True)
class TapCapture:
    """Captured `[T, d_model]` hidden-state slice from an inference engine prefill pass."""

    hidden_bytes: bytes
    shape: tuple[int, int]
    dtype: str
    engine: str
    layer_split: int
    cached_prefix_tokens: int
    tap_ms: float


def _longest_common_prefix(a: list[int], b: list[int]) -> int:
    limit = min(len(a), len(b))
    i = 0
    while i < limit and a[i] == b[i]:
        i += 1
    return i


class MlxPrefillTap:
    """Automatic LRU prefix KV-caching wrapper around `MlxQwenResidualBackend`."""

    def __init__(
        self,
        backend: Any,
        *,
        layer_split: int | None = None,
        dtype: str = "f16",
        max_tokens: int = 96,
        max_entries: int = 8,
    ) -> None:
        self.backend = backend
        eff_split = (
            layer_split if layer_split is not None else int(getattr(backend, "_layer_end", 0) or 0)
        )
        self.config = EngineTapConfig(
            engine="mlx",
            layer_split=eff_split,
            dtype=dtype,
            max_tokens=max_tokens,
            tap_prefill_only=True,
        )
        self._max_entries = max(1, int(max_entries))
        self._cache: OrderedDict[tuple[int, ...], tuple[list[tuple[Any, Any]], Any]] = OrderedDict()
        self.total_requests = 0
        self.prefix_hits = 0
        self.cached_tokens_reused = 0

    def _find_best_prefix(
        self, token_ids: list[int]
    ) -> tuple[list[int] | None, list[tuple[Any, Any]] | None, Any | None, int]:
        best_key: tuple[int, ...] | None = None
        best_len = 0
        for key in self._cache:
            common = _longest_common_prefix(token_ids, list(key))
            if common > best_len:
                best_len = common
                best_key = key
        if best_key is None or best_len == 0:
            return None, None, None, 0
        kv, h_end = self._cache[best_key]
        self._cache.move_to_end(best_key)
        return list(best_key), kv, h_end, best_len

    def _store_entry(self, token_ids: list[int], kv: list[tuple[Any, Any]], h_end: Any) -> None:
        key = tuple(token_ids)
        self._cache[key] = (kv, h_end)
        self._cache.move_to_end(key)
        while len(self._cache) > self._max_entries:
            self._cache.popitem(last=False)

    def clear_cache(self) -> None:
        self._cache.clear()

    def tap_prompt(self, prompt: str) -> TapCapture:
        """Run prefix-cached MLX prefill up to `layer_split` and return a `TapCapture`."""
        t0 = time.perf_counter()
        self.total_requests += 1
        token_ids: list[int] = list(self.backend.tokenize_prompt(prompt))
        prefix_ids, past_kv, prefix_h, _best = self._find_best_prefix(token_ids)
        h_end, new_kv, out_ids, reused = self.backend.extract_mid_with_kv(
            prompt,
            past_kv=past_kv,
            prefix_token_ids=prefix_ids,
            prefix_h_end=prefix_h,
        )
        if reused > 0:
            self.prefix_hits += 1
            self.cached_tokens_reused += int(reused)
        self._store_entry(out_ids, new_kv, h_end)

        sliced = (
            h_end[-self.config.max_tokens :]
            if int(h_end.shape[0]) > self.config.max_tokens
            else h_end
        )
        raw, dims, norm_dt = _pack_hidden_states_bytes(sliced, dtype=self.config.dtype)
        tap_ms = round((time.perf_counter() - t0) * 1000.0, 3)
        eff_layer = int(getattr(self.backend, "_layer_end", self.config.layer_split) or 0)
        return TapCapture(
            hidden_bytes=raw,
            shape=(dims[0], dims[1]),
            dtype=norm_dt,
            engine="mlx",
            layer_split=eff_layer,
            cached_prefix_tokens=int(reused),
            tap_ms=tap_ms,
        )

    def extract_hidden_states(self, prompt: str) -> Any:
        """Implement `ResidualExtractor` while populating/reusing prefix KV-cache entries."""
        self.total_requests += 1
        token_ids: list[int] = list(self.backend.tokenize_prompt(prompt))
        prefix_ids, past_kv, prefix_h, _best = self._find_best_prefix(token_ids)
        h_end, new_kv, out_ids, reused = self.backend.extract_mid_with_kv(
            prompt,
            past_kv=past_kv,
            prefix_token_ids=prefix_ids,
            prefix_h_end=prefix_h,
        )
        if reused > 0:
            self.prefix_hits += 1
            self.cached_tokens_reused += int(reused)
        self._store_entry(out_ids, new_kv, h_end)
        return (
            h_end[-self.config.max_tokens :]
            if int(h_end.shape[0]) > self.config.max_tokens
            else h_end
        )


class PyTorchLayerTapHook:
    """Zero-copy duck-typed forward hook capturing mid-layer prefill hidden states (`vLLM`/`SGLang`)."""

    def __init__(self, config: EngineTapConfig) -> None:
        self.config = config
        self._handle: Any = None
        self._last_capture: TapCapture | None = None
        self.prefill_captures = 0
        self.decode_skips = 0

    def _resolve_layer(self, model: Any) -> Any:
        idx = self.config.layer_split - 1
        if idx < 0:
            raise ValueError(f"layer_split must be >= 1, got {self.config.layer_split}")
        inner = getattr(model, "model", None)
        layers = getattr(inner, "layers", None) if inner is not None else None
        if layers is None:
            layers = getattr(model, "layers", None)
        if layers is None:
            raise AttributeError("model does not expose `.model.layers` or `.layers`")
        return layers[idx]

    def attach(self, model: Any) -> PyTorchLayerTapHook:
        """Register a forward hook on layer `layer_split - 1`."""
        self.detach()
        layer = self._resolve_layer(model)
        self._handle = layer.register_forward_hook(self._on_layer_output)
        return self

    def detach(self) -> None:
        if self._handle is not None:
            self._handle.remove()
            self._handle = None

    def _is_extend_or_prefill(self, inputs: tuple[Any, ...], seq_len: int) -> bool:
        if not self.config.tap_prefill_only:
            return True
        if seq_len <= 1:
            return False
        # Inspect optional SGLang `forward_batch.forward_mode.is_extend()` duck-typed argument.
        for arg in inputs:
            fmode = getattr(arg, "forward_mode", None)
            is_ext = getattr(fmode, "is_extend", None)
            if callable(is_ext):
                return bool(is_ext())
        return True

    def _on_layer_output(self, _module: Any, inputs: tuple[Any, ...], output: Any) -> None:
        t0 = time.perf_counter()
        if isinstance(output, tuple) and len(output) >= 2 and output[1] is not None:
            # vLLM / SGLang fused residual-add convention: `(hidden_states, residual)`.
            tensor = output[0] + output[1]
        elif isinstance(output, tuple):
            tensor = output[0]
        else:
            tensor = output

        shape = getattr(tensor, "shape", ())
        if len(shape) == 3:
            tensor = tensor[0]
        elif len(shape) != 2:
            return

        seq_len = int(tensor.shape[0])
        if not self._is_extend_or_prefill(inputs, seq_len):
            self.decode_skips += 1
            return

        if seq_len > self.config.max_tokens:
            tensor = tensor[-self.config.max_tokens :]
        raw, dims, norm_dt = _pack_hidden_states_bytes(tensor, dtype=self.config.dtype)
        tap_ms = round((time.perf_counter() - t0) * 1000.0, 3)
        self._last_capture = TapCapture(
            hidden_bytes=raw,
            shape=(dims[0], dims[1]),
            dtype=norm_dt,
            engine=self.config.engine,
            layer_split=self.config.layer_split,
            cached_prefix_tokens=0,
            tap_ms=tap_ms,
        )
        self.prefill_captures += 1

    def pop_capture(self) -> TapCapture | None:
        cap = self._last_capture
        self._last_capture = None
        return cap

    def compile_captured(
        self,
        session: LatentSession,
        **synth_kwargs: Any,
    ) -> dict[str, Any]:
        """Forward the most recent `TapCapture` over `latent_bin_v1` with zero JSON floats."""
        cap = self.pop_capture()
        if cap is None:
            raise RuntimeError(f"no prefill hidden states captured on {self.config.engine} tap")
        return session.synth(
            cap.hidden_bytes,
            shape=cap.shape,
            dtype=cap.dtype,
            **synth_kwargs,
        )


class VllmHiddenStateTap(PyTorchLayerTapHook):
    """Drop-in vLLM fused-residual prefill tap (`model.model.layers[layer_split - 1]`)."""

    def __init__(
        self,
        *,
        layer_split: int = 32,
        dtype: str = "bf16",
        max_tokens: int = 96,
        tap_prefill_only: bool = True,
    ) -> None:
        super().__init__(
            EngineTapConfig(
                engine="vllm",
                layer_split=layer_split,
                dtype=dtype,
                max_tokens=max_tokens,
                tap_prefill_only=tap_prefill_only,
            )
        )


class SglangHiddenStateTap(PyTorchLayerTapHook):
    """Drop-in SGLang prefill/extend tap honoring `forward_batch.forward_mode.is_extend()`."""

    def __init__(
        self,
        *,
        layer_split: int = 32,
        dtype: str = "bf16",
        max_tokens: int = 96,
        tap_prefill_only: bool = True,
    ) -> None:
        super().__init__(
            EngineTapConfig(
                engine="sglang",
                layer_split=layer_split,
                dtype=dtype,
                max_tokens=max_tokens,
                tap_prefill_only=tap_prefill_only,
            )
        )


def vllm_worker_patch_snippet(layer_split: int = 32, dtype: str = "bf16") -> str:
    """Return copy-pasteable integration snippet for a vLLM `GPUModelRunner` worker."""
    return (
        "from vectorcompiler import LatentSession, VllmHiddenStateTap\n"
        f"tap = VllmHiddenStateTap(layer_split={layer_split}, dtype={dtype!r}).attach(model_runner.model)\n"
        "session = LatentSession()\n"
        "# After vLLM prefill executes:\n"
        "# out = tap.compile_captured(session, param_types=['i32', 'i32'], result_type='i32')\n"
    )


def sglang_model_runner_snippet(layer_split: int = 32, dtype: str = "bf16") -> str:
    """Return copy-pasteable integration snippet for an SGLang `ModelRunner`."""
    return (
        "from vectorcompiler import LatentSession, SglangHiddenStateTap\n"
        f"tap = SglangHiddenStateTap(layer_split={layer_split}, dtype={dtype!r}).attach(model_runner.model)\n"
        "session = LatentSession()\n"
        "# Inside extend pass (decode passes are skipped automatically via is_extend()):\n"
        "# out = tap.compile_captured(session, param_types=['i32', 'i32'], result_type='i32')\n"
    )
