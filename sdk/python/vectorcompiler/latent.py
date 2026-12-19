"""Persistent binary tensor transport (`manifold latent-server`) & compact f16 helpers."""

from __future__ import annotations

import base64
import json
import os
import struct
import subprocess
import time
from pathlib import Path
from typing import Any

from .client import ManifoldError, find_manifold_binary

try:
    import numpy as _np
except ImportError:  # pragma: no cover - optional dependency
    _np = None  # type: ignore[assignment]


def _pack_hidden_states_buffer(
    hidden_states: Any,
    *,
    dtype: str = "f16",
    shape: tuple[int, int] | None = None,
) -> tuple[bytes | memoryview, list[int], str]:
    """Pack `[T, d_in]` hidden states into little-endian bytes/memoryview without redundant copy."""
    if dtype in ("f32", "float32"):
        norm_dtype = "f32"
    elif dtype in ("bf16", "bfloat16"):
        norm_dtype = "bf16"
    else:
        norm_dtype = "f16"
    if isinstance(hidden_states, (bytes, bytearray, memoryview)):
        if shape is None or len(shape) != 2:
            raise ValueError(
                "`shape=(T, d_in)` is required when passing raw buffer `hidden_states`"
            )
        t_dim, d_dim = int(shape[0]), int(shape[1])
        elem_b = 4 if norm_dtype == "f32" else 2
        mv = memoryview(hidden_states).cast("B")
        if len(mv) != t_dim * d_dim * elem_b:
            raise ValueError(
                f"raw buffer byte length {len(mv)} != {t_dim}*{d_dim}*{elem_b} for dtype={norm_dtype}"
            )
        buf: bytes | memoryview = hidden_states if isinstance(hidden_states, bytes) else mv
        return buf, [t_dim, d_dim], norm_dtype

    # Duck-typed zero-cast PyTorch bfloat16 tensor fast path.
    if norm_dtype == "bf16" and str(getattr(hidden_states, "dtype", "")) == "torch.bfloat16":
        import torch  # type: ignore[import-not-found]

        t_cpu = hidden_states.detach().cpu().contiguous()
        if t_cpu.ndim != 2:
            raise ValueError(
                f"`hidden_states` must be 2D [T, d_in], got shape {tuple(t_cpu.shape)}"
            )
        u16_np = t_cpu.view(torch.uint16).numpy()
        return (
            memoryview(u16_np).cast("B"),
            [int(t_cpu.shape[0]), int(t_cpu.shape[1])],
            "bf16",
        )

    if _np is not None:
        arr = _np.asarray(hidden_states)
        if arr.ndim != 2:
            raise ValueError(f"`hidden_states` must be 2D [T, d_in], got shape {arr.shape}")
        if norm_dtype == "bf16":
            arr_f32 = _np.ascontiguousarray(arr, dtype="<f4")
            u32 = arr_f32.view("<u4")
            bf16 = (
                (u32 + _np.uint32(0x7FFF) + ((u32 >> _np.uint32(16)) & _np.uint32(1)))
                >> _np.uint32(16)
            ).astype("<u2")
            return (
                memoryview(bf16).cast("B"),
                [int(arr.shape[0]), int(arr.shape[1])],
                "bf16",
            )
        np_dt = _np.dtype("<f4" if norm_dtype == "f32" else "<f2")
        contig = (
            arr
            if (arr.dtype == np_dt and arr.flags["C_CONTIGUOUS"])
            else _np.ascontiguousarray(arr, dtype=np_dt)
        )
        return (
            memoryview(contig).cast("B"),
            [int(arr.shape[0]), int(arr.shape[1])],
            norm_dtype,
        )

    rows = list(hidden_states)
    if not rows:
        raise ValueError("`hidden_states` must be non-empty")
    d_dim = len(rows[0])
    flat: list[float] = []
    for idx, row in enumerate(rows):
        rlist = list(row)
        if len(rlist) != d_dim:
            raise ValueError(f"row {idx} length {len(rlist)} != {d_dim}")
        flat.extend(float(x) for x in rlist)
    if norm_dtype == "bf16":
        u16_vals: list[int] = []
        for x in flat:
            u = struct.unpack("<I", struct.pack("<f", x))[0]
            u16_vals.append(((u + 0x7FFF + ((u >> 16) & 1)) >> 16) & 0xFFFF)
        raw = struct.pack(f"<{len(u16_vals)}H", *u16_vals)
        return raw, [len(rows), d_dim], "bf16"
    fmt_code = "f" if norm_dtype == "f32" else "e"
    raw = struct.pack(f"<{len(flat)}{fmt_code}", *flat)
    return raw, [len(rows), d_dim], norm_dtype


def _pack_hidden_states_bytes(
    hidden_states: Any,
    *,
    dtype: str = "f16",
    shape: tuple[int, int] | None = None,
) -> tuple[bytes, list[int], str]:
    """Serialize `[T, d_in]` hidden states into compact little-endian binary bytes."""
    buf, dims, norm_dtype = _pack_hidden_states_buffer(hidden_states, dtype=dtype, shape=shape)
    return (buf if isinstance(buf, bytes) else bytes(buf)), dims, norm_dtype


def encode_f16_b64(
    hidden_states: Any,
    *,
    shape: tuple[int, int] | None = None,
) -> tuple[str, list[int]]:
    """Encode `[T, d_in]` hidden states as `(base64_f16_le, [T, d_in])` for `manifold_synth`."""
    raw, dims, _ = _pack_hidden_states_bytes(hidden_states, dtype="f16", shape=shape)
    return base64.b64encode(raw).decode("ascii"), dims


def _write_all(stream: Any, data: bytes | memoryview) -> None:
    view = memoryview(data).cast("B")
    total = len(view)
    offset = 0
    while offset < total:
        written = stream.write(view[offset:])
        if written is None:
            offset = total
        elif written <= 0:
            raise OSError("short write (0 bytes) to `manifold latent-server` stdin")
        else:
            offset += int(written)


def _read_exact(stream: Any, n: int) -> bytes:
    buf = bytearray()
    while len(buf) < n:
        chunk = stream.read(n - len(buf))
        if not chunk:
            raise EOFError(f"unexpected EOF reading {n} bytes from `manifold latent-server`")
        buf.extend(chunk)
    return bytes(buf)


def _unpack_f32_slice(raw: bytes) -> Any:
    if _np is not None:
        return _np.frombuffer(raw, dtype="<f4").copy()
    count = len(raw) // 4
    return list(struct.unpack(f"<{count}f", raw))


class LatentSession:
    """Zero-JSON-float persistent binary session backed by `manifold latent-server`."""

    def __init__(
        self,
        *,
        binary: str | Path | None = None,
        weights: str | Path | None = None,
        encoder: str | Path | None = None,
        env: dict[str, str] | None = None,
    ) -> None:
        cmd = [*find_manifold_binary(binary), "latent-server"]
        if weights is not None:
            cmd.extend(["--weights", str(weights)])
        if encoder is not None:
            cmd.extend(["--encoder", str(encoder)])
        merged_env = os.environ.copy()
        if env:
            merged_env.update(env)
        self._proc = subprocess.Popen(
            cmd,
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            env=merged_env,
            bufsize=0,
        )
        if self._proc.stdin is None or self._proc.stdout is None:
            raise ManifoldError("failed to attach stdio pipes to `manifold latent-server`")

    def close(self) -> None:
        if self._proc.poll() is None:
            try:
                if self._proc.stdin is not None:
                    self._proc.stdin.write(struct.pack("<I", 0))
                    self._proc.stdin.flush()
                    self._proc.stdin.close()
            except OSError:
                pass
            try:
                self._proc.wait(timeout=2.0)
            except subprocess.TimeoutExpired:
                self._proc.terminate()
                self._proc.wait(timeout=2.0)

    def __enter__(self) -> LatentSession:
        return self

    def __exit__(self, *_exc: object) -> None:
        self.close()

    def _roundtrip(
        self,
        meta: dict[str, Any],
        tensor_bytes: bytes | memoryview = b"",
    ) -> tuple[dict[str, Any], bytes, float]:
        if self._proc.stdin is None or self._proc.stdout is None:
            raise ManifoldError("`manifold latent-server` stdio is closed")
        t0 = time.perf_counter()
        meta_bytes = json.dumps(meta, separators=(",", ":")).encode("utf-8")
        try:
            _write_all(self._proc.stdin, struct.pack("<I", len(meta_bytes)))
            _write_all(self._proc.stdin, meta_bytes)
            if len(tensor_bytes) > 0:
                _write_all(self._proc.stdin, tensor_bytes)
            self._proc.stdin.flush()

            hdr = _read_exact(self._proc.stdout, 8)
            resp_meta_len, resp_tensor_len = struct.unpack("<II", hdr)
            resp_meta = json.loads(_read_exact(self._proc.stdout, resp_meta_len).decode("utf-8"))
            resp_tensor = (
                _read_exact(self._proc.stdout, resp_tensor_len) if resp_tensor_len else b""
            )
        except (OSError, EOFError, ValueError) as exc:
            stderr_tail = ""
            if self._proc.stderr is not None and self._proc.poll() is not None:
                stderr_tail = self._proc.stderr.read().decode("utf-8", errors="replace").strip()
            raise ManifoldError(
                f"latent-server IPC failed: {exc}" + (f" ({stderr_tail})" if stderr_tail else "")
            ) from exc
        client_ms = (time.perf_counter() - t0) * 1000.0
        return resp_meta, resp_tensor, client_ms

    def ping(self) -> dict[str, Any]:
        """Verify connection liveness and protocol version."""
        meta, _, client_ms = self._roundtrip({"op": "ping"})
        if not meta.get("ok"):
            raise ManifoldError(f"latent-server ping failed: {meta}")
        meta["client_ms"] = round(client_ms, 3)
        return meta

    def synth(
        self,
        hidden_states: Any = None,
        *,
        dtype: str = "f16",
        shape: tuple[int, int] | None = None,
        param_types: list[str] | None = None,
        result_type: str | None = None,
        typed_cases: list[dict[str, Any]] | None = None,
        locals: list[str] | None = None,
        memory_pages: int | None = None,
        effort: str | None = None,
        budget_ms: int | None = None,
        adapter_weights: str | Path | None = None,
        compact: bool = False,
        decompile: str | None = None,
        link_builtin: bool | None = None,
        **extra: Any,
    ) -> dict[str, Any]:
        """Run zero-shot or closed-loop synthesis over raw binary hidden states and receive feedback tensors."""
        args: dict[str, Any] = {k: v for k, v in extra.items() if v is not None}
        if param_types is not None:
            args["param_types"] = list(param_types)
        if result_type is not None:
            args["result_type"] = result_type
        if typed_cases is not None:
            args["typed_cases"] = list(typed_cases)
        if locals is not None:
            args["locals"] = list(locals)
        if memory_pages is not None:
            args["memory_pages"] = memory_pages
        if effort is not None:
            args["effort"] = effort
        if budget_ms is not None:
            args["budget_ms"] = budget_ms
        if adapter_weights is not None:
            args["adapter_weights"] = str(adapter_weights)
        if compact:
            args["compact"] = True
        if decompile is not None:
            args["decompile"] = decompile
        if link_builtin is not None:
            args["link_builtin"] = link_builtin

        meta: dict[str, Any] = {"op": "synth", "args": args}
        tensor_buf: bytes | memoryview = b""
        if hidden_states is not None:
            tensor_buf, dims, norm_dtype = _pack_hidden_states_buffer(
                hidden_states, dtype=dtype, shape=shape
            )
            meta["shape"] = dims
            meta["dtype"] = norm_dtype

        resp_meta, resp_tensor, client_ms = self._roundtrip(meta, tensor_buf)
        if not resp_meta.get("ok"):
            err = resp_meta.get("error", "latent-server synth failed")
            hint = resp_meta.get("hint", "")
            raise ManifoldError(f"{err}\nHint: {hint}" if hint else str(err))

        layout = resp_meta.get("feedback_layout") or {}
        decoded_fb: dict[str, Any] = {"z_prior": None, "z_spec": None, "z_obs": None}
        for key in ("z_prior", "z_spec", "z_obs"):
            span = layout.get(key)
            if isinstance(span, list) and len(span) == 2:
                off, blen = int(span[0]), int(span[1])
                decoded_fb[key] = _unpack_f32_slice(resp_tensor[off : off + blen])

        return {
            "ok": True,
            "result": resp_meta.get("result"),
            "z_prior": decoded_fb["z_prior"],
            "z_spec": decoded_fb["z_spec"],
            "z_obs": decoded_fb["z_obs"],
            "server_ms": resp_meta.get("server_ms"),
            "client_ms": round(client_ms, 3),
        }

    def rollout(
        self,
        hidden_states: Any = None,
        *,
        dtype: str = "f16",
        shape: tuple[int, int] | None = None,
        param_types: list[str] | None = None,
        result_type: str | None = None,
        locals: list[str] | None = None,
        memory_pages: int | None = None,
        helpers: list[dict[str, Any]] | None = None,
        imports: list[dict[str, Any]] | None = None,
        adapter_weights: str | Path | None = None,
        n_particles: int = 7,
        temperature: float = 0.65,
        seed: int = 0,
        include_masks: bool = False,
        **extra: Any,
    ) -> dict[str, Any]:
        """Sample un-deduplicated candidate trajectories via Rust KV-cached direct decoder."""
        args: dict[str, Any] = {k: v for k, v in extra.items() if v is not None}
        args["n_particles"] = int(n_particles)
        args["temperature"] = float(temperature)
        args["seed"] = int(seed)
        if include_masks:
            args["include_masks"] = True
        if param_types is not None:
            args["param_types"] = list(param_types)
        if result_type is not None:
            args["result_type"] = result_type
        if locals is not None:
            args["locals"] = list(locals)
        if memory_pages is not None:
            args["memory_pages"] = memory_pages
        if helpers is not None:
            args["helpers"] = list(helpers)
        if imports is not None:
            args["imports"] = list(imports)
        if adapter_weights is not None:
            args["adapter_weights"] = str(adapter_weights)

        meta: dict[str, Any] = {"op": "rollout", "args": args}
        tensor_buf: bytes | memoryview = b""
        if hidden_states is not None:
            tensor_buf, dims, norm_dtype = _pack_hidden_states_buffer(
                hidden_states, dtype=dtype, shape=shape
            )
            meta["shape"] = dims
            meta["dtype"] = norm_dtype

        resp_meta, _, client_ms = self._roundtrip(meta, tensor_buf)
        if not resp_meta.get("ok"):
            err = resp_meta.get("error", "latent-server rollout failed")
            hint = resp_meta.get("hint", "")
            raise ManifoldError(f"{err}\nHint: {hint}" if hint else str(err))

        return {
            "ok": True,
            "result": resp_meta.get("result"),
            "server_ms": resp_meta.get("server_ms"),
            "client_ms": round(client_ms, 3),
        }
