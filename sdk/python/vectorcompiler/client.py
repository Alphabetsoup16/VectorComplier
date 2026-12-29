"""Persistent stdio MCP client for the `manifold` Rust binary."""

from __future__ import annotations

import hashlib
import json
import os
import platform
import shutil
import struct
import subprocess
import tarfile
import tempfile
import urllib.request
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any, cast

DEFAULT_RELEASE_BASE_URL = "https://github.com/Alphabetsoup16/VectorComplier/releases"
SDK_VERSION = "6.15.0"


class ManifoldError(RuntimeError):
    """Raised when `manifold` returns a JSON-RPC or tool execution error."""


def _platform_target() -> str:
    sys_name = platform.system().lower()
    mach = platform.machine().lower()
    if sys_name == "darwin" and mach in ("arm64", "aarch64"):
        return "aarch64-apple-darwin"
    if sys_name == "linux" and mach in ("x86_64", "amd64"):
        return "x86_64-unknown-linux-gnu"
    raise ManifoldError(
        f"no prebuilt manifold binary for platform ({sys_name}/{mach}); build via `cargo build --release -p vc-manifold`"
    )


def ensure_manifold_binary(
    version: str = SDK_VERSION,
    *,
    cache_dir: str | Path | None = None,
    base_url: str = DEFAULT_RELEASE_BASE_URL,
    download: bool = False,
    force_download: bool = False,
) -> Path:
    """Locate `manifold` locally, or optionally download & SHA-256-verify the GitHub Release binary."""
    if not force_download:
        env_bin = os.environ.get("MANIFOLD_BIN")
        if env_bin and Path(env_bin).is_file():
            return Path(env_bin)

        repo = Path(__file__).resolve().parents[3]
        for profile in ("release", "debug"):
            cand = repo / "target" / profile / "manifold"
            if cand.is_file():
                return cand

        local_bin = Path.home() / ".local" / "bin" / "manifold"
        if local_bin.is_file():
            return local_bin

        which_bin = shutil.which("manifold")
        if which_bin:
            return Path(which_bin)

    base_cache = (
        Path(cache_dir) if cache_dir is not None else Path.home() / ".cache" / "vectorcompiler"
    )
    install_dir = base_cache / "bin" / f"v{version}"
    cached_bin = install_dir / "manifold"
    if cached_bin.is_file() and not force_download:
        return cached_bin

    if not download and os.environ.get("MANIFOLD_AUTO_DOWNLOAD") != "1":
        raise ManifoldError(
            "manifold binary not found locally; pass download=True, set MANIFOLD_AUTO_DOWNLOAD=1, or install via Homebrew/Cargo"
        )

    target = _platform_target()
    stage = f"manifold-v{version}-{target}"
    tar_url = f"{base_url.rstrip('/')}/download/v{version}/{stage}.tar.gz"
    sha_url = f"{tar_url}.sha256"

    with tempfile.TemporaryDirectory() as tmpd:
        tmp = Path(tmpd)
        tar_path = tmp / f"{stage}.tar.gz"
        with urllib.request.urlopen(sha_url, timeout=30) as resp:
            sha_text = resp.read().decode("utf-8").strip()
        expected_sha = sha_text.split()[0].lower() if sha_text else ""
        if len(expected_sha) != 64:
            raise ManifoldError(f"invalid .sha256 payload from {sha_url}")

        with urllib.request.urlopen(tar_url, timeout=120) as resp:
            tar_bytes = resp.read()
        actual_sha = hashlib.sha256(tar_bytes).hexdigest().lower()
        if actual_sha != expected_sha:
            raise ManifoldError(
                f"SHA-256 mismatch for {stage}.tar.gz: expected {expected_sha}, got {actual_sha}"
            )
        tar_path.write_bytes(tar_bytes)

        install_dir.mkdir(parents=True, exist_ok=True)
        with tarfile.open(tar_path, "r:gz") as tf:
            for member in tf.getmembers():
                if not member.isfile():
                    continue
                name = Path(member.name).name
                if name not in ("manifold", "vectorc") or ".." in Path(member.name).parts:
                    continue
                extracted = tf.extractfile(member)
                if extracted is None:
                    continue
                dest = install_dir / name
                dest.write_bytes(extracted.read())
                dest.chmod(0o755)

    if not cached_bin.is_file():
        raise ManifoldError(f"downloaded archive {stage}.tar.gz did not contain `manifold` binary")
    return cached_bin


def ensure_model_asset(
    name: str,
    *,
    download: bool = False,
    cache_dir: str | Path | None = None,
    manifest_path: str | Path | None = None,
    base_url: str | None = None,
) -> Path:
    """Resolve and SHA-256-verify a model checkpoint locally or from GitHub Release assets."""
    # The source link points to the repository manifest. Wheels contain its bytes.
    bundled = Path(__file__).with_name("model_manifest.json")
    mpath = Path(manifest_path) if manifest_path is not None else bundled
    manifest = json.loads(mpath.read_text(encoding="utf-8"))

    entry: dict[str, Any] | None = None
    for item in manifest.get("models", []):
        p = str(item.get("path", ""))
        if name in (p, Path(p).name, item.get("asset")):
            entry = item
            break
    if entry is None:
        raise ManifoldError(f"model `{name}` not found in {mpath}")

    expected_sha = str(entry["sha256"]).lower()
    expected_bytes = int(entry["bytes"])
    fname = Path(str(entry["path"])).name

    def _verify_file(p: Path) -> Path:
        raw = p.read_bytes()
        if len(raw) != expected_bytes:
            raise ManifoldError(
                f"byte length mismatch for {p}: expected {expected_bytes}, got {len(raw)}"
            )
        actual_sha = hashlib.sha256(raw).hexdigest().lower()
        if actual_sha != expected_sha:
            raise ManifoldError(
                f"SHA-256 mismatch for {p}: expected {expected_sha}, got {actual_sha}"
            )
        return p

    if bundled.is_symlink():
        local_repo_file = bundled.resolve().parents[1] / str(entry["path"])
        if local_repo_file.is_file():
            return _verify_file(local_repo_file)

    cdir = (
        Path(cache_dir)
        if cache_dir is not None
        else Path.home() / ".cache" / "vectorcompiler" / "models"
    )
    cached_file = cdir / fname
    if cached_file.is_file():
        return _verify_file(cached_file)

    if not download and os.environ.get("MANIFOLD_AUTO_DOWNLOAD") != "1":
        raise ManifoldError(
            f"model `{fname}` not cached; pass download=True or set MANIFOLD_AUTO_DOWNLOAD=1"
        )

    asset_name = str(entry.get("asset") or fname)
    release_repo = str(manifest.get("release_repo") or "Alphabetsoup16/VectorComplier")
    release_tag = str(manifest.get("release_tag") or f"models-v{SDK_VERSION}")
    dl_base = (
        base_url.rstrip("/")
        if base_url is not None
        else os.environ.get(
            "MANIFOLD_MODEL_BASE_URL",
            f"https://github.com/{release_repo}/releases/download/{release_tag}",
        ).rstrip("/")
    )
    dl_url = f"{dl_base}/{asset_name}"
    with urllib.request.urlopen(dl_url, timeout=180) as resp:
        data = resp.read()
    if len(data) != expected_bytes:
        raise ManifoldError(
            f"downloaded `{asset_name}` byte length mismatch: expected {expected_bytes}, got {len(data)}"
        )
    actual_sha = hashlib.sha256(data).hexdigest().lower()
    if actual_sha != expected_sha:
        raise ManifoldError(
            f"downloaded `{asset_name}` SHA-256 mismatch: expected {expected_sha}, got {actual_sha}"
        )
    cdir.mkdir(parents=True, exist_ok=True)
    tmp_path = cdir / f".{fname}.tmp.{os.getpid()}"
    tmp_path.write_bytes(data)
    tmp_path.replace(cached_file)
    return cached_file


def find_manifold_binary(explicit: str | Path | None = None) -> list[str]:
    """Locate the `manifold` executable via explicit path, `MANIFOLD_BIN`, local bin, cache, cargo target, or PATH."""
    if explicit is not None:
        return [str(explicit)]
    env_bin = os.environ.get("MANIFOLD_BIN")
    if env_bin:
        return [env_bin]

    # Check repo target directories relative to sdk/python/vectorcompiler/client.py
    repo = Path(__file__).resolve().parents[3]
    for profile in ("release", "debug"):
        cand = repo / "target" / profile / "manifold"
        if cand.is_file():
            return [str(cand)]

    local_bin = Path.home() / ".local" / "bin" / "manifold"
    if local_bin.is_file():
        return [str(local_bin)]

    which_bin = shutil.which("manifold")
    if which_bin:
        return [which_bin]

    if os.environ.get("MANIFOLD_AUTO_DOWNLOAD") == "1":
        return [str(ensure_manifold_binary(download=True))]

    cached_bin = Path.home() / ".cache" / "vectorcompiler" / "bin" / f"v{SDK_VERSION}" / "manifold"
    if cached_bin.is_file():
        return [str(cached_bin)]

    return ["cargo", "run", "--locked", "-p", "vc-manifold", "--quiet", "--"]


def encode_slice_memory(
    values: Sequence[int | float],
    elem_type: str = "u8",
    *,
    ptr: int = 0,
) -> tuple[str, list[dict[str, Any]]]:
    """Pack a typed slice (`u8`/`s8`/`i32`/`i64`/`f32`) into `(memory_hex, ptr_len_typed_args)`."""
    fmt_map = {
        "u8": "<B",
        "s8": "<b",
        "i8": "<b",
        "i32": "<i",
        "u32": "<I",
        "i64": "<q",
        "u64": "<Q",
        "f32": "<f",
    }
    if elem_type not in fmt_map:
        raise ValueError(f"unsupported slice elem_type {elem_type!r}")
    fmt = fmt_map[elem_type]
    raw = b"".join(struct.pack(fmt, float(v) if elem_type == "f32" else int(v)) for v in values)
    prefix = ("00" * ptr) if ptr > 0 else ""
    mem_hex = prefix + raw.hex()
    typed_args: list[dict[str, Any]] = [
        {"type": "i32", "value": int(ptr)},
        {"type": "i32", "value": len(values)},
    ]
    return mem_hex, typed_args


@dataclass(frozen=True, repr=False)
class AttachedRows:
    """Immutable request data. Give the model only the context, never the transport metadata."""

    rows: tuple[tuple[int, ...], ...]

    def __init__(self, rows: Sequence[Sequence[int]]) -> None:
        if not 1 <= len(rows) <= 64 or not 1 <= len(rows[0]) <= 4:
            raise ValueError("Expected 1–64 rows with 1–4 columns")
        if any(
            len(row) != len(rows[0])
            or any(type(x) is not int or not -(2**31) <= x < 2**31 for x in row)
            for row in rows
        ):
            raise ValueError("Expected equal-width signed i32 rows")
        object.__setattr__(self, "rows", tuple(tuple(row) for row in rows))

    @property
    def context(self) -> str:
        columns = ", ".join("xyzw"[: len(self.rows[0])])
        return f"[{len(self.rows)} rows loaded in manifold_solve. Columns {columns} left to right.]"

    def effort(self, *, simple_arithmetic: bool = False, retry: bool = False) -> str:
        """Host hint for explicitly simple tasks. Preserve high effort on retries."""
        return "low" if simple_arithmetic and len(self.rows[0]) <= 3 and not retry else "high"

    def metadata(self) -> dict[str, tuple[tuple[int, ...], ...]]:
        return {"vectorcompiler/input": self.rows}


class ManifoldClient:
    """Line-buffered persistent MCP stdio JSON-RPC 2.0 client over `manifold mcp`."""

    PROTOCOL_VERSION = "2025-06-18"

    def __init__(
        self,
        binary: str | Path | None = None,
        *,
        weights: str | Path | None = None,
        encoder: str | Path | None = None,
        typed_weights: str | Path | None = None,
        typed_encoder: str | Path | None = None,
        nl_bridge: str | Path | None = None,
        cwd: str | Path | None = None,
        attached: bool = False,
    ) -> None:
        cmd = [*find_manifold_binary(binary)]
        if weights is not None:
            cmd.extend(["--weights", str(weights)])
        if encoder is not None:
            cmd.extend(["--encoder", str(encoder)])
        cmd.append("mcp")
        if attached:
            cmd.extend(["--compact", "--attached"])

        env = {**os.environ, "RUST_LOG": os.environ.get("RUST_LOG", "warn")}
        if typed_weights is not None:
            env["MANIFOLD_TYPED_WEIGHTS"] = str(typed_weights)
        if typed_encoder is not None:
            env["MANIFOLD_TYPED_ENCODER"] = str(typed_encoder)
        if nl_bridge is not None:
            env["MANIFOLD_NL_BRIDGE"] = str(nl_bridge)
        self._proc = subprocess.Popen(
            cmd,
            cwd=str(cwd) if cwd is not None else None,
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
            bufsize=1,
            env=env,
        )
        self._next_id = 1
        self._server_info: dict[str, Any] = self._initialize()

    def __enter__(self) -> ManifoldClient:
        return self

    def __exit__(self, *_exc: object) -> None:
        self.close()

    def close(self) -> None:
        if self._proc.poll() is None:
            if self._proc.stdin is not None:
                try:
                    self._proc.stdin.close()
                except OSError:
                    pass
            try:
                self._proc.wait(timeout=5)
            except subprocess.TimeoutExpired:
                self._proc.kill()
                self._proc.wait(timeout=5)
        for stream in (self._proc.stdin, self._proc.stdout, self._proc.stderr):
            if stream is not None:
                try:
                    stream.close()
                except OSError:
                    pass

    @property
    def server_info(self) -> dict[str, Any]:
        return self._server_info

    def _send_notification(self, method: str, params: dict[str, Any] | None = None) -> None:
        assert self._proc.stdin is not None
        msg: dict[str, Any] = {"jsonrpc": "2.0", "method": method}
        if params is not None:
            msg["params"] = params
        self._proc.stdin.write(json.dumps(msg, separators=(",", ":")) + "\n")
        self._proc.stdin.flush()

    def _rpc(self, method: str, params: dict[str, Any] | None = None) -> dict[str, Any]:
        assert self._proc.stdin is not None and self._proc.stdout is not None
        req_id = self._next_id
        self._next_id += 1
        msg: dict[str, Any] = {"jsonrpc": "2.0", "id": req_id, "method": method}
        if params is not None:
            msg["params"] = params
        self._proc.stdin.write(json.dumps(msg, separators=(",", ":")) + "\n")
        self._proc.stdin.flush()

        line = self._proc.stdout.readline()
        if not line:
            stderr = self._proc.stderr.read() if self._proc.stderr is not None else ""
            raise ManifoldError(f"manifold mcp exited unexpectedly: {stderr.strip()}")
        resp = json.loads(line)
        if "error" in resp and resp["error"] is not None:
            err = resp["error"]
            raise ManifoldError(f"MCP error {err.get('code')}: {err.get('message')}")
        return cast(dict[str, Any], resp["result"])

    def _initialize(self) -> dict[str, Any]:
        res = self._rpc(
            "initialize",
            {
                "protocolVersion": self.PROTOCOL_VERSION,
                "capabilities": {},
                "clientInfo": {"name": "vectorcompiler-python-sdk", "version": SDK_VERSION},
            },
        )
        self._send_notification("notifications/initialized")
        return res

    def list_tools(self) -> list[dict[str, Any]]:
        return cast(list[dict[str, Any]], self._rpc("tools/list")["tools"])

    def list_resources(self) -> list[dict[str, Any]]:
        return cast(list[dict[str, Any]], self._rpc("resources/list")["resources"])

    def read_resource(self, uri: str) -> str:
        res = self._rpc("resources/read", {"uri": uri})
        return cast(str, res["contents"][0]["text"])

    def vcir_json_schema(self) -> dict[str, Any]:
        """Fetch the authoritative Program IR v2 JSON Schema from MCP resources."""
        return cast(dict[str, Any], json.loads(self.read_resource("manifold://ir/schema")))

    def call_tool(
        self,
        name: str,
        arguments: dict[str, Any] | None = None,
        *,
        attachment: AttachedRows | None = None,
    ) -> dict[str, Any]:
        params: dict[str, Any] = {"name": name, "arguments": arguments or {}}
        if attachment is not None:
            params["_meta"] = attachment.metadata()
        res = self._rpc("tools/call", params)
        meta = res.get("_meta")
        if isinstance(meta, dict) and isinstance(meta.get("vectorcompiler/provenance"), dict):
            server = self._server_info.get("serverInfo")
            if isinstance(server, dict):
                server["provenance"] = meta["vectorcompiler/provenance"]
        if res.get("isError"):
            msg = res.get("content", [{}])[0].get("text", "tool failed")
            raise ManifoldError(msg)
        structured = res.get("structuredContent")
        if isinstance(structured, dict):
            return structured
        text = res.get("content", [{}])[0].get("text", "{}")
        return cast(dict[str, Any], json.loads(text))

    def synth(
        self,
        io_or_cases: str | list[dict[str, Any]] | None = None,
        *,
        io: str | None = None,
        cases: list[dict[str, Any]] | None = None,
        typed_cases: list[dict[str, Any]] | None = None,
        param_types: list[str] | None = None,
        result_type: str | None = None,
        locals: list[str] | None = None,
        memory_pages: int | None = None,
        ref_ir: dict[str, Any] | None = None,
        candidate_ir: dict[str, Any] | None = None,
        candidate_tokens: str | None = None,
        patch: dict[str, Any] | None = None,
        receipt_out: str | None = None,
        solver: str = "auto",
        link_builtin: bool = False,
        decompile: str | None = None,
        compact: bool = False,
        init_z: list[float] | None = None,
        sigma: float | None = None,
        prompt: str | None = None,
        hidden_state: list[float] | None = None,
        hidden_states: list[list[float]] | None = None,
        hidden_states_f16_b64: str | None = None,
        hidden_states_shape: Sequence[int] | None = None,
        adapter_weights: str | Path | None = None,
        effort: str | None = None,
        wss_scale: float | None = None,
        root_lts_budget: int | None = None,
        intact_jump: bool | None = None,
        budget_ms: int | None = None,
        **extra: Any,
    ) -> dict[str, Any]:
        args: dict[str, Any] = {
            "solver": solver,
            "link_builtin": link_builtin,
            "compact": compact,
            **extra,
        }
        if isinstance(io_or_cases, str):
            args["io"] = io_or_cases
        elif isinstance(io_or_cases, list):
            if io_or_cases and "expect" in io_or_cases[0]:
                args["typed_cases"] = io_or_cases
            else:
                args["cases"] = io_or_cases
        if io is not None:
            args["io"] = io
        if cases is not None:
            args["cases"] = cases
        if typed_cases is not None:
            args["typed_cases"] = typed_cases
        if param_types is not None:
            args["param_types"] = param_types
        if result_type is not None:
            args["result_type"] = result_type
        if locals is not None:
            args["locals"] = locals
        if memory_pages is not None:
            args["memory_pages"] = memory_pages
        if ref_ir is not None:
            args["ref_ir"] = ref_ir
        if candidate_ir is not None:
            args["candidate_ir"] = candidate_ir
        if candidate_tokens is not None:
            args["candidate_tokens"] = candidate_tokens
        if patch is not None:
            args["patch"] = patch
        if receipt_out is not None:
            args["receipt_out"] = receipt_out
        if decompile is not None:
            args["decompile"] = decompile
        if init_z is not None:
            args["init_z"] = init_z
        if sigma is not None:
            args["sigma"] = sigma
        if prompt is not None:
            args["prompt"] = prompt
        if hidden_state is not None:
            args["hidden_state"] = hidden_state
        if hidden_states is not None:
            args["hidden_states"] = hidden_states
        if hidden_states_f16_b64 is not None:
            args["hidden_states_f16_b64"] = hidden_states_f16_b64
        if hidden_states_shape is not None:
            args["hidden_states_shape"] = [int(x) for x in hidden_states_shape]
        if adapter_weights is not None:
            args["adapter_weights"] = str(adapter_weights)
        if effort is not None:
            args["effort"] = effort
        if wss_scale is not None:
            args["wss_scale"] = wss_scale
        if root_lts_budget is not None:
            args["root_lts_budget"] = root_lts_budget
        if intact_jump is not None:
            args["intact_jump"] = intact_jump
        if budget_ms is not None:
            args["budget_ms"] = budget_ms
        return self.call_tool("manifold_synth", args)

    def verify(
        self,
        spec_ir: dict[str, Any] | None = None,
        cand_ir: dict[str, Any] | None = None,
        *,
        solver: str = "auto",
        emit_smt2: bool = False,
        link_builtin: bool = False,
        receipt_out: str | None = None,
        signing_key_file: str | Path | None = None,
        receipt_path: str | Path | None = None,
        wasm_path: str | Path | None = None,
        key_file: str | Path | None = None,
        public_key: str | None = None,
    ) -> dict[str, Any]:
        payload: dict[str, Any] = {}
        if receipt_path is not None:
            payload["receipt_path"] = str(receipt_path)
            if wasm_path is not None:
                payload["wasm_path"] = str(wasm_path)
            if key_file is not None:
                payload["key_file"] = str(key_file)
            if public_key is not None:
                payload["public_key"] = public_key
            return self.call_tool("manifold_verify", payload)
        if spec_ir is None or cand_ir is None:
            raise ManifoldError("verify requires `spec_ir` & `cand_ir` or `receipt_path`")
        payload.update(
            {
                "spec_ir": spec_ir,
                "cand_ir": cand_ir,
                "solver": solver,
                "emit_smt2": emit_smt2,
                "link_builtin": link_builtin,
            }
        )
        if receipt_out is not None:
            payload["receipt_out"] = receipt_out
        if signing_key_file is not None:
            payload["signing_key_file"] = str(signing_key_file)
        return self.call_tool("manifold_verify", payload)

    def certify_contracts(
        self,
        ir: dict[str, Any] | None = None,
        contracts: list[dict[str, Any]] | None = None,
        *,
        ir_path: str | Path | None = None,
        component_b64: str | None = None,
        component_path: str | Path | None = None,
        slice_params: list[dict[str, Any]] | None = None,
        cases: list[dict[str, Any]] | None = None,
        fuel: int = 50_000,
        solver: str = "auto",
        cert_out: str | Path | None = None,
        signing_key: str | None = None,
        signing_key_file: str | Path | None = None,
        require_all_proven: bool = True,
        proof_only: bool = False,
    ) -> dict[str, Any]:
        """Check safety contracts and issue a signed bundle unless proof_only is requested."""
        payload: dict[str, Any] = {
            "contracts": list(contracts or []),
            "fuel": fuel,
            "solver": solver,
            "require_all_proven": require_all_proven,
        }
        if proof_only:
            payload["proof_only"] = True
        if ir is not None:
            payload["ir"] = ir
        if ir_path is not None:
            payload["ir_path"] = str(ir_path)
        if component_b64 is not None:
            payload["component_b64"] = component_b64
        if component_path is not None:
            payload["component_path"] = str(component_path)
        if slice_params is not None:
            payload["slice_params"] = slice_params
        if cases is not None:
            payload["cases"] = cases
        if cert_out is not None:
            payload["cert_out"] = str(cert_out)
        if signing_key is not None:
            payload["signing_key"] = signing_key
        if signing_key_file is not None:
            payload["signing_key_file"] = str(signing_key_file)
        return self.call_tool("manifold_verify", payload)

    def verify_certificate(
        self,
        *,
        cert_path: str | Path | None = None,
        cert_bundle: dict[str, Any] | None = None,
        public_key: str | None = None,
        key_file: str | Path | None = None,
        wasm_path: str | Path | None = None,
        component_b64: str | None = None,
        component_path: str | Path | None = None,
        slice_params: list[dict[str, Any]] | None = None,
        ir: dict[str, Any] | None = None,
        ir_path: str | Path | None = None,
        require_all_proven: bool = True,
    ) -> dict[str, Any]:
        """Strict-verify a DSSEv1 Ed25519 safety certificate against artifact, IR, and public key."""
        payload: dict[str, Any] = {"require_all_proven": require_all_proven}
        if cert_path is not None:
            payload["cert_path"] = str(cert_path)
        if cert_bundle is not None:
            payload["cert_bundle"] = cert_bundle
        if public_key is not None:
            payload["public_key"] = public_key
        if key_file is not None:
            payload["key_file"] = str(key_file)
        if wasm_path is not None:
            payload["wasm_path"] = str(wasm_path)
        if component_b64 is not None:
            payload["component_b64"] = component_b64
        if component_path is not None:
            payload["component_path"] = str(component_path)
        if slice_params is not None:
            payload["slice_params"] = slice_params
        if ir is not None:
            payload["ir"] = ir
        if ir_path is not None:
            payload["ir_path"] = str(ir_path)
        return self.call_tool("manifold_verify", payload)

    def decompile(
        self,
        ir: dict[str, Any] | None = None,
        *,
        wasm_path: str | Path | None = None,
        export: str | None = None,
        lang: str = "rust",
        optimize: bool = True,
    ) -> dict[str, Any]:
        payload: dict[str, Any] = {"lang": lang, "optimize": optimize}
        if wasm_path is not None:
            payload["wasm_path"] = str(wasm_path)
        if export is not None:
            payload["export"] = export
        if ir is not None:
            payload["ir"] = ir
        return self.call_tool("manifold_decompile", payload)

    def run(
        self,
        args: list[int] | None = None,
        *,
        typed_args: list[dict[str, Any]] | None = None,
        cases: list[dict[str, Any]] | None = None,
        ir: dict[str, Any] | None = None,
        ir_tokens: str | None = None,
        num_params: int | None = None,
        wasm_path: str | None = None,
        fuel: int = 50_000,
        link_builtin: bool = False,
        trace: bool = False,
        predict_trace: list[int | None] | None = None,
        memory_hex: str | None = None,
        read_memory_offset: int | str | None = None,
        read_memory_len: int | None = None,
        expect_memory_hex: str | None = None,
        **extra: Any,
    ) -> dict[str, Any]:
        payload: dict[str, Any] = {
            "fuel": fuel,
            "link_builtin": link_builtin,
            "trace": trace,
            **extra,
        }
        if cases is not None:
            payload["cases"] = cases
        elif typed_args is not None:
            payload["typed_args"] = typed_args
        elif args is not None:
            payload["args"] = args
        else:
            payload["args"] = []
        if ir is not None:
            payload["ir"] = ir
        if ir_tokens is not None:
            payload["ir_tokens"] = ir_tokens
        if num_params is not None:
            payload["num_params"] = num_params
        if wasm_path is not None:
            payload["wasm_path"] = wasm_path
        if predict_trace is not None:
            payload["predict_trace"] = predict_trace
        if memory_hex is not None:
            payload["memory_hex"] = memory_hex
        if read_memory_offset is not None:
            payload["read_memory_offset"] = read_memory_offset
        if read_memory_len is not None:
            payload["read_memory_len"] = read_memory_len
        if expect_memory_hex is not None:
            payload["expect_memory_hex"] = expect_memory_hex
        return self.call_tool("manifold_run", payload)

    def link(self, action: str, **kwargs: Any) -> dict[str, Any]:
        return self.call_tool("manifold_link", {"action": action, **kwargs})

    def link_search(
        self,
        *,
        query: str | None = None,
        io: str | None = None,
        table_path: str | None = None,
        builtin: bool = True,
        top_k: int = 5,
        complementary: bool = False,
    ) -> dict[str, Any]:
        payload: dict[str, Any] = {
            "action": "search",
            "builtin": builtin,
            "top_k": top_k,
        }
        if query is not None:
            payload["query"] = query
        if io is not None:
            payload["io"] = io
        if table_path is not None:
            payload["table_path"] = table_path
        if complementary:
            payload["complementary"] = True
        return self.call_tool("manifold_link", payload)

    def _link_emit(
        self,
        action: str,
        *,
        ir: dict[str, Any] | None = None,
        ir_path: str | None = None,
        package: str = "vectorcompiler:kernel@0.5.0",
        interface: str = "exports",
        slice_params: list[dict[str, Any]] | None = None,
        output_component: str | None = None,
        verify_component: bool = False,
        host_lang: str | None = None,
    ) -> dict[str, Any]:
        payload: dict[str, Any] = {
            "action": action,
            "package": package,
            "interface": interface,
        }
        if ir is not None:
            payload["ir"] = ir
        if ir_path is not None:
            payload["ir_path"] = ir_path
        if slice_params is not None:
            payload["slice_params"] = slice_params
        if output_component is not None:
            payload["output_component"] = output_component
        if verify_component:
            payload["verify_component"] = True
        if host_lang is not None:
            payload["host_lang"] = host_lang
        return self.call_tool("manifold_link", payload)

    def emit_wit(
        self,
        *,
        ir: dict[str, Any] | None = None,
        ir_path: str | None = None,
        package: str = "vectorcompiler:kernel@0.5.0",
        interface: str = "exports",
        slice_params: list[dict[str, Any]] | None = None,
        host_lang: str | None = None,
    ) -> dict[str, Any]:
        return self._link_emit(
            "emit_wit",
            ir=ir,
            ir_path=ir_path,
            package=package,
            interface=interface,
            slice_params=slice_params,
            host_lang=host_lang,
        )

    def emit_component(
        self,
        *,
        ir: dict[str, Any] | None = None,
        ir_path: str | None = None,
        package: str = "vectorcompiler:kernel@0.5.0",
        interface: str = "exports",
        slice_params: list[dict[str, Any]] | None = None,
        output_component: str | None = None,
        verify_component: bool = False,
        host_lang: str | None = None,
    ) -> dict[str, Any]:
        return self._link_emit(
            "emit_component",
            ir=ir,
            ir_path=ir_path,
            package=package,
            interface=interface,
            slice_params=slice_params,
            output_component=output_component,
            verify_component=verify_component,
            host_lang=host_lang,
        )

    def run_component(
        self,
        export: str,
        component_args: list[dict[str, Any]],
        *,
        component_path: str | Path | None = None,
        component_b64: str | None = None,
        fuel: int = 50_000,
        expect_scalar: dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        """Execute a validated WebAssembly Component Model binary under Wasmtime Canonical ABI."""
        payload: dict[str, Any] = {
            "action": "run_component",
            "export": export,
            "component_args": component_args,
            "fuel": fuel,
        }
        if component_path is not None:
            payload["component_path"] = str(component_path)
        if component_b64 is not None:
            payload["component_b64"] = component_b64
        if expect_scalar is not None:
            payload["expect_scalar"] = expect_scalar
        return self.call_tool("manifold_link", payload)

    def emit_simd(
        self,
        *,
        ir: dict[str, Any] | None = None,
        ir_path: str | Path | None = None,
        output_wasm: str | Path | None = None,
        verify_simd: bool = True,
    ) -> dict[str, Any]:
        """Auto-vectorize a canonical Program IR v2 loop kernel into Wasm SIMD (`v128`)."""
        payload: dict[str, Any] = {
            "action": "emit_simd",
            "verify_simd": verify_simd,
        }
        if ir is not None:
            payload["ir"] = ir
        if ir_path is not None:
            payload["ir_path"] = str(ir_path)
        if output_wasm is not None:
            payload["output_wasm"] = str(output_wasm)
        return self.call_tool("manifold_link", payload)

    def emit_gpu(
        self,
        *,
        ir: dict[str, Any] | None = None,
        ir_path: str | Path | None = None,
        gpu_target: str = "metal",
        output_shader: str | Path | None = None,
    ) -> dict[str, Any]:
        """Emit an Apple Metal or WebGPU (`WGSL`) compute shader from Program IR v2."""
        payload: dict[str, Any] = {
            "action": "emit_gpu",
            "gpu_target": gpu_target,
        }
        if ir is not None:
            payload["ir"] = ir
        if ir_path is not None:
            payload["ir_path"] = str(ir_path)
        if output_shader is not None:
            payload["output_shader"] = str(output_shader)
        return self.call_tool("manifold_link", payload)

    def compose_dag(
        self,
        dag: dict[str, Any],
        *,
        solver: str = "auto",
        fuel: int = 100_000,
        output_vcir: str | None = None,
        output_wasm: str | None = None,
        receipt_out: str | None = None,
        compact: bool = False,
    ) -> dict[str, Any]:
        payload: dict[str, Any] = {
            "action": "compose",
            "dag": dag,
            "solver": solver,
            "fuel": fuel,
            "compact": compact,
        }
        if output_vcir is not None:
            payload["output_vcir"] = output_vcir
        if output_wasm is not None:
            payload["output_wasm"] = output_wasm
        if receipt_out is not None:
            payload["receipt_out"] = receipt_out
        return self.call_tool("manifold_link", payload)

    def plan_module(
        self,
        plan: dict[str, Any],
        *,
        solver: str = "auto",
        fuel: int = 100_000,
        output_vcir: str | None = None,
        output_wasm: str | None = None,
        output_component: str | None = None,
        receipt_out: str | None = None,
        compact: bool = False,
    ) -> dict[str, Any]:
        """Schedule, synthesize, verify, and link a hierarchical multi-function `ModulePlan`."""
        payload: dict[str, Any] = {
            "action": "plan_module",
            "plan": plan,
            "solver": solver,
            "fuel": fuel,
            "compact": compact,
        }
        if output_vcir is not None:
            payload["output_vcir"] = output_vcir
        if output_wasm is not None:
            payload["output_wasm"] = output_wasm
        if output_component is not None:
            payload["output_component"] = output_component
        if receipt_out is not None:
            payload["receipt_out"] = receipt_out
        return self.call_tool("manifold_link", payload)

    def superopt(
        self,
        *,
        ir: dict[str, Any] | None = None,
        ir_tokens: str | None = None,
        num_params: int | None = None,
        wasm_path: str | None = None,
        args: list[int] | None = None,
        patch: dict[str, Any] | None = None,
        receipt_out: str | None = None,
        prove: bool = True,
        solver: str = "auto",
        link_builtin: bool = False,
        compact: bool = False,
        verify_probes: bool | None = None,
        **extra: Any,
    ) -> dict[str, Any]:
        payload: dict[str, Any] = {
            "prove": prove,
            "solver": solver,
            "link_builtin": link_builtin,
            "compact": compact,
            **extra,
        }
        if verify_probes is not None:
            payload["verify_probes"] = verify_probes
        if ir is not None:
            payload["ir"] = ir
        if ir_tokens is not None:
            payload["ir_tokens"] = ir_tokens
        if num_params is not None:
            payload["num_params"] = num_params
        if wasm_path is not None:
            payload["wasm_path"] = wasm_path
        if args is not None:
            payload["args"] = args
        if patch is not None:
            payload["patch"] = patch
        if receipt_out is not None:
            payload["receipt_out"] = receipt_out
        return self.call_tool("manifold_superopt", payload)

    def certify_wasm(
        self,
        wasm_path: str | Path,
        *,
        all_exports: bool = True,
        exports: list[str] | None = None,
        out_dir: str | Path | None = None,
        receipts: bool = False,
        key_file: str | Path | None = None,
        solver: str = "auto",
        fuel: int = 100_000,
        compact: bool = True,
        verify_probes: bool | None = None,
    ) -> dict[str, Any]:
        """Lift, superoptimize, and formally certify `.wasm` exports via `manifold_superopt`."""
        extra: dict[str, Any] = {
            "all_exports": all_exports,
            "fuel": fuel,
            "receipts": receipts,
        }
        if verify_probes is not None:
            extra["verify_probes"] = verify_probes
        if exports is not None:
            extra["exports"] = list(exports)
        if out_dir is not None:
            extra["out_dir"] = str(out_dir)
        if key_file is not None:
            extra["key_file"] = str(key_file)
        return self.superopt(
            wasm_path=str(wasm_path),
            solver=solver,
            compact=compact,
            **extra,
        )

    def mask(
        self,
        *,
        mode: str = "i32_core",
        num_params: int = 2,
        prefix_tokens: list[int] | None = None,
        prefix_names: list[str] | None = None,
        emit_json_schema: bool = False,
        decode: bool = True,
        **extra: Any,
    ) -> dict[str, Any]:
        payload: dict[str, Any] = {
            "mode": mode,
            "num_params": num_params,
            "prefix_tokens": list(prefix_tokens or []),
            "emit_json_schema": emit_json_schema,
            "decode": decode,
            **extra,
        }
        if prefix_names is not None:
            payload["prefix_names"] = list(prefix_names)
        from .mask import _project_dependencies, _restore_helpers

        _project_dependencies(payload)
        response = self.call_tool("manifold_mask", payload)
        _restore_helpers(response.get("module"), extra.get("helpers"))
        return response

    def compact_token_schema(self, **mask_cfg: Any) -> dict[str, Any]:
        """Return an OpenAI/Splash strict JSON Schema restricting `tokens` to `manifold_mask` vocabulary."""
        res = self.mask(emit_json_schema=True, decode=False, **mask_cfg)
        return cast(dict[str, Any], res["json_schema"])

    def decode_compact_tokens(self, token_names: list[str], **mask_cfg: Any) -> dict[str, Any]:
        """Validate & decode compact token names into a canonical Program IR v2 module."""
        res = self.mask(prefix_names=token_names, decode=True, **mask_cfg)
        if not res.get("finished") or res.get("module") is None:
            raise ManifoldError(
                f"incomplete compact token sequence (stack_depth={res.get('stack_depth')}, "
                f"valid_next={res.get('valid_token_names')})"
            )
        return cast(dict[str, Any], res["module"])
