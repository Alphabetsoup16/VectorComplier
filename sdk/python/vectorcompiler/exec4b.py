"""Private local worker for manifold. Separate serial sessions for each model, no TCP."""

from __future__ import annotations

import importlib.util
import json
import os
import shutil
import socket
import subprocess
import sys
from pathlib import Path
from typing import TYPE_CHECKING, Any

from . import __version__
from ._contracts import MODEL_DIR

if TYPE_CHECKING:
    from .auto import AutoExecutableModel

IDLE = 300
RUNTIME = MODEL_DIR / ".runtime"
ADDRESS = str(RUNTIME / "exec-4b.sock")
LARGE = "exec-14b"
LIMIT = 65536


def _i32(x: Any) -> bool:
    return type(x) is int and -(2**31) <= x < 2**31


def _validate(req: dict[str, Any]) -> None:
    prompt, args = req.get("prompt"), req.get("input")
    if not isinstance(prompt, str) or not prompt.strip() or len(prompt) > 512:
        raise ValueError("Provide a short function description (1–512 characters)")
    if not isinstance(args, list) or not 1 <= len(args) <= 4 or not all(_i32(i) for i in args):
        raise ValueError("input must be one to four signed i32 arguments, e.g. [20,22]")

    cases = req.get("cases", [])
    if not isinstance(cases, list) or len(cases) > 32:
        raise ValueError("Expected at most 32 independent examples")
    for case in cases:
        if (
            not isinstance(case, dict)
            or set(case) != {"args", "expect_i32"}
            or not _i32(case["expect_i32"])
            or not isinstance(case["args"], list)
            or len(case["args"]) != len(args)
            or not all(_i32(i) for i in case["args"])
        ):
            raise ValueError("Use signed i32 cases matching the input arity and expect_i32")


def _execute(model: AutoExecutableModel, req: dict[str, Any]) -> dict[str, Any]:
    from . import model_store as store

    _validate(req)
    args = req["input"]
    out = model.run(
        req["prompt"],
        args=args,
        param_types=["i32"] * len(args),
        result_type="i32",
        locals_=[],
        has_memory=False,
        verify=False,
    )
    if (
        type(out.answer) is not int
        or not out.provenance
        or not out.provenance.requested_head_matches_child
    ):
        raise RuntimeError("Missing i32 result or mismatched execution head")
    cases = req.get("cases", [])
    if cases:
        report = model._get_client().run(ir=out.ir, cases=cases, fuel=100_000)
        if report.get("cases_passed") != len(cases) or report.get("cases_total") != len(cases):
            raise ValueError("Rejected neural candidate. Failed independent examples")
    return dict(
        cases_passed=len(cases),
        model="exec-4b",
        backend="mlx",
        head=dict(
            revision=out.provenance.child_loaded_head_revision,
            sha256=out.provenance.child_loaded_head_sha256,
        ),
        backbone=store.BACKBONE,
        result=out.answer,
        ir=out.ir,
        wasm_sha256=out.sha256,
        code_tokens=out.code_tokens_emitted,
        verified=False,
        latency_ms=out.latency_ms,
    )


def _send(conn: socket.socket, data: dict[str, Any]) -> None:
    conn.sendall(json.dumps(data, allow_nan=False).encode() + b"\n")


def _read(conn: socket.socket, timeout: int = 120) -> dict[str, Any]:
    conn.settimeout(timeout)
    with conn.makefile("rb") as f:
        data = f.readline(LIMIT)
    if not data.endswith(b"\n"):
        raise RuntimeError(
            "Incomplete worker message. Check the MLX installation and available memory"
        )
    obj = json.loads(data)
    if not isinstance(obj, dict):
        raise ValueError("Invalid worker message")
    return obj


def _serve(fd: int, large: bool = False) -> None:
    with socket.socket(fileno=fd) as server:
        server.settimeout(IDLE)
        model: Any = None
        try:
            while True:
                try:
                    conn, _ = server.accept()
                except TimeoutError:
                    return
                with conn:
                    try:
                        req = _read(conn)
                        if req.get("op") == "unload":
                            if model and not large:
                                model.close()
                                model = None
                            server.close()
                            _send(conn, {"loaded": False})
                            return
                        if req.get("op") == "status":
                            _send(conn, {"loaded": model is not None, "version": __version__})
                            continue
                        if req.get("version") != __version__:
                            suffix = " exec-14b" if large else ""
                            raise ValueError(
                                f"Run 'manifold models unload{suffix}' after upgrading"
                            )
                        if large:
                            from .exec14b import ExecutionModel, validate_request

                            payload = {k: v for k, v in req.items() if k not in ("op", "version")}
                            if model is None:
                                validate_request(payload)
                                model = ExecutionModel.from_pretrained()
                            _send(conn, model.execute(**payload))
                            continue
                        _validate(req)
                        if model is None:
                            from .auto import AutoExecutableModel

                            model = AutoExecutableModel.from_pretrained(
                                "exec-4b", backend="mlx", require_neural_head=True
                            )
                        _send(conn, _execute(model, req))
                    except Exception as exc:
                        _send(conn, {"error": str(exc)})
                        if model is None:
                            return
        finally:
            if model and not large:
                model.close()


def _request(op: str, args: dict[str, Any], large: bool = False) -> dict[str, Any]:
    address = str(RUNTIME / "exec-14b.sock") if large else ADDRESS
    with socket.socket(socket.AF_UNIX) as conn:
        try:
            conn.connect(address)
        except (FileNotFoundError, ConnectionRefusedError):
            # The client holds the process lock. An idle worker can leave a stale socket.
            Path(address).unlink(missing_ok=True)
            if op != "execute":
                return {"loaded": False}
            if not large:
                from . import model_store as store

                if not store.active():
                    raise ValueError("Run 'manifold models pull exec-4b' first") from None
            with socket.socket(socket.AF_UNIX) as server:
                server.bind(address)
                server.listen(1)
                fd = server.fileno()
                subprocess.Popen(
                    [
                        sys.executable,
                        "-I",
                        "-m",
                        __spec__.name,
                        "worker14" if large else "worker",
                        str(fd),
                    ],
                    pass_fds=(fd,),
                    start_new_session=True,
                    cwd=RUNTIME,
                    stdin=subprocess.DEVNULL,
                    stdout=subprocess.DEVNULL,
                    stderr=subprocess.DEVNULL,
                )
                conn.connect(address)
        _send(conn, dict(args, op=op, version=__version__))
        result = _read(conn, 600 if large else 120)
        if "error" in result:
            raise RuntimeError(result["error"])
        return result


def dispatch(action: str, args: dict[str, Any]) -> dict[str, Any]:
    from . import model_store as store

    if action == "execute":
        _validate(args)
        return _request(action, args)
    if action == "core":
        store.install_core()
        return {"model": "core", "installed": True}
    if action in ("pull", "update"):
        if (
            sys.platform != "darwin"
            or os.uname().machine != "arm64"
            or not importlib.util.find_spec("mlx")
        ):
            raise RuntimeError("exec-4b requires Apple silicon and vectorcompiler[mlx]")
        if action == "update" and not store.active():
            raise ValueError("Install with 'manifold models pull exec-4b' first")
        pin = store.latest() if action == "update" else store.DEFAULT
        if pin and (action == "pull" or pin != store.active()):
            store.install(pin)
            _request("unload", {})
    elif action in ("remove", "unload"):
        _request("unload", {})
        if action == "remove" and store.ROOT.exists():
            shutil.rmtree(store.ROOT)
    elif action not in ("check", "status", "list"):
        raise ValueError("Unknown model command")
    state = _request("status", {})
    state.update(
        model="exec-4b",
        installed=store.active(),
        backbone=store.BACKBONE,
        idle_seconds=IDLE,
        sdk_version=__version__,
        mlx_available=bool(
            sys.platform == "darwin"
            and os.uname().machine == "arm64"
            and importlib.util.find_spec("mlx")
        ),
    )
    if action == "check":
        state["available"] = store.latest()
        state["update_available"] = (
            state["available"] is not None and state["available"] != state["installed"]
        )
    return state


def _large(action: str, args: dict[str, Any]) -> dict[str, Any]:
    from . import exec14b

    if action == "execute":
        exec14b.validate_request(args)
        return _request(action, args, True)
    if action == "pull":
        exec14b.ExecutionModel.pull()
    elif action == "unload":
        _request("unload", {}, True)
    elif action != "status":
        raise ValueError("Unsupported exec-14b command")
    return dict(
        _request("status", {}, True),
        model=LARGE,
        installed=exec14b.installed(),
        sdk_version=__version__,
        revision=exec14b.RELEASE["hf_revision"],
        idle_seconds=IDLE,
        dependencies=all(
            importlib.util.find_spec(m) is not None
            for m in ("transformers", "torch", "safetensors")
        ),
    )


def main() -> None:
    import fcntl

    action = sys.argv[1]
    if action in ("worker", "worker14"):
        _serve(int(sys.argv[2]), action == "worker14")
        return
    if sys.argv[2] != __version__:
        raise ValueError(f"SDK {__version__} does not match manifold {sys.argv[2]}")
    RUNTIME.mkdir(mode=0o700, parents=True, exist_ok=True)
    if (
        RUNTIME.is_symlink()
        or RUNTIME.stat().st_uid != os.getuid()
        or RUNTIME.stat().st_mode & 0o077
    ):
        raise ValueError("Expected private runtime directory with mode 0700")
    large = action.startswith("14b-")
    with (RUNTIME / ("exec-14b.lock" if large else "lock")).open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        handler = _large if large else dispatch
        print(json.dumps(handler(action.removeprefix("14b-"), json.load(sys.stdin))))


if __name__ == "__main__":
    try:
        main()
    except Exception as error:
        sys.exit(str(error))
