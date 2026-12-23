"""Check prepared downloads without installing Gradio or loading a model."""

import hashlib
import runpy
import shutil
import subprocess
from pathlib import Path

import pytest

APP = Path(__file__).resolve().parents[3] / "spaces/demo/app.py"


def test_demo_downloads():
    app = runpy.run_path(str(APP))
    replay = app["run_demo"]
    downloads = [replay(name) for name in app["EXAMPLES"]]
    assert downloads[-1][2:] == ("", None, "No module", "")
    assert len({row[3] for row in downloads[:-1]}) == 4
    for _, _, command, path, details, _ in downloads[:-1]:
        assert command.startswith("wasmtime --invoke run kernel.wasm ")
        data = Path(path).read_bytes()
        assert data.startswith(bytes([0]) + b"asm")
        assert hashlib.sha256(data).hexdigest() in details


@pytest.mark.skipif(not shutil.which("wasmtime"), reason="Wasmtime CLI unavailable")
def test_demo_results():
    app = runpy.run_path(str(APP))
    for name, expected in zip(app["EXAMPLES"], (875, 76416, 61455, 3973)):
        _, answer, command, path, _, _ = app["run_demo"](name)
        assert str(expected) in answer
        args = command.split()[4:]
        assert all(arg.isdecimal() for arg in args)
        assert _execute(path, args) == expected
        if expected == 875:
            assert _execute(path, ["500000", "35", "1000"]) == 1000


def _execute(path, args):
    result = subprocess.run(
        ["wasmtime", "--invoke", "run", path, *args], capture_output=True, check=True, timeout=10
    )
    return int(result.stdout)
