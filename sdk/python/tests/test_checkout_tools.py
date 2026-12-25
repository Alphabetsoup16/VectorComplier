"""Exercise the actual cleanup commands in a disposable checkout."""

import os
import shutil
import subprocess
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[3]


@pytest.mark.skipif(not (ROOT / "scripts/dev.py").exists(), reason="requires source checkout")
def test_checkout_cleanup(tmp_path):
    checkout = tmp_path / "checkout"
    scripts = checkout / "scripts"
    scripts.mkdir(parents=True)
    for name in ("dev.py", "clean.sh"):
        shutil.copyfile(ROOT / "scripts" / name, scripts / name)
    shared = tmp_path / "shared"
    debug = checkout / "target/debug"
    release = checkout / "target/release"
    data = checkout / "mlx/data"
    cache = checkout / ".pytest_cache"
    for path in (shared / "__pycache__", debug, release, data, cache):
        path.mkdir(parents=True)
        (path / "keep").touch()
    (checkout / "mlx/vc_mlx").symlink_to(shared, target_is_directory=True)
    env = dict(os.environ, CARGO_TARGET_DIR=str(shared))

    def run(*args):
        subprocess.run(args, cwd=tmp_path, env=env, check=True)

    clean = [sys.executable, scripts / "dev.py", "clean", "--all"]
    run(*clean, "--dry-run")
    assert debug.exists() and cache.exists()
    run(*clean)
    assert not debug.exists() and not cache.exists()
    assert release.exists()
    run("bash", scripts / "clean.sh")
    assert not release.exists()
    (checkout / "target").symlink_to(shared, target_is_directory=True)
    run("bash", scripts / "clean.sh")
    assert (shared / "__pycache__/keep").exists()
    assert (data / "keep").exists()
