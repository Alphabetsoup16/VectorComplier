#!/usr/bin/env python3
"""Zero-dependency developer task runner replacing Make for VectorCompiler.

See --help for commands. Only sync-bin installs binaries.
"""

from __future__ import annotations

import argparse
import os
import re
import shutil
import subprocess
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent


def _run(cmd: list[str], *, env: dict[str, str] | None = None, check: bool = True) -> int:
    merged = os.environ.copy()
    if env:
        merged.update(env)
    proc = subprocess.run(cmd, cwd=ROOT, env=merged, check=False)
    if check and proc.returncode != 0:
        raise SystemExit(proc.returncode)
    return proc.returncode


def _dir_bytes(path: Path) -> int:
    if not path.exists():
        return 0
    if path.is_file() or path.is_symlink():
        return path.lstat().st_size
    total = 0
    for root, _, files in os.walk(path):
        for fname in files:
            fp = Path(root) / fname
            try:
                total += fp.lstat().st_size
            except OSError:
                pass
    return total


def _fmt_bytes(n: int) -> str:
    if n >= 1024**3:
        return f"{n / (1024**3):.2f} GiB"
    if n >= 1024**2:
        return f"{n / (1024**2):.1f} MiB"
    if n >= 1024:
        return f"{n / 1024:.1f} KiB"
    return f"{n} B"


def _build() -> None:
    _run(
        [
            "cargo",
            "build",
            "--target-dir",
            str(ROOT / "target"),
            "--release",
            "--locked",
            "--bin",
            "manifold",
            "--bin",
            "vectorc",
        ]
    )


def cmd_sync_bin(_args: argparse.Namespace) -> None:
    _build()
    dest = Path.home() / ".local" / "bin"
    dest.mkdir(parents=True, exist_ok=True)
    for name in ("manifold", "vectorc"):
        src = ROOT / "target" / "release" / name
        shutil.copy2(src, dest / name)
        _run([str(dest / name), "--version"])


def cmd_bump(args: argparse.Namespace) -> None:
    ver = args.version.lstrip("v")
    if not re.fullmatch(r"\d+\.\d+\.\d+", ver):
        raise SystemExit(f"error: invalid semver '{args.version}' (expected X.Y.Z)")

    edits: list[tuple[Path, str, str]] = [
        (ROOT / "Cargo.toml", r'(?m)^version = "\d+\.\d+\.\d+"$', f'version = "{ver}"'),
        (
            ROOT / "sdk" / "python" / "pyproject.toml",
            r'(?m)^version = "\d+\.\d+\.\d+"$',
            f'version = "{ver}"',
        ),
        (
            ROOT / "sdk" / "python" / "vectorcompiler" / "__init__.py",
            r'(?m)^__version__ = "\d+\.\d+\.\d+"$',
            f'__version__ = "{ver}"',
        ),
        (
            ROOT / "sdk" / "python" / "vectorcompiler" / "client.py",
            r'(?m)^SDK_VERSION = "\d+\.\d+\.\d+"$',
            f'SDK_VERSION = "{ver}"',
        ),
        (
            ROOT / "scripts" / "install.sh",
            r'(?m)^(DEFAULT_VERSION=")\d+\.\d+\.\d+(")$',
            rf"\g<1>{ver}\g<2>",
        ),
        (
            ROOT / "scripts" / "install.sh",
            r"(?m)(fallback )\d+\.\d+\.\d+(\))",
            rf"\g<1>{ver}\g<2>",
        ),
        (
            ROOT / "docs" / "DEVELOPMENT.md",
            r"bash scripts/sync-packaging\.sh v\d+\.\d+\.\d+",
            f"bash scripts/sync-packaging.sh v{ver}",
        ),
    ]
    pending: dict[Path, str] = {}
    for path, pattern, repl in edits:
        text = pending.get(path) or path.read_text(encoding="utf-8")
        new_text, count = re.subn(pattern, repl, text, count=1)
        if count != 1:
            raise SystemExit(f"error: failed to update version in {path.relative_to(ROOT)}")
        pending[path] = new_text
    originals = {p: p.read_bytes() for p in [*pending, ROOT / "Cargo.lock"]}
    try:
        for path, new_text in pending.items():
            path.write_text(new_text, encoding="utf-8")
        _run(["cargo", "update", "-w"])
    except (OSError, SystemExit, KeyboardInterrupt):
        for path, data in originals.items():
            path.write_bytes(data)
        raise
    print(f"Bumped workspace, Python SDK, installer, docs, and Cargo.lock -> {ver}")


def cmd_clean(args: argparse.Namespace) -> None:
    targets: list[Path] = [
        ROOT / "target" / "debug",
        ROOT / "mlx" / "__pycache__",
        ROOT / "mlx" / "vc_mlx" / "__pycache__",
        ROOT / "sdk" / "python" / "vectorcompiler" / "__pycache__",
        ROOT / "sdk" / "python" / "tests" / "__pycache__",
        ROOT / "sdk" / "python" / "build",
        ROOT / "sdk" / "python" / ".pytest_cache",
        ROOT / ".pytest_cache",
    ]
    if args.cargo_only:
        targets = [ROOT / "target"]

    freed = 0
    for t in targets:
        if not t.is_dir() or t.resolve() != t:
            continue
        sz = _dir_bytes(t)
        if args.dry_run:
            print(f"  would remove {t} ({_fmt_bytes(sz)})")
            continue
        shutil.rmtree(t)
        freed += sz
        print(f"  removed {t} ({_fmt_bytes(sz)})")
    if not args.dry_run:
        print(f"Cleaned local caches: freed {_fmt_bytes(freed)}")


def cmd_fetch_models(args: argparse.Namespace) -> None:
    import hashlib
    import json
    import urllib.request

    manifest_path = ROOT / "models" / "manifest.json"
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    repo = str(manifest.get("release_repo") or "Alphabetsoup16/VectorComplier")
    tag = str(args.tag or manifest.get("release_tag") or "models-v5.0.0")
    cache_dir = Path.home() / ".cache" / "vectorcompiler" / "models"
    cache_dir.mkdir(parents=True, exist_ok=True)

    fetched = 0
    for entry in manifest.get("models", []):
        if entry.get("storage", "local") != "release" and not args.all:
            continue
        rel = Path(str(entry["path"]))
        fname = rel.name
        asset = str(entry.get("asset") or fname)
        exp_sha = str(entry["sha256"]).lower()
        exp_bytes = int(entry["bytes"])
        dest = cache_dir / fname

        if dest.is_file() and not args.force:
            raw = dest.read_bytes()
            if len(raw) == exp_bytes and hashlib.sha256(raw).hexdigest().lower() == exp_sha:
                print(f"  ok (cached): {fname}")
                continue

        url = f"https://github.com/{repo}/releases/download/{tag}/{asset}"
        print(f"  fetching {asset} <- {tag}...")
        with urllib.request.urlopen(url, timeout=180) as resp:
            data = resp.read()
        actual_sha = hashlib.sha256(data).hexdigest().lower()
        if len(data) != exp_bytes or actual_sha != exp_sha:
            raise SystemExit(
                f"error: {asset} verification failed (bytes={len(data)}/{exp_bytes}, sha={actual_sha}/{exp_sha})"
            )
        tmp = cache_dir / f".{fname}.tmp"
        tmp.write_bytes(data)
        tmp.replace(dest)
        fetched += 1
        print(f"  verified & cached {dest} ({_fmt_bytes(len(data))})")
    print(f"Model fetch complete (downloaded={fetched}, cache={cache_dir}).")


def _runtime_env() -> dict[str, str]:
    release = ROOT / "target" / "release"
    return {
        "MANIFOLD_BIN": str(release / "manifold"),
        "PATH": os.pathsep.join(
            [str(release), str(ROOT / "mlx/.venv/bin"), os.environ.get("PATH", "")]
        ),
        "PYTHONPATH": os.pathsep.join([str(ROOT / "sdk/python"), str(ROOT)]),
    }


def cmd_smoke(_args: argparse.Namespace) -> None:
    env = _runtime_env()
    for name in ("manifold", "vectorc"):
        _run([str(ROOT / "target/release" / name), "--version"])
    if not shutil.which("z3", path=env["PATH"]):
        raise SystemExit("Install Z3 before running smoke tests")
    _run(
        [
            "python3",
            "-m",
            "pytest",
            "-q",
            "sdk/python/tests/test_execution_contracts.py",
            "-k",
            "traps_are_observable or untaken_branch_and_memory_bounds",
        ],
        env=env,
    )


def cmd_check(args: argparse.Namespace) -> None:
    venv_bin = ROOT / "mlx" / ".venv" / "bin"
    path_env = _runtime_env()
    t_total = time.perf_counter()

    def _stage(label: str, fn: object) -> None:
        t0 = time.perf_counter()
        print(f"\n==> {label}")
        if callable(fn):
            fn()
        print(f"    OK ({time.perf_counter() - t0:.2f}s)")

    _run(["node", "scripts/check_site.mjs"])
    if args.site:
        return

    scope = "full"
    if args.changed:
        from ci_scope import changed

        scope = changed()
    print(f"Local check scope: {scope}", flush=True)
    script_tests = ["scripts/test_ci_scope.py", "scripts/test_release_artifacts.py"]
    if scope in {"site", "fuzz", "packaging"}:
        if scope == "packaging":
            _run(["ruby", "-c", "packaging/homebrew/manifold.rb"])
        tests = [*script_tests, "sdk/python/tests/test_privacy_hygiene.py"]
        _run(["python3", "-m", "pytest", "-q", *tests], env=path_env)
        if scope == "fuzz":
            _run(["cargo", "+nightly", "fuzz", "build"])
        return

    if scope != "python":
        _stage("1. cargo fmt --check", lambda: _run(["cargo", "fmt", "--all", "--", "--check"]))
        _stage(
            "2. cargo clippy (-D warnings)",
            lambda: _run(
                [
                    "cargo",
                    "clippy",
                    "--workspace",
                    "--all-targets",
                    "--locked",
                    "--",
                    "-D",
                    "warnings",
                ]
            ),
        )
        if args.debug_tests:
            _stage(
                "3. cargo test (debug)", lambda: _run(["cargo", "test", "--workspace", "--locked"])
            )
        else:
            _stage(
                "3. cargo test (--release)",
                lambda: _run(["cargo", "test", "--release", "--workspace", "--locked"]),
            )
    _stage("4. build release binaries", _build)
    _stage(
        "5. validate JSON schemas",
        lambda: _run(["bash", "scripts/validate-schemas.sh"], env=path_env),
    )
    _stage(
        "6. verify dataset manifests",
        lambda: (
            _run(
                [
                    "bash",
                    "scripts/verify-dataset-manifest.sh",
                    "benchmarks",
                    "benchmarks/datasets/fixture_slice_v0/manifest.json",
                ]
            ),
            _run(
                [
                    "bash",
                    "scripts/verify-dataset-manifest.sh",
                    "benchmarks/datasets/training_slice_v0",
                    "benchmarks/datasets/training_slice_v0/manifest.json",
                ]
            ),
        ),
    )
    lint_paths = [
        "mlx",
        "sdk/python",
        "scripts/dev.py",
        "scripts/check_release_artifacts.py",
        "scripts/test_release_artifacts.py",
    ]
    _stage(
        "7. ruff format + ruff check",
        lambda: (
            _run([str(venv_bin / "ruff"), "format", "--check", *lint_paths]),
            _run([str(venv_bin / "ruff"), "check", *lint_paths]),
        ),
    )
    _stage(
        "8. mypy sdk/python/vectorcompiler",
        lambda: _run([str(venv_bin / "mypy"), "sdk/python/vectorcompiler"]),
    )
    _stage(
        "9. SDK, evaluator and routing tests",
        lambda: _run(
            [
                str(venv_bin / "pytest"),
                "sdk/python/tests",
                "mlx/tests",
                *script_tests,
                "-q",
            ],
            env=path_env,
        ),
    )
    _stage("10. scripts/demo.sh", lambda: _run(["bash", "scripts/demo.sh"], env=path_env))
    _stage(
        "11. research_v1 M0 isolation smoke",
        lambda: _run(
            ["python3", "benchmarks/research_v1/smoke_isolation.py"],
            env=path_env,
        ),
    )

    def _leak_scan() -> None:
        leak_pat = re.compile(r"/(Users|home)/")
        hits: list[str] = []
        for top in ("benchmarks", "models", "docs", "sdk", "crates"):
            base = ROOT / top
            for fp in base.rglob("*"):
                if not fp.is_file() or any(
                    p in ("__pycache__", "target", ".hypothesis") for p in fp.parts
                ):
                    continue
                if fp.suffix in (".safetensors", ".wasm", ".png", ".pyc"):
                    continue
                try:
                    txt = fp.read_text(encoding="utf-8")
                except UnicodeDecodeError:
                    continue
                for lineno, line in enumerate(txt.splitlines(), start=1):
                    if leak_pat.search(line):
                        hits.append(f"{fp.relative_to(ROOT)}:{lineno}: {line.strip()[:120]}")
        if hits:
            for h in hits[:20]:
                print(f"  LEAK: {h}")
            raise SystemExit(f"error: found {len(hits)} host-path leak(s)")

    _stage("12. host-path leak scan", _leak_scan)
    print(f"\nALL CHECKS PASSED in {time.perf_counter() - t_total:.2f}s")


def main() -> None:
    parser = argparse.ArgumentParser(description="VectorCompiler developer task runner")
    sub = parser.add_subparsers(dest="cmd", required=True)

    p_check = sub.add_parser("check", help="Run all Rust, schema, Python, demo, and leak gates")
    selection = p_check.add_mutually_exclusive_group()
    selection.add_argument("--changed", action="store_true", help="Check changes since origin/main")
    selection.add_argument("--site", action="store_true", help="Check public examples")
    selection.add_argument("--full", action="store_true", help="All local checks (default)")
    p_check.add_argument(
        "--debug-tests", action="store_true", help="Run cargo test in debug profile"
    )
    p_check.add_argument("--no-sync-bin", action="store_true", help=argparse.SUPPRESS)
    p_check.set_defaults(func=cmd_check)

    sub.add_parser("smoke", help="Test local release binaries with Z3 and pytest").set_defaults(
        func=cmd_smoke
    )
    p_bump = sub.add_parser("bump", help="Bump semver across workspace, SDK, installer, and docs")
    p_bump.add_argument("version", help="New semver (e.g. 2.5.0)")
    p_bump.set_defaults(func=cmd_bump)

    p_sync = sub.add_parser("sync-bin", help="Build release binaries and copy to ~/.local/bin")
    p_sync.set_defaults(func=cmd_sync_bin)

    p_clean = sub.add_parser("clean", help="Clean checkout debug and Python caches")
    p_clean.add_argument("--dry-run", action="store_true", help="Preview cleanup")
    p_clean.add_argument(
        "--all", action="store_true", help="Compatibility alias for default cleanup"
    )
    p_clean.add_argument(
        "--cargo-only",
        action="store_true",
        help="Remove only this checkout's entire target directory",
    )
    p_clean.set_defaults(func=cmd_clean)

    p_fetch = sub.add_parser(
        "fetch-models", help="Download release-hosted .safetensors into ~/.cache"
    )
    p_fetch.add_argument("--tag", default=None, help="Override GitHub release tag")
    p_fetch.add_argument("--all", action="store_true", help="Fetch all manifest models")
    p_fetch.add_argument("--force", action="store_true", help="Re-download even if cached")
    p_fetch.set_defaults(func=cmd_fetch_models)

    args = parser.parse_args()
    args.func(args)


if __name__ == "__main__":
    main()
