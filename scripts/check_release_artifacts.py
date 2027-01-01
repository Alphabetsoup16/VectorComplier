"""Check the files a release will publish without extracting the archives."""

from __future__ import annotations

import argparse
import csv
import hashlib
import os
import re
import stat
import subprocess
import tarfile
import zipfile
from collections.abc import Iterable
from pathlib import Path, PurePosixPath
from typing import BinaryIO

ROOT = Path(__file__).resolve().parents[1]
WHEEL_METADATA = ("METADATA", "WHEEL", "entry_points.txt", "top_level.txt", "RECORD")
SDIST_METADATA = (
    "PKG-INFO",
    "SOURCES.txt",
    "dependency_links.txt",
    "entry_points.txt",
    "requires.txt",
    "top_level.txt",
)
CREDENTIAL = re.compile(
    rb"hf_[A-Za-z0-9]{20,}|(?:gh[pousr]_|github_pat_)[A-Za-z0-9_]{20,}"
    rb"|(?:AKIA|ASIA)[A-Z0-9]{16}|-----BEGIN (?:[A-Z]+ )*PRIVATE KEY-----"
)
MAX_GENERATED_BYTES = 1024 * 1024
TAR_TIMESTAMP = re.compile(r"-?[0-9]+(?:\.[0-9]+)?")


def _check_members(entries: Iterable[tuple[str, str]], expected: set[str]) -> None:
    directories = {str(p) for name in expected for p in PurePosixPath(name).parents} - {"."}
    seen: set[str] = set()
    for name, kind in entries:
        # Names of rejected members can themselves contain sensitive data.
        if name in seen:
            raise ValueError("duplicate archive member")
        if (kind == "file" and name in expected) or (kind == "directory" and name in directories):
            seen.add(name)
        else:
            raise ValueError("unexpected archive member or member type")
    if expected - seen:
        raise ValueError("required archive member is missing")


def _tar_entries(archive: tarfile.TarFile) -> Iterable[tuple[str, str]]:
    for entry in archive.getmembers():
        for key, value in entry.pax_headers.items():
            if key in {"atime", "ctime", "mtime"} and TAR_TIMESTAMP.fullmatch(value):
                continue
            if key == "path" and value.rstrip("/") == entry.name:
                continue
            raise ValueError("unexpected tar archive metadata")
        if entry.type in (tarfile.REGTYPE, tarfile.AREGTYPE):
            yield entry.name, "file"
        elif entry.isdir() and entry.size == 0:
            yield entry.name, "directory"
        else:
            yield entry.name, "special"


def _zip_entries(archive: zipfile.ZipFile) -> Iterable[tuple[str, str]]:
    for entry in archive.infolist():
        mode = stat.S_IFMT(entry.external_attr >> 16)
        name = entry.orig_filename
        if entry.comment or entry.extra or mode not in (0, stat.S_IFREG, stat.S_IFDIR):
            yield name, "special"
        elif entry.is_dir() and mode != stat.S_IFREG and entry.file_size == 0:
            yield name.removesuffix("/"), "directory"
        elif not entry.is_dir() and mode != stat.S_IFDIR:
            yield name, "file"
        else:
            yield name, "special"


def _check_file(stream: BinaryIO, source: Path | None) -> str:
    if source is not None:
        if source.is_symlink() or not source.is_file():
            raise ValueError("approved source must be a regular file")
        expected = source.read_bytes()
        if stream.read(len(expected) + 1) != expected:
            raise ValueError("packaged source differs from the checkout")
        if CREDENTIAL.search(expected):
            raise ValueError("potential credentials in packaged source")
        return ""
    content = stream.read(MAX_GENERATED_BYTES + 1)
    if len(content) > MAX_GENERATED_BYTES:
        raise ValueError("generated archive member is too large")
    try:
        decoded = content.decode("utf-8")
    except UnicodeDecodeError as exc:
        raise ValueError("generated archive member is not UTF-8") from exc
    if "\0" in decoded or CREDENTIAL.search(content):
        raise ValueError("unexpected content in generated archive member")
    return decoded


def check_sdk(dist: Path, version: str, root: Path = ROOT) -> None:
    package = f"vectorcompiler-{version}"
    wheel = dist / f"{package}-py3-none-any.whl"
    sdist = dist / f"{package}.tar.gz"
    if set(dist.iterdir()) != {wheel, sdist} or any(
        not p.is_file() or p.is_symlink() for p in (wheel, sdist)
    ):
        raise ValueError("expected exactly the SDK wheel and source distribution")

    sdk = root / "sdk/python"
    tracked = subprocess.check_output(
        ["git", "ls-files", "-z", "--", "vectorcompiler", "tests"], cwd=sdk
    )
    paths = (os.fsdecode(path) for path in tracked.split(b"\0") if path)
    modules = {}
    tests = {}
    for path in paths:
        directory, _, name = path.partition("/")
        if re.fullmatch(r"[A-Za-z_]\w*\.py", name, re.ASCII):
            if directory == "vectorcompiler":
                modules[path] = sdk / path
            elif name.startswith("test"):
                tests[path] = sdk / path
    modules["vectorcompiler/model_manifest.json"] = root / "models/manifest.json"

    info = f"{package}.dist-info"
    wheel_files = {**modules, **{f"{info}/{name}": None for name in WHEEL_METADATA}}
    with zipfile.ZipFile(wheel) as archive:
        if archive.comment:
            raise ValueError("unexpected wheel archive comment")
        _check_members(_zip_entries(archive), set(wheel_files))
        for name, source in wheel_files.items():
            with archive.open(name) as stream:
                content = _check_file(stream, source)
            if name == f"{info}/RECORD":
                records = list(csv.reader(content.splitlines()))
                if any(len(row) != 3 for row in records) or sorted(
                    row[0] for row in records
                ) != sorted(wheel_files):
                    raise ValueError("wheel RECORD does not match archive membership")

    sources = {**modules, **tests, **{name: sdk / name for name in ("README.md", "pyproject.toml")}}
    egg_files = {f"vectorcompiler.egg-info/{name}": None for name in SDIST_METADATA}
    sdist_files = {**sources, **egg_files, "PKG-INFO": None, "setup.cfg": None}
    with tarfile.open(sdist, "r:gz") as archive:
        _check_members(_tar_entries(archive), {f"{package}/{name}" for name in sdist_files})
        for name, source in sdist_files.items():
            stream = archive.extractfile(f"{package}/{name}")
            assert stream is not None  # Already checked as a regular file.
            with stream:
                content = _check_file(stream, source)
            if name == "vectorcompiler.egg-info/SOURCES.txt" and sorted(
                content.splitlines()
            ) != sorted(sources.keys() | egg_files.keys()):
                raise ValueError("sdist SOURCES.txt does not match the approved sources")


def check_native(path: Path, stage: str) -> None:
    files = {f"{stage}/manifold", f"{stage}/vectorc"}
    with tarfile.open(path, "r:gz") as archive:
        _check_members(_tar_entries(archive), files)
        for name in files:
            entry = archive.getmember(name)
            if entry.size == 0 or not entry.mode & 0o111:
                raise ValueError("native release members must be nonempty executables")


def check_native_wheel(path: Path, version: str) -> None:
    """Validate an optional prebuilt `_vc_py` Maturin wheel without extracting it."""
    if not path.is_file() or path.is_symlink():
        raise ValueError("native wheel must be a regular file")
    info_prefix = f"vectorcompiler_native-{version}.dist-info/"
    ext_re = re.compile(r"^_vc_py/_vc_py[^/]*\.(?:so|pyd)$")
    with zipfile.ZipFile(path) as archive:
        if archive.comment:
            raise ValueError("unexpected wheel archive comment")
        entries = list(_zip_entries(archive))
        files: set[str] = set()
        seen: set[str] = set()
        for name, kind in entries:
            if name in seen:
                raise ValueError("duplicate archive member")
            seen.add(name)
            if kind == "file":
                files.add(name)
            elif kind != "directory":
                raise ValueError("unexpected archive member or member type")

        ext_files = [name for name in files if ext_re.fullmatch(name)]
        if len(ext_files) != 1:
            raise ValueError("native wheel must contain exactly one _vc_py extension binary")
        ext_name = ext_files[0]
        if archive.getinfo(ext_name).file_size == 0:
            raise ValueError("native extension binary must be nonempty")

        required_meta = {f"{info_prefix}{name}" for name in ("METADATA", "WHEEL", "RECORD")}
        if not required_meta.issubset(files):
            raise ValueError("required archive member is missing")

        allowed_meta = {f"{info_prefix}{name}" for name in WHEEL_METADATA}
        for name in files:
            if name == ext_name or name == "_vc_py/__init__.py":
                continue
            if name in allowed_meta or name.startswith(f"{info_prefix}licenses/"):
                continue
            if name.startswith(f"{info_prefix}sboms/") and name.endswith(".json"):
                continue
            if name.startswith(f"{info_prefix}LICENSE"):
                continue
            raise ValueError("unexpected archive member or member type")

        record_text = ""
        for name in sorted(files):
            if name == ext_name:
                continue
            with archive.open(name) as stream:
                decoded = _check_file(stream, None)
            if name == f"{info_prefix}RECORD":
                record_text = decoded

        records = list(csv.reader(record_text.splitlines()))
        if any(len(row) != 3 for row in records) or sorted(row[0] for row in records) != sorted(
            files
        ):
            raise ValueError("wheel RECORD does not match archive membership")


def check_targets(root: Path, tag: str) -> None:
    """Require both independent native builds and their original checksum files."""
    targets = ("x86_64-unknown-linux-gnu", "aarch64-apple-darwin")
    if set(root.iterdir()) != {root / f"dist-{t}" for t in targets}:
        raise ValueError("incomplete or unexpected native targets")
    for target in targets:
        folder = root / f"dist-{target}"
        stage = f"manifold-{tag}-{target}"
        archive = folder / f"{stage}.tar.gz"
        checksum = folder / f"{archive.name}.sha256"
        if set(folder.iterdir()) != {archive, checksum}:
            raise ValueError(f"unexpected files for {target}")
        with archive.open("rb") as stream:
            hasher = hashlib.sha256()
            for block in iter(lambda: stream.read(1024 * 1024), b""):
                hasher.update(block)
            digest = hasher.hexdigest()
        if checksum.read_text().split() != [digest, archive.name]:
            raise ValueError(f"checksum mismatch for {target}")
        check_native(archive, stage)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("kind", choices=("sdk", "native", "native-wheel", "targets"))
    parser.add_argument("path", type=Path, help="SDK distribution directory or native tarball")
    parser.add_argument("label", help="SDK version or native tarball staging directory name")
    args = parser.parse_args()
    try:
        check = {
            "sdk": check_sdk,
            "native": check_native,
            "native-wheel": check_native_wheel,
            "targets": check_targets,
        }[args.kind]
        check(args.path, args.label)
    except ValueError as exc:
        raise SystemExit(f"Release artifact check failed: {exc}") from None
    except (OSError, EOFError, csv.Error, tarfile.TarError, zipfile.BadZipFile):
        raise SystemExit(
            "Release artifact check failed: unreadable archive or source file"
        ) from None
    print(f"{args.kind} release archive membership verified")


if __name__ == "__main__":
    main()
