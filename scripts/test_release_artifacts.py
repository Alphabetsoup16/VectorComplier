"""Synthetic archive cases for the release boundary."""

from __future__ import annotations

import hashlib
import io
import stat
import subprocess
import tarfile
import zipfile
from pathlib import Path

import pytest
from check_release_artifacts import (
    SDIST_METADATA,
    WHEEL_METADATA,
    check_native,
    check_native_wheel,
    check_sdk,
    check_targets,
)

VERSION = "1.2.3"
PACKAGE = f"vectorcompiler-{VERSION}"
INFO = f"{PACKAGE}.dist-info"
SdkArchives = tuple[Path, dict[str, bytes], dict[str, bytes]]


@pytest.fixture
def sdk_archives(tmp_path: Path) -> SdkArchives:
    sdk = tmp_path / "sdk/python"
    files = {
        "vectorcompiler/__init__.py": b"",
        "tests/test_public.py": b"",
        "pyproject.toml": b"",
        "README.md": b"",
    }
    for name, body in files.items():
        path = sdk / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(body)
    manifest = tmp_path / "models/manifest.json"
    manifest.parent.mkdir()
    manifest.write_bytes(b"{}")
    subprocess.run(["git", "init", "-q"], cwd=tmp_path, check=True)
    subprocess.run(["git", "add", "--", "sdk", "models"], cwd=tmp_path, check=True)

    shipped = {
        "vectorcompiler/__init__.py": files["vectorcompiler/__init__.py"],
        "vectorcompiler/model_manifest.json": b"{}",
    }
    wheel = {**shipped, **{f"{INFO}/{name}": b"" for name in WHEEL_METADATA}}
    wheel[f"{INFO}/RECORD"] = "".join(f"{name},,\n" for name in wheel).encode()
    sdist = {
        **files,
        **shipped,
        **{f"vectorcompiler.egg-info/{name}": b"" for name in SDIST_METADATA},
    }
    sdist["vectorcompiler.egg-info/SOURCES.txt"] = "\n".join(sdist).encode()
    sdist.update({"PKG-INFO": b"", "setup.cfg": b""})
    return tmp_path / "dist", wheel, sdist


def _add_file(
    tar: tarfile.TarFile, name: str, body: bytes, *, pax_headers: dict[str, str] | None = None
) -> None:
    entry = tarfile.TarInfo(name)
    entry.size = len(body)
    entry.mode = 0o755
    if pax_headers is not None:
        entry.pax_headers = pax_headers
    tar.addfile(entry, io.BytesIO(body))


def _write_sdk(dist: Path, wheel: dict[str, bytes], sdist: dict[str, bytes]) -> None:
    dist.mkdir()
    with zipfile.ZipFile(dist / f"{PACKAGE}-py3-none-any.whl", "w") as archive:
        for name, body in wheel.items():
            archive.writestr(name, body)
    with tarfile.open(dist / f"{PACKAGE}.tar.gz", "w:gz") as archive:
        for name, body in sdist.items():
            _add_file(archive, f"{PACKAGE}/{name}", body)


def test_sdk_accepts_reviewed_files_and_generated_metadata(sdk_archives: SdkArchives) -> None:
    dist, _, _ = sdk_archives
    _write_sdk(*sdk_archives)
    check_sdk(dist, VERSION, root=dist.parent)


@pytest.mark.parametrize("member", ["vectorcompiler/assets/sample.json", "../sample.json"])
@pytest.mark.parametrize("archive", ["wheel", "sdist"])
def test_sdk_rejects_unapproved_members(
    sdk_archives: SdkArchives, member: str, archive: str
) -> None:
    dist, wheel, sdist = sdk_archives
    (wheel if archive == "wheel" else sdist)[member] = b"{}"
    _write_sdk(dist, wheel, sdist)
    with pytest.raises(ValueError, match="unexpected archive member"):
        check_sdk(dist, VERSION, root=dist.parent)


def test_sdk_rejects_changed_model_manifest(sdk_archives: SdkArchives) -> None:
    dist, wheel, sdist = sdk_archives
    wheel["vectorcompiler/model_manifest.json"] = b'{"test": true}'
    _write_sdk(dist, wheel, sdist)
    with pytest.raises(ValueError, match="packaged source differs"):
        check_sdk(dist, VERSION, root=dist.parent)


def test_sdk_rejects_credentials_in_generated_metadata(sdk_archives: SdkArchives) -> None:
    dist, wheel, sdist = sdk_archives
    sdist["PKG-INFO"] = b"hf" + b"_" + b"A" * 25
    _write_sdk(dist, wheel, sdist)
    with pytest.raises(ValueError, match="unexpected content in generated archive member"):
        check_sdk(dist, VERSION, root=dist.parent)


def test_sdk_rejects_credentials_in_approved_source(sdk_archives: SdkArchives) -> None:
    dist, wheel, sdist = sdk_archives
    member = "tests/test_public.py"
    source = dist.parent / "sdk/python" / member
    sdist[member] = b"# " + b"AK" + b"IA" + b"A" * 16
    source.write_bytes(sdist[member])
    _write_sdk(dist, wheel, sdist)
    with pytest.raises(ValueError, match="potential credentials in packaged source"):
        check_sdk(dist, VERSION, root=dist.parent)


@pytest.mark.parametrize("archive", ["wheel", "sdist"])
def test_sdk_rejects_extra_paths_in_generated_inventory(
    sdk_archives: SdkArchives, archive: str
) -> None:
    dist, wheel, sdist = sdk_archives
    if archive == "wheel":
        wheel[f"{INFO}/RECORD"] += b"sample.txt,,\n"
    else:
        sdist["vectorcompiler.egg-info/SOURCES.txt"] += b"\nsample.txt"
    _write_sdk(dist, wheel, sdist)
    with pytest.raises(ValueError, match="does not match"):
        check_sdk(dist, VERSION, root=dist.parent)


def test_sdk_rejects_wheel_symlinks(sdk_archives: SdkArchives) -> None:
    dist, wheel, sdist = sdk_archives
    member = "vectorcompiler/model_manifest.json"
    del wheel[member]
    _write_sdk(dist, wheel, sdist)
    with zipfile.ZipFile(dist / f"{PACKAGE}-py3-none-any.whl", "a") as archive:
        symlink = zipfile.ZipInfo(member)
        symlink.create_system = 3
        symlink.external_attr = stat.S_IFLNK << 16
        archive.writestr(symlink, "target")
    with pytest.raises(ValueError, match="unexpected archive member or member type"):
        check_sdk(dist, VERSION, root=dist.parent)


@pytest.mark.parametrize("extra", [None, "manifold", "nested/demo.tar.gz"])
def test_native_requires_only_the_two_release_binaries(tmp_path: Path, extra: str | None) -> None:
    stage = "manifold-v1.2.3-test-target"
    package = tmp_path / f"{stage}.tar.gz"
    with tarfile.open(package, "w:gz") as archive:
        _add_file(archive, f"{stage}/manifold", b"synthetic executable")
        _add_file(archive, f"{stage}/vectorc", b"synthetic executable")
        if extra is not None:
            _add_file(archive, f"{stage}/{extra}", b"unexpected member")
    if extra is None:
        check_native(package, stage)
    else:
        with pytest.raises(ValueError, match=r"(?:duplicate|unexpected) archive member"):
            check_native(package, stage)


@pytest.mark.parametrize("header", ["mtime", "comment", "SCHILY.xattr.user.note"])
def test_native_tar_metadata_allows_timestamps(tmp_path: Path, header: str) -> None:
    stage = "manifold-v1.2.3-test-target"
    package = tmp_path / f"{stage}.tar.gz"
    with tarfile.open(package, "w:gz", format=tarfile.PAX_FORMAT) as archive:
        for name in ("manifold", "vectorc"):
            _add_file(archive, f"{stage}/{name}", b"binary", pax_headers={header: "123.45"})
    if header == "mtime":
        check_native(package, stage)
    else:
        with pytest.raises(ValueError, match="unexpected tar archive metadata"):
            check_native(package, stage)


def test_complete_release(tmp_path: Path) -> None:
    tag = "v1.2.3"
    for target in ("x86_64-unknown-linux-gnu", "aarch64-apple-darwin"):
        folder = tmp_path / f"dist-{target}"
        folder.mkdir()
        stage = f"manifold-{tag}-{target}"
        path = folder / f"{stage}.tar.gz"
        with tarfile.open(path, "w:gz") as archive:
            for name in ("manifold", "vectorc"):
                _add_file(archive, f"{stage}/{name}", b"binary")
        checksum = folder / f"{path.name}.sha256"
        checksum.write_text(f"{hashlib.sha256(path.read_bytes()).hexdigest()}  {path.name}\n")
        if target.startswith("x86"):
            with pytest.raises(ValueError, match="targets"):
                check_targets(tmp_path, tag)
    check_targets(tmp_path, tag)
    with pytest.raises(ValueError, match="files"):
        check_targets(tmp_path, "v1.2.4")
    checksum.write_text("invalid")
    with pytest.raises(ValueError, match="checksum"):
        check_targets(tmp_path, tag)
    checksum.unlink()
    with pytest.raises(ValueError, match="files"):
        check_targets(tmp_path, tag)


def test_native_wheel_validates_extension_and_rejects_extras(tmp_path: Path) -> None:
    def _build_wheel(name: str, members: dict[str, bytes], *, symlink_ext: bool = False) -> Path:
        whl = tmp_path / name
        with zipfile.ZipFile(whl, "w") as archive:
            for member, body in members.items():
                if symlink_ext and member.endswith(".so"):
                    info = zipfile.ZipInfo(member)
                    info.create_system = 3
                    info.external_attr = stat.S_IFLNK << 16
                    archive.writestr(info, "target")
                else:
                    archive.writestr(member, body)
        return whl

    prefix = "vectorcompiler_native-0.1.0.dist-info"
    base = {
        "_vc_py/__init__.py": b"",
        "_vc_py/_vc_py.abi3.so": b"\x7fELFsynthetic",
        f"{prefix}/METADATA": b"Name: vectorcompiler-native\n",
        f"{prefix}/WHEEL": b"Wheel-Version: 1.0\n",
        f"{prefix}/sboms/vc-py.cyclonedx.json": b'{"bomFormat":"CycloneDX"}',
    }
    good = {
        **base,
        f"{prefix}/RECORD": "".join(f"{k},,\n" for k in (*base, f"{prefix}/RECORD")).encode(),
    }
    check_native_wheel(_build_wheel("good.whl", good), "0.1.0")

    bad_extra = {**base, "vectorcompiler/unexpected.py": b"x = 1"}
    bad_extra[f"{prefix}/RECORD"] = "".join(
        f"{k},,\n" for k in (*bad_extra, f"{prefix}/RECORD")
    ).encode()
    with pytest.raises(ValueError, match="unexpected archive member"):
        check_native_wheel(_build_wheel("extra.whl", bad_extra), "0.1.0")

    no_ext = {k: v for k, v in base.items() if not k.endswith(".so")}
    no_ext[f"{prefix}/RECORD"] = "".join(f"{k},,\n" for k in (*no_ext, f"{prefix}/RECORD")).encode()
    with pytest.raises(ValueError, match="exactly one _vc_py extension"):
        check_native_wheel(_build_wheel("noext.whl", no_ext), "0.1.0")

    bad_rec = {**good, f"{prefix}/RECORD": good[f"{prefix}/RECORD"] + b"ghost.txt,,\n"}
    with pytest.raises(ValueError, match="RECORD does not match"):
        check_native_wheel(_build_wheel("badrec.whl", bad_rec), "0.1.0")

    with pytest.raises(ValueError, match="unexpected archive member or member type"):
        check_native_wheel(_build_wheel("sym.whl", good, symlink_ext=True), "0.1.0")
