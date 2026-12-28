"""Repository privacy and hygiene guards for public commits."""

from __future__ import annotations

import os
import re
import subprocess
from pathlib import Path

import pytest

REPO_ROOT = Path(__file__).resolve().parents[3]
_PRIVATE_REPO_NAMES = (
    "vectorcompiler" + "-v13",
    "vectorcompiler" + "-data-v13",
    "vectorcompiler" + "-internal",
)
_MAX_TRACKED_SAFETENSORS_BYTES = 5 * 1024 * 1024


def _git_tracked_files(root: Path = REPO_ROOT) -> list[str]:
    out = subprocess.check_output(["git", "ls-files", "-z"], cwd=root)
    return [os.fsdecode(path) for path in out.split(b"\0") if path]


@pytest.fixture
def credential_pattern(monkeypatch: pytest.MonkeyPatch) -> re.Pattern[bytes]:
    monkeypatch.syspath_prepend(str(REPO_ROOT))
    from scripts.check_release_artifacts import CREDENTIAL

    return CREDENTIAL


def test_public_tree_contains_no_research_identifiers_or_training_entrypoints() -> None:
    hits = []
    forbidden = tuple(name.encode() for name in _PRIVATE_REPO_NAMES)
    for rel in _git_tracked_files():
        path = REPO_ROOT / rel
        if rel.startswith("mlx/") and path.name.startswith(("train_", "distill_", "harvest_")):
            hits.append(rel)
        if any(name in rel.lower() for name in _PRIVATE_REPO_NAMES):
            hits.append(rel)
        if path.is_symlink() or not path.is_file():
            continue
        with path.open("rb") as stream:
            tail = b""
            while chunk := stream.read(1024 * 1024):
                data = tail + chunk.lower()
                if any(name in data for name in forbidden):
                    hits.append(rel)
                    break
                tail = data[-64:]
    assert not hits, f"Review these paths before publishing: {hits}"


def test_no_sealed_600_data_or_large_safetensors_tracked() -> None:
    bad_sealed: list[str] = []
    bad_weights: list[str] = []
    for rel in _git_tracked_files():
        lower = rel.lower()
        if "sealed_600" in lower and (
            "prompt" in lower or "target" in lower or lower.endswith(".jsonl")
        ):
            bad_sealed.append(rel)
        path = REPO_ROOT / rel
        if (
            path.suffix == ".safetensors"
            and path.is_file()
            and path.stat().st_size > _MAX_TRACKED_SAFETENSORS_BYTES
        ):
            bad_weights.append(f"{rel} ({path.stat().st_size} bytes)")
    assert not bad_sealed, f"Tracked sealed_600 prompt/target files found: {bad_sealed}"
    assert not bad_weights, f"Tracked .safetensors files > 5 MB found: {bad_weights}"


def _credential_hits(root: Path, pattern: re.Pattern[bytes]) -> list[str]:
    hits: list[str] = []
    for rel in _git_tracked_files(root):
        path = root / rel
        if path.is_symlink() or not path.is_file() or path.stat().st_size > 10 * 1024 * 1024:
            continue
        try:
            contents = path.read_bytes()
        except OSError:
            continue
        if pattern.search(contents):
            hits.append(rel)
    return hits


def test_no_hardcoded_credentials_in_tracked_text_files(
    credential_pattern: re.Pattern[bytes],
) -> None:
    hits = _credential_hits(REPO_ROOT, credential_pattern)
    assert not hits, f"Potential hardcoded credentials found in: {hits}"


def test_credential_check_reads_quoted_git_paths(
    tmp_path: Path, credential_pattern: re.Pattern[bytes]
) -> None:
    name = "café\nnotes.txt"
    (tmp_path / name).write_text("ghp" + "_" + "a" * 24, encoding="utf-8")
    subprocess.run(["git", "init", "-q"], cwd=tmp_path, check=True)
    subprocess.run(["git", "add", "--", name], cwd=tmp_path, check=True)

    assert _credential_hits(tmp_path, credential_pattern) == [name]
