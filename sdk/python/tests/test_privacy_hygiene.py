"""Repository privacy and hygiene guards for public commits."""

from __future__ import annotations

import re
import subprocess
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[3]
_PRIVATE_REPO_NAMES = (
    "vectorcompiler-v13",
    "vectorcompiler-data-v13",
)
_HF_TOKEN_PATTERN = re.compile("hf" + "_" + r"[A-Za-z0-9]{20,}")
_MAX_TRACKED_SAFETENSORS_BYTES = 5 * 1024 * 1024


def _git_tracked_files() -> list[str]:
    out = subprocess.check_output(
        ["git", "ls-files"],
        cwd=REPO_ROOT,
        text=True,
    )
    return [line for line in out.splitlines() if line]


def test_no_private_hf_repo_names_in_public_docs() -> None:
    targets = [REPO_ROOT / "README.md", *sorted((REPO_ROOT / "docs").glob("*.md"))]
    hits: list[str] = []
    for path in targets:
        if not path.is_file():
            continue
        text = path.read_text(encoding="utf-8", errors="ignore")
        for name in _PRIVATE_REPO_NAMES:
            if name in text:
                hits.append(f"{path.relative_to(REPO_ROOT)}: {name}")
    assert not hits, f"Private HF repo reference(s) found in public docs: {hits}"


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


def test_no_hardcoded_hf_tokens_in_tracked_text_files() -> None:
    self_rel = Path(__file__).resolve().relative_to(REPO_ROOT).as_posix()
    hits: list[str] = []
    for rel in _git_tracked_files():
        if rel == self_rel:
            continue
        path = REPO_ROOT / rel
        if not path.is_file() or path.stat().st_size > 10 * 1024 * 1024:
            continue
        try:
            text = path.read_text(encoding="utf-8")
        except (UnicodeDecodeError, OSError):
            continue
        if _HF_TOKEN_PATTERN.search(text):
            hits.append(rel)
    assert not hits, f"Potential hardcoded HF token(s) found in: {hits}"
