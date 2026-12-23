"""Release & model-card hygiene guards preventing Quick Start / alias provenance drift."""

from __future__ import annotations

import re
from pathlib import Path

from vectorcompiler.auto import MODEL_ALIASES

REPO_ROOT = Path(__file__).resolve().parents[3]
SDK_README = REPO_ROOT / "sdk" / "python" / "README.md"
AUTO_PY = REPO_ROOT / "sdk" / "python" / "vectorcompiler" / "auto.py"

HEX40_RE = re.compile(r"^[0-9a-f]{40}$")
HEX64_RE = re.compile(r"^[0-9a-f]{64}$")


def test_all_aliases_pin_revision_and_head_digest() -> None:
    assert MODEL_ALIASES
    for alias, spec in MODEL_ALIASES.items():
        assert HEX40_RE.fullmatch(str(spec.get("hf_revision") or "")), alias
        assert HEX64_RE.fullmatch(str(spec.get("head_sha256") or "")), alias


def test_sdk_readme_separates_pinned_neural_v94_from_rust_manifold_quickstart() -> None:
    text = SDK_README.read_text(encoding="utf-8")
    v94_rev = MODEL_ALIASES["manifold-exec-14b-v5"]["hf_revision"]
    v94_sha = MODEL_ALIASES["manifold-exec-14b-v5"]["head_sha256"]
    assert v94_rev in text
    assert v94_sha in text
    assert "rust_manifold_mcp" in text
    assert "out.provenance" in text
    assert "require_neural_head" in text


def test_sdk_public_files_have_no_private_repo_or_host_paths() -> None:
    for path in (SDK_README, AUTO_PY):
        raw = path.read_text(encoding="utf-8")
        assert ("vectorcompiler" + "-v13") not in raw, f"private repo leak in {path}"
        assert ("vectorcompiler" + "-data-v13") not in raw, f"private dataset leak in {path}"
        host_prefix = "/" + "Users/"
        assert host_prefix not in raw, f"host path leak in {path}"
