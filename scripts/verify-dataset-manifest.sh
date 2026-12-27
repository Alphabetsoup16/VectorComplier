#!/usr/bin/env bash
# Verify SHA-256 of every artifact listed in a dataset manifest JSON (see schemas/dataset_manifest_v1.schema.json).
# Usage:
#   bash scripts/verify-dataset-manifest.sh DATASET_ROOT MANIFEST.json
# Examples:
#   bash scripts/verify-dataset-manifest.sh benchmarks benchmarks/datasets/fixture_slice_v0/manifest.json
#   bash scripts/verify-dataset-manifest.sh benchmarks benchmarks/examples/dataset_manifest.example.json
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT"

if [[ "${1:-}" == "" || "${2:-}" == "" ]]; then
  echo "usage: $0 DATASET_ROOT MANIFEST.json" >&2
  exit 2
fi

DATASET_ROOT="$(cd "$1" && pwd)"
MANIFEST="$(python3 -c "import os,sys; print(os.path.realpath(sys.argv[1]))" "$2")"

python3 - "$DATASET_ROOT" "$MANIFEST" <<'PY'
import hashlib
import json
from pathlib import Path
import sys

root = Path(sys.argv[1])
artifacts = json.loads(Path(sys.argv[2]).read_text(encoding="utf-8"))["artifacts"]
if not isinstance(artifacts, list) or not artifacts:
    sys.exit("Expected a non-empty artifacts list")
for item in artifacts:
    rel = item["relative_path"]
    path = (root / rel).resolve()
    if Path(rel).is_absolute() or not path.is_relative_to(root) or not path.is_file():
        sys.exit(f"Invalid artifact: {rel}")
    digest = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            digest.update(chunk)
    if digest.hexdigest() != item["sha256"]:
        sys.exit(f"MISMATCH: {rel}")
    print(f"    OK {rel}")
print("Dataset manifest checksum verification OK.")
PY
