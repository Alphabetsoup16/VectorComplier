#!/usr/bin/env bash
set -euo pipefail

# Sync Homebrew formula (`packaging/homebrew/manifold.rb`) SHA-256 digests and
# installer default version (`scripts/install.sh`) from a published GitHub Release tag
# or a directory containing `.tar.gz` / `.tar.gz.sha256` release archives.

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
FORMULA="${ROOT}/packaging/homebrew/manifold.rb"
INSTALLER="${ROOT}/scripts/install.sh"
BASE_URL="${MANIFOLD_BASE_URL:-https://github.com/Alphabetsoup16/VectorComplier/releases}"

usage() {
  cat <<'EOF'
Usage: scripts/sync-packaging.sh [--local-dir DIR] [--no-installer] TAG

Examples:
  scripts/sync-packaging.sh v1.6.0
  scripts/sync-packaging.sh --local-dir dist v1.7.0
EOF
  exit 1
}

LOCAL_DIR=""
UPDATE_INSTALLER=1
TAG=""

while [ $# -gt 0 ]; do
  case "$1" in
    --local-dir)
      [ $# -ge 2 ] || usage
      LOCAL_DIR="$2"
      shift 2
      ;;
    --no-installer)
      UPDATE_INSTALLER=0
      shift
      ;;
    -h|--help)
      usage
      ;;
    *)
      TAG="$1"
      shift
      ;;
  esac
done

[ -n "$TAG" ] || usage
VER="${TAG#v}"
if ! printf '%s' "$VER" | grep -Eq '^[0-9]+\.[0-9]+\.[0-9]+([.-][0-9A-Za-z]+)*$'; then
  echo "error: invalid version tag '$TAG'" >&2
  exit 1
fi
TAG="v${VER}"

resolve_sha() {
  local target="$1"
  local stage="manifold-${TAG}-${target}"
  local sha=""
  if [ -n "$LOCAL_DIR" ]; then
    local sha_file="${LOCAL_DIR}/${stage}.tar.gz.sha256"
    local tar_file="${LOCAL_DIR}/${stage}.tar.gz"
    if [ -f "$sha_file" ]; then
      sha="$(awk '{print $1}' "$sha_file")"
    elif [ -f "$tar_file" ]; then
      if command -v sha256sum >/dev/null 2>&1; then
        sha="$(sha256sum "$tar_file" | awk '{print $1}')"
      else
        sha="$(shasum -a 256 "$tar_file" | awk '{print $1}')"
      fi
    else
      echo "error: missing ${sha_file} or ${tar_file}" >&2
      exit 1
    fi
  else
    local url="${BASE_URL%/}/download/${TAG}/${stage}.tar.gz.sha256"
    sha="$(curl -fsSL "$url" | awk '{print $1}')"
  fi

  sha="$(printf '%s' "$sha" | tr '[:upper:]' '[:lower:]')"
  if ! printf '%s' "$sha" | grep -Eq '^[0-9a-f]{64}$'; then
    echo "error: invalid SHA-256 '$sha' for target $target" >&2
    exit 1
  fi
  printf '%s' "$sha"
}

DARWIN_SHA="$(resolve_sha "aarch64-apple-darwin")"
LINUX_SHA="$(resolve_sha "x86_64-unknown-linux-gnu")"

python3 - "$FORMULA" "$INSTALLER" "$VER" "$DARWIN_SHA" "$LINUX_SHA" "$UPDATE_INSTALLER" <<'PY'
import re
import sys
from pathlib import Path

formula_path = Path(sys.argv[1])
installer_path = Path(sys.argv[2])
ver = sys.argv[3]
darwin_sha = sys.argv[4]
linux_sha = sys.argv[5]
update_installer = sys.argv[6] == "1"

rb = formula_path.read_text(encoding="utf-8")
rb, n_ver = re.subn(r'^  version ".*"$', f'  version "{ver}"', rb, count=1, flags=re.M)
assert n_ver == 1, "failed to update version in manifold.rb"

rb, n_dar = re.subn(
    r'(manifold-v#\{version\}-aarch64-apple-darwin\.tar\.gz"\n\s*sha256 ")[0-9a-fA-F]{64}(")',
    rf'\g<1>{darwin_sha}\2',
    rb,
    count=1,
)
assert n_dar == 1, "failed to update darwin sha256 in manifold.rb"

rb, n_lin = re.subn(
    r'(manifold-v#\{version\}-x86_64-unknown-linux-gnu\.tar\.gz"\n\s*sha256 ")[0-9a-fA-F]{64}(")',
    rf'\g<1>{linux_sha}\2',
    rb,
    count=1,
)
assert n_lin == 1, "failed to update linux sha256 in manifold.rb"

formula_path.write_text(rb, encoding="utf-8")

if update_installer:
    sh = installer_path.read_text(encoding="utf-8")
    sh, n_sh = re.subn(r'^DEFAULT_VERSION=".*"$', f'DEFAULT_VERSION="{ver}"', sh, count=1, flags=re.M)
    assert n_sh == 1, "failed to update DEFAULT_VERSION in install.sh"
    installer_path.write_text(sh, encoding="utf-8")
PY

echo "Synced packaging for v${VER}: darwin=${DARWIN_SHA} linux=${LINUX_SHA}"
