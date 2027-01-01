#!/bin/sh
set -eu

# VectorCompiler Manifold installer (`manifold` + `vectorc`).
# Downloads release tarballs from GitHub Releases and verifies SHA-256 digests before installing.
# Overrides:
#   MANIFOLD_VERSION     (default: latest GitHub release tag, fallback 6.17.0)
#   MANIFOLD_INSTALL_DIR (default: "$HOME/.local/bin")
#   MANIFOLD_BASE_URL    (default: "https://github.com/Alphabetsoup16/VectorComplier/releases")

DEFAULT_VERSION="6.17.0"
REPO_API="https://api.github.com/repos/Alphabetsoup16/VectorComplier/releases/latest"
BASE_URL="${MANIFOLD_BASE_URL:-https://github.com/Alphabetsoup16/VectorComplier/releases}"
INSTALL_DIR="${MANIFOLD_INSTALL_DIR:-$HOME/.local/bin}"

need_cmd() {
    if ! command -v "$1" >/dev/null 2>&1; then
        echo "error: required command '$1' not found" >&2
        exit 1
    fi
}

need_cmd curl
need_cmd tar

OS=$(uname -s)
ARCH=$(uname -m)
case "$OS/$ARCH" in
    Darwin/arm64|Darwin/aarch64)
        TARGET="aarch64-apple-darwin"
        ;;
    Linux/x86_64|Linux/amd64)
        TARGET="x86_64-unknown-linux-gnu"
        ;;
    *)
        echo "error: no prebuilt release binary for $OS/$ARCH" >&2
        echo "build from source instead: cargo build --release --locked -p vc-manifold -p vc-cli" >&2
        exit 1
        ;;
esac

sha256_file() {
    if command -v shasum >/dev/null 2>&1; then
        shasum -a 256 "$1" | awk '{print $1}'
    elif command -v sha256sum >/dev/null 2>&1; then
        sha256sum "$1" | awk '{print $1}'
    else
        echo "error: neither shasum nor sha256sum is available" >&2
        exit 1
    fi
}

VERSION="${MANIFOLD_VERSION:-}"
if [ -z "$VERSION" ]; then
    TAG_JSON=$(curl -fsSL "$REPO_API" 2>/dev/null || true)
    VERSION=$(printf '%s' "$TAG_JSON" | sed -n 's/.*"tag_name"[[:space:]]*:[[:space:]]*"v\([^"]*\)".*/\1/p' | head -n 1 || true)
    if [ -z "$VERSION" ]; then
        VERSION="$DEFAULT_VERSION"
    fi
fi
VERSION="${VERSION#v}"

STAGE="manifold-v${VERSION}-${TARGET}"
TAR_NAME="${STAGE}.tar.gz"
SHA_NAME="${TAR_NAME}.sha256"
BASE_TRIM="${BASE_URL%/}"
TAR_URL="${BASE_TRIM}/download/v${VERSION}/${TAR_NAME}"
SHA_URL="${BASE_TRIM}/download/v${VERSION}/${SHA_NAME}"

TMPDIR=$(mktemp -d)
trap 'rm -rf "$TMPDIR"' EXIT INT TERM

echo "Downloading ${TAR_NAME}..."
curl -fsSL "$SHA_URL" -o "${TMPDIR}/${SHA_NAME}"
curl -fsSL "$TAR_URL" -o "${TMPDIR}/${TAR_NAME}"

EXPECTED_SHA=$(awk 'NR==1 {print tolower($1)}' "${TMPDIR}/${SHA_NAME}")
ACTUAL_SHA=$(sha256_file "${TMPDIR}/${TAR_NAME}" | tr '[:upper:]' '[:lower:]')
if [ -z "$EXPECTED_SHA" ] || [ "${#EXPECTED_SHA}" -ne 64 ]; then
    echo "error: invalid SHA-256 digest payload from ${SHA_URL}" >&2
    exit 1
fi
if [ "$ACTUAL_SHA" != "$EXPECTED_SHA" ]; then
    echo "error: SHA-256 mismatch for ${TAR_NAME} (expected ${EXPECTED_SHA}, got ${ACTUAL_SHA})" >&2
    exit 1
fi

tar -xzf "${TMPDIR}/${TAR_NAME}" -C "$TMPDIR"
mkdir -p "$INSTALL_DIR"
cp "${TMPDIR}/${STAGE}/manifold" "${INSTALL_DIR}/manifold"
chmod 755 "${INSTALL_DIR}/manifold"
if [ -f "${TMPDIR}/${STAGE}/vectorc" ]; then
    cp "${TMPDIR}/${STAGE}/vectorc" "${INSTALL_DIR}/vectorc"
    chmod 755 "${INSTALL_DIR}/vectorc"
fi

echo "Verified SHA-256: ${ACTUAL_SHA}"
echo "Installed to ${INSTALL_DIR}:"
"${INSTALL_DIR}/manifold" --version
if [ -x "${INSTALL_DIR}/vectorc" ]; then
    "${INSTALL_DIR}/vectorc" --version
fi

case ":${PATH}:" in
    *":${INSTALL_DIR}:"*) ;;
    *)
        echo "Add ${INSTALL_DIR} to your PATH, e.g.: export PATH=\"${INSTALL_DIR}:\$PATH\""
        ;;
esac
