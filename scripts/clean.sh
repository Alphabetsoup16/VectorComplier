#!/usr/bin/env bash
# Preserve the Cargo-only cleanup entry point. Leave shared target directories alone.
set -euo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
exec python3 "$ROOT/scripts/dev.py" clean --cargo-only "$@"
