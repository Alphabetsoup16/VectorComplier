#!/usr/bin/env bash
# Fast PR gate: fmt, clippy, tests, schemas, dataset checksums. No audit/deny/scoreboards.
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT"
# shellcheck source=vectorc-prefix.sh
source "$ROOT/scripts/vectorc-prefix.sh"

echo "==> cargo fmt --check"
cargo fmt --all --check

echo "==> cargo clippy"
cargo clippy --workspace --all-targets --locked -- -D warnings

echo "==> cargo test --workspace"
cargo test --workspace --locked

if command -v check-jsonschema >/dev/null 2>&1 && command -v jq >/dev/null 2>&1; then
  echo "==> JSON schemas"
  bash scripts/validate-schemas.sh
else
  echo "==> skipping validate-schemas (install: pip install check-jsonschema, apt/brew jq)"
fi

echo "==> public dataset fixtures"
for manifest in benchmarks/datasets/fixture_slice_v0/manifest.json benchmarks/examples/dataset_manifest.example.json; do
  bash scripts/verify-dataset-manifest.sh benchmarks "$manifest"
done
invalid=$(mktemp)
trap 'rm -f "$invalid"' EXIT
printf '{' > "$invalid"
if bash scripts/verify-dataset-manifest.sh benchmarks "$invalid" 2>/dev/null; then
  echo "Invalid manifest was accepted" >&2
  exit 1
fi

echo "==> vectorc check + eval smoke"
$VECTORC check -i benchmarks/programs/add.vcir -m benchmarks/manifests/add.json --json >/dev/null
$VECTORC eval -i benchmarks/programs/add.vcir \
  --suite benchmarks/vectorbench_v0/suite.json \
  --task add_i32 --json >/dev/null

echo "==> check public execution score"
$VECTORC eval -i benchmarks/programs/mul.vcir \
  --suite benchmarks/vectorbench_v0/suite.json --task mul_i32 --json |
  python3 -c 'import json, sys; r = json.load(sys.stdin); sys.exit(not (r["ok"] and r["metrics"]["execute_rate"] == 1))'

echo "preflight-lite: OK"
