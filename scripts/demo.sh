#!/usr/bin/env bash
set -euo pipefail

# End-to-end 30-second interactive VectorCompiler (`manifold`) demo:
#   1. Synthesize a typed Wasm kernel from I/O examples (`manifold synth`)
#   2. Formally prove full-domain equivalence against a spec via Z3 (`manifold verify`)
#   3. Superoptimize via `egg` + 16-probe behavioral firewall + sign an Ed25519 DSSE receipt (`manifold superopt`)
#   4. Verify the signed DSSE receipt offline (`manifold verify --receipt ...`)
#   5. Execute the verified Wasm module in Wasmtime (`manifold run`)

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
MANIFOLD="${MANIFOLD_BIN:-${ROOT}/target/release/manifold}"
if [ ! -x "$MANIFOLD" ]; then
  MANIFOLD="$(command -v manifold || true)"
fi
if [ -z "$MANIFOLD" ] || [ ! -x "$MANIFOLD" ]; then
  echo "error: manifold binary not found; build with \`cargo build --release --locked --bin manifold\`" >&2
  exit 1
fi

WORK="$(mktemp -d "${TMPDIR:-/tmp}/vc-demo-XXXXXX")"
trap 'rm -rf "$WORK"' EXIT

printf '================================================================\n'
printf 'VectorCompiler Interactive Demo (%s)\n' "$("$MANIFOLD" --version)"
printf '================================================================\n'

# Deterministic demo Ed25519 signing seed (`22` * 32) and derived public key
SK_FILE="${WORK}/demo.key"
printf '%s\n' "2222222222222222222222222222222222222222222222222222222222222222" > "$SK_FILE"
PK_HEX="a09aa5f47a6759802ff955f8dc2d2a14a5c99d23be97f864127ff9383455a4f0"

cat > "${WORK}/spec.vcir" <<'EOF'
{
  "program_ir_version": 2,
  "export_name": "run",
  "func": {
    "sig": { "params": ["i32", "i32"], "results": ["i32"] },
    "locals": [],
    "body": [
      { "op": "local_get", "index": 0 },
      { "op": "i32_const", "value": 0 },
      { "op": "i32_xor" },
      { "op": "i32_const", "value": 1 },
      { "op": "i32_shl" },
      { "op": "local_get", "index": 1 },
      { "op": "i32_const", "value": 0 },
      { "op": "i32_add" },
      { "op": "i32_add" },
      { "op": "return" }
    ]
  }
}
EOF

printf '\n[1/5] Synthesizing kernel f(x, y) = 2*x + y from I/O examples (no AST hints)...\n'
"$MANIFOLD" synth \
  --io "0,0->0; 1,2->4; -3,5->-1; 10,-4->16; 7,1->15" \
  --out "${WORK}/synth.vcir" \
  --decompile rust \
  --json > "${WORK}/synth.json"
python3 - <<PY
import json
d = json.loads(open("${WORK}/synth.json").read())
body = d.get("module", {}).get("func", {}).get("body", [])
print("  strategy:", d.get("link_strategy"), "| ir_instrs:", len(body), "| rust:", d.get("decompiled", "").replace("\n", " "))
assert d.get("ok") is True
PY

printf '\n[2/5] Proving full-domain 32-bit Z3 equivalence against bloated spec...\n'
"$MANIFOLD" verify \
  --spec-ir "${WORK}/spec.vcir" \
  --cand-ir "${WORK}/synth.vcir" \
  --solver z3 \
  --json > "${WORK}/verify.json"
python3 - <<PY
import json
d = json.loads(open("${WORK}/verify.json").read())
print("  equivalent:", d.get("equivalent"), "| solver:", d.get("solver"))
assert d.get("equivalent") is True
PY

printf '\n[3/5] Superoptimizing bloated spec + 16-probe behavioral firewall + DSSE Ed25519 signing...\n'
"$MANIFOLD" superopt \
  -i "${WORK}/spec.vcir" \
  --output-wasm "${WORK}/opt.wasm" \
  --receipt-out "${WORK}/opt.vcreceipt.json" \
  --signing-key-file "$SK_FILE" \
  --prove true \
  --solver z3 \
  --json > "${WORK}/superopt.json"
python3 - <<PY
import json
d = json.loads(open("${WORK}/superopt.json").read())
fw = d.get("firewall", {})
print(
    f"  instrs: {d.get('orig_instrs')} -> {d.get('opt_instrs')} | "
    f"firewall: {fw.get('probes_agreed')}/{fw.get('probes_run')} agreed, passed={fw.get('passed')} | "
    f"z3={d.get('formal_equivalent')}"
)
assert d.get("formal_equivalent") is True and fw.get("passed") is True
PY

printf '\n[4/5] Verifying signed DSSEv1 Ed25519 proof receipt offline...\n'
"$MANIFOLD" verify \
  --receipt "${WORK}/opt.vcreceipt.json" \
  --wasm "${WORK}/opt.wasm" \
  --public-key "$PK_HEX" \
  --json > "${WORK}/receipt_verify.json"
python3 - <<PY
import json
d = json.loads(open("${WORK}/receipt_verify.json").read())
print("  receipt ok:", d.get("ok"), "| scheme:", d.get("signature_scheme"))
assert d.get("ok") is True and d.get("signature_scheme") == "dsse-ed25519"
PY

printf '\n[5/5] Executing compiled Wasm module in Wasmtime sandbox (f(20, 2) == 42)...\n'
"$MANIFOLD" run \
  --wasm "${WORK}/opt.wasm" \
  -a 20,2 \
  --expect 42 \
  --json > "${WORK}/run.json"
python3 - <<PY
import json
d = json.loads(open("${WORK}/run.json").read())
print("  wasmtime result:", d.get("result_i32"), "| matched_expect:", d.get("matched_expect"), "| fuel_used:", d.get("fuel_used"))
assert d.get("ok") is True and d.get("result_i32") == 42 and d.get("matched_expect") is True
PY

printf '\nDemo complete: all 5 stages succeeded.\n'
