# Scripts

Operator, verification, and release helpers for VectorCompiler.

## Quick Commands

```bash
./scripts/dev.py check            # full local checks, leaves installed binaries alone
cargo build --locked --release --target-dir target --bin manifold --bin vectorc
./scripts/dev.py smoke            # quick trap and memory tests with the pair above, pytest and Z3
./scripts/dev.py bump 2.5.0      # Atomic semver bump across Rust, Python SDK, installer, docs
./scripts/dev.py clean --dry-run  # omit --dry-run to remove local debug and Python caches
bash scripts/demo.sh             # 30-second synth -> Z3 -> superopt + firewall -> DSSE -> Wasmtime demo
```

## Script Index

| Script | Purpose | Deps |
|---|---|---|
| [`dev.py`](dev.py) | Unified zero-dependency dev runner (`check`, `smoke`, `bump`, `sync-bin`, `clean`) | Python 3 stdlib |
| [`demo.sh`](demo.sh) | Interactive 5-stage end-to-end verification demo | bash + `manifold` |
| [`demo_wasmtime.py`](demo_wasmtime.py) | End-to-end verification demo: compile `.wasm` (`0` code tokens) → Z3 proof → stock `wasmtime --invoke run` | Python + `manifold` + `vectorc` + `wasmtime` |
| [`install.sh`](install.sh) | SHA-256-verified GitHub Release binary installer (`manifold` + `vectorc`) | POSIX sh + curl + tar |
| [`sync-packaging.sh`](sync-packaging.sh) | Sync Homebrew formula & installer SHA-256 digests from release assets | bash + python3 |
| [`bootstrap-dev.sh`](bootstrap-dev.sh) | Check pinned Rust toolchain and optional local dev tools | bash |
| [`preflight-lite.sh`](preflight-lite.sh) | Fast local PR gate (`fmt`, `clippy`, core tests) | Rust |
| [`preflight.sh`](preflight.sh) | Extended local gate (`vectorc bench`, audit, deny) | Rust + optional audit/deny |
| [`validate-schemas.sh`](validate-schemas.sh) | Validate `.vcir` fixtures, bench manifests, datasets, and receipts against `schemas/` | jq + `check-jsonschema` |
| [`verify-dataset-manifest.sh`](verify-dataset-manifest.sh) | Verify SHA-256 checksums of dataset manifest artifacts | bash |
| [`target-size.sh`](target-size.sh) / [`clean.sh`](clean.sh) | Cargo target size inspection & checkout-only target cleanup | bash, Python 3 |
| [`vectorc-prefix.sh`](vectorc-prefix.sh) | Helper exporting `VECTORC` using the pinned toolchain | bash |
