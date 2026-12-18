# Development & CI

## Toolchains

1. **Rust `1.100.1` (`1.97+` MSRV)** (pinned in [`rust-toolchain.toml`](../rust-toolchain.toml) with `rustfmt` and `clippy`):
   ```bash
   bash scripts/bootstrap-dev.sh
   ```
2. **Python 3.10–3.14 + Apple Silicon MLX** (for `mlx/` dataset generation, GPU training, and CEM search; Python 3.13 recommended because Python 3.15 does not yet have prebuilt `mlx` PyPI wheels):
   ```bash
   python3.13 -m venv mlx/.venv
   mlx/.venv/bin/pip install -r mlx/requirements.txt
   ```

---

## Standard Verification Commands

```bash
# Formatting, lints, and full Rust test suite (matches CI)
cargo fmt --all --check
cargo clippy --workspace --all-targets --locked -- -D warnings
cargo test --workspace --locked

# Fast PR gate / full preflight / 30-second end-to-end interactive demo
make preflight-lite
make preflight
bash scripts/demo.sh

# Release packaging sync (updates Homebrew SHA-256 digests & installer default version)
bash scripts/sync-packaging.sh v2.3.0

# JSON Schema validation (requires jq + check-jsonschema)
./scripts/validate-schemas.sh
```

> **PyPI Publishing Note:** `.github/workflows/publish-pypi.yml` always builds, `twine`-checks, import-tests the Python wheel in an isolated venv, and attaches `sdist`/`wheel` assets on tag releases; OIDC upload to `pypi.org` runs when the repository variable `PYPI_TRUSTED_PUBLISHER_ENABLED` is set to `'true'`.

---

## Disk Hygiene

Wasmtime + Cranelift debug artifacts typically use ~0.5–1.5 GiB in `target/`. Use [`scripts/target-size.sh`](../scripts/target-size.sh) and [`scripts/clean.sh`](../scripts/clean.sh) (or set `CARGO_TARGET_DIR` to an external cache path).

---

## CI Jobs ([`.github/workflows/ci.yml`](../.github/workflows/ci.yml))

| Job | Checks |
|---|---|
| `rust-and-sdk` (`ubuntu-latest`) + manual `rust-macos` | `cargo fmt`, `cargo clippy -D warnings`, `cargo test --workspace --locked`, single release build (`manifold`, `vectorc`), `benchmarks/manifests/*.json`, VectorBench v0 + v1 `eval`, `training_slice_v0`, `golden`/`safetensors` parity, `pytest`, `demo.sh` |
| `lint-and-schema` | `ruff format --check`, `ruff check`, `mypy sdk/python/vectorcompiler`, `scripts/validate-schemas.sh`, dataset manifest checksums |
| `security` | `cargo audit` + `cargo deny check licenses bans` |
| `fuzz-build` | `cargo fuzz build vc_ir_parse_validate` on nightly |
