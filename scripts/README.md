# Scripts

Run these checkout helpers from the repository root. The [development guide](../docs/DEVELOPMENT.md) covers setup and which checks CI runs.

```bash
./scripts/dev.py check --changed
./scripts/dev.py check --site
cargo build --locked --release --target-dir target --bin manifold --bin vectorc
./scripts/dev.py smoke
./scripts/dev.py clean --dry-run
```

| Area | Entry points |
| --- | --- |
| Local checks and toolchain setup | [`dev.py`](dev.py), [`bootstrap-dev.sh`](bootstrap-dev.sh), [`preflight-lite.sh`](preflight-lite.sh) and [`preflight.sh`](preflight.sh) |
| CI path routing and site checks | [`ci_scope.py`](ci_scope.py), [routing tests](test_ci_scope.py) and [`check_site.mjs`](check_site.mjs) |
| Schema and dataset checks | [`validate-schemas.sh`](validate-schemas.sh) and [`verify-dataset-manifest.sh`](verify-dataset-manifest.sh) |
| End-to-end demos | [`demo.sh`](demo.sh) and [`demo_wasmtime.py`](demo_wasmtime.py) |
| Release installation and digest updates | [`install.sh`](install.sh), [`sync-packaging.sh`](sync-packaging.sh) and the [packaging guide](../packaging/README.md) |
| Local binary selection and disk use | [`vectorc-prefix.sh`](vectorc-prefix.sh), [`target-size.sh`](target-size.sh) and [`clean.sh`](clean.sh) |
