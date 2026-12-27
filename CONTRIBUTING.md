# Contributing

Start with the [repository map](AGENTS.md) and [crate ownership guide](crates/README.md) to find the implementation and its tests. The [development scripts](scripts/README.md), [Python SDK](sdk/python/README.md#source-and-tests), [MLX tooling](mlx/README.md), [benchmarks](benchmarks/README.md) and [schemas](schemas/README.md) have focused commands.

## Contributor tiers

### Tier A — Rust changes (most PRs)

```bash
bash scripts/bootstrap-dev.sh    # optional: verify rustup channel
bash scripts/preflight-lite.sh              # fmt, clippy, tests, smokes (~few minutes)
```

If `cargo test` reports an MSRV mismatch, check `rustup show` for a **directory override** older than `rust-toolchain.toml` and run `rustup override unset`, or use `source scripts/vectorc-prefix.sh` before `cargo run`.

### Tier B — Extended checks for training, evaluation and releases

```bash
bash scripts/preflight.sh
```

Full preflight also needs `cargo-audit`, `cargo-deny`, and `pip install check-jsonschema` + `jq` for schemas.

## Before you open a PR

Run the checks for your change in the [development guide](docs/DEVELOPMENT.md#choosing-checks). Use Tier A for Rust changes and Tier B when preparing a release or a larger training or evaluation run.

## Pull requests

- Keep changes within the owning layer. See the [architecture guide](docs/ARCHITECTURE.md).
- Update docs and JSON schemas when you change contracts (`z`, Program IR, manifests).
- Add or extend tests for behavior you change.

## Benchmark reports and examples

Use the [benchmark map](benchmarks/README.md) to find the suite and the [public roadmap](docs/ROADMAP.md) for project context. A useful report includes the revision, model, hardware, command, expected output and actual result. Use small synthetic examples. For benchmark claims, link the result file and include the task count, candidate budget and scoring method.

Issues and pull requests are public. Omit credentials, personal data, raw logs, unpublished weights and evaluation answers. Follow the [security policy](.github/SECURITY.md) for vulnerabilities.

Install `vectorc` for external repos:

```bash
cargo install --path crates/vc-cli --locked
```

## License

By contributing, you agree that your contributions are licensed under the [Apache License, Version 2.0](LICENSE).

## Release checks

Run `python -m pytest sdk/python/tests/test_privacy_hygiene.py sdk/python/tests/test_report_upload.py sdk/python/tests/test_release_card_hygiene.py` before submitting changes to evaluators or checkpoint metadata. Keep the SDK and MLX source directories on the Python path when running the suite.

The release workflows check that a version tag points to a commit in the history of main. The Python package version must match the tag without its leading `v`. A manual build on a branch cannot publish a package. Keep Actions pinned to reviewed commit hashes and update the version comments when upgrading.
