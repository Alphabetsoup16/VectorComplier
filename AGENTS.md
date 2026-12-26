# Working on VectorCompiler

Start with [CONTRIBUTING.md](CONTRIBUTING.md) and [the development guide](docs/DEVELOPMENT.md).
Find an existing implementation and its closest test before adding a new entry point.

| Change | Where it belongs |
| --- | --- |
| Compiler, verification, runtime or command behavior | Owning crate in `crates/` and its tests |
| Python API and interoperability | `sdk/python/vectorcompiler/` with regressions in `sdk/python/tests/` |
| Model tooling | `mlx/` with optional dependencies kept out of the base SDK |
| Reproducible evaluation | `benchmarks/` for public suites and evidence, `schemas/` for formats |
| User walkthroughs and maintenance | `examples/` and `docs/` for users, `scripts/` for reusable commands |

Keep the SDK importable without optional dependencies. Every top-level Python module in
the package ships. Review wheel contents when changing the package layout.

Use synthetic fixtures. Keep credentials, local paths, raw runs, weights and held
answers out of changes. Distinguish sampled checks from proofs. Give the exact suite,
mode and denominator for performance claims.

Start with `./scripts/dev.py check --changed` against a fresh origin/main. Use
`--full` if unsure. Keep [CI routing](scripts/ci_scope.py) conservative and cover
new shortcuts in [routing tests](scripts/test_ci_scope.py).

For runtime changes build both release binaries and run
`./scripts/dev.py smoke`. Record checks and skips in the PR. Preview cleanup with
`./scripts/dev.py clean --dry-run` and leave shared caches and active jobs alone.

For README, Pages, demo or preview changes, follow [DESIGN.md](docs/DESIGN.md) and [the public site guide](docs/SITE.md)
and run `./scripts/dev.py check --site`. Keep prepared examples distinct from model results.
