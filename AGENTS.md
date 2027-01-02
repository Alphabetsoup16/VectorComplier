# Working on VectorCompiler

Keep the [project goal](docs/ROADMAP.md) clear in the README and Pages. When describing a result, say who produced the program, what the compiler supplied, which properties were checked and what ran. Label prepared demos, generated source and assisted runs separately from direct model results.

Start with [CONTRIBUTING.md](CONTRIBUTING.md) and [the development guide](docs/DEVELOPMENT.md).
**[Reuse first](docs/ARCHITECTURE.md#reuse-first).** Find the existing owner and closest test. For a new mechanism, check maintained upstream options first. Prefer extending one path or using a thin adapter. In the PR, name the gap, the alternative considered and the check that justifies the choice. Include what can be retired. Train only for demonstrated errors in learned decisions. Every fourth PR, review the combined changes for duplicate paths, regressions and dependencies that can be removed.

| Change | Where it belongs |
| --- | --- |
| Compiler, verification, runtime or command behavior | [Crate ownership and tests](crates/README.md) |
| Python API and interoperability | [Python SDK source and tests](sdk/python/README.md#source-and-tests) |
| Model tooling | [MLX and evaluation tooling](mlx/README.md) |
| Reproducible evaluation | [Benchmark suites and evidence](benchmarks/README.md), [versioned schemas](schemas/README.md) |
| User walkthroughs and maintenance | [Examples](examples/README.md), [guides](docs/), [maintenance scripts](scripts/README.md) |

For adjacent tooling see [models](models/README.md), [fuzz targets](fuzz/README.md), [release packaging](packaging/README.md) and [agent guides](skills/README.md).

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

## Recurring work

Use the matching skill from the repository root. Read the linked file directly if your agent lacks skill discovery.

- [vectorcompiler](skills/vectorcompiler/SKILL.md) — Run Manifold or inspect CLI and MCP contracts.
- [vc-maintain](.agents/skills/vc-maintain/SKILL.md) — Change code, run tests or audit a PR.
- [vc-site](.agents/skills/vc-site/SKILL.md) — Update public examples, design or performance claims.
- [vc-release](.agents/skills/vc-release/SKILL.md) — Check release readiness or reconcile distribution channels.

When a workflow changes, update its skill alongside the owning guide. Keep commands reproducible and retest them in an isolated checkout.
