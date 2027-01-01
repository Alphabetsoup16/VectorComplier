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

## Local verification

- For SDK runs, explicit binary paths take priority over `MANIFOLD_BIN` and `VECTORC_BIN`. Set both variables to test a particular build.
- In accelerator batches the IR export is the default. An explicit missing export fails the request without counting as a Wasm trap. Integer arguments must fit the signed type. Bare integer arguments are i32.
- `manifold run` returns finite floating-point values as JSON numbers and preserves signed zero. NaN and infinities return an execution error with the result's IEEE-754 bits. In a batch with `continue_on_error`, the affected row reports the error and the other rows still run.
- Workspace tests keep benchmark summaries in memory. To regenerate the four integration reports, set `VC_BENCH_REPORT_DIR` to an absolute output directory when running `cargo test --locked -p vc-manifold --test module_plan --test safety_certs --test simd_gpu --test wasi_apps`. Review them before replacing published results, especially hardware-specific measurements.

## Standard Verification Commands

```bash
# Single zero-dependency Python task runner (replaces Make)
./scripts/dev.py check --site     # public demo (Python + Node 20+)
./scripts/dev.py check --changed  # compare with origin/main, including uncommitted files
./scripts/dev.py check --full     # default local suite, leaves installed binaries alone
cargo build --locked --release --target-dir target --bin manifold --bin vectorc
./scripts/dev.py smoke            # quick trap and memory tests with the pair above, pytest and Z3
./scripts/dev.py bump 3.0.0       # atomically bump version across Cargo/SDK/installer/docs + Cargo.lock
./scripts/dev.py sync-bin         # build release `manifold` + `vectorc` and install to ~/.local/bin
./scripts/dev.py clean --dry-run  # omit --dry-run to remove local debug and Python caches

# Fast PR gate / full preflight / 30-second end-to-end interactive demo
bash scripts/preflight-lite.sh
bash scripts/preflight.sh
bash scripts/demo.sh

# Release packaging sync (updates Homebrew SHA-256 digests & installer default version)
bash scripts/sync-packaging.sh v6.17.0
```

A version tag runs CI against the tagged commit. The release coordinator requires both Linux and Apple Silicon archives, their checksums and the tested wheel and source distribution. A branch dispatch exercises the build without publishing. An existing release must match the staged files exactly. Reuse the original artifacts when retrying. PyPI follows GitHub only when `PYPI_TRUSTED_PUBLISHER_ENABLED` is `true`.

---

### Optional Python acceleration on macOS

From the repo root, use dynamic lookup only for the Python extension.
This lets Python provide its symbols when importing the library.

```bash
cargo rustc --manifest-path crates/vc-py/Cargo.toml --target-dir target -- -C link-arg=-undefined -C link-arg=dynamic_lookup
cp target/debug/lib_vc_py.dylib sdk/python/vectorcompiler/_vc_py.so
PYTHONPATH=sdk/python python3 -m pytest sdk/python/tests/test_native_accel.py
```

The extension is optional. Remove your local copy after testing to exercise
the subprocess fallback. The basic wheel contains the model manifest and
no model weights. Build from a checkout that preserves symbolic links.

## Disk Hygiene

Inspect disk usage with [target-size.sh](../scripts/target-size.sh). Run
`bash scripts/clean.sh --dry-run` to preview removal of the entire local
`target/`, including release binaries. Both cleanup commands preserve shared
targets, symlinked directories, temporary files outside the checkout and model data.
The legacy `clean --all` flag now does the same as `clean`. Only `sync-bin`
installs the release pair into `~/.local/bin`.

---

## Choosing checks

The [workflow](../.github/workflows/ci.yml) keeps four required job names. The lint job
always runs routing tests, public site checks, release archive tests and repository
privacy tests. It selects work from the [same path rules](../scripts/ci_scope.py) as
the local runner.

| Changes in a PR | Additional Linux checks |
| --- | --- |
| Public docs, Pages or listed root Markdown only | None |
| Python files under sdk/python or mlx | Lint, schemas, security, build both CLI binaries, SDK tests, demo and native parity |
| Fuzz target sources only | Lint, schemas, security and compile every fuzz target |
| Rust, dependencies, workflows, mixed Python and fuzz, other or ambiguous changes | All of the above plus Rust formatting, Clippy, workspace tests and CLI smoke tests |

Linux runs nextest plus a separate doctest pass. Local `cargo test --workspace --locked`
remains supported. The standalone Python extension has its own lockfile. Refresh
it alongside the workspace lock when package versions or dependencies change.
The parity check loads the exact extension built in that job.

Docs may accompany a focused change. Renames check both paths. A missing diff runs
the full suite. Keep the workflow trigger unfiltered so each required check reports.
The fuzz cache tracks the separate fuzz workspace. Building the targets checks that
they compile. It does not run a fuzz campaign.

On main, reuse expensive PR checks only when the latest CI run succeeded and identifies the
same merged PR, head, base and Git tree. The PR run title records GitHub’s test
merge SHA. Missing evidence or API errors keep the normal checks for those paths.
Security still runs on code changes. Weekly Monday runs, v* tags and manual runs
select all Linux checks. Manual runs also test macOS. The release workflows
independently require the repository privacy tests for the release commit and
validate each [release archive](../packaging/README.md) before upload.

For local checks, fetch origin/main first. The changed and full modes use the existing
developer tools, including pytest. The site mode needs no Python packages. The local
full suite builds release binaries and runs the isolation and host-path checks.
CI owns the separate security and nightly fuzz jobs. A local fuzz-only change needs
nightly and cargo-fuzz. Use full mode if local history is stale.

Formula-only changes run a Ruby syntax check alongside the lightweight repository checks.
Full CI checks the locked Rust workspace at its minimum supported compiler.
Full and Python changes test the minimum Python version with an installed SDK,
then run CPU-only model contracts offline. A skipped contract fails that job.

Monday and manual branch runs also collect advisory workspace coverage and
sample mutations on Rust lines changed in the past week. Check the seven-day
`test-quality` artifact for missed mutations. A time limit can leave mutations
untested. Reproduce a focused run with `git diff origin/main...HEAD > /tmp/vc.diff`
and `cargo mutants --in-diff /tmp/vc.diff --cargo-arg=--locked`.
