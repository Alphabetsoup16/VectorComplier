---
name: vc-maintain
description: Implement, audit or test VectorCompiler Rust, Python, CLI, MCP or CI changes and review PRs. Use for code changes and regressions.
---

For model or verifier changes, test a known program through each affected layer. Report the first failing stage and keep independent behavior checks separate from type checks and bounded proofs.

Read the root AGENTS.md first. Check the remote, branch, open PRs and worktrees. Start from current main in an isolated worktree. Leave other agents’ jobs, caches and edits alone.

1. Use crates/README.md to locate the owner. Reproduce the behavior with a focused test before changing the implementation. For parser and lowering changes use proptest for invariants and save a minimal regression case. Compare CLI, MCP and SDK behavior on the same inputs, including a rejection.
2. Run the affected crate with `cargo nextest run --locked -p <crate>` or `cargo test --locked -p <crate>`. Nextest omits doctests. Run `cargo test --locked --doc -p <crate>` where applicable. Use `cargo mutants --in-diff <patch>` for a focused test-quality question in a disposable checkout. Review survivors and timeouts separately.
3. For runtime work build `cargo build --release --locked --bin manifold --bin vectorc`. Export MANIFOLD_BIN and VECTORC_BIN as absolute paths to that build before SDK tests. Run `python3 scripts/dev.py smoke`. When touching vc-py, check its standalone manifest, lockfile and actual loaded module path. Compare native and subprocess results.
4. Use docs/DEVELOPMENT.md for the local gate. Run `./scripts/dev.py check --changed` with a fresh origin/main, or `--full` when uncertain. For CI scope changes test mixed paths, renames and missing history with scripts/test_ci_scope.py. Keep the required job names stable.

Before an authorized merge, verify the tested SHA and required checks. Every fourth PR review the combined changes for regressions, duplicate paths and unnecessary dependencies. Confirm the merged tree and remove only your own disposable work. Report skips explicitly.
