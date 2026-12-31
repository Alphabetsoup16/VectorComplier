"""Offline checks for CI selection. No GitHub credentials or network required."""

import subprocess
from unittest.mock import Mock

import ci_scope as ci


def test_allowlist():
    assert ci.classify(["README.md", "docs/site.css", "docs/assets/logo.svg"]) == "site"
    assert ci.classify(["docs/SITE.md", "sdk/python/tests/test_x.py", "mlx/eval.py"]) == "python"
    assert ci.classify(["fuzz/fuzz_targets/new.rs"]) == "fuzz"
    assert ci.classify(["mlx/a.py", "fuzz/fuzz_targets/new.rs"]) == "full"
    formula = "packaging/homebrew/manifold.rb"
    assert ci.classify(["packaging/README.md"]) == "site"
    assert ci.classify([formula, "packaging/README.md"]) == "packaging"
    for other in (
        "sdk/python/a.py",
        "Cargo.toml",
        "packaging/homebrew/other.rb",
        "scripts/sync-packaging.sh",
    ):
        assert ci.classify([formula, other]) == "full"
    assert ci.classify([]) == "full"
    for name in (
        "Cargo.lock",
        ".github/workflows/ci.yml",
        "unknown",
        "docs/build.rs",
        "docs/x.md\nCargo.toml",
        "fuzz/Cargo.toml",
        "scripts/dev.py",
        "sdk/python/README.md",
    ):
        assert ci.classify(["README.md", name]) == "full"


def test_real_diff(tmp_path, monkeypatch):
    monkeypatch.setattr(ci, "ROOT", tmp_path)
    ci.git("init", "-q")
    ci.git("config", "commit.gpgSign", "false")
    ci.git("config", "user.name", "Test")
    ci.git("config", "user.email", "test@example.org")
    (tmp_path / "lib.rs").write_text("example")
    ci.git("add", "lib.rs")
    ci.git("commit", "-qm", "base")
    base = ci.git("rev-parse", "HEAD").strip()
    ci.git("update-ref", "refs/remotes/origin/main", base)
    (tmp_path / "README.md").write_text("hello")
    assert ci.changed() == "site"  # untracked
    ci.git("add", "README.md")
    assert ci.changed() == "site"  # staged
    ci.git("commit", "-qm", "docs")
    assert ci.plan("pull_request", "refs/pull/1/merge", base) == "site"
    assert ci.plan("push", "refs/heads/main", "stale") == "full"
    for event, ref in [("schedule", ""), ("workflow_dispatch", ""), ("push", "refs/tags/v1")]:
        assert ci.plan(event, ref, base) == "full"
    (tmp_path / "lib.rs").write_text("changed")
    assert ci.changed() == "full"  # unstaged
    ci.git("mv", "lib.rs", "CONTRIBUTING.md")
    assert ci.changed() == "full"  # rename into an allowed path


def test_main_requires_exact_successful_merge(monkeypatch):
    pr = dict(
        merged_at="now",
        merge_commit_sha="main",
        base={"ref": "main"},
        head={"sha": "tip"},
        number=8,
    )
    run = dict(display_title="PR #8 · " + "3" * 40, conclusion="success", head_sha="tip")
    commit = dict(tree={"sha": "tree"}, parents=[{"sha": "base"}, {"sha": "tip"}])

    def check(pull=pr, job=run, merge=commit):
        monkeypatch.setattr(ci, "git", Mock(side_effect=["base", "lib.rs\0", "main tree"]))
        monkeypatch.setattr(ci, "api", Mock(side_effect=[[pull], {"workflow_runs": [job]}, merge]))
        return ci.plan("push", "refs/heads/main", "base")

    assert check() == "verified"
    assert check(pull=dict(pr, merged_at=None)) == "full"
    assert check(job=dict(run, conclusion="failure")) == "full"
    assert check(job=dict(run, display_title="PR #9")) == "full"
    assert check(merge=dict(commit, tree={"sha": "other"})) == "full"
    assert check(merge=dict(commit, parents=[])) == "full"
    assert check(merge=subprocess.TimeoutExpired("gh", 10)) == "full"
