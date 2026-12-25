"""Offline routing regressions, executed even on the documentation path."""

import subprocess
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import ci_scope as ci

BASE = "1" * 40
HEAD = "2" * 40
MERGE = "3" * 40
TREE = "4" * 40


class Routing(unittest.TestCase):
    def test_allowlist(self):
        for scope, paths in [
            ("site", ["README.md", "docs/site.css", "docs/assets/logo.svg", "docs/demo.js"]),
            ("python", ["docs/SITE.md", "sdk/python/tests/test_x.py", "mlx/eval.py"]),
            ("fuzz", ["fuzz/fuzz_targets/new.rs"]),
            ("full", ["mlx/example.py", "fuzz/fuzz_targets/new.rs"]),
            ("full", []),
        ]:
            self.assertEqual(ci.classify(paths), scope)
        for path in (
            "Cargo.lock",
            ".github/workflows/ci.yml",
            "unknown",
            "docs/build.rs",
            "docs/x.md\nCargo.toml",
            "fuzz/Cargo.toml",
            "scripts/dev.py",
            "sdk/python/README.md",
        ):
            self.assertEqual(ci.classify(["README.md", path]), "full")

    def test_real_diff(self):
        with tempfile.TemporaryDirectory() as folder, patch.object(ci, "ROOT", Path(folder)):
            repo = ci.ROOT
            ci.git("init", "-q")
            (repo / "lib.rs").write_text("example")
            ci.git("add", "lib.rs")
            ci.git(
                "-c", "user.name=Test", "-c", "user.email=test@example.org", "commit", "-qm", "base"
            )
            base = ci.git("rev-parse", "HEAD").strip()
            ci.git("update-ref", "refs/remotes/origin/main", base)
            (repo / "README.md").write_text("hello")
            self.assertEqual(ci.changed(), "site")  # untracked
            ci.git("add", "README.md")
            self.assertEqual(ci.changed(), "site")  # staged
            ci.git(
                "-c", "user.name=Test", "-c", "user.email=test@example.org", "commit", "-qm", "docs"
            )
            self.assertEqual(ci.plan("pull_request", "refs/pull/1/merge", base), "site")
            self.assertEqual(ci.changed(HEAD), "full")
            (repo / "lib.rs").write_text("changed")
            self.assertEqual(ci.changed(), "full")  # unstaged
            ci.git("mv", "lib.rs", "CONTRIBUTING.md")
            self.assertEqual(ci.changed(), "full")

    def test_forced_full(self):
        for event, ref in [
            ("schedule", "refs/heads/main"),
            ("workflow_dispatch", "refs/heads/main"),
            ("push", "refs/tags/v1.0.0"),
            ("unknown", ""),
        ]:
            self.assertEqual(ci.plan(event, ref, BASE), "full")
        self.assertEqual(ci.plan("push", "refs/heads/main", ""), "full")

    def test_main_only_reuses_when_verified(self):
        with (
            patch.object(ci, "changed", return_value="full"),
            patch.object(ci, "verified_merge") as verify,
        ):
            verify.return_value = True
            self.assertEqual(ci.plan("pull_request", "refs/pull/1/merge", BASE), "full")
            verify.assert_not_called()
            self.assertEqual(ci.plan("push", "refs/heads/main", BASE), "verified")
            verify.return_value = False
            self.assertEqual(ci.plan("push", "refs/heads/main", BASE), "full")

    def test_reuse_only_with_exact_evidence(self):
        pr = dict(
            merged_at="now",
            merge_commit_sha=MERGE,
            base={"ref": "main"},
            head={"sha": HEAD},
            number=8,
        )
        run = dict(
            display_title=f"PR #8 · {MERGE}", conclusion="success", head_sha=HEAD, html_url="test"
        )
        commit = dict(tree={"sha": TREE}, parents=[{"sha": BASE}, {"sha": HEAD}])

        def check(*, pull=pr, job=run, merge=commit):
            responses = [[pull], {"workflow_runs": [job]}, merge]
            with (
                patch.object(ci, "api", side_effect=responses),
                patch.object(ci, "git", side_effect=[BASE, MERGE, TREE]),
            ):
                return ci.verified_merge(BASE)

        with patch("builtins.print"):
            self.assertTrue(check())
        self.assertFalse(check(pull=dict(pr, merged_at=None)))
        self.assertFalse(check(job=dict(run, conclusion="failure")))
        self.assertFalse(check(job=dict(run, display_title="PR #9")))
        self.assertFalse(check(merge=dict(commit, tree={"sha": HEAD})))
        self.assertFalse(check(merge=dict(commit, parents=[{"sha": TREE}, {"sha": HEAD}])))
        with (
            patch.object(ci, "git", side_effect=[BASE, MERGE, TREE]),
            patch.object(ci, "api", side_effect=subprocess.TimeoutExpired("gh", 10)),
            patch("builtins.print"),
        ):
            self.assertFalse(ci.verified_merge(BASE))


if __name__ == "__main__":
    unittest.main()
