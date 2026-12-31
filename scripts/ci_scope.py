"""Conservative change selection for the public checkout and CI."""

from __future__ import annotations

import json
import os
import re
import subprocess
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def git(*args: str) -> str:
    return subprocess.check_output(["git", *args], cwd=ROOT).decode(errors="surrogateescape")


def classify(paths: list[str]) -> str:
    # Every fast path is an allowlist. Renames arrive as deletion + addition.
    kinds = set()
    for path in paths:
        if path in {
            "README.md",
            "AGENTS.md",
            "CHANGELOG.md",
            "CONTRIBUTING.md",
            "packaging/README.md",
        } or (
            path.startswith("docs/")
            and path.endswith((".md", ".js", ".css", ".html", ".svg", ".png", ".xml"))
        ):
            continue
        if path.startswith(("sdk/python/", "mlx/")) and path.endswith(".py"):
            kinds.add("python")
        elif path == "packaging/homebrew/manifold.rb":
            kinds.add("packaging")
        elif path.startswith("fuzz/fuzz_targets/") and path.endswith(".rs"):
            kinds.add("fuzz")
        else:
            return "full"
    if not paths or len(kinds) > 1:
        return "full"
    return kinds.pop() if kinds else "site"


def changed(base: str | None = None) -> str:
    # Local comparisons include staged, unstaged and new untracked files.
    diff = ["diff", "--no-renames", "--name-only", "-z"]
    if base is None:
        try:
            base = git("merge-base", "origin/main", "HEAD").strip()
            files = git(*diff, base, "--") + git("ls-files", "-z", "--others", "--exclude-standard")
        except subprocess.CalledProcessError:
            return "full"
    else:
        files = git(*diff, base, "HEAD", "--")
    return classify(files.rstrip("\0").split("\0"))


def api(path: str):
    repo = os.environ["GITHUB_REPOSITORY"]
    return json.loads(subprocess.check_output(["gh", "api", f"repos/{repo}/{path}"], timeout=10))


def verified_merge(base: str) -> bool:
    """Reuse only the latest successful PR test of this exact merge."""
    try:
        sha, tree = git("rev-parse", "HEAD", "HEAD^{tree}").split()
        (pr,) = api(f"commits/{sha}/pulls")  # Missing or ambiguous association falls back.
        if not pr["merged_at"] or pr["merge_commit_sha"] != sha or pr["base"]["ref"] != "main":
            return False
        head = pr["head"]["sha"]
        query = f"event=pull_request&head_sha={head}&per_page=1"
        (run,) = api(f"actions/workflows/ci.yml/runs?{query}")["workflow_runs"]
        # The API returns the contributor's head. The run title records the synthetic merge.
        match = re.fullmatch(rf"PR #{pr['number']} · ([0-9a-f]{{40}})", run["display_title"])
        if not match or run["conclusion"] != "success" or run["head_sha"] != head:
            return False
        commit = api("git/commits/" + match[1])
        parents = [p["sha"] for p in commit["parents"]]
        return parents == [base, head] and commit["tree"]["sha"] == tree
    except (OSError, subprocess.SubprocessError, KeyError, ValueError, TypeError):
        return False


def plan(event: str, ref: str, base: str) -> str:
    main = event == "push" and ref == "refs/heads/main"
    if not main and event != "pull_request":
        return "full"
    try:
        if not base or git("rev-parse", "HEAD^1").strip() != base:
            return "full"
        scope = changed(base)
        if main and scope != "site" and verified_merge(base):
            return "verified"
        return scope
    except subprocess.CalledProcessError:
        return "full"


if __name__ == "__main__":
    scope = plan(os.environ["GITHUB_EVENT_NAME"], os.environ["GITHUB_REF"], os.getenv("BASE", ""))
    print(f"Selected CI scope: {scope}")
    with open(os.environ["GITHUB_OUTPUT"], "a") as f:
        print(f"scope={scope}", file=f)
