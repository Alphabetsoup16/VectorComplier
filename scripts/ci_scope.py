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
        if path in {"README.md", "AGENTS.md", "CHANGELOG.md", "CONTRIBUTING.md"} or (
            path.startswith("docs/")
            and path.endswith((".md", ".js", ".css", ".html", ".svg", ".png", ".xml"))
        ):
            continue
        if path.startswith(("sdk/python/", "mlx/")) and path.endswith(".py"):
            kinds.add("python")
        elif path.startswith("fuzz/fuzz_targets/") and path.endswith(".rs"):
            kinds.add("fuzz")
        else:
            return "full"
    if not paths or len(kinds) > 1:
        return "full"
    return kinds.pop() if kinds else "site"


def changed(base: str | None = None) -> str:
    try:
        if base is None:
            base = git("merge-base", "origin/main", "HEAD").strip()
            extra = git("ls-files", "-z", "--others", "--exclude-standard")
            end = []  # Include staged and unstaged changes.
        else:
            if not re.fullmatch("[0-9a-f]{40}", base) or git("rev-parse", "HEAD^1").strip() != base:
                return "full"
            extra, end = "", ["HEAD"]
        files = git("diff", "--no-renames", "--name-only", "-z", base, *end, "--")
        return classify((files + extra).rstrip("\0").split("\0"))
    except subprocess.CalledProcessError:
        return "full"


def api(path: str):
    repo = os.environ["GITHUB_REPOSITORY"]
    return json.loads(subprocess.check_output(["gh", "api", f"repos/{repo}/{path}"], timeout=10))


def verified_merge(base: str) -> bool:
    """Only reuse successful CI on the same PR merge tree AND the same base."""
    try:
        if git("rev-parse", "HEAD^1").strip() != base:
            return False
        sha = git("rev-parse", "HEAD").strip()
        tree = git("rev-parse", "HEAD^{tree}").strip()
        pulls = api(f"commits/{sha}/pulls")
        matches = [
            p
            for p in pulls
            if p["merged_at"] and p["merge_commit_sha"] == sha and p["base"]["ref"] == "main"
        ]
        if len(matches) != 1:
            return False
        pr = matches[0]
        head = pr["head"]["sha"]
        runs = api(
            f"actions/workflows/ci.yml/runs?event=pull_request&status=success&head_sha={head}"
        )
        for run in runs["workflow_runs"][:3]:
            # github.sha in a pull_request workflow identifies the tested merge,
            # whereas the Actions API's head_sha identifies the contributor's tip.
            match = re.fullmatch(rf"PR #{pr['number']} · ([0-9a-f]{{40}})", run["display_title"])
            if not match or run["conclusion"] != "success" or run["head_sha"] != head:
                continue
            commit = api("git/commits/" + match[1])
            parents = [p["sha"] for p in commit["parents"]]
            if parents == [base, head] and commit["tree"]["sha"] == tree:
                print(f"Reusing tested tree {tree} from {run['html_url']}")
                return True
    except (OSError, subprocess.SubprocessError, KeyError, ValueError, TypeError):
        print("Could not verify PR evidence. Keeping all applicable checks.")
    return False


def plan(event: str, ref: str, base: str) -> str:
    if event == "pull_request":
        return changed(base)
    if event == "push" and ref == "refs/heads/main" and re.fullmatch("[0-9a-f]{40}", base):
        scope = changed(base)
        if scope != "site" and verified_merge(base):
            return "verified"
        return scope
    return "full"


if __name__ == "__main__":
    scope = plan(os.environ["GITHUB_EVENT_NAME"], os.environ["GITHUB_REF"], os.getenv("BASE", ""))
    print(f"Selected CI scope: {scope}")
    with open(os.environ["GITHUB_OUTPUT"], "a") as f:
        print(f"scope={scope}", file=f)
