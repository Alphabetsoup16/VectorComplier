"""Explicit, private-only transfer of an evaluation report already saved locally."""

from __future__ import annotations

import os
from pathlib import Path


def upload_report(local: Path, repo: str, path: str, *, repo_type: str = "dataset") -> None:
    if not repo or not path or not local.is_file():
        raise ValueError("Specify an existing report, destination and remote path")
    if os.getenv("HF_HUB_OFFLINE", "").upper() in {"1", "TRUE", "YES", "ON"}:
        raise RuntimeError("Offline mode prevents uploading reports")
    token = os.getenv("HF_TOKEN")
    if not token:
        raise RuntimeError("An explicit HF_TOKEN is required for uploads")
    from huggingface_hub import HfApi

    api = HfApi(token=token)
    info = api.repo_info(repo_id=repo, repo_type=repo_type)
    if getattr(info, "private", None) is not True or getattr(info, "id", None) != repo:
        raise RuntimeError("Upload requires an existing private repository with an exact ID match")
    api.upload_file(
        path_or_fileobj=str(local),
        path_in_repo=path,
        repo_id=repo,
        repo_type=repo_type,
        commit_message="Record evaluation report",
    )
