"""Exercise remote write policy without credentials or a live Hub."""

from __future__ import annotations

import ast
import importlib.util
import sys
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock

import pytest

MLX = Path(__file__).resolve().parents[3] / "mlx"


def test_cli_upload_is_opt_in() -> None:
    paths = list(MLX.glob("eval*cloud*.py"))
    assert paths
    for p in paths:
        tree = ast.parse(p.read_text(encoding="utf-8"))
        assert not any(
            isinstance(n, ast.Attribute)
            and n.attr in {"upload_file", "upload_folder", "create_commit"}
            for n in ast.walk(tree)
        ), p
        calls = [n for n in ast.walk(tree) if isinstance(n, ast.Call)]
        args = {
            n.args[0].value: n
            for n in calls
            if isinstance(n.func, ast.Attribute)
            and n.func.attr == "add_argument"
            and n.args
            and isinstance(n.args[0], ast.Constant)
        }
        for flag in ("--hf-results-repo", "--hf-results-path", "--hf-push-repo", "--hf-push-path"):
            if flag in args:
                assert not any(
                    ast.literal_eval(k.value) for k in args[flag].keywords if k.arg == "default"
                ), p
        flag_node = args["--upload-results"]
        assert any(
            k.arg == "action" and ast.literal_eval(k.value) == "store_true"
            for k in flag_node.keywords
        )
        assert not any(k.arg == "default" and ast.literal_eval(k.value) for k in flag_node.keywords)
        writes = [n for n in calls if isinstance(n.func, ast.Name) and n.func.id == "upload_report"]
        guarded = [
            n
            for n in ast.walk(tree)
            if isinstance(n, ast.If) and ast.unparse(n.test) == "args.upload_results"
        ]
        assert writes and all(any(w in ast.walk(g) for g in guarded) for w in writes), p


def test_explicit_upload_checks_identity_and_visibility(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    spec = importlib.util.spec_from_file_location("report_upload", MLX / "report_upload.py")
    assert spec and spec.loader
    helper = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(helper)
    api = Mock()
    monkeypatch.setitem(
        sys.modules, "huggingface_hub", SimpleNamespace(HfApi=Mock(return_value=api))
    )
    monkeypatch.delenv("HF_TOKEN", raising=False)
    monkeypatch.delenv("HF_HUB_OFFLINE", raising=False)
    report = tmp_path / "local.json"
    report.write_text("{}", encoding="utf-8")
    repo = "example/reports"
    send = helper.upload_report
    with pytest.raises(RuntimeError):
        send(report, repo, "out.json")
    monkeypatch.setenv("HF_TOKEN", "fixture")
    for dest, remote in [(repo, ""), ("", "out.json")]:
        with pytest.raises(ValueError):
            send(report, dest, remote)
    monkeypatch.setenv("HF_HUB_OFFLINE", "1")
    with pytest.raises(RuntimeError):
        send(report, repo, "out.json")
    api.repo_info.assert_not_called()
    monkeypatch.delenv("HF_HUB_OFFLINE")
    for name, private in [(repo, False), (repo, None), ("example/other", True)]:
        api.repo_info.return_value = SimpleNamespace(id=name, private=private)
        with pytest.raises(RuntimeError):
            send(report, repo, "out.json")
    api.repo_info.side_effect = OSError("unavailable")
    with pytest.raises(OSError):
        send(report, repo, "out.json")
    api.upload_file.assert_not_called()
    api.repo_info.side_effect = None
    api.repo_info.return_value = SimpleNamespace(id=repo, private=True)
    send(report, repo, "out.json")
    api.repo_info.assert_called_with(repo_id=repo, repo_type="dataset")
    api.upload_file.assert_called_once()
    assert api.upload_file.call_args.kwargs["path_in_repo"] == "out.json"
    assert report.read_text(encoding="utf-8") == "{}"
