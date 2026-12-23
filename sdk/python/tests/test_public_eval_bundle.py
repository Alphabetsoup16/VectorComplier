"""The public benchmark export must work in a standalone Python process."""

import json
import subprocess
import sys
from pathlib import Path


def test_export_public_suites_without_training_data(tmp_path: Path) -> None:
    root = Path(__file__).resolve().parents[3]
    output = tmp_path / "eval.json"
    subprocess.run(
        [sys.executable, "-E", "-S", str(root / "mlx/export_eval_bundle.py"), "--out", str(output)],
        check=True,
        cwd=tmp_path,
    )
    bundle = json.loads(output.read_text(encoding="utf-8"))
    assert bundle["total_tasks"] == 296
    assert {name: len(tasks) for name, tasks in bundle["suites"].items()} == {
        "plb_40": 40,
        "order_20": 20,
        "slice_16": 16,
        "comp_20": 20,
        "algo_160": 160,
        "external_transfer_40": 40,
    }
    assert all(task["cases"] for tasks in bundle["suites"].values() for task in tasks)
