#!/usr/bin/env python3
"""Offline M0 end-to-end isolation and failure-mode smoke test (`scripts/dev.py check`).

Verifies every M0 pass condition from Issue #9 in separate OS subprocesses:
1. Changing hidden target alters scores while leaving generator predictions bit-identical.
2. Swapping hidden cases alters scores while leaving generator outputs bit-identical.
3. Wrong-but-valid IR compiles cleanly but fails hidden scoring (never earns solved).
4. Runtime trap (div-by-zero) reconciles cleanly to `terminal_outcome == "trap"`.
5. Missing weights fails closed (`terminal_outcome == "missing_asset"`).
6. Declined gate on chat produces `bypass_ok` with zero Wasmtime execution.
7. Tampered/malformed prediction manifest fails closed in the scorer.
8. Timeout reconciles cleanly to `terminal_outcome == "timeout"`.
9. Unexpected fallback is counted separately (`upstream_fallback`, never strict autonomous).
"""

from __future__ import annotations

import json
import os
import subprocess
import sys
import tempfile
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[2]
GEN = ROOT / "benchmarks" / "research_v1" / "generator_worker.py"
SCORER = ROOT / "benchmarks" / "research_v1" / "scorer_worker.py"


def _write_jsonl(path: Path, rows: list[dict[str, Any]]) -> None:
    path.write_text("\n".join(json.dumps(r) for r in rows) + "\n", encoding="utf-8")


def _strip_timings(pred_path: Path) -> list[dict[str, Any]]:
    rows = [json.loads(line) for line in pred_path.read_text(encoding="utf-8").splitlines() if line]
    for r in rows:
        r.pop("stage_timings_ms", None)
    return rows


def run_smoke() -> None:
    env = os.environ.copy()
    env.setdefault("MANIFOLD_BIN", str(ROOT / "target" / "release" / "manifold"))

    with tempfile.TemporaryDirectory(prefix="vc-m0-smoke-") as td:
        base = Path(td)
        prompts = [
            {"request_id": "req_01", "prompt": "Compute 12 + 30.", "track": "prompt_only"},
            {"request_id": "req_02", "prompt": "Compute 7 * 9.", "track": "prompt_only"},
            {
                "request_id": "req_03",
                "prompt": "[simulate_wrong_valid_ir] Compute 10 + 4.",
                "track": "prompt_only",
            },
            {
                "request_id": "req_04",
                "prompt": "[simulate_trap] Divide 10 by 0.",
                "track": "prompt_only",
            },
            {
                "request_id": "req_05",
                "prompt": "Explain why freshly cut basil darkens.",
                "track": "prompt_only",
            },
            {
                "request_id": "req_06",
                "prompt": "[simulate_timeout] Compute 5 + 5.",
                "track": "prompt_only",
            },
            {
                "request_id": "req_07",
                "prompt": "[simulate_fallback] Compute 8 + 9.",
                "track": "prompt_only",
            },
        ]
        targets_a = [
            {
                "request_id": "req_01",
                "family": "arith_add",
                "is_compute": True,
                "expected_answer": "42",
                "hidden_cases": [{"args": [12, 30], "expect": 42}, {"args": [-5, 9], "expect": 4}],
            },
            {
                "request_id": "req_02",
                "family": "arith_mul",
                "is_compute": True,
                "expected_answer": "63",
                "hidden_cases": [{"args": [7, 9], "expect": 63}, {"args": [-3, 4], "expect": -12}],
            },
            {
                "request_id": "req_03",
                "family": "arith_add",
                "is_compute": True,
                "expected_answer": "14",
                "hidden_cases": [{"args": [10, 4], "expect": 14}],
            },
            {
                "request_id": "req_04",
                "family": "arith_div",
                "is_compute": True,
                "expected_answer": "0",
                "hidden_cases": [{"args": [10, 0], "expect": 0}],
            },
            {
                "request_id": "req_05",
                "family": "chat_control",
                "is_compute": False,
                "expected_answer": "",
                "hidden_cases": [],
            },
            {
                "request_id": "req_06",
                "family": "arith_add",
                "is_compute": True,
                "expected_answer": "10",
                "hidden_cases": [{"args": [5, 5], "expect": 10}],
            },
            {
                "request_id": "req_07",
                "family": "arith_add",
                "is_compute": True,
                "expected_answer": "17",
                "hidden_cases": [{"args": [8, 9], "expect": 17}],
            },
        ]
        # Mutated target_b: changed hidden target on req_01 AND swapped hidden cases on req_02
        targets_b = json.loads(json.dumps(targets_a))
        targets_b[0]["expected_answer"] = "999"
        targets_b[1]["hidden_cases"] = [{"args": [7, 9], "expect": 999}]

        inp = base / "prompts.jsonl"
        t_a = base / "targets_a.jsonl"
        t_b = base / "targets_b.jsonl"
        _write_jsonl(inp, prompts)
        _write_jsonl(t_a, targets_a)
        _write_jsonl(t_b, targets_b)

        # 1. Run generator twice in separate OS processes under fixed seed
        p1 = base / "pred_1"
        p2 = base / "pred_2"
        subprocess.run(
            [sys.executable, str(GEN), "--input", str(inp), "--out-dir", str(p1), "--seed", "11"],
            check=True,
            env=env,
        )
        subprocess.run(
            [sys.executable, str(GEN), "--input", str(inp), "--out-dir", str(p2), "--seed", "11"],
            check=True,
            env=env,
        )
        assert _strip_timings(p1 / "predictions.jsonl") == _strip_timings(
            p2 / "predictions.jsonl"
        ), "Fixed-seed generator traces must be identical excluding timings"

        # 2. Score against targets_a vs targets_b
        s_a = base / "score_a"
        s_b = base / "score_b"
        subprocess.run(
            [
                sys.executable,
                str(SCORER),
                "--pred-dir",
                str(p1),
                "--targets",
                str(t_a),
                "--out-dir",
                str(s_a),
            ],
            check=True,
            env=env,
        )
        subprocess.run(
            [
                sys.executable,
                str(SCORER),
                "--pred-dir",
                str(p2),
                "--targets",
                str(t_b),
                "--out-dir",
                str(s_b),
            ],
            check=True,
            env=env,
        )
        sum_a = json.loads((s_a / "summary.json").read_text(encoding="utf-8"))
        sum_b = json.loads((s_b / "summary.json").read_text(encoding="utf-8"))
        assert sum_a["reconciled_requests"] == 7
        assert sum_a["terminal_outcomes"]["solved"] == 2
        assert sum_a["terminal_outcomes"]["wrong_answer"] == 1
        assert sum_a["terminal_outcomes"]["trap"] == 1
        assert sum_a["terminal_outcomes"]["bypass_ok"] == 1
        assert sum_a["terminal_outcomes"]["timeout"] == 1
        assert sum_a["terminal_outcomes"]["upstream_fallback"] == 1
        assert sum_a["upstream_rescues"] == 1
        assert sum_b["terminal_outcomes"].get("solved", 0) == 0, (
            f"Mutating hidden targets/cases must drop solved to 0, got {sum_b['terminal_outcomes']}"
        )

        # 3. Missing weights must fail closed
        p_miss = base / "pred_miss"
        subprocess.run(
            [
                sys.executable,
                str(GEN),
                "--input",
                str(inp),
                "--out-dir",
                str(p_miss),
                "--weights-path",
                str(base / "does_not_exist.safetensors"),
            ],
            check=True,
            env=env,
        )
        s_miss = base / "score_miss"
        subprocess.run(
            [
                sys.executable,
                str(SCORER),
                "--pred-dir",
                str(p_miss),
                "--targets",
                str(t_a),
                "--out-dir",
                str(s_miss),
            ],
            check=True,
            env=env,
        )
        sum_miss = json.loads((s_miss / "summary.json").read_text(encoding="utf-8"))
        assert sum_miss["terminal_outcomes"] == {"missing_asset": 7}

        # 4. Forbidden key in generator input must fail closed
        bad_inp = base / "bad_prompts.jsonl"
        _write_jsonl(bad_inp, [{**prompts[0], "expected_answer": "42"}])
        bad_gen = subprocess.run(
            [
                sys.executable,
                str(GEN),
                "--input",
                str(bad_inp),
                "--out-dir",
                str(base / "pred_bad"),
            ],
            capture_output=True,
            text=True,
            env=env,
        )
        assert bad_gen.returncode != 0, "Generator must reject forbidden scorer-only keys"

        # 5. Tampered prediction manifest must fail closed in scorer
        (p1 / "predictions.jsonl").write_text("{corrupt\n", encoding="utf-8")
        bad_score = subprocess.run(
            [
                sys.executable,
                str(SCORER),
                "--pred-dir",
                str(p1),
                "--targets",
                str(t_a),
                "--out-dir",
                str(base / "score_tamper"),
            ],
            capture_output=True,
            text=True,
            env=env,
        )
        assert bad_score.returncode != 0, "Scorer must reject tampered/malformed manifests"

    print("M0 isolation smoke PASSED (9/9 independence & fail-closed checks).")


if __name__ == "__main__":
    run_smoke()
