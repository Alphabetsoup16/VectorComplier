"""Pure-stdlib isolation tests for `eval_calibrated_closed_loop_v41` eval modes.

Extracts `EVAL_MODE_LABELS` and `split_rw_cases_for_mode` directly from the script AST so
these tests run without requiring MLX or PyTorch, while guaranteeing zero drift from the
production script.
"""

from __future__ import annotations

import ast
import copy
import sys
import unittest
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[2]
SDK_PY = ROOT / "sdk" / "python"
if str(SDK_PY) not in sys.path:
    sys.path.insert(0, str(SDK_PY))

from vectorcompiler.calibrated_engine import (  # noqa: E402
    CalibratedExecutionEngine,
    CalibratedPolicyConfig,
    CandidateArtifact,
    ExecOutcome,
)
from vectorcompiler.ratchet_cache import WasmRatchetCache  # noqa: E402

_EVAL_SCRIPT = ROOT / "mlx" / "eval_calibrated_closed_loop_v41.py"
_ADD_IR: dict[str, Any] = {
    "program_ir_version": 2,
    "export_name": "run",
    "func": {
        "sig": {"params": ["i32", "i32"], "results": ["i32"]},
        "locals": [],
        "body": [
            {"op": "local_get", "index": 0},
            {"op": "local_get", "index": 1},
            {"op": "i32_add"},
            {"op": "return"},
        ],
    },
}


def _load_split_helpers() -> tuple[dict[str, str], Any]:
    src = _EVAL_SCRIPT.read_text(encoding="utf-8")
    tree = ast.parse(src, filename=str(_EVAL_SCRIPT))
    ns: dict[str, Any] = {"Any": Any}
    wanted_nodes: list[ast.stmt] = []
    for node in tree.body:
        if isinstance(node, ast.AnnAssign) and isinstance(node.target, ast.Name):
            if node.target.id == "EVAL_MODE_LABELS":
                wanted_nodes.append(node)
        elif isinstance(node, ast.FunctionDef) and node.name == "split_rw_cases_for_mode":
            wanted_nodes.append(node)
    mod = ast.Module(body=wanted_nodes, type_ignores=[])
    exec(compile(mod, str(_EVAL_SCRIPT), "exec"), ns)
    return ns["EVAL_MODE_LABELS"], ns["split_rw_cases_for_mode"]


EVAL_MODE_LABELS, split_rw_cases_for_mode = _load_split_helpers()


def _sample_cases() -> list[dict[str, Any]]:
    return [
        {
            "args": [{"type": "i32", "value": 1}, {"type": "i32", "value": 2}],
            "expect": {"type": "i32", "value": 3},
        },
        {
            "args": [{"type": "i32", "value": 10}, {"type": "i32", "value": 20}],
            "expect": {"type": "i32", "value": 30},
        },
        {
            "args": [{"type": "i32", "value": -4}, {"type": "i32", "value": 9}],
            "expect": {"type": "i32", "value": 5},
        },
    ]


class EvalModeIsolationTest(unittest.TestCase):
    def test_all_modes_and_labels(self) -> None:
        self.assertEqual(
            set(EVAL_MODE_LABELS.keys()),
            {
                "prompt_only",
                "disjoint_public_example",
                "public_test_assisted",
                "legacy_overlapping_v41",
            },
        )
        self.assertEqual(
            EVAL_MODE_LABELS["legacy_overlapping_v41"],
            "one_example_assisted_overlapping_scoring",
        )
        cases = _sample_cases()

        pub, score, overlap = split_rw_cases_for_mode(cases, "prompt_only")
        self.assertEqual(pub, [])
        self.assertEqual(score, cases)
        self.assertFalse(overlap)

        pub, score, overlap = split_rw_cases_for_mode(cases, "disjoint_public_example")
        self.assertEqual(pub, cases[:1])
        self.assertEqual(score, cases[1:])
        self.assertFalse(overlap)

        pub, score, overlap = split_rw_cases_for_mode(cases, "public_test_assisted")
        self.assertEqual(pub, cases)
        self.assertEqual(score, cases)
        self.assertTrue(overlap)

        pub, score, overlap = split_rw_cases_for_mode(cases, "legacy_overlapping_v41")
        self.assertEqual(pub, cases[:1])
        self.assertEqual(score, cases)
        self.assertTrue(overlap)

        # Single-case fallback for disjoint_public_example reports overlap=True honestly
        pub1, score1, overlap1 = split_rw_cases_for_mode(cases[:1], "disjoint_public_example")
        self.assertEqual(pub1, cases[:1])
        self.assertEqual(score1, cases[:1])
        self.assertTrue(overlap1)

        with self.assertRaises(ValueError):
            split_rw_cases_for_mode(cases, "nonexistent_mode")

    def test_mutating_scorer_only_expectations_does_not_affect_runtime(self) -> None:
        for mode in ("prompt_only", "disjoint_public_example"):
            with self.subTest(mode=mode):
                orig = _sample_cases()
                mutated = copy.deepcopy(orig)
                if mode == "prompt_only":
                    for c in mutated:
                        c["expect"] = {"type": "i32", "value": 999999}
                else:
                    for c in mutated[1:]:
                        c["expect"] = {"type": "i32", "value": 999999}

                def _run_once(cases: list[dict[str, Any]], _mode: str = mode) -> tuple[Any, ...]:
                    pub_cases, score_cases, overlap = split_rw_cases_for_mode(cases, _mode)
                    self.assertFalse(overlap)
                    cache = WasmRatchetCache(max_entries=8, require_verified=True)
                    engine = CalibratedExecutionEngine(
                        policy=CalibratedPolicyConfig(repair_budget_ms=50.0, max_repair_attempts=1),
                        ratchet_cache=cache,
                    )
                    repair_inputs: list[Any] = []
                    if pub_cases:
                        pub_ok: bool | None = all(
                            sum(a["value"] for a in c["args"]) == c["expect"]["value"]
                            for c in pub_cases
                        )
                    else:
                        pub_ok = None

                    def _repair(
                        cand: CandidateArtifact, last: ExecOutcome | None
                    ) -> CandidateArtifact | None:
                        repair_inputs.append((pub_cases, cand.public_tests_passed, last))
                        return None

                    exec_src = pub_cases[0] if pub_cases else cases[0]
                    exec_args = [a["value"] for a in exec_src["args"]]
                    res = engine.run(
                        f"sum task {_mode}",
                        param_types=["i32", "i32"],
                        args=exec_args,
                        decode_fn=lambda: CandidateArtifact(
                            ir_module=_ADD_IR,
                            public_tests_passed=pub_ok,
                        ),
                        exec_fn=lambda _ir, a: ExecOutcome(ok=True, value=sum(a)),
                        repair_fn=_repair,
                    )
                    return (
                        pub_cases,
                        repair_inputs,
                        res.tier,
                        res.ok,
                        res.abstained,
                        res.cache_admitted,
                        cache.stats()["size"],
                        len(score_cases),
                    )

                r_orig = _run_once(orig)
                r_mut = _run_once(mutated)
                self.assertEqual(r_orig, r_mut)
                if mode == "prompt_only":
                    # No public test evidence -> executed OK, NOT admitted to verified cache
                    self.assertTrue(r_orig[3])
                    self.assertFalse(r_orig[5])
                    self.assertEqual(r_orig[6], 0)
                else:
                    # First public example verified -> admitted to cache
                    self.assertTrue(r_orig[3])
                    self.assertTrue(r_orig[5])
                    self.assertEqual(r_orig[6], 1)


if __name__ == "__main__":
    unittest.main()
