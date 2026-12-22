#!/usr/bin/env python3
"""Deterministic CPU offline replay for recaptured P0b `long_gt_48` DAG candidates.

Replays frozen stage-beam candidates strictly on public checks using live Wasmtime
(`verify_helper_execution_runtime=True`) across four deterministic search orders:
  1. `product` (`max_combinations=32`) — verifies exact reproduction of the live run
  2. `breadth_balanced` (`max_combinations=32`)
  3. `best_first_rank` (`max_combinations=32`)
  4. `full_enumeration` (`product`, `max_combinations=1024`) — beam ceiling check

Hidden cases from `benchmarks/algo_bench_v1/suite.json` are NEVER passed into
`CompositionalDagExecutor`; they are loaded strictly in the final isolated scorer.
"""

from __future__ import annotations

import argparse
import json
import sys
from collections import defaultdict
from pathlib import Path
from typing import Any

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[2]
for _p in (REPO_ROOT, REPO_ROOT / "sdk" / "python"):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

from vectorcompiler.client import ManifoldClient  # noqa: E402
from vectorcompiler.dag_outliner import (  # noqa: E402
    CompositionalDagExecutor,
    DagOutlinePrediction,
    StageSpec,
    default_stage_specs_for_topology,
)

SEARCH_ORDERS: tuple[tuple[str, str, int], ...] = (
    ("product_32", "product", 32),
    ("breadth_balanced_32", "breadth_balanced", 32),
    ("best_first_rank_32", "best_first_rank", 32),
    ("full_enumeration", "product", 1024),
)


class _RecordedOutliner:
    """Minimal stub returning the exact recorded `DagOutlinePrediction` for a task."""

    def __init__(self, topology: str, should_decompose: bool, decompose_prob: float) -> None:
        self._pred = DagOutlinePrediction(
            decompose_prob=float(decompose_prob),
            should_decompose=bool(should_decompose),
            topology=str(topology),
            topology_probs={str(topology): 1.0},
            stage_count=2 if should_decompose else 1,
            confidence=float(decompose_prob) if should_decompose else 1.0 - float(decompose_prob),
        )

    def predict(self, _h_split: Any, *, threshold: float = 0.5) -> DagOutlinePrediction:
        return self._pred


def _check_hidden_cases(
    mc: ManifoldClient, ir_mod: dict[str, Any] | None, cases: list[Any]
) -> bool:
    if not isinstance(ir_mod, dict) or not cases:
        return False
    for case in cases:
        raw_args = case.get("args", [])
        expect = case.get("expect")
        if raw_args and isinstance(raw_args[0], dict):
            res = mc.run(
                ir=ir_mod, typed_args=raw_args, fuel=200_000, memory_hex=case.get("memory_hex")
            )
            got = res.get("result_scalar")
            if not res.get("ok") or res.get("trapped") or not isinstance(got, dict):
                return False
            if isinstance(expect, dict):
                if got.get("type") != expect.get("type") or got.get("value") != expect.get("value"):
                    return False
            elif got.get("value") != expect:
                return False
        else:
            res = mc.run(
                ir=ir_mod,
                args=[int(a) for a in raw_args],
                fuel=200_000,
                memory_hex=case.get("memory_hex"),
            )
            if not res.get("ok") or res.get("trapped") or res.get("result_i32") != expect:
                return False
    return True


def _reconstruct_specs(rec: dict[str, Any], prompt_fallback: str) -> list[StageSpec]:
    planned = rec.get("planned_specs")
    if isinstance(planned, list) and planned:
        return [
            StageSpec(
                name=str(s["name"]),
                prompt=str(s["prompt"]),
                params=tuple(str(x) for x in s["params"]),
                result=str(s.get("result", "i32")),
                locals=tuple(str(x) for x in s.get("locals", ())),
                depends_on=tuple(str(x) for x in s.get("depends_on", ())),
                has_memory=bool(s.get("has_memory", False)),
                unit_cases=tuple(s.get("unit_cases", ())),
                fixed_ir=s.get("fixed_ir"),
            )
            for s in planned
        ]
    return default_stage_specs_for_topology(
        str(rec["topology"]),
        prompt_fallback,
        param_types=tuple(str(x) for x in rec["param_types"]),
        result_type=str(rec["result_type"]),
        has_memory=bool(rec["has_memory"]),
    )


def _assert_no_hidden_fields(rec: dict[str, Any]) -> None:
    def _scan(obj: Any, path: str) -> None:
        if isinstance(obj, dict):
            for k, v in obj.items():
                if "hidden" in str(k).lower():
                    raise ValueError(
                        f"Isolation violation: forbidden key {path}.{k} in dev candidates"
                    )
                _scan(v, f"{path}.{k}")
        elif isinstance(obj, list):
            for i, item in enumerate(obj):
                _scan(item, f"{path}[{i}]")

    _scan(rec, "$")


def replay_candidates(
    *,
    candidates_path: Path,
    suite_path: Path,
    live_results_path: Path | None = None,
) -> dict[str, Any]:
    records = [
        json.loads(line)
        for line in candidates_path.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    for rec in records:
        _assert_no_hidden_fields(rec)

    suite = json.loads(suite_path.read_text(encoding="utf-8"))
    tasks_by_id = {str(t["id"]): t for t in suite["tasks"]}

    live_ref = (
        json.loads(live_results_path.read_text(encoding="utf-8"))
        if live_results_path is not None and live_results_path.exists()
        else None
    )

    triggered = [r for r in records if r.get("should_decompose")]
    dummy_h = np.zeros((1, 8), dtype=np.float32)

    # Funnel counters across all captured records (independent of search order).
    funnel = {
        "total_tasks": len(records),
        "dag_triggered": len(triggered),
        "planner_parsed": sum(1 for r in triggered if r.get("planner_ok") is True),
        "planner_fallback_default": sum(1 for r in triggered if r.get("planner_ok") is False),
        "all_stages_have_candidates": 0,
        "any_stage_empty_candidates": 0,
    }
    for r in triggered:
        specs = _reconstruct_specs(r, str(tasks_by_id.get(r["task_id"], {}).get("prompt", "")))
        c_map = r.get("stage_candidates") or {}
        if all(bool(c_map.get(sp.name)) for sp in specs):
            funnel["all_stages_have_candidates"] += 1
        else:
            funnel["any_stage_empty_candidates"] += 1

    orders_out: dict[str, Any] = {}
    with ManifoldClient() as mc:
        for label, order_name, max_combos in SEARCH_ORDERS:
            attempt_fails: dict[str, int] = defaultdict(int)
            task_fails: dict[str, int] = defaultdict(int)
            exec_status_hist: dict[str, int] = defaultdict(int)
            verified_decomposed_ids: list[str] = []
            decomposed_hidden_pass_ids: list[str] = []
            runtime_exec_hidden_pass_ids: list[str] = []
            reproduction_mismatches: list[dict[str, Any]] = []
            total_combos_eval = 0
            total_possible_combos = 0
            per_task: list[dict[str, Any]] = []

            for rec in triggered:
                tid = str(rec["task_id"])
                task_meta = tasks_by_id[tid]
                specs = _reconstruct_specs(rec, str(task_meta.get("prompt", "")))
                c_map = rec.get("stage_candidates") or {}
                outliner_stub = _RecordedOutliner(
                    str(rec["topology"]),
                    bool(rec["should_decompose"]),
                    float(rec.get("decompose_prob", 0.9)),
                )
                exe = CompositionalDagExecutor(outliner_stub, mc, threshold=0.5)  # type: ignore[arg-type]
                res = exe.execute(
                    str(task_meta.get("prompt", "")),
                    dummy_h,
                    param_types=tuple(str(x) for x in rec["param_types"]),
                    result_type=str(rec["result_type"]),
                    has_memory=bool(rec["has_memory"]),
                    stage_synth_fn=lambda _s, _h: None,
                    stage_candidates_fn=lambda sp, _h, _cm=c_map: list(_cm.get(sp.name) or []),
                    flat_synth_fn=lambda: None,
                    e2e_typed_cases=list(rec.get("e2e_typed_cases") or []) or None,
                    e2e_cases=list(rec.get("e2e_i32_cases") or []) or None,
                    require_behavioral_verify=True,
                    stage_specs_override=specs,
                    imports=list(rec.get("imports") or []) or None,
                    max_stage_beam=int(rec.get("max_stage_beam", 8)),
                    max_combinations=max_combos,
                    require_helper_call=bool(rec.get("require_helper_call", True)),
                    combination_order=order_name,
                    verify_helper_execution_runtime=True,
                )
                if label == "product_32" and (
                    bool(res.used_decomposition) != bool(rec.get("used_decomposition"))
                    or bool(res.fallback_to_flat) != bool(rec.get("fallback_to_flat"))
                ):
                    reproduction_mismatches.append(
                        {
                            "task_id": tid,
                            "live_reason": rec.get("reason"),
                            "replay_reason": res.reason,
                        }
                    )

                for fk, fv in res.attempt_failure_counts.items():
                    attempt_fails[fk] += int(fv)
                    task_fails[fk] += 1
                exec_status_hist[res.helper_execution_status] += 1
                total_combos_eval += int(res.search_coverage.get("combinations_evaluated", 0))
                total_possible_combos += int(
                    res.search_coverage.get("total_possible_combinations", 0)
                )

                # Isolated hidden scoring ONLY after executor finishes on public cases.
                hid_ok = False
                if res.used_decomposition and res.e2e_verified and res.ir_module is not None:
                    verified_decomposed_ids.append(tid)
                    hid_cases = list(
                        task_meta.get("hidden_cases") or task_meta.get("public_cases") or []
                    )
                    hid_ok = _check_hidden_cases(mc, res.ir_module, hid_cases)
                    if hid_ok:
                        decomposed_hidden_pass_ids.append(tid)
                        if res.helper_execution_status in (
                            "executed_all_cases",
                            "executed_some_cases",
                        ):
                            runtime_exec_hidden_pass_ids.append(tid)

                per_task.append(
                    {
                        "task_id": tid,
                        "used_decomposition": bool(res.used_decomposition),
                        "e2e_verified": bool(res.e2e_verified),
                        "helper_call_requirement": res.helper_call_requirement,
                        "static_target_present": res.static_target_present,
                        "helper_execution_status": res.helper_execution_status,
                        "combinations_evaluated": int(
                            res.search_coverage.get("combinations_evaluated", 0)
                        ),
                        "total_possible_combinations": int(
                            res.search_coverage.get("total_possible_combinations", 0)
                        ),
                        "distinct_stage_candidates_reached": res.search_coverage.get(
                            "distinct_stage_candidates_reached", {}
                        ),
                        "first_passing_stage_ranks": res.search_coverage.get(
                            "first_passing_stage_ranks"
                        ),
                        "attempt_failure_counts": dict(res.attempt_failure_counts),
                        "reason": res.reason,
                        "hidden_pass": hid_ok,
                    }
                )

            orders_out[label] = {
                "combination_order": order_name,
                "max_combinations": max_combos,
                "triggered_tasks": len(triggered),
                "verified_decomposed_count": len(verified_decomposed_ids),
                "verified_decomposed_ids": sorted(verified_decomposed_ids),
                "decomposed_hidden_pass_count": len(decomposed_hidden_pass_ids),
                "decomposed_hidden_pass_ids": sorted(decomposed_hidden_pass_ids),
                "runtime_exec_hidden_pass_count": len(runtime_exec_hidden_pass_ids),
                "runtime_exec_hidden_pass_ids": sorted(runtime_exec_hidden_pass_ids),
                "total_combinations_evaluated": total_combos_eval,
                "total_possible_combinations": total_possible_combos,
                "helper_execution_status_hist": dict(sorted(exec_status_hist.items())),
                "attempt_failure_counts": dict(sorted(attempt_fails.items())),
                "task_failure_counts": dict(sorted(task_fails.items())),
                "reproduction_mismatches": reproduction_mismatches,
                "tasks": per_task,
            }

    return {
        "schema_version": 1,
        "replay": "p0b_long_gt_48_search_order_replay",
        "candidates_file": candidates_path.name,
        "live_results_file": live_results_path.name if live_results_path else None,
        "live_flat_greedy_hidden": (
            (live_ref or {}).get("long_gt_48", {}).get("flat_solved_hidden") if live_ref else None
        ),
        "live_flat_flex_k12_hidden": (
            (live_ref or {}).get("long_gt_48", {}).get("flat_flex_bok_solved_hidden")
            if live_ref
            else None
        ),
        "funnel": funnel,
        "orders": orders_out,
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--candidates",
        type=Path,
        default=REPO_ROOT / "benchmarks" / "results" / "p0b_long_gt_48_dev_candidates.jsonl",
    )
    parser.add_argument(
        "--suite",
        type=Path,
        default=REPO_ROOT / "benchmarks" / "algo_bench_v1" / "suite.json",
    )
    parser.add_argument(
        "--live-results",
        type=Path,
        default=REPO_ROOT
        / "benchmarks"
        / "results"
        / "p0b_long_gt_48_recapture_product_results.json",
    )
    parser.add_argument(
        "--out",
        type=Path,
        default=REPO_ROOT / "benchmarks" / "results" / "p0b_long_gt_48_search_order_replay.json",
    )
    args = parser.parse_args(argv)
    report = replay_candidates(
        candidates_path=args.candidates,
        suite_path=args.suite,
        live_results_path=args.live_results if args.live_results.exists() else None,
    )
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(report, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print(f"Wrote {args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
