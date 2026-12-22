#!/usr/bin/env python3
"""Deterministic read-only paired report for `eval_296_greedy` across v8* result JSONs.

Validates identical task-ID sets and strictly binary (`0/1` or `bool`) outcomes across all
runs, maps task IDs to `algo_bench_v1` families (plus `non_algobench`), computes the cross-run
union and pairwise McNemar exact two-sided p-values, and preserves skipped/missing fields as
`"unavailable"`.
"""

from __future__ import annotations

import argparse
import glob
import json
import math
import sys
from collections import defaultdict
from itertools import combinations
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[2]
DEFAULT_RESULTS_GLOB = str(ROOT / "benchmarks" / "results" / "v8*.json")
DEFAULT_SUITE_PATH = ROOT / "benchmarks" / "algo_bench_v1" / "suite.json"
NON_ALGOBENCH_FAMILY = "non_algobench"
UNAVAILABLE = "unavailable"


def exact_mcnemar_p(only_a: int, only_b: int) -> float:
    """Exact two-sided McNemar test p-value via binomial tail using stdlib `math.comb`."""
    if only_a < 0 or only_b < 0:
        raise ValueError(f"Discordant counts must be non-negative, got ({only_a}, {only_b})")
    n = only_a + only_b
    if n == 0:
        return 1.0
    k = min(only_a, only_b)
    tail_sum = sum(math.comb(n, i) for i in range(k + 1))
    return min(1.0, math.ldexp(float(tail_sum), 1 - n))


def _coerce_binary(value: Any, *, run_name: str, task_id: str) -> int:
    if isinstance(value, bool):
        return int(value)
    if isinstance(value, int) and value in (0, 1):
        return value
    raise ValueError(
        f"Non-binary outcome in {run_name!r} for task {task_id!r}: {value!r} "
        "(expected bool or int in {0, 1})"
    )


def _extract_run_meta(data: dict[str, Any]) -> dict[str, Any]:
    ev = data.get("eval_296")
    ev_d = ev if isinstance(ev, dict) else {}
    flex_val: Any = UNAVAILABLE
    if not ev_d.get("flex_skipped", False) and ev_d.get("flex_bo8_solved") is not None:
        flex_val = ev_d["flex_bo8_solved"]

    m2_c1 = data.get("m2_sealed_600_cohort_1_prompt_only")
    m2_c1_d = m2_c1 if isinstance(m2_c1, dict) else {}
    m2_c1_val: Any = UNAVAILABLE
    if not m2_c1_d.get("skipped", False) and m2_c1_d.get("strict_hidden_exact") is not None:
        m2_c1_val = m2_c1_d["strict_hidden_exact"]

    m2_c2 = data.get("m2_sealed_600_cohort_2_prompt_only")
    m2_c2_d = m2_c2 if isinstance(m2_c2, dict) else {}
    m2_c2_val: Any = UNAVAILABLE
    if not m2_c2_d.get("skipped", False) and m2_c2_d.get("strict_hidden_exact") is not None:
        m2_c2_val = m2_c2_d["strict_hidden_exact"]

    rw = data.get("real_world_bench_v1")
    rw_d = rw if isinstance(rw, dict) else {}
    rw_solved: Any = rw_d["solved"] if rw_d.get("solved") is not None else UNAVAILABLE
    rw_tasks: Any = rw_d["tasks"] if rw_d.get("tasks") is not None else UNAVAILABLE

    lat = data.get("latency_ms_cuda")
    lat_d = lat if isinstance(lat, dict) else {}
    lat_p50: Any = lat_d["total_p50"] if lat_d.get("total_p50") is not None else UNAVAILABLE

    return {
        "backbone": data.get("backbone") if data.get("backbone") is not None else UNAVAILABLE,
        "layer_split": (
            data.get("layer_split") if data.get("layer_split") is not None else UNAVAILABLE
        ),
        "eval_296_greedy_reported": (
            ev_d.get("greedy_solved") if ev_d.get("greedy_solved") is not None else UNAVAILABLE
        ),
        "eval_296_flex_bo8": flex_val,
        "m2_c1_strict": m2_c1_val,
        "m2_c2_strict": m2_c2_val,
        "real_world_bench_solved": rw_solved,
        "real_world_bench_tasks": rw_tasks,
        "latency_total_p50_ms": lat_p50,
    }


def _load_suite_families(suite_path: Path) -> dict[str, str]:
    suite = json.loads(suite_path.read_text(encoding="utf-8"))
    mapping: dict[str, str] = {}
    for task in suite.get("tasks", []):
        tid = str(task.get("id") or task.get("task_id") or "")
        if tid:
            mapping[tid] = str(task.get("family") or NON_ALGOBENCH_FAMILY)
    return mapping


def _resolve_result_paths(specs: list[str] | None) -> list[Path]:
    patterns = specs if specs else [DEFAULT_RESULTS_GLOB]
    seen: set[Path] = set()
    out: list[Path] = []
    for spec in patterns:
        matches = sorted(glob.glob(spec))
        if not matches and Path(spec).is_file():
            matches = [spec]
        for m in matches:
            p = Path(m).resolve()
            if p not in seen:
                seen.add(p)
                out.append(p)
    out.sort(key=lambda p: p.name)
    return out


def build_paired_report(
    result_paths: list[Path],
    suite_path: Path,
    *,
    expected_count: int | None = 296,
) -> dict[str, Any]:
    """Load result JSONs, validate paired binary outcomes, and return structured report."""
    family_map = _load_suite_families(suite_path)

    runs: list[dict[str, Any]] = []
    skipped_files: list[str] = []
    ref_ids: set[str] | None = None
    ref_name = ""

    for path in sorted(result_paths, key=lambda p: p.name):
        data = json.loads(path.read_text(encoding="utf-8"))
        task_outcomes = data.get("task_outcomes")
        if not isinstance(task_outcomes, dict) or "eval_296_greedy" not in task_outcomes:
            skipped_files.append(path.name)
            continue
        raw_outcomes = task_outcomes["eval_296_greedy"]
        if not isinstance(raw_outcomes, dict):
            raise ValueError(f"{path.name}: task_outcomes.eval_296_greedy must be a JSON object")
        cur_ids = set(raw_outcomes.keys())
        if expected_count is not None and len(cur_ids) != expected_count:
            raise ValueError(
                f"{path.name}: expected {expected_count} task IDs in eval_296_greedy, "
                f"got {len(cur_ids)}"
            )
        if ref_ids is None:
            ref_ids = cur_ids
            ref_name = path.name
        elif cur_ids != ref_ids:
            missing = sorted(ref_ids - cur_ids)[:5]
            extra = sorted(cur_ids - ref_ids)[:5]
            raise ValueError(
                f"Task ID mismatch between {ref_name!r} and {path.name!r}: "
                f"missing={missing} extra={extra}"
            )
        outcomes = {
            tid: _coerce_binary(val, run_name=path.name, task_id=tid)
            for tid, val in raw_outcomes.items()
        }
        runs.append(
            {
                "name": path.name,
                "path": str(path),
                "meta": _extract_run_meta(data),
                "outcomes": outcomes,
            }
        )

    if not runs or ref_ids is None:
        raise ValueError("No result files contained task_outcomes.eval_296_greedy")

    sorted_ids = sorted(ref_ids)
    family_ids: dict[str, list[str]] = defaultdict(list)
    for tid in sorted_ids:
        fam = family_map.get(tid, NON_ALGOBENCH_FAMILY)
        family_ids[fam].append(tid)
    sorted_families = sorted(k for k in family_ids if k != NON_ALGOBENCH_FAMILY)
    if NON_ALGOBENCH_FAMILY in family_ids:
        sorted_families.append(NON_ALGOBENCH_FAMILY)

    family_totals = {fam: len(family_ids[fam]) for fam in sorted_families}

    run_summaries: list[dict[str, Any]] = []
    for run in runs:
        oc = run["outcomes"]
        solved_total = sum(oc[tid] for tid in sorted_ids)
        by_family = {fam: sum(oc[tid] for tid in family_ids[fam]) for fam in sorted_families}
        run_summaries.append(
            {
                "name": run["name"],
                "solved": solved_total,
                "total": len(sorted_ids),
                "accuracy": round(solved_total / len(sorted_ids), 6),
                "by_family": by_family,
                "meta": run["meta"],
            }
        )

    union_solved = sum(1 for tid in sorted_ids if any(r["outcomes"][tid] == 1 for r in runs))
    union_by_family = {
        fam: sum(1 for tid in family_ids[fam] if any(r["outcomes"][tid] == 1 for r in runs))
        for fam in sorted_families
    }

    pairwise: list[dict[str, Any]] = []
    for ra, rb in combinations(runs, 2):
        oa, ob = ra["outcomes"], rb["outcomes"]
        both = only_a = only_b = neither = 0
        for tid in sorted_ids:
            va, vb = oa[tid], ob[tid]
            if va and vb:
                both += 1
            elif va and not vb:
                only_a += 1
            elif not va and vb:
                only_b += 1
            else:
                neither += 1
        pairwise.append(
            {
                "run_a": ra["name"],
                "run_b": rb["name"],
                "both": both,
                "only_a": only_a,
                "only_b": only_b,
                "neither": neither,
                "exact_mcnemar_p": round(exact_mcnemar_p(only_a, only_b), 8),
            }
        )

    return {
        "schema_version": 1,
        "suite_path": str(suite_path),
        "task_count": len(sorted_ids),
        "skipped_files_without_eval_296_greedy": skipped_files,
        "families": sorted_families,
        "family_totals": family_totals,
        "runs": run_summaries,
        "union": {
            "solved": union_solved,
            "total": len(sorted_ids),
            "accuracy": round(union_solved / len(sorted_ids), 6),
            "by_family": union_by_family,
        },
        "pairwise": pairwise,
    }


def format_text_report(report: dict[str, Any]) -> str:
    """Format report deterministically as plain-text tables."""
    lines: list[str] = []
    n = report["task_count"]
    lines.append(f"Paired eval_296_greedy Report ({n} tasks, {len(report['runs'])} runs)")
    if report["skipped_files_without_eval_296_greedy"]:
        skipped = ", ".join(report["skipped_files_without_eval_296_greedy"])
        lines.append(f"Skipped (no task_outcomes.eval_296_greedy): {skipped}")
    lines.append("")

    # Per-run summary table
    lines.append("Runs & Metadata (missing/skipped preserved as 'unavailable'):")
    name_w = max(12, *(len(r["name"]) for r in report["runs"]))
    hdr = (
        f"  {'run':<{name_w}}  {'solved':>7}  {'acc':>7}  {'flex':>11}  "
        f"{'m2_c1':>11}  {'m2_c2':>11}  {'rw':>11}  {'p50_ms':>11}"
    )
    lines.append(hdr)
    lines.append("  " + "-" * (len(hdr) - 2))
    for r in report["runs"]:
        m = r["meta"]
        rw_str = (
            f"{m['real_world_bench_solved']}/{m['real_world_bench_tasks']}"
            if m["real_world_bench_solved"] != UNAVAILABLE
            and m["real_world_bench_tasks"] != UNAVAILABLE
            else UNAVAILABLE
        )
        lines.append(
            f"  {r['name']:<{name_w}}  {r['solved']:>3}/{r['total']:<3}  "
            f"{r['accuracy']:>7.4f}  {m['eval_296_flex_bo8']!s:>11}  "
            f"{m['m2_c1_strict']!s:>11}  {m['m2_c2_strict']!s:>11}  "
            f"{rw_str:>11}  {m['latency_total_p50_ms']!s:>11}"
        )
    u = report["union"]
    lines.append(f"  {'UNION':<{name_w}}  {u['solved']:>3}/{u['total']:<3}  {u['accuracy']:>7.4f}")
    lines.append("")

    # Per-family table
    lines.append("Per-Family Counts:")
    fam_w = max(12, *(len(f) for f in report["families"]))
    short_names = [r["name"].replace("_results.json", "") for r in report["runs"]]
    col_ws = [max(7, len(sn)) for sn in short_names]
    fhdr = (
        f"  {'family':<{fam_w}}  {'n':>3}  {'union':>5}"
        + "".join(f"  {sn:>{cw}}" for sn, cw in zip(short_names, col_ws, strict=True))
    )
    lines.append(fhdr)
    lines.append("  " + "-" * (len(fhdr) - 2))
    for fam in report["families"]:
        row = f"  {fam:<{fam_w}}  {report['family_totals'][fam]:>3}  {u['by_family'][fam]:>5}"
        for r, cw in zip(report["runs"], col_ws, strict=True):
            row += f"  {r['by_family'][fam]:>{cw}}"
        lines.append(row)
    lines.append("")

    # Pairwise McNemar table
    lines.append("Pairwise Comparisons (exact two-sided McNemar):")
    pw_hdr = (
        f"  {'run_a':<{name_w}}  {'run_b':<{name_w}}  "
        f"{'both':>4}  {'only_a':>6}  {'only_b':>6}  {'neither':>7}  {'p':>10}"
    )
    lines.append(pw_hdr)
    lines.append("  " + "-" * (len(pw_hdr) - 2))
    for pw in report["pairwise"]:
        lines.append(
            f"  {pw['run_a']:<{name_w}}  {pw['run_b']:<{name_w}}  "
            f"{pw['both']:>4}  {pw['only_a']:>6}  {pw['only_b']:>6}  "
            f"{pw['neither']:>7}  {pw['exact_mcnemar_p']:>10.6f}"
        )
    return "\n".join(lines)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Deterministic read-only paired report for eval_296_greedy outcomes."
    )
    parser.add_argument(
        "--results",
        nargs="+",
        default=None,
        help="Result JSON paths or globs (default: benchmarks/results/v8*.json).",
    )
    parser.add_argument(
        "--suite",
        type=Path,
        default=DEFAULT_SUITE_PATH,
        help="Path to benchmarks/algo_bench_v1/suite.json.",
    )
    parser.add_argument(
        "--expected-count",
        type=int,
        default=296,
        help="Expected number of task IDs in eval_296_greedy (default: 296).",
    )
    parser.add_argument(
        "--json",
        action="store_true",
        help="Emit deterministic JSON instead of text tables.",
    )
    args = parser.parse_args(argv)

    paths = _resolve_result_paths(args.results)
    if not paths:
        print("Error: no matching result JSON files found.", file=sys.stderr)
        return 1
    report = build_paired_report(paths, args.suite, expected_count=args.expected_count)
    if args.json:
        print(json.dumps(report, indent=2))
    else:
        print(format_text_report(report))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
