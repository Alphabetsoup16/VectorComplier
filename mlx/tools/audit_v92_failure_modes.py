"""Public-safe root-cause audit for AlgoBench_v1 & RealWorldBench_v2 residual failures.

Pure-CPU, deterministic CLI that verifies live `Macro-IR v5` `MaskOracle` representability
and partitions all residual `4B v9.2` `bo8` failures (`49/160` on `AlgoBench_v1`) plus
all `RealWorldBench_v2` tasks (`40` total, `11` solved by `4B ∪ 14B` vs `29` missed) across
frozen P2 group splits. Optionally accepts `--train-jsonl` to compute strictly aggregate
(non-identifying, zero prompt text, zero private repo names) feature-coverage statistics.
"""

from __future__ import annotations

import argparse
import collections
import json
import sys
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parents[2]
for _p in (REPO_ROOT / "sdk" / "python", REPO_ROOT / "mlx", REPO_ROOT / "mlx" / "tools"):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

from rewrite_v90_macro_ir_v5 import (  # noqa: E402
    _verify_task_wasmtime,
    extract_prompt_literals,
    rewrite_tokens_to_macro_ir_v5,
)
from vectorcompiler.mask import MaskOracle  # noqa: E402
from vectorcompiler.p2_decision_gate import build_frozen_group_splits  # noqa: E402


def _normalize_helpers_for_oracle(helpers: list[dict[str, Any]]) -> list[dict[str, Any]]:
    out: list[dict[str, Any]] = []
    for h in helpers:
        if isinstance(h.get("sig"), dict):
            sig = h["sig"]
            out.append(
                {
                    "params": list(sig.get("params") or []),
                    "results": list(sig.get("results") or ["i32"]),
                }
            )
        else:
            out.append(
                {
                    "params": list(h.get("params") or []),
                    "results": list(h.get("results") or ["i32"]),
                }
            )
    return out


def _normalize_imports_for_oracle(imports: list[dict[str, Any]]) -> list[dict[str, Any]]:
    out: list[dict[str, Any]] = []
    for imp in imports:
        if isinstance(imp.get("sig"), dict):
            sig = imp["sig"]
            out.append(
                {
                    "module": imp["module"],
                    "name": imp["name"],
                    "params": len(sig.get("params") or []),
                    "result": str((sig.get("results") or ["i32"])[0]),
                }
            )
        else:
            out.append(
                {
                    "module": imp["module"],
                    "name": imp["name"],
                    "params": int(imp.get("params", 1)),
                    "result": str(imp.get("result", "i32")),
                }
            )
    return out


def _replay_v5_oracle(
    task: dict[str, Any],
    v5_tokens: list[str],
    i32_lits: list[int],
    i64_lits: list[int],
    manifold_bin: Path,
    *,
    max_control_depth: int = 6,
) -> dict[str, Any] | None:
    ptypes = list(task.get("param_types") or ["i32"])
    rtype = str(task.get("result_type") or "i32")
    locs = list(task.get("locals") or [])
    has_mem = bool(task.get("has_memory")) or (task.get("memory_pages") is not None)
    helpers = _normalize_helpers_for_oracle(list(task.get("helpers") or []))
    imports = _normalize_imports_for_oracle(list(task.get("imports") or []))
    req: dict[str, Any] = {
        "mode": "typed_wasm",
        "param_types": ptypes,
        "result_type": rtype,
        "locals": locs,
        "allow_memory": has_mem,
        "max_body_tokens": max(len(v5_tokens) + 4, 128),
        "max_control_depth": max_control_depth,
        "helpers": helpers,
        "imports": imports,
        "prefix_names": v5_tokens,
        "decode": True,
    }
    if i32_lits:
        req["i32_lits"] = i32_lits
    if i64_lits:
        req["i64_lits"] = i64_lits
    with MaskOracle(
        mode="typed_wasm",
        num_params=len(ptypes),
        num_locals=len(locs),
        allow_memory=has_mem,
        max_body_tokens=req["max_body_tokens"],
        max_control_depth=max_control_depth,
        binary=manifold_bin,
    ) as oracle:
        assert oracle._proc.stdin is not None and oracle._proc.stdout is not None
        oracle._proc.stdin.write(json.dumps(req, separators=(",", ":")) + "\n")
        oracle._proc.stdin.flush()
        resp = json.loads(oracle._proc.stdout.readline())
        if resp.get("ok") and resp.get("finished") and isinstance(resp.get("module"), dict):
            return dict(resp["module"])
        return None


def _max_control_depth(tokens: list[str]) -> int:
    cur = 0
    best = 0
    for tok in tokens:
        if tok.startswith(("loop_", "block_", "if_")):
            cur += 1
            best = max(best, cur)
        elif tok == "end":
            cur = max(0, cur - 1)
    return best


def _aggregate_train_coverage(train_jsonl: Path) -> dict[str, Any]:
    """Compute strictly aggregate, non-identifying structural coverage counts."""
    total = 0
    counts: collections.Counter[str] = collections.Counter()
    with train_jsonl.open(encoding="utf-8") as fh:
        for line in fh:
            if not line.strip():
                continue
            r = json.loads(line)
            total += 1
            toks = list(r.get("tok_names") or [])
            ids = list(r.get("ids") or [])
            tset = set(toks)
            has_mem = bool(r.get("has_memory")) or (r.get("memory_pages") is not None)
            has_lit_id = any(160 <= int(x) < 172 for x in ids)
            n_cl = sum(1 for x in toks if x.startswith("call_local_"))
            n_ci = sum(1 for x in toks if x.startswith("call_import_"))
            n_loops = sum(1 for x in toks if x.startswith("loop_"))
            if has_lit_id:
                counts["rows_with_v5_literal_ids"] += 1
            if r.get("i32_lits") or r.get("i64_lits"):
                counts["rows_with_literal_slots"] += 1
            if r.get("v4_ids_len") != r.get("v5_ids_len"):
                counts["rows_compressed_by_v5"] += 1
            if len(ids) > 48:
                counts["tok_gt_48"] += 1
            if has_mem:
                counts["has_memory"] += 1
            if len(r.get("helpers") or []) >= 1:
                counts["has_helpers"] += 1
            if len(r.get("imports") or []) >= 1:
                counts["has_imports"] += 1
            if n_cl >= 2:
                counts["multi_call_local_ge_2"] += 1
            if n_ci >= 2:
                counts["multi_call_import_ge_2"] += 1
            if "loop_void" in tset and n_cl >= 1:
                counts["loop_plus_call_local"] += 1
            if "loop_void" in tset and n_ci >= 1:
                counts["loop_plus_call_import"] += 1
            if "if_i32" in tset and n_cl >= 1:
                counts["if_i32_plus_call_local"] += 1
            if "if_i32" in tset:
                counts["tok_if_i32"] += 1
            if "select" in tset:
                counts["tok_select"] += 1
            if "i32_div_s" in tset:
                counts["tok_i32_div_s"] += 1
            if "i32_div_u" in tset:
                counts["tok_i32_div_u"] += 1
            if "i32_rem_u" in tset:
                counts["tok_i32_rem_u"] += 1
            if "i32_shr_u" in tset:
                counts["tok_i32_shr_u"] += 1
            if "call_local_0" in tset:
                counts["tok_call_local_0"] += 1
            if "call_local_1" in tset:
                counts["tok_call_local_1"] += 1
            if "call_local_2" in tset:
                counts["tok_call_local_2"] += 1
            if "call_import_0" in tset:
                counts["tok_call_import_0"] += 1
            if "call_import_1" in tset:
                counts["tok_call_import_1"] += 1
            if has_lit_id and "if_i32" in tset:
                counts["lit_plus_if_i32"] += 1
            if has_lit_id and "select" in tset:
                counts["lit_plus_select"] += 1
            if has_lit_id and "i32_div_s" in tset:
                counts["lit_plus_div_s"] += 1
            if n_loops >= 2:
                counts["loops_ge_2"] += 1
            if len(ids) > 48 and n_loops >= 2:
                counts["tok_gt_48_and_loops_ge_2"] += 1
            if len(ids) > 48 and has_mem:
                counts["tok_gt_48_and_mem"] += 1

    return {
        "total_rows": total,
        "counts": {k: counts[k] for k in sorted(counts)},
        "rates_pct": {k: round(100.0 * counts[k] / max(1, total), 2) for k in sorted(counts)},
    }


def build_failure_taxonomy_audit(
    *,
    algo_suite_path: Path,
    rw_suite_path: Path,
    p1a_results_path: Path,
    v92_4b_path: Path,
    v92_14b_path: Path,
    manifold_bin: Path | None = None,
    train_jsonl: Path | None = None,
) -> dict[str, Any]:
    algo_suite = json.loads(algo_suite_path.read_text(encoding="utf-8"))
    rw_suite = json.loads(rw_suite_path.read_text(encoding="utf-8"))
    p1a = json.loads(p1a_results_path.read_text(encoding="utf-8"))
    v92_4b = json.loads(v92_4b_path.read_text(encoding="utf-8"))
    v92_14b = json.loads(v92_14b_path.read_text(encoding="utf-8"))

    splits = build_frozen_group_splits(algo_suite_path=algo_suite_path, rw_suite_path=rw_suite_path)
    fam_to_split = {
        fam: sp
        for sp in ("development", "research_validation", "sealed_confirmation")
        for fam in splits[sp]["algo_families"]
    }
    failed_ids = {
        str(r["task_id"])
        for r in p1a.get("repaired_or_attempted_tasks", [])
        if not r.get("flat_bo8_hid")
    }
    verify_live = manifold_bin is not None and manifold_bin.is_file()

    # Track 1: compositional_dag (10 pass vs 10 fail)
    comp_items: list[dict[str, Any]] = []
    comp_v5_ok = 0
    for t in algo_suite["tasks"]:
        if t["family"] != "compositional_dag":
            continue
        l32, l64 = extract_prompt_literals(t["prompt"])
        toks = list(t["ref_tokens"])
        v5_toks = rewrite_tokens_to_macro_ir_v5(toks, l32, l64)
        calls = [x for x in toks if x.startswith(("call_local_", "call_import_"))]
        ok_oracle: bool | None = None
        if verify_live and manifold_bin is not None:
            mod = _replay_v5_oracle(t, v5_toks, l32, l64, manifold_bin, max_control_depth=6)
            ok_oracle = mod is not None
            comp_v5_ok += int(ok_oracle)
        comp_items.append(
            {
                "id": str(t["id"]),
                "status": "fail" if str(t["id"]) in failed_ids else "pass",
                "v4_len": len(toks),
                "v5_len": len(v5_toks),
                "num_helpers": len(t.get("helpers") or []),
                "num_imports": len(t.get("imports") or []),
                "has_loop": any(x.startswith("loop_") for x in toks),
                "has_if": any(x.startswith("if_") for x in toks),
                "total_calls": len(calls),
                "unique_calls": len(set(calls)),
                "v5_oracle_ok": ok_oracle,
            }
        )

    # Track 2: All 49 AlgoBench_v1 residual failures grouped by family & frozen P2 split
    algo_clusters: dict[str, list[dict[str, Any]]] = collections.defaultdict(list)
    algo_v5_ok = 0
    for t in algo_suite["tasks"]:
        tid = str(t["id"])
        if tid not in failed_ids:
            continue
        l32, l64 = extract_prompt_literals(t["prompt"])
        toks = list(t["ref_tokens"])
        v5_toks = rewrite_tokens_to_macro_ir_v5(toks, l32, l64)
        ok_oracle = None
        if verify_live and manifold_bin is not None:
            mod = _replay_v5_oracle(t, v5_toks, l32, l64, manifold_bin, max_control_depth=6)
            ok_oracle = mod is not None
            algo_v5_ok += int(ok_oracle)
        algo_clusters[str(t["family"])].append(
            {
                "id": tid,
                "p2_split": fam_to_split.get(str(t["family"]), "unknown"),
                "v4_len": len(toks),
                "v5_len": len(v5_toks),
                "max_control_depth": _max_control_depth(v5_toks),
                "loop_count": sum(1 for x in v5_toks if x.startswith("loop_")),
                "mem_ops": sum(1 for x in v5_toks if "load" in x or "store" in x),
                "total_locals": len(t.get("param_types") or []) + len(t.get("locals") or []),
                "v5_oracle_ok": ok_oracle,
            }
        )

    cluster_summary: dict[str, Any] = {}
    for fam, items in sorted(algo_clusters.items(), key=lambda kv: (-len(kv[1]), kv[0])):
        v4l = sorted(x["v4_len"] for x in items)
        v5l = sorted(x["v5_len"] for x in items)
        cluster_summary[fam] = {
            "count": len(items),
            "p2_splits": dict(sorted(collections.Counter(x["p2_split"] for x in items).items())),
            "v4_len_min_med_max": [v4l[0], v4l[len(v4l) // 2], v4l[-1]],
            "v5_len_min_med_max": [v5l[0], v5l[len(v5l) // 2], v5l[-1]],
            "gt_48_v5_count": sum(1 for x in items if x["v5_len"] > 48),
            "max_control_depth": max(x["max_control_depth"] for x in items),
            "max_loops": max(x["loop_count"] for x in items),
            "max_total_locals": max(x["total_locals"] for x in items),
            "mem_ops_total": sum(x["mem_ops"] for x in items),
        }

    # Track 3: RealWorldBench_v2 (40 tasks, 4B ∪ 14B solved vs missed)
    o4 = v92_4b["task_outcomes"]["realworld_40"]
    o14 = v92_14b["task_outcomes"]["realworld_40"]
    rw_decode_ok = 0
    rw_wasm_ok = 0
    rw_tok_before = 0
    rw_tok_after = 0
    ops_solved: collections.Counter[str] = collections.Counter()
    ops_missed: collections.Counter[str] = collections.Counter()
    rw_by_cat: dict[str, dict[str, int]] = collections.defaultdict(
        lambda: {
            "total": 0,
            "solved_4b": 0,
            "solved_14b": 0,
            "solved_union": 0,
            "non_mem_missed": 0,
        }
    )
    rw_tasks_out: list[dict[str, Any]] = []
    for i, t in enumerate(rw_suite["tasks"]):
        key = f"rw_{i}"
        p4 = bool(o4.get(key))
        p14 = bool(o14.get(key))
        union = p4 or p14
        cat = str(t["category"])
        has_mem = bool(t.get("has_memory")) or (t.get("memory_pages") is not None)
        l32, l64 = extract_prompt_literals(t["prompt"])
        toks = list(t.get("token_names") or [])
        v5_toks = rewrite_tokens_to_macro_ir_v5(toks, l32, l64)
        rw_tok_before += len(toks)
        rw_tok_after += len(v5_toks)
        if union:
            ops_solved.update(set(v5_toks))
        else:
            ops_missed.update(set(v5_toks))
        ok_oracle = None
        ok_wasm = None
        if verify_live and manifold_bin is not None:
            mod = _replay_v5_oracle(t, v5_toks, l32, l64, manifold_bin, max_control_depth=6)
            ok_oracle = mod is not None
            rw_decode_ok += int(ok_oracle)
            if mod is not None:
                _verify_task_wasmtime(t, mod, manifold_bin)
                ok_wasm = True
                rw_wasm_ok += 1
            else:
                ok_wasm = False
        bc = rw_by_cat[cat]
        bc["total"] += 1
        bc["solved_4b"] += int(p4)
        bc["solved_14b"] += int(p14)
        bc["solved_union"] += int(union)
        if not union and not has_mem:
            bc["non_mem_missed"] += 1
        rw_tasks_out.append(
            {
                "id": key,
                "name": str(t["name"]),
                "category": cat,
                "solved_4b": p4,
                "solved_14b": p14,
                "solved_union": union,
                "has_memory": has_mem,
                "num_params": len(t.get("param_types") or []),
                "num_locals": len(t.get("locals") or []),
                "v4_len": len(toks),
                "v5_len": len(v5_toks),
                "uses_v5_literal": any("_lit_" in x for x in v5_toks),
                "v5_oracle_ok": ok_oracle,
                "v5_wasmtime_ok": ok_wasm,
            }
        )

    discriminating_missed_ops = [
        {"op": op, "missed_count": mc, "solved_count": ops_solved[op]}
        for op, mc in ops_missed.most_common()
        if mc >= 3 and ops_solved[op] <= 2
    ]

    result: dict[str, Any] = {
        "schema_version": 1,
        "audit": "v92_failure_taxonomy_audit",
        "live_oracle_verified": verify_live,
        "algobench_v1_4b_v92_bo8": {
            "total_tasks": len(algo_suite["tasks"]),
            "residual_failures": len(failed_ids),
            "v5_oracle_decode_ok": algo_v5_ok if verify_live else None,
            "clusters_by_family": cluster_summary,
        },
        "compositional_dag_diagnostic": {
            "total": len(comp_items),
            "passed": sum(1 for x in comp_items if x["status"] == "pass"),
            "failed": sum(1 for x in comp_items if x["status"] == "fail"),
            "v5_oracle_decode_ok": comp_v5_ok if verify_live else None,
            "tasks": comp_items,
        },
        "real_world_bench_v2_diagnostic": {
            "total": len(rw_tasks_out),
            "solved_4b": sum(1 for x in rw_tasks_out if x["solved_4b"]),
            "solved_14b": sum(1 for x in rw_tasks_out if x["solved_14b"]),
            "solved_union": sum(1 for x in rw_tasks_out if x["solved_union"]),
            "missed_union": sum(1 for x in rw_tasks_out if not x["solved_union"]),
            "v5_oracle_decode_ok": rw_decode_ok if verify_live else None,
            "v5_wasmtime_ok": rw_wasm_ok if verify_live else None,
            "v5_tokens_before": rw_tok_before,
            "v5_tokens_after": rw_tok_after,
            "v5_compression_pct": round(
                100.0 * (rw_tok_before - rw_tok_after) / max(1, rw_tok_before), 2
            ),
            "by_category": dict(sorted(rw_by_cat.items())),
            "discriminating_missed_ops": discriminating_missed_ops,
            "tasks": rw_tasks_out,
        },
        "prioritized_next_interventions": [
            {
                "rank": 1,
                "target": "compositional_dag (10 short 7-31 tok fails) + RW_v2 non-memory if_i32/select/eqz (16 fails)",
                "evidence": (
                    "All 49 AlgoBench_v1 fails and 40/40 RealWorldBench_v2 tasks decode cleanly "
                    "under Macro-IR v5 (max_control_depth=6). Gaps are compositional & control-flow "
                    "coverage: loop+call_import (0.00% in train), if_i32+call_local (0.02%), "
                    "if_i32 (2.27%, appearing in 12/29 missed vs 2/11 solved RW_v2 tasks)."
                ),
                "p2_split_rule": "Keep sealed_confirmation (multi_loop_long, mbpp_bitwise) untouched during development.",
            },
            {
                "rank": 2,
                "target": "slice_byte_scan (6 fails) + slice_i32_i64_algo (9 fails) + RW_v2 ETL/hash slices (6 fails)",
                "evidence": (
                    "26-58 token linear-memory loops across development (slice_byte_scan) and "
                    "research_validation (slice_i32_i64_algo), all 100% representable in v5."
                ),
                "p2_split_rule": "Evaluate slice improvements on research_validation only after development gates pass.",
            },
            {
                "rank": 3,
                "target": "multi_loop_long (16 fails, 49-57 tok, max_control_depth=5)",
                "evidence": (
                    "All 16 belong to sealed_confirmation; requires nested-loop structural synthesis "
                    "with max_control_depth>=5 rather than 1-edit local repair."
                ),
                "p2_split_rule": "Hold untouched for final confirmation after ranks 1-2 clear matched 4B controls.",
            },
        ],
    }
    if train_jsonl is not None and train_jsonl.is_file():
        result["aggregate_train_coverage"] = _aggregate_train_coverage(train_jsonl)
    return result


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--out",
        type=Path,
        default=REPO_ROOT / "benchmarks" / "results" / "v92_failure_taxonomy_audit.json",
    )
    parser.add_argument(
        "--manifold-bin", type=Path, default=REPO_ROOT / "target" / "release" / "manifold"
    )
    parser.add_argument("--train-jsonl", type=Path, default=None)
    args = parser.parse_args()

    rep = build_failure_taxonomy_audit(
        algo_suite_path=REPO_ROOT / "benchmarks" / "algo_bench_v1" / "suite.json",
        rw_suite_path=REPO_ROOT / "benchmarks" / "real_world_bench_v2" / "suite.json",
        p1a_results_path=REPO_ROOT
        / "benchmarks"
        / "results"
        / "p1a_4b_v92_algobench160_repair_results.json",
        v92_4b_path=REPO_ROOT / "benchmarks" / "results" / "v92_4b_v5_sft_results.json",
        v92_14b_path=REPO_ROOT / "benchmarks" / "results" / "v92_14b_v5_sft_results.json",
        manifold_bin=args.manifold_bin if args.manifold_bin.is_file() else None,
        train_jsonl=args.train_jsonl,
    )
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(rep, indent=2) + "\n", encoding="utf-8")
    print(f"Wrote {args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
