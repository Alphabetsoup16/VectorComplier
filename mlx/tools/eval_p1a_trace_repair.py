#!/usr/bin/env python3
"""Deterministic CPU live-Wasmtime evaluation for Issue #23 P1a trace & local repair."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parents[2]
SDK_PATH = REPO_ROOT / "sdk" / "python"
if str(SDK_PATH) not in sys.path:
    sys.path.insert(0, str(SDK_PATH))

from vectorcompiler.client import ManifoldClient, ManifoldError  # noqa: E402
from vectorcompiler.trace_repair import (  # noqa: E402
    ALL_REPAIR_STRATEGIES,
    build_p1a_fixture_suite,
    generate_local_edits,
    localize_earliest_divergence,
    run_local_repair,
    trace_program_ir_execution,
)


def _check_hidden_cases(
    mc: ManifoldClient, ir_module: dict[str, Any], hidden_cases: list[dict[str, Any]]
) -> bool:
    for c in hidden_cases:
        try:
            res = mc.run(
                args=[int(a) for a in c["args"]],
                ir=ir_module,
                memory_hex=c.get("memory_hex"),
                fuel=50_000,
            )
        except ManifoldError:
            return False
        if not res.get("ok") or res.get("trapped") or res.get("result_i32") != c["expect"]:
            return False
    return True


def _reconstruct_selected_ir(orig_ir: dict[str, Any], selected_digest: str) -> dict[str, Any]:
    from vectorcompiler.helper_library import compute_ir_sha256

    if compute_ir_sha256(orig_ir)[:16] == selected_digest:
        return orig_ir
    for cand in generate_local_edits(orig_ir):
        if cand.ir_digest == selected_digest:
            return cand.ir_module
    return orig_ir


def _posmean_metamorphic_check(mc: ManifoldClient, ir_mod: dict[str, Any]) -> bool:
    """Appending a nonpositive value preserves the positive-mean result."""
    import struct

    base_elems = [2, 6]
    aug_elems = [2, -1, 6, 0, -5]
    r1 = mc.run(
        args=[0, len(base_elems)],
        ir=ir_mod,
        memory_hex=b"".join(struct.pack("<i", v) for v in base_elems).hex(),
        fuel=50_000,
    )
    r2 = mc.run(
        args=[0, len(aug_elems)],
        ir=ir_mod,
        memory_hex=b"".join(struct.pack("<i", v) for v in aug_elems).hex(),
        fuel=50_000,
    )
    return (
        bool(r1.get("ok"))
        and bool(r2.get("ok"))
        and not bool(r1.get("trapped"))
        and not bool(r2.get("trapped"))
        and r1.get("result_i32") == r2.get("result_i32")
    )


def build_p1a_report(*, max_candidates: int = 6, seed: int = 2301) -> dict[str, Any]:
    fixtures = build_p1a_fixture_suite()
    strategy_summary: dict[str, Any] = {}
    all_fixture_results: dict[str, list[dict[str, Any]]] = {}
    walkthroughs: dict[str, Any] = {}
    equivalent_order_check: dict[str, Any] = {}

    with ManifoldClient() as mc:
        # Explicit dev-oracle equivalent-order abstention check on reverse positive-mean loop.
        rev_fx = next(
            f for f in fixtures if f["fixture_id"] == "posmean_control_equivalent_reverse"
        )
        fwd_fx = next(f for f in fixtures if f["fixture_id"] == "posmean_control_clean")
        tr_fwd = trace_program_ir_execution(
            mc,
            fwd_fx["ir_module"],
            args=fwd_fx["public_cases"][0]["args"],
            memory_hex=fwd_fx["public_cases"][0]["memory_hex"],
            local_names=fwd_fx["local_names"],
            evidence_source="dev_oracle",
        )
        tr_rev = trace_program_ir_execution(
            mc,
            rev_fx["ir_module"],
            args=rev_fx["public_cases"][0]["args"],
            memory_hex=rev_fx["public_cases"][0]["memory_hex"],
            local_names=rev_fx["local_names"],
            evidence_source="dev_oracle",
        )
        fwd_states = [
            {k: int(v) for k, v in ev.observations.items() if isinstance(v, int)}
            for ev in tr_fwd.events
            if ev.event == "loop_iter"
        ]
        eq_div = localize_earliest_divergence(
            tr_rev,
            expected_value=fwd_fx["public_cases"][0]["expect"],
            dev_oracle_states=fwd_states,
            evidence_source="dev_oracle",
        )
        equivalent_order_check = {
            "fixture_id": rev_fx["fixture_id"],
            "trace_matches_wasmtime": tr_rev.trace_matches_wasmtime,
            "alignment_status": eq_div.alignment_status,
            "aligned": eq_div.aligned,
            "detail": eq_div.detail,
        }

        for strat in ALL_REPAIR_STRATEGIES:
            rows: list[dict[str, Any]] = []
            single_total = 0
            single_pub_ok = 0
            single_hid_ok = 0
            loc_correct = 0
            loc_total = 0
            abstained_cnt = 0
            false_edits = 0
            new_wrong_accepts = 0
            total_trace_calls = 0
            total_wasm_calls = 0
            total_edits_tried = 0
            peak_trace_bytes = 0
            two_bug_pub_ok = 0

            for fx in fixtures:
                # Strictly strip hidden_cases before handing fixture to repair!
                pub_fx = {k: v for k, v in fx.items() if k != "hidden_cases"}
                meta_fn = _posmean_metamorphic_check if fx["task_kind"] == "positive_mean" else None
                rep = run_local_repair(
                    mc,
                    pub_fx,
                    strategy=strat,
                    max_candidates=max_candidates,
                    seed=seed,
                    metamorphic_check_fn=meta_fn,
                )
                sel_ir = _reconstruct_selected_ir(fx["ir_module"], rep.selected_digest)
                hid_ok = _check_hidden_cases(mc, sel_ir, list(fx["hidden_cases"]))

                if fx["kind"] == "single_bug":
                    single_total += 1
                    single_pub_ok += int(rep.repaired_public_passed)
                    single_hid_ok += int(hid_ok)
                    if rep.localization is not None:
                        loc_total += 1
                        if fx["dev_known_edit_kind"] in rep.localization.suggested_edit_kinds:
                            loc_correct += 1
                elif fx["kind"] in ("clean_control", "equivalent_control"):
                    if rep.edit_count_tried > 0 or rep.applied_edit_kind is not None:
                        false_edits += 1
                elif fx["kind"] == "two_bug_control":
                    two_bug_pub_ok += int(rep.repaired_public_passed)

                if rep.repaired_public_passed and not hid_ok:
                    new_wrong_accepts += 1
                if rep.abstained:
                    abstained_cnt += 1
                total_trace_calls += rep.trace_calls
                total_wasm_calls += rep.wasmtime_calls
                total_edits_tried += rep.edit_count_tried
                peak_trace_bytes = max(peak_trace_bytes, rep.peak_trace_bytes)

                row = {
                    **rep.to_dict(),
                    "kind": fx["kind"],
                    "group": fx["group"],
                    "hidden_passed": hid_ok,
                }
                rows.append(row)
                if strat == "trace_directed_repair" and fx["fixture_id"] in (
                    "posmean_bug_a_counter_on_nonpositive",
                    "posmean_bug_b_div_by_length",
                ):
                    walkthroughs[fx["fixture_id"]] = rep.walkthrough

            all_fixture_results[strat] = rows
            strategy_summary[strat] = {
                "fixtures_total": len(fixtures),
                "single_bug_total": single_total,
                "single_bug_public_solved": single_pub_ok,
                "single_bug_hidden_solved": single_hid_ok,
                "two_bug_single_step_solved": two_bug_pub_ok,
                "localization_hits": loc_correct,
                "localization_total": loc_total,
                "abstained_count": abstained_cnt,
                "false_edits_on_clean_controls": false_edits,
                "new_wrong_accepts": new_wrong_accepts,
                "total_edits_tried": total_edits_tried,
                "total_trace_calls": total_trace_calls,
                "total_wasmtime_calls": total_wasm_calls,
                "peak_trace_bytes": peak_trace_bytes,
            }

    return {
        "schema_version": 1,
        "evaluation": "issue23_p1a_trace_repair_vertical_slice",
        "max_candidates": max_candidates,
        "seed": seed,
        "fixture_count": len(fixtures),
        "equivalent_order_dev_oracle_check": equivalent_order_check,
        "positive_mean_walkthroughs": walkthroughs,
        "strategy_summary": strategy_summary,
        "results_by_strategy": all_fixture_results,
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--max-candidates", type=int, default=6)
    parser.add_argument("--seed", type=int, default=2301)
    parser.add_argument(
        "--out",
        type=Path,
        default=REPO_ROOT / "benchmarks" / "results" / "p1a_trace_repair_vertical_slice.json",
    )
    args = parser.parse_args(argv)
    rep = build_p1a_report(max_candidates=args.max_candidates, seed=args.seed)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(rep, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print(f"Wrote {args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
