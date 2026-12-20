#!/usr/bin/env python3
"""Process-isolated scorer worker for `research_v1`.

Runs in a separate OS process from the generator, verifies the immutable Prediction
Manifest SHA-256 digest, joins strictly by opaque `request_id`, checks hidden Wasmtime
unit tests + shortcut checks + strict autonomous success, and writes `scores.jsonl`
plus `summary.json` (enforcing score-once lock on sealed cohorts).
"""

from __future__ import annotations

import argparse
import json
import os
import re
import sys
from collections import Counter
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
if str(ROOT / "sdk" / "python") not in sys.path:
    sys.path.insert(0, str(ROOT / "sdk" / "python"))

from vectorcompiler import ManifoldClient  # noqa: E402

from benchmarks.research_v1.protocol import (  # noqa: E402
    family_clustered_bootstrap_ci,
    load_protocol_manifest,
    sha256_file,
    verify_and_load_predictions,
)


def _normalize_text(s: str) -> str:
    return re.sub(r"\s+", " ", s.strip()).lower()


def _semantic_match(final_response: str, expected: str) -> bool:
    norm_resp = _normalize_text(final_response)
    norm_exp = _normalize_text(expected)
    if norm_resp == norm_exp:
        return True
    # Allow trailing punctuation or sentence-wrapped exact token/number match.
    cleaned = norm_resp.rstrip(".,;:!")
    if cleaned == norm_exp:
        return True
    return bool(
        norm_exp
        and re.search(rf"(?<![0-9a-zA-Z_]){re.escape(norm_exp)}(?![0-9a-zA-Z_])", norm_resp)
    )


def _run_hidden_cases(
    mc: ManifoldClient,
    ir: dict[str, Any] | None,
    hidden_cases: list[dict[str, Any]],
) -> tuple[int, int]:
    if not hidden_cases:
        return 0, 0
    if not isinstance(ir, dict):
        return 0, len(hidden_cases)
    passed = 0
    for case in hidden_cases:
        raw_args = case.get("args", [])
        typed_args: list[dict[str, Any]] = []
        for a in raw_args:
            if isinstance(a, dict) and "type" in a and "value" in a:
                typed_args.append(a)
            else:
                typed_args.append({"type": "i32", "value": int(a)})
        kwargs: dict[str, Any] = {"ir": ir, "typed_args": typed_args, "fuel": 200_000}
        if case.get("memory_hex") is not None:
            kwargs["memory_hex"] = str(case["memory_hex"])
        if case.get("read_memory_len") is not None:
            kwargs["read_memory_len"] = int(case["read_memory_len"])
        if case.get("expect_memory_hex") is not None:
            kwargs["expect_memory_hex"] = str(case["expect_memory_hex"])
        try:
            res = mc.run(**kwargs)
        except Exception:
            continue
        if not res.get("ok") or res.get("trapped"):
            continue
        if case.get("expect_memory_hex") is not None:
            got_hex = str(res.get("memory_hex") or "").lower()
            if got_hex == str(case["expect_memory_hex"]).lower():
                passed += 1
            continue
        got_val = (res.get("result_scalar") or {}).get("value")
        exp_val = case.get("expect")
        if got_val == exp_val:
            passed += 1
    return passed, len(hidden_cases)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Process-isolated research_v1 scorer worker")
    parser.add_argument("--pred-dir", type=Path, required=True, help="Prediction manifest dir")
    parser.add_argument("--targets", type=Path, required=True, help="Hidden targets JSONL")
    parser.add_argument("--out-dir", type=Path, required=True, help="Output score directory")
    parser.add_argument(
        "--allow-dev-rescore",
        action="store_true",
        help="Allow overwriting an existing score dir (development runs only)",
    )
    parser.add_argument("--manifold-bin", type=Path, default=None, help="Path to manifold binary")
    args = parser.parse_args(argv)

    manifest = load_protocol_manifest()
    if (args.out_dir / "scores.jsonl").exists() and not args.allow_dev_rescore:
        raise SystemExit(
            f"Refusing to overwrite locked score directory {args.out_dir} "
            "(pass --allow-dev-rescore only on development runs)."
        )

    meta, pred_rows = verify_and_load_predictions(args.pred_dir)
    if not args.targets.is_file():
        raise SystemExit(f"Hidden targets file not found: {args.targets}")

    targets_by_id: dict[str, dict[str, Any]] = {}
    for line in args.targets.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        t = json.loads(line)
        tid = str(t["request_id"])
        if tid in targets_by_id:
            raise SystemExit(f"Duplicate target request_id: {tid}")
        targets_by_id[tid] = t

    preds_by_id: dict[str, dict[str, Any]] = {}
    for row in pred_rows:
        rid = str(row["request_id"])
        if rid in preds_by_id:
            raise SystemExit(f"Duplicate prediction row for request_id {rid} (must reconcile to 1)")
        preds_by_id[rid] = row

    missing_preds = sorted(set(targets_by_id.keys()) - set(preds_by_id.keys()))
    if missing_preds:
        raise SystemExit(f"Predictions missing target request_id(s): {missing_preds[:5]}")

    m_bin = args.manifold_bin
    if m_bin is None and os.environ.get("MANIFOLD_BIN"):
        m_bin = Path(os.environ["MANIFOLD_BIN"])

    score_rows: list[dict[str, Any]] = []
    outcome_counts: Counter[str] = Counter()
    compute_autonomous_pairs: list[tuple[str, float]] = []
    compute_answer_pairs: list[tuple[str, float]] = []
    non_compute_ok = 0
    non_compute_total = 0
    upstream_rescues = 0

    with ManifoldClient(binary=m_bin) as mc:
        for rid, target in targets_by_id.items():
            pred = preds_by_id[rid]
            family = str(target.get("family") or "default")
            is_compute = bool(target.get("is_compute", True))
            expected_answer = str(target.get("expected_answer", ""))
            hidden_cases = list(target.get("hidden_cases") or [])

            final_resp = str(pred.get("final_response") or "")
            used_fallback = bool(pred.get("used_fallback", False))
            route = str(pred.get("route") or "")
            prov = str(pred.get("result_provenance") or "")
            val_status = str(pred.get("validation_status") or "")
            pred_outcome = str(pred.get("terminal_outcome") or "error")

            if not is_compute:
                non_compute_total += 1
                false_trigger = route == "latent_wasm" or prov == "live_wasmtime"
                outcome = (
                    pred_outcome
                    if pred_outcome in ("missing_asset", "timeout", "malformed_output", "error")
                    else ("bypass_false_trigger" if false_trigger else "bypass_ok")
                )
                if outcome == "bypass_ok":
                    non_compute_ok += 1
                outcome_counts[outcome] += 1
                score_rows.append(
                    {
                        "request_id": rid,
                        "family": family,
                        "is_compute": False,
                        "route": route,
                        "false_trigger": false_trigger,
                        "terminal_outcome": outcome,
                    }
                )
                continue

            exact_match = final_resp.strip() == expected_answer.strip()
            sem_match = _semantic_match(final_resp, expected_answer)
            hc_pass, hc_total = _run_hidden_cases(mc, pred.get("emitted_ir"), hidden_cases)
            hidden_ok = (hc_pass == hc_total) if hc_total > 0 else True

            if used_fallback and sem_match:
                upstream_rescues += 1

            strict_ok = (
                route == "latent_wasm"
                and val_status == "valid"
                and bool(pred.get("wasm_sha256"))
                and prov == "live_wasmtime"
                and pred.get("trap_reason") is None
                and hidden_ok
                and sem_match
                and not used_fallback
            )

            if pred_outcome in ("trap", "timeout", "missing_asset", "malformed_output", "error"):
                outcome = pred_outcome
            elif used_fallback:
                outcome = "upstream_fallback"
            elif route != "latent_wasm":
                outcome = "route_missed"
            elif val_status != "valid":
                outcome = "invalid_ir"
            elif strict_ok:
                outcome = "solved"
            else:
                outcome = "wrong_answer"

            outcome_counts[outcome] += 1
            compute_autonomous_pairs.append((family, 1.0 if strict_ok else 0.0))
            compute_answer_pairs.append((family, 1.0 if (sem_match and not used_fallback) else 0.0))
            score_rows.append(
                {
                    "request_id": rid,
                    "family": family,
                    "is_compute": True,
                    "route": route,
                    "answer_exact_match": exact_match,
                    "answer_semantic_match": sem_match,
                    "hidden_cases_passed": hc_pass,
                    "hidden_cases_total": hc_total,
                    "used_fallback": used_fallback,
                    "strict_autonomous_success": strict_ok,
                    "terminal_outcome": outcome,
                }
            )

    total_reconciled = sum(outcome_counts.values())
    if total_reconciled != len(targets_by_id):
        raise SystemExit(
            f"Reconciliation failure: outcomes={total_reconciled} != targets={len(targets_by_id)}"
        )

    args.out_dir.mkdir(parents=True, exist_ok=True)
    scores_path = args.out_dir / "scores.jsonl"
    scores_path.write_text(
        "\n".join(json.dumps(r, sort_keys=True) for r in score_rows) + "\n",
        encoding="utf-8",
    )

    summary = {
        "protocol_version": manifest["protocol_version"],
        "run_id": meta["run_id"],
        "seed": meta["seed"],
        "predictions_sha256": meta["predictions_sha256"],
        "targets_sha256": sha256_file(args.targets),
        "total_requests": len(targets_by_id),
        "reconciled_requests": total_reconciled,
        "compute_requests": len(compute_autonomous_pairs),
        "non_compute_requests": non_compute_total,
        "non_compute_bypass_ok": non_compute_ok,
        "upstream_rescues": upstream_rescues,
        "strict_autonomous_ci": family_clustered_bootstrap_ci(
            compute_autonomous_pairs,
            n_resamples=int(manifest["bootstrap_resamples"]),
            seed=int(meta["seed"]),
        ),
        "answer_accuracy_no_rescue_ci": family_clustered_bootstrap_ci(
            compute_answer_pairs,
            n_resamples=int(manifest["bootstrap_resamples"]),
            seed=int(meta["seed"]),
        ),
        "terminal_outcomes": dict(sorted(outcome_counts.items())),
    }
    (args.out_dir / "summary.json").write_text(
        json.dumps(summary, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
