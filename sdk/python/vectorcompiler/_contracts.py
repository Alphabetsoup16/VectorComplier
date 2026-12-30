"""Shared SDK checks for execution inputs and solver evidence."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

MODEL_DIR = Path.home() / ".cache/vectorcompiler/models"


def z3_proven(proof: Mapping[str, Any]) -> bool:
    """Reject sampled agreement, contradictory fields and missing provenance."""
    return (
        proof.get("formal_equivalent") is True
        and proof.get("proven_formal", True) is True
        and proof.get("equivalent", True) is True
        and proof.get("ok", True) is True
        and proof.get("solver") in ("z3", "z3 (fp-div congruence)", "z3 (QF_UFBV abstract)")
    )


def evidence_domain(report: Mapping[str, Any], result_type: str) -> str:
    """Use the emitted logic when present. A concrete replay has no SMT domain."""
    logic = report.get("logic")
    rows = report.get("contracts")
    if isinstance(rows, list) and len(rows) == 1 and isinstance(rows[0], dict):
        smt = rows[0].get("smt2")
        if isinstance(smt, str) and smt.startswith("(set-logic "):
            logic = smt[len("(set-logic ") :].partition(")")[0]
    return f"{logic or 'scalar'}:{result_type}"


def safety_outcome(report: Mapping[str, Any], kind: str) -> str:
    """Validate the single requested property, solver and aggregate result together."""
    items = report.get("contracts")
    if report.get("ok") is not True or not isinstance(items, list) or len(items) != 1:
        return "unknown"
    row = items[0]
    if not isinstance(row, dict) or row.get("kind") != kind or row.get("proven_formal") is not True:
        return "unknown"
    if row.get("solver") not in ("z3", "concrete refutation"):
        return "unknown"
    if (
        report.get("all_contracts_proven") is True
        and row.get("proven") is True
        and row["solver"] == "z3"
    ):
        return "proven"
    if report.get("all_contracts_proven") is False and row.get("proven") is False:
        return "refuted"
    return "unknown"


def typed_values(params: Sequence[str], values: Sequence[int | float]) -> list[dict[str, Any]]:
    if len(params) != len(values):
        raise ValueError("Argument count does not match the Wasm signature")
    result = []
    for typ, value in zip(params, values, strict=True):
        if typ in ("i32", "i64") and not isinstance(value, int):
            raise ValueError(f"Expected integer for {typ}")
        result.append({"type": typ, "value": value})
    return result
