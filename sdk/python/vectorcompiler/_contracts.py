"""Shared SDK checks for execution inputs and solver evidence."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from typing import Any


def z3_proven(proof: Mapping[str, Any]) -> bool:
    """Reject sampled agreement, contradictory fields and missing provenance."""
    return (
        proof.get("formal_equivalent") is True
        and proof.get("proven_formal", True) is True
        and proof.get("equivalent", True) is True
        and proof.get("ok", True) is True
        and proof.get("solver") in ("z3", "z3 (fp-div congruence)", "z3 (QF_UFBV abstract)")
    )


def safety_outcome(report: Mapping[str, Any], kind: str) -> str:
    """Validate the single requested property, solver and aggregate result together."""
    items = report.get("contracts")
    if report.get("ok") is not True or not isinstance(items, list) or len(items) != 1:
        return "unknown"
    row = items[0]
    if (
        not isinstance(row, dict)
        or row.get("kind") != kind
        or row.get("proven_formal") is not True
        or row.get("solver") != "z3"
    ):
        return "unknown"
    if report.get("all_contracts_proven") is True and row.get("proven") is True:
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
