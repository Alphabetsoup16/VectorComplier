"""Bounded intermediate execution tracing and trace-directed local repair (Issue #23 P1a).

Pure-stdlib module (with `ManifoldClient` for live uninstrumented Wasmtime verification):
- Uninstrumented execution always runs first in live Wasmtime on fresh isolated state.
- Escalated tracing runs ONLY on failing public witnesses using a bounded Program IR v2
  structured evaluator supporting loops, linear memory, and local helper calls (since
  `ManifoldClient.run(..., trace=True)` supports scalar straight-line i32 only).
- Enforces event/byte caps via a ring buffer, never persists raw prompts or memory hex,
  and checks trace fidelity against uninstrumented Wasmtime before allowing any repair.
- Cleanly separates `deployable_public` evidence (public cases + metamorphic checks) from
  `dev_oracle` development reference states (including equivalent-order abstention).
- Compares 5 strategies at equal candidate budget: `no_repair`, `current_repair`,
  `equal_budget_random_edits`, `trace_directed_repair`, `dev_oracle_fault_location`.
"""

from __future__ import annotations

import copy
import json
import random
import struct
from collections.abc import Callable, Sequence
from dataclasses import asdict, dataclass, field
from typing import Any, Literal

from .client import ManifoldClient, ManifoldError
from .helper_library import compute_ir_sha256

TRACE_SCHEMA_VERSION = 1

EvidenceSource = Literal["deployable_public", "dev_oracle"]
EditKind = Literal[
    "operand_binding",
    "comparator",
    "loop_bound",
    "accumulator_update",
    "return_value",
]
RepairStrategy = Literal[
    "no_repair",
    "current_repair",
    "equal_budget_random_edits",
    "trace_directed_repair",
    "dev_oracle_fault_location",
]

ALL_EDIT_KINDS: tuple[EditKind, ...] = (
    "operand_binding",
    "comparator",
    "loop_bound",
    "accumulator_update",
    "return_value",
)
ALL_REPAIR_STRATEGIES: tuple[RepairStrategy, ...] = (
    "no_repair",
    "current_repair",
    "equal_budget_random_edits",
    "trace_directed_repair",
    "dev_oracle_fault_location",
)


def _i32(v: int) -> int:
    u = int(v) & 0xFFFFFFFF
    return u - 0x100000000 if u >= 0x80000000 else u


def _u32(v: int) -> int:
    return int(v) & 0xFFFFFFFF


def _i64(v: int) -> int:
    u = int(v) & 0xFFFFFFFFFFFFFFFF
    return u - 0x10000000000000000 if u >= 0x8000000000000000 else u


def _trunc_div_i32(num: int, den: int) -> int:
    a, b = _i32(num), _i32(den)
    if b == 0:
        raise ZeroDivisionError("integer divide by zero")
    q = abs(a) // abs(b)
    return _i32(-q if (a < 0) ^ (b < 0) else q)


def _trunc_rem_i32(num: int, den: int) -> int:
    a, b = _i32(num), _i32(den)
    if b == 0:
        raise ZeroDivisionError("integer divide by zero")
    r = abs(a) % abs(b)
    return _i32(-r if a < 0 else r)


def _encode_i32_array(vals: Sequence[int]) -> str:
    return b"".join(struct.pack("<i", _i32(v)) for v in vals).hex()


class _SignalBreak(Exception):
    def __init__(self, depth: int) -> None:
        self.depth = depth


class _SignalReturn(Exception):
    pass


class _EvalTrap(Exception):
    def __init__(self, kind: str, detail: str, site_path: str = "") -> None:
        super().__init__(detail)
        self.kind = kind
        self.detail = detail
        self.site_path = site_path


@dataclass(frozen=True, slots=True)
class CaseWitnessRecord:
    """Single coherent outcome record for one concrete case (never mixes fields across cases)."""

    case_index: int
    case_handle: str
    outcome_kind: Literal["pass", "wrong_output", "trap", "invalid_ir", "error"]
    expected: Any
    observed: Any
    trapped: bool
    trap_category: str
    trap_reason: str
    stage: str = "root"

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def classify_trap_category(reason: str, *, is_error: bool = False) -> str:
    """Map raw Wasmtime/runtime trap or error text to a comparable canonical category."""
    low = str(reason or "").strip().lower()
    if not low:
        return "transport_error" if is_error else "trap_other"
    if (
        "invalid" in low
        or "validation" in low
        or "lower" in low
        or "compile" in low
        or "malformed" in low
    ):
        return "invalid_module"
    if "fuel" in low or "exhaust" in low or "step limit" in low:
        return "trap_fuel"
    if "divide by zero" in low or "division by zero" in low or "rem by zero" in low:
        return "div_by_zero"
    if "overflow" in low:
        return "int_overflow"
    if "out of bounds" in low or "oob" in low or "memory" in low:
        return "oob_memory"
    if "missing result" in low:
        return "missing_result"
    if "transport" in low or "broken pipe" in low or "timeout" in low or "eof" in low:
        return "transport_error"
    if is_error:
        return "transport_error"
    return "trap_other"


def aggregate_case_outcomes(case_outcomes: Sequence[dict[str, Any]]) -> dict[str, Any]:
    """Aggregate per-case outcomes while preserving ONE coherent failing witness record.

    Fixes mixed-case aggregation where `first_fail_idx` could come from case 0 (wrong_output)
    while `trap_reason` came from case 1 (trap_fuel).
    """
    total = len(case_outcomes)
    passed = 0
    wrong_output_count = 0
    trapped_count = 0
    error_count = 0
    trap_categories: dict[str, int] = {}
    witness: CaseWitnessRecord | None = None

    for pos, raw in enumerate(case_outcomes):
        idx = int(raw.get("case_index", pos))
        ok = bool(raw.get("passed", False))
        is_err = bool(raw.get("error")) and not bool(raw.get("trapped", False))
        is_trap = bool(raw.get("trapped", False))
        reason = str(raw.get("trap_reason") or raw.get("error") or "")
        if ok and not is_trap and not is_err:
            passed += 1
            continue
        if is_trap:
            trapped_count += 1
            cat = classify_trap_category(reason, is_error=False)
            trap_categories[cat] = trap_categories.get(cat, 0) + 1
            outcome_kind: Literal["pass", "wrong_output", "trap", "invalid_ir", "error"] = "trap"
        elif is_err:
            error_count += 1
            cat = classify_trap_category(reason, is_error=True)
            trap_categories[cat] = trap_categories.get(cat, 0) + 1
            outcome_kind = "invalid_ir" if cat == "invalid_module" else "error"
        else:
            wrong_output_count += 1
            cat = "none"
            outcome_kind = "wrong_output"

        if witness is None:
            witness = CaseWitnessRecord(
                case_index=idx,
                case_handle=str(raw.get("case_handle") or f"case_{idx}"),
                outcome_kind=outcome_kind,
                expected=raw.get("expected"),
                observed=raw.get("observed"),
                trapped=is_trap or is_err,
                trap_category=cat,
                trap_reason=reason,
                stage=str(raw.get("stage") or "root"),
            )

    w_dict = witness.to_dict() if witness is not None else None
    return {
        "all_passed": total > 0 and passed == total,
        "passed": passed,
        "total": total,
        "wrong_output_count": wrong_output_count,
        "trapped_count": trapped_count,
        "error_count": error_count,
        "trap_categories": dict(sorted(trap_categories.items())),
        "any_case_trapped": (trapped_count + error_count) > 0,
        "witness": w_dict,
        # Witness-coherent legacy summary fields (never mixed across cases).
        "first_fail_idx": witness.case_index if witness is not None else None,
        "trapped": bool(witness.trapped) if witness is not None else False,
        "trap_category": witness.trap_category if witness is not None else "none",
        "trap_reason": witness.trap_reason if witness is not None else "",
    }


def _extract_checked_i32_val(raw: Any) -> int | None:
    """Strictly extract a signed i32 integer without coercing bool/float/i64/f32 or wrapping."""
    if isinstance(raw, bool):
        return None
    if isinstance(raw, int):
        if raw < -0x80000000 or raw > 0x7FFFFFFF:
            return None
        return raw
    if isinstance(raw, dict):
        if str(raw.get("type") or "") != "i32":
            return None
        val = raw.get("value")
        if isinstance(val, bool) or not isinstance(val, int):
            return None
        if val < -0x80000000 or val > 0x7FFFFFFF:
            return None
        return val
    return None


def normalize_i32_public_case(
    ir_module: dict[str, Any],
    case: dict[str, Any],
) -> tuple[list[int] | None, int | None, str | None, str]:
    """Validate checked i32-in/i32-out signature and normalize one public case without coercion.

    Returns `(i32_args, expect_i32, memory_hex, status_reason)`.
    """
    if not isinstance(ir_module, dict) or not isinstance(ir_module.get("func"), dict):
        return None, None, None, "invalid_module"
    if ir_module.get("imports"):
        return None, None, None, "unsupported_import"
    sig = (ir_module.get("func") or {}).get("sig") or {}
    params = list(sig.get("params") or [])
    results = list(sig.get("results") or [])
    if any(str(p) != "i32" for p in params) or results != ["i32"]:
        return None, None, None, "unsupported_signature"

    raw_args = case.get("args")
    if not isinstance(raw_args, list) or len(raw_args) != len(params):
        return None, None, None, "unsupported_signature"
    norm_args: list[int] = []
    for item in raw_args:
        v = _extract_checked_i32_val(item)
        if v is None:
            return None, None, None, "unsupported_signature"
        norm_args.append(v)

    expect_val = _extract_checked_i32_val(case.get("expect"))
    if case.get("expect") is not None and expect_val is None:
        return None, None, None, "unsupported_signature"

    mem_hex = case.get("memory_hex")
    if mem_hex is not None and not isinstance(mem_hex, str):
        return None, None, None, "unsupported_signature"
    return norm_args, expect_val, mem_hex, "ok"


@dataclass(frozen=True, slots=True)
class TraceEvent:
    """One bounded structured observation emitted during Program IR v2 tracing."""

    seq: int
    stage: str
    logical_index: int
    event: str
    observations: dict[str, int | str | bool]
    site_path: str = ""
    invocation_id: int = 0
    loop_coords: tuple[int, ...] = ()

    def to_dict(self) -> dict[str, Any]:
        out: dict[str, Any] = {
            "seq": self.seq,
            "stage": self.stage,
            "logical_index": self.logical_index,
            "event": self.event,
            "observations": dict(self.observations),
        }
        if self.site_path:
            out["site_path"] = self.site_path
        if self.invocation_id:
            out["invocation_id"] = self.invocation_id
        if self.loop_coords:
            out["loop_coords"] = list(self.loop_coords)
        return out


@dataclass(frozen=True, slots=True)
class ExecutionTrace:
    """Bounded, privacy-safe trace record with Wasmtime fidelity verification."""

    schema_version: int
    program_digest: str
    contract_digest: str
    case_handle: str
    evidence_source: EvidenceSource
    truncated: bool
    events_dropped: int
    peak_bytes: int
    fuel_used: int
    trapped: bool
    trap_kind: str
    final_value: int | None
    trace_matches_wasmtime: bool
    events: tuple[TraceEvent, ...]
    trace_status: str = "ok"
    unavailable_reason: str = ""
    wasm_trap_category: str = "none"
    evicted_prefix_unknown: bool = False

    def to_dict(self) -> dict[str, Any]:
        out: dict[str, Any] = {
            "schema_version": self.schema_version,
            "program_digest": self.program_digest,
            "contract_digest": self.contract_digest,
            "case_handle": self.case_handle,
            "evidence_source": self.evidence_source,
            "truncated": self.truncated,
            "events_dropped": self.events_dropped,
            "peak_bytes": self.peak_bytes,
            "fuel_used": self.fuel_used,
            "trapped": self.trapped,
            "trap_kind": self.trap_kind,
            "final_value": self.final_value,
            "trace_matches_wasmtime": self.trace_matches_wasmtime,
            "events": [e.to_dict() for e in self.events],
        }
        if self.trace_status != "ok":
            out["trace_status"] = self.trace_status
        if self.unavailable_reason:
            out["unavailable_reason"] = self.unavailable_reason
        if self.wasm_trap_category != "none":
            out["wasm_trap_category"] = self.wasm_trap_category
        if self.evicted_prefix_unknown:
            out["evicted_prefix_unknown"] = self.evicted_prefix_unknown
        return out


@dataclass(frozen=True, slots=True)
class DivergenceReport:
    """Result of semantic trace alignment and earliest-divergence localization."""

    aligned: bool
    alignment_status: str
    evidence_source: EvidenceSource
    earliest_event_seq: int | None
    earliest_logical_index: int | None
    discrepancy_kind: str
    suggested_edit_kinds: tuple[EditKind, ...]
    detail: str

    def to_dict(self) -> dict[str, Any]:
        return {
            "aligned": self.aligned,
            "alignment_status": self.alignment_status,
            "evidence_source": self.evidence_source,
            "earliest_event_seq": self.earliest_event_seq,
            "earliest_logical_index": self.earliest_logical_index,
            "discrepancy_kind": self.discrepancy_kind,
            "suggested_edit_kinds": list(self.suggested_edit_kinds),
            "detail": self.detail,
        }


@dataclass(frozen=True, slots=True)
class LocalEditCandidate:
    """Single typed local IR edit targeting one instruction site."""

    edit_kind: EditKind
    description: str
    site_path: str
    ir_module: dict[str, Any]
    ir_digest: str


@dataclass(frozen=True, slots=True)
class RepairResult:
    """Outcome of running one repair strategy on a single fixture (public-only selection)."""

    fixture_id: str
    strategy: RepairStrategy
    initial_public_passed: bool
    repaired_public_passed: bool
    evidence_status: str
    edit_count_tried: int
    trace_calls: int
    wasmtime_calls: int
    peak_trace_bytes: int
    selected_digest: str
    applied_edit_kind: str | None
    applied_edit_description: str | None
    localization: DivergenceReport | None
    abstained: bool
    false_edit: bool
    walkthrough: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return {
            "fixture_id": self.fixture_id,
            "strategy": self.strategy,
            "initial_public_passed": self.initial_public_passed,
            "repaired_public_passed": self.repaired_public_passed,
            "evidence_status": self.evidence_status,
            "edit_count_tried": self.edit_count_tried,
            "trace_calls": self.trace_calls,
            "wasmtime_calls": self.wasmtime_calls,
            "peak_trace_bytes": self.peak_trace_bytes,
            "selected_digest": self.selected_digest,
            "applied_edit_kind": self.applied_edit_kind,
            "applied_edit_description": self.applied_edit_description,
            "localization": self.localization.to_dict() if self.localization else None,
            "abstained": self.abstained,
            "false_edit": self.false_edit,
            "walkthrough": self.walkthrough,
        }


def _snapshot_locals(
    locals_vec: list[int],
    local_names: Sequence[str] | None,
) -> dict[str, int | str | bool]:
    out: dict[str, int | str | bool] = {}
    for idx, val in enumerate(locals_vec):
        name = local_names[idx] if (local_names and idx < len(local_names)) else f"l{idx}"
        out[str(name)] = int(val)
    return out


class _BoundedTraceBuffer:
    def __init__(
        self,
        *,
        max_events: int,
        max_bytes: int,
        truncation_policy: Literal["drop_tail", "ring_evict_prefix"] = "drop_tail",
    ) -> None:
        self._max_events = max(1, int(max_events))
        self._max_bytes = max(128, int(max_bytes))
        self._truncation_policy = truncation_policy
        self._events: list[TraceEvent] = []
        self._event_sizes: list[int] = []
        self._cur_bytes = 0
        self.peak_bytes = 0
        self.events_dropped = 0
        self.truncated = False
        self.evicted_prefix_unknown = False
        self._seq = 0

    def emit(
        self,
        *,
        stage: str,
        logical_index: int,
        event: str,
        observations: dict[str, int | str | bool],
        site_path: str = "",
        invocation_id: int = 0,
        loop_coords: tuple[int, ...] = (),
    ) -> None:
        ev = TraceEvent(
            seq=self._seq,
            stage=stage,
            logical_index=int(logical_index),
            event=event,
            observations=dict(observations),
            site_path=site_path,
            invocation_id=invocation_id,
            loop_coords=loop_coords,
        )
        self._seq += 1
        encoded_len = len(
            json.dumps(ev.to_dict(), sort_keys=True, separators=(",", ":")).encode("utf-8")
        )
        if self._truncation_policy == "ring_evict_prefix":
            while self._events and (
                len(self._events) >= self._max_events
                or self._cur_bytes + encoded_len > self._max_bytes
            ):
                self._events.pop(0)
                self._cur_bytes -= self._event_sizes.pop(0)
                self.events_dropped += 1
                self.truncated = True
                self.evicted_prefix_unknown = True
            if self._cur_bytes + encoded_len > self._max_bytes:
                self.events_dropped += 1
                self.truncated = True
                self.evicted_prefix_unknown = True
                return
        elif (
            len(self._events) >= self._max_events or self._cur_bytes + encoded_len > self._max_bytes
        ):
            self.truncated = True
            self.events_dropped += 1
            return
        self._events.append(ev)
        self._event_sizes.append(encoded_len)
        self._cur_bytes += encoded_len
        if self._cur_bytes > self.peak_bytes:
            self.peak_bytes = self._cur_bytes

    def freeze(self) -> tuple[TraceEvent, ...]:
        return tuple(self._events)


def _rotl32(a: int, b: int) -> int:
    u, k = _u32(a), _u32(b) & 31
    return _i32(((u << k) | (u >> ((32 - k) & 31))) & 0xFFFFFFFF)


def _rotr32(a: int, b: int) -> int:
    u, k = _u32(a), _u32(b) & 31
    return _i32(((u >> k) | (u << ((32 - k) & 31))) & 0xFFFFFFFF)


def _clz32(a: int) -> int:
    u = _u32(a)
    return 32 if u == 0 else 32 - u.bit_length()


def _ctz32(a: int) -> int:
    u = _u32(a)
    if u == 0:
        return 32
    return (u & -u).bit_length() - 1


def _eval_ir_body(
    body: Sequence[dict[str, Any]],
    *,
    locals_vec: list[int],
    stack: list[int],
    mem: bytearray,
    helpers: Sequence[dict[str, Any]],
    buf: _BoundedTraceBuffer,
    stage: str,
    local_names: Sequence[str] | None,
    fuel_state: list[int],
    loop_iter_counter: list[int],
    site_prefix: str = "body",
    loop_coords: tuple[int, ...] = (),
    invocation_counter: list[int] | None = None,
    invocation_id: int = 0,
    include_site_coords: bool = False,
    mem_write_end: list[int] | None = None,
) -> None:
    inv_ctr = invocation_counter if invocation_counter is not None else [0]
    for idx, node in enumerate(body):
        cur_site = f"{site_prefix}[{idx}]"
        fuel_state[0] += 1
        if fuel_state[0] > fuel_state[1]:
            raise _EvalTrap("trap_fuel", "fuel exhausted in trace evaluator", site_path=cur_site)
        op = str(node.get("op") or "")
        if op == "i32_const":
            stack.append(_i32(int(node["value"])))
        elif op == "i64_const":
            stack.append(_i64(int(node["value"])))
        elif op == "local_get":
            stack.append(locals_vec[int(node["index"])])
        elif op == "local_set":
            lidx = int(node["index"])
            locals_vec[lidx] = stack.pop()
        elif op == "drop":
            stack.pop()
        elif op == "select":
            cond = stack.pop()
            val_b = stack.pop()
            val_a = stack.pop()
            stack.append(val_a if cond != 0 else val_b)
        elif op == "i32_add":
            b, a = stack.pop(), stack.pop()
            stack.append(_i32(a + b))
        elif op == "i32_sub":
            b, a = stack.pop(), stack.pop()
            stack.append(_i32(a - b))
        elif op == "i32_mul":
            b, a = stack.pop(), stack.pop()
            stack.append(_i32(a * b))
        elif op == "i32_div_s":
            b, a = stack.pop(), stack.pop()
            if _i32(b) == 0:
                raise _EvalTrap("div_by_zero", "integer divide by zero", site_path=cur_site)
            if _i32(a) == -0x80000000 and _i32(b) == -1:
                raise _EvalTrap("int_overflow", "signed i32 division overflow", site_path=cur_site)
            stack.append(_trunc_div_i32(a, b))
        elif op == "i32_div_u":
            b, a = stack.pop(), stack.pop()
            if _u32(b) == 0:
                raise _EvalTrap("div_by_zero", "integer divide by zero", site_path=cur_site)
            stack.append(_i32(_u32(a) // _u32(b)))
        elif op == "i32_rem_s":
            b, a = stack.pop(), stack.pop()
            if _i32(b) == 0:
                raise _EvalTrap("div_by_zero", "integer remainder by zero", site_path=cur_site)
            stack.append(_trunc_rem_i32(a, b))
        elif op == "i32_rem_u":
            b, a = stack.pop(), stack.pop()
            if _u32(b) == 0:
                raise _EvalTrap("div_by_zero", "integer remainder by zero", site_path=cur_site)
            stack.append(_i32(_u32(a) % _u32(b)))
        elif op == "i32_and":
            b, a = stack.pop(), stack.pop()
            stack.append(_i32(a & b))
        elif op == "i32_or":
            b, a = stack.pop(), stack.pop()
            stack.append(_i32(a | b))
        elif op == "i32_xor":
            b, a = stack.pop(), stack.pop()
            stack.append(_i32(a ^ b))
        elif op == "i32_shl":
            b, a = stack.pop(), stack.pop()
            stack.append(_i32(a << (b & 31)))
        elif op == "i32_shr_s":
            b, a = stack.pop(), stack.pop()
            stack.append(_i32(_i32(a) >> (b & 31)))
        elif op == "i32_shr_u":
            b, a = stack.pop(), stack.pop()
            stack.append(_i32(_u32(a) >> (b & 31)))
        elif op == "i32_rotl":
            b, a = stack.pop(), stack.pop()
            stack.append(_rotl32(a, b))
        elif op == "i32_rotr":
            b, a = stack.pop(), stack.pop()
            stack.append(_rotr32(a, b))
        elif op == "i32_clz":
            stack.append(_clz32(stack.pop()))
        elif op == "i32_ctz":
            stack.append(_ctz32(stack.pop()))
        elif op == "i32_popcnt":
            stack.append(bin(_u32(stack.pop())).count("1"))
        elif op == "i32_eq":
            b, a = stack.pop(), stack.pop()
            stack.append(1 if _i32(a) == _i32(b) else 0)
        elif op == "i32_ne":
            b, a = stack.pop(), stack.pop()
            stack.append(1 if _i32(a) != _i32(b) else 0)
        elif op == "i32_eqz":
            a = stack.pop()
            stack.append(1 if _i32(a) == 0 else 0)
        elif op == "i32_lt_s":
            b, a = stack.pop(), stack.pop()
            stack.append(1 if _i32(a) < _i32(b) else 0)
        elif op == "i32_lt_u":
            b, a = stack.pop(), stack.pop()
            stack.append(1 if _u32(a) < _u32(b) else 0)
        elif op == "i32_gt_s":
            b, a = stack.pop(), stack.pop()
            stack.append(1 if _i32(a) > _i32(b) else 0)
        elif op == "i32_gt_u":
            b, a = stack.pop(), stack.pop()
            stack.append(1 if _u32(a) > _u32(b) else 0)
        elif op == "i32_le_s":
            b, a = stack.pop(), stack.pop()
            stack.append(1 if _i32(a) <= _i32(b) else 0)
        elif op == "i32_le_u":
            b, a = stack.pop(), stack.pop()
            stack.append(1 if _u32(a) <= _u32(b) else 0)
        elif op == "i32_ge_s":
            b, a = stack.pop(), stack.pop()
            stack.append(1 if _i32(a) >= _i32(b) else 0)
        elif op == "i32_ge_u":
            b, a = stack.pop(), stack.pop()
            stack.append(1 if _u32(a) >= _u32(b) else 0)
        elif op == "i64_add":
            b, a = stack.pop(), stack.pop()
            stack.append(_i64(a + b))
        elif op == "i64_sub":
            b, a = stack.pop(), stack.pop()
            stack.append(_i64(a - b))
        elif op == "i64_mul":
            b, a = stack.pop(), stack.pop()
            stack.append(_i64(a * b))
        elif op == "i64_extend_i32_s":
            stack.append(_i64(_i32(stack.pop())))
        elif op == "i32_wrap_i64":
            stack.append(_i32(stack.pop()))
        elif op == "i32_load":
            addr = stack.pop() + int(node.get("offset", 0))
            if addr < 0 or addr + 4 > len(mem):
                raise _EvalTrap("oob_memory", f"i32_load oob at {addr}", site_path=cur_site)
            stack.append(int(struct.unpack_from("<i", mem, addr)[0]))
        elif op == "i32_store":
            val = stack.pop()
            addr = stack.pop() + int(node.get("offset", 0))
            if addr < 0 or addr + 4 > len(mem):
                raise _EvalTrap("oob_memory", f"i32_store oob at {addr}", site_path=cur_site)
            struct.pack_into("<i", mem, addr, _i32(val))
            if mem_write_end is not None and addr + 4 > mem_write_end[0]:
                mem_write_end[0] = addr + 4
            buf.emit(
                stage=stage,
                logical_index=loop_iter_counter[0],
                event="memory_write",
                observations={"addr": addr, "value": _i32(val)},
                site_path=cur_site if include_site_coords else "",
                invocation_id=invocation_id if include_site_coords else 0,
                loop_coords=loop_coords if include_site_coords else (),
            )
        elif op == "i32_load8_u":
            addr = stack.pop() + int(node.get("offset", 0))
            if addr < 0 or addr + 1 > len(mem):
                raise _EvalTrap("oob_memory", f"i32_load8_u oob at {addr}", site_path=cur_site)
            stack.append(int(mem[addr]))
        elif op == "i32_store8":
            val = stack.pop()
            addr = stack.pop() + int(node.get("offset", 0))
            if addr < 0 or addr + 1 > len(mem):
                raise _EvalTrap("oob_memory", f"i32_store8 oob at {addr}", site_path=cur_site)
            mem[addr] = int(val) & 0xFF
            if mem_write_end is not None and addr + 1 > mem_write_end[0]:
                mem_write_end[0] = addr + 1
            buf.emit(
                stage=stage,
                logical_index=loop_iter_counter[0],
                event="memory_write",
                observations={"addr": addr, "value": int(mem[addr])},
                site_path=cur_site if include_site_coords else "",
                invocation_id=invocation_id if include_site_coords else 0,
                loop_coords=loop_coords if include_site_coords else (),
            )
        elif op == "block":
            try:
                _eval_ir_body(
                    node.get("body") or [],
                    locals_vec=locals_vec,
                    stack=stack,
                    mem=mem,
                    helpers=helpers,
                    buf=buf,
                    stage=stage,
                    local_names=local_names,
                    fuel_state=fuel_state,
                    loop_iter_counter=loop_iter_counter,
                    site_prefix=f"{cur_site}.body",
                    loop_coords=loop_coords,
                    invocation_counter=inv_ctr,
                    invocation_id=invocation_id,
                    include_site_coords=include_site_coords,
                    mem_write_end=mem_write_end,
                )
            except _SignalBreak as br:
                if br.depth > 0:
                    raise _SignalBreak(br.depth - 1) from None
        elif op == "loop":
            sub = node.get("body") or []
            local_iter = 0
            while True:
                iter_idx = loop_iter_counter[0]
                loop_iter_counter[0] += 1
                nested_coords = (*loop_coords, local_iter)
                local_iter += 1
                buf.emit(
                    stage=stage,
                    logical_index=iter_idx,
                    event="loop_iter",
                    observations=_snapshot_locals(locals_vec, local_names),
                    site_path=cur_site if include_site_coords else "",
                    invocation_id=invocation_id if include_site_coords else 0,
                    loop_coords=nested_coords if include_site_coords else (),
                )
                try:
                    _eval_ir_body(
                        sub,
                        locals_vec=locals_vec,
                        stack=stack,
                        mem=mem,
                        helpers=helpers,
                        buf=buf,
                        stage=stage,
                        local_names=local_names,
                        fuel_state=fuel_state,
                        loop_iter_counter=loop_iter_counter,
                        site_prefix=f"{cur_site}.body",
                        loop_coords=nested_coords,
                        invocation_counter=inv_ctr,
                        invocation_id=invocation_id,
                        include_site_coords=include_site_coords,
                        mem_write_end=mem_write_end,
                    )
                    break
                except _SignalBreak as br:
                    if br.depth == 0:
                        continue
                    raise _SignalBreak(br.depth - 1) from None
        elif op == "br":
            raise _SignalBreak(int(node["depth"]))
        elif op == "br_if":
            cond = stack.pop()
            if cond != 0:
                raise _SignalBreak(int(node["depth"]))
        elif op == "if_else":
            cond = stack.pop()
            buf.emit(
                stage=stage,
                logical_index=loop_iter_counter[0],
                event="branch_decision",
                observations={
                    "taken": "then" if cond != 0 else "else",
                    **_snapshot_locals(locals_vec, local_names),
                },
                site_path=cur_site if include_site_coords else "",
                invocation_id=invocation_id if include_site_coords else 0,
                loop_coords=loop_coords if include_site_coords else (),
            )
            branch_name = "then_body" if cond != 0 else "else_body"
            branch_body = node.get(branch_name)
            try:
                _eval_ir_body(
                    branch_body or [],
                    locals_vec=locals_vec,
                    stack=stack,
                    mem=mem,
                    helpers=helpers,
                    buf=buf,
                    stage=stage,
                    local_names=local_names,
                    fuel_state=fuel_state,
                    loop_iter_counter=loop_iter_counter,
                    site_prefix=f"{cur_site}.{branch_name}",
                    loop_coords=loop_coords,
                    invocation_counter=inv_ctr,
                    invocation_id=invocation_id,
                    include_site_coords=include_site_coords,
                    mem_write_end=mem_write_end,
                )
            except _SignalBreak as br:
                if br.depth > 0:
                    raise _SignalBreak(br.depth - 1) from None
        elif op == "call_local":
            h_idx = int(node["index"])
            if h_idx < 0 or h_idx >= len(helpers):
                raise _EvalTrap(
                    "invalid_module", f"invalid helper index {h_idx}", site_path=cur_site
                )
            h_fn = helpers[h_idx]
            h_params = h_fn.get("sig", {}).get("params") or []
            h_args = [stack.pop() for _ in range(len(h_params))][::-1]
            h_locals = h_args + [0] * len(h_fn.get("locals") or [])
            h_stack: list[int] = []
            inv_ctr[0] += 1
            child_inv = inv_ctr[0]
            buf.emit(
                stage=f"helper_{h_idx}",
                logical_index=loop_iter_counter[0],
                event="helper_entry",
                observations={f"a{i}": int(a) for i, a in enumerate(h_args)},
                site_path=cur_site if include_site_coords else "",
                invocation_id=child_inv if include_site_coords else 0,
                loop_coords=loop_coords if include_site_coords else (),
            )
            try:
                _eval_ir_body(
                    h_fn.get("body") or [],
                    locals_vec=h_locals,
                    stack=h_stack,
                    mem=mem,
                    helpers=helpers,
                    buf=buf,
                    stage=f"helper_{h_idx}",
                    local_names=None,
                    fuel_state=fuel_state,
                    loop_iter_counter=loop_iter_counter,
                    site_prefix=f"helpers[{h_idx}].body",
                    loop_coords=loop_coords,
                    invocation_counter=inv_ctr,
                    invocation_id=child_inv,
                    include_site_coords=include_site_coords,
                    mem_write_end=mem_write_end,
                )
            except _SignalReturn:
                pass
            except _SignalBreak as br:
                raise _EvalTrap(
                    "invalid_module",
                    f"unmatched branch depth {br.depth} in helper {h_idx}",
                    site_path=cur_site,
                ) from None
            h_ret = h_stack[-1] if h_stack else 0
            buf.emit(
                stage=f"helper_{h_idx}",
                logical_index=loop_iter_counter[0],
                event="helper_return",
                observations={"return": int(h_ret)},
                site_path=cur_site if include_site_coords else "",
                invocation_id=child_inv if include_site_coords else 0,
                loop_coords=loop_coords if include_site_coords else (),
            )
            if h_fn.get("sig", {}).get("results"):
                stack.append(h_ret)
        elif op == "return":
            raise _SignalReturn()
        else:
            raise _EvalTrap(
                "unsupported_op", f"unsupported op in trace evaluator: {op!r}", site_path=cur_site
            )


_COMPARABLE_DET_TRAPS = frozenset({"div_by_zero", "int_overflow", "oob_memory"})


def trace_program_ir_execution(
    mc: ManifoldClient,
    ir_module: dict[str, Any],
    *,
    args: Sequence[Any],
    memory_hex: str | None = None,
    local_names: Sequence[str] | None = None,
    stage: str = "root",
    case_handle: str = "case_0",
    contract_digest: str = "",
    evidence_source: EvidenceSource = "deployable_public",
    max_events: int = 64,
    max_bytes: int = 16_384,
    fuel: int = 50_000,
    include_site_coords: bool = False,
    truncation_policy: Literal["drop_tail", "ring_evict_prefix"] = "drop_tail",
) -> ExecutionTrace:
    """Trace a checked i32 Program IR v2 module with strict caps and Wasmtime fidelity check."""
    prog_digest = compute_ir_sha256(ir_module)[:16] if isinstance(ir_module, dict) else "invalid"
    norm_args, _exp, norm_mem_hex, norm_status = normalize_i32_public_case(
        ir_module, {"args": list(args), "memory_hex": memory_hex}
    )
    if norm_status != "ok" or norm_args is None:
        return ExecutionTrace(
            schema_version=TRACE_SCHEMA_VERSION,
            program_digest=prog_digest,
            contract_digest=contract_digest,
            case_handle=case_handle,
            evidence_source=evidence_source,
            truncated=False,
            events_dropped=0,
            peak_bytes=0,
            fuel_used=0,
            trapped=False,
            trap_kind="none",
            final_value=None,
            trace_matches_wasmtime=False,
            events=(),
            trace_status="unavailable",
            unavailable_reason=norm_status,
            wasm_trap_category="none",
            evicted_prefix_unknown=False,
        )

    buf = _BoundedTraceBuffer(
        max_events=max_events, max_bytes=max_bytes, truncation_policy=truncation_policy
    )

    mem_pages = int(ir_module.get("memory_pages") or 0)
    init_mem_len = len(norm_mem_hex) // 2 if norm_mem_hex else 0
    mem_size = max(mem_pages * 65536, init_mem_len)
    mem = bytearray(mem_size)
    if norm_mem_hex:
        raw = bytes.fromhex(norm_mem_hex)
        mem[: len(raw)] = raw

    fn = ir_module.get("func") or {}
    locals_vec = [_i32(a) for a in norm_args] + [0] * len(fn.get("locals") or [])
    stack: list[int] = []
    fuel_state = [0, max(1, int(fuel))]
    loop_iter_counter = [0]
    mem_write_end = [0]
    trapped = False
    trap_kind = "none"
    final_val: int | None = None
    trace_status = "ok"
    unavailable_reason = ""

    try:
        _eval_ir_body(
            fn.get("body") or [],
            locals_vec=locals_vec,
            stack=stack,
            mem=mem,
            helpers=list(ir_module.get("helpers") or []),
            buf=buf,
            stage=stage,
            local_names=local_names,
            fuel_state=fuel_state,
            loop_iter_counter=loop_iter_counter,
            site_prefix="body",
            loop_coords=(),
            invocation_counter=[0],
            invocation_id=0,
            include_site_coords=include_site_coords,
            mem_write_end=mem_write_end,
        )
    except _SignalReturn:
        pass
    except _SignalBreak as br:
        trapped = True
        trap_kind = "invalid_module"
        trace_status = "unavailable"
        unavailable_reason = "invalid_module"
        buf.emit(
            stage=stage,
            logical_index=loop_iter_counter[0],
            event="trap",
            observations={"trap_kind": trap_kind, "unmatched_br_depth": int(br.depth)},
            site_path="body" if include_site_coords else "",
        )
    except _EvalTrap as exc:
        trapped = True
        trap_kind = exc.kind
        buf.emit(
            stage=stage,
            logical_index=loop_iter_counter[0],
            event="trap",
            observations={"trap_kind": trap_kind},
            site_path=exc.site_path if include_site_coords else "",
        )
        if trap_kind == "unsupported_op":
            trace_status = "unavailable"
            unavailable_reason = "unsupported_op"
        elif trap_kind == "trap_fuel":
            trace_status = "unavailable"
            unavailable_reason = "interpreter_limit"
        elif trap_kind == "invalid_module":
            trace_status = "unavailable"
            unavailable_reason = "invalid_module"

    if not trapped:
        final_val = _i32(stack[-1]) if stack else 0
        buf.emit(
            stage=stage,
            logical_index=loop_iter_counter[0],
            event="root_exit",
            observations={"final_value": final_val, **_snapshot_locals(locals_vec, local_names)},
            site_path="body" if include_site_coords else "",
        )

    # Mandatory strict fidelity check against uninstrumented live Wasmtime.
    wasm_trapped = False
    wasm_trap_category = "none"
    wasm_val: int | None = None
    wasm_error_reason = ""
    wasm_mem_out_hex: str | None = None
    read_mem_len: int | None = None
    if mem_pages > 0 and not trapped and (init_mem_len > 0 or mem_write_end[0] > 0):
        cand_len = min(len(mem), max(init_mem_len, mem_write_end[0]))
        if cand_len > 0:
            read_mem_len = cand_len
    try:
        run_kwargs: dict[str, Any] = {
            "args": [int(a) for a in norm_args],
            "ir": ir_module,
            "memory_hex": norm_mem_hex,
            "fuel": fuel,
        }
        if read_mem_len is not None:
            run_kwargs["read_memory_len"] = read_mem_len
        w_res = mc.run(**run_kwargs)
        if bool(w_res.get("trapped")):
            wasm_trapped = True
            wasm_trap_category = classify_trap_category(
                str(w_res.get("trap_reason") or w_res.get("error") or ""), is_error=False
            )
        elif not bool(w_res.get("ok")):
            wasm_trapped = True
            wasm_trap_category = classify_trap_category(
                str(w_res.get("error") or w_res.get("trap_reason") or ""), is_error=True
            )
            wasm_error_reason = wasm_trap_category
        elif w_res.get("result_i32") is None:
            wasm_error_reason = "missing_result"
            wasm_trap_category = "missing_result"
        else:
            wasm_val = _i32(int(w_res["result_i32"]))
            if w_res.get("memory_out_hex") is not None:
                wasm_mem_out_hex = str(w_res["memory_out_hex"]).lower()
    except ManifoldError as exc:
        wasm_error_reason = classify_trap_category(str(exc), is_error=True)
        wasm_trap_category = wasm_error_reason

    if trace_status != "ok":
        matches_wasmtime = False
    elif wasm_error_reason:
        trace_status = "unavailable"
        unavailable_reason = wasm_error_reason
        matches_wasmtime = False
    elif not trapped and not wasm_trapped:
        matches_wasmtime = final_val == wasm_val
        if not matches_wasmtime:
            trace_status = "fidelity_mismatch"
            unavailable_reason = "value_mismatch"
        elif read_mem_len is not None and wasm_mem_out_hex is not None:
            interp_mem_hex = bytes(mem[:read_mem_len]).hex().lower()
            if wasm_mem_out_hex != interp_mem_hex:
                matches_wasmtime = False
                trace_status = "fidelity_mismatch"
                unavailable_reason = "memory_effect_mismatch"
    elif trapped and wasm_trapped:
        # Only comparable deterministic traps can prove matching trap fidelity.
        # Python step limit and Wasmtime fuel measure different work and never match.
        matches_wasmtime = trap_kind in _COMPARABLE_DET_TRAPS and wasm_trap_category == trap_kind
        if not matches_wasmtime:
            trace_status = "fidelity_mismatch"
            unavailable_reason = f"trap_mismatch:{trap_kind}!={wasm_trap_category}"
    else:
        matches_wasmtime = False
        trace_status = "fidelity_mismatch"
        unavailable_reason = "trap_status_mismatch"

    evicted_prefix_unknown = bool(buf.evicted_prefix_unknown)
    return ExecutionTrace(
        schema_version=TRACE_SCHEMA_VERSION,
        program_digest=prog_digest,
        contract_digest=contract_digest,
        case_handle=case_handle,
        evidence_source=evidence_source,
        truncated=buf.truncated,
        events_dropped=buf.events_dropped,
        peak_bytes=buf.peak_bytes,
        fuel_used=fuel_state[0],
        trapped=trapped,
        trap_kind=trap_kind,
        final_value=final_val,
        trace_matches_wasmtime=matches_wasmtime,
        events=buf.freeze(),
        trace_status=trace_status,
        unavailable_reason=unavailable_reason,
        wasm_trap_category=wasm_trap_category,
        evicted_prefix_unknown=evicted_prefix_unknown,
    )


def _run_uninstrumented_cases(
    mc: ManifoldClient,
    ir_module: dict[str, Any],
    cases: Sequence[dict[str, Any]],
    *,
    fuel: int = 50_000,
) -> tuple[bool, int, dict[str, Any] | None, int | None]:
    """Run cases uninstrumented in live Wasmtime on fresh isolated state."""
    passed = 0
    first_fail: dict[str, Any] | None = None
    first_got: int | None = None
    for case in cases:
        try:
            res = mc.run(
                args=[int(a) for a in case["args"]],
                ir=ir_module,
                memory_hex=case.get("memory_hex"),
                fuel=fuel,
            )
        except ManifoldError:
            if first_fail is None:
                first_fail = case
                first_got = None
            continue
        ok = (
            bool(res.get("ok"))
            and not bool(res.get("trapped"))
            and res.get("result_i32") == case["expect"]
        )
        if ok:
            passed += 1
        elif first_fail is None:
            first_fail = case
            first_got = None if res.get("trapped") else int(res.get("result_i32", 0))
    return passed == len(cases), passed, first_fail, first_got


def localize_earliest_divergence(
    trace: ExecutionTrace,
    *,
    expected_value: int | None = None,
    input_values: Sequence[int] | None = None,
    task_kind: str = "positive_mean",
    dev_oracle_states: Sequence[dict[str, int]] | None = None,
    evidence_source: EvidenceSource = "deployable_public",
) -> DivergenceReport:
    """Locate earliest semantically aligned divergence without touching hidden cases."""
    if not trace.trace_matches_wasmtime:
        return DivergenceReport(
            aligned=False,
            alignment_status="abstained_trace_mismatch",
            evidence_source=evidence_source,
            earliest_event_seq=None,
            earliest_logical_index=None,
            discrepancy_kind="trace_fidelity_mismatch",
            suggested_edit_kinds=(),
            detail="Trace diverged from uninstrumented Wasmtime; abstaining.",
        )

    if trace.trapped:
        return DivergenceReport(
            aligned=True,
            alignment_status="aligned_trap",
            evidence_source=evidence_source,
            earliest_event_seq=trace.events[-1].seq if trace.events else None,
            earliest_logical_index=trace.events[-1].logical_index if trace.events else None,
            discrepancy_kind=trace.trap_kind,
            suggested_edit_kinds=("loop_bound", "comparator", "return_value"),
            detail=f"Execution trapped with {trace.trap_kind}.",
        )

    # Development-only reference state alignment (explicitly segregated from deployable mode).
    if evidence_source == "dev_oracle" and dev_oracle_states is not None:
        loop_events = [e for e in trace.events if e.event == "loop_iter"]
        exit_ev = next((e for e in reversed(trace.events) if e.event == "root_exit"), None)
        if exit_ev is not None and (expected_value is None or trace.final_value == expected_value):
            # Different intermediate states while final result matches -> equivalent algorithm order!
            for idx, (ev, ref_state) in enumerate(
                zip(loop_events, dev_oracle_states, strict=False)
            ):
                if any(ev.observations.get(k) != v for k, v in ref_state.items()):
                    return DivergenceReport(
                        aligned=False,
                        alignment_status="unaligned_equivalent_order",
                        evidence_source="dev_oracle",
                        earliest_event_seq=ev.seq,
                        earliest_logical_index=idx,
                        discrepancy_kind="equivalent_traversal_order",
                        suggested_edit_kinds=(),
                        detail="Intermediate state differs from forward reference, but final output matches.",
                    )
        for idx, (ev, ref_state) in enumerate(zip(loop_events, dev_oracle_states, strict=False)):
            for k, v in ref_state.items():
                if ev.observations.get(k) != v:
                    return DivergenceReport(
                        aligned=True,
                        alignment_status="aligned_dev_oracle",
                        evidence_source="dev_oracle",
                        earliest_event_seq=ev.seq,
                        earliest_logical_index=idx,
                        discrepancy_kind=f"state_mismatch:{k}",
                        suggested_edit_kinds=("accumulator_update", "comparator", "loop_bound"),
                        detail=f"At loop_iter {idx}, {k}={ev.observations.get(k)} != ref {v}.",
                    )

    if expected_value is not None and trace.final_value == expected_value:
        return DivergenceReport(
            aligned=True,
            alignment_status="no_divergence",
            evidence_source=evidence_source,
            earliest_event_seq=None,
            earliest_logical_index=None,
            discrepancy_kind="none",
            suggested_edit_kinds=(),
            detail="Output matches public expectation.",
        )

    # Deployable public + metamorphic localization (NO oracle states, NO hidden cases).
    loop_events = [e for e in trace.events if e.event == "loop_iter"]
    exit_ev = next((e for e in reversed(trace.events) if e.event == "root_exit"), None)

    if task_kind == "positive_mean" and input_values is not None:
        # Check empty-qualifying input first.
        has_pos = any(v > 0 for v in input_values)
        if not has_pos:
            return DivergenceReport(
                aligned=True,
                alignment_status="aligned_public_metamorphic",
                evidence_source=evidence_source,
                earliest_event_seq=exit_ev.seq if exit_ev else None,
                earliest_logical_index=exit_ev.logical_index if exit_ev else None,
                discrepancy_kind="empty_qualifying_return",
                suggested_edit_kinds=("return_value", "comparator"),
                detail=f"No positive elements, expected 0, got {trace.final_value}.",
            )

        # Between loop_events[k] and loop_events[k+1] (or root_exit), the forward loop processed input_values[k].
        n_states = len(loop_events)
        for k_idx in range(min(n_states, len(input_values))):
            elem = int(input_values[k_idx])
            before = loop_events[k_idx].observations
            after_ev = loop_events[k_idx + 1] if k_idx + 1 < n_states else exit_ev
            if after_ev is None:
                continue
            after = after_ev.observations
            s0, c0 = before.get("sum"), before.get("count")
            s1, c1 = after.get("sum"), after.get("count")
            if (
                isinstance(s0, int)
                and isinstance(c0, int)
                and isinstance(s1, int)
                and isinstance(c1, int)
            ):
                if elem <= 0 and c1 > c0:
                    return DivergenceReport(
                        aligned=True,
                        alignment_status="aligned_public_metamorphic",
                        evidence_source=evidence_source,
                        earliest_event_seq=after_ev.seq,
                        earliest_logical_index=k_idx,
                        discrepancy_kind="count_advanced_on_nonpositive",
                        suggested_edit_kinds=("accumulator_update", "comparator"),
                        detail=(f"On element[{k_idx}]={elem} (<= 0), count advanced {c0} -> {c1}."),
                    )
                if elem > 0 and s1 < s0:
                    return DivergenceReport(
                        aligned=True,
                        alignment_status="aligned_public_metamorphic",
                        evidence_source=evidence_source,
                        earliest_event_seq=after_ev.seq,
                        earliest_logical_index=k_idx,
                        discrepancy_kind="sum_decreased_on_positive",
                        suggested_edit_kinds=("accumulator_update",),
                        detail=f"On element[{k_idx}]={elem} (> 0), sum decreased {s0} -> {s1}.",
                    )

        # Check loop iteration count vs logical length (off-by-one `i > len`).
        if len(loop_events) > len(input_values) + 1:
            extra_ev = loop_events[len(input_values)]
            return DivergenceReport(
                aligned=True,
                alignment_status="aligned_public_metamorphic",
                evidence_source=evidence_source,
                earliest_event_seq=extra_ev.seq,
                earliest_logical_index=len(input_values),
                discrepancy_kind="loop_bound_exceeded_length",
                suggested_edit_kinds=("loop_bound",),
                detail=(
                    f"Loop entered {len(loop_events)} times for logical length {len(input_values)}."
                ),
            )

        # If loop state is clean, check division operand binding at exit.
        if exit_ev is not None:
            s_val = exit_ev.observations.get("sum")
            c_val = exit_ev.observations.get("count")
            if (
                isinstance(s_val, int)
                and isinstance(c_val, int)
                and c_val > 0
                and expected_value is not None
                and _trunc_div_i32(s_val, c_val) == expected_value
                and trace.final_value != expected_value
            ):
                return DivergenceReport(
                    aligned=True,
                    alignment_status="aligned_public_metamorphic",
                    evidence_source=evidence_source,
                    earliest_event_seq=exit_ev.seq,
                    earliest_logical_index=exit_ev.logical_index,
                    discrepancy_kind="wrong_division_operand",
                    suggested_edit_kinds=("operand_binding", "return_value"),
                    detail=(
                        f"Loop state (sum={s_val}, count={c_val}) yields {expected_value}, "
                        f"but root_exit returned {trace.final_value} (e.g. divided by len)."
                    ),
                )

    if task_kind == "slice_count_gt" and input_values is not None:
        if len(loop_events) > len(input_values) + 1:
            extra_ev = loop_events[len(input_values)]
            return DivergenceReport(
                aligned=True,
                alignment_status="aligned_public_metamorphic",
                evidence_source=evidence_source,
                earliest_event_seq=extra_ev.seq,
                earliest_logical_index=len(input_values),
                discrepancy_kind="loop_bound_exceeded_length",
                suggested_edit_kinds=("loop_bound",),
                detail=(
                    f"Loop entered {len(loop_events)} times for logical length {len(input_values)}."
                ),
            )
        return DivergenceReport(
            aligned=True,
            alignment_status="aligned_public_metamorphic",
            evidence_source=evidence_source,
            earliest_event_seq=exit_ev.seq if exit_ev else None,
            earliest_logical_index=exit_ev.logical_index if exit_ev else None,
            discrepancy_kind="count_predicate_mismatch",
            suggested_edit_kinds=("comparator", "loop_bound"),
            detail=f"Slice count final value {trace.final_value} != expected {expected_value}.",
        )

    return DivergenceReport(
        aligned=True,
        alignment_status="aligned_public_fallback",
        evidence_source=evidence_source,
        earliest_event_seq=exit_ev.seq if exit_ev else None,
        earliest_logical_index=exit_ev.logical_index if exit_ev else None,
        discrepancy_kind="output_mismatch",
        suggested_edit_kinds=("comparator", "loop_bound", "operand_binding", "return_value"),
        detail=f"Final value {trace.final_value} != expected {expected_value}.",
    )


def _walk_and_collect_edits(
    ir_module: dict[str, Any],
    *,
    allowed_kinds: set[EditKind] | None = None,
) -> list[LocalEditCandidate]:
    """Generate small, deduplicated typed local IR edits across the 5 edit kinds."""
    seen: set[str] = {compute_ir_sha256(ir_module)}
    edits: list[LocalEditCandidate] = []

    def _add(kind: EditKind, desc: str, path: str, cand: dict[str, Any]) -> None:
        if allowed_kinds is not None and kind not in allowed_kinds:
            return
        dig = compute_ir_sha256(cand)
        if dig in seen:
            return
        seen.add(dig)
        edits.append(
            LocalEditCandidate(
                edit_kind=kind,
                description=desc,
                site_path=path,
                ir_module=cand,
                ir_digest=dig[:16],
            )
        )

    def _visit(body: list[dict[str, Any]], path: str, in_if_then: bool, in_loop: bool) -> None:
        for i, node in enumerate(body):
            op = str(node.get("op") or "")
            p = f"{path}[{i}]"
            # 1. Comparator flips
            if op == "i32_ge_s" and i + 1 < len(body) and body[i + 1].get("op") == "br_if":
                # Loop exit bound flip (`i > len` -> `i >= len`)
                c = copy.deepcopy(ir_module)
                _set_at_path(c, p, {"op": "i32_gt_s"})
                _add("loop_bound", "loop exit i32_ge_s -> i32_gt_s", p, c)
            elif op == "i32_gt_s" and i + 1 < len(body) and body[i + 1].get("op") == "br_if":
                c = copy.deepcopy(ir_module)
                _set_at_path(c, p, {"op": "i32_ge_s"})
                _add("loop_bound", "loop exit i32_gt_s -> i32_ge_s", p, c)
            elif op == "i32_ge_s":
                c = copy.deepcopy(ir_module)
                _set_at_path(c, p, {"op": "i32_gt_s"})
                _add("comparator", "predicate i32_ge_s -> i32_gt_s", p, c)
            elif op == "i32_gt_s":
                c = copy.deepcopy(ir_module)
                _set_at_path(c, p, {"op": "i32_ge_s"})
                _add("comparator", "predicate i32_gt_s -> i32_ge_s", p, c)

            # 2. Accumulator update (`i32_sub` <-> `i32_add`, or relocate trailing `count++` into `if_else.then_body`)
            if op == "i32_sub" and in_loop:
                c = copy.deepcopy(ir_module)
                _set_at_path(c, p, {"op": "i32_add"})
                _add("accumulator_update", "accumulator i32_sub -> i32_add", p, c)
            if (
                op == "if_else"
                and i + 4 < len(body)
                and body[i + 1].get("op") == "local_get"
                and body[i + 2].get("op") == "i32_const"
                and body[i + 3].get("op") == "i32_add"
                and body[i + 4].get("op") == "local_set"
                and body[i + 1].get("index") == body[i + 4].get("index")
                and body[i + 4].get("index") == 4
            ):
                c = copy.deepcopy(ir_module)
                target_if = _get_at_path(c, p)
                parent_list = _get_list_at_path(c, path)
                inc_nodes = parent_list[i + 1 : i + 5]
                del parent_list[i + 1 : i + 5]
                target_if["then_body"] = list(target_if.get("then_body") or []) + inc_nodes
                _add(
                    "accumulator_update",
                    "move count++ local[4] inside positive if_else.then_body",
                    p,
                    c,
                )

            # 3. Operand binding (swap division denominator `len` (1) <-> `count` (4))
            if op == "i32_div_s" and i >= 1 and body[i - 1].get("op") == "local_get":
                den_idx = int(body[i - 1]["index"])
                if den_idx == 1:
                    c = copy.deepcopy(ir_module)
                    _set_at_path(c, f"{path}[{i - 1}]", {"op": "local_get", "index": 4})
                    _add(
                        "operand_binding",
                        "div_s denominator local[1](len) -> local[4](count)",
                        f"{path}[{i - 1}]",
                        c,
                    )
                elif den_idx == 4:
                    c = copy.deepcopy(ir_module)
                    _set_at_path(c, f"{path}[{i - 1}]", {"op": "local_get", "index": 1})
                    _add(
                        "operand_binding",
                        "div_s denominator local[4](count) -> local[1](len)",
                        f"{path}[{i - 1}]",
                        c,
                    )

            # 4. Return fallback constant (`-1` -> `0`)
            if op == "i32_const" and int(node["value"]) == -1 and not in_loop:
                c = copy.deepcopy(ir_module)
                _set_at_path(c, p, {"op": "i32_const", "value": 0})
                _add("return_value", "empty-case fallback constant -1 -> 0", p, c)

            # Recurse into structured bodies
            if op in ("block", "loop"):
                _visit(
                    list(node.get("body") or []), f"{p}.body", in_if_then, op == "loop" or in_loop
                )
            elif op == "if_else":
                _visit(list(node.get("then_body") or []), f"{p}.then_body", True, in_loop)
                _visit(list(node.get("else_body") or []), f"{p}.else_body", False, in_loop)

    _visit(list((ir_module.get("func") or {}).get("body") or []), "body", False, False)
    return edits


def _parse_path(path: str) -> list[str | int]:
    tokens: list[str | int] = []
    for part in path.split("."):
        if "[" in part:
            name, rest = part.split("[", 1)
            tokens.append(name)
            tokens.append(int(rest.rstrip("]")))
        else:
            tokens.append(part)
    return tokens


def _get_list_at_path(ir_module: dict[str, Any], list_path: str) -> list[dict[str, Any]]:
    cur: Any = ir_module["func"]
    for tok in _parse_path(list_path):
        cur = cur[tok]
    return cur  # type: ignore[no-any-return]


def _get_at_path(ir_module: dict[str, Any], path: str) -> dict[str, Any]:
    cur: Any = ir_module["func"]
    for tok in _parse_path(path):
        cur = cur[tok]
    return cur  # type: ignore[no-any-return]


def _set_at_path(ir_module: dict[str, Any], path: str, value: dict[str, Any]) -> None:
    toks = _parse_path(path)
    cur: Any = ir_module["func"]
    for tok in toks[:-1]:
        cur = cur[tok]
    cur[toks[-1]] = value


def generate_local_edits(
    ir_module: dict[str, Any],
    *,
    prioritize_kinds: Sequence[EditKind] = (),
) -> list[LocalEditCandidate]:
    """Return deduplicated local edits, optionally prioritizing trace-suggested edit kinds."""
    all_edits = _walk_and_collect_edits(ir_module)
    if not prioritize_kinds:
        return all_edits
    prio_rank = {k: i for i, k in enumerate(prioritize_kinds)}
    return sorted(
        all_edits,
        key=lambda e: (prio_rank.get(e.edit_kind, len(prio_rank)), e.site_path, e.edit_kind),
    )


def run_local_repair(
    mc: ManifoldClient,
    fixture: dict[str, Any],
    *,
    strategy: RepairStrategy,
    max_candidates: int = 6,
    seed: int = 2301,
    metamorphic_check_fn: Callable[[ManifoldClient, dict[str, Any]], bool] | None = None,
) -> RepairResult:
    """Run one repair strategy strictly over public cases; hidden cases are NEVER accepted here."""
    if "hidden_cases" in fixture:
        raise ValueError("Isolation violation: hidden_cases must not be passed to run_local_repair")

    fid = str(fixture["fixture_id"])
    ir_mod = copy.deepcopy(fixture["ir_module"])
    pub_cases = list(fixture["public_cases"])
    local_names = list(fixture.get("local_names") or [])
    task_kind = str(fixture.get("task_kind") or "generic")
    orig_digest = compute_ir_sha256(ir_mod)[:16]

    init_ok, _init_pass, first_fail, first_got = _run_uninstrumented_cases(mc, ir_mod, pub_cases)
    wasm_calls = len(pub_cases)
    if init_ok:
        return RepairResult(
            fixture_id=fid,
            strategy=strategy,
            initial_public_passed=True,
            repaired_public_passed=True,
            evidence_status="contract_tested",
            edit_count_tried=0,
            trace_calls=0,
            wasmtime_calls=wasm_calls,
            peak_trace_bytes=0,
            selected_digest=orig_digest,
            applied_edit_kind=None,
            applied_edit_description=None,
            localization=None,
            abstained=False,
            false_edit=False,
        )

    if strategy == "no_repair":
        return RepairResult(
            fixture_id=fid,
            strategy=strategy,
            initial_public_passed=False,
            repaired_public_passed=False,
            evidence_status="failed",
            edit_count_tried=0,
            trace_calls=0,
            wasmtime_calls=wasm_calls,
            peak_trace_bytes=0,
            selected_digest=orig_digest,
            applied_edit_kind=None,
            applied_edit_description=None,
            localization=None,
            abstained=True,
            false_edit=False,
        )

    loc: DivergenceReport | None = None
    trace_calls = 0
    peak_bytes = 0
    walkthrough: dict[str, Any] = {}
    if strategy == "trace_directed_repair":
        assert first_fail is not None
        tr = trace_program_ir_execution(
            mc,
            ir_mod,
            args=first_fail["args"],
            memory_hex=first_fail.get("memory_hex"),
            local_names=local_names,
            case_handle="pub_witness",
            evidence_source="deployable_public",
        )
        trace_calls = 1
        peak_bytes = tr.peak_bytes
        loc = localize_earliest_divergence(
            tr,
            expected_value=first_fail["expect"],
            input_values=first_fail.get("raw_elements"),
            task_kind=task_kind,
            evidence_source="deployable_public",
        )
        walkthrough = {
            "witness_args": list(first_fail["args"]),
            "expected": first_fail["expect"],
            "initial_got": first_got,
            "trace_matches_wasmtime": tr.trace_matches_wasmtime,
            "divergence": loc.to_dict(),
        }
        if not loc.aligned:
            return RepairResult(
                fixture_id=fid,
                strategy=strategy,
                initial_public_passed=False,
                repaired_public_passed=False,
                evidence_status="failed",
                edit_count_tried=0,
                trace_calls=trace_calls,
                wasmtime_calls=wasm_calls,
                peak_trace_bytes=peak_bytes,
                selected_digest=orig_digest,
                applied_edit_kind=None,
                applied_edit_description=None,
                localization=loc,
                abstained=True,
                false_edit=False,
                walkthrough=walkthrough,
            )
        pool = generate_local_edits(ir_mod, prioritize_kinds=loc.suggested_edit_kinds)
    elif strategy == "dev_oracle_fault_location":
        known_kind = fixture.get("dev_known_edit_kind")
        prio = (known_kind,) if known_kind in ALL_EDIT_KINDS else ()
        pool = [
            e
            for e in generate_local_edits(ir_mod, prioritize_kinds=prio)
            if (not prio or e.edit_kind == prio[0])
        ]
    elif strategy == "equal_budget_random_edits":
        pool = generate_local_edits(ir_mod)
        rng = random.Random(f"{seed}:{fid}")
        rng.shuffle(pool)
    else:  # "current_repair"
        pool = generate_local_edits(ir_mod)

    tried = 0
    for cand in pool[: max(1, int(max_candidates))]:
        tried += 1
        # Witness-first check uninstrumented in live Wasmtime!
        assert first_fail is not None
        w_ok, _, _, _ = _run_uninstrumented_cases(mc, cand.ir_module, [first_fail])
        wasm_calls += 1
        if not w_ok:
            continue
        # Full public revalidation uninstrumented from fresh isolated state.
        full_ok, _, _, _ = _run_uninstrumented_cases(mc, cand.ir_module, pub_cases)
        wasm_calls += len(pub_cases)
        if not full_ok:
            continue
        if metamorphic_check_fn is not None and not metamorphic_check_fn(mc, cand.ir_module):
            continue
        if walkthrough:
            walkthrough["applied_edit"] = {
                "edit_kind": cand.edit_kind,
                "description": cand.description,
                "site_path": cand.site_path,
                "candidate_digest": cand.ir_digest,
            }
            walkthrough["clean_uninstrumented_replay_passed"] = True
        return RepairResult(
            fixture_id=fid,
            strategy=strategy,
            initial_public_passed=False,
            repaired_public_passed=True,
            evidence_status="contract_tested",
            edit_count_tried=tried,
            trace_calls=trace_calls,
            wasmtime_calls=wasm_calls,
            peak_trace_bytes=peak_bytes,
            selected_digest=cand.ir_digest,
            applied_edit_kind=cand.edit_kind,
            applied_edit_description=cand.description,
            localization=loc,
            abstained=False,
            false_edit=False,
            walkthrough=walkthrough,
        )

    return RepairResult(
        fixture_id=fid,
        strategy=strategy,
        initial_public_passed=False,
        repaired_public_passed=False,
        evidence_status="failed",
        edit_count_tried=tried,
        trace_calls=trace_calls,
        wasmtime_calls=wasm_calls,
        peak_trace_bytes=peak_bytes,
        selected_digest=orig_digest,
        applied_edit_kind=None,
        applied_edit_description=None,
        localization=loc,
        abstained=False,
        false_edit=False,
        walkthrough=walkthrough,
    )


def _posmean_ir(
    *,
    cmp_op: str = "i32_gt_s",
    accum_op: str = "i32_add",
    exit_op: str = "i32_ge_s",
    div_den_local: int = 4,
    empty_const: int = 0,
    count_outside_if: bool = False,
    reverse_loop: bool = False,
) -> dict[str, Any]:
    """Build Program IR v2 for integer mean of positive i32 elements (`ptr=0, len=1, i=2, sum=3, count=4, val=5`)."""
    inc_count: list[dict[str, Any]] = [
        {"op": "local_get", "index": 4},
        {"op": "i32_const", "value": 1},
        {"op": "i32_add"},
        {"op": "local_set", "index": 4},
    ]
    then_b: list[dict[str, Any]] = [
        {"op": "local_get", "index": 3},
        {"op": "local_get", "index": 5},
        {"op": accum_op},
        {"op": "local_set", "index": 3},
    ]
    if not count_outside_if:
        then_b.extend(inc_count)

    if reverse_loop:
        init_body: list[dict[str, Any]] = [
            {"op": "local_get", "index": 1},
            {"op": "i32_const", "value": 1},
            {"op": "i32_sub"},
            {"op": "local_set", "index": 2},
        ]
        exit_cond: list[dict[str, Any]] = [
            {"op": "local_get", "index": 2},
            {"op": "i32_const", "value": 0},
            {"op": "i32_lt_s"},
            {"op": "br_if", "depth": 1},
        ]
        step_i: list[dict[str, Any]] = [
            {"op": "local_get", "index": 2},
            {"op": "i32_const", "value": 1},
            {"op": "i32_sub"},
            {"op": "local_set", "index": 2},
        ]
    else:
        init_body = []
        exit_cond = [
            {"op": "local_get", "index": 2},
            {"op": "local_get", "index": 1},
            {"op": exit_op},
            {"op": "br_if", "depth": 1},
        ]
        step_i = [
            {"op": "local_get", "index": 2},
            {"op": "i32_const", "value": 1},
            {"op": "i32_add"},
            {"op": "local_set", "index": 2},
        ]

    loop_body: list[dict[str, Any]] = [
        *exit_cond,
        {"op": "local_get", "index": 0},
        {"op": "local_get", "index": 2},
        {"op": "i32_const", "value": 4},
        {"op": "i32_mul"},
        {"op": "i32_add"},
        {"op": "i32_load", "offset": 0},
        {"op": "local_set", "index": 5},
        {"op": "local_get", "index": 5},
        {"op": "i32_const", "value": 0},
        {"op": cmp_op},
        {"op": "if_else", "then_body": then_b, "else_body": []},
        *(inc_count if count_outside_if else []),
        *step_i,
        {"op": "br", "depth": 0},
    ]

    return {
        "program_ir_version": 2,
        "export_name": "run",
        "memory_pages": 1,
        "func": {
            "sig": {"params": ["i32", "i32"], "results": ["i32"]},
            "locals": ["i32", "i32", "i32", "i32"],
            "body": [
                *init_body,
                {"op": "block", "body": [{"op": "loop", "body": loop_body}]},
                {"op": "local_get", "index": 4},
                {"op": "i32_const", "value": 0},
                {"op": "i32_gt_s"},
                {
                    "op": "if_else",
                    "result": "i32",
                    "then_body": [
                        {"op": "local_get", "index": 3},
                        {"op": "local_get", "index": div_den_local},
                        {"op": "i32_div_s"},
                    ],
                    "else_body": [{"op": "i32_const", "value": empty_const}],
                },
                {"op": "return"},
            ],
        },
    }


def _slice_count_gt_ir(*, cmp_op: str = "i32_gt_s", exit_op: str = "i32_ge_s") -> dict[str, Any]:
    """Second unseen structure: count elements `cmp_op threshold` in i32 slice (`ptr=0, len=1, thr=2, i=3, cnt=4, val=5`)."""
    return {
        "program_ir_version": 2,
        "export_name": "run",
        "memory_pages": 1,
        "func": {
            "sig": {"params": ["i32", "i32", "i32"], "results": ["i32"]},
            "locals": ["i32", "i32", "i32"],
            "body": [
                {
                    "op": "block",
                    "body": [
                        {
                            "op": "loop",
                            "body": [
                                {"op": "local_get", "index": 3},
                                {"op": "local_get", "index": 1},
                                {"op": exit_op},
                                {"op": "br_if", "depth": 1},
                                {"op": "local_get", "index": 0},
                                {"op": "local_get", "index": 3},
                                {"op": "i32_const", "value": 4},
                                {"op": "i32_mul"},
                                {"op": "i32_add"},
                                {"op": "i32_load", "offset": 0},
                                {"op": "local_set", "index": 5},
                                {"op": "local_get", "index": 5},
                                {"op": "local_get", "index": 2},
                                {"op": cmp_op},
                                {
                                    "op": "if_else",
                                    "then_body": [
                                        {"op": "local_get", "index": 4},
                                        {"op": "i32_const", "value": 1},
                                        {"op": "i32_add"},
                                        {"op": "local_set", "index": 4},
                                    ],
                                    "else_body": [],
                                },
                                {"op": "local_get", "index": 3},
                                {"op": "i32_const", "value": 1},
                                {"op": "i32_add"},
                                {"op": "local_set", "index": 3},
                                {"op": "br", "depth": 0},
                            ],
                        }
                    ],
                },
                {"op": "local_get", "index": 4},
                {"op": "return"},
            ],
        },
    }


def _pm_case(elems: Sequence[int], expect: int) -> dict[str, Any]:
    return {
        "args": [0, len(elems)],
        "memory_hex": _encode_i32_array(elems),
        "raw_elements": list(elems),
        "expect": expect,
    }


def _sc_case(elems: Sequence[int], thr: int, expect: int) -> dict[str, Any]:
    return {
        "args": [0, len(elems), thr],
        "memory_hex": _encode_i32_array(elems),
        "raw_elements": list(elems),
        "expect": expect,
    }


def build_p1a_fixture_suite() -> list[dict[str, Any]]:
    """Build 12 live-Wasmtime fixtures (9 positive-mean slice + 3 slice_count_gt), hidden strictly separate."""
    pm_public = [
        _pm_case([2, -1, 6], 4),
        _pm_case([2, 6], 4),
        _pm_case([2, 0, 6], 4),
        _pm_case([-3, 0, -1], 0),
    ]
    pm_hidden = [
        _pm_case([], 0),
        _pm_case([5, -5, 10, -2, 1], 5),
        _pm_case([1, 2, 3, -9], 2),
        _pm_case([0, 0, 0], 0),
    ]
    pm_locals = ["ptr", "len", "i", "sum", "count", "val"]

    sc_public = [
        _sc_case([1, 5, 3, 7], 3, 2),
        _sc_case([0, 0], 0, 0),
        _sc_case([10, 2, 8], 5, 2),
    ]
    sc_hidden = [
        _sc_case([], 1, 0),
        _sc_case([4, 5, 6, 4], 4, 2),
        _sc_case([-1, -5, 0], -2, 2),
    ]
    sc_locals = ["ptr", "len", "thr", "i", "count", "val"]

    return [
        {
            "fixture_id": "posmean_bug_a_counter_on_nonpositive",
            "group": "positive_mean",
            "task_kind": "positive_mean",
            "kind": "single_bug",
            "local_names": pm_locals,
            "dev_known_edit_kind": "accumulator_update",
            "ir_module": _posmean_ir(count_outside_if=True),
            "public_cases": pm_public,
            "hidden_cases": pm_hidden,
        },
        {
            "fixture_id": "posmean_bug_b_div_by_length",
            "group": "positive_mean",
            "task_kind": "positive_mean",
            "kind": "single_bug",
            "local_names": pm_locals,
            "dev_known_edit_kind": "operand_binding",
            "ir_module": _posmean_ir(div_den_local=1),
            "public_cases": pm_public,
            "hidden_cases": pm_hidden,
        },
        {
            "fixture_id": "posmean_bug_c_comparator_ge_zero",
            "group": "positive_mean",
            "task_kind": "positive_mean",
            "kind": "single_bug",
            "local_names": pm_locals,
            "dev_known_edit_kind": "comparator",
            "ir_module": _posmean_ir(cmp_op="i32_ge_s"),
            "public_cases": pm_public,
            "hidden_cases": pm_hidden,
        },
        {
            "fixture_id": "posmean_bug_d_loop_bound_off_by_one",
            "group": "positive_mean",
            "task_kind": "positive_mean",
            "kind": "single_bug",
            "local_names": pm_locals,
            "dev_known_edit_kind": "loop_bound",
            "ir_module": _posmean_ir(exit_op="i32_gt_s"),
            "public_cases": [
                _pm_case([2, -1, 6], 4),
                {
                    # Trailing 99 sits past logical length so `i > len` reads it!
                    "args": [0, 3],
                    "memory_hex": _encode_i32_array([2, -1, 6, 99]),
                    "raw_elements": [2, -1, 6],
                    "expect": 4,
                },
                _pm_case([-3, 0, -1], 0),
            ],
            "hidden_cases": [
                {
                    "args": [0, 2],
                    "memory_hex": _encode_i32_array([3, 5, 100]),
                    "raw_elements": [3, 5],
                    "expect": 4,
                },
                _pm_case([], 0),
            ],
        },
        {
            "fixture_id": "posmean_bug_e_empty_return_wrong",
            "group": "positive_mean",
            "task_kind": "positive_mean",
            "kind": "single_bug",
            "local_names": pm_locals,
            "dev_known_edit_kind": "return_value",
            "ir_module": _posmean_ir(empty_const=-1),
            "public_cases": pm_public,
            "hidden_cases": pm_hidden,
        },
        {
            "fixture_id": "posmean_bug_f_accum_sub",
            "group": "positive_mean",
            "task_kind": "positive_mean",
            "kind": "single_bug",
            "local_names": pm_locals,
            "dev_known_edit_kind": "accumulator_update",
            "ir_module": _posmean_ir(accum_op="i32_sub"),
            "public_cases": pm_public,
            "hidden_cases": pm_hidden,
        },
        {
            "fixture_id": "posmean_control_clean",
            "group": "positive_mean",
            "task_kind": "positive_mean",
            "kind": "clean_control",
            "local_names": pm_locals,
            "dev_known_edit_kind": None,
            "ir_module": _posmean_ir(),
            "public_cases": pm_public,
            "hidden_cases": pm_hidden,
        },
        {
            "fixture_id": "posmean_control_equivalent_reverse",
            "group": "positive_mean",
            "task_kind": "positive_mean",
            "kind": "equivalent_control",
            "local_names": pm_locals,
            "dev_known_edit_kind": None,
            "ir_module": _posmean_ir(reverse_loop=True),
            "public_cases": pm_public,
            "hidden_cases": pm_hidden,
        },
        {
            "fixture_id": "posmean_control_two_bug_a_plus_b",
            "group": "positive_mean",
            "task_kind": "positive_mean",
            "kind": "two_bug_control",
            "local_names": pm_locals,
            "dev_known_edit_kind": "accumulator_update",
            "ir_module": _posmean_ir(count_outside_if=True, div_den_local=1),
            "public_cases": pm_public,
            "hidden_cases": pm_hidden,
        },
        {
            "fixture_id": "slice_count_gt_bug_comparator",
            "group": "slice_count_gt",
            "task_kind": "slice_count_gt",
            "kind": "single_bug",
            "local_names": sc_locals,
            "dev_known_edit_kind": "comparator",
            "ir_module": _slice_count_gt_ir(cmp_op="i32_ge_s"),
            "public_cases": sc_public,
            "hidden_cases": sc_hidden,
        },
        {
            "fixture_id": "slice_count_gt_bug_loop_bound",
            "group": "slice_count_gt",
            "task_kind": "slice_count_gt",
            "kind": "single_bug",
            "local_names": sc_locals,
            "dev_known_edit_kind": "loop_bound",
            "ir_module": _slice_count_gt_ir(exit_op="i32_gt_s"),
            "public_cases": [
                {
                    "args": [0, 3, 5],
                    "memory_hex": _encode_i32_array([1, 7, 3, 99]),
                    "raw_elements": [1, 7, 3],
                    "expect": 1,
                },
                _sc_case([0, 0], 0, 0),
            ],
            "hidden_cases": [
                {
                    "args": [0, 2, 4],
                    "memory_hex": _encode_i32_array([2, 6, 50]),
                    "raw_elements": [2, 6],
                    "expect": 1,
                },
            ],
        },
        {
            "fixture_id": "slice_count_gt_control_clean",
            "group": "slice_count_gt",
            "task_kind": "slice_count_gt",
            "kind": "clean_control",
            "local_names": sc_locals,
            "dev_known_edit_kind": None,
            "ir_module": _slice_count_gt_ir(),
            "public_cases": sc_public,
            "hidden_cases": sc_hidden,
        },
    ]


_GENERAL_COMPARATOR_FLIPS: dict[str, tuple[tuple[str, EditKind], ...]] = {
    "i32_gt_s": (("i32_ge_s", "comparator"), ("i32_lt_s", "comparator")),
    "i32_ge_s": (("i32_gt_s", "comparator"), ("i32_le_s", "comparator")),
    "i32_lt_s": (("i32_le_s", "comparator"), ("i32_gt_s", "comparator")),
    "i32_le_s": (("i32_lt_s", "comparator"), ("i32_ge_s", "comparator")),
    "i32_eq": (("i32_ne", "comparator"),),
    "i32_ne": (("i32_eq", "comparator"),),
}
_GENERAL_LOOP_EXIT_FLIPS: dict[str, tuple[str, ...]] = {
    "i32_lt_s": ("i32_ge_s", "i32_le_s"),
    "i32_le_s": ("i32_gt_s", "i32_lt_s"),
    "i32_gt_s": ("i32_ge_s", "i32_lt_s"),
    "i32_ge_s": ("i32_gt_s", "i32_le_s"),
}
_GENERAL_ARITH_FLIPS: dict[str, tuple[tuple[str, EditKind], ...]] = {
    "i32_shr_s": (("i32_shr_u", "comparator"),),
    "i32_shr_u": (("i32_shr_s", "comparator"),),
    "i32_div_s": (("i32_div_u", "comparator"),),
    "i32_div_u": (("i32_div_s", "comparator"),),
    "i32_rem_s": (("i32_rem_u", "comparator"),),
    "i32_rem_u": (("i32_rem_s", "comparator"),),
    "i32_add": (("i32_sub", "accumulator_update"),),
    "i32_sub": (("i32_add", "accumulator_update"),),
}
_GENERAL_NON_COMM_OPS = frozenset(
    {"i32_sub", "i32_div_s", "i32_lt_s", "i32_gt_s", "i32_shl", "i32_shr_s", "i32_shr_u"}
)


def _trap_priority_order(trap_kind: str) -> tuple[EditKind, ...]:
    tk = str(trap_kind or "none").lower()
    if "fuel" in tk:
        return ("loop_bound", "accumulator_update", "comparator", "operand_binding", "return_value")
    if "oob" in tk or "memory" in tk:
        return ("loop_bound", "operand_binding", "comparator", "accumulator_update", "return_value")
    return ("comparator", "operand_binding", "accumulator_update", "loop_bound", "return_value")


@dataclass(frozen=True, slots=True)
class DivergenceRecord:
    """Explicit structured divergence passed from trace localization into candidate ranking."""

    aligned: bool
    alignment_status: str
    evidence_source: EvidenceSource
    affected_value: str
    site_path: str
    suspect_site_paths: tuple[str, ...]
    dependency_slice: tuple[str, ...]
    discrepancy_kind: str
    suggested_edit_kinds: tuple[EditKind, ...]
    uncertainty: str
    preconditions: tuple[str, ...]
    detail: str

    def to_dict(self) -> dict[str, Any]:
        return {
            "aligned": self.aligned,
            "alignment_status": self.alignment_status,
            "evidence_source": self.evidence_source,
            "affected_value": self.affected_value,
            "site_path": self.site_path,
            "suspect_site_paths": list(self.suspect_site_paths),
            "dependency_slice": list(self.dependency_slice),
            "discrepancy_kind": self.discrepancy_kind,
            "suggested_edit_kinds": list(self.suggested_edit_kinds),
            "uncertainty": self.uncertainty,
            "preconditions": list(self.preconditions),
            "detail": self.detail,
        }


def _find_structural_sites(
    ir_module: dict[str, Any],
) -> dict[str, list[str]]:
    """Locate structural sites (if_else w/ trailing inc, div_s denominator, call_local)."""
    sites: dict[str, list[str]] = {
        "trailing_inc_if": [],
        "div_denom": [],
        "call_local": [],
        "loop_exit": [],
    }

    def _walk(body: list[dict[str, Any]], path: str, in_loop: bool) -> None:
        for i, node in enumerate(body):
            if not isinstance(node, dict):
                continue
            op = str(node.get("op") or "")
            p = f"{path}[{i}]"
            if (
                in_loop
                and op == "if_else"
                and i + 4 < len(body)
                and body[i + 1].get("op") == "local_get"
                and body[i + 2].get("op") == "i32_const"
                and body[i + 3].get("op") == "i32_add"
                and body[i + 4].get("op") == "local_set"
                and body[i + 1].get("index") == body[i + 4].get("index")
            ):
                sites["trailing_inc_if"].append(p)
            if op in ("i32_div_s", "i32_div_u") and i >= 1 and body[i - 1].get("op") == "local_get":
                sites["div_denom"].append(f"{path}[{i - 1}]")
            if op == "call_local":
                sites["call_local"].append(p)
            if in_loop and op == "br_if" and i >= 1:
                sites["loop_exit"].append(f"{path}[{i - 1}]")
            if op in ("block", "loop"):
                _walk(list(node.get("body") or []), f"{p}.body", in_loop or op == "loop")
            elif op == "if_else":
                _walk(list(node.get("then_body") or []), f"{p}.then_body", in_loop)
                _walk(list(node.get("else_body") or []), f"{p}.else_body", in_loop)

    _walk(list((ir_module.get("func") or {}).get("body") or []), "body", False)
    return sites


def _has_unknown_effects_py(body: Sequence[dict[str, Any]]) -> bool:
    for node in body:
        if not isinstance(node, dict):
            continue
        op = str(node.get("op") or "")
        if op in (
            "i32_store",
            "i32_store8",
            "i64_store",
            "f32_store",
            "call_local",
            "call_import",
            "br",
            "br_if",
            "return",
        ):
            return True
        if op in ("block", "loop") and _has_unknown_effects_py(node.get("body") or []):
            return True
        if op == "if_else" and (
            _has_unknown_effects_py(node.get("then_body") or [])
            or _has_unknown_effects_py(node.get("else_body") or [])
        ):
            return True
    return False


def _loop_induction_locals_py(loop_body: Sequence[dict[str, Any]]) -> set[int]:
    ind: set[int] = set()
    for i, node in enumerate(loop_body):
        if isinstance(node, dict) and node.get("op") == "br_if":
            for j in range(max(0, i - 3), i):
                prev = loop_body[j]
                if isinstance(prev, dict) and prev.get("op") == "local_get":
                    ind.add(int(prev["index"]))
    return ind


def localize_general_divergence(
    trace: ExecutionTrace,
    ir_module: dict[str, Any],
    *,
    expected_value: int | None,
    input_values: Sequence[int] | None = None,
    local_names: Sequence[str] | None = None,
    task_kind: str = "generic",
    evidence_source: EvidenceSource = "deployable_public",
) -> DivergenceRecord:
    """Locate earliest observed divergence with explicit suspect sites and dependency slice."""
    if not trace.trace_matches_wasmtime or trace.trace_status != "ok":
        return DivergenceRecord(
            aligned=False,
            alignment_status=f"abstained_{trace.unavailable_reason or trace.trace_status}",
            evidence_source=evidence_source,
            affected_value="unknown",
            site_path="",
            suspect_site_paths=(),
            dependency_slice=(),
            discrepancy_kind="trace_unavailable",
            suggested_edit_kinds=(),
            uncertainty="high",
            preconditions=("trace_matches_wasmtime",),
            detail=f"Trace unusable ({trace.trace_status}: {trace.unavailable_reason}); abstaining.",
        )

    if trace.evicted_prefix_unknown:
        return DivergenceRecord(
            aligned=False,
            alignment_status="abstained_truncated_prefix",
            evidence_source=evidence_source,
            affected_value="unknown",
            site_path="",
            suspect_site_paths=(),
            dependency_slice=(),
            discrepancy_kind="evicted_prefix",
            suggested_edit_kinds=(),
            uncertainty="high",
            preconditions=("complete_trace_prefix",),
            detail="Trace was truncated and dropped events; prefix cannot be reliably aligned.",
        )

    if trace.trapped:
        trap_ev = next((e for e in reversed(trace.events) if e.event == "trap"), None)
        site = trap_ev.site_path if trap_ev else ""
        kinds: tuple[EditKind, ...] = (
            ("operand_binding", "loop_bound", "return_value")
            if trace.trap_kind in ("div_by_zero", "oob_memory")
            else ("loop_bound", "comparator", "return_value")
        )
        return DivergenceRecord(
            aligned=True,
            alignment_status="aligned_trap",
            evidence_source=evidence_source,
            affected_value=trace.trap_kind,
            site_path=site,
            suspect_site_paths=(site,) if site else (),
            dependency_slice=(site,) if site else (),
            discrepancy_kind=trace.trap_kind,
            suggested_edit_kinds=kinds,
            uncertainty="low" if site else "medium",
            preconditions=("comparable_deterministic_trap",),
            detail=f"Execution trapped with {trace.trap_kind} at {site or 'unknown'}.",
        )

    if expected_value is not None and trace.final_value == expected_value:
        return DivergenceRecord(
            aligned=False,
            alignment_status="no_divergence",
            evidence_source=evidence_source,
            affected_value="final_value",
            site_path="",
            suspect_site_paths=(),
            dependency_slice=(),
            discrepancy_kind="none",
            suggested_edit_kinds=(),
            uncertainty="low",
            preconditions=(),
            detail="Observed output matches public expectation.",
        )

    struct_sites = _find_structural_sites(ir_module)
    # 1. Named or unnamed positive_mean loop/branch vs division-denominator localization.
    if task_kind == "positive_mean" and input_values is not None:
        base_div = localize_earliest_divergence(
            trace,
            expected_value=expected_value,
            input_values=input_values,
            task_kind=task_kind,
            evidence_source=evidence_source,
        )
        if base_div.discrepancy_kind == "count_advanced_on_nonpositive":
            suspects = tuple(struct_sites["trailing_inc_if"])
            return DivergenceRecord(
                aligned=True,
                alignment_status=base_div.alignment_status,
                evidence_source=evidence_source,
                affected_value="count",
                site_path=suspects[0] if suspects else "",
                suspect_site_paths=suspects,
                dependency_slice=suspects,
                discrepancy_kind=base_div.discrepancy_kind,
                suggested_edit_kinds=("accumulator_update", "comparator"),
                uncertainty="low" if suspects else "medium",
                preconditions=("no_unknown_effects", "non_induction_local"),
                detail=base_div.detail,
            )
        if base_div.discrepancy_kind == "wrong_division_operand":
            suspects = tuple(struct_sites["div_denom"])
            return DivergenceRecord(
                aligned=True,
                alignment_status=base_div.alignment_status,
                evidence_source=evidence_source,
                affected_value="divisor",
                site_path=suspects[0] if suspects else "",
                suspect_site_paths=suspects,
                dependency_slice=suspects,
                discrepancy_kind=base_div.discrepancy_kind,
                suggested_edit_kinds=("operand_binding", "return_value"),
                uncertainty="low" if suspects else "medium",
                preconditions=("checked_count_divisor_guard",),
                detail=base_div.detail,
            )
        if base_div.discrepancy_kind == "loop_bound_exceeded_length":
            suspects = tuple(struct_sites["loop_exit"])
            return DivergenceRecord(
                aligned=True,
                alignment_status=base_div.alignment_status,
                evidence_source=evidence_source,
                affected_value="loop_index",
                site_path=suspects[0] if suspects else "",
                suspect_site_paths=suspects,
                dependency_slice=suspects,
                discrepancy_kind=base_div.discrepancy_kind,
                suggested_edit_kinds=("loop_bound",),
                uncertainty="low" if suspects else "medium",
                preconditions=("loop_progress_preserved",),
                detail=base_div.detail,
            )
        if base_div.discrepancy_kind == "empty_qualifying_return":
            return DivergenceRecord(
                aligned=True,
                alignment_status=base_div.alignment_status,
                evidence_source=evidence_source,
                affected_value="return_value",
                site_path="",
                suspect_site_paths=(),
                dependency_slice=(),
                discrepancy_kind=base_div.discrepancy_kind,
                suggested_edit_kinds=("return_value", "comparator"),
                uncertainty="medium",
                preconditions=(),
                detail=base_div.detail,
            )

    # 2. Helper boundary check (cheapest comparable boundary).
    helper_calls = [e for e in trace.events if e.event in ("helper_entry", "helper_return")]
    if helper_calls and struct_sites["call_local"]:
        h_sites = tuple(struct_sites["call_local"])
        return DivergenceRecord(
            aligned=True,
            alignment_status="aligned_helper_boundary",
            evidence_source=evidence_source,
            affected_value="helper_call",
            site_path=h_sites[0],
            suspect_site_paths=h_sites,
            dependency_slice=tuple(e.site_path for e in helper_calls if e.site_path),
            discrepancy_kind="helper_boundary_mismatch",
            suggested_edit_kinds=("operand_binding", "comparator", "return_value"),
            uncertainty="medium",
            preconditions=("same_type_params_for_swap",),
            detail=(
                f"Observed {len(helper_calls)} helper boundary events before final mismatch "
                f"({trace.final_value} != {expected_value})."
            ),
        )

    # 3. Memory write boundary check.
    mem_writes = [e for e in trace.events if e.event == "memory_write"]
    if mem_writes:
        mw_sites = tuple(dict.fromkeys(e.site_path for e in mem_writes if e.site_path))
        return DivergenceRecord(
            aligned=True,
            alignment_status="aligned_memory_boundary",
            evidence_source=evidence_source,
            affected_value="memory_write",
            site_path=mw_sites[0] if mw_sites else "",
            suspect_site_paths=mw_sites,
            dependency_slice=mw_sites,
            discrepancy_kind="memory_write_mismatch",
            suggested_edit_kinds=("operand_binding", "accumulator_update", "loop_bound"),
            uncertainty="medium",
            preconditions=(),
            detail=f"Observed {len(mem_writes)} memory writes before final mismatch.",
        )

    # 4. Unnamed fallback: if structural trace cannot narrow to a site, mark abstained/ambiguous.
    return DivergenceRecord(
        aligned=False,
        alignment_status="abstained_unaligned_output",
        evidence_source=evidence_source,
        affected_value="final_value",
        site_path="",
        suspect_site_paths=(),
        dependency_slice=(),
        discrepancy_kind="output_mismatch",
        suggested_edit_kinds=("comparator", "operand_binding", "accumulator_update", "loop_bound"),
        uncertainty="high",
        preconditions=(),
        detail=(
            f"Final value {trace.final_value} != {expected_value}, but no intermediate invariant "
            "localized a specific site."
        ),
    )


def generate_general_local_edits(
    ir_module: dict[str, Any],
    *,
    trap_kind: str = "none",
    max_edits: int = 16,
    divergence: DivergenceRecord | None = None,
    gold_site_paths: Sequence[str] | None = None,
    allow_structural_edits: bool = False,
) -> list[LocalEditCandidate]:
    """Generate deduplicated single-site (and optional bounded structural) IR edits.

    Priority order:
      - `gold_site_paths` (diagnostic only) -> matching sites first
      - aligned `divergence` -> `divergence.suspect_site_paths` first, then suggested kinds
      - `trap_kind != "blind"` -> historical failure-class priority ordering
    """
    if not isinstance(ir_module, dict) or not isinstance(ir_module.get("func"), dict):
        return []

    seen: set[str] = {compute_ir_sha256(ir_module)}
    raw_edits: list[LocalEditCandidate] = []
    fn_sig = (ir_module.get("func") or {}).get("sig") or {}
    all_locals = list(fn_sig.get("params") or []) + list(
        (ir_module.get("func") or {}).get("locals") or []
    )
    helpers = list(ir_module.get("helpers") or [])

    def _add(kind: EditKind, desc: str, path: str, cand: dict[str, Any]) -> None:
        dig = compute_ir_sha256(cand)
        if dig in seen:
            return
        seen.add(dig)
        raw_edits.append(
            LocalEditCandidate(
                edit_kind=kind,
                description=desc,
                site_path=path,
                ir_module=cand,
                ir_digest=dig[:16],
            )
        )

    def _visit(
        body: list[dict[str, Any]],
        path: str,
        *,
        in_loop: bool,
        in_block_loop: bool,
        induction_locals: set[int],
        guard_checked_local: int | None,
    ) -> None:
        for i, node in enumerate(body):
            if not isinstance(node, dict):
                continue
            op = str(node.get("op") or "")
            p = f"{path}[{i}]"

            # Optional P1.2 bounded structural region edits (guarded for safety).
            if allow_structural_edits:
                # 1. Move trailing accumulator update inside predicate then_body.
                if (
                    in_loop
                    and op == "if_else"
                    and node.get("result") is None
                    and i + 4 < len(body)
                    and isinstance(body[i + 1], dict)
                    and isinstance(body[i + 2], dict)
                    and isinstance(body[i + 3], dict)
                    and isinstance(body[i + 4], dict)
                    and body[i + 1].get("op") == "local_get"
                    and body[i + 2].get("op") == "i32_const"
                    and body[i + 3].get("op") == "i32_add"
                    and body[i + 4].get("op") == "local_set"
                    and body[i + 1].get("index") == body[i + 4].get("index")
                ):
                    c_idx = int(body[i + 4]["index"])
                    if (
                        c_idx < len(all_locals)
                        and all_locals[c_idx] == "i32"
                        and c_idx not in induction_locals
                        and not _has_unknown_effects_py(node.get("then_body") or [])
                        and not _has_unknown_effects_py(node.get("else_body") or [])
                    ):
                        c = copy.deepcopy(ir_module)
                        target_if = _get_at_path(c, p)
                        parent_list = _get_list_at_path(c, path)
                        inc_nodes = parent_list[i + 1 : i + 5]
                        del parent_list[i + 1 : i + 5]
                        target_if["then_body"] = list(target_if.get("then_body") or []) + inc_nodes
                        _add(
                            "accumulator_update",
                            f"structural: move local[{c_idx}] update inside if_else.then_body",
                            p,
                            c,
                        )

                # 2. Replace division denominator with checked guard count local.
                if (
                    op in ("i32_div_s", "i32_div_u")
                    and guard_checked_local is not None
                    and i >= 1
                    and isinstance(body[i - 1], dict)
                    and body[i - 1].get("op") == "local_get"
                ):
                    den_idx = int(body[i - 1]["index"])
                    if (
                        den_idx != guard_checked_local
                        and den_idx < len(all_locals)
                        and guard_checked_local < len(all_locals)
                        and all_locals[den_idx] == "i32"
                        and all_locals[guard_checked_local] == "i32"
                    ):
                        c = copy.deepcopy(ir_module)
                        _set_at_path(
                            c, f"{path}[{i - 1}]", {"op": "local_get", "index": guard_checked_local}
                        )
                        _add(
                            "operand_binding",
                            f"structural: replace divisor local[{den_idx}] with checked local[{guard_checked_local}]",
                            f"{path}[{i - 1}]",
                            c,
                        )

                # 3. Swap same-type adjacent helper call arguments.
                if (
                    op == "call_local"
                    and i >= 2
                    and isinstance(body[i - 2], dict)
                    and isinstance(body[i - 1], dict)
                    and body[i - 2].get("op") == "local_get"
                    and body[i - 1].get("op") == "local_get"
                ):
                    a_idx = int(body[i - 2]["index"])
                    b_idx = int(body[i - 1]["index"])
                    h_idx = int(node.get("index", -1))
                    if a_idx != b_idx and 0 <= h_idx < len(helpers):
                        h_params = list((helpers[h_idx].get("sig") or {}).get("params") or [])
                        if (
                            len(h_params) >= 2
                            and h_params[-2] == h_params[-1]
                            and a_idx < len(all_locals)
                            and b_idx < len(all_locals)
                            and all_locals[a_idx] == h_params[-1]
                            and all_locals[b_idx] == h_params[-1]
                        ):
                            c = copy.deepcopy(ir_module)
                            _set_at_path(c, f"{path}[{i - 2}]", {"op": "local_get", "index": b_idx})
                            _set_at_path(c, f"{path}[{i - 1}]", {"op": "local_get", "index": a_idx})
                            _add(
                                "operand_binding",
                                f"structural: swap same-type helper[{h_idx}] args local[{a_idx}] <-> local[{b_idx}]",
                                p,
                                c,
                            )

            # Loop exit br_if comparator flips (`trap_fuel` / `trap_oob` priority).
            if (
                op in _GENERAL_LOOP_EXIT_FLIPS
                and i + 1 < len(body)
                and isinstance(body[i + 1], dict)
                and body[i + 1].get("op") == "br_if"
            ):
                for rep_op in _GENERAL_LOOP_EXIT_FLIPS[op]:
                    c = copy.deepcopy(ir_module)
                    _set_at_path(c, p, {"op": rep_op})
                    _add("loop_bound", f"loop exit {op} -> {rep_op}", p, c)

            # Nested block > loop br_if depth flip (`0 <-> 1`).
            if op == "br_if" and in_block_loop:
                d = int(node.get("depth", 0))
                if d in (0, 1):
                    c = copy.deepcopy(ir_module)
                    _set_at_path(c, p, {"op": "br_if", "depth": 1 - d})
                    _add("loop_bound", f"br_if depth {d} -> {1 - d}", p, c)

            # General comparator flips.
            if op in _GENERAL_COMPARATOR_FLIPS:
                for rep_op, kind in _GENERAL_COMPARATOR_FLIPS[op]:
                    c = copy.deepcopy(ir_module)
                    _set_at_path(c, p, {"op": rep_op})
                    _add(kind, f"{op} -> {rep_op}", p, c)

            # Arithmetic / signedness flips.
            if op in _GENERAL_ARITH_FLIPS:
                for rep_op, kind in _GENERAL_ARITH_FLIPS[op]:
                    c = copy.deepcopy(ir_module)
                    _set_at_path(c, p, {"op": rep_op})
                    lbl_kind: EditKind = (
                        "loop_bound"
                        if in_loop
                        and op in ("i32_add", "i32_sub")
                        and i + 1 < len(body)
                        and isinstance(body[i + 1], dict)
                        and body[i + 1].get("op") == "local_set"
                        else kind
                    )
                    _add(lbl_kind, f"{op} -> {rep_op}", p, c)

            # Memory load/stride edits.
            if op == "i32_load":
                c = copy.deepcopy(ir_module)
                _set_at_path(c, p, {"op": "i32_load8_u", "offset": int(node.get("offset", 0))})
                _add("operand_binding", "i32_load -> i32_load8_u", p, c)
            elif op == "i32_load8_u":
                c = copy.deepcopy(ir_module)
                _set_at_path(c, p, {"op": "i32_load", "offset": int(node.get("offset", 0))})
                _add("operand_binding", "i32_load8_u -> i32_load", p, c)

            # Small constant +/-1 tweaks (and stride 4 <-> 1 for memory OOB).
            if op == "i32_const" and "value" in node:
                val = int(node["value"])
                for rep_val, kind in (
                    ((1, "return_value"),)
                    if val == 0
                    else ((0, "return_value"), (2, "comparator"))
                    if val == 1
                    else ((1, "comparator"),)
                    if val == 2
                    else ((1, "operand_binding"),)
                    if val == 4
                    else ((0, "return_value"),)
                    if val == -1
                    else ()
                ):
                    c = copy.deepcopy(ir_module)
                    _set_at_path(c, p, {"op": "i32_const", "value": rep_val})
                    _add(kind, f"i32_const {val} -> {rep_val}", p, c)

            # Adjacent local_get operand swap before non-commutative binary ops.
            if (
                op in _GENERAL_NON_COMM_OPS
                and i >= 2
                and isinstance(body[i - 2], dict)
                and isinstance(body[i - 1], dict)
                and body[i - 2].get("op") == "local_get"
                and body[i - 1].get("op") == "local_get"
                and body[i - 2].get("index") != body[i - 1].get("index")
            ):
                c = copy.deepcopy(ir_module)
                _set_at_path(
                    c, f"{path}[{i - 2}]", {"op": "local_get", "index": int(body[i - 1]["index"])}
                )
                _set_at_path(
                    c, f"{path}[{i - 1}]", {"op": "local_get", "index": int(body[i - 2]["index"])}
                )
                _add("operand_binding", f"swap operands before {op}", p, c)

            # Recurse into structured control-flow bodies.
            if op == "block":
                sub = list(node.get("body") or [])
                has_loop_child = any(isinstance(s, dict) and s.get("op") == "loop" for s in sub)
                _visit(
                    sub,
                    f"{p}.body",
                    in_loop=in_loop,
                    in_block_loop=has_loop_child,
                    induction_locals=induction_locals,
                    guard_checked_local=guard_checked_local,
                )
            elif op == "loop":
                lsub = list(node.get("body") or [])
                _visit(
                    lsub,
                    f"{p}.body",
                    in_loop=True,
                    in_block_loop=in_block_loop,
                    induction_locals=induction_locals | _loop_induction_locals_py(lsub),
                    guard_checked_local=guard_checked_local,
                )
            elif op == "if_else":
                # Detect guard pattern: local_get(k), i32_const(0), i32_gt_s|i32_ne -> if_else
                then_guard = guard_checked_local
                if (
                    i >= 3
                    and isinstance(body[i - 3], dict)
                    and isinstance(body[i - 2], dict)
                    and isinstance(body[i - 1], dict)
                    and body[i - 3].get("op") == "local_get"
                    and body[i - 2].get("op") == "i32_const"
                    and int(body[i - 2].get("value", -1)) == 0
                    and body[i - 1].get("op") in ("i32_gt_s", "i32_ne", "i32_gt_u")
                ):
                    then_guard = int(body[i - 3]["index"])
                _visit(
                    list(node.get("then_body") or []),
                    f"{p}.then_body",
                    in_loop=in_loop,
                    in_block_loop=in_block_loop,
                    induction_locals=induction_locals,
                    guard_checked_local=then_guard,
                )
                _visit(
                    list(node.get("else_body") or []),
                    f"{p}.else_body",
                    in_loop=in_loop,
                    in_block_loop=in_block_loop,
                    induction_locals=induction_locals,
                    guard_checked_local=guard_checked_local,
                )

    _visit(
        list((ir_module.get("func") or {}).get("body") or []),
        "body",
        in_loop=False,
        in_block_loop=False,
        induction_locals=set(),
        guard_checked_local=None,
    )

    def _site_matches(site: str, targets: Sequence[str]) -> bool:
        return any(
            site == t or site.startswith(t + ".") or t.startswith(site + ".") for t in targets
        )

    if gold_site_paths:
        raw_edits.sort(
            key=lambda e: (
                0 if _site_matches(e.site_path, gold_site_paths) else 1,
                0 if e.description.startswith("structural:") else 1,
                e.site_path,
                e.edit_kind,
            )
        )
    elif divergence is not None and divergence.aligned:
        order = divergence.suggested_edit_kinds or _trap_priority_order(trap_kind)
        prio_rank = {k: idx for idx, k in enumerate(order)}
        suspects = divergence.suspect_site_paths
        raw_edits.sort(
            key=lambda e: (
                0 if (suspects and _site_matches(e.site_path, suspects)) else 1,
                0 if e.description.startswith("structural:") else 1,
                prio_rank.get(e.edit_kind, len(prio_rank)),
                e.site_path,
                e.edit_kind,
            )
        )
    elif trap_kind != "blind":
        order = _trap_priority_order(trap_kind)
        prio_rank = {k: idx for idx, k in enumerate(order)}
        raw_edits.sort(
            key=lambda e: (
                prio_rank.get(e.edit_kind, len(prio_rank)),
                e.site_path,
                e.edit_kind,
            )
        )
    return raw_edits[: max(0, int(max_edits))]


def _classify_general_trap_kind(ev: dict[str, Any]) -> str:
    w = ev.get("witness")
    if isinstance(w, dict):
        if not bool(w.get("trapped", False)):
            return "wrong_output"
        cat = str(w.get("trap_category") or "")
        if cat and cat != "none":
            return cat
    if not bool(ev.get("trapped", False)):
        return "wrong_output"
    return classify_trap_category(str(ev.get("trap_reason") or ""))


def _assert_no_hidden_in_cases(cases: Sequence[dict[str, Any]]) -> None:
    for c in cases:
        if isinstance(c, dict):
            for k in c:
                if "hidden" in str(k).lower():
                    raise ValueError(f"Isolation violation: forbidden key {k!r} in repair cases")


def run_general_trace_repair(
    eval_fn: Callable[[dict[str, Any], Sequence[dict[str, Any]]], dict[str, Any]],
    ir_module: dict[str, Any] | None,
    pub_cases: Sequence[dict[str, Any]],
    *,
    strategy: Literal[
        "blind", "failure_class_only", "trace_directed", "gold_site"
    ] = "trace_directed",
    max_edits: int = 4,
    mc: ManifoldClient | None = None,
    fuel: int = 50_000,
    enable_trace: bool = True,
    local_names: Sequence[str] | None = None,
    task_kind: str = "generic",
    gold_site_paths: Sequence[str] | None = None,
    allow_structural_edits: bool = False,
) -> dict[str, Any]:
    """Run witness-first repair on an arbitrary Program IR v2 module (public cases ONLY).

    Explicitly separates:
      - `blind`: unprioritized edits
      - `failure_class_only`: historical P1a control (no intermediate tracing)
      - `trace_directed`: real intermediate tracing on checked i32 cases for BOTH wrong_output & traps
      - `gold_site`: diagnostic-only upper bound with caller-supplied fault sites
    """
    _assert_no_hidden_in_cases(pub_cases)

    def _base_funnel(skip_reason: str = "") -> dict[str, Any]:
        return {
            "eligible": False,
            "attempted": False,
            "captured": False,
            "fidelity_passed": False,
            "aligned": False,
            "ranking_changed": False,
            "edit_attempted": False,
            "public_pass": False,
            "skip_reason": skip_reason,
            "trace_calls": 0,
            "verifier_calls": 0,
            "peak_trace_bytes": 0,
        }

    if not isinstance(ir_module, dict) or not pub_cases:
        return {
            "initial_public_passed": False,
            "repaired_public_passed": False,
            "selected_ir": ir_module,
            "edits_tried": 0,
            "trap_kind": "invalid_ir",
            "trace_used": False,
            "trace_usable": False,
            "trace_status": "unavailable",
            "unavailable_reason": "invalid_ir",
            "witness": None,
            "divergence": None,
            "funnel": _base_funnel("invalid_ir"),
            "applied_edit": None,
        }

    init_ev = eval_fn(ir_module, pub_cases)
    verifier_calls = len(pub_cases)
    if bool(init_ev.get("all_passed", False)):
        f_ok = _base_funnel("already_passed")
        f_ok["public_pass"] = True
        f_ok["verifier_calls"] = verifier_calls
        return {
            "initial_public_passed": True,
            "repaired_public_passed": True,
            "selected_ir": ir_module,
            "edits_tried": 0,
            "trap_kind": "none",
            "trace_used": False,
            "trace_usable": False,
            "trace_status": "skipped",
            "unavailable_reason": "",
            "witness": None,
            "divergence": None,
            "funnel": f_ok,
            "applied_edit": None,
        }

    trap_kind = "blind" if strategy == "blind" else _classify_general_trap_kind(init_ev)
    witness_rec = init_ev.get("witness")
    if isinstance(witness_rec, dict) and isinstance(witness_rec.get("case_index"), int):
        fail_idx = int(witness_rec["case_index"])
    else:
        fail_idx_raw = init_ev.get("first_fail_idx")
        fail_idx = int(fail_idx_raw) if isinstance(fail_idx_raw, int) else 0
    fail_idx = max(0, min(len(pub_cases) - 1, fail_idx))
    witness_case = pub_cases[fail_idx]

    funnel = _base_funnel("")
    funnel["verifier_calls"] = verifier_calls
    trace_used = False
    trace_usable = False
    trace_status = "skipped"
    unavailable_reason = ""
    divergence: DivergenceRecord | None = None

    if strategy == "trace_directed":
        if not enable_trace:
            funnel["skip_reason"] = "trace_disabled"
            trace_status = "disabled"
        elif mc is None:
            funnel["skip_reason"] = "missing_client"
            trace_status = "unavailable"
            unavailable_reason = "missing_client"
        else:
            norm_args, norm_exp, norm_mem, norm_status = normalize_i32_public_case(
                ir_module, witness_case
            )
            if norm_status != "ok" or norm_args is None:
                funnel["skip_reason"] = norm_status
                trace_status = "unavailable"
                unavailable_reason = norm_status
            else:
                funnel["eligible"] = True
                funnel["attempted"] = True
                funnel["trace_calls"] = 1
                tr = trace_program_ir_execution(
                    mc,
                    ir_module,
                    args=norm_args,
                    memory_hex=norm_mem,
                    local_names=local_names,
                    case_handle=f"pub_{fail_idx}",
                    max_events=64,
                    max_bytes=16_384,
                    fuel=fuel,
                    include_site_coords=True,
                )
                trace_used = True
                funnel["captured"] = True
                funnel["peak_trace_bytes"] = tr.peak_bytes
                trace_status = tr.trace_status
                unavailable_reason = tr.unavailable_reason
                if tr.trace_matches_wasmtime and tr.trace_status == "ok":
                    funnel["fidelity_passed"] = True
                    trace_usable = True
                    if tr.trapped:
                        trap_kind = tr.trap_kind
                    divergence = localize_general_divergence(
                        tr,
                        ir_module,
                        expected_value=norm_exp,
                        input_values=witness_case.get("raw_elements"),
                        local_names=local_names,
                        task_kind=task_kind,
                        evidence_source="deployable_public",
                    )
                    funnel["aligned"] = bool(divergence.aligned)
                    if not divergence.aligned:
                        funnel["skip_reason"] = divergence.alignment_status
                else:
                    funnel["skip_reason"] = unavailable_reason or trace_status

    baseline_fc_cands = generate_general_local_edits(
        ir_module,
        trap_kind="blind" if strategy == "blind" else _classify_general_trap_kind(init_ev),
        max_edits=max(1, int(max_edits)),
        allow_structural_edits=allow_structural_edits,
    )
    cands = generate_general_local_edits(
        ir_module,
        trap_kind=trap_kind,
        max_edits=max(1, int(max_edits)),
        divergence=divergence if strategy == "trace_directed" else None,
        gold_site_paths=gold_site_paths if strategy == "gold_site" else None,
        allow_structural_edits=allow_structural_edits,
    )
    funnel["ranking_changed"] = [c.ir_digest for c in cands] != [
        c.ir_digest for c in baseline_fc_cands
    ]

    tried = 0
    for cand in cands:
        tried += 1
        funnel["edit_attempted"] = True
        w_ev = eval_fn(cand.ir_module, [witness_case])
        funnel["verifier_calls"] += 1
        if not bool(w_ev.get("all_passed", False)):
            continue
        f_ev = eval_fn(cand.ir_module, pub_cases)
        funnel["verifier_calls"] += len(pub_cases)
        if bool(f_ev.get("all_passed", False)):
            funnel["public_pass"] = True
            return {
                "initial_public_passed": False,
                "repaired_public_passed": True,
                "selected_ir": cand.ir_module,
                "edits_tried": tried,
                "trap_kind": trap_kind,
                "trace_used": trace_used,
                "trace_usable": trace_usable,
                "trace_status": trace_status,
                "unavailable_reason": unavailable_reason,
                "witness": witness_rec,
                "divergence": divergence.to_dict() if divergence is not None else None,
                "funnel": funnel,
                "applied_edit": {
                    "edit_kind": cand.edit_kind,
                    "description": cand.description,
                    "site_path": cand.site_path,
                    "candidate_digest": cand.ir_digest,
                },
            }

    return {
        "initial_public_passed": False,
        "repaired_public_passed": False,
        "selected_ir": ir_module,
        "edits_tried": tried,
        "trap_kind": trap_kind,
        "trace_used": trace_used,
        "trace_usable": trace_usable,
        "trace_status": trace_status,
        "unavailable_reason": unavailable_reason,
        "witness": witness_rec,
        "divergence": divergence.to_dict() if divergence is not None else None,
        "funnel": funnel,
        "applied_edit": None,
    }


def compare_structural_vs_local_vs_resampling(
    mc: ManifoldClient,
    fixtures: Sequence[dict[str, Any]],
    *,
    budget: int = 6,
) -> dict[str, Any]:
    """Compare single typed structural edit, 1-instruction edit, and resampling at equal cost."""
    arms = ("structural_region_edit", "local_instruction_edit", "resampling_control")
    summary: dict[str, dict[str, Any]] = {}
    for arm in arms:
        hid_solved = 0
        pub_solved = 0
        false_edits = 0
        avoided_synth = 0
        regressions = 0
        wrong_accepts = 0
        single_bug_total = 0
        clean_total = 0

        def _eval_pub(mod: dict[str, Any], cases: Sequence[dict[str, Any]]) -> dict[str, Any]:
            rows: list[dict[str, Any]] = []
            for idx, c in enumerate(cases):
                try:
                    res = mc.run(
                        args=[int(a) for a in c["args"]],
                        ir=mod,
                        memory_hex=c.get("memory_hex"),
                        fuel=50_000,
                    )
                except ManifoldError as exc:
                    rows.append(
                        {
                            "case_index": idx,
                            "passed": False,
                            "trapped": False,
                            "error": str(exc),
                            "expected": c["expect"],
                            "observed": None,
                        }
                    )
                    continue
                ok = (
                    bool(res.get("ok"))
                    and not bool(res.get("trapped"))
                    and res.get("result_i32") == c["expect"]
                )
                rows.append(
                    {
                        "case_index": idx,
                        "passed": ok,
                        "trapped": bool(res.get("trapped")),
                        "trap_reason": str(res.get("trap_reason") or ""),
                        "expected": c["expect"],
                        "observed": None if res.get("trapped") else res.get("result_i32"),
                    }
                )
            return aggregate_case_outcomes(rows)

        for fx in fixtures:
            pub_cases = list(fx["public_cases"])
            hid_cases = list(fx["hidden_cases"])
            kind = str(fx.get("kind", "single_bug"))
            if kind == "single_bug":
                single_bug_total += 1
            elif kind in ("clean_control", "equivalent_control"):
                clean_total += 1

            init_ok = bool(_eval_pub(fx["ir_module"], pub_cases)["all_passed"])
            if arm == "resampling_control":
                # Simulated equal-budget independent resampling: uses provided alternate IRs if any.
                alts = list(fx.get("resample_candidates") or [])[:budget]
                selected = fx["ir_module"]
                p_ok = init_ok
                if not p_ok:
                    for alt in alts:
                        if bool(_eval_pub(alt, pub_cases)["all_passed"]):
                            selected = alt
                            p_ok = True
                            break
                rep_applied = selected is not fx["ir_module"]
            else:
                rep = run_general_trace_repair(
                    _eval_pub,
                    fx["ir_module"],
                    pub_cases,
                    strategy="trace_directed",
                    max_edits=budget,
                    mc=mc,
                    local_names=fx.get("local_names"),
                    task_kind=str(fx.get("task_kind", "generic")),
                    allow_structural_edits=(arm == "structural_region_edit"),
                )
                selected = rep["selected_ir"]
                p_ok = bool(rep["repaired_public_passed"])
                rep_applied = rep["applied_edit"] is not None

            h_ok = bool(_eval_pub(selected, hid_cases)["all_passed"])
            if kind in ("clean_control", "equivalent_control") and rep_applied:
                false_edits += 1
            if kind == "single_bug" and p_ok and h_ok:
                avoided_synth += 1
            if init_ok and not h_ok:
                regressions += 1
            if p_ok and not h_ok:
                wrong_accepts += 1
            if p_ok:
                pub_solved += 1
            if h_ok:
                hid_solved += 1

        summary[arm] = {
            "total_fixtures": len(fixtures),
            "single_bug_total": single_bug_total,
            "clean_control_total": clean_total,
            "public_solved": pub_solved,
            "hidden_solved": hid_solved,
            "avoided_synthesis": avoided_synth,
            "false_edits": false_edits,
            "regressions": regressions,
            "wrong_accepts": wrong_accepts,
            "budget": budget,
        }
    return {"schema_version": 1, "budget": budget, "arms": summary}
