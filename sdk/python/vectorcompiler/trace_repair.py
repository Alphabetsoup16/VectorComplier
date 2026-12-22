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
    def __init__(self, kind: str, detail: str) -> None:
        super().__init__(detail)
        self.kind = kind
        self.detail = detail


@dataclass(frozen=True, slots=True)
class TraceEvent:
    """One bounded structured observation emitted during Program IR v2 tracing."""

    seq: int
    stage: str
    logical_index: int
    event: str
    observations: dict[str, int | str | bool]

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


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

    def to_dict(self) -> dict[str, Any]:
        return {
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
    def __init__(self, *, max_events: int, max_bytes: int) -> None:
        self._max_events = max(1, int(max_events))
        self._max_bytes = max(128, int(max_bytes))
        self._events: list[TraceEvent] = []
        self._cur_bytes = 0
        self.peak_bytes = 0
        self.events_dropped = 0
        self.truncated = False
        self._seq = 0

    def emit(
        self,
        *,
        stage: str,
        logical_index: int,
        event: str,
        observations: dict[str, int | str | bool],
    ) -> None:
        ev = TraceEvent(
            seq=self._seq,
            stage=stage,
            logical_index=int(logical_index),
            event=event,
            observations=dict(observations),
        )
        self._seq += 1
        encoded_len = len(
            json.dumps(ev.to_dict(), sort_keys=True, separators=(",", ":")).encode("utf-8")
        )
        if len(self._events) >= self._max_events or self._cur_bytes + encoded_len > self._max_bytes:
            self.truncated = True
            self.events_dropped += 1
            return
        self._events.append(ev)
        self._cur_bytes += encoded_len
        if self._cur_bytes > self.peak_bytes:
            self.peak_bytes = self._cur_bytes

    def freeze(self) -> tuple[TraceEvent, ...]:
        return tuple(self._events)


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
) -> None:
    for node in body:
        fuel_state[0] += 1
        if fuel_state[0] > fuel_state[1]:
            raise _EvalTrap("trap_fuel", "fuel exhausted in trace evaluator")
        op = str(node.get("op") or "")
        if op == "i32_const":
            stack.append(_i32(int(node["value"])))
        elif op == "i64_const":
            stack.append(_i64(int(node["value"])))
        elif op == "local_get":
            stack.append(locals_vec[int(node["index"])])
        elif op == "local_set":
            idx = int(node["index"])
            locals_vec[idx] = stack.pop()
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
                raise _EvalTrap("div_by_zero", "integer divide by zero")
            if _i32(a) == -0x80000000 and _i32(b) == -1:
                raise _EvalTrap("int_overflow", "signed i32 division overflow")
            stack.append(_trunc_div_i32(a, b))
        elif op == "i32_rem_s":
            b, a = stack.pop(), stack.pop()
            if _i32(b) == 0:
                raise _EvalTrap("div_by_zero", "integer remainder by zero")
            stack.append(_trunc_rem_i32(a, b))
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
        elif op == "i32_gt_s":
            b, a = stack.pop(), stack.pop()
            stack.append(1 if _i32(a) > _i32(b) else 0)
        elif op == "i32_le_s":
            b, a = stack.pop(), stack.pop()
            stack.append(1 if _i32(a) <= _i32(b) else 0)
        elif op == "i32_ge_s":
            b, a = stack.pop(), stack.pop()
            stack.append(1 if _i32(a) >= _i32(b) else 0)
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
                raise _EvalTrap("oob_memory", f"i32_load oob at {addr}")
            stack.append(int(struct.unpack_from("<i", mem, addr)[0]))
        elif op == "i32_store":
            val = stack.pop()
            addr = stack.pop() + int(node.get("offset", 0))
            if addr < 0 or addr + 4 > len(mem):
                raise _EvalTrap("oob_memory", f"i32_store oob at {addr}")
            struct.pack_into("<i", mem, addr, _i32(val))
            buf.emit(
                stage=stage,
                logical_index=loop_iter_counter[0],
                event="memory_write",
                observations={"addr": addr, "value": _i32(val)},
            )
        elif op == "i32_load8_u":
            addr = stack.pop() + int(node.get("offset", 0))
            if addr < 0 or addr + 1 > len(mem):
                raise _EvalTrap("oob_memory", f"i32_load8_u oob at {addr}")
            stack.append(int(mem[addr]))
        elif op == "i32_store8":
            val = stack.pop()
            addr = stack.pop() + int(node.get("offset", 0))
            if addr < 0 or addr + 1 > len(mem):
                raise _EvalTrap("oob_memory", f"i32_store8 oob at {addr}")
            mem[addr] = int(val) & 0xFF
            buf.emit(
                stage=stage,
                logical_index=loop_iter_counter[0],
                event="memory_write",
                observations={"addr": addr, "value": int(mem[addr])},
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
                )
            except _SignalBreak as br:
                if br.depth > 0:
                    raise _SignalBreak(br.depth - 1) from None
        elif op == "loop":
            sub = node.get("body") or []
            while True:
                iter_idx = loop_iter_counter[0]
                loop_iter_counter[0] += 1
                buf.emit(
                    stage=stage,
                    logical_index=iter_idx,
                    event="loop_iter",
                    observations=_snapshot_locals(locals_vec, local_names),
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
            )
            branch_body = node.get("then_body") if cond != 0 else node.get("else_body")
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
            )
        elif op == "call_local":
            h_idx = int(node["index"])
            h_fn = helpers[h_idx]
            h_params = h_fn.get("sig", {}).get("params") or []
            h_args = [stack.pop() for _ in range(len(h_params))][::-1]
            h_locals = h_args + [0] * len(h_fn.get("locals") or [])
            h_stack: list[int] = []
            buf.emit(
                stage=f"helper_{h_idx}",
                logical_index=loop_iter_counter[0],
                event="helper_entry",
                observations={f"a{i}": int(a) for i, a in enumerate(h_args)},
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
                )
            except _SignalReturn:
                pass
            h_ret = h_stack[-1] if h_stack else 0
            buf.emit(
                stage=f"helper_{h_idx}",
                logical_index=loop_iter_counter[0],
                event="helper_return",
                observations={"return": int(h_ret)},
            )
            if h_fn.get("sig", {}).get("results"):
                stack.append(h_ret)
        elif op == "return":
            raise _SignalReturn()
        else:
            raise _EvalTrap("unsupported_op", f"unsupported op in trace evaluator: {op!r}")


def trace_program_ir_execution(
    mc: ManifoldClient,
    ir_module: dict[str, Any],
    *,
    args: Sequence[int],
    memory_hex: str | None = None,
    local_names: Sequence[str] | None = None,
    stage: str = "root",
    case_handle: str = "case_0",
    contract_digest: str = "",
    evidence_source: EvidenceSource = "deployable_public",
    max_events: int = 64,
    max_bytes: int = 16_384,
    fuel: int = 50_000,
) -> ExecutionTrace:
    """Trace a Program IR v2 module with strict ring-buffer caps and live Wasmtime parity check."""
    prog_digest = compute_ir_sha256(ir_module)[:16]
    buf = _BoundedTraceBuffer(max_events=max_events, max_bytes=max_bytes)

    mem_pages = int(ir_module.get("memory_pages") or 0)
    mem_size = max(mem_pages * 65536, (len(memory_hex) // 2 if memory_hex else 0))
    mem = bytearray(mem_size)
    if memory_hex:
        raw = bytes.fromhex(memory_hex)
        mem[: len(raw)] = raw

    fn = ir_module.get("func") or {}
    locals_vec = [_i32(a) for a in args] + [0] * len(fn.get("locals") or [])
    stack: list[int] = []
    fuel_state = [0, max(1, int(fuel))]
    loop_iter_counter = [0]
    trapped = False
    trap_kind = "none"
    final_val: int | None = None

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
        )
    except _SignalReturn:
        pass
    except _EvalTrap as exc:
        trapped = True
        trap_kind = exc.kind
        buf.emit(
            stage=stage,
            logical_index=loop_iter_counter[0],
            event="trap",
            observations={"trap_kind": trap_kind},
        )

    if not trapped:
        final_val = _i32(stack[-1]) if stack else 0
        buf.emit(
            stage=stage,
            logical_index=loop_iter_counter[0],
            event="root_exit",
            observations={"final_value": final_val, **_snapshot_locals(locals_vec, local_names)},
        )

    # Mandatory fidelity check against uninstrumented live Wasmtime.
    wasm_trapped = False
    wasm_val: int | None = None
    try:
        w_res = mc.run(
            args=[int(a) for a in args],
            ir=ir_module,
            memory_hex=memory_hex,
            fuel=fuel,
        )
        wasm_trapped = bool(w_res.get("trapped")) or not bool(w_res.get("ok"))
        if not wasm_trapped:
            wasm_val = _i32(int(w_res.get("result_i32", 0)))
    except ManifoldError:
        wasm_trapped = True

    matches_wasmtime = (trapped == wasm_trapped) and (trapped or final_val == wasm_val)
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


def generate_general_local_edits(
    ir_module: dict[str, Any],
    *,
    trap_kind: str = "none",
    max_edits: int = 16,
) -> list[LocalEditCandidate]:
    """Generate deduplicated single-site local IR edits across general Program IR v2 functions.

    When `trap_kind != "blind"`, candidates are deterministically prioritized by failure class
    (`trap_fuel` -> loop bounds/induction steps first; `oob_memory` -> bounds/loads first;
    `wrong_output` -> comparators/operands/constants first).
    """
    if not isinstance(ir_module, dict) or not isinstance(ir_module.get("func"), dict):
        return []

    seen: set[str] = {compute_ir_sha256(ir_module)}
    raw_edits: list[LocalEditCandidate] = []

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
        body: list[dict[str, Any]], path: str, *, in_loop: bool, in_block_loop: bool
    ) -> None:
        for i, node in enumerate(body):
            if not isinstance(node, dict):
                continue
            op = str(node.get("op") or "")
            p = f"{path}[{i}]"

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
                _visit(sub, f"{p}.body", in_loop=in_loop, in_block_loop=has_loop_child)
            elif op == "loop":
                _visit(
                    list(node.get("body") or []),
                    f"{p}.body",
                    in_loop=True,
                    in_block_loop=in_block_loop,
                )
            elif op == "if_else":
                _visit(
                    list(node.get("then_body") or []),
                    f"{p}.then_body",
                    in_loop=in_loop,
                    in_block_loop=in_block_loop,
                )
                _visit(
                    list(node.get("else_body") or []),
                    f"{p}.else_body",
                    in_loop=in_loop,
                    in_block_loop=in_block_loop,
                )

    _visit(
        list((ir_module.get("func") or {}).get("body") or []),
        "body",
        in_loop=False,
        in_block_loop=False,
    )

    if trap_kind != "blind":
        order = _trap_priority_order(trap_kind)
        prio_rank = {k: idx for idx, k in enumerate(order)}
        raw_edits.sort(
            key=lambda e: (prio_rank.get(e.edit_kind, len(prio_rank)), e.site_path, e.edit_kind)
        )
    return raw_edits[: max(0, int(max_edits))]


def _classify_general_trap_kind(ev: dict[str, Any]) -> str:
    if not bool(ev.get("trapped", False)):
        return "wrong_output"
    reason = str(ev.get("trap_reason") or "").lower()
    if "fuel" in reason or "exhaust" in reason:
        return "trap_fuel"
    if "out of bounds" in reason or "oob" in reason or "memory" in reason:
        return "oob_memory"
    return "trap_other"


def run_general_trace_repair(
    eval_fn: Callable[[dict[str, Any], Sequence[dict[str, Any]]], dict[str, Any]],
    ir_module: dict[str, Any] | None,
    pub_cases: Sequence[dict[str, Any]],
    *,
    strategy: Literal["blind", "trace_directed"] = "trace_directed",
    max_edits: int = 4,
    mc: ManifoldClient | None = None,
    fuel: int = 50_000,
) -> dict[str, Any]:
    """Run witness-first local repair on an arbitrary frozen-model Program IR v2 module.

    Strictly operates on `pub_cases` only. `eval_fn(mod, cases)` must return a dict with
    `all_passed`, `passed`, `trapped`, `trap_reason`, and optionally `first_fail_idx`.
    """
    if not isinstance(ir_module, dict) or not pub_cases:
        return {
            "initial_public_passed": False,
            "repaired_public_passed": False,
            "selected_ir": ir_module,
            "edits_tried": 0,
            "trap_kind": "invalid_ir",
            "trace_used": False,
            "applied_edit": None,
        }

    init_ev = eval_fn(ir_module, pub_cases)
    if bool(init_ev.get("all_passed", False)):
        return {
            "initial_public_passed": True,
            "repaired_public_passed": True,
            "selected_ir": ir_module,
            "edits_tried": 0,
            "trap_kind": "none",
            "trace_used": False,
            "applied_edit": None,
        }

    trap_kind = "blind" if strategy == "blind" else _classify_general_trap_kind(init_ev)
    fail_idx_raw = init_ev.get("first_fail_idx")
    fail_idx = int(fail_idx_raw) if isinstance(fail_idx_raw, int) else 0
    fail_idx = max(0, min(len(pub_cases) - 1, fail_idx))
    witness = pub_cases[fail_idx]
    trace_used = False

    if (
        strategy == "trace_directed"
        and mc is not None
        and trap_kind == "trap_other"
        and isinstance(witness.get("args"), list)
        and (not witness["args"] or isinstance(witness["args"][0], int))
    ):
        tr = trace_program_ir_execution(
            mc,
            ir_module,
            args=[int(a) for a in witness["args"]],
            memory_hex=witness.get("memory_hex"),
            max_events=32,
            max_bytes=8_192,
            fuel=fuel,
        )
        trace_used = True
        if tr.trace_matches_wasmtime and tr.trapped:
            trap_kind = tr.trap_kind

    cands = generate_general_local_edits(
        ir_module,
        trap_kind=trap_kind,
        max_edits=max(1, int(max_edits)),
    )
    tried = 0
    for cand in cands:
        tried += 1
        # Witness-first uninstrumented check.
        w_ev = eval_fn(cand.ir_module, [witness])
        if not bool(w_ev.get("all_passed", False)):
            continue
        # Full public revalidation uninstrumented.
        f_ev = eval_fn(cand.ir_module, pub_cases)
        if bool(f_ev.get("all_passed", False)):
            return {
                "initial_public_passed": False,
                "repaired_public_passed": True,
                "selected_ir": cand.ir_module,
                "edits_tried": tried,
                "trap_kind": trap_kind,
                "trace_used": trace_used,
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
        "applied_edit": None,
    }
