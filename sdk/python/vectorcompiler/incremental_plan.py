"""Incremental plan reuse and differential edit verification (Issue #23 Phase 3).

Builds directly on `vectorcompiler.helper_library` (`compute_helper_semantic_id`,
`compute_ir_sha256`, `verify_helper_actually_executed`, `HelperContract`, `HelperEvidence`)
without duplicating helper identity logic.

Features:
- Content-addressed `PlanNode`, `PlanEdge`, `PlanGraph`, and `InvalidationReport`
- Off/on `IncrementalPlanCache` with namespace/tenant isolation, entry/byte caps,
  LRU/FIFO eviction, and atomic snapshot save/load with `.prev.json` rollback
- Conservative whole-graph invalidation on `schema_version` change, `aliases=True`,
  `effect_class == "unknown"`, or edge/topology/root changes
- Fine-grained node invalidation with topological downstream propagation
- Live Wasmtime-runnable fee pipeline (`filter -> fee -> cap -> sum` vs
  `filter -> fee -> sum -> cap`) and independent pure-Python oracle covering all
  5 Issue #23 Phase 3 edit scenarios
"""

from __future__ import annotations

import copy
import json
import os
import struct
import tempfile
import time
from collections import OrderedDict, deque
from collections.abc import Callable, Sequence
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Literal

from .client import ManifoldClient
from .helper_library import (
    HelperContract,
    HelperEvidence,
    compute_helper_semantic_id,
    compute_ir_sha256,
    verify_helper_actually_executed,
)

PlanEffectClass = Literal["pure", "mem_read", "mem_write", "unknown"]
PlanExecMode = Literal["full_rebuild", "full_plan_hit", "incremental_hit", "cache_disabled"]
EvictionPolicy = Literal["lru", "fifo"]

PLAN_CACHE_SCHEMA_VERSION = 1

_VALID_EFFECT_CLASSES = frozenset({"pure", "mem_read", "mem_write", "unknown"})
_VALID_EVICTION_POLICIES = frozenset({"lru", "fifo"})

__all__ = [
    "PLAN_CACHE_SCHEMA_VERSION",
    "EvictionPolicy",
    "HelperContract",
    "HelperEvidence",
    "IncrementalPlanCache",
    "IncrementalPlanCacheStats",
    "InvalidationReport",
    "PlanEdge",
    "PlanEffectClass",
    "PlanExecMode",
    "PlanExecutionResult",
    "PlanGraph",
    "PlanNode",
    "build_fee_pipeline_plan",
    "compute_helper_semantic_id",
    "compute_ir_sha256",
    "eval_fee_pipeline_oracle",
    "exec_fee_pipeline_wasmtime",
    "synth_fee_pipeline_node_ir",
    "verify_fee_helper_trace",
    "verify_helper_actually_executed",
]


def _normalize_constants(raw: dict[str, int] | None) -> dict[str, int]:
    if raw is None:
        return {}
    return {str(k): int(v) for k, v in sorted(raw.items())}


def _i32_wrap(val: int) -> int:
    masked = val & 0xFFFFFFFF
    return masked - 0x100000000 if masked & 0x80000000 else masked


def _i32_trunc_div_toward_zero(num: int, den: int) -> int:
    """Signed division truncating toward zero (matching Wasm `i32.div_s` / `i64.div_s`)."""
    if den == 0:
        raise ZeroDivisionError("integer divide by zero")
    q = abs(num) // abs(den)
    return -q if (num < 0) ^ (den < 0) else q


@dataclass(frozen=True)
class PlanNode:
    """One typed computation node in a cached `PlanGraph`."""

    node_id: str
    role: str
    helper_semantic_id: str
    params: tuple[str, ...]
    result_type: str
    effect_class: PlanEffectClass
    constants: dict[str, int]
    rounding: str
    overflow: str
    ir_module: dict[str, Any] | None = None
    ir_sha256: str = ""
    version: int = 1

    def __post_init__(self) -> None:
        if self.effect_class not in _VALID_EFFECT_CLASSES:
            raise ValueError(f"invalid effect_class: {self.effect_class!r}")
        if self.version < 1:
            raise ValueError(f"node version must be >= 1, got {self.version}")

    def semantic_signature(self) -> tuple[Any, ...]:
        """Return tuple of semantic fields whose change forces node invalidation."""
        return (
            self.role,
            self.helper_semantic_id,
            self.params,
            self.result_type,
            self.effect_class,
            tuple(sorted(self.constants.items())),
            self.rounding,
            self.overflow,
            self.version,
        )

    def to_dict(self) -> dict[str, Any]:
        return {
            "node_id": self.node_id,
            "role": self.role,
            "helper_semantic_id": self.helper_semantic_id,
            "params": list(self.params),
            "result_type": self.result_type,
            "effect_class": self.effect_class,
            "constants": _normalize_constants(self.constants),
            "rounding": self.rounding,
            "overflow": self.overflow,
            "ir_module": copy.deepcopy(self.ir_module) if self.ir_module is not None else None,
            "ir_sha256": self.ir_sha256,
            "version": int(self.version),
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> PlanNode:
        eff = str(data.get("effect_class", "pure"))
        if eff not in _VALID_EFFECT_CLASSES:
            raise ValueError(f"invalid effect_class: {eff!r}")
        ir_mod = data.get("ir_module")
        if ir_mod is not None and not isinstance(ir_mod, dict):
            raise ValueError("ir_module must be a dict or null")
        return cls(
            node_id=str(data["node_id"]),
            role=str(data["role"]),
            helper_semantic_id=str(data["helper_semantic_id"]),
            params=tuple(str(x) for x in data["params"]),
            result_type=str(data["result_type"]),
            effect_class=eff,  # type: ignore[arg-type]
            constants=_normalize_constants(data.get("constants")),
            rounding=str(data.get("rounding", "none")),
            overflow=str(data.get("overflow", "i32_wrapping")),
            ir_module=copy.deepcopy(ir_mod) if ir_mod is not None else None,
            ir_sha256=str(data.get("ir_sha256", "")),
            version=int(data.get("version", 1)),
        )


@dataclass(frozen=True)
class PlanEdge:
    """Typed directed dataflow or effect-ordering edge connecting two `PlanNode`s."""

    src: str
    dst: str
    port: str
    val_type: str
    effect_ordered: bool = False

    def key(self) -> tuple[str, str, str, str, bool]:
        return (self.src, self.dst, self.port, self.val_type, bool(self.effect_ordered))

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> PlanEdge:
        return cls(
            src=str(data["src"]),
            dst=str(data["dst"]),
            port=str(data["port"]),
            val_type=str(data["val_type"]),
            effect_ordered=bool(data.get("effect_ordered", False)),
        )


@dataclass(frozen=True)
class PlanGraph:
    """Typed DAG plan graph subject to incremental reuse and invalidation."""

    plan_id: str
    namespace: str
    nodes: tuple[PlanNode, ...]
    edges: tuple[PlanEdge, ...]
    root_id: str
    evidence_status: str = "untested"
    schema_version: int = 1
    aliases: bool = False

    def __post_init__(self) -> None:
        ids = [n.node_id for n in self.nodes]
        if len(ids) != len(set(ids)):
            raise ValueError(f"duplicate node_id in PlanGraph {self.plan_id!r}")
        id_set = set(ids)
        if self.nodes and self.root_id not in id_set:
            raise ValueError(f"root_id {self.root_id!r} not in PlanGraph nodes")
        for edge in self.edges:
            if edge.src not in id_set or edge.dst not in id_set:
                raise ValueError(
                    f"edge ({edge.src!r} -> {edge.dst!r}) references unknown node in {self.plan_id!r}"
                )

    def node_map(self) -> dict[str, PlanNode]:
        return {n.node_id: n for n in self.nodes}

    def topological_order(self) -> tuple[str, ...]:
        """Return deterministic topological node ordering; raise `ValueError` on cycles."""
        in_deg: dict[str, int] = {n.node_id: 0 for n in self.nodes}
        outgoing: dict[str, list[str]] = {n.node_id: [] for n in self.nodes}
        for edge in self.edges:
            outgoing[edge.src].append(edge.dst)
            in_deg[edge.dst] += 1
        ready = deque(sorted(nid for nid, deg in in_deg.items() if deg == 0))
        order: list[str] = []
        while ready:
            cur = ready.popleft()
            order.append(cur)
            for nxt in sorted(outgoing[cur]):
                in_deg[nxt] -= 1
                if in_deg[nxt] == 0:
                    ready.append(nxt)
        if len(order) != len(self.nodes):
            raise ValueError(f"cycle detected in PlanGraph {self.plan_id!r}")
        return tuple(order)

    def to_dict(self) -> dict[str, Any]:
        return {
            "plan_id": self.plan_id,
            "namespace": self.namespace,
            "nodes": [n.to_dict() for n in self.nodes],
            "edges": [e.to_dict() for e in self.edges],
            "root_id": self.root_id,
            "evidence_status": self.evidence_status,
            "schema_version": int(self.schema_version),
            "aliases": bool(self.aliases),
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> PlanGraph:
        return cls(
            plan_id=str(data["plan_id"]),
            namespace=str(data["namespace"]),
            nodes=tuple(PlanNode.from_dict(x) for x in data["nodes"]),
            edges=tuple(PlanEdge.from_dict(x) for x in data["edges"]),
            root_id=str(data["root_id"]),
            evidence_status=str(data.get("evidence_status", "untested")),
            schema_version=int(data.get("schema_version", 1)),
            aliases=bool(data.get("aliases", False)),
        )


@dataclass(frozen=True)
class InvalidationReport:
    """Result of comparing two `PlanGraph` revisions for incremental reuse."""

    invalidated_node_ids: tuple[str, ...]
    reused_node_ids: tuple[str, ...]
    reasons: dict[str, str]
    full_rebuild_required: bool


@dataclass(frozen=True)
class PlanExecutionResult:
    """Structured result emitted by `IncrementalPlanCache.execute_or_reuse(...)`."""

    mode: PlanExecMode
    avoided_synth_nodes: int
    invalidated_nodes: tuple[str, ...]
    synthesized_nodes: tuple[str, ...]
    value: Any
    exec_ms: float
    miss_overhead_ms: float
    invalidation: InvalidationReport | None = None


@dataclass
class IncrementalPlanCacheStats:
    """Structured counters maintained by `IncrementalPlanCache`."""

    full_rebuilds: int = 0
    full_plan_hits: int = 0
    incremental_hits: int = 0
    avoided_synth_nodes: int = 0
    invalidated_nodes: int = 0
    snapshot_rollbacks: int = 0
    miss_overhead_ms: float = 0.0
    evictions: int = 0
    last_rollback_reason: str = ""

    def as_dict(self) -> dict[str, Any]:
        return {
            "full_rebuilds": self.full_rebuilds,
            "full_plan_hits": self.full_plan_hits,
            "incremental_hits": self.incremental_hits,
            "avoided_synth_nodes": self.avoided_synth_nodes,
            "invalidated_nodes": self.invalidated_nodes,
            "snapshot_rollbacks": self.snapshot_rollbacks,
            "miss_overhead_ms": round(self.miss_overhead_ms, 4),
            "evictions": self.evictions,
            "last_rollback_reason": self.last_rollback_reason,
        }


@dataclass
class _CachedPlanEntry:
    plan: PlanGraph
    node_irs: dict[str, dict[str, Any]]
    node_sha256: dict[str, str]
    size_bytes: int
    _meta: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return {
            "plan": self.plan.to_dict(),
            "node_irs": {k: copy.deepcopy(v) for k, v in sorted(self.node_irs.items())},
            "node_sha256": {k: str(v) for k, v in sorted(self.node_sha256.items())},
        }


def _estimate_entry_bytes(plan: PlanGraph, node_irs: dict[str, dict[str, Any]]) -> int:
    payload = {
        "plan": plan.to_dict(),
        "node_irs": node_irs,
    }
    return len(json.dumps(payload, sort_keys=True, separators=(",", ":")).encode("utf-8"))


class IncrementalPlanCache:
    """Tenant-scoped, bounded, snapshot-durable incremental plan reuse cache."""

    def __init__(
        self,
        *,
        enabled: bool = True,
        max_entries: int = 64,
        max_bytes: int = 2_097_152,
        eviction_policy: EvictionPolicy = "lru",
    ) -> None:
        if max_entries < 0:
            raise ValueError(f"max_entries must be >= 0, got {max_entries}")
        if max_bytes <= 0:
            raise ValueError(f"max_bytes must be > 0, got {max_bytes}")
        if eviction_policy not in _VALID_EVICTION_POLICIES:
            raise ValueError(f"invalid eviction_policy: {eviction_policy!r}")
        self.enabled = bool(enabled)
        self.max_entries = int(max_entries)
        self.max_bytes = int(max_bytes)
        self.eviction_policy: EvictionPolicy = eviction_policy
        self._entries: OrderedDict[tuple[str, str], _CachedPlanEntry] = OrderedDict()
        self._total_bytes: int = 0
        self.stats = IncrementalPlanCacheStats()

    @property
    def entry_count(self) -> int:
        return len(self._entries)

    @property
    def total_bytes(self) -> int:
        return self._total_bytes

    def keys(self, *, namespace: str | None = None) -> list[tuple[str, str]]:
        if namespace is None:
            return list(self._entries.keys())
        ns = str(namespace)
        return [k for k in self._entries if k[0] == ns]

    def get_plan(self, namespace: str, plan_id: str) -> PlanGraph | None:
        entry = self._entries.get((str(namespace), str(plan_id)))
        return entry.plan if entry is not None else None

    def clear(self) -> None:
        self._entries.clear()
        self._total_bytes = 0

    def _evict_if_needed(self) -> None:
        while self._entries and (
            len(self._entries) > self.max_entries or self._total_bytes > self.max_bytes
        ):
            _, evicted = self._entries.popitem(last=False)
            self._total_bytes -= evicted.size_bytes
            self.stats.evictions += 1

    def _put_entry(
        self,
        key: tuple[str, str],
        plan: PlanGraph,
        node_irs: dict[str, dict[str, Any]],
        node_sha256: dict[str, str],
    ) -> None:
        if self.max_entries == 0:
            return
        size_bytes = _estimate_entry_bytes(plan, node_irs)
        if size_bytes > self.max_bytes:
            raise ValueError(f"plan entry exceeds max_bytes ({size_bytes} > {self.max_bytes})")
        old = self._entries.pop(key, None)
        if old is not None:
            self._total_bytes -= old.size_bytes
        self._entries[key] = _CachedPlanEntry(
            plan=plan,
            node_irs={k: copy.deepcopy(v) for k, v in node_irs.items()},
            node_sha256=dict(node_sha256),
            size_bytes=size_bytes,
        )
        self._total_bytes += size_bytes
        self._evict_if_needed()

    def _node_diff_reason(self, prev: PlanNode, nxt: PlanNode) -> str | None:
        if prev.role != nxt.role:
            return "role_changed"
        if prev.helper_semantic_id != nxt.helper_semantic_id:
            return "helper_semantic_id_changed"
        if prev.params != nxt.params:
            return "params_changed"
        if prev.result_type != nxt.result_type:
            return "result_type_changed"
        if prev.effect_class != nxt.effect_class:
            return "effect_class_changed"
        if _normalize_constants(prev.constants) != _normalize_constants(nxt.constants):
            return "constants_changed"
        if prev.rounding != nxt.rounding:
            return "rounding_changed"
        if prev.overflow != nxt.overflow:
            return "overflow_changed"
        if prev.version != nxt.version:
            return "version_changed"
        if nxt.ir_sha256 and prev.ir_sha256 and nxt.ir_sha256 != prev.ir_sha256:
            return "ir_sha256_changed"
        return None

    def compute_invalidation(
        self, prev_plan: PlanGraph | None, next_plan: PlanGraph
    ) -> InvalidationReport:
        """Compute minimal safe node invalidation set with conservative whole-graph fallbacks."""
        topo_order = next_plan.topological_order()
        all_ids = topo_order

        def _full(reason: str) -> InvalidationReport:
            return InvalidationReport(
                invalidated_node_ids=all_ids,
                reused_node_ids=(),
                reasons={nid: reason for nid in all_ids},
                full_rebuild_required=True,
            )

        if prev_plan is None:
            return _full("no_previous_plan")
        if prev_plan.namespace != next_plan.namespace:
            return _full("namespace_changed")
        if prev_plan.schema_version != next_plan.schema_version:
            return _full("schema_version_changed")
        if prev_plan.aliases or next_plan.aliases:
            return _full("aliasing_present")
        if any(n.effect_class == "unknown" for n in prev_plan.nodes) or any(
            n.effect_class == "unknown" for n in next_plan.nodes
        ):
            return _full("unknown_effect_class")
        if prev_plan.root_id != next_plan.root_id:
            return _full("root_changed")

        prev_nodes = prev_plan.node_map()
        next_nodes = next_plan.node_map()
        if set(prev_nodes.keys()) != set(next_nodes.keys()):
            return _full("node_set_changed")

        prev_edges = sorted(e.key() for e in prev_plan.edges)
        next_edges = sorted(e.key() for e in next_plan.edges)
        if prev_edges != next_edges:
            return _full("topology_edges_changed")

        reasons: dict[str, str] = {}
        invalidated_set: set[str] = set()
        queue: deque[str] = deque()

        for nid in topo_order:
            reason = self._node_diff_reason(prev_nodes[nid], next_nodes[nid])
            if reason is not None:
                invalidated_set.add(nid)
                reasons[nid] = reason
                queue.append(nid)

        outgoing: dict[str, list[str]] = {nid: [] for nid in topo_order}
        for edge in next_plan.edges:
            outgoing[edge.src].append(edge.dst)

        while queue:
            src = queue.popleft()
            for dst in sorted(outgoing[src]):
                if dst not in invalidated_set:
                    invalidated_set.add(dst)
                    reasons[dst] = f"downstream_of:{src}"
                    queue.append(dst)

        invalidated_ordered = tuple(nid for nid in topo_order if nid in invalidated_set)
        reused_ordered = tuple(nid for nid in topo_order if nid not in invalidated_set)
        return InvalidationReport(
            invalidated_node_ids=invalidated_ordered,
            reused_node_ids=reused_ordered,
            reasons=reasons,
            full_rebuild_required=False,
        )

    def _synthesize_nodes(
        self,
        nodes: dict[str, PlanNode],
        node_ids: Sequence[str],
        synth_node_fn: Callable[[PlanNode], dict[str, Any]],
    ) -> tuple[dict[str, dict[str, Any]], dict[str, str]]:
        built_irs: dict[str, dict[str, Any]] = {}
        built_shas: dict[str, str] = {}
        for nid in node_ids:
            ir_mod = copy.deepcopy(synth_node_fn(nodes[nid]))
            built_irs[nid] = ir_mod
            built_shas[nid] = compute_ir_sha256(ir_mod)
        return built_irs, built_shas

    def execute_or_reuse(
        self,
        plan: PlanGraph,
        *,
        synth_node_fn: Callable[[PlanNode], dict[str, Any]],
        exec_fn: Callable[[PlanGraph, dict[str, dict[str, Any]], Any], Any],
        args: Any,
        prev_plan_id: str | None = None,
    ) -> PlanExecutionResult:
        """Execute `plan`, reusing verified cached node IRs whenever safe."""
        topo_order = plan.topological_order()
        nodes = plan.node_map()

        if not self.enabled:
            t0 = time.perf_counter()
            built_irs, _ = self._synthesize_nodes(nodes, topo_order, synth_node_fn)
            miss_ms = (time.perf_counter() - t0) * 1000.0
            t1 = time.perf_counter()
            value = exec_fn(plan, built_irs, args)
            exec_ms = (time.perf_counter() - t1) * 1000.0
            self.stats.full_rebuilds += 1
            self.stats.invalidated_nodes += len(topo_order)
            self.stats.miss_overhead_ms += miss_ms
            return PlanExecutionResult(
                mode="cache_disabled",
                avoided_synth_nodes=0,
                invalidated_nodes=topo_order,
                synthesized_nodes=topo_order,
                value=value,
                exec_ms=exec_ms,
                miss_overhead_ms=miss_ms,
                invalidation=InvalidationReport(
                    invalidated_node_ids=topo_order,
                    reused_node_ids=(),
                    reasons={nid: "cache_disabled" for nid in topo_order},
                    full_rebuild_required=True,
                ),
            )

        lookup_key = (plan.namespace, plan.plan_id)
        prev_entry = self._entries.get(lookup_key)
        if prev_entry is None and prev_plan_id is not None:
            prev_entry = self._entries.get((plan.namespace, prev_plan_id))

        t0 = time.perf_counter()
        if prev_entry is None:
            report = self.compute_invalidation(None, plan)
            built_irs, built_shas = self._synthesize_nodes(nodes, topo_order, synth_node_fn)
            self._put_entry(lookup_key, plan, built_irs, built_shas)
            miss_ms = (time.perf_counter() - t0) * 1000.0
            self.stats.full_rebuilds += 1
            self.stats.invalidated_nodes += len(topo_order)
            self.stats.miss_overhead_ms += miss_ms
            t1 = time.perf_counter()
            value = exec_fn(plan, built_irs, args)
            exec_ms = (time.perf_counter() - t1) * 1000.0
            return PlanExecutionResult(
                mode="full_rebuild",
                avoided_synth_nodes=0,
                invalidated_nodes=topo_order,
                synthesized_nodes=topo_order,
                value=value,
                exec_ms=exec_ms,
                miss_overhead_ms=miss_ms,
                invalidation=report,
            )

        report = self.compute_invalidation(prev_entry.plan, plan)
        if report.full_rebuild_required:
            built_irs, built_shas = self._synthesize_nodes(nodes, topo_order, synth_node_fn)
            self._put_entry(lookup_key, plan, built_irs, built_shas)
            miss_ms = (time.perf_counter() - t0) * 1000.0
            self.stats.full_rebuilds += 1
            self.stats.invalidated_nodes += len(topo_order)
            self.stats.miss_overhead_ms += miss_ms
            t1 = time.perf_counter()
            value = exec_fn(plan, built_irs, args)
            exec_ms = (time.perf_counter() - t1) * 1000.0
            return PlanExecutionResult(
                mode="full_rebuild",
                avoided_synth_nodes=0,
                invalidated_nodes=report.invalidated_node_ids,
                synthesized_nodes=topo_order,
                value=value,
                exec_ms=exec_ms,
                miss_overhead_ms=miss_ms,
                invalidation=report,
            )

        # Verify integrity of reused node IRs; rebuild any node whose cached SHA drifted.
        reused_ids: list[str] = []
        synth_ids: list[str] = list(report.invalidated_node_ids)
        reasons = dict(report.reasons)
        merged_irs: dict[str, dict[str, Any]] = {}
        merged_shas: dict[str, str] = {}

        for nid in report.reused_node_ids:
            cached_ir = prev_entry.node_irs.get(nid)
            cached_sha = prev_entry.node_sha256.get(nid, "")
            if cached_ir is None or not cached_sha or compute_ir_sha256(cached_ir) != cached_sha:
                synth_ids.append(nid)
                reasons[nid] = "cached_ir_integrity_mismatch"
            else:
                merged_irs[nid] = copy.deepcopy(cached_ir)
                merged_shas[nid] = cached_sha
                reused_ids.append(nid)

        synth_ordered = tuple(nid for nid in topo_order if nid in set(synth_ids))
        reused_ordered = tuple(nid for nid in topo_order if nid in set(reused_ids))
        if synth_ordered:
            new_irs, new_shas = self._synthesize_nodes(nodes, synth_ordered, synth_node_fn)
            merged_irs.update(new_irs)
            merged_shas.update(new_shas)

        if self.eviction_policy == "lru" and lookup_key in self._entries:
            self._entries.move_to_end(lookup_key)
        self._put_entry(lookup_key, plan, merged_irs, merged_shas)
        miss_ms = (time.perf_counter() - t0) * 1000.0

        final_report = InvalidationReport(
            invalidated_node_ids=synth_ordered,
            reused_node_ids=reused_ordered,
            reasons=reasons,
            full_rebuild_required=False,
        )
        mode: PlanExecMode
        if not synth_ordered:
            mode = "full_plan_hit"
            self.stats.full_plan_hits += 1
        else:
            mode = "incremental_hit"
            self.stats.incremental_hits += 1
        self.stats.avoided_synth_nodes += len(reused_ordered)
        self.stats.invalidated_nodes += len(synth_ordered)
        self.stats.miss_overhead_ms += miss_ms

        t1 = time.perf_counter()
        value = exec_fn(plan, merged_irs, args)
        exec_ms = (time.perf_counter() - t1) * 1000.0
        return PlanExecutionResult(
            mode=mode,
            avoided_synth_nodes=len(reused_ordered),
            invalidated_nodes=synth_ordered,
            synthesized_nodes=synth_ordered,
            value=value,
            exec_ms=exec_ms,
            miss_overhead_ms=miss_ms,
            invalidation=final_report,
        )

    def _serialize_payload(self) -> bytes:
        entries = [
            {"namespace": k[0], "plan_id": k[1], **entry.to_dict()}
            for k, entry in self._entries.items()
        ]
        payload = {
            "schema_version": PLAN_CACHE_SCHEMA_VERSION,
            "eviction_policy": self.eviction_policy,
            "stats": self.stats.as_dict(),
            "entries": entries,
        }
        raw = json.dumps(payload, sort_keys=True, indent=2).encode("utf-8") + b"\n"
        if len(raw) > self.max_bytes:
            raise ValueError(f"snapshot exceeds max_bytes ({len(raw)} > {self.max_bytes})")
        return raw

    def save_snapshot(self, path: str | Path) -> Path:
        """Atomically persist plan cache snapshot (`temp` + `fsync` + `os.replace`), keeping `.prev.json`."""
        target = Path(path)
        target.parent.mkdir(parents=True, exist_ok=True)
        raw = self._serialize_payload()
        prev_path = Path(f"{target}.prev.json")

        if target.exists():
            tmp_prev_fd, tmp_prev_name = tempfile.mkstemp(
                prefix=f".{target.name}.prev.", dir=str(target.parent)
            )
            try:
                old_bytes = target.read_bytes()
                os.write(tmp_prev_fd, old_bytes)
                os.fsync(tmp_prev_fd)
            finally:
                os.close(tmp_prev_fd)
            os.replace(tmp_prev_name, prev_path)

        tmp_fd, tmp_name = tempfile.mkstemp(prefix=f".{target.name}.", dir=str(target.parent))
        try:
            os.write(tmp_fd, raw)
            os.fsync(tmp_fd)
        except Exception:
            os.close(tmp_fd)
            try:
                os.unlink(tmp_name)
            except OSError:
                pass
            raise
        os.close(tmp_fd)
        os.replace(tmp_name, target)
        return target

    def _parse_and_validate_snapshot(
        self, raw: bytes
    ) -> tuple[OrderedDict[tuple[str, str], _CachedPlanEntry], int]:
        if len(raw) > self.max_bytes:
            raise ValueError(f"snapshot exceeds max_bytes ({len(raw)} > {self.max_bytes})")
        data = json.loads(raw.decode("utf-8"))
        if not isinstance(data, dict):
            raise ValueError("snapshot root must be a JSON object")
        if data.get("schema_version") != PLAN_CACHE_SCHEMA_VERSION:
            raise ValueError(
                f"unsupported schema_version: {data.get('schema_version')!r} "
                f"(expected {PLAN_CACHE_SCHEMA_VERSION})"
            )
        raw_entries = data.get("entries")
        if not isinstance(raw_entries, list):
            raise ValueError("snapshot entries must be a list")
        if len(raw_entries) > self.max_entries:
            raise ValueError(
                f"snapshot exceeds max_entries ({len(raw_entries)} > {self.max_entries})"
            )
        parsed: OrderedDict[tuple[str, str], _CachedPlanEntry] = OrderedDict()
        total_bytes = 0
        for item in raw_entries:
            if not isinstance(item, dict):
                raise ValueError("snapshot entry must be an object")
            plan = PlanGraph.from_dict(item["plan"])
            raw_irs = item.get("node_irs")
            raw_shas = item.get("node_sha256")
            if not isinstance(raw_irs, dict) or not isinstance(raw_shas, dict):
                raise ValueError("snapshot entry must include node_irs and node_sha256 objects")
            node_irs: dict[str, dict[str, Any]] = {}
            node_shas: dict[str, str] = {}
            for node in plan.nodes:
                nid = node.node_id
                ir_mod = raw_irs.get(nid)
                sha = str(raw_shas.get(nid, ""))
                if not isinstance(ir_mod, dict):
                    raise ValueError(f"missing node IR for {nid!r} in plan {plan.plan_id!r}")
                actual_sha = compute_ir_sha256(ir_mod)
                if not sha or actual_sha != sha:
                    raise ValueError(
                        f"ir_sha256 mismatch for node {nid!r} in plan {plan.plan_id!r}: "
                        f"expected {sha!r}, got {actual_sha!r}"
                    )
                node_irs[nid] = ir_mod
                node_shas[nid] = sha
            size_bytes = _estimate_entry_bytes(plan, node_irs)
            total_bytes += size_bytes
            parsed[(plan.namespace, plan.plan_id)] = _CachedPlanEntry(
                plan=plan,
                node_irs=node_irs,
                node_sha256=node_shas,
                size_bytes=size_bytes,
            )
        if total_bytes > self.max_bytes:
            raise ValueError(
                f"snapshot entries exceed max_bytes ({total_bytes} > {self.max_bytes})"
            )
        return parsed, total_bytes

    def load_snapshot(self, path: str | Path, *, fallback_to_prev: bool = True) -> bool:
        """Load and verify snapshot; roll back to `<path>.prev.json` if primary is corrupt."""
        target = Path(path)
        prev_path = Path(f"{target}.prev.json")
        try:
            parsed, total_bytes = self._parse_and_validate_snapshot(target.read_bytes())
        except Exception as primary_exc:
            if fallback_to_prev and prev_path.exists():
                parsed, total_bytes = self._parse_and_validate_snapshot(prev_path.read_bytes())
                self._entries = parsed
                self._total_bytes = total_bytes
                self.stats.snapshot_rollbacks += 1
                self.stats.last_rollback_reason = f"{type(primary_exc).__name__}: {primary_exc}"
                return True
            raise
        self._entries = parsed
        self._total_bytes = total_bytes
        return True


# ---------------------------------------------------------------------------
# Phase 3 scripted fee pipeline: filter -> fee -> cap -> sum (and rewired)
# ---------------------------------------------------------------------------


def _fee_contract(
    role: str,
    param_types: tuple[str, ...],
    param_roles: tuple[str, ...],
    semantics: str,
    effect: str = "pure",
) -> HelperContract:
    return HelperContract(
        role=role,
        param_types=param_types,
        result_type="i32",
        param_roles=param_roles,
        numeric_semantics=semantics,
        effect_class=effect,  # type: ignore[arg-type]
        contract_version=1,
        portable=True,
        allowed_imports=(),
    )


def build_fee_pipeline_plan(
    *,
    plan_id: str = "fee_pipeline",
    namespace: str = "tenant_default",
    min_amount: int = 10_000,
    bps: int = 250,
    rounding: Literal["floor", "half_up"] = "floor",
    overflow: Literal["i64_widened", "i32_wrapping"] = "i64_widened",
    cap_position: Literal["per_row", "after_sum"] = "per_row",
    schema_version: int = 1,
    aliases: bool = False,
    filter_effect_class: PlanEffectClass = "mem_read",
    evidence_status: str = "differential_verified",
) -> PlanGraph:
    """Build a typed `PlanGraph` for the Phase 3 fee pipeline workflow.

    - `cap_position="per_row"`:  `filter -> fee -> cap -> sum` (`root_id="sum"`)
    - `cap_position="after_sum"`: `filter -> fee -> sum -> cap` (`root_id="cap"`)
    """
    if rounding not in ("floor", "half_up"):
        raise ValueError(f"unsupported rounding mode: {rounding!r}")
    if overflow not in ("i64_widened", "i32_wrapping"):
        raise ValueError(f"unsupported overflow mode: {overflow!r}")
    if cap_position not in ("per_row", "after_sum"):
        raise ValueError(f"unsupported cap_position: {cap_position!r}")

    filter_contract = _fee_contract(
        "fee.filter_eligible",
        ("i32", "i32", "i32"),
        ("rows_ptr", "row_idx", "min_amount"),
        "i32_nonneg_eligible_or_zero",
        effect="mem_read" if filter_effect_class != "unknown" else "pure",
    )
    fee_semantics = f"{overflow}_{rounding}_bps"
    fee_contract = _fee_contract(
        "fee.compute_bps",
        ("i32",),
        ("amount",),
        fee_semantics,
        effect="pure",
    )
    cap_contract = _fee_contract(
        "fee.cap_value",
        ("i32", "i32"),
        ("fee_or_sum", "cap"),
        "i32_signed_min",
        effect="pure",
    )
    sum_contract = _fee_contract(
        "fee.sum_rows",
        ("i32", "i32"),
        ("values_ptr", "count"),
        "i32_wrapping_sum",
        effect="mem_read",
    )

    filter_node = PlanNode(
        node_id="filter",
        role="fee.filter_eligible",
        helper_semantic_id=compute_helper_semantic_id(
            f"fee_filter:min={int(min_amount)}", filter_contract, ir_version=2
        ),
        params=("i32", "i32", "i32"),
        result_type="i32",
        effect_class=filter_effect_class,
        constants={"min_amount": int(min_amount)},
        rounding="exact",
        overflow="i32_signed",
    )
    fee_node = PlanNode(
        node_id="fee",
        role="fee.compute_bps",
        helper_semantic_id=compute_helper_semantic_id(
            f"fee_bps:bps={int(bps)}:rounding={rounding}:overflow={overflow}",
            fee_contract,
            ir_version=2,
        ),
        params=("i32",),
        result_type="i32",
        effect_class="pure",
        constants={"bps": int(bps), "denom": 10_000},
        rounding=rounding,
        overflow=overflow,
    )
    cap_node = PlanNode(
        node_id="cap",
        role="fee.cap_value",
        helper_semantic_id=compute_helper_semantic_id(
            "fee_cap:min_i32", cap_contract, ir_version=2
        ),
        params=("i32", "i32"),
        result_type="i32",
        effect_class="pure",
        constants={},
        rounding="exact",
        overflow="i32_signed",
    )
    sum_node = PlanNode(
        node_id="sum",
        role="fee.sum_rows",
        helper_semantic_id=compute_helper_semantic_id(
            "fee_sum:loop_i32", sum_contract, ir_version=2
        ),
        params=("i32", "i32"),
        result_type="i32",
        effect_class="mem_read",
        constants={},
        rounding="exact",
        overflow="i32_wrapping",
    )

    if cap_position == "per_row":
        edges = (
            PlanEdge(src="filter", dst="fee", port="amount", val_type="i32", effect_ordered=False),
            PlanEdge(src="fee", dst="cap", port="value", val_type="i32", effect_ordered=False),
            PlanEdge(src="cap", dst="sum", port="rows", val_type="i32_slice", effect_ordered=True),
        )
        root_id = "sum"
    else:
        edges = (
            PlanEdge(src="filter", dst="fee", port="amount", val_type="i32", effect_ordered=False),
            PlanEdge(src="fee", dst="sum", port="rows", val_type="i32_slice", effect_ordered=True),
            PlanEdge(src="sum", dst="cap", port="value", val_type="i32", effect_ordered=False),
        )
        root_id = "cap"

    return PlanGraph(
        plan_id=plan_id,
        namespace=namespace,
        nodes=(filter_node, fee_node, cap_node, sum_node),
        edges=edges,
        root_id=root_id,
        evidence_status=evidence_status,
        schema_version=schema_version,
        aliases=aliases,
    )


def synth_fee_pipeline_node_ir(node: PlanNode) -> dict[str, Any]:
    """Synthesize real Program IR v2 modules for each node in the fee pipeline."""
    if node.node_id == "filter":
        min_amt = int(node.constants.get("min_amount", 0))
        # (rows_ptr, row_idx) -> amount if amount >= min_amount else 0 (reads linear memory!)
        return {
            "program_ir_version": 2,
            "export_name": "run",
            "memory_pages": 1,
            "func": {
                "sig": {"params": ["i32", "i32"], "results": ["i32"]},
                "locals": ["i32"],
                "body": [
                    {"op": "local_get", "index": 0},
                    {"op": "local_get", "index": 1},
                    {"op": "i32_const", "value": 2},
                    {"op": "i32_shl"},
                    {"op": "i32_add"},
                    {"op": "i32_load", "offset": 0},
                    {"op": "local_set", "index": 2},
                    {"op": "local_get", "index": 2},
                    {"op": "i32_const", "value": min_amt},
                    {"op": "i32_ge_s"},
                    {
                        "op": "if_else",
                        "result": "i32",
                        "then_body": [{"op": "local_get", "index": 2}],
                        "else_body": [{"op": "i32_const", "value": 0}],
                    },
                    {"op": "return"},
                ],
            },
        }

    if node.node_id == "fee":
        bps = int(node.constants["bps"])
        denom = int(node.constants.get("denom", 10_000))
        if node.overflow == "i64_widened":
            body: list[dict[str, Any]] = [
                {"op": "local_get", "index": 0},
                {"op": "i64_extend_i32_s"},
                {"op": "i64_const", "value": bps},
                {"op": "i64_mul"},
            ]
            if node.rounding == "half_up":
                body.extend(
                    [
                        {"op": "i64_const", "value": denom // 2},
                        {"op": "i64_add"},
                    ]
                )
            body.extend(
                [
                    {"op": "i64_const", "value": denom},
                    {"op": "i64_div_s"},
                    {"op": "i32_wrap_i64"},
                    {"op": "return"},
                ]
            )
        else:
            # 32-bit wrapping multiplication before signed division
            body = [
                {"op": "local_get", "index": 0},
                {"op": "i32_const", "value": bps},
                {"op": "i32_mul"},
            ]
            if node.rounding == "half_up":
                body.extend(
                    [
                        {"op": "i32_const", "value": denom // 2},
                        {"op": "i32_add"},
                    ]
                )
            body.extend(
                [
                    {"op": "i32_const", "value": denom},
                    {"op": "i32_div_s"},
                    {"op": "return"},
                ]
            )
        return {
            "program_ir_version": 2,
            "export_name": "run",
            "func": {
                "sig": {"params": ["i32"], "results": ["i32"]},
                "locals": [],
                "body": body,
            },
        }

    if node.node_id == "cap":
        return {
            "program_ir_version": 2,
            "export_name": "run",
            "func": {
                "sig": {"params": ["i32", "i32"], "results": ["i32"]},
                "locals": [],
                "body": [
                    {"op": "local_get", "index": 0},
                    {"op": "local_get", "index": 1},
                    {"op": "i32_gt_s"},
                    {
                        "op": "if_else",
                        "result": "i32",
                        "then_body": [{"op": "local_get", "index": 1}],
                        "else_body": [{"op": "local_get", "index": 0}],
                    },
                    {"op": "return"},
                ],
            },
        }

    if node.node_id == "sum":
        return {
            "program_ir_version": 2,
            "export_name": "run",
            "memory_pages": 1,
            "func": {
                "sig": {"params": ["i32", "i32"], "results": ["i32"]},
                "locals": ["i32", "i32"],
                "body": [
                    {"op": "i32_const", "value": 0},
                    {"op": "local_set", "index": 2},
                    {"op": "i32_const", "value": 0},
                    {"op": "local_set", "index": 3},
                    {
                        "op": "loop",
                        "body": [
                            {"op": "local_get", "index": 3},
                            {"op": "local_get", "index": 1},
                            {"op": "i32_lt_s"},
                            {
                                "op": "if_else",
                                "then_body": [
                                    {"op": "local_get", "index": 2},
                                    {"op": "local_get", "index": 0},
                                    {"op": "local_get", "index": 3},
                                    {"op": "i32_const", "value": 2},
                                    {"op": "i32_shl"},
                                    {"op": "i32_add"},
                                    {"op": "i32_load", "offset": 0},
                                    {"op": "i32_add"},
                                    {"op": "local_set", "index": 2},
                                    {"op": "local_get", "index": 3},
                                    {"op": "i32_const", "value": 1},
                                    {"op": "i32_add"},
                                    {"op": "local_set", "index": 3},
                                    {"op": "i32_const", "value": 1},
                                    {"op": "br_if", "depth": 1},
                                ],
                                "else_body": [],
                            },
                        ],
                    },
                    {"op": "local_get", "index": 2},
                    {"op": "return"},
                ],
            },
        }

    raise ValueError(f"unknown fee pipeline node_id: {node.node_id!r}")


def _pack_i32_le(values: Sequence[int]) -> str:
    return b"".join(struct.pack("<i", _i32_wrap(int(v))) for v in values).hex()


def eval_fee_pipeline_oracle(
    rows: Sequence[int],
    *,
    min_amount: int,
    bps: int,
    cap: int,
    rounding: Literal["floor", "half_up"] = "floor",
    overflow: Literal["i64_widened", "i32_wrapping"] = "i64_widened",
    cap_position: Literal["per_row", "after_sum"] = "per_row",
) -> int:
    """Independent pure-Python oracle for the fee pipeline workflow."""
    denom = 10_000
    eligible = [int(r) for r in rows if int(r) >= int(min_amount)]
    fees: list[int] = []
    for amt in eligible:
        if overflow == "i64_widened":
            prod = amt * int(bps)
            if rounding == "half_up":
                prod += denom // 2
            fee = _i32_wrap(_i32_trunc_div_toward_zero(prod, denom))
        elif overflow == "i32_wrapping":
            prod = _i32_wrap(amt * int(bps))
            if rounding == "half_up":
                prod = _i32_wrap(prod + (denom // 2))
            fee = _i32_wrap(_i32_trunc_div_toward_zero(prod, denom))
        else:
            raise ValueError(f"unsupported overflow mode: {overflow!r}")
        fees.append(fee)

    if cap_position == "per_row":
        total = 0
        for fee in fees:
            capped = int(cap) if fee > int(cap) else fee
            total = _i32_wrap(total + capped)
        return total
    if cap_position == "after_sum":
        total = 0
        for fee in fees:
            total = _i32_wrap(total + fee)
        return int(cap) if total > int(cap) else total
    raise ValueError(f"unsupported cap_position: {cap_position!r}")


def exec_fee_pipeline_wasmtime(
    mc: ManifoldClient,
    plan: PlanGraph,
    node_irs: dict[str, dict[str, Any]],
    runtime_args: dict[str, Any],
    *,
    fuel: int = 200_000,
) -> int:
    """Execute the fee pipeline plan live in Wasmtime over linear memory and scalar args."""
    rows: list[int] = [int(x) for x in runtime_args["rows"]]
    cap = int(runtime_args["cap"])
    rows_hex = _pack_i32_le(rows)

    filter_ir = node_irs["filter"]
    fee_ir = node_irs["fee"]
    cap_ir = node_irs["cap"]
    sum_ir = node_irs["sum"]

    # Stage 1: Filter eligible rows from linear memory.
    filtered: list[int] = []
    for idx in range(len(rows)):
        f_res = mc.run(args=[0, idx], ir=filter_ir, memory_hex=rows_hex, fuel=fuel)
        if not f_res.get("ok"):
            raise RuntimeError(f"filter node failed at idx={idx}: {f_res}")
        amt = int(f_res["result_i32"])
        if amt != 0:
            filtered.append(amt)

    # Stage 2: Compute bps fee for each eligible row.
    fees: list[int] = []
    for amt in filtered:
        fee_res = mc.run(args=[amt], ir=fee_ir, fuel=fuel)
        if not fee_res.get("ok"):
            raise RuntimeError(f"fee node failed on amt={amt}: {fee_res}")
        fees.append(int(fee_res["result_i32"]))

    if plan.root_id == "sum":
        # Per-row cap -> sum loop over linear memory.
        capped_fees: list[int] = []
        for fee_val in fees:
            cap_res = mc.run(args=[fee_val, cap], ir=cap_ir, fuel=fuel)
            if not cap_res.get("ok"):
                raise RuntimeError(f"cap node failed on fee={fee_val}: {cap_res}")
            capped_fees.append(int(cap_res["result_i32"]))
        sum_hex = _pack_i32_le(capped_fees)
        sum_res = mc.run(args=[0, len(capped_fees)], ir=sum_ir, memory_hex=sum_hex, fuel=fuel)
        if not sum_res.get("ok"):
            raise RuntimeError(f"sum node failed: {sum_res}")
        return int(sum_res["result_i32"])

    if plan.root_id == "cap":
        # Sum uncapped fees over linear memory -> post-sum cap.
        fees_hex = _pack_i32_le(fees)
        sum_res = mc.run(args=[0, len(fees)], ir=sum_ir, memory_hex=fees_hex, fuel=fuel)
        if not sum_res.get("ok"):
            raise RuntimeError(f"sum node failed: {sum_res}")
        total = int(sum_res["result_i32"])
        cap_res = mc.run(args=[total, cap], ir=cap_ir, fuel=fuel)
        if not cap_res.get("ok"):
            raise RuntimeError(f"cap node failed on total={total}: {cap_res}")
        return int(cap_res["result_i32"])

    raise ValueError(f"unexpected fee pipeline root_id: {plan.root_id!r}")


def verify_fee_helper_trace(
    mc: ManifoldClient,
    ir_module: dict[str, Any],
    cases: Sequence[Any],
    *,
    helper_func_index: int = 0,
    fuel: int = 200_000,
    require_all_cases: bool = False,
) -> bool:
    """Delegate dynamic helper execution proof to `helper_library.verify_helper_actually_executed`."""
    return verify_helper_actually_executed(
        mc,
        ir_module,
        cases,
        helper_func_index=helper_func_index,
        fuel=fuel,
        require_all_cases=require_all_cases,
    )
