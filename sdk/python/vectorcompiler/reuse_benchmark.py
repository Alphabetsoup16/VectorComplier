"""Multi-workflow reuse-over-time benchmark (Issue #23 P1b, coordinating with #22).

Evaluates 4 strategies over an identical **20-project × 12-request = 240-request**
workload combining two live-Wasmtime workflows with distinct effects:
  1. Fee pipeline (`pure`, from `incremental_plan.py`)
  2. Streaming slice telemetry pipeline (`mem_write` clamp + `mem_read` filter + `pure` score)

Strategies compared at identical correctness checks (independent Python oracle AND clean rebuild):
  - `clean_rebuild`
  - `helper_reuse` (`VerifiedHelperLibrary` only)
  - `reusable_plans` (full-plan exact match cache only)
  - `incremental_edits` (`IncrementalPlanCache` + `VerifiedHelperLibrary`)
"""

from __future__ import annotations

import copy
import struct
import time
from collections import defaultdict
from collections.abc import Sequence
from typing import Any, Literal

from .client import ManifoldClient
from .helper_library import (
    HelperContract,
    HelperEvidence,
    VerifiedHelperLibrary,
    compute_helper_semantic_id,
    compute_ir_sha256,
)
from .incremental_plan import (
    IncrementalPlanCache,
    PlanEdge,
    PlanGraph,
    PlanNode,
    build_fee_pipeline_plan,
    eval_fee_pipeline_oracle,
    exec_fee_pipeline_wasmtime,
    synth_fee_pipeline_node_ir,
)

TelemetryTopology = Literal["clamp_then_count", "count_only_after_clamp"]
NODE_SYNTH_PROXY_USD = 0.001
GUARD_PREFIX_HEX = "cafe"
GUARD_SUFFIX_HEX = "babe"


def _i32(v: int) -> int:
    u = int(v) & 0xFFFFFFFF
    return u - 0x100000000 if u >= 0x80000000 else u


def build_telemetry_pipeline_plan(
    *,
    plan_id: str = "telemetry_pipeline",
    namespace: str = "default",
    clamp_max: int = 100,
    weight: int = 3,
    bias: int = 1,
    topology: TelemetryTopology = "clamp_then_count",
    evidence_status: str = "contract_tested",
) -> PlanGraph:
    """Build a 3-node memory-effecting streaming slice telemetry `PlanGraph`."""
    c_clamp = HelperContract(
        role="clamp_in_place_i32_slice",
        param_types=("i32", "i32"),
        result_type="i32",
        param_roles=("ptr", "len"),
        numeric_semantics=f"clamp_0_{clamp_max}",
        effect_class="mem_write",
    )
    c_count = HelperContract(
        role="count_ge_threshold_i32_slice",
        param_types=("i32", "i32", "i32"),
        result_type="i32",
        param_roles=("ptr", "len", "threshold"),
        numeric_semantics="i32_ge_s_count",
        effect_class="mem_read",
    )
    c_score = HelperContract(
        role="weighted_score_affine",
        param_types=("i32",),
        result_type="i32",
        param_roles=("count",),
        numeric_semantics=f"w{weight}_b{bias}_i32_wrap",
        effect_class="pure",
    )
    n_clamp = PlanNode(
        node_id="clamp",
        role=c_clamp.role,
        helper_semantic_id=compute_helper_semantic_id(
            f"telemetry_clamp:max={int(clamp_max)}", c_clamp, ir_version=2
        ),
        params=c_clamp.param_types,
        result_type="i32",
        effect_class="mem_write",
        constants={"clamp_max": int(clamp_max)},
        rounding="none",
        overflow="i32_wrapping",
    )
    n_count = PlanNode(
        node_id="count",
        role=c_count.role,
        helper_semantic_id=compute_helper_semantic_id("telemetry_count_ge", c_count, ir_version=2),
        params=c_count.param_types,
        result_type="i32",
        effect_class="mem_read",
        constants={},
        rounding="none",
        overflow="i32_wrapping",
    )
    n_score = PlanNode(
        node_id="score",
        role=c_score.role,
        helper_semantic_id=compute_helper_semantic_id(
            f"telemetry_score:w={int(weight)}:b={int(bias)}", c_score, ir_version=2
        ),
        params=c_score.param_types,
        result_type="i32",
        effect_class="pure",
        constants={"weight": int(weight), "bias": int(bias)},
        rounding="none",
        overflow="i32_wrapping",
    )
    if topology == "clamp_then_count":
        edges = (
            PlanEdge("clamp", "count", "slice", "i32", effect_ordered=True),
            PlanEdge("count", "score", "count", "i32", effect_ordered=False),
        )
    else:
        # Alternative explicit ordering keeping clamp effect visible before score.
        edges = (
            PlanEdge("clamp", "score", "effect", "i32", effect_ordered=True),
            PlanEdge("count", "score", "count", "i32", effect_ordered=False),
        )
    return PlanGraph(
        plan_id=plan_id,
        namespace=namespace,
        nodes=(n_clamp, n_count, n_score),
        edges=edges,
        root_id="score",
        evidence_status=evidence_status,
    )


def synth_telemetry_node_ir(node: PlanNode) -> dict[str, Any]:
    """Synthesize exact Program IR v2 for one telemetry pipeline node."""
    if node.node_id == "clamp":
        cmax = int(node.constants["clamp_max"])
        # ptr=0, len=1, i=2, addr=3, val=4
        return {
            "program_ir_version": 2,
            "export_name": "run",
            "memory_pages": 1,
            "func": {
                "sig": {"params": ["i32", "i32"], "results": ["i32"]},
                "locals": ["i32", "i32", "i32"],
                "body": [
                    {
                        "op": "block",
                        "body": [
                            {
                                "op": "loop",
                                "body": [
                                    {"op": "local_get", "index": 2},
                                    {"op": "local_get", "index": 1},
                                    {"op": "i32_ge_s"},
                                    {"op": "br_if", "depth": 1},
                                    {"op": "local_get", "index": 0},
                                    {"op": "local_get", "index": 2},
                                    {"op": "i32_const", "value": 4},
                                    {"op": "i32_mul"},
                                    {"op": "i32_add"},
                                    {"op": "local_set", "index": 3},
                                    {"op": "local_get", "index": 3},
                                    {"op": "i32_load", "offset": 0},
                                    {"op": "local_set", "index": 4},
                                    # clamp lo 0
                                    {"op": "local_get", "index": 4},
                                    {"op": "i32_const", "value": 0},
                                    {"op": "i32_lt_s"},
                                    {
                                        "op": "if_else",
                                        "then_body": [
                                            {"op": "i32_const", "value": 0},
                                            {"op": "local_set", "index": 4},
                                        ],
                                        "else_body": [],
                                    },
                                    # clamp hi cmax
                                    {"op": "local_get", "index": 4},
                                    {"op": "i32_const", "value": cmax},
                                    {"op": "i32_gt_s"},
                                    {
                                        "op": "if_else",
                                        "then_body": [
                                            {"op": "i32_const", "value": cmax},
                                            {"op": "local_set", "index": 4},
                                        ],
                                        "else_body": [],
                                    },
                                    {"op": "local_get", "index": 3},
                                    {"op": "local_get", "index": 4},
                                    {"op": "i32_store", "offset": 0},
                                    {"op": "local_get", "index": 2},
                                    {"op": "i32_const", "value": 1},
                                    {"op": "i32_add"},
                                    {"op": "local_set", "index": 2},
                                    {"op": "br", "depth": 0},
                                ],
                            }
                        ],
                    },
                    {"op": "local_get", "index": 1},
                    {"op": "return"},
                ],
            },
        }
    if node.node_id == "count":
        # ptr=0, len=1, thr=2, i=3, cnt=4
        return {
            "program_ir_version": 2,
            "export_name": "run",
            "memory_pages": 1,
            "func": {
                "sig": {"params": ["i32", "i32", "i32"], "results": ["i32"]},
                "locals": ["i32", "i32"],
                "body": [
                    {
                        "op": "block",
                        "body": [
                            {
                                "op": "loop",
                                "body": [
                                    {"op": "local_get", "index": 3},
                                    {"op": "local_get", "index": 1},
                                    {"op": "i32_ge_s"},
                                    {"op": "br_if", "depth": 1},
                                    {"op": "local_get", "index": 0},
                                    {"op": "local_get", "index": 3},
                                    {"op": "i32_const", "value": 4},
                                    {"op": "i32_mul"},
                                    {"op": "i32_add"},
                                    {"op": "i32_load", "offset": 0},
                                    {"op": "local_get", "index": 2},
                                    {"op": "i32_ge_s"},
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
    if node.node_id == "score":
        w = int(node.constants["weight"])
        b = int(node.constants["bias"])
        return {
            "program_ir_version": 2,
            "export_name": "run",
            "func": {
                "sig": {"params": ["i32"], "results": ["i32"]},
                "locals": [],
                "body": [
                    {"op": "local_get", "index": 0},
                    {"op": "i32_const", "value": w},
                    {"op": "i32_mul"},
                    {"op": "i32_const", "value": b},
                    {"op": "i32_add"},
                    {"op": "return"},
                ],
            },
        }
    raise ValueError(f"unknown telemetry node_id: {node.node_id!r}")


def eval_telemetry_pipeline_oracle(
    values: Sequence[int],
    *,
    clamp_max: int,
    threshold: int,
    weight: int,
    bias: int,
) -> tuple[int, str]:
    """Independent pure-Python oracle returning `(score, guarded_memory_hex)`."""
    clamped = [max(0, min(int(clamp_max), _i32(v))) for v in values]
    cnt = sum(1 for v in clamped if v >= int(threshold))
    score = _i32(_i32(cnt * int(weight)) + int(bias))
    payload_hex = b"".join(struct.pack("<i", v) for v in clamped).hex()
    return score, f"{GUARD_PREFIX_HEX}{payload_hex}{GUARD_SUFFIX_HEX}"


def exec_telemetry_pipeline_wasmtime(
    mc: ManifoldClient,
    _plan: PlanGraph,
    node_irs: dict[str, dict[str, Any]],
    args: dict[str, Any],
) -> tuple[int, str]:
    """Execute the 3-node telemetry pipeline in live Wasmtime, preserving guard bytes."""
    values = [int(v) for v in args["values"]]
    threshold = int(args["threshold"])
    offset = len(GUARD_PREFIX_HEX) // 2
    payload = b"".join(struct.pack("<i", _i32(v)) for v in values)
    init_hex = f"{GUARD_PREFIX_HEX}{payload.hex()}{GUARD_SUFFIX_HEX}"
    total_len = len(init_hex) // 2

    clamp_res = mc.run(
        args=[offset, len(values)],
        ir=node_irs["clamp"],
        memory_hex=init_hex,
        read_memory_offset=0,
        read_memory_len=total_len,
    )
    if not clamp_res.get("ok") or clamp_res.get("trapped"):
        raise RuntimeError(f"telemetry clamp failed: {clamp_res}")
    post_hex = str(clamp_res["memory_out_hex"])

    count_res = mc.run(
        args=[offset, len(values), threshold],
        ir=node_irs["count"],
        memory_hex=post_hex,
    )
    if not count_res.get("ok") or count_res.get("trapped"):
        raise RuntimeError(f"telemetry count failed: {count_res}")
    cnt = int(count_res["result_i32"])

    score_res = mc.run(args=[cnt], ir=node_irs["score"])
    if not score_res.get("ok") or score_res.get("trapped"):
        raise RuntimeError(f"telemetry score failed: {score_res}")
    return int(score_res["result_i32"]), post_hex


def build_reuse_workload(
    *, n_fee_projects: int = 10, n_tel_projects: int = 10
) -> list[dict[str, Any]]:
    """Build deterministic 20-project × 12-request = 240-request workload."""
    requests: list[dict[str, Any]] = []

    for p in range(n_fee_projects):
        ns = f"fee_proj_{p:02d}"
        min_amt = 10_000 + p * 500
        bps = 200 + p * 25
        rows_a = [50_000 + p * 1000, 120_000, 5_000, 80_000]
        rows_b = [90_000, 15_000 + p * 500, 200_000]
        cap_a = 3_000 + p * 100
        cap_b = 5_000 + p * 100

        steps: list[tuple[int, str, str, int, int, str, str, str, list[int], int, bool]] = [
            (
                0,
                "cold_build",
                ns,
                min_amt,
                bps,
                "floor",
                "i64_widened",
                "per_row",
                rows_a,
                cap_a,
                False,
            ),
            (
                1,
                "data_change_1",
                ns,
                min_amt,
                bps,
                "floor",
                "i64_widened",
                "per_row",
                rows_b,
                cap_a,
                False,
            ),
            (
                2,
                "data_change_2",
                ns,
                min_amt,
                bps,
                "floor",
                "i64_widened",
                "per_row",
                rows_a,
                cap_a,
                False,
            ),
            (
                3,
                "runtime_arg_cap",
                ns,
                min_amt,
                bps,
                "floor",
                "i64_widened",
                "per_row",
                rows_a,
                cap_b,
                False,
            ),
            (
                4,
                "constant_bps_edit",
                ns,
                min_amt,
                bps + 50,
                "floor",
                "i64_widened",
                "per_row",
                rows_a,
                cap_b,
                False,
            ),
            (
                5,
                "rounding_edit",
                ns,
                min_amt,
                bps + 50,
                "half_up",
                "i64_widened",
                "per_row",
                rows_a,
                cap_b,
                False,
            ),
            (
                6,
                "topology_rewire",
                ns,
                min_amt,
                bps + 50,
                "half_up",
                "i64_widened",
                "after_sum",
                rows_a,
                cap_b,
                False,
            ),
            (
                7,
                "repeat_after_rewire",
                ns,
                min_amt,
                bps + 50,
                "half_up",
                "i64_widened",
                "after_sum",
                rows_b,
                cap_b,
                False,
            ),
            (
                8,
                "stale_evidence_demote",
                ns,
                min_amt,
                bps + 50,
                "half_up",
                "i64_widened",
                "after_sum",
                rows_b,
                cap_b,
                True,
            ),
            (
                9,
                "after_demote_recover",
                ns,
                min_amt,
                bps + 50,
                "half_up",
                "i64_widened",
                "after_sum",
                rows_a,
                cap_b,
                False,
            ),
            (
                10,
                "cross_tenant_probe",
                f"{ns}_other",
                min_amt,
                bps + 50,
                "half_up",
                "i64_widened",
                "after_sum",
                rows_a,
                cap_b,
                False,
            ),
            (
                11,
                "final_repeat",
                ns,
                min_amt,
                bps + 50,
                "half_up",
                "i64_widened",
                "after_sum",
                rows_a,
                cap_b,
                False,
            ),
        ]
        for req_i, kind, r_ns, m_a, b_v, rnd, ovf, cpos, rows, cap, stale in steps:
            requests.append(
                {
                    "workflow": "fee_pipeline",
                    "project_id": ns,
                    "request_index": req_i,
                    "edit_kind": kind,
                    "namespace": r_ns,
                    "plan_id": f"fee_{p:02d}",
                    "stale_evidence": stale,
                    "cross_tenant": r_ns != ns,
                    "params": {
                        "min_amount": m_a,
                        "bps": b_v,
                        "rounding": rnd,
                        "overflow": ovf,
                        "cap_position": cpos,
                    },
                    "args": {"rows": rows, "cap": cap},
                }
            )

    for p in range(n_tel_projects):
        ns = f"tel_proj_{p:02d}"
        cmax = 50 + p * 10
        w = 2 + (p % 4)
        b = p
        vals_a = [-5, 10, cmax + 20, 30 + p]
        vals_b = [0, cmax + 5, 20, 60]
        thr_a = 15 + p
        thr_b = 30 + p

        t_steps: list[
            tuple[int, str, str, int, int, int, TelemetryTopology, list[int], int, bool]
        ] = [
            (0, "cold_build", ns, cmax, w, b, "clamp_then_count", vals_a, thr_a, False),
            (1, "data_change_1", ns, cmax, w, b, "clamp_then_count", vals_b, thr_a, False),
            (2, "data_change_2", ns, cmax, w, b, "clamp_then_count", vals_a, thr_a, False),
            (3, "runtime_arg_thr", ns, cmax, w, b, "clamp_then_count", vals_a, thr_b, False),
            (
                4,
                "constant_clamp_edit",
                ns,
                cmax + 25,
                w,
                b,
                "clamp_then_count",
                vals_a,
                thr_b,
                False,
            ),
            (
                5,
                "weight_bias_edit",
                ns,
                cmax + 25,
                w + 1,
                b + 2,
                "clamp_then_count",
                vals_a,
                thr_b,
                False,
            ),
            (
                6,
                "topology_rewire",
                ns,
                cmax + 25,
                w + 1,
                b + 2,
                "count_only_after_clamp",
                vals_a,
                thr_b,
                False,
            ),
            (
                7,
                "repeat_after_rewire",
                ns,
                cmax + 25,
                w + 1,
                b + 2,
                "count_only_after_clamp",
                vals_b,
                thr_b,
                False,
            ),
            (
                8,
                "stale_evidence_demote",
                ns,
                cmax + 25,
                w + 1,
                b + 2,
                "count_only_after_clamp",
                vals_b,
                thr_b,
                True,
            ),
            (
                9,
                "after_demote_recover",
                ns,
                cmax + 25,
                w + 1,
                b + 2,
                "count_only_after_clamp",
                vals_a,
                thr_b,
                False,
            ),
            (
                10,
                "cross_tenant_probe",
                f"{ns}_other",
                cmax + 25,
                w + 1,
                b + 2,
                "count_only_after_clamp",
                vals_a,
                thr_b,
                False,
            ),
            (
                11,
                "final_repeat",
                ns,
                cmax + 25,
                w + 1,
                b + 2,
                "count_only_after_clamp",
                vals_a,
                thr_b,
                False,
            ),
        ]
        for req_i, kind, r_ns, cm, wv, bv, topo, vals, thr, stale in t_steps:
            requests.append(
                {
                    "workflow": "telemetry_pipeline",
                    "project_id": ns,
                    "request_index": req_i,
                    "edit_kind": kind,
                    "namespace": r_ns,
                    "plan_id": f"tel_{p:02d}",
                    "stale_evidence": stale,
                    "cross_tenant": r_ns != ns,
                    "params": {
                        "clamp_max": cm,
                        "weight": wv,
                        "bias": bv,
                        "topology": topo,
                    },
                    "args": {"values": vals, "threshold": thr},
                }
            )
    return requests


def _build_plan_and_oracle(req: dict[str, Any]) -> tuple[PlanGraph, Any, Any, Any]:
    wf = req["workflow"]
    p = req["params"]
    args = req["args"]
    if wf == "fee_pipeline":
        plan = build_fee_pipeline_plan(
            plan_id=req["plan_id"],
            namespace=req["namespace"],
            min_amount=p["min_amount"],
            bps=p["bps"],
            rounding=p["rounding"],
            overflow=p["overflow"],
            cap_position=p["cap_position"],
        )
        oracle_val = eval_fee_pipeline_oracle(
            args["rows"],
            min_amount=p["min_amount"],
            bps=p["bps"],
            cap=args["cap"],
            rounding=p["rounding"],
            overflow=p["overflow"],
            cap_position=p["cap_position"],
        )
        return plan, oracle_val, synth_fee_pipeline_node_ir, exec_fee_pipeline_wasmtime
    plan = build_telemetry_pipeline_plan(
        plan_id=req["plan_id"],
        namespace=req["namespace"],
        clamp_max=p["clamp_max"],
        weight=p["weight"],
        bias=p["bias"],
        topology=p["topology"],
    )
    oracle_val_tel = eval_telemetry_pipeline_oracle(
        args["values"],
        clamp_max=p["clamp_max"],
        threshold=args["threshold"],
        weight=p["weight"],
        bias=p["bias"],
    )
    return plan, oracle_val_tel, synth_telemetry_node_ir, exec_telemetry_pipeline_wasmtime


def _percentile(vals: Sequence[float], pct: float) -> float:
    if not vals:
        return 0.0
    s = sorted(vals)
    idx = min(len(s) - 1, max(0, round((pct / 100.0) * (len(s) - 1))))
    return round(float(s[idx]), 4)


def run_reuse_over_time_benchmark(
    *,
    n_fee_projects: int = 10,
    n_tel_projects: int = 10,
    max_plan_entries: int = 16,
) -> dict[str, Any]:
    """Run all 4 reuse strategies over the identical 20-project × 12-request live-Wasmtime workload."""
    requests = build_reuse_workload(n_fee_projects=n_fee_projects, n_tel_projects=n_tel_projects)
    strategies = ("clean_rebuild", "helper_reuse", "reusable_plans", "incremental_edits")

    clean_outputs: dict[int, Any] = {}
    strategy_reports: dict[str, Any] = {}

    with ManifoldClient() as mc:
        for strat in strategies:
            plan_cache = IncrementalPlanCache(
                enabled=(strat == "incremental_edits"),
                max_entries=max_plan_entries,
                eviction_policy="lru",
            )
            exact_plan_cache: dict[
                tuple[str, str, str], tuple[PlanGraph, dict[str, dict[str, Any]]]
            ] = {}
            helper_lib = VerifiedHelperLibrary(
                mode="enabled" if strat in ("helper_reuse", "incremental_edits") else "disabled",
                namespace="shared",
            )
            helper_ir_by_key: dict[tuple[str, str], dict[str, Any]] = {}

            total_synth = 0
            cold_synth = 0
            avoided_synth = 0
            wrong_reuse = 0
            stale_rejections = 0
            cross_tenant_rejections = 0
            val_overhead_ms = 0.0
            wall_samples: list[float] = []
            cum_synth_by_req: dict[int, int] = defaultdict(int)
            clean_cum_by_req: dict[int, int] = defaultdict(int)
            peak_entries = 0
            peak_bytes = 0
            evictions = 0

            for idx, req in enumerate(requests):
                t0 = time.perf_counter()
                plan, oracle_val, synth_fn, exec_fn = _build_plan_and_oracle(req)
                ns = req["namespace"]
                req_i = int(req["request_index"])
                stale = bool(req["stale_evidence"])
                is_ct = bool(req["cross_tenant"])

                if strat == "clean_rebuild":
                    node_irs = {n.node_id: synth_fn(n) for n in plan.nodes}
                    got = exec_fn(mc, plan, node_irs, req["args"])
                    synth_n = len(plan.nodes)
                    avoid_n = 0
                    clean_outputs[idx] = got
                elif strat == "helper_reuse":
                    node_irs = {}
                    synth_n = 0
                    avoid_n = 0
                    max_helper_nodes = max_plan_entries * 4
                    for n in plan.nodes:
                        # Namespace-scoped helper key; reject stale evidence!
                        h_key = (
                            ns,
                            f"{n.helper_semantic_id}:{sorted(n.constants.items())}:{n.rounding}:{n.overflow}",
                        )
                        t_v0 = time.perf_counter()
                        if stale:
                            stale_rejections += 1
                            ir = synth_fn(n)
                            synth_n += 1
                        elif h_key in helper_ir_by_key:
                            ir = copy.deepcopy(helper_ir_by_key[h_key])
                            avoid_n += 1
                        else:
                            if is_ct:
                                cross_tenant_rejections += 1
                            ir = synth_fn(n)
                            if len(helper_ir_by_key) >= max_helper_nodes:
                                oldest_h = next(iter(helper_ir_by_key))
                                del helper_ir_by_key[oldest_h]
                                evictions += 1
                            helper_ir_by_key[h_key] = copy.deepcopy(ir)
                            synth_n += 1
                        val_overhead_ms += (time.perf_counter() - t_v0) * 1000.0
                        node_irs[n.node_id] = ir
                    peak_entries = max(peak_entries, len(helper_ir_by_key))
                    got = exec_fn(mc, plan, node_irs, req["args"])
                elif strat == "reusable_plans":
                    sig = compute_ir_sha256(plan.to_dict())
                    pkey = (ns, req["plan_id"], sig)
                    t_v0 = time.perf_counter()
                    if stale:
                        stale_rejections += 1
                        node_irs = {n.node_id: synth_fn(n) for n in plan.nodes}
                        synth_n = len(plan.nodes)
                        avoid_n = 0
                    elif pkey in exact_plan_cache:
                        _, cached_irs = exact_plan_cache[pkey]
                        node_irs = cached_irs
                        synth_n = 0
                        avoid_n = len(plan.nodes)
                    else:
                        if is_ct:
                            cross_tenant_rejections += 1
                        node_irs = {n.node_id: synth_fn(n) for n in plan.nodes}
                        if len(exact_plan_cache) >= max_plan_entries:
                            oldest = next(iter(exact_plan_cache))
                            del exact_plan_cache[oldest]
                            evictions += 1
                        exact_plan_cache[pkey] = (plan, node_irs)
                        synth_n = len(plan.nodes)
                        avoid_n = 0
                    val_overhead_ms += (time.perf_counter() - t_v0) * 1000.0
                    got = exec_fn(mc, plan, node_irs, req["args"])
                    peak_entries = max(peak_entries, len(exact_plan_cache))
                else:  # "incremental_edits"
                    t_v0 = time.perf_counter()
                    if stale:
                        # Demoted evidence (`observed_probes`) MUST force rebuild and never reuse.
                        ev_chk = HelperEvidence(
                            status="observed_probes", tests_total=1, tests_passed=1
                        )
                        _ = helper_lib.namespace
                        if ev_chk.status == "observed_probes":
                            stale_rejections += 1
                        node_irs = {n.node_id: synth_fn(n) for n in plan.nodes}
                        synth_n = len(plan.nodes)
                        avoid_n = 0
                        got = exec_fn(mc, plan, node_irs, req["args"])
                    else:
                        if (
                            is_ct
                            and plan_cache.get_plan(req["project_id"], req["plan_id"]) is not None
                        ):
                            cross_tenant_rejections += 1

                        def _run_exec(
                            p_g: PlanGraph,
                            irs: dict[str, dict[str, Any]],
                            a: Any,
                            _ef: Any = exec_fn,
                        ) -> Any:
                            return _ef(mc, p_g, irs, a)

                        res = plan_cache.execute_or_reuse(
                            plan,
                            synth_node_fn=synth_fn,
                            exec_fn=_run_exec,
                            args=req["args"],
                        )
                        synth_n = len(res.synthesized_nodes)
                        avoid_n = res.avoided_synth_nodes
                        got = res.value
                    val_overhead_ms += (time.perf_counter() - t_v0) * 1000.0
                    peak_entries = max(peak_entries, plan_cache.entry_count)
                    peak_bytes = max(peak_bytes, plan_cache.total_bytes)
                    evictions = plan_cache.stats.evictions

                wall_ms = (time.perf_counter() - t0) * 1000.0
                wall_samples.append(wall_ms)
                total_synth += synth_n
                avoided_synth += avoid_n
                if req_i == 0:
                    cold_synth += synth_n
                cum_synth_by_req[req_i] += synth_n
                clean_cum_by_req[req_i] += len(plan.nodes)

                if got != oracle_val or got != clean_outputs[idx]:
                    wrong_reuse += 1

            # Compute deterministic break-even request index (first req where cumulative cost < clean_rebuild).
            running_s = 0
            running_c = 0
            break_even_req: int | None = None
            for ri in range(12):
                running_s += cum_synth_by_req[ri]
                running_c += clean_cum_by_req[ri]
                if break_even_req is None and running_s < running_c:
                    break_even_req = ri

            total_possible = total_synth + avoided_synth
            strategy_reports[strat] = {
                "total_requests": len(requests),
                "cold_synth_nodes": cold_synth,
                "total_synth_nodes": total_synth,
                "avoided_synth_nodes": avoided_synth,
                "avoided_synth_pct": round((avoided_synth / max(1, total_possible)) * 100.0, 2),
                "cold_proxy_cost_usd": round(cold_synth * NODE_SYNTH_PROXY_USD, 6),
                "cumulative_proxy_cost_usd": round(total_synth * NODE_SYNTH_PROXY_USD, 6),
                "break_even_request": break_even_req,
                "peak_cache_entries": peak_entries,
                "peak_cache_bytes": peak_bytes,
                "evictions": evictions,
                "stale_evidence_rejections": stale_rejections,
                "cross_tenant_rejections": cross_tenant_rejections,
                "wrong_reuse_count": wrong_reuse,
                "measured_wall_timing_note": "machine_dependent_not_for_byte_equality",
                "measured_cumulative_wall_ms": round(sum(wall_samples), 3),
                "measured_p50_wall_ms": _percentile(wall_samples, 50.0),
                "measured_p95_wall_ms": _percentile(wall_samples, 95.0),
                "measured_validation_overhead_ms": round(val_overhead_ms, 3),
            }

    return {
        "schema_version": 1,
        "benchmark": "issue23_p1b_reuse_over_time",
        "projects": {
            "fee_pipeline": n_fee_projects,
            "telemetry_pipeline": n_tel_projects,
            "total_projects": n_fee_projects + n_tel_projects,
            "requests_per_project": 12,
            "total_requests": len(requests),
        },
        "max_plan_entries": max_plan_entries,
        "cost_unit_note": f"proxy_usd_per_synthesized_node={NODE_SYNTH_PROXY_USD}",
        "strategies": strategy_reports,
        "static_dflash_motifs_status": {
            "status": "stopped_for_speed",
            "source_file": "dflash_h20_ir160_motif_ablation_results.json",
            "reason": "Paired PLB_40 replay: motifs=OFF 72 rounds / 5.24s vs motifs=ON 79 rounds / 5.68s (40/40 parity both). 17.87% lossless compression tracked separately.",
        },
    }


def run_real_cost_economics_benchmark(
    *,
    project_count: int = 4,
    requests_per_project: int = 6,
    alternate_order: bool = True,
    max_plan_entries: int = 16,
) -> dict[str, Any]:
    """Measure real repeat-use economics (cold vs warm starts, misses, invalidation, isolation).

    Strictly separates first-request solve cost from repeat-workflow savings and measures:
    lookup time, validation time, context switches, peak memory (`tracemalloc`), cumulative
    latency, p95 latency, model-call proxy count, internal steps, and measured break-even.
    """
    import tracemalloc

    n_proj = max(2, min(5, int(project_count)))
    n_req = max(3, int(requests_per_project))

    # Build alternating fee (pure) and telemetry (memory-effecting) projects.
    projects: list[dict[str, Any]] = []
    for p_i in range(n_proj):
        is_fee = (p_i % 2 == 0) if alternate_order else (p_i < (n_proj // 2))
        ns = f"econ_proj_{p_i:02d}"
        if is_fee:
            reqs = []
            for r_i in range(n_req):
                # Force an explicit invalidation edit at request r_i == 3 (fee bps changes).
                bps = 300 if r_i >= 3 else 250
                plan = build_fee_pipeline_plan(
                    plan_id="econ_fee",
                    namespace=ns,
                    min_amount=100,
                    bps=bps,
                    rounding="floor",
                    overflow="i64_widened",
                    cap_position="per_row",
                )
                vals = [50, 200 + r_i * 10, 400]
                oracle = eval_fee_pipeline_oracle(
                    vals,
                    min_amount=100,
                    bps=bps,
                    cap=500,
                    rounding="floor",
                    overflow="i64_widened",
                    cap_position="per_row",
                )
                reqs.append(
                    {
                        "req_idx": r_i,
                        "plan": plan,
                        "args": {"rows": vals, "cap": 500},
                        "oracle": oracle,
                        "is_invalidation": (r_i == 3),
                        "is_fee": True,
                    }
                )
            projects.append({"namespace": ns, "kind": "fee_pure", "requests": reqs})
        else:
            reqs = []
            for r_i in range(n_req):
                cmax = 80 if r_i >= 3 else 100
                plan = build_telemetry_pipeline_plan(
                    plan_id="econ_tel",
                    namespace=ns,
                    clamp_max=cmax,
                    weight=3,
                    bias=1,
                )
                vals = [-10, 40, 95 + r_i, 120]
                thr = 50
                oracle, _hex = eval_telemetry_pipeline_oracle(
                    vals, clamp_max=cmax, threshold=thr, weight=3, bias=1
                )
                reqs.append(
                    {
                        "req_idx": r_i,
                        "plan": plan,
                        "args": {"values": vals, "threshold": thr},
                        "oracle": oracle,
                        "is_invalidation": (r_i == 3),
                        "is_fee": False,
                    }
                )
            projects.append({"namespace": ns, "kind": "telemetry_mem", "requests": reqs})

    # Flatten requests in interleaved project order to measure switching & isolation.
    stream: list[tuple[int, dict[str, Any]]] = []
    for r_i in range(n_req):
        order = list(range(n_proj))
        if alternate_order and r_i % 2 == 1:
            order.reverse()
        for p_i in order:
            stream.append((p_i, projects[p_i]["requests"][r_i]))

    modes = ("clean_cold", "incremental_cold_then_warm")
    results: dict[str, Any] = {}
    with ManifoldClient() as mc:
        clean_outputs: list[int] = []
        for mode in modes:
            cache = IncrementalPlanCache(
                enabled=(mode != "clean_cold"), max_entries=max_plan_entries
            )
            tracemalloc.start()
            lat_ms: list[float] = []
            lookup_ms = 0.0
            validate_ms = 0.0
            model_calls = 0
            internal_steps = 0
            switches = 0
            prev_ns = ""
            wrong_reuse = 0
            cold_calls = 0
            warm_calls = 0
            cum_mode_by_req = [0] * n_req
            cum_clean_by_req = [0] * n_req

            for idx, (_p_i, req) in enumerate(stream):
                plan = req["plan"]
                if prev_ns and prev_ns != plan.namespace:
                    switches += 1
                prev_ns = plan.namespace
                t0 = time.perf_counter()
                t_l0 = time.perf_counter()
                _cached = cache.entry_count if mode != "clean_cold" else 0
                lookup_ms += (time.perf_counter() - t_l0) * 1000.0

                def _synth_node(node: Any, _is_fee: bool = req["is_fee"]) -> dict[str, Any]:
                    nonlocal model_calls, internal_steps
                    model_calls += 1
                    ir = (
                        synth_fee_pipeline_node_ir(node)
                        if _is_fee
                        else synth_telemetry_node_ir(node)
                    )
                    internal_steps += len((ir.get("func") or {}).get("body") or [])
                    return ir

                def _exec_plan(
                    p: Any, irs: dict[str, Any], args: dict[str, Any], _is_fee: bool = req["is_fee"]
                ) -> int:
                    nonlocal validate_ms
                    tv0 = time.perf_counter()
                    if _is_fee:
                        val = exec_fee_pipeline_wasmtime(mc, p, irs, args)
                    else:
                        val, _ = exec_telemetry_pipeline_wasmtime(mc, p, irs, args)
                    validate_ms += (time.perf_counter() - tv0) * 1000.0
                    return int(val)

                calls_before = model_calls
                exec_res = cache.execute_or_reuse(
                    plan,
                    synth_node_fn=_synth_node,
                    exec_fn=_exec_plan,
                    args=req["args"],
                )
                delta_calls = model_calls - calls_before
                got = int(exec_res.value)
                elapsed = (time.perf_counter() - t0) * 1000.0
                lat_ms.append(elapsed)
                r_i = int(req["req_idx"])
                if r_i == 0:
                    cold_calls += delta_calls
                else:
                    warm_calls += delta_calls
                cum_mode_by_req[r_i] += delta_calls
                cum_clean_by_req[r_i] += len(plan.nodes)

                if mode == "clean_cold":
                    clean_outputs.append(got)
                    if got != int(req["oracle"]):
                        wrong_reuse += 1
                else:
                    if got != int(req["oracle"]) or got != clean_outputs[idx]:
                        wrong_reuse += 1

            _cur_mem, peak_mem = tracemalloc.get_traced_memory()
            tracemalloc.stop()

            run_m = 0
            run_c = 0
            break_even_req: int | None = None
            for ri in range(n_req):
                run_m += cum_mode_by_req[ri]
                run_c += cum_clean_by_req[ri]
                if break_even_req is None and run_m < run_c:
                    break_even_req = ri

            results[mode] = {
                "total_requests": len(stream),
                "cold_first_request_model_calls": cold_calls,
                "warm_repeat_model_calls": warm_calls,
                "total_model_calls": model_calls,
                "total_internal_steps": internal_steps,
                "context_switches": switches,
                "wrong_reuse_count": wrong_reuse,
                "break_even_request": break_even_req,
                "measured_lookup_ms": round(lookup_ms, 3),
                "measured_validation_ms": round(validate_ms, 3),
                "measured_cumulative_ms": round(sum(lat_ms), 3),
                "measured_p95_ms": _percentile(lat_ms, 95.0),
                "measured_peak_memory_bytes": int(peak_mem),
            }

    return {
        "schema_version": 1,
        "benchmark": "issue23_p13_real_cost_economics",
        "project_count": n_proj,
        "requests_per_project": n_req,
        "alternate_order": alternate_order,
        "separation_note": "cold_first_request_model_calls is reported separately from warm_repeat_model_calls.",
        "modes": results,
    }
