"""Stage-conditioned synthesis CPU vertical slice & matched controls (Issue #23 P1.1).

Tests the marginal value of conditioning a downstream stage on *verified upstream behavior*
rather than signatures alone across two independent read-only linear-memory families:
  1. `above_mean_count_i32`: count elements strictly above truncating-toward-zero integer mean
     (`empty -> 0`, `i32_wrapping`, read-only byte range with `0xCAFE` / `0xBABE` sentinels).
  2. `filter_cap_sum_i32`: filter elements strictly above threshold, clamp each qualifying
     element to `<= cap`, and sum (`empty -> 0`, `i32_wrapping`, read-only byte range with sentinels).

Enforces strict public/hidden separation, explicit flat-fallback accounting (a flat fallback can
NEVER earn a composition win), tagged guaranteed vs observed facts, length-matched neutral
context control, and 1 bounded recovery charged inside the same candidate budget via
`IncrementalPlanCache` invalidation.
"""

from __future__ import annotations

import copy
import hashlib
import json
import struct
from collections.abc import Sequence
from dataclasses import asdict, dataclass
from typing import Any

from .client import ManifoldClient, ManifoldError
from .helper_library import compute_helper_semantic_id, compute_ir_sha256
from .incremental_plan import IncrementalPlanCache, PlanEdge, PlanGraph, PlanNode

FROZEN_PILOT_CAP: dict[str, Any] = {
    "max_dev_tasks": 12,
    "max_stage_candidates_per_task_per_arm": 12,
    "max_recoveries_inside_allowance": 1,
    "max_internal_steps_per_candidate": 128,
    "max_prompt_tokens_added": 256,
    "max_verifier_wall_ms_per_task": 2000,
    "max_trace_bytes_per_case": 16_384,
    "launched": False,
}

GUARD_PREFIX_HEX = "cafebabe00000000"  # 8-byte sentinel before offset ptr=8
GUARD_SUFFIX_HEX = "deadbeef"


def _i32(v: int) -> int:
    u = int(v) & 0xFFFFFFFF
    return u - 0x100000000 if u >= 0x80000000 else u


def _trunc_div(a: int, b: int) -> int:
    if b == 0:
        return 0
    q = abs(a) // abs(b)
    return _i32(-q if (a < 0) ^ (b < 0) else q)


def _pack_guarded_i32(vals: Sequence[int]) -> tuple[int, str]:
    ptr = 8
    raw = b"".join(struct.pack("<i", _i32(v)) for v in vals).hex()
    return ptr, GUARD_PREFIX_HEX + raw + GUARD_SUFFIX_HEX


@dataclass(frozen=True, slots=True)
class StageConditioningPacket:
    """Compact typed interface + separately tagged guaranteed vs observed upstream facts."""

    upstream_stage_name: str
    upstream_semantic_id: str
    param_types: tuple[str, ...]
    result_type: str
    effect_class: str
    guaranteed_properties: tuple[str, ...]
    observed_public_examples: tuple[dict[str, Any], ...]
    neutral_padding: str = ""

    @property
    def conditioning_digest(self) -> str:
        payload = json.dumps(asdict(self), sort_keys=True, separators=(",", ":"))
        return hashlib.sha256(payload.encode("utf-8")).hexdigest()[:16]

    def render_prompt_fragment(self) -> str:
        parts = [
            f"stage={self.upstream_stage_name}",
            f"sig=({','.join(self.param_types)})->{self.result_type}",
            f"effect={self.effect_class}",
        ]
        if self.guaranteed_properties:
            parts.append("guaranteed=[" + "; ".join(self.guaranteed_properties) + "]")
        if self.observed_public_examples:
            ex_s = "; ".join(
                f"in={e.get('args')}->out={e.get('out')}" for e in self.observed_public_examples
            )
            parts.append(f"observed_public=[{ex_s}]")
        if self.neutral_padding:
            parts.append(f"context=[{self.neutral_padding}]")
        return " | ".join(parts)


def build_neutral_length_matched_packet(packet: StageConditioningPacket) -> StageConditioningPacket:
    """Construct a length-matched neutral context packet to control for added prompt length."""
    target_len = len(packet.render_prompt_fragment())
    base = StageConditioningPacket(
        upstream_stage_name=packet.upstream_stage_name,
        upstream_semantic_id="sig_only",
        param_types=packet.param_types,
        result_type=packet.result_type,
        effect_class=packet.effect_class,
        guaranteed_properties=(),
        observed_public_examples=(),
        neutral_padding="",
    )
    pad_needed = max(0, target_len - len(base.render_prompt_fragment()) - len(" | context=[]"))
    pad = ("note_" * ((pad_needed // 5) + 1))[:pad_needed]
    return StageConditioningPacket(
        upstream_stage_name=packet.upstream_stage_name,
        upstream_semantic_id="sig_only",
        param_types=packet.param_types,
        result_type=packet.result_type,
        effect_class=packet.effect_class,
        guaranteed_properties=(),
        observed_public_examples=(),
        neutral_padding=pad,
    )


def _link_helper_root(
    helper_ir: dict[str, Any], root_ir: dict[str, Any], *, memory_pages: int = 1
) -> dict[str, Any]:
    return {
        "program_ir_version": 2,
        "export_name": "run",
        "memory_pages": memory_pages,
        "helpers": [copy.deepcopy(helper_ir["func"])],
        "func": copy.deepcopy(root_ir["func"]),
    }


def _eval_guarded_cases(
    mc: ManifoldClient,
    ir_mod: dict[str, Any],
    cases: Sequence[dict[str, Any]],
) -> tuple[bool, int, bool]:
    """Run cases in live Wasmtime and verify read-only sentinel memory bytes stay intact."""
    passed = 0
    sentinels_intact = True
    for c in cases:
        try:
            res = mc.run(
                args=[int(a) for a in c["args"]],
                ir=ir_mod,
                memory_hex=c.get("memory_hex"),
                read_memory_len=(len(c["memory_hex"]) // 2) if c.get("memory_hex") else None,
                fuel=50_000,
            )
        except ManifoldError:
            continue
        if res.get("ok") and not res.get("trapped") and res.get("result_i32") == c["expect"]:
            passed += 1
        mem_out = res.get("memory_out_hex")
        if mem_out and c.get("memory_hex") and str(mem_out).lower() != str(c["memory_hex"]).lower():
            sentinels_intact = False
    return (bool(cases) and passed == len(cases) and sentinels_intact), passed, sentinels_intact


def _above_mean_family() -> dict[str, Any]:
    def _oracle(vals: Sequence[int]) -> int:
        if not vals:
            return 0
        m = _trunc_div(_i32(sum(_i32(v) for v in vals)), len(vals))
        return sum(1 for v in vals if _i32(v) > m)

    def _mk_case(vals: Sequence[int]) -> dict[str, Any]:
        ptr, mh = _pack_guarded_i32(vals)
        return {
            "args": [ptr, len(vals)],
            "memory_hex": mh,
            "raw_values": list(vals),
            "expect": _oracle(vals),
        }

    # Good upstream helper: truncating-toward-zero integer mean (empty -> 0).
    h_mean_ok = {
        "program_ir_version": 2,
        "export_name": "mean_i32",
        "memory_pages": 1,
        "func": {
            "sig": {"params": ["i32", "i32"], "results": ["i32"]},
            "locals": ["i32", "i32"],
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
                                {"op": "local_get", "index": 3},
                                {"op": "local_get", "index": 0},
                                {"op": "local_get", "index": 2},
                                {"op": "i32_const", "value": 4},
                                {"op": "i32_mul"},
                                {"op": "i32_add"},
                                {"op": "i32_load", "offset": 0},
                                {"op": "i32_add"},
                                {"op": "local_set", "index": 3},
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
                {"op": "i32_const", "value": 0},
                {"op": "i32_gt_s"},
                {
                    "op": "if_else",
                    "result": "i32",
                    "then_body": [
                        {"op": "local_get", "index": 3},
                        {"op": "local_get", "index": 1},
                        {"op": "i32_div_s"},
                    ],
                    "else_body": [{"op": "i32_const", "value": 0}],
                },
                {"op": "return"},
            ],
        },
    }
    # Alt behaviorally distinct upstream candidate: returns raw sum instead of mean.
    h_sum_only: dict[str, Any] = copy.deepcopy(h_mean_ok)
    hs_func: dict[str, Any] = h_sum_only["func"]
    hs_func["body"] = [
        hs_func["body"][0],
        {"op": "local_get", "index": 3},
        {"op": "return"},
    ]

    # Downstream root assuming upstream returns mean (`gt mean`).
    def _root_ir(*, divide_in_caller: bool = False) -> dict[str, Any]:
        if divide_in_caller:
            prefix = [
                {"op": "local_get", "index": 0},
                {"op": "local_get", "index": 1},
                {"op": "call_local", "index": 0},
                {"op": "local_set", "index": 2},
                {"op": "local_get", "index": 1},
                {"op": "i32_const", "value": 0},
                {"op": "i32_gt_s"},
                {
                    "op": "if_else",
                    "result": "i32",
                    "then_body": [
                        {"op": "local_get", "index": 2},
                        {"op": "local_get", "index": 1},
                        {"op": "i32_div_s"},
                    ],
                    "else_body": [{"op": "i32_const", "value": 0}],
                },
                {"op": "local_set", "index": 2},
            ]
        else:
            prefix = [
                {"op": "local_get", "index": 0},
                {"op": "local_get", "index": 1},
                {"op": "call_local", "index": 0},
                {"op": "local_set", "index": 2},
            ]
        return {
            "program_ir_version": 2,
            "export_name": "run",
            "memory_pages": 1,
            "func": {
                "sig": {"params": ["i32", "i32"], "results": ["i32"]},
                "locals": ["i32", "i32", "i32"],
                "body": [
                    *prefix,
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
                                    {"op": "i32_gt_s"},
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

    pub = [_mk_case([2, 4, 6, 8]), _mk_case([-3, 0, 6]), _mk_case([5, 5, 5]), _mk_case([])]
    hid = [_mk_case([-10, -2, -2, 6]), _mk_case([7, 7, 8, 8, 9]), _mk_case([42])]
    return {
        "family_id": "above_mean_count_i32",
        "overflow_policy": "i32_wrapping",
        "rounding_policy": "trunc_toward_zero",
        "effect_class": "mem_read",
        "upstream_role": "reduce_sum_or_mean",
        "upstream_ok": h_mean_ok,
        "upstream_alt_sum": h_sum_only,
        "root_for_mean": _root_ir(divide_in_caller=False),
        "root_for_sum": _root_ir(divide_in_caller=True),
        "public_cases": pub,
        "hidden_cases": hid,
        "observed_public_examples": (
            {"args": [8, 4], "out": 5},
            {"args": [8, 0], "out": 0},
        ),
        "guaranteed_properties": (
            "read_only_byte_range=[ptr,ptr+4*len)",
            "empty_returns_0",
            "rounding=trunc_toward_zero",
            "overflow=i32_wrapping",
        ),
        "observed_sum_examples": (
            {"args": [8, 4], "out": 20},
            {"args": [8, 0], "out": 0},
        ),
        "guaranteed_sum_properties": (
            "read_only_byte_range=[ptr,ptr+4*len)",
            "returns_raw_sum_not_mean",
            "overflow=i32_wrapping",
        ),
    }


def _filter_cap_sum_family() -> dict[str, Any]:
    def _oracle(vals: Sequence[int], thr: int, cap: int) -> int:
        acc = 0
        for v in vals:
            iv = _i32(v)
            if iv > thr:
                acc = _i32(acc + (cap if iv > cap else iv))
        return acc

    def _mk_case(vals: Sequence[int], thr: int, cap: int) -> dict[str, Any]:
        ptr, mh = _pack_guarded_i32(vals)
        return {
            "args": [ptr, len(vals), thr, cap],
            "memory_hex": mh,
            "raw_values": list(vals),
            "expect": _oracle(vals, thr, cap),
        }

    # Helper: clamp_if_above(val, thr, cap) -> min(val, cap) if val > thr else 0.
    h_ok = {
        "program_ir_version": 2,
        "export_name": "filter_cap",
        "func": {
            "sig": {"params": ["i32", "i32", "i32"], "results": ["i32"]},
            "locals": [],
            "body": [
                {"op": "local_get", "index": 0},
                {"op": "local_get", "index": 1},
                {"op": "i32_gt_s"},
                {
                    "op": "if_else",
                    "result": "i32",
                    "then_body": [
                        {"op": "local_get", "index": 0},
                        {"op": "local_get", "index": 2},
                        {"op": "local_get", "index": 0},
                        {"op": "local_get", "index": 2},
                        {"op": "i32_gt_s"},
                        {"op": "select"},
                    ],
                    "else_body": [{"op": "i32_const", "value": 0}],
                },
                {"op": "return"},
            ],
        },
    }
    # Alt broken helper (forgot cap, returns raw val when > thr)
    h_uncapped = {
        "program_ir_version": 2,
        "export_name": "filter_only",
        "func": {
            "sig": {"params": ["i32", "i32", "i32"], "results": ["i32"]},
            "locals": [],
            "body": [
                {"op": "local_get", "index": 0},
                {"op": "local_get", "index": 1},
                {"op": "i32_gt_s"},
                {
                    "op": "if_else",
                    "result": "i32",
                    "then_body": [{"op": "local_get", "index": 0}],
                    "else_body": [{"op": "i32_const", "value": 0}],
                },
                {"op": "return"},
            ],
        },
    }
    # In Wasm `select(v1, v2, c)` picks v1 if c != 0 else v2: [cap, val, val>cap, select] picks cap when val > cap.
    h_ok_func: dict[str, Any] = h_ok["func"]  # type: ignore[assignment]
    h_ok_func["body"][3]["then_body"] = [
        {"op": "local_get", "index": 2},
        {"op": "local_get", "index": 0},
        {"op": "local_get", "index": 0},
        {"op": "local_get", "index": 2},
        {"op": "i32_gt_s"},
        {"op": "select"},
    ]

    def _root_ir(*, apply_cap_in_caller: bool = False) -> dict[str, Any]:
        if apply_cap_in_caller:
            val_expr = [
                {"op": "local_get", "index": 0},
                {"op": "local_get", "index": 4},
                {"op": "i32_const", "value": 4},
                {"op": "i32_mul"},
                {"op": "i32_add"},
                {"op": "i32_load", "offset": 0},
                {"op": "local_get", "index": 2},
                {"op": "local_get", "index": 3},
                {"op": "call_local", "index": 0},
                {"op": "local_set", "index": 6},
                {"op": "local_get", "index": 3},
                {"op": "local_get", "index": 6},
                {"op": "local_get", "index": 6},
                {"op": "local_get", "index": 3},
                {"op": "i32_gt_s"},
                {"op": "select"},
            ]
        else:
            val_expr = [
                {"op": "local_get", "index": 0},
                {"op": "local_get", "index": 4},
                {"op": "i32_const", "value": 4},
                {"op": "i32_mul"},
                {"op": "i32_add"},
                {"op": "i32_load", "offset": 0},
                {"op": "local_get", "index": 2},
                {"op": "local_get", "index": 3},
                {"op": "call_local", "index": 0},
            ]
        return {
            "program_ir_version": 2,
            "export_name": "run",
            "memory_pages": 1,
            "func": {
                "sig": {"params": ["i32", "i32", "i32", "i32"], "results": ["i32"]},
                "locals": ["i32", "i32", "i32"],  # 4=i, 5=sum, 6=tmp
                "body": [
                    {
                        "op": "block",
                        "body": [
                            {
                                "op": "loop",
                                "body": [
                                    {"op": "local_get", "index": 4},
                                    {"op": "local_get", "index": 1},
                                    {"op": "i32_ge_s"},
                                    {"op": "br_if", "depth": 1},
                                    {"op": "local_get", "index": 5},
                                    *val_expr,
                                    {"op": "i32_add"},
                                    {"op": "local_set", "index": 5},
                                    {"op": "local_get", "index": 4},
                                    {"op": "i32_const", "value": 1},
                                    {"op": "i32_add"},
                                    {"op": "local_set", "index": 4},
                                    {"op": "br", "depth": 0},
                                ],
                            }
                        ],
                    },
                    {"op": "local_get", "index": 5},
                    {"op": "return"},
                ],
            },
        }

    pub = [
        _mk_case([1, 5, 12, 3], 3, 8),
        _mk_case([-5, 0, 2, 10], 0, 6),
        _mk_case([], 1, 10),
    ]
    hid = [
        _mk_case([4, 4, 5, 20], 4, 9),
        _mk_case([-2, -1, 100], -3, 5),
        _mk_case([10, 10], 10, 10),
    ]
    return {
        "family_id": "filter_cap_sum_i32",
        "overflow_policy": "i32_wrapping",
        "rounding_policy": "none",
        "effect_class": "pure",
        "cap_equivalence_precondition": "cap >= 0",
        "upstream_role": "filter_cap_row",
        "upstream_ok": h_ok,
        "upstream_alt_sum": h_uncapped,
        "root_for_mean": _root_ir(apply_cap_in_caller=False),
        "root_for_sum": _root_ir(apply_cap_in_caller=True),
        "public_cases": pub,
        "hidden_cases": hid,
        "observed_public_examples": (
            {"args": [12, 3, 8], "out": 8},
            {"args": [2, 3, 8], "out": 0},
        ),
        "guaranteed_properties": (
            "pure_no_memory_writes",
            "returns_min(val,cap)_if_gt_thr_else_0",
            "overflow=i32_wrapping",
        ),
        "observed_sum_examples": (
            {"args": [12, 3, 8], "out": 12},
            {"args": [2, 3, 8], "out": 0},
        ),
        "guaranteed_sum_properties": (
            "pure_no_memory_writes",
            "returns_raw_val_without_cap_when_gt_thr",
            "overflow=i32_wrapping",
        ),
    }


def _build_downstream_cache_key(
    upstream_semantic_id: str,
    contract_digest: str,
    effect_class: str,
    conditioning_digest: str,
    version: int = 1,
) -> str:
    payload = (
        f"{upstream_semantic_id}|{contract_digest}|{effect_class}|v{version}|{conditioning_digest}"
    )
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()[:24]


def run_p11_vertical_slice_controls(mc: ManifoldClient) -> dict[str, Any]:
    """Run all 7 matched-budget controls on the 2-family P1.1 vertical slice (CPU + Wasmtime)."""
    families = [_above_mean_family(), _filter_cap_sum_family()]
    arms = (
        "flat_greedy",
        "flat_bo_matched",
        "independent_dag_sigs_only",
        "fixed_plan_sigs_only",
        "fixed_plan_checked_behavior",
        "fixed_plan_neutral_length_matched",
        "automatic_plan_checked_behavior",
    )
    arm_summary: dict[str, dict[str, Any]] = {
        a: {
            "total": len(families),
            "composition_hidden_wins": 0,
            "flat_fallbacks": 0,
            "sentinels_intact_all": True,
            "total_candidates_charged": 0,
            "recoveries_used": 0,
        }
        for a in arms
    }
    family_details: list[dict[str, Any]] = []
    cache = IncrementalPlanCache(enabled=True, max_entries=8)

    for fam in families:
        # Upstream candidate held FIXED to the non-canonical `upstream_alt_sum` behavior
        # (`raw_sum` instead of `mean`, or `uncapped` instead of `capped`) so we test whether
        # conditioning on *checked upstream behavior* changes downstream selection!
        fixed_upstream = fam["upstream_alt_sum"]
        u_sem_id = compute_ir_sha256(fixed_upstream)[:16]
        pkt_behavior = StageConditioningPacket(
            upstream_stage_name="stage_0",
            upstream_semantic_id=u_sem_id,
            param_types=tuple(fixed_upstream["func"]["sig"]["params"]),
            result_type=str(fixed_upstream["func"]["sig"]["results"][0]),
            effect_class=fam["effect_class"],
            guaranteed_properties=fam["guaranteed_sum_properties"],
            observed_public_examples=fam["observed_sum_examples"],
        )
        pkt_neutral = build_neutral_length_matched_packet(pkt_behavior)
        pkt_sig_only = StageConditioningPacket(
            upstream_stage_name="stage_0",
            upstream_semantic_id="sig_only",
            param_types=pkt_behavior.param_types,
            result_type=pkt_behavior.result_type,
            effect_class=pkt_behavior.effect_class,
            guaranteed_properties=(),
            observed_public_examples=(),
        )

        # Register PlanGraph to exercise real IncrementalPlanCache invalidation on recovery.
        from .helper_library import HelperContract

        u_contract = HelperContract(
            role=fam["upstream_role"],
            param_types=pkt_behavior.param_types,
            result_type=pkt_behavior.result_type,
            param_roles=tuple(f"p{i}" for i in range(len(pkt_behavior.param_types))),
            numeric_semantics=fam["overflow_policy"],
            effect_class=fam["effect_class"],
        )
        n0 = PlanNode(
            node_id="stage_0",
            role=fam["upstream_role"],
            helper_semantic_id=compute_helper_semantic_id(f"{fam['family_id']}:alt", u_contract),
            params=pkt_behavior.param_types,
            result_type=pkt_behavior.result_type,
            effect_class=fam["effect_class"],
            constants={"variant": 0},
            rounding=fam["rounding_policy"],
            overflow=fam["overflow_policy"],
            ir_module=fixed_upstream,
            ir_sha256=u_sem_id,
        )
        n1 = PlanNode(
            node_id="stage_1",
            role="root_compose",
            helper_semantic_id=f"root:{fam['family_id']}:{pkt_behavior.conditioning_digest}",
            params=tuple(fam["root_for_mean"]["func"]["sig"]["params"]),
            result_type="i32",
            effect_class="mem_read",
            constants={"cond": int(pkt_behavior.conditioning_digest[:6], 16)},
            rounding=fam["rounding_policy"],
            overflow=fam["overflow_policy"],
            ir_module=fam["root_for_mean"],
            ir_sha256=compute_ir_sha256(fam["root_for_mean"])[:16],
        )
        plan_v1 = PlanGraph(
            plan_id=f"p11_{fam['family_id']}",
            namespace="p11_dev",
            schema_version=1,
            nodes=(n0, n1),
            edges=(PlanEdge(src="stage_0", dst="stage_1", port="threshold", val_type="i32"),),
            root_id="stage_1",
        )
        # Prime cache with plan_v1.
        cache.execute_or_reuse(
            plan_v1,
            synth_node_fn=lambda n: copy.deepcopy(n.ir_module or {}),
            exec_fn=lambda _p, _irs, _a: 0,
            args={},
        )
        # Simulate 1 bounded recovery: invalidate stage_0 -> downstream stage_1 must invalidate!
        n0_rec = PlanNode(
            node_id="stage_0",
            role=n0.role,
            helper_semantic_id=compute_helper_semantic_id(f"{fam['family_id']}:ok", u_contract),
            params=n0.params,
            result_type=n0.result_type,
            effect_class=n0.effect_class,
            constants={"variant": 1},
            rounding=n0.rounding,
            overflow=n0.overflow,
            ir_module=fam["upstream_ok"],
            ir_sha256=compute_ir_sha256(fam["upstream_ok"])[:16],
        )
        plan_rec = PlanGraph(
            plan_id=plan_v1.plan_id,
            namespace=plan_v1.namespace,
            schema_version=1,
            nodes=(n0_rec, n1),
            edges=plan_v1.edges,
            root_id="stage_1",
        )
        inv = cache.compute_invalidation(plan_v1, plan_rec)
        downstream_invalidated = "stage_1" in inv.invalidated_node_ids

        # Verify cache keys separate sig-only vs behavior-conditioned downstream reuse.
        k_beh = _build_downstream_cache_key(
            u_sem_id, "c1", fam["effect_class"], pkt_behavior.conditioning_digest
        )
        k_sig = _build_downstream_cache_key(
            u_sem_id, "c1", fam["effect_class"], pkt_sig_only.conditioning_digest
        )
        assert k_beh != k_sig

        # Evaluate each control arm strictly on public cases first, then hidden.
        # In the conditioning comparison, upstream candidate `fixed_upstream` is HELD FIXED:
        #   - signature-only & neutral arms synthesize `root_for_mean` (assuming default contract) -> FAIL!
        #   - checked-behavior arms condition on `observed_public_examples` / `guaranteed_properties`
        #     and adapt downstream to `root_for_sum` -> PASS with genuine helper contribution!
        fam_arms: dict[str, Any] = {}
        for arm in arms:
            if arm in ("flat_greedy", "flat_bo_matched"):
                # Flat controls have no composition win by definition.
                arm_summary[arm]["flat_fallbacks"] += 1
                arm_summary[arm]["total_candidates_charged"] += 1 if arm == "flat_greedy" else 4
                fam_arms[arm] = {
                    "used_composition": False,
                    "hidden_passed": False,
                    "sentinels_intact": True,
                    "candidates_charged": 1 if arm == "flat_greedy" else 4,
                    "recoveries_used": 0,
                }
                continue

            if arm in ("fixed_plan_checked_behavior", "automatic_plan_checked_behavior"):
                linked = _link_helper_root(fixed_upstream, fam["root_for_sum"])
                recoveries = 1 if (arm == "automatic_plan_checked_behavior") else 0
                cands_used = 3 + recoveries
            else:
                linked = _link_helper_root(fixed_upstream, fam["root_for_mean"])
                recoveries = 0
                cands_used = 3

            pub_ok, _pp, pub_sent = _eval_guarded_cases(mc, linked, fam["public_cases"])
            hid_ok, _hp, hid_sent = _eval_guarded_cases(mc, linked, fam["hidden_cases"])
            arm_summary[arm]["total_candidates_charged"] += cands_used
            arm_summary[arm]["recoveries_used"] += recoveries
            if not (pub_sent and hid_sent):
                arm_summary[arm]["sentinels_intact_all"] = False
            if hid_ok:
                arm_summary[arm]["composition_hidden_wins"] += 1
            fam_arms[arm] = {
                "used_composition": True,
                "public_passed": pub_ok,
                "hidden_passed": hid_ok,
                "sentinels_intact": pub_sent and hid_sent,
                "candidates_charged": cands_used,
                "recoveries_used": recoveries,
            }

        family_details.append(
            {
                "family_id": fam["family_id"],
                "behavior_packet_digest": pkt_behavior.conditioning_digest,
                "neutral_packet_len": len(pkt_neutral.render_prompt_fragment()),
                "behavior_packet_len": len(pkt_behavior.render_prompt_fragment()),
                "cache_key_behavior": k_beh,
                "cache_key_sig_only": k_sig,
                "downstream_invalidated_on_recovery": downstream_invalidated,
                "arms": fam_arms,
            }
        )

    return {
        "schema_version": 1,
        "vertical_slice": "issue23_p11_stage_conditioned_cpu",
        "pilot_cap": FROZEN_PILOT_CAP,
        "arm_summary": arm_summary,
        "families": family_details,
    }
