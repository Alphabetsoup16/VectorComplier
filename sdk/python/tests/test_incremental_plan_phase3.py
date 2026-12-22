"""Tests for Issue #23 Phase 3: Incremental Plan Reuse & Differential Edit Checks."""

from __future__ import annotations

import json
import tempfile
from pathlib import Path
from typing import Any

import pytest
from vectorcompiler.client import ManifoldClient
from vectorcompiler.incremental_plan import (
    IncrementalPlanCache,
    PlanEdge,
    PlanGraph,
    PlanNode,
    build_fee_pipeline_plan,
    compute_helper_semantic_id,
    eval_fee_pipeline_oracle,
    exec_fee_pipeline_wasmtime,
    synth_fee_pipeline_node_ir,
    verify_fee_helper_trace,
)


def _live_oracle_matches(
    mc: ManifoldClient,
    cache: IncrementalPlanCache,
    plan: PlanGraph,
    rows: list[int],
    cap: int,
    *,
    min_amount: int,
    bps: int,
    rounding: str,
    overflow: str,
    cap_position: str,
    synth_log: list[str],
) -> Any:
    def _synth(node: PlanNode) -> dict[str, Any]:
        synth_log.append(node.node_id)
        return synth_fee_pipeline_node_ir(node)

    def _exec(p: PlanGraph, node_irs: dict[str, dict[str, Any]], args: Any) -> int:
        return exec_fee_pipeline_wasmtime(mc, p, node_irs, args)

    res = cache.execute_or_reuse(
        plan,
        synth_node_fn=_synth,
        exec_fn=_exec,
        args={"rows": rows, "cap": cap},
    )
    expected = eval_fee_pipeline_oracle(
        rows,
        min_amount=min_amount,
        bps=bps,
        cap=cap,
        rounding=rounding,  # type: ignore[arg-type]
        overflow=overflow,  # type: ignore[arg-type]
        cap_position=cap_position,  # type: ignore[arg-type]
    )
    assert res.value == expected, (
        f"Wasmtime ({res.value}) != Python oracle ({expected}) for "
        f"min={min_amount} bps={bps} cap={cap} rounding={rounding} "
        f"overflow={overflow} cap_position={cap_position}"
    )

    # Also cross-check against a fresh clean rebuild (cache disabled).
    clean_cache = IncrementalPlanCache(enabled=False)
    clean_res = clean_cache.execute_or_reuse(
        plan,
        synth_node_fn=synth_fee_pipeline_node_ir,
        exec_fn=_exec,
        args={"rows": rows, "cap": cap},
    )
    assert clean_res.mode == "cache_disabled"
    assert res.value == clean_res.value
    return res


def test_phase3_five_edit_steps_live_wasmtime_differential() -> None:
    cache = IncrementalPlanCache(enabled=True, max_entries=16)
    base_rows = [100_000, 50_000, 200_000, 5_000]
    alt_rows = [120_000, 80_000, 2_000, 40_000]
    round_rows = [1_001, 2_003, 10_000]
    overflow_rows = [1_000_000]

    with ManifoldClient() as mc:
        # Initial cold build: per-row cap (filter -> fee -> cap -> sum), bps=250, cap=3000.
        p0 = build_fee_pipeline_plan(
            min_amount=10_000,
            bps=250,
            rounding="floor",
            overflow="i64_widened",
            cap_position="per_row",
        )
        log: list[str] = []
        r0 = _live_oracle_matches(
            mc,
            cache,
            p0,
            base_rows,
            3_000,
            min_amount=10_000,
            bps=250,
            rounding="floor",
            overflow="i64_widened",
            cap_position="per_row",
            synth_log=log,
        )
        assert r0.mode == "full_rebuild"
        assert r0.avoided_synth_nodes == 0
        assert set(r0.synthesized_nodes) == {"filter", "fee", "cap", "sum"}
        assert r0.value == 6_750  # 2500 + 1250 + 3000 (5000 row filtered out)

        # Edit 1: Change input rows -> full_plan_hit (0 recompiles, fresh Wasmtime run).
        log.clear()
        r1 = _live_oracle_matches(
            mc,
            cache,
            p0,
            alt_rows,
            3_000,
            min_amount=10_000,
            bps=250,
            rounding="floor",
            overflow="i64_widened",
            cap_position="per_row",
            synth_log=log,
        )
        assert r1.mode == "full_plan_hit"
        assert r1.avoided_synth_nodes == 4
        assert log == []
        assert r1.value == 6_000  # 3000 + 2000 + 1000

        # Edit 2: Change runtime cap argument -> full_plan_hit (0 recompiles).
        log.clear()
        r2 = _live_oracle_matches(
            mc,
            cache,
            p0,
            base_rows,
            1_500,
            min_amount=10_000,
            bps=250,
            rounding="floor",
            overflow="i64_widened",
            cap_position="per_row",
            synth_log=log,
        )
        assert r2.mode == "full_plan_hit"
        assert r2.avoided_synth_nodes == 4
        assert log == []
        assert r2.value == 4_250  # min(2500,1500) + min(1250,1500) + min(5000,1500)

        # Edit 3: Change compiled fee bps constant -> incremental_hit (preserves filter!).
        p3 = build_fee_pipeline_plan(
            min_amount=10_000,
            bps=300,
            rounding="floor",
            overflow="i64_widened",
            cap_position="per_row",
        )
        log.clear()
        r3 = _live_oracle_matches(
            mc,
            cache,
            p3,
            base_rows,
            3_000,
            min_amount=10_000,
            bps=300,
            rounding="floor",
            overflow="i64_widened",
            cap_position="per_row",
            synth_log=log,
        )
        assert r3.mode == "incremental_hit"
        assert r3.avoided_synth_nodes == 1
        assert "filter" not in r3.synthesized_nodes
        assert set(r3.synthesized_nodes) == {"fee", "cap", "sum"}
        assert r3.invalidation is not None
        assert r3.invalidation.reasons["cap"] == "downstream_of:fee"
        assert r3.invalidation.reasons["sum"] == "downstream_of:cap"
        assert log == ["fee", "cap", "sum"]
        assert r3.value == 7_500  # min(3000,3000) + min(1500,3000) + min(6000,3000)

        # Edit 4a: Change rounding mode (floor -> half_up) -> incremental_hit & distinct result!
        p4_floor = build_fee_pipeline_plan(
            min_amount=0,
            bps=255,
            rounding="floor",
            overflow="i64_widened",
            cap_position="per_row",
        )
        r4_floor = _live_oracle_matches(
            mc,
            cache,
            p4_floor,
            round_rows,
            10_000,
            min_amount=0,
            bps=255,
            rounding="floor",
            overflow="i64_widened",
            cap_position="per_row",
            synth_log=[],
        )
        p4_half = build_fee_pipeline_plan(
            min_amount=0,
            bps=255,
            rounding="half_up",
            overflow="i64_widened",
            cap_position="per_row",
        )
        log.clear()
        r4_half = _live_oracle_matches(
            mc,
            cache,
            p4_half,
            round_rows,
            10_000,
            min_amount=0,
            bps=255,
            rounding="half_up",
            overflow="i64_widened",
            cap_position="per_row",
            synth_log=log,
        )
        assert r4_half.mode == "incremental_hit"
        assert "filter" not in r4_half.synthesized_nodes
        assert r4_floor.value != r4_half.value  # 25+51+255=331 vs 26+51+255=332

        # Edit 4b: Change overflow mode (i64_widened -> i32_wrapping) -> incremental_hit & distinct!
        p4_widen = build_fee_pipeline_plan(
            min_amount=0,
            bps=3_000,
            rounding="floor",
            overflow="i64_widened",
            cap_position="per_row",
        )
        r4_widen = _live_oracle_matches(
            mc,
            cache,
            p4_widen,
            overflow_rows,
            1_000_000,
            min_amount=0,
            bps=3_000,
            rounding="floor",
            overflow="i64_widened",
            cap_position="per_row",
            synth_log=[],
        )
        p4_wrap = build_fee_pipeline_plan(
            min_amount=0,
            bps=3_000,
            rounding="floor",
            overflow="i32_wrapping",
            cap_position="per_row",
        )
        r4_wrap = _live_oracle_matches(
            mc,
            cache,
            p4_wrap,
            overflow_rows,
            1_000_000,
            min_amount=0,
            bps=3_000,
            rounding="floor",
            overflow="i32_wrapping",
            cap_position="per_row",
            synth_log=[],
        )
        assert r4_wrap.mode == "incremental_hit"
        assert r4_widen.value == 300_000
        assert r4_wrap.value == -129_496

        # Edit 5: Move cap AFTER summation (structural rewiring) -> full_rebuild & distinct value!
        p5_per_row = build_fee_pipeline_plan(
            min_amount=10_000,
            bps=250,
            rounding="floor",
            overflow="i64_widened",
            cap_position="per_row",
        )
        r5_before = _live_oracle_matches(
            mc,
            cache,
            p5_per_row,
            base_rows,
            3_000,
            min_amount=10_000,
            bps=250,
            rounding="floor",
            overflow="i64_widened",
            cap_position="per_row",
            synth_log=[],
        )
        p5_after_sum = build_fee_pipeline_plan(
            min_amount=10_000,
            bps=250,
            rounding="floor",
            overflow="i64_widened",
            cap_position="after_sum",
        )
        log.clear()
        r5_after = _live_oracle_matches(
            mc,
            cache,
            p5_after_sum,
            base_rows,
            3_000,
            min_amount=10_000,
            bps=250,
            rounding="floor",
            overflow="i64_widened",
            cap_position="after_sum",
            synth_log=log,
        )
        assert r5_after.mode == "full_rebuild"
        assert r5_after.invalidation is not None and r5_after.invalidation.full_rebuild_required
        assert r5_after.avoided_synth_nodes == 0
        assert set(log) == {"filter", "fee", "sum", "cap"}
        assert r5_before.value == 6_750
        assert r5_after.value == 3_000
        assert r5_before.value != r5_after.value

    stats = cache.stats.as_dict()
    assert stats["full_plan_hits"] == 2
    assert stats["incremental_hits"] >= 3
    assert stats["full_rebuilds"] >= 2
    assert stats["avoided_synth_nodes"] >= 11


def test_helper_trace_dead_conditional_and_live_execution() -> None:
    # Helper computes (x * 250) / 10000.
    fee_helper = {
        "sig": {"params": ["i32"], "results": ["i32"]},
        "locals": [],
        "body": [
            {"op": "local_get", "index": 0},
            {"op": "i32_const", "value": 250},
            {"op": "i32_mul"},
            {"op": "i32_const", "value": 10_000},
            {"op": "i32_div_s"},
            {"op": "return"},
        ],
    }

    # (a) Dead/unreachable call_local site.
    dead_mod = {
        "program_ir_version": 2,
        "export_name": "run",
        "helpers": [fee_helper],
        "func": {
            "sig": {"params": ["i32"], "results": ["i32"]},
            "locals": [],
            "body": [
                {"op": "i32_const", "value": 0},
                {
                    "op": "if_else",
                    "result": "i32",
                    "then_body": [
                        {"op": "local_get", "index": 0},
                        {"op": "call_local", "index": 0},
                    ],
                    "else_body": [{"op": "local_get", "index": 0}],
                },
                {"op": "return"},
            ],
        },
    }

    # (b) Conditional branch: helper runs ONLY when amount >= 10000.
    cond_mod = {
        "program_ir_version": 2,
        "export_name": "run",
        "helpers": [fee_helper],
        "func": {
            "sig": {"params": ["i32"], "results": ["i32"]},
            "locals": [],
            "body": [
                {"op": "local_get", "index": 0},
                {"op": "i32_const", "value": 10_000},
                {"op": "i32_ge_s"},
                {
                    "op": "if_else",
                    "result": "i32",
                    "then_body": [
                        {"op": "local_get", "index": 0},
                        {"op": "call_local", "index": 0},
                    ],
                    "else_body": [{"op": "i32_const", "value": 0}],
                },
                {"op": "return"},
            ],
        },
    }

    # (c) Unconditional live helper call.
    live_mod = {
        "program_ir_version": 2,
        "export_name": "run",
        "helpers": [fee_helper],
        "func": {
            "sig": {"params": ["i32"], "results": ["i32"]},
            "locals": [],
            "body": [
                {"op": "local_get", "index": 0},
                {"op": "call_local", "index": 0},
                {"op": "return"},
            ],
        },
    }

    with ManifoldClient() as mc:
        # (a) Dead call_local must return False.
        assert not verify_fee_helper_trace(mc, dead_mod, [{"args": [20_000], "expect": 20_000}])
        # (b) Conditional skip input returns False; taken input returns True.
        assert not verify_fee_helper_trace(mc, cond_mod, [{"args": [5_000], "expect": 0}])
        assert verify_fee_helper_trace(mc, cond_mod, [{"args": [20_000], "expect": 500}])
        # (c) Live executed helper returns True.
        assert verify_fee_helper_trace(
            mc,
            live_mod,
            [{"args": [20_000], "expect": 500}, {"args": [40_000], "expect": 1_000}],
            require_all_cases=True,
        )


def test_conservative_invalidation_version_drift_alias_and_unknown_effect() -> None:
    cache = IncrementalPlanCache(enabled=True)
    p_base = build_fee_pipeline_plan(bps=250)

    # Schema version change -> full rebuild.
    p_schema = build_fee_pipeline_plan(bps=250, schema_version=2)
    rep_schema = cache.compute_invalidation(p_base, p_schema)
    assert rep_schema.full_rebuild_required
    assert rep_schema.reasons["filter"] == "schema_version_changed"

    # Aliasing -> full rebuild.
    p_alias = build_fee_pipeline_plan(bps=250, aliases=True)
    rep_alias = cache.compute_invalidation(p_base, p_alias)
    assert rep_alias.full_rebuild_required
    assert rep_alias.reasons["fee"] == "aliasing_present"

    # Unknown effect class -> full rebuild.
    p_unk = build_fee_pipeline_plan(bps=250, filter_effect_class="unknown")
    rep_unk = cache.compute_invalidation(p_base, p_unk)
    assert rep_unk.full_rebuild_required
    assert rep_unk.reasons["sum"] == "unknown_effect_class"

    # Stale node version drift -> invalidates drifted node + downstream only.
    nodes = list(p_base.nodes)
    old_cap = nodes[2]
    bumped_cap = PlanNode(
        node_id=old_cap.node_id,
        role=old_cap.role,
        helper_semantic_id=old_cap.helper_semantic_id,
        params=old_cap.params,
        result_type=old_cap.result_type,
        effect_class=old_cap.effect_class,
        constants=dict(old_cap.constants),
        rounding=old_cap.rounding,
        overflow=old_cap.overflow,
        version=old_cap.version + 1,
    )
    nodes[2] = bumped_cap
    p_ver = PlanGraph(
        plan_id=p_base.plan_id,
        namespace=p_base.namespace,
        nodes=tuple(nodes),
        edges=p_base.edges,
        root_id=p_base.root_id,
        schema_version=p_base.schema_version,
    )
    rep_ver = cache.compute_invalidation(p_base, p_ver)
    assert not rep_ver.full_rebuild_required
    assert rep_ver.reused_node_ids == ("filter", "fee")
    assert rep_ver.invalidated_node_ids == ("cap", "sum")
    assert rep_ver.reasons["cap"] == "version_changed"
    assert rep_ver.reasons["sum"] == "downstream_of:cap"

    # Verify cycle detection.
    cyclic = PlanGraph(
        plan_id="cyc",
        namespace="t",
        nodes=p_base.nodes[:2],
        edges=(
            PlanEdge(src="filter", dst="fee", port="a", val_type="i32"),
            PlanEdge(src="fee", dst="filter", port="b", val_type="i32"),
        ),
        root_id="fee",
    )
    with pytest.raises(ValueError, match="cycle"):
        cyclic.topological_order()

    # Reused helper identity matches helper_library directly.
    assert p_base.nodes[1].helper_semantic_id.startswith("hlp_")
    assert callable(compute_helper_semantic_id)


def test_snapshot_rollback_eviction_tenant_isolation_and_cache_off() -> None:
    def _dummy_exec(_p: PlanGraph, irs: dict[str, dict[str, Any]], args: Any) -> int:
        return int(len(irs) + int(args["x"]))

    # Tenant isolation: same plan_id in tenant_a and tenant_b never collide.
    cache = IncrementalPlanCache(enabled=True, max_entries=2, eviction_policy="lru")
    pa = build_fee_pipeline_plan(plan_id="shared", namespace="tenant_a", bps=200)
    pb = build_fee_pipeline_plan(plan_id="shared", namespace="tenant_b", bps=500)
    ra = cache.execute_or_reuse(
        pa, synth_node_fn=synth_fee_pipeline_node_ir, exec_fn=_dummy_exec, args={"x": 1}
    )
    rb = cache.execute_or_reuse(
        pb, synth_node_fn=synth_fee_pipeline_node_ir, exec_fn=_dummy_exec, args={"x": 2}
    )
    assert ra.mode == "full_rebuild"
    assert rb.mode == "full_rebuild"
    assert cache.entry_count == 2
    assert cache.get_plan("tenant_a", "shared") is not None
    assert cache.get_plan("tenant_b", "shared") is not None
    assert cache.get_plan("tenant_a", "shared").nodes[1].constants["bps"] == 200  # type: ignore[union-attr]
    assert cache.get_plan("tenant_b", "shared").nodes[1].constants["bps"] == 500  # type: ignore[union-attr]

    # LRU eviction: touch tenant_a, then insert tenant_c -> tenant_b evicted!
    ra2 = cache.execute_or_reuse(
        pa, synth_node_fn=synth_fee_pipeline_node_ir, exec_fn=_dummy_exec, args={"x": 3}
    )
    assert ra2.mode == "full_plan_hit"
    pc = build_fee_pipeline_plan(plan_id="shared", namespace="tenant_c", bps=700)
    cache.execute_or_reuse(
        pc, synth_node_fn=synth_fee_pipeline_node_ir, exec_fn=_dummy_exec, args={"x": 4}
    )
    assert cache.entry_count == 2
    assert cache.stats.evictions == 1
    assert cache.get_plan("tenant_a", "shared") is not None
    assert cache.get_plan("tenant_b", "shared") is None
    assert cache.get_plan("tenant_c", "shared") is not None

    # Atomic snapshot save -> update -> corrupt primary -> automatic rollback to .prev.json.
    with tempfile.TemporaryDirectory() as tmpd:
        snap = Path(tmpd) / "plan_cache.json"
        cache.save_snapshot(snap)
        snap_gen1_keys = list(cache.keys())

        # Save second generation with tenant_d replacing tenant_a.
        pd = build_fee_pipeline_plan(plan_id="shared", namespace="tenant_d", bps=900)
        cache.execute_or_reuse(
            pd, synth_node_fn=synth_fee_pipeline_node_ir, exec_fn=_dummy_exec, args={"x": 5}
        )
        cache.save_snapshot(snap)
        assert Path(f"{snap}.prev.json").exists()

        # Corrupt primary snapshot.
        snap.write_text("{corrupt", encoding="utf-8")
        restored = IncrementalPlanCache(enabled=True, max_entries=4)
        assert restored.load_snapshot(snap, fallback_to_prev=True)
        assert restored.stats.snapshot_rollbacks == 1
        assert restored.keys() == snap_gen1_keys

        # Tampered node IR without fallback must raise ValueError.
        raw_obj = json.loads(Path(f"{snap}.prev.json").read_text(encoding="utf-8"))
        raw_obj["entries"][0]["node_irs"]["cap"]["export_name"] = "tampered"
        tampered = Path(tmpd) / "tampered.json"
        tampered.write_text(json.dumps(raw_obj), encoding="utf-8")
        with pytest.raises(ValueError, match="ir_sha256 mismatch"):
            IncrementalPlanCache(enabled=True).load_snapshot(tampered, fallback_to_prev=False)

    # Cache-off switch always forces full synthesis.
    off_cache = IncrementalPlanCache(enabled=False)
    for _ in range(2):
        r_off = off_cache.execute_or_reuse(
            pa, synth_node_fn=synth_fee_pipeline_node_ir, exec_fn=_dummy_exec, args={"x": 1}
        )
        assert r_off.mode == "cache_disabled"
        assert r_off.avoided_synth_nodes == 0
        assert len(r_off.synthesized_nodes) == 4
