"""CPU-only unit tests for Issue #12 v8.1 ambiguity auditing and probe selection."""

from __future__ import annotations

import sys
from pathlib import Path

MLX_DIR = Path(__file__).resolve().parents[1]
if str(MLX_DIR) not in sys.path:
    sys.path.insert(0, str(MLX_DIR))

from tools.audit_prompt_ambiguity import (  # noqa: E402
    _collect_v44_pure_spec_items,
    audit_composition_split,
    audit_prompt_collisions,
    audit_rust_spec_collisions,
)
from tools.probe_audit import (  # noqa: E402
    audit,
    behavioral_dedup_groups,
    run_rule,
)


def test_probe_audit_reproduces_issue12_cpu_pilot() -> None:
    b1 = audit("B1")
    assert b1["distinct_rules"] == 102
    assert b1["pairs"] == 5151
    assert b1["unseparated_by_first_two"] == 14
    assert b1["unseparated_by_seven"] == 0
    assert b1["greedy_existing_indices"] == [3, 6]
    assert b1["mutations"] == 612
    assert b1["detected_greedy"] == 524
    assert b1["detected_full"] == 578

    b2 = audit("B2")
    assert b2["distinct_rules"] == 48
    assert b2["pairs"] == 1128
    assert b2["unseparated_by_first_two"] == 44
    assert b2["unseparated_by_seven"] == 0
    assert b2["greedy_existing_indices"] == [2, 1]
    assert b2["mutations"] == 288
    assert b2["detected_greedy"] == 192
    assert b2["detected_full"] == 272


def test_behavioral_dedup_groups_equivalent_rules() -> None:
    rules = [("gt", 1, 0), ("gt", 2, 0), ("lt", 1, 0)]
    probes = [([2, 5], 3), ([1, 1], 1)]
    groups = behavioral_dedup_groups(rules, run_rule, probes)
    assert len(groups) == 3

    # Two equivalent formulations should collapse into one group.
    eq_items = [("a", lambda x: x + x), ("b", lambda x: 2 * x), ("c", lambda x: x + 1)]
    eq_groups = behavioral_dedup_groups(eq_items, lambda it, v: it[1](v), [0, 3, -5])
    assert sorted(len(g) for g in eq_groups) == [1, 2]


def test_audit_prompt_collisions_detects_ambiguity() -> None:
    bad = [
        {
            "family": "f1",
            "prompts": ["accumulate when x > 0"],
            "param_types": ["i32"],
            "result_type": "i32",
            "locals": [],
            "has_memory": False,
            "tok_names": ["i32_const_1", "return"],
            "source": "synth",
        },
        {
            "family": "f2",
            "prompts": ["accumulate when x > 0"],
            "param_types": ["i32"],
            "result_type": "i32",
            "locals": [],
            "has_memory": False,
            "tok_names": ["local_get_0", "return"],
            "source": "synth",
        },
    ]
    rep_bad = audit_prompt_collisions(bad)
    assert rep_bad["colliding_norm_prompts"] == 1
    assert rep_bad["total_colliding_rows"] == 2

    good = [dict(bad[0], prompts=["add 1 when x > 0"]), dict(bad[1], prompts=["return x"])]
    rep_good = audit_prompt_collisions(good)
    assert rep_good["colliding_norm_prompts"] == 0


def test_audit_composition_split_detects_graph_leak() -> None:
    tr = [
        {
            "prompt": "Compute (a + b) * 2.",
            "family": "train_fam",
            "param_types": ["i32", "i32"],
            "result_type": "i32",
            "locals": [],
            "has_memory": False,
            "tok_names": [
                "local_get_0",
                "local_get_1",
                "i32_add",
                "i32_const_2",
                "i32_mul",
                "return",
            ],
        }
    ]
    va_same_graph = [
        {
            "prompt": "Double the sum of x and y.",
            "family": "val_fam",
            "param_types": ["i32", "i32"],
            "result_type": "i32",
            "locals": [],
            "has_memory": False,
            "tok_names": [
                "local_get_0",
                "local_get_1",
                "i32_add",
                "i32_const_5",
                "i32_mul",
                "return",
            ],
        }
    ]
    res = audit_composition_split(tr, va_same_graph)
    assert res["shared_norm_prompts"] == 0
    assert res["shared_families"] == 0
    assert res["shared_composition_graphs"] == 1


def test_repaired_v44_corpus_templates_eliminate_all_collisions() -> None:
    for seed in (44, 99):
        items = _collect_v44_pure_spec_items(seed=seed)
        rep = audit_prompt_collisions(items)
        assert rep["colliding_norm_prompts"] == 0, rep
        assert rep["total_colliding_rows"] == 0, rep
        rust_rep = audit_rust_spec_collisions(seed=seed)
        assert rust_rep["colliding_norm_prompts"] == 0, rust_rep
        assert rust_rep["total_colliding_rows"] == 0, rust_rep
        for it in items:
            if it["family"].startswith("v44_b_br2_find_"):
                for pr in it["prompts"]:
                    assert "br_if_2" not in pr
