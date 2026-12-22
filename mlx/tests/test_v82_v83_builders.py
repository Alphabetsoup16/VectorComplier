"""Unit & verification tests for v8.2 RealWorldBench_v2, targeted buckets, merger, and v8.3 RL pool."""

from __future__ import annotations

import json
import subprocess
import sys
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
for _p in (ROOT / "mlx", ROOT / "sdk" / "python"):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

from build_v82_targeted_buckets import (  # noqa: E402
    build_and_verify_v82_rows,
    build_v82_specs,
    check_benchmark_leak,
    load_benchmark_guards,
)
from build_v83_clean_rl_pool import build_and_verify_v83_pool, build_v83_specs  # noqa: E402
from tools.audit_prompt_ambiguity import audit_prompt_collisions, norm_prompt_exact  # noqa: E402
from tools.build_v82_dataset import _make_synthetic_inputs, merge_and_rebalance_v82  # noqa: E402


def test_real_world_bench_v2_structure_and_fixed_specs() -> None:
    v2_path = ROOT / "benchmarks" / "real_world_bench_v2" / "suite.json"
    assert v2_path.is_file(), "benchmarks/real_world_bench_v2/suite.json must exist"
    data = json.loads(v2_path.read_text(encoding="utf-8"))
    assert data["suite"] == "RealWorldBench_v2"
    assert data["schema_version"] == 2
    assert data["all_verified_wasmtime"] is True
    tasks = data["tasks"]
    assert len(tasks) == 40

    cats = Counter(t["category"] for t in tasks)
    assert dict(cats) == {
        "financial_fixed_point": 10,
        "checksum_hash_codec": 10,
        "streaming_etl_slices": 10,
        "policy_agent_microkernels": 10,
    }

    # Verify rw_12 Adler-32 exact recurrence wording
    rw12 = tasks[12]
    assert rw12["name"] == "adler32_byte_slice"
    assert "65521" in rw12["prompt"]
    assert "a=1" in rw12["prompt"] and "b=0" in rw12["prompt"]

    # Verify zero-divisor guards explicitly stated for rw_4, rw_9, rw_36, rw_39
    for idx in (4, 9, 36, 39):
        p = tasks[idx]["prompt"].lower()
        assert "returning 0" in p, f"rw_{idx} missing zero-divisor guard: {p}"

    # Verify rw_6, rw_10, rw_13, rw_16, rw_17 exact formula specs
    assert "+ 5000" in tasks[6]["prompt"]
    assert "0x811C9DC5" in tasks[10]["prompt"] and "0x01000193" in tasks[10]["prompt"]
    assert "0x85EBCA6B" in tasks[13]["prompt"] and "0xC2B2AE35" in tasks[13]["prompt"]
    assert ">>> 3" in tasks[16]["prompt"] and ">>> 2" in tasks[16]["prompt"]
    assert "0x07" in tasks[17]["prompt"] and "MSB-first" in tasks[17]["prompt"]

    # Verify rw_22 checks mutated linear memory on ALL memory cases
    rw22 = tasks[22]
    assert rw22["name"] == "inplace_byte_clamp_sum"
    assert len(rw22["hidden_cases"]) == 3
    for case in rw22["hidden_cases"]:
        assert "expect_memory_hex" in case
        assert "read_memory_len" in case
        assert case["read_memory_len"] == len(case["expect_memory_hex"]) // 2

    # Ensure real_world_bench_v1 is untouched vs HEAD
    res = subprocess.run(
        [
            "git",
            "-C",
            str(ROOT),
            "diff",
            "--name-only",
            "HEAD",
            "--",
            "benchmarks/real_world_bench_v1",
        ],
        capture_output=True,
        text=True,
        check=True,
    )
    assert res.stdout.strip() == "", f"real_world_bench_v1 must not be modified: {res.stdout}"


def test_v82_targeted_buckets_zero_collisions_verified_and_leak_free() -> None:
    specs = build_v82_specs(seed=82)
    coll = audit_prompt_collisions(specs)
    assert coll["colliding_norm_prompts"] == 0, coll
    assert coll["total_colliding_rows"] == 0, coll

    rows, summary = build_and_verify_v82_rows(seed=82)
    assert summary["pre_dedup_collisions"] == 0
    assert summary["verified_rows"] == len(rows)
    assert summary["drops"] == {}, summary["drops"]
    assert len(rows) >= 1200

    # Assert prose bucket embeds no fn(...)
    prose_rows = [r for r in rows if r["source"] == "v82_prose"]
    assert prose_rows and all("fn(" not in r["prompt"].lower() for r in prose_rows)

    # Assert long bucket lengths in [48, 104]
    long_rows = [r for r in rows if r["source"] == "v82_long"]
    assert long_rows and all(48 <= len(r["tok_names"]) <= 104 for r in long_rows)

    # Assert every compositional root actually invokes a local helper or host import
    comp_rows = [r for r in rows if r["source"] == "v82_comp"]
    assert comp_rows
    for r in comp_rows:
        assert any(t.startswith(("call_local_", "call_import_")) for t in r["tok_names"])

    # Assert zero exact / 5-gram / token-seq overlap against benchmarks
    guards = load_benchmark_guards()
    for r in rows:
        assert check_benchmark_leak(r, guards) is None, f"Leak on {r['family']}"


def test_v83_clean_rl_pool_zero_overlap_and_anti_gaming(tmp_path: Path) -> None:
    v82_rows, _ = build_and_verify_v82_rows(seed=82)
    v82_path = tmp_path / "v82_train.jsonl"
    v82_path.write_text(
        "\n".join(json.dumps(r, separators=(",", ":")) for r in v82_rows) + "\n",
        encoding="utf-8",
    )

    specs = build_v83_specs(seed=83)
    coll = audit_prompt_collisions(specs)
    assert coll["colliding_norm_prompts"] == 0, coll

    rl_rows, summary = build_and_verify_v83_pool(seed=83, exclude_train_paths=[v82_path])
    assert summary["pre_dedup_collisions"] == 0
    assert summary["drops"] == {}, summary["drops"]
    assert len(rl_rows) >= 2500

    # >=8 cases per row, expect_memory_hex on all mutating slices, require_call on comp roots
    v82_prompts = {norm_prompt_exact(r["prompt"]) for r in v82_rows}
    v82_fams = {r["family"] for r in v82_rows}
    guards = load_benchmark_guards()
    for r in rl_rows:
        assert len(r["cases"]) >= 8, f"Few cases on {r['family']}"
        assert norm_prompt_exact(r["prompt"]) not in v82_prompts
        assert r["family"] not in v82_fams
        assert check_benchmark_leak(r, guards) is None, f"Benchmark leak on {r['family']}"
        if r["has_memory"]:
            assert all(
                c.get("expect_memory_hex") is not None and c.get("read_memory_len") is not None
                for c in r["cases"]
            ), f"Missing memory assertion on {r['family']}"
        if r.get("require_call"):
            assert any(t.startswith(("call_local_", "call_import_")) for t in r["tok_names"])


def test_v82_dataset_merger_rebalance_and_frozen_val_source_exclusion() -> None:
    v82_rows, _ = build_and_verify_v82_rows(seed=82, limit=200)
    base_rows, frozen_val = _make_synthetic_inputs(seed=82)
    guards = load_benchmark_guards()

    combined, stats = merge_and_rebalance_v82(
        base_rows=base_rows,
        v82_rows=v82_rows,
        frozen_val_rows=frozen_val,
        guards=guards,
        seed=82,
        target_hard_ratio=0.50,
    )
    assert stats["hard_ratio"] >= 0.50
    assert stats["rows_total"] == len(combined)
    # Source-prefix guarded families synth_fam_hard_0 (v44) and synth_fam_hard_1 (v81) MUST be excluded
    fams = {r["family"] for r in combined}
    assert "synth_fam_hard_0" not in fams
    assert "synth_fam_hard_1" not in fams
    assert stats["drops"]["base:frozen_val_family"] == 2
    assert stats["drops"]["base:frozen_val_prompt"] == 1
