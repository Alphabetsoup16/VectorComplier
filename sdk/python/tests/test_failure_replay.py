"""Unit tests for the shared Failure Replay Harness across all 6 Issue #23 Phase 1 bug families."""

from __future__ import annotations

import hashlib
import tempfile
import unittest
from pathlib import Path
from typing import Any

from vectorcompiler.failure_replay import (
    ISSUE23_BUG_FAMILIES,
    FailureReplayRecord,
    FailureReplayStore,
    RepairTaskSpec,
    ReplayEvidence,
    ReplayIsolationError,
    ReplayStoreCapacityError,
    compare_repair_strategies,
    replay_witness_first,
    shrink_witness,
)


def _i32(x: int) -> int:
    x &= 0xFFFFFFFF
    return x - 0x100000000 if x & 0x80000000 else x


def _make_record(
    *,
    record_id: str = "r1",
    partition: str = "proj_alpha",
    program_sha256: str = "",
    contract_id: str = "c_arith_v1",
    semantic_tag: str = "sub_i32",
    failure_stage: str = "differential_test",
    bug_family: str = "swapped_args",
    edit_attempted: str = "swap_params_0_1",
    outcome: str = "fixed",
    cost_ms: float = 1.2,
    witness: dict[str, Any] | None = None,
    evidence_status: str = "differential_verified",
    test_set_id: str = "public_dev_v1",
) -> FailureReplayRecord:
    sha = program_sha256 or hashlib.sha256(record_id.encode()).hexdigest()
    return FailureReplayRecord(
        record_id=record_id,
        partition=partition,
        program_sha256=sha,
        contract_id=contract_id,
        semantic_tag=semantic_tag,
        checker_version="vc-checker-1.0",
        input_domain={"args": "i32"},
        failure_stage=failure_stage,
        bug_family=bug_family,
        minimized_witness=witness if witness is not None else {"args": [1, 0], "expected": 1},
        edit_attempted=edit_attempted,
        outcome=outcome,
        cost_ms=cost_ms,
        evidence=ReplayEvidence(
            status=evidence_status,  # type: ignore[arg-type]
            tests_total=4,
            tests_passed=4 if outcome == "fixed" else 0,
            checker_version="vc-checker-1.0",
            test_set_id=test_set_id,
            assumptions=("pure_i32",),
        ),
    )


class FailureReplayBugFamiliesTest(unittest.TestCase):
    def test_all_six_issue23_phase1_bug_families_shrink_preserving_category(self) -> None:
        self.assertEqual(len(ISSUE23_BUG_FAMILIES), 6)

        # 1. Swapped arguments: spec(a, b) = a - b, buggy(a, b) = b - a
        def f_swapped(args: tuple[Any, ...]) -> str | None:
            a, b = args
            return "swapped_args" if (b - a) != (a - b) else None

        s1 = shrink_witness(
            (42, -17), f_swapped, domain_check=lambda xs: all(-1000 <= v <= 1000 for v in xs)
        )
        self.assertEqual(f_swapped(s1), "swapped_args")
        self.assertLess(abs(s1[0]) + abs(s1[1]), 42 + 17)
        self.assertEqual(s1, shrink_witness((42, -17), f_swapped))  # deterministic

        # 2. Wrong comparison (< vs <=)
        def f_cmp(args: tuple[Any, ...]) -> str | None:
            x, thresh = args
            spec = int(x <= thresh)
            buggy = int(x < thresh)
            return "wrong_comparison" if spec != buggy else None

        s2 = shrink_witness((500, 500), f_cmp, domain_check=lambda xs: xs[0] >= 0 and xs[1] >= 0)
        self.assertEqual(f_cmp(s2), "wrong_comparison")
        self.assertEqual(s2, (0, 0))

        # 3. Rounding / truncation (round half up vs trunc toward zero)
        def f_round(args: tuple[Any, ...]) -> str | None:
            num, den = args
            spec = (num + den // 2) // den
            buggy = int(num / den)
            return "rounding_truncation" if spec != buggy else None

        s3 = shrink_witness((19, 4), f_round, domain_check=lambda xs: xs[0] >= 0 and xs[1] >= 2)
        self.assertEqual(f_round(s3), "rounding_truncation")
        self.assertGreaterEqual(s3[0], 0)
        self.assertGreaterEqual(s3[1], 2)
        self.assertLess(s3[0] + s3[1], 19 + 4)

        # 4. i32 overflow (wrapping 32-bit vs mathematical product)
        def f_ovf(args: tuple[Any, ...]) -> str | None:
            a, b = args
            return "i32_overflow" if _i32(a * b) != a * b else None

        s4 = shrink_witness(
            (100_000, 100_000), f_ovf, domain_check=lambda xs: xs[0] >= 0 and xs[1] >= 0
        )
        self.assertEqual(f_ovf(s4), "i32_overflow")
        self.assertLess(s4[0] * s4[1], 100_000 * 100_000)

        # 5. Off-by-one loop bound (sum of list[:len-1] vs list)
        def f_obo(args: tuple[Any, ...]) -> str | None:
            (items,) = args
            spec = sum(items)
            buggy = sum(items[:-1]) if items else 0
            return "off_by_one_loop_bound" if spec != buggy else None

        s5 = shrink_witness(([7, 13, 9, 4],), f_obo, domain_check=lambda xs: len(xs[0]) >= 1)
        self.assertEqual(f_obo(s5), "off_by_one_loop_bound")
        self.assertEqual(s5, ([1],))

        # 6. Out-of-range memory (access buf[off] where off < 0 or off >= len(buf))
        def f_oob(args: tuple[Any, ...]) -> str | None:
            buf, off = args
            return "out_of_range_memory" if (off < 0 or off >= len(buf)) else None

        s6 = shrink_witness((b"\xaa\xbb\xcc\xdd", 17), f_oob, domain_check=lambda xs: xs[1] >= 0)
        self.assertEqual(f_oob(s6), "out_of_range_memory")
        self.assertEqual(s6, (b"", 0))


class FailureReplayStoreAndHarnessTest(unittest.TestCase):
    def test_dedup_caps_and_json_roundtrip(self) -> None:
        store = FailureReplayStore(max_entries=2, max_bytes=2048, max_attempts=3)
        r1 = _make_record(record_id="r1", program_sha256="aaa")
        r1_dup = _make_record(record_id="r1_dup", program_sha256="aaa")  # same dedup key
        r2 = _make_record(record_id="r2", program_sha256="bbb")
        r3 = _make_record(record_id="r3", program_sha256="ccc")

        self.assertTrue(store.add(r1))
        self.assertFalse(store.add(r1_dup))
        self.assertEqual(len(store), 1)
        self.assertTrue(store.add(r2))
        with self.assertRaises(ReplayStoreCapacityError):
            store.add(r3)

        # Byte cap check
        tiny = FailureReplayStore(max_entries=10, max_bytes=120, max_attempts=2)
        with self.assertRaises(ReplayStoreCapacityError):
            tiny.add(r1)

        with tempfile.TemporaryDirectory() as td:
            p = Path(td) / "replay.json"
            store.save(p)
            loaded = FailureReplayStore.load(p)
            self.assertEqual(len(loaded), 2)
            self.assertEqual(loaded.total_bytes, store.total_bytes)

    def test_partition_isolation_and_hidden_tag_rejection(self) -> None:
        store = FailureReplayStore()
        store.add(_make_record(record_id="a1", partition="project_a", semantic_tag="clamp_sum"))
        store.add(_make_record(record_id="b1", partition="project_b", semantic_tag="clamp_sum"))

        res_a = store.query(partition="project_a", semantic_tag="clamp_sum")
        res_b = store.query(partition="project_b", semantic_tag="clamp_sum")
        self.assertEqual([r.record_id for r in res_a], ["a1"])
        self.assertEqual([r.record_id for r in res_b], ["b1"])
        self.assertEqual(store.query(partition="project_c"), [])

        # Refuse benchmark/hidden/sealed tags into shared memory
        for bad_kwargs in (
            {"partition": "hidden_eval"},
            {"semantic_tag": "benchmark_secret_case"},
            {"test_set_id": "sealed_600"},
        ):
            with self.assertRaises(ReplayIsolationError):
                store.add(_make_record(record_id="bad", **bad_kwargs))

    def test_witness_first_fast_reject_and_mandatory_full_revalidation(self) -> None:
        rec = _make_record(
            contract_id="c_cmp",
            semantic_tag="le_gate",
            witness={"args": [5, 5], "expected": 1},
        )
        full_calls = 0

        def _full_pass(_cand: Any) -> ReplayEvidence:
            nonlocal full_calls
            full_calls += 1
            return ReplayEvidence("contract_tested", 5, 5, "vc-1", "pub_v1")

        def _full_fail(_cand: Any) -> ReplayEvidence:
            nonlocal full_calls
            full_calls += 1
            return ReplayEvidence("failed", 5, 3, "vc-1", "pub_v1")

        # 1. Fast reject skips full suite!
        rej = replay_witness_first(
            "bad_cand",
            witness=rec,
            contract_id="c_cmp",
            semantic_tag="le_gate",
            checker_version="vc-1",
            run_one=lambda _c, _w: 0,
            run_full_suite=_full_pass,
        )
        self.assertFalse(rej.accepted)
        self.assertTrue(rej.fast_rejected)
        self.assertFalse(rej.full_suite_ran)
        self.assertTrue(rej.reused_expected)
        self.assertEqual(full_calls, 0)

        # 2. Witness passes, but full suite fails -> MUST reject (never accept from witness alone)!
        partial = replay_witness_first(
            "overfit_cand",
            witness=rec,
            contract_id="c_cmp",
            semantic_tag="le_gate",
            checker_version="vc-1",
            run_one=lambda _c, _w: 1,
            run_full_suite=_full_fail,
        )
        self.assertFalse(partial.accepted)
        self.assertTrue(partial.witness_passed)
        self.assertTrue(partial.full_suite_ran)
        self.assertEqual(full_calls, 1)

        # 3. Mismatched semantic_tag must NOT reuse cached expected value!
        mismatch = replay_witness_first(
            "cand_other_sem",
            witness=rec,
            contract_id="c_cmp",
            semantic_tag="lt_gate",
            checker_version="vc-1",
            run_one=lambda _c, _w: 999,
            run_full_suite=_full_pass,
        )
        self.assertTrue(mismatch.accepted)
        self.assertFalse(mismatch.reused_expected)
        self.assertFalse(mismatch.witness_checked)
        self.assertTrue(mismatch.full_suite_ran)
        self.assertEqual(full_calls, 2)

    def test_compare_repair_strategies_and_near_match_negative_case(self) -> None:
        store = FailureReplayStore(max_attempts=4)
        # Program A succeeded with edit "change_lt_to_le"
        store.add(
            _make_record(
                record_id="fix_a",
                partition="dev_split",
                contract_id="c_bound",
                semantic_tag="range_check",
                bug_family="wrong_comparison",
                edit_attempted="change_lt_to_le",
                outcome="fixed",
                cost_ms=0.5,
            )
        )

        # Task 1: genuine match where "change_lt_to_le" fixes immediately (last in existing order!)
        task_match = RepairTaskSpec(
            task_id="task_match",
            partition="dev_split",
            contract_id="c_bound",
            semantic_tag="range_check",
            failure_stage="differential_test",
            bug_family="wrong_comparison",
            checker_version="vc-1",
            candidate_edits=("noop", "swap_args", "change_lt_to_le"),
            witness={
                "contract_id": "c_bound",
                "semantic_tag": "range_check",
                "args": [5, 5],
                "expected": 1,
            },
            apply_and_run_one=lambda edit, _w: 1 if edit == "change_lt_to_le" else 0,
            apply_and_run_full=lambda edit: ReplayEvidence(
                "contract_tested" if edit == "change_lt_to_le" else "failed",
                4,
                4 if edit == "change_lt_to_le" else 1,
                "vc-1",
                "pub_v1",
            ),
        )

        # Task 2: NEAR-MATCH negative test! "change_lt_to_le" passes the cheap witness
        # [5, 5] -> 1, yet BREAKS a distinct similar program on full suite; "fix_upper_bound" is true fix.
        task_near_match = RepairTaskSpec(
            task_id="task_near_match",
            partition="dev_split",
            contract_id="c_bound",
            semantic_tag="range_check",
            failure_stage="differential_test",
            bug_family="wrong_comparison",
            checker_version="vc-1",
            candidate_edits=("noop", "fix_upper_bound", "change_lt_to_le"),
            witness={
                "contract_id": "c_bound",
                "semantic_tag": "range_check",
                "args": [5, 5],
                "expected": 1,
            },
            apply_and_run_one=lambda edit, _w: (
                1 if edit in {"change_lt_to_le", "fix_upper_bound"} else 0
            ),
            apply_and_run_full=lambda edit: ReplayEvidence(
                "contract_tested" if edit == "fix_upper_bound" else "failed",
                6,
                6 if edit == "fix_upper_bound" else 4,
                "vc-1",
                "pub_v1",
            ),
        )

        report = compare_repair_strategies(
            [task_match, task_near_match],
            store=store,
            max_attempts=3,
            seed=7,
        )
        base = report["strategies"]["existing_order"]
        replay = report["strategies"]["ranked_replay"]

        self.assertEqual(base["solved"], 2)
        self.assertEqual(replay["solved"], 2)
        self.assertEqual(replay["strict_solves_lost"], 0)
        self.assertGreater(replay["full_checks_saved"], 0)
        # Near-match regression was caught by mandatory full revalidation and recorded!
        self.assertEqual(replay["near_match_regressions"], 1)
        near_row = next(r for r in replay["per_task"] if r["task_id"] == "task_near_match")
        self.assertEqual(near_row["chosen_edit"], "fix_upper_bound")


if __name__ == "__main__":
    unittest.main()
