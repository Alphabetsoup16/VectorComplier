"""Live Wasmtime & unit tests for Phase 2A/2B/2C loop matrix and typed templates (Issue #23)."""

from __future__ import annotations

import unittest
from typing import Any

from vectorcompiler.client import ManifoldClient, ManifoldError
from vectorcompiler.loop_matrix import (
    DECODE_CAP_TOKENS,
    SHORT_LONG_TOKEN_THRESHOLD,
    ArgRoleSpec,
    LoopTemplateSlots,
    TaskRoleContract,
    assess_contract_ambiguity,
    build_bounded_nested_loop_ir,
    build_conditional_accumulation_ir,
    build_phase2_loop_matrix,
    build_two_pass_reduction_ir,
    render_role_variants,
    validate_loop_template_slots,
)


def _run_case(mc: ManifoldClient, module: dict[str, Any], case: dict[str, Any]) -> dict[str, Any]:
    kwargs: dict[str, Any] = {
        "args": list(case["args"]),
        "ir": module,
        "fuel": int(case.get("fuel", 200_000)),
    }
    for key in ("memory_hex", "read_memory_offset", "read_memory_len"):
        if key in case:
            kwargs[key] = case[key]
    return mc.run(**kwargs)


class Phase2InputMeaningTest(unittest.TestCase):
    def test_assess_contract_ambiguity_clarify_vs_proceed(self) -> None:
        ambiguous = TaskRoleContract(
            task_id="fee_div",
            params=(
                ArgRoleSpec("amount", "i32", "principal", unit="cents", signedness="signed"),
                ArgRoleSpec("divisor", "i32", "denominator"),
            ),
            result_type="i32",
            rounding="unknown",
            overflow="unknown",
        )
        # Without candidate_semantics, unknown overflow/rounding -> clarify_or_abstain
        r_no_cand = assess_contract_ambiguity(ambiguous)
        self.assertEqual(r_no_cand.action, "clarify_or_abstain")
        self.assertIn("overflow", r_no_cand.missing_fields)
        self.assertIn("rounding", r_no_cand.missing_fields)
        self.assertIn("param.divisor.unit", r_no_cand.missing_fields)
        self.assertIn("param.divisor.signedness", r_no_cand.missing_fields)

        # With divergent alternatives on overflow/rounding -> clarify_or_abstain
        r_div = assess_contract_ambiguity(
            ambiguous,
            candidate_semantics={
                "overflow": {"wrap_i32": -2147483648, "saturate_i32": 2147483647},
                "rounding": {"trunc_zero": -2, "floor": -3},
            },
        )
        self.assertEqual(r_div.action, "clarify_or_abstain")
        self.assertCountEqual(r_div.divergent_fields, ["overflow", "rounding"])

        # With agreeing alternatives -> proceed (still listing missing_fields)
        r_agree = assess_contract_ambiguity(
            ambiguous,
            candidate_semantics={
                "overflow": {"wrap_i32": 42, "saturate_i32": 42},
                "rounding": {"trunc_zero": 4, "floor": 4},
            },
        )
        self.assertEqual(r_agree.action, "proceed")
        self.assertEqual(r_agree.divergent_fields, ())
        self.assertIn("overflow", r_agree.missing_fields)

        # Fully pinned contract -> proceed
        pinned = TaskRoleContract(
            task_id="fee_div",
            params=(
                ArgRoleSpec("amount", "i32", "principal", unit="cents", signedness="signed"),
                ArgRoleSpec("divisor", "i32", "denominator", unit="ratio", signedness="signed"),
            ),
            result_type="i32",
            rounding="trunc_zero",
            overflow="wrap_i32",
            effect_class="pure",
        )
        r_pin = assess_contract_ambiguity(pinned)
        self.assertEqual(r_pin.action, "proceed")
        self.assertEqual(r_pin.missing_fields, ())

    def test_role_variants_and_reordered_binding_invariance(self) -> None:
        matrix = build_phase2_loop_matrix()
        item = next(x for x in matrix if x["task_id"] == "p2b_short_single_count_gt")
        contract: TaskRoleContract = item["contract"]
        variants = render_role_variants(item["prompt"], contract)
        self.assertEqual(
            set(variants.keys()),
            {"neutral", "extracted_role", "paraphrased", "declaration_reordered"},
        )
        reord = variants["declaration_reordered"]
        self.assertEqual(reord["original_index_map"], [1, 0])
        self.assertEqual(reord["role_to_param_index"], {"threshold": 0, "count": 1})
        self.assertEqual(reord["param_name_to_index"], {"threshold": 0, "n": 1})

        # Verify live execution invariance when reordered args are mapped back via original_index_map.
        reordered_args = [3, 10]  # (threshold=3, n=10)
        mapped = [0] * len(reordered_args)
        for new_idx, orig_idx in enumerate(reord["original_index_map"]):
            mapped[orig_idx] = reordered_args[new_idx]
        with ManifoldClient() as mc:
            res_orig = mc.run(args=[10, 3], ir=item["module"])
            res_mapped = mc.run(args=mapped, ir=item["module"])
        self.assertTrue(res_orig["ok"])
        self.assertTrue(res_mapped["ok"])
        self.assertEqual(res_orig["result_i32"], 6)
        self.assertEqual(res_mapped["result_i32"], res_orig["result_i32"])


class Phase2LoopMatrixAndTemplatesTest(unittest.TestCase):
    def test_matrix_2x2_coverage_and_caps(self) -> None:
        matrix = build_phase2_loop_matrix()
        cells = {(it["length_bucket"], it["loop_structure"]) for it in matrix}
        self.assertEqual(
            cells,
            {
                ("short", "single_loop"),
                ("long", "single_loop"),
                ("short", "multi_loop"),
                ("long", "multi_loop"),
            },
        )
        multi_kinds = {
            (it["length_bucket"], it["multi_loop_kind"])
            for it in matrix
            if it["loop_structure"] == "multi_loop"
        }
        self.assertEqual(
            multi_kinds,
            {
                ("short", "sequential_2pass"),
                ("long", "sequential_2pass"),
                ("short", "nested_2d"),
                ("long", "nested_2d"),
            },
        )
        groups = [it["structure_group"] for it in matrix]
        self.assertTrue(all(bool(g) for g in groups))
        self.assertEqual(len(groups), len(set(groups)))

        for it in matrix:
            cap = it["cap_check"]
            self.assertTrue(cap["decode_cap_ok"], f"{it['task_id']} exceeded decode cap")
            self.assertLessEqual(it["actual_ir_len"], DECODE_CAP_TOKENS)
            self.assertTrue(cap["local_cap_ok"], f"{it['task_id']} exceeded local cap")
            self.assertTrue(cap["fuel_ok"], f"{it['task_id']} invalid fuel budget")
            if it["length_bucket"] == "short":
                self.assertLess(it["actual_ir_len"], SHORT_LONG_TOKEN_THRESHOLD)
            else:
                self.assertGreaterEqual(it["actual_ir_len"], SHORT_LONG_TOKEN_THRESHOLD)

    def test_slot_validator_rejects_invalid_slots(self) -> None:
        with self.assertRaisesRegex(ValueError, "step must be >= 1"):
            validate_loop_template_slots(LoopTemplateSlots(step=0), param_count=2, local_count=2)
        with self.assertRaisesRegex(ValueError, "memory_pages >= 1"):
            validate_loop_template_slots(
                LoopTemplateSlots(use_memory=True, memory_pages=None),
                param_count=3,
                local_count=3,
            )
        with self.assertRaisesRegex(ValueError, "exceeds max_locals"):
            validate_loop_template_slots(
                LoopTemplateSlots(max_locals=4),
                param_count=2,
                local_count=3,
            )
        with self.assertRaisesRegex(ValueError, "Unsupported predicate"):
            validate_loop_template_slots(
                LoopTemplateSlots(predicate="bogus"),
                param_count=2,
                local_count=2,
            )

    def test_all_matrix_items_and_templates_live_wasmtime(self) -> None:
        matrix = build_phase2_loop_matrix()
        with ManifoldClient() as mc:
            # 1. Verify EVERY matrix reference IR across all cases (including unrelated memory preservation)
            for item in matrix:
                mod = item["module"]
                for idx, case in enumerate(item["cases"]):
                    res = _run_case(mc, mod, case)
                    self.assertTrue(
                        res["ok"], f"{item['task_id']} case {idx} failed: {res}"
                    )
                    self.assertEqual(
                        res["result_i32"],
                        case["expect"],
                        f"{item['task_id']} case {idx} wrong result: {res}",
                    )
                    if "expect_memory_hex" in case:
                        self.assertEqual(
                            res["memory_out_hex"],
                            case["expect_memory_hex"],
                            f"{item['task_id']} case {idx} corrupted memory: {res}",
                        )

            # 2. Template 1: conditional accumulation (pure + memory with guard bytes preserved)
            t1_pure = build_conditional_accumulation_ir(
                init=0, bound=128, step=1, predicate="ge", update="count", return_slot="acc"
            )
            self.assertEqual(mc.run(args=[0, 0], ir=t1_pure)["result_i32"], 0)
            self.assertEqual(mc.run(args=[1, 0], ir=t1_pure)["result_i32"], 1)
            self.assertEqual(mc.run(args=[10, 7], ir=t1_pure)["result_i32"], 3)
            self.assertEqual(mc.run(args=[2147483647, 127], ir=t1_pure)["result_i32"], 1)

            t1_mem = build_conditional_accumulation_ir(
                init=0,
                bound=64,
                step=1,
                predicate="ge",
                update="sum",
                return_slot="acc",
                use_memory=True,
                memory_pages=1,
                inplace_clamp_max=20,
            )
            mem_res = mc.run(
                args=[2, 3, 15],
                ir=t1_mem,
                memory_hex="cafe05190ababe",
                read_memory_offset=0,
                read_memory_len=7,
            )
            self.assertTrue(mem_res["ok"])
            self.assertEqual(mem_res["result_i32"], 20)
            # Leading 0xcafe and trailing 0xbabe must remain completely untouched!
            self.assertEqual(mem_res["memory_out_hex"], "cafe05140ababe")

            # 3. Template 2: sequential 2-pass reduction (pure + memory)
            t2_mem = build_two_pass_reduction_ir(
                bound=64, pass1="max", pass2="count_ge_pass1", use_memory=True, memory_pages=1
            )
            self.assertEqual(
                mc.run(args=[0, 0], ir=t2_mem, memory_hex="010505")["result_i32"], 0
            )
            self.assertEqual(
                mc.run(args=[0, 1], ir=t2_mem, memory_hex="07")["result_i32"], 1
            )
            self.assertEqual(
                mc.run(args=[1, 4], ir=t2_mem, memory_hex="ff01050205aa")["result_i32"], 2
            )

            t2_pure = build_two_pass_reduction_ir(
                bound=32, pass1="sum", pass2="sum_gt_avg", use_memory=False
            )
            self.assertEqual(mc.run(args=[0, 5], ir=t2_pure)["result_i32"], 0)
            self.assertEqual(mc.run(args=[1, 5], ir=t2_pure)["result_i32"], 0)
            # n=4, bias=1 -> [1, 2, 3, 4], avg=2, sum(>2) = 3 + 4 = 7
            self.assertEqual(mc.run(args=[4, 1], ir=t2_pure)["result_i32"], 7)

            # 4. Template 3: bounded nested (i, j) loop (pure + memory)
            t3_pure = build_bounded_nested_loop_ir(
                bound=16, predicate="gt", update="count", use_memory=False
            )
            self.assertEqual(mc.run(args=[0, 4, 0], ir=t3_pure)["result_i32"], 0)
            self.assertEqual(mc.run(args=[1, 1, -1], ir=t3_pure)["result_i32"], 1)
            self.assertEqual(mc.run(args=[3, 3, 2], ir=t3_pure)["result_i32"], 3)
            self.assertEqual(
                mc.run(args=[2147483647, 1, 15], ir=t3_pure)["result_i32"], 0
            )

            t3_mem = build_bounded_nested_loop_ir(
                bound=16, predicate="ge", update="sum", use_memory=True, memory_pages=1
            )
            self.assertEqual(
                mc.run(args=[1, 2, 2, 3], ir=t3_mem, memory_hex="ff01030502ff")["result_i32"],
                8,
            )

            # 5. Deliberate infinite-loop fuel exhaustion test
            inf_loop = {
                "program_ir_version": 2,
                "export_name": "run",
                "func": {
                    "sig": {"params": ["i32"], "results": ["i32"]},
                    "locals": [],
                    "body": [
                        {
                            "op": "loop",
                            "body": [
                                {"op": "i32_const", "value": 1},
                                {"op": "br_if", "depth": 0},
                            ],
                        },
                        {"op": "local_get", "index": 0},
                        {"op": "return"},
                    ],
                },
            }
            with self.assertRaisesRegex(ManifoldError, "all fuel consumed"):
                mc.run(args=[0], ir=inf_loop, fuel=2_000)


if __name__ == "__main__":
    unittest.main()
