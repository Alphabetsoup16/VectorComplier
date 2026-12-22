# /// script
# requires-python = ">=3.11"
# dependencies = [
#   "torch>=2.7.0",
#   "transformers>=4.49.0,<6.0.0",
#   "safetensors>=0.4.5",
#   "huggingface_hub>=0.28.0",
#   "accelerate>=1.0.0",
#   "numpy>=1.26.0",
# ]
# ///
"""Capped frozen 4B v9.2 pilot for Issue #23 (P0.1/P0.2/P1.1/P1.2).

Strict caps (`FROZEN_PILOT_CAP`):
  - Part A (Real intermediate-trace + bounded structural repair):
    12 development-split checked-i32 `AlgoBench_v1` tasks (never touching
    `research_validation`, `sealed_confirmation`, or `confirmation_v2`), with
    live `ManifoldClient(binary=manifold_bin)` wired in (`mc != None`),
    `allow_structural_edits=True`, full P0.2 funnel telemetry, and 12/12 task reconciliation.
  - Part B (Stage-conditioned synthesis vertical slice):
    2 independent read-only linear-memory families (`above_mean_count_i32`,
    `filter_cap_sum_i32`) with sentinel guards, <= 12 generated stage candidates
    total per task per arm, comparing `flat_greedy`, `flat_bo12`, `fixed_plan_sigs_only`,
    `fixed_plan_neutral_length_matched`, `fixed_plan_checked_behavior` (+ 1 bounded
    recovery inside allowance), plus a diagnostic-only `trusted_upstream` substitution arm.

Supports `--self-test` on pure CPU without `torch` or GPU downloads.
"""

from __future__ import annotations

import argparse
import copy
import hashlib
import json
import os
import shutil
import sys
import time
from collections import defaultdict
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parents[1]
SDK_ROOT = REPO_ROOT / "sdk" / "python"
MLX_ROOT = REPO_ROOT / "mlx"
for _p in (SDK_ROOT, MLX_ROOT):
    if _p.is_dir() and str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

from eval_p1a_frozen_cloud import (  # noqa: E402
    ARM_NAMES,
    _eval_cases_pool,
    _paired_vs,
    _sample_k_candidates_gpu,
    evaluate_p1a_task_arms,
)
from vectorcompiler.client import ManifoldClient, ManifoldError  # noqa: E402
from vectorcompiler.helper_library import (  # noqa: E402
    compute_ir_sha256,
    inspect_helper_execution,
)
from vectorcompiler.p2_decision_gate import build_frozen_group_splits  # noqa: E402
from vectorcompiler.prompt_conditioning import (  # noqa: E402
    extract_prompt_literals,
    format_row_prompt,
)
from vectorcompiler.stage_conditioned import (  # noqa: E402
    FROZEN_PILOT_CAP,
    StageConditioningPacket,
    _above_mean_family,
    _eval_guarded_cases,
    _filter_cap_sum_family,
    _link_helper_root,
    build_neutral_length_matched_packet,
)

CROSSED_MAX_PROMPT_LEN = 160
DEFAULT_CROSSED_MODEL_REPO = "swolf616/vectorcompiler"
DEFAULT_CROSSED_MODEL_REVISION = "aadbdf10579a312a60a1bcbc8b201fce824a6ad4"
DEFAULT_CROSSED_CKPT_PATH = "qwen3_4b_exec_v5_ir172.safetensors"
DEFAULT_CROSSED_HEAD_SHA256 = "717f19a4c391b23b2ca15672ba163385a579d36babd4a544b2d007ba55e898d7"
CROSSED_ARM_NAMES: tuple[str, ...] = (
    "sig_only",
    "token_matched_neutral",
    "accurate_role",
    "swapped_role",
)

PILOT_DEV_TASK_IDS: tuple[str, ...] = (
    "algo_math_15_sum_cubes_2",
    "algo_math_19_piecewise_bonus",
    "algo_u8_07_find_zero_u8",
    "algo_u8_10_sum_even_indices",
    "algo_u8_13_inplace_prefix_xor",
    "algo_u8_14_inplace_reverse_u8",
    "algo_u8_19_slice_total_bits_u8",
    "algo_comp_02_helper_filter_odd_sum",
    "algo_comp_03_helper_3stage_chain",
    "algo_comp_05_helper_fold_mix2",
    "algo_comp_06_helper_branch_sel",
    "algo_comp_07_helper_norm2_3args",
)


def _select_pilot_dev_tasks(suite_path: Path) -> tuple[list[dict[str, Any]], dict[str, str]]:
    """Select the exact 12 development-split tasks and assert zero val/sealed leakage."""
    suite = json.loads(suite_path.read_text(encoding="utf-8"))
    splits = build_frozen_group_splits(algo_suite_path=suite_path)
    fam_to_split: dict[str, str] = {}
    for split_name in ("development", "research_validation", "sealed_confirmation"):
        for fam in splits[split_name]["algo_families"]:
            fam_to_split[fam] = split_name

    by_id = {str(t["id"]): t for t in suite["tasks"]}
    selected: list[dict[str, Any]] = []
    for tid in PILOT_DEV_TASK_IDS:
        t = by_id[tid]
        fam = str(t.get("family", ""))
        sp = fam_to_split.get(fam, "unknown")
        if sp != "development":
            raise ValueError(
                f"Pilot isolation violation: {tid} is in split {sp!r}, not development"
            )
        selected.append(t)
    assert len(selected) <= int(FROZEN_PILOT_CAP["max_dev_tasks"])
    return selected, fam_to_split


def _mean_expect(vals: list[int]) -> int:
    if not vals:
        return 0
    s = sum(vals)
    q = abs(s) // len(vals)
    return -q if s < 0 else q


def _build_p11_pilot_specs() -> list[dict[str, Any]]:
    """Build the 2 independent P1.1 vertical-slice families with compact stage prompts."""
    am = _above_mean_family()
    fc = _filter_cap_sum_family()
    return [
        {
            "family_id": am["family_id"],
            "flat_task": {
                "prompt": (
                    "Read-only i32 slice (ptr, len): return count of elements > trunc-toward-zero "
                    "integer mean (0 if empty)."
                ),
                "param_types": ["i32", "i32"],
                "result_type": "i32",
                "locals": ["i32", "i32", "i32", "i32"],
                "has_memory": True,
                "memory_pages": 1,
                "helpers": [],
                "imports": [],
            },
            "stage0_task": {
                "prompt": (
                    "Read-only i32 slice (ptr, len): return integer mean truncated toward zero "
                    "(0 if len <= 0)."
                ),
                "param_types": ["i32", "i32"],
                "result_type": "i32",
                "locals": ["i32", "i32"],
                "has_memory": True,
                "memory_pages": 1,
                "helpers": [],
                "imports": [],
            },
            "stage0_public_cases": [
                {
                    "args": c["args"],
                    "memory_hex": c["memory_hex"],
                    "expect": _mean_expect(c["raw_values"]),
                }
                for c in am["public_cases"]
            ],
            "stage1_base_prompt": (
                "Read-only i32 slice (ptr, len) with helper0(ptr,len)->i32: call helper0 for "
                "threshold and count elements > threshold."
            ),
            "stage1_param_types": ["i32", "i32"],
            "stage1_locals": ["i32", "i32", "i32"],
            "stage1_has_memory": True,
            "trusted_upstream": am["upstream_ok"],
            "public_cases": am["public_cases"],
            "hidden_cases": am["hidden_cases"],
            "guaranteed_properties": ("ro_slice", "empty->0", "trunc0"),
        },
        {
            "family_id": fc["family_id"],
            "flat_task": {
                "prompt": (
                    "Read-only i32 slice (ptr, len, thr, cap): sum min(val, cap) for elements "
                    "> thr (0 if empty)."
                ),
                "param_types": ["i32", "i32", "i32", "i32"],
                "result_type": "i32",
                "locals": ["i32", "i32", "i32"],
                "has_memory": True,
                "memory_pages": 1,
                "helpers": [],
                "imports": [],
            },
            "stage0_task": {
                "prompt": "Given i32 (val, thr, cap), return min(val, cap) if val > thr else 0.",
                "param_types": ["i32", "i32", "i32"],
                "result_type": "i32",
                "locals": [],
                "has_memory": False,
                "memory_pages": None,
                "helpers": [],
                "imports": [],
            },
            "stage0_public_cases": [
                {"args": [12, 3, 8], "expect": 8},
                {"args": [5, 3, 8], "expect": 5},
                {"args": [2, 3, 8], "expect": 0},
                {"args": [-5, 0, 6], "expect": 0},
            ],
            "stage1_base_prompt": (
                "Read-only i32 slice (ptr, len, thr, cap) with helper0(val,thr,cap)->i32: "
                "sum helper0(val, thr, cap) over slice."
            ),
            "stage1_param_types": ["i32", "i32", "i32", "i32"],
            "stage1_locals": ["i32", "i32", "i32"],
            "stage1_has_memory": True,
            "trusted_upstream": fc["upstream_ok"],
            "public_cases": fc["public_cases"],
            "hidden_cases": fc["hidden_cases"],
            "guaranteed_properties": ("pure", "min_if_gt_else_0"),
        },
    ]


def _observe_upstream_public(
    mc: ManifoldClient,
    upstream_ir: dict[str, Any],
    stage0_cases: list[dict[str, Any]],
) -> tuple[int, tuple[dict[str, Any], ...]]:
    """Run an upstream candidate on public stage-0 cases only; return (passed, observations)."""
    passed = 0
    obs: list[dict[str, Any]] = []
    run_ir = copy.deepcopy(upstream_ir)
    run_ir["export_name"] = "run"
    for c in stage0_cases:
        try:
            res = mc.run(
                args=[int(a) for a in c["args"]],
                ir=run_ir,
                memory_hex=c.get("memory_hex"),
                fuel=50_000,
            )
        except ManifoldError:
            continue
        ok = bool(res.get("ok")) and not bool(res.get("trapped"))
        out_val = int(res["result_i32"]) if ok and res.get("result_i32") is not None else None
        if ok and out_val == c["expect"]:
            passed += 1
        if len(obs) < 2 and out_val is not None:
            obs.append({"args": list(c["args"]), "out": out_val})
    return passed, tuple(obs)


def _prepare_optional_manifold_bin(data_dir: Path, bin_subdir: str) -> Path | None:
    sub = data_dir / bin_subdir
    for name in ("manifold", "manifold-linux-x86_64"):
        cand = sub / name
        if cand.is_file():
            dst = Path("/tmp/manifold")
            if cand.resolve() != dst.resolve():
                shutil.copy2(cand, dst)
            dst.chmod(0o755)
            return dst
    return None


def _double_plus_one_family() -> dict[str, Any]:
    """Minimal non-idempotent crossed helper pair: target `2 * x + 1` with `id` vs `2*x`."""
    h_id: dict[str, Any] = {
        "program_ir_version": 2,
        "export_name": "identity_i32",
        "func": {
            "sig": {"params": ["i32"], "results": ["i32"]},
            "locals": [],
            "body": [{"op": "local_get", "index": 0}, {"op": "return"}],
        },
    }
    h_dbl: dict[str, Any] = {
        "program_ir_version": 2,
        "export_name": "double_i32",
        "func": {
            "sig": {"params": ["i32"], "results": ["i32"]},
            "locals": [],
            "body": [
                {"op": "local_get", "index": 0},
                {"op": "i32_const", "value": 2},
                {"op": "i32_mul"},
                {"op": "return"},
            ],
        },
    }
    caller_for_id: dict[str, Any] = {
        "program_ir_version": 2,
        "export_name": "run",
        "func": {
            "sig": {"params": ["i32"], "results": ["i32"]},
            "locals": [],
            "body": [
                {"op": "local_get", "index": 0},
                {"op": "call_local", "index": 0},
                {"op": "i32_const", "value": 2},
                {"op": "i32_mul"},
                {"op": "i32_const", "value": 1},
                {"op": "i32_add"},
                {"op": "return"},
            ],
        },
    }
    caller_for_dbl: dict[str, Any] = {
        "program_ir_version": 2,
        "export_name": "run",
        "func": {
            "sig": {"params": ["i32"], "results": ["i32"]},
            "locals": [],
            "body": [
                {"op": "local_get", "index": 0},
                {"op": "call_local", "index": 0},
                {"op": "i32_const", "value": 1},
                {"op": "i32_add"},
                {"op": "return"},
            ],
        },
    }
    pub = [{"args": [x], "expect": 2 * x + 1} for x in (0, 3, -4, 7)]
    hid = [{"args": [x], "expect": 2 * x + 1} for x in (-1, 5, -12, 19, -25, 40)]
    return {
        "family_id": "double_plus_one_i32",
        "helper_a": h_id,
        "helper_b": h_dbl,
        "caller_a": caller_for_id,
        "caller_b": caller_for_dbl,
        "public_cases": pub,
        "hidden_cases": hid,
    }


def _call_emit_probe_family() -> dict[str, Any]:
    """Opaque 1-call sanity probe: helper0(x) = 3*x+7, caller must return helper0(x)+1."""
    h_opaque: dict[str, Any] = {
        "program_ir_version": 2,
        "export_name": "opaque_i32",
        "func": {
            "sig": {"params": ["i32"], "results": ["i32"]},
            "locals": [],
            "body": [
                {"op": "local_get", "index": 0},
                {"op": "i32_const", "value": 3},
                {"op": "i32_mul"},
                {"op": "i32_const", "value": 7},
                {"op": "i32_add"},
                {"op": "return"},
            ],
        },
    }
    caller_ok: dict[str, Any] = {
        "program_ir_version": 2,
        "export_name": "run",
        "func": {
            "sig": {"params": ["i32"], "results": ["i32"]},
            "locals": [],
            "body": [
                {"op": "local_get", "index": 0},
                {"op": "call_local", "index": 0},
                {"op": "i32_const", "value": 1},
                {"op": "i32_add"},
                {"op": "return"},
            ],
        },
    }
    return {
        "family_id": "call_emit_probe_i32",
        "helper": h_opaque,
        "caller_ok": caller_ok,
        "public_cases": [{"args": [x], "expect": (3 * x + 7) + 1} for x in (0, 2, -5, 11)],
        "hidden_cases": [{"args": [x], "expect": (3 * x + 7) + 1} for x in (-3, 4, 9, -12)],
    }


def _build_crossed_helper_specs() -> list[dict[str, Any]]:
    """Build unconfounded crossed-helper fixtures + opaque call-emission sanity probe."""
    dp = _double_plus_one_family()
    am = _above_mean_family()
    fc = _filter_cap_sum_family()
    pr = _call_emit_probe_family()
    return [
        {
            "family_id": pr["family_id"],
            "fixture_role": "call_emission_sanity_probe",
            "requested_behavior": "Return helper0(x) + 1 using the provided single-argument helper.",
            "base_prompt": "Given i32 x with helper0(i32)->i32: return helper0(x) + 1.",
            "param_types": ["i32"],
            "result_type": "i32",
            "locals": [],
            "has_memory": False,
            "memory_pages": None,
            "flat_task": None,
            "public_cases": pr["public_cases"],
            "hidden_cases": pr["hidden_cases"],
            "variants": [
                {
                    "variant_id": "opaque_affine",
                    "helper_ir": pr["helper"],
                    "ref_caller_ir": pr["caller_ok"],
                    "opposite_caller_ir": None,
                    "neutral_suffix": "",
                    "accurate_role_suffix": "",
                    "swapped_role_suffix": "",
                    "established_properties": ("pure", "sig=(i32)->i32"),
                    "arms": ("sig_only",),
                }
            ],
        },
        {
            "family_id": dp["family_id"],
            "fixture_role": "non_idempotent_crossed",
            "requested_behavior": "Return 2 * x + 1 for signed bounded i32 x using helper0.",
            "base_prompt": "Given i32 x and helper0(i32)->i32, return 2 * x + 1 using helper0.",
            "param_types": ["i32"],
            "result_type": "i32",
            "locals": [],
            "has_memory": False,
            "memory_pages": None,
            "flat_task": {
                "prompt": "Given i32 x, return 2 * x + 1.",
                "param_types": ["i32"],
                "result_type": "i32",
                "locals": [],
                "has_memory": False,
                "memory_pages": None,
                "helpers": [],
                "imports": [],
            },
            "public_cases": dp["public_cases"],
            "hidden_cases": dp["hidden_cases"],
            "variants": [
                {
                    "variant_id": "identity",
                    "helper_ir": dp["helper_a"],
                    "ref_caller_ir": dp["caller_a"],
                    "opposite_caller_ir": dp["caller_b"],
                    "neutral_suffix": " Helper returns value for this input.",
                    "accurate_role_suffix": " Helper returns the input value unchanged.",
                    "swapped_role_suffix": " Helper returns twice the input value.",
                    "established_properties": ("pure", "identity_on_i32"),
                    "arms": CROSSED_ARM_NAMES,
                },
                {
                    "variant_id": "doubler",
                    "helper_ir": dp["helper_b"],
                    "ref_caller_ir": dp["caller_b"],
                    "opposite_caller_ir": dp["caller_a"],
                    "neutral_suffix": " Helper returns value for this input.",
                    "accurate_role_suffix": " Helper returns twice the input value.",
                    "swapped_role_suffix": " Helper returns the input value unchanged.",
                    "established_properties": ("pure", "returns_2x_i32_wrapping"),
                    "arms": CROSSED_ARM_NAMES,
                },
            ],
        },
        {
            "family_id": am["family_id"],
            "fixture_role": "non_idempotent_crossed",
            "requested_behavior": (
                "Count elements strictly greater than trunc-toward-zero integer mean (0 if empty)."
            ),
            "base_prompt": (
                "Read-only i32 slice (ptr, len) with helper0(ptr,len)->i32: use helper0 and "
                "return count of elements > trunc-toward-zero integer mean (0 if empty)."
            ),
            "param_types": ["i32", "i32"],
            "result_type": "i32",
            "locals": ["i32", "i32", "i32"],
            "has_memory": True,
            "memory_pages": 1,
            "flat_task": {
                "prompt": (
                    "Read-only i32 slice (ptr, len): return count of elements > trunc-toward-zero "
                    "integer mean (0 if empty)."
                ),
                "param_types": ["i32", "i32"],
                "result_type": "i32",
                "locals": ["i32", "i32", "i32", "i32"],
                "has_memory": True,
                "memory_pages": 1,
                "helpers": [],
                "imports": [],
            },
            "public_cases": am["public_cases"],
            "hidden_cases": am["hidden_cases"],
            "variants": [
                {
                    "variant_id": "mean",
                    "helper_ir": am["upstream_ok"],
                    "ref_caller_ir": am["root_for_mean"],
                    "opposite_caller_ir": am["root_for_sum"],
                    "neutral_suffix": " Helper returns result for the slice.",
                    "accurate_role_suffix": " Helper returns mean truncated toward zero.",
                    "swapped_role_suffix": " Helper returns the sum of elements.",
                    "established_properties": ("mem_read", "empty->0", "trunc_toward_zero_mean"),
                    "arms": CROSSED_ARM_NAMES,
                },
                {
                    "variant_id": "sum",
                    "helper_ir": am["upstream_alt_sum"],
                    "ref_caller_ir": am["root_for_sum"],
                    "opposite_caller_ir": am["root_for_mean"],
                    "neutral_suffix": " Helper returns result for the slice.",
                    "accurate_role_suffix": " Helper returns the sum of elements.",
                    "swapped_role_suffix": " Helper returns mean truncated toward zero.",
                    "established_properties": ("mem_read", "empty->0", "raw_i32_sum"),
                    "arms": CROSSED_ARM_NAMES,
                },
            ],
        },
        {
            "family_id": fc["family_id"],
            "fixture_role": "equivalence_control",
            "requested_behavior": (
                "Sum min(val, cap) for elements > thr in read-only i32 slice (0 if empty)."
            ),
            "base_prompt": (
                "Read-only i32 slice (ptr, len, thr, cap) with helper0(val,thr,cap)->i32: use "
                "helper0 and return sum of min(val, cap) for elements > thr (0 if empty)."
            ),
            "param_types": ["i32", "i32", "i32", "i32"],
            "result_type": "i32",
            "locals": ["i32", "i32", "i32"],
            "has_memory": True,
            "memory_pages": 1,
            "flat_task": {
                "prompt": (
                    "Read-only i32 slice (ptr, len, thr, cap): sum min(val, cap) for elements "
                    "> thr (0 if empty)."
                ),
                "param_types": ["i32", "i32", "i32", "i32"],
                "result_type": "i32",
                "locals": ["i32", "i32", "i32"],
                "has_memory": True,
                "memory_pages": 1,
                "helpers": [],
                "imports": [],
            },
            "public_cases": fc["public_cases"],
            "hidden_cases": fc["hidden_cases"],
            "variants": [
                {
                    "variant_id": "already_capped",
                    "helper_ir": fc["upstream_ok"],
                    "ref_caller_ir": fc["root_for_mean"],
                    "opposite_caller_ir": fc["root_for_sum"],
                    "neutral_suffix": " Helper processes each qualifying element value.",
                    "accurate_role_suffix": " Helper filters and caps each value.",
                    "swapped_role_suffix": " Helper filters without capping values.",
                    "established_properties": ("pure", "idempotent_cap", "min_if_gt_else_0"),
                    "arms": CROSSED_ARM_NAMES,
                },
                {
                    "variant_id": "uncapped",
                    "helper_ir": fc["upstream_alt_sum"],
                    "ref_caller_ir": fc["root_for_sum"],
                    "opposite_caller_ir": fc["root_for_mean"],
                    "neutral_suffix": " Helper processes each qualifying element value.",
                    "accurate_role_suffix": " Helper filters without capping values.",
                    "swapped_role_suffix": " Helper filters and caps each value.",
                    "established_properties": ("pure", "uncapped_val_if_gt_else_0"),
                    "arms": CROSSED_ARM_NAMES,
                },
            ],
        },
    ]


def _ast_calls_local_index(body: Any, target_index: int = 0) -> bool:
    """Recursively check whether a Program IR v2 body contains `call_local target_index`."""
    if not isinstance(body, list):
        return False
    for insn in body:
        if not isinstance(insn, dict):
            continue
        op = insn.get("op")
        if op == "call_local" and int(insn.get("index", -1)) == target_index:
            return True
        for sub_key in ("body", "then_body", "else_body"):
            if _ast_calls_local_index(insn.get(sub_key), target_index):
                return True
    return False


def _module_calls_helper0(mod: dict[str, Any] | None) -> bool:
    if not isinstance(mod, dict):
        return False
    fn = mod.get("func")
    if not isinstance(fn, dict):
        return False
    return _ast_calls_local_index(fn.get("body"), 0)


def _format_crossed_arm_task(
    spec: dict[str, Any], variant: dict[str, Any], arm_name: str
) -> dict[str, Any]:
    suffix_map = {
        "sig_only": "",
        "token_matched_neutral": str(variant["neutral_suffix"]),
        "accurate_role": str(variant["accurate_role_suffix"]),
        "swapped_role": str(variant["swapped_role_suffix"]),
    }
    raw_prompt = str(spec["base_prompt"]) + suffix_map[arm_name]
    return {
        "prompt": raw_prompt,
        "param_types": list(spec["param_types"]),
        "result_type": str(spec["result_type"]),
        "locals": list(spec["locals"]),
        "has_memory": bool(spec["has_memory"]),
        "memory_pages": spec["memory_pages"],
        "helpers": [copy.deepcopy(variant["helper_ir"]["func"])],
        "imports": [],
    }


def validate_crossed_prompt_arms(
    specs: list[dict[str, Any]],
    *,
    encode_fn: Any,
    tokenizer_sha256: str,
    max_prompt_len: int = CROSSED_MAX_PROMPT_LEN,
) -> dict[str, Any]:
    """Validate token parity, zero clipping, literal equality, and zero leakage across arms."""
    audit: dict[str, Any] = {
        "prompt_format_version": "sig_header_v2",
        "tokenizer_sha256": tokenizer_sha256,
        "max_prompt_len": max_prompt_len,
        "all_valid": True,
        "families": {},
    }
    for sp in specs:
        fam_id = str(sp["family_id"])
        fam_out: dict[str, Any] = {}
        forbidden_tokens = (fam_id, "program_ir_version", "call_local", "expect", "hidden_cases")
        for var in sp["variants"]:
            vid = str(var["variant_id"])
            arm_records: dict[str, Any] = {}
            base_lits: tuple[list[int], list[int]] | None = None
            matched_lengths: dict[str, int] = {}
            for arm in var["arms"]:
                task = _format_crossed_arm_task(sp, var, arm)
                raw = str(task["prompt"])
                low = raw.lower()
                for bad in forbidden_tokens:
                    if bad.lower() in low:
                        raise ValueError(
                            f"Leakage violation in {fam_id}/{vid}/{arm}: found {bad!r} in prompt"
                        )
                fmt = format_row_prompt(task, "sig_header_v2")
                ids = list(encode_fn(fmt))
                pre_len = len(ids)
                post_len = min(pre_len, max_prompt_len)
                clipped = max(0, pre_len - max_prompt_len)
                if clipped > 0:
                    raise ValueError(
                        f"Prompt clipping violation in {fam_id}/{vid}/{arm}: "
                        f"pre={pre_len} > max_prompt_len={max_prompt_len}"
                    )
                lits = extract_prompt_literals(raw)
                if base_lits is None:
                    base_lits = lits
                elif lits != base_lits:
                    raise ValueError(
                        f"Literal table drift in {fam_id}/{vid}/{arm}: {lits} != {base_lits}"
                    )
                arm_records[arm] = {
                    "prompt_chars": len(raw),
                    "formatted_chars": len(fmt),
                    "token_count_pre_clip": pre_len,
                    "token_count_post_clip": post_len,
                    "clipped_tokens": clipped,
                    "i32_lits": list(lits[0]),
                    "i64_lits": list(lits[1]),
                    "dev_only_negative_control": arm == "swapped_role",
                }
                if arm in ("token_matched_neutral", "accurate_role", "swapped_role"):
                    matched_lengths[arm] = pre_len
            if matched_lengths and len(set(matched_lengths.values())) != 1:
                raise ValueError(f"Token count mismatch in {fam_id}/{vid}: {matched_lengths}")
            fam_out[vid] = arm_records
        audit["families"][fam_id] = fam_out
    return audit


def _verify_crossed_fixtures_wasmtime(
    mc: ManifoldClient, specs: list[dict[str, Any]], *, binary: Path | None = None
) -> dict[str, Any]:
    """Verify every crossed fixture (diagonal pass, off-diagonal fail) & probe in live Wasmtime."""
    from vectorcompiler.mask import MaskOracle
    from vectorcompiler.neural import TYPED_VOCAB_NAMES_V5

    report: dict[str, Any] = {}
    for sp in specs:
        fam_id = str(sp["family_id"])
        role = str(sp["fixture_role"])
        pub = sp["public_cases"]
        hid = sp["hidden_cases"]
        mem_pages = int(sp["memory_pages"] or 1)
        if role == "call_emission_sanity_probe":
            var = sp["variants"][0]
            linked = _link_helper_root(
                var["helper_ir"], var["ref_caller_ir"], memory_pages=mem_pages
            )
            pub_ok, pub_n, pub_s = _eval_guarded_cases(mc, linked, pub)
            hid_ok, hid_n, hid_s = _eval_guarded_cases(mc, linked, hid)
            if not (pub_ok and hid_ok and pub_s and hid_s):
                raise ValueError(
                    f"Probe failed live Wasmtime: pub={pub_n}/{len(pub)} hid={hid_n}/{len(hid)}"
                )
            exec_info = inspect_helper_execution(
                mc,
                linked,
                pub,
                helper_func_index=0,
                fuel=50_000,
                check_output_sensitivity=True,
                require_orig_pass=True,
            )
            if (
                exec_info.get("execution_status") != "executed_all_cases"
                or exec_info.get("output_sensitivity") != "output_sensitive"
            ):
                raise ValueError(f"Probe helper execution check failed: {exec_info}")
            # Confirm MaskOracle accepts the minimal 1-call body sequence.
            seq = ["local_get_0", "call_local_0", "i32_const_1", "i32_add", "return"]
            with MaskOracle(
                mode="typed_wasm",
                num_params=1,
                num_locals=0,
                allow_memory=False,
                max_body_tokens=32,
                helpers=[{"params": ["i32"], "results": ["i32"]}],
                binary=binary,
            ) as oracle:
                prefix_ids: list[int] = []
                for tname in seq:
                    resp = oracle.query(prefix_ids, decode=False)
                    vnames = list(resp["vocab_names"])
                    assert tname in vnames, f"Missing {tname} in MaskOracle vocab"
                    tid = vnames.index(tname)
                    assert bool(resp["mask"][tid]), f"MaskOracle blocked legal token {tname}"
                    prefix_ids.append(tid)
                final = oracle.query(prefix_ids, decode=True)
                assert final.get("finished") and isinstance(final.get("module"), dict)
            # Ensure all probe tokens exist in Macro-IR v5 vocab.
            assert all(t in TYPED_VOCAB_NAMES_V5 for t in seq)
            report[fam_id] = {
                "role": role,
                "mask_oracle_solvable": True,
                "public": f"{pub_n}/{len(pub)}",
                "hidden": f"{hid_n}/{len(hid)}",
                "helper_execution_status": exec_info["execution_status"],
                "output_sensitivity": exec_info["output_sensitivity"],
            }
            continue

        matrix: dict[str, Any] = {}
        for h_var in sp["variants"]:
            hid_name = str(h_var["variant_id"])
            for c_var in sp["variants"]:
                cid_name = f"caller_for_{c_var['variant_id']}"
                linked = _link_helper_root(
                    h_var["helper_ir"], c_var["ref_caller_ir"], memory_pages=mem_pages
                )
                p_ok, p_n, p_s = _eval_guarded_cases(mc, linked, pub)
                h_ok, h_n, h_s = _eval_guarded_cases(mc, linked, hid)
                matrix[f"{hid_name}__{cid_name}"] = {
                    "public_passed": p_ok,
                    "public_count": p_n,
                    "public_total": len(pub),
                    "hidden_passed": h_ok,
                    "hidden_count": h_n,
                    "hidden_total": len(hid),
                    "sentinels_intact": bool(p_s and h_s),
                }
                if h_var["variant_id"] == c_var["variant_id"]:
                    if not (p_ok and h_ok and p_s and h_s):
                        raise ValueError(
                            f"Diagonal crossed fixture failed: {fam_id}/{hid_name}__{cid_name}"
                        )
                elif role == "non_idempotent_crossed" and (p_ok or h_ok):
                    raise ValueError(
                        f"Non-idempotent off-diagonal unexpectedly passed: "
                        f"{fam_id}/{hid_name}__{cid_name}"
                    )
        report[fam_id] = {"role": role, "matrix": matrix}
    return report


def _run_crossed_self_test(binary: Path | None = None) -> None:
    specs = _build_crossed_helper_specs()
    assert len(specs) == 4
    with ManifoldClient(binary=binary) as mc:
        matrix = _verify_crossed_fixtures_wasmtime(mc, specs, binary=binary)

    tok_cand = Path("/tmp/vc-cache/qwen3-14b-4bit/tokenizer.json")
    if tok_cand.is_file():
        from vectorcompiler.mlx_runtime import load_qwen_bpe_tokenizer

        qtok = load_qwen_bpe_tokenizer(tok_cand)
        prompt_audit = validate_crossed_prompt_arms(
            specs,
            encode_fn=qtok.encode,
            tokenizer_sha256=qtok.sha256,
            max_prompt_len=CROSSED_MAX_PROMPT_LEN,
        )
        tok_note = f"qwen3_bpe_sha={qtok.sha256[:12]}"
    else:
        prompt_audit = {
            "prompt_format_version": "sig_header_v2",
            "tokenizer_sha256": "skipped_no_local_tokenizer_json",
            "all_valid": True,
        }
        tok_note = "no_local_tokenizer_json"
    assert prompt_audit["all_valid"] is True
    assert (
        matrix["double_plus_one_i32"]["matrix"]["identity__caller_for_doubler"]["public_count"] == 1
    )
    assert (
        matrix["double_plus_one_i32"]["matrix"]["doubler__caller_for_identity"]["public_count"] == 1
    )
    print(
        f"eval_p1_frozen_pilot_cloud crossed_helper self-test PASSED "
        f"(families={len(specs)}, {tok_note})."
    )


def _score_crossed_candidate(
    tracer_mc: ManifoldClient,
    spec: dict[str, Any],
    variant: dict[str, Any],
    cand_ir: dict[str, Any] | None,
    *,
    flat_baseline_accepted: bool,
) -> dict[str, Any]:
    """Score a single caller candidate with full provenance & failure-funnel classification."""
    if not isinstance(cand_ir, dict):
        return {
            "category": "invalid_candidate",
            "valid_ir": False,
            "calls_helper0": False,
            "public_passed": False,
            "public_passed_count": 0,
            "public_total": len(spec["public_cases"]),
            "hidden_passed": False,
            "hidden_only_correct": False,
            "accepted_correct": False,
            "sentinels_intact": True,
            "helper_execution_status": "not_executed",
            "output_sensitivity": "not_tested",
            "wrong_binding": False,
            "matches_opposite_helper": False,
            "incremental_composition_win": False,
        }
    mem_pages = int(spec["memory_pages"] or 1)
    linked = _link_helper_root(variant["helper_ir"], cand_ir, memory_pages=mem_pages)
    has_call0 = _module_calls_helper0(linked)
    pub_cases = spec["public_cases"]
    hid_cases = spec["hidden_cases"]
    p_ok, p_cnt, p_sent = _eval_guarded_cases(tracer_mc, linked, pub_cases)
    h_ok, h_cnt, h_sent = _eval_guarded_cases(tracer_mc, linked, hid_cases)
    sent_ok = bool(p_sent and h_sent)

    exec_info = inspect_helper_execution(
        tracer_mc,
        linked,
        pub_cases,
        helper_func_index=0,
        fuel=50_000,
        check_output_sensitivity=True,
        require_orig_pass=False,
    )
    exec_st = str(exec_info.get("execution_status") or "not_executed")
    out_sens = str(exec_info.get("output_sensitivity") or "not_tested")
    executed = exec_st in ("executed_all_cases", "executed_some_cases")
    sensitive = out_sens == "output_sensitive"

    # Detect wrong-helper caller binding by checking if cand_ir solves the *opposite* helper.
    matches_opp = False
    wrong_binding = False
    if has_call0 and not h_ok and variant.get("opposite_caller_ir") is not None:
        # Find the opposite helper IR inside the same family spec.
        opp_helper = None
        for other in spec["variants"]:
            if other["variant_id"] != variant["variant_id"]:
                opp_helper = other["helper_ir"]
                break
        if opp_helper is not None:
            opp_linked = _link_helper_root(opp_helper, cand_ir, memory_pages=mem_pages)
            opp_p_ok, _, _ = _eval_guarded_cases(tracer_mc, opp_linked, pub_cases)
            opp_h_ok, _, _ = _eval_guarded_cases(tracer_mc, opp_linked, hid_cases)
            matches_opp = bool(opp_p_ok and opp_h_ok)
            wrong_binding = matches_opp

    if not has_call0:
        cat = "no_intended_call"
    elif not executed:
        cat = "call_present_unexecuted"
    elif not sensitive:
        cat = "call_executed_insensitive"
    elif wrong_binding:
        cat = "wrong_binding"
    elif not p_ok:
        cat = "public_rejected"
    elif not h_ok or not sent_ok:
        cat = "public_passed_hidden_failed"
    else:
        cat = "accepted_correct"

    accepted = bool(p_ok and h_ok and sent_ok)
    return {
        "category": cat,
        "valid_ir": True,
        "calls_helper0": has_call0,
        "public_passed": p_ok,
        "public_passed_count": p_cnt,
        "public_total": len(pub_cases),
        "hidden_passed": h_ok,
        "hidden_passed_count": h_cnt,
        "hidden_total": len(hid_cases),
        "hidden_only_correct": bool(h_ok and not p_ok),
        "accepted_correct": accepted,
        "sentinels_intact": sent_ok,
        "helper_execution_status": exec_st,
        "output_sensitivity": out_sens,
        "wrong_binding": wrong_binding,
        "matches_opposite_helper": matches_opp,
        "incremental_composition_win": bool(
            accepted and executed and sensitive and not flat_baseline_accepted
        ),
    }


def _select_best_crossed_scored(
    records: list[dict[str, Any]],
) -> tuple[int, dict[str, Any]]:
    if not records:
        return -1, {
            "category": "no_candidate",
            "valid_ir": False,
            "calls_helper0": False,
            "public_passed": False,
            "public_passed_count": 0,
            "hidden_passed": False,
            "hidden_only_correct": False,
            "accepted_correct": False,
            "sentinels_intact": True,
            "helper_execution_status": "not_executed",
            "output_sensitivity": "not_tested",
            "wrong_binding": False,
            "matches_opposite_helper": False,
            "incremental_composition_win": False,
        }
    best_idx = 0
    best_key = (
        int(records[0]["public_passed"] and records[0]["sentinels_intact"]),
        int(records[0]["public_passed_count"]),
        int(records[0]["valid_ir"]),
    )
    for i in range(1, len(records)):
        r = records[i]
        key = (
            int(r["public_passed"] and r["sentinels_intact"]),
            int(r["public_passed_count"]),
            int(r["valid_ir"]),
        )
        if key > best_key:
            best_key = key
            best_idx = i
    return best_idx, records[best_idx]


def _is_helper_dependent_pass(rec: dict[str, Any]) -> bool:
    """Return True only when a candidate passed, called helper0, executed, and depended on it."""
    return bool(
        rec.get("accepted_correct")
        and rec.get("calls_helper0")
        and rec.get("helper_execution_status") in ("executed_all_cases", "executed_some_cases")
        and rec.get("output_sensitivity") == "output_sensitive"
    )


def compute_gate_1a_summary(family_results: list[dict[str, Any]]) -> dict[str, Any]:
    """Compute Gate 1A with verified helper dependency on the probe and bidirectional deltas."""
    probe_res = next(f for f in family_results if f["fixture_role"] == "call_emission_sanity_probe")
    probe_arms = probe_res["variants"]["opaque_affine"]["arms"]["sig_only"]
    probe_g1 = probe_arms["greedy_k1"]
    probe_k4 = probe_arms["matched_k4_diagnostic"]["selected"]
    probe_g1_acc = bool(probe_g1.get("accepted_correct"))
    probe_k4_acc = bool(probe_k4.get("accepted_correct"))
    probe_g1_helper = _is_helper_dependent_pass(probe_g1)
    probe_k4_helper = _is_helper_dependent_pass(probe_k4)

    crossed_fams = [f for f in family_results if f["fixture_role"] == "non_idempotent_crossed"]
    neutral_acc_g1 = 0
    role_acc_g1 = 0
    swapped_acc_g1 = 0
    role_only_g1 = 0
    neutral_only_g1 = 0
    role_only_k4 = 0
    neutral_only_k4 = 0
    role_only_helper_g1 = 0
    neutral_only_helper_g1 = 0
    role_only_helper_k4 = 0
    neutral_only_helper_k4 = 0

    for f in crossed_fams:
        for v in f["variants"].values():
            a = v["arms"]
            n_g1_rec = a["token_matched_neutral"]["greedy_k1"]
            r_g1_rec = a["accurate_role"]["greedy_k1"]
            s_g1_rec = a["swapped_role"]["greedy_k1"]
            n_g1 = bool(n_g1_rec.get("accepted_correct"))
            r_g1 = bool(r_g1_rec.get("accepted_correct"))
            s_g1 = bool(s_g1_rec.get("accepted_correct"))
            neutral_acc_g1 += int(n_g1)
            role_acc_g1 += int(r_g1)
            swapped_acc_g1 += int(s_g1)
            if r_g1 and not n_g1:
                role_only_g1 += 1
            if n_g1 and not r_g1:
                neutral_only_g1 += 1

            n_g1_h = _is_helper_dependent_pass(n_g1_rec)
            r_g1_h = _is_helper_dependent_pass(r_g1_rec)
            if r_g1_h and not n_g1_h:
                role_only_helper_g1 += 1
            if n_g1_h and not r_g1_h:
                neutral_only_helper_g1 += 1

            n_k4_rec = a["token_matched_neutral"]["matched_k4_diagnostic"]["selected"]
            r_k4_rec = a["accurate_role"]["matched_k4_diagnostic"]["selected"]
            n_k4 = bool(n_k4_rec.get("accepted_correct"))
            r_k4 = bool(r_k4_rec.get("accepted_correct"))
            if r_k4 and not n_k4:
                role_only_k4 += 1
            if n_k4 and not r_k4:
                neutral_only_k4 += 1

            n_k4_h = _is_helper_dependent_pass(n_k4_rec)
            r_k4_h = _is_helper_dependent_pass(r_k4_rec)
            if r_k4_h and not n_k4_h:
                role_only_helper_k4 += 1
            if n_k4_h and not r_k4_h:
                neutral_only_helper_k4 += 1

    net_g1 = role_only_g1 - neutral_only_g1
    net_k4 = role_only_k4 - neutral_only_k4
    if not probe_g1_helper and not probe_k4_helper:
        gate_verdict = "stopped_call_emission_probe_failed"
    elif net_g1 <= 0 and net_k4 <= 0:
        gate_verdict = "stopped_accurate_role_did_not_help"
    else:
        gate_verdict = "informative_proceed_to_p1b_review"

    return {
        "probe_greedy_k1_accepted": probe_g1_acc,
        "probe_greedy_k1_helper_verified": probe_g1_helper,
        "probe_matched_k4_accepted": probe_k4_acc,
        "probe_matched_k4_helper_verified": probe_k4_helper,
        "crossed_variant_count": sum(len(f["variants"]) for f in crossed_fams),
        "neutral_accepted_k1": neutral_acc_g1,
        "accurate_role_accepted_k1": role_acc_g1,
        "swapped_role_accepted_k1": swapped_acc_g1,
        "role_only_wins_k1": role_only_g1,
        "neutral_only_wins_k1": neutral_only_g1,
        "net_role_minus_neutral_k1": net_g1,
        "role_only_wins_k4": role_only_k4,
        "neutral_only_wins_k4": neutral_only_k4,
        "net_role_minus_neutral_k4": net_k4,
        "role_only_helper_wins_k1": role_only_helper_g1,
        "neutral_only_helper_wins_k1": neutral_only_helper_g1,
        "role_only_helper_wins_k4": role_only_helper_k4,
        "neutral_only_helper_wins_k4": neutral_only_helper_k4,
        "verdict": gate_verdict,
    }


def _run_gpu_crossed_helper(args: argparse.Namespace) -> dict[str, Any]:
    import torch
    import train_v40_sft_cloud as sft_mod
    from huggingface_hub import HfApi, hf_hub_download
    from transformers import AutoModelForCausalLM, AutoTokenizer

    sft_mod._configure_ir_vocab(args.ir_vocab_version)
    t0 = time.perf_counter()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    manifold_bin = Path("/tmp/manifold")
    src_bin = sft_mod._resolve_manifold_bin(args.data_dir, args.native_bin_subdir)
    shutil.copy2(src_bin, manifold_bin)
    manifold_bin.chmod(0o755)
    if not args.disable_native_accel:
        sft_mod._maybe_install_vc_py_wheel(args.data_dir, bin_subdir=args.native_bin_subdir)

    pool = sft_mod._ManifoldPool(
        manifold_bin, n_mask=2, n_exec=4, prefer_native=not args.disable_native_accel
    )
    tracer_mc = ManifoldClient(binary=manifold_bin)

    try:
        tokenizer = AutoTokenizer.from_pretrained(args.backbone)
        tok_json_path = Path(
            hf_hub_download(
                repo_id=args.backbone, filename="tokenizer.json", token=os.environ.get("HF_TOKEN")
            )
        )
        tokenizer_sha256 = hashlib.sha256(tok_json_path.read_bytes()).hexdigest()

        specs = _build_crossed_helper_specs()
        fixture_matrix = _verify_crossed_fixtures_wasmtime(tracer_mc, specs, binary=manifold_bin)
        prompt_audit = validate_crossed_prompt_arms(
            specs,
            encode_fn=lambda txt: tokenizer.encode(txt, add_special_tokens=False),
            tokenizer_sha256=tokenizer_sha256,
            max_prompt_len=CROSSED_MAX_PROMPT_LEN,
        )

        # Also cross-check against our pure-Python QwenBpeTokenizer on the same tokenizer.json.
        from vectorcompiler.mlx_runtime import load_qwen_bpe_tokenizer

        py_tok = load_qwen_bpe_tokenizer(tok_json_path)
        py_audit = validate_crossed_prompt_arms(
            specs,
            encode_fn=py_tok.encode,
            tokenizer_sha256=py_tok.sha256,
            max_prompt_len=CROSSED_MAX_PROMPT_LEN,
        )
        for fam_id, f_vars in prompt_audit["families"].items():
            for vid, a_map in f_vars.items():
                for arm, rec in a_map.items():
                    py_len = py_audit["families"][fam_id][vid][arm]["token_count_pre_clip"]
                    if py_len != rec["token_count_pre_clip"]:
                        raise ValueError(
                            f"Tokenizer parity mismatch {fam_id}/{vid}/{arm}: "
                            f"hf={rec['token_count_pre_clip']} != mlx_py={py_len}"
                        )

        model = AutoModelForCausalLM.from_pretrained(
            args.backbone, dtype=torch.bfloat16, attn_implementation="sdpa"
        ).to(device)
        model.eval()
        for p in model.parameters():
            p.requires_grad_(False)

        head = sft_mod._DepthAwareNativeHead(
            model,
            layer_split=args.layer_split,
            rank=32,
            alpha=64.0,
            num_think=8,
            use_ckpt=False,
            device=device,
            act_dtype=torch.bfloat16,
        )
        ckpt_path = Path(
            hf_hub_download(
                repo_id=args.hf_model_repo,
                filename=args.hf_ckpt_path,
                revision=args.hf_model_revision or None,
                token=os.environ.get("HF_TOKEN"),
            )
        )
        head_sha256 = hashlib.sha256(ckpt_path.read_bytes()).hexdigest()
        if args.expected_head_sha256 and head_sha256 != args.expected_head_sha256:
            raise ValueError(
                f"Head SHA-256 mismatch: got {head_sha256}, expected {args.expected_head_sha256}"
            )
        head.load_mlx_compatible_safetensors(ckpt_path)
        head.eval()

        def _gen_cands_matched(
            task_dict: dict[str, Any], *, k: int, seed: int
        ) -> list[dict[str, Any] | None]:
            fmt_p = sft_mod._format_prompt_for_active_ir(task_dict)
            h_p = sft_mod._cache_hidden_states(model, tokenizer, [fmt_p], args.layer_split, device)[
                0
            ]
            return _sample_k_candidates_gpu(
                head,
                h_p.unsqueeze(0),
                sft_mod._row_sig_id(task_dict),
                task_dict,
                pool,
                vocab_names=sft_mod.ACTIVE_VOCAB_NAMES,
                max_seq_len=sft_mod.MAX_SEQ_LEN,
                k=k,
                seed=seed,
            )

        family_results: list[dict[str, Any]] = []
        for f_idx, sp in enumerate(specs):
            fam_id = str(sp["family_id"])
            role = str(sp["fixture_role"])
            flat_g_acc = False
            flat_bo4_acc = False
            flat_summary: dict[str, Any] | None = None
            if sp["flat_task"] is not None:
                f_cands = _gen_cands_matched(sp["flat_task"], k=4, seed=2000 + f_idx * 31)
                f_scored = []
                for cm in f_cands:
                    if not isinstance(cm, dict):
                        f_scored.append((False, 0, False, False))
                        continue
                    fp_ok, fp_cnt, fp_s = _eval_guarded_cases(tracer_mc, cm, sp["public_cases"])
                    fh_ok, _, fh_s = _eval_guarded_cases(tracer_mc, cm, sp["hidden_cases"])
                    f_scored.append((fp_ok and fp_s, fp_cnt, fh_ok and fh_s, fp_s and fh_s))
                flat_g_acc = bool(f_scored[0][0] and f_scored[0][2])
                best_f_idx = max(
                    range(len(f_scored)), key=lambda i: (int(f_scored[i][0]), int(f_scored[i][1]))
                )
                flat_bo4_acc = bool(f_scored[best_f_idx][0] and f_scored[best_f_idx][2])
                flat_summary = {
                    "greedy_k1": {
                        "public_passed": bool(f_scored[0][0]),
                        "hidden_passed": bool(f_scored[0][2]),
                        "accepted_correct": flat_g_acc,
                        "sentinels_intact": bool(f_scored[0][3]),
                    },
                    "matched_k4": {
                        "public_passed": bool(f_scored[best_f_idx][0]),
                        "hidden_passed": bool(f_scored[best_f_idx][2]),
                        "accepted_correct": flat_bo4_acc,
                        "sentinels_intact": bool(f_scored[best_f_idx][3]),
                    },
                }

            var_results: dict[str, Any] = {}
            for v_idx, var in enumerate(sp["variants"]):
                vid = str(var["variant_id"])
                arm_out: dict[str, Any] = {}
                for arm in var["arms"]:
                    task = _format_crossed_arm_task(sp, var, arm)
                    seed_arm = 3000 + f_idx * 101 + v_idx * 17
                    cands_4 = _gen_cands_matched(task, k=4, seed=seed_arm)
                    # Primary: greedy k=1 (index 0); Secondary: matched k=4 (same seed, zero retries).
                    scored_all = [
                        _score_crossed_candidate(
                            tracer_mc, sp, var, cm, flat_baseline_accepted=flat_g_acc
                        )
                        for cm in cands_4
                    ]
                    g_rec = scored_all[0]
                    best_k4_idx, k4_rec = _select_best_crossed_scored(scored_all)
                    k4_rec = dict(k4_rec)
                    k4_rec["selected_index"] = best_k4_idx
                    k4_rec["incremental_composition_win"] = bool(
                        k4_rec["accepted_correct"]
                        and k4_rec["helper_execution_status"]
                        in ("executed_all_cases", "executed_some_cases")
                        and k4_rec["output_sensitivity"] == "output_sensitive"
                        and not flat_bo4_acc
                    )
                    cand_cats = [r["category"] for r in scored_all]
                    any_called_k4 = any(r["calls_helper0"] for r in scored_all)
                    any_accepted_k4 = any(r["accepted_correct"] for r in scored_all)
                    arm_out[arm] = {
                        "dev_only_negative_control": arm == "swapped_role",
                        "seed": seed_arm,
                        "prompt_meta": prompt_audit["families"][fam_id][vid][arm],
                        "greedy_k1": g_rec,
                        "matched_k4_diagnostic": {
                            "selected": k4_rec,
                            "per_candidate_categories": cand_cats,
                            "per_candidate_calls_helper0": [r["calls_helper0"] for r in scored_all],
                            "per_candidate_accepted": [r["accepted_correct"] for r in scored_all],
                            "per_candidate_wrong_binding": [r["wrong_binding"] for r in scored_all],
                            "any_called_helper0_in_k4": any_called_k4,
                            "any_accepted_in_k4": any_accepted_k4,
                            "called_but_ranked_out": bool(
                                any_called_k4 and not k4_rec["calls_helper0"]
                            ),
                            "accepted_but_ranked_out": bool(
                                any_accepted_k4 and not k4_rec["accepted_correct"]
                            ),
                        },
                    }
                    print(
                        f"  [crossed] {fam_id}/{vid}/{arm}: "
                        f"g1={g_rec['category']}(call={g_rec['calls_helper0']},acc={g_rec['accepted_correct']}) "
                        f"k4={k4_rec['category']}(any_call={any_called_k4},any_acc={any_accepted_k4})",
                        flush=True,
                    )
                var_results[vid] = {
                    "requested_behavior": sp["requested_behavior"],
                    "established_properties": list(var["established_properties"]),
                    "observed_public_examples": None,
                    "arms": arm_out,
                }
            family_results.append(
                {
                    "family_id": fam_id,
                    "fixture_role": role,
                    "flat_baseline": flat_summary,
                    "variants": var_results,
                }
            )

        # Evaluate Hard Stop Gate 1A objectively from the data.
        gate_1a_summary = compute_gate_1a_summary(family_results)
        checkpoint_label = (
            "qwen3_4b_v92_v5_ir172" if head_sha256 == DEFAULT_CROSSED_HEAD_SHA256 else "custom"
        )

        result: dict[str, Any] = {
            "protocol_version": "research_v1",
            "evaluation": "issue23_p1a_crossed_helper_isolation",
            "provenance": {
                "backbone": args.backbone,
                "hf_model_repo": args.hf_model_repo,
                "hf_model_revision": args.hf_model_revision,
                "checkpoint_path": args.hf_ckpt_path,
                "checkpoint_label": checkpoint_label,
                "head_sha256": head_sha256,
                "tokenizer_sha256": tokenizer_sha256,
                "mlx_py_tokenizer_parity_verified": True,
                "layer_split": args.layer_split,
                "ir_vocab_version": sft_mod.ACTIVE_IR_VOCAB_VERSION,
                "vocab_size": sft_mod.ACTIVE_VOCAB_SIZE,
                "prompt_format_version": "sig_header_v2",
                "max_prompt_len": CROSSED_MAX_PROMPT_LEN,
                "decode_settings": {
                    "primary": "greedy_k1",
                    "secondary_diagnostic": "matched_k4_same_seed_no_retries",
                },
            },
            "fixture_verification": fixture_matrix,
            "prompt_audit": prompt_audit,
            "families": family_results,
            "gate_1a_summary": gate_1a_summary,
            "wall_seconds": round(time.perf_counter() - t0, 2),
        }
        out_path = Path("/tmp") / Path(args.hf_results_path).name
        out_path.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
        token_u = os.environ.get("HF_TOKEN")
        if token_u and args.hf_results_repo and args.hf_results_path:
            HfApi(token=token_u).upload_file(
                path_or_fileobj=str(out_path),
                path_in_repo=args.hf_results_path,
                repo_id=args.hf_results_repo,
                repo_type="dataset",
                commit_message="feat(issue-23): P1A crossed-helper isolation frozen 4B results",
            )
            print(
                f"  [results-upload] -> {args.hf_results_repo}/{args.hf_results_path}", flush=True
            )
        return result
    finally:
        tracer_mc.close()
        pool.close()


def _run_self_test(binary: Path | None = None) -> None:
    suite_path = REPO_ROOT / "benchmarks" / "algo_bench_v1" / "suite.json"
    tasks, fam_to_split = _select_pilot_dev_tasks(suite_path)
    assert len(tasks) == 12
    assert all(fam_to_split[str(t["family"])] == "development" for t in tasks)
    specs = _build_p11_pilot_specs()
    assert len(specs) == 2
    with ManifoldClient(binary=binary) as mc:
        for sp in specs:
            p0, obs = _observe_upstream_public(
                mc, sp["trusted_upstream"], sp["stage0_public_cases"]
            )
            assert p0 == len(sp["stage0_public_cases"])
            assert len(obs) == 2
            pkt = StageConditioningPacket(
                upstream_stage_name="helper0",
                upstream_semantic_id=compute_ir_sha256(sp["trusted_upstream"])[:16],
                param_types=tuple(sp["stage0_task"]["param_types"]),
                result_type=str(sp["stage0_task"]["result_type"]),
                effect_class="mem_read" if sp["stage0_task"]["has_memory"] else "pure",
                guaranteed_properties=sp["guaranteed_properties"],
                observed_public_examples=obs,
            )
            neutral = build_neutral_length_matched_packet(pkt)
            assert (
                abs(len(neutral.render_prompt_fragment()) - len(pkt.render_prompt_fragment())) <= 1
            )
    print(
        f"eval_p1_frozen_pilot_cloud self-test PASSED (dev_tasks={len(tasks)}, p11_families={len(specs)})."
    )


def _run_gpu_pilot(args: argparse.Namespace) -> dict[str, Any]:
    import torch
    import train_v40_sft_cloud as sft_mod
    from huggingface_hub import HfApi, hf_hub_download
    from transformers import AutoModelForCausalLM, AutoTokenizer

    sft_mod._configure_ir_vocab(args.ir_vocab_version)
    t0 = time.perf_counter()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    manifold_bin = Path("/tmp/manifold")
    src_bin = sft_mod._resolve_manifold_bin(args.data_dir, args.native_bin_subdir)
    shutil.copy2(src_bin, manifold_bin)
    manifold_bin.chmod(0o755)
    if not args.disable_native_accel:
        sft_mod._maybe_install_vc_py_wheel(args.data_dir, bin_subdir=args.native_bin_subdir)

    pool = sft_mod._ManifoldPool(
        manifold_bin, n_mask=2, n_exec=4, prefer_native=not args.disable_native_accel
    )
    tracer_mc = ManifoldClient(binary=manifold_bin)

    try:
        tokenizer = AutoTokenizer.from_pretrained(args.backbone)
        model = AutoModelForCausalLM.from_pretrained(
            args.backbone, dtype=torch.bfloat16, attn_implementation="sdpa"
        ).to(device)
        model.eval()
        for p in model.parameters():
            p.requires_grad_(False)

        head = sft_mod._DepthAwareNativeHead(
            model,
            layer_split=args.layer_split,
            rank=32,
            alpha=64.0,
            num_think=8,
            use_ckpt=False,
            device=device,
            act_dtype=torch.bfloat16,
        )
        ckpt_path = Path(
            hf_hub_download(
                repo_id=args.hf_model_repo,
                filename=args.hf_ckpt_path,
                token=os.environ.get("HF_TOKEN"),
            )
        )
        head.load_mlx_compatible_safetensors(ckpt_path)
        head.eval()

        # =====================================================================
        # PART A: Capped 12-task development-split real intermediate-trace pilot
        # =====================================================================
        suite_path = REPO_ROOT / "benchmarks" / "algo_bench_v1" / "suite.json"
        dev_tasks, fam_to_split = _select_pilot_dev_tasks(suite_path)
        fmt_prompts = [sft_mod._format_prompt_for_active_ir(t) for t in dev_tasks]
        h_list = sft_mod._cache_hidden_states(
            model, tokenizer, fmt_prompts, args.layer_split, device
        )

        def _eval_pub(mod: dict[str, Any] | None, cases: Any) -> dict[str, Any]:
            return _eval_cases_pool(pool, mod, list(cases))

        def _eval_hid(mod: dict[str, Any] | None, cases: Any) -> bool:
            return bool(pool.eval_cases_detailed(mod, list(cases)).get("all_passed", False))

        arm_pub: dict[str, dict[str, bool]] = {a: {} for a in ARM_NAMES}
        arm_hid: dict[str, dict[str, bool]] = {a: {} for a in ARM_NAMES}
        arm_edits: dict[str, int] = defaultdict(int)
        arm_rep_pub: dict[str, int] = defaultdict(int)
        arm_wa: dict[str, int] = defaultdict(int)
        arm_funnel: dict[str, dict[str, Any]] = {
            a: {
                "eligible": 0,
                "attempted": 0,
                "captured": 0,
                "fidelity_passed": 0,
                "aligned": 0,
                "ranking_changed": 0,
                "edit_attempted": 0,
                "public_pass": 0,
                "hidden_score": 0,
                "trace_calls": 0,
                "verifier_calls": 0,
                "peak_trace_bytes": 0,
                "skip_reasons": defaultdict(int),
            }
            for a in ARM_NAMES
        }
        all_task_records: list[dict[str, Any]] = []

        for idx, task in enumerate(dev_tasks):
            tid = str(task["id"])
            pub_cases = list(task.get("public_cases") or [])
            scored_12: list[tuple[dict[str, Any] | None, dict[str, Any]]] = []

            def _rec(
                mod: dict[str, Any] | None,
                _pub: list[dict[str, Any]] = pub_cases,
                _sc: list[tuple[dict[str, Any] | None, dict[str, Any]]] = scored_12,
            ) -> bool:
                ev = _eval_pub(mod, _pub)
                _sc.append((mod, ev))
                return bool(ev["all_passed"])

            _sample_k_candidates_gpu(
                head,
                h_list[idx].unsqueeze(0),
                sft_mod._row_sig_id(task),
                task,
                pool,
                vocab_names=sft_mod.ACTIVE_VOCAB_NAMES,
                max_seq_len=sft_mod.MAX_SEQ_LEN,
                k=12,
                seed=44 + idx * 17,
                stop_fn=_rec,
            )
            t_rec = evaluate_p1a_task_arms(
                task,
                scored_12,
                _eval_pub,
                _eval_hid,
                fam_to_split=fam_to_split,
                mc=tracer_mc,
                allow_structural_edits=True,
            )
            all_task_records.append(t_rec)

            for a_name in ARM_NAMES:
                pub_ok = bool(t_rec["public_status"][a_name])
                hid_ok = bool(t_rec["hidden_status"][a_name])
                arm_pub[a_name][tid] = pub_ok
                arm_hid[a_name][tid] = hid_ok
                if pub_ok and not hid_ok:
                    arm_wa[a_name] += 1
                af = arm_funnel[a_name]
                if pub_ok:
                    af["public_pass"] += 1
                if hid_ok:
                    af["hidden_score"] += 1
                if a_name in t_rec["arm_results"]:
                    ar = t_rec["arm_results"][a_name]
                    arm_edits[a_name] += int(ar["edits_tried"])
                    base_ref = "flat_bo12" if a_name == "bo12_plus_6_trace" else "flat_bo8"
                    if pub_ok and not t_rec["public_status"][base_ref]:
                        arm_rep_pub[a_name] += 1
                    fn = ar["funnel"]
                    for bk in (
                        "eligible",
                        "attempted",
                        "captured",
                        "fidelity_passed",
                        "aligned",
                        "ranking_changed",
                        "edit_attempted",
                    ):
                        if fn.get(bk):
                            af[bk] += 1
                    af["trace_calls"] += int(fn.get("trace_calls", 0))
                    af["verifier_calls"] += int(fn.get("verifier_calls", 0))
                    af["peak_trace_bytes"] = max(
                        af["peak_trace_bytes"], int(fn.get("peak_trace_bytes", 0))
                    )
                    sr = str(fn.get("skip_reason") or "")
                    if sr:
                        af["skip_reasons"][sr] += 1

            print(
                f"  [partA] {idx + 1}/{len(dev_tasks)} {tid}: "
                f"bo12={t_rec['hidden_status']['flat_bo12']} "
                f"fc4={t_rec['hidden_status']['equal_budget_bo8_plus_4_failure_class']} "
                f"tr4={t_rec['hidden_status']['equal_budget_bo8_plus_4_trace']} "
                f"tr4_fid={t_rec['arm_results']['equal_budget_bo8_plus_4_trace']['funnel']['fidelity_passed']} "
                f"tr4_rank_chg={t_rec['arm_results']['equal_budget_bo8_plus_4_trace']['funnel']['ranking_changed']}",
                flush=True,
            )

        part_a_summary: dict[str, Any] = {}
        for a_name in ARM_NAMES:
            af = dict(arm_funnel[a_name])
            af["skip_reasons"] = dict(sorted(af["skip_reasons"].items()))
            part_a_summary[a_name] = {
                "total": len(dev_tasks),
                "public_solved": sum(arm_pub[a_name].values()),
                "hidden_solved": sum(arm_hid[a_name].values()),
                "new_wrong_accepts": arm_wa[a_name],
                "total_edits_tried": arm_edits[a_name],
                "public_repairs_succeeded": arm_rep_pub[a_name],
                "funnel": af,
                "paired_vs_flat_bo12": _paired_vs(arm_hid[a_name], arm_hid["flat_bo12"]),
                "paired_vs_flat_bo8": _paired_vs(arm_hid[a_name], arm_hid["flat_bo8"]),
            }

        # =====================================================================
        # PART B: Capped frozen 4B v9.2 P1.1 stage-conditioned vertical slice
        # =====================================================================
        p11_specs = _build_p11_pilot_specs()
        p11_results: list[dict[str, Any]] = []

        def _gen_cands(task_dict: dict[str, Any], k: int, seed: int) -> list[dict[str, Any] | None]:
            p_fmt = sft_mod._format_prompt_for_active_ir(task_dict)
            h_s = sft_mod._cache_hidden_states(model, tokenizer, [p_fmt], args.layer_split, device)[
                0
            ]
            return _sample_k_candidates_gpu(
                head,
                h_s.unsqueeze(0),
                sft_mod._row_sig_id(task_dict),
                task_dict,
                pool,
                vocab_names=sft_mod.ACTIVE_VOCAB_NAMES,
                max_seq_len=sft_mod.MAX_SEQ_LEN,
                k=k,
                seed=seed,
            )

        for f_idx, sp in enumerate(p11_specs):
            pub_cases = sp["public_cases"]
            hid_cases = sp["hidden_cases"]

            # 1. Flat controls (`flat_greedy` k=1, `flat_bo12` k=12).
            flat_12 = _gen_cands(sp["flat_task"], k=12, seed=900 + f_idx * 31)
            flat_g_pub, _, flat_g_sent = (
                _eval_guarded_cases(tracer_mc, flat_12[0], pub_cases)
                if isinstance(flat_12[0], dict)
                else (False, 0, True)
            )
            flat_g_hid, _, _ = (
                _eval_guarded_cases(tracer_mc, flat_12[0], hid_cases)
                if isinstance(flat_12[0], dict)
                else (False, 0, True)
            )
            best_f12 = flat_12[0]
            best_f12_sc = -1
            for cm in flat_12:
                if not isinstance(cm, dict):
                    continue
                _ok, _p, _s = _eval_guarded_cases(tracer_mc, cm, pub_cases)
                if _p > best_f12_sc:
                    best_f12_sc = _p
                    best_f12 = cm
            f12_pub, _, f12_sent = (
                _eval_guarded_cases(tracer_mc, best_f12, pub_cases)
                if isinstance(best_f12, dict)
                else (False, 0, True)
            )
            f12_hid, _, _ = (
                _eval_guarded_cases(tracer_mc, best_f12, hid_cases)
                if isinstance(best_f12, dict)
                else (False, 0, True)
            )

            # 2. Construct stage-0 upstream beam (k=4, keep best public candidate held FIXED!).
            s0_cands = _gen_cands(sp["stage0_task"], k=4, seed=950 + f_idx * 31)
            s0_scored: list[tuple[int, dict[str, Any], tuple[dict[str, Any], ...]]] = []
            for cm in s0_cands:
                if not isinstance(cm, dict):
                    continue
                p0, obs0 = _observe_upstream_public(tracer_mc, cm, sp["stage0_public_cases"])
                s0_scored.append((p0, cm, obs0))
            s0_scored.sort(key=lambda x: x[0], reverse=True)
            pred_up_pass, pred_up_ir, pred_up_obs = (
                s0_scored[0] if s0_scored else (0, sp["trusted_upstream"], ())
            )
            pred_up_valid = bool(s0_scored)

            def _eval_downstream_variants(
                spec_item: dict[str, Any],
                upstream_ir: dict[str, Any],
                obs_ex: tuple[dict[str, Any], ...],
                *,
                upstream_cands_charged: int,
                seed_base: int,
            ) -> dict[str, Any]:
                s_pub = spec_item["public_cases"]
                s_hid = spec_item["hidden_cases"]
                h_fn = copy.deepcopy(upstream_ir["func"])
                pkt_beh = StageConditioningPacket(
                    upstream_stage_name="helper0",
                    upstream_semantic_id=compute_ir_sha256(upstream_ir)[:16],
                    param_types=tuple(h_fn["sig"]["params"]),
                    result_type=str(h_fn["sig"]["results"][0]),
                    effect_class="mem_read" if spec_item["stage0_task"]["has_memory"] else "pure",
                    guaranteed_properties=spec_item["guaranteed_properties"],
                    observed_public_examples=obs_ex,
                )
                pkt_neu = build_neutral_length_matched_packet(pkt_beh)
                variants = {
                    "fixed_plan_sigs_only": ("", 4),
                    "fixed_plan_neutral_length_matched": (pkt_neu.render_prompt_fragment(), 4),
                    "fixed_plan_checked_behavior": (pkt_beh.render_prompt_fragment(), 4),
                }
                v_out: dict[str, Any] = {}
                for vname, (extra_ctx, k_down) in variants.items():
                    prompt_s = (
                        f"{spec_item['stage1_base_prompt']} Context: {extra_ctx}"
                        if extra_ctx
                        else spec_item["stage1_base_prompt"]
                    )
                    s1_task = {
                        "prompt": prompt_s,
                        "param_types": spec_item["stage1_param_types"],
                        "result_type": "i32",
                        "locals": spec_item["stage1_locals"],
                        "has_memory": spec_item["stage1_has_memory"],
                        "memory_pages": 1,
                        "helpers": [h_fn],
                        "imports": [],
                    }
                    k_eff = min(k_down, max(1, 12 - upstream_cands_charged))
                    d_cands = _gen_cands(s1_task, k=k_eff, seed=seed_base)
                    best_linked: dict[str, Any] | None = None
                    best_p_cnt = -1
                    best_p_ok = False
                    best_sent = True
                    for d_ir in d_cands:
                        if not isinstance(d_ir, dict):
                            continue
                        linked = _link_helper_root(upstream_ir, d_ir, memory_pages=1)
                        p_ok, p_cnt, p_sent = _eval_guarded_cases(tracer_mc, linked, s_pub)
                        if p_cnt > best_p_cnt or (p_ok and not best_p_ok):
                            best_p_cnt = p_cnt
                            best_p_ok = p_ok
                            best_sent = p_sent
                            best_linked = linked
                    recoveries = 0
                    extra_cands = 0
                    if (
                        vname == "fixed_plan_checked_behavior"
                        and not best_p_ok
                        and (upstream_cands_charged + k_eff + 4) <= 12
                    ):
                        recoveries = 1
                        extra_cands = 4
                        rec_cands = _gen_cands(s1_task, k=4, seed=seed_base + 77)
                        for d_ir in rec_cands:
                            if not isinstance(d_ir, dict):
                                continue
                            linked = _link_helper_root(upstream_ir, d_ir, memory_pages=1)
                            p_ok, p_cnt, p_sent = _eval_guarded_cases(tracer_mc, linked, s_pub)
                            if p_cnt > best_p_cnt or (p_ok and not best_p_ok):
                                best_p_cnt = p_cnt
                                best_p_ok = p_ok
                                best_sent = p_sent
                                best_linked = linked

                    hid_ok = False
                    hid_sent = True
                    exec_info: dict[str, Any] = {
                        "execution_status": "not_executed",
                        "output_sensitivity": "not_tested",
                    }
                    if best_linked is not None:
                        hid_ok, _, hid_sent = _eval_guarded_cases(tracer_mc, best_linked, s_hid)
                        exec_info = inspect_helper_execution(
                            tracer_mc,
                            best_linked,
                            s_pub,
                            helper_func_index=0,
                            fuel=50_000,
                            check_output_sensitivity=True,
                            require_orig_pass=False,
                        )
                    v_out[vname] = {
                        "candidates_charged": upstream_cands_charged + k_eff + extra_cands,
                        "recoveries_used": recoveries,
                        "added_context_chars": len(extra_ctx),
                        "public_passed": best_p_ok,
                        "public_passed_count": max(0, best_p_cnt),
                        "public_total": len(s_pub),
                        "hidden_passed": hid_ok,
                        "sentinels_intact": bool(best_sent and hid_sent),
                        "helper_execution_status": exec_info.get("execution_status"),
                        "output_sensitivity": exec_info.get("output_sensitivity"),
                        "genuine_composition_win": bool(
                            hid_ok
                            and exec_info.get("execution_status")
                            in ("executed_all_cases", "executed_some_cases")
                            and exec_info.get("output_sensitivity") == "output_sensitive"
                        ),
                    }
                return v_out

            deployable_arms = _eval_downstream_variants(
                sp,
                pred_up_ir,
                pred_up_obs,
                upstream_cands_charged=4,
                seed_base=1100 + f_idx * 41,
            )
            _t0_p, t0_obs = _observe_upstream_public(
                tracer_mc, sp["trusted_upstream"], sp["stage0_public_cases"]
            )
            diag_trusted_up = _eval_downstream_variants(
                sp,
                sp["trusted_upstream"],
                t0_obs,
                upstream_cands_charged=0,
                seed_base=1300 + f_idx * 41,
            )
            p11_results.append(
                {
                    "family_id": sp["family_id"],
                    "flat_greedy": {
                        "candidates_charged": 1,
                        "public_passed": flat_g_pub,
                        "hidden_passed": flat_g_hid,
                        "sentinels_intact": flat_g_sent,
                    },
                    "flat_bo12": {
                        "candidates_charged": 12,
                        "public_passed": f12_pub,
                        "hidden_passed": f12_hid,
                        "sentinels_intact": f12_sent,
                    },
                    "stage0_predicted_valid": pred_up_valid,
                    "stage0_predicted_public_passed": pred_up_pass,
                    "stage0_public_total": len(sp["stage0_public_cases"]),
                    "deployable_arms": deployable_arms,
                    "diagnostic_only_trusted_upstream_arms": diag_trusted_up,
                }
            )
            print(
                f"  [partB] {sp['family_id']}: flat_bo12={f12_hid} "
                f"s0={pred_up_pass}/{len(sp['stage0_public_cases'])} "
                f"beh={deployable_arms['fixed_plan_checked_behavior']['hidden_passed']} "
                f"diag_trusted_beh={diag_trusted_up['fixed_plan_checked_behavior']['hidden_passed']}",
                flush=True,
            )

        result: dict[str, Any] = {
            "protocol_version": "research_v1",
            "evaluation": "issue23_p1_frozen_4b_v92_capped_pilot",
            "backbone": args.backbone,
            "layer_split": args.layer_split,
            "checkpoint_path": args.hf_ckpt_path,
            "ir_vocab_version": sft_mod.ACTIVE_IR_VOCAB_VERSION,
            "vocab_size": sft_mod.ACTIVE_VOCAB_SIZE,
            "pilot_cap": {**FROZEN_PILOT_CAP, "launched": True},
            "part_a_dev12_trace_repair": {
                "split": "development",
                "task_ids": list(PILOT_DEV_TASK_IDS),
                "trace_enabled": True,
                "allow_structural_edits": True,
                "summary": part_a_summary,
                "all_task_records": all_task_records,
            },
            "part_b_p11_stage_conditioned": {
                "families": p11_results,
            },
            "wall_seconds": round(time.perf_counter() - t0, 2),
        }
        out_path = Path("/tmp") / Path(args.hf_results_path).name
        out_path.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
        token_u = os.environ.get("HF_TOKEN")
        if token_u and args.hf_results_repo and args.hf_results_path:
            HfApi(token=token_u).upload_file(
                path_or_fileobj=str(out_path),
                path_in_repo=args.hf_results_path,
                repo_id=args.hf_results_repo,
                repo_type="dataset",
                commit_message="feat(issue-23): capped frozen 4B v9.2 trace-repair + P1.1 pilot results",
            )
            print(
                f"  [results-upload] -> {args.hf_results_repo}/{args.hf_results_path}", flush=True
            )
        return result
    finally:
        tracer_mc.close()
        pool.close()


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--mode",
        choices=["legacy_pilot", "crossed_helper"],
        default="legacy_pilot",
    )
    parser.add_argument("--backbone", default="Qwen/Qwen3-4B")
    parser.add_argument("--layer-split", type=int, default=18)
    parser.add_argument("--ir-vocab-version", choices=["v4", "v5"], default="v5")
    parser.add_argument("--hf-model-repo", default="swolf616/vectorcompiler-v13")
    parser.add_argument("--hf-model-revision", default="")
    parser.add_argument("--hf-ckpt-path", default="qwen3_4b_v92_v5_sft.safetensors")
    parser.add_argument("--expected-head-sha256", default="")
    parser.add_argument("--hf-results-repo", default="swolf616/vectorcompiler-data-v13")
    parser.add_argument(
        "--hf-results-path", default="research_v1/p1_frozen_4b_v92_capped_pilot_results.json"
    )
    parser.add_argument("--data-dir", type=Path, default=Path("/vcdata"))
    parser.add_argument("--native-bin-subdir", default="bin_v90")
    parser.add_argument("--disable-native-accel", action="store_true")
    parser.add_argument("--self-test", action="store_true")
    parser.add_argument("--self-test-first", action="store_true")
    args = parser.parse_args()

    bin_path = _prepare_optional_manifold_bin(args.data_dir, args.native_bin_subdir)
    if args.mode == "crossed_helper":
        if args.hf_model_repo == "swolf616/vectorcompiler-v13":
            args.hf_model_repo = DEFAULT_CROSSED_MODEL_REPO
        if not args.hf_model_revision:
            args.hf_model_revision = DEFAULT_CROSSED_MODEL_REVISION
        if args.hf_ckpt_path == "qwen3_4b_v92_v5_sft.safetensors":
            args.hf_ckpt_path = DEFAULT_CROSSED_CKPT_PATH
        if not args.expected_head_sha256:
            args.expected_head_sha256 = DEFAULT_CROSSED_HEAD_SHA256
        if args.hf_results_path == "research_v1/p1_frozen_4b_v92_capped_pilot_results.json":
            args.hf_results_path = "research_v1/p1_crossed_helper_4b_v92_results.json"
        if args.self_test:
            _run_crossed_self_test(binary=bin_path)
            return 0
        if args.self_test_first:
            _run_crossed_self_test(binary=bin_path)
        _run_gpu_crossed_helper(args)
        return 0

    if args.self_test:
        _run_self_test(binary=bin_path)
        return 0
    if args.self_test_first:
        _run_self_test(binary=bin_path)
    _run_gpu_pilot(args)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
