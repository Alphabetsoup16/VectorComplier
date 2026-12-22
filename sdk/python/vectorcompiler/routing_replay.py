"""Offline routing policy replay and group-split conformal calibration (Issue #23 Phase 4).

Pure-stdlib module evaluating deployable pre-decision routing policies strictly offline
over committed `eval_296` result JSONs joined with `benchmarks/algo_bench_v1/suite.json`
and `benchmarks/results/calibrated_closed_loop_v41_results.json`.

Guarantees:
- Strict anti-leakage guard: `extract_pre_decision_features` rejects forbidden keys
  (`id`, `task_id`, `family`, `ids`, `ref_len`, `is_long_gt_48`, `hidden_cases`,
  `solved`, `correct`).
- Escalation double-cost accounting: every escalated request pays BOTH the initial
  model's cost AND the escalated model's cost (and records latency honestly without
  substituting 0 for skipped latency measurements).
- Clear separation of `deployable` pre-decision policies vs `hindsight_ceiling_only`
  oracle unions (`deployable=False`).
- Group-split conformal evaluation reusing `SplitConformalGuard` from
  `vectorcompiler.conformal_guard`, explicitly flagging/abstaining on undersized groups
  (`n < min_group_n`).
"""

from __future__ import annotations

import json
import re
from collections import defaultdict
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from .conformal_guard import (
    ConformalCalibrationSample,
    ConformalFeatures,
    SplitConformalGuard,
)
from .prompt_conditioning import extract_prompt_literals

EVAL_296_RUN_FILES: tuple[tuple[str, str], ...] = (
    ("v81_4b_exp_a", "v81_4b_exp_a_control_results.json"),
    ("v81_4b_exp_b", "v81_4b_exp_b_repaired_results.json"),
    ("v81_4b_exp_c", "v81_4b_exp_c_selected_results.json"),
    ("v81_14b_exp_b", "v81_14b_exp_b_repaired_results.json"),
    ("v82_4b_targeted_sft", "v82_4b_targeted_sft_results.json"),
    ("v82_4b_none_deconfound", "v82_4b_none_deconfound_results.json"),
    ("v83_4b_clean_rloo", "v83_4b_clean_rloo_results.json"),
    ("v90_4b_v5_pilot_sft", "v90_4b_v5_pilot_sft_results.json"),
)
EVAL_296_EXTENDED_RUN_FILES: tuple[tuple[str, str], ...] = (
    *EVAL_296_RUN_FILES,
    ("v92_4b_v5_sft", "v92_4b_v5_sft_results.json"),
    ("v92_14b_v5_sft", "v92_14b_v5_sft_results.json"),
)

ALLOWED_PRE_DECISION_FEATURES: frozenset[str] = frozenset(
    {
        "has_memory",
        "num_params",
        "num_locals",
        "result_type",
        "prompt_len_chars",
        "prompt_literal_count",
        "has_imports",
        "has_helpers",
    }
)

FORBIDDEN_DECISION_KEYS: frozenset[str] = frozenset(
    {
        "id",
        "task_id",
        "family",
        "ids",
        "ref_len",
        "is_long_gt_48",
        "hidden_cases",
        "solved",
        "correct",
    }
)

_RAW_PRE_DECISION_FIELDS: tuple[str, ...] = (
    "memory_pages",
    "param_types",
    "locals",
    "result_type",
    "prompt",
    "imports",
    "helpers",
    "has_memory",
    "num_params",
    "num_locals",
    "prompt_len_chars",
    "prompt_literal_count",
    "has_imports",
    "has_helpers",
)

_LITERAL_RE = re.compile(r"-?\d+")
LEGACY_DIGIT_LITERAL_RE = _LITERAL_RE


def count_semantic_prompt_literals(prompt: str) -> int:
    """Count non-builtin numeric literals via shared `extract_prompt_literals` (Macro-IR v5)."""
    i32_lits, i64_lits = extract_prompt_literals(prompt)
    return len(i32_lits) + len(i64_lits)


@dataclass(frozen=True)
class HardwareProfile:
    """Measured runtime and relative cost profile keyed by execution environment."""

    device: str
    backend: str
    precision: str
    model_revision: str
    residency: str
    startup_ms: float | None = None
    prefill_p50_ms: float | None = None
    decode_p50_ms: float | None = None
    verify_p50_ms: float | None = None
    peak_vram_gb: float | None = None
    cost_per_call_usd: float = 0.0

    def key(self) -> tuple[str, str, str, str, str]:
        return (
            self.device,
            self.backend,
            self.precision,
            self.model_revision,
            self.residency,
        )

    def to_dict(self) -> dict[str, Any]:
        return {
            "key": {
                "device": self.device,
                "backend": self.backend,
                "precision": self.precision,
                "model_revision": self.model_revision,
                "residency": self.residency,
            },
            "startup_ms": self.startup_ms,
            "prefill_p50_ms": self.prefill_p50_ms,
            "decode_p50_ms": self.decode_p50_ms,
            "verify_p50_ms": self.verify_p50_ms,
            "peak_vram_gb": self.peak_vram_gb,
            "cost_per_call_usd": self.cost_per_call_usd,
        }


def sanitize_task_for_pre_decision(task: Mapping[str, Any]) -> dict[str, Any]:
    """Strip all identifying, reference, and outcome fields, keeping only raw pre-decision schema."""
    return {k: task[k] for k in _RAW_PRE_DECISION_FIELDS if k in task}


def extract_pre_decision_features(task: Mapping[str, Any]) -> dict[str, Any]:
    """Extract strictly observable pre-decision features; raise `ValueError` on forbidden keys."""
    forbidden_present = sorted(set(task.keys()) & FORBIDDEN_DECISION_KEYS)
    if forbidden_present:
        raise ValueError(
            f"Anti-leakage violation: forbidden key(s) passed to pre-decision extractor: "
            f"{forbidden_present}"
        )

    if "has_memory" in task:
        has_memory = bool(task["has_memory"])
    else:
        has_memory = bool(task.get("memory_pages"))

    if "num_params" in task:
        num_params = int(task["num_params"])
    else:
        params = task.get("param_types")
        num_params = (
            len(params) if isinstance(params, Sequence) and not isinstance(params, str) else 0
        )

    if "num_locals" in task:
        num_locals = int(task["num_locals"])
    else:
        locs = task.get("locals")
        num_locals = len(locs) if isinstance(locs, Sequence) and not isinstance(locs, str) else 0

    result_type = str(task.get("result_type") or "unknown")

    prompt_text = str(task.get("prompt") or "")
    if "prompt_len_chars" in task:
        prompt_len_chars = int(task["prompt_len_chars"])
    else:
        prompt_len_chars = len(prompt_text)

    if "prompt_literal_count" in task:
        prompt_literal_count = int(task["prompt_literal_count"])
    else:
        prompt_literal_count = len(_LITERAL_RE.findall(prompt_text))

    has_imports = bool(task["has_imports"]) if "has_imports" in task else bool(task.get("imports"))
    has_helpers = bool(task["has_helpers"]) if "has_helpers" in task else bool(task.get("helpers"))

    features = {
        "has_memory": has_memory,
        "num_params": num_params,
        "num_locals": num_locals,
        "result_type": result_type,
        "prompt_len_chars": prompt_len_chars,
        "prompt_literal_count": prompt_literal_count,
        "has_imports": has_imports,
        "has_helpers": has_helpers,
    }
    assert set(features.keys()) == ALLOWED_PRE_DECISION_FEATURES
    return features


def _coerce_binary(value: Any, *, run_name: str, task_id: str) -> int:
    if isinstance(value, bool):
        return int(value)
    if isinstance(value, int) and value in (0, 1):
        return value
    raise ValueError(f"non-binary outcome in {run_name!r} for {task_id!r}: {value!r}")


def load_eval_296_runs(
    results_dir: str | Path,
    *,
    include_v92: bool = False,
) -> tuple[dict[str, dict[str, int]], dict[str, dict[str, Any]]]:
    """Load committed `eval_296` outcome JSONs (frozen 8 by default, 10 with `include_v92=True`)."""
    base = Path(results_dir)
    outcomes: dict[str, dict[str, int]] = {}
    meta: dict[str, dict[str, Any]] = {}
    ref_ids: set[str] | None = None
    ref_run = ""
    run_files = EVAL_296_EXTENDED_RUN_FILES if include_v92 else EVAL_296_RUN_FILES

    for run_name, filename in run_files:
        path = base / filename
        data = json.loads(path.read_text(encoding="utf-8"))
        raw_out = data.get("task_outcomes", {}).get("eval_296_greedy")
        if not isinstance(raw_out, dict):
            raise ValueError(f"{path}: missing task_outcomes.eval_296_greedy")
        cur = {
            str(k): _coerce_binary(v, run_name=run_name, task_id=str(k)) for k, v in raw_out.items()
        }
        if len(cur) != 296:
            raise ValueError(f"{path}: expected 296 tasks, got {len(cur)}")
        cur_ids = set(cur.keys())
        if ref_ids is None:
            ref_ids = cur_ids
            ref_run = run_name
        elif cur_ids != ref_ids:
            raise ValueError(f"task ID mismatch between {ref_run!r} and {run_name!r}")
        outcomes[run_name] = cur
        lat = data.get("latency_ms_cuda") if isinstance(data.get("latency_ms_cuda"), dict) else {}
        meta[run_name] = {
            "filename": filename,
            "backbone": data.get("backbone"),
            "layer_split": data.get("layer_split"),
            "peak_vram_gb": data.get("peak_vram_gb"),
            "eval_seconds": data.get("eval_seconds"),
            "prefill_p50_ms": lat.get("prefill_p50"),
            "decode_p50_ms": lat.get("wasm_decode_p50"),
            "decode_p95_ms": lat.get("wasm_decode_p95"),
            "prefill_skipped": bool(lat.get("prefill_skipped", True)),
            "decode_skipped": bool(lat.get("decode_skipped", True)),
            "solved_296": sum(cur.values()),
        }
    return outcomes, meta


def build_default_hardware_profiles(
    run_meta: Mapping[str, Mapping[str, Any]],
) -> dict[str, HardwareProfile]:
    """Build hardware profiles using measured VRAM/decode timings from committed run JSONs.

    Cost units (`cost_per_call_usd`) are explicit proxy estimates (4B = $0.001/call,
    14B = $0.0035/call) reflecting ~3.5x parameter/FLOP ratio; they are NOT cloud invoices.
    """
    profiles: dict[str, HardwareProfile] = {}
    for run_name, info in run_meta.items():
        backbone = str(info.get("backbone") or "unknown")
        is_14b = "14B" in backbone
        decode_p50 = info.get("decode_p50_ms")
        prefill_p50 = info.get("prefill_p50_ms")
        peak_vram = info.get("peak_vram_gb")
        profiles[run_name] = HardwareProfile(
            device="cuda_single_gpu",
            backend="torch_eager_sdpa",
            precision="bf16_base_fp32_adapter",
            model_revision=run_name,
            residency="resident",
            startup_ms=None,
            prefill_p50_ms=float(prefill_p50) if prefill_p50 is not None else None,
            decode_p50_ms=float(decode_p50) if decode_p50 is not None else None,
            verify_p50_ms=None,
            peak_vram_gb=float(peak_vram) if peak_vram is not None else None,
            cost_per_call_usd=0.0035 if is_14b else 0.0010,
        )
    return profiles


def _score_route_policy(
    *,
    name: str,
    description: str,
    task_ids: Sequence[str],
    features_by_id: Mapping[str, Mapping[str, Any]],
    outcomes: Mapping[str, Mapping[str, int]],
    profiles: Mapping[str, HardwareProfile],
    baseline_model: str,
    choose_route_fn: Callable[[dict[str, Any]], tuple[str, ...]],
    policy_kind: str = "deployable_pre_decision_policy",
) -> dict[str, Any]:
    """Evaluate a deployable routing policy returning an ordered tuple of invoked models per task.

    `choose_route_fn(features)` returns e.g. `("v81_4b_exp_b",)` for a direct hit or
    `("v81_4b_exp_b", "v81_14b_exp_b")` when escalating — charging BOTH models' costs
    and latencies on escalation!
    """
    n = len(task_ids)
    solved = 0
    escalations = 0
    model_calls = 0
    total_cost = 0.0
    decode_sum = 0.0
    decode_complete = True
    max_vram: float | None = None
    route_counts: dict[str, int] = defaultdict(int)
    only_policy = 0
    only_baseline = 0
    both = 0
    neither = 0

    for tid in task_ids:
        feat = dict(features_by_id[tid])
        # Defensive anti-leakage check before handing features to the policy.
        bad = set(feat.keys()) - ALLOWED_PRE_DECISION_FEATURES
        if bad:
            raise ValueError(f"policy {name!r} received disallowed feature(s): {sorted(bad)}")
        chain = choose_route_fn(feat)
        if not chain:
            raise ValueError(f"policy {name!r} returned empty route chain")
        final_model = chain[-1]
        model_calls += len(chain)
        if len(chain) > 1:
            escalations += 1
        route_key = "->".join(chain)
        route_counts[route_key] += 1

        for model_name in chain:
            prof = profiles[model_name]
            total_cost += prof.cost_per_call_usd
            if prof.decode_p50_ms is None:
                decode_complete = False
            else:
                decode_sum += prof.decode_p50_ms
            if prof.peak_vram_gb is not None:
                max_vram = (
                    prof.peak_vram_gb if max_vram is None else max(max_vram, prof.peak_vram_gb)
                )

        p_ok = int(outcomes[final_model][tid])
        b_ok = int(outcomes[baseline_model][tid])
        solved += p_ok
        if p_ok and b_ok:
            both += 1
        elif p_ok and not b_ok:
            only_policy += 1
        elif not p_ok and b_ok:
            only_baseline += 1
        else:
            neither += 1

    baseline_solved = sum(int(outcomes[baseline_model][tid]) for tid in task_ids)
    return {
        "name": name,
        "description": description,
        "deployable": True,
        "kind": policy_kind,
        "total": n,
        "model_calls": model_calls,
        "solved": solved,
        "solve_rate": round(solved / n, 4) if n else 0.0,
        "delta_vs_baseline_solved": solved - baseline_solved,
        "escalations": escalations,
        "escalation_rate": round(escalations / n, 4) if n else 0.0,
        "route_counts": dict(sorted(route_counts.items())),
        "total_cost_usd": round(total_cost, 6),
        "avg_cost_usd": round(total_cost / n, 6) if n else 0.0,
        "cost_note": "proxy_unit_with_double_cost_on_escalation",
        "measured_decode_ms_total": round(decode_sum, 3) if decode_complete else None,
        "measured_decode_ms_avg": round(decode_sum / n, 3) if (decode_complete and n) else None,
        "decode_ms_complete": decode_complete,
        "peak_vram_gb_required": max_vram,
        "paired_vs_baseline": {
            "baseline_model": baseline_model,
            "only_policy": only_policy,
            "only_baseline": only_baseline,
            "both": both,
            "neither": neither,
        },
    }


def _score_post_inference_escalation_policy(
    *,
    name: str,
    description: str,
    task_ids: Sequence[str],
    outcomes: Mapping[str, Mapping[str, int]],
    profiles: Mapping[str, HardwareProfile],
    first_model: str,
    second_model: str,
    baseline_model: str = "v81_4b_exp_b",
) -> dict[str, Any]:
    """Offline post-inference escalation control (uses outcome=0 as verifier-failure proxy)."""
    n = len(task_ids)
    solved = 0
    escalations = 0
    model_calls = 0
    total_cost = 0.0
    only_policy = 0
    only_baseline = 0
    both = 0
    neither = 0
    for tid in task_ids:
        first_ok = int(outcomes[first_model][tid])
        total_cost += profiles[first_model].cost_per_call_usd
        model_calls += 1
        if first_ok:
            p_ok = 1
        else:
            escalations += 1
            model_calls += 1
            total_cost += profiles[second_model].cost_per_call_usd
            p_ok = int(outcomes[second_model][tid])
        b_ok = int(outcomes[baseline_model][tid])
        solved += p_ok
        if p_ok and b_ok:
            both += 1
        elif p_ok and not b_ok:
            only_policy += 1
        elif not p_ok and b_ok:
            only_baseline += 1
        else:
            neither += 1

    baseline_solved = sum(int(outcomes[baseline_model][tid]) for tid in task_ids)
    return {
        "name": name,
        "description": description,
        "deployable": False,
        "kind": "offline_post_inference_escalation_verifier_oracle",
        "caveat": (
            "Offline replay uses recorded outcome==0 as a proxy for a deployable verifier failure; "
            "requires live public-check gating before deployment."
        ),
        "first_model": first_model,
        "second_model": second_model,
        "total": n,
        "model_calls": model_calls,
        "solved": solved,
        "solve_rate": round(solved / n, 4) if n else 0.0,
        "delta_vs_baseline_solved": solved - baseline_solved,
        "escalations": escalations,
        "escalation_rate": round(escalations / n, 4) if n else 0.0,
        "total_cost_usd": round(total_cost, 6),
        "avg_cost_usd": round(total_cost / n, 6) if n else 0.0,
        "paired_vs_baseline": {
            "baseline_model": baseline_model,
            "only_policy": only_policy,
            "only_baseline": only_baseline,
            "both": both,
            "neither": neither,
        },
    }


def audit_literal_extraction_methods(
    suite_tasks: Sequence[Mapping[str, Any]],
    outcomes: Mapping[str, Mapping[str, int]],
    *,
    baseline_model: str = "v81_4b_exp_b",
    target_model: str = "v90_4b_v5_pilot_sft",
    threshold: int = 2,
) -> dict[str, Any]:
    """Compare legacy digit-regex literal counting vs semantic `extract_prompt_literals`."""
    legacy_routed = 0
    semantic_routed = 0
    legacy_solved = 0
    semantic_solved = 0
    changed_ids: list[str] = []
    changed_examples: list[dict[str, Any]] = []
    only_semantic = 0
    only_legacy = 0
    both = 0
    neither = 0
    total = 0

    for task in sorted(suite_tasks, key=lambda t: str(t.get("id") or t.get("task_id") or "")):
        tid = str(task.get("id") or task.get("task_id") or "")
        if not tid or tid not in outcomes[baseline_model]:
            continue
        total += 1
        prompt = str(task.get("prompt") or "")
        leg_cnt = len(LEGACY_DIGIT_LITERAL_RE.findall(prompt))
        i32_lits, i64_lits = extract_prompt_literals(prompt)
        sem_cnt = len(i32_lits) + len(i64_lits)
        leg_go = leg_cnt >= threshold
        sem_go = sem_cnt >= threshold
        legacy_routed += int(leg_go)
        semantic_routed += int(sem_go)
        leg_ok = int(outcomes[target_model if leg_go else baseline_model][tid])
        sem_ok = int(outcomes[target_model if sem_go else baseline_model][tid])
        legacy_solved += leg_ok
        semantic_solved += sem_ok
        if leg_ok and sem_ok:
            both += 1
        elif sem_ok and not leg_ok:
            only_semantic += 1
        elif leg_ok and not sem_ok:
            only_legacy += 1
        else:
            neither += 1
        if leg_go != sem_go:
            changed_ids.append(tid)
            if len(changed_examples) < 20:
                changed_examples.append(
                    {
                        "task_id": tid,
                        "legacy_digit_count": leg_cnt,
                        "semantic_literal_count": sem_cnt,
                        "legacy_routed_target": leg_go,
                        "semantic_routed_target": sem_go,
                        "extracted_i32_lits": list(i32_lits),
                        "extracted_i64_lits": list(i64_lits),
                        "legacy_ok": bool(leg_ok),
                        "semantic_ok": bool(sem_ok),
                    }
                )

    return {
        "total": total,
        "threshold": threshold,
        "baseline_model": baseline_model,
        "target_model": target_model,
        "legacy_routed_count": legacy_routed,
        "semantic_routed_count": semantic_routed,
        "changed_decision_count": len(changed_ids),
        "changed_task_ids": changed_ids,
        "legacy_direct_solved": legacy_solved,
        "semantic_direct_solved": semantic_solved,
        "paired_semantic_vs_legacy": {
            "only_semantic": only_semantic,
            "only_legacy": only_legacy,
            "both": both,
            "neither": neither,
        },
        "changed_examples": changed_examples,
    }


def evaluate_routing_policies(
    *,
    outcomes: Mapping[str, Mapping[str, int]],
    suite_tasks: Sequence[Mapping[str, Any]],
    profiles: Mapping[str, HardwareProfile],
    baseline_model: str = "v81_4b_exp_b",
) -> dict[str, Any]:
    """Compare deployable pre-decision policies against separately tagged hindsight ceilings."""
    all_296_ids = sorted(outcomes[baseline_model].keys())
    features_by_id: dict[str, dict[str, Any]] = {}
    algo_ids: list[str] = []

    for task in suite_tasks:
        tid = str(task.get("id") or task.get("task_id") or "")
        if tid and tid in outcomes[baseline_model]:
            sanitized = sanitize_task_for_pre_decision(task)
            features_by_id[tid] = extract_pre_decision_features(sanitized)
            algo_ids.append(tid)
    algo_ids.sort()

    def _fixed_4b_v81b(_feat: dict[str, Any]) -> tuple[str, ...]:
        return ("v81_4b_exp_b",)

    def _fixed_4b_v90_v5(_feat: dict[str, Any]) -> tuple[str, ...]:
        return ("v90_4b_v5_pilot_sft",)

    def _fixed_14b_v81b(_feat: dict[str, Any]) -> tuple[str, ...]:
        return ("v81_14b_exp_b",)

    def _escalate_mem_or_multi_param(feat: dict[str, Any]) -> tuple[str, ...]:
        if feat["has_memory"] or feat["num_params"] > 1:
            return ("v81_4b_exp_b", "v81_14b_exp_b")
        return ("v81_4b_exp_b",)

    def _escalate_literals_to_v90(feat: dict[str, Any]) -> tuple[str, ...]:
        if feat["prompt_literal_count"] >= 2:
            return ("v81_4b_exp_b", "v90_4b_v5_pilot_sft")
        return ("v81_4b_exp_b",)

    def _direct_literals_to_v90(feat: dict[str, Any]) -> tuple[str, ...]:
        if feat["prompt_literal_count"] >= 2:
            return ("v90_4b_v5_pilot_sft",)
        return ("v81_4b_exp_b",)

    def _direct_mem_or_multi_param_to_14b(feat: dict[str, Any]) -> tuple[str, ...]:
        if feat["has_memory"] or feat["num_params"] > 1:
            return ("v81_14b_exp_b",)
        return ("v81_4b_exp_b",)

    deployable_policies = [
        _score_route_policy(
            name="fixed_4b_v81b",
            description="Single-model baseline using v81_4b_exp_b.",
            task_ids=algo_ids,
            features_by_id=features_by_id,
            outcomes=outcomes,
            profiles=profiles,
            baseline_model=baseline_model,
            choose_route_fn=_fixed_4b_v81b,
        ),
        _score_route_policy(
            name="fixed_4b_v90_v5",
            description="Single-model policy using v90_4b_v5_pilot_sft.",
            task_ids=algo_ids,
            features_by_id=features_by_id,
            outcomes=outcomes,
            profiles=profiles,
            baseline_model=baseline_model,
            choose_route_fn=_fixed_4b_v90_v5,
        ),
        _score_route_policy(
            name="fixed_14b_v81b",
            description="Single-model policy using v81_14b_exp_b.",
            task_ids=algo_ids,
            features_by_id=features_by_id,
            outcomes=outcomes,
            profiles=profiles,
            baseline_model=baseline_model,
            choose_route_fn=_fixed_14b_v81b,
        ),
        _score_route_policy(
            name="pre_decision_escalate_mem_or_multi_param",
            description=(
                "Runs v81_4b_exp_b first; escalates to v81_14b_exp_b when pre-decision "
                "`has_memory or num_params > 1` (double-charges both 4B and 14B)."
            ),
            task_ids=algo_ids,
            features_by_id=features_by_id,
            outcomes=outcomes,
            profiles=profiles,
            baseline_model=baseline_model,
            choose_route_fn=_escalate_mem_or_multi_param,
        ),
        _score_route_policy(
            name="direct_select_mem_or_multi_param_to_14b",
            description=(
                "Single-call pre-decision selection: routes directly to v81_14b_exp_b when "
                "`has_memory or num_params > 1`, else v81_4b_exp_b."
            ),
            task_ids=algo_ids,
            features_by_id=features_by_id,
            outcomes=outcomes,
            profiles=profiles,
            baseline_model=baseline_model,
            choose_route_fn=_direct_mem_or_multi_param_to_14b,
        ),
        _score_route_policy(
            name="pre_decision_escalate_literals_to_v90",
            description=(
                "Runs v81_4b_exp_b first; escalates to v90_4b_v5_pilot_sft when pre-decision "
                "`prompt_literal_count >= 2` (double-charges both 4B calls)."
            ),
            task_ids=algo_ids,
            features_by_id=features_by_id,
            outcomes=outcomes,
            profiles=profiles,
            baseline_model=baseline_model,
            choose_route_fn=_escalate_literals_to_v90,
        ),
        _score_route_policy(
            name="direct_select_literals_to_v90",
            description=(
                "Single-call pre-decision selection: routes directly to v90_4b_v5_pilot_sft when "
                "`prompt_literal_count >= 2`, else v81_4b_exp_b (avoids redundant 4B call)."
            ),
            task_ids=algo_ids,
            features_by_id=features_by_id,
            outcomes=outcomes,
            profiles=profiles,
            baseline_model=baseline_model,
            choose_route_fn=_direct_literals_to_v90,
        ),
    ]

    esc_lit_calls = sum(len(_escalate_literals_to_v90(features_by_id[tid])) for tid in algo_ids)
    dir_lit_calls = sum(len(_direct_literals_to_v90(features_by_id[tid])) for tid in algo_ids)
    mismatched_lit_tasks = [
        tid
        for tid in algo_ids
        if int(outcomes[_direct_literals_to_v90(features_by_id[tid])[-1]][tid])
        != int(outcomes[_escalate_literals_to_v90(features_by_id[tid])[-1]][tid])
    ]
    calls_saved = esc_lit_calls - dir_lit_calls
    direct_vs_escalation_equivalence = {
        "direct_policy": "direct_select_literals_to_v90",
        "escalation_policy": "pre_decision_escalate_literals_to_v90",
        "total_tasks": len(algo_ids),
        "all_tasks_equal": len(mismatched_lit_tasks) == 0,
        "mismatched_task_ids": mismatched_lit_tasks,
        "escalation_model_calls": esc_lit_calls,
        "direct_model_calls": dir_lit_calls,
        "calls_saved": calls_saved,
        "calls_saved_pct": round((calls_saved / esc_lit_calls) * 100.0, 2)
        if esc_lit_calls
        else 0.0,
    }

    post_inference_escalation_controls = [
        _score_post_inference_escalation_policy(
            name="post_inference_escalate_on_fail_4b_to_v90",
            description=(
                "Runs v81_4b_exp_b first; invokes v90_4b_v5_pilot_sft only when the first model fails."
            ),
            task_ids=algo_ids,
            outcomes=outcomes,
            profiles=profiles,
            first_model="v81_4b_exp_b",
            second_model="v90_4b_v5_pilot_sft",
            baseline_model=baseline_model,
        ),
        _score_post_inference_escalation_policy(
            name="post_inference_escalate_on_fail_4b_to_14b",
            description=(
                "Runs v81_4b_exp_b first; invokes v81_14b_exp_b only when the first model fails."
            ),
            task_ids=algo_ids,
            outcomes=outcomes,
            profiles=profiles,
            first_model="v81_4b_exp_b",
            second_model="v81_14b_exp_b",
            baseline_model=baseline_model,
        ),
    ]

    literal_extraction_audit = audit_literal_extraction_methods(
        suite_tasks,
        outcomes,
        baseline_model=baseline_model,
        target_model="v90_4b_v5_pilot_sft",
        threshold=2,
    )

    full_eval_296_baselines = {
        run_name: {
            "deployable": True,
            "kind": "fixed_model_eval_296_baseline",
            "solved": sum(int(outcomes[run_name][tid]) for tid in all_296_ids),
            "total": len(all_296_ids),
            "solve_rate": round(
                sum(int(outcomes[run_name][tid]) for tid in all_296_ids) / len(all_296_ids), 4
            ),
            "total_cost_usd": round(profiles[run_name].cost_per_call_usd * len(all_296_ids), 6),
        }
        for run_name in sorted(outcomes.keys())
    }

    def _union_entry(name: str, model_names: Sequence[str]) -> dict[str, Any]:
        solved_296 = sum(
            1 for tid in all_296_ids if any(int(outcomes[m][tid]) == 1 for m in model_names)
        )
        solved_160 = sum(
            1 for tid in algo_ids if any(int(outcomes[m][tid]) == 1 for m in model_names)
        )
        return {
            "name": name,
            "models": list(model_names),
            "deployable": False,
            "kind": "hindsight_ceiling_only",
            "eval_296_solved": solved_296,
            "eval_296_total": len(all_296_ids),
            "eval_296_rate": round(solved_296 / len(all_296_ids), 4),
            "algo_bench_v1_solved": solved_160,
            "algo_bench_v1_total": len(algo_ids),
            "algo_bench_v1_rate": round(solved_160 / len(algo_ids), 4) if algo_ids else 0.0,
        }

    hindsight_ceilings = {
        "4b_v81b_or_14b_v81b": _union_entry(
            "4b_v81b_or_14b_v81b", ("v81_4b_exp_b", "v81_14b_exp_b")
        ),
        "4b_v81b_or_4b_v90": _union_entry(
            "4b_v81b_or_4b_v90", ("v81_4b_exp_b", "v90_4b_v5_pilot_sft")
        ),
        "all_8_union": _union_entry(
            "all_8_union", tuple(sorted(name for name, _ in EVAL_296_RUN_FILES))
        ),
    }
    if "v92_4b_v5_sft" in outcomes and "v92_14b_v5_sft" in outcomes:
        hindsight_ceilings["all_10_union"] = _union_entry(
            "all_10_union", tuple(sorted(outcomes.keys()))
        )

    return {
        "anti_leakage": {
            "allowed_features": sorted(ALLOWED_PRE_DECISION_FEATURES),
            "forbidden_keys": sorted(FORBIDDEN_DECISION_KEYS),
            "deployable_cohort": "algo_bench_v1_160",
            "deployable_cohort_n": len(algo_ids),
            "note": (
                "Only the 160 algo_bench_v1 tasks have committed pre-decision schema/prompt "
                "metadata joined here; full eval_296 baselines and hindsight unions cover all 296."
            ),
        },
        "deployable_policies": deployable_policies,
        "direct_vs_escalation_equivalence": direct_vs_escalation_equivalence,
        "literal_extraction_audit": literal_extraction_audit,
        "post_inference_escalation_controls": post_inference_escalation_controls,
        "full_eval_296_baselines": full_eval_296_baselines,
        "hindsight_ceilings": hindsight_ceilings,
    }


def _group_metrics(
    records: Sequence[tuple[str, str, bool]],
    *,
    min_group_n: int,
) -> dict[str, Any]:
    n = len(records)
    accepted = sum(1 for _, action, _ in records if action == "execute")
    accepted_correct = sum(1 for _, action, ok in records if action == "execute" and ok)
    accepted_wrong = sum(1 for _, action, ok in records if action == "execute" and not ok)
    abstained = n - accepted
    insufficient = n < min_group_n
    if insufficient:
        return {
            "n": n,
            "min_group_n": min_group_n,
            "status": "insufficient_support",
            "abstained_due_to_support": True,
            "accepted": 0,
            "accepted_correct": 0,
            "accepted_wrong": 0,
            "abstained": n,
            "coverage": 0.0,
            "conditional_accuracy": None,
            "wrong_over_accepted": None,
            "wrong_over_all": 0.0,
        }
    return {
        "n": n,
        "min_group_n": min_group_n,
        "status": "ok",
        "abstained_due_to_support": False,
        "accepted": accepted,
        "accepted_correct": accepted_correct,
        "accepted_wrong": accepted_wrong,
        "abstained": abstained,
        "coverage": round(accepted / n, 4) if n else 0.0,
        "conditional_accuracy": round(accepted_correct / accepted, 4) if accepted else None,
        "wrong_over_accepted": round(accepted_wrong / accepted, 4) if accepted else None,
        "wrong_over_all": round(accepted_wrong / n, 4) if n else 0.0,
    }


def group_split_conformal_summary(
    records: Sequence[Mapping[str, Any]],
    *,
    alpha: float = 0.10,
    escalate_alpha: float = 0.05,
    mode: str = "coverage_on_correct",
    delta: float = 0.05,
    min_group_n: int = 15,
    calibration_source: str = "phase4_group_split_calibration",
    seed: int = 0,
    margin_scale: float = 6.0,
) -> dict[str, Any]:
    """Run group-disjoint development/calibration/evaluation split using `SplitConformalGuard`.

    Each record requires: `group: str`, `features: ConformalFeatures | Mapping[str, Any]`,
    `correct: bool`. Optionally accepts explicit `split: "development" | "calibration" | "evaluation"`.
    When `split` is absent, groups are partitioned deterministically into group-disjoint
    `(development, calibration, evaluation)` buckets (no group spans calibration and evaluation!).
    Groups with fewer than `min_group_n` records explicitly abstain with `"insufficient_support"`.
    """
    if not records:
        raise ValueError("records must be non-empty")
    if min_group_n < 1:
        raise ValueError(f"min_group_n must be >= 1, got {min_group_n}")

    parsed: list[tuple[str, str | None, ConformalFeatures, bool]] = []
    for rec in records:
        grp = str(rec["group"])
        raw_feat = rec["features"]
        feat = (
            raw_feat
            if isinstance(raw_feat, ConformalFeatures)
            else ConformalFeatures.from_dict(raw_feat)
        )
        ok = bool(rec["correct"])
        split_tag = str(rec["split"]) if rec.get("split") is not None else None
        parsed.append((grp, split_tag, feat, ok))

    has_explicit_splits = all(s is not None for _, s, _, _ in parsed)
    dev_recs: list[tuple[str, ConformalFeatures, bool]] = []
    cal_recs: list[tuple[str, ConformalFeatures, bool]] = []
    eval_recs: list[tuple[str, ConformalFeatures, bool]] = []

    if has_explicit_splits:
        for grp, s, feat, ok in parsed:
            if s == "development":
                dev_recs.append((grp, feat, ok))
            elif s == "calibration":
                cal_recs.append((grp, feat, ok))
            elif s == "evaluation":
                eval_recs.append((grp, feat, ok))
            else:
                raise ValueError(f"invalid split tag: {s!r}")
    else:
        groups = sorted({grp for grp, _, _, _ in parsed})
        # Deterministic ordering rotated by seed; ensure calibration & evaluation are non-empty
        # whenever there are >= 2 groups.
        if len(groups) < 2:
            raise ValueError(
                "need at least 2 distinct groups for group-disjoint calibration/evaluation"
            )
        shift = seed % len(groups)
        rotated = groups[shift:] + groups[:shift]
        if len(rotated) == 2:
            dev_groups: set[str] = set()
            cal_groups = {rotated[0]}
            eval_groups = {rotated[1]}
        else:
            n_dev = max(1, len(rotated) // 4)
            n_cal = max(1, (len(rotated) - n_dev) // 2)
            dev_groups = set(rotated[:n_dev])
            cal_groups = set(rotated[n_dev : n_dev + n_cal])
            eval_groups = set(rotated[n_dev + n_cal :])
        for grp, _, feat, ok in parsed:
            if grp in dev_groups:
                dev_recs.append((grp, feat, ok))
            elif grp in cal_groups:
                cal_recs.append((grp, feat, ok))
            elif grp in eval_groups:
                eval_recs.append((grp, feat, ok))

    if not cal_recs or not eval_recs:
        raise ValueError("both calibration and evaluation splits must be non-empty")

    # Assert strict group disjointness between calibration and evaluation.
    cal_group_set = sorted({g for g, _, _ in cal_recs})
    eval_group_set = sorted({g for g, _, _ in eval_recs})
    dev_group_set = sorted({g for g, _, _ in dev_recs})
    overlap = set(cal_group_set) & set(eval_group_set)
    if overlap:
        raise ValueError(
            f"group leakage between calibration and evaluation splits: {sorted(overlap)}"
        )

    guard = SplitConformalGuard(margin_scale=margin_scale)
    cal_samples = [ConformalCalibrationSample(features=f, correct=ok) for _, f, ok in cal_recs]
    guard.calibrate(
        cal_samples,
        alpha=alpha,
        escalate_alpha=escalate_alpha,
        mode=mode,  # type: ignore[arg-type]
        delta=delta,
        calibration_source=calibration_source,
        seed=seed,
    )

    eval_decisions: list[tuple[str, str, bool]] = []
    by_group: dict[str, list[tuple[str, str, bool]]] = defaultdict(list)
    for grp, feat, ok in eval_recs:
        dec = guard.predict(feat)
        item = (grp, dec.action, ok)
        eval_decisions.append(item)
        by_group[grp].append(item)

    group_reports = {
        grp: _group_metrics(items, min_group_n=min_group_n)
        for grp, items in sorted(by_group.items())
    }
    insufficient_groups = sorted(
        grp for grp, rep in group_reports.items() if rep["status"] == "insufficient_support"
    )
    return {
        "mode": mode,
        "alpha": alpha,
        "escalate_alpha": escalate_alpha,
        "delta": delta,
        "min_group_n": min_group_n,
        "calibration_source": calibration_source,
        "thresholds": {
            "execute": round(guard.threshold_execute, 6),
            "escalate": round(guard.threshold_escalate, 6),
        },
        "splits": {
            "development_groups": dev_group_set,
            "development_n": len(dev_recs),
            "calibration_groups": cal_group_set,
            "calibration_n": len(cal_recs),
            "evaluation_groups": eval_group_set,
            "evaluation_n": len(eval_recs),
        },
        "overall_evaluation": _group_metrics(eval_decisions, min_group_n=min_group_n),
        "by_group": group_reports,
        "insufficient_support_groups": insufficient_groups,
    }


def summarize_v41_closed_loop_reference(path: str | Path) -> dict[str, Any]:
    """Extract committed real decoder-margin conformal metrics from `calibrated_closed_loop_v41_results.json`."""
    data = json.loads(Path(path).read_text(encoding="utf-8"))
    return {
        "source_file": Path(path).name,
        "leak_free_observable_margins": bool(data.get("leak_free_observable_margins", False)),
        "backbone": data.get("backbone"),
        "dev_calibration": data.get("dev_calibration"),
        "pilot_120_coverage_on_correct": data.get("pilot_120_coverage_on_correct"),
        "pilot_120_risk_controlled": data.get("pilot_120_risk_controlled"),
        "real_world_bench_v1_coverage_on_correct": data.get(
            "real_world_bench_v1_coverage_on_correct"
        ),
        "real_world_bench_v1_risk_controlled": data.get("real_world_bench_v1_risk_controlled"),
    }
