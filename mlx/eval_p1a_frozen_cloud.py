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
"""Option 1: P1a trace-directed local repair on real frozen 4B `v9.2` `AlgoBench_v1` failures.

Compares 6 arms on all 160 `AlgoBench_v1` tasks (strictly disjoint `public_cases: 4` and
`hidden_cases: 4`; repair NEVER sees `hidden_cases`):
  1. `flat_greedy` (`K=1`)
  2. `flat_bo8` (`K=8`)
  3. `flat_bo12` (`K=12`)
  4. `equal_budget_bo8_plus_4_blind` (`K=8` + up to 4 unprioritized edits = budget 12)
  5. `equal_budget_bo8_plus_4_trace` (`K=8` + up to 4 trace-directed edits = budget 12)
  6. `bo12_plus_6_trace` (`K=12` + up to 6 trace-directed edits = additive budget 18)

Supports `--self-test` on pure CPU without `torch` or GPU downloads.
"""

from __future__ import annotations

import argparse
import json
import math
import os
import shutil
import sys
import time
from collections import defaultdict
from collections.abc import Callable
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parents[1]
SDK_ROOT = REPO_ROOT / "sdk" / "python"
MLX_ROOT = REPO_ROOT / "mlx"
for _p in (SDK_ROOT, MLX_ROOT):
    if _p.is_dir() and str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

from vectorcompiler.client import ManifoldClient  # noqa: E402
from vectorcompiler.p2_decision_gate import build_frozen_group_splits  # noqa: E402
from vectorcompiler.trace_repair import (  # noqa: E402
    aggregate_case_outcomes,
    run_general_trace_repair,
)

ARM_NAMES: tuple[str, ...] = (
    "flat_greedy",
    "flat_bo8",
    "flat_bo12",
    "equal_budget_bo8_plus_4_blind",
    "equal_budget_bo8_plus_4_failure_class",
    "equal_budget_bo8_plus_4_trace",
    "bo12_plus_6_trace",
)


def _mcnemar_exact_two_sided(b: int, c: int) -> float:
    n = b + c
    if n == 0:
        return 1.0
    k = min(b, c)
    cdf = sum(math.comb(n, i) for i in range(k + 1)) / (2**n)
    return min(1.0, 2.0 * cdf)


def _paired_vs(arm_map: dict[str, bool], ref_map: dict[str, bool]) -> dict[str, Any]:
    keys = sorted(set(arm_map) & set(ref_map))
    only_a = [k for k in keys if arm_map[k] and not ref_map[k]]
    only_r = [k for k in keys if ref_map[k] and not arm_map[k]]
    return {
        "n": len(keys),
        "arm_solved": sum(1 for k in keys if arm_map[k]),
        "ref_solved": sum(1 for k in keys if ref_map[k]),
        "only_arm": len(only_a),
        "only_ref": len(only_r),
        "only_arm_ids": only_a,
        "only_ref_ids": only_r,
        "p_value": round(_mcnemar_exact_two_sided(len(only_a), len(only_r)), 6),
    }


def _select_best_public(
    scored_cands: list[tuple[dict[str, Any] | None, dict[str, Any]]],
) -> tuple[dict[str, Any] | None, dict[str, Any]]:
    """Select candidate strictly by public pass count (preferring valid IR and earlier rank)."""
    best_idx = 0
    best_key = (-1, -1, 0)
    for i, (mod, ev) in enumerate(scored_cands):
        is_valid = 1 if isinstance(mod, dict) else 0
        passed = int(ev.get("passed", 0)) if is_valid else -1
        key = (passed, is_valid, -i)
        if key > best_key:
            best_key = key
            best_idx = i
    return scored_cands[best_idx]


def _run_self_test() -> None:
    # Pure-CPU verification of typed AlgoBench cases, coherent mixed-case aggregation,
    # explicit no-client skip, and zero hidden-case access.
    bug_mod = {
        "program_ir_version": 2,
        "export_name": "run",
        "func": {
            "sig": {"params": ["i32", "i32"], "results": ["i32"]},
            "locals": [],
            "body": [
                {"op": "local_get", "index": 0},
                {"op": "local_get", "index": 1},
                {"op": "i32_ge_s"},
                {"op": "return"},
            ],
        },
    }
    pub_cases = [
        {
            "args": [{"type": "i32", "value": 2}, {"type": "i32", "value": 2}],
            "expect": {"type": "i32", "value": 0},
        },
        {
            "args": [{"type": "i32", "value": 3}, {"type": "i32", "value": 2}],
            "expect": {"type": "i32", "value": 1},
        },
    ]
    hid_cases = [
        {
            "args": [{"type": "i32", "value": 5}, {"type": "i32", "value": 5}],
            "expect": {"type": "i32", "value": 0},
        }
    ]
    seen_pub_case_lists: list[Any] = []
    seen_hid_case_lists: list[Any] = []

    def _mock_eval(mod: dict[str, Any] | None, cases: Any) -> dict[str, Any]:
        if not isinstance(mod, dict):
            return aggregate_case_outcomes(
                [{"case_index": 0, "passed": False, "error": "invalid module"}]
            )
        op = mod["func"]["body"][2]["op"]
        outcomes: list[dict[str, Any]] = []
        for idx, c in enumerate(cases):
            a, b = int(c["args"][0]["value"]), int(c["args"][1]["value"])
            exp = int(c["expect"]["value"])
            got = int(a > b) if op == "i32_gt_s" else int(a >= b)
            outcomes.append(
                {
                    "case_index": idx,
                    "passed": got == exp,
                    "trapped": False,
                    "trap_reason": "",
                    "expected": exp,
                    "observed": got,
                }
            )
        return aggregate_case_outcomes(outcomes)

    def _mock_pub(mod: dict[str, Any] | None, cases: Any) -> dict[str, Any]:
        seen_pub_case_lists.append(cases)
        return _mock_eval(mod, cases)

    def _mock_hid(mod: dict[str, Any] | None, cases: Any) -> bool:
        assert seen_pub_case_lists, "hidden eval called before public eval!"
        seen_hid_case_lists.append(cases)
        return bool(_mock_eval(mod, cases)["all_passed"])

    # Verify mixed-case aggregation keeps witness 0 coherent (never steals case 1 trap).
    mixed = aggregate_case_outcomes(
        [
            {"case_index": 0, "passed": False, "trapped": False, "expected": 4, "observed": 2},
            {"case_index": 1, "passed": False, "trapped": True, "trap_reason": "out of fuel"},
        ]
    )
    assert (
        mixed["first_fail_idx"] == 0
        and mixed["trapped"] is False
        and mixed["any_case_trapped"] is True
    )

    rep = evaluate_p1a_task_arms(
        {
            "id": "self_test_task",
            "family": "self_test",
            "public_cases": pub_cases,
            "hidden_cases": hid_cases,
        },
        [(bug_mod, _mock_eval(bug_mod, pub_cases))],
        _mock_pub,
        _mock_hid,
        fam_to_split={"self_test": "development"},
        mc=None,
    )
    assert (
        rep["arm_results"]["equal_budget_bo8_plus_4_trace"]["funnel"]["skip_reason"]
        == "missing_client"
    )
    assert (
        rep["arm_results"]["equal_budget_bo8_plus_4_failure_class"]["repaired_public_passed"]
        is True
    )
    assert all(c is not hid_cases and hid_cases[0] not in c for c in seen_pub_case_lists)
    assert len(seen_hid_case_lists) == len(ARM_NAMES)
    assert _mcnemar_exact_two_sided(0, 0) == 1.0
    print(f"eval_p1a_frozen_cloud self-test PASSED (arms={len(ARM_NAMES)}).")


def _sample_k_candidates_gpu(
    head: Any,
    h_prompt: Any,
    sig_id: int,
    task: dict[str, Any],
    pool: Any,
    *,
    vocab_names: tuple[str, ...],
    max_seq_len: int,
    k: int = 12,
    seed: int = 44,
    stop_fn: Callable[[dict[str, Any] | None], bool] | None = None,
) -> list[dict[str, Any] | None]:
    """Decode K=12 candidates: 1 greedy + 4 top-2 prefix forks + 7 temp=0.55 samples."""
    import numpy as np
    import torch

    rng = np.random.default_rng(seed)
    init_kvs, logits0, t_tot = head._prefill_kv(h_prompt, sig_id)
    out_mods: list[dict[str, Any] | None] = []
    fork_points: list[tuple[float, list[str], int]] = []

    def _rollout(
        forced_prefix: list[str], alt_id: int | None, temp: float, record_forks: bool
    ) -> dict[str, Any] | None:
        from torch_inference import _repeat_kv, _rotate_half

        kvs = list(init_kvs)
        offset = t_tot
        logits = logits0.copy()
        tok_names: list[str] = []
        name_to_id = {n: i for i, n in enumerate(vocab_names)}

        def _step_tok(tid: int) -> Any:
            nonlocal kvs, offset
            step_x = (head.wasm_emb(torch.tensor([[tid]], device=head.device)) * head.emb_scale).to(
                head.act_dtype
            )
            pos1 = torch.tensor([[offset]], device=head.device)
            c1, s1 = head.inner.rotary_emb(step_x, pos1)
            cu1, su1 = c1.unsqueeze(1).to(head.act_dtype), s1.unsqueeze(1).to(head.act_dtype)
            new_kvs = []
            for idx, li in enumerate(range(head.layer_split, head.n_layers)):
                layer = head.inner.layers[li]
                res = step_x
                hn = layer.input_layernorm(step_x)
                attn = layer.self_attn
                q = (
                    head._proj(hn, li, "q_proj", attn.q_proj)
                    .view(1, 1, head.n_heads, head.head_dim)
                    .transpose(1, 2)
                )
                kk = (
                    head._proj(hn, li, "k_proj", attn.k_proj)
                    .view(1, 1, head.n_kv_heads, head.head_dim)
                    .transpose(1, 2)
                )
                vv = (
                    head._proj(hn, li, "v_proj", attn.v_proj)
                    .view(1, 1, head.n_kv_heads, head.head_dim)
                    .transpose(1, 2)
                )
                if getattr(attn, "q_norm", None) is not None:
                    q = attn.q_norm(q)
                if getattr(attn, "k_norm", None) is not None:
                    kk = attn.k_norm(kk)
                q = (q * cu1) + (_rotate_half(q) * su1)
                kk = (kk * cu1) + (_rotate_half(kk) * su1)
                pk, pv = kvs[idx]
                kk = torch.cat([pk, kk], dim=2)
                vv = torch.cat([pv, vv], dim=2)
                new_kvs.append((kk, vv))
                n_rep = head.n_heads // head.n_kv_heads
                att = torch.nn.functional.scaled_dot_product_attention(
                    q, _repeat_kv(kk, n_rep), _repeat_kv(vv, n_rep), is_causal=False
                )
                att = att.transpose(1, 2).contiguous().view(1, 1, head.n_heads * head.head_dim)
                step_x = res + head._proj(att, li, "o_proj", attn.o_proj)
                mn = layer.post_attention_layernorm(step_x)
                g = torch.nn.functional.silu(head._proj(mn, li, "gate_proj", layer.mlp.gate_proj))
                u = head._proj(mn, li, "up_proj", layer.mlp.up_proj)
                step_x = step_x + head._proj(g * u, li, "down_proj", layer.mlp.down_proj)
            kvs = new_kvs
            offset += 1
            return head.wasm_head(head.inner.norm(step_x[:, 0, :]).float())[0].cpu().numpy()

        with torch.no_grad():
            for step in range(max_seq_len):
                valid_ids, _ = pool.query_mask(task, tok_names, decode=False)
                if not valid_ids:
                    break
                if step < len(forced_prefix):
                    pid = name_to_id.get(forced_prefix[step], valid_ids[0])
                    chosen = pid if pid in valid_ids else valid_ids[0]
                elif step == len(forced_prefix) and alt_id is not None and alt_id in valid_ids:
                    chosen = alt_id
                elif temp <= 0.0:
                    if record_forks and len(valid_ids) >= 2:
                        sv = sorted(valid_ids, key=lambda v: float(logits[v]), reverse=True)
                        margin = float(logits[sv[0]] - logits[sv[1]])
                        fork_points.append((margin, list(tok_names), sv[1]))
                    chosen = max(valid_ids, key=lambda v: float(logits[v]))
                else:
                    vals = np.array([float(logits[v]) / temp for v in valid_ids], dtype=np.float64)
                    vals -= vals.max()
                    probs = np.exp(vals)
                    probs /= probs.sum()
                    chosen = int(valid_ids[int(rng.choice(len(valid_ids), p=probs))])
                tname = vocab_names[chosen]
                tok_names.append(tname)
                if tname == "return":
                    break
                logits = _step_tok(chosen)
        _, mod = pool.query_mask(task, tok_names, decode=True)
        return mod

    # 1 greedy
    m0 = _rollout([], None, 0.0, record_forks=True)
    out_mods.append(m0)
    if stop_fn is not None and stop_fn(m0):
        return out_mods
    # 4 lowest-margin prefix forks
    fork_points.sort(key=lambda item: item[0])
    n_forks = min(4, max(0, k - 1), len(fork_points))
    for fi in range(n_forks):
        _m, pref, alt = fork_points[fi]
        mf = _rollout(pref, alt, 0.0 if fi < 2 else 0.25, record_forks=False)
        out_mods.append(mf)
        if stop_fn is not None and stop_fn(mf):
            return out_mods
    # Remaining temp=0.55 samples
    while len(out_mods) < k:
        ms = _rollout([], None, 0.55, record_forks=False)
        out_mods.append(ms)
        if stop_fn is not None and stop_fn(ms):
            return out_mods
    return out_mods[:k]


def _eval_cases_pool(
    pool: Any, mod: dict[str, Any] | None, cases: list[dict[str, Any]]
) -> dict[str, Any]:
    if not isinstance(mod, dict) or not cases:
        return aggregate_case_outcomes(
            [{"case_index": 0, "passed": False, "error": "invalid module"}]
        )
    per_case: list[dict[str, Any]] = []
    for idx, c in enumerate(cases):
        det = pool.eval_cases_detailed(mod, [c])
        ok = bool(det.get("all_passed", False))
        is_trap = bool(det.get("trapped", False))
        err = str(det.get("error") or "")
        reason = str(det.get("trap_reason") or err or "")
        per_case.append(
            {
                "case_index": idx,
                "case_handle": f"case_{idx}",
                "passed": ok,
                "trapped": is_trap,
                "trap_reason": reason,
                "error": "" if is_trap else err,
                "expected": c.get("expect"),
                "observed": det.get("result_scalar", det.get("result_i32")),
            }
        )
    return aggregate_case_outcomes(per_case)


def evaluate_p1a_task_arms(
    task: dict[str, Any],
    scored_12: list[tuple[dict[str, Any] | None, dict[str, Any]]],
    eval_pub_fn: Callable[[dict[str, Any] | None, Any], dict[str, Any]],
    eval_hid_fn: Callable[[dict[str, Any] | None, Any], bool],
    *,
    fam_to_split: dict[str, str],
    mc: ManifoldClient | None = None,
    fuel: int = 50_000,
    allow_structural_edits: bool = False,
) -> dict[str, Any]:
    """Evaluate all 7 P1a arms for one task with strict public/hidden isolation & full reconciliation."""
    tid = str(task["id"])
    fam = str(task.get("family", ""))
    is_long = bool(task.get("long_gt_48") or len(task.get("ref_tokens") or []) > 48)
    pub_cases = list(task.get("public_cases") or [])
    hid_cases = list(task.get("hidden_cases") or [])
    assert pub_cases and hid_cases, f"Task {tid} missing disjoint public/hidden cases"

    # Public-only selection (hidden_cases strictly NOT touched yet!).
    m_g, ev_g = scored_12[0]
    m_8, ev_8 = _select_best_public(scored_12[:8])
    m_12, ev_12 = _select_best_public(scored_12)

    r_blind = run_general_trace_repair(
        eval_pub_fn,
        m_8,
        pub_cases,
        strategy="blind",
        max_edits=4,
        mc=None,
        fuel=fuel,
        allow_structural_edits=allow_structural_edits,
    )
    r_fc4 = run_general_trace_repair(
        eval_pub_fn,
        m_8,
        pub_cases,
        strategy="failure_class_only",
        max_edits=4,
        mc=None,
        fuel=fuel,
        allow_structural_edits=allow_structural_edits,
    )
    r_trace4 = run_general_trace_repair(
        eval_pub_fn,
        m_8,
        pub_cases,
        strategy="trace_directed",
        max_edits=4,
        mc=mc,
        fuel=fuel,
        task_kind=str(task.get("task_kind", "generic")),
        local_names=task.get("local_names"),
        allow_structural_edits=allow_structural_edits,
    )
    r_trace6 = run_general_trace_repair(
        eval_pub_fn,
        m_12,
        pub_cases,
        strategy="trace_directed",
        max_edits=6,
        mc=mc,
        fuel=fuel,
        task_kind=str(task.get("task_kind", "generic")),
        local_names=task.get("local_names"),
        allow_structural_edits=allow_structural_edits,
    )

    repair_map = {
        "equal_budget_bo8_plus_4_blind": r_blind,
        "equal_budget_bo8_plus_4_failure_class": r_fc4,
        "equal_budget_bo8_plus_4_trace": r_trace4,
        "bo12_plus_6_trace": r_trace6,
    }
    chosen: dict[str, tuple[dict[str, Any] | None, bool, int]] = {
        "flat_greedy": (m_g, bool(ev_g["all_passed"]), 0),
        "flat_bo8": (m_8, bool(ev_8["all_passed"]), 0),
        "flat_bo12": (m_12, bool(ev_12["all_passed"]), 0),
        "equal_budget_bo8_plus_4_blind": (
            r_blind["selected_ir"],
            bool(r_blind["repaired_public_passed"]),
            int(r_blind["edits_tried"]),
        ),
        "equal_budget_bo8_plus_4_failure_class": (
            r_fc4["selected_ir"],
            bool(r_fc4["repaired_public_passed"]),
            int(r_fc4["edits_tried"]),
        ),
        "equal_budget_bo8_plus_4_trace": (
            r_trace4["selected_ir"],
            bool(r_trace4["repaired_public_passed"]),
            int(r_trace4["edits_tried"]),
        ),
        "bo12_plus_6_trace": (
            r_trace6["selected_ir"],
            bool(r_trace6["repaired_public_passed"]),
            int(r_trace6["edits_tried"]),
        ),
    }

    # Isolated final hidden-case scoring AFTER all selections/repairs freeze.
    per_arm_pub: dict[str, bool] = {}
    per_arm_hid: dict[str, bool] = {}
    per_arm_rep: dict[str, dict[str, Any]] = {}
    for a_name, (mod_a, pub_ok, n_ed) in chosen.items():
        hid_ok = bool(eval_hid_fn(mod_a, hid_cases)) if isinstance(mod_a, dict) else False
        per_arm_pub[a_name] = pub_ok
        per_arm_hid[a_name] = hid_ok
        if a_name in repair_map:
            rr = repair_map[a_name]
            per_arm_rep[a_name] = {
                "edits_tried": n_ed,
                "repaired_public_passed": pub_ok,
                "hidden_passed": hid_ok,
                "trap_kind": rr["trap_kind"],
                "trace_used": rr["trace_used"],
                "trace_usable": rr["trace_usable"],
                "trace_status": rr["trace_status"],
                "unavailable_reason": rr["unavailable_reason"],
                "applied_edit": rr["applied_edit"],
                "funnel": rr["funnel"],
            }

    return {
        "task_id": tid,
        "family": fam,
        "p2_split": fam_to_split.get(fam, "unknown"),
        "long_gt_48": is_long,
        "public_status": per_arm_pub,
        "hidden_status": per_arm_hid,
        "bo8_witness": ev_8.get("witness"),
        "bo12_witness": ev_12.get("witness"),
        "arm_results": per_arm_rep,
        "attempted_any_edit": any(int(repair_map[a]["edits_tried"]) > 0 for a in repair_map),
    }


def _run_gpu_eval(args: argparse.Namespace) -> dict[str, Any]:
    import torch
    import torch_inference as sft_mod
    from huggingface_hub import hf_hub_download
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
    tracer_mc = ManifoldClient(binary=manifold_bin) if not args.disable_trace else None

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

        suite_path = REPO_ROOT / "benchmarks" / "algo_bench_v1" / "suite.json"
        suite = json.loads(suite_path.read_text(encoding="utf-8"))
        tasks: list[dict[str, Any]] = list(suite["tasks"])
        splits = build_frozen_group_splits(algo_suite_path=suite_path)
        fam_to_split: dict[str, str] = {}
        for split_name in ("development", "research_validation", "sealed_confirmation"):
            for fam in splits[split_name]["algo_families"]:
                fam_to_split[fam] = split_name

        fmt_prompts = [sft_mod._format_prompt_for_active_ir(t) for t in tasks]
        h_list = sft_mod._cache_hidden_states(
            model, tokenizer, fmt_prompts, args.layer_split, device
        )

        def _eval_pub(mod: dict[str, Any] | None, cases: Any) -> dict[str, Any]:
            return _eval_cases_pool(pool, mod, list(cases))

        def _eval_hid(mod: dict[str, Any] | None, cases: Any) -> bool:
            return bool(pool.eval_cases_detailed(mod, list(cases)).get("all_passed", False))

        arm_pub: dict[str, dict[str, bool]] = {a: {} for a in ARM_NAMES}
        arm_hid: dict[str, dict[str, bool]] = {a: {} for a in ARM_NAMES}
        arm_edits_total: dict[str, int] = defaultdict(int)
        arm_repairs_pub: dict[str, int] = defaultdict(int)
        arm_wrong_accepts: dict[str, int] = defaultdict(int)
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
        long_ids: set[str] = set()
        task_records: list[dict[str, Any]] = []
        all_task_records: list[dict[str, Any]] = []

        for idx, task in enumerate(tasks):
            tid = str(task["id"])
            is_long = bool(task.get("long_gt_48") or len(task.get("ref_tokens") or []) > 48)
            if is_long:
                long_ids.add(tid)
            pub_cases = list(task.get("public_cases") or [])

            scored_12: list[tuple[dict[str, Any] | None, dict[str, Any]]] = []

            def _record_and_check(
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
                stop_fn=_record_and_check,
            )

            t_rec = evaluate_p1a_task_arms(
                task,
                scored_12,
                _eval_pub,
                _eval_hid,
                fam_to_split=fam_to_split,
                mc=tracer_mc,
                allow_structural_edits=bool(args.allow_structural_edits),
            )
            all_task_records.append(t_rec)

            for a_name in ARM_NAMES:
                pub_ok = bool(t_rec["public_status"][a_name])
                hid_ok = bool(t_rec["hidden_status"][a_name])
                arm_pub[a_name][tid] = pub_ok
                arm_hid[a_name][tid] = hid_ok
                if pub_ok and not hid_ok:
                    arm_wrong_accepts[a_name] += 1
                af = arm_funnel[a_name]
                if pub_ok:
                    af["public_pass"] += 1
                if hid_ok:
                    af["hidden_score"] += 1
                if a_name in t_rec["arm_results"]:
                    ar = t_rec["arm_results"][a_name]
                    arm_edits_total[a_name] += int(ar["edits_tried"])
                    base_ref = "flat_bo12" if a_name == "bo12_plus_6_trace" else "flat_bo8"
                    if pub_ok and not t_rec["public_status"][base_ref]:
                        arm_repairs_pub[a_name] += 1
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

            if t_rec["attempted_any_edit"]:
                r_b = t_rec["arm_results"]["equal_budget_bo8_plus_4_blind"]
                r_fc = t_rec["arm_results"]["equal_budget_bo8_plus_4_failure_class"]
                r_t4 = t_rec["arm_results"]["equal_budget_bo8_plus_4_trace"]
                r_t6 = t_rec["arm_results"]["bo12_plus_6_trace"]
                task_records.append(
                    {
                        "task_id": tid,
                        "family": t_rec["family"],
                        "p2_split": t_rec["p2_split"],
                        "long_gt_48": is_long,
                        "flat_bo8_hid": t_rec["hidden_status"]["flat_bo8"],
                        "flat_bo12_hid": t_rec["hidden_status"]["flat_bo12"],
                        "blind4_applied": r_b["applied_edit"],
                        "blind4_hid": r_b["hidden_passed"],
                        "fc4_applied": r_fc["applied_edit"],
                        "fc4_hid": r_fc["hidden_passed"],
                        "trace4_trap_kind": r_t4["trap_kind"],
                        "trace4_applied": r_t4["applied_edit"],
                        "trace4_hid": r_t4["hidden_passed"],
                        "trace6_applied": r_t6["applied_edit"],
                        "trace6_hid": r_t6["hidden_passed"],
                    }
                )

            if (idx + 1) % 20 == 0 or idx + 1 == len(tasks):
                print(
                    f"  [p1a-frozen] {idx + 1}/{len(tasks)} "
                    f"g={sum(arm_hid['flat_greedy'].values())} "
                    f"bo8={sum(arm_hid['flat_bo8'].values())} "
                    f"bo12={sum(arm_hid['flat_bo12'].values())} "
                    f"eq_blind={sum(arm_hid['equal_budget_bo8_plus_4_blind'].values())} "
                    f"eq_fc={sum(arm_hid['equal_budget_bo8_plus_4_failure_class'].values())} "
                    f"eq_trace={sum(arm_hid['equal_budget_bo8_plus_4_trace'].values())} "
                    f"bo12+t6={sum(arm_hid['bo12_plus_6_trace'].values())}",
                    flush=True,
                )

        summary: dict[str, Any] = {}
        for a_name in ARM_NAMES:
            long_hid = sum(1 for tid in long_ids if arm_hid[a_name].get(tid))
            by_split = {
                sp: {
                    "solved": sum(
                        1
                        for t in tasks
                        if fam_to_split.get(str(t.get("family", ""))) == sp
                        and arm_hid[a_name].get(str(t["id"]))
                    ),
                    "total": sum(
                        1 for t in tasks if fam_to_split.get(str(t.get("family", ""))) == sp
                    ),
                }
                for sp in ("development", "research_validation", "sealed_confirmation")
            }
            af = dict(arm_funnel[a_name])
            af["skip_reasons"] = dict(sorted(af["skip_reasons"].items()))
            summary[a_name] = {
                "total": len(tasks),
                "public_solved": sum(arm_pub[a_name].values()),
                "hidden_solved": sum(arm_hid[a_name].values()),
                "hidden_acc": round(sum(arm_hid[a_name].values()) / max(1, len(tasks)), 5),
                "long_gt_48_hidden_solved": long_hid,
                "long_gt_48_total": len(long_ids),
                "new_wrong_accepts": arm_wrong_accepts[a_name],
                "total_edits_tried": arm_edits_total[a_name],
                "public_repairs_succeeded": arm_repairs_pub[a_name],
                "funnel": af,
                "by_p2_split": by_split,
                "paired_vs_flat_bo12": _paired_vs(arm_hid[a_name], arm_hid["flat_bo12"]),
                "paired_vs_flat_bo8": _paired_vs(arm_hid[a_name], arm_hid["flat_bo8"]),
            }

        result: dict[str, Any] = {
            "protocol_version": "research_v1",
            "evaluation": "p1a_frozen_4b_v92_algobench160_repair",
            "backbone": args.backbone,
            "layer_split": args.layer_split,
            "checkpoint_path": args.hf_ckpt_path,
            "ir_vocab_version": sft_mod.ACTIVE_IR_VOCAB_VERSION,
            "vocab_size": sft_mod.ACTIVE_VOCAB_SIZE,
            "trace_enabled": tracer_mc is not None,
            "allow_structural_edits": bool(args.allow_structural_edits),
            "tasks": len(tasks),
            "summary": summary,
            "all_task_records": all_task_records,
            "repaired_or_attempted_tasks": task_records,
            "wall_seconds": round(time.perf_counter() - t0, 2),
        }
        out_path = Path("/tmp/p1a_4b_v92_algobench160_repair_results.json")
        out_path.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
        if args.upload_results:
            from report_upload import upload_report

            upload_report(out_path, args.hf_results_repo, args.hf_results_path)
        return result
    finally:
        if tracer_mc is not None:
            tracer_mc.close()
        pool.close()


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--backbone", default="Qwen/Qwen3-4B")
    parser.add_argument("--layer-split", type=int, default=18)
    parser.add_argument("--ir-vocab-version", choices=["v4", "v5"], default="v5")
    parser.add_argument("--hf-model-repo", default="")
    parser.add_argument("--hf-ckpt-path", default="qwen3_4b_v92_v5_sft.safetensors")
    parser.add_argument("--hf-results-repo", default="")
    parser.add_argument("--hf-results-path", default="")
    parser.add_argument("--data-dir", type=Path, default=Path("/vcdata"))
    parser.add_argument("--native-bin-subdir", default="bin_v90")
    parser.add_argument("--disable-native-accel", action="store_true")
    parser.add_argument("--disable-trace", action="store_true")
    parser.add_argument("--allow-structural-edits", action="store_true")
    parser.add_argument("--self-test", action="store_true")
    parser.add_argument("--self-test-first", action="store_true")
    parser.add_argument(
        "--upload-results",
        action="store_true",
        help="Send the saved report to an explicitly named private repository",
    )
    args = parser.parse_args()
    if args.upload_results and not (args.hf_results_repo and args.hf_results_path):
        parser.error("--upload-results requires --hf-results-repo and --hf-results-path")
    if not args.upload_results and (args.hf_results_repo or args.hf_results_path):
        print("Remote options ignored without --upload-results. Saving locally only.")
    if not args.self_test and not args.hf_model_repo:
        parser.error("Supply --hf-model-repo for the selected checkpoint")

    if args.self_test:
        _run_self_test()
        return 0
    if args.self_test_first:
        _run_self_test()
    _run_gpu_eval(args)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
