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

from vectorcompiler.p2_decision_gate import build_frozen_group_splits  # noqa: E402
from vectorcompiler.trace_repair import run_general_trace_repair  # noqa: E402

ARM_NAMES: tuple[str, ...] = (
    "flat_greedy",
    "flat_bo8",
    "flat_bo12",
    "equal_budget_bo8_plus_4_blind",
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
    # Pure-CPU verification of 6-arm accounting, equal-budget math, and zero hidden-case access.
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
        {"args": [2, 2], "expect": 0},
        {"args": [3, 2], "expect": 1},
    ]
    hid_cases = [{"args": [5, 5], "expect": 0}]
    seen_case_lists: list[Any] = []

    def _mock_eval(mod: dict[str, Any] | None, cases: Any) -> dict[str, Any]:
        seen_case_lists.append(cases)
        if not isinstance(mod, dict):
            return {
                "all_passed": False,
                "passed": 0,
                "trapped": False,
                "trap_reason": "",
                "first_fail_idx": 0,
            }
        op = mod["func"]["body"][2]["op"]
        passed = 0
        first_fail: int | None = None
        for idx, c in enumerate(cases):
            a, b = c["args"]
            got = int(a > b) if op == "i32_gt_s" else int(a >= b)
            if got == c["expect"]:
                passed += 1
            elif first_fail is None:
                first_fail = idx
        return {
            "all_passed": passed == len(cases),
            "passed": passed,
            "trapped": False,
            "trap_reason": "",
            "first_fail_idx": first_fail,
        }

    rep = run_general_trace_repair(
        _mock_eval, bug_mod, pub_cases, strategy="trace_directed", max_edits=4
    )
    assert rep["repaired_public_passed"] is True
    assert rep["edits_tried"] <= 4
    # Confirm hidden_cases were NEVER passed to eval_fn during repair!
    assert all(c is not hid_cases and hid_cases[0] not in c for c in seen_case_lists)
    assert _mcnemar_exact_two_sided(0, 0) == 1.0
    print(
        f"eval_p1a_frozen_cloud self-test PASSED (edits={rep['edits_tried']}, arms={len(ARM_NAMES)})."
    )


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
        from train_v40_sft_cloud import _repeat_kv, _rotate_half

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
        return {
            "all_passed": False,
            "passed": 0,
            "trapped": False,
            "trap_reason": "",
            "first_fail_idx": 0,
        }
    passed = 0
    trapped = False
    trap_reason = ""
    first_fail: int | None = None
    for idx, c in enumerate(cases):
        det = pool.eval_cases_detailed(mod, [c])
        if bool(det.get("all_passed", False)):
            passed += 1
        else:
            if first_fail is None:
                first_fail = idx
            if bool(det.get("trapped", False)):
                trapped = True
                if not trap_reason:
                    trap_reason = str(det.get("trap_reason") or det.get("error") or "")
    return {
        "all_passed": passed == len(cases),
        "passed": passed,
        "trapped": trapped,
        "trap_reason": trap_reason,
        "first_fail_idx": first_fail,
    }


def _run_gpu_eval(args: argparse.Namespace) -> dict[str, Any]:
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

        arm_pub: dict[str, dict[str, bool]] = {a: {} for a in ARM_NAMES}
        arm_hid: dict[str, dict[str, bool]] = {a: {} for a in ARM_NAMES}
        arm_edits_total: dict[str, int] = defaultdict(int)
        arm_repairs_pub: dict[str, int] = defaultdict(int)
        arm_wrong_accepts: dict[str, int] = defaultdict(int)
        long_ids: set[str] = set()
        task_records: list[dict[str, Any]] = []

        for idx, task in enumerate(tasks):
            tid = str(task["id"])
            is_long = bool(task.get("long_gt_48") or len(task.get("ref_tokens") or []) > 48)
            if is_long:
                long_ids.add(tid)
            pub_cases = list(task.get("public_cases") or [])
            hid_cases = list(task.get("hidden_cases") or [])
            assert pub_cases and hid_cases, f"Task {tid} missing disjoint public/hidden cases"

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

            # Public-only selection for all 6 arms (hidden_cases strictly NOT touched yet!).
            m_g, ev_g = scored_12[0]
            m_8, ev_8 = _select_best_public(scored_12[:8])
            m_12, ev_12 = _select_best_public(scored_12)

            r_blind = run_general_trace_repair(
                _eval_pub, m_8, pub_cases, strategy="blind", max_edits=4
            )
            r_trace4 = run_general_trace_repair(
                _eval_pub, m_8, pub_cases, strategy="trace_directed", max_edits=4
            )
            r_trace6 = run_general_trace_repair(
                _eval_pub, m_12, pub_cases, strategy="trace_directed", max_edits=6
            )

            chosen: dict[str, tuple[dict[str, Any] | None, bool, int]] = {
                "flat_greedy": (m_g, bool(ev_g["all_passed"]), 0),
                "flat_bo8": (m_8, bool(ev_8["all_passed"]), 0),
                "flat_bo12": (m_12, bool(ev_12["all_passed"]), 0),
                "equal_budget_bo8_plus_4_blind": (
                    r_blind["selected_ir"],
                    bool(r_blind["repaired_public_passed"]),
                    int(r_blind["edits_tried"]),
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

            # Isolated final hidden-case scoring.
            per_arm_hid: dict[str, bool] = {}
            for a_name, (mod_a, pub_ok, n_ed) in chosen.items():
                hid_ok = (
                    bool(pool.eval_cases_detailed(mod_a, hid_cases).get("all_passed", False))
                    if isinstance(mod_a, dict)
                    else False
                )
                arm_pub[a_name][tid] = pub_ok
                arm_hid[a_name][tid] = hid_ok
                arm_edits_total[a_name] += n_ed
                if (
                    a_name.endswith(("_blind", "_trace"))
                    and pub_ok
                    and (
                        (a_name == "equal_budget_bo8_plus_4_blind" and not ev_8["all_passed"])
                        or (a_name == "equal_budget_bo8_plus_4_trace" and not ev_8["all_passed"])
                        or (a_name == "bo12_plus_6_trace" and not ev_12["all_passed"])
                    )
                ):
                    arm_repairs_pub[a_name] += 1
                if pub_ok and not hid_ok:
                    arm_wrong_accepts[a_name] += 1
                per_arm_hid[a_name] = hid_ok

            if (
                r_trace4["edits_tried"] > 0
                or r_trace6["edits_tried"] > 0
                or r_blind["edits_tried"] > 0
            ):
                task_records.append(
                    {
                        "task_id": tid,
                        "family": str(task.get("family", "")),
                        "p2_split": fam_to_split.get(str(task.get("family", "")), "unknown"),
                        "long_gt_48": is_long,
                        "flat_bo8_hid": per_arm_hid["flat_bo8"],
                        "flat_bo12_hid": per_arm_hid["flat_bo12"],
                        "blind4_applied": r_blind["applied_edit"],
                        "blind4_hid": per_arm_hid["equal_budget_bo8_plus_4_blind"],
                        "trace4_trap_kind": r_trace4["trap_kind"],
                        "trace4_applied": r_trace4["applied_edit"],
                        "trace4_hid": per_arm_hid["equal_budget_bo8_plus_4_trace"],
                        "trace6_applied": r_trace6["applied_edit"],
                        "trace6_hid": per_arm_hid["bo12_plus_6_trace"],
                    }
                )

            if (idx + 1) % 20 == 0 or idx + 1 == len(tasks):
                print(
                    f"  [p1a-frozen] {idx + 1}/{len(tasks)} "
                    f"g={sum(arm_hid['flat_greedy'].values())} "
                    f"bo8={sum(arm_hid['flat_bo8'].values())} "
                    f"bo12={sum(arm_hid['flat_bo12'].values())} "
                    f"eq_blind={sum(arm_hid['equal_budget_bo8_plus_4_blind'].values())} "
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
            "tasks": len(tasks),
            "summary": summary,
            "repaired_or_attempted_tasks": task_records,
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
                commit_message=f"feat(p1a): frozen {args.backbone} AlgoBench_v1 repair eval",
            )
            print(
                f"  [results-upload] -> {args.hf_results_repo}/{args.hf_results_path}", flush=True
            )
        return result
    finally:
        pool.close()


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--backbone", default="Qwen/Qwen3-4B")
    parser.add_argument("--layer-split", type=int, default=18)
    parser.add_argument("--ir-vocab-version", choices=["v4", "v5"], default="v5")
    parser.add_argument("--hf-model-repo", default="swolf616/vectorcompiler-v13")
    parser.add_argument("--hf-ckpt-path", default="qwen3_4b_v92_v5_sft.safetensors")
    parser.add_argument("--hf-results-repo", default="swolf616/vectorcompiler-data-v13")
    parser.add_argument(
        "--hf-results-path", default="research_v1/p1a_4b_v92_algobench160_repair_results.json"
    )
    parser.add_argument("--data-dir", type=Path, default=Path("/vcdata"))
    parser.add_argument("--native-bin-subdir", default="bin_v90")
    parser.add_argument("--disable-native-accel", action="store_true")
    parser.add_argument("--self-test", action="store_true")
    parser.add_argument("--self-test-first", action="store_true")
    args = parser.parse_args()

    if args.self_test:
        _run_self_test()
        return 0
    if args.self_test_first:
        _run_self_test()
    _run_gpu_eval(args)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
