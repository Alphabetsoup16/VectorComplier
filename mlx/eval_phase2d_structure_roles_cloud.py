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
"""Phase 2D Diagnostic: frozen 4B `v81_b` across `loop_matrix` (roles x structure).

Evaluates 4 automatic (deployable) arms + 1 clearly segregated diagnostic-only oracle arm:
  1. `baseline`: original task prompt from `build_phase2_loop_matrix()`.
  2. `roles_only`: prompt rendered via `render_role_variants(...)['extracted_role']`.
  3. `structure_only`: original prompt + explicit loop topology hint.
  4. `both`: extracted role metadata + explicit loop topology hint.
  5. `oracle_structure_predicted_body` (`diagnostic_only: true`): reference skeleton prefix up
     to body start (first `loop_void` where representable in Macro-IR v4); frozen 4B predicts
     the remaining tokens. Never mixed into deployable totals.

Supports `--self-test` on pure CPU without `torch` or GPU downloads.
"""

from __future__ import annotations

import argparse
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

from vectorcompiler.loop_matrix import build_phase2_loop_matrix, render_role_variants  # noqa: E402

DEPLOYABLE_ARMS: tuple[str, ...] = ("baseline", "roles_only", "structure_only", "both")
REFERENCE_PREFIX_ARM = "reference_prefix_predicted_body"
LEGACY_ORACLE_ARM_ALIAS = "oracle_structure_predicted_body"
ORACLE_ARM = REFERENCE_PREFIX_ARM
ALL_ARMS: tuple[str, ...] = (*DEPLOYABLE_ARMS, ORACLE_ARM)
DIAGNOSTIC_SCHEMA_VERSION = 2

_STRUCTURE_HINTS: dict[str, str] = {
    "single_loop": "Loop topology: single_loop (one bounded loop with conditional accumulation).",
    "sequential_2pass": (
        "Loop topology: sequential_2pass "
        "(pass 1 loop reduces summary scalar, then reset index and run pass 2 loop)."
    ),
    "nested_2d": (
        "Loop topology: nested_2d "
        "(outer row loop containing an inner column loop with inner index reset each row)."
    ),
}

_BUILTIN_I32_CONSTS = frozenset({-1, 0, 1, 2, 3, 4, 8, 10, 16, 32, 100, 255})
_FACTORED_CONSTS: dict[int, tuple[str, ...]] = {
    64: ("i32_const_8", "i32_const_8", "i32_mul"),
    256: ("i32_const_16", "i32_const_16", "i32_mul"),
    512: ("i32_const_16", "i32_const_32", "i32_mul"),
}


def _structure_hint_for_item(item: dict[str, Any]) -> str:
    mk = str(item.get("multi_loop_kind") or "none")
    key = mk if mk in _STRUCTURE_HINTS else str(item.get("loop_structure") or "single_loop")
    return _STRUCTURE_HINTS[key]


def _max_local_index_in_body(body: Any) -> int:
    max_idx = -1
    if not isinstance(body, list):
        return max_idx
    for node in body:
        if not isinstance(node, dict):
            continue
        if node.get("op") in ("local_get", "local_set", "local_tee") and "index" in node:
            max_idx = max(max_idx, int(node["index"]))
        for k in ("body", "then_body", "else_body"):
            sub = _max_local_index_in_body(node.get(k))
            if sub > max_idx:
                max_idx = sub
    return max_idx


def _extract_reference_skeleton_prefix_detailed(item: dict[str, Any]) -> dict[str, Any]:
    """Translate leading Program IR v2 ops up to the first `loop_void` with truncation metadata."""
    body = list(((item.get("module") or {}).get("func") or {}).get("body") or [])
    max_loc = _max_local_index_in_body(body)
    prefix: list[str] = []
    for node in body:
        op = str(node.get("op") or "")
        if op == "loop":
            prefix.append("loop_void")
            return {
                "prefix_tokens": prefix,
                "reached_loop_void": True,
                "stop_reason": "reached_loop_void",
                "max_local_index": max_loc,
                "body_node_count": len(body),
            }
        if op == "i32_const":
            val = int(node["value"])
            if val in _BUILTIN_I32_CONSTS:
                prefix.append(f"i32_const_{val}")
            elif val in _FACTORED_CONSTS:
                prefix.extend(_FACTORED_CONSTS[val])
            else:
                return {
                    "prefix_tokens": prefix,
                    "reached_loop_void": False,
                    "stop_reason": f"unsupported_const:{val}",
                    "max_local_index": max_loc,
                    "body_node_count": len(body),
                }
        elif op in ("local_get", "local_set"):
            idx = int(node["index"])
            if 0 <= idx <= 7:
                prefix.append(f"{op}_{idx}")
            else:
                return {
                    "prefix_tokens": prefix,
                    "reached_loop_void": False,
                    "stop_reason": f"local_index_gt_7:{idx}",
                    "max_local_index": max_loc,
                    "body_node_count": len(body),
                }
        elif op in ("i32_gt_s", "i32_lt_s", "select", "i32_add", "i32_sub", "i32_mul"):
            prefix.append(op)
        else:
            return {
                "prefix_tokens": prefix,
                "reached_loop_void": False,
                "stop_reason": f"unsupported_op:{op}",
                "max_local_index": max_loc,
                "body_node_count": len(body),
            }
    return {
        "prefix_tokens": prefix,
        "reached_loop_void": False,
        "stop_reason": "end_of_body",
        "max_local_index": max_loc,
        "body_node_count": len(body),
    }


def _extract_reference_skeleton_prefix(item: dict[str, Any]) -> tuple[list[str], bool]:
    """Translate leading Program IR v2 ops up to the first `loop_void` into Macro-IR v4 tokens.

    Returns `(prefix_tokens, reached_loop_void)`. Stops before any op that cannot be represented
    in the frozen v4 160-token vocabulary (e.g. `local_set_8`).
    """
    det = _extract_reference_skeleton_prefix_detailed(item)
    return list(det["prefix_tokens"]), bool(det["reached_loop_void"])


def audit_matrix_vocab_coverage(items: list[dict[str, Any]] | None = None) -> list[dict[str, Any]]:
    """Pure-CPU audit of Phase 2 loop matrix length, local indices, and v4 prefix truncation."""
    matrix = build_phase2_loop_matrix() if items is None else items
    rows: list[dict[str, Any]] = []
    for item in matrix:
        det = _extract_reference_skeleton_prefix_detailed(item)
        rows.append(
            {
                "task_id": item["task_id"],
                "length_bucket": item["length_bucket"],
                "loop_structure": item["loop_structure"],
                "multi_loop_kind": item["multi_loop_kind"],
                "actual_ir_len": int(item["actual_ir_len"]),
                "max_local_index": int(det["max_local_index"]),
                "requested_prefix_len": len(det["prefix_tokens"]),
                "reached_loop_void": bool(det["reached_loop_void"]),
                "stop_reason": str(det["stop_reason"]),
                "v4_prefix_truncates": not bool(det["reached_loop_void"]),
            }
        )
    return rows


def build_arm_specs(items: list[dict[str, Any]] | None = None) -> dict[str, list[dict[str, Any]]]:
    """Build exact task dicts for all 4 deployable arms + 1 diagnostic-only oracle arm."""
    matrix = build_phase2_loop_matrix() if items is None else items
    by_arm: dict[str, list[dict[str, Any]]] = {arm: [] for arm in ALL_ARMS}

    for item in matrix:
        fn = item["module"]["func"]
        base_prompt = str(item["prompt"]).strip()
        role_prompt = str(
            render_role_variants(base_prompt, item["contract"])["extracted_role"]["prompt"]
        ).strip()
        struct_hint = _structure_hint_for_item(item)
        prefix_det = _extract_reference_skeleton_prefix_detailed(item)
        oracle_prefix = list(prefix_det["prefix_tokens"])
        reached_loop = bool(prefix_det["reached_loop_void"])
        prefix_stop_reason = str(prefix_det["stop_reason"])

        base_meta: dict[str, Any] = {
            "task_id": item["task_id"],
            "structure_group": item["structure_group"],
            "length_bucket": item["length_bucket"],
            "loop_structure": item["loop_structure"],
            "multi_loop_kind": item["multi_loop_kind"],
            "actual_ir_len": int(item["actual_ir_len"]),
            "param_types": list(fn["sig"]["params"]),
            "result_type": str((fn["sig"]["results"] or ["i32"])[0]),
            "locals": list(fn["locals"]),
            "has_memory": bool(item["has_memory"]),
            "memory_pages": item["module"].get("memory_pages"),
            "cases": list(item["cases"]),
        }

        arm_entries = [
            ("baseline", base_prompt, [], False, False, "prompt_only", None),
            ("roles_only", role_prompt, [], False, False, "fixture_metadata_contract", None),
            (
                "structure_only",
                f"{base_prompt} {struct_hint}",
                [],
                False,
                False,
                "fixture_metadata_loop_kind",
                None,
            ),
            (
                "both",
                f"{role_prompt} {struct_hint}",
                [],
                False,
                False,
                "fixture_metadata_contract_and_loop_kind",
                None,
            ),
            (
                REFERENCE_PREFIX_ARM,
                base_prompt,
                oracle_prefix,
                True,
                reached_loop,
                "reference_ir_prefix_forced_decode",
                LEGACY_ORACLE_ARM_ALIAS,
            ),
        ]
        for (
            arm,
            prompt_txt,
            prefix_names,
            is_diag,
            reached,
            hint_source,
            legacy_alias,
        ) in arm_entries:
            task = dict(base_meta)
            task["arm"] = arm
            task["prompt"] = prompt_txt
            task["diagnostic_only"] = is_diag
            task["hint_source"] = hint_source
            task["legacy_arm_alias"] = legacy_alias
            task["oracle_prefix_names"] = list(prefix_names)
            task["oracle_reaches_loop_void"] = reached
            task["prefix_requested_len"] = len(prefix_names)
            task["prefix_stop_reason"] = prefix_stop_reason if is_diag else "none"
            by_arm[arm].append(task)
    return by_arm


def classify_eval_failure(mod: dict[str, Any] | None, eval_detail: dict[str, Any] | None) -> str:
    """Classify outcome into solved / invalid_ir / trap_fuel / trap_oob / trap_other / wrong_output."""
    if not isinstance(mod, dict):
        return "invalid_ir"
    detail = eval_detail or {}
    if bool(detail.get("all_passed", False)):
        return "solved"
    if bool(detail.get("trapped", False)):
        reason = " ".join(
            str(detail.get(k) or "") for k in ("trap_reason", "trap_message", "error")
        ).lower()
        if "fuel" in reason or "exhaust" in reason:
            return "trap_fuel"
        if "out of bounds" in reason or "oob" in reason or "memory access" in reason:
            return "trap_oob"
        return "trap_other"
    return "wrong_output"


def summarize_arm_records(arm: str, records: list[dict[str, Any]]) -> dict[str, Any]:
    total = len(records)
    solved = sum(1 for r in records if r["outcome"] == "solved")
    valid = sum(1 for r in records if r["outcome"] != "invalid_ir")
    failure_counts: dict[str, int] = defaultdict(int)
    by_length: dict[str, dict[str, int]] = defaultdict(lambda: {"solved": 0, "total": 0})
    by_structure: dict[str, dict[str, int]] = defaultdict(lambda: {"solved": 0, "total": 0})
    by_multi_kind: dict[str, dict[str, int]] = defaultdict(lambda: {"solved": 0, "total": 0})
    for r in records:
        failure_counts[r["outcome"]] += 1
        ok = int(r["outcome"] == "solved")
        for bucket_map, key in (
            (by_length, r["length_bucket"]),
            (by_structure, r["loop_structure"]),
            (by_multi_kind, r["multi_loop_kind"]),
        ):
            bucket_map[key]["total"] += 1
            bucket_map[key]["solved"] += ok
    return {
        "arm": arm,
        "diagnostic_only": arm == REFERENCE_PREFIX_ARM,
        "legacy_arm_alias": LEGACY_ORACLE_ARM_ALIAS if arm == REFERENCE_PREFIX_ARM else None,
        "total": total,
        "valid": valid,
        "solved": solved,
        "solve_rate": round(solved / max(1, total), 5),
        "failure_counts": dict(sorted(failure_counts.items())),
        "by_length_bucket": dict(sorted(by_length.items())),
        "by_loop_structure": dict(sorted(by_structure.items())),
        "by_multi_loop_kind": dict(sorted(by_multi_kind.items())),
        "tasks": records,
    }


def _eval_task_wasmtime_detailed(
    pool: Any, mod: dict[str, Any] | None, cases: list[dict[str, Any]]
) -> dict[str, Any]:
    """Evaluate `mod` on `cases` while capturing exact trap reasons when available."""
    if not isinstance(mod, dict) or not cases:
        return {"all_passed": False, "passed": 0, "trapped": False, "trap_reason": ""}
    # Prefer MCP subprocess call when available so we capture the exact Wasmtime trap message.
    if getattr(pool, "_exec_procs", None) is not None and (
        getattr(pool, "_native", None) is None or len(pool._exec_procs) > 0
    ):
        proc = pool._exec_q.get()
        try:
            assert proc.stdin is not None and proc.stdout is not None
            passed = 0
            trapped = False
            trap_reason = ""
            for ci, c in enumerate(cases, start=10):
                raw_args = c["args"]
                typed_args = [
                    a if isinstance(a, dict) and "type" in a else {"type": "i32", "value": int(a)}
                    for a in raw_args
                ]
                payload: dict[str, Any] = {
                    "ir": mod,
                    "typed_args": typed_args,
                    "fuel": 300_000,
                    "link_builtin": bool(mod.get("imports")),
                    "trace": False,
                }
                for key in ("memory_hex", "read_memory_offset", "read_memory_len"):
                    if c.get(key) is not None:
                        payload[key] = c[key]
                exp_mem = c.get("expect_memory_hex")
                if exp_mem is not None:
                    payload["expect_memory_hex"] = str(exp_mem)
                    payload["read_memory_len"] = int(
                        c.get("read_memory_len") or max(8, len(str(exp_mem)) // 2)
                    )
                req = {
                    "jsonrpc": "2.0",
                    "id": ci,
                    "method": "tools/call",
                    "params": {"name": "manifold_run", "arguments": payload},
                }
                proc.stdin.write(json.dumps(req, separators=(",", ":")) + "\n")
                proc.stdin.flush()
                line = proc.stdout.readline()
                if not line:
                    continue
                res = json.loads(line).get("result") or {}
                out = res.get("structuredContent")
                if not isinstance(out, dict):
                    for item in res.get("content") or []:
                        if isinstance(item, dict) and item.get("type") == "text":
                            try:
                                out = json.loads(item["text"])
                                break
                            except Exception:
                                pass
                if not isinstance(out, dict):
                    continue
                if not out.get("ok") or out.get("trapped"):
                    if out.get("trapped"):
                        trapped = True
                        trap_reason = str(
                            out.get("trap_reason") or out.get("error") or out.get("message") or ""
                        )
                    continue
                got = out.get("result_scalar") or {}
                want = c.get("expect")
                gv = got.get("value")
                scalar_ok = (
                    (int(gv) == int(want["value"]))
                    if (isinstance(want, dict) and gv is not None)
                    else (gv == want)
                )
                if exp_mem is not None:
                    if scalar_ok and bool(out.get("matched_expect", False)):
                        passed += 1
                elif scalar_ok:
                    passed += 1
            return {
                "all_passed": passed == len(cases),
                "passed": passed,
                "trapped": trapped,
                "trap_reason": trap_reason,
            }
        finally:
            pool._exec_q.put(proc)
    return dict(pool.eval_cases_detailed(mod, cases))


def _decode_forced_prefix_and_complete(
    head: Any,
    h_prompt: Any,
    sig_id: int,
    task: dict[str, Any],
    pool: Any,
    *,
    prefix_names: list[str],
    vocab_names: tuple[str, ...],
    name_to_id: dict[str, int],
    max_seq_len: int,
) -> tuple[list[int], dict[str, Any] | None, dict[str, Any]]:
    """Greedy decode with `head`, forcing `prefix_names` first and returning full trace metadata."""
    import torch

    if not prefix_names:
        init_kvs, logits0, t_tot = head._prefill_kv(h_prompt, sig_id)
        tok_ids, mod = head._decode_from_kv(init_kvs, logits0, t_tot, task, pool)
        return (
            tok_ids,
            mod,
            {
                "requested_prefix_tokens": [],
                "requested_prefix_len": 0,
                "actually_forced_tokens": [],
                "actually_forced_len": 0,
                "forced_truncated": False,
                "first_rejected_token": None,
                "reached_loop_void": False,
            },
        )

    with torch.no_grad():
        init_kvs, logits, t_tot = head._prefill_kv(h_prompt, sig_id)
        kvs = list(init_kvs)
        offset = t_tot
        tok_ids = []
        tok_names: list[str] = []
        actually_forced: list[str] = []
        first_rejected: str | None = None

        def _step_token(tok_id: int) -> Any:
            nonlocal kvs, offset
            from train_v40_sft_cloud import _repeat_kv, _rotate_half

            step_x = (
                head.wasm_emb(torch.tensor([[tok_id]], device=head.device)) * head.emb_scale
            ).to(head.act_dtype)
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
                k = (
                    head._proj(hn, li, "k_proj", attn.k_proj)
                    .view(1, 1, head.n_kv_heads, head.head_dim)
                    .transpose(1, 2)
                )
                v = (
                    head._proj(hn, li, "v_proj", attn.v_proj)
                    .view(1, 1, head.n_kv_heads, head.head_dim)
                    .transpose(1, 2)
                )
                if getattr(attn, "q_norm", None) is not None:
                    q = attn.q_norm(q)
                if getattr(attn, "k_norm", None) is not None:
                    k = attn.k_norm(k)
                q = (q * cu1) + (_rotate_half(q) * su1)
                k = (k * cu1) + (_rotate_half(k) * su1)
                pk, pv = kvs[idx]
                k = torch.cat([pk, k], dim=2)
                v = torch.cat([pv, v], dim=2)
                new_kvs.append((k, v))
                n_rep = head.n_heads // head.n_kv_heads
                att = torch.nn.functional.scaled_dot_product_attention(
                    q, _repeat_kv(k, n_rep), _repeat_kv(v, n_rep), is_causal=False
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

        # Feed verified reference skeleton prefix tokens first.
        for pname in prefix_names:
            valid_ids, _ = pool.query_mask(task, tok_names, decode=False)
            pid = name_to_id.get(pname)
            if pid is None or pid not in valid_ids:
                first_rejected = pname
                break
            tok_ids.append(pid)
            tok_names.append(pname)
            actually_forced.append(pname)
            if pname == "return":
                _, mod = pool.query_mask(task, tok_names, decode=True)
                trace = {
                    "requested_prefix_tokens": list(prefix_names),
                    "requested_prefix_len": len(prefix_names),
                    "actually_forced_tokens": actually_forced,
                    "actually_forced_len": len(actually_forced),
                    "forced_truncated": first_rejected is not None
                    or len(actually_forced) < len(prefix_names),
                    "first_rejected_token": first_rejected,
                    "reached_loop_void": "loop_void" in actually_forced,
                }
                return tok_ids, mod, trace
            logits = _step_token(pid)

        # Let frozen 4B predict the remaining tokens greedily.
        for _step in range(max(0, max_seq_len - len(tok_ids))):
            valid_ids, _ = pool.query_mask(task, tok_names, decode=False)
            if not valid_ids:
                break
            best_id = max(valid_ids, key=lambda v: float(logits[v]))
            tok_ids.append(best_id)
            tname = vocab_names[best_id]
            tok_names.append(tname)
            if tname == "return":
                break
            logits = _step_token(best_id)
        _, mod = pool.query_mask(task, tok_names, decode=True)
        trace = {
            "requested_prefix_tokens": list(prefix_names),
            "requested_prefix_len": len(prefix_names),
            "actually_forced_tokens": actually_forced,
            "actually_forced_len": len(actually_forced),
            "forced_truncated": first_rejected is not None
            or len(actually_forced) < len(prefix_names),
            "first_rejected_token": first_rejected,
            "reached_loop_void": "loop_void" in actually_forced,
        }
        return tok_ids, mod, trace


def _decode_with_optional_prefix(
    head: Any,
    h_prompt: Any,
    sig_id: int,
    task: dict[str, Any],
    pool: Any,
    *,
    prefix_names: list[str],
    vocab_names: tuple[str, ...],
    name_to_id: dict[str, int],
    max_seq_len: int,
) -> tuple[list[int], dict[str, Any] | None]:
    """Greedy decode with `head`, optionally forcing `prefix_names` first (diagnostic arm)."""
    tok_ids, mod, _trace = _decode_forced_prefix_and_complete(
        head,
        h_prompt,
        sig_id,
        task,
        pool,
        prefix_names=prefix_names,
        vocab_names=vocab_names,
        name_to_id=name_to_id,
        max_seq_len=max_seq_len,
    )
    return tok_ids, mod


def _run_self_test() -> None:
    matrix = build_phase2_loop_matrix()
    assert len(matrix) == 8, f"Expected 8 matrix tasks, got {len(matrix)}"
    cells = {(m["length_bucket"], m["loop_structure"]) for m in matrix}
    assert cells == {
        ("short", "single_loop"),
        ("long", "single_loop"),
        ("short", "multi_loop"),
        ("long", "multi_loop"),
    }
    multi_kinds = {m["multi_loop_kind"] for m in matrix if m["loop_structure"] == "multi_loop"}
    assert multi_kinds == {"sequential_2pass", "nested_2d"}

    by_arm = build_arm_specs(matrix)
    assert set(by_arm.keys()) == set(ALL_ARMS)
    for arm in ALL_ARMS:
        assert len(by_arm[arm]) == 8
    for i in range(8):
        b = by_arm["baseline"][i]
        r = by_arm["roles_only"][i]
        s = by_arm["structure_only"][i]
        bo = by_arm["both"][i]
        o = by_arm[ORACLE_ARM][i]
        assert not b["diagnostic_only"] and not r["diagnostic_only"]
        assert not s["diagnostic_only"] and not bo["diagnostic_only"]
        assert o["diagnostic_only"] is True
        assert "Signature(" in r["prompt"] and "Loop topology:" not in r["prompt"]
        assert "Loop topology:" in s["prompt"] and "Signature(" not in s["prompt"]
        assert "Signature(" in bo["prompt"] and "Loop topology:" in bo["prompt"]
        assert len(o["oracle_prefix_names"]) > 0

    assert classify_eval_failure(None, None) == "invalid_ir"
    assert classify_eval_failure({"ok": True}, {"all_passed": True}) == "solved"
    assert (
        classify_eval_failure(
            {"ok": True}, {"all_passed": False, "trapped": True, "trap_reason": "out of fuel"}
        )
        == "trap_fuel"
    )
    assert (
        classify_eval_failure(
            {"ok": True},
            {"all_passed": False, "trapped": True, "trap_reason": "out of bounds memory access"},
        )
        == "trap_oob"
    )
    assert (
        classify_eval_failure(
            {"ok": True}, {"all_passed": False, "trapped": True, "trap_reason": "div by zero"}
        )
        == "trap_other"
    )
    assert (
        classify_eval_failure({"ok": True}, {"all_passed": False, "trapped": False})
        == "wrong_output"
    )
    fake_summary = summarize_arm_records(
        ORACLE_ARM,
        [
            {
                "task_id": "t1",
                "length_bucket": "short",
                "loop_structure": "single_loop",
                "multi_loop_kind": "none",
                "outcome": "solved",
            }
        ],
    )
    assert fake_summary["diagnostic_only"] is True
    assert ORACLE_ARM not in DEPLOYABLE_ARMS
    coverage = audit_matrix_vocab_coverage(matrix)
    assert len(coverage) == len(matrix)
    assert all("stop_reason" in row and "max_local_index" in row for row in coverage)
    trunc_n = sum(1 for row in coverage if row["v4_prefix_truncates"])
    print(
        f"Phase 2D self-test PASSED (matrix={len(matrix)}, arms={list(ALL_ARMS)}, "
        f"oracle_segregated=True, v4_prefix_truncated={trunc_n}/{len(matrix)}, failure_classifier=6/6)."
    )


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
        manifold_bin,
        n_mask=2,
        n_exec=2,
        prefer_native=not args.disable_native_accel,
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

        by_arm = build_arm_specs()
        deployable_results: dict[str, Any] = {}
        diagnostic_results: dict[str, Any] = {}

        for arm in ALL_ARMS:
            tasks = by_arm[arm]
            fmt_prompts = [sft_mod._format_prompt_for_active_ir(t) for t in tasks]
            h_list = sft_mod._cache_hidden_states(
                model, tokenizer, fmt_prompts, args.layer_split, device
            )
            records: list[dict[str, Any]] = []
            for idx, task in enumerate(tasks):
                prefix = list(task["oracle_prefix_names"]) if arm == ORACLE_ARM else []
                tok_ids, mod, forced_trace = _decode_forced_prefix_and_complete(
                    head,
                    h_list[idx].unsqueeze(0),
                    sft_mod._row_sig_id(task),
                    task,
                    pool,
                    prefix_names=prefix,
                    vocab_names=sft_mod.ACTIVE_VOCAB_NAMES,
                    name_to_id=sft_mod.ACTIVE_NAME_TO_ID,
                    max_seq_len=sft_mod.MAX_SEQ_LEN,
                )
                ev = _eval_task_wasmtime_detailed(pool, mod, list(task["cases"]))
                outcome = classify_eval_failure(mod, ev)
                records.append(
                    {
                        "task_id": task["task_id"],
                        "structure_group": task["structure_group"],
                        "length_bucket": task["length_bucket"],
                        "loop_structure": task["loop_structure"],
                        "multi_loop_kind": task["multi_loop_kind"],
                        "actual_ir_len": task["actual_ir_len"],
                        "pred_len": len(tok_ids),
                        "valid_ir": isinstance(mod, dict),
                        "diagnostic_only": arm == ORACLE_ARM,
                        "hint_source": task["hint_source"],
                        "prefix_requested_len": int(task["prefix_requested_len"]),
                        "prefix_stop_reason": str(task["prefix_stop_reason"]),
                        "oracle_prefix_len": len(prefix),
                        "oracle_reaches_loop_void": bool(task["oracle_reaches_loop_void"]),
                        "forced_trace": forced_trace,
                        "outcome": outcome,
                        "trap_reason": str(ev.get("trap_reason") or ""),
                    }
                )
            del h_list
            summary = summarize_arm_records(arm, records)
            print(
                f"  [phase2d:{arm}] {summary['solved']}/{summary['total']} "
                f"valid={summary['valid']} fails={summary['failure_counts']}",
                flush=True,
            )
            if arm == ORACLE_ARM:
                diagnostic_results[arm] = summary
            else:
                deployable_results[arm] = summary

        result: dict[str, Any] = {
            "protocol_version": "research_v1",
            "diagnostic_schema_version": DIAGNOSTIC_SCHEMA_VERSION,
            "diagnostic": "phase2d_structure_roles",
            "backbone": args.backbone,
            "layer_split": args.layer_split,
            "checkpoint_repo": args.hf_model_repo,
            "checkpoint_path": args.hf_ckpt_path,
            "ir_vocab_version": sft_mod.ACTIVE_IR_VOCAB_VERSION,
            "vocab_size": sft_mod.ACTIVE_VOCAB_SIZE,
            "vocab_coverage_audit": audit_matrix_vocab_coverage(),
            "deployable_arms": deployable_results,
            "diagnostic_only_arms": diagnostic_results,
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
                commit_message=(
                    f"feat(phase2d): frozen {args.backbone} structure/roles diagnostic "
                    f"({args.hf_ckpt_path})"
                ),
            )
            print(
                f"  [results-upload] -> {args.hf_results_repo}/{args.hf_results_path}",
                flush=True,
            )
        return result
    finally:
        pool.close()


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Phase 2D diagnostic evaluating frozen 4B v81_b on loop_matrix."
    )
    parser.add_argument("--backbone", default="Qwen/Qwen3-4B")
    parser.add_argument("--layer-split", type=int, default=18)
    parser.add_argument("--ir-vocab-version", choices=["v4", "v5"], default="v4")
    parser.add_argument("--hf-model-repo", default="swolf616/vectorcompiler-v13")
    parser.add_argument("--hf-ckpt-path", default="qwen3_4b_v81_b_repaired_sft.safetensors")
    parser.add_argument("--hf-results-repo", default="swolf616/vectorcompiler-data-v13")
    parser.add_argument(
        "--hf-results-path", default="research_v1/phase2d_4b_v81b_structure_roles.json"
    )
    parser.add_argument("--data-dir", type=Path, default=Path("/vcdata"))
    parser.add_argument("--native-bin-subdir", default="bin")
    parser.add_argument("--disable-native-accel", action="store_true")
    parser.add_argument("--self-test", action="store_true")
    args = parser.parse_args()

    if args.self_test:
        _run_self_test()
        return 0
    _run_gpu_eval(args)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
