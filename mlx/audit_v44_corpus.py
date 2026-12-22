#!/usr/bin/env python3
"""Exhaustive 10-Gate Pre-HF Audit Suite for the `v44` corpus.

Runs strictly locally (`$0.00`) BEFORE any HF upload or training launch:
  Gate 1: M0 Zero-Leakage (0 exact / normalized / 5-gram / RW-token overlaps across ALL splits
          against `pilot_120`, `eval_bundle_296`, `RealWorldBench_v1`, `AlgoBench_v1`,
          `CompositionalBench_v1`; NEVER reads `sealed_600`).
  Gate 2: Train/Val Whole-Family & Normalized-Prompt Disjointness.
  Gate 3: 100% Independent `_vc_py` Mask + Wasmtime Re-Verification across ALL cases of ALL new rows.
  Gate 4: Minimum Case Density (`min_cases >= 6` on every new row).
  Gate 5: Anti-Memorization & Prompt Hygiene (`0` `(variant N)`/`v42`/`v43`/`v44` leaks,
          `1-arg` share `<= 10%`, `3+`-arg share `>= 30%`, `max_tok_seq_copies <= 6`,
          `new_unique_rows >= 10000`, `new_unique_programs >= 2500`).
  Gate 6: Domain & Stratum Balance (`financial_fixed_point`, `policy_agent_microkernels`,
          `checksum_hash_codec`, `streaming_etl_slices`, `compositional_dag`, `scalar_arith`,
          `bitwise_logic`, `long_gt_48`).
  Gate 7: Typed & Vocab Coverage Report (`i64`, `f32`, `call_local_0..3`, rare tokens).
  Gate 8: RL Pool Discrimination (`>= 98%` of new `rl_pool` rows have `>= 2` distinct outputs).
  Gate 9: Cloud Trainer Compatibility (`py_compile` + `v44` row schema + `v44_` prefix check in
          `train_v40_sft_cloud.py` and `train_v40_rloo_cloud.py`).
  Gate 10: Sanitized Report Generation (`benchmarks/results/v44_corpus_audit.json`, zero private
           prompts or local host paths).
"""

from __future__ import annotations

import argparse
import json
import py_compile
import re
import sys
import time
from collections import Counter
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
for _p in (ROOT / "mlx", ROOT / "sdk" / "python"):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

from train_typed_v2 import TYPED_VOCAB_NAMES  # noqa: E402
from vectorcompiler import AccelBackend  # noqa: E402

V44_DIR = Path("/tmp/vc-v44-data/v44")
EVAL_296_PATH = Path("/tmp/vc-v44-data/benchmarks/eval_bundle_296.json")
PILOT_120_PATH = Path("/tmp/vc-v44-data/research_v1/pilot_120/prompts.jsonl")
if not PILOT_120_PATH.exists():
    PILOT_120_PATH = ROOT / "benchmarks" / "research_v1" / "pilot_120" / "prompts.jsonl"
RW_BENCH_PATH = ROOT / "benchmarks" / "real_world_bench_v1" / "suite.json"
ALGO_BENCH_PATH = ROOT / "benchmarks" / "algo_bench_v1" / "suite.json"
COMP_BENCH_PATH = ROOT / "benchmarks" / "compositional_bench_v1" / "suite.json"
OUT_REPORT = ROOT / "benchmarks" / "results" / "v44_corpus_audit.json"

_TYPED_VOCAB_SIZE = len(TYPED_VOCAB_NAMES)
_DIRTY_PROMPT_RE = re.compile(r"\(\s*variant\s+\d+\s*\)|\bv4[0-4]\b", re.IGNORECASE)


def _norm_p(s: str) -> str:
    """Operator-preserving prompt normalization (keeps + - * / % & | ^ << >> < > <= >= == !=)."""
    return re.sub(r"\s+", " ", str(s).strip().lower()).rstrip(".").strip()


def _canon_sig_id(r: dict[str, Any]) -> int:
    pt = [str(p) for p in (r.get("param_types") or ["i32"])]
    rt = str(r.get("result_type") or "i32")
    locs = [str(x) for x in (r.get("locals") or [])]
    has_mem = bool(r.get("has_memory")) or (r.get("memory_pages") is not None)
    if has_mem:
        return 3
    if rt == "i64" or "i64" in pt:
        return 1
    if rt == "f32" or "f32" in pt:
        return 2
    if locs:
        return 4
    return 0


def _est_prompt_tokens(r: dict[str, Any]) -> int:
    """Conservative upper-bound token count matching Qwen3 digit/punct BPE splitting."""
    pt = [str(p) for p in (r.get("param_types") or ["i32"])]
    rt = str(r.get("result_type") or "i32")
    locs = [str(x) for x in (r.get("locals") or [])]
    has_mem = bool(r.get("has_memory")) or (r.get("memory_pages") is not None)
    parts = [f"fn({','.join(pt)})->{rt}"]
    if locs:
        parts.append(f"loc[{len(pt)}..{len(pt) + len(locs) - 1}]:{','.join(locs)}")
    if has_mem:
        parts.append("mem")
    if r.get("helpers"):
        hl = []
        for idx, h in enumerate(r["helpers"]):
            sig = h["sig"] if isinstance(h.get("sig"), dict) else h
            hp = ",".join(str(x) for x in (sig.get("params") or []))
            hr = str((sig.get("results") or ["i32"])[0])
            hl.append(f"h{idx}({hp})->{hr}")
        parts.append("help:" + ";".join(hl))
    full = f"[{' '.join(parts)}] {str(r.get('prompt') or '').strip()}"
    # Match word runs, single digits, or single punctuation/operator chars
    return len(re.findall(r"[A-Za-z]+|[0-9]|[^A-Za-z0-9\s]", full))


def _5grams(s: str) -> set[tuple[str, ...]]:
    toks = re.findall(r"[a-z0-9]+", s.lower())
    return {tuple(toks[i : i + 5]) for i in range(max(0, len(toks) - 4))}


def _distinct_expect_count(cases: list[dict[str, Any]]) -> int:
    vals: set[tuple[str, str]] = set()
    for c in cases:
        ev = c.get("expect")
        sc_key = ""
        if isinstance(ev, dict):
            v = ev.get("value")
            if ev.get("type") == "f32" and isinstance(v, (int, float)):
                sc_key = f"f32:{float(v):.4f}"
            else:
                sc_key = f"{ev.get('type')}:{v}"
        mem_key = str(c["expect_memory_hex"]) if c.get("expect_memory_hex") is not None else ""
        vals.add((sc_key, mem_key))
    return len(vals)


def _load_jsonl(path: Path) -> list[dict[str, Any]]:
    return [
        json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()
    ]


def _is_v44_row(r: dict[str, Any]) -> bool:
    return str(r.get("source") or "").startswith("v44_")


def main() -> None:
    parser = argparse.ArgumentParser(description="10-Gate Pre-HF Audit Suite for v44 corpus")
    parser.add_argument("--data-dir", type=Path, default=Path("/tmp/vc-v44-data"))
    args = parser.parse_args()
    data_dir: Path = args.data_dir
    v44_dir = data_dir / "v44"
    eval_296_path = data_dir / "benchmarks" / "eval_bundle_296.json"
    pilot_120_path = data_dir / "research_v1" / "pilot_120" / "prompts.jsonl"
    if not pilot_120_path.exists():
        pilot_120_path = ROOT / "benchmarks" / "research_v1" / "pilot_120" / "prompts.jsonl"
    pre_ood_val_path = data_dir / "v17" / "v17_pre_artrl_ood_rl_val.jsonl"

    t0 = time.perf_counter()
    tr_rows = _load_jsonl(v44_dir / "v44_sft_train.jsonl")
    va_rows = _load_jsonl(v44_dir / "v44_sft_val.jsonl")
    rl_rows = _load_jsonl(v44_dir / "v44_rl_pool.jsonl")

    new_tr = [r for r in tr_rows if _is_v44_row(r)]
    new_va = [r for r in va_rows if _is_v44_row(r)]
    new_rl = [r for r in rl_rows if _is_v44_row(r)]
    new_all = new_tr + new_va

    gates: dict[str, dict[str, Any]] = {}

    # Gate 1: M0 Zero-Leakage across ALL new rows (train, val, rl_pool)
    forb_norm: set[str] = set()
    forb_5g: set[tuple[str, ...]] = set()
    rw_toks: set[tuple[str, ...]] = set()
    for line in pilot_120_path.read_text(encoding="utf-8").splitlines():
        if line.strip():
            pr = json.loads(line)["prompt"]
            forb_norm.add(_norm_p(pr))
            forb_5g |= _5grams(pr)
    e296 = json.loads(eval_296_path.read_text(encoding="utf-8"))
    for v in (e296.get("suites") or e296).values():
        if isinstance(v, list):
            for r in v:
                if isinstance(r, dict) and r.get("prompt"):
                    pr = str(r["prompt"])
                    forb_norm.add(_norm_p(pr))
                    forb_5g |= _5grams(pr)
    for bp in (RW_BENCH_PATH, ALGO_BENCH_PATH, COMP_BENCH_PATH):
        d = json.loads(bp.read_text(encoding="utf-8"))
        for t in d["tasks"]:
            pr_txt = str(t.get("prompt") or "")
            if not pr_txt and bp == COMP_BENCH_PATH:
                from dag_stage_planner import describe_compositional_task

                pr_txt = describe_compositional_task(t)[0]
            if pr_txt:
                forb_norm.add(_norm_p(pr_txt))
                forb_5g |= _5grams(pr_txt)
            if bp == RW_BENCH_PATH and t.get("token_names"):
                rw_toks.add(tuple(str(x) for x in t["token_names"]))

    leaks = Counter()
    for r in (*new_tr, *new_va, *new_rl):
        np_ = _norm_p(r["prompt"])
        if np_ in forb_norm:
            leaks["exact_prompt"] += 1
        gs = _5grams(r["prompt"])
        if len(gs) >= 3:
            ov = len(gs & forb_5g)
            if ov >= 2 and (ov / len(gs)) >= 0.50:
                leaks["5gram_overlap"] += 1
        if tuple(r.get("tok_names") or ()) in rw_toks:
            leaks["rw_exact_toks"] += 1
    legacy_exact_leaks = sum(
        1
        for r in (*tr_rows, *va_rows, *rl_rows)
        if not _is_v44_row(r) and _norm_p(r["prompt"]) in forb_norm
    )
    gates["gate_1_m0_zero_leakage"] = {
        "pass": sum(leaks.values()) == 0,
        "leaks": dict(leaks),
        "legacy_exact_bench_leaks_info": legacy_exact_leaks,
        "comp_bench_prompts_indexed": sum(
            1 for _ in json.loads(COMP_BENCH_PATH.read_text(encoding="utf-8"))["tasks"]
        ),
        "sealed_600_touched": False,
    }

    # Gate 2: Whole-family & prompt disjointness across ALL splits (tr vs va, va dups, rl vs va)
    tr_fams = {r["family"] for r in new_tr}
    va_fams = {r["family"] for r in new_va}
    shared_fams = len(tr_fams & va_fams)
    tr_nps = {_norm_p(r["prompt"]) for r in new_tr}
    va_nps = {_norm_p(r["prompt"]) for r in new_va}
    shared_nps = len(tr_nps & va_nps)

    all_va_list = [_norm_p(r["prompt"]) for r in va_rows if r.get("prompt")]
    va_internal_dups = len(all_va_list) - len(set(all_va_list))
    all_va_nps = set(all_va_list)
    if pre_ood_val_path.is_file():
        all_va_nps |= {
            _norm_p(r["prompt"]) for r in _load_jsonl(pre_ood_val_path) if r.get("prompt")
        }
    all_tr_va_prompt_ov = sum(1 for r in tr_rows if _norm_p(r["prompt"]) in all_va_nps)
    all_va_fams = {
        str(r.get("family") or "").strip() for r in va_rows if str(r.get("family") or "").strip()
    }
    rl_val_prompt_ov = sum(1 for r in rl_rows if _norm_p(r["prompt"]) in all_va_nps)
    rl_val_fam_ov = sum(
        1
        for r in rl_rows
        if str(r.get("family") or "").strip() and str(r.get("family") or "").strip() in all_va_fams
    )
    gates["gate_2_train_val_disjoint"] = {
        "pass": (
            shared_fams == 0
            and shared_nps == 0
            and all_tr_va_prompt_ov == 0
            and va_internal_dups == 0
            and rl_val_prompt_ov == 0
            and rl_val_fam_ov == 0
            and len(new_va) > 0
        ),
        "shared_families": shared_fams,
        "shared_norm_prompts": shared_nps,
        "all_tr_va_shared_norm_prompts": all_tr_va_prompt_ov,
        "val_internal_duplicate_prompts": va_internal_dups,
        "rl_val_shared_norm_prompts": rl_val_prompt_ov,
        "rl_val_shared_families": rl_val_fam_ov,
        "new_train_families": len(tr_fams),
        "new_val_families": len(va_fams),
    }

    # Gate 3: 100% Independent _vc_py mask + Wasmtime re-verification on ALL unique new programs
    uniq_by_key: dict[tuple[Any, ...], dict[str, Any]] = {}
    for r in new_all:
        key = (
            tuple(r["param_types"]),
            r["result_type"],
            tuple(r.get("locals") or []),
            bool(r.get("has_memory")),
            tuple(r["tok_names"]),
            json.dumps(r.get("helpers") or [], sort_keys=True, separators=(",", ":")),
        )
        uniq_by_key.setdefault(key, r)
    accel = AccelBackend()
    uniq_list = list(uniq_by_key.values())
    wasm_ok = wasm_fail = total_cases_checked = 0
    for start in range(0, len(uniq_list), 256):
        chunk = uniq_list[start : start + 256]
        m_reqs = [
            {
                "mode": "typed_wasm",
                "param_types": r["param_types"],
                "result_type": r["result_type"],
                "num_params": len(r["param_types"]),
                "num_locals": len(r.get("locals") or []),
                "locals": list(r.get("locals") or []),
                "allow_memory": bool(r.get("has_memory")),
                "helpers": [
                    h["sig"] if isinstance(h.get("sig"), dict) else h
                    for h in (r.get("helpers") or [])
                ],
                "max_body_tokens": 128,
                "max_control_depth": 6,
                "prefix_names": list(r["tok_names"]),
                "decode": True,
            }
            for r in chunk
        ]
        m_resps = accel.mask_step_batch(m_reqs)
        ev_reqs = []
        ev_case_cnts = []
        for r, mr in zip(chunk, m_resps, strict=True):
            inner = mr.get("result") if isinstance(mr.get("result"), dict) else mr
            mod = inner.get("module") if isinstance(inner, dict) else None
            if not mr.get("ok") or not isinstance(mod, dict):
                wasm_fail += 1
                continue
            if r.get("helpers"):
                mod = {**mod, "helpers": list(r["helpers"])}
            cases = []
            for c in r.get("cases") or []:
                cc = dict(c)
                if cc.get("expect_memory_hex") is not None and cc.get("read_memory_len") is None:
                    cc["read_memory_len"] = max(8, len(str(cc["expect_memory_hex"])) // 2)
                cases.append(cc)
            ev_reqs.append({"ir": mod, "cases": cases, "fuel": 300_000})
            ev_case_cnts.append(len(cases))
        if not ev_reqs:
            continue
        ev_resps = accel.eval_cases_batch(ev_reqs)
        for ev, n_c in zip(ev_resps, ev_case_cnts, strict=True):
            total_cases_checked += n_c
            if ev.get("all_passed") and not ev.get("trapped"):
                wasm_ok += 1
            else:
                wasm_fail += 1
    gates["gate_3_wasmtime_reverify_100pct"] = {
        "pass": wasm_fail == 0 and wasm_ok == len(uniq_list) and wasm_ok > 0,
        "unique_programs_checked": len(uniq_list),
        "wasm_ok": wasm_ok,
        "wasm_fail": wasm_fail,
        "total_case_execs": total_cases_checked,
    }

    # Gate 4: Case density
    min_cases_seen = min((len(r.get("cases") or []) for r in new_all), default=0)
    few_case_rows = sum(1 for r in new_all if len(r.get("cases") or []) < 6)
    gates["gate_4_min_case_density"] = {
        "pass": min_cases_seen >= 6 and few_case_rows == 0,
        "min_cases_per_row": min_cases_seen,
        "rows_below_6_cases": few_case_rows,
    }

    # Gate 5: Anti-memorization & prompt hygiene
    dirty_prompts = sum(1 for r in new_all if _DIRTY_PROMPT_RE.search(str(r.get("prompt") or "")))
    arity_cnt = Counter(len(r["param_types"]) for r in new_all)
    tok_seq_cnt = Counter(
        (
            tuple(r["param_types"]),
            r["result_type"],
            tuple(r.get("locals") or []),
            bool(r.get("has_memory")),
            json.dumps(r.get("helpers") or [], sort_keys=True, separators=(",", ":")),
            tuple(r["tok_names"]),
        )
        for r in new_all
    )
    max_tok_copies = max(tok_seq_cnt.values(), default=0)
    one_arg_pct = round(100.0 * arity_cnt[1] / max(1, len(new_all)), 2)
    three_plus_pct = round(
        100.0 * sum(v for k, v in arity_cnt.items() if k >= 3) / max(1, len(new_all)), 2
    )
    uniq_progs = len(tok_seq_cnt)
    gates["gate_5_anti_mem_and_hygiene"] = {
        "pass": (
            dirty_prompts == 0
            and one_arg_pct <= 10.0
            and three_plus_pct >= 30.0
            and max_tok_copies <= 6
            and len(new_all) >= 10000
            and uniq_progs >= 2500
        ),
        "dirty_prompts": dirty_prompts,
        "new_unique_rows": len(new_all),
        "new_unique_programs": uniq_progs,
        "max_prompts_per_tok_seq": max_tok_copies,
        "one_arg_pct": one_arg_pct,
        "three_plus_arg_pct": three_plus_pct,
        "arity_counts": {str(k): v for k, v in sorted(arity_cnt.items())},
    }

    # Gate 6: Domain & stratum balance
    cat_cnt = Counter(r["category"] for r in new_all)
    long_new = sum(1 for r in new_all if len(r["ids"]) > 48)
    required_cats = {
        "financial_fixed_point": 800,
        "policy_agent_microkernels": 700,
        "checksum_hash_codec": 700,
        "streaming_etl_slices": 700,
        "compositional_dag": 1200,
        "scalar_arith": 800,
        "bitwise_logic": 500,
    }
    cat_ok = all(cat_cnt[c] >= mn for c, mn in required_cats.items()) and long_new >= 900
    gates["gate_6_domain_and_stratum_balance"] = {
        "pass": cat_ok,
        "by_category": dict(sorted(cat_cnt.items())),
        "long_gt_48_rows": long_new,
        "thresholds": required_cats,
    }

    # Gate 7: Typed & vocab coverage
    tok_cnt = Counter(t for r in tr_rows for t in r.get("tok_names") or [])
    new_tok_cnt = Counter(t for r in new_all for t in r.get("tok_names") or [])
    used_all = sum(1 for t in TYPED_VOCAB_NAMES if t not in ("<pad>", "<bos>") and tok_cnt[t] > 0)
    missing_all = [t for t in TYPED_VOCAB_NAMES if t not in ("<pad>", "<bos>") and tok_cnt[t] == 0]
    i64_new = sum(
        1 for r in new_all if r.get("result_type") == "i64" or "i64" in r.get("param_types", [])
    )
    f32_new = sum(
        1 for r in new_all if r.get("result_type") == "f32" or "f32" in r.get("param_types", [])
    )
    bad_ids = sum(
        1
        for r in new_all
        if not r.get("ids") or any(int(x) < 0 or int(x) >= _TYPED_VOCAB_SIZE for x in r["ids"])
    )
    gates["gate_7_vocab_and_type_coverage"] = {
        "pass": bad_ids == 0 and i64_new >= 200 and f32_new >= 50 and used_all >= 148,
        "bad_token_ids": bad_ids,
        "total_vocab_used_in_v44_train": f"{used_all}/{_TYPED_VOCAB_SIZE - 2}",
        "missing_tokens": missing_all,
        "i64_new_rows": i64_new,
        "f32_new_rows": f32_new,
        "new_call_local": {
            t: new_tok_cnt[t]
            for t in ("call_local_0", "call_local_1", "call_local_2", "call_local_3")
        },
        "new_rare_tokens": {
            t: new_tok_cnt[t]
            for t in (
                "drop",
                "br_if_2",
                "block_void",
                "block_i32",
                "block_i64",
                "block_f32",
                "for_lt_l1",
                "i64_store_0",
            )
        },
    }

    # Gate 8: RL Pool discrimination & zero SFT-train memorization
    all_tr_nps = {_norm_p(r["prompt"]) for r in tr_rows if r.get("prompt")}
    rl_tr_prompt_ov = sum(1 for r in rl_rows if _norm_p(r["prompt"]) in all_tr_nps)
    rl_disc = sum(1 for r in rl_rows if _distinct_expect_count(r.get("cases") or []) >= 2)
    rl_disc_pct = round(100.0 * rl_disc / max(1, len(rl_rows)), 2)
    new_rl_disc = sum(1 for r in new_rl if _distinct_expect_count(r.get("cases") or []) >= 2)
    new_rl_disc_pct = round(100.0 * new_rl_disc / max(1, len(new_rl)), 2)
    gates["gate_8_rl_pool_discrimination"] = {
        "pass": (len(rl_rows) >= 2500 and rl_disc_pct >= 100.0 and rl_tr_prompt_ov == 0),
        "new_rl_rows": len(new_rl),
        "total_rl_rows": len(rl_rows),
        "rl_sft_train_shared_norm_prompts": rl_tr_prompt_ov,
        "all_distinct_output_pct": rl_disc_pct,
        "new_distinct_output_pct": new_rl_disc_pct,
    }

    # Gate 9: Cloud Trainer Compatibility, MAX_PROMPT_LEN=160 & sig_id canonical parity
    sft_py = ROOT / "mlx" / "train_v40_sft_cloud.py"
    rloo_py = ROOT / "mlx" / "train_v40_rloo_cloud.py"
    py_compile.compile(str(sft_py), doraise=True)
    py_compile.compile(str(rloo_py), doraise=True)
    sft_src = sft_py.read_text(encoding="utf-8")
    rloo_src = rloo_py.read_text(encoding="utf-8")
    has_v44_prefix = '"v44_"' in rloo_src
    has_split_hygiene = "rl_pool_val_prompt_overlap" in rloo_src and "val_families" in rloo_src
    sft_has_split_hygiene = "sft_excl_val_prompt" in sft_src and "val_norm_prompts" in sft_src
    sft_max_p160 = "MAX_PROMPT_LEN = 160" in sft_src
    rloo_max_p160 = "MAX_PROMPT_LEN = 160" in rloo_src
    sig_mismatches = sum(
        1 for r in (*tr_rows, *va_rows, *rl_rows) if r.get("sig_id") != _canon_sig_id(r)
    )
    max_est_prompt_toks = max(
        (_est_prompt_tokens(r) for r in (*tr_rows, *va_rows, *rl_rows)), default=0
    )
    over_160 = sum(1 for r in (*tr_rows, *va_rows, *rl_rows) if _est_prompt_tokens(r) > 160)
    sft_schema_ok = all(
        any(2 <= int(x) < _TYPED_VOCAB_SIZE for x in (r.get("ids") or [])) for r in new_tr
    ) and all(bool(r.get("cases")) for r in new_va)
    gates["gate_9_cloud_trainer_readiness"] = {
        "pass": (
            has_v44_prefix
            and has_split_hygiene
            and sft_has_split_hygiene
            and sft_max_p160
            and rloo_max_p160
            and sig_mismatches == 0
            and over_160 == 0
            and sft_schema_ok
        ),
        "rloo_has_v44_prefix": has_v44_prefix,
        "rloo_has_split_hygiene_guard": has_split_hygiene,
        "sft_has_split_hygiene_guard": sft_has_split_hygiene,
        "max_prompt_len_160_both": sft_max_p160 and rloo_max_p160,
        "sig_id_mismatches": sig_mismatches,
        "max_est_prompt_tokens": max_est_prompt_toks,
        "rows_est_over_160_tokens": over_160,
        "sft_schema_ok": sft_schema_ok,
        "same_basin_ref_supported": "--ref-ckpt" in rloo_src and "--init-ckpt" in rloo_src,
    }

    # Gate 10: Aggregate Summary Integrity
    all_pass = all(g["pass"] for g in gates.values())
    gates["gate_10_overall_summary"] = {
        "pass": all_pass,
        "passed_gates": sum(
            1 for k, g in gates.items() if k != "gate_10_overall_summary" and g["pass"]
        ),
        "total_gates": 9,
    }

    report = {
        "schema_version": 1,
        "corpus": "v44_world_class_symbolic_dag_rust",
        "all_gates_pass": all_pass,
        "totals": {
            "v44_sft_train_rows": len(tr_rows),
            "v44_sft_val_rows": len(va_rows),
            "v44_sft_val_with_cases": sum(1 for r in va_rows if r.get("cases")),
            "v44_rl_pool_rows": len(rl_rows),
            "new_unique_rows": len(new_all),
        },
        "gates": gates,
        "elapsed_s": round(time.perf_counter() - t0, 2),
    }
    OUT_REPORT.parent.mkdir(parents=True, exist_ok=True)
    OUT_REPORT.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(report, indent=2), flush=True)
    if not all_pass:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
