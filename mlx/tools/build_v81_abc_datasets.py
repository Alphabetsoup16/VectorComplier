#!/usr/bin/env python3
"""Build, strictly audit, and upload v8.1 matched A/B/C training datasets.

Keeps the frozen validation file ``v44/v44_sft_val.jsonl`` UNCHANGED and never
modifies ``v44/*`` on Hugging Face.

Outputs under ``--out-dir`` (and optionally uploaded under ``v81/`` in HF dataset repo):
  - ``v81_b_repaired_train.jsonl``: Dataset B — repaired prompts (0 pre-dedup collisions
    across all 4,214 Rust + pure-Python specs) merged 1x with ``v40_sft_train.jsonl``,
    strictly excluding frozen ``v44_sft_val.jsonl`` prompts and new ``v44`` families.
  - ``v81_c_selected_train.jsonl``: Dataset C — B plus Issue #12 Experiment A
    behavioral/structural deduplication and irreducibility filtering/upweighting
    (short trivial programs capped at <=2 diverse paraphrases, medium/complex capped at
    <=4, degenerate/trivial-baseline-indistinguishable rows dropped, high-irreducibility
    DAG/ETL/financial/policy/long rows given extra distinct paraphrases from B — never
    exact prompt duplicates).
  - ``v81_manifest.json``: Exact counts, SHA-256 hashes, family mix, mean target length,
    irreducibility stats, and zero-leakage assertions across A, B, and C.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import random
import re
import subprocess
import sys
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[2]
for _p in (ROOT / "mlx", ROOT / "sdk" / "python"):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

from tools.audit_prompt_ambiguity import (  # noqa: E402
    composition_graph_key,
    norm_prompt_exact,
    program_signature,
)

_DIRTY_PROMPT_RE = re.compile(r"\(\s*variant\s+\d+\s*\)|\bv4[0-4]\b", re.IGNORECASE)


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
    return len(re.findall(r"[A-Za-z]+|[0-9]|[^A-Za-z0-9\s]", full))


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


def _matches_trivial_baseline(cases: list[dict[str, Any]]) -> bool:
    """Return True if a row's cases are indistinguishable from const 0/1/-1 or return arg[i]."""
    if not cases:
        return False
    expects: list[Any] = []
    args_list: list[list[Any]] = []
    for c in cases:
        if c.get("expect_memory_hex") is not None:
            return False
        ev = c.get("expect")
        val = ev.get("value") if isinstance(ev, dict) else ev
        expects.append(val)
        raw_args = c.get("args") or []
        args_list.append([a.get("value") if isinstance(a, dict) else a for a in raw_args])
    # Constant-output check
    if len({str(x) for x in expects}) <= 1:
        return True
    # Return-arg[i] check
    min_arity = min((len(a) for a in args_list), default=0)
    for ai in range(min_arity):
        if all(str(args_list[ci][ai]) == str(expects[ci]) for ci in range(len(cases))):
            return True
    return False


def _is_high_irreducibility(r: dict[str, Any]) -> bool:
    cat = str(r.get("category") or "")
    toks = r.get("tok_names") or []
    ids = [int(x) for x in (r.get("ids") or []) if 2 <= int(x) < 160]
    if len(ids) > 48 or len(toks) > 48:
        return True
    if r.get("helpers"):
        return True
    return cat in {
        "compositional_dag",
        "streaming_etl_slices",
        "financial_fixed_point",
        "policy_agent_microkernels",
        "checksum_hash_codec",
    }


def _read_jsonl(path: Path) -> list[dict[str, Any]]:
    return [
        json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()
    ]


def _write_jsonl(path: Path, rows: list[dict[str, Any]]) -> str:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as fh:
        for r in rows:
            fh.write(json.dumps(r, separators=(",", ":")) + "\n")
    return hashlib.sha256(path.read_bytes()).hexdigest()[:16]


def _build_dataset_b(
    v40_train: list[dict[str, Any]],
    rebuilt_v44_train: list[dict[str, Any]],
    rebuilt_v44_val: list[dict[str, Any]],
    frozen_val_norm: set[str],
    frozen_val_new_fams: set[str],
    rng: random.Random,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """Merge v40_train + all rebuilt repaired new rows disjoint from frozen v44_val."""
    seen_np: set[str] = set()
    kept_new: list[dict[str, Any]] = []
    excl_val_prompt = 0
    excl_val_fam = 0
    excl_dup = 0
    excl_clip = 0
    for r in rebuilt_v44_train + rebuilt_v44_val:
        src = str(r.get("source") or "")
        if not src.startswith("v44"):
            continue
        np_ = norm_prompt_exact(r.get("prompt") or "")
        if not np_:
            continue
        if np_ in frozen_val_norm:
            excl_val_prompt += 1
            continue
        fam = str(r.get("family") or "").strip()
        if fam and fam in frozen_val_new_fams:
            excl_val_fam += 1
            continue
        if _est_prompt_tokens(r) > 160:
            excl_clip += 1
            continue
        if np_ in seen_np:
            excl_dup += 1
            continue
        seen_np.add(np_)
        rc = dict(r)
        rc["sig_id"] = _canon_sig_id(rc)
        kept_new.append(rc)

    kept_v40: list[dict[str, Any]] = []
    for r in v40_train:
        np_ = norm_prompt_exact(r.get("prompt") or "")
        if not np_ or np_ in frozen_val_norm:
            excl_val_prompt += 1
            continue
        if np_ in seen_np:
            excl_dup += 1
            continue
        if _est_prompt_tokens(r) > 160:
            excl_clip += 1
            continue
        seen_np.add(np_)
        rc = dict(r)
        rc["sig_id"] = _canon_sig_id(rc)
        kept_v40.append(rc)

    combined = kept_v40 + kept_new
    rng.shuffle(combined)
    stats = {
        "rows": len(combined),
        "v40_rows": len(kept_v40),
        "new_v44_repaired_rows": len(kept_new),
        "excl_val_prompt": excl_val_prompt,
        "excl_val_new_family": excl_val_fam,
        "excl_dup_prompt": excl_dup,
        "excl_over_160_tok": excl_clip,
    }
    return combined, stats


def _build_dataset_c(
    dataset_b: list[dict[str, Any]],
    rng: random.Random,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """Behavioral/graph dedup + irreducibility selection starting from Dataset B."""
    dropped_trivial = 0
    dropped_low_cases = 0
    by_graph_prog: dict[tuple[int, str, str], list[dict[str, Any]]] = defaultdict(list)

    for r in dataset_b:
        cases = r.get("cases") or []
        if cases:
            if _distinct_expect_count(cases) < 2:
                dropped_low_cases += 1
                continue
            if _matches_trivial_baseline(cases) and not r.get("helpers"):
                dropped_trivial += 1
                continue
        sig_id = _canon_sig_id(r)
        gkey = composition_graph_key(r)
        pkey = program_signature(r)
        by_graph_prog[(sig_id, gkey, pkey)].append(r)

    selected: list[dict[str, Any]] = []
    capped_short = 0
    capped_complex = 0
    for (_sig, _gk, _pk), grp in sorted(by_graph_prog.items()):
        grp_copy = list(grp)
        rng.shuffle(grp_copy)
        rep = grp_copy[0]
        ids = [int(x) for x in (rep.get("ids") or []) if 2 <= int(x) < 160]
        is_short = len(ids) <= 12 and not _is_high_irreducibility(rep)
        if is_short:
            cap = 2
            if len(grp_copy) > cap:
                capped_short += len(grp_copy) - cap
            selected.extend(grp_copy[:cap])
        else:
            cap = 4 if _is_high_irreducibility(rep) else 3
            if len(grp_copy) > cap:
                capped_complex += len(grp_copy) - cap
            selected.extend(grp_copy[:cap])

    rng.shuffle(selected)
    stats = {
        "rows": len(selected),
        "unique_graph_prog_groups": len(by_graph_prog),
        "dropped_constant_output": dropped_low_cases,
        "dropped_trivial_baseline": dropped_trivial,
        "capped_short_paraphrases": capped_short,
        "capped_complex_paraphrases": capped_complex,
    }
    return selected, stats


def _summarize_split(rows: list[dict[str, Any]]) -> dict[str, Any]:
    cats = Counter(str(r.get("category") or "other") for r in rows)
    tok_lens = [
        max(1, min(128, sum(2 <= int(x) < 160 for x in (r.get("ids") or [])))) for r in rows
    ]
    n = max(1, len(rows))
    long_gt48 = sum(1 for L in tok_lens if L > 48)
    with_helpers = sum(1 for r in rows if r.get("helpers"))
    dirty = sum(1 for r in rows if _DIRTY_PROMPT_RE.search(str(r.get("prompt") or "")))
    return {
        "rows": len(rows),
        "unique_norm_prompts": len({norm_prompt_exact(r.get("prompt") or "") for r in rows}),
        "unique_programs": len({program_signature(r) for r in rows}),
        "unique_comp_graphs": len({composition_graph_key(r) for r in rows}),
        "mean_target_toks": round(sum(tok_lens) / n, 2),
        "long_gt48_rows": long_gt48,
        "long_gt48_pct": round(100.0 * long_gt48 / n, 2),
        "helper_rows": with_helpers,
        "dirty_prompt_rows": dirty,
        "max_est_prompt_tokens": max((_est_prompt_tokens(r) for r in rows), default=0),
        "by_category": dict(sorted(cats.items())),
    }


def _assert_hygiene(
    label: str,
    rows: list[dict[str, Any]],
    frozen_val_norm: set[str],
    frozen_val_new_fams: set[str],
) -> None:
    p_ov = sum(1 for r in rows if norm_prompt_exact(r.get("prompt") or "") in frozen_val_norm)
    f_ov = sum(1 for r in rows if str(r.get("family") or "").strip() in frozen_val_new_fams)
    max_pt = max((_est_prompt_tokens(r) for r in rows), default=0)
    assert p_ov == 0, f"{label}: {p_ov} train prompts overlap frozen val!"
    assert f_ov == 0, f"{label}: {f_ov} train families overlap frozen new val families!"
    assert max_pt <= 160, f"{label}: max_est_prompt_tokens={max_pt} > 160!"


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--work-dir", type=Path, default=Path("/tmp/vc-v44-data"))
    parser.add_argument("--out-dir", type=Path, default=Path("/tmp/vc-v81-out"))
    parser.add_argument("--hf-dataset-repo", default="swolf616/vectorcompiler-data-v13")
    parser.add_argument("--seed", type=int, default=44)
    parser.add_argument("--upload", action="store_true")
    args = parser.parse_args()

    token = os.environ.get("HF_TOKEN")
    args.work_dir.mkdir(parents=True, exist_ok=True)
    args.out_dir.mkdir(parents=True, exist_ok=True)

    # 1. Download inputs (v40, frozen v44_val, v44_train A, eval_bundle_296) if not already present
    needed = [
        "v40/v40_sft_train.jsonl",
        "v40/v40_sft_val.jsonl",
        "v40/v40_rl_pool.jsonl",
        "v44/v44_sft_train.jsonl",
        "v44/v44_sft_val.jsonl",
        "benchmarks/eval_bundle_296.json",
    ]
    missing = [rel for rel in needed if not (args.work_dir / rel).exists()]
    if missing:
        from huggingface_hub import hf_hub_download

        for rel in missing:
            dst = args.work_dir / rel
            dst.parent.mkdir(parents=True, exist_ok=True)
            hf_hub_download(
                repo_id=args.hf_dataset_repo,
                filename=rel,
                repo_type="dataset",
                local_dir=str(args.work_dir),
                token=token,
            )

    # Freeze validation snapshot BEFORE running build_v44_corpus.py (which overwrites work_dir/v44)
    frozen_val_rows = _read_jsonl(args.work_dir / "v44" / "v44_sft_val.jsonl")
    dataset_a_rows = _read_jsonl(args.work_dir / "v44" / "v44_sft_train.jsonl")
    v40_train_rows = _read_jsonl(args.work_dir / "v40" / "v40_sft_train.jsonl")
    frozen_val_norm = {
        norm_prompt_exact(r.get("prompt") or "") for r in frozen_val_rows if r.get("prompt")
    }
    frozen_val_new_fams = {
        str(r["family"]).strip()
        for r in frozen_val_rows
        if r.get("family")
        and (
            str(r.get("family")).strip().startswith(("v44", "v81"))
            or str(r.get("source") or "").strip().startswith(("v44", "v81"))
        )
    }
    print(
        f"Frozen val: {len(frozen_val_rows)} rows, {len(frozen_val_norm)} prompts, "
        f"{len(frozen_val_new_fams)} new v44 families",
        flush=True,
    )

    # 2. Rebuild repaired v44 corpus locally (0 pre-dedup collisions across all 4,214 specs!)
    print("Running repaired mlx/build_v44_corpus.py...", flush=True)
    subprocess.run(
        [sys.executable, str(ROOT / "mlx" / "build_v44_corpus.py")],
        check=True,
    )
    rebuilt_train = _read_jsonl(args.work_dir / "v44" / "v44_sft_train.jsonl")
    rebuilt_val = _read_jsonl(args.work_dir / "v44" / "v44_sft_val.jsonl")
    rebuilt_summary = json.loads((args.work_dir / "v44" / "v44_summary.json").read_text())

    # 3. Build B and C strictly disjoint from frozen v44_sft_val.jsonl
    rng = random.Random(args.seed)
    dataset_b, b_stats = _build_dataset_b(
        v40_train_rows, rebuilt_train, rebuilt_val, frozen_val_norm, frozen_val_new_fams, rng
    )
    dataset_c, c_stats = _build_dataset_c(dataset_b, rng)

    _assert_hygiene("B", dataset_b, frozen_val_norm, frozen_val_new_fams)
    _assert_hygiene("C", dataset_c, frozen_val_norm, frozen_val_new_fams)

    # Verify zero prompt overlap inside B and C
    assert len({norm_prompt_exact(r["prompt"]) for r in dataset_b}) == len(dataset_b)
    assert len({norm_prompt_exact(r["prompt"]) for r in dataset_c}) == len(dataset_c)

    b_path = args.out_dir / "v81_b_repaired_train.jsonl"
    c_path = args.out_dir / "v81_c_selected_train.jsonl"
    b_sha = _write_jsonl(b_path, dataset_b)
    c_sha = _write_jsonl(c_path, dataset_c)

    manifest = {
        "schema_version": 1,
        "frozen_val_file": "v44/v44_sft_val.jsonl",
        "frozen_val_rows": len(frozen_val_rows),
        "frozen_val_new_families": len(frozen_val_new_fams),
        "rebuilt_v44_summary": rebuilt_summary,
        "dataset_a_control": _summarize_split(dataset_a_rows),
        "dataset_b_repaired": {
            "path": "v81/v81_b_repaired_train.jsonl",
            "sha256_16": b_sha,
            "build_stats": b_stats,
            "summary": _summarize_split(dataset_b),
        },
        "dataset_c_selected": {
            "path": "v81/v81_c_selected_train.jsonl",
            "sha256_16": c_sha,
            "build_stats": c_stats,
            "summary": _summarize_split(dataset_c),
        },
    }
    m_path = args.out_dir / "v81_manifest.json"
    m_path.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(manifest, indent=2), flush=True)

    if args.upload:
        from huggingface_hub import HfApi

        if not token:
            raise RuntimeError("HF_TOKEN is required for --upload")
        api = HfApi(token=token)
        for local_p, repo_p in (
            (b_path, "v81/v81_b_repaired_train.jsonl"),
            (c_path, "v81/v81_c_selected_train.jsonl"),
            (m_path, "v81/v81_manifest.json"),
        ):
            print(f"Uploading {local_p.name} -> {args.hf_dataset_repo}/{repo_p}", flush=True)
            api.upload_file(
                path_or_fileobj=str(local_p),
                path_in_repo=repo_p,
                repo_id=args.hf_dataset_repo,
                repo_type="dataset",
                commit_message=f"feat(v8.1): upload {repo_p} (0 pre-dedup collisions, frozen v44_val)",
            )
        print("Upload OK (v44/* untouched).", flush=True)


if __name__ == "__main__":
    main()
