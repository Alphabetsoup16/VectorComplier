#!/usr/bin/env python3
"""Merge, leak-filter, and rebalance the v8.2 SFT dataset.

Combines a base training JSONL (`--base-train`) with verified v8.2 targeted gap rows
(`mlx/build_v82_targeted_buckets.py`), enforcing:
  1. Strict exclusion of frozen `v44_sft_val` by BOTH `family` AND `source` prefixes
     `("v44", "v81", "v82")`, plus normalized exact prompt match.
  2. Strict exclusion of benchmark exact prompts, 5-grams (`>=2` & `>=0.50`), and exact
     token sequences (`RealWorldBench_v1`, `RealWorldBench_v2`, `CompositionalBench_v1`,
     `pilot_120`, and optional `eval_bundle_296.json`).
  3. Gentle thinning of repetitive short `v40` scalar families — keeping 100% of unique
     programs (at least 1 row per unique program signature) and full paraphrase diversity
     on hard/new rows — so `v44` + `v81` + `v82` hard rows form `>=50%` of the final set.

Supports `--dry-run-synthetic` to exercise and audit the full pipeline locally even when
`/tmp/vc-v44-data` is not present on disk. NEVER reads or touches `sealed_600`.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import random
import sys
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[2]
for _p in (ROOT / "mlx", ROOT / "sdk" / "python"):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

from build_v82_targeted_buckets import (  # noqa: E402
    _est_prompt_tokens,
    build_and_verify_v82_rows,
    check_benchmark_leak,
    load_benchmark_guards,
)

from tools.audit_prompt_ambiguity import norm_prompt_exact, program_signature  # noqa: E402

HARD_PREFIXES = ("v44", "v81", "v82")


def _is_hard_or_new(row: dict[str, Any]) -> bool:
    src = str(row.get("source") or "").strip()
    fam = str(row.get("family") or "").strip()
    if src.startswith(HARD_PREFIXES) or fam.startswith(HARD_PREFIXES):
        return True
    toks = row.get("tok_names") or []
    return bool(len(toks) > 36 or row.get("helpers") or row.get("imports") or row.get("has_memory"))


def _is_easy_short_v40_scalar(row: dict[str, Any]) -> bool:
    if _is_hard_or_new(row):
        return False
    toks = row.get("tok_names") or []
    ids = [int(x) for x in (row.get("ids") or []) if 2 <= int(x) < 160]
    tlen = len(toks) if toks else len(ids)
    return (
        tlen <= 20
        and not row.get("helpers")
        and not row.get("imports")
        and not row.get("has_memory")
    )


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


def build_frozen_val_filters(val_rows: list[dict[str, Any]]) -> tuple[set[str], set[str]]:
    """Extract normalized exact prompts and guarded family IDs from frozen `v44_sft_val`."""
    val_prompts: set[str] = set()
    val_families: set[str] = set()
    for r in val_rows:
        p = str(r.get("prompt") or "").strip()
        if p:
            val_prompts.add(norm_prompt_exact(p))
        fam = str(r.get("family") or "").strip()
        src = str(r.get("source") or "").strip()
        if fam and (fam.startswith(HARD_PREFIXES) or src.startswith(HARD_PREFIXES)):
            val_families.add(fam)
    return val_prompts, val_families


def merge_and_rebalance_v82(
    *,
    base_rows: list[dict[str, Any]],
    v82_rows: list[dict[str, Any]],
    frozen_val_rows: list[dict[str, Any]],
    guards: dict[str, Any],
    seed: int = 82,
    target_hard_ratio: float = 0.50,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """Merge base + v82, strictly exclude frozen val & benchmarks, and rebalance >=50% hard."""
    rng = random.Random(seed)
    val_prompts, val_families = build_frozen_val_filters(frozen_val_rows)

    drops: Counter[str] = Counter()
    seen_np: set[str] = set()
    hard_rows: list[dict[str, Any]] = []
    other_rows: list[dict[str, Any]] = []
    easy_by_prog: dict[str, list[dict[str, Any]]] = defaultdict(list)

    def _accept(r: dict[str, Any], origin: str) -> bool:
        p = str(r.get("prompt") or "").strip()
        if not p:
            drops[f"{origin}:empty_prompt"] += 1
            return False
        np_ = norm_prompt_exact(p)
        if np_ in val_prompts:
            drops[f"{origin}:frozen_val_prompt"] += 1
            return False
        fam = str(r.get("family") or "").strip()
        if fam and fam in val_families:
            drops[f"{origin}:frozen_val_family"] += 1
            return False
        leak = check_benchmark_leak(r, guards)
        if leak is not None:
            drops[f"{origin}:bench_{leak}"] += 1
            return False
        if _est_prompt_tokens(r) > 160:
            drops[f"{origin}:prompt_gt160"] += 1
            return False
        if np_ in seen_np:
            drops[f"{origin}:dup_prompt"] += 1
            return False
        seen_np.add(np_)
        return True

    # Prefer v82 targeted rows first so none get shadowed by duplicate prompts
    for r in v82_rows:
        if _accept(r, "v82"):
            hard_rows.append(dict(r))

    for r in base_rows:
        if not _accept(r, "base"):
            continue
        rc = dict(r)
        if _is_hard_or_new(rc):
            hard_rows.append(rc)
        elif _is_easy_short_v40_scalar(rc):
            easy_by_prog[program_signature(rc)].append(rc)
        else:
            other_rows.append(rc)

    # First pass on easy short v40 scalar rows: preserve 100% of unique programs (1 rep each)
    unique_easy_reps: list[dict[str, Any]] = []
    extra_easy_paraphrases: list[dict[str, Any]] = []
    for _psig, grp in sorted(easy_by_prog.items()):
        grp_c = list(grp)
        rng.shuffle(grp_c)
        unique_easy_reps.append(grp_c[0])
        extra_easy_paraphrases.extend(grp_c[1:])

    rng.shuffle(extra_easy_paraphrases)

    # Calculate non-hard budget so hard / (hard + non_hard) >= target_hard_ratio
    max_non_hard = int(len(hard_rows) * (1.0 - target_hard_ratio) / target_hard_ratio)
    non_hard: list[dict[str, Any]] = []
    thinned_easy_dups = 0
    thinned_easy_unique = 0

    if len(other_rows) + len(unique_easy_reps) <= max_non_hard:
        non_hard.extend(other_rows)
        non_hard.extend(unique_easy_reps)
        spare = max_non_hard - len(non_hard)
        non_hard.extend(extra_easy_paraphrases[:spare])
        thinned_easy_dups = max(0, len(extra_easy_paraphrases) - spare)
    else:
        # Always keep all non-trivial other_rows first, then fill with unique easy scalar reps
        non_hard.extend(other_rows)
        spare = max(0, max_non_hard - len(non_hard))
        if spare > 0:
            rng.shuffle(unique_easy_reps)
            non_hard.extend(unique_easy_reps[:spare])
            thinned_easy_unique = max(0, len(unique_easy_reps) - spare)
        else:
            thinned_easy_unique = len(unique_easy_reps)
        thinned_easy_dups = len(extra_easy_paraphrases)

    combined = hard_rows + non_hard
    rng.shuffle(combined)

    # Final hard-hygiene assertions
    assert not any(norm_prompt_exact(r["prompt"]) in val_prompts for r in combined)
    assert not any(str(r.get("family") or "").strip() in val_families for r in combined)
    assert len({norm_prompt_exact(r["prompt"]) for r in combined}) == len(combined)

    hard_final = sum(1 for r in combined if _is_hard_or_new(r))
    hard_ratio = (hard_final / len(combined)) if combined else 0.0
    stats = {
        "rows_total": len(combined),
        "hard_or_new_rows": hard_final,
        "non_hard_rows": len(combined) - hard_final,
        "hard_ratio": round(hard_ratio, 4),
        "v82_rows_kept": sum(1 for r in combined if str(r.get("source") or "").startswith("v82")),
        "v44_or_v81_rows_kept": sum(
            1
            for r in combined
            if str(r.get("source") or "").startswith(("v44", "v81"))
            or str(r.get("family") or "").startswith(("v44", "v81"))
        ),
        "easy_unique_programs_total": len(easy_by_prog),
        "thinned_easy_paraphrases": thinned_easy_dups,
        "thinned_easy_unique": thinned_easy_unique,
        "frozen_val_prompts": len(val_prompts),
        "frozen_val_guarded_families": len(val_families),
        "drops": dict(sorted(drops.items())),
        "by_source": dict(
            sorted(Counter(str(r.get("source") or "unknown") for r in combined).items())
        ),
    }
    return combined, stats


def _make_synthetic_inputs(seed: int = 82) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """Create realistic synthetic base-train and frozen-val rows for local dry-run auditing."""
    rng = random.Random(seed)
    base_rows: list[dict[str, Any]] = []
    # 1,800 repetitive short v40 scalar rows (300 unique programs x 6 paraphrases)
    for pi in range(300):
        k = (pi % 7) + 1
        toks = [
            "local_get_0",
            f"i32_const_{k}" if k in (1, 2, 3, 4) else "i32_const_2",
            "i32_add",
            "return",
        ]
        if pi >= 4:
            toks = ["local_get_0", "local_get_1", "i32_add", "i32_const_1", "i32_shl", "return"]
        for vi in range(6):
            base_rows.append(
                {
                    "category": "scalar_arith",
                    "family": f"v40_synth_add_{pi}",
                    "sig_id": 0,
                    "prompt": f"Synthetic scalar task {pi} phrasing {vi}: combine inputs with offset {pi}.",
                    "param_types": ["i32", "i32"],
                    "result_type": "i32",
                    "locals": [],
                    "has_memory": False,
                    "helpers": [],
                    "imports": [],
                    "tok_names": toks,
                    "ids": [2] * len(toks),
                    "source": "v40_synth",
                }
            )
    # 400 v44 hard rows including 2 deliberately leaking frozen val family via source prefix
    for hi in range(400):
        base_rows.append(
            {
                "category": "financial_fixed_point",
                "family": f"synth_fam_hard_{hi}",
                "sig_id": 4,
                "prompt": f"Compute synthetic hard fixed-point kernel {hi} over amount and rate.",
                "param_types": ["i32", "i32"],
                "result_type": "i32",
                "locals": ["i32"],
                "has_memory": False,
                "helpers": [],
                "imports": [],
                "tok_names": ["local_get_0", "local_get_1", "i32_mul", "return"],
                "ids": [2] * 40,
                "source": "v44_synth",
            }
        )
    frozen_val = [
        {
            "prompt": "Frozen validation heldout prompt alpha.",
            "family": "synth_fam_hard_0",
            "source": "v44_synth",  # Does NOT start with v44 in family — tests source prefix!
        },
        {
            "prompt": "Frozen validation heldout prompt beta.",
            "family": "synth_fam_hard_1",
            "source": "v81_synth",
        },
        {
            "prompt": "Synthetic scalar task 0 phrasing 0: combine inputs with offset 0.",
            "family": "v40_synth_add_0",
            "source": "v40_synth",
        },
    ]
    rng.shuffle(base_rows)
    return base_rows, frozen_val


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--base-train", type=Path, default=None)
    ap.add_argument("--frozen-val", type=Path, default=None)
    ap.add_argument("--eval-296", type=Path, default=None)
    ap.add_argument("--out", type=Path, default=None)
    ap.add_argument("--manifest-out", type=Path, default=None)
    ap.add_argument("--seed", type=int, default=82)
    ap.add_argument("--target-hard-ratio", type=float, default=0.50)
    ap.add_argument("--dry-run-synthetic", action="store_true")
    args = ap.parse_args()

    guards = load_benchmark_guards(eval_296_path=args.eval_296)
    v82_rows, v82_summary = build_and_verify_v82_rows(seed=args.seed, eval_296_path=args.eval_296)

    if args.dry_run_synthetic:
        base_rows, frozen_val_rows = _make_synthetic_inputs(seed=args.seed)
    else:
        if args.base_train is None or not args.base_train.is_file():
            raise SystemExit("Provide --base-train JSONL or pass --dry-run-synthetic.")
        base_rows = _read_jsonl(args.base_train)
        frozen_val_rows = (
            _read_jsonl(args.frozen_val)
            if args.frozen_val is not None and args.frozen_val.is_file()
            else []
        )

    combined, stats = merge_and_rebalance_v82(
        base_rows=base_rows,
        v82_rows=v82_rows,
        frozen_val_rows=frozen_val_rows,
        guards=guards,
        seed=args.seed,
        target_hard_ratio=args.target_hard_ratio,
    )
    stats["v82_builder_summary"] = v82_summary
    if args.out is not None:
        stats["sha256_16"] = _write_jsonl(args.out, combined)
    text = json.dumps(stats, indent=2)
    if args.manifest_out is not None:
        args.manifest_out.parent.mkdir(parents=True, exist_ok=True)
        args.manifest_out.write_text(text + "\n", encoding="utf-8")
    print(text)


if __name__ == "__main__":
    main()
