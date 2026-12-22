"""Pre-deduplication prompt ambiguity and composition-graph split auditor.

CPU-only tool for Issue #12 (v8.1). Imports the pure spec builders from
``build_v44_corpus.py`` (and ``build_v44_extra_buckets.py``) without running
Wasmtime or modifying any dataset files, then detects:

1. Normalized prompts that collide across DISTINCT token sequences / helper graphs
   (before ``seen_np`` deduplication silently hides the collision).
2. Repeated underspecified ``steps`` / ``summary`` templates.
3. Composition-graph leakage between train and validation/confirmation JSONL splits.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import random
import re
import sys
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

MLX_DIR = Path(__file__).resolve().parents[1]
if str(MLX_DIR) not in sys.path:
    sys.path.insert(0, str(MLX_DIR))


def norm_prompt_exact(s: str) -> str:
    """Operator-preserving prompt normalization (matches build_v44_corpus._norm_p_exact)."""
    return re.sub(r"\s+", " ", str(s).strip().lower()).rstrip(".").strip()


def program_signature(item: dict[str, Any]) -> str:
    """Canonical program identity tuple (sig + locals + memory + helpers + tok_names)."""
    helpers_sig = json.dumps(item.get("helpers") or [], sort_keys=True, separators=(",", ":"))
    payload = {
        "param_types": list(item.get("param_types") or []),
        "result_type": str(item.get("result_type") or ""),
        "locals": list(item.get("locals") or []),
        "has_memory": bool(item.get("has_memory")),
        "helpers": helpers_sig,
        "tok_names": list(item.get("tok_names") or []),
    }
    return json.dumps(payload, sort_keys=True, separators=(",", ":"))


def composition_graph_key(item: dict[str, Any]) -> str:
    """Structural composition-graph key for blind split auditing.

    Abstracts away exact prompt wording while preserving interface types, helper
    count/types, control-flow opcode counts, and canonicalized operator multiset so
    paraphrases and equivalent-template siblings map to the same side of a split.
    """
    helpers = item.get("helpers") or []
    helper_skels: list[str] = []
    for h in helpers:
        if isinstance(h, dict):
            h_ops = sorted(
                str(n.get("op") or "") for n in (h.get("body") or []) if isinstance(n, dict)
            )
            helper_skels.append(
                f"{','.join(h.get('params') or [])}->{h.get('result')}:{','.join(h_ops)}"
            )
    toks = [str(t) for t in (item.get("tok_names") or [])]
    ctrl_ops = Counter(
        t for t in toks if t.startswith(("loop", "block", "if_", "br", "call_local"))
    )
    body_ops = Counter(
        re.sub(r"_const_\d+$", "_const_N", t)
        for t in toks
        if not t.startswith("local_get_") and not t.startswith("local_set_")
    )
    raw = json.dumps(
        {
            "pt": list(item.get("param_types") or []),
            "rt": str(item.get("result_type") or ""),
            "hm": bool(item.get("has_memory")),
            "helpers": sorted(helper_skels),
            "ctrl": dict(sorted(ctrl_ops.items())),
            "ops": dict(sorted(body_ops.items())),
        },
        sort_keys=True,
        separators=(",", ":"),
    )
    return hashlib.sha256(raw.encode("utf-8")).hexdigest()[:16]


def audit_prompt_collisions(items: list[dict[str, Any]]) -> dict[str, Any]:
    """Find normalized prompts shared by distinct programs BEFORE deduplication."""
    by_prompt: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for it in items:
        for pr in it.get("prompts") or ([it["prompt"]] if it.get("prompt") else []):
            by_prompt[norm_prompt_exact(pr)].append(it)

    collisions: list[dict[str, Any]] = []
    by_source: Counter[str] = Counter()
    by_family_prefix: Counter[str] = Counter()
    for np_, grp in sorted(by_prompt.items()):
        sigs = {program_signature(it) for it in grp}
        if len(sigs) > 1:
            fams = sorted({str(it.get("family") or "unknown") for it in grp})
            srcs = sorted({str(it.get("source") or "unknown") for it in grp})
            for s in srcs:
                by_source[s] += 1
            for f in fams:
                by_family_prefix["_".join(f.split("_")[:4])] += 1
            collisions.append(
                {
                    "norm_prompt": np_,
                    "n_rows": len(grp),
                    "n_distinct_programs": len(sigs),
                    "families": fams[:8],
                    "n_families": len(fams),
                    "sources": srcs,
                }
            )
    return {
        "total_items": len(items),
        "total_unique_norm_prompts": len(by_prompt),
        "colliding_norm_prompts": len(collisions),
        "total_colliding_rows": sum(c["n_rows"] for c in collisions),
        "by_source": dict(sorted(by_source.items())),
        "by_family_prefix": dict(by_family_prefix.most_common(20)),
        "examples": collisions[:15],
    }


def audit_composition_split(
    train_rows: list[dict[str, Any]], val_rows: list[dict[str, Any]]
) -> dict[str, Any]:
    """Check whether prompts, families, or composition graphs straddle train and val."""
    tr_p = {norm_prompt_exact(r.get("prompt") or "") for r in train_rows}
    va_p = {norm_prompt_exact(r.get("prompt") or "") for r in val_rows}
    tr_f = {str(r.get("family") or "") for r in train_rows if r.get("family")}
    va_f = {str(r.get("family") or "") for r in val_rows if r.get("family")}
    tr_g = {composition_graph_key(r) for r in train_rows}
    va_g = {composition_graph_key(r) for r in val_rows}
    tr_prog = {program_signature(r) for r in train_rows}
    va_prog = {program_signature(r) for r in val_rows}
    return {
        "train_rows": len(train_rows),
        "val_rows": len(val_rows),
        "shared_norm_prompts": len(tr_p & va_p),
        "shared_families": len(tr_f & va_f),
        "shared_exact_programs": len(tr_prog & va_prog),
        "shared_composition_graphs": len(tr_g & va_g),
        "val_composition_graphs": len(va_g),
    }


def _collect_v44_pure_spec_items(seed: int = 44) -> list[dict[str, Any]]:
    import build_v44_corpus as b44
    from build_v44_extra_buckets import (
        build_extra_dag_specs,
        build_extra_long_specs,
        build_extra_slice_specs,
        build_extra_typed_f32_i64_specs,
        build_v44_final_boost_specs,
    )

    rng = random.Random(seed)
    items = (
        b44._build_slice_and_multiarg_specs(rng)
        + build_extra_slice_specs(rng, b44.SpecItem, b44._paraphrase)
        + b44._build_dag_v44_specs(rng)
        + build_extra_dag_specs(rng, b44.SpecItem, b44._paraphrase)
        + b44._build_long_gt48_specs(rng)
        + build_extra_long_specs(rng, b44.SpecItem, b44._paraphrase)
        + b44._build_symbolic_anchor_specs(rng)
        + build_extra_typed_f32_i64_specs(rng, b44.SpecItem, b44._paraphrase)
        + build_v44_final_boost_specs(rng, b44.SpecItem, b44._paraphrase)
    )
    out: list[dict[str, Any]] = []
    for it in items:
        out.append(
            {
                "family": it.family,
                "category": it.category,
                "prompts": list(it.prompts),
                "param_types": list(it.param_types),
                "result_type": it.result_type,
                "locals": list(it.locs),
                "has_memory": bool(it.has_memory),
                "tok_names": list(it.toks),
                "helpers": list(it.helpers or []),
                "source": it.source,
            }
        )
    return out


def audit_rust_spec_collisions(seed: int = 44) -> dict[str, Any]:
    """Find normalized prompts shared by distinct Bucket A Rust specs pre-dedup."""
    import build_v44_corpus as b44
    from build_v44_extra_buckets import build_extra_rust_specs

    rng = random.Random(seed)
    specs = b44._build_v44_rust_specs(rng) + build_extra_rust_specs(
        rng, b44.RustSpecV44, b44._paraphrase, b44._expand_scalar_test_args
    )
    by_prompt: dict[str, list[tuple[str, str]]] = defaultdict(list)
    for sp in specs:
        for pr in sp.prompts:
            by_prompt[norm_prompt_exact(pr)].append((sp.name, sp.rust_sig_body))
    collisions: list[dict[str, Any]] = []
    for np_, grp in sorted(by_prompt.items()):
        srcs = {src for _, src in grp}
        if len(srcs) > 1:
            collisions.append(
                {
                    "norm_prompt": np_,
                    "n_rows": len(grp),
                    "n_distinct_programs": len(srcs),
                    "families": sorted({nm for nm, _ in grp})[:8],
                }
            )
    return {
        "total_rust_specs": len(specs),
        "total_unique_norm_prompts": len(by_prompt),
        "colliding_norm_prompts": len(collisions),
        "total_colliding_rows": sum(c["n_rows"] for c in collisions),
        "examples": collisions[:15],
    }


def _read_jsonl(path: Path) -> list[dict[str, Any]]:
    return [
        json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()
    ]


def main() -> None:
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--seed", type=int, default=44)
    cli.add_argument("--json-out", type=Path, default=None)
    cli.add_argument(
        "--check-corpus",
        nargs=2,
        metavar=("TRAIN_JSONL", "VAL_JSONL"),
        type=Path,
        default=None,
    )
    args = cli.parse_args()

    if args.check_corpus is not None:
        tr_path, va_path = args.check_corpus
        report: dict[str, Any] = {
            "prompt_collisions_train": audit_prompt_collisions(_read_jsonl(tr_path)),
            "composition_split": audit_composition_split(
                _read_jsonl(tr_path), _read_jsonl(va_path)
            ),
        }
    else:
        items = _collect_v44_pure_spec_items(seed=args.seed)
        report = audit_prompt_collisions(items)
        report["bucket_a_rust"] = audit_rust_spec_collisions(seed=args.seed)

    text = json.dumps(report, indent=2)
    if args.json_out is not None:
        args.json_out.parent.mkdir(parents=True, exist_ok=True)
        args.json_out.write_text(text + "\n", encoding="utf-8")
    print(text)


if __name__ == "__main__":
    main()
