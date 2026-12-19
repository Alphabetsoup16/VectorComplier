#!/usr/bin/env python3
"""Zero-spend local `ReST-EM` self-distillation harvest for `v18`.

Runs `v17` SFT (`qwen3_14b_v17_sft.safetensors`) with shared-KV `FLEx-Bo4` (`alpha=2.2`)
over strictly unseen free-form tasks from `v17_artrl_ood_rl_pool.jsonl`, re-verifies every
passing trajectory through `MaskOracle(decode=True)` + 6-suite zero-leak digest/token
exclusions, and writes verified training rows (`source="v18_rest_em_self_distill"`).
"""

from __future__ import annotations

import argparse
import collections
import gc
import json
import random
import sys
import time
from pathlib import Path
from typing import Any

import mlx.core as mx

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT / "mlx") not in sys.path:
    sys.path.insert(0, str(ROOT / "mlx"))
if str(ROOT / "sdk" / "python") not in sys.path:
    sys.path.insert(0, str(ROOT / "sdk" / "python"))

from distill_rust_wasm_corpus import _load_all_eval_exclusions, _typed_sig_id  # noqa: E402
from train_contextual_adapter import Qwen25CoderExtractor  # noqa: E402
from train_native_wasm_head_7b import (  # noqa: E402
    MAX_SEQ_LEN,
    _decode_native_wasm_k_candidates,
    _extract_h20_sequences,
    _load_native_head_checkpoint,
    _query_mask_valid_ids,
)
from train_typed_v2 import (  # noqa: E402
    TYPED_NAME_TO_ID,
    TYPED_VOCAB_NAMES,
    _canonical_behavior_digest,
)
from vectorcompiler import ManifoldClient, MaskOracle  # noqa: E402
from vectorcompiler.mlx_runtime import load_native_wasm_head_metadata  # noqa: E402
from vectorcompiler.prompt_conditioning import format_row_prompt  # noqa: E402

DEFAULT_MODEL_DIR = Path("/tmp/vc-cache/qwen3-14b-4bit")
DEFAULT_HEAD_CKPT = Path("/tmp/vc-cache/v17/qwen3_14b_v17_sft.safetensors")
DEFAULT_POOL = Path("/tmp/vc-cache/v18_tmp/v17/v17_artrl_ood_rl_pool.jsonl")
DEFAULT_SFT_VAL = Path("/tmp/vc-cache/v18_tmp/v17/v17_sft_val.jsonl")
DEFAULT_RL_VAL = Path("/tmp/vc-cache/v18_tmp/v17/v17_pre_artrl_ood_rl_val.jsonl")
DEFAULT_OUT = Path("/tmp/vc-cache/v18_tmp/v18_rest_em_harvest.jsonl")


def _load_prompts(path: Path) -> set[str]:
    if not path.is_file():
        return set()
    return {
        str(json.loads(line).get("prompt", "")).strip().lower()
        for line in path.read_text(encoding="utf-8").splitlines()
        if line.strip()
    }


def filter_rest_em_candidates(
    pool_rows: list[dict[str, Any]],
    *,
    forb_prompts: set[str],
    forb_digests: set[tuple[int, str]],
    raw_forb_digests: set[str],
    exclude_prompts: set[str],
    max_tasks: int = 400,
    seed: int = 18042,
) -> list[dict[str, Any]]:
    """Select strictly non-colliding free-form tasks (`not r.get('ids')`) for ReST-EM harvesting."""
    out: list[dict[str, Any]] = []
    seen_p: set[str] = set()
    for r in pool_rows:
        if r.get("ids"):
            continue
        cases = r.get("cases") or []
        if not cases:
            continue
        pl = str(r.get("prompt") or "").strip().lower()
        if not pl or pl in seen_p or pl in forb_prompts or pl in exclude_prompts:
            continue
        dig = r.get("digest")
        sid = int(r.get("sig_id", 0))
        if dig and ((sid, str(dig)) in forb_digests or str(dig) in raw_forb_digests):
            continue
        seen_p.add(pl)
        out.append(r)
    rng = random.Random(seed)
    rng.shuffle(out)
    return out[:max_tasks] if max_tasks > 0 else out


def main() -> None:
    parser = argparse.ArgumentParser(description="Local zero-spend FLEx-Bo4 ReST-EM harvester")
    parser.add_argument("--model-dir", type=Path, default=DEFAULT_MODEL_DIR)
    parser.add_argument("--head-ckpt", type=Path, default=DEFAULT_HEAD_CKPT)
    parser.add_argument("--pool-jsonl", type=Path, default=DEFAULT_POOL)
    parser.add_argument("--sft-val-jsonl", type=Path, default=DEFAULT_SFT_VAL)
    parser.add_argument("--rl-val-jsonl", type=Path, default=DEFAULT_RL_VAL)
    parser.add_argument("--binary", type=Path, default=ROOT / "target" / "release" / "manifold")
    parser.add_argument("--out-jsonl", type=Path, default=DEFAULT_OUT)
    parser.add_argument("--max-tasks", type=int, default=400)
    parser.add_argument("--k", type=int, default=4)
    parser.add_argument("--flex-alpha", type=float, default=2.2)
    parser.add_argument("--extract-batch-size", type=int, default=16)
    parser.add_argument("--seed", type=int, default=18042)
    args = parser.parse_args()

    t0 = time.perf_counter()
    forb_p, forb_t, forb_d = _load_all_eval_exclusions()
    raw_forb_d = {d for _, d in forb_d}
    exclude_p = _load_prompts(args.sft_val_jsonl) | _load_prompts(args.rl_val_jsonl)

    pool_rows = [
        json.loads(line)
        for line in args.pool_jsonl.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    cands = filter_rest_em_candidates(
        pool_rows,
        forb_prompts=forb_p,
        forb_digests=forb_d,
        raw_forb_digests=raw_forb_d,
        exclude_prompts=exclude_p,
        max_tasks=args.max_tasks,
        seed=args.seed,
    )
    print(
        f"Selected {len(cands)} strictly unseen free-form tasks from {len(pool_rows)} pool rows "
        f"(excluded={len(exclude_p)} val prompts, {len(forb_p)} eval prompts)"
    )
    if not cands:
        raise RuntimeError("No ReST-EM candidate tasks found")

    head_meta = load_native_wasm_head_metadata(args.head_ckpt)
    layer_split = int(head_meta["layer_split"])
    cond_mode = str(head_meta.get("prompt_conditioning", "none"))
    max_enc_len = int(head_meta.get("max_prompt_len", 64))
    n_think = int(head_meta.get("num_think_tokens", 0))
    print(
        f"Head metadata: layer_split={layer_split} cond={cond_mode} max_enc={max_enc_len} think={n_think}"
    )

    for r in cands:
        r["_cond_prompt"] = format_row_prompt(r, cond_mode)
    prompts = [str(r["_cond_prompt"]) for r in cands]

    print(f"Loading Qwen3-14B-4bit from {args.model_dir}...")
    ext = Qwen25CoderExtractor(args.model_dir, max_layer=None)
    print(
        f"Extracting frozen H_{layer_split} for {len(prompts)} prompts (bsz={args.extract_batch_size})..."
    )
    h_list = _extract_h20_sequences(
        ext,
        prompts,
        layer_split=layer_split,
        batch_size=args.extract_batch_size,
        max_enc_len=max_enc_len,
        truncate_left=(cond_mode == "none"),
    )
    h_map = dict(zip(prompts, h_list, strict=True))
    del h_list
    gc.collect()

    ext.act_dtype = mx.bfloat16
    native_head, _ = _load_native_head_checkpoint(args.head_ckpt, ext)

    harvested: list[dict[str, Any]] = []
    drops = collections.Counter()
    by_fam: collections.Counter[str] = collections.Counter()
    solved_attempts: list[int] = []

    with (
        MaskOracle(binary=args.binary, max_body_tokens=MAX_SEQ_LEN, max_control_depth=6) as oracle,
        ManifoldClient(binary=args.binary) as mc,
    ):
        for idx, r in enumerate(cands):
            ptypes = list(r.get("param_types") or ["i32"])
            rtype = str(r.get("result_type") or "i32")
            locs = list(r.get("locals") or [])
            has_mem = bool(r.get("has_memory")) or (r.get("memory_pages") is not None)
            helps = list(r.get("helpers") or []) or None
            imps = list(r.get("imports") or []) or None
            cases = list(r.get("cases") or [])
            sid = int(r.get("sig_id", _typed_sig_id(ptypes, rtype, has_mem, bool(locs))))

            tok_ids, _mod, ok, _ms, att = _decode_native_wasm_k_candidates(
                native_head,
                ext,
                oracle,
                mc,
                h_map[str(r["_cond_prompt"])],
                sig_id=sid,
                param_types=ptypes,
                result_type=rtype,
                locs=locs,
                has_memory=has_mem,
                helpers=helps,
                imports=imps,
                cases=cases,
                k=args.k,
                flex_alpha=args.flex_alpha,
                turn2_k=0,
                seed=args.seed + idx,
            )
            if ok and tok_ids and len(tok_ids) <= MAX_SEQ_LEN:
                tok_names = [TYPED_VOCAB_NAMES[t] for t in tok_ids]
                if tuple(tok_names) in forb_t:
                    drops["eval_tok"] += 1
                else:
                    _, mod_v = _query_mask_valid_ids(
                        oracle,
                        tok_names,
                        param_types=ptypes,
                        result_type=rtype,
                        locs=locs,
                        has_memory=has_mem,
                        helpers=helps,
                        imports=imps,
                    )
                    if not isinstance(mod_v, dict):
                        drops["oracle_recheck"] += 1
                    else:
                        dig = _canonical_behavior_digest(sid, cases)
                        if (sid, dig) in forb_d or dig in raw_forb_d:
                            drops["eval_digest"] += 1
                        elif not all(t in TYPED_NAME_TO_ID for t in tok_names):
                            drops["bad_vocab"] += 1
                        else:
                            row_out = {k: v for k, v in r.items() if k != "_cond_prompt"}
                            row_out["source"] = "v18_rest_em_self_distill"
                            row_out["sig_id"] = sid
                            row_out["tok_names"] = tok_names
                            row_out["ids"] = [TYPED_NAME_TO_ID[t] for t in tok_names]
                            row_out["raw_len"] = len(tok_names)
                            row_out["macro_len"] = len(tok_names)
                            row_out["digest"] = dig
                            row_out["rest_em_attempts"] = att
                            harvested.append(row_out)
                            by_fam[str(r.get("family", "mixed"))] += 1
                            solved_attempts.append(att)
            if (idx + 1) % 50 == 0 or (idx + 1) == len(cands):
                el = time.perf_counter() - t0
                print(
                    f"  [rest-em] {idx + 1:03d}/{len(cands)} harvested={len(harvested)} "
                    f"drops={dict(drops)} ({el:.1f}s)",
                    flush=True,
                )

    args.out_jsonl.parent.mkdir(parents=True, exist_ok=True)
    with args.out_jsonl.open("w", encoding="utf-8") as fh:
        for row in harvested:
            fh.write(json.dumps(row, separators=(",", ":")) + "\n")

    summary = {
        "scanned": len(cands),
        "harvested": len(harvested),
        "solve_rate": round(len(harvested) / max(len(cands), 1), 4),
        "by_attempt": dict(sorted(collections.Counter(solved_attempts).items())),
        "by_family": dict(sorted(by_fam.items())),
        "drops": dict(drops),
        "elapsed_s": round(time.perf_counter() - t0, 2),
    }
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
