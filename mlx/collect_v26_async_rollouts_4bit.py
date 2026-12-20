#!/usr/bin/env python3
"""Collect real 4-bit quantized serving rollouts with exact masked `behavior_logps` for `v26`.

Runs locally on Apple Silicon MLX (`$0.00` HF spend) with `Qwen3-14B-4bit` + a
`qwen25_native_wasm_head_v1` checkpoint, executing `K` FULL rollouts per prompt
(no early stop on first pass!) using 2-wave FLEx failure repulsion, verifying each
candidate in Wasmtime, and saving `RolloutGroup` JSONL via `AsyncReplayBuffer`.
"""

from __future__ import annotations

import argparse
import collections
import json
import random
import sys
import time
from pathlib import Path
from typing import Any

import mlx.core as mx
import numpy as np

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT / "mlx") not in sys.path:
    sys.path.insert(0, str(ROOT / "mlx"))
if str(ROOT / "sdk" / "python") not in sys.path:
    sys.path.insert(0, str(ROOT / "sdk" / "python"))

from train_contextual_adapter import Qwen25CoderExtractor  # noqa: E402
from train_native_wasm_head_7b import (  # noqa: E402
    _apply_flex_logits,
    _extract_h20_sequences,
    _load_native_head_checkpoint,
    _masked_sample,
    _query_mask_valid_ids,
    _score_cases_partial,
)
from train_typed_v2 import TYPED_BOS_ID, TYPED_VOCAB_NAMES  # noqa: E402
from vectorcompiler import (  # noqa: E402
    AsyncReplayBuffer,
    ManifoldClient,
    MaskOracle,
    RolloutGroup,
    RolloutTrajectory,
)
from vectorcompiler.prompt_conditioning import format_row_prompt  # noqa: E402


def _masked_log_prob(logits_np: np.ndarray, valid_ids: list[int], pick_id: int) -> float:
    """Compute exact unmodified masked `log_softmax(logits[valid_ids])[pick_id]` in float64."""
    vals = np.array([float(logits_np[vid]) for vid in valid_ids], dtype=np.float64)
    vmax = float(np.max(vals))
    lse = vmax + float(np.log(np.sum(np.exp(vals - vmax))))
    return float(logits_np[pick_id]) - lse


def _load_pool(path: Path, *, max_tasks: int, seed: int) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    with path.open("r", encoding="utf-8") as fh:
        for line in fh:
            s = line.strip()
            if not s:
                continue
            r = json.loads(s)
            if r.get("cases") and r.get("prompt"):
                rows.append(r)
    rng = random.Random(seed)
    rng.shuffle(rows)
    return rows[:max_tasks] if max_tasks > 0 else rows


def _collect_group_rollouts(
    *,
    model: Any,
    ext: Qwen25CoderExtractor,
    oracle: MaskOracle,
    mc: ManifoldClient,
    h_np: np.ndarray,
    row: dict[str, Any],
    group_size: int,
    temperature: float,
    flex_alpha: float,
    max_gen_len: int,
    spiral_penalty: float,
    rng: np.random.Generator,
) -> list[RolloutTrajectory]:
    sig_id = int(row.get("sig_id", 0))
    param_types = [str(x) for x in (row.get("param_types") or ["i32"])]
    result_type = str(row.get("result_type") or "i32")
    locs = [str(x) for x in (row.get("locals") or [])]
    has_memory = bool(row.get("has_memory") or row.get("memory_pages") is not None)
    helpers = row.get("helpers") or None
    imports = row.get("imports") or None
    cases = list(row.get("cases") or [])
    gold_len = len(row.get("ids") or []) or 32

    h_mx = mx.array(h_np[None, :, :], dtype=mx.float16)
    init_logits, base_kv, base_offset = model.forward_kv_prefill(h_mx, sig_id, [TYPED_BOS_ID], ext)
    mx.eval(init_logits, base_kv)
    init_np = np.asarray(init_logits[0], dtype=np.float32)

    fail_trie: dict[tuple[int, ...], dict[int, int]] = collections.defaultdict(
        lambda: collections.defaultdict(int)
    )
    step_fail_counts: dict[int, dict[int, int]] = collections.defaultdict(
        lambda: collections.defaultdict(int)
    )
    total_fails = 0
    g1 = max(1, group_size // 2)
    trajs: list[RolloutTrajectory] = []

    def _run_one(
        *,
        temp: float,
        alpha_eff: float,
        attempt_kind: str,
    ) -> tuple[RolloutTrajectory, list[int]]:
        logits_np = init_np
        kv_cur = base_kv
        offset = base_offset
        tok_ids: list[int] = []
        tok_names: list[str] = []
        beh_lps: list[float] = []
        for step_idx in range(max_gen_len):
            valid_ids, _ = _query_mask_valid_ids(
                oracle,
                tok_names,
                param_types=param_types,
                result_type=result_type,
                locs=locs,
                has_memory=has_memory,
                helpers=helpers,
                imports=imports,
            )
            if not valid_ids:
                break
            in_bounds = [vid for vid in valid_ids if vid < len(logits_np)]
            if not in_bounds:
                break
            sample_logits = logits_np
            if alpha_eff > 0.0 and total_fails > 0:
                sample_logits = _apply_flex_logits(
                    logits_np,
                    in_bounds,
                    tuple(tok_ids),
                    step_idx,
                    fail_trie,
                    step_fail_counts,
                    total_fails,
                    flex_alpha=alpha_eff,
                )
            pick = _masked_sample(sample_logits, in_bounds, rng, temp)
            # Record EXACT unmodified 4-bit masked policy log-prob for off-policy TIS!
            beh_lps.append(_masked_log_prob(logits_np, in_bounds, pick))
            tok_ids.append(pick)
            tname = TYPED_VOCAB_NAMES[pick]
            tok_names.append(tname)
            if tname == "return":
                break
            if step_idx + 1 >= max_gen_len:
                break
            nxt_logits, kv_cur = model.forward_kv_step(pick, kv_cur, offset, ext)
            mx.eval(nxt_logits)
            logits_np = np.asarray(nxt_logits, dtype=np.float32)
            offset += 1

        terminated = bool(tok_names and tok_names[-1] == "return")
        _, mod = _query_mask_valid_ids(
            oracle,
            tok_names,
            param_types=param_types,
            result_type=result_type,
            locs=locs,
            has_memory=has_memory,
            helpers=helpers,
            imports=imports,
        )
        ok, pass_frac = (
            _score_cases_partial(mc, mod, cases) if isinstance(mod, dict) else (False, 0.0)
        )
        if not terminated and spiral_penalty > 0.0:
            rew = -spiral_penalty
            ok = False
        elif ok:
            rew = 1.0 + (0.05 if len(tok_ids) <= gold_len else 0.0)
        elif pass_frac > 0.0:
            rew = 0.25 * pass_frac
        else:
            rew = 0.0
        traj = RolloutTrajectory(
            token_ids=tuple(tok_ids),
            behavior_logps=tuple(beh_lps),
            reward=float(rew),
            passed=bool(ok),
            terminated=terminated,
            attempt_kind=attempt_kind,
        )
        return traj, tok_ids

    wave1_fails: list[list[int]] = []
    for idx in range(group_size):
        if idx == 0:
            tr, sq = _run_one(temp=0.0, alpha_eff=0.0, attempt_kind="greedy")
        elif idx < g1:
            tr, sq = _run_one(temp=temperature, alpha_eff=0.0, attempt_kind="wave1_sample")
        else:
            tr, sq = _run_one(
                temp=min(0.95, temperature * 1.15),
                alpha_eff=flex_alpha,
                attempt_kind="wave2_flex",
            )
        trajs.append(tr)
        if not tr.passed:
            if idx < g1:
                wave1_fails.append(sq)
            else:
                total_fails += 1
                for st, tid in enumerate(sq):
                    fail_trie[tuple(sq[:st])][tid] += 1
                    step_fail_counts[st][tid] += 1
        if idx == g1 - 1 and wave1_fails:
            for fsq in wave1_fails:
                total_fails += 1
                for st, tid in enumerate(fsq):
                    fail_trie[tuple(fsq[:st])][tid] += 1
                    step_fail_counts[st][tid] += 1
    return trajs


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Collect 4-bit serving actor rollouts with behavior_logps for v26 REINFORCE-K"
    )
    parser.add_argument("--model-dir", type=Path, default=Path("/tmp/vc-cache/qwen3-14b-4bit"))
    parser.add_argument(
        "--head-ckpt", type=Path, default=Path("/tmp/vc-cache/v17/qwen3_14b_v17_sft.safetensors")
    )
    parser.add_argument(
        "--rl-pool",
        type=Path,
        default=Path("/tmp/vc-cache/v26_tmp/v17/v17_artrl_ood_rl_pool.jsonl"),
    )
    parser.add_argument("--binary", type=Path, default=ROOT / "target" / "release" / "manifold")
    parser.add_argument("--max-tasks", type=int, default=160)
    parser.add_argument("--group-size", type=int, default=8)
    parser.add_argument("--temperature", type=float, default=0.65)
    parser.add_argument("--flex-alpha", type=float, default=2.0)
    parser.add_argument("--max-gen-len", type=int, default=96)
    parser.add_argument("--spiral-penalty", type=float, default=0.25)
    parser.add_argument("--seed", type=int, default=26042)
    parser.add_argument("--policy-version", type=int, default=17)
    parser.add_argument(
        "--out",
        type=Path,
        default=Path("/tmp/vc-cache/v26_tmp/v26_async_4bit_rollouts.jsonl"),
    )
    args = parser.parse_args()

    t0 = time.perf_counter()
    rows = _load_pool(args.rl_pool, max_tasks=args.max_tasks, seed=args.seed)
    print(
        f"Loaded {len(rows)} tasks from {args.rl_pool.name} (group_size={args.group_size}, "
        f"temp={args.temperature}, flex_alpha={args.flex_alpha})",
        flush=True,
    )

    ext = Qwen25CoderExtractor(args.model_dir)
    model, meta = _load_native_head_checkpoint(args.head_ckpt, ext)
    layer_split = int(meta["layer_split"])
    cond_mode = str(meta.get("prompt_conditioning", "none"))
    max_prompt_len = int(meta.get("max_prompt_len", 96))
    print(
        f"Loaded 4-bit backbone {args.model_dir.name} + {args.head_ckpt.name} "
        f"(split={layer_split}/{meta['n_layers']}, cond={cond_mode}, max_p={max_prompt_len})",
        flush=True,
    )

    cond_prompts = [format_row_prompt(r, cond_mode) for r in rows]
    unique_prompts = sorted(set(cond_prompts))
    t_ext = time.perf_counter()
    h_seqs = _extract_h20_sequences(
        ext,
        unique_prompts,
        layer_split=layer_split,
        batch_size=12,
        max_enc_len=max_prompt_len,
        truncate_left=(cond_mode == "none"),
    )
    h_map = dict(zip(unique_prompts, h_seqs, strict=True))
    print(
        f"Extracted H_{layer_split} for {len(unique_prompts)} prompts in "
        f"{time.perf_counter() - t_ext:.1f}s",
        flush=True,
    )

    rng = np.random.default_rng(args.seed)
    buf = AsyncReplayBuffer(capacity=max(4096, len(rows) + 64))
    oracle = MaskOracle(binary=args.binary)
    mc = ManifoldClient(binary=args.binary)
    try:
        for i, row in enumerate(rows):
            h_np = h_map[cond_prompts[i]]
            trajs = _collect_group_rollouts(
                model=model,
                ext=ext,
                oracle=oracle,
                mc=mc,
                h_np=h_np,
                row=row,
                group_size=args.group_size,
                temperature=args.temperature,
                flex_alpha=args.flex_alpha,
                max_gen_len=args.max_gen_len,
                spiral_penalty=args.spiral_penalty,
                rng=rng,
            )
            raw_mp = row.get("memory_pages")
            grp = RolloutGroup(
                prompt=str(row["prompt"]),
                sig_id=int(row.get("sig_id", 0)),
                param_types=tuple(str(x) for x in (row.get("param_types") or ["i32"])),
                result_type=str(row.get("result_type") or "i32"),
                locals=tuple(str(x) for x in (row.get("locals") or [])),
                has_memory=bool(row.get("has_memory") or raw_mp is not None),
                memory_pages=int(raw_mp) if raw_mp is not None else None,
                helpers=tuple(dict(h) for h in (row.get("helpers") or [])),
                imports=tuple(dict(im) for im in (row.get("imports") or [])),
                cases=tuple(dict(c) for c in (row.get("cases") or [])),
                family=str(row.get("family", "mixed")),
                trajectories=tuple(trajs),
                actor_model=args.model_dir.name,
                actor_ckpt=args.head_ckpt.name,
                policy_version=args.policy_version,
            )
            buf.add_group(grp)
            if (i + 1) % 20 == 0 or (i + 1) == len(rows):
                st = buf.stats()
                print(
                    f"  [{i + 1:03d}/{len(rows)}] mixed={st['mixed_groups']} "
                    f"pass={st['all_pass_groups']} fail={st['all_fail_groups']} "
                    f"mean_pass={st['mean_pass_rate']:.3f} ({time.perf_counter() - t0:.1f}s)",
                    flush=True,
                )
    finally:
        oracle.close()
        mc.close()

    n_saved = buf.save_jsonl(args.out)
    final_stats = buf.stats()
    final_stats["saved_groups"] = n_saved
    final_stats["elapsed_s"] = round(time.perf_counter() - t0, 2)
    final_stats["out_bytes"] = args.out.stat().st_size
    print(f"DONE: {json.dumps(final_stats)}", flush=True)


if __name__ == "__main__":
    main()
