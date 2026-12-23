#!/usr/bin/env python3
"""Frozen TypedBench v1 builder and pure-Rust + MLX evaluator for typed Wasm synthesis."""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import queue
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any

import mlx.core as mx
import numpy as np

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT / "sdk" / "python") not in sys.path:
    sys.path.insert(0, str(ROOT / "sdk" / "python"))
if str(ROOT / "mlx") not in sys.path:
    sys.path.insert(0, str(ROOT / "mlx"))

from typed_inference import (  # noqa: E402
    CAT_TO_SIG,
    MAX_TYPED_PREFIX_PARTS,
    MAX_TYPED_SEQ_LEN,
    TYPED_BOS_ID,
    TYPED_NAME_TO_ID,
    TYPED_PAD_ID,
    TYPED_VOCAB_NAMES,
    TypedProgramTransformerCaftV2,
    TypedProgramTransformerV2,
    TypedSpecEncoder,
    TypedSpecEncoderCaftV2,
    _ir_body_to_typed_ids,
    encode_typed_pairs_np,
    encode_typed_pairs_v2_np,
    load_typed_models,
)
from vectorcompiler import ManifoldClient, ManifoldError  # noqa: E402

CATEGORIES: tuple[str, ...] = (
    "i32_core",
    "typed_i64",
    "typed_f32",
    "memory_i32",
    "loop_i32",
)
DEFAULT_SUITE_PATH = ROOT / "benchmarks" / "typed_bench_v1" / "suite.json"


def kernel_is_heldout(name: str) -> bool:
    """Deterministic 25% holdout by SHA-256 of kernel function name."""
    return (int(hashlib.sha256(name.encode("utf-8")).hexdigest()[:8], 16) % 4) == 0


def canonical_behavior_digest(sig_id: int, cases: list[dict[str, Any]]) -> str:
    """Canonical SHA-256 over I/O cases (args, expect, memory_hex) for anti-leakage dedup."""
    norm = []
    for c in cases:
        item: dict[str, Any] = {
            "args": c.get("args", []),
            "expect": c.get("expect", {}),
        }
        if c.get("memory_hex"):
            item["memory_hex"] = str(c["memory_hex"]).lower()
        norm.append(item)
    payload = json.dumps(
        {"sig_id": int(sig_id), "cases": norm}, sort_keys=True, separators=(",", ":")
    )
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


def _normalize_ref_ir(mod: dict[str, Any]) -> dict[str, Any]:
    out = json.loads(json.dumps(mod))
    out["program_ir_version"] = 2
    out["export_name"] = "run"
    return out


def _scalar_matches(got: dict[str, Any], want: dict[str, Any]) -> bool:
    if got.get("type") != want.get("type"):
        return False
    ty = want.get("type")
    gv = got.get("value")
    wv = want.get("value")
    if gv is None or wv is None:
        return False
    if ty in ("i32", "i64"):
        return int(gv) == int(wv)
    gf = float(gv)
    wf = float(wv)
    if math.isnan(wf):
        return math.isnan(gf)
    if not math.isfinite(wf) or not math.isfinite(gf):
        return gf == wf
    return abs(gf - wf) <= 1e-5


def _load_candidate_tasks_from_kernels(
    seen_sigs: set[tuple[int, str]],
) -> dict[str, list[dict[str, Any]]]:
    by_cat: dict[str, list[dict[str, Any]]] = {c: [] for c in CATEGORIES}
    lk_path = ROOT / "benchmarks" / "typed_kernels" / "lifted_kernels.json"
    if not lk_path.is_file():
        return by_cat
    lk = json.loads(lk_path.read_text(encoding="utf-8"))
    for k in lk.get("kernels", []):
        name = str(k["name"])
        if not kernel_is_heldout(name):
            continue
        mod = _normalize_ref_ir(k["module"])
        ids: list[int] = []
        if not _ir_body_to_typed_ids(mod["func"]["body"], ids):
            continue
        if not (5 <= len(ids) <= MAX_TYPED_SEQ_LEN):
            continue
        cases = k.get("cases") or []
        if len(cases) < 6:
            continue
        cat = str(k["category"])
        if cat not in by_cat:
            continue
        sid = CAT_TO_SIG[cat]
        digest = canonical_behavior_digest(sid, cases)
        if (sid, digest) in seen_sigs:
            continue
        seen_sigs.add((sid, digest))
        split_at = min(6, len(cases) - 2) if len(cases) >= 8 else len(cases) - 2
        pub = cases[:split_at]
        hid = cases[split_at:]
        by_cat[cat].append(
            {
                "id": f"rust_{name}",
                "source": "rust_kernel",
                "name": name,
                "category": cat,
                "sig_id": sid,
                "param_types": list(k["param_types"]),
                "result_type": str(k["result_type"]),
                "locals": list(mod["func"].get("locals") or []),
                "memory_pages": mod.get("memory_pages") or (1 if k.get("has_memory") else None),
                "has_memory": bool(k.get("has_memory")),
                "has_locals": bool(mod["func"].get("locals")) or bool(k.get("has_locals")),
                "ref_ir": mod,
                "ref_tokens": [TYPED_VOCAB_NAMES[t] for t in ids],
                "ref_token_ids": ids,
                "behavior_digest": digest,
                "public_cases": pub,
                "hidden_cases": hid,
            }
        )
    return by_cat


def _load_candidate_tasks_from_eval_raw(
    raw_dir: Path,
    seen_sigs: set[tuple[int, str]],
) -> dict[str, list[dict[str, Any]]]:
    by_cat: dict[str, list[dict[str, Any]]] = {c: [] for c in CATEGORIES}
    shards = sorted(raw_dir.glob("typed_shard_*.jsonl"))
    for sp in shards:
        with sp.open("r", encoding="utf-8") as fh:
            for line in fh:
                r = json.loads(line)
                cat = str(r.get("category", ""))
                if cat not in by_cat:
                    continue
                tok_names = r.get("typed_token_names") or []
                ids = [TYPED_NAME_TO_ID[n] for n in tok_names if n in TYPED_NAME_TO_ID]
                if len(ids) != len(tok_names) or not (5 <= len(ids) <= MAX_TYPED_SEQ_LEN):
                    continue
                cases = r.get("cases") or []
                if len(cases) < 8:
                    continue
                sid = int(r["sig_id"])
                digest = canonical_behavior_digest(sid, cases)
                if (sid, digest) in seen_sigs:
                    continue
                seen_sigs.add((sid, digest))
                mod = _normalize_ref_ir(r["module"])
                # Key by stable hash so sampling across categories is deterministic and diverse
                key = hashlib.sha256(
                    f"{cat}:{sid}:{json.dumps(tok_names)}:{digest}".encode()
                ).hexdigest()
                by_cat[cat].append(
                    {
                        "_sort_key": key,
                        "id": f"eval_{cat}_{key[:10]}",
                        "source": "eval_raw",
                        "name": f"eval_{cat}_{key[:10]}",
                        "category": cat,
                        "sig_id": sid,
                        "param_types": list(r["param_types"]),
                        "result_type": str(r["result_type"]),
                        "locals": list(mod["func"].get("locals") or []),
                        "memory_pages": mod.get("memory_pages")
                        or (1 if r.get("has_memory") else None),
                        "has_memory": bool(r.get("has_memory")),
                        "has_locals": bool(mod["func"].get("locals")) or bool(r.get("has_locals")),
                        "ref_ir": mod,
                        "ref_tokens": list(tok_names),
                        "ref_token_ids": ids,
                        "behavior_digest": digest,
                        "public_cases": cases[:6],
                        "hidden_cases": cases[6:],
                    }
                )
    for cat in CATEGORIES:
        by_cat[cat].sort(key=lambda t: str(t.pop("_sort_key")))
    return by_cat


def build_suite(
    raw_dir: Path,
    out_path: Path,
    per_category: int = 12,
) -> dict[str, Any]:
    seen_sigs: set[tuple[int, str]] = set()
    kernel_cands = _load_candidate_tasks_from_kernels(seen_sigs)
    raw_cands = _load_candidate_tasks_from_eval_raw(raw_dir, seen_sigs)

    tasks: list[dict[str, Any]] = []
    counts: dict[str, int] = {}
    sources: dict[str, int] = {"rust_kernel": 0, "eval_raw": 0}
    for cat in CATEGORIES:
        picked = list(kernel_cands[cat][:per_category])
        need = per_category - len(picked)
        if need > 0:
            # Spread evenly across sorted eval_raw candidates (including f32 memory when present)
            pool = raw_cands[cat]
            if cat == "memory_i32" and need >= 2:
                f32_mem = [
                    t for t in pool if t["result_type"] == "f32" or "f32" in t["param_types"]
                ]
                i32_mem = [t for t in pool if t not in f32_mem]
                n_f32 = min(len(f32_mem), max(2, need // 3))
                step_f = max(1, len(f32_mem) // max(1, n_f32))
                chosen_f32 = [
                    f32_mem[i * step_f] for i in range(n_f32) if i * step_f < len(f32_mem)
                ]
                rem = need - len(chosen_f32)
                step_i = max(1, len(i32_mem) // max(1, rem))
                chosen_i32 = [i32_mem[i * step_i] for i in range(rem) if i * step_i < len(i32_mem)]
                picked.extend(chosen_f32)
                picked.extend(chosen_i32)
            elif pool:
                step = max(1, len(pool) // max(1, need))
                for i in range(need):
                    if i * step < len(pool):
                        picked.append(pool[i * step])
        counts[cat] = len(picked)
        for t in picked:
            sources[t["source"]] = sources.get(t["source"], 0) + 1
            tasks.append(t)

    suite_name = out_path.parent.name.replace("typed_bench_", "TypedBench_")
    suite = {
        "schema_version": 1,
        "name": suite_name,
        "min_tokens": 5,
        "task_count": len(tasks),
        "category_counts": counts,
        "source_counts": sources,
        "heldout_rust_kernels": sorted(t["name"] for t in tasks if t["source"] == "rust_kernel"),
        "tasks": tasks,
    }
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(suite, indent=2) + "\n", encoding="utf-8")
    return suite


def load_typed_pair(
    enc_path: Path, dec_path: Path
) -> tuple[
    TypedSpecEncoder | TypedSpecEncoderCaftV2,
    TypedProgramTransformerV2 | TypedProgramTransformerCaftV2,
]:
    return load_typed_models(enc_path, dec_path)


def eval_teacher_forced_tokens(
    enc: TypedSpecEncoder | TypedSpecEncoderCaftV2,
    dec: TypedProgramTransformerV2 | TypedProgramTransformerCaftV2,
    items: list[dict[str, Any]],
) -> tuple[float, dict[str, float]]:
    if not items:
        return 0.0, {}
    by_cat_hit: dict[str, int] = {c: 0 for c in CATEGORIES}
    by_cat_tot: dict[str, int] = {c: 0 for c in CATEGORIES}

    is_caft = isinstance(enc, TypedSpecEncoderCaftV2) and isinstance(
        dec, TypedProgramTransformerCaftV2
    )
    feat_fn = (
        encode_typed_pairs_v2_np
        if isinstance(enc, TypedSpecEncoderCaftV2)
        else encode_typed_pairs_np
    )
    feats_list = []
    masks_list = []
    sigs_list = []
    inps = np.full((len(items), MAX_TYPED_SEQ_LEN), TYPED_PAD_ID, dtype=np.int32)
    tgts = np.full((len(items), MAX_TYPED_SEQ_LEN), TYPED_PAD_ID, dtype=np.int32)

    for i, t in enumerate(items):
        if "feats" in t and "mask" in t:
            f, m = t["feats"], t["mask"]
        else:
            cases = t.get("public_cases") or t.get("cases") or []
            f, m = feat_fn(
                len(t["param_types"]),
                t["result_type"],
                cases,
                has_memory=bool(t.get("has_memory")),
                has_locals=bool(t.get("has_locals")),
            )
        feats_list.append(f)
        masks_list.append(m)
        sigs_list.append(int(t["sig_id"]))
        toks = t.get("ref_token_ids") or t["tokens"]
        inp_seq = [TYPED_BOS_ID, *toks[:-1]]
        inps[i, : len(inp_seq)] = inp_seq
        tgts[i, : len(toks)] = toks

    f_np = np.stack(feats_list, axis=0)
    m_np = np.stack(masks_list, axis=0)
    s_np = np.asarray(sigs_list, dtype=np.int32)

    for s in range(0, len(items), 128):
        e = min(s + 128, len(items))
        fb = mx.array(f_np[s:e])
        mb = mx.array(m_np[s:e])
        sb = mx.array(s_np[s:e])
        ib = mx.array(inps[s:e])
        if is_caft:
            assert isinstance(enc, TypedSpecEncoderCaftV2)
            assert isinstance(dec, TypedProgramTransformerCaftV2)
            z, parts = enc.encode_with_parts(fb, mb, sb)
            lg = dec.forward_logits(
                z, sb, ib, parts=parts, part_mask=mb[:, :MAX_TYPED_PREFIX_PARTS]
            )
        else:
            z = enc(fb, mb, sb)
            lg = dec.forward_logits(z, sb, ib)
        preds = mx.argmax(lg, axis=-1)
        mx.eval(preds)
        preds_np = np.asarray(preds.tolist(), dtype=np.int32)
        for j in range(e - s):
            cat = str(items[s + j]["category"])
            valid = tgts[s + j] != TYPED_PAD_ID
            hits = int(np.sum((preds_np[j] == tgts[s + j]) & valid))
            tot = int(np.sum(valid))
            by_cat_hit[cat] = by_cat_hit.get(cat, 0) + hits
            by_cat_tot[cat] = by_cat_tot.get(cat, 0) + tot

    all_hit = sum(by_cat_hit.values())
    all_tot = sum(by_cat_tot.values())
    per_cat = {
        c: round(by_cat_hit[c] / by_cat_tot[c], 4) for c in CATEGORIES if by_cat_tot.get(c, 0) > 0
    }
    return round(all_hit / max(all_tot, 1), 4), per_cat


def _check_hidden_cases(
    client: ManifoldClient, mod: dict[str, Any], hidden_cases: list[dict[str, Any]]
) -> bool:
    has_imports = bool(mod.get("imports"))
    for hc in hidden_cases:
        run_kwargs: dict[str, Any] = {
            "ir": mod,
            "typed_args": hc["args"],
            "memory_hex": hc.get("memory_hex"),
            "fuel": 100_000,
        }
        if has_imports:
            run_kwargs["link_builtin"] = True
        try:
            res = client.run(**run_kwargs)
        except Exception:
            return False
        if not res.get("ok"):
            return False
        got = res.get("result_scalar")
        if not isinstance(got, dict) or not _scalar_matches(got, hc["expect"]):
            return False
    return True


def _run_rust_suite_mode(
    tasks: list[dict[str, Any]],
    *,
    binary: Path,
    enc_path: Path,
    dec_path: Path,
    smc_particles: int,
    pop_size: int,
    max_iters: int,
    workers: int,
    verify_formal: bool,
    seed: int = 42,
    wss_scale: float | None = None,
    root_lts_budget: int | None = None,
    intact_jump: bool | None = None,
) -> dict[str, Any]:
    client_pool: queue.Queue[ManifoldClient] = queue.Queue()
    clients: list[ManifoldClient] = []
    for _ in range(max(1, workers)):
        c = ManifoldClient(
            binary=binary,
            typed_weights=dec_path,
            typed_encoder=enc_path,
        )
        clients.append(c)
        client_pool.put(c)

    def eval_one(task: dict[str, Any]) -> dict[str, Any]:
        c = client_pool.get()
        t_start = time.perf_counter()
        try:
            res = c.synth(
                typed_cases=task["public_cases"],
                param_types=task["param_types"],
                result_type=task["result_type"],
                locals=task["locals"] or None,
                memory_pages=task["memory_pages"],
                solver="z3",
                smc_particles=smc_particles,
                pop_size=pop_size,
                max_iters=max_iters,
                seed=seed,
                wss_scale=wss_scale,
                root_lts_budget=root_lts_budget,
                intact_jump=intact_jump,
            )
            elapsed_ms = (time.perf_counter() - t_start) * 1000.0
            mod = res.get("module")
            hidden_ok = False
            if res.get("ok") and isinstance(mod, dict):
                hidden_ok = _check_hidden_cases(c, mod, task["hidden_cases"])
            formal_ok: bool | None = None
            if verify_formal and res.get("ok") and isinstance(mod, dict):
                try:
                    v = c.verify(spec_ir=task["ref_ir"], cand_ir=mod, solver="auto")
                    formal_ok = bool(v.get("equivalent"))
                except ManifoldError:
                    formal_ok = None
            return {
                "id": task["id"],
                "category": task["category"],
                "source": task["source"],
                "solved": bool(res.get("ok")),
                "link_strategy": str(res.get("link_strategy", "")),
                "hidden_ok": hidden_ok,
                "formal_ok": formal_ok,
                "evaluations": int(res.get("evaluations", 0)),
                "latency_ms": round(elapsed_ms, 2),
            }
        except ManifoldError:
            elapsed_ms = (time.perf_counter() - t_start) * 1000.0
            return {
                "id": task["id"],
                "category": task["category"],
                "source": task["source"],
                "solved": False,
                "link_strategy": "failed",
                "hidden_ok": False,
                "formal_ok": None,
                "evaluations": 0,
                "latency_ms": round(elapsed_ms, 2),
            }
        finally:
            client_pool.put(c)

    try:
        with ThreadPoolExecutor(max_workers=max(1, workers)) as ex:
            outcomes = list(ex.map(eval_one, tasks))
    finally:
        for c in clients:
            c.close()

    n = max(len(outcomes), 1)
    solved = sum(1 for o in outcomes if o["solved"])
    neural_solved = sum(
        1
        for o in outcomes
        if o["solved"]
        and o["link_strategy"] in ("typed_wasm", "typed_root_lts", "typed_intact_jump")
    )
    root_lts_solved = sum(
        1 for o in outcomes if o["solved"] and o["link_strategy"] == "typed_root_lts"
    )
    intact_jump_solved = sum(
        1 for o in outcomes if o["solved"] and o["link_strategy"] == "typed_intact_jump"
    )
    tier0_solved = sum(1 for o in outcomes if o["solved"] and o["link_strategy"] == "typed_tier0")
    const_opt_solved = sum(
        1 for o in outcomes if o["solved"] and o["link_strategy"] == "typed_const_opt"
    )
    repair_solved = sum(1 for o in outcomes if o["solved"] and o["link_strategy"] == "typed_repair")
    oe_bu_solved = sum(1 for o in outcomes if o["solved"] and o["link_strategy"] == "typed_oe_bu")
    hidden_pass = sum(1 for o in outcomes if o["hidden_ok"])
    formal_checked = [o for o in outcomes if o["formal_ok"] is not None]
    formal_passed = sum(1 for o in formal_checked if o["formal_ok"])
    evals = sorted(o["evaluations"] for o in outcomes if o["solved"])
    lats = [o["latency_ms"] for o in outcomes]

    per_cat: dict[str, dict[str, float]] = {}
    for cat in CATEGORIES:
        sub = [o for o in outcomes if o["category"] == cat]
        if not sub:
            continue
        per_cat[cat] = {
            "count": len(sub),
            "solve_rate": round(sum(1 for o in sub if o["solved"]) / len(sub), 4),
            "hidden_pass_rate": round(sum(1 for o in sub if o["hidden_ok"]) / len(sub), 4),
        }

    rust_kernels = [o for o in outcomes if o["source"] == "rust_kernel"]
    return {
        "tasks": len(outcomes),
        "solved": solved,
        "solve_rate": round(solved / n, 4),
        "neural_only_solve_rate": round(neural_solved / n, 4),
        "root_lts_count": root_lts_solved,
        "intact_jump_count": intact_jump_solved,
        "tier0_count": tier0_solved,
        "const_opt_count": const_opt_solved,
        "repair_count": repair_solved,
        "oe_bu_count": oe_bu_solved,
        "hidden_pass_count": hidden_pass,
        "hidden_pass_rate": round(hidden_pass / n, 4),
        "rust_kernel_solved": sum(1 for o in rust_kernels if o["solved"]),
        "rust_kernel_total": len(rust_kernels),
        "formal_equiv_checked": len(formal_checked),
        "formal_equiv_passed": formal_passed,
        "formal_equiv_rate": (
            round(formal_passed / len(formal_checked), 4) if formal_checked else None
        ),
        "median_evals_solved": evals[len(evals) // 2] if evals else None,
        "mean_latency_ms": round(float(np.mean(lats)), 2) if lats else 0.0,
        "per_category": per_cat,
        "outcomes": outcomes,
    }


def _safe_rel_path(p: Path) -> str:
    try:
        return str(p.resolve().relative_to(ROOT))
    except ValueError:
        return p.name


def main() -> None:
    parser = argparse.ArgumentParser(description="Build & evaluate TypedBench v1.")
    parser.add_argument(
        "--build-suite", action="store_true", help="Freeze benchmarks/typed_bench_v1/suite.json."
    )
    parser.add_argument("--raw-dir", type=Path, default=ROOT / "mlx" / "data" / "typed_eval_raw")
    parser.add_argument("--suite", type=Path, default=DEFAULT_SUITE_PATH)
    parser.add_argument("--per-cat", type=int, default=12)
    parser.add_argument(
        "--enc", type=Path, default=ROOT / "models" / "typed_spec_encoder_v1.safetensors"
    )
    parser.add_argument(
        "--dec", type=Path, default=ROOT / "models" / "typed_decoder_v2.safetensors"
    )
    parser.add_argument("--binary", type=Path, default=ROOT / "target" / "release" / "manifold")
    parser.add_argument("--out", type=Path, default=None)
    parser.add_argument("--workers", type=int, default=6)
    args = parser.parse_args()

    if args.build_suite:
        suite = build_suite(args.raw_dir, args.suite, per_category=args.per_cat)
        print(
            f"Built {suite['name']} -> {args.suite} "
            f"(tasks={suite['task_count']}, cats={suite['category_counts']}, sources={suite['source_counts']})"
        )
        return

    if not args.suite.is_file():
        raise FileNotFoundError(f"missing suite: {args.suite} (run --build-suite first)")
    if not args.binary.is_file():
        raise FileNotFoundError(f"missing manifold binary: {args.binary}")

    suite = json.loads(args.suite.read_text(encoding="utf-8"))
    tasks = suite["tasks"]

    enc, dec = load_typed_pair(args.enc, args.dec)
    suite_tok_acc, suite_per_cat_acc = eval_teacher_forced_tokens(enc, dec, tasks)

    raw_val_acc = None
    raw_val_per_cat = None
    if args.raw_dir.is_dir():
        bench_digests = {(int(t["sig_id"]), str(t["behavior_digest"])) for t in tasks}
        val_rows: list[dict[str, Any]] = []
        for sp in sorted(args.raw_dir.glob("typed_shard_*.jsonl")):
            with sp.open("r", encoding="utf-8") as fh:
                for line in fh:
                    r = json.loads(line)
                    tok_names = r.get("typed_token_names") or []
                    ids = [TYPED_NAME_TO_ID[n] for n in tok_names if n in TYPED_NAME_TO_ID]
                    if len(ids) != len(tok_names) or not (2 <= len(ids) <= MAX_TYPED_SEQ_LEN):
                        continue
                    sid = int(r["sig_id"])
                    d = canonical_behavior_digest(sid, r["cases"])
                    if (sid, d) in bench_digests:
                        continue
                    val_rows.append(
                        {
                            "category": str(r["category"]),
                            "sig_id": sid,
                            "param_types": r["param_types"],
                            "result_type": r["result_type"],
                            "has_memory": bool(r["has_memory"]),
                            "has_locals": bool(r["has_locals"]),
                            "cases": r["cases"],
                            "tokens": ids,
                        }
                    )
        if val_rows:
            raw_val_acc, raw_val_per_cat = eval_teacher_forced_tokens(enc, dec, val_rows)

    fast = _run_rust_suite_mode(
        tasks,
        binary=args.binary,
        enc_path=args.enc,
        dec_path=args.dec,
        smc_particles=16,
        pop_size=8,
        max_iters=0,
        workers=args.workers,
        verify_formal=False,
    )
    full = _run_rust_suite_mode(
        tasks,
        binary=args.binary,
        enc_path=args.enc,
        dec_path=args.dec,
        smc_particles=24,
        pop_size=32,
        max_iters=10,
        workers=args.workers,
        verify_formal=True,
    )

    report = {
        "schema_version": 1,
        "suite": suite["name"],
        "suite_tasks": len(tasks),
        "encoder_path": _safe_rel_path(args.enc),
        "decoder_path": _safe_rel_path(args.dec),
        "suite_token_accuracy": suite_tok_acc,
        "suite_per_category_token_accuracy": suite_per_cat_acc,
        "heldout_val_token_accuracy": raw_val_acc,
        "heldout_val_per_category_token_accuracy": raw_val_per_cat,
        "fast_smc16": {k: v for k, v in fast.items() if k != "outcomes"},
        "full_neural_cem": {k: v for k, v in full.items() if k != "outcomes"},
        "full_outcomes": full["outcomes"],
    }

    print(
        f"{suite['name']} ({len(tasks)} tasks): "
        f"suite_tok_acc={suite_tok_acc:.4f}, val_tok_acc={raw_val_acc}, "
        f"fast_smc16={fast['solved']}/{len(tasks)} ({fast['solve_rate']:.1%}, neural={fast['neural_only_solve_rate']:.1%}, hidden={fast['hidden_pass_rate']:.1%}), "
        f"full_cem={full['solved']}/{len(tasks)} ({full['solve_rate']:.1%}, neural={full['neural_only_solve_rate']:.1%}, const_opt={full['const_opt_count']}, repair={full['repair_count']}, oe_bu={full['oe_bu_count']}, tier0={full['tier0_count']}, hidden={full['hidden_pass_rate']:.1%}, "
        f"rust_kernels={full['rust_kernel_solved']}/{full['rust_kernel_total']}, formal={full['formal_equiv_passed']}/{full['formal_equiv_checked']})"
    )
    for cat, stats in full["per_category"].items():
        print(
            f"  {cat:12s}: solve={stats['solve_rate']:.1%}, hidden={stats['hidden_pass_rate']:.1%}, tok_acc={suite_per_cat_acc.get(cat)}"
        )

    if args.out is not None:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
