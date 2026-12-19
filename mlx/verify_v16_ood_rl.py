#!/usr/bin/env python3
"""Verify 32B-generated free-form OOD RL tasks via `rustc` wasm32 + Wasmtime + MaskOracle.

Filters strictly against ALL 6 eval suites (incl. sealed `ExternalTransfer_40`) AND against
`v16_sft_train.jsonl` / `v16_sft_val.jsonl`. Splits into:
  - `v16_ood_rl_val.jsonl` (200 strictly unseen free-form 32B tasks)
  - `v16_ood_rl_pool.jsonl` (remaining free-form 32B tasks + `v16_template_rl_train.jsonl`)
"""

from __future__ import annotations

import argparse
import collections
import concurrent.futures
import json
import math
import random
import re
import struct
import subprocess
import sys
import tempfile
import time
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT / "mlx") not in sys.path:
    sys.path.insert(0, str(ROOT / "mlx"))
if str(ROOT / "sdk" / "python") not in sys.path:
    sys.path.insert(0, str(ROOT / "sdk" / "python"))

from distill_rust_wasm_corpus import _load_all_eval_exclusions, _typed_sig_id  # noqa: E402
from train_typed_v2 import _canonical_behavior_digest  # noqa: E402
from vectorcompiler import ManifoldClient, MaskOracle  # noqa: E402

DEFAULT_OUT_DIR = Path("/tmp/vc-cache/v16")


_SIG_RE = re.compile(r"fn\s+solve\s*\(([^)]*)\)\s*->\s*(i32|i64|f32)\b", re.DOTALL)


def _sync_sig_from_rust_fn(r: dict[str, Any]) -> None:
    """Canonicalize param_types/result_type/has_memory/elem_kind/has_store from rust_fn signature."""
    rust_fn = str(r.get("rust_fn") or "")
    m = _SIG_RE.search(rust_fn)
    if not m:
        return
    raw_params, raw_ret = m.group(1).strip(), m.group(2).strip()
    ptypes: list[str] = []
    has_mem = False
    has_store = False
    ek = str(r.get("elem_kind") or "none").lower()
    if raw_params:
        for part in raw_params.split(","):
            part = part.strip()
            if not part or ":" not in part:
                continue
            ty = part.split(":", 1)[1].strip()
            if "*mut" in ty or "*const" in ty:
                ptypes.append("i32")
                has_mem = True
                if "*mut" in ty:
                    has_store = True
                if "i64" in ty or "u64" in ty:
                    ek = "i64"
                elif "i32" in ty or "u32" in ty:
                    ek = "i32"
                elif "f32" in ty:
                    ek = "f32"
                else:
                    ek = "u8"
            elif ty in ("i64", "u64"):
                ptypes.append("i64")
            elif ty == "f32":
                ptypes.append("f32")
            else:
                ptypes.append("i32")
    if 1 <= len(ptypes) <= 3:
        r["param_types"] = ptypes
    r["result_type"] = raw_ret
    if has_mem:
        r["has_memory"] = True
        r["elem_kind"] = ek if ek in ("u8", "i32", "i64", "f32") else "u8"
        if has_store:
            r["has_store"] = True


def _compile_one(args_tuple: tuple[int, str, str]) -> tuple[int, str | None]:
    idx, rust_fn, out_dir = args_tuple
    rs_p = Path(out_dir) / f"cand_{idx}.rs"
    wasm_p = Path(out_dir) / f"cand_{idx}.wasm"
    src = (
        "#![no_std]\n"
        "#[panic_handler]\n"
        "fn panic(_: &core::panic::PanicInfo) -> ! { loop {} }\n"
        "#[no_mangle]\n"
        f"{rust_fn}\n"
    )
    rs_p.write_text(src, encoding="utf-8")
    try:
        proc = subprocess.run(
            [
                "rustc",
                "--edition=2021",
                "--crate-type=cdylib",
                "--target=wasm32-unknown-unknown",
                "-C",
                "opt-level=2",
                "-o",
                str(wasm_p),
                str(rs_p),
            ],
            capture_output=True,
            text=True,
            timeout=15,
            check=False,
        )
        if proc.returncode == 0 and wasm_p.is_file():
            return idx, str(wasm_p)
    except Exception:
        pass
    return idx, None


def _build_mem(ek: str, seed: int) -> str:
    rng = random.Random(seed)
    if ek == "i64":
        vals = [rng.choice([-19, -5, -1, 0, 2, 5, 11, 42, 1000, -99]) for _ in range(12)]
        return struct.pack("<12q", *vals).hex()
    if ek == "f32":
        vals = [rng.choice([-3.5, -1.25, 0.0, 0.5, 1.5, 2.25, 4.0, -7.0]) for _ in range(16)]
        return struct.pack("<16f", *vals).hex()
    if ek == "i32":
        vals = [rng.choice([-15, -4, -1, 0, 1, 3, 7, 12, 25, -9, 18]) for _ in range(20)]
        return struct.pack("<20i", *vals).hex()
    pool = [0, 3, 12, 32, 48, 57, 65, 72, 90, 97, 122, 128, 200, 255]
    return bytes(rng.choice(pool) for _ in range(32)).hex()


def _probe_cases(rec: dict[str, Any], seed: int, n_cases: int = 8) -> list[dict[str, Any]]:
    ptypes = rec["param_types"]
    has_mem = bool(rec["has_memory"])
    ek = str(rec.get("elem_kind") or "u8")
    fam = str(rec.get("family") or "")
    rng = random.Random(seed)
    i32_vals = [0, 1, 2, 3, 4, 5, 7, 10, 15, 24, 33, -1, -3, -7, 42, 100]
    i64_vals = [0, 1, -1, 2, -5, 7, 19, -42, 100003, -9991]
    f32_vals = [-3.5, -1.25, -0.25, 0.0, 0.25, 0.5, 1.5, 2.25, 4.0]
    out: list[dict[str, Any]] = []
    for ci in range(n_cases):
        mem_hex: str | None = None
        targs: list[dict[str, Any]] = []
        if has_mem:
            mem_hex = _build_mem(ek, seed + ci * 97)
            sl = [0, 1, 2, 3, 5, 6, 7, 8][ci % 8]
            for pi, pt in enumerate(ptypes):
                if pt == "i32":
                    if pi == 0:
                        targs.append({"type": "i32", "value": 0})
                    elif pi == 1:
                        targs.append({"type": "i32", "value": sl})
                    else:
                        targs.append(
                            {"type": "i32", "value": [0, 1, 5, 13, 32, 65, 90, 255][ci % 8]}
                        )
                elif pt == "i64":
                    targs.append({"type": "i64", "value": rng.choice(i64_vals)})
                else:
                    targs.append({"type": "f32", "value": rng.choice(f32_vals)})
        else:
            for pi, pt in enumerate(ptypes):
                if pt == "i32":
                    if fam in (
                        "iterative_classic_loops",
                        "inclusive_range_loops",
                        "nested_and_multiphase",
                    ):
                        val = (
                            [0, 1, 2, 3, 4, 5, 7, 10][ci % 8]
                            if pi == 0
                            else [0, 1, 2, 3, 4, 5, 3, 2][ci % 8]
                        )
                    else:
                        val = i32_vals[ci % len(i32_vals)] if pi == 0 else rng.choice(i32_vals)
                    targs.append({"type": "i32", "value": val})
                elif pt == "i64":
                    targs.append({"type": "i64", "value": i64_vals[(ci + pi * 3) % len(i64_vals)]})
                else:
                    targs.append({"type": "f32", "value": f32_vals[(ci + pi * 2) % len(f32_vals)]})
        entry: dict[str, Any] = {"args": targs}
        if mem_hex is not None:
            entry["memory_hex"] = mem_hex
        out.append(entry)
    return out


def _assign_locals(rec: dict[str, Any]) -> list[str]:
    fam = str(rec.get("family") or "")
    has_mem = bool(rec["has_memory"])
    rtype = str(rec["result_type"])
    ptypes = list(rec["param_types"])
    rust_fn = str(rec.get("rust_fn") or "")
    is_loop = (
        ("while " in rust_fn)
        or ("for " in rust_fn)
        or fam
        in (
            "iterative_classic_loops",
            "inclusive_range_loops",
            "nested_and_multiphase",
            "u8_slice_algorithms",
            "i32_i64_slice_algorithms",
        )
    )
    if not is_loop:
        return []
    if has_mem:
        if rtype in ("i64", "f32"):
            return [rtype, "i32", "i32"]
        return ["i32", "i32", "i32"]
    if fam == "nested_and_multiphase":
        return ["i32", "i32", "i32"]
    if rtype in ("i64", "f32"):
        return [rtype, "i32"]
    return ["i32", "i32"] if len(ptypes) == 1 else ["i32", "i32", "i32"]


def main() -> None:
    parser = argparse.ArgumentParser(description="Verify free-form 32B OOD RL bank locally")
    parser.add_argument("--raw-jsonl", type=Path, default=DEFAULT_OUT_DIR / "raw_ood_rl_32b.jsonl")
    parser.add_argument("--sft-train", type=Path, default=DEFAULT_OUT_DIR / "v16_sft_train.jsonl")
    parser.add_argument("--sft-val", type=Path, default=DEFAULT_OUT_DIR / "v16_sft_val.jsonl")
    parser.add_argument(
        "--template-rl", type=Path, default=DEFAULT_OUT_DIR / "v16_template_rl_train.jsonl"
    )
    parser.add_argument("--out-dir", type=Path, default=DEFAULT_OUT_DIR)
    parser.add_argument("--val-count", type=int, default=200)
    parser.add_argument("--compile-workers", type=int, default=8)
    parser.add_argument("--seed", type=int, default=16442)
    parser.add_argument("--out-prefix", type=str, default="v16")
    parser.add_argument("--source-tag", type=str, default="qwen32b_freeform_v16")
    parser.add_argument(
        "--extra-pool",
        type=Path,
        default=None,
        help="Optional existing verified RL pool JSONL to merge (deduplicated by prompt).",
    )
    parser.add_argument(
        "--fixed-val",
        type=Path,
        default=None,
        help="Optional existing RL val JSONL to keep fixed & exclude from train pool.",
    )
    args = parser.parse_args()

    t0 = time.perf_counter()
    forb_p, _forb_t, forb_d = _load_all_eval_exclusions()
    raw_forb_d = {d for _, d in forb_d}

    sft_prompts: set[str] = set()
    for p in (args.sft_train, args.sft_val):
        if p.is_file():
            for line in p.read_text(encoding="utf-8").splitlines():
                if line.strip():
                    sft_prompts.add(str(json.loads(line).get("prompt", "")).strip().lower())
    fixed_val_rows: list[dict[str, Any]] = []
    if args.fixed_val is not None and args.fixed_val.is_file():
        for line in args.fixed_val.read_text(encoding="utf-8").splitlines():
            if line.strip():
                vr = json.loads(line)
                fixed_val_rows.append(vr)
                sft_prompts.add(str(vr.get("prompt", "")).strip().lower())

    raw_rows: list[dict[str, Any]] = []
    seen_p: set[str] = set()
    seen_fn: set[str] = set()
    drops = collections.Counter()
    for line in args.raw_jsonl.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        r = json.loads(line)
        pl = str(r.get("prompt") or "").strip().lower()
        fn_norm = " ".join(str(r.get("rust_fn") or "").split())
        if not pl or not fn_norm:
            continue
        if pl in forb_p or pl in sft_prompts:
            drops["leak_prompt"] += 1
            continue
        if pl in seen_p or fn_norm in seen_fn:
            drops["dup"] += 1
            continue
        seen_p.add(pl)
        seen_fn.add(fn_norm)
        raw_rows.append(r)

    print(f"Loaded {len(raw_rows)} unique non-colliding raw 32B tasks (drops={dict(drops)})")
    verified: list[dict[str, Any]] = []

    with (
        tempfile.TemporaryDirectory() as tmpd,
        ManifoldClient(binary=ROOT / "target" / "release" / "manifold") as mc,
        MaskOracle(
            binary=ROOT / "target" / "release" / "manifold",
            max_body_tokens=128,
            max_control_depth=6,
        ) as oracle,
    ):
        with concurrent.futures.ProcessPoolExecutor(max_workers=args.compile_workers) as ex:
            comp_res = list(
                ex.map(_compile_one, [(i, r["rust_fn"], tmpd) for i, r in enumerate(raw_rows)])
            )
        compiled_ok = sum(1 for _, wp in comp_res if wp is not None)
        print(f"Compiled {compiled_ok}/{len(raw_rows)} candidates with rustc wasm32")

        for idx, wasm_path in comp_res:
            if wasm_path is None:
                drops["rustc_fail"] += 1
                continue
            r = raw_rows[idx]
            _sync_sig_from_rust_fn(r)
            ptypes = list(r["param_types"])
            rtype = str(r["result_type"])
            has_mem = bool(r["has_memory"])
            has_store = bool(r.get("has_store"))
            locs = _assign_locals(r)
            sid = _typed_sig_id(ptypes, rtype, has_mem, bool(locs))

            # Check MaskOracle accepts signature
            assert oracle._proc.stdin is not None and oracle._proc.stdout is not None
            oracle._proc.stdin.write(
                json.dumps(
                    {
                        "mode": "typed_wasm",
                        "param_types": ptypes,
                        "result_type": rtype,
                        "num_locals": len(locs),
                        "locals": locs,
                        "allow_memory": has_mem,
                        "max_body_tokens": 128,
                        "max_control_depth": 6,
                        "imports": [],
                        "helpers": [],
                        "prefix_names": [],
                        "decode": False,
                    }
                )
                + "\n"
            )
            oracle._proc.stdin.flush()
            mresp = json.loads(oracle._proc.stdout.readline())
            if not (mresp.get("ok") and (mresp.get("result") or mresp).get("valid_token_names")):
                drops["oracle_spec"] += 1
                continue

            probes = _probe_cases(r, seed=args.seed + idx * 31)
            cases: list[dict[str, Any]] = []
            distinct: set[str] = set()
            ok_all = True
            for c in probes:
                kw: dict[str, Any] = {
                    "wasm_path": wasm_path,
                    "export": "solve",
                    "typed_args": c["args"],
                    "fuel": 250_000,
                    "memory_hex": c["memory_hex"] if c.get("memory_hex") is not None else "00",
                }
                if has_store and c.get("memory_hex") is not None:
                    kw["read_memory_len"] = 32
                try:
                    res = mc.run(**kw)
                except Exception:
                    ok_all = False
                    break
                got = res.get("result_scalar")
                if not (res.get("ok") and isinstance(got, dict)):
                    ok_all = False
                    break
                if got.get("type") == "f32":
                    vf = got.get("value")
                    if vf is None or not math.isfinite(float(vf)):
                        ok_all = False
                        break
                entry: dict[str, Any] = {"args": c["args"], "expect": got}
                if c.get("memory_hex") is not None:
                    entry["memory_hex"] = c["memory_hex"]
                if has_store and c.get("memory_hex") is not None:
                    mem_out = res.get("memory_out_hex") or res.get("memory_hex")
                    if not mem_out:
                        ok_all = False
                        break
                    entry["expect_memory_hex"] = str(mem_out).lower()
                    distinct.add(entry["expect_memory_hex"])
                else:
                    distinct.add(json.dumps(got, sort_keys=True))
                cases.append(entry)

            if not ok_all or len(cases) != len(probes):
                drops["exec_fail"] += 1
                continue
            if len(distinct) < 2:
                drops["constant_output"] += 1
                continue
            dig = _canonical_behavior_digest(sid, cases)
            if (sid, dig) in forb_d or dig in raw_forb_d:
                drops["leak_digest"] += 1
                continue
            verified.append(
                {
                    "id": r["id"],
                    "family": r["family"],
                    "source": str(r.get("origin") or args.source_tag),
                    "prompt": r["prompt"].strip(),
                    "param_types": ptypes,
                    "result_type": rtype,
                    "locals": locs,
                    "has_memory": has_mem,
                    "elem_kind": str(r.get("elem_kind") or ("u8" if has_mem else "none")),
                    "has_store": has_store,
                    "rust_fn": str(r.get("rust_fn") or ""),
                    "memory_pages": 1 if has_mem else None,
                    "helpers": [],
                    "imports": [],
                    "sig_id": sid,
                    "digest": dig,
                    "cases": cases,
                    "ids": [],
                }
            )

    rng = random.Random(args.seed)
    by_fam: dict[str, list[dict[str, Any]]] = collections.defaultdict(list)
    for r in verified:
        by_fam[r["family"]].append(r)
    rl_val: list[dict[str, Any]] = []
    rl_freeform_train: list[dict[str, Any]] = []
    if fixed_val_rows:
        rl_val = list(fixed_val_rows)
        rl_freeform_train = list(verified)
    else:
        n_fams = max(1, len(by_fam))
        per_fam_val = max(1, args.val_count // n_fams)
        for _fam, lst in sorted(by_fam.items()):
            rng.shuffle(lst)
            take = min(per_fam_val, max(1, len(lst) // 4))
            rl_val.extend(lst[:take])
            rl_freeform_train.extend(lst[take:])
        rng.shuffle(rl_val)
        if len(rl_val) > args.val_count:
            rl_freeform_train.extend(rl_val[args.val_count :])
            rl_val = rl_val[: args.val_count]

    template_rl: list[dict[str, Any]] = []
    if args.template_rl.is_file():
        for line in args.template_rl.read_text(encoding="utf-8").splitlines():
            if line.strip():
                template_rl.append(json.loads(line))
    extra_pool_rows: list[dict[str, Any]] = []
    if args.extra_pool is not None and args.extra_pool.is_file():
        for line in args.extra_pool.read_text(encoding="utf-8").splitlines():
            if line.strip():
                extra_pool_rows.append(json.loads(line))
    val_p_set = {str(r["prompt"]).strip().lower() for r in rl_val}
    seen_pool_p: set[str] = set()
    rl_pool: list[dict[str, Any]] = []
    for r in rl_freeform_train + extra_pool_rows + template_rl:
        pl = str(r.get("prompt") or "").strip().lower()
        if not pl or pl in val_p_set or pl in forb_p or pl in seen_pool_p:
            continue
        seen_pool_p.add(pl)
        rl_pool.append(r)
    rng.shuffle(rl_pool)

    args.out_dir.mkdir(parents=True, exist_ok=True)
    pfx = args.out_prefix
    for fname, rows in (
        (f"{pfx}_ood_rl_val.jsonl", rl_val),
        (f"{pfx}_ood_rl_pool.jsonl", rl_pool),
    ):
        with (args.out_dir / fname).open("w", encoding="utf-8") as fh:
            for r in rows:
                fh.write(json.dumps(r, separators=(",", ":")) + "\n")

    summary = {
        "raw_unique": len(raw_rows),
        "verified_freeform": len(verified),
        "verified_by_family": {f: len(v) for f, v in sorted(by_fam.items())},
        "drops": dict(drops),
        "rl_val_rows": len(rl_val),
        "rl_pool_freeform": len(rl_freeform_train),
        "rl_pool_extra_merged": len(extra_pool_rows),
        "rl_pool_template_gold": len(template_rl),
        "rl_pool_total": len(rl_pool),
        "elapsed_s": round(time.perf_counter() - t0, 2),
    }
    (args.out_dir / f"{pfx}_ood_rl_summary.json").write_text(
        json.dumps(summary, indent=2), encoding="utf-8"
    )
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
