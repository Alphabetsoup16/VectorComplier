#!/usr/bin/env python3
"""Track 3: Real-World Algorithmic Self-Distillation -> Canonical `120`-Token Macro-IR.

Combines three strictly leak-free sources (verified against all 5 evaluation suites):
  1. **Source A (`mbpp_7b_distill`):** Real MBPP integer/bitwise/float/loop/1D-array tasks
     from `/tmp/vc-cache/mbpp.jsonl` synthesized into `#![no_std]` Rust by full 28-layer
     `Qwen2.5-Coder-7B-Instruct-4bit`, compiled via `rustc --target wasm32-unknown-unknown`,
     lifted via `manifold`, Wasmtime-verified, and folded into Macro-IR.
  2. **Source B (`distill_rust_wasm_v10`):** Real `#![no_std]` Rust->Wasm + DAG twin rows
     from `mlx/distill_rust_wasm_corpus.py`, folded & Oracle-verified into Macro-IR.
  3. **Source C (`ood_rl_v11`):** Multi-loop/slice/DAG Wasmtime twin specs from
     `mlx/gen_ood_rl_specs.py`, folded & Oracle-verified into Macro-IR.
"""

from __future__ import annotations

import argparse
import collections
import gc
import json
import re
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

from distill_rust_wasm_corpus import (  # noqa: E402
    _distill_rust_module_batch,
    _load_all_eval_exclusions,
    _verify_tokens_with_oracle,
)
from macro_ir_codec import compress_to_macro_tokens  # noqa: E402
from train_typed_v2 import TYPED_NAME_TO_ID, _canonical_behavior_digest  # noqa: E402
from vectorcompiler import ManifoldClient, MaskOracle  # noqa: E402

DEFAULT_7B_DIR = Path("/tmp/vc-cache/qwen25-coder-7b")
DEFAULT_MBPP = Path("/tmp/vc-cache/mbpp.jsonl")
DEFAULT_OUT = Path("/tmp/vc-cache/real_algo_macro_v12.jsonl")

_MBPP_SKIP_RE = re.compile(
    r"\b(string|strings|str|char|character|regex|dictionary|dict|tuple|matrix|"
    r"sublist|substring|palindrome|vowel|consonant|word|sentence|file|date|month|"
    r"json|xml|html|url|email|hex|roman|calendar|class|object|import|sort|sorted|"
    r"print|list of tuples|list of strings|nested list|2d)\b",
    re.IGNORECASE,
)
_MBPP_KEEP_RE = re.compile(
    r"\b(integer|integers|number|numbers|num|bit|bits|bitwise|binary|xor|shift|"
    r"power|factorial|fibonacci|gcd|lcm|prime|divisor|divisible|modulo|remainder|"
    r"square|cube|triangle|sum|product|diff|difference|max|min|maximum|minimum|"
    r"average|parity|even|odd|abs|absolute|sign|round|clamp|digit|digits|count|"
    r"array|list|sequence|series|nth|range|positive|negative|swap|float|area|"
    r"perimeter|volume|radius|angle|fahrenheit|celsius|distance|slope)\b",
    re.IGNORECASE,
)


def _select_mbpp_candidates(
    mbpp_path: Path, forb_prompts: set[str], max_tasks: int = 260
) -> list[dict[str, Any]]:
    """Select integer/bitwise/float/numeric-loop/1D-array MBPP tasks free of eval overlap."""
    chosen: list[dict[str, Any]] = []
    seen_p: set[str] = set()
    for line in mbpp_path.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        row = json.loads(line)
        text = str(row.get("text", "")).strip()
        code = str(row.get("code", "")).strip()
        if not text or not code:
            continue
        tl = text.lower()
        if tl in forb_prompts or tl in seen_p:
            continue
        if _MBPP_SKIP_RE.search(text) or not _MBPP_KEEP_RE.search(text):
            continue
        # Skip Python code using strings, dicts, sets, imports, or recursion/lambdas
        if any(
            tok in code
            for tok in ("import ", "dict(", "set(", "sorted(", "lambda ", "'''", '"""', "{", "}")
        ):
            continue
        seen_p.add(tl)
        chosen.append({"task_id": int(row["task_id"]), "text": text, "code": code})
        if len(chosen) >= max_tasks:
            break
    return chosen


def _extract_rust_fn_block(raw_text: str, export_name: str) -> str | None:
    """Extract a clean `#![no_std]` single `pub extern "C" fn` block from 7B output."""
    cleaned = raw_text.strip()
    if "```" in cleaned:
        cleaned = cleaned.split("```", 1)[0].strip()
    m = re.search(
        r"pub\s+extern\s+\"C\"\s+fn\s+[a-zA-Z0-9_]+\s*\([^)]*\)\s*(?:->\s*(?:i32|i64|f32))?\s*\{",
        cleaned,
    )
    if not m:
        return None
    start = m.start()
    brace = 0
    end = None
    for i in range(m.end() - 1, len(cleaned)):
        if cleaned[i] == "{":
            brace += 1
        elif cleaned[i] == "}":
            brace -= 1
            if brace == 0:
                end = i + 1
                break
    if end is None:
        return None
    fn_src = cleaned[start:end]
    # Rename function to unique export_name to safely batch-compile together.
    fn_src = re.sub(
        r"(pub\s+extern\s+\"C\"\s+fn\s+)[a-zA-Z0-9_]+",
        rf"\1{export_name}",
        fn_src,
        count=1,
    )
    if any(
        bad in fn_src for bad in ("std::", "vec!", "format!", "panic!", "unsafe ", "String", "Vec<")
    ):
        return None
    return f"#[no_mangle]\n{fn_src}"


def _infer_category(fn_src: str) -> str:
    if "as i64" in fn_src or ": i64" in fn_src or "-> i64" in fn_src:
        return "typed_i64"
    if "as f32" in fn_src or ": f32" in fn_src or "-> f32" in fn_src:
        return "typed_f32"
    if "while " in fn_src or "for " in fn_src or "loop " in fn_src:
        return "loop_i32"
    return "i32_core"


def _distill_mbpp_with_7b(
    model_dir: Path,
    mbpp_tasks: list[dict[str, Any]],
    *,
    mc: ManifoldClient,
    oracle: MaskOracle,
) -> tuple[list[dict[str, Any]], dict[str, int]]:
    """Use full 28-layer `Qwen2.5-Coder-7B-Instruct-4bit` to translate MBPP -> `#![no_std]` Rust -> Wasm."""
    import mlx.core as mx
    import mlx.nn as nn
    from train_contextual_adapter import Qwen25CoderExtractor

    print(f"Loading 28L Qwen2.5-Coder-7B for real MBPP distillation ({len(mbpp_tasks)} tasks)...")
    ext = Qwen25CoderExtractor(model_dir, max_layer=None)
    w = ext.weights
    rope_base = ext.rope_theta
    eos_ids = {ext.tok.pad_id, 151645, 151643}

    def _gen_rust(ext_m: Qwen25CoderExtractor, prompt_txt: str, max_new_tokens: int = 160) -> str:
        prompt_ids = ext_m.tok.encode(prompt_txt)
        t = len(prompt_ids)
        h = ext_m._embed_rows(mx.array([prompt_ids], dtype=mx.int32))
        kv_cache: list[tuple[mx.array, mx.array]] = []
        for li in range(ext_m.n_layers):
            lp = f"model.layers.{li}"
            hn = mx.fast.rms_norm(h, w[f"{lp}.input_layernorm.weight"], ext_m.rms_eps)
            q = (
                ext_m._qlinear(hn, f"{lp}.self_attn.q_proj", with_bias=True)
                .reshape(1, t, ext_m.n_heads, ext_m.head_dim)
                .transpose(0, 2, 1, 3)
            )
            k = (
                ext_m._qlinear(hn, f"{lp}.self_attn.k_proj", with_bias=True)
                .reshape(1, t, ext_m.n_kv_heads, ext_m.head_dim)
                .transpose(0, 2, 1, 3)
            )
            v = (
                ext_m._qlinear(hn, f"{lp}.self_attn.v_proj", with_bias=True)
                .reshape(1, t, ext_m.n_kv_heads, ext_m.head_dim)
                .transpose(0, 2, 1, 3)
            )
            q = mx.fast.rope(
                q, ext_m.head_dim, traditional=False, base=rope_base, scale=1.0, offset=0
            )
            k = mx.fast.rope(
                k, ext_m.head_dim, traditional=False, base=rope_base, scale=1.0, offset=0
            )
            kv_cache.append((k, v))
            att = (
                mx.fast.scaled_dot_product_attention(q, k, v, scale=ext_m.scale, mask="causal")
                .transpose(0, 2, 1, 3)
                .reshape(1, t, ext_m.d_model)
            )
            h = h + ext_m._qlinear(att, f"{lp}.self_attn.o_proj", with_bias=False)
            mn = mx.fast.rms_norm(h, w[f"{lp}.post_attention_layernorm.weight"], ext_m.rms_eps)
            gate = nn.silu(ext_m._qlinear(mn, f"{lp}.mlp.gate_proj", with_bias=False))
            up = ext_m._qlinear(mn, f"{lp}.mlp.up_proj", with_bias=False)
            h = h + ext_m._qlinear(gate * up, f"{lp}.mlp.down_proj", with_bias=False)

        h_last = mx.fast.rms_norm(h[:, -1:, :], w["model.norm.weight"], ext_m.rms_eps)
        next_id = int(mx.argmax(ext_m.lm_head_logits(h_last)[0, 0]).item())
        out_ids = [next_id]
        offset = t
        for _ in range(max_new_tokens - 1):
            if next_id in eos_ids:
                break
            h = ext_m._embed_rows(mx.array([[next_id]], dtype=mx.int32))
            new_kv: list[tuple[mx.array, mx.array]] = []
            for li in range(ext_m.n_layers):
                lp = f"model.layers.{li}"
                hn = mx.fast.rms_norm(h, w[f"{lp}.input_layernorm.weight"], ext_m.rms_eps)
                q = (
                    ext_m._qlinear(hn, f"{lp}.self_attn.q_proj", with_bias=True)
                    .reshape(1, 1, ext_m.n_heads, ext_m.head_dim)
                    .transpose(0, 2, 1, 3)
                )
                k = (
                    ext_m._qlinear(hn, f"{lp}.self_attn.k_proj", with_bias=True)
                    .reshape(1, 1, ext_m.n_kv_heads, ext_m.head_dim)
                    .transpose(0, 2, 1, 3)
                )
                v = (
                    ext_m._qlinear(hn, f"{lp}.self_attn.v_proj", with_bias=True)
                    .reshape(1, 1, ext_m.n_kv_heads, ext_m.head_dim)
                    .transpose(0, 2, 1, 3)
                )
                q = mx.fast.rope(
                    q, ext_m.head_dim, traditional=False, base=rope_base, scale=1.0, offset=offset
                )
                k = mx.fast.rope(
                    k, ext_m.head_dim, traditional=False, base=rope_base, scale=1.0, offset=offset
                )
                pk, pv = kv_cache[li]
                k_all = mx.concatenate([pk, k], axis=2)
                v_all = mx.concatenate([pv, v], axis=2)
                new_kv.append((k_all, v_all))
                att = (
                    mx.fast.scaled_dot_product_attention(q, k_all, v_all, scale=ext_m.scale)
                    .transpose(0, 2, 1, 3)
                    .reshape(1, 1, ext_m.d_model)
                )
                h = h + ext_m._qlinear(att, f"{lp}.self_attn.o_proj", with_bias=False)
                mn = mx.fast.rms_norm(h, w[f"{lp}.post_attention_layernorm.weight"], ext_m.rms_eps)
                gate = nn.silu(ext_m._qlinear(mn, f"{lp}.mlp.gate_proj", with_bias=False))
                up = ext_m._qlinear(mn, f"{lp}.mlp.up_proj", with_bias=False)
                h = h + ext_m._qlinear(gate * up, f"{lp}.mlp.down_proj", with_bias=False)
            kv_cache = new_kv
            offset += 1
            h_last = mx.fast.rms_norm(h, w["model.norm.weight"], ext_m.rms_eps)
            next_id = int(mx.argmax(ext_m.lm_head_logits(h_last)[0, 0]).item())
            out_ids.append(next_id)
            if len(out_ids) >= 10:
                tail_txt = "".join(ext_m.tok.decode_token(tid) for tid in out_ids[-6:])
                if "```" in tail_txt:
                    break
        return "".join(ext_m.tok.decode_token(tid) for tid in out_ids)

    t0 = time.perf_counter()
    extracted: list[tuple[str, str, str, str]] = []  # (fn_name, cat, prompt, fn_src)
    for i, task in enumerate(mbpp_tasks):
        fn_name = f"mbpp_{task['task_id']}"
        prompt = (
            "Convert this Python function into a single self-contained `#![no_std]` Rust function "
            "using ONLY scalar `i32` (or `i64`/`f32`) parameters and return type, NO heap, NO std, "
            "NO recursion, NO slices unless needed, NO unsafe. Use wrapping integer arithmetic "
            "(wrapping_add/wrapping_sub/wrapping_mul) where appropriate. Output only the Rust function "
            "inside ```rust ... ```.\n\n"
            f"Description: {task['text']}\n"
            f"Python:\n```python\n{task['code']}\n```\n\n"
            'Rust:\n```rust\npub extern "C" fn '
        )
        raw_gen = 'pub extern "C" fn ' + _gen_rust(ext, prompt, max_new_tokens=150)
        fn_src = _extract_rust_fn_block(raw_gen, fn_name)
        if fn_src is not None:
            cat = _infer_category(fn_src)
            extracted.append((fn_name, cat, task["text"], fn_src))
        if (i + 1) % 40 == 0:
            print(
                f"  [mbpp_7b] generated {i + 1}/{len(mbpp_tasks)} "
                f"(valid_rs={len(extracted)}, {time.perf_counter() - t0:.1f}s)"
            )

    del ext
    gc.collect()
    mx.clear_cache()

    # Probe-compile individually in small batches so one broken fn never spoils a batch.
    kept_fn_blocks: list[tuple[str, str, str, str]] = []
    with tempfile.TemporaryDirectory() as tmpd:
        for item in extracted:
            fn_name, cat, prompt, fn_src = item
            rs_p = Path(tmpd) / f"{fn_name}.rs"
            wasm_p = Path(tmpd) / f"{fn_name}.wasm"
            rs_p.write_text(
                "#![no_std]\n#[panic_handler]\nfn p(_: &core::panic::PanicInfo) -> ! { loop {} }\n"
                + fn_src
                + "\n",
                encoding="utf-8",
            )
            proc = subprocess.run(
                [
                    "rustc",
                    "--target",
                    "wasm32-unknown-unknown",
                    "--crate-type=cdylib",
                    "-C",
                    "opt-level=z",
                    "-C",
                    "link-arg=-zstack-size=4096",
                    "-A",
                    "warnings",
                    str(rs_p),
                    "-o",
                    str(wasm_p),
                ],
                capture_output=True,
                text=True,
                check=False,
            )
            if proc.returncode == 0:
                kept_fn_blocks.append(item)

    print(
        f"  [mbpp_7b] rustc wasm32 compiled {len(kept_fn_blocks)}/{len(extracted)} "
        f"(from {len(mbpp_tasks)} MBPP prompts)"
    )
    if not kept_fn_blocks:
        return [], {
            "mbpp_prompted": len(mbpp_tasks),
            "mbpp_rs_parsed": len(extracted),
            "mbpp_compiled": 0,
            "mbpp_verified": 0,
        }

    rs_bundle = (
        "#![no_std]\n#[panic_handler]\nfn p(_: &core::panic::PanicInfo) -> ! { loop {} }\n\n"
        + "\n\n".join(src for _, _, _, src in kept_fn_blocks)
    )
    specs = [(fn_name, cat, prompt) for fn_name, cat, prompt, _ in kept_fn_blocks]
    rows, stats = _distill_rust_module_batch(
        rs_bundle, specs, mc=mc, oracle=oracle, source_tag="mbpp_7b_distill"
    )
    stats["mbpp_prompted"] = len(mbpp_tasks)
    stats["mbpp_rs_parsed"] = len(extracted)
    stats["mbpp_compiled"] = len(kept_fn_blocks)
    stats["mbpp_verified"] = len(rows)
    return rows, stats


def _compress_and_verify_rows(
    raw_rows: list[dict[str, Any]],
    *,
    oracle: MaskOracle,
    mc: ManifoldClient,
    forb_prompts: set[str],
    forb_toks: set[tuple[str, ...]],
    forb_digs: set[tuple[int, str]],
) -> tuple[list[dict[str, Any]], dict[str, int]]:
    """Fold rows into canonical `120`-token Macro-IR and strictly filter eval leakage."""
    out: list[dict[str, Any]] = []
    seen_p: set[str] = set()
    leaks = 0
    macro_ok = 0
    raw_fallback = 0
    for row in raw_rows:
        p = str(row.get("prompt", "")).strip()
        pl = p.lower()
        toks = list(row.get("tok_names") or [])
        if not toks or not p or pl in seen_p:
            continue
        if pl in forb_prompts or tuple(toks) in forb_toks:
            leaks += 1
            continue
        sid = int(row["sig_id"])
        dig = str(row.get("digest", ""))
        if dig and (sid, dig) in forb_digs:
            leaks += 1
            continue
        ptypes = list(row.get("param_types") or [])
        locs = list(row.get("locals") or [])
        has_mem = bool(row.get("has_memory")) or (row.get("memory_pages") is not None)
        helps = list(row.get("helpers") or []) or None
        imps = list(row.get("imports") or []) or None
        cases = list(row.get("cases") or [])
        if not ptypes and cases:
            ptypes = [str(a["type"]) for a in cases[0]["args"]]
        rtype = str(row.get("result_type") or (cases[0]["expect"]["type"] if cases else "i32"))

        mac = compress_to_macro_tokens(toks, param_types=ptypes, locs=locs, has_memory=has_mem)
        use_toks = toks
        if mac != toks and all(t in TYPED_NAME_TO_ID for t in mac):
            ir_mac = _verify_tokens_with_oracle(
                oracle,
                mac,
                param_types=ptypes,
                result_type=rtype,
                locs=locs,
                allow_memory=has_mem,
                helpers=helps,
                imports=imps,
            )
            if ir_mac is not None:
                use_toks = mac
                macro_ok += 1
            else:
                raw_fallback += 1
        elif mac == toks and all(t in TYPED_NAME_TO_ID for t in toks):
            macro_ok += 1

        if not all(t in TYPED_NAME_TO_ID for t in use_toks) or len(use_toks) > 128:
            continue

        seen_p.add(pl)
        out.append(
            {
                "category": str(row["category"]),
                "family": str(row.get("family", row["category"])),
                "sig_id": sid,
                "prompt": p,
                "param_types": ptypes,
                "result_type": rtype,
                "locals": locs,
                "memory_pages": 1 if has_mem else None,
                "has_memory": has_mem,
                "helpers": helps or [],
                "imports": imps or [],
                "tok_names": use_toks,
                "ids": [TYPED_NAME_TO_ID[t] for t in use_toks],
                "cases": cases,
                "digest": dig or (_canonical_behavior_digest(sid, cases) if cases else ""),
                "source": str(row.get("source", "distill")),
                "raw_len": len(toks),
                "macro_len": len(use_toks),
            }
        )
    return out, {"leaks_blocked": leaks, "macro_ok": macro_ok, "raw_fallback": raw_fallback}


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Track 3 real-world MBPP + Rust->Wasm -> 120-token Macro-IR distillation"
    )
    parser.add_argument("--model-dir", type=Path, default=DEFAULT_7B_DIR)
    parser.add_argument("--mbpp-path", type=Path, default=DEFAULT_MBPP)
    parser.add_argument("--binary", type=Path, default=ROOT / "target" / "release" / "manifold")
    parser.add_argument("--out", type=Path, default=DEFAULT_OUT)
    parser.add_argument("--max-mbpp", type=int, default=220)
    args = parser.parse_args()

    t0 = time.perf_counter()
    forb_prompts, forb_toks, forb_digs = _load_all_eval_exclusions()

    dist_v10_path = Path("/tmp/vc-cache/distilled_v10_raw.jsonl")
    ood_v11_path = Path("/tmp/vc-cache/ood_v11_raw.jsonl")
    if not dist_v10_path.is_file():
        print("Running mlx/distill_rust_wasm_corpus.py ->", dist_v10_path)
        subprocess.run(
            [
                sys.executable,
                "-u",
                str(ROOT / "mlx" / "distill_rust_wasm_corpus.py"),
                "--out",
                str(dist_v10_path),
            ],
            check=True,
        )
    if not ood_v11_path.is_file():
        print("Running mlx/gen_ood_rl_specs.py ->", ood_v11_path)
        subprocess.run(
            [
                sys.executable,
                "-u",
                str(ROOT / "mlx" / "gen_ood_rl_specs.py"),
                "--out",
                str(ood_v11_path),
            ],
            check=True,
        )

    all_raw: list[dict[str, Any]] = []
    mbpp_stats: dict[str, int] = {}
    with (
        MaskOracle(binary=args.binary, max_body_tokens=128, max_control_depth=6) as oracle,
        ManifoldClient(binary=args.binary) as mc,
    ):
        if args.mbpp_path.is_file():
            mbpp_tasks = _select_mbpp_candidates(
                args.mbpp_path, forb_prompts, max_tasks=args.max_mbpp
            )
            mbpp_rows, mbpp_stats = _distill_mbpp_with_7b(
                args.model_dir, mbpp_tasks, mc=mc, oracle=oracle
            )
            print("MBPP distillation stats:", mbpp_stats)
            all_raw.extend(mbpp_rows)

        for p in (dist_v10_path, ood_v11_path):
            if p.is_file():
                rows = [
                    json.loads(line)
                    for line in p.read_text(encoding="utf-8").splitlines()
                    if line.strip()
                ]
                print(f"Loaded {len(rows)} raw rows from {p.name}")
                all_raw.extend(rows)

        # Verify compressed Macro-IR and strip all eval collisions
        final_rows, c_stats = _compress_and_verify_rows(
            all_raw,
            oracle=oracle,
            mc=mc,
            forb_prompts=forb_prompts,
            forb_toks=forb_toks,
            forb_digs=forb_digs,
        )

    args.out.parent.mkdir(parents=True, exist_ok=True)
    with args.out.open("w", encoding="utf-8") as fh:
        for r in final_rows:
            fh.write(json.dumps(r, separators=(",", ":")) + "\n")

    by_src = collections.Counter(r["source"] for r in final_rows)
    by_cat = collections.Counter(r["category"] for r in final_rows)
    mean_raw = sum(r["raw_len"] for r in final_rows) / max(len(final_rows), 1)
    mean_mac = sum(r["macro_len"] for r in final_rows) / max(len(final_rows), 1)
    print(
        f"\nSaved {len(final_rows)} verified Macro-IR rows -> {args.out} "
        f"({mean_raw:.1f} -> {mean_mac:.1f} mean tok, {mean_raw / max(mean_mac, 1e-6):.2f}x shorter, "
        f"{time.perf_counter() - t0:.1f}s)"
    )
    print(f"  by_source={dict(by_src)}")
    print(f"  by_cat={dict(by_cat)}")
    print(f"  compress_stats={c_stats}")


if __name__ == "__main__":
    main()
