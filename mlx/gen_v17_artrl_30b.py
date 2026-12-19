# /// script
# requires-python = ">=3.11"
# dependencies = [
#   "torch>=2.7.0",
#   "transformers>=4.51.0,<6.0.0",
#   "safetensors>=0.4.5",
#   "huggingface_hub>=0.28.0",
#   "accelerate>=1.0.0",
# ]
# ///
"""ArtRL Frontier Engine powered by `Qwen/Qwen3-Coder-30B-A3B-Instruct` (cloud-only MoE).

Supports two modes on HF Jobs (`rtx-pro-6000`):
  1. `--mode generate`: Generates a targeted free-form OOD RL bank heavily weighted toward
     weak algorithmic families (`u8`/`i32`/`i64` slices, 2-pass/2D nested loops, Hacker's Delight
     bit hacks, and `i64`/`f32` numeric kernels) with explicit `#![no_std]` raw-pointer examples.
  2. `--mode rewrite`: True ArtRL (`2612.21970`) trace-guided frontier rewriting — reads
     `v17` SFT's actual frontier probe traces (`0/8` failures & `7..8/8` trivial wins) and rewrites:
       - `0/8` hard tasks -> stepping-stone sub-tasks preserving the core algorithmic skill,
       - `7..8/8` saturated tasks -> hardened compositional/edge-case/multi-pass variants,
     exploding the `1..6/8` Goldilocks GRPO frontier from dozens to 500–1,000+ verified tasks.
"""

from __future__ import annotations

import argparse
import json
import os
import random
import re
import time
from pathlib import Path
from typing import Any

_THINK_RE = re.compile(r"<think>.*?</think>", re.DOTALL)
_JSON_BLOCK_RE = re.compile(r"\{[^{}]*\"prompt\"[^{}]*\"rust_fn\"[^{}]*\}", re.DOTALL)
_FN_RE = re.compile(
    r'pub\s+(?:unsafe\s+)?extern\s+"C"\s+fn\s+solve\s*\([^)]*\)\s*->\s*(?:i32|i64|f32)\s*\{'
)

# Weighted families targeting v16's exact bottlenecks (60% slices + multi-phase + bit hacks)
FAMILIES: tuple[tuple[str, int, list[str]], ...] = (
    (
        "u8_slice_algorithms",
        2,
        [
            "byte slice max, min, or (max - min) range with empty-slice guard returning 0",
            "byte slice ASCII classification count (digits, uppercase, lowercase, vowels, whitespace)",
            "byte slice rolling polynomial or DJB2-style wrapping hash with seed",
            "byte slice first or last index search for target byte returning index or -1",
            "byte slice count matching range [lo..=hi] or bitwise mask predicate",
            "byte slice XOR/additive checksum combined with positional index weight",
            "byte slice adjacent-pair count (rising b[i]>b[i-1], equal, or abs diff > k)",
            "in-place byte slice transform (XOR, add mod 256, clamp, zero-below, ASCII case) returning len or count",
        ],
    ),
    (
        "i32_i64_slice_algorithms",
        2,
        [
            "i32 slice sum of absolute values or squared elements",
            "i32 slice count strictly positive, negative, odd/even, or above runtime threshold",
            "i32 slice max, min, argmax, or argmin with empty guard returning 0 or -1",
            "i32 slice first or last index of target value returning index or -1",
            "i32 slice rolling hash or weighted positional sum sum((i+k)*a[i])",
            "i64 slice sum, XOR reduction, count negative/even, or masked sum",
            "i32 slice adjacent differences sum or strictly-increasing pair count",
            "in-place i32 slice transform (add, scale, XOR, mask, clamp) returning len",
        ],
    ),
    (
        "nested_and_multiphase",
        2,
        [
            "2D rectangular nested loop i=0..a, j=0..b accumulating (c1*i + c2*j) with mod/parity filter",
            "triangular nested loop i=0..n, j=0..i or j=0..=i summing or XORing pair expressions",
            "two-phase sequential scalar loop where phase-1 total/count feeds into phase-2 condition",
            "two-pass byte slice algorithm: pass 1 finds max/min/sum, pass 2 counts or sums deltas",
            "two-pass byte slice algorithm: pass 1 computes checksum, pass 2 mutates bytes in place",
            "two-pass i32 slice algorithm: pass 1 finds max or total, pass 2 counts/sums elements vs pass-1 stat",
            "three-phase scalar accumulator combining sum, filtered count, and XOR phases",
            "nested loop counting pairs (i, j) where (i ^ j) & mask == 0 or (i * j) > threshold",
        ],
    ),
    (
        "bit_tricks_and_mod",
        2,
        [
            "Hacker's Delight bit manipulation: clear/isolate lowest set bit, power-of-two test, trailing 1s",
            "32-bit rotate left/right by constant k or swap nibbles/bytes inside an i32",
            "bitfield extraction, masking, and packing across two i32 arguments",
            "power-of-two alignment rounding up or down using bit masks",
            "branchless signed clamp, signum, abs, or opposite-sign test",
            "overflow-safe unsigned midpoint or bitwise blend (a & ~m) | (b & m)",
            "parity fold or Hamming distance bit-clearing loop over i32",
            "unsigned modulo divisibility, remainder bucket, and wrap-around offset",
        ],
    ),
    (
        "iterative_and_inclusive_loops",
        1,
        [
            "population count, trailing-zero count, or bit-length loop over unsigned i32",
            "base-10 or base-k digit sum / digit count iterative loop",
            "integer square root floor or repeated wrapping multiplication loop",
            "subtraction-based GCD or divisor counting loop",
            "inclusive 1..=n sum of quadratic/linear polynomial or filtered mod terms",
            "inclusive 0..=n alternating-sign or piecewise accumulation",
            "inclusive a..=b range sum, XOR, or condition count",
            "step-k accumulation loop with odd/even or bitmask filter",
        ],
    ),
    (
        "i64_f32_and_branching",
        1,
        [
            "64-bit integer bit mixing, clear lowest bit, or shift-XOR-multiply hash",
            "64-bit signed clamping, min/max, or wrapping affine expression",
            "f32 linear interpolation, affine transform, or quadratic polynomial",
            "f32 absolute difference, clamp to interval, or ReLU returning f32",
            "f32 threshold or range classifier returning i32 0 or 1",
            "3-way signed classification or piecewise 3-branch i32 formula",
            "median or min/max of three i32 values",
            "non-commutative order-sensitive expression with compound boolean branch",
        ],
    ),
)


def _build_theme_cards(n_cards: int, seed: int) -> list[dict[str, Any]]:
    rng = random.Random(seed)
    cards: list[dict[str, Any]] = []
    styles = [
        "concise one-sentence problem statement",
        "math-formula-oriented specification",
        "systems/embedded protocol style description",
        "algorithmic coding-challenge phrasing",
    ]
    twists = [
        "Use a small clean constant (e.g. 3, 5, 7, 11, 13, 15, 16, 31, 32, 48, 65, 97, 128).",
        "Handle zero, negative, or empty inputs cleanly with no panics or infinite loops.",
        "Make the operation clearly non-commutative or order-sensitive.",
        "Keep the loop bounded and concise (<= 90 Wasm instructions).",
        "Use wrapping_add / wrapping_sub / wrapping_mul for integer arithmetic.",
    ]
    idx = 0
    while len(cards) < n_cards:
        for fam, weight, topics in FAMILIES:
            for _ in range(weight):
                for topic in topics:
                    if len(cards) >= n_cards:
                        break
                    cards.append(
                        {
                            "card_id": f"v17_{idx:04d}_{fam}",
                            "family": fam,
                            "topic": topic,
                            "style": rng.choice(styles),
                            "twist": rng.choice(twists),
                            "seed_hint": rng.randint(1, 99999),
                        }
                    )
                    idx += 1
    rng.shuffle(cards)
    return cards


def _slice_template_hint(fam: str, topic: str) -> str:
    if fam == "u8_slice_algorithms" or (fam == "nested_and_multiphase" and "byte slice" in topic):
        return (
            "- For `u8` slices follow this exact `#![no_std]` raw-pointer style (NO `slice::from_raw_parts`, NO `a[i]`):\n"
            '  `pub unsafe extern "C" fn solve(ptr: *const u8, len: i32) -> i32 { let mut i: i32 = 0; let mut acc: i32 = 0; '
            "while i < len { let b = *ptr.add(i as usize) as i32; ...; i += 1; } acc }`\n"
            "  (For in-place mutation use `ptr: *mut u8` and `*ptr.add(i as usize) = val as u8;` and set `has_store: true`.)\n"
            '  Always record pointer params as `"i32"` in `param_types`, `has_memory: true`, `elem_kind: "u8"`.\n'
        )
    if fam == "i32_i64_slice_algorithms" or (
        fam == "nested_and_multiphase" and "i32 slice" in topic
    ):
        return (
            "- For `i32`/`i64` slices follow this exact `#![no_std]` raw-pointer style (NO `slice::from_raw_parts`, NO `a[i]`):\n"
            '  `pub unsafe extern "C" fn solve(ptr: *const i32, len: i32) -> i32 { let mut i: i32 = 0; let mut acc: i32 = 0; '
            "while i < len { let v = *ptr.add(i as usize); ...; i += 1; } acc }`\n"
            "  (Or `*const i64` / `*mut i32` for i64 / in-place mutation.)\n"
            '  Always record pointer params as `"i32"` in `param_types`, `has_memory: true`, `elem_kind: "i32"` or `"i64"`.\n'
        )
    return ""


def _format_card_prompt(card: dict[str, Any]) -> str:
    mem_hint = _slice_template_hint(card["family"], card["topic"])
    return (
        f"Invent ONE novel, self-contained `#![no_std]` WebAssembly kernel task for the topic:\n"
        f"  Topic: {card['topic']}\n"
        f"  Style: {card['style']}\n"
        f"  Constraint: {card['twist']} (variation #{card['seed_hint'] % 101})\n\n"
        "Requirements:\n"
        '- Function MUST be named `solve`: `pub extern "C" fn solve(...) -> T` (or `pub unsafe extern "C" fn solve(...) -> T` for pointer slices).\n'
        '- Only `i32`, `i64`, `f32` scalar params/results (plus raw pointers `*const`/`*mut` `u8`/`i32`/`i64` for slice tasks; record pointers as `"i32"` in `param_types`).\n'
        "- No `std`, no `Vec`, no `String`, no recursion, no division/mod by a runtime variable (constant non-zero divisor/mod is fine), no panics, no `.unwrap()`.\n"
        "- Keep `prompt` crisp (1 sentence, <= 185 chars), natural English, unambiguously specifying edge cases and return type.\n"
        f"{mem_hint}"
        "Output ONLY a single valid JSON object with these exact keys (no markdown commentary):\n"
        '{"prompt":"...","param_types":["i32"],"result_type":"i32","has_memory":false,"elem_kind":"none","has_store":false,"rust_fn":"pub extern \\"C\\" fn solve(...) -> ... { ... }"}'
    )


def _format_artrl_rewrite_prompt(trace: dict[str, Any], variant_idx: int) -> str:
    bucket = str(trace.get("bucket") or "zero_fail")
    orig_prompt = str(trace.get("prompt") or "").strip()
    ptypes = trace.get("param_types") or ["i32"]
    rtype = str(trace.get("result_type") or "i32")
    has_mem = bool(trace.get("has_memory"))
    ek = str(trace.get("elem_kind") or ("u8" if has_mem else "none"))
    rust_ref = str(trace.get("rust_fn") or "").strip()
    fail_toks = trace.get("sample_fail_tokens") or []
    fail_str = " ".join(str(t) for t in fail_toks[:28]) if fail_toks else ""
    mem_hint = (
        _slice_template_hint(
            "u8_slice_algorithms" if ek == "u8" else "i32_i64_slice_algorithms", ""
        )
        if has_mem
        else ""
    )

    if bucket == "zero_fail":
        directive = (
            "The student Wasm compiler got **0/8** on this task (too hard right now).\n"
            f"Create **stepping-stone variant #{variant_idx + 1}**: a slightly simpler, cleanly solvable `#![no_std]` Rust->Wasm kernel "
            "that teaches the SAME core algorithmic idiom (same type signature or slice/loop/bitwise pattern), "
            "but reduces complexity along one axis (e.g. fewer nested conditions, cleaner constants, or isolating one phase of a multi-phase algorithm)."
        )
        if fail_str:
            directive += f"\nStudent's failing Macro-IR prefix: `{fail_str}`"
    else:
        directive = (
            "The student Wasm compiler already gets **7–8/8** on this task (too easy / saturated).\n"
            f"Create **hardened frontier variant #{variant_idx + 1}**: a noticeably harder, richer `#![no_std]` Rust->Wasm kernel "
            "building on this task by adding ONE realistic algorithmic twist (e.g. an extra filter/condition, a second pass, "
            "an in-place slice mutation, a positional weight, a bitmask twist, or an empty/edge-case guard) while staying <= 90 Wasm instructions."
        )

    ref_block = f"\nOriginal Rust reference:\n```rust\n{rust_ref}\n```" if rust_ref else ""
    return (
        f"Original task: {orig_prompt}\n"
        f"Signature: fn({','.join(str(p) for p in ptypes)}) -> {rtype} | has_memory={str(has_mem).lower()} elem_kind={ek}"
        f"{ref_block}\n\n"
        f"{directive}\n\n"
        "Requirements:\n"
        '- Function MUST be named `solve`: `pub extern "C" fn solve(...) -> T` (or `pub unsafe extern "C" fn solve(...) -> T` for pointer slices).\n'
        '- Only `i32`, `i64`, `f32` scalars (and raw pointers `*const`/`*mut` `u8`/`i32`/`i64` recorded as `"i32"` in `param_types`).\n'
        "- No `std`, no `Vec`, no `String`, no recursion, no division/mod by runtime variables, no panics, no `.unwrap()`.\n"
        "- The rewritten `prompt` MUST be distinctly worded from the original (1 crisp sentence, <= 185 chars).\n"
        f"{mem_hint}"
        "Output ONLY a single valid JSON object with these exact keys (no markdown commentary):\n"
        '{"prompt":"...","param_types":["i32"],"result_type":"i32","has_memory":false,"elem_kind":"none","has_store":false,"rust_fn":"pub extern \\"C\\" fn solve(...) -> ... { ... }"}'
    )


def _extract_task_json(raw_text: str) -> dict[str, Any] | None:
    txt = _THINK_RE.sub("", raw_text).strip()
    if "```json" in txt:
        txt = txt.split("```json", 1)[1].split("```", 1)[0].strip()
    elif "```" in txt:
        txt = txt.split("```", 1)[1].split("```", 1)[0].strip()
    candidates = [txt]
    m = _JSON_BLOCK_RE.search(txt)
    if m and m.group(0) != txt:
        candidates.append(m.group(0))
    for cand in candidates:
        try:
            obj = json.loads(cand)
        except Exception:
            continue
        if not isinstance(obj, dict):
            continue
        prompt = str(obj.get("prompt") or "").strip()
        rust_fn = str(obj.get("rust_fn") or "").strip()
        ptypes = obj.get("param_types")
        rtype = str(obj.get("result_type") or "")
        if not (12 <= len(prompt) <= 220):
            continue
        if not isinstance(ptypes, list) or not (1 <= len(ptypes) <= 3):
            continue
        if not all(p in ("i32", "i64", "f32") for p in ptypes):
            continue
        if rtype not in ("i32", "i64", "f32"):
            continue
        if not _FN_RE.search(rust_fn):
            continue
        if any(
            bad in rust_fn
            for bad in (
                "std::",
                "vec!",
                "format!",
                "panic!",
                "String",
                "Vec<",
                "println!",
                "from_raw_parts",
                "unwrap",
            )
        ):
            continue
        has_mem = bool(obj.get("has_memory")) or ("*const" in rust_fn) or ("*mut" in rust_fn)
        has_store = bool(obj.get("has_store")) or ("*mut" in rust_fn)
        ek = str(obj.get("elem_kind") or "none").lower()
        if has_mem and ek not in ("u8", "i32", "i64", "f32"):
            if "*const i64" in rust_fn or "*mut i64" in rust_fn:
                ek = "i64"
            elif "*const i32" in rust_fn or "*mut i32" in rust_fn:
                ek = "i32"
            elif "*const f32" in rust_fn or "*mut f32" in rust_fn:
                ek = "f32"
            else:
                ek = "u8"
        if not has_mem:
            ek = "none"
        return {
            "prompt": prompt,
            "param_types": [str(p) for p in ptypes],
            "result_type": rtype,
            "has_memory": has_mem,
            "elem_kind": ek,
            "has_store": has_store,
            "rust_fn": rust_fn,
        }
    return None


def _maybe_push_hf(local_path: Path, repo_id: str | None, repo_path: str | None) -> None:
    if not repo_id or not repo_path or not local_path.is_file():
        return
    token = os.environ.get("HF_TOKEN") or None
    from huggingface_hub import HfApi

    HfApi(token=token).upload_file(
        path_or_fileobj=str(local_path),
        path_in_repo=repo_path,
        repo_id=repo_id,
        repo_type="dataset",
    )
    print(f"  [hf-upload] {local_path.name} -> datasets/{repo_id}/{repo_path}", flush=True)


def _load_pretrained_compat(model_cls: Any, model_name: str, *, dtype: Any, device: Any) -> Any:
    kwargs: dict[str, Any] = {"low_cpu_mem_usage": True, "dtype": dtype}
    if device.type == "cuda":
        kwargs["device_map"] = "cuda:0"
        kwargs["attn_implementation"] = "sdpa"
    try:
        model = model_cls.from_pretrained(model_name, **kwargs)
    except TypeError:
        kwargs.pop("dtype", None)
        kwargs["torch_dtype"] = dtype
        model = model_cls.from_pretrained(model_name, **kwargs)
    if device.type == "cuda" and next(model.parameters()).device.type != "cuda":
        model = model.to(device)
    return model


def main() -> None:
    parser = argparse.ArgumentParser(
        description="ArtRL Frontier Engine (Qwen/Qwen3-Coder-30B-A3B-Instruct)"
    )
    parser.add_argument("--mode", type=str, choices=("generate", "rewrite"), default="generate")
    parser.add_argument("--model-path", type=str, default="Qwen/Qwen3-Coder-30B-A3B-Instruct")
    parser.add_argument("--traces-jsonl", type=Path, default=None)
    parser.add_argument("--max-traces", type=int, default=600)
    parser.add_argument("--num-cards", type=int, default=600)
    parser.add_argument("--num-samples", type=int, default=4)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--max-new-tokens", type=int, default=340)
    parser.add_argument("--temperature", type=float, default=0.80)
    parser.add_argument("--top-p", type=float, default=0.95)
    parser.add_argument("--seed", type=int, default=17300)
    parser.add_argument("--out-jsonl", type=Path, default=Path("/tmp/raw_ood_rl_30b_v17.jsonl"))
    parser.add_argument("--push-every", type=int, default=120)
    parser.add_argument("--hf-push-repo", type=str, default=None)
    parser.add_argument("--hf-push-path", type=str, default="v17/raw_ood_rl_30b_v17.jsonl")
    parser.add_argument("--self-test", action="store_true")
    args = parser.parse_args()

    if args.self_test:
        sample = (
            '<think>planning...</think>\n```json\n{"prompt":"Count bytes > 64 in u8 slice (ptr, len).",'
            '"param_types":["i32","i32"],"result_type":"i32","has_memory":true,'
            '"elem_kind":"u8","has_store":false,'
            '"rust_fn":"pub unsafe extern \\"C\\" fn solve(ptr: *const u8, len: i32) -> i32 { let mut i = 0; let mut c = 0; while i < len { if *ptr.add(i as usize) > 64 { c += 1; } i += 1; } c }"}\n```'
        )
        parsed = _extract_task_json(sample)
        assert parsed is not None and parsed["has_memory"] and parsed["elem_kind"] == "u8"
        cards = _build_theme_cards(24, 42)
        assert len(cards) == 24 and "solve" in _format_card_prompt(cards[0])
        rw = _format_artrl_rewrite_prompt(
            {
                "bucket": "zero_fail",
                "prompt": "Two-pass slice algorithm",
                "param_types": ["i32", "i32"],
                "result_type": "i32",
                "has_memory": True,
                "elem_kind": "u8",
                "sample_fail_tokens": ["zero_l2", "local_get_1"],
            },
            0,
        )
        assert "0/8" in rw and "stepping-stone" in rw
        print("SELF-TEST OK (parser + weighted theme cards + ArtRL rewrite prompts)")
        return

    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer

    rng = random.Random(args.seed)
    items: list[dict[str, Any]] = []
    if args.mode == "generate":
        cards = _build_theme_cards(args.num_cards, args.seed)
        for c in cards:
            items.append(
                {
                    "id": c["card_id"],
                    "family": c["family"],
                    "origin": "v17_gen_30b",
                    "user_prompt": _format_card_prompt(c),
                }
            )
        print(
            f"[mode=generate] Built {len(items)} weighted cards x {args.num_samples} samples",
            flush=True,
        )
    else:
        if args.traces_jsonl is None or not args.traces_jsonl.is_file():
            raise FileNotFoundError(f"Missing --traces-jsonl: {args.traces_jsonl}")
        raw_traces = [
            json.loads(line)
            for line in args.traces_jsonl.read_text(encoding="utf-8").splitlines()
            if line.strip()
        ]
        zeros = [t for t in raw_traces if t.get("bucket") == "zero_fail"]
        sats = [t for t in raw_traces if t.get("bucket") == "saturated"]
        rng.shuffle(zeros)
        rng.shuffle(sats)
        # Balanced ArtRL mix: 60% stepping-stones from 0/8 failures, 40% hardened extensions from 7-8/8
        n_z = min(len(zeros), int(args.max_traces * 0.60))
        n_s = min(len(sats), args.max_traces - n_z)
        chosen = zeros[:n_z] + sats[:n_s]
        rng.shuffle(chosen)
        for idx, tr in enumerate(chosen):
            bkt = str(tr.get("bucket") or "zero_fail")
            items.append(
                {
                    "id": f"artrl_{bkt}_{idx:04d}",
                    "family": f"artrl_{bkt}_{tr.get('family', 'mixed')}",
                    "origin": f"v17_artrl_{bkt}",
                    "user_prompt": _format_artrl_rewrite_prompt(tr, idx % 2),
                }
            )
        print(
            f"[mode=rewrite] Loaded {len(raw_traces)} traces -> selected {len(items)} "
            f"(zero_fail={n_z}, saturated={n_s}) x {args.num_samples} rewrites",
            flush=True,
        )

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    dtype = torch.bfloat16 if device.type == "cuda" else torch.float32
    tok = AutoTokenizer.from_pretrained(
        args.model_path, trust_remote_code=False, padding_side="left"
    )
    if tok.pad_token_id is None:
        tok.pad_token_id = tok.eos_token_id
    model = _load_pretrained_compat(
        AutoModelForCausalLM, args.model_path, dtype=dtype, device=device
    )
    model.eval()
    vram_gb = torch.cuda.memory_allocated() / 1e9 if device.type == "cuda" else 0.0
    print(
        f"Model ready: {args.model_path} on {device} ({dtype}), vram_gb={vram_gb:.2f}", flush=True
    )

    args.out_jsonl.parent.mkdir(parents=True, exist_ok=True)
    t0 = time.perf_counter()
    total_parsed = 0
    seen_prompts: set[str] = set()
    done_since_push = 0

    with args.out_jsonl.open("w", encoding="utf-8") as fh:
        for s in range(0, len(items), args.batch_size):
            batch = items[s : s + args.batch_size]
            texts = [
                tok.apply_chat_template(
                    [{"role": "user", "content": it["user_prompt"]}],
                    tokenize=False,
                    add_generation_prompt=True,
                )
                for it in batch
            ]
            enc = tok(texts, return_tensors="pt", padding=True, truncation=True, max_length=768).to(
                model.device
            )
            p_len = int(enc["input_ids"].shape[1])
            with torch.no_grad():
                out = model.generate(
                    **enc,
                    max_new_tokens=args.max_new_tokens,
                    do_sample=True,
                    temperature=args.temperature,
                    top_p=args.top_p,
                    num_return_sequences=args.num_samples,
                    pad_token_id=tok.pad_token_id,
                )
            for bi, it in enumerate(batch):
                for ri in range(args.num_samples):
                    txt = tok.decode(
                        out[bi * args.num_samples + ri, p_len:], skip_special_tokens=True
                    )
                    parsed = _extract_task_json(txt)
                    if parsed is None:
                        continue
                    pl = parsed["prompt"].lower()
                    if pl in seen_prompts:
                        continue
                    seen_prompts.add(pl)
                    rec = {
                        "id": f"{it['id']}_s{ri}",
                        "family": it["family"],
                        "origin": it["origin"],
                        **parsed,
                    }
                    fh.write(json.dumps(rec, separators=(",", ":")) + "\n")
                    total_parsed += 1
            fh.flush()
            done = s + len(batch)
            done_since_push += len(batch)
            el = time.perf_counter() - t0
            eta = (el / done) * (len(items) - done)
            print(
                f"  [artrl-30b-{args.mode}] {done:04d}/{len(items)} unique_parsed={total_parsed} "
                f"({el:.1f}s, eta={eta:.0f}s)",
                flush=True,
            )
            if done_since_push >= args.push_every:
                _maybe_push_hf(args.out_jsonl, args.hf_push_repo, args.hf_push_path)
                done_since_push = 0

    _maybe_push_hf(args.out_jsonl, args.hf_push_repo, args.hf_push_path)
    print(
        f"Done ({args.mode}): {len(items)} items -> {total_parsed} unique tasks in {time.perf_counter() - t0:.1f}s",
        flush=True,
    )


if __name__ == "__main__":
    main()
