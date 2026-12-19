# /// script
# requires-python = ">=3.11"
# dependencies = [
#   "torch>=2.7.0",
#   "transformers>=4.49.0,<6.0.0",
#   "safetensors>=0.4.5",
#   "huggingface_hub>=0.28.0",
#   "accelerate>=1.0.0",
# ]
# ///
"""Generate genuinely free-form, natural-English OOD RL tasks via `Qwen2.5-Coder-32B-Instruct`.

Prompts `32B` with ~500 diverse algorithmic theme cards (`4` diverse samples per card at
`temperature=0.85, top_p=0.95`) to invent brand-new self-contained `#![no_std]` Rust->Wasm tasks
(never templated siblings of SFT!), saving incremental JSONL to HF Hub dataset repo.

Output JSONL schema per row:
  {
    "id": str,
    "family": str,
    "prompt": str,
    "param_types": list[str],
    "result_type": str,
    "has_memory": bool,
    "elem_kind": "none"|"u8"|"i32"|"i64"|"f32",
    "has_store": bool,
    "rust_fn": str
  }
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

_JSON_BLOCK_RE = re.compile(r"\{[^{}]*\"prompt\"[^{}]*\"rust_fn\"[^{}]*\}", re.DOTALL)
_FN_RE = re.compile(
    r'pub\s+(?:unsafe\s+)?extern\s+"C"\s+fn\s+solve\s*\([^)]*\)\s*->\s*(?:i32|i64|f32)\s*\{'
)

FAMILIES: tuple[tuple[str, list[str]], ...] = (
    (
        "bit_tricks_and_mod",
        [
            "Hacker's Delight power-of-two bit manipulation",
            "branchless signed integer clamping and signum",
            "nibble/byte extraction and packing inside an i32",
            "unsigned modulo divisibility and wrap-around offset",
            "masked bitfield toggle/clear/isolate/test",
            "overflow-safe midpoint or rounding alignment",
            "parity / alternating flag via bitwise operations",
            "multi-constant polynomial or hash avalanche step",
        ],
    ),
    (
        "i64_and_f32_numeric",
        [
            "64-bit integer wrapping arithmetic and bit mixing",
            "64-bit signed comparison, min/max, or clamping",
            "64-bit shift-XOR-multiply hash compression",
            "f32 linear interpolation, midpoint, or affine transform",
            "f32 absolute difference, clamp to interval, or ReLU",
            "f32 polynomial evaluation or quadratic discriminant",
            "f32 threshold indicator returning i32 0 or 1",
            "i32 to f32 scaling or f32 comparison select",
        ],
    ),
    (
        "iterative_classic_loops",
        [
            "population count or masked Hamming distance loop",
            "bit-length / unsigned right-shift step counting",
            "base-k digit sum or digit counting loop",
            "integer square root floor or repeated multiplication power",
            "subtraction-based GCD or divisibility counting loop",
            "step-k accumulation with odd/even or mod filter",
            "linear/XOR recurrence loop over n iterations",
            "conditional break/branch loop computing a bounded metric",
        ],
    ),
    (
        "inclusive_range_loops",
        [
            "inclusive 1..=n sum of polynomial/quadratic terms",
            "inclusive 1..=n counting integers matching two conditions",
            "inclusive 0..=n alternating-sign or piecewise sum",
            "inclusive 1..=n XOR-accumulation with index transform",
            "inclusive a..=b range sum, product, or count",
            "inclusive 1..=n factorial-like or weighted recurrence",
            "inclusive 1..=n sum of squares/cubes with offset",
            "inclusive 1..=n filtering by remainder mod k",
        ],
    ),
    (
        "u8_slice_algorithms",
        [
            "byte slice max, min, or range (max - min) with empty guard",
            "byte slice ASCII category counting (digits/upper/lower/printable)",
            "byte slice rolling hash (djb2/mul-add/rotate-xor style)",
            "byte slice first or last index search returning index or -1",
            "byte slice count matching range [lo..=hi] or predicate",
            "byte slice XOR/additive checksum with seed constant",
            "byte slice adjacent pair comparison counting",
            "in-place byte slice transform (XOR/add/fill/mask) returning len",
        ],
    ),
    (
        "i32_i64_slice_algorithms",
        [
            "i32 slice sum of absolute values or squared elements",
            "i32 slice count strictly positive, negative, or above threshold",
            "i32 slice min, max, argmax, or argmin with empty guard",
            "i32 slice first/last index of target value",
            "i32 slice rolling hash or weighted positional sum",
            "i64 slice sum, XOR reduction, or count positive elements",
            "i32 slice adjacent differences or monotonicity count",
            "in-place i32 slice transform (scale/add/xor/mask) returning len",
        ],
    ),
    (
        "nested_and_multiphase",
        [
            "2D rectangular nested loop i=0..a-1, j=0..b-1 sum or count",
            "triangular nested loop i=0..n-1, j=0..=i sum or XOR",
            "upper-triangular nested loop 0<=i<=j<n pair counting",
            "two-phase sequential scalar loop feeding phase-1 result into phase-2",
            "two-pass byte slice algorithm (compute sum/max then count/compare)",
            "two-pass i32 slice algorithm (compute total then filter)",
            "nested loop with modulo or parity filter inside inner loop",
            "two-phase loop combining sum phase and XOR/count phase",
        ],
    ),
    (
        "multi_condition_branching",
        [
            "3-way signed classification returning -1, 0, or 1",
            "piecewise function with 3 branches over i32 input",
            "median-like or min/max of three i32 values",
            "interval membership / clamped range mapping",
            "compound boolean predicate with && and || returning 0 or 1",
            "leap/divisibility-style multi-rule integer classifier",
            "order-sensitive non-commutative expression with branch",
            "two-argument comparison selecting between two arithmetic formulas",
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
        "Use a small non-trivial constant (like 3, 5, 7, 11, 13, 17, 19, 31, 65, 90).",
        "Handle zero or empty inputs cleanly with no panics.",
        "Make the operation clearly non-commutative or order-sensitive.",
        "Keep the loop bounded and simple enough for <= 80 Wasm instructions.",
        "Use wrapping_add/wrapping_sub/wrapping_mul for integer arithmetic.",
    ]
    idx = 0
    while len(cards) < n_cards:
        for fam, topics in FAMILIES:
            for topic in topics:
                if len(cards) >= n_cards:
                    break
                cards.append(
                    {
                        "card_id": f"card_{idx:04d}_{fam}",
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


def _format_card_prompt(card: dict[str, Any]) -> str:
    fam = card["family"]
    is_slice = fam in ("u8_slice_algorithms", "i32_i64_slice_algorithms") or (
        fam == "nested_and_multiphase" and "slice" in card["topic"]
    )
    mem_hint = ""
    if is_slice:
        mem_hint = (
            "- For slice functions use raw pointers `ptr: *const u8` / `*const i32` / `*const i64` "
            "(or `*mut u8` / `*mut i32` for in-place mutation) and `len: i32` with `while i < len` "
            "and `*ptr.add(i as usize)`. Never use `slice::from_raw_parts` or indexing `a[i]`.\n"
        )
    return (
        f"Invent ONE novel, self-contained `#![no_std]` WebAssembly kernel task for the topic:\n"
        f"  Topic: {card['topic']}\n"
        f"  Style: {card['style']}\n"
        f"  Constraint: {card['twist']} (variation #{card['seed_hint'] % 97})\n\n"
        "Requirements:\n"
        '- Function name MUST be `solve`: `pub extern "C" fn solve(...) -> T` (or `pub unsafe extern "C" fn solve(...) -> T` for pointer slices).\n'
        '- Only `i32`, `i64`, `f32` scalar params/results (plus raw pointers `*const`/`*mut` `u8`/`i32`/`i64` for slice tasks; record pointer params as `"i32"` in `param_types`).\n'
        "- No `std`, no `Vec`, no `String`, no recursion, no division/mod by a runtime variable (constant non-zero divisor/mod is fine), no panics, no `.unwrap()`.\n"
        "- Keep `prompt` crisp (1 sentence, <= 180 chars), natural English, unambiguously specifying edge cases and return type.\n"
        f"{mem_hint}"
        "Output ONLY a single valid JSON object with these exact keys (no markdown commentary):\n"
        '{"prompt":"...","param_types":["i32"],"result_type":"i32","has_memory":false,"elem_kind":"none","has_store":false,"rust_fn":"pub extern \\"C\\" fn solve(...) -> ... { ... }"}'
    )


def _extract_task_json(raw_text: str) -> dict[str, Any] | None:
    txt = raw_text.strip()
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
    parser = argparse.ArgumentParser(description="Generate free-form 32B OOD RL bank on HF Jobs")
    parser.add_argument("--model-path", type=str, default="Qwen/Qwen2.5-Coder-32B-Instruct")
    parser.add_argument("--num-cards", type=int, default=500)
    parser.add_argument("--num-samples", type=int, default=4)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--max-new-tokens", type=int, default=320)
    parser.add_argument("--temperature", type=float, default=0.85)
    parser.add_argument("--top-p", type=float, default=0.95)
    parser.add_argument("--seed", type=int, default=16320)
    parser.add_argument("--out-jsonl", type=Path, default=Path("/tmp/raw_ood_rl_32b.jsonl"))
    parser.add_argument("--push-every", type=int, default=100)
    parser.add_argument("--hf-push-repo", type=str, default=None)
    parser.add_argument("--hf-push-path", type=str, default="v16/raw_ood_rl_32b.jsonl")
    parser.add_argument("--self-test", action="store_true")
    args = parser.parse_args()

    if args.self_test:
        sample = (
            '```json\n{"prompt":"Return 1 if x is divisible by 7 and odd, else 0.",'
            '"param_types":["i32"],"result_type":"i32","has_memory":false,'
            '"elem_kind":"none","has_store":false,'
            '"rust_fn":"pub extern \\"C\\" fn solve(x: i32) -> i32 { if (x & 1) == 1 && (x as u32 % 7) == 0 { 1 } else { 0 } }"}\n```'
        )
        parsed = _extract_task_json(sample)
        assert parsed is not None and parsed["result_type"] == "i32"
        cards = _build_theme_cards(16, 42)
        assert len(cards) == 16 and "solve" in _format_card_prompt(cards[0])
        print("SELF-TEST OK (parser + theme cards)")
        return

    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer

    cards = _build_theme_cards(args.num_cards, args.seed)
    print(f"Built {len(cards)} theme cards x {args.num_samples} samples", flush=True)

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
    print(f"Model ready on {device} ({dtype}), vram_gb={vram_gb:.2f}", flush=True)

    args.out_jsonl.parent.mkdir(parents=True, exist_ok=True)
    t0 = time.perf_counter()
    total_parsed = 0
    seen_prompts: set[str] = set()
    done_since_push = 0

    with args.out_jsonl.open("w", encoding="utf-8") as fh:
        for s in range(0, len(cards), args.batch_size):
            batch = cards[s : s + args.batch_size]
            texts = [
                tok.apply_chat_template(
                    [{"role": "user", "content": _format_card_prompt(c)}],
                    tokenize=False,
                    add_generation_prompt=True,
                )
                for c in batch
            ]
            enc = tok(texts, return_tensors="pt", padding=True, truncation=True, max_length=512).to(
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
            for bi, c in enumerate(batch):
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
                        "id": f"{c['card_id']}_s{ri}",
                        "family": c["family"],
                        **parsed,
                    }
                    fh.write(json.dumps(rec, separators=(",", ":")) + "\n")
                    total_parsed += 1
            fh.flush()
            done = s + len(batch)
            done_since_push += len(batch)
            el = time.perf_counter() - t0
            eta = (el / done) * (len(cards) - done)
            print(
                f"  [gen-ood-32b] {done:04d}/{len(cards)} unique_parsed={total_parsed} "
                f"({el:.1f}s, eta={eta:.0f}s)",
                flush=True,
            )
            if done_since_push >= args.push_every:
                _maybe_push_hf(args.out_jsonl, args.hf_push_repo, args.hf_push_path)
                done_since_push = 0

    _maybe_push_hf(args.out_jsonl, args.hf_push_repo, args.hf_push_path)
    print(
        f"Done: {len(cards)} cards -> {total_parsed} unique tasks in {time.perf_counter() - t0:.1f}s",
        flush=True,
    )


if __name__ == "__main__":
    main()
