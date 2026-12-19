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
"""Batched `bf16` Rust-Wasm teacher distillation for Hugging Face Jobs (`Qwen2.5-Coder-32B-Instruct`).

Generates `num_samples` `#![no_std]` `pub extern "C" fn` candidates per prompt (`1` greedy +
`num_samples - 1` sampled), extracts valid function blocks, writes JSONL, and pushes progress
incrementally to a private HF Hub dataset repo so ephemeral containers never lose work.

Usage (Hugging Face Jobs via `uv`):
  HF_TOKEN=$(hf auth token) hf jobs uv run \\
    --name vc-v13-distill-32b \\
    --flavor rtx-pro-6000 \\
    --timeout 18m \\
    --secrets HF_TOKEN \\
    -v hf://datasets/swolf616/vectorcompiler-data-v13:/data:ro \\
    mlx/hf_distill_32b.py \\
    --model-path Qwen/Qwen2.5-Coder-32B-Instruct \\
    --prompts-path /data/v13_32b_prompts.jsonl \\
    --batch-size 16 \\
    --num-samples 4 \\
    --hf-push-repo swolf616/vectorcompiler-data-v13 \\
    --hf-push-path rust_candidates_32b.jsonl
"""

from __future__ import annotations

import argparse
import json
import os
import re
import time
from pathlib import Path
from typing import Any

_FN_RE = re.compile(
    r'pub\s+(?:unsafe\s+)?extern\s+"C"\s+fn\s+[a-zA-Z0-9_]+\s*\([^)]*\)\s*(?:->\s*(?:i32|i64|f32))?\s*\{'
)


def _load_pretrained_compat(model_cls: Any, model_name: str, *, dtype: Any, device: Any) -> Any:
    """Load HF CausalLM directly onto CUDA in `bf16` with SDPA (works across transformers 4.49–5.x)."""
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


def _format_user_prompt(row: dict[str, Any]) -> str:
    ptypes = list(row.get("param_types") or [])
    rtype = str(row.get("result_type") or "i32")
    has_mem = bool(row.get("has_memory"))
    rust_sig = str(row.get("rust_sig") or "").strip()
    task = str(row["prompt"]).strip()
    if rust_sig:
        hint = f"Exact signature: `{rust_sig}`"
    elif ptypes:
        arg_names = (
            ["ptr", "len"]
            if has_mem and len(ptypes) == 2
            else [f"a{i}" for i in range(len(ptypes))]
        )
        sig = ", ".join(f"{n}: {t}" for n, t in zip(arg_names, ptypes, strict=False))
        prefix = "unsafe " if has_mem else ""
        hint = f'Exact signature: `pub {prefix}extern "C" fn solve({sig}) -> {rtype}`'
    else:
        hint = (
            "Use integer/float scalar parameters (`i32`, `i64`, or `f32`) "
            "and return `i32`, `i64`, or `f32`."
        )
    mem_rule = ""
    if has_mem or "*const" in rust_sig or "*mut" in rust_sig:
        mem_rule = (
            "- For memory slices, DO NOT use `slice::from_raw_parts` or `arr[i]` indexing "
            "(avoids panic branches). Use raw pointers inside `while i < len`, e.g.:\n"
            "```rust\n"
            'pub extern "C" fn solve(ptr: *const u8, len: i32) -> i32 {\n'
            "    let mut acc: i32 = 0;\n"
            "    let mut i: i32 = 0;\n"
            "    while i < len {\n"
            "        let b = unsafe { *ptr.add(i as usize) } as i32;\n"
            "        acc = acc.wrapping_add(b);\n"
            "        i = i.wrapping_add(1);\n"
            "    }\n"
            "    acc\n"
            "}\n"
            "```\n"
        )
    return (
        "Write a single `#![no_std]` Rust function for WebAssembly (`wasm32-unknown-unknown`) "
        "solving the task below.\n"
        "Rules:\n"
        '- Exactly one `pub extern "C" fn` (or `pub unsafe extern "C" fn`) using wrapping arithmetic (`wrapping_add`, `wrapping_sub`, `wrapping_mul`).\n'
        "- No `std`, no `Vec`, no `String`, no recursion, no `checked_*`, no `.unwrap()`, no panics, no division by zero.\n"
        "- Output ONLY the Rust function code (no explanation).\n"
        f"- {hint}\n{mem_rule}\nTask: {task}"
    )


def _extract_rust_fn_block(raw_text: str) -> str | None:
    cleaned = raw_text.strip()
    if "```rust" in cleaned:
        cleaned = cleaned.split("```rust", 1)[1]
    if "```" in cleaned:
        cleaned = cleaned.split("```", 1)[0].strip()
    m = _FN_RE.search(cleaned)
    if not m:
        return None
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
    fn_src = cleaned[m.start() : end]
    if any(
        bad in fn_src
        for bad in ("std::", "vec!", "format!", "panic!", "String", "Vec<", "println!")
    ):
        return None
    return fn_src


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
    print(f"  [hf-upload] {local_path.name} -> datasets/{repo_id}/{repo_path}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Batched 32B Rust->Wasm distillation on HF Jobs")
    parser.add_argument("--model-path", type=str, default="Qwen/Qwen2.5-Coder-32B-Instruct")
    parser.add_argument("--prompts-path", type=Path, default=Path("/data/v13_32b_prompts.jsonl"))
    parser.add_argument("--out-jsonl", type=Path, default=Path("/tmp/rust_candidates_32b.jsonl"))
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--num-samples", type=int, default=4)
    parser.add_argument("--max-new-tokens", type=int, default=256)
    parser.add_argument("--max-prompts", type=int, default=0)
    parser.add_argument("--push-every", type=int, default=200)
    parser.add_argument("--resume-from", type=Path, default=None)
    parser.add_argument("--hf-push-repo", type=str, default=None)
    parser.add_argument("--hf-push-path", type=str, default="rust_candidates_32b.jsonl")
    parser.add_argument("--self-test", action="store_true")
    args = parser.parse_args()

    import torch

    if args.self_test:
        from transformers import Qwen2Config, Qwen2ForCausalLM

        print("Running --self-test for hf_distill_32b.py on CPU...")
        cfg = Qwen2Config(
            vocab_size=256,
            hidden_size=64,
            intermediate_size=128,
            num_hidden_layers=2,
            num_attention_heads=4,
            num_key_value_heads=2,
            max_position_embeddings=256,
        )
        model = Qwen2ForCausalLM(cfg).eval()
        inp = torch.randint(1, 200, (2, 8))
        out = model.generate(inp, max_new_tokens=6, do_sample=False)
        sample_safe = '```rust\npub extern "C" fn solve(a: i32) -> i32 { a.wrapping_add(1) }\n```'
        sample_unsafe = (
            '```rust\npub unsafe extern "C" fn solve(ptr: *const i64, len: i32) -> i64 { '
            "let mut s = 0i64; let mut i = 0; while i < len { s = s.wrapping_add(*ptr.add(i as usize)); i += 1; } s }\n```"
        )
        p1 = _extract_rust_fn_block(sample_safe)
        p2 = _extract_rust_fn_block(sample_unsafe)
        assert p1 is not None and "pub extern" in p1
        assert p2 is not None and "pub unsafe extern" in p2
        fmt = _format_user_prompt(
            {
                "prompt": "Sum i64 array (ptr, len).",
                "param_types": ["i32", "i32"],
                "result_type": "i64",
                "has_memory": True,
                "rust_sig": 'pub unsafe extern "C" fn solve(ptr: *const i64, len: i32) -> i64',
            }
        )
        assert "from_raw_parts" in fmt and "*ptr.add" in fmt
        print(f"Self-test OK: gen_shape={tuple(out.shape)} safe_ok=True unsafe_ok=True")
        return

    from transformers import AutoModelForCausalLM, AutoTokenizer

    prompts = [
        json.loads(line)
        for line in args.prompts_path.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    if args.max_prompts > 0:
        prompts = prompts[: args.max_prompts]

    done_ids: set[str] = set()
    open_mode = "w"
    if args.resume_from is not None and args.resume_from.is_file():
        for line in args.resume_from.read_text(encoding="utf-8").splitlines():
            if line.strip():
                rec = json.loads(line)
                if rec.get("id") is not None:
                    done_ids.add(str(rec["id"]))
        if args.resume_from != args.out_jsonl:
            args.out_jsonl.parent.mkdir(parents=True, exist_ok=True)
            args.out_jsonl.write_text(
                args.resume_from.read_text(encoding="utf-8"), encoding="utf-8"
            )
        open_mode = "a"
        prompts = [r for r in prompts if str(r.get("id")) not in done_ids]
        print(f"Resumed: skipped {len(done_ids)} completed prompts, {len(prompts)} remaining")
    else:
        print(f"Loaded {len(prompts)} prompts from {args.prompts_path}")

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
    p0 = next(model.parameters())
    vram_gb = torch.cuda.memory_allocated() / 1e9 if device.type == "cuda" else 0.0
    print(
        f"Model ready: cuda={torch.cuda.is_available()} device={p0.device} "
        f"dtype={p0.dtype} vram_gb={vram_gb:.2f}",
        flush=True,
    )
    if device.type == "cuda" and p0.device.type != "cuda":
        raise RuntimeError(f"Expected CUDA placement, got {p0.device}")

    args.out_jsonl.parent.mkdir(parents=True, exist_ok=True)
    t0 = time.perf_counter()
    total_parsed = 0
    done_since_push = 0

    with args.out_jsonl.open(open_mode, encoding="utf-8") as fh:
        for s in range(0, len(prompts), args.batch_size):
            batch = prompts[s : s + args.batch_size]
            texts = [
                tok.apply_chat_template(
                    [{"role": "user", "content": _format_user_prompt(r)}],
                    tokenize=False,
                    add_generation_prompt=True,
                )
                for r in batch
            ]
            enc = tok(texts, return_tensors="pt", padding=True, truncation=True, max_length=512).to(
                model.device
            )
            prompt_len = int(enc["input_ids"].shape[1])

            cands_per_row: list[list[str]] = [[] for _ in batch]
            with torch.no_grad():
                # Sample 0: greedy
                out_g = model.generate(
                    **enc,
                    max_new_tokens=args.max_new_tokens,
                    do_sample=False,
                    pad_token_id=tok.pad_token_id,
                )
                for bi in range(len(batch)):
                    txt = tok.decode(out_g[bi, prompt_len:], skip_special_tokens=True)
                    fn_src = _extract_rust_fn_block(txt)
                    if fn_src:
                        cands_per_row[bi].append(fn_src)

                # Remaining samples: diverse nucleus sampling
                n_rand = max(0, args.num_samples - 1)
                if n_rand > 0:
                    out_s = model.generate(
                        **enc,
                        max_new_tokens=args.max_new_tokens,
                        do_sample=True,
                        temperature=0.7,
                        top_p=0.95,
                        num_return_sequences=n_rand,
                        pad_token_id=tok.pad_token_id,
                    )
                    for bi in range(len(batch)):
                        for ri in range(n_rand):
                            txt = tok.decode(
                                out_s[bi * n_rand + ri, prompt_len:], skip_special_tokens=True
                            )
                            fn_src = _extract_rust_fn_block(txt)
                            if fn_src and fn_src not in cands_per_row[bi]:
                                cands_per_row[bi].append(fn_src)

            for r, cands in zip(batch, cands_per_row, strict=True):
                total_parsed += len(cands)
                out_rec = {
                    "id": r.get("id"),
                    "family": r.get("family"),
                    "prompt": r["prompt"],
                    "param_types": r.get("param_types", []),
                    "result_type": r.get("result_type", "i32"),
                    "has_memory": bool(r.get("has_memory", False)),
                    "rust_candidates": cands,
                }
                fh.write(json.dumps(out_rec, separators=(",", ":")) + "\n")
            fh.flush()

            done = s + len(batch)
            done_since_push += len(batch)
            el = time.perf_counter() - t0
            eta = (el / done) * (len(prompts) - done)
            print(
                f"  [distill-32b] {done:04d}/{len(prompts)} parsed_fns={total_parsed} "
                f"({el:.1f}s, eta={eta:.0f}s)",
                flush=True,
            )
            if done_since_push >= args.push_every:
                _maybe_push_hf(args.out_jsonl, args.hf_push_repo, args.hf_push_path)
                done_since_push = 0

    _maybe_push_hf(args.out_jsonl, args.hf_push_repo, args.hf_push_path)
    print(
        f"Done: {len(prompts)} prompts -> {total_parsed} parsed Rust candidates "
        f"in {time.perf_counter() - t0:.1f}s -> {args.out_jsonl}"
    )


if __name__ == "__main__":
    main()
