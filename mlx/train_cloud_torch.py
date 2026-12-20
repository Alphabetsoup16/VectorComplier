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
"""Portable PyTorch/CUDA trainer for Hugging Face Jobs & cloud GPUs (RTX PRO 6000 / A100 / H200).

Supports `Qwen2.5-Coder`, `Llama-3`, and `Gemma-3` backbones via HuggingFace `transformers`,
using `bf16` mixed precision, one-pass frozen `H_{layer_split}` caching in CPU RAM (releasing
lower layers from VRAM), length-bucketed batching, all-7-projection upper-layer LoRA
(`q/k/v/o/gate/up/down`), and incremental HF Hub checkpoint upload.

Exports `.safetensors` checkpoints compatible with VectorCompiler's Python MLX runtime
(`qwen25_native_wasm_head_v1`).

Usage (Hugging Face Jobs via `uv`):
  HF_TOKEN=$(hf auth token) hf jobs uv run \\
    --name vc-v13-train \\
    --flavor rtx-pro-6000 \\
    --timeout 22m \\
    --secrets HF_TOKEN \\
    -v hf://datasets/swolf616/vectorcompiler-data-v13:/data:ro \\
    mlx/train_cloud_torch.py \\
    --backbone Qwen/Qwen2.5-Coder-7B-Instruct \\
    --dataset /data/v13_full_train.jsonl \\
    --val-dataset /data/v13_val.jsonl \\
    --epochs 10 \\
    --batch-size 32 \\
    --lora-rank 32 \\
    --lora-alpha 64 \\
    --lora-targets all \\
    --hf-push-repo swolf616/vectorcompiler-v13 \\
    --hf-push-path qwen25_7b_native_wasm_head_v2.safetensors
"""

from __future__ import annotations

import argparse
import inspect
import json
import math
import os
import random
import time
from pathlib import Path
from typing import Any

TYPED_VOCAB_SIZE = 120
TYPED_BOS_ID = 1
MAX_SIGS = 8
ATTN_TARGETS = ("q_proj", "k_proj", "v_proj", "o_proj")
MLP_TARGETS = ("gate_proj", "up_proj", "down_proj")
ALL_TARGETS = ATTN_TARGETS + MLP_TARGETS


def _detect_backbone_family(model_name_or_cfg: str) -> str:
    low = model_name_or_cfg.lower()
    if "gemma4" in low or "gemma-4" in low:
        return "gemma4"
    if "llama" in low:
        return "llama"
    if "gemma" in low:
        return "gemma"
    if "qwen3" in low:
        return "qwen3"
    return "qwen2"


def _format_sig_header_v1(
    prompt: str,
    *,
    param_types: list[str],
    result_type: str,
    locs: list[str] | None = None,
    has_memory: bool = False,
    helpers: list[dict[str, Any]] | None = None,
    imports: list[dict[str, Any]] | None = None,
) -> str:
    ptypes = [str(p) for p in param_types]
    parts = [f"fn({','.join(ptypes)})->{result_type}"]
    eff_locs = [str(x) for x in (locs or [])]
    if eff_locs:
        start = len(ptypes)
        end = start + len(eff_locs) - 1
        parts.append(f"loc[{start}..{end}]:{','.join(eff_locs)}")
    if has_memory:
        parts.append("mem")
    if helpers:
        h_parts: list[str] = []
        for idx, h in enumerate(helpers):
            sig = h["sig"] if isinstance(h.get("sig"), dict) else h
            hp = ",".join(str(x) for x in (sig.get("params") or []))
            res_list = sig.get("results") or ["i32"]
            hr = str(res_list[0]) if res_list else "i32"
            h_parts.append(f"h{idx}({hp})->{hr}")
        parts.append("help:" + ";".join(h_parts))
    if imports:
        i_parts: list[str] = []
        for idx, imp in enumerate(imports):
            sig = imp.get("sig")
            if isinstance(sig, dict):
                ip = ",".join(str(x) for x in (sig.get("params") or []))
                res_list = sig.get("results") or ["i32"]
                ir = str(res_list[0]) if res_list else "i32"
            else:
                ip = ",".join(["i32"] * int(imp.get("params", 1)))
                ir = str(imp.get("result", "i32"))
            iname = str(imp.get("name") or f"i{idx}")
            i_parts.append(f"i{idx}:{iname}({ip})->{ir}")
        parts.append("imp:" + ";".join(i_parts))
    return f"[{' '.join(parts)}] {str(prompt).strip()}"


def _format_row_prompt(row: dict[str, Any], mode: str) -> str:
    raw_prompt = str(row["prompt"]).strip()
    if mode == "none":
        return raw_prompt
    if mode != "sig_header_v1":
        raise ValueError(f"Unsupported prompt_conditioning={mode!r}")
    has_mem = bool(row.get("has_memory")) or (row.get("memory_pages") is not None)
    return _format_sig_header_v1(
        raw_prompt,
        param_types=list(row.get("param_types") or ["i32"]),
        result_type=str(row.get("result_type") or "i32"),
        locs=list(row.get("locals") or []),
        has_memory=has_mem,
        helpers=list(row.get("helpers") or []) or None,
        imports=list(row.get("imports") or []) or None,
    )


def _resolve_target_names(lora_targets: str) -> tuple[str, ...]:
    if lora_targets == "attn":
        return ATTN_TARGETS
    if lora_targets == "all":
        return ALL_TARGETS
    parts = tuple(p.strip() for p in lora_targets.split(",") if p.strip())
    if not parts:
        raise ValueError(f"Empty --lora-targets value: {lora_targets!r}")
    for p in parts:
        if p not in ALL_TARGETS:
            raise ValueError(f"Unsupported LoRA target {p!r}; expected subset of {ALL_TARGETS}")
    return parts


def _load_jsonl_dataset(path: Path, max_seq_len: int) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    with path.open("r", encoding="utf-8") as fh:
        for line in fh:
            if not line.strip():
                continue
            r = json.loads(line)
            ids = r.get("ids")
            if isinstance(ids, list) and 1 <= len(ids) <= max_seq_len and r.get("prompt"):
                rows.append(r)
    return rows


def _bucket_up(val: int, buckets: tuple[int, ...]) -> int:
    for b in buckets:
        if val <= b:
            return b
    return buckets[-1]


def _maybe_upload_hf(local_path: Path, repo_id: str | None, repo_path: str | None) -> None:
    if not repo_id or not repo_path or not local_path.is_file():
        return
    token = os.environ.get("HF_TOKEN") or None
    from huggingface_hub import HfApi

    api = HfApi(token=token)
    api.upload_file(
        path_or_fileobj=str(local_path),
        path_in_repo=repo_path,
        repo_id=repo_id,
        repo_type="model",
    )
    print(f"  [hf-upload] {local_path.name} -> {repo_id}/{repo_path}", flush=True)


def _run_dry_run_schema_check(args: argparse.Namespace) -> None:
    """Validate CLI configuration and export schema without requiring CUDA/PyTorch."""
    source_model_label = args.source_model_name or str(args.backbone)
    fam = _detect_backbone_family(source_model_label)
    targets = _resolve_target_names(args.lora_targets)
    schema = {
        "mode": args.mode,
        "backbone": source_model_label,
        "backbone_family": fam,
        "layer_split": args.layer_split,
        "vocab_size": TYPED_VOCAB_SIZE,
        "max_sigs": MAX_SIGS,
        "lora_rank": args.lora_rank,
        "lora_alpha": args.lora_alpha,
        "lora_targets": list(targets),
        "dtype": args.dtype,
        "torch_compile": args.compile,
        "batch_size": args.batch_size,
        "extract_batch_size": args.extract_batch_size,
        "epochs": args.epochs,
        "prompt_conditioning": args.prompt_conditioning,
        "max_prompt_len": args.max_prompt_len,
        "num_think_tokens": args.num_think_tokens,
        "hf_push_repo": args.hf_push_repo,
        "hf_push_path": args.hf_push_path,
        "metadata_arch": (
            "qwen25_native_wasm_head_v1"
            if args.mode == "native_wasm_head"
            else "direct_latent_decoder_v1"
        ),
    }
    print(json.dumps({"dry_run": True, "schema": schema}, indent=2))


def _call_decoder_layer(
    layer: Any,
    x: Any,
    *,
    attention_mask: Any,
    position_ids: Any,
    position_embeddings: Any,
    layer_accepts_pos_emb: bool,
    shared_kv_states: dict[str, Any] | None = None,
    layer_accepts_shared_kv: bool = False,
) -> Any:
    """Call a HuggingFace decoder layer across `transformers` 4.48–5.x API variants."""
    kwargs: dict[str, Any] = {
        "attention_mask": attention_mask,
        "position_ids": position_ids,
    }
    if layer_accepts_pos_emb and position_embeddings is not None:
        kwargs["position_embeddings"] = position_embeddings
    if layer_accepts_shared_kv and shared_kv_states is not None:
        kwargs["shared_kv_states"] = shared_kv_states
    out = layer(x, **kwargs)
    return out[0] if isinstance(out, tuple) else out


def _compute_rotary_embeddings(
    model_inner: Any, x: Any, pos_ids: Any, layer_types: list[str] | None = None
) -> Any:
    rotary = getattr(model_inner, "rotary_emb", None)
    if rotary is None:
        return None
    if layer_types:
        uniq = sorted(set(layer_types))
        by_type: dict[str, Any] = {}
        try:
            for lt in uniq:
                by_type[lt] = rotary(x, pos_ids, layer_type=lt)
            return by_type
        except TypeError:
            pass
    try:
        return rotary(x, pos_ids)
    except TypeError:
        return None


def _select_pos_emb(pos_emb: Any, layer_types: list[str] | None, li: int) -> Any:
    if isinstance(pos_emb, dict) and layer_types and li < len(layer_types):
        return pos_emb.get(layer_types[li])
    return pos_emb


def _build_left_pad_causal_mask(valid_k: Any, dtype: Any, torch_mod: Any) -> Any:
    """Build explicit `(B, 1, T, T)` additive causal mask with diagonal self-attn on pad rows."""
    bsz, t_tot = valid_k.shape
    device = valid_k.device
    ar = torch_mod.arange(t_tot, device=device)
    causal = ar.unsqueeze(0) <= ar.unsqueeze(1)  # (T, T): q >= k
    allow = causal.unsqueeze(0) & valid_k.unsqueeze(1)  # (B, T, T)
    diag = torch_mod.eye(t_tot, dtype=torch_mod.bool, device=device).unsqueeze(0)
    allow = allow | diag
    neg_inf = -60000.0
    mask = torch_mod.where(
        allow.unsqueeze(1),
        torch_mod.zeros(1, dtype=dtype, device=device),
        torch_mod.full((1,), neg_inf, dtype=dtype, device=device),
    )
    return mask.expand(bsz, 1, t_tot, t_tot)


def _load_pretrained_compat(model_cls: Any, model_name: str, *, dtype: Any, device: Any) -> Any:
    """Load HF CausalLM directly onto CUDA in `bf16` with SDPA (works across transformers 4.49–5.x)."""
    kwargs: dict[str, Any] = {"low_cpu_mem_usage": True, "dtype": dtype}
    if device.type == "cuda":
        kwargs["attn_implementation"] = "sdpa"
    try:
        model = model_cls.from_pretrained(model_name, **kwargs)
    except TypeError:
        kwargs.pop("dtype", None)
        kwargs["torch_dtype"] = dtype
        model = model_cls.from_pretrained(model_name, **kwargs)
    model = model.to(device)
    p0 = next(model.parameters())
    if device.type == "cuda" and p0.device.type != "cuda":
        raise RuntimeError(f"Expected CUDA placement, got {p0.device}")
    import torch

    vram_gb = torch.cuda.memory_allocated() / 1e9 if device.type == "cuda" else 0.0
    print(f"Model ready: device={p0.device} dtype={p0.dtype} vram_gb={vram_gb:.2f}", flush=True)
    return model


def _train_native_wasm_head_torch(args: argparse.Namespace) -> None:
    """Train upper-layer LoRA + `wasm_emb(120)` + `sig_emb(8)` + `wasm_head(120)`."""
    import torch
    import torch.nn as nn
    import torch.nn.functional as F
    from safetensors.torch import save_file

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    source_model_label = args.source_model_name or str(args.backbone)
    if args.self_test:
        device = torch.device("cpu")
        dtype = torch.float32
        if args.self_test_family == "llama":
            from transformers import LlamaConfig, LlamaForCausalLM

            print(
                "Running --self-test with tiny synthetic 4-layer LlamaConfig on CPU...", flush=True
            )
            cfg_synth = LlamaConfig(
                vocab_size=256,
                hidden_size=128,
                intermediate_size=256,
                num_hidden_layers=4,
                num_attention_heads=4,
                num_key_value_heads=2,
                max_position_embeddings=256,
            )
            base = LlamaForCausalLM(cfg_synth).to(device)
            source_model_label = args.source_model_name or "synthetic/llama-self-test"
        else:
            from transformers import Qwen2Config, Qwen2ForCausalLM

            print(
                "Running --self-test with tiny synthetic 4-layer Qwen2Config on CPU...", flush=True
            )
            cfg_synth = Qwen2Config(
                vocab_size=256,
                hidden_size=128,
                intermediate_size=256,
                num_hidden_layers=4,
                num_attention_heads=4,
                num_key_value_heads=2,
                max_position_embeddings=256,
            )
            base = Qwen2ForCausalLM(cfg_synth).to(device)
        tok = None
        args.layer_split = 2
        args.epochs = 2
        args.batch_size = 4
        args.extract_batch_size = 4
        args.max_prompt_len = 32
        args.max_seq_len = 16
        args.lora_rank = 8
        args.lora_alpha = 16.0
        args.lora_targets = "all"
        args.h_noise_std = 0.0
    else:
        from transformers import AutoModelForCausalLM, AutoTokenizer

        dtype = torch.bfloat16 if args.dtype == "bf16" and device.type == "cuda" else torch.float16
        print(
            f"Loading {args.backbone} ({source_model_label}) on {device} ({dtype})...",
            flush=True,
        )
        tok = AutoTokenizer.from_pretrained(args.backbone, trust_remote_code=False)
        if tok.pad_token_id is None:
            eos_fb = tok.eos_token_id[0] if isinstance(tok.eos_token_id, list) else tok.eos_token_id
            tok.pad_token_id = int(eos_fb)
        try:
            base = _load_pretrained_compat(
                AutoModelForCausalLM, args.backbone, dtype=dtype, device=device
            )
        except Exception as exc:
            print(
                f"AutoModelForCausalLM failed ({exc}); retrying with AutoModelForImageTextToText...",
                flush=True,
            )
            from transformers import AutoModelForImageTextToText

            base = _load_pretrained_compat(
                AutoModelForImageTextToText, args.backbone, dtype=dtype, device=device
            )

    base.eval()
    for p in base.parameters():
        p.requires_grad_(False)

    cfg = getattr(base.config, "text_config", base.config)
    d_model = int(cfg.hidden_size)
    n_layers = int(cfg.num_hidden_layers)
    raw_split = args.layer_split if args.layer_split > 0 else max(1, n_layers - 8)
    layer_split = min(max(1, raw_split), n_layers - 1)
    model_inner = getattr(base.model, "language_model", base.model)
    layers = model_inner.layers
    final_norm = model_inner.norm
    layer_types: list[str] | None = list(getattr(cfg, "layer_types", None) or []) or None
    target_names = _resolve_target_names(args.lora_targets)
    fam = _detect_backbone_family(
        f"{source_model_label}:{args.backbone}:{getattr(cfg, 'model_type', '')}"
    )
    layer_sig = inspect.signature(layers[layer_split].forward)
    layer_accepts_pos_emb = "position_embeddings" in layer_sig.parameters
    layer_accepts_shared_kv = "shared_kv_states" in layer_sig.parameters

    # 1. Build dataset (or synthetic self-test rows)
    rng = random.Random(args.seed)
    if args.self_test:
        synth_rows: list[dict[str, Any]] = []
        for i in range(16):
            plen = 5 + (i % 9)
            wlen = 3 + (i % 6)
            synth_rows.append(
                {
                    "prompt": f"synth_{i}_{'a' * plen}",
                    "param_types": ["i32", "i32"] if i % 2 == 0 else ["i32"],
                    "result_type": "i32",
                    "locals": ["i32"] if i % 3 == 0 else [],
                    "has_memory": i % 4 == 0,
                    "sig_id": i % MAX_SIGS,
                    "ids": [((i + j) % (TYPED_VOCAB_SIZE - 3)) + 3 for j in range(wlen - 1)] + [2],
                }
            )
        train_rows = synth_rows[:12]
        val_rows = synth_rows[12:]
    else:
        all_rows = _load_jsonl_dataset(args.dataset, args.max_seq_len)
        if not all_rows:
            raise RuntimeError(f"No valid Macro-IR rows loaded from {args.dataset}")
        if args.val_dataset is not None and args.val_dataset.is_file():
            train_rows = all_rows
            val_rows = _load_jsonl_dataset(args.val_dataset, args.max_seq_len)
        else:
            shuffled = list(all_rows)
            rng.shuffle(shuffled)
            n_val = max(32, min(800, int(len(shuffled) * 0.03)))
            val_rows = shuffled[:n_val]
            train_rows = shuffled[n_val:]
        if getattr(args, "max_train_rows", 0) > 0:
            train_rows = train_rows[: int(args.max_train_rows)]
            val_rows = val_rows[: max(16, min(len(val_rows), 64))]

    # 2. One-pass frozen H_{layer_split} extraction into CPU RAM (`float16`/`bf16`)
    cond_mode = str(args.prompt_conditioning)
    for r in train_rows:
        r["_cond_prompt"] = _format_row_prompt(r, cond_mode)
    for r in val_rows:
        r["_cond_prompt"] = _format_row_prompt(r, cond_mode)

    all_prompts = sorted(
        {str(r["_cond_prompt"]) for r in train_rows} | {str(r["_cond_prompt"]) for r in val_rows}
    )
    print(
        f"Extracting frozen H_{layer_split} for {len(all_prompts)} unique prompts "
        f"(train={len(train_rows)}, val={len(val_rows)}, cond={cond_mode}, max_p={args.max_prompt_len})...",
        flush=True,
    )
    t_ext = time.perf_counter()
    h_map: dict[str, torch.Tensor] = {}
    pad_id = 0 if tok is None else int(tok.pad_token_id)
    use_special_tokens = fam in ("llama", "gemma4")

    def _encode_prompt(p: str) -> list[int]:
        if tok is None:
            raw = [((ord(ch) + idx) % 250) + 1 for idx, ch in enumerate(p)]
        else:
            raw = tok.encode(p, add_special_tokens=use_special_tokens)
        ids = raw[: args.max_prompt_len] if cond_mode != "none" else raw[-args.max_prompt_len :]
        return ids or [pad_id]

    enc_all = [_encode_prompt(p) for p in all_prompts]
    order_idx = sorted(range(len(all_prompts)), key=lambda i: len(enc_all[i]))
    ebsz = max(1, args.extract_batch_size)
    with torch.no_grad():
        for s in range(0, len(order_idx), ebsz):
            chunk = order_idx[s : s + ebsz]
            max_p = max(len(enc_all[i]) for i in chunk)
            p_arr = torch.full((len(chunk), max_p), pad_id, dtype=torch.long, device=device)
            valid_k = torch.zeros((len(chunk), max_p), dtype=torch.bool, device=device)
            for bi, idx in enumerate(chunk):
                ids = enc_all[idx]
                ln = len(ids)
                p_arr[bi, :ln] = torch.tensor(ids, dtype=torch.long, device=device)
                valid_k[bi, :ln] = True
            h = model_inner.embed_tokens(p_arr)
            pos_p = torch.arange(max_p, device=device).unsqueeze(0).expand(len(chunk), -1)
            pos_emb = _compute_rotary_embeddings(model_inner, h, pos_p, layer_types)
            mask_4d = _build_left_pad_causal_mask(valid_k, h.dtype, torch)
            shared_kv: dict[str, Any] = {}
            for li in range(layer_split):
                h = _call_decoder_layer(
                    layers[li],
                    h,
                    attention_mask=mask_4d,
                    position_ids=pos_p,
                    position_embeddings=_select_pos_emb(pos_emb, layer_types, li),
                    layer_accepts_pos_emb=layer_accepts_pos_emb,
                    shared_kv_states=shared_kv,
                    layer_accepts_shared_kv=layer_accepts_shared_kv,
                )
            h_cpu = h.detach().to(dtype).cpu()
            for bi, idx in enumerate(chunk):
                ln = len(enc_all[idx])
                h_map[all_prompts[idx]] = h_cpu[bi, :ln].contiguous()
            if (s // ebsz) % 50 == 0 and s > 0:
                print(
                    f"  [extract H_{layer_split}] {s}/{len(order_idx)} "
                    f"({time.perf_counter() - t_ext:.1f}s)",
                    flush=True,
                )

    sample_prompts = all_prompts[: min(128, len(all_prompts))]
    sample_rms = float(
        sum(float(h_map[p].float().pow(2).mean().sqrt().item()) for p in sample_prompts)
        / max(len(sample_prompts), 1)
    )
    emb_scale_init = max(0.5, sample_rms)
    print(
        f"Cached H_{layer_split} in {time.perf_counter() - t_ext:.1f}s | "
        f"measured RMS = {sample_rms:.3f} (emb_scale_init={emb_scale_init:.3f})",
        flush=True,
    )

    # 3. Release lower frozen layers & embed_tokens from GPU VRAM
    model_inner.embed_tokens = nn.Identity()
    for li in range(layer_split):
        layers[li] = nn.Identity()
    if device.type == "cuda":
        torch.cuda.empty_cache()

    # 4. Attach LoRA (`all` = attn + MLP or `attn`) to upper layers `layer_split..n_layers-1`
    class _LoraProj(nn.Module):
        def __init__(self, base_linear: nn.Linear, rank: int, alpha: float) -> None:
            super().__init__()
            self.base = base_linear
            self.scale = alpha / float(rank)
            self.a = nn.Parameter(
                torch.randn(rank, base_linear.in_features, device=device, dtype=torch.float32)
                * (1.0 / math.sqrt(base_linear.in_features))
            )
            self.b = nn.Parameter(
                torch.zeros(base_linear.out_features, rank, device=device, dtype=torch.float32)
            )

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            y = self.base(x)
            # Keep fp32 master weights in AdamW while running LoRA matmuls natively on Tensor Cores.
            dx = F.linear(F.linear(x, self.a.to(x.dtype)), self.b.to(x.dtype)) * self.scale
            return y + dx.to(y.dtype)

    lora_modules: dict[str, _LoraProj] = {}
    for li in range(layer_split, n_layers):
        attn = layers[li].self_attn
        for pname in ATTN_TARGETS:
            proj = getattr(attn, pname, None)
            if pname in target_names and isinstance(proj, nn.Linear):
                wrapped = _LoraProj(proj, args.lora_rank, args.lora_alpha)
                setattr(attn, pname, wrapped)
                lora_modules[f"layers.{li}.self_attn.{pname}"] = wrapped
        mlp = getattr(layers[li], "mlp", None)
        if mlp is not None:
            for pname in MLP_TARGETS:
                proj = getattr(mlp, pname, None)
                if pname in target_names and isinstance(proj, nn.Linear):
                    wrapped = _LoraProj(proj, args.lora_rank, args.lora_alpha)
                    setattr(mlp, pname, wrapped)
                    lora_modules[f"layers.{li}.mlp.{pname}"] = wrapped

    head_mod = nn.ModuleDict(
        {
            "wasm_emb": nn.Embedding(TYPED_VOCAB_SIZE, d_model, device=device, dtype=torch.float32),
            "sig_emb": nn.Embedding(MAX_SIGS, d_model, device=device, dtype=torch.float32),
            "wasm_head": nn.Linear(d_model, TYPED_VOCAB_SIZE, device=device, dtype=torch.float32),
        }
    )
    nn.init.normal_(head_mod["wasm_emb"].weight, std=0.02)
    nn.init.normal_(head_mod["sig_emb"].weight, std=0.02)
    nn.init.normal_(head_mod["wasm_head"].weight, std=0.02)
    nn.init.zeros_(head_mod["wasm_head"].bias)
    n_think = max(0, int(args.num_think_tokens))
    think_emb: nn.Parameter | None = (
        nn.Parameter(torch.randn(n_think, d_model, device=device, dtype=torch.float32) * 0.02)
        if n_think > 0
        else None
    )
    emb_scale = nn.Parameter(torch.tensor(emb_scale_init, device=device, dtype=torch.float32))

    if args.init_ckpt is not None:
        from safetensors import safe_open

        print(f"Warm-starting weights from {args.init_ckpt}...", flush=True)
        with safe_open(str(args.init_ckpt), framework="pt", device="cpu") as sf:
            init_t = {k: sf.get_tensor(k) for k in sf.keys()}  # noqa: SIM118
        head_mod["wasm_emb"].weight.data.copy_(init_t["wasm_emb.weight"].float().to(device))
        head_mod["sig_emb"].weight.data.copy_(init_t["sig_emb.weight"].float().to(device))
        head_mod["wasm_head"].weight.data.copy_(init_t["wasm_head.weight"].float().to(device))
        head_mod["wasm_head"].bias.data.copy_(init_t["wasm_head.bias"].float().to(device))
        emb_scale.data.copy_(init_t["emb_scale"].float().reshape(()).to(device))
        if think_emb is not None and "think_emb.weight" in init_t:
            think_emb.data.copy_(init_t["think_emb.weight"].float().to(device))
        loaded_lora = 0
        for name, lm in lora_modules.items():
            ka = f"{name}.lora_a"
            kb = f"{name}.lora_b"
            if ka in init_t and kb in init_t:
                lm.a.data.copy_(init_t[ka].float().to(device))
                lm.b.data.copy_(init_t[kb].float().to(device))
                loaded_lora += 1
        print(
            f"  [warm-start] loaded head + think({think_emb is not None and 'think_emb.weight' in init_t}) "
            f"+ {loaded_lora}/{len(lora_modules)} LoRA modules (emb_scale={float(emb_scale.item()):.3f})",
            flush=True,
        )

    train_params = [*list(head_mod.parameters()), emb_scale]
    if think_emb is not None:
        train_params.append(think_emb)
    for lm in lora_modules.values():
        train_params.extend([lm.a, lm.b])

    n_trainable = sum(p.numel() for p in train_params)
    print(
        f"Training {fam} native_wasm_head (d={d_model}, split={layer_split}/{n_layers}, "
        f"lora_targets={list(target_names)}, rank={args.lora_rank}, "
        f"think={n_think}, cond={cond_mode}, trainable={n_trainable:,} params)",
        flush=True,
    )

    p_buckets = (
        (24, 48, args.max_prompt_len) if args.max_prompt_len > 64 else (24, 40, args.max_prompt_len)
    )

    def _pack_batch(batch: list[dict[str, Any]]) -> tuple[Any, Any, Any, Any, Any, Any, Any]:
        bsz = len(batch)
        seqs = [h_map[str(r["_cond_prompt"])] for r in batch]
        raw_p = max(int(s.shape[0]) for s in seqs)
        p_len = _bucket_up(raw_p, p_buckets)
        raw_w = max(min(len(r["ids"]), args.max_seq_len) for r in batch)
        w_len = _bucket_up(raw_w, (24, 48, 80, args.max_seq_len))

        h_p = torch.zeros((bsz, p_len, d_model), dtype=dtype)
        valid_p = torch.zeros((bsz, p_len), dtype=torch.bool)
        sig_arr = torch.zeros((bsz,), dtype=torch.long)
        w_inp = torch.full((bsz, w_len), TYPED_BOS_ID, dtype=torch.long)
        w_tgt = torch.zeros((bsz, w_len), dtype=torch.long)
        w_mask = torch.zeros((bsz, w_len), dtype=torch.float32)

        for i, (r, s) in enumerate(zip(batch, seqs, strict=True)):
            pl = int(s.shape[0])
            h_p[i, p_len - pl :, :] = s.to(dtype)
            valid_p[i, p_len - pl :] = True
            sig_arr[i] = int(r["sig_id"])
            ids = [int(x) for x in r["ids"][:w_len]]
            ln = len(ids)
            w_tgt[i, :ln] = torch.tensor(ids, dtype=torch.long)
            w_mask[i, :ln] = 1.0
            if ln > 1:
                w_inp[i, 1:ln] = torch.tensor(ids[:-1], dtype=torch.long)

        t_tot = p_len + 1 + n_think + w_len
        valid_k = torch.ones((bsz, t_tot), dtype=torch.bool, device=device)
        valid_k[:, :p_len] = valid_p.to(device, non_blocking=True)
        mask_4d = _build_left_pad_causal_mask(valid_k, dtype, torch)
        return (
            h_p.to(device, non_blocking=True),
            valid_p.to(device, non_blocking=True),
            mask_4d,
            sig_arr.to(device, non_blocking=True),
            w_inp.to(device, non_blocking=True),
            w_tgt.to(device, non_blocking=True),
            w_mask.to(device, non_blocking=True),
        )

    def _apply_head_norm(x_slice: Any) -> Any:
        if args.use_unit_norm:
            h = x_slice.float()
            return h * torch.rsqrt(h.pow(2).mean(dim=-1, keepdim=True) + 1e-6)
        return final_norm(x_slice).float()

    def _forward_upper(h_p: Any, mask_4d: Any, sig_arr: Any, w_inp: Any) -> Any:
        bsz, p_len, _ = h_p.shape
        s_e = (head_mod["sig_emb"](sig_arr).unsqueeze(1) * emb_scale).to(dtype)
        w_e = (head_mod["wasm_emb"](w_inp) * emb_scale).to(dtype)
        if think_emb is not None:
            t_e = (think_emb.unsqueeze(0).expand(bsz, -1, -1) * emb_scale).to(dtype)
            x = torch.cat([h_p, s_e, t_e, w_e], dim=1)
        else:
            x = torch.cat([h_p, s_e, w_e], dim=1)
        t_tot = int(x.shape[1])
        pos_all = torch.arange(t_tot, device=device).unsqueeze(0).expand(bsz, -1)
        pos_emb = _compute_rotary_embeddings(model_inner, x, pos_all, layer_types)
        shared_kv: dict[str, Any] = {}
        for li in range(layer_split, n_layers):
            x = _call_decoder_layer(
                layers[li],
                x,
                attention_mask=mask_4d,
                position_ids=pos_all,
                position_embeddings=_select_pos_emb(pos_emb, layer_types, li),
                layer_accepts_pos_emb=layer_accepts_pos_emb,
                shared_kv_states=shared_kv,
                layer_accepts_shared_kv=layer_accepts_shared_kv,
            )
        h_out = _apply_head_norm(x[:, p_len + 1 + n_think :, :])
        return head_mod["wasm_head"](h_out)

    def _eval_val() -> tuple[float, float]:
        hits = 0
        tot = 0
        nll_sum = 0.0
        with torch.no_grad():
            eval_bsz = max(1, min(args.batch_size, len(val_rows)))
            ordered_v = sorted(
                val_rows, key=lambda r: (len(r["ids"]), int(h_map[str(r["_cond_prompt"])].shape[0]))
            )
            for s in range(0, len(ordered_v), eval_bsz):
                h_p, _vp, m4, sigs, wi, wt, wm = _pack_batch(ordered_v[s : s + eval_bsz])
                logits = _forward_upper(h_p, m4, sigs, wi)
                ce = F.cross_entropy(
                    logits.reshape(-1, TYPED_VOCAB_SIZE),
                    wt.reshape(-1),
                    reduction="none",
                ).reshape(wt.shape)
                nll_sum += float((ce * wm).sum().item())
                preds = logits.argmax(dim=-1)
                mask_b = wm > 0.5
                hits += int(((preds == wt) & mask_b).sum().item())
                tot += int(mask_b.sum().item())
        return round(hits / max(tot, 1), 4), round(nll_sum / max(tot, 1), 4)

    def _save_ckpt(path: Path) -> None:
        tensors: dict[str, torch.Tensor] = {
            "wasm_emb.weight": head_mod["wasm_emb"].weight.detach().to(torch.float16).cpu(),
            "sig_emb.weight": head_mod["sig_emb"].weight.detach().to(torch.float16).cpu(),
            "wasm_head.weight": head_mod["wasm_head"].weight.detach().to(torch.float16).cpu(),
            "wasm_head.bias": head_mod["wasm_head"].bias.detach().to(torch.float16).cpu(),
            "emb_scale": emb_scale.detach().to(torch.float32).cpu().reshape(1),
        }
        if think_emb is not None:
            tensors["think_emb.weight"] = think_emb.detach().to(torch.float16).cpu()
        for name, lm in lora_modules.items():
            tensors[f"{name}.lora_a"] = lm.a.detach().to(torch.float16).cpu()
            tensors[f"{name}.lora_b"] = lm.b.detach().to(torch.float16).cpu()

        metadata = {
            "arch": "qwen25_native_wasm_head_v1",
            "backbone_family": fam,
            "source_model": source_model_label,
            "d_model": str(d_model),
            "layer_split": str(layer_split),
            "n_layers": str(n_layers),
            "vocab_size": str(TYPED_VOCAB_SIZE),
            "max_sigs": str(MAX_SIGS),
            "lora_rank": str(args.lora_rank),
            "lora_alpha": str(args.lora_alpha),
            "lora_targets": ",".join(target_names),
            "num_think_tokens": str(n_think),
            "prompt_conditioning": cond_mode,
            "max_prompt_len": str(args.max_prompt_len),
            "add_special_tokens": "true" if use_special_tokens else "false",
            "use_unit_norm": "true" if args.use_unit_norm else "false",
        }
        path.parent.mkdir(parents=True, exist_ok=True)
        save_file(tensors, str(path), metadata=metadata)

    opt = torch.optim.AdamW(train_params, lr=args.lr, weight_decay=0.01)
    bsz = max(1, min(args.batch_size, len(train_rows)))
    steps_per_ep = max(1, len(train_rows) // bsz)
    total_steps = steps_per_ep * args.epochs
    warmup_steps = max(1, int(total_steps * 0.1))

    def _lr_mult(step: int) -> float:
        if step < warmup_steps:
            return 0.1 + 0.9 * (step / warmup_steps)
        prog = (step - warmup_steps) / max(1, total_steps - warmup_steps)
        return 0.05 + 0.95 * 0.5 * (1.0 + math.cos(math.pi * min(1.0, prog)))

    sched = torch.optim.lr_scheduler.LambdaLR(opt, _lr_mult)

    t0 = time.perf_counter()
    best_val_tok = -1.0
    best_epoch = 0
    last_push_ep = -999
    history: list[dict[str, Any]] = []

    for ep in range(1, args.epochs + 1):
        ordered = sorted(
            train_rows,
            key=lambda r: (
                len(r["ids"]) + rng.randint(0, 6),
                int(h_map[str(r["_cond_prompt"])].shape[0]),
            ),
        )
        batches = [ordered[s : s + bsz] for s in range(0, len(ordered) - bsz + 1, bsz)]
        rng.shuffle(batches)
        losses: list[float] = []
        ep_t0 = time.perf_counter()
        for bi, batch in enumerate(batches, 1):
            h_p, valid_p, m4, sigs, wi, wt, wm = _pack_batch(batch)
            if args.h_noise_std > 0.0:
                noise = torch.randn_like(h_p) * (args.h_noise_std * sample_rms)
                h_p = h_p + noise * valid_p.unsqueeze(-1).to(h_p.dtype)
            logits = _forward_upper(h_p, m4, sigs, wi)
            ce = F.cross_entropy(
                logits.reshape(-1, TYPED_VOCAB_SIZE),
                wt.reshape(-1),
                reduction="none",
                label_smoothing=0.02,
            ).reshape(wt.shape)
            loss = (ce * wm).sum() / wm.sum().clamp_min(1.0)
            lv = float(loss.detach().cpu().item())
            if not math.isfinite(lv):
                raise RuntimeError(
                    f"Non-finite loss ({lv}) at epoch {ep}/{args.epochs} step {bi}/{len(batches)}"
                )
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(train_params, 1.0)
            opt.step()
            sched.step()
            losses.append(lv)
            if bi == 1 or bi % 100 == 0 or bi == len(batches):
                el = time.perf_counter() - ep_t0
                eta = (el / bi) * (len(batches) - bi)
                print(
                    f"    [ep {ep:02d}/{args.epochs}] step={bi:04d}/{len(batches)} "
                    f"loss={sum(losses[-50:]) / max(len(losses[-50:]), 1):.4f} "
                    f"lr={sched.get_last_lr()[0]:.2e} ({el:.1f}s, eta={eta:.0f}s)",
                    flush=True,
                )

        val_tok, val_nll = _eval_val()
        ep_loss = sum(losses) / max(len(losses), 1)
        is_best = val_tok > best_val_tok
        if is_best:
            best_val_tok = val_tok
            best_epoch = ep
            _save_ckpt(args.out_ckpt)
            if ep - last_push_ep >= args.push_every_epochs or ep == args.epochs:
                _maybe_upload_hf(args.out_ckpt, args.hf_push_repo, args.hf_push_path)
                last_push_ep = ep
        history.append(
            {
                "epoch": ep,
                "train_loss": round(ep_loss, 4),
                "val_token_acc": val_tok,
                "val_nll": val_nll,
                "is_best": is_best,
                "elapsed_s": round(time.perf_counter() - t0, 1),
            }
        )
        print(
            f"  [ep {ep:02d}/{args.epochs}] loss={ep_loss:.4f} val_tok={val_tok:.4f} "
            f"val_nll={val_nll:.4f}{' *BEST*' if is_best else ''} "
            f"({time.perf_counter() - t0:.1f}s)",
            flush=True,
        )

    if not args.out_ckpt.is_file():
        _save_ckpt(args.out_ckpt)
    if best_epoch > last_push_ep or args.self_test:
        _maybe_upload_hf(args.out_ckpt, args.hf_push_repo, args.hf_push_path)

    metrics = {
        "schema_version": 1,
        "arch": "qwen25_native_wasm_head_v1",
        "backbone": source_model_label,
        "backbone_family": fam,
        "layer_split": layer_split,
        "n_layers": n_layers,
        "d_model": d_model,
        "lora_rank": args.lora_rank,
        "lora_alpha": args.lora_alpha,
        "lora_targets": list(target_names),
        "num_think_tokens": n_think,
        "prompt_conditioning": cond_mode,
        "max_prompt_len": args.max_prompt_len,
        "add_special_tokens": use_special_tokens,
        "train_rows": len(train_rows),
        "val_rows": len(val_rows),
        "epochs": args.epochs,
        "batch_size": bsz,
        "emb_scale_init": round(emb_scale_init, 4),
        "best_epoch": best_epoch,
        "best_val_token_acc": best_val_tok,
        "ckpt_bytes": args.out_ckpt.stat().st_size,
        "total_seconds": round(time.perf_counter() - t0, 2),
        "history": history,
    }
    if args.out_metrics is not None:
        args.out_metrics.parent.mkdir(parents=True, exist_ok=True)
        args.out_metrics.write_text(json.dumps(metrics, indent=2), encoding="utf-8")
        print(f"Saved metrics -> {args.out_metrics}", flush=True)
        if args.hf_push_repo and args.hf_push_path:
            _maybe_upload_hf(
                args.out_metrics, args.hf_push_repo, f"{args.hf_push_path}.metrics.json"
            )
    print(
        f"Saved best checkpoint (ep={best_epoch}, val_tok={best_val_tok:.4f}) -> "
        f"{args.out_ckpt} ({args.out_ckpt.stat().st_size:,} B)",
        flush=True,
    )


def _train_direct_decoder_torch(args: argparse.Namespace) -> None:
    """Train companion `direct_latent_decoder_v1` Rust speculative drafter on frozen H_{layer_split}."""
    import torch
    import torch.nn as nn
    import torch.nn.functional as F
    from safetensors.torch import save_file

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    source_model_label = args.source_model_name or str(args.backbone)
    dtype = (
        torch.bfloat16
        if (device.type == "cuda" and args.dtype == "bf16")
        else (torch.float16 if device.type == "cuda" else torch.float32)
    )
    if args.self_test:
        device = torch.device("cpu")
        dtype = torch.float32

    train_rows = _load_jsonl_dataset(args.dataset, args.max_seq_len)
    val_rows = (
        _load_jsonl_dataset(args.val_dataset, args.max_seq_len)
        if (args.val_dataset is not None and args.val_dataset.is_file())
        else train_rows[: min(400, len(train_rows))]
    )
    cond_mode = args.prompt_conditioning
    for r in train_rows:
        r["_cond_prompt"] = _format_row_prompt(r, cond_mode)
    for r in val_rows:
        r["_cond_prompt"] = _format_row_prompt(r, cond_mode)

    from transformers import AutoModelForCausalLM, AutoTokenizer

    print(
        f"[direct_decoder] Loading {args.backbone} ({source_model_label}) on {device} ({dtype})...",
        flush=True,
    )
    tok = AutoTokenizer.from_pretrained(args.backbone, trust_remote_code=False)
    if tok.pad_token_id is None:
        tok.pad_token_id = tok.eos_token_id
    base = _load_pretrained_compat(AutoModelForCausalLM, args.backbone, dtype=dtype, device=device)
    base.eval()
    for p in base.parameters():
        p.requires_grad_(False)

    cfg = base.config
    d_in = int(cfg.hidden_size)
    n_layers = int(cfg.num_hidden_layers)
    layer_split = args.layer_split if args.layer_split > 0 else max(1, n_layers - 8)
    model_inner = base.model
    layers = model_inner.layers
    layer_accepts_pos_emb = "position_embeddings" in inspect.signature(layers[0].forward).parameters

    all_prompts = sorted(
        {str(r["_cond_prompt"]) for r in train_rows} | {str(r["_cond_prompt"]) for r in val_rows}
    )
    print(
        f"[direct_decoder] Extracting frozen H_{layer_split} for {len(all_prompts)} unique prompts "
        f"(max_enc={args.max_prompt_len})...",
        flush=True,
    )
    t_ext = time.perf_counter()
    pad_id = int(tok.pad_token_id)

    def _enc_p(p: str) -> list[int]:
        raw = tok.encode(p, add_special_tokens=False)
        ids = raw[: args.max_prompt_len] if cond_mode != "none" else raw[-args.max_prompt_len :]
        return ids or [pad_id]

    enc_all = [_enc_p(p) for p in all_prompts]
    order_idx = sorted(range(len(all_prompts)), key=lambda i: len(enc_all[i]))
    h_map: dict[str, torch.Tensor] = {}
    ebsz = max(1, args.extract_batch_size)
    with torch.no_grad():
        for s in range(0, len(order_idx), ebsz):
            chunk = order_idx[s : s + ebsz]
            max_p = max(len(enc_all[i]) for i in chunk)
            p_arr = torch.full((len(chunk), max_p), pad_id, dtype=torch.long, device=device)
            valid_k = torch.zeros((len(chunk), max_p), dtype=torch.bool, device=device)
            for bi, idx in enumerate(chunk):
                ids = enc_all[idx]
                p_arr[bi, : len(ids)] = torch.tensor(ids, dtype=torch.long, device=device)
                valid_k[bi, : len(ids)] = True
            h = model_inner.embed_tokens(p_arr)
            pos_p = torch.arange(max_p, device=device).unsqueeze(0).expand(len(chunk), -1)
            pos_emb = _compute_rotary_embeddings(model_inner, h, pos_p)
            m4 = _build_left_pad_causal_mask(valid_k, h.dtype, torch)
            for li in range(layer_split):
                h = _call_decoder_layer(
                    layers[li],
                    h,
                    attention_mask=m4,
                    position_ids=pos_p,
                    position_embeddings=pos_emb,
                    layer_accepts_pos_emb=layer_accepts_pos_emb,
                )
            h_cpu = h.detach().to(torch.float16).cpu()
            for bi, idx in enumerate(chunk):
                h_map[all_prompts[idx]] = h_cpu[bi, : len(enc_all[idx])].contiguous()

    print(
        f"[direct_decoder] Cached H_{layer_split} in {time.perf_counter() - t_ext:.1f}s", flush=True
    )
    # Free entire backbone from VRAM — drafter trains standalone!
    del base, model_inner, layers
    if device.type == "cuda":
        torch.cuda.empty_cache()

    class _DirectBlock(nn.Module):
        def __init__(self, dm: int, nh: int, dff: int, drop: float = 0.05) -> None:
            super().__init__()
            self.nh = nh
            self.hd = dm // nh
            self.ln1 = nn.LayerNorm(dm, eps=1e-5)
            self.self_qkv = nn.Linear(dm, 3 * dm)
            self.self_out = nn.Linear(dm, dm)
            self.ln_cross = nn.LayerNorm(dm, eps=1e-5)
            self.cross_q = nn.Linear(dm, dm)
            self.cross_kv = nn.Linear(dm, 2 * dm)
            self.cross_out = nn.Linear(dm, dm)
            self.ln2 = nn.LayerNorm(dm, eps=1e-5)
            self.fc1 = nn.Linear(dm, dff)
            self.fc2 = nn.Linear(dff, dm)
            self.drop = nn.Dropout(drop)

        def forward(
            self,
            x: torch.Tensor,
            kv_mem: torch.Tensor,
            cross_mask: torch.Tensor | None,
        ) -> torch.Tensor:
            bsz_b, l_q, dm = x.shape
            t_k = kv_mem.shape[1]
            qkv = self.self_qkv(self.ln1(x))
            q, k, v = qkv.chunk(3, dim=-1)
            q = q.view(bsz_b, l_q, self.nh, self.hd).transpose(1, 2)
            k = k.view(bsz_b, l_q, self.nh, self.hd).transpose(1, 2)
            v = v.view(bsz_b, l_q, self.nh, self.hd).transpose(1, 2)
            sa = F.scaled_dot_product_attention(q, k, v, is_causal=True)
            x = x + self.self_out(sa.transpose(1, 2).contiguous().view(bsz_b, l_q, dm))

            cq = self.cross_q(self.ln_cross(x)).view(bsz_b, l_q, self.nh, self.hd).transpose(1, 2)
            ck, cv = self.cross_kv(kv_mem).chunk(2, dim=-1)
            ck = ck.view(bsz_b, t_k, self.nh, self.hd).transpose(1, 2)
            cv = cv.view(bsz_b, t_k, self.nh, self.hd).transpose(1, 2)
            ca = F.scaled_dot_product_attention(cq, ck, cv, attn_mask=cross_mask)
            x = x + self.cross_out(ca.transpose(1, 2).contiguous().view(bsz_b, l_q, dm))

            ff = self.fc2(F.gelu(self.fc1(self.ln2(x)), approximate="tanh"))
            return x + self.drop(ff)

    class _DirectDecoder(nn.Module):
        def __init__(
            self,
            *,
            d_in_dim: int,
            d_model_dim: int = 384,
            n_lay: int = 8,
            n_hd: int = 6,
            d_ff_dim: int = 1280,
            max_enc: int = 96,
            max_seq: int = 128,
        ) -> None:
            super().__init__()
            self.ln_in = nn.LayerNorm(d_in_dim, eps=1e-5)
            self.in_proj = nn.Linear(d_in_dim, d_model_dim)
            self.enc_pos_emb = nn.Parameter(torch.randn(max_enc, d_model_dim) * 0.02)
            self.kv_ln = nn.LayerNorm(d_model_dim, eps=1e-5)
            self.sig_head = nn.Linear(d_model_dim, MAX_SIGS)
            self.tok_emb = nn.Embedding(TYPED_VOCAB_SIZE, d_model_dim)
            self.dec_pos_emb = nn.Embedding(max_seq + 1, d_model_dim)
            self.sig_emb = nn.Embedding(MAX_SIGS, d_model_dim)
            self.blocks = nn.ModuleList(
                [_DirectBlock(d_model_dim, n_hd, d_ff_dim) for _ in range(n_lay)]
            )
            self.ln_f = nn.LayerNorm(d_model_dim, eps=1e-5)
            self.lm_head = nn.Linear(d_model_dim, TYPED_VOCAB_SIZE)

        def forward(
            self,
            h_seq: torch.Tensor,
            kv_mask: torch.Tensor,
            sig_ids: torch.Tensor,
            w_inp: torch.Tensor,
        ) -> tuple[torch.Tensor, torch.Tensor]:
            t_enc = h_seq.shape[1]
            enc_h = self.kv_ln(
                self.in_proj(self.ln_in(h_seq)) + self.enc_pos_emb[:t_enc].unsqueeze(0)
            )
            m = kv_mask.unsqueeze(-1)
            mean_kv = (enc_h * m).sum(dim=1) / m.sum(dim=1).clamp_min(1.0)
            sig_logits = self.sig_head(mean_kv)
            cross_mask = (1.0 - kv_mask)[:, None, None, :] * -1e9

            l_seq = w_inp.shape[1]
            pos_ids = torch.arange(1 + l_seq, device=w_inp.device)
            x = torch.cat(
                [self.sig_emb(sig_ids).unsqueeze(1), self.tok_emb(w_inp)], dim=1
            ) + self.dec_pos_emb(pos_ids).unsqueeze(0)
            for blk in self.blocks:
                x = blk(x, enc_h, cross_mask)
            logits = self.lm_head(self.ln_f(x[:, 1:, :]))
            return logits, sig_logits

    torch.manual_seed(args.seed)
    dec = _DirectDecoder(
        d_in_dim=d_in,
        d_model_dim=384,
        n_lay=8,
        n_hd=6,
        d_ff_dim=1280,
        max_enc=args.max_prompt_len,
        max_seq=args.max_seq_len,
    ).to(device)
    n_params = sum(p.numel() for p in dec.parameters())
    print(
        f"[direct_decoder] Training 8L d=384 Macro-IR Rust Drafter (d_in={d_in}, "
        f"max_enc={args.max_prompt_len}, params={n_params:,})",
        flush=True,
    )

    def _pack_direct(batch: list[dict[str, Any]]) -> tuple[Any, ...]:
        bsz_b = len(batch)
        p_len = max(int(h_map[str(r["_cond_prompt"])].shape[0]) for r in batch)
        w_len = max(len(r["ids"]) for r in batch)
        h_arr = torch.zeros((bsz_b, p_len, d_in), dtype=torch.float32)
        kv_m = torch.zeros((bsz_b, p_len), dtype=torch.float32)
        sigs = torch.zeros((bsz_b,), dtype=torch.long)
        w_inp = torch.full((bsz_b, w_len), TYPED_BOS_ID, dtype=torch.long)
        w_tgt = torch.zeros((bsz_b, w_len), dtype=torch.long)
        w_mask = torch.zeros((bsz_b, w_len), dtype=torch.float32)
        for i, r in enumerate(batch):
            hc = h_map[str(r["_cond_prompt"])].float()
            pl = int(hc.shape[0])
            h_arr[i, :pl] = hc
            kv_m[i, :pl] = 1.0
            sigs[i] = int(r.get("sig_id", 0))
            ids = [int(x) for x in r["ids"][:w_len]]
            ln = len(ids)
            w_tgt[i, :ln] = torch.tensor(ids, dtype=torch.long)
            w_mask[i, :ln] = 1.0
            if ln > 1:
                w_inp[i, 1:ln] = torch.tensor(ids[:-1], dtype=torch.long)
        return (
            h_arr.to(device),
            kv_m.to(device),
            sigs.to(device),
            w_inp.to(device),
            w_tgt.to(device),
            w_mask.to(device),
        )

    def _save_direct(path: Path) -> None:
        tensors: dict[str, torch.Tensor] = {}
        for k, v in dec.state_dict().items():
            t_cpu = v.detach().cpu()
            # Hybrid f16: 2D matrices >= 1024 elems -> f16; 1D norms/biases -> f32
            if t_cpu.ndim >= 2 and t_cpu.numel() >= 1024 and k != "enc_pos_emb":
                tensors[k] = t_cpu.to(torch.float16)
            else:
                tensors[k] = t_cpu.to(torch.float32)
        meta = {
            "arch": "direct_latent_decoder_v1",
            "d_in": str(d_in),
            "d_model": "384",
            "n_layers": "8",
            "n_heads": "6",
            "d_ff": "1280",
            "vocab_size": str(TYPED_VOCAB_SIZE),
            "max_seq_len": str(args.max_seq_len),
            "max_enc_len": str(args.max_prompt_len),
            "max_sigs": str(MAX_SIGS),
            "source_model": source_model_label,
            "source_layer": f"layer_{layer_split}_macro120_{cond_mode}",
        }
        path.parent.mkdir(parents=True, exist_ok=True)
        save_file(tensors, str(path), metadata=meta)

    bsz = max(1, args.batch_size)
    steps_per_ep = max(1, (len(train_rows) + bsz - 1) // bsz)
    total_steps = max(1, args.epochs * steps_per_ep)
    warmup = max(20, int(total_steps * 0.05))
    opt = torch.optim.AdamW(dec.parameters(), lr=args.lr, weight_decay=0.01)

    def _lr_mult(step: int) -> float:
        if step < warmup:
            return 0.1 + 0.9 * (step / warmup)
        prog = (step - warmup) / max(1, total_steps - warmup)
        return 0.05 + 0.95 * 0.5 * (1.0 + math.cos(math.pi * min(1.0, prog)))

    sched = torch.optim.lr_scheduler.LambdaLR(opt, _lr_mult)
    rng = random.Random(args.seed)
    best_val_tok = -1.0
    t0 = time.perf_counter()

    for ep in range(1, args.epochs + 1):
        dec.train()
        order = list(range(len(train_rows)))
        rng.shuffle(order)
        losses: list[float] = []
        for s in range(0, len(order), bsz):
            batch = [train_rows[i] for i in order[s : s + bsz]]
            h_a, km, sigs, wi, wt, wm = _pack_direct(batch)
            opt.zero_grad(set_to_none=True)
            with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=(device.type == "cuda")):
                logits, sig_l = dec(h_a, km, sigs, wi)
                ce = F.cross_entropy(
                    logits.float().reshape(-1, TYPED_VOCAB_SIZE),
                    wt.reshape(-1),
                    reduction="none",
                    label_smoothing=0.02,
                ).reshape(wt.shape)
                tok_loss = (ce * wm).sum() / wm.sum().clamp_min(1.0)
                sig_loss = F.cross_entropy(sig_l.float(), sigs)
                loss = tok_loss + 0.15 * sig_loss
            loss.backward()
            torch.nn.utils.clip_grad_norm_(dec.parameters(), 1.0)
            opt.step()
            sched.step()
            losses.append(float(loss.detach().item()))

        dec.eval()
        hits = 0
        tot = 0
        sig_hits = 0
        with torch.no_grad():
            for s in range(0, len(val_rows), 64):
                batch = val_rows[s : s + 64]
                h_a, km, sigs, wi, wt, wm = _pack_direct(batch)
                with torch.amp.autocast(
                    "cuda", dtype=torch.bfloat16, enabled=(device.type == "cuda")
                ):
                    logits, sig_l = dec(h_a, km, sigs, wi)
                mb = wm > 0.5
                hits += int(((logits.argmax(dim=-1) == wt) & mb).sum().item())
                tot += int(mb.sum().item())
                sig_hits += int((sig_l.argmax(dim=-1) == sigs).sum().item())
        vt = round(hits / max(tot, 1), 4)
        vs = round(sig_hits / max(len(val_rows), 1), 4)
        is_best = vt > best_val_tok
        if is_best:
            best_val_tok = vt
            _save_direct(args.out_ckpt)
        print(
            f"  [drafter ep {ep:02d}/{args.epochs}] loss={sum(losses) / max(len(losses), 1):.4f} "
            f"val_tok={vt:.4f} val_sig={vs:.4f}{' *BEST*' if is_best else ''} "
            f"({time.perf_counter() - t0:.1f}s)",
            flush=True,
        )

    _maybe_upload_hf(args.out_ckpt, args.hf_push_repo, args.hf_push_path)
    print(
        f"Saved best Rust drafter (val_tok={best_val_tok:.4f}) -> {args.out_ckpt} "
        f"({args.out_ckpt.stat().st_size:,} B)",
        flush=True,
    )


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Portable PyTorch/CUDA trainer (Qwen2.5-Coder / Llama-3 / Gemma-3)"
    )
    parser.add_argument("--backbone", type=str, default="Qwen/Qwen2.5-Coder-7B-Instruct")
    parser.add_argument(
        "--source-model-name",
        type=str,
        default=None,
        help="Logical HF model ID recorded in checkpoint metadata and metrics (defaults to --backbone).",
    )
    parser.add_argument(
        "--dataset", type=Path, default=Path("/tmp/vc-cache/v13/v13_full_train.jsonl")
    )
    parser.add_argument("--val-dataset", type=Path, default=None)
    parser.add_argument(
        "--mode",
        type=str,
        choices=("native_wasm_head", "direct_decoder"),
        default="native_wasm_head",
    )
    parser.add_argument("--layer-split", type=int, default=0)
    parser.add_argument("--lora-rank", type=int, default=32)
    parser.add_argument("--lora-alpha", type=float, default=64.0)
    parser.add_argument("--lora-targets", type=str, default="all")
    parser.add_argument("--epochs", type=int, default=10)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--extract-batch-size", type=int, default=64)
    parser.add_argument("--lr", type=float, default=2.5e-4)
    parser.add_argument("--max-prompt-len", type=int, default=64)
    parser.add_argument("--max-seq-len", type=int, default=128)
    parser.add_argument(
        "--prompt-conditioning",
        type=str,
        choices=("none", "sig_header_v1"),
        default="none",
        help="Deterministic signature/local/memory/helper/import prefix prepended before extraction.",
    )
    parser.add_argument(
        "--num-think-tokens",
        type=int,
        default=0,
        help="Number of learnable silent latent <think> tokens inserted between sig_emb and BOS.",
    )
    parser.add_argument("--dtype", type=str, choices=("bf16", "fp16"), default="bf16")
    parser.add_argument("--h-noise-std", type=float, default=0.015)
    parser.add_argument("--compile", action="store_true")
    parser.add_argument("--seed", type=int, default=13042)
    parser.add_argument(
        "--init-ckpt",
        type=Path,
        default=None,
        help="Optional warm-start `qwen25_native_wasm_head_v1` safetensors checkpoint.",
    )
    parser.add_argument(
        "--out-ckpt",
        type=Path,
        default=Path("/tmp/vc-cache/qwen25_7b_native_wasm_head_v2.safetensors"),
    )
    parser.add_argument("--out-metrics", type=Path, default=None)
    parser.add_argument("--hf-push-repo", type=str, default=None)
    parser.add_argument("--hf-push-path", type=str, default=None)
    parser.add_argument("--push-every-epochs", type=int, default=2)
    parser.add_argument("--self-test", action="store_true")
    parser.add_argument(
        "--self-test-family",
        type=str,
        choices=("qwen2", "llama"),
        default="qwen2",
        help="Model family used for --self-test.",
    )
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument(
        "--use-unit-norm",
        action="store_true",
        help="Use unweighted unit RMSNorm before wasm_head instead of backbone final_norm (fixes Gemma 4 RMS=63.46 outlier scaling).",
    )
    parser.add_argument(
        "--max-train-rows",
        type=int,
        default=0,
        help="Optional cap on training rows (0 = use full dataset; useful for fast smoke tests).",
    )
    args = parser.parse_args()

    if args.dry_run:
        _run_dry_run_schema_check(args)
        return
    if args.mode == "native_wasm_head":
        _train_native_wasm_head_torch(args)
    else:
        _train_direct_decoder_torch(args)


if __name__ == "__main__":
    main()
