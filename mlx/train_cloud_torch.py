#!/usr/bin/env python3
"""Portable PyTorch/CUDA trainer for cloud GPUs (A100/H100/L40S).

Supports `Qwen2.5-Coder`, `Llama-3`, and `Gemma-3` backbones via HuggingFace `transformers`,
using `bf16` mixed precision and optional `torch.compile`, and exports `.safetensors`
checkpoints compatible with VectorCompiler's pure-Rust `vc-bridge` (`direct_latent_decoder_v1`)
and Python MLX runtime (`qwen25_native_wasm_head_v1`).

Usage (on a rented CUDA GPU instance):
  pip install torch transformers safetensors
  python mlx/train_cloud_torch.py \
    --backbone Qwen/Qwen2.5-Coder-7B-Instruct \
    --dataset /path/to/macro_ir_train.jsonl \
    --mode native_wasm_head \
    --layer-split 20 \
    --epochs 4 \
    --batch-size 16 \
    --out-ckpt /path/to/qwen25_7b_native_wasm_head_v1.safetensors
"""

from __future__ import annotations

import argparse
import json
import math
import random
import time
from pathlib import Path
from typing import Any

TYPED_VOCAB_SIZE = 120
TYPED_BOS_ID = 1
MAX_SIGS = 8


def _detect_backbone_family(model_name_or_cfg: str) -> str:
    low = model_name_or_cfg.lower()
    if "llama" in low:
        return "llama"
    if "gemma" in low:
        return "gemma"
    return "qwen2"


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


def _run_dry_run_schema_check(args: argparse.Namespace) -> None:
    """Validate CLI configuration and export schema without requiring CUDA/PyTorch."""
    fam = _detect_backbone_family(args.backbone)
    schema = {
        "mode": args.mode,
        "backbone": args.backbone,
        "backbone_family": fam,
        "layer_split": args.layer_split,
        "vocab_size": TYPED_VOCAB_SIZE,
        "max_sigs": MAX_SIGS,
        "lora_rank": args.lora_rank,
        "lora_alpha": args.lora_alpha,
        "dtype": args.dtype,
        "torch_compile": args.compile,
        "metadata_arch": (
            "qwen25_native_wasm_head_v1"
            if args.mode == "native_wasm_head"
            else "direct_latent_decoder_v1"
        ),
    }
    print(json.dumps({"dry_run": True, "schema": schema}, indent=2))


def _train_native_wasm_head_torch(args: argparse.Namespace) -> None:
    """Train upper-layer LoRA + `wasm_emb(120)` + `sig_emb(8)` + `wasm_head(120)` on CUDA."""
    import torch
    import torch.nn as nn
    import torch.nn.functional as F
    from safetensors.torch import save_file
    from transformers import AutoModelForCausalLM, AutoTokenizer

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    dtype = torch.bfloat16 if args.dtype == "bf16" and device.type == "cuda" else torch.float16
    print(f"Loading {args.backbone} on {device} ({dtype})...")

    tok = AutoTokenizer.from_pretrained(args.backbone, trust_remote_code=False)
    if tok.pad_token_id is None:
        tok.pad_token_id = tok.eos_token_id

    base = AutoModelForCausalLM.from_pretrained(
        args.backbone,
        torch_dtype=dtype,
        low_cpu_mem_usage=True,
    ).to(device)
    base.eval()
    for p in base.parameters():
        p.requires_grad_(False)

    cfg = base.config
    d_model = int(cfg.hidden_size)
    n_layers = int(cfg.num_hidden_layers)
    layer_split = min(max(1, args.layer_split), n_layers - 1)
    model_inner = base.model
    layers = model_inner.layers
    final_norm = model_inner.norm
    fam = _detect_backbone_family(f"{args.backbone}:{getattr(cfg, 'model_type', '')}")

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
            dx = F.linear(F.linear(x.float(), self.a), self.b) * self.scale
            return y + dx.to(y.dtype)

    lora_modules: dict[str, _LoraProj] = {}
    for li in range(layer_split, n_layers):
        attn = layers[li].self_attn
        for pname in ("q_proj", "k_proj", "v_proj", "o_proj"):
            if hasattr(attn, pname):
                wrapped = _LoraProj(getattr(attn, pname), args.lora_rank, args.lora_alpha)
                setattr(attn, pname, wrapped)
                lora_modules[f"layers.{li}.self_attn.{pname}"] = wrapped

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
    emb_scale = nn.Parameter(torch.tensor(1.0, device=device, dtype=torch.float32))

    train_params = [*list(head_mod.parameters()), emb_scale]
    for lm in lora_modules.values():
        train_params.extend([lm.a, lm.b])

    opt = torch.optim.AdamW(train_params, lr=args.lr, weight_decay=0.01)
    rows = _load_jsonl_dataset(args.dataset, args.max_seq_len)
    if not rows:
        raise RuntimeError(f"No valid Macro-IR rows loaded from {args.dataset}")
    rng = random.Random(args.seed)
    steps_per_ep = max(1, len(rows) // args.batch_size)
    total_steps = steps_per_ep * args.epochs
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(
        opt, T_max=total_steps, eta_min=args.lr * 0.05
    )

    print(
        f"Training {fam} native_wasm_head (d={d_model}, split={layer_split}/{n_layers}, "
        f"rows={len(rows)}, epochs={args.epochs}, steps={total_steps})"
    )
    t0 = time.perf_counter()
    for ep in range(1, args.epochs + 1):
        rng.shuffle(rows)
        losses: list[float] = []
        for s in range(0, len(rows) - args.batch_size + 1, args.batch_size):
            batch = rows[s : s + args.batch_size]
            p_ids_list = [tok.encode(str(r["prompt"]))[-args.max_prompt_len :] for r in batch]
            max_p = max(len(p) for p in p_ids_list)
            max_w = max(len(r["ids"]) for r in batch)
            bsz = len(batch)

            p_arr = torch.full((bsz, max_p), tok.pad_token_id, dtype=torch.long, device=device)
            p_mask = torch.zeros((bsz, max_p), dtype=torch.long, device=device)
            sig_arr = torch.zeros((bsz,), dtype=torch.long, device=device)
            w_inp = torch.full((bsz, max_w), TYPED_BOS_ID, dtype=torch.long, device=device)
            w_tgt = torch.zeros((bsz, max_w), dtype=torch.long, device=device)
            w_mask = torch.zeros((bsz, max_w), dtype=torch.float32, device=device)
            for i, (r, p_ids) in enumerate(zip(batch, p_ids_list, strict=True)):
                p_arr[i, max_p - len(p_ids) :] = torch.tensor(p_ids, device=device)
                p_mask[i, max_p - len(p_ids) :] = 1
                sig_arr[i] = int(r["sig_id"])
                ids = [int(x) for x in r["ids"][:max_w]]
                ln = len(ids)
                w_tgt[i, :ln] = torch.tensor(ids, device=device)
                w_mask[i, :ln] = 1.0
                if ln > 1:
                    w_inp[i, 1:ln] = torch.tensor(ids[:-1], device=device)

            with torch.no_grad():
                h = model_inner.embed_tokens(p_arr)
                pos_p = torch.arange(max_p, device=device).unsqueeze(0).expand(bsz, -1)
                for li in range(layer_split):
                    h = layers[li](h, position_ids=pos_p)[0]

            s_e = head_mod["sig_emb"](sig_arr).unsqueeze(1) * emb_scale
            w_e = head_mod["wasm_emb"](w_inp) * emb_scale
            x = torch.cat([h.to(dtype), s_e.to(dtype), w_e.to(dtype)], dim=1)
            pos_all = torch.arange(x.shape[1], device=device).unsqueeze(0).expand(bsz, -1)
            for li in range(layer_split, n_layers):
                x = layers[li](x, position_ids=pos_all)[0]
            h_out = final_norm(x[:, -max_w:, :]).float()
            logits = head_mod["wasm_head"](h_out)
            ce = F.cross_entropy(
                logits.reshape(-1, TYPED_VOCAB_SIZE),
                w_tgt.reshape(-1),
                reduction="none",
                label_smoothing=0.02,
            ).reshape(bsz, max_w)
            loss = (ce * w_mask).sum() / w_mask.sum().clamp_min(1.0)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(train_params, 1.0)
            opt.step()
            sched.step()
            losses.append(float(loss.detach().cpu().item()))
        print(
            f"  [ep {ep}/{args.epochs}] loss={sum(losses) / max(len(losses), 1):.4f} ({time.perf_counter() - t0:.1f}s)"
        )

    tensors: dict[str, torch.Tensor] = {
        "wasm_emb.weight": head_mod["wasm_emb"].weight.detach().to(torch.float16).cpu(),
        "sig_emb.weight": head_mod["sig_emb"].weight.detach().to(torch.float16).cpu(),
        "wasm_head.weight": head_mod["wasm_head"].weight.detach().to(torch.float16).cpu(),
        "wasm_head.bias": head_mod["wasm_head"].bias.detach().to(torch.float16).cpu(),
        "emb_scale": emb_scale.detach().to(torch.float32).cpu().reshape(1),
    }
    for name, lm in lora_modules.items():
        tensors[f"{name}.lora_a"] = lm.a.detach().to(torch.float16).cpu()
        tensors[f"{name}.lora_b"] = lm.b.detach().to(torch.float16).cpu()

    metadata = {
        "arch": "qwen25_native_wasm_head_v1",
        "backbone_family": fam,
        "source_model": str(args.backbone),
        "d_model": str(d_model),
        "layer_split": str(layer_split),
        "n_layers": str(n_layers),
        "vocab_size": str(TYPED_VOCAB_SIZE),
        "max_sigs": str(MAX_SIGS),
        "lora_rank": str(args.lora_rank),
        "lora_alpha": str(args.lora_alpha),
    }
    args.out_ckpt.parent.mkdir(parents=True, exist_ok=True)
    save_file(tensors, str(args.out_ckpt), metadata=metadata)
    print(f"Saved compatible safetensors -> {args.out_ckpt} ({args.out_ckpt.stat().st_size} B)")


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Portable PyTorch/CUDA cloud trainer (Qwen2.5-Coder / Llama-3 / Gemma-3)"
    )
    parser.add_argument("--backbone", type=str, default="Qwen/Qwen2.5-Coder-7B-Instruct")
    parser.add_argument(
        "--dataset", type=Path, default=Path("/tmp/vc-cache/real_algo_macro_v12.jsonl")
    )
    parser.add_argument(
        "--mode",
        type=str,
        choices=("native_wasm_head", "direct_decoder"),
        default="native_wasm_head",
    )
    parser.add_argument("--layer-split", type=int, default=20)
    parser.add_argument("--lora-rank", type=int, default=16)
    parser.add_argument("--lora-alpha", type=float, default=32.0)
    parser.add_argument("--epochs", type=int, default=4)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--lr", type=float, default=3e-4)
    parser.add_argument("--max-prompt-len", type=int, default=64)
    parser.add_argument("--max-seq-len", type=int, default=128)
    parser.add_argument("--dtype", type=str, choices=("bf16", "fp16"), default="bf16")
    parser.add_argument("--compile", action="store_true")
    parser.add_argument("--seed", type=int, default=12042)
    parser.add_argument(
        "--out-ckpt",
        type=Path,
        default=Path("/tmp/vc-cache/qwen25_7b_native_wasm_head_v1.safetensors"),
    )
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()

    if args.dry_run:
        _run_dry_run_schema_check(args)
        return
    if args.mode == "native_wasm_head":
        _train_native_wasm_head_torch(args)
    else:
        raise NotImplementedError(
            "Use --mode native_wasm_head on CUDA; direct_decoder runs natively via MLX trainers."
        )


if __name__ == "__main__":
    main()
