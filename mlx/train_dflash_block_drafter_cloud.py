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
"""HF Jobs PyTorch CUDA trainer for the DFlash-style 4-layer parallel block drafter (Pillar #1).

Trains a compact 4-layer ``d=384`` bidirectional block-masked cross-attention student
(``arch="dflash_block_drafter_v1"``) conditioned on frozen backbone hidden states
``H_{layer_split}`` (default ``layer_split=20``) and the committed Macro-IR prefix to
predict ``B`` future Macro-IR tokens in parallel (default ``B=8``, ``vocab_size=160``).

Distillation objective::

    loss = kl_weight * KL(p_teacher(T) || p_student(T)) * T^2
         + ce_weight * CE(y_gold, logits_student, label_smoothing=0.01)
         + sig_weight * CE(sig_id, sig_logits)

Run remotely on HF Jobs via ``uv run mlx/train_dflash_block_drafter_cloud.py ...``.
"""

from __future__ import annotations

import argparse
import json
import math
import os
import random
import time
from pathlib import Path
from typing import Any

DEFAULT_VOCAB_SIZE = 160
DEFAULT_LAYER_SPLIT = 20
DEFAULT_BLOCK_SIZE = 8
DEFAULT_D_MODEL = 384
DEFAULT_N_LAYERS = 4
DEFAULT_N_HEADS = 6
DEFAULT_MAX_SEQ_LEN = 160
DEFAULT_MAX_SIGS = 16
ARCH_NAME = "dflash_block_drafter_v1"


def _load_jsonl_rows(path: Path, max_seq_len: int) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    with path.open("r", encoding="utf-8") as fh:
        for line in fh:
            if not line.strip():
                continue
            item = json.loads(line)
            ids = item.get("ids")
            if isinstance(ids, list) and 2 <= len(ids) <= max_seq_len and item.get("prompt"):
                rows.append(item)
    return rows


def _build_dflash_block_attention_mask(
    prefix_len: int,
    block_size: int,
    device: Any,
    dtype: Any,
    torch_mod: Any,
) -> Any:
    """Build hybrid causal-prefix + bidirectional-block attention mask ``[L, L]``.

    - Committed prefix tokens ``[0, prefix_len)`` attend causally within the prefix.
    - Parallel block slots ``[prefix_len, prefix_len + block_size)`` attend to the
      entire committed prefix AND bidirectionally across all ``block_size`` draft slots.
    """
    total = prefix_len + block_size
    mask = torch_mod.full((total, total), float("-inf"), device=device, dtype=dtype)
    if prefix_len > 0:
        causal_prefix = torch_mod.triu(
            torch_mod.full((prefix_len, prefix_len), float("-inf"), device=device, dtype=dtype),
            diagonal=1,
        )
        mask[:prefix_len, :prefix_len] = causal_prefix
    if block_size > 0:
        mask[prefix_len:, : prefix_len + block_size] = 0.0
    return mask


def _build_student_module(
    torch_mod: Any,
    *,
    d_in: int,
    vocab_size: int,
    block_size: int,
    d_model: int,
    n_layers: int,
    n_heads: int,
    max_seq_len: int,
    max_sigs: int,
    dropout: float,
) -> Any:
    nn = torch_mod.nn

    class DFlashCrossAttnBlock(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.ln_self = nn.LayerNorm(d_model)
            self.self_attn = nn.MultiheadAttention(
                embed_dim=d_model,
                num_heads=n_heads,
                dropout=dropout,
                batch_first=True,
            )
            self.ln_cross = nn.LayerNorm(d_model)
            self.cross_attn = nn.MultiheadAttention(
                embed_dim=d_model,
                num_heads=n_heads,
                dropout=dropout,
                batch_first=True,
            )
            self.ln_mlp = nn.LayerNorm(d_model)
            self.mlp = nn.Sequential(
                nn.Linear(d_model, d_model * 4),
                nn.GELU(),
                nn.Dropout(dropout),
                nn.Linear(d_model * 4, d_model),
                nn.Dropout(dropout),
            )

        def forward(
            self,
            x: Any,
            mem: Any,
            *,
            attn_mask: Any,
            mem_key_padding_mask: Any | None = None,
        ) -> Any:
            h = self.ln_self(x)
            sa_out, _ = self.self_attn(h, h, h, attn_mask=attn_mask, need_weights=False)
            x = x + sa_out
            hc = self.ln_cross(x)
            ca_out, _ = self.cross_attn(
                hc,
                mem,
                mem,
                key_padding_mask=mem_key_padding_mask,
                need_weights=False,
            )
            x = x + ca_out
            return x + self.mlp(self.ln_mlp(x))

    class DFlashBlockDrafter(nn.Module):
        """4-layer ``d=384`` bidirectional block-masked cross-attention drafter."""

        def __init__(self) -> None:
            super().__init__()
            self.d_in = d_in
            self.vocab_size = vocab_size
            self.block_size = block_size
            self.d_model = d_model
            self.n_layers = n_layers
            self.n_heads = n_heads
            self.max_seq_len = max_seq_len
            self.max_sigs = max_sigs

            self.mem_proj = nn.Linear(d_in, d_model)
            self.mem_ln = nn.LayerNorm(d_model)
            self.tok_emb = nn.Embedding(vocab_size + 1, d_model)  # +1 for PAD/MASK sentinel
            self.pos_emb = nn.Embedding(max_seq_len + block_size + 2, d_model)
            self.block_slot_emb = nn.Parameter(
                torch_mod.randn(1, block_size, d_model) * (1.0 / math.sqrt(d_model))
            )
            self.blocks = nn.ModuleList([DFlashCrossAttnBlock() for _ in range(n_layers)])
            self.final_ln = nn.LayerNorm(d_model)
            self.lm_head = nn.Linear(d_model, vocab_size, bias=False)
            self.sig_head = nn.Linear(d_model, max_sigs)

        def forward(
            self,
            h_ctx: Any,
            prefix_ids: Any,
            *,
            mem_key_padding_mask: Any | None = None,
        ) -> tuple[Any, Any]:
            bsz, p_len = prefix_ids.shape
            device = prefix_ids.device
            mem = self.mem_ln(self.mem_proj(h_ctx))

            pos_prefix = torch_mod.arange(p_len, device=device).unsqueeze(0).expand(bsz, p_len)
            x_prefix = self.tok_emb(prefix_ids) + self.pos_emb(pos_prefix)

            pos_block = (
                torch_mod.arange(p_len, p_len + self.block_size, device=device)
                .unsqueeze(0)
                .expand(bsz, self.block_size)
            )
            mask_tok_id = torch_mod.full(
                (bsz, self.block_size), self.vocab_size, dtype=prefix_ids.dtype, device=device
            )
            x_block = (
                self.tok_emb(mask_tok_id)
                + self.pos_emb(pos_block)
                + self.block_slot_emb.expand(bsz, -1, -1)
            )

            x = torch_mod.cat([x_prefix, x_block], dim=1)
            attn_mask = _build_dflash_block_attention_mask(
                p_len, self.block_size, device, x.dtype, torch_mod
            )
            for blk in self.blocks:
                x = blk(
                    x,
                    mem,
                    attn_mask=attn_mask,
                    mem_key_padding_mask=mem_key_padding_mask,
                )
            x = self.final_ln(x)
            block_states = x[:, p_len:, :]
            logits = self.lm_head(block_states)
            sig_logits = self.sig_head(mem.mean(dim=1))
            return logits, sig_logits

    return DFlashBlockDrafter()


def _extract_frozen_hidden_states(
    rows: list[dict[str, Any]],
    *,
    backbone_model: str,
    layer_split: int,
    max_prompt_len: int,
    batch_size: int,
    device: Any,
    torch_mod: Any,
) -> tuple[list[Any], int]:
    """Extract frozen ``H_{layer_split}`` tensors from the backbone on GPU and offload to CPU."""
    from transformers import AutoModelForCausalLM, AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained(backbone_model, trust_remote_code=True)
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token_id = tokenizer.eos_token_id
    model = AutoModelForCausalLM.from_pretrained(
        backbone_model,
        torch_dtype=torch_mod.bfloat16,
        device_map="auto",
        trust_remote_code=True,
    )
    model.eval()
    d_in = int(model.config.hidden_size)
    cached_h: list[Any] = []

    with torch_mod.no_grad():
        for start in range(0, len(rows), batch_size):
            batch_prompts = [str(r["prompt"]) for r in rows[start : start + batch_size]]
            enc = tokenizer(
                batch_prompts,
                return_tensors="pt",
                padding=True,
                truncation=True,
                max_length=max_prompt_len,
            ).to(device)
            out = model(
                input_ids=enc["input_ids"],
                attention_mask=enc["attention_mask"],
                output_hidden_states=True,
                use_cache=False,
            )
            h_layer = out.hidden_states[layer_split]
            lengths = enc["attention_mask"].sum(dim=1).tolist()
            for bi, seq_len in enumerate(lengths):
                cached_h.append(h_layer[bi, : int(seq_len)].detach().to("cpu", torch_mod.float16))

    del model
    if torch_mod.cuda.is_available():
        torch_mod.cuda.empty_cache()
    return cached_h, d_in


def _sample_block_windows(
    rows: list[dict[str, Any]],
    hidden_list: list[Any],
    teacher_logits_list: list[Any] | None,
    *,
    block_size: int,
    bos_id: int,
    eos_id: int,
    vocab_size: int,
    rng: random.Random,
    batch_indices: list[int],
    device: Any,
    torch_mod: Any,
) -> dict[str, Any]:
    """Construct one padded mini-batch of ``(H_ctx, prefix_ids, target_block, mask, teacher_logits)``."""
    bsz = len(batch_indices)
    max_h = max(int(hidden_list[i].shape[0]) for i in batch_indices)
    d_in = int(hidden_list[batch_indices[0]].shape[1])

    prefixes: list[list[int]] = []
    targets: list[list[int]] = []
    target_masks: list[list[float]] = []
    sig_ids: list[int] = []
    t_logits_batch: list[Any] = []

    for idx in batch_indices:
        row = rows[idx]
        seq = [int(t) for t in row["ids"]]
        full_seq = [bos_id, *seq]
        # Uniform random split point across valid positions inside the Macro-IR program.
        split_pos = rng.randint(1, max(1, len(full_seq) - 1))
        pref = full_seq[:split_pos]
        fut = full_seq[split_pos : split_pos + block_size]
        valid_len = len(fut)
        padded_fut = fut + [eos_id] * (block_size - valid_len)
        mask_row = [1.0] * valid_len + [0.0] * (block_size - valid_len)

        prefixes.append(pref)
        targets.append(padded_fut)
        target_masks.append(mask_row)
        sig_ids.append(int(row.get("sig_id", 0)))

        if teacher_logits_list is not None and teacher_logits_list[idx] is not None:
            tl = teacher_logits_list[idx]
            sl = tl[split_pos - 1 : split_pos - 1 + block_size]
            if int(sl.shape[0]) < block_size:
                pad_rows = torch_mod.zeros(
                    (block_size - int(sl.shape[0]), vocab_size), dtype=sl.dtype
                )
                sl = torch_mod.cat([sl, pad_rows], dim=0)
            t_logits_batch.append(sl)

    max_p = max(len(p) for p in prefixes)
    h_tensor = torch_mod.zeros((bsz, max_h, d_in), dtype=torch_mod.float32)
    h_pad_mask = torch_mod.ones((bsz, max_h), dtype=torch_mod.bool)
    pref_tensor = torch_mod.full((bsz, max_p), vocab_size, dtype=torch_mod.long)

    for bi, idx in enumerate(batch_indices):
        h_i = hidden_list[idx].to(torch_mod.float32)
        h_len = int(h_i.shape[0])
        h_tensor[bi, :h_len] = h_i
        h_pad_mask[bi, :h_len] = False
        p_i = prefixes[bi]
        # Right-align prefix so the parallel block slots immediately follow the last committed token.
        pref_tensor[bi, max_p - len(p_i) :] = torch_mod.tensor(p_i, dtype=torch_mod.long)

    batch: dict[str, Any] = {
        "h_ctx": h_tensor.to(device),
        "mem_pad_mask": h_pad_mask.to(device),
        "prefix_ids": pref_tensor.to(device),
        "targets": torch_mod.tensor(targets, dtype=torch_mod.long, device=device),
        "target_mask": torch_mod.tensor(target_masks, dtype=torch_mod.float32, device=device),
        "sig_ids": torch_mod.tensor(sig_ids, dtype=torch_mod.long, device=device),
        "teacher_logits": (
            torch_mod.stack(t_logits_batch, dim=0).to(device=device, dtype=torch_mod.float32)
            if len(t_logits_batch) == bsz
            else None
        ),
    }
    return batch


def _compute_distillation_loss(
    logits: Any,
    sig_logits: Any,
    batch: dict[str, Any],
    *,
    kl_weight: float,
    ce_weight: float,
    sig_weight: float,
    temperature: float,
    label_smoothing: float,
    torch_mod: Any,
) -> tuple[Any, dict[str, float]]:
    f_mod = torch_mod.nn.functional
    targets = batch["targets"]
    t_mask = batch["target_mask"]
    denom = t_mask.sum().clamp_min(1.0)

    ce_per_pos = f_mod.cross_entropy(
        logits.reshape(-1, logits.shape[-1]),
        targets.reshape(-1),
        reduction="none",
        label_smoothing=label_smoothing,
    ).reshape_as(t_mask)
    ce_loss = (ce_per_pos * t_mask).sum() / denom

    kl_loss = torch_mod.zeros((), device=logits.device, dtype=logits.dtype)
    teacher_logits = batch.get("teacher_logits")
    if teacher_logits is not None and kl_weight > 0.0:
        log_p_s = f_mod.log_softmax(logits / temperature, dim=-1)
        p_t = f_mod.softmax(teacher_logits / temperature, dim=-1)
        kl_per_pos = f_mod.kl_div(log_p_s, p_t, reduction="none").sum(dim=-1) * (temperature**2)
        kl_loss = (kl_per_pos * t_mask).sum() / denom

    sig_targets = batch["sig_ids"].clamp(0, sig_logits.shape[-1] - 1)
    sig_loss = f_mod.cross_entropy(sig_logits, sig_targets)
    total = ce_weight * ce_loss + kl_weight * kl_loss + sig_weight * sig_loss

    preds = logits.argmax(dim=-1)
    exact_tok = ((preds == targets).to(t_mask.dtype) * t_mask).sum() / denom
    return total, {
        "loss": float(total.detach().item()),
        "ce_loss": float(ce_loss.detach().item()),
        "kl_loss": float(kl_loss.detach().item()),
        "sig_loss": float(sig_loss.detach().item()),
        "token_acc": float(exact_tok.detach().item()),
    }


def _save_checkpoint_and_metrics(
    student: Any,
    *,
    output_dir: Path,
    metadata: dict[str, str],
    metrics: dict[str, Any],
    hf_repo: str | None,
) -> tuple[Path, Path]:
    from safetensors.torch import save_file

    output_dir.mkdir(parents=True, exist_ok=True)
    ckpt_path = output_dir / "dflash_block_drafter_v1.safetensors"
    metrics_path = output_dir / "dflash_block_drafter_metrics.json"
    state = {k: v.detach().to("cpu").contiguous() for k, v in student.state_dict().items()}
    save_file(state, str(ckpt_path), metadata=metadata)
    metrics_path.write_text(json.dumps(metrics, indent=2, sort_keys=True) + "\n", encoding="utf-8")

    if hf_repo:
        from huggingface_hub import HfApi

        api = HfApi(token=os.environ.get("HF_TOKEN"))
        api.create_repo(repo_id=hf_repo, exist_ok=True, repo_type="model")
        api.upload_file(
            path_or_fileobj=str(ckpt_path),
            path_in_repo=ckpt_path.name,
            repo_id=hf_repo,
            repo_type="model",
        )
        api.upload_file(
            path_or_fileobj=str(metrics_path),
            path_in_repo=metrics_path.name,
            repo_id=hf_repo,
            repo_type="model",
        )
    return ckpt_path, metrics_path


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Train DFlash-style 4-layer parallel block drafter (arch=dflash_block_drafter_v1)"
    )
    parser.add_argument("--train-jsonl", required=True, help="Training Macro-IR JSONL corpus")
    parser.add_argument("--val-jsonl", default=None, help="Optional validation Macro-IR JSONL")
    parser.add_argument(
        "--backbone-model",
        default="Qwen/Qwen3-4B",
        help="HF backbone model ID for frozen H_{layer_split} extraction",
    )
    parser.add_argument(
        "--cached-h-pt",
        default=None,
        help="Optional pre-cached PyTorch file containing {'h_ctx': [...], 'teacher_logits': [...]}",
    )
    parser.add_argument("--layer-split", type=int, default=DEFAULT_LAYER_SPLIT)
    parser.add_argument("--block-size", type=int, default=DEFAULT_BLOCK_SIZE)
    parser.add_argument("--vocab-size", type=int, default=DEFAULT_VOCAB_SIZE)
    parser.add_argument("--d-model", type=int, default=DEFAULT_D_MODEL)
    parser.add_argument("--n-layers", type=int, default=DEFAULT_N_LAYERS)
    parser.add_argument("--n-heads", type=int, default=DEFAULT_N_HEADS)
    parser.add_argument("--max-seq-len", type=int, default=DEFAULT_MAX_SEQ_LEN)
    parser.add_argument("--max-prompt-len", type=int, default=128)
    parser.add_argument("--max-sigs", type=int, default=DEFAULT_MAX_SIGS)
    parser.add_argument("--bos-id", type=int, default=1)
    parser.add_argument("--eos-id", type=int, default=0)
    parser.add_argument("--epochs", type=int, default=12)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--lr", type=float, default=3e-4)
    parser.add_argument("--weight-decay", type=float, default=0.01)
    parser.add_argument("--dropout", type=float, default=0.05)
    parser.add_argument("--kl-weight", type=float, default=0.7)
    parser.add_argument("--ce-weight", type=float, default=0.3)
    parser.add_argument("--sig-weight", type=float, default=0.1)
    parser.add_argument("--temperature", type=float, default=1.5)
    parser.add_argument("--label-smoothing", type=float, default=0.01)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--output-dir", default="artifacts/dflash_block_drafter_v1")
    parser.add_argument("--hf-repo", default=None, help="Optional HF Hub repo ID for upload")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    import torch

    random.seed(args.seed)
    torch.manual_seed(args.seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    train_rows = _load_jsonl_rows(Path(args.train_jsonl), args.max_seq_len)
    if not train_rows:
        raise ValueError(f"No valid training rows found in {args.train_jsonl}")

    teacher_logits_list: list[Any] | None = None
    if args.cached_h_pt:
        cached_blob = torch.load(args.cached_h_pt, map_location="cpu", weights_only=False)
        hidden_list = list(cached_blob["h_ctx"])
        teacher_logits_list = cached_blob.get("teacher_logits")
        d_in = int(hidden_list[0].shape[-1])
    else:
        hidden_list, d_in = _extract_frozen_hidden_states(
            train_rows,
            backbone_model=args.backbone_model,
            layer_split=args.layer_split,
            max_prompt_len=args.max_prompt_len,
            batch_size=args.batch_size,
            device=device,
            torch_mod=torch,
        )

    student = _build_student_module(
        torch,
        d_in=d_in,
        vocab_size=args.vocab_size,
        block_size=args.block_size,
        d_model=args.d_model,
        n_layers=args.n_layers,
        n_heads=args.n_heads,
        max_seq_len=args.max_seq_len,
        max_sigs=args.max_sigs,
        dropout=args.dropout,
    ).to(device)
    param_count = sum(p.numel() for p in student.parameters())

    optimizer = torch.optim.AdamW(student.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    total_steps = max(1, args.epochs * math.ceil(len(train_rows) / args.batch_size))
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=total_steps)

    rng = random.Random(args.seed)
    history: list[dict[str, float]] = []
    t_start = time.perf_counter()

    for epoch in range(1, args.epochs + 1):
        student.train()
        order = list(range(len(train_rows)))
        rng.shuffle(order)
        ep_loss = 0.0
        ep_ce = 0.0
        ep_kl = 0.0
        ep_acc = 0.0
        n_batches = 0

        for start in range(0, len(order), args.batch_size):
            batch_idx = order[start : start + args.batch_size]
            batch = _sample_block_windows(
                train_rows,
                hidden_list,
                teacher_logits_list,
                block_size=args.block_size,
                bos_id=args.bos_id,
                eos_id=args.eos_id,
                vocab_size=args.vocab_size,
                rng=rng,
                batch_indices=batch_idx,
                device=device,
                torch_mod=torch,
            )
            optimizer.zero_grad(set_to_none=True)
            logits, sig_logits = student(
                batch["h_ctx"],
                batch["prefix_ids"],
                mem_key_padding_mask=batch["mem_pad_mask"],
            )
            loss, step_stats = _compute_distillation_loss(
                logits,
                sig_logits,
                batch,
                kl_weight=args.kl_weight,
                ce_weight=args.ce_weight,
                sig_weight=args.sig_weight,
                temperature=args.temperature,
                label_smoothing=args.label_smoothing,
                torch_mod=torch,
            )
            loss.backward()
            torch.nn.utils.clip_grad_norm_(student.parameters(), 1.0)
            optimizer.step()
            scheduler.step()

            ep_loss += step_stats["loss"]
            ep_ce += step_stats["ce_loss"]
            ep_kl += step_stats["kl_loss"]
            ep_acc += step_stats["token_acc"]
            n_batches += 1

        inv = 1.0 / max(1, n_batches)
        ep_record = {
            "epoch": float(epoch),
            "loss": round(ep_loss * inv, 6),
            "ce_loss": round(ep_ce * inv, 6),
            "kl_loss": round(ep_kl * inv, 6),
            "token_acc": round(ep_acc * inv, 6),
        }
        history.append(ep_record)
        print(
            f"[epoch {epoch}/{args.epochs}] loss={ep_record['loss']:.4f} "
            f"ce={ep_record['ce_loss']:.4f} kl={ep_record['kl_loss']:.4f} "
            f"tok_acc={ep_record['token_acc']:.4f}"
        )

    elapsed_s = round(time.perf_counter() - t_start, 2)
    metadata = {
        "arch": ARCH_NAME,
        "backbone_model": str(args.backbone_model),
        "layer_split": str(args.layer_split),
        "block_size": str(args.block_size),
        "vocab_size": str(args.vocab_size),
        "d_in": str(d_in),
        "d_model": str(args.d_model),
        "n_layers": str(args.n_layers),
        "n_heads": str(args.n_heads),
        "max_seq_len": str(args.max_seq_len),
        "max_sigs": str(args.max_sigs),
        "bos_id": str(args.bos_id),
        "eos_id": str(args.eos_id),
        "param_count": str(param_count),
    }
    metrics = {
        "arch": ARCH_NAME,
        "param_count": param_count,
        "train_rows": len(train_rows),
        "elapsed_s": elapsed_s,
        "config": metadata,
        "history": history,
    }
    ckpt_path, metrics_path = _save_checkpoint_and_metrics(
        student,
        output_dir=Path(args.output_dir),
        metadata=metadata,
        metrics=metrics,
        hf_repo=args.hf_repo,
    )
    print(
        f"Saved {ARCH_NAME} checkpoint -> {ckpt_path} ({param_count:,} params) and {metrics_path}"
    )


if __name__ == "__main__":
    main()
