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

Architecture (`arch="dflash_block_drafter_v2"` — aligned 1:1 with `distill_drafter_cloud_torch.py`):
- Context encoder: `ln_in -> in_proj + enc_pos_emb[:T_enc] -> kv_ln` (exact match to AR drafter)
- Sequence layout (LEFT-ALIGNED prefix, FIXED tail block slots):
    `[sig_emb(sig_id), tok_emb(p_0..p_{L-1}), pad..., block_slot_0..block_slot_{B-1}]`
  with exact TRUE per-sample positional embeddings:
    - `0` for `sig_emb`
    - `1..L` for valid prefix tokens
    - `L+1 .. L+B` for the `B` parallel draft slots
- Exact per-sample additive SDPA mask `[bsz, 1, S, S]`:
    - Prefix tokens attend causally ONLY to `[0..L]` (padding masked out)
    - Block slots attend to ALL valid prefix tokens `[0..L]` AND bidirectionally across ALL `B` block slots
- Explicit `self_qkv`/`self_out`/`cross_q`/`cross_kv`/`cross_out`/`fc1`/`fc2` projections with
  `F.scaled_dot_product_attention` under `torch.amp.autocast("cuda", dtype=torch.bfloat16)` for
  ~10x faster training and trivial 1:1 Apple Silicon MLX inference loading.
"""

from __future__ import annotations

import argparse
import inspect
import json
import math
import os
import random
import tempfile
import time
from pathlib import Path
from typing import Any

DEFAULT_VOCAB_SIZE = 160
TYPED_BOS_ID = 1
DEFAULT_LAYER_SPLIT = 20
DEFAULT_BLOCK_SIZE = 8
DEFAULT_D_MODEL = 384
DEFAULT_N_LAYERS = 4
DEFAULT_N_HEADS = 6
DEFAULT_D_FF = 1280
DEFAULT_MAX_SEQ_LEN = 160
DEFAULT_MAX_PROMPT_LEN = 96
DEFAULT_MAX_SIGS = 16
ATTN_TARGETS = ("q_proj", "k_proj", "v_proj", "o_proj")
MLP_TARGETS = ("gate_proj", "up_proj", "down_proj")
ARCH_NAME = "dflash_block_drafter_v2"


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


def _build_left_pad_causal_mask(valid_k: Any, dtype: Any, torch_mod: Any) -> Any:
    bsz, t_tot = valid_k.shape
    device = valid_k.device
    ar = torch_mod.arange(t_tot, device=device)
    causal = ar.unsqueeze(0) <= ar.unsqueeze(1)
    allow = causal.unsqueeze(0) & valid_k.unsqueeze(1)
    diag = torch_mod.eye(t_tot, dtype=torch_mod.bool, device=device).unsqueeze(0)
    allow = allow | diag
    mask = torch_mod.where(
        allow.unsqueeze(1),
        torch_mod.zeros(1, dtype=dtype, device=device),
        torch_mod.full((1,), -60000.0, dtype=dtype, device=device),
    )
    return mask.expand(bsz, 1, t_tot, t_tot)


def _call_decoder_layer(
    layer: Any,
    x: Any,
    *,
    attention_mask: Any,
    position_ids: Any,
    position_embeddings: Any,
    layer_accepts_pos_emb: bool,
) -> Any:
    kwargs: dict[str, Any] = {"attention_mask": attention_mask, "position_ids": position_ids}
    if layer_accepts_pos_emb and position_embeddings is not None:
        kwargs["position_embeddings"] = position_embeddings
    out = layer(x, **kwargs)
    return out[0] if isinstance(out, tuple) else out


def _build_dflash_batch_mask(
    prefix_lens: Any,
    max_p: int,
    block_size: int,
    dtype: Any,
    torch_mod: Any,
) -> Any:
    """Build exact per-sample `[bsz, 1, S, S]` mask for `[sig, prefix_left, pad..., block_B]`.

    Index layout:
      - `0`: signature embedding (always valid)
      - `1 .. prefix_lens[i]`: valid committed prefix tokens
      - `prefix_lens[i]+1 .. max_p`: prefix padding (never attended to)
      - `max_p+1 .. max_p+block_size`: `B` parallel draft slots (always valid)
    """
    device = prefix_lens.device
    s_tot = 1 + max_p + block_size
    ar = torch_mod.arange(s_tot, device=device)

    # Key validity per sample: position 0 (sig), 1..prefix_lens[i], and block tail
    key_valid = (ar.unsqueeze(0) <= prefix_lens.unsqueeze(1)) | (ar.unsqueeze(0) >= (1 + max_p))
    # Query causal inside prefix, bidirectional from block tail to all valid prefix + block
    is_block_q = ar >= (1 + max_p)
    causal = ar.unsqueeze(0) <= ar.unsqueeze(1)  # [S, S]
    block_row = is_block_q.unsqueeze(1).expand(s_tot, s_tot)
    base_allow = causal | block_row  # [S, S]
    allow = base_allow.unsqueeze(0) & key_valid.unsqueeze(1)  # [bsz, S, S]
    diag = torch_mod.eye(s_tot, dtype=torch_mod.bool, device=device).unsqueeze(0)
    allow = allow | diag
    return torch_mod.where(
        allow.unsqueeze(1),
        torch_mod.zeros(1, dtype=dtype, device=device),
        torch_mod.full((1,), -60000.0, dtype=dtype, device=device),
    )


def _build_student_module(
    torch_mod: Any,
    *,
    d_in: int,
    vocab_size: int,
    block_size: int,
    d_model: int,
    n_layers: int,
    n_heads: int,
    d_ff: int,
    max_prompt_len: int,
    max_seq_len: int,
    max_sigs: int,
    dropout: float,
) -> Any:
    nn = torch_mod.nn
    f_mod = torch_mod.nn.functional

    class DFlashFastBlock(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.nh = n_heads
            self.hd = d_model // n_heads
            self.ln1 = nn.LayerNorm(d_model, eps=1e-5)
            self.self_qkv = nn.Linear(d_model, 3 * d_model)
            self.self_out = nn.Linear(d_model, d_model)
            self.ln_cross = nn.LayerNorm(d_model, eps=1e-5)
            self.cross_q = nn.Linear(d_model, d_model)
            self.cross_kv = nn.Linear(d_model, 2 * d_model)
            self.cross_out = nn.Linear(d_model, d_model)
            self.ln2 = nn.LayerNorm(d_model, eps=1e-5)
            self.fc1 = nn.Linear(d_model, d_ff)
            self.fc2 = nn.Linear(d_ff, d_model)
            self.drop = nn.Dropout(dropout)

        def forward(self, x: Any, kv_mem: Any, self_mask: Any, cross_mask: Any) -> Any:
            bsz, s_q, dm = x.shape
            t_k = int(kv_mem.shape[1])
            q, k, v = self.self_qkv(self.ln1(x)).chunk(3, dim=-1)
            q = q.view(bsz, s_q, self.nh, self.hd).transpose(1, 2)
            k = k.view(bsz, s_q, self.nh, self.hd).transpose(1, 2)
            v = v.view(bsz, s_q, self.nh, self.hd).transpose(1, 2)
            sa = f_mod.scaled_dot_product_attention(q, k, v, attn_mask=self_mask)
            x = x + self.self_out(sa.transpose(1, 2).contiguous().view(bsz, s_q, dm))

            cq = self.cross_q(self.ln_cross(x)).view(bsz, s_q, self.nh, self.hd).transpose(1, 2)
            ck, cv = self.cross_kv(kv_mem).chunk(2, dim=-1)
            ck = ck.view(bsz, t_k, self.nh, self.hd).transpose(1, 2)
            cv = cv.view(bsz, t_k, self.nh, self.hd).transpose(1, 2)
            ca = f_mod.scaled_dot_product_attention(cq, ck, cv, attn_mask=cross_mask)
            x = x + self.cross_out(ca.transpose(1, 2).contiguous().view(bsz, s_q, dm))
            return x + self.drop(self.fc2(f_mod.gelu(self.fc1(self.ln2(x)), approximate="tanh")))

    class DFlashBlockDrafterV2(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.d_in = d_in
            self.vocab_size = vocab_size
            self.block_size = block_size
            self.d_model = d_model
            self.n_layers = n_layers
            self.n_heads = n_heads
            self.d_ff = d_ff
            self.max_prompt_len = max_prompt_len
            self.max_seq_len = max_seq_len
            self.max_sigs = max_sigs

            self.ln_in = nn.LayerNorm(d_in, eps=1e-5)
            self.in_proj = nn.Linear(d_in, d_model)
            self.enc_pos_emb = nn.Parameter(torch_mod.randn(max_prompt_len, d_model) * 0.02)
            self.kv_ln = nn.LayerNorm(d_model, eps=1e-5)
            self.sig_head = nn.Linear(d_model, max_sigs)

            self.sig_emb = nn.Embedding(max_sigs, d_model)
            self.tok_emb = nn.Embedding(vocab_size + 1, d_model)  # vocab_size == mask/pad token
            self.dec_pos_emb = nn.Embedding(max_seq_len + block_size + 4, d_model)
            self.block_slot_emb = nn.Parameter(
                torch_mod.randn(1, block_size, d_model) * (1.0 / math.sqrt(d_model))
            )
            self.blocks = nn.ModuleList([DFlashFastBlock() for _ in range(n_layers)])
            self.ln_f = nn.LayerNorm(d_model, eps=1e-5)
            self.lm_head = nn.Linear(d_model, vocab_size)

        def forward(
            self,
            h_seq: Any,
            kv_mask: Any,
            sig_ids: Any,
            prefix_ids: Any,
            prefix_lens: Any,
        ) -> tuple[Any, Any]:
            bsz, t_enc, _ = h_seq.shape
            max_p = int(prefix_ids.shape[1])
            device = prefix_ids.device

            enc_h = self.kv_ln(
                self.in_proj(self.ln_in(h_seq)) + self.enc_pos_emb[:t_enc].unsqueeze(0)
            )
            m = kv_mask.unsqueeze(-1).to(enc_h.dtype)
            mean_kv = (enc_h * m).sum(dim=1) / m.sum(dim=1).clamp_min(1.0)
            sig_logits = self.sig_head(mean_kv)
            cross_mask = torch_mod.where(
                kv_mask[:, None, None, :].to(torch_mod.bool),
                torch_mod.zeros(1, dtype=enc_h.dtype, device=device),
                torch_mod.full((1,), -60000.0, dtype=enc_h.dtype, device=device),
            )

            # Position 0 = sig_emb; positions 1..max_p = left-aligned prefix; tail = B parallel slots
            pos_sig = torch_mod.zeros((bsz, 1), dtype=torch_mod.long, device=device)
            x_sig = self.sig_emb(sig_ids.clamp(0, self.max_sigs - 1)).unsqueeze(
                1
            ) + self.dec_pos_emb(pos_sig)
            pos_pref = torch_mod.arange(1, max_p + 1, device=device).unsqueeze(0).expand(bsz, max_p)
            x_pref = self.tok_emb(prefix_ids) + self.dec_pos_emb(pos_pref)

            # Exact TRUE positional index for block slots: (1 + prefix_lens[i]) .. (prefix_lens[i] + B)
            slot_offsets = torch_mod.arange(1, self.block_size + 1, device=device).unsqueeze(0)
            pos_blk = (prefix_lens.unsqueeze(1) + slot_offsets).clamp(
                0, self.max_seq_len + self.block_size + 3
            )
            mask_ids = torch_mod.full(
                (bsz, self.block_size), self.vocab_size, dtype=torch_mod.long, device=device
            )
            x_blk = (
                self.tok_emb(mask_ids)
                + self.dec_pos_emb(pos_blk)
                + self.block_slot_emb.expand(bsz, -1, -1)
            )

            x = torch_mod.cat([x_sig, x_pref, x_blk], dim=1).to(enc_h.dtype)
            self_mask = _build_dflash_batch_mask(
                prefix_lens, max_p, self.block_size, x.dtype, torch_mod
            )
            for blk in self.blocks:
                x = blk(x, enc_h, self_mask, cross_mask)
            blk_states = self.ln_f(x[:, 1 + max_p :, :])
            return self.lm_head(blk_states), sig_logits

    return DFlashBlockDrafterV2()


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
    split_positions: list[int] | None = None,
) -> dict[str, Any]:
    bsz = len(batch_indices)
    max_h = max(int(hidden_list[i].shape[0]) for i in batch_indices)
    d_in = int(hidden_list[batch_indices[0]].shape[1])

    prefixes: list[list[int]] = []
    targets: list[list[int]] = []
    target_masks: list[list[float]] = []
    sig_ids: list[int] = []
    t_logits_batch: list[Any] = []

    for pos_i, idx in enumerate(batch_indices):
        row = rows[idx]
        seq = [int(t) for t in row["ids"]]
        full_seq = [bos_id, *seq]
        if split_positions is not None:
            split_pos = max(1, min(len(full_seq) - 1, int(split_positions[pos_i])))
        else:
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
    kv_mask = torch_mod.zeros((bsz, max_h), dtype=torch_mod.float32)
    pref_tensor = torch_mod.full((bsz, max_p), vocab_size, dtype=torch_mod.long)
    pref_lens = torch_mod.zeros((bsz,), dtype=torch_mod.long)

    for bi, idx in enumerate(batch_indices):
        h_i = hidden_list[idx].to(torch_mod.float32)
        h_len = int(h_i.shape[0])
        h_tensor[bi, :h_len] = h_i
        kv_mask[bi, :h_len] = 1.0
        p_i = prefixes[bi]
        # LEFT-ALIGN prefix so indices 0..len(p_i)-1 match single-item inference identically!
        pref_tensor[bi, : len(p_i)] = torch_mod.tensor(p_i, dtype=torch_mod.long)
        pref_lens[bi] = len(p_i)

    return {
        "h_ctx": h_tensor.to(device),
        "kv_mask": kv_mask.to(device),
        "prefix_ids": pref_tensor.to(device),
        "prefix_lens": pref_lens.to(device),
        "targets": torch_mod.tensor(targets, dtype=torch_mod.long, device=device),
        "target_mask": torch_mod.tensor(target_masks, dtype=torch_mod.float32, device=device),
        "sig_ids": torch_mod.tensor(sig_ids, dtype=torch_mod.long, device=device),
        "teacher_logits": (
            torch_mod.stack(t_logits_batch, dim=0).to(device=device, dtype=torch_mod.float32)
            if len(t_logits_batch) == bsz
            else None
        ),
    }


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
    l_f32 = logits.float()
    s_f32 = sig_logits.float()
    targets = batch["targets"]
    t_mask = batch["target_mask"]
    denom = t_mask.sum().clamp_min(1.0)

    ce_per_pos = f_mod.cross_entropy(
        l_f32.reshape(-1, l_f32.shape[-1]),
        targets.reshape(-1),
        reduction="none",
        label_smoothing=label_smoothing,
    ).reshape_as(t_mask)
    ce_loss = (ce_per_pos * t_mask).sum() / denom

    kl_loss = torch_mod.zeros((), device=l_f32.device, dtype=torch_mod.float32)
    teacher_logits = batch.get("teacher_logits")
    if teacher_logits is not None and kl_weight > 0.0:
        log_p_s = f_mod.log_softmax(l_f32 / temperature, dim=-1)
        p_t = f_mod.softmax(teacher_logits.float() / temperature, dim=-1)
        kl_per_pos = f_mod.kl_div(log_p_s, p_t, reduction="none").sum(dim=-1) * (temperature**2)
        kl_loss = (kl_per_pos * t_mask).sum() / denom

    sig_targets = batch["sig_ids"].clamp(0, s_f32.shape[-1] - 1)
    sig_loss = f_mod.cross_entropy(s_f32, sig_targets)
    total = ce_weight * ce_loss + kl_weight * kl_loss + sig_weight * sig_loss

    preds = l_f32.argmax(dim=-1)
    exact_tok = ((preds == targets).to(t_mask.dtype) * t_mask).sum() / denom
    return total, {
        "loss": float(total.detach().item()),
        "ce_loss": float(ce_loss.detach().item()),
        "kl_loss": float(kl_loss.detach().item()),
        "sig_loss": float(sig_loss.detach().item()),
        "token_acc": float(exact_tok.detach().item()),
    }


def _evaluate_validation(
    student: Any,
    val_rows: list[dict[str, Any]],
    val_hidden: list[Any],
    val_teacher_logits: list[Any] | None,
    *,
    block_size: int,
    bos_id: int,
    eos_id: int,
    vocab_size: int,
    batch_size: int,
    device: Any,
    torch_mod: Any,
    seed: int,
) -> dict[str, Any]:
    student.eval()
    eval_rng = random.Random(seed + 1337)
    slot_hits = [0.0] * block_size
    slot_tot = [0.0] * block_size
    agree_hits = 0.0
    tok_tot = 0.0
    sig_hits = 0.0
    sig_tot = 0.0
    prefix_accept_sum = 0.0
    window_count = 0

    with torch_mod.no_grad():
        for pass_id in range(3):
            all_splits = []
            for row in val_rows:
                sl = len(row["ids"])
                if pass_id == 0:
                    all_splits.append(1)
                elif pass_id == 1:
                    all_splits.append(max(1, sl // 2))
                else:
                    all_splits.append(eval_rng.randint(1, max(1, sl)))
            for start in range(0, len(val_rows), batch_size):
                b_idx = list(range(start, min(len(val_rows), start + batch_size)))
                b_splits = all_splits[start : start + len(b_idx)]
                batch = _sample_block_windows(
                    val_rows,
                    val_hidden,
                    val_teacher_logits,
                    block_size=block_size,
                    bos_id=bos_id,
                    eos_id=eos_id,
                    vocab_size=vocab_size,
                    rng=eval_rng,
                    batch_indices=b_idx,
                    device=device,
                    torch_mod=torch_mod,
                    split_positions=b_splits,
                )
                logits, sig_logits = student(
                    batch["h_ctx"],
                    batch["kv_mask"],
                    batch["sig_ids"],
                    batch["prefix_ids"],
                    batch["prefix_lens"],
                )
                preds = logits.float().argmax(dim=-1)
                t_logits = batch.get("teacher_logits")
                ref = t_logits.argmax(dim=-1) if t_logits is not None else batch["targets"]
                t_mask = batch["target_mask"]
                gold_match = (preds == batch["targets"]).to(torch_mod.float32) * t_mask
                ref_match = (preds == ref).to(torch_mod.float32) * t_mask

                for s in range(block_size):
                    slot_hits[s] += float(gold_match[:, s].sum().item())
                    slot_tot[s] += float(t_mask[:, s].sum().item())
                agree_hits += float(ref_match.sum().item())
                tok_tot += float(t_mask.sum().item())

                sig_preds = sig_logits.float().argmax(dim=-1)
                sig_tgt = batch["sig_ids"].clamp(0, sig_logits.shape[-1] - 1)
                sig_hits += float((sig_preds == sig_tgt).sum().item())
                sig_tot += float(sig_tgt.shape[0])

                rm_np = ref_match.cpu().tolist()
                tm_np = t_mask.cpu().tolist()
                for bi in range(len(b_idx)):
                    acc = 0
                    for s in range(block_size):
                        if tm_np[bi][s] <= 0.0:
                            break
                        if rm_np[bi][s] >= 0.5:
                            acc += 1
                        else:
                            break
                    prefix_accept_sum += float(acc)
                    window_count += 1

    slot_acc = [
        round(slot_hits[s] / slot_tot[s], 4) if slot_tot[s] > 0 else 0.0 for s in range(block_size)
    ]
    return {
        "val_tok_acc": round(sum(slot_hits) / max(1.0, tok_tot), 4),
        "val_teacher_agree": round(agree_hits / max(1.0, tok_tot), 4),
        "val_sig_acc": round(sig_hits / max(1.0, sig_tot), 4),
        "val_expected_accept_len": round(prefix_accept_sum / max(1, window_count), 4),
        "val_slot_acc": slot_acc,
        "val_windows": window_count,
    }


def _cache_backbone_and_teacher(
    train_rows: list[dict[str, Any]],
    val_rows: list[dict[str, Any]],
    *,
    backbone_model: str,
    teacher_ckpt: Path | None,
    layer_split: int,
    max_prompt_len: int,
    prompt_conditioning: str,
    extract_batch_size: int,
    teacher_batch_size: int,
    device: Any,
    dtype: Any,
    torch_mod: Any,
) -> tuple[list[Any], list[Any], list[Any] | None, list[Any] | None, int, int, int]:
    from safetensors import safe_open
    from transformers import AutoModelForCausalLM, AutoTokenizer

    nn = torch_mod.nn
    f_mod = torch_mod.nn.functional

    t_meta: dict[str, str] = {}
    t_tensors: dict[str, Any] = {}
    if teacher_ckpt is not None:
        with safe_open(str(teacher_ckpt), framework="pt", device="cpu") as sf:
            t_meta = dict(sf.metadata() or {})
            t_tensors = {k: sf.get_tensor(k) for k in sf.keys()}  # noqa: SIM118
        layer_split = int(t_meta.get("layer_split", layer_split))

    lora_rank = int(t_meta.get("lora_rank", 32))
    lora_alpha = float(t_meta.get("lora_alpha", 64.0))
    lora_targets = tuple(
        p.strip()
        for p in str(t_meta.get("lora_targets", "q_proj,k_proj,v_proj,o_proj")).split(",")
        if p.strip()
    )
    n_think = int(t_meta.get("num_think_tokens", 0))
    add_special = str(t_meta.get("add_special_tokens", "false")).lower() == "true"
    vocab_size = int(t_meta.get("vocab_size", DEFAULT_VOCAB_SIZE))

    for r in train_rows:
        r["_cond_prompt"] = _format_row_prompt(r, prompt_conditioning)
    for r in val_rows:
        r["_cond_prompt"] = _format_row_prompt(r, prompt_conditioning)
    all_prompts = sorted(
        {str(r["_cond_prompt"]) for r in train_rows} | {str(r["_cond_prompt"]) for r in val_rows}
    )
    print(
        f"Loading {backbone_model} (split={layer_split}, vocab={vocab_size}, think={n_think}, "
        f"unique_prompts={len(all_prompts)})...",
        flush=True,
    )
    tok = AutoTokenizer.from_pretrained(backbone_model, trust_remote_code=False)
    if tok.pad_token_id is None:
        eos_fb = tok.eos_token_id[0] if isinstance(tok.eos_token_id, list) else tok.eos_token_id
        tok.pad_token_id = int(eos_fb)
    base = AutoModelForCausalLM.from_pretrained(
        backbone_model, dtype=dtype, low_cpu_mem_usage=True, attn_implementation="sdpa"
    ).to(device)
    base.eval()
    for p in base.parameters():
        p.requires_grad_(False)

    inner = base.model
    layers = inner.layers
    final_norm = inner.norm
    d_in = int(base.config.hidden_size)
    n_layers = int(base.config.num_hidden_layers)
    layer_accepts_pos_emb = "position_embeddings" in inspect.signature(layers[0].forward).parameters
    pad_id = int(tok.pad_token_id)

    def _enc(p: str) -> list[int]:
        raw = tok.encode(p, add_special_tokens=add_special)
        ids = raw[:max_prompt_len] if prompt_conditioning != "none" else raw[-max_prompt_len:]
        return ids or [pad_id]

    t_ext = time.perf_counter()
    enc_all = [_enc(p) for p in all_prompts]
    order_idx = sorted(range(len(all_prompts)), key=lambda i: len(enc_all[i]))
    h_map: dict[str, Any] = {}
    ebsz = max(1, extract_batch_size)
    with torch_mod.no_grad():
        for s in range(0, len(order_idx), ebsz):
            chunk = order_idx[s : s + ebsz]
            max_p = max(len(enc_all[i]) for i in chunk)
            p_arr = torch_mod.full((len(chunk), max_p), pad_id, dtype=torch_mod.long, device=device)
            valid_k = torch_mod.zeros((len(chunk), max_p), dtype=torch_mod.bool, device=device)
            for bi, idx in enumerate(chunk):
                ids = enc_all[idx]
                p_arr[bi, : len(ids)] = torch_mod.tensor(ids, dtype=torch_mod.long, device=device)
                valid_k[bi, : len(ids)] = True
            h = inner.embed_tokens(p_arr)
            pos_p = torch_mod.arange(max_p, device=device).unsqueeze(0).expand(len(chunk), -1)
            pos_emb = inner.rotary_emb(h, pos_p) if getattr(inner, "rotary_emb", None) else None
            m4 = _build_left_pad_causal_mask(valid_k, h.dtype, torch_mod)
            for li in range(layer_split):
                h = _call_decoder_layer(
                    layers[li],
                    h,
                    attention_mask=m4,
                    position_ids=pos_p,
                    position_embeddings=pos_emb,
                    layer_accepts_pos_emb=layer_accepts_pos_emb,
                )
            h_cpu = h.detach().to(torch_mod.float16).cpu()
            for bi, idx in enumerate(chunk):
                h_map[all_prompts[idx]] = h_cpu[bi, : len(enc_all[idx])].contiguous()
    print(f"Cached H_{layer_split} in {time.perf_counter() - t_ext:.1f}s", flush=True)

    train_h = [h_map[str(r["_cond_prompt"])] for r in train_rows]
    val_h = [h_map[str(r["_cond_prompt"])] for r in val_rows]

    t_logits_train: list[Any] | None = None
    t_logits_val: list[Any] | None = None

    if teacher_ckpt is not None:
        inner.embed_tokens = nn.Identity()
        for li in range(layer_split):
            layers[li] = nn.Identity()
        if device.type == "cuda":
            torch_mod.cuda.empty_cache()

        class _LoadedLoraProj(nn.Module):
            def __init__(self, base_linear: Any, a_t: Any, b_t: Any, scale: float) -> None:
                super().__init__()
                self.base = base_linear
                self.scale = scale
                self.register_buffer("a", a_t)
                self.register_buffer("b", b_t)

            def forward(self, x: Any) -> Any:
                y = self.base(x)
                dx = (
                    f_mod.linear(f_mod.linear(x, self.a.to(x.dtype)), self.b.to(x.dtype))
                    * self.scale
                )
                return y + dx.to(y.dtype)

        scale = lora_alpha / float(lora_rank)
        loaded_lora = 0
        for li in range(layer_split, n_layers):
            attn = layers[li].self_attn
            for pname in ATTN_TARGETS:
                proj = getattr(attn, pname, None)
                if pname in lora_targets and isinstance(proj, nn.Linear):
                    ka = f"layers.{li}.self_attn.{pname}.lora_a"
                    kb = f"layers.{li}.self_attn.{pname}.lora_b"
                    if ka in t_tensors and kb in t_tensors:
                        setattr(
                            attn,
                            pname,
                            _LoadedLoraProj(
                                proj, t_tensors[ka].to(device), t_tensors[kb].to(device), scale
                            ),
                        )
                        loaded_lora += 1
            mlp = getattr(layers[li], "mlp", None)
            if mlp is not None:
                for pname in MLP_TARGETS:
                    proj = getattr(mlp, pname, None)
                    if pname in lora_targets and isinstance(proj, nn.Linear):
                        ka = f"layers.{li}.mlp.{pname}.lora_a"
                        kb = f"layers.{li}.mlp.{pname}.lora_b"
                        if ka in t_tensors and kb in t_tensors:
                            setattr(
                                mlp,
                                pname,
                                _LoadedLoraProj(
                                    proj, t_tensors[ka].to(device), t_tensors[kb].to(device), scale
                                ),
                            )
                            loaded_lora += 1

        wasm_emb_w = t_tensors["wasm_emb.weight"].to(device=device, dtype=torch_mod.float32)
        sig_emb_w = t_tensors["sig_emb.weight"].to(device=device, dtype=torch_mod.float32)
        wasm_head_w = t_tensors["wasm_head.weight"].to(device=device, dtype=torch_mod.float32)
        wasm_head_b = t_tensors["wasm_head.bias"].to(device=device, dtype=torch_mod.float32)
        emb_scale = float(t_tensors["emb_scale"].float().reshape(()).item())
        think_emb_w = (
            t_tensors["think_emb.weight"].to(device=device, dtype=torch_mod.float32)
            if n_think > 0 and "think_emb.weight" in t_tensors
            else None
        )
        print(
            f"Attached {loaded_lora} teacher LoRA modules (emb_scale={emb_scale:.3f})", flush=True
        )

        @torch_mod.no_grad()
        def _cache_logits(
            rows: list[dict[str, Any]],
            label: str,
            *,
            c_h_map: dict[str, Any],
            c_inner: Any,
            c_layers: Any,
            c_norm: Any,
            c_sig_emb: Any,
            c_wasm_emb: Any,
            c_think_emb: Any,
            c_head_w: Any,
            c_head_b: Any,
        ) -> list[Any]:
            t0 = time.perf_counter()
            out_logits: list[Any] = [None] * len(rows)
            ord_i = sorted(
                range(len(rows)),
                key=lambda i: (
                    len(rows[i]["ids"]),
                    int(c_h_map[str(rows[i]["_cond_prompt"])].shape[0]),
                ),
            )
            tbsz = max(1, teacher_batch_size)
            for s in range(0, len(ord_i), tbsz):
                chunk = ord_i[s : s + tbsz]
                bsz_b = len(chunk)
                max_p = max(int(c_h_map[str(rows[i]["_cond_prompt"])].shape[0]) for i in chunk)
                max_w = max(len(rows[i]["ids"]) for i in chunk)
                h_p = torch_mod.zeros((bsz_b, max_p, d_in), dtype=dtype, device=device)
                valid_p = torch_mod.zeros((bsz_b, max_p), dtype=torch_mod.bool, device=device)
                sigs = torch_mod.zeros((bsz_b,), dtype=torch_mod.long, device=device)
                w_inp = torch_mod.full(
                    (bsz_b, max_w), TYPED_BOS_ID, dtype=torch_mod.long, device=device
                )
                for bi, idx in enumerate(chunk):
                    r = rows[idx]
                    hp_c = c_h_map[str(r["_cond_prompt"])]
                    pl = int(hp_c.shape[0])
                    h_p[bi, max_p - pl :] = hp_c.to(device=device, dtype=dtype)
                    valid_p[bi, max_p - pl :] = True
                    sigs[bi] = int(r.get("sig_id", 0))
                    ids = [int(x) for x in r["ids"][:max_w]]
                    if len(ids) > 1:
                        w_inp[bi, 1 : len(ids)] = torch_mod.tensor(
                            ids[:-1], dtype=torch_mod.long, device=device
                        )
                s_e = (c_sig_emb[sigs].unsqueeze(1) * emb_scale).to(dtype)
                w_e = (c_wasm_emb[w_inp] * emb_scale).to(dtype)
                if c_think_emb is not None:
                    t_e = (c_think_emb.unsqueeze(0).expand(bsz_b, -1, -1) * emb_scale).to(dtype)
                    x = torch_mod.cat([h_p, s_e, t_e, w_e], dim=1)
                    valid_all = torch_mod.cat(
                        [
                            valid_p,
                            torch_mod.ones(
                                (bsz_b, 1 + n_think + max_w), dtype=torch_mod.bool, device=device
                            ),
                        ],
                        dim=1,
                    )
                else:
                    x = torch_mod.cat([h_p, s_e, w_e], dim=1)
                    valid_all = torch_mod.cat(
                        [
                            valid_p,
                            torch_mod.ones((bsz_b, 1 + max_w), dtype=torch_mod.bool, device=device),
                        ],
                        dim=1,
                    )
                t_tot = int(x.shape[1])
                pos_all = torch_mod.arange(t_tot, device=device).unsqueeze(0).expand(bsz_b, -1)
                pos_emb = (
                    c_inner.rotary_emb(x, pos_all) if getattr(c_inner, "rotary_emb", None) else None
                )
                m4 = _build_left_pad_causal_mask(valid_all, dtype, torch_mod)
                for li in range(layer_split, n_layers):
                    x = _call_decoder_layer(
                        c_layers[li],
                        x,
                        attention_mask=m4,
                        position_ids=pos_all,
                        position_embeddings=pos_emb,
                        layer_accepts_pos_emb=layer_accepts_pos_emb,
                    )
                h_out = c_norm(x[:, max_p + 1 + n_think :, :]).float()
                logits = f_mod.linear(h_out, c_head_w, c_head_b).to(torch_mod.float16).cpu()
                for bi, idx in enumerate(chunk):
                    ln = len(rows[idx]["ids"])
                    out_logits[idx] = logits[bi, :ln].contiguous()
                if (s // tbsz) % 100 == 0 and s > 0:
                    print(
                        f"  [teacher {label}] {s}/{len(ord_i)} ({time.perf_counter() - t0:.1f}s)",
                        flush=True,
                    )
            print(
                f"Cached teacher logits ({label}) for {len(rows)} rows in {time.perf_counter() - t0:.1f}s",
                flush=True,
            )
            return out_logits

        t_logits_train = _cache_logits(
            train_rows,
            "train",
            c_h_map=h_map,
            c_inner=inner,
            c_layers=layers,
            c_norm=final_norm,
            c_sig_emb=sig_emb_w,
            c_wasm_emb=wasm_emb_w,
            c_think_emb=think_emb_w,
            c_head_w=wasm_head_w,
            c_head_b=wasm_head_b,
        )
        t_logits_val = (
            _cache_logits(
                val_rows,
                "val",
                c_h_map=h_map,
                c_inner=inner,
                c_layers=layers,
                c_norm=final_norm,
                c_sig_emb=sig_emb_w,
                c_wasm_emb=wasm_emb_w,
                c_think_emb=think_emb_w,
                c_head_w=wasm_head_w,
                c_head_b=wasm_head_b,
            )
            if val_rows
            else None
        )
        del wasm_emb_w, sig_emb_w, wasm_head_w, wasm_head_b, think_emb_w

    del base, inner, layers, final_norm, t_tensors, h_map
    if device.type == "cuda":
        torch_mod.cuda.empty_cache()
    return train_h, val_h, t_logits_train, t_logits_val, d_in, layer_split, vocab_size


def _save_checkpoint_and_metrics(
    student: Any,
    *,
    output_dir: Path,
    metadata: dict[str, str],
    metrics: dict[str, Any],
    hf_repo: str | None,
    hf_ckpt_path: str | None,
    hf_metrics_path: str | None,
) -> tuple[Path, Path]:
    from safetensors.torch import save_file

    output_dir.mkdir(parents=True, exist_ok=True)
    ckpt_path = output_dir / (hf_ckpt_path or "dflash_block_drafter_v2.safetensors")
    metrics_path = output_dir / (hf_metrics_path or "dflash_block_drafter_metrics.json")
    ckpt_path.parent.mkdir(parents=True, exist_ok=True)
    metrics_path.parent.mkdir(parents=True, exist_ok=True)
    state = {
        k: v.detach().to("cpu", dtype=next(iter(student.parameters())).dtype).float().contiguous()
        for k, v in student.state_dict().items()
    }
    save_file(state, str(ckpt_path), metadata=metadata)
    metrics_path.write_text(json.dumps(metrics, indent=2, sort_keys=True) + "\n", encoding="utf-8")

    if hf_repo:
        from huggingface_hub import HfApi

        api = HfApi(token=os.environ.get("HF_TOKEN") or None)
        api.create_repo(repo_id=hf_repo, exist_ok=True, repo_type="model")
        api.upload_file(
            path_or_fileobj=str(ckpt_path),
            path_in_repo=hf_ckpt_path or ckpt_path.name,
            repo_id=hf_repo,
            repo_type="model",
        )
        api.upload_file(
            path_or_fileobj=str(metrics_path),
            path_in_repo=hf_metrics_path or metrics_path.name,
            repo_id=hf_repo,
            repo_type="model",
        )
        print(f"Uploaded {ckpt_path.name} & {metrics_path.name} -> {hf_repo}", flush=True)
    return ckpt_path, metrics_path


def _run_self_test(torch_mod: Any) -> None:
    from safetensors import safe_open
    from safetensors.torch import save_file

    torch_mod.manual_seed(0)
    device = torch_mod.device("cpu")
    student = _build_student_module(
        torch_mod,
        d_in=32,
        vocab_size=160,
        block_size=8,
        d_model=64,
        n_layers=2,
        n_heads=4,
        d_ff=128,
        max_prompt_len=16,
        max_seq_len=32,
        max_sigs=16,
        dropout=0.0,
    ).to(device)
    student.eval()

    rows = [
        {"prompt": "short", "ids": [2, 3, 4, 5, 6, 7], "sig_id": 0},
        {"prompt": "long", "ids": [2, 3, 11, 12, 13, 14, 15, 16, 17, 18, 19, 20], "sig_id": 3},
    ]
    h_list = [torch_mod.randn(5, 32), torch_mod.randn(9, 32)]
    tl_list = [torch_mod.randn(len(r["ids"]), 160) for r in rows]

    # Single-item vs padded-batch exact invariance check!
    b_both = _sample_block_windows(
        rows,
        h_list,
        tl_list,
        block_size=8,
        bos_id=1,
        eos_id=0,
        vocab_size=160,
        rng=random.Random(0),
        batch_indices=[0, 1],
        device=device,
        torch_mod=torch_mod,
        split_positions=[3, 8],
    )
    b_single = _sample_block_windows(
        rows,
        h_list,
        tl_list,
        block_size=8,
        bos_id=1,
        eos_id=0,
        vocab_size=160,
        rng=random.Random(0),
        batch_indices=[0],
        device=device,
        torch_mod=torch_mod,
        split_positions=[3],
    )
    with torch_mod.no_grad():
        l_both, s_both = student(
            b_both["h_ctx"],
            b_both["kv_mask"],
            b_both["sig_ids"],
            b_both["prefix_ids"],
            b_both["prefix_lens"],
        )
        l_single, s_single = student(
            b_single["h_ctx"],
            b_single["kv_mask"],
            b_single["sig_ids"],
            b_single["prefix_ids"],
            b_single["prefix_lens"],
        )
    max_diff = float((l_both[0] - l_single[0]).abs().max().item())
    sig_diff = float((s_both[0] - s_single[0]).abs().max().item())
    assert max_diff < 1e-4, f"Padded-batch vs single-item mismatch: max_diff={max_diff}"
    assert sig_diff < 1e-4, f"Sig logits mismatch: sig_diff={sig_diff}"

    # Verify backward + safetensors round-trip
    student.train()
    l_tr, s_tr = student(
        b_both["h_ctx"],
        b_both["kv_mask"],
        b_both["sig_ids"],
        b_both["prefix_ids"],
        b_both["prefix_lens"],
    )
    loss, _ = _compute_distillation_loss(
        l_tr,
        s_tr,
        b_both,
        kl_weight=0.7,
        ce_weight=0.3,
        sig_weight=0.1,
        temperature=1.5,
        label_smoothing=0.01,
        torch_mod=torch_mod,
    )
    loss.backward()
    with tempfile.TemporaryDirectory() as tmpd:
        p = Path(tmpd) / "test.safetensors"
        save_file({k: v.detach().cpu() for k, v in student.state_dict().items()}, str(p))
        with safe_open(str(p), framework="pt", device="cpu") as sf:
            keys = set(sf.keys())
            assert {"ln_in.weight", "enc_pos_emb", "sig_emb.weight", "block_slot_emb"} <= keys
    print(
        f"[self-test] PASSED: pad_vs_single_max_diff={max_diff:.2e} sig_diff={sig_diff:.2e}",
        flush=True,
    )


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Train DFlash-v2 4-layer parallel block drafter (arch=dflash_block_drafter_v2)"
    )
    parser.add_argument("--train-jsonl", required=True)
    parser.add_argument("--val-jsonl", default=None)
    parser.add_argument("--backbone-model", default="Qwen/Qwen3-14B")
    parser.add_argument("--teacher-ckpt", type=Path, default=None)
    parser.add_argument("--prompt-conditioning", default="sig_header_v1")
    parser.add_argument("--layer-split", type=int, default=DEFAULT_LAYER_SPLIT)
    parser.add_argument("--block-size", type=int, default=DEFAULT_BLOCK_SIZE)
    parser.add_argument("--vocab-size", type=int, default=DEFAULT_VOCAB_SIZE)
    parser.add_argument("--d-model", type=int, default=DEFAULT_D_MODEL)
    parser.add_argument("--n-layers", type=int, default=DEFAULT_N_LAYERS)
    parser.add_argument("--n-heads", type=int, default=DEFAULT_N_HEADS)
    parser.add_argument("--d-ff", type=int, default=DEFAULT_D_FF)
    parser.add_argument("--max-seq-len", type=int, default=DEFAULT_MAX_SEQ_LEN)
    parser.add_argument("--max-prompt-len", type=int, default=DEFAULT_MAX_PROMPT_LEN)
    parser.add_argument("--max-sigs", type=int, default=DEFAULT_MAX_SIGS)
    parser.add_argument("--bos-id", type=int, default=TYPED_BOS_ID)
    parser.add_argument("--eos-id", type=int, default=0)
    parser.add_argument("--epochs", type=int, default=25)
    parser.add_argument("--windows-per-row", type=int, default=2)
    parser.add_argument("--batch-size", type=int, default=96)
    parser.add_argument("--extract-batch-size", type=int, default=32)
    parser.add_argument("--teacher-batch-size", type=int, default=32)
    parser.add_argument("--lr", type=float, default=5e-4)
    parser.add_argument("--weight-decay", type=float, default=0.01)
    parser.add_argument("--dropout", type=float, default=0.05)
    parser.add_argument("--kl-weight", type=float, default=0.7)
    parser.add_argument("--ce-weight", type=float, default=0.3)
    parser.add_argument("--sig-weight", type=float, default=0.1)
    parser.add_argument("--temperature", type=float, default=1.5)
    parser.add_argument("--label-smoothing", type=float, default=0.01)
    parser.add_argument("--seed", type=int, default=41042)
    parser.add_argument("--output-dir", default="/tmp/dflash_block_drafter_v2")
    parser.add_argument("--hf-push-repo", default=None)
    parser.add_argument("--hf-push-path", default=None)
    parser.add_argument("--hf-push-metrics-path", default=None)
    parser.add_argument("--self-test-first", action="store_true")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    import torch

    if args.self_test_first:
        _run_self_test(torch)

    random.seed(args.seed)
    torch.manual_seed(args.seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    dtype = torch.bfloat16 if device.type == "cuda" else torch.float32

    train_rows = _load_jsonl_rows(Path(args.train_jsonl), args.max_seq_len)
    val_rows = _load_jsonl_rows(Path(args.val_jsonl), args.max_seq_len) if args.val_jsonl else []
    if not train_rows:
        raise ValueError(f"No valid training rows found in {args.train_jsonl}")

    t_start = time.perf_counter()
    train_h, val_h, t_logits_train, t_logits_val, d_in, layer_split, vocab_size = (
        _cache_backbone_and_teacher(
            train_rows,
            val_rows,
            backbone_model=args.backbone_model,
            teacher_ckpt=args.teacher_ckpt,
            layer_split=args.layer_split,
            max_prompt_len=args.max_prompt_len,
            prompt_conditioning=args.prompt_conditioning,
            extract_batch_size=args.extract_batch_size,
            teacher_batch_size=args.teacher_batch_size,
            device=device,
            dtype=dtype,
            torch_mod=torch,
        )
    )

    student = _build_student_module(
        torch,
        d_in=d_in,
        vocab_size=vocab_size,
        block_size=args.block_size,
        d_model=args.d_model,
        n_layers=args.n_layers,
        n_heads=args.n_heads,
        d_ff=args.d_ff,
        max_prompt_len=args.max_prompt_len,
        max_seq_len=args.max_seq_len,
        max_sigs=args.max_sigs,
        dropout=args.dropout,
    ).to(device)
    param_count = sum(p.numel() for p in student.parameters())
    print(
        f"Training {ARCH_NAME}: params={param_count:,}, train={len(train_rows)}, "
        f"val={len(val_rows)}, B={args.block_size}, d={args.d_model}, L={args.n_layers}, "
        f"windows_per_row={args.windows_per_row}",
        flush=True,
    )

    optimizer = torch.optim.AdamW(student.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    batches_per_ep = math.ceil((len(train_rows) * args.windows_per_row) / args.batch_size)
    total_steps = max(1, args.epochs * batches_per_ep)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=total_steps)

    rng = random.Random(args.seed)
    history: list[dict[str, Any]] = []
    best_accept = -1.0
    best_state: dict[str, Any] | None = None
    best_val: dict[str, Any] = {}
    use_amp = device.type == "cuda"

    for epoch in range(1, args.epochs + 1):
        t_ep = time.perf_counter()
        student.train()
        order = list(range(len(train_rows))) * max(1, int(args.windows_per_row))
        rng.shuffle(order)
        ep_loss = ep_ce = ep_kl = ep_acc = 0.0
        n_batches = 0

        for start in range(0, len(order), args.batch_size):
            batch_idx = order[start : start + args.batch_size]
            batch = _sample_block_windows(
                train_rows,
                train_h,
                t_logits_train,
                block_size=args.block_size,
                bos_id=args.bos_id,
                eos_id=args.eos_id,
                vocab_size=vocab_size,
                rng=rng,
                batch_indices=batch_idx,
                device=device,
                torch_mod=torch,
            )
            optimizer.zero_grad(set_to_none=True)
            with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=use_amp):
                logits, sig_logits = student(
                    batch["h_ctx"],
                    batch["kv_mask"],
                    batch["sig_ids"],
                    batch["prefix_ids"],
                    batch["prefix_lens"],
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
        ep_record: dict[str, Any] = {
            "epoch": epoch,
            "secs": round(time.perf_counter() - t_ep, 1),
            "loss": round(ep_loss * inv, 6),
            "ce_loss": round(ep_ce * inv, 6),
            "kl_loss": round(ep_kl * inv, 6),
            "train_tok_acc": round(ep_acc * inv, 4),
        }
        if val_rows and val_h:
            val_metrics = _evaluate_validation(
                student,
                val_rows,
                val_h,
                t_logits_val,
                block_size=args.block_size,
                bos_id=args.bos_id,
                eos_id=args.eos_id,
                vocab_size=vocab_size,
                batch_size=args.batch_size,
                device=device,
                torch_mod=torch,
                seed=args.seed,
            )
            ep_record.update(val_metrics)
            score = float(val_metrics["val_expected_accept_len"])
            if score > best_accept:
                best_accept = score
                best_val = dict(val_metrics)
                best_state = {
                    k: v.detach().to("cpu").clone() for k, v in student.state_dict().items()
                }
        history.append(ep_record)
        print(
            f"[epoch {epoch:02d}/{args.epochs}] ({ep_record['secs']:.1f}s) "
            f"loss={ep_record['loss']:.4f} ce={ep_record['ce_loss']:.4f} kl={ep_record['kl_loss']:.4f} "
            f"tr_acc={ep_record['train_tok_acc']:.4f}"
            + (
                f" val_acc={ep_record['val_tok_acc']:.4f} "
                f"t_agree={ep_record['val_teacher_agree']:.4f} "
                f"sig={ep_record['val_sig_acc']:.4f} "
                f"e_acc_len={ep_record['val_expected_accept_len']:.3f} "
                f"slots={ep_record['val_slot_acc']}"
                if "val_tok_acc" in ep_record
                else ""
            ),
            flush=True,
        )

    if best_state is not None:
        student.load_state_dict(best_state)

    elapsed_s = round(time.perf_counter() - t_start, 2)
    metadata = {
        "arch": ARCH_NAME,
        "backbone_model": str(args.backbone_model),
        "teacher_ckpt": args.teacher_ckpt.name if args.teacher_ckpt is not None else "",
        "prompt_conditioning": str(args.prompt_conditioning),
        "layer_split": str(layer_split),
        "block_size": str(args.block_size),
        "vocab_size": str(vocab_size),
        "d_in": str(d_in),
        "d_model": str(args.d_model),
        "n_layers": str(args.n_layers),
        "n_heads": str(args.n_heads),
        "d_ff": str(args.d_ff),
        "max_seq_len": str(args.max_seq_len),
        "max_prompt_len": str(args.max_prompt_len),
        "max_sigs": str(args.max_sigs),
        "bos_id": str(args.bos_id),
        "eos_id": str(args.eos_id),
        "param_count": str(param_count),
    }
    metrics = {
        "arch": ARCH_NAME,
        "param_count": param_count,
        "train_rows": len(train_rows),
        "val_rows": len(val_rows),
        "elapsed_s": elapsed_s,
        "best_val": best_val,
        "config": metadata,
        "history": history,
    }
    ckpt_path, _metrics_path = _save_checkpoint_and_metrics(
        student,
        output_dir=Path(args.output_dir),
        metadata=metadata,
        metrics=metrics,
        hf_repo=args.hf_push_repo,
        hf_ckpt_path=args.hf_push_path,
        hf_metrics_path=args.hf_push_metrics_path,
    )
    print(
        f"Saved {ARCH_NAME} checkpoint -> {ckpt_path} ({param_count:,} params, {elapsed_s}s) "
        f"best_val={json.dumps(best_val)}",
        flush=True,
    )


if __name__ == "__main__":
    main()
