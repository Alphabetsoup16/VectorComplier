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
"""Full-corpus KL distillation trainer for the standalone 120-token Macro-IR speculative drafter.

Distills the frozen `Qwen/Qwen3-14B` upper-layer verifier (`layer_split=32`, LoRA + head) into
the compact 8-layer `d=384` `direct_latent_decoder_v1` student using:
  loss = kl_weight * KL(p_teacher(T) || p_student(T)) * T^2
       + ce_weight * CE(y_gold, logits_student, label_smoothing=0.01)
       + sig_weight * CE(sig_id, sig_logits)

Pre-caches both frozen `H_{layer_split}` and teacher `120`-vocab logits (fp16 in CPU RAM),
then frees the entire 14B backbone from VRAM so student distillation runs in seconds/epoch.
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

DEFAULT_TYPED_VOCAB_SIZE = 160
TYPED_BOS_ID = 1
MAX_SIGS = 8
ATTN_TARGETS = ("q_proj", "k_proj", "v_proj", "o_proj")
MLP_TARGETS = ("gate_proj", "up_proj", "down_proj")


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


def main() -> None:
    parser = argparse.ArgumentParser(description="KL-distill Macro-IR Rust speculative drafter")
    parser.add_argument("--backbone", type=str, default="Qwen/Qwen3-14B")
    parser.add_argument("--source-model-name", type=str, default=None)
    parser.add_argument("--teacher-ckpt", type=Path, required=True)
    parser.add_argument("--init-drafter", type=Path, default=None)
    parser.add_argument("--dataset", type=Path, default=Path("/vc-data/v17/v17_sft_train.jsonl"))
    parser.add_argument("--val-dataset", type=Path, default=Path("/vc-data/v17/v17_sft_val.jsonl"))
    parser.add_argument("--layer-split", type=int, default=32)
    parser.add_argument("--max-prompt-len", type=int, default=96)
    parser.add_argument("--max-seq-len", type=int, default=128)
    parser.add_argument("--prompt-conditioning", type=str, default="sig_header_v1")
    parser.add_argument("--epochs", type=int, default=6)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--teacher-batch-size", type=int, default=32)
    parser.add_argument("--extract-batch-size", type=int, default=32)
    parser.add_argument("--lr", type=float, default=2e-4)
    parser.add_argument("--temperature", type=float, default=1.5)
    parser.add_argument("--kl-weight", type=float, default=0.6)
    parser.add_argument("--ce-weight", type=float, default=0.4)
    parser.add_argument("--sig-weight", type=float, default=0.15)
    parser.add_argument("--seed", type=int, default=36042)
    parser.add_argument(
        "--out-ckpt",
        type=Path,
        default=Path("/tmp/direct_latent_decoder_qwen3_14b_v36_kl_drafter.safetensors"),
    )
    parser.add_argument("--out-metrics", type=Path, default=Path("/tmp/drafter_kl_metrics.json"))
    parser.add_argument("--hf-push-repo", type=str, default=None)
    parser.add_argument("--hf-push-path", type=str, default=None)
    parser.add_argument("--hf-push-metrics-path", type=str, default=None)
    parser.add_argument("--max-train-rows", type=int, default=0)
    args = parser.parse_args()

    import torch
    import torch.nn as nn
    import torch.nn.functional as F
    from safetensors import safe_open
    from safetensors.torch import save_file
    from transformers import AutoModelForCausalLM, AutoTokenizer

    t_all = time.perf_counter()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    dtype = torch.bfloat16 if device.type == "cuda" else torch.float32
    source_model_label = args.source_model_name or str(args.backbone)
    cond_mode = str(args.prompt_conditioning)

    train_rows = _load_jsonl_dataset(args.dataset, args.max_seq_len)
    val_rows = _load_jsonl_dataset(args.val_dataset, args.max_seq_len)
    if args.max_train_rows > 0:
        train_rows = train_rows[: int(args.max_train_rows)]
        val_rows = val_rows[: min(len(val_rows), 128)]
    for r in train_rows:
        r["_cond_prompt"] = _format_row_prompt(r, cond_mode)
    for r in val_rows:
        r["_cond_prompt"] = _format_row_prompt(r, cond_mode)

    all_prompts = sorted(
        {str(r["_cond_prompt"]) for r in train_rows} | {str(r["_cond_prompt"]) for r in val_rows}
    )
    print(
        f"Loaded train={len(train_rows)} val={len(val_rows)} unique_prompts={len(all_prompts)}",
        flush=True,
    )

    # Load teacher head metadata & tensors
    with safe_open(str(args.teacher_ckpt), framework="pt", device="cpu") as sf:
        t_meta = dict(sf.metadata() or {})
        t_tensors = {k: sf.get_tensor(k) for k in sf.keys()}  # noqa: SIM118
    layer_split = int(t_meta.get("layer_split", args.layer_split))
    lora_rank = int(t_meta.get("lora_rank", 32))
    lora_alpha = float(t_meta.get("lora_alpha", 64.0))
    lora_targets = tuple(
        p.strip()
        for p in str(t_meta.get("lora_targets", "q_proj,k_proj,v_proj,o_proj")).split(",")
        if p.strip()
    )
    n_think = int(t_meta.get("num_think_tokens", 0))
    add_special = str(t_meta.get("add_special_tokens", "false")).lower() == "true"
    typed_vocab_size = int(t_meta.get("vocab_size", DEFAULT_TYPED_VOCAB_SIZE))
    if typed_vocab_size not in (120, 127, 160):
        raise ValueError(f"Unsupported teacher vocab_size={typed_vocab_size}")
    train_rows = [r for r in train_rows if all(0 <= int(x) < typed_vocab_size for x in r["ids"])]
    val_rows = [r for r in val_rows if all(0 <= int(x) < typed_vocab_size for x in r["ids"])]

    print(
        f"Loading teacher backbone {args.backbone} (split={layer_split}, rank={lora_rank}, "
        f"vocab={typed_vocab_size}, think={n_think}, targets={list(lora_targets)})...",
        flush=True,
    )
    tok = AutoTokenizer.from_pretrained(args.backbone, trust_remote_code=False)
    if tok.pad_token_id is None:
        eos_fb = tok.eos_token_id[0] if isinstance(tok.eos_token_id, list) else tok.eos_token_id
        tok.pad_token_id = int(eos_fb)
    base = AutoModelForCausalLM.from_pretrained(
        args.backbone, dtype=dtype, low_cpu_mem_usage=True, attn_implementation="sdpa"
    ).to(device)
    base.eval()
    for p in base.parameters():
        p.requires_grad_(False)

    inner = base.model
    layers = inner.layers
    final_norm = inner.norm
    cfg = base.config
    d_in = int(cfg.hidden_size)
    n_layers = int(cfg.num_hidden_layers)
    layer_accepts_pos_emb = "position_embeddings" in inspect.signature(layers[0].forward).parameters

    # 1. Extract frozen H_{layer_split} in CPU RAM (fp16)
    pad_id = int(tok.pad_token_id)

    def _enc(p: str) -> list[int]:
        raw = tok.encode(p, add_special_tokens=add_special)
        ids = raw[: args.max_prompt_len] if cond_mode != "none" else raw[-args.max_prompt_len :]
        return ids or [pad_id]

    t_ext = time.perf_counter()
    enc_all = [_enc(p) for p in all_prompts]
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
            h = inner.embed_tokens(p_arr)
            pos_p = torch.arange(max_p, device=device).unsqueeze(0).expand(len(chunk), -1)
            pos_emb = inner.rotary_emb(h, pos_p) if getattr(inner, "rotary_emb", None) else None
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
    print(f"Cached H_{layer_split} in {time.perf_counter() - t_ext:.1f}s", flush=True)

    # Free lower layers
    inner.embed_tokens = nn.Identity()
    for li in range(layer_split):
        layers[li] = nn.Identity()
    if device.type == "cuda":
        torch.cuda.empty_cache()

    # 2. Attach frozen teacher LoRA + head and cache teacher logits (fp16 CPU RAM)
    class _LoadedLoraProj(nn.Module):
        def __init__(
            self, base_linear: nn.Linear, a_t: torch.Tensor, b_t: torch.Tensor, scale: float
        ) -> None:
            super().__init__()
            self.base = base_linear
            self.scale = scale
            self.register_buffer("a", a_t)
            self.register_buffer("b", b_t)

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            y = self.base(x)
            dx = F.linear(F.linear(x, self.a.to(x.dtype)), self.b.to(x.dtype)) * self.scale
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

    wasm_emb_w = t_tensors["wasm_emb.weight"].to(device=device, dtype=torch.float32)
    sig_emb_w = t_tensors["sig_emb.weight"].to(device=device, dtype=torch.float32)
    wasm_head_w = t_tensors["wasm_head.weight"].to(device=device, dtype=torch.float32)
    wasm_head_b = t_tensors["wasm_head.bias"].to(device=device, dtype=torch.float32)
    emb_scale = float(t_tensors["emb_scale"].float().reshape(()).item())
    think_emb_w = (
        t_tensors["think_emb.weight"].to(device=device, dtype=torch.float32)
        if n_think > 0 and "think_emb.weight" in t_tensors
        else None
    )
    print(f"Attached {loaded_lora} teacher LoRA modules (emb_scale={emb_scale:.3f})", flush=True)

    @torch.no_grad()
    def _cache_teacher_logits(
        rows: list[dict[str, Any]],
        label: str,
        *,
        t_inner: Any,
        t_layers: Any,
        t_norm: Any,
        t_sig_emb: Any,
        t_wasm_emb: Any,
        t_think_emb: Any,
        t_head_w: Any,
        t_head_b: Any,
    ) -> list[torch.Tensor]:
        t0 = time.perf_counter()
        out_logits: list[torch.Tensor] = [torch.empty(0)] * len(rows)
        ord_i = sorted(
            range(len(rows)),
            key=lambda i: (len(rows[i]["ids"]), int(h_map[str(rows[i]["_cond_prompt"])].shape[0])),
        )
        tbsz = max(1, args.teacher_batch_size)
        for s in range(0, len(ord_i), tbsz):
            chunk = ord_i[s : s + tbsz]
            bsz_b = len(chunk)
            max_p = max(int(h_map[str(rows[i]["_cond_prompt"])].shape[0]) for i in chunk)
            max_w = max(len(rows[i]["ids"]) for i in chunk)
            h_p = torch.zeros((bsz_b, max_p, d_in), dtype=dtype, device=device)
            valid_p = torch.zeros((bsz_b, max_p), dtype=torch.bool, device=device)
            sigs = torch.zeros((bsz_b,), dtype=torch.long, device=device)
            w_inp = torch.full((bsz_b, max_w), TYPED_BOS_ID, dtype=torch.long, device=device)
            for bi, idx in enumerate(chunk):
                r = rows[idx]
                hp_c = h_map[str(r["_cond_prompt"])]
                pl = int(hp_c.shape[0])
                h_p[bi, max_p - pl :] = hp_c.to(device=device, dtype=dtype)
                valid_p[bi, max_p - pl :] = True
                sigs[bi] = int(r.get("sig_id", 0))
                ids = [int(x) for x in r["ids"][:max_w]]
                if len(ids) > 1:
                    w_inp[bi, 1 : len(ids)] = torch.tensor(
                        ids[:-1], dtype=torch.long, device=device
                    )
            s_e = (t_sig_emb[sigs].unsqueeze(1) * emb_scale).to(dtype)
            w_e = (t_wasm_emb[w_inp] * emb_scale).to(dtype)
            if t_think_emb is not None:
                t_e = (t_think_emb.unsqueeze(0).expand(bsz_b, -1, -1) * emb_scale).to(dtype)
                x = torch.cat([h_p, s_e, t_e, w_e], dim=1)
                valid_all = torch.cat(
                    [
                        valid_p,
                        torch.ones((bsz_b, 1 + n_think + max_w), dtype=torch.bool, device=device),
                    ],
                    dim=1,
                )
            else:
                x = torch.cat([h_p, s_e, w_e], dim=1)
                valid_all = torch.cat(
                    [valid_p, torch.ones((bsz_b, 1 + max_w), dtype=torch.bool, device=device)],
                    dim=1,
                )
            t_tot = int(x.shape[1])
            pos_all = torch.arange(t_tot, device=device).unsqueeze(0).expand(bsz_b, -1)
            pos_emb = (
                t_inner.rotary_emb(x, pos_all) if getattr(t_inner, "rotary_emb", None) else None
            )
            m4 = _build_left_pad_causal_mask(valid_all, dtype, torch)
            for li in range(layer_split, n_layers):
                x = _call_decoder_layer(
                    t_layers[li],
                    x,
                    attention_mask=m4,
                    position_ids=pos_all,
                    position_embeddings=pos_emb,
                    layer_accepts_pos_emb=layer_accepts_pos_emb,
                )
            h_out = t_norm(x[:, max_p + 1 + n_think :, :]).float()
            logits = F.linear(h_out, t_head_w, t_head_b).to(torch.float16).cpu()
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

    t_logits_train = _cache_teacher_logits(
        train_rows,
        "train",
        t_inner=inner,
        t_layers=layers,
        t_norm=final_norm,
        t_sig_emb=sig_emb_w,
        t_wasm_emb=wasm_emb_w,
        t_think_emb=think_emb_w,
        t_head_w=wasm_head_w,
        t_head_b=wasm_head_b,
    )
    t_logits_val = _cache_teacher_logits(
        val_rows,
        "val",
        t_inner=inner,
        t_layers=layers,
        t_norm=final_norm,
        t_sig_emb=sig_emb_w,
        t_wasm_emb=wasm_emb_w,
        t_think_emb=think_emb_w,
        t_head_w=wasm_head_w,
        t_head_b=wasm_head_b,
    )

    # Free entire 14B teacher backbone from GPU VRAM!
    del (
        base,
        inner,
        layers,
        final_norm,
        wasm_emb_w,
        sig_emb_w,
        wasm_head_w,
        wasm_head_b,
        think_emb_w,
        t_tensors,
    )
    if device.type == "cuda":
        torch.cuda.empty_cache()

    # 3. Exact `direct_latent_decoder_v1` student architecture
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
            self, x: torch.Tensor, kv_mem: torch.Tensor, cross_mask: torch.Tensor | None
        ) -> torch.Tensor:
            bsz_b, l_q, dm = x.shape
            t_k = kv_mem.shape[1]
            q, k, v = self.self_qkv(self.ln1(x)).chunk(3, dim=-1)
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

            return x + self.drop(self.fc2(F.gelu(self.fc1(self.ln2(x)), approximate="tanh")))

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
            self.tok_emb = nn.Embedding(typed_vocab_size, d_model_dim)
            self.dec_pos_emb = nn.Embedding(max_seq + 1, d_model_dim)
            self.sig_emb = nn.Embedding(MAX_SIGS, d_model_dim)
            self.blocks = nn.ModuleList(
                [_DirectBlock(d_model_dim, n_hd, d_ff_dim) for _ in range(n_lay)]
            )
            self.ln_f = nn.LayerNorm(d_model_dim, eps=1e-5)
            self.lm_head = nn.Linear(d_model_dim, typed_vocab_size)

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
            return self.lm_head(self.ln_f(x[:, 1:, :])), sig_logits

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

    warm_loaded = 0
    if args.init_drafter is not None and args.init_drafter.is_file():
        sd = dec.state_dict()
        with safe_open(str(args.init_drafter), framework="pt", device="cpu") as sf:
            for k in sf.keys():  # noqa: SIM118
                if k in sd and tuple(sd[k].shape) == tuple(sf.get_tensor(k).shape):
                    sd[k].copy_(sf.get_tensor(k).float())
                    warm_loaded += 1
        print(
            f"Warm-started drafter from {args.init_drafter.name} ({warm_loaded}/{len(sd)} tensors)",
            flush=True,
        )

    def _pack_distill(
        rows: list[dict[str, Any]],
        t_logits_list: list[torch.Tensor],
        indices: list[int],
    ) -> tuple[Any, ...]:
        bsz_b = len(indices)
        p_len = max(int(h_map[str(rows[i]["_cond_prompt"])].shape[0]) for i in indices)
        w_len = max(len(rows[i]["ids"]) for i in indices)
        h_arr = torch.zeros((bsz_b, p_len, d_in), dtype=torch.float32)
        kv_m = torch.zeros((bsz_b, p_len), dtype=torch.float32)
        sigs = torch.zeros((bsz_b,), dtype=torch.long)
        w_inp = torch.full((bsz_b, w_len), TYPED_BOS_ID, dtype=torch.long)
        w_tgt = torch.zeros((bsz_b, w_len), dtype=torch.long)
        w_mask = torch.zeros((bsz_b, w_len), dtype=torch.float32)
        t_arr = torch.zeros((bsz_b, w_len, typed_vocab_size), dtype=torch.float32)
        for bi, idx in enumerate(indices):
            r = rows[idx]
            hc = h_map[str(r["_cond_prompt"])].float()
            pl = int(hc.shape[0])
            h_arr[bi, :pl] = hc
            kv_m[bi, :pl] = 1.0
            sigs[bi] = int(r.get("sig_id", 0))
            ids = [int(x) for x in r["ids"][:w_len]]
            ln = len(ids)
            w_tgt[bi, :ln] = torch.tensor(ids, dtype=torch.long)
            w_mask[bi, :ln] = 1.0
            if ln > 1:
                w_inp[bi, 1:ln] = torch.tensor(ids[:-1], dtype=torch.long)
            t_arr[bi, :ln] = t_logits_list[idx].float()
        return (
            h_arr.to(device),
            kv_m.to(device),
            sigs.to(device),
            w_inp.to(device),
            w_tgt.to(device),
            w_mask.to(device),
            t_arr.to(device),
        )

    def _save_direct(path: Path) -> None:
        tensors: dict[str, torch.Tensor] = {}
        for k, v in dec.state_dict().items():
            t_cpu = v.detach().cpu()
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
            "vocab_size": str(typed_vocab_size),
            "max_seq_len": str(args.max_seq_len),
            "max_enc_len": str(args.max_prompt_len),
            "max_sigs": str(MAX_SIGS),
            "source_model": source_model_label,
            "source_layer": f"layer_{layer_split}_macro{typed_vocab_size}_{cond_mode}",
            "distill_kl_weight": str(args.kl_weight),
            "distill_ce_weight": str(args.ce_weight),
            "distill_temperature": str(args.temperature),
        }
        path.parent.mkdir(parents=True, exist_ok=True)
        save_file(tensors, str(path), metadata=meta)

    def _eval_val() -> tuple[float, float, float]:
        dec.eval()
        hits = agree = tot = sig_hits = 0
        with torch.no_grad():
            all_idx = list(range(len(val_rows)))
            for s in range(0, len(all_idx), 64):
                chunk = all_idx[s : s + 64]
                h_a, km, sigs, wi, wt, wm, tl = _pack_distill(val_rows, t_logits_val, chunk)
                with torch.amp.autocast(
                    "cuda", dtype=torch.bfloat16, enabled=(device.type == "cuda")
                ):
                    sl, sig_l = dec(h_a, km, sigs, wi)
                mb = wm > 0.5
                s_pred = sl.argmax(dim=-1)
                t_pred = tl.argmax(dim=-1)
                hits += int(((s_pred == wt) & mb).sum().item())
                agree += int(((s_pred == t_pred) & mb).sum().item())
                tot += int(mb.sum().item())
                sig_hits += int((sig_l.argmax(dim=-1) == sigs).sum().item())
        return (
            round(hits / max(tot, 1), 4),
            round(agree / max(tot, 1), 4),
            round(sig_hits / max(len(val_rows), 1), 4),
        )

    vt0, ta0, vs0 = _eval_val()
    print(
        f"  [drafter ep 00/{args.epochs}] val_tok={vt0:.4f} teacher_agree={ta0:.4f} val_sig={vs0:.4f}",
        flush=True,
    )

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
    temp = float(args.temperature)
    best_score = -1.0
    history: list[dict[str, Any]] = []
    t_tr = time.perf_counter()

    for ep in range(1, args.epochs + 1):
        dec.train()
        order = list(range(len(train_rows)))
        rng.shuffle(order)
        losses: list[float] = []
        kls: list[float] = []
        for s in range(0, len(order), bsz):
            chunk = order[s : s + bsz]
            h_a, km, sigs, wi, wt, wm, tl = _pack_distill(train_rows, t_logits_train, chunk)
            opt.zero_grad(set_to_none=True)
            with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=(device.type == "cuda")):
                sl, sig_l = dec(h_a, km, sigs, wi)
                sl_f = sl.float()
                tl_f = tl.float()
                ce = F.cross_entropy(
                    sl_f.reshape(-1, typed_vocab_size),
                    wt.reshape(-1),
                    reduction="none",
                    label_smoothing=0.01,
                ).reshape(wt.shape)
                ce_loss = (ce * wm).sum() / wm.sum().clamp_min(1.0)
                log_p_s = F.log_softmax(sl_f / temp, dim=-1)
                p_t = F.softmax(tl_f / temp, dim=-1)
                kl_tok = F.kl_div(log_p_s, p_t, reduction="none").sum(dim=-1) * (temp * temp)
                kl_loss = (kl_tok * wm).sum() / wm.sum().clamp_min(1.0)
                sig_loss = F.cross_entropy(sig_l.float(), sigs)
                loss = (
                    args.kl_weight * kl_loss + args.ce_weight * ce_loss + args.sig_weight * sig_loss
                )
            loss.backward()
            torch.nn.utils.clip_grad_norm_(dec.parameters(), 1.0)
            opt.step()
            sched.step()
            losses.append(float(loss.detach().item()))
            kls.append(float(kl_loss.detach().item()))

        vt, ta, vs = _eval_val()
        # Select checkpoint optimizing teacher agreement + exact token match
        score = 0.65 * ta + 0.35 * vt
        is_best = score > best_score
        if is_best:
            best_score = score
            _save_direct(args.out_ckpt)
        el = round(time.perf_counter() - t_tr, 1)
        print(
            f"  [drafter ep {ep:02d}/{args.epochs}] loss={sum(losses) / max(len(losses), 1):.4f} "
            f"kl={sum(kls) / max(len(kls), 1):.4f} val_tok={vt:.4f} teacher_agree={ta:.4f} "
            f"val_sig={vs:.4f}{' *BEST*' if is_best else ''} ({el:.1f}s)",
            flush=True,
        )
        history.append(
            {
                "epoch": ep,
                "loss": round(sum(losses) / max(len(losses), 1), 4),
                "kl": round(sum(kls) / max(len(kls), 1), 4),
                "val_tok": vt,
                "teacher_agree": ta,
                "val_sig": vs,
                "is_best": is_best,
                "elapsed_s": el,
            }
        )

    best_row = max(history, key=lambda h: 0.65 * h["teacher_agree"] + 0.35 * h["val_tok"])
    metrics = {
        "schema_version": 1,
        "backbone": source_model_label,
        "teacher_ckpt": args.teacher_ckpt.name,
        "init_drafter": args.init_drafter.name if args.init_drafter else None,
        "warm_loaded_tensors": warm_loaded,
        "train_rows": len(train_rows),
        "val_rows": len(val_rows),
        "baseline": {"val_tok": vt0, "teacher_agree": ta0, "val_sig": vs0},
        "best": best_row,
        "history": history,
        "ckpt_bytes": args.out_ckpt.stat().st_size,
        "total_seconds": round(time.perf_counter() - t_all, 1),
    }
    args.out_metrics.write_text(json.dumps(metrics, indent=2), encoding="utf-8")
    print(
        f"DONE drafter KL: val_tok {vt0:.4f} -> {best_row['val_tok']:.4f} | "
        f"teacher_agree {ta0:.4f} -> {best_row['teacher_agree']:.4f} "
        f"({metrics['ckpt_bytes']:,} B, {metrics['total_seconds']}s)",
        flush=True,
    )
    _maybe_upload_hf(args.out_ckpt, args.hf_push_repo, args.hf_push_path)
    _maybe_upload_hf(args.out_metrics, args.hf_push_repo, args.hf_push_metrics_path)


if __name__ == "__main__":
    main()
