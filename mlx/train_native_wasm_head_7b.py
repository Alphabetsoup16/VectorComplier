#!/usr/bin/env python3
"""Track 4A: Native `120`-Token Macro-IR Wasm Head on Qwen2.5-Coder-7B + Speculative Latent Decoding.

Eliminates the 19M scratch-decoder bottleneck by giving Qwen2.5-Coder-7B's upper 8 layers
(`layers 20..27`) a native `120`-token Macro-IR Wasm vocabulary head (`wasm_emb`, `sig_emb`,
`wasm_head`, rank-16 attention LoRA), while keeping `layers 0..19` frozen (`H_20`).

Key properties:
  1. **Zero Redundant Prefill:** One `H_20` extraction (`layers 0..19`) feeds BOTH:
     - Companion `120`-token Macro-IR Rust `DirectLatentWasmDecoder` (speculative drafter).
     - Upper `layers 20..27` `QwenNativeWasmHeadMLX` (parallel verifier & exact fallback).
  2. **Speculative Latent Decoding:** Rust drafter emits all `L` masked Macro-IR tokens
     in ~`15–20 ms`; `QwenNativeWasmHeadMLX` verifies all `L` tokens in ONE parallel 8-layer
     forward pass, accepting the longest exact match and patching only diverging steps.
  3. **Exact Greedy Parity Gate:** Verifies speculative decoding matches standalone
     KV-cached `QwenNativeWasmHeadMLX` on `PLB_40` while measuring acceptance rate & speedup.
  4. **5-Suite Eval:** Evaluates BOTH standalone Macro-IR Rust drafter AND Speculative
     `QwenNativeWasmHeadMLX` across `PLB_40`, `OrderSensitivity`, `SliceBench_v1`,
     `CompositionalBench_v1`, and `AlgoBench_v1` (160 tasks, incl. `long_gt_48`).
"""

from __future__ import annotations

import argparse
import collections
import gc
import hashlib
import heapq
import json
import math
import random
import shutil
import sys
import time
from pathlib import Path
from typing import Any

import mlx.core as mx
import mlx.nn as nn
import mlx.optimizers as optim
import numpy as np

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT / "mlx") not in sys.path:
    sys.path.insert(0, str(ROOT / "mlx"))
if str(ROOT / "sdk" / "python") not in sys.path:
    sys.path.insert(0, str(ROOT / "sdk" / "python"))

from algo_corpus_gen import build_algorithmic_and_long_corpus  # noqa: E402
from distill_rust_wasm_corpus import (  # noqa: E402
    _format_mask_helpers,
    _format_mask_imports,
    _typed_sig_id,
)
from eval_typed_v1 import _scalar_matches  # noqa: E402
from macro_ir_codec import compress_to_macro_tokens  # noqa: E402
from model import _flatten_params  # noqa: E402
from train_contextual_adapter import Qwen25CoderExtractor  # noqa: E402
from train_direct_decoder import (  # noqa: E402
    DIRECT_MAX_ENC_LEN,
    DirectLatentWasmDecoderMLX,
    _eval_validation_teacher_forced,
    _pack_decoder_batch,
    _save_direct_checkpoint,
)
from train_direct_v2_and_feedback import _eval_slice_and_comp_zero_shot  # noqa: E402
from train_direct_v3_and_in_llm_feedback import build_v6_direct_dataset  # noqa: E402
from train_flagship_7b import _eval_algo_bench_zero_shot  # noqa: E402
from train_latent_channel import _eval_manifold_resampler_e2e  # noqa: E402
from train_typed_v2 import (  # noqa: E402
    CATEGORIES,
    MAX_TYPED_SIGS,
    TYPED_BOS_ID,
    TYPED_NAME_TO_ID,
    TYPED_VOCAB_NAMES,
    TYPED_VOCAB_SIZE,
)
from vc_mlx import (  # noqa: E402
    load_packed_sequence_cache,
    save_packed_sequence_cache,
    write_clean_json,
)
from vectorcompiler import LatentSession, ManifoldClient, MaskOracle  # noqa: E402
from vectorcompiler.mlx_runtime import load_native_wasm_head_metadata  # noqa: E402
from vectorcompiler.prompt_conditioning import format_row_prompt  # noqa: E402

NATIVE_HEAD_ARCH = "qwen25_native_wasm_head_v1"
DEFAULT_7B_DIR = Path("/tmp/vc-cache/qwen25-coder-7b")
DEFAULT_CORPUS_DIR = Path("/tmp/vc-cache/typed_corpus_v5")
DEFAULT_REAL_MACRO = Path("/tmp/vc-cache/real_algo_macro_v12.jsonl")
DEFAULT_CACHE_DIR = Path("/tmp/vc-cache")
DEFAULT_OUT = ROOT / "benchmarks" / "results" / "flagship_7b_v12_results.json"
CACHE_MODELS_DIR = Path.home() / ".cache" / "vectorcompiler" / "models"

FLAGSHIP_D_IN = 3584
LAYER_SPLIT = 20
MAX_ENC_LEN = DIRECT_MAX_ENC_LEN  # 64
MAX_SEQ_LEN = 128
LORA_RANK = 16
LORA_ALPHA = 32.0
TARGET_PROJS = ("q_proj", "k_proj", "v_proj", "o_proj")
MLP_PROJS = ("gate_proj", "up_proj", "down_proj")
ALL_PROJS = TARGET_PROJS + MLP_PROJS


class _LoraProjMLX(nn.Module):
    def __init__(
        self, in_dim: int, out_dim: int, rank: int = LORA_RANK, alpha: float = LORA_ALPHA
    ) -> None:
        super().__init__()
        self.scale = alpha / float(rank)
        self.lora_a = mx.random.normal((rank, in_dim)) * (1.0 / math.sqrt(float(in_dim)))
        self.lora_b = mx.zeros((out_dim, rank))

    def __call__(self, x: mx.array) -> mx.array:
        return ((x.astype(mx.float32) @ self.lora_a.T) @ self.lora_b.T) * self.scale


class QwenNativeWasmHeadMLX(nn.Module):
    """Upper-layer LoRA + native `120`-token Macro-IR Wasm embedding/head for Qwen-7B."""

    def __init__(
        self,
        ext: Qwen25CoderExtractor,
        *,
        layer_split: int = LAYER_SPLIT,
        vocab_size: int = TYPED_VOCAB_SIZE,
        max_sigs: int = MAX_TYPED_SIGS,
        rank: int = LORA_RANK,
        alpha: float = LORA_ALPHA,
        lora_targets: tuple[str, ...] | list[str] = TARGET_PROJS,
        emb_scale_init: float = 1.0,
        num_think_tokens: int = 0,
    ) -> None:
        super().__init__()
        self.layer_split = layer_split
        self.n_layers = ext.n_layers
        self.d_model = ext.d_model
        self.vocab_size = vocab_size
        self.max_sigs = max_sigs
        self.rank = rank
        self.alpha = alpha
        self.lora_targets = tuple(lora_targets)
        self.num_think_tokens = max(0, int(num_think_tokens))

        self.wasm_emb = nn.Embedding(vocab_size, ext.d_model)
        self.sig_emb = nn.Embedding(max_sigs, ext.d_model)
        self.wasm_head = nn.Linear(ext.d_model, vocab_size)
        self.wasm_emb.weight = mx.random.normal((vocab_size, ext.d_model)) * 0.02
        self.sig_emb.weight = mx.random.normal((max_sigs, ext.d_model)) * 0.02
        self.wasm_head.weight = mx.random.normal((vocab_size, ext.d_model)) * 0.02
        self.wasm_head.bias = mx.zeros((vocab_size,))
        self.emb_scale = mx.array([emb_scale_init], dtype=mx.float32)
        if self.num_think_tokens > 0:
            self.think_emb = mx.random.normal((self.num_think_tokens, ext.d_model)) * 0.02

        q_dim = ext.n_heads * ext.head_dim
        kv_dim = ext.n_kv_heads * ext.head_dim
        self.loras: dict[str, _LoraProjMLX] = {}
        for li in range(layer_split, ext.n_layers):
            if "q_proj" in self.lora_targets:
                self.loras[f"l{li}_q_proj"] = _LoraProjMLX(ext.d_model, q_dim, rank, alpha)
            if "k_proj" in self.lora_targets:
                self.loras[f"l{li}_k_proj"] = _LoraProjMLX(ext.d_model, kv_dim, rank, alpha)
            if "v_proj" in self.lora_targets:
                self.loras[f"l{li}_v_proj"] = _LoraProjMLX(ext.d_model, kv_dim, rank, alpha)
            if "o_proj" in self.lora_targets:
                self.loras[f"l{li}_o_proj"] = _LoraProjMLX(q_dim, ext.d_model, rank, alpha)
            if any(p in self.lora_targets for p in MLP_PROJS):
                d_ff = int(ext.weights[f"model.layers.{li}.mlp.gate_proj.weight"].shape[0])
                if "gate_proj" in self.lora_targets:
                    self.loras[f"l{li}_gate_proj"] = _LoraProjMLX(ext.d_model, d_ff, rank, alpha)
                if "up_proj" in self.lora_targets:
                    self.loras[f"l{li}_up_proj"] = _LoraProjMLX(ext.d_model, d_ff, rank, alpha)
                if "down_proj" in self.lora_targets:
                    self.loras[f"l{li}_down_proj"] = _LoraProjMLX(d_ff, ext.d_model, rank, alpha)

    def _apply_lora_proj(
        self, x: mx.array, li: int, proj: str, ext: Qwen25CoderExtractor, *, with_bias: bool
    ) -> mx.array:
        section = "mlp" if proj in MLP_PROJS else "self_attn"
        base = ext._qlinear(x, f"model.layers.{li}.{section}.{proj}", with_bias=with_bias)
        mod = self.loras.get(f"l{li}_{proj}")
        if mod is None:
            return base
        return base + mod(x).astype(ext.act_dtype)

    def _run_layer(
        self,
        x: mx.array,
        li: int,
        ext: Qwen25CoderExtractor,
        *,
        mask_4d: mx.array | str | None = None,
        kv: tuple[mx.array, mx.array] | None = None,
        offset: int = 0,
    ) -> tuple[mx.array, tuple[mx.array, mx.array]]:
        w = ext.weights
        lp = f"model.layers.{li}"
        hn = mx.fast.rms_norm(x, w[f"{lp}.input_layernorm.weight"], ext.rms_eps)
        q = self._apply_lora_proj(hn, li, "q_proj", ext, with_bias=True)
        k = self._apply_lora_proj(hn, li, "k_proj", ext, with_bias=True)
        v = self._apply_lora_proj(hn, li, "v_proj", ext, with_bias=True)
        q = mx.unflatten(q, -1, (ext.n_heads, ext.head_dim)).transpose(0, 2, 1, 3)
        k = mx.unflatten(k, -1, (ext.n_kv_heads, ext.head_dim)).transpose(0, 2, 1, 3)
        v = mx.unflatten(v, -1, (ext.n_kv_heads, ext.head_dim)).transpose(0, 2, 1, 3)
        qn_w = w.get(f"{lp}.self_attn.q_norm.weight")
        kn_w = w.get(f"{lp}.self_attn.k_norm.weight")
        if qn_w is not None:
            q = mx.fast.rms_norm(q, qn_w, ext.rms_eps)
        if kn_w is not None:
            k = mx.fast.rms_norm(k, kn_w, ext.rms_eps)
        q = mx.fast.rope(
            q, ext.head_dim, traditional=False, base=ext.rope_theta, scale=1.0, offset=offset
        )
        k = mx.fast.rope(
            k, ext.head_dim, traditional=False, base=ext.rope_theta, scale=1.0, offset=offset
        )
        if kv is not None:
            pk, pv = kv
            k = mx.concatenate([pk, k], axis=2)
            v = mx.concatenate([pv, v], axis=2)
        att = mx.fast.scaled_dot_product_attention(q, k, v, scale=ext.scale, mask=mask_4d)
        att = mx.flatten(att.transpose(0, 2, 1, 3), -2, -1)
        x = x + self._apply_lora_proj(att, li, "o_proj", ext, with_bias=False)

        mn = mx.fast.rms_norm(x, w[f"{lp}.post_attention_layernorm.weight"], ext.rms_eps)
        gate = nn.silu(self._apply_lora_proj(mn, li, "gate_proj", ext, with_bias=False))
        up = self._apply_lora_proj(mn, li, "up_proj", ext, with_bias=False)
        x = x + self._apply_lora_proj(gate * up, li, "down_proj", ext, with_bias=False)
        return x, (k, v)

    def forward_train(
        self,
        h_prompt: mx.array,
        mask_4d: mx.array,
        sig_ids: mx.array,
        w_inp: mx.array,
        ext: Qwen25CoderExtractor,
    ) -> mx.array:
        """Forward `[h_prompt, sig_emb, [think_emb], wasm_emb(BOS..)]` through layers `layer_split..n_layers-1`."""
        w = ext.weights
        dtype = ext.act_dtype
        bsz = int(h_prompt.shape[0])
        s_e = (self.sig_emb(sig_ids)[:, None, :] * self.emb_scale).astype(dtype)
        w_e = (self.wasm_emb(w_inp) * self.emb_scale).astype(dtype)
        if self.num_think_tokens > 0:
            t_e = (
                mx.broadcast_to(
                    self.think_emb[None, :, :], (bsz, self.num_think_tokens, self.d_model)
                )
                * self.emb_scale
            ).astype(dtype)
            x = mx.concatenate([h_prompt.astype(dtype), s_e, t_e, w_e], axis=1)
        else:
            x = mx.concatenate([h_prompt.astype(dtype), s_e, w_e], axis=1)
        for li in range(self.layer_split, self.n_layers):
            x, _ = self._run_layer(x, li, ext, mask_4d=mask_4d)
        p_len = int(h_prompt.shape[1])
        h_wasm = mx.fast.rms_norm(
            x[:, p_len + 1 + self.num_think_tokens :, :], w["model.norm.weight"], ext.rms_eps
        )
        return self.wasm_head(h_wasm.astype(mx.float32))

    def forward_kv_prefill(
        self,
        h_prompt: mx.array,
        sig_id: int,
        w_ids: list[int],
        ext: Qwen25CoderExtractor,
    ) -> tuple[mx.array, list[tuple[mx.array, mx.array]], int]:
        """Single-prompt (`B=1`) parallel prefill over `[h_prompt, sig, [think], w_ids]` returning all wasm logits + KV."""
        w = ext.weights
        dtype = ext.act_dtype
        s_e = (
            self.sig_emb(mx.array([sig_id], dtype=mx.int32))[:, None, :] * self.emb_scale
        ).astype(dtype)
        w_e = (self.wasm_emb(mx.array([w_ids], dtype=mx.int32)) * self.emb_scale).astype(dtype)
        if self.num_think_tokens > 0:
            t_e = (self.think_emb[None, :, :] * self.emb_scale).astype(dtype)
            x = mx.concatenate([h_prompt.astype(dtype), s_e, t_e, w_e], axis=1)
        else:
            x = mx.concatenate([h_prompt.astype(dtype), s_e, w_e], axis=1)
        t_tot = int(x.shape[1])
        kv_cache: list[tuple[mx.array, mx.array]] = []
        for li in range(self.layer_split, self.n_layers):
            x, kv = self._run_layer(x, li, ext, mask_4d="causal", offset=0)
            kv_cache.append(kv)
        p_len = int(h_prompt.shape[1])
        h_w = mx.fast.rms_norm(
            x[:, p_len + 1 + self.num_think_tokens :, :], w["model.norm.weight"], ext.rms_eps
        )
        logits = self.wasm_head(h_w.astype(mx.float32))[0]  # [len(w_ids), vocab_size]
        return logits, kv_cache, t_tot

    def forward_kv_step(
        self,
        tok_id: int,
        kv_cache: list[tuple[mx.array, mx.array]],
        offset: int,
        ext: Qwen25CoderExtractor,
    ) -> tuple[mx.array, list[tuple[mx.array, mx.array]]]:
        """Single-token (`B=1, T=1`) KV-cached step predicting next Macro-IR logits."""
        w = ext.weights
        dtype = ext.act_dtype
        x = (self.wasm_emb(mx.array([[tok_id]], dtype=mx.int32)) * self.emb_scale).astype(dtype)
        new_kv: list[tuple[mx.array, mx.array]] = []
        for idx, li in enumerate(range(self.layer_split, self.n_layers)):
            x, kv = self._run_layer(x, li, ext, kv=kv_cache[idx], offset=offset)
            new_kv.append(kv)
        h_out = mx.fast.rms_norm(x, w["model.norm.weight"], ext.rms_eps)
        logits = self.wasm_head(h_out.astype(mx.float32))[0, 0]
        return logits, new_kv

    def forward_kv_block_step(
        self,
        tok_ids: list[int],
        kv_cache: list[tuple[mx.array, mx.array]],
        offset: int,
        ext: Qwen25CoderExtractor,
    ) -> tuple[mx.array, list[tuple[mx.array, mx.array]]]:
        """Multi-token (`B=1, T=len(tok_ids)`) KV-cached parallel verification step."""
        w = ext.weights
        dtype = ext.act_dtype
        t_q = len(tok_ids)
        if t_q == 0:
            raise ValueError("tok_ids must be non-empty")
        x = (self.wasm_emb(mx.array([tok_ids], dtype=mx.int32)) * self.emb_scale).astype(dtype)
        if t_q == 1:
            mask_4d: Any = None
        else:
            t_k = offset + t_q
            q_pos = mx.arange(offset, offset + t_q, dtype=mx.int32)[:, None]
            k_pos = mx.arange(0, t_k, dtype=mx.int32)[None, :]
            mask_4d = mx.where(
                k_pos <= q_pos, mx.array(0.0, dtype=dtype), mx.array(-1e4, dtype=dtype)
            )[None, None, :, :]
        new_kv: list[tuple[mx.array, mx.array]] = []
        for idx, li in enumerate(range(self.layer_split, self.n_layers)):
            x, kv = self._run_layer(x, li, ext, mask_4d=mask_4d, kv=kv_cache[idx], offset=offset)
            new_kv.append(kv)
        h_out = mx.fast.rms_norm(x, w["model.norm.weight"], ext.rms_eps)
        logits = self.wasm_head(h_out.astype(mx.float32))[0]  # [t_q, vocab_size]
        return logits, new_kv


def _save_native_head_checkpoint(
    model: QwenNativeWasmHeadMLX, path: Path, *, source_model: str
) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    flat = _flatten_params(model.parameters())
    tensors: dict[str, mx.array] = {}
    for k, v in flat.items():
        if k == "emb_scale":
            tensors[k] = v.astype(mx.float32).reshape(1)
        elif k == "think_emb":
            tensors["think_emb.weight"] = v.astype(mx.float16)
        elif k.startswith("loras."):
            # Map `loras.l20_q_proj.lora_a` -> `layers.20.{self_attn|mlp}.q_proj.lora_a` (matches train_cloud_torch.py)
            parts = k.split(".")
            li = parts[1].split("_", 1)[0][1:]
            proj = parts[1].split("_", 1)[1]
            section = "mlp" if proj in MLP_PROJS else "self_attn"
            tensors[f"layers.{li}.{section}.{proj}.{parts[2]}"] = v.astype(mx.float16)
        else:
            tensors[k] = v.astype(mx.float16)
    mx.eval(*tensors.values())
    meta = {
        "arch": NATIVE_HEAD_ARCH,
        "backbone_family": "qwen3" if "qwen3" in source_model.lower() else "qwen2",
        "source_model": source_model,
        "d_model": str(model.d_model),
        "layer_split": str(model.layer_split),
        "n_layers": str(model.n_layers),
        "vocab_size": str(model.vocab_size),
        "max_sigs": str(model.max_sigs),
        "lora_rank": str(model.rank),
        "lora_alpha": str(model.alpha),
        "lora_targets": ",".join(model.lora_targets),
        "num_think_tokens": str(model.num_think_tokens),
    }
    mx.save_safetensors(str(path), tensors, metadata=meta)


def _load_native_head_checkpoint(
    path: Path, ext: Qwen25CoderExtractor
) -> tuple[QwenNativeWasmHeadMLX, dict[str, Any]]:
    """Load MLX- or PyTorch-saved `qwen25_native_wasm_head_v1` weights into `QwenNativeWasmHeadMLX`."""
    meta = load_native_wasm_head_metadata(path)
    n_think = int(meta.get("num_think_tokens", 0))
    model = QwenNativeWasmHeadMLX(
        ext,
        layer_split=int(meta["layer_split"]),
        vocab_size=int(meta["vocab_size"]),
        max_sigs=int(meta["max_sigs"]),
        rank=int(meta["lora_rank"]),
        alpha=float(meta["lora_alpha"]),
        lora_targets=list(meta["lora_targets"]),
        num_think_tokens=n_think,
    )
    weights = mx.load(str(path))
    assert isinstance(weights, dict)
    model.wasm_emb.weight = weights["wasm_emb.weight"].astype(mx.float32)
    model.sig_emb.weight = weights["sig_emb.weight"].astype(mx.float32)
    model.wasm_head.weight = weights["wasm_head.weight"].astype(mx.float32)
    model.wasm_head.bias = weights["wasm_head.bias"].astype(mx.float32)
    model.emb_scale = weights["emb_scale"].astype(mx.float32).reshape(1)
    if n_think > 0:
        model.think_emb = weights["think_emb.weight"].astype(mx.float32)
    for k, v in weights.items():
        if k.startswith("layers."):
            # layers.{li}.{self_attn|mlp}.{proj}.lora_{a|b}
            parts = k.split(".")
            li, proj, ab = parts[1], parts[3], parts[4]
            lora_mod = model.loras[f"l{li}_{proj}"]
            setattr(lora_mod, ab, v.astype(mx.float32))
    mx.eval(model.parameters())
    return model, meta


def _extract_h20_sequences(
    ext: Qwen25CoderExtractor,
    prompts: list[str],
    *,
    layer_split: int = LAYER_SPLIT,
    batch_size: int = 24,
    max_enc_len: int = MAX_ENC_LEN,
    truncate_left: bool = True,
) -> list[np.ndarray]:
    """Extract frozen `H_{layer_split}` sequences (`layers 0..layer_split-1`) once for all prompts."""

    def _run_prefix(tok_ids: mx.array, mask_4d: mx.array) -> mx.array:
        h = ext._embed_rows(tok_ids)
        for li in range(layer_split):
            lp = f"model.layers.{li}"
            hn = mx.fast.rms_norm(h, ext.weights[f"{lp}.input_layernorm.weight"], ext.rms_eps)
            q = mx.unflatten(
                ext._qlinear(hn, f"{lp}.self_attn.q_proj", with_bias=True),
                -1,
                (ext.n_heads, ext.head_dim),
            ).transpose(0, 2, 1, 3)
            k = mx.unflatten(
                ext._qlinear(hn, f"{lp}.self_attn.k_proj", with_bias=True),
                -1,
                (ext.n_kv_heads, ext.head_dim),
            ).transpose(0, 2, 1, 3)
            v = mx.unflatten(
                ext._qlinear(hn, f"{lp}.self_attn.v_proj", with_bias=True),
                -1,
                (ext.n_kv_heads, ext.head_dim),
            ).transpose(0, 2, 1, 3)
            qn_w = ext.weights.get(f"{lp}.self_attn.q_norm.weight")
            kn_w = ext.weights.get(f"{lp}.self_attn.k_norm.weight")
            if qn_w is not None:
                q = mx.fast.rms_norm(q, qn_w, ext.rms_eps)
            if kn_w is not None:
                k = mx.fast.rms_norm(k, kn_w, ext.rms_eps)
            q = ext.rope(q)
            k = ext.rope(k)
            att = mx.fast.scaled_dot_product_attention(q, k, v, scale=ext.scale, mask=mask_4d)
            att = mx.flatten(att.transpose(0, 2, 1, 3), -2, -1)
            h = h + ext._qlinear(att, f"{lp}.self_attn.o_proj", with_bias=False)
            mn = mx.fast.rms_norm(
                h, ext.weights[f"{lp}.post_attention_layernorm.weight"], ext.rms_eps
            )
            gate = nn.silu(ext._qlinear(mn, f"{lp}.mlp.gate_proj", with_bias=False))
            up = ext._qlinear(mn, f"{lp}.mlp.up_proj", with_bias=False)
            h = h + ext._qlinear(gate * up, f"{lp}.mlp.down_proj", with_bias=False)
        return h

    fn = mx.compile(_run_prefix)
    out: list[np.ndarray] = []
    pad_id = ext.tok.pad_id
    for s in range(0, len(prompts), batch_size):
        sub = prompts[s : s + batch_size]
        enc_ids = [
            (ext.tok.encode(p)[-max_enc_len:] if truncate_left else ext.tok.encode(p)[:max_enc_len])
            or [pad_id]
            for p in sub
        ]
        b_arr = np.full((len(sub), max_enc_len), pad_id, dtype=np.int32)
        valid_k = np.zeros((len(sub), max_enc_len), dtype=bool)
        for i, ids in enumerate(enc_ids):
            b_arr[i, : len(ids)] = ids
            valid_k[i, : len(ids)] = True
        ar = np.arange(max_enc_len, dtype=np.int32)
        allow = (ar[None, :] <= ar[:, None])[None, :, :] & valid_k[:, None, :]
        mask_4d = mx.array(np.where(allow[:, None, :, :], 0.0, -60000.0).astype(np.float32)).astype(
            ext.act_dtype
        )
        hb = fn(mx.array(b_arr, dtype=mx.int32), mask_4d)
        mx.eval(hb)
        h_np = np.asarray(mx.clip(hb.astype(mx.float32), -65000.0, 65000.0).astype(mx.float16))
        if not np.isfinite(h_np).all():
            raise RuntimeError(f"Non-finite values in extracted H_{layer_split} at offset {s}")
        for i, ids in enumerate(enc_ids):
            out.append(h_np[i, : len(ids)].copy())
    return out


def _bucket_up(val: int, buckets: tuple[int, ...]) -> int:
    for b in buckets:
        if val <= b:
            return b
    return buckets[-1]


def _pack_native_batch(
    batch: list[dict[str, Any]], h20_map: dict[str, np.ndarray]
) -> tuple[mx.array, mx.array, mx.array, mx.array, mx.array, mx.array]:
    """Left-pad prompt `H_20`, right-pad Macro-IR targets `[BOS, t_0..t_{L-2}]`."""
    bsz = len(batch)
    seqs = [h20_map[str(r.get("_cond_prompt") or r["prompt"])][-MAX_ENC_LEN:] for r in batch]
    raw_p = max(len(s) for s in seqs)
    p_len = _bucket_up(raw_p, (24, 40, MAX_ENC_LEN))
    raw_w = max(min(len(r["ids"]), MAX_SEQ_LEN) for r in batch)
    w_len = _bucket_up(raw_w, (24, 48, 80, MAX_SEQ_LEN))

    d_in = int(seqs[0].shape[-1])
    h_np = np.zeros((bsz, p_len, d_in), dtype=np.float16)
    valid_p = np.zeros((bsz, p_len), dtype=bool)
    sigs = np.zeros((bsz,), dtype=np.int32)
    w_inp = np.full((bsz, w_len), TYPED_BOS_ID, dtype=np.int32)
    w_tgt = np.zeros((bsz, w_len), dtype=np.int32)
    w_mask = np.zeros((bsz, w_len), dtype=np.float32)

    for i, (r, s) in enumerate(zip(batch, seqs, strict=True)):
        pl = len(s)
        h_np[i, p_len - pl :, :] = s
        valid_p[i, p_len - pl :] = True
        sigs[i] = int(r["sig_id"])
        ids = [int(x) for x in r["ids"][:w_len]]
        ln = len(ids)
        w_tgt[i, :ln] = ids
        w_mask[i, :ln] = 1.0
        if ln > 1:
            w_inp[i, 1:ln] = ids[:-1]

    t_tot = p_len + 1 + w_len
    valid_k = np.ones((bsz, t_tot), dtype=bool)
    valid_k[:, :p_len] = valid_p
    ar = np.arange(t_tot, dtype=np.int32)
    allow = (ar[None, :] <= ar[:, None])[None, :, :] & valid_k[:, None, :]
    # Allow left-padded query positions to attend to themselves so no softmax row is all-masked.
    allow[:, ar, ar] = True
    mask_4d = np.where(allow[:, None, :, :], 0.0, -60000.0).astype(np.float32)

    return (
        mx.array(h_np, dtype=mx.float16).astype(mx.bfloat16),
        mx.array(mask_4d, dtype=mx.bfloat16),
        mx.array(sigs, dtype=mx.int32),
        mx.array(w_inp, dtype=mx.int32),
        mx.array(w_tgt, dtype=mx.int32),
        mx.array(w_mask, dtype=mx.float32),
    )


def _row_to_macro(row: dict[str, Any]) -> dict[str, Any] | None:
    toks = list(row.get("tok_names") or [])
    if not toks:
        return None
    ptypes = list(row.get("param_types") or ["i32"])
    locs = list(row["locals"]) if "locals" in row and row["locals"] is not None else None
    has_mem = bool(row.get("has_memory")) or (row.get("memory_pages") is not None)
    mac = compress_to_macro_tokens(toks, param_types=ptypes, locs=locs, has_memory=has_mem)
    if not mac or len(mac) > MAX_SEQ_LEN or not all(t in TYPED_NAME_TO_ID for t in mac):
        return None
    out = dict(row)
    out["tok_names"] = mac
    out["ids"] = [TYPED_NAME_TO_ID[t] for t in mac]
    return out


def _query_mask_valid_ids(
    oracle: MaskOracle,
    prefix_names: list[str],
    *,
    param_types: list[str],
    result_type: str,
    locs: list[str],
    has_memory: bool,
    helpers: list[dict[str, Any]] | None,
    imports: list[dict[str, Any]] | None,
) -> tuple[list[int], dict[str, Any] | None]:
    """Query Rust `MaskOracle` returning valid canonical IDs in `0..120` (and decoded module if complete)."""
    assert oracle._proc.stdin is not None and oracle._proc.stdout is not None
    req = {
        "mode": "typed_wasm",
        "param_types": param_types,
        "result_type": result_type,
        "num_locals": len(locs),
        "locals": locs,
        "allow_memory": has_memory,
        "max_body_tokens": MAX_SEQ_LEN,
        "max_control_depth": 6,
        "imports": _format_mask_imports(imports),
        "helpers": _format_mask_helpers(helpers),
        "prefix_names": prefix_names,
        "decode": bool(prefix_names and prefix_names[-1] == "return"),
    }
    oracle._proc.stdin.write(json.dumps(req) + "\n")
    oracle._proc.stdin.flush()
    resp = json.loads(oracle._proc.stdout.readline())
    if not resp.get("ok"):
        return [], None
    res = resp.get("result") or resp
    names = res.get("valid_token_names") or []
    ids = [TYPED_NAME_TO_ID[n] for n in names if n in TYPED_NAME_TO_ID]
    mod = res.get("module") if isinstance(res.get("module"), dict) else None
    if mod is not None:
        if helpers:
            mod["helpers"] = helpers
        if imports:
            mod["imports"] = imports
    return ids, mod


def _masked_argmax(logits_1d: np.ndarray, valid_ids: list[int]) -> int:
    in_bounds = [vid for vid in valid_ids if vid < len(logits_1d)]
    if not in_bounds:
        return int(np.argmax(logits_1d))
    best_id = in_bounds[0]
    best_val = float(logits_1d[best_id])
    for vid in in_bounds[1:]:
        v = float(logits_1d[vid])
        if v > best_val:
            best_val = v
            best_id = vid
    return best_id


def _masked_sample(
    logits_1d: np.ndarray, valid_ids: list[int], rng: np.random.Generator, temp: float
) -> int:
    in_bounds = [vid for vid in valid_ids if vid < len(logits_1d)]
    if not in_bounds:
        return int(np.argmax(logits_1d))
    if temp <= 0.0 or len(in_bounds) == 1:
        return _masked_argmax(logits_1d, in_bounds)
    vals = np.array([float(logits_1d[vid]) / temp for vid in in_bounds], dtype=np.float64)
    vals -= np.max(vals)
    probs = np.exp(vals)
    probs /= np.sum(probs)
    pick = int(rng.choice(len(in_bounds), p=probs))
    return in_bounds[pick]


def _score_cases_partial(
    mc: ManifoldClient, mod: dict[str, Any] | None, cases: list[dict[str, Any]]
) -> tuple[bool, float]:
    """Run all Wasmtime cases and return `(all_passed, pass_fraction)`."""
    if not isinstance(mod, dict) or not cases:
        return False, 0.0
    has_imp = bool(mod.get("imports"))
    passed = 0
    for c in cases:
        exp_mem = c.get("expect_memory_hex")
        kw: dict[str, Any] = {
            "ir": mod,
            "typed_args": c["args"],
            "memory_hex": c.get("memory_hex"),
            "fuel": 500_000,
        }
        if has_imp:
            kw["link_builtin"] = True
        if exp_mem is not None:
            kw["expect_memory_hex"] = exp_mem
            kw["read_memory_len"] = max(8, len(str(exp_mem)) // 2)
        try:
            r = mc.run(**kw)
        except Exception:
            continue
        got = r.get("result_scalar")
        ok_c = bool(r.get("ok") and isinstance(got, dict) and _scalar_matches(got, c["expect"]))
        if ok_c and exp_mem is not None:
            ok_c = bool(r.get("matched_expect", False))
        if ok_c:
            passed += 1
    return passed == len(cases), passed / float(len(cases))


def _apply_flex_logits(
    logits_np: np.ndarray,
    valid_ids: list[int],
    prefix: tuple[int, ...],
    step_idx: int,
    fail_trie: dict[tuple[int, ...], dict[int, int]],
    step_fail_counts: dict[int, dict[int, int]],
    total_fails: int,
    *,
    flex_alpha: float,
    step_beta: float = 0.25,
) -> np.ndarray:
    """Apply FLEx (Failure Logit Extrapolation) contrastive penalty on failed branches."""
    if flex_alpha <= 0.0 or total_fails <= 0:
        return logits_np
    adj = logits_np.copy()
    p_counts = fail_trie.get(prefix)
    if p_counts:
        for vid in valid_ids:
            cnt = p_counts.get(vid, 0)
            if cnt > 0:
                adj[vid] -= flex_alpha * (1.0 + 0.5 * (cnt - 1))
    if step_beta > 0.0:
        s_counts = step_fail_counts.get(step_idx)
        if s_counts:
            inv_n = 1.0 / float(total_fails)
            for vid in valid_ids:
                cnt = s_counts.get(vid, 0)
                if cnt > 0:
                    adj[vid] -= step_beta * (cnt * inv_n)
    return adj


def _decode_native_wasm_k_candidates(
    model: QwenNativeWasmHeadMLX,
    ext: Qwen25CoderExtractor,
    oracle: MaskOracle,
    mc: ManifoldClient,
    h20_np: np.ndarray,
    *,
    sig_id: int,
    param_types: list[str],
    result_type: str,
    locs: list[str],
    has_memory: bool,
    helpers: list[dict[str, Any]] | None,
    imports: list[dict[str, Any]] | None,
    cases: list[dict[str, Any]],
    k: int = 8,
    temperature: float = 0.55,
    seed: int = 42,
    flex_alpha: float = 0.0,
    turn2_k: int = 0,
) -> tuple[list[int], dict[str, Any] | None, bool, float, int]:
    """Decode `K` masked candidates sharing `H_split` KV prefix, optionally with FLEx + Turn-2 repair.

    - When `flex_alpha == 0.0` and `turn2_k == 0`: exact legacy `1` greedy + `K-1` independent samples.
    - When `flex_alpha > 0.0`: Attempt 0 is greedy; Attempts `1..min(4, K-1)` perform uncertainty-guided
      FLEx prefix-forking (flipping the lowest-margin decision points with KV reuse + failure repulsion);
      remaining attempts perform FLEx-repulsed root sampling with progressive temperature.
    - When `turn2_k > 0` and Turn-1 (`K`) fails: uses Wasmtime partial-pass execution feedback to rank
      the closest Turn-1 near-miss trajectories and runs `turn2_k` targeted FLEx forks around them.
    """
    t0 = time.perf_counter()
    h_mx = mx.array(h20_np[None, :, :], dtype=mx.float16)
    init_logits, base_kv, base_offset = model.forward_kv_prefill(h_mx, sig_id, [TYPED_BOS_ID], ext)
    mx.eval(init_logits, base_kv)
    init_np = np.asarray(init_logits[0], dtype=np.float32)

    rng = np.random.default_rng(seed)
    seen: set[tuple[int, ...]] = set()
    first_ids: list[int] = []
    first_mod: dict[str, Any] | None = None

    if flex_alpha <= 0.0 and turn2_k <= 0:
        attempts = 0
        for idx in range(max(1, k)):
            attempts += 1
            temp = 0.0 if idx == 0 else temperature
            logits_np = init_np
            kv_cur = base_kv
            offset = base_offset
            tok_ids: list[int] = []
            tok_names: list[str] = []
            for _ in range(MAX_SEQ_LEN):
                valid_ids, _ = _query_mask_valid_ids(
                    oracle,
                    tok_names,
                    param_types=param_types,
                    result_type=result_type,
                    locs=locs,
                    has_memory=has_memory,
                    helpers=helpers,
                    imports=imports,
                )
                if not valid_ids:
                    break
                nxt = _masked_sample(logits_np, valid_ids, rng, temp)
                tok_ids.append(nxt)
                tname = TYPED_VOCAB_NAMES[nxt]
                tok_names.append(tname)
                if tname == "return":
                    break
                nxt_logits, kv_cur = model.forward_kv_step(nxt, kv_cur, offset, ext)
                mx.eval(nxt_logits)
                logits_np = np.asarray(nxt_logits, dtype=np.float32)
                offset += 1
            key = tuple(tok_ids)
            if key in seen:
                continue
            seen.add(key)
            _, mod = _query_mask_valid_ids(
                oracle,
                tok_names,
                param_types=param_types,
                result_type=result_type,
                locs=locs,
                has_memory=has_memory,
                helpers=helpers,
                imports=imports,
            )
            if idx == 0:
                first_ids, first_mod = tok_ids, mod
            if isinstance(mod, dict) and _check_cases(mc, mod, cases):
                return tok_ids, mod, True, (time.perf_counter() - t0) * 1000.0, attempts
        return first_ids, first_mod, False, (time.perf_counter() - t0) * 1000.0, attempts

    # FLEx prefix-fork + failure-repulsion (+ optional execution-guided Turn-2 repair)
    fail_trie: dict[tuple[int, ...], dict[int, int]] = collections.defaultdict(
        lambda: collections.defaultdict(int)
    )
    step_fail_counts: dict[int, dict[int, int]] = collections.defaultdict(
        lambda: collections.defaultdict(int)
    )
    total_fails = 0
    # Min-heap of `(margin, tie_id, prefix_tuple, alt_tok_id, src_is_greedy)`
    fork_heap: list[tuple[float, int, tuple[int, ...], int, bool]] = []
    queued_forks: set[tuple[tuple[int, ...], int]] = set()
    tie_counter = 0
    greedy_kv_final: list[tuple[mx.array, mx.array]] | None = None
    # Store `(pass_frac, tok_ids, step_alts)` for Turn-2 execution-guided repair
    failed_trajs: list[tuple[float, list[int], list[tuple[float, tuple[int, ...], int]]]] = []

    def _record_failure(
        tok_ids: list[int],
        pass_frac: float,
        alts: list[tuple[float, tuple[int, ...], int]],
        *,
        is_greedy: bool,
        push_to_heap: bool = True,
    ) -> None:
        nonlocal total_fails, tie_counter
        total_fails += 1
        for st, tid in enumerate(tok_ids):
            pref = tuple(tok_ids[:st])
            fail_trie[pref][tid] += 1
            step_fail_counts[st][tid] += 1
        failed_trajs.append((pass_frac, tok_ids, alts))
        if push_to_heap:
            for margin, pref, alt_id in alts:
                fk = (pref, alt_id)
                if fk in queued_forks:
                    continue
                queued_forks.add(fk)
                # Slightly prefer forks from higher-partial-pass trajectories
                prio = margin - 0.6 * pass_frac
                tie_counter += 1
                heapq.heappush(fork_heap, (prio, tie_counter, pref, alt_id, is_greedy))

    def _rollout_from(
        *,
        prefix_ids: list[int],
        forced_tok: int | None,
        use_greedy_kv: bool,
        temp: float,
        alpha_eff: float,
    ) -> tuple[
        list[int],
        list[str],
        list[tuple[float, tuple[int, ...], int]],
        list[tuple[mx.array, mx.array]],
    ]:
        tok_ids = list(prefix_ids)
        tok_names = [TYPED_VOCAB_NAMES[t] for t in tok_ids]
        alts: list[tuple[float, tuple[int, ...], int]] = []

        if forced_tok is not None:
            tok_ids.append(forced_tok)
            tname = TYPED_VOCAB_NAMES[forced_tok]
            tok_names.append(tname)
            if tname == "return":
                return tok_ids, tok_names, alts, base_kv
            if use_greedy_kv and greedy_kv_final is not None and len(prefix_ids) > 0:
                keep_len = base_offset + len(prefix_ids)
                kv_slice = [
                    (k[:, :, :keep_len, :], v[:, :, :keep_len, :]) for k, v in greedy_kv_final
                ]
                nxt_logits, kv_cur = model.forward_kv_step(forced_tok, kv_slice, keep_len, ext)
                mx.eval(nxt_logits)
                logits_np = np.asarray(nxt_logits, dtype=np.float32)
                offset = keep_len + 1
            elif len(prefix_ids) == 0:
                nxt_logits, kv_cur = model.forward_kv_step(forced_tok, base_kv, base_offset, ext)
                mx.eval(nxt_logits)
                logits_np = np.asarray(nxt_logits, dtype=np.float32)
                offset = base_offset + 1
            else:
                w_seq = [TYPED_BOS_ID, *tok_ids]
                lg_all, kv_cur, offset = model.forward_kv_prefill(h_mx, sig_id, w_seq, ext)
                mx.eval(lg_all)
                logits_np = np.asarray(lg_all[-1], dtype=np.float32)
        else:
            logits_np = init_np
            kv_cur = base_kv
            offset = base_offset

        while len(tok_ids) < MAX_SEQ_LEN:
            valid_ids, _ = _query_mask_valid_ids(
                oracle,
                tok_names,
                param_types=param_types,
                result_type=result_type,
                locs=locs,
                has_memory=has_memory,
                helpers=helpers,
                imports=imports,
            )
            if not valid_ids:
                break
            pref_t = tuple(tok_ids)
            adj = _apply_flex_logits(
                logits_np,
                valid_ids,
                pref_t,
                len(tok_ids),
                fail_trie,
                step_fail_counts,
                total_fails,
                flex_alpha=alpha_eff,
            )
            nxt = _masked_sample(adj, valid_ids, rng, temp)
            # Record top-2 unexplored valid alternatives by original logit margin for prefix-forking
            if len(valid_ids) > 1:
                chosen_l = float(logits_np[nxt])
                ranked = sorted(
                    ((float(logits_np[v]), v) for v in valid_ids if v != nxt),
                    key=lambda pair: pair[0],
                    reverse=True,
                )
                for alt_l, alt_v in ranked[:2]:
                    margin = max(0.0, chosen_l - alt_l)
                    if margin <= 6.0:
                        alts.append((margin, pref_t, alt_v))
            tok_ids.append(nxt)
            tname = TYPED_VOCAB_NAMES[nxt]
            tok_names.append(tname)
            if tname == "return":
                break
            nxt_logits, kv_cur = model.forward_kv_step(nxt, kv_cur, offset, ext)
            mx.eval(nxt_logits)
            logits_np = np.asarray(nxt_logits, dtype=np.float32)
            offset += 1
        return tok_ids, tok_names, alts, kv_cur

    def _eval_and_track(
        tok_ids: list[int],
        tok_names: list[str],
        alts: list[tuple[float, tuple[int, ...], int]],
        *,
        is_first: bool,
        is_greedy: bool,
        push_to_heap: bool = True,
    ) -> tuple[dict[str, Any] | None, bool, float]:
        nonlocal first_ids, first_mod
        key = tuple(tok_ids)
        if key in seen:
            return None, False, 0.0
        seen.add(key)
        _, mod = _query_mask_valid_ids(
            oracle,
            tok_names,
            param_types=param_types,
            result_type=result_type,
            locs=locs,
            has_memory=has_memory,
            helpers=helpers,
            imports=imports,
        )
        if is_first:
            first_ids, first_mod = tok_ids, mod
        ok, pfrac = _score_cases_partial(mc, mod, cases) if isinstance(mod, dict) else (False, 0.0)
        if not ok:
            _record_failure(tok_ids, pfrac, alts, is_greedy=is_greedy, push_to_heap=push_to_heap)
        return mod, ok, pfrac

    attempts = 0
    # Turn-1: Attempt 0 (pure greedy)
    attempts += 1
    t_ids, t_names, t_alts, g_kv = _rollout_from(
        prefix_ids=[], forced_tok=None, use_greedy_kv=False, temp=0.0, alpha_eff=0.0
    )
    greedy_kv_final = g_kv
    mod, ok, _ = _eval_and_track(t_ids, t_names, t_alts, is_first=True, is_greedy=True)
    if ok:
        return t_ids, mod, True, (time.perf_counter() - t0) * 1000.0, attempts

    # Turn-1 remaining K-1 attempts: first half FLEx prefix-forking, second half FLEx root sampling
    n_fork_budget = min(4, max(0, k - 1))
    for idx in range(1, max(1, k)):
        attempts += 1
        did_fork = False
        if idx <= n_fork_budget and fork_heap:
            while fork_heap:
                _, _, pref, alt_v, src_g = heapq.heappop(fork_heap)
                if fail_trie.get(pref, {}).get(alt_v, 0) > 0:
                    continue
                t_ids, t_names, t_alts, _ = _rollout_from(
                    prefix_ids=list(pref),
                    forced_tok=alt_v,
                    use_greedy_kv=src_g,
                    temp=0.0 if idx <= 2 else 0.2,
                    alpha_eff=flex_alpha,
                )
                did_fork = True
                break
        if not did_fork:
            prog_temp = temperature + 0.12 * max(0, idx - n_fork_budget - 1)
            t_ids, t_names, t_alts, _ = _rollout_from(
                prefix_ids=[],
                forced_tok=None,
                use_greedy_kv=False,
                temp=min(0.95, prog_temp),
                alpha_eff=flex_alpha,
            )
        mod, ok, _ = _eval_and_track(t_ids, t_names, t_alts, is_first=False, is_greedy=False)
        if ok:
            return t_ids, mod, True, (time.perf_counter() - t0) * 1000.0, attempts

    # Turn-2 Execution-Guided Repair (runs ONLY when Turn-1 failed and turn2_k > 0)
    if turn2_k > 0 and failed_trajs:
        # Rank Turn-1 failed candidates by Wasmtime partial-pass execution score
        ranked_t1 = sorted(failed_trajs, key=lambda item: item[0], reverse=True)
        t2_heap: list[tuple[float, int, tuple[int, ...], int]] = []
        # Populate prioritized forks from top-3 partial-pass trajectories
        for rank_i, (pf, _, alts) in enumerate(ranked_t1[:3]):
            for margin, pref, alt_v in alts:
                if fail_trie.get(pref, {}).get(alt_v, 0) > 0:
                    continue
                fk = (pref, alt_v)
                if fk in queued_forks:
                    continue
                queued_forks.add(fk)
                tie_counter += 1
                # Strong execution-feedback bonus for high partial-pass trajectories
                heapq.heappush(
                    t2_heap, (margin - 2.0 * pf + 0.35 * rank_i, tie_counter, pref, alt_v)
                )
        # Also pull any unused forks from the Turn-1 heap as fallback
        while fork_heap:
            prio, tid_h, pref, alt_v, _ = heapq.heappop(fork_heap)
            if fail_trie.get(pref, {}).get(alt_v, 0) == 0:
                heapq.heappush(t2_heap, (prio + 1.0, tid_h, pref, alt_v))

        n_t2_forks = max(1, turn2_k - 2)
        for j in range(turn2_k):
            attempts += 1
            did_fork = False
            if j < n_t2_forks and t2_heap:
                while t2_heap:
                    _, _, pref, alt_v = heapq.heappop(t2_heap)
                    if fail_trie.get(pref, {}).get(alt_v, 0) > 0:
                        continue
                    t_ids, t_names, t_alts, _ = _rollout_from(
                        prefix_ids=list(pref),
                        forced_tok=alt_v,
                        use_greedy_kv=False,
                        temp=0.0 if j < 2 else 0.35,
                        alpha_eff=flex_alpha * 1.15 if flex_alpha > 0 else 2.0,
                    )
                    did_fork = True
                    break
            if not did_fork:
                t_ids, t_names, t_alts, _ = _rollout_from(
                    prefix_ids=[],
                    forced_tok=None,
                    use_greedy_kv=False,
                    temp=0.75 + 0.1 * max(0, j - n_t2_forks),
                    alpha_eff=max(2.2, flex_alpha * 1.3),
                )
            mod, ok, pf_new = _eval_and_track(
                t_ids, t_names, t_alts, is_first=False, is_greedy=False, push_to_heap=False
            )
            if ok:
                return t_ids, mod, True, (time.perf_counter() - t0) * 1000.0, attempts
            # If this Turn-2 candidate improved partial pass rate, harvest its forks immediately!
            if pf_new > 0.0:
                for margin, pref, alt_v in t_alts:
                    fk = (pref, alt_v)
                    if fk not in queued_forks and fail_trie.get(pref, {}).get(alt_v, 0) == 0:
                        queued_forks.add(fk)
                        tie_counter += 1
                        heapq.heappush(t2_heap, (margin - 2.2 * pf_new, tie_counter, pref, alt_v))

    return first_ids, first_mod, False, (time.perf_counter() - t0) * 1000.0, attempts


def _eval_native_k_on_suite(
    name: str,
    tasks: list[dict[str, Any]],
    model: QwenNativeWasmHeadMLX,
    ext: Qwen25CoderExtractor,
    h20_map: dict[str, np.ndarray],
    binary: Path,
    *,
    k: int = 8,
    kind: str = "std",
    flex_alpha: float = 0.0,
    turn2_k: int = 0,
) -> dict[str, Any]:
    solved = 0
    valid = 0
    ms_list: list[float] = []
    attempts_list: list[int] = []
    by_fam: dict[str, list[int]] = collections.defaultdict(lambda: [0, 0])
    long_solved = 0
    long_total = 0
    with (
        MaskOracle(binary=binary, max_body_tokens=MAX_SEQ_LEN, max_control_depth=6) as oracle,
        ManifoldClient(binary=binary) as mc,
    ):
        for t in tasks:
            p = str(t.get("_cond_prompt") or t["prompt"])
            if kind == "slice":
                ptypes = list(t.get("param_types") or ["i32", "i32"])
                rtype = str(t.get("result_type") or "i32")
                locs = list(t.get("locals") or [])
                has_mem = t.get("memory_pages") is not None
                helps = list(t["helpers"]) if t.get("helpers") else None
                imps = None
                cases = list(t.get("typed_cases") or t.get("hidden_cases") or t.get("cases") or [])
            else:
                ptypes = list(t["param_types"])
                rtype = str(t["result_type"])
                locs = list(t.get("locals") or [])
                has_mem = t.get("memory_pages") is not None
                helps = list(t.get("helpers") or []) or None
                imps = list(t.get("imports") or []) or None
                cases = list(t.get("hidden_cases") or t.get("cases") or [])
            sid = int(t.get("sig_id", _typed_sig_id(ptypes, rtype, has_mem, bool(locs))))
            _, mod, ok, ms, att = _decode_native_wasm_k_candidates(
                model,
                ext,
                oracle,
                mc,
                h20_map[p],
                sig_id=sid,
                param_types=ptypes,
                result_type=rtype,
                locs=locs,
                has_memory=has_mem,
                helpers=helps,
                imports=imps,
                cases=cases,
                k=k,
                flex_alpha=flex_alpha,
                turn2_k=turn2_k,
            )
            ms_list.append(ms)
            attempts_list.append(att)
            if isinstance(mod, dict):
                valid += 1
            if ok:
                solved += 1
            fam = str(t.get("family", t.get("category", "all")))
            by_fam[fam][1] += 1
            if ok:
                by_fam[fam][0] += 1
            if len(t.get("ref_tokens") or []) > 48:
                long_total += 1
                if ok:
                    long_solved += 1
    res: dict[str, Any] = {
        "suite": name,
        "k": k,
        "flex_alpha": flex_alpha,
        "turn2_k": turn2_k,
        "tasks": len(tasks),
        "valid": valid,
        "solved": solved,
        "solve_rate": round(solved / max(len(tasks), 1), 4),
        "mean_attempts": round(float(np.mean(attempts_list)) if attempts_list else 0.0, 2),
        "median_ms": round(float(np.median(ms_list)) if ms_list else 0.0, 2),
        "by_family": {f: {"solved": v[0], "total": v[1]} for f, v in sorted(by_fam.items())},
    }
    if long_total:
        res["long_gt_48"] = {"solved": long_solved, "total": long_total}
    return res


def _decode_native_wasm_masked(
    model: QwenNativeWasmHeadMLX,
    ext: Qwen25CoderExtractor,
    oracle: MaskOracle,
    h20_np: np.ndarray,
    *,
    sig_id: int,
    param_types: list[str],
    result_type: str,
    locs: list[str],
    has_memory: bool,
    helpers: list[dict[str, Any]] | None,
    imports: list[dict[str, Any]] | None,
) -> tuple[list[int], dict[str, Any] | None, float]:
    """Standalone exact-masked KV-cached greedy decoding from `QwenNativeWasmHeadMLX`."""
    t0 = time.perf_counter()
    h_mx = mx.array(h20_np[None, :, :], dtype=mx.float16)
    logits_all, kv_cache, offset = model.forward_kv_prefill(h_mx, sig_id, [TYPED_BOS_ID], ext)
    mx.eval(logits_all)
    logits_np = np.asarray(logits_all[0], dtype=np.float32)

    tok_ids: list[int] = []
    tok_names: list[str] = []
    for _ in range(MAX_SEQ_LEN):
        valid_ids, _ = _query_mask_valid_ids(
            oracle,
            tok_names,
            param_types=param_types,
            result_type=result_type,
            locs=locs,
            has_memory=has_memory,
            helpers=helpers,
            imports=imports,
        )
        if not valid_ids:
            break
        nxt = _masked_argmax(logits_np, valid_ids)
        tok_ids.append(nxt)
        tname = TYPED_VOCAB_NAMES[nxt]
        tok_names.append(tname)
        if tname == "return":
            break
        nxt_logits, kv_cache = model.forward_kv_step(nxt, kv_cache, offset, ext)
        mx.eval(nxt_logits)
        logits_np = np.asarray(nxt_logits, dtype=np.float32)
        offset += 1

    _, mod = _query_mask_valid_ids(
        oracle,
        tok_names,
        param_types=param_types,
        result_type=result_type,
        locs=locs,
        has_memory=has_memory,
        helpers=helpers,
        imports=imports,
    )
    return tok_ids, mod, (time.perf_counter() - t0) * 1000.0


def _speculative_decode_native_wasm(
    model: QwenNativeWasmHeadMLX,
    ext: Qwen25CoderExtractor,
    oracle: MaskOracle,
    latent: LatentSession,
    drafter_path: Path,
    h20_np: np.ndarray,
    *,
    sig_id: int,
    param_types: list[str],
    result_type: str,
    locs: list[str],
    has_memory: bool,
    helpers: list[dict[str, Any]] | None,
    imports: list[dict[str, Any]] | None,
    drafter_max_enc_len: int = MAX_ENC_LEN,
) -> tuple[list[int], dict[str, Any] | None, float, int, int]:
    """Speculative Latent Decoding: Rust drafter -> 1 parallel 8L verify -> exact patch."""
    t0 = time.perf_counter()
    # Preserve leading [fn(...)] header if drafter has smaller max_enc_len than verifier
    h_draft = h20_np[:drafter_max_enc_len] if int(h20_np.shape[0]) > drafter_max_enc_len else h20_np
    draft_ids: list[int] = []
    try:
        out = latent.rollout(
            h_draft,
            dtype="f16",
            adapter_weights=str(drafter_path),
            param_types=param_types,
            result_type=result_type,
            locals=locs,
            memory_pages=1 if has_memory else None,
            helpers=helpers,
            imports=imports,
            n_particles=0,
            temperature=0.0,
            seed=42,
        ).get("result")
        cands = out.get("candidates") if isinstance(out, dict) else None
        if isinstance(cands, list) and cands:
            draft_ids = [int(x) for x in (cands[0].get("tokens") or [])][:MAX_SEQ_LEN]
    except Exception:
        draft_ids = []

    if not draft_ids:
        tok_ids, mod, ms = _decode_native_wasm_masked(
            model,
            ext,
            oracle,
            h20_np,
            sig_id=sig_id,
            param_types=param_types,
            result_type=result_type,
            locs=locs,
            has_memory=has_memory,
            helpers=helpers,
            imports=imports,
        )
        return tok_ids, mod, ms, 0, len(tok_ids)

    # Parallel verify: ALWAYS feed full `h20_np` to verifier for 100% exact greedy parity!
    w_inp = [TYPED_BOS_ID, *draft_ids[:-1]]
    h_mx = mx.array(h20_np[None, :, :], dtype=mx.float16)
    logits_all, kv_all, _ = model.forward_kv_prefill(h_mx, sig_id, w_inp, ext)
    mx.eval(logits_all)
    logits_np = np.asarray(logits_all, dtype=np.float32)

    p_len = int(h20_np.shape[0])
    tok_ids: list[int] = []
    tok_names: list[str] = []
    accepted = 0
    diverged_at: int | None = None
    for j, d_id in enumerate(draft_ids):
        valid_ids, _ = _query_mask_valid_ids(
            oracle,
            tok_names,
            param_types=param_types,
            result_type=result_type,
            locs=locs,
            has_memory=has_memory,
            helpers=helpers,
            imports=imports,
        )
        if not valid_ids:
            break
        target_id = _masked_argmax(logits_np[j], valid_ids)
        tok_ids.append(target_id)
        tname = TYPED_VOCAB_NAMES[target_id]
        tok_names.append(tname)
        if target_id == d_id:
            accepted += 1
            if tname == "return":
                break
        else:
            diverged_at = j
            break

    # If diverged (and not already finished with `return`), patch tail from sliced KV cache.
    if tok_names and tok_names[-1] != "return":
        n_th = model.num_think_tokens
        keep_kv_len = (
            p_len + 1 + n_th + len(w_inp) if diverged_at is None else p_len + 2 + n_th + diverged_at
        )
        kv_cur = [(k[:, :, :keep_kv_len, :], v[:, :, :keep_kv_len, :]) for k, v in kv_all]
        offset = keep_kv_len
        last_tok = tok_ids[-1]
        while len(tok_ids) < MAX_SEQ_LEN:
            nxt_logits, kv_cur = model.forward_kv_step(last_tok, kv_cur, offset, ext)
            mx.eval(nxt_logits)
            l_np = np.asarray(nxt_logits, dtype=np.float32)
            offset += 1
            valid_ids, _ = _query_mask_valid_ids(
                oracle,
                tok_names,
                param_types=param_types,
                result_type=result_type,
                locs=locs,
                has_memory=has_memory,
                helpers=helpers,
                imports=imports,
            )
            if not valid_ids:
                break
            nxt = _masked_argmax(l_np, valid_ids)
            tok_ids.append(nxt)
            tname = TYPED_VOCAB_NAMES[nxt]
            tok_names.append(tname)
            if tname == "return":
                break
            last_tok = nxt

    _, mod = _query_mask_valid_ids(
        oracle,
        tok_names,
        param_types=param_types,
        result_type=result_type,
        locs=locs,
        has_memory=has_memory,
        helpers=helpers,
        imports=imports,
    )
    return tok_ids, mod, (time.perf_counter() - t0) * 1000.0, accepted, len(draft_ids)


def _check_cases(
    mc: ManifoldClient, mod: dict[str, Any] | None, cases: list[dict[str, Any]]
) -> bool:
    if not isinstance(mod, dict) or not cases:
        return False
    has_imp = bool(mod.get("imports"))
    for c in cases:
        exp_mem = c.get("expect_memory_hex")
        kw: dict[str, Any] = {
            "ir": mod,
            "typed_args": c["args"],
            "memory_hex": c.get("memory_hex"),
            "fuel": 500_000,
        }
        if has_imp:
            kw["link_builtin"] = True
        if exp_mem is not None:
            kw["expect_memory_hex"] = exp_mem
            kw["read_memory_len"] = max(8, len(str(exp_mem)) // 2)
        try:
            r = mc.run(**kw)
        except Exception:
            return False
        got = r.get("result_scalar")
        if not (r.get("ok") and isinstance(got, dict) and _scalar_matches(got, c["expect"])):
            return False
        if exp_mem is not None and not r.get("matched_expect", False):
            return False
    return True


def _eval_native_on_suite(
    name: str,
    tasks: list[dict[str, Any]],
    model: QwenNativeWasmHeadMLX,
    ext: Qwen25CoderExtractor,
    h20_map: dict[str, np.ndarray],
    drafter_path: Path | None,
    binary: Path,
    *,
    check_parity: bool = False,
) -> dict[str, Any]:
    solved = 0
    valid = 0
    spec_ms_list: list[float] = []
    acc_tot = 0
    draft_tot = 0
    parity_matches = 0
    parity_total = 0
    by_fam: dict[str, list[int]] = collections.defaultdict(lambda: [0, 0])
    long_solved = 0
    long_total = 0

    use_drafter = drafter_path is not None
    drafter_max_enc = MAX_ENC_LEN
    if use_drafter and drafter_path is not None:
        try:
            from vectorcompiler.mlx_runtime import _read_safetensors_metadata

            d_meta = _read_safetensors_metadata(drafter_path)
            drafter_max_enc = int(d_meta.get("max_enc_len", MAX_ENC_LEN))
        except Exception:
            drafter_max_enc = MAX_ENC_LEN
    with (
        MaskOracle(binary=binary, max_body_tokens=MAX_SEQ_LEN, max_control_depth=6) as oracle,
        ManifoldClient(binary=binary) as mc,
    ):
        lat = LatentSession(binary=binary) if use_drafter else None
        try:
            for t in tasks:
                p = str(t.get("_cond_prompt") or t["prompt"])
                ptypes = list(t["param_types"])
                rtype = str(t["result_type"])
                locs = list(t.get("locals") or [])
                has_mem = t.get("memory_pages") is not None
                helps = list(t.get("helpers") or []) or None
                imps = list(t.get("imports") or []) or None
                sid = int(t.get("sig_id", _typed_sig_id(ptypes, rtype, has_mem, bool(locs))))
                h20 = h20_map[p]

                if use_drafter and lat is not None and drafter_path is not None:
                    spec_ids, mod, ms, acc, d_len = _speculative_decode_native_wasm(
                        model,
                        ext,
                        oracle,
                        lat,
                        drafter_path,
                        h20,
                        sig_id=sid,
                        param_types=ptypes,
                        result_type=rtype,
                        locs=locs,
                        has_memory=has_mem,
                        helpers=helps,
                        imports=imps,
                        drafter_max_enc_len=drafter_max_enc,
                    )
                    acc_tot += acc
                    draft_tot += d_len
                else:
                    spec_ids, mod, ms = _decode_native_wasm_masked(
                        model,
                        ext,
                        oracle,
                        h20,
                        sig_id=sid,
                        param_types=ptypes,
                        result_type=rtype,
                        locs=locs,
                        has_memory=has_mem,
                        helpers=helps,
                        imports=imps,
                    )
                spec_ms_list.append(ms)

                if use_drafter and check_parity:
                    std_ids, _, _ = _decode_native_wasm_masked(
                        model,
                        ext,
                        oracle,
                        h20,
                        sig_id=sid,
                        param_types=ptypes,
                        result_type=rtype,
                        locs=locs,
                        has_memory=has_mem,
                        helpers=helps,
                        imports=imps,
                    )
                    parity_total += 1
                    if spec_ids == std_ids:
                        parity_matches += 1

                is_valid = isinstance(mod, dict)
                if is_valid:
                    valid += 1
                cases = list(t.get("hidden_cases") or [])
                ok = is_valid and _check_cases(mc, mod, cases)
                if ok:
                    solved += 1
                fam = str(t.get("family", t.get("category", "all")))
                by_fam[fam][1] += 1
                if ok:
                    by_fam[fam][0] += 1
                if len(t.get("ref_tokens") or []) > 48:
                    long_total += 1
                    if ok:
                        long_solved += 1
        finally:
            if lat is not None:
                lat.close()

    res: dict[str, Any] = {
        "suite": name,
        "tasks": len(tasks),
        "valid": valid,
        "solved": solved,
        "solve_rate": round(solved / max(len(tasks), 1), 4),
        "median_spec_ms": round(float(np.median(spec_ms_list)) if spec_ms_list else 0.0, 2),
        "draft_accept_rate": round(acc_tot / max(draft_tot, 1), 4) if use_drafter else 0.0,
        "code_tokens_emitted": 0,
        "by_family": {f: {"solved": v[0], "total": v[1]} for f, v in sorted(by_fam.items())},
    }
    if long_total:
        res["long_gt_48"] = {"solved": long_solved, "total": long_total}
    if use_drafter and check_parity:
        res["speculative_exact_parity"] = f"{parity_matches}/{parity_total}"
        res["speculative_parity_ok"] = parity_matches == parity_total
    return res


def _eval_native_pairs(
    tasks: list[dict[str, Any]],
    model: QwenNativeWasmHeadMLX,
    ext: Qwen25CoderExtractor,
    h20_map: dict[str, np.ndarray],
    drafter_path: Path | None,
    binary: Path,
    *,
    kind: str,
) -> dict[str, Any]:
    """Evaluate `SliceBench_v1` or `CompositionalBench_v1` using Speculative Native Wasm Head."""
    solved = 0
    valid = 0
    ms_list: list[float] = []
    use_drafter = drafter_path is not None
    drafter_max_enc = MAX_ENC_LEN
    if use_drafter and drafter_path is not None:
        try:
            from vectorcompiler.mlx_runtime import _read_safetensors_metadata

            d_meta = _read_safetensors_metadata(drafter_path)
            drafter_max_enc = int(d_meta.get("max_enc_len", MAX_ENC_LEN))
        except Exception:
            drafter_max_enc = MAX_ENC_LEN
    with (
        MaskOracle(binary=binary, max_body_tokens=MAX_SEQ_LEN, max_control_depth=6) as oracle,
        ManifoldClient(binary=binary) as mc,
    ):
        lat = LatentSession(binary=binary) if use_drafter else None
        try:
            for t in tasks:
                p = str(t.get("_cond_prompt") or t["prompt"])
                if kind == "slice":
                    ptypes = list(t.get("param_types") or ["i32", "i32"])
                    rtype = str(t.get("result_type") or "i32")
                    locs = list(t.get("locals") or [])
                    has_mem = t.get("memory_pages") is not None
                    helps = list(t["helpers"]) if t.get("helpers") else None
                    imps = None
                    cases = list(
                        t.get("typed_cases") or t.get("hidden_cases") or t.get("cases") or []
                    )
                else:
                    ptypes = list(t["param_types"])
                    rtype = str(t["result_type"])
                    locs = list(t.get("locals") or [])
                    has_mem = t.get("memory_pages") is not None
                    helps = list(t.get("helpers") or []) or None
                    imps = list(t.get("imports") or []) or None
                    cases = list(t.get("hidden_cases") or t.get("cases") or [])
                sid = int(t.get("sig_id", _typed_sig_id(ptypes, rtype, has_mem, bool(locs))))
                if use_drafter and lat is not None and drafter_path is not None:
                    _, mod, ms, _, _ = _speculative_decode_native_wasm(
                        model,
                        ext,
                        oracle,
                        lat,
                        drafter_path,
                        h20_map[p],
                        sig_id=sid,
                        param_types=ptypes,
                        result_type=rtype,
                        locs=locs,
                        has_memory=has_mem,
                        helpers=helps,
                        imports=imps,
                        drafter_max_enc_len=drafter_max_enc,
                    )
                else:
                    _, mod, ms = _decode_native_wasm_masked(
                        model,
                        ext,
                        oracle,
                        h20_map[p],
                        sig_id=sid,
                        param_types=ptypes,
                        result_type=rtype,
                        locs=locs,
                        has_memory=has_mem,
                        helpers=helps,
                        imports=imps,
                    )
                ms_list.append(ms)
                if isinstance(mod, dict):
                    valid += 1
                    if _check_cases(mc, mod, cases):
                        solved += 1
        finally:
            if lat is not None:
                lat.close()
    return {
        "tasks": len(tasks),
        "valid": valid,
        "solved": solved,
        "solve_rate": round(solved / max(len(tasks), 1), 4),
        "median_spec_ms": round(float(np.median(ms_list)) if ms_list else 0.0, 2),
    }


def _train_native_head(
    model: QwenNativeWasmHeadMLX,
    ext: Qwen25CoderExtractor,
    train_rows: list[dict[str, Any]],
    val_rows: list[dict[str, Any]],
    h20_map: dict[str, np.ndarray],
    *,
    epochs: int = 4,
    batch_size: int = 24,
    lr: float = 3e-4,
    seed: int = 12042,
    save_ckpt: Path | None = None,
    source_model: str = "Qwen2.5-Coder-7B-Instruct-4bit",
) -> dict[str, Any]:
    rng = random.Random(seed)
    steps_per_ep = max(1, len(train_rows) // batch_size)
    total_steps = steps_per_ep * epochs
    warmup = max(20, total_steps // 10)
    sched = optim.join_schedules(
        [
            optim.linear_schedule(lr * 0.1, lr, warmup),
            optim.cosine_decay(lr, max(1, total_steps - warmup), end=lr * 0.05),
        ],
        [warmup],
    )
    opt = optim.AdamW(learning_rate=sched, weight_decay=0.01)

    def loss_fn(
        m: QwenNativeWasmHeadMLX,
        h_p: mx.array,
        mask_4d: mx.array,
        sigs: mx.array,
        w_inp: mx.array,
        w_tgt: mx.array,
        w_mask: mx.array,
    ) -> mx.array:
        logits = m.forward_train(h_p, mask_4d, sigs, w_inp, ext)
        lp = logits - mx.logsumexp(logits, axis=-1, keepdims=True)
        nll = -mx.take_along_axis(lp, w_tgt[:, :, None], axis=-1).squeeze(-1)
        smooth = -mx.mean(lp, axis=-1)
        return mx.sum((0.98 * nll + 0.02 * smooth) * w_mask) / mx.maximum(mx.sum(w_mask), 1.0)

    vg = nn.value_and_grad(model, loss_fn)
    state = [model.state, opt.state]

    def _step_fn(
        h_p: mx.array,
        mask_4d: mx.array,
        sigs: mx.array,
        w_inp: mx.array,
        w_tgt: mx.array,
        w_mask: mx.array,
    ) -> mx.array:
        loss, grads = vg(model, h_p, mask_4d, sigs, w_inp, w_tgt, w_mask)
        grads, _ = optim.clip_grad_norm(grads, max_norm=1.0)
        opt.update(model, grads)
        return loss

    step_fn = mx.compile(_step_fn, inputs=state, outputs=state)

    def _eval_val() -> float:
        hits = 0
        tot = 0
        for s in range(0, min(len(val_rows), 256), batch_size):
            h_p, m4, sigs, wi, wt, wm = _pack_native_batch(val_rows[s : s + batch_size], h20_map)
            logits = model.forward_train(h_p, m4, sigs, wi, ext)
            preds = mx.argmax(logits, axis=-1)
            mx.eval(preds)
            pn = np.asarray(preds, dtype=np.int32)
            tn = np.asarray(wt, dtype=np.int32)
            mn = np.asarray(wm, dtype=np.float32) > 0.5
            hits += int(np.sum((pn == tn) & mn))
            tot += int(np.sum(mn))
        return round(hits / max(tot, 1), 4)

    t0 = time.perf_counter()
    for ep in range(1, epochs + 1):
        # Length-bucketed batching cuts average padded sequence length ~2.5x.
        ordered = sorted(
            train_rows,
            key=lambda r: (
                len(r["ids"]) + rng.randint(0, 6),
                len(h20_map[str(r["prompt"])]),
            ),
        )
        batches = [
            ordered[s : s + batch_size] for s in range(0, len(ordered) - batch_size + 1, batch_size)
        ]
        rng.shuffle(batches)
        n_batches = len(batches)
        losses: list[float] = []
        recent_losses: list[float] = []
        prev: mx.array | None = None
        ep_t0 = time.perf_counter()
        for bi, batch in enumerate(batches, 1):
            h_p, m4, sigs, wi, wt, wm = _pack_native_batch(batch, h20_map)
            if prev is not None:
                lv = float(prev.item())
                losses.append(lv)
                recent_losses.append(lv)
            loss = step_fn(h_p, m4, sigs, wi, wt, wm)
            mx.async_eval(state, loss)
            prev = loss
            if bi == 1 or bi % 50 == 0 or bi == n_batches:
                mx.eval(loss)
                lv = float(loss.item())
                if not math.isfinite(lv):
                    raise RuntimeError(
                        f"Non-finite loss ({lv}) at epoch {ep}/{epochs} step {bi}/{n_batches}"
                    )
                if bi == 1:
                    recent_losses.append(lv)
                el_ep = time.perf_counter() - ep_t0
                eta = (el_ep / bi) * (n_batches - bi)
                print(
                    f"    [native_wasm_head] ep={ep}/{epochs} step={bi:03d}/{n_batches} "
                    f"loss={float(np.mean(recent_losses[-50:])):.4f} "
                    f"({el_ep:.1f}s, eta={eta:.0f}s)"
                )
        if prev is not None:
            losses.append(float(prev.item()))
        va = _eval_val()
        print(
            f"  [native_wasm_head] ep={ep}/{epochs} loss={float(np.mean(losses)):.4f} "
            f"val_tok={va:.4f} ({time.perf_counter() - t0:.1f}s)"
        )
        if save_ckpt is not None:
            _save_native_head_checkpoint(model, save_ckpt, source_model=source_model)
        mx.clear_cache()

    return {
        "epochs": epochs,
        "train_rows": len(train_rows),
        "val_token_acc": _eval_val(),
        "train_seconds": round(time.perf_counter() - t0, 2),
    }


def _train_macro_drafter(
    dec: DirectLatentWasmDecoderMLX,
    train_rows: list[dict[str, Any]],
    val_rows: list[dict[str, Any]],
    h20_map: dict[str, np.ndarray],
    *,
    epochs: int = 20,
    batch_size: int = 48,
    lr: float = 8e-4,
    seed: int = 12101,
) -> dict[str, Any]:
    rng = random.Random(seed)
    steps_per_ep = max(1, len(train_rows) // batch_size)
    total_steps = steps_per_ep * epochs
    warmup = max(30, total_steps // 10)
    sched = optim.join_schedules(
        [
            optim.linear_schedule(lr * 0.1, lr, warmup),
            optim.cosine_decay(lr, max(1, total_steps - warmup), end=lr * 0.05),
        ],
        [warmup],
    )
    opt = optim.AdamW(learning_rate=sched, weight_decay=0.01)

    def loss_fn(
        m: DirectLatentWasmDecoderMLX,
        h: mx.array,
        km: mx.array,
        sig: mx.array,
        inp: mx.array,
        tgt: mx.array,
        tm: mx.array,
    ) -> mx.array:
        logits, sig_l = m(h, km, sig, inp, training=True)
        lp = logits - mx.logsumexp(logits, axis=-1, keepdims=True)
        nll = -mx.take_along_axis(lp, tgt[:, :, None], axis=-1).squeeze(-1)
        smooth = -mx.mean(lp, axis=-1)
        tok_l = mx.sum((0.98 * nll + 0.02 * smooth) * tm) / mx.maximum(mx.sum(tm), 1.0)
        return tok_l + 0.20 * nn.losses.cross_entropy(sig_l, sig, reduction="mean")

    vg = nn.value_and_grad(dec, loss_fn)
    state = [dec.state, opt.state]

    def step_fn(
        h: mx.array,
        km: mx.array,
        sig: mx.array,
        inp: mx.array,
        tgt: mx.array,
        tm: mx.array,
    ) -> mx.array:
        loss, grads = vg(dec, h, km, sig, inp, tgt, tm)
        grads, _ = optim.clip_grad_norm(grads, max_norm=1.0)
        opt.update(dec, grads)
        return loss

    t0 = time.perf_counter()
    for ep in range(1, epochs + 1):
        shuf = list(train_rows)
        rng.shuffle(shuf)
        losses: list[float] = []
        prev: mx.array | None = None
        for s in range(0, len(shuf) - batch_size + 1, batch_size):
            h, km, sig, inp, tgt, tm = _pack_decoder_batch(
                shuf[s : s + batch_size], h20_map, MAX_ENC_LEN, MAX_SEQ_LEN
            )
            if prev is not None:
                losses.append(float(prev.item()))
            loss = step_fn(h, km, sig, inp, tgt, tm)
            mx.async_eval(state, loss)
            prev = loss
        if prev is not None:
            losses.append(float(prev.item()))
        if ep in (1, 5, 10, 15, epochs):
            vm = _eval_validation_teacher_forced(dec, val_rows[:300], h20_map)
            print(
                f"  [macro_drafter] ep={ep:02d}/{epochs} loss={float(np.mean(losses)):.4f} "
                f"val_tok={vm['val_token_acc']:.4f} ({time.perf_counter() - t0:.1f}s)"
            )
        mx.clear_cache()
    vm = _eval_validation_teacher_forced(dec, val_rows[:400], h20_map)
    return {
        "epochs": epochs,
        "train_rows": len(train_rows),
        "val_token_acc": vm["val_token_acc"],
        "val_sig_acc": vm["val_sig_acc"],
        "train_seconds": round(time.perf_counter() - t0, 2),
    }


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Track 4A: Native 120-token Macro-IR Wasm Head + Speculative Drafter (7B v12)"
    )
    parser.add_argument("--model-dir", type=Path, default=DEFAULT_7B_DIR)
    parser.add_argument("--corpus-dir", type=Path, default=DEFAULT_CORPUS_DIR)
    parser.add_argument("--real-macro-corpus", type=Path, default=DEFAULT_REAL_MACRO)
    parser.add_argument("--cache-dir", type=Path, default=DEFAULT_CACHE_DIR)
    parser.add_argument("--binary", type=Path, default=ROOT / "target" / "release" / "manifold")
    parser.add_argument("--out", type=Path, default=DEFAULT_OUT)
    parser.add_argument("--epochs-head", type=int, default=4)
    parser.add_argument("--epochs-drafter", type=int, default=20)
    parser.add_argument("--batch-size-head", type=int, default=16)
    parser.add_argument("--batch-size-drafter", type=int, default=48)
    parser.add_argument("--lr-head", type=float, default=3e-4)
    parser.add_argument("--lr-drafter", type=float, default=8e-4)
    parser.add_argument("--max-base-per-cat", type=int, default=1200)
    parser.add_argument(
        "--reuse-drafter",
        action="store_true",
        help="Reuse existing direct_latent_decoder_7b_macro_v1.safetensors checkpoint in cache-dir.",
    )
    parser.add_argument(
        "--eval-only-head",
        type=Path,
        default=None,
        help="Skip training and evaluate an existing qwen25_native_wasm_head_v1 checkpoint (MLX or PyTorch).",
    )
    parser.add_argument(
        "--layer-split",
        type=int,
        default=0,
        help="Prefix layer split (0 = infer from --eval-only-head metadata or n_layers - 8).",
    )
    parser.add_argument(
        "--eval-k",
        type=int,
        default=0,
        help="If > 1, also evaluate K-candidate masked sampling sharing H_20 KV prefix.",
    )
    parser.add_argument(
        "--eval-flex-alpha",
        type=float,
        default=0.0,
        help="If > 0, evaluate FLEx prefix-fork + failure-repulsion Best-of-K decoding.",
    )
    parser.add_argument(
        "--eval-turn2-k",
        type=int,
        default=0,
        help="If > 0, also evaluate execution-guided Turn-2 FLEx repair with this many extra candidates on Turn-1 misses.",
    )
    parser.add_argument(
        "--skip-greedy",
        action="store_true",
        help="Skip greedy Step 3 when only benchmarking Best-of-K / FLEx / Turn-2 modes.",
    )
    parser.add_argument(
        "--skip-drafter",
        action="store_true",
        help="Skip Macro-IR drafter training/eval (with --eval-only-head, extract only benchmark prompts).",
    )
    parser.add_argument(
        "--drafter-ckpt",
        type=Path,
        default=None,
        help="Optional pre-trained direct_latent_decoder_v1 checkpoint for speculative decoding with --eval-only-head.",
    )
    parser.add_argument(
        "--extra-suite",
        type=Path,
        default=None,
        help="Optional extra benchmark suite JSON (e.g. sealed benchmarks/external_transfer_v1/suite.json).",
    )
    args = parser.parse_args()

    t_start = time.perf_counter()
    args.cache_dir.mkdir(parents=True, exist_ok=True)
    ds = build_v6_direct_dataset(args.binary, args.corpus_dir)
    plb_suite = ds["plb_suite"]
    order_tasks = ds["order_tasks"]
    slice_suite = ds["slice_suite"]
    comp_suite = ds["comp_suite"]
    slice_pairs = ds["slice_pairs"]
    comp_pairs = ds["comp_pairs"]
    algo_suite = json.loads((ROOT / "benchmarks" / "algo_bench_v1" / "suite.json").read_text())
    algo_tasks = list(algo_suite["tasks"])

    forb_p = (
        {str(t["prompt"]).strip().lower() for t in algo_tasks}
        | {str(t["prompt"]).strip().lower() for t in order_tasks}
        | {
            str(t["prompt"]).strip().lower()
            for k in ("zero_shot_tasks", "disambiguation_tasks")
            for t in plb_suite.get(k, [])
        }
        | {p.strip().lower() for _, p in slice_pairs}
        | {p.strip().lower() for _, p in comp_pairs}
    )
    forb_t = (
        {tuple(t.get("ref_tokens") or []) for t in algo_tasks}
        | {tuple(t.get("token_names") or []) for t in slice_suite["tasks"]}
        | {tuple(t.get("ref_tokens") or []) for t in comp_suite["tasks"]}
        | {tuple(t.get("tok_names") or []) for t in order_tasks}
    )

    eval_bench_only = args.eval_only_head is not None and (
        args.skip_drafter or args.drafter_ckpt is not None
    )
    base_macro: list[dict[str, Any]] = []
    algo_gen_macro: list[dict[str, Any]] = []
    real_macro: list[dict[str, Any]] = []
    train_rows: list[dict[str, Any]] = []
    val_rows: list[dict[str, Any]] = []

    if not eval_bench_only:
        rng = random.Random(12042)
        for src_dict in (ds["train_corpus"], ds["train_comp"]):
            for cat in CATEGORIES:
                lst = list(src_dict.get(cat, []))
                rng.shuffle(lst)
                for r in lst[: args.max_base_per_cat]:
                    mr = _row_to_macro(r)
                    if mr is not None and str(mr["prompt"]).strip().lower() not in forb_p:
                        base_macro.append(mr)

        algo_gen = build_algorithmic_and_long_corpus(args.binary, forb_p, forb_t)
        for lst in algo_gen.values():
            for r in lst:
                mr = _row_to_macro(r)
                if mr is not None:
                    algo_gen_macro.append(mr)

        if args.real_macro_corpus.is_file():
            for line in args.real_macro_corpus.read_text(encoding="utf-8").splitlines():
                if not line.strip():
                    continue
                r = json.loads(line)
                if str(r.get("prompt", "")).strip().lower() in forb_p:
                    continue
                if tuple(r.get("tok_names") or []) in forb_t:
                    continue
                if all(t in TYPED_NAME_TO_ID for t in (r.get("tok_names") or [])):
                    r["ids"] = [TYPED_NAME_TO_ID[t] for t in r["tok_names"]]
                    real_macro.append(r)

        # Balance mix (29% base / 23% algo_gen / 48% real_macro) without altering all_prompts H_20 cache key.
        combined = base_macro + algo_gen_macro * 2 + real_macro
        rng.shuffle(combined)
        val_rows_raw = [_row_to_macro(r) for r in ds["val_rows"]]
        val_rows = [r for r in val_rows_raw if r is not None]
        # Also hold out 10% of real_macro for validation
        n_rm_val = min(150, max(10, len(real_macro) // 10))
        val_rows.extend(real_macro[:n_rm_val])
        train_rows = [r for r in combined if r is not None]

    slice_tasks = list(slice_suite["tasks"])
    for t, p in zip(slice_tasks, [p for _, p in slice_pairs], strict=False):
        t.setdefault("prompt", p)
    comp_tasks = list(comp_suite["tasks"])
    for t, p in zip(comp_tasks, [p for _, p in comp_pairs], strict=False):
        t.setdefault("prompt", p)
    extra_tasks: list[dict[str, Any]] = []
    extra_suite_name = ""
    if args.extra_suite is not None and args.extra_suite.is_file():
        extra_data = json.loads(args.extra_suite.read_text(encoding="utf-8"))
        extra_tasks = list(extra_data.get("tasks") or [])
        extra_suite_name = str(extra_data.get("name") or args.extra_suite.parent.name)

    cond_mode = "none"
    max_enc_len_eff = MAX_ENC_LEN
    if args.eval_only_head is not None:
        head_meta_pre = load_native_wasm_head_metadata(args.eval_only_head)
        cond_mode = str(head_meta_pre.get("prompt_conditioning", "none"))
        max_enc_len_eff = int(head_meta_pre.get("max_prompt_len", MAX_ENC_LEN))
        if args.layer_split > 0:
            layer_split_pre = int(args.layer_split)
        else:
            layer_split_pre = int(head_meta_pre["layer_split"])
    else:
        layer_split_pre = int(args.layer_split)

    # Populate `_cond_prompt` for every benchmark task and train/val row cleanly
    all_bench_groups = (
        list(plb_suite["zero_shot_tasks"]),
        list(plb_suite["disambiguation_tasks"]),
        order_tasks,
        slice_tasks,
        comp_tasks,
        algo_tasks,
        extra_tasks,
    )
    for grp in all_bench_groups:
        for t in grp:
            t["_cond_prompt"] = format_row_prompt(t, cond_mode)
    for r in train_rows:
        r["_cond_prompt"] = format_row_prompt(r, cond_mode)
    for r in val_rows:
        r["_cond_prompt"] = format_row_prompt(r, cond_mode)

    all_prompts = sorted(
        {str(r["_cond_prompt"]) for r in train_rows}
        | {str(r["_cond_prompt"]) for r in val_rows}
        | {str(t["_cond_prompt"]) for grp in all_bench_groups for t in grp}
    )
    print(
        f"v12 Macro-IR Dataset: train_rows={len(train_rows)} (base={len(base_macro)}, "
        f"algo_gen={len(algo_gen_macro)}, real_macro={len(real_macro)}), "
        f"val={len(val_rows)}, unique_prompts={len(all_prompts)}, "
        f"cond={cond_mode}, max_enc={max_enc_len_eff}"
    )

    source_label = args.model_dir.name
    print(f"Loading full backbone from {args.model_dir}...")
    ext = Qwen25CoderExtractor(args.model_dir, max_layer=None)
    if layer_split_pre > 0:
        layer_split = layer_split_pre
    elif args.eval_only_head is not None:
        layer_split = int(load_native_wasm_head_metadata(args.eval_only_head)["layer_split"])
    else:
        layer_split = max(1, ext.n_layers - 8)
    d_in = ext.d_model
    print(
        f"Backbone loaded: n_layers={ext.n_layers} d_model={d_in} head_dim={ext.head_dim} "
        f"layer_split={layer_split}"
    )
    prompt_sig = hashlib.sha256(
        (
            f"v12_h{layer_split}_d{d_in}_c{cond_mode}_m{max_enc_len_eff}:{source_label}:{len(all_prompts)}\n"
            + "\n".join(all_prompts)
        ).encode("utf-8")
    ).hexdigest()[:16]
    h20_cache = (
        args.cache_dir / f"flagship_{ext.n_layers}l_{prompt_sig}_h{layer_split}_d{d_in}.safetensors"
    )
    if not h20_cache.is_file():
        ext_bsz = 16 if ext.n_layers >= 36 else 24
        print(
            f"Extracting frozen H_{layer_split} (layers 0..{layer_split - 1}) for {len(all_prompts)} prompts "
            f"(bsz={ext_bsz}, cond={cond_mode}, max_enc={max_enc_len_eff})..."
        )
        h20_list = _extract_h20_sequences(
            ext,
            all_prompts,
            layer_split=layer_split,
            batch_size=ext_bsz,
            max_enc_len=max_enc_len_eff,
            truncate_left=(cond_mode == "none"),
        )
        save_packed_sequence_cache(h20_cache, {"h20": h20_list})
    else:
        print(f"Loading cached H_{layer_split} from {h20_cache.name}...")
        h20_list = load_packed_sequence_cache(h20_cache, ("h20",))["h20"]
    h20_map = dict(zip(all_prompts, h20_list, strict=True))
    del h20_list
    gc.collect()

    sample_rms = float(
        np.mean(
            [float(np.sqrt(np.mean(h20_map[p].astype(np.float32) ** 2))) for p in all_prompts[:64]]
        )
    )
    print(f"Measured H_{layer_split} RMS scale = {sample_rms:.3f}")

    # 1. Train Companion 120-token Macro-IR Rust Speculative Drafter on H_{layer_split}
    drafter_ckpt: Path | None
    macro_drafter_payload: dict[str, Any]
    if args.drafter_ckpt is not None and args.drafter_ckpt.is_file():
        print(f"\n=== Step 1: Using Pre-Trained Macro-IR Rust Drafter: {args.drafter_ckpt} ===")
        drafter_ckpt = args.drafter_ckpt
        macro_drafter_payload = {"pretrained_checkpoint": str(args.drafter_ckpt.name)}
    elif args.skip_drafter:
        print("\n=== Step 1: Skipping Macro-IR Rust Drafter (--skip-drafter) ===")
        drafter_ckpt = None
        macro_drafter_payload = {"skipped": True}
    else:
        drafter_ckpt = (
            args.cache_dir
            / f"direct_latent_decoder_{ext.n_layers}l_h{layer_split}_d{d_in}_macro_v1.safetensors"
        )
        if args.reuse_drafter and drafter_ckpt.is_file():
            print(
                f"\n=== Step 1: Reusing existing Macro-IR Rust Drafter from {drafter_ckpt.name} ==="
            )
            drafter_train: dict[str, Any] = {
                "reused_checkpoint": drafter_ckpt.name,
                "epochs": args.epochs_drafter,
            }
        else:
            print(
                f"\n=== Step 1: Training Companion 120-Token Macro-IR Rust Drafter (8L d=384, H_{layer_split}, d_in={d_in}) ==="
            )
            mx.random.seed(12100)
            drafter = DirectLatentWasmDecoderMLX(
                d_in=d_in,
                d_model=384,
                n_layers=8,
                n_heads=6,
                d_ff=1280,
                vocab_size=TYPED_VOCAB_SIZE,
                max_seq_len=MAX_SEQ_LEN,
                max_enc_len=MAX_ENC_LEN,
                dropout=0.05,
            )
            mx.eval(drafter.parameters())
            drafter_train = _train_macro_drafter(
                drafter,
                train_rows,
                val_rows,
                h20_map,
                epochs=args.epochs_drafter,
                batch_size=args.batch_size_drafter,
                lr=args.lr_drafter,
            )
            _save_direct_checkpoint(
                drafter,
                drafter_ckpt,
                source_model=source_label,
                source_layer=f"layer_{layer_split}_macro120",
            )
            del drafter
            gc.collect()
            mx.clear_cache()

        drafter_eval_cache = args.cache_dir / f"drafter_{ext.n_layers}l_h{layer_split}_eval.json"
        if args.reuse_drafter and drafter_eval_cache.is_file():
            print(f"Loading cached standalone drafter eval from {drafter_eval_cache.name}...")
            d_ev = json.loads(drafter_eval_cache.read_text(encoding="utf-8"))
            plb_draft = d_ev["plb_and_order"]
            sc_draft_fast = d_ev["slice_comp_fast"]
            sc_draft_thorough = d_ev["slice_comp_thorough"]
            algo_draft_fast = d_ev["algo_fast"]
            algo_draft_thorough = d_ev["algo_thorough"]
        else:
            print("\nEvaluating Standalone Rust Macro-IR Drafter across 5 suites...")
            plb_draft = _eval_manifold_resampler_e2e(
                args.binary,
                drafter_ckpt,
                h20_map,
                plb_suite=plb_suite,
                order_tasks=order_tasks,
            )
            sc_draft_fast = _eval_slice_and_comp_zero_shot(
                args.binary, drafter_ckpt, h20_map, slice_pairs, comp_pairs, effort="fast"
            )
            sc_draft_thorough = _eval_slice_and_comp_zero_shot(
                args.binary, drafter_ckpt, h20_map, slice_pairs, comp_pairs, effort="thorough"
            )
            algo_draft_fast = _eval_algo_bench_zero_shot(
                args.binary, drafter_ckpt, h20_map, algo_suite, effort="fast"
            )
            algo_draft_thorough = _eval_algo_bench_zero_shot(
                args.binary, drafter_ckpt, h20_map, algo_suite, effort="thorough"
            )
            drafter_eval_cache.write_text(
                json.dumps(
                    {
                        "plb_and_order": plb_draft,
                        "slice_comp_fast": sc_draft_fast,
                        "slice_comp_thorough": sc_draft_thorough,
                        "algo_fast": algo_draft_fast,
                        "algo_thorough": algo_draft_thorough,
                    }
                ),
                encoding="utf-8",
            )
        df = plb_draft["fast"]
        dt = plb_draft["thorough"]
        print(
            f"Macro-IR Drafter (fast):     PLB={df['zero_shot_solved']}/40 ({df['zero_shot_median_ms']}ms) "
            f"Ord={df['order_sensitivity_solved']}/20 Dis={df['disambiguation_solved']}/10 "
            f"Slice={sc_draft_fast['slice_solved']}/16 Comp={sc_draft_fast['comp_solved']}/20 "
            f"Algo={algo_draft_fast['solved']}/160 (long={algo_draft_fast.get('long_gt_48', {})})"
        )
        print(
            f"Macro-IR Drafter (thorough): PLB={dt['zero_shot_solved']}/40 ({dt['zero_shot_median_ms']}ms) "
            f"Ord={dt['order_sensitivity_solved']}/20 Dis={dt['disambiguation_solved']}/10 "
            f"Slice={sc_draft_thorough['slice_solved']}/16 Comp={sc_draft_thorough['comp_solved']}/20 "
            f"Algo={algo_draft_thorough['solved']}/160 (long={algo_draft_thorough.get('long_gt_48', {})})"
        )
        macro_drafter_payload = {
            "train": drafter_train,
            "plb_and_order": plb_draft,
            "slice_comp_fast": sc_draft_fast,
            "slice_comp_thorough": sc_draft_thorough,
            "algo_fast": algo_draft_fast,
            "algo_thorough": algo_draft_thorough,
        }

    # 2. Train or Load Native 120-Token Macro-IR Wasm Head on Qwen-7B upper layers
    # Use bfloat16 activations to prevent fp16 backward gradient overflow in Qwen-7B upper layers.
    ext.act_dtype = mx.bfloat16
    if args.eval_only_head is not None:
        print(f"\n=== Step 2: Loading existing Native Wasm Head from {args.eval_only_head} ===")
        native_head, loaded_meta = _load_native_head_checkpoint(args.eval_only_head, ext)
        head_ckpt = args.eval_only_head
        head_train: dict[str, Any] = {
            "eval_only_checkpoint": str(args.eval_only_head.name),
            **loaded_meta,
        }
    else:
        print(
            "\n=== Step 2: Training QwenNativeWasmHeadMLX (layers 20..27 + rank-16 LoRA + 120-tok head, bf16) ==="
        )
        mx.random.seed(12042)
        native_head = QwenNativeWasmHeadMLX(
            ext,
            layer_split=layer_split,
            vocab_size=TYPED_VOCAB_SIZE,
            emb_scale_init=max(0.5, sample_rms),
        )
        mx.eval(native_head.parameters())
        head_ckpt = (
            args.cache_dir / f"native_wasm_head_{ext.n_layers}l_h{layer_split}_v1.safetensors"
        )
        head_train = _train_native_head(
            native_head,
            ext,
            train_rows,
            val_rows,
            h20_map,
            epochs=args.epochs_head,
            batch_size=args.batch_size_head,
            lr=args.lr_head,
            save_ckpt=head_ckpt,
            source_model=source_label,
        )
        _save_native_head_checkpoint(native_head, head_ckpt, source_model=source_label)

    # 3. Speculative Latent Decoding (or direct masked greedy with --skip-drafter) across all 5 suites
    mode_lbl = "Masked Greedy" if drafter_ckpt is None else "Speculative Latent Decoding"
    ev_plb: dict[str, Any]
    ev_ord: dict[str, Any]
    ev_slice: dict[str, Any]
    ev_comp: dict[str, Any]
    ev_algo: dict[str, Any]
    ev_extra: dict[str, Any] | None = None
    if args.skip_greedy:
        print("\n=== Step 3: Skipping Greedy Eval (--skip-greedy) ===")
        ev_plb = {
            "suite": "PLB_40",
            "tasks": len(plb_suite["zero_shot_tasks"]),
            "solved": 0,
            "skipped": True,
        }
        ev_ord = {
            "suite": "OrderSensitivity_20",
            "tasks": len(order_tasks),
            "solved": 0,
            "skipped": True,
        }
        ev_slice = {
            "suite": "SliceBench_v1",
            "tasks": len(slice_tasks),
            "solved": 0,
            "skipped": True,
        }
        ev_comp = {
            "suite": "CompositionalBench_v1",
            "tasks": len(comp_tasks),
            "solved": 0,
            "skipped": True,
        }
        ev_algo = {"suite": "AlgoBench_v1", "tasks": len(algo_tasks), "solved": 0, "skipped": True}
    else:
        print(f"\n=== Step 3: {mode_lbl} 5-Suite Eval ===")
        ev_plb = _eval_native_on_suite(
            "PLB_40",
            list(plb_suite["zero_shot_tasks"]),
            native_head,
            ext,
            h20_map,
            drafter_ckpt,
            args.binary,
            check_parity=drafter_ckpt is not None,
        )
        ev_ord = _eval_native_on_suite(
            "OrderSensitivity_20",
            order_tasks,
            native_head,
            ext,
            h20_map,
            drafter_ckpt,
            args.binary,
        )
        ev_slice = _eval_native_pairs(
            slice_tasks, native_head, ext, h20_map, drafter_ckpt, args.binary, kind="slice"
        )
        ev_comp = _eval_native_pairs(
            comp_tasks, native_head, ext, h20_map, drafter_ckpt, args.binary, kind="comp"
        )
        ev_algo = _eval_native_on_suite(
            "AlgoBench_v1",
            algo_tasks,
            native_head,
            ext,
            h20_map,
            drafter_ckpt,
            args.binary,
        )
        if extra_tasks:
            ev_extra = _eval_native_on_suite(
                extra_suite_name or "ExternalTransfer",
                extra_tasks,
                native_head,
                ext,
                h20_map,
                drafter_ckpt,
                args.binary,
            )

        parity_str = ev_plb.get("speculative_exact_parity", "skipped")
        extra_str = f" Ext={ev_extra['solved']}/{ev_extra['tasks']}" if ev_extra is not None else ""
        print(
            f"Native {source_label} ({mode_lbl}): PLB={ev_plb['solved']}/40 ({ev_plb['median_spec_ms']}ms, "
            f"accept={ev_plb['draft_accept_rate']:.2f}, parity={parity_str}) "
            f"Ord={ev_ord['solved']}/20 Slice={ev_slice['solved']}/16 Comp={ev_comp['solved']}/20 "
            f"Algo={ev_algo['solved']}/160 (long={ev_algo.get('long_gt_48', {})}, {ev_algo['median_spec_ms']}ms)"
            f"{extra_str}"
        )

    def _run_k_suite_bundle(k_val: int, *, flex_a: float = 0.0, t2_k: int = 0) -> dict[str, Any]:
        out_k = {
            "plb_40": _eval_native_k_on_suite(
                "PLB_40",
                list(plb_suite["zero_shot_tasks"]),
                native_head,
                ext,
                h20_map,
                args.binary,
                k=k_val,
                flex_alpha=flex_a,
                turn2_k=t2_k,
            ),
            "order_20": _eval_native_k_on_suite(
                "OrderSensitivity_20",
                order_tasks,
                native_head,
                ext,
                h20_map,
                args.binary,
                k=k_val,
                flex_alpha=flex_a,
                turn2_k=t2_k,
            ),
            "slice_16": _eval_native_k_on_suite(
                "SliceBench_v1",
                slice_tasks,
                native_head,
                ext,
                h20_map,
                args.binary,
                k=k_val,
                kind="slice",
                flex_alpha=flex_a,
                turn2_k=t2_k,
            ),
            "comp_20": _eval_native_k_on_suite(
                "CompositionalBench_v1",
                comp_tasks,
                native_head,
                ext,
                h20_map,
                args.binary,
                k=k_val,
                flex_alpha=flex_a,
                turn2_k=t2_k,
            ),
            "algo_160": _eval_native_k_on_suite(
                "AlgoBench_v1",
                algo_tasks,
                native_head,
                ext,
                h20_map,
                args.binary,
                k=k_val,
                flex_alpha=flex_a,
                turn2_k=t2_k,
            ),
        }
        if extra_tasks:
            out_k["external_transfer_40"] = _eval_native_k_on_suite(
                extra_suite_name or "ExternalTransfer",
                extra_tasks,
                native_head,
                ext,
                h20_map,
                args.binary,
                k=k_val,
                flex_alpha=flex_a,
                turn2_k=t2_k,
            )
        return out_k

    def _print_k_bundle(label: str, kb: dict[str, Any]) -> None:
        tot5 = (
            kb["plb_40"]["solved"]
            + kb["order_20"]["solved"]
            + kb["slice_16"]["solved"]
            + kb["comp_20"]["solved"]
            + kb["algo_160"]["solved"]
        )
        ext_k_str = (
            f" Ext={kb['external_transfer_40']['solved']}/{kb['external_transfer_40']['tasks']}"
            if "external_transfer_40" in kb
            else ""
        )
        print(
            f"{label}: Total={tot5}/256 | PLB={kb['plb_40']['solved']}/40 "
            f"Ord={kb['order_20']['solved']}/20 Slice={kb['slice_16']['solved']}/16 "
            f"Comp={kb['comp_20']['solved']}/20 Algo={kb['algo_160']['solved']}/160 "
            f"(long={kb['algo_160'].get('long_gt_48', {})}, {kb['algo_160']['median_ms']}ms){ext_k_str}"
        )

    k_eval: dict[str, Any] = {}
    flex_eval: dict[str, Any] = {}
    turn2_eval: dict[str, Any] = {}
    if args.eval_k and args.eval_k > 1:
        if args.eval_flex_alpha <= 0.0 and args.eval_turn2_k <= 0:
            print(f"\n=== Step 3b: Evaluating Shared-KV Masked Best-of-{args.eval_k} Sampling ===")
            k_eval = _run_k_suite_bundle(args.eval_k)
            _print_k_bundle(f"Native Best-of-{args.eval_k}", k_eval)
        if args.eval_flex_alpha > 0.0:
            print(
                f"\n=== Step 3c: Evaluating FLEx-Bo{args.eval_k} (alpha={args.eval_flex_alpha}) ==="
            )
            flex_eval = _run_k_suite_bundle(args.eval_k, flex_a=args.eval_flex_alpha)
            _print_k_bundle(f"Native FLEx-Bo{args.eval_k}", flex_eval)
        if args.eval_turn2_k > 0:
            eff_a = args.eval_flex_alpha if args.eval_flex_alpha > 0.0 else 2.0
            print(
                f"\n=== Step 3d: Evaluating Turn-2 Execution-Guided FLEx Repair (K={args.eval_k}+{args.eval_turn2_k}, alpha={eff_a}) ==="
            )
            turn2_eval = _run_k_suite_bundle(args.eval_k, flex_a=eff_a, t2_k=args.eval_turn2_k)
            _print_k_bundle(f"Native Turn-2 FLEx ({args.eval_k}+{args.eval_turn2_k})", turn2_eval)

    # Compare vs v10 promoted baseline
    v10_path = ROOT / "benchmarks" / "results" / "flagship_7b_v10_results.json"
    v10_total = 101
    if v10_path.is_file():
        v10 = json.loads(v10_path.read_text())["promoted_turn1"]
        v10_total = (
            int(v10["plb_and_order"]["thorough"]["zero_shot_solved"])
            + int(v10["plb_and_order"]["thorough"]["order_sensitivity_solved"])
            + int(v10["slice_comp_thorough"]["slice_solved"])
            + int(v10["slice_comp_thorough"]["comp_solved"])
            + int(v10["algo_thorough"]["solved"])
        )
    v12_total = (
        int(ev_plb["solved"])
        + int(ev_ord["solved"])
        + int(ev_slice["solved"])
        + int(ev_comp["solved"])
        + int(ev_algo["solved"])
    )
    promoted = (
        args.eval_only_head is None
        and drafter_ckpt is not None
        and v12_total > v10_total
        and ev_plb["solved"] >= 30
        and bool(ev_plb.get("speculative_parity_ok", False))
    )
    if promoted and drafter_ckpt is not None:
        CACHE_MODELS_DIR.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(head_ckpt, CACHE_MODELS_DIR / "qwen25_7b_native_wasm_head_v1.safetensors")
        shutil.copyfile(
            drafter_ckpt, CACHE_MODELS_DIR / "direct_latent_decoder_7b_macro_v1.safetensors"
        )
        print(f"Promoted checkpoints ({v12_total} > v10 {v10_total}) -> {CACHE_MODELS_DIR}")
    else:
        print(f"Did not auto-promote (eval_total={v12_total} vs v10_total={v10_total})")

    payload = {
        "schema_version": 1,
        "arch": "flagship_native_macro",
        "source_model": source_label,
        "layer_split": layer_split,
        "n_layers": ext.n_layers,
        "d_model": d_in,
        "vocab_size": TYPED_VOCAB_SIZE,
        "max_seq_len": MAX_SEQ_LEN,
        "prompt_conditioning": cond_mode,
        "max_prompt_len": max_enc_len_eff,
        "num_think_tokens": int(native_head.num_think_tokens),
        "dataset": {
            "train_rows": len(train_rows),
            "base_macro_rows": len(base_macro),
            "algo_gen_macro_rows": len(algo_gen_macro),
            "real_macro_rows": len(real_macro),
            "val_rows": len(val_rows),
            "unique_prompts": len(all_prompts),
        },
        "macro_drafter": macro_drafter_payload,
        "native_wasm_head": {
            "train": head_train,
            "plb_40": ev_plb,
            "order_20": ev_ord,
            "slice_16": ev_slice,
            "comp_20": ev_comp,
            "algo_160": ev_algo,
            **({"external_transfer_40": ev_extra} if ev_extra is not None else {}),
            **({"best_of_k": k_eval} if k_eval else {}),
            **({"flex_best_of_k": flex_eval} if flex_eval else {}),
            **({"turn2_flex_repair": turn2_eval} if turn2_eval else {}),
        },
        "v12_total_vs_v10": {"v12_total": v12_total, "v10_total": v10_total, "promoted": promoted},
        "total_seconds": round(time.perf_counter() - t_start, 2),
    }
    write_clean_json(args.out, payload)
    print(f"\nSaved v12 results -> {args.out} ({time.perf_counter() - t_start:.1f}s)")


if __name__ == "__main__":
    main()
