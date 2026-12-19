#!/usr/bin/env python3
"""Train contextual mid/final-layer LLM residual-stream -> typed Wasm latent adapters.

Runs full causal attention on quantized `Qwen2.5-Coder` models using native MLX Metal kernels
and compares representations across early, mid-layer, and final residual states.
  - `layer_0_mean`:  mean-pooled Layer-0 token embeddings (context-free baseline)
  - `layer_12_last`: mid-network contextual residual stream at the final prompt token
  - `layer_24_last`: final post-RMSNorm residual stream at the final prompt token

Includes:
  1. Forward-pass faithfulness sanity check (`"def add(a, b):\\n    return "` -> `"a"` + GQA/RoPE).
  2. 10-pair Operand-Order & Negation Sensitivity probe (order-swapped & sign/shift minimal pairs).
  3. Apples-to-apples Layer 0 vs Layer 12 vs Layer 24 adapter ablation + scrambled negative control.
  4. Offline self-contained parity fixture export (`< 1e-3` Rust `LatentProjector` CPU parity).
"""

from __future__ import annotations

import argparse
import gc
import json
import math
import random
import re
import time
from pathlib import Path
from typing import Any

import mlx.core as mx
import mlx.nn as nn
import mlx.optimizers as optim
import numpy as np

ROOT = Path(__file__).resolve().parent.parent
import sys  # noqa: E402

if str(ROOT / "mlx") not in sys.path:
    sys.path.insert(0, str(ROOT / "mlx"))
if str(ROOT / "sdk" / "python") not in sys.path:
    sys.path.insert(0, str(ROOT / "sdk" / "python"))

from eval_typed_v1 import _check_hidden_cases  # noqa: E402
from model import _flatten_params  # noqa: E402
from quantize_f16 import quantize_file_hybrid_f16  # noqa: E402
from train_latent_bridge import (  # noqa: E402
    BRIDGE_NUM_PARTS,
    LatentProjectorMLX,
    _load_exclusion_sets,
    _load_training_pools,
    _multi_pos_infonce,
    _rows_from_prompt_latent_bench,
    verbalize_program,
)
from train_typed_v2 import (  # noqa: E402
    CAT_TO_SIG,
    CATEGORIES,
    MAX_TYPED_SIGS,
    TYPED_BOS_ID,
    TYPED_NAME_TO_ID,
    TYPED_PAD_ID,
    _canonical_behavior_digest,
    encode_typed_pairs_v2_np,
    load_typed_models,
)
from vc_mlx import Z_DIM, save_safetensors, update_model_manifest  # noqa: E402
from vectorcompiler import ManifoldClient, ManifoldError  # noqa: E402
from vectorcompiler.mlx_runtime import load_safetensors_selective  # noqa: E402

ADAPTER_ARCH = "llm_latent_adapter_v1"
CONTEXTUAL_D_HID = 384
QWEN25_DIR_DEFAULT = Path("/tmp/vc-qwen25-coder")
LAYER_KEYS = (
    "layer_0_mean",
    "layer_12_last",
    "layer_12_mean",
    "layer_12_mean_last",
    "layer_0_12_mean_last",
)
LAYER_DIMS: dict[str, int] = {
    "layer_0_mean": 896,
    "layer_12_last": 896,
    "layer_12_mean": 896,
    "layer_12_mean_last": 1792,
    "layer_0_12_mean_last": 2688,
}


def _pooling_name(layer_key: str) -> str:
    return {
        "layer_0_mean": "mean_token_embd",
        "layer_12_last": "last_token_residual",
        "layer_12_mean": "mean_layer12_residual",
        "layer_12_mean_last": "rms_concat_layer12_mean_last",
        "layer_0_12_mean_last": "rms_concat_layer0_layer12_mean_last",
    }[layer_key]


def _rms_norm_mx(x: mx.array) -> mx.array:
    return x / mx.sqrt(mx.mean(x * x, axis=-1, keepdims=True) + 1e-6)


_QWEN2_PRETOK_RE = re.compile(
    r"(?i:'s|'t|'re|'ve|'m|'ll|'d)|[^\r\n\p{L}\p{N}]?\p{L}+|\p{N}| ?[^\s\p{L}\p{N}]+[\r\n]*|\s*[\r\n]+|\s+(?!\S)|\s+"
    if False
    else r"(?:'[sStTdDmM]|'[rR][eE]|'[vV][eE]|'[lL][lL]| ?[A-Za-z]+|[0-9]| ?[^\sA-Za-z0-9]+[\r\n]*|\s*[\r\n]+|\s+)"
)


def _bytes_to_unicode() -> dict[int, str]:
    bs = (
        list(range(ord("!"), ord("~") + 1))
        + list(range(ord("\xa1"), ord("\xac") + 1))
        + list(range(ord("\xae"), ord("\xff") + 1))
    )
    cs = bs[:]
    n = 0
    for b in range(256):
        if b not in bs:
            bs.append(b)
            cs.append(256 + n)
            n += 1
    return dict(zip(bs, [chr(c) for c in cs], strict=True))


class ByteLevelBPE:
    """Zero-dependency ByteLevel BPE matching HuggingFace `tokenizer.json`."""

    def __init__(self, tok_path: Path) -> None:
        tok_json = json.loads(tok_path.read_text(encoding="utf-8"))
        self.vocab: dict[str, int] = dict(tok_json["model"]["vocab"])
        self.added: dict[str, int] = {
            str(entry["content"]): int(entry["id"]) for entry in tok_json.get("added_tokens", [])
        }
        self.id_to_piece: dict[int, str] = {v: k for k, v in self.vocab.items()}
        for tok, tid in self.added.items():
            self.id_to_piece[tid] = tok
        self.b2u = _bytes_to_unicode()
        self.u2b = {v: k for k, v in self.b2u.items()}
        self.bpe_ranks: dict[tuple[str, str], int] = {
            (tuple(m.split()) if isinstance(m, str) else (str(m[0]), str(m[1]))): idx  # type: ignore[misc]
            for idx, m in enumerate(tok_json["model"]["merges"])
        }
        self._cache: dict[str, tuple[str, ...]] = {}
        self.pad_id = self.added.get("<|endoftext|>", 151643)

    def _bpe(self, token_str: str) -> tuple[str, ...]:
        cached = self._cache.get(token_str)
        if cached is not None:
            return cached
        word = tuple(token_str)
        if len(word) <= 1:
            self._cache[token_str] = word
            return word
        while len(word) > 1:
            pairs = {(word[i], word[i + 1]) for i in range(len(word) - 1)}
            best = min(pairs, key=lambda p: self.bpe_ranks.get(p, 10**12), default=None)
            if best is None or best not in self.bpe_ranks:
                break
            a, b = best
            new_word: list[str] = []
            i = 0
            while i < len(word):
                if i < len(word) - 1 and word[i] == a and word[i + 1] == b:
                    new_word.append(a + b)
                    i += 2
                else:
                    new_word.append(word[i])
                    i += 1
            word = tuple(new_word)
        self._cache[token_str] = word
        return word

    def encode(self, text: str) -> list[int]:
        ids: list[int] = []
        for seg in _QWEN2_PRETOK_RE.findall(text):
            u = "".join(self.b2u[b] for b in seg.encode("utf-8"))
            for piece in self._bpe(u):
                tid = self.vocab.get(piece)
                if tid is not None:
                    ids.append(tid)
                else:
                    for ch in piece:
                        ctid = self.vocab.get(ch)
                        if ctid is not None:
                            ids.append(ctid)
        if not ids:
            ids.append(self.vocab.get("!", 0))
        return ids

    def decode_token(self, tid: int) -> str:
        piece = self.id_to_piece.get(tid, f"<{tid}>")
        try:
            raw = bytes(self.u2b[c] for c in piece if c in self.u2b)
            return raw.decode("utf-8", errors="replace") if raw else piece
        except Exception:
            return piece


class Qwen25CoderExtractor:
    """Pure-MLX 4-bit `Qwen2.5-Coder-0.5B-Instruct` forward residual-stream extractor."""

    def __init__(
        self,
        model_dir: Path = QWEN25_DIR_DEFAULT,
        *,
        max_layer: int | None = None,
    ) -> None:
        self.model_dir = model_dir
        cfg_path = model_dir / "config.json"
        weights_path = model_dir / "model.safetensors"
        weights_index = model_dir / "model.safetensors.index.json"
        tok_path = model_dir / "tokenizer.json"
        for p in (cfg_path, tok_path):
            if not p.is_file():
                raise FileNotFoundError(f"Missing model file: {p}")
        if not weights_path.is_file() and not weights_index.is_file():
            raise FileNotFoundError(f"Missing model file: {weights_path}")

        self.cfg = json.loads(cfg_path.read_text(encoding="utf-8"))
        qcfg = self.cfg.get("quantization", {"group_size": 64, "bits": 4})
        self.group_size = int(qcfg.get("group_size", 64))
        self.bits = int(qcfg.get("bits", 4))
        self.d_model = int(self.cfg["hidden_size"])
        self.n_layers = int(self.cfg["num_hidden_layers"])
        self.n_heads = int(self.cfg["num_attention_heads"])
        self.n_kv_heads = int(self.cfg["num_key_value_heads"])
        self.head_dim = int(self.cfg.get("head_dim", self.d_model // self.n_heads))
        self.n_rep = self.n_heads // self.n_kv_heads
        self.rms_eps = float(self.cfg["rms_norm_eps"])
        self.rope_theta = float(self.cfg["rope_theta"])
        self.scale = 1.0 / math.sqrt(float(self.head_dim))
        self._max_layer = max_layer

        self.tok = ByteLevelBPE(tok_path)
        if max_layer is not None:

            def _keep_mid_key(key: str) -> bool:
                if key.startswith("model.embed_tokens."):
                    return True
                if key.startswith("model.layers."):
                    rest = key[len("model.layers.") :]
                    dot = rest.find(".")
                    if dot > 0 and rest[:dot].isdigit():
                        return int(rest[:dot]) < max_layer
                return False

            self.weights = load_safetensors_selective(model_dir, keep_predicate=_keep_mid_key)
        else:
            self.weights = load_safetensors_selective(model_dir)
        self.rope = nn.RoPE(self.head_dim, traditional=False, base=self.rope_theta)
        ref_t = self.weights.get("model.embed_tokens.scales")
        if ref_t is None:
            ref_t = self.weights.get("model.layers.0.input_layernorm.weight")
        if ref_t is None:
            ref_t = self.weights["model.embed_tokens.weight"]
        self.act_dtype = mx.bfloat16 if ref_t.dtype == mx.bfloat16 else mx.float16
        self._embed_quantized = (
            "model.embed_tokens.scales" in self.weights
            and "model.embed_tokens.biases" in self.weights
        )

    def ensure_full_weights(self) -> None:
        """Load remaining transformer layers (`>= max_layer`) and `model.norm` on demand."""
        if self._max_layer is None:
            return
        loaded = load_safetensors_selective(
            self.model_dir,
            keep_predicate=lambda k: k not in self.weights,
        )
        self.weights.update(loaded)
        self._max_layer = None

    def drop_upper_layers(self, max_layer: int) -> None:
        """Drop upper layers (`>= max_layer`), `model.norm`, and `lm_head` to reclaim GPU RAM."""
        drop_keys: list[str] = []
        for k in self.weights:
            if k.startswith(("model.norm.", "lm_head.")):
                drop_keys.append(k)
            elif k.startswith("model.layers."):
                rest = k[len("model.layers.") :]
                dot = rest.find(".")
                if dot > 0 and rest[:dot].isdigit() and int(rest[:dot]) >= max_layer:
                    drop_keys.append(k)
        for k in drop_keys:
            del self.weights[k]
        self._max_layer = max_layer
        gc.collect()
        mx.clear_cache()

    def lm_head_logits(self, h_last: mx.array) -> mx.array:
        """Project final RMSNorm hidden states using `lm_head` or tied `model.embed_tokens`."""
        prefix = "lm_head" if "lm_head.weight" in self.weights else "model.embed_tokens"
        h_in = h_last.astype(self.act_dtype)
        if f"{prefix}.scales" in self.weights and f"{prefix}.biases" in self.weights:
            return mx.quantized_matmul(
                h_in,
                self.weights[f"{prefix}.weight"],
                self.weights[f"{prefix}.scales"],
                self.weights[f"{prefix}.biases"],
                transpose=True,
                group_size=self.group_size,
                bits=self.bits,
            )
        return h_in @ self.weights[f"{prefix}.weight"].astype(self.act_dtype).T

    def _qlinear(self, x: mx.array, prefix: str, *, with_bias: bool = False) -> mx.array:
        w = self.weights[f"{prefix}.weight"]
        s = self.weights[f"{prefix}.scales"]
        b = self.weights[f"{prefix}.biases"]
        y = mx.quantized_matmul(
            x,
            w,
            s,
            b,
            transpose=True,
            group_size=self.group_size,
            bits=self.bits,
        )
        if with_bias and f"{prefix}.bias" in self.weights:
            y = y + self.weights[f"{prefix}.bias"]
        return y

    def _embed_rows(self, tok_ids: mx.array) -> mx.array:
        if self._embed_quantized:
            return mx.dequantize(
                self.weights["model.embed_tokens.weight"][tok_ids],
                self.weights["model.embed_tokens.scales"][tok_ids],
                self.weights["model.embed_tokens.biases"][tok_ids],
                group_size=self.group_size,
                bits=self.bits,
            ).astype(self.act_dtype)
        return self.weights["model.embed_tokens.weight"][tok_ids].astype(self.act_dtype)

    def _forward_hidden(
        self, tok_ids: mx.array, mask_4d: Any, *, stop_after_mid: bool = False
    ) -> tuple[mx.array, mx.array, mx.array]:
        b, t = tok_ids.shape
        h0 = self._embed_rows(tok_ids)
        h = h0
        layer_12: mx.array | None = None

        for li in range(self.n_layers):
            lp = f"model.layers.{li}"
            h_norm = mx.fast.rms_norm(h, self.weights[f"{lp}.input_layernorm.weight"], self.rms_eps)
            q = self._qlinear(h_norm, f"{lp}.self_attn.q_proj", with_bias=True)
            k = self._qlinear(h_norm, f"{lp}.self_attn.k_proj", with_bias=True)
            v = self._qlinear(h_norm, f"{lp}.self_attn.v_proj", with_bias=True)

            q = q.reshape(b, t, self.n_heads, self.head_dim).transpose(0, 2, 1, 3)
            k = k.reshape(b, t, self.n_kv_heads, self.head_dim).transpose(0, 2, 1, 3)
            v = v.reshape(b, t, self.n_kv_heads, self.head_dim).transpose(0, 2, 1, 3)
            qn_w = self.weights.get(f"{lp}.self_attn.q_norm.weight")
            kn_w = self.weights.get(f"{lp}.self_attn.k_norm.weight")
            if qn_w is not None:
                q = mx.fast.rms_norm(q, qn_w, self.rms_eps)
            if kn_w is not None:
                k = mx.fast.rms_norm(k, kn_w, self.rms_eps)

            q = self.rope(q)
            k = self.rope(k)

            attn_out = mx.fast.scaled_dot_product_attention(q, k, v, scale=self.scale, mask=mask_4d)
            attn_out = attn_out.transpose(0, 2, 1, 3).reshape(b, t, self.n_heads * self.head_dim)
            h = h + self._qlinear(attn_out, f"{lp}.self_attn.o_proj", with_bias=False)

            m_norm = mx.fast.rms_norm(
                h, self.weights[f"{lp}.post_attention_layernorm.weight"], self.rms_eps
            )
            gate = nn.silu(self._qlinear(m_norm, f"{lp}.mlp.gate_proj", with_bias=False))
            up = self._qlinear(m_norm, f"{lp}.mlp.up_proj", with_bias=False)
            down = self._qlinear(gate * up, f"{lp}.mlp.down_proj", with_bias=False)
            h = h + down

            if li == (self.n_layers // 2 - 1):
                layer_12 = h
                if stop_after_mid:
                    return h0, layer_12, layer_12

        assert layer_12 is not None
        h_final = mx.fast.rms_norm(h, self.weights["model.norm.weight"], self.rms_eps)
        return h0, layer_12, h_final

    def logits_next_token(self, prompt: str) -> list[tuple[str, float]]:
        self.ensure_full_weights()
        ids = self.tok.encode(prompt)
        tok_arr = mx.array([ids], dtype=mx.int32)
        _, _, h_final = self._forward_hidden(tok_arr, "causal")
        logits = self.lm_head_logits(h_final[:, -1:, :])[0, 0].astype(mx.float32)
        mx.eval(logits)
        vals = np.array(logits, copy=False)
        top_idx = np.argsort(-vals)[:5]
        return [(self.tok.decode_token(int(i)), round(float(vals[i]), 3)) for i in top_idx]

    def extract_batch_layers(
        self, prompts: list[str], *, batch_size: int = 64
    ) -> dict[str, np.ndarray]:
        if not prompts:
            return {k: np.zeros((0, LAYER_DIMS[k]), dtype=np.float32) for k in LAYER_KEYS}

        buckets: dict[str, list[np.ndarray]] = {k: [] for k in LAYER_KEYS}

        for s in range(0, len(prompts), batch_size):
            sub = prompts[s : s + batch_size]
            seqs = [self.tok.encode(p) for p in sub]
            lens = np.asarray([len(x) for x in seqs], dtype=np.int32)
            max_t = int(np.max(lens))
            bsz = len(seqs)
            pad_np = np.full((bsz, max_t), self.tok.pad_id, dtype=np.int32)
            for i, seq in enumerate(seqs):
                pad_np[i, : len(seq)] = seq

            # Right-padded causal mask: queries ignore keys >= seq_len so positions 0..L-1
            # match single-sequence execution exactly (`NaN`-free).
            ar = np.arange(max_t, dtype=np.int32)
            causal_ok = ar[None, :] <= ar[:, None]
            valid_k = ar[None, :] < lens[:, None]
            allow = causal_ok[None, :, :] & valid_k[:, None, :]
            mask_np = np.where(allow[:, None, :, :], 0.0, -60000.0).astype(np.float16)

            h0, h12, _ = self._forward_hidden(
                mx.array(pad_np), mx.array(mask_np), stop_after_mid=True
            )
            v_mask = mx.array(valid_k[:, :, None].astype(np.float32))
            denom = mx.array(np.maximum(lens, 1)[:, None].astype(np.float32))
            z0 = mx.sum(h0.astype(mx.float32) * v_mask, axis=1) / denom
            z12_mean = mx.sum(h12.astype(mx.float32) * v_mask, axis=1) / denom

            idx_b = mx.arange(bsz, dtype=mx.int32)
            idx_t = mx.array(lens - 1, dtype=mx.int32)
            z12_last = h12[idx_b, idx_t, :].astype(mx.float32)
            # RMS-normalize per representation slice before concatenation so ~30x norm differences
            # between h0 embeddings and Layer-12 residual activations do not wash out Layer 0.
            z12_ml = mx.concatenate([_rms_norm_mx(z12_mean), _rms_norm_mx(z12_last)], axis=-1)
            z0_12_ml = mx.concatenate(
                [_rms_norm_mx(z0), _rms_norm_mx(z12_mean), _rms_norm_mx(z12_last)], axis=-1
            )
            mx.eval(z0, z12_last, z12_mean, z12_ml, z0_12_ml)

            arrays = {
                "layer_0_mean": np.array(z0, copy=False),
                "layer_12_last": np.array(z12_last, copy=False),
                "layer_12_mean": np.array(z12_mean, copy=False),
                "layer_12_mean_last": np.array(z12_ml, copy=False),
                "layer_0_12_mean_last": np.array(z0_12_ml, copy=False),
            }
            for lk, arr in arrays.items():
                if not np.all(np.isfinite(arr)):
                    raise ValueError(f"Non-finite extracted activations in {lk}")
                buckets[lk].append(arr)

        return {k: np.concatenate(buckets[k], axis=0) for k in LAYER_KEYS}


def _build_order_contrast_training_rows(
    extra_prompts: set[str],
) -> dict[str, list[dict[str, Any]]]:
    """Generate clean asymmetric operand/operator-contrast pairs excluding all bench tasks."""
    excl_digests, excl_tokens, excl_prompts, _ = _load_exclusion_sets()
    forbidden_prompts = excl_prompts | {p.strip().lower() for p in extra_prompts}

    def _to_i32(v: int) -> int:
        v &= 0xFFFFFFFF
        return v - 0x100000000 if v >= 0x80000000 else v

    specs: list[tuple[str, str, list[str], str, list[str], Any, bool]] = []
    for c in (2, 4, 8, 16):
        c_val = c
        specs.extend(
            [
                (
                    "i32_core",
                    f"Shift 32-bit integer a left by {c_val} and subtract b ((a << {c_val}) - b).",
                    ["i32", "i32"],
                    "i32",
                    [
                        "local_get_0",
                        f"i32_const_{c_val}",
                        "i32_shl",
                        "local_get_1",
                        "i32_sub",
                        "return",
                    ],
                    lambda a, b, k=c_val: _to_i32(((a << k) & 0xFFFFFFFF) - b),
                    False,
                ),
                (
                    "i32_core",
                    f"Shift 32-bit integer b left by {c_val} and subtract a ((b << {c_val}) - a).",
                    ["i32", "i32"],
                    "i32",
                    [
                        "local_get_1",
                        f"i32_const_{c_val}",
                        "i32_shl",
                        "local_get_0",
                        "i32_sub",
                        "return",
                    ],
                    lambda a, b, k=c_val: _to_i32(((b << k) & 0xFFFFFFFF) - a),
                    False,
                ),
                (
                    "i32_core",
                    f"Mask x with {c_val} and subtract y ((x & {c_val}) - y).",
                    ["i32", "i32"],
                    "i32",
                    [
                        "local_get_0",
                        f"i32_const_{c_val}",
                        "i32_and",
                        "local_get_1",
                        "i32_sub",
                        "return",
                    ],
                    lambda a, b, k=c_val: _to_i32((a & k) - b),
                    False,
                ),
                (
                    "i32_core",
                    f"Subtract (x & {c_val}) from y (y - (x & {c_val})).",
                    ["i32", "i32"],
                    "i32",
                    [
                        "local_get_1",
                        "local_get_0",
                        f"i32_const_{c_val}",
                        "i32_and",
                        "i32_sub",
                        "return",
                    ],
                    lambda a, b, k=c_val: _to_i32(b - (a & k)),
                    False,
                ),
                (
                    "i32_core",
                    f"Compute ({c_val} - x) ^ 1 for signed 32-bit integer x.",
                    ["i32"],
                    "i32",
                    [
                        f"i32_const_{c_val}",
                        "local_get_0",
                        "i32_sub",
                        "i32_const_1",
                        "i32_xor",
                        "return",
                    ],
                    lambda x, k=c_val: _to_i32((k - x) ^ 1),
                    False,
                ),
                (
                    "i32_core",
                    f"Compute (x - {c_val}) ^ 1 for signed 32-bit integer x.",
                    ["i32"],
                    "i32",
                    [
                        "local_get_0",
                        f"i32_const_{c_val}",
                        "i32_sub",
                        "i32_const_1",
                        "i32_xor",
                        "return",
                    ],
                    lambda x, k=c_val: _to_i32((x - k) ^ 1),
                    False,
                ),
                (
                    "i32_core",
                    f"Shift a arithmetically right by {c_val} and xor with b.",
                    ["i32", "i32"],
                    "i32",
                    [
                        "local_get_0",
                        f"i32_const_{c_val}",
                        "i32_shr_s",
                        "local_get_1",
                        "i32_xor",
                        "return",
                    ],
                    lambda a, b, k=c_val: _to_i32((a >> k) ^ b),
                    False,
                ),
                (
                    "i32_core",
                    f"Shift a logically right (unsigned) by {c_val} and xor with b.",
                    ["i32", "i32"],
                    "i32",
                    [
                        "local_get_0",
                        f"i32_const_{c_val}",
                        "i32_shr_u",
                        "local_get_1",
                        "i32_xor",
                        "return",
                    ],
                    lambda a, b, k=c_val: _to_i32(((a & 0xFFFFFFFF) >> k) ^ b),
                    False,
                ),
            ]
        )

    specs.extend(
        [
            (
                "i32_core",
                "Return a if signed integer a < b else 0 (gated comparison).",
                ["i32", "i32"],
                "i32",
                [
                    "local_get_0",
                    "i32_const_0",
                    "local_get_0",
                    "local_get_1",
                    "i32_lt_s",
                    "select",
                    "return",
                ],
                lambda a, b: _to_i32(a if a < b else 0),
                False,
            ),
            (
                "i32_core",
                "Return a if signed integer a > b else 0 (gated comparison).",
                ["i32", "i32"],
                "i32",
                [
                    "local_get_0",
                    "i32_const_0",
                    "local_get_0",
                    "local_get_1",
                    "i32_gt_s",
                    "select",
                    "return",
                ],
                lambda a, b: _to_i32(a if a > b else 0),
                False,
            ),
            (
                "typed_i64",
                "Compute 64-bit integer expression (a * a) - b.",
                ["i64", "i64"],
                "i64",
                ["local_get_0", "local_get_0", "i64_mul", "local_get_1", "i64_sub", "return"],
                lambda a, b: a * a - b,
                False,
            ),
            (
                "typed_i64",
                "Compute 64-bit integer expression (b * b) - a.",
                ["i64", "i64"],
                "i64",
                ["local_get_1", "local_get_1", "i64_mul", "local_get_0", "i64_sub", "return"],
                lambda a, b: b * b - a,
                False,
            ),
            (
                "typed_f32",
                "Compute IEEE f32 expression 1.0 - x * y.",
                ["f32", "f32"],
                "f32",
                ["f32_const_1", "local_get_0", "local_get_1", "f32_mul", "f32_sub", "return"],
                lambda a, b: float(np.float32(1.0) - np.float32(np.float32(a) * np.float32(b))),
                False,
            ),
            (
                "typed_f32",
                "Compute IEEE f32 expression x * y - 1.0.",
                ["f32", "f32"],
                "f32",
                ["local_get_0", "local_get_1", "f32_mul", "f32_const_1", "f32_sub", "return"],
                lambda a, b: float(np.float32(np.float32(a) * np.float32(b)) - np.float32(1.0)),
                False,
            ),
            (
                "typed_f32",
                "Compute IEEE f32 quotient a / b.",
                ["f32", "f32"],
                "f32",
                ["local_get_0", "local_get_1", "f32_div", "return"],
                lambda a, b: float(np.float32(np.float32(a) / np.float32(b))),
                False,
            ),
            (
                "typed_f32",
                "Compute IEEE f32 quotient b / a.",
                ["f32", "f32"],
                "f32",
                ["local_get_1", "local_get_0", "f32_div", "return"],
                lambda a, b: float(np.float32(np.float32(b) / np.float32(a))),
                False,
            ),
        ]
    )

    out: dict[str, list[dict[str, Any]]] = {c: [] for c in CATEGORIES}
    next_beh = 20_000_000
    for cat, prompt, ptypes, rtype, toks, fn, has_mem in specs:
        if prompt.strip().lower() in forbidden_prompts:
            continue
        if tuple(toks) in excl_tokens or not all(t in TYPED_NAME_TO_ID for t in toks):
            continue
        if ptypes == ["i32", "i32"]:
            pts = [(11, 3), (-5, 7), (20, 4), (3, -2), (100, 17), (-12, -5), (9, 1), (0, 6)]
            cases = [
                {"args": [{"i32": a}, {"i32": b}], "expect": {"i32": fn(a, b)}} for a, b in pts
            ]
        elif ptypes == ["i32"]:
            pts1 = [-10, -1, 0, 1, 3, 7, 15, 32]
            cases = [{"args": [{"i32": x}], "expect": {"i32": fn(x)}} for x in pts1]
        elif ptypes == ["i64", "i64"]:
            pts64 = [(9, 4), (-3, 8), (15, -2), (100, 33), (-12, -7), (5, 11), (1, 0), (-1, 2)]
            cases = [
                {"args": [{"i64": a}, {"i64": b}], "expect": {"i64": fn(a, b)}} for a, b in pts64
            ]
        else:
            pts_f = [(3.0, 2.0), (-4.0, 2.0), (5.0, -2.5), (1.5, 3.0), (6.0, 1.5), (-2.0, -4.0)]
            cases = [
                {"args": [{"f32": a}, {"f32": b}], "expect": {"f32": fn(a, b)}} for a, b in pts_f
            ]

        sid = CAT_TO_SIG[cat]
        dig = _canonical_behavior_digest(sid, cases)
        if dig in excl_digests:
            continue
        feats, mask = encode_typed_pairs_v2_np(
            len(ptypes), rtype, cases, has_memory=has_mem, has_locals=False
        )
        next_beh += 1
        out[cat].append(
            {
                "category": cat,
                "sig_id": sid,
                "beh_id": next_beh,
                "digest": dig,
                "prompt": prompt,
                "hint_name": None,
                "tok_names": toks,
                "param_types": ptypes,
                "result_type": rtype,
                "has_memory": has_mem,
                "ids": [TYPED_NAME_TO_ID[t] for t in toks],
                "feats": feats,
                "mask": mask,
            }
        )
    return out


def build_order_sensitivity_suite() -> list[dict[str, Any]]:
    """10 minimal pairs (20 tasks) testing operand order, shift direction, and comparisons."""
    pairs = [
        (
            "order_sub_i32",
            "Compute signed 32-bit integer difference x - y.",
            "Compute signed 32-bit integer difference y - x.",
            ["i32", "i32"],
            "i32",
            lambda a, b: (a - b) & 0xFFFFFFFF,
            lambda a, b: (b - a) & 0xFFFFFFFF,
        ),
        (
            "order_shift_i32",
            "Shift signed 32-bit integer x left by k bits (x << k).",
            "Shift signed 32-bit integer x arithmetically right by k bits (x >> k).",
            ["i32", "i32"],
            "i32",
            lambda a, k: (a << (k & 31)) & 0xFFFFFFFF,
            lambda a, k: (a >> (k & 31)) & 0xFFFFFFFF,
        ),
        (
            "order_cmp_i32",
            "Return 1 if signed 32-bit integer x < y else 0.",
            "Return 1 if signed 32-bit integer x > y else 0.",
            ["i32", "i32"],
            "i32",
            lambda a, b: int(a < b),
            lambda a, b: int(a > b),
        ),
        (
            "order_sub_i64",
            "Compute 64-bit integer difference a - b.",
            "Compute 64-bit integer difference b - a.",
            ["i64", "i64"],
            "i64",
            lambda a, b: a - b,
            lambda a, b: b - a,
        ),
        (
            "order_sub_f32",
            "Compute IEEE f32 difference a - b.",
            "Compute IEEE f32 difference b - a.",
            ["f32", "f32"],
            "f32",
            lambda a, b: float(a - b),
            lambda a, b: float(b - a),
        ),
        (
            "order_linear_precedence",
            "Compute x * 2 + 1 for signed 32-bit integer x.",
            "Compute (x + 1) * 2 for signed 32-bit integer x.",
            ["i32"],
            "i32",
            lambda x: x * 2 + 1,
            lambda x: (x + 1) * 2,
        ),
        (
            "order_minmax_i32",
            "Return the maximum of signed 32-bit integers a and b.",
            "Return the minimum of signed 32-bit integers a and b.",
            ["i32", "i32"],
            "i32",
            lambda a, b: max(a, b),
            lambda a, b: min(a, b),
        ),
        (
            "neg_vs_abs_f32",
            "Compute negation -x for IEEE f32 float x.",
            "Compute absolute value |x| for IEEE f32 float x.",
            ["f32"],
            "f32",
            lambda x: -float(x),
            lambda x: abs(float(x)),
        ),
        (
            "order_sub_const_i32",
            "Subtract 1 from signed 32-bit integer x (x - 1).",
            "Subtract signed 32-bit integer x from 1 (1 - x).",
            ["i32"],
            "i32",
            lambda x: x - 1,
            lambda x: 1 - x,
        ),
        (
            "order_ushift_i32",
            "Compute unsigned right shift x >>> k for 32-bit integers.",
            "Compute bitwise left shift x << k for 32-bit integers.",
            ["i32", "i32"],
            "i32",
            lambda a, k: (a & 0xFFFFFFFF) >> (k & 31),
            lambda a, k: (a << (k & 31)) & 0xFFFFFFFF,
        ),
    ]

    def _to_i32(v: int) -> int:
        v &= 0xFFFFFFFF
        return v - 0x100000000 if v >= 0x80000000 else v

    def _mk_cases(ptypes: list[str], rtype: str, fn: Any) -> list[dict[str, Any]]:
        if ptypes == ["i32", "i32"]:
            pts = [(7, 2), (10, 3), (-4, 1), (0, 5)]
        elif ptypes == ["i64", "i64"]:
            pts = [(7, 2), (-5, 11), (1000000, 3), (0, 9)]
        elif ptypes == ["f32", "f32"]:
            pts = [(3.5, 1.5), (-2.0, 4.0), (0.0, 2.5), (5.0, -1.0)]
        elif ptypes == ["f32"]:
            pts = [(2.5,), (-3.5,), (0.0,), (-1.25,)]
        else:
            pts = [(3,), (-5,), (0,), (12,)]

        cases: list[dict[str, Any]] = []
        for pt in pts:
            val = fn(*pt)
            args = [{"type": t, "value": v} for t, v in zip(ptypes, pt, strict=True)]
            if rtype == "i32":
                exp = {"type": "i32", "value": _to_i32(int(val))}
            elif rtype == "i64":
                exp = {"type": "i64", "value": int(val)}
            else:
                exp = {"type": "f32", "value": float(val)}
            cases.append({"args": args, "expect": exp})
        return cases

    tasks: list[dict[str, Any]] = []
    for pid, p_a, p_b, ptypes, rtype, fn_a, fn_b in pairs:
        tasks.append(
            {
                "pair_id": pid,
                "variant": "A",
                "prompt": p_a,
                "param_types": ptypes,
                "result_type": rtype,
                "hidden_cases": _mk_cases(ptypes, rtype, fn_a),
            }
        )
        tasks.append(
            {
                "pair_id": pid,
                "variant": "B",
                "prompt": p_b,
                "param_types": ptypes,
                "result_type": rtype,
                "hidden_cases": _mk_cases(ptypes, rtype, fn_b),
            }
        )
    return tasks


def run_sanity_checks(ext: Qwen25CoderExtractor) -> dict[str, Any]:
    # 1. Forward-pass next-token prediction sanity
    code_prompt = "def add(a, b):\n    return "
    top5 = ext.logits_next_token(code_prompt)
    print(f"Faithfulness next-token top5 for {code_prompt!r}: {top5}")
    top_toks = [t.strip() for t, _ in top5[:3]]
    if "a" not in top_toks:
        raise AssertionError(
            f"Contextual forward pass failed next-token faithfulness check: top5={top5}"
        )

    # 2. Padded-batch vs single-sequence agreement check
    p0 = "Compute signed 32-bit integer difference x - y."
    p1 = "Load two adjacent words from linear memory."
    single0 = ext.extract_batch_layers([p0], batch_size=1)
    batched = ext.extract_batch_layers([p0, p1], batch_size=2)
    v_s = single0["layer_12_mean_last"][0]
    v_b = batched["layer_12_mean_last"][0]
    diff_ml = float(np.mean(np.abs(v_s - v_b)))
    cos_batch = float(np.dot(v_s, v_b) / (np.linalg.norm(v_s) * np.linalg.norm(v_b) + 1e-8))
    if cos_batch < 0.999 or diff_ml > 0.02:
        raise AssertionError(
            f"Batched mask mismatch vs single-sequence: mean_diff={diff_ml}, cos={cos_batch}"
        )

    # 3. 10-pair Order & Negation representation cosine sensitivity (centered removes decoder anisotropy)
    suite = build_order_sensitivity_suite()
    prompts_a = [suite[i]["prompt"] for i in range(0, len(suite), 2)]
    prompts_b = [suite[i]["prompt"] for i in range(1, len(suite), 2)]
    ea = ext.extract_batch_layers(prompts_a, batch_size=10)
    eb = ext.extract_batch_layers(prompts_b, batch_size=10)
    order_only = [0, 3, 4, 5, 8]  # strictly swapped-operand minimal pairs
    pair_cos_raw: dict[str, float] = {}
    pair_cos_centered: dict[str, float] = {}
    for lk in LAYER_KEYS:
        all_v = np.concatenate([ea[lk], eb[lk]], axis=0)
        mu = np.mean(all_v, axis=0, keepdims=True)
        va_r = ea[lk] / (np.linalg.norm(ea[lk], axis=-1, keepdims=True) + 1e-8)
        vb_r = eb[lk] / (np.linalg.norm(eb[lk], axis=-1, keepdims=True) + 1e-8)
        pair_cos_raw[lk] = round(
            float(np.mean(np.sum(va_r[order_only] * vb_r[order_only], axis=-1))), 4
        )
        ca = ea[lk] - mu
        cb = eb[lk] - mu
        va_c = ca / (np.linalg.norm(ca, axis=-1, keepdims=True) + 1e-8)
        vb_c = cb / (np.linalg.norm(cb, axis=-1, keepdims=True) + 1e-8)
        pair_cos_centered[lk] = round(
            float(np.mean(np.sum(va_c[order_only] * vb_c[order_only], axis=-1))), 4
        )
    print(f"Order-swapped cosine raw={pair_cos_raw}, centered={pair_cos_centered}")
    for lk in ("layer_12_last", "layer_12_mean_last", "layer_0_12_mean_last"):
        if pair_cos_centered[lk] >= pair_cos_centered["layer_0_mean"]:
            raise AssertionError(
                f"Expected contextual `{lk}` to separate order-swapped pairs better than layer_0_mean: {pair_cos_centered}"
            )
    return {
        "next_token_prompt": code_prompt,
        "top5_next_tokens": top5,
        "batch_parity_mean_diff": round(diff_ml, 6),
        "batch_parity_cosine": round(cos_batch, 6),
        "order_pair_raw_cosine": pair_cos_raw,
        "order_pair_centered_cosine": pair_cos_centered,
    }


def _evaluate_grounding_cached(
    model: LatentProjectorMLX,
    rows: list[dict[str, Any]],
    h_mat: np.ndarray,
    enc: Any,
    dec: Any,
    part_mask_row: mx.array,
) -> dict[str, Any]:
    if not rows:
        return {}
    z_preds: list[np.ndarray] = []
    z_tgts: list[np.ndarray] = []
    sigs: list[int] = []
    behs: list[int] = []
    tok_hits = 0
    tok_tot = 0
    sig_hits = 0

    for vs in range(0, len(rows), 128):
        vb = rows[vs : vs + 128]
        h_b = h_mat[vs : vs + 128]
        feats = np.stack([x["feats"] for x in vb], axis=0)
        mask = np.stack([x["mask"] for x in vb], axis=0)
        v_sigs = np.asarray([x["sig_id"] for x in vb], dtype=np.int32)
        vz_tgt, _ = enc.encode_with_parts(mx.array(feats), mx.array(mask), mx.array(v_sigs))
        vz_nl, vp_nl, vsig_lg = model(mx.array(h_b), training=False)
        mx.eval(vz_tgt, vz_nl, vp_nl, vsig_lg)

        z_preds.append(np.asarray(vz_nl.tolist(), dtype=np.float32))
        z_tgts.append(np.asarray(vz_tgt.tolist(), dtype=np.float32))
        sigs.extend(int(x["sig_id"]) for x in vb)
        behs.extend(int(x["beh_id"]) for x in vb)
        preds_sig = np.asarray(mx.argmax(vsig_lg, axis=-1).tolist(), dtype=np.int32)
        sig_hits += int(np.sum(preds_sig == v_sigs))

        max_len = max(len(x["ids"]) for x in vb)
        inp = np.full((len(vb), max_len), TYPED_PAD_ID, dtype=np.int32)
        tgt = np.full((len(vb), max_len), TYPED_PAD_ID, dtype=np.int32)
        for i, x in enumerate(vb):
            ids = x["ids"]
            inp[i, 0] = TYPED_BOS_ID
            if len(ids) > 1:
                inp[i, 1 : len(ids)] = ids[:-1]
            tgt[i, : len(ids)] = ids
        vp_pad = mx.concatenate([vp_nl, mx.zeros((len(vb), 8 - BRIDGE_NUM_PARTS, Z_DIM))], axis=1)
        v_pmask = mx.repeat(part_mask_row, len(vb), axis=0)
        v_lg = dec.forward_logits(
            vz_nl, mx.array(v_sigs), mx.array(inp), parts=vp_pad, part_mask=v_pmask
        )
        v_preds = np.asarray(mx.argmax(v_lg, axis=-1).tolist(), dtype=np.int32)
        valid = tgt != TYPED_PAD_ID
        tok_hits += int(np.sum((v_preds == tgt) & valid))
        tok_tot += int(np.sum(valid))

    zn_all = np.concatenate(z_preds, axis=0)
    zt_all = np.concatenate(z_tgts, axis=0)
    zn_norm = zn_all / (np.linalg.norm(zn_all, axis=-1, keepdims=True) + 1e-8)
    zt_norm = zt_all / (np.linalg.norm(zt_all, axis=-1, keepdims=True) + 1e-8)
    cos_mean = float(np.mean(np.sum(zn_norm * zt_norm, axis=-1)))
    l2_mean = float(np.mean(np.linalg.norm(zn_all - zt_all, axis=-1)))

    rng_perm = np.random.default_rng(19)
    perm_idx = np.arange(len(zt_all))
    sigs_arr = np.asarray(sigs)
    behs_arr = np.asarray(behs)
    for sid in np.unique(sigs_arr):
        idxs = np.where(sigs_arr == sid)[0]
        shuffled = idxs.copy()
        rng_perm.shuffle(shuffled)
        perm_idx[idxs] = shuffled
    rand_l2_mean = float(np.mean(np.linalg.norm(zn_all - zt_all[perm_idx], axis=-1)))
    delta_l2_pct = ((l2_mean - rand_l2_mean) / max(rand_l2_mean, 1e-8)) * 100.0

    top1_hits = 0
    top5_hits = 0
    ret_total = 0
    for sid in np.unique(sigs_arr):
        idxs = np.where(sigs_arr == sid)[0]
        if len(idxs) < 2:
            continue
        proto_vecs: list[np.ndarray] = []
        proto_behs: list[int] = []
        seen_b: set[int] = set()
        for idx in idxs:
            b = int(behs_arr[idx])
            if b not in seen_b:
                seen_b.add(b)
                proto_vecs.append(zt_norm[idx])
                proto_behs.append(b)
        if len(proto_behs) < 2:
            continue
        p_mat = np.stack(proto_vecs, axis=0)
        p_behs = np.asarray(proto_behs)
        sims = zn_norm[idxs] @ p_mat.T
        order = np.argsort(-sims, axis=-1)
        for q_i, true_idx in enumerate(idxs):
            true_b = behs_arr[true_idx]
            ranked_behs = p_behs[order[q_i]]
            if ranked_behs[0] == true_b:
                top1_hits += 1
            if true_b in ranked_behs[:5]:
                top5_hits += 1
            ret_total += 1

    return {
        "n": len(rows),
        "val_token_acc": round(tok_hits / max(tok_tot, 1), 4),
        "val_sig_acc": round(sig_hits / max(len(rows), 1), 4),
        "mean_cosine_to_z_beh": round(cos_mean, 4),
        "mean_l2_to_z_beh": round(l2_mean, 4),
        "random_baseline_l2": round(rand_l2_mean, 4),
        "delta_l2_vs_random_pct": round(delta_l2_pct, 2),
        "within_category_retrieval_top1": round(top1_hits / max(ret_total, 1), 4),
        "within_category_retrieval_top5": round(top5_hits / max(ret_total, 1), 4),
    }


def _train_layer_adapter(
    *,
    layer_key: str,
    d_in: int,
    train_corpus: dict[str, list[dict[str, Any]]],
    train_comp: dict[str, list[dict[str, Any]]],
    val_rows: list[dict[str, Any]],
    val_h: np.ndarray,
    bench_rows: list[dict[str, Any]],
    bench_h: np.ndarray,
    prompt_cache: dict[str, np.ndarray],
    enc: Any,
    dec: Any,
    epochs: int,
    batch_size: int,
    lr: float,
    save_path: Path | None,
    scramble_seed: int | None = None,
) -> tuple[LatentProjectorMLX, dict[str, Any]]:
    mx.random.seed(1801 if scramble_seed is None else 9011)
    model = LatentProjectorMLX(
        d_in=d_in,
        d_hid=CONTEXTUAL_D_HID,
        z_dim=Z_DIM,
        max_sigs=MAX_TYPED_SIGS,
        num_parts=BRIDGE_NUM_PARTS,
    )
    mx.eval(model.parameters())

    if scramble_seed is not None:
        ctrl_rng = random.Random(scramble_seed)

        def _scr(pool: dict[str, list[dict[str, Any]]]) -> dict[str, list[dict[str, Any]]]:
            out: dict[str, list[dict[str, Any]]] = {}
            for c, items in pool.items():
                pr = [it["prompt"] for it in items]
                ctrl_rng.shuffle(pr)
                out[c] = [{**it, "prompt": p} for it, p in zip(items, pr, strict=True)]
            return out

        train_corpus = _scr(train_corpus)
        train_comp = _scr(train_comp)

    n_per_cat = 1200
    steps_per_epoch = max(1, (n_per_cat * len(CATEGORIES)) // batch_size)
    total_steps = epochs * steps_per_epoch
    warmup_steps = max(1, min(steps_per_epoch * 2, total_steps // 10))
    lr_sched = optim.join_schedules(
        [
            optim.linear_schedule(lr * 0.05, lr, warmup_steps),
            optim.cosine_decay(lr, max(1, total_steps - warmup_steps), end=lr * 0.05),
        ],
        [warmup_steps],
    )
    opt = optim.AdamW(learning_rate=lr_sched, weight_decay=0.02)

    part_mask_row = mx.array([1.0, 1.0, 1.0, 1.0, 0.0, 0.0, 0.0, 0.0], dtype=mx.float32)[None, :]
    part_mask_fixed = mx.repeat(part_mask_row, batch_size, axis=0)
    rng = random.Random(1801 if scramble_seed is None else 9011)

    def _compute_teacher(items: list[dict[str, Any]]) -> tuple[mx.array, mx.array]:
        feats = np.stack([x["feats"] for x in items], axis=0)
        mask = np.stack([x["mask"] for x in items], axis=0)
        sigs = np.asarray([x["sig_id"] for x in items], dtype=np.int32)
        z_t, parts_t = enc.encode_with_parts(mx.array(feats), mx.array(mask), mx.array(sigs))
        mx.eval(z_t, parts_t)
        return mx.stop_gradient(z_t), mx.stop_gradient(parts_t[:, :BRIDGE_NUM_PARTS, :])

    def loss_fn(
        m: LatentProjectorMLX,
        h_in: mx.array,
        z_tgt: mx.array,
        parts_tgt: mx.array,
        sig_ids: mx.array,
        beh_ids: mx.array,
        inp_toks: mx.array,
        tgt_toks: mx.array,
    ) -> mx.array:
        z_pred, parts_pred, sig_logits = m(h_in, training=True)
        l_mse = mx.mean((z_pred - z_tgt) ** 2)
        zn = z_pred / (mx.sqrt(mx.sum(z_pred * z_pred, axis=-1, keepdims=True)) + 1e-6)
        zt = z_tgt / (mx.sqrt(mx.sum(z_tgt * z_tgt, axis=-1, keepdims=True)) + 1e-6)
        l_cos = 1.0 - mx.mean(mx.sum(zn * zt, axis=-1))

        sim_mat = (zn @ zt.T) / 0.07
        pos_mask = (beh_ids[:, None] == beh_ids[None, :]).astype(mx.float32)
        l_nce_multi = _multi_pos_infonce(sim_mat, pos_mask)
        same_sig_mask = sig_ids[:, None] == sig_ids[None, :]
        l_nce_within = _multi_pos_infonce(mx.where(same_sig_mask, sim_mat, -1e9), pos_mask)

        l_parts_mse = mx.mean((parts_pred - parts_tgt) ** 2)
        pn = parts_pred / (mx.sqrt(mx.sum(parts_pred * parts_pred, axis=-1, keepdims=True)) + 1e-6)
        pt = parts_tgt / (mx.sqrt(mx.sum(parts_tgt * parts_tgt, axis=-1, keepdims=True)) + 1e-6)
        l_parts_cos = 1.0 - mx.mean(mx.sum(pn * pt, axis=-1))
        l_sig = mx.mean(nn.losses.cross_entropy(sig_logits, sig_ids))

        b_cur = h_in.shape[0]
        parts_pad = mx.concatenate(
            [parts_pred, mx.zeros((b_cur, 8 - BRIDGE_NUM_PARTS, Z_DIM))], axis=1
        )
        logits = dec.forward_logits(
            z_pred, sig_ids, inp_toks, parts=parts_pad, part_mask=part_mask_fixed[:b_cur]
        )
        ce = nn.losses.cross_entropy(logits, tgt_toks, reduction="none")
        valid = (tgt_toks != TYPED_PAD_ID).astype(mx.float32)
        l_dec = mx.sum(ce * valid) / mx.maximum(mx.sum(valid), 1.0)

        return (
            0.35 * l_mse
            + 0.45 * l_cos
            + 0.35 * l_nce_multi
            + 0.65 * l_nce_within
            + 0.25 * l_parts_mse
            + 0.25 * l_parts_cos
            + 0.8 * l_sig
            + 0.9 * l_dec
        )

    val_and_grad = nn.value_and_grad(model, loss_fn)
    best_val = -1.0
    best_weights: list[tuple[str, mx.array]] | None = None
    tag = f"{layer_key}{'_scrambled' if scramble_seed is not None else ''}"

    for epoch in range(1, epochs + 1):
        epoch_rows: list[dict[str, Any]] = []
        for cat in CATEGORIES:
            c_pool = train_comp[cat]
            r_pool = train_corpus[cat]
            n_comp_draw = min(int(n_per_cat * 0.35), len(c_pool) * 6) if c_pool else 0
            n_corp_draw = n_per_cat - n_comp_draw
            if n_comp_draw > 0:
                epoch_rows.extend(rng.choices(c_pool, k=n_comp_draw))
            if len(r_pool) >= n_corp_draw:
                epoch_rows.extend(rng.sample(r_pool, n_corp_draw))
            elif r_pool:
                epoch_rows.extend(rng.choices(r_pool, k=n_corp_draw))
        rng.shuffle(epoch_rows)

        tot_loss = 0.0
        n_batches = 0
        for s in range(0, len(epoch_rows), batch_size):
            batch = epoch_rows[s : s + batch_size]
            if len(batch) < 8:
                continue
            h_np = np.stack([prompt_cache[str(x["prompt"])] for x in batch], axis=0)
            z_tgt, parts_tgt = _compute_teacher(batch)
            sigs = mx.array(np.asarray([x["sig_id"] for x in batch], dtype=np.int32))
            behs = mx.array(np.asarray([x["beh_id"] for x in batch], dtype=np.int32))
            max_len = max(len(x["ids"]) for x in batch)
            inp = np.full((len(batch), max_len), TYPED_PAD_ID, dtype=np.int32)
            tgt = np.full((len(batch), max_len), TYPED_PAD_ID, dtype=np.int32)
            for i, x in enumerate(batch):
                ids = x["ids"]
                inp[i, 0] = TYPED_BOS_ID
                if len(ids) > 1:
                    inp[i, 1 : len(ids)] = ids[:-1]
                tgt[i, : len(ids)] = ids

            loss, grads = val_and_grad(
                model,
                mx.array(h_np),
                z_tgt,
                parts_tgt,
                sigs,
                behs,
                mx.array(inp),
                mx.array(tgt),
            )
            grads, _ = optim.clip_grad_norm(grads, max_norm=1.0)
            opt.update(model, grads)
            mx.eval(model.parameters(), opt.state, loss)
            tot_loss += float(loss.item())
            n_batches += 1

        avg_loss = tot_loss / max(n_batches, 1)
        if epoch == 1 or epoch % 5 == 0 or epoch == epochs:
            m_val = _evaluate_grounding_cached(model, val_rows, val_h, enc, dec, part_mask_row)
            score = (
                m_val["val_token_acc"]
                + m_val["val_sig_acc"]
                + m_val["mean_cosine_to_z_beh"]
                + 0.5 * m_val["within_category_retrieval_top1"]
            )
            mark = ""
            if score > best_val:
                best_val = score
                flat = _flatten_params(model.parameters())
                mx.eval(*flat.values())
                best_weights = [(k, mx.array(v)) for k, v in flat.items()]
                mark = " [best]"
            print(
                f"[{tag}] ep {epoch:2d}/{epochs}: loss={avg_loss:.4f} "
                f"tok={m_val['val_token_acc']:.4f} sig={m_val['val_sig_acc']:.4f} "
                f"cos={m_val['mean_cosine_to_z_beh']:.4f} "
                f"ret@1={m_val['within_category_retrieval_top1']:.4f} "
                f"dL2={m_val['delta_l2_vs_random_pct']:.1f}%{mark}"
            )

    if best_weights is not None:
        model.load_weights(best_weights)
        mx.eval(model.parameters())

    if save_path is not None:
        save_path.parent.mkdir(parents=True, exist_ok=True)
        meta = {
            "arch": ADAPTER_ARCH,
            "d_in": str(d_in),
            "d_hid": str(CONTEXTUAL_D_HID),
            "z_dim": str(Z_DIM),
            "max_sigs": str(MAX_TYPED_SIGS),
            "num_parts": str(BRIDGE_NUM_PARTS),
            "source_model": "Qwen2.5-Coder-0.5B-Instruct-4bit",
            "source_layer": layer_key,
            "pooling": _pooling_name(layer_key),
            "block_rms_norm": str(
                layer_key in ("layer_12_mean_last", "layer_0_12_mean_last")
            ).lower(),
        }
        save_safetensors(_flatten_params(model.parameters()), save_path, metadata=meta, dtype="f32")
        quantize_file_hybrid_f16(save_path)

    return model, {
        "val": _evaluate_grounding_cached(model, val_rows, val_h, enc, dec, part_mask_row),
        "bench_zero_shot": (
            _evaluate_grounding_cached(model, bench_rows, bench_h, enc, dec, part_mask_row)
            if bench_rows
            else {}
        ),
    }


def _eval_adapter_end_to_end(
    *,
    adapter_path: Path,
    extractor: Qwen25CoderExtractor,
    layer_key: str,
    binary: Path,
    plb_suite: dict[str, Any],
    order_tasks: list[dict[str, Any]],
) -> dict[str, Any]:
    zs_tasks = list(plb_suite["zero_shot_tasks"])
    dis_tasks = list(plb_suite["disambiguation_tasks"])
    zs_feats = extractor.extract_batch_layers([str(t["prompt"]) for t in zs_tasks], batch_size=32)[
        layer_key
    ]
    dis_feats = extractor.extract_batch_layers(
        [str(t["prompt"]) for t in dis_tasks], batch_size=32
    )[layer_key]
    ord_feats = extractor.extract_batch_layers(
        [str(t["prompt"]) for t in order_tasks], batch_size=32
    )[layer_key]

    zs_valid = 0
    zs_hidden = 0
    zs_exact = 0
    dis_ok = 0
    ord_ok = 0

    with ManifoldClient(binary=binary) as mc:
        for i, t in enumerate(zs_tasks):
            try:
                res = mc.synth(
                    hidden_state=zs_feats[i].tolist(),
                    adapter_weights=adapter_path,
                    param_types=t["param_types"],
                    result_type=t["result_type"],
                    locals=t["locals"] or None,
                    memory_pages=t["memory_pages"],
                )
                mod = res.get("module")
                if bool(res.get("ok")) and int(res.get("wasm_bytes", 0)) > 0 and mod:
                    zs_valid += 1
                    if _check_hidden_cases(mc, mod, t["hidden_cases"]):
                        zs_hidden += 1
                    if mod.get("func", {}).get("body") == t["ref_ir"]["func"]["body"]:
                        zs_exact += 1
            except ManifoldError:
                pass

        for i, t in enumerate(dis_tasks):
            try:
                res = mc.synth(
                    typed_cases=t["public_cases"],
                    hidden_state=dis_feats[i].tolist(),
                    adapter_weights=adapter_path,
                    param_types=t["param_types"],
                    result_type=t["result_type"],
                    locals=t["locals"] or None,
                    memory_pages=t["memory_pages"],
                    smc_particles=24,
                    pop_size=32,
                    max_iters=6,
                    seed=42,
                )
                mod = res.get("module")
                if (
                    res.get("ok")
                    and isinstance(mod, dict)
                    and _check_hidden_cases(mc, mod, t["hidden_cases"])
                ):
                    dis_ok += 1
            except ManifoldError:
                pass

        for i, t in enumerate(order_tasks):
            try:
                res = mc.synth(
                    hidden_state=ord_feats[i].tolist(),
                    adapter_weights=adapter_path,
                    param_types=t["param_types"],
                    result_type=t["result_type"],
                )
                mod = res.get("module")
                if (
                    res.get("ok")
                    and isinstance(mod, dict)
                    and _check_hidden_cases(mc, mod, t["hidden_cases"])
                ):
                    ord_ok += 1
            except ManifoldError:
                pass

    return {
        "zero_shot_total": len(zs_tasks),
        "zero_shot_valid_wasm": zs_valid,
        "zero_shot_hidden_solved": zs_hidden,
        "zero_shot_hidden_rate": round(zs_hidden / max(len(zs_tasks), 1), 4),
        "zero_shot_exact_ir": zs_exact,
        "disambiguation_total": len(dis_tasks),
        "disambiguation_solved": dis_ok,
        "disambiguation_rate": round(dis_ok / max(len(dis_tasks), 1), 4),
        "order_sensitivity_total": len(order_tasks),
        "order_sensitivity_solved": ord_ok,
        "order_sensitivity_rate": round(ord_ok / max(len(order_tasks), 1), 4),
    }


def _emit_parity_fixture(
    model: LatentProjectorMLX,
    extractor: Qwen25CoderExtractor,
    winning_layer: str,
    out_path: Path,
) -> None:
    prompts = [
        ("i32_core", "Subtract y from x for signed 32-bit integers x and y."),
        ("typed_i64", "Sign-extend two i32 arguments to i64 and return their 64-bit sum."),
        ("typed_f32", "Compute the square x * x of an f32 floating-point number."),
        ("memory_i32", "Load two adjacent i32 words from linear memory at base+0 and base+4."),
        ("loop_i32", "Run a 4-iteration countdown loop subtracting 2 from x each step."),
        ("i32_core", "Multiply signed 32-bit integer x by 2 and add 1."),
    ]
    h_vecs = extractor.extract_batch_layers([p for _, p in prompts], batch_size=8)[winning_layer]
    samples = []
    with mx.stream(mx.cpu):
        for i, (cat, text) in enumerate(prompts):
            h_vec = h_vecs[i]
            z_whole, parts, sig_logits = model(mx.array(h_vec[None, :]), training=False)
            mx.eval(z_whole, parts, sig_logits)
            sl = [round(float(v), 7) for v in sig_logits[0].tolist()]
            pred_sid = int(max(range(len(sl)), key=lambda j: sl[j]))
            samples.append(
                {
                    "category": cat,
                    "prompt": text,
                    "source_layer": winning_layer,
                    "hidden_state": [round(float(v), 7) for v in h_vec.tolist()],
                    "predicted_sig_id": pred_sid,
                    "sig_logits": sl,
                    "z_whole": [round(float(v), 7) for v in z_whole[0].tolist()],
                    "parts": [[round(float(v), 7) for v in row] for row in parts[0].tolist()],
                }
            )
    doc = {
        "schema_version": 1,
        "arch": ADAPTER_ARCH,
        "source_model": "Qwen2.5-Coder-0.5B-Instruct-4bit",
        "source_layer": winning_layer,
        "pooling": _pooling_name(winning_layer),
        "d_in": LAYER_DIMS[winning_layer],
        "d_hid": model.fc1.weight.shape[0],
        "block_rms_norm": winning_layer in ("layer_12_mean_last", "layer_0_12_mean_last"),
        "samples": samples,
    }
    serialized = json.dumps(doc, indent=2) + "\n"
    if ("/" + "Users/") in serialized or ("/" + "home/") in serialized:
        raise AssertionError("Detected absolute user path in parity fixture")
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(serialized, encoding="utf-8")


def _load_adapter_h16(path: Path, d_in: int) -> tuple[LatentProjectorMLX, str]:
    loaded = mx.load(str(path), return_metadata=True)
    if isinstance(loaded, tuple):
        tensors, meta = loaded
    else:
        tensors, meta = loaded, {}
    model = LatentProjectorMLX(
        d_in=int(meta.get("d_in", d_in)),
        d_hid=int(meta.get("d_hid", CONTEXTUAL_D_HID)),
        z_dim=int(meta.get("z_dim", Z_DIM)),
        max_sigs=int(meta.get("max_sigs", MAX_TYPED_SIGS)),
        num_parts=int(meta.get("num_parts", BRIDGE_NUM_PARTS)),
    )
    model.load_weights([(k, v.astype(mx.float32)) for k, v in tensors.items()])
    mx.eval(model.parameters())
    return model, str(meta.get("source_layer", "layer_12_last"))


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Train & ablate contextual Qwen2.5-Coder-0.5B adapters on MLX."
    )
    parser.add_argument("--qwen-dir", type=Path, default=QWEN25_DIR_DEFAULT)
    parser.add_argument(
        "--corpus-dir", type=Path, default=ROOT / "mlx" / "data" / "typed_corpus_v5"
    )
    parser.add_argument(
        "--enc", type=Path, default=ROOT / "models" / "typed_spec_encoder_v1.safetensors"
    )
    parser.add_argument(
        "--dec", type=Path, default=ROOT / "models" / "typed_decoder_v2.safetensors"
    )
    parser.add_argument(
        "--out", type=Path, default=ROOT / "models" / "llm_contextual_adapter_v1.safetensors"
    )
    parser.add_argument(
        "--parity-out",
        type=Path,
        default=ROOT / "benchmarks" / "fixtures" / "llm_contextual_adapter_parity.json",
    )
    parser.add_argument(
        "--results-out",
        type=Path,
        default=ROOT / "benchmarks" / "results" / "llm_contextual_adapter_v1_results.json",
    )
    parser.add_argument("--binary", type=Path, default=ROOT / "target" / "release" / "manifold")
    parser.add_argument("--max-per-cat", type=int, default=2500)
    parser.add_argument("--epochs", type=int, default=20)
    parser.add_argument("--batch-size", type=int, default=128)
    parser.add_argument("--lr", type=float, default=6e-4)
    parser.add_argument("--control-epochs", type=int, default=10)
    parser.add_argument("--sanity-only", action="store_true")
    parser.add_argument("--emit-parity-only", action="store_true")
    args = parser.parse_args()

    t0 = time.perf_counter()
    ext = Qwen25CoderExtractor(args.qwen_dir)
    if args.emit_parity_only:
        parity_model, win_layer = _load_adapter_h16(args.out, ext.d_model)
        _emit_parity_fixture(parity_model, ext, win_layer, args.parity_out)
        manifest = update_model_manifest(ROOT)
        print(f"Emitted parity ({win_layer}) -> {args.parity_out}, manifest -> {manifest}")
        return
    sanity = run_sanity_checks(ext)
    if args.sanity_only:
        t_bench0 = time.perf_counter()
        sample_p = [f"Add {i} to signed 32-bit integer x and return x + {i}." for i in range(64)]
        _ = ext.extract_batch_layers(sample_p, batch_size=64)
        dt = time.perf_counter() - t_bench0
        print(
            f"Sanity OK! 64-prompt 12-layer extraction took {dt:.2f}s ({64 / dt:.1f} prompts/sec)"
        )
        return

    enc, dec = load_typed_models(args.enc, args.dec)
    mx.eval(enc.parameters(), dec.parameters())

    order_tasks = build_order_sensitivity_suite()
    plb_suite = json.loads(
        (ROOT / "benchmarks" / "prompt_latent_bench_v1" / "suite.json").read_text(encoding="utf-8")
    )
    extra_prompts = {str(t["prompt"]) for t in order_tasks}

    corpus_by_cat, comp_by_cat, filtered = _load_training_pools(
        args.corpus_dir, max_corpus_per_cat=args.max_per_cat
    )
    order_comp = _build_order_contrast_training_rows(extra_prompts)
    train_corpus: dict[str, list[dict[str, Any]]] = {}
    train_comp: dict[str, list[dict[str, Any]]] = {}
    val_rows: list[dict[str, Any]] = []
    prompt_rng = random.Random(2026)

    for c in CATEGORIES:
        cp_items = [x for x in comp_by_cat[c] if str(x["prompt"]) not in extra_prompts]
        cr_items = [x for x in corpus_by_cat[c] if str(x["prompt"]) not in extra_prompts]
        # Assign fresh diverse verbalizations across 50% of corpus rows before batched caching.
        prepared_cr = []
        for idx, it in enumerate(cr_items):
            p_txt = (
                str(it["prompt"])
                if (idx % 2 == 0)
                else verbalize_program(
                    it["category"],
                    it["tok_names"],
                    it["param_types"],
                    it["result_type"],
                    it["has_memory"],
                    prompt_rng,
                    hint_name=it.get("hint_name"),
                )
            )
            if p_txt not in extra_prompts:
                prepared_cr.append({**it, "prompt": p_txt})
        n_v_cp = max(4, len(cp_items) // 10) if len(cp_items) > 10 else 0
        n_v_cr = max(32, len(prepared_cr) // 20)
        val_rows.extend(cp_items[:n_v_cp])
        val_rows.extend(prepared_cr[:n_v_cr])
        train_comp[c] = [*cp_items[n_v_cp:], *order_comp[c]]
        train_corpus[c] = prepared_cr[n_v_cr:]

    bench_rows = _rows_from_prompt_latent_bench(enc)
    all_rows = (
        [r for rows in train_corpus.values() for r in rows]
        + [r for rows in train_comp.values() for r in rows]
        + val_rows
        + bench_rows
    )
    unique_prompts = sorted({str(r["prompt"]) for r in all_rows})
    print(
        f"Extracting {LAYER_KEYS} for {len(unique_prompts)} "
        f"unique prompts (filtered_bench_leaks={filtered}, order_contrast={sum(len(v) for v in order_comp.values())})..."
    )
    t_ext0 = time.perf_counter()
    ext_map = ext.extract_batch_layers(unique_prompts, batch_size=64)
    print(f"Extraction finished in {time.perf_counter() - t_ext0:.1f}s")

    caches: dict[str, dict[str, np.ndarray]] = {
        lk: {p: ext_map[lk][i] for i, p in enumerate(unique_prompts)} for lk in LAYER_KEYS
    }
    val_h_by_layer = {
        lk: np.stack([caches[lk][str(r["prompt"])] for r in val_rows], axis=0) for lk in LAYER_KEYS
    }
    bench_h_by_layer = {
        lk: np.stack([caches[lk][str(r["prompt"])] for r in bench_rows], axis=0)
        for lk in LAYER_KEYS
    }

    tmp_dir = Path("/tmp/vc-contextual-ablation")
    tmp_dir.mkdir(parents=True, exist_ok=True)
    ablation_models: dict[str, LatentProjectorMLX] = {}
    ablation_paths: dict[str, Path] = {}
    ablation_reports: dict[str, dict[str, Any]] = {}

    for lk in LAYER_KEYS:
        d_in_lk = LAYER_DIMS[lk]
        cand_p = tmp_dir / f"{lk}.safetensors"
        model_lk, metrics_lk = _train_layer_adapter(
            layer_key=lk,
            d_in=d_in_lk,
            train_corpus=train_corpus,
            train_comp=train_comp,
            val_rows=val_rows,
            val_h=val_h_by_layer[lk],
            bench_rows=bench_rows,
            bench_h=bench_h_by_layer[lk],
            prompt_cache=caches[lk],
            enc=enc,
            dec=dec,
            epochs=args.epochs,
            batch_size=args.batch_size,
            lr=args.lr,
            save_path=cand_p,
        )
        e2e_lk = _eval_adapter_end_to_end(
            adapter_path=cand_p,
            extractor=ext,
            layer_key=lk,
            binary=args.binary,
            plb_suite=plb_suite,
            order_tasks=order_tasks,
        )
        ablation_models[lk] = model_lk
        ablation_paths[lk] = cand_p
        ablation_reports[lk] = {**metrics_lk, "d_in": d_in_lk, "end_to_end": e2e_lk}
        print(f"Layer `{lk}` ({d_in_lk}-d) E2E: {e2e_lk}")

    # Pick winning contextual representation by joint PLB zero-shot + order sensitivity.
    contextual_cands = (
        "layer_12_last",
        "layer_12_mean",
        "layer_12_mean_last",
        "layer_0_12_mean_last",
    )
    winning_layer = max(
        contextual_cands,
        key=lambda lk: (
            ablation_reports[lk]["end_to_end"]["zero_shot_hidden_solved"]
            + ablation_reports[lk]["end_to_end"]["order_sensitivity_solved"],
            ablation_reports[lk]["end_to_end"]["zero_shot_hidden_solved"],
            ablation_reports[lk]["end_to_end"]["disambiguation_solved"],
            ablation_reports[lk]["val"]["within_category_retrieval_top1"],
        ),
    )

    _, scr_metrics = _train_layer_adapter(
        layer_key=winning_layer,
        d_in=LAYER_DIMS[winning_layer],
        train_corpus=train_corpus,
        train_comp=train_comp,
        val_rows=val_rows,
        val_h=val_h_by_layer[winning_layer],
        bench_rows=bench_rows,
        bench_h=bench_h_by_layer[winning_layer],
        prompt_cache=caches[winning_layer],
        enc=enc,
        dec=dec,
        epochs=args.control_epochs,
        batch_size=args.batch_size,
        lr=args.lr,
        save_path=None,
        scramble_seed=4242,
    )

    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_bytes(ablation_paths[winning_layer].read_bytes())
    win_dim = LAYER_DIMS[winning_layer]
    parity_model, _ = _load_adapter_h16(args.out, win_dim)
    _emit_parity_fixture(parity_model, ext, winning_layer, args.parity_out)
    manifest: Any = None
    if args.out.resolve().parent == (ROOT / "models").resolve():
        manifest = update_model_manifest(ROOT)

    report = {
        "schema_version": 1,
        "name": "Qwen25_Coder_05B_Contextual_LatentAdapter_v1",
        "arch": ADAPTER_ARCH,
        "source_model": "Qwen2.5-Coder-0.5B-Instruct-4bit",
        "d_in": win_dim,
        "d_hid": CONTEXTUAL_D_HID,
        "z_dim": Z_DIM,
        "winning_contextual_layer": winning_layer,
        "unique_prompts_extracted": len(unique_prompts),
        "filtered_bench_leaks": filtered,
        "sanity": sanity,
        "layer_ablation": ablation_reports,
        "scrambled_control": {
            "layer": winning_layer,
            "control_epochs": args.control_epochs,
            **scr_metrics,
        },
    }
    serialized = json.dumps(report, indent=2) + "\n"
    if ("/" + "Users/") in serialized or ("/" + "home/") in serialized:
        raise AssertionError("Detected absolute user path in contextual adapter report")
    args.results_out.parent.mkdir(parents=True, exist_ok=True)
    args.results_out.write_text(serialized, encoding="utf-8")

    print(
        f"Saved winning contextual adapter `{winning_layer}` -> {args.out} "
        f"({args.out.stat().st_size / (1024 * 1024):.2f} MB), parity -> {args.parity_out}, "
        f"manifest -> {manifest} in {time.perf_counter() - t0:.1f}s"
    )


if __name__ == "__main__":
    main()
