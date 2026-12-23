"""Read hidden states from a local Qwen backbone with MLX."""

from __future__ import annotations

import gc
import json
import math
import re
from pathlib import Path
from typing import Any

import mlx.core as mx
import mlx.nn as nn
import numpy as np
from vectorcompiler.mlx_runtime import load_safetensors_selective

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
