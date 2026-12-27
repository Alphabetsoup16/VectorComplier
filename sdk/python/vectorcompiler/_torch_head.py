"""Optional, single-request Torch inference matching the standalone Qwen3 evaluator."""

from __future__ import annotations

from collections.abc import Callable
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn as nn  # type: ignore[import-not-found]
import torch.nn.functional as F  # type: ignore[import-not-found]

from .neural import TYPED_BOS_ID, vocab_for_version

ALL_TARGETS = ("q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj")
MLP_PROJS = frozenset(("gate_proj", "up_proj", "down_proj"))


def _rotate_half(x: torch.Tensor) -> torch.Tensor:
    return torch.cat((-x[..., x.shape[-1] // 2 :], x[..., : x.shape[-1] // 2]), dim=-1)


def _repeat_kv(x: torch.Tensor, n_rep: int) -> torch.Tensor:
    if n_rep == 1:
        return x
    b, nkv, t, hd = x.shape
    return x[:, :, None, :, :].expand(b, nkv, n_rep, t, hd).reshape(b, nkv * n_rep, t, hd)


class _DepthAwareNativeHead(nn.Module):
    """Upper-layer LoRA + native Macro-IR v4 (160) / v5 (172) Wasm head."""

    def __init__(
        self,
        base_model: Any,
        *,
        layer_split: int,
        rank: int = 32,
        alpha: float = 64.0,
        num_think: int = 8,
        ir_vocab_version: str,
        device: torch.device,
        act_dtype: torch.dtype = torch.bfloat16,
    ) -> None:
        super().__init__()
        self.inner = base_model.model
        self.layer_split = int(layer_split)
        self.n_layers = int(base_model.config.num_hidden_layers)
        self.d_model = int(base_model.config.hidden_size)
        self.n_heads = int(base_model.config.num_attention_heads)
        self.n_kv_heads = int(base_model.config.num_key_value_heads)
        self.head_dim = int(getattr(base_model.config, "head_dim", self.d_model // self.n_heads))
        self.num_think = int(num_think)
        self.rank = int(rank)
        self.alpha = float(alpha)
        self.scale = self.alpha / float(self.rank)

        self.device = device
        self.act_dtype = act_dtype
        self.vocab_size = len(vocab_for_version(ir_vocab_version))
        self.ir_vocab_version = ir_vocab_version

        self.wasm_emb = nn.Embedding(self.vocab_size, self.d_model)
        self.sig_emb = nn.Embedding(8, self.d_model)
        self.wasm_head = nn.Linear(self.d_model, self.vocab_size)
        nn.init.normal_(self.wasm_emb.weight, std=0.02)
        nn.init.normal_(self.sig_emb.weight, std=0.02)
        nn.init.normal_(self.wasm_head.weight, std=0.02)
        nn.init.zeros_(self.wasm_head.bias)
        self.emb_scale = nn.Parameter(torch.ones(1))
        self.think_emb = (
            nn.Parameter(torch.randn(self.num_think, self.d_model) * 0.02)
            if self.num_think > 0
            else None
        )

        self.loras = nn.ModuleDict()
        for li in range(self.layer_split, self.n_layers):
            layer = self.inner.layers[li]
            for proj in ALL_TARGETS:
                mod = getattr(layer.mlp if proj in MLP_PROJS else layer.self_attn, proj)
                a = nn.Linear(mod.in_features, self.rank, bias=False)
                b = nn.Linear(self.rank, mod.out_features, bias=False)
                nn.init.normal_(a.weight, std=0.02)
                nn.init.zeros_(b.weight)
                self.loras[f"l{li}_{proj}"] = nn.Sequential(a, b)
        self.to(device)

    def load_mlx_compatible_safetensors(
        self,
        path: Path,
    ) -> None:
        """Require a complete, exact adapter. Never initialize missing tensors during serving."""
        from safetensors import safe_open  # type: ignore[import-not-found]

        with safe_open(str(path), framework="pt", device="cpu") as fh:
            meta = dict(fh.metadata() or {})
            if (
                int(meta.get("vocab_size", -1)) != self.vocab_size
                or int(meta.get("layer_split", -1)) != self.layer_split
            ):
                raise ValueError("Head vocabulary or layer split mismatch")

            def copy(dst: torch.Tensor, key: str) -> None:
                src = fh.get_tensor(key)
                if key == "emb_scale":
                    src = src.reshape(1)
                if src.shape != dst.shape:
                    raise ValueError(f"Unexpected shape for {key}")
                dst.copy_(src)

            with torch.no_grad():
                copy(self.wasm_emb.weight, "wasm_emb.weight")
                copy(self.wasm_head.weight, "wasm_head.weight")
                copy(self.wasm_head.bias, "wasm_head.bias")
                copy(self.sig_emb.weight, "sig_emb.weight")
                copy(self.emb_scale, "emb_scale")
                if self.think_emb is not None:
                    copy(self.think_emb, "think_emb.weight")
                for li in range(self.layer_split, self.n_layers):
                    for proj in ALL_TARGETS:
                        section = "mlp" if proj in MLP_PROJS else "self_attn"
                        seq = self.loras[f"l{li}_{proj}"]
                        ka = f"layers.{li}.{section}.{proj}.lora_a"
                        kb = f"layers.{li}.{section}.{proj}.lora_b"
                        copy(seq.get_parameter("0.weight"), ka)
                        copy(seq.get_parameter("1.weight"), kb)

    def _proj(self, x: torch.Tensor, li: int, proj: str, base_mod: nn.Module) -> torch.Tensor:
        out: torch.Tensor = base_mod(x)
        lora = self.loras[f"l{li}_{proj}"]
        delta: torch.Tensor = lora(x.float()) * self.scale
        return out + delta.to(out.dtype)

    @torch.no_grad()
    def _prefill_kv(
        self,
        h_prompt: torch.Tensor,
        sig_id: int,
    ) -> tuple[list[tuple[torch.Tensor, torch.Tensor]], np.ndarray, int]:
        hp = h_prompt.to(device=self.device, dtype=self.act_dtype)
        se = (
            self.sig_emb(torch.tensor([sig_id], device=self.device)).unsqueeze(0) * self.emb_scale
        ).to(self.act_dtype)
        bos = (
            self.wasm_emb(torch.tensor([TYPED_BOS_ID], device=self.device)).unsqueeze(0)
            * self.emb_scale
        ).to(self.act_dtype)
        parts = [hp, se]
        if self.think_emb is not None:
            parts.append((self.think_emb.unsqueeze(0) * self.emb_scale).to(self.act_dtype))
        parts.append(bos)
        x = torch.cat(parts, dim=1)
        t_tot = x.shape[1]
        pos = torch.arange(t_tot, device=self.device).unsqueeze(0)
        cos, sin = self.inner.rotary_emb(x, pos)
        cu, su = cos.unsqueeze(1).to(self.act_dtype), sin.unsqueeze(1).to(self.act_dtype)
        kvs: list[tuple[torch.Tensor, torch.Tensor]] = []
        for li in range(self.layer_split, self.n_layers):
            layer = self.inner.layers[li]
            res = x
            hn = layer.input_layernorm(x)
            attn = layer.self_attn
            q = (
                self._proj(hn, li, "q_proj", attn.q_proj)
                .view(1, t_tot, self.n_heads, self.head_dim)
                .transpose(1, 2)
            )
            k = (
                self._proj(hn, li, "k_proj", attn.k_proj)
                .view(1, t_tot, self.n_kv_heads, self.head_dim)
                .transpose(1, 2)
            )
            v = (
                self._proj(hn, li, "v_proj", attn.v_proj)
                .view(1, t_tot, self.n_kv_heads, self.head_dim)
                .transpose(1, 2)
            )
            if getattr(attn, "q_norm", None) is not None:
                q = attn.q_norm(q)
            if getattr(attn, "k_norm", None) is not None:
                k = attn.k_norm(k)
            q = (q * cu) + (_rotate_half(q) * su)
            k = (k * cu) + (_rotate_half(k) * su)
            kvs.append((k, v))
            n_rep = self.n_heads // self.n_kv_heads
            att = F.scaled_dot_product_attention(
                q, _repeat_kv(k, n_rep), _repeat_kv(v, n_rep), is_causal=True
            )
            att = att.transpose(1, 2).contiguous().view(1, t_tot, self.n_heads * self.head_dim)
            x = res + self._proj(att, li, "o_proj", attn.o_proj)
            mn = layer.post_attention_layernorm(x)
            g = F.silu(self._proj(mn, li, "gate_proj", layer.mlp.gate_proj))
            u = self._proj(mn, li, "up_proj", layer.mlp.up_proj)
            x = x + self._proj(g * u, li, "down_proj", layer.mlp.down_proj)
        logits0 = self.wasm_head(self.inner.norm(x[:, -1, :]).float())[0].cpu().numpy()
        return kvs, logits0, t_tot

    @torch.no_grad()
    def _decode_from_kv(
        self,
        init_kvs: list[tuple[torch.Tensor, torch.Tensor]],
        logits0: np.ndarray,
        t_tot: int,
        query: Callable[[list[str]], tuple[list[int], dict[str, Any] | None]],
        max_seq_len: int,
    ) -> tuple[list[str], dict[str, Any] | None]:
        kvs = list(init_kvs)
        logits = logits0

        tok_names: list[str] = []
        offset = t_tot
        for _ in range(max_seq_len):
            valid_ids, _ = query(tok_names)
            if not valid_ids:
                break
            best_id = max(valid_ids, key=lambda v: float(logits[v]))

            tname = vocab_for_version(self.ir_vocab_version)[best_id]
            tok_names.append(tname)
            if tname == "return":
                break
            step_x = (
                self.wasm_emb(torch.tensor([[best_id]], device=self.device)) * self.emb_scale
            ).to(self.act_dtype)
            pos1 = torch.tensor([[offset]], device=self.device)
            c1, s1 = self.inner.rotary_emb(step_x, pos1)
            cu1, su1 = c1.unsqueeze(1).to(self.act_dtype), s1.unsqueeze(1).to(self.act_dtype)
            new_kvs = []
            for idx, li in enumerate(range(self.layer_split, self.n_layers)):
                layer = self.inner.layers[li]
                res = step_x
                hn = layer.input_layernorm(step_x)
                attn = layer.self_attn
                q = (
                    self._proj(hn, li, "q_proj", attn.q_proj)
                    .view(1, 1, self.n_heads, self.head_dim)
                    .transpose(1, 2)
                )
                k = (
                    self._proj(hn, li, "k_proj", attn.k_proj)
                    .view(1, 1, self.n_kv_heads, self.head_dim)
                    .transpose(1, 2)
                )
                v = (
                    self._proj(hn, li, "v_proj", attn.v_proj)
                    .view(1, 1, self.n_kv_heads, self.head_dim)
                    .transpose(1, 2)
                )
                if getattr(attn, "q_norm", None) is not None:
                    q = attn.q_norm(q)
                if getattr(attn, "k_norm", None) is not None:
                    k = attn.k_norm(k)
                q = (q * cu1) + (_rotate_half(q) * su1)
                k = (k * cu1) + (_rotate_half(k) * su1)
                pk, pv = kvs[idx]
                k = torch.cat([pk, k], dim=2)
                v = torch.cat([pv, v], dim=2)
                new_kvs.append((k, v))
                n_rep = self.n_heads // self.n_kv_heads
                att = F.scaled_dot_product_attention(
                    q, _repeat_kv(k, n_rep), _repeat_kv(v, n_rep), is_causal=False
                )
                att = att.transpose(1, 2).contiguous().view(1, 1, self.n_heads * self.head_dim)
                step_x = res + self._proj(att, li, "o_proj", attn.o_proj)
                mn = layer.post_attention_layernorm(step_x)
                g = F.silu(self._proj(mn, li, "gate_proj", layer.mlp.gate_proj))
                u = self._proj(mn, li, "up_proj", layer.mlp.up_proj)
                step_x = step_x + self._proj(g * u, li, "down_proj", layer.mlp.down_proj)
            kvs = new_kvs
            offset += 1
            logits = self.wasm_head(self.inner.norm(step_x[:, 0, :]).float())[0].cpu().numpy()
        _, mod = query(tok_names)
        return tok_names, mod
