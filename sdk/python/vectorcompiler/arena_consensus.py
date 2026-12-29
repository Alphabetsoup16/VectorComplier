"""Public inference-only loader and fast stacked KV-cache consensus runner for Direct Arena v2.

Loads SHA-256-verified `ArenaDirectV2Head` ensembles over frozen `Qwen/Qwen3-14B`
hidden-state taps (`[13, 26, 38]`) and runs exact canonical 3-head consensus with
forced-token chunking and monotone step-wise early exit (`float32` default).
"""

from __future__ import annotations

import hashlib
import json
import math
import time
from pathlib import Path
from typing import Any

from .arena_direct_v2 import (
    DIRECT_ABSTAIN_ID,
    DIRECT_BOS_ID,
    DIRECT_MAX_SEQ_LEN,
    DIRECT_PAD_ID,
    DIRECT_VOCAB_SIZE,
    TARGET_VERSION_V2,
    decode_tokens_to_direct_v2,
    legal_next_direct_v2_tokens,
)
from .arena_direct_v3 import (
    DIRECT_V3_ABSTAIN_ID,
    DIRECT_V3_BOS_ID,
    DIRECT_V3_MAX_SEQ_LEN,
    DIRECT_V3_PAD_ID,
    DIRECT_V3_VOCAB_SIZE,
    TARGET_VERSION_V3,
    decode_tokens_to_direct_v3,
    legal_next_direct_v3_tokens,
)

ARENA_DIRECT_V2_PUBLIC_RELEASE: dict[str, Any] = {
    "repo_id": "swolf616/vectorcompiler",
    "hf_revision": "95c01e041d5eed433749309f2f6d3aaf835fa86a",
    "manifest_file": "qwen3_14b_arena_direct_v2_consensus.json",
    "model_id": "Qwen/Qwen3-14B",
    "layer_indices": [13, 26, 38],
    "pinned_operating_point": {
        "tau_prob": 0.97,
        "tau_margin": 0.0,
        "dtype": "float32",
        "early_exit": True,
    },
    "heads": [
        {
            "file": "qwen3_14b_arena_direct_v2_s146.safetensors",
            "seed": 146,
            "sha256": "6f3894e7dff14412df47366953cdb0e522413313344b6ec0a4138bf75e52fe03",
            "bytes": 36629424,
        },
        {
            "file": "qwen3_14b_arena_direct_v2_s246.safetensors",
            "seed": 246,
            "sha256": "1a6da39fa2fd55215b7208ea0a11dd3e3c120228e67210846a5d479189df7aa0",
            "bytes": 36629424,
        },
        {
            "file": "qwen3_14b_arena_direct_v2_s346.safetensors",
            "seed": 346,
            "sha256": "2d60a5e818a58a91c5dbed653e0c259a4616eb81ce299f615ddbd2cd56f9d60f",
            "bytes": 36629424,
        },
    ],
}

ARENA_DIRECT_V3_PUBLIC_RELEASE: dict[str, Any] = {
    "repo_id": "swolf616/vectorcompiler",
    "hf_revision": "fdf76479cb5ff63d215737e6b2ae9ba6799483a3",
    "manifest_file": "qwen3_14b_arena_direct_v3_consensus.json",
    "model_id": "Qwen/Qwen3-14B",
    "backbone_revision": "40c069824f4251a91eefaf281ebe4c544efd3e18",
    "layer_indices": [13, 26, 38],
    "calibration": {
        "prompt_only_temperatures": [1.186536, 1.300305, 1.244089],
        "interface_given_temperatures": [1.231119, 1.340556, 1.290784],
    },
    "pinned_operating_point": {
        "policy_name": "cal_p95_jsd05",
        "temperatures": [1.186536, 1.300305, 1.244089],
        "tau_cal_prob": 0.95,
        "tau_max_jsd": 0.05,
        "tau_abstain": 0.05,
        "tau_prob": 0.0,
        "tau_margin": 0.0,
        "tau_logit_margin": 0.0,
        "tau_mean_cal_logp": -1000000000.0,
        "dtype": "float32",
        "early_exit": True,
    },
    "heads": [
        {
            "file": "qwen3_14b_arena_direct_v3_s146.safetensors",
            "seed": 146,
            "sha256": "9a7da2857f98ff23471d4755b3a66868babc1780f24f1671eb6f7d2f9b56243f",
            "bytes": 36667884,
        },
        {
            "file": "qwen3_14b_arena_direct_v3_s246.safetensors",
            "seed": 246,
            "sha256": "2f7244c1e9394a466e8067a4a5082955a05f75f77767f71ec73a2da2b8179841",
            "bytes": 36667884,
        },
        {
            "file": "qwen3_14b_arena_direct_v3_s346.safetensors",
            "seed": 346,
            "sha256": "bd9f845600a8870ca91402f62cbd80ef2a0691eeafa65b55f7a02d6c57c8637b",
            "bytes": 36667884,
        },
    ],
}


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def build_arena_direct_v2_head(
    dim_in: int,
    n_taps: int,
    *,
    d_model: int = 320,
    n_layers: int = 6,
    nhead: int = 8,
    dim_feedforward: int = 640,
) -> Any:
    """Build an `ArenaDirectV2Head` PyTorch decoder module (requires optional `torch`)."""
    import torch
    import torch.nn as nn  # type: ignore[import-not-found]
    import torch.nn.functional as F  # type: ignore[import-not-found]

    class ArenaDirectV2Head(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.dim_in = dim_in
            self.n_taps = n_taps
            self.d_model = d_model
            self.n_layers = n_layers
            self.nhead = nhead
            self.dim_feedforward = dim_feedforward
            self.lns = nn.ModuleList([nn.LayerNorm(dim_in) for _ in range(n_taps)])
            self.layer_logits = nn.Parameter(torch.zeros(n_taps))
            self.enc_proj = nn.Linear(dim_in, d_model)
            self.tok_emb = nn.Embedding(DIRECT_VOCAB_SIZE, d_model)
            self.pos_emb = nn.Embedding(DIRECT_MAX_SEQ_LEN, d_model)
            layer = nn.TransformerDecoderLayer(
                d_model=d_model,
                nhead=nhead,
                dim_feedforward=dim_feedforward,
                dropout=0.05,
                batch_first=True,
                norm_first=True,
            )
            self.dec = nn.TransformerDecoder(layer, num_layers=n_layers)
            self.ln_f = nn.LayerNorm(d_model)
            self.lm_head = nn.Linear(d_model, DIRECT_VOCAB_SIZE)

        def encode_memory(self, enc_stack: Any) -> Any:
            ws = F.softmax(self.layer_logits, dim=0)
            fused = torch.zeros_like(enc_stack[:, 0])
            for k in range(self.n_taps):
                fused = fused + ws[k] * self.lns[k](enc_stack[:, k])
            return self.enc_proj(fused)

        def decode_from_memory(self, tgt_ids: Any, mem: Any, enc_pad_mask: Any) -> Any:
            seq_t = tgt_ids.shape[1]
            pos = torch.arange(seq_t, device=tgt_ids.device).unsqueeze(0)
            x = self.tok_emb(tgt_ids) + self.pos_emb(pos)
            causal_mask = torch.triu(
                torch.ones(seq_t, seq_t, dtype=torch.bool, device=tgt_ids.device),
                diagonal=1,
            )
            h = self.dec(x, mem, tgt_mask=causal_mask, memory_key_padding_mask=enc_pad_mask)
            return self.lm_head(self.ln_f(h))

        def forward(self, enc_stack: Any, enc_pad_mask: Any, tgt_ids: Any) -> Any:
            return self.decode_from_memory(tgt_ids, self.encode_memory(enc_stack), enc_pad_mask)

    return ArenaDirectV2Head()


def load_arena_direct_v2_checkpoint(
    safetensors_path: str | Path,
    *,
    expected_sha256: str,
    architecture: dict[str, Any],
    device: Any = "cpu",
) -> Any:
    """Verify SHA-256 and load a single `ArenaDirectV2Head` checkpoint for inference."""
    from safetensors.torch import load_file  # type: ignore[import-not-found]

    st_p = Path(safetensors_path)
    actual_sha = _sha256_file(st_p)
    if actual_sha != str(expected_sha256):
        raise ValueError(
            f"SHA-256 mismatch for {st_p.name}: expected {expected_sha256}, got {actual_sha}"
        )
    if int(architecture.get("vocab_size", DIRECT_VOCAB_SIZE)) != DIRECT_VOCAB_SIZE:
        raise ValueError("arena_direct_v2_vocab_mismatch")
    if int(architecture.get("max_seq_len", DIRECT_MAX_SEQ_LEN)) != DIRECT_MAX_SEQ_LEN:
        raise ValueError("arena_direct_v2_max_seq_len_mismatch")
    net = build_arena_direct_v2_head(
        int(architecture["dim_in"]),
        int(architecture["n_taps"]),
        d_model=int(architecture.get("d_model", 320)),
        n_layers=int(architecture.get("n_layers", 6)),
        nhead=int(architecture.get("nhead", 8)),
        dim_feedforward=int(architecture.get("dim_feedforward", 640)),
    )
    net.load_state_dict(load_file(str(st_p), device="cpu"))
    return net.to(device).eval()


def load_arena_direct_v2_consensus(
    manifest_path: str | Path,
    *,
    weights_dir: str | Path | None = None,
    device: Any = "cpu",
    dtype: Any = None,
) -> tuple[FastConsensusArenaV2Runner, dict[str, Any]]:
    """Load a SHA-256-verified consensus manifest into `FastConsensusArenaV2Runner`."""
    mp = Path(manifest_path)
    manifest: dict[str, Any] = json.loads(mp.read_text(encoding="utf-8"))
    if manifest.get("target_version") != TARGET_VERSION_V2:
        raise ValueError("unsupported_arena_direct_v2_manifest_target")
    base_dir = mp.parent if weights_dir is None else Path(weights_dir)
    arch = manifest["architecture"]
    nets = [
        load_arena_direct_v2_checkpoint(
            base_dir / entry["file"],
            expected_sha256=entry["sha256"],
            architecture=arch,
            device=device,
        )
        for entry in manifest["heads"]
    ]
    return FastConsensusArenaV2Runner(nets, dtype=dtype), manifest


def _batched_ln(x: Any, w: Any, b: Any, eps: float = 1e-5) -> Any:
    """Exact LayerNorm over the last dim for `(K, T, D)` tensors with fp32 variance."""
    import torch

    orig_dtype = x.dtype
    xf = x.float()
    mean = xf.mean(dim=-1, keepdim=True)
    var = (xf - mean).square().mean(dim=-1, keepdim=True)
    y = (xf - mean) * torch.rsqrt(var + eps)
    out = y * w.float().unsqueeze(1) + b.float().unsqueeze(1)
    return out.to(orig_dtype) if out.dtype != orig_dtype else out


class FastConsensusArenaV2Runner:
    """Stacked KV-cached `K`-head consensus decoder with forced-token chunking & early exit."""

    def __init__(self, nets: list[Any], *, dtype: Any = None) -> None:
        import torch
        import torch.nn.functional as F

        if not nets:
            raise ValueError("FastConsensusArenaV2Runner requires at least one head")
        ref = nets[0]
        self.k_heads = len(nets)
        self.dim_in = int(ref.dim_in)
        self.n_taps = int(ref.n_taps)
        self.d_model = int(ref.d_model)
        self.n_layers = int(ref.n_layers)
        self.nhead = int(ref.nhead)
        self.d_head = self.d_model // self.nhead
        self.device = next(ref.parameters()).device
        self.dtype = torch.float32 if dtype is None else dtype

        for net in nets:
            net.eval()

        def _stk(getter: Any, *, cast: bool = True) -> Any:
            t = torch.stack([getter(n).detach() for n in nets], dim=0).to(device=self.device)
            return t.to(dtype=self.dtype) if cast else t.float()

        with torch.no_grad():
            self.layer_ws = torch.stack(
                [F.softmax(n.layer_logits.detach().float(), dim=0) for n in nets], dim=0
            ).to(device=self.device)
            self.enc_ln_w = [
                _stk(lambda n, i=i: n.lns[i].weight, cast=False) for i in range(self.n_taps)
            ]
            self.enc_ln_b = [
                _stk(lambda n, i=i: n.lns[i].bias, cast=False) for i in range(self.n_taps)
            ]
            self.enc_proj_w = _stk(lambda n: n.enc_proj.weight.t())
            self.enc_proj_b = _stk(lambda n: n.enc_proj.bias).unsqueeze(1)

            self.tok_emb = _stk(lambda n: n.tok_emb.weight)
            self.pos_emb = _stk(lambda n: n.pos_emb.weight)

            self.layers: list[dict[str, Any]] = []
            for li in range(self.n_layers):
                self.layers.append(
                    {
                        "norm1_w": _stk(lambda n, li=li: n.dec.layers[li].norm1.weight, cast=False),
                        "norm1_b": _stk(lambda n, li=li: n.dec.layers[li].norm1.bias, cast=False),
                        "sa_qkv_w": _stk(
                            lambda n, li=li: n.dec.layers[li].self_attn.in_proj_weight.t()
                        ),
                        "sa_qkv_b": _stk(
                            lambda n, li=li: n.dec.layers[li].self_attn.in_proj_bias
                        ).unsqueeze(1),
                        "sa_out_w": _stk(
                            lambda n, li=li: n.dec.layers[li].self_attn.out_proj.weight.t()
                        ),
                        "sa_out_b": _stk(
                            lambda n, li=li: n.dec.layers[li].self_attn.out_proj.bias
                        ).unsqueeze(1),
                        "norm2_w": _stk(lambda n, li=li: n.dec.layers[li].norm2.weight, cast=False),
                        "norm2_b": _stk(lambda n, li=li: n.dec.layers[li].norm2.bias, cast=False),
                        "ca_q_w": _stk(
                            lambda n, li=li: (
                                n.dec.layers[li].multihead_attn.in_proj_weight[: self.d_model].t()
                            )
                        ),
                        "ca_q_b": _stk(
                            lambda n, li=li: n.dec.layers[li].multihead_attn.in_proj_bias[
                                : self.d_model
                            ]
                        ).unsqueeze(1),
                        "ca_kv_w": _stk(
                            lambda n, li=li: (
                                n.dec.layers[li].multihead_attn.in_proj_weight[self.d_model :].t()
                            )
                        ),
                        "ca_kv_b": _stk(
                            lambda n, li=li: n.dec.layers[li].multihead_attn.in_proj_bias[
                                self.d_model :
                            ]
                        ).unsqueeze(1),
                        "ca_out_w": _stk(
                            lambda n, li=li: n.dec.layers[li].multihead_attn.out_proj.weight.t()
                        ),
                        "ca_out_b": _stk(
                            lambda n, li=li: n.dec.layers[li].multihead_attn.out_proj.bias
                        ).unsqueeze(1),
                        "norm3_w": _stk(lambda n, li=li: n.dec.layers[li].norm3.weight, cast=False),
                        "norm3_b": _stk(lambda n, li=li: n.dec.layers[li].norm3.bias, cast=False),
                        "ff1_w": _stk(lambda n, li=li: n.dec.layers[li].linear1.weight.t()),
                        "ff1_b": _stk(lambda n, li=li: n.dec.layers[li].linear1.bias).unsqueeze(1),
                        "ff2_w": _stk(lambda n, li=li: n.dec.layers[li].linear2.weight.t()),
                        "ff2_b": _stk(lambda n, li=li: n.dec.layers[li].linear2.bias).unsqueeze(1),
                    }
                )

            self.ln_f_w = _stk(lambda n: n.ln_f.weight, cast=False)
            self.ln_f_b = _stk(lambda n: n.ln_f.bias, cast=False)
            self.lm_head_w = _stk(lambda n: n.lm_head.weight.t())
            self.lm_head_b = _stk(lambda n: n.lm_head.bias)

    def encode_prompt_kv(
        self, enc_stack: Any, enc_pad_mask: Any
    ) -> tuple[list[tuple[Any, Any]], Any]:
        """Compute memory `(K, S, D)` and precomputed cross-attention `(K_m, V_m)` for all layers."""
        import torch

        s_len = int(enc_stack.shape[2])
        fused = torch.zeros(
            (self.k_heads, s_len, self.dim_in), dtype=torch.float32, device=self.device
        )
        for ti in range(self.n_taps):
            xt = enc_stack[0, ti].float().unsqueeze(0).expand(self.k_heads, -1, -1)
            normed = _batched_ln(xt, self.enc_ln_w[ti], self.enc_ln_b[ti])
            fused = fused + self.layer_ws[:, ti].view(self.k_heads, 1, 1) * normed
        mem = torch.bmm(fused.to(self.dtype), self.enc_proj_w) + self.enc_proj_b

        cross_kv: list[tuple[Any, Any]] = []
        for lyr in self.layers:
            kv = torch.bmm(mem, lyr["ca_kv_w"]) + lyr["ca_kv_b"]
            k_m, v_m = kv.chunk(2, dim=-1)
            k_m = (
                k_m.view(self.k_heads, s_len, self.nhead, self.d_head).transpose(1, 2).contiguous()
            )
            v_m = (
                v_m.view(self.k_heads, s_len, self.nhead, self.d_head).transpose(1, 2).contiguous()
            )
            cross_kv.append((k_m, v_m))

        mem_mask = None
        if enc_pad_mask is not None and bool(enc_pad_mask.any().item()):
            valid = ~enc_pad_mask[0].bool()
            mem_mask = valid.view(1, 1, 1, s_len).expand(self.k_heads, 1, 1, s_len)
        return cross_kv, mem_mask

    def step_chunk(
        self,
        tokens: list[int],
        start_pos: int,
        self_k: list[Any],
        self_v: list[Any],
        cross_kv: list[tuple[Any, Any]],
        mem_mask: Any,
    ) -> Any:
        """Advance all `K` heads through `tokens` starting at `start_pos`, returning last-step logits `(K, V)`."""
        import torch
        import torch.nn.functional as F

        t_len = len(tokens)
        end_pos = start_pos + t_len
        t_idx = torch.tensor(tokens, dtype=torch.long, device=self.device)
        x = self.tok_emb[:, t_idx, :] + self.pos_emb[:, start_pos:end_pos, :]

        causal = None
        if t_len > 1:
            q_pos = torch.arange(start_pos, end_pos, device=self.device).unsqueeze(1)
            k_pos = torch.arange(0, end_pos, device=self.device).unsqueeze(0)
            causal = k_pos <= q_pos

        for li, lyr in enumerate(self.layers):
            h = _batched_ln(x, lyr["norm1_w"], lyr["norm1_b"])
            qkv = torch.bmm(h, lyr["sa_qkv_w"]) + lyr["sa_qkv_b"]
            q, k, v = qkv.chunk(3, dim=-1)
            q = q.view(self.k_heads, t_len, self.nhead, self.d_head).transpose(1, 2)
            k = k.view(self.k_heads, t_len, self.nhead, self.d_head).transpose(1, 2)
            v = v.view(self.k_heads, t_len, self.nhead, self.d_head).transpose(1, 2)
            self_k[li][:, :, start_pos:end_pos, :] = k
            self_v[li][:, :, start_pos:end_pos, :] = v
            sa = F.scaled_dot_product_attention(
                q,
                self_k[li][:, :, :end_pos, :],
                self_v[li][:, :, :end_pos, :],
                attn_mask=causal,
            )
            sa = sa.transpose(1, 2).contiguous().view(self.k_heads, t_len, self.d_model)
            x = x + torch.bmm(sa, lyr["sa_out_w"]) + lyr["sa_out_b"]

            h2 = _batched_ln(x, lyr["norm2_w"], lyr["norm2_b"])
            cq = torch.bmm(h2, lyr["ca_q_w"]) + lyr["ca_q_b"]
            cq = cq.view(self.k_heads, t_len, self.nhead, self.d_head).transpose(1, 2)
            k_m, v_m = cross_kv[li]
            ca = F.scaled_dot_product_attention(cq, k_m, v_m, attn_mask=mem_mask)
            ca = ca.transpose(1, 2).contiguous().view(self.k_heads, t_len, self.d_model)
            x = x + torch.bmm(ca, lyr["ca_out_w"]) + lyr["ca_out_b"]

            h3 = _batched_ln(x, lyr["norm3_w"], lyr["norm3_b"])
            ff = F.relu(torch.bmm(h3, lyr["ff1_w"]) + lyr["ff1_b"])
            x = x + torch.bmm(ff, lyr["ff2_w"]) + lyr["ff2_b"]

        last = _batched_ln(x[:, -1:, :], self.ln_f_w, self.ln_f_b).squeeze(1)
        return (torch.bmm(last.unsqueeze(1), self.lm_head_w).squeeze(1) + self.lm_head_b).float()

    def decode_consensus_fast(
        self,
        enc_stack: Any,
        enc_pad_mask: Any,
        *,
        prompt: str,
        elem_type: str | None = None,
        n_scalars: int | None = None,
        output_mode: str | None = None,
        tau_prob: float = 0.0,
        tau_margin: float = 0.0,
        early_exit: bool = True,
    ) -> dict[str, Any]:
        """Decode exact K-head canonical consensus with forced-token chunking and early exit."""
        import torch

        abstain_toks = [DIRECT_BOS_ID, DIRECT_ABSTAIN_ID] + [DIRECT_PAD_ID] * (
            DIRECT_MAX_SEQ_LEN - 2
        )
        t0 = time.perf_counter()
        with torch.no_grad():
            cross_kv, mem_mask = self.encode_prompt_kv(enc_stack, enc_pad_mask)
            self_k = [
                torch.empty(
                    (self.k_heads, self.nhead, DIRECT_MAX_SEQ_LEN, self.d_head),
                    dtype=self.dtype,
                    device=self.device,
                )
                for _ in range(self.n_layers)
            ]
            self_v = [
                torch.empty(
                    (self.k_heads, self.nhead, DIRECT_MAX_SEQ_LEN, self.d_head),
                    dtype=self.dtype,
                    device=self.device,
                )
                for _ in range(self.n_layers)
            ]

            seq = [DIRECT_BOS_ID]
            pending = [DIRECT_BOS_ID]
            pending_start = 0
            min_prob = 1.0
            min_margin = 1.0
            sum_logp = [0.0] * self.k_heads
            n_decisions = 0
            max_abstain_prob = 0.0
            decoder_calls = 0

            while len(seq) < DIRECT_MAX_SEQ_LEN:
                pos = len(seq)
                leg = legal_next_direct_v2_tokens(
                    seq,
                    elem_type=elem_type,
                    n_scalars=n_scalars,
                    output_mode=output_mode,
                    prompt=prompt,
                    allow_abstain=(pos == 1),
                )
                if not leg:
                    break
                if len(leg) == 1:
                    seq.append(leg[0])
                    pending.append(leg[0])
                    continue

                logits = (
                    self.step_chunk(pending, pending_start, self_k, self_v, cross_kv, mem_mask)
                    .cpu()
                    .tolist()
                )
                decoder_calls += 1
                pending_start += len(pending)
                pending = []

                chosen_ids: list[int] = []
                step_p: list[float] = []
                step_m: list[float] = []
                for ki in range(self.k_heads):
                    row = logits[ki]
                    ml = max(row[t] for t in leg)
                    ex = {t: math.exp(row[t] - ml) for t in leg}
                    zl = sum(ex.values())
                    if pos == 1:
                        max_abstain_prob = max(
                            max_abstain_prob, float(ex.get(DIRECT_ABSTAIN_ID, 0.0) / zl)
                        )
                    bt = max(leg, key=lambda t: row[t])
                    ps = sorted((v / zl for v in ex.values()), reverse=True)
                    p_top = float(ps[0])
                    m_top = float(ps[0] - (ps[1] if len(ps) > 1 else 0.0))
                    chosen_ids.append(bt)
                    step_p.append(p_top)
                    step_m.append(m_top)
                    sum_logp[ki] += math.log(max(p_top, 1e-12))

                n_decisions += 1
                min_prob = min(min_prob, min(step_p))
                min_margin = min(min_margin, min(step_m))

                disagree = (len(set(chosen_ids)) != 1) or (
                    pos == 1 and chosen_ids[0] == DIRECT_ABSTAIN_ID
                )
                below_tau = (min_prob < tau_prob) or (min_margin < tau_margin)
                if disagree or (early_exit and below_tau):
                    return {
                        "tokens": list(abstain_toks),
                        "program": None,
                        "abstained": True,
                        "agreed": not disagree,
                        "min_step_prob": 0.0 if disagree else float(min_prob),
                        "min_margin": 0.0 if disagree else float(min_margin),
                        "mean_log_prob": -1e9
                        if disagree
                        else float(min(sum_logp) / max(1, n_decisions)),
                        "abstain_prob": float(max_abstain_prob),
                        "dec_ms": (time.perf_counter() - t0) * 1000.0,
                        "early_exit_step": pos,
                        "decoder_calls": decoder_calls,
                    }
                seq.append(chosen_ids[0])
                pending.append(chosen_ids[0])

        try:
            prog = decode_tokens_to_direct_v2(seq)
        except ValueError:
            prog = None
        dec_ms = (time.perf_counter() - t0) * 1000.0
        if prog is None:
            return {
                "tokens": list(abstain_toks),
                "program": None,
                "abstained": True,
                "agreed": False,
                "min_step_prob": 0.0,
                "min_margin": 0.0,
                "mean_log_prob": -1e9,
                "abstain_prob": float(max_abstain_prob),
                "dec_ms": dec_ms,
                "early_exit_step": None,
                "decoder_calls": decoder_calls,
            }
        return {
            "tokens": seq,
            "program": prog,
            "abstained": False,
            "agreed": True,
            "min_step_prob": float(min_prob) if n_decisions else 1.0,
            "min_margin": float(min_margin) if n_decisions else 1.0,
            "mean_log_prob": float(min(sum_logp) / max(1, n_decisions)) if n_decisions else 0.0,
            "abstain_prob": float(max_abstain_prob),
            "dec_ms": dec_ms,
            "early_exit_step": None,
            "decoder_calls": decoder_calls,
        }


class NonfiniteLegalLogit(ValueError):
    """An active decoder decision produced a non-finite legal logit."""


def compute_step_signals(
    logits_by_head: list[list[float]],
    leg: list[int],
    pos: int,
    temperatures: list[float] | tuple[float, ...] | None = None,
) -> dict[str, Any]:
    """Compute raw and temperature-scaled consensus uncertainty signals for one legal step."""
    k_heads = len(logits_by_head)
    if k_heads == 0:
        raise ValueError("compute_step_signals requires at least one head")
    if temperatures is None:
        temps = [1.0] * k_heads
    else:
        temps = [float(t) for t in temperatures]
        if len(temps) != k_heads or any((not math.isfinite(t)) or t <= 0.0 for t in temps):
            raise ValueError(f"invalid temperatures for {k_heads} heads: {temperatures}")

    chosen_ids: list[int] = []
    raw_min_prob = 1.0
    raw_min_margin = 1.0
    raw_logp_by_head: list[float] = []
    min_logit_margin = math.inf
    cal_min_prob = 1.0
    cal_logp_by_head: list[float] = []
    raw_abstain_prob = 0.0
    cal_abstain_prob = 0.0
    cal_probs_all: list[list[float]] = []

    for ki in range(k_heads):
        row = logits_by_head[ki]
        temp = temps[ki]
        leg_vals = [float(row[t]) for t in leg]
        if not all(math.isfinite(v) for v in leg_vals):
            raise NonfiniteLegalLogit(f"nonfinite legal logit at step {pos}, head {ki}")
        sorted_logits = sorted(leg_vals, reverse=True)
        l_gap = float(
            sorted_logits[0] - (sorted_logits[1] if len(sorted_logits) > 1 else sorted_logits[0])
        )
        if not math.isfinite(l_gap):
            raise NonfiniteLegalLogit(f"nonfinite logit margin at step {pos}, head {ki}")
        min_logit_margin = min(min_logit_margin, l_gap)

        ml = sorted_logits[0]
        raw_exps = [math.exp(v - ml) for v in leg_vals]
        raw_z = sum(raw_exps)
        raw_ps = [v / raw_z for v in raw_exps]

        cal_exps = [math.exp((v - ml) / temp) for v in leg_vals]
        cal_z = sum(cal_exps)
        cal_ps = [v / cal_z for v in cal_exps]
        cal_probs_all.append(cal_ps)

        if pos == 1 and DIRECT_V3_ABSTAIN_ID in leg:
            a_idx = leg.index(DIRECT_V3_ABSTAIN_ID)
            raw_abstain_prob = max(raw_abstain_prob, float(raw_ps[a_idx]))
            cal_abstain_prob = max(cal_abstain_prob, float(cal_ps[a_idx]))

        best_idx = max(range(len(leg)), key=lambda j: leg_vals[j])
        chosen_ids.append(leg[best_idx])

        raw_sorted = sorted(raw_ps, reverse=True)
        p_raw = float(raw_sorted[0])
        m_raw = float(raw_sorted[0] - (raw_sorted[1] if len(raw_sorted) > 1 else 0.0))
        raw_min_prob = min(raw_min_prob, p_raw)
        raw_min_margin = min(raw_min_margin, m_raw)
        raw_logp_by_head.append(math.log(max(p_raw, 1e-12)))

        p_cal = float(cal_ps[best_idx])
        cal_min_prob = min(cal_min_prob, p_cal)
        cal_logp_by_head.append(math.log(max(p_cal, 1e-12)))

    if k_heads <= 1 or len(leg) <= 1:
        step_jsd = 0.0
    else:
        mean_h = 0.0
        for ps in cal_probs_all:
            h_k = 0.0
            for p in ps:
                if p > 0.0:
                    h_k -= p * math.log(p)
            mean_h += h_k
        mean_h /= k_heads

        h_mean = 0.0
        for j in range(len(leg)):
            pj = sum(ps[j] for ps in cal_probs_all) / k_heads
            if pj > 0.0:
                h_mean -= pj * math.log(pj)
        step_jsd = max(0.0, float(h_mean - mean_h))

    return {
        "chosen_ids": chosen_ids,
        "raw_min_prob": float(raw_min_prob),
        "raw_min_margin": float(raw_min_margin),
        "raw_logp_by_head": raw_logp_by_head,
        "min_logit_margin": float(min_logit_margin if math.isfinite(min_logit_margin) else 0.0),
        "cal_min_prob": float(cal_min_prob),
        "cal_logp_by_head": cal_logp_by_head,
        "step_jsd": float(step_jsd),
        "raw_abstain_prob": float(raw_abstain_prob),
        "cal_abstain_prob": float(cal_abstain_prob),
    }


def _build_arena_head(
    vocab_size: int,
    max_seq_len: int,
    dim_in: int,
    n_taps: int,
    *,
    d_model: int = 320,
    n_layers: int = 6,
    nhead: int = 8,
    dim_feedforward: int = 640,
) -> Any:
    """Build a multi-tap Transformer decoder head (requires optional `torch`)."""
    import torch
    import torch.nn as nn  # type: ignore[import-not-found]
    import torch.nn.functional as F  # type: ignore[import-not-found]

    class ArenaDirectHead(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.dim_in = dim_in
            self.n_taps = n_taps
            self.d_model = d_model
            self.n_layers = n_layers
            self.nhead = nhead
            self.dim_feedforward = dim_feedforward
            self.lns = nn.ModuleList([nn.LayerNorm(dim_in) for _ in range(n_taps)])
            self.layer_logits = nn.Parameter(torch.zeros(n_taps))
            self.enc_proj = nn.Linear(dim_in, d_model)
            self.tok_emb = nn.Embedding(vocab_size, d_model)
            self.pos_emb = nn.Embedding(max_seq_len, d_model)
            layer = nn.TransformerDecoderLayer(
                d_model=d_model,
                nhead=nhead,
                dim_feedforward=dim_feedforward,
                dropout=0.05,
                batch_first=True,
                norm_first=True,
            )
            self.dec = nn.TransformerDecoder(layer, num_layers=n_layers)
            self.ln_f = nn.LayerNorm(d_model)
            self.lm_head = nn.Linear(d_model, vocab_size)

        def encode_memory(self, enc_stack: Any) -> Any:
            ws = F.softmax(self.layer_logits, dim=0)
            fused = torch.zeros_like(enc_stack[:, 0])
            for k in range(self.n_taps):
                fused = fused + ws[k] * self.lns[k](enc_stack[:, k])
            return self.enc_proj(fused)

        def decode_from_memory(self, tgt_ids: Any, mem: Any, enc_pad_mask: Any) -> Any:
            seq_t = tgt_ids.shape[1]
            pos = torch.arange(seq_t, device=tgt_ids.device).unsqueeze(0)
            x = self.tok_emb(tgt_ids) + self.pos_emb(pos)
            causal_mask = torch.triu(
                torch.ones(seq_t, seq_t, dtype=torch.bool, device=tgt_ids.device),
                diagonal=1,
            )
            h = self.dec(x, mem, tgt_mask=causal_mask, memory_key_padding_mask=enc_pad_mask)
            return self.lm_head(self.ln_f(h))

        def forward(self, enc_stack: Any, enc_pad_mask: Any, tgt_ids: Any) -> Any:
            return self.decode_from_memory(tgt_ids, self.encode_memory(enc_stack), enc_pad_mask)

    return ArenaDirectHead()


def build_arena_direct_v3_head(
    dim_in: int,
    n_taps: int,
    *,
    d_model: int = 320,
    n_layers: int = 6,
    nhead: int = 8,
    dim_feedforward: int = 640,
) -> Any:
    """Build an `ArenaDirectV3` PyTorch decoder module (`V=130`, `L=16`)."""
    return _build_arena_head(
        DIRECT_V3_VOCAB_SIZE,
        DIRECT_V3_MAX_SEQ_LEN,
        dim_in,
        n_taps,
        d_model=d_model,
        n_layers=n_layers,
        nhead=nhead,
        dim_feedforward=dim_feedforward,
    )


def load_arena_direct_v3_checkpoint(
    safetensors_path: str | Path,
    *,
    expected_sha256: str,
    architecture: dict[str, Any],
    device: Any = "cpu",
) -> Any:
    """Verify SHA-256 and load a single `ArenaDirectV3` checkpoint for inference."""
    from safetensors.torch import load_file  # type: ignore[import-not-found]

    st_p = Path(safetensors_path)
    actual_sha = _sha256_file(st_p)
    if actual_sha != str(expected_sha256):
        raise ValueError(
            f"SHA-256 mismatch for {st_p.name}: expected {expected_sha256}, got {actual_sha}"
        )
    if int(architecture.get("vocab_size", DIRECT_V3_VOCAB_SIZE)) != DIRECT_V3_VOCAB_SIZE:
        raise ValueError("arena_direct_v3_vocab_mismatch")
    if int(architecture.get("max_seq_len", DIRECT_V3_MAX_SEQ_LEN)) != DIRECT_V3_MAX_SEQ_LEN:
        raise ValueError("arena_direct_v3_max_seq_len_mismatch")
    net = build_arena_direct_v3_head(
        int(architecture["dim_in"]),
        int(architecture["n_taps"]),
        d_model=int(architecture.get("d_model", 320)),
        n_layers=int(architecture.get("n_layers", 6)),
        nhead=int(architecture.get("nhead", 8)),
        dim_feedforward=int(architecture.get("dim_feedforward", 640)),
    )
    net.load_state_dict(load_file(str(st_p), device="cpu"))
    return net.to(device).eval()


def load_arena_direct_v3_consensus(
    manifest_path: str | Path,
    *,
    weights_dir: str | Path | None = None,
    device: Any = "cpu",
    dtype: Any = None,
) -> tuple[FastConsensusArenaV3Runner, dict[str, Any]]:
    """Load a SHA-256-verified Direct Arena v3 consensus manifest."""
    mp = Path(manifest_path)
    manifest: dict[str, Any] = json.loads(mp.read_text(encoding="utf-8"))
    if manifest.get("target_version") != TARGET_VERSION_V3:
        raise ValueError("unsupported_arena_direct_v3_manifest_target")
    base_dir = mp.parent if weights_dir is None else Path(weights_dir)
    arch = manifest["architecture"]
    nets = [
        load_arena_direct_v3_checkpoint(
            base_dir / entry["file"],
            expected_sha256=entry["sha256"],
            architecture=arch,
            device=device,
        )
        for entry in manifest["heads"]
    ]
    return FastConsensusArenaV3Runner(nets, dtype=dtype), manifest


class FastConsensusArenaV3Runner(FastConsensusArenaV2Runner):
    """Stacked KV-cached `K`-head calibrated consensus decoder for Direct Arena v3."""

    def decode_consensus_fast(  # type: ignore[override]
        self,
        enc_stack: Any,
        enc_pad_mask: Any,
        *,
        prompt: str,
        elem_type: str | None = None,
        n_scalars: int | None = None,
        output_mode: str | None = None,
        tau_prob: float = 0.0,
        tau_margin: float = 0.0,
        temperatures: list[float] | tuple[float, ...] | None = None,
        tau_logit_margin: float = 0.0,
        tau_cal_prob: float = 0.0,
        tau_mean_cal_logp: float = -1e9,
        tau_max_jsd: float = 1e9,
        tau_abstain: float = 1.0,
        early_exit: bool = True,
    ) -> dict[str, Any]:
        """Decode exact K-head calibrated consensus with JSD guard and monotone early exit."""
        import torch

        if early_exit and not all(
            math.isfinite(tau)
            for tau in (
                tau_prob,
                tau_margin,
                tau_logit_margin,
                tau_cal_prob,
                tau_mean_cal_logp,
                tau_max_jsd,
                tau_abstain,
            )
        ):
            raise ValueError("Fast decoding thresholds must be finite")
        abstain_toks = [DIRECT_V3_BOS_ID, DIRECT_V3_ABSTAIN_ID] + [DIRECT_V3_PAD_ID] * (
            DIRECT_V3_MAX_SEQ_LEN - 2
        )
        t0 = time.perf_counter()
        with torch.no_grad():
            cross_kv, mem_mask = self.encode_prompt_kv(enc_stack, enc_pad_mask)
            self_k = [
                torch.empty(
                    (self.k_heads, self.nhead, DIRECT_V3_MAX_SEQ_LEN, self.d_head),
                    dtype=self.dtype,
                    device=self.device,
                )
                for _ in range(self.n_layers)
            ]
            self_v = [
                torch.empty(
                    (self.k_heads, self.nhead, DIRECT_V3_MAX_SEQ_LEN, self.d_head),
                    dtype=self.dtype,
                    device=self.device,
                )
                for _ in range(self.n_layers)
            ]
            seq = [DIRECT_V3_BOS_ID]
            pending = [DIRECT_V3_BOS_ID]
            pending_start = 0
            min_prob = 1.0
            min_margin = 1.0
            min_logit_margin = math.inf
            min_cal_prob = 1.0
            max_head_jsd = 0.0
            sum_logp = [0.0] * self.k_heads
            sum_cal_logp = [0.0] * self.k_heads
            n_decisions = 0
            max_abstain_prob = 0.0
            max_cal_abstain_prob = 0.0
            decoder_calls = 0
            invalid_logit_step: int | None = None

            while len(seq) < DIRECT_V3_MAX_SEQ_LEN:
                pos = len(seq)
                leg = legal_next_direct_v3_tokens(
                    seq,
                    elem_type=elem_type,
                    n_scalars=n_scalars,
                    output_mode=output_mode,
                    prompt=prompt,
                    allow_abstain=(pos == 1),
                )
                if not leg:
                    break
                if len(leg) == 1:
                    seq.append(leg[0])
                    pending.append(leg[0])
                    continue
                logits = (
                    self.step_chunk(pending, pending_start, self_k, self_v, cross_kv, mem_mask)
                    .cpu()
                    .tolist()
                )
                decoder_calls += 1
                pending_start += len(pending)
                pending = []
                try:
                    sig = compute_step_signals(logits, leg, pos, temperatures=temperatures)
                except NonfiniteLegalLogit:
                    invalid_logit_step = pos
                    break
                chosen_ids = sig["chosen_ids"]
                if pos == 1:
                    max_abstain_prob = max(max_abstain_prob, float(sig["raw_abstain_prob"]))
                    max_cal_abstain_prob = max(max_cal_abstain_prob, float(sig["cal_abstain_prob"]))
                for ki in range(self.k_heads):
                    sum_logp[ki] += float(sig["raw_logp_by_head"][ki])
                    sum_cal_logp[ki] += float(sig["cal_logp_by_head"][ki])
                n_decisions += 1
                min_prob = min(min_prob, float(sig["raw_min_prob"]))
                min_margin = min(min_margin, float(sig["raw_min_margin"]))
                min_logit_margin = min(min_logit_margin, float(sig["min_logit_margin"]))
                min_cal_prob = min(min_cal_prob, float(sig["cal_min_prob"]))
                max_head_jsd = max(max_head_jsd, float(sig["step_jsd"]))
                mean_cal_logp_ub = min(sum_cal_logp) / (DIRECT_V3_MAX_SEQ_LEN - 1)
                disagree = (len(set(chosen_ids)) != 1) or (
                    pos == 1 and chosen_ids[0] == DIRECT_V3_ABSTAIN_ID
                )
                below_tau = (
                    (min_prob < tau_prob)
                    or (min_margin < tau_margin)
                    or (min_logit_margin < tau_logit_margin)
                    or (min_cal_prob < tau_cal_prob)
                    or (mean_cal_logp_ub < tau_mean_cal_logp)
                    or (max_head_jsd > tau_max_jsd)
                    or (max_abstain_prob > tau_abstain)
                )
                if disagree or (early_exit and below_tau):
                    cur_lm = (
                        0.0
                        if disagree
                        else float(min_logit_margin if math.isfinite(min_logit_margin) else 0.0)
                    )
                    return {
                        "tokens": list(abstain_toks),
                        "program": None,
                        "abstained": True,
                        "agreed": not disagree,
                        "stop_reason": (
                            "head_disagreement"
                            if len(set(chosen_ids)) != 1
                            else "explicit_abstention"
                            if disagree
                            else "confidence_gate"
                        ),
                        "min_step_prob": 0.0 if disagree else float(min_prob),
                        "min_margin": 0.0 if disagree else float(min_margin),
                        "min_logit_margin": cur_lm,
                        "min_cal_prob": 0.0 if disagree else float(min_cal_prob),
                        "mean_log_prob": -1e9
                        if disagree
                        else float(min(sum_logp) / max(1, n_decisions)),
                        "mean_cal_log_prob": -1e9
                        if disagree
                        else float(min(sum_cal_logp) / max(1, n_decisions)),
                        "max_head_jsd": float(max_head_jsd),
                        "abstain_prob": float(max_abstain_prob),
                        "cal_abstain_prob": float(max_cal_abstain_prob),
                        "dec_ms": (time.perf_counter() - t0) * 1000.0,
                        "early_exit_step": pos,
                        "decoder_calls": decoder_calls,
                    }
                seq.append(chosen_ids[0])
                pending.append(chosen_ids[0])

        try:
            prog = decode_tokens_to_direct_v3(seq) if invalid_logit_step is None else None
        except ValueError:
            prog = None
        dec_ms = (time.perf_counter() - t0) * 1000.0
        if prog is None:
            return {
                "tokens": list(abstain_toks),
                "program": None,
                "abstained": True,
                "agreed": False,
                "min_step_prob": 0.0,
                "min_margin": 0.0,
                "min_logit_margin": 0.0,
                "min_cal_prob": 0.0,
                "mean_log_prob": -1e9,
                "mean_cal_log_prob": -1e9,
                "max_head_jsd": float(max_head_jsd),
                "abstain_prob": float(max_abstain_prob),
                "cal_abstain_prob": float(max_cal_abstain_prob),
                "dec_ms": dec_ms,
                "early_exit_step": invalid_logit_step,
                "decoder_calls": decoder_calls,
            }
        final_mcl = float(min(sum_cal_logp) / max(1, n_decisions)) if n_decisions else 0.0
        if early_exit and final_mcl < tau_mean_cal_logp:
            return {
                "tokens": list(abstain_toks),
                "program": None,
                "abstained": True,
                "agreed": True,
                "min_step_prob": float(min_prob) if n_decisions else 1.0,
                "min_margin": float(min_margin) if n_decisions else 1.0,
                "min_logit_margin": float(min_logit_margin)
                if (n_decisions and math.isfinite(min_logit_margin))
                else 0.0,
                "min_cal_prob": float(min_cal_prob) if n_decisions else 1.0,
                "mean_log_prob": float(min(sum_logp) / max(1, n_decisions)) if n_decisions else 0.0,
                "mean_cal_log_prob": final_mcl,
                "max_head_jsd": float(max_head_jsd),
                "abstain_prob": float(max_abstain_prob),
                "cal_abstain_prob": float(max_cal_abstain_prob),
                "dec_ms": dec_ms,
                "early_exit_step": len(seq) - 1,
                "decoder_calls": decoder_calls,
            }
        return {
            "tokens": seq,
            "program": prog,
            "abstained": False,
            "agreed": True,
            "min_step_prob": float(min_prob) if n_decisions else 1.0,
            "min_margin": float(min_margin) if n_decisions else 1.0,
            "min_logit_margin": float(min_logit_margin)
            if (n_decisions and math.isfinite(min_logit_margin))
            else 0.0,
            "min_cal_prob": float(min_cal_prob) if n_decisions else 1.0,
            "mean_log_prob": float(min(sum_logp) / max(1, n_decisions)) if n_decisions else 0.0,
            "mean_cal_log_prob": final_mcl,
            "max_head_jsd": float(max_head_jsd),
            "abstain_prob": float(max_abstain_prob),
            "cal_abstain_prob": float(max_cal_abstain_prob),
            "dec_ms": dec_ms,
            "early_exit_step": None,
            "decoder_calls": decoder_calls,
        }


__all__ = [
    "ARENA_DIRECT_V2_PUBLIC_RELEASE",
    "ARENA_DIRECT_V3_PUBLIC_RELEASE",
    "FastConsensusArenaV2Runner",
    "FastConsensusArenaV3Runner",
    "NonfiniteLegalLogit",
    "build_arena_direct_v2_head",
    "build_arena_direct_v3_head",
    "compute_step_signals",
    "load_arena_direct_v2_checkpoint",
    "load_arena_direct_v2_consensus",
    "load_arena_direct_v3_checkpoint",
    "load_arena_direct_v3_consensus",
]
