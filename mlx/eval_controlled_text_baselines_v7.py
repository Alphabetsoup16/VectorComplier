#!/usr/bin/env python3
"""Issue #8 (Pillar 1): Controlled Fine-Tuned & Constrained-Grammar Text Baselines on 1.5B.

Evaluates the exact same `Qwen2.5-Coder-1.5B-Instruct-4bit` backbone trained on the exact
`build_v6_direct_dataset` corpus (`v6.0.0`, 11,899+ leak-free prompts) across 5 heads-up arms:
  1. Raw 1.5B Python Text (Turn-1 & Turn-2 `n_public=4`)
  2. LoRA-Python (1.5B layers 14..27 LoRA trained on exact scalar/loop corpus, Turn-1 & Turn-2)
  3. LoRA-Wasm-Text Unconstrained (1.5B layers 14..27 LoRA trained on all 5 categories + slices/comp)
  4. LoRA-Wasm-Text Grammar-Constrained (same LoRA + live `TypedStackMaskState` BPE Trie masking)
  5. DirectLatentWasmDecoder v3 (`0` code tokens, warm live MLX + Rust `manifold`, Turn-1 + v6 In-LLM T2)

Reports accuracy, structural Wasm/Python validity, median/p95 latency, and completion code tokens.
"""

from __future__ import annotations

import argparse
import gc
import random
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

from eval_typed_v1 import _check_hidden_cases, _scalar_matches  # noqa: E402
from train_contextual_adapter import Qwen25CoderExtractor  # noqa: E402
from train_direct_decoder import DEFAULT_15B_DIR  # noqa: E402
from train_direct_v3_and_in_llm_feedback import build_v6_direct_dataset  # noqa: E402
from train_in_latent_feedback import _eval_qwen_python_2turn, _format_failure_trace_python  # noqa: E402
from train_latent_channel import (  # noqa: E402
    _check_generated_python,
    _DualEvalClient,
    _eval_qwen_text_baseline,
)
from train_typed_v2 import TYPED_VOCAB_NAMES  # noqa: E402
from vc_mlx import write_clean_json  # noqa: E402
from vectorcompiler import LocalLatentRuntime, MaskOracle, MlxQwenResidualBackend  # noqa: E402

CACHE_MODELS_DIR = Path.home() / ".cache" / "vectorcompiler" / "models"


def _signed_i32_py(expr: str) -> str:
    return f"(((({expr}) & 0xFFFFFFFF) ^ 0x80000000) - 0x80000000)"


def _signed_i64_py(expr: str) -> str:
    return f"(((({expr}) & 0xFFFFFFFFFFFFFFFF) ^ 0x8000000000000000) - 0x8000000000000000)"


def ir_tokens_to_python_body(
    tok_names: list[str],
    param_types: list[str],
    result_type: str,
    *,
    num_locals: int = 0,
) -> str | None:
    """Deterministically translate scalar/loop typed Program IR tokens into `def run(a0, ...):` body."""
    if not tok_names or any(
        t.startswith(
            ("i32_load", "i32_store", "i64_load", "i64_store", "f32_load", "f32_store", "call_")
        )
        for t in tok_names
    ):
        return None
    # Restrict pure-expression/loop subset to clean control flow we can faithfully lower.
    n_p = len(param_types)
    local_vars = [f"a{i}" for i in range(n_p)] + [f"l{j}" for j in range(num_locals)]
    lines: list[str] = [f"    l{j} = 0" for j in range(num_locals)]
    stack: list[str] = []
    ctrl: list[str] = []
    indent = 1

    def _emit(stmt: str) -> None:
        lines.append(("    " * indent) + stmt)

    def _pop() -> str | None:
        return stack.pop() if stack else None

    for tok in tok_names:
        if tok == "return":
            break
        if tok == "i32_const_-1":
            stack.append("-1")
        elif tok.startswith("i32_const_") or tok.startswith("i64_const_"):
            stack.append(tok.split("_")[-1])
        elif tok == "f32_const_0":
            stack.append("0.0")
        elif tok == "f32_const_1":
            stack.append("1.0")
        elif tok.startswith("local_get_"):
            idx = int(tok.split("_")[-1])
            if idx >= len(local_vars):
                return None
            stack.append(local_vars[idx])
        elif tok.startswith("local_set_"):
            idx = int(tok.split("_")[-1])
            v = _pop()
            if v is None or idx >= len(local_vars):
                return None
            _emit(f"{local_vars[idx]} = {v}")
        elif tok == "drop":
            if _pop() is None:
                return None
        elif tok in ("i32_add", "i32_sub", "i32_mul", "i32_and", "i32_or", "i32_xor"):
            b, a = _pop(), _pop()
            if a is None or b is None:
                return None
            op = {
                "i32_add": "+",
                "i32_sub": "-",
                "i32_mul": "*",
                "i32_and": "&",
                "i32_or": "|",
                "i32_xor": "^",
            }[tok]
            stack.append(_signed_i32_py(f"{a} {op} {b}"))
        elif tok == "i32_shl":
            b, a = _pop(), _pop()
            if a is None or b is None:
                return None
            stack.append(_signed_i32_py(f"({a}) << (({b}) & 31)"))
        elif tok == "i32_shr_s":
            b, a = _pop(), _pop()
            if a is None or b is None:
                return None
            stack.append(f"({_signed_i32_py(a)}) >> (({b}) & 31)")
        elif tok == "i32_shr_u":
            b, a = _pop(), _pop()
            if a is None or b is None:
                return None
            stack.append(_signed_i32_py(f"(({a}) & 0xFFFFFFFF) >> (({b}) & 31)"))
        elif tok == "i32_eqz":
            a = _pop()
            if a is None:
                return None
            stack.append(f"(1 if (({a}) & 0xFFFFFFFF) == 0 else 0)")
        elif tok in ("i32_eq", "i32_lt_s", "i32_lt_u", "i32_gt_s", "i32_gt_u"):
            b, a = _pop(), _pop()
            if a is None or b is None:
                return None
            if tok == "i32_eq":
                stack.append(f"(1 if ({a} & 0xFFFFFFFF) == ({b} & 0xFFFFFFFF) else 0)")
            elif tok == "i32_lt_u":
                stack.append(f"(1 if ({a} & 0xFFFFFFFF) < ({b} & 0xFFFFFFFF) else 0)")
            elif tok == "i32_gt_u":
                stack.append(f"(1 if ({a} & 0xFFFFFFFF) > ({b} & 0xFFFFFFFF) else 0)")
            elif tok == "i32_lt_s":
                stack.append(f"(1 if ({_signed_i32_py(a)}) < ({_signed_i32_py(b)}) else 0)")
            else:
                stack.append(f"(1 if ({_signed_i32_py(a)}) > ({_signed_i32_py(b)}) else 0)")
        elif tok in ("i64_add", "i64_sub", "i64_mul", "i64_and", "i64_or", "i64_xor"):
            b, a = _pop(), _pop()
            if a is None or b is None:
                return None
            op = {
                "i64_add": "+",
                "i64_sub": "-",
                "i64_mul": "*",
                "i64_and": "&",
                "i64_or": "|",
                "i64_xor": "^",
            }[tok]
            stack.append(_signed_i64_py(f"{a} {op} {b}"))
        elif tok == "i64_eq":
            b, a = _pop(), _pop()
            if a is None or b is None:
                return None
            stack.append(f"(1 if ({a} & 0xFFFFFFFFFFFFFFFF) == ({b} & 0xFFFFFFFFFFFFFFFF) else 0)")
        elif tok == "i64_lt_s":
            b, a = _pop(), _pop()
            if a is None or b is None:
                return None
            stack.append(f"(1 if ({_signed_i64_py(a)}) < ({_signed_i64_py(b)}) else 0)")
        elif tok == "i64_extend_i32_s" or tok == "i32_wrap_i64":
            a = _pop()
            if a is None:
                return None
            stack.append(_signed_i32_py(a))
        elif tok == "f32_convert_i32_s":
            a = _pop()
            if a is None:
                return None
            stack.append(f"float({_signed_i32_py(a)})")
        elif tok == "i32_trunc_f32_s":
            a = _pop()
            if a is None:
                return None
            stack.append(f"int(float({a}))")
        elif tok in ("f32_add", "f32_sub", "f32_mul", "f32_div"):
            b, a = _pop(), _pop()
            if a is None or b is None:
                return None
            op = {"f32_add": "+", "f32_sub": "-", "f32_mul": "*", "f32_div": "/"}[tok]
            stack.append(f"(float({a}) {op} float({b}))")
        elif tok in ("f32_gt", "f32_lt"):
            b, a = _pop(), _pop()
            if a is None or b is None:
                return None
            op = ">" if tok == "f32_gt" else "<"
            stack.append(f"(1 if float({a}) {op} float({b}) else 0)")
        elif tok == "f32_neg":
            a = _pop()
            if a is None:
                return None
            stack.append(f"(-float({a}))")
        elif tok == "f32_abs":
            a = _pop()
            if a is None:
                return None
            stack.append(f"abs(float({a}))")
        elif tok == "select":
            c, vf, vt = _pop(), _pop(), _pop()
            if c is None or vf is None or vt is None:
                return None
            stack.append(f"({vt} if {c} else {vf})")
        elif tok == "loop_void":
            _emit("while True:")
            indent += 1
            ctrl.append("loop")
        elif tok == "br_if_0" and ctrl and ctrl[-1] == "loop":
            cond = _pop()
            if cond is None:
                return None
            _emit(f"if not ({cond}): break")
        elif tok == "end" and ctrl and ctrl[-1] == "loop":
            ctrl.pop()
            indent = max(1, indent - 1)
        elif tok == "if_void":
            cond = _pop()
            if cond is None:
                return None
            _emit(f"if ({cond}):")
            indent += 1
            ctrl.append("if_void")
        elif tok == "else" and ctrl and ctrl[-1] == "if_void":
            indent = max(1, indent - 1)
            _emit("else:")
            indent += 1
        elif tok == "end" and ctrl and ctrl[-1] == "if_void":
            ctrl.pop()
            indent = max(1, indent - 1)
        else:
            # Skip complex block_val / br_if_1+ patterns that require extra result temporaries.
            return None

    if ctrl or len(stack) != 1:
        return None
    ret_expr = stack[0]
    if result_type == "f32":
        _emit(f"return float({ret_expr})")
    else:
        _emit(f"return int({ret_expr})")
    body = "\n".join(lines) + "\n```"
    try:
        sig_params = ", ".join(f"a{i}" for i in range(n_p))
        compile(f"def run({sig_params}):\n{body.split('```', 1)[0]}", "<check>", "exec")
    except SyntaxError:
        return None
    return body


class LinearLoraLayer(nn.Module):
    """Rank-`r` LoRA adapter over a frozen quantized linear projection."""

    def __init__(self, in_dim: int, out_dim: int, rank: int = 16, alpha: float = 32.0) -> None:
        super().__init__()
        self.scale = alpha / float(rank)
        self.lora_a = mx.random.normal((rank, in_dim), dtype=mx.float32) * 0.01
        self.lora_b = mx.zeros((out_dim, rank), dtype=mx.float32)

    def __call__(self, x: mx.array) -> mx.array:
        return ((x @ self.lora_a.T) @ self.lora_b.T) * self.scale


class _AttnLoraQuad(nn.Module):
    def __init__(self, d_model: int, kv_dim: int, rank: int = 16, alpha: float = 32.0) -> None:
        super().__init__()
        self.q_proj = LinearLoraLayer(d_model, d_model, rank=rank, alpha=alpha)
        self.k_proj = LinearLoraLayer(d_model, kv_dim, rank=rank, alpha=alpha)
        self.v_proj = LinearLoraLayer(d_model, kv_dim, rank=rank, alpha=alpha)
        self.o_proj = LinearLoraLayer(d_model, d_model, rank=rank, alpha=alpha)


class QwenUpperLoraModel(nn.Module):
    """Upper-half LoRA adapter (`layers layer_split..n_layers-1`) over frozen lower Qwen layers."""

    def __init__(
        self,
        ext: Qwen25CoderExtractor,
        *,
        layer_split: int = 14,
        rank: int = 16,
        alpha: float = 32.0,
    ) -> None:
        super().__init__()
        self.layer_split = layer_split
        self.n_layers = ext.n_layers
        self.d_model = ext.d_model
        self.n_heads = ext.n_heads
        self.n_kv_heads = ext.n_kv_heads
        self.head_dim = ext.head_dim
        self.kv_dim = self.n_kv_heads * self.head_dim
        self.rms_eps = ext.rms_eps
        self.scale = ext.scale
        self.group_size = ext.group_size
        self.bits = ext.bits

        self.adapters = [
            _AttnLoraQuad(self.d_model, self.kv_dim, rank=rank, alpha=alpha)
            for _ in range(layer_split, ext.n_layers)
        ]

    @staticmethod
    def _qlinear_frozen(
        x: mx.array,
        weights: dict[str, mx.array],
        prefix: str,
        *,
        group_size: int,
        bits: int,
        act_dtype: Any,
        with_bias: bool,
    ) -> mx.array:
        y = mx.quantized_matmul(
            x.astype(act_dtype),
            weights[f"{prefix}.weight"],
            weights[f"{prefix}.scales"],
            weights[f"{prefix}.biases"],
            transpose=True,
            group_size=group_size,
            bits=bits,
        )
        if with_bias and f"{prefix}.bias" in weights:
            y = y + weights[f"{prefix}.bias"]
        return y

    def forward_from_mid(
        self,
        h_mid: mx.array,
        mask_4d: mx.array,
        ext: Qwen25CoderExtractor,
    ) -> mx.array:
        w = ext.weights
        h = h_mid.astype(mx.float32)
        for idx, li in enumerate(range(self.layer_split, self.n_layers)):
            lp = f"model.layers.{li}"
            lor = self.adapters[idx]
            hn = mx.fast.rms_norm(
                h, w[f"{lp}.input_layernorm.weight"].astype(mx.float32), self.rms_eps
            )
            q = self._qlinear_frozen(
                hn,
                w,
                f"{lp}.self_attn.q_proj",
                group_size=self.group_size,
                bits=self.bits,
                act_dtype=ext.act_dtype,
                with_bias=True,
            ).astype(mx.float32) + lor.q_proj(hn)
            k = self._qlinear_frozen(
                hn,
                w,
                f"{lp}.self_attn.k_proj",
                group_size=self.group_size,
                bits=self.bits,
                act_dtype=ext.act_dtype,
                with_bias=True,
            ).astype(mx.float32) + lor.k_proj(hn)
            v = self._qlinear_frozen(
                hn,
                w,
                f"{lp}.self_attn.v_proj",
                group_size=self.group_size,
                bits=self.bits,
                act_dtype=ext.act_dtype,
                with_bias=True,
            ).astype(mx.float32) + lor.v_proj(hn)

            q = mx.unflatten(q, -1, (self.n_heads, self.head_dim)).transpose(0, 2, 1, 3)
            k = mx.unflatten(k, -1, (self.n_kv_heads, self.head_dim)).transpose(0, 2, 1, 3)
            v = mx.unflatten(v, -1, (self.n_kv_heads, self.head_dim)).transpose(0, 2, 1, 3)
            q = ext.rope(q)
            k = ext.rope(k)
            att = mx.fast.scaled_dot_product_attention(q, k, v, scale=self.scale, mask=mask_4d)
            att = mx.flatten(att.transpose(0, 2, 1, 3), -2, -1)
            h = h + (
                self._qlinear_frozen(
                    att,
                    w,
                    f"{lp}.self_attn.o_proj",
                    group_size=self.group_size,
                    bits=self.bits,
                    act_dtype=ext.act_dtype,
                    with_bias=False,
                ).astype(mx.float32)
                + lor.o_proj(att)
            )

            mn = mx.fast.rms_norm(
                h, w[f"{lp}.post_attention_layernorm.weight"].astype(mx.float32), self.rms_eps
            )
            gate = nn.silu(
                self._qlinear_frozen(
                    mn,
                    w,
                    f"{lp}.mlp.gate_proj",
                    group_size=self.group_size,
                    bits=self.bits,
                    act_dtype=ext.act_dtype,
                    with_bias=False,
                ).astype(mx.float32)
            )
            up = self._qlinear_frozen(
                mn,
                w,
                f"{lp}.mlp.up_proj",
                group_size=self.group_size,
                bits=self.bits,
                act_dtype=ext.act_dtype,
                with_bias=False,
            ).astype(mx.float32)
            h = h + self._qlinear_frozen(
                gate * up,
                w,
                f"{lp}.mlp.down_proj",
                group_size=self.group_size,
                bits=self.bits,
                act_dtype=ext.act_dtype,
                with_bias=False,
            ).astype(mx.float32)
        return mx.fast.rms_norm(h, w["model.norm.weight"].astype(mx.float32), self.rms_eps)


def _compile_frozen_lower(ext: Qwen25CoderExtractor, layer_split: int) -> Any:
    w = ext.weights

    def _lower(tok_mx: mx.array, mask_4d: mx.array) -> mx.array:
        h = ext._embed_rows(tok_mx)
        for li in range(layer_split):
            lp = f"model.layers.{li}"
            hn = mx.fast.rms_norm(h, w[f"{lp}.input_layernorm.weight"], ext.rms_eps)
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
            q = ext.rope(q)
            k = ext.rope(k)
            att = mx.fast.scaled_dot_product_attention(q, k, v, scale=ext.scale, mask=mask_4d)
            att = mx.flatten(att.transpose(0, 2, 1, 3), -2, -1)
            h = h + ext._qlinear(att, f"{lp}.self_attn.o_proj", with_bias=False)

            mn = mx.fast.rms_norm(h, w[f"{lp}.post_attention_layernorm.weight"], ext.rms_eps)
            gate = nn.silu(ext._qlinear(mn, f"{lp}.mlp.gate_proj", with_bias=False))
            up = ext._qlinear(mn, f"{lp}.mlp.up_proj", with_bias=False)
            h = h + ext._qlinear(gate * up, f"{lp}.mlp.down_proj", with_bias=False)
        return h

    return mx.compile(_lower, shapeless=True)


def _pack_sft_batch(
    pairs: list[tuple[list[int], list[int]]],
    pad_id: int,
    *,
    max_seq: int = 144,
) -> tuple[mx.array, mx.array, mx.array, mx.array, int]:
    """Pack `(prompt_ids, comp_ids)` pairs into `[B, T_bkt]` + masked completion targets."""
    seqs: list[tuple[list[int], list[int]]] = []
    for p_ids, c_ids in pairs:
        keep_p = p_ids[-(max_seq - min(len(c_ids), 64)) :]
        c_trim = c_ids[: max_seq - len(keep_p)]
        seqs.append((keep_p, c_trim))

    raw_t = max(len(p) + len(c) for p, c in seqs)
    max_t = min(max_seq, ((raw_t + 15) // 16) * 16)
    bsz = len(seqs)

    tok_arr = np.full((bsz, max_t), pad_id, dtype=np.int32)
    tgt_arr = np.zeros((bsz, max_t - 1), dtype=np.int32)
    tmask_arr = np.zeros((bsz, max_t - 1), dtype=np.float32)
    valid_k = np.zeros((bsz, max_t), dtype=bool)
    min_pred_pos = max_t - 1

    for i, (p_ids, c_ids) in enumerate(seqs):
        full = (p_ids + c_ids)[:max_t]
        ln = len(full)
        tok_arr[i, :ln] = full
        valid_k[i, :ln] = True
        p_len = len(p_ids)
        c_end = min(ln, p_len + len(c_ids))
        for j in range(max(1, p_len), c_end):
            # Token full[j] is predicted at logits position j - 1
            pred_idx = j - 1
            if 0 <= pred_idx < max_t - 1:
                tgt_arr[i, pred_idx] = full[j]
                tmask_arr[i, pred_idx] = 1.0
                min_pred_pos = min(min_pred_pos, pred_idx)

    ar = np.arange(max_t, dtype=np.int32)
    causal_ok = ar[None, :] <= ar[:, None]
    allow = causal_ok[None, :, :] & valid_k[:, None, :]
    mask_np = np.where(allow[:, None, :, :], 0.0, -60000.0).astype(np.float16)

    # Slice loss positions starting cleanly at `sl0` so lm_head never runs on pure prompt prefix!
    sl0 = (min_pred_pos // 16) * 16
    return (
        mx.array(tok_arr, dtype=mx.int32),
        mx.array(mask_np, dtype=mx.float16),
        mx.array(tgt_arr[:, sl0:], dtype=mx.int32),
        mx.array(tmask_arr[:, sl0:], dtype=mx.float32),
        int(sl0),
    )


def _train_upper_lora(
    *,
    tag: str,
    ext: Qwen25CoderExtractor,
    lower_fn: Any,
    train_pairs: list[tuple[list[int], list[int]]],
    val_pairs: list[tuple[list[int], list[int]]],
    total_steps: int = 900,
    batch_size: int = 16,
    lr: float = 3e-4,
    seed: int = 7001,
) -> tuple[QwenUpperLoraModel, dict[str, Any]]:
    mx.random.seed(seed)
    rng = random.Random(seed)
    model = QwenUpperLoraModel(ext, layer_split=ext.n_layers // 2, rank=16, alpha=32.0)
    mx.eval(model.parameters())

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
        m: QwenUpperLoraModel,
        h_mid: mx.array,
        mask_4d: mx.array,
        tgt_slice: mx.array,
        tmask_slice: mx.array,
        slice_start: int,
    ) -> mx.array:
        h_final = m.forward_from_mid(h_mid, mask_4d, ext)
        h_comp = h_final[:, slice_start:-1, :]
        logits = ext.lm_head_logits(h_comp).astype(mx.float32)
        ce = nn.losses.cross_entropy(logits, tgt_slice, reduction="none")
        return mx.sum(ce * tmask_slice) / mx.maximum(mx.sum(tmask_slice), 1.0)

    vg = nn.value_and_grad(model, loss_fn)
    state = [model.state, opt.state]

    def step_fn(
        h_mid: mx.array,
        mask_4d: mx.array,
        tgt_slice: mx.array,
        tmask_slice: mx.array,
        slice_start: int,
    ) -> mx.array:
        loss, grads = vg(model, h_mid, mask_4d, tgt_slice, tmask_slice, slice_start)
        opt.update(model, grads)
        return loss

    # Dynamic `slice_start` shape is avoided when evaluated cleanly via fixed slice_start=0 or compiling
    # step on fixed padded slice or per-slice; `slice_start` varies slightly, so group loss cleanly:
    compiled_step = mx.compile(step_fn, inputs=state, outputs=state)

    def _eval_val() -> float:
        hits_mx = mx.array(0, dtype=mx.int32)
        tot_mx = mx.array(0, dtype=mx.int32)
        for s in range(0, min(len(val_pairs), 160), batch_size):
            tok_mx, mask_4d, tgt_s, tm_s, sl0 = _pack_sft_batch(
                val_pairs[s : s + batch_size], ext.tok.pad_id
            )
            h_mid = lower_fn(tok_mx, mask_4d)
            h_final = model.forward_from_mid(h_mid, mask_4d, ext)
            logits = ext.lm_head_logits(h_final[:, sl0:-1, :])
            valid = tm_s > 0.5
            preds = mx.argmax(logits, axis=-1)
            hits_mx = hits_mx + mx.sum(((preds == tgt_s) & valid).astype(mx.int32))
            tot_mx = tot_mx + mx.sum(valid.astype(mx.int32))
        mx.eval(hits_mx, tot_mx)
        return round(int(hits_mx.item()) / max(int(tot_mx.item()), 1), 4)

    t0 = time.perf_counter()
    losses: list[float] = []
    prev_loss: mx.array | None = None
    step = 0
    pool = list(train_pairs)
    while step < total_steps:
        rng.shuffle(pool)
        for s in range(0, len(pool) - batch_size + 1, batch_size):
            if step >= total_steps:
                break
            tok_mx, mask_4d, tgt_s, tm_s, sl0 = _pack_sft_batch(
                pool[s : s + batch_size], ext.tok.pad_id
            )
            h_mid = mx.stop_gradient(lower_fn(tok_mx, mask_4d))
            if prev_loss is not None:
                losses.append(float(prev_loss.item()))
            loss = compiled_step(h_mid, mask_4d, tgt_s, tm_s, sl0)
            mx.async_eval(state, loss)
            prev_loss = loss
            step += 1
            if step in (1, 300, 600, total_steps):
                if prev_loss is not None:
                    losses.append(float(prev_loss.item()))
                    prev_loss = None
                vacc = _eval_val()
                print(
                    f"  [{tag}] step={step:04d}/{total_steps} loss={float(np.mean(losses[-100:])):.4f} "
                    f"val_tok={vacc:.4f} ({time.perf_counter() - t0:.1f}s)"
                )

    if prev_loss is not None:
        losses.append(float(prev_loss.item()))
    final_val = _eval_val()
    return model, {
        "steps": total_steps,
        "train_examples": len(train_pairs),
        "val_examples": len(val_pairs),
        "final_val_token_acc": final_val,
        "train_seconds": round(time.perf_counter() - t0, 2),
    }


def _generate_upper_lora(
    ext: Qwen25CoderExtractor,
    upper: QwenUpperLoraModel,
    prompt_ids: list[int],
    *,
    max_new_tokens: int = 96,
    stop_substr: str | None = None,
) -> tuple[list[int], str, float]:
    """Fast KV-cached greedy generation through frozen lower + LoRA-adapted upper layers."""
    w = ext.weights
    rope_base = ext.rope_theta
    eos_ids = {ext.tok.pad_id, 151645, 151643}
    t = len(prompt_ids)
    tok_mx = mx.array([prompt_ids], dtype=mx.int32)
    t0 = time.perf_counter()

    kv_cache: list[tuple[mx.array, mx.array]] = []
    h = ext._embed_rows(tok_mx).astype(mx.float32)

    def _layer_step(
        h_in: mx.array, li: int, offset: int, prev_kv: tuple[mx.array, mx.array] | None
    ) -> tuple[mx.array, tuple[mx.array, mx.array]]:
        lp = f"model.layers.{li}"
        lor = upper.adapters[li - upper.layer_split] if li >= upper.layer_split else None
        hn = mx.fast.rms_norm(
            h_in, w[f"{lp}.input_layernorm.weight"].astype(mx.float32), ext.rms_eps
        )
        q = ext._qlinear(hn.astype(ext.act_dtype), f"{lp}.self_attn.q_proj", with_bias=True).astype(
            mx.float32
        )
        k = ext._qlinear(hn.astype(ext.act_dtype), f"{lp}.self_attn.k_proj", with_bias=True).astype(
            mx.float32
        )
        v = ext._qlinear(hn.astype(ext.act_dtype), f"{lp}.self_attn.v_proj", with_bias=True).astype(
            mx.float32
        )
        if lor is not None:
            q = q + lor.q_proj(hn)
            k = k + lor.k_proj(hn)
            v = v + lor.v_proj(hn)

        seq_n = h_in.shape[1]
        q = q.reshape(1, seq_n, ext.n_heads, ext.head_dim).transpose(0, 2, 1, 3)
        k = k.reshape(1, seq_n, ext.n_kv_heads, ext.head_dim).transpose(0, 2, 1, 3)
        v = v.reshape(1, seq_n, ext.n_kv_heads, ext.head_dim).transpose(0, 2, 1, 3)
        q = mx.fast.rope(
            q, ext.head_dim, traditional=False, base=rope_base, scale=1.0, offset=offset
        )
        k = mx.fast.rope(
            k, ext.head_dim, traditional=False, base=rope_base, scale=1.0, offset=offset
        )
        if prev_kv is None:
            k_cat, v_cat = k, v
            mask_arg: Any = "causal"
        else:
            k_cat = mx.concatenate([prev_kv[0], k], axis=2)
            v_cat = mx.concatenate([prev_kv[1], v], axis=2)
            mask_arg = None
        att = mx.fast.scaled_dot_product_attention(q, k_cat, v_cat, scale=ext.scale, mask=mask_arg)
        att = att.transpose(0, 2, 1, 3).reshape(1, seq_n, ext.d_model)
        o = ext._qlinear(
            att.astype(ext.act_dtype), f"{lp}.self_attn.o_proj", with_bias=False
        ).astype(mx.float32)
        if lor is not None:
            o = o + lor.o_proj(att)
        h_mid = h_in + o
        mn = mx.fast.rms_norm(
            h_mid, w[f"{lp}.post_attention_layernorm.weight"].astype(mx.float32), ext.rms_eps
        )
        gate = nn.silu(
            ext._qlinear(mn.astype(ext.act_dtype), f"{lp}.mlp.gate_proj", with_bias=False).astype(
                mx.float32
            )
        )
        up = ext._qlinear(mn.astype(ext.act_dtype), f"{lp}.mlp.up_proj", with_bias=False).astype(
            mx.float32
        )
        h_out = h_mid + ext._qlinear(
            (gate * up).astype(ext.act_dtype), f"{lp}.mlp.down_proj", with_bias=False
        ).astype(mx.float32)
        return h_out, (k_cat, v_cat)

    for li in range(ext.n_layers):
        h, kv = _layer_step(h, li, 0, None)
        kv_cache.append(kv)

    h_last = mx.fast.rms_norm(h[:, -1:, :], w["model.norm.weight"].astype(mx.float32), ext.rms_eps)
    logits = ext.lm_head_logits(h_last)
    next_id = int(mx.argmax(logits[0, 0]).item())
    gen_ids: list[int] = [next_id]
    gen_text = ext.tok.decode_token(next_id)
    offset = t

    for _ in range(max_new_tokens - 1):
        if next_id in eos_ids or (stop_substr and stop_substr in gen_text):
            break
        cur = mx.array([[next_id]], dtype=mx.int32)
        h = ext._embed_rows(cur).astype(mx.float32)
        new_cache: list[tuple[mx.array, mx.array]] = []
        for li in range(ext.n_layers):
            h, kv = _layer_step(h, li, offset, kv_cache[li])
            new_cache.append(kv)
        kv_cache = new_cache
        offset += 1
        h_last = mx.fast.rms_norm(h, w["model.norm.weight"].astype(mx.float32), ext.rms_eps)
        logits = ext.lm_head_logits(h_last)
        next_id = int(mx.argmax(logits[0, 0]).item())
        gen_ids.append(next_id)
        gen_text += ext.tok.decode_token(next_id)

    ms = (time.perf_counter() - t0) * 1000.0
    return gen_ids, gen_text, ms


def _generate_wasm_grammar_constrained(
    ext: Qwen25CoderExtractor,
    upper: QwenUpperLoraModel,
    mask_oracle: MaskOracle,
    token_bpe_map: dict[str, list[int]],
    prompt_ids: list[int],
    *,
    param_types: list[str],
    result_type: str,
    num_locals: int,
    allow_memory: bool,
    imports_cfg: list[dict[str, Any]],
    helpers_cfg: list[dict[str, Any]],
    max_body_tokens: int = 48,
) -> tuple[list[str], dict[str, Any] | None, int, float]:
    """Generate prefix-free `\n`-delimited BPE sub-tokens constrained by `TypedStackMaskState` trie."""
    w = ext.weights
    rope_base = ext.rope_theta
    t = len(prompt_ids)
    tok_mx = mx.array([prompt_ids], dtype=mx.int32)
    t0 = time.perf_counter()

    # Reuse identical layer step closure for exact KV-cache consistency.
    def _layer_step(
        h_in: mx.array, li: int, offset: int, prev_kv: tuple[mx.array, mx.array] | None
    ) -> tuple[mx.array, tuple[mx.array, mx.array]]:
        lp = f"model.layers.{li}"
        lor = upper.adapters[li - upper.layer_split] if li >= upper.layer_split else None
        hn = mx.fast.rms_norm(
            h_in, w[f"{lp}.input_layernorm.weight"].astype(mx.float32), ext.rms_eps
        )
        q = ext._qlinear(hn.astype(ext.act_dtype), f"{lp}.self_attn.q_proj", with_bias=True).astype(
            mx.float32
        )
        k = ext._qlinear(hn.astype(ext.act_dtype), f"{lp}.self_attn.k_proj", with_bias=True).astype(
            mx.float32
        )
        v = ext._qlinear(hn.astype(ext.act_dtype), f"{lp}.self_attn.v_proj", with_bias=True).astype(
            mx.float32
        )
        if lor is not None:
            q = q + lor.q_proj(hn)
            k = k + lor.k_proj(hn)
            v = v + lor.v_proj(hn)
        seq_n = h_in.shape[1]
        q = q.reshape(1, seq_n, ext.n_heads, ext.head_dim).transpose(0, 2, 1, 3)
        k = k.reshape(1, seq_n, ext.n_kv_heads, ext.head_dim).transpose(0, 2, 1, 3)
        v = v.reshape(1, seq_n, ext.n_kv_heads, ext.head_dim).transpose(0, 2, 1, 3)
        q = mx.fast.rope(
            q, ext.head_dim, traditional=False, base=rope_base, scale=1.0, offset=offset
        )
        k = mx.fast.rope(
            k, ext.head_dim, traditional=False, base=rope_base, scale=1.0, offset=offset
        )
        if prev_kv is None:
            k_cat, v_cat = k, v
            mask_arg: Any = "causal"
        else:
            k_cat = mx.concatenate([prev_kv[0], k], axis=2)
            v_cat = mx.concatenate([prev_kv[1], v], axis=2)
            mask_arg = None
        att = mx.fast.scaled_dot_product_attention(q, k_cat, v_cat, scale=ext.scale, mask=mask_arg)
        att = att.transpose(0, 2, 1, 3).reshape(1, seq_n, ext.d_model)
        o = ext._qlinear(
            att.astype(ext.act_dtype), f"{lp}.self_attn.o_proj", with_bias=False
        ).astype(mx.float32)
        if lor is not None:
            o = o + lor.o_proj(att)
        h_mid = h_in + o
        mn = mx.fast.rms_norm(
            h_mid, w[f"{lp}.post_attention_layernorm.weight"].astype(mx.float32), ext.rms_eps
        )
        gate = nn.silu(
            ext._qlinear(mn.astype(ext.act_dtype), f"{lp}.mlp.gate_proj", with_bias=False).astype(
                mx.float32
            )
        )
        up = ext._qlinear(mn.astype(ext.act_dtype), f"{lp}.mlp.up_proj", with_bias=False).astype(
            mx.float32
        )
        h_out = h_mid + ext._qlinear(
            (gate * up).astype(ext.act_dtype), f"{lp}.mlp.down_proj", with_bias=False
        ).astype(mx.float32)
        return h_out, (k_cat, v_cat)

    kv_cache: list[tuple[mx.array, mx.array]] = []
    h = ext._embed_rows(tok_mx).astype(mx.float32)
    for li in range(ext.n_layers):
        h, kv = _layer_step(h, li, 0, None)
        kv_cache.append(kv)
    h_last = mx.fast.rms_norm(h[:, -1:, :], w["model.norm.weight"].astype(mx.float32), ext.rms_eps)
    logits = ext.lm_head_logits(h_last)
    offset = t

    emitted_ir: list[str] = []
    total_bpe = 0

    def _query_mask(prefix: list[str], *, decode: bool) -> dict[str, Any]:
        req: dict[str, Any] = {
            "mode": "typed_wasm",
            "param_types": param_types,
            "result_type": result_type,
            "num_locals": num_locals,
            "allow_memory": allow_memory,
            "max_body_tokens": max_body_tokens,
            "max_control_depth": 2,
            "imports": imports_cfg,
            "helpers": helpers_cfg,
            "prefix_names": prefix,
            "decode": decode,
        }
        assert mask_oracle._proc.stdin is not None and mask_oracle._proc.stdout is not None
        import json as _json

        mask_oracle._proc.stdin.write(_json.dumps(req, separators=(",", ":")) + "\n")
        mask_oracle._proc.stdin.flush()
        resp = _json.loads(mask_oracle._proc.stdout.readline())
        return dict(resp)

    mod_out: dict[str, Any] | None = None
    for _ in range(max_body_tokens):
        m_info = _query_mask(emitted_ir, decode=False)
        if m_info.get("finished"):
            mod_out = _query_mask(emitted_ir, decode=True).get("module")
            break
        valid_names: list[str] = [
            str(n) for n in m_info.get("valid_token_names", []) if n in token_bpe_map
        ]
        if not valid_names:
            break

        active = {n: token_bpe_map[n] for n in valid_names}
        pos = 0
        chosen_name: str | None = None
        while active:
            allowed_next = sorted({seq[pos] for seq in active.values()})
            cand_mx = mx.array(allowed_next, dtype=mx.int32)
            best_idx = int(mx.argmax(logits[0, 0, cand_mx]).item())
            chosen_bpe = allowed_next[best_idx]
            total_bpe += 1

            # Step KV-cache forward on chosen_bpe
            cur = mx.array([[chosen_bpe]], dtype=mx.int32)
            h_step = ext._embed_rows(cur).astype(mx.float32)
            new_cache: list[tuple[mx.array, mx.array]] = []
            for li in range(ext.n_layers):
                h_step, kv = _layer_step(h_step, li, offset, kv_cache[li])
                new_cache.append(kv)
            kv_cache = new_cache
            offset += 1
            h_last = mx.fast.rms_norm(
                h_step, w["model.norm.weight"].astype(mx.float32), ext.rms_eps
            )
            logits = ext.lm_head_logits(h_last)

            next_active = {n: seq for n, seq in active.items() if seq[pos] == chosen_bpe}
            pos += 1
            done_names = [n for n, seq in next_active.items() if len(seq) == pos]
            if done_names:
                chosen_name = done_names[0]
                break
            active = next_active

        if chosen_name is None:
            break
        emitted_ir.append(chosen_name)
        if chosen_name == "return":
            fin = _query_mask(emitted_ir, decode=True)
            if fin.get("finished"):
                mod_out = fin.get("module")
                break

    ms = (time.perf_counter() - t0) * 1000.0
    return emitted_ir, mod_out, total_bpe, ms


def _format_wasm_prompt(
    spec_prompt: str,
    param_types: list[str],
    result_type: str,
    *,
    num_locals: int = 0,
    memory_pages: int | None = None,
    imports_cfg: list[dict[str, Any]] | None = None,
    n_helpers: int = 0,
) -> str:
    sig_str = f"({', '.join(param_types)}) -> {result_type}"
    extras: list[str] = []
    if num_locals > 0:
        extras.append(f"locals={num_locals}")
    if memory_pages is not None:
        extras.append(f"mem={memory_pages}")
    if imports_cfg:
        extras.append("imports=" + ",".join(f"{im['module']}::{im['name']}" for im in imports_cfg))
    if n_helpers > 0:
        extras.append(f"helpers={n_helpers}")
    meta = f" [{' '.join(extras)}]" if extras else ""
    return f"Emit typed Wasm IR tokens `{sig_str}`{meta}.\nTask: {spec_prompt}\nIR:\n"


def _wasm_failure_trace(
    dc: _DualEvalClient,
    mod: dict[str, Any] | None,
    raw_ir: list[str],
    pub_cases: list[dict[str, Any]],
) -> str:
    if mod is None:
        return f"invalid IR tokens ({' '.join(raw_ir[:12])})"
    parts: list[str] = []
    for c in pub_cases:
        args_s = ", ".join(str(a["value"]) for a in c["args"])
        exp_v = c["expect"]["value"]
        try:
            r = dc._mcp.run(
                ir=mod, typed_args=c["args"], memory_hex=c.get("memory_hex"), fuel=100_000
            )
            got = r.get("result_scalar", {}).get("value") if r.get("ok") else "trap"
        except Exception:
            got = "err"
        parts.append(f"run({args_s}) -> {got} (expected {exp_v})")
    return "; ".join(parts)


def _check_slice_cases(
    mcp: Any,
    mod: dict[str, Any],
    typed_cases: list[dict[str, Any]],
) -> bool:
    for c in typed_cases:
        try:
            rr = mcp.run(
                ir=mod,
                typed_args=c["args"],
                memory_hex=c.get("memory_hex"),
                expect_memory_hex=c.get("expect_memory_hex"),
                read_memory_len=max(8, len(c.get("expect_memory_hex", "")) // 2),
            )
            if not rr.get("ok") or not _scalar_matches(rr.get("result_scalar"), c["expect"]):
                return False
        except Exception:
            return False
    return True


def _safe_check_hidden(
    mcp: Any,
    mod: dict[str, Any],
    hidden_cases: list[dict[str, Any]],
) -> bool:
    try:
        return bool(_check_hidden_cases(mcp, mod, hidden_cases))
    except Exception:
        return False


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Controlled LoRA & Constrained-Grammar Baselines (1.5B)"
    )
    parser.add_argument("--model-dir", type=Path, default=DEFAULT_15B_DIR)
    parser.add_argument("--binary", type=Path, default=ROOT / "target" / "release" / "manifold")
    parser.add_argument("--corpus-dir", type=Path, default=Path("/tmp/vc-cache/typed_corpus_v5"))
    parser.add_argument("--steps", type=int, default=800)
    parser.add_argument(
        "--out",
        type=Path,
        default=ROOT / "benchmarks" / "results" / "controlled_text_baselines_v7_results.json",
    )
    args = parser.parse_args()

    t_start = time.perf_counter()
    print(f"Loading Qwen2.5-Coder-1.5B-Instruct-4bit from {args.model_dir}...")
    ext = Qwen25CoderExtractor(args.model_dir)
    ds = build_v6_direct_dataset(args.binary, args.corpus_dir)
    plb_suite = ds["plb_suite"]
    order_tasks = ds["order_tasks"]
    slice_pairs = ds["slice_pairs"]
    comp_pairs = ds["comp_pairs"]
    train_corpus = ds["train_corpus"]
    train_comp = ds["train_comp"]
    val_rows = ds["val_rows"]

    lower_fn = _compile_frozen_lower(ext, ext.n_layers // 2)

    # Map categories -> signature defaults
    def _row_meta(
        r: dict[str, Any],
    ) -> tuple[list[str], str, int, int | None, list[dict[str, Any]], int]:
        sid = int(r["sig_id"])
        ptypes = list(
            r.get("param_types")
            or (
                ["i64", "i64"]
                if sid == 1
                else ["f32", "f32"]
                if sid == 2
                else ["i32"]
                if sid == 4
                else ["i32", "i32"]
            )
        )
        rtype = str(r.get("result_type") or ("i64" if sid == 1 else "f32" if sid == 2 else "i32"))
        locs = r.get("locals") or []
        n_locs = len(locs) if isinstance(locs, list) else int(locs)
        if sid == 4 and n_locs == 0 and any("local_set_" in t for t in r.get("tok_names", [])):
            # Ensure enough locals for loop_i32 index references
            max_idx = max(
                int(t.split("_")[-1]) for t in r["tok_names"] if t.startswith("local_set_")
            )
            n_locs = max(1, max_idx - len(ptypes) + 1)
        mp = r.get("memory_pages")
        if mp is None and (sid == 3 or str(r.get("category")) == "memory_i32"):
            mp = 1
        imps_raw = list(r.get("imports") or [])
        imps_cfg = [
            {
                "module": im["module"],
                "name": im["name"],
                "params": len(im.get("sig", {}).get("params", [])),
                "result": str(im.get("sig", {}).get("results", ["i32"])[0]),
            }
            for im in imps_raw
        ]
        n_help = len(list(r.get("helpers") or []))
        return ptypes, rtype, n_locs, mp, imps_cfg, n_help

    # =========================================================================
    # Arm 0: Warm DirectLatentWasmDecoder v3 live latency + Raw 1.5B Python baseline
    # =========================================================================
    print("\n=== Arm 0: Live Warm DirectLatentWasmDecoder v3 + Raw 1.5B Python Baseline ===")
    dec_path = CACHE_MODELS_DIR / "direct_latent_decoder_v1.safetensors"
    if not dec_path.is_file():
        raise FileNotFoundError(f"Missing v6.0.0 direct decoder at {dec_path}")

    raw_py_t1 = _eval_qwen_text_baseline(ext, plb_suite, order_tasks)
    raw_py_t2_n4 = _eval_qwen_python_2turn(ext, list(plb_suite["zero_shot_tasks"]), n_public=4)

    backend_v3 = MlxQwenResidualBackend(
        args.model_dir, layer_start=10, layer_end=14, max_enc_len=64
    )
    with LocalLatentRuntime(backend_v3, decoder_weights=dec_path, manifold_bin=args.binary) as rt:
        rt.warmup()
        direct_zs_hits, direct_zs_valid, direct_lat = 0, 0, []
        for t in plb_suite["zero_shot_tasks"]:
            res = rt.compile_from_prompt(
                str(t["prompt"]),
                param_types=list(t["param_types"]),
                result_type=str(t["result_type"]),
                locals=list(t["locals"]) if t.get("locals") else None,
                memory_pages=t.get("memory_pages"),
                effort="fast",
            )
            direct_lat.append(
                float(res["telemetry"]["llm_ms"]) + float(res["telemetry"]["manifold_ms"])
            )
            mod = res.get("module")
            if isinstance(mod, dict):
                direct_zs_valid += 1
                if _safe_check_hidden(rt._mcp, mod, list(t["hidden_cases"])):
                    direct_zs_hits += 1
        direct_ord_hits = 0
        for t in order_tasks:
            res = rt.compile_from_prompt(
                str(t["prompt"]),
                param_types=list(t["param_types"]),
                result_type=str(t["result_type"]),
                locals=list(t["locals"]) if t.get("locals") else None,
                memory_pages=t.get("memory_pages"),
                effort="fast",
            )
            mod = res.get("module")
            if isinstance(mod, dict) and _safe_check_hidden(rt._mcp, mod, list(t["hidden_cases"])):
                direct_ord_hits += 1
        direct_slice_hits, direct_slice_valid = 0, 0
        for t, pr in slice_pairs:
            hidden_s = rt.backend.extract_hidden_states(pr)
            res = (
                rt._latent.synth(
                    hidden_s,
                    dtype="f16",
                    param_types=list(t["param_types"]),
                    result_type=str(t["result_type"]),
                    helpers=list(t["helpers"]) if t.get("helpers") else None,
                    memory_pages=t.get("memory_pages"),
                    effort="fast",
                ).get("result")
                or {}
            )
            mod = res.get("module")
            if isinstance(mod, dict):
                direct_slice_valid += 1
                if _check_slice_cases(rt._mcp, mod, list(t["typed_cases"])):
                    direct_slice_hits += 1
        direct_comp_hits, direct_comp_valid = 0, 0
        for t, pr in comp_pairs:
            hidden_c = rt.backend.extract_hidden_states(pr)
            res = (
                rt._latent.synth(
                    hidden_c,
                    dtype="f16",
                    param_types=list(t["param_types"]),
                    result_type=str(t["result_type"]),
                    locals=list(t["locals"]) if t.get("locals") else None,
                    helpers=list(t["helpers"]) if t.get("helpers") else None,
                    imports=list(t["imports"]) if t.get("imports") else None,
                    effort="fast",
                ).get("result")
                or {}
            )
            mod = res.get("module")
            if isinstance(mod, dict):
                direct_comp_valid += 1
                if _safe_check_hidden(rt._mcp, mod, list(t["hidden_cases"])):
                    direct_comp_hits += 1
    del backend_v3
    gc.collect()
    mx.clear_cache()

    # =========================================================================
    # Arm 1: Controlled LoRA-Python (1.5B trained on exact same corpus)
    # =========================================================================
    print("\n=== Arm 1: Training Controlled LoRA-Python (1.5B, layers 14..27) ===")
    py_train_pairs: list[tuple[list[int], list[int]]] = []
    py_seen_counts: dict[tuple[str, tuple[str, ...]], int] = {}
    for cat_rows in list(train_corpus.values()) + list(train_comp.values()):
        for r in cat_rows:
            ptypes, rtype, n_locs, mp, imps_cfg, n_help = _row_meta(r)
            if mp is not None or imps_cfg or n_help > 0:
                continue
            toks = [str(x) for x in r.get("tok_names", [])]
            key = (str(r["prompt"]), tuple(toks))
            if py_seen_counts.get(key, 0) >= 3:
                continue
            body = ir_tokens_to_python_body(toks, ptypes, rtype, num_locals=n_locs)
            if body is None:
                continue
            py_seen_counts[key] = py_seen_counts.get(key, 0) + 1
            sig_params = ", ".join(f"a{i}" for i in range(len(ptypes)))
            pr = (
                f"Write a concise Python function `def run({sig_params}):` returning {rtype} "
                f"with no extra prose.\nTask: {r['prompt']}\n```python\ndef run({sig_params}):\n"
            )
            py_train_pairs.append((ext.tok.encode(pr), [*ext.tok.encode(body), 151645]))

    py_val_pairs: list[tuple[list[int], list[int]]] = []
    for r in val_rows:
        ptypes, rtype, n_locs, mp, imps_cfg, n_help = _row_meta(r)
        if mp is not None or imps_cfg or n_help > 0:
            continue
        body = ir_tokens_to_python_body(
            [str(x) for x in r.get("tok_names", [])], ptypes, rtype, num_locals=n_locs
        )
        if body is None:
            continue
        sig_params = ", ".join(f"a{i}" for i in range(len(ptypes)))
        pr = (
            f"Write a concise Python function `def run({sig_params}):` returning {rtype} "
            f"with no extra prose.\nTask: {r['prompt']}\n```python\ndef run({sig_params}):\n"
        )
        py_val_pairs.append((ext.tok.encode(pr), [*ext.tok.encode(body), 151645]))

    lora_py, lora_py_train_info = _train_upper_lora(
        tag="lora_python",
        ext=ext,
        lower_fn=lower_fn,
        train_pairs=py_train_pairs,
        val_pairs=py_val_pairs,
        total_steps=args.steps,
        batch_size=16,
        lr=3e-4,
        seed=7101,
    )

    # Evaluate LoRA-Python T1 + T2 (n_public=4) on PromptLatentBench_v1 & Order & Disambig
    lp_zs_t1, lp_zs_t2, lp_zs_valid = 0, 0, 0
    lp_t1_lat, lp_t1_toks, lp_t2_lat, lp_t2_toks = [], [], [], []
    for t in plb_suite["zero_shot_tasks"]:
        ptypes = list(t["param_types"])
        rtype = str(t["result_type"])
        sig_params = ", ".join(f"a{i}" for i in range(len(ptypes)))
        pr = (
            f"Write a concise Python function `def run({sig_params}):` returning {rtype} "
            f"with no extra prose.\nTask: {t['prompt']}\n```python\ndef run({sig_params}):\n"
        )
        gids1, gtxt1, ms1 = _generate_upper_lora(
            ext, lora_py, ext.tok.encode(pr), max_new_tokens=96, stop_substr="```"
        )
        code1 = f"def run({sig_params}):\n{gtxt1.split('```', 1)[0]}"
        valid1, ok1 = _check_generated_python(code1, t)
        if valid1:
            lp_zs_valid += 1
        lp_t1_lat.append(ms1)
        lp_t1_toks.append(len(gids1))
        if ok1:
            lp_zs_t1 += 1
            lp_zs_t2 += 1
            lp_t2_lat.append(ms1)
            lp_t2_toks.append(len(gids1))
            continue
        trace = _format_failure_trace_python(code1, list(t["hidden_cases"])[:4])
        retry_pr = (
            f"Write a concise Python function `def run({sig_params}):` returning {rtype} "
            f"with no extra prose.\nTask: {t['prompt']}\nPrevious attempt failed test cases: {trace}\n"
            f"Previous code:\n{code1.strip()}\nFix the bug.\n```python\ndef run({sig_params}):\n"
        )
        gids2, gtxt2, ms2 = _generate_upper_lora(
            ext, lora_py, ext.tok.encode(retry_pr), max_new_tokens=96, stop_substr="```"
        )
        code2 = f"def run({sig_params}):\n{gtxt2.split('```', 1)[0]}"
        _, ok2 = _check_generated_python(code2, t)
        if ok2:
            lp_zs_t2 += 1
        lp_t2_lat.append(ms1 + ms2)
        lp_t2_toks.append(len(gids1) + len(gids2))

    lp_ord_ok = 0
    for t in order_tasks:
        ptypes = list(t["param_types"])
        sig_params = ", ".join(f"a{i}" for i in range(len(ptypes)))
        pr = (
            f"Write a concise Python function `def run({sig_params}):` returning {t['result_type']} "
            f"with no extra prose.\nTask: {t['prompt']}\n```python\ndef run({sig_params}):\n"
        )
        _, gtxt, _ = _generate_upper_lora(
            ext, lora_py, ext.tok.encode(pr), max_new_tokens=96, stop_substr="```"
        )
        _, ok = _check_generated_python(f"def run({sig_params}):\n{gtxt.split('```', 1)[0]}", t)
        if ok:
            lp_ord_ok += 1

    lp_dis_ok = 0
    for t in plb_suite["disambiguation_tasks"]:
        ptypes = list(t["param_types"])
        sig_params = ", ".join(f"a{i}" for i in range(len(ptypes)))
        pub_ex = "; ".join(
            f"run({', '.join(str(a['value']) for a in c['args'])}) == {c['expect']['value']}"
            for c in t.get("public_cases", [])
        )
        pr = (
            f"Write a concise Python function `def run({sig_params}):` returning {t['result_type']} "
            f"with no extra prose.\nTask: {t['prompt']} Examples: {pub_ex}\n```python\ndef run({sig_params}):\n"
        )
        _, gtxt, _ = _generate_upper_lora(
            ext, lora_py, ext.tok.encode(pr), max_new_tokens=96, stop_substr="```"
        )
        _, ok = _check_generated_python(f"def run({sig_params}):\n{gtxt.split('```', 1)[0]}", t)
        if ok:
            lp_dis_ok += 1

    del lora_py, py_train_pairs, py_val_pairs
    gc.collect()
    mx.clear_cache()

    # =========================================================================
    # Arm 2 & 3: Controlled LoRA-Wasm-Text (Unconstrained + Grammar-Constrained)
    # =========================================================================
    print(
        "\n=== Arm 2/3: Training Controlled LoRA-Wasm-Text (All 5 Categories + Slices + Comp) ==="
    )
    sep = "\n"
    sep_ids = ext.tok.encode(sep)
    token_bpe_map: dict[str, list[int]] = {
        name: ext.tok.encode(name) + sep_ids
        for name in TYPED_VOCAB_NAMES
        if name not in ("<pad>", "<bos>")
    }

    def _make_wasm_pair(r: dict[str, Any]) -> tuple[list[int], list[int]]:
        ptypes, rtype, n_locs, mp, imps_cfg, n_help = _row_meta(r)
        pr = _format_wasm_prompt(
            str(r["prompt"]),
            ptypes,
            rtype,
            num_locals=n_locs,
            memory_pages=mp,
            imports_cfg=imps_cfg,
            n_helpers=n_help,
        )
        comp = "\n".join(str(t) for t in r.get("tok_names", [])) + "\n"
        return ext.tok.encode(pr), [*ext.tok.encode(comp), 151645]

    wasm_train_pairs: list[tuple[list[int], list[int]]] = []
    wasm_seen_counts: dict[tuple[str, tuple[str, ...]], int] = {}
    for cat_rows in list(train_corpus.values()) + list(train_comp.values()):
        for r in cat_rows:
            key = (str(r["prompt"]), tuple(str(t) for t in r.get("tok_names", [])))
            if wasm_seen_counts.get(key, 0) >= 3:
                continue
            wasm_seen_counts[key] = wasm_seen_counts.get(key, 0) + 1
            wasm_train_pairs.append(_make_wasm_pair(r))
    wasm_val_pairs = [_make_wasm_pair(r) for r in val_rows]

    lora_wasm, lora_wasm_train_info = _train_upper_lora(
        tag="lora_wasm_text",
        ext=ext,
        lower_fn=lower_fn,
        train_pairs=wasm_train_pairs,
        val_pairs=wasm_val_pairs,
        total_steps=args.steps,
        batch_size=16,
        lr=3e-4,
        seed=7202,
    )

    def _parse_and_eval_wasm(
        dc: _DualEvalClient,
        oracle: MaskOracle,
        ir_tokens: list[str],
        t: dict[str, Any],
    ) -> tuple[bool, dict[str, Any] | None]:
        ptypes = list(t["param_types"])
        rtype = str(t["result_type"])
        n_locs = len(t.get("locals") or [])
        allow_mem = t.get("memory_pages") is not None
        imps = [
            {
                "module": im["module"],
                "name": im["name"],
                "params": len(im.get("sig", {}).get("params", [])),
                "result": str(im.get("sig", {}).get("results", ["i32"])[0]),
            }
            for im in (t.get("imports") or [])
        ]
        helpers = list(t.get("helpers") or [])
        try:
            oracle_req = {
                "mode": "typed_wasm",
                "param_types": ptypes,
                "result_type": rtype,
                "num_locals": n_locs,
                "allow_memory": allow_mem,
                "max_body_tokens": 48,
                "max_control_depth": 2,
                "imports": imps,
                "helpers": [h["sig"] for h in helpers] if helpers else [],
                "prefix_names": ir_tokens,
                "decode": True,
            }
            assert oracle._proc.stdin is not None and oracle._proc.stdout is not None
            import json as _json

            oracle._proc.stdin.write(_json.dumps(oracle_req, separators=(",", ":")) + "\n")
            oracle._proc.stdin.flush()
            resp = _json.loads(oracle._proc.stdout.readline())
            if not (
                resp.get("ok") and resp.get("finished") and isinstance(resp.get("module"), dict)
            ):
                return False, None
            mod = resp["module"]
            if helpers:
                mod["helpers"] = helpers
            if t.get("imports"):
                mod["imports"] = list(t["imports"])
            return True, mod
        except Exception:
            return False, None

    with _DualEvalClient(args.binary) as dc, MaskOracle(binary=args.binary) as oracle:
        # 2A: Unconstrained LoRA-Wasm-Text + 2B: Grammar-Constrained LoRA-Wasm-Text
        unc_t1, unc_t2, unc_valid = 0, 0, 0
        unc_t1_lat, unc_t1_toks, unc_t2_lat, unc_t2_toks = [], [], [], []
        con_t1, con_t2, con_valid = 0, 0, 0
        con_t1_lat, con_t1_toks, con_t2_lat, con_t2_toks = [], [], [], []

        for t in plb_suite["zero_shot_tasks"]:
            ptypes = list(t["param_types"])
            rtype = str(t["result_type"])
            n_locs = len(t.get("locals") or [])
            mp = t.get("memory_pages")
            pr = _format_wasm_prompt(
                str(t["prompt"]), ptypes, rtype, num_locals=n_locs, memory_pages=mp
            )
            pr_ids = ext.tok.encode(pr)

            # Unconstrained Turn-1 + Turn-2
            gids1, gtxt1, ms1 = _generate_upper_lora(ext, lora_wasm, pr_ids, max_new_tokens=96)
            toks_u1 = [
                line.strip()
                for line in gtxt1.splitlines()
                if line.strip() and line.strip() in token_bpe_map
            ]
            if "return" in toks_u1:
                toks_u1 = toks_u1[: toks_u1.index("return") + 1]
            v_u1, mod_u1 = _parse_and_eval_wasm(dc, oracle, toks_u1, t)
            if v_u1:
                unc_valid += 1
            ok_u1 = bool(
                v_u1 and mod_u1 and _safe_check_hidden(dc._mcp, mod_u1, list(t["hidden_cases"]))
            )
            unc_t1_lat.append(ms1)
            unc_t1_toks.append(len(gids1))
            if ok_u1:
                unc_t1 += 1
                unc_t2 += 1
                unc_t2_lat.append(ms1)
                unc_t2_toks.append(len(gids1))
            else:
                tr_u = _wasm_failure_trace(dc, mod_u1, toks_u1, list(t["hidden_cases"])[:4])
                r_pr_u = f"{pr}Previous attempt failed: {tr_u}\nFix the IR tokens.\nIR:\n"
                gids2, gtxt2, ms2 = _generate_upper_lora(
                    ext, lora_wasm, ext.tok.encode(r_pr_u), max_new_tokens=96
                )
                toks_u2 = [
                    ln.strip()
                    for ln in gtxt2.splitlines()
                    if ln.strip() and ln.strip() in token_bpe_map
                ]
                if "return" in toks_u2:
                    toks_u2 = toks_u2[: toks_u2.index("return") + 1]
                v_u2, mod_u2 = _parse_and_eval_wasm(dc, oracle, toks_u2, t)
                if v_u2 and mod_u2 and _safe_check_hidden(dc._mcp, mod_u2, list(t["hidden_cases"])):
                    unc_t2 += 1
                unc_t2_lat.append(ms1 + ms2)
                unc_t2_toks.append(len(gids1) + len(gids2))

            # Grammar-Constrained Turn-1 + Turn-2
            toks_c1, mod_c1, bpe_c1, ms_c1 = _generate_wasm_grammar_constrained(
                ext,
                lora_wasm,
                oracle,
                token_bpe_map,
                pr_ids,
                param_types=ptypes,
                result_type=rtype,
                num_locals=n_locs,
                allow_memory=mp is not None,
                imports_cfg=[],
                helpers_cfg=[],
            )
            if mod_c1 is not None:
                con_valid += 1
            ok_c1 = bool(
                mod_c1 is not None and _safe_check_hidden(dc._mcp, mod_c1, list(t["hidden_cases"]))
            )
            con_t1_lat.append(ms_c1)
            con_t1_toks.append(bpe_c1)
            if ok_c1:
                con_t1 += 1
                con_t2 += 1
                con_t2_lat.append(ms_c1)
                con_t2_toks.append(bpe_c1)
            else:
                tr_c = _wasm_failure_trace(dc, mod_c1, toks_c1, list(t["hidden_cases"])[:4])
                r_pr_c = f"{pr}Previous attempt ({' '.join(toks_c1[:16])}) failed: {tr_c}\nFix the IR tokens.\nIR:\n"
                _, mod_c2, bpe_c2, ms_c2 = _generate_wasm_grammar_constrained(
                    ext,
                    lora_wasm,
                    oracle,
                    token_bpe_map,
                    ext.tok.encode(r_pr_c),
                    param_types=ptypes,
                    result_type=rtype,
                    num_locals=n_locs,
                    allow_memory=mp is not None,
                    imports_cfg=[],
                    helpers_cfg=[],
                )
                if mod_c2 is not None and _safe_check_hidden(
                    dc._mcp, mod_c2, list(t["hidden_cases"])
                ):
                    con_t2 += 1
                con_t2_lat.append(ms_c1 + ms_c2)
                con_t2_toks.append(bpe_c1 + bpe_c2)

        # OrderSensitivity (20)
        unc_ord, con_ord = 0, 0
        for t in order_tasks:
            ptypes = list(t["param_types"])
            rtype = str(t["result_type"])
            n_locs = len(t.get("locals") or [])
            mp = t.get("memory_pages")
            pr = _format_wasm_prompt(
                str(t["prompt"]), ptypes, rtype, num_locals=n_locs, memory_pages=mp
            )
            _, gtxt, _ = _generate_upper_lora(ext, lora_wasm, ext.tok.encode(pr), max_new_tokens=96)
            toks_u = [
                ln.strip() for ln in gtxt.splitlines() if ln.strip() and ln.strip() in token_bpe_map
            ]
            if "return" in toks_u:
                toks_u = toks_u[: toks_u.index("return") + 1]
            v_u, m_u = _parse_and_eval_wasm(dc, oracle, toks_u, t)
            if v_u and m_u and _safe_check_hidden(dc._mcp, m_u, list(t["hidden_cases"])):
                unc_ord += 1

            _, m_c, _, _ = _generate_wasm_grammar_constrained(
                ext,
                lora_wasm,
                oracle,
                token_bpe_map,
                ext.tok.encode(pr),
                param_types=ptypes,
                result_type=rtype,
                num_locals=n_locs,
                allow_memory=mp is not None,
                imports_cfg=[],
                helpers_cfg=[],
            )
            if m_c is not None and _safe_check_hidden(dc._mcp, m_c, list(t["hidden_cases"])):
                con_ord += 1

        # SliceBench_v1 (16)
        unc_sl_v, unc_sl_ok, con_sl_v, con_sl_ok = 0, 0, 0, 0
        for t, prompt in slice_pairs:
            ptypes = list(t["param_types"])
            rtype = str(t["result_type"])
            n_locs = len(t.get("locals") or [])
            helpers = list(t["helpers"]) if t.get("helpers") else []
            helpers_sigs = [h["sig"] for h in helpers]
            pr = _format_wasm_prompt(
                prompt, ptypes, rtype, num_locals=n_locs, memory_pages=t.get("memory_pages")
            )

            _, gtxt, _ = _generate_upper_lora(ext, lora_wasm, ext.tok.encode(pr), max_new_tokens=96)
            toks_u = [
                ln.strip() for ln in gtxt.splitlines() if ln.strip() and ln.strip() in token_bpe_map
            ]
            if "return" in toks_u:
                toks_u = toks_u[: toks_u.index("return") + 1]
            v_u, m_u = _parse_and_eval_wasm(dc, oracle, toks_u, t)
            if v_u and m_u is not None:
                unc_sl_v += 1
                if _check_slice_cases(dc._mcp, m_u, list(t["typed_cases"])):
                    unc_sl_ok += 1

            _, m_c, _, _ = _generate_wasm_grammar_constrained(
                ext,
                lora_wasm,
                oracle,
                token_bpe_map,
                ext.tok.encode(pr),
                param_types=ptypes,
                result_type=rtype,
                num_locals=n_locs,
                allow_memory=t.get("memory_pages") is not None,
                imports_cfg=[],
                helpers_cfg=helpers_sigs,
            )
            if m_c is not None:
                if helpers:
                    m_c["helpers"] = helpers
                if t.get("memory_pages") is not None and m_c.get("memory_pages") is None:
                    m_c["memory_pages"] = t["memory_pages"]
                con_sl_v += 1
                if _check_slice_cases(dc._mcp, m_c, list(t["typed_cases"])):
                    con_sl_ok += 1

        # CompositionalBench_v1 (20)
        unc_cp_v, unc_cp_ok, con_cp_v, con_cp_ok = 0, 0, 0, 0
        for t, prompt in comp_pairs:
            ptypes = list(t["param_types"])
            rtype = str(t["result_type"])
            n_locs = len(t.get("locals") or [])
            helpers = list(t["helpers"]) if t.get("helpers") else []
            helpers_sigs = [h["sig"] for h in helpers]
            imps_raw = list(t.get("imports") or [])
            imps_cfg = [
                {
                    "module": im["module"],
                    "name": im["name"],
                    "params": len(im.get("sig", {}).get("params", [])),
                    "result": str(im.get("sig", {}).get("results", ["i32"])[0]),
                }
                for im in imps_raw
            ]
            pr = _format_wasm_prompt(prompt, ptypes, rtype, num_locals=n_locs)

            _, gtxt, _ = _generate_upper_lora(ext, lora_wasm, ext.tok.encode(pr), max_new_tokens=96)
            toks_u = [
                ln.strip() for ln in gtxt.splitlines() if ln.strip() and ln.strip() in token_bpe_map
            ]
            if "return" in toks_u:
                toks_u = toks_u[: toks_u.index("return") + 1]
            v_u, m_u = _parse_and_eval_wasm(dc, oracle, toks_u, t)
            if v_u and m_u is not None:
                unc_cp_v += 1
                if _safe_check_hidden(dc._mcp, m_u, list(t["hidden_cases"])):
                    unc_cp_ok += 1

            _, m_c, _, _ = _generate_wasm_grammar_constrained(
                ext,
                lora_wasm,
                oracle,
                token_bpe_map,
                ext.tok.encode(pr),
                param_types=ptypes,
                result_type=rtype,
                num_locals=n_locs,
                allow_memory=False,
                imports_cfg=imps_cfg,
                helpers_cfg=helpers_sigs,
            )
            if m_c is not None:
                if helpers:
                    m_c["helpers"] = helpers
                if imps_raw:
                    m_c["imports"] = imps_raw
                con_cp_v += 1
                if _safe_check_hidden(dc._mcp, m_c, list(t["hidden_cases"])):
                    con_cp_ok += 1

    payload = {
        "schema_version": 1,
        "arch": "controlled_text_baselines_v7",
        "backbone": "Qwen2.5-Coder-1.5B-Instruct-4bit",
        "corpus_unique_prompts": len(ds["all_prompts"]),
        "lora_config": {
            "layers": [ext.n_layers // 2, ext.n_layers],
            "rank": 16,
            "alpha": 32,
            "targets": ["q_proj", "k_proj", "v_proj", "o_proj"],
            "steps": args.steps,
        },
        "arms": {
            "raw_15b_python": {
                "turn1": raw_py_t1,
                "turn2_n4": raw_py_t2_n4,
            },
            "lora_python_controlled": {
                "training": lora_py_train_info,
                "plb_turn1_solved": lp_zs_t1,
                "plb_turn1_rate": round(lp_zs_t1 / 40.0, 4),
                "plb_turn1_valid_python": lp_zs_valid,
                "plb_turn1_median_ms": round(float(np.median(lp_t1_lat)), 2),
                "plb_turn1_p95_ms": round(float(np.percentile(lp_t1_lat, 95)), 2),
                "plb_turn1_mean_tokens": round(float(np.mean(lp_t1_toks)), 2),
                "plb_turn2_n4_solved": lp_zs_t2,
                "plb_turn2_n4_rate": round(lp_zs_t2 / 40.0, 4),
                "plb_turn2_median_ms": round(float(np.median(lp_t2_lat)), 2),
                "plb_turn2_mean_total_tokens": round(float(np.mean(lp_t2_toks)), 2),
                "order_sensitivity_solved": lp_ord_ok,
                "disambiguation_solved": lp_dis_ok,
                "note_memory_i32_incompatible": 8,
            },
            "lora_wasm_text_unconstrained": {
                "training": lora_wasm_train_info,
                "plb_turn1_solved": unc_t1,
                "plb_turn1_rate": round(unc_t1 / 40.0, 4),
                "plb_turn1_valid_wasm": unc_valid,
                "plb_turn1_valid_rate": round(unc_valid / 40.0, 4),
                "plb_turn1_median_ms": round(float(np.median(unc_t1_lat)), 2),
                "plb_turn1_p95_ms": round(float(np.percentile(unc_t1_lat, 95)), 2),
                "plb_turn1_mean_tokens": round(float(np.mean(unc_t1_toks)), 2),
                "plb_turn2_n4_solved": unc_t2,
                "plb_turn2_n4_rate": round(unc_t2 / 40.0, 4),
                "plb_turn2_median_ms": round(float(np.median(unc_t2_lat)), 2),
                "plb_turn2_mean_total_tokens": round(float(np.mean(unc_t2_toks)), 2),
                "order_sensitivity_solved": unc_ord,
                "slice_valid": unc_sl_v,
                "slice_solved": unc_sl_ok,
                "comp_valid": unc_cp_v,
                "comp_solved": unc_cp_ok,
            },
            "lora_wasm_text_grammar_constrained": {
                "training": lora_wasm_train_info,
                "plb_turn1_solved": con_t1,
                "plb_turn1_rate": round(con_t1 / 40.0, 4),
                "plb_turn1_valid_wasm": con_valid,
                "plb_turn1_valid_rate": round(con_valid / 40.0, 4),
                "plb_turn1_median_ms": round(float(np.median(con_t1_lat)), 2),
                "plb_turn1_p95_ms": round(float(np.percentile(con_t1_lat, 95)), 2),
                "plb_turn1_mean_tokens": round(float(np.mean(con_t1_toks)), 2),
                "plb_turn2_n4_solved": con_t2,
                "plb_turn2_n4_rate": round(con_t2 / 40.0, 4),
                "plb_turn2_median_ms": round(float(np.median(con_t2_lat)), 2),
                "plb_turn2_mean_total_tokens": round(float(np.mean(con_t2_toks)), 2),
                "order_sensitivity_solved": con_ord,
                "slice_valid": con_sl_v,
                "slice_solved": con_sl_ok,
                "comp_valid": con_cp_v,
                "comp_solved": con_cp_ok,
            },
            "direct_latent_decoder_v3_warm_live": {
                "plb_turn1_fast_solved": direct_zs_hits,
                "plb_turn1_fast_rate": round(direct_zs_hits / 40.0, 4),
                "plb_turn1_valid_wasm": direct_zs_valid,
                "plb_turn1_median_ms": round(float(np.median(direct_lat)), 2),
                "plb_turn1_p95_ms": round(float(np.percentile(direct_lat, 95)), 2),
                "code_tokens_emitted": 0,
                "order_sensitivity_solved": direct_ord_hits,
                "slice_valid": direct_slice_valid,
                "slice_solved": direct_slice_hits,
                "comp_valid": direct_comp_valid,
                "comp_solved": direct_comp_hits,
                "reference_v600_in_llm_t2_pure_neural": 33,
                "reference_v600_in_llm_t2_closed_loop": 38,
            },
        },
        "total_seconds": round(time.perf_counter() - t_start, 2),
    }
    write_clean_json(args.out, payload)
    print(f"\nSaved Pillar 1 results -> {args.out} ({time.perf_counter() - t_start:.1f}s)")


if __name__ == "__main__":
    main()
