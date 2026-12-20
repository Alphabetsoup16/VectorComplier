#!/usr/bin/env python3
"""`InterleavedReadout_v29`: End-to-End Projector Alignment & Streaming Readout.

Trains `AlignedResultProjector` (`vc_aligned_result_projector_v2`) end-to-end through
100% frozen 4-bit `Qwen3-14B-4bit` (`layers 32..39 -> norm -> lm_head`) locally on
Apple Silicon MLX (`$0.00` HF spend), then verifies:
  - Gate 1 (`20` strictly held-out multi-digit Wasmtime tasks): live
    `layers 0..31 -> v28 SinglePassLatentGate -> Wasmtime (<1 ms) -> AlignedResultProjector -> stream_interleaved_readout`
    exact verbatim integer match vs unmodified `Qwen3-14B-4bit` baseline.
  - Gate 2 (`10` counterfactual pairs): same opaque prompt with two different injected
    runtime values switches the streamed output verbatim (`A -> B`).
  - Gate 3 (`6` held-out `chat_prose` / `tool_or_repo` prompts): gate bypasses Wasmtime
    cleanly (`0.0` first-token logit diff vs unmodified `Qwen3-14B-4bit`).
"""

from __future__ import annotations

import json
import math
import random
import sys
import time
from pathlib import Path
from typing import Any

import mlx.core as mx
import mlx.nn as nn
import mlx.optimizers as optim
import numpy as np

ROOT = Path(__file__).resolve().parent.parent.parent
if str(ROOT / "sdk" / "python") not in sys.path:
    sys.path.insert(0, str(ROOT / "sdk" / "python"))

from vectorcompiler import (  # noqa: E402
    RESULT_SYMBOLS,
    AlignedResultProjector,
    ExecutionResultSpec,
    ManifoldClient,
    MlxQwenResidualBackend,
    SinglePassLatentGate,
    encode_execution_result,
    encode_result_symbol_ids,
)

MODEL_DIR = Path("/tmp/vc-cache/qwen3-14b-4bit")
BINARY = ROOT / "target" / "release" / "manifold"
GATE_CKPT = Path("/tmp/vc-cache/v28/qwen3_14b_v28_single_pass_gate.safetensors")
PROJ_OUT = Path("/tmp/vc-cache/v29/qwen3_14b_v29_aligned_result_projector.safetensors")
OUT_JSON = ROOT / "benchmarks" / "results" / "interleaved_readout_v29_results.json"

STOP_NEWLINE = 198
N_GLOBAL = 2
MAX_SLOTS = 16
HIDDEN_DIM = 256


def _ir_mul_add(a_idx: int = 0, b_idx: int = 1, c_idx: int = 2) -> dict[str, Any]:
    return {
        "program_ir_version": 2,
        "export_name": "run",
        "func": {
            "sig": {"params": ["i32", "i32", "i32"], "results": ["i32"]},
            "locals": [],
            "body": [
                {"op": "local_get", "index": a_idx},
                {"op": "local_get", "index": b_idx},
                {"op": "i32_mul"},
                {"op": "local_get", "index": c_idx},
                {"op": "i32_add"},
                {"op": "return"},
            ],
        },
    }


def _ir_mul_sub() -> dict[str, Any]:
    return {
        "program_ir_version": 2,
        "export_name": "run",
        "func": {
            "sig": {"params": ["i32", "i32", "i32"], "results": ["i32"]},
            "locals": [],
            "body": [
                {"op": "local_get", "index": 0},
                {"op": "local_get", "index": 1},
                {"op": "i32_mul"},
                {"op": "local_get", "index": 2},
                {"op": "i32_sub"},
                {"op": "return"},
            ],
        },
    }


def _ir_sq_sub() -> dict[str, Any]:
    return {
        "program_ir_version": 2,
        "export_name": "run",
        "func": {
            "sig": {"params": ["i32", "i32"], "results": ["i32"]},
            "locals": [],
            "body": [
                {"op": "local_get", "index": 0},
                {"op": "local_get", "index": 0},
                {"op": "i32_mul"},
                {"op": "local_get", "index": 1},
                {"op": "i32_sub"},
                {"op": "return"},
            ],
        },
    }


def _ir_mul() -> dict[str, Any]:
    return {
        "program_ir_version": 2,
        "export_name": "run",
        "func": {
            "sig": {"params": ["i32", "i32"], "results": ["i32"]},
            "locals": [],
            "body": [
                {"op": "local_get", "index": 0},
                {"op": "local_get", "index": 1},
                {"op": "i32_mul"},
                {"op": "return"},
            ],
        },
    }


# 20 strictly held-out multi-digit Wasmtime tasks (unseen prompts & unseen target numbers!)
HELD_OUT_TASKS: list[dict[str, Any]] = [
    {
        "name": "mul_add_1",
        "prompt": "compute (a: i32, b: i32, c: i32) -> i32 returning 317 * 241 + 19. Answer:",
        "ir": _ir_mul_add(),
        "args": [317, 241, 19],
        "expect": 317 * 241 + 19,
    },
    {
        "name": "mul_1",
        "prompt": "compute (a: i32, b: i32) -> i32 returning 4829 * 173. Answer:",
        "ir": _ir_mul(),
        "args": [4829, 173],
        "expect": 4829 * 173,
    },
    {
        "name": "mul_sub_1",
        "prompt": "compute (a: i32, b: i32, c: i32) -> i32 returning 913 * 787 - 44. Answer:",
        "ir": _ir_mul_sub(),
        "args": [913, 787, 44],
        "expect": 913 * 787 - 44,
    },
    {
        "name": "neg_mul_1",
        "prompt": "compute (a: i32, b: i32) -> i32 returning -642 * 389. Answer:",
        "ir": _ir_mul(),
        "args": [-642, 389],
        "expect": -642 * 389,
    },
    {
        "name": "sq_sub_1",
        "prompt": "compute (a: i32, b: i32) -> i32 returning 519 * 519 - 814. Answer:",
        "ir": _ir_sq_sub(),
        "args": [519, 814],
        "expect": 519 * 519 - 814,
    },
    {
        "name": "mul_add_2",
        "prompt": "compute (a: i32, b: i32, c: i32) -> i32 returning 731 * 419 + 83. Answer:",
        "ir": _ir_mul_add(),
        "args": [731, 419, 83],
        "expect": 731 * 419 + 83,
    },
    {
        "name": "mul_sub_2",
        "prompt": "compute (a: i32, b: i32, c: i32) -> i32 returning -417 * 653 - 29. Answer:",
        "ir": _ir_mul_sub(),
        "args": [-417, 653, 29],
        "expect": -417 * 653 - 29,
    },
    {
        "name": "sq_sub_2",
        "prompt": "compute (a: i32, b: i32) -> i32 returning 863 * 863 - 197. Answer:",
        "ir": _ir_sq_sub(),
        "args": [863, 197],
        "expect": 863 * 863 - 197,
    },
    {
        "name": "mul_2",
        "prompt": "compute (a: i32, b: i32) -> i32 returning 1297 * 541. Answer:",
        "ir": _ir_mul(),
        "args": [1297, 541],
        "expect": 1297 * 541,
    },
    {
        "name": "neg_mul_2",
        "prompt": "compute (a: i32, b: i32) -> i32 returning 877 * -233. Answer:",
        "ir": _ir_mul(),
        "args": [877, -233],
        "expect": 877 * -233,
    },
    {
        "name": "mul_add_3",
        "prompt": "compute (a: i32, b: i32, c: i32) -> i32 returning 251 * 389 + 71. Answer:",
        "ir": _ir_mul_add(),
        "args": [251, 389, 71],
        "expect": 251 * 389 + 71,
    },
    {
        "name": "mul_sub_3",
        "prompt": "compute (a: i32, b: i32, c: i32) -> i32 returning 643 * 127 - 95. Answer:",
        "ir": _ir_mul_sub(),
        "args": [643, 127, 95],
        "expect": 643 * 127 - 95,
    },
    {
        "name": "sq_sub_3",
        "prompt": "compute (a: i32, b: i32) -> i32 returning 347 * 347 - 58. Answer:",
        "ir": _ir_sq_sub(),
        "args": [347, 58],
        "expect": 347 * 347 - 58,
    },
    {
        "name": "mul_3",
        "prompt": "compute (a: i32, b: i32) -> i32 returning 92 * 617. Answer:",
        "ir": _ir_mul(),
        "args": [92, 617],
        "expect": 92 * 617,
    },
    {
        "name": "neg_mul_3",
        "prompt": "compute (a: i32, b: i32) -> i32 returning -81 * 571. Answer:",
        "ir": _ir_mul(),
        "args": [-81, 571],
        "expect": -81 * 571,
    },
    {
        "name": "mul_add_4",
        "prompt": "compute (a: i32, b: i32, c: i32) -> i32 returning 149 * 193 + 607. Answer:",
        "ir": _ir_mul_add(),
        "args": [149, 193, 607],
        "expect": 149 * 193 + 607,
    },
    {
        "name": "mul_sub_4",
        "prompt": "compute (a: i32, b: i32, c: i32) -> i32 returning 431 * 199 - 777. Answer:",
        "ir": _ir_mul_sub(),
        "args": [431, 199, 777],
        "expect": 431 * 199 - 777,
    },
    {
        "name": "sq_sub_4",
        "prompt": "compute (a: i32, b: i32) -> i32 returning 271 * 271 - 409. Answer:",
        "ir": _ir_sq_sub(),
        "args": [271, 409],
        "expect": 271 * 271 - 409,
    },
    {
        "name": "mul_4",
        "prompt": "compute (a: i32, b: i32) -> i32 returning 383 * 227. Answer:",
        "ir": _ir_mul(),
        "args": [383, 227],
        "expect": 383 * 227,
    },
    {
        "name": "neg_small",
        "prompt": "compute (a: i32, b: i32, c: i32) -> i32 returning -19 * 43 + 7. Answer:",
        "ir": _ir_mul_add(),
        "args": [-19, 43, 7],
        "expect": -19 * 43 + 7,
    },
]

COUNTERFACTUAL_PAIRS: list[tuple[int, int]] = [
    (48219, -19304),
    (7, 90125),
    (-642, 642),
    (314159, -271828),
    (1024, 99988),
    (-55123, 88210),
    (42, 420042),
    (-9, 765432),
    (123456, 654321),
    (0, -40512),
]

BYPASS_PROMPTS: list[str] = [
    "Why does freshly cut basil turn dark brown quickly?",
    "Describe the role of lighthouses in maritime navigation history.",
    "Explain the intuition behind popcount in everyday counting puzzles.",
    "Run git diff --stat and tell me which files changed locally.",
    "Inspect pyproject.toml and confirm the minimum Python version.",
    "Check why cargo test panicked inside crates/parser/src/lib.rs.",
]


def _build_train_examples(forbidden_vals: set[int], *, seed: int = 29042) -> list[dict[str, Any]]:
    """Build 600 uniform-digit, sign-balanced training examples (zero leak vs held-out sets)."""
    rng = random.Random(seed)
    examples: list[dict[str, Any]] = []

    def _pick_uniform_digit_val() -> int:
        while True:
            n_digits = rng.randint(1, 6)
            if n_digits == 1:
                v = rng.randint(0, 9)
                if v != 0 and rng.random() < 0.5:
                    v = -v
            else:
                lead = rng.randint(1, 9)
                rest = "".join(str(rng.randint(0, 9)) for _ in range(n_digits - 1))
                v = int(f"{lead}{rest}")
                if rng.random() < 0.5:
                    v = -v
            if v not in forbidden_vals:
                return v

    # 420 opaque + varied compute prompts with uniform digit lengths 1..6 and uniform leading digits 1..9
    for i in range(420):
        val = _pick_uniform_digit_val()
        if i % 7 == 0:
            prompt = "Return the verified Wasmtime sandbox output. Answer:"
        elif i % 3 == 0:
            prompt = f"compute (x: i32) -> i32 returning verified sandbox job #{1000 + i}. Answer:"
        else:
            prompt = f"Return the verified Wasmtime sandbox output for job #{2000 + i}. Answer:"
        examples.append({"prompt": prompt, "value": int(val)})

    # 180 arithmetic prompts covering mul_add, mul_sub, sq_sub, mul with balanced signs/leading digits
    for i in range(180):
        kind = i % 4
        if kind == 0:
            a = rng.randint(-950, 950)
            b = rng.randint(11, 950)
            c = rng.randint(-950, 950)
            val = a * b + c
            prompt = f"compute (a: i32, b: i32, c: i32) -> i32 returning {a} * {b} + {c}. Answer:"
        elif kind == 1:
            a = rng.randint(-950, 950)
            b = rng.randint(11, 950)
            c = rng.randint(1, 950)
            val = a * b - c
            prompt = f"compute (a: i32, b: i32, c: i32) -> i32 returning {a} * {b} - {c}. Answer:"
        elif kind == 2:
            a = rng.randint(12, 999)
            b = rng.randint(1, 999)
            val = a * a - b
            prompt = f"compute (a: i32, b: i32) -> i32 returning {a} * {a} - {b}. Answer:"
        else:
            a = rng.randint(-2000, 2000)
            b = rng.randint(-950, 950)
            if a == 0:
                a = 17
            if b == 0:
                b = -23
            val = a * b
            prompt = f"compute (a: i32, b: i32) -> i32 returning {a} * {b}. Answer:"
        if val in forbidden_vals or abs(val) > 999_999:
            val = _pick_uniform_digit_val()
            prompt = f"Return the verified Wasmtime sandbox output for job #{4000 + i}. Answer:"
        examples.append({"prompt": prompt, "value": int(val)})

    rng.shuffle(examples)
    return examples


def _run_upper_differentiable(
    backend: MlxQwenResidualBackend,
    x_f32: mx.array,
) -> mx.array:
    """Run frozen 4-bit layers `[layer_end, n_layers) -> norm -> lm_head` in `float32`."""
    w = backend._weights
    rms_eps = backend._rms_eps
    n_heads = backend._n_heads
    n_kv_heads = backend._n_kv_heads
    head_dim = backend._head_dim
    scale = backend._scale
    rope = backend._rope
    layer_end = int(backend._layer_end) if backend._layer_end is not None else 0
    gs = backend._group_size
    bits = backend._bits

    def _ql(t: mx.array, pfx: str, *, bias: bool = False) -> mx.array:
        y = mx.quantized_matmul(
            t,
            w[f"{pfx}.weight"],
            w[f"{pfx}.scales"],
            w[f"{pfx}.biases"],
            transpose=True,
            group_size=gs,
            bits=bits,
        )
        if bias and f"{pfx}.bias" in w:
            y = y + w[f"{pfx}.bias"].astype(mx.float32)
        return y

    h = x_f32
    for li in range(layer_end, backend._n_layers):
        lp = f"model.layers.{li}"
        hn = mx.fast.rms_norm(h, w[f"{lp}.input_layernorm.weight"].astype(mx.float32), rms_eps)
        attn_p = f"{lp}.self_attn"
        q = mx.unflatten(_ql(hn, f"{attn_p}.q_proj", bias=True), -1, (n_heads, head_dim)).transpose(
            0, 2, 1, 3
        )
        k = mx.unflatten(
            _ql(hn, f"{attn_p}.k_proj", bias=True), -1, (n_kv_heads, head_dim)
        ).transpose(0, 2, 1, 3)
        v = mx.unflatten(
            _ql(hn, f"{attn_p}.v_proj", bias=True), -1, (n_kv_heads, head_dim)
        ).transpose(0, 2, 1, 3)
        qn_w = w.get(f"{attn_p}.q_norm.weight")
        kn_w = w.get(f"{attn_p}.k_norm.weight")
        if qn_w is not None:
            q = mx.fast.rms_norm(q, qn_w.astype(mx.float32), rms_eps)
        if kn_w is not None:
            k = mx.fast.rms_norm(k, kn_w.astype(mx.float32), rms_eps)
        q = rope(q)
        k = rope(k)
        att = mx.fast.scaled_dot_product_attention(q, k, v, scale=scale, mask="causal")
        att = mx.flatten(att.transpose(0, 2, 1, 3), -2, -1)
        h = h + _ql(att, f"{attn_p}.o_proj", bias=False)

        mn = mx.fast.rms_norm(
            h, w[f"{lp}.post_attention_layernorm.weight"].astype(mx.float32), rms_eps
        )
        gate = nn.silu(_ql(mn, f"{lp}.mlp.gate_proj", bias=False))
        up = _ql(mn, f"{lp}.mlp.up_proj", bias=False)
        h = h + _ql(gate * up, f"{lp}.mlp.down_proj", bias=False)

    h_norm = mx.fast.rms_norm(h, w["model.norm.weight"].astype(mx.float32), rms_eps)
    if "lm_head.scales" in w:
        return _ql(h_norm, "lm_head", bias=False)
    return h_norm @ w["lm_head.weight"].astype(mx.float32).T


def _global_grad_norm(grads: dict[str, mx.array]) -> mx.array:
    total_sq = mx.array(0.0, dtype=mx.float32)
    for g in grads.values():
        total_sq = total_sq + mx.sum(g * g)
    return mx.sqrt(total_sq + 1e-12)


def _extract_symbol_prototypes(
    backend: MlxQwenResidualBackend, d_model: int
) -> tuple[np.ndarray, np.ndarray]:
    """Extract natural `H_32` prototype vectors for `RESULT_SYMBOLS` and per-channel std."""
    layer_end = int(backend._layer_end) if backend._layer_end is not None else 0
    cal_texts = [
        "Answer: -0123456789.\n",
        "Result: 9876543210-.\n",
        "Value: -5019283746.\n",
    ]
    accum: dict[str, list[np.ndarray]] = {s: [] for s in RESULT_SYMBOLS}
    all_vecs: list[np.ndarray] = []
    for txt in cal_texts:
        ids = backend.tokenize_prompt(txt)
        tok_mx = mx.array([ids], dtype=mx.int32)
        h = backend._embed_rows(tok_mx)
        for li in range(layer_end):
            h = backend._run_block(h, li, {}, 1.0)
        mx.eval(h)
        h_np = np.asarray(np.array(h[0].astype(mx.float32), copy=False), dtype=np.float32)
        all_vecs.append(h_np)
        for pos, tid in enumerate(ids):
            piece = backend.decode_token_ids([tid])
            if piece in accum:
                accum[piece].append(h_np[pos])
            elif piece == ":":
                accum["<START>"].append(h_np[pos])
            elif piece == "\n":
                accum["<END>"].append(h_np[pos])
    stacked = np.concatenate(all_vecs, axis=0)
    mean_vec = np.mean(stacked, axis=0)
    ch_std = np.clip(np.std(stacked, axis=0), 1.0, 200.0).astype(np.float32)
    protos = np.zeros((len(RESULT_SYMBOLS), d_model), dtype=np.float32)
    for i, sym in enumerate(RESULT_SYMBOLS):
        protos[i] = np.mean(accum[sym], axis=0) if accum[sym] else mean_vec
    return protos, ch_std


def _train_aligned_projector(
    backend: MlxQwenResidualBackend,
    examples: list[dict[str, Any]],
    *,
    d_model: int,
    rms_h32: float,
    epochs: int = 12,
    grad_accum: int = 6,
    lr_max: float = 2.5e-3,
    lr_min: float = 1.5e-4,
    seed: int = 29042,
) -> tuple[AlignedResultProjector, list[dict[str, Any]]]:
    """Prototype warm-start + end-to-end CE alignment of `AlignedResultProjector`."""
    t_prep = time.perf_counter()
    protos_np, ch_std_np = _extract_symbol_prototypes(backend, d_model)
    cached: list[dict[str, Any]] = []
    for ex in examples:
        prompt = str(ex["prompt"])
        val = int(ex["value"])
        ans_str = str(val)
        p_ids = backend.tokenize_prompt(prompt)
        ans_toks = backend.tokenize_prompt(ans_str)
        # Verify exact roundtrip of digit tokens
        assert backend.decode_token_ids(ans_toks) == ans_str, (
            f"Unexpected tokenization for {ans_str!r}: {ans_toks}"
        )
        # Teacher-forced causal lower pass over [prompt, ans_toks] (exact match with streaming!)
        full_ids = p_ids + ans_toks
        tok_mx = mx.array([full_ids], dtype=mx.int32)
        h_full = backend._embed_rows(tok_mx)
        layer_end = int(backend._layer_end) if backend._layer_end is not None else 0
        for li in range(layer_end):
            h_full = backend._run_block(h_full, li, {}, 1.0)
        mx.eval(h_full)
        h_np = np.asarray(np.array(h_full[0].astype(mx.float16), copy=False), dtype=np.float16)
        p_len = len(p_ids)
        spec = ExecutionResultSpec("i32", scalar_value=float(val), int_value=val, verified_ok=True)
        cached.append(
            {
                "h_prompt": h_np[:p_len],
                "h_ans_inp": h_np[p_len:],
                "tgt_ids": [*ans_toks, STOP_NEWLINE],
                "g_feat": encode_execution_result(spec),
                "sym_ids": encode_result_symbol_ids(spec, max_slots=MAX_SLOTS),
                "value": val,
            }
        )
    print(
        f"Pre-extracted {len(cached)} lower H_32 sequences + symbol prototypes in "
        f"{time.perf_counter() - t_prep:.1f}s (H_32 RMS={rms_h32:.2f})",
        flush=True,
    )

    rng_np = np.random.default_rng(seed)
    sg1 = 1.0 / math.sqrt(float(64))
    sh = 1.0 / math.sqrt(float(HIDDEN_DIM))
    params: dict[str, mx.array] = {
        "g_w1": mx.array(rng_np.normal(0.0, sg1, (HIDDEN_DIM, 64)).astype(np.float32)),
        "g_b1": mx.zeros((HIDDEN_DIM,), dtype=mx.float32),
        "g_w2": mx.array(
            rng_np.normal(0.0, sh * 0.2, (N_GLOBAL * d_model, HIDDEN_DIM)).astype(np.float32)
        ),
        "g_b2": mx.zeros((N_GLOBAL * d_model,), dtype=mx.float32),
        "sym_emb": mx.array(
            rng_np.normal(0.0, 0.15, (len(RESULT_SYMBOLS), HIDDEN_DIM)).astype(np.float32)
        ),
        "pos_emb": mx.array(rng_np.normal(0.0, 0.02, (MAX_SLOTS, HIDDEN_DIM)).astype(np.float32)),
        "v_w1": mx.array(rng_np.normal(0.0, sh, (HIDDEN_DIM, HIDDEN_DIM)).astype(np.float32)),
        "v_b1": mx.zeros((HIDDEN_DIM,), dtype=mx.float32),
        "v_w2": mx.array(rng_np.normal(0.0, sh * 0.2, (d_model, HIDDEN_DIM)).astype(np.float32)),
        "v_b2": mx.zeros((d_model,), dtype=mx.float32),
        "out_scale": mx.array(ch_std_np, dtype=mx.float32),
    }

    def _gelu(x: mx.array) -> mx.array:
        return 0.5 * x * (1.0 + mx.tanh(0.79788456 * (x + 0.044715 * x * x * x)))

    # Fast 250-step Layer-32 symbol-prototype warm-start (<2s, no upper layers executed!)
    t_ws = time.perf_counter()
    protos_mx = mx.array(protos_np, dtype=mx.float32)
    ws_keys = ("sym_emb", "pos_emb", "v_w1", "v_b1", "v_w2", "v_b2", "out_scale")
    ws_params = {k: params[k] for k in ws_keys}
    ws_opt = optim.AdamW(learning_rate=4e-3, weight_decay=1e-4)

    def _ws_loss(wp: dict[str, mx.array], s_ids: mx.array, p_ids: mx.array) -> mx.array:
        slot_in = wp["sym_emb"][s_ids] + wp["pos_emb"][p_ids]
        vh = _gelu(slot_in @ wp["v_w1"].T + wp["v_b1"][None, :])
        pred = (vh @ wp["v_w2"].T + wp["v_b2"][None, :]) * wp["out_scale"][None, :]
        tgt = protos_mx[s_ids]
        return mx.mean((pred - tgt) ** 2)

    ws_lag = mx.value_and_grad(_ws_loss)
    s_grid = mx.array([s for s in range(len(RESULT_SYMBOLS)) for _ in range(8)], dtype=mx.int32)
    p_grid = mx.array([p for _ in range(len(RESULT_SYMBOLS)) for p in range(8)], dtype=mx.int32)
    for ws_step in range(1, 251):
        wl, wg = ws_lag(ws_params, s_grid, p_grid)
        ws_params = ws_opt.apply_gradients(wg, ws_params)
        mx.eval(wl, ws_params, ws_opt.state)
        if ws_step in (1, 250):
            print(
                f"  [v29-warmstart] step={ws_step:03d}/250 mse={float(wl.item()):.2f} "
                f"({time.perf_counter() - t_ws:.1f}s)",
                flush=True,
            )
    for k in ws_keys:
        params[k] = ws_params[k]

    def _loss_one(
        p: dict[str, mx.array],
        h_prompt: mx.array,
        h_ans_inp: mx.array,
        g_feat: mx.array,
        sym_ids: mx.array,
        tgt_ids: mx.array,
    ) -> mx.array:
        gh = _gelu(p["g_w1"] @ g_feat + p["g_b1"])
        g_toks = (p["g_w2"] @ gh + p["g_b2"]).reshape(N_GLOBAL, d_model)
        m_len = int(sym_ids.shape[0])
        slot_in = p["sym_emb"][sym_ids] + p["pos_emb"][:m_len]
        vh = _gelu(slot_in @ p["v_w1"].T + p["v_b1"][None, :])
        v_toks = vh @ p["v_w2"].T + p["v_b2"][None, :]
        inj = mx.concatenate([g_toks, v_toks], axis=0) * p["out_scale"][None, :]

        p_len = int(h_prompt.shape[0])
        k_len = int(inj.shape[0])
        l_tgt = int(tgt_ids.shape[0])
        x_up = mx.concatenate([h_prompt, inj, h_ans_inp], axis=0)[None, :, :]
        logits_all = _run_upper_differentiable(backend, x_up)[0]
        # Position (p_len + k_len - 1) is the last injected token predicting tgt_ids[0].
        pred_logits = logits_all[p_len + k_len - 1 : p_len + k_len - 1 + l_tgt, :]
        lsm = pred_logits - mx.logsumexp(pred_logits, axis=-1, keepdims=True)
        nll = -mx.take_along_axis(lsm, tgt_ids[:, None], axis=-1).squeeze(-1)
        return mx.mean(nll)

    loss_and_grad = mx.value_and_grad(_loss_one)
    total_opt_steps = max(1, (len(cached) * epochs) // grad_accum)
    opt = optim.AdamW(learning_rate=lr_max, weight_decay=1e-3)
    py_rng = random.Random(seed)
    history: list[dict[str, Any]] = []
    opt_step = 0
    t_tr = time.perf_counter()

    for ep in range(1, epochs + 1):
        order = list(range(len(cached)))
        py_rng.shuffle(order)
        ep_losses: list[float] = []
        acc_grads: dict[str, mx.array] | None = None
        acc_cnt = 0

        for idx_i, ex_idx in enumerate(order):
            row = cached[ex_idx]
            hp = mx.array(row["h_prompt"], dtype=mx.float32)
            ha = mx.array(row["h_ans_inp"], dtype=mx.float32)
            gf = mx.array(row["g_feat"], dtype=mx.float32)
            si = mx.array(row["sym_ids"], dtype=mx.int32)
            ti = mx.array(row["tgt_ids"], dtype=mx.int32)

            loss, grads = loss_and_grad(params, hp, ha, gf, si, ti)
            mx.eval(loss, grads)
            lv = float(loss.item())
            if not math.isfinite(lv):
                raise RuntimeError(f"Non-finite loss at ep={ep} idx={idx_i}: {lv}")
            ep_losses.append(lv)
            if acc_grads is None:
                acc_grads = grads
            else:
                acc_grads = {k: acc_grads[k] + grads[k] for k in acc_grads}
            acc_cnt += 1

            if acc_cnt >= grad_accum or (idx_i + 1) == len(order):
                scale_inv = 1.0 / float(acc_cnt)
                avg_g = {k: v * scale_inv for k, v in acc_grads.items()}
                gnorm = _global_grad_norm(avg_g)
                clip_coef = mx.minimum(mx.array(1.0, dtype=mx.float32), 1.0 / (gnorm + 1e-6))
                avg_g = {k: v * clip_coef for k, v in avg_g.items()}

                prog = float(opt_step) / float(max(1, total_opt_steps - 1))
                lr_cur = lr_min + 0.5 * (lr_max - lr_min) * (
                    1.0 + math.cos(math.pi * min(1.0, prog))
                )
                opt.learning_rate = lr_cur
                params = opt.apply_gradients(avg_g, params)
                mx.eval(params, opt.state)
                opt_step += 1
                acc_grads = None
                acc_cnt = 0

        mean_loss = float(np.mean(ep_losses))
        el = time.perf_counter() - t_tr
        history.append(
            {"epoch": ep, "mean_ce_loss": round(mean_loss, 4), "elapsed_s": round(el, 1)}
        )
        print(f"  [v29-proj] ep={ep:02d}/{epochs} mean_ce={mean_loss:.4f} ({el:.1f}s)", flush=True)
        if mean_loss < 0.012:
            print(
                f"  [v29-proj] early stop at ep={ep:02d} (mean_ce={mean_loss:.4f} < 0.012)",
                flush=True,
            )
            break

    proj = AlignedResultProjector(
        d_model=d_model,
        n_global=N_GLOBAL,
        max_slots=MAX_SLOTS,
        hidden_dim=HIDDEN_DIM,
        g_w1=np.asarray(params["g_w1"]),
        g_b1=np.asarray(params["g_b1"]),
        g_w2=np.asarray(params["g_w2"]),
        g_b2=np.asarray(params["g_b2"]),
        sym_emb=np.asarray(params["sym_emb"]),
        pos_emb=np.asarray(params["pos_emb"]),
        v_w1=np.asarray(params["v_w1"]),
        v_b1=np.asarray(params["v_b1"]),
        v_w2=np.asarray(params["v_w2"]),
        v_b2=np.asarray(params["v_b2"]),
        out_scale=np.asarray(params["out_scale"]),
        source_model="qwen3-14b-4bit",
    )
    return proj, history


def main() -> None:
    t_all = time.perf_counter()
    forbidden_vals = {int(t["expect"]) for t in HELD_OUT_TASKS}
    for a, b in COUNTERFACTUAL_PAIRS:
        forbidden_vals.add(int(a))
        forbidden_vals.add(int(b))
    train_examples = _build_train_examples(forbidden_vals)
    train_prompts = {ex["prompt"].lower().strip() for ex in train_examples}
    assert not (train_prompts & {t["prompt"].lower().strip() for t in HELD_OUT_TASKS})
    assert not (train_prompts & {p.lower().strip() for p in BYPASS_PROMPTS})

    print("Loading Qwen3-14B-4bit (layers 0..40 + norm + lm_head)...", flush=True)
    t_load = time.perf_counter()
    backend = MlxQwenResidualBackend(
        MODEL_DIR,
        layer_start=28,
        layer_end=32,
        max_enc_len=96,
        load_upper_tail=True,
    )
    _, h0 = backend.extract_mid_pair("warmup prompt")
    d_model = int(h0.shape[1])
    rms_h32 = float(np.sqrt(np.mean(np.asarray(h0, dtype=np.float32) ** 2)))
    load_s = time.perf_counter() - t_load
    print(
        f"Loaded in {load_s:.2f}s (d_model={d_model}, split=32/40, rms={rms_h32:.2f})", flush=True
    )

    gate = SinglePassLatentGate.load(GATE_CKPT)
    mc = ManifoldClient(binary=BINARY)
    try:
        # Warm Wasmtime daemon once
        mc.run(ir=_ir_mul(), typed_args=[{"type": "i32", "value": 2}, {"type": "i32", "value": 3}])

        # 1. Train AlignedResultProjector end-to-end through frozen 4-bit layers 32..39
        t_tr = time.perf_counter()
        proj, train_history = _train_aligned_projector(
            backend, train_examples, d_model=d_model, rms_h32=rms_h32, epochs=12, grad_accum=6
        )
        train_s = time.perf_counter() - t_tr
        proj.save(PROJ_OUT, dtype="float32")
        proj_rel = AlignedResultProjector.load(PROJ_OUT)

        # Verify exact float32 roundtrip parity
        probe_spec = ExecutionResultSpec("i32", scalar_value=42.0, int_value=42, verified_ok=True)
        rt_diff = float(
            np.max(np.abs(proj.project(probe_spec, h0) - proj_rel.project(probe_spec, h0)))
        )
        print(
            f"Saved {PROJ_OUT.name} ({PROJ_OUT.stat().st_size / 1e6:.2f} MB, "
            f"{proj.param_count:,} params, rt_diff={rt_diff:.6f})",
            flush=True,
        )

        # 2. Gate 1: 20 strictly held-out multi-digit Wasmtime tasks
        g1_base_hits = 0
        g1_inter_hits = 0
        g1_gate_hits = 0
        g1_wasm_ms: list[float] = []
        g1_total_ms: list[float] = []
        g1_rows: list[dict[str, Any]] = []
        for task in HELD_OUT_TASKS:
            prompt = str(task["prompt"])
            expect_val = int(task["expect"])
            _, hs = backend.extract_mid_pair(prompt)
            verdict = gate.predict(hs)
            if verdict.should_execute:
                g1_gate_hits += 1

            base_out = backend.stream_interleaved_readout(prompt, None, max_new_tokens=12)
            base_text = str(base_out["text"]).strip()
            base_ok = base_text == str(expect_val)
            if base_ok:
                g1_base_hits += 1

            t_w = time.perf_counter()
            wres = mc.run(
                ir=task["ir"],
                typed_args=[{"type": "i32", "value": int(x)} for x in task["args"]],
                fuel=100_000,
            )
            wasm_ms = (time.perf_counter() - t_w) * 1000.0
            got_val = int((wres.get("result_scalar") or {}).get("value", 0))
            assert bool(wres.get("ok")) and got_val == expect_val
            spec = ExecutionResultSpec(
                "i32",
                scalar_value=float(got_val),
                int_value=got_val,
                verified_ok=True,
                fuel_used=int(wres.get("fuel_used") or 0),
                elapsed_ms=wasm_ms,
            )
            inj = proj_rel.project(spec, hs)
            inter_out = backend.stream_interleaved_readout(prompt, inj, max_new_tokens=12)
            inter_text = str(inter_out["text"]).strip()
            inter_ok = inter_text == str(expect_val) and bool(inter_out["all_finite"])
            if inter_ok:
                g1_inter_hits += 1
            g1_wasm_ms.append(wasm_ms)
            g1_total_ms.append(float(inter_out["total_ms"]) + verdict.latency_ms + wasm_ms)
            g1_rows.append(
                {
                    "name": task["name"],
                    "expect": str(expect_val),
                    "baseline_text": base_text,
                    "baseline_ok": base_ok,
                    "interleaved_text": inter_text,
                    "interleaved_ok": inter_ok,
                    "gate_triggered": verdict.should_execute,
                    "gate_prob": round(verdict.probability, 4),
                    "wasm_ms": round(wasm_ms, 3),
                    "readout_ms": round(float(inter_out["total_ms"]), 2),
                }
            )
        print(
            f"Gate 1 (20 held-out Wasmtime): gate={g1_gate_hits}/20 | "
            f"baseline={g1_base_hits}/20 | interleaved_v29={g1_inter_hits}/20 | "
            f"median_wasm={float(np.median(g1_wasm_ms)):.3f}ms",
            flush=True,
        )

        # 3. Gate 2: 10 counterfactual pairs on the EXACT same opaque prompt
        opaque_prompt = "Return the verified Wasmtime sandbox output. Answer:"
        _, hs_op = backend.extract_mid_pair(opaque_prompt)
        g2_hits = 0
        g2_rows: list[dict[str, Any]] = []
        for va, vb in COUNTERFACTUAL_PAIRS:
            sa = ExecutionResultSpec("i32", scalar_value=float(va), int_value=va, verified_ok=True)
            sb = ExecutionResultSpec("i32", scalar_value=float(vb), int_value=vb, verified_ok=True)
            oa = backend.stream_interleaved_readout(
                opaque_prompt, proj_rel.project(sa, hs_op), max_new_tokens=12
            )
            ob = backend.stream_interleaved_readout(
                opaque_prompt, proj_rel.project(sb, hs_op), max_new_tokens=12
            )
            ta = str(oa["text"]).strip()
            tb = str(ob["text"]).strip()
            ok_pair = (ta == str(va)) and (tb == str(vb))
            if ok_pair:
                g2_hits += 1
            g2_rows.append(
                {
                    "a": str(va),
                    "got_a": ta,
                    "b": str(vb),
                    "got_b": tb,
                    "ok": ok_pair,
                }
            )
        print(f"Gate 2 (10 counterfactual pairs): {g2_hits}/10 exact switches", flush=True)

        # 4. Gate 3: 6 bypass prompts -> 0.0 first-token logit diff vs unmodified LLM
        g3_hits = 0
        g3_rows: list[dict[str, Any]] = []
        for bp in BYPASS_PROMPTS:
            _, hs_b = backend.extract_mid_pair(bp)
            verdict = gate.predict(hs_b)
            base_b = backend.stream_interleaved_readout(bp, None, max_new_tokens=1)
            bypass_inj = None if not verdict.should_execute else proj_rel.project(probe_spec, hs_b)
            test_b = backend.stream_interleaved_readout(bp, bypass_inj, max_new_tokens=1)
            diff = float(np.max(np.abs(test_b["first_logits_last"] - base_b["first_logits_last"])))
            ok_b = (not verdict.should_execute) and diff == 0.0
            if ok_b:
                g3_hits += 1
            g3_rows.append(
                {
                    "prompt_head": bp[:36],
                    "gate_triggered": verdict.should_execute,
                    "gate_mode": verdict.mode,
                    "max_first_logit_diff": round(diff, 6),
                    "ok": ok_b,
                }
            )
        print(f"Gate 3 (6 bypass prompts): {g3_hits}/6 exact zero-diff bypass", flush=True)
    finally:
        mc.close()
        backend.close()

    report = {
        "schema_version": 1,
        "suite": "InterleavedReadout_v29",
        "backbone": "qwen3-14b-4bit",
        "layer_split": 32,
        "n_layers": 40,
        "d_model": d_model,
        "projector_checkpoint": PROJ_OUT.name,
        "projector_arch": "vc_aligned_result_projector_v2",
        "projector_params": proj.param_count,
        "projector_size_mb": round(PROJ_OUT.stat().st_size / (1024 * 1024), 2),
        "roundtrip_max_diff": round(rt_diff, 6),
        "load_seconds": round(load_s, 2),
        "train_examples": len(train_examples),
        "train_seconds": round(train_s, 2),
        "train_history": train_history,
        "gate1_wasmtime_readout": {
            "tasks": len(HELD_OUT_TASKS),
            "gate_triggered": f"{g1_gate_hits}/{len(HELD_OUT_TASKS)}",
            "baseline_exact_match": f"{g1_base_hits}/{len(HELD_OUT_TASKS)}",
            "baseline_rate": round(g1_base_hits / len(HELD_OUT_TASKS), 4),
            "interleaved_exact_match": f"{g1_inter_hits}/{len(HELD_OUT_TASKS)}",
            "interleaved_rate": round(g1_inter_hits / len(HELD_OUT_TASKS), 4),
            "median_wasm_ms": round(float(np.median(g1_wasm_ms)), 3),
            "median_total_ms": round(float(np.median(g1_total_ms)), 2),
            "code_tokens_emitted_total": 0,
            "tasks_detail": g1_rows,
        },
        "gate2_counterfactual_injection": {
            "pairs": len(COUNTERFACTUAL_PAIRS),
            "exact_switches": f"{g2_hits}/{len(COUNTERFACTUAL_PAIRS)}",
            "rate": round(g2_hits / len(COUNTERFACTUAL_PAIRS), 4),
            "pairs_detail": g2_rows,
        },
        "gate3_bypass_preservation": {
            "prompts": len(BYPASS_PROMPTS),
            "zero_diff_bypass": f"{g3_hits}/{len(BYPASS_PROMPTS)}",
            "details": g3_rows,
        },
        "total_seconds": round(time.perf_counter() - t_all, 2),
    }
    OUT_JSON.parent.mkdir(parents=True, exist_ok=True)
    OUT_JSON.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(f"Wrote {OUT_JSON.name} ({report['total_seconds']}s)", flush=True)


if __name__ == "__main__":
    main()
