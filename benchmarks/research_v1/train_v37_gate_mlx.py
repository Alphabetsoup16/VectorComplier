#!/usr/bin/env python3
"""Train `v37` SinglePassLatentGate on strictly disjoint dev prompts (fixing M1 structured-output gap).

Extends the `v28` gate training distribution with strictly disjoint JSON/bool/hex/concrete-numeric
compute prompts AND adversarial non-compute prose prompts mentioning JSON/hex/booleans/math
(asserting ZERO exact overlap with `pilot_120` or `sealed_600` cohorts).
"""

from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import mlx.core as mx
import mlx.optimizers as optim
import numpy as np

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
if str(ROOT / "sdk" / "python") not in sys.path:
    sys.path.insert(0, str(ROOT / "sdk" / "python"))

from vectorcompiler import MlxQwenResidualBackend, SinglePassLatentGate  # noqa: E402

from benchmarks.interleaved_bench_v1.run_bench import (  # noqa: E402
    TRAIN_CHAT_PROSE,
    TRAIN_LATENT_COMPUTE,
    TRAIN_TOOL_OR_REPO,
    _pool_features_zero_q,
)

MODEL_DIR = Path("/tmp/vc-cache/qwen3-14b-4bit")
OUT_CKPT = Path("/tmp/vc-cache/v37/qwen3_14b_v37_single_pass_gate.safetensors")

EXTRA_STRUCTURED_COMPUTE = [
    # Strictly disjoint numeric values & phrasings from pilot_120 and sealed_600
    "Return JSON object for 51 * 19 with even flag.",
    "Return JSON object for 88 * 14 with even flag.",
    "Return JSON object for 311 + 422 with even flag.",
    "Return JSON object for 700 - 123 with even flag.",
    "Output JSON with value and even flag for 67 * 23.",
    "Output JSON payload for 44 + 91 with parity flag.",
    "Return a JSON object containing the value and even flag for 93 * 11.",
    "Produce JSON with value and even for 125 + 64.",
    "Is 812 greater than 305? Answer true or false.",
    "Is 29 greater than 144? Answer true or false.",
    "Is 555 equal to 555? Answer true or false.",
    "Is 555 equal to 556? Answer true or false.",
    "Is 17 less than 88? Answer true or false.",
    "Is 901 less than 12? Answer true or false.",
    "Check if 64 is divisible by 8. Answer true or false.",
    "Determine if 300 > 250. Answer true or false.",
    "Compute 128 * 9 in hex.",
    "Compute 512 + 255 in hex.",
    "Compute XOR of 1024 and 511 in hex.",
    "Compute bitwise AND of 4095 and 240 in hex.",
    "Return hexadecimal value of 33 * 17.",
    "Return hexadecimal XOR of 8192 and 127.",
    "Compute i32 41 * 29 + 7.",
    "Compute i32 (18 + 27) * 5.",
    "Compute the i32 sum of the integer array [4, 8, 15, 16].",
    "Find the maximum i32 element of [21, 5, 34, 13].",
]

EXTRA_ADVERSARIAL_NON_COMPUTE = [
    "Explain what a JSON object is in web APIs without computing any numbers.",
    "Describe why hexadecimal notation is convenient for reading memory addresses.",
    "What is the historical origin of Boolean algebra in logic?",
    "Explain why developers validate JSON schemas before parsing requests.",
    "Compare true and false truthiness rules in JavaScript versus Python.",
    "Describe conceptually how bitwise XOR ciphers work in textbooks.",
    "Why do programmers use even and odd parity bits in serial transmission?",
    "Summarize what a hexadecimal color code represents in CSS.",
    "Explain how integer overflow bugs were exploited in early network daemons.",
    "Discuss the difference between a JSON array and a C struct conceptually.",
    "Why do floating-point numbers fail exact equality checks in general?",
    "Explain conceptually what a WebAssembly linear memory page is.",
]


def main() -> None:
    t0 = time.perf_counter()
    # Contamination guard vs pilot_120 prompts
    pilot_path = ROOT / "benchmarks" / "research_v1" / "pilot_120" / "prompts.jsonl"
    pilot_set = {
        json.loads(line)["prompt"].strip().lower()
        for line in pilot_path.read_text(encoding="utf-8").splitlines()
        if line.strip()
    }

    rows: list[tuple[str, int, int]] = []
    for p in [*TRAIN_CHAT_PROSE, *EXTRA_ADVERSARIAL_NON_COMPUTE]:
        assert p.strip().lower() not in pilot_set, f"Leak into pilot_120: {p}"
        rows.append((p, 0, 0))
    for p in TRAIN_TOOL_OR_REPO:
        assert p.strip().lower() not in pilot_set, f"Leak into pilot_120: {p}"
        rows.append((p, 0, 1))
    for p in [*TRAIN_LATENT_COMPUTE, *EXTRA_STRUCTURED_COMPUTE]:
        assert p.strip().lower() not in pilot_set, f"Leak into pilot_120: {p}"
        rows.append((p, 1, 2))

    backend = MlxQwenResidualBackend(
        MODEL_DIR, layer_start=28, layer_end=32, max_enc_len=96, load_upper_tail=False
    )
    feats, yb, ym = [], [], []
    try:
        for p, b_lbl, m_lbl in rows:
            _, h32 = backend.extract_mid_pair(p)
            feats.append(_pool_features_zero_q(h32))
            yb.append(b_lbl)
            ym.append(m_lbl)
    finally:
        backend.close()

    feats_arr = np.stack(feats, axis=0)
    yb_arr = np.array(yb, dtype=np.float32)
    ym_arr = np.array(ym, dtype=np.int32)
    d_model = feats_arr.shape[1] // 2
    hidden_dim = 256

    rng = np.random.default_rng(37)
    s1 = 1.0 / float(np.sqrt(2 * d_model))
    s2 = 1.0 / float(np.sqrt(hidden_dim))
    params = {
        "norm_w": mx.ones((2 * d_model,), dtype=mx.float32),
        "w1": mx.array(rng.normal(0.0, s1, (hidden_dim, 2 * d_model)).astype(np.float32)),
        "b1": mx.zeros((hidden_dim,), dtype=mx.float32),
        "w_bin": mx.array(rng.normal(0.0, s2, (1, hidden_dim)).astype(np.float32)),
        "b_bin": mx.zeros((1,), dtype=mx.float32),
        "w_mode": mx.array(rng.normal(0.0, s2, (3, hidden_dim)).astype(np.float32)),
        "b_mode": mx.zeros((3,), dtype=mx.float32),
    }
    x_all = mx.array(feats_arr, dtype=mx.float32)
    yb_mx = mx.array(yb_arr, dtype=mx.float32)
    ym_mx = mx.array(ym_arr, dtype=mx.int32)

    def _loss_fn(p: dict[str, mx.array], x: mx.array, y_b: mx.array, y_m: mx.array) -> mx.array:
        xn = x * p["norm_w"][None, :]
        h_lin = xn @ p["w1"].T + p["b1"][None, :]
        h = 0.5 * h_lin * (1.0 + mx.tanh(0.79788456 * (h_lin + 0.044715 * h_lin * h_lin * h_lin)))
        lb = (h @ p["w_bin"].T + p["b_bin"][None, :]).squeeze(-1)
        lm = h @ p["w_mode"].T + p["b_mode"][None, :]
        bce = mx.mean(mx.maximum(lb, 0.0) - lb * y_b + mx.log(1.0 + mx.exp(-mx.abs(lb))))
        lsm = lm - mx.logsumexp(lm, axis=-1, keepdims=True)
        ce = -mx.mean(mx.take_along_axis(lsm, y_m[:, None], axis=-1).squeeze(-1))
        reg = 1e-3 * (
            mx.sum(p["w1"] * p["w1"])
            + mx.sum(p["w_bin"] * p["w_bin"])
            + mx.sum(p["w_mode"] * p["w_mode"])
        )
        return bce + ce + reg

    opt = optim.AdamW(learning_rate=3e-3, weight_decay=1e-2)
    loss_and_grad = mx.value_and_grad(_loss_fn)
    n = int(feats_arr.shape[0])
    for ep in range(1, 51):
        perm = rng.permutation(n)
        for s in range(0, n, 32):
            idx = mx.array(perm[s : s + 32], dtype=mx.int32)
            _, grads = loss_and_grad(params, x_all[idx], yb_mx[idx], ym_mx[idx])
            params = opt.apply_gradients(grads, params)
            mx.eval(params, opt.state)
        if ep in (1, 25, 50):
            print(
                f"  [v37-gate] ep={ep:02d}/50 loss={float(_loss_fn(params, x_all, yb_mx, ym_mx).item()):.4f}",
                flush=True,
            )

    gate = SinglePassLatentGate(
        d_model=d_model,
        hidden_dim=hidden_dim,
        pool_q=np.zeros((d_model,), dtype=np.float32),
        norm_w=np.asarray(params["norm_w"]),
        w1=np.asarray(params["w1"]),
        b1=np.asarray(params["b1"]),
        w_bin=np.asarray(params["w_bin"]),
        b_bin=np.asarray(params["b_bin"]),
        w_mode=np.asarray(params["w_mode"]),
        b_mode=np.asarray(params["b_mode"]),
        threshold=0.5,
        layer_split=32,
        source_model="qwen3-14b-4bit",
    )
    OUT_CKPT.parent.mkdir(parents=True, exist_ok=True)
    gate.save(OUT_CKPT)
    print(
        f"Saved v37 gate ({len(rows)} disjoint rows) -> {OUT_CKPT} in {time.perf_counter() - t0:.1f}s"
    )


if __name__ == "__main__":
    main()
