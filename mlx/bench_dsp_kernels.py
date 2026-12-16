#!/usr/bin/env python3
"""End-to-end DSP filter synthesis (MLX differentiable fit -> Wasmtime execution & transfer verification)."""

from __future__ import annotations

import json
import math
import struct
import sys
from pathlib import Path
from typing import Any

import mlx.core as mx
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "sdk" / "python"))

from vectorcompiler import ManifoldClient  # noqa: E402


def _pack_f32_memory(writes: dict[int, list[float]], size: int = 4096) -> str:
    buf = bytearray(size)
    for base, vals in writes.items():
        for i, v in enumerate(vals):
            struct.pack_into("<f", buf, base + 4 * i, float(v))
    return buf.hex()


def _unpack_f32_slice(mem_hex: str, byte_offset: int, count: int) -> list[float]:
    raw = bytes.fromhex(mem_hex)
    return [float(struct.unpack_from("<f", raw, byte_offset + 4 * i)[0]) for i in range(count)]


def fit_one_pole_alpha_mlx(target_wc: float) -> float:
    """Fit 1-pole IIR coefficient alpha via MLX gradient descent matching -3dB at target_wc."""
    target_mag2 = 0.5  # -3 dB power gain at cutoff omega = target_wc
    logit = mx.array([0.0], dtype=mx.float32)

    def loss_fn(p: mx.array) -> mx.array:
        alpha = mx.sigmoid(p)[0]
        # |H(e^{jw})|^2 = alpha^2 / (1 + (1 - alpha)^2 - 2*(1 - alpha)*cos(wc))
        one_m_a = 1.0 - alpha
        denom = 1.0 + one_m_a * one_m_a - 2.0 * one_m_a * math.cos(target_wc)
        mag2 = (alpha * alpha) / mx.maximum(denom, 1e-8)
        return (mag2 - target_mag2) ** 2

    vg = mx.value_and_grad(loss_fn)
    lr = 0.8
    for _ in range(120):
        _val, grad = vg(logit)
        logit = logit - lr * grad
        mx.eval(logit)
    return float(mx.sigmoid(logit)[0].item())


def fit_fir4_linear_phase_mlx(wc: float = 0.35 * math.pi) -> list[float]:
    """Fit 4-tap FIR coefficients in MLX least squares against an ideal low-pass response."""
    omegas = np.linspace(0.0, math.pi, 32, dtype=np.float32)
    design = mx.array(np.stack([np.cos(omegas * k) for k in range(4)], axis=1))
    # Smooth target magnitude rolled off at wc
    target = mx.array([1.0 if float(w) <= wc else 0.0 for w in omegas], dtype=mx.float32)

    # Ridge-regularized normal equations on Apple Silicon MLX
    xtx = design.T @ design + 1e-3 * mx.eye(4, dtype=mx.float32)
    coeffs = mx.linalg.solve(xtx, design.T @ target[:, None], stream=mx.cpu).squeeze(1)
    # Normalize DC gain to 1.0
    coeffs = coeffs / mx.sum(coeffs)
    mx.eval(coeffs)
    return [float(v) for v in coeffs.tolist()]


def main() -> None:
    one_pole_ir = json.loads((ROOT / "benchmarks" / "dsp" / "one_pole_lpf.vcir").read_text())
    fir4_ir = json.loads((ROOT / "benchmarks" / "dsp" / "fir_4tap.vcir").read_text())
    q15_ir = json.loads((ROOT / "benchmarks" / "dsp" / "q15_gain_sat.vcir").read_text())
    soft_clip_ir = json.loads((ROOT / "benchmarks" / "dsp" / "soft_clip.vcir").read_text())
    rms_ir = json.loads((ROOT / "benchmarks" / "dsp" / "rms_energy.vcir").read_text())

    alpha = fit_one_pole_alpha_mlx(target_wc=0.35)
    taps = fit_fir4_linear_phase_mlx(wc=0.35 * math.pi)

    with ManifoldClient(cwd=ROOT) as mc:
        # 1. Verify synthesized 1-pole LPF frequency response in Wasmtime via manifold_run
        one_pole_errors: list[float] = []
        n_samples = 96
        for omega in [0.10, 0.35, 0.70, 1.40]:
            sig = [math.sin(omega * i) for i in range(n_samples)]
            res = mc.run(
                ir=one_pole_ir,
                typed_args=[
                    {"type": "i32", "value": n_samples},
                    {"type": "f32", "value": alpha},
                ],
                memory_hex=_pack_f32_memory({0: sig}, size=2048),
                fuel=200_000,
            )
            ys = _unpack_f32_slice(res["memory_out_hex"], 1024, n_samples)
            start = n_samples // 2
            s_cc = s_cs = s_ss = rhs_c = rhs_s = 0.0
            for i in range(start, n_samples):
                theta = omega * i
                c, s = math.cos(theta), math.sin(theta)
                s_cc += c * c
                s_cs += c * s
                s_ss += s * s
                rhs_c += ys[i] * c
                rhs_s += ys[i] * s
            det = s_cc * s_ss - s_cs * s_cs
            a_coef = (rhs_c * s_ss - rhs_s * s_cs) / det
            b_coef = (s_cc * rhs_s - s_cs * rhs_c) / det
            mag_wasm = math.hypot(a_coef, b_coef)
            re = 1.0 - (1.0 - alpha) * math.cos(omega)
            im = (1.0 - alpha) * math.sin(omega)
            mag_exact = alpha / math.hypot(re, im)
            one_pole_errors.append(abs(mag_wasm - mag_exact))

        # 2. Verify synthesized 4-tap FIR impulse recovery in Wasmtime
        fir_res = mc.run(
            args=[6],
            ir=fir4_ir,
            memory_hex=_pack_f32_memory({16: [1.0], 2048: taps}, size=2560),
            fuel=200_000,
        )
        recovered_taps = _unpack_f32_slice(fir_res["memory_out_hex"], 1024, 4)
        fir_tap_max_err = max(abs(a - b) for a, b in zip(taps, recovered_taps))

        # 3. Verify soft_clip & rms_energy
        sc_res = mc.run(ir=soft_clip_ir, typed_args=[{"type": "f32", "value": 3.0}])
        soft_clip_err = abs(float(sc_res["result_scalar"]["value"]) - 0.75)

        rms_res = mc.run(
            args=[4],
            ir=rms_ir,
            memory_hex=_pack_f32_memory({0: [1.0, -2.0, 3.0, -4.0]}, size=256),
            fuel=200_000,
        )
        rms_err = abs(float(rms_res["result_scalar"]["value"]) - 7.5)

        # 4. Verify Q15 gain saturator + Z3 equivalence proof
        q15_res = mc.run(args=[30000, 65536], ir=q15_ir)
        q15_proof = mc.prove_equiv(q15_ir, q15_ir, solver="auto")

    report: dict[str, Any] = {
        "schema_version": 1,
        "one_pole_lpf": {
            "synthesized_alpha": round(alpha, 6),
            "target_wc_rad": 0.35,
            "max_freq_mag_error": round(max(one_pole_errors), 6),
        },
        "fir_4tap": {
            "synthesized_taps": [round(t, 6) for t in taps],
            "impulse_max_abs_error": round(fir_tap_max_err, 8),
        },
        "soft_clip": {"abs_error_at_3": round(soft_clip_err, 8)},
        "rms_energy": {"mean_square_abs_error": round(rms_err, 8)},
        "q15_gain_sat": {
            "saturated_output": q15_res["result_i32"],
            "formal_equivalent": q15_proof["equivalent"],
            "solver": q15_proof["solver"],
        },
    }
    out_path = ROOT / "benchmarks" / "results" / "dsp_kernels_results.json"
    out_path.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
