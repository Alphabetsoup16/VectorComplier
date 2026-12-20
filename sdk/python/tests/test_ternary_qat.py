"""Unit tests for 1.58-bit ternary packing, safetensors roundtrip, and Rust byte parity."""

from __future__ import annotations

from pathlib import Path

import numpy as np
from vectorcompiler import (
    TERNARY_GATE_ARCH,
    TernarySinglePassGate,
    pack_ternary_2bit,
    quantize_absmean_ternary,
    unpack_ternary_2bit,
)


def test_pack_unpack_exact_rust_byte_parity() -> None:
    # Plan & crates/vc-bridge/src/ternary.rs contract:
    # [0, +1, -1, +1] -> 0b01_10_01_00 = 0x64
    trit = np.array([[0, 1, -1, 1]], dtype=np.int8)
    packed = pack_ternary_2bit(trit)
    assert packed.dtype == np.uint8
    assert packed.shape == (1, 1)
    assert int(packed[0, 0]) == 0x64
    assert np.array_equal(unpack_ternary_2bit(packed, (1, 4)), trit)

    # Non-multiple of 4 tail padding
    rng = np.random.default_rng(7)
    w = rng.normal(0.0, 0.25, size=(17, 13)).astype(np.float32)
    q, s = quantize_absmean_ternary(w)
    assert set(np.unique(q).tolist()).issubset({-1, 0, 1})
    assert s.shape == (17,)
    p = pack_ternary_2bit(q)
    assert p.shape == (17, 4)
    assert np.array_equal(unpack_ternary_2bit(p, (17, 13)), q)


def test_ternary_single_pass_gate_roundtrip_and_decision(tmp_path: Path) -> None:
    rng = np.random.default_rng(42)
    d_model = 64
    hidden = 32
    w1 = rng.normal(0.0, 0.1, size=(hidden, 2 * d_model)).astype(np.float32)
    b1 = np.zeros((hidden,), dtype=np.float32)
    w_bin = np.zeros((1, hidden), dtype=np.float32)
    w_bin[0, :8] = 1.0
    b_bin = np.array([2.0], dtype=np.float32)
    w_mode = np.zeros((3, hidden), dtype=np.float32)
    w_mode[2, :] = 0.5
    b_mode = np.array([-2.0, -2.0, 4.0], dtype=np.float32)

    gate = TernarySinglePassGate.from_dense(
        d_model=d_model,
        hidden_dim=hidden,
        pool_q=np.zeros((d_model,), dtype=np.float32),
        norm_w=np.ones((2 * d_model,), dtype=np.float32),
        w1=w1,
        b1=b1,
        w_bin=w_bin,
        b_bin=b_bin,
        w_mode=w_mode,
        b_mode=b_mode,
        layer_split=28,
        source_model="unit-test",
    )
    dest = tmp_path / "ternary_gate.safetensors"
    gate.save(dest, vec_dtype="float16")
    loaded = TernarySinglePassGate.load(dest)
    assert loaded.d_model == d_model
    assert loaded.layer_split == 28
    assert loaded.w1_packed.shape == (hidden, (2 * d_model) // 4)

    h = rng.normal(0.0, 1.0, size=(5, d_model)).astype(np.float32)
    v1 = gate.predict(h)
    v2 = loaded.decide(h)
    v3 = loaded.predict(h, threshold=0.999999)
    assert v1.should_execute == v2.should_execute
    assert v1.mode == v2.mode == "latent_compute"
    assert abs(v1.probability - v2.probability) < 1e-3
    assert v3.should_execute is False or v3.probability >= 0.999999
    assert TERNARY_GATE_ARCH == "vc_single_pass_gate_ternary_v1"
