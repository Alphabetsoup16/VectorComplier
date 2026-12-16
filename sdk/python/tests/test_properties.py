"""Hypothesis property-based differential tests for the `vectorcompiler` Python SDK."""

from __future__ import annotations

import math

import pytest
from hypothesis import given, settings
from hypothesis import strategies as st
from vectorcompiler import ManifoldClient, ManifoldError, MaskOracle, apply_mask_to_logits


def _wrapping_i32(x: int) -> int:
    x &= 0xFFFF_FFFF
    return x - 0x1_0000_0000 if x & 0x8000_0000 else x


@pytest.fixture(scope="module")
def manifold_client() -> ManifoldClient:
    with ManifoldClient() as client:
        yield client


@pytest.fixture(scope="module")
def i32_mask_oracle() -> MaskOracle:
    with MaskOracle(mode="i32_core", num_params=2, max_body_tokens=16) as oracle:
        yield oracle


@settings(max_examples=25, deadline=None)
@given(choices=st.lists(st.integers(min_value=0, max_value=10_000), min_size=1, max_size=14))
def test_random_masked_rollouts_always_decode_and_compile(
    i32_mask_oracle: MaskOracle,
    manifold_client: ManifoldClient,
    choices: list[int],
) -> None:
    prefix: list[int] = []
    for pick in choices:
        q = i32_mask_oracle.query(prefix)
        if q["finished"]:
            break
        valid = q["valid_token_ids"]
        assert len(valid) > 0
        prefix.append(int(valid[pick % len(valid)]))

    q_end = i32_mask_oracle.query(prefix)
    while not q_end["finished"]:
        valid = q_end["valid_token_ids"]
        # Token 2 is `return` when reachable; otherwise pick smallest valid token to converge cleanly.
        prefix.append(2 if 2 in valid else int(valid[0]))
        q_end = i32_mask_oracle.query(prefix)

    module = q_end["module"]
    assert isinstance(module, dict)
    run_out = manifold_client.run([3, -5], ir=module)
    assert run_out["ok"] is True
    assert isinstance(run_out["result_i32"], int)


@settings(max_examples=25, deadline=None)
@given(
    a=st.integers(min_value=-10_000, max_value=10_000),
    b=st.integers(min_value=-10_000, max_value=10_000),
)
def test_i32_wasm_differential_parity(manifold_client: ManifoldClient, a: int, b: int) -> None:
    ir = {
        "program_ir_version": 2,
        "export_name": "run",
        "func": {
            "sig": {"params": ["i32", "i32"], "results": ["i32"]},
            "locals": [],
            "body": [
                {"op": "local_get", "index": 0},
                {"op": "local_get", "index": 1},
                {"op": "i32_mul"},
                {"op": "i32_const", "value": 7},
                {"op": "i32_xor"},
                {"op": "return"},
            ],
        },
    }
    res = manifold_client.run([a, b], ir=ir)
    expected = _wrapping_i32(_wrapping_i32(a * b) ^ 7)
    assert res["result_i32"] == expected


@settings(max_examples=20, deadline=None)
@given(
    a=st.integers(min_value=-(1 << 50), max_value=(1 << 50)),
    b=st.integers(min_value=-(1 << 50), max_value=(1 << 50)),
)
def test_i64_typed_args_parity(manifold_client: ManifoldClient, a: int, b: int) -> None:
    ir = {
        "program_ir_version": 2,
        "export_name": "run",
        "func": {
            "sig": {"params": ["i64", "i64"], "results": ["i64"]},
            "locals": [],
            "body": [
                {"op": "local_get", "index": 0},
                {"op": "local_get", "index": 1},
                {"op": "i64_add"},
                {"op": "return"},
            ],
        },
    }
    res = manifold_client.run(
        ir=ir,
        typed_args=[{"type": "i64", "value": a}, {"type": "i64", "value": b}],
    )
    assert res["result_scalar"]["type"] == "i64"
    assert res["result_scalar"]["value"] == a + b


@settings(max_examples=20, deadline=None)
@given(
    x=st.floats(min_value=-1e4, max_value=1e4, allow_nan=False, allow_infinity=False, width=32),
    y=st.floats(min_value=-1e4, max_value=1e4, allow_nan=False, allow_infinity=False, width=32),
)
def test_f32_typed_args_parity(manifold_client: ManifoldClient, x: float, y: float) -> None:
    ir = {
        "program_ir_version": 2,
        "export_name": "run",
        "func": {
            "sig": {"params": ["f32", "f32"], "results": ["f32"]},
            "locals": [],
            "body": [
                {"op": "local_get", "index": 0},
                {"op": "local_get", "index": 1},
                {"op": "f32_mul"},
                {"op": "f32_const", "value": 0.5},
                {"op": "f32_add"},
                {"op": "return"},
            ],
        },
    }
    res = manifold_client.run(
        ir=ir,
        typed_args=[{"type": "f32", "value": x}, {"type": "f32", "value": y}],
    )
    assert res["result_scalar"]["type"] == "f32"
    got = float(res["result_scalar"]["value"])
    assert math.isfinite(got)
    assert math.isclose(got, (x * y) + 0.5, rel_tol=1e-5, abs_tol=1e-5)


@settings(max_examples=20, deadline=None)
@given(
    bad_op=st.text(min_size=1, max_size=24).filter(
        lambda s: s not in {"return", "i32_const", "i32_add"}
    )
)
def test_malformed_ir_fails_gracefully_without_crashing_server(
    manifold_client: ManifoldClient, bad_op: str
) -> None:
    bad_ir = {
        "program_ir_version": 2,
        "export_name": "run",
        "func": {"sig": {"params": ["i32"], "results": ["i32"]}, "body": [{"op": bad_op}]},
    }
    with pytest.raises(ManifoldError):
        manifold_client.run([1], ir=bad_ir)


def test_apply_mask_to_logits_preserves_valid_slots() -> None:
    masked = apply_mask_to_logits([1.5, 2.5, -0.5], [False, True, False], fill_value=-1e9)
    assert masked[0] <= -1e8
    assert masked[1] == 2.5
    assert masked[2] <= -1e8
