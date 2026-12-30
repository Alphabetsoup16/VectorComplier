"""Witnesses must replay within the requested bound. Probe misses prove nothing."""

import sys
from dataclasses import replace

import pytest
from vectorcompiler.arena_micro_ir import find_arena_smt_witness, parse_python_arena_ir


def _count():
    spec, error = parse_python_arena_ir(
        "def kernel(a, n):\n    total = 0\n    for i in range(n):\n        total += 1\n    return total",
        "i32",
        "scalar",
    )
    assert spec is not None, error
    return spec


def test_probe_bounds_and_inconclusive_results(monkeypatch):
    monkeypatch.setitem(sys.modules, "z3", None)
    spec = _count()
    other = replace(spec, return_expr=0)
    assert find_arena_smt_witness(spec, other, max_len=0)["status"] == "fallback"
    result = find_arena_smt_witness(spec, other, max_len=1)
    assert result["status"] == "sat" and len(result["witness_arr"]) == 1
    assert find_arena_smt_witness(spec, spec)["status"] == "fallback"
    with pytest.raises(ValueError, match="max_len"):
        find_arena_smt_witness(spec, other, max_len=-1)
    with pytest.raises(ValueError, match="signatures"):
        find_arena_smt_witness(spec, replace(spec, n_scalars=1))


def test_solver_and_unknown(monkeypatch):
    z3 = pytest.importorskip("z3")
    spec = _count()
    other = replace(spec, return_expr="n")
    assert find_arena_smt_witness(spec, other)["status"] == "unsat_bounded"
    assert find_arena_smt_witness(spec, replace(spec, return_expr=0))["method"] == "z3_bv32"
    monkeypatch.setattr(z3.Solver, "check", lambda self: z3.unknown)
    assert find_arena_smt_witness(spec, other)["status"] == "fallback"


def test_float_boundary_is_inconclusive_without_distinguishing_probe():
    spec, error = parse_python_arena_ir(
        "def kernel(a, n):\n    total = 0\n    for i in range(n):\n"
        "        if a[i] < 50.0:\n            total += 1\n    return total",
        "f32",
        "scalar",
    )
    assert spec is not None, error
    assert find_arena_smt_witness(spec, spec)["status"] == "fallback"
