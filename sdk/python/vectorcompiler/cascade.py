"""Opt-in public-verified cascade execution (fast model -> fallback model).

Enforces the strict public-only routing invariant:
  1. Run `fast_runner` first.
  2. Verify the returned WebAssembly/Program IR ONLY against caller-supplied `public_cases`.
  3. Accept immediately when every public case passes.
  4. Invoke `fallback_runner` ONLY when the fast candidate errors or fails a public case.

Never inspects hidden cases, never mutates caller inputs, and has zero mandatory
third-party dependencies.
"""

from __future__ import annotations

import time
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from typing import Any

from .client import ManifoldClient


@dataclass(frozen=True, slots=True)
class CascadeResult:
    """Outcome and routing provenance for a single public-verified cascade call."""

    selected_tier: str  # "fast" | "fallback"
    selected_output: Any
    fallback_triggered: bool
    fast_public_passed: bool
    fallback_public_passed: bool | None
    public_cases_total: int
    fast_error: str | None
    fallback_error: str | None
    fast_latency_ms: float
    fallback_latency_ms: float
    total_latency_ms: float

    def to_dict(self) -> dict[str, Any]:
        return {
            "selected_tier": self.selected_tier,
            "fallback_triggered": self.fallback_triggered,
            "fast_public_passed": self.fast_public_passed,
            "fallback_public_passed": self.fallback_public_passed,
            "public_cases_total": self.public_cases_total,
            "fast_error": self.fast_error,
            "fallback_error": self.fallback_error,
            "fast_latency_ms": round(self.fast_latency_ms, 3),
            "fallback_latency_ms": round(self.fallback_latency_ms, 3),
            "total_latency_ms": round(self.total_latency_ms, 3),
        }


def _extract_ir(output: Any) -> dict[str, Any] | None:
    if isinstance(output, Mapping):
        ir = output.get("ir")
        if isinstance(ir, Mapping):
            return dict(ir)
        if "func" in output and "program_ir_version" in output:
            return dict(output)
        return None
    ir_attr = getattr(output, "ir", None)
    if isinstance(ir_attr, Mapping):
        return dict(ir_attr)
    return None


def _default_verify_public_cases(
    ir_mod: dict[str, Any],
    public_cases: Sequence[Mapping[str, Any]],
    *,
    client: ManifoldClient | None = None,
    fuel: int = 300_000,
    link_builtin: bool = False,
) -> bool:
    """Verify `ir_mod` on ALL `public_cases` using live Wasmtime (isolated calls)."""
    if not public_cases:
        return False

    def _run_with(mc: ManifoldClient) -> bool:
        for case in public_cases:
            typed_args = case.get("args")
            expect = case.get("expect")
            if not isinstance(typed_args, Sequence) or isinstance(typed_args, (str, bytes)):
                return False
            kwargs: dict[str, Any] = {
                "export": str(ir_mod.get("export_name") or "run"),
                "ir": ir_mod,
                "fuel": int(fuel),
                "link_builtin": link_builtin,
            }
            if typed_args and isinstance(typed_args[0], Mapping):
                kwargs["typed_args"] = [dict(a) for a in typed_args]
            else:
                kwargs["args"] = list(typed_args)
            if case.get("memory_hex") is not None:
                kwargs["memory_hex"] = case["memory_hex"]
            if case.get("read_memory_offset") is not None:
                kwargs["read_memory_offset"] = case["read_memory_offset"]
            exp_mem = case.get("expect_memory_hex")
            length = case.get("read_memory_len")
            if exp_mem is not None:
                if not isinstance(exp_mem, str) or not exp_mem or len(exp_mem) % 2:
                    return False
                if length is None:
                    length = len(exp_mem) // 2
                if length != len(exp_mem) // 2:
                    return False
            if length is not None:
                kwargs["read_memory_len"] = int(length)
            res = mc.run(**kwargs)
            if not res.get("ok") or res.get("trapped"):
                return False
            exp_val = expect.get("value") if isinstance(expect, Mapping) else expect
            got_scalar = res.get("result_scalar")
            if (
                isinstance(expect, Mapping)
                and "type" in expect
                and (
                    not isinstance(got_scalar, Mapping) or got_scalar.get("type") != expect["type"]
                )
            ):
                return False
            got_val = got_scalar.get("value") if isinstance(got_scalar, Mapping) else None
            if got_val is None:
                got_val = res.get("result_i32")
            if exp_val is None or got_val != exp_val:
                return False
            if exp_mem is not None:
                got_mem = res.get("memory_out_hex")
                if not got_mem or str(got_mem).lower() != str(exp_mem).lower():
                    return False
        return True

    if client is not None:
        return _run_with(client)
    with ManifoldClient() as mc:
        return _run_with(mc)


def run_public_verified_cascade(
    request: Any,
    *,
    fast_runner: Callable[[Any], Any],
    fallback_runner: Callable[[Any], Any],
    public_cases: Sequence[Mapping[str, Any]],
    verify_cases_fn: Callable[[Any, Sequence[Mapping[str, Any]]], bool] | None = None,
    client: ManifoldClient | None = None,
    link_builtin: bool = False,
) -> CascadeResult:
    """Try the fallback only after public verification fails.

    Builtin imports require caller opt-in for the default verifier. Custom
    verifiers own their linking policy. Check the selected tier's pass flag
    before using its output, since both attempts can fail.
    """
    t_all0 = time.perf_counter()
    cases_snapshot = [dict(c) for c in public_cases]
    n_cases = len(cases_snapshot)

    def _verify(out: Any) -> bool:
        if not cases_snapshot:
            return False
        if verify_cases_fn is not None:
            return bool(verify_cases_fn(out, cases_snapshot))
        ir_mod = _extract_ir(out)
        if ir_mod is None:
            return False
        return _default_verify_public_cases(
            ir_mod, cases_snapshot, client=client, link_builtin=link_builtin
        )

    fast_out: Any = None
    fast_err: str | None = None
    fast_ok = False
    t_f0 = time.perf_counter()
    try:
        fast_out = fast_runner(request)
        fast_ok = _verify(fast_out)
    except Exception as exc:
        fast_err = f"{type(exc).__name__}: {exc}"
        fast_ok = False
    fast_ms = (time.perf_counter() - t_f0) * 1000.0

    if fast_ok:
        total_ms = (time.perf_counter() - t_all0) * 1000.0
        return CascadeResult(
            selected_tier="fast",
            selected_output=fast_out,
            fallback_triggered=False,
            fast_public_passed=True,
            fallback_public_passed=None,
            public_cases_total=n_cases,
            fast_error=None,
            fallback_error=None,
            fast_latency_ms=fast_ms,
            fallback_latency_ms=0.0,
            total_latency_ms=total_ms,
        )

    fb_out: Any = None
    fb_err: str | None = None
    fb_ok = False
    t_b0 = time.perf_counter()
    try:
        fb_out = fallback_runner(request)
        fb_ok = _verify(fb_out)
    except Exception as exc:
        fb_err = f"{type(exc).__name__}: {exc}"
        fb_ok = False
    fb_ms = (time.perf_counter() - t_b0) * 1000.0
    total_ms = (time.perf_counter() - t_all0) * 1000.0

    return CascadeResult(
        selected_tier="fallback",
        selected_output=fb_out if fb_out is not None else fast_out,
        fallback_triggered=True,
        fast_public_passed=False,
        fallback_public_passed=fb_ok,
        public_cases_total=n_cases,
        fast_error=fast_err,
        fallback_error=fb_err,
        fast_latency_ms=fast_ms,
        fallback_latency_ms=fb_ms,
        total_latency_ms=total_ms,
    )
