"""Opt-in cascade that selects Program IR using caller-supplied public cases."""

from __future__ import annotations

import json
import math
import struct
import time
from collections.abc import Callable, Mapping, Sequence
from copy import deepcopy
from dataclasses import dataclass
from types import SimpleNamespace
from typing import Any, Literal, cast

from .client import ManifoldClient

_IR_FIELDS = ("program_ir_version", "export_name", "imports", "memory_pages", "helpers", "func")


@dataclass(frozen=True, slots=True)
class VerifiedCascadeArtifact:
    """Program IR checked on public examples using the recorded verifier."""

    _ir_json: str
    verifier: Literal["manifold_run", "custom"]
    public_cases_total: int
    link_builtin: bool | None

    @property
    def ir(self) -> dict[str, Any]:
        """Return a copy of the exact Program IR supplied for verification."""
        return cast(dict[str, Any], json.loads(self._ir_json))


@dataclass(frozen=True, slots=True)
class CascadeResult:
    """Outcome and routing provenance for a single public-verified cascade call."""

    selected_tier: Literal["fast", "fallback"] | None
    verified_artifact: VerifiedCascadeArtifact | None
    fallback_triggered: bool
    fast_public_passed: bool
    fallback_public_passed: bool | None
    public_cases_total: int
    fast_error: str | None
    fallback_error: str | None
    fast_latency_ms: float
    fallback_latency_ms: float
    total_latency_ms: float
    fast_output: Any
    fallback_output: Any

    @property
    def selected_output(self) -> dict[str, Any] | None:
        """Return the verified Program IR, if either attempt passed."""
        return self.verified_artifact.ir if self.verified_artifact is not None else None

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


def _extract_ir(output: Any) -> Mapping[str, Any] | None:
    if isinstance(output, Mapping):
        ir = output.get("ir")
        if isinstance(ir, Mapping):
            return ir
        if "func" in output and "program_ir_version" in output:
            return output
        return None
    ir = getattr(output, "ir", None)
    return ir if isinstance(ir, Mapping) else None


def _scalar_matches(expect: Any, result: Mapping[str, Any]) -> bool:
    got = result.get("result_scalar")
    if isinstance(got, Mapping):
        got_type, got_value = got.get("type"), got.get("value")
    else:
        got_type, got_value = "i32", result.get("result_i32")
    if isinstance(expect, Mapping):
        if expect.get("type", got_type) != got_type:
            return False
        expect = expect.get("value")
    if got_type in ("i32", "i64"):
        return type(expect) is int and type(got_value) is int and expect == got_value
    if got_type not in ("f32", "f64") or type(expect) not in (int, float):
        return False
    if got_value is None or type(got_value) not in (int, float):
        return False
    fmt = ">f" if got_type == "f32" else ">d"
    try:
        return (
            math.isfinite(expect)
            and math.isfinite(got_value)
            and struct.pack(fmt, expect) == struct.pack(fmt, got_value)
        )
    except (OverflowError, struct.error):
        return False


def _default_verify_public_cases(
    ir_mod: dict[str, Any],
    public_cases: Sequence[Mapping[str, Any]],
    *,
    client: ManifoldClient | None = None,
    fuel: int = 300_000,
    link_builtin: bool = False,
) -> bool:
    """Check each public case in an isolated Wasmtime execution."""
    if not public_cases:
        return False

    def _run_with(mc: ManifoldClient) -> bool:
        result_types = ir_mod.get("func", {}).get("sig", {}).get("results", ["i32"])
        common: dict[str, Any] = {
            "export": str(ir_mod.get("export_name") or "run"),
            "ir": ir_mod,
            "fuel": fuel,
            "link_builtin": link_builtin,
        }
        # One compiled module per bounded batch. The runtime still isolates each row.
        if (
            len(public_cases) > 1
            and result_types == ["i32"]
            and not ir_mod.get("memory_pages")
            and not ir_mod.get("imports")
            and all(
                case.keys() == {"args", "expect"}
                and type(case["expect"]) is int
                and isinstance(case["args"], (list, tuple))
                and all(type(arg) is int for arg in case["args"])
                for case in public_cases
            )
        ):
            for start in range(0, len(public_cases), 64):
                chunk = public_cases[start : start + 64]
                batch = [{"args": c["args"], "expect_i32": c["expect"]} for c in chunk]
                response = mc.run(cases=batch, **common)
                rows = response.get("batch_results")
                if (
                    response.get("ok") is not True
                    or not isinstance(rows, list)
                    or len(rows) != len(chunk)
                    or any(
                        row.get("index") != i
                        or row.get("ok") is not True
                        or row.get("matched_expect") is not True
                        or not _scalar_matches(chunk[i]["expect"], row)
                        for i, row in enumerate(rows)
                    )
                ):
                    return False
            return True

        for case in public_cases:
            args = case.get("args")
            if not isinstance(args, Sequence) or isinstance(args, (str, bytes, bytearray)):
                return False
            kwargs = common.copy()
            if args and isinstance(args[0], Mapping):
                if not all(isinstance(arg, Mapping) for arg in args):
                    return False
                kwargs["typed_args"] = [dict(arg) for arg in args]
            elif result_types == ["i32"]:
                kwargs["args"] = list(args)
            else:
                kwargs["typed_args"] = [{"type": "i32", "value": arg} for arg in args]

            has_scalar = "expect" in case
            has_memory = "expect_memory_hex" in case
            if not (has_scalar or has_memory):
                return False
            for key in ("memory_hex", "read_memory_offset", "read_memory_len"):
                if key in case:
                    kwargs[key] = case[key]
            memory = kwargs.get("memory_hex")
            length = kwargs.get("read_memory_len")
            if memory is not None and not isinstance(memory, str):
                return False
            if length is not None and (type(length) is not int or length < 0):
                return False
            if has_memory:
                exp_mem = case["expect_memory_hex"]
                if not isinstance(exp_mem, str):
                    return False
                prefix = bytes.fromhex(exp_mem.strip().removeprefix("0x"))
                if not prefix:
                    return False
                kwargs["expect_memory_hex"] = exp_mem
                if length is None:
                    kwargs["read_memory_len"] = len(prefix)

            res = mc.run(**kwargs)
            if res.get("ok") is not True or res.get("trapped"):
                return False
            if has_scalar and not _scalar_matches(case["expect"], res):
                return False
            if has_memory:
                # An older runtime may combine a scalar check and memory check.
                # Preserve independent readback evidence as well as the runtime verdict.
                readback = res.get("memory_out_hex")
                if (
                    res.get("matched_expect") is not True
                    or not isinstance(readback, str)
                    or not bytes.fromhex(readback).startswith(prefix)
                ):
                    return False
        return True

    if client is not None:
        return _run_with(client)
    with ManifoldClient() as mc:
        return _run_with(mc)


def _snapshot(value: Any) -> str:
    return json.dumps(value, sort_keys=True, separators=(",", ":"))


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
    """Select the first IR candidate that passes the supplied public cases.

    Runners may return Program IR directly or expose it through an `ir` key or
    attribute. Custom verifiers receive the IR in the same shape and their own
    copy of the public cases. Raw runner outputs are available for diagnostics.

    The default verifier uses the runtime's memory prefix assertion and compares
    finite floats at their Wasm width, distinguishing signed zeros. The runtime
    JSON response lacks nonfinite float values, so they cannot pass a case.
    Builtin imports require opt-in when using the default verifier.
    """
    t_all0 = time.perf_counter()
    cases_snapshot = deepcopy([dict(case) for case in public_cases])

    def _verify(out: Any) -> VerifiedCascadeArtifact | None:
        if not cases_snapshot:
            raise ValueError("no public cases to verify")
        ir = _extract_ir(out)
        if ir is None or "program_ir_version" not in ir or "func" not in ir:
            raise ValueError("candidate does not contain Program IR")
        ir_json = _snapshot({key: ir[key] for key in _IR_FIELDS if key in ir})
        cases = deepcopy(cases_snapshot) if verify_cases_fn is not None else cases_snapshot
        artifact = VerifiedCascadeArtifact(
            _ir_json=ir_json,
            verifier="custom" if verify_cases_fn is not None else "manifold_run",
            public_cases_total=len(cases),
            link_builtin=link_builtin if verify_cases_fn is None else None,
        )
        verify_ir = artifact.ir
        if verify_cases_fn is None:
            passed = _default_verify_public_cases(
                verify_ir, cases, client=client, link_builtin=link_builtin
            )
        else:
            candidate: Any = verify_ir
            if not isinstance(out, Mapping):
                candidate = SimpleNamespace(ir=verify_ir)
            elif isinstance(out.get("ir"), Mapping):
                candidate = {"ir": verify_ir}
            cases_json = _snapshot(cases)
            passed = bool(verify_cases_fn(candidate, cases))
            checked_ir = _extract_ir(candidate)
            if passed and (_snapshot(checked_ir) != ir_json or _snapshot(cases) != cases_json):
                raise ValueError("custom verifier changed the artifact or public cases")
        return artifact if passed else None

    def _attempt(
        runner: Callable[[Any], Any],
    ) -> tuple[Any, VerifiedCascadeArtifact | None, str | None, float]:
        started = time.perf_counter()
        output = None
        artifact = None
        error = None
        phase = "runner"
        try:
            output = runner(request)
            phase = "verifier"
            artifact = _verify(output)
        except Exception as exc:
            error = f"{phase}: {type(exc).__name__}: {exc}"
        return output, artifact, error, (time.perf_counter() - started) * 1000.0

    fast_out, fast_artifact, fast_err, fast_ms = _attempt(fast_runner)
    fb_out, fb_artifact, fb_err, fb_ms = None, None, None, 0.0
    if fast_artifact is None:
        fb_out, fb_artifact, fb_err, fb_ms = _attempt(fallback_runner)

    selected_tier: Literal["fast", "fallback"] | None = None
    if fast_artifact is not None:
        selected_tier = "fast"
    elif fb_artifact is not None:
        selected_tier = "fallback"
    return CascadeResult(
        selected_tier=selected_tier,
        verified_artifact=fast_artifact or fb_artifact,
        fallback_triggered=fast_artifact is None,
        fast_public_passed=fast_artifact is not None,
        fallback_public_passed=(fb_artifact is not None) if fast_artifact is None else None,
        public_cases_total=len(cases_snapshot),
        fast_error=fast_err,
        fallback_error=fb_err,
        fast_latency_ms=fast_ms,
        fallback_latency_ms=fb_ms,
        total_latency_ms=(time.perf_counter() - t_all0) * 1000.0,
        fast_output=fast_out,
        fallback_output=fb_out,
    )
