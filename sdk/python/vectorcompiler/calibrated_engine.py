"""Closed-loop calibrated execution engine with honest abstention (Move 3).

Pure-stdlib orchestration layer combining Wave 5 runtime pillars into a 4-tier
production routing policy:

- **Tier 0 (`ratchet_cache`):** Content-addressed SHA-256-verified parameterized lookup;
  skips neural decoding while **always** executing the cached Wasm artifact in Wasmtime
  on the incoming request's fresh arguments.
- **Tier 1 (`conformal_fast_path`):** Single-pass neural compile checked by
  `SplitConformalGuard`; executes in Wasmtime and admits verified modules into
  `WasmRatchetCache`.
- **Tier 2 (`zobs_repair_path`):** Triggered when the candidate falls in the conformal
  borderline (`escalate_flex`) band or fails public checks / traps in Wasmtime; invokes
  an optional `z_obs` repair hook within `repair_budget_ms` and re-verifies in Wasmtime.
- **Tier 3 (`abstain`):** Triggered when conformal guard returns `abstain_fallback` or
  repair exhausts its budget; cleanly abstains (`abstained=True`) so the host LLM can
  answer in text/code with `0.0` interference.
"""

from __future__ import annotations

import time
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, field
from typing import Any, Literal

from .conformal_guard import ConformalDecision, ConformalFeatures, SplitConformalGuard
from .ratchet_cache import WasmRatchetCache, compute_ir_sha256

TierName = Literal["ratchet_cache", "conformal_fast_path", "zobs_repair_path", "abstain"]


@dataclass(frozen=True, slots=True)
class CalibratedPolicyConfig:
    """Configuration controlling tier thresholds and repair budgets."""

    enable_ratchet_cache: bool = True
    admit_only_verified: bool = True
    enable_zobs_repair: bool = True
    repair_budget_ms: float = 250.0
    max_repair_attempts: int = 2
    default_fuel: int = 200_000


@dataclass(frozen=True, slots=True)
class CandidateArtifact:
    """Output emitted by a Tier-1 decode callback or Tier-2 repair callback."""

    ir_module: dict[str, Any] | None
    features: ConformalFeatures | None = None
    wasm_bytes: bytes | None = None
    wasm_sha256: str | None = None
    decode_ms: float = 0.0
    public_tests_passed: bool | None = None
    trap_kind: str = "none"
    tokens: tuple[str, ...] = ()
    metadata: dict[str, Any] = field(default_factory=dict)


@dataclass(frozen=True, slots=True)
class ExecOutcome:
    """Outcome emitted by the mandatory Wasmtime execution callback."""

    ok: bool
    value: Any = None
    trapped: bool = False
    trap_kind: str = "none"
    exec_ms: float = 0.0
    fuel_used: int = 0
    error: str = ""


@dataclass(frozen=True, slots=True)
class CalibratedRunResult:
    """Structured result returned by `CalibratedExecutionEngine.run(...)`."""

    tier: TierName
    ok: bool
    abstained: bool
    abstain_reason: str
    value: Any
    ir_module: dict[str, Any] | None
    cache_hit: bool
    skipped_neural_decode: bool
    repair_attempts: int
    total_ms: float
    decode_ms: float
    exec_ms: float
    conformal_decision: ConformalDecision | None = None
    trap_kind: str = "none"
    code_tokens_emitted: int = 0


class CalibratedExecutionEngine:
    """Four-tier closed-loop runtime: Ratchet Cache -> Conformal Fast Path -> z_obs Repair -> Abstain."""

    def __init__(
        self,
        *,
        policy: CalibratedPolicyConfig | None = None,
        ratchet_cache: WasmRatchetCache | None = None,
        conformal_guard: SplitConformalGuard | None = None,
    ) -> None:
        self.policy = policy if policy is not None else CalibratedPolicyConfig()
        self.ratchet_cache = ratchet_cache
        self.conformal_guard = conformal_guard
        self._tier_counts: dict[str, int] = {
            "ratchet_cache": 0,
            "conformal_fast_path": 0,
            "zobs_repair_path": 0,
            "abstain": 0,
        }

    def tier_counts(self) -> dict[str, int]:
        return dict(self._tier_counts)

    def _record(self, tier: TierName) -> None:
        self._tier_counts[tier] = self._tier_counts.get(tier, 0) + 1

    def run(
        self,
        prompt: str,
        *,
        param_types: Sequence[str],
        result_type: str = "i32",
        args: Sequence[Any] = (),
        has_memory: bool = False,
        locals: Sequence[str] = (),
        decode_fn: Callable[[], CandidateArtifact],
        exec_fn: Callable[[Mapping[str, Any], Sequence[Any]], ExecOutcome],
        repair_fn: Callable[[CandidateArtifact, ExecOutcome | None], CandidateArtifact | None]
        | None = None,
    ) -> CalibratedRunResult:
        """Execute one request through Tiers 0..3 with mandatory sandboxed Wasmtime execution."""
        t0 = time.perf_counter()

        # Tier 0: SHA-256-verified parameterized Wasm ratchet cache (always re-executes!)
        if self.policy.enable_ratchet_cache and self.ratchet_cache is not None:
            lkp = self.ratchet_cache.lookup(
                prompt,
                param_types=param_types,
                result_type=result_type,
                has_memory=has_memory,
                locals=locals,
            )
            if lkp.hit and lkp.entry is not None and lkp.entry.ir_module is not None:
                run_args = lkp.call_args if lkp.call_args else args
                ex = exec_fn(lkp.entry.ir_module, run_args)
                if ex.ok and not ex.trapped:
                    self._record("ratchet_cache")
                    return CalibratedRunResult(
                        tier="ratchet_cache",
                        ok=True,
                        abstained=False,
                        abstain_reason="",
                        value=ex.value,
                        ir_module=lkp.entry.ir_module,
                        cache_hit=True,
                        skipped_neural_decode=True,
                        repair_attempts=0,
                        total_ms=round((time.perf_counter() - t0) * 1000.0, 3),
                        decode_ms=0.0,
                        exec_ms=round(ex.exec_ms, 3),
                    )
                # Cached entry trapped on fresh args -> invalidate and fall through to decode
                self.ratchet_cache.invalidate(lkp.cache_key)

        # Tier 1: Single-pass neural decode + SplitConformalGuard check
        cand = decode_fn()
        decode_ms = float(cand.decode_ms)
        conf_dec: ConformalDecision | None = None
        if self.conformal_guard is not None and self.conformal_guard.is_calibrated:
            if cand.features is not None:
                conf_dec = self.conformal_guard.predict(cand.features)
            else:
                conf_dec = ConformalDecision(
                    action="escalate_flex",
                    nonconformity_score=1.0,
                    threshold_execute=self.conformal_guard.threshold_execute,
                    threshold_escalate=self.conformal_guard.threshold_escalate,
                    alpha=self.conformal_guard.alpha,
                    reason="missing_conformal_features",
                )

        # Hard abstain straight to upstream LLM when outside conformal safety band
        if conf_dec is not None and conf_dec.action == "abstain_fallback":
            self._record("abstain")
            return CalibratedRunResult(
                tier="abstain",
                ok=False,
                abstained=True,
                abstain_reason=conf_dec.reason,
                value=None,
                ir_module=cand.ir_module,
                cache_hit=False,
                skipped_neural_decode=False,
                repair_attempts=0,
                total_ms=round((time.perf_counter() - t0) * 1000.0, 3),
                decode_ms=round(decode_ms, 3),
                exec_ms=0.0,
                conformal_decision=conf_dec,
            )

        need_repair = False
        last_exec: ExecOutcome | None = None
        if (
            cand.ir_module is None
            or cand.public_tests_passed is False
            or (conf_dec is not None and conf_dec.action == "escalate_flex")
        ):
            need_repair = True
        else:
            last_exec = exec_fn(cand.ir_module, args)
            if last_exec.ok and not last_exec.trapped:
                self._maybe_admit_cache(
                    prompt,
                    cand=cand,
                    param_types=param_types,
                    result_type=result_type,
                    has_memory=has_memory,
                    locals=locals,
                )
                self._record("conformal_fast_path")
                return CalibratedRunResult(
                    tier="conformal_fast_path",
                    ok=True,
                    abstained=False,
                    abstain_reason="",
                    value=last_exec.value,
                    ir_module=cand.ir_module,
                    cache_hit=False,
                    skipped_neural_decode=False,
                    repair_attempts=0,
                    total_ms=round((time.perf_counter() - t0) * 1000.0, 3),
                    decode_ms=round(decode_ms, 3),
                    exec_ms=round(last_exec.exec_ms, 3),
                    conformal_decision=conf_dec,
                )
            need_repair = True

        # Tier 2: Closed-loop z_obs repair within bounded repair budget
        attempts = 0
        if need_repair and self.policy.enable_zobs_repair and repair_fn is not None:
            t_rep0 = time.perf_counter()
            cur_cand = cand
            while attempts < max(1, int(self.policy.max_repair_attempts)):
                elapsed_rep_ms = (time.perf_counter() - t_rep0) * 1000.0
                if elapsed_rep_ms >= self.policy.repair_budget_ms:
                    break
                attempts += 1
                repaired = repair_fn(cur_cand, last_exec)
                if repaired is None:
                    break
                decode_ms += float(repaired.decode_ms)
                cur_cand = repaired
                if repaired.ir_module is None or repaired.public_tests_passed is False:
                    last_exec = ExecOutcome(
                        ok=False,
                        trapped=False,
                        trap_kind=repaired.trap_kind or "wrong_output",
                        error="repair_candidate_failed_public_tests",
                    )
                    continue
                rep_exec = exec_fn(repaired.ir_module, args)
                last_exec = rep_exec
                if rep_exec.ok and not rep_exec.trapped:
                    self._maybe_admit_cache(
                        prompt,
                        cand=repaired,
                        param_types=param_types,
                        result_type=result_type,
                        has_memory=has_memory,
                        locals=locals,
                    )
                    self._record("zobs_repair_path")
                    return CalibratedRunResult(
                        tier="zobs_repair_path",
                        ok=True,
                        abstained=False,
                        abstain_reason="",
                        value=rep_exec.value,
                        ir_module=repaired.ir_module,
                        cache_hit=False,
                        skipped_neural_decode=False,
                        repair_attempts=attempts,
                        total_ms=round((time.perf_counter() - t0) * 1000.0, 3),
                        decode_ms=round(decode_ms, 3),
                        exec_ms=round(rep_exec.exec_ms, 3),
                        conformal_decision=conf_dec,
                    )

        # Tier 3: Honest abstention (never emit unverified/trapped Wasm)
        self._record("abstain")
        if last_exec is not None and last_exec.trapped:
            reason = f"wasm_trap:{last_exec.trap_kind or 'other'}"
            trap_k = last_exec.trap_kind or "other_trap"
        elif cand.ir_module is None:
            reason = "invalid_ir_after_repair"
            trap_k = "invalid_ir"
        elif conf_dec is not None and conf_dec.action == "escalate_flex":
            reason = "escalate_repair_exhausted"
            trap_k = cand.trap_kind
        else:
            reason = "repair_budget_exhausted"
            trap_k = last_exec.trap_kind if last_exec is not None else cand.trap_kind
        return CalibratedRunResult(
            tier="abstain",
            ok=False,
            abstained=True,
            abstain_reason=reason,
            value=None,
            ir_module=None,
            cache_hit=False,
            skipped_neural_decode=False,
            repair_attempts=attempts,
            total_ms=round((time.perf_counter() - t0) * 1000.0, 3),
            decode_ms=round(decode_ms, 3),
            exec_ms=round(last_exec.exec_ms, 3) if last_exec is not None else 0.0,
            conformal_decision=conf_dec,
            trap_kind=trap_k,
        )

    def _maybe_admit_cache(
        self,
        prompt: str,
        *,
        cand: CandidateArtifact,
        param_types: Sequence[str],
        result_type: str,
        has_memory: bool,
        locals: Sequence[str],
    ) -> None:
        if not self.policy.enable_ratchet_cache or self.ratchet_cache is None:
            return
        if cand.ir_module is None:
            return
        is_verified = bool(cand.public_tests_passed is not False)
        if self.policy.admit_only_verified and not is_verified:
            return
        if self.ratchet_cache.require_verified and not is_verified:
            return
        try:
            self.ratchet_cache.put(
                prompt,
                ir_module=cand.ir_module,
                wasm_bytes=cand.wasm_bytes,
                wasm_sha256=cand.wasm_sha256
                or (compute_ir_sha256(cand.ir_module) if cand.wasm_bytes is None else None),
                param_types=param_types,
                result_type=result_type,
                has_memory=has_memory,
                locals=locals,
                verified=is_verified,
                decode_ms=cand.decode_ms,
            )
        except ValueError:
            pass
