"""Split-conformal abstention & deopt guard (Wave 5 Pillar #4).

Pure-stdlib implementation providing finite-sample split-conformal calibration
over neural-gate and Macro-IR decoding confidence signals to route each request
into one of three actions:

- ``"execute"``: nonconformity score is within the ``1 - alpha`` conforming
  region; execute the local latent Wasm artifact directly.
- ``"escalate_flex"``: borderline nonconformity score between ``threshold_execute``
  and ``threshold_escalate``; escalate to flexible / higher-effort synthesis.
- ``"abstain_fallback"``: nonconformity score exceeds ``threshold_escalate``;
  abstain from local execution and fall back to the upstream LLM.

Split hygiene
-------------
Calibration strictly rejects any ``calibration_source`` referencing sealed
evaluation cohorts (e.g., ``sealed_600``) to prevent test-set leakage.
"""

from __future__ import annotations

import json
import math
import os
import re
import tempfile
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Literal

ConformalAction = Literal["execute", "escalate_flex", "abstain_fallback"]
CalibrationMode = Literal["coverage_on_correct", "risk_controlled"]

_SEALED_SOURCE_RE = re.compile(
    r"sealed[_\-\s]?600|sealed[_\-\s]?cohort|sealed[_\-\s]?eval|sealed[_\-\s]?test",
    re.IGNORECASE,
)

_DEFAULT_WEIGHTS: dict[str, float] = {
    "gate_prob": 0.35,
    "gate_margin": 0.15,
    "first_token_margin": 0.25,
    "mean_token_margin": 0.15,
    "interface_confidence": 0.10,
}


def _sigmoid_neg(x: float) -> float:
    """Numerically stable ``1 / (1 + exp(x))`` in ``(0, 1)``, decreasing in ``x``."""
    clamped = max(-40.0, min(40.0, float(x)))
    return 1.0 / (1.0 + math.exp(clamped))


def _validate_calibration_source(source: str) -> str:
    if not isinstance(source, str) or not source.strip():
        raise ValueError("`calibration_source` must be a non-empty provenance string")
    cleaned = source.strip()
    if _SEALED_SOURCE_RE.search(cleaned):
        raise ValueError(
            f"Split-hygiene violation: calibration_source {cleaned!r} references "
            "a sealed evaluation cohort; calibrate only on a dedicated validation/calibration split"
        )
    return cleaned


@dataclass(frozen=True, slots=True)
class ConformalFeatures:
    """Confidence features emitted by the neural gate and Macro-IR decoder."""

    gate_prob: float
    gate_margin: float | None = None
    first_token_margin: float = 0.0
    mean_token_margin: float = 0.0
    interface_confidence: float | None = None

    def __post_init__(self) -> None:
        if not math.isfinite(self.gate_prob) or not (0.0 <= self.gate_prob <= 1.0):
            raise ValueError(f"gate_prob must be finite in [0, 1], got {self.gate_prob!r}")
        if self.gate_margin is not None and not math.isfinite(self.gate_margin):
            raise ValueError(f"gate_margin must be finite, got {self.gate_margin!r}")
        if not math.isfinite(self.first_token_margin):
            raise ValueError(f"first_token_margin must be finite, got {self.first_token_margin!r}")
        if not math.isfinite(self.mean_token_margin):
            raise ValueError(f"mean_token_margin must be finite, got {self.mean_token_margin!r}")
        if self.interface_confidence is not None and (
            not math.isfinite(self.interface_confidence)
            or not (0.0 <= self.interface_confidence <= 1.0)
        ):
            raise ValueError(
                f"interface_confidence must be finite in [0, 1], got {self.interface_confidence!r}"
            )

    def to_dict(self) -> dict[str, Any]:
        return {
            "gate_prob": float(self.gate_prob),
            "gate_margin": float(self.gate_margin) if self.gate_margin is not None else None,
            "first_token_margin": float(self.first_token_margin),
            "mean_token_margin": float(self.mean_token_margin),
            "interface_confidence": (
                float(self.interface_confidence) if self.interface_confidence is not None else None
            ),
        }

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> ConformalFeatures:
        return cls(
            gate_prob=float(data["gate_prob"]),
            gate_margin=(
                float(data["gate_margin"]) if data.get("gate_margin") is not None else None
            ),
            first_token_margin=float(data.get("first_token_margin", 0.0)),
            mean_token_margin=float(data.get("mean_token_margin", 0.0)),
            interface_confidence=(
                float(data["interface_confidence"])
                if data.get("interface_confidence") is not None
                else None
            ),
        )


@dataclass(frozen=True, slots=True)
class ConformalCalibrationSample:
    """Labeled calibration observation pairing features with ground-truth validity."""

    features: ConformalFeatures
    correct: bool = True


@dataclass(frozen=True, slots=True)
class ConformalDecision:
    """Three-way routing decision produced by ``SplitConformalGuard.predict``."""

    action: ConformalAction
    nonconformity_score: float
    threshold_execute: float
    threshold_escalate: float
    alpha: float
    reason: str

    def to_dict(self) -> dict[str, Any]:
        return {
            "action": self.action,
            "nonconformity_score": round(self.nonconformity_score, 6),
            "threshold_execute": round(self.threshold_execute, 6),
            "threshold_escalate": round(self.threshold_escalate, 6),
            "alpha": float(self.alpha),
            "reason": self.reason,
        }


def compute_finite_sample_quantile(sorted_scores: Sequence[float], alpha: float) -> float:
    """Compute the exact finite-sample split-conformal quantile over sorted scores.

    Uses ``q_idx = min(n, math.ceil((n + 1) * (1 - alpha))) - 1`` over ascending
    nonconformity scores ``sorted_scores`` of length ``n``.
    """
    n = len(sorted_scores)
    if n == 0:
        raise ValueError("Cannot compute conformal quantile over an empty calibration set")
    if not math.isfinite(alpha) or not (0.0 < alpha < 1.0):
        raise ValueError(f"alpha must be finite in (0, 1), got {alpha!r}")
    q_idx = min(n, math.ceil((n + 1) * (1.0 - alpha))) - 1
    q_idx = max(0, q_idx)
    return float(sorted_scores[q_idx])


def _binomial_cdf(k: int, n: int, p: float) -> float:
    """Exact ``P(Binomial(n, p) <= k)`` computed in log-space for numerical stability."""
    if k < 0:
        return 0.0
    if k >= n:
        return 1.0
    if p <= 0.0:
        return 1.0
    if p >= 1.0:
        return 0.0
    log_p = math.log(p)
    log_q = math.log1p(-p)
    log_n_fact = math.lgamma(n + 1)
    total = 0.0
    for j in range(k + 1):
        log_term = (
            log_n_fact - math.lgamma(j + 1) - math.lgamma(n - j + 1) + j * log_p + (n - j) * log_q
        )
        total += math.exp(log_term)
    return min(1.0, max(0.0, total))


def clopper_pearson_upper_bound(errors: int, total: int, delta: float = 0.05) -> float:
    """Exact one-sided ``(1 - delta)`` Clopper-Pearson upper confidence bound on error rate."""
    if total < 1:
        raise ValueError(f"total must be >= 1, got {total}")
    if errors < 0 or errors > total:
        raise ValueError(f"errors ({errors}) must be in [0, {total}]")
    if not math.isfinite(delta) or not (0.0 < delta < 1.0):
        raise ValueError(f"delta must be finite in (0, 1), got {delta!r}")
    if errors == total:
        return 1.0
    if errors == 0:
        return float(1.0 - (delta ** (1.0 / float(total))))

    lo = float(errors) / float(total)
    hi = 1.0
    for _ in range(60):
        mid = 0.5 * (lo + hi)
        if _binomial_cdf(errors, total, mid) > delta:
            lo = mid
        else:
            hi = mid
    return float(hi)


def _select_risk_controlled_threshold(
    scored_pairs: Sequence[tuple[float, bool]],
    *,
    max_risk: float,
    delta: float,
) -> float:
    """Return the largest ``tau`` whose ``(1 - delta)`` UCB on ``P(wrong | s <= tau)`` is ``<= max_risk``.

    Falls back conservatively to ``0.0`` if no non-empty prefix satisfies the bound.
    Tied nonconformity scores are evaluated together so threshold selection is
    independent of input ordering.
    """
    ordered = sorted(scored_pairs, key=lambda item: item[0])
    n = len(ordered)
    best_tau = 0.0
    idx = 0
    errors = 0
    while idx < n:
        tau = ordered[idx][0]
        while idx < n and ordered[idx][0] == tau:
            if not ordered[idx][1]:
                errors += 1
            idx += 1
        ucb = clopper_pearson_upper_bound(errors, idx, delta=delta)
        if ucb <= max_risk:
            best_tau = tau
    return float(best_tau)


class SplitConformalGuard:
    """Distribution-free split-conformal guard for local latent execution vs abstention."""

    def __init__(
        self,
        *,
        weights: Mapping[str, float] | None = None,
        margin_scale: float = 1.0,
    ) -> None:
        merged = dict(_DEFAULT_WEIGHTS)
        if weights is not None:
            for k, v in weights.items():
                if k not in merged:
                    raise ValueError(f"Unknown conformal feature weight {k!r}")
                fv = float(v)
                if not math.isfinite(fv) or fv < 0.0:
                    raise ValueError(f"Weight {k!r} must be finite and >= 0, got {v!r}")
                merged[k] = fv
        if sum(merged.values()) <= 0.0:
            raise ValueError("At least one conformal feature weight must be > 0")
        ms = float(margin_scale)
        if not math.isfinite(ms) or ms <= 0.0:
            raise ValueError(f"margin_scale must be finite and > 0, got {margin_scale!r}")
        self._weights: dict[str, float] = merged
        self._margin_scale: float = ms

        self._calibrated: bool = False
        self._mode: CalibrationMode = "coverage_on_correct"
        self._delta: float = 0.05
        self._alpha: float = 0.10
        self._escalate_alpha: float = 0.05
        self._threshold_execute: float = 0.0
        self._threshold_escalate: float = 0.0
        self._calibration_source: str = ""
        self._calibration_n: int = 0
        self._calibration_total_n: int = 0
        self._calibration_failure_n: int = 0
        self._calibrated_at: str | None = None
        self._seed: int | None = None

    @property
    def is_calibrated(self) -> bool:
        return self._calibrated

    @property
    def mode(self) -> CalibrationMode:
        return self._mode

    @property
    def delta(self) -> float:
        return self._delta

    @property
    def alpha(self) -> float:
        return self._alpha

    @property
    def escalate_alpha(self) -> float:
        return self._escalate_alpha

    @property
    def threshold_execute(self) -> float:
        return self._threshold_execute

    @property
    def threshold_escalate(self) -> float:
        return self._threshold_escalate

    @property
    def calibration_source(self) -> str:
        return self._calibration_source

    @property
    def calibration_n(self) -> int:
        return self._calibration_n

    @property
    def margin_scale(self) -> float:
        return self._margin_scale

    @property
    def calibrated_at(self) -> str | None:
        return self._calibrated_at

    def nonconformity_score(self, features: ConformalFeatures) -> float:
        """Compute bounded monotone nonconformity score in ``[0, 1]`` (higher = riskier)."""
        gate_risk = 1.0 - features.gate_prob
        gate_margin_risk = (
            _sigmoid_neg(features.gate_margin) if features.gate_margin is not None else gate_risk
        )
        first_tok_risk = _sigmoid_neg(features.first_token_margin / self._margin_scale)
        mean_tok_risk = _sigmoid_neg(features.mean_token_margin / self._margin_scale)

        weighted_sum = (
            self._weights["gate_prob"] * gate_risk
            + self._weights["gate_margin"] * gate_margin_risk
            + self._weights["first_token_margin"] * first_tok_risk
            + self._weights["mean_token_margin"] * mean_tok_risk
        )
        active_weight = (
            self._weights["gate_prob"]
            + self._weights["gate_margin"]
            + self._weights["first_token_margin"]
            + self._weights["mean_token_margin"]
        )
        if features.interface_confidence is not None:
            weighted_sum += self._weights["interface_confidence"] * (
                1.0 - features.interface_confidence
            )
            active_weight += self._weights["interface_confidence"]

        if active_weight <= 0.0:
            return gate_risk
        return float(weighted_sum / active_weight)

    @staticmethod
    def _coerce_sample(
        sample: ConformalCalibrationSample
        | ConformalFeatures
        | tuple[ConformalFeatures, bool]
        | Mapping[str, Any],
    ) -> ConformalCalibrationSample:
        if isinstance(sample, ConformalCalibrationSample):
            return sample
        if isinstance(sample, ConformalFeatures):
            return ConformalCalibrationSample(features=sample, correct=True)
        if isinstance(sample, tuple) and len(sample) == 2:
            feat, ok = sample
            if not isinstance(feat, ConformalFeatures):
                raise TypeError("Tuple calibration sample must be (ConformalFeatures, bool)")
            return ConformalCalibrationSample(features=feat, correct=bool(ok))
        if isinstance(sample, Mapping):
            raw_feat = sample.get("features")
            if isinstance(raw_feat, ConformalFeatures):
                feat = raw_feat
            elif isinstance(raw_feat, Mapping):
                feat = ConformalFeatures.from_dict(raw_feat)
            else:
                feat = ConformalFeatures.from_dict(sample)
            return ConformalCalibrationSample(
                features=feat, correct=bool(sample.get("correct", True))
            )
        raise TypeError(f"Unsupported calibration sample type: {type(sample).__name__}")

    def calibrate(
        self,
        samples: Sequence[
            ConformalCalibrationSample
            | ConformalFeatures
            | tuple[ConformalFeatures, bool]
            | Mapping[str, Any]
        ],
        *,
        alpha: float = 0.10,
        escalate_alpha: float = 0.05,
        mode: CalibrationMode = "coverage_on_correct",
        delta: float = 0.05,
        calibration_source: str = "unspecified_calibration_split",
        seed: int | None = None,
        calibrated_at: str | None = None,
    ) -> SplitConformalGuard:
        """Calibrate execute and escalate thresholds.

        Parameters
        ----------
        samples:
            Non-empty sequence of calibration samples (``ConformalCalibrationSample``,
            ``(ConformalFeatures, bool)``, ``ConformalFeatures``, or dicts).
        alpha:
            Miscoverage level in ``(0, 1)`` for ``"coverage_on_correct"`` or target
            selective error ceiling ``P(wrong | execute) <= alpha`` for
            ``"risk_controlled"``.
        escalate_alpha:
            Tail miscoverage level in ``(0, alpha]`` for ``"coverage_on_correct"``;
            in ``"risk_controlled"`` mode, either an explicit higher risk ceiling
            ``(alpha, 1)`` for the escalate band or an incremental risk allowance
            when ``<= alpha`` (yielding ``min(1 - 1e-9, alpha + escalate_alpha)``).
        mode:
            ``"coverage_on_correct"`` (default, finite-sample split-conformal recall
            guarantee over ``correct=True`` samples) or ``"risk_controlled"`` (exact
            Clopper-Pearson ``(1 - delta)`` upper confidence bound on selective error
            using both ``correct=True`` and ``correct=False`` samples).
        delta:
            Confidence failure probability in ``(0, 1)`` for ``"risk_controlled"``
            Clopper-Pearson upper bounds (default ``0.05`` for 95% confidence).
        calibration_source:
            Provenance identifier for the calibration split. Sealed cohort
            identifiers (e.g., ``sealed_600``) are strictly rejected.
        seed:
            Optional random seed recorded for split provenance.
        calibrated_at:
            Optional ISO-8601 timestamp string (defaults to current UTC time).
        """
        clean_source = _validate_calibration_source(calibration_source)
        if mode not in ("coverage_on_correct", "risk_controlled"):
            raise ValueError(
                f"Unsupported mode {mode!r}; expected 'coverage_on_correct' or 'risk_controlled'"
            )
        if not math.isfinite(alpha) or not (0.0 < alpha < 1.0):
            raise ValueError(f"alpha must be finite in (0, 1), got {alpha!r}")
        if not math.isfinite(delta) or not (0.0 < delta < 1.0):
            raise ValueError(f"delta must be finite in (0, 1), got {delta!r}")
        if not samples:
            raise ValueError("Calibration set must be non-empty")

        coerced = [self._coerce_sample(s) for s in samples]
        scored_pairs = [(self.nonconformity_score(item.features), item.correct) for item in coerced]
        correct_scores = sorted(score for score, ok in scored_pairs if ok)

        if mode == "coverage_on_correct":
            if not math.isfinite(escalate_alpha) or not (0.0 < escalate_alpha <= alpha):
                raise ValueError(
                    f"escalate_alpha must be finite in (0, alpha={alpha}], got {escalate_alpha!r}"
                )
            if not correct_scores:
                raise ValueError(
                    "Calibration set must contain at least one correct (passing) sample "
                    "to compute split-conformal coverage thresholds"
                )
            q_exec = compute_finite_sample_quantile(correct_scores, alpha)
            q_esc = compute_finite_sample_quantile(correct_scores, escalate_alpha)
        else:
            if not math.isfinite(escalate_alpha) or not (0.0 < escalate_alpha < 1.0):
                raise ValueError(f"escalate_alpha must be finite in (0, 1), got {escalate_alpha!r}")
            esc_risk_ceiling = (
                escalate_alpha
                if escalate_alpha > alpha
                else min(1.0 - 1e-9, alpha + escalate_alpha)
            )
            q_exec = _select_risk_controlled_threshold(scored_pairs, max_risk=alpha, delta=delta)
            q_esc = _select_risk_controlled_threshold(
                scored_pairs, max_risk=esc_risk_ceiling, delta=delta
            )

        self._mode = mode
        self._delta = float(delta)
        self._alpha = float(alpha)
        self._escalate_alpha = float(escalate_alpha)
        self._threshold_execute = q_exec
        self._threshold_escalate = max(q_exec, q_esc)
        self._calibration_source = clean_source
        self._calibration_n = len(correct_scores)
        self._calibration_total_n = len(coerced)
        self._calibration_failure_n = len(coerced) - len(correct_scores)
        self._seed = int(seed) if seed is not None else None
        self._calibrated_at = (
            calibrated_at
            if calibrated_at is not None
            else datetime.now(timezone.utc).isoformat(timespec="seconds")
        )
        self._calibrated = True
        return self

    def predict(self, features: ConformalFeatures) -> ConformalDecision:
        """Route a candidate execution into ``execute``, ``escalate_flex``, or ``abstain_fallback``."""
        if not self._calibrated:
            raise RuntimeError("SplitConformalGuard must be calibrated before calling predict()")
        score = self.nonconformity_score(features)
        if score <= self._threshold_execute:
            return ConformalDecision(
                action="execute",
                nonconformity_score=score,
                threshold_execute=self._threshold_execute,
                threshold_escalate=self._threshold_escalate,
                alpha=self._alpha,
                reason="within_conformal_execute_threshold",
            )
        if score <= self._threshold_escalate:
            return ConformalDecision(
                action="escalate_flex",
                nonconformity_score=score,
                threshold_execute=self._threshold_execute,
                threshold_escalate=self._threshold_escalate,
                alpha=self._alpha,
                reason="borderline_conformal_escalate_band",
            )
        return ConformalDecision(
            action="abstain_fallback",
            nonconformity_score=score,
            threshold_execute=self._threshold_execute,
            threshold_escalate=self._threshold_escalate,
            alpha=self._alpha,
            reason="exceeds_conformal_abstain_threshold",
        )

    def to_dict(self) -> dict[str, Any]:
        return {
            "version": 1,
            "calibrated": self._calibrated,
            "mode": self._mode,
            "delta": self._delta,
            "weights": dict(self._weights),
            "margin_scale": self._margin_scale,
            "alpha": self._alpha,
            "escalate_alpha": self._escalate_alpha,
            "threshold_execute": self._threshold_execute,
            "threshold_escalate": self._threshold_escalate,
            "calibration_source": self._calibration_source,
            "calibration_n": self._calibration_n,
            "calibration_total_n": self._calibration_total_n,
            "calibration_failure_n": self._calibration_failure_n,
            "calibrated_at": self._calibrated_at,
            "seed": self._seed,
        }

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> SplitConformalGuard:
        raw_weights = data.get("weights")
        raw_margin_scale = float(data.get("margin_scale", 1.0))
        guard = cls(
            weights=raw_weights if isinstance(raw_weights, Mapping) else None,
            margin_scale=raw_margin_scale,
        )
        if bool(data.get("calibrated", False)):
            source = _validate_calibration_source(str(data.get("calibration_source", "")))
            raw_mode = str(data.get("mode", "coverage_on_correct"))
            if raw_mode not in ("coverage_on_correct", "risk_controlled"):
                raise ValueError(f"Invalid mode in serialized guard: {raw_mode!r}")
            mode: CalibrationMode = (
                "risk_controlled" if raw_mode == "risk_controlled" else "coverage_on_correct"
            )
            delta = float(data.get("delta", 0.05))
            if not math.isfinite(delta) or not (0.0 < delta < 1.0):
                raise ValueError(f"Invalid delta in serialized guard: {delta!r}")
            alpha = float(data["alpha"])
            escalate_alpha = float(data["escalate_alpha"])
            if not (0.0 < alpha < 1.0):
                raise ValueError(f"Invalid alpha in serialized guard: {alpha!r}")
            if mode == "coverage_on_correct":
                if not (0.0 < escalate_alpha <= alpha):
                    raise ValueError(
                        f"Invalid escalate_alpha in serialized guard: {escalate_alpha!r}"
                    )
            elif not (0.0 < escalate_alpha < 1.0):
                raise ValueError(f"Invalid escalate_alpha in serialized guard: {escalate_alpha!r}")
            calib_n = int(data["calibration_n"])
            calib_total_n = int(data.get("calibration_total_n", calib_n))
            if mode == "coverage_on_correct" and calib_n < 1:
                raise ValueError(f"Invalid calibration_n in serialized guard: {calib_n!r}")
            if mode == "risk_controlled" and calib_total_n < 1:
                raise ValueError(
                    f"Invalid calibration_total_n in serialized guard: {calib_total_n!r}"
                )
            t_exec = float(data["threshold_execute"])
            t_esc = float(data["threshold_escalate"])
            if not (math.isfinite(t_exec) and math.isfinite(t_esc)) or t_exec > t_esc:
                raise ValueError(
                    f"Invalid thresholds in serialized guard: execute={t_exec}, escalate={t_esc}"
                )
            guard._calibrated = True
            guard._mode = mode
            guard._delta = delta
            guard._alpha = alpha
            guard._escalate_alpha = escalate_alpha
            guard._threshold_execute = t_exec
            guard._threshold_escalate = t_esc
            guard._calibration_source = source
            guard._calibration_n = calib_n
            guard._calibration_total_n = calib_total_n
            guard._calibration_failure_n = int(data.get("calibration_failure_n", 0))
            guard._calibrated_at = (
                str(data["calibrated_at"]) if data.get("calibrated_at") is not None else None
            )
            guard._seed = int(data["seed"]) if data.get("seed") is not None else None
        return guard

    def save(self, path: str | Path) -> Path:
        """Atomically persist the calibrated guard configuration to JSON."""
        target = Path(path)
        target.parent.mkdir(parents=True, exist_ok=True)
        encoded = json.dumps(self.to_dict(), indent=2, sort_keys=True) + "\n"
        fd, tmp_name = tempfile.mkstemp(
            prefix=f".{target.name}.", suffix=".tmp", dir=str(target.parent)
        )
        try:
            with os.fdopen(fd, "w", encoding="utf-8") as fh:
                fh.write(encoded)
                fh.flush()
                os.fsync(fh.fileno())
            os.replace(tmp_name, target)
        except BaseException:
            try:
                os.unlink(tmp_name)
            except OSError:
                pass
            raise
        return target

    @classmethod
    def load(cls, path: str | Path) -> SplitConformalGuard:
        """Load a ``SplitConformalGuard`` from a JSON file with split-hygiene validation."""
        raw = json.loads(Path(path).read_text(encoding="utf-8"))
        if not isinstance(raw, Mapping):
            raise ValueError(f"Expected JSON object in {path}")
        return cls.from_dict(raw)
