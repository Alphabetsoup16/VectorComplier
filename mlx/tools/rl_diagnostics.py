"""RLOO probability audit, wave-2 shadow telemetry, and frontier-filter helpers.

Pure Python + NumPy (no mandatory ``torch`` import) for Issue #12 (v8.3). All helpers
are opt-in so default RLOO behavior remains identical to ``main`` (``05e3ef5``).
"""

from __future__ import annotations

import math
from collections import defaultdict
from collections.abc import Sequence
from typing import Any

import numpy as np


def compute_raw_masked_logp(
    raw_logits: Sequence[float] | np.ndarray,
    valid_ids: Sequence[int],
    best_id: int,
) -> float:
    """Compute exact temperature-1.0 raw masked log-probability of ``best_id``."""
    max_lv = max(float(raw_logits[v]) for v in valid_ids)
    raw_v = np.array([float(raw_logits[v]) - max_lv for v in valid_ids], dtype=np.float64)
    lse = math.log(float(np.exp(raw_v).sum()))
    return float((float(raw_logits[best_id]) - max_lv) - lse)


def compute_proposal_logp(
    eff_logits: Sequence[float] | np.ndarray,
    valid_ids: Sequence[int],
    best_id: int,
    temp: float,
) -> float:
    """Compute exact sampling proposal log-prob (``0.0`` for deterministic greedy)."""
    if temp <= 0.0 or len(valid_ids) <= 1:
        return 0.0
    max_lv = max(float(eff_logits[v]) / temp for v in valid_ids)
    scaled = np.array([float(eff_logits[v]) / temp - max_lv for v in valid_ids], dtype=np.float64)
    lse = math.log(float(np.exp(scaled).sum()))
    return float((float(eff_logits[best_id]) / temp - max_lv) - lse)


def kish_ess(weights: Sequence[float] | np.ndarray) -> float:
    """Compute Kish effective sample size ``(sum w)^2 / sum(w^2)``."""
    arr = np.asarray(weights, dtype=np.float64)
    if arr.size == 0:
        return 0.0
    s1 = float(arr.sum())
    s2 = float(np.square(arr).sum())
    if s2 <= 0.0:
        return 0.0
    return float((s1 * s1) / s2)


def should_retire_all_fail_group(
    max_reward: float,
    has_var: bool,
    use_hg: bool,
    rng_val: float,
    *,
    preserve_partial_var: bool = False,
) -> bool:
    """Decide whether an all-fail group should be retired by the frontier filter.

    When ``preserve_partial_var=True``, groups with meaningful partial-credit reward
    variance (``has_var=True``) are retained instead of being dropped at 80% before
    training sees them. When ``False``, matches legacy ``05e3ef5`` behavior.
    """
    if preserve_partial_var and has_var:
        return False
    return bool(max_reward < 1.0 and not use_hg and rng_val < 0.80)


def build_rollout_schedule(
    group_size: int,
    temperature: float,
    *,
    pure_masked_control: bool = False,
) -> tuple[list[float], list[float], bool]:
    """Build wave-1 / wave-2 temperatures and FLEx toggle for one rollout group."""
    if pure_masked_control:
        return [1.0] * max(1, int(group_size)), [], False
    g1 = max(1, int(group_size) // 2)
    g2 = max(0, int(group_size) - g1)
    temps1 = [0.0] + [float(temperature)] * (g1 - 1)
    temps2 = [min(0.95, float(temperature) + 0.10)] * g2
    return temps1, temps2, True


def _gold_len_bucket(gold_len: int | None) -> str:
    if gold_len is None or gold_len <= 0:
        return "unknown"
    if gold_len <= 24:
        return "<=24"
    if gold_len <= 48:
        return "25-48"
    return ">48"


def _adv_std(rewards: Sequence[float]) -> float:
    k = len(rewards)
    if k < 2:
        return 0.0
    arr = np.asarray(rewards, dtype=np.float64)
    if float(arr.std()) < 1e-4:
        return 0.0
    mean_r = float(arr.mean())
    scale = float(k) / float(k - 1)
    advs = [max(-3.0, min(3.0, scale * (r - mean_r))) for r in rewards]
    return float(np.std(np.asarray(advs, dtype=np.float64)))


def _pct(vals: Sequence[float], q: float) -> float | None:
    if not vals:
        return None
    return round(float(np.percentile(np.asarray(vals, dtype=np.float64), q)), 5)


class RLDiagnosticsTracker:
    """Shadow telemetry collector for RLOO probabilities and wave-2 budget utility."""

    def __init__(self) -> None:
        self._by_kind: dict[str, dict[str, Any]] = defaultdict(
            lambda: {
                "count": 0,
                "passed": 0,
                "rew_sum": 0.0,
                "raw_lp_sum": 0.0,
                "prop_lp_sum": 0.0,
                "gap_sum": 0.0,
                "tok_count": 0,
                "ratios": [],
            }
        )
        self._wave2_overall: dict[str, Any] = {
            "groups": 0,
            "groups_with_wave2": 0,
            "flipped_pass": 0,
            "new_behavior": 0,
            "adv_var_deltas": [],
        }
        self._wave2_by_family: dict[str, dict[str, Any]] = defaultdict(
            lambda: {
                "groups": 0,
                "flipped_pass": 0,
                "new_behavior": 0,
                "adv_var_deltas": [],
            }
        )
        self._wave2_by_len: dict[str, dict[str, Any]] = defaultdict(
            lambda: {
                "groups": 0,
                "flipped_pass": 0,
                "new_behavior": 0,
                "adv_var_deltas": [],
            }
        )

    def record_group(
        self,
        *,
        family: str,
        gold_len: int | None,
        wave1_trajs: Sequence[dict[str, Any]],
        wave2_trajs: Sequence[dict[str, Any]],
    ) -> None:
        """Record per-trajectory stats and shadow wave-2 marginal utility."""
        for t in list(wave1_trajs) + list(wave2_trajs):
            kind = str(t.get("proposal_kind") or "unknown")
            st = self._by_kind[kind]
            st["count"] += 1
            st["passed"] += int(bool(t.get("all_passed")))
            st["rew_sum"] += float(t.get("reward", 0.0))
            blps = t.get("beh_lps") or []
            plps = t.get("prop_lps") or []
            if blps and plps and len(blps) == len(plps):
                st["tok_count"] += len(blps)
                st["raw_lp_sum"] += float(sum(blps))
                st["prop_lp_sum"] += float(sum(plps))
                st["gap_sum"] += float(sum(b - p for b, p in zip(blps, plps, strict=True)))

        self._wave2_overall["groups"] += 1
        if not wave2_trajs:
            return
        self._wave2_overall["groups_with_wave2"] += 1
        w1_pass = any(bool(t.get("all_passed")) for t in wave1_trajs)
        w2_pass = any(bool(t.get("all_passed")) for t in wave2_trajs)
        flipped = int((not w1_pass) and w2_pass)
        w1_seqs = {tuple(t.get("tok_ids") or ()) for t in wave1_trajs}
        new_beh = int(any(tuple(t.get("tok_ids") or ()) not in w1_seqs for t in wave2_trajs))
        w1_rews = [float(t.get("reward", 0.0)) for t in wave1_trajs]
        all_rews = w1_rews + [float(t.get("reward", 0.0)) for t in wave2_trajs]
        var_delta = _adv_std(all_rews) - _adv_std(w1_rews)

        self._wave2_overall["flipped_pass"] += flipped
        self._wave2_overall["new_behavior"] += new_beh
        self._wave2_overall["adv_var_deltas"].append(var_delta)

        for bucket_map, key in (
            (self._wave2_by_family, str(family or "other")),
            (self._wave2_by_len, _gold_len_bucket(gold_len)),
        ):
            bm = bucket_map[key]
            bm["groups"] += 1
            bm["flipped_pass"] += flipped
            bm["new_behavior"] += new_beh
            bm["adv_var_deltas"].append(var_delta)

    def record_update_ratios(
        self,
        ratios: Sequence[float],
        proposal_kinds: Sequence[str],
    ) -> None:
        """Record token-level PPO ratios tagged by trajectory proposal kind."""
        for r, kind in zip(ratios, proposal_kinds, strict=True):
            self._by_kind[str(kind or "unknown")]["ratios"].append(float(r))

    def summary(self) -> dict[str, Any]:
        """Return a JSON-serializable summary of collected RL diagnostics."""
        by_kind_out: dict[str, Any] = {}
        for kind, st in sorted(self._by_kind.items()):
            cnt = max(1, int(st["count"]))
            tcnt = max(1, int(st["tok_count"]))
            rs = st["ratios"]
            clipped = sum(1 for r in rs if r < 0.80 or r > 1.28)
            by_kind_out[kind] = {
                "count": int(st["count"]),
                "pass_rate": round(float(st["passed"]) / cnt, 4),
                "mean_reward": round(float(st["rew_sum"]) / cnt, 4),
                "tok_count": int(st["tok_count"]),
                "mean_raw_logp": round(float(st["raw_lp_sum"]) / tcnt, 5)
                if st["tok_count"]
                else None,
                "mean_prop_logp": round(float(st["prop_lp_sum"]) / tcnt, 5)
                if st["tok_count"]
                else None,
                "mean_raw_minus_prop_logp": round(float(st["gap_sum"]) / tcnt, 5)
                if st["tok_count"]
                else None,
                "ratio_count": len(rs),
                "ratio_mean": round(float(np.mean(rs)), 5) if rs else None,
                "ratio_p95": _pct(rs, 95),
                "clip_fraction": round(clipped / len(rs), 5) if rs else None,
                "kish_ess": round(kish_ess(rs), 2) if rs else None,
            }

        def _fmt_w2(d: dict[str, Any]) -> dict[str, Any]:
            n = int(d["groups"])
            deltas = d["adv_var_deltas"]
            return {
                "groups": n,
                "flipped_pass": int(d["flipped_pass"]),
                "flipped_pass_rate": round(float(d["flipped_pass"]) / max(1, n), 4) if n else 0.0,
                "new_behavior": int(d["new_behavior"]),
                "new_behavior_rate": round(float(d["new_behavior"]) / max(1, n), 4) if n else 0.0,
                "mean_adv_var_delta": round(float(np.mean(deltas)), 5) if deltas else 0.0,
            }

        ov = self._wave2_overall
        w2_groups = int(ov["groups_with_wave2"])
        return {
            "by_proposal_kind": by_kind_out,
            "wave2_shadow": {
                "total_groups": int(ov["groups"]),
                "groups_with_wave2": w2_groups,
                "flipped_pass": int(ov["flipped_pass"]),
                "flipped_pass_rate": round(float(ov["flipped_pass"]) / max(1, w2_groups), 4)
                if w2_groups
                else 0.0,
                "new_behavior": int(ov["new_behavior"]),
                "new_behavior_rate": round(float(ov["new_behavior"]) / max(1, w2_groups), 4)
                if w2_groups
                else 0.0,
                "mean_adv_var_delta": round(float(np.mean(ov["adv_var_deltas"])), 5)
                if ov["adv_var_deltas"]
                else 0.0,
                "by_length_bucket": {k: _fmt_w2(v) for k, v in sorted(self._wave2_by_len.items())},
                "by_family": {k: _fmt_w2(v) for k, v in sorted(self._wave2_by_family.items())},
            },
        }
