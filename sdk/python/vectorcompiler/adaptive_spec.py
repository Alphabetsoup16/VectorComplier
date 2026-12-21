"""Adaptive speculative lookahead controller & Macro-IR prefix-motif table (Wave 5 Pillar #2).

Pure-stdlib runtime primitives for speculative Macro-IR decoding:

1. ``AdaptiveDraftController``: maintains an EMA over step acceptance rates and
   adjusts speculative draft lookahead ``K`` within ``[k_min, k_max]`` using
   hysteresis thresholds, cooldown gating, and optional verification latency
   ceilings.
2. ``MacroPrefixMotifTable``: deterministic prefix trie over Macro-IR token
   sequences keyed by ``(sig_id, prefix_tail)`` returning zero-cost continuation
   motifs that meet both ``min_count`` and ``min_confidence`` thresholds, with
   hit-rate and acceptance telemetry.
"""

from __future__ import annotations

import math
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass, field
from typing import Any


class AdaptiveDraftController:
    """EMA + hysteresis controller for dynamic speculative draft lookahead ``K``."""

    def __init__(
        self,
        *,
        k_min: int = 1,
        k_max: int = 8,
        k_initial: int = 4,
        alpha_ema: float = 0.3,
        up_threshold: float = 0.75,
        down_threshold: float = 0.45,
        cooldown_steps: int = 2,
        min_updates: int = 2,
        step_up: int = 1,
        step_down: int = 1,
        max_verify_ms: float | None = None,
        target_latency_ms: float | None = None,
    ) -> None:
        if k_min < 1:
            raise ValueError(f"k_min must be >= 1, got {k_min}")
        if k_max < k_min:
            raise ValueError(f"k_max ({k_max}) must be >= k_min ({k_min})")
        if not (k_min <= k_initial <= k_max):
            raise ValueError(f"k_initial ({k_initial}) must be in [{k_min}, {k_max}]")
        if not math.isfinite(alpha_ema) or not (0.0 < alpha_ema <= 1.0):
            raise ValueError(f"alpha_ema must be finite in (0, 1], got {alpha_ema!r}")
        if not (0.0 <= down_threshold < up_threshold <= 1.0):
            raise ValueError(
                f"Expected 0 <= down_threshold ({down_threshold}) < up_threshold ({up_threshold}) <= 1"
            )
        if cooldown_steps < 0:
            raise ValueError(f"cooldown_steps must be >= 0, got {cooldown_steps}")
        if min_updates < 1:
            raise ValueError(f"min_updates must be >= 1, got {min_updates}")
        if step_up < 1 or step_down < 1:
            raise ValueError("step_up and step_down must be >= 1")
        if max_verify_ms is not None and (not math.isfinite(max_verify_ms) or max_verify_ms <= 0.0):
            raise ValueError(f"max_verify_ms must be finite and > 0, got {max_verify_ms!r}")
        if target_latency_ms is not None and (
            not math.isfinite(target_latency_ms) or target_latency_ms <= 0.0
        ):
            raise ValueError(f"target_latency_ms must be finite and > 0, got {target_latency_ms!r}")

        self._k_min = int(k_min)
        self._k_max = int(k_max)
        self._k_initial = int(k_initial)
        self._alpha_ema = float(alpha_ema)
        self._up_threshold = float(up_threshold)
        self._down_threshold = float(down_threshold)
        self._cooldown_steps = int(cooldown_steps)
        self._min_updates = int(min_updates)
        self._step_up = int(step_up)
        self._step_down = int(step_down)
        self._max_verify_ms = float(max_verify_ms) if max_verify_ms is not None else None
        self._target_latency_ms = (
            float(target_latency_ms) if target_latency_ms is not None else None
        )

        self._current_k: int = self._k_initial
        self._ema_accept_rate: float | None = None
        self._ema_verify_ms: float | None = None
        self._updates: int = 0
        self._steps_since_change: int = 0
        self._total_accepted: int = 0
        self._total_drafted: int = 0
        self._increases: int = 0
        self._decreases: int = 0
        self._latency_clamps: int = 0

    @property
    def current_k(self) -> int:
        return self._current_k

    @property
    def ema_accept_rate(self) -> float | None:
        return self._ema_accept_rate

    @property
    def ema_verify_ms(self) -> float | None:
        return self._ema_verify_ms

    def reset(self) -> None:
        """Reset lookahead ``K``, EMAs, and telemetry counters to initial state."""
        self._current_k = self._k_initial
        self._ema_accept_rate = None
        self._ema_verify_ms = None
        self._updates = 0
        self._steps_since_change = 0
        self._total_accepted = 0
        self._total_drafted = 0
        self._increases = 0
        self._decreases = 0
        self._latency_clamps = 0

    def update(
        self,
        accepted_tokens: int,
        drafted_tokens: int,
        verify_ms: float | None = None,
    ) -> int:
        """Observe one speculative verification step and return updated lookahead ``K``."""
        if drafted_tokens < 1:
            raise ValueError(f"drafted_tokens must be >= 1, got {drafted_tokens}")
        if accepted_tokens < 0 or accepted_tokens > drafted_tokens:
            raise ValueError(
                f"accepted_tokens ({accepted_tokens}) must be in [0, {drafted_tokens}]"
            )
        if verify_ms is not None and (not math.isfinite(verify_ms) or verify_ms < 0.0):
            raise ValueError(f"verify_ms must be finite and >= 0, got {verify_ms!r}")

        step_rate = float(accepted_tokens) / float(drafted_tokens)
        if self._ema_accept_rate is None:
            self._ema_accept_rate = step_rate
        else:
            self._ema_accept_rate = (
                self._alpha_ema * step_rate + (1.0 - self._alpha_ema) * self._ema_accept_rate
            )

        if verify_ms is not None:
            if self._ema_verify_ms is None:
                self._ema_verify_ms = float(verify_ms)
            else:
                self._ema_verify_ms = (
                    self._alpha_ema * float(verify_ms)
                    + (1.0 - self._alpha_ema) * self._ema_verify_ms
                )

        self._updates += 1
        self._steps_since_change += 1
        self._total_accepted += int(accepted_tokens)
        self._total_drafted += int(drafted_tokens)

        # Hard verification-latency ceiling overrides acceptance growth immediately.
        if (
            self._max_verify_ms is not None
            and verify_ms is not None
            and verify_ms > self._max_verify_ms
        ):
            self._latency_clamps += 1
            new_k = max(self._k_min, self._current_k - self._step_down)
            if new_k != self._current_k:
                self._current_k = new_k
                self._decreases += 1
                self._steps_since_change = 0
            return self._current_k

        if self._updates < self._min_updates:
            return self._current_k
        if self._steps_since_change < self._cooldown_steps:
            return self._current_k

        latency_over_target = (
            self._target_latency_ms is not None
            and self._ema_verify_ms is not None
            and self._ema_verify_ms > self._target_latency_ms
        )

        assert self._ema_accept_rate is not None
        if self._ema_accept_rate <= self._down_threshold or (
            self._target_latency_ms is not None
            and self._ema_verify_ms is not None
            and self._ema_verify_ms > 1.25 * self._target_latency_ms
        ):
            new_k = max(self._k_min, self._current_k - self._step_down)
            if new_k != self._current_k:
                self._current_k = new_k
                self._decreases += 1
                if latency_over_target and self._ema_accept_rate > self._down_threshold:
                    self._latency_clamps += 1
                self._steps_since_change = 0
        elif self._ema_accept_rate >= self._up_threshold and not latency_over_target:
            new_k = min(self._k_max, self._current_k + self._step_up)
            if new_k != self._current_k:
                self._current_k = new_k
                self._increases += 1
                self._steps_since_change = 0

        return self._current_k

    def stats(self) -> dict[str, Any]:
        """Return JSON-serializable controller state and telemetry metrics."""
        overall = (
            float(self._total_accepted) / float(self._total_drafted)
            if self._total_drafted > 0
            else 0.0
        )
        return {
            "current_k": self._current_k,
            "k_min": self._k_min,
            "k_max": self._k_max,
            "k_initial": self._k_initial,
            "ema_accept_rate": (
                round(self._ema_accept_rate, 6) if self._ema_accept_rate is not None else None
            ),
            "ema_verify_ms": (
                round(self._ema_verify_ms, 3) if self._ema_verify_ms is not None else None
            ),
            "overall_accept_rate": round(overall, 6),
            "updates": self._updates,
            "total_accepted": self._total_accepted,
            "total_drafted": self._total_drafted,
            "increases": self._increases,
            "decreases": self._decreases,
            "latency_clamps": self._latency_clamps,
        }

    def to_dict(self) -> dict[str, Any]:
        return {
            "version": 1,
            "config": {
                "k_min": self._k_min,
                "k_max": self._k_max,
                "k_initial": self._k_initial,
                "alpha_ema": self._alpha_ema,
                "up_threshold": self._up_threshold,
                "down_threshold": self._down_threshold,
                "cooldown_steps": self._cooldown_steps,
                "min_updates": self._min_updates,
                "step_up": self._step_up,
                "step_down": self._step_down,
                "max_verify_ms": self._max_verify_ms,
                "target_latency_ms": self._target_latency_ms,
            },
            "state": {
                "current_k": self._current_k,
                "ema_accept_rate": self._ema_accept_rate,
                "ema_verify_ms": self._ema_verify_ms,
                "updates": self._updates,
                "steps_since_change": self._steps_since_change,
                "total_accepted": self._total_accepted,
                "total_drafted": self._total_drafted,
                "increases": self._increases,
                "decreases": self._decreases,
                "latency_clamps": self._latency_clamps,
            },
        }

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> AdaptiveDraftController:
        cfg = data.get("config")
        if not isinstance(cfg, Mapping):
            raise ValueError("AdaptiveDraftController dict missing `config`")
        ctrl = cls(
            k_min=int(cfg["k_min"]),
            k_max=int(cfg["k_max"]),
            k_initial=int(cfg["k_initial"]),
            alpha_ema=float(cfg["alpha_ema"]),
            up_threshold=float(cfg["up_threshold"]),
            down_threshold=float(cfg["down_threshold"]),
            cooldown_steps=int(cfg["cooldown_steps"]),
            min_updates=int(cfg["min_updates"]),
            step_up=int(cfg["step_up"]),
            step_down=int(cfg["step_down"]),
            max_verify_ms=(
                float(cfg["max_verify_ms"]) if cfg.get("max_verify_ms") is not None else None
            ),
            target_latency_ms=(
                float(cfg["target_latency_ms"])
                if cfg.get("target_latency_ms") is not None
                else None
            ),
        )
        st = data.get("state")
        if isinstance(st, Mapping):
            ctrl._current_k = int(st.get("current_k", ctrl._k_initial))
            ctrl._ema_accept_rate = (
                float(st["ema_accept_rate"]) if st.get("ema_accept_rate") is not None else None
            )
            ctrl._ema_verify_ms = (
                float(st["ema_verify_ms"]) if st.get("ema_verify_ms") is not None else None
            )
            ctrl._updates = int(st.get("updates", 0))
            ctrl._steps_since_change = int(st.get("steps_since_change", 0))
            ctrl._total_accepted = int(st.get("total_accepted", 0))
            ctrl._total_drafted = int(st.get("total_drafted", 0))
            ctrl._increases = int(st.get("increases", 0))
            ctrl._decreases = int(st.get("decreases", 0))
            ctrl._latency_clamps = int(st.get("latency_clamps", 0))
        return ctrl


@dataclass(slots=True)
class _TransitionBucket:
    next_counts: dict[int, int] = field(default_factory=dict)
    total_count: int = 0

    def add(self, next_token: int, count: int = 1) -> None:
        self.next_counts[next_token] = self.next_counts.get(next_token, 0) + count
        self.total_count += count

    def best_next(self) -> tuple[int, int, float] | None:
        if not self.next_counts or self.total_count <= 0:
            return None
        # Deterministic tie-breaking: highest count first, then smallest token ID.
        best_tok, best_cnt = min(
            self.next_counts.items(),
            key=lambda kv: (-kv[1], kv[0]),
        )
        return best_tok, best_cnt, float(best_cnt) / float(self.total_count)


class MacroPrefixMotifTable:
    """Deterministic prefix-motif table for zero-cost Macro-IR continuations.

    Indexes transitions keyed by ``(sig_id, prefix_tail)`` for prefix lengths
    in ``[min_prefix_len, max_prefix_len]``. At suggestion time, matches the
    longest suffix with at least ``min_count`` observations and greedily emits
    deterministic continuations while confidence remains ``>= min_confidence``.
    """

    def __init__(
        self,
        *,
        max_prefix_len: int = 8,
        min_prefix_len: int = 1,
        min_count: int = 2,
        min_confidence: float = 0.80,
    ) -> None:
        if max_prefix_len < 1:
            raise ValueError(f"max_prefix_len must be >= 1, got {max_prefix_len}")
        if min_prefix_len < 0 or min_prefix_len > max_prefix_len:
            raise ValueError(
                f"min_prefix_len ({min_prefix_len}) must be in [0, max_prefix_len={max_prefix_len}]"
            )
        if min_count < 1:
            raise ValueError(f"min_count must be >= 1, got {min_count}")
        if not math.isfinite(min_confidence) or not (0.0 < min_confidence <= 1.0):
            raise ValueError(f"min_confidence must be finite in (0, 1], got {min_confidence!r}")

        self._max_prefix_len = int(max_prefix_len)
        self._min_prefix_len = int(min_prefix_len)
        self._min_count = int(min_count)
        self._min_confidence = float(min_confidence)

        self._table: dict[tuple[int, tuple[int, ...]], _TransitionBucket] = {}
        self._signatures: set[int] = set()
        self._ingested_sequences: int = 0
        self._lookups: int = 0
        self._hits: int = 0
        self._misses: int = 0
        self._suggested_tokens: int = 0
        self._evaluated_suggested_tokens: int = 0
        self._accepted_tokens: int = 0

    @property
    def max_prefix_len(self) -> int:
        return self._max_prefix_len

    @property
    def min_prefix_len(self) -> int:
        return self._min_prefix_len

    @property
    def min_count(self) -> int:
        return self._min_count

    @property
    def min_confidence(self) -> float:
        return self._min_confidence

    @property
    def lookups(self) -> int:
        return self._lookups

    @property
    def hits(self) -> int:
        return self._hits

    @property
    def misses(self) -> int:
        return self._misses

    @property
    def accepted_tokens(self) -> int:
        return self._accepted_tokens

    @property
    def hit_rate(self) -> float:
        return (self._hits / self._lookups) if self._lookups > 0 else 0.0

    def ingest(self, sig_id: int, token_ids: Sequence[int]) -> int:
        """Ingest one Macro-IR token sequence for ``sig_id`` into the motif table."""
        sid = int(sig_id)
        tokens = tuple(int(t) for t in token_ids)
        if not tokens:
            return 0
        self._signatures.add(sid)
        self._ingested_sequences += 1
        transitions = 0
        for pos, next_tok in enumerate(tokens):
            max_ctx = min(pos, self._max_prefix_len)
            if max_ctx < self._min_prefix_len:
                continue
            for ctx_len in range(self._min_prefix_len, max_ctx + 1):
                prefix = tokens[pos - ctx_len : pos]
                key = (sid, prefix)
                bucket = self._table.get(key)
                if bucket is None:
                    bucket = _TransitionBucket()
                    self._table[key] = bucket
                bucket.add(next_tok, 1)
                transitions += 1
        return transitions

    def ingest_many(
        self,
        records: Iterable[tuple[int, Sequence[int]] | Mapping[str, Any]],
    ) -> int:
        """Ingest multiple ``(sig_id, token_ids)`` tuples or ``{"sig_id", "token_ids"}`` dicts."""
        total = 0
        for rec in records:
            if isinstance(rec, Mapping):
                total += self.ingest(int(rec["sig_id"]), rec["token_ids"])
            elif isinstance(rec, tuple) and len(rec) == 2:
                total += self.ingest(int(rec[0]), rec[1])
            else:
                raise TypeError(f"Unsupported motif record type: {type(rec).__name__}")
        return total

    def suggest(
        self,
        sig_id: int,
        prefix: Sequence[int],
        max_tokens: int = 8,
    ) -> tuple[int, ...]:
        """Return a deterministic high-confidence continuation motif (up to ``max_tokens``)."""
        if max_tokens < 0:
            raise ValueError(f"max_tokens must be >= 0, got {max_tokens}")
        sid = int(sig_id)
        working = [int(t) for t in prefix]
        suggestion: list[int] = []

        for _ in range(max_tokens):
            max_ctx = min(len(working), self._max_prefix_len)
            if max_ctx < self._min_prefix_len:
                break

            matched_bucket: _TransitionBucket | None = None
            for ctx_len in range(max_ctx, self._min_prefix_len - 1, -1):
                tail = tuple(working[len(working) - ctx_len :]) if ctx_len > 0 else ()
                bucket = self._table.get((sid, tail))
                if bucket is not None and bucket.total_count >= self._min_count:
                    matched_bucket = bucket
                    break

            if matched_bucket is None:
                break
            best = matched_bucket.best_next()
            if best is None:
                break
            next_tok, _cnt, confidence = best
            if confidence < self._min_confidence:
                break
            suggestion.append(next_tok)
            working.append(next_tok)

        self._lookups += 1
        if suggestion:
            self._hits += 1
            self._suggested_tokens += len(suggestion)
        else:
            self._misses += 1
        return tuple(suggestion)

    def record_outcome(
        self,
        suggested: Sequence[int] | int,
        accepted: Sequence[int] | int,
    ) -> None:
        """Record how many suggested motif tokens were accepted by verification."""
        sug_len = int(suggested) if isinstance(suggested, int) else len(suggested)
        acc_len = int(accepted) if isinstance(accepted, int) else len(accepted)
        if sug_len < 0:
            raise ValueError(f"suggested count must be >= 0, got {sug_len}")
        if acc_len < 0 or acc_len > sug_len:
            raise ValueError(f"accepted count ({acc_len}) must be in [0, {sug_len}]")
        self._evaluated_suggested_tokens += sug_len
        self._accepted_tokens += acc_len

    def stats(self) -> dict[str, Any]:
        """Return JSON-serializable hit-rate and acceptance telemetry."""
        acc_rate = (
            float(self._accepted_tokens) / float(self._evaluated_suggested_tokens)
            if self._evaluated_suggested_tokens > 0
            else 0.0
        )
        return {
            "lookups": self._lookups,
            "hits": self._hits,
            "misses": self._misses,
            "hit_rate": round(self.hit_rate, 6),
            "suggested_tokens": self._suggested_tokens,
            "evaluated_suggested_tokens": self._evaluated_suggested_tokens,
            "accepted_tokens": self._accepted_tokens,
            "acceptance_rate": round(acc_rate, 6),
            "num_entries": len(self._table),
            "num_signatures": len(self._signatures),
            "ingested_sequences": self._ingested_sequences,
        }

    def to_dict(self) -> dict[str, Any]:
        entries: list[dict[str, Any]] = []
        for (sid, prefix), bucket in sorted(self._table.items()):
            entries.append(
                {
                    "sig_id": sid,
                    "prefix": list(prefix),
                    "total_count": bucket.total_count,
                    "next_counts": {str(k): v for k, v in sorted(bucket.next_counts.items())},
                }
            )
        return {
            "version": 1,
            "config": {
                "max_prefix_len": self._max_prefix_len,
                "min_prefix_len": self._min_prefix_len,
                "min_count": self._min_count,
                "min_confidence": self._min_confidence,
            },
            "entries": entries,
            "stats": {
                "ingested_sequences": self._ingested_sequences,
                "lookups": self._lookups,
                "hits": self._hits,
                "misses": self._misses,
                "suggested_tokens": self._suggested_tokens,
                "evaluated_suggested_tokens": self._evaluated_suggested_tokens,
                "accepted_tokens": self._accepted_tokens,
            },
        }

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> MacroPrefixMotifTable:
        cfg = data.get("config")
        if not isinstance(cfg, Mapping):
            raise ValueError("MacroPrefixMotifTable dict missing `config`")
        table = cls(
            max_prefix_len=int(cfg["max_prefix_len"]),
            min_prefix_len=int(cfg.get("min_prefix_len", 1)),
            min_count=int(cfg["min_count"]),
            min_confidence=float(cfg["min_confidence"]),
        )
        raw_entries = data.get("entries")
        if not isinstance(raw_entries, list):
            raise ValueError("MacroPrefixMotifTable dict missing list `entries`")
        for item in raw_entries:
            sid = int(item["sig_id"])
            prefix = tuple(int(t) for t in item["prefix"])
            bucket = _TransitionBucket()
            for tok_str, cnt in item["next_counts"].items():
                bucket.add(int(tok_str), int(cnt))
            table._table[(sid, prefix)] = bucket
            table._signatures.add(sid)
        st = data.get("stats")
        if isinstance(st, Mapping):
            table._ingested_sequences = int(st.get("ingested_sequences", 0))
            table._lookups = int(st.get("lookups", 0))
            table._hits = int(st.get("hits", 0))
            table._misses = int(st.get("misses", 0))
            table._suggested_tokens = int(st.get("suggested_tokens", 0))
            table._evaluated_suggested_tokens = int(st.get("evaluated_suggested_tokens", 0))
            table._accepted_tokens = int(st.get("accepted_tokens", 0))
        return table
