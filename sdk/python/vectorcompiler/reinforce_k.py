"""Async REINFORCE-K flywheel primitives (`2612.27713`): RLOO, TIS, and replay buffer.

Pure-stdlib module (zero torch/mlx dependency) so local quantized serving actors,
unit tests, and cloud `bf16` policy learners share an identical wire contract.
"""

from __future__ import annotations

import json
import math
import random
import threading
import time
from collections import deque
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any


@dataclass(frozen=True, slots=True)
class RolloutTrajectory:
    """Single masked Macro-IR trajectory captured from a serving actor."""

    token_ids: tuple[int, ...]
    behavior_logps: tuple[float, ...]
    reward: float
    passed: bool
    terminated: bool
    attempt_kind: str = "sample"

    def __post_init__(self) -> None:
        if len(self.token_ids) != len(self.behavior_logps):
            raise ValueError(
                f"token_ids length ({len(self.token_ids)}) must match "
                f"behavior_logps length ({len(self.behavior_logps)})"
            )
        if not math.isfinite(self.reward):
            raise ValueError(f"reward must be finite, got {self.reward!r}")
        for idx, lp in enumerate(self.behavior_logps):
            if not math.isfinite(lp):
                raise ValueError(f"behavior_logps[{idx}] must be finite, got {lp!r}")

    def to_dict(self) -> dict[str, Any]:
        return {
            "token_ids": list(self.token_ids),
            "behavior_logps": [round(float(x), 6) for x in self.behavior_logps],
            "reward": float(self.reward),
            "passed": bool(self.passed),
            "terminated": bool(self.terminated),
            "attempt_kind": self.attempt_kind,
        }

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> RolloutTrajectory:
        raw_ids = data.get("token_ids")
        raw_lps = data.get("behavior_logps")
        if not isinstance(raw_ids, list) or not isinstance(raw_lps, list):
            raise ValueError("RolloutTrajectory requires list `token_ids` and `behavior_logps`")
        return cls(
            token_ids=tuple(int(x) for x in raw_ids),
            behavior_logps=tuple(float(x) for x in raw_lps),
            reward=float(data.get("reward", 0.0)),
            passed=bool(data.get("passed", False)),
            terminated=bool(data.get("terminated", False)),
            attempt_kind=str(data.get("attempt_kind", "sample")),
        )


@dataclass(frozen=True, slots=True)
class RolloutGroup:
    """Group of `K` rollouts sharing one prompt contract from a serving actor."""

    prompt: str
    sig_id: int
    param_types: tuple[str, ...]
    result_type: str
    locals: tuple[str, ...]
    has_memory: bool
    memory_pages: int | None
    helpers: tuple[dict[str, Any], ...]
    imports: tuple[dict[str, Any], ...]
    cases: tuple[dict[str, Any], ...]
    family: str
    trajectories: tuple[RolloutTrajectory, ...]
    actor_model: str
    actor_ckpt: str
    policy_version: int = 0
    created_at_unix: float = field(default_factory=time.time)

    @property
    def pass_count(self) -> int:
        return sum(1 for tr in self.trajectories if tr.passed)

    @property
    def is_mixed(self) -> bool:
        if len(self.trajectories) < 2:
            return False
        pc = self.pass_count
        if 0 < pc < len(self.trajectories):
            return True
        rewards = [tr.reward for tr in self.trajectories]
        return (max(rewards) - min(rewards)) > 1e-4

    def to_dict(self) -> dict[str, Any]:
        return {
            "prompt": self.prompt,
            "sig_id": int(self.sig_id),
            "param_types": list(self.param_types),
            "result_type": self.result_type,
            "locals": list(self.locals),
            "has_memory": bool(self.has_memory),
            "memory_pages": self.memory_pages,
            "helpers": [dict(h) for h in self.helpers],
            "imports": [dict(im) for im in self.imports],
            "cases": [dict(c) for c in self.cases],
            "family": self.family,
            "trajectories": [tr.to_dict() for tr in self.trajectories],
            "actor_model": self.actor_model,
            "actor_ckpt": self.actor_ckpt,
            "policy_version": int(self.policy_version),
            "created_at_unix": float(self.created_at_unix),
        }

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> RolloutGroup:
        raw_trajs = data.get("trajectories")
        if not isinstance(raw_trajs, list):
            raise ValueError("RolloutGroup requires list `trajectories`")
        raw_mp = data.get("memory_pages")
        memory_pages = int(raw_mp) if raw_mp is not None else None
        return cls(
            prompt=str(data["prompt"]),
            sig_id=int(data.get("sig_id", 0)),
            param_types=tuple(str(x) for x in (data.get("param_types") or ["i32"])),
            result_type=str(data.get("result_type", "i32")),
            locals=tuple(str(x) for x in (data.get("locals") or [])),
            has_memory=bool(data.get("has_memory", memory_pages is not None)),
            memory_pages=memory_pages,
            helpers=tuple(dict(h) for h in (data.get("helpers") or [])),
            imports=tuple(dict(im) for im in (data.get("imports") or [])),
            cases=tuple(dict(c) for c in (data.get("cases") or [])),
            family=str(data.get("family", "mixed")),
            trajectories=tuple(RolloutTrajectory.from_dict(tr) for tr in raw_trajs),
            actor_model=str(data.get("actor_model", "")),
            actor_ckpt=str(data.get("actor_ckpt", "")),
            policy_version=int(data.get("policy_version", 0)),
            created_at_unix=float(data.get("created_at_unix", 0.0)),
        )


def compute_rloo_advantages(
    rewards: Sequence[float],
    *,
    clip_adv: float = 3.0,
) -> list[float]:
    """Compute unbiased Leave-One-Out (`RLOO`) advantages without `1/std` amplification.

    For `K >= 2`:
        A_i = R_i - (1 / (K - 1)) * sum_{j != i} R_j = (K / (K - 1)) * (R_i - mean(R))
    """
    if clip_adv <= 0.0:
        raise ValueError(f"clip_adv must be > 0, got {clip_adv!r}")
    k = len(rewards)
    if k < 2:
        return [0.0 for _ in rewards]
    vals = [float(r) for r in rewards]
    for r in vals:
        if not math.isfinite(r):
            raise ValueError(f"reward must be finite, got {r!r}")
    if (max(vals) - min(vals)) <= 1e-6:
        return [0.0] * k
    mean_r = sum(vals) / float(k)
    scale = float(k) / float(k - 1)
    return [max(-clip_adv, min(clip_adv, scale * (r - mean_r))) for r in vals]


def compute_tis_importance_weights(
    learner_logps: Sequence[float],
    behavior_logps: Sequence[float],
    *,
    clip_eps_lo: float = 0.2,
    clip_eps_hi: float = 0.28,
    tis_cap: float = 2.0,
    log_ratio_clamp: float = 4.0,
) -> dict[str, Any]:
    """Compute asymmetric clipped + Truncated Importance Sampling (`TIS`) ratios & telemetry."""
    if len(learner_logps) != len(behavior_logps):
        raise ValueError(
            f"learner_logps length ({len(learner_logps)}) must match "
            f"behavior_logps length ({len(behavior_logps)})"
        )
    if tis_cap <= 0.0:
        raise ValueError(f"tis_cap must be > 0, got {tis_cap!r}")
    if clip_eps_lo < 0.0 or clip_eps_hi < 0.0:
        raise ValueError("clip_eps_lo and clip_eps_hi must be >= 0")
    if log_ratio_clamp <= 0.0:
        raise ValueError(f"log_ratio_clamp must be > 0, got {log_ratio_clamp!r}")

    n = len(learner_logps)
    if n == 0:
        return {
            "ratios": [],
            "tis_ratios": [],
            "clipped_ratios": [],
            "seq_geo_mean_rho": 1.0,
            "mean_rho": 1.0,
            "tis_trunc_frac": 0.0,
            "clip_frac": 0.0,
            "actor_learner_kl_est": 0.0,
        }

    lo = 1.0 - clip_eps_lo
    hi = 1.0 + clip_eps_hi
    ratios: list[float] = []
    tis_ratios: list[float] = []
    clipped_ratios: list[float] = []
    diffs: list[float] = []
    clamped_diffs: list[float] = []
    tis_trunc_count = 0
    clip_count = 0

    for lp_t, bp_t in zip(learner_logps, behavior_logps, strict=True):
        diff = float(lp_t) - float(bp_t)
        if not math.isfinite(diff):
            raise ValueError(f"non-finite log-prob difference: learner={lp_t!r}, behavior={bp_t!r}")
        cdiff = max(-log_ratio_clamp, min(log_ratio_clamp, diff))
        rho = math.exp(cdiff)
        rho_tis = min(rho, tis_cap)
        if rho > tis_cap:
            tis_trunc_count += 1
        rho_clip = max(lo, min(hi, rho))
        if rho < lo or rho > hi:
            clip_count += 1
        ratios.append(rho)
        tis_ratios.append(rho_tis)
        clipped_ratios.append(rho_clip)
        diffs.append(diff)
        clamped_diffs.append(cdiff)

    mean_diff = sum(diffs) / float(n)
    mean_clamped_diff = sum(clamped_diffs) / float(n)
    return {
        "ratios": ratios,
        "tis_ratios": tis_ratios,
        "clipped_ratios": clipped_ratios,
        "seq_geo_mean_rho": math.exp(mean_clamped_diff),
        "mean_rho": sum(ratios) / float(n),
        "tis_trunc_frac": float(tis_trunc_count) / float(n),
        "clip_frac": float(clip_count) / float(n),
        "actor_learner_kl_est": mean_diff,
    }


class AsyncReplayBuffer:
    """Thread-safe bounded ring buffer of serving-actor `RolloutGroup` objects backed by JSONL."""

    def __init__(self, *, capacity: int = 4096) -> None:
        if capacity < 1:
            raise ValueError(f"capacity must be >= 1, got {capacity!r}")
        self.capacity = int(capacity)
        self._lock = threading.Lock()
        self._groups: deque[RolloutGroup] = deque(maxlen=self.capacity)

    def __len__(self) -> int:
        with self._lock:
            return len(self._groups)

    def add_group(self, group: RolloutGroup) -> None:
        with self._lock:
            self._groups.append(group)

    def groups(self) -> list[RolloutGroup]:
        with self._lock:
            return list(self._groups)

    def mixed_groups(self) -> list[RolloutGroup]:
        with self._lock:
            return [g for g in self._groups if g.is_mixed]

    def sample_mixed_groups(
        self,
        n: int,
        rng: random.Random | None = None,
    ) -> list[RolloutGroup]:
        """Sample up to `n` mixed-reward groups uniformly without replacement."""
        if n <= 0:
            return []
        chooser = rng if rng is not None else random.Random()
        mixed = self.mixed_groups()
        if not mixed:
            return []
        if n >= len(mixed):
            out = list(mixed)
            chooser.shuffle(out)
            return out
        return chooser.sample(mixed, n)

    def save_jsonl(self, path: str | Path) -> int:
        dest = Path(path)
        dest.parent.mkdir(parents=True, exist_ok=True)
        snapshot = self.groups()
        with dest.open("w", encoding="utf-8") as fh:
            for g in snapshot:
                fh.write(json.dumps(g.to_dict(), separators=(",", ":")) + "\n")
        return len(snapshot)

    def load_jsonl(self, path: str | Path) -> int:
        src = Path(path)
        loaded: list[RolloutGroup] = []
        with src.open("r", encoding="utf-8") as fh:
            for line in fh:
                s = line.strip()
                if not s:
                    continue
                loaded.append(RolloutGroup.from_dict(json.loads(s)))
        with self._lock:
            for g in loaded:
                self._groups.append(g)
        return len(loaded)

    def stats(self) -> dict[str, Any]:
        snapshot = self.groups()
        total_groups = len(snapshot)
        mixed_groups = sum(1 for g in snapshot if g.is_mixed)
        all_pass = sum(
            1 for g in snapshot if g.trajectories and g.pass_count == len(g.trajectories)
        )
        all_fail = sum(1 for g in snapshot if g.pass_count == 0)
        total_trajs = sum(len(g.trajectories) for g in snapshot)
        total_passes = sum(g.pass_count for g in snapshot)
        actors = sorted({g.actor_model for g in snapshot if g.actor_model})
        return {
            "total_groups": total_groups,
            "mixed_groups": mixed_groups,
            "all_pass_groups": all_pass,
            "all_fail_groups": all_fail,
            "total_trajectories": total_trajs,
            "mean_pass_rate": round(total_passes / max(total_trajs, 1), 4),
            "actor_models": actors,
        }
