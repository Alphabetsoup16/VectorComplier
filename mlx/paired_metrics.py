"""Deterministic M3 paired statistics shared by both cloud evaluators."""

from __future__ import annotations

import math
import random
from collections import defaultdict
from typing import Any


def _family_bootstrap_ci(
    items: list[tuple[str, float]], *, n_resamples: int = 2000, seed: int = 11
) -> dict[str, float]:
    if not items:
        return {"micro_mean": 0.0, "micro_ci95_low": 0.0, "micro_ci95_high": 0.0, "macro_mean": 0.0}
    by_fam: dict[str, list[float]] = defaultdict(list)
    for fam, v in items:
        by_fam[fam].append(v)
    fams = sorted(by_fam.keys())
    k = len(fams)
    micro = sum(v for _, v in items) / len(items)
    macro = sum(sum(by_fam[f]) / len(by_fam[f]) for f in fams) / k
    rng = random.Random(seed)
    bm, bmac = [], []
    for _ in range(n_resamples):
        chosen = [fams[rng.randrange(k)] for _ in range(k)]
        vs = [v for f in chosen for v in by_fam[f]]
        fms = [sum(by_fam[f]) / len(by_fam[f]) for f in chosen]
        bm.append(sum(vs) / len(vs))
        bmac.append(sum(fms) / len(fms))
    bm.sort()
    bmac.sort()
    lo, hi = int(0.025 * n_resamples), min(n_resamples - 1, int(0.975 * n_resamples))
    return {
        "micro_mean": round(micro, 5),
        "micro_ci95_low": round(bm[lo], 5),
        "micro_ci95_high": round(bm[hi], 5),
        "macro_mean": round(macro, 5),
        "macro_ci95_low": round(bmac[lo], 5),
        "macro_ci95_high": round(bmac[hi], 5),
        "n_items": len(items),
        "n_families": k,
    }


def _mcnemar_exact(a: list[bool], b: list[bool]) -> dict[str, Any]:
    ao = sum(1 for x, y in zip(a, b, strict=True) if x and not y)
    bo = sum(1 for x, y in zip(a, b, strict=True) if y and not x)
    n = ao + bo
    if n == 0:
        p = 1.0
    else:
        k = min(ao, bo)
        p = min(1.0, 2.0 * sum(math.comb(n, i) for i in range(k + 1)) / (2**n))
    return {"a_only_wins": ao, "b_only_wins": bo, "exact_p": round(p, 6)}


def _paired_acc_delta_ci(
    fams: list[str], a: list[bool], b: list[bool], *, n_resamples: int = 2000, seed: int = 11
) -> dict[str, float]:
    by_fam: dict[str, list[float]] = defaultdict(list)
    for f, x, y in zip(fams, a, b, strict=True):
        by_fam[f].append((1.0 if x else 0.0) - (1.0 if y else 0.0))
    flist = sorted(by_fam.keys())
    k = len(flist)
    point = sum((1.0 if x else 0.0) - (1.0 if y else 0.0) for x, y in zip(a, b, strict=True)) / max(
        1, len(a)
    )
    rng = random.Random(seed)
    boots = []
    for _ in range(n_resamples):
        chosen = [flist[rng.randrange(k)] for _ in range(k)]
        vals = [v for f in chosen for v in by_fam[f]]
        boots.append(sum(vals) / len(vals))
    boots.sort()
    return {
        "delta_pp": round(point * 100.0, 3),
        "ci95_low_pp": round(boots[int(0.025 * n_resamples)] * 100.0, 3),
        "ci95_high_pp": round(boots[min(n_resamples - 1, int(0.975 * n_resamples))] * 100.0, 3),
    }


def _paired_latency_ratio_ci(
    base_ms: list[float], cand_ms: list[float], *, n_resamples: int = 2000, seed: int = 11
) -> dict[str, float]:
    def _med(xs: list[float]) -> float:
        s = sorted(xs)
        n = len(s)
        return s[n // 2] if n % 2 else 0.5 * (s[n // 2 - 1] + s[n // 2])

    n = len(base_ms)
    denom = _med(cand_ms)
    point = (_med(base_ms) / denom) if denom > 0 else 0.0
    rng = random.Random(seed)
    ratios = []
    for _ in range(n_resamples):
        idxs = [rng.randrange(n) for _ in range(n)]
        bm = _med([base_ms[i] for i in idxs])
        cm = _med([cand_ms[i] for i in idxs])
        ratios.append(bm / cm if cm > 0 else 0.0)
    ratios.sort()
    return {
        "ratio": round(point, 4),
        "ci95_low": round(ratios[int(0.025 * n_resamples)], 4),
        "ci95_high": round(ratios[min(n_resamples - 1, int(0.975 * n_resamples))], 4),
    }
