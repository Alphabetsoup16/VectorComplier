"""CPU-only discriminating probe selector, mutation audit, and behavioral dedup.

Reproduces the Issue #12 CPU pilot (150 B1/B2 rules, 900 mutations) using only
the Python 3.10+ standard library, and exposes reusable helpers for compiler-guided
counterexample selection and behavioral deduplication.

No model weights, training rows, hidden cases, or external dependencies are used.
"""

from __future__ import annotations

import json
import operator
from collections import defaultdict
from collections.abc import Callable, Iterable, Sequence
from itertools import combinations, product
from typing import Any

TESTS: dict[str, list[tuple[list[int], int]]] = {
    "B1": [
        ([0, 10, 20, 30, 40], 30),
        ([255, 128, 64, 32, 16, 8], 0),
        ([5, 5, 5, 5], 50),
        ([97, 98, 99, 100, 101, 102, 103], 100),
        ([1, 200, 3, 201, 4, 202], 128),
        ([42], 254),
        ([0, 0, 127, 128, 255, 1, 2, 3], 5),
    ],
    "B2": [
        ([1, 2, 3, 4, 5], 0),
        ([-10, 5, 20, -3, 15, 0], -5),
        ([100, 200, 50, 300], 100),
        ([7, 7, 7, 7], 7),
        ([-5, -20, -1, -100], -10),
        ([42, 0, -42, 17, 99, 3], 10),
        ([12], 0),
    ],
}

RuleSpec = tuple[str, int, int]
SliceCase = tuple[list[int], int]


def specs(bucket: str) -> Iterable[RuleSpec]:
    """Enumerate (predicate, coefficient, constant) variants for B1 or B2."""
    for pred in ("gt", "lt", "ge", "le", "eq", "ne"):
        if bucket == "B1":
            for b in (0, 1, 5):
                for m in range(1, 5):
                    yield pred, m, b
                    if m <= 2:
                        yield pred, 0, m + b
        else:
            for m in (1, 2, 3, 5):
                yield pred, m, 0
                yield pred, 0, m


def run_rule(spec: RuleSpec, case: SliceCase) -> int:
    pred, m, b = spec
    xs, t = case
    return sum(m * x + b for x in xs if getattr(operator, pred)(x, t))


def generate_plausible_mutations(case: SliceCase) -> list[SliceCase]:
    """Generate the 6 plausible off-by-one / slice-truncation mutations from Issue #12."""
    xs, t = case
    return [
        (xs[1:], t),
        (xs[:-1], t),
        (xs[:1], t),
        (xs, t + 1),
        (xs, t - 1),
        (xs[::2], t),
    ]


def select_discriminating_probes(
    rules: Sequence[Any],
    candidate_cases: Sequence[Any],
    eval_fn: Callable[[Any, Any], Any],
) -> tuple[list[int], list[tuple[Any, Any]]]:
    """Greedy set-cover choosing case indices that separate distinct rules."""
    pairs = list(combinations(rules, 2))
    uncovered = list(pairs)
    chosen: list[int] = []
    # Precompute outputs per (rule_idx, case_idx) to keep selection fast.
    outputs = [[eval_fn(r, c) for c in candidate_cases] for r in rules]
    pair_idxs = list(combinations(range(len(rules)), 2))
    uncov_idxs = list(pair_idxs)
    while uncov_idxs:
        best_cost = len(uncov_idxs)
        best_ci = -1
        for ci in range(len(candidate_cases)):
            cost = sum(1 for a, b in uncov_idxs if outputs[a][ci] == outputs[b][ci])
            if cost < best_cost:
                best_cost = cost
                best_ci = ci
        if best_ci < 0:
            break
        chosen.append(best_ci)
        uncov_idxs = [(a, b) for a, b in uncov_idxs if outputs[a][best_ci] == outputs[b][best_ci]]
    uncovered = [(rules[a], rules[b]) for a, b in uncov_idxs]
    return chosen, uncovered


def behavioral_dedup_groups(
    items: Sequence[Any],
    eval_fn: Callable[[Any, Any], Any],
    probe_cases: Sequence[Any],
) -> list[list[Any]]:
    """Group items with identical output vectors across ``probe_cases``."""
    buckets: dict[tuple[Any, ...], list[Any]] = defaultdict(list)
    for item in items:
        sig = tuple(eval_fn(item, c) for c in probe_cases)
        buckets[sig].append(item)
    return list(buckets.values())


def audit(bucket: str) -> dict[str, Any]:
    """Run the reproducible CPU pilot for one bucket (B1 or B2)."""
    rows = list(specs(bucket))
    unique = sorted(set(rows))
    probes: list[SliceCase] = [([x], t) for x, t in product(range(5), repeat=2)]
    family_tests = TESTS[bucket]
    pairs = list(combinations(unique, 2))

    def _same(pair: tuple[RuleSpec, RuleSpec], case: SliceCase) -> bool:
        return run_rule(pair[0], case) == run_rule(pair[1], case)

    chosen, collisions = select_discriminating_probes(unique, family_tests, run_rule)
    extra, miss = select_discriminating_probes(unique, probes, run_rule)
    assert not miss
    assert len(chosen) == 2 and not collisions

    first_two = sum(all(_same(pair, c) for c in family_tests[:2]) for pair in pairs)
    executions = sum(
        2 + 5 * all(run_rule(a, family_tests[i]) == run_rule(b, family_tests[i]) for i in chosen)
        for a in unique
        for b in unique
    )

    mut_fails: list[set[int]] = []
    for spec in unique:
        for mut_idx in range(6):
            failures = {
                i
                for i, case in enumerate(family_tests)
                if run_rule(spec, case)
                != run_rule(spec, generate_plausible_mutations(case)[mut_idx])
            }
            mut_fails.append(failures)

    def _caught(ids: Sequence[int]) -> int:
        return sum(bool(f.intersection(ids)) for f in mut_fails)

    joint = max(
        (
            ids
            for ids in combinations(range(len(family_tests)), 2)
            if all(any(not _same(pair, family_tests[i]) for i in ids) for pair in pairs)
        ),
        key=_caught,
    )
    return {
        "bucket": bucket,
        "template_variants": len(rows),
        "distinct_rules": len(unique),
        "rules_per_underspecified_steps_phrase": len(unique) // 6,
        "pairs": len(pairs),
        "unseparated_by_first_two": first_two,
        "unseparated_by_seven": len(collisions),
        "full_case_calls": len(family_tests) * len(unique) ** 2,
        "screened_case_calls": executions,
        "greedy_existing_indices": chosen,
        "joint_indices": list(joint),
        "mutations": len(mut_fails),
        "detected_full": _caught(range(len(family_tests))),
        "detected_first_two": _caught([0, 1]),
        "detected_greedy": _caught(chosen),
        "detected_joint": _caught(joint),
        "singleton_panel": [probes[i] for i in extra],
        "unseparated_by_panel": len(miss),
    }


def main() -> None:
    results = {bucket: audit(bucket) for bucket in TESTS}
    print(json.dumps(results, indent=2))


if __name__ == "__main__":
    main()
