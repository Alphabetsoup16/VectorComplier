"""Shared Failure Replay Harness for VectorCompiler repair loops (Issue #23 Phase 1).

Pure-stdlib versioned JSON store, deterministic witness shrinking, witness-first
verification with mandatory full revalidation, strict partition isolation, and
strategy comparison helpers.
"""

from __future__ import annotations

import json
import math
import random
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Literal

FAILURE_REPLAY_SCHEMA_VERSION = 1

EvidenceStatus = Literal[
    "untested",
    "observed_probes",
    "contract_tested",
    "differential_verified",
    "formal_proved",
    "failed",
]

VALID_EVIDENCE_STATUSES: tuple[EvidenceStatus, ...] = (
    "untested",
    "observed_probes",
    "contract_tested",
    "differential_verified",
    "formal_proved",
    "failed",
)

_EVIDENCE_RANK: dict[str, int] = {
    "formal_proved": 5,
    "differential_verified": 4,
    "contract_tested": 3,
    "observed_probes": 2,
    "untested": 1,
    "failed": 0,
}

_PASSING_EVIDENCE_STATUSES: frozenset[str] = frozenset(
    {"observed_probes", "contract_tested", "differential_verified", "formal_proved"}
)

DEFAULT_FORBIDDEN_SHARED_TAGS: tuple[str, ...] = (
    "hidden",
    "sealed",
    "benchmark",
    "holdout",
    "private_test",
    "eval_only",
)

ISSUE23_BUG_FAMILIES: tuple[str, ...] = (
    "swapped_args",
    "wrong_comparison",
    "rounding_truncation",
    "i32_overflow",
    "off_by_one_loop_bound",
    "out_of_range_memory",
)


class ReplayStoreCapacityError(ValueError):
    """Raised when adding a record would violate a store hard cap."""


class ReplayIsolationError(ValueError):
    """Raised when benchmark/hidden-case data attempts to enter shared replay memory."""


def _is_restricted_tag(value: str, forbidden_markers: Sequence[str]) -> str | None:
    lowered = value.lower()
    for marker in forbidden_markers:
        if marker.lower() in lowered:
            return marker
    return None


def _json_clone(value: Any) -> Any:
    return json.loads(json.dumps(value))


@dataclass(frozen=True, slots=True)
class ReplayEvidence:
    """Shared verification-evidence summary attached to replay records and checks."""

    status: EvidenceStatus
    tests_total: int
    tests_passed: int
    checker_version: str
    test_set_id: str
    assumptions: tuple[str, ...] = ()

    def __post_init__(self) -> None:
        if self.status not in VALID_EVIDENCE_STATUSES:
            raise ValueError(
                f"Invalid evidence status {self.status!r}; expected one of {VALID_EVIDENCE_STATUSES}"
            )
        if self.tests_total < 0 or self.tests_passed < 0:
            raise ValueError("tests_total and tests_passed must be >= 0")
        if self.tests_passed > self.tests_total:
            raise ValueError(
                f"tests_passed ({self.tests_passed}) cannot exceed tests_total ({self.tests_total})"
            )
        if not self.checker_version:
            raise ValueError("checker_version must be non-empty")
        if not self.test_set_id:
            raise ValueError("test_set_id must be non-empty")
        if not isinstance(self.assumptions, tuple):
            object.__setattr__(self, "assumptions", tuple(str(a) for a in self.assumptions))

    @property
    def all_passed(self) -> bool:
        return (
            self.status in _PASSING_EVIDENCE_STATUSES
            and self.tests_total > 0
            and self.tests_passed == self.tests_total
        )

    def to_dict(self) -> dict[str, Any]:
        return {
            "status": self.status,
            "tests_total": self.tests_total,
            "tests_passed": self.tests_passed,
            "checker_version": self.checker_version,
            "test_set_id": self.test_set_id,
            "assumptions": list(self.assumptions),
        }

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> ReplayEvidence:
        return cls(
            status=data["status"],
            tests_total=int(data["tests_total"]),
            tests_passed=int(data["tests_passed"]),
            checker_version=str(data["checker_version"]),
            test_set_id=str(data["test_set_id"]),
            assumptions=tuple(str(a) for a in data.get("assumptions", ())),
        )


@dataclass(frozen=True, slots=True)
class FailureReplayRecord:
    """Versioned replay entry capturing one failure witness and repair attempt."""

    record_id: str
    partition: str
    program_sha256: str
    contract_id: str
    semantic_tag: str
    checker_version: str
    input_domain: dict[str, Any]
    failure_stage: str
    bug_family: str
    minimized_witness: dict[str, Any]
    edit_attempted: str
    outcome: str
    cost_ms: float
    evidence: ReplayEvidence

    def __post_init__(self) -> None:
        for field_name in (
            "record_id",
            "partition",
            "program_sha256",
            "contract_id",
            "semantic_tag",
            "checker_version",
            "failure_stage",
            "bug_family",
            "edit_attempted",
            "outcome",
        ):
            val = getattr(self, field_name)
            if not isinstance(val, str) or not val:
                raise ValueError(f"{field_name} must be a non-empty string")
        if not math.isfinite(self.cost_ms) or self.cost_ms < 0.0:
            raise ValueError(f"cost_ms must be finite and >= 0, got {self.cost_ms!r}")
        object.__setattr__(self, "input_domain", _json_clone(dict(self.input_domain)))
        object.__setattr__(self, "minimized_witness", _json_clone(dict(self.minimized_witness)))

    @property
    def dedup_key(self) -> tuple[str, str, str, str]:
        return (self.partition, self.program_sha256, self.failure_stage, self.edit_attempted)

    def to_dict(self) -> dict[str, Any]:
        return {
            "record_id": self.record_id,
            "partition": self.partition,
            "program_sha256": self.program_sha256,
            "contract_id": self.contract_id,
            "semantic_tag": self.semantic_tag,
            "checker_version": self.checker_version,
            "input_domain": _json_clone(self.input_domain),
            "failure_stage": self.failure_stage,
            "bug_family": self.bug_family,
            "minimized_witness": _json_clone(self.minimized_witness),
            "edit_attempted": self.edit_attempted,
            "outcome": self.outcome,
            "cost_ms": self.cost_ms,
            "evidence": self.evidence.to_dict(),
        }

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> FailureReplayRecord:
        return cls(
            record_id=str(data["record_id"]),
            partition=str(data["partition"]),
            program_sha256=str(data["program_sha256"]),
            contract_id=str(data["contract_id"]),
            semantic_tag=str(data["semantic_tag"]),
            checker_version=str(data["checker_version"]),
            input_domain=dict(data.get("input_domain") or {}),
            failure_stage=str(data["failure_stage"]),
            bug_family=str(data["bug_family"]),
            minimized_witness=dict(data.get("minimized_witness") or {}),
            edit_attempted=str(data["edit_attempted"]),
            outcome=str(data["outcome"]),
            cost_ms=float(data["cost_ms"]),
            evidence=ReplayEvidence.from_dict(data["evidence"]),
        )


class FailureReplayStore:
    """Bounded, deduplicated, partition-isolated replay store with versioned JSON I/O."""

    def __init__(
        self,
        *,
        max_entries: int = 1024,
        max_bytes: int = 2 * 1024 * 1024,
        max_attempts: int = 16,
        forbidden_shared_tags: Sequence[str] = DEFAULT_FORBIDDEN_SHARED_TAGS,
    ) -> None:
        if max_entries < 1:
            raise ValueError(f"max_entries must be >= 1, got {max_entries}")
        if max_bytes < 64:
            raise ValueError(f"max_bytes must be >= 64, got {max_bytes}")
        if max_attempts < 1:
            raise ValueError(f"max_attempts must be >= 1, got {max_attempts}")
        self.max_entries = int(max_entries)
        self.max_bytes = int(max_bytes)
        self.max_attempts = int(max_attempts)
        self.forbidden_shared_tags: tuple[str, ...] = tuple(str(t) for t in forbidden_shared_tags)

        self._records: list[FailureReplayRecord] = []
        self._by_dedup_key: dict[tuple[str, str, str, str], FailureReplayRecord] = {}
        self._by_partition: dict[str, list[FailureReplayRecord]] = {}
        self._by_contract_sem: dict[tuple[str, str, str], list[FailureReplayRecord]] = {}
        self._total_bytes: int = 0

    def __len__(self) -> int:
        return len(self._records)

    @property
    def total_bytes(self) -> int:
        return self._total_bytes

    def _check_isolation(self, record: FailureReplayRecord) -> None:
        for field_name, value in (
            ("partition", record.partition),
            ("semantic_tag", record.semantic_tag),
            ("evidence.test_set_id", record.evidence.test_set_id),
        ):
            hit = _is_restricted_tag(value, self.forbidden_shared_tags)
            if hit is not None:
                raise ReplayIsolationError(
                    f"Refusing record {record.record_id!r}: {field_name}={value!r} "
                    f"contains restricted benchmark/hidden marker {hit!r}"
                )

    def _record_size_bytes(self, record: FailureReplayRecord) -> int:
        return len(json.dumps(record.to_dict(), sort_keys=True, separators=(",", ":")).encode())

    def add(self, record: FailureReplayRecord) -> bool:
        """Insert a record if non-duplicate; returns ``True`` if inserted, ``False`` if deduped."""
        self._check_isolation(record)
        key = record.dedup_key
        if key in self._by_dedup_key:
            return False
        if len(self._records) >= self.max_entries:
            raise ReplayStoreCapacityError(
                f"Replay store entry cap reached ({self.max_entries}); refusing {record.record_id!r}"
            )
        rec_bytes = self._record_size_bytes(record)
        if self._total_bytes + rec_bytes > self.max_bytes:
            raise ReplayStoreCapacityError(
                f"Replay store byte cap exceeded ({self._total_bytes + rec_bytes} > {self.max_bytes})"
            )
        self._records.append(record)
        self._by_dedup_key[key] = record
        self._by_partition.setdefault(record.partition, []).append(record)
        self._by_contract_sem.setdefault(
            (record.partition, record.contract_id, record.semantic_tag), []
        ).append(record)
        self._total_bytes += rec_bytes
        return True

    def query(
        self,
        *,
        partition: str,
        contract_id: str | None = None,
        semantic_tag: str | None = None,
        failure_stage: str | None = None,
        bug_family: str | None = None,
    ) -> list[FailureReplayRecord]:
        """Return records strictly isolated to ``partition``."""
        if contract_id is not None and semantic_tag is not None:
            pool = self._by_contract_sem.get((partition, contract_id, semantic_tag), [])
        else:
            pool = self._by_partition.get(partition, [])
        out: list[FailureReplayRecord] = []
        for rec in pool:
            if rec.partition != partition:
                continue
            if contract_id is not None and rec.contract_id != contract_id:
                continue
            if semantic_tag is not None and rec.semantic_tag != semantic_tag:
                continue
            if failure_stage is not None and rec.failure_stage != failure_stage:
                continue
            if bug_family is not None and rec.bug_family != bug_family:
                continue
            out.append(rec)
        return out

    def rank_edits(
        self,
        *,
        partition: str,
        contract_id: str,
        semantic_tag: str,
        failure_stage: str,
        bug_family: str | None = None,
        limit: int | None = None,
    ) -> list[FailureReplayRecord]:
        """Rank prior replay records inside ``partition`` for edit selection."""
        cap = self.max_attempts if limit is None else min(max(0, int(limit)), self.max_attempts)
        if cap == 0:
            return []
        pool = self.query(partition=partition, contract_id=contract_id, semantic_tag=semantic_tag)

        def _score(rec: FailureReplayRecord) -> tuple[int, int, int, int, float, str]:
            fixed_score = 1 if rec.outcome == "fixed" else 0
            stage_match = 1 if rec.failure_stage == failure_stage else 0
            family_match = 1 if (bug_family is not None and rec.bug_family == bug_family) else 0
            ev_rank = _EVIDENCE_RANK.get(rec.evidence.status, 0)
            return (
                -fixed_score,
                -family_match,
                -stage_match,
                -ev_rank,
                rec.cost_ms,
                rec.edit_attempted,
            )

        ranked = sorted(pool, key=_score)
        return ranked[:cap]

    def to_dict(self) -> dict[str, Any]:
        return {
            "schema_version": FAILURE_REPLAY_SCHEMA_VERSION,
            "config": {
                "max_entries": self.max_entries,
                "max_bytes": self.max_bytes,
                "max_attempts": self.max_attempts,
                "forbidden_shared_tags": list(self.forbidden_shared_tags),
            },
            "records": [r.to_dict() for r in self._records],
        }

    def save(self, path: str | Path) -> Path:
        dest = Path(path)
        payload = json.dumps(self.to_dict(), indent=2, sort_keys=True) + "\n"
        encoded_len = len(payload.encode("utf-8"))
        if encoded_len > self.max_bytes + 4096:
            raise ReplayStoreCapacityError(
                f"Serialized replay store ({encoded_len} bytes) exceeds cap"
            )
        dest.parent.mkdir(parents=True, exist_ok=True)
        dest.write_text(payload, encoding="utf-8")
        return dest

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> FailureReplayStore:
        version = int(data.get("schema_version", -1))
        if version != FAILURE_REPLAY_SCHEMA_VERSION:
            raise ValueError(
                f"Unsupported failure replay schema_version={version}; "
                f"expected {FAILURE_REPLAY_SCHEMA_VERSION}"
            )
        cfg = data.get("config") or {}
        store = cls(
            max_entries=int(cfg.get("max_entries", 1024)),
            max_bytes=int(cfg.get("max_bytes", 2 * 1024 * 1024)),
            max_attempts=int(cfg.get("max_attempts", 16)),
            forbidden_shared_tags=tuple(
                cfg.get("forbidden_shared_tags", DEFAULT_FORBIDDEN_SHARED_TAGS)
            ),
        )
        for raw_rec in data.get("records", []):
            store.add(FailureReplayRecord.from_dict(raw_rec))
        return store

    @classmethod
    def load(cls, path: str | Path) -> FailureReplayStore:
        raw = json.loads(Path(path).read_text(encoding="utf-8"))
        return cls.from_dict(raw)


def _int_candidates(value: int) -> list[int]:
    if value == 0:
        return []
    cands: list[int] = [0]
    if value < 0:
        cands.append(-value)
    cur = value
    while True:
        nxt = int(cur / 2)
        if nxt == cur or nxt == 0:
            break
        cands.append(nxt)
        cur = nxt
    if value > 0 and value - 1 not in cands:
        cands.append(value - 1)
    elif value < 0 and value + 1 not in cands:
        cands.append(value + 1)
    # Deterministic order: smallest magnitude first, non-negative preferred on ties.
    deduped = list(dict.fromkeys(cands))
    deduped.sort(key=lambda x: (abs(x), 0 if x >= 0 else 1, x))
    return deduped


def _prefix_candidates(length: int) -> list[int]:
    if length <= 0:
        return []
    cands: list[int] = [0]
    half = length // 2
    while half > 0:
        cands.append(half)
        half //= 2
    if length - 1 not in cands:
        cands.append(length - 1)
    return sorted(set(cands))


def _shrink_value(
    value: Any,
    replace_and_check: Callable[[Any], bool],
    steps_left: list[int],
) -> Any:
    if steps_left[0] <= 0:
        return value
    if isinstance(value, bool):
        if value and steps_left[0] > 0:
            steps_left[0] -= 1
            if replace_and_check(False):
                return False
        return value
    if isinstance(value, int):
        cur = value
        improved = True
        while improved and steps_left[0] > 0:
            improved = False
            for cand in _int_candidates(cur):
                if abs(cand) > abs(cur) or (abs(cand) == abs(cur) and cand >= cur):
                    continue
                steps_left[0] -= 1
                if replace_and_check(cand):
                    cur = cand
                    improved = True
                    break
                if steps_left[0] <= 0:
                    break
        return cur
    if isinstance(value, (bytes, bytearray)):
        raw = bytes(value)
        cur_b = raw
        for plen in _prefix_candidates(len(cur_b)):
            if steps_left[0] <= 0:
                break
            cand_b = cur_b[:plen]
            steps_left[0] -= 1
            if replace_and_check(cand_b if isinstance(value, bytes) else bytearray(cand_b)):
                cur_b = cand_b
                break
        if len(cur_b) > 0:
            buf = bytearray(cur_b)
            for idx in range(len(buf)):
                if steps_left[0] <= 0:
                    break
                orig = buf[idx]
                for b_cand in _int_candidates(orig):
                    if b_cand < 0 or b_cand >= orig:
                        continue
                    buf[idx] = b_cand
                    steps_left[0] -= 1
                    test_val: bytes | bytearray = (
                        bytes(buf) if isinstance(value, bytes) else bytearray(buf)
                    )
                    if replace_and_check(test_val):
                        orig = b_cand
                    else:
                        buf[idx] = orig
                    if steps_left[0] <= 0:
                        break
            cur_b = bytes(buf)
        return cur_b if isinstance(value, bytes) else bytearray(cur_b)
    if isinstance(value, str):
        cur_s = value
        for plen in _prefix_candidates(len(cur_s)):
            if steps_left[0] <= 0:
                break
            steps_left[0] -= 1
            if replace_and_check(cur_s[:plen]):
                cur_s = cur_s[:plen]
                break
        return cur_s
    if isinstance(value, (list, tuple)):
        is_tuple = isinstance(value, tuple)
        cur_seq: list[Any] = list(value)
        for plen in _prefix_candidates(len(cur_seq)):
            if steps_left[0] <= 0:
                break
            cand_seq = cur_seq[:plen]
            steps_left[0] -= 1
            if replace_and_check(tuple(cand_seq) if is_tuple else cand_seq):
                cur_seq = cand_seq
                break
        for idx in range(len(cur_seq)):
            if steps_left[0] <= 0:
                break

            def _replace_elem(new_elem: Any, _idx: int = idx) -> bool:
                trial = list(cur_seq)
                trial[_idx] = new_elem
                return replace_and_check(tuple(trial) if is_tuple else trial)

            cur_seq[idx] = _shrink_value(cur_seq[idx], _replace_elem, steps_left)
        return tuple(cur_seq) if is_tuple else cur_seq
    return value


def shrink_witness(
    args: Sequence[Any],
    fails_fn: Callable[[tuple[Any, ...]], Any],
    *,
    domain_check: Callable[[tuple[Any, ...]], bool] | None = None,
    max_steps: int = 200,
) -> tuple[Any, ...]:
    """Deterministically shrink a failing input tuple preserving domain and failure category.

    ``fails_fn`` may return a ``bool`` or a failure-category string (or ``None``/``False``
    when the input passes). Shrinking accepts a candidate only if ``domain_check`` passes
    and ``fails_fn(cand)`` equals the initial failure signature.
    """
    if max_steps < 1:
        raise ValueError(f"max_steps must be >= 1, got {max_steps}")
    cur = tuple(args)
    if domain_check is not None and not domain_check(cur):
        raise ValueError("Initial witness violates domain_check")
    initial_sig = fails_fn(cur)
    if not initial_sig:
        raise ValueError("Initial witness does not fail fails_fn")

    steps_left = [int(max_steps)]

    def _matches(cand: tuple[Any, ...]) -> bool:
        if domain_check is not None and not domain_check(cand):
            return False
        return bool(fails_fn(cand) == initial_sig)

    for pass_idx in range(3):
        del pass_idx
        before = repr(cur)
        for i in range(len(cur)):
            if steps_left[0] <= 0:
                break

            def _replace_arg(new_val: Any, _i: int = i, _cur: tuple[Any, ...] = cur) -> bool:
                trial = list(_cur)
                trial[_i] = new_val
                return _matches(tuple(trial))

            shrunk_i = _shrink_value(cur[i], _replace_arg, steps_left)
            trial_list = list(cur)
            trial_list[i] = shrunk_i
            cur = tuple(trial_list)
        # Paired shrink for equal integer arguments (e.g. boundary x == threshold).
        for i in range(len(cur)):
            if steps_left[0] <= 0:
                break
            vi = cur[i]
            if isinstance(vi, bool) or not isinstance(vi, int) or vi == 0:
                continue
            for j in range(i + 1, len(cur)):
                if steps_left[0] <= 0:
                    break
                if cur[j] == vi and not isinstance(cur[j], bool):
                    for cand in _int_candidates(vi):
                        if abs(cand) >= abs(vi):
                            continue
                        trial_pair = list(cur)
                        trial_pair[i] = cand
                        trial_pair[j] = cand
                        steps_left[0] -= 1
                        if _matches(tuple(trial_pair)):
                            cur = tuple(trial_pair)
                            vi = cand
                            break
                        if steps_left[0] <= 0:
                            break
        if repr(cur) == before or steps_left[0] <= 0:
            break
    return cur


@dataclass(frozen=True, slots=True)
class ReplayCheckResult:
    """Outcome of witness-first verification with mandatory full revalidation."""

    accepted: bool
    fast_rejected: bool
    witness_checked: bool
    witness_passed: bool | None
    reused_expected: bool
    full_suite_ran: bool
    evidence: ReplayEvidence
    reason: str

    def to_dict(self) -> dict[str, Any]:
        return {
            "accepted": self.accepted,
            "fast_rejected": self.fast_rejected,
            "witness_checked": self.witness_checked,
            "witness_passed": self.witness_passed,
            "reused_expected": self.reused_expected,
            "full_suite_ran": self.full_suite_ran,
            "evidence": self.evidence.to_dict(),
            "reason": self.reason,
        }


def replay_witness_first(
    candidate: Any,
    *,
    witness: FailureReplayRecord | Mapping[str, Any],
    contract_id: str,
    semantic_tag: str,
    checker_version: str,
    run_one: Callable[[Any, dict[str, Any]], Any],
    run_full_suite: Callable[[Any], ReplayEvidence],
) -> ReplayCheckResult:
    """Test ONE matching cheap witness before running the full public suite.

    Reuses the cached ``expected`` value ONLY when both ``contract_id`` and
    ``semantic_tag`` match identically. NEVER accepts a candidate from the witness
    alone: any witness-passing (or witness-skipped) candidate ALWAYS runs
    ``run_full_suite`` before acceptance.
    """
    if isinstance(witness, FailureReplayRecord):
        w_contract = witness.contract_id
        w_semantic = witness.semantic_tag
        w_payload = _json_clone(witness.minimized_witness)
    else:
        w_contract = str(witness.get("contract_id", ""))
        w_semantic = str(witness.get("semantic_tag", ""))
        w_payload = _json_clone(dict(witness.get("minimized_witness", witness)))

    can_reuse_expected = (
        bool(contract_id)
        and bool(semantic_tag)
        and w_contract == contract_id
        and w_semantic == semantic_tag
        and "expected" in w_payload
        and "args" in w_payload
    )

    if can_reuse_expected:
        actual = run_one(candidate, w_payload)
        expected = w_payload["expected"]
        passed = (type(actual) is type(expected)) and (actual == expected)
        if not passed:
            return ReplayCheckResult(
                accepted=False,
                fast_rejected=True,
                witness_checked=True,
                witness_passed=False,
                reused_expected=True,
                full_suite_ran=False,
                evidence=ReplayEvidence(
                    status="failed",
                    tests_total=1,
                    tests_passed=0,
                    checker_version=checker_version,
                    test_set_id="witness_fast_reject",
                    assumptions=(f"reused_expected:{contract_id}:{semantic_tag}",),
                ),
                reason="witness_mismatch_fast_reject",
            )
        witness_checked = True
        witness_passed: bool | None = True
    else:
        witness_checked = False
        witness_passed = None

    full_evidence = run_full_suite(candidate)
    accepted = full_evidence.all_passed
    reason = "full_suite_passed" if accepted else "full_suite_failed"
    return ReplayCheckResult(
        accepted=accepted,
        fast_rejected=False,
        witness_checked=witness_checked,
        witness_passed=witness_passed,
        reused_expected=can_reuse_expected,
        full_suite_ran=True,
        evidence=full_evidence,
        reason=reason,
    )


@dataclass(frozen=True, slots=True)
class RepairTaskSpec:
    """Single deterministic repair-benchmark task for ``compare_repair_strategies``."""

    task_id: str
    partition: str
    contract_id: str
    semantic_tag: str
    failure_stage: str
    bug_family: str
    checker_version: str
    candidate_edits: tuple[str, ...]
    apply_and_run_one: Callable[[str, dict[str, Any]], Any]
    apply_and_run_full: Callable[[str], ReplayEvidence]
    witness: FailureReplayRecord | Mapping[str, Any] | None = None
    expected_passing_edits: frozenset[str] = field(default_factory=frozenset)


def _run_strategy_on_task(
    task: RepairTaskSpec,
    ordered_edits: Sequence[str],
    *,
    max_attempts: int,
    use_witness_first: bool,
    audit_false_rejections: bool,
) -> dict[str, Any]:
    attempts = 0
    full_checks = 0
    false_rejections = 0
    near_match_regressions = 0
    solved = False
    chosen_edit: str | None = None

    for edit in ordered_edits[:max_attempts]:
        attempts += 1
        if use_witness_first and task.witness is not None:
            res = replay_witness_first(
                edit,
                witness=task.witness,
                contract_id=task.contract_id,
                semantic_tag=task.semantic_tag,
                checker_version=task.checker_version,
                run_one=task.apply_and_run_one,
                run_full_suite=task.apply_and_run_full,
            )
            if res.full_suite_ran:
                full_checks += 1
            if res.fast_rejected and audit_false_rejections:
                audit_ev = task.apply_and_run_full(edit)
                if audit_ev.all_passed:
                    false_rejections += 1
            if res.witness_passed and not res.accepted:
                near_match_regressions += 1
            if res.accepted:
                solved = True
                chosen_edit = edit
                break
        else:
            full_checks += 1
            ev = task.apply_and_run_full(edit)
            if ev.all_passed:
                solved = True
                chosen_edit = edit
                break
            if attempts == 1 and task.witness is not None:
                # Track if top-ranked edit regressed on a near-match task.
                near_match_regressions += 1

    return {
        "task_id": task.task_id,
        "solved": solved,
        "chosen_edit": chosen_edit,
        "attempts": attempts,
        "full_checks": full_checks,
        "false_rejections": false_rejections,
        "near_match_regressions": near_match_regressions,
    }


def compare_repair_strategies(
    tasks: Sequence[RepairTaskSpec],
    *,
    store: FailureReplayStore,
    max_attempts: int | None = None,
    seed: int = 0,
    audit_false_rejections: bool = True,
) -> dict[str, Any]:
    """Compare existing order, random compatible edits, and ranked replay at equal budget."""
    budget = store.max_attempts if max_attempts is None else int(max_attempts)
    if budget < 1:
        raise ValueError(f"max_attempts must be >= 1, got {budget}")

    rng = random.Random(seed)
    per_strategy: dict[str, list[dict[str, Any]]] = {
        "existing_order": [],
        "random_compatible": [],
        "ranked_replay": [],
    }

    for task in tasks:
        base_edits = list(task.candidate_edits)
        shuffled = list(base_edits)
        rng.shuffle(shuffled)

        ranked_recs = store.rank_edits(
            partition=task.partition,
            contract_id=task.contract_id,
            semantic_tag=task.semantic_tag,
            failure_stage=task.failure_stage,
            bug_family=task.bug_family,
            limit=budget,
        )
        prioritized: list[str] = []
        seen: set[str] = set()
        for rec in ranked_recs:
            if (
                rec.outcome == "fixed"
                and rec.edit_attempted in base_edits
                and rec.edit_attempted not in seen
            ):
                prioritized.append(rec.edit_attempted)
                seen.add(rec.edit_attempted)
        for edit in base_edits:
            if edit not in seen:
                prioritized.append(edit)
                seen.add(edit)

        per_strategy["existing_order"].append(
            _run_strategy_on_task(
                task,
                base_edits,
                max_attempts=budget,
                use_witness_first=False,
                audit_false_rejections=audit_false_rejections,
            )
        )
        per_strategy["random_compatible"].append(
            _run_strategy_on_task(
                task,
                shuffled,
                max_attempts=budget,
                use_witness_first=False,
                audit_false_rejections=audit_false_rejections,
            )
        )
        per_strategy["ranked_replay"].append(
            _run_strategy_on_task(
                task,
                prioritized,
                max_attempts=budget,
                use_witness_first=True,
                audit_false_rejections=audit_false_rejections,
            )
        )

    baseline_rows = per_strategy["existing_order"]
    baseline_attempts = sum(r["attempts"] for r in baseline_rows)
    baseline_full = sum(r["full_checks"] for r in baseline_rows)
    baseline_solved = {r["task_id"] for r in baseline_rows if r["solved"]}

    summary: dict[str, Any] = {
        "schema_version": FAILURE_REPLAY_SCHEMA_VERSION,
        "max_attempts": budget,
        "seed": seed,
        "tasks": len(tasks),
        "strategies": {},
    }
    for name, rows in per_strategy.items():
        attempts_used = sum(r["attempts"] for r in rows)
        full_checks = sum(r["full_checks"] for r in rows)
        solved_ids = {r["task_id"] for r in rows if r["solved"]}
        summary["strategies"][name] = {
            "solved": len(solved_ids),
            "attempts_used": attempts_used,
            "attempts_saved": baseline_attempts - attempts_used,
            "full_checks_run": full_checks,
            "full_checks_saved": baseline_full - full_checks,
            "strict_solves_gained": len(solved_ids - baseline_solved),
            "strict_solves_lost": len(baseline_solved - solved_ids),
            "false_rejections": sum(r["false_rejections"] for r in rows),
            "near_match_regressions": sum(r["near_match_regressions"] for r in rows),
            "per_task": rows,
        }
    return summary
