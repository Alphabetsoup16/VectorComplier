"""Stable helper identity, off-by-default verified helper library, and replay verification.

Pure-stdlib module implementing Issue #22 P0/P1 core:
- Content-addressed helper identities (`hlp_v2_<16-hex>` for default local IR keys)
- Typed contracts & strict evidence tiers (`observed_probes` is never promotable)
- `BUILTIN_STD_MANIFEST` covering all 28 Rust scalar registrations in `crates/vc-verify/src/host.rs`
- Off-by-default `VerifiedHelperLibrary` (`mode="disabled" | "shadow" | "enabled"`) with
  namespace/tenant isolation, atomic snapshot save/rollback, hard limits, and IR SHA-256 verification
- Dynamic execution proof `verify_helper_actually_executed(...)` using trap-poisoned Wasmtime runs
"""

from __future__ import annotations

import copy
import hashlib
import json
import os
import tempfile
from collections.abc import Callable, Sequence
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Literal

from .client import ManifoldClient, ManifoldError
from .dag_outliner import StageSpec

HelperMode = Literal["disabled", "shadow", "enabled"]
EffectClass = Literal["pure", "mem_read", "mem_write"]
ProviderKind = Literal["local_ir", "builtin_import"]
EvidenceStatus = Literal[
    "untested",
    "observed_probes",
    "executed_only",
    "contract_tested",
    "differential_verified",
    "formal_proved",
    "failed",
]

HELPER_LIBRARY_SCHEMA_VERSION = 2

_PROMOTABLE_STATUSES = frozenset({"contract_tested", "differential_verified", "formal_proved"})
_VALID_MODES = frozenset({"disabled", "shadow", "enabled"})
_VALID_EFFECTS = frozenset({"pure", "mem_read", "mem_write"})
_VALID_PROVIDER_KINDS = frozenset({"local_ir", "builtin_import"})
_VALID_EVIDENCE_STATUSES = frozenset(
    {
        "untested",
        "observed_probes",
        "executed_only",
        "contract_tested",
        "differential_verified",
        "formal_proved",
        "failed",
    }
)


def compute_ir_sha256(ir_module: dict[str, Any]) -> str:
    """Compute canonical JSON SHA-256 hex digest for a Program IR v2 module dict."""
    canonical = json.dumps(ir_module, sort_keys=True, separators=(",", ":")).encode("utf-8")
    return hashlib.sha256(canonical).hexdigest()


def _normalized_preconditions(conditions: tuple[str, ...]) -> frozenset[str]:
    return frozenset(condition.strip() for condition in conditions)


@dataclass(frozen=True)
class HelperContract:
    """Strict semantic, ABI, numeric, and capability contract for a reusable helper."""

    role: str
    param_types: tuple[str, ...]
    result_type: str
    param_roles: tuple[str, ...]
    numeric_semantics: str
    effect_class: EffectClass = "pure"
    preconditions: tuple[str, ...] = ()
    contract_version: int = 1
    portable: bool = True
    allowed_imports: tuple[str, ...] = ()

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> HelperContract:
        eff = str(data.get("effect_class", "pure"))
        if eff not in _VALID_EFFECTS:
            raise ValueError(f"invalid effect_class: {eff!r}")
        return cls(
            role=str(data["role"]),
            param_types=tuple(str(x) for x in data["param_types"]),
            result_type=str(data["result_type"]),
            param_roles=tuple(str(x) for x in data["param_roles"]),
            numeric_semantics=str(data["numeric_semantics"]),
            effect_class=eff,  # type: ignore[arg-type]
            preconditions=tuple(str(x) for x in data.get("preconditions", ())),
            contract_version=int(data.get("contract_version", 1)),
            portable=bool(data.get("portable", True)),
            allowed_imports=tuple(str(x) for x in data.get("allowed_imports", ())),
        )


@dataclass(frozen=True)
class HelperEvidence:
    """Trusted registration metadata describing the checks performed by its provider."""

    status: EvidenceStatus = "untested"
    tests_total: int = 0
    tests_passed: int = 0
    checker_version: str = ""
    test_set_id: str = ""
    assumptions: tuple[str, ...] = ()

    def is_promotable(self) -> bool:
        """Return True only for strong verified evidence with passing test counts."""
        if self.status not in _PROMOTABLE_STATUSES:
            return False
        if self.status == "contract_tested":
            return self.tests_total > 0 and self.tests_passed == self.tests_total
        if self.status == "differential_verified":
            return self.tests_total > 0 and self.tests_passed == self.tests_total
        # formal_proved does not require non-empty sample count, though failing tests disqualify.
        return self.tests_passed == self.tests_total

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> HelperEvidence:
        status = str(data.get("status", "untested"))
        if status not in _VALID_EVIDENCE_STATUSES:
            raise ValueError(f"invalid evidence status: {status!r}")
        return cls(
            status=status,  # type: ignore[arg-type]
            tests_total=int(data.get("tests_total", 0)),
            tests_passed=int(data.get("tests_passed", 0)),
            checker_version=str(data.get("checker_version", "")),
            test_set_id=str(data.get("test_set_id", "")),
            assumptions=tuple(str(x) for x in data.get("assumptions", ())),
        )


@dataclass(frozen=True)
class HelperEntry:
    """One verified or indexed helper stored inside `VerifiedHelperLibrary`."""

    semantic_id: str
    namespace: str
    name: str
    provider_kind: ProviderKind
    contract: HelperContract
    evidence: HelperEvidence
    ir_module: dict[str, Any] | None
    ir_sha256: str
    module: str = ""
    builtin_export: str = ""

    def to_dict(self) -> dict[str, Any]:
        return {
            "semantic_id": self.semantic_id,
            "namespace": self.namespace,
            "name": self.name,
            "provider_kind": self.provider_kind,
            "contract": self.contract.to_dict(),
            "evidence": self.evidence.to_dict(),
            "ir_module": self.ir_module,
            "ir_sha256": self.ir_sha256,
            "module": self.module,
            "builtin_export": self.builtin_export,
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> HelperEntry:
        pk = str(data["provider_kind"])
        if pk not in _VALID_PROVIDER_KINDS:
            raise ValueError(f"invalid provider_kind: {pk!r}")
        ir_mod = data.get("ir_module")
        if ir_mod is not None and not isinstance(ir_mod, dict):
            raise ValueError("ir_module must be a dict or null")
        return cls(
            semantic_id=str(data["semantic_id"]),
            namespace=str(data["namespace"]),
            name=str(data["name"]),
            provider_kind=pk,  # type: ignore[arg-type]
            contract=HelperContract.from_dict(data["contract"]),
            evidence=HelperEvidence.from_dict(data["evidence"]),
            ir_module=ir_mod,
            ir_sha256=str(data.get("ir_sha256", "")),
            module=str(data.get("module", "")),
            builtin_export=str(data.get("builtin_export", "")),
        )


@dataclass(frozen=True)
class HelperMatchResult:
    """Outcome returned by `VerifiedHelperLibrary.lookup_explicit(...)`."""

    matched: bool
    entry: HelperEntry | None
    reason: str
    generation_id: int
    mode: HelperMode
    shadow_only: bool

    @property
    def evidence_source(self) -> Literal["registration"] | None:
        """Lookup checks registration evidence for eligibility and verifies the IR digest."""
        return "registration" if self.entry is not None else None


def compute_helper_semantic_id(
    canonical_key: str,
    contract: HelperContract,
    *,
    ir_version: int = 2,
) -> str:
    """Compute a deterministic content-addressed helper identity (`hlp_<16-hex>`)."""
    payload = {
        "canonical_key": canonical_key,
        "ir_version": int(ir_version),
        "contract": {
            "role": contract.role,
            "param_types": list(contract.param_types),
            "result_type": contract.result_type,
            "param_roles": list(contract.param_roles),
            "numeric_semantics": contract.numeric_semantics,
            "effect_class": contract.effect_class,
            "preconditions": list(contract.preconditions),
            "contract_version": int(contract.contract_version),
            "portable": bool(contract.portable),
            "allowed_imports": list(contract.allowed_imports),
        },
    }
    raw = json.dumps(payload, sort_keys=True, separators=(",", ":")).encode("utf-8")
    return f"hlp_{hashlib.sha256(raw).hexdigest()[:16]}"


def _builtin_entry(
    module: str,
    name: str,
    param_roles: tuple[str, ...],
    numeric_semantics: str,
    preconditions: tuple[str, ...] = (),
) -> HelperEntry:
    arity = len(param_roles)
    contract = HelperContract(
        role=f"{module}::{name}",
        param_types=("i32",) * arity,
        result_type="i32",
        param_roles=param_roles,
        numeric_semantics=numeric_semantics,
        effect_class="pure",
        preconditions=preconditions,
        contract_version=1,
        portable=False,
        allowed_imports=(f"{module}::{name}",),
    )
    sid = compute_helper_semantic_id(f"builtin:{module}::{name}", contract, ir_version=2)
    evidence = HelperEvidence(
        status="contract_tested",
        tests_total=1,
        tests_passed=1,
        checker_version="vc-verify-host-builtin-v1",
        test_set_id="rust_host_builtin_std",
        assumptions=("host_builtin_import_required",),
    )
    return HelperEntry(
        semantic_id=sid,
        namespace="builtin",
        name=name,
        provider_kind="builtin_import",
        contract=contract,
        evidence=evidence,
        ir_module=None,
        ir_sha256="",
        module=module,
        builtin_export=f"{module}::{name}",
    )


# Pre-indexed manifest covering all 28 Rust scalar registrations in crates/vc-verify/src/host.rs.
BUILTIN_STD_MANIFEST: tuple[HelperEntry, ...] = (
    # std.math (11)
    _builtin_entry("std.math", "gcd", ("a", "b"), "i32_wrapping"),
    _builtin_entry("std.math", "lcm", ("a", "b"), "i32_wrapping"),
    _builtin_entry("std.math", "isqrt", ("a",), "i32_floor_nonneg"),
    _builtin_entry("std.math", "ipow", ("base", "exp"), "i32_wrapping"),
    _builtin_entry("std.math", "clamp", ("x", "lo", "hi"), "i32_ordered_clamp"),
    _builtin_entry("std.math", "min", ("a", "b"), "i32_signed"),
    _builtin_entry("std.math", "max", ("a", "b"), "i32_signed"),
    _builtin_entry("std.math", "abs", ("a",), "i32_wrapping"),
    _builtin_entry("std.math", "sign", ("a",), "i32_signum"),
    _builtin_entry("std.math", "div_euclid", ("a", "b"), "i32_total_euclid"),
    _builtin_entry("std.math", "mod_euclid", ("a", "b"), "i32_total_euclid"),
    # std.bits (8)
    _builtin_entry("std.bits", "popcnt", ("x",), "pure_bitwise"),
    _builtin_entry("std.bits", "clz", ("x",), "pure_bitwise"),
    _builtin_entry("std.bits", "ctz", ("x",), "pure_bitwise"),
    _builtin_entry("std.bits", "rotl", ("x", "shift"), "pure_bitwise"),
    _builtin_entry("std.bits", "rotr", ("x", "shift"), "pure_bitwise"),
    _builtin_entry("std.bits", "bswap32", ("x",), "pure_bitwise"),
    _builtin_entry("std.bits", "bitrev32", ("x",), "pure_bitwise"),
    _builtin_entry("std.bits", "next_pow2", ("x",), "pure_bitwise"),
    # std.hash (5)
    _builtin_entry("std.hash", "fnv1a_step", ("hash", "byte"), "i32_wrapping"),
    _builtin_entry("std.hash", "crc32_step", ("crc", "byte"), "pure_bitwise"),
    _builtin_entry("std.hash", "murmur3_mix", ("x",), "pure_bitwise"),
    _builtin_entry("std.hash", "splitmix32", ("x",), "pure_bitwise"),
    _builtin_entry("std.hash", "djb2_step", ("hash", "byte"), "i32_wrapping"),
    # std.signal (4)
    _builtin_entry("std.signal", "bps_mul", ("val", "bps"), "i64_widened_trunc_i32"),
    _builtin_entry("std.signal", "lerp_q16", ("a", "b", "t_q16"), "i64_widened_trunc_i32"),
    _builtin_entry("std.signal", "sat_add", ("a", "b"), "i32_saturating"),
    _builtin_entry("std.signal", "sat_sub", ("a", "b"), "i32_saturating"),
)


@dataclass
class HelperLibraryStats:
    """Structured counters emitted by `VerifiedHelperLibrary`."""

    whole_hits: int = 0
    helper_lookups: int = 0
    helper_hits: int = 0
    helper_rejected_contract: int = 0
    helper_rejected_evidence: int = 0
    helper_synth_skipped: int = 0
    fallbacks: int = 0
    shadow_hits: int = 0
    snapshot_rollbacks: int = 0
    generation_id: int = 0
    last_rollback_reason: str = ""
    _extra: dict[str, int] = field(default_factory=dict)

    def as_dict(self) -> dict[str, Any]:
        return {
            "whole_hits": self.whole_hits,
            "helper_lookups": self.helper_lookups,
            "helper_hits": self.helper_hits,
            "helper_rejected_contract": self.helper_rejected_contract,
            "helper_rejected_evidence": self.helper_rejected_evidence,
            "helper_synth_skipped": self.helper_synth_skipped,
            "fallbacks": self.fallbacks,
            "shadow_hits": self.shadow_hits,
            "snapshot_rollbacks": self.snapshot_rollbacks,
            "generation_id": self.generation_id,
            "last_rollback_reason": self.last_rollback_reason,
        }


class VerifiedHelperLibrary:
    """Off-by-default, tenant-scoped, integrity-checked helper reuse index."""

    def __init__(
        self,
        *,
        mode: HelperMode = "disabled",
        namespace: str = "default",
        max_entries: int = 64,
        max_bytes: int = 1_048_576,
    ) -> None:
        if mode not in _VALID_MODES:
            raise ValueError(f"invalid helper mode: {mode!r}")
        if max_entries < 0:
            raise ValueError(f"max_entries must be >= 0, got {max_entries}")
        if max_bytes <= 0:
            raise ValueError(f"max_bytes must be > 0, got {max_bytes}")
        self.mode: HelperMode = mode
        self.namespace = str(namespace)
        self.max_entries = int(max_entries)
        self.max_bytes = int(max_bytes)
        self._entries: dict[tuple[str, str], HelperEntry] = {}
        self.stats = HelperLibraryStats(generation_id=0)

    @property
    def generation_id(self) -> int:
        return self.stats.generation_id

    @property
    def entry_count(self) -> int:
        return len(self._entries)

    def list_entries(self, *, namespace: str | None = None) -> list[HelperEntry]:
        ns = self.namespace if namespace is None else str(namespace)
        return [e for (e_ns, _), e in self._entries.items() if e_ns == ns]

    def register(self, entry: HelperEntry, *, replace: bool = False) -> None:
        """Register an entry and its trusted evidence; require opt-in to replace content."""
        key = (entry.namespace, entry.semantic_id)
        if key not in self._entries and len(self._entries) >= self.max_entries:
            raise ValueError(
                f"helper library max_entries exceeded ({len(self._entries)}/{self.max_entries})"
            )
        if entry.provider_kind == "local_ir":
            if entry.ir_module is None:
                raise ValueError(f"local_ir helper {entry.semantic_id} missing ir_module")
            if entry.ir_module.get("imports"):
                raise ValueError(f"local_ir helper {entry.semantic_id} must not declare imports")
            actual_sha = compute_ir_sha256(entry.ir_module)
            if not entry.ir_sha256 or actual_sha != entry.ir_sha256:
                raise ValueError(
                    f"ir_sha256 mismatch for {entry.semantic_id}: "
                    f"expected {entry.ir_sha256!r}, got {actual_sha!r}"
                )
        existing = self._entries.get(key)
        if existing is not None and existing.contract != entry.contract:
            raise ValueError(
                f"conflicting contract for existing semantic_id {entry.semantic_id} "
                f"in namespace {entry.namespace!r}"
            )
        if (
            existing is not None
            and not replace
            and (
                existing.provider_kind != entry.provider_kind
                or existing.ir_sha256 != entry.ir_sha256
                or existing.module != entry.module
                or existing.builtin_export != entry.builtin_export
            )
        ):
            raise ValueError(
                f"conflicting content for existing semantic_id {entry.semantic_id} "
                f"in namespace {entry.namespace!r}"
            )
        for (_, _sid), other in self._entries.items():
            if (
                other.namespace == entry.namespace
                and other.name == entry.name
                and other.semantic_id != entry.semantic_id
            ):
                raise ValueError(
                    f"conflicting alias {entry.name!r} in namespace {entry.namespace!r}: "
                    f"existing={other.semantic_id}, incoming={entry.semantic_id}"
                )
        self._entries[key] = entry
        self.stats.generation_id += 1

    def register_local_ir(
        self,
        *,
        name: str,
        contract: HelperContract,
        evidence: HelperEvidence,
        ir_module: dict[str, Any],
        canonical_key: str | None = None,
        namespace: str | None = None,
        module: str = "local.helper",
        replace: bool = False,
    ) -> HelperEntry:
        """Create and register a local IR helper with computed `semantic_id` and `ir_sha256`."""
        ns = self.namespace if namespace is None else str(namespace)
        if ir_module.get("imports"):
            raise ValueError(f"local_ir helper {name!r} must not declare imports")
        ir_copy = copy.deepcopy(ir_module)
        ir_sha256 = compute_ir_sha256(ir_copy)
        sid = compute_helper_semantic_id(
            canonical_key if canonical_key is not None else ir_sha256,
            contract,
            ir_version=int(ir_copy.get("program_ir_version", 2)),
        )
        if canonical_key is None:
            sid = "hlp_v2_" + sid.removeprefix("hlp_")
        entry = HelperEntry(
            semantic_id=sid,
            namespace=ns,
            name=name,
            provider_kind="local_ir",
            contract=contract,
            evidence=evidence,
            ir_module=ir_copy,
            ir_sha256=ir_sha256,
            module=module,
        )
        self.register(entry, replace=replace)
        return entry

    def register_builtin_manifest(self, *, namespace: str = "builtin") -> int:
        """Index all 28 `BUILTIN_STD_MANIFEST` entries under `namespace`."""
        added = 0
        for item in BUILTIN_STD_MANIFEST:
            scoped = HelperEntry(
                semantic_id=item.semantic_id,
                namespace=namespace,
                name=item.name,
                provider_kind=item.provider_kind,
                contract=item.contract,
                evidence=item.evidence,
                ir_module=None,
                ir_sha256="",
                module=item.module,
                builtin_export=item.builtin_export,
            )
            self.register(scoped)
            added += 1
        return added

    def _serialize_payload(self) -> bytes:
        entries = [self._entries[k].to_dict() for k in sorted(self._entries)]
        payload = {
            "schema_version": HELPER_LIBRARY_SCHEMA_VERSION,
            "generation_id": self.stats.generation_id,
            "namespace": self.namespace,
            "entries": entries,
        }
        raw = json.dumps(payload, sort_keys=True, indent=2).encode("utf-8") + b"\n"
        if len(raw) > self.max_bytes:
            raise ValueError(f"snapshot exceeds max_bytes ({len(raw)} > {self.max_bytes})")
        return raw

    def save_snapshot(self, path: str | Path) -> Path:
        """Atomically persist snapshot (`temp` + `fsync` + `os.replace`), keeping `.prev.json`."""
        target = Path(path)
        target.parent.mkdir(parents=True, exist_ok=True)
        raw = self._serialize_payload()
        prev_path = Path(f"{target}.prev.json")

        if target.exists():
            tmp_prev_fd, tmp_prev_name = tempfile.mkstemp(
                prefix=f".{target.name}.prev.", dir=str(target.parent)
            )
            try:
                old_bytes = target.read_bytes()
                os.write(tmp_prev_fd, old_bytes)
                os.fsync(tmp_prev_fd)
            finally:
                os.close(tmp_prev_fd)
            os.replace(tmp_prev_name, prev_path)

        tmp_fd, tmp_name = tempfile.mkstemp(prefix=f".{target.name}.", dir=str(target.parent))
        try:
            os.write(tmp_fd, raw)
            os.fsync(tmp_fd)
        except Exception:
            os.close(tmp_fd)
            try:
                os.unlink(tmp_name)
            except OSError:
                pass
            raise
        os.close(tmp_fd)
        os.replace(tmp_name, target)
        return target

    def _parse_and_validate_snapshot(
        self, raw: bytes
    ) -> tuple[int, dict[tuple[str, str], HelperEntry]]:
        if len(raw) > self.max_bytes:
            raise ValueError(f"snapshot exceeds max_bytes ({len(raw)} > {self.max_bytes})")
        data = json.loads(raw.decode("utf-8"))
        if not isinstance(data, dict):
            raise ValueError("snapshot root must be a JSON object")
        if data.get("schema_version") not in (1, HELPER_LIBRARY_SCHEMA_VERSION):
            raise ValueError(
                f"unsupported schema_version: {data.get('schema_version')!r} "
                f"(expected 1 or {HELPER_LIBRARY_SCHEMA_VERSION})"
            )
        raw_entries = data.get("entries")
        if not isinstance(raw_entries, list):
            raise ValueError("snapshot entries must be a list")
        if len(raw_entries) > self.max_entries:
            raise ValueError(
                f"snapshot exceeds max_entries ({len(raw_entries)} > {self.max_entries})"
            )
        parsed: dict[tuple[str, str], HelperEntry] = {}
        for item in raw_entries:
            if not isinstance(item, dict):
                raise ValueError("snapshot entry must be an object")
            entry = HelperEntry.from_dict(item)
            if entry.provider_kind == "local_ir":
                if entry.ir_module is None:
                    raise ValueError(f"local_ir entry {entry.semantic_id} missing ir_module")
                if entry.ir_module.get("imports"):
                    raise ValueError(f"local_ir entry {entry.semantic_id} declares imports")
                actual_sha = compute_ir_sha256(entry.ir_module)
                if actual_sha != entry.ir_sha256:
                    raise ValueError(
                        f"ir_sha256 mismatch for {entry.semantic_id}: "
                        f"expected {entry.ir_sha256!r}, got {actual_sha!r}"
                    )
            key = (entry.namespace, entry.semantic_id)
            if key in parsed:
                raise ValueError(
                    f"duplicate semantic_id {entry.semantic_id} in {entry.namespace!r}"
                )
            parsed[key] = entry
        gen_id = int(data.get("generation_id", 0))
        return gen_id, parsed

    def load_snapshot(self, path: str | Path, *, fallback_to_prev: bool = True) -> bool:
        """Load and verify snapshot; roll back to `<path>.prev.json` if primary is corrupt."""
        target = Path(path)
        prev_path = Path(f"{target}.prev.json")
        try:
            gen_id, parsed = self._parse_and_validate_snapshot(target.read_bytes())
        except Exception as primary_exc:
            if fallback_to_prev and prev_path.exists():
                gen_id, parsed = self._parse_and_validate_snapshot(prev_path.read_bytes())
                self._entries = parsed
                self.stats.generation_id = gen_id
                self.stats.snapshot_rollbacks += 1
                self.stats.last_rollback_reason = f"{type(primary_exc).__name__}: {primary_exc}"
                return True
            raise
        self._entries = parsed
        self.stats.generation_id = gen_id
        return True

    def _contract_matches(
        self,
        candidate: HelperContract,
        expected: HelperContract,
        *,
        require_portable: bool,
    ) -> tuple[bool, str]:
        if candidate.role != expected.role:
            return False, "role_mismatch"
        if candidate.param_types != expected.param_types:
            return False, "param_types_mismatch"
        if candidate.result_type != expected.result_type:
            return False, "result_type_mismatch"
        if candidate.param_roles != expected.param_roles:
            return False, "param_roles_mismatch"
        if candidate.numeric_semantics != expected.numeric_semantics:
            return False, "numeric_semantics_mismatch"
        if candidate.effect_class != expected.effect_class:
            return False, "effect_class_mismatch"
        if _normalized_preconditions(candidate.preconditions) != _normalized_preconditions(
            expected.preconditions
        ):
            return False, "preconditions_mismatch"
        if candidate.contract_version != expected.contract_version:
            return False, "contract_version_mismatch"
        if require_portable and not candidate.portable:
            return False, "non_portable_helper"
        if not set(candidate.allowed_imports).issubset(set(expected.allowed_imports)):
            return False, "disallowed_imports"
        return True, "ok"

    def lookup_explicit(
        self,
        role: str,
        *,
        expected_contract: HelperContract,
        namespace: str | None = None,
        require_portable: bool = True,
    ) -> HelperMatchResult:
        """Look up a verified helper matching `role`, strict contract, evidence, and namespace."""
        if self.mode == "disabled":
            return HelperMatchResult(
                matched=False,
                entry=None,
                reason="mode_disabled",
                generation_id=self.generation_id,
                mode=self.mode,
                shadow_only=False,
            )

        self.stats.helper_lookups += 1
        ns = self.namespace if namespace is None else str(namespace)
        target_contract = (
            expected_contract
            if expected_contract.role == role
            else HelperContract(
                role=role,
                param_types=expected_contract.param_types,
                result_type=expected_contract.result_type,
                param_roles=expected_contract.param_roles,
                numeric_semantics=expected_contract.numeric_semantics,
                effect_class=expected_contract.effect_class,
                preconditions=expected_contract.preconditions,
                contract_version=expected_contract.contract_version,
                portable=expected_contract.portable,
                allowed_imports=expected_contract.allowed_imports,
            )
        )

        saw_contract_reject = False
        saw_evidence_reject = False
        last_reason = "no_matching_helper"

        for (entry_ns, _), entry in self._entries.items():
            if entry_ns != ns:
                continue
            ok_c, c_reason = self._contract_matches(
                entry.contract, target_contract, require_portable=require_portable
            )
            if not ok_c:
                if entry.contract.role == role:
                    saw_contract_reject = True
                    last_reason = c_reason
                continue
            # Frozen entry metadata does not make the nested IR immutable.
            if entry.provider_kind == "local_ir":
                try:
                    intact = (
                        entry.ir_module is not None
                        and compute_ir_sha256(entry.ir_module) == entry.ir_sha256
                    )
                except (ValueError, TypeError, RecursionError):
                    intact = False
                if not intact:
                    saw_evidence_reject = True
                    last_reason = "helper_integrity_failed"
                    continue
            if not entry.evidence.is_promotable():
                saw_evidence_reject = True
                last_reason = f"evidence_not_promotable:{entry.evidence.status}"
                continue
            if self.mode == "shadow":
                self.stats.shadow_hits += 1
                return HelperMatchResult(
                    matched=True,
                    entry=entry,
                    reason="shadow_match",
                    generation_id=self.generation_id,
                    mode=self.mode,
                    shadow_only=True,
                )
            self.stats.helper_hits += 1
            return HelperMatchResult(
                matched=True,
                entry=entry,
                reason="matched",
                generation_id=self.generation_id,
                mode=self.mode,
                shadow_only=False,
            )

        if saw_contract_reject:
            self.stats.helper_rejected_contract += 1
        elif saw_evidence_reject:
            self.stats.helper_rejected_evidence += 1
        return HelperMatchResult(
            matched=False,
            entry=None,
            reason=last_reason,
            generation_id=self.generation_id,
            mode=self.mode,
            shadow_only=False,
        )

    def build_stage_with_helper(
        self,
        *,
        stage_name: str,
        prompt: str,
        expected_contract: HelperContract,
        role: str | None = None,
        namespace: str | None = None,
        require_portable: bool = True,
        unit_cases: tuple[dict[str, Any], ...] = (),
        depends_on: tuple[str, ...] = (),
        synth_callback: Callable[[], dict[str, Any] | None] | None = None,
    ) -> tuple[StageSpec | None, HelperMatchResult]:
        """Return a `StageSpec` reusing verified local IR (skipping `synth_callback`) or fall back."""
        lookup_role = expected_contract.role if role is None else role
        match = self.lookup_explicit(
            lookup_role,
            expected_contract=expected_contract,
            namespace=namespace,
            require_portable=require_portable,
        )
        if match.matched and not match.shadow_only and match.entry is not None:
            entry = match.entry
            if entry.provider_kind == "local_ir" and entry.ir_module is not None:
                self.stats.helper_synth_skipped += 1
                spec = StageSpec(
                    name=stage_name,
                    prompt=prompt,
                    params=entry.contract.param_types,
                    result=entry.contract.result_type,
                    depends_on=depends_on,
                    unit_cases=unit_cases,
                    fixed_ir=copy.deepcopy(entry.ir_module),
                )
                return spec, match
            if entry.provider_kind == "builtin_import":
                if require_portable:
                    self.stats.helper_rejected_contract += 1
                    declined = HelperMatchResult(
                        matched=False,
                        entry=None,
                        reason="builtin_import_not_portable",
                        generation_id=self.generation_id,
                        mode=self.mode,
                        shadow_only=False,
                    )
                    return None, declined
                # Non-portable builtin import route is strictly separate from fixed_ir injection.
                spec = StageSpec(
                    name=stage_name,
                    prompt=prompt,
                    params=entry.contract.param_types,
                    result=entry.contract.result_type,
                    depends_on=depends_on,
                    unit_cases=unit_cases,
                    fixed_ir=None,
                )
                return spec, match

        if synth_callback is not None:
            self.stats.fallbacks += 1
            ir_mod = synth_callback()
            if ir_mod is None:
                return None, match
            spec = StageSpec(
                name=stage_name,
                prompt=prompt,
                params=expected_contract.param_types,
                result=expected_contract.result_type,
                depends_on=depends_on,
                unit_cases=unit_cases,
                fixed_ir=ir_mod,
            )
            return spec, match
        return None, match


def _poison_body_for_result(result_type: str) -> list[dict[str, Any]]:
    """Build a valid Program IR v2 body that unconditionally traps via divide-by-zero."""
    if result_type == "i32":
        return [
            {"op": "i32_const", "value": 1},
            {"op": "i32_const", "value": 0},
            {"op": "i32_div_s"},
            {"op": "return"},
        ]
    if result_type == "i64":
        return [
            {"op": "i64_const", "value": 1},
            {"op": "i64_const", "value": 0},
            {"op": "i64_div_s"},
            {"op": "return"},
        ]
    if result_type == "f32":
        return [
            {"op": "i32_const", "value": 1},
            {"op": "i32_const", "value": 0},
            {"op": "i32_div_s"},
            {"op": "f32_convert_i32_s"},
            {"op": "return"},
        ]
    return [
        {"op": "i32_const", "value": 1},
        {"op": "i32_const", "value": 0},
        {"op": "i32_div_s"},
        {"op": "drop"},
        {"op": "f64_const", "value": 0.0},
        {"op": "return"},
    ]


def _normalize_case(case: Any) -> tuple[list[int] | None, list[dict[str, Any]] | None, Any]:
    if isinstance(case, dict):
        args_raw = case.get("args", [])
        expect = case.get("expect")
    elif isinstance(case, (tuple, list)) and len(case) == 2:
        args_raw, expect = case
    else:
        raise ValueError(f"unsupported case format: {case!r}")
    if args_raw and isinstance(args_raw[0], dict):
        return None, list(args_raw), expect
    return [int(x) for x in args_raw], None, expect


def _run_matches_expect(res: dict[str, Any], expect: Any) -> bool:
    if not res.get("ok") or res.get("trapped"):
        return False
    if expect is None:
        return True
    if isinstance(expect, dict):
        got = res.get("result_scalar")
        return (
            isinstance(got, dict)
            and got.get("type") == expect.get("type")
            and (got.get("value") == expect.get("value"))
        )
    if "result_i32" in res and res["result_i32"] is not None:
        return bool(res["result_i32"] == expect)
    got = res.get("result_scalar")
    return isinstance(got, dict) and bool(got.get("value") == expect)


def _body_calls_local_index(body: Any, target_index: int) -> bool:
    """Recursively check whether an IR instruction list calls `call_local(target_index)`."""
    if not isinstance(body, list):
        return False
    for node in body:
        if not isinstance(node, dict):
            continue
        op = node.get("op")
        if op == "call_local" and int(node.get("index", -1)) == target_index:
            return True
        if _body_calls_local_index(node.get("body"), target_index):
            return True
        if _body_calls_local_index(node.get("then_body"), target_index):
            return True
        if _body_calls_local_index(node.get("else_body"), target_index):
            return True
    return False


def _const_body_for_result(result_type: str, value: int | float) -> list[dict[str, Any]]:
    """Build a valid constant-returning IR body for controlled return perturbation checks."""
    if result_type == "i32":
        return [{"op": "i32_const", "value": int(value)}, {"op": "return"}]
    if result_type == "i64":
        return [{"op": "i64_const", "value": int(value)}, {"op": "return"}]
    if result_type == "f32":
        return [{"op": "f32_const", "value": float(value)}, {"op": "return"}]
    return [{"op": "f64_const", "value": float(value)}, {"op": "return"}]


def _extract_result_signature(res: dict[str, Any]) -> tuple[bool, bool, str | None, Any]:
    """Return `(ok, trapped, scalar_type, scalar_value)` for output-sensitivity comparison."""
    ok = bool(res.get("ok"))
    trapped = bool(res.get("trapped")) or (not ok and "trap" in str(res.get("error", "")).lower())
    got = res.get("result_scalar")
    if isinstance(got, dict):
        return ok, trapped, str(got.get("type")), got.get("value")
    if "result_i32" in res and res["result_i32"] is not None:
        return ok, trapped, "i32", res["result_i32"]
    return ok, trapped, None, None


def inspect_helper_execution(
    mc: ManifoldClient,
    ir_module: dict[str, Any],
    cases: Sequence[Any],
    *,
    helper_func_index: int = 0,
    fuel: int = 200_000,
    check_output_sensitivity: bool = False,
    require_orig_pass: bool = True,
) -> dict[str, Any]:
    """Inspect static presence, dynamic execution, and optional output sensitivity of a local helper.

    Separates three distinct evidence properties on isolated, fresh Wasmtime calls:
    - `static_target_present`: whether root or a later helper contains `call_local(helper_func_index)`.
    - `execution_status`: `"inapplicable"` | `"unknown"` | `"not_executed"` | `"executed_some_cases"`
      | `"executed_all_cases"`. Unavailable cases or pre-existing traps/failures always return `"unknown"`.
    - `output_sensitivity`: `"inapplicable"` | `"not_tested"` | `"not_executed"`
      | `"output_sensitive"` | `"discarded_or_insensitive"`. Controlled return perturbation tests
      sensitivity on the given cases only; it does not prove general semantic necessity.
    """
    imports = ir_module.get("imports")
    import_count = len(imports) if isinstance(imports, list) else 0
    helpers = ir_module.get("helpers")
    helper_count = len(helpers) if isinstance(helpers, list) else 0

    if not isinstance(helpers, list) or not (0 <= helper_func_index < helper_count):
        return {
            "helper_func_index": helper_func_index,
            "import_count": import_count,
            "wasm_func_index": None,
            "static_target_present": False,
            "execution_status": "inapplicable",
            "orig_all_passed": None,
            "preexisting_trap": False,
            "cases_tested": 0,
            "cases_executed": 0,
            "case_executed": [],
            "output_sensitivity": "inapplicable",
            "sensitivity_note": None,
        }

    func_body = (ir_module.get("func") or {}).get("body")
    static_target_present = _body_calls_local_index(func_body, helper_func_index)
    if not static_target_present:
        for later_idx in range(helper_func_index + 1, helper_count):
            later_h = helpers[later_idx]
            if isinstance(later_h, dict) and _body_calls_local_index(
                later_h.get("body"), helper_func_index
            ):
                static_target_present = True
                break

    wasm_func_index = import_count + helper_func_index
    if not cases:
        return {
            "helper_func_index": helper_func_index,
            "import_count": import_count,
            "wasm_func_index": wasm_func_index,
            "static_target_present": static_target_present,
            "execution_status": "unknown",
            "orig_all_passed": None,
            "preexisting_trap": False,
            "cases_tested": 0,
            "cases_executed": 0,
            "case_executed": [],
            "output_sensitivity": "not_tested",
            "sensitivity_note": None,
        }

    normalized_cases: list[
        tuple[list[int] | None, list[dict[str, Any]] | None, Any, str | None]
    ] = []
    orig_outputs: list[tuple[bool, bool, str | None, Any]] = []
    orig_all_passed = True
    for idx, case in enumerate(cases):
        i32_args, typed_args, expect = _normalize_case(case)
        mem_hex = case.get("memory_hex") if isinstance(case, dict) else None
        mem_hex_opt = str(mem_hex) if isinstance(mem_hex, str) else None
        normalized_cases.append((i32_args, typed_args, expect, mem_hex_opt))
        try:
            orig_res = mc.run(
                args=i32_args,
                typed_args=typed_args,
                ir=ir_module,
                memory_hex=mem_hex_opt,
                fuel=fuel,
                link_builtin=import_count > 0,
            )
        except ManifoldError as exc:
            err_l = str(exc).lower()
            is_trap = (
                "trapped" in err_l
                or "wasm trap" in err_l
                or "divide by zero" in err_l
                or "out of fuel" in err_l
                or "all fuel consumed" in err_l
                or "out of bounds memory" in err_l
            )
            return {
                "helper_func_index": helper_func_index,
                "import_count": import_count,
                "wasm_func_index": wasm_func_index,
                "static_target_present": static_target_present,
                "execution_status": "unknown",
                "orig_all_passed": False,
                "preexisting_trap": is_trap,
                "cases_tested": idx + 1,
                "cases_executed": 0,
                "case_executed": [],
                "output_sensitivity": "not_tested",
                "sensitivity_note": None,
            }
        is_orig_trap = bool(orig_res.get("trapped")) or (
            not orig_res.get("ok") and "trap" in str(orig_res.get("error", "")).lower()
        )
        matched = _run_matches_expect(orig_res, expect)
        if not matched:
            orig_all_passed = False
            if require_orig_pass or is_orig_trap or not bool(orig_res.get("ok")):
                return {
                    "helper_func_index": helper_func_index,
                    "import_count": import_count,
                    "wasm_func_index": wasm_func_index,
                    "static_target_present": static_target_present,
                    "execution_status": "unknown",
                    "orig_all_passed": False,
                    "preexisting_trap": is_orig_trap,
                    "cases_tested": idx + 1,
                    "cases_executed": 0,
                    "case_executed": [],
                    "output_sensitivity": "not_tested",
                    "sensitivity_note": None,
                }
        orig_outputs.append(_extract_result_signature(orig_res))

    target_helper = helpers[helper_func_index]
    results = target_helper.get("sig", {}).get("results", ["i32"])
    ret_type = str(results[0]) if results else "i32"

    poisoned = copy.deepcopy(ir_module)
    poisoned["helpers"][helper_func_index]["body"] = _poison_body_for_result(ret_type)

    case_executed: list[bool] = []
    for i32_args, typed_args, _expect, mem_hex_opt in normalized_cases:
        try:
            poison_res = mc.run(
                args=i32_args,
                typed_args=typed_args,
                ir=poisoned,
                memory_hex=mem_hex_opt,
                fuel=fuel,
                link_builtin=import_count > 0,
            )
        except ManifoldError as exc:
            err_l = str(exc).lower()
            if "trapped" in err_l or "wasm trap" in err_l or "integer divide by zero" in err_l:
                case_executed.append(True)
                continue
            return {
                "helper_func_index": helper_func_index,
                "import_count": import_count,
                "wasm_func_index": wasm_func_index,
                "static_target_present": static_target_present,
                "execution_status": "unknown",
                "orig_all_passed": orig_all_passed,
                "preexisting_trap": False,
                "cases_tested": len(normalized_cases),
                "cases_executed": sum(1 for x in case_executed if x),
                "case_executed": case_executed,
                "output_sensitivity": "not_tested",
                "sensitivity_note": None,
            }
        did_trap = bool(poison_res.get("trapped")) or (
            not poison_res.get("ok") and "trap" in str(poison_res.get("error", "")).lower()
        )
        case_executed.append(did_trap)

    cases_executed = sum(1 for x in case_executed if x)
    if cases_executed == len(normalized_cases):
        execution_status = "executed_all_cases"
    elif cases_executed > 0:
        execution_status = "executed_some_cases"
    else:
        execution_status = "not_executed"

    sensitivity_note: str | None = None
    if not check_output_sensitivity:
        output_sensitivity = "not_tested"
    elif cases_executed == 0:
        output_sensitivity = "not_executed"
        sensitivity_note = (
            "controlled_return_perturbation_on_given_cases_only_not_general_necessity"
        )
    else:
        sensitivity_note = (
            "controlled_return_perturbation_on_given_cases_only_not_general_necessity"
        )
        perturb_vals: tuple[int | float, ...] = (
            (0.0, 1.0, 1337.0) if ret_type in ("f32", "f64") else (0, 1, 1337)
        )
        any_changed = False
        for pv in perturb_vals:
            perturbed = copy.deepcopy(ir_module)
            perturbed["helpers"][helper_func_index]["body"] = _const_body_for_result(ret_type, pv)
            for c_idx, (i32_args, typed_args, _expect, mem_hex_opt) in enumerate(normalized_cases):
                if not case_executed[c_idx]:
                    continue
                try:
                    p_res = mc.run(
                        args=i32_args,
                        typed_args=typed_args,
                        ir=perturbed,
                        memory_hex=mem_hex_opt,
                        fuel=fuel,
                        link_builtin=import_count > 0,
                    )
                except ManifoldError:
                    any_changed = True
                    break
                if _extract_result_signature(p_res) != orig_outputs[c_idx]:
                    any_changed = True
                    break
            if any_changed:
                break
        output_sensitivity = "output_sensitive" if any_changed else "discarded_or_insensitive"

    return {
        "helper_func_index": helper_func_index,
        "import_count": import_count,
        "wasm_func_index": wasm_func_index,
        "static_target_present": static_target_present,
        "execution_status": execution_status,
        "orig_all_passed": orig_all_passed,
        "preexisting_trap": False,
        "cases_tested": len(normalized_cases),
        "cases_executed": cases_executed,
        "case_executed": case_executed,
        "output_sensitivity": output_sensitivity,
        "sensitivity_note": sensitivity_note,
    }


def verify_helper_actually_executed(
    mc: ManifoldClient,
    ir_module: dict[str, Any],
    cases: Sequence[Any],
    *,
    helper_func_index: int = 0,
    fuel: int = 200_000,
    require_all_cases: bool = False,
) -> bool:
    """Prove dynamically in Wasmtime that `helpers[helper_func_index]` executed.

    Strategy:
    1. Run the original module on every case and ensure all succeed (and match `expect` if given).
    2. Clone `ir_module`, replace `helpers[helper_func_index].body` with a valid unconditional
       divide-by-zero trap sentinel, and re-run every case in Wasmtime.
    3. A trap proves control flow dynamically entered `helpers[helper_func_index]`. Dead or
       unreachable `call_local` sites never trap and therefore return `False`.
    """
    info = inspect_helper_execution(
        mc,
        ir_module,
        cases,
        helper_func_index=helper_func_index,
        fuel=fuel,
        check_output_sensitivity=False,
    )
    if require_all_cases:
        return bool(info["execution_status"] == "executed_all_cases")
    return bool(info["execution_status"] in ("executed_all_cases", "executed_some_cases"))
