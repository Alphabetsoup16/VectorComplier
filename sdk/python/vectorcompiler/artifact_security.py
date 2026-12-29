"""Zero-ambient-authority capability firewall, proof-scope-safe disk cache,
and policy-gated pooled Wasm artifact runner.

Self-contained runtime security primitives with zero mandatory third-party
dependencies. Optionally wraps native pooled bindings
(``vectorcompiler._vc_py.{CompiledWindow, CompiledI32}``) when installed.
"""

from __future__ import annotations

import hashlib
import importlib
import json
import re
import sqlite3
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, TypeVar

GENESIS_HASH = "0" * 64

_WASM_MAGIC = b"\x00asm\x01\x00\x00\x00"

PROOF_RANK: dict[str, int] = {
    "unverified": 0,
    "sampled_pass": 1,
    "cegar_blackbox": 2,
    "formal_proven": 3,
}


def _sha256_str(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


@dataclass(frozen=True)
class CapabilityPolicy:
    """Allowlist and size policy enforced before Wasm instantiation."""

    allowed_imports: frozenset[str] = frozenset()
    max_component_bytes: int = 262_144
    require_zero_ambient: bool = True


def _read_uleb128(data: bytes, pos: int) -> tuple[int, int]:
    val = 0
    shift = 0
    while True:
        if pos >= len(data):
            raise ValueError("wasm_truncated_uleb128")
        byte = data[pos]
        pos += 1
        val |= (byte & 0x7F) << shift
        if (byte & 0x80) == 0:
            return val, pos
        shift += 7
        if shift > 35:
            raise ValueError("wasm_uleb128_overflow")


def _encode_uleb128(value: int) -> bytes:
    if value < 0:
        raise ValueError("negative_uleb128")
    out = bytearray()
    while True:
        byte = value & 0x7F
        value >>= 7
        if value:
            out.append(byte | 0x80)
        else:
            out.append(byte)
            return bytes(out)


def _read_name(data: bytes, pos: int) -> tuple[str, int]:
    length, pos = _read_uleb128(data, pos)
    end = pos + length
    if end > len(data):
        raise ValueError("wasm_truncated_name")
    return data[pos:end].decode("utf-8", errors="replace"), end


def _skip_limits(data: bytes, pos: int) -> int:
    flag = data[pos]
    pos += 1
    _, pos = _read_uleb128(data, pos)
    if flag & 0x01:
        _, pos = _read_uleb128(data, pos)
    return pos


def inspect_core_wasm_imports(wasm_bytes: bytes) -> list[tuple[str, str]]:
    """Parse Import Section (id=2) from core Wasm bytes into ``(module, name)`` pairs.

    For WebAssembly Component Model binaries (version ``\\x0d\\x00\\x01\\x00``),
    conservatively scans embedded ``wasi:*`` import descriptors.
    """
    if len(wasm_bytes) < 8 or wasm_bytes[:4] != b"\x00asm":
        raise ValueError("not_a_wasm_binary")
    if wasm_bytes[4:8] != b"\x01\x00\x00\x00":
        text = wasm_bytes.decode("latin-1")
        hits = sorted(set(re.findall(r"wasi:[a-z0-9-]+/[a-z0-9.-]+(?:@[0-9.]+)?", text)))
        return [(hit, "*") for hit in hits]

    imports: list[tuple[str, str]] = []
    pos = 8
    while pos < len(wasm_bytes):
        sec_id = wasm_bytes[pos]
        pos += 1
        sec_len, pos = _read_uleb128(wasm_bytes, pos)
        sec_end = pos + sec_len
        if sec_end > len(wasm_bytes):
            raise ValueError("wasm_truncated_section")
        if sec_id == 2:
            sub = pos
            count, sub = _read_uleb128(wasm_bytes, sub)
            for _ in range(count):
                mod_name, sub = _read_name(wasm_bytes, sub)
                field_name, sub = _read_name(wasm_bytes, sub)
                if sub >= sec_end:
                    raise ValueError("wasm_truncated_import_desc")
                kind = wasm_bytes[sub]
                sub += 1
                if kind == 0x00:  # function type index
                    _, sub = _read_uleb128(wasm_bytes, sub)
                elif kind == 0x01:  # table
                    sub += 1
                    sub = _skip_limits(wasm_bytes, sub)
                elif kind == 0x02:  # memory
                    sub = _skip_limits(wasm_bytes, sub)
                elif kind == 0x03:  # global
                    sub += 2
                elif kind == 0x04:  # tag
                    sub += 1
                    _, sub = _read_uleb128(wasm_bytes, sub)
                else:
                    raise ValueError(f"wasm_unknown_import_kind:{kind}")
                imports.append((mod_name, field_name))
            break
        pos = sec_end
    return imports


def inspect_wit_imports(wit_text: str) -> list[str]:
    """Extract all ``import ...`` and ``wasi:*`` capability references from WIT text."""
    found: list[str] = []
    for raw in str(wit_text or "").splitlines():
        line = raw.split("//", 1)[0].strip()
        if not line:
            continue
        match = re.match(r"^import\s+([^;\s{]+)", line)
        if match:
            found.append(match.group(1))
        for wasi_ref in re.findall(r"wasi:[a-z0-9-]+/[a-z0-9.-]+(?:@[0-9.]+)?", line):
            found.append(wasi_ref)
    return sorted(set(found))


def _import_allowed(spec: str, mod_name: str, allowed: frozenset[str]) -> bool:
    if spec in allowed or mod_name in allowed:
        return True
    return any(
        pat.endswith("*") and (spec.startswith(pat[:-1]) or mod_name.startswith(pat[:-1]))
        for pat in allowed
    )


def check_capability_policy(
    wasm_bytes: bytes,
    policy: CapabilityPolicy | None = None,
    *,
    wit_text: str | None = None,
) -> dict[str, Any]:
    """Verify a core Wasm or component binary against a ``CapabilityPolicy``."""
    pol = policy or CapabilityPolicy()
    violations: list[str] = []
    detected: list[str] = []
    digest = hashlib.sha256(wasm_bytes).hexdigest()

    if len(wasm_bytes) > pol.max_component_bytes:
        violations.append(f"size_exceeded:{len(wasm_bytes)}>{pol.max_component_bytes}")

    try:
        core_imports = inspect_core_wasm_imports(wasm_bytes)
    except ValueError as exc:
        violations.append(f"parse_error:{exc}")
        core_imports = []

    for mod_name, field_name in core_imports:
        full = f"{mod_name}:{field_name}" if field_name != "*" else mod_name
        detected.append(full)
        if (pol.require_zero_ambient and not pol.allowed_imports) or not _import_allowed(
            full, mod_name, pol.allowed_imports
        ):
            violations.append(f"unauthorized_import:{full}")

    if wit_text:
        for wit_imp in inspect_wit_imports(wit_text):
            detected.append(f"wit:{wit_imp}")
            if (pol.require_zero_ambient and not pol.allowed_imports) or not _import_allowed(
                wit_imp, wit_imp, pol.allowed_imports
            ):
                violations.append(f"unauthorized_wit_import:{wit_imp}")

    return {
        "allowed": len(violations) == 0,
        "violations": sorted(set(violations)),
        "detected_imports": sorted(set(detected)),
        "wasm_sha256": digest,
        "size_bytes": len(wasm_bytes),
    }


def build_synthetic_importing_wasm(mod_name: str, field_name: str) -> bytes:
    """Build a minimal valid core Wasm binary declaring one function import for testing."""
    type_sec_body = bytes([0x01, 0x60, 0x00, 0x00])
    type_sec = bytes([0x01]) + _encode_uleb128(len(type_sec_body)) + type_sec_body

    mod_b = mod_name.encode("utf-8")
    field_b = field_name.encode("utf-8")
    imp_entry = (
        _encode_uleb128(len(mod_b))
        + mod_b
        + _encode_uleb128(len(field_b))
        + field_b
        + bytes([0x00, 0x00])
    )
    imp_sec_body = bytes([0x01]) + imp_entry
    imp_sec = bytes([0x02]) + _encode_uleb128(len(imp_sec_body)) + imp_sec_body
    return _WASM_MAGIC + type_sec + imp_sec


@dataclass(frozen=True)
class CachedArtifact:
    """Immutable cache record tagged with its verified ``proof_scope``."""

    cache_key: str
    wit_abi: str
    wasm_sha256: str
    proof_scope: str
    component_b64: str
    cert_bundle: dict[str, Any] | None


class ContentAddressedArtifactCache:
    """In-memory content-addressed cache enforcing monotonic ``proof_scope``."""

    def __init__(self) -> None:
        self._store: dict[tuple[str, str, str, str], CachedArtifact] = {}

    @staticmethod
    def _base_key(
        spec_sha: str, wit_abi: str, wasm_sha: str, host_policy_sha: str
    ) -> tuple[str, str, str, str]:
        return (spec_sha, wit_abi, wasm_sha, host_policy_sha)

    def put(
        self,
        *,
        spec_sha: str,
        wit_abi: str,
        wasm_sha: str,
        host_policy_sha: str,
        proof_scope: str,
        component_b64: str,
        cert_bundle: dict[str, Any] | None = None,
    ) -> CachedArtifact:
        if proof_scope not in PROOF_RANK:
            raise ValueError(f"unknown_proof_scope:{proof_scope}")
        bk = self._base_key(spec_sha, wit_abi, wasm_sha, host_policy_sha)
        ck = _sha256_str(f"{spec_sha}:{wit_abi}:{wasm_sha}:{host_policy_sha}:{proof_scope}")
        art = CachedArtifact(ck, wit_abi, wasm_sha, proof_scope, component_b64, cert_bundle)
        prev = self._store.get(bk)
        if prev is None or PROOF_RANK[proof_scope] >= PROOF_RANK[prev.proof_scope]:
            self._store[bk] = art
            return art
        return prev

    def get(
        self,
        *,
        spec_sha: str,
        wit_abi: str,
        wasm_sha: str,
        host_policy_sha: str,
        required_proof_scope: str,
    ) -> CachedArtifact | None:
        if required_proof_scope not in PROOF_RANK:
            raise ValueError(f"unknown_proof_scope:{required_proof_scope}")
        art = self._store.get(self._base_key(spec_sha, wit_abi, wasm_sha, host_policy_sha))
        if art is None or PROOF_RANK[art.proof_scope] < PROOF_RANK[required_proof_scope]:
            return None
        return art


class DiskArtifactCache:
    """SQLite-backed persistent content-addressed cache enforcing monotonic ``proof_scope``."""

    def __init__(self, db_path: str | Path) -> None:
        self.db_path = Path(db_path)
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self._conn = sqlite3.connect(str(self.db_path))
        self._conn.execute(
            """
            CREATE TABLE IF NOT EXISTS artifacts (
                spec_sha TEXT NOT NULL,
                wit_abi TEXT NOT NULL,
                wasm_sha256 TEXT NOT NULL,
                host_policy_sha TEXT NOT NULL,
                cache_key TEXT NOT NULL,
                proof_scope TEXT NOT NULL,
                proof_rank INTEGER NOT NULL,
                component_b64 TEXT NOT NULL,
                cert_json TEXT,
                PRIMARY KEY (spec_sha, wit_abi, wasm_sha256, host_policy_sha)
            )
            """
        )
        self._conn.commit()

    def close(self) -> None:
        self._conn.close()

    def __enter__(self) -> DiskArtifactCache:
        return self

    def __exit__(self, *_exc: object) -> None:
        self.close()

    def count(self) -> int:
        row = self._conn.execute("SELECT COUNT(*) FROM artifacts").fetchone()
        return int(row[0]) if row else 0

    def put(
        self,
        *,
        spec_sha: str,
        wit_abi: str,
        wasm_sha: str,
        host_policy_sha: str,
        proof_scope: str,
        component_b64: str,
        cert_bundle: dict[str, Any] | None = None,
    ) -> CachedArtifact:
        if proof_scope not in PROOF_RANK:
            raise ValueError(f"unknown_proof_scope:{proof_scope}")
        rank = PROOF_RANK[proof_scope]
        prev = self._conn.execute(
            "SELECT cache_key, wit_abi, wasm_sha256, proof_scope, proof_rank, "
            "component_b64, cert_json FROM artifacts "
            "WHERE spec_sha=? AND wit_abi=? AND wasm_sha256=? AND host_policy_sha=?",
            (spec_sha, wit_abi, wasm_sha, host_policy_sha),
        ).fetchone()
        if prev is not None and int(prev[4]) > rank:
            return CachedArtifact(
                cache_key=str(prev[0]),
                wit_abi=str(prev[1]),
                wasm_sha256=str(prev[2]),
                proof_scope=str(prev[3]),
                component_b64=str(prev[5]),
                cert_bundle=json.loads(prev[6]) if prev[6] else None,
            )
        ck = _sha256_str(f"{spec_sha}:{wit_abi}:{wasm_sha}:{host_policy_sha}:{proof_scope}")
        cert_s = json.dumps(cert_bundle, sort_keys=True) if cert_bundle is not None else None
        self._conn.execute(
            """
            INSERT OR REPLACE INTO artifacts
            (spec_sha, wit_abi, wasm_sha256, host_policy_sha, cache_key,
             proof_scope, proof_rank, component_b64, cert_json)
            VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                spec_sha,
                wit_abi,
                wasm_sha,
                host_policy_sha,
                ck,
                proof_scope,
                rank,
                component_b64,
                cert_s,
            ),
        )
        self._conn.commit()
        return CachedArtifact(ck, wit_abi, wasm_sha, proof_scope, component_b64, cert_bundle)

    def get(
        self,
        *,
        spec_sha: str,
        wit_abi: str,
        wasm_sha: str,
        host_policy_sha: str,
        required_proof_scope: str,
    ) -> CachedArtifact | None:
        if required_proof_scope not in PROOF_RANK:
            raise ValueError(f"unknown_proof_scope:{required_proof_scope}")
        row = self._conn.execute(
            "SELECT cache_key, wit_abi, wasm_sha256, proof_scope, proof_rank, "
            "component_b64, cert_json FROM artifacts "
            "WHERE spec_sha=? AND wit_abi=? AND wasm_sha256=? AND host_policy_sha=?",
            (spec_sha, wit_abi, wasm_sha, host_policy_sha),
        ).fetchone()
        if row is None or int(row[4]) < PROOF_RANK[required_proof_scope]:
            return None
        return CachedArtifact(
            cache_key=str(row[0]),
            wit_abi=str(row[1]),
            wasm_sha256=str(row[2]),
            proof_scope=str(row[3]),
            component_b64=str(row[5]),
            cert_bundle=json.loads(row[6]) if row[6] else None,
        )


class PooledArtifactRunner:
    """Policy-gated compiled Wasm pool backed by optional ``vectorcompiler._vc_py`` bindings."""

    def __init__(self, policy: CapabilityPolicy | None = None) -> None:
        self.policy = policy or CapabilityPolicy()
        self._native: Any | None = None
        try:
            self._native = importlib.import_module("vectorcompiler._vc_py")
        except ImportError:
            self._native = None
        self._windows: dict[str, Any] = {}
        self._scalars: dict[str, Any] = {}

    @property
    def has_pool(self) -> bool:
        return (
            self._native is not None
            and hasattr(self._native, "CompiledWindow")
            and hasattr(self._native, "CompiledI32")
        )

    def load_window(self, key: str, wasm_bytes: bytes, *, workers: int = 4) -> dict[str, Any]:
        fw = check_capability_policy(wasm_bytes, self.policy)
        if not fw["allowed"]:
            raise PermissionError(f"capability_firewall_rejected:{fw['violations']}")
        if not self.has_pool or self._native is None:
            raise RuntimeError("vectorcompiler._vc_py_unavailable")
        self._windows[key] = self._native.CompiledWindow(bytes(wasm_bytes), int(workers))
        return fw

    def run_window(
        self,
        key: str,
        data: bytes,
        stride: int,
        ranges: list[tuple[int, int]],
        *,
        context: int | None = None,
    ) -> list[int]:
        return list(self._windows[key].run(data, int(stride), ranges, context))

    def load_scalar(self, key: str, wasm_bytes: bytes) -> dict[str, Any]:
        fw = check_capability_policy(wasm_bytes, self.policy)
        if not fw["allowed"]:
            raise PermissionError(f"capability_firewall_rejected:{fw['violations']}")
        if not self.has_pool or self._native is None:
            raise RuntimeError("vectorcompiler._vc_py_unavailable")
        self._scalars[key] = self._native.CompiledI32(bytes(wasm_bytes))
        return fw

    def run_scalar_batch(
        self,
        key: str,
        rows: list[list[int]],
        *,
        export: str = "run",
        fuel: int = 500_000,
    ) -> list[int]:
        return list(self._scalars[key].run_batch(rows, export=export, fuel=fuel))


def _compute_entry_hash(prev_hash: str, payload: dict[str, Any]) -> str:
    canonical = json.dumps(payload, sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(f"{prev_hash}:{canonical}".encode()).hexdigest()


@dataclass(frozen=True)
class AuditEntry:
    """Single immutable record in an :class:`AuditReplayLog` hash chain."""

    seq: int
    timestamp_ms: int
    event_kind: str
    spec_sha256: str
    wasm_sha256: str
    proof_scope: str
    policy_sha256: str
    inputs_sha256: str
    outputs_sha256: str
    prev_hash: str
    entry_hash: str

    def to_dict(self) -> dict[str, Any]:
        return {
            "seq": self.seq,
            "timestamp_ms": self.timestamp_ms,
            "event_kind": self.event_kind,
            "spec_sha256": self.spec_sha256,
            "wasm_sha256": self.wasm_sha256,
            "proof_scope": self.proof_scope,
            "policy_sha256": self.policy_sha256,
            "inputs_sha256": self.inputs_sha256,
            "outputs_sha256": self.outputs_sha256,
            "prev_hash": self.prev_hash,
            "entry_hash": self.entry_hash,
        }


_AuditReplayLogT = TypeVar("_AuditReplayLogT", bound="_AuditReplayLog")


class _AuditReplayLog:
    """Shared storage and verification for the audit ledger."""

    def __init__(self, db_path: str | Path, jsonl_path: str | Path | None = None) -> None:
        self.db_path = Path(db_path)
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self.jsonl_path = Path(jsonl_path) if jsonl_path is not None else None
        if self.jsonl_path is not None:
            self.jsonl_path.parent.mkdir(parents=True, exist_ok=True)
        self._conn = sqlite3.connect(str(self.db_path))
        self._conn.execute(
            """
            CREATE TABLE IF NOT EXISTS audit_log (
                seq INTEGER PRIMARY KEY AUTOINCREMENT,
                timestamp_ms INTEGER NOT NULL,
                event_kind TEXT NOT NULL,
                spec_sha256 TEXT NOT NULL,
                wasm_sha256 TEXT NOT NULL,
                proof_scope TEXT NOT NULL,
                policy_sha256 TEXT NOT NULL,
                inputs_sha256 TEXT NOT NULL,
                outputs_sha256 TEXT NOT NULL,
                prev_hash TEXT NOT NULL,
                entry_hash TEXT NOT NULL
            )
            """
        )
        self._conn.commit()

    def close(self) -> None:
        self._conn.close()

    def __enter__(self: _AuditReplayLogT) -> _AuditReplayLogT:
        return self

    def __exit__(self, *_exc: object) -> None:
        self.close()

    def count(self) -> int:
        row = self._conn.execute("SELECT COUNT(*) FROM audit_log").fetchone()
        return int(row[0]) if row else 0

    def append(
        self,
        *,
        event_kind: str,
        spec_sha256: str,
        wasm_sha256: str,
        proof_scope: str,
        policy_sha256: str,
        inputs_sha256: str,
        outputs_sha256: str,
        timestamp_ms: int | None = None,
    ) -> AuditEntry:
        last = self._conn.execute(
            "SELECT entry_hash FROM audit_log ORDER BY seq DESC LIMIT 1"
        ).fetchone()
        prev_hash = str(last[0]) if last else GENESIS_HASH
        ts = int(time.time() * 1000) if timestamp_ms is None else int(timestamp_ms)
        payload = {
            "timestamp_ms": ts,
            "event_kind": event_kind,
            "spec_sha256": spec_sha256,
            "wasm_sha256": wasm_sha256,
            "proof_scope": proof_scope,
            "policy_sha256": policy_sha256,
            "inputs_sha256": inputs_sha256,
            "outputs_sha256": outputs_sha256,
        }
        entry_hash = _compute_entry_hash(prev_hash, payload)
        cur = self._conn.execute(
            """
            INSERT INTO audit_log
            (timestamp_ms, event_kind, spec_sha256, wasm_sha256, proof_scope,
             policy_sha256, inputs_sha256, outputs_sha256, prev_hash, entry_hash)
            VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                ts,
                event_kind,
                spec_sha256,
                wasm_sha256,
                proof_scope,
                policy_sha256,
                inputs_sha256,
                outputs_sha256,
                prev_hash,
                entry_hash,
            ),
        )
        self._conn.commit()
        entry = AuditEntry(
            seq=int(cur.lastrowid or 0),
            timestamp_ms=ts,
            event_kind=event_kind,
            spec_sha256=spec_sha256,
            wasm_sha256=wasm_sha256,
            proof_scope=proof_scope,
            policy_sha256=policy_sha256,
            inputs_sha256=inputs_sha256,
            outputs_sha256=outputs_sha256,
            prev_hash=prev_hash,
            entry_hash=entry_hash,
        )
        if self.jsonl_path is not None:
            with self.jsonl_path.open("a", encoding="utf-8") as fh:
                fh.write(json.dumps(entry.to_dict(), sort_keys=True) + "\n")
        return entry

    def _first_chain_error(self) -> tuple[int, str] | None:
        expected_prev = GENESIS_HASH
        rows = self._conn.execute(
            """
            SELECT seq, timestamp_ms, event_kind, spec_sha256, wasm_sha256, proof_scope,
                   policy_sha256, inputs_sha256, outputs_sha256, prev_hash, entry_hash
            FROM audit_log ORDER BY seq ASC
            """
        ).fetchall()
        for row in rows:
            seq = int(row[0])
            payload = {
                "timestamp_ms": int(row[1]),
                "event_kind": str(row[2]),
                "spec_sha256": str(row[3]),
                "wasm_sha256": str(row[4]),
                "proof_scope": str(row[5]),
                "policy_sha256": str(row[6]),
                "inputs_sha256": str(row[7]),
                "outputs_sha256": str(row[8]),
            }
            if str(row[9]) != expected_prev:
                return seq, "broken_prev_hash"
            recomputed = _compute_entry_hash(expected_prev, payload)
            if str(row[10]) != recomputed:
                return seq, "tampered_entry_hash"
            expected_prev = recomputed
        return None


class AuditReplayLog(_AuditReplayLog):
    """SQLite-backed hash-chained immutable audit ledger with optional JSONL export."""

    def verify_chain(self) -> tuple[bool, int | None]:
        """Verify every SHA-256 link in SQLite order; return ``(ok, bad_seq)``."""
        error = self._first_chain_error()
        if error is None:
            return True, None
        seq, _ = error
        return False, seq
