"""Standalone deterministic Arena verification, proof-scope cache, and Ed25519 receipts.

Provides zero-ML utilities over ``ArenaMicroIRSpec`` and the optional native ``_vc_py``
extension so callers can compile, execute with ``0xA5`` canary isolation, verify
examples/properties, cache verified artifacts by content and proof scope, and sign or
strict-verify Ed25519 ``DSSEv1`` receipts.
"""

from __future__ import annotations

import base64
import hashlib
import json
import re
import struct
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from .arena_contracts import (
    ArenaContract,
    validate_contract_for_output_mode,
    verify_arena_contract_z3,
)
from .arena_micro_ir import (
    MAX_OUT_ELEMS,
    ArenaMicroIRSpec,
    elem_stride,
    lower_arena_micro_ir_module,
    run_arena_micro_ir_wasm,
    validate_arena_micro_ir,
)
from .native_accel import AccelBackend, _try_import_native, has_native_ed25519

PROOF_SCOPE_EXAMPLE_CHECKED = "example_checked"
PROOF_SCOPE_INFERRED_CONTRACT_PROVEN = "inferred_contract_proven"
PROOF_SCOPE_PROPERTY_AND_EXAMPLE_CHECKED = "property_and_example_checked"
PROOF_SCOPE_FORMAL_PROVEN = "formal_proven"

PROOF_SCOPE_STRENGTH: dict[str, int] = {
    PROOF_SCOPE_EXAMPLE_CHECKED: 1,
    PROOF_SCOPE_INFERRED_CONTRACT_PROVEN: 2,
    PROOF_SCOPE_PROPERTY_AND_EXAMPLE_CHECKED: 3,
    PROOF_SCOPE_FORMAL_PROVEN: 4,
}

DSSE_VERIFIED_ARENA_PAYLOAD_TYPE = "application/vnd.vectorcompiler.verified-arena.v1+json"
DSSE_VERIFIED_ARENA_DAG_PAYLOAD_TYPE = "application/vnd.vectorcompiler.verified-arena-dag.v1+json"
DSSE_VERIFIED_COMPONENT_PAYLOAD_TYPE = "application/vnd.vectorcompiler.verified-component.v1+json"
DSSE_VERIFIED_HOSTED_MODULE_PAYLOAD_TYPE = (
    "application/vnd.vectorcompiler.verified-hosted-module.v1+json"
)

_WASM_CORE_MAGIC = b"\x00asm\x01\x00\x00\x00"
_COMPONENT_MAGIC = b"\x00asm\x0d\x00\x01\x00"
_WIT_IMPORT_RE = re.compile(r"^\s*import\s+([^;\s{]+)")
_WIT_WASI_RE = re.compile(r"wasi:[a-z0-9-]+/[a-z0-9.-]+(?:@[0-9.]+)?")


def _sha256_hex(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _normalize_spec_label(spec_label: str) -> str:
    return re.sub(r"\s+", " ", str(spec_label)).strip()


def proof_scope_satisfies(actual: str | None, required: str | None) -> bool:
    """Return ``True`` iff ``actual`` is a known proof scope at least as strong as ``required``."""
    if required is None:
        return actual in PROOF_SCOPE_STRENGTH
    if actual not in PROOF_SCOPE_STRENGTH or required not in PROOF_SCOPE_STRENGTH:
        return False
    return PROOF_SCOPE_STRENGTH[actual] >= PROOF_SCOPE_STRENGTH[required]


def _require_native_ed25519() -> Any:
    mod = _try_import_native()
    if mod is None or not has_native_ed25519(native_module=mod):
        raise RuntimeError(
            "Native Ed25519 DSSEv1 bindings are unavailable; install the prebuilt "
            "vectorcompiler-native wheel or pass a custom signer/verifier."
        )
    return mod


def _normalize_import_key(module: str, name: str | None) -> str:
    mod_s = str(module).strip()
    if not mod_s:
        raise ValueError("empty_import_module")
    if name is None:
        return mod_s
    name_s = str(name).strip()
    if not name_s:
        raise ValueError("empty_import_name")
    return f"{mod_s}:{name_s}"


def _extract_ir_declared_imports(ir_module: dict[str, Any]) -> list[str]:
    raw = ir_module.get("imports")
    if raw is None:
        return []
    if not isinstance(raw, list):
        raise ValueError("invalid_ir_imports_type")
    found: list[str] = []
    for item in raw:
        if not isinstance(item, dict):
            raise ValueError("invalid_ir_import_entry")
        mod_val = item.get("module")
        if not isinstance(mod_val, str) or not mod_val.strip():
            raise ValueError("invalid_ir_import_module")
        name_val = item.get("name")
        if name_val is not None and (not isinstance(name_val, str) or not name_val.strip()):
            raise ValueError("invalid_ir_import_name")
        found.append(_normalize_import_key(mod_val, name_val))
    return sorted(set(found))


def _read_leb128_u(data: bytes, pos: int, end: int, *, max_bits: int = 32) -> tuple[int, int]:
    result = 0
    shift = 0
    while True:
        if pos >= end:
            raise ValueError("truncated_wasm_leb128")
        byte = data[pos]
        pos += 1
        result |= (byte & 0x7F) << shift
        if (byte & 0x80) == 0:
            if shift >= max_bits and byte != 0:
                raise ValueError("wasm_leb128_overflow")
            return result, pos
        shift += 7
        if shift > max_bits + 7:
            raise ValueError("wasm_leb128_overflow")


def _read_leb128_s(data: bytes, pos: int, end: int, *, max_bits: int = 33) -> tuple[int, int]:
    result = 0
    shift = 0
    while True:
        if pos >= end:
            raise ValueError("truncated_wasm_sleb128")
        byte = data[pos]
        pos += 1
        result |= (byte & 0x7F) << shift
        shift += 7
        if (byte & 0x80) == 0:
            if shift < max_bits and (byte & 0x40):
                result |= -(1 << shift)
            return result, pos
        if shift > max_bits + 7:
            raise ValueError("wasm_sleb128_overflow")


def _read_wasm_name(data: bytes, pos: int, end: int) -> tuple[str, int]:
    n_len, pos = _read_leb128_u(data, pos, end)
    if pos + n_len > end:
        raise ValueError("truncated_wasm_name")
    raw = data[pos : pos + n_len]
    try:
        return raw.decode("utf-8"), pos + n_len
    except UnicodeDecodeError as exc:
        raise ValueError("invalid_wasm_utf8") from exc


def _skip_wasm_limits(data: bytes, pos: int, end: int) -> int:
    if pos >= end:
        raise ValueError("truncated_wasm_limits")
    flags = data[pos]
    pos += 1
    max_bits = 64 if (flags & 0x04) else 32
    _, pos = _read_leb128_u(data, pos, end, max_bits=max_bits)
    if flags & 0x01:
        _, pos = _read_leb128_u(data, pos, end, max_bits=max_bits)
    return pos


def _parse_wasm_imports_bytes(wasm_bytes: bytes) -> list[str]:
    if len(wasm_bytes) < 8 or wasm_bytes[:8] != _WASM_CORE_MAGIC:
        raise ValueError("invalid_wasm_magic")
    total = len(wasm_bytes)
    pos = 8
    found: list[str] = []
    seen_import_sec = False
    while pos < total:
        sec_id = wasm_bytes[pos]
        pos += 1
        sec_size, pos = _read_leb128_u(wasm_bytes, pos, total)
        sec_end = pos + sec_size
        if sec_end > total:
            raise ValueError("truncated_wasm_section")
        if sec_id == 2:
            if seen_import_sec:
                raise ValueError("duplicate_wasm_import_section")
            seen_import_sec = True
            count, pos = _read_leb128_u(wasm_bytes, pos, sec_end)
            for _ in range(count):
                mod_name, pos = _read_wasm_name(wasm_bytes, pos, sec_end)
                field_name, pos = _read_wasm_name(wasm_bytes, pos, sec_end)
                if pos >= sec_end:
                    raise ValueError("truncated_wasm_import_desc")
                kind = wasm_bytes[pos]
                pos += 1
                if kind == 0x00:
                    _, pos = _read_leb128_u(wasm_bytes, pos, sec_end)
                elif kind == 0x01:
                    if pos >= sec_end:
                        raise ValueError("truncated_wasm_table_type")
                    reftype = wasm_bytes[pos]
                    pos += 1
                    if reftype in (0x63, 0x64):
                        _, pos = _read_leb128_s(wasm_bytes, pos, sec_end)
                    pos = _skip_wasm_limits(wasm_bytes, pos, sec_end)
                elif kind == 0x02:
                    pos = _skip_wasm_limits(wasm_bytes, pos, sec_end)
                elif kind == 0x03:
                    if pos + 2 > sec_end:
                        raise ValueError("truncated_wasm_global_type")
                    pos += 2
                elif kind == 0x04:
                    if pos >= sec_end:
                        raise ValueError("truncated_wasm_tag_type")
                    pos += 1
                    _, pos = _read_leb128_u(wasm_bytes, pos, sec_end)
                else:
                    raise ValueError(f"unknown_wasm_import_kind:{kind}")
                found.append(_normalize_import_key(mod_name, field_name))
            if pos != sec_end:
                raise ValueError("malformed_wasm_import_section")
        else:
            pos = sec_end
    return sorted(set(found))


def inspect_wasm_imports(wasm_bytes: bytes) -> list[str]:
    """Extract and normalize sorted unique ``module:name`` imports from core Wasm bytes."""
    if not isinstance(wasm_bytes, (bytes, bytearray, memoryview)):
        raise ValueError("invalid_wasm_bytes_type")
    raw = bytes(wasm_bytes)
    if len(raw) < 8 or raw[:8] != _WASM_CORE_MAGIC:
        raise ValueError("invalid_wasm_magic")

    native_mod = _try_import_native()
    inspect_fn = getattr(native_mod, "inspect_imports", None) if native_mod is not None else None
    if callable(inspect_fn):
        try:
            items = inspect_fn(raw)
        except Exception as exc:
            raise ValueError(f"inspect_wasm_imports_failed:{exc}") from exc
        norm: list[str] = []
        for item in items:
            if isinstance(item, dict):
                norm.append(_normalize_import_key(item["module"], item.get("name")))
            elif isinstance(item, (tuple, list)) and len(item) == 2:
                norm.append(_normalize_import_key(item[0], item[1]))
            elif isinstance(item, str):
                s = item.strip()
                if not s:
                    raise ValueError("empty_import_entry")
                norm.append(s)
            else:
                raise ValueError("invalid_native_import_entry")
        return sorted(set(norm))

    return _parse_wasm_imports_bytes(raw)


def _has_wildcard_allowlist(allowed_imports: Sequence[str] | None) -> bool:
    if allowed_imports is None:
        return False
    return any("*" in str(entry) for entry in allowed_imports)


def validate_import_allowlist(
    declared_imports: Sequence[str],
    *,
    allowed_imports: Sequence[str] | None = None,
    require_zero_ambient: bool = True,
) -> tuple[bool, list[str]]:
    """Strictly validate declared imports against zero-ambient or exact allowlist policy."""
    if _has_wildcard_allowlist(allowed_imports):
        return False, ["wildcard_allowlist_disallowed"]
    declared = sorted({str(imp).strip() for imp in declared_imports if str(imp).strip()})
    if require_zero_ambient:
        if declared:
            return False, [f"unauthorized_import:{imp}" for imp in declared]
        return True, []
    if allowed_imports is None:
        if declared:
            return False, ["missing_import_allowlist"]
        return True, []
    allow_set = {str(entry).strip() for entry in allowed_imports if str(entry).strip()}
    unauthorized = [f"unauthorized_import:{imp}" for imp in declared if imp not in allow_set]
    if unauthorized:
        return False, unauthorized
    return True, []


def _values_match(got_kind: str, got_val: Any, want_kind: str, want_val: Any) -> bool:
    if got_kind != want_kind:
        return False
    if got_kind == "scalar" and isinstance(want_val, float):
        return abs(float(got_val) - float(want_val)) <= 1e-4
    if got_kind in ("slice", "record"):
        if not isinstance(got_val, (list, tuple)) or not isinstance(want_val, (list, tuple)):
            return False
        if len(got_val) != len(want_val):
            return False
        for gv, wv in zip(got_val, want_val, strict=True):
            if isinstance(wv, float):
                if abs(float(gv) - float(wv)) > 1e-4:
                    return False
            elif gv != wv:
                return False
        return True
    return bool(got_val == want_val)


def _extract_result_kind_and_value(
    res: dict[str, Any],
    spec: ArenaMicroIRSpec,
) -> tuple[str, Any]:
    out_bytes = bytes(res.get("out_bytes") or b"")
    ret = res.get("ret")
    if spec.output_mode == "scalar":
        return "scalar", ret
    if spec.output_mode == "slice":
        count = int(ret) if ret is not None else -1
        if not 0 <= count <= MAX_OUT_ELEMS or len(out_bytes) != count * elem_stride(
            spec.out_elem_type
        ):
            raise ValueError("invalid_slice_length")
        if spec.out_elem_type == "u8":
            return "slice", list(out_bytes[:count])
        fmt = "<" + ("f" if spec.out_elem_type == "f32" else "i") * count
        return "slice", list(struct.unpack(fmt, out_bytes[: 4 * count])) if count > 0 else []
    if spec.output_mode == "record":
        if len(out_bytes) != 4 * len(spec.record_types):
            raise ValueError("invalid_record_length")
        vals: list[int | float] = []
        for idx, rt in enumerate(spec.record_types):
            chunk = out_bytes[4 * idx : 4 * (idx + 1)]
            vals.append(struct.unpack("<f" if rt == "f32" else "<i", chunk)[0])
        return "record", vals
    # `result_i32`: `[tag, payload]` where `0=Ok, 1=Err`.
    if len(out_bytes) != 8:
        raise ValueError("invalid_result_length")
    tag, payload = struct.unpack("<ii", out_bytes)
    if tag not in (0, 1) or tag != ret:
        raise ValueError("invalid_result_tag")
    return "result_i32", {"ok": tag == 0, "tag": int(tag), "value": int(payload)}


@dataclass(frozen=True)
class CachedArenaArtifact:
    """Content-addressed verified Wasm artifact bound to its exact proof scope."""

    cache_key: str
    spec_sha256: str
    abi_signature: str
    host_policy: str
    proof_scope: str
    ir_sha256: str
    wasm_sha256: str
    wasm_hex: str
    envelope: dict[str, Any] | None = None
    metadata: dict[str, Any] | None = None


class VerifiedArenaCache:
    """Compile-once cache enforcing ``wasm_sha256`` integrity and proof-scope monotonicity."""

    def __init__(self) -> None:
        self._entries: dict[str, CachedArenaArtifact] = {}

    @staticmethod
    def make_cache_key(
        spec_label: str,
        *,
        abi_signature: str,
        host_policy: str,
        proof_scope: str,
        verifier_digest: str = "",
    ) -> str:
        if proof_scope not in PROOF_SCOPE_STRENGTH:
            raise ValueError(f"unknown_proof_scope:{proof_scope}")
        canonical = json.dumps(
            {
                "normalized_spec": _normalize_spec_label(spec_label),
                "abi_signature": str(abi_signature),
                "host_policy": str(host_policy),
                "proof_scope": str(proof_scope),
                "verifier_digest": str(verifier_digest),
            },
            sort_keys=True,
            separators=(",", ":"),
        ).encode("utf-8")
        return _sha256_hex(canonical)

    def put(self, entry: CachedArenaArtifact) -> None:
        if entry.proof_scope not in PROOF_SCOPE_STRENGTH:
            raise ValueError(f"unknown_proof_scope:{entry.proof_scope}")
        raw_wasm = bytes.fromhex(entry.wasm_hex)
        if _sha256_hex(raw_wasm) != entry.wasm_sha256:
            raise ValueError("wasm_sha256_mismatch")
        self._entries[entry.cache_key] = entry

    def get(
        self,
        cache_key: str,
        *,
        min_proof_scope: str | None = None,
    ) -> CachedArenaArtifact | None:
        entry = self._entries.get(cache_key)
        if entry is None:
            return None
        if not proof_scope_satisfies(entry.proof_scope, min_proof_scope):
            return None
        try:
            raw_wasm = bytes.fromhex(entry.wasm_hex)
        except ValueError:
            return None
        if _sha256_hex(raw_wasm) != entry.wasm_sha256:
            return None
        return entry

    def to_dict(self) -> dict[str, Any]:
        payload = {
            k: {
                "cache_key": e.cache_key,
                "spec_sha256": e.spec_sha256,
                "abi_signature": e.abi_signature,
                "host_policy": e.host_policy,
                "proof_scope": e.proof_scope,
                "ir_sha256": e.ir_sha256,
                "wasm_sha256": e.wasm_sha256,
                "wasm_hex": e.wasm_hex,
                "envelope": e.envelope,
                "metadata": e.metadata,
            }
            for k, e in sorted(self._entries.items())
        }
        digest = _sha256_hex(
            json.dumps(payload, sort_keys=True, separators=(",", ":")).encode("utf-8")
        )
        return {"schema_version": 1, "integrity_sha256": digest, "entries": payload}

    def save(self, path: str | Path) -> None:
        p = Path(path)
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(json.dumps(self.to_dict(), indent=2, sort_keys=True) + "\n", encoding="utf-8")

    @classmethod
    def load(cls, path: str | Path) -> VerifiedArenaCache:
        data = json.loads(Path(path).read_text(encoding="utf-8"))
        if data.get("schema_version") != 1 or not isinstance(data.get("entries"), dict):
            raise ValueError("invalid_cache_schema")
        entries = data["entries"]
        digest = _sha256_hex(
            json.dumps(entries, sort_keys=True, separators=(",", ":")).encode("utf-8")
        )
        if digest != data.get("integrity_sha256"):
            raise ValueError("cache_integrity_mismatch")
        cache = cls()
        for k, raw in entries.items():
            entry = CachedArenaArtifact(**raw)
            if entry.cache_key != k:
                raise ValueError("cache_key_mismatch")
            cache.put(entry)
        return cache


def verify_arena_receipt(
    envelope: dict[str, Any],
    verifying_key_hex: str,
    *,
    min_proof_scope: str | None = None,
    require_isolation: bool = True,
    require_all_passed: bool = True,
    verifier: Callable[[str, str, str], bytes] | None = None,
) -> dict[str, Any]:
    """Strict-verify an Ed25519 ``DSSEv1`` Arena receipt and optional proof-scope policy."""
    if envelope.get("payloadType") != DSSE_VERIFIED_ARENA_PAYLOAD_TYPE:
        return {
            "ok": False,
            "error": "payload_type_mismatch",
            "proof_scope": None,
            "payload": None,
        }
    verify_fn = verifier if verifier is not None else _require_native_ed25519().verify_dsse_ed25519
    try:
        raw_payload = bytes(
            verify_fn(
                json.dumps(envelope, sort_keys=True, separators=(",", ":")),
                verifying_key_hex,
                DSSE_VERIFIED_ARENA_PAYLOAD_TYPE,
            )
        )
    except Exception:
        return {
            "ok": False,
            "error": "signature_mismatch",
            "proof_scope": None,
            "payload": None,
        }

    try:
        body = json.loads(raw_payload.decode("utf-8"))
    except Exception:
        return {
            "ok": False,
            "error": "invalid_payload_json",
            "proof_scope": None,
            "payload": None,
        }
    scope = body.get("proofScope")
    if min_proof_scope is not None and not proof_scope_satisfies(scope, min_proof_scope):
        return {
            "ok": False,
            "error": f"proof_scope_insufficient:got={scope},need={min_proof_scope}",
            "proof_scope": scope,
            "payload": body,
        }
    if require_isolation and body.get("allIsolationOk") is not True:
        return {
            "ok": False,
            "error": "isolation_not_attested",
            "proof_scope": scope,
            "payload": body,
        }
    if require_all_passed:
        c_tot = body.get("casesTotal")
        c_ok = body.get("casesPassed")
        p_tot = body.get("propertiesTotal")
        p_ok = body.get("propertiesPassed")
        if not isinstance(c_tot, int) or c_tot <= 0 or c_ok != c_tot:
            return {
                "ok": False,
                "error": "cases_not_all_passed",
                "proof_scope": scope,
                "payload": body,
            }
        if not isinstance(p_tot, int) or p_tot < 0 or p_ok != p_tot:
            return {
                "ok": False,
                "error": "properties_not_all_passed",
                "proof_scope": scope,
                "payload": body,
            }
    return {
        "ok": True,
        "error": "ok",
        "proof_scope": scope,
        "payload": body,
    }


def execute_and_attest_arena(
    mc: Any,
    spec: ArenaMicroIRSpec,
    cases: Sequence[dict[str, Any]],
    *,
    signing_key_hex: str,
    verifying_key_hex: str | None = None,
    properties: (
        Sequence[tuple[str, Callable[[Callable[..., dict[str, Any]]], bool | tuple[bool, str]]]]
        | None
    ) = None,
    contract: ArenaContract | None = None,
    contract_mode: str = "caller",
    contract_max_len: int = 3,
    spec_label: str = "",
    host_policy: str = "pure_arena_no_imports",
    cache: VerifiedArenaCache | None = None,
    fuel: int = 2_000_000,
    prefer_native: bool = True,
    signer: Callable[[str, bytes, str], str] | None = None,
    verifier: Callable[[str, str, str], bytes] | None = None,
) -> dict[str, Any]:
    """Validate, lower, execute with ``0xA5`` canary isolation, and sign a ``DSSEv1`` receipt."""
    case_list = list(cases)
    prop_list = list(properties or ())
    if not case_list:
        raise ValueError("empty_cases")
    if contract_mode not in ("caller", "inferred"):
        raise ValueError(f"invalid_contract_mode:{contract_mode}")
    ok_ir, err_ir = validate_arena_micro_ir(spec)
    if not ok_ir:
        raise ValueError(f"invalid_arena_ir:{err_ir}")

    contract_verdict: dict[str, Any] | None = None
    if contract is not None:
        ok_cm, err_cm = validate_contract_for_output_mode(
            contract,
            spec.output_mode,
            has_second_input=spec.has_second_input,
        )
        if not ok_cm:
            raise ValueError(f"invalid_contract_for_spec:{err_cm}")
        contract_verdict = verify_arena_contract_z3(spec, contract, max_len=contract_max_len)
        c_status = contract_verdict.get("status")
        if c_status == "sat":
            return {
                "ok": False,
                "error": f"contract_violated:{contract_verdict.get('violated_clause')}",
                "proof_scope": None,
                "ir_sha256": None,
                "wasm_sha256": None,
                "cases_passed": 0,
                "cases_total": len(case_list),
                "properties_passed": 0,
                "properties_total": len(prop_list),
                "all_isolation_ok": False,
                "results": [],
                "property_results": [],
                "contract_verdict": contract_verdict,
                "envelope": None,
                "verification": None,
            }
        if c_status == "unsat_bounded":
            proof_scope = (
                PROOF_SCOPE_FORMAL_PROVEN
                if contract_mode == "caller"
                else PROOF_SCOPE_INFERRED_CONTRACT_PROVEN
            )
        elif c_status == "concrete_passed":
            proof_scope = PROOF_SCOPE_PROPERTY_AND_EXAMPLE_CHECKED
        else:
            raise ValueError(f"unexpected_contract_status:{c_status}")
    else:
        proof_scope = (
            PROOF_SCOPE_PROPERTY_AND_EXAMPLE_CHECKED if prop_list else PROOF_SCOPE_EXAMPLE_CHECKED
        )

    mod = lower_arena_micro_ir_module(spec)
    ir_bytes = json.dumps(mod, sort_keys=True, separators=(",", ":")).encode("utf-8")
    ir_sha = _sha256_hex(ir_bytes)
    wasm_bytes = bytes(AccelBackend(client=mc).compile_wasm(mod))
    wasm_sha = _sha256_hex(wasm_bytes)

    all_iso = True
    exec_count = 0
    cases_passed = 0
    results: list[dict[str, Any]] = []
    for case in case_list:
        res = run_arena_micro_ir_wasm(
            mc,
            mod,
            spec,
            case["arr"],
            case.get("s0", 0),
            b=case.get("b") if spec.has_second_input else None,
            fuel=fuel,
            prefer_native=prefer_native,
        )
        exec_count += 1
        if not res.get("isolation_ok", False):
            all_iso = False
        matched = bool(res.get("ok", False))
        if matched and "want_kind" in case and "want" in case:
            try:
                got_kind, got_val = _extract_result_kind_and_value(res, spec)
                matched = _values_match(got_kind, got_val, case["want_kind"], case["want"])
            except ValueError:
                matched = False
        if matched:
            cases_passed += 1
        results.append(
            {
                "ok": bool(res.get("ok", False)),
                "matched": matched,
                "isolation_ok": bool(res.get("isolation_ok", False)),
                "ret": res.get("ret"),
            }
        )

    props_passed = 0

    def _run_checked(
        arr: list[int | float],
        s0: int | float = 0,
        b: list[int | float] | None = None,
    ) -> dict[str, Any]:
        nonlocal all_iso, exec_count
        r = run_arena_micro_ir_wasm(
            mc,
            mod,
            spec,
            arr,
            s0,
            b=b if spec.has_second_input else None,
            fuel=fuel,
            prefer_native=prefer_native,
        )
        exec_count += 1
        if not r.get("isolation_ok", False):
            all_iso = False
        return r

    prop_results: list[dict[str, Any]] = []
    for pname, pfn in prop_list:
        try:
            verdict = pfn(_run_checked)
        except Exception as exc:
            p_ok, p_err = False, f"exception:{type(exc).__name__}"
        else:
            if isinstance(verdict, tuple):
                p_ok, p_err = bool(verdict[0]), str(verdict[1])
            else:
                p_ok, p_err = bool(verdict), "ok" if verdict else "property_false"
        if p_ok:
            props_passed += 1
        prop_results.append({"name": pname, "ok": p_ok, "detail": p_err})

    all_iso = bool(all_iso and exec_count > 0)
    all_passed = bool(all_iso and cases_passed == len(case_list) and props_passed == len(prop_list))
    envelope: dict[str, Any] | None = None
    verification: dict[str, Any] | None = None
    if all_passed:
        label_sha = _sha256_hex(_normalize_spec_label(spec_label).encode("utf-8"))
        payload_body: dict[str, Any] = {
            "schemaVersion": 1,
            "kind": "verified_arena_receipt",
            "specSha256": label_sha,
            "hostPolicy": host_policy,
            "proofScope": proof_scope,
            "irSha256": ir_sha,
            "wasmSha256": wasm_sha,
            "casesPassed": cases_passed,
            "casesTotal": len(case_list),
            "propertiesPassed": props_passed,
            "propertiesTotal": len(prop_list),
            "allCasesPassed": True,
            "allIsolationOk": all_iso,
        }
        if contract is not None and contract_verdict is not None:
            payload_body["contractSha256"] = contract.sha256()
            payload_body["contractMode"] = contract_mode
            payload_body["contractStatus"] = contract_verdict.get("status")
            payload_body["contractMethod"] = contract_verdict.get("method")
            payload_body["smtMaxLen"] = contract_verdict.get("max_len")
            payload_body["smtMethod"] = contract_verdict.get("method")
            payload_body["smtFallbackReason"] = contract_verdict.get("fallback_reason")
            payload_body["contractPreconditions"] = contract_verdict.get(
                "preconditions", list(contract.preconditions)
            )
            payload_body["checkedRepresentation"] = contract_verdict.get("checked_representation")
        raw_payload = json.dumps(payload_body, sort_keys=True, separators=(",", ":")).encode(
            "utf-8"
        )
        sign_fn = signer if signer is not None else _require_native_ed25519().sign_dsse_ed25519
        env_json = sign_fn(DSSE_VERIFIED_ARENA_PAYLOAD_TYPE, raw_payload, signing_key_hex)
        envelope = dict(json.loads(env_json))

        if verifying_key_hex is not None:
            verification = verify_arena_receipt(
                envelope,
                verifying_key_hex,
                min_proof_scope=proof_scope,
                require_isolation=True,
                require_all_passed=True,
                verifier=verifier,
            )

    ok = bool(all_passed and (verification is None or verification["ok"]))
    if ok and cache is not None:
        label_sha = _sha256_hex(_normalize_spec_label(spec_label).encode("utf-8"))
        abi_sig = (
            f"arena:{spec.elem_type}:{spec.output_mode}:{spec.n_scalars}"
            f":b={int(spec.has_second_input)}:{spec.b_elem_type}"
            f":s={spec.scratch_len}:{spec.scratch_elem_type}"
        )
        verifier_obj: dict[str, Any] = {
            "cases": case_list,
            "properties": [name for name, _ in prop_list],
        }
        if contract is not None:
            verifier_obj["contract_sha256"] = contract.sha256()
            verifier_obj["contract_mode"] = contract_mode
        verifier_digest = _sha256_hex(
            json.dumps(verifier_obj, sort_keys=True, default=str).encode("utf-8")
        )
        ckey = cache.make_cache_key(
            spec_label or ir_sha,
            abi_signature=abi_sig,
            host_policy=host_policy,
            proof_scope=proof_scope,
            verifier_digest=verifier_digest,
        )
        cache.put(
            CachedArenaArtifact(
                cache_key=ckey,
                spec_sha256=label_sha,
                abi_signature=abi_sig,
                host_policy=host_policy,
                proof_scope=proof_scope,
                ir_sha256=ir_sha,
                wasm_sha256=wasm_sha,
                wasm_hex=wasm_bytes.hex(),
                envelope=envelope,
            )
        )

    return {
        "ok": ok,
        "proof_scope": proof_scope,
        "ir_sha256": ir_sha,
        "wasm_sha256": wasm_sha,
        "cases_passed": cases_passed,
        "cases_total": len(case_list),
        "properties_passed": props_passed,
        "properties_total": len(prop_list),
        "all_isolation_ok": all_iso,
        "results": results,
        "property_results": prop_results,
        "contract_verdict": contract_verdict,
        "envelope": envelope,
        "verification": verification,
    }


@dataclass(frozen=True)
class VerifiedArenaStage:
    """Single Arena stage inside a verified multi-stage composition DAG."""

    name: str
    spec: ArenaMicroIRSpec
    arr_source: str = "initial"
    s0_source: str = "initial"
    spec_label: str = ""


def _inspect_wit_imports(wit_text: str) -> list[str]:
    found: list[str] = []
    for raw in str(wit_text or "").splitlines():
        line = raw.split("//", 1)[0].strip()
        if not line:
            continue
        m_imp = _WIT_IMPORT_RE.match(line)
        if m_imp:
            found.append(m_imp.group(1))
        found.extend(_WIT_WASI_RE.findall(line))
    return sorted(set(found))


def verify_arena_dag_receipt(
    envelope: dict[str, Any],
    verifying_key_hex: str,
    *,
    min_proof_scope: str | None = None,
    require_isolation: bool = True,
    require_all_passed: bool = True,
    verifier: Callable[[str, str, str], bytes] | None = None,
) -> dict[str, Any]:
    """Strict-verify an Ed25519 ``DSSEv1`` receipt for a multi-stage Arena DAG."""
    if envelope.get("payloadType") != DSSE_VERIFIED_ARENA_DAG_PAYLOAD_TYPE:
        return {
            "ok": False,
            "error": "payload_type_mismatch",
            "proof_scope": None,
            "payload": None,
        }
    verify_fn = verifier if verifier is not None else _require_native_ed25519().verify_dsse_ed25519
    try:
        raw_payload = bytes(
            verify_fn(
                json.dumps(envelope, sort_keys=True, separators=(",", ":")),
                verifying_key_hex,
                DSSE_VERIFIED_ARENA_DAG_PAYLOAD_TYPE,
            )
        )
    except Exception:
        return {
            "ok": False,
            "error": "signature_mismatch",
            "proof_scope": None,
            "payload": None,
        }

    try:
        body = json.loads(raw_payload.decode("utf-8"))
    except Exception:
        return {
            "ok": False,
            "error": "invalid_payload_json",
            "proof_scope": None,
            "payload": None,
        }
    scope = body.get("proofScope")
    if min_proof_scope is not None and not proof_scope_satisfies(scope, min_proof_scope):
        return {
            "ok": False,
            "error": f"proof_scope_insufficient:got={scope},need={min_proof_scope}",
            "proof_scope": scope,
            "payload": body,
        }
    if require_isolation and body.get("allIsolationOk") is not True:
        return {
            "ok": False,
            "error": "isolation_not_attested",
            "proof_scope": scope,
            "payload": body,
        }
    stage_count = body.get("stageCount")
    if not isinstance(stage_count, int) or stage_count < 1:
        return {
            "ok": False,
            "error": "invalid_stage_count",
            "proof_scope": scope,
            "payload": body,
        }
    if require_all_passed:
        if body.get("allCasesPassed") is not True:
            return {
                "ok": False,
                "error": "cases_not_all_passed",
                "proof_scope": scope,
                "payload": body,
            }
        c_tot = body.get("casesTotal")
        c_ok = body.get("casesPassed")
        p_tot = body.get("propertiesTotal")
        p_ok = body.get("propertiesPassed")
        if not isinstance(c_tot, int) or c_tot <= 0 or c_ok != c_tot:
            return {
                "ok": False,
                "error": "cases_not_all_passed",
                "proof_scope": scope,
                "payload": body,
            }
        if not isinstance(p_tot, int) or p_tot < 0 or p_ok != p_tot:
            return {
                "ok": False,
                "error": "properties_not_all_passed",
                "proof_scope": scope,
                "payload": body,
            }
    return {
        "ok": True,
        "error": "ok",
        "proof_scope": scope,
        "payload": body,
    }


def execute_and_attest_arena_dag(
    stages: Sequence[VerifiedArenaStage],
    mc: Any,
    cases: Sequence[dict[str, Any]],
    *,
    signing_key_hex: str,
    verifying_key_hex: str | None = None,
    properties: (
        Sequence[tuple[str, Callable[[Callable[..., dict[str, Any]]], bool | tuple[bool, str]]]]
        | None
    ) = None,
    dag_label: str = "",
    host_policy: str = "pure_arena_no_imports",
    proof_scope: str | None = None,
    fuel: int = 2_000_000,
    prefer_native: bool = True,
    signer: Callable[[str, bytes, str], str] | None = None,
    verifier: Callable[[str, str, str], bytes] | None = None,
) -> dict[str, Any]:
    """Validate, lower, execute, and Ed25519-attest a deterministic multi-stage Arena DAG."""
    stage_list = list(stages)
    case_list = list(cases)
    prop_list = list(properties or ())
    if not stage_list:
        raise ValueError("empty_stages")
    if not case_list:
        raise ValueError("empty_cases")

    seen_names: set[str] = set()
    compiled_stages: list[dict[str, Any]] = []
    accel = AccelBackend(client=mc)
    for st in stage_list:
        if not st.name or st.name in seen_names:
            raise ValueError(f"invalid_or_duplicate_stage_name:{st.name}")
        for src_kind, src_val in (("arr", st.arr_source), ("s0", st.s0_source)):
            if src_val == "initial" or (src_kind == "s0" and src_val == "zero"):
                continue
            if not src_val.startswith("stage:"):
                raise ValueError(f"invalid_{src_kind}_source:{src_val}")
            ref_name = src_val[len("stage:") :]
            if ref_name not in seen_names:
                raise ValueError(f"non_causal_or_unknown_ref:{st.name}->{ref_name}")
        ok_ir, err_ir = validate_arena_micro_ir(st.spec)
        if not ok_ir:
            raise ValueError(f"invalid_stage_ir:{st.name}:{err_ir}")
        mod = lower_arena_micro_ir_module(st.spec)
        ir_bytes = json.dumps(mod, sort_keys=True, separators=(",", ":")).encode("utf-8")
        ir_sha = _sha256_hex(ir_bytes)
        wasm_bytes = bytes(accel.compile_wasm(mod))
        wasm_sha = _sha256_hex(wasm_bytes)
        compiled_stages.append(
            {
                "stage": st,
                "mod": mod,
                "ir_sha256": ir_sha,
                "wasm_sha256": wasm_sha,
            }
        )
        seen_names.add(st.name)

    dag_manifest = [
        {
            "name": cs["stage"].name,
            "arr_source": cs["stage"].arr_source,
            "s0_source": cs["stage"].s0_source,
            "has_second_input": cs["stage"].spec.has_second_input,
            "b_elem_type": cs["stage"].spec.b_elem_type,
            "scratch_len": cs["stage"].spec.scratch_len,
            "scratch_elem_type": cs["stage"].spec.scratch_elem_type,
            "ir_sha256": cs["ir_sha256"],
            "wasm_sha256": cs["wasm_sha256"],
        }
        for cs in compiled_stages
    ]
    dag_sha = _sha256_hex(
        json.dumps(dag_manifest, sort_keys=True, separators=(",", ":")).encode("utf-8")
    )
    achieved_scope = proof_scope or (
        PROOF_SCOPE_PROPERTY_AND_EXAMPLE_CHECKED if prop_list else PROOF_SCOPE_EXAMPLE_CHECKED
    )
    if achieved_scope not in PROOF_SCOPE_STRENGTH:
        raise ValueError(f"unknown_proof_scope:{achieved_scope}")

    all_iso = True
    exec_count = 0

    def _run_dag(
        arr: list[int | float],
        s0: int | float = 0,
        b: list[int | float] | None = None,
    ) -> dict[str, Any]:
        nonlocal all_iso, exec_count
        outputs: dict[str, tuple[str, Any]] = {}
        last_res: dict[str, Any] = {"ok": False, "error": "no_stages", "isolation_ok": False}
        last_spec: ArenaMicroIRSpec | None = None
        for cs in compiled_stages:
            st: VerifiedArenaStage = cs["stage"]
            if st.arr_source == "initial":
                in_arr: list[int | float] = list(arr)
            else:
                up_name = st.arr_source[len("stage:") :]
                up_kind, up_val = outputs[up_name]
                if up_kind in ("slice", "record"):
                    in_arr = list(up_val)
                elif up_kind == "scalar":
                    in_arr = [up_val]
                elif up_kind == "result_i32":
                    if not up_val["ok"]:
                        return {
                            "ok": False,
                            "error": f"upstream_err:{up_name}",
                            "isolation_ok": True,
                            "failed_stage": up_name,
                        }
                    in_arr = [up_val["value"]]
                else:
                    return {
                        "ok": False,
                        "error": f"unsupported_upstream_kind:{up_kind}",
                        "isolation_ok": True,
                    }

            if st.s0_source == "initial":
                in_s0: int | float = s0
            elif st.s0_source == "zero":
                in_s0 = 0.0 if st.spec.elem_type == "f32" else 0
            else:
                up_name = st.s0_source[len("stage:") :]
                up_kind, up_val = outputs[up_name]
                if up_kind == "scalar":
                    in_s0 = up_val
                elif up_kind == "result_i32":
                    if not up_val["ok"]:
                        return {
                            "ok": False,
                            "error": f"upstream_err:{up_name}",
                            "isolation_ok": True,
                            "failed_stage": up_name,
                        }
                    in_s0 = up_val["value"]
                else:
                    return {
                        "ok": False,
                        "error": f"invalid_s0_upstream_kind:{up_kind}",
                        "isolation_ok": True,
                    }

            res = run_arena_micro_ir_wasm(
                mc,
                cs["mod"],
                st.spec,
                in_arr,
                in_s0,
                b=b if st.spec.has_second_input else None,
                fuel=fuel,
                prefer_native=prefer_native,
            )
            exec_count += 1
            if not res.get("isolation_ok", False):
                all_iso = False
                return {
                    "ok": False,
                    "error": f"isolation_violation:{st.name}",
                    "isolation_ok": False,
                    "failed_stage": st.name,
                }
            if not res.get("ok", False):
                return {
                    "ok": False,
                    "error": f"exec_failed:{st.name}:{res.get('error')}",
                    "isolation_ok": True,
                    "failed_stage": st.name,
                }
            try:
                out_kind, out_val = _extract_result_kind_and_value(res, st.spec)
            except ValueError as exc:
                return {
                    "ok": False,
                    "error": f"decode_failed:{st.name}:{exc}",
                    "isolation_ok": True,
                    "failed_stage": st.name,
                }
            outputs[st.name] = (out_kind, out_val)
            last_res = res
            last_spec = st.spec
        return {
            **last_res,
            "final_spec": last_spec,
            "final_kind": outputs[compiled_stages[-1]["stage"].name][0],
            "final_value": outputs[compiled_stages[-1]["stage"].name][1],
            "stage_outputs": outputs,
        }

    cases_passed = 0
    results: list[dict[str, Any]] = []
    for case in case_list:
        res = _run_dag(case["arr"], case.get("s0", 0), b=case.get("b"))
        matched = bool(res.get("ok", False))
        if matched and "want_kind" in case and "want" in case:
            matched = _values_match(
                res["final_kind"], res["final_value"], case["want_kind"], case["want"]
            )
        if matched:
            cases_passed += 1
        results.append(
            {
                "ok": bool(res.get("ok", False)),
                "matched": matched,
                "error": res.get("error"),
                "isolation_ok": bool(res.get("isolation_ok", False)),
                "final_kind": res.get("final_kind"),
                "final_value": res.get("final_value"),
            }
        )

    props_passed = 0
    prop_results: list[dict[str, Any]] = []
    for pname, pfn in prop_list:
        try:
            verdict = pfn(_run_dag)
        except Exception as exc:
            p_ok, p_err = False, f"exception:{type(exc).__name__}"
        else:
            if isinstance(verdict, tuple):
                p_ok, p_err = bool(verdict[0]), str(verdict[1])
            else:
                p_ok, p_err = bool(verdict), "ok" if verdict else "property_false"
        if p_ok:
            props_passed += 1
        prop_results.append({"name": pname, "ok": p_ok, "detail": p_err})

    all_iso = bool(all_iso and exec_count > 0)
    all_passed = bool(all_iso and cases_passed == len(case_list) and props_passed == len(prop_list))
    envelope: dict[str, Any] | None = None
    verification: dict[str, Any] | None = None
    if all_passed:
        label_sha = _sha256_hex(_normalize_spec_label(dag_label).encode("utf-8"))
        payload_body: dict[str, Any] = {
            "schemaVersion": 1,
            "kind": "verified_arena_dag_receipt",
            "dagSha256": dag_sha,
            "labelSha256": label_sha,
            "hostPolicy": host_policy,
            "proofScope": achieved_scope,
            "stageCount": len(compiled_stages),
            "stages": dag_manifest,
            "casesPassed": cases_passed,
            "casesTotal": len(case_list),
            "propertiesPassed": props_passed,
            "propertiesTotal": len(prop_list),
            "allCasesPassed": True,
            "allIsolationOk": all_iso,
        }
        raw_payload = json.dumps(payload_body, sort_keys=True, separators=(",", ":")).encode(
            "utf-8"
        )
        sign_fn = signer if signer is not None else _require_native_ed25519().sign_dsse_ed25519
        env_json = sign_fn(DSSE_VERIFIED_ARENA_DAG_PAYLOAD_TYPE, raw_payload, signing_key_hex)
        envelope = dict(json.loads(env_json))

        if verifying_key_hex is not None:
            verification = verify_arena_dag_receipt(
                envelope,
                verifying_key_hex,
                min_proof_scope=achieved_scope,
                require_isolation=True,
                require_all_passed=True,
                verifier=verifier,
            )

    ok = bool(all_passed and (verification is None or verification["ok"]))
    return {
        "ok": ok,
        "dag_sha256": dag_sha,
        "proof_scope": achieved_scope,
        "stage_count": len(compiled_stages),
        "stages": dag_manifest,
        "cases_passed": cases_passed,
        "cases_total": len(case_list),
        "properties_passed": props_passed,
        "properties_total": len(prop_list),
        "all_isolation_ok": all_iso,
        "results": results,
        "property_results": prop_results,
        "envelope": envelope,
        "verification": verification,
    }


def verify_component_receipt(
    envelope: dict[str, Any],
    verifying_key_hex: str,
    *,
    min_proof_scope: str | None = None,
    require_zero_ambient: bool = True,
    allowed_imports: Sequence[str] | None = None,
    require_component_verified: bool = True,
    verifier: Callable[[str, str, str], bytes] | None = None,
) -> dict[str, Any]:
    """Strict-verify an Ed25519 ``DSSEv1`` receipt for an exported WebAssembly Component."""
    if _has_wildcard_allowlist(allowed_imports):
        return {
            "ok": False,
            "error": "wildcard_allowlist_disallowed",
            "proof_scope": None,
            "payload": None,
        }
    if envelope.get("payloadType") != DSSE_VERIFIED_COMPONENT_PAYLOAD_TYPE:
        return {
            "ok": False,
            "error": "payload_type_mismatch",
            "proof_scope": None,
            "payload": None,
        }
    verify_fn = verifier if verifier is not None else _require_native_ed25519().verify_dsse_ed25519
    try:
        raw_payload = bytes(
            verify_fn(
                json.dumps(envelope, sort_keys=True, separators=(",", ":")),
                verifying_key_hex,
                DSSE_VERIFIED_COMPONENT_PAYLOAD_TYPE,
            )
        )
    except Exception:
        return {
            "ok": False,
            "error": "signature_mismatch",
            "proof_scope": None,
            "payload": None,
        }

    try:
        body = json.loads(raw_payload.decode("utf-8"))
    except Exception:
        return {
            "ok": False,
            "error": "invalid_payload_json",
            "proof_scope": None,
            "payload": None,
        }
    scope = body.get("proofScope")
    if min_proof_scope is not None and not proof_scope_satisfies(scope, min_proof_scope):
        return {
            "ok": False,
            "error": f"proof_scope_insufficient:got={scope},need={min_proof_scope}",
            "proof_scope": scope,
            "payload": body,
        }
    declared_raw = body.get("declaredHostImports", [])
    wit_raw = body.get("witImports", [])
    if (
        not isinstance(declared_raw, list)
        or not all(isinstance(x, str) for x in declared_raw)
        or not isinstance(wit_raw, list)
        or not all(isinstance(x, str) for x in wit_raw)
    ):
        return {
            "ok": False,
            "error": "invalid_imports_field",
            "proof_scope": scope,
            "payload": body,
        }
    combined_imports = sorted(set(declared_raw) | set(wit_raw))
    if require_zero_ambient and (
        body.get("zeroAmbientImports") is not True or len(declared_raw) > 0 or len(wit_raw) > 0
    ):
        return {
            "ok": False,
            "error": "ambient_imports_not_excluded",
            "proof_scope": scope,
            "payload": body,
        }
    if allowed_imports is not None:
        ok_allow, allow_errs = validate_import_allowlist(
            combined_imports,
            allowed_imports=allowed_imports,
            require_zero_ambient=False,
        )
        if not ok_allow:
            return {
                "ok": False,
                "error": allow_errs[0],
                "proof_scope": scope,
                "payload": body,
            }
    if require_component_verified and body.get("componentVerified") is not True:
        return {
            "ok": False,
            "error": "component_not_verified",
            "proof_scope": scope,
            "payload": body,
        }
    return {
        "ok": True,
        "error": "ok",
        "proof_scope": scope,
        "payload": body,
    }


def export_verified_component(
    mc: Any,
    *,
    spec: ArenaMicroIRSpec | None = None,
    ir_module: dict[str, Any] | None = None,
    package: str = "vectorcompiler:verified@0.5.0",
    interface: str = "exports",
    slice_params: list[dict[str, Any]] | None = None,
    output_component: str | Path | None = None,
    signing_key_hex: str,
    verifying_key_hex: str | None = None,
    spec_label: str = "",
    host_policy: str = "zero_ambient_component",
    proof_scope: str = PROOF_SCOPE_EXAMPLE_CHECKED,
    require_zero_ambient: bool = True,
    allowed_imports: Sequence[str] | None = None,
    signer: Callable[[str, bytes, str], str] | None = None,
    verifier: Callable[[str, str, str], bytes] | None = None,
) -> dict[str, Any]:
    """Emit, validate, check declared/WIT imports, and Ed25519-attest a ``.component.wasm``."""
    if (spec is None) == (ir_module is None):
        raise ValueError("exactly_one_of_spec_or_ir_module_required")
    if proof_scope not in PROOF_SCOPE_STRENGTH:
        raise ValueError(f"unknown_proof_scope:{proof_scope}")
    if spec is not None:
        ok_ir, err_ir = validate_arena_micro_ir(spec)
        if not ok_ir:
            raise ValueError(f"invalid_arena_ir:{err_ir}")
        mod = lower_arena_micro_ir_module(spec)
    else:
        assert ir_module is not None
        mod = dict(ir_module)

    declared_host_imports = _extract_ir_declared_imports(mod)
    allowed_host_imports = (
        sorted({str(x).strip() for x in allowed_imports if str(x).strip()})
        if allowed_imports is not None
        else []
    )
    ok_pre, pre_errs = validate_import_allowlist(
        declared_host_imports,
        allowed_imports=allowed_imports,
        require_zero_ambient=require_zero_ambient,
    )
    if not ok_pre:
        return {
            "ok": False,
            "error": pre_errs[0],
            "declared_host_imports": declared_host_imports,
            "allowed_host_imports": allowed_host_imports,
            "component_verified": False,
            "zero_ambient_imports": len(declared_host_imports) == 0,
            "envelope": None,
        }

    ir_bytes = json.dumps(mod, sort_keys=True, separators=(",", ":")).encode("utf-8")
    ir_sha = _sha256_hex(ir_bytes)
    emitted = mc.emit_component(
        ir=mod,
        package=package,
        interface=interface,
        slice_params=slice_params,
        output_component=str(output_component) if output_component is not None else None,
        verify_component=True,
    )
    if not emitted.get("ok"):
        return {
            "ok": False,
            "error": str(emitted.get("error") or "emit_component_failed"),
            "declared_host_imports": declared_host_imports,
            "allowed_host_imports": allowed_host_imports,
            "component_verified": False,
            "zero_ambient_imports": False,
            "envelope": None,
        }
    raw_comp = base64.b64decode(emitted["component_b64"])
    if raw_comp[:8] != _COMPONENT_MAGIC:
        return {
            "ok": False,
            "error": "invalid_component_magic",
            "declared_host_imports": declared_host_imports,
            "allowed_host_imports": allowed_host_imports,
            "component_verified": False,
            "zero_ambient_imports": False,
            "envelope": None,
        }
    comp_sha = _sha256_hex(raw_comp)
    if emitted.get("sha256") and emitted["sha256"] != comp_sha:
        return {
            "ok": False,
            "error": "component_sha256_mismatch",
            "declared_host_imports": declared_host_imports,
            "allowed_host_imports": allowed_host_imports,
            "component_verified": False,
            "zero_ambient_imports": False,
            "envelope": None,
        }
    comp_verified = bool(emitted.get("component_verified", False))
    wit_text = str(emitted.get("wit") or emitted.get("wit_text") or "")
    wit_imports = _inspect_wit_imports(wit_text)
    combined_imports = sorted(set(declared_host_imports) | set(wit_imports))
    zero_ambient = len(declared_host_imports) == 0 and len(wit_imports) == 0
    ok_post, post_errs = validate_import_allowlist(
        combined_imports,
        allowed_imports=allowed_imports,
        require_zero_ambient=require_zero_ambient,
    )
    if not ok_post:
        return {
            "ok": False,
            "error": post_errs[0] if declared_host_imports else "unauthorized_wit_imports",
            "declared_host_imports": declared_host_imports,
            "allowed_host_imports": allowed_host_imports,
            "wit_imports": wit_imports,
            "component_verified": comp_verified,
            "zero_ambient_imports": zero_ambient,
            "envelope": None,
        }
    if not comp_verified:
        return {
            "ok": False,
            "error": "component_not_verified",
            "declared_host_imports": declared_host_imports,
            "allowed_host_imports": allowed_host_imports,
            "wit_imports": wit_imports,
            "component_verified": False,
            "zero_ambient_imports": zero_ambient,
            "envelope": None,
        }

    spec_sha = _sha256_hex(_normalize_spec_label(spec_label).encode("utf-8"))
    wit_sha = _sha256_hex(wit_text.encode("utf-8"))
    payload_body: dict[str, Any] = {
        "schemaVersion": 1,
        "kind": "verified_component_receipt",
        "specSha256": spec_sha,
        "irSha256": ir_sha,
        "componentSha256": comp_sha,
        "witSha256": wit_sha,
        "package": str(package),
        "interface": str(interface),
        "hostPolicy": host_policy,
        "proofScope": proof_scope,
        "declaredHostImports": declared_host_imports,
        "allowedHostImports": allowed_host_imports,
        "zeroAmbientImports": zero_ambient,
        "witImports": wit_imports,
        "componentVerified": comp_verified,
        "sizeBytes": len(raw_comp),
    }
    raw_payload = json.dumps(payload_body, sort_keys=True, separators=(",", ":")).encode("utf-8")
    sign_fn = signer if signer is not None else _require_native_ed25519().sign_dsse_ed25519
    env_json = sign_fn(DSSE_VERIFIED_COMPONENT_PAYLOAD_TYPE, raw_payload, signing_key_hex)
    envelope = dict(json.loads(env_json))

    verification: dict[str, Any] | None = None
    if verifying_key_hex is not None:
        verification = verify_component_receipt(
            envelope,
            verifying_key_hex,
            min_proof_scope=proof_scope,
            require_zero_ambient=require_zero_ambient,
            allowed_imports=allowed_imports,
            require_component_verified=True,
            verifier=verifier,
        )
    ok = bool(verification is None or verification["ok"])
    return {
        "ok": ok,
        "component_bytes": raw_comp,
        "component_sha256": comp_sha,
        "ir_sha256": ir_sha,
        "wit_sha256": wit_sha,
        "declared_host_imports": declared_host_imports,
        "allowed_host_imports": allowed_host_imports,
        "wit_imports": wit_imports,
        "zero_ambient_imports": zero_ambient,
        "component_verified": comp_verified,
        "proof_scope": proof_scope,
        "envelope": envelope,
        "verification": verification,
    }


def verify_hosted_module_receipt(
    envelope: dict[str, Any],
    verifying_key_hex: str,
    *,
    allowed_imports: Sequence[str] | None = None,
    require_zero_ambient: bool = False,
    require_all_passed: bool = True,
    verifier: Callable[[str, str, str], bytes] | None = None,
) -> dict[str, Any]:
    """Strict-verify an Ed25519 ``DSSEv1`` receipt for a capability-scoped hosted module."""
    if _has_wildcard_allowlist(allowed_imports):
        return {
            "ok": False,
            "error": "wildcard_allowlist_disallowed",
            "payload": None,
        }
    if envelope.get("payloadType") != DSSE_VERIFIED_HOSTED_MODULE_PAYLOAD_TYPE:
        return {
            "ok": False,
            "error": "payload_type_mismatch",
            "payload": None,
        }
    verify_fn = verifier if verifier is not None else _require_native_ed25519().verify_dsse_ed25519
    try:
        raw_payload = bytes(
            verify_fn(
                json.dumps(envelope, sort_keys=True, separators=(",", ":")),
                verifying_key_hex,
                DSSE_VERIFIED_HOSTED_MODULE_PAYLOAD_TYPE,
            )
        )
    except Exception:
        return {
            "ok": False,
            "error": "signature_mismatch",
            "payload": None,
        }

    try:
        body = json.loads(raw_payload.decode("utf-8"))
    except Exception:
        return {
            "ok": False,
            "error": "invalid_payload_json",
            "payload": None,
        }
    declared = body.get("declaredHostImports")
    if not isinstance(declared, list) or not all(isinstance(x, str) for x in declared):
        return {
            "ok": False,
            "error": "invalid_declared_imports",
            "payload": body,
        }
    if require_all_passed:
        c_tot = body.get("casesTotal")
        c_ok = body.get("casesPassed")
        if (
            body.get("allCasesPassed") is not True
            or not isinstance(c_tot, int)
            or c_tot <= 0
            or c_ok != c_tot
        ):
            return {
                "ok": False,
                "error": "cases_not_all_passed",
                "payload": body,
            }
    if require_zero_ambient and (body.get("zeroAmbientImports") is not True or len(declared) > 0):
        return {
            "ok": False,
            "error": "ambient_imports_not_excluded",
            "payload": body,
        }
    if allowed_imports is not None:
        ok_allow, allow_errs = validate_import_allowlist(
            declared,
            allowed_imports=allowed_imports,
            require_zero_ambient=False,
        )
        if not ok_allow:
            return {
                "ok": False,
                "error": allow_errs[0],
                "payload": body,
            }
    return {
        "ok": True,
        "error": "ok",
        "payload": body,
    }


def _check_hosted_case_expect(res: dict[str, Any], case: dict[str, Any]) -> bool:
    if not res.get("ok") or res.get("trapped"):
        return False
    got = res.get("result_i32")
    got_scalar = res.get("result_scalar")
    if got is None and isinstance(got_scalar, dict):
        got = got_scalar.get("value")
    for key in ("expect", "expect_i32", "want"):
        if key in case:
            want = case[key]
            if isinstance(want, dict):
                w_ty = want.get("type")
                w_val = want.get("value")
                if (
                    isinstance(got_scalar, dict)
                    and w_ty is not None
                    and got_scalar.get("type") != w_ty
                ):
                    return False
                if isinstance(w_val, float):
                    return got is not None and abs(float(got) - w_val) <= 1e-4
                return bool(got == w_val)
            if isinstance(want, float):
                return got is not None and abs(float(got) - want) <= 1e-4
            return bool(got == want)
    return True


def execute_and_attest_hosted_module(
    mc: Any,
    ir_module: dict[str, Any],
    cases: Sequence[dict[str, Any]],
    *,
    allowed_imports: Sequence[str],
    signing_key_hex: str,
    verifying_key_hex: str | None = None,
    link_builtin: bool = True,
    host_policy: str = "capability_scoped_host_imports",
    fuel: int = 2_000_000,
    signer: Callable[[str, bytes, str], str] | None = None,
    verifier: Callable[[str, str, str], bytes] | None = None,
) -> dict[str, Any]:
    """Validate scoped host imports, execute cases, and sign an honest Ed25519 receipt."""
    case_list = list(cases)
    if not case_list:
        raise ValueError("empty_cases")
    ir_declared = _extract_ir_declared_imports(ir_module)
    ok_pre, pre_errs = validate_import_allowlist(
        ir_declared,
        allowed_imports=allowed_imports,
        require_zero_ambient=False,
    )
    if not ok_pre:
        raise ValueError(pre_errs[0])

    ir_bytes = json.dumps(ir_module, sort_keys=True, separators=(",", ":")).encode("utf-8")
    ir_sha = _sha256_hex(ir_bytes)
    wasm_bytes = bytes(AccelBackend(client=mc).compile_wasm(ir_module))
    wasm_sha = _sha256_hex(wasm_bytes)
    wasm_imports = inspect_wasm_imports(wasm_bytes)
    if set(wasm_imports) != set(ir_declared):
        raise ValueError(f"wasm_import_mismatch:ir={ir_declared},wasm={wasm_imports}")
    ok_w, w_errs = validate_import_allowlist(
        wasm_imports,
        allowed_imports=allowed_imports,
        require_zero_ambient=False,
    )
    if not ok_w:
        raise ValueError(w_errs[0])

    export_name = str(ir_module.get("export_name", "run"))
    cases_passed = 0
    results: list[dict[str, Any]] = []
    for case in case_list:
        run_kwargs: dict[str, Any] = {
            "ir": ir_module,
            "export": export_name,
            "fuel": fuel,
            "link_builtin": link_builtin,
        }
        if "typed_args" in case:
            run_kwargs["typed_args"] = case["typed_args"]
        else:
            run_kwargs["args"] = case.get("args", [])
        res = mc.run(**run_kwargs)
        matched = _check_hosted_case_expect(res, case)
        if matched:
            cases_passed += 1
        ret_val = res.get("result_i32")
        if ret_val is None and isinstance(res.get("result_scalar"), dict):
            ret_val = res["result_scalar"].get("value")
        results.append(
            {
                "ok": bool(res.get("ok", False)),
                "matched": matched,
                "result": ret_val,
                "error": res.get("error"),
            }
        )

    allowed_sorted = sorted({str(x).strip() for x in allowed_imports if str(x).strip()})
    zero_ambient = len(ir_declared) == 0
    all_passed = cases_passed == len(case_list)
    envelope: dict[str, Any] | None = None
    verification: dict[str, Any] | None = None
    if all_passed:
        payload_body: dict[str, Any] = {
            "schemaVersion": 1,
            "kind": "verified_hosted_module_receipt",
            "irSha256": ir_sha,
            "wasmSha256": wasm_sha,
            "hostPolicy": host_policy,
            "declaredHostImports": ir_declared,
            "allowedHostImports": allowed_sorted,
            "zeroAmbientImports": zero_ambient,
            "casesPassed": cases_passed,
            "casesTotal": len(case_list),
            "allCasesPassed": True,
        }
        raw_payload = json.dumps(payload_body, sort_keys=True, separators=(",", ":")).encode(
            "utf-8"
        )
        sign_fn = signer if signer is not None else _require_native_ed25519().sign_dsse_ed25519
        env_json = sign_fn(DSSE_VERIFIED_HOSTED_MODULE_PAYLOAD_TYPE, raw_payload, signing_key_hex)
        envelope = dict(json.loads(env_json))

        if verifying_key_hex is not None:
            verification = verify_hosted_module_receipt(
                envelope,
                verifying_key_hex,
                allowed_imports=allowed_imports,
                require_zero_ambient=False,
                require_all_passed=True,
                verifier=verifier,
            )

    ok = bool(all_passed and (verification is None or verification["ok"]))
    return {
        "ok": ok,
        "ir_sha256": ir_sha,
        "wasm_sha256": wasm_sha,
        "declared_host_imports": ir_declared,
        "wasm_imports": wasm_imports,
        "allowed_host_imports": allowed_sorted,
        "zero_ambient_imports": zero_ambient,
        "cases_passed": cases_passed,
        "cases_total": len(case_list),
        "results": results,
        "envelope": envelope,
        "verification": verification,
    }


__all__ = [
    "DSSE_VERIFIED_ARENA_DAG_PAYLOAD_TYPE",
    "DSSE_VERIFIED_ARENA_PAYLOAD_TYPE",
    "DSSE_VERIFIED_COMPONENT_PAYLOAD_TYPE",
    "DSSE_VERIFIED_HOSTED_MODULE_PAYLOAD_TYPE",
    "PROOF_SCOPE_EXAMPLE_CHECKED",
    "PROOF_SCOPE_FORMAL_PROVEN",
    "PROOF_SCOPE_INFERRED_CONTRACT_PROVEN",
    "PROOF_SCOPE_PROPERTY_AND_EXAMPLE_CHECKED",
    "PROOF_SCOPE_STRENGTH",
    "CachedArenaArtifact",
    "VerifiedArenaCache",
    "VerifiedArenaStage",
    "execute_and_attest_arena",
    "execute_and_attest_arena_dag",
    "execute_and_attest_hosted_module",
    "export_verified_component",
    "inspect_wasm_imports",
    "proof_scope_satisfies",
    "validate_import_allowlist",
    "verify_arena_dag_receipt",
    "verify_arena_receipt",
    "verify_component_receipt",
    "verify_hosted_module_receipt",
]
