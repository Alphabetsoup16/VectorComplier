"""Standalone deterministic Arena verification, proof-scope cache, and Ed25519 receipts.

Provides zero-ML utilities over ``ArenaMicroIRSpec`` and the optional native ``_vc_py``
extension so callers can compile, execute with ``0xA5`` canary isolation, verify
examples/properties, cache verified artifacts by content and proof scope, and sign or
strict-verify Ed25519 ``DSSEv1`` receipts.
"""

from __future__ import annotations

import hashlib
import json
import re
import struct
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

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
PROOF_SCOPE_PROPERTY_AND_EXAMPLE_CHECKED = "property_and_example_checked"
PROOF_SCOPE_FORMAL_PROVEN = "formal_proven"

PROOF_SCOPE_STRENGTH: dict[str, int] = {
    PROOF_SCOPE_EXAMPLE_CHECKED: 1,
    PROOF_SCOPE_PROPERTY_AND_EXAMPLE_CHECKED: 2,
    PROOF_SCOPE_FORMAL_PROVEN: 3,
}

DSSE_VERIFIED_ARENA_PAYLOAD_TYPE = "application/vnd.vectorcompiler.verified-arena.v1+json"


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
    ok_ir, err_ir = validate_arena_micro_ir(spec)
    if not ok_ir:
        raise ValueError(f"invalid_arena_ir:{err_ir}")

    mod = lower_arena_micro_ir_module(spec)
    ir_bytes = json.dumps(mod, sort_keys=True, separators=(",", ":")).encode("utf-8")
    ir_sha = _sha256_hex(ir_bytes)
    wasm_bytes = bytes(AccelBackend(client=mc).compile_wasm(mod))
    wasm_sha = _sha256_hex(wasm_bytes)
    proof_scope = (
        PROOF_SCOPE_PROPERTY_AND_EXAMPLE_CHECKED if prop_list else PROOF_SCOPE_EXAMPLE_CHECKED
    )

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

    def _run_checked(arr: list[int | float], s0: int | float = 0) -> dict[str, Any]:
        nonlocal all_iso, exec_count
        r = run_arena_micro_ir_wasm(
            mc,
            mod,
            spec,
            arr,
            s0,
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
    all_passed = bool(
        all_iso and cases_passed == len(case_list) and props_passed == len(prop_list)
    )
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
        abi_sig = f"arena:{spec.elem_type}:{spec.output_mode}:{spec.n_scalars}"
        verifier_digest = _sha256_hex(
            json.dumps(
                {"cases": case_list, "properties": [name for name, _ in prop_list]},
                sort_keys=True,
                default=str,
            ).encode("utf-8")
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
        "envelope": envelope,
        "verification": verification,
    }


__all__ = [
    "DSSE_VERIFIED_ARENA_PAYLOAD_TYPE",
    "PROOF_SCOPE_EXAMPLE_CHECKED",
    "PROOF_SCOPE_FORMAL_PROVEN",
    "PROOF_SCOPE_PROPERTY_AND_EXAMPLE_CHECKED",
    "PROOF_SCOPE_STRENGTH",
    "CachedArenaArtifact",
    "VerifiedArenaCache",
    "execute_and_attest_arena",
    "proof_scope_satisfies",
    "verify_arena_receipt",
]
