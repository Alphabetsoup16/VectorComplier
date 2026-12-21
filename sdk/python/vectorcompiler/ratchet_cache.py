"""Content-addressed parametric Wasm ratchet cache (Wave 5 Pillar #5).

Zero-dependency (Python stdlib only), thread-safe LRU cache that maps a
canonicalized structural prompt template plus normalized Wasm function signature
to its compiled Wasm/IR artifact.

Critical runtime invariant
--------------------------
A ratchet cache hit **never** bypasses Wasmtime execution for the incoming
request's new arguments. Cache hits only skip re-decoding the neural head when
the canonical structural template, normalized signature, and SHA-256 artifact
integrity digests all match. Every ``RatchetLookup`` marks
``requires_execution=True`` and returns the newly extracted ``call_args`` so
callers always execute the cached Wasm module inside the sandbox on the fresh
inputs.
"""

from __future__ import annotations

import base64
import copy
import hashlib
import json
import os
import re
import tempfile
import threading
import time
from collections import OrderedDict
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Literal, TypeVar

T = TypeVar("T")

_SHA256_HEX_RE = re.compile(r"^[0-9a-f]{64}$")
_WS_RE = re.compile(r"\s+")

# Numeric literal token (integer or decimal float, optional leading sign).
_NUM_ATOM = r"[+-]?(?:\d+\.\d+|\d+)"
_BOOL_ATOM = r"(?:true|false)"
_SCALAR_ATOM = rf"(?:{_NUM_ATOM}|{_BOOL_ATOM})"
_LIST_ATOM = rf"\[\s*(?:{_SCALAR_ATOM}(?:\s*,\s*{_SCALAR_ATOM})*)?\s*\]"
_ARG_VALUE = rf"(?:{_LIST_ATOM}|{_SCALAR_ATOM})"

# Recognised call-site / explicit input-binding patterns that cleanly separate
# algorithm structure from per-invocation literal call arguments.
#
# 1. Explicit function-call syntax: `fib(12)`, `gcd(48, 18)`, `sum([1, 2, 3])`
_CALL_EXPR_RE = re.compile(
    rf"\b(?P<callee>[A-Za-z_][A-Za-z0-9_]*)\(\s*(?P<args>{_ARG_VALUE}(?:\s*,\s*{_ARG_VALUE})*)\s*\)"
)

# 2. Explicit input-binding clause:
#    `for x = 10, y = 25`, `given n=42`, `with inputs [1, 2, 3]`,
#    `when a = -5 and b = 7`, `evaluate at 12`, `call with (3, 4)`
_BINDING_ITEM = rf"(?P<var>[A-Za-z_][A-Za-z0-9_]*)\s*=\s*(?P<val>{_ARG_VALUE})"
_BINDING_ITEM_UNGROUPED = rf"[A-Za-z_][A-Za-z0-9_]*\s*=\s*{_ARG_VALUE}"
_BINDING_CLAUSE_RE = re.compile(
    rf"\b(?:for|given|when|where|with)\s+"
    rf"(?P<bindings>{_BINDING_ITEM_UNGROUPED}(?:\s*(?:,|\band\b)\s*{_BINDING_ITEM_UNGROUPED})*)",
    re.IGNORECASE,
)
_SINGLE_BINDING_RE = re.compile(_BINDING_ITEM)

# 3. Explicit anonymous input list/tuple clauses:
#    `with inputs [1, 2, 3]`, `on input 42`, `evaluate at 10`, `for input [4, 5]`
_INPUT_CLAUSE_RE = re.compile(
    rf"\b(?P<prefix>(?:with|for|on)\s+inputs?\s*(?:=|:)?\s*|evaluate\s+at\s+|call\s+with\s+)"
    rf"(?P<val>{_ARG_VALUE})",
    re.IGNORECASE,
)

# 4. Data-container literal in common aggregation phrases:
#    `sum of [1, 2, 3]`, `max of [4, 9, 2]`
_OF_LIST_RE = re.compile(rf"\b(?P<prefix>of\s+)(?P<val>{_LIST_ATOM})", re.IGNORECASE)

# Callee names whose parenthesized numbers are typically types/ops, not call args.
_RESERVED_CALLEES = frozenset(
    {
        "i8",
        "i16",
        "i32",
        "i64",
        "u8",
        "u16",
        "u32",
        "u64",
        "f16",
        "f32",
        "f64",
        "v128",
        "int",
        "uint",
        "float",
        "bool",
        "vec",
        "log",
        "log2",
        "log10",
        "pow2",
        "mod",
        "align",
        "sizeof",
        "offsetof",
    }
)

# Structural/algorithmic constant keywords that indicate remaining bare numbers
# are part of the compiled Wasm logic rather than invocation arguments.
_HEX_OR_BIN_RE = re.compile(r"\b0[xXbBoO][0-9A-Fa-f_]+\b")
_STANDALONE_NUM_RE = re.compile(r"(?<![A-Za-z0-9_])([+-]?\d+(?:\.\d+)?)(?![A-Za-z0-9_])")
_AMBIGUOUS_LITERAL_CONTEXT_RE = re.compile(
    r"\b(?:magic|seed|salt|mask|shift|poly(?:nomial)?|modulus|threshold|stride|offset)\b",
    re.IGNORECASE,
)


def _is_valid_sha256(digest: str | None) -> bool:
    return isinstance(digest, str) and bool(_SHA256_HEX_RE.match(digest.lower()))


def compute_ir_sha256(ir_module: Mapping[str, Any]) -> str:
    """Compute a deterministic SHA-256 hex digest over a canonical JSON IR mapping."""
    encoded = json.dumps(
        ir_module, sort_keys=True, separators=(",", ":"), ensure_ascii=True
    ).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()


def compute_wasm_sha256(wasm_bytes: bytes) -> str:
    """Compute a SHA-256 hex digest over raw Wasm binary bytes."""
    return hashlib.sha256(wasm_bytes).hexdigest()


def _parse_literal(raw: str) -> Any:
    text = raw.strip()
    lower = text.lower()
    if lower == "true":
        return True
    if lower == "false":
        return False
    if text.startswith("[") and text.endswith("]"):
        inner = text[1:-1].strip()
        if not inner:
            return []
        return [_parse_literal(part) for part in inner.split(",")]
    if "." in text:
        return float(text)
    return int(text)


def _split_arg_list(args_str: str) -> list[str]:
    """Split top-level comma-separated argument literals, preserving `[...]` lists."""
    parts: list[str] = []
    depth = 0
    start = 0
    for idx, ch in enumerate(args_str):
        if ch == "[":
            depth += 1
        elif ch == "]":
            depth -= 1
        elif ch == "," and depth == 0:
            parts.append(args_str[start:idx].strip())
            start = idx + 1
    tail = args_str[start:].strip()
    if tail:
        parts.append(tail)
    return parts


def _has_balanced_delimiters(text: str) -> bool:
    pairs = {")": "(", "]": "[", "}": "{"}
    stack: list[str] = []
    in_quote: str | None = None
    escaped = False
    for ch in text:
        if escaped:
            escaped = False
            continue
        if ch == "\\" and in_quote is not None:
            escaped = True
            continue
        if in_quote is not None:
            if ch == in_quote:
                in_quote = None
            continue
        if ch in ("'", '"', "`"):
            in_quote = ch
            continue
        if ch in ("(", "[", "{"):
            stack.append(ch)
        elif ch in pairs:
            if not stack or stack[-1] != pairs[ch]:
                return False
            stack.pop()
    return in_quote is None and not stack


@dataclass(frozen=True, slots=True)
class RatchetSignature:
    """Normalized Wasm function signature forming part of the content address."""

    sig_id: int | None = None
    param_types: tuple[str, ...] = ()
    result_type: str | None = None
    has_memory: bool = False
    locals: tuple[str, ...] = ()
    memory_pages: int | None = None

    @classmethod
    def normalize(
        cls,
        *,
        sig_id: int | None = None,
        param_types: Sequence[str] | None = None,
        result_type: str | None = None,
        has_memory: bool = False,
        locals: Sequence[str] | None = None,
        memory_pages: int | None = None,
    ) -> RatchetSignature:
        norm_params = tuple(str(t).strip().lower() for t in (param_types or ()) if str(t).strip())
        norm_locals = tuple(str(t).strip().lower() for t in (locals or ()) if str(t).strip())
        norm_result = str(result_type).strip().lower() if result_type is not None else None
        if norm_result == "":
            norm_result = None
        norm_pages = int(memory_pages) if memory_pages is not None else None
        if norm_pages is not None and norm_pages < 0:
            raise ValueError(f"memory_pages must be >= 0, got {norm_pages}")
        norm_has_mem = bool(has_memory or (norm_pages is not None and norm_pages > 0))
        norm_sig_id = int(sig_id) if sig_id is not None else None
        return cls(
            sig_id=norm_sig_id,
            param_types=norm_params,
            result_type=norm_result,
            has_memory=norm_has_mem,
            locals=norm_locals,
            memory_pages=norm_pages,
        )

    def to_dict(self) -> dict[str, Any]:
        return {
            "sig_id": self.sig_id,
            "param_types": list(self.param_types),
            "result_type": self.result_type,
            "has_memory": self.has_memory,
            "locals": list(self.locals),
            "memory_pages": self.memory_pages,
        }

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> RatchetSignature:
        return cls.normalize(
            sig_id=data.get("sig_id"),
            param_types=data.get("param_types"),
            result_type=data.get("result_type"),
            has_memory=bool(data.get("has_memory", False)),
            locals=data.get("locals"),
            memory_pages=data.get("memory_pages"),
        )

    def canonical_json(self) -> str:
        return json.dumps(self.to_dict(), sort_keys=True, separators=(",", ":"), ensure_ascii=True)


@dataclass(frozen=True, slots=True)
class CanonicalPrompt:
    """Result of deterministic prompt-template canonicalization."""

    raw_prompt: str
    canonical_template: str
    signature: RatchetSignature
    signature_key: str
    cache_key: str
    extracted_args: tuple[Any, ...]
    parameterized: bool
    ambiguous: bool
    reason: str


def _compute_cache_key(canonical_template: str, signature_key: str, *, exact_mode: bool) -> str:
    payload = json.dumps(
        {
            "v": 1,
            "exact": exact_mode,
            "template": canonical_template,
            "signature": signature_key,
        },
        sort_keys=True,
        separators=(",", ":"),
        ensure_ascii=True,
    ).encode("utf-8")
    return hashlib.sha256(payload).hexdigest()


def canonicalize_prompt(
    prompt: str,
    *,
    sig_id: int | None = None,
    param_types: Sequence[str] | None = None,
    result_type: str | None = None,
    has_memory: bool = False,
    locals: Sequence[str] | None = None,
    memory_pages: int | None = None,
) -> CanonicalPrompt:
    """Separate structural prompt template + signature from literal call arguments.

    Conservatively declines parameterization (``ambiguous=True``, exact trimmed
    prompt hashed verbatim) whenever the prompt structure is ambiguous — such as
    unbalanced delimiters, multi-line code blocks, conflicting duplicate variable
    bindings, or bare numeric literals whose role cannot be unambiguously
    classified as call-site arguments vs embedded algorithm constants.
    """
    if not isinstance(prompt, str) or not prompt.strip():
        raise ValueError("`prompt` must be a non-empty string")

    sig = RatchetSignature.normalize(
        sig_id=sig_id,
        param_types=param_types,
        result_type=result_type,
        has_memory=has_memory,
        locals=locals,
        memory_pages=memory_pages,
    )
    sig_key = sig.canonical_json()
    stripped = prompt.strip()

    def _skip(reason: str, *, ambiguous: bool = True) -> CanonicalPrompt:
        exact_template = stripped
        key = _compute_cache_key(exact_template, sig_key, exact_mode=ambiguous)
        return CanonicalPrompt(
            raw_prompt=prompt,
            canonical_template=exact_template,
            signature=sig,
            signature_key=sig_key,
            cache_key=key,
            extracted_args=(),
            parameterized=False,
            ambiguous=ambiguous,
            reason=reason,
        )

    # Conservative guards: multi-line snippets, code fences, or unbalanced delimiters.
    if "```" in stripped or "\n" in stripped:
        return _skip("ambiguous_multiline_or_codeblock", ambiguous=True)
    if not _has_balanced_delimiters(stripped):
        return _skip("ambiguous_unbalanced_delimiters", ambiguous=True)
    if _HEX_OR_BIN_RE.search(stripped):
        return _skip("ambiguous_radix_literal", ambiguous=True)

    normalized = _WS_RE.sub(" ", stripped)
    extracted: list[Any] = []
    seen_bound_vars: set[str] = set()
    duplicate_binding = False

    def _alloc_placeholder(val: Any) -> str:
        idx = len(extracted)
        extracted.append(val)
        return f"<ARG_{idx}>"

    # Collect non-overlapping replacement spans so placeholders are assigned
    # deterministically left-to-right.
    spans: list[tuple[int, int, str, list[Any]]] = []

    def _overlaps(start: int, end: int) -> bool:
        return any(not (end <= s or start >= e) for s, e, _, _ in spans)

    # Pattern 1: explicit call expressions `fn(12, 34)`
    for m in _CALL_EXPR_RE.finditer(normalized):
        callee = m.group("callee")
        if callee.lower() in _RESERVED_CALLEES:
            continue
        if _overlaps(m.start(), m.end()):
            continue
        raw_parts = _split_arg_list(m.group("args"))
        vals = [_parse_literal(p) for p in raw_parts]
        spans.append((m.start(), m.end(), f"__CALL__:{callee}", vals))

    # Pattern 2: explicit variable-binding clauses `for x = 10, y = 25`
    for m in _BINDING_CLAUSE_RE.finditer(normalized):
        if _overlaps(m.start(), m.end()):
            continue
        bindings_text = m.group("bindings")
        local_vars: list[str] = []
        local_vals: list[Any] = []
        for bm in _SINGLE_BINDING_RE.finditer(bindings_text):
            var_name = bm.group("var").lower()
            if var_name in seen_bound_vars or var_name in local_vars:
                duplicate_binding = True
                break
            local_vars.append(var_name)
            local_vals.append(_parse_literal(bm.group("val")))
        if duplicate_binding:
            break
        seen_bound_vars.update(local_vars)
        spans.append((m.start(), m.end(), "__BIND__", local_vals))

    if duplicate_binding:
        return _skip("ambiguous_duplicate_binding", ambiguous=True)

    # Pattern 3: explicit anonymous input clauses `with input [1, 2, 3]`, `evaluate at 42`
    for m in _INPUT_CLAUSE_RE.finditer(normalized):
        if _overlaps(m.start(), m.end()):
            continue
        val = _parse_literal(m.group("val"))
        spans.append((m.start(), m.end(), "__INPUT__", [val]))

    # Pattern 4: data-container literal after `of`, e.g., `sum of [1, 2, 3]`
    for m in _OF_LIST_RE.finditer(normalized):
        if _overlaps(m.start(), m.end()):
            continue
        val = _parse_literal(m.group("val"))
        spans.append((m.start(), m.end(), "__OFLIST__", [val]))

    # Sort spans left-to-right and rebuild canonical template.
    spans.sort(key=lambda item: item[0])

    # If multiple distinct call expressions exist, structure may be a multi-case
    # specification rather than a single parametric invocation — decline conservatively.
    call_spans = [s for s in spans if s[2].startswith("__CALL__:")]
    if len(call_spans) > 1:
        return _skip("ambiguous_multiple_calls", ambiguous=True)

    # If no call-arg slots were matched, check whether bare numeric literals exist.
    if not spans:
        if _STANDALONE_NUM_RE.search(normalized):
            return _skip("ambiguous_bare_literals", ambiguous=True)
        # Pure structural prompt (e.g. "Return i32 popcount of a").
        template = normalized.lower()
        key = _compute_cache_key(template, sig_key, exact_mode=False)
        return CanonicalPrompt(
            raw_prompt=prompt,
            canonical_template=template,
            signature=sig,
            signature_key=sig_key,
            cache_key=key,
            extracted_args=(),
            parameterized=False,
            ambiguous=False,
            reason="pure_structural",
        )

    # Rebuild template replacing only the recognised argument value positions.
    out_parts: list[str] = []
    cursor = 0
    for start, end, kind, vals in spans:
        out_parts.append(normalized[cursor:start])
        segment = normalized[start:end]
        if kind.startswith("__CALL__:"):
            callee = kind.split(":", 1)[1]
            placeholders = ", ".join(_alloc_placeholder(v) for v in vals)
            out_parts.append(f"{callee}({placeholders})")
        elif kind == "__BIND__":
            val_iter = iter(vals)

            def _replace_binding(bm: re.Match[str], _it: Any = val_iter) -> str:
                return f"{bm.group('var')} = {_alloc_placeholder(next(_it))}"

            out_parts.append(_SINGLE_BINDING_RE.sub(_replace_binding, segment))
        elif kind == "__INPUT__":
            m_in = _INPUT_CLAUSE_RE.match(segment)
            assert m_in is not None
            out_parts.append(f"{m_in.group('prefix')}{_alloc_placeholder(vals[0])}")
        elif kind == "__OFLIST__":
            m_of = _OF_LIST_RE.match(segment)
            assert m_of is not None
            out_parts.append(f"{m_of.group('prefix')}{_alloc_placeholder(vals[0])}")
        cursor = end
    out_parts.append(normalized[cursor:])

    template_raw = "".join(out_parts)
    # If the remaining structural text contains ambiguous constant-bearing hints
    # alongside unparsed bare numbers, conservatively skip canonicalization.
    template_without_placeholders = re.sub(r"<ARG_\d+>", "", template_raw)
    if _AMBIGUOUS_LITERAL_CONTEXT_RE.search(
        template_without_placeholders
    ) and _STANDALONE_NUM_RE.search(template_without_placeholders):
        return _skip("ambiguous_embedded_constants", ambiguous=True)

    template = _WS_RE.sub(" ", template_raw).strip().lower()
    # Keep placeholder markers uppercase for readability and uniqueness.
    template = re.sub(r"<arg_(\d+)>", lambda m: f"<ARG_{m.group(1)}>", template)
    key = _compute_cache_key(template, sig_key, exact_mode=False)
    return CanonicalPrompt(
        raw_prompt=prompt,
        canonical_template=template,
        signature=sig,
        signature_key=sig_key,
        cache_key=key,
        extracted_args=tuple(extracted),
        parameterized=True,
        ambiguous=False,
        reason="parameterized_call_args",
    )


def _compute_entry_sha256(
    *,
    cache_key: str,
    canonical_template: str,
    signature_key: str,
    ir_sha256: str,
    ir_module_sha256: str | None,
    wasm_sha256: str | None,
    verified: bool,
) -> str:
    payload = json.dumps(
        {
            "cache_key": cache_key,
            "canonical_template": canonical_template,
            "signature_key": signature_key,
            "ir_sha256": ir_sha256.lower(),
            "ir_module_sha256": ir_module_sha256.lower() if ir_module_sha256 else None,
            "wasm_sha256": wasm_sha256.lower() if wasm_sha256 else None,
            "verified": bool(verified),
        },
        sort_keys=True,
        separators=(",", ":"),
        ensure_ascii=True,
    ).encode("utf-8")
    return hashlib.sha256(payload).hexdigest()


@dataclass(slots=True)
class RatchetEntry:
    """Cached compiled Wasm/IR artifact (never caches per-argument outputs)."""

    cache_key: str
    canonical_template: str
    signature: RatchetSignature
    ir_sha256: str
    ir_module: dict[str, Any] | None = None
    wasm_sha256: str | None = None
    wasm_bytes: bytes | None = None
    verified: bool = False
    decode_ms: float = 0.0
    metadata: dict[str, Any] = field(default_factory=dict)
    created_at: float = field(default_factory=time.time)
    hit_count: int = 0
    ir_module_sha256: str | None = None
    entry_sha256: str = ""

    def to_dict(self) -> dict[str, Any]:
        return {
            "cache_key": self.cache_key,
            "canonical_template": self.canonical_template,
            "signature": self.signature.to_dict(),
            "ir_sha256": self.ir_sha256,
            "ir_module": self.ir_module,
            "wasm_sha256": self.wasm_sha256,
            "wasm_bytes_b64": (
                base64.b64encode(self.wasm_bytes).decode("ascii")
                if self.wasm_bytes is not None
                else None
            ),
            "verified": bool(self.verified),
            "decode_ms": float(self.decode_ms),
            "metadata": dict(self.metadata),
            "created_at": float(self.created_at),
            "hit_count": int(self.hit_count),
            "ir_module_sha256": self.ir_module_sha256,
            "entry_sha256": self.entry_sha256,
        }

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> RatchetEntry:
        raw_b64 = data.get("wasm_bytes_b64")
        wasm_bytes = base64.b64decode(str(raw_b64).encode("ascii")) if raw_b64 is not None else None
        raw_ir = data.get("ir_module")
        ir_module = dict(raw_ir) if isinstance(raw_ir, Mapping) else None
        raw_meta = data.get("metadata")
        metadata = dict(raw_meta) if isinstance(raw_meta, Mapping) else {}
        return cls(
            cache_key=str(data["cache_key"]),
            canonical_template=str(data["canonical_template"]),
            signature=RatchetSignature.from_dict(data["signature"]),
            ir_sha256=str(data["ir_sha256"]),
            ir_module=ir_module,
            wasm_sha256=str(data["wasm_sha256"]) if data.get("wasm_sha256") is not None else None,
            wasm_bytes=wasm_bytes,
            verified=bool(data.get("verified", False)),
            decode_ms=float(data.get("decode_ms", 0.0)),
            metadata=metadata,
            created_at=float(data.get("created_at", 0.0)),
            hit_count=int(data.get("hit_count", 0)),
            ir_module_sha256=(
                str(data["ir_module_sha256"]) if data.get("ir_module_sha256") is not None else None
            ),
            entry_sha256=str(data.get("entry_sha256", "")),
        )


@dataclass(frozen=True, slots=True)
class RatchetLookup:
    """Result of querying ``WasmRatchetCache``.

    ``requires_execution`` is always ``True`` to enforce the invariant that
    cache hits only skip neural-head decoding and never bypass Wasmtime
    execution on the incoming request's ``call_args``.
    """

    hit: bool
    cache_key: str
    canonical: CanonicalPrompt
    entry: RatchetEntry | None
    call_args: tuple[Any, ...]
    requires_execution: bool = True
    skip_neural_decode: bool = False
    invalidated: bool = False
    reason: str = ""

    def __post_init__(self) -> None:
        if not self.requires_execution:
            raise ValueError(
                "Ratchet cache invariant violation: `requires_execution` must always be True"
            )


@dataclass(frozen=True, slots=True)
class RatchetStats:
    """Immutable snapshot of ``WasmRatchetCache`` telemetry counters."""

    hits: int
    misses: int
    invalidations: int
    puts: int
    evictions: int
    saved_decode_ms: float
    hit_rate: float
    size: int
    max_entries: int
    require_verified: bool

    def to_dict(self) -> dict[str, Any]:
        return {
            "hits": self.hits,
            "misses": self.misses,
            "invalidations": self.invalidations,
            "puts": self.puts,
            "evictions": self.evictions,
            "saved_decode_ms": round(self.saved_decode_ms, 3),
            "hit_rate": round(self.hit_rate, 6),
            "size": self.size,
            "max_entries": self.max_entries,
            "require_verified": self.require_verified,
        }


class WasmRatchetCache:
    """Thread-safe, content-addressed, SHA-256-verified LRU cache for Wasm artifacts.

    Cache hits return the verified compiled Wasm/IR artifact so the caller can
    skip re-decoding the neural head, while always requiring fresh Wasmtime
    execution on the incoming request's extracted arguments.
    """

    def __init__(
        self,
        *,
        max_entries: int = 512,
        require_verified: bool = False,
        persist_path: str | Path | None = None,
        auto_persist: bool = False,
        storage_format: Literal["auto", "json", "split"] = "auto",
    ) -> None:
        if max_entries < 1:
            raise ValueError(f"max_entries must be >= 1, got {max_entries}")
        if storage_format not in ("auto", "json", "split"):
            raise ValueError(
                f"storage_format must be 'auto', 'json', or 'split', got {storage_format!r}"
            )
        self._max_entries = int(max_entries)
        self._require_verified = bool(require_verified)
        self._persist_path = Path(persist_path) if persist_path is not None else None
        self._auto_persist = bool(auto_persist)
        self._storage_format: Literal["auto", "json", "split"] = storage_format
        self._lock = threading.RLock()
        self._entries: OrderedDict[str, RatchetEntry] = OrderedDict()

        self._hits = 0
        self._misses = 0
        self._invalidations = 0
        self._puts = 0
        self._evictions = 0
        self._saved_decode_ms = 0.0

        if self._persist_path is not None:
            if self._use_split_storage(self._persist_path):
                if (self._persist_path / "meta.json").is_file():
                    self.load_split(self._persist_path)
            elif self._persist_path.is_file():
                self.load(self._persist_path)

    def _use_split_storage(self, path: Path) -> bool:
        if self._storage_format == "split":
            return True
        if self._storage_format == "json":
            return False
        return bool(path.is_dir())

    @property
    def max_entries(self) -> int:
        return self._max_entries

    @property
    def require_verified(self) -> bool:
        return self._require_verified

    @property
    def persist_path(self) -> Path | None:
        return self._persist_path

    def __len__(self) -> int:
        with self._lock:
            return len(self._entries)

    @staticmethod
    def canonicalize(
        prompt: str,
        *,
        sig_id: int | None = None,
        param_types: Sequence[str] | None = None,
        result_type: str | None = None,
        has_memory: bool = False,
        locals: Sequence[str] | None = None,
        memory_pages: int | None = None,
    ) -> CanonicalPrompt:
        """Canonicalize a prompt and normalized signature into a content key."""
        return canonicalize_prompt(
            prompt,
            sig_id=sig_id,
            param_types=param_types,
            result_type=result_type,
            has_memory=has_memory,
            locals=locals,
            memory_pages=memory_pages,
        )

    @staticmethod
    def _clone_entry(entry: RatchetEntry) -> RatchetEntry:
        """Return an isolated copy so callers cannot mutate cached dicts/lists in place."""
        return RatchetEntry(
            cache_key=entry.cache_key,
            canonical_template=entry.canonical_template,
            signature=entry.signature,
            ir_sha256=entry.ir_sha256,
            ir_module=copy.deepcopy(entry.ir_module) if entry.ir_module is not None else None,
            wasm_sha256=entry.wasm_sha256,
            wasm_bytes=entry.wasm_bytes,
            verified=entry.verified,
            decode_ms=entry.decode_ms,
            metadata=copy.deepcopy(entry.metadata),
            created_at=entry.created_at,
            hit_count=entry.hit_count,
            ir_module_sha256=entry.ir_module_sha256,
            entry_sha256=entry.entry_sha256,
        )

    def _verify_entry_integrity(self, key: str, entry: RatchetEntry) -> tuple[bool, str]:
        if entry.cache_key != key:
            return False, "cache_key_mismatch"
        if not _is_valid_sha256(entry.ir_sha256):
            return False, "invalid_ir_sha256"
        if entry.ir_module is not None:
            actual_ir = compute_ir_sha256(entry.ir_module)
            expected_ir = (entry.ir_module_sha256 or entry.ir_sha256).lower()
            if actual_ir != expected_ir:
                return False, "ir_sha256_mismatch"
        if entry.wasm_bytes is not None:
            if not _is_valid_sha256(entry.wasm_sha256):
                return False, "missing_or_invalid_wasm_sha256"
            actual_wasm = compute_wasm_sha256(entry.wasm_bytes)
            assert entry.wasm_sha256 is not None
            if actual_wasm != entry.wasm_sha256.lower():
                return False, "wasm_sha256_mismatch"
        elif entry.wasm_sha256 is not None and not _is_valid_sha256(entry.wasm_sha256):
            return False, "invalid_wasm_sha256"

        expected_envelope = _compute_entry_sha256(
            cache_key=entry.cache_key,
            canonical_template=entry.canonical_template,
            signature_key=entry.signature.canonical_json(),
            ir_sha256=entry.ir_sha256,
            ir_module_sha256=entry.ir_module_sha256,
            wasm_sha256=entry.wasm_sha256,
            verified=entry.verified,
        )
        if not entry.entry_sha256 or entry.entry_sha256.lower() != expected_envelope:
            return False, "entry_integrity_mismatch"
        return True, "ok"

    def put(
        self,
        prompt: str,
        *,
        ir_module: Mapping[str, Any] | None = None,
        ir_sha256: str | None = None,
        wasm_bytes: bytes | None = None,
        wasm_sha256: str | None = None,
        sig_id: int | None = None,
        param_types: Sequence[str] | None = None,
        result_type: str | None = None,
        has_memory: bool = False,
        locals: Sequence[str] | None = None,
        memory_pages: int | None = None,
        verified: bool = False,
        decode_ms: float = 0.0,
        metadata: Mapping[str, Any] | None = None,
        allow_external_ir_sha256: bool = False,
    ) -> RatchetEntry:
        """Insert or update a compiled Wasm/IR artifact in the ratchet cache."""
        if self._require_verified and not verified:
            raise ValueError("Unverified entries are rejected when require_verified=True")
        if decode_ms < 0.0:
            raise ValueError(f"decode_ms must be >= 0, got {decode_ms}")

        ir_dict = copy.deepcopy(dict(ir_module)) if ir_module is not None else None
        computed_ir_sha = compute_ir_sha256(ir_dict) if ir_dict is not None else None
        ir_module_sha: str | None = None

        if ir_sha256 is None:
            if computed_ir_sha is None:
                raise ValueError("Either `ir_module` or `ir_sha256` must be provided")
            resolved_ir_sha = computed_ir_sha
        else:
            resolved_ir_sha = str(ir_sha256).strip().lower()
            if not _is_valid_sha256(resolved_ir_sha):
                raise ValueError(f"ir_sha256 must be a 64-char hex digest, got {ir_sha256!r}")
            if computed_ir_sha is not None and computed_ir_sha != resolved_ir_sha:
                if not allow_external_ir_sha256:
                    raise ValueError(
                        "ir_sha256 does not match canonical hash of ir_module "
                        "(pass allow_external_ir_sha256=True for external IR digests)"
                    )
                ir_module_sha = computed_ir_sha

        resolved_wasm_sha: str | None
        if wasm_bytes is not None:
            if not isinstance(wasm_bytes, (bytes, bytearray)):
                raise TypeError("wasm_bytes must be bytes")
            wasm_raw = bytes(wasm_bytes)
            actual_wasm_sha = compute_wasm_sha256(wasm_raw)
            if wasm_sha256 is not None and wasm_sha256.strip().lower() != actual_wasm_sha:
                raise ValueError("wasm_sha256 does not match SHA-256 of wasm_bytes")
            resolved_wasm_sha = actual_wasm_sha
        else:
            wasm_raw = None
            if wasm_sha256 is not None:
                resolved_wasm_sha = wasm_sha256.strip().lower()
                if not _is_valid_sha256(resolved_wasm_sha):
                    raise ValueError(
                        f"wasm_sha256 must be a 64-char hex digest, got {wasm_sha256!r}"
                    )
            else:
                resolved_wasm_sha = None

        canon = self.canonicalize(
            prompt,
            sig_id=sig_id,
            param_types=param_types,
            result_type=result_type,
            has_memory=has_memory,
            locals=locals,
            memory_pages=memory_pages,
        )
        envelope = _compute_entry_sha256(
            cache_key=canon.cache_key,
            canonical_template=canon.canonical_template,
            signature_key=canon.signature_key,
            ir_sha256=resolved_ir_sha,
            ir_module_sha256=ir_module_sha,
            wasm_sha256=resolved_wasm_sha,
            verified=verified,
        )
        entry = RatchetEntry(
            cache_key=canon.cache_key,
            canonical_template=canon.canonical_template,
            signature=canon.signature,
            ir_sha256=resolved_ir_sha,
            ir_module=ir_dict,
            wasm_sha256=resolved_wasm_sha,
            wasm_bytes=wasm_raw,
            verified=bool(verified),
            decode_ms=float(decode_ms),
            metadata=copy.deepcopy(dict(metadata)) if metadata is not None else {},
            ir_module_sha256=ir_module_sha,
            entry_sha256=envelope,
        )

        with self._lock:
            if canon.cache_key in self._entries:
                self._entries.move_to_end(canon.cache_key)
            self._entries[canon.cache_key] = entry
            self._puts += 1
            while len(self._entries) > self._max_entries:
                self._entries.popitem(last=False)
                self._evictions += 1
            if self._auto_persist and self._persist_path is not None:
                if self._use_split_storage(self._persist_path):
                    self.save_split(self._persist_path)
                else:
                    self.save(self._persist_path)
        return self._clone_entry(entry)

    def peek(
        self,
        prompt: str,
        *,
        sig_id: int | None = None,
        param_types: Sequence[str] | None = None,
        result_type: str | None = None,
        has_memory: bool = False,
        locals: Sequence[str] | None = None,
        memory_pages: int | None = None,
    ) -> RatchetLookup:
        """Inspect a cached entry without incrementing hit/miss/saved-latency counters.

        Still enforces SHA-256 integrity verification (invalidating tampered entries)
        and ``require_verified``, and returns a deep-copied entry.
        """
        canon = self.canonicalize(
            prompt,
            sig_id=sig_id,
            param_types=param_types,
            result_type=result_type,
            has_memory=has_memory,
            locals=locals,
            memory_pages=memory_pages,
        )
        with self._lock:
            entry = self._entries.get(canon.cache_key)
            if entry is None:
                return RatchetLookup(
                    hit=False,
                    cache_key=canon.cache_key,
                    canonical=canon,
                    entry=None,
                    call_args=canon.extracted_args,
                    requires_execution=True,
                    skip_neural_decode=False,
                    invalidated=False,
                    reason="miss",
                )
            ok, reason = self._verify_entry_integrity(canon.cache_key, entry)
            if not ok:
                self._entries.pop(canon.cache_key, None)
                self._invalidations += 1
                return RatchetLookup(
                    hit=False,
                    cache_key=canon.cache_key,
                    canonical=canon,
                    entry=None,
                    call_args=canon.extracted_args,
                    requires_execution=True,
                    skip_neural_decode=False,
                    invalidated=True,
                    reason=reason,
                )
            if self._require_verified and not entry.verified:
                return RatchetLookup(
                    hit=False,
                    cache_key=canon.cache_key,
                    canonical=canon,
                    entry=None,
                    call_args=canon.extracted_args,
                    requires_execution=True,
                    skip_neural_decode=False,
                    invalidated=False,
                    reason="unverified_rejected",
                )
            return RatchetLookup(
                hit=True,
                cache_key=canon.cache_key,
                canonical=canon,
                entry=self._clone_entry(entry),
                call_args=canon.extracted_args,
                requires_execution=True,
                skip_neural_decode=True,
                invalidated=False,
                reason="hit",
            )

    def lookup(
        self,
        prompt: str,
        *,
        sig_id: int | None = None,
        param_types: Sequence[str] | None = None,
        result_type: str | None = None,
        has_memory: bool = False,
        locals: Sequence[str] | None = None,
        memory_pages: int | None = None,
        accept_entry: Callable[[RatchetEntry], bool] | None = None,
    ) -> RatchetLookup:
        """Look up a prompt + signature, verifying SHA-256 integrity on every read.

        If ``accept_entry`` is provided and returns ``False`` for the matched entry,
        the lookup is treated as a miss so ``hits`` and ``saved_decode_ms`` are only
        recorded when the caller can actually skip neural decoding.
        """
        canon = self.canonicalize(
            prompt,
            sig_id=sig_id,
            param_types=param_types,
            result_type=result_type,
            has_memory=has_memory,
            locals=locals,
            memory_pages=memory_pages,
        )
        with self._lock:
            entry = self._entries.get(canon.cache_key)
            if entry is None:
                self._misses += 1
                return RatchetLookup(
                    hit=False,
                    cache_key=canon.cache_key,
                    canonical=canon,
                    entry=None,
                    call_args=canon.extracted_args,
                    requires_execution=True,
                    skip_neural_decode=False,
                    invalidated=False,
                    reason="miss",
                )

            ok, reason = self._verify_entry_integrity(canon.cache_key, entry)
            if not ok:
                self._entries.pop(canon.cache_key, None)
                self._invalidations += 1
                self._misses += 1
                return RatchetLookup(
                    hit=False,
                    cache_key=canon.cache_key,
                    canonical=canon,
                    entry=None,
                    call_args=canon.extracted_args,
                    requires_execution=True,
                    skip_neural_decode=False,
                    invalidated=True,
                    reason=reason,
                )

            if self._require_verified and not entry.verified:
                self._misses += 1
                return RatchetLookup(
                    hit=False,
                    cache_key=canon.cache_key,
                    canonical=canon,
                    entry=None,
                    call_args=canon.extracted_args,
                    requires_execution=True,
                    skip_neural_decode=False,
                    invalidated=False,
                    reason="unverified_rejected",
                )

            cloned = self._clone_entry(entry)
            if accept_entry is not None and not accept_entry(cloned):
                self._misses += 1
                return RatchetLookup(
                    hit=False,
                    cache_key=canon.cache_key,
                    canonical=canon,
                    entry=None,
                    call_args=canon.extracted_args,
                    requires_execution=True,
                    skip_neural_decode=False,
                    invalidated=False,
                    reason="entry_predicate_rejected",
                )

            self._entries.move_to_end(canon.cache_key)
            entry.hit_count += 1
            cloned.hit_count = entry.hit_count
            self._hits += 1
            self._saved_decode_ms += entry.decode_ms
            return RatchetLookup(
                hit=True,
                cache_key=canon.cache_key,
                canonical=canon,
                entry=cloned,
                call_args=canon.extracted_args,
                requires_execution=True,
                skip_neural_decode=True,
                invalidated=False,
                reason="hit",
            )

    # Convenience alias matching dict-style cache conventions.
    get = lookup

    def lookup_and_execute(
        self,
        prompt: str,
        *,
        executor: Callable[[RatchetEntry, tuple[Any, ...]], T],
        sig_id: int | None = None,
        param_types: Sequence[str] | None = None,
        result_type: str | None = None,
        has_memory: bool = False,
        locals: Sequence[str] | None = None,
        memory_pages: int | None = None,
    ) -> tuple[RatchetLookup, T | None]:
        """Look up a cached artifact and ALWAYS run ``executor`` on fresh ``call_args``.

        Enforces the ratchet invariant: on a cache hit, neural decoding is
        skipped, but Wasmtime execution via ``executor(entry, lookup.call_args)``
        always executes for the incoming request's new arguments.
        """
        res = self.lookup(
            prompt,
            sig_id=sig_id,
            param_types=param_types,
            result_type=result_type,
            has_memory=has_memory,
            locals=locals,
            memory_pages=memory_pages,
        )
        if not res.hit or res.entry is None:
            return res, None
        return res, executor(res.entry, res.call_args)

    def invalidate(self, cache_key: str) -> bool:
        """Explicitly evict and invalidate an entry by cache key."""
        with self._lock:
            removed = self._entries.pop(cache_key, None)
            if removed is None:
                return False
            self._invalidations += 1
            if self._auto_persist and self._persist_path is not None:
                if self._use_split_storage(self._persist_path):
                    self.save_split(self._persist_path)
                else:
                    self.save(self._persist_path)
            return True

    def clear(self) -> None:
        """Remove all cached entries (preserves cumulative telemetry counters)."""
        with self._lock:
            self._entries.clear()

    def stats_snapshot(self) -> RatchetStats:
        """Return an immutable ``RatchetStats`` dataclass snapshot."""
        with self._lock:
            total = self._hits + self._misses
            hit_rate = (self._hits / total) if total > 0 else 0.0
            return RatchetStats(
                hits=self._hits,
                misses=self._misses,
                invalidations=self._invalidations,
                puts=self._puts,
                evictions=self._evictions,
                saved_decode_ms=self._saved_decode_ms,
                hit_rate=hit_rate,
                size=len(self._entries),
                max_entries=self._max_entries,
                require_verified=self._require_verified,
            )

    def stats(self) -> dict[str, Any]:
        """Return JSON-serializable cache statistics dictionary."""
        return self.stats_snapshot().to_dict()

    def save(self, path: str | Path | None = None) -> Path:
        """Atomically persist cache entries and metadata to a JSON file."""
        target = Path(path) if path is not None else self._persist_path
        if target is None:
            raise ValueError("No persistence path provided and persist_path is not configured")
        target.parent.mkdir(parents=True, exist_ok=True)
        with self._lock:
            payload = {
                "version": 1,
                "max_entries": self._max_entries,
                "require_verified": self._require_verified,
                "entries": [entry.to_dict() for entry in self._entries.values()],
            }
            encoded = json.dumps(payload, indent=2, sort_keys=True) + "\n"
            fd, tmp_name = tempfile.mkstemp(
                prefix=f".{target.name}.", suffix=".tmp", dir=str(target.parent)
            )
            try:
                with os.fdopen(fd, "w", encoding="utf-8") as fh:
                    fh.write(encoded)
                    fh.flush()
                    os.fsync(fh.fileno())
                os.replace(tmp_name, target)
            except BaseException:
                try:
                    os.unlink(tmp_name)
                except OSError:
                    pass
                raise
        return target

    def load(self, path: str | Path | None = None) -> int:
        """Load persisted cache entries from JSON, verifying integrity and verification policy."""
        source = Path(path) if path is not None else self._persist_path
        if source is None:
            raise ValueError("No persistence path provided and persist_path is not configured")
        raw = json.loads(source.read_text(encoding="utf-8"))
        if not isinstance(raw, dict) or not isinstance(raw.get("entries"), list):
            raise ValueError(f"Invalid ratchet cache JSON format in {source}")
        loaded: list[RatchetEntry] = [RatchetEntry.from_dict(item) for item in raw["entries"]]
        with self._lock:
            self._entries.clear()
            for entry in loaded:
                ok, _reason = self._verify_entry_integrity(entry.cache_key, entry)
                if not ok:
                    self._invalidations += 1
                    continue
                if self._require_verified and not entry.verified:
                    continue
                self._entries[entry.cache_key] = self._clone_entry(entry)
                while len(self._entries) > self._max_entries:
                    self._entries.popitem(last=False)
                    self._evictions += 1
            return len(self._entries)

    @staticmethod
    def _atomic_write_bytes(target: Path, data: bytes) -> None:
        target.parent.mkdir(parents=True, exist_ok=True)
        fd, tmp_name = tempfile.mkstemp(
            prefix=f".{target.name}.", suffix=".tmp", dir=str(target.parent)
        )
        try:
            with os.fdopen(fd, "wb") as fh:
                fh.write(data)
                fh.flush()
                os.fsync(fh.fileno())
            os.replace(tmp_name, target)
        except BaseException:
            try:
                os.unlink(tmp_name)
            except OSError:
                pass
            raise

    @classmethod
    def _write_blob_once(
        cls,
        target: Path,
        data: bytes,
        expected_sha256: str,
        *,
        verify_existing: bool = False,
    ) -> bool:
        """Write immutable content-addressed blob once; skip rewrite if already present."""
        exp = expected_sha256.lower()
        if target.is_file() and target.stat().st_size == len(data):
            if not verify_existing:
                return False
            existing = target.read_bytes()
            if hashlib.sha256(existing).hexdigest().lower() == exp:
                return False
        cls._atomic_write_bytes(target, data)
        return True

    def save_split(self, dir_path: str | Path | None = None, *, gc_orphans: bool = True) -> Path:
        """Persist immutable blobs under ``data/{wasm,ir}/`` and compact index at ``meta.json``."""
        target_dir = Path(dir_path) if dir_path is not None else self._persist_path
        if target_dir is None:
            raise ValueError("No persistence directory provided and persist_path is not configured")
        wasm_dir = target_dir / "data" / "wasm"
        ir_dir = target_dir / "data" / "ir"
        wasm_dir.mkdir(parents=True, exist_ok=True)
        ir_dir.mkdir(parents=True, exist_ok=True)

        referenced_wasm: set[str] = set()
        referenced_ir: set[str] = set()

        with self._lock:
            meta_entries: list[dict[str, Any]] = []
            for entry in self._entries.values():
                wasm_rel: str | None = None
                ir_rel: str | None = None
                if entry.wasm_bytes is not None and entry.wasm_sha256 is not None:
                    w_sha = entry.wasm_sha256.lower()
                    w_name = f"{w_sha}.wasm"
                    self._write_blob_once(wasm_dir / w_name, entry.wasm_bytes, w_sha)
                    referenced_wasm.add(w_name)
                    wasm_rel = f"data/wasm/{w_name}"
                if entry.ir_module is not None:
                    ir_bytes = json.dumps(
                        entry.ir_module, sort_keys=True, separators=(",", ":"), ensure_ascii=True
                    ).encode("utf-8")
                    i_sha = hashlib.sha256(ir_bytes).hexdigest().lower()
                    i_name = f"{i_sha}.json"
                    self._write_blob_once(ir_dir / i_name, ir_bytes, i_sha)
                    referenced_ir.add(i_name)
                    ir_rel = f"data/ir/{i_name}"
                meta_entries.append(
                    {
                        "cache_key": entry.cache_key,
                        "canonical_template": entry.canonical_template,
                        "signature": entry.signature.to_dict(),
                        "ir_sha256": entry.ir_sha256,
                        "ir_blob": ir_rel,
                        "ir_module_sha256": entry.ir_module_sha256,
                        "wasm_sha256": entry.wasm_sha256,
                        "wasm_blob": wasm_rel,
                        "verified": bool(entry.verified),
                        "decode_ms": float(entry.decode_ms),
                        "metadata": dict(entry.metadata),
                        "created_at": float(entry.created_at),
                        "hit_count": int(entry.hit_count),
                        "entry_sha256": entry.entry_sha256,
                    }
                )

            meta_payload = {
                "version": 2,
                "format": "split_v1",
                "max_entries": self._max_entries,
                "require_verified": self._require_verified,
                "entries": meta_entries,
            }
            meta_bytes = (json.dumps(meta_payload, indent=2, sort_keys=True) + "\n").encode("utf-8")
            self._atomic_write_bytes(target_dir / "meta.json", meta_bytes)

            if gc_orphans:
                for p in wasm_dir.glob("*.wasm"):
                    if p.name not in referenced_wasm:
                        p.unlink(missing_ok=True)
                for p in ir_dir.glob("*.json"):
                    if p.name not in referenced_ir:
                        p.unlink(missing_ok=True)
        return target_dir

    def load_split(self, dir_path: str | Path | None = None) -> int:
        """Load entries from split ``data/{wasm,ir}/`` + ``meta.json`` with fail-closed SHA-256 checks."""
        source_dir = Path(dir_path) if dir_path is not None else self._persist_path
        if source_dir is None:
            raise ValueError("No persistence directory provided and persist_path is not configured")
        meta_path = source_dir / "meta.json"
        raw = json.loads(meta_path.read_text(encoding="utf-8"))
        if (
            not isinstance(raw, dict)
            or raw.get("format") != "split_v1"
            or not isinstance(raw.get("entries"), list)
        ):
            raise ValueError(f"Invalid split ratchet cache metadata in {meta_path}")

        root_resolved = source_dir.resolve()
        with self._lock:
            self._entries.clear()
            for item in raw["entries"]:
                try:
                    wasm_bytes: bytes | None = None
                    wasm_rel = item.get("wasm_blob")
                    if wasm_rel is not None:
                        wp = (source_dir / str(wasm_rel)).resolve()
                        if root_resolved not in wp.parents or not wp.is_file():
                            self._invalidations += 1
                            continue
                        wasm_bytes = wp.read_bytes()

                    ir_module: dict[str, Any] | None = None
                    ir_rel = item.get("ir_blob")
                    if ir_rel is not None:
                        ip = (source_dir / str(ir_rel)).resolve()
                        if root_resolved not in ip.parents or not ip.is_file():
                            self._invalidations += 1
                            continue
                        loaded_ir = json.loads(ip.read_text(encoding="utf-8"))
                        if not isinstance(loaded_ir, Mapping):
                            self._invalidations += 1
                            continue
                        ir_module = dict(loaded_ir)

                    entry = RatchetEntry(
                        cache_key=str(item["cache_key"]),
                        canonical_template=str(item["canonical_template"]),
                        signature=RatchetSignature.from_dict(item["signature"]),
                        ir_sha256=str(item["ir_sha256"]),
                        ir_module=ir_module,
                        wasm_sha256=(
                            str(item["wasm_sha256"])
                            if item.get("wasm_sha256") is not None
                            else None
                        ),
                        wasm_bytes=wasm_bytes,
                        verified=bool(item.get("verified", False)),
                        decode_ms=float(item.get("decode_ms", 0.0)),
                        metadata=(
                            dict(item["metadata"])
                            if isinstance(item.get("metadata"), Mapping)
                            else {}
                        ),
                        created_at=float(item.get("created_at", 0.0)),
                        hit_count=int(item.get("hit_count", 0)),
                        ir_module_sha256=(
                            str(item["ir_module_sha256"])
                            if item.get("ir_module_sha256") is not None
                            else None
                        ),
                        entry_sha256=str(item.get("entry_sha256", "")),
                    )
                except Exception:
                    self._invalidations += 1
                    continue

                ok, _reason = self._verify_entry_integrity(entry.cache_key, entry)
                if not ok:
                    self._invalidations += 1
                    continue
                if self._require_verified and not entry.verified:
                    continue
                self._entries[entry.cache_key] = self._clone_entry(entry)
                while len(self._entries) > self._max_entries:
                    self._entries.popitem(last=False)
                    self._evictions += 1
            return len(self._entries)
