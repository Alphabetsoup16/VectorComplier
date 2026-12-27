"""Deterministic prompt signature conditioning shared across SDK, MLX eval, and HF cloud trainers."""

from __future__ import annotations

import re
from collections.abc import Iterator
from typing import Any

PROMPT_CONDITIONING_NONE = "none"
PROMPT_CONDITIONING_SIG_HEADER_V1 = "sig_header_v1"
PROMPT_CONDITIONING_SIG_HEADER_V2 = "sig_header_v2"
SUPPORTED_PROMPT_CONDITIONINGS = (
    PROMPT_CONDITIONING_NONE,
    PROMPT_CONDITIONING_SIG_HEADER_V1,
    PROMPT_CONDITIONING_SIG_HEADER_V2,
)

MAX_I32_LITS = 8
MAX_I64_LITS = 4
BUILTIN_I32_CONSTS = frozenset({-1, 0, 1, 2, 3, 4, 8, 10, 16, 32, 100, 255})

_LITERAL_TOKEN_RE = re.compile(
    r"""
    (?<![A-Za-z0-9_])
    (?<!\d\.)
    (?<!\w\.)
    (?<!')
    (?P<neg>-)?
    (?:
        (?P<hex>0[xX][0-9a-fA-F]+)
        |
        (?P<dec>[0-9]+)
    )
    (?!')
    (?![A-Za-z0-9_])
    (?!\.[0-9])
    (?!-bit\b)
    """,
    re.VERBOSE | re.IGNORECASE,
)


def _wrap_i32(val: int) -> int:
    u = val & 0xFFFFFFFF
    return u - 0x100000000 if u >= 0x80000000 else u


def _wrap_i64(val: int) -> int:
    u = val & 0xFFFFFFFFFFFFFFFF
    return u - 0x10000000000000000 if u >= 0x8000000000000000 else u


def _prompt_integers(prompt: str) -> Iterator[int]:
    """Include builtins for coverage while leaving model literal slots unchanged."""
    text = str(prompt)
    for m in _LITERAL_TOKEN_RE.finditer(text):
        neg_raw = m.group("neg")
        hex_raw = m.group("hex")
        dec_raw = m.group("dec")
        val = int(hex_raw, 16) if hex_raw is not None else int(dec_raw, 10)
        if neg_raw is not None:
            # Only treat '-' as unary negation when preceded by start or delimiter/operator.
            start = m.start()
            prev = text[start - 1] if start > 0 else ""
            if start == 0 or prev in " \t\n([,{:=;<>+-*/%&|^!~?":
                val = -val
            else:
                # Binary minus attached to an identifier/number: keep positive magnitude.
                pass

        yield val


def extract_prompt_literals(prompt: str) -> tuple[list[int], list[int]]:
    """Deterministically extract up to 8 i32 and 4 i64 non-builtin numeric literals from `prompt`.

    Skips 1-token Macro-IR v4 built-in constants and type/bit-width identifiers (`i32`, `i64`,
    `f32`, `u8`, `32-bit`, `64-bit`, `16-bit`, `8-bit`, `rgb565`, etc.). Unsigned 32-bit values
    in `[0x80000000, 0xFFFFFFFF]` wrap to signed `i32`.
    """
    i32_lits: list[int] = []
    i64_lits: list[int] = []
    seen_i32: set[int] = set()
    seen_i64: set[int] = set()

    for val in _prompt_integers(prompt):
        if val in BUILTIN_I32_CONSTS:
            continue

        if -0x80000000 <= val <= 0xFFFFFFFF:
            wrapped = _wrap_i32(val)
            if wrapped in BUILTIN_I32_CONSTS:
                continue
            if wrapped not in seen_i32 and len(i32_lits) < MAX_I32_LITS:
                seen_i32.add(wrapped)
                i32_lits.append(wrapped)
        elif -0x8000000000000000 <= val <= 0xFFFFFFFFFFFFFFFF:
            wrapped64 = _wrap_i64(val)
            if wrapped64 not in seen_i64 and len(i64_lits) < MAX_I64_LITS:
                seen_i64.add(wrapped64)
                i64_lits.append(wrapped64)

    return i32_lits, i64_lits


def _build_sig_header_parts(
    *,
    param_types: list[str],
    result_type: str,
    locs: list[str] | None = None,
    has_memory: bool = False,
    helpers: list[dict[str, Any]] | None = None,
    imports: list[dict[str, Any]] | None = None,
) -> list[str]:
    ptypes = [str(p) for p in param_types]
    parts = [f"fn({','.join(ptypes)})->{result_type}"]
    eff_locs = [str(x) for x in (locs or [])]
    if eff_locs:
        start = len(ptypes)
        end = start + len(eff_locs) - 1
        parts.append(f"loc[{start}..{end}]:{','.join(eff_locs)}")
    if has_memory:
        parts.append("mem")
    if helpers:
        h_parts: list[str] = []
        for idx, h in enumerate(helpers):
            sig = h["sig"] if isinstance(h.get("sig"), dict) else h
            hp = ",".join(str(x) for x in (sig.get("params") or []))
            res_list = sig.get("results") or ["i32"]
            hr = str(res_list[0]) if res_list else "i32"
            h_parts.append(f"h{idx}({hp})->{hr}")
        parts.append("help:" + ";".join(h_parts))
    if imports:
        i_parts: list[str] = []
        for idx, imp in enumerate(imports):
            sig = imp.get("sig")
            if isinstance(sig, dict):
                ip = ",".join(str(x) for x in (sig.get("params") or []))
                res_list = sig.get("results") or ["i32"]
                ir = str(res_list[0]) if res_list else "i32"
            else:
                ip = ",".join(["i32"] * int(imp.get("params", 1)))
                ir = str(imp.get("result", "i32"))
            iname = str(imp.get("name") or f"i{idx}")
            i_parts.append(f"i{idx}:{iname}({ip})->{ir}")
        parts.append("imp:" + ";".join(i_parts))
    return parts


def format_sig_header_v1(
    prompt: str,
    *,
    param_types: list[str],
    result_type: str,
    locs: list[str] | None = None,
    has_memory: bool = False,
    helpers: list[dict[str, Any]] | None = None,
    imports: list[dict[str, Any]] | None = None,
) -> str:
    """Prepend exact signature, local numbering, memory, helper, and import arities to `prompt`."""
    parts = _build_sig_header_parts(
        param_types=param_types,
        result_type=result_type,
        locs=locs,
        has_memory=has_memory,
        helpers=helpers,
        imports=imports,
    )
    return f"[{' '.join(parts)}] {str(prompt).strip()}"


def format_sig_header_v2(
    prompt: str,
    *,
    param_types: list[str],
    result_type: str,
    locs: list[str] | None = None,
    has_memory: bool = False,
    helpers: list[dict[str, Any]] | None = None,
    imports: list[dict[str, Any]] | None = None,
    i32_lits: list[int] | None = None,
    i64_lits: list[int] | None = None,
) -> str:
    """Prepend sig_header_v1 plus Macro-IR v5 literal table (`lits:L0=...`, `lits64:M0=...`)."""
    parts = _build_sig_header_parts(
        param_types=param_types,
        result_type=result_type,
        locs=locs,
        has_memory=has_memory,
        helpers=helpers,
        imports=imports,
    )
    if i32_lits is None and i64_lits is None:
        eff_i32, eff_i64 = extract_prompt_literals(prompt)
    else:
        eff_i32 = [_wrap_i32(int(v)) for v in (i32_lits or [])[:MAX_I32_LITS]]
        eff_i64 = [_wrap_i64(int(v)) for v in (i64_lits or [])[:MAX_I64_LITS]]
    if eff_i32:
        parts.append("lits:" + ",".join(f"L{k}={v}" for k, v in enumerate(eff_i32)))
    if eff_i64:
        parts.append("lits64:" + ",".join(f"M{k}={v}" for k, v in enumerate(eff_i64)))
    return f"[{' '.join(parts)}] {str(prompt).strip()}"


def format_row_prompt(
    row: dict[str, Any],
    mode: str = PROMPT_CONDITIONING_SIG_HEADER_V1,
) -> str:
    """Format a dataset or benchmark row dictionary according to `mode`."""
    raw_prompt = str(row["prompt"]).strip()
    if mode == PROMPT_CONDITIONING_NONE:
        return raw_prompt
    if mode not in (PROMPT_CONDITIONING_SIG_HEADER_V1, PROMPT_CONDITIONING_SIG_HEADER_V2):
        raise ValueError(
            f"Unsupported prompt_conditioning={mode!r}; expected one of {SUPPORTED_PROMPT_CONDITIONINGS}"
        )
    has_mem = bool(row.get("has_memory")) or (row.get("memory_pages") is not None)
    if mode == PROMPT_CONDITIONING_SIG_HEADER_V2:
        row_i32 = row.get("i32_lits")
        row_i64 = row.get("i64_lits")
        return format_sig_header_v2(
            raw_prompt,
            param_types=list(row.get("param_types") or ["i32"]),
            result_type=str(row.get("result_type") or "i32"),
            locs=list(row.get("locals") or []),
            has_memory=has_mem,
            helpers=list(row.get("helpers") or []) or None,
            imports=list(row.get("imports") or []) or None,
            i32_lits=list(row_i32) if row_i32 is not None else None,
            i64_lits=list(row_i64) if row_i64 is not None else None,
        )
    return format_sig_header_v1(
        raw_prompt,
        param_types=list(row.get("param_types") or ["i32"]),
        result_type=str(row.get("result_type") or "i32"),
        locs=list(row.get("locals") or []),
        has_memory=has_mem,
        helpers=list(row.get("helpers") or []) or None,
        imports=list(row.get("imports") or []) or None,
    )
