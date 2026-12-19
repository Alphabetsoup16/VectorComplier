"""Deterministic prompt signature conditioning shared across SDK, MLX eval, and HF cloud trainers."""

from __future__ import annotations

from typing import Any

PROMPT_CONDITIONING_NONE = "none"
PROMPT_CONDITIONING_SIG_HEADER_V1 = "sig_header_v1"
SUPPORTED_PROMPT_CONDITIONINGS = (
    PROMPT_CONDITIONING_NONE,
    PROMPT_CONDITIONING_SIG_HEADER_V1,
)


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
    return f"[{' '.join(parts)}] {str(prompt).strip()}"


def format_row_prompt(
    row: dict[str, Any],
    mode: str = PROMPT_CONDITIONING_SIG_HEADER_V1,
) -> str:
    """Format a dataset or benchmark row dictionary according to `mode`."""
    raw_prompt = str(row["prompt"]).strip()
    if mode == PROMPT_CONDITIONING_NONE:
        return raw_prompt
    if mode != PROMPT_CONDITIONING_SIG_HEADER_V1:
        raise ValueError(
            f"Unsupported prompt_conditioning={mode!r}; expected one of {SUPPORTED_PROMPT_CONDITIONINGS}"
        )
    has_mem = bool(row.get("has_memory")) or (row.get("memory_pages") is not None)
    return format_sig_header_v1(
        raw_prompt,
        param_types=list(row.get("param_types") or ["i32"]),
        result_type=str(row.get("result_type") or "i32"),
        locs=list(row.get("locals") or []),
        has_memory=has_mem,
        helpers=list(row.get("helpers") or []) or None,
        imports=list(row.get("imports") or []) or None,
    )
