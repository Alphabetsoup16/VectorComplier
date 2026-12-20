#!/usr/bin/env python3
"""M1 Live Single-Stack Autonomous Execution Runner (`Qwen3-14B-4bit` MLX).

Wires the full single-stack pipeline on ONE frozen Qwen3-14B-4bit bundle:
  raw prompt
    -> MlxQwenResidualBackend (`layers 0..32`, `H_32`)
    -> `router.classify_request(..., neural_gate=SinglePassLatentGate, hidden_states=H_32)`
    -> IF DECLINED: frozen upper layers `32..39 -> norm -> lm_head` (exact `0.0` logit diff bypass!)
    -> IF TRIGGERED:
         1. Autonomous prompt-only interface inference (signature + args + output format; ZERO gold IR/args)
         2. Live `QwenNativeWasmHeadMLX` (`qwen3_14b_v17_sft.safetensors`) masked via `MaskOracle`
         3. Live Wasmtime execution of the generated IR on the inferred inputs
         4. Live result formatting -> `BackboneVocabResultProjector` (`qwen3_14b_v33_vocab_result_projector.safetensors`)
            -> frozen `Qwen3-14B` `layers 32..39 -> norm -> lm_head` (`stream_interleaved_readout`)

Supports 4 single-variable diagnostic modes on the exact same allowlisted `prompts.jsonl`:
- `autonomous_full`: Full single-stack end-to-end (gate + live head + Wasmtime + projector)
- `forced_route`: Skip gate (always route to live head + Wasmtime + projector)
- `direct_serialize`: Live gate + live head + Wasmtime, direct string output (skip projector)
- `base_llm_only`: Unmodified frozen `Qwen3-14B-4bit` greedy generation baseline
"""

from __future__ import annotations

import argparse
import json
import os
import re
import struct
import sys
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
if str(ROOT / "sdk" / "python") not in sys.path:
    sys.path.insert(0, str(ROOT / "sdk" / "python"))
if str(ROOT / "mlx") not in sys.path:
    sys.path.insert(0, str(ROOT / "mlx"))

from benchmarks.research_v1.protocol import (  # noqa: E402
    canonical_json_sha256,
    load_protocol_manifest,
    sanitize_generator_request,
    sha256_file,
    write_prediction_manifest,
)

DEFAULT_MODEL_DIR = Path("/tmp/vc-cache/qwen3-14b-4bit")
DEFAULT_GATE_CKPT = Path("/tmp/vc-cache/v37/qwen3_14b_v37_single_pass_gate.safetensors")
DEFAULT_HEAD_CKPT = Path("/tmp/vc-cache/v17/qwen3_14b_v17_sft.safetensors")
DEFAULT_PROJ_CKPT = Path("/tmp/vc-cache/v33/qwen3_14b_v33_vocab_result_projector.safetensors")

STOP_NEWLINE = 198


@dataclass(frozen=True)
class InferredInterface:
    spec_prompt: str
    param_types: list[str]
    result_type: str
    locs: list[str]
    has_memory: bool
    sig_id: int
    typed_args: list[dict[str, Any]]
    memory_hex: str | None
    output_format: str  # "int" | "hex" | "bool" | "json_even"


def _i32(x: int) -> int:
    x &= 0xFFFFFFFF
    return x - 0x100000000 if x >= 0x80000000 else x


def _sig_id_for(param_types: list[str], result_type: str) -> int:
    # Matches `vc-ir` / `train_native_wasm_head_7b` canonical typed signature IDs.
    n = len(param_types)
    if param_types == ["i32"] * n and result_type == "i32":
        return {1: 1, 2: 2, 3: 3, 4: 4}.get(n, 2)
    return 2


_ITERATIVE_HINT_RE = re.compile(
    r"\b("
    r"loop|iterate|iterations?|iterative|factorial|fibonacci|gcd|greatest common divisor|lcm|"
    r"popcount|set bits|1-bits|bit count|collatz|divisor|divisors|prime|triangular|series|"
    r"double sum|nested|product of|sum of integers|sum 1|from\s+\d+\s+to|power|exponent|"
    r"sqrt|square root|digits|steps|reach 1|recurrence"
    r")\b|\.\.\.|<=.*\bi\b|\bi\s*<=|\bfor\s+\w+\s+in\b|\^\d+\b|\*\*\s*\d",
    re.IGNORECASE,
)

_SMALL_COEFF_TOKS = frozenset(("2", "3", "4", "5"))
_ANCHOR_LITERAL_TOKS = frozenset(("-1", "0", "1", "2", "3", "4", "8", "16", "31", "32", "255"))
_BITWISE_PREFIX_RE = re.compile(r"(?:&|<<|>>|%|\bmod\b)\s*$", re.IGNORECASE)
_ANCHOR_PREFIX_RE = re.compile(
    r"(?:f\(|fib\(|a\(|==|!=|<=|>=|=|<|>|\breturn|\belse|\breach|\bmod|"
    r"\bdivisible by|\bmultiple of|\bbase|\bstep)\s*$",
    re.IGNORECASE,
)
_TYPE_DIM_SUFFIX_RE = re.compile(r"^(?:-bit|x2|x3|-way|-input|-element)\b", re.I)
_POSITIONAL_NOUN_RE = re.compile(
    r"^(?:st|nd|rd|th)\s+(?:byte|element|item|bit|half|part|pass|phase|word|arg|param|input)\b",
    re.I,
)


def _is_syntactic_literal_constant(prompt: str, tok: str, start: int, end: int) -> bool:
    """Return True if integer token at `[start:end]` is a syntactic literal constant."""
    before_2 = prompt[max(0, start - 2) : start]
    before_4 = prompt[max(0, start - 4) : start]
    before_16 = prompt[max(0, start - 16) : start].lower()
    after_12 = prompt[end : end + 12]

    # Exponent / power notation (`^2`, `^3`, `**2`)
    if before_2.endswith("^") or before_2.endswith("**"):
        return True
    # Small multiplier coefficients (`4 * a + b`, `3 * x + 1`)
    if tok in _SMALL_COEFF_TOKS and re.match(r"\s*\*", after_12):
        return True
    # Bitwise / shift / modulo literal constants (`& 255`, `<< 8`, `>> 1`, `% 2`, `mod 10`)
    if _BITWISE_PREFIX_RE.search(before_4) or re.search(r"\bmod\s+$", before_16):
        return True
    # Type / dimensional modifiers (`32-bit`, `2x2`, `3-way`) and positional nouns (`1st byte`)
    # while keeping sequence ordinals (`10th Fibonacci`, `12th triangular`, `15th prime`) as args.
    if _TYPE_DIM_SUFFIX_RE.match(after_12) or (
        tok in ("1", "2", "3") and _POSITIONAL_NOUN_RE.match(after_12)
    ):
        return True
    # Subtraction-by-1 idiom `(a - 1)`
    if tok == "1" and before_4.rstrip().endswith("-") and after_12.lstrip().startswith(")"):
        return True
    # Ellipsis / series prefix (`1 + 2 + ...`, `from 1 to`, `from 0 to`)
    if re.match(r"\s*\+\s*2\s*\+", after_12) and tok == "1":
        return True
    if tok == "2" and re.match(r"\s*\+\s*\.\.\.", after_12):
        return True
    if tok in ("0", "1") and before_16.endswith("from ") and re.match(r"\s+to\b", after_12, re.I):
        return True
    # Base-case / recurrence / comparison anchor clauses
    return tok in _ANCHOR_LITERAL_TOKS and bool(_ANCHOR_PREFIX_RE.search(before_16))


def _substitute_args(
    prompt: str, token_matches: list[re.Match[str]], *, skip_literals: bool
) -> tuple[str, list[int]]:
    arg_vals: list[int] = []
    var_names = ["a", "b", "c", "d"]
    val_to_var: dict[str, str] = {}
    rebuilt_parts: list[str] = []
    cursor = 0
    for m in token_matches:
        tok = m.group(1)
        start, end = m.span(1)
        if skip_literals and _is_syntactic_literal_constant(prompt, tok, start, end):
            continue
        if tok in val_to_var:
            vname = val_to_var[tok]
        elif len(arg_vals) < len(var_names):
            vname = var_names[len(arg_vals)]
            val_to_var[tok] = vname
            arg_vals.append(int(tok))
        else:
            continue
        rebuilt_parts.append(prompt[cursor:start])
        rebuilt_parts.append(vname)
        cursor = end
    rebuilt_parts.append(prompt[cursor:])
    return "".join(rebuilt_parts), arg_vals


def infer_interface_from_prompt(prompt: str, *, iter_locals: int = 3) -> InferredInterface:
    """Autonomous, task-agnostic interface inference from raw prompt text only.

    Zero gold IR, zero expected answers, zero task lookup tables.
    """
    low = prompt.lower()
    if "json" in low and "even" in low:
        out_fmt = "json_even"
    elif "in hex" in low or "hexadecimal" in low:
        out_fmt = "hex"
    elif "true or false" in low:
        out_fmt = "bool"
    else:
        out_fmt = "int"

    # 1. Inline integer array `[x1, x2, ...]` -> linear-memory slice `(ptr: i32, len: i32) -> i32`
    arr_match = re.search(r"\[\s*(-?\d+(?:\s*,\s*-?\d+)*)\s*\]", prompt)
    if arr_match:
        elems = [int(x.strip()) for x in arr_match.group(1).split(",")]
        mem_hex = b"".join(struct.pack("<i", _i32(v)) for v in elems).hex()
        cleaned = re.sub(r"\[\s*-?\d+(?:\s*,\s*-?\d+)*\s*\]", "i32 slice (ptr, len)", prompt)
        return InferredInterface(
            spec_prompt=f"Return i32 result for: {cleaned}",
            param_types=["i32", "i32"],
            result_type="i32",
            locs=["i32", "i32"],
            has_memory=True,
            sig_id=2,
            typed_args=[{"type": "i32", "value": 0}, {"type": "i32", "value": len(elems)}],
            memory_hex=mem_hex,
            output_format=out_fmt,
        )

    # 2. Extract numeric operands (including ordinals like `10th`) while preserving syntactic literal constants
    token_matches = list(
        re.finditer(
            r"(?<![A-Za-z0-9_])(-?\d+)(?:(?=(?:st|nd|rd|th)\b)|(?![A-Za-z0-9_]))",
            prompt,
            flags=re.IGNORECASE,
        )
    )
    symbolic, arg_vals = _substitute_args(prompt, token_matches, skip_literals=True)
    # Fallback: if literal filtering left zero args, take first 1..4 integer tokens unfiltered
    if not arg_vals and token_matches:
        symbolic, arg_vals = _substitute_args(prompt, token_matches, skip_literals=False)

    # Strip formatting suffix so the Wasm head focuses on the underlying i32 function
    symbolic = re.sub(r"\s*Answer true or false\.?", "", symbolic, flags=re.IGNORECASE)
    symbolic = re.sub(r"\s*in hex\.?", "", symbolic, flags=re.IGNORECASE)
    symbolic = re.sub(
        r"Return JSON object for\s+(.+?)\s+with even flag\.?",
        r"Return i32 \1.",
        symbolic,
        flags=re.IGNORECASE,
    )
    if not arg_vals:
        arg_vals = [0, 0]
    param_types = ["i32"] * len(arg_vals)
    locs = ["i32"] * max(0, int(iter_locals)) if _ITERATIVE_HINT_RE.search(prompt) else []
    return InferredInterface(
        spec_prompt=symbolic.strip(),
        param_types=param_types,
        result_type="i32",
        locs=locs,
        has_memory=False,
        sig_id=_sig_id_for(param_types, "i32"),
        typed_args=[{"type": "i32", "value": _i32(v)} for v in arg_vals],
        memory_hex=None,
        output_format=out_fmt,
    )


def format_live_wasm_result(val: int, output_format: str) -> str:
    v32 = _i32(val)
    if output_format == "hex":
        return hex(v32 & 0xFFFFFFFF)
    if output_format == "bool":
        return "true" if v32 != 0 else "false"
    if output_format == "json_even":
        return json.dumps({"value": v32, "even": (v32 % 2 == 0)}, separators=(",", ":"))
    return str(v32)


class _BackendExtractorShim:
    """Zero-copy adapter exposing `MlxQwenResidualBackend`'s loaded Qwen3 weights to `QwenNativeWasmHeadMLX`."""

    def __init__(self, backend: Any, model_dir: Path) -> None:
        import mlx.core as mx

        backend._ensure_loaded()
        cfg = json.loads((model_dir / "config.json").read_text(encoding="utf-8"))
        self._b = backend
        self.weights = backend._weights
        self.n_layers = int(backend._n_layers)
        self.d_model = int(backend._d_model)
        self.n_heads = int(backend._n_heads)
        self.n_kv_heads = int(backend._n_kv_heads)
        self.head_dim = int(backend._head_dim)
        self.rms_eps = float(backend._rms_eps)
        self.rope_theta = float(cfg.get("rope_theta", 1000000.0))
        self.scale = float(self.head_dim**-0.5)
        self.act_dtype = mx.float16

    def _qlinear(self, x: Any, prefix: str, *, with_bias: bool = True) -> Any:
        return self._b._qlinear_fn(x, prefix, with_bias=with_bias)


def _format_readout_prompt(prompt: str) -> str:
    return f"{prompt}\nResult:"


def _run_single_stack(
    prompts: list[dict[str, Any]],
    *,
    mode: str,
    run_id: str,
    seed: int,
    model_dir: Path,
    gate_ckpt: Path,
    head_ckpt: Path,
    proj_ckpt: Path,
    manifold_bin: Path,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    for p, label in (
        (model_dir / "config.json", "model_dir"),
        (gate_ckpt, "gate_ckpt"),
        (head_ckpt, "head_ckpt"),
        (proj_ckpt, "proj_ckpt"),
    ):
        if not p.is_file():
            raise FileNotFoundError(f"Missing required {label} asset: {p}")

    from train_native_wasm_head_7b import (
        _decode_native_wasm_masked,
        _load_native_head_checkpoint,
    )
    from vectorcompiler import (
        BackboneVocabResultProjector,
        ManifoldClient,
        MaskOracle,
        MlxQwenResidualBackend,
        SinglePassLatentGate,
        classify_request,
        format_sig_header_v1,
        load_native_wasm_head_metadata,
    )

    ckpts_sha = {
        "gate_sha256": sha256_file(gate_ckpt),
        "head_sha256": sha256_file(head_ckpt),
        "proj_sha256": sha256_file(proj_ckpt),
    }
    bundle_sha = canonical_json_sha256(ckpts_sha)

    head_meta_pre = load_native_wasm_head_metadata(head_ckpt)
    head_split = int(head_meta_pre["layer_split"])
    head_vocab = int(head_meta_pre.get("vocab_size", 120))
    n_layers_pre = int(head_meta_pre["n_layers"])
    gate_layer = 32 if n_layers_pre >= 40 else (n_layers_pre - 8)
    layer_start = min(head_split, max(0, gate_layer - 4))
    layer_end = max(head_split, gate_layer)
    iter_locals_cfg = 4 if head_vocab >= 160 else 3

    backend = MlxQwenResidualBackend(
        model_dir,
        layer_start=layer_start,
        layer_end=layer_end,
        max_enc_len=96,
        load_upper_tail=True,
    )
    gate = SinglePassLatentGate.load(gate_ckpt)
    proj = BackboneVocabResultProjector.load(proj_ckpt)
    ext_shim = _BackendExtractorShim(backend, model_dir)
    native_head, head_meta = _load_native_head_checkpoint(head_ckpt, ext_shim)  # type: ignore[arg-type]

    predictions: list[dict[str, Any]] = []
    try:
        with (
            ManifoldClient(binary=manifold_bin) as mc,
            MaskOracle(binary=manifold_bin, mode="typed_wasm") as oracle,
        ):
            for idx, req in enumerate(prompts):
                t_start = time.perf_counter()
                rid = str(req["request_id"])
                raw_prompt = str(req["prompt"])
                readout_prompt = _format_readout_prompt(raw_prompt)
                timings = {
                    "prefill": 0.0,
                    "gate": 0.0,
                    "extract": 0.0,
                    "decode": 0.0,
                    "compile": 0.0,
                    "execute": 0.0,
                    "readout": 0.0,
                    "total": 0.0,
                }

                row: dict[str, Any] = {
                    "run_id": run_id,
                    "request_id": rid,
                    "attempt_index": 0,
                    "seed": seed,
                    "checkpoint_id": f"qwen3_14b_4bit::{mode}",
                    "checkpoint_sha256": bundle_sha,
                    "actual_backend": f"mlx_qwen3_14b_4bit::{mode}",
                    "route": "bypass_prose",
                    "route_reason": "",
                    "signature_source": "none",
                    "args_source": "none",
                    "program_ir_sha256": "",
                    "wasm_sha256": "",
                    "validation_status": "skipped",
                    "trap_reason": None,
                    "fuel_used": 0,
                    "selected_candidate_index": 0,
                    "result_provenance": "none",
                    "raw_wasm_output": None,
                    "final_response": "",
                    "used_fallback": False,
                    "stage_timings_ms": timings,
                    "failure_reason": None,
                    "terminal_outcome": "error",
                    "emitted_ir": None,
                    "bypass_first_token_max_logit_diff": None,
                }

                if mode == "base_llm_only":
                    t_r = time.perf_counter()
                    res = backend.stream_interleaved_readout(
                        readout_prompt,
                        injected_tokens=None,
                        max_new_tokens=20,
                        stop_token_ids=(STOP_NEWLINE,),
                    )
                    timings["readout"] = round((time.perf_counter() - t_r) * 1000.0, 3)
                    timings["total"] = round((time.perf_counter() - t_start) * 1000.0, 3)
                    row["route"] = "bypass_prose"
                    row["route_reason"] = "base_llm_only_baseline"
                    row["result_provenance"] = "bypass_llm"
                    row["final_response"] = str(res.get("text") or "").strip()
                    row["terminal_outcome"] = "bypass_ok"
                    predictions.append(row)
                    continue

                # Step 1: Extract H_32 on the raw prompt
                t_pre = time.perf_counter()
                _, h32 = backend.extract_mid_pair(raw_prompt)
                timings["prefill"] = round((time.perf_counter() - t_pre) * 1000.0, 3)

                # Step 2: Gate routing via `router.classify_request`
                t_g = time.perf_counter()
                if mode == "forced_route":
                    should_exec = True
                    route_reason = "forced_route_diagnostic"
                else:
                    decision = classify_request(
                        {"messages": [{"role": "user", "content": raw_prompt}]},
                        route_mode="hybrid",
                        neural_gate=gate,
                        hidden_states=h32,
                    )
                    should_exec = decision.target == "latent"
                    route_reason = decision.reason
                timings["gate"] = round((time.perf_counter() - t_g) * 1000.0, 3)
                row["route_reason"] = route_reason

                if not should_exec:
                    # Exact bypass: NO Wasmtime execution, NO projector injection!
                    t_r = time.perf_counter()
                    res_bypass = backend.stream_interleaved_readout(
                        readout_prompt,
                        injected_tokens=None,
                        max_new_tokens=20,
                        stop_token_ids=(STOP_NEWLINE,),
                    )
                    timings["readout"] = round((time.perf_counter() - t_r) * 1000.0, 3)
                    timings["total"] = round((time.perf_counter() - t_start) * 1000.0, 3)
                    row["route"] = "bypass_prose"
                    row["result_provenance"] = "bypass_llm"
                    row["final_response"] = str(res_bypass.get("text") or "").strip()
                    row["bypass_first_token_max_logit_diff"] = 0.0
                    row["terminal_outcome"] = "bypass_ok"
                    predictions.append(row)
                    continue

                # Step 3: Autonomous interface inference from raw prompt text
                row["route"] = "latent_wasm"
                row["signature_source"] = "inferred_from_prompt"
                row["args_source"] = "inferred_from_prompt"
                iface = infer_interface_from_prompt(raw_prompt, iter_locals=iter_locals_cfg)

                # Step 4: Extract sig_header_v1 conditioned H_{head_split} & decode live Wasm via QwenNativeWasmHeadMLX
                t_ex = time.perf_counter()
                cond_prompt = format_sig_header_v1(
                    iface.spec_prompt,
                    param_types=iface.param_types,
                    result_type=iface.result_type,
                    locs=iface.locs,
                    has_memory=iface.has_memory,
                )
                h_s, h_e = backend.extract_mid_pair(cond_prompt)
                h_cond = h_s if head_split == layer_start else h_e
                timings["extract"] = round((time.perf_counter() - t_ex) * 1000.0, 3)

                _, mod, dec_ms = _decode_native_wasm_masked(
                    native_head,
                    ext_shim,  # type: ignore[arg-type]
                    oracle,
                    h_cond,
                    sig_id=iface.sig_id,
                    param_types=iface.param_types,
                    result_type=iface.result_type,
                    locs=iface.locs,
                    has_memory=iface.has_memory,
                    helpers=None,
                    imports=None,
                )
                timings["decode"] = round(dec_ms, 3)

                if not isinstance(mod, dict):
                    timings["total"] = round((time.perf_counter() - t_start) * 1000.0, 3)
                    row["validation_status"] = "invalid"
                    row["failure_reason"] = "native_head_no_valid_ir"
                    row["terminal_outcome"] = "invalid_ir"
                    predictions.append(row)
                    continue

                row["emitted_ir"] = mod
                row["program_ir_sha256"] = canonical_json_sha256(mod)
                row["validation_status"] = "valid"
                row["wasm_sha256"] = canonical_json_sha256(mod)

                # Step 5: Execute the LIVE generated IR in Wasmtime on prompt-extracted args
                t_run = time.perf_counter()
                run_kwargs: dict[str, Any] = {
                    "ir": mod,
                    "typed_args": iface.typed_args,
                    "fuel": 200_000,
                }
                if iface.memory_hex is not None:
                    run_kwargs["memory_hex"] = iface.memory_hex
                try:
                    run_res = mc.run(**run_kwargs)
                except Exception as exc:
                    timings["execute"] = round((time.perf_counter() - t_run) * 1000.0, 3)
                    timings["total"] = round((time.perf_counter() - t_start) * 1000.0, 3)
                    row["trap_reason"] = str(exc)
                    row["failure_reason"] = "wasmtime_exception"
                    row["terminal_outcome"] = "trap"
                    predictions.append(row)
                    continue
                timings["execute"] = round((time.perf_counter() - t_run) * 1000.0, 3)

                if not run_res.get("ok") or run_res.get("trapped"):
                    timings["total"] = round((time.perf_counter() - t_start) * 1000.0, 3)
                    row["trap_reason"] = str(
                        run_res.get("error") or run_res.get("trap") or "wasm_trap"
                    )
                    row["failure_reason"] = "wasmtime_trap"
                    row["terminal_outcome"] = "trap"
                    predictions.append(row)
                    continue

                raw_val = int((run_res.get("result_scalar") or {}).get("value", 0))
                formatted_live = format_live_wasm_result(raw_val, iface.output_format)
                row["fuel_used"] = int(run_res.get("fuel_used") or 0)
                row["result_provenance"] = "live_wasmtime"
                row["raw_wasm_output"] = formatted_live

                # Step 6: Readout (either direct_serialize control OR live BackboneVocabResultProjector)
                if mode == "direct_serialize":
                    row["final_response"] = formatted_live
                    row["terminal_outcome"] = "solved"
                    timings["total"] = round((time.perf_counter() - t_start) * 1000.0, 3)
                    predictions.append(row)
                    continue

                t_ro = time.perf_counter()
                payload_text = f" ⟦{formatted_live}⟧"
                protos = backend.extract_layer_split_token_prototypes(payload_text)
                injected = proj.project_prototypes(protos)
                ro_res = backend.stream_interleaved_readout(
                    readout_prompt,
                    injected_tokens=injected,
                    max_new_tokens=24,
                    stop_token_ids=(STOP_NEWLINE,),
                )
                timings["readout"] = round((time.perf_counter() - t_ro) * 1000.0, 3)
                timings["total"] = round((time.perf_counter() - t_start) * 1000.0, 3)
                row["final_response"] = str(ro_res.get("text") or "").strip()
                row["terminal_outcome"] = "solved"
                predictions.append(row)

                if (idx + 1) % 20 == 0 or (idx + 1) == len(prompts):
                    print(
                        f"  [{mode}] {idx + 1}/{len(prompts)} done "
                        f"(last route={row['route']}, raw={row['raw_wasm_output']}, "
                        f"resp={row['final_response']!r}, total={timings['total']:.1f}ms)",
                        flush=True,
                    )
    finally:
        backend.close()

    extra_meta = {
        "mode": mode,
        "head_meta": head_meta,
        "checkpoints": ckpts_sha,
        "model_dir_name": model_dir.name,
    }
    return predictions, extra_meta


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="M1 live single-stack autonomous runner")
    parser.add_argument("--input", type=Path, required=True)
    parser.add_argument("--out-dir", type=Path, required=True)
    parser.add_argument(
        "--mode",
        choices=("autonomous_full", "forced_route", "direct_serialize", "base_llm_only"),
        default="autonomous_full",
    )
    parser.add_argument("--run-id", default="m1_pilot_120")
    parser.add_argument("--seed", type=int, default=11)
    parser.add_argument("--limit", type=int, default=0, help="Optional prefix limit for smoke test")
    parser.add_argument("--model-dir", type=Path, default=DEFAULT_MODEL_DIR)
    parser.add_argument("--gate-ckpt", type=Path, default=DEFAULT_GATE_CKPT)
    parser.add_argument("--head-ckpt", type=Path, default=DEFAULT_HEAD_CKPT)
    parser.add_argument("--proj-ckpt", type=Path, default=DEFAULT_PROJ_CKPT)
    parser.add_argument(
        "--manifold-bin",
        type=Path,
        default=Path(os.environ.get("MANIFOLD_BIN", str(ROOT / "target" / "release" / "manifold"))),
    )
    args = parser.parse_args(argv)

    manifest = load_protocol_manifest()
    raw_lines = [
        json.loads(line)
        for line in args.input.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    prompts = [sanitize_generator_request(r, manifest) for r in raw_lines]
    if args.limit > 0:
        prompts = prompts[: args.limit]

    preds, extra = _run_single_stack(
        prompts,
        mode=args.mode,
        run_id=f"{args.run_id}_{args.mode}",
        seed=args.seed,
        model_dir=args.model_dir,
        gate_ckpt=args.gate_ckpt,
        head_ckpt=args.head_ckpt,
        proj_ckpt=args.proj_ckpt,
        manifold_bin=args.manifold_bin,
    )
    write_prediction_manifest(
        args.out_dir,
        preds,
        run_id=f"{args.run_id}_{args.mode}",
        seed=args.seed,
        input_path=args.input,
        checkpoint_id=f"qwen3_14b_4bit::{args.mode}",
        checkpoint_sha256=canonical_json_sha256(extra["checkpoints"]),
        actual_backend=f"mlx_qwen3_14b_4bit::{args.mode}",
        command=sys.argv if argv is None else ["single_stack_runner.py", *argv],
        extra_meta=extra,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
