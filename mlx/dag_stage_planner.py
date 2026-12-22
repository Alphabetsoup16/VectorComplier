#!/usr/bin/env python3
"""Backbone-guided local MLX DAG stage planner & compositional task describer.

Reuses an already-loaded `MlxQwenResidualBackend(..., load_upper_tail=True)` so Qwen3-14B
layers `0..39`, `model.norm.weight`, and quantized `lm_head` stay resident ONCE in unified
memory (zero duplicate 7.8 GB load). Uses Qwen3 non-thinking chat mode (`<think>\n\n</think>\n`)
to emit compact typed JSON DAG stage plans parsed by `parse_stage_specs_json`.

Also provides `describe_compositional_task(task)` which describes helper-IR / import-based
compositional tasks strictly from `helpers`, `imports`, and `public_cases` (never reading
`ref_tokens` or `hidden_cases`).
"""

from __future__ import annotations

import json
import sys
import time
from collections.abc import Sequence
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
for _p in (ROOT, ROOT / "sdk" / "python"):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

from vectorcompiler.dag_outliner import (  # noqa: E402
    StageSpec,
    build_dag_outline_prompt,
    parse_stage_specs_json,
)

# Qwen3 chat special token IDs (verified in added_tokens.json)
_IM_START = 151644
_IM_END = 151645
_THINK_OPEN = 151667
_THINK_CLOSE = 151668
_ENDOFTEXT = 151643


def _encode_text_untruncated(backend: Any, text: str) -> list[int]:
    """Encode plain UTF-8 text via backend BPE without `max_enc_len` truncation."""
    from vectorcompiler.mlx_runtime import _QWEN_PRETOK_RE

    ids: list[int] = []
    for piece in _QWEN_PRETOK_RE.findall(text):
        encoded = "".join(backend._byte_to_unicode[b] for b in piece.encode("utf-8"))
        for tok in backend._bpe(encoded):
            tid = backend._vocab.get(tok)
            if tid is not None:
                ids.append(int(tid))
    return ids


def _build_qwen3_nothink_ids(backend: Any, system_text: str, user_text: str) -> list[int]:
    nl = _encode_text_untruncated(backend, "\n")
    nl2 = _encode_text_untruncated(backend, "\n\n")
    sys_hdr = _encode_text_untruncated(backend, "system\n")
    usr_hdr = _encode_text_untruncated(backend, "user\n")
    ast_hdr = _encode_text_untruncated(backend, "assistant\n")
    return [
        _IM_START,
        *sys_hdr,
        *_encode_text_untruncated(backend, system_text),
        _IM_END,
        *nl,
        _IM_START,
        *usr_hdr,
        *_encode_text_untruncated(backend, user_text),
        _IM_END,
        *nl,
        _IM_START,
        *ast_hdr,
        _THINK_OPEN,
        *nl2,
        _THINK_CLOSE,
        *nl,
    ]


class MlxQwenStagePlanner:
    """KV-cached JSON stage planner running on an existing `MlxQwenResidualBackend`."""

    def __init__(
        self,
        backend: Any,
        *,
        max_new_tokens: int = 280,
        allow_unit_cases: bool = False,
    ) -> None:
        self._backend = backend
        self._max_new_tokens = int(max_new_tokens)
        self._allow_unit_cases = bool(allow_unit_cases)
        self._cache: dict[tuple[str, str, tuple[str, ...], str, bool], list[StageSpec] | None] = {}
        self.raw_outputs: dict[str, str] = {}
        self.timings_ms: list[float] = []

    def _generate_json_on_thread(self, prompt_ids: list[int]) -> str:
        b = self._backend
        b._ensure_loaded_on_thread()
        mx = b._mx
        layer_end = int(b._layer_end) if b._layer_end is not None else 0
        stop_set = {_IM_END, _ENDOFTEXT}

        tok_mx = mx.array([prompt_ids], dtype=mx.int32)
        h_lo = b._embed_rows(tok_mx)
        kv_lower: list[tuple[Any, Any]] = []
        for li in range(layer_end):
            h_lo, kv_l = b._run_block_with_kv(h_lo, li, {}, 1.0, 0, None)
            kv_lower.append(kv_l)
        lo_offset = len(prompt_ids)

        x_up = h_lo
        kv_upper: list[tuple[Any, Any]] = []
        for li in range(layer_end, b._n_layers):
            x_up, kv_u = b._run_block_with_kv(x_up, li, {}, 1.0, 0, None)
            kv_upper.append(kv_u)
        up_offset = len(prompt_ids)

        logits_0 = b._lm_head_logits(x_up[:, -1:, :]).astype(mx.float32)
        eval_list: list[Any] = [logits_0]
        for k_t, v_t in kv_lower:
            eval_list.extend((k_t, v_t))
        for k_t, v_t in kv_upper:
            eval_list.extend((k_t, v_t))
        mx.eval(eval_list)

        cur_tok = int(mx.argmax(logits_0).item())
        gen: list[int] = []
        brace_depth = 0
        seen_open = False
        in_str = False
        esc = False

        for step in range(self._max_new_tokens):
            if cur_tok < 0 or cur_tok in stop_set:
                break
            gen.append(cur_tok)
            chunk = b.decode_token_ids([cur_tok])
            for ch in chunk:
                if in_str:
                    if esc:
                        esc = False
                    elif ch == "\\":
                        esc = True
                    elif ch == '"':
                        in_str = False
                    continue
                if ch == '"':
                    in_str = True
                elif ch == "{":
                    seen_open = True
                    brace_depth += 1
                elif ch == "}" and seen_open:
                    brace_depth -= 1
            if seen_open and brace_depth <= 0:
                break
            if step + 1 >= self._max_new_tokens:
                break

            step_mx = b._embed_rows(mx.array([[cur_tok]], dtype=mx.int32))
            new_kvl: list[tuple[Any, Any]] = []
            for li in range(layer_end):
                step_mx, kv_l = b._run_block_with_kv(step_mx, li, {}, 1.0, lo_offset, kv_lower[li])
                new_kvl.append(kv_l)
            kv_lower = new_kvl
            lo_offset += 1

            new_kvu: list[tuple[Any, Any]] = []
            for idx, li in enumerate(range(layer_end, b._n_layers)):
                step_mx, kv_u = b._run_block_with_kv(step_mx, li, {}, 1.0, up_offset, kv_upper[idx])
                new_kvu.append(kv_u)
            kv_upper = new_kvu
            up_offset += 1

            logits_s = b._lm_head_logits(step_mx).astype(mx.float32)
            mx.eval(logits_s)
            cur_tok = int(mx.argmax(logits_s).item())

        return b.decode_token_ids(gen)

    def plan_stages(
        self,
        prompt: str,
        topology: str,
        param_types: Sequence[str],
        result_type: str = "i32",
        has_memory: bool = False,
    ) -> list[StageSpec] | None:
        key = (
            prompt,
            topology,
            tuple(str(x) for x in param_types),
            str(result_type),
            bool(has_memory),
        )
        if key in self._cache:
            return self._cache[key]

        system_text = (
            "You are a WebAssembly DAG decomposition planner. "
            "Emit strictly valid compact JSON with key 'stages' and no prose."
        )
        user_text = build_dag_outline_prompt(
            prompt,
            topology,
            param_types=param_types,
            result_type=result_type,
            has_memory=has_memory,
            allow_unit_cases=self._allow_unit_cases,
        )
        self._backend._ensure_loaded()
        prompt_ids = _build_qwen3_nothink_ids(self._backend, system_text, user_text)
        t0 = time.perf_counter()
        raw = self._backend._run_on_mlx_thread(lambda: self._generate_json_on_thread(prompt_ids))
        ms = (time.perf_counter() - t0) * 1000.0
        self.timings_ms.append(round(ms, 2))
        self.raw_outputs[prompt] = raw
        specs = parse_stage_specs_json(
            raw,
            fallback_param_types=param_types,
            fallback_result_type=result_type,
            fallback_has_memory=has_memory,
        )
        self._cache[key] = specs
        return specs


_BIN_OP_SYM: dict[str, str] = {
    "i32_add": "+",
    "i64_add": "+",
    "f32_add": "+",
    "i32_sub": "-",
    "i64_sub": "-",
    "f32_sub": "-",
    "i32_mul": "*",
    "i64_mul": "*",
    "f32_mul": "*",
    "i32_xor": "^",
    "i64_xor": "^",
    "i32_and": "&",
    "i64_and": "&",
    "i32_or": "|",
    "i64_or": "|",
}

_CMP_OP_SYM: dict[str, str] = {
    "i32_gt_s": ">",
    "i32_lt_s": "<",
    "i32_gt_u": ">u",
    "i32_lt_u": "<u",
    "i32_eq": "==",
    "i64_lt_s": "<",
    "i64_eq": "==",
    "f32_gt": ">",
    "f32_lt": "<",
}


def summarize_helper_ir(body: Sequence[dict[str, Any]], param_types: Sequence[str]) -> str:
    """Symbolically execute a simple straight-line helper IR body into a human-readable formula."""
    names = ["a", "b", "c", "d"][: max(1, len(param_types))]
    stack: list[str] = []
    for ins in body:
        op = str(ins.get("op") or "")
        if op == "local_get":
            idx = int(ins.get("index", 0))
            stack.append(names[idx] if idx < len(names) else f"l{idx}")
        elif op in ("i32_const", "i64_const", "f32_const"):
            stack.append(str(ins.get("value", 0)))
        elif op in _BIN_OP_SYM and len(stack) >= 2:
            rhs = stack.pop()
            lhs = stack.pop()
            stack.append(f"({lhs} {_BIN_OP_SYM[op]} {rhs})")
        elif op in _CMP_OP_SYM and len(stack) >= 2:
            rhs = stack.pop()
            lhs = stack.pop()
            stack.append(f"({lhs} {_CMP_OP_SYM[op]} {rhs})")
        elif op == "select" and len(stack) >= 3:
            cond = stack.pop()
            v_false = stack.pop()
            v_true = stack.pop()
            if cond == f"({v_true} > {v_false})":
                stack.append(f"max({v_true}, {v_false})")
            elif cond == f"({v_true} < {v_false})":
                stack.append(f"min({v_true}, {v_false})")
            else:
                stack.append(f"({v_true} if {cond} else {v_false})")
        elif op == "return":
            break
        else:
            return f"ops={','.join(str(x.get('op')) for x in body[:6])}"
    sig_args = ", ".join(names)
    expr = stack[-1] if stack else "?"
    return f"({sig_args}) -> {expr}"


def _fmt_case_io(cases: Sequence[dict[str, Any]], *, limit: int = 3) -> str:
    parts: list[str] = []
    for c in cases[:limit]:
        args = c.get("args") or []
        exp = c.get("expect") or {}
        a_s = ", ".join(str(a.get("value")) for a in args if isinstance(a, dict))
        e_s = str(exp.get("value")) if isinstance(exp, dict) else str(exp)
        parts.append(f"f({a_s})={e_s}")
    return "; ".join(parts)


def describe_compositional_task(task: dict[str, Any]) -> tuple[str, list[StageSpec] | None]:
    """Build a leak-free prompt and optional `fixed_ir` helper `StageSpec`s for a compositional task.

    Strictly reads ONLY `param_types`, `result_type`, `helpers`, `imports`, and `public_cases`.
    NEVER reads `ref_tokens` or `hidden_cases`.
    """
    pt = tuple(str(x) for x in (task.get("param_types") or ["i32"]))
    rt = str(task.get("result_type") or "i32")
    helpers = list(task.get("helpers") or [])
    imports = list(task.get("imports") or [])
    pub_cases = list(task.get("public_cases") or [])
    io_str = _fmt_case_io(pub_cases, limit=4)
    p_names = ", ".join(f"{n}:{t}" for n, t in zip(["a", "b", "c", "d"], pt, strict=False))

    if helpers:
        h_descs: list[str] = []
        stage_specs: list[StageSpec] = []
        dep_names: list[str] = []
        for idx, h in enumerate(helpers):
            sig = h.get("sig") or {}
            hp = tuple(str(x) for x in (sig.get("params") or ["i32"]))
            hr = str((sig.get("results") or [rt])[0])
            hl = tuple(str(x) for x in (h.get("locals") or []))
            body = list(h.get("body") or [])
            expr_s = summarize_helper_ir(body, hp)
            h_name = f"helper_{idx}"
            h_descs.append(f"helper {idx} ({','.join(hp)}->{hr}): {expr_s}")
            fixed_mod = {
                "program_ir_version": 2,
                "export_name": h_name,
                "func": {
                    "sig": {"params": list(hp), "results": [hr]},
                    "locals": list(hl),
                    "body": body,
                },
            }
            stage_specs.append(
                StageSpec(
                    name=h_name,
                    prompt=f"Provided {h_name}: {expr_s}",
                    params=hp,
                    result=hr,
                    locals=hl,
                    depends_on=(),
                    has_memory=False,
                    fixed_ir=fixed_mod,
                )
            )
            dep_names.append(h_name)
        prompt = (
            f"Compose function ({p_names}) -> {rt} using "
            + " and ".join(h_descs)
            + ". Must call helper 0 (via call_local_0)"
            + (" and helper 1 (via call_local_1)" if len(helpers) > 1 else "")
            + f". Examples: {io_str}."
        )
        root_spec = StageSpec(
            name="compose_root",
            prompt=prompt,
            params=pt,
            result=rt,
            locals=(),
            depends_on=tuple(dep_names),
            has_memory=False,
        )
        stage_specs.append(root_spec)
        return prompt, stage_specs

    if imports:
        i_descs: list[str] = []
        for idx, imp in enumerate(imports):
            mod = str(imp.get("module") or "env")
            name = str(imp.get("name") or f"imp_{idx}")
            sig = imp.get("sig") or {}
            ip = ",".join(str(x) for x in (sig.get("params") or []))
            ir_ = str((sig.get("results") or [rt])[0])
            i_descs.append(f"import {idx} {mod}.{name}({ip})->{ir_}")
        prompt = (
            f"Compute ({p_names}) -> {rt} calling "
            + " and ".join(i_descs)
            + f" (via call_import). Examples: {io_str}."
        )
        return prompt, None

    return json.dumps({"params": list(pt), "result": rt, "examples": io_str}), None
