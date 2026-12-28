"""OpenAI & Anthropic-compatible local latent HTTP server (`/v1/chat/completions`, `/v1/messages`, `/v1/latent/compile`)."""

from __future__ import annotations

import argparse
import hashlib
import json
import threading
import time
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any

from ._contracts import z3_proven
from .client import SDK_VERSION, ManifoldError, ensure_model_asset
from .mlx_runtime import LocalLatentRuntime, MlxQwenResidualBackend, configure_mlx_metal_env
from .ratchet_cache import WasmRatchetCache
from .router import (
    UpstreamForwarder,
    build_verdict_assumptions,
    classify_request,
    extract_last_user_prompt,
)

MODEL_ID = "vectorcompiler/local-latent"

MODEL_ASSET_PROFILES: dict[str, dict[str, str | None]] = {
    "14b": {
        "decoder": None,
        "lora": None,
        "feedback_proj": None,
        "feedback_lora": None,
    },
    "llama8b": {
        "decoder": None,
        "lora": None,
        "feedback_proj": None,
        "feedback_lora": None,
    },
    "gemma4": {
        "decoder": None,
        "lora": None,
        "feedback_proj": None,
        "feedback_lora": None,
    },
    "8b": {
        "decoder": None,
        "lora": None,
        "feedback_proj": None,
        "feedback_lora": None,
    },
    "4b": {
        "decoder": None,
        "lora": None,
        "feedback_proj": None,
        "feedback_lora": None,
    },
}


def detect_model_profile(model_dir: str | Path) -> str:
    """Detect backbone profile (`gemma4`, `llama8b`, `14b`, `8b`, or `4b`) from `config.json`."""
    cfg_path = Path(model_dir) / "config.json"
    if cfg_path.is_file():
        try:
            cfg = json.loads(cfg_path.read_text(encoding="utf-8"))
            model_type = str(cfg.get("model_type") or "").lower()
            archs = " ".join(str(a).lower() for a in (cfg.get("architectures") or []))
            if "gemma" in model_type or "gemma" in archs:
                return "gemma4"
            if model_type == "llama" or "llama" in archs:
                return "llama8b"
            hidden = int(cfg.get("hidden_size", 0))
            if hidden >= 5120:
                return "14b"
            if hidden >= 4096:
                return "8b"
            if hidden >= 2048:
                return "4b"
        except (OSError, ValueError, TypeError):
            pass
    return "4b"


def resolve_server_assets(
    model_dir: str | Path,
    *,
    decoder_weights: str | Path | None = None,
    lora_weights: str | Path | None = None,
    feedback_proj_weights: str | Path | None = None,
    feedback_lora_weights: str | Path | None = None,
    auto_download: bool = False,
    manifest_path: str | Path | None = None,
    cache_dir: str | Path | None = None,
) -> dict[str, str | None]:
    """Resolve optional latent decoder, Mid-LoRA, and Turn-2 feedback checkpoint paths."""
    profile = MODEL_ASSET_PROFILES[detect_model_profile(model_dir)]
    overrides: dict[str, str | Path | None] = {
        "decoder": decoder_weights,
        "lora": lora_weights,
        "feedback_proj": feedback_proj_weights,
        "feedback_lora": feedback_lora_weights,
    }
    resolved: dict[str, str | None] = {}
    for key, asset_name in profile.items():
        explicit = overrides[key]
        if explicit is not None:
            resolved[key] = str(explicit)
            continue
        if asset_name is None:
            resolved[key] = None
            continue
        try:
            resolved[key] = str(
                ensure_model_asset(
                    asset_name,
                    download=auto_download,
                    cache_dir=cache_dir,
                    manifest_path=manifest_path,
                )
            )
        except (FileNotFoundError, ManifoldError) as exc:
            if "mismatch" in str(exc) or (auto_download and key == "decoder"):
                raise
            resolved[key] = None
    return resolved


_extract_last_user_prompt = extract_last_user_prompt


def _render_compile_text(res: dict[str, Any]) -> str:
    sha = str(res.get("ir_sha256") or "")[:16]
    wasm_b = res.get("wasm_bytes") or 0
    strat = res.get("link_strategy") or "none"
    return (
        f"// VectorCompiler Direct Latent Wasm ({wasm_b}B, "
        f"sha256={sha}, link={strat}, code_tokens=0)\n" + (res.get("decompile") or "")
    )


def create_latent_http_server(
    runtime: LocalLatentRuntime,
    host: str = "127.0.0.1",
    port: int = 8787,
    *,
    route_mode: str = "latent_only",
    upstream_url: str | None = None,
    upstream_api_key: str | None = None,
    upstream_model: str | None = None,
    ratchet_cache: WasmRatchetCache | None = None,
) -> ThreadingHTTPServer:
    """Create a thread-safe OpenAI & Anthropic-compatible HTTP server backed by `LocalLatentRuntime`."""
    norm_mode = route_mode.strip().lower()
    if norm_mode not in ("latent_only", "hybrid", "auto"):
        raise ValueError(
            f"Unsupported route_mode {route_mode!r}; expected latent_only, hybrid, auto"
        )
    effective_mode = (
        "hybrid"
        if (norm_mode == "auto" and upstream_url)
        else ("latent_only" if norm_mode == "auto" else norm_mode)
    )
    forwarder = (
        UpstreamForwarder(
            upstream_url,
            api_key=upstream_api_key,
            model_override=upstream_model,
        )
        if upstream_url
        else None
    )
    lock = threading.Lock()
    counts_lock = threading.Lock()
    route_counts: dict[str, int] = {"latent": 0, "upstream": 0, "upstream_fallback": 0}

    def _bump_route(key: str) -> None:
        with counts_lock:
            route_counts[key] = route_counts.get(key, 0) + 1

    def _compile_with_optional_ratchet(
        prompt: str,
        req: dict[str, Any],
        *,
        decompile_lang: str | None,
    ) -> dict[str, Any]:
        if ratchet_cache is None:
            with lock:
                return runtime.compile_from_prompt(
                    prompt,
                    param_types=req.get("param_types"),
                    result_type=req.get("result_type"),
                    typed_cases=req.get("typed_cases"),
                    locals=req.get("locals"),
                    memory_pages=req.get("memory_pages"),
                    effort=str(req.get("effort", "fast")),
                    budget_ms=int(req.get("budget_ms", 3000)),
                    decompile=decompile_lang,
                    emit_component=bool(req.get("emit_component", False)),
                    verify_component=bool(req.get("verify_component", False)),
                    slice_params=req.get("slice_params"),
                )

        has_typed_cases = bool(req.get("typed_cases"))
        wants_component = bool(req.get("emit_component", False))
        sig_kwargs: dict[str, Any] = {
            "param_types": req.get("param_types"),
            "result_type": req.get("result_type"),
            "locals": req.get("locals"),
            "has_memory": bool(req.get("memory_pages")),
            "memory_pages": req.get("memory_pages"),
        }

        # Invariant: never bypass Wasmtime execution for incoming typed_cases or
        # component emission, and never record a cache hit / saved_decode_ms when
        # neural decoding is not actually skipped.
        # Example-scoped results belong to their request. Only the runtime can
        # attest that a proof covers the entire parameterized template.
        binding = hashlib.sha256(prompt.encode()).hexdigest()
        cacheable = not req.get("slice_params") and not req.get("verify_component")
        can_skip_decode = cacheable and not has_typed_cases and not wants_component
        if can_skip_decode:
            lookup = ratchet_cache.lookup(
                prompt,
                **sig_kwargs,
                accept_entry=lambda e: (
                    (
                        e.metadata.get("binding") == binding
                        or (
                            z3_proven(e.metadata)
                            and e.metadata.get("parameterized_contract") is True
                        )
                    )
                    and (
                        (decompile_lang is None)
                        or (
                            e.metadata.get("decompile_lang") == decompile_lang
                            and e.metadata.get("decompile") is not None
                        )
                    )
                ),
            )
            entry = lookup.entry
            if lookup.hit and entry is not None:
                return {
                    "ok": True,
                    "module": entry.ir_module,
                    "wasm_bytes": entry.metadata.get("wasm_bytes_len"),
                    "ir_sha256": entry.ir_sha256,
                    "link_strategy": entry.metadata.get("link_strategy") or "ratchet_cache_hit",
                    "solved_cases": None,
                    "cases_passed": None,
                    "cases_total": None,
                    "formal_equivalent": True if z3_proven(entry.metadata) else None,
                    "solver": entry.metadata.get("solver"),
                    "decompile": (
                        entry.metadata.get("decompile") if decompile_lang is not None else None
                    ),
                    "telemetry": {
                        "llm_ms": 0.0,
                        "manifold_ms": 0.0,
                        "turn2_used": False,
                        "code_tokens_emitted": 0,
                        "ratchet_hit": True,
                    },
                    "ratchet_cache": {
                        "hit": True,
                        "cache_key": lookup.cache_key,
                        "parameterized": lookup.canonical.parameterized,
                        "extracted_args": list(lookup.call_args),
                        "requires_execution": True,
                        "skipped_neural_decode": True,
                        "invalidated": False,
                    },
                }
            canon = lookup.canonical
            invalidated = lookup.invalidated
        else:
            canon = ratchet_cache.canonicalize(prompt, **sig_kwargs)
            invalidated = False

        with lock:
            res = runtime.compile_from_prompt(
                prompt,
                param_types=req.get("param_types"),
                result_type=req.get("result_type"),
                typed_cases=req.get("typed_cases"),
                locals=req.get("locals"),
                memory_pages=req.get("memory_pages"),
                effort=str(req.get("effort", "fast")),
                budget_ms=int(req.get("budget_ms", 3000)),
                decompile=decompile_lang,
                emit_component=bool(req.get("emit_component", False)),
                verify_component=bool(req.get("verify_component", False)),
                slice_params=req.get("slice_params"),
            )

        if (
            cacheable
            and res.get("ok")
            and res.get("ir_sha256")
            and res.get("formal_equivalent") is not False
        ):
            is_verified = res.get("solved_cases") is True or z3_proven(res)
            if (not ratchet_cache.require_verified) or is_verified:
                telemetry = res.get("telemetry") or {}
                try:
                    ratchet_cache.put(
                        prompt,
                        ir_module=res.get("module")
                        if isinstance(res.get("module"), dict)
                        else None,
                        ir_sha256=str(res["ir_sha256"]),
                        **sig_kwargs,
                        verified=is_verified,
                        decode_ms=float(telemetry.get("llm_ms") or 0.0),
                        metadata={
                            "link_strategy": res.get("link_strategy"),
                            "wasm_bytes_len": res.get("wasm_bytes"),
                            "formal_equivalent": True if z3_proven(res) else None,
                            "solver": res.get("solver"),
                            "binding": binding,
                            "parameterized_contract": res.get("parameterized_contract") is True,
                            "decompile_lang": decompile_lang,
                            "decompile": res.get("decompile"),
                        },
                        allow_external_ir_sha256=True,
                    )
                except ValueError:
                    pass

        res["ratchet_cache"] = {
            "hit": False,
            "cache_key": canon.cache_key,
            "parameterized": canon.parameterized,
            "extracted_args": list(canon.extracted_args),
            "requires_execution": True,
            "skipped_neural_decode": False,
            "invalidated": invalidated,
        }
        return res

    class _Handler(BaseHTTPRequestHandler):
        def log_message(self, format: str, *args: object) -> None:
            del format, args

        def _send_json(
            self,
            status: HTTPStatus | int,
            payload: dict[str, Any],
            *,
            extra_headers: dict[str, str] | None = None,
        ) -> None:
            body = (json.dumps(payload) + "\n").encode("utf-8")
            self.send_response(int(status))
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(body)))
            if extra_headers:
                for hk, hv in extra_headers.items():
                    self.send_header(hk, hv)
            self.end_headers()
            self.wfile.write(body)

        def _send_sse_events(
            self,
            events: list[tuple[str | None, dict[str, Any] | str]],
            *,
            extra_headers: dict[str, str] | None = None,
        ) -> None:
            chunks = []
            for event_name, payload in events:
                event = f"event: {event_name}\n" if event_name else ""
                data = payload if isinstance(payload, str) else json.dumps(payload)
                chunks.append(f"{event}data: {data}\n\n".encode())
            body = b"".join(chunks)
            self.send_response(int(HTTPStatus.OK))
            self.send_header("Content-Type", "text/event-stream; charset=utf-8")
            self.send_header("Cache-Control", "no-cache")
            self.send_header("Content-Length", str(len(body)))
            if extra_headers:
                for hk, hv in extra_headers.items():
                    self.send_header(hk, hv)
            self.end_headers()
            self.wfile.write(body)
            self.wfile.flush()

        def _read_json_body(self) -> tuple[dict[str, Any], bytes]:
            raw_len = self.headers.get("Content-Length")
            if raw_len is None:
                raise ValueError("missing Content-Length header")
            length = int(raw_len)
            if length <= 0 or length > 8 * 1024 * 1024:
                raise ValueError("invalid Content-Length")
            raw_body = self.rfile.read(length)
            parsed = json.loads(raw_body.decode("utf-8"))
            if not isinstance(parsed, dict):
                raise ValueError("JSON request body must be an object")
            return parsed, raw_body

        def _forward_upstream(self, raw_body: bytes, route_label: str) -> None:
            if forwarder is None:
                self._send_json(
                    HTTPStatus.BAD_REQUEST,
                    {
                        "ok": False,
                        "error": "upstream route requested but --upstream-url is not set",
                    },
                    extra_headers={"X-VectorCompiler-Route": route_label},
                )
                return

            def _on_resp(status: int, ctype: str, stream: Any) -> None:
                is_sse = "text/event-stream" in ctype.lower()
                if is_sse:
                    self.send_response(status)
                    self.send_header("Content-Type", ctype)
                    self.send_header("Cache-Control", "no-cache")
                    self.send_header("X-VectorCompiler-Route", route_label)
                    self.send_header("Connection", "close")
                    self.end_headers()
                    self.close_connection = True
                    while True:
                        chunk = stream.read(4096)
                        if not chunk:
                            break
                        self.wfile.write(chunk)
                        self.wfile.flush()
                else:
                    data = stream.read()
                    self.send_response(status)
                    self.send_header("Content-Type", ctype)
                    self.send_header("Content-Length", str(len(data)))
                    self.send_header("X-VectorCompiler-Route", route_label)
                    self.end_headers()
                    self.wfile.write(data)

            _bump_route(route_label)
            incoming = dict(self.headers.items())
            forwarder.forward_stream(self.path, raw_body, incoming, _on_resp)

        def _compile_message_request(self, req: dict[str, Any]) -> tuple[dict[str, Any], str]:
            prompt = _extract_last_user_prompt(req.get("messages"))
            decompile_raw = req.get("decompile")
            decompile_lang = "rust" if decompile_raw is None else str(decompile_raw)
            res = _compile_with_optional_ratchet(prompt, req, decompile_lang=decompile_lang)
            res["verdict_assumptions"] = build_verdict_assumptions(
                res,
                typed_cases=req.get("typed_cases"),
                imports=req.get("imports"),
            )
            return res, _render_compile_text(res)

        def do_GET(self) -> None:
            path = self.path.split("?", 1)[0]
            if path == "/health":
                with counts_lock:
                    counts_copy = dict(route_counts)
                native_meta = getattr(runtime.backend, "native_head_metadata", None)
                health_payload: dict[str, Any] = {
                    "ok": True,
                    "version": SDK_VERSION,
                    "runtime": "vectorcompiler-local-latent",
                    "model": MODEL_ID,
                    "route_mode": effective_mode,
                    "upstream_configured": forwarder is not None,
                    "route_counts": counts_copy,
                    "native_head": native_meta,
                    "capabilities": ["compile", "plan_module", "arena_v3", "component_wit"],
                }
                if ratchet_cache is not None:
                    health_payload["ratchet_cache"] = ratchet_cache.stats()
                self._send_json(HTTPStatus.OK, health_payload)
            elif path == "/v1/models":
                self._send_json(
                    HTTPStatus.OK,
                    {
                        "object": "list",
                        "data": [
                            {
                                "id": MODEL_ID,
                                "object": "model",
                                "owned_by": "vectorcompiler",
                            }
                        ],
                    },
                )
            else:
                self._send_json(HTTPStatus.NOT_FOUND, {"error": f"unknown path: {self.path}"})

        def do_POST(self) -> None:
            path = self.path.split("?", 1)[0]
            try:
                req, raw_body = self._read_json_body()
            except Exception as exc:
                self._send_json(HTTPStatus.BAD_REQUEST, {"ok": False, "error": str(exc)})
                return

            if path == "/v1/latent/plan":
                raw_plan = req.get("plan")
                plan_obj: dict[str, Any] = raw_plan if isinstance(raw_plan, dict) else req
                funcs = plan_obj.get("functions")
                if not isinstance(funcs, list) or not funcs:
                    self._send_json(
                        HTTPStatus.BAD_REQUEST,
                        {"ok": False, "error": "`plan.functions` must be a non-empty list"},
                    )
                    return
                try:
                    with lock:
                        res = runtime._mcp.plan_module(
                            plan_obj,
                            solver=str(req.get("solver", "auto")),
                            fuel=int(req.get("fuel", 100_000)),
                            compact=bool(req.get("compact", False)),
                        )
                    res["code_tokens_emitted"] = 0
                    _bump_route("latent")
                    self._send_json(
                        HTTPStatus.OK, res, extra_headers={"X-VectorCompiler-Route": "latent"}
                    )
                except (ManifoldError, ValueError) as exc:
                    self._send_json(HTTPStatus.BAD_REQUEST, {"ok": False, "error": str(exc)})
                return

            if path == "/v1/latent/compile":
                prompt = req.get("prompt")
                if not isinstance(prompt, str) or not prompt.strip():
                    self._send_json(
                        HTTPStatus.BAD_REQUEST,
                        {"ok": False, "error": "`prompt` must be a non-empty string"},
                    )
                    return
                try:
                    res = _compile_with_optional_ratchet(
                        prompt, req, decompile_lang=req.get("decompile")
                    )
                    res["verdict_assumptions"] = build_verdict_assumptions(
                        res,
                        typed_cases=req.get("typed_cases"),
                        imports=req.get("imports"),
                    )
                    _bump_route("latent")
                    self._send_json(
                        HTTPStatus.OK, res, extra_headers={"X-VectorCompiler-Route": "latent"}
                    )
                except (ManifoldError, ValueError) as exc:
                    self._send_json(HTTPStatus.BAD_REQUEST, {"ok": False, "error": str(exc)})
                return

            if path in ("/v1/chat/completions", "/v1/messages"):
                is_anthropic = path == "/v1/messages"
                decision = classify_request(
                    req, route_mode=effective_mode, headers=dict(self.headers.items())
                )
                if decision.target == "upstream":
                    self._forward_upstream(raw_body, "upstream")
                    return

                try:
                    res, rendered = self._compile_message_request(req)
                except (ManifoldError, ValueError) as exc:
                    if effective_mode == "hybrid" and forwarder is not None:
                        self._forward_upstream(raw_body, "upstream_fallback")
                        return
                    if is_anthropic:
                        self._send_json(
                            HTTPStatus.BAD_REQUEST,
                            {
                                "type": "error",
                                "error": {"type": "invalid_request_error", "message": str(exc)},
                            },
                            extra_headers={"X-VectorCompiler-Route": "latent"},
                        )
                    else:
                        self._send_json(
                            HTTPStatus.BAD_REQUEST,
                            {"ok": False, "error": str(exc)},
                            extra_headers={"X-VectorCompiler-Route": "latent"},
                        )
                    return

                failed_contract = (not res.get("ok")) or (
                    bool(req.get("typed_cases")) and not bool(res.get("solved_cases"))
                )
                if failed_contract and effective_mode == "hybrid" and forwarder is not None:
                    self._forward_upstream(raw_body, "upstream_fallback")
                    return

                _bump_route("latent")
                assumptions = res["verdict_assumptions"]
                if not is_anthropic:
                    now = time.time()
                    common = {
                        "id": f"chatcmpl-vc-{int(now * 1000)}",
                        "created": int(now),
                        "model": str(req.get("model") or MODEL_ID),
                    }
                    usage = {"prompt_tokens": 0, "completion_tokens": 0, "total_tokens": 0}
                    metadata = {"vectorcompiler": res, "verdict_assumptions": assumptions}
                    route_header = {"X-VectorCompiler-Route": "latent"}
                    if req.get("stream") is True:
                        options = req.get("stream_options")
                        include_usage = (
                            isinstance(options, dict) and options.get("include_usage") is True
                        )
                        chunk = {**common, "object": "chat.completion.chunk"}
                        if include_usage:
                            chunk["usage"] = None
                        events: list[tuple[str | None, dict[str, Any] | str]] = [
                            (
                                None,
                                {
                                    **chunk,
                                    "choices": [
                                        {"index": 0, "delta": delta, "finish_reason": finish}
                                    ],
                                    **(metadata if finish else {}),
                                },
                            )
                            for delta, finish in (
                                ({"role": "assistant"}, None),
                                ({"content": rendered}, None),
                                ({}, "stop"),
                            )
                        ]
                        if include_usage:
                            events.append((None, {**chunk, "choices": [], "usage": usage}))
                        events.append((None, "[DONE]"))
                        self._send_sse_events(events, extra_headers=route_header)
                        return

                    self._send_json(
                        HTTPStatus.OK,
                        {
                            **common,
                            "object": "chat.completion",
                            "choices": [
                                {
                                    "index": 0,
                                    "message": {"role": "assistant", "content": rendered},
                                    "finish_reason": "stop",
                                }
                            ],
                            "usage": usage,
                            **metadata,
                        },
                        extra_headers=route_header,
                    )
                    return

                msg_id = f"msg_vc_{int(time.time() * 1000)}"
                model_name = str(req.get("model") or MODEL_ID)
                if bool(req.get("stream", False)):
                    self._send_sse_events(
                        [
                            (
                                "message_start",
                                {
                                    "type": "message_start",
                                    "message": {
                                        "id": msg_id,
                                        "type": "message",
                                        "role": "assistant",
                                        "content": [],
                                        "model": model_name,
                                        "stop_reason": None,
                                        "stop_sequence": None,
                                        "usage": {"input_tokens": 0, "output_tokens": 0},
                                    },
                                },
                            ),
                            (
                                "content_block_start",
                                {
                                    "type": "content_block_start",
                                    "index": 0,
                                    "content_block": {"type": "text", "text": ""},
                                },
                            ),
                            (
                                "content_block_delta",
                                {
                                    "type": "content_block_delta",
                                    "index": 0,
                                    "delta": {"type": "text_delta", "text": rendered},
                                },
                            ),
                            ("content_block_stop", {"type": "content_block_stop", "index": 0}),
                            (
                                "message_delta",
                                {
                                    "type": "message_delta",
                                    "delta": {"stop_reason": "end_turn", "stop_sequence": None},
                                    "usage": {"output_tokens": 0},
                                },
                            ),
                            ("message_stop", {"type": "message_stop"}),
                        ],
                        extra_headers={"X-VectorCompiler-Route": "latent"},
                    )
                    return

                self._send_json(
                    HTTPStatus.OK,
                    {
                        "id": msg_id,
                        "type": "message",
                        "role": "assistant",
                        "model": model_name,
                        "content": [{"type": "text", "text": rendered}],
                        "stop_reason": "end_turn",
                        "stop_sequence": None,
                        "usage": {"input_tokens": 0, "output_tokens": 0},
                        "vectorcompiler": res,
                        "verdict_assumptions": assumptions,
                    },
                    extra_headers={"X-VectorCompiler-Route": "latent"},
                )
                return

            self._send_json(HTTPStatus.NOT_FOUND, {"error": f"unknown path: {self.path}"})

    return ThreadingHTTPServer((host, port), _Handler)


def main() -> None:
    parser = argparse.ArgumentParser(description="VectorCompiler Local-LLM Latent HTTP Server")
    parser.add_argument("--model-dir", required=True, help="Local 4-bit MLX Qwen model directory")
    parser.add_argument(
        "--decoder-weights", default=None, help="Override DirectLatentWasmDecoder path"
    )
    parser.add_argument(
        "--lora-weights", default=None, help="Override Turn-1 Mid-LoRA adapter path"
    )
    parser.add_argument(
        "--feedback-proj-weights",
        default=None,
        help="Override Turn-2 feedback soft-token projector path",
    )
    parser.add_argument(
        "--feedback-lora-weights",
        default=None,
        help="Override Turn-2 Mid-LoRA adapter path",
    )
    parser.add_argument(
        "--native-head-weights",
        default=None,
        help="Optional `qwen25_native_wasm_head_v1` safetensors checkpoint for 14B/Llama-3.1 heads",
    )
    parser.add_argument(
        "--max-ops-per-buffer",
        type=int,
        default=None,
        help="Optional MLX_MAX_OPS_PER_BUFFER Metal tuning override",
    )
    parser.add_argument(
        "--max-mb-per-buffer",
        type=int,
        default=None,
        help="Optional MLX_MAX_MB_PER_BUFFER Metal tuning override",
    )
    parser.add_argument(
        "--auto-download", action="store_true", help="Auto-fetch release model assets"
    )
    parser.add_argument(
        "--route-mode",
        choices=("latent_only", "hybrid", "auto"),
        default="auto",
        help="Routing strategy (`auto` enables `hybrid` when `--upstream-url` is provided)",
    )
    parser.add_argument(
        "--upstream-url",
        default=None,
        help="Upstream OpenAI/Anthropic base URL for hybrid chat/tool_use pass-through",
    )
    parser.add_argument(
        "--upstream-api-key",
        default=None,
        help="Optional API key for `--upstream-url`",
    )
    parser.add_argument(
        "--upstream-model",
        default=None,
        help="Optional model override when forwarding to `--upstream-url`",
    )
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8787)
    parser.add_argument(
        "--no-warmup",
        action="store_true",
        help="Skip initial Metal compile & manifold latent-server warmup",
    )
    args = parser.parse_args()

    configure_mlx_metal_env(
        max_ops_per_buffer=args.max_ops_per_buffer,
        max_mb_per_buffer=args.max_mb_per_buffer,
    )
    assets = resolve_server_assets(
        args.model_dir,
        decoder_weights=args.decoder_weights,
        lora_weights=args.lora_weights,
        feedback_proj_weights=args.feedback_proj_weights,
        feedback_lora_weights=args.feedback_lora_weights,
        auto_download=args.auto_download,
    )

    backend = MlxQwenResidualBackend(
        args.model_dir,
        lora_weights=assets["lora"],
        feedback_proj_weights=assets["feedback_proj"],
        feedback_lora_weights=assets["feedback_lora"],
        native_wasm_head_weights=args.native_head_weights,
    )
    with LocalLatentRuntime(
        backend,
        decoder_weights=assets["decoder"],
        auto_download_models=args.auto_download,
    ) as runtime:
        if not args.no_warmup:
            runtime.warmup()
        srv = create_latent_http_server(
            runtime,
            host=args.host,
            port=args.port,
            route_mode=args.route_mode,
            upstream_url=args.upstream_url,
            upstream_api_key=args.upstream_api_key,
            upstream_model=args.upstream_model,
        )
        print(f"VectorCompiler local latent server listening on http://{args.host}:{args.port}")
        try:
            srv.serve_forever()
        except KeyboardInterrupt:
            pass
        finally:
            srv.shutdown()


if __name__ == "__main__":
    main()
