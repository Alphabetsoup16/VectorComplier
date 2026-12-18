"""OpenAI & Anthropic-compatible local latent HTTP server (`/v1/chat/completions`, `/v1/messages`, `/v1/latent/compile`)."""

from __future__ import annotations

import argparse
import json
import threading
import time
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any

from .client import ManifoldError, ensure_model_asset
from .mlx_runtime import LocalLatentRuntime, MlxQwenResidualBackend, configure_mlx_metal_env

MODEL_ID = "vectorcompiler/local-latent"

MODEL_ASSET_PROFILES: dict[str, dict[str, str | None]] = {
    "7b": {
        "decoder": "direct_latent_decoder_7b_v1.safetensors",
        "lora": None,
        "feedback_proj": "direct_in_llm_feedback_proj_7b_v1.safetensors",
        "feedback_lora": "qwen25_7b_feedback_lora_v1.safetensors",
    },
    "1.5b": {
        "decoder": "direct_latent_decoder_v1.safetensors",
        "lora": None,
        "feedback_proj": "direct_in_llm_feedback_proj_v1.safetensors",
        "feedback_lora": "qwen25_15b_feedback_lora_v1.safetensors",
    },
}


def detect_model_profile(model_dir: str | Path) -> str:
    """Detect whether *model_dir* configures a 7B (`hidden_size >= 3072`) or 1.5B backbone."""
    cfg_path = Path(model_dir) / "config.json"
    if cfg_path.is_file():
        try:
            cfg = json.loads(cfg_path.read_text(encoding="utf-8"))
            if int(cfg.get("hidden_size", 0)) >= 3072:
                return "7b"
        except (OSError, ValueError, TypeError):
            pass
    return "1.5b"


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
    """Resolve 7B or 1.5B latent decoder, Mid-LoRA, and Turn-2 feedback checkpoint paths."""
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


def _extract_last_user_prompt(messages: Any) -> str:
    if not isinstance(messages, list):
        raise ValueError("`messages` must be a non-empty list")
    for msg in reversed(messages):
        if isinstance(msg, dict) and msg.get("role") == "user":
            content = msg.get("content")
            if isinstance(content, str) and content.strip():
                return content.strip()
            if isinstance(content, list):
                parts = [
                    str(item.get("text", ""))
                    for item in content
                    if isinstance(item, dict) and item.get("type") in ("text", "input_text")
                ]
                joined = "\n".join(p for p in parts if p.strip()).strip()
                if joined:
                    return joined
    raise ValueError("`messages` must contain a user message with non-empty text")


def _render_compile_text(res: dict[str, Any]) -> str:
    return (
        f"// VectorCompiler Direct Latent Wasm ({res['wasm_bytes']}B, "
        f"sha256={res['ir_sha256'][:16]}, link={res['link_strategy']}, code_tokens=0)\n"
        + (res.get("decompile") or "")
    )


def create_latent_http_server(
    runtime: LocalLatentRuntime,
    host: str = "127.0.0.1",
    port: int = 8787,
) -> ThreadingHTTPServer:
    """Create a thread-safe OpenAI & Anthropic-compatible HTTP server backed by `LocalLatentRuntime`."""
    lock = threading.Lock()

    class _Handler(BaseHTTPRequestHandler):
        def log_message(self, format: str, *args: object) -> None:
            del format, args

        def _send_json(self, status: HTTPStatus, payload: dict[str, Any]) -> None:
            body = (json.dumps(payload) + "\n").encode("utf-8")
            self.send_response(int(status))
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def _send_sse_events(self, events: list[tuple[str, dict[str, Any]]]) -> None:
            chunks = [
                f"event: {event_name}\ndata: {json.dumps(payload)}\n\n".encode()
                for event_name, payload in events
            ]
            body = b"".join(chunks)
            self.send_response(int(HTTPStatus.OK))
            self.send_header("Content-Type", "text/event-stream; charset=utf-8")
            self.send_header("Cache-Control", "no-cache")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)
            self.wfile.flush()

        def _read_json_body(self) -> dict[str, Any]:
            raw_len = self.headers.get("Content-Length")
            if raw_len is None:
                raise ValueError("missing Content-Length header")
            length = int(raw_len)
            if length <= 0 or length > 8 * 1024 * 1024:
                raise ValueError("invalid Content-Length")
            parsed = json.loads(self.rfile.read(length).decode("utf-8"))
            if not isinstance(parsed, dict):
                raise ValueError("JSON request body must be an object")
            return parsed

        def _compile_message_request(self, req: dict[str, Any]) -> tuple[dict[str, Any], str]:
            prompt = _extract_last_user_prompt(req.get("messages"))
            decompile_raw = req.get("decompile")
            decompile_lang = "rust" if decompile_raw is None else str(decompile_raw)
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
            return res, _render_compile_text(res)

        def do_GET(self) -> None:
            path = self.path.split("?", 1)[0]
            if path == "/health":
                self._send_json(
                    HTTPStatus.OK,
                    {
                        "ok": True,
                        "runtime": "vectorcompiler-local-latent",
                        "model": MODEL_ID,
                    },
                )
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
                req = self._read_json_body()
            except Exception as exc:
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
                            decompile=req.get("decompile"),
                            emit_component=bool(req.get("emit_component", False)),
                            verify_component=bool(req.get("verify_component", False)),
                            slice_params=req.get("slice_params"),
                        )
                    self._send_json(HTTPStatus.OK, res)
                except (ManifoldError, ValueError) as exc:
                    self._send_json(HTTPStatus.BAD_REQUEST, {"ok": False, "error": str(exc)})
                return

            if path == "/v1/chat/completions":
                try:
                    res, rendered = self._compile_message_request(req)
                except (ManifoldError, ValueError) as exc:
                    self._send_json(HTTPStatus.BAD_REQUEST, {"ok": False, "error": str(exc)})
                    return

                self._send_json(
                    HTTPStatus.OK,
                    {
                        "id": f"chatcmpl-vc-{int(time.time() * 1000)}",
                        "object": "chat.completion",
                        "created": int(time.time()),
                        "model": str(req.get("model") or MODEL_ID),
                        "choices": [
                            {
                                "index": 0,
                                "message": {"role": "assistant", "content": rendered},
                                "finish_reason": "stop",
                            }
                        ],
                        "usage": {
                            "prompt_tokens": 0,
                            "completion_tokens": 0,
                            "total_tokens": 0,
                        },
                        "vectorcompiler": res,
                    },
                )
                return

            if path == "/v1/messages":
                try:
                    res, rendered = self._compile_message_request(req)
                except (ManifoldError, ValueError) as exc:
                    self._send_json(
                        HTTPStatus.BAD_REQUEST,
                        {
                            "type": "error",
                            "error": {"type": "invalid_request_error", "message": str(exc)},
                        },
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
                        ]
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
                    },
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
    )
    with LocalLatentRuntime(
        backend,
        decoder_weights=assets["decoder"],
        auto_download_models=args.auto_download,
    ) as runtime:
        if not args.no_warmup:
            runtime.warmup()
        srv = create_latent_http_server(runtime, host=args.host, port=args.port)
        print(f"VectorCompiler local latent server listening on http://{args.host}:{args.port}")
        try:
            srv.serve_forever()
        except KeyboardInterrupt:
            pass
        finally:
            srv.shutdown()


if __name__ == "__main__":
    main()
