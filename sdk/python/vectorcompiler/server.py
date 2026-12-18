"""OpenAI-compatible local latent HTTP server (`POST /v1/chat/completions`, `POST /v1/latent/compile`)."""

from __future__ import annotations

import argparse
import json
import threading
import time
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from typing import Any

from .client import ManifoldError
from .mlx_runtime import LocalLatentRuntime, MlxQwenResidualBackend

MODEL_ID = "vectorcompiler/local-latent"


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
                    if isinstance(item, dict) and item.get("type") == "text"
                ]
                joined = "\n".join(p for p in parts if p.strip()).strip()
                if joined:
                    return joined
    raise ValueError("`messages` must contain a user message with non-empty text")


def create_latent_http_server(
    runtime: LocalLatentRuntime,
    host: str = "127.0.0.1",
    port: int = 8787,
) -> ThreadingHTTPServer:
    """Create a thread-safe OpenAI-compatible HTTP server backed by `LocalLatentRuntime`."""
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

        def do_GET(self) -> None:
            if self.path == "/health":
                self._send_json(
                    HTTPStatus.OK,
                    {
                        "ok": True,
                        "runtime": "vectorcompiler-local-latent",
                        "model": MODEL_ID,
                    },
                )
            elif self.path == "/v1/models":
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
            try:
                req = self._read_json_body()
            except Exception as exc:
                self._send_json(HTTPStatus.BAD_REQUEST, {"ok": False, "error": str(exc)})
                return

            if self.path == "/v1/latent/compile":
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

            if self.path == "/v1/chat/completions":
                try:
                    prompt = _extract_last_user_prompt(req.get("messages"))
                    decompile_lang = str(req.get("decompile", "rust"))
                    with lock:
                        res = runtime.compile_from_prompt(
                            prompt,
                            param_types=req.get("param_types"),
                            result_type=req.get("result_type"),
                            typed_cases=req.get("typed_cases"),
                            effort=str(req.get("effort", "fast")),
                            budget_ms=int(req.get("budget_ms", 3000)),
                            decompile=decompile_lang,
                            emit_component=bool(req.get("emit_component", False)),
                            verify_component=bool(req.get("verify_component", False)),
                            slice_params=req.get("slice_params"),
                        )
                except (ManifoldError, ValueError) as exc:
                    self._send_json(HTTPStatus.BAD_REQUEST, {"ok": False, "error": str(exc)})
                    return

                rendered = (
                    f"// VectorCompiler Direct Latent Wasm ({res['wasm_bytes']}B, "
                    f"sha256={res['ir_sha256'][:16]}, link={res['link_strategy']}, code_tokens=0)\n"
                    + (res.get("decompile") or "")
                )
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

            self._send_json(HTTPStatus.NOT_FOUND, {"error": f"unknown path: {self.path}"})

    return ThreadingHTTPServer((host, port), _Handler)


def main() -> None:
    parser = argparse.ArgumentParser(description="VectorCompiler Local-LLM Latent HTTP Server")
    parser.add_argument("--model-dir", required=True, help="Local 4-bit MLX Qwen model directory")
    parser.add_argument(
        "--decoder-weights", default=None, help="Override DirectLatentWasmDecoder path"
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

    backend = MlxQwenResidualBackend(args.model_dir)
    with LocalLatentRuntime(
        backend,
        decoder_weights=args.decoder_weights,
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
