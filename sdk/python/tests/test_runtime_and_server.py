"""Offline deterministic tests for `LocalLatentRuntime` and OpenAI-compatible HTTP server."""

from __future__ import annotations

import json
import tempfile
import threading
import unittest
import urllib.error
import urllib.request
from pathlib import Path
from typing import Any

from test_sdk import _write_synthetic_direct_decoder  # type: ignore[import-not-found]
from vectorcompiler import LocalLatentRuntime, create_latent_http_server


class _FakeBackend:
    def __init__(self, hidden: list[list[float]]) -> None:
        self._hidden = hidden
        self.calls: list[str] = []

    def extract_hidden_states(self, prompt: str) -> list[list[float]]:
        self.calls.append(prompt)
        return self._hidden


class RuntimeAndServerTest(unittest.TestCase):
    def test_local_runtime_compile_and_turn2_hook(self) -> None:
        with tempfile.TemporaryDirectory() as tmpd:
            dec_path = Path(tmpd) / "synth_direct.safetensors"
            _write_synthetic_direct_decoder(dec_path, d_in=64)
            hs = [[0.5] * 64, [-0.25] * 64, [0.1] * 64]
            backend = _FakeBackend(hs)

            seen_turn2: list[str] = []

            def _turn2_hook(
                prompt: str,
                _h: Any,
                _res: dict[str, Any],
                _cases: list[dict[str, Any]],
            ) -> Any:
                seen_turn2.append(prompt)
                return hs

            with LocalLatentRuntime(backend, decoder_weights=dec_path, turn2_fn=_turn2_hook) as rt:
                zs = rt.compile_from_prompt(
                    "Return i32 a",
                    param_types=["i32"],
                    result_type="i32",
                    effort="fast",
                    decompile="rust",
                    emit_component=True,
                    verify_component=True,
                )
                self.assertTrue(zs["ok"])
                self.assertEqual(zs["link_strategy"], "direct_latent_zero_shot")
                self.assertEqual(zs["telemetry"]["code_tokens_emitted"], 0)
                self.assertFalse(zs["telemetry"]["turn2_used"])
                self.assertTrue(zs["component"]["ok"])
                self.assertTrue(zs["component"]["component_verified"])
                self.assertIn("fn ", zs["decompile"])

                # Closed-loop solved on Turn-1 does not trigger turn2_fn
                solved = rt.compile_from_prompt(
                    "Add 3 to a",
                    param_types=["i32"],
                    result_type="i32",
                    typed_cases=[
                        {
                            "args": [{"type": "i32", "value": 4}],
                            "expect": {"type": "i32", "value": 7},
                        }
                    ],
                    effort="balanced",
                )
                self.assertTrue(solved["ok"])
                self.assertTrue(solved["solved_cases"])
                self.assertFalse(solved["telemetry"]["turn2_used"])
                self.assertEqual(seen_turn2, [])

                # Deterministic Turn-2 trigger test when Turn-1 reports unsolved public cases
                orig_synth = rt._latent.synth
                call_idx = {"n": 0}

                def _fake_synth(*a: Any, **kw: Any) -> dict[str, Any]:
                    call_idx["n"] += 1
                    if call_idx["n"] == 1:
                        return {"ok": True, "result": {"ok": True, "solved_cases": False}}
                    return orig_synth(*a, **kw)

                rt._latent.synth = _fake_synth  # type: ignore[method-assign]
                try:
                    t2 = rt.compile_from_prompt(
                        "Identity function",
                        param_types=["i32"],
                        result_type="i32",
                        typed_cases=[
                            {
                                "args": [{"type": "i32", "value": 4}],
                                "expect": {"type": "i32", "value": 7},
                            }
                        ],
                        effort="fast",
                    )
                    self.assertTrue(t2["ok"])
                    self.assertTrue(t2["solved_cases"])
                    self.assertTrue(t2["telemetry"]["turn2_used"])
                    self.assertEqual(seen_turn2, ["Identity function"])
                finally:
                    rt._latent.synth = orig_synth  # type: ignore[method-assign]

    def test_openai_compatible_http_server_endpoints(self) -> None:
        with tempfile.TemporaryDirectory() as tmpd:
            dec_path = Path(tmpd) / "synth_direct.safetensors"
            _write_synthetic_direct_decoder(dec_path, d_in=64)
            hs = [[0.5] * 64, [-0.25] * 64, [0.1] * 64]
            backend = _FakeBackend(hs)

            with LocalLatentRuntime(backend, decoder_weights=dec_path) as rt:
                srv = create_latent_http_server(rt, host="127.0.0.1", port=0)
                port = srv.server_address[1]
                thr = threading.Thread(target=srv.serve_forever, daemon=True)
                thr.start()
                try:
                    base = f"http://127.0.0.1:{port}"
                    with urllib.request.urlopen(f"{base}/health", timeout=5) as resp:
                        health = json.loads(resp.read().decode("utf-8"))
                    self.assertTrue(health["ok"])
                    self.assertEqual(health["runtime"], "vectorcompiler-local-latent")

                    with urllib.request.urlopen(f"{base}/v1/models", timeout=5) as resp:
                        models = json.loads(resp.read().decode("utf-8"))
                    self.assertEqual(models["data"][0]["id"], "vectorcompiler/local-latent")

                    compile_req = urllib.request.Request(
                        f"{base}/v1/latent/compile",
                        data=json.dumps(
                            {
                                "prompt": "Return i32 identity",
                                "param_types": ["i32"],
                                "result_type": "i32",
                                "emit_component": True,
                                "verify_component": True,
                            }
                        ).encode("utf-8"),
                        headers={"Content-Type": "application/json"},
                        method="POST",
                    )
                    with urllib.request.urlopen(compile_req, timeout=10) as resp:
                        comp = json.loads(resp.read().decode("utf-8"))
                    self.assertTrue(comp["ok"])
                    self.assertTrue(comp["component"]["component_verified"])

                    chat_req = urllib.request.Request(
                        f"{base}/v1/chat/completions",
                        data=json.dumps(
                            {
                                "model": "vectorcompiler/local-latent",
                                "messages": [{"role": "user", "content": "Return i32 argument"}],
                                "param_types": ["i32"],
                                "result_type": "i32",
                            }
                        ).encode("utf-8"),
                        headers={"Content-Type": "application/json"},
                        method="POST",
                    )
                    with urllib.request.urlopen(chat_req, timeout=10) as resp:
                        chat = json.loads(resp.read().decode("utf-8"))
                    self.assertEqual(chat["object"], "chat.completion")
                    self.assertEqual(chat["usage"]["completion_tokens"], 0)
                    self.assertTrue(chat["vectorcompiler"]["ok"])
                    self.assertIn("code_tokens=0", chat["choices"][0]["message"]["content"])

                    bad_req = urllib.request.Request(
                        f"{base}/v1/latent/compile",
                        data=json.dumps({"prompt": ""}).encode("utf-8"),
                        headers={"Content-Type": "application/json"},
                        method="POST",
                    )
                    with self.assertRaises(urllib.error.HTTPError) as ctx:
                        urllib.request.urlopen(bad_req, timeout=5)
                    self.assertEqual(ctx.exception.code, 400)
                finally:
                    srv.shutdown()
                    srv.server_close()
                    thr.join(timeout=2)


if __name__ == "__main__":
    unittest.main()
