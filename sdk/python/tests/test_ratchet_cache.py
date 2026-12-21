"""Unit tests for Wave 5 Pillar #5 (`WasmRatchetCache`) and opt-in `server.py` wiring."""

from __future__ import annotations

import concurrent.futures
import json
import tempfile
import threading
import unittest
import urllib.request
from pathlib import Path
from typing import Any

from vectorcompiler.ratchet_cache import (
    RatchetLookup,
    WasmRatchetCache,
    canonicalize_prompt,
    compute_ir_sha256,
    compute_wasm_sha256,
)
from vectorcompiler.server import create_latent_http_server


class _FakeServerRuntime:
    """Minimal deterministic runtime stub for testing opt-in `server.py` ratchet wiring."""

    def __init__(self) -> None:
        self.backend = type("_B", (), {"native_head_metadata": None})()
        self.compile_calls: list[dict[str, Any]] = []

    def compile_from_prompt(self, prompt: str, **kwargs: Any) -> dict[str, Any]:
        self.compile_calls.append({"prompt": prompt, **kwargs})
        module = {"op": "add", "params": kwargs.get("param_types") or ["i32"]}
        sha = compute_ir_sha256(module)
        typed_cases = kwargs.get("typed_cases")
        n_cases = len(typed_cases) if typed_cases else 0
        return {
            "ok": True,
            "module": module,
            "wasm_bytes": 48,
            "ir_sha256": sha,
            "link_strategy": "direct_latent_zero_shot",
            "solved_cases": True if n_cases else None,
            "cases_passed": n_cases if n_cases else None,
            "cases_total": n_cases if n_cases else None,
            "formal_equivalent": True,
            "decompile": "fn f(a: i32) -> i32 { a }" if kwargs.get("decompile") else None,
            "telemetry": {
                "llm_ms": 14.5,
                "manifold_ms": 2.1,
                "turn2_used": False,
                "code_tokens_emitted": 0,
            },
        }


class RatchetCanonicalizationTest(unittest.TestCase):
    def test_parametric_call_and_binding_separation(self) -> None:
        c1 = canonicalize_prompt("Compute fib(12)", param_types=["i32"], result_type="i32")
        c2 = canonicalize_prompt("Compute fib(30)", param_types=["i32"], result_type="i32")
        self.assertTrue(c1.parameterized)
        self.assertFalse(c1.ambiguous)
        self.assertEqual(c1.canonical_template, "compute fib(<ARG_0>)")
        self.assertEqual(c1.canonical_template, c2.canonical_template)
        self.assertEqual(c1.cache_key, c2.cache_key)
        self.assertEqual(c1.extracted_args, (12,))
        self.assertEqual(c2.extracted_args, (30,))

        b1 = canonicalize_prompt(
            "Compute gcd for x = 48, y = 18",
            param_types=["i32", "i32"],
            result_type="i32",
        )
        b2 = canonicalize_prompt(
            "Compute gcd for x = 100, y = 75",
            param_types=["i32", "i32"],
            result_type="i32",
        )
        self.assertTrue(b1.parameterized)
        self.assertEqual(b1.cache_key, b2.cache_key)
        self.assertEqual(b1.extracted_args, (48, 18))
        self.assertEqual(b2.extracted_args, (100, 75))

        lst1 = canonicalize_prompt("Compute sum of [1, 2, 3, 4]", has_memory=True)
        lst2 = canonicalize_prompt("Compute sum of [10, 20, -5]", has_memory=True)
        self.assertTrue(lst1.parameterized)
        self.assertEqual(lst1.cache_key, lst2.cache_key)
        self.assertEqual(lst1.extracted_args, ([1, 2, 3, 4],))
        self.assertEqual(lst2.extracted_args, ([10, 20, -5],))

    def test_signature_fields_partition_cache_keys(self) -> None:
        base = canonicalize_prompt(
            "Compute fib(12)",
            sig_id=1,
            param_types=["i32"],
            result_type="i32",
            has_memory=False,
            locals=["i32"],
        )
        diff_sig_id = canonicalize_prompt(
            "Compute fib(12)",
            sig_id=2,
            param_types=["i32"],
            result_type="i32",
            has_memory=False,
            locals=["i32"],
        )
        diff_param = canonicalize_prompt(
            "Compute fib(12)",
            sig_id=1,
            param_types=["i64"],
            result_type="i32",
            has_memory=False,
            locals=["i32"],
        )
        diff_res = canonicalize_prompt(
            "Compute fib(12)",
            sig_id=1,
            param_types=["i32"],
            result_type="i64",
            has_memory=False,
            locals=["i32"],
        )
        diff_mem = canonicalize_prompt(
            "Compute fib(12)",
            sig_id=1,
            param_types=["i32"],
            result_type="i32",
            has_memory=True,
            locals=["i32"],
        )
        diff_locals = canonicalize_prompt(
            "Compute fib(12)",
            sig_id=1,
            param_types=["i32"],
            result_type="i32",
            has_memory=False,
            locals=["i32", "i32"],
        )
        keys = {
            base.cache_key,
            diff_sig_id.cache_key,
            diff_param.cache_key,
            diff_res.cache_key,
            diff_mem.cache_key,
            diff_locals.cache_key,
        }
        self.assertEqual(len(keys), 6)

    def test_ambiguous_prompts_conservatively_skip_canonicalization(self) -> None:
        # Bare algorithmic constants MUST NOT collide.
        add3 = canonicalize_prompt("Return a + 3", param_types=["i32"], result_type="i32")
        add5 = canonicalize_prompt("Return a + 5", param_types=["i32"], result_type="i32")
        self.assertTrue(add3.ambiguous)
        self.assertFalse(add3.parameterized)
        self.assertEqual(add3.extracted_args, ())
        self.assertNotEqual(add3.cache_key, add5.cache_key)

        # Hex magic literal
        hex_p = canonicalize_prompt("Hash x with 0x5f3759df")
        self.assertTrue(hex_p.ambiguous)
        self.assertEqual(hex_p.reason, "ambiguous_radix_literal")

        # Unbalanced delimiters
        unbal = canonicalize_prompt("Compute fib(12")
        self.assertTrue(unbal.ambiguous)
        self.assertEqual(unbal.reason, "ambiguous_unbalanced_delimiters")

        # Duplicate variable bindings
        dup = canonicalize_prompt("Compute f for x = 1 and x = 2")
        self.assertTrue(dup.ambiguous)
        self.assertEqual(dup.reason, "ambiguous_duplicate_binding")

        # Multiple call expressions
        multi = canonicalize_prompt("Ensure fib(5) and fib(6) match")
        self.assertTrue(multi.ambiguous)
        self.assertEqual(multi.reason, "ambiguous_multiple_calls")

        # Multiline code block
        code = canonicalize_prompt("Compute:\n```rust\nfn f(x: i32) -> i32 { x + 1 }\n```")
        self.assertTrue(code.ambiguous)
        self.assertEqual(code.reason, "ambiguous_multiline_or_codeblock")

        # Structural constant mixed with call-site binding: constant stays in template!
        m7 = canonicalize_prompt("Compute (x + 3) for x = 10")
        m7_other_arg = canonicalize_prompt("Compute (x + 3) for x = 99")
        m9_other_const = canonicalize_prompt("Compute (x + 5) for x = 99")
        self.assertTrue(m7.parameterized)
        self.assertEqual(m7.cache_key, m7_other_arg.cache_key)
        self.assertNotEqual(m7.cache_key, m9_other_const.cache_key)


class RatchetCacheBehaviorTest(unittest.TestCase):
    def test_hit_never_bypasses_wasmtime_execution_invariant(self) -> None:
        cache = WasmRatchetCache(max_entries=16)
        ir = {"fn": "square", "body": ["local.get 0", "local.get 0", "i32.mul"]}
        wasm = b"\x00asm\x01\x00\x00\x00square"
        cache.put(
            "Compute square(4)",
            ir_module=ir,
            wasm_bytes=wasm,
            param_types=["i32"],
            result_type="i32",
            verified=True,
            decode_ms=12.0,
        )

        executed_calls: list[tuple[str, tuple[Any, ...]]] = []

        def _wasmtime_stub(entry: Any, args: tuple[Any, ...]) -> int:
            executed_calls.append((entry.ir_sha256, args))
            return int(args[0]) * int(args[0])

        lk1, out1 = cache.lookup_and_execute(
            "Compute square(7)",
            executor=_wasmtime_stub,
            param_types=["i32"],
            result_type="i32",
        )
        lk2, out2 = cache.lookup_and_execute(
            "Compute square(11)",
            executor=_wasmtime_stub,
            param_types=["i32"],
            result_type="i32",
        )

        self.assertTrue(lk1.hit)
        self.assertTrue(lk1.skip_neural_decode)
        self.assertTrue(lk1.requires_execution)
        self.assertEqual(lk1.call_args, (7,))
        self.assertEqual(out1, 49)

        self.assertTrue(lk2.hit)
        self.assertEqual(lk2.call_args, (11,))
        self.assertEqual(out2, 121)
        self.assertEqual(len(executed_calls), 2)

        stats = cache.stats()
        self.assertEqual(stats["hits"], 2)
        self.assertEqual(stats["misses"], 0)
        self.assertAlmostEqual(stats["saved_decode_ms"], 24.0, places=3)
        self.assertAlmostEqual(stats["hit_rate"], 1.0, places=6)

        # Invariant guard on RatchetLookup dataclass itself
        with self.assertRaises(ValueError):
            RatchetLookup(
                hit=True,
                cache_key=lk1.cache_key,
                canonical=lk1.canonical,
                entry=lk1.entry,
                call_args=(7,),
                requires_execution=False,
            )

    def test_sha256_tamper_invalidation_on_read(self) -> None:
        cache = WasmRatchetCache(max_entries=16)
        ir = {"op": "add", "arity": 2}
        wasm = b"\x00asm\x01\x00\x00\x00valid"
        entry = cache.put(
            "Compute add(2, 3)",
            ir_module=ir,
            wasm_bytes=wasm,
            param_types=["i32", "i32"],
            result_type="i32",
            verified=True,
        )
        self.assertEqual(entry.ir_sha256, compute_ir_sha256(ir))
        self.assertEqual(entry.wasm_sha256, compute_wasm_sha256(wasm))

        # Tamper with wasm_bytes in memory
        entry.wasm_bytes = b"\x00asm\x01\x00\x00\x00TAMPERED"
        lk = cache.lookup("Compute add(10, 20)", param_types=["i32", "i32"], result_type="i32")
        self.assertFalse(lk.hit)
        self.assertTrue(lk.invalidated)
        self.assertEqual(lk.reason, "wasm_sha256_mismatch")
        self.assertEqual(len(cache), 0)
        self.assertEqual(cache.stats()["invalidations"], 1)

        # Re-insert and tamper with ir_module
        entry2 = cache.put(
            "Compute add(2, 3)",
            ir_module={"op": "add", "arity": 2},
            wasm_bytes=wasm,
            param_types=["i32", "i32"],
            result_type="i32",
            verified=True,
        )
        assert entry2.ir_module is not None
        entry2.ir_module["op"] = "sub"
        lk2 = cache.lookup("Compute add(5, 6)", param_types=["i32", "i32"], result_type="i32")
        self.assertFalse(lk2.hit)
        self.assertTrue(lk2.invalidated)
        self.assertEqual(lk2.reason, "ir_sha256_mismatch")
        self.assertEqual(cache.stats()["invalidations"], 2)

    def test_lru_eviction_and_recency_refresh(self) -> None:
        cache = WasmRatchetCache(max_entries=2)
        cache.put("Compute f1(1)", ir_module={"fn": "f1"})
        cache.put("Compute f2(1)", ir_module={"fn": "f2"})

        # Touch f1 so f2 becomes least recently used
        self.assertTrue(cache.lookup("Compute f1(9)").hit)
        cache.put("Compute f3(1)", ir_module={"fn": "f3"})

        self.assertEqual(len(cache), 2)
        self.assertEqual(cache.stats()["evictions"], 1)
        self.assertTrue(cache.lookup("Compute f1(2)").hit)
        self.assertTrue(cache.lookup("Compute f3(2)").hit)
        self.assertFalse(cache.lookup("Compute f2(2)").hit)

    def test_require_verified_mode(self) -> None:
        strict = WasmRatchetCache(max_entries=8, require_verified=True)
        with self.assertRaises(ValueError):
            strict.put("Compute fib(5)", ir_module={"fn": "fib"}, verified=False)

        strict.put("Compute fib(5)", ir_module={"fn": "fib"}, verified=True)
        self.assertTrue(strict.lookup("Compute fib(9)").hit)

        # Persisted unverified entry loaded into a require_verified=True cache is rejected on lookup
        with tempfile.TemporaryDirectory() as tmpd:
            path = Path(tmpd) / "cache.json"
            permissive = WasmRatchetCache(max_entries=8, require_verified=False)
            permissive.put("Compute fact(4)", ir_module={"fn": "fact"}, verified=False)
            permissive.save(path)

            reloaded = WasmRatchetCache(max_entries=8, require_verified=True, persist_path=path)
            lk = reloaded.lookup("Compute fact(7)")
            self.assertFalse(lk.hit)
            self.assertEqual(lk.reason, "unverified_rejected")

    def test_disk_persistence_roundtrip_and_disk_tamper_detection(self) -> None:
        with tempfile.TemporaryDirectory() as tmpd:
            path = Path(tmpd) / "ratchet.json"
            wasm = b"\x00asm\x01\x00\x00\x00persisted"
            c1 = WasmRatchetCache(max_entries=16, persist_path=path, auto_persist=True)
            c1.put(
                "Compute popcount(42)",
                ir_module={"fn": "popcount"},
                wasm_bytes=wasm,
                param_types=["i32"],
                result_type="i32",
                verified=True,
                decode_ms=9.5,
            )
            self.assertTrue(path.is_file())

            c2 = WasmRatchetCache(max_entries=16, persist_path=path)
            lk = c2.lookup("Compute popcount(1023)", param_types=["i32"], result_type="i32")
            self.assertTrue(lk.hit)
            assert lk.entry is not None
            self.assertEqual(lk.entry.wasm_bytes, wasm)
            self.assertEqual(lk.call_args, (1023,))

            # Tamper with persisted JSON on disk (flip verified flag)
            raw = json.loads(path.read_text(encoding="utf-8"))
            raw["entries"][0]["verified"] = False
            path.write_text(json.dumps(raw), encoding="utf-8")

            c3 = WasmRatchetCache(max_entries=16, persist_path=path)
            tampered = c3.lookup("Compute popcount(99)", param_types=["i32"], result_type="i32")
            self.assertFalse(tampered.hit)
            self.assertTrue(tampered.invalidated)
            self.assertEqual(tampered.reason, "entry_integrity_mismatch")

    def test_thread_safety_under_concurrent_access(self) -> None:
        cache = WasmRatchetCache(max_entries=64)
        for idx in range(20):
            cache.put(
                f"Compute kernel_{idx}(1)",
                ir_module={"kernel": idx},
                wasm_bytes=f"wasm-{idx}".encode(),
                verified=True,
                decode_ms=5.0,
            )

        def _worker(worker_id: int) -> int:
            local_hits = 0
            for step in range(40):
                k = (worker_id + step) % 20
                lk = cache.lookup(f"Compute kernel_{k}({step + 10})")
                if lk.hit:
                    local_hits += 1
                if step % 10 == 0:
                    cache.put(
                        f"Compute extra_{worker_id}_{step}(1)",
                        ir_module={"w": worker_id, "s": step},
                        verified=True,
                    )
            return local_hits

        with concurrent.futures.ThreadPoolExecutor(max_workers=8) as pool:
            results = list(pool.map(_worker, range(8)))
        self.assertGreater(sum(results), 0)
        stats = cache.stats()
        self.assertLessEqual(stats["size"], 64)
        self.assertEqual(stats["invalidations"], 0)


class RatchetServerIntegrationTest(unittest.TestCase):
    def _post_json(self, url: str, body: dict[str, Any]) -> dict[str, Any]:
        req = urllib.request.Request(
            url,
            data=json.dumps(body).encode("utf-8"),
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        with urllib.request.urlopen(req, timeout=5) as resp:
            return json.loads(resp.read().decode("utf-8"))

    def test_server_default_without_ratchet_cache_is_unchanged(self) -> None:
        rt = _FakeServerRuntime()
        srv = create_latent_http_server(rt, host="127.0.0.1", port=0)  # type: ignore[arg-type]
        port = srv.server_address[1]
        thr = threading.Thread(target=srv.serve_forever, daemon=True)
        thr.start()
        try:
            with urllib.request.urlopen(f"http://127.0.0.1:{port}/health", timeout=5) as resp:
                health = json.loads(resp.read().decode("utf-8"))
            self.assertTrue(health["ok"])
            self.assertNotIn("ratchet_cache", health)
        finally:
            srv.shutdown()
            srv.server_close()

    def test_server_opt_in_ratchet_cache_health_and_execution_invariant(self) -> None:
        rt = _FakeServerRuntime()
        cache = WasmRatchetCache(max_entries=32)
        srv = create_latent_http_server(
            rt,  # type: ignore[arg-type]
            host="127.0.0.1",
            port=0,
            ratchet_cache=cache,
        )
        port = srv.server_address[1]
        thr = threading.Thread(target=srv.serve_forever, daemon=True)
        thr.start()
        try:
            base = f"http://127.0.0.1:{port}"
            # 1. Cold compile -> miss, populates cache
            r1 = self._post_json(
                f"{base}/v1/latent/compile",
                {"prompt": "Compute fib(10)", "param_types": ["i32"], "result_type": "i32"},
            )
            self.assertTrue(r1["ok"])
            self.assertFalse(r1["ratchet_cache"]["hit"])
            self.assertEqual(len(rt.compile_calls), 1)

            # 2. Parametric repeat without typed_cases -> hit, skips neural decode
            r2 = self._post_json(
                f"{base}/v1/latent/compile",
                {"prompt": "Compute fib(25)", "param_types": ["i32"], "result_type": "i32"},
            )
            self.assertTrue(r2["ok"])
            self.assertTrue(r2["ratchet_cache"]["hit"])
            self.assertTrue(r2["ratchet_cache"]["skipped_neural_decode"])
            self.assertTrue(r2["ratchet_cache"]["requires_execution"])
            self.assertEqual(r2["ratchet_cache"]["extracted_args"], [25])
            self.assertEqual(len(rt.compile_calls), 1)

            # 3. Parametric repeat WITH incoming typed_cases -> MUST still run runtime/Wasmtime
            r3 = self._post_json(
                f"{base}/v1/latent/compile",
                {
                    "prompt": "Compute fib(30)",
                    "param_types": ["i32"],
                    "result_type": "i32",
                    "typed_cases": [
                        {
                            "args": [{"type": "i32", "value": 30}],
                            "expect": {"type": "i32", "value": 832040},
                        }
                    ],
                },
            )
            self.assertTrue(r3["ok"])
            self.assertTrue(r3["ratchet_cache"]["hit"])
            self.assertFalse(r3["ratchet_cache"]["skipped_neural_decode"])
            self.assertEqual(len(rt.compile_calls), 2)

            # 4. /health exposes live ratchet_cache stats
            with urllib.request.urlopen(f"{base}/health", timeout=5) as resp:
                health = json.loads(resp.read().decode("utf-8"))
            self.assertIn("ratchet_cache", health)
            self.assertEqual(health["ratchet_cache"]["hits"], 2)
            self.assertEqual(health["ratchet_cache"]["misses"], 1)
            self.assertEqual(health["ratchet_cache"]["size"], 1)
        finally:
            srv.shutdown()
            srv.server_close()


if __name__ == "__main__":
    unittest.main()
