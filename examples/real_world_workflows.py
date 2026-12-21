#!/usr/bin/env python3
"""Turnkey real-world VectorCompiler SDK workflows (financial, ETL slice, policy ratchet cache).

Runs completely locally in under 1 second with zero cloud keys or model weights required:
  1. Financial fixed-point fee kernel compiled, executed in Wasmtime, and DSSE-certified.
  2. Streaming ASCII uppercase-count ETL kernel operating over linear memory via `encode_slice_memory`.
  3. Policy RBAC micro-kernel cached in `WasmRatchetCache` with mandatory Wasmtime execution on warm hits.
"""

from __future__ import annotations

import json
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT / "sdk" / "python") not in sys.path:
    sys.path.insert(0, str(ROOT / "sdk" / "python"))

from vectorcompiler import (  # noqa: E402
    ManifoldClient,
    WasmRatchetCache,
    compute_ir_sha256,
    encode_slice_memory,
)


def main() -> None:
    with ManifoldClient() as mc, tempfile.TemporaryDirectory() as tmpd:
        # 1. Financial fixed-point bps fee with cap: min(amount * bps / 10000, cap)
        fee_ir = {
            "program_ir_version": 2,
            "export_name": "run",
            "func": {
                "sig": {"params": ["i32", "i32", "i32"], "results": ["i32"]},
                "locals": ["i32"],
                "body": [
                    {"op": "local_get", "index": 0},
                    {"op": "local_get", "index": 1},
                    {"op": "i32_mul"},
                    {"op": "i32_const", "value": 10000},
                    {"op": "i32_div_s"},
                    {"op": "local_set", "index": 3},
                    {"op": "local_get", "index": 3},
                    {"op": "local_get", "index": 2},
                    {"op": "local_get", "index": 3},
                    {"op": "local_get", "index": 2},
                    {"op": "i32_lt_s"},
                    {"op": "select"},
                    {"op": "return"},
                ],
            },
        }
        fee_res = mc.run(ir=fee_ir, args=[250_000, 35, 1_000], fuel=50_000)
        receipt_path = Path(tmpd) / "fee.vcreceipt.json"
        ver = mc.verify(spec_ir=fee_ir, cand_ir=fee_ir, receipt_out=str(receipt_path))
        print(
            "[1/3 Financial] amount=250000, bps=35, cap=1000 -> fee="
            f"{fee_res['result_i32']} (z3_equiv={ver.get('equivalent')}, receipt={receipt_path.is_file()})"
        )

        # 2. Streaming ETL over byte slice in linear memory: count uppercase ASCII ('A'..'Z')
        etl_ir = {
            "program_ir_version": 2,
            "export_name": "run",
            "memory_pages": 1,
            "func": {
                "sig": {"params": ["i32", "i32"], "results": ["i32"]},
                "locals": ["i32", "i32", "i32"],
                "body": [
                    {
                        "op": "loop",
                        "body": [
                            {"op": "local_get", "index": 3},
                            {"op": "local_get", "index": 1},
                            {"op": "i32_lt_s"},
                            {
                                "op": "if_else",
                                "then_body": [
                                    {"op": "local_get", "index": 0},
                                    {"op": "local_get", "index": 3},
                                    {"op": "i32_add"},
                                    {"op": "i32_load8_u", "offset": 0},
                                    {"op": "local_set", "index": 4},
                                    {"op": "local_get", "index": 4},
                                    {"op": "i32_const", "value": 65},
                                    {"op": "i32_ge_u"},
                                    {"op": "local_get", "index": 4},
                                    {"op": "i32_const", "value": 90},
                                    {"op": "i32_le_u"},
                                    {"op": "i32_and"},
                                    {
                                        "op": "if_else",
                                        "then_body": [
                                            {"op": "local_get", "index": 2},
                                            {"op": "i32_const", "value": 1},
                                            {"op": "i32_add"},
                                            {"op": "local_set", "index": 2},
                                        ],
                                        "else_body": [],
                                    },
                                    {"op": "local_get", "index": 3},
                                    {"op": "i32_const", "value": 1},
                                    {"op": "i32_add"},
                                    {"op": "local_set", "index": 3},
                                    {"op": "br", "depth": 1},
                                ],
                                "else_body": [],
                            },
                        ],
                    },
                    {"op": "local_get", "index": 2},
                    {"op": "return"},
                ],
            },
        }
        sample_text = b"HelloWASM-2026!"
        mem_hex, typed_args = encode_slice_memory(list(sample_text), "u8")
        etl_res = mc.run(ir=etl_ir, typed_args=typed_args, memory_hex=mem_hex, fuel=50_000)
        print(
            f"[2/3 ETL Slice] text={sample_text.decode()!r} -> uppercase_count={etl_res['result_i32']}"
        )

        # 3. Policy micro-kernel with WasmRatchetCache (skip decode, always re-execute!)
        rbac_ir = {
            "program_ir_version": 2,
            "export_name": "run",
            "func": {
                "sig": {"params": ["i32", "i32"], "results": ["i32"]},
                "locals": [],
                "body": [
                    {"op": "local_get", "index": 0},
                    {"op": "local_get", "index": 1},
                    {"op": "i32_and"},
                    {"op": "local_get", "index": 1},
                    {"op": "i32_eq"},
                    {"op": "return"},
                ],
            },
        }
        cache = WasmRatchetCache(max_entries=64, require_verified=True)
        p1 = "Check RBAC bitmask allow for user=13 and req=5"
        cache.put(
            p1,
            ir_module=rbac_ir,
            param_types=["i32", "i32"],
            result_type="i32",
            wasm_sha256=compute_ir_sha256(rbac_ir),
            verified=True,
            decode_ms=230.0,
        )
        outcomes = []
        for u_mask, req_mask in ((13, 5), (12, 5), (255, 15)):
            prompt = f"Check RBAC bitmask allow for user={u_mask} and req={req_mask}"
            lkp = cache.lookup(prompt, param_types=["i32", "i32"], result_type="i32")
            assert lkp.hit and lkp.requires_execution and lkp.entry is not None
            assert lkp.entry.ir_module is not None
            res = mc.run(ir=lkp.entry.ir_module, args=[u_mask, req_mask], fuel=50_000)
            outcomes.append({"user": u_mask, "req": req_mask, "allow": bool(res["result_i32"])})
        print("[3/3 Policy Cache]", json.dumps(outcomes))
        print("Ratchet stats:", json.dumps(cache.stats()))


if __name__ == "__main__":
    main()
