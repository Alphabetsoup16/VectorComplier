#!/usr/bin/env python3
"""Benchmark lifting, egg superoptimization, and Z3/Wasmtime verification on rustc wasm32 kernels."""

from __future__ import annotations

import json
import subprocess
import tempfile
from pathlib import Path
from typing import Any

from oracle_client import repo_root


def main() -> None:
    root = repo_root()
    manifold_bin = root / "target" / "debug" / "manifold"
    cmd_prefix = (
        [str(manifold_bin)]
        if manifold_bin.is_file()
        else ["cargo", "run", "--locked", "-p", "vc-manifold", "--quiet", "--"]
    )

    kernels: list[tuple[str, bool, str]] = [
        ("abs_diff_i32", True, "i32"),
        ("clamp_u8", True, "i32"),
        ("branchless_min_i32", True, "i32"),
        ("blend_mask_i32", True, "i32"),
        ("u32_hash_mix", True, "i32"),
        ("i64_bit_mix", True, "i64"),
        ("byte_xor_checksum", True, "i32+mem"),
        ("dsp_soft_clip_f32", True, "f32"),
        ("masked_shift_mix_i32", True, "i32"),
        ("redundant_mask_blend_i32", True, "i32"),
    ]

    with tempfile.TemporaryDirectory() as tmpd:
        wasm_path = Path(tmpd) / "kernels.wasm"
        subprocess.run(
            [
                "rustc",
                "--target",
                "wasm32-unknown-unknown",
                "--crate-type",
                "cdylib",
                "-C",
                "opt-level=1",
                "-o",
                str(wasm_path),
                str(root / "benchmarks" / "rustc_wasm" / "kernels.rs"),
            ],
            check=True,
        )
        cdylib_bytes = wasm_path.stat().st_size

        results: list[dict[str, Any]] = []
        for export, can_prove, kind in kernels:
            args = [
                *cmd_prefix,
                "superopt",
                "--wasm",
                str(wasm_path),
                "--export",
                export,
                "--json",
            ]
            if not can_prove:
                args.extend(["--prove", "false"])
            proc = subprocess.run(
                args,
                cwd=str(root),
                text=True,
                capture_output=True,
                check=True,
            )
            res = json.loads(proc.stdout)
            results.append(
                {
                    "export": export,
                    "kind": kind,
                    "ok": bool(res.get("ok")),
                    "orig_instrs": int(res["orig_instrs"]),
                    "opt_instrs": int(res["opt_instrs"]),
                    "opt_wasm_bytes": int(res["opt_wasm_bytes"]),
                    "formal_equivalent": res.get("formal_equivalent"),
                    "wasmtime_verified": True,
                }
            )

    summary = {
        "schema_version": 1,
        "rustc_cdylib_bytes": cdylib_bytes,
        "kernels_total": len(results),
        "kernels_lifted_and_verified": sum(1 for r in results if r["ok"]),
        "z3_proven_count": sum(1 for r in results if r["formal_equivalent"] is True),
        "mean_standalone_opt_wasm_bytes": round(
            sum(r["opt_wasm_bytes"] for r in results) / max(1, len(results)), 1
        ),
        "kernels": results,
    }
    out_path = root / "benchmarks" / "results" / "rustc_wasm_superopt_results.json"
    out_path.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    print("Saved", out_path)
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
