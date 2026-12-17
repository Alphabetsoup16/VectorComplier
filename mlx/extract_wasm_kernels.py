#!/usr/bin/env python3
"""Compile `#![no_std]` Rust typed kernels to `.wasm`, lift exports via `manifold`, and save `lifted_kernels.json`."""

from __future__ import annotations

import json
import os
import subprocess
import sys
import tempfile
from pathlib import Path
from typing import Any

from oracle_client import repo_root

ROOT = repo_root()
sys.path.insert(0, str(ROOT / "sdk" / "python"))

from vectorcompiler import ManifoldClient  # noqa: E402

KERNEL_NAMES: list[tuple[str, str]] = [
    ("clear_lowest_set_bit", "i32_core"),
    ("isolate_lowest_set_bit", "i32_core"),
    ("parity_xor_fold_4", "i32_core"),
    ("saturated_clamp_0_16", "i32_core"),
    ("wrapping_abs_i32", "i32_core"),
    ("branchless_min_i32", "i32_core"),
    ("branchless_max_i32", "i32_core"),
    ("overflow_free_avg_i32", "i32_core"),
    ("byte_mask_low", "i32_core"),
    ("mix_add_xor_i64", "typed_i64"),
    ("wrapping_diff_sq_i64", "typed_i64"),
    ("min_i64", "typed_i64"),
    ("widen_sum_i32_to_i64", "typed_i64"),
    ("high_low_xor_wrap", "typed_i64"),
    ("f32_relu", "typed_f32"),
    ("f32_abs_val", "typed_f32"),
    ("f32_clamp_unit", "typed_f32"),
    ("f32_soft_clip_abs", "typed_f32"),
    ("f32_diff_sq", "typed_f32"),
    ("f32_blend_half_bias", "typed_f32"),
    ("loop_count_sum_i32", "loop_i32"),
    ("loop_tri_sum_i32", "loop_i32"),
    ("mem_swap_sum_2", "memory_i32"),
    ("mem_dot2_i32", "memory_i32"),
]

PROBE_I32 = [-13, -1, 0, 1, 2, 4, 8, 16, 42, 137]
PROBE_I64 = [-1024, -7, -1, 0, 1, 2, 7, 42, 1024, 65536]
PROBE_F32 = [-4.0, -1.5, -0.5, 0.0, 0.25, 0.5, 1.0, 1.5, 3.5, 8.0]


def _build_probe_inputs(param_types: list[str], has_memory: bool) -> list[list[dict[str, Any]]]:
    cases: list[list[dict[str, Any]]] = []
    for i in range(10):
        row: list[dict[str, Any]] = []
        for slot_i, ty in enumerate(param_types):
            idx = (i + slot_i * 3) % 10
            if ty == "i32":
                v = 0 if (has_memory and slot_i == 0) else PROBE_I32[idx]
                row.append({"type": "i32", "value": v})
            elif ty == "i64":
                row.append({"type": "i64", "value": PROBE_I64[idx]})
            elif ty == "f32":
                row.append({"type": "f32", "value": PROBE_F32[idx]})
        cases.append(row)
    return cases


def main() -> None:
    kernels_rs = ROOT / "benchmarks" / "typed_kernels" / "kernels.rs"
    out_json = ROOT / "benchmarks" / "typed_kernels" / "lifted_kernels.json"
    manifold_bin = ROOT / "target" / "release" / "manifold"
    if not manifold_bin.is_file():
        manifold_bin = ROOT / "target" / "debug" / "manifold"
    os.environ["MANIFOLD_BIN"] = str(manifold_bin)

    with tempfile.TemporaryDirectory() as tmpd:
        wasm_path = Path(tmpd) / "kernels.wasm"
        subprocess.run(
            [
                "rustc",
                "--target",
                "wasm32-unknown-unknown",
                "--crate-type=cdylib",
                "-O",
                str(kernels_rs),
                "-o",
                str(wasm_path),
            ],
            check=True,
        )

        extracted: list[dict[str, Any]] = []
        with ManifoldClient(binary=manifold_bin) as mc:
            for name, category in KERNEL_NAMES:
                try:
                    sup = mc.superopt(wasm_path=str(wasm_path), export=name, prove=False)
                    mod = sup["module"]
                except Exception as exc:
                    print(f"skip {name}: {exc}")
                    continue

                sig = mod["func"]["sig"]
                params = list(sig["params"])
                result_ty = sig["results"][0]
                has_mem = mod.get("memory_pages") is not None
                probe_args_list = _build_probe_inputs(params, has_mem)
                if category == "loop_i32":
                    # Bound loop iteration argument cleanly to avoid fuel blowup.
                    for args in probe_args_list:
                        args[-1]["value"] = max(0, min(8, abs(int(args[-1]["value"]))))

                cases: list[dict[str, Any]] = []
                mem_hex = "0200000003000000" + "00" * 56 if has_mem else None
                for targs in probe_args_list:
                    try:
                        run_res = mc.run(
                            ir=mod,
                            typed_args=targs,
                            memory_hex=mem_hex,
                            export=name,
                        )
                        sc = run_res["result_scalar"]
                        cases.append({"args": targs, "expect": sc})
                    except Exception:
                        continue

                if len(cases) < 4:
                    print(f"skip {name}: only {len(cases)} valid cases")
                    continue

                extracted.append(
                    {
                        "name": name,
                        "category": category,
                        "param_types": params,
                        "result_type": result_ty,
                        "has_memory": has_mem,
                        "has_locals": bool(mod["func"].get("locals")),
                        "orig_instrs": sup["orig_instrs"],
                        "opt_instrs": sup["opt_instrs"],
                        "cases": cases,
                        "module": mod,
                    }
                )
                print(
                    f"lifted {name:24s} ({category:10s}) instrs={sup['orig_instrs']}->{sup['opt_instrs']} cases={len(cases)}"
                )

    payload = {
        "schema_version": 1,
        "source": "benchmarks/typed_kernels/kernels.rs",
        "count": len(extracted),
        "kernels": extracted,
    }
    out_json.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    print(f"wrote {len(extracted)} lifted kernels -> {out_json}")


if __name__ == "__main__":
    main()
