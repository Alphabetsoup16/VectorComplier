#!/usr/bin/env python3
"""Compile `#![no_std]` Rust typed kernels to `.wasm`, lift exports via `manifold`, and save `lifted_kernels.json`."""

from __future__ import annotations

import argparse
import json
import os
import struct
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
    # i32_core (30)
    ("clear_lowest_set_bit", "i32_core"),
    ("isolate_lowest_set_bit", "i32_core"),
    ("set_lowest_zero_bit", "i32_core"),
    ("isolate_lowest_zero_bit", "i32_core"),
    ("is_pow2_nonzero", "i32_core"),
    ("parity_xor_fold_4", "i32_core"),
    ("saturated_clamp_0_16", "i32_core"),
    ("wrapping_abs_i32", "i32_core"),
    ("signum_i32", "i32_core"),
    ("branchless_min_i32", "i32_core"),
    ("branchless_max_i32", "i32_core"),
    ("abs_diff_i32", "i32_core"),
    ("overflow_free_avg_i32", "i32_core"),
    ("overflow_free_ceil_avg_i32", "i32_core"),
    ("byte_mask_low", "i32_core"),
    ("masked_blend_i32", "i32_core"),
    ("min_max_span_i32", "i32_core"),
    ("unsigned_saturating_sub_i32", "i32_core"),
    ("turn_off_rightmost_ones", "i32_core"),
    ("smear_rightmost_one", "i32_core"),
    ("branchless_clamp_symmetric", "i32_core"),
    ("median3_i32", "i32_core"),
    ("hash_mix_32", "i32_core"),
    ("fnv_step_32", "i32_core"),
    ("pack_u16_pair", "i32_core"),
    ("unpack_hi_u16", "i32_core"),
    ("sign_extend_8", "i32_core"),
    ("midpoint_round_down_i32", "i32_core"),
    ("xor_swap_polarity", "i32_core"),
    ("nibble_mask_blend", "i32_core"),
    # typed_i64 (25)
    ("mix_add_xor_i64", "typed_i64"),
    ("wrapping_diff_sq_i64", "typed_i64"),
    ("clear_lsb_i64", "typed_i64"),
    ("isolate_lsb_i64", "typed_i64"),
    ("abs_i64", "typed_i64"),
    ("min_i64", "typed_i64"),
    ("max_i64", "typed_i64"),
    ("avg_no_overflow_i64", "typed_i64"),
    ("clamp_nonneg_i64", "typed_i64"),
    ("xor_shift_mix_i64", "typed_i64"),
    ("select_positive_sum_i64", "typed_i64"),
    ("widen_sum_i32_to_i64", "typed_i64"),
    ("widen_mul_i32_to_i64", "typed_i64"),
    ("high_low_xor_wrap", "typed_i64"),
    ("fold_i64_to_i32_sign", "typed_i64"),
    ("splitmix_step_lite", "typed_i64"),
    ("xorshift64_step", "typed_i64"),
    ("widen_sub_i32_to_i64", "typed_i64"),
    ("widen_diff_sq_i32_to_i64", "typed_i64"),
    ("sat_clamp_i64", "typed_i64"),
    ("branchless_abs_diff_i64", "typed_i64"),
    ("low32_high32_sum", "typed_i64"),
    ("unsigned_min_i64", "typed_i64"),
    ("mix_mul_shift_i64", "typed_i64"),
    ("pack_two_i32_to_i64", "typed_i64"),
    # typed_f32 (24)
    ("f32_relu", "typed_f32"),
    ("f32_abs_val", "typed_f32"),
    ("f32_neg_abs", "typed_f32"),
    ("f32_clamp_unit", "typed_f32"),
    ("f32_clamp_sym", "typed_f32"),
    ("f32_soft_clip_abs", "typed_f32"),
    ("f32_diff_sq", "typed_f32"),
    ("f32_blend_half_bias", "typed_f32"),
    ("f32_min_val", "typed_f32"),
    ("f32_max_val", "typed_f32"),
    ("f32_abs_diff", "typed_f32"),
    ("f32_norm_ratio", "typed_f32"),
    ("f32_sum_sq", "typed_f32"),
    ("f32_from_i32_bias", "typed_f32"),
    ("f32_trunc_to_i32", "typed_f32"),
    ("f32_lerp", "typed_f32"),
    ("f32_step", "typed_f32"),
    ("f32_hard_clip", "typed_f32"),
    ("f32_leaky_relu", "typed_f32"),
    ("f32_sq_norm2", "typed_f32"),
    ("f32_manh_dist2", "typed_f32"),
    ("f32_bias_scale", "typed_f32"),
    ("f32_hinge_loss", "typed_f32"),
    ("f32_smooth_quad", "typed_f32"),
    # loop_i32 (12)
    ("loop_count_sum_i32", "loop_i32"),
    ("loop_tri_sum_i32", "loop_i32"),
    ("loop_xor_stride_i32", "loop_i32"),
    ("loop_shift_accum_i32", "loop_i32"),
    ("loop_double_add_i32", "loop_i32"),
    ("loop_sub_decay_i32", "loop_i32"),
    ("loop_pow2_iter", "loop_i32"),
    ("loop_fib_step", "loop_i32"),
    ("loop_popcnt_nibble", "loop_i32"),
    ("loop_horner_step", "loop_i32"),
    ("loop_saturating_dec", "loop_i32"),
    ("loop_parity_iter", "loop_i32"),
    # memory (18: i32 + f32)
    ("mem_swap_sum_2", "memory_i32"),
    ("mem_dot2_i32", "memory_i32"),
    ("mem_load_add_store", "memory_i32"),
    ("mem_xor_acc_2", "memory_i32"),
    ("mem_prefix2_i32", "memory_i32"),
    ("mem_select_lane_i32", "memory_i32"),
    ("mem_sum3_i32", "memory_i32"),
    ("mem_max2_i32", "memory_i32"),
    ("mem_min2_i32", "memory_i32"),
    ("mem_axpy_i32", "memory_i32"),
    ("mem_f32_load_add", "memory_i32"),
    ("mem_f32_bias_store", "memory_i32"),
    ("mem_f32_dot2", "memory_i32"),
    ("mem_f32_abs_diff", "memory_i32"),
    ("mem_f32_scale_accum", "memory_i32"),
    ("mem_f32_sum3", "memory_i32"),
    ("mem_f32_max2", "memory_i32"),
    ("mem_f32_ema_step", "memory_i32"),
]

# Interleaved non-monotonic probes so cases 0..6 always mix a < b, a > b, a == b,
# negative, zero, and 32/64-bit overflow boundaries.
PROBE_I32 = [-13, 16, 4, 0, 2_000_000_000, -5, 1, 8, -42, 42, 137, 2]
PROBE_I64 = [-1024, 65536, 42, 0, 1_000_000_000_000, -7, 1, 7, -10_000_000_000, 255, 1024, 2]
PROBE_F32 = [-3.5, 6.0, 1.0, 0.0, 10.0, -0.25, 0.5, 1.5, -4.0, 3.5, 8.0, 0.25]
SLOT_PERM: tuple[tuple[int, ...], ...] = (
    (0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11),
    (7, 9, 2, 11, 10, 0, 8, 4, 6, 1, 5, 3),
    (5, 3, 8, 0, 11, 6, 1, 10, 2, 7, 4, 9),
)


def _build_probe_inputs(param_types: list[str], has_memory: bool) -> list[list[dict[str, Any]]]:
    cases: list[list[dict[str, Any]]] = []
    for i in range(12):
        row: list[dict[str, Any]] = []
        for slot_i, ty in enumerate(param_types):
            idx = SLOT_PERM[slot_i % 3][i]
            if ty == "i32":
                v = 0 if (has_memory and slot_i == 0) else PROBE_I32[idx]
                row.append({"type": "i32", "value": v})
            elif ty == "i64":
                row.append({"type": "i64", "value": PROBE_I64[idx]})
            elif ty == "f32":
                row.append({"type": "f32", "value": PROBE_F32[idx]})
        cases.append(row)
    return cases


def _initial_mem_hex(param_types: list[str], result_ty: str, variant: int) -> tuple[str, float]:
    is_f32 = result_ty == "f32" or "f32" in param_types
    if is_f32:
        banks = (
            (1.5, -0.5, 2.0, 0.25),
            (-2.0, 3.5, -0.25, 1.0),
            (0.25, 0.25, 4.0, -1.5),
            (6.0, 1.5, -3.5, 0.5),
        )
        head = b"".join(struct.pack("<f", v) for v in banks[variant % len(banks)])
    else:
        banks_i = (
            (2, 3, 5, 7),
            (16, -4, 9, 1),
            (7, 7, -13, 42),
            (100, 12, 3, -8),
        )
        head = b"".join(struct.pack("<i", v) for v in banks_i[variant % len(banks_i)])
    full = head + b"\x00" * 48
    nz_frac = sum(1 for b in full if b != 0) / float(len(full))
    return full.hex(), nz_frac


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Compile, lift, and optionally certify Rust kernels."
    )
    parser.add_argument(
        "--certify-out",
        type=Path,
        default=None,
        help="Optional path to save `manifold superopt --all-exports` certification report JSON.",
    )
    args = parser.parse_args()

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

        if args.certify_out is not None:
            cert_proc = subprocess.run(
                [
                    str(manifold_bin),
                    "superopt",
                    "--wasm",
                    str(wasm_path),
                    "--all-exports",
                    "--json",
                ],
                check=True,
                capture_output=True,
                text=True,
            )
            raw_cert = json.loads(cert_proc.stdout)
            cert_data = raw_cert.get("certify_summary", raw_cert)
            cert_data["input_path"] = "benchmarks/typed_kernels/kernels.wasm"
            cert_data["orig_instrs"] = raw_cert.get("orig_instrs")
            cert_data["opt_instrs"] = raw_cert.get("opt_instrs")
            args.certify_out.parent.mkdir(parents=True, exist_ok=True)
            args.certify_out.write_text(json.dumps(cert_data, indent=2) + "\n", encoding="utf-8")
            print(
                f"Certified exports: total={cert_data['total_targets']}, "
                f"certified={cert_data['certified']}, formal_proven={cert_data['formal_proven']}, "
                f"skipped={cert_data['skipped']}, failed={cert_data['failed']}"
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
                    for p_args in probe_args_list:
                        p_args[-1]["value"] = max(0, min(8, abs(int(p_args[-1]["value"]))))

                cases: list[dict[str, Any]] = []
                for idx, targs in enumerate(probe_args_list):
                    mem_hex: str | None = None
                    mem_nz = 0.0
                    if has_mem:
                        mem_hex, mem_nz = _initial_mem_hex(params, result_ty, idx)
                    try:
                        run_res = mc.run(
                            ir=mod,
                            typed_args=targs,
                            memory_hex=mem_hex,
                            export=name,
                        )
                        sc = run_res["result_scalar"]
                        row_case: dict[str, Any] = {"args": targs, "expect": sc}
                        if mem_hex is not None:
                            row_case["memory_hex"] = mem_hex
                            row_case["mem_in_nonzero_frac"] = mem_nz
                        cases.append(row_case)
                    except Exception:
                        continue

                if len(cases) < 6:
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
                    f"lifted {name:28s} ({category:10s}) instrs={sup['orig_instrs']}->{sup['opt_instrs']} cases={len(cases)}"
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
