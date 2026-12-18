#!/usr/bin/env python3
"""Train DirectLatentWasmDecoder v2 (Compositional + Slices) and 1.5B Turn-2 Feedback (`v5.0.0`).

Stage A:
  Trains `DirectLatentWasmDecoderMLX` on frozen `Qwen2.5-Coder-1.5B-Instruct-4bit` `H_14`
  using leak-free `typed_corpus_v5`, order-contrast/minimal-pair contrast sets, newly compiled
  and lifted `#![no_std]` Rust `wasm32` slice kernels, programmatic byte/i64 slice rows, and
  compositional `call_local`/`call_import` rows. Evaluates E2E across `PromptLatentBench_v1`,
  `OrderSensitivity`, `SliceBench_v1`, and `CompositionalBench_v1`.

Stage B:
  Mines Turn-1 execution rollouts on leak-free train tasks, then co-trains
  `LatentFeedbackProjectorMLX(z_dim=256, d_hid=512, d_out=1536, num_tokens=4)` with
  `DirectLatentWasmDecoderMLX` so Turn-1 execution feedback `(z_obs, z_spec, pass_rate)`
  maps directly into `4 x 1536` soft cross-attention tokens appended after `H_14`.
  Evaluates Turn-1 ZS, Turn-2 Pure-Neural In-Latent (`0` search), and Turn-2 Closed-Loop
  through the compiled `manifold` binary, saving hybrid-F16 checkpoints and parity fixtures.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import random
import re
import shutil
import subprocess
import sys
import tempfile
import time
from pathlib import Path
from typing import Any

import mlx.core as mx
import mlx.nn as nn
import mlx.optimizers as optim
import numpy as np

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT / "mlx") not in sys.path:
    sys.path.insert(0, str(ROOT / "mlx"))
if str(ROOT / "sdk" / "python") not in sys.path:
    sys.path.insert(0, str(ROOT / "sdk" / "python"))

from eval_typed_v1 import _check_hidden_cases, _scalar_matches  # noqa: E402
from model import _flatten_params  # noqa: E402
from quantize_f16 import quantize_file_hybrid_f16  # noqa: E402
from train_contextual_adapter import (  # noqa: E402
    Qwen25CoderExtractor,
    _build_order_contrast_training_rows,
    build_order_sensitivity_suite,
    run_sanity_checks,
)
from train_direct_decoder import (  # noqa: E402
    DEFAULT_15B_DIR,
    DIRECT_MAX_ENC_LEN,
    DIRECT_MAX_SEQ_LEN,
    DirectLatentWasmDecoderMLX,
    _build_slice_and_memory_rows,
    _emit_direct_parity_fixture,
    _load_direct_weights_cpu,
    _pack_decoder_batch,
    _save_direct_checkpoint,
    _train_direct_stage,
)
from train_in_latent_feedback import (  # noqa: E402
    FEEDBACK_D_HID,
    FEEDBACK_NUM_TOKENS,
    FEEDBACK_PROJ_ARCH,
    LatentFeedbackProjectorMLX,
    _encode_obs_spec_batch,
    _evaluate_turn1_feedback,
    _load_cases_index,
)
from train_latent_bridge import _load_exclusion_sets, _load_training_pools  # noqa: E402
from train_latent_channel import (  # noqa: E402
    _build_minimal_pair_contrast_corpus,
    _DualEvalClient,
    _eval_manifold_resampler_e2e,
    _pad_sequence_batch,
    extract_mid_sequences,
)
from train_typed_v2 import (  # noqa: E402
    CAT_TO_SIG,
    CATEGORIES,
    TYPED_BOS_ID,
    TYPED_NAME_TO_ID,
    TYPED_VOCAB_NAMES,
    _ir_body_to_typed_ids,
    load_typed_models,
)
from vc_mlx import Z_DIM, parallel_eval_tasks, save_safetensors, write_clean_json  # noqa: E402
from vectorcompiler import ManifoldClient  # noqa: E402

BASELINE_ZS = 29
BASELINE_ORD = 13
FB_CACHE_DIR = Path.home() / ".cache" / "vectorcompiler" / "models"


def _rust_wasm_slice_source() -> str:
    return r"""#![no_std]
#![no_main]
#[panic_handler]
fn panic(_: &core::panic::PanicInfo) -> ! { loop {} }

#[no_mangle]
pub unsafe extern "C" fn rs_u8_add_const(p: *const u8, k: i32) -> i32 {
    (*p as i32).wrapping_add(k)
}
#[no_mangle]
pub unsafe extern "C" fn rs_u8_sub_arg(p: *const u8, k: i32) -> i32 {
    (*p as i32).wrapping_sub(k)
}
#[no_mangle]
pub unsafe extern "C" fn rs_u8_and_mask(p: *const u8, mask: i32) -> i32 {
    (*p as i32) & mask
}
#[no_mangle]
pub unsafe extern "C" fn rs_u8_or_mask(p: *const u8, mask: i32) -> i32 {
    (*p as i32) | mask
}
#[no_mangle]
pub unsafe extern "C" fn rs_u8_shl_low(p: *const u8, sh: i32) -> i32 {
    (*p as i32).wrapping_shl((sh & 7) as u32)
}
#[no_mangle]
pub unsafe extern "C" fn rs_u8_two_diff(a: *const u8, b: *const u8) -> i32 {
    (*a as i32).wrapping_sub(*b as i32)
}
#[no_mangle]
pub unsafe extern "C" fn rs_u8_two_and(a: *const u8, b: *const u8) -> i32 {
    (*a as i32) & (*b as i32)
}
#[no_mangle]
pub unsafe extern "C" fn rs_u8_store_xor_const(p: *mut u8, m: i32) -> i32 {
    let v = (*p ^ (m as u8)) & 0x7f;
    *p = v;
    v as i32
}
#[no_mangle]
pub unsafe extern "C" fn rs_u8_store_and(p: *mut u8, m: i32) -> i32 {
    let v = *p & (m as u8);
    *p = v;
    v as i32
}
#[no_mangle]
pub unsafe extern "C" fn rs_i64_wrap_xor(p: *const i64, x: i32) -> i32 {
    ((*p) as i32) ^ x
}
#[no_mangle]
pub unsafe extern "C" fn rs_i64_load_and(a: *const i64, b: *const i64) -> i64 {
    *a & *b
}
#[no_mangle]
pub unsafe extern "C" fn rs_i64_load_xor(a: *const i64, b: *const i64) -> i64 {
    *a ^ *b
}
#[no_mangle]
pub unsafe extern "C" fn rs_i64_load_sub(a: *const i64, b: *const i64) -> i64 {
    (*a).wrapping_sub(*b)
}
#[no_mangle]
pub unsafe extern "C" fn rs_i64_store_add_arg(p: *mut i64, k: i32) -> i64 {
    let v = (*p).wrapping_add(k as i64);
    *p = v;
    v
}
"""


def _build_lifted_rust_slice_rows(
    manifold_bin: Path,
    forbidden_prompts: set[str],
    forbidden_tokens: set[tuple[str, ...]],
) -> list[dict[str, Any]]:
    prompts_map: dict[str, list[str]] = {
        "rs_u8_add_const": [
            "Read byte at pointer a and add integer b",
            "Load unsigned u8 at address a and compute a[0] + b",
        ],
        "rs_u8_sub_arg": [
            "Load unsigned byte from memory[a] and subtract b",
            "Compute u8 value at ptr a minus b",
        ],
        "rs_u8_and_mask": [
            "Read unsigned byte at a and bitwise AND with mask b",
            "Mask loaded byte at ptr a using b",
        ],
        "rs_u8_or_mask": [
            "Load byte at ptr a and bitwise OR with b",
            "Combine memory byte a[0] with flags b using OR",
        ],
        "rs_u8_shl_low": [
            "Load byte a[0] and shift left by low 3 bits of b",
        ],
        "rs_u8_two_diff": [
            "Subtract unsigned byte at ptr b from unsigned byte at ptr a",
            "Compute a[0] - b[0] for byte pointers a and b",
        ],
        "rs_u8_two_and": [
            "Bitwise AND unsigned byte at ptr a with unsigned byte at ptr b",
        ],
        "rs_u8_store_xor_const": [
            "XOR byte at ptr a with b, mask to 7 bits, store back and return",
        ],
        "rs_u8_store_and": [
            "Mask byte at ptr a in-place with b and return updated byte",
        ],
        "rs_i64_wrap_xor": [
            "Load 64-bit word at ptr a, wrap low 32 bits, XOR with b",
        ],
        "rs_i64_load_and": [
            "Load two 64-bit integers at ptr a and ptr b and bitwise AND",
        ],
        "rs_i64_load_xor": [
            "Load two 64-bit integers at ptr a and ptr b and bitwise XOR",
        ],
        "rs_i64_load_sub": [
            "Load two i64 values at address a and address b and compute a - b",
        ],
        "rs_i64_store_add_arg": [
            "Add signed 32-bit integer b to 64-bit word stored at ptr a and return new i64",
        ],
    }
    rows: list[dict[str, Any]] = []
    if shutil.which("rustc") is None:
        return rows
    try:
        with tempfile.TemporaryDirectory() as tmpd:
            rs_path = Path(tmpd) / "slice_kernels.rs"
            wasm_path = Path(tmpd) / "slice_kernels.wasm"
            rs_path.write_text(_rust_wasm_slice_source(), encoding="utf-8")
            subprocess.run(
                [
                    "rustc",
                    "--target",
                    "wasm32-unknown-unknown",
                    "--crate-type=cdylib",
                    "-O",
                    str(rs_path),
                    "-o",
                    str(wasm_path),
                ],
                check=True,
                capture_output=True,
            )
            with ManifoldClient(binary=manifold_bin) as mc:
                for fn_name, fn_prompts in prompts_map.items():
                    try:
                        sup = mc.superopt(wasm_path=str(wasm_path), export=fn_name, prove=False)
                        mod = sup["module"]
                    except Exception:
                        continue
                    ids: list[int] = []
                    if not _ir_body_to_typed_ids(mod["func"]["body"], ids):
                        continue
                    toks = [TYPED_VOCAB_NAMES[t] for t in ids]
                    if len(toks) > DIRECT_MAX_SEQ_LEN or tuple(toks) in forbidden_tokens:
                        continue
                    for p in fn_prompts:
                        if p.strip().lower() in forbidden_prompts:
                            continue
                        rows.append(
                            {
                                "category": "memory_i32",
                                "sig_id": CAT_TO_SIG["memory_i32"],
                                "prompt": p,
                                "tok_names": toks,
                                "ids": ids,
                            }
                        )
    except Exception as exc:
        print(f"Warning: rustc wasm32 slice lifting skipped ({exc})")
    return rows


def _build_compositional_rows(
    forbidden_prompts: set[str],
    forbidden_tokens: set[tuple[str, ...]],
) -> list[dict[str, Any]]:
    """Curate leak-free multi-function (`call_local` / `call_import`) NL->IR training rows."""
    candidates: list[tuple[str, str, list[str]]] = [
        (
            "i32_core",
            "Apply helper0 to a and add b",
            ["local_get_0", "call_local_0", "local_get_1", "i32_add", "return"],
        ),
        (
            "i32_core",
            "Apply helper0 to a then subtract b",
            ["local_get_0", "call_local_0", "local_get_1", "i32_sub", "return"],
        ),
        (
            "i32_core",
            "Apply helper0 to a and bitwise XOR with b",
            ["local_get_0", "call_local_0", "local_get_1", "i32_xor", "return"],
        ),
        (
            "i32_core",
            "Compute helper0(b) and add a",
            ["local_get_1", "call_local_0", "local_get_0", "i32_add", "return"],
        ),
        (
            "i32_core",
            "Call helper0 on a and helper0 on b then sum results",
            ["local_get_0", "call_local_0", "local_get_1", "call_local_0", "i32_add", "return"],
        ),
        (
            "i32_core",
            "Compute helper0(a) minus helper0(b)",
            ["local_get_0", "call_local_0", "local_get_1", "call_local_0", "i32_sub", "return"],
        ),
        (
            "i32_core",
            "Compute helper0(a) XOR helper0(b)",
            ["local_get_0", "call_local_0", "local_get_1", "call_local_0", "i32_xor", "return"],
        ),
        (
            "i32_core",
            "Call helper0 on (a + b) and multiply by 2",
            [
                "local_get_0",
                "local_get_1",
                "i32_add",
                "call_local_0",
                "i32_const_2",
                "i32_mul",
                "return",
            ],
        ),
        (
            "i32_core",
            "Call helper0 on a, then helper1 on b, and multiply",
            ["local_get_0", "call_local_0", "local_get_1", "call_local_1", "i32_mul", "return"],
        ),
        (
            "i32_core",
            "Pass a and b to binary helper0 and XOR with 1",
            ["local_get_0", "local_get_1", "call_local_0", "i32_const_1", "i32_xor", "return"],
        ),
        (
            "i32_core",
            "Pass (a ^ b) into unary helper0 and return",
            ["local_get_0", "local_get_1", "i32_xor", "call_local_0", "return"],
        ),
        (
            "i32_core",
            "Pass (a & b) into unary helper0 and add a",
            [
                "local_get_0",
                "local_get_1",
                "i32_and",
                "call_local_0",
                "local_get_0",
                "i32_add",
                "return",
            ],
        ),
        (
            "i32_core",
            "Call imported builtin import0 on a and b then add 1",
            ["local_get_0", "local_get_1", "call_import_0", "i32_const_1", "i32_add", "return"],
        ),
        (
            "i32_core",
            "Compute import0(a, b) multiplied by a",
            ["local_get_0", "local_get_1", "call_import_0", "local_get_0", "i32_mul", "return"],
        ),
        (
            "i32_core",
            "Compute import0(a) plus import0(b)",
            ["local_get_0", "call_import_0", "local_get_1", "call_import_0", "i32_add", "return"],
        ),
        (
            "i32_core",
            "Compute import0(a) minus import0(b)",
            ["local_get_0", "call_import_0", "local_get_1", "call_import_0", "i32_sub", "return"],
        ),
        (
            "i32_core",
            "Combine import0(a) and import1(b) with bitwise OR",
            ["local_get_0", "call_import_0", "local_get_1", "call_import_1", "i32_or", "return"],
        ),
        (
            "i32_core",
            "Combine import0(a, b) and import1(b) by addition",
            [
                "local_get_0",
                "local_get_1",
                "call_import_0",
                "local_get_1",
                "call_import_1",
                "i32_add",
                "return",
            ],
        ),
        (
            "i32_core",
            "Compute binary import0(a, b) and subtract import1(a)",
            [
                "local_get_0",
                "local_get_1",
                "call_import_0",
                "local_get_0",
                "call_import_1",
                "i32_sub",
                "return",
            ],
        ),
        (
            "typed_i64",
            "Call helper0 on i64 a and add i64 b",
            ["local_get_0", "call_local_0", "local_get_1", "i64_add", "return"],
        ),
        (
            "typed_i64",
            "Call helper0 on i64 a and XOR with i64 b",
            ["local_get_0", "call_local_0", "local_get_1", "i64_xor", "return"],
        ),
        (
            "typed_f32",
            "Call helper0 on float a and add float b",
            ["local_get_0", "call_local_0", "local_get_1", "f32_add", "return"],
        ),
        (
            "typed_f32",
            "Call helper0 on float a and multiply by float b",
            ["local_get_0", "call_local_0", "local_get_1", "f32_mul", "return"],
        ),
        (
            "memory_i32",
            "Load unsigned byte at a, apply helper0, and add b",
            ["local_get_0", "i32_load8_u_0", "call_local_0", "local_get_1", "i32_add", "return"],
        ),
        (
            "memory_i32",
            "Load byte at ptr a and call binary helper0 with mask b",
            ["local_get_0", "i32_load8_u_0", "local_get_1", "call_local_0", "return"],
        ),
    ]
    rows: list[dict[str, Any]] = []
    for cat, prompt, toks in candidates:
        if prompt.strip().lower() in forbidden_prompts:
            continue
        if tuple(toks) in forbidden_tokens or not all(t in TYPED_NAME_TO_ID for t in toks):
            continue
        rows.append(
            {
                "category": cat,
                "sig_id": CAT_TO_SIG[cat],
                "prompt": prompt,
                "tok_names": toks,
                "ids": [TYPED_NAME_TO_ID[t] for t in toks],
            }
        )
    return rows


def _slice_bench_prompts(slice_suite: dict[str, Any]) -> list[tuple[dict[str, Any], str]]:
    """Deterministic zero-shot NL prompts for `SliceBench_v1` tasks (never seen during training)."""
    desc: dict[str, str] = {
        "slice_01_byte_load_unsigned_highbit": "Zero-extend unsigned byte read from linear memory at offset a and return u8 as i32",
        "slice_02_byte_load_add_offset": "Read unsigned byte from slice at pointer a and sum with offset b",
        "slice_03_byte_xor_mask": "XOR unsigned byte at pointer a with byte mask b",
        "slice_04_byte_pair_sum": "Sum the two unsigned bytes stored at pointers a and b",
        "slice_05_byte_store_in_place": "Write low 8 bits of b into memory at ptr a then read byte back",
        "slice_06_byte_xor_mutate_in_place": "In-place XOR unsigned byte at ptr a with mask b and return updated value",
        "slice_07_byte_increment_in_place": "Increment unsigned byte at ptr a in-place by 1 and return new byte",
        "slice_08_byte_copy_elem": "Copy unsigned byte from address b into address a and return copied byte",
        "slice_09_i64_load_direct": "Load 64-bit signed integer directly from pointer a",
        "slice_10_i64_load_wrap_low32": "Read 64-bit value at ptr a, truncate to low 32 bits, and add b",
        "slice_11_i64_buffer_pair_sum": "Load 64-bit integers at addresses a and b and add them",
        "slice_12_i64_store_extended_in_place": "Sign-extend 32-bit value b to 64-bit, store at ptr a, then return i64",
        "slice_13_i64_increment_in_place": "Increment 64-bit integer at ptr a in-place by 1 and return stored i64",
        "slice_14_compositional_byte_helper_xor": "Read byte at ptr a and transform via local helper0 with argument b",
        "slice_15_wit_list_u8_byte_slice": "Read first byte from list<u8> at ptr a and add delta b",
        "slice_16_wit_list_s64_word_slice": "Read first 64-bit word from list<s64> at ptr a",
    }
    return [(t, desc.get(t["id"], t["id"].replace("_", " "))) for t in slice_suite["tasks"]]


def _comp_bench_prompts(comp_suite: dict[str, Any]) -> list[tuple[dict[str, Any], str]]:
    """Deterministic zero-shot NL prompts for `CompositionalBench_v1` (zero token/digest leak)."""
    desc: dict[str, str] = {
        "comp_local_01": "Call local helper0 on first i32 x and add second i32 y",
        "comp_local_02": "Apply local helper0 to i32 x and i32 y independently, then add both results",
        "comp_local_03": "Subtract i32 y from x and apply local helper0 to the difference",
        "comp_local_04": "Call local helper0(x, y) and local helper1(x, y), then return helper0(x, y) - helper1(x, y)",
        "comp_local_05": "Apply local helper0 to x and y separately, then sum the two i32 outputs",
        "comp_local_06": "Call local helper0 on x and subtract y from the result",
        "comp_local_07": "Add two 64-bit signed integers x and y, then pass their sum into local helper0",
        "comp_local_08": "Pass i64 arguments x and y to local helper0, then add x to that result",
        "comp_local_09": "Apply f32 local helper0 to float x and float y separately, then add them",
        "comp_local_10": "Apply f32 local helper0 to float x and float y separately, then subtract second from first",
        "comp_imp_01": "Call imported std.math::gcd on i32 arguments x and y",
        "comp_imp_02": "Compute std.math::gcd(x, y) via import and add x",
        "comp_imp_03": "Call imported std.math::lcm on i32 arguments x and y",
        "comp_imp_04": "Call imported std.math::isqrt on integer x and return floor square root",
        "comp_imp_05": "Bitwise XOR i32 x with y and count set bits via imported std.bits::popcnt",
        "comp_imp_06": "Count set bits in x and in y with imported std.bits::popcnt and sum the counts",
        "comp_imp_07": "Bitwise AND x with y and count leading zero bits via imported std.bits::clz",
        "comp_imp_08": "Bitwise OR x with y and count trailing zero bits via imported std.bits::ctz",
        "comp_imp_09": "Compute std.math::gcd(x, y) via import0 and pass result to std.bits::popcnt via import1",
        "comp_imp_10": "Byte-swap x with imported std.bits::bswap32 and bitwise XOR with y",
    }
    return [
        (t, desc.get(str(t["id"]), str(t["id"]).replace("_", " "))) for t in comp_suite["tasks"]
    ]


def _eval_slice_and_comp_zero_shot(
    binary: Path,
    decoder_path: Path,
    seq_map: dict[str, np.ndarray],
    slice_pairs: list[tuple[dict[str, Any], str]],
    comp_pairs: list[tuple[dict[str, Any], str]],
    *,
    effort: str = "fast",
) -> dict[str, Any]:
    def _eval_slice(
        dc: _DualEvalClient, _i: int, pair: tuple[dict[str, Any], str]
    ) -> tuple[bool, bool]:
        t, prompt = pair
        try:
            res = dc._latent.synth(
                seq_map[prompt],
                dtype="f16",
                adapter_weights=str(decoder_path),
                param_types=list(t["param_types"]),
                result_type=str(t["result_type"]),
                helpers=list(t["helpers"]) if t.get("helpers") else None,
                memory_pages=t.get("memory_pages"),
                effort=effort,
                budget_ms=1500,
            ).get("result")
        except Exception:
            res = {}
        mod = res.get("module") if isinstance(res, dict) else None
        if not isinstance(mod, dict):
            return False, False
        all_ok = True
        for case in t["typed_cases"]:
            try:
                r = dc._mcp.run(
                    ir=mod,
                    typed_args=case["args"],
                    memory_hex=case.get("memory_hex"),
                    expect_memory_hex=case.get("expect_memory_hex"),
                    read_memory_len=max(8, len(case.get("expect_memory_hex", "")) // 2),
                )
                if not r.get("ok") or not _scalar_matches(r.get("result_scalar"), case["expect"]):
                    all_ok = False
                    break
            except Exception:
                all_ok = False
                break
        return True, all_ok

    def _eval_comp(
        dc: _DualEvalClient, _i: int, pair: tuple[dict[str, Any], str]
    ) -> tuple[bool, bool]:
        t, prompt = pair
        try:
            res = dc._latent.synth(
                seq_map[prompt],
                dtype="f16",
                adapter_weights=str(decoder_path),
                param_types=list(t["param_types"]),
                result_type=str(t["result_type"]),
                helpers=list(t["helpers"]) if t.get("helpers") else None,
                imports=list(t["imports"]) if t.get("imports") else None,
                effort=effort,
                budget_ms=1500,
            ).get("result")
        except Exception:
            res = {}
        mod = res.get("module") if isinstance(res, dict) else None
        if not isinstance(mod, dict):
            return False, False
        try:
            solved = _check_hidden_cases(dc._mcp, mod, list(t["hidden_cases"]))
        except Exception:
            solved = False
        return True, solved

    sl_out = parallel_eval_tasks(
        slice_pairs, _eval_slice, client_factory=lambda: _DualEvalClient(binary), max_workers=6
    )
    cp_out = parallel_eval_tasks(
        comp_pairs, _eval_comp, client_factory=lambda: _DualEvalClient(binary), max_workers=6
    )
    return {
        "slice_total": len(slice_pairs),
        "slice_valid": sum(1 for v, _ in sl_out if v),
        "slice_solved": sum(1 for _, ok in sl_out if ok),
        "comp_total": len(comp_pairs),
        "comp_valid": sum(1 for v, _ in cp_out if v),
        "comp_solved": sum(1 for _, ok in cp_out if ok),
    }


def _save_feedback_proj_checkpoint(
    fb: LatentFeedbackProjectorMLX,
    path: Path,
    *,
    source_model: str,
) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    meta = {
        "arch": FEEDBACK_PROJ_ARCH,
        "z_dim": str(fb.z_dim),
        "d_hid": str(fb.d_hid),
        "d_out": str(fb.d_out),
        "num_tokens": str(fb.num_tokens),
        "source_model": source_model,
    }
    save_safetensors(_flatten_params(fb.parameters()), path, metadata=meta, dtype="f32")
    quantize_file_hybrid_f16(path)


def _load_feedback_proj_cpu(path: Path) -> LatentFeedbackProjectorMLX:
    loaded = mx.load(str(path), return_metadata=True)
    tensors, meta = loaded if isinstance(loaded, tuple) else (loaded, {})
    fb = LatentFeedbackProjectorMLX(
        z_dim=int(meta["z_dim"]),
        d_hid=int(meta["d_hid"]),
        d_out=int(meta["d_out"]),
        num_tokens=int(meta["num_tokens"]),
    )
    fb.load_weights([(k, v.astype(mx.float32)) for k, v in tensors.items()])
    mx.eval(fb.parameters())
    return fb


def _emit_feedback_parity_fixture(
    fb_ckpt: Path,
    out_path: Path,
    *,
    d_out: int,
    source_model: str,
) -> None:
    fb_cpu = _load_feedback_proj_cpu(fb_ckpt)
    rng = np.random.default_rng(5001)
    samples: list[dict[str, Any]] = []
    for label, pr in [
        ("fail_partial_0.25", 0.25),
        ("fail_zero_0.00", 0.0),
        ("pass_anchor_1.00", 1.0),
    ]:
        z_obs = rng.normal(0.0, 0.4, size=(Z_DIM,)).astype(np.float32)
        z_spec = rng.normal(0.0, 0.4, size=(Z_DIM,)).astype(np.float32)
        z_obs_r = [round(float(v), 5) for v in z_obs]
        z_spec_r = [round(float(v), 5) for v in z_spec]
        with mx.stream(mx.cpu):
            toks = fb_cpu(
                mx.array([z_obs_r], dtype=mx.float32),
                mx.array([z_spec_r], dtype=mx.float32),
                mx.array([pr], dtype=mx.float32),
            )[0]
            mx.eval(toks)
        samples.append(
            {
                "label": label,
                "pass_rate": float(pr),
                "z_obs": z_obs_r,
                "z_spec": z_spec_r,
                "tokens": [[round(float(x), 5) for x in row] for row in toks.tolist()],
            }
        )
    payload = {
        "schema_version": 1,
        "arch": FEEDBACK_PROJ_ARCH,
        "source_model": source_model,
        "z_dim": int(fb_cpu.z_dim),
        "d_hid": int(fb_cpu.d_hid),
        "d_out": int(d_out),
        "num_tokens": int(fb_cpu.num_tokens),
        "samples": samples,
    }
    raw = json.dumps(payload, indent=2) + "\n"
    if re.search(r"/(Users|home)/", raw):
        raise ValueError("Refusing to write parity fixture with host path")
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(raw, encoding="utf-8")


def _mine_direct_turn1_rollouts(
    binary: Path,
    dec_path: Path,
    enc: Any,
    pool_rows: list[dict[str, Any]],
    cases_idx: dict[tuple[int, str], tuple[list[dict[str, Any]], list[str], int | None]],
    seq_map: dict[str, np.ndarray],
    *,
    max_rows: int = 1600,
) -> list[dict[str, Any]]:
    rng = random.Random(5010)
    eligible = [
        r
        for r in pool_rows
        if (entry := cases_idx.get((int(r["sig_id"]), str(r.get("digest", ""))))) is not None
        and len(entry[0]) >= 4
    ]
    sampled = rng.sample(eligible, k=min(max_rows, len(eligible)))

    def _mine_one(dc: _DualEvalClient, idx: int, row: dict[str, Any]) -> dict[str, Any] | None:
        entry = cases_idx.get((int(row["sig_id"]), str(row.get("digest", ""))))
        if entry is None:
            return None
        cases, locs, mem_pages = entry
        if len(cases) < 4:
            return None
        ptypes = list(row["param_types"])
        rtype = str(row["result_type"])
        n_pub = 2 if (idx % 2 == 0) else 4
        pub_cases = cases[:n_pub]
        valid, _mod, pass_rate, obs_spec_f, obs_spec_m = _evaluate_turn1_feedback(
            dc,
            h12_f16=seq_map[str(row["prompt"])][-DIRECT_MAX_ENC_LEN:],
            resampler_path=dec_path,
            param_types=ptypes,
            result_type=rtype,
            pub_cases=pub_cases,
            locs=locs or None,
            memory_pages=mem_pages,
            effort="fast",
        )
        return {
            "row": row,
            "pass_rate": float(pass_rate),
            "valid": bool(valid),
            "pair_f": obs_spec_f,
            "pair_m": obs_spec_m,
        }

    raw = parallel_eval_tasks(
        sampled, _mine_one, client_factory=lambda: _DualEvalClient(binary), max_workers=6
    )
    mined = [r for r in raw if r is not None]
    pair_f = np.stack([m["pair_f"] for m in mined], axis=0)
    pair_m = np.stack([m["pair_m"] for m in mined], axis=0)
    sigs = np.asarray([int(m["row"]["sig_id"]) for m in mined], dtype=np.int32)
    z_obs, z_spec = _encode_obs_spec_batch(enc, pair_f, pair_m, sigs)
    for i, m in enumerate(mined):
        m["z_obs"] = z_obs[i]
        m["z_spec"] = z_spec[i]
    fails = [m for m in mined if m["pass_rate"] < 0.999]
    passes = [m for m in mined if m["pass_rate"] >= 0.999]
    keep = fails + passes[: max(200, len(fails) // 2)]
    print(
        f"Mined {len(mined)} Turn-1 direct rollouts (failures={len(fails)}, pass_anchors={len(keep) - len(fails)})"
    )
    return keep


def _train_direct_feedback_stage(
    *,
    dec: DirectLatentWasmDecoderMLX,
    stage_a_dec: DirectLatentWasmDecoderMLX,
    fb_proj: LatentFeedbackProjectorMLX,
    mined_rows: list[dict[str, Any]],
    replay_rows: list[dict[str, Any]],
    val_rows: list[dict[str, Any]],
    seq_map: dict[str, np.ndarray],
    epochs: int = 16,
    batch_size: int = 48,
    lr: float = 3.5e-4,
) -> dict[str, Any]:
    class _PairModel(nn.Module):
        def __init__(self, d: DirectLatentWasmDecoderMLX, f: LatentFeedbackProjectorMLX) -> None:
            super().__init__()
            self.dec = d
            self.fb = f

    pair = _PairModel(dec, fb_proj)
    mx.eval(pair.parameters())
    rng = random.Random(5020)

    steps_per_ep = max(1, (len(mined_rows) * 2) // batch_size)
    total_steps = epochs * steps_per_ep
    warmup_steps = max(1, steps_per_ep)
    sched = optim.join_schedules(
        [
            optim.linear_schedule(lr * 0.1, lr, warmup_steps),
            optim.cosine_decay(lr, max(1, total_steps - warmup_steps), end=lr * 0.05),
        ],
        [warmup_steps],
    )
    opt = optim.AdamW(learning_rate=sched, weight_decay=0.01)

    def _pack_t2_batch(
        sub: list[dict[str, Any]],
    ) -> tuple[
        mx.array, mx.array, mx.array, mx.array, mx.array, mx.array, mx.array, mx.array, mx.array
    ]:
        keep = DIRECT_MAX_ENC_LEN - FEEDBACK_NUM_TOKENS
        seqs = [seq_map[str(m["row"]["prompt"])][-keep:] for m in sub]
        h_pad, kv_mask = _pad_sequence_batch(seqs, bucket=False)
        bsz = len(sub)
        rows = [m["row"] for m in sub]
        raw_len = max(min(len(r["ids"]), DIRECT_MAX_SEQ_LEN) for r in rows)
        seq_len = min(DIRECT_MAX_SEQ_LEN, ((raw_len + 7) // 8) * 8)
        sigs = np.asarray([int(r["sig_id"]) for r in rows], dtype=np.int32)
        inp = np.full((bsz, seq_len), TYPED_BOS_ID, dtype=np.int32)
        tgt = np.zeros((bsz, seq_len), dtype=np.int32)
        tmask = np.zeros((bsz, seq_len), dtype=np.float32)
        for i, r in enumerate(rows):
            ids = [int(t) for t in r["ids"][:seq_len]]
            ln = len(ids)
            tgt[i, :ln] = ids
            tmask[i, :ln] = 1.0
            if ln > 1:
                inp[i, 1:ln] = ids[:-1]
        z_obs = mx.array(np.stack([m["z_obs"] for m in sub], axis=0), dtype=mx.float32)
        z_spec = mx.array(np.stack([m["z_spec"] for m in sub], axis=0), dtype=mx.float32)
        pr = mx.array([m["pass_rate"] for m in sub], dtype=mx.float32)
        return (
            h_pad,
            kv_mask,
            z_obs,
            z_spec,
            pr,
            mx.array(sigs, dtype=mx.int32),
            mx.array(inp, dtype=mx.int32),
            mx.array(tgt, dtype=mx.int32),
            mx.array(tmask, dtype=mx.float32),
        )

    def _masked_ce(logits: mx.array, tgt: mx.array, tmask: mx.array) -> mx.array:
        lp = logits - mx.logsumexp(logits, axis=-1, keepdims=True)
        nll = -mx.take_along_axis(lp, tgt[:, :, None], axis=-1).squeeze(-1)
        smooth = -mx.mean(lp, axis=-1)
        ce = 0.98 * nll + 0.02 * smooth
        return mx.sum(ce * tmask) / mx.maximum(mx.sum(tmask), 1.0)

    def loss_t1(
        m: _PairModel,
        h_seq: mx.array,
        kv_mask: mx.array,
        sigs: mx.array,
        inp: mx.array,
        tgt: mx.array,
        tmask: mx.array,
        ref_logits: mx.array,
    ) -> mx.array:
        logits, sig_logits = m.dec(h_seq, kv_mask, sigs, inp, training=True)
        ce = _masked_ce(logits, tgt, tmask) + 0.25 * nn.losses.cross_entropy(
            sig_logits, sigs, reduction="mean"
        )
        p_ref = mx.softmax(ref_logits, axis=-1)
        lp_cur = logits - mx.logsumexp(logits, axis=-1, keepdims=True)
        lp_ref = ref_logits - mx.logsumexp(ref_logits, axis=-1, keepdims=True)
        kl = mx.sum(p_ref * (lp_ref - lp_cur), axis=-1)
        kl_mean = mx.sum(kl * tmask) / mx.maximum(mx.sum(tmask), 1.0)
        return ce + 0.4 * kl_mean

    def loss_t2(
        m: _PairModel,
        h_trim: mx.array,
        kv_trim: mx.array,
        z_obs: mx.array,
        z_spec: mx.array,
        pr: mx.array,
        sigs: mx.array,
        inp: mx.array,
        tgt: mx.array,
        tmask: mx.array,
    ) -> mx.array:
        fb_toks = m.fb(z_obs, z_spec, pr)
        h_aug = mx.concatenate([h_trim, fb_toks], axis=1)
        m_aug = mx.concatenate([kv_trim, mx.ones((h_trim.shape[0], FEEDBACK_NUM_TOKENS))], axis=1)
        logits, sig_logits = m.dec(h_aug, m_aug, sigs, inp, training=True)
        return _masked_ce(logits, tgt, tmask) + 0.25 * nn.losses.cross_entropy(
            sig_logits, sigs, reduction="mean"
        )

    vg_t1 = nn.value_and_grad(pair, loss_t1)
    vg_t2 = nn.value_and_grad(pair, loss_t2)
    t0 = time.perf_counter()

    for ep in range(1, epochs + 1):
        half_b = max(16, batch_size // 2)
        shuf_m = list(mined_rows)
        rng.shuffle(shuf_m)
        shuf_r = rng.choices(replay_rows, k=max(len(shuf_m), half_b))
        losses: list[float] = []
        for s in range(0, len(shuf_m) - half_b + 1, half_b):
            sub_m = shuf_m[s : s + half_b]
            sub_r = shuf_r[s : s + half_b]
            # Turn-2 step
            ht, km, zo, zs, pr, sg2, i2, t2, tm2 = _pack_t2_batch(sub_m)
            l2, g2 = vg_t2(pair, ht, km, zo, zs, pr, sg2, i2, t2, tm2)
            opt.update(pair, g2)
            mx.eval(pair.parameters(), opt.state, l2)
            # Turn-1 KL-anchored replay step
            h1, k1, sg1, i1, t1, tm1 = _pack_decoder_batch(
                sub_r, seq_map, DIRECT_MAX_ENC_LEN, DIRECT_MAX_SEQ_LEN
            )
            ref_l, _ = stage_a_dec(h1, k1, sg1, i1, training=False)
            ref_l = mx.stop_gradient(ref_l)
            l1, g1 = vg_t1(pair, h1, k1, sg1, i1, t1, tm1, ref_l)
            opt.update(pair, g1)
            mx.eval(pair.parameters(), opt.state, l1)
            losses.append(0.5 * (float(l1.item()) + float(l2.item())))

        if ep in (1, 5, 10, epochs):
            print(
                f"  [stageB_feedback] ep={ep:02d}/{epochs} loss={float(np.mean(losses)):.4f} ({time.perf_counter() - t0:.1f}s)"
            )

    return {"train_seconds": round(time.perf_counter() - t0, 2), "epochs": epochs}


def _eval_turn2_in_latent(
    binary: Path,
    dec_path: Path,
    fb_path: Path | None,
    enc: Any,
    fb_proj: LatentFeedbackProjectorMLX,
    plb_suite: dict[str, Any],
    seq_map: dict[str, np.ndarray],
) -> dict[str, Any]:
    zs_tasks = list(plb_suite["zero_shot_tasks"])
    reports: dict[str, Any] = {}
    keep = DIRECT_MAX_ENC_LEN - FEEDBACK_NUM_TOKENS
    sigs_np = np.asarray([int(t["sig_id"]) for t in zs_tasks], dtype=np.int32)

    for n_probes in (2, 4):

        def _collect_t1(
            dc: _DualEvalClient,
            _i: int,
            t: dict[str, Any],
            _n_probes: int = n_probes,
        ) -> tuple[bool, float, np.ndarray, np.ndarray]:
            prompt = str(t["prompt"])
            h_seq = seq_map[prompt][-DIRECT_MAX_ENC_LEN:]
            ptypes = list(t["param_types"])
            rtype = str(t["result_type"])
            pub = list(t["hidden_cases"])[:_n_probes]
            locs = list(t["locals"]) if t.get("locals") else None
            mpages = t.get("memory_pages")

            t1_valid, t1_mod, pr, obs_f_s, obs_m_s = _evaluate_turn1_feedback(
                dc,
                h12_f16=h_seq,
                resampler_path=dec_path,
                param_types=ptypes,
                result_type=rtype,
                pub_cases=pub,
                locs=locs,
                memory_pages=mpages,
                effort="fast",
            )
            t1_ok = (
                t1_valid
                and isinstance(t1_mod, dict)
                and _check_hidden_cases(dc._mcp, t1_mod, list(t["hidden_cases"]))
            )
            return t1_ok, pr, obs_f_s, obs_m_s

        t1_raw = parallel_eval_tasks(
            zs_tasks, _collect_t1, client_factory=lambda: _DualEvalClient(binary), max_workers=6
        )
        p_feats = np.stack([r[2] for r in t1_raw], axis=0)
        p_masks = np.stack([r[3] for r in t1_raw], axis=0)
        z_obs_all, z_spec_all = _encode_obs_spec_batch(enc, p_feats, p_masks, sigs_np)

        h_t2_list: list[np.ndarray] = []
        with mx.stream(mx.cpu):
            for idx, t in enumerate(zs_tasks):
                h_seq = seq_map[str(t["prompt"])][-DIRECT_MAX_ENC_LEN:]
                fb_toks = fb_proj(
                    mx.array(z_obs_all[idx : idx + 1], dtype=mx.float32),
                    mx.array(z_spec_all[idx : idx + 1], dtype=mx.float32),
                    mx.array([float(t1_raw[idx][1])], dtype=mx.float32),
                )[0]
                mx.eval(fb_toks)
                h_t2 = np.concatenate(
                    [
                        h_seq[-keep:].astype(np.float32),
                        np.asarray(fb_toks.tolist(), dtype=np.float32),
                    ],
                    axis=0,
                ).astype(np.float16)
                h_t2_list.append(h_t2)

        def _eval_t2(
            dc: _DualEvalClient,
            idx: int,
            t: dict[str, Any],
            _n_probes: int = n_probes,
            _t1_raw: list[tuple[bool, float, np.ndarray, np.ndarray]] = t1_raw,
            _h_t2_list: list[np.ndarray] = h_t2_list,
        ) -> tuple[bool, bool, bool, bool]:
            t1_ok = bool(_t1_raw[idx][0])
            if t1_ok:
                return True, True, True, False
            prompt = str(t["prompt"])
            h_seq = seq_map[prompt][-DIRECT_MAX_ENC_LEN:]
            ptypes = list(t["param_types"])
            rtype = str(t["result_type"])
            pub = list(t["hidden_cases"])[:_n_probes]
            locs = list(t["locals"]) if t.get("locals") else None
            mpages = t.get("memory_pages")

            try:
                r2 = dc._latent.synth(
                    _h_t2_list[idx],
                    dtype="f16",
                    adapter_weights=str(dec_path),
                    param_types=ptypes,
                    result_type=rtype,
                    locals=locs,
                    memory_pages=mpages,
                    effort="fast",
                    budget_ms=1500,
                ).get("result")
            except Exception:
                r2 = {}
            t2_mod = r2.get("module") if isinstance(r2, dict) else None
            t2_pure_ok = isinstance(t2_mod, dict) and _check_hidden_cases(
                dc._mcp, t2_mod, list(t["hidden_cases"])
            )

            # Real pure-Rust Turn-2 closed-loop via `MANIFOLD_DIRECT_FEEDBACK` + `typed_cases`
            if fb_path is not None:
                try:
                    rc = dc._latent.synth(
                        h_seq,
                        dtype="f16",
                        adapter_weights=str(dec_path),
                        typed_cases=pub,
                        param_types=ptypes,
                        result_type=rtype,
                        locals=locs,
                        memory_pages=mpages,
                        effort="balanced",
                        budget_ms=2000,
                    ).get("result")
                except Exception:
                    rc = {}
                c_mod = rc.get("module") if isinstance(rc, dict) else None
                t2_closed_ok = isinstance(c_mod, dict) and _check_hidden_cases(
                    dc._mcp, c_mod, list(t["hidden_cases"])
                )
            else:
                t2_closed_ok = False
            return False, t2_pure_ok, t2_closed_ok, t2_pure_ok

        def _mk_client() -> _DualEvalClient:
            if fb_path is not None:
                os.environ["MANIFOLD_DIRECT_FEEDBACK"] = str(fb_path)
            return _DualEvalClient(binary)

        out = parallel_eval_tasks(zs_tasks, _eval_t2, client_factory=_mk_client, max_workers=6)
        reports[f"probes_{n_probes}"] = {
            "turn1_solved": sum(1 for a, _, _, _ in out if a),
            "turn2_pure_neural_solved": sum(1 for _, b, _, _ in out if b),
            "turn2_pure_rate": round(sum(1 for _, b, _, _ in out if b) / len(zs_tasks), 4),
            "turn2_fixed_over_turn1": sum(1 for _, _, _, d in out if d),
            "turn2_closed_loop_solved": sum(1 for _, _, c, _ in out if c),
            "turn2_closed_rate": round(sum(1 for _, _, c, _ in out if c) / len(zs_tasks), 4),
            "code_tokens_emitted": 0,
        }
    return reports


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Train DirectLatentWasmDecoder v2 + Turn-2 feedback"
    )
    parser.add_argument("--model-dir", type=Path, default=DEFAULT_15B_DIR)
    parser.add_argument("--model-name", type=str, default="Qwen2.5-Coder-1.5B-Instruct-4bit")
    parser.add_argument("--binary", type=Path, default=ROOT / "target" / "release" / "manifold")
    parser.add_argument(
        "--corpus-dir", type=Path, default=ROOT / "mlx" / "data" / "typed_corpus_v5"
    )
    parser.add_argument("--cache-dir", type=Path, default=Path("/tmp/vc-cache"))
    parser.add_argument("--epochs-a", type=int, default=10)
    parser.add_argument("--epochs-b", type=int, default=16)
    args = parser.parse_args()

    t_start = time.perf_counter()
    print(f"Loading 4-bit extractor from {args.model_dir} ({args.model_name})...")
    ext = Qwen25CoderExtractor(args.model_dir)
    d_in = int(ext.d_model)
    layer_end = ext.n_layers // 2
    layer_start = max(0, layer_end - 4)
    sanity = run_sanity_checks(ext)
    centered = sanity.get("order_pair_centered_cosine", {})
    if not (
        float(sanity.get("batch_parity_cosine", 0.0)) >= 0.999
        and float(centered.get("layer_12_last", 1.0)) < float(centered.get("layer_0_mean", 0.0))
    ):
        raise RuntimeError(f"Qwen contextual sanity failed: {sanity}")

    enc, _ = load_typed_models(
        ROOT / "models" / "typed_spec_encoder_v1.safetensors",
        ROOT / "models" / "typed_decoder_v2.safetensors",
    )

    plb_suite = json.loads(
        (ROOT / "benchmarks" / "prompt_latent_bench_v1" / "suite.json").read_text(encoding="utf-8")
    )
    order_tasks = build_order_sensitivity_suite()
    slice_suite = json.loads(
        (ROOT / "benchmarks" / "slice_bench_v1" / "suite.json").read_text(encoding="utf-8")
    )
    comp_suite = json.loads(
        (ROOT / "benchmarks" / "compositional_bench_v1" / "suite.json").read_text(encoding="utf-8")
    )

    slice_pairs = _slice_bench_prompts(slice_suite)
    comp_pairs = _comp_bench_prompts(comp_suite)

    forbidden_prompts = (
        {str(t["prompt"]).strip().lower() for t in order_tasks}
        | {
            str(t["prompt"]).strip().lower()
            for k in ("zero_shot_tasks", "disambiguation_tasks")
            for t in plb_suite.get(k, [])
        }
        | {p.strip().lower() for _, p in slice_pairs}
        | {p.strip().lower() for _, p in comp_pairs}
    )
    forbidden_tokens = {tuple(t.get("token_names") or []) for t in slice_suite["tasks"]} | {
        tuple(t.get("ref_tokens") or []) for t in comp_suite["tasks"]
    }
    _, excl_tokens_base, _, _ = _load_exclusion_sets()
    forbidden_tokens |= excl_tokens_base

    corpus_by_cat, comp_by_cat, filtered_leaks = _load_training_pools(
        args.corpus_dir, max_corpus_per_cat=2500
    )
    val_rng = random.Random(5001)
    val_rows: list[dict[str, Any]] = []
    train_corpus: dict[str, list[dict[str, Any]]] = {}
    for c in CATEGORIES:
        items = list(corpus_by_cat.get(c, []))
        val_rng.shuffle(items)
        split_n = min(150, max(10, len(items) // 10))
        val_rows.extend(items[:split_n])
        train_corpus[c] = items[split_n:]

    existing_prompts = {
        str(it["prompt"]).strip().lower() for items in train_corpus.values() for it in items
    }
    order_contrast_rows = _build_order_contrast_training_rows(existing_prompts | forbidden_prompts)
    mp_by_cat, contrast_pairs = _build_minimal_pair_contrast_corpus(
        existing_prompts | forbidden_prompts
    )
    slice_rows = _build_slice_and_memory_rows(existing_prompts | forbidden_prompts)
    rust_slice_rows = _build_lifted_rust_slice_rows(
        args.binary, existing_prompts | forbidden_prompts, forbidden_tokens
    )
    comp_nl_rows = _build_compositional_rows(existing_prompts | forbidden_prompts, forbidden_tokens)

    comp_nl_by_cat: dict[str, list[dict[str, Any]]] = {c: [] for c in CATEGORIES}
    for r in comp_nl_rows:
        comp_nl_by_cat.setdefault(str(r["category"]), []).append(r)

    pair_rows = [r for pair in contrast_pairs for r in pair]
    pair_by_cat: dict[str, list[dict[str, Any]]] = {c: [] for c in CATEGORIES}
    for pr in pair_rows:
        pair_by_cat.setdefault(str(pr["category"]), []).append(pr)

    train_comp: dict[str, list[dict[str, Any]]] = {}
    for c in CATEGORIES:
        extra_mem = (slice_rows * 3 + rust_slice_rows * 3) if c == "memory_i32" else []
        extra_cp = comp_nl_by_cat.get(c, []) * 2
        train_comp[c] = (
            list(comp_by_cat.get(c, []))
            + list(order_contrast_rows.get(c, [])) * 12
            + list(mp_by_cat.get(c, [])) * 2
            + pair_by_cat.get(c, [])
            + extra_mem
            + extra_cp
        )

    all_prompts = sorted(
        {str(x["prompt"]) for lst in train_corpus.values() for x in lst}
        | {str(x["prompt"]) for lst in train_comp.values() for x in lst}
        | {str(x["prompt"]) for x in val_rows}
        | {str(t["prompt"]) for t in plb_suite["zero_shot_tasks"]}
        | {str(t["prompt"]) for t in plb_suite["disambiguation_tasks"]}
        | {str(t["prompt"]) for t in order_tasks}
        | {p for _, p in slice_pairs}
        | {p for _, p in comp_pairs}
    )
    prompt_sig = hashlib.sha256(
        (f"{args.model_dir.name}:{len(all_prompts)}\n" + "\n".join(all_prompts)).encode("utf-8")
    ).hexdigest()[:16]
    seq_cache = args.cache_dir / f"direct_v2_{prompt_sig}_l{layer_start}_{layer_end}_d{d_in}.npz"
    if seq_cache.is_file():
        print(f"Loading cached H_{layer_end} sequences ({len(all_prompts)} prompts)...")
        with np.load(seq_cache) as data:
            h_end_list = [data[f"he_{i}"] for i in range(len(all_prompts))]
    else:
        print(f"Extracting H_{layer_end} sequences for {len(all_prompts)} prompts...")
        _, h_end_list = extract_mid_sequences(
            ext,
            all_prompts,
            batch_size=32,
            max_seq_len=DIRECT_MAX_ENC_LEN,
            layer_start=layer_start,
            layer_end=layer_end,
        )
        seq_cache.parent.mkdir(parents=True, exist_ok=True)
        np.savez(
            seq_cache, **{f"he_{i}": arr.astype(np.float16) for i, arr in enumerate(h_end_list)}
        )
    h_end_map = dict(zip(all_prompts, h_end_list, strict=True))

    print("\n=== Baseline Check: v4.0.0 direct_latent_decoder_v1 (temp=0.35 calibrated) ===")
    v4_path = ROOT / "models" / "direct_latent_decoder_v1.safetensors"
    v4_e2e = _eval_manifold_resampler_e2e(
        args.binary, v4_path, h_end_map, plb_suite=plb_suite, order_tasks=order_tasks
    )
    v4_sc_fast = _eval_slice_and_comp_zero_shot(
        args.binary, v4_path, h_end_map, slice_pairs, comp_pairs, effort="fast"
    )
    print(
        f"v4.0.0 Baseline (temp=0.35): fast ZS={v4_e2e['fast']['zero_shot_solved']}/40 "
        f"Ord={v4_e2e['fast']['order_sensitivity_solved']}/20 Dis={v4_e2e['fast']['disambiguation_solved']}/10 | "
        f"thorough ZS={v4_e2e['thorough']['zero_shot_solved']}/40 Ord={v4_e2e['thorough']['order_sensitivity_solved']}/20 | "
        f"Slice={v4_sc_fast['slice_solved']}/16 Comp={v4_sc_fast['comp_solved']}/20"
    )

    print("\n=== Stage A: DirectLatentWasmDecoder v2 (Compositional + Lifted Rust Slices) ===")
    mx.random.seed(5000)
    dec_a = _load_direct_weights_cpu(v4_path)
    mx.eval(dec_a.parameters())
    s_a_info = _train_direct_stage(
        tag="stageA_v2_comp_slice",
        dec=dec_a,
        lora=None,
        extractor=None,
        train_corpus=train_corpus,
        train_comp=train_comp,
        val_rows=val_rows,
        seq_map=h_end_map,
        epochs=args.epochs_a,
        batch_size=64,
        lr=1.5e-4,
        seed=5001,
    )
    cand_a_path = args.cache_dir / "direct_v2_stageA.safetensors"
    _save_direct_checkpoint(
        dec_a, cand_a_path, source_model=args.model_name, source_layer=f"layer_{layer_end}_seq"
    )
    s_a_e2e = _eval_manifold_resampler_e2e(
        args.binary, cand_a_path, h_end_map, plb_suite=plb_suite, order_tasks=order_tasks
    )
    s_a_sc_fast = _eval_slice_and_comp_zero_shot(
        args.binary, cand_a_path, h_end_map, slice_pairs, comp_pairs, effort="fast"
    )
    s_a_zs_best = max(
        int(s_a_e2e["fast"]["zero_shot_solved"]), int(s_a_e2e["thorough"]["zero_shot_solved"])
    )
    s_a_ord_best = max(
        int(s_a_e2e["fast"]["order_sensitivity_solved"]),
        int(s_a_e2e["thorough"]["order_sensitivity_solved"]),
    )
    print(
        f"Stage A E2E: fast ZS={s_a_e2e['fast']['zero_shot_solved']}/40 Ord={s_a_e2e['fast']['order_sensitivity_solved']}/20 "
        f"| thorough ZS={s_a_e2e['thorough']['zero_shot_solved']}/40 Ord={s_a_e2e['thorough']['order_sensitivity_solved']}/20 "
        f"| Slice={s_a_sc_fast['slice_solved']}/16 Comp={s_a_sc_fast['comp_solved']}/20"
    )

    stage_a_promoted = (s_a_zs_best >= BASELINE_ZS) and (s_a_ord_best >= BASELINE_ORD)
    if stage_a_promoted:
        stage_a_base_path = cand_a_path
    else:
        print(
            f"Stage A gate not met (ZS={s_a_zs_best}<{BASELINE_ZS} or Ord={s_a_ord_best}<{BASELINE_ORD}); continuing Stage B from v4.0.0 weights."
        )
        stage_a_base_path = v4_path

    print("\n=== Stage B: Pure-Rust 1.5B Turn-2 Direct Cross-Attention Feedback ===")
    cases_idx = _load_cases_index(args.corpus_dir)
    mine_pool = [r for lst in train_corpus.values() for r in lst] + [
        r for lst in train_comp.values() for r in lst
    ]
    mined = _mine_direct_turn1_rollouts(
        args.binary, stage_a_base_path, enc, mine_pool, cases_idx, h_end_map, max_rows=1500
    )
    replay_pool = (
        [r for lst in train_corpus.values() for r in lst]
        + slice_rows * 4
        + rust_slice_rows * 4
        + comp_nl_rows * 4
    )

    stage_a_ref = _load_direct_weights_cpu(stage_a_base_path)
    dec_b = _load_direct_weights_cpu(stage_a_base_path)
    mx.random.seed(5020)
    fb_proj = LatentFeedbackProjectorMLX(
        z_dim=Z_DIM, d_hid=FEEDBACK_D_HID, d_out=d_in, num_tokens=FEEDBACK_NUM_TOKENS
    )
    mx.eval(fb_proj.parameters())

    s_b_info = _train_direct_feedback_stage(
        dec=dec_b,
        stage_a_dec=stage_a_ref,
        fb_proj=fb_proj,
        mined_rows=mined,
        replay_rows=replay_pool,
        val_rows=val_rows,
        seq_map=h_end_map,
        epochs=args.epochs_b,
    )
    cand_b_dec_path = args.cache_dir / "direct_v2_stageB_dec.safetensors"
    cand_b_fb_path = args.cache_dir / "direct_v2_stageB_fb.safetensors"
    _save_direct_checkpoint(
        dec_b,
        cand_b_dec_path,
        source_model=args.model_name,
        source_layer=f"layer_{layer_end}_feedback",
    )
    _save_feedback_proj_checkpoint(fb_proj, cand_b_fb_path, source_model=args.model_name)

    s_b_e2e = _eval_manifold_resampler_e2e(
        args.binary, cand_b_dec_path, h_end_map, plb_suite=plb_suite, order_tasks=order_tasks
    )
    s_b_sc_fast = _eval_slice_and_comp_zero_shot(
        args.binary, cand_b_dec_path, h_end_map, slice_pairs, comp_pairs, effort="fast"
    )
    fb_cpu = _load_feedback_proj_cpu(cand_b_fb_path)
    t2_rep = _eval_turn2_in_latent(
        args.binary, cand_b_dec_path, cand_b_fb_path, enc, fb_cpu, plb_suite, h_end_map
    )

    t1_b_zs = max(
        int(s_b_e2e["fast"]["zero_shot_solved"]), int(s_b_e2e["thorough"]["zero_shot_solved"])
    )
    t1_b_ord = max(
        int(s_b_e2e["fast"]["order_sensitivity_solved"]),
        int(s_b_e2e["thorough"]["order_sensitivity_solved"]),
    )
    t2_p2 = int(t2_rep["probes_2"]["turn2_pure_neural_solved"])
    t2_p4 = int(t2_rep["probes_4"]["turn2_pure_neural_solved"])
    t1_p = int(t2_rep["probes_2"]["turn1_solved"])
    stage_b_promoted = (
        (t1_b_zs >= BASELINE_ZS) and (t1_b_ord >= BASELINE_ORD) and (max(t2_p2, t2_p4) > t1_p)
    )

    print(
        f"Stage B E2E: T1 fast ZS={s_b_e2e['fast']['zero_shot_solved']}/40 Ord={s_b_e2e['fast']['order_sensitivity_solved']}/20 "
        f"| T1 thorough ZS={s_b_e2e['thorough']['zero_shot_solved']}/40 Ord={s_b_e2e['thorough']['order_sensitivity_solved']}/20 "
        f"| T2 pure(+2)={t2_p2}/40 T2 pure(+4)={t2_p4}/40 | T2 closed(+4)={t2_rep['probes_4']['turn2_closed_loop_solved']}/40"
    )

    # Also test Turn-2 projector paired with Stage A decoder if Stage B Turn-1 drifted slightly
    fb_only_t2 = None
    if not stage_b_promoted:
        fb_only_t2 = _eval_turn2_in_latent(
            args.binary, stage_a_base_path, cand_b_fb_path, enc, fb_cpu, plb_suite, h_end_map
        )
        print(
            f"Stage B Feedback + Stage A Decoder fallback: T2 pure(+2)={fb_only_t2['probes_2']['turn2_pure_neural_solved']}/40 "
            f"T2 pure(+4)={fb_only_t2['probes_4']['turn2_pure_neural_solved']}/40"
        )

    FB_CACHE_DIR.mkdir(parents=True, exist_ok=True)
    cached_dec = FB_CACHE_DIR / "direct_latent_decoder_v1.safetensors"
    cached_fb = FB_CACHE_DIR / "direct_feedback_proj_v1.safetensors"

    if stage_b_promoted:
        cached_dec.write_bytes(cand_b_dec_path.read_bytes())
        cached_fb.write_bytes(cand_b_fb_path.read_bytes())
        winner_dec_path = cached_dec
        promoted_feedback = True
    elif stage_a_promoted:
        cached_dec.write_bytes(cand_a_path.read_bytes())
        cached_fb.write_bytes(cand_b_fb_path.read_bytes())
        winner_dec_path = cached_dec
        promoted_feedback = True
    else:
        cached_dec.write_bytes(v4_path.read_bytes())
        cached_fb.write_bytes(cand_b_fb_path.read_bytes())
        winner_dec_path = cached_dec
        promoted_feedback = False

    _emit_direct_parity_fixture(
        winner_dec_path,
        ext,
        h_end_map,
        ROOT / "benchmarks" / "fixtures" / "direct_latent_decoder_parity_v1.json",
        lora=None,
        source_model=args.model_name,
        layer_end=layer_end,
    )
    _emit_feedback_parity_fixture(
        cached_fb,
        ROOT / "benchmarks" / "fixtures" / "direct_feedback_proj_parity_v1.json",
        d_out=d_in,
        source_model=args.model_name,
    )

    payload = {
        "schema_version": 1,
        "arch": "direct_v2_and_feedback_v500",
        "source_model": args.model_name,
        "stage_a_promoted": stage_a_promoted,
        "stage_b_promoted": stage_b_promoted,
        "promoted_feedback": promoted_feedback,
        "dataset": {
            "unique_prompts": len(all_prompts),
            "filtered_leaks": filtered_leaks,
            "rust_slice_rows": len(rust_slice_rows),
            "slice_rows": len(slice_rows),
            "comp_nl_rows": len(comp_nl_rows),
            "mined_turn1_rows": len(mined),
        },
        "v4_baseline_temp035": {"e2e": v4_e2e, "slice_comp": v4_sc_fast},
        "stage_a_v2": {**s_a_info, "e2e": s_a_e2e, "slice_comp": s_a_sc_fast},
        "stage_b_feedback": {
            **s_b_info,
            "e2e": s_b_e2e,
            "slice_comp": s_b_sc_fast,
            "turn2": t2_rep,
            "turn2_stage_a_fallback": fb_only_t2,
        },
        "total_seconds": round(time.perf_counter() - t_start, 2),
    }
    res_path = ROOT / "benchmarks" / "results" / "direct_v2_and_feedback_v500_results.json"
    write_clean_json(res_path, payload)
    print(f"\nSaved v5.0.0 results -> {res_path} ({time.perf_counter() - t_start:.1f}s)")


if __name__ == "__main__":
    main()
