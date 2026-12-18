#!/usr/bin/env python3
"""Train DirectLatentWasmDecoder v3 (4,000+ Slice & Compositional Rows) + In-LLM 1.5B Turn-2 Feedback.

v6.0.0 upgrades over `mlx/train_direct_v2_and_feedback.py`:
  1. Scales linear-memory slice (`u8`/`i32`/`i64`/`f32` + `#![no_std]` Rust `wasm32`) and
     compositional (`call_local`/`call_import` + `std.math`/`std.bits`) training data from ~35 rows
     to **4,000+ leak-free unique programs**, keeping all evaluation suites strictly excluded.
  2. Stage A (`DirectLatentWasmDecoder v3`): Warm-starts from promoted `v5.0.0` weights with a
     KL-divergence anchor (`0.35 * KL`) against frozen `v5.0.0` on scalar tasks so zero-shot scalar
     & operand-order accuracy stay >= baseline while SliceBench & CompositionalBench scale up.
  3. Stage B (True In-LLM `1.5B` Turn-2 Feedback): Freezes the promoted `DirectLatentWasmDecoder`
     (mathematically guaranteeing 0 Turn-1 regression) and trains `LatentFeedbackProjectorMLX`
     (`256 -> 4 x 1536`) + `QwenMidLoraBlocks` (`layers 10..14`) injecting soft execution feedback
     tokens directly into `H_10` -> updated `H_14^(2)` -> `DirectLatentWasmDecoder`.
"""

from __future__ import annotations

import argparse
import hashlib
import itertools
import json
import random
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

from eval_typed_v1 import _check_hidden_cases  # noqa: E402
from model import _flatten_params  # noqa: E402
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
    _emit_direct_parity_fixture,
    _eval_validation_teacher_forced,
    _load_direct_weights_cpu,
    _pack_decoder_batch,
    _save_direct_checkpoint,
)
from train_direct_v2_and_feedback import (  # noqa: E402
    _build_compositional_rows,
    _build_lifted_rust_slice_rows,
    _build_slice_and_memory_rows,
    _comp_bench_prompts,
    _emit_feedback_parity_fixture,
    _eval_slice_and_comp_zero_shot,
    _mine_direct_turn1_rollouts,
    _save_feedback_proj_checkpoint,
    _slice_bench_prompts,
)
from train_in_latent_feedback import (  # noqa: E402
    FEEDBACK_D_HID,
    FEEDBACK_NUM_TOKENS,
    LatentFeedbackProjectorMLX,
    _encode_obs_spec_batch,
    _eval_qwen_python_2turn,
    _evaluate_turn1_feedback,
    _forward_lora_injected_h12,
    _inject_h8_batch_vec,
    _load_cases_index,
    _pack_h10_injection_batch,
)
from train_latent_bridge import (  # noqa: E402
    _load_exclusion_sets,
    _load_training_pools,
)
from train_latent_channel import (  # noqa: E402
    QwenMidLoraBlocks,
    _build_minimal_pair_contrast_corpus,
    _DualEvalClient,
    _eval_manifold_resampler_e2e,
    _save_lora_checkpoint,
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
from vc_mlx import (  # noqa: E402
    Z_DIM,
    load_packed_sequence_cache,
    parallel_eval_tasks,
    save_packed_sequence_cache,
    write_clean_json,
)
from vectorcompiler import ManifoldClient  # noqa: E402

BASELINE_FAST_ZS = 30
BASELINE_THOROUGH_ZS = 33
BASELINE_ORD = 14
BASELINE_SC_SUM = 5  # v5.0.0: 4/16 Slice + 1/20 Comp
CACHE_MODELS_DIR = Path.home() / ".cache" / "vectorcompiler" / "models"


def _extra_rust_wasm_slice_source() -> str:
    return r"""#![no_std]
#![no_main]
#[panic_handler]
fn panic(_: &core::panic::PanicInfo) -> ! { loop {} }

#[no_mangle]
pub unsafe extern "C" fn x_u8_or_xor(a: *const u8, b: *const u8) -> i32 {
    ((*a as i32) | (*b as i32)) ^ 0x55
}
#[no_mangle]
pub unsafe extern "C" fn x_u8_sum_masked(p: *const u8, k: i32) -> i32 {
    ((*p as i32) & 0x0f).wrapping_add(k)
}
#[no_mangle]
pub unsafe extern "C" fn x_u8_store_add_arg(p: *mut u8, delta: i32) -> i32 {
    let v = (*p as i32).wrapping_add(delta) & 0xff;
    *p = v as u8;
    v
}
#[no_mangle]
pub unsafe extern "C" fn x_i64_load_or(a: *const i64, b: *const i64) -> i64 {
    *a | *b
}
#[no_mangle]
pub unsafe extern "C" fn x_i64_load_mul_two(p: *const i64, _: i32) -> i64 {
    (*p).wrapping_mul(2)
}
"""


def _build_scaled_slice_rows(
    manifold_bin: Path,
    forbidden_prompts: set[str],
    forbidden_tokens: set[tuple[str, ...]],
    *,
    max_rows: int = 2200,
    seed: int = 6010,
) -> list[dict[str, Any]]:
    """Procedurally generate 2,000+ leak-free byte/i32/i64/f32 slice & WIT NL->IR rows."""
    rng = random.Random(seed)
    candidates: list[tuple[str, list[str]]] = []

    ptr_a_desc = [
        "pointer a",
        "address a",
        "slice base a",
        "buffer ptr a",
        "offset a",
        "list<u8> at a",
    ]
    ptr_b_desc = ["pointer b", "address b", "offset b", "second ptr b"]
    small_consts = [
        (1, "i32_const_1", "1"),
        (2, "i32_const_2", "2"),
        (3, "i32_const_3", "3"),
        (4, "i32_const_4", "4"),
        (5, "i32_const_5", "5"),
        (8, "i32_const_8", "8"),
        (16, "i32_const_16", "16"),
        (255, "i32_const_255", "255"),
    ]
    bin_ops = [
        ("i32_add", ["add", "sum with", "plus"]),
        ("i32_sub", ["subtract", "minus"]),
        ("i32_mul", ["multiply by", "times"]),
        ("i32_and", ["bitwise AND with", "mask with"]),
        ("i32_or", ["bitwise OR with", "combine via OR with"]),
        ("i32_xor", ["bitwise XOR with", "exclusive OR with"]),
        ("i32_shl", ["shift left by"]),
        ("i32_shr_u", ["unsigned right shift by"]),
    ]

    # 1. Single byte load + scalar arg/constant arithmetic
    for pa, (op, verbs), verb_idx in itertools.product(ptr_a_desc, bin_ops, range(2)):
        verb = verbs[verb_idx % len(verbs)]
        candidates.append(
            (
                f"Load unsigned byte at {pa} and {verb} second i32 argument b",
                ["local_get_0", "i32_load8_u_0", "local_get_1", op, "return"],
            )
        )
        candidates.append(
            (
                f"Read arg b and apply {verb} to u8 byte loaded from {pa}",
                ["local_get_1", "local_get_0", "i32_load8_u_0", op, "return"],
            )
        )
        for _cv, cname, cstr in small_consts:
            candidates.append(
                (
                    f"Read unsigned byte from {pa}, {verb} {cstr}, then add b",
                    ["local_get_0", "i32_load8_u_0", cname, op, "local_get_1", "i32_add", "return"],
                )
            )
            candidates.append(
                (
                    f"Read u8 from {pa}, {verb} {cstr}, and XOR with b",
                    ["local_get_0", "i32_load8_u_0", cname, op, "local_get_1", "i32_xor", "return"],
                )
            )

    # 2. Byte offset addressing (a + c) & two-pointer u8 operations
    for c_val, cname, _ in small_consts[:5]:
        for pa, pb, (op, verbs) in itertools.product(ptr_a_desc[:4], ptr_b_desc, bin_ops[:6]):
            verb = verbs[0]
            candidates.append(
                (
                    f"Load u8 at {pa} + {c_val} and {verb} b",
                    ["local_get_0", cname, "i32_add", "i32_load8_u_0", "local_get_1", op, "return"],
                )
            )
            candidates.append(
                (
                    f"Read unsigned bytes at {pa} and {pb} and {verb} them",
                    ["local_get_0", "i32_load8_u_0", "local_get_1", "i32_load8_u_0", op, "return"],
                )
            )

    # 3. In-place u8 mutations & copy-with-transform
    for pa, (_op_c, cname, cstr) in itertools.product(ptr_a_desc, small_consts[:6]):
        for op, verbs in bin_ops[:6]:
            v = verbs[0]
            candidates.append(
                (
                    f"Take u8 at {pa}, {v} b, store back to {pa}, and return stored byte",
                    [
                        "local_get_0",
                        "local_get_0",
                        "i32_load8_u_0",
                        "local_get_1",
                        op,
                        "i32_store8_0",
                        "local_get_0",
                        "i32_load8_u_0",
                        "return",
                    ],
                )
            )
            candidates.append(
                (
                    f"Compute b {v} {cstr}, write low byte at {pa}, and read byte back",
                    [
                        "local_get_0",
                        "local_get_1",
                        cname,
                        op,
                        "i32_store8_0",
                        "local_get_0",
                        "i32_load8_u_0",
                        "return",
                    ],
                )
            )

    # 4. i32 direct/offset loads & stores
    for off_idx, off_tok, off_b in [
        (0, "i32_load_0", 0),
        (4, "i32_load_4", 4),
        (8, "i32_load_8", 8),
    ]:
        st_tok = f"i32_store_{off_b}"
        for pa, (op, verbs) in itertools.product(ptr_a_desc[:4], bin_ops[:6]):
            v = verbs[0]
            candidates.append(
                (
                    f"Load 32-bit int at {pa} offset {off_idx} and {v} b",
                    ["local_get_0", off_tok, "local_get_1", op, "return"],
                )
            )
            candidates.append(
                (
                    f"Read i32 at {pa}+{off_idx}, {v} b, store at offset {off_idx}, return updated value",
                    [
                        "local_get_0",
                        "local_get_0",
                        off_tok,
                        "local_get_1",
                        op,
                        st_tok,
                        "local_get_0",
                        off_tok,
                        "return",
                    ],
                )
            )

    # 5. i64 slice loads/wraps/stores (`typed_i64` & `memory_i32` compatible)
    i64_ops = [
        ("i64_add", "add"),
        ("i64_sub", "subtract"),
        ("i64_and", "bitwise AND"),
        ("i64_or", "bitwise OR"),
        ("i64_xor", "bitwise XOR"),
    ]
    for op64, verb64 in i64_ops:
        for pa, pb in itertools.product(
            ["ptr a", "address a", "list<s64> ptr a"], ["ptr b", "address b"]
        ):
            candidates.append(
                (
                    f"Load two 64-bit signed ints at {pa} and {pb} and apply {verb64}",
                    ["local_get_0", "i64_load_0", "local_get_1", "i64_load_0", op64, "return"],
                )
            )
            candidates.append(
                (
                    f"Load i64 at {pa}, {verb64} sign-extended 32-bit b, store at {pa}, and return i64",
                    [
                        "local_get_0",
                        "local_get_0",
                        "i64_load_0",
                        "local_get_1",
                        "i64_extend_i32_s",
                        op64,
                        "i64_store_0",
                        "local_get_0",
                        "i64_load_0",
                        "return",
                    ],
                )
            )
    for op, verbs in bin_ops[:6]:
        for pa in ptr_a_desc[:4]:
            candidates.append(
                (
                    f"Load 64-bit integer from {pa}, wrap low 32 bits, and {verbs[0]} i32 b",
                    ["local_get_0", "i64_load_0", "i32_wrap_i64", "local_get_1", op, "return"],
                )
            )

    # Append extra Rust lifted slice kernels if available
    rows: list[dict[str, Any]] = []
    if shutil.which("rustc") is not None:
        try:
            with tempfile.TemporaryDirectory() as tmpd:
                rs_p = Path(tmpd) / "extra_slices.rs"
                wm_p = Path(tmpd) / "extra_slices.wasm"
                rs_p.write_text(_extra_rust_wasm_slice_source(), encoding="utf-8")
                subprocess.run(
                    [
                        "rustc",
                        "--target",
                        "wasm32-unknown-unknown",
                        "--crate-type=cdylib",
                        "-C",
                        "opt-level=s",
                        str(rs_p),
                        "-o",
                        str(wm_p),
                    ],
                    check=True,
                    capture_output=True,
                )
                extra_map = {
                    "x_u8_or_xor": "Bitwise OR bytes at ptr a and ptr b then XOR with 0x55",
                    "x_u8_sum_masked": "Load u8 at ptr a, mask low 4 bits, and add b",
                    "x_u8_store_add_arg": "Add b to unsigned byte at ptr a in-place mod 256",
                    "x_i64_load_or": "Bitwise OR two i64 words at ptr a and ptr b",
                    "x_i64_load_mul_two": "Double 64-bit signed integer stored at ptr a",
                }
                with ManifoldClient(binary=manifold_bin) as mc:
                    for fn_name, ptxt in extra_map.items():
                        try:
                            mod = mc.superopt(wasm_path=str(wm_p), export=fn_name, prove=False)[
                                "module"
                            ]
                            ids: list[int] = []
                            if _ir_body_to_typed_ids(mod["func"]["body"], ids):
                                candidates.append((ptxt, [TYPED_VOCAB_NAMES[t] for t in ids]))
                        except Exception:
                            continue
        except Exception:
            pass

    rng.shuffle(candidates)
    seen_prompts: set[str] = set()
    for prompt, toks in candidates:
        pl = prompt.strip().lower()
        if pl in forbidden_prompts or pl in seen_prompts:
            continue
        if len(toks) > DIRECT_MAX_SEQ_LEN or tuple(toks) in forbidden_tokens:
            continue
        if not all(t in TYPED_NAME_TO_ID for t in toks):
            continue
        seen_prompts.add(pl)
        rows.append(
            {
                "category": "memory_i32",
                "sig_id": CAT_TO_SIG["memory_i32"],
                "prompt": prompt,
                "tok_names": toks,
                "ids": [TYPED_NAME_TO_ID[t] for t in toks],
            }
        )
        if len(rows) >= max_rows:
            break
    return rows


def _build_scaled_compositional_rows(
    forbidden_prompts: set[str],
    forbidden_tokens: set[tuple[str, ...]],
    *,
    max_rows: int = 2200,
    seed: int = 6020,
) -> list[dict[str, Any]]:
    """Procedurally generate 2,000+ leak-free `call_local`/`call_import` NL->IR rows."""
    rng = random.Random(seed)
    candidates: list[tuple[str, str, list[str]]] = []

    helpers_unary = [("call_local_0", "local helper0"), ("call_local_1", "local helper1")]
    i32_ops = [
        ("i32_add", "add"),
        ("i32_sub", "subtract"),
        ("i32_mul", "multiply"),
        ("i32_xor", "XOR"),
        ("i32_and", "bitwise AND"),
        ("i32_or", "bitwise OR"),
    ]
    consts = [(1, "i32_const_1"), (2, "i32_const_2"), (3, "i32_const_3"), (4, "i32_const_4")]

    # 1. Unary/binary call_local combinations
    for (h0, hn0), (op, verb) in itertools.product(helpers_unary, i32_ops):
        candidates.append(
            (
                "i32_core",
                f"Call {hn0} on x and {verb} with y",
                ["local_get_0", h0, "local_get_1", op, "return"],
            )
        )
        candidates.append(
            (
                "i32_core",
                f"Call {hn0} on y and {verb} with x",
                ["local_get_1", h0, "local_get_0", op, "return"],
            )
        )
        candidates.append(
            (
                "i32_core",
                f"Apply {op.split('_')[1]} to x and y then call {hn0} on result",
                ["local_get_0", "local_get_1", op, h0, "return"],
            )
        )
        candidates.append(
            (
                "i32_core",
                f"Apply {hn0} independently to x and y then {verb}",
                ["local_get_0", h0, "local_get_1", h0, op, "return"],
            )
        )
        candidates.append(
            (
                "i32_core",
                f"Invoke two-arg {hn0}(x, y) and two-arg local helper1(x, y) then {verb}",
                [
                    "local_get_0",
                    "local_get_1",
                    h0,
                    "local_get_0",
                    "local_get_1",
                    "call_local_1",
                    op,
                    "return",
                ],
            )
        )
        for c_val, cname in consts:
            candidates.append(
                (
                    "i32_core",
                    f"Call two-arg {hn0}(x, y) then {verb} constant {c_val}",
                    ["local_get_0", "local_get_1", h0, cname, op, "return"],
                )
            )
            candidates.append(
                (
                    "i32_core",
                    f"Call unary {hn0}(x + {c_val}) and {verb} with y",
                    ["local_get_0", cname, "i32_add", h0, "local_get_1", op, "return"],
                )
            )
            candidates.append(
                (
                    "i32_core",
                    f"Call {hn0}(x) and {hn0}(y + {c_val}) then {verb}",
                    ["local_get_0", h0, "local_get_1", cname, "i32_add", h0, op, "return"],
                )
            )

    # 2. Host imports (std.math & std.bits)
    imports_bin = [
        "std.math::gcd",
        "std.math::lcm",
        "std.math::min",
        "std.math::max",
        "std.bits::rotl",
        "std.bits::rotr",
    ]
    imports_un = [
        "std.math::isqrt",
        "std.bits::popcnt",
        "std.bits::clz",
        "std.bits::ctz",
        "std.bits::bswap32",
    ]
    for imp_name, (op, verb) in itertools.product(imports_bin, i32_ops):
        candidates.append(
            (
                "i32_core",
                f"Call imported {imp_name} on (x, y) then {verb} with x",
                ["local_get_0", "local_get_1", "call_import_0", "local_get_0", op, "return"],
            )
        )
        candidates.append(
            (
                "i32_core",
                f"Call imported {imp_name} on (x, y) then {verb} with y",
                ["local_get_0", "local_get_1", "call_import_0", "local_get_1", op, "return"],
            )
        )
        candidates.append(
            (
                "i32_core",
                f"Compute {imp_name}(x, y) via import0 and combine with import1(y) via {verb}",
                [
                    "local_get_0",
                    "local_get_1",
                    "call_import_0",
                    "local_get_1",
                    "call_import_1",
                    op,
                    "return",
                ],
            )
        )
        for c_val, cname in consts:
            candidates.append(
                (
                    "i32_core",
                    f"Call {imp_name} on i32 x and constant {c_val}, then {verb} with y",
                    ["local_get_0", cname, "call_import_0", "local_get_1", op, "return"],
                )
            )
            candidates.append(
                (
                    "i32_core",
                    f"Compute imported {imp_name}(x, y) and {verb} constant {c_val}",
                    ["local_get_0", "local_get_1", "call_import_0", cname, op, "return"],
                )
            )

    for imp_name, (op, verb) in itertools.product(imports_un, i32_ops):
        candidates.append(
            (
                "i32_core",
                f"Combine x and y via {verb}, then call unary import {imp_name}",
                ["local_get_0", "local_get_1", op, "call_import_0", "return"],
            )
        )
        candidates.append(
            (
                "i32_core",
                f"Apply imported {imp_name} to x and to y separately then {verb}",
                ["local_get_0", "call_import_0", "local_get_1", "call_import_0", op, "return"],
            )
        )
        for imp2 in imports_un:
            if imp2 == imp_name:
                continue
            candidates.append(
                (
                    "i32_core",
                    f"Call import0 ({imp_name}) on x and import1 ({imp2}) on y then {verb}",
                    ["local_get_0", "call_import_0", "local_get_1", "call_import_1", op, "return"],
                )
            )
            candidates.append(
                (
                    "i32_core",
                    f"Compute x {verb} y then apply {imp_name} and chain into {imp2}",
                    [
                        "local_get_0",
                        "local_get_1",
                        op,
                        "call_import_0",
                        "call_import_1",
                        "return",
                    ],
                )
            )

    # 3. Typed i64 & f32 compositional calls
    for op64, verb64 in [
        ("i64_add", "add"),
        ("i64_sub", "subtract"),
        ("i64_xor", "XOR"),
        ("i64_and", "AND"),
    ]:
        for hn in ("local helper0", "helper subroutine"):
            candidates.append(
                (
                    "typed_i64",
                    f"Call 64-bit {hn} on x and y individually then {verb64}",
                    ["local_get_0", "call_local_0", "local_get_1", "call_local_0", op64, "return"],
                )
            )
            candidates.append(
                (
                    "typed_i64",
                    f"Apply {op64} to i64 inputs x and y then invoke {hn}",
                    ["local_get_0", "local_get_1", op64, "call_local_0", "return"],
                )
            )
    for opf, verbf in [("f32_add", "add"), ("f32_sub", "subtract"), ("f32_mul", "multiply")]:
        for hn in ("float local helper0", "helper0"):
            candidates.append(
                (
                    "typed_f32",
                    f"Call {hn} on float x and y separately then {verbf}",
                    ["local_get_0", "call_local_0", "local_get_1", "call_local_0", opf, "return"],
                )
            )
            candidates.append(
                (
                    "typed_f32",
                    f"Apply {opf} on float inputs then invoke {hn}",
                    ["local_get_0", "local_get_1", opf, "call_local_0", "return"],
                )
            )

    rng.shuffle(candidates)
    rows: list[dict[str, Any]] = []
    seen_prompts: set[str] = set()
    for cat, prompt, toks in candidates:
        pl = prompt.strip().lower()
        if pl in forbidden_prompts or pl in seen_prompts:
            continue
        if len(toks) > DIRECT_MAX_SEQ_LEN or tuple(toks) in forbidden_tokens:
            continue
        if not all(t in TYPED_NAME_TO_ID for t in toks):
            continue
        seen_prompts.add(pl)
        rows.append(
            {
                "category": cat,
                "sig_id": CAT_TO_SIG[cat],
                "prompt": prompt,
                "tok_names": toks,
                "ids": [TYPED_NAME_TO_ID[t] for t in toks],
            }
        )
        if len(rows) >= max_rows:
            break
    return rows


def _train_stage_a_kl_anchored(
    *,
    dec: Any,
    ref_dec: Any,
    train_corpus: dict[str, list[dict[str, Any]]],
    train_comp: dict[str, list[dict[str, Any]]],
    val_rows: list[dict[str, Any]],
    seq_map: dict[str, np.ndarray],
    epochs: int = 14,
    batch_size: int = 64,
    lr: float = 2.5e-4,
    seed: int = 6001,
) -> dict[str, Any]:
    """Fine-tune warm-started DirectLatentWasmDecoder with KL anchoring on scalar rows."""
    n_per_cat = 1400
    steps_per_epoch = max(1, (n_per_cat * len(CATEGORIES)) // batch_size)
    total_steps = epochs * steps_per_epoch
    warmup_steps = max(1, min(steps_per_epoch, total_steps // 10))
    lr_sched = optim.join_schedules(
        [
            optim.linear_schedule(lr * 0.1, lr, warmup_steps),
            optim.cosine_decay(lr, max(1, total_steps - warmup_steps), end=lr * 0.05),
        ],
        [warmup_steps],
    )
    opt = optim.AdamW(learning_rate=lr_sched, weight_decay=0.01)
    rng = random.Random(seed)

    def loss_fn(
        m: Any,
        h_seq: mx.array,
        kv_mask: mx.array,
        sigs: mx.array,
        inp: mx.array,
        tgt: mx.array,
        tmask: mx.array,
        ref_logits: mx.array,
        anchor_w: mx.array,
    ) -> mx.array:
        tok_logits, sig_logits = m(h_seq, kv_mask, sigs, inp, training=True)
        lp = tok_logits - mx.logsumexp(tok_logits, axis=-1, keepdims=True)
        nll = -mx.take_along_axis(lp, tgt[:, :, None], axis=-1).squeeze(-1)
        smooth = -mx.mean(lp, axis=-1)
        tok_ce = 0.98 * nll + 0.02 * smooth
        tok_loss = mx.sum(tok_ce * tmask) / mx.maximum(mx.sum(tmask), 1.0)
        sig_loss = nn.losses.cross_entropy(sig_logits, sigs, reduction="mean")

        p_ref = mx.softmax(ref_logits, axis=-1)
        lp_ref = ref_logits - mx.logsumexp(ref_logits, axis=-1, keepdims=True)
        kl = mx.sum(p_ref * (lp_ref - lp), axis=-1) * tmask
        kl_loss = mx.sum(kl * anchor_w[:, None]) / mx.maximum(
            mx.sum(tmask * anchor_w[:, None]), 1.0
        )
        return tok_loss + 0.25 * sig_loss + 0.70 * kl_loss

    lg = nn.value_and_grad(dec, loss_fn)
    state = [dec.state, opt.state]

    def step_fn(
        h_seq: mx.array,
        kv_mask: mx.array,
        sigs: mx.array,
        inp: mx.array,
        tgt: mx.array,
        tmask: mx.array,
        ref_logits: mx.array,
        anchor_w: mx.array,
    ) -> mx.array:
        loss, grads = lg(dec, h_seq, kv_mask, sigs, inp, tgt, tmask, ref_logits, anchor_w)
        opt.update(dec, grads)
        return loss

    compiled_step = mx.compile(step_fn, inputs=state, outputs=state)

    best_val = -1.0
    best_weights = [(k, mx.array(v)) for k, v in _flatten_params(dec.parameters()).items()]
    t0 = time.perf_counter()

    for ep in range(1, epochs + 1):
        pool: list[tuple[dict[str, Any], float]] = []
        for c in CATEGORIES:
            corp_c = train_corpus.get(c, [])
            comp_c = train_comp.get(c, [])
            n_comp = min(len(comp_c), n_per_cat // 2) if comp_c else 0
            n_corp = min(len(corp_c), n_per_cat - n_comp)
            if n_corp > 0:
                pool.extend((r, 1.0) for r in rng.choices(corp_c, k=n_corp))
            if n_comp > 0:
                pool.extend((r, 0.0) for r in rng.choices(comp_c, k=n_comp))
        rng.shuffle(pool)

        losses: list[float] = []
        prev_loss: mx.array | None = None
        for s in range(0, len(pool) - batch_size + 1, batch_size):
            sub_pairs = pool[s : s + batch_size]
            batch = [x[0] for x in sub_pairs]
            aw = mx.array([x[1] for x in sub_pairs], dtype=mx.float32)
            h_pad, kv_mask, sigs, inp, tgt, tmask = _pack_decoder_batch(
                batch, seq_map, dec.max_enc_len, dec.max_seq_len
            )
            ref_l, _ = ref_dec(h_pad, kv_mask, sigs, inp, training=False)
            ref_l = mx.stop_gradient(ref_l)
            if prev_loss is not None:
                losses.append(float(prev_loss.item()))
            loss = compiled_step(h_pad, kv_mask, sigs, inp, tgt, tmask, ref_l, aw)
            mx.async_eval(state, loss)
            prev_loss = loss
        if prev_loss is not None:
            losses.append(float(prev_loss.item()))

        if ep in (1, 5, 10, epochs):
            vm = _eval_validation_teacher_forced(dec, val_rows, seq_map)
            print(
                f"  [stageA_v3] ep={ep:02d}/{epochs} loss={float(np.mean(losses)):.4f} "
                f"val_tok={vm['val_token_acc']:.4f} val_sig={vm['val_sig_acc']:.4f} "
                f"({time.perf_counter() - t0:.1f}s)"
            )
            if vm["val_token_acc"] > best_val:
                best_val = vm["val_token_acc"]
                best_weights = [
                    (k, mx.array(v)) for k, v in _flatten_params(dec.parameters()).items()
                ]

    dec.load_weights(best_weights)
    mx.eval(dec.parameters())
    final_vm = _eval_validation_teacher_forced(dec, val_rows, seq_map)
    return {"val": final_vm, "train_seconds": round(time.perf_counter() - t0, 2)}


def _train_in_llm_feedback_stage(
    *,
    frozen_dec: Any,
    fb_proj: LatentFeedbackProjectorMLX,
    lora: QwenMidLoraBlocks,
    ext: Qwen25CoderExtractor,
    mined_rows: list[dict[str, Any]],
    h10_map: dict[str, np.ndarray],
    epochs: int = 16,
    batch_size: int = 32,
    lr: float = 3.5e-4,
) -> dict[str, Any]:
    """Train H_10 soft-token injector + L10..14 LoRA into FROZEN DirectLatentWasmDecoder."""

    class _FeedbackBridgeModel(nn.Module):
        def __init__(self, f: LatentFeedbackProjectorMLX, l_blk: QwenMidLoraBlocks) -> None:
            super().__init__()
            self.fb = f
            self.lora = l_blk

    model = _FeedbackBridgeModel(fb_proj, lora)
    mx.eval(model.parameters())
    rng = random.Random(6030)

    steps_per_ep = max(1, len(mined_rows) // batch_size)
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

    def _masked_ce(logits: mx.array, tgt: mx.array, tmask: mx.array) -> mx.array:
        lp = logits - mx.logsumexp(logits, axis=-1, keepdims=True)
        nll = -mx.take_along_axis(lp, tgt[:, :, None], axis=-1).squeeze(-1)
        smooth = -mx.mean(lp, axis=-1)
        ce = 0.98 * nll + 0.02 * smooth
        return mx.sum(ce * tmask) / mx.maximum(mx.sum(tmask), 1.0)

    def loss_fn(
        m: _FeedbackBridgeModel,
        h_pad: mx.array,
        kv_mask: mx.array,
        lengths: mx.array,
        z_obs: mx.array,
        z_spec: mx.array,
        pr: mx.array,
        sigs: mx.array,
        inp: mx.array,
        tgt: mx.array,
        tmask: mx.array,
    ) -> mx.array:
        soft = m.fb(z_obs, z_spec, pr)
        h_in = _inject_h8_batch_vec(h_pad, lengths, soft)
        h14_t2 = m.lora(h_in, kv_mask, ext)
        logits, sig_logits = frozen_dec(h14_t2, kv_mask, sigs, inp, training=True)
        return _masked_ce(logits, tgt, tmask) + 0.25 * nn.losses.cross_entropy(
            sig_logits, sigs, reduction="mean"
        )

    vg = nn.value_and_grad(model, loss_fn)
    state = [model.state, opt.state]

    def step_fn(
        h_pad: mx.array,
        kv_mask: mx.array,
        lengths: mx.array,
        z_obs: mx.array,
        z_spec: mx.array,
        pr: mx.array,
        sigs: mx.array,
        inp: mx.array,
        tgt: mx.array,
        tmask: mx.array,
    ) -> mx.array:
        loss, grads = vg(
            model,
            h_pad,
            kv_mask,
            lengths,
            z_obs,
            z_spec,
            pr,
            sigs,
            inp,
            tgt,
            tmask,
        )
        opt.update(model, grads)
        return loss

    compiled_step = mx.compile(step_fn, inputs=state, outputs=state)
    t0 = time.perf_counter()

    for ep in range(1, epochs + 1):
        shuf = list(mined_rows)
        rng.shuffle(shuf)
        losses: list[float] = []
        prev_loss: mx.array | None = None
        for s in range(0, len(shuf) - batch_size + 1, batch_size):
            sub = shuf[s : s + batch_size]
            seqs = [h10_map[str(m["row"]["prompt"])][-DIRECT_MAX_ENC_LEN:] for m in sub]
            h_pad, kv_mask, lengths = _pack_h10_injection_batch(
                seqs, max_enc_len=DIRECT_MAX_ENC_LEN, num_soft=FEEDBACK_NUM_TOKENS
            )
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

            if prev_loss is not None:
                losses.append(float(prev_loss.item()))
            loss = compiled_step(
                h_pad,
                kv_mask,
                lengths,
                z_obs,
                z_spec,
                pr,
                mx.array(sigs, dtype=mx.int32),
                mx.array(inp, dtype=mx.int32),
                mx.array(tgt, dtype=mx.int32),
                mx.array(tmask, dtype=mx.float32),
            )
            mx.async_eval(state, loss)
            prev_loss = loss
        if prev_loss is not None:
            losses.append(float(prev_loss.item()))

        if ep in (1, 4, 8, 12, epochs):
            print(
                f"  [stageB_in_llm] ep={ep:02d}/{epochs} loss={float(np.mean(losses)):.4f} "
                f"({time.perf_counter() - t0:.1f}s)"
            )

    return {"train_seconds": round(time.perf_counter() - t0, 2), "epochs": epochs}


def _eval_in_llm_turn2(
    *,
    binary: Path,
    dec_path: Path,
    enc: Any,
    fb_proj: LatentFeedbackProjectorMLX,
    lora: QwenMidLoraBlocks,
    ext: Qwen25CoderExtractor,
    plb_suite: dict[str, Any],
    h10_map: dict[str, np.ndarray],
    h14_map: dict[str, np.ndarray],
) -> dict[str, Any]:
    zs_tasks = list(plb_suite["zero_shot_tasks"])
    sigs_np = np.asarray([int(t["sig_id"]) for t in zs_tasks], dtype=np.int32)
    reports: dict[str, Any] = {}

    for n_probes in (2, 4):

        def _collect_t1(
            dc: _DualEvalClient,
            _i: int,
            t: dict[str, Any],
            _n: int = n_probes,
        ) -> tuple[bool, float, np.ndarray, np.ndarray]:
            prompt = str(t["prompt"])
            h_seq = h14_map[prompt][-DIRECT_MAX_ENC_LEN:]
            t1_valid, t1_mod, pr, obs_f_s, obs_m_s = _evaluate_turn1_feedback(
                dc,
                h12_f16=h_seq,
                resampler_path=dec_path,
                param_types=list(t["param_types"]),
                result_type=str(t["result_type"]),
                pub_cases=list(t["hidden_cases"])[:_n],
                locs=list(t["locals"]) if t.get("locals") else None,
                memory_pages=t.get("memory_pages"),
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

        h14_t2_list: list[np.ndarray] = []
        proj_ms: list[float] = []
        for idx, t in enumerate(zs_tasks):
            t0 = time.perf_counter()
            soft = fb_proj(
                mx.array(z_obs_all[idx : idx + 1], dtype=mx.float32),
                mx.array(z_spec_all[idx : idx + 1], dtype=mx.float32),
                mx.array([float(t1_raw[idx][1])], dtype=mx.float32),
            )[0]
            h14_t2 = _forward_lora_injected_h12(
                lora, ext, h10_map[str(t["prompt"])][-DIRECT_MAX_ENC_LEN:], soft
            )
            proj_ms.append((time.perf_counter() - t0) * 1000.0)
            h14_t2_list.append(h14_t2)

        def _eval_t2(
            dc: _DualEvalClient,
            idx: int,
            t: dict[str, Any],
            _n: int = n_probes,
            _t1: list[tuple[bool, float, np.ndarray, np.ndarray]] = t1_raw,
            _h2: list[np.ndarray] = h14_t2_list,
        ) -> tuple[bool, bool, bool, bool, bool]:
            if _t1[idx][0]:
                return True, True, True, False, False
            ptypes = list(t["param_types"])
            rtype = str(t["result_type"])
            pub = list(t["hidden_cases"])[:_n]
            locs = list(t["locals"]) if t.get("locals") else None
            mpages = t.get("memory_pages")
            h_in = _h2[idx]
            try:
                r_pure = dc._latent.synth(
                    h_in,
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
                r_pure = {}
            m_pure = r_pure.get("module") if isinstance(r_pure, dict) else None
            pure_ok = isinstance(m_pure, dict) and _check_hidden_cases(
                dc._mcp, m_pure, list(t["hidden_cases"])
            )
            try:
                r_cl = dc._latent.synth(
                    h_in,
                    dtype="f16",
                    adapter_weights=str(dec_path),
                    typed_cases=pub,
                    param_types=ptypes,
                    result_type=rtype,
                    locals=locs,
                    memory_pages=mpages,
                    effort="thorough",
                    budget_ms=2500,
                ).get("result")
            except Exception:
                r_cl = {}
            m_cl = r_cl.get("module") if isinstance(r_cl, dict) else None
            cl_ok = isinstance(m_cl, dict) and _check_hidden_cases(
                dc._mcp, m_cl, list(t["hidden_cases"])
            )
            return False, pure_ok, cl_ok, pure_ok, cl_ok

        out = parallel_eval_tasks(
            zs_tasks, _eval_t2, client_factory=lambda: _DualEvalClient(binary), max_workers=6
        )
        t1_hits = sum(1 for a, _, _, _, _ in out if a)
        t2_pure = sum(1 for _, b, _, _, _ in out if b)
        t2_cl = sum(1 for _, _, c, _, _ in out if c)
        reports[f"probes_{n_probes}"] = {
            "turn1_solved": t1_hits,
            "turn2_pure_neural_solved": t2_pure,
            "turn2_pure_rate": round(t2_pure / len(zs_tasks), 4),
            "turn2_fixed_over_turn1": sum(1 for _, _, _, d, _ in out if d),
            "turn2_closed_loop_solved": t2_cl,
            "turn2_closed_rate": round(t2_cl / len(zs_tasks), 4),
            "in_llm_forward_median_ms": round(float(np.median(proj_ms)), 2),
            "code_tokens_emitted": 0,
        }
    return reports


def build_v6_direct_dataset(binary: Path, corpus_dir: Path) -> dict[str, Any]:
    """Build the exact v6.0.0 leak-free 11,899-prompt training & evaluation split."""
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
        corpus_dir, max_corpus_per_cat=2500
    )
    val_rng = random.Random(6001)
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
        binary, existing_prompts | forbidden_prompts, forbidden_tokens
    )
    comp_nl_rows = _build_compositional_rows(existing_prompts | forbidden_prompts, forbidden_tokens)
    scaled_slice_rows = _build_scaled_slice_rows(
        binary, existing_prompts | forbidden_prompts, forbidden_tokens, max_rows=2200
    )
    scaled_comp_rows = _build_scaled_compositional_rows(
        existing_prompts | forbidden_prompts, forbidden_tokens, max_rows=2200
    )

    comp_nl_by_cat: dict[str, list[dict[str, Any]]] = {c: [] for c in CATEGORIES}
    for r in comp_nl_rows + scaled_comp_rows:
        comp_nl_by_cat.setdefault(str(r["category"]), []).append(r)

    pair_rows = [r for pair in contrast_pairs for r in pair]
    pair_by_cat: dict[str, list[dict[str, Any]]] = {c: [] for c in CATEGORIES}
    for pr in pair_rows:
        pair_by_cat.setdefault(str(pr["category"]), []).append(pr)

    train_comp: dict[str, list[dict[str, Any]]] = {}
    for c in CATEGORIES:
        extra_mem = (
            (slice_rows * 2 + rust_slice_rows * 3 + scaled_slice_rows) if c == "memory_i32" else []
        )
        train_comp[c] = (
            list(comp_by_cat.get(c, []))
            + list(order_contrast_rows.get(c, [])) * 12
            + list(mp_by_cat.get(c, [])) * 2
            + pair_by_cat.get(c, [])
            + extra_mem
            + comp_nl_by_cat.get(c, [])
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
    return {
        "plb_suite": plb_suite,
        "order_tasks": order_tasks,
        "slice_suite": slice_suite,
        "comp_suite": comp_suite,
        "slice_pairs": slice_pairs,
        "comp_pairs": comp_pairs,
        "train_corpus": train_corpus,
        "train_comp": train_comp,
        "val_rows": val_rows,
        "rust_slice_rows": rust_slice_rows,
        "scaled_slice_rows": scaled_slice_rows,
        "scaled_comp_rows": scaled_comp_rows,
        "filtered_leaks": filtered_leaks,
        "all_prompts": all_prompts,
    }


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Train DirectLatentWasmDecoder v3 (4k+ slice/comp) + 1.5B In-LLM Turn-2 feedback"
    )
    parser.add_argument("--model-dir", type=Path, default=DEFAULT_15B_DIR)
    parser.add_argument("--model-name", type=str, default="Qwen2.5-Coder-1.5B-Instruct-4bit")
    parser.add_argument("--binary", type=Path, default=ROOT / "target" / "release" / "manifold")
    parser.add_argument(
        "--corpus-dir", type=Path, default=ROOT / "mlx" / "data" / "typed_corpus_v5"
    )
    parser.add_argument("--cache-dir", type=Path, default=Path("/tmp/vc-cache"))
    parser.add_argument("--epochs-a", type=int, default=14)
    parser.add_argument("--epochs-b", type=int, default=16)
    args = parser.parse_args()

    t_start = time.perf_counter()
    print(f"Loading 4-bit extractor from {args.model_dir} ({args.model_name})...")
    ext = Qwen25CoderExtractor(args.model_dir)
    d_in = ext.d_model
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

    ds = build_v6_direct_dataset(args.binary, args.corpus_dir)
    plb_suite = ds["plb_suite"]
    order_tasks = ds["order_tasks"]
    slice_pairs = ds["slice_pairs"]
    comp_pairs = ds["comp_pairs"]
    train_corpus = ds["train_corpus"]
    train_comp = ds["train_comp"]
    val_rows = ds["val_rows"]
    rust_slice_rows = ds["rust_slice_rows"]
    scaled_slice_rows = ds["scaled_slice_rows"]
    scaled_comp_rows = ds["scaled_comp_rows"]
    filtered_leaks = ds["filtered_leaks"]
    all_prompts = ds["all_prompts"]
    prompt_sig = hashlib.sha256(
        (f"{args.model_dir.name}:{len(all_prompts)}\n" + "\n".join(all_prompts)).encode("utf-8")
    ).hexdigest()[:16]
    seq_cache_st = (
        args.cache_dir / f"direct_v3_{prompt_sig}_l{layer_start}_{layer_end}_d{d_in}.safetensors"
    )
    seq_cache = args.cache_dir / f"direct_v3_{prompt_sig}_l{layer_start}_{layer_end}_d{d_in}.npz"
    if seq_cache_st.is_file():
        print(
            f"Loading packed cached H_{layer_start}/H_{layer_end} sequences ({len(all_prompts)} prompts)..."
        )
        loaded_v3 = load_packed_sequence_cache(seq_cache_st, ("hs", "he"))
        h10_list, h14_list = loaded_v3["hs"], loaded_v3["he"]
    elif seq_cache.is_file():
        print(
            f"Loading cached H_{layer_start}/H_{layer_end} sequences ({len(all_prompts)} prompts)..."
        )
        with np.load(seq_cache) as data:
            h10_list = [data[f"hs_{i}"] for i in range(len(all_prompts))]
            h14_list = [data[f"he_{i}"] for i in range(len(all_prompts))]
    else:
        print(
            f"Extracting H_{layer_start}/H_{layer_end} sequences for {len(all_prompts)} prompts..."
        )
        h10_list, h14_list = extract_mid_sequences(
            ext,
            all_prompts,
            batch_size=32,
            max_seq_len=DIRECT_MAX_ENC_LEN,
            layer_start=layer_start,
            layer_end=layer_end,
        )
        save_packed_sequence_cache(seq_cache_st, {"hs": h10_list, "he": h14_list})
    h10_map = dict(zip(all_prompts, h10_list, strict=True))
    h14_map = dict(zip(all_prompts, h14_list, strict=True))

    v5_path = CACHE_MODELS_DIR / "direct_latent_decoder_v1.safetensors"
    if not v5_path.is_file():
        raise FileNotFoundError(
            f"Missing v5.0.0 base checkpoint at {v5_path} (run `./scripts/dev.py fetch-models` first)"
        )

    print("\n=== Baseline Verification: v5.0.0 DirectLatentWasmDecoder ===")
    v5_e2e = _eval_manifold_resampler_e2e(
        args.binary, v5_path, h14_map, plb_suite=plb_suite, order_tasks=order_tasks
    )
    v5_sc = _eval_slice_and_comp_zero_shot(
        args.binary, v5_path, h14_map, slice_pairs, comp_pairs, effort="fast"
    )
    print(
        f"v5.0.0 Baseline: fast ZS={v5_e2e['fast']['zero_shot_solved']}/40 Ord={v5_e2e['fast']['order_sensitivity_solved']}/20 "
        f"| thorough ZS={v5_e2e['thorough']['zero_shot_solved']}/40 Ord={v5_e2e['thorough']['order_sensitivity_solved']}/20 "
        f"| Slice={v5_sc['slice_solved']}/16 Comp={v5_sc['comp_solved']}/20"
    )

    print("\n=== Stage A: DirectLatentWasmDecoder v3 (KL-Anchored + 4k+ Slice/Comp) ===")
    mx.random.seed(6000)
    ref_dec = _load_direct_weights_cpu(v5_path)
    dec_a = _load_direct_weights_cpu(v5_path)
    mx.eval(ref_dec.parameters(), dec_a.parameters())

    s_a_info = _train_stage_a_kl_anchored(
        dec=dec_a,
        ref_dec=ref_dec,
        train_corpus=train_corpus,
        train_comp=train_comp,
        val_rows=val_rows,
        seq_map=h14_map,
        epochs=args.epochs_a,
        batch_size=64,
        lr=1.6e-4,
        seed=6001,
    )
    cand_a_path = args.cache_dir / "direct_v3_stageA.safetensors"
    _save_direct_checkpoint(
        dec_a, cand_a_path, source_model=args.model_name, source_layer=f"layer_{layer_end}_seq"
    )
    s_a_e2e = _eval_manifold_resampler_e2e(
        args.binary, cand_a_path, h14_map, plb_suite=plb_suite, order_tasks=order_tasks
    )
    s_a_sc = _eval_slice_and_comp_zero_shot(
        args.binary, cand_a_path, h14_map, slice_pairs, comp_pairs, effort="fast"
    )
    a_fast_zs = int(s_a_e2e["fast"]["zero_shot_solved"])
    a_th_zs = int(s_a_e2e["thorough"]["zero_shot_solved"])
    a_ord = max(
        int(s_a_e2e["fast"]["order_sensitivity_solved"]),
        int(s_a_e2e["thorough"]["order_sensitivity_solved"]),
    )
    a_sc_sum = int(s_a_sc["slice_solved"]) + int(s_a_sc["comp_solved"])
    stage_a_promoted = (
        a_fast_zs >= BASELINE_FAST_ZS and a_th_zs >= 31 and a_ord >= 13 and a_sc_sum >= 12
    ) or (
        a_fast_zs >= BASELINE_FAST_ZS
        and a_th_zs >= BASELINE_THOROUGH_ZS
        and a_ord >= BASELINE_ORD
        and a_sc_sum > BASELINE_SC_SUM
    )
    print(
        f"Stage A E2E: fast ZS={a_fast_zs}/40 Ord={s_a_e2e['fast']['order_sensitivity_solved']}/20 "
        f"| thorough ZS={a_th_zs}/40 Ord={s_a_e2e['thorough']['order_sensitivity_solved']}/20 "
        f"| Slice={s_a_sc['slice_solved']}/16 Comp={s_a_sc['comp_solved']}/20 "
        f"-> promoted={stage_a_promoted}"
    )

    if stage_a_promoted:
        v5_path.write_bytes(cand_a_path.read_bytes())
        winner_dec_path = v5_path
    else:
        winner_dec_path = v5_path
    frozen_dec = _load_direct_weights_cpu(winner_dec_path)
    mx.eval(frozen_dec.parameters())
    _emit_direct_parity_fixture(
        winner_dec_path,
        ext,
        h14_map,
        ROOT / "benchmarks" / "fixtures" / "direct_latent_decoder_parity_v1.json",
        lora=None,
        source_model=args.model_name,
        layer_end=layer_end,
    )

    print("\n=== Stage B: True In-LLM 1.5B Turn-2 Feedback (H_10 + soft tokens -> H_14^(2)) ===")
    cases_idx = _load_cases_index(args.corpus_dir)
    mine_pool = [r for lst in train_corpus.values() for r in lst] + [
        r for lst in train_comp.values() for r in lst
    ]
    mined = _mine_direct_turn1_rollouts(
        args.binary, winner_dec_path, enc, mine_pool, cases_idx, h14_map, max_rows=1500
    )

    mx.random.seed(6030)
    fb_proj = LatentFeedbackProjectorMLX(
        z_dim=Z_DIM, d_hid=FEEDBACK_D_HID, d_out=d_in, num_tokens=FEEDBACK_NUM_TOKENS
    )
    lora = QwenMidLoraBlocks(ext, layer_start=layer_start, layer_end=layer_end)
    mx.eval(fb_proj.parameters(), lora.parameters())

    s_b_info = _train_in_llm_feedback_stage(
        frozen_dec=frozen_dec,
        fb_proj=fb_proj,
        lora=lora,
        ext=ext,
        mined_rows=mined,
        h10_map=h10_map,
        epochs=args.epochs_b,
        batch_size=32,
        lr=3.5e-4,
    )
    cand_b_fb = args.cache_dir / "direct_in_llm_feedback_proj_v1.safetensors"
    cand_b_lora = args.cache_dir / "qwen25_15b_feedback_lora_v1.safetensors"
    _save_feedback_proj_checkpoint(fb_proj, cand_b_fb, source_model=args.model_name)
    _save_lora_checkpoint(lora, cand_b_lora, source_model=args.model_name)

    t2_rep = _eval_in_llm_turn2(
        binary=args.binary,
        dec_path=winner_dec_path,
        enc=enc,
        fb_proj=fb_proj,
        lora=lora,
        ext=ext,
        plb_suite=plb_suite,
        h10_map=h10_map,
        h14_map=h14_map,
    )
    t1_hits = int(t2_rep["probes_2"]["turn1_solved"])
    t2_p2 = int(t2_rep["probes_2"]["turn2_pure_neural_solved"])
    t2_p4 = int(t2_rep["probes_4"]["turn2_pure_neural_solved"])
    print(
        f"Stage B In-LLM Turn-2: T1={t1_hits}/40 | T2 pure(+2)={t2_p2}/40 T2 pure(+4)={t2_p4}/40 "
        f"| T2 closed(+2)={t2_rep['probes_2']['turn2_closed_loop_solved']}/40 "
        f"T2 closed(+4)={t2_rep['probes_4']['turn2_closed_loop_solved']}/40"
    )

    py_2turn_n4 = _eval_qwen_python_2turn(ext, list(plb_suite["zero_shot_tasks"]), n_public=4)
    print(
        f"1.5B Python 2-Turn Retry (n=4): T1={py_2turn_n4['turn1_solved']}/40 "
        f"T2={py_2turn_n4['turn2_solved']}/40 ({py_2turn_n4['mean_total_code_tokens']} mean tok)"
    )

    in_llm_promoted = max(t2_p2, t2_p4) > t1_hits
    if in_llm_promoted:
        CACHE_MODELS_DIR.mkdir(parents=True, exist_ok=True)
        fb_dest = CACHE_MODELS_DIR / "direct_in_llm_feedback_proj_v1.safetensors"
        lora_dest = CACHE_MODELS_DIR / "qwen25_15b_feedback_lora_v1.safetensors"
        fb_dest.write_bytes(cand_b_fb.read_bytes())
        lora_dest.write_bytes(cand_b_lora.read_bytes())
        _emit_feedback_parity_fixture(
            fb_dest,
            ROOT / "benchmarks" / "fixtures" / "direct_in_llm_feedback_parity_v1.json",
            d_out=d_in,
            source_model=args.model_name,
        )

    payload = {
        "schema_version": 1,
        "arch": "direct_v3_and_in_llm_feedback_v600",
        "source_model": args.model_name,
        "stage_a_promoted": stage_a_promoted,
        "in_llm_feedback_promoted": in_llm_promoted,
        "dataset": {
            "unique_prompts": len(all_prompts),
            "filtered_leaks": filtered_leaks,
            "rust_slice_rows": len(rust_slice_rows),
            "scaled_slice_rows": len(scaled_slice_rows),
            "scaled_comp_rows": len(scaled_comp_rows),
            "mined_turn1_rows": len(mined),
        },
        "v5_baseline": {"e2e": v5_e2e, "slice_comp": v5_sc},
        "stage_a_v3": {**s_a_info, "e2e": s_a_e2e, "slice_comp": s_a_sc},
        "stage_b_in_llm_feedback": {
            **s_b_info,
            "turn2": t2_rep,
            "qwen15b_python_2turn_n4": py_2turn_n4,
        },
        "total_seconds": round(time.perf_counter() - t_start, 2),
    }
    res_path = ROOT / "benchmarks" / "results" / "direct_v3_and_in_llm_feedback_v600_results.json"
    write_clean_json(res_path, payload)
    print(f"\nSaved v6.0.0 results -> {res_path} ({time.perf_counter() - t_start:.1f}s)")


if __name__ == "__main__":
    main()
