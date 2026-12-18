#!/usr/bin/env python3
"""Train 93-token compositional `typed_decoder_v3` (`call_import_0..3`, `call_local_0..3`).

Warm-starts `TypedProgramTransformerCaftV2(vocab_size=93)` from `typed_decoder_v2.safetensors`,
trains on a mixture of leak-free multi-function programs (~35%) and `typed_corpus_v5` leaf replay
(~65%), emits CPU F16 parity fixture, and benchmarks `CompositionalBench_v1`.
"""

from __future__ import annotations

import argparse
import math
import random
import sys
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
from quantize_f16 import quantize_file_hybrid_f16  # noqa: E402
from train_latent_bridge import _load_exclusion_sets, _load_training_pools  # noqa: E402
from train_typed_v2 import (  # noqa: E402
    CAT_TO_SIG,
    MAX_TYPED_PREFIX_PARTS,
    TYPED_BOS_ID,
    TYPED_NAME_TO_ID,
    TYPED_PAD_ID,
    TYPED_VOCAB_SIZE,
    TYPED_VOCAB_SIZE_V2,
    TypedProgramTransformerCaftV2,
    _canonical_behavior_digest,
    encode_typed_pairs_v2_np,
    load_typed_models,
)
from vc_mlx import (  # noqa: E402
    parallel_eval_tasks,
    precompute_typed_teacher,
    save_safetensors,
    update_model_manifest,
    write_clean_json,
)
from vectorcompiler import ManifoldClient  # noqa: E402

SUITE_PATH = ROOT / "benchmarks" / "compositional_bench_v1" / "suite.json"


def _to_i32(v: int) -> int:
    v &= 0xFFFFFFFF
    return v - 0x100000000 if v >= 0x80000000 else v


def _to_i64(v: int) -> int:
    v &= 0xFFFFFFFFFFFFFFFF
    return v - 0x10000000000000000 if v >= 0x8000000000000000 else v


def _helper_def(params: list[str], res: str, body: list[dict[str, Any]]) -> dict[str, Any]:
    return {"sig": {"params": params, "results": [res]}, "locals": [], "body": body}


def _import_def(mod: str, name: str, params: list[str], res: str) -> dict[str, Any]:
    return {"module": mod, "name": name, "sig": {"params": params, "results": [res]}}


def _builtin_impl(mod: str, name: str, args: list[int]) -> int:
    if (mod, name) == ("std.math", "gcd"):
        return _to_i32(math.gcd(abs(_to_i32(args[0])), abs(_to_i32(args[1]))))
    if (mod, name) == ("std.math", "lcm"):
        x, y = abs(_to_i32(args[0])), abs(_to_i32(args[1]))
        return 0 if x == 0 or y == 0 else _to_i32((x // math.gcd(x, y)) * y)
    if (mod, name) == ("std.math", "isqrt"):
        a = _to_i32(args[0])
        return 0 if a <= 0 else math.isqrt(a)
    if (mod, name) == ("std.math", "min"):
        return min(_to_i32(args[0]), _to_i32(args[1]))
    if (mod, name) == ("std.math", "max"):
        return max(_to_i32(args[0]), _to_i32(args[1]))
    if (mod, name) == ("std.bits", "popcnt"):
        return int((args[0] & 0xFFFFFFFF).bit_count())
    if (mod, name) == ("std.bits", "clz"):
        v = args[0] & 0xFFFFFFFF
        return 32 if v == 0 else (32 - v.bit_length())
    if (mod, name) == ("std.bits", "ctz"):
        v = args[0] & 0xFFFFFFFF
        return 32 if v == 0 else (v & -v).bit_length() - 1
    if (mod, name) == ("std.bits", "bswap32"):
        return _to_i32(int.from_bytes((args[0] & 0xFFFFFFFF).to_bytes(4, "little"), "big"))
    if (mod, name) == ("std.bits", "bitrev32"):
        v = args[0] & 0xFFFFFFFF
        return _to_i32(int(f"{v:032b}"[::-1], 2))
    raise ValueError(f"unsupported builtin {mod}::{name}")


def _mk_typed_cases(
    ptypes: list[str], rtype: str, fn: Any, pts: list[tuple[Any, ...]]
) -> list[dict[str, Any]]:
    cases: list[dict[str, Any]] = []
    for row in pts:
        args_j = [
            {"type": t, "value": float(v) if t == "f32" else int(v)}
            for t, v in zip(ptypes, row, strict=True)
        ]
        res = fn(*row)
        exp_j = {"type": rtype, "value": float(res) if rtype == "f32" else int(res)}
        cases.append({"args": args_j, "expect": exp_j})
    return cases


def build_compositional_suite(binary: Path, out_path: Path = SUITE_PATH) -> dict[str, Any]:
    """Create & Wasmtime-verify 20 multi-function `CompositionalBench_v1` tasks."""
    pts_i32_2 = [
        (6, 4),
        (12, 18),
        (0, 5),
        (-3, 7),
        (15, 10),
        (42, 14),
        (9, -2),
        (1, 1),
        (24, 36),
        (17, 13),
    ]
    pts_i32_1 = [(0,), (1,), (-4,), (5,), (12,), (25,), (36,), (63,), (-9,), (100,)]
    pts_i64_2 = [
        (3, 5),
        (-4, 7),
        (10, -2),
        (15, 4),
        (0, 9),
        (8, 8),
        (-6, -3),
        (20, 11),
        (7, 1),
        (12, 5),
    ]
    pts_f32_2 = [
        (2.0, 3.0),
        (-1.5, 2.5),
        (4.0, 1.0),
        (0.5, 1.5),
        (3.0, -2.0),
        (5.0, 2.0),
        (1.0, 0.0),
        (-3.0, 4.0),
    ]

    h_dbl = _helper_def(
        ["i32"],
        "i32",
        [
            {"op": "local_get", "index": 0},
            {"op": "local_get", "index": 0},
            {"op": "i32_add"},
            {"op": "return"},
        ],
    )
    h_sq = _helper_def(
        ["i32"],
        "i32",
        [
            {"op": "local_get", "index": 0},
            {"op": "local_get", "index": 0},
            {"op": "i32_mul"},
            {"op": "return"},
        ],
    )
    h_max = _helper_def(
        ["i32", "i32"],
        "i32",
        [
            {"op": "local_get", "index": 0},
            {"op": "local_get", "index": 1},
            {"op": "local_get", "index": 0},
            {"op": "local_get", "index": 1},
            {"op": "i32_gt_s"},
            {"op": "select"},
            {"op": "return"},
        ],
    )
    h_min = _helper_def(
        ["i32", "i32"],
        "i32",
        [
            {"op": "local_get", "index": 0},
            {"op": "local_get", "index": 1},
            {"op": "local_get", "index": 0},
            {"op": "local_get", "index": 1},
            {"op": "i32_lt_s"},
            {"op": "select"},
            {"op": "return"},
        ],
    )
    h_clamp_pos = _helper_def(
        ["i32"],
        "i32",
        [
            {"op": "local_get", "index": 0},
            {"op": "i32_const", "value": 0},
            {"op": "local_get", "index": 0},
            {"op": "i32_const", "value": 0},
            {"op": "i32_gt_s"},
            {"op": "select"},
            {"op": "return"},
        ],
    )
    h_tri = _helper_def(
        ["i32"],
        "i32",
        [
            {"op": "local_get", "index": 0},
            {"op": "local_get", "index": 0},
            {"op": "i32_mul"},
            {"op": "local_get", "index": 0},
            {"op": "i32_add"},
            {"op": "return"},
        ],
    )
    h_sq64 = _helper_def(
        ["i64"],
        "i64",
        [
            {"op": "local_get", "index": 0},
            {"op": "local_get", "index": 0},
            {"op": "i64_mul"},
            {"op": "return"},
        ],
    )
    h_mix64 = _helper_def(
        ["i64", "i64"],
        "i64",
        [
            {"op": "local_get", "index": 0},
            {"op": "local_get", "index": 1},
            {"op": "i64_xor"},
            {"op": "i64_const", "value": 1},
            {"op": "i64_add"},
            {"op": "return"},
        ],
    )
    h_sq_f32 = _helper_def(
        ["f32"],
        "f32",
        [
            {"op": "local_get", "index": 0},
            {"op": "local_get", "index": 0},
            {"op": "f32_mul"},
            {"op": "return"},
        ],
    )
    h_inc_sq_f32 = _helper_def(
        ["f32"],
        "f32",
        [
            {"op": "local_get", "index": 0},
            {"op": "local_get", "index": 0},
            {"op": "f32_mul"},
            {"op": "f32_const", "value": 1.0},
            {"op": "f32_add"},
            {"op": "return"},
        ],
    )

    specs: list[dict[str, Any]] = [
        {
            "id": "comp_local_01",
            "kind": "call_local",
            "category": "i32_core",
            "ptypes": ["i32", "i32"],
            "rtype": "i32",
            "helpers": [h_dbl],
            "imports": [],
            "toks": ["local_get_0", "call_local_0", "local_get_1", "i32_add", "return"],
            "pts": pts_i32_2,
            "fn": lambda a, b: _to_i32(2 * a + b),
        },
        {
            "id": "comp_local_02",
            "kind": "call_local",
            "category": "i32_core",
            "ptypes": ["i32", "i32"],
            "rtype": "i32",
            "helpers": [h_sq],
            "imports": [],
            "toks": [
                "local_get_0",
                "call_local_0",
                "local_get_1",
                "call_local_0",
                "i32_add",
                "return",
            ],
            "pts": pts_i32_2,
            "fn": lambda a, b: _to_i32(a * a + b * b),
        },
        {
            "id": "comp_local_03",
            "kind": "call_local",
            "category": "i32_core",
            "ptypes": ["i32", "i32"],
            "rtype": "i32",
            "helpers": [h_sq],
            "imports": [],
            "toks": ["local_get_0", "local_get_1", "i32_sub", "call_local_0", "return"],
            "pts": pts_i32_2,
            "fn": lambda a, b: _to_i32((a - b) * (a - b)),
        },
        {
            "id": "comp_local_04",
            "kind": "call_local",
            "category": "i32_core",
            "ptypes": ["i32", "i32"],
            "rtype": "i32",
            "helpers": [h_max, h_min],
            "imports": [],
            "toks": [
                "local_get_0",
                "local_get_1",
                "call_local_0",
                "local_get_0",
                "local_get_1",
                "call_local_1",
                "i32_sub",
                "return",
            ],
            "pts": pts_i32_2,
            "fn": lambda a, b: _to_i32(max(a, b) - min(a, b)),
        },
        {
            "id": "comp_local_05",
            "kind": "call_local",
            "category": "i32_core",
            "ptypes": ["i32", "i32"],
            "rtype": "i32",
            "helpers": [h_clamp_pos],
            "imports": [],
            "toks": [
                "local_get_0",
                "call_local_0",
                "local_get_1",
                "call_local_0",
                "i32_add",
                "return",
            ],
            "pts": pts_i32_2,
            "fn": lambda a, b: _to_i32(max(a, 0) + max(b, 0)),
        },
        {
            "id": "comp_local_06",
            "kind": "call_local",
            "category": "i32_core",
            "ptypes": ["i32", "i32"],
            "rtype": "i32",
            "helpers": [h_tri],
            "imports": [],
            "toks": ["local_get_0", "call_local_0", "local_get_1", "i32_sub", "return"],
            "pts": pts_i32_2,
            "fn": lambda a, b: _to_i32(a * a + a - b),
        },
        {
            "id": "comp_local_07",
            "kind": "call_local",
            "category": "typed_i64",
            "ptypes": ["i64", "i64"],
            "rtype": "i64",
            "helpers": [h_sq64],
            "imports": [],
            "toks": ["local_get_0", "local_get_1", "i64_add", "call_local_0", "return"],
            "pts": pts_i64_2,
            "fn": lambda a, b: _to_i64((a + b) * (a + b)),
        },
        {
            "id": "comp_local_08",
            "kind": "call_local",
            "category": "typed_i64",
            "ptypes": ["i64", "i64"],
            "rtype": "i64",
            "helpers": [h_mix64],
            "imports": [],
            "toks": [
                "local_get_0",
                "local_get_1",
                "call_local_0",
                "local_get_0",
                "i64_add",
                "return",
            ],
            "pts": pts_i64_2,
            "fn": lambda a, b: _to_i64(((a ^ b) + 1) + a),
        },
        {
            "id": "comp_local_09",
            "kind": "call_local",
            "category": "typed_f32",
            "ptypes": ["f32", "f32"],
            "rtype": "f32",
            "helpers": [h_sq_f32],
            "imports": [],
            "toks": [
                "local_get_0",
                "call_local_0",
                "local_get_1",
                "call_local_0",
                "f32_add",
                "return",
            ],
            "pts": pts_f32_2,
            "fn": lambda a, b: float(
                np.float32(np.float32(a) * np.float32(a) + np.float32(b) * np.float32(b))
            ),
        },
        {
            "id": "comp_local_10",
            "kind": "call_local",
            "category": "typed_f32",
            "ptypes": ["f32", "f32"],
            "rtype": "f32",
            "helpers": [h_inc_sq_f32],
            "imports": [],
            "toks": [
                "local_get_0",
                "call_local_0",
                "local_get_1",
                "call_local_0",
                "f32_sub",
                "return",
            ],
            "pts": pts_f32_2,
            "fn": lambda a, b: float(
                np.float32(
                    (np.float32(a) * np.float32(a) + np.float32(1.0))
                    - (np.float32(b) * np.float32(b) + np.float32(1.0))
                )
            ),
        },
        {
            "id": "comp_imp_01",
            "kind": "call_import",
            "category": "i32_core",
            "ptypes": ["i32", "i32"],
            "rtype": "i32",
            "helpers": [],
            "imports": [_import_def("std.math", "gcd", ["i32", "i32"], "i32")],
            "toks": ["local_get_0", "local_get_1", "call_import_0", "return"],
            "pts": pts_i32_2,
            "fn": lambda a, b: _builtin_impl("std.math", "gcd", [a, b]),
        },
        {
            "id": "comp_imp_02",
            "kind": "call_import",
            "category": "i32_core",
            "ptypes": ["i32", "i32"],
            "rtype": "i32",
            "helpers": [],
            "imports": [_import_def("std.math", "gcd", ["i32", "i32"], "i32")],
            "toks": [
                "local_get_0",
                "local_get_1",
                "call_import_0",
                "local_get_0",
                "i32_add",
                "return",
            ],
            "pts": pts_i32_2,
            "fn": lambda a, b: _to_i32(_builtin_impl("std.math", "gcd", [a, b]) + a),
        },
        {
            "id": "comp_imp_03",
            "kind": "call_import",
            "category": "i32_core",
            "ptypes": ["i32", "i32"],
            "rtype": "i32",
            "helpers": [],
            "imports": [_import_def("std.math", "lcm", ["i32", "i32"], "i32")],
            "toks": ["local_get_0", "local_get_1", "call_import_0", "return"],
            "pts": pts_i32_2,
            "fn": lambda a, b: _builtin_impl("std.math", "lcm", [a, b]),
        },
        {
            "id": "comp_imp_04",
            "kind": "call_import",
            "category": "i32_core",
            "ptypes": ["i32"],
            "rtype": "i32",
            "helpers": [],
            "imports": [_import_def("std.math", "isqrt", ["i32"], "i32")],
            "toks": ["local_get_0", "call_import_0", "return"],
            "pts": pts_i32_1,
            "fn": lambda a: _builtin_impl("std.math", "isqrt", [a]),
        },
        {
            "id": "comp_imp_05",
            "kind": "call_import",
            "category": "i32_core",
            "ptypes": ["i32", "i32"],
            "rtype": "i32",
            "helpers": [],
            "imports": [_import_def("std.bits", "popcnt", ["i32"], "i32")],
            "toks": ["local_get_0", "local_get_1", "i32_xor", "call_import_0", "return"],
            "pts": pts_i32_2,
            "fn": lambda a, b: _builtin_impl("std.bits", "popcnt", [_to_i32(a ^ b)]),
        },
        {
            "id": "comp_imp_06",
            "kind": "call_import",
            "category": "i32_core",
            "ptypes": ["i32", "i32"],
            "rtype": "i32",
            "helpers": [],
            "imports": [_import_def("std.bits", "popcnt", ["i32"], "i32")],
            "toks": [
                "local_get_0",
                "call_import_0",
                "local_get_1",
                "call_import_0",
                "i32_add",
                "return",
            ],
            "pts": pts_i32_2,
            "fn": lambda a, b: _to_i32(
                _builtin_impl("std.bits", "popcnt", [a]) + _builtin_impl("std.bits", "popcnt", [b])
            ),
        },
        {
            "id": "comp_imp_07",
            "kind": "call_import",
            "category": "i32_core",
            "ptypes": ["i32", "i32"],
            "rtype": "i32",
            "helpers": [],
            "imports": [_import_def("std.bits", "clz", ["i32"], "i32")],
            "toks": ["local_get_0", "local_get_1", "i32_and", "call_import_0", "return"],
            "pts": pts_i32_2,
            "fn": lambda a, b: _builtin_impl("std.bits", "clz", [_to_i32(a & b)]),
        },
        {
            "id": "comp_imp_08",
            "kind": "call_import",
            "category": "i32_core",
            "ptypes": ["i32", "i32"],
            "rtype": "i32",
            "helpers": [],
            "imports": [_import_def("std.bits", "ctz", ["i32"], "i32")],
            "toks": ["local_get_0", "local_get_1", "i32_or", "call_import_0", "return"],
            "pts": pts_i32_2,
            "fn": lambda a, b: _builtin_impl("std.bits", "ctz", [_to_i32(a | b)]),
        },
        {
            "id": "comp_imp_09",
            "kind": "call_import",
            "category": "i32_core",
            "ptypes": ["i32", "i32"],
            "rtype": "i32",
            "helpers": [],
            "imports": [
                _import_def("std.math", "gcd", ["i32", "i32"], "i32"),
                _import_def("std.bits", "popcnt", ["i32"], "i32"),
            ],
            "toks": ["local_get_0", "local_get_1", "call_import_0", "call_import_1", "return"],
            "pts": pts_i32_2,
            "fn": lambda a, b: _builtin_impl(
                "std.bits", "popcnt", [_builtin_impl("std.math", "gcd", [a, b])]
            ),
        },
        {
            "id": "comp_imp_10",
            "kind": "call_import",
            "category": "i32_core",
            "ptypes": ["i32", "i32"],
            "rtype": "i32",
            "helpers": [],
            "imports": [_import_def("std.bits", "bswap32", ["i32"], "i32")],
            "toks": ["local_get_0", "call_import_0", "local_get_1", "i32_xor", "return"],
            "pts": pts_i32_2,
            "fn": lambda a, b: _to_i32(_builtin_impl("std.bits", "bswap32", [a]) ^ b),
        },
    ]

    # Use ManifoldClient oracle mask query? Verify token IDs and build cases cleanly.
    tasks: list[dict[str, Any]] = []
    for sp in specs:
        cases = _mk_typed_cases(sp["ptypes"], sp["rtype"], sp["fn"], sp["pts"])
        sid = CAT_TO_SIG[sp["category"]]
        tasks.append(
            {
                "id": sp["id"],
                "kind": sp["kind"],
                "category": sp["category"],
                "sig_id": sid,
                "param_types": sp["ptypes"],
                "result_type": sp["rtype"],
                "helpers": sp["helpers"],
                "imports": sp["imports"],
                "ref_tokens": sp["toks"],
                "behavior_digest": _canonical_behavior_digest(sid, cases),
                "public_cases": cases[:6],
                "hidden_cases": cases[6:],
            }
        )

    def _toks_to_body(toks: list[str]) -> list[dict[str, Any]]:
        body: list[dict[str, Any]] = []
        for t in toks:
            if t.startswith("local_get_"):
                body.append({"op": "local_get", "index": int(t.rsplit("_", 1)[1])})
            elif t.startswith("call_local_"):
                body.append({"op": "call_local", "index": int(t.rsplit("_", 1)[1])})
            elif t.startswith("call_import_"):
                body.append({"op": "call_import", "index": int(t.rsplit("_", 1)[1])})
            else:
                body.append({"op": t})
        return body

    # Verify all `call_local` reference specs directly in Wasmtime before freezing suite.
    with ManifoldClient(binary=binary) as mc:
        for t in tasks:
            if t["kind"] == "call_local":
                ref_mod = {
                    "program_ir_version": 2,
                    "export_name": "run",
                    "imports": [],
                    "helpers": t["helpers"],
                    "func": {
                        "sig": {"params": t["param_types"], "results": [t["result_type"]]},
                        "locals": [],
                        "body": _toks_to_body(t["ref_tokens"]),
                    },
                }
                if not _check_hidden_cases(
                    mc, ref_mod, list(t["public_cases"]) + list(t["hidden_cases"])
                ):
                    raise RuntimeError(f"CompositionalBench_v1 reference IR mismatch on {t['id']}")

    suite = {
        "schema_version": 1,
        "name": "CompositionalBench_v1",
        "task_count": len(tasks),
        "tasks": tasks,
    }
    write_clean_json(out_path, suite)
    return suite


def _generate_compositional_train_rows(
    suite: dict[str, Any],
    *,
    seed: int = 3030,
) -> list[dict[str, Any]]:
    """Generate ~3,500 leak-free multi-function training programs (`call_local_0..1` & `call_import_0..1`)."""
    rng = random.Random(seed)
    excl_digests, excl_tokens, _, _ = _load_exclusion_sets()
    bench_digests = {str(t["behavior_digest"]) for t in suite["tasks"]}
    bench_toks = {tuple(t["ref_tokens"]) for t in suite["tasks"]}

    pts_i32_2 = [(1, 2), (5, 3), (-4, 6), (9, -2), (14, 7), (0, 8), (11, 4), (-3, -5)]
    pts_i64_2 = [(2, 5), (-3, 7), (11, 4), (0, 6), (-8, -2), (9, 1), (15, -4), (6, 3)]
    pts_f32_2 = [
        (1.5, 2.0),
        (-2.0, 3.0),
        (4.0, 1.5),
        (0.5, -1.0),
        (3.0, 2.5),
        (-1.5, -0.5),
        (5.0, 1.0),
        (2.0, 0.0),
    ]

    # Parametric helper specs: (tag, ptypes_arg, fn, token_names)
    unary_i32_helpers = [
        ("triple", lambda x: _to_i32(3 * x)),
        ("inc_double", lambda x: _to_i32(2 * x + 1)),
        ("dec_sq", lambda x: _to_i32(x * x - 1)),
        ("shl1", lambda x: _to_i32(x << 1)),
        ("add4", lambda x: _to_i32(x + 4)),
        ("xor1", lambda x: _to_i32(x ^ 1)),
        ("sub2", lambda x: _to_i32(x - 2)),
        ("mul4", lambda x: _to_i32(x * 4)),
    ]
    bin_i32_ops = [
        ("i32_add", lambda x, y: _to_i32(x + y)),
        ("i32_sub", lambda x, y: _to_i32(x - y)),
        ("i32_mul", lambda x, y: _to_i32(x * y)),
        ("i32_xor", lambda x, y: _to_i32(x ^ y)),
        ("i32_and", lambda x, y: _to_i32(x & y)),
        ("i32_or", lambda x, y: _to_i32(x | y)),
    ]
    consts_i32 = [("i32_const_1", 1), ("i32_const_2", 2), ("i32_const_4", 4), ("i32_const_8", 8)]

    rows: list[dict[str, Any]] = []
    seen_digs: set[tuple[int, str]] = set()
    next_beh = 40_000_000

    def _add_row(
        cat: str,
        ptypes: list[str],
        rtype: str,
        toks: list[str],
        pts: list[tuple[Any, ...]],
        fn: Any,
    ) -> None:
        nonlocal next_beh
        if not all(t in TYPED_NAME_TO_ID for t in toks):
            return
        tok_tup = tuple(toks)
        if tok_tup in excl_tokens or tok_tup in bench_toks:
            return
        cases = _mk_typed_cases(ptypes, rtype, fn, pts)
        sid = CAT_TO_SIG[cat]
        dig = _canonical_behavior_digest(sid, cases)
        if dig in excl_digests or dig in bench_digests or (sid, dig) in seen_digs:
            return
        seen_digs.add((sid, dig))
        feats, mask = encode_typed_pairs_v2_np(len(ptypes), rtype, cases)
        rows.append(
            {
                "category": cat,
                "sig_id": sid,
                "beh_id": next_beh,
                "digest": dig,
                "ids": [TYPED_NAME_TO_ID[t] for t in toks],
                "feats": feats,
                "mask": mask,
            }
        )
        next_beh += 1

    # 1. `call_local_0` / `call_local_1` compositional templates across i32, i64, f32
    for _, h_fn in unary_i32_helpers:
        for op_tok, op_fn in bin_i32_ops:
            for c_tok, c_val in consts_i32:
                # call_local_0(op(a, b)) + c
                _add_row(
                    "i32_core",
                    ["i32", "i32"],
                    "i32",
                    [
                        "local_get_0",
                        "local_get_1",
                        op_tok,
                        "call_local_0",
                        c_tok,
                        "i32_add",
                        "return",
                    ],
                    pts_i32_2,
                    lambda a, b, _h=h_fn, _o=op_fn, _c=c_val: _to_i32(_h(_o(a, b)) + _c),
                )
                # op(call_local_0(a), call_local_0(b)) ^ c
                _add_row(
                    "i32_core",
                    ["i32", "i32"],
                    "i32",
                    [
                        "local_get_0",
                        "call_local_0",
                        "local_get_1",
                        "call_local_0",
                        op_tok,
                        c_tok,
                        "i32_xor",
                        "return",
                    ],
                    pts_i32_2,
                    lambda a, b, _h=h_fn, _o=op_fn, _c=c_val: _to_i32(_o(_h(a), _h(b)) ^ _c),
                )
                # op(call_local_0(a), b) - c
                _add_row(
                    "i32_core",
                    ["i32", "i32"],
                    "i32",
                    [
                        "local_get_0",
                        "call_local_0",
                        "local_get_1",
                        op_tok,
                        c_tok,
                        "i32_sub",
                        "return",
                    ],
                    pts_i32_2,
                    lambda a, b, _h=h_fn, _o=op_fn, _c=c_val: _to_i32(_o(_h(a), b) - _c),
                )
                # two helpers: op(call_local_0(a), call_local_1(b))
                _add_row(
                    "i32_core",
                    ["i32", "i32"],
                    "i32",
                    [
                        "local_get_0",
                        "call_local_0",
                        "local_get_1",
                        "call_local_1",
                        op_tok,
                        "return",
                    ],
                    pts_i32_2,
                    lambda a, b, _h=h_fn, _o=op_fn, _c=c_val: _to_i32(_o(_h(a), _to_i32(b + _c))),
                )

    # i64 call_local compositions
    i64_ops = [
        ("i64_add", lambda x, y: _to_i64(x + y)),
        ("i64_sub", lambda x, y: _to_i64(x - y)),
        ("i64_mul", lambda x, y: _to_i64(x * y)),
        ("i64_xor", lambda x, y: _to_i64(x ^ y)),
    ]
    for mult in (2, 3, 5, 7):
        for op_tok, op_fn in i64_ops:
            _add_row(
                "typed_i64",
                ["i64", "i64"],
                "i64",
                [
                    "local_get_0",
                    "call_local_0",
                    "local_get_1",
                    "call_local_0",
                    op_tok,
                    "i64_const_1",
                    "i64_add",
                    "return",
                ],
                pts_i64_2,
                lambda a, b, _m=mult, _o=op_fn: _to_i64(_o(_to_i64(a * _m), _to_i64(b * _m)) + 1),
            )
            _add_row(
                "typed_i64",
                ["i64", "i64"],
                "i64",
                [
                    "local_get_0",
                    "local_get_1",
                    op_tok,
                    "call_local_0",
                    "i64_const_1",
                    "i64_xor",
                    "return",
                ],
                pts_i64_2,
                lambda a, b, _m=mult, _o=op_fn: _to_i64((_o(a, b) * _m) ^ 1),
            )

    # f32 call_local compositions
    f32_ops = [
        ("f32_add", lambda x, y: float(np.float32(np.float32(x) + np.float32(y)))),
        ("f32_sub", lambda x, y: float(np.float32(np.float32(x) - np.float32(y)))),
        ("f32_mul", lambda x, y: float(np.float32(np.float32(x) * np.float32(y)))),
    ]
    for scale in (1.5, 2.0, 2.5, -1.5):
        for op_tok, op_fn in f32_ops:
            _add_row(
                "typed_f32",
                ["f32", "f32"],
                "f32",
                [
                    "local_get_0",
                    "call_local_0",
                    "local_get_1",
                    "call_local_0",
                    op_tok,
                    "f32_const_1",
                    "f32_add",
                    "return",
                ],
                pts_f32_2,
                lambda a, b, _s=scale, _o=op_fn: float(
                    np.float32(
                        np.float32(_o(np.float32(a * _s), np.float32(b * _s))) + np.float32(1.0)
                    )
                ),
            )
            _add_row(
                "typed_f32",
                ["f32", "f32"],
                "f32",
                ["local_get_0", "local_get_1", op_tok, "call_local_0", "f32_abs", "return"],
                pts_f32_2,
                lambda a, b, _s=scale, _o=op_fn: float(np.abs(np.float32(_o(a, b) * _s))),
            )

    # 2. `call_import_0` / `call_import_1` compositions
    bin_imp_names = [
        ("std.math", "gcd"),
        ("std.math", "lcm"),
        ("std.math", "min"),
        ("std.math", "max"),
    ]
    un_imp_names = [
        ("std.math", "isqrt"),
        ("std.bits", "popcnt"),
        ("std.bits", "clz"),
        ("std.bits", "ctz"),
        ("std.bits", "bswap32"),
        ("std.bits", "bitrev32"),
    ]
    for mod, name in bin_imp_names:
        for op_tok, op_fn in bin_i32_ops:
            for c_tok, c_val in consts_i32:
                _add_row(
                    "i32_core",
                    ["i32", "i32"],
                    "i32",
                    ["local_get_0", "local_get_1", "call_import_0", c_tok, op_tok, "return"],
                    pts_i32_2,
                    lambda a, b, _m=mod, _n=name, _o=op_fn, _c=c_val: _to_i32(
                        _o(_builtin_impl(_m, _n, [a, b]), _c)
                    ),
                )
                _add_row(
                    "i32_core",
                    ["i32", "i32"],
                    "i32",
                    [
                        "local_get_0",
                        c_tok,
                        "i32_add",
                        "local_get_1",
                        "call_import_0",
                        op_tok,
                        "local_get_1",
                        "i32_add",
                        "return",
                    ]
                    if False
                    else ["local_get_0", c_tok, op_tok, "local_get_1", "call_import_0", "return"],
                    pts_i32_2,
                    lambda a, b, _m=mod, _n=name, _o=op_fn, _c=c_val: _builtin_impl(
                        _m, _n, [_o(a, _c), b]
                    ),
                )
    for mod, name in un_imp_names:
        for op_tok, op_fn in bin_i32_ops:
            for c_tok, c_val in consts_i32:
                _add_row(
                    "i32_core",
                    ["i32", "i32"],
                    "i32",
                    [
                        "local_get_0",
                        "call_import_0",
                        "local_get_1",
                        "call_import_0",
                        op_tok,
                        c_tok,
                        "i32_add",
                        "return",
                    ],
                    pts_i32_2,
                    lambda a, b, _m=mod, _n=name, _o=op_fn, _c=c_val: _to_i32(
                        _o(_builtin_impl(_m, _n, [a]), _builtin_impl(_m, _n, [b])) + _c
                    ),
                )
                _add_row(
                    "i32_core",
                    ["i32", "i32"],
                    "i32",
                    [
                        "local_get_0",
                        "local_get_1",
                        op_tok,
                        "call_import_0",
                        c_tok,
                        "i32_xor",
                        "return",
                    ],
                    pts_i32_2,
                    lambda a, b, _m=mod, _n=name, _o=op_fn, _c=c_val: _to_i32(
                        _builtin_impl(_m, _n, [_o(a, b)]) ^ _c
                    ),
                )

    rng.shuffle(rows)
    return rows


def _warm_start_v3_from_v2(v2_path: Path, dec_v3: TypedProgramTransformerCaftV2) -> None:
    w_v2 = mx.load(str(v2_path))
    cur = dict(_flatten_params(dec_v3.parameters()))
    merged: list[tuple[str, mx.array]] = []
    for k, target_arr in cur.items():
        if k not in w_v2:
            merged.append((k, target_arr))
            continue
        src = w_v2[k].astype(mx.float32)
        if src.shape == target_arr.shape:
            merged.append((k, src))
        elif (
            k in ("tok_emb.weight", "lm_head.weight") and src.shape[0] == TYPED_VOCAB_SIZE_V2
        ) or (k == "lm_head.bias" and src.shape[0] == TYPED_VOCAB_SIZE_V2):
            tail = target_arr[TYPED_VOCAB_SIZE_V2:]
            merged.append((k, mx.concatenate([src, tail], axis=0)))
        else:
            merged.append((k, target_arr))
    dec_v3.load_weights(merged)
    mx.eval(dec_v3.parameters())


def _emit_v3_parity_fixture(
    enc: Any,
    dec_path: Path,
    suite: dict[str, Any],
    out_path: Path,
) -> None:
    enc_loaded, dec_loaded = load_typed_models(
        ROOT / "models" / "typed_spec_encoder_v1.safetensors", dec_path
    )
    _ = enc_loaded
    picked = [
        next(t for t in suite["tasks"] if t["id"] == "comp_local_01"),
        next(t for t in suite["tasks"] if t["id"] == "comp_local_07"),
        next(t for t in suite["tasks"] if t["id"] == "comp_imp_01"),
        next(t for t in suite["tasks"] if t["id"] == "comp_imp_05"),
    ]
    rows_out: list[dict[str, Any]] = []
    with mx.stream(mx.cpu):
        for t in picked:
            pub = list(t["public_cases"])
            f, m = encode_typed_pairs_v2_np(len(t["param_types"]), str(t["result_type"]), pub)
            sid = int(t["sig_id"])
            z, parts = enc.encode_with_parts(
                mx.array(f[None, :, :]), mx.array(m[None, :]), mx.array([sid], dtype=mx.int32)
            )
            inp = mx.array([[TYPED_BOS_ID]], dtype=mx.int32)
            lg = dec_loaded.forward_logits(
                z,
                mx.array([sid], dtype=mx.int32),
                inp,
                parts=parts,
                part_mask=mx.array(m[None, :MAX_TYPED_PREFIX_PARTS]),
            )[0, 0]
            mx.eval(z, parts, lg)
            n_act = min(len(pub), MAX_TYPED_PREFIX_PARTS)
            rows_out.append(
                {
                    "id": t["id"],
                    "kind": t["kind"],
                    "sig_id": sid,
                    "param_types": t["param_types"],
                    "result_type": t["result_type"],
                    "helpers": t["helpers"],
                    "imports": t["imports"],
                    "public_cases": pub,
                    "z": [round(float(x), 6) for x in z[0].tolist()],
                    "parts": [[round(float(x), 6) for x in p] for p in parts[0, :n_act].tolist()],
                    "mlx_step0_logits": [round(float(x), 6) for x in lg.tolist()],
                }
            )
    write_clean_json(
        out_path,
        {
            "schema_version": 1,
            "vocab_size": TYPED_VOCAB_SIZE,
            "decoder": "models/typed_decoder_v3.safetensors",
            "cases": rows_out,
        },
    )


def _eval_compositional_suite(
    binary: Path,
    suite: dict[str, Any],
    *,
    workers: int = 6,
) -> dict[str, Any]:
    tasks = list(suite["tasks"])

    def _eval_one(mc: ManifoldClient, _idx: int, t: dict[str, Any]) -> dict[str, Any]:
        t0 = time.perf_counter()
        try:
            synth_kwargs: dict[str, Any] = {
                "typed_cases": list(t["public_cases"]),
                "param_types": list(t["param_types"]),
                "result_type": str(t["result_type"]),
                "effort": "thorough",
                "budget_ms": 2500,
            }
            if t["helpers"]:
                synth_kwargs["helpers"] = list(t["helpers"])
            if t["imports"]:
                synth_kwargs["imports"] = list(t["imports"])
                synth_kwargs["link_builtin"] = True
            res = mc.synth(**synth_kwargs)
        except Exception:
            res = {}
        dt_ms = (time.perf_counter() - t0) * 1000.0
        mod = res.get("module") if isinstance(res, dict) else None
        pub_ok = bool(res.get("solved_cases", False)) if isinstance(mod, dict) else False
        hid_ok = False
        used_comp = False
        if isinstance(mod, dict):
            hid_ok = _check_hidden_cases(mc, mod, list(t["hidden_cases"]))
            body_ops = {
                str(ins.get("op", ""))
                for ins in mod.get("func", {}).get("body", [])
                if isinstance(ins, dict)
            }
            if t["kind"] == "call_local":
                used_comp = "call_local" in body_ops
            else:
                used_comp = "call_import" in body_ops
        return {
            "id": t["id"],
            "kind": t["kind"],
            "pub_ok": pub_ok,
            "hid_ok": hid_ok,
            "used_comp_op": used_comp,
            "ms": round(dt_ms, 2),
        }

    rows = parallel_eval_tasks(
        tasks, _eval_one, client_factory=lambda: ManifoldClient(binary=binary), max_workers=workers
    )
    local_rows = [r for r in rows if r["kind"] == "call_local"]
    imp_rows = [r for r in rows if r["kind"] == "call_import"]
    return {
        "schema_version": 1,
        "suite": "CompositionalBench_v1",
        "tasks": len(rows),
        "solved_public": sum(1 for r in rows if r["pub_ok"]),
        "solved_hidden": sum(1 for r in rows if r["hid_ok"]),
        "used_compositional_op": sum(1 for r in rows if r["used_comp_op"]),
        "call_local_solved": sum(1 for r in local_rows if r["hid_ok"]),
        "call_local_total": len(local_rows),
        "call_import_solved": sum(1 for r in imp_rows if r["hid_ok"]),
        "call_import_total": len(imp_rows),
        "median_ms": round(float(np.median([r["ms"] for r in rows])) if rows else 0.0, 2),
        "per_task": rows,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Train compositional 93-token `typed_decoder_v3`.")
    parser.add_argument("--binary", type=Path, default=ROOT / "target" / "release" / "manifold")
    parser.add_argument(
        "--corpus-dir", type=Path, default=ROOT / "mlx" / "data" / "typed_corpus_v5"
    )
    parser.add_argument("--suite", type=Path, default=SUITE_PATH)
    parser.add_argument("--epochs", type=int, default=10)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--lr", type=float, default=1.0e-4)
    parser.add_argument(
        "--out-dec", type=Path, default=ROOT / "models" / "typed_decoder_v3.safetensors"
    )
    parser.add_argument(
        "--out-fixture",
        type=Path,
        default=ROOT / "benchmarks" / "fixtures" / "typed_decoder_v3_parity.json",
    )
    parser.add_argument(
        "--out-report",
        type=Path,
        default=ROOT / "benchmarks" / "results" / "compositional_bench_v1_results.json",
    )
    parser.add_argument(
        "--eval-only",
        action="store_true",
        help="Skip training; regenerate parity fixture and evaluate existing typed_decoder_v3.",
    )
    args = parser.parse_args()

    t0 = time.perf_counter()
    suite = build_compositional_suite(args.binary, args.suite)
    print(f"Suite {suite['name']} ready ({suite['task_count']} tasks) -> {args.suite}")

    if args.eval_only:
        enc, _ = load_typed_models(
            ROOT / "models" / "typed_spec_encoder_v1.safetensors",
            args.out_dec,
        )
        _emit_v3_parity_fixture(enc, args.out_dec, suite, args.out_fixture)
        comp_rep = _eval_compositional_suite(args.binary, suite)
        comp_rep["elapsed_s"] = round(time.perf_counter() - t0, 2)
        write_clean_json(args.out_report, comp_rep)
        print(
            f"CompositionalBench_v1: hidden={comp_rep['solved_hidden']}/{comp_rep['tasks']} "
            f"(call_local={comp_rep['call_local_solved']}/{comp_rep['call_local_total']}, "
            f"call_import={comp_rep['call_import_solved']}/{comp_rep['call_import_total']}, "
            f"comp_ops={comp_rep['used_compositional_op']}/{comp_rep['tasks']}, "
            f"median={comp_rep['median_ms']}ms)"
        )
        return

    comp_rows = _generate_compositional_train_rows(suite)
    corpus_by_cat, comp_by_cat, _ = _load_training_pools(args.corpus_dir, max_corpus_per_cat=2500)
    leaf_rows: list[dict[str, Any]] = []
    for lst in list(corpus_by_cat.values()) + list(comp_by_cat.values()):
        leaf_rows.extend(lst)

    for r in comp_rows:
        r["_is_leaf"] = 0.0
    for r in leaf_rows:
        r["_is_leaf"] = 1.0
    rng = random.Random(3001)
    rng.shuffle(comp_rows)
    rng.shuffle(leaf_rows)
    val_rows = comp_rows[: min(240, len(comp_rows) // 8)] + leaf_rows[:300]
    train_comp = comp_rows[min(240, len(comp_rows) // 8) :]
    train_leaf = leaf_rows[300:]

    enc, dec_v2 = load_typed_models(
        ROOT / "models" / "typed_spec_encoder_v1.safetensors",
        ROOT / "models" / "typed_decoder_v2.safetensors",
    )
    dec_v3 = TypedProgramTransformerCaftV2(vocab_size=TYPED_VOCAB_SIZE)
    _warm_start_v3_from_v2(ROOT / "models" / "typed_decoder_v2.safetensors", dec_v3)

    all_train = train_comp + train_leaf
    for i, r in enumerate(all_train):
        r["_t_idx"] = i
    print(
        f"Precomputing frozen CAFT v2 teachers for {len(all_train)} train "
        f"({len(train_comp)} comp + {len(train_leaf)} leaf) & {len(val_rows)} val rows..."
    )
    t_z, t_parts, t_pm = precompute_typed_teacher(all_train, enc, num_slots=MAX_TYPED_PREFIX_PARTS)
    vz, vp, vpm = precompute_typed_teacher(val_rows, enc, num_slots=MAX_TYPED_PREFIX_PARTS)

    comp_per_ep = 900
    leaf_per_ep = 5100
    steps_per_ep = max(1, (comp_per_ep + leaf_per_ep) // args.batch_size)
    total_steps = args.epochs * steps_per_ep
    warmup = max(1, min(steps_per_ep, total_steps // 10))
    lr_sched = optim.join_schedules(
        [
            optim.linear_schedule(args.lr * 0.05, args.lr, warmup),
            optim.cosine_decay(args.lr, max(1, total_steps - warmup), end=args.lr * 0.05),
        ],
        [warmup],
    )
    opt = optim.AdamW(learning_rate=lr_sched, weight_decay=0.0)

    def loss_fn(
        m: TypedProgramTransformerCaftV2,
        z: mx.array,
        parts: mx.array,
        pmask: mx.array,
        sigs: mx.array,
        inp: mx.array,
        tgt: mx.array,
        is_leaf: mx.array,
    ) -> mx.array:
        logits = m.forward_logits(z, sigs, inp, parts=parts, part_mask=pmask)
        mask = (tgt != TYPED_PAD_ID).astype(mx.float32)
        l_ce = mx.sum(nn.losses.cross_entropy(logits, tgt, reduction="none") * mask) / mx.maximum(
            mx.sum(mask), 1.0
        )
        v2_logits = mx.stop_gradient(
            dec_v2.forward_logits(z, sigs, inp, parts=parts, part_mask=pmask)
        )
        leaf_tok_mask = (mask * is_leaf[:, None])[:, :, None]
        l_kd = mx.sum(
            ((logits[:, :, :TYPED_VOCAB_SIZE_V2] - v2_logits) ** 2) * leaf_tok_mask
        ) / mx.maximum(mx.sum(leaf_tok_mask) * float(TYPED_VOCAB_SIZE_V2), 1.0)
        return l_ce + 0.5 * l_kd

    val_and_grad = nn.value_and_grad(dec_v3, loss_fn)
    state = [dec_v3.state, opt.state]

    def _eager_step(
        z: mx.array,
        parts: mx.array,
        pmask: mx.array,
        sigs: mx.array,
        inp: mx.array,
        tgt: mx.array,
        is_leaf: mx.array,
    ) -> mx.array:
        loss, grads = val_and_grad(dec_v3, z, parts, pmask, sigs, inp, tgt, is_leaf)
        grads, _ = optim.clip_grad_norm(grads, max_norm=1.0)
        opt.update(dec_v3, grads)
        return loss

    _compiled_step = mx.compile(_eager_step, inputs=state, outputs=state)

    def _eval_val() -> tuple[float, float]:
        comp_hits, comp_tot = 0, 0
        leaf_hits, leaf_tot = 0, 0
        n_comp_val = min(240, len(comp_rows) // 8)
        for s in range(0, len(val_rows), 64):
            sub = val_rows[s : s + 64]
            e = min(len(val_rows), s + 64)
            z = mx.array(vz[s:e], dtype=mx.float32)
            parts = mx.array(vp[s:e], dtype=mx.float32)
            pmask = mx.array(vpm[s:e], dtype=mx.float32)
            sigs = mx.array([r["sig_id"] for r in sub], dtype=mx.int32)
            max_len = max(len(r["ids"]) for r in sub)
            inp = np.zeros((len(sub), max_len), dtype=np.int32)
            tgt = np.zeros((len(sub), max_len), dtype=np.int32)
            for i, r in enumerate(sub):
                ids = r["ids"]
                inp[i, 0] = TYPED_BOS_ID
                if len(ids) > 1:
                    inp[i, 1 : len(ids)] = ids[:-1]
                tgt[i, : len(ids)] = ids
            lg = dec_v3.forward_logits(z, sigs, mx.array(inp), parts=parts, part_mask=pmask)
            mx.eval(lg)
            preds = np.argmax(np.array(lg), axis=-1)
            for i in range(len(sub)):
                valid = tgt[i] != TYPED_PAD_ID
                h = int(np.sum((preds[i] == tgt[i]) & valid))
                tot = int(np.sum(valid))
                if s + i < n_comp_val:
                    comp_hits += h
                    comp_tot += tot
                else:
                    leaf_hits += h
                    leaf_tot += tot
        return comp_hits / max(comp_tot, 1), leaf_hits / max(leaf_tot, 1)

    best_score = -1.0
    best_w: list[tuple[str, mx.array]] = []
    for epoch in range(1, args.epochs + 1):
        ep_items = rng.choices(train_comp, k=comp_per_ep) + rng.choices(train_leaf, k=leaf_per_ep)
        rng.shuffle(ep_items)
        tot_loss = 0.0
        n_b = 0
        for s in range(0, len(ep_items), args.batch_size):
            batch = ep_items[s : s + args.batch_size]
            if len(batch) < args.batch_size:
                continue
            idxs = np.asarray([int(r["_t_idx"]) for r in batch], dtype=np.int64)
            raw_len = max(len(r["ids"]) for r in batch)
            tok_len = 16 if raw_len <= 16 else (32 if raw_len <= 32 else 48)
            inp = np.zeros((len(batch), tok_len), dtype=np.int32)
            tgt = np.zeros((len(batch), tok_len), dtype=np.int32)
            for i, r in enumerate(batch):
                ids = r["ids"]
                inp[i, 0] = TYPED_BOS_ID
                if len(ids) > 1:
                    inp[i, 1 : len(ids)] = ids[:-1]
                tgt[i, : len(ids)] = ids
            loss = _compiled_step(
                mx.array(t_z[idxs], dtype=mx.float32),
                mx.array(t_parts[idxs], dtype=mx.float32),
                mx.array(t_pm[idxs], dtype=mx.float32),
                mx.array([r["sig_id"] for r in batch], dtype=mx.int32),
                mx.array(inp),
                mx.array(tgt),
                mx.array([float(r["_is_leaf"]) for r in batch], dtype=mx.float32),
            )
            mx.eval(dec_v3.parameters(), opt.state, loss)
            tot_loss += float(loss.item())
            n_b += 1

        if epoch == 1 or epoch % 5 == 0 or epoch == args.epochs:
            c_acc, l_acc = _eval_val()
            sc = 0.25 * c_acc + 0.75 * l_acc
            mark = ""
            if sc > best_score:
                best_score = sc
                flat = _flatten_params(dec_v3.parameters())
                mx.eval(*flat.values())
                best_w = [(k, mx.array(v)) for k, v in flat.items()]
                mark = " [best]"
            print(
                f"[CompositionalV3] ep {epoch:2d}/{args.epochs}: loss={tot_loss / max(n_b, 1):.4f} "
                f"comp_tok={c_acc:.4f} leaf_tok={l_acc:.4f}{mark}"
            )

    if best_w:
        dec_v3.load_weights(best_w)
        mx.eval(dec_v3.parameters())

    meta = {k: str(v) for k, v in dec_v3.cfg.items()}
    save_safetensors(_flatten_params(dec_v3.parameters()), args.out_dec, metadata=meta, dtype="f32")
    quantize_file_hybrid_f16(args.out_dec)
    update_model_manifest(ROOT)

    _emit_v3_parity_fixture(enc, args.out_dec, suite, args.out_fixture)
    c_final, l_final = _eval_val()
    comp_rep = _eval_compositional_suite(args.binary, suite)
    comp_rep["val_comp_tok_acc"] = round(c_final, 4)
    comp_rep["val_leaf_tok_acc"] = round(l_final, 4)
    comp_rep["elapsed_s"] = round(time.perf_counter() - t0, 2)
    write_clean_json(args.out_report, comp_rep)
    print(
        f"CompositionalBench_v1: hidden={comp_rep['solved_hidden']}/{comp_rep['tasks']} "
        f"(call_local={comp_rep['call_local_solved']}/{comp_rep['call_local_total']}, "
        f"call_import={comp_rep['call_import_solved']}/{comp_rep['call_import_total']}, "
        f"comp_ops={comp_rep['used_compositional_op']}/{comp_rep['tasks']}, "
        f"median={comp_rep['median_ms']}ms)"
    )


if __name__ == "__main__":
    main()
