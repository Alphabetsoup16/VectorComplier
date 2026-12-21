#!/usr/bin/env python3
"""Train dedicated `layer_end=20` `BackboneVocabResultProjector` locally on Apple Silicon MLX (`$0`).

Reuses `_build_train_dataset`, `_build_two_span_dataset`, and `_train_adapter_mlx` from
`benchmarks/interleaved_readout_v33/run_bench.py` at `layer_end=20` so `H_20` gate, `H_20`
extractor, `H_20` 160-token Wasm head, and `H_20` readout ALL share one `0..20` lower pass!
"""

from __future__ import annotations

import json
import random
import subprocess
import sys
import time
from collections import defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
if str(ROOT / "sdk" / "python") not in sys.path:
    sys.path.insert(0, str(ROOT / "sdk" / "python"))

from vectorcompiler import BackboneVocabResultProjector, MlxQwenResidualBackend  # noqa: E402

from benchmarks.interleaved_readout_v33.run_bench import (  # noqa: E402
    RANK,
    _build_train_dataset,
    _build_two_span_dataset,
    _train_adapter_mlx,
)

MODEL_DIR = Path("/tmp/vc-cache/qwen3-14b-4bit")
V33_PROJ = Path("/tmp/vc-cache/v33/qwen3_14b_v33_vocab_result_projector.safetensors")
OUT_PROJ = Path("/tmp/vc-cache/v40/qwen3_14b_v40_h20_vocab_result_projector.safetensors")
OUT_JSON = Path("/tmp/vc-cache/v40/h20_projector_summary.json")

PROBES_30 = [
    ("Compute 19 + 23.", "42"),
    ("Compute 100 - 37.", "63"),
    ("Compute 12 * 11.", "132"),
    ("Compute 5 - 19.", "-14"),
    ("Compute 0 - 1024.", "-1024"),
    ("Compute 999 * 999.", "998001"),
    ("Compute 0.", "0"),
    ("Compute 1.", "1"),
    ("Compute 1234567.", "1234567"),
    ("Compute -777.", "-777"),
    ("Compute 16 + 15 in hex.", "0x1f"),
    ("Compute 255 in hex.", "0xff"),
    ("Compute 4096 in hex.", "0x1000"),
    ("Compute 42 in hex.", "0x2a"),
    ("Compute 10 + 6 in hex.", "0x10"),
    ("Compute 65535 in hex.", "0xffff"),
    ("Is 9 > 4? Answer true or false.", "true"),
    ("Is 2 > 10? Answer true or false.", "false"),
    ("Is 7 == 7? Answer true or false.", "true"),
    ("Is 7 == 8? Answer true or false.", "false"),
    ("Is 100 <= 50? Answer true or false.", "false"),
    ("Is 12 >= 12? Answer true or false.", "true"),
    ("Return JSON object for 11 * 12 with even flag.", '{"value":132,"even":true}'),
    ("Return JSON object for 11 * 13 with even flag.", '{"value":143,"even":false}'),
    ("Return JSON object for 50 + 50 with even flag.", '{"value":100,"even":true}'),
    ("Return JSON object for 7 + 8 with even flag.", '{"value":15,"even":false}'),
    ("Return JSON object for 0 with even flag.", '{"value":0,"even":true}'),
    ("Return JSON object for -5 with even flag.", '{"value":-5,"even":false}'),
    ("Compute 48 + 52.", "100"),
    ("Compute 2^10.", "1024"),
]


def _stratify_rows(
    rows: list[tuple[str, str]], rng: random.Random, cap: int = 340
) -> list[tuple[str, str]]:
    buckets: dict[str, list[tuple[str, str]]] = defaultdict(list)
    for pr, pay in rows:
        if pay.startswith("{"):
            b = "json"
        elif pay.startswith("0x"):
            b = "hex"
        elif pay in ("true", "false"):
            b = "bool"
        elif pay.startswith("["):
            b = "list"
        elif pay.startswith("-"):
            b = "neg"
        elif "." in pay and pay.rstrip(".").lstrip("-").isdigit():
            b = "float"
        else:
            b = "int"
        buckets[b].append((pr, pay))
    for v in buckets.values():
        rng.shuffle(v)
    selected: list[tuple[str, str]] = []
    # Balance strongly across hex, bool, json, neg, int
    quotas = {"int": 90, "neg": 50, "hex": 65, "bool": 45, "json": 65, "list": 15, "float": 10}
    for k, q in quotas.items():
        selected.extend(buckets.get(k, [])[:q])
    rng.shuffle(selected)
    return selected[:cap]


def main() -> None:
    t0 = time.perf_counter()
    rng = random.Random(4020)
    backend = MlxQwenResidualBackend(
        MODEL_DIR,
        layer_start=16,
        layer_end=20,
        max_enc_len=96,
        load_upper_tail=True,
    )
    try:
        _ = backend.extract_mid_pair("warmup prompt")
        # Warm-start from v33 trained projector so optimization converges in fewer epochs!
        proj = (
            BackboneVocabResultProjector.load(V33_PROJ)
            if V33_PROJ.is_file()
            else BackboneVocabResultProjector.identity_init(
                d_model=5120, rank=RANK, source_model="Qwen/Qwen3-14B"
            )
        )
        proj.source_model = "Qwen/Qwen3-14B-h20"

        all_rows = _build_train_dataset(rng)
        train_rows = _stratify_rows(all_rows, rng, cap=340)
        # Ensure explicit short bool & hex edge cases are covered (disjoint from probes!)
        train_rows.extend(
            [
                ("Is 31 > 12? Answer true or false.\nResult:", "true"),
                ("Is 12 > 31? Answer true or false.\nResult:", "false"),
                ("Is 88 == 88? Answer true or false.\nResult:", "true"),
                ("Is 88 == 89? Answer true or false.\nResult:", "false"),
                ("Compute 14 + 3 in hex.\nResult:", "0x11"),
                ("Compute 200 + 40 in hex.\nResult:", "0xf0"),
                ("Compute 256 + 15 in hex.\nResult:", "0x10f"),
                ("Compute 32767 in hex.\nResult:", "0x7fff"),
                ("Compute 0 - 42.\nResult:", "-42"),
                ("Compute 9876543.\nResult:", "9876543"),
                (
                    "Return JSON object for 13 * 14 with even flag.\nResult:",
                    '{"value":182,"even":true}',
                ),
                (
                    "Return JSON object for 13 * 15 with even flag.\nResult:",
                    '{"value":195,"even":false}',
                ),
                (
                    "Return JSON object for 0 * 9 with even flag.\nResult:",
                    '{"value":0,"even":true}',
                ),
                (
                    "Return JSON object for -7 * 3 with even flag.\nResult:",
                    '{"value":-21,"even":false}',
                ),
            ]
        )
        two_span_rows = _build_two_span_dataset(rng, n_pairs=40)
        print(
            f"Training H_20 BackboneVocabResultProjector on {len(train_rows)} 1-span + {len(two_span_rows)} 2-span rows (epochs=5)...",
            flush=True,
        )
        hist = _train_adapter_mlx(
            backend,
            proj,
            train_rows,
            two_span_rows,
            epochs=5,
            lr_max=1.2e-3,
            lr_min=8e-5,
            grad_accum=8,
            stop_weight=2.5,
        )
        OUT_PROJ.parent.mkdir(parents=True, exist_ok=True)
        proj.save(OUT_PROJ, dtype="float32")

        # Verify on 30-payload probe
        proj_rt = BackboneVocabResultProjector.load(OUT_PROJ)
        ok = 0
        misses = []
        for prompt, payload in PROBES_30:
            protos = backend.extract_layer_split_token_prototypes(f" ⟦{payload}⟧")
            inj = proj_rt.project_prototypes(protos)
            ro = backend.stream_interleaved_readout(
                f"{prompt}\nResult:",
                injected_tokens=inj,
                max_new_tokens=24,
                stop_token_ids=(198,),
            )
            got = str(ro.get("text") or "").strip()
            if got == payload:
                ok += 1
            else:
                misses.append({"want": payload, "got": got})
        res = {
            "layer_split": 20,
            "bytes": OUT_PROJ.stat().st_size,
            "train_1span": len(train_rows),
            "train_2span": len(two_span_rows),
            "history": hist,
            "probe_exact": f"{ok}/{len(PROBES_30)}",
            "probe_ok": ok,
            "misses": misses,
            "elapsed_seconds": round(time.perf_counter() - t0, 2),
        }
        OUT_JSON.write_text(json.dumps(res, indent=2) + "\n", encoding="utf-8")
        print(json.dumps(res, indent=2), flush=True)
    finally:
        backend.close()

    py_hf = "/opt/homebrew/Cellar/hf/2.8.0/libexec/bin/python"
    subprocess.run(
        [
            py_hf,
            "-c",
            (
                "from huggingface_hub import HfApi; api = HfApi(); "
                "api.upload_file("
                "path_or_fileobj='/tmp/vc-cache/v40/qwen3_14b_v40_h20_vocab_result_projector.safetensors', "
                "path_in_repo='qwen3_14b_v40_h20_vocab_result_projector.safetensors', "
                "repo_id='swolf616/vectorcompiler-v13', repo_type='model', "
                "commit_message='feat(v40): dedicated H_20 BackboneVocabResultProjector trained locally on MLX')"
            ),
        ],
        check=True,
    )
    print("Uploaded H_20 projector to swolf616/vectorcompiler-v13!", flush=True)


if __name__ == "__main__":
    main()
