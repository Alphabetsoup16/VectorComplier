#!/usr/bin/env python3
"""Benchmark binary `manifold latent-server` vs compact `hidden_states_f16_b64` vs JSON `hidden_states`."""

from __future__ import annotations

import argparse
import json
import re
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT / "sdk" / "python") not in sys.path:
    sys.path.insert(0, str(ROOT / "sdk" / "python"))

from vectorcompiler import LatentSession, ManifoldClient, encode_f16_b64  # noqa: E402


def _json_req_bytes(tool_name: str, args: dict[str, Any]) -> int:
    msg = {
        "jsonrpc": "2.0",
        "id": 1,
        "method": "tools/call",
        "params": {"name": tool_name, "arguments": args},
    }
    return len(json.dumps(msg, separators=(",", ":")).encode("utf-8"))


def _bin_req_bytes(meta: dict[str, Any], payload_bytes: int) -> int:
    return 4 + len(json.dumps(meta, separators=(",", ":")).encode("utf-8")) + payload_bytes


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Compare JSON, compact f16 b64, and binary latent-server transport"
    )
    parser.add_argument("--binary", type=Path, default=ROOT / "target" / "release" / "manifold")
    parser.add_argument("--repeats", type=int, default=6)
    parser.add_argument(
        "--out",
        type=Path,
        default=ROOT / "benchmarks" / "results" / "latent_transport_v1_results.json",
    )
    args = parser.parse_args()

    fx = json.loads(
        (ROOT / "benchmarks" / "fixtures" / "latent_resampler_parity_v1.json").read_text(
            encoding="utf-8"
        )
    )
    suite = json.loads(
        (ROOT / "benchmarks" / "prompt_latent_bench_v1" / "suite.json").read_text(encoding="utf-8")
    )
    by_prompt = {t["prompt"]: t for t in suite["zero_shot_tasks"]}

    samples: list[dict[str, Any]] = []
    for s in fx["samples"]:
        t = by_prompt[s["prompt"]]
        arr_np = np.asarray(s["hidden_states"], dtype=np.float32)
        arr_f16_bytes = np.ascontiguousarray(arr_np, dtype="<f2").tobytes()
        b64, shape = encode_f16_b64(arr_np)
        samples.append(
            {
                "category": s["category"],
                "prompt": s["prompt"],
                "hs_list": s["hidden_states"],
                "hs_np": arr_np,
                "hs_f16_bytes": arr_f16_bytes,
                "b64": b64,
                "shape": shape,
                "param_types": list(t["param_types"]),
                "result_type": str(t["result_type"]),
                "locals": list(t["locals"]) if t.get("locals") else None,
                "memory_pages": t.get("memory_pages"),
                "public_cases": list(t["hidden_cases"][:2]),
            }
        )

    ping_latencies: list[float] = []
    zs_json_lat: list[float] = []
    zs_b64_lat: list[float] = []
    zs_bin_lat: list[float] = []
    zs_bin_srv: list[float] = []
    fb_json_lat: list[float] = []
    fb_bin_lat: list[float] = []
    fb_bin_srv: list[float] = []

    zs_json_bytes: list[int] = []
    zs_b64_bytes: list[int] = []
    zs_bin_bytes: list[int] = []

    ir_matches_b64 = 0
    ir_matches_bin = 0
    ir_total = len(samples)

    with ManifoldClient(binary=args.binary) as mc, LatentSession(binary=args.binary) as ls:
        # Warmup models cleanly before timing
        s0 = samples[0]
        ref_ir_by_idx: list[str] = []
        for s in samples:
            r_j = mc.synth(
                hidden_states=s["hs_list"],
                param_types=s["param_types"],
                result_type=s["result_type"],
                locals=s["locals"],
                memory_pages=s["memory_pages"],
                effort="fast",
            )
            r_b = mc.synth(
                hidden_states_f16_b64=s["b64"],
                hidden_states_shape=s["shape"],
                param_types=s["param_types"],
                result_type=s["result_type"],
                locals=s["locals"],
                memory_pages=s["memory_pages"],
                effort="fast",
            )
            r_s = ls.synth(
                s["hs_f16_bytes"],
                dtype="f16",
                shape=tuple(s["shape"]),
                param_types=s["param_types"],
                result_type=s["result_type"],
                locals=s["locals"],
                memory_pages=s["memory_pages"],
                effort="fast",
            )
            sha_j = str(r_j["ir_sha256"])
            ref_ir_by_idx.append(sha_j)
            if str(r_b["ir_sha256"]) == sha_j:
                ir_matches_b64 += 1
            if str(r_s["result"]["ir_sha256"]) == sha_j:
                ir_matches_bin += 1

        # Warm closed-loop caches
        mc.synth(
            hidden_states=s0["hs_list"],
            typed_cases=s0["public_cases"],
            param_types=s0["param_types"],
            result_type=s0["result_type"],
            locals=s0["locals"],
            memory_pages=s0["memory_pages"],
            effort="balanced",
        )
        ls.synth(
            s0["hs_f16_bytes"],
            dtype="f16",
            shape=tuple(s0["shape"]),
            typed_cases=s0["public_cases"],
            param_types=s0["param_types"],
            result_type=s0["result_type"],
            locals=s0["locals"],
            memory_pages=s0["memory_pages"],
            effort="balanced",
        )

        # Measure ping IPC floor
        for _ in range(50):
            ping_latencies.append(float(ls.ping()["client_ms"]))

        # Timed zero-shot comparisons across all samples x repeats
        for _ in range(args.repeats):
            for s in samples:
                req_base = {
                    "param_types": s["param_types"],
                    "result_type": s["result_type"],
                    "effort": "fast",
                }
                if s["locals"]:
                    req_base["locals"] = s["locals"]
                if s["memory_pages"] is not None:
                    req_base["memory_pages"] = s["memory_pages"]

                zs_json_bytes.append(
                    _json_req_bytes("manifold_synth", {**req_base, "hidden_states": s["hs_list"]})
                )
                zs_b64_bytes.append(
                    _json_req_bytes(
                        "manifold_synth",
                        {
                            **req_base,
                            "hidden_states_f16_b64": s["b64"],
                            "hidden_states_shape": s["shape"],
                        },
                    )
                )
                zs_bin_bytes.append(
                    _bin_req_bytes(
                        {"op": "synth", "shape": s["shape"], "dtype": "f16", "args": req_base},
                        len(s["hs_f16_bytes"]),
                    )
                )

                t0 = time.perf_counter()
                mc.synth(
                    hidden_states=s["hs_list"],
                    param_types=s["param_types"],
                    result_type=s["result_type"],
                    locals=s["locals"],
                    memory_pages=s["memory_pages"],
                    effort="fast",
                )
                zs_json_lat.append((time.perf_counter() - t0) * 1000.0)

                t0 = time.perf_counter()
                mc.synth(
                    hidden_states_f16_b64=s["b64"],
                    hidden_states_shape=s["shape"],
                    param_types=s["param_types"],
                    result_type=s["result_type"],
                    locals=s["locals"],
                    memory_pages=s["memory_pages"],
                    effort="fast",
                )
                zs_b64_lat.append((time.perf_counter() - t0) * 1000.0)

                rs = ls.synth(
                    s["hs_f16_bytes"],
                    dtype="f16",
                    shape=tuple(s["shape"]),
                    param_types=s["param_types"],
                    result_type=s["result_type"],
                    locals=s["locals"],
                    memory_pages=s["memory_pages"],
                    effort="fast",
                )
                zs_bin_lat.append(float(rs["client_ms"]))
                if rs["server_ms"] is not None:
                    zs_bin_srv.append(float(rs["server_ms"]))

        # Timed closed-loop +2 cases comparison
        for _ in range(3):
            for s in samples:
                t0 = time.perf_counter()
                mc.synth(
                    hidden_states=s["hs_list"],
                    typed_cases=s["public_cases"],
                    param_types=s["param_types"],
                    result_type=s["result_type"],
                    locals=s["locals"],
                    memory_pages=s["memory_pages"],
                    effort="balanced",
                )
                fb_json_lat.append((time.perf_counter() - t0) * 1000.0)

                rf = ls.synth(
                    s["hs_f16_bytes"],
                    dtype="f16",
                    shape=tuple(s["shape"]),
                    typed_cases=s["public_cases"],
                    param_types=s["param_types"],
                    result_type=s["result_type"],
                    locals=s["locals"],
                    memory_pages=s["memory_pages"],
                    effort="balanced",
                )
                assert rf["z_prior"] is not None and len(rf["z_prior"]) == 256
                assert rf["z_spec"] is not None and len(rf["z_spec"]) == 256
                assert rf["z_obs"] is not None and len(rf["z_obs"]) == 256
                fb_bin_lat.append(float(rf["client_ms"]))
                if rf["server_ms"] is not None:
                    fb_bin_srv.append(float(rf["server_ms"]))

    mean_json_bytes = float(np.mean(zs_json_bytes))
    mean_b64_bytes = float(np.mean(zs_b64_bytes))
    mean_bin_bytes = float(np.mean(zs_bin_bytes))

    zs_json_med = float(np.median(zs_json_lat))
    zs_b64_med = float(np.median(zs_b64_lat))
    zs_bin_med = float(np.median(zs_bin_lat))

    fb_json_med = float(np.median(fb_json_lat))
    fb_bin_med = float(np.median(fb_bin_lat))

    report = {
        "schema_version": 1,
        "protocol": "latent_bin_v1",
        "fixture": "benchmarks/fixtures/latent_resampler_parity_v1.json",
        "samples": len(samples),
        "repeats": args.repeats,
        "ir_exact_agreement": {
            "f16_b64_vs_json": f"{ir_matches_b64}/{ir_total}",
            "binary_f16_vs_json": f"{ir_matches_bin}/{ir_total}",
            "f16_b64_rate": round(ir_matches_b64 / max(ir_total, 1), 4),
            "binary_f16_rate": round(ir_matches_bin / max(ir_total, 1), 4),
        },
        "ipc_ping": {
            "calls": len(ping_latencies),
            "median_ms": round(float(np.median(ping_latencies)), 3),
            "mean_ms": round(float(np.mean(ping_latencies)), 3),
        },
        "zero_shot_fast": {
            "json_hidden_states": {
                "median_ms": round(zs_json_med, 2),
                "mean_ms": round(float(np.mean(zs_json_lat)), 2),
                "mean_request_bytes": round(mean_json_bytes, 1),
            },
            "json_f16_b64": {
                "median_ms": round(zs_b64_med, 2),
                "mean_ms": round(float(np.mean(zs_b64_lat)), 2),
                "mean_request_bytes": round(mean_b64_bytes, 1),
                "wire_reduction_vs_json": round(mean_json_bytes / max(mean_b64_bytes, 1.0), 2),
                "speedup_vs_json": round(zs_json_med / max(zs_b64_med, 1e-6), 2),
            },
            "binary_latent_server_f16": {
                "median_ms": round(zs_bin_med, 2),
                "mean_ms": round(float(np.mean(zs_bin_lat)), 2),
                "server_median_ms": round(float(np.median(zs_bin_srv)), 2),
                "mean_request_bytes": round(mean_bin_bytes, 1),
                "wire_reduction_vs_json": round(mean_json_bytes / max(mean_bin_bytes, 1.0), 2),
                "speedup_vs_json": round(zs_json_med / max(zs_bin_med, 1e-6), 2),
            },
        },
        "closed_loop_2cases_balanced": {
            "json_hidden_states": {
                "median_ms": round(fb_json_med, 2),
                "mean_ms": round(float(np.mean(fb_json_lat)), 2),
            },
            "binary_latent_server_f16": {
                "median_ms": round(fb_bin_med, 2),
                "mean_ms": round(float(np.mean(fb_bin_lat)), 2),
                "server_median_ms": round(float(np.median(fb_bin_srv)), 2),
                "speedup_vs_json": round(fb_json_med / max(fb_bin_med, 1e-6), 2),
            },
        },
    }
    raw = json.dumps(report, indent=2) + "\n"
    if re.search(r"/(Users|home)/", raw):
        raise ValueError("Refusing to write results containing host path")
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(raw, encoding="utf-8")
    print(raw)


if __name__ == "__main__":
    main()
