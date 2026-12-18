#!/usr/bin/env python3
"""Benchmark closed-loop latent execution feedback on `PromptLatentBench_v1` via binary `LatentSession`."""

from __future__ import annotations

import argparse
import sys
import time
from collections import Counter
from pathlib import Path
from typing import Any

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT / "mlx") not in sys.path:
    sys.path.insert(0, str(ROOT / "mlx"))
if str(ROOT / "sdk" / "python") not in sys.path:
    sys.path.insert(0, str(ROOT / "sdk" / "python"))

from eval_typed_v1 import _check_hidden_cases  # noqa: E402
from vc_mlx import parallel_eval_tasks, write_clean_json  # noqa: E402
from vectorcompiler import LatentSession, ManifoldClient  # noqa: E402


class _DualClient:
    """Paired binary `LatentSession` + `ManifoldClient` per parallel eval worker."""

    def __init__(self, binary: Path, use_latent: bool) -> None:
        self._mcp = ManifoldClient(binary=binary)
        self._latent = LatentSession(binary=binary) if use_latent else None

    def __enter__(self) -> _DualClient:
        self._mcp.__enter__()
        if self._latent is not None:
            self._latent.__enter__()
        return self

    def __exit__(self, *exc: object) -> None:
        if self._latent is not None:
            self._latent.__exit__(*exc)
        self._mcp.__exit__(*exc)

    @property
    def mcp(self) -> ManifoldClient:
        return self._mcp

    @property
    def latent(self) -> LatentSession | None:
        return self._latent


def _run_mode(
    binary: Path,
    tasks: list[dict[str, Any]],
    seqs_f16: list[np.ndarray],
    *,
    mode_name: str,
    n_public: int,
    use_hidden_states: bool,
    resampler_path: Path,
    workers: int,
) -> dict[str, Any]:
    def _eval_one(
        pair: _DualClient, idx: int, t: dict[str, Any]
    ) -> tuple[bool, bool, bool, str | None, float]:
        all_cases = list(t["hidden_cases"])
        pub_cases = all_cases[:n_public]
        hid_cases = all_cases[n_public:] if n_public > 0 else all_cases

        common_kwargs: dict[str, Any] = {
            "param_types": list(t["param_types"]),
            "result_type": str(t["result_type"]),
            "locals": list(t["locals"]) if t.get("locals") else None,
            "memory_pages": t.get("memory_pages"),
            "effort": "thorough",
            "budget_ms": 2000,
        }
        if pub_cases:
            common_kwargs["typed_cases"] = pub_cases

        t0 = time.perf_counter()
        try:
            if use_hidden_states:
                assert pair.latent is not None
                out = pair.latent.synth(
                    seqs_f16[idx],
                    dtype="f16",
                    adapter_weights=str(resampler_path),
                    **common_kwargs,
                )
                res = out.get("result") or {}
            else:
                res = pair.mcp.synth(**common_kwargs)
        except Exception:
            res = {}
        dt_ms = (time.perf_counter() - t0) * 1000.0

        mod = res.get("module") if isinstance(res, dict) else None
        if not isinstance(mod, dict):
            return False, False, False, None, dt_ms
        strat = str(res.get("link_strategy") or "unknown")
        pub_ok = bool(res.get("solved_cases", True))
        hid_ok = _check_hidden_cases(pair.mcp, mod, hid_cases)
        return True, pub_ok, hid_ok, strat, dt_ms

    outcomes = parallel_eval_tasks(
        tasks,
        _eval_one,
        client_factory=lambda: _DualClient(binary, use_hidden_states),
        max_workers=workers,
    )

    solved_all = sum(1 for _, _, h, _, _ in outcomes if h)
    solved_public = sum(1 for _, p, _, _, _ in outcomes if p)
    valid_wasm = sum(1 for v, _, _, _, _ in outcomes if v)
    latencies = [dt for _, _, _, _, dt in outcomes]
    strategies: Counter[str] = Counter(s for _, _, _, s, _ in outcomes if s is not None)

    return {
        "mode": mode_name,
        "tasks": len(tasks),
        "public_cases": n_public,
        "heldout_cases": len(tasks[0]["hidden_cases"]) - n_public if n_public > 0 else 6,
        "valid_wasm": valid_wasm,
        "solved_public": solved_public if n_public > 0 else None,
        "solved_heldout": solved_all,
        "heldout_rate": round(solved_all / max(len(tasks), 1), 4),
        "median_ms": round(float(np.median(latencies)) if latencies else 0.0, 2),
        "mean_ms": round(float(np.mean(latencies)) if latencies else 0.0, 2),
        "code_tokens_emitted": 0,
        "strategies": dict(strategies.most_common()),
    }


def main() -> None:
    import json

    parser = argparse.ArgumentParser(
        description="Evaluate closed-loop latent feedback via parallel binary LatentSession"
    )
    parser.add_argument("--binary", type=Path, default=ROOT / "target" / "release" / "manifold")
    parser.add_argument(
        "--resampler",
        type=Path,
        default=ROOT / "models" / "latent_resampler_v1.safetensors",
    )
    parser.add_argument("--npz", type=Path, default=Path("/tmp/vc-cache/plb-h12.npz"))
    parser.add_argument("--workers", type=int, default=6)
    parser.add_argument(
        "--out",
        type=Path,
        default=ROOT / "benchmarks" / "results" / "latent_feedback_v2_results.json",
    )
    args = parser.parse_args()

    t_wall = time.perf_counter()
    plb = json.loads(
        (ROOT / "benchmarks" / "prompt_latent_bench_v1" / "suite.json").read_text(encoding="utf-8")
    )
    tasks = list(plb["zero_shot_tasks"])
    npz = np.load(args.npz)
    seqs_f16 = [np.ascontiguousarray(npz[f"zs_{idx}"], dtype="<f2") for idx in range(len(tasks))]

    reports = [
        _run_mode(
            args.binary,
            tasks,
            seqs_f16,
            mode_name="zero_shot_hidden_states",
            n_public=0,
            use_hidden_states=True,
            resampler_path=args.resampler,
            workers=args.workers,
        ),
        _run_mode(
            args.binary,
            tasks,
            seqs_f16,
            mode_name="closed_loop_hidden_states_plus_2cases",
            n_public=2,
            use_hidden_states=True,
            resampler_path=args.resampler,
            workers=args.workers,
        ),
        _run_mode(
            args.binary,
            tasks,
            seqs_f16,
            mode_name="closed_loop_hidden_states_plus_4cases",
            n_public=4,
            use_hidden_states=True,
            resampler_path=args.resampler,
            workers=args.workers,
        ),
        _run_mode(
            args.binary,
            tasks,
            seqs_f16,
            mode_name="io_only_2cases_control",
            n_public=2,
            use_hidden_states=False,
            resampler_path=args.resampler,
            workers=args.workers,
        ),
    ]

    resampler_label = str(
        args.resampler.resolve().relative_to(ROOT.resolve())
        if args.resampler.resolve().is_relative_to(ROOT.resolve())
        else args.resampler.name
    )
    payload = {
        "schema_version": 1,
        "suite": "PromptLatentBench_v1",
        "resampler": resampler_label,
        "transport": "binary_latent_server_f16",
        "workers": args.workers,
        "wall_s": round(time.perf_counter() - t_wall, 2),
        "results": reports,
    }
    write_clean_json(args.out, payload)
    for r in reports:
        print(
            f"{r['mode']:40s} heldout={r['solved_heldout']}/{r['tasks']} "
            f"({100 * r['heldout_rate']:.1f}%) median={r['median_ms']:.1f}ms "
            f"strategies={r['strategies']}"
        )
    print(f"Wall={payload['wall_s']:.2f}s | Saved -> {args.out}")


if __name__ == "__main__":
    main()
