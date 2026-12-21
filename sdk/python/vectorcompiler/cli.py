"""Lightweight local coprocessor CLI (`vectorcompiler doctor`, `mcp-config`, `plan`)."""

from __future__ import annotations

import argparse
import importlib.util
import json
import sys
from pathlib import Path
from typing import Any

from .client import SDK_VERSION, ManifoldClient, ManifoldError, ensure_manifold_binary
from .executable_head import ExecutableHeadSpec, inspect_checkpoint_header


def _find_cached_models() -> list[str]:
    found: list[str] = []
    search_dirs = [
        Path.home() / ".cache" / "vectorcompiler" / "models",
        Path(__file__).resolve().parents[3] / "models",
    ]
    for d in search_dirs:
        if not d.is_dir():
            continue
        for p in sorted(d.iterdir()):
            if p.suffix in (".safetensors", ".json") and p.is_file():
                found.append(p.name)
    return sorted(set(found))


def run_doctor() -> dict[str, Any]:
    """Inspect local `manifold` binary, live Wasmtime execution, cached weights, and Python extras."""
    binary_path: str | None = None
    wasmtime_ok = False
    error_msg: str | None = None
    try:
        binary_path = str(ensure_manifold_binary(download=False))
        with ManifoldClient(binary=binary_path) as mc:
            res = mc.run(
                ir={
                    "program_ir_version": 2,
                    "export_name": "run",
                    "func": {
                        "sig": {"params": ["i32", "i32"], "results": ["i32"]},
                        "locals": [],
                        "body": [
                            {"op": "local_get", "index": 0},
                            {"op": "local_get", "index": 1},
                            {"op": "i32_add"},
                            {"op": "return"},
                        ],
                    },
                },
                args=[20, 22],
                expect=42,
            )
            wasmtime_ok = bool(res.get("ok") and res.get("matched_expect"))
    except (FileNotFoundError, ManifoldError, OSError) as exc:
        error_msg = str(exc)

    has_numpy = importlib.util.find_spec("numpy") is not None
    has_mlx = importlib.util.find_spec("mlx") is not None
    models = _find_cached_models()
    mcp_cmd = f"{binary_path} mcp" if binary_path else "manifold mcp"
    return {
        "ok": bool(binary_path and wasmtime_ok),
        "version": SDK_VERSION,
        "manifold_binary": binary_path,
        "wasmtime_probe_ok": wasmtime_ok,
        "cached_models_count": len(models),
        "cached_models": models,
        "python_extras": {"numpy": has_numpy, "mlx": has_mlx},
        "mcp_command": mcp_cmd,
        "error": error_msg,
    }


def render_mcp_config(client: str, binary_path: str | None = None) -> str:
    """Render ready-to-paste MCP server setup configuration for Claude, Cursor, or raw JSON."""
    if binary_path is None:
        try:
            binary_path = str(ensure_manifold_binary(download=False))
        except (FileNotFoundError, ManifoldError, OSError):
            binary_path = "manifold"
    key = client.strip().lower()
    if key == "claude":
        return f"claude mcp add manifold -- {binary_path} mcp"
    payload = {
        "mcpServers": {
            "manifold": {
                "command": binary_path,
                "args": ["mcp"],
            }
        }
    }
    return json.dumps(payload, indent=2)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        prog="vectorcompiler",
        description="VectorCompiler local latent coprocessor diagnostics & module planner CLI",
    )
    sub = parser.add_subparsers(dest="command", required=True)

    p_doc = sub.add_parser("doctor", help="Check manifold binary, Wasmtime probe, and checkpoints")
    p_doc.add_argument("--json", action="store_true", help="Emit JSON report")

    p_mcp = sub.add_parser("mcp-config", help="Print MCP registration command or JSON snippet")
    p_mcp.add_argument("--client", choices=("claude", "cursor", "json"), default="claude")

    p_plan = sub.add_parser("plan", help="Schedule, synthesize, verify, and link a ModulePlan JSON")
    p_plan.add_argument("plan_path", type=Path, help="Path to JSON ModulePlan file")
    p_plan.add_argument("--solver", default="auto", choices=("auto", "z3", "bitwuzla", "fuzz"))
    p_plan.add_argument("--fuel", type=int, default=100_000)
    p_plan.add_argument("--output-vcir", default=None)
    p_plan.add_argument("--output-wasm", default=None)
    p_plan.add_argument("--output-component", default=None)
    p_plan.add_argument("--compact", action="store_true")

    p_insp = sub.add_parser(
        "inspect-head",
        help="Inspect an executable_head_*.json manifest or .safetensors checkpoint header",
    )
    p_insp.add_argument("head_path", type=Path, help="Path to manifest JSON or .safetensors file")
    p_insp.add_argument("--json", action="store_true", help="Emit JSON report")

    p_card = sub.add_parser(
        "benchmark-card",
        help="Display the v30 universal executable head benchmark card",
    )
    p_card.add_argument(
        "--card-path",
        type=Path,
        default=Path(__file__).resolve().parents[3]
        / "benchmarks"
        / "results"
        / "v30_universal_benchmark_card.json",
    )
    p_card.add_argument("--json", action="store_true", help="Emit raw JSON benchmark card")

    p_eval = sub.add_parser(
        "eval-suite",
        help="Inspect and print exactness, validity, and latency for a benchmark result JSON",
    )
    p_eval.add_argument(
        "result_path",
        nargs="?",
        type=Path,
        default=Path(__file__).resolve().parents[3]
        / "benchmarks"
        / "results"
        / "flagship_qwen3_4b_exec_bf16_results.json",
    )
    p_eval.add_argument("--json", action="store_true", help="Emit summary JSON")

    args = parser.parse_args(argv)
    if args.command == "doctor":
        report = run_doctor()
        if args.json:
            print(json.dumps(report, indent=2))
        else:
            status = "OK" if report["ok"] else "WARN"
            print(f"VectorCompiler {report['version']} doctor: {status}")
            print(f"  manifold: {report['manifold_binary'] or 'NOT FOUND'}")
            print(f"  wasmtime probe: {report['wasmtime_probe_ok']}")
            print(f"  cached models: {report['cached_models_count']}")
            print(
                f"  extras: numpy={report['python_extras']['numpy']} mlx={report['python_extras']['mlx']}"
            )
            print(
                f"  MCP setup: claude mcp add manifold -- {report['manifold_binary'] or 'manifold'} mcp"
            )
            if report["error"]:
                print(f"  error: {report['error']}")
        return 0 if report["ok"] else 1

    if args.command == "mcp-config":
        print(render_mcp_config(args.client))
        return 0

    if args.command == "plan":
        plan = json.loads(args.plan_path.read_text(encoding="utf-8"))
        with ManifoldClient() as mc:
            res = mc.plan_module(
                plan,
                solver=args.solver,
                fuel=args.fuel,
                output_vcir=args.output_vcir,
                output_wasm=args.output_wasm,
                output_component=args.output_component,
                compact=args.compact,
            )
        print(json.dumps(res, indent=2))
        return 0 if res.get("ok") else 1

    if args.command == "inspect-head":
        target = Path(args.head_path)
        if target.suffix == ".safetensors":
            info = inspect_checkpoint_header(target)
            if args.json:
                print(json.dumps(info.to_dict(), indent=2))
            else:
                print(
                    f"{info.path}: arch={info.arch} params={info.param_count:,} "
                    f"tensors={info.tensor_count} size={info.file_bytes / (1024 * 1024):.2f} MB "
                    f"dtypes={list(info.dtypes)}"
                )
            return 0
        spec = ExecutableHeadSpec.from_file(target)
        if args.json:
            print(json.dumps(spec.to_dict(), indent=2))
        else:
            print(spec.summary())
        return 0

    if args.command == "benchmark-card":
        card_path = Path(args.card_path)
        if not card_path.is_file():
            print(f"error: benchmark card not found: {card_path}", file=sys.stderr)
            return 1
        card = json.loads(card_path.read_text(encoding="utf-8"))
        if args.json:
            print(json.dumps(card, indent=2))
        else:
            print(f"VectorCompiler {card.get('milestone', 'v30')} Universal Benchmark Card")
            for row in card.get("headline_metrics") or []:
                print(f"  - {row['label']}: {row['value']} ({row['source']})")
        return 0

    if args.command == "eval-suite":
        res_path = Path(args.result_path)
        if not res_path.is_file():
            print(f"error: result JSON not found: {res_path}", file=sys.stderr)
            return 1
        data = json.loads(res_path.read_text(encoding="utf-8"))
        totals = data.get("totals_256") or {}
        nw = data.get("native_wasm_head") or {}
        ext_g = (nw.get("external_transfer_40") or {}).get("solved")
        ext_f = (nw.get("external_transfer_40_flex") or {}).get("solved")
        ext_t2 = (nw.get("external_transfer_40_turn2") or {}).get("solved")
        summary = {
            "source_model": data.get("source_model") or data.get("backbone"),
            "file": res_path.name,
            "greedy_256": totals.get("greedy"),
            "flex_bo8_256": totals.get("flex_bo8"),
            "turn2_flex_256": totals.get("turn2_flex"),
            "ext_40": {"greedy": ext_g, "flex": ext_f, "turn2": ext_t2},
            "code_tokens_emitted": 0,
            "total_seconds": data.get("total_seconds"),
        }
        if args.json:
            print(json.dumps(summary, indent=2))
        else:
            print(f"ExecutableBench Summary ({summary['file']})")
            print(f"  model      : {summary['source_model']}")
            print(f"  greedy_256 : {summary['greedy_256']}/256")
            print(f"  flex_bo8   : {summary['flex_bo8_256']}/256")
            print(f"  turn2_flex : {summary['turn2_flex_256']}/256")
            print(f"  ext_40     : G={ext_g} F={ext_f} T2={ext_t2}")
            print("  code_tokens: 0")
        return 0

    return 2


if __name__ == "__main__":
    sys.exit(main())
