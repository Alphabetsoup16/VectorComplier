#!/usr/bin/env python3
"""AgentBench v3: Verified Program Horizon (1 -> 2 -> 4 -> 6 stage DAG composition).

Evaluates a live coding agent (`local/qwen4-nvfp4` via Splash) equipped with Manifold
tools (`manifold_synth`, `manifold_run`, `manifold_prove_equiv`, `manifold_link`) on
ascending verified synthesis + multi-function DAG composition + receipt verification tasks.
"""

from __future__ import annotations

import json
import os
import subprocess
import sys
import tempfile
import time
from pathlib import Path
from typing import Any

from agent_bench_manifold import (
    _chat,
    _load_splash_settings,
    _manifold_tool_specs,
    _wait_for_splash,
)
from oracle_client import repo_root

ROOT = repo_root()
sys.path.insert(0, str(ROOT / "sdk" / "python"))

from vectorcompiler import ManifoldClient  # noqa: E402


def _horizon_tool_specs() -> list[dict[str, Any]]:
    specs = list(_manifold_tool_specs())
    specs.append(
        {
            "type": "function",
            "function": {
                "name": "manifold_link",
                "description": (
                    "Compose a verified multi-function Program IR DAG (`action='compose'`) in "
                    "topological order, prove each stage in Z3, lower to standalone Wasm, and "
                    "optionally emit a signed `.vcreceipt.json` (`receipt_out`)."
                ),
                "parameters": {
                    "type": "object",
                    "properties": {
                        "action": {
                            "type": "string",
                            "enum": ["compose", "list_builtin", "search"],
                        },
                        "dag": {"type": "object"},
                        "solver": {"type": "string", "enum": ["auto", "z3", "fuzz"]},
                        "output_wasm": {"type": "string"},
                        "receipt_out": {"type": "string"},
                    },
                    "required": ["action"],
                },
            },
        }
    )
    return specs


def _vectorc_bin() -> str:
    release = ROOT / "target" / "release" / "vectorc"
    if release.is_file():
        return str(release)
    return "vectorc"


def _verify_receipt_and_tamper(
    *,
    receipt_path: Path,
    wasm_path: Path,
    key_path: Path,
) -> dict[str, Any]:
    if not receipt_path.is_file() or not wasm_path.is_file():
        return {
            "receipt_exists": receipt_path.is_file(),
            "wasm_exists": wasm_path.is_file(),
            "verify_ok": False,
            "tamper_rejected": False,
        }
    vbin = _vectorc_bin()
    env = {**os.environ, "VECTORC_RECEIPT_KEY_FILE": str(key_path)}
    ok_proc = subprocess.run(
        [
            vbin,
            "verify-receipt",
            "--receipt",
            str(receipt_path),
            "--wasm",
            str(wasm_path),
            "--key-file",
            str(key_path),
        ],
        capture_output=True,
        text=True,
        env=env,
        check=False,
    )
    tamper_wasm = wasm_path.with_suffix(".tampered.wasm")
    raw = bytearray(wasm_path.read_bytes())
    if raw:
        raw[-1] ^= 0x01
    tamper_wasm.write_bytes(bytes(raw))
    tamper_proc = subprocess.run(
        [
            vbin,
            "verify-receipt",
            "--receipt",
            str(receipt_path),
            "--wasm",
            str(tamper_wasm),
            "--key-file",
            str(key_path),
        ],
        capture_output=True,
        text=True,
        env=env,
        check=False,
    )
    return {
        "receipt_exists": True,
        "wasm_exists": True,
        "verify_ok": ok_proc.returncode == 0,
        "tamper_rejected": tamper_proc.returncode != 0,
    }


def _task_prompt(
    task: dict[str, Any],
    *,
    wasm_out: Path | None,
    receipt_out: Path | None,
) -> str:
    kind = task["kind"]
    if kind == "single_stage_synth":
        return (
            f'Task `{task["id"]}` (Horizon 1 stage): Use `manifold_synth` with `solver="z3"` to '
            f"synthesize and formally prove `abs_diff(a, b) = (a > b) ? (a - b) : (b - a)` matching "
            f"`io`: {json.dumps(task['io'])} and `ref_ir`: {json.dumps(task['ref_ir'], separators=(',', ':'))}. "
            f"Finish by returning a one-line JSON summary once verified."
        )
    assert_paths = ""
    if wasm_out is not None and receipt_out is not None:
        assert_paths = (
            f" Pass `output_wasm: {json.dumps(str(wasm_out))}` and "
            f"`receipt_out: {json.dumps(str(receipt_out))}` in `manifold_link`."
        )
    if kind == "dag_compose":
        return (
            f"Task `{task['id']}` (Horizon {task['horizon_stages']} stages): Call `manifold_link` with "
            f'`action="compose"`, `solver="z3"`, and `dag`: '
            f"{json.dumps(task['dag_spec'], separators=(',', ':'))}.{assert_paths} "
            f"Then verify edge behavior if helpful and return a concise JSON verdict."
        )
    return (
        f"Task `{task['id']}` (Horizon {task['horizon_stages']} stages with buggy stage repair): "
        f"First run `manifold_run` on buggy `{task['buggy_stage_name']}` IR "
        f"{json.dumps(task['buggy_stage_ir'], separators=(',', ':'))} with `args=[4]` and "
        f"`predict_trace=[4, 4, 2, 8, 5, 17]` to inspect the first divergence, synthesize the corrected "
        f"`{task['buggy_stage_name']}` via `manifold_synth` for `io={json.dumps(task['buggy_stage_io'])}`, "
        f'and then call `manifold_link` with `action="compose"`, `solver="z3"`, and the full DAG '
        f"{json.dumps(task['dag_spec'], separators=(',', ':'))}.{assert_paths} "
        f"Return a concise JSON verdict."
    )


def _eval_horizon_task(
    task: dict[str, Any],
    *,
    model: str,
    splash_key: str,
    mc: ManifoldClient,
    work_dir: Path,
    key_path: Path,
) -> dict[str, Any]:
    t0 = time.perf_counter()
    tools = _horizon_tool_specs()
    wasm_out = work_dir / f"{task['id']}.wasm" if task["requires_receipt"] else None
    receipt_out = work_dir / f"{task['id']}.vcreceipt.json" if task["requires_receipt"] else None
    messages: list[dict[str, Any]] = [
        {
            "role": "system",
            "content": (
                "You are an autonomous verified-compilation agent with Manifold tools. "
                "Prefer calling `manifold_synth`, `manifold_run`, and `manifold_link` (`action='compose'`) "
                "directly with exact JSON specs rather than writing prose. Always keep `solver='z3'`."
            ),
        },
        {
            "role": "user",
            "content": _task_prompt(task, wasm_out=wasm_out, receipt_out=receipt_out),
        },
    ]

    tool_calls_used: list[str] = []
    comp_toks = 0
    latest_module: dict[str, Any] | None = None
    latest_compose: dict[str, Any] | None = None
    z3_proven = False
    error_msg: str | None = None

    for turn in range(6):
        tc: str = "required" if turn == 0 else "auto"
        try:
            resp = _chat(
                model,
                splash_key,
                messages,
                tools=tools,
                tool_choice=tc,
                max_tokens=2048,
            )
        except Exception as exc:
            if tc == "required" and "400" in str(exc):
                resp = _chat(
                    model,
                    splash_key,
                    messages,
                    tools=tools,
                    tool_choice="auto",
                    max_tokens=2048,
                )
            else:
                error_msg = str(exc)
                break

        comp_toks += int(resp.get("usage", {}).get("completion_tokens", 0))
        msg = resp["choices"][0]["message"]
        messages.append(msg)
        calls = msg.get("tool_calls") or []
        if not calls:
            break

        for call in calls:
            fn_name = call["function"]["name"]
            tool_calls_used.append(fn_name)
            try:
                fn_args = json.loads(call["function"].get("arguments") or "{}")
            except Exception as exc:
                res: dict[str, Any] = {"ok": False, "error": f"bad json args: {exc}"}
            else:
                if fn_name == "manifold_link" and task["requires_receipt"]:
                    fn_args.setdefault("output_wasm", str(wasm_out))
                    fn_args.setdefault("receipt_out", str(receipt_out))
                try:
                    res = mc.call_tool(fn_name, fn_args)
                except Exception as exc:
                    res = {"ok": False, "error": str(exc)}

            if res.get("ok"):
                if "module" in res and isinstance(res["module"], dict):
                    latest_module = res["module"]
                if fn_name == "manifold_synth" and bool(res.get("formal_equivalent")):
                    z3_proven = True
                if fn_name == "manifold_link" and res.get("action") == "compose":
                    latest_compose = res
                    if bool(res.get("all_stages_z3_proven")):
                        z3_proven = True

            messages.append(
                {
                    "role": "tool",
                    "tool_call_id": call["id"],
                    "content": json.dumps(res, separators=(",", ":")),
                }
            )

    dt = time.perf_counter() - t0
    hidden_passed = 0
    hidden_total = len(task["hidden_cases"])
    if latest_module is not None:
        batch_cases = [{"args": args, "expect_i32": exp} for args, exp in task["hidden_cases"]]
        try:
            check = mc.run([], ir=latest_module, cases=batch_cases)
            hidden_passed = int(check.get("cases_passed", 0))
        except Exception as exc:
            error_msg = str(exc)

    stages_composed = (
        1 if (task["kind"] == "single_stage_synth" and latest_module is not None) else 0
    )
    if latest_compose is not None:
        stages_composed = len(latest_compose.get("stage_reports") or [])

    receipt_check: dict[str, Any] | None = None
    receipt_ok = True
    if task["requires_receipt"]:
        assert wasm_out is not None and receipt_out is not None
        receipt_check = _verify_receipt_and_tamper(
            receipt_path=receipt_out,
            wasm_path=wasm_out,
            key_path=key_path,
        )
        receipt_ok = bool(receipt_check["verify_ok"] and receipt_check["tamper_rejected"])

    passed = (
        error_msg is None
        and latest_module is not None
        and stages_composed == int(task["horizon_stages"])
        and hidden_passed == hidden_total
        and z3_proven
        and receipt_ok
    )

    out: dict[str, Any] = {
        "id": task["id"],
        "horizon_stages": task["horizon_stages"],
        "ok": passed,
        "z3_proven": z3_proven,
        "stages_composed": stages_composed,
        "hidden_passed": hidden_passed,
        "hidden_total": hidden_total,
        "receipt_check": receipt_check,
        "tool_calls": tool_calls_used,
        "completion_tokens": comp_toks,
        "latency_sec": round(dt, 2),
    }
    if error_msg is not None:
        out["error"] = error_msg
    return out


def main() -> None:
    suite_path = ROOT / "benchmarks" / "horizon" / "horizon_v1.json"
    suite = json.loads(suite_path.read_text(encoding="utf-8"))
    out_path = ROOT / "benchmarks" / "results" / "horizon_v1_results.json"
    out_path.parent.mkdir(parents=True, exist_ok=True)

    print("Starting `qwen start` for AgentBench v3 (Verified Program Horizon)...")
    subprocess.run(["qwen", "start"], check=True)
    try:
        model, splash_key = _load_splash_settings()
        _wait_for_splash(splash_key, timeout_sec=180)
        print(f"Splash ready with model={model}")

        manifold_bin = ROOT / "target" / "release" / "manifold"
        bin_arg = manifold_bin if manifold_bin.is_file() else None

        with tempfile.TemporaryDirectory(prefix="vc-horizon-") as td:
            work_dir = Path(td)
            key_path = work_dir / "horizon_receipt.key"
            key_path.write_text("0123456789abcdef0123456789abcdef\n", encoding="utf-8")

            orig_key_env = os.environ.get("VECTORC_RECEIPT_KEY_FILE")
            os.environ["VECTORC_RECEIPT_KEY_FILE"] = str(key_path)
            try:
                results: list[dict[str, Any]] = []
                with ManifoldClient(binary=bin_arg) as mc:
                    for task in suite["tasks"]:
                        res = _eval_horizon_task(
                            task,
                            model=model,
                            splash_key=splash_key,
                            mc=mc,
                            work_dir=work_dir,
                            key_path=key_path,
                        )
                        results.append(res)
                        print(
                            f"  [{task['id']}] stages={res['stages_composed']}/{task['horizon_stages']} "
                            f"ok={res['ok']} z3={res['z3_proven']} "
                            f"hidden={res['hidden_passed']}/{res['hidden_total']} "
                            f"toks={res['completion_tokens']} ({res['latency_sec']}s)"
                        )
            finally:
                if orig_key_env is None:
                    os.environ.pop("VECTORC_RECEIPT_KEY_FILE", None)
                else:
                    os.environ["VECTORC_RECEIPT_KEY_FILE"] = orig_key_env

        passed = sum(1 for r in results if r["ok"])
        max_verified_horizon = max((r["horizon_stages"] for r in results if r["ok"]), default=0)
        summary = {
            "schema_version": 1,
            "model": model,
            "tasks_total": len(results),
            "passed": passed,
            "z3_proven": sum(1 for r in results if r["z3_proven"]),
            "max_verified_horizon": max_verified_horizon,
            "total_completion_tokens": sum(r["completion_tokens"] for r in results),
            "mean_latency_sec": round(sum(r["latency_sec"] for r in results) / len(results), 2),
            "tasks": results,
        }
        out_path.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
        print(
            f"Wrote {out_path} ({passed}/{len(results)} passed, max_horizon={max_verified_horizon})"
        )
    finally:
        subprocess.run(["qwen", "stop"], check=False)


if __name__ == "__main__":
    main()
