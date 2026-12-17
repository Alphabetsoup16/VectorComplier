#!/usr/bin/env python3
"""Head-to-head 10-task AgentBench v6: Raw Qwen4 vs Qwen4 + Manifold v1.7.0.

Covers SWAR bitmask composition, typed i64 multiply-sub, IEEE f32 affine synthesis, linear-memory
store-reload-postop, bounded loop accumulation, f32 IR repair, crypto rotate superopt+Z3+Nanolize,
hybrid NL+I/O disambiguation, 2-stage mixed i64->f32 verified DAG composition, and f32 memory blend.
"""

from __future__ import annotations

import argparse
import json
import re
import subprocess
import sys
import time
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT / "sdk" / "python") not in sys.path:
    sys.path.insert(0, str(ROOT / "sdk" / "python"))
if str(ROOT / "mlx") not in sys.path:
    sys.path.insert(0, str(ROOT / "mlx"))

from agent_bench_manifold import _chat, _load_splash_settings, _wait_for_splash  # noqa: E402
from eval_typed_v1 import _scalar_matches  # noqa: E402
from vectorcompiler import ManifoldClient  # noqa: E402

QwenBin = Path.home() / ".local" / "bin" / "qwen"


def _extract_python_code(text: str) -> str | None:
    m = re.search(r"```python\s*(.*?)```", text, flags=re.S | re.I)
    if m:
        return m.group(1).strip()
    m = re.search(r"```\s*(def\s+solve\b.*?)```", text, flags=re.S)
    if m:
        return m.group(1).strip()
    idx = text.find("def solve")
    return text[idx:].strip() if idx != -1 else None


def _eval_raw_arm(task: dict[str, Any], model: str, splash_key: str) -> dict[str, Any]:
    if task.get("memory_pages"):
        sample_args = (task.get("hidden_cases") or task.get("public_cases") or [{}])[0].get(
            "args", []
        )
        arg_sig = ", ".join(f"arg{i}" for i in range(len(sample_args)))
        mem_note = (
            f" Signature: `def solve({arg_sig}, mem: bytes)` where `mem` is little-endian bytes."
        )
    else:
        mem_note = (
            " Signature: `def solve(...)` taking positional arguments from public/hidden cases."
        )

    extra_ctx = ""
    for k in ("public_cases", "buggy_ir", "bloated_ir", "prompt_spec", "dag"):
        if k in task:
            extra_ctx += f"\n{k}: {json.dumps(task[k])}"

    prompt = (
        f"Task: {task['instruction']}\n"
        f"Write ONLY a standalone Python function `def solve(...)` implementing the exact "
        f"behavior (32-bit/64-bit integer or IEEE f32 semantics as specified).{mem_note}"
        f"{extra_ctx}\nOutput a single ```python code block only."
    )
    t0 = time.perf_counter()
    resp = _chat(
        model,
        splash_key,
        [{"role": "user", "content": prompt}],
        max_tokens=1024,
        reasoning_effort="low",
    )
    elapsed = time.perf_counter() - t0
    toks = int(resp.get("usage", {}).get("completion_tokens", 0))
    content = str(resp["choices"][0]["message"].get("content") or "")
    code = _extract_python_code(content)
    if not code:
        return {
            "ok": False,
            "z3_proven": False,
            "completion_tokens": toks,
            "latency_sec": round(elapsed, 2),
            "error": "no python def solve found",
        }

    ns: dict[str, Any] = {}
    try:
        exec(code, ns)
        fn = ns["solve"]
        for hc in task["hidden_cases"]:
            args = [x["value"] for x in hc["args"]]
            if task.get("memory_pages"):
                mbytes = bytes.fromhex(hc.get("memory_hex", ""))
                got = fn(*args, mbytes)
            else:
                got = fn(*args)
            exp = hc["expect"]
            if exp["type"] in ("i32", "i64"):
                if int(got) != int(exp["value"]):
                    return {
                        "ok": False,
                        "z3_proven": False,
                        "completion_tokens": toks,
                        "latency_sec": round(elapsed, 2),
                        "error": f"hidden mismatch: got {got}, want {exp['value']}",
                    }
            else:
                if abs(float(got) - float(exp["value"])) > 1e-4:
                    return {
                        "ok": False,
                        "z3_proven": False,
                        "completion_tokens": toks,
                        "latency_sec": round(elapsed, 2),
                        "error": f"hidden f32 mismatch: got {got}, want {exp['value']}",
                    }
        return {
            "ok": True,
            "z3_proven": False,
            "completion_tokens": toks,
            "latency_sec": round(elapsed, 2),
        }
    except Exception as exc:
        return {
            "ok": False,
            "z3_proven": False,
            "completion_tokens": toks,
            "latency_sec": round(elapsed, 2),
            "error": str(exc),
        }


def _eval_manifold_arm(
    task: dict[str, Any],
    model: str,
    splash_key: str,
    mc: ManifoldClient,
    openai_tools: list[dict[str, Any]],
) -> dict[str, Any]:
    details = []
    for k in (
        "public_cases",
        "memory_pages",
        "locals",
        "buggy_ir",
        "bloated_ir",
        "ref_ir",
        "dag",
        "prompt_spec",
    ):
        if k in task:
            v = task["prompt_spec"] if k == "prompt_spec" else task[k]
            label = "prompt" if k == "prompt_spec" else k
            details.append(f"{label}: {json.dumps(v)}")

    user_msg = f"{task['instruction']}\n\nSpecification inputs:\n" + "\n".join(details)
    messages: list[dict[str, Any]] = [
        {
            "role": "system",
            "content": (
                "You are a VectorCompiler Manifold tool-calling compiler agent. "
                "Always call the appropriate Manifold MCP tool directly with structured arguments. "
                "For `manifold_synth`, pass `typed_cases` cleanly; for repair include `candidate_ir` and `ref_ir`."
            ),
        },
        {"role": "user", "content": user_msg},
    ]

    t0 = time.perf_counter()
    comp_toks = 0
    tool_calls_made: list[str] = []
    last_module: dict[str, Any] | None = None
    last_wasm_bytes: int | None = None
    z3_proven = False

    try:
        for turn in range(5):
            resp = _chat(
                model,
                splash_key,
                messages,
                tools=openai_tools,
                max_tokens=2048,
                reasoning_effort="low",
                tool_choice="required" if turn == 0 else "auto",
            )
            comp_toks += int(resp.get("usage", {}).get("completion_tokens", 0))
            msg = resp["choices"][0]["message"]
            tcalls = msg.get("tool_calls") or []
            if not tcalls:
                break
            messages.append(msg)
            for tc in tcalls:
                fn_name = tc["function"]["name"]
                tool_calls_made.append(fn_name)
                try:
                    fn_args = json.loads(tc["function"]["arguments"] or "{}")
                    if fn_name == "manifold_synth" and "ref_ir" in task and "ref_ir" not in fn_args:
                        fn_args["ref_ir"] = task["ref_ir"]
                    res = mc.call_tool(fn_name, fn_args)
                    if isinstance(res.get("module"), dict) and res.get("ok", True):
                        last_module = res["module"]
                    if "opt_wasm_bytes" in res:
                        last_wasm_bytes = int(res["opt_wasm_bytes"])
                    elif "wasm_bytes" in res:
                        last_wasm_bytes = int(res["wasm_bytes"])
                    if (
                        res.get("formal_equivalent") is True
                        or res.get("equivalent") is True
                        or res.get("all_stages_z3_proven") is True
                    ):
                        z3_proven = True
                    tool_out = json.dumps(res)
                except Exception as exc:
                    tool_out = json.dumps({"error": str(exc)})
                messages.append({"role": "tool", "tool_call_id": tc["id"], "content": tool_out})

        if last_module is None:
            return {
                "ok": False,
                "z3_proven": False,
                "completion_tokens": comp_toks,
                "latency_sec": round(time.perf_counter() - t0, 2),
                "tool_calls": tool_calls_made,
                "error": "no module produced",
            }

        hidden_ok = True
        for hc in task["hidden_cases"]:
            r = mc.run(
                ir=last_module,
                typed_args=hc["args"],
                memory_hex=hc.get("memory_hex"),
                fuel=100_000,
            )
            if not r.get("ok") or not isinstance(r.get("result_scalar"), dict):
                hidden_ok = False
                break
            if not _scalar_matches(r["result_scalar"], hc["expect"]):
                hidden_ok = False
                break

        spec_for_z3 = task.get("ref_ir") or task.get("bloated_ir")
        if spec_for_z3 is not None and not z3_proven:
            try:
                v = mc.verify(spec_ir=spec_for_z3, cand_ir=last_module, solver="z3")
                if v.get("equivalent") is True:
                    z3_proven = True
            except Exception:
                pass

        return {
            "ok": hidden_ok,
            "z3_proven": z3_proven,
            "completion_tokens": comp_toks,
            "latency_sec": round(time.perf_counter() - t0, 2),
            "tool_calls": tool_calls_made,
            "wasm_bytes": last_wasm_bytes,
        }
    except Exception as exc:
        return {
            "ok": False,
            "z3_proven": z3_proven,
            "completion_tokens": comp_toks,
            "latency_sec": round(time.perf_counter() - t0, 2),
            "tool_calls": tool_calls_made,
            "error": str(exc),
        }


def main() -> None:
    parser = argparse.ArgumentParser(description="Run live Qwen4 AgentBench v6.")
    parser.add_argument(
        "--suite", type=Path, default=ROOT / "benchmarks" / "agent_bench_v6" / "suite.json"
    )
    parser.add_argument("--binary", type=Path, default=ROOT / "target" / "release" / "manifold")
    parser.add_argument(
        "--out",
        type=Path,
        default=ROOT / "benchmarks" / "results" / "agent_bench_v6_results.json",
    )
    parser.add_argument("--manage-qwen", action="store_true")
    args = parser.parse_args()

    suite = json.loads(args.suite.read_text(encoding="utf-8"))
    tasks = list(suite["tasks"])
    model, splash_key = _load_splash_settings()

    started = False
    outcomes: list[dict[str, Any]] = []
    try:
        if args.manage_qwen:
            subprocess.run([str(QwenBin), "start"], check=True)
            started = True
        _wait_for_splash(splash_key, timeout_sec=120)

        with ManifoldClient(binary=args.binary) as mc:
            tools_raw = mc.list_tools()
            openai_tools = [
                {
                    "type": "function",
                    "function": {
                        "name": t["name"],
                        "description": t["description"],
                        "parameters": t["inputSchema"],
                    },
                }
                for t in tools_raw
            ]
            for task in tasks:
                raw_res = _eval_raw_arm(task, model, splash_key)
                man_res = _eval_manifold_arm(task, model, splash_key, mc, openai_tools)
                print(
                    f"  [{task['id']}] raw_ok={raw_res['ok']} | "
                    f"manifold_ok={man_res['ok']} z3={man_res['z3_proven']} "
                    f"tools={man_res.get('tool_calls', [])}"
                )
                outcomes.append(
                    {
                        "id": task["id"],
                        "category": task["category"],
                        "raw_qwen4": raw_res,
                        "qwen4_plus_manifold": man_res,
                    }
                )
    finally:
        if started or args.manage_qwen:
            subprocess.run([str(QwenBin), "stop"], check=False)

    n = max(len(outcomes), 1)
    raw_ok = sum(1 for o in outcomes if o["raw_qwen4"]["ok"])
    man_ok = sum(1 for o in outcomes if o["qwen4_plus_manifold"]["ok"])
    man_z3 = sum(1 for o in outcomes if o["qwen4_plus_manifold"]["z3_proven"])

    report = {
        "schema_version": 1,
        "name": suite["name"],
        "model": model,
        "tasks_total": len(outcomes),
        "summary": {
            "raw_qwen4": {
                "passed": raw_ok,
                "pass_rate": round(raw_ok / n, 4),
                "z3_proven": 0,
                "mean_latency_sec": round(
                    sum(o["raw_qwen4"]["latency_sec"] for o in outcomes) / n, 2
                ),
            },
            "qwen4_plus_manifold": {
                "passed": man_ok,
                "pass_rate": round(man_ok / n, 4),
                "z3_proven": man_z3,
                "mean_latency_sec": round(
                    sum(o["qwen4_plus_manifold"]["latency_sec"] for o in outcomes) / n, 2
                ),
            },
        },
        "tasks": outcomes,
    }
    serialized = json.dumps(report, indent=2) + "\n"
    if ("/" + "Users/") in serialized or ("/" + "home/") in serialized:
        raise AssertionError("Detected absolute user path in sanitized output")
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(serialized, encoding="utf-8")
    print(
        f"AgentBench v6: raw={raw_ok}/{len(outcomes)} ({raw_ok / n:.1%}), "
        f"manifold={man_ok}/{len(outcomes)} ({man_ok / n:.1%}), z3_proven={man_z3}"
    )


if __name__ == "__main__":
    main()
