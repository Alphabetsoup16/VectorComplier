#!/usr/bin/env python3
"""AgentBench v4: Adversarial Edge-Case Benchmark (raw Qwen4 vs Qwen4 + Manifold compact mode).

Evaluates 8 edge-case tasks spanning 32-bit/64-bit wrapping traps, masked shifts, IEEE-754 `-0.0`,
and 4/6-stage verified DAG pipelines with `compact=True` and signed `.vcreceipt.json` certificates.
"""

from __future__ import annotations

import argparse
import json
import math
import os
import subprocess
import sys
import tempfile
import time
from pathlib import Path
from typing import Any

from agent_bench_manifold import (
    _chat,
    _extract_python_fn,
    _load_splash_settings,
    _manifold_tool_specs,
    _wait_for_splash,
)
from oracle_client import repo_root

ROOT = repo_root()
sys.path.insert(0, str(ROOT / "sdk" / "python"))

from vectorcompiler import ManifoldClient, ManifoldError  # noqa: E402


def _vectorc_bin() -> str:
    release = ROOT / "target" / "release" / "vectorc"
    return str(release) if release.is_file() else "vectorc"


def _tool_specs(*, shorthand: bool = False) -> list[dict[str, Any]]:
    specs = list(_manifold_tool_specs())
    for spec in specs:
        fn = spec.get("function", {})
        name = fn.get("name")
        props = fn.get("parameters", {}).get("properties", {})
        if name in ("manifold_synth", "manifold_superopt"):
            props["compact"] = {"type": "boolean", "default": True}
        if shorthand:
            if name == "manifold_synth":
                props["candidate_tokens"] = {
                    "type": "string",
                    "description": "Compact token shorthand sketch (e.g. 'arg0 arg1 add ret').",
                }
            elif name in ("manifold_run", "manifold_superopt"):
                props["ir_tokens"] = {
                    "type": "string",
                    "description": "Compact token shorthand IR alternative to verbose JSON `ir`.",
                }
                props["num_params"] = {"type": "integer", "minimum": 0, "maximum": 4}
    specs.append(
        {
            "type": "function",
            "function": {
                "name": "manifold_link",
                "description": (
                    "Compose a verified multi-function Program IR DAG (`action='compose'`) in "
                    "topological order, Z3-prove every stage, lower to Wasm, and emit optional signed receipt."
                ),
                "parameters": {
                    "type": "object",
                    "properties": {
                        "action": {"type": "string", "enum": ["compose"]},
                        "dag": {"type": "object"},
                        "solver": {"type": "string", "enum": ["auto", "z3"]},
                        "output_wasm": {"type": "string"},
                        "receipt_out": {"type": "string"},
                        "compact": {"type": "boolean", "default": True},
                    },
                    "required": ["action", "dag"],
                },
            },
        }
    )
    return specs


def _eval_raw_task(task: dict[str, Any], model: str, splash_key: str) -> dict[str, Any]:
    t0 = time.perf_counter()
    try:
        resp = _chat(
            model,
            splash_key,
            [
                {
                    "role": "system",
                    "content": "You are a systems engineer. Output ONLY a valid Python function `solve`, no prose.",
                },
                {"role": "user", "content": task["raw_prompt"]},
            ],
            max_tokens=2048,
            reasoning_effort="low",
            presence_penalty=0.4,
        )
        if resp["choices"][0].get("finish_reason") == "length" and not (
            resp["choices"][0]["message"].get("content") or ""
        ):
            resp = _chat(
                model,
                splash_key,
                [
                    {
                        "role": "system",
                        "content": "You are a systems engineer. Output ONLY a valid Python function `solve`, no prose.",
                    },
                    {"role": "user", "content": task["raw_prompt"]},
                ],
                max_tokens=2048,
                reasoning_effort="low",
                presence_penalty=0.8,
            )
        dt = time.perf_counter() - t0
        toks = int(resp.get("usage", {}).get("completion_tokens", 0))
        content = str(resp["choices"][0]["message"]["content"] or "")
        fn = _extract_python_fn(content)
        passed = True
        for args, exp in task.get("hidden_cases", []):
            if int(fn(*args)) != int(exp):
                passed = False
                break
        if passed:
            for args, exp in task.get("hidden_i64", []):
                if int(fn(*args)) != int(exp):
                    passed = False
                    break
        if passed:
            for args, exp in task.get("hidden_f64", []):
                got = float(fn(*args))
                exp_f = float(exp)
                if math.isnan(exp_f):
                    if not math.isnan(got):
                        passed = False
                        break
                elif exp_f == 0.0:
                    if got != 0.0 or math.copysign(1.0, got) != math.copysign(1.0, exp_f):
                        passed = False
                        break
                elif abs(got - exp_f) > 1e-9:
                    passed = False
                    break
        return {
            "ok": passed,
            "z3_proven": False,
            "completion_tokens": toks,
            "latency_sec": round(dt, 2),
        }
    except Exception as exc:
        return {
            "ok": False,
            "z3_proven": False,
            "completion_tokens": 0,
            "latency_sec": round(time.perf_counter() - t0, 2),
            "error": str(exc),
        }


_OP_TO_SHORTHAND = {
    "i32_add": "add",
    "i32_sub": "sub",
    "i32_mul": "mul",
    "i32_xor": "xor",
    "i32_and": "and",
    "i32_or": "or",
    "i32_shl": "shl",
    "i32_shr_s": "shr_s",
    "i32_shr_u": "shr_u",
    "i32_eq": "eq",
    "i32_eqz": "eqz",
    "i32_lt_s": "lt_s",
    "i32_lt_u": "lt_u",
    "i32_gt_s": "gt_s",
    "i32_gt_u": "gt_u",
    "select": "select",
    "drop": "drop",
    "return": "ret",
}


def _ir_to_shorthand(mod: dict[str, Any]) -> str | None:
    if mod.get("imports") or mod.get("memory_pages") or mod.get("helpers"):
        return None
    func = mod.get("func") or {}
    sig = func.get("sig") or {}
    if func.get("locals") or any(t != "i32" for t in sig.get("params", [])):
        return None
    if sig.get("results") != ["i32"]:
        return None
    toks: list[str] = []
    for ins in func.get("body", []):
        op = ins.get("op")
        if op == "local_get":
            toks.append(f"arg{int(ins['index'])}")
        elif op == "i32_const":
            toks.append(str(int(ins["value"])))
        elif op in _OP_TO_SHORTHAND:
            toks.append(_OP_TO_SHORTHAND[op])
        else:
            return None
    return " ".join(toks)


def _manifold_prompt(
    task: dict[str, Any], wasm_out: Path, receipt_out: Path, *, shorthand: bool = False
) -> str:
    kind = task["kind"]
    base_tail = (
        " Always pass `compact=True`."
        if not shorthand
        else " Use compact token shorthand (`candidate_tokens`/`ir_tokens`) and `compact=True` whenever applicable; call tools in one step without repeating IR JSON."
    )
    if kind == "synth_ref":
        if shorthand:
            cand = _ir_to_shorthand(task["ref_ir"])
            cand_hint = f", `candidate_tokens={json.dumps(cand)}`" if cand else ""
            return (
                f"Task `{task['id']}`: Call `manifold_synth` once with `solver='z3'`, "
                f"`io={json.dumps(task['io'])}`{cand_hint}, "
                f"`ref_ir={json.dumps(task['ref_ir'], separators=(',', ':'))}`.{base_tail}"
            )
        return (
            f"Task `{task['id']}`: Synthesize and Z3-prove via `manifold_synth` with `solver='z3'`, "
            f"`io={json.dumps(task['io'])}`, `ref_ir={json.dumps(task['ref_ir'], separators=(',', ':'))}`."
            f"{base_tail}"
        )
    if kind == "superopt_ref":
        return (
            f"Task `{task['id']}`: Superoptimize and formally Z3-prove `cand_ir` equivalence via "
            f"`manifold_superopt` with `prove=True`, `solver='z3'`, and "
            f"`ir={json.dumps(task['cand_ir'], separators=(',', ':'))}`.{base_tail}"
        )
    if kind == "dag_compose":
        return (
            f"Task `{task['id']}`: Call `manifold_link` with `action='compose'`, `solver='z3'`, "
            f"`output_wasm={json.dumps(str(wasm_out))}`, `receipt_out={json.dumps(str(receipt_out))}`, "
            f"and `dag={json.dumps(task['dag_spec'], separators=(',', ':'))}`.{base_tail}"
        )
    buggy_shorthand = _ir_to_shorthand(task["buggy_stage_ir"]) if shorthand else None
    buggy_arg = (
        f"`ir_tokens={json.dumps(buggy_shorthand)}`"
        if buggy_shorthand
        else f"IR {json.dumps(task['buggy_stage_ir'], separators=(',', ':'))}"
    )
    return (
        f"Task `{task['id']}`: First call `manifold_run` on buggy `{task['buggy_stage_name']}` "
        f"{buggy_arg} with `args=[4]` and "
        f"`predict_trace=[4,4,2,8,5,17]`; then synthesize the fixed stage for `io={json.dumps(task['buggy_stage_io'])}` "
        f"via `manifold_synth(compact=True)`; then compose the full verified DAG via `manifold_link` "
        f"(`action='compose'`, `solver='z3'`, `output_wasm={json.dumps(str(wasm_out))}`, "
        f"`receipt_out={json.dumps(str(receipt_out))}`, `dag={json.dumps(task['dag_spec'], separators=(',', ':'))}`)."
        f"{base_tail}"
    )


def _verify_wasm_and_receipt(
    task: dict[str, Any],
    mc: ManifoldClient,
    wasm_path: Path,
    receipt_path: Path,
    key_path: Path,
) -> tuple[bool, bool, str | None]:
    if not wasm_path.is_file():
        return False, False, "no .wasm artifact produced"

    if "hidden_cases" in task:
        batch = [{"args": a, "expect_i32": e} for a, e in task["hidden_cases"]]
        chk = mc.run([], wasm_path=str(wasm_path), cases=batch)
        if int(chk.get("cases_passed", 0)) != len(batch):
            return False, False, f"wasm i32 cases failed: {chk.get('cases_passed')}/{len(batch)}"
    elif "hidden_i64" in task:
        for args, exp in task["hidden_i64"]:
            r = mc.run(
                wasm_path=str(wasm_path),
                typed_args=[{"type": "i64", "value": int(v)} for v in args],
            )
            val = (r.get("result_scalar") or {}).get("value")
            if val is None or int(val) != int(exp):
                return False, False, f"wasm i64 mismatch on {args}: got {val} != {exp}"
    elif "hidden_f64" in task:
        for args, exp in task["hidden_f64"]:
            r = mc.run(
                wasm_path=str(wasm_path),
                typed_args=[{"type": "f64", "value": float(v)} for v in args],
            )
            val = (r.get("result_scalar") or {}).get("value")
            if val is None or abs(float(val) - float(exp)) > 1e-9:
                return False, False, f"wasm f64 mismatch on {args}: got {val} != {exp}"

    if task.get("requires_receipt"):
        if not receipt_path.is_file():
            return False, False, "missing signed receipt"
        old_key_env = os.environ.get("VECTORC_RECEIPT_KEY_FILE")
        os.environ["VECTORC_RECEIPT_KEY_FILE"] = str(key_path)
        try:
            mc.verify(
                receipt_path=str(receipt_path),
                wasm_path=str(wasm_path),
                key_file=str(key_path),
            )
            tamper = wasm_path.with_suffix(".tampered.wasm")
            raw = bytearray(wasm_path.read_bytes())
            if raw:
                raw[-1] ^= 0x01
            tamper.write_bytes(bytes(raw))
            tamper_rejected = False
            try:
                mc.verify(
                    receipt_path=str(receipt_path),
                    wasm_path=str(tamper),
                    key_file=str(key_path),
                )
            except ManifoldError:
                tamper_rejected = True
            if not tamper_rejected:
                return False, False, "receipt tamper check failed"
        except ManifoldError as exc:
            return False, False, f"receipt verification failed: {exc}"
        finally:
            if old_key_env is None:
                os.environ.pop("VECTORC_RECEIPT_KEY_FILE", None)
            else:
                os.environ["VECTORC_RECEIPT_KEY_FILE"] = old_key_env

    return True, True, None


def _eval_manifold_task(
    task: dict[str, Any],
    *,
    model: str,
    splash_key: str,
    mc: ManifoldClient,
    work_dir: Path,
    key_path: Path,
    shorthand: bool = False,
) -> dict[str, Any]:
    t0 = time.perf_counter()
    tools = _tool_specs(shorthand=shorthand)
    wasm_path = work_dir / f"{task['id']}.wasm"
    receipt_path = work_dir / f"{task['id']}.vcreceipt.json"
    sys_msg = (
        "You are an autonomous verified-compilation agent using Manifold MCP tools. "
        "Call tools immediately with `compact=True` and `solver='z3'`."
    )
    if shorthand:
        sys_msg += (
            " Prefer compact token shorthand (`candidate_tokens` / `ir_tokens`) and concise responses "
            "to minimize completion tokens."
        )
    messages: list[dict[str, Any]] = [
        {"role": "system", "content": sys_msg},
        {
            "role": "user",
            "content": _manifold_prompt(task, wasm_path, receipt_path, shorthand=shorthand),
        },
    ]
    tool_calls_used: list[str] = []
    comp_toks = 0
    z3_proven = False
    compact_used = False
    error_msg: str | None = None
    last_tool_err: str | None = None

    for turn in range(6):
        tc = "required" if turn == 0 else "auto"
        try:
            resp = _chat(
                model,
                splash_key,
                messages,
                tools=tools,
                tool_choice=tc,
                max_tokens=2048,
                reasoning_effort="low",
                presence_penalty=0.4,
            )
            if resp["choices"][0].get("finish_reason") == "length" and not resp["choices"][0][
                "message"
            ].get("tool_calls"):
                resp = _chat(
                    model,
                    splash_key,
                    messages,
                    tools=tools,
                    tool_choice=tc,
                    max_tokens=2048,
                    reasoning_effort="low",
                    presence_penalty=0.8,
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
                    reasoning_effort="low",
                    presence_penalty=0.4,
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
            fn = call["function"]["name"]
            tool_calls_used.append(fn)
            try:
                fargs = json.loads(call["function"].get("arguments") or "{}")
            except Exception as exc:
                res: dict[str, Any] = {"ok": False, "error": f"bad json args: {exc}"}
            else:
                if fn in ("manifold_synth", "manifold_superopt", "manifold_link"):
                    fargs.setdefault("compact", True)
                    fargs.setdefault("output_wasm", str(wasm_path))
                if fn == "manifold_link" and task.get("requires_receipt"):
                    fargs.setdefault("receipt_out", str(receipt_path))
                try:
                    res = mc.call_tool(fn, fargs)
                except Exception as exc:
                    res = {"ok": False, "error": str(exc)}
            if res.get("ok"):
                if res.get("module") is None and res.get("ir_sha256"):
                    compact_used = True
                if res.get("formal_equivalent") is True or res.get("all_stages_z3_proven") is True:
                    z3_proven = True
            elif res.get("error"):
                last_tool_err = str(res["error"])
            messages.append(
                {"role": "tool", "tool_call_id": call["id"], "content": json.dumps(res)}
            )

    wasm_ok, rcpt_ok, verr = _verify_wasm_and_receipt(task, mc, wasm_path, receipt_path, key_path)
    if verr is not None and error_msg is None:
        error_msg = f"{verr} (last tool error: {last_tool_err})" if last_tool_err else verr
    dt = time.perf_counter() - t0
    passed = error_msg is None and wasm_ok and z3_proven and rcpt_ok
    out: dict[str, Any] = {
        "id": task["id"],
        "category": task["category"],
        "ok": passed,
        "z3_proven": z3_proven,
        "compact_used": compact_used,
        "receipt_verified": rcpt_ok if task.get("requires_receipt") else None,
        "tool_calls": tool_calls_used,
        "completion_tokens": comp_toks,
        "latency_sec": round(dt, 2),
    }
    if error_msg is not None:
        out["error"] = error_msg
    return out


def main() -> None:
    parser = argparse.ArgumentParser(description="Run AgentBench v4 (Adversarial Edge Cases).")
    parser.add_argument(
        "--shorthand",
        action="store_true",
        help="Use compact token shorthand IR (`candidate_tokens`/`ir_tokens`)",
    )
    parser.add_argument(
        "--out",
        default=None,
        help="Optional explicit output JSON path (defaults to adversarial_v2/v1_results.json)",
    )
    args_cli = parser.parse_args()
    shorthand = bool(args_cli.shorthand)

    suite = json.loads(
        (ROOT / "benchmarks" / "adversarial" / "adversarial_v1.json").read_text(encoding="utf-8")
    )
    if args_cli.out:
        out_path = Path(args_cli.out)
        if not out_path.is_absolute():
            out_path = ROOT / out_path
    else:
        out_name = "adversarial_v2_results.json" if shorthand else "adversarial_v1_results.json"
        out_path = ROOT / "benchmarks" / "results" / out_name
    out_path.parent.mkdir(parents=True, exist_ok=True)

    print(
        f"Starting `qwen start` for AgentBench v4 (Adversarial Edge Cases, shorthand={shorthand})..."
    )
    subprocess.run(["qwen", "start"], check=True)
    try:
        model, splash_key = _load_splash_settings()
        _wait_for_splash(splash_key, timeout_sec=180)
        print(f"Splash ready with model={model}")

        manifold_bin = ROOT / "target" / "release" / "manifold"
        bin_arg = manifold_bin if manifold_bin.is_file() else None
        tasks_out: list[dict[str, Any]] = []

        with tempfile.TemporaryDirectory(prefix="vc-adv-") as td:
            work_dir = Path(td)
            key_path = work_dir / "adv_receipt.key"
            key_path.write_text("0123456789abcdef0123456789abcdef\n", encoding="utf-8")
            orig_key = os.environ.get("VECTORC_RECEIPT_KEY_FILE")
            os.environ["VECTORC_RECEIPT_KEY_FILE"] = str(key_path)
            try:
                with ManifoldClient(binary=bin_arg) as mc:
                    for task in suite["tasks"]:
                        raw_res = _eval_raw_task(task, model, splash_key)
                        man_res = _eval_manifold_task(
                            task,
                            model=model,
                            splash_key=splash_key,
                            mc=mc,
                            work_dir=work_dir,
                            key_path=key_path,
                            shorthand=shorthand,
                        )
                        tasks_out.append(
                            {
                                "id": task["id"],
                                "category": task["category"],
                                "raw_qwen4": raw_res,
                                "qwen4_plus_manifold": man_res,
                            }
                        )
                        print(
                            f"  [{task['id']}] raw={raw_res['ok']} | manifold={man_res['ok']} "
                            f"(z3={man_res['z3_proven']}, compact={man_res['compact_used']}, "
                            f"toks={man_res['completion_tokens']})"
                        )
            finally:
                if orig_key is None:
                    os.environ.pop("VECTORC_RECEIPT_KEY_FILE", None)
                else:
                    os.environ["VECTORC_RECEIPT_KEY_FILE"] = orig_key

        def summarize(arm: str) -> dict[str, Any]:
            n = len(tasks_out)
            passed = sum(1 for t in tasks_out if t[arm]["ok"])
            z3 = sum(1 for t in tasks_out if t[arm].get("z3_proven"))
            toks = sum(int(t[arm].get("completion_tokens", 0)) for t in tasks_out)
            lat = round(sum(float(t[arm].get("latency_sec", 0.0)) for t in tasks_out) / n, 2)
            return {
                "passed": passed,
                "pass_rate": round(passed / n, 4),
                "z3_proven": z3,
                "total_completion_tokens": toks,
                "mean_latency_sec": lat,
            }

        summary: dict[str, Any] = {
            "schema_version": 1,
            "shorthand": shorthand,
            "model": model,
            "tasks_total": len(tasks_out),
            "summary": {
                "raw_qwen4": summarize("raw_qwen4"),
                "qwen4_plus_manifold": summarize("qwen4_plus_manifold"),
            },
            "tasks": tasks_out,
        }
        v1_path = ROOT / "benchmarks" / "results" / "adversarial_v1_results.json"
        if shorthand and v1_path.is_file():
            v1_data = json.loads(v1_path.read_text(encoding="utf-8"))
            v1_toks = int(
                v1_data.get("summary", {})
                .get("qwen4_plus_manifold", {})
                .get("total_completion_tokens", 0)
            )
            cur_toks = int(summary["summary"]["qwen4_plus_manifold"]["total_completion_tokens"])
            summary["baseline_v1_completion_tokens"] = v1_toks
            if v1_toks > 0:
                summary["token_reduction_pct_vs_v1"] = round(
                    100.0 * (v1_toks - cur_toks) / float(v1_toks), 2
                )
        out_path.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
        print(json.dumps(summary["summary"], indent=2))
    finally:
        subprocess.run(["qwen", "stop"], check=False)


if __name__ == "__main__":
    main()
