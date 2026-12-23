"""Normalize benchmark signatures and verify candidate instructions."""

from __future__ import annotations

import json
from pathlib import Path
from typing import TYPE_CHECKING, Any

from benchmark_prompts import build_order_sensitivity_suite

if TYPE_CHECKING:
    from vectorcompiler import MaskOracle

ROOT = Path(__file__).resolve().parent.parent
MAX_SEQ_LEN = 128

MAX_CONTROL_DEPTH = 6


def _typed_sig_id(
    param_types: list[str],
    result_type: str,
    has_memory: bool,
    has_locals: bool,
) -> int:
    if has_memory:
        return 3
    if has_locals:
        return 4
    if result_type == "f32" or "f32" in param_types:
        return 2
    if result_type == "i64" or "i64" in param_types:
        return 1
    return 0


def _format_mask_helpers(helpers: list[dict[str, Any]] | None) -> list[dict[str, Any]]:
    out: list[dict[str, Any]] = []
    for h in helpers or []:
        if "sig" in h and isinstance(h["sig"], dict):
            out.append(h["sig"])
        else:
            out.append(h)
    return out


def _format_mask_imports(imports: list[dict[str, Any]] | None) -> list[dict[str, Any]]:
    out: list[dict[str, Any]] = []
    for imp in imports or []:
        if "params" in imp and isinstance(imp["params"], int):
            out.append(imp)
        else:
            sig = imp.get("sig") or {}
            params_list = sig.get("params") or []
            res_list = sig.get("results") or ["i32"]
            out.append(
                {
                    "module": imp["module"],
                    "name": imp["name"],
                    "params": len(params_list),
                    "result": str(res_list[0]) if res_list else "i32",
                }
            )
    return out


def _verify_tokens_with_oracle(
    oracle: MaskOracle,
    toks: list[str],
    *,
    param_types: list[str],
    result_type: str,
    locs: list[str],
    allow_memory: bool,
    helpers: list[dict[str, Any]] | None = None,
    imports: list[dict[str, Any]] | None = None,
) -> dict[str, Any] | None:
    assert oracle._proc.stdin is not None and oracle._proc.stdout is not None
    req = {
        "mode": "typed_wasm",
        "param_types": param_types,
        "result_type": result_type,
        "num_locals": len(locs),
        "locals": locs,
        "allow_memory": allow_memory,
        "max_body_tokens": MAX_SEQ_LEN,
        "max_control_depth": MAX_CONTROL_DEPTH,
        "imports": _format_mask_imports(imports),
        "helpers": _format_mask_helpers(helpers),
        "prefix_names": toks,
        "decode": True,
    }
    oracle._proc.stdin.write(json.dumps(req, separators=(",", ":")) + "\n")
    oracle._proc.stdin.flush()
    resp = json.loads(oracle._proc.stdout.readline())
    if not (resp.get("ok") and resp.get("finished")):
        return None
    mod = resp.get("module")
    return mod if isinstance(mod, dict) else None


def _load_all_eval_exclusions() -> tuple[set[str], set[tuple[str, ...]], set[tuple[int, str]]]:
    """Load strict exclusions across ALL 5 evaluation suites."""
    prompts: set[str] = set()
    tokens: set[tuple[str, ...]] = set()
    digests: set[tuple[int, str]] = set()

    plb = json.loads((ROOT / "benchmarks" / "prompt_latent_bench_v1" / "suite.json").read_text())
    for k in ("zero_shot_tasks", "disambiguation_tasks"):
        for t in plb.get(k, []):
            prompts.add(str(t["prompt"]).strip().lower())
            if t.get("ref_tokens"):
                tokens.add(tuple(t["ref_tokens"]))
            if t.get("behavior_digest"):
                digests.add((int(t["sig_id"]), str(t["behavior_digest"])))

    for t in build_order_sensitivity_suite():
        prompts.add(str(t["prompt"]).strip().lower())
        if t.get("tok_names"):
            tokens.add(tuple(t["tok_names"]))

    sl = json.loads((ROOT / "benchmarks" / "slice_bench_v1" / "suite.json").read_text())
    for t in sl["tasks"]:
        for key in ("prompt", "paraphrase"):
            if t.get(key):
                prompts.add(str(t[key]).strip().lower())
        if t.get("token_names"):
            tokens.add(tuple(t["token_names"]))
        if t.get("behavior_digest"):
            digests.add((int(t["sig_id"]), str(t["behavior_digest"])))

    cp = json.loads((ROOT / "benchmarks" / "compositional_bench_v1" / "suite.json").read_text())
    for t in cp["tasks"]:
        for key in ("prompt", "paraphrase"):
            if t.get(key):
                prompts.add(str(t[key]).strip().lower())
        if t.get("ref_tokens"):
            tokens.add(tuple(t["ref_tokens"]))
        if t.get("behavior_digest"):
            digests.add((int(t["sig_id"]), str(t["behavior_digest"])))

    ag = json.loads((ROOT / "benchmarks" / "algo_bench_v1" / "suite.json").read_text())
    for t in ag["tasks"]:
        prompts.add(str(t["prompt"]).strip().lower())
        if t.get("ref_tokens"):
            tokens.add(tuple(t["ref_tokens"]))
        if t.get("behavior_digest"):
            digests.add((int(t["sig_id"]), str(t["behavior_digest"])))

    ext_path = ROOT / "benchmarks" / "external_transfer_v1" / "suite.json"
    if ext_path.is_file():
        ext = json.loads(ext_path.read_text())
        for t in ext.get("tasks", []):
            if t.get("prompt"):
                prompts.add(str(t["prompt"]).strip().lower())
            if t.get("ref_tokens"):
                tokens.add(tuple(t["ref_tokens"]))
            if t.get("behavior_digest"):
                digests.add((int(t["sig_id"]), str(t["behavior_digest"])))

    return prompts, tokens, digests
