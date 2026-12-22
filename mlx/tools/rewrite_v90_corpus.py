#!/usr/bin/env python3
"""Rewrite full JSONL SFT train/val corpora from Macro-IR v4 (160) to Macro-IR v5 (172).

Uses prompt-extracted literal slots (`extract_prompt_literals`) and lossless token rewriting
(`rewrite_tokens_to_macro_ir_v5`). Verifies live Wasmtime execution equivalence on every changed
row (via `vectorcompiler._vc_py` batch acceleration when available, or persistent `manifold`
subprocesses) and asserts zero prompt/family leakage between rewritten train and val splits.
"""

from __future__ import annotations

import argparse
import hashlib
import importlib
import json
import math
import os
import re
import shutil
import subprocess
import sys
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parents[2]
SDK_ROOT = REPO_ROOT / "sdk" / "python"
TOOLS_ROOT = REPO_ROOT / "mlx" / "tools"
for _p in (SDK_ROOT, TOOLS_ROOT):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

from rewrite_v90_macro_ir_v5 import rewrite_tokens_to_macro_ir_v5  # noqa: E402
from vectorcompiler.prompt_conditioning import extract_prompt_literals  # noqa: E402

CANONICAL_VOCAB_RS = REPO_ROOT / "crates" / "vc-bridge" / "src" / "typed_decoder.rs"
V4_VOCAB_SIZE = 160
V5_VOCAB_SIZE = 172


def load_canonical_vocab() -> tuple[tuple[str, ...], tuple[str, ...], dict[str, int]]:
    """Load canonical `(v4_160, v5_172, v5_name_to_id)` directly from Rust `typed_decoder.rs`."""
    rs_txt = CANONICAL_VOCAB_RS.read_text(encoding="utf-8")
    m = re.search(r"pub const TYPED_VOCAB_NAMES:.*?\[(.*?)\];", rs_txt, re.S)
    if m is None:
        raise RuntimeError(f"Could not find TYPED_VOCAB_NAMES in {CANONICAL_VOCAB_RS}")
    v5_list = re.findall(r'"([^"]+)"', m.group(1))
    if len(v5_list) != V5_VOCAB_SIZE:
        raise RuntimeError(f"Expected {V5_VOCAB_SIZE} canonical tokens, got {len(v5_list)}")
    expected_extra = [f"i32_lit_{i}" for i in range(8)] + [f"i64_lit_{i}" for i in range(4)]
    if v5_list[V4_VOCAB_SIZE:] != expected_extra:
        raise RuntimeError(f"Unexpected v5 extra tokens: {v5_list[V4_VOCAB_SIZE:]}")
    v5_vocab = tuple(v5_list)
    v4_vocab = v5_vocab[:V4_VOCAB_SIZE]
    return v4_vocab, v5_vocab, {name: idx for idx, name in enumerate(v5_vocab)}


def _norm_split_prompt(text: str) -> str:
    """Operator-preserving prompt normalization matching `train_v40_sft_cloud.py`."""
    return re.sub(r"\s+", " ", str(text).strip().lower()).rstrip(".").strip()


def _guarded_family(row: dict[str, Any]) -> str | None:
    fam = str(row.get("family") or "").strip()
    src = str(row.get("source") or "").strip()
    if fam and (fam.startswith(("v44", "v81")) or src.startswith(("v44", "v81"))):
        return fam
    return None


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _try_import_native_batch() -> Any | None:
    for mod_name in ("vectorcompiler._vc_py", "_vc_py"):
        try:
            mod = importlib.import_module(mod_name)
        except ImportError:
            continue
        if callable(getattr(mod, "mask_step_batch", None)) and callable(
            getattr(mod, "eval_cases_batch", None)
        ):
            return mod
    return None


def _resolve_manifold_bin(explicit: Path | None) -> Path:
    if explicit is not None:
        if not explicit.is_file():
            raise FileNotFoundError(f"--manifold-bin does not exist: {explicit}")
        return explicit
    env_bin = os.environ.get("MANIFOLD_BIN")
    if env_bin and Path(env_bin).is_file():
        return Path(env_bin)
    for cand in (
        REPO_ROOT / "target" / "release" / "manifold",
        REPO_ROOT / "target" / "debug" / "manifold",
    ):
        if cand.is_file():
            return cand
    found = shutil.which("manifold")
    if found:
        return Path(found)
    raise FileNotFoundError("Could not locate `manifold` binary; pass --manifold-bin")


def _normalize_helpers_imports(
    row: dict[str, Any],
) -> tuple[
    list[dict[str, Any]],
    list[dict[str, Any]],
    list[dict[str, Any]] | None,
    list[dict[str, Any]] | None,
]:
    helpers = list(row.get("helpers") or []) or None
    imports = list(row.get("imports") or []) or None
    f_helpers = [h["sig"] if isinstance(h.get("sig"), dict) else h for h in (helpers or [])]
    f_imports: list[dict[str, Any]] = []
    for imp in imports or []:
        if isinstance(imp.get("params"), int):
            f_imports.append(imp)
        else:
            sig = imp.get("sig") or {}
            f_imports.append(
                {
                    "module": imp["module"],
                    "name": imp["name"],
                    "params": len(sig.get("params") or []),
                    "result": str((sig.get("results") or ["i32"])[0]),
                }
            )
    return f_helpers, f_imports, helpers, imports


def _build_decode_req(
    row: dict[str, Any],
    token_names: list[str],
    i32_lits: list[int],
    i64_lits: list[int],
) -> tuple[dict[str, Any], list[dict[str, Any]] | None, list[dict[str, Any]] | None]:
    param_types = [str(p) for p in (row.get("param_types") or ["i32"])]
    result_type = str(row.get("result_type") or "i32")
    locs = [str(x) for x in (row.get("locals") or [])]
    has_mem = bool(row.get("has_memory")) or (row.get("memory_pages") is not None)
    f_helpers, f_imports, helpers, imports = _normalize_helpers_imports(row)
    req: dict[str, Any] = {
        "mode": "typed_wasm",
        "param_types": param_types,
        "result_type": result_type,
        "num_locals": len(locs),
        "locals": locs,
        "allow_memory": has_mem,
        "max_body_tokens": max(len(token_names) + 4, 128),
        "max_control_depth": 6,
        "imports": f_imports,
        "helpers": f_helpers,
        "prefix_names": token_names,
        "decode": True,
        "i32_lits": list(i32_lits),
        "i64_lits": list(i64_lits),
    }
    mem_pages = row.get("memory_pages")
    if has_mem and mem_pages is not None:
        req["memory_pages"] = int(mem_pages)
    return req, helpers, imports


def _normalize_typed_cases(row: dict[str, Any]) -> list[dict[str, Any]]:
    pt = [str(p) for p in (row.get("param_types") or ["i32"])]
    rt = str(row.get("result_type") or "i32")
    out: list[dict[str, Any]] = []
    for c in row.get("cases") or []:
        raw_args = c.get("args") or []
        typed_args = [
            a
            if isinstance(a, dict) and "type" in a
            else {
                "type": pt[i] if i < len(pt) else "i32",
                "value": float(a) if (pt[i] if i < len(pt) else "i32") == "f32" else int(a),
            }
            for i, a in enumerate(raw_args)
        ]
        raw_expect = c.get("expect")
        if isinstance(raw_expect, dict) and "type" in raw_expect:
            expect = raw_expect
        else:
            expect = {
                "type": rt,
                "value": float(raw_expect) if rt == "f32" else int(raw_expect),
            }
        tc: dict[str, Any] = {"args": typed_args, "expect": expect}
        for key in ("memory_hex", "expect_memory_hex", "read_memory_offset", "read_memory_len"):
            if c.get(key) is not None:
                tc[key] = c[key]
        out.append(tc)
    return out


class _VerifyBackend:
    """Fast batch decoder + Wasmtime verifier (`_vc_py` native or persistent `manifold`)."""

    def __init__(self, manifold_bin: Path | None, *, prefer_native: bool = True) -> None:
        self._native: Any | None = _try_import_native_batch() if prefer_native else None
        self._mask_proc: subprocess.Popen[str] | None = None
        self._exec_proc: subprocess.Popen[str] | None = None
        self._env = {**os.environ, "RUST_LOG": "error"}
        if self._native is not None:
            self.backend_name = f"native_py_{self._native.abi_version()}"
            return
        resolved = _resolve_manifold_bin(manifold_bin)
        self.backend_name = f"subprocess:{resolved.name}"
        self._mask_proc = subprocess.Popen(
            [str(resolved), "mask-server"],
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=subprocess.DEVNULL,
            text=True,
            bufsize=1,
            env=self._env,
        )
        self._exec_proc = subprocess.Popen(
            [str(resolved), "mcp"],
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=subprocess.DEVNULL,
            text=True,
            bufsize=1,
            env=self._env,
        )
        assert self._exec_proc.stdin is not None and self._exec_proc.stdout is not None
        self._exec_proc.stdin.write(
            json.dumps(
                {
                    "jsonrpc": "2.0",
                    "id": 1,
                    "method": "initialize",
                    "params": {
                        "protocolVersion": "2024-11-05",
                        "capabilities": {},
                        "clientInfo": {"name": "vc-v90-rewrite", "version": "1.0"},
                    },
                }
            )
            + "\n"
        )
        self._exec_proc.stdin.flush()
        self._exec_proc.stdout.readline()
        self._exec_proc.stdin.write(
            json.dumps({"jsonrpc": "2.0", "method": "notifications/initialized"}) + "\n"
        )
        self._exec_proc.stdin.flush()

    def close(self) -> None:
        for p in (self._mask_proc, self._exec_proc):
            if p is None:
                continue
            try:
                if p.stdin:
                    p.stdin.close()
                p.wait(timeout=3)
            except Exception:
                p.kill()

    def __enter__(self) -> _VerifyBackend:
        return self

    def __exit__(self, *_exc: object) -> None:
        self.close()

    def decode_batch(
        self,
        items: list[tuple[dict[str, Any], list[str], list[int], list[int]]],
    ) -> list[dict[str, Any] | None]:
        if not items:
            return []
        reqs: list[dict[str, Any]] = []
        extras: list[tuple[list[dict[str, Any]] | None, list[dict[str, Any]] | None]] = []
        for row, toks, i32_lits, i64_lits in items:
            req, helpers, imports = _build_decode_req(row, toks, i32_lits, i64_lits)
            reqs.append(req)
            extras.append((helpers, imports))
        if self._native is not None:
            raw = self._native.mask_step_batch(json.dumps(reqs, separators=(",", ":")))
            parsed = json.loads(raw)
            out: list[dict[str, Any] | None] = []
            for resp, (helpers, imports) in zip(parsed, extras, strict=True):
                if (
                    not isinstance(resp, dict)
                    or not resp.get("ok")
                    or not (resp.get("is_finished") or resp.get("finished"))
                ):
                    out.append(None)
                    continue
                mod = resp.get("module") if isinstance(resp.get("module"), dict) else None
                if mod is not None:
                    if helpers:
                        mod["helpers"] = helpers
                    if imports:
                        mod["imports"] = imports
                out.append(mod)
            return out
        assert self._mask_proc is not None
        assert self._mask_proc.stdin is not None and self._mask_proc.stdout is not None
        out = []
        for req, (helpers, imports) in zip(reqs, extras, strict=True):
            self._mask_proc.stdin.write(json.dumps(req, separators=(",", ":")) + "\n")
            self._mask_proc.stdin.flush()
            line = self._mask_proc.stdout.readline()
            if not line:
                out.append(None)
                continue
            resp = json.loads(line)
            res = resp.get("result") or resp
            is_fin = bool(res.get("is_finished") or res.get("finished"))
            if not resp.get("ok") or not is_fin:
                out.append(None)
                continue
            mod = res.get("module") if isinstance(res.get("module"), dict) else None
            if mod is not None:
                if helpers:
                    mod["helpers"] = helpers
                if imports:
                    mod["imports"] = imports
            out.append(mod)
        return out

    def _run_case_mcp(
        self, mod: dict[str, Any], case: dict[str, Any], req_id: int
    ) -> dict[str, Any]:
        assert self._exec_proc is not None
        assert self._exec_proc.stdin is not None and self._exec_proc.stdout is not None
        payload: dict[str, Any] = {
            "ir": mod,
            "typed_args": case["args"],
            "fuel": 300_000,
            "link_builtin": bool(mod.get("imports")),
            "trace": False,
        }
        if case.get("memory_hex") is not None:
            payload["memory_hex"] = case["memory_hex"]
        if case.get("read_memory_offset") is not None:
            payload["read_memory_offset"] = case["read_memory_offset"]
        exp_mem = case.get("expect_memory_hex")
        if exp_mem is not None:
            payload["expect_memory_hex"] = str(exp_mem)
            payload["read_memory_len"] = int(
                case.get("read_memory_len") or max(8, len(str(exp_mem)) // 2)
            )
        elif case.get("read_memory_len") is not None:
            payload["read_memory_len"] = int(case["read_memory_len"])
        req = {
            "jsonrpc": "2.0",
            "id": req_id,
            "method": "tools/call",
            "params": {"name": "manifold_run", "arguments": payload},
        }
        self._exec_proc.stdin.write(json.dumps(req, separators=(",", ":")) + "\n")
        self._exec_proc.stdin.flush()
        line = self._exec_proc.stdout.readline()
        if not line:
            return {"ok": False, "trapped": False, "value": None, "type": None, "mem_hex": None}
        res = json.loads(line).get("result") or {}
        out = res.get("structuredContent")
        if not isinstance(out, dict):
            for item in res.get("content") or []:
                if isinstance(item, dict) and item.get("type") == "text":
                    try:
                        out = json.loads(item["text"])
                        break
                    except Exception:
                        pass
        if not isinstance(out, dict):
            return {"ok": False, "trapped": False, "value": None, "type": None, "mem_hex": None}
        sc = out.get("result_scalar") or {}
        return {
            "ok": bool(out.get("ok")),
            "trapped": bool(out.get("trapped")),
            "type": sc.get("type"),
            "value": sc.get("value"),
            "mem_hex": out.get("memory_hex"),
            "matched_expect": out.get("matched_expect"),
        }

    @staticmethod
    def _results_equal(a: dict[str, Any], b: dict[str, Any]) -> bool:
        if a["ok"] != b["ok"] or a["trapped"] != b["trapped"] or a["type"] != b["type"]:
            return False
        if a["mem_hex"] != b["mem_hex"] or a.get("matched_expect") != b.get("matched_expect"):
            return False
        va, vb = a["value"], b["value"]
        if isinstance(va, float) and isinstance(vb, float):
            return (math.isnan(va) and math.isnan(vb)) or va == vb
        return va == vb

    def verify_equiv_batch(
        self,
        pairs: list[tuple[dict[str, Any] | None, dict[str, Any] | None, list[dict[str, Any]]]],
    ) -> list[tuple[bool, str]]:
        if not pairs:
            return []
        if self._native is not None:
            reqs: list[dict[str, Any]] = []
            idx_map: list[int] = []
            results: list[tuple[bool, str]] = [(False, "uninitialized")] * len(pairs)
            for i, (m4, m5, cases) in enumerate(pairs):
                if m4 is None:
                    results[i] = (False, "v4_decode_failed")
                elif m5 is None:
                    results[i] = (False, "v5_decode_failed")
                elif not cases:
                    results[i] = (True, "decode_only")
                else:
                    reqs.append({"ir": m4, "cases": cases, "fuel": 300_000})
                    reqs.append({"ir": m5, "cases": cases, "fuel": 300_000})
                    idx_map.append(i)
            if reqs:
                parsed = json.loads(
                    self._native.eval_cases_batch(json.dumps(reqs, separators=(",", ":")))
                )
                for j, orig_i in enumerate(idx_map):
                    r4 = parsed[2 * j]
                    r5 = parsed[2 * j + 1]
                    eq = (
                        bool(r4.get("all_passed")) == bool(r5.get("all_passed"))
                        and int(r4.get("passed", -1)) == int(r5.get("passed", -2))
                        and bool(r4.get("trapped")) == bool(r5.get("trapped"))
                    )
                    results[orig_i] = (eq, "wasmtime_ok" if eq else "wasmtime_mismatch")
            return results

        results = []
        req_id = 10
        for m4, m5, cases in pairs:
            if m4 is None:
                results.append((False, "v4_decode_failed"))
                continue
            if m5 is None:
                results.append((False, "v5_decode_failed"))
                continue
            if not cases:
                results.append((True, "decode_only"))
                continue
            ok = True
            for c in cases:
                r4 = self._run_case_mcp(m4, c, req_id)
                req_id += 1
                r5 = self._run_case_mcp(m5, c, req_id)
                req_id += 1
                if not self._results_equal(r4, r5):
                    ok = False
                    break
            results.append((ok, "wasmtime_ok" if ok else "wasmtime_mismatch"))
        return results


def _rewrite_split(
    split_name: str,
    in_path: Path,
    out_path: Path,
    v4_vocab: tuple[str, ...],
    v5_name_to_id: dict[str, int],
    *,
    verifier: _VerifyBackend | None,
    allow_fallback: bool,
    batch_size: int = 256,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    raw_rows = [
        json.loads(line)
        for line in in_path.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    out_rows: list[dict[str, Any]] = []
    changed_indices: list[int] = []
    pending_v4: list[tuple[dict[str, Any], list[str], list[int], list[int]]] = []
    pending_v5: list[tuple[dict[str, Any], list[str], list[int], list[int]]] = []
    pending_cases: list[list[dict[str, Any]]] = []
    pending_v4_ids: list[list[int]] = []

    tokens_before = 0
    tokens_after = 0
    changed_rows = 0
    verified_wasmtime = 0
    decode_only_verified = 0
    fallback_kept_v4 = 0
    mismatches: list[dict[str, Any]] = []

    def _flush_pending() -> None:
        nonlocal verified_wasmtime, decode_only_verified, fallback_kept_v4
        if not pending_v4:
            return
        assert verifier is not None
        mods_v4 = verifier.decode_batch(pending_v4)
        mods_v5 = verifier.decode_batch(pending_v5)
        pairs = list(zip(mods_v4, mods_v5, pending_cases, strict=True))
        checks = verifier.verify_equiv_batch(pairs)
        for row_idx, v4_ids, (ok, reason) in zip(
            changed_indices, pending_v4_ids, checks, strict=True
        ):
            if ok:
                if reason == "decode_only":
                    decode_only_verified += 1
                else:
                    verified_wasmtime += 1
            else:
                mismatches.append(
                    {
                        "split": split_name,
                        "row_index": row_idx,
                        "reason": reason,
                        "prompt_preview": str(out_rows[row_idx].get("prompt") or "")[:120],
                    }
                )
                if allow_fallback:
                    out_rows[row_idx]["ids"] = v4_ids
                    out_rows[row_idx]["v5_ids_len"] = len(v4_ids)
                    fallback_kept_v4 += 1
        changed_indices.clear()
        pending_v4.clear()
        pending_v5.clear()
        pending_cases.clear()
        pending_v4_ids.clear()

    for idx, row in enumerate(raw_rows):
        v4_ids = [int(x) for x in (row.get("ids") or [])]
        for tid in v4_ids:
            if not (0 <= tid < V4_VOCAB_SIZE):
                raise ValueError(
                    f"[{split_name}] row {idx}: token id {tid} out of v4 range [0, {V4_VOCAB_SIZE})"
                )
        v4_tokens = [v4_vocab[tid] for tid in v4_ids]
        prompt = str(row.get("prompt") or "")
        i32_lits, i64_lits = extract_prompt_literals(prompt)
        v5_tokens = rewrite_tokens_to_macro_ir_v5(v4_tokens, i32_lits, i64_lits)
        v5_ids = [v5_name_to_id[t] for t in v5_tokens]
        changed = v5_tokens != v4_tokens
        if changed:
            changed_rows += 1
        new_row = dict(row)
        new_row["ids"] = v5_ids
        new_row["v4_ids_len"] = len(v4_ids)
        new_row["v5_ids_len"] = len(v5_ids)
        new_row["i32_lits"] = i32_lits
        new_row["i64_lits"] = i64_lits
        new_row["ir_vocab_version"] = "v5"
        out_rows.append(new_row)
        tokens_before += len(v4_ids)

        if changed and verifier is not None:
            changed_indices.append(idx)
            pending_v4.append((row, v4_tokens, [], []))
            pending_v5.append((row, v5_tokens, i32_lits, i64_lits))
            pending_cases.append(_normalize_typed_cases(row))
            pending_v4_ids.append(v4_ids)
            if len(pending_v4) >= batch_size:
                _flush_pending()

    _flush_pending()
    tokens_after = sum(len(r["ids"]) for r in out_rows)

    if mismatches and not allow_fallback:
        raise RuntimeError(
            f"[{split_name}] {len(mismatches)} Wasmtime/decode verification mismatch(es); "
            f"first={mismatches[0]}"
        )

    out_path.parent.mkdir(parents=True, exist_ok=True)
    with out_path.open("w", encoding="utf-8") as fh:
        for r in out_rows:
            fh.write(json.dumps(r, separators=(",", ":")) + "\n")

    saved = tokens_before - tokens_after
    stats = {
        "input_file": str(in_path),
        "input_sha256": _sha256_file(in_path),
        "output_file": str(out_path),
        "output_sha256": _sha256_file(out_path),
        "total_rows": len(raw_rows),
        "changed_rows": changed_rows,
        "unchanged_rows": len(raw_rows) - changed_rows,
        "fallback_kept_v4": fallback_kept_v4,
        "tokens_before": tokens_before,
        "tokens_after": tokens_after,
        "tokens_saved": saved,
        "compression_pct": round(100.0 * saved / tokens_before, 4) if tokens_before else 0.0,
        "wasmtime_verified_changed": verified_wasmtime,
        "decode_only_verified_changed": decode_only_verified,
        "mismatches": len(mismatches),
        "mismatch_samples": mismatches[:10],
    }
    return out_rows, stats


def check_split_leakage(
    train_rows: list[dict[str, Any]], val_rows: list[dict[str, Any]]
) -> dict[str, Any]:
    """Assert zero normalized prompt overlap and zero `v44`/`v81` family overlap."""
    train_prompts = {
        _norm_split_prompt(r.get("prompt") or "") for r in train_rows if r.get("prompt")
    }
    val_prompts = {_norm_split_prompt(r.get("prompt") or "") for r in val_rows if r.get("prompt")}
    prompt_overlap = sorted(train_prompts & val_prompts)

    train_fams = {f for r in train_rows if (f := _guarded_family(r)) is not None}
    val_fams = {f for r in val_rows if (f := _guarded_family(r)) is not None}
    family_overlap = sorted(train_fams & val_fams)

    return {
        "prompt_overlap_count": len(prompt_overlap),
        "prompt_overlap_samples": prompt_overlap[:5],
        "guarded_family_overlap_count": len(family_overlap),
        "guarded_family_overlap_samples": family_overlap[:5],
        "ok": len(prompt_overlap) == 0 and len(family_overlap) == 0,
    }


def rewrite_corpus(
    *,
    train_in: Path,
    val_in: Path,
    out_dir: Path,
    manifold_bin: Path | None = None,
    verify_wasmtime: bool = True,
    allow_fallback: bool = False,
    prefer_native: bool = True,
    batch_size: int = 256,
) -> dict[str, Any]:
    v4_vocab, _v5_vocab, v5_name_to_id = load_canonical_vocab()
    out_dir.mkdir(parents=True, exist_ok=True)
    train_out = out_dir / "v90_v5_repaired_train.jsonl"
    val_out = out_dir / "v90_v5_val.jsonl"
    stats_out = out_dir / "v90_rewrite_stats.json"

    backend_name = "skipped"
    if verify_wasmtime:
        with _VerifyBackend(manifold_bin, prefer_native=prefer_native) as verifier:
            backend_name = verifier.backend_name
            train_rows, train_stats = _rewrite_split(
                "train",
                train_in,
                train_out,
                v4_vocab,
                v5_name_to_id,
                verifier=verifier,
                allow_fallback=allow_fallback,
                batch_size=batch_size,
            )
            val_rows, val_stats = _rewrite_split(
                "val",
                val_in,
                val_out,
                v4_vocab,
                v5_name_to_id,
                verifier=verifier,
                allow_fallback=allow_fallback,
                batch_size=batch_size,
            )
    else:
        train_rows, train_stats = _rewrite_split(
            "train",
            train_in,
            train_out,
            v4_vocab,
            v5_name_to_id,
            verifier=None,
            allow_fallback=allow_fallback,
            batch_size=batch_size,
        )
        val_rows, val_stats = _rewrite_split(
            "val",
            val_in,
            val_out,
            v4_vocab,
            v5_name_to_id,
            verifier=None,
            allow_fallback=allow_fallback,
            batch_size=batch_size,
        )

    leakage = check_split_leakage(train_rows, val_rows)
    if not leakage["ok"]:
        raise RuntimeError(f"Train/val split leakage detected: {leakage}")

    total_before = train_stats["tokens_before"] + val_stats["tokens_before"]
    total_after = train_stats["tokens_after"] + val_stats["tokens_after"]
    total_saved = total_before - total_after
    report = {
        "ir_vocab_version": "v5",
        "vocab_size": V5_VOCAB_SIZE,
        "verify_wasmtime": verify_wasmtime,
        "allow_fallback": allow_fallback,
        "backend": backend_name,
        "total_rows": train_stats["total_rows"] + val_stats["total_rows"],
        "changed_rows": train_stats["changed_rows"] + val_stats["changed_rows"],
        "fallback_kept_v4": train_stats["fallback_kept_v4"] + val_stats["fallback_kept_v4"],
        "tokens_before": total_before,
        "tokens_after": total_after,
        "tokens_saved": total_saved,
        "compression_pct": round(100.0 * total_saved / total_before, 4) if total_before else 0.0,
        "leakage": leakage,
        "train": train_stats,
        "val": val_stats,
    }
    stats_out.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    return report


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Rewrite Macro-IR v4 JSONL corpora to v5 with Wasmtime & leakage checks."
    )
    parser.add_argument("--train-in", type=Path, required=True)
    parser.add_argument("--val-in", type=Path, required=True)
    parser.add_argument("--out-dir", type=Path, required=True)
    parser.add_argument("--manifold-bin", type=Path, default=None)
    parser.add_argument("--allow-fallback", action="store_true")
    parser.add_argument("--no-verify", action="store_true")
    parser.add_argument("--no-native", action="store_true")
    parser.add_argument("--batch-size", type=int, default=256)
    args = parser.parse_args()

    report = rewrite_corpus(
        train_in=args.train_in,
        val_in=args.val_in,
        out_dir=args.out_dir,
        manifold_bin=args.manifold_bin,
        verify_wasmtime=not args.no_verify,
        allow_fallback=args.allow_fallback,
        prefer_native=not args.no_native,
        batch_size=args.batch_size,
    )
    print(
        f"Rewrote {report['total_rows']} rows (changed={report['changed_rows']}, "
        f"fallback={report['fallback_kept_v4']}) | tokens {report['tokens_before']} -> "
        f"{report['tokens_after']} (-{report['compression_pct']:.2f}%) | "
        f"backend={report['backend']} | leakage_ok={report['leakage']['ok']}",
        flush=True,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
