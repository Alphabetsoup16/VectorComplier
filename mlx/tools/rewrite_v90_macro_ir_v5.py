#!/usr/bin/env python3
"""Lossless Macro-IR v4 -> v5 literal-table rewriter and RealWorldBench_v2 compression audit.

Replaces canonical stack-neutral constant-building sub-sequences in Macro-IR v4 token streams
with single tokens `i32_lit_k` / `i64_lit_k` referencing the prompt-extracted literal table.
"""

from __future__ import annotations

import argparse
import json
import sys
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parents[2]
SDK_ROOT = REPO_ROOT / "sdk" / "python"
if str(SDK_ROOT) not in sys.path:
    sys.path.insert(0, str(SDK_ROOT))

from vectorcompiler.client import ManifoldClient  # noqa: E402
from vectorcompiler.mask import MaskOracle  # noqa: E402
from vectorcompiler.prompt_conditioning import extract_prompt_literals  # noqa: E402

_I32_MASK = 0xFFFFFFFF
_I64_MASK = 0xFFFFFFFFFFFFFFFF
_I32_SIGN = 0x80000000
_I64_SIGN = 0x8000000000000000


def _to_i32(v: int) -> int:
    u = v & _I32_MASK
    return u - 0x100000000 if u >= _I32_SIGN else u


def _to_u32(v: int) -> int:
    return v & _I32_MASK


def _to_i64(v: int) -> int:
    u = v & _I64_MASK
    return u - 0x10000000000000000 if u >= _I64_SIGN else u


def _to_u64(v: int) -> int:
    return v & _I64_MASK


def _i32_clz(v: int) -> int:
    u = _to_u32(v)
    return 32 if u == 0 else 32 - u.bit_length()


def _i32_ctz(v: int) -> int:
    u = _to_u32(v)
    if u == 0:
        return 32
    return (u & -u).bit_length() - 1


def _i32_popcnt(v: int) -> int:
    return _to_u32(v).bit_count()


def _i32_rotl(a: int, b: int) -> int:
    u = _to_u32(a)
    s = _to_u32(b) & 31
    return _to_i32(((u << s) | (u >> ((32 - s) & 31))) & _I32_MASK)


def _i32_rotr(a: int, b: int) -> int:
    u = _to_u32(a)
    s = _to_u32(b) & 31
    return _to_i32(((u >> s) | (u << ((32 - s) & 31))) & _I32_MASK)


def _trunc_div_s(a: int, b: int) -> int:
    q = abs(a) // abs(b)
    return -q if (a < 0) ^ (b < 0) else q


def _trunc_rem_s(a: int, b: int) -> int:
    r = abs(a) % abs(b)
    return -r if a < 0 else r


def _eval_i32_binop(op: str, a: int, b: int) -> int | None:
    if op == "i32_add":
        return _to_i32(a + b)
    if op == "i32_sub":
        return _to_i32(a - b)
    if op == "i32_mul":
        return _to_i32(a * b)
    if op == "i32_and":
        return _to_i32(a & b)
    if op == "i32_or":
        return _to_i32(a | b)
    if op == "i32_xor":
        return _to_i32(a ^ b)
    if op == "i32_shl":
        return _to_i32(_to_u32(a) << (_to_u32(b) & 31))
    if op == "i32_shr_s":
        return _to_i32(_to_i32(a) >> (_to_u32(b) & 31))
    if op == "i32_shr_u":
        return _to_i32(_to_u32(a) >> (_to_u32(b) & 31))
    if op == "i32_rotl":
        return _i32_rotl(a, b)
    if op == "i32_rotr":
        return _i32_rotr(a, b)
    if op == "i32_div_s":
        if b == 0 or (a == -0x80000000 and b == -1):
            return None
        return _to_i32(_trunc_div_s(a, b))
    if op == "i32_div_u":
        ub = _to_u32(b)
        if ub == 0:
            return None
        return _to_i32(_to_u32(a) // ub)
    if op == "i32_rem_s":
        if b == 0 or (a == -0x80000000 and b == -1):
            return None
        return _to_i32(_trunc_rem_s(a, b))
    if op == "i32_rem_u":
        ub = _to_u32(b)
        if ub == 0:
            return None
        return _to_i32(_to_u32(a) % ub)
    return None


def _eval_i64_binop(op: str, a: int, b: int) -> int | None:
    if op == "i64_add":
        return _to_i64(a + b)
    if op == "i64_sub":
        return _to_i64(a - b)
    if op == "i64_mul":
        return _to_i64(a * b)
    if op == "i64_and":
        return _to_i64(a & b)
    if op == "i64_or":
        return _to_i64(a | b)
    if op == "i64_xor":
        return _to_i64(a ^ b)
    if op == "i64_shl":
        return _to_i64(_to_u64(a) << (_to_u64(b) & 63))
    if op == "i64_shr_s":
        return _to_i64(_to_i64(a) >> (_to_u64(b) & 63))
    if op == "i64_shr_u":
        return _to_i64(_to_u64(a) >> (_to_u64(b) & 63))
    if op == "i64_div_s":
        if b == 0 or (a == -_I64_SIGN and b == -1):
            return None
        return _to_i64(_trunc_div_s(a, b))
    if op == "i64_div_u":
        ub = _to_u64(b)
        if ub == 0:
            return None
        return _to_i64(_to_u64(a) // ub)
    if op == "i64_rem_s":
        if b == 0 or (a == -_I64_SIGN and b == -1):
            return None
        return _to_i64(_trunc_rem_s(a, b))
    if op == "i64_rem_u":
        ub = _to_u64(b)
        if ub == 0:
            return None
        return _to_i64(_to_u64(a) % ub)
    return None


_I32_BINOPS = frozenset(
    {
        "i32_add",
        "i32_sub",
        "i32_mul",
        "i32_and",
        "i32_or",
        "i32_xor",
        "i32_shl",
        "i32_shr_s",
        "i32_shr_u",
        "i32_rotl",
        "i32_rotr",
        "i32_div_s",
        "i32_div_u",
        "i32_rem_s",
        "i32_rem_u",
    }
)
_I64_BINOPS = frozenset(
    {
        "i64_add",
        "i64_sub",
        "i64_mul",
        "i64_and",
        "i64_or",
        "i64_xor",
        "i64_shl",
        "i64_shr_s",
        "i64_shr_u",
        "i64_div_s",
        "i64_div_u",
        "i64_rem_s",
        "i64_rem_u",
    }
)
_I32_CMP_BINOPS = frozenset(
    {
        "i32_eq",
        "i32_ne",
        "i32_lt_s",
        "i32_lt_u",
        "i32_gt_s",
        "i32_gt_u",
        "i32_le_s",
        "i32_le_u",
        "i32_ge_s",
        "i32_ge_u",
    }
)
_I64_CMP_BINOPS = frozenset({"i64_eq", "i64_ne", "i64_lt_s", "i64_gt_s"})
_F32_BINOPS = frozenset({"f32_add", "f32_sub", "f32_mul", "f32_div"})
_F32_CMP_BINOPS = frozenset({"f32_eq", "f32_gt", "f32_lt", "f32_le", "f32_ge"})
_I32_UNOPS = frozenset({"i32_eqz", "i32_clz", "i32_ctz", "i32_popcnt"})
_F32_UNOPS = frozenset({"f32_neg", "f32_abs", "f32_sqrt"})


@dataclass
class _ConstNode:
    ty: str
    value: int
    start: int
    end: int
    children: list[_ConstNode] = field(default_factory=list)


def _collect_replacements(
    node: _ConstNode,
    i32_slots: dict[int, int],
    i64_slots: dict[int, int],
    out: list[tuple[int, int, str]],
) -> None:
    """Choose maximal disjoint constant spans that map to `i32_lit_k` / `i64_lit_k`."""
    span_len = node.end - node.start
    if span_len >= 2:
        if node.ty == "i32" and node.value in i32_slots:
            out.append((node.start, node.end, f"i32_lit_{i32_slots[node.value]}"))
            return
        if node.ty == "i64" and node.value in i64_slots:
            out.append((node.start, node.end, f"i64_lit_{i64_slots[node.value]}"))
            return
    for ch in node.children:
        _collect_replacements(ch, i32_slots, i64_slots, out)


def rewrite_tokens_to_macro_ir_v5(
    token_names: list[str],
    i32_lits: list[int],
    i64_lits: list[int],
) -> list[str]:
    """Losslessly rewrite Macro-IR v4 `token_names` using `i32_lit_k` / `i64_lit_k` slots."""
    if not i32_lits and not i64_lits:
        return list(token_names)

    i32_slots: dict[int, int] = {}
    for k, v in enumerate(i32_lits[:8]):
        wv = _to_i32(int(v))
        i32_slots.setdefault(wv, k)
    i64_slots: dict[int, int] = {}
    for k, v in enumerate(i64_lits[:4]):
        wv = _to_i64(int(v))
        i64_slots.setdefault(wv, k)

    stack: list[_ConstNode | None] = []
    frame_bases: list[int] = []
    finalized: list[_ConstNode] = []

    def finalize_pop(count: int = 1) -> None:
        base = frame_bases[-1] if frame_bases else 0
        for _ in range(count):
            if len(stack) > base:
                item = stack.pop()
                if item is not None:
                    finalized.append(item)

    def flush_above_base() -> None:
        base = frame_bases[-1] if frame_bases else 0
        while len(stack) > base:
            item = stack.pop()
            if item is not None:
                finalized.append(item)

    for idx, tok in enumerate(token_names):
        if tok.startswith("i32_const_"):
            val = _to_i32(int(tok[len("i32_const_") :]))
            stack.append(_ConstNode("i32", val, idx, idx + 1))
        elif tok.startswith("i64_const_"):
            val = _to_i64(int(tok[len("i64_const_") :]))
            stack.append(_ConstNode("i64", val, idx, idx + 1))
        elif (
            tok.startswith("f32_const_")
            or tok.startswith("local_get_")
            or tok
            in (
                "arena_mark",
                "arena_remaining",
            )
        ):
            stack.append(None)
        elif (
            tok.startswith("local_set_")
            or tok == "drop"
            or tok == "arena_reset"
            or tok.startswith("acc_add_l")
            or tok.startswith("acc_xor_l")
        ):
            finalize_pop(1)
        elif tok.startswith("zero_l"):
            pass
        elif tok in _I32_BINOPS:
            base = frame_bases[-1] if frame_bases else 0
            if len(stack) >= base + 2:
                b = stack.pop()
                a = stack.pop()
                if (
                    isinstance(a, _ConstNode)
                    and isinstance(b, _ConstNode)
                    and a.ty == "i32"
                    and b.ty == "i32"
                    and a.end == b.start
                    and b.end == idx
                ):
                    folded = _eval_i32_binop(tok, a.value, b.value)
                    if folded is not None:
                        stack.append(_ConstNode("i32", folded, a.start, idx + 1, [a, b]))
                        continue
                if a is not None:
                    finalized.append(a)
                if b is not None:
                    finalized.append(b)
            else:
                flush_above_base()
            stack.append(None)
        elif tok in _I64_BINOPS:
            base = frame_bases[-1] if frame_bases else 0
            if len(stack) >= base + 2:
                b = stack.pop()
                a = stack.pop()
                if (
                    isinstance(a, _ConstNode)
                    and isinstance(b, _ConstNode)
                    and a.ty == "i64"
                    and b.ty == "i64"
                    and a.end == b.start
                    and b.end == idx
                ):
                    folded = _eval_i64_binop(tok, a.value, b.value)
                    if folded is not None:
                        stack.append(_ConstNode("i64", folded, a.start, idx + 1, [a, b]))
                        continue
                if a is not None:
                    finalized.append(a)
                if b is not None:
                    finalized.append(b)
            else:
                flush_above_base()
            stack.append(None)
        elif tok in _I32_UNOPS:
            base = frame_bases[-1] if frame_bases else 0
            if len(stack) >= base + 1:
                a = stack.pop()
                if isinstance(a, _ConstNode) and a.ty == "i32" and a.end == idx:
                    if tok == "i32_eqz":
                        val = 1 if a.value == 0 else 0
                    elif tok == "i32_clz":
                        val = _i32_clz(a.value)
                    elif tok == "i32_ctz":
                        val = _i32_ctz(a.value)
                    else:
                        val = _i32_popcnt(a.value)
                    stack.append(_ConstNode("i32", val, a.start, idx + 1, [a]))
                    continue
                if a is not None:
                    finalized.append(a)
            stack.append(None)
        elif tok == "i64_extend_i32_s":
            base = frame_bases[-1] if frame_bases else 0
            if len(stack) >= base + 1:
                a = stack.pop()
                if isinstance(a, _ConstNode) and a.ty == "i32" and a.end == idx:
                    stack.append(
                        _ConstNode("i64", _to_i64(_to_i32(a.value)), a.start, idx + 1, [a])
                    )
                    continue
                if a is not None:
                    finalized.append(a)
            stack.append(None)
        elif tok == "i64_extend_i32_u":
            base = frame_bases[-1] if frame_bases else 0
            if len(stack) >= base + 1:
                a = stack.pop()
                if isinstance(a, _ConstNode) and a.ty == "i32" and a.end == idx:
                    stack.append(_ConstNode("i64", _to_u32(a.value), a.start, idx + 1, [a]))
                    continue
                if a is not None:
                    finalized.append(a)
            stack.append(None)
        elif tok == "i32_wrap_i64":
            base = frame_bases[-1] if frame_bases else 0
            if len(stack) >= base + 1:
                a = stack.pop()
                if isinstance(a, _ConstNode) and a.ty == "i64" and a.end == idx:
                    stack.append(_ConstNode("i32", _to_i32(a.value), a.start, idx + 1, [a]))
                    continue
                if a is not None:
                    finalized.append(a)
            stack.append(None)
        elif (
            tok in _I32_CMP_BINOPS
            or tok in _I64_CMP_BINOPS
            or tok in _F32_BINOPS
            or tok in _F32_CMP_BINOPS
        ):
            finalize_pop(2)
            stack.append(None)
        elif tok in _F32_UNOPS or tok in ("f32_convert_i32_s", "i32_trunc_f32_s", "arena_alloc"):
            finalize_pop(1)
            stack.append(None)
        elif tok == "select":
            finalize_pop(3)
            stack.append(None)
        elif tok.startswith("i32_load") or tok.startswith("f32_load") or tok.startswith("i64_load"):
            finalize_pop(1)
            stack.append(None)
        elif (
            tok.startswith("i32_store")
            or tok.startswith("f32_store")
            or tok.startswith("i64_store")
        ):
            finalize_pop(2)
        elif tok in ("load_u8_idx", "load_i32_idx", "load_i64_idx"):
            finalize_pop(2)
            stack.append(None)
        elif tok in ("store_u8_idx", "store_i32_idx", "store_i64_idx"):
            finalize_pop(3)
        elif tok.startswith("block_") or tok == "loop_void":
            frame_bases.append(len(stack))
        elif tok.startswith("if_"):
            finalize_pop(1)
            frame_bases.append(len(stack))
        elif tok.startswith("for_lt_l") or tok.startswith("for_le_l"):
            finalize_pop(2)
            frame_bases.append(len(stack))
        elif tok == "else":
            flush_above_base()
        elif tok in ("end", "for_end"):
            flush_above_base()
            if frame_bases:
                frame_bases.pop()
            # Push None for value-returning blocks/ifs conservatively (we flush stack anyway).
            # Actually if we pop exact base we shouldn't corrupt subsequent stack depth.
            # Safe because we only fold contiguous spans inside a single frame!
        elif tok.startswith("br_if_"):
            finalize_pop(1)
        elif tok == "return":
            flush_above_base()
        else:
            # Unknown / call_import / call_local: flush conservatively.
            flush_above_base()

    while stack:
        item = stack.pop()
        if item is not None:
            finalized.append(item)

    replacements: list[tuple[int, int, str]] = []
    for node in finalized:
        _collect_replacements(node, i32_slots, i64_slots, replacements)

    if not replacements:
        return list(token_names)

    # Sort disjoint spans and rewrite in one linear pass.
    replacements.sort(key=lambda r: (r[0], -r[1]))
    out: list[str] = []
    cursor = 0
    for start, end, lit_tok in replacements:
        if start < cursor:
            continue
        out.extend(token_names[cursor:start])
        out.append(lit_tok)
        cursor = end
    out.extend(token_names[cursor:])
    return out


def _decode_v5_module(
    task: dict[str, Any],
    token_names: list[str],
    i32_lits: list[int],
    i64_lits: list[int],
    manifold_bin: str | Path | None = None,
) -> dict[str, Any]:
    """Replay Macro-IR v5 `token_names` through `manifold mask-server` to produce validated IR."""
    param_types = list(task.get("param_types") or ["i32"])
    result_type = str(task.get("result_type") or "i32")
    locs = list(task.get("locals") or [])
    has_mem = bool(task.get("has_memory")) or (task.get("memory_pages") is not None)
    mem_pages = task.get("memory_pages") if has_mem else None
    if has_mem and mem_pages is None:
        mem_pages = 1
    max_body = max(len(token_names) + 4, 64)

    with MaskOracle(
        mode="typed_wasm",
        num_params=len(param_types),
        num_locals=len(locs),
        allow_memory=has_mem,
        memory_pages=mem_pages,
        max_body_tokens=max_body,
        max_control_depth=4,
        imports=list(task.get("imports") or []),
        helpers=list(task.get("helpers") or []),
        i32_lits=i32_lits,
        i64_lits=i64_lits,
        binary=manifold_bin,
    ) as oracle:
        assert oracle._proc.stdin is not None and oracle._proc.stdout is not None
        req: dict[str, Any] = {
            "mode": "typed_wasm",
            "param_types": param_types,
            "result_type": result_type,
            "locals": locs,
            "allow_memory": has_mem,
            "max_body_tokens": max_body,
            "max_control_depth": 4,
            "imports": list(task.get("imports") or []),
            "helpers": list(task.get("helpers") or []),
            "prefix_names": token_names,
            "decode": True,
        }
        if mem_pages is not None:
            req["memory_pages"] = mem_pages
        if i32_lits:
            req["i32_lits"] = i32_lits
        if i64_lits:
            req["i64_lits"] = i64_lits
        oracle._proc.stdin.write(json.dumps(req, separators=(",", ":")) + "\n")
        oracle._proc.stdin.flush()
        resp = json.loads(oracle._proc.stdout.readline())
        if not resp.get("ok") or not resp.get("finished") or resp.get("module") is None:
            raise RuntimeError(f"Failed to decode v5 tokens for {task.get('name')}: {resp}")
        return dict(resp["module"])


def _verify_task_wasmtime(
    client: ManifoldClient,
    task: dict[str, Any],
    module: dict[str, Any],
) -> bool:
    cases = list(task.get("hidden_cases") or [])
    if not cases:
        return False
    for case in cases:
        args = case["args"]
        expect = case["expect"]
        expect_val = expect[0] if isinstance(expect, list) else expect
        memory = case.get("expect_memory_hex")
        # RealWorldBench v2 encodes a zero-byte read with an empty prefix.
        if memory == "" and case.get("read_memory_len") == 0:
            memory = None
        res = client.run(
            args=args,
            ir=module,
            memory_hex=case.get("memory_hex"),
            expect_memory_hex=memory,
            read_memory_len=case.get("read_memory_len"),
        )
        if memory is not None and res.get("matched_expect") is not True:
            return False
        got = res.get("result_i32")
        if got is None:
            scalar = res.get("result_scalar")
            got = next(iter(scalar.values()), None) if isinstance(scalar, dict) else scalar
        if isinstance(expect_val, int) and isinstance(got, int):
            if _to_i32(got) != _to_i32(expect_val) and got != expect_val:
                return False
        elif got != expect_val:
            return False
    return True


def audit_suite(
    suite_path: Path,
    manifold_bin: Path | None = None,
    verify_wasmtime: bool = True,
) -> dict[str, Any]:
    """Rewrite and audit an entire benchmark suite (e.g., `RealWorldBench_v2`)."""
    data = json.loads(suite_path.read_text(encoding="utf-8"))
    tasks = data["tasks"]
    results: list[dict[str, Any]] = []
    total_before = 0
    total_after = 0
    passed_count = 0

    client: ManifoldClient | None = None
    if verify_wasmtime:
        client = ManifoldClient(binary=manifold_bin)
        client.__enter__()

    try:
        for task in tasks:
            name = task["name"]
            prompt = task["prompt"]
            v4_tokens = list(task["token_names"])
            i32_lits, i64_lits = extract_prompt_literals(prompt)
            v5_tokens = rewrite_tokens_to_macro_ir_v5(v4_tokens, i32_lits, i64_lits)
            before = len(v4_tokens)
            after = len(v5_tokens)
            total_before += before
            total_after += after

            verified: bool | None = None
            if verify_wasmtime:
                assert client is not None
                mod = _decode_v5_module(
                    task, v5_tokens, i32_lits, i64_lits, manifold_bin=manifold_bin
                )
                verified = _verify_task_wasmtime(client, task, mod)
                if verified:
                    passed_count += 1

            results.append(
                {
                    "name": name,
                    "before": before,
                    "after": after,
                    "saved": before - after,
                    "i32_lits": i32_lits,
                    "i64_lits": i64_lits,
                    "verified": verified,
                    "v5_tokens": v5_tokens,
                }
            )
    finally:
        if client is not None:
            client.__exit__(None, None, None)

    return {
        "suite": data.get("suite", str(suite_path)),
        "total_tasks": len(tasks),
        "verified_tasks": passed_count,
        "total_before": total_before,
        "total_after": total_after,
        "total_saved": total_before - total_after,
        "compression_pct": (100.0 * (total_before - total_after) / total_before)
        if total_before
        else 0.0,
        "tasks": results,
    }


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Macro-IR v4 -> v5 prompt-literal rewriter & audit."
    )
    parser.add_argument("--audit-suite", type=Path, required=True, help="Path to suite.json")
    parser.add_argument(
        "--manifold-bin", type=Path, default=None, help="Path to v5 manifold binary"
    )
    parser.add_argument("--no-verify", action="store_true", help="Skip Wasmtime execution check")
    parser.add_argument("--json-out", type=Path, default=None, help="Optional JSON report path")
    args = parser.parse_args()

    report = audit_suite(
        args.audit_suite,
        manifold_bin=args.manifold_bin,
        verify_wasmtime=not args.no_verify,
    )
    print(f"Suite: {report['suite']} ({report['verified_tasks']}/{report['total_tasks']} verified)")
    print(
        f"Total tokens: {report['total_before']} -> {report['total_after']} "
        f"(saved {report['total_saved']}, -{report['compression_pct']:.2f}%)"
    )
    print(f"{'Task':<30s} {'v4':>4s} {'v5':>4s} {'save':>5s} {'ok':>4s}  i32_lits")
    print("-" * 78)
    for r in report["tasks"]:
        if r["saved"] > 0 or r["name"] in {
            "fnv1a_byte_slice",
            "adler32_byte_slice",
            "murmur3_fmix32",
            "deterministic_hash_bucket",
            "bps_fee_capped",
            "fx_convert_fixed4",
        }:
            status = "SKIP" if r["verified"] is None else ("OK" if r["verified"] else "FAIL")
            print(
                f"{r['name']:<30s} {r['before']:4d} {r['after']:4d} "
                f"{-r['saved']:5d} {status:>4s}  {r['i32_lits']}"
            )
    if args.json_out is not None:
        args.json_out.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    return 0 if args.no_verify or report["verified_tasks"] == report["total_tasks"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
