#!/usr/bin/env python3
"""Lossless Structured Macro-IR Codec (`120`-token vocab, backward-compatible with `105`).

Deterministically folds raw stack-machine Wasm control-flow/load/accumulator idioms
into compact structured Macro-IR tokens (`for_lt_l1..4`, `for_le_l3`, `for_end`,
`load_u8_idx`, `load_i32_idx`, `load_i64_idx`, `zero_l1..2`, `acc_add_l1..2`,
`acc_xor_l1..2`) that `crates/vc-ir/src/typed_mask.rs` lowers back into 100% valid Wasm MVP.

Supports BOTH loop encodings:
  1. `block_void loop_void <idx> <bound> <cmp> [i32_eqz] br_if_1 <body> <idx> 1 + set_<idx> br_0 end end`
  2. `loop_void <idx> <bound> <cmp> [i32_eqz] if_void <body> <idx> 1 + set_<idx> br_if_1 end end`
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT / "mlx") not in sys.path:
    sys.path.insert(0, str(ROOT / "mlx"))
if str(ROOT / "sdk" / "python") not in sys.path:
    sys.path.insert(0, str(ROOT / "sdk" / "python"))

from distill_rust_wasm_corpus import _verify_tokens_with_oracle  # noqa: E402
from eval_typed_v1 import _scalar_matches  # noqa: E402
from vectorcompiler import ManifoldClient, MaskOracle  # noqa: E402

MACRO_FOR_LT_LOCALS = (1, 2, 3, 4)
MACRO_FOR_LE_LOCALS = (3,)
MACRO_ACC_LOCALS = (1, 2)


def _match_open_close(tokens: list[str], start: int) -> int | None:
    """Return index of matching `end` for control opener at `start`."""
    depth = 0
    for i in range(start, len(tokens)):
        t = tokens[i]
        if t.startswith(("block_", "loop_", "if_")) or t.startswith(("for_lt_", "for_le_")):
            depth += 1
        elif t in ("end", "for_end"):
            depth -= 1
            if depth == 0:
                return i
    return None


def _local_type(idx: int, param_types: list[str], locs: list[str]) -> str | None:
    if 0 <= idx < len(param_types):
        return param_types[idx]
    j = idx - len(param_types)
    if 0 <= j < len(locs):
        return locs[j]
    return None


def _has_br_escaping(body: list[str]) -> bool:
    """Check if any `br_if_d` inside `body` escapes beyond `body`'s own nested frames."""
    depth = 0
    for t in body:
        if t.startswith(("block_", "loop_", "if_")):
            depth += 1
        elif t == "end":
            depth = max(0, depth - 1)
        elif t.startswith("br_if_"):
            d = int(t.split("_")[-1])
            if d >= depth:
                return True
    return False


def _writes_local(body: list[str], idx: int) -> bool:
    target = f"local_set_{idx}"
    return any(
        t == target or t == f"zero_l{idx}" or t in (f"acc_add_l{idx}", f"acc_xor_l{idx}")
        for t in body
    )


def _bound_locals_used(bound_expr: list[str]) -> set[int]:
    out: set[int] = set()
    for t in bound_expr:
        if t.startswith("local_get_"):
            out.add(int(t.split("_")[-1]))
    return out


def _is_pure_int_expr(expr: list[str]) -> bool:
    """Return True if `expr` is a compact single-value pure i32 expression (no side effects)."""
    if not expr or len(expr) > 6:
        return False
    allowed_unary = {"i32_eqz"}
    allowed_bin = {
        "i32_add",
        "i32_sub",
        "i32_mul",
        "i32_and",
        "i32_or",
        "i32_xor",
        "i32_shl",
        "i32_shr_s",
        "i32_shr_u",
    }
    depth = 0
    for t in expr:
        if t.startswith(("local_get_", "i32_const_")):
            depth += 1
        elif t in allowed_unary:
            if depth < 1:
                return False
        elif t in allowed_bin:
            if depth < 2:
                return False
            depth -= 1
        else:
            return False
    return depth == 1


def _strip_inc_tail(inner: list[str], idx_local: int) -> list[str] | None:
    """If `inner` ends with `<idx> += 1`, return the body prefix without the increment."""
    inc = [f"local_get_{idx_local}", "i32_const_1", "i32_add", f"local_set_{idx_local}"]
    if len(inner) >= 4 and inner[-4:] == inc:
        return inner[:-4]
    return None


def _parse_loop_header(
    cond: list[str], *, is_exit_cond: bool
) -> tuple[int, list[str], bool] | None:
    """Parse `<local_get_k> <bound_expr> <cmp>` returning `(k, bound_expr, inclusive)`."""
    if len(cond) < 3 or not cond[0].startswith("local_get_"):
        return None
    idx_local = int(cond[0].split("_")[-1])
    negated = False
    work = list(cond[1:])
    if work and work[-1] == "i32_eqz":
        negated = True
        work = work[:-1]
    if len(work) < 2:
        return None
    cmp_op = work[-1]
    bound_expr = work[:-1]
    if not _is_pure_int_expr(bound_expr):
        return None

    # Convert exit condition (`br_if`) into stay-in-loop semantics.
    # Stay condition: `k < bound` (inclusive=False) or `k <= bound` (inclusive=True).
    effective_neg = negated if not is_exit_cond else (not negated)
    if not effective_neg:
        if cmp_op == "i32_lt_s":
            return idx_local, bound_expr, False
        return None
    else:
        if cmp_op == "i32_gt_s":
            return idx_local, bound_expr, True
        return None


def _fold_loop_at(
    tokens: list[str],
    pos: int,
    start_expr: list[str],
    param_types: list[str],
    locs: list[str],
) -> tuple[int, int, str, list[str], list[str]] | None:
    """Try matching a counted loop starting right at `pos` with preceding `start_expr`.

    Returns `(idx_local, end_pos_exclusive, macro_op, bound_expr, raw_body)` or None.
    """
    n = len(tokens)
    # Pattern A: loop_void <cond> if_void <body> <idx>+=1 [i32_const_1 br_if_1] end end
    if pos < n and tokens[pos] == "loop_void":
        loop_end = _match_open_close(tokens, pos)
        if loop_end is None or loop_end < pos + 6:
            return None
        # Find `if_void` inside `loop_void`
        if_pos = None
        for j in range(pos + 1, min(loop_end, pos + 10)):
            if tokens[j] == "if_void":
                if_pos = j
                break
        if if_pos is not None:
            if_end = _match_open_close(tokens, if_pos)
            if if_end == loop_end - 1:
                cond = tokens[pos + 1 : if_pos]
                parsed = _parse_loop_header(cond, is_exit_cond=False)
                if parsed is not None:
                    idx_local, bound_expr, inclusive = parsed
                    if_body = tokens[if_pos + 1 : if_end]
                    # Strip trailing `i32_const_1 br_if_1` or `i32_const_1 br_if_0` (re-enter loop)
                    if len(if_body) >= 2 and if_body[-2:] == ["i32_const_1", "br_if_1"]:
                        if_body = if_body[:-2]
                    else:
                        return None
                    raw_body = _strip_inc_tail(if_body, idx_local)
                    if raw_body is not None and _can_emit_for(
                        idx_local, inclusive, bound_expr, raw_body, param_types, locs
                    ):
                        op = f"for_le_l{idx_local}" if inclusive else f"for_lt_l{idx_local}"
                        return idx_local, loop_end + 1, op, bound_expr, raw_body

    # Pattern B: block_void loop_void <cond> br_if_1 <body> <idx>+=1 [br_0 | i32_const_1 br_if_0] end end
    if pos + 1 < n and tokens[pos] == "block_void" and tokens[pos + 1] == "loop_void":
        blk_end = _match_open_close(tokens, pos)
        loop_end = _match_open_close(tokens, pos + 1)
        if blk_end is None or loop_end is None or loop_end != blk_end - 1:
            return None
        br_pos = None
        for j in range(pos + 2, min(loop_end, pos + 12)):
            if tokens[j] == "br_if_1":
                br_pos = j
                break
        if br_pos is not None:
            cond = tokens[pos + 2 : br_pos]
            parsed = _parse_loop_header(cond, is_exit_cond=True)
            if parsed is not None:
                idx_local, bound_expr, inclusive = parsed
                lbody = tokens[br_pos + 1 : loop_end]
                if lbody and lbody[-1] == "br_0":
                    lbody = lbody[:-1]
                elif len(lbody) >= 2 and lbody[-2:] == ["i32_const_1", "br_if_0"]:
                    lbody = lbody[:-2]
                else:
                    return None
                raw_body = _strip_inc_tail(lbody, idx_local)
                if raw_body is not None and _can_emit_for(
                    idx_local, inclusive, bound_expr, raw_body, param_types, locs
                ):
                    op = f"for_le_l{idx_local}" if inclusive else f"for_lt_l{idx_local}"
                    return idx_local, blk_end + 1, op, bound_expr, raw_body
    return None


def _can_emit_for(
    idx_local: int,
    inclusive: bool,
    bound_expr: list[str],
    raw_body: list[str],
    param_types: list[str],
    locs: list[str],
) -> bool:
    if inclusive:
        if idx_local not in MACRO_FOR_LE_LOCALS:
            return False
    elif idx_local not in MACRO_FOR_LT_LOCALS:
        return False
    if _local_type(idx_local, param_types, locs) != "i32":
        return False
    if _writes_local(raw_body, idx_local):
        return False
    for bl in _bound_locals_used(bound_expr):
        if _writes_local(raw_body, bl):
            return False
    return not _has_br_escaping(raw_body)


def _fold_seq(
    tokens: list[str], param_types: list[str], locs: list[str], has_memory: bool
) -> list[str]:
    """Recursively fold loops, indexed slice loads, zero_l*, and acc_*_l* in a token list."""
    out: list[str] = []
    i = 0
    n = len(tokens)
    while i < n:
        # 1. Check `<start_expr> local_set_k <loop>` where start_expr is 1 token (`i32_const_*` or `local_get_*`).
        if (
            i + 2 < n
            and (tokens[i].startswith("i32_const_") or tokens[i].startswith("local_get_"))
            and tokens[i + 1].startswith("local_set_")
        ):
            k_init = int(tokens[i + 1].split("_")[-1])
            matched = _fold_loop_at(tokens, i + 2, [tokens[i]], param_types, locs)
            if matched is not None and matched[0] == k_init:
                _, end_pos, macro_op, bound_expr, raw_body = matched
                comp_body = _fold_seq(raw_body, param_types, locs, has_memory)
                out.append(tokens[i])
                out.extend(bound_expr)
                out.append(macro_op)
                out.extend(comp_body)
                out.append("for_end")
                i = end_pos
                continue

        # 2. Check `zero_l1` / `zero_l2`
        if (
            i + 1 < n
            and tokens[i] == "i32_const_0"
            and tokens[i + 1] in ("local_set_1", "local_set_2")
        ):
            k = int(tokens[i + 1].split("_")[-1])
            if _local_type(k, param_types, locs) == "i32":
                out.append(f"zero_l{k}")
                i += 2
                continue

        # 3. Check `acc_add_l{1,2}` / `acc_xor_l{1,2}` for `local_get_k <expr> (i32_add|i32_xor) local_set_k`
        # Note: match against the already-emitted `out` tail ONLY when we see `(i32_add|i32_xor) local_set_k`,
        # by scanning forward from `local_get_k` cleanly within one flat statement boundary.
        if tokens[i] in ("local_get_1", "local_get_2"):
            k = int(tokens[i].split("_")[-1])
            if _local_type(k, param_types, locs) == "i32":
                set_tok = f"local_set_{k}"
                # Find the end of the RHS expression pushing 1 value onto `[local_get_k]` -> stack height 2 before add/xor
                depth = 0
                found_end = None
                acc_op = None
                for j in range(i + 1, min(n, i + 20)):
                    t = tokens[j]
                    if (
                        t in ("i32_add", "i32_xor")
                        and j + 1 < n
                        and tokens[j + 1] == set_tok
                        and depth == 1
                    ):
                        found_end = j
                        acc_op = "acc_add_l" if t == "i32_add" else "acc_xor_l"
                        break
                    if (
                        t.startswith(
                            (
                                "block_",
                                "loop_",
                                "if_",
                                "for_",
                                "return",
                                "end",
                                "else",
                                "local_set_",
                                "zero_",
                                "acc_",
                            )
                        )
                        or t.endswith("_store_0")
                        or t.endswith("_store8_0")
                    ):
                        break
                    if t.startswith(("local_get_", "i32_const_", "i64_const_", "f32_const_")):
                        depth += 1
                    elif t in (
                        "i32_load_0",
                        "i32_load8_u_0",
                        "i64_load_0",
                        "f32_load_0",
                        "i32_eqz",
                        "f32_abs",
                        "f32_neg",
                        "i32_wrap_i64",
                        "i64_extend_i32_s",
                        "f32_convert_i32_s",
                        "i32_trunc_f32_s",
                        "load_u8_idx",
                        "load_i32_idx",
                        "load_i64_idx",
                    ):
                        if depth < 1:
                            break
                    elif t in (
                        "i32_add",
                        "i32_sub",
                        "i32_mul",
                        "i32_and",
                        "i32_or",
                        "i32_xor",
                        "i32_shl",
                        "i32_shr_s",
                        "i32_shr_u",
                        "i32_rem_u",
                        "i32_eq",
                        "i32_lt_s",
                        "i32_lt_u",
                        "i32_gt_s",
                        "i32_gt_u",
                    ):
                        if depth < 2:
                            break
                        depth -= 1
                    elif t == "call_local_0" or t == "call_import_0":
                        # Unknown arity without helper sigs -> skip folding safely
                        break
                    else:
                        break
                if found_end is not None and acc_op is not None:
                    rhs_raw = tokens[i + 1 : found_end]
                    rhs_comp = _fold_loads(rhs_raw) if has_memory else rhs_raw
                    out.extend(rhs_comp)
                    out.append(f"{acc_op}{k}")
                    i = found_end + 2
                    continue

        # 4. Indexed memory loads
        if has_memory:
            if i + 1 < n and tokens[i] == "i32_add" and tokens[i + 1] == "i32_load8_u_0":
                out.append("load_u8_idx")
                i += 2
                continue
            if i + 3 < n and tokens[i : i + 4] in (
                ["i32_const_2", "i32_shl", "i32_add", "i32_load_0"],
                ["i32_const_4", "i32_mul", "i32_add", "i32_load_0"],
            ):
                out.append("load_i32_idx")
                i += 4
                continue
            if i + 3 < n and tokens[i : i + 4] in (
                ["i32_const_3", "i32_shl", "i32_add", "i64_load_0"],
                ["i32_const_8", "i32_mul", "i32_add", "i64_load_0"],
            ):
                out.append("load_i64_idx")
                i += 4
                continue

        out.append(tokens[i])
        i += 1
    return out


def _fold_loads(tokens: list[str]) -> list[str]:
    out: list[str] = []
    i = 0
    n = len(tokens)
    while i < n:
        if i + 1 < n and tokens[i] == "i32_add" and tokens[i + 1] == "i32_load8_u_0":
            out.append("load_u8_idx")
            i += 2
        elif i + 3 < n and tokens[i : i + 4] in (
            ["i32_const_2", "i32_shl", "i32_add", "i32_load_0"],
            ["i32_const_4", "i32_mul", "i32_add", "i32_load_0"],
        ):
            out.append("load_i32_idx")
            i += 4
        elif i + 3 < n and tokens[i : i + 4] in (
            ["i32_const_3", "i32_shl", "i32_add", "i64_load_0"],
            ["i32_const_8", "i32_mul", "i32_add", "i64_load_0"],
        ):
            out.append("load_i64_idx")
            i += 4
        else:
            out.append(tokens[i])
            i += 1
    return out


def infer_i32_locals_from_tokens(tok_names: list[str], param_types: list[str]) -> list[str]:
    """Infer extra `i32` locals when a row dict omits explicit `locals` metadata."""
    max_idx = -1
    for t in tok_names:
        if t.startswith(("local_get_", "local_set_")):
            idx = int(t.split("_")[-1])
            if idx > max_idx:
                max_idx = idx
    return ["i32"] * max(0, (max_idx + 1) - len(param_types))


def compress_to_macro_tokens(
    tok_names: list[str],
    *,
    param_types: list[str],
    locs: list[str] | None = None,
    has_memory: bool = False,
) -> list[str]:
    """Compress raw typed Program IR token names into canonical Macro-IR token names."""
    if not tok_names:
        return list(tok_names)
    eff_locs = (
        list(locs) if locs is not None else infer_i32_locals_from_tokens(tok_names, param_types)
    )
    return _fold_seq(list(tok_names), list(param_types), eff_locs, bool(has_memory))


def _verify_module_tokens(
    oracle: MaskOracle,
    toks: list[str],
    *,
    param_types: list[str],
    result_type: str,
    locs: list[str],
    has_memory: bool,
    helpers: list[dict[str, Any]] | None,
    imports: list[dict[str, Any]] | None,
) -> dict[str, Any] | None:
    mod = _verify_tokens_with_oracle(
        oracle,
        toks,
        param_types=param_types,
        result_type=result_type,
        locs=locs,
        allow_memory=has_memory,
        helpers=helpers or None,
        imports=imports or None,
    )
    if mod is None:
        return None
    if helpers:
        mod["helpers"] = helpers
    if imports:
        mod["imports"] = imports
    return mod


def _check_cases(mc: ManifoldClient, mod: dict[str, Any], cases: list[dict[str, Any]]) -> bool:
    has_imp = bool(mod.get("imports"))
    for c in cases:
        exp_mem = c.get("expect_memory_hex")
        kw: dict[str, Any] = {
            "ir": mod,
            "typed_args": c["args"],
            "memory_hex": c.get("memory_hex"),
            "fuel": 500_000,
        }
        if has_imp:
            kw["link_builtin"] = True
        if exp_mem is not None:
            kw["expect_memory_hex"] = exp_mem
            kw["read_memory_len"] = max(8, len(str(exp_mem)) // 2)
        res = mc.run(**kw)
        if not res.get("ok"):
            return False
        got = res.get("result_scalar")
        if not isinstance(got, dict) or not _scalar_matches(got, c["expect"]):
            return False
        if exp_mem is not None and not res.get("matched_expect", False):
            return False
    return True


def verify_algobench(binary: Path) -> None:
    suite = json.loads((ROOT / "benchmarks" / "algo_bench_v1" / "suite.json").read_text())
    tasks = list(suite["tasks"])
    raw_lens: list[int] = []
    macro_lens: list[int] = []
    long_raw_lens: list[int] = []
    long_macro_lens: list[int] = []
    exact_ok = 0
    fallback_count = 0
    by_fam: dict[str, list[tuple[int, int]]] = {}

    with (
        MaskOracle(binary=binary, max_body_tokens=128, max_control_depth=6) as oracle,
        ManifoldClient(binary=binary) as mc,
    ):
        for t in tasks:
            raw = list(t["ref_tokens"])
            ptypes = list(t["param_types"])
            rtype = str(t["result_type"])
            locs = list(t.get("locals") or [])
            has_mem = t.get("memory_pages") is not None
            helps = list(t.get("helpers") or []) or None
            imps = list(t.get("imports") or []) or None
            cases = list(t.get("public_cases") or []) + list(t.get("hidden_cases") or [])

            macro = compress_to_macro_tokens(raw, param_types=ptypes, locs=locs, has_memory=has_mem)
            mod = _verify_module_tokens(
                oracle,
                macro,
                param_types=ptypes,
                result_type=rtype,
                locs=locs,
                has_memory=has_mem,
                helpers=helps,
                imports=imps,
            )
            if mod is None or not _check_cases(mc, mod, cases):
                print(
                    f"  FALLBACK task={t['id']} fam={t['family']} raw={len(raw)} macro={len(macro)} mod_ok={mod is not None}"
                )
                print(f"    macro={macro}")
                fallback_count += 1
                macro = raw
                mod = _verify_module_tokens(
                    oracle,
                    raw,
                    param_types=ptypes,
                    result_type=rtype,
                    locs=locs,
                    has_memory=has_mem,
                    helpers=helps,
                    imports=imps,
                )
                assert mod is not None and _check_cases(mc, mod, cases), f"raw failed for {t['id']}"
            else:
                exact_ok += 1

            raw_lens.append(len(raw))
            macro_lens.append(len(macro))
            if len(raw) > 48:
                long_raw_lens.append(len(raw))
                long_macro_lens.append(len(macro))
            by_fam.setdefault(str(t["family"]), []).append((len(raw), len(macro)))

    mean_raw = sum(raw_lens) / max(len(raw_lens), 1)
    mean_mac = sum(macro_lens) / max(len(macro_lens), 1)
    print(
        f"AlgoBench_v1 Macro-IR verified: {exact_ok}/{len(tasks)} exact (fallbacks={fallback_count}), "
        f"mean_len {mean_raw:.1f} -> {mean_mac:.1f} ({mean_raw / max(mean_mac, 1e-6):.2f}x shorter)"
    )
    if long_raw_lens:
        lr = sum(long_raw_lens) / len(long_raw_lens)
        lm = sum(long_macro_lens) / len(long_macro_lens)
        print(
            f"  long_gt_48 (n={len(long_raw_lens)}): mean_len {lr:.1f} -> {lm:.1f} "
            f"({lr / lm:.2f}x shorter, max_macro={max(long_macro_lens)})"
        )
    for fam, pairs in sorted(by_fam.items()):
        fr = sum(a for a, _ in pairs) / len(pairs)
        fm = sum(b for _, b in pairs) / len(pairs)
        print(f"  {fam:20s}: {fr:4.1f} -> {fm:4.1f} ({fr / fm:.2f}x)")


def main() -> None:
    parser = argparse.ArgumentParser(description="Macro-IR codec & AlgoBench verifier")
    parser.add_argument("--binary", type=Path, default=ROOT / "target" / "release" / "manifold")
    parser.add_argument("--verify-algobench", action="store_true")
    args = parser.parse_args()
    if args.verify_algobench:
        verify_algobench(args.binary)


if __name__ == "__main__":
    main()
