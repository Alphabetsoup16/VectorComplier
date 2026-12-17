"""Shared dataset loading, StackMask validation, and batched Z3 verification helpers for MLX."""

from __future__ import annotations

import json
import random
import shutil
import subprocess
from pathlib import Path
from typing import Any

import numpy as np
from model import MAX_SPEC_PAIRS, encode_spec_pairs
from oracle_client import OracleClient
from vocab import BOS_ID, PAD_ID, VOCAB_SIZE, StackMaskState

MAX_SEQ_LEN_V3 = 24
_I32_CONST_TABLE = [0, 1, 2, -1, 3, 4, 8, 10, 16, 42]


def passes_stack_mask_v24(tokens: list[int], num_params: int) -> bool:
    """Return True iff `tokens` is accepted by `StackMaskState(num_params, 24)` and reaches `Return`."""
    if not (2 <= len(tokens) <= MAX_SEQ_LEN_V3):
        return False
    st = StackMaskState(num_params, MAX_SEQ_LEN_V3)
    for tok in tokens:
        if st.is_finished():
            return False
        vm = st.valid_mask()
        if not (0 <= tok < VOCAB_SIZE) or not vm[tok]:
            return False
        st.step(tok)
    return st.is_finished()


def _tokens_to_smt_let_term(tokens: list[int], prefix: str) -> str | None:
    """Lower valid 31-vocab token body into an O(L) let-bound SMT-LIB2 `(_ BitVec 32)` term."""
    bindings: list[tuple[str, str]] = []
    stack: list[str] = []
    nid = 0

    def fresh(expr: str) -> str:
        nonlocal nid
        name = f"{prefix}{nid}"
        nid += 1
        bindings.append((name, expr))
        return name

    for tok in tokens:
        if tok == 2:  # return
            break
        if 3 <= tok <= 6:
            stack.append(f"p{tok - 3}")
        elif 7 <= tok <= 16:
            v = _I32_CONST_TABLE[tok - 7] & 0xFFFF_FFFF
            stack.append(f"#x{v:08x}")
        elif 17 <= tok <= 24:
            if len(stack) < 2:
                return None
            b = stack.pop()
            a = stack.pop()
            if tok == 17:
                stack.append(fresh(f"(bvadd {a} {b})"))
            elif tok == 18:
                stack.append(fresh(f"(bvsub {a} {b})"))
            elif tok == 19:
                stack.append(fresh(f"(bvmul {a} {b})"))
            elif tok == 20:
                stack.append(fresh(f"(bvxor {a} {b})"))
            elif tok == 21:
                stack.append(fresh(f"(bvand {a} {b})"))
            elif tok == 22:
                stack.append(fresh(f"(bvor {a} {b})"))
            elif tok == 23:
                stack.append(fresh(f"(bvshl {a} (bvand {b} #x0000001f))"))
            else:
                stack.append(fresh(f"(bvashr {a} (bvand {b} #x0000001f))"))
        elif tok == 25:  # eq
            if len(stack) < 2:
                return None
            b = stack.pop()
            a = stack.pop()
            stack.append(fresh(f"(ite (= {a} {b}) #x00000001 #x00000000)"))
        elif tok == 26:  # eqz
            if len(stack) < 1:
                return None
            a = stack.pop()
            stack.append(fresh(f"(ite (= {a} #x00000000) #x00000001 #x00000000)"))
        elif tok == 27:  # lt_s
            if len(stack) < 2:
                return None
            b = stack.pop()
            a = stack.pop()
            stack.append(fresh(f"(ite (bvslt {a} {b}) #x00000001 #x00000000)"))
        elif tok == 28:  # gt_s
            if len(stack) < 2:
                return None
            b = stack.pop()
            a = stack.pop()
            stack.append(fresh(f"(ite (bvsgt {a} {b}) #x00000001 #x00000000)"))
        elif tok == 29:  # select
            if len(stack) < 3:
                return None
            c = stack.pop()
            v2 = stack.pop()
            v1 = stack.pop()
            stack.append(fresh(f"(ite (not (= {c} #x00000000)) {v1} {v2})"))
        elif tok == 30:  # drop
            if not stack:
                return None
            stack.pop()
        else:
            return None

    if len(stack) != 1:
        return None
    out = ""
    for name, rhs in bindings:
        out += f"(let (({name} {rhs})) "
    out += stack[0]
    out += ")" * len(bindings)
    return out


class BatchZ3Verifier:
    """Fast persistent batched Z3 (`QF_BV`) equivalence verifier using `(push)/(pop)`."""

    def __init__(self) -> None:
        self._z3_bin = shutil.which("z3")

    @property
    def available(self) -> bool:
        return self._z3_bin is not None

    def verify_pairs(self, pairs: list[tuple[int, list[int], list[int]]]) -> list[bool]:
        if not pairs:
            return []
        results = [cand == tgt for _np, cand, tgt in pairs]
        pending_idx = [i for i, same in enumerate(results) if not same]
        if not pending_idx or self._z3_bin is None:
            return results

        for start in range(0, len(pending_idx), 64):
            chunk_idx = pending_idx[start : start + 64]
            script_lines: list[str] = ["(set-logic QF_BV)"]
            valid_query_idx: list[int] = []
            for idx in chunk_idx:
                np_, cand_toks, tgt_toks = pairs[idx]
                s_term = _tokens_to_smt_let_term(tgt_toks, "s")
                c_term = _tokens_to_smt_let_term(cand_toks, "c")
                if s_term is None or c_term is None:
                    continue
                valid_query_idx.append(idx)
                script_lines.append("(push 1)")
                for p in range(np_):
                    script_lines.append(f"(declare-const p{p} (_ BitVec 32))")
                script_lines.append(f"(assert (not (= {s_term} {c_term})))")
                script_lines.append("(check-sat)")
                script_lines.append("(pop 1)")

            if not valid_query_idx:
                continue

            try:
                proc = subprocess.run(
                    [self._z3_bin, "-in", "-T:1"],
                    input="\n".join(script_lines) + "\n",
                    text=True,
                    capture_output=True,
                    timeout=15,
                )
                verdicts = [
                    ln.strip()
                    for ln in proc.stdout.splitlines()
                    if ln.strip() in ("unsat", "sat", "unknown")
                ]
                if len(verdicts) == len(valid_query_idx):
                    for idx, verdict in zip(valid_query_idx, verdicts):
                        results[idx] = verdict == "unsat"
                    continue
            except (subprocess.SubprocessError, OSError):
                pass

            for idx in valid_query_idx:
                np_, cand_toks, tgt_toks = pairs[idx]
                s_term = _tokens_to_smt_let_term(tgt_toks, "s")
                c_term = _tokens_to_smt_let_term(cand_toks, "c")
                if s_term is None or c_term is None:
                    continue
                q = ["(set-logic QF_BV)"]
                q.extend(f"(declare-const p{p} (_ BitVec 32))" for p in range(np_))
                q.append(f"(assert (not (= {s_term} {c_term})))")
                q.append("(check-sat)")
                try:
                    proc = subprocess.run(
                        [self._z3_bin, "-in", "-T:1"],
                        input="\n".join(q) + "\n",
                        text=True,
                        capture_output=True,
                        timeout=3,
                    )
                    results[idx] = proc.stdout.strip().startswith("unsat")
                except (subprocess.SubprocessError, OSError):
                    results[idx] = False
        return results


def _make_extra_probe_tables(seed: int = 2026) -> list[dict[str, list[list[int]]]]:
    rng = random.Random(seed)
    imin = -2147483648
    imax = 2147483647
    edge1 = [0, 1, -1, 2, -2, 6, 8, 12, 16, 42, -5, -64, 137, imin, imax, 0x5555_5555]
    edge2_a = [1, 40, -1, 0, -5, 7, 10, 3, 6, 12, imin, imax, -31, 64, -64, 0x5555_5555]
    edge2_b = [2, 2, 1, 0, 5, -3, 3, 10, 4, 8, 1, -1, 15, -1, 42, 0x3333_3333]

    def _table(variant: int) -> dict[str, list[list[int]]]:
        p1: list[list[int]] = []
        p2: list[list[int]] = []
        for i in range(MAX_SPEC_PAIRS):
            if variant == 0:
                p1.append([edge1[i]])
                p2.append([edge2_a[i], edge2_b[i]])
            else:
                p1.append([rng.randint(-128, 128)])
                p2.append([rng.randint(-128, 128), rng.randint(-128, 128)])
        return {"0": [[] for _ in range(MAX_SPEC_PAIRS)], "1": p1, "2": p2}

    return [_table(0), _table(1)]


def _adversarial_inputs(np_: int) -> list[list[int]]:
    imin = -2147483648
    imax = 2147483647
    if np_ == 0:
        return [[]]
    if np_ == 1:
        vals = [imin, imax, -42, -10, -2, -1, 0, 1, 2, 3, 6, 7, 8, 12, 15, 0x5555_5555]
        return [[v] for v in vals]
    a_vals = [imin, imax, -1, 0, 1, 2, 3, 10, 12, 15, 42, -42, 137, 0x5555_5555, -7, 100]
    b_vals = [0, 1, -1, 0, imin, imax, 10, 3, 8, 16, 42, -9, -13, 0x3333_3333, 5, -20]
    return [[a, b] for a, b in zip(a_vals, b_vals)]


def _heldout_signatures(
    root: Path,
    probe_inputs: dict[str, list[list[int]]],
    ds_val_rows: list[dict[str, Any]],
    ds_test_rows: list[dict[str, Any]],
    oracle: OracleClient,
) -> set[tuple[int, tuple[int, ...]]]:
    sigs: set[tuple[int, tuple[int, ...]]] = set()
    for r in (*ds_val_rows, *ds_test_rows):
        np_ = int(r["num_params"])
        sigs.add((np_, tuple(int(y) for y in r["outputs"])))

    vb = json.loads((root / "benchmarks" / "vectorbench_v1" / "suite.json").read_text("utf-8"))
    for t in vb["tasks"]:
        prog_path = root / t["program_glob"]
        if not prog_path.is_file():
            continue
        mod = json.loads(prog_path.read_text("utf-8"))
        np_ = len(mod["func"]["sig"]["params"])
        ins = probe_inputs[str(np_)]
        res = oracle.eval_ir(mod, inputs=ins)
        outs = tuple(int(y) for y in res["outputs"] if y is not None)
        if len(outs) == len(ins):
            sigs.add((np_, outs))

    from agent_bench_manifold import _build_tasks

    for at in _build_tasks():
        if at.get("category") in ("bit_twiddling", "const_affine") and "ref_ir" in at:
            mod = at["ref_ir"]
            np_ = len(mod["func"]["sig"]["params"])
            ins = probe_inputs[str(np_)]
            res = oracle.eval_ir(mod, inputs=ins)
            outs = tuple(int(y) for y in res["outputs"] if y is not None)
            if len(outs) == len(ins):
                sigs.add((np_, outs))
    return sigs


def _batch_eval_outputs(
    tokens_and_inputs: list[tuple[int, list[int], list[list[int]]]],
    oracle: OracleClient,
    chunk_size: int = 500,
) -> list[list[int] | None]:
    out: list[list[int] | None] = []
    for start in range(0, len(tokens_and_inputs), chunk_size):
        chunk = tokens_and_inputs[start : start + chunk_size]
        items = [{"num_params": np_, "tokens": toks, "inputs": ins} for np_, toks, ins in chunk]
        res = oracle.eval_tokens_batch(items)
        for r in res:
            raw_outs = r.get("outputs", [])
            if (
                not r.get("validate_ok")
                or not r.get("compile_ok")
                or any(v is None for v in raw_outs)
            ):
                out.append(None)
            else:
                out.append([int(v) for v in raw_outs])
    return out


def prepare_datasets(
    root: Path,
    seed: int = 42,
    corpus_val_size: int = 500,
) -> tuple[
    dict[str, list[list[int]]],
    list[dict[str, Any]],
    list[dict[str, Any]],
    list[dict[str, Any]],
    list[dict[str, Any]],
    dict[str, int],
]:
    """Load, canonicalize, strictly deduplicate against held-out splits, and pack MLX rows."""
    ds_raw = json.loads((root / "mlx" / "data" / "dataset_v2.json").read_text("utf-8"))
    probes: dict[str, list[list[int]]] = ds_raw["probe_inputs"]
    ds_train = [r for r in ds_raw["rows"] if r["split"] == "train" and int(r["num_params"]) <= 2]
    ds_val = [r for r in ds_raw["rows"] if r["split"] == "val" and int(r["num_params"]) <= 2]
    ds_test = [r for r in ds_raw["rows"] if r["split"] == "test" and int(r["num_params"]) <= 2]

    corpus_dir = root / "mlx" / "data" / "corpus_250k"
    c_manifest = json.loads((corpus_dir / "manifest.json").read_text("utf-8"))

    raw_candidates: list[tuple[int, list[int], list[int]]] = []
    for shard_name in c_manifest["shards"]:
        with (corpus_dir / shard_name).open("r", encoding="utf-8") as fh:
            for line in fh:
                r = json.loads(line)
                toks = r.get("tokens")
                np_ = int(r["num_params"])
                if toks is None or np_ > 2 or not (2 <= len(toks) <= 20):
                    continue
                raw_candidates.append((np_, [int(t) for t in toks], [int(y) for y in r["outputs"]]))

    extra_probes = _make_extra_probe_tables(seed + 200)

    with OracleClient(root) as oracle:
        heldout_sigs = _heldout_signatures(root, probes, ds_val, ds_test, oracle)

        dedup_corpus: dict[tuple[int, tuple[int, ...]], tuple[int, list[int]]] = {}
        mask_rejected = 0
        for start in range(0, len(raw_candidates), 500):
            chunk = raw_candidates[start : start + 500]
            c_res = oracle.canonicalize_tokens_batch(
                [{"num_params": np_, "tokens": toks} for np_, toks, _ in chunk]
            )
            for (np_, _orig_toks, _orig_outs), cr in zip(chunk, c_res):
                if not cr.get("ok"):
                    continue
                canon_toks = [int(t) for t in cr["tokens"]]
                if not passes_stack_mask_v24(canon_toks, np_):
                    mask_rejected += 1
                    continue
                key = (np_, tuple(canon_toks))
                if key not in dedup_corpus:
                    dedup_corpus[key] = (np_, canon_toks)

        corpus_unique = list(dedup_corpus.values())
        std_outs = _batch_eval_outputs(
            [(np_, toks, probes[str(np_)]) for np_, toks in corpus_unique], oracle
        )

        excluded_heldout = 0
        corpus_clean: list[dict[str, Any]] = []
        seen_train_keys: set[tuple[int, tuple[int, ...]]] = set()

        for (np_, toks), outs in zip(corpus_unique, std_outs):
            if outs is None:
                continue
            sig = (np_, tuple(outs))
            if sig in heldout_sigs:
                excluded_heldout += 1
                continue
            seen_train_keys.add((np_, tuple(toks)))
            corpus_clean.append({"num_params": np_, "tokens": toks, "outputs": outs})

        rng = random.Random(seed)
        rng.shuffle(corpus_clean)
        corpus_val_raw = corpus_clean[:corpus_val_size]
        corpus_train_raw = corpus_clean[corpus_val_size:]

        merged_train_raw: list[dict[str, Any]] = list(corpus_train_raw)
        ds_added = 0
        for r in ds_train:
            np_ = int(r["num_params"])
            toks = [int(t) for t in r["tokens"]]
            if not passes_stack_mask_v24(toks, np_):
                continue
            key = (np_, tuple(toks))
            if key in seen_train_keys:
                continue
            seen_train_keys.add(key)
            merged_train_raw.append(
                {"num_params": np_, "tokens": toks, "outputs": [int(y) for y in r["outputs"]]}
            )
            ds_added += 1

        extra_views_outs: list[list[list[int] | None]] = [
            _batch_eval_outputs(
                [
                    (r["num_params"], r["tokens"], pt[str(r["num_params"])])
                    for r in merged_train_raw
                ],
                oracle,
            )
            for pt in extra_probes
        ]

        adv_inputs = {np_: _adversarial_inputs(np_) for np_ in (0, 1, 2)}
        adv_outs_all = _batch_eval_outputs(
            [(r["num_params"], r["tokens"], adv_inputs[r["num_params"]]) for r in merged_train_raw],
            oracle,
        )

    def _pack_row(
        np_: int,
        toks: list[int],
        std_o: list[int],
        alt_views: list[list[tuple[list[int], int]]] | None = None,
        adv_cases: list[dict[str, Any]] | None = None,
    ) -> dict[str, Any]:
        std_pairs = list(zip(probes[str(np_)], std_o))
        full_f, full_m = encode_spec_pairs(np_, std_pairs, MAX_SPEC_PAIRS)
        seq_len = len(toks)
        inp = [BOS_ID] + toks[:-1] + [PAD_ID] * (MAX_SEQ_LEN_V3 - seq_len)
        tgt = toks + [PAD_ID] * (MAX_SEQ_LEN_V3 - seq_len)
        views = [std_pairs]
        if alt_views:
            views.extend(alt_views)
        return {
            "num_params": np_,
            "len": seq_len,
            "tokens": toks,
            "outputs": std_o,
            "views": views,
            "adv_cases": adv_cases or [],
            "full_feats": full_f,
            "full_mask": full_m,
            "inp": np.asarray(inp[:MAX_SEQ_LEN_V3], dtype=np.int32),
            "tgt": np.asarray(tgt[:MAX_SEQ_LEN_V3], dtype=np.int32),
        }

    train_rows: list[dict[str, Any]] = []
    for i, r in enumerate(merged_train_raw):
        np_ = r["num_params"]
        alts: list[list[tuple[list[int], int]]] = []
        for v_idx, outs_list in enumerate(extra_views_outs):
            vo = outs_list[i]
            if vo is not None:
                alts.append(list(zip(extra_probes[v_idx][str(np_)], vo)))
        adv_o = adv_outs_all[i]
        adv_cases = (
            [{"args": a, "expect_i32": int(y)} for a, y in zip(adv_inputs[np_], adv_o)]
            if adv_o is not None
            else None
        )
        train_rows.append(_pack_row(np_, r["tokens"], r["outputs"], alts, adv_cases))

    corpus_val = [_pack_row(r["num_params"], r["tokens"], r["outputs"]) for r in corpus_val_raw]
    ds_val_packed = [
        _pack_row(
            int(r["num_params"]), [int(t) for t in r["tokens"]], [int(y) for y in r["outputs"]]
        )
        for r in ds_val
        if passes_stack_mask_v24([int(t) for t in r["tokens"]], int(r["num_params"]))
    ]
    ds_test_packed = [
        _pack_row(
            int(r["num_params"]), [int(t) for t in r["tokens"]], [int(y) for y in r["outputs"]]
        )
        for r in ds_test
        if passes_stack_mask_v24([int(t) for t in r["tokens"]], int(r["num_params"]))
    ]

    stats = {
        "raw_corpus_candidates": len(raw_candidates),
        "canonical_corpus_unique": len(corpus_unique),
        "mask_rejected": mask_rejected,
        "excluded_heldout": excluded_heldout,
        "corpus_train": len(corpus_train_raw),
        "dataset_v2_train_added": ds_added,
        "total_train": len(train_rows),
        "corpus_val": len(corpus_val),
        "dataset_v2_val": len(ds_val_packed),
        "dataset_v2_test": len(ds_test_packed),
    }
    return probes, train_rows, corpus_val, ds_val_packed, ds_test_packed, stats
