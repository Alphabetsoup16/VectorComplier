#!/usr/bin/env python3
"""Evaluate the DFlash-v2 4-layer parallel block drafter (`arch=dflash_block_drafter_v2`) on PLB_40 (MLX).

Compares 3 exact greedy-equivalent decoding paths on frozen `Qwen3-14B-4bit` (`H_20`):
  1. Baseline greedy `Qwen3-14B` `H_20` verifier
  2. Existing autoregressive `H_20` Rust speculative drafter (`direct_latent_decoder_v1`)
  3. **DFlash-v2 4L parallel block drafter (`B=8`) + `AdaptiveDraftController` + `MacroPrefixMotifTable`**
     using `QwenNativeWasmHeadMLX.forward_kv_prefill` + KV-cached block verification!

Verifies bit-identical greedy parity (`d_ids == g_ids`) across all 40 `PLB_40` tasks and writes
`benchmarks/results/dflash_h20_ir160_results.json`.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path
from typing import Any

import mlx.core as mx
import mlx.nn as nn
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
for _p in (ROOT, ROOT / "sdk" / "python", ROOT / "mlx"):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

from train_native_wasm_head_7b import (  # noqa: E402
    TYPED_BOS_ID,
    TYPED_VOCAB_NAMES,
    _check_cases,
    _decode_native_wasm_masked,
    _load_native_head_checkpoint,
    _masked_argmax,
    _query_mask_valid_ids,
    _speculative_decode_native_wasm,
)
from vectorcompiler import (  # noqa: E402
    AdaptiveDraftController,
    LatentSession,
    ManifoldClient,
    MaskOracle,
    MlxQwenResidualBackend,
    StitchMotifCodec,
    format_sig_header_v1,
)
from vectorcompiler.latent_gate import _load_safetensors_np  # noqa: E402

from benchmarks.research_v1.single_stack_runner import _BackendExtractorShim  # noqa: E402


class _DFlashFastBlockMLX:
    def __init__(self, weights: dict[str, mx.array], pfx: str, n_heads: int) -> None:
        self.n_heads = n_heads
        self.w = weights
        self.pfx = pfx

    def __call__(self, x: mx.array, kv_mem: mx.array, self_mask: mx.array) -> mx.array:
        w = self.w
        p = self.pfx
        s_q = int(x.shape[1])
        dm = int(x.shape[2])
        hd = dm // self.n_heads
        t_k = int(kv_mem.shape[1])

        h = mx.fast.layer_norm(x, w[f"{p}.ln1.weight"], w[f"{p}.ln1.bias"], 1e-5)
        qkv = h @ w[f"{p}.self_qkv.weight"].T + w[f"{p}.self_qkv.bias"]
        q, k, v = mx.split(qkv, 3, axis=-1)
        q = q.reshape(1, s_q, self.n_heads, hd).transpose(0, 2, 1, 3)
        k = k.reshape(1, s_q, self.n_heads, hd).transpose(0, 2, 1, 3)
        v = v.reshape(1, s_q, self.n_heads, hd).transpose(0, 2, 1, 3)
        sa = mx.fast.scaled_dot_product_attention(q, k, v, scale=hd**-0.5, mask=self_mask)
        sa = sa.transpose(0, 2, 1, 3).reshape(1, s_q, dm)
        x = x + (sa @ w[f"{p}.self_out.weight"].T + w[f"{p}.self_out.bias"])

        hc = mx.fast.layer_norm(x, w[f"{p}.ln_cross.weight"], w[f"{p}.ln_cross.bias"], 1e-5)
        cq = (
            (hc @ w[f"{p}.cross_q.weight"].T + w[f"{p}.cross_q.bias"])
            .reshape(1, s_q, self.n_heads, hd)
            .transpose(0, 2, 1, 3)
        )
        ckv = kv_mem @ w[f"{p}.cross_kv.weight"].T + w[f"{p}.cross_kv.bias"]
        ck, cv = mx.split(ckv, 2, axis=-1)
        ck = ck.reshape(1, t_k, self.n_heads, hd).transpose(0, 2, 1, 3)
        cv = cv.reshape(1, t_k, self.n_heads, hd).transpose(0, 2, 1, 3)
        ca = mx.fast.scaled_dot_product_attention(cq, ck, cv, scale=hd**-0.5, mask=None)
        ca = ca.transpose(0, 2, 1, 3).reshape(1, s_q, dm)
        x = x + (ca @ w[f"{p}.cross_out.weight"].T + w[f"{p}.cross_out.bias"])

        hm = mx.fast.layer_norm(x, w[f"{p}.ln2.weight"], w[f"{p}.ln2.bias"], 1e-5)
        ff = nn.gelu_approx(hm @ w[f"{p}.fc1.weight"].T + w[f"{p}.fc1.bias"])
        return x + (ff @ w[f"{p}.fc2.weight"].T + w[f"{p}.fc2.bias"])


class DFlashBlockDrafterV2MLX:
    """Apple Silicon MLX inference loader matching `arch=dflash_block_drafter_v2` 1:1."""

    def __init__(self, ckpt_path: Path) -> None:
        raw_t, raw_meta = _load_safetensors_np(ckpt_path)
        self.meta = dict(raw_meta or {})
        self.w = {k: mx.array(v.astype(np.float16)) for k, v in raw_t.items()}
        if self.meta.get("arch") != "dflash_block_drafter_v2":
            raise ValueError(f"Expected dflash_block_drafter_v2, got {self.meta.get('arch')!r}")
        self.vocab_size = int(self.meta["vocab_size"])
        self.block_size = int(self.meta["block_size"])
        self.n_layers = int(self.meta["n_layers"])
        self.n_heads = int(self.meta["n_heads"])
        self.max_prompt_len = int(self.meta.get("max_prompt_len", "96"))
        self.max_seq_len = int(self.meta["max_seq_len"])
        self.blocks = [
            _DFlashFastBlockMLX(self.w, f"blocks.{i}", self.n_heads) for i in range(self.n_layers)
        ]

    def encode_context(self, h_np: np.ndarray) -> mx.array:
        h_cut = h_np[: self.max_prompt_len] if int(h_np.shape[0]) > self.max_prompt_len else h_np
        t_enc = int(h_cut.shape[0])
        h = mx.array(np.asarray(h_cut, dtype=np.float16)[None, :, :])
        h = mx.fast.layer_norm(h, self.w["ln_in.weight"], self.w["ln_in.bias"], 1e-5)
        enc_h = h @ self.w["in_proj.weight"].T + self.w["in_proj.bias"]
        enc_h = enc_h + self.w["enc_pos_emb"][:t_enc][None, :, :]
        enc_h = mx.fast.layer_norm(enc_h, self.w["kv_ln.weight"], self.w["kv_ln.bias"], 1e-5)
        mx.eval(enc_h)
        return enc_h

    def draft_block(self, enc_h: mx.array, sig_id: int, prefix_ids: list[int], k: int) -> list[int]:
        p_len = len(prefix_ids)
        b = self.block_size
        eff_k = max(1, min(int(k), b))

        x_sig = (
            self.w["sig_emb.weight"][int(sig_id)][None, :]
            + self.w["dec_pos_emb.weight"][0][None, :]
        )
        p_arr = mx.array(prefix_ids, dtype=mx.int32)
        max_pos = int(self.w["dec_pos_emb.weight"].shape[0]) - 1
        p_pos = mx.minimum(mx.arange(1, p_len + 1, dtype=mx.int32), max_pos)
        x_pref = self.w["tok_emb.weight"][p_arr] + self.w["dec_pos_emb.weight"][p_pos]

        b_pos = mx.minimum(mx.arange(p_len + 1, p_len + 1 + b, dtype=mx.int32), max_pos)
        mask_ids = mx.full((b,), self.vocab_size, dtype=mx.int32)
        x_blk = (
            self.w["tok_emb.weight"][mask_ids]
            + self.w["dec_pos_emb.weight"][b_pos]
            + self.w["block_slot_emb"][0]
        )
        x = mx.concatenate([x_sig, x_pref, x_blk], axis=0)[None, :, :]
        s_tot = 1 + p_len + b
        mask_np = np.full((s_tot, s_tot), -1e4, dtype=np.float16)
        for i in range(1 + p_len):
            mask_np[i, : i + 1] = 0.0
        mask_np[1 + p_len :, :] = 0.0
        self_mask = mx.array(mask_np)[None, None, :, :]

        for blk in self.blocks:
            x = blk(x, enc_h, self_mask)
        blk_s = mx.fast.layer_norm(
            x[0, 1 + p_len : 1 + p_len + eff_k, :], self.w["ln_f.weight"], self.w["ln_f.bias"], 1e-5
        )
        logits = blk_s @ self.w["lm_head.weight"].T + self.w["lm_head.bias"]
        preds = mx.argmax(logits, axis=-1)
        mx.eval(preds)
        return [int(v) for v in np.array(preds, copy=False).tolist()]


def _dflash_verify_decode(
    dflash: DFlashBlockDrafterV2MLX,
    verifier_model: Any,
    ext_shim: Any,
    oracle: MaskOracle,
    h_np: np.ndarray,
    *,
    sig_id: int,
    param_types: list[str],
    result_type: str,
    locs: list[str],
    has_memory: bool,
    motif_table: Any | None,
    max_seq_len: int = 128,
) -> tuple[list[int], dict[str, Any] | None, float, int, int, int, int]:
    t0 = time.perf_counter()
    enc_h = dflash.encode_context(h_np)
    h_mx = mx.array(np.asarray(h_np, dtype=np.float16)[None, :, :])
    p_len = int(h_np.shape[0])
    n_th = int(verifier_model.num_think_tokens)
    ctrl = AdaptiveDraftController(k_initial=dflash.block_size, k_min=2, k_max=dflash.block_size)

    committed_ids: list[int] = [TYPED_BOS_ID]
    tok_ids: list[int] = []
    tok_names: list[str] = []
    kv_cur: Any = None
    kv_prefix_len = 0
    rounds = 0
    acc_total = 0
    draft_total = 0
    motif_acc_total = 0
    return_id = TYPED_VOCAB_NAMES.index("return")

    while len(tok_ids) < max_seq_len:
        k_now = min(ctrl.current_k, max_seq_len - len(tok_ids))
        motif_toks: tuple[int, ...] = ()
        if motif_table is not None:
            motif_toks = motif_table.suggest(sig_id, committed_ids, max_tokens=k_now)
        if len(motif_toks) >= k_now:
            draft = list(motif_toks[:k_now])
        elif motif_toks:
            tail = dflash.draft_block(
                enc_h, sig_id, [*committed_ids, *motif_toks], k_now - len(motif_toks)
            )
            draft = [*motif_toks, *tail[: k_now - len(motif_toks)]]
        else:
            draft = dflash.draft_block(enc_h, sig_id, committed_ids, k_now)

        # Parallel verifier pass: full prefill on round 0, true incremental KV block verify after!
        if kv_cur is None:
            w_inp = [*committed_ids, *draft]
            logits_all, kv_cur, _ = verifier_model.forward_kv_prefill(h_mx, sig_id, w_inp, ext_shim)
            mx.eval(logits_all)
            logits_np = np.asarray(logits_all, dtype=np.float32)
            verify_rows = logits_np[len(committed_ids) - 1 : len(committed_ids) + len(draft)]
            kv_prefix_len = p_len + 1 + n_th + len(w_inp)
        else:
            keep_kv_len = p_len + 1 + n_th + len(committed_ids) - 1
            kv_sliced = [(k[:, :, :keep_kv_len, :], v[:, :, :keep_kv_len, :]) for k, v in kv_cur]
            w_blk = [committed_ids[-1], *draft]
            logits_blk, kv_cur = verifier_model.forward_kv_block_step(
                w_blk, kv_sliced, keep_kv_len, ext_shim
            )
            mx.eval(logits_blk)
            verify_rows = np.asarray(logits_blk, dtype=np.float32)
            kv_prefix_len = keep_kv_len + len(w_blk)

        rounds += 1
        draft_total += len(draft)
        acc_step = 0
        stopped = False
        for j, d_tok in enumerate(draft):
            valid_ids, _ = _query_mask_valid_ids(
                oracle,
                tok_names,
                param_types=param_types,
                result_type=result_type,
                locs=locs,
                has_memory=has_memory,
                helpers=None,
                imports=None,
            )
            if not valid_ids:
                stopped = True
                break
            v_tok = _masked_argmax(verify_rows[j], valid_ids)
            tok_ids.append(v_tok)
            committed_ids.append(v_tok)
            tname = TYPED_VOCAB_NAMES[v_tok]
            tok_names.append(tname)
            if v_tok == d_tok:
                acc_step += 1
                if v_tok == return_id or tname == "return":
                    stopped = True
                    break
            else:
                if v_tok == return_id or tname == "return":
                    stopped = True
                break

        if (
            not stopped
            and acc_step == len(draft)
            and len(tok_ids) < max_seq_len
            and len(verify_rows) > len(draft)
        ):
            valid_ids, _ = _query_mask_valid_ids(
                oracle,
                tok_names,
                param_types=param_types,
                result_type=result_type,
                locs=locs,
                has_memory=has_memory,
                helpers=None,
                imports=None,
            )
            if valid_ids:
                bonus = _masked_argmax(verify_rows[len(draft)], valid_ids)
                tok_ids.append(bonus)
                committed_ids.append(bonus)
                tname = TYPED_VOCAB_NAMES[bonus]
                tok_names.append(tname)
                if bonus == return_id or tname == "return":
                    stopped = True

        acc_total += acc_step
        if motif_table is not None and motif_toks:
            ma = min(acc_step, len(motif_toks))
            motif_acc_total += ma
            motif_table.record_outcome(motif_toks, ma)
        ctrl.update(acc_step, len(draft))
        if stopped:
            break

    del kv_prefix_len
    _, mod = _query_mask_valid_ids(
        oracle,
        tok_names,
        param_types=param_types,
        result_type=result_type,
        locs=locs,
        has_memory=has_memory,
        helpers=None,
        imports=None,
    )
    elapsed_ms = (time.perf_counter() - t0) * 1000.0
    return tok_ids, mod, elapsed_ms, acc_total, draft_total, rounds, motif_acc_total


def _summarize_dflash_arm(
    *,
    motifs_enabled: bool,
    n_tasks: int,
    solved: int,
    parity: int,
    lats_ms: list[float],
    acc_total: int,
    draft_total: int,
    rounds_total: int,
    motif_acc_total: int,
) -> dict[str, Any]:
    med_ms = float(np.median(lats_ms)) if lats_ms else 0.0
    wall_ms = float(sum(lats_ms))
    return {
        "motifs_enabled": motifs_enabled,
        "tasks": n_tasks,
        "solved": solved,
        "proposed_tokens": draft_total,
        "accepted_tokens": acc_total,
        "accept_rate": round(acc_total / max(1, draft_total), 4),
        "motif_accepted_tokens": motif_acc_total,
        "verifier_forward_passes": rounds_total,
        "mean_rounds": round(rounds_total / max(1, n_tasks), 2),
        "wall_ms": round(wall_ms, 2),
        "median_ms": round(med_ms, 2),
        "greedy_exact_parity": f"{parity}/{n_tasks}",
        "greedy_parity_ok": parity == n_tasks,
    }


def _build_motif_ablation_summary(
    off_arm: dict[str, Any],
    on_arm: dict[str, Any],
) -> dict[str, Any]:
    return {
        "motifs_off": off_arm,
        "motifs_on": on_arm,
        "delta": {
            "proposed_tokens": on_arm["proposed_tokens"] - off_arm["proposed_tokens"],
            "accepted_tokens": on_arm["accepted_tokens"] - off_arm["accepted_tokens"],
            "motif_accepted_tokens": (
                on_arm["motif_accepted_tokens"] - off_arm["motif_accepted_tokens"]
            ),
            "verifier_forward_passes": (
                on_arm["verifier_forward_passes"] - off_arm["verifier_forward_passes"]
            ),
            "wall_ms": round(on_arm["wall_ms"] - off_arm["wall_ms"], 2),
            "median_ms": round(on_arm["median_ms"] - off_arm["median_ms"], 2),
            "both_greedy_parity_ok": bool(
                off_arm["greedy_parity_ok"] and on_arm["greedy_parity_ok"]
            ),
        },
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate DFlash-v2 4L block drafter on PLB_40")
    parser.add_argument("--model-dir", type=Path, default=Path("/tmp/vc-cache/qwen3-14b-4bit"))
    parser.add_argument("--head-ckpt", type=Path, required=True)
    parser.add_argument("--ar-drafter-ckpt", type=Path, required=True)
    parser.add_argument("--dflash-ckpt", type=Path, required=True)
    parser.add_argument("--dflash-metrics", type=Path, default=None)
    parser.add_argument("--motif-codec", type=Path, default=None)
    parser.add_argument(
        "--disable-motifs",
        action="store_true",
        help="Run DFlash without MacroPrefixMotifTable prefix drafting.",
    )
    parser.add_argument(
        "--motif-ablation",
        action="store_true",
        help="Run paired motifs=OFF then motifs=ON ablation with identical checkpoint and budget.",
    )
    parser.add_argument("--layer-split", type=int, default=20)
    parser.add_argument(
        "--out",
        type=Path,
        default=ROOT / "benchmarks" / "results" / "dflash_h20_ir160_results.json",
    )
    args = parser.parse_args()

    if args.motif_ablation and args.disable_motifs:
        parser.error("--motif-ablation and --disable-motifs are mutually exclusive")
    if args.motif_ablation and (args.motif_codec is None or not args.motif_codec.is_file()):
        parser.error("--motif-ablation requires an existing --motif-codec file")

    t0 = time.perf_counter()
    plb_suite = json.loads(
        (ROOT / "benchmarks" / "prompt_latent_bench_v1" / "suite.json").read_text(encoding="utf-8")
    )
    plb_tasks = list(plb_suite["zero_shot_tasks"])
    dflash = DFlashBlockDrafterV2MLX(args.dflash_ckpt)
    has_motif_codec = args.motif_codec is not None and args.motif_codec.is_file()
    motif_table = (
        StitchMotifCodec.load(args.motif_codec).to_prefix_motif_table()
        if (has_motif_codec and not args.disable_motifs and not args.motif_ablation)
        else None
    )

    backend = MlxQwenResidualBackend(
        args.model_dir,
        layer_start=args.layer_split,
        layer_end=args.layer_split,
        max_enc_len=96,
        load_upper_tail=True,
    )
    try:
        ext_shim = _BackendExtractorShim(backend, args.model_dir)
        verifier_model, head_meta = _load_native_head_checkpoint(args.head_ckpt, ext_shim)
        plb_items: list[tuple[dict[str, Any], np.ndarray]] = []
        for t in plb_tasks:
            hdr = format_sig_header_v1(
                t["prompt"],
                param_types=list(t["param_types"]),
                result_type=str(t["result_type"]),
                locs=list(t.get("locals") or []),
                has_memory=bool(t.get("has_memory") or t.get("memory_pages") is not None),
            )
            _, h_split = backend.extract_mid_pair(hdr)
            plb_items.append((t, np.asarray(h_split, dtype=np.float16)))

        g_lats: list[float] = []
        ar_lats: list[float] = []
        df_lats: list[float] = []
        ar_parity = df_parity = 0
        solved_g = solved_df = 0
        ar_acc_n = ar_acc_d = 0
        df_acc_n = df_acc_d = df_rounds = df_motif_acc = 0
        motif_ablation: dict[str, Any] | None = None

        with (
            MaskOracle(mode="typed_wasm", max_body_tokens=128, max_control_depth=6) as oracle,
            LatentSession() as latent,
            ManifoldClient() as mc,
        ):
            baselines: list[tuple[dict[str, Any], np.ndarray, list[int]]] = []
            for task, h_np in plb_items:
                pt = list(task["param_types"])
                rt = str(task["result_type"])
                locs = list(task.get("locals") or [])
                hm = bool(task.get("has_memory") or task.get("memory_pages") is not None)
                sid = int(task.get("sig_id", 0))
                cases = list(task.get("hidden_cases") or task.get("cases") or [])

                g_ids, g_mod, g_ms = _decode_native_wasm_masked(
                    verifier_model,
                    ext_shim,
                    oracle,
                    h_np,
                    sig_id=sid,
                    param_types=pt,
                    result_type=rt,
                    locs=locs,
                    has_memory=hm,
                    helpers=None,
                    imports=None,
                )
                s_ids, _s_mod, s_ms, n_acc, n_tot = _speculative_decode_native_wasm(
                    verifier_model,
                    ext_shim,
                    oracle,
                    latent,
                    args.ar_drafter_ckpt,
                    h_np,
                    sig_id=sid,
                    param_types=pt,
                    result_type=rt,
                    locs=locs,
                    has_memory=hm,
                    helpers=None,
                    imports=None,
                    drafter_max_enc_len=96,
                )
                ar_parity += int(s_ids == g_ids)
                ar_acc_n += n_acc
                ar_acc_d += n_tot
                g_lats.append(g_ms)
                ar_lats.append(s_ms)
                solved_g += int(_check_cases(mc, g_mod, cases))
                baselines.append((task, h_np, g_ids))

            def _eval_dflash_arm(arm_motif_table: Any | None) -> tuple[dict[str, Any], list[float]]:
                a_lats: list[float] = []
                a_parity = a_solved = 0
                a_acc_n = a_acc_d = a_rounds = a_motif_acc = 0
                for task, h_np, g_ids in baselines:
                    pt = list(task["param_types"])
                    rt = str(task["result_type"])
                    locs = list(task.get("locals") or [])
                    hm = bool(task.get("has_memory") or task.get("memory_pages") is not None)
                    sid = int(task.get("sig_id", 0))
                    cases = list(task.get("hidden_cases") or task.get("cases") or [])
                    d_ids, d_mod, d_ms, d_acc, d_tot, d_rnd, d_macc = _dflash_verify_decode(
                        dflash,
                        verifier_model,
                        ext_shim,
                        oracle,
                        h_np,
                        sig_id=sid,
                        param_types=pt,
                        result_type=rt,
                        locs=locs,
                        has_memory=hm,
                        motif_table=arm_motif_table,
                        max_seq_len=128,
                    )
                    a_parity += int(d_ids == g_ids)
                    a_acc_n += d_acc
                    a_acc_d += d_tot
                    a_rounds += d_rnd
                    a_motif_acc += d_macc
                    a_lats.append(d_ms)
                    a_solved += int(_check_cases(mc, d_mod, cases))
                summary = _summarize_dflash_arm(
                    motifs_enabled=arm_motif_table is not None,
                    n_tasks=len(baselines),
                    solved=a_solved,
                    parity=a_parity,
                    lats_ms=a_lats,
                    acc_total=a_acc_n,
                    draft_total=a_acc_d,
                    rounds_total=a_rounds,
                    motif_acc_total=a_motif_acc,
                )
                return summary, a_lats

            if args.motif_ablation:
                off_arm, _ = _eval_dflash_arm(None)
                fresh_table = StitchMotifCodec.load(args.motif_codec).to_prefix_motif_table()
                on_arm, df_lats = _eval_dflash_arm(fresh_table)
                motif_ablation = _build_motif_ablation_summary(off_arm, on_arm)
                df_parity = int(on_arm["greedy_exact_parity"].split("/")[0])
                solved_df = int(on_arm["solved"])
                df_acc_n = int(on_arm["accepted_tokens"])
                df_acc_d = int(on_arm["proposed_tokens"])
                df_rounds = int(on_arm["verifier_forward_passes"])
                df_motif_acc = int(on_arm["motif_accepted_tokens"])
                motifs_enabled_out = True
            else:
                single_arm, df_lats = _eval_dflash_arm(motif_table)
                df_parity = int(single_arm["greedy_exact_parity"].split("/")[0])
                solved_df = int(single_arm["solved"])
                df_acc_n = int(single_arm["accepted_tokens"])
                df_acc_d = int(single_arm["proposed_tokens"])
                df_rounds = int(single_arm["verifier_forward_passes"])
                df_motif_acc = int(single_arm["motif_accepted_tokens"])
                motifs_enabled_out = motif_table is not None

        med_g = float(np.median(g_lats))
        med_ar = float(np.median(ar_lats))
        med_df = float(np.median(df_lats))
        cloud_m = (
            json.loads(args.dflash_metrics.read_text(encoding="utf-8"))
            if args.dflash_metrics is not None and args.dflash_metrics.is_file()
            else None
        )
        out: dict[str, Any] = {
            "schema_version": 1,
            "suite": "DFlash_v2_4L_H20_IR160_PLB40",
            "backbone": "Qwen3-14B-4bit",
            "layer_split": args.layer_split,
            "block_size": dflash.block_size,
            "dflash_ckpt": args.dflash_ckpt.name,
            "dflash_mb": round(args.dflash_ckpt.stat().st_size / 1e6, 2),
            "vocab_size": int(head_meta.get("vocab_size", 160)),
            "motifs_enabled": motifs_enabled_out,
            "plb_40": {
                "tasks": len(plb_items),
                "solved_greedy": solved_g,
                "solved_dflash": solved_df,
                "ar_exact_parity": f"{ar_parity}/{len(plb_items)}",
                "dflash_exact_parity": f"{df_parity}/{len(plb_items)}",
                "dflash_parity_ok": df_parity == len(plb_items),
                "ar_accept_rate": round(ar_acc_n / max(1, ar_acc_d), 4),
                "dflash_accept_rate": round(df_acc_n / max(1, df_acc_d), 4),
                "dflash_accepted_over_drafted": f"{df_acc_n}/{df_acc_d}",
                "dflash_mean_rounds": round(df_rounds / max(1, len(plb_items)), 2),
                "dflash_motif_accepted_tokens": df_motif_acc,
                "median_greedy_ms": round(med_g, 2),
                "median_ar_spec_ms": round(med_ar, 2),
                "median_dflash_ms": round(med_df, 2),
                "ar_speedup_x": round(med_g / max(1e-6, med_ar), 3),
                "dflash_speedup_x": round(med_g / max(1e-6, med_df), 3),
            },
            "cloud_metrics": cloud_m,
            "total_seconds": round(time.perf_counter() - t0, 2),
        }
        if motif_ablation is not None:
            out["motif_ablation"] = motif_ablation
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(json.dumps(out, indent=2) + "\n", encoding="utf-8")
        print(json.dumps(out["plb_40"], indent=2), flush=True)
        if motif_ablation is not None:
            print(json.dumps({"motif_ablation": motif_ablation}, indent=2), flush=True)
    finally:
        backend.close()


if __name__ == "__main__":
    main()
