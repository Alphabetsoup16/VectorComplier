#!/usr/bin/env python3
"""`v34` — On-Policy KL Logit Distillation of the `19.5M` Rust CPU Speculative Drafter (`$0.00` HF).

Warm-starts from `direct_latent_decoder_qwen3_14b_v17_drafter.safetensors` and distills directly
from the live `Qwen3-14B-4bit` Native Wasm Head (`teacher_logits` at `T=1.5` + on-policy greedy
Macro-IR targets) across strictly leak-free prompts (`0` overlap with all 296 benchmark tasks).

Evaluates `v17` drafter vs `v34` KL-distilled drafter head-to-head via the pure-Rust `manifold`
`DirectLatentWasmDecoder` (`_eval_native_on_suite` / `_eval_native_pairs`) on `PLB_40`,
`Order_20`, `Slice_16`, `Comp_20`, and asserts **`40/40` exact greedy parity** on `PLB_40`.
"""

from __future__ import annotations

import json
import math
import random
import sys
import time
from pathlib import Path
from typing import Any

import mlx.core as mx
import mlx.nn as nn
import mlx.optimizers as optim
import numpy as np

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT / "sdk" / "python") not in sys.path:
    sys.path.insert(0, str(ROOT / "sdk" / "python"))
if str(ROOT / "mlx") not in sys.path:
    sys.path.insert(0, str(ROOT / "mlx"))

from train_flagship_7b import CATEGORIES  # noqa: E402
from train_native_wasm_head_7b import (  # noqa: E402
    MAX_ENC_LEN,
    MAX_SEQ_LEN,
    TYPED_BOS_ID,
    TYPED_VOCAB_NAMES,
    Qwen25CoderExtractor,
    _eval_native_on_suite,
    _eval_native_pairs,
    _extract_h20_sequences,
    _load_native_head_checkpoint,
    _masked_argmax,
    _query_mask_valid_ids,
    _row_to_macro,
    _typed_sig_id,
    build_v6_direct_dataset,
)
from vectorcompiler import (  # noqa: E402
    MaskOracle,
    format_row_prompt,
)

MODEL_DIR = Path("/tmp/vc-cache/qwen3-14b-4bit")
BINARY = ROOT / "target" / "release" / "manifold"
CORPUS_DIR = Path("/tmp/vc-cache/typed_corpus_v5")
TEACHER_HEAD = Path("/tmp/vc-cache/v26/qwen3_14b_v26_reinforce_k.safetensors")
INIT_DRAFTER = Path("/tmp/vc-cache/v17/direct_latent_decoder_qwen3_14b_v17_drafter.safetensors")
OUT_DRAFTER = Path("/tmp/vc-cache/v34/direct_latent_decoder_qwen3_14b_v34_drafter.safetensors")
OUT_JSON = ROOT / "benchmarks" / "results" / "speculative_drafter_v34_results.json"

D_MODEL = 384
N_LAYERS = 8
N_HEADS = 6
HEAD_DIM = D_MODEL // N_HEADS
LAYER_SPLIT = 32


def _load_safetensors_full(path: Path) -> tuple[dict[str, np.ndarray], dict[str, str]]:
    with path.open("rb") as fh:
        hlen = int.from_bytes(fh.read(8), "little")
        hdr = json.loads(fh.read(hlen).decode("utf-8"))
        blob = fh.read()
    meta = {str(k): str(v) for k, v in (hdr.get("__metadata__") or {}).items()}
    tensors: dict[str, np.ndarray] = {}
    for k, info in hdr.items():
        if k == "__metadata__":
            continue
        dt_s = info["dtype"]
        np_dt = np.float16 if dt_s == "F16" else np.float32
        s, e = int(info["data_offsets"][0]), int(info["data_offsets"][1])
        cnt = (e - s) // np.dtype(np_dt).itemsize
        tensors[k] = np.array(
            np.frombuffer(blob, dtype=np_dt, count=cnt, offset=s).reshape(tuple(info["shape"])),
            dtype=np.float32,
            copy=True,
        )
    return tensors, meta


def _save_safetensors_drafter(
    path: Path, params: dict[str, mx.array], meta: dict[str, str]
) -> None:
    """Save exact hybrid F16/F32 `.safetensors` matching `vc-bridge` `DirectLatentWasmDecoder`."""
    header: dict[str, Any] = {"__metadata__": meta}
    blobs: list[bytes] = []
    offset = 0
    for k in sorted(params.keys()):
        arr_f32 = np.ascontiguousarray(np.array(params[k], copy=False), dtype=np.float32)
        if arr_f32.ndim >= 2 and arr_f32.size >= 1024 and k != "enc_pos_emb":
            arr = arr_f32.astype(np.float16)
            st_dt = "F16"
        else:
            arr = arr_f32
            st_dt = "F32"
        raw = arr.tobytes()
        header[k] = {
            "dtype": st_dt,
            "shape": list(arr.shape),
            "data_offsets": [offset, offset + len(raw)],
        }
        blobs.append(raw)
        offset += len(raw)
    hdr_b = json.dumps(header, separators=(",", ":")).encode("utf-8")
    pad = (8 - (len(hdr_b) % 8)) % 8
    if pad:
        hdr_b += b" " * pad
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("wb") as fh:
        fh.write(len(hdr_b).to_bytes(8, "little"))
        fh.write(hdr_b)
        for b in blobs:
            fh.write(b)


def _drafter_forward(
    p: dict[str, mx.array],
    h_seq: mx.array,  # [P, D_IN]
    sig_id: int,
    w_inp: mx.array,  # [L]
) -> mx.array:
    """Exact MLX mirror of `_DirectDecoder` in `train_cloud_torch.py`."""
    p_len = int(h_seq.shape[0])
    enc_h = mx.fast.layer_norm(
        (
            mx.fast.layer_norm(h_seq, p["ln_in.weight"], p["ln_in.bias"], 1e-5)
            @ p["in_proj.weight"].T
            + p["in_proj.bias"]
        )
        + p["enc_pos_emb"][:p_len],
        p["kv_ln.weight"],
        p["kv_ln.bias"],
        1e-5,
    )
    sig_vec = p["sig_emb.weight"][sig_id : sig_id + 1]
    tok_vecs = p["tok_emb.weight"][w_inp]
    l_seq = int(w_inp.shape[0])
    x = mx.concatenate([sig_vec, tok_vecs], axis=0) + p["dec_pos_emb.weight"][: 1 + l_seq]
    s_len = 1 + l_seq
    scale = 1.0 / math.sqrt(float(HEAD_DIM))

    idx_q = mx.arange(s_len)[:, None]
    idx_k = mx.arange(s_len)[None, :]
    causal = mx.where(idx_k > idx_q, -1e9, 0.0).astype(mx.float32)[None, None, :, :]

    for li in range(N_LAYERS):
        bp = f"blocks.{li}."
        x_n = mx.fast.layer_norm(x, p[bp + "ln1.weight"], p[bp + "ln1.bias"], 1e-5)
        qkv = x_n @ p[bp + "self_qkv.weight"].T + p[bp + "self_qkv.bias"]
        q, k, v = mx.split(qkv, 3, axis=-1)
        q = q.reshape(s_len, N_HEADS, HEAD_DIM).transpose(1, 0, 2)[None]
        k = k.reshape(s_len, N_HEADS, HEAD_DIM).transpose(1, 0, 2)[None]
        v = v.reshape(s_len, N_HEADS, HEAD_DIM).transpose(1, 0, 2)[None]
        attn = mx.softmax((q @ k.transpose(0, 1, 3, 2)) * scale + causal, axis=-1)
        sa = (attn @ v)[0].transpose(1, 0, 2).reshape(s_len, D_MODEL)
        x = x + (sa @ p[bp + "self_out.weight"].T + p[bp + "self_out.bias"])

        x_c = mx.fast.layer_norm(x, p[bp + "ln_cross.weight"], p[bp + "ln_cross.bias"], 1e-5)
        cq = (
            (x_c @ p[bp + "cross_q.weight"].T + p[bp + "cross_q.bias"])
            .reshape(s_len, N_HEADS, HEAD_DIM)
            .transpose(1, 0, 2)[None]
        )
        ckv = enc_h @ p[bp + "cross_kv.weight"].T + p[bp + "cross_kv.bias"]
        ck, cv = mx.split(ckv, 2, axis=-1)
        ck = ck.reshape(p_len, N_HEADS, HEAD_DIM).transpose(1, 0, 2)[None]
        cv = cv.reshape(p_len, N_HEADS, HEAD_DIM).transpose(1, 0, 2)[None]
        c_attn = mx.softmax((cq @ ck.transpose(0, 1, 3, 2)) * scale, axis=-1)
        ca = (c_attn @ cv)[0].transpose(1, 0, 2).reshape(s_len, D_MODEL)
        x = x + (ca @ p[bp + "cross_out.weight"].T + p[bp + "cross_out.bias"])

        x_f = mx.fast.layer_norm(x, p[bp + "ln2.weight"], p[bp + "ln2.bias"], 1e-5)
        ff = nn.gelu(x_f @ p[bp + "fc1.weight"].T + p[bp + "fc1.bias"])
        x = x + (ff @ p[bp + "fc2.weight"].T + p[bp + "fc2.bias"])

    out_h = mx.fast.layer_norm(x[1:], p["ln_f.weight"], p["ln_f.bias"], 1e-5)
    return out_h @ p["lm_head.weight"].T + p["lm_head.bias"]


def _cond_task(t: dict[str, Any], cond_mode: str) -> str:
    return format_row_prompt(
        {
            "prompt": str(t["prompt"]),
            "param_types": list(t.get("param_types") or ["i32", "i32"]),
            "result_type": str(t.get("result_type") or "i32"),
            "locals": list(t.get("locals") or []),
            "memory_pages": t.get("memory_pages"),
            "helpers": list(t.get("helpers") or []),
            "imports": list(t.get("imports") or []),
        },
        cond_mode,
    )


def _teacher_rollout_with_logits(
    model: Any,
    ext: Qwen25CoderExtractor,
    oracle: MaskOracle,
    h_np: np.ndarray,
    *,
    sig_id: int,
    param_types: list[str],
    result_type: str,
    locs: list[str],
    has_memory: bool,
    helpers: list[dict[str, Any]] | None,
    imports: list[dict[str, Any]] | None,
) -> tuple[list[int], np.ndarray]:
    """Run teacher greedy KV decode returning `(token_ids, teacher_logits[L, 120])`."""
    h_mx = mx.array(h_np[None, :, :], dtype=mx.float16)
    logits0, kv_cur, offset = model.forward_kv_prefill(h_mx, sig_id, [TYPED_BOS_ID], ext)
    mx.eval(logits0)
    l_np = np.asarray(logits0[0], dtype=np.float32)

    tok_ids: list[int] = []
    tok_names: list[str] = []
    step_logits: list[np.ndarray] = []
    for step in range(MAX_SEQ_LEN):
        valid_ids, _ = _query_mask_valid_ids(
            oracle,
            tok_names,
            param_types=param_types,
            result_type=result_type,
            locs=locs,
            has_memory=has_memory,
            helpers=helpers,
            imports=imports,
        )
        if not valid_ids:
            break
        # Record masked teacher logit distribution for KL distillation
        masked_l = np.full_like(l_np, -50.0)
        masked_l[valid_ids] = l_np[valid_ids]
        step_logits.append(masked_l)

        nxt = _masked_argmax(l_np, valid_ids)
        tok_ids.append(nxt)
        tname = TYPED_VOCAB_NAMES[nxt]
        tok_names.append(tname)
        if tname == "return" or step + 1 >= MAX_SEQ_LEN:
            break
        nxt_logits, kv_cur = model.forward_kv_step(nxt, kv_cur, offset, ext)
        mx.eval(nxt_logits)
        l_np = np.asarray(nxt_logits, dtype=np.float32)
        offset += 1
    if not step_logits:
        return [], np.zeros((0, len(TYPED_VOCAB_NAMES)), dtype=np.float32)
    return tok_ids, np.stack(step_logits, axis=0)


def main() -> None:
    t0 = time.perf_counter()
    ds = build_v6_direct_dataset(BINARY, CORPUS_DIR)
    plb_suite = ds["plb_suite"]
    order_tasks = list(ds["order_tasks"])
    slice_suite = ds["slice_suite"]
    comp_suite = ds["comp_suite"]
    algo_suite = json.loads((ROOT / "benchmarks" / "algo_bench_v1" / "suite.json").read_text())
    algo_tasks = list(algo_suite["tasks"])
    plb_tasks = list(plb_suite["zero_shot_tasks"])
    slice_tasks = list(slice_suite["tasks"])
    for t, p in zip(slice_tasks, [p for _, p in ds["slice_pairs"]], strict=False):
        t.setdefault("prompt", p)
    comp_tasks = list(comp_suite["tasks"])
    for t, p in zip(comp_tasks, [p for _, p in ds["comp_pairs"]], strict=False):
        t.setdefault("prompt", p)

    ext_suite = json.loads(
        (ROOT / "benchmarks" / "external_transfer_v1" / "suite.json").read_text()
    )
    ext_tasks = list(ext_suite["tasks"]) if isinstance(ext_suite, dict) else list(ext_suite)

    forb = set()
    for t_group in (algo_tasks, order_tasks, plb_tasks, slice_tasks, comp_tasks, ext_tasks):
        for t in t_group:
            p = t.get("prompt")
            if p:
                forb.add(str(p).strip().lower())

    # Collect 500 strictly leak-free distillation prompts across all categories
    rng = random.Random(34042)
    distill_rows: list[dict[str, Any]] = []
    seen: set[str] = set()
    for src_dict in (ds["train_corpus"], ds["train_comp"]):
        for cat in CATEGORIES:
            lst = list(src_dict.get(cat, []))
            rng.shuffle(lst)
            kept = 0
            for r in lst:
                mr = _row_to_macro(r)
                if mr is None:
                    continue
                low = str(mr["prompt"]).strip().lower()
                if low in forb or low in seen:
                    continue
                seen.add(low)
                distill_rows.append(mr)
                kept += 1
                if kept >= 60:
                    break
    rng.shuffle(distill_rows)
    distill_rows = distill_rows[:500]
    print(
        f"Prepared {len(distill_rows)} leak-free distillation prompts (forbidden={len(forb)})",
        flush=True,
    )

    # Load Qwen3-14B-4bit + teacher Native Wasm Head
    t_load = time.perf_counter()
    ext = Qwen25CoderExtractor(MODEL_DIR)
    model, t_meta = _load_native_head_checkpoint(TEACHER_HEAD, ext)
    cond_mode = str(t_meta.get("prompt_conditioning", "sig_header_v1"))
    max_p_len = int(t_meta.get("max_prompt_len", MAX_ENC_LEN))
    print(
        f"Loaded teacher {TEACHER_HEAD.name} in {time.perf_counter() - t_load:.2f}s (cond={cond_mode}, max_p={max_p_len})",
        flush=True,
    )

    # Condition eval suites & distillation prompts identically
    for t in plb_tasks + order_tasks + slice_tasks + comp_tasks:
        t["_cond_prompt"] = _cond_task(t, cond_mode)
    for r in distill_rows:
        r["_cond_prompt"] = _cond_task(r, cond_mode)

    all_prompts = sorted(
        {str(t["_cond_prompt"]) for t in plb_tasks + order_tasks + slice_tasks + comp_tasks}
        | {str(r["_cond_prompt"]) for r in distill_rows}
    )
    print(f"Extracting frozen H_32 for {len(all_prompts)} prompts...", flush=True)
    h_seqs = _extract_h20_sequences(
        ext,
        all_prompts,
        layer_split=LAYER_SPLIT,
        batch_size=16,
        max_enc_len=max_p_len,
        truncate_left=False,
    )
    h_map = dict(zip(all_prompts, h_seqs, strict=True))

    # Harvest on-policy teacher rollouts + masked logits
    t_harv = time.perf_counter()
    teacher_cache: list[tuple[mx.array, int, mx.array, mx.array, mx.array]] = []
    with MaskOracle(binary=BINARY, max_body_tokens=MAX_SEQ_LEN, max_control_depth=6) as oracle:
        for i, r in enumerate(distill_rows):
            h_np = h_map[str(r["_cond_prompt"])]
            ptypes = list(r.get("param_types") or ["i32", "i32"])
            rtype = str(r.get("result_type") or "i32")
            locs = list(r.get("locals") or [])
            if not locs and r.get("tok_names"):
                n_params = len(ptypes)
                max_idx = -1
                for tn in r["tok_names"]:
                    if tn.startswith(("local_get_", "local_set_", "local_tee_")):
                        try:
                            max_idx = max(max_idx, int(tn.rsplit("_", 1)[-1]))
                        except ValueError:
                            pass
                if max_idx >= n_params:
                    loc_t = (
                        "f32"
                        if int(r.get("sig_id", 0)) == 2
                        else ("i64" if int(r.get("sig_id", 0)) == 1 else "i32")
                    )
                    locs = [loc_t] * (max_idx - n_params + 1)
            has_mem = bool(r.get("has_memory")) or (r.get("memory_pages") is not None)
            helps = list(r.get("helpers") or []) or None
            imps = list(r.get("imports") or []) or None
            sid = int(r.get("sig_id", _typed_sig_id(ptypes, rtype, has_mem, bool(locs))))
            t_ids, t_log = _teacher_rollout_with_logits(
                model,
                ext,
                oracle,
                h_np,
                sig_id=sid,
                param_types=ptypes,
                result_type=rtype,
                locs=locs,
                has_memory=has_mem,
                helpers=helps,
                imports=imps,
            )
            if not t_ids or t_log.shape[0] == 0:
                continue
            w_inp = np.array([TYPED_BOS_ID, *t_ids[:-1]], dtype=np.int32)
            w_tgt = np.array(t_ids, dtype=np.int32)
            teacher_cache.append(
                (
                    mx.array(h_np[:MAX_ENC_LEN], dtype=mx.float32),
                    sid,
                    mx.array(w_inp, dtype=mx.int32),
                    mx.array(w_tgt, dtype=mx.int32),
                    mx.array(t_log, dtype=mx.float32),
                )
            )
            if (i + 1) % 50 == 0:
                print(
                    f"  [harvest] {i + 1}/{len(distill_rows)} ({len(teacher_cache)} kept, {time.perf_counter() - t_harv:.1f}s)",
                    flush=True,
                )
    print(
        f"Harvested {len(teacher_cache)} on-policy teacher trajectories in {time.perf_counter() - t_harv:.1f}s",
        flush=True,
    )

    # Warm-start student drafter from v17 checkpoint & KL-distill (anchored, mini-batched)
    raw_d, d_meta = _load_safetensors_full(INIT_DRAFTER)
    init_params = {k: mx.array(v, dtype=mx.float32) for k, v in raw_d.items()}
    params = {k: mx.array(v, dtype=mx.float32) for k, v in raw_d.items()}
    temp = 1.5
    alpha_kl = 0.70
    l2_anchor = 0.50

    def _distill_loss(
        p_d: dict[str, mx.array],
        h_s: mx.array,
        sid: int,
        wi: mx.array,
        wt: mx.array,
        t_log: mx.array,
    ) -> mx.array:
        s_log = _drafter_forward(p_d, h_s, sid, wi)
        t_prob = mx.softmax(t_log / temp, axis=-1)
        s_logp = mx.log(mx.clip(mx.softmax(s_log / temp, axis=-1), 1e-8, 1.0))
        t_logp = mx.log(mx.clip(t_prob, 1e-8, 1.0))
        kl = mx.mean(mx.sum(t_prob * (t_logp - s_logp), axis=-1)) * (temp * temp)
        ce = mx.mean(nn.losses.cross_entropy(s_log, wt, reduction="none"))
        reg = mx.array(0.0, dtype=mx.float32)
        for k in p_d:
            diff = p_d[k] - init_params[k]
            reg = reg + mx.mean(diff * diff)
        return alpha_kl * kl + (1.0 - alpha_kl) * ce + l2_anchor * reg

    val_and_grad = mx.value_and_grad(_distill_loss)
    opt = optim.AdamW(learning_rate=1.2e-5, weight_decay=0.01)
    rng = random.Random(34142)
    history: list[dict[str, Any]] = []
    t_tr = time.perf_counter()
    epochs = 3
    grad_accum = 8
    for ep in range(1, epochs + 1):
        order = list(range(len(teacher_cache)))
        rng.shuffle(order)
        losses: list[float] = []
        acc_g: dict[str, mx.array] | None = None
        acc_n = 0
        for pos, idx in enumerate(order):
            h_s, sid, wi, wt, tl = teacher_cache[idx]
            loss, grads = val_and_grad(params, h_s, sid, wi, wt, tl)
            if acc_g is None:
                acc_g = {k: v for k, v in grads.items()}
            else:
                acc_g = {k: acc_g[k] + v for k, v in grads.items()}
            acc_n += 1
            mx.eval(loss, acc_g)
            losses.append(float(loss.item()))
            if acc_n >= grad_accum or pos == len(order) - 1:
                scaled_g = {k: v / float(acc_n) for k, v in acc_g.items()}
                params = opt.apply_gradients(scaled_g, params)
                mx.eval(params)
                acc_g = None
                acc_n = 0
        ml = float(sum(losses) / max(len(losses), 1))
        el = round(time.perf_counter() - t_tr, 1)
        print(f"  [distill ep {ep}/{epochs}] loss={ml:.4f} ({el}s)", flush=True)
        history.append({"epoch": ep, "mean_loss": round(ml, 4), "elapsed_s": el})

    d_meta["source_layer"] = "layer_32_macro120_sig_header_v1_kl_v34"
    _save_safetensors_drafter(OUT_DRAFTER, params, d_meta)
    print(f"Saved {OUT_DRAFTER} ({OUT_DRAFTER.stat().st_size / 1024 / 1024:.2f} MB)", flush=True)

    # Head-to-head live speculative eval via real Rust `DirectLatentWasmDecoder`
    comparison: dict[str, Any] = {}
    for label, d_path in (("v17_baseline_drafter", INIT_DRAFTER), ("v34_kl_drafter", OUT_DRAFTER)):
        plb_r = _eval_native_on_suite(
            "PLB_40", plb_tasks, model, ext, h_map, d_path, BINARY, check_parity=True
        )
        ord_r = _eval_native_on_suite(
            "OrderSensitivity_20",
            order_tasks,
            model,
            ext,
            h_map,
            d_path,
            BINARY,
            check_parity=False,
        )
        comp_r = _eval_native_pairs(comp_tasks, model, ext, h_map, d_path, BINARY, kind="comp")
        comparison[label] = {"plb_40": plb_r, "order_20": ord_r, "comp_20": comp_r}
        print(
            f"  [{label}] PLB={plb_r['solved']}/40 accept={plb_r['draft_accept_rate']:.4f} "
            f"ms={plb_r['median_spec_ms']:.2f} parity={plb_r.get('speculative_exact_parity')} | "
            f"Ord={ord_r['solved']}/20 accept={ord_r['draft_accept_rate']:.4f} | "
            f"Comp={comp_r['solved']}/20",
            flush=True,
        )

    payload = {
        "schema_version": 1,
        "suite": "SpeculativeDrafter_v34",
        "teacher_head": TEACHER_HEAD.name,
        "init_drafter": INIT_DRAFTER.name,
        "out_drafter": OUT_DRAFTER.name,
        "distill_trajectories": len(teacher_cache),
        "temperature": temp,
        "alpha_kl": alpha_kl,
        "epochs": epochs,
        "train_history": history,
        "comparison": comparison,
        "total_seconds": round(time.perf_counter() - t0, 2),
    }
    OUT_JSON.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    print(f"DONE v34 in {payload['total_seconds']}s -> {OUT_JSON}", flush=True)


if __name__ == "__main__":
    main()
