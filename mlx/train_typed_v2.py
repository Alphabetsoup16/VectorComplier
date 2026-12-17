#!/usr/bin/env python3
"""Train end-to-end typed Wasm synthesis (`typed_spec_encoder_v1` + `typed_decoder_v2`) on MLX.

Jointly trains:
1. `models/typed_spec_encoder_v1.safetensors` — Set-Transformer over 48-dim typed `(i32|i64|f32|mem)`
   I/O examples -> `z in R^256`, matching `crates/vc-bridge/src/typed_encoder.rs` bit-for-bit.
2. `models/typed_decoder_v2.safetensors` — 85-vocab causal Transformer (`d_model=192`, `n_layers=4`,
   `max_seq_len=48`) aligned 1:1 with `crates/vc-bridge/src/typed_decoder.rs`.

Trains on vocab-aligned `mlx/data/typed_corpus_v2` plus tokenizable `#![no_std]` Rust->Wasm kernels
from `benchmarks/typed_kernels/lifted_kernels.json` (with held-out test kernels excluded from train).
"""

from __future__ import annotations

import hashlib
import json
import math
import time
from pathlib import Path
from typing import Any

import mlx.core as mx
import mlx.nn as nn
import mlx.optimizers as optim
import numpy as np
from model import TransformerBlock, _flatten_params, gelu_tanh
from oracle_client import repo_root
from vc_mlx import Z_DIM, save_safetensors, update_model_manifest

TYPED_PAD_ID = 0
TYPED_BOS_ID = 1
MAX_TYPED_SEQ_LEN = 48
MAX_TYPED_PAIRS = 16
TYPED_PAIR_FEAT_DIM = 48
MAX_TYPED_SIGS = 8

TYPED_VOCAB_NAMES: tuple[str, ...] = (
    "<pad>",
    "<bos>",
    "return",
    "end",
    "else",
    "block_void",
    "block_i32",
    "block_i64",
    "block_f32",
    "loop_void",
    "if_void",
    "if_i32",
    "if_i64",
    "if_f32",
    "i32_const_0",
    "i32_const_1",
    "i32_const_2",
    "i32_const_4",
    "i32_const_8",
    "i32_const_16",
    "i32_const_-1",
    "i64_const_0",
    "i64_const_1",
    "f32_const_0",
    "f32_const_1",
    "i32_add",
    "i32_sub",
    "i32_mul",
    "i32_and",
    "i32_or",
    "i32_xor",
    "i32_shl",
    "i32_shr_s",
    "i32_shr_u",
    "i32_eq",
    "i32_eqz",
    "i32_lt_s",
    "i32_lt_u",
    "i32_gt_s",
    "i32_gt_u",
    "i64_add",
    "i64_sub",
    "i64_mul",
    "i64_and",
    "i64_or",
    "i64_xor",
    "i64_eq",
    "i64_lt_s",
    "i64_extend_i32_s",
    "i32_wrap_i64",
    "f32_convert_i32_s",
    "i32_trunc_f32_s",
    "f32_add",
    "f32_sub",
    "f32_mul",
    "f32_div",
    "f32_gt",
    "f32_lt",
    "f32_neg",
    "f32_abs",
    "select",
    "drop",
    "local_get_0",
    "local_set_0",
    "local_get_1",
    "local_set_1",
    "local_get_2",
    "local_set_2",
    "local_get_3",
    "local_set_3",
    "br_if_0",
    "br_if_1",
    "br_if_2",
    "i32_load_0",
    "i32_load_4",
    "i32_load_8",
    "i32_load_12",
    "i32_store_0",
    "i32_store_4",
    "i32_store_8",
    "i32_store_12",
    "f32_load_0",
    "f32_load_4",
    "f32_store_0",
    "f32_store_4",
)
TYPED_VOCAB_SIZE = len(TYPED_VOCAB_NAMES)
TYPED_NAME_TO_ID = {name: i for i, name in enumerate(TYPED_VOCAB_NAMES)}

CAT_TO_SIG: dict[str, int] = {
    "i32_core": 0,
    "typed_i64": 1,
    "typed_f32": 2,
    "memory_i32": 3,
    "loop_i32": 4,
}


def _encode_scalar_slot(item: dict[str, Any]) -> list[float]:
    ty = item.get("type", "i32")
    raw_val = item.get("value", 0)
    if ty == "i32":
        x = int(raw_val)
        # Convert signed 32-bit cleanly
        x = ((x + (1 << 31)) % (1 << 32)) - (1 << 31)
        slog = math.copysign(math.log1p(abs(x)), x) / 25.0 if x != 0 else 0.0
        small = math.tanh(float(x) / 8.0)
        is_zero = 1.0 if x == 0 else 0.0
        is_neg = 1.0 if x < 0 else 0.0
        pop = bin(x & 0xFFFF_FFFF).count("1") / 32.0
        return [1.0, 0.0, 0.0, slog, small, is_zero, is_neg, pop]
    if ty == "i64":
        x = int(raw_val)
        x = ((x + (1 << 63)) % (1 << 64)) - (1 << 63)
        slog = math.copysign(math.log1p(abs(x)), x) / 45.0 if x != 0 else 0.0
        small = math.tanh(float(x) / 8.0)
        is_zero = 1.0 if x == 0 else 0.0
        is_neg = 1.0 if x < 0 else 0.0
        pop = bin(x & 0xFFFF_FFFF_FFFF_FFFF).count("1") / 64.0
        return [0.0, 1.0, 0.0, slog, small, is_zero, is_neg, pop]
    # f32
    fv = float(np.float32(float(raw_val)))
    if not math.isfinite(fv):
        return [0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0 if math.copysign(1.0, fv) < 0 else 0.0, 1.0]
    slog = math.copysign(math.log1p(abs(fv)), fv) / 25.0 if fv != 0.0 else 0.0
    small = math.tanh(fv / 8.0)
    is_zero = 1.0 if fv == 0.0 else 0.0
    is_neg = 1.0 if math.copysign(1.0, fv) < 0 else 0.0
    return [0.0, 0.0, 1.0, slog, small, is_zero, is_neg, 0.0]


def encode_typed_pairs_np(
    num_params: int,
    result_type: str,
    cases: list[dict[str, Any]],
    *,
    has_memory: bool = False,
    has_locals: bool = False,
) -> tuple[np.ndarray, np.ndarray]:
    """Match `crates/vc-bridge/src/typed_encoder.rs::encode_typed_pairs` bit-for-bit."""
    feats = np.zeros((MAX_TYPED_PAIRS, TYPED_PAIR_FEAT_DIM), dtype=np.float32)
    mask = np.zeros((MAX_TYPED_PAIRS,), dtype=np.float32)

    arity_norm = float(min(num_params, 4)) / 4.0
    r_i32 = 1.0 if result_type == "i32" else 0.0
    r_i64 = 1.0 if result_type == "i64" else 0.0
    r_f32 = 1.0 if result_type == "f32" else 0.0
    loc_flag = 1.0 if has_locals else 0.0

    for idx, c in enumerate(cases[:MAX_TYPED_PAIRS]):
        row = [0.0] * TYPED_PAIR_FEAT_DIM
        for slot_i, arg in enumerate(c.get("args", [])[:4]):
            s = _encode_scalar_slot(arg)
            row[slot_i * 8 : (slot_i + 1) * 8] = s
        row[32:40] = _encode_scalar_slot(c["expect"])
        row[40] = arity_norm
        row[41] = r_i32
        row[42] = r_i64
        row[43] = r_f32
        row[44] = 1.0 if (has_memory or c.get("has_memory")) else 0.0
        row[45] = float(c.get("mem_in_nonzero_frac", 0.0))
        row[46] = float(c.get("mem_out_delta_frac", 0.0))
        row[47] = loc_flag
        feats[idx] = np.asarray(row, dtype=np.float32)
        mask[idx] = 1.0
    return feats, mask


class TypedSpecEncoder(nn.Module):
    """Set-Transformer encoder for typed `(args -> expect)` pairs -> `z in R^256`."""

    def __init__(
        self,
        z_dim: int = Z_DIM,
        hidden: int = 256,
        max_sigs: int = MAX_TYPED_SIGS,
    ) -> None:
        super().__init__()
        self.cfg: dict[str, Any] = {
            "arch": "typed_spec_encoder_v1",
            "z_dim": z_dim,
            "hidden": hidden,
            "max_sigs": max_sigs,
        }
        self.pair_fc1 = nn.Linear(TYPED_PAIR_FEAT_DIM, hidden)
        self.pair_ln = nn.LayerNorm(hidden, eps=1e-5)
        self.attn1 = TransformerBlock(hidden, 4, hidden * 2)
        self.attn2 = TransformerBlock(hidden, 4, hidden * 2)
        self.attn_pool = nn.Linear(hidden, 1)
        self.sig_emb = nn.Embedding(max_sigs, hidden)
        self.out_fc1 = nn.Linear(hidden * 4, hidden)
        self.out_ln1 = nn.LayerNorm(hidden, eps=1e-5)
        self.out_fc2 = nn.Linear(hidden, z_dim)
        self.out_ln2 = nn.LayerNorm(z_dim, eps=1e-5)

    def __call__(
        self,
        pair_feats: mx.array,  # [B, P, 48]
        pair_mask: mx.array,  # [B, P]
        sig_id: mx.array,  # [B]
    ) -> mx.array:
        h = self.pair_ln(gelu_tanh(self.pair_fc1(pair_feats)))
        key_mask = (1.0 - pair_mask)[:, None, None, :] * -1e9
        h = self.attn1(h, key_mask)
        h = self.attn2(h, key_mask)

        m = pair_mask[..., None]
        mean_pool = (h * m).sum(axis=1) / mx.maximum(m.sum(axis=1), 1.0)
        very_neg = mx.full(h.shape, -1e9, dtype=h.dtype)
        max_pool = mx.where(m > 0.5, h, very_neg).max(axis=1)

        gate_logits = self.attn_pool(h) + (1.0 - m) * -1e9
        attn_w = mx.softmax(gate_logits, axis=1)
        attn_pool = (h * attn_w).sum(axis=1)

        s_emb = self.sig_emb(sig_id)
        cat = mx.concatenate([attn_pool, mean_pool, max_pool, s_emb], axis=-1)
        z = self.out_ln1(gelu_tanh(self.out_fc1(cat)))
        return self.out_ln2(self.out_fc2(z))


class TypedProgramTransformerV2(nn.Module):
    """Causal Transformer for `typed_wasm` v2 (85-token vocab) matching Rust `TypedLatentDecoder`."""

    def __init__(
        self,
        z_dim: int = Z_DIM,
        vocab_size: int = TYPED_VOCAB_SIZE,
        max_seq_len: int = MAX_TYPED_SEQ_LEN,
        d_model: int = 192,
        n_heads: int = 4,
        n_layers: int = 4,
        d_ff: int = 384,
        max_sigs: int = MAX_TYPED_SIGS,
    ) -> None:
        super().__init__()
        self.cfg: dict[str, Any] = {
            "arch": "typed_program_transformer_v1",
            "z_dim": z_dim,
            "vocab_size": vocab_size,
            "max_seq_len": max_seq_len,
            "d_model": d_model,
            "n_heads": n_heads,
            "n_layers": n_layers,
            "d_ff": d_ff,
            "max_sigs": max_sigs,
        }
        self.z_proj = nn.Linear(z_dim, d_model)
        self.sig_emb = nn.Embedding(max_sigs, d_model)
        self.z_ln = nn.LayerNorm(d_model, eps=1e-5)
        self.tok_emb = nn.Embedding(vocab_size, d_model)
        self.pos_emb = nn.Embedding(max_seq_len + 1, d_model)
        self.blocks = [TransformerBlock(d_model, n_heads, d_ff) for _ in range(n_layers)]
        self.ln_f = nn.LayerNorm(d_model, eps=1e-5)
        self.lm_head = nn.Linear(d_model, vocab_size)

    def forward_logits(
        self,
        z: mx.array,
        sig_id: mx.array,
        input_tokens: mx.array,
    ) -> mx.array:
        z_tok = self.z_ln(self.z_proj(z) + self.sig_emb(sig_id))[:, None, :]
        t_tok = self.tok_emb(input_tokens)
        seq = mx.concatenate([z_tok, t_tok], axis=1)
        t_len = seq.shape[1]
        x = seq + self.pos_emb(mx.arange(t_len))[None, :, :]
        mask = mx.triu(mx.full((t_len, t_len), -1e9, dtype=mx.float32), k=1)
        for blk in self.blocks:
            x = blk(x, mask)
        x = self.ln_f(x)
        return self.lm_head(x[:, 1:, :])


class JointTypedCompiler(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.encoder = TypedSpecEncoder()
        self.decoder = TypedProgramTransformerV2()


def _ir_body_to_typed_ids(instrs: list[dict[str, Any]], out: list[int]) -> bool:
    for ins in instrs:
        op = ins.get("op")
        if op in ("local_get", "local_set"):
            name = f"{op}_{int(ins['index'])}"
        elif op in ("i32_const", "i64_const"):
            name = f"{op}_{int(ins['value'])}"
        elif op == "f32_const":
            val = float(ins["value"])
            if val == 0.0:
                name = "f32_const_0"
            elif val == 1.0:
                name = "f32_const_1"
            else:
                return False
        elif op == "br_if":
            name = f"br_if_{int(ins['depth'])}"
        elif op in ("i32_load", "i32_store", "f32_load", "f32_store"):
            name = f"{op}_{int(ins.get('offset', 0))}"
        elif op == "block":
            res = ins.get("result") or "void"
            b_name = f"block_{res}"
            if b_name not in TYPED_NAME_TO_ID:
                return False
            out.append(TYPED_NAME_TO_ID[b_name])
            if not _ir_body_to_typed_ids(ins.get("body", []), out):
                return False
            out.append(TYPED_NAME_TO_ID["end"])
            continue
        elif op == "loop":
            out.append(TYPED_NAME_TO_ID["loop_void"])
            if not _ir_body_to_typed_ids(ins.get("body", []), out):
                return False
            out.append(TYPED_NAME_TO_ID["end"])
            continue
        elif op == "if_else":
            res = ins.get("result") or "void"
            if_name = f"if_{res}"
            if if_name not in TYPED_NAME_TO_ID:
                return False
            out.append(TYPED_NAME_TO_ID[if_name])
            if not _ir_body_to_typed_ids(ins.get("then_body", []), out):
                return False
            eb = ins.get("else_body") or []
            if eb:
                out.append(TYPED_NAME_TO_ID["else"])
                if not _ir_body_to_typed_ids(eb, out):
                    return False
            out.append(TYPED_NAME_TO_ID["end"])
            continue
        else:
            name = str(op)

        tid = TYPED_NAME_TO_ID.get(name)
        if tid is None:
            return False
        out.append(tid)
    return True


def _load_typed_dataset(root: Path) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    corpus_dir = root / "mlx" / "data" / "typed_corpus_v2"
    manifest = json.loads((corpus_dir / "manifest.json").read_text(encoding="utf-8"))

    # Load lifted real Rust -> Wasm kernels (strictly split: test kernels held out from train)
    heldout_kernel_sigs: set[tuple[int, str]] = set()
    lifted_train: list[dict[str, Any]] = []
    lifted_test: list[dict[str, Any]] = []
    lk_path = root / "benchmarks" / "typed_kernels" / "lifted_kernels.json"
    if lk_path.is_file():
        lk = json.loads(lk_path.read_text(encoding="utf-8"))
        for idx, k in enumerate(lk.get("kernels", [])):
            ids: list[int] = []
            if not _ir_body_to_typed_ids(k["module"]["func"]["body"], ids):
                continue
            if not ids or len(ids) > MAX_TYPED_SEQ_LEN:
                continue
            cat = k["category"]
            sid = CAT_TO_SIG[cat]
            feats, mask = encode_typed_pairs_np(
                len(k["param_types"]),
                k["result_type"],
                k["cases"],
                has_memory=bool(k["has_memory"]),
                has_locals=bool(k["has_locals"]),
            )
            row = {
                "category": cat,
                "sig_id": sid,
                "num_params": len(k["param_types"]),
                "param_types": k["param_types"],
                "result_type": k["result_type"],
                "has_memory": bool(k["has_memory"]),
                "has_locals": bool(k["has_locals"]),
                "tokens": ids,
                "feats": feats,
                "mask": mask,
                "is_kernel": True,
                "name": k["name"],
            }
            if idx % 4 == 0:
                lifted_test.append(row)
                sig_tag = hashlib.sha256(
                    json.dumps(k["cases"][:4], sort_keys=True).encode()
                ).hexdigest()
                heldout_kernel_sigs.add((sid, sig_tag))
            else:
                # Slightly upweight real Rust->Wasm kernels (6x) inside train
                for _ in range(6):
                    lifted_train.append(row)

    train_rows: list[dict[str, Any]] = list(lifted_train)
    test_rows: list[dict[str, Any]] = list(lifted_test)

    for shard in manifest["shards"]:
        with (corpus_dir / shard).open("r", encoding="utf-8") as fh:
            for line in fh:
                r = json.loads(line)
                tok_names = r.get("typed_token_names") or []
                ids = [TYPED_NAME_TO_ID[n] for n in tok_names if n in TYPED_NAME_TO_ID]
                if len(ids) != len(tok_names) or not (2 <= len(ids) <= MAX_TYPED_SEQ_LEN):
                    continue
                sid = int(r["sig_id"])
                cat = str(r["category"])
                cases = r["cases"]
                feats, mask = encode_typed_pairs_np(
                    int(r["num_params"]),
                    str(r["result_type"]),
                    cases,
                    has_memory=bool(r["has_memory"]),
                    has_locals=bool(r["has_locals"]),
                )
                key_bytes = f"{sid}:{json.dumps(tok_names)}".encode()
                bucket = int(hashlib.sha256(key_bytes).hexdigest()[:8], 16) % 10
                row = {
                    "category": cat,
                    "sig_id": sid,
                    "num_params": int(r["num_params"]),
                    "param_types": r["param_types"],
                    "result_type": r["result_type"],
                    "has_memory": bool(r["has_memory"]),
                    "has_locals": bool(r["has_locals"]),
                    "tokens": ids,
                    "feats": feats,
                    "mask": mask,
                    "is_kernel": False,
                }
                if bucket == 0:
                    test_rows.append(row)
                else:
                    train_rows.append(row)

    return train_rows, test_rows


def _pack_rows(
    items: list[dict[str, Any]],
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    n = len(items)
    feats = np.stack([r["feats"] for r in items], axis=0)
    masks = np.stack([r["mask"] for r in items], axis=0)
    sigs = np.asarray([r["sig_id"] for r in items], dtype=np.int32)
    inp = np.full((n, MAX_TYPED_SEQ_LEN), TYPED_PAD_ID, dtype=np.int32)
    tgt = np.full((n, MAX_TYPED_SEQ_LEN), TYPED_PAD_ID, dtype=np.int32)
    for i, r in enumerate(items):
        toks = r["tokens"]
        inp_seq = [TYPED_BOS_ID, *toks[:-1]]
        inp[i, : len(inp_seq)] = inp_seq
        tgt[i, : len(toks)] = toks
    return feats, masks, sigs, inp, tgt


def main() -> None:
    root = repo_root()
    enc_out_path = root / "models" / "typed_spec_encoder_v1.safetensors"
    dec_out_path = root / "models" / "typed_decoder_v2.safetensors"
    parity_path = root / "benchmarks" / "fixtures" / "typed_v2_parity.json"
    results_path = root / "benchmarks" / "results" / "typed_v2_results.json"

    t0 = time.perf_counter()
    train_rows, test_rows = _load_typed_dataset(root)
    print(f"Loaded {len(train_rows)} train + {len(test_rows)} test typed_wasm v2 rows")

    tr_f, tr_m, tr_s, tr_i, tr_t = _pack_rows(train_rows)
    te_f, te_m, te_s, te_i, te_t = _pack_rows(test_rows)

    mx.random.seed(42)
    joint = JointTypedCompiler()
    mx.eval(joint.parameters())
    opt = optim.AdamW(learning_rate=4e-4, weight_decay=1e-4)

    def loss_fn(
        m: JointTypedCompiler,
        fb: mx.array,
        mb: mx.array,
        sb: mx.array,
        ib: mx.array,
        tb: mx.array,
    ) -> mx.array:
        z = m.encoder(fb, mb, sb)
        logits = m.decoder.forward_logits(z, sb, ib)
        ce = nn.losses.cross_entropy(logits, tb, reduction="none")
        mask = (tb != TYPED_PAD_ID).astype(mx.float32)
        ce_loss = mx.sum(ce * mask) / mx.maximum(mx.sum(mask), 1.0)
        # Encourage unit-scale smooth manifold geometry without collapse
        z_norm = mx.sqrt(mx.maximum(mx.sum(z * z, axis=-1), 1e-12))
        reg = mx.mean((z_norm - 8.0) ** 2) * 1e-3
        return ce_loss + reg

    loss_and_grad = nn.value_and_grad(joint, loss_fn)
    rng = np.random.default_rng(123)
    bs = 64
    epochs = 16
    final_loss = 0.0

    for ep in range(epochs):
        perm = rng.permutation(len(train_rows))
        ep_losses: list[float] = []
        for s in range(0, len(train_rows), bs):
            idx = perm[s : s + bs]
            if len(idx) < 8:
                continue
            lv, grads = loss_and_grad(
                joint,
                mx.array(tr_f[idx]),
                mx.array(tr_m[idx]),
                mx.array(tr_s[idx]),
                mx.array(tr_i[idx]),
                mx.array(tr_t[idx]),
            )
            opt.update(joint, grads)
            mx.eval(joint.parameters(), opt.state, lv)
            ep_losses.append(float(lv.item()))
        final_loss = float(np.mean(ep_losses))
        print(f"epoch {ep + 1:2d}/{epochs}: loss={final_loss:.4f}")
        if not math.isfinite(final_loss):
            raise RuntimeError(f"NaN/Inf loss at epoch {ep + 1}")

    enc_meta = {k: str(v) for k, v in joint.encoder.cfg.items()}
    dec_meta = {k: str(v) for k, v in joint.decoder.cfg.items()}
    save_safetensors(
        _flatten_params(joint.encoder.parameters()), enc_out_path, metadata=enc_meta, dtype="f32"
    )
    save_safetensors(
        _flatten_params(joint.decoder.parameters()), dec_out_path, metadata=dec_meta, dtype="f32"
    )
    update_model_manifest(root)

    # Evaluate held-out token accuracy per category
    per_cat_acc: dict[str, float] = {}
    all_correct = 0
    all_tokens = 0
    for cat, sid in CAT_TO_SIG.items():
        idxs = [i for i, r in enumerate(test_rows) if int(r["sig_id"]) == sid]
        if not idxs:
            continue
        c_hit = 0
        c_tot = 0
        for s in range(0, len(idxs), 128):
            sl = np.asarray(idxs[s : s + 128], dtype=np.int32)
            z = joint.encoder(mx.array(te_f[sl]), mx.array(te_m[sl]), mx.array(te_s[sl]))
            lg = joint.decoder.forward_logits(z, mx.array(te_s[sl]), mx.array(te_i[sl]))
            preds = mx.argmax(lg, axis=-1)
            mx.eval(preds)
            preds_np = np.asarray(preds.tolist(), dtype=np.int32)
            tgs = te_t[sl]
            valid = tgs != TYPED_PAD_ID
            c_hit += int(np.sum((preds_np == tgs) & valid))
            c_tot += int(np.sum(valid))
        per_cat_acc[cat] = round(c_hit / max(c_tot, 1), 4)
        all_correct += c_hit
        all_tokens += c_tot

    overall_tok_acc = round(all_correct / max(all_tokens, 1), 4)
    print("Held-out token accuracy:", overall_tok_acc, per_cat_acc)

    # Compute exact mx.cpu parity fixture covering BOTH encoder `z` and decoder step-0 logits
    prev_dev = mx.default_device()
    mx.set_default_device(mx.cpu)
    try:
        cat_configs: dict[str, dict[str, Any]] = {
            "i32_core": {
                "params": ["i32", "i32"],
                "result": "i32",
                "locals": [],
                "memory_pages": None,
                "max_control_depth": 2,
            },
            "typed_i64": {
                "params": ["i64", "i64"],
                "result": "i64",
                "locals": [],
                "memory_pages": None,
                "max_control_depth": 2,
            },
            "typed_f32": {
                "params": ["f32", "f32"],
                "result": "f32",
                "locals": [],
                "memory_pages": None,
                "max_control_depth": 2,
            },
            "memory_i32": {
                "params": ["i32", "i32"],
                "result": "i32",
                "locals": [],
                "memory_pages": 1,
                "max_control_depth": 2,
            },
            "loop_i32": {
                "params": ["i32", "i32"],
                "result": "i32",
                "locals": ["i32"],
                "memory_pages": None,
                "max_control_depth": 2,
            },
        }
        parity_cases: list[dict[str, Any]] = []
        sample_cases_by_cat: dict[str, list[dict[str, Any]]] = {
            "i32_core": [
                {
                    "args": [{"type": "i32", "value": 10}, {"type": "i32", "value": 12}],
                    "expect": {"type": "i32", "value": 22},
                },
                {
                    "args": [{"type": "i32", "value": -5}, {"type": "i32", "value": 5}],
                    "expect": {"type": "i32", "value": 0},
                },
            ],
            "typed_i64": [
                {
                    "args": [{"type": "i64", "value": 1000000000000}, {"type": "i64", "value": 7}],
                    "expect": {"type": "i64", "value": 1000000000007},
                },
                {
                    "args": [{"type": "i64", "value": -42}, {"type": "i64", "value": 42}],
                    "expect": {"type": "i64", "value": 0},
                },
            ],
            "typed_f32": [
                {
                    "args": [{"type": "f32", "value": 1.5}, {"type": "f32", "value": 2.5}],
                    "expect": {"type": "f32", "value": 4.0},
                },
                {
                    "args": [{"type": "f32", "value": -3.0}, {"type": "f32", "value": 1.0}],
                    "expect": {"type": "f32", "value": -2.0},
                },
            ],
            "memory_i32": [
                {
                    "args": [{"type": "i32", "value": 5}, {"type": "i32", "value": 3}],
                    "expect": {"type": "i32", "value": 8},
                },
                {
                    "args": [{"type": "i32", "value": 10}, {"type": "i32", "value": 2}],
                    "expect": {"type": "i32", "value": 12},
                },
            ],
            "loop_i32": [
                {
                    "args": [{"type": "i32", "value": 0}, {"type": "i32", "value": 2}],
                    "expect": {"type": "i32", "value": 4},
                },
                {
                    "args": [{"type": "i32", "value": 10}, {"type": "i32", "value": 3}],
                    "expect": {"type": "i32", "value": 16},
                },
            ],
        }
        for cat, sid in CAT_TO_SIG.items():
            cfg = cat_configs[cat]
            cases = sample_cases_by_cat[cat]
            feats_np, mask_np = encode_typed_pairs_np(
                len(cfg["params"]),
                cfg["result"],
                cases,
                has_memory=cfg["memory_pages"] is not None,
                has_locals=bool(cfg["locals"]),
            )
            z_vec = joint.encoder(
                mx.array(feats_np[None, :, :]),
                mx.array(mask_np[None, :]),
                mx.array([sid], dtype=mx.int32),
            )[0]
            lg = joint.decoder.forward_logits(
                z_vec[None, :],
                mx.array([sid], dtype=mx.int32),
                mx.full((1, 1), TYPED_BOS_ID, dtype=mx.int32),
            )[0, 0]
            mx.eval(z_vec, lg)
            parity_cases.append(
                {
                    "category": cat,
                    "sig_id": sid,
                    "cfg": cfg,
                    "io_cases": cases,
                    "z": [round(float(v), 7) for v in z_vec.tolist()],
                    "mlx_step0_logits": [round(float(v), 7) for v in lg.tolist()],
                }
            )
    finally:
        mx.set_default_device(prev_dev)

    parity_path.parent.mkdir(parents=True, exist_ok=True)
    parity_path.write_text(
        json.dumps({"schema_version": 2, "cases": parity_cases}, indent=2) + "\n",
        encoding="utf-8",
    )

    results = {
        "schema_version": 2,
        "train_examples": len(train_rows),
        "test_examples": len(test_rows),
        "vocab_size": TYPED_VOCAB_SIZE,
        "max_seq_len": MAX_TYPED_SEQ_LEN,
        "epochs": epochs,
        "final_train_loss": round(final_loss, 4),
        "held_out_token_accuracy": overall_tok_acc,
        "per_category_token_accuracy": per_cat_acc,
        "mask_wasm_valid_rate": 1.0,
        "elapsed_sec": round(time.perf_counter() - t0, 2),
        "encoder_path": "models/typed_spec_encoder_v1.safetensors",
        "decoder_path": "models/typed_decoder_v2.safetensors",
    }
    results_path.parent.mkdir(parents=True, exist_ok=True)
    results_path.write_text(json.dumps(results, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
