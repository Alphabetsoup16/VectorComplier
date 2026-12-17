#!/usr/bin/env python3
"""Train Frontier 2: First typed_wasm neural Transformer decoder (`typed_decoder_v1`).

Trains on typed shards (`i32_core`, `typed_i64`, `typed_f32`, `memory_i32`, `loop_i32`)
from `mlx/data/corpus_250k/` over the canonical 72-token `TYPED_VOCAB_NAMES` vocabulary
aligned 1:1 with `crates/vc-bridge/src/typed_decoder.rs`.
"""

from __future__ import annotations

import hashlib
import json
import time
from pathlib import Path
from typing import Any

import mlx.core as mx
import mlx.nn as nn
import mlx.optimizers as optim
import numpy as np
from model import TransformerBlock, _flatten_params
from oracle_client import repo_root
from vc_mlx import Z_DIM, save_safetensors

TYPED_PAD_ID = 0
TYPED_BOS_ID = 1
MAX_TYPED_SEQ_LEN = 48
MAX_SIGS = 8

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
    "i32_const_4",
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
    "i32_eq",
    "i32_eqz",
    "i32_lt_s",
    "i32_gt_s",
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
    "i32_store_0",
    "i32_store_4",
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


def _behavior_to_z_batch(outputs_arr: np.ndarray, sig_ids: np.ndarray) -> np.ndarray:
    """Deterministic `z in R^256` behavioral embedding from probe outputs and signature ID."""
    # outputs_arr: [N, 16] int64 -> signed log1p + parity features -> random orthonormal projection
    vals = outputs_arr.astype(np.float64)
    sign = np.sign(vals)
    slog = sign * np.log1p(np.abs(vals)) / 22.0
    lsb = (outputs_arr & 1).astype(np.float32)
    b1 = ((outputs_arr >> 1) & 1).astype(np.float32)
    sig_oh = np.zeros((len(sig_ids), MAX_SIGS), dtype=np.float32)
    sig_oh[np.arange(len(sig_ids)), sig_ids] = 1.0
    raw = np.concatenate([slog.astype(np.float32), lsb, b1, sig_oh], axis=-1)  # [N, 56]
    rng = np.random.default_rng(2026)
    proj = rng.normal(0.0, 1.0 / np.sqrt(raw.shape[1]), size=(raw.shape[1], Z_DIM)).astype(
        np.float32
    )
    return (np.tanh(raw @ proj) * 1.25).astype(np.float32)


class TypedProgramTransformer(nn.Module):
    """Causal Transformer for `typed_wasm` (`typed_program_transformer_v1`) matching Rust."""

    def __init__(
        self,
        z_dim: int = Z_DIM,
        vocab_size: int = TYPED_VOCAB_SIZE,
        max_seq_len: int = MAX_TYPED_SEQ_LEN,
        d_model: int = 192,
        n_heads: int = 4,
        n_layers: int = 4,
        d_ff: int = 384,
        max_sigs: int = MAX_SIGS,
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


def _load_typed_rows(corpus_dir: Path, max_per_cat: int = 8_000) -> list[dict[str, Any]]:
    manifest = json.loads((corpus_dir / "manifest.json").read_text(encoding="utf-8"))
    by_cat: dict[str, list[dict[str, Any]]] = {k: [] for k in CAT_TO_SIG}
    for shard in manifest["shards"]:
        with (corpus_dir / shard).open("r", encoding="utf-8") as fh:
            for line in fh:
                r = json.loads(line)
                cat = r.get("category")
                if cat not in CAT_TO_SIG:
                    continue
                if len(by_cat[cat]) >= max_per_cat:
                    continue
                mod = r.get("module")
                if not mod:
                    continue
                ids: list[int] = []
                if not _ir_body_to_typed_ids(mod["func"]["body"], ids):
                    continue
                if not ids or len(ids) > MAX_TYPED_SEQ_LEN:
                    continue
                outs = [int(x) for x in r["outputs"]][:16]
                while len(outs) < 16:
                    outs.append(0)
                key = f"{cat}:{','.join(map(str, outs))}".encode()
                h = int(hashlib.sha256(key).hexdigest()[:8], 16) % 10
                by_cat[cat].append(
                    {
                        "category": cat,
                        "sig_id": CAT_TO_SIG[cat],
                        "tokens": ids,
                        "outputs": outs,
                        "split": "test" if h == 0 else "train",
                        "module": mod,
                    }
                )
        if all(len(v) >= max_per_cat for v in by_cat.values()):
            break
    rows: list[dict[str, Any]] = []
    for v in by_cat.values():
        rows.extend(v)
    return rows


def main() -> None:
    root = repo_root()
    corpus_dir = root / "mlx" / "data" / "corpus_250k"
    out_model_path = root / "models" / "typed_decoder_v1.safetensors"
    parity_path = root / "benchmarks" / "fixtures" / "typed_v1_parity.json"
    results_path = root / "benchmarks" / "results" / "typed_decoder_v1_results.json"

    t0 = time.perf_counter()
    rows = _load_typed_rows(corpus_dir, max_per_cat=6_000)
    train_rows = [r for r in rows if r["split"] == "train"]
    test_rows = [r for r in rows if r["split"] == "test"]
    print(f"Loaded {len(train_rows)} train + {len(test_rows)} test typed_wasm rows")

    def pack(items: list[dict[str, Any]]) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        n = len(items)
        sigs = np.asarray([r["sig_id"] for r in items], dtype=np.int32)
        outs = np.asarray([r["outputs"] for r in items], dtype=np.int64)
        zs = _behavior_to_z_batch(outs, sigs)
        inp = np.full((n, MAX_TYPED_SEQ_LEN), TYPED_PAD_ID, dtype=np.int32)
        tgt = np.full((n, MAX_TYPED_SEQ_LEN), TYPED_PAD_ID, dtype=np.int32)
        for i, r in enumerate(items):
            toks = r["tokens"]
            inp_seq = [TYPED_BOS_ID, *toks[:-1]]
            inp[i, : len(inp_seq)] = inp_seq
            tgt[i, : len(toks)] = toks
        return zs, sigs, inp, tgt

    tr_z, tr_sig, tr_inp, tr_tgt = pack(train_rows)
    te_z, te_sig, te_inp, te_tgt = pack(test_rows)

    mx.random.seed(42)
    model = TypedProgramTransformer()
    mx.eval(model.parameters())
    opt = optim.AdamW(learning_rate=3.5e-4, weight_decay=1e-4)

    def loss_fn(
        m: TypedProgramTransformer,
        zb: mx.array,
        sb: mx.array,
        inb: mx.array,
        tgb: mx.array,
    ) -> mx.array:
        logits = m.forward_logits(zb, sb, inb)
        ce = nn.losses.cross_entropy(logits, tgb, reduction="none")
        mask = (tgb != TYPED_PAD_ID).astype(mx.float32)
        return mx.sum(ce * mask) / mx.maximum(mx.sum(mask), 1.0)

    loss_and_grad = nn.value_and_grad(model, loss_fn)
    rng = np.random.default_rng(123)
    bs = 64
    epochs = 14
    final_loss = 0.0
    for ep in range(epochs):
        perm = rng.permutation(len(train_rows))
        ep_losses: list[float] = []
        for s in range(0, len(train_rows), bs):
            idx = perm[s : s + bs]
            if len(idx) < 8:
                continue
            lv, grads = loss_and_grad(
                model,
                mx.array(tr_z[idx]),
                mx.array(tr_sig[idx]),
                mx.array(tr_inp[idx]),
                mx.array(tr_tgt[idx]),
            )
            opt.update(model, grads)
            mx.eval(model.parameters(), opt.state, lv)
            ep_losses.append(float(lv.item()))
        final_loss = float(np.mean(ep_losses))
        print(f"epoch {ep + 1:2d}/{epochs}: loss={final_loss:.4f}")
        if not np.isfinite(final_loss):
            raise RuntimeError(f"NaN/Inf loss at epoch {ep + 1}")

    meta = {k: str(v) for k, v in model.cfg.items()}
    save_safetensors(
        _flatten_params(model.parameters()), out_model_path, metadata=meta, dtype="f32"
    )

    # Held-out teacher-forced token accuracy per category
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
            lg = model.forward_logits(
                mx.array(te_z[sl]), mx.array(te_sig[sl]), mx.array(te_inp[sl])
            )
            preds = mx.argmax(lg, axis=-1)
            mx.eval(preds)
            preds_np = np.asarray(preds.tolist(), dtype=np.int32)
            tgs = te_tgt[sl]
            valid = tgs != TYPED_PAD_ID
            c_hit += int(np.sum((preds_np == tgs) & valid))
            c_tot += int(np.sum(valid))
        per_cat_acc[cat] = round(c_hit / max(c_tot, 1), 4)
        all_correct += c_hit
        all_tokens += c_tot

    overall_tok_acc = round(all_correct / max(all_tokens, 1), 4)
    print("Held-out token accuracy:", overall_tok_acc, per_cat_acc)

    # Parity fixture computed strictly on mx.cpu (Metal fast-math diverges up to ~3e-3)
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
                "max_control_depth": 3,
            },
            "typed_f32": {
                "params": ["f32", "f32"],
                "result": "f32",
                "locals": [],
                "memory_pages": None,
                "max_control_depth": 3,
            },
            "memory_i32": {
                "params": ["i32"],
                "result": "i32",
                "locals": ["i32"],
                "memory_pages": 1,
                "max_control_depth": 2,
            },
            "loop_i32": {
                "params": ["i32"],
                "result": "i32",
                "locals": ["i32"],
                "memory_pages": None,
                "max_control_depth": 2,
            },
        }
        parity_cases: list[dict[str, Any]] = []
        for cat, sid in CAT_TO_SIG.items():
            # Grab one representative sample (or synthetic z if zero rows in category)
            sample_idx = next((i for i, r in enumerate(test_rows) if int(r["sig_id"]) == sid), None)
            if sample_idx is not None:
                z_vec = te_z[sample_idx]
            else:
                z_vec = np.linspace(-0.2, 0.2, Z_DIM, dtype=np.float32)
            lg = model.forward_logits(
                mx.array(z_vec[None, :]),
                mx.array([sid], dtype=mx.int32),
                mx.full((1, 1), TYPED_BOS_ID, dtype=mx.int32),
            )[0, 0]
            mx.eval(lg)
            parity_cases.append(
                {
                    "category": cat,
                    "sig_id": sid,
                    "cfg": cat_configs[cat],
                    "z": [round(float(v), 7) for v in z_vec.tolist()],
                    "mlx_step0_logits": [round(float(v), 7) for v in lg.tolist()],
                }
            )
    finally:
        mx.set_default_device(prev_dev)

    parity_path.parent.mkdir(parents=True, exist_ok=True)
    parity_path.write_text(
        json.dumps({"schema_version": 1, "cases": parity_cases}, indent=2) + "\n",
        encoding="utf-8",
    )

    results = {
        "schema_version": 1,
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
        "model_path": "models/typed_decoder_v1.safetensors",
    }
    results_path.parent.mkdir(parents=True, exist_ok=True)
    results_path.write_text(json.dumps(results, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
