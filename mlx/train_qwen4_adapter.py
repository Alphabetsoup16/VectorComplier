#!/usr/bin/env python3
"""Train `qwen4_latent_adapter_v1` mapping Qwen4 Layer-0 `token_embd` -> typed Wasm latent space.

Honesty note on extracted representation:
  This adapter consumes mean-pooled 2048-d Layer-0 token embeddings (`token_embd.weight`,
  `GGML_TYPE_Q8_0`) directly from the quantized Qwen4-35B-A3B-NVFP4 GGUF file and metadata in
  `~/.splash/prepared-model.txt`, without running full 41-layer autoregressive forward inference.
  That representation is explicitly recorded in safetensors metadata as
  `source_layer = "0_token_embd"` and `pooling = "mean_layer0_token_embd"`.

Strict 4-layer anti-leakage excludes all `PromptLatentBench_v1`, `TypedBench_v1`, and
`TypedBench_v2` programs during training and emits an offline self-contained parity fixture for
`vc-bridge` (`LatentProjector`).
"""

from __future__ import annotations

import argparse
import json
import math
import random
import re
import struct
import sys
import time
from pathlib import Path
from typing import Any

import mlx.core as mx
import mlx.nn as nn
import mlx.optimizers as optim
import numpy as np

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT / "mlx") not in sys.path:
    sys.path.insert(0, str(ROOT / "mlx"))
if str(ROOT / "sdk" / "python") not in sys.path:
    sys.path.insert(0, str(ROOT / "sdk" / "python"))

from model import _flatten_params  # noqa: E402
from quantize_f16 import quantize_file_hybrid_f16  # noqa: E402
from train_latent_bridge import (  # noqa: E402
    BRIDGE_D_HID,
    BRIDGE_NUM_PARTS,
    LatentProjectorMLX,
    _load_training_pools,
    _multi_pos_infonce,
    _rows_from_prompt_latent_bench,
    verbalize_program,
)
from train_typed_v2 import (  # noqa: E402
    CATEGORIES,
    MAX_TYPED_SIGS,
    TYPED_BOS_ID,
    TYPED_PAD_ID,
    load_typed_models,
)
from vc_mlx import Z_DIM, save_safetensors, update_model_manifest  # noqa: E402
from vectorcompiler import ManifoldClient, ManifoldError  # noqa: E402

ADAPTER_ARCH = "llm_latent_adapter_v1"
QWEN4_D_IN = 2048
ADAPTER_D_HID = BRIDGE_D_HID
ADAPTER_NUM_PARTS = BRIDGE_NUM_PARTS

_PRETOK_RE = re.compile(
    r"(?:'[sStTdDmM]|'[rR][eE]|'[vV][eE]|'[lL][lL]| ?[A-Za-z]+| ?[0-9]| ?[^\sA-Za-z0-9]+|\s+)"
)


def _default_qwen_model_dir() -> Path:
    prep = Path.home() / ".splash" / "prepared-model.txt"
    if not prep.is_file():
        raise FileNotFoundError(
            f"Splash prepared-model locator not found at {prep}; pass --qwen-model-dir explicitly"
        )
    resolved = Path(prep.read_text(encoding="utf-8").strip())
    if not resolved.is_dir():
        raise FileNotFoundError(f"Resolved Qwen4 directory does not exist: {resolved}")
    return resolved


def _read_gguf_str(f: Any) -> str:
    n = struct.unpack("<Q", f.read(8))[0]
    return bytes(f.read(n)).decode("utf-8", errors="replace")


def _skip_or_read_gguf_val(f: Any, vtype: int, *, capture: bool = False) -> Any:
    fmts = {
        0: "<B",
        1: "<b",
        2: "<H",
        3: "<h",
        4: "<I",
        5: "<i",
        6: "<f",
        7: "<?",
        10: "<Q",
        11: "<q",
        12: "<d",
    }
    if vtype in fmts:
        sz = struct.calcsize(fmts[vtype])
        raw = f.read(sz)
        return struct.unpack(fmts[vtype], raw)[0] if capture else None
    if vtype == 8:
        if capture:
            return _read_gguf_str(f)
        n = struct.unpack("<Q", f.read(8))[0]
        f.seek(n, 1)
        return None
    if vtype == 9:
        elem_t, count = struct.unpack("<IQ", f.read(12))
        for _ in range(count):
            _skip_or_read_gguf_val(f, elem_t, capture=False)
        return None
    raise ValueError(f"Unsupported GGUF metadata value type: {vtype}")


def _bytes_to_unicode() -> dict[int, str]:
    bs = (
        list(range(ord("!"), ord("~") + 1))
        + list(range(ord("\xa1"), ord("\xac") + 1))
        + list(range(ord("\xae"), ord("\xff") + 1))
    )
    cs = bs[:]
    n = 0
    for b in range(256):
        if b not in bs:
            bs.append(b)
            cs.append(256 + n)
            n += 1
    return dict(zip(bs, [chr(c) for c in cs], strict=True))


class Qwen4Layer0Extractor:
    """Pure-Python ByteLevel BPE + `GGML_TYPE_Q8_0` `token_embd.weight` extractor."""

    def __init__(self, model_dir: Path | None = None) -> None:
        self.model_dir = model_dir if model_dir is not None else _default_qwen_model_dir()
        self.gguf_path = self.model_dir / "target" / "Qwen4-35B-A3B-NVFP4-00001-of-00002.gguf"
        self.tok_path = self.model_dir / "tokenizer" / "tokenizer.json"
        if not self.gguf_path.is_file():
            raise FileNotFoundError(f"Missing Qwen4 GGUF file: {self.gguf_path}")
        if not self.tok_path.is_file():
            raise FileNotFoundError(f"Missing Qwen4 tokenizer.json: {self.tok_path}")

        self._f = self.gguf_path.open("rb")
        if self._f.read(4) != b"GGUF":
            raise ValueError(f"Invalid GGUF header in {self.gguf_path}")
        _ver, n_tensors, n_kv = struct.unpack("<IQQ", self._f.read(20))
        alignment = 32
        for _ in range(n_kv):
            k = _read_gguf_str(self._f)
            vt = struct.unpack("<I", self._f.read(4))[0]
            val = _skip_or_read_gguf_val(self._f, vt, capture=(k == "general.alignment"))
            if k == "general.alignment" and val is not None:
                alignment = int(val)

        tok_info: tuple[tuple[int, ...], int, int] | None = None
        for _ in range(n_tensors):
            name = _read_gguf_str(self._f)
            nd = struct.unpack("<I", self._f.read(4))[0]
            dims = tuple(struct.unpack(f"<{nd}Q", self._f.read(8 * nd)))
            ttype, off = struct.unpack("<IQ", self._f.read(12))
            if name == "token_embd.weight":
                tok_info = (dims, int(ttype), int(off))
        if tok_info is None:
            raise KeyError("GGUF tensor `token_embd.weight` not found")
        dims, ttype, rel_off = tok_info
        if ttype != 8 or len(dims) != 2 or dims[0] != QWEN4_D_IN:
            raise ValueError(
                f"Unexpected token_embd.weight layout: dims={dims}, ggml_type={ttype} (expected Q8_0=8)"
            )
        pos = self._f.tell()
        data_start = ((pos + alignment - 1) // alignment) * alignment
        self.d_model = int(dims[0])
        self.vocab_size = int(dims[1])
        self.n_blocks = self.d_model // 32
        self.row_bytes = self.n_blocks * 34
        self.table_offset = data_start + rel_off

        tok_json = json.loads(self.tok_path.read_text(encoding="utf-8"))
        self.vocab: dict[str, int] = dict(tok_json["model"]["vocab"])
        self.b2u = _bytes_to_unicode()
        merges_raw = tok_json["model"]["merges"]
        self.bpe_ranks: dict[tuple[str, str], int] = {
            (tuple(m.split()) if isinstance(m, str) else (str(m[0]), str(m[1]))): idx  # type: ignore[misc]
            for idx, m in enumerate(merges_raw)
        }
        self._bpe_cache: dict[str, tuple[str, ...]] = {}
        self._row_cache: dict[int, np.ndarray] = {}

    def close(self) -> None:
        if not self._f.closed:
            self._f.close()

    def _bpe(self, token_str: str) -> tuple[str, ...]:
        cached = self._bpe_cache.get(token_str)
        if cached is not None:
            return cached
        word = tuple(token_str)
        if len(word) <= 1:
            self._bpe_cache[token_str] = word
            return word
        while len(word) > 1:
            pairs = {(word[i], word[i + 1]) for i in range(len(word) - 1)}
            best = min(pairs, key=lambda p: self.bpe_ranks.get(p, 10**12), default=None)
            if best is None or best not in self.bpe_ranks:
                break
            a, b = best
            new_word: list[str] = []
            i = 0
            while i < len(word):
                if i < len(word) - 1 and word[i] == a and word[i + 1] == b:
                    new_word.append(a + b)
                    i += 2
                else:
                    new_word.append(word[i])
                    i += 1
            word = tuple(new_word)
        self._bpe_cache[token_str] = word
        return word

    def encode_bpe(self, text: str) -> list[int]:
        ids: list[int] = []
        for seg in _PRETOK_RE.findall(text):
            u = "".join(self.b2u[b] for b in seg.encode("utf-8"))
            for piece in self._bpe(u):
                tid = self.vocab.get(piece)
                if tid is not None and 0 <= tid < self.vocab_size:
                    ids.append(tid)
                else:
                    for ch in piece:
                        ctid = self.vocab.get(ch)
                        if ctid is not None and 0 <= ctid < self.vocab_size:
                            ids.append(ctid)
        if not ids:
            # Fallback non-empty token (`!` or token 0) so empty strings never collapse to zero rows.
            ids.append(self.vocab.get("!", 0))
        return ids

    def _read_q8_row(self, tid: int) -> np.ndarray:
        cached = self._row_cache.get(tid)
        if cached is not None:
            return cached
        self._f.seek(self.table_offset + tid * self.row_bytes)
        raw = self._f.read(self.row_bytes)
        dt = np.frombuffer(raw, dtype=np.uint8).reshape(self.n_blocks, 34)
        d = dt[:, :2].view(np.float16).astype(np.float32)
        qs = dt[:, 2:].view(np.int8).astype(np.float32)
        vec = (d * qs).reshape(self.d_model).astype(np.float32, copy=False)
        self._row_cache[tid] = vec
        return vec

    def embed_prompt(self, text: str) -> np.ndarray:
        ids = self.encode_bpe(text)
        rows = [self._read_q8_row(tid) for tid in ids]
        out = np.mean(rows, axis=0, dtype=np.float32)
        if not np.all(np.isfinite(out)):
            raise ValueError(f"Non-finite Layer-0 embedding for prompt: {text!r}")
        return out

    def embed_batch(self, prompts: list[str]) -> np.ndarray:
        return np.stack([self.embed_prompt(p) for p in prompts], axis=0).astype(np.float32)


def save_qwen4_adapter_safetensors(model: LatentProjectorMLX, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    metadata = {
        "arch": ADAPTER_ARCH,
        "d_in": str(model.d_in),
        "d_hid": str(model.d_hid),
        "z_dim": str(model.z_dim),
        "max_sigs": str(model.max_sigs),
        "num_parts": str(model.num_parts),
        "source_model": "Qwen4-35B-A3B-NVFP4",
        "source_layer": "0_token_embd",
        "pooling": "mean_layer0_token_embd",
    }
    save_safetensors(_flatten_params(model.parameters()), path, metadata=metadata, dtype="f32")
    quantize_file_hybrid_f16(path)


def load_qwen4_adapter_model(path: Path) -> LatentProjectorMLX:
    loaded = mx.load(str(path), return_metadata=True)
    if isinstance(loaded, tuple):
        tensors, meta = loaded
    else:
        tensors, meta = loaded, {}
    model = LatentProjectorMLX(
        d_in=int(meta.get("d_in", QWEN4_D_IN)),
        d_hid=int(meta.get("d_hid", ADAPTER_D_HID)),
        z_dim=int(meta.get("z_dim", Z_DIM)),
        max_sigs=int(meta.get("max_sigs", MAX_TYPED_SIGS)),
        num_parts=int(meta.get("num_parts", ADAPTER_NUM_PARTS)),
    )
    model.load_weights([(k, v.astype(mx.float32)) for k, v in tensors.items()])
    mx.eval(model.parameters())
    return model


def evaluate_adapter_metrics(
    model: LatentProjectorMLX,
    rows: list[dict[str, Any]],
    extractor: Qwen4Layer0Extractor,
    enc: Any,
    dec: Any,
    part_mask_row: mx.array,
) -> dict[str, Any]:
    if not rows:
        return {}
    z_preds: list[np.ndarray] = []
    z_tgts: list[np.ndarray] = []
    sigs: list[int] = []
    behs: list[int] = []
    tok_hits = 0
    tok_tot = 0
    sig_hits = 0

    for vs in range(0, len(rows), 128):
        vb = rows[vs : vs + 128]
        h_np = extractor.embed_batch([str(x["prompt"]) for x in vb])
        feats = np.stack([x["feats"] for x in vb], axis=0)
        mask = np.stack([x["mask"] for x in vb], axis=0)
        v_sigs = np.asarray([x["sig_id"] for x in vb], dtype=np.int32)
        vz_tgt, _ = enc.encode_with_parts(mx.array(feats), mx.array(mask), mx.array(v_sigs))
        vz_nl, vp_nl, vsig_lg = model(mx.array(h_np), training=False)
        mx.eval(vz_tgt, vz_nl, vp_nl, vsig_lg)

        z_preds.append(np.asarray(vz_nl.tolist(), dtype=np.float32))
        z_tgts.append(np.asarray(vz_tgt.tolist(), dtype=np.float32))
        sigs.extend(int(x["sig_id"]) for x in vb)
        behs.extend(int(x["beh_id"]) for x in vb)
        preds_sig = np.asarray(mx.argmax(vsig_lg, axis=-1).tolist(), dtype=np.int32)
        sig_hits += int(np.sum(preds_sig == v_sigs))

        max_len = max(len(x["ids"]) for x in vb)
        inp = np.full((len(vb), max_len), TYPED_PAD_ID, dtype=np.int32)
        tgt = np.full((len(vb), max_len), TYPED_PAD_ID, dtype=np.int32)
        for i, x in enumerate(vb):
            ids = x["ids"]
            inp[i, 0] = TYPED_BOS_ID
            if len(ids) > 1:
                inp[i, 1 : len(ids)] = ids[:-1]
            tgt[i, : len(ids)] = ids
        vp_pad = mx.concatenate([vp_nl, mx.zeros((len(vb), 8 - ADAPTER_NUM_PARTS, Z_DIM))], axis=1)
        v_pmask = mx.repeat(part_mask_row, len(vb), axis=0)
        v_lg = dec.forward_logits(
            vz_nl, mx.array(v_sigs), mx.array(inp), parts=vp_pad, part_mask=v_pmask
        )
        v_preds = np.asarray(mx.argmax(v_lg, axis=-1).tolist(), dtype=np.int32)
        valid = tgt != TYPED_PAD_ID
        tok_hits += int(np.sum((v_preds == tgt) & valid))
        tok_tot += int(np.sum(valid))

    zn_all = np.concatenate(z_preds, axis=0)
    zt_all = np.concatenate(z_tgts, axis=0)
    zn_norm = zn_all / (np.linalg.norm(zn_all, axis=-1, keepdims=True) + 1e-8)
    zt_norm = zt_all / (np.linalg.norm(zt_all, axis=-1, keepdims=True) + 1e-8)
    cos_mean = float(np.mean(np.sum(zn_norm * zt_norm, axis=-1)))
    l2_mean = float(np.mean(np.linalg.norm(zn_all - zt_all, axis=-1)))

    rng_perm = np.random.default_rng(17)
    perm_idx = np.arange(len(zt_all))
    sigs_arr = np.asarray(sigs)
    behs_arr = np.asarray(behs)
    for sid in np.unique(sigs_arr):
        idxs = np.where(sigs_arr == sid)[0]
        shuffled = idxs.copy()
        rng_perm.shuffle(shuffled)
        perm_idx[idxs] = shuffled
    rand_l2_mean = float(np.mean(np.linalg.norm(zn_all - zt_all[perm_idx], axis=-1)))
    delta_l2_pct = ((l2_mean - rand_l2_mean) / max(rand_l2_mean, 1e-8)) * 100.0

    top1_hits = 0
    top5_hits = 0
    ret_total = 0
    for sid in np.unique(sigs_arr):
        idxs = np.where(sigs_arr == sid)[0]
        if len(idxs) < 2:
            continue
        proto_vecs: list[np.ndarray] = []
        proto_behs: list[int] = []
        seen_b: set[int] = set()
        for idx in idxs:
            b = int(behs_arr[idx])
            if b not in seen_b:
                seen_b.add(b)
                proto_vecs.append(zt_norm[idx])
                proto_behs.append(b)
        if len(proto_behs) < 2:
            continue
        p_mat = np.stack(proto_vecs, axis=0)
        p_behs = np.asarray(proto_behs)
        sims = zn_norm[idxs] @ p_mat.T
        order = np.argsort(-sims, axis=-1)
        for q_i, true_idx in enumerate(idxs):
            true_b = behs_arr[true_idx]
            ranked_behs = p_behs[order[q_i]]
            if ranked_behs[0] == true_b:
                top1_hits += 1
            if true_b in ranked_behs[:5]:
                top5_hits += 1
            ret_total += 1

    return {
        "n": len(rows),
        "val_token_acc": round(tok_hits / max(tok_tot, 1), 4),
        "val_sig_acc": round(sig_hits / max(len(rows), 1), 4),
        "mean_cosine_to_z_beh": round(cos_mean, 4),
        "mean_l2_to_z_beh": round(l2_mean, 4),
        "random_baseline_l2": round(rand_l2_mean, 4),
        "delta_l2_vs_random_pct": round(delta_l2_pct, 2),
        "within_category_retrieval_top1": round(top1_hits / max(ret_total, 1), 4),
        "within_category_retrieval_top5": round(top5_hits / max(ret_total, 1), 4),
    }


def emit_adapter_parity_fixture(
    model: LatentProjectorMLX,
    extractor: Qwen4Layer0Extractor,
    out_path: Path,
) -> None:
    prompts = [
        ("i32_core", "Add 9 to signed 32-bit integer x using 8 + 1 arithmetic."),
        ("typed_i64", "Sign-extend two i32 arguments to i64 and return their 64-bit sum."),
        ("typed_f32", "Compute the square x * x of an f32 floating-point number."),
        ("memory_i32", "Load two adjacent i32 words from linear memory at base+0 and base+4."),
        ("loop_i32", "Run a 4-iteration countdown loop subtracting 2 from x each step."),
        ("i32_core", "Multiply integer x by 2 and add 1."),
    ]
    samples = []
    with mx.stream(mx.cpu):
        for cat, text in prompts:
            h_vec = extractor.embed_prompt(text)
            z_whole, parts, sig_logits = model(mx.array(h_vec[None, :]), training=False)
            mx.eval(z_whole, parts, sig_logits)
            sl = [round(float(v), 7) for v in sig_logits[0].tolist()]
            pred_sid = int(max(range(len(sl)), key=lambda i: sl[i]))
            samples.append(
                {
                    "category": cat,
                    "prompt": text,
                    "source_layer": "0_token_embd",
                    "hidden_state": [round(float(v), 7) for v in h_vec.tolist()],
                    "predicted_sig_id": pred_sid,
                    "sig_logits": sl,
                    "z_whole": [round(float(v), 7) for v in z_whole[0].tolist()],
                    "parts": [[round(float(v), 7) for v in row] for row in parts[0].tolist()],
                }
            )
    doc = {
        "schema_version": 1,
        "arch": ADAPTER_ARCH,
        "source_model": "Qwen4-35B-A3B-NVFP4",
        "source_layer": "0_token_embd",
        "pooling": "mean_layer0_token_embd",
        "d_in": QWEN4_D_IN,
        "samples": samples,
    }
    serialized = json.dumps(doc, indent=2) + "\n"
    if ("/" + "Users/") in serialized or ("/" + "home/") in serialized:
        raise AssertionError("Detected absolute user path in parity fixture")
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(serialized, encoding="utf-8")


def _train_adapter_loop(
    *,
    train_corpus: dict[str, list[dict[str, Any]]],
    train_comp: dict[str, list[dict[str, Any]]],
    val_rows: list[dict[str, Any]],
    bench_rows: list[dict[str, Any]],
    extractor: Qwen4Layer0Extractor,
    enc: Any,
    dec: Any,
    epochs: int,
    batch_size: int,
    lr: float,
    save_path: Path | None,
    snapshot_epoch: int | None = None,
    refresh_prompts: bool = True,
    tag_name: str = "Qwen4Adapter",
) -> tuple[LatentProjectorMLX, dict[str, Any] | None, dict[str, Any]]:
    mx.random.seed(1701 if refresh_prompts else 9007)
    model = LatentProjectorMLX(
        d_in=QWEN4_D_IN,
        d_hid=ADAPTER_D_HID,
        z_dim=Z_DIM,
        max_sigs=MAX_TYPED_SIGS,
        num_parts=ADAPTER_NUM_PARTS,
    )
    mx.eval(model.parameters())

    n_per_cat = 1600
    steps_per_epoch = max(1, (n_per_cat * len(CATEGORIES)) // batch_size)
    total_steps = epochs * steps_per_epoch
    warmup_steps = max(1, min(steps_per_epoch * 2, total_steps // 10))
    lr_sched = optim.join_schedules(
        [
            optim.linear_schedule(lr * 0.05, lr, warmup_steps),
            optim.cosine_decay(lr, max(1, total_steps - warmup_steps), end=lr * 0.05),
        ],
        [warmup_steps],
    )
    opt = optim.AdamW(learning_rate=lr_sched, weight_decay=0.02)

    part_mask_row = mx.array([1.0, 1.0, 1.0, 1.0, 0.0, 0.0, 0.0, 0.0], dtype=mx.float32)[None, :]
    part_mask_fixed = mx.repeat(part_mask_row, batch_size, axis=0)
    rng = random.Random(1701 if refresh_prompts else 9007)

    def _compute_teacher(items: list[dict[str, Any]]) -> tuple[mx.array, mx.array]:
        feats = np.stack([x["feats"] for x in items], axis=0)
        mask = np.stack([x["mask"] for x in items], axis=0)
        sigs = np.asarray([x["sig_id"] for x in items], dtype=np.int32)
        z_t, parts_t = enc.encode_with_parts(mx.array(feats), mx.array(mask), mx.array(sigs))
        mx.eval(z_t, parts_t)
        return mx.stop_gradient(z_t), mx.stop_gradient(parts_t[:, :ADAPTER_NUM_PARTS, :])

    def loss_fn(
        m: LatentProjectorMLX,
        h_in: mx.array,
        z_tgt: mx.array,
        parts_tgt: mx.array,
        sig_ids: mx.array,
        beh_ids: mx.array,
        inp_toks: mx.array,
        tgt_toks: mx.array,
    ) -> mx.array:
        z_pred, parts_pred, sig_logits = m(h_in, training=True)
        l_mse = mx.mean((z_pred - z_tgt) ** 2)
        zn = z_pred / (mx.sqrt(mx.sum(z_pred * z_pred, axis=-1, keepdims=True)) + 1e-6)
        zt = z_tgt / (mx.sqrt(mx.sum(z_tgt * z_tgt, axis=-1, keepdims=True)) + 1e-6)
        l_cos = 1.0 - mx.mean(mx.sum(zn * zt, axis=-1))

        sim_mat = (zn @ zt.T) / 0.07
        pos_mask = (beh_ids[:, None] == beh_ids[None, :]).astype(mx.float32)
        l_nce_multi = _multi_pos_infonce(sim_mat, pos_mask)
        same_sig_mask = sig_ids[:, None] == sig_ids[None, :]
        masked_sim = mx.where(same_sig_mask, sim_mat, -1e9)
        l_nce_within = _multi_pos_infonce(masked_sim, pos_mask)

        l_parts_mse = mx.mean((parts_pred - parts_tgt) ** 2)
        pn = parts_pred / (mx.sqrt(mx.sum(parts_pred * parts_pred, axis=-1, keepdims=True)) + 1e-6)
        pt = parts_tgt / (mx.sqrt(mx.sum(parts_tgt * parts_tgt, axis=-1, keepdims=True)) + 1e-6)
        l_parts_cos = 1.0 - mx.mean(mx.sum(pn * pt, axis=-1))

        l_sig = mx.mean(nn.losses.cross_entropy(sig_logits, sig_ids))

        b_cur = h_in.shape[0]
        pmask = part_mask_fixed[:b_cur]
        parts_pad = mx.concatenate(
            [parts_pred, mx.zeros((b_cur, 8 - ADAPTER_NUM_PARTS, Z_DIM))], axis=1
        )
        logits = dec.forward_logits(z_pred, sig_ids, inp_toks, parts=parts_pad, part_mask=pmask)
        ce = nn.losses.cross_entropy(logits, tgt_toks, reduction="none")
        valid = (tgt_toks != TYPED_PAD_ID).astype(mx.float32)
        l_dec = mx.sum(ce * valid) / mx.maximum(mx.sum(valid), 1.0)

        return (
            0.35 * l_mse
            + 0.45 * l_cos
            + 0.35 * l_nce_multi
            + 0.65 * l_nce_within
            + 0.25 * l_parts_mse
            + 0.25 * l_parts_cos
            + 0.8 * l_sig
            + 0.9 * l_dec
        )

    val_and_grad = nn.value_and_grad(model, loss_fn)
    best_val = -1.0
    best_weights: list[tuple[str, mx.array]] | None = None
    snapshot_metrics: dict[str, Any] | None = None

    for epoch in range(1, epochs + 1):
        epoch_rows: list[dict[str, Any]] = []
        for cat in CATEGORIES:
            c_pool = train_comp[cat]
            r_pool = train_corpus[cat]
            n_comp_draw = min(int(n_per_cat * 0.35), len(c_pool) * 6) if c_pool else 0
            n_corp_draw = n_per_cat - n_comp_draw
            if n_comp_draw > 0:
                epoch_rows.extend(rng.choices(c_pool, k=n_comp_draw))
            if len(r_pool) >= n_corp_draw:
                epoch_rows.extend(rng.sample(r_pool, n_corp_draw))
            elif r_pool:
                epoch_rows.extend(rng.choices(r_pool, k=n_corp_draw))
        rng.shuffle(epoch_rows)

        tot_loss = 0.0
        n_batches = 0
        for s in range(0, len(epoch_rows), batch_size):
            batch = epoch_rows[s : s + batch_size]
            if len(batch) < 8:
                continue
            if refresh_prompts:
                prompts = [
                    x["prompt"]
                    if (epoch == 1 and rng.random() < 0.5)
                    else verbalize_program(
                        x["category"],
                        x["tok_names"],
                        x["param_types"],
                        x["result_type"],
                        x["has_memory"],
                        rng,
                        hint_name=x.get("hint_name"),
                    )
                    for x in batch
                ]
            else:
                prompts = [str(x["prompt"]) for x in batch]

            h_np = extractor.embed_batch(prompts)
            z_tgt, parts_tgt = _compute_teacher(batch)
            sigs = mx.array(np.asarray([x["sig_id"] for x in batch], dtype=np.int32))
            behs = mx.array(np.asarray([x["beh_id"] for x in batch], dtype=np.int32))
            max_len = max(len(x["ids"]) for x in batch)
            inp = np.full((len(batch), max_len), TYPED_PAD_ID, dtype=np.int32)
            tgt = np.full((len(batch), max_len), TYPED_PAD_ID, dtype=np.int32)
            for i, x in enumerate(batch):
                ids = x["ids"]
                inp[i, 0] = TYPED_BOS_ID
                if len(ids) > 1:
                    inp[i, 1 : len(ids)] = ids[:-1]
                tgt[i, : len(ids)] = ids

            loss, grads = val_and_grad(
                model,
                mx.array(h_np),
                z_tgt,
                parts_tgt,
                sigs,
                behs,
                mx.array(inp),
                mx.array(tgt),
            )
            grads, _ = optim.clip_grad_norm(grads, max_norm=1.0)
            opt.update(model, grads)
            mx.eval(model.parameters(), opt.state, loss)
            tot_loss += float(loss.item())
            n_batches += 1

        avg_loss = tot_loss / max(n_batches, 1)
        if not math.isfinite(avg_loss):
            raise RuntimeError(f"NaN/Inf loss at epoch {epoch}")

        if snapshot_epoch is not None and epoch == snapshot_epoch:
            m_val = evaluate_adapter_metrics(model, val_rows, extractor, enc, dec, part_mask_row)
            m_bench = (
                evaluate_adapter_metrics(model, bench_rows, extractor, enc, dec, part_mask_row)
                if bench_rows
                else {}
            )
            snapshot_metrics = {"val": m_val, "bench_zero_shot": m_bench}

        if epoch == 1 or epoch % 4 == 0 or epoch == epochs:
            m_val = evaluate_adapter_metrics(model, val_rows, extractor, enc, dec, part_mask_row)
            score = (
                m_val["val_token_acc"]
                + m_val["val_sig_acc"]
                + m_val["mean_cosine_to_z_beh"]
                + 0.5 * m_val["within_category_retrieval_top1"]
            )
            mark = ""
            if score > best_val:
                best_val = score
                flat = _flatten_params(model.parameters())
                mx.eval(*flat.values())
                best_weights = [(k, mx.array(v)) for k, v in flat.items()]
                mark = " [best]"
            print(
                f"[{tag_name}] ep {epoch:2d}/{epochs}: loss={avg_loss:.4f} "
                f"tok={m_val['val_token_acc']:.4f} sig={m_val['val_sig_acc']:.4f} "
                f"cos={m_val['mean_cosine_to_z_beh']:.4f} "
                f"ret@1={m_val['within_category_retrieval_top1']:.4f} "
                f"dL2={m_val['delta_l2_vs_random_pct']:.1f}%{mark}"
            )

    if best_weights is not None:
        model.load_weights(best_weights)
        mx.eval(model.parameters())
    if save_path is not None:
        save_qwen4_adapter_safetensors(model, save_path)
    final_val = evaluate_adapter_metrics(model, val_rows, extractor, enc, dec, part_mask_row)
    final_bench = (
        evaluate_adapter_metrics(model, bench_rows, extractor, enc, dec, part_mask_row)
        if bench_rows
        else {}
    )
    return model, snapshot_metrics, {"val": final_val, "bench_zero_shot": final_bench}


def evaluate_prompt_latent_bench(
    *,
    adapter_path: Path,
    extractor: Qwen4Layer0Extractor,
    binary: Path,
    suite_path: Path,
) -> dict[str, Any]:
    from eval_typed_v1 import _check_hidden_cases

    suite = json.loads(suite_path.read_text(encoding="utf-8"))
    zs_tasks = list(suite["zero_shot_tasks"])
    dis_tasks = list(suite["disambiguation_tasks"])

    def _run_arm(*, use_adapter: bool) -> dict[str, Any]:
        zs_valid = 0
        zs_hidden = 0
        zs_exact = 0
        dis_ok = 0
        with ManifoldClient(binary=binary) as mc:
            for t in zs_tasks:
                try:
                    if use_adapter:
                        h_vec = extractor.embed_prompt(str(t["prompt"])).tolist()
                        res = mc.synth(
                            hidden_state=h_vec,
                            adapter_weights=adapter_path,
                            param_types=t["param_types"],
                            result_type=t["result_type"],
                            locals=t["locals"] or None,
                            memory_pages=t["memory_pages"],
                        )
                    else:
                        res = mc.synth(
                            prompt=t["prompt"],
                            param_types=t["param_types"],
                            result_type=t["result_type"],
                            locals=t["locals"] or None,
                            memory_pages=t["memory_pages"],
                        )
                    mod = res.get("module")
                    if bool(res.get("ok")) and int(res.get("wasm_bytes", 0)) > 0 and mod:
                        zs_valid += 1
                        if _check_hidden_cases(mc, mod, t["hidden_cases"]):
                            zs_hidden += 1
                        if mod.get("func", {}).get("body") == t["ref_ir"]["func"]["body"]:
                            zs_exact += 1
                except ManifoldError:
                    pass

            for t in dis_tasks:
                try:
                    if use_adapter:
                        h_vec = extractor.embed_prompt(str(t["prompt"])).tolist()
                        res = mc.synth(
                            typed_cases=t["public_cases"],
                            hidden_state=h_vec,
                            adapter_weights=adapter_path,
                            param_types=t["param_types"],
                            result_type=t["result_type"],
                            locals=t["locals"] or None,
                            memory_pages=t["memory_pages"],
                            smc_particles=24,
                            pop_size=32,
                            max_iters=6,
                            seed=42,
                        )
                    else:
                        res = mc.synth(
                            typed_cases=t["public_cases"],
                            prompt=t["prompt"],
                            param_types=t["param_types"],
                            result_type=t["result_type"],
                            locals=t["locals"] or None,
                            memory_pages=t["memory_pages"],
                            smc_particles=24,
                            pop_size=32,
                            max_iters=6,
                            seed=42,
                        )
                    mod = res.get("module")
                    if (
                        res.get("ok")
                        and isinstance(mod, dict)
                        and _check_hidden_cases(mc, mod, t["hidden_cases"])
                    ):
                        dis_ok += 1
                except ManifoldError:
                    pass

        n_zs = max(len(zs_tasks), 1)
        n_dis = max(len(dis_tasks), 1)
        return {
            "zero_shot_total": len(zs_tasks),
            "zero_shot_valid_wasm": zs_valid,
            "zero_shot_hidden_solved": zs_hidden,
            "zero_shot_hidden_rate": round(zs_hidden / n_zs, 4),
            "zero_shot_exact_ir": zs_exact,
            "disambiguation_total": len(dis_tasks),
            "disambiguation_solved": dis_ok,
            "disambiguation_rate": round(dis_ok / n_dis, 4),
        }

    return {
        "qwen4_layer0_adapter": _run_arm(use_adapter=True),
        "nl_latent_bridge_v1": _run_arm(use_adapter=False),
    }


def main() -> None:
    default_corpus = (
        ROOT / "mlx" / "data" / "typed_corpus_v6"
        if (ROOT / "mlx" / "data" / "typed_corpus_v6").is_dir()
        else ROOT / "mlx" / "data" / "typed_corpus_v5"
    )
    parser = argparse.ArgumentParser(description="Train qwen4_latent_adapter_v1 on MLX.")
    parser.add_argument("--corpus-dir", type=Path, default=default_corpus)
    parser.add_argument("--qwen-model-dir", type=Path, default=None)
    parser.add_argument(
        "--enc", type=Path, default=ROOT / "models" / "typed_spec_encoder_v1.safetensors"
    )
    parser.add_argument(
        "--dec", type=Path, default=ROOT / "models" / "typed_decoder_v2.safetensors"
    )
    parser.add_argument(
        "--out", type=Path, default=ROOT / "models" / "qwen4_latent_adapter_v1.safetensors"
    )
    parser.add_argument(
        "--parity-out",
        type=Path,
        default=ROOT / "benchmarks" / "fixtures" / "qwen4_latent_adapter_parity.json",
    )
    parser.add_argument(
        "--results-out",
        type=Path,
        default=ROOT / "benchmarks" / "results" / "qwen4_adapter_v1_results.json",
    )
    parser.add_argument("--binary", type=Path, default=ROOT / "target" / "release" / "manifold")
    parser.add_argument("--epochs", type=int, default=20)
    parser.add_argument("--batch-size", type=int, default=128)
    parser.add_argument("--lr", type=float, default=6e-4)
    parser.add_argument("--max-per-cat", type=int, default=5000)
    parser.add_argument("--run-scrambled-control", action="store_true")
    parser.add_argument("--control-epochs", type=int, default=10)
    parser.add_argument("--eval-bench", action="store_true")
    parser.add_argument("--emit-parity-only", action="store_true")
    args = parser.parse_args()

    t0 = time.perf_counter()
    extractor = Qwen4Layer0Extractor(args.qwen_model_dir)
    try:
        if args.emit_parity_only:
            model = load_qwen4_adapter_model(args.out)
            emit_adapter_parity_fixture(model, extractor, args.parity_out)
            manifest = update_model_manifest(ROOT)
            print(f"Emitted adapter parity -> {args.parity_out}, manifest -> {manifest}")
            return

        enc, dec = load_typed_models(args.enc, args.dec)
        mx.eval(enc.parameters(), dec.parameters())

        corpus_by_cat, comp_by_cat, filtered = _load_training_pools(
            args.corpus_dir, max_corpus_per_cat=args.max_per_cat
        )
        print(
            f"Loaded adapter pools (filtered_bench_leaks={filtered}, "
            f"source_layer=0_token_embd d_in={extractor.d_model}): "
            f"corpus={ {c: len(corpus_by_cat[c]) for c in CATEGORIES} }"
        )

        train_corpus: dict[str, list[dict[str, Any]]] = {}
        train_comp: dict[str, list[dict[str, Any]]] = {}
        val_rows: list[dict[str, Any]] = []
        for c in CATEGORIES:
            cp_items = comp_by_cat[c]
            cr_items = corpus_by_cat[c]
            n_v_cp = max(4, len(cp_items) // 10) if len(cp_items) > 10 else 0
            n_v_cr = max(32, len(cr_items) // 25)
            val_rows.extend(cp_items[:n_v_cp])
            val_rows.extend(cr_items[:n_v_cr])
            train_comp[c] = cp_items[n_v_cp:]
            train_corpus[c] = cr_items[n_v_cr:]

        bench_rows = _rows_from_prompt_latent_bench(enc)
        snap_ep = args.control_epochs if args.run_scrambled_control else None
        best_model, real_matched, real_final = _train_adapter_loop(
            train_corpus=train_corpus,
            train_comp=train_comp,
            val_rows=val_rows,
            bench_rows=bench_rows,
            extractor=extractor,
            enc=enc,
            dec=dec,
            epochs=args.epochs,
            batch_size=args.batch_size,
            lr=args.lr,
            save_path=args.out,
            snapshot_epoch=snap_ep,
            refresh_prompts=True,
            tag_name="Qwen4Layer0Adapter",
        )

        scrambled_block: dict[str, Any] | None = None
        if args.run_scrambled_control:
            ctrl_rng = random.Random(4242)

            def _scramble_pool(
                pool: dict[str, list[dict[str, Any]]],
            ) -> dict[str, list[dict[str, Any]]]:
                out: dict[str, list[dict[str, Any]]] = {}
                for c, items in pool.items():
                    prompts_c = [it["prompt"] for it in items]
                    ctrl_rng.shuffle(prompts_c)
                    out[c] = [
                        {**it, "prompt": p_scr, "hint_name": None}
                        for it, p_scr in zip(items, prompts_c, strict=True)
                    ]
                return out

            _, _, scr_final = _train_adapter_loop(
                train_corpus=_scramble_pool(train_corpus),
                train_comp=_scramble_pool(train_comp),
                val_rows=val_rows,
                bench_rows=bench_rows,
                extractor=extractor,
                enc=enc,
                dec=dec,
                epochs=args.control_epochs,
                batch_size=args.batch_size,
                lr=args.lr,
                save_path=None,
                snapshot_epoch=None,
                refresh_prompts=False,
                tag_name="ScrambledCtrl",
            )
            scrambled_block = {
                "control_epochs": args.control_epochs,
                "real_matched_epochs": real_matched,
                "scrambled_control": scr_final,
            }

        emit_adapter_parity_fixture(best_model, extractor, args.parity_out)
        manifest = update_model_manifest(ROOT)

        bench_cmp: dict[str, Any] | None = None
        if args.eval_bench:
            suite_p = ROOT / "benchmarks" / "prompt_latent_bench_v1" / "suite.json"
            bench_cmp = evaluate_prompt_latent_bench(
                adapter_path=args.out,
                extractor=extractor,
                binary=args.binary,
                suite_path=suite_p,
            )

        report: dict[str, Any] = {
            "schema_version": 1,
            "name": "Qwen4_Layer0_LatentAdapter_v1",
            "arch": ADAPTER_ARCH,
            "source_model": "Qwen4-35B-A3B-NVFP4",
            "source_layer": "0_token_embd",
            "pooling": "mean_layer0_token_embd",
            "d_in": QWEN4_D_IN,
            "d_hid": ADAPTER_D_HID,
            "z_dim": Z_DIM,
            "epochs": args.epochs,
            "filtered_bench_leaks": filtered,
            "real_final": real_final,
        }
        if scrambled_block is not None:
            report["grounding_control"] = scrambled_block
        if bench_cmp is not None:
            report["prompt_latent_bench_v1"] = bench_cmp

        serialized = json.dumps(report, indent=2) + "\n"
        if ("/" + "Users/") in serialized or ("/" + "home/") in serialized:
            raise AssertionError("Detected absolute user path in adapter report")
        args.results_out.parent.mkdir(parents=True, exist_ok=True)
        args.results_out.write_text(serialized, encoding="utf-8")

        size_mb = args.out.stat().st_size / (1024 * 1024)
        print(
            f"Saved {args.out} ({size_mb:.2f} MB), parity -> {args.parity_out}, "
            f"manifest -> {manifest}, report -> {args.results_out} in {time.perf_counter() - t0:.1f}s"
        )
        if bench_cmp is not None:
            print(f"PromptLatentBench_v1 comparison: {bench_cmp}")
    finally:
        extractor.close()


if __name__ == "__main__":
    main()
