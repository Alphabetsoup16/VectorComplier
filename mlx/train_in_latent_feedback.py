#!/usr/bin/env python3
"""Train and benchmark true multi-turn in-latent refinement (`LatentFeedbackProjector`).

Turn 1 runs zero-shot `H_12 -> LatentResampler -> TypedLatentDecoder -> Wasm`.
When `n_public` verification probes run in Wasm, `(z_obs, z_spec, pass_rate)` are
projected via `LatentFeedbackProjectorMLX` (`4 x 896` soft tokens) and injected into
`H_8` right after the original prompt tokens (`0..L`), preserving prompt RoPE positions
while flowing through frozen `QwenMidLoraBlocks` -> `H_12^(2)` -> `LatentResampler`.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import random
import subprocess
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

from eval_typed_v1 import _check_hidden_cases, _scalar_matches  # noqa: E402
from model import _flatten_params, gelu_tanh  # noqa: E402
from quantize_f16 import quantize_file_hybrid_f16  # noqa: E402
from train_contextual_adapter import Qwen25CoderExtractor  # noqa: E402
from train_latent_bridge import _load_training_pools  # noqa: E402
from train_latent_channel import (  # noqa: E402
    RESAMPLER_MAX_SEQ_LEN,
    RESAMPLER_NUM_SLOTS,
    LatentResamplerMLX,
    QwenMidLoraBlocks,
    _check_generated_python,
    _generate_qwen_python,
    extract_mid_sequences,
)
from train_typed_v2 import (  # noqa: E402
    CAT_TO_SIG,
    TYPED_BOS_ID,
    _canonical_behavior_digest,
    encode_typed_pairs_v2_np,
    load_typed_models,
)
from vc_mlx import (  # noqa: E402
    Z_DIM,
    load_packed_sequence_cache,
    parallel_eval_tasks,
    save_packed_sequence_cache,
    save_safetensors,
    update_model_manifest,
    write_clean_json,
)
from vectorcompiler import LatentSession, ManifoldClient  # noqa: E402

FEEDBACK_PROJ_ARCH = "latent_feedback_proj_v1"
FEEDBACK_D_HID = 512
FEEDBACK_D_OUT = 896
FEEDBACK_NUM_TOKENS = 4


class LatentFeedbackProjectorMLX(nn.Module):
    """Exact MLX counterpart of `vc_bridge::LatentFeedbackProjector` (`latent_feedback_proj_v1`)."""

    def __init__(
        self,
        z_dim: int = Z_DIM,
        d_hid: int = FEEDBACK_D_HID,
        d_out: int = FEEDBACK_D_OUT,
        num_tokens: int = FEEDBACK_NUM_TOKENS,
    ) -> None:
        super().__init__()
        self.z_dim = z_dim
        self.d_hid = d_hid
        self.d_out = d_out
        self.num_tokens = num_tokens
        d_in = 3 * z_dim + 1
        self.ln_in = nn.LayerNorm(d_in, eps=1e-5)
        self.fc1 = nn.Linear(d_in, d_hid)
        self.fc2 = nn.Linear(d_hid, d_hid)
        self.fc_out = nn.Linear(d_hid, num_tokens * d_out)
        self.pos_emb = mx.random.normal((num_tokens, d_out)) * 0.02
        self.ln_out = nn.LayerNorm(d_out, eps=1e-5)

    def __call__(
        self,
        z_obs: mx.array,
        z_spec: mx.array,
        pass_rate: mx.array,
    ) -> mx.array:
        pr = pass_rate[:, None] if pass_rate.ndim == 1 else pass_rate
        x = mx.concatenate([z_obs, z_spec, z_spec - z_obs, pr], axis=-1)
        h = gelu_tanh(self.fc1(self.ln_in(x)))
        h = gelu_tanh(self.fc2(h))
        flat = self.fc_out(h).reshape(x.shape[0], self.num_tokens, self.d_out)
        return self.ln_out(flat + self.pos_emb[None, :, :])


class _DualEvalClient:
    """Paired binary `LatentSession` + `ManifoldClient` per worker thread."""

    def __init__(self, binary: Path) -> None:
        self._latent = LatentSession(binary=binary)
        self._mcp = ManifoldClient(binary=binary)

    def __enter__(self) -> _DualEvalClient:
        self._latent.__enter__()
        self._mcp.__enter__()
        return self

    def __exit__(self, *exc: object) -> None:
        self._mcp.__exit__(*exc)
        self._latent.__exit__(*exc)


def _fallback_zero_scalar(rtype: str) -> dict[str, Any]:
    return {"type": rtype, "value": 0.0 if rtype == "f32" else 0}


def _evaluate_turn1_feedback(
    client: _DualEvalClient,
    *,
    h12_f16: np.ndarray,
    resampler_path: Path,
    param_types: list[str],
    result_type: str,
    pub_cases: list[dict[str, Any]],
    locs: list[str] | None,
    memory_pages: int | None,
    effort: str = "fast",
) -> tuple[bool, dict[str, Any] | None, float, np.ndarray, np.ndarray]:
    """Run Turn-1 0-shot Wasm synthesis and encode `(pass_rate, obs_feats, obs_mask, spec_feats, spec_mask)`."""
    try:
        res = client._latent.synth(
            h12_f16,
            dtype="f16",
            adapter_weights=str(resampler_path),
            param_types=param_types,
            result_type=result_type,
            locals=locs if locs else None,
            memory_pages=memory_pages,
            effort=effort,
            budget_ms=2000,
        ).get("result")
    except Exception:
        res = {}
    mod = res.get("module") if isinstance(res, dict) else None
    valid = isinstance(mod, dict)

    obs_cases: list[dict[str, Any]] = []
    hits = 0
    for hc in pub_cases:
        if valid:
            assert isinstance(mod, dict)
            try:
                run_out = client._mcp.run(
                    ir=mod,
                    typed_args=hc["args"],
                    memory_hex=hc.get("memory_hex"),
                    fuel=100_000,
                )
            except Exception:
                run_out = {}
            got = run_out.get("result_scalar") if run_out.get("ok") else None
        else:
            got = None
        if isinstance(got, dict) and _scalar_matches(got, hc["expect"]):
            hits += 1
        expect_obs = (
            got
            if isinstance(got, dict)
            and got.get("type") in ("i32", "i64", "f32")
            and got.get("value") is not None
            else _fallback_zero_scalar(result_type)
        )
        obs_case: dict[str, Any] = {"args": hc["args"], "expect": expect_obs}
        if hc.get("memory_hex"):
            obs_case["memory_hex"] = hc["memory_hex"]
        obs_cases.append(obs_case)

    has_mem = memory_pages is not None or any(bool(c.get("memory_hex")) for c in pub_cases)
    has_locs = bool(locs)
    obs_feats, obs_mask = encode_typed_pairs_v2_np(
        len(param_types), result_type, obs_cases, has_memory=has_mem, has_locals=has_locs
    )
    spec_feats, spec_mask = encode_typed_pairs_v2_np(
        len(param_types), result_type, pub_cases, has_memory=has_mem, has_locals=has_locs
    )
    pass_rate = float(hits) / float(max(len(pub_cases), 1))
    return (
        valid,
        mod if isinstance(mod, dict) else None,
        pass_rate,
        np.stack([obs_feats, spec_feats], axis=0),
        np.stack([obs_mask, spec_mask], axis=0),
    )


def _encode_obs_spec_batch(
    enc: Any,
    pair_feats: np.ndarray,
    pair_masks: np.ndarray,
    sig_ids: np.ndarray,
    *,
    batch_size: int = 256,
) -> tuple[np.ndarray, np.ndarray]:
    """Encode `(N, 2, 8, 56)` observed/spec case arrays -> `(z_obs_f16, z_spec_f16)`."""
    n = len(sig_ids)
    if n == 0:
        return (
            np.zeros((0, Z_DIM), dtype=np.float16),
            np.zeros((0, Z_DIM), dtype=np.float16),
        )
    obs_out: list[np.ndarray] = []
    spec_out: list[np.ndarray] = []
    for s in range(0, n, batch_size):
        e = min(n, s + batch_size)
        sigs_mx = mx.array(sig_ids[s:e], dtype=mx.int32)
        z_o, _ = enc.encode_with_parts(
            mx.array(pair_feats[s:e, 0]), mx.array(pair_masks[s:e, 0]), sigs_mx
        )
        z_s, _ = enc.encode_with_parts(
            mx.array(pair_feats[s:e, 1]), mx.array(pair_masks[s:e, 1]), sigs_mx
        )
        mx.eval(z_o, z_s)
        obs_out.append(np.array(z_o.astype(mx.float16)))
        spec_out.append(np.array(z_s.astype(mx.float16)))
    return np.concatenate(obs_out, axis=0), np.concatenate(spec_out, axis=0)


def _load_cases_index(
    corpus_dir: Path,
) -> dict[tuple[int, str], tuple[list[dict[str, Any]], list[str], int | None]]:
    idx: dict[tuple[int, str], tuple[list[dict[str, Any]], list[str], int | None]] = {}
    for sp in sorted(corpus_dir.glob("typed_shard_*.jsonl")):
        with sp.open("r", encoding="utf-8") as fh:
            for line in fh:
                r = json.loads(line)
                cat = str(r.get("category", ""))
                if cat not in CAT_TO_SIG:
                    continue
                cases = list(r.get("cases") or [])
                if not cases:
                    continue
                sid = CAT_TO_SIG[cat]
                dig = _canonical_behavior_digest(sid, cases)
                key = (sid, dig)
                if key not in idx:
                    locs = list(r.get("locals") or [])
                    mp = r.get("memory_pages")
                    idx[key] = (cases, locs, int(mp) if mp is not None else None)
    return idx


def _load_or_extract_sequences(
    ext: Qwen25CoderExtractor,
    model_dir: Path,
    cache_dir: Path,
    prompts: list[str],
    *,
    layer_start: int | None = None,
    layer_end: int | None = None,
) -> tuple[dict[str, np.ndarray], dict[str, np.ndarray]]:
    """Reuse any cached `fb_seq_*.npz` in `cache_dir` before falling back to Qwen extraction."""
    existing_h8: dict[str, np.ndarray] = {}
    existing_h12: dict[str, np.ndarray] = {}
    l_end = layer_end if layer_end is not None else (ext.n_layers // 2)
    l_start = layer_start if layer_start is not None else max(0, l_end - 4)
    # Match exact cache file when all_prompts matches
    prompt_sig = hashlib.sha256(
        (f"{model_dir.name}:{len(prompts)}\n" + "\n".join(prompts)).encode("utf-8")
    ).hexdigest()[:16]
    fb_cache_st = cache_dir / f"fb_seq_{prompt_sig}_l{l_start}_{l_end}_d{ext.d_model}.safetensors"
    fb_cache = cache_dir / f"fb_seq_{prompt_sig}_l{l_start}_{l_end}_d{ext.d_model}.npz"
    if fb_cache_st.is_file():
        loaded_fb = load_packed_sequence_cache(fb_cache_st, ("h8", "h12"))
        return dict(zip(prompts, loaded_fb["h8"], strict=True)), dict(
            zip(prompts, loaded_fb["h12"], strict=True)
        )
    if fb_cache.is_file():
        with np.load(fb_cache) as data:
            for i, p in enumerate(prompts):
                existing_h8[p] = data[f"h8_{i}"]
                existing_h12[p] = data[f"h12_{i}"]
        return existing_h8, existing_h12

    h8_list, h12_list = extract_mid_sequences(
        ext, prompts, batch_size=32, layer_start=l_start, layer_end=l_end
    )
    save_packed_sequence_cache(fb_cache_st, {"h8": h8_list, "h12": h12_list})
    return dict(zip(prompts, h8_list, strict=True)), dict(zip(prompts, h12_list, strict=True))


def _apply_lora_single(
    lora: QwenMidLoraBlocks,
    ext: Qwen25CoderExtractor,
    h8: np.ndarray,
) -> np.ndarray:
    out = lora(mx.array(h8[None, :, :], dtype=mx.float32), None, ext)[0].astype(mx.float16)
    mx.eval(out)
    return np.array(out, copy=False)


def _forward_lora_injected_h12(
    lora: QwenMidLoraBlocks,
    ext: Qwen25CoderExtractor,
    h8_arr: np.ndarray,
    soft_tokens: mx.array,
) -> np.ndarray:
    """Append `4` soft tokens immediately after valid `H_8[:60]` tokens & run frozen LoRA layers."""
    ln = min(int(h8_arr.shape[0]), RESAMPLER_MAX_SEQ_LEN - FEEDBACK_NUM_TOKENS)
    h8_trunc = mx.array(h8_arr[:ln][None, :, :], dtype=mx.float32)
    h_aug = mx.concatenate([h8_trunc, soft_tokens[None, :, :]], axis=1)
    h12_out = lora(h_aug, None, ext)[0].astype(mx.float16)
    mx.eval(h12_out)
    return np.array(h12_out, copy=False)


def _pack_h10_injection_batch(
    seqs: list[np.ndarray],
    *,
    max_enc_len: int = RESAMPLER_MAX_SEQ_LEN,
    num_soft: int = FEEDBACK_NUM_TOKENS,
) -> tuple[mx.array, mx.array, mx.array]:
    """Pack variable-length `H_start` arrays into `(h_pad, kv_mask, lengths)` for vectorized injection."""
    bsz = len(seqs)
    max_keep = max_enc_len - num_soft
    raw_lens = [min(int(s.shape[0]), max_keep) for s in seqs]
    max_raw = max(ln + num_soft for ln in raw_lens)
    max_t = 32 if max_raw <= 32 else max_enc_len
    d_in = int(seqs[0].shape[1])

    h_pad = np.zeros((bsz, max_t, d_in), dtype=np.float32)
    kv_mask = np.zeros((bsz, max_t), dtype=np.float32)
    for i, (s, ln) in enumerate(zip(seqs, raw_lens, strict=True)):
        h_pad[i, :ln, :] = s[:ln]
        kv_mask[i, : ln + num_soft] = 1.0
    return (
        mx.array(h_pad, dtype=mx.float32),
        mx.array(kv_mask, dtype=mx.float32),
        mx.array(raw_lens, dtype=mx.int32),
    )


def _inject_h8_batch_vec(
    h_pad: mx.array,
    lengths: mx.array,
    soft_tokens: mx.array,
) -> mx.array:
    """Vectorized MLX injection of `[B, K, D]` soft tokens at `lengths[i]` (compile-friendly)."""
    max_t = int(h_pad.shape[1])
    k = int(soft_tokens.shape[1])
    pos = mx.arange(max_t, dtype=mx.int32)[None, :] - lengths[:, None]
    in_soft = (pos >= 0) & (pos < k)
    soft_idx = mx.clip(pos, 0, k - 1)
    gathered = mx.take_along_axis(soft_tokens, soft_idx[:, :, None], axis=1)
    return mx.where(in_soft[:, :, None], gathered, h_pad)


def _inject_h8_batch(
    seqs: list[np.ndarray],
    soft_tokens: mx.array,
) -> tuple[mx.array, mx.array]:
    """Insert `[B, 4, 896]` right after each sequence's valid tokens `0..L_i`, preserving RoPE."""
    bsz = len(seqs)
    max_raw = max(
        min(int(s.shape[0]), RESAMPLER_MAX_SEQ_LEN - FEEDBACK_NUM_TOKENS) + FEEDBACK_NUM_TOKENS
        for s in seqs
    )
    max_t = 32 if max_raw <= 32 else RESAMPLER_MAX_SEQ_LEN
    d_in = int(soft_tokens.shape[-1])
    pad_tail = mx.zeros((max_t, d_in), dtype=mx.float32)

    rows_h: list[mx.array] = []
    rows_m = np.zeros((bsz, max_t), dtype=np.float32)
    for i, s in enumerate(seqs):
        ln = min(int(s.shape[0]), RESAMPLER_MAX_SEQ_LEN - FEEDBACK_NUM_TOKENS)
        h_pref = mx.array(s[:ln], dtype=mx.float32)
        end_pos = ln + FEEDBACK_NUM_TOKENS
        rem = max_t - end_pos
        pieces = [h_pref, soft_tokens[i]]
        if rem > 0:
            pieces.append(pad_tail[:rem])
        rows_h.append(mx.concatenate(pieces, axis=0))
        rows_m[i, :end_pos] = 1.0
    return mx.stack(rows_h, axis=0), mx.array(rows_m, dtype=mx.float32)


def _eval_feedback_val(
    fb_proj: LatentFeedbackProjectorMLX,
    lora: QwenMidLoraBlocks,
    ext: Qwen25CoderExtractor,
    resampler: LatentResamplerMLX,
    dec: Any,
    rows: list[dict[str, Any]],
    h8_map: dict[str, np.ndarray],
    batch_size: int = 32,
) -> dict[str, float]:
    tok_hits = 0
    tok_tot = 0
    sig_hits = 0
    cos_vals: list[float] = []
    for s in range(0, len(rows), batch_size):
        sub = rows[s : s + batch_size]
        bsz = len(sub)
        z_obs = mx.array(np.stack([r["z_obs"] for r in sub]), dtype=mx.float32)
        z_spec = mx.array(np.stack([r["z_spec"] for r in sub]), dtype=mx.float32)
        pr = mx.array([r["pass_rate"] for r in sub], dtype=mx.float32)
        soft = fb_proj(z_obs, z_spec, pr)
        h_in, kv_mask = _inject_h8_batch([h8_map[r["prompt"]] for r in sub], soft)
        h12 = lora(h_in, kv_mask, ext)
        z_pred, parts_pred, sig_logits = resampler(h12, kv_mask=kv_mask)

        sigs_np = np.asarray([r["sig_id"] for r in sub], dtype=np.int32)
        sigs_mx = mx.array(sigs_np)
        raw_len = max(len(r["ids"]) for r in sub)
        inp = np.zeros((bsz, raw_len), dtype=np.int32)
        tgt = np.zeros((bsz, raw_len), dtype=np.int32)
        for i, r in enumerate(sub):
            ids = r["ids"]
            inp[i, 0] = TYPED_BOS_ID
            if len(ids) > 1:
                inp[i, 1 : len(ids)] = ids[:-1]
            tgt[i, : len(ids)] = ids
        pmask = mx.ones((bsz, RESAMPLER_NUM_SLOTS), dtype=mx.float32)
        logits = dec.forward_logits(
            z_pred, sigs_mx, mx.array(inp), parts=parts_pred, part_mask=pmask
        )
        mx.eval(logits, z_pred, sig_logits)

        preds = np.argmax(np.array(logits), axis=-1)
        valid = tgt != 0
        tok_hits += int(np.sum((preds == tgt) & valid))
        tok_tot += int(np.sum(valid))
        sig_hits += int(np.sum(np.argmax(np.array(sig_logits), axis=-1) == sigs_np))

        zp = np.array(z_pred.astype(mx.float32))
        zt = np.stack([r["z_tgt"] for r in sub], axis=0).astype(np.float32)
        zn = zp / (np.linalg.norm(zp, axis=-1, keepdims=True) + 1e-6)
        ztn = zt / (np.linalg.norm(zt, axis=-1, keepdims=True) + 1e-6)
        cos_vals.extend(np.sum(zn * ztn, axis=-1).tolist())

    return {
        "val_token_acc": round(tok_hits / max(tok_tot, 1), 4),
        "val_sig_acc": round(sig_hits / max(len(rows), 1), 4),
        "val_cos": round(float(np.mean(cos_vals)) if cos_vals else 0.0, 4),
    }


def _save_feedback_projector(
    proj: LatentFeedbackProjectorMLX,
    path: Path,
    *,
    source_model: str = "Qwen2.5-Coder-0.5B-Instruct-4bit",
) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    meta = {
        "arch": FEEDBACK_PROJ_ARCH,
        "z_dim": str(proj.z_dim),
        "d_hid": str(proj.d_hid),
        "d_out": str(proj.d_out),
        "num_tokens": str(proj.num_tokens),
        "source_model": source_model,
    }
    save_safetensors(_flatten_params(proj.parameters()), path, metadata=meta, dtype="f32")
    quantize_file_hybrid_f16(path)


def _emit_parity_fixture(
    ckpt_path: Path,
    rng: random.Random,
    samples_in: list[dict[str, Any]],
    out_path: Path,
    *,
    d_out: int = FEEDBACK_D_OUT,
    source_model: str = "Qwen2.5-Coder-0.5B-Instruct-4bit",
) -> None:
    # CPU evaluation against exact disk F16 weights guarantees bit-for-bit parity with Rust.
    proj = LatentFeedbackProjectorMLX(d_out=d_out)
    raw_w = mx.load(str(ckpt_path))
    proj.load_weights([(k, v.astype(mx.float32)) for k, v in raw_w.items()])
    mx.eval(proj.parameters())

    picked = samples_in[:5] if len(samples_in) >= 5 else samples_in
    rows_out: list[dict[str, Any]] = []
    with mx.stream(mx.cpu):
        for idx, item in enumerate(picked):
            zo = np.asarray(item["z_obs"], dtype=np.float32)
            zs = np.asarray(item["z_spec"], dtype=np.float32)
            pr = float(item["pass_rate"])
            toks = proj(mx.array(zo[None, :]), mx.array(zs[None, :]), mx.array([pr]))[0]
            mx.eval(toks)
            rows_out.append(
                {
                    "label": f"{item.get('category', 'sample')}_{idx}_rng{rng.randint(10, 99)}",
                    "pass_rate": round(pr, 6),
                    "z_obs": [round(float(v), 6) for v in zo],
                    "z_spec": [round(float(v), 6) for v in zs],
                    "soft_tokens": [[round(float(v), 6) for v in row] for row in toks.tolist()],
                }
            )
    write_clean_json(
        out_path,
        {
            "schema_version": 1,
            "arch": FEEDBACK_PROJ_ARCH,
            "source_model": source_model,
            "z_dim": Z_DIM,
            "d_out": int(d_out),
            "num_tokens": FEEDBACK_NUM_TOKENS,
            "samples": rows_out,
        },
    )


def _format_failure_trace_python(
    code: str,
    pub_cases: list[dict[str, Any]],
) -> str:
    """Execute generated Python on `pub_cases` and format concise failure trace for Turn-2 retry."""
    script = (
        "import json, sys\n"
        "payload = json.loads(sys.stdin.read())\n"
        "ns = {}\n"
        "try:\n"
        "    exec(compile(payload['code'], '<qwen>', 'exec'), ns, ns)\n"
        "except Exception as exc:\n"
        "    print(json.dumps({'error': f'{type(exc).__name__}: {exc}'}))\n"
        "    sys.exit(0)\n"
        "fn = ns.get('run')\n"
        "if not callable(fn):\n"
        "    print(json.dumps({'error': 'missing `def run`'}))\n"
        "    sys.exit(0)\n"
        "def to_val(d):\n"
        "    t, v = (d['type'], d['value']) if 'type' in d else next(iter(d.items()))\n"
        "    return float(v) if t == 'f32' else int(v)\n"
        "lines = []\n"
        "for c in payload['cases']:\n"
        "    args = [to_val(a) for a in c['args']]\n"
        "    exp_v = to_val(c['expect'])\n"
        "    try:\n"
        "        got = fn(*args)\n"
        "        lines.append(f'run{tuple(args)} -> {got!r} (expected {exp_v!r})')\n"
        "    except Exception as exc:\n"
        "        lines.append(f'run{tuple(args)} raised {type(exc).__name__}: {exc} (expected {exp_v!r})')\n"
        "print(json.dumps({'trace': '; '.join(lines)}))\n"
    )
    try:
        proc = subprocess.run(
            [sys.executable, "-c", script],
            input=json.dumps({"code": code, "cases": pub_cases}),
            capture_output=True,
            text=True,
            timeout=2.0,
            check=False,
        )
        info = json.loads(proc.stdout.strip() or "{}")
        return str(info.get("trace") or info.get("error") or "execution failed")
    except Exception:
        return "execution timed out or failed"


def _eval_qwen_python_2turn(
    ext: Qwen25CoderExtractor,
    tasks: list[dict[str, Any]],
    n_public: int,
) -> dict[str, Any]:
    if hasattr(ext, "ensure_full_weights"):
        ext.ensure_full_weights()
    t1_ok = 0
    t2_ok = 0
    total_toks: list[int] = []
    latencies: list[float] = []
    for t in tasks:
        prompt = str(t["prompt"])
        ptypes = list(t["param_types"])
        rtype = str(t["result_type"])
        code1, toks1, ms1 = _generate_qwen_python(ext, prompt, ptypes, rtype, max_new_tokens=96)
        _, ok1 = _check_generated_python(code1, t)
        if ok1:
            t1_ok += 1
            t2_ok += 1
            total_toks.append(toks1)
            latencies.append(ms1)
            continue

        pub_cases = list(t["hidden_cases"])[:n_public]
        trace = _format_failure_trace_python(code1, pub_cases)
        retry_prompt = (
            f"{prompt}\nPrevious attempt failed test cases: {trace}\n"
            f"Previous code:\n{code1.strip()}\nFix the bug."
        )
        code2, toks2, ms2 = _generate_qwen_python(
            ext, retry_prompt, ptypes, rtype, max_new_tokens=96
        )
        _, ok2 = _check_generated_python(code2, t)
        if ok2:
            t2_ok += 1
        total_toks.append(toks1 + toks2)
        latencies.append(ms1 + ms2)

    return {
        "mode": f"qwen25_python_2turn_n{n_public}",
        "tasks": len(tasks),
        "turn1_solved": t1_ok,
        "turn2_solved": t2_ok,
        "turn2_rate": round(t2_ok / max(len(tasks), 1), 4),
        "mean_total_code_tokens": round(float(np.mean(total_toks)) if total_toks else 0.0, 2),
        "median_ms": round(float(np.median(latencies)) if latencies else 0.0, 2),
    }


def _benchmark_in_latent_multiturn(
    *,
    binary: Path,
    resampler_path: Path,
    enc: Any,
    ext: Qwen25CoderExtractor,
    lora: QwenMidLoraBlocks,
    fb_proj: LatentFeedbackProjectorMLX,
    plb_suite: dict[str, Any],
    h8_map: dict[str, np.ndarray],
    workers: int,
) -> dict[str, Any]:
    zs_tasks = list(plb_suite["zero_shot_tasks"])
    h12_map = {
        str(t["prompt"]): _apply_lora_single(lora, ext, h8_map[str(t["prompt"])]) for t in zs_tasks
    }

    # Turn-1 Zero-Shot across all 40 tasks once.
    def _run_t1(
        client: _DualEvalClient, _idx: int, t: dict[str, Any]
    ) -> tuple[bool, bool, np.ndarray]:
        p = str(t["prompt"])
        all_cases = list(t["hidden_cases"])
        valid, mod, _, _, _ = _evaluate_turn1_feedback(
            client,
            h12_f16=h12_map[p],
            resampler_path=resampler_path,
            param_types=list(t["param_types"]),
            result_type=str(t["result_type"]),
            pub_cases=all_cases[:4],
            locs=list(t["locals"]) if t.get("locals") else None,
            memory_pages=t.get("memory_pages"),
            effort="thorough",
        )
        ok = valid and mod is not None and _check_hidden_cases(client._mcp, mod, all_cases)
        return valid, ok, h12_map[p]

    t1_out = parallel_eval_tasks(
        zs_tasks, _run_t1, client_factory=lambda: _DualEvalClient(binary), max_workers=workers
    )
    t1_flags = [ok for _, ok, _ in t1_out]
    t1_solved = sum(1 for x in t1_flags if x)

    def _run_probe_round(n_pub: int) -> dict[str, Any]:
        def _collect_t1_probe(
            client: _DualEvalClient, _idx: int, t: dict[str, Any]
        ) -> tuple[bool, float, np.ndarray, np.ndarray, float]:
            p = str(t["prompt"])
            t0 = time.perf_counter()
            valid, mod, pr, pfeats, pmasks = _evaluate_turn1_feedback(
                client,
                h12_f16=h12_map[p],
                resampler_path=resampler_path,
                param_types=list(t["param_types"]),
                result_type=str(t["result_type"]),
                pub_cases=list(t["hidden_cases"])[:n_pub],
                locs=list(t["locals"]) if t.get("locals") else None,
                memory_pages=t.get("memory_pages"),
                effort="thorough",
            )
            dt = (time.perf_counter() - t0) * 1000.0
            return (
                valid
                and mod is not None
                and _check_hidden_cases(client._mcp, mod, list(t["hidden_cases"])),
                pr,
                pfeats,
                pmasks,
                dt,
            )

        probe_raw = parallel_eval_tasks(
            zs_tasks,
            _collect_t1_probe,
            client_factory=lambda: _DualEvalClient(binary),
            max_workers=workers,
        )
        sigs_np = np.asarray([CAT_TO_SIG[str(t["category"])] for t in zs_tasks], dtype=np.int32)
        p_feats = np.stack([r[2] for r in probe_raw], axis=0)
        p_masks = np.stack([r[3] for r in probe_raw], axis=0)
        z_obs_all, z_spec_all = _encode_obs_spec_batch(enc, p_feats, p_masks, sigs_np)

        # Inject feedback soft tokens into H_8 -> H_12^(2) on main Metal thread.
        h12_t2_list: list[np.ndarray] = []
        proj_ms_list: list[float] = []
        for idx, t in enumerate(zs_tasks):
            t0 = time.perf_counter()
            soft = fb_proj(
                mx.array(z_obs_all[idx : idx + 1].astype(np.float32)),
                mx.array(z_spec_all[idx : idx + 1].astype(np.float32)),
                mx.array([probe_raw[idx][1]], dtype=mx.float32),
            )[0]
            h12_t2 = _forward_lora_injected_h12(lora, ext, h8_map[str(t["prompt"])], soft)
            proj_ms_list.append((time.perf_counter() - t0) * 1000.0)
            h12_t2_list.append(h12_t2)

        def _eval_t2_pure(
            client: _DualEvalClient, idx: int, t: dict[str, Any]
        ) -> tuple[bool, float]:
            t0 = time.perf_counter()
            try:
                res = client._latent.synth(
                    h12_t2_list[idx],
                    dtype="f16",
                    adapter_weights=str(resampler_path),
                    param_types=list(t["param_types"]),
                    result_type=str(t["result_type"]),
                    locals=list(t["locals"]) if t.get("locals") else None,
                    memory_pages=t.get("memory_pages"),
                    effort="thorough",
                    budget_ms=2000,
                ).get("result")
            except Exception:
                res = {}
            dt = (time.perf_counter() - t0) * 1000.0
            mod = res.get("module") if isinstance(res, dict) else None
            ok = isinstance(mod, dict) and _check_hidden_cases(
                client._mcp, mod, list(t["hidden_cases"])
            )
            return ok, dt

        def _eval_t2_closed(
            client: _DualEvalClient, idx: int, t: dict[str, Any]
        ) -> tuple[bool, bool, float]:
            pub_cases = list(t["hidden_cases"])[:n_pub]
            hid_cases = list(t["hidden_cases"])[n_pub:]
            t0 = time.perf_counter()
            try:
                res = client._latent.synth(
                    h12_t2_list[idx],
                    dtype="f16",
                    adapter_weights=str(resampler_path),
                    typed_cases=pub_cases,
                    param_types=list(t["param_types"]),
                    result_type=str(t["result_type"]),
                    locals=list(t["locals"]) if t.get("locals") else None,
                    memory_pages=t.get("memory_pages"),
                    effort="thorough",
                    smc_particles=24,
                    pop_size=32,
                    max_iters=6,
                    seed=42,
                    budget_ms=2000,
                ).get("result")
            except Exception:
                res = {}
            dt = (time.perf_counter() - t0) * 1000.0
            mod = res.get("module") if isinstance(res, dict) else None
            if not isinstance(mod, dict):
                return False, False, dt
            ok_held = _check_hidden_cases(client._mcp, mod, hid_cases)
            ok_all = _check_hidden_cases(client._mcp, mod, list(t["hidden_cases"]))
            return ok_held, ok_all, dt

        pure_out = parallel_eval_tasks(
            zs_tasks,
            _eval_t2_pure,
            client_factory=lambda: _DualEvalClient(binary),
            max_workers=workers,
        )
        closed_out = parallel_eval_tasks(
            zs_tasks,
            _eval_t2_closed,
            client_factory=lambda: _DualEvalClient(binary),
            max_workers=workers,
        )

        pure_flags = [ok for ok, _ in pure_out]
        fixed_pure = sum(1 for a, b in zip(t1_flags, pure_flags, strict=True) if not a and b)
        regressed_pure = sum(1 for a, b in zip(t1_flags, pure_flags, strict=True) if a and not b)
        kept_pure = sum(1 for a, b in zip(t1_flags, pure_flags, strict=True) if a and b)
        text_retry = _eval_qwen_python_2turn(ext, zs_tasks, n_pub)
        return {
            "public_probes": n_pub,
            "turn1_zero_shot_solved": t1_solved,
            "turn2_pure_neural": {
                "solved_all_hidden": sum(1 for x in pure_flags if x),
                "fixed_vs_turn1": fixed_pure,
                "regressed_vs_turn1": regressed_pure,
                "kept_vs_turn1": kept_pure,
                "code_tokens_emitted": 0,
                "median_turn2_ms": round(
                    float(
                        np.median(
                            [dt + pms for (_, dt), pms in zip(pure_out, proj_ms_list, strict=True)]
                        )
                    ),
                    2,
                ),
            },
            "turn2_closed_loop": {
                "solved_heldout": sum(1 for h, _, _ in closed_out if h),
                "solved_all_hidden": sum(1 for _, a, _ in closed_out if a),
                "code_tokens_emitted": 0,
                "median_turn2_ms": round(
                    float(
                        np.median(
                            [
                                dt + pms
                                for (_, _, dt), pms in zip(closed_out, proj_ms_list, strict=True)
                            ]
                        )
                    ),
                    2,
                ),
            },
            "qwen25_python_2turn": text_retry,
        }

    results_by_probe: dict[str, Any] = {
        f"probes_{n_pub}": _run_probe_round(n_pub) for n_pub in (2, 4)
    }
    return {
        "tasks": len(zs_tasks),
        "turn1_zero_shot_solved": t1_solved,
        **results_by_probe,
    }


def main() -> None:
    default_qwen = Path("/tmp/vc-cache/qwen25-coder")
    parser = argparse.ArgumentParser(
        description="Train & benchmark LatentFeedbackProjector for multi-turn in-latent refinement"
    )
    parser.add_argument("--model-dir", type=Path, default=default_qwen)
    parser.add_argument("--model-name", type=str, default="Qwen2.5-Coder-0.5B-Instruct-4bit")
    parser.add_argument("--binary", type=Path, default=ROOT / "target" / "release" / "manifold")
    parser.add_argument(
        "--corpus-dir", type=Path, default=ROOT / "mlx" / "data" / "typed_corpus_v5"
    )
    parser.add_argument("--cache-dir", type=Path, default=Path("/tmp/vc-cache"))
    parser.add_argument(
        "--resampler", type=Path, default=ROOT / "models" / "latent_resampler_v1.safetensors"
    )
    parser.add_argument(
        "--lora", type=Path, default=ROOT / "models" / "qwen25_latent_lora_v1.safetensors"
    )
    parser.add_argument("--mine-train", type=int, default=1600)
    parser.add_argument("--mine-val", type=int, default=250)
    parser.add_argument("--epochs", type=int, default=25)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--lr", type=float, default=1.0e-3)
    parser.add_argument("--workers", type=int, default=6)
    parser.add_argument(
        "--out-model",
        type=Path,
        default=ROOT / "models" / "latent_feedback_proj_v1.safetensors",
    )
    parser.add_argument(
        "--out-fixture",
        type=Path,
        default=ROOT / "benchmarks" / "fixtures" / "latent_feedback_proj_parity_v1.json",
    )
    parser.add_argument(
        "--out-report",
        type=Path,
        default=ROOT / "benchmarks" / "results" / "in_latent_multiturn_v1_results.json",
    )
    args = parser.parse_args()

    t_start = time.perf_counter()
    print(f"Loading 4-bit Qwen2.5-Coder extractor from {args.model_dir} ({args.model_name})...")
    ext = Qwen25CoderExtractor(args.model_dir)
    d_in = int(ext.d_model)
    layer_end = ext.n_layers // 2
    layer_start = max(0, layer_end - 4)
    enc, dec = load_typed_models(
        ROOT / "models" / "typed_spec_encoder_v1.safetensors",
        ROOT / "models" / "typed_decoder_v2.safetensors",
    )

    resampler = LatentResamplerMLX(d_in=d_in)
    res_w = mx.load(str(args.resampler))
    resampler.load_weights([(k, v.astype(mx.float32)) for k, v in res_w.items()])
    mx.eval(resampler.parameters())

    lora = QwenMidLoraBlocks(ext, layer_start=layer_start, layer_end=layer_end)
    if args.lora.is_file():
        lora_w = mx.load(str(args.lora))
        lora.load_weights([(k, v.astype(mx.float32)) for k, v in lora_w.items()])
        mx.eval(lora.parameters())

    plb_suite = json.loads(
        (ROOT / "benchmarks" / "prompt_latent_bench_v1" / "suite.json").read_text(encoding="utf-8")
    )
    cases_idx = _load_cases_index(args.corpus_dir)
    corpus_by_cat, comp_by_cat, _ = _load_training_pools(args.corpus_dir, max_corpus_per_cat=2500)

    rng = random.Random(2500)
    all_rows: list[dict[str, Any]] = []
    for pool in (corpus_by_cat, comp_by_cat):
        for lst in pool.values():
            for it in lst:
                key = (int(it["sig_id"]), str(it["digest"]))
                if key in cases_idx:
                    cases, locs, mp = cases_idx[key]
                    if len(cases) >= 2:
                        all_rows.append({**it, "cases": cases, "locals": locs, "memory_pages": mp})

    rng.shuffle(all_rows)
    mine_val_rows = all_rows[: args.mine_val]
    mine_train_rows = all_rows[args.mine_val : args.mine_val + args.mine_train]

    prompts = sorted(
        {str(r["prompt"]) for r in mine_train_rows + mine_val_rows}
        | {str(t["prompt"]) for t in plb_suite["zero_shot_tasks"]}
    )
    print(f"Loading/extracting H_{layer_start} sequences for {len(prompts)} prompts...")
    h8_map, _ = _load_or_extract_sequences(
        ext, args.model_dir, args.cache_dir, prompts, layer_start=layer_start, layer_end=layer_end
    )

    def _mine_feedback(rows: list[dict[str, Any]], *, keep_all: bool) -> list[dict[str, Any]]:
        if not rows:
            return []
        h12_rows = [_apply_lora_single(lora, ext, h8_map[str(r["prompt"])]) for r in rows]

        def _worker(
            client: _DualEvalClient, i: int, r: dict[str, Any]
        ) -> tuple[float, np.ndarray, np.ndarray]:
            n_pub = 2 if (i % 3 == 0) else min(4, len(r["cases"]))
            _, _, pr, pfeats, pmasks = _evaluate_turn1_feedback(
                client,
                h12_f16=h12_rows[i],
                resampler_path=args.resampler,
                param_types=list(r["param_types"]),
                result_type=str(r["result_type"]),
                pub_cases=list(r["cases"])[:n_pub],
                locs=list(r["locals"]) if r.get("locals") else None,
                memory_pages=r.get("memory_pages"),
                effort="fast",
            )
            return pr, pfeats, pmasks

        raw = parallel_eval_tasks(
            rows,
            _worker,
            client_factory=lambda: _DualEvalClient(args.binary),
            max_workers=args.workers,
        )
        sigs_np = np.asarray([int(r["sig_id"]) for r in rows], dtype=np.int32)
        p_feats = np.stack([x[1] for x in raw], axis=0)
        p_masks = np.stack([x[2] for x in raw], axis=0)
        z_obs_all, z_spec_all = _encode_obs_spec_batch(enc, p_feats, p_masks, sigs_np)

        # Also precompute true target (z_tgt, parts_tgt, parts_mask8)
        f_full = np.stack([r["feats"] for r in rows], axis=0)
        m_full = np.stack([r["mask"] for r in rows], axis=0)
        z_t_mx, parts_t_mx = enc.encode_with_parts(
            mx.array(f_full), mx.array(m_full), mx.array(sigs_np)
        )
        mx.eval(z_t_mx, parts_t_mx)
        z_t_np = np.array(z_t_mx.astype(mx.float16))
        parts_np = np.array(parts_t_mx[:, :RESAMPLER_NUM_SLOTS, :].astype(mx.float16))
        pmask8_np = m_full[:, :RESAMPLER_NUM_SLOTS].astype(np.float32)

        failures: list[dict[str, Any]] = []
        passes: list[dict[str, Any]] = []
        for i, r in enumerate(rows):
            pr = float(raw[i][0])
            entry = {
                **r,
                "pass_rate": pr,
                "z_obs": z_obs_all[i],
                "z_spec": z_spec_all[i],
                "z_tgt": z_t_np[i],
                "parts_tgt": parts_np[i],
                "parts_mask8": pmask8_np[i],
            }
            if pr < 1.0:
                failures.append(entry)
            else:
                passes.append(entry)

        if keep_all:
            return failures + passes
        # Keep all Turn-1 failures + 20% Turn-1 passes as identity-preservation anchor.
        n_keep_pass = max(1, min(len(passes), len(failures) // 4))
        rng.shuffle(passes)
        return failures + passes[:n_keep_pass]

    t_mine0 = time.perf_counter()
    train_fb = _mine_feedback(mine_train_rows, keep_all=False)
    val_fb = _mine_feedback(mine_val_rows, keep_all=True)
    n_fail_train = sum(1 for r in train_fb if r["pass_rate"] < 1.0)
    print(
        f"Mined feedback in {time.perf_counter() - t_mine0:.2f}s: "
        f"train={len(train_fb)} (fails={n_fail_train}, pass_anchor={len(train_fb) - n_fail_train}), "
        f"val={len(val_fb)}"
    )

    fb_proj = LatentFeedbackProjectorMLX(d_out=d_in)
    mx.eval(fb_proj.parameters())

    steps_per_epoch = max(1, len(train_fb) // args.batch_size)
    total_steps = args.epochs * steps_per_epoch
    warmup = max(1, min(steps_per_epoch * 2, total_steps // 10))
    lr_sched = optim.join_schedules(
        [
            optim.linear_schedule(args.lr * 0.05, args.lr, warmup),
            optim.cosine_decay(args.lr, max(1, total_steps - warmup), end=args.lr * 0.05),
        ],
        [warmup],
    )
    opt = optim.AdamW(learning_rate=lr_sched, weight_decay=0.01)

    def loss_fn(
        m: LatentFeedbackProjectorMLX,
        sub: list[dict[str, Any]],
        z_obs: mx.array,
        z_spec: mx.array,
        pass_rate: mx.array,
        z_tgt: mx.array,
        parts_tgt: mx.array,
        parts_mask8: mx.array,
        sig_ids: mx.array,
        inp_toks: mx.array,
        tgt_toks: mx.array,
    ) -> mx.array:
        soft = m(z_obs, z_spec, pass_rate)
        h_aug, kv_mask = _inject_h8_batch([h8_map[r["prompt"]] for r in sub], soft)
        h12 = lora(h_aug, kv_mask, ext)
        z_pred, parts_pred, sig_logits = resampler(h12, kv_mask=kv_mask)

        l_mse = mx.mean((z_pred - z_tgt) ** 2)
        zn = z_pred / (mx.sqrt(mx.sum(z_pred * z_pred, axis=-1, keepdims=True)) + 1e-6)
        zt = z_tgt / (mx.sqrt(mx.sum(z_tgt * z_tgt, axis=-1, keepdims=True)) + 1e-6)
        l_cos = 1.0 - mx.mean(mx.sum(zn * zt, axis=-1))

        pm_exp = parts_mask8[:, :, None]
        pm_denom = mx.maximum(mx.sum(pm_exp) * float(Z_DIM), 1.0)
        l_parts_mse = mx.sum(((parts_pred - parts_tgt) ** 2) * pm_exp) / pm_denom
        pn = parts_pred / (mx.sqrt(mx.sum(parts_pred * parts_pred, axis=-1, keepdims=True)) + 1e-6)
        pt = parts_tgt / (mx.sqrt(mx.sum(parts_tgt * parts_tgt, axis=-1, keepdims=True)) + 1e-6)
        l_parts_cos = 1.0 - (
            mx.sum(mx.sum(pn * pt, axis=-1) * parts_mask8) / mx.maximum(mx.sum(parts_mask8), 1.0)
        )
        l_sig = mx.mean(nn.losses.cross_entropy(sig_logits, sig_ids))

        dec_pmask = mx.ones((len(sub), RESAMPLER_NUM_SLOTS), dtype=mx.float32)
        logits = dec.forward_logits(
            z_pred, sig_ids, inp_toks, parts=parts_pred, part_mask=dec_pmask
        )
        pad_mask = (tgt_toks != 0).astype(mx.float32)
        l_tok = mx.sum(
            nn.losses.cross_entropy(logits, tgt_toks, reduction="none") * pad_mask
        ) / mx.maximum(mx.sum(pad_mask), 1.0)

        return (
            0.5 * l_mse
            + 0.5 * l_cos
            + 0.5 * l_parts_mse
            + 0.35 * l_parts_cos
            + 0.8 * l_sig
            + 2.5 * l_tok
        )

    val_and_grad = nn.value_and_grad(fb_proj, loss_fn)
    best_score = -1e9
    best_weights: list[tuple[str, mx.array]] = []

    for epoch in range(1, args.epochs + 1):
        rng.shuffle(train_fb)
        tot_loss = 0.0
        n_b = 0
        for s in range(0, len(train_fb), args.batch_size):
            sub = train_fb[s : s + args.batch_size]
            if len(sub) < 8:
                continue
            bsz = len(sub)
            z_obs_mx = mx.array(np.stack([r["z_obs"] for r in sub]), dtype=mx.float32)
            z_spec_mx = mx.array(np.stack([r["z_spec"] for r in sub]), dtype=mx.float32)
            pr_mx = mx.array([r["pass_rate"] for r in sub], dtype=mx.float32)
            z_tgt_mx = mx.array(np.stack([r["z_tgt"] for r in sub]), dtype=mx.float32)
            parts_mx = mx.array(np.stack([r["parts_tgt"] for r in sub]), dtype=mx.float32)
            pm8_mx = mx.array(np.stack([r["parts_mask8"] for r in sub]), dtype=mx.float32)
            sigs_mx = mx.array([r["sig_id"] for r in sub], dtype=mx.int32)

            raw_len = max(len(r["ids"]) for r in sub)
            inp = np.zeros((bsz, raw_len), dtype=np.int32)
            tgt = np.zeros((bsz, raw_len), dtype=np.int32)
            for i, r in enumerate(sub):
                ids = r["ids"]
                inp[i, 0] = TYPED_BOS_ID
                if len(ids) > 1:
                    inp[i, 1 : len(ids)] = ids[:-1]
                tgt[i, : len(ids)] = ids

            loss, grads = val_and_grad(
                fb_proj,
                sub,
                z_obs_mx,
                z_spec_mx,
                pr_mx,
                z_tgt_mx,
                parts_mx,
                pm8_mx,
                sigs_mx,
                mx.array(inp),
                mx.array(tgt),
            )
            grads, _ = optim.clip_grad_norm(grads, max_norm=1.0)
            opt.update(fb_proj, grads)
            mx.eval(fb_proj.parameters(), opt.state, loss)
            tot_loss += float(loss.item())
            n_b += 1

        if epoch == 1 or epoch % 5 == 0 or epoch == args.epochs:
            val_rep = _eval_feedback_val(
                fb_proj, lora, ext, resampler, dec, val_fb, h8_map, batch_size=args.batch_size
            )
            score = val_rep["val_token_acc"] + val_rep["val_cos"] + 0.5 * val_rep["val_sig_acc"]
            mark = ""
            if score > best_score:
                best_score = score
                flat = _flatten_params(fb_proj.parameters())
                mx.eval(*flat.values())
                best_weights = [(k, mx.array(v)) for k, v in flat.items()]
                mark = " [best]"
            print(
                f"[FeedbackProj] ep {epoch:2d}/{args.epochs}: loss={tot_loss / max(n_b, 1):.4f} "
                f"tok={val_rep['val_token_acc']:.4f} sig={val_rep['val_sig_acc']:.4f} "
                f"cos={val_rep['val_cos']:.4f}{mark}"
            )

    if best_weights:
        fb_proj.load_weights(best_weights)
        mx.eval(fb_proj.parameters())

    _save_feedback_projector(fb_proj, args.out_model, source_model=args.model_name)
    reloaded = mx.load(str(args.out_model))
    fb_proj.load_weights([(k, v.astype(mx.float32)) for k, v in reloaded.items()])
    mx.eval(fb_proj.parameters())

    _emit_parity_fixture(
        args.out_model,
        rng,
        val_fb,
        args.out_fixture,
        d_out=d_in,
        source_model=args.model_name,
    )
    update_model_manifest(ROOT)

    print("\n=== Controlled 2-Turn Benchmark on PromptLatentBench_v1 (40 ZS tasks) ===")
    bench_rep = _benchmark_in_latent_multiturn(
        binary=args.binary,
        resampler_path=args.resampler,
        enc=enc,
        ext=ext,
        lora=lora,
        fb_proj=fb_proj,
        plb_suite=plb_suite,
        h8_map=h8_map,
        workers=args.workers,
    )
    val_final = _eval_feedback_val(
        fb_proj, lora, ext, resampler, dec, val_fb, h8_map, batch_size=args.batch_size
    )
    report = {
        "schema_version": 1,
        "arch": FEEDBACK_PROJ_ARCH,
        "checkpoint": "models/latent_feedback_proj_v1.safetensors",
        "mined_dataset": {
            "train_total": len(train_fb),
            "train_failures": n_fail_train,
            "train_pass_anchor": len(train_fb) - n_fail_train,
            "val_total": len(val_fb),
        },
        "validation": val_final,
        "benchmark": bench_rep,
        "elapsed_s": round(time.perf_counter() - t_start, 2),
    }
    write_clean_json(args.out_report, report)
    print(f"Saved model -> {args.out_model}")
    print(f"Saved parity fixture -> {args.out_fixture}")
    print(f"Report -> {args.out_report}")


if __name__ == "__main__":
    main()
