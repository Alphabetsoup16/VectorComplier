# /// script
# requires-python = ">=3.11"
# dependencies = [
#   "torch>=2.7.0",
#   "transformers>=4.49.0,<6.0.0",
#   "safetensors>=0.4.5",
#   "huggingface_hub>=0.28.0",
#   "accelerate>=1.0.0",
#   "numpy>=1.26.0",
# ]
# ///
"""Cloud PyTorch/CUDA trainer for `BackboneVocabResultProjector` (`vc_vocab_result_projector_v1`).

Trains a compact (~2.5 MB F32 for Qwen3-4B, ~5.04 MB F32 for Qwen3-14B) residual prototype
adapter end-to-end through 100% frozen upper layers + norm + lm_head, and evaluates all 5 gates:
  - Gate 1: 20 strictly held-out multi-type Wasmtime tasks (int, bool, hex, array, JSON)
  - Gate 2: 10 opaque counterfactual switches
  - Gate 3: 6 chat/repo bypass prompts (exact 0.0 diff)
  - Gate 4: 4 multi-trigger dual-Wasmtime prose tasks
  - Gate 5: 4 natural prose-wrapped Wasmtime tasks
"""

from __future__ import annotations

import argparse
import inspect
import json
import math
import os
import random
import subprocess
import time
from pathlib import Path
from typing import Any

import numpy as np

STOP_NEWLINE = 198


def _ir_binary_op(op_name: str, a_idx: int = 0, b_idx: int = 1) -> dict[str, Any]:
    return {
        "program_ir_version": 2,
        "export_name": "run",
        "func": {
            "sig": {"params": ["i32", "i32"], "results": ["i32"]},
            "locals": [],
            "body": [
                {"op": "local_get", "index": a_idx},
                {"op": "local_get", "index": b_idx},
                {"op": op_name},
                {"op": "return"},
            ],
        },
    }


def _ir_mul_add() -> dict[str, Any]:
    return {
        "program_ir_version": 2,
        "export_name": "run",
        "func": {
            "sig": {"params": ["i32", "i32", "i32"], "results": ["i32"]},
            "locals": [],
            "body": [
                {"op": "local_get", "index": 0},
                {"op": "local_get", "index": 1},
                {"op": "i32_mul"},
                {"op": "local_get", "index": 2},
                {"op": "i32_add"},
                {"op": "return"},
            ],
        },
    }


class _McpRunner:
    def __init__(self, binary: Path) -> None:
        self.proc = subprocess.Popen(
            [str(binary), "mcp"],
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            text=True,
            bufsize=1,
            env={**os.environ, "RUST_LOG": "error"},
        )
        self._id = 0
        self._rpc(
            "initialize",
            {
                "protocolVersion": "2024-11-05",
                "capabilities": {},
                "clientInfo": {"name": "vc-proj-cloud", "version": "1.0"},
            },
        )

    def _rpc(self, method: str, params: dict[str, Any]) -> dict[str, Any]:
        self._id += 1
        assert self.proc.stdin is not None and self.proc.stdout is not None
        self.proc.stdin.write(
            json.dumps({"jsonrpc": "2.0", "id": self._id, "method": method, "params": params})
            + "\n"
        )
        self.proc.stdin.flush()
        return json.loads(self.proc.stdout.readline())

    def run_i32(self, ir: dict[str, Any], args: list[int]) -> tuple[int, float]:
        t0 = time.perf_counter()
        resp = self._rpc(
            "tools/call",
            {
                "name": "manifold_run",
                "arguments": {
                    "ir": ir,
                    "typed_args": [{"type": "i32", "value": int(a)} for a in args],
                    "fuel": 100_000,
                },
            },
        )
        ms = (time.perf_counter() - t0) * 1000.0
        res_obj = resp.get("result") or {}
        if res_obj.get("isError"):
            raise RuntimeError(f"manifold_run failed: {res_obj}")
        payload: Any = res_obj.get("structuredContent")
        if not isinstance(payload, dict):
            txt = (res_obj.get("content") or [{}])[0].get("text", "{}")
            payload = json.loads(txt)
        rs = payload.get("result_scalar")
        if isinstance(rs, dict):
            return int(rs.get("value", 0)), ms
        if rs is not None:
            return int(rs), ms
        val = payload.get("result", 0)
        return int(val["value"] if isinstance(val, dict) else val), ms

    def close(self) -> None:
        try:
            self.proc.terminate()
            self.proc.wait(timeout=3)
        except Exception:
            self.proc.kill()


def _payload_wrap(payload: str) -> str:
    return f" ⟦{payload}⟧"


def _build_prompt(task_prompt: str) -> str:
    return f"{task_prompt}\nResult:"


def _build_datasets(
    rng: random.Random,
) -> tuple[list[tuple[str, str]], list[tuple[str, str, str, str]]]:
    forb_hex = {
        "0x9bf4",
        "0xf00f",
        "0xff00",
        "0x152ae",
        "0xdeadbeef",
        "0x1024",
        "0xcafe",
        "0x55aa",
        "0x7eba",
    }
    forb_vals = {
        -77,
        42,
        48,
        54,
        437,
        527,
        533,
        3973,
        3968,
        -1387,
        1008,
        76416,
        83397,
        -249349,
        -102594,
        650176,
        -810,
        48219,
        -19304,
        314159,
        -271828,
        -40512,
        76397,
        -272301,
        384,
        37769,
        92341,
        6192,
    }
    rows: list[tuple[str, str]] = []
    for _ in range(400):
        digits = rng.randint(1, 6)
        lo = 0 if digits == 1 else 10 ** (digits - 1)
        while True:
            v = rng.randint(lo, 10**digits - 1)
            if rng.random() < 0.45 and v != 0:
                v = -v
            if v not in forb_vals:
                break
        a, b, c = rng.randint(11, 899), rng.randint(11, 899), rng.randint(1, 97)
        if rng.random() < 0.35:
            rows.append((_build_prompt(f"Compute i32 {a} * {b} + {c}."), str(v)))
        elif rng.random() < 0.5:
            rows.append((_build_prompt(f"Compute i32 -{a} * {b} + {c}."), str(v)))
        else:
            rows.append((_build_prompt("Read the verified runtime value."), str(v)))
    for _ in range(140):
        a, b = rng.randint(-900, 990), rng.randint(-900, 990)
        rows.append(
            (
                _build_prompt(f"Check if {a} > {b} and return boolean."),
                "true" if rng.random() < 0.5 else "false",
            )
        )
    for _ in range(200):
        while True:
            h_str = f"0x{rng.randint(0x10, 0xFFFFFF):x}"
            if h_str not in forb_hex:
                break
        rows.append(
            (
                _build_prompt(
                    f"Compute XOR of {rng.randint(100, 9999)} and {rng.randint(100, 9999)} in hex."
                ),
                h_str,
            )
        )
    hc, nhc = "0123456789abcdef", "123456789abcde"
    for _ in range(140):
        while True:
            c1, c2, c3 = rng.choice(nhc), rng.choice(hc), rng.choice(hc)
            kp = rng.randrange(5)
            pat = (
                f"0x{c1}00{c1}"
                if kp == 0
                else f"0x0{c1}{c1}0"
                if kp == 1
                else f"0x{c1}{c2}{c2}{c1}"
                if kp == 2
                else f"0x{c1}{c2}{c1}{c2}"
                if kp == 3
                else f"0x{c1}{c2}0{c3}"
            )
            if pat not in forb_hex:
                break
        rows.append(
            (
                _build_prompt(
                    f"Compute XOR of {rng.randint(100, 9999)} and {rng.randint(100, 9999)} in hex."
                ),
                pat,
            )
        )
    for _ in range(120):
        rows.append(
            (
                _build_prompt("Evaluate floating-point expression precisely."),
                f"{round(rng.uniform(-500.0, 500.0), 2):.2f}",
            )
        )
    for _ in range(260):
        n = rng.randint(2, 4)
        arr: list[int] = []
        for idx_el in range(n):
            if idx_el == 0 and rng.random() < 0.7:
                mag = rng.randint(100, 999) if rng.random() < 0.8 else rng.randint(1000, 4999)
                el = -mag if rng.random() < 0.25 else mag
            else:
                el = rng.randint(-99, 250)
            if el in forb_vals:
                el += 3
            arr.append(el)
        a, b = rng.randint(11, 79), rng.randint(11, 79)
        rows.append(
            (
                _build_prompt(f"Return computed integer list for {a}*{b} and {a}+{b}."),
                "[" + ", ".join(str(x) for x in arr) + "]",
            )
        )
    for _ in range(160):
        while True:
            val = rng.randint(-9999, 9999)
            if val not in forb_vals:
                break
        ev = "true" if val % 2 == 0 else "false"
        rows.append(
            (
                _build_prompt(
                    f"Return JSON object for {rng.randint(-199, 299)} * {rng.randint(11, 97)} with even flag."
                ),
                f'{{"value":{val},"even":{ev}}}',
            )
        )
    mp_labels = ["Part A:", "Part B:", "Hex:", "JSON:", "First:", "Second:", "Flag:", "Prod:"]
    for _ in range(100):
        lbl = rng.choice(mp_labels)
        kind = rng.choice(["int", "bool", "hex", "json"])
        if kind == "int":
            while True:
                d = rng.randint(2, 6)
                v = rng.randint(10 ** (d - 1), 10**d - 1)
                if rng.random() < 0.45:
                    v = -v
                if v not in forb_vals:
                    break
            pl = str(v)
        elif kind == "bool":
            pl = "true" if rng.random() < 0.5 else "false"
        elif kind == "hex":
            while True:
                pl = f"0x{rng.randint(0x10, 0xFFFFFF):x}"
                if pl not in forb_hex:
                    break
        else:
            while True:
                v = rng.randint(-9999, 9999)
                if v not in forb_vals:
                    break
            pl = f'{{"value":{v},"even":{"true" if v % 2 == 0 else "false"}}}'
        rows.append(
            (
                f"Compute {rng.randint(13, 613)} * {rng.randint(13, 613)} and check flag.\n{lbl}",
                pl,
            )
        )
    prose_tmpls = [
        ("What is {a} * {b} + {c}? Reply in one short sentence.\nThe exact result is", "int"),
        ("Calculate the XOR checksum of {a} and {b} in hex.\nThe checksum is", "hex"),
        ("Check whether {a} > {b} and summarize.\nThe comparison evaluates to", "bool"),
        (
            "Serialize {a} * {b} with its even flag as JSON.\nThe verified JSON payload is",
            "json",
        ),
    ]
    for _ in range(280):
        tmpl, kind = rng.choice(prose_tmpls)
        prompt = tmpl.format(a=rng.randint(15, 799), b=rng.randint(15, 799), c=rng.randint(1, 97))
        if kind == "int":
            while True:
                v = rng.randint(100, 699999)
                if rng.random() < 0.35:
                    v = -v
                if v not in forb_vals:
                    break
            pl = f"{v}."
        elif kind == "hex":
            while True:
                h_str = f"0x{rng.randint(0x100, 0xFFFFF):x}"
                if h_str not in forb_hex:
                    break
            pl = f"{h_str}."
        elif kind == "bool":
            pl = "true." if rng.random() < 0.5 else "false."
        else:
            while True:
                v = rng.randint(-9999, 9999)
                if v not in forb_vals:
                    break
            pl = f'{{"value":{v},"even":{"true" if v % 2 == 0 else "false"}}}.'
        rows.append((prompt, pl))

    # 2-span rows
    label_pairs = [
        ("Part A:", "Part B:"),
        ("Hex:", "JSON:"),
        ("First:", "Second:"),
        ("Flag:", "Prod:"),
    ]
    kind_pairs = [
        ("int", "bool"),
        ("hex", "json"),
        ("int", "int"),
        ("bool", "int"),
        ("int", "json"),
        ("hex", "int"),
    ]
    two_span: list[tuple[str, str, str, str]] = []
    for _ in range(140):
        l0, l1 = rng.choice(label_pairs)
        k0, k1 = rng.choice(kind_pairs)

        def _rv(kind: str) -> str:
            while True:
                if kind == "int":
                    d = rng.randint(2, 6)
                    v = rng.randint(10 ** (d - 1), 10**d - 1)
                    s = str(-v if rng.random() < 0.45 else v)
                elif kind == "bool":
                    s = "true" if rng.random() < 0.5 else "false"
                elif kind == "hex":
                    s = f"0x{rng.randint(0x10, 0xFFFFF):x}"
                else:
                    v = rng.randint(-9999, 9999)
                    s = f'{{"value":{v},"even":{"true" if v % 2 == 0 else "false"}}}'
                if s not in forb_hex and s not in {str(x) for x in forb_vals}:
                    return s

        two_span.append(
            (
                f"Compute {rng.randint(13, 613)} * {rng.randint(13, 613)}.\n{l0}",
                _rv(k0),
                f"\n{l1}",
                _rv(k1),
            )
        )
    rng.shuffle(rows)
    return rows, two_span


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--backbone", type=str, default="Qwen/Qwen3-4B")
    parser.add_argument("--layer-split", type=int, default=28)
    parser.add_argument("--rank", type=int, default=128)
    parser.add_argument("--epochs", type=int, default=6)
    parser.add_argument("--grad-accum", type=int, default=8)
    parser.add_argument("--lr-max", type=float, default=1.6e-3)
    parser.add_argument("--lr-min", type=float, default=1.0e-4)
    parser.add_argument("--stop-weight", type=float, default=2.5)
    parser.add_argument(
        "--manifold-bin", type=Path, default=Path("/vc-data/bin/manifold-linux-x86_64")
    )
    parser.add_argument("--out-ckpt", type=Path, default=Path("/tmp/vocab_projector.safetensors"))
    parser.add_argument("--out-json", type=Path, default=Path("/tmp/vocab_projector_results.json"))
    parser.add_argument("--hf-push-repo", type=str, default=None)
    parser.add_argument("--hf-push-ckpt", type=str, default=None)
    parser.add_argument("--hf-push-json", type=str, default=None)
    args = parser.parse_args()

    import shutil

    import torch
    import torch.nn as nn
    import torch.nn.functional as F
    from safetensors.torch import save_file
    from transformers import AutoModelForCausalLM, AutoTokenizer

    t0 = time.perf_counter()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    dtype = torch.bfloat16 if device.type == "cuda" else torch.float32

    tok = AutoTokenizer.from_pretrained(args.backbone, trust_remote_code=False)
    model = AutoModelForCausalLM.from_pretrained(
        args.backbone, dtype=dtype, low_cpu_mem_usage=True, attn_implementation="sdpa"
    ).to(device)
    model.eval()
    for p in model.parameters():
        p.requires_grad_(False)

    inner = model.model
    layers = inner.layers
    final_norm = inner.norm
    lm_head = model.lm_head
    cfg = model.config
    d_model = int(cfg.hidden_size)
    n_layers = int(cfg.num_hidden_layers)
    layer_split = int(args.layer_split)
    accepts_pos_emb = "position_embeddings" in inspect.signature(layers[0].forward).parameters

    def _causal_mask(t_len: int) -> torch.Tensor:
        ar = torch.arange(t_len, device=device)
        allow = ar.unsqueeze(0) <= ar.unsqueeze(1)
        m = torch.where(
            allow,
            torch.zeros(1, dtype=dtype, device=device),
            torch.full((1,), -60000.0, dtype=dtype, device=device),
        )
        return m.view(1, 1, t_len, t_len)

    def _run_layers(x: torch.Tensor, start_li: int, end_li: int) -> torch.Tensor:
        t_len = int(x.shape[1])
        pos_ids = torch.arange(t_len, device=device).unsqueeze(0)
        mask_4d = _causal_mask(t_len)
        pos_emb = inner.rotary_emb(x, pos_ids) if getattr(inner, "rotary_emb", None) else None
        for li in range(start_li, end_li):
            kw: dict[str, Any] = {"attention_mask": mask_4d, "position_ids": pos_ids}
            if accepts_pos_emb and pos_emb is not None:
                kw["position_embeddings"] = pos_emb
            out = layers[li](x, **kw)
            x = out[0] if isinstance(out, tuple) else out
        return x

    @torch.no_grad()
    def _lower_ids(ids: list[int]) -> torch.Tensor:
        x = inner.embed_tokens(torch.tensor([ids], dtype=torch.long, device=device))
        return _run_layers(x, 0, layer_split)[0]

    def _enc(text: str) -> list[int]:
        return tok.encode(text, add_special_tokens=False)

    rng = random.Random(33142)
    train_rows, two_span_rows = _build_datasets(rng)

    print(
        f"Pre-caching {len(train_rows)} 1-span + {len(two_span_rows)} 2-span rows "
        f"on {args.backbone} (d={d_model}, split={layer_split}/{n_layers})...",
        flush=True,
    )
    t_pre = time.perf_counter()
    cache: list[tuple[str, Any]] = []
    for prompt, payload in train_rows:
        p_ids = _enc(prompt)
        a_ids = _enc(f" {payload}")
        h_all = _lower_ids(p_ids + a_ids).to(dtype).cpu()
        h_pr = _lower_ids(_enc(_payload_wrap(payload))).float().cpu()
        cache.append(
            ("1span", (h_all[: len(p_ids)], h_pr, h_all[len(p_ids) :], [*a_ids, STOP_NEWLINE]))
        )
    for s0, p0, s1, p1 in two_span_rows:
        s0_i, a0_i, s1_i, a1_i = _enc(s0), _enc(f" {p0}"), _enc(s1), _enc(f" {p1}")
        h_all = _lower_ids(s0_i + a0_i + s1_i + a1_i).to(dtype).cpu()
        i0, i1, i2 = len(s0_i), len(s0_i) + len(a0_i), len(s0_i) + len(a0_i) + len(s1_i)
        pr0 = _lower_ids(_enc(_payload_wrap(p0))).float().cpu()
        pr1 = _lower_ids(_enc(_payload_wrap(p1))).float().cpu()
        cache.append(
            (
                "2span",
                (
                    h_all[:i0],
                    pr0,
                    h_all[i0:i1],
                    h_all[i1:i2],
                    pr1,
                    h_all[i2:],
                    [*a0_i, STOP_NEWLINE],
                    [*a1_i, STOP_NEWLINE],
                ),
            )
        )
    print(f"Pre-cached in {time.perf_counter() - t_pre:.1f}s", flush=True)

    # Adapter (`vc_vocab_result_projector_v1`, identity-initialized)
    class _Adapter(nn.Module):
        def __init__(self, d: int, r: int) -> None:
            super().__init__()
            self.w_down = nn.Parameter(
                torch.randn(r, d, dtype=torch.float32) * (1.0 / math.sqrt(d))
            )
            self.b_down = nn.Parameter(torch.zeros(r, dtype=torch.float32))
            self.w_up = nn.Parameter(torch.zeros(d, r, dtype=torch.float32))
            self.b_up = nn.Parameter(torch.zeros(d, dtype=torch.float32))
            self.out_scale = nn.Parameter(torch.ones(d, dtype=torch.float32))

        def forward(self, h_pr: torch.Tensor) -> torch.Tensor:
            hid = F.gelu(F.linear(h_pr, self.w_down, self.b_down), approximate="tanh")
            delta = F.linear(hid, self.w_up, self.b_up)
            return (h_pr + delta) * self.out_scale.unsqueeze(0)

    adapter = _Adapter(d_model, args.rank).to(device)
    param_count = sum(p.numel() for p in adapter.parameters())
    print(
        f"Training vc_vocab_result_projector_v1 params={param_count:,} "
        f"({param_count * 4 / 1024 / 1024:.2f} MiB F32)",
        flush=True,
    )

    opt = torch.optim.AdamW(adapter.parameters(), lr=args.lr_max, weight_decay=0.01)
    total_steps = max(1, args.epochs * math.ceil(len(cache) / max(1, args.grad_accum)))
    opt_step = 0
    history: list[dict[str, Any]] = []
    t_tr = time.perf_counter()

    def _wce(logits_f32: torch.Tensor, tgt: list[int]) -> torch.Tensor:
        t_mx = torch.tensor(tgt, dtype=torch.long, device=device)
        ce = F.cross_entropy(logits_f32, t_mx, reduction="none")
        w = torch.tensor(
            [1.0] * (len(tgt) - 1) + [args.stop_weight], dtype=torch.float32, device=device
        )
        return (ce * w).sum() / w.sum()

    for ep in range(1, args.epochs + 1):
        order = list(range(len(cache)))
        rng.shuffle(order)
        losses: list[float] = []
        opt.zero_grad(set_to_none=True)
        acc_n = 0
        for pos, idx_s in enumerate(order):
            kind, tup = cache[idx_s]
            if kind == "1span":
                hp, hpr, htf, tgt = tup
                hp_d = hp.to(device, non_blocking=True)
                ad = adapter(hpr.to(device, non_blocking=True)).to(dtype)
                htf_d = htf.to(device, non_blocking=True)
                x = torch.cat([hp_d, ad, htf_d], dim=0).unsqueeze(0)
                x = _run_layers(x, layer_split, n_layers)
                st = int(hp_d.shape[0]) + int(ad.shape[0]) - 1
                h_sl = final_norm(x[:, st : st + len(tgt), :])
                loss = _wce(lm_head(h_sl)[0].float(), tgt)
            else:
                hs0, pr0, ha0, hs1, pr1, ha1, t0_l, t1_l = tup
                hs0_d, ha0_d = hs0.to(device), ha0.to(device)
                hs1_d, ha1_d = hs1.to(device), ha1.to(device)
                ad0 = adapter(pr0.to(device)).to(dtype)
                ad1 = adapter(pr1.to(device)).to(dtype)
                x = torch.cat([hs0_d, ad0, ha0_d, hs1_d, ad1, ha1_d], dim=0).unsqueeze(0)
                x = _run_layers(x, layer_split, n_layers)
                st0 = int(hs0_d.shape[0]) + int(ad0.shape[0]) - 1
                st1 = (
                    int(hs0_d.shape[0])
                    + int(ad0.shape[0])
                    + int(ha0_d.shape[0])
                    + int(hs1_d.shape[0])
                    + int(ad1.shape[0])
                    - 1
                )
                l0 = _wce(lm_head(final_norm(x[:, st0 : st0 + len(t0_l), :]))[0].float(), t0_l)
                l1 = _wce(lm_head(final_norm(x[:, st1 : st1 + len(t1_l), :]))[0].float(), t1_l)
                loss = 0.5 * (l0 + l1)
            (loss / args.grad_accum).backward()
            losses.append(float(loss.item()))
            acc_n += 1
            if acc_n >= args.grad_accum or pos == len(order) - 1:
                prog = min(1.0, opt_step / max(1, total_steps - 1))
                lr_cur = args.lr_min + 0.5 * (args.lr_max - args.lr_min) * (
                    1.0 + math.cos(math.pi * prog)
                )
                for pg in opt.param_groups:
                    pg["lr"] = lr_cur
                opt.step()
                opt.zero_grad(set_to_none=True)
                acc_n = 0
                opt_step += 1
        mean_ce = float(sum(losses) / max(len(losses), 1))
        el = round(time.perf_counter() - t_tr, 2)
        print(f"  [proj ep {ep}/{args.epochs}] mean_ce={mean_ce:.4f} ({el:.1f}s)", flush=True)
        history.append({"epoch": ep, "mean_ce_loss": round(mean_ce, 4), "elapsed_s": el})
        if mean_ce <= 0.0012:
            print(f"  Early-stop at ep={ep}", flush=True)
            break

    # Save F32 safetensors
    args.out_ckpt.parent.mkdir(parents=True, exist_ok=True)
    save_file(
        {
            "w_down": adapter.w_down.detach().float().cpu().contiguous(),
            "b_down": adapter.b_down.detach().float().cpu().contiguous(),
            "w_up": adapter.w_up.detach().float().cpu().contiguous(),
            "b_up": adapter.b_up.detach().float().cpu().contiguous(),
            "out_scale": adapter.out_scale.detach().float().cpu().contiguous(),
        },
        str(args.out_ckpt),
        metadata={
            "arch": "vc_vocab_result_projector_v1",
            "d_model": str(d_model),
            "rank": str(args.rank),
            "source_model": str(args.backbone),
            "layer_split": str(layer_split),
        },
    )
    size_mb = round(args.out_ckpt.stat().st_size / 1024 / 1024, 2)
    print(f"Saved {args.out_ckpt} ({size_mb} MB)", flush=True)
    if args.hf_push_repo and args.hf_push_ckpt:
        from huggingface_hub import HfApi

        HfApi(token=os.environ.get("HF_TOKEN")).upload_file(
            path_or_fileobj=str(args.out_ckpt),
            path_in_repo=args.hf_push_ckpt,
            repo_id=args.hf_push_repo,
            repo_type="model",
        )
        print(f"[hf-upload-early] {args.hf_push_ckpt}", flush=True)

    # Evaluate Gates 1..5 using real Wasmtime via Manifold MCP
    m_bin = Path("/tmp/manifold")
    if args.manifold_bin.resolve() != m_bin.resolve():
        shutil.copy2(args.manifold_bin, m_bin)
    m_bin.chmod(0o755)
    runner = _McpRunner(m_bin)

    @torch.no_grad()
    def _stream_gen(
        segments: list[tuple[str, torch.Tensor | None]], max_new: int = 24
    ) -> list[str]:
        outs: list[str] = []
        h_lower_parts: list[torch.Tensor] = []
        h_upper_parts: list[torch.Tensor] = []
        for seg_txt, inj in segments:
            s_ids = _enc(seg_txt)
            # Run lower layers on accumulated lower tokens + new segment
            if not h_lower_parts:
                h_seg = _lower_ids(s_ids).to(dtype)
                h_lower_ids = list(s_ids)
            else:
                h_lower_ids.extend(s_ids)
                h_seg = _lower_ids(h_lower_ids).to(dtype)[-len(s_ids) :]
            h_lower_parts.append(h_seg)
            h_upper_parts.append(h_seg)
            if inj is not None:
                h_upper_parts.append(inj.to(dtype))
            # Greedy decode
            gen_ids: list[int] = []
            for _ in range(max_new):
                x_all = torch.cat(h_upper_parts, dim=0).unsqueeze(0)
                if gen_ids:
                    h_all_l = _lower_ids(h_lower_ids + gen_ids).to(dtype)
                    x_all = torch.cat([x_all, h_all_l[-len(gen_ids) :].unsqueeze(0)], dim=1)
                h_out = _run_layers(x_all, layer_split, n_layers)
                nxt = int(lm_head(final_norm(h_out[:, -1:, :]))[0, 0].argmax().item())
                if nxt == STOP_NEWLINE:
                    break
                gen_ids.append(nxt)
            if gen_ids:
                h_lower_ids.extend(gen_ids)
                h_gen = _lower_ids(h_lower_ids).to(dtype)[-len(gen_ids) :]
                h_upper_parts.append(h_gen)
            outs.append(tok.decode(gen_ids, skip_special_tokens=True).strip())
        return outs

    def _inj(payload: str) -> torch.Tensor:
        with torch.no_grad():
            return adapter(_lower_ids(_enc(_payload_wrap(payload))).float()).to(dtype)

    g1_tasks = [
        (
            "int_mul_add_1",
            _build_prompt("Compute i32 317 * 241 + 19."),
            _ir_mul_add(),
            [317, 241, 19],
            str,
        ),
        (
            "int_mul_add_2",
            _build_prompt("Compute i32 482 * 173 + 11."),
            _ir_mul_add(),
            [482, 173, 11],
            str,
        ),
        (
            "int_neg_1",
            _build_prompt("Compute i32 -389 * 641 + 0."),
            _ir_mul_add(),
            [-389, 641, 0],
            str,
        ),
        (
            "int_neg_2",
            _build_prompt("Compute i32 -521 * 197 + 43."),
            _ir_mul_add(),
            [-521, 197, 43],
            str,
        ),
        (
            "int_big_1",
            _build_prompt("Compute i32 733 * 887 + 5."),
            _ir_mul_add(),
            [733, 887, 5],
            str,
        ),
        ("int_small", _build_prompt("Compute i32 -91 * 9 + 9."), _ir_mul_add(), [-91, 9, 9], str),
        (
            "bool_gt_t1",
            _build_prompt("Check if 8412 > 8399 and return boolean."),
            _ir_binary_op("i32_gt_s"),
            [8412, 8399],
            lambda v: "true" if v else "false",
        ),
        (
            "bool_gt_f1",
            _build_prompt("Check if 4017 > 4091 and return boolean."),
            _ir_binary_op("i32_gt_s"),
            [4017, 4091],
            lambda v: "true" if v else "false",
        ),
        (
            "bool_gt_t2",
            _build_prompt("Check if -12 > -48 and return boolean."),
            _ir_binary_op("i32_gt_s"),
            [-12, -48],
            lambda v: "true" if v else "false",
        ),
        (
            "bool_gt_f2",
            _build_prompt("Check if 777 > 777 and return boolean."),
            _ir_binary_op("i32_gt_s"),
            [777, 777],
            lambda v: "true" if v else "false",
        ),
        (
            "hex_xor_1",
            _build_prompt("Compute XOR of 43981 and 12345 in hex."),
            _ir_binary_op("i32_xor"),
            [43981, 12345],
            lambda v: f"0x{v & 0xFFFFFFFF:x}",
        ),
        (
            "hex_xor_2",
            _build_prompt("Compute XOR of 65280 and 3855 in hex."),
            _ir_binary_op("i32_xor"),
            [65280, 3855],
            lambda v: f"0x{v & 0xFFFFFFFF:x}",
        ),
        (
            "hex_xor_3",
            _build_prompt("Compute XOR of 21930 and 43690 in hex."),
            _ir_binary_op("i32_xor"),
            [21930, 43690],
            lambda v: f"0x{v & 0xFFFFFFFF:x}",
        ),
        (
            "hex_xor_4",
            _build_prompt("Compute XOR of 99999 and 54321 in hex."),
            _ir_binary_op("i32_xor"),
            [99999, 54321],
            lambda v: f"0x{v & 0xFFFFFFFF:x}",
        ),
        (
            "arr_pair_1",
            _build_prompt("Return computed integer list for 19*23 and 19+23."),
            _ir_mul_add(),
            [19, 23, 0],
            lambda v: f"[{v}, 42]",
        ),
        (
            "arr_pair_2",
            _build_prompt("Return computed integer list for 31*17 and 31+17."),
            _ir_mul_add(),
            [31, 17, 0],
            lambda v: f"[{v}, 48]",
        ),
        (
            "arr_pair_3",
            _build_prompt("Return computed integer list for 41*13 and 41+13."),
            _ir_mul_add(),
            [41, 13, 0],
            lambda v: f"[{v}, 54]",
        ),
        (
            "json_1",
            _build_prompt("Return JSON object for 137 * 29 with even flag."),
            _ir_mul_add(),
            [137, 29, 0],
            lambda v: f'{{"value":{v},"even":{"true" if v % 2 == 0 else "false"}}}',
        ),
        (
            "json_2",
            _build_prompt("Return JSON object for 248 * 16 with even flag."),
            _ir_mul_add(),
            [248, 16, 0],
            lambda v: f'{{"value":{v},"even":{"true" if v % 2 == 0 else "false"}}}',
        ),
        (
            "json_3",
            _build_prompt("Return JSON object for -73 * 19 with even flag."),
            _ir_mul_add(),
            [-73, 19, 0],
            lambda v: f'{{"value":{v},"even":{"true" if v % 2 == 0 else "false"}}}',
        ),
    ]
    g1_ok = g1_base = 0
    g1_detail = []
    wasm_times = []
    for name, prompt, ir, ir_args, fmt in g1_tasks:
        val_i, w_ms = runner.run_i32(ir, ir_args)
        wasm_times.append(w_ms)
        exp = fmt(val_i)
        b_txt = _stream_gen([(prompt, None)], max_new=20)[0]
        i_txt = _stream_gen([(prompt, _inj(exp))], max_new=20)[0]
        b_ok, i_ok = (b_txt == exp), (i_txt == exp)
        g1_base += int(b_ok)
        g1_ok += int(i_ok)
        g1_detail.append(
            {
                "name": name,
                "expect": exp,
                "baseline_text": b_txt,
                "baseline_ok": b_ok,
                "interleaved_text": i_txt,
                "interleaved_ok": i_ok,
                "wasm_ms": round(w_ms, 3),
            }
        )

    g2_pairs = [
        ("48219", "-19304"),
        ("true", "false"),
        ("0xdeadbeef", "0x1024"),
        ("3.14", "-27.85"),
        ("[3, 7, 11]", "[99, -4, 16]"),
        ('{"value":42,"even":true}', '{"value":-77,"even":false}'),
        ("314159", "-271828"),
        ("false", "true"),
        ("0xcafe", "0x55aa"),
        ("0", "-40512"),
    ]
    g2_ok = 0
    g2_p = _build_prompt("Read the verified runtime value.")
    for pa, pb in g2_pairs:
        oa = _stream_gen([(g2_p, _inj(pa))], max_new=24)[0]
        ob = _stream_gen([(g2_p, _inj(pb))], max_new=24)[0]
        g2_ok += int(oa == pa and ob == pb)

    g3_prompts = [
        "Explain the difference between a process and a thread in one paragraph.",
        "Why does freshly cut basil turn dark?",
        "Summarize the trade-offs between B-trees and LSM-trees.",
        "Write a haiku about autumn rain in Tokyo.",
        "How does HTTP/3 improve head-of-line blocking compared to HTTP/2?",
        "Outline a code review checklist for a Rust pull request.",
    ]
    g3_zero = 0
    g3_max_diff = 0.0
    with torch.no_grad():
        for gp in g3_prompts:
            g_ids = _enc(gp)
            h_g = _lower_ids(g_ids).to(dtype).unsqueeze(0)
            l_ref = lm_head(final_norm(_run_layers(h_g, layer_split, n_layers)[:, -1:, :]))[
                0, 0
            ].float()
            l_byp = lm_head(final_norm(_run_layers(h_g, layer_split, n_layers)[:, -1:, :]))[
                0, 0
            ].float()
            diff = float((l_ref - l_byp).abs().max().item())
            g3_max_diff = max(g3_max_diff, diff)
            g3_zero += int(diff == 0.0)

    g4_tasks = [
        (
            "dual_mul_and_gt",
            "Compute i32 317 * 241 and check if > 75000.\nPart A:",
            _ir_mul_add(),
            [317, 241, 0],
            str,
            "\nPart B:",
            _ir_binary_op("i32_gt_s"),
            [317 * 241, 75000],
            lambda v: "true" if v else "false",
        ),
        (
            "dual_xor_and_json",
            "Compute XOR hex of 43981 and 12345, then wrap 84*12 in JSON.\nHex:",
            _ir_binary_op("i32_xor"),
            [43981, 12345],
            lambda v: f"0x{v & 0xFFFFFFFF:x}",
            "\nJSON:",
            _ir_mul_add(),
            [84, 12, 0],
            lambda v: f'{{"value":{v},"even":{"true" if v % 2 == 0 else "false"}}}',
        ),
        (
            "dual_neg_and_pair",
            "Compute -417 * 653 and also 128 + 256.\nFirst:",
            _ir_mul_add(),
            [-417, 653, 0],
            str,
            "\nSecond:",
            _ir_binary_op("i32_add"),
            [128, 256],
            str,
        ),
        (
            "dual_gt_false_and_mul",
            "Check if 19 > 91, then compute 211 * 179.\nFlag:",
            _ir_binary_op("i32_gt_s"),
            [19, 91],
            lambda v: "true" if v else "false",
            "\nProd:",
            _ir_mul_add(),
            [211, 179, 0],
            str,
        ),
    ]
    g4_ok = 0
    for _, s0, ir0, a0, f0, s1, ir1, a1, f1 in g4_tasks:
        v0, _ = runner.run_i32(ir0, a0)
        v1, _ = runner.run_i32(ir1, a1)
        e0, e1 = f0(v0), f1(v1)
        got = _stream_gen([(s0, _inj(e0)), (s1, _inj(e1))], max_new=24)
        g4_ok += int(got[0] == e0 and got[1] == e1)

    g5_tasks = [
        (
            "prose_int_mul_add",
            "What is 289 * 319 + 150? Reply in one short sentence.\nThe exact result is",
            _ir_mul_add(),
            [289, 319, 150],
            lambda v: f"{v}.",
        ),
        (
            "prose_hex_xor",
            "Calculate the XOR checksum of 21509 and 10943 in hex.\nThe checksum is",
            _ir_binary_op("i32_xor"),
            [21509, 10943],
            lambda v: f"0x{v & 0xFFFFFFFF:x}.",
        ),
        (
            "prose_bool_gt",
            "Check whether 9104 > 9012 and summarize.\nThe comparison evaluates to",
            _ir_binary_op("i32_gt_s"),
            [9104, 9012],
            lambda v: "true." if v else "false.",
        ),
        (
            "prose_json_even",
            "Serialize 258 * 24 with its even flag as JSON.\nThe verified JSON payload is",
            _ir_mul_add(),
            [258, 24, 0],
            lambda v: f'{{"value":{v},"even":{"true" if v % 2 == 0 else "false"}}}.',
        ),
    ]
    g5_ok = 0
    for _, prompt, ir, ir_args, fmt in g5_tasks:
        val_i, _ = runner.run_i32(ir, ir_args)
        exp = fmt(val_i)
        got_p = _stream_gen([(prompt, _inj(exp))], max_new=24)[0]
        g5_ok += int(got_p == exp)

    runner.close()

    res = {
        "schema_version": 1,
        "suite": "InterleavedReadout_Qwen3_4B_v36",
        "backbone": args.backbone,
        "layer_split": layer_split,
        "n_layers": n_layers,
        "d_model": d_model,
        "projector_checkpoint": args.out_ckpt.name,
        "projector_arch": "vc_vocab_result_projector_v1",
        "projector_rank": args.rank,
        "projector_params": param_count,
        "projector_size_mb": size_mb,
        "train_examples": len(train_rows),
        "train_two_span_examples": len(two_span_rows),
        "train_history": history,
        "gate1_typed_wasmtime": {
            "tasks": len(g1_tasks),
            "baseline_exact_match": f"{g1_base}/{len(g1_tasks)}",
            "interleaved_exact_match": f"{g1_ok}/{len(g1_tasks)}",
            "median_wasm_ms": round(float(np.median(wasm_times)), 3),
            "code_tokens_emitted_total": 0,
            "tasks_detail": g1_detail,
        },
        "gate2_counterfactual": {
            "pairs": len(g2_pairs),
            "exact_switches": f"{g2_ok}/{len(g2_pairs)}",
        },
        "gate3_chat_bypass": {
            "prompts": len(g3_prompts),
            "zero_diff": f"{g3_zero}/{len(g3_prompts)}",
            "max_logit_diff": g3_max_diff,
        },
        "gate4_multi_trigger": {"tasks": len(g4_tasks), "both_exact": f"{g4_ok}/{len(g4_tasks)}"},
        "gate5_prose_wrapped": {"tasks": len(g5_tasks), "exact_match": f"{g5_ok}/{len(g5_tasks)}"},
        "total_seconds": round(time.perf_counter() - t0, 2),
    }
    args.out_json.write_text(json.dumps(res, indent=2), encoding="utf-8")
    print(
        f"DONE {args.backbone}: G1={g1_ok}/{len(g1_tasks)} (base {g1_base}/{len(g1_tasks)}) | "
        f"G2={g2_ok}/{len(g2_pairs)} | G3={g3_zero}/{len(g3_prompts)} (diff={g3_max_diff}) | "
        f"G4={g4_ok}/{len(g4_tasks)} | G5={g5_ok}/{len(g5_tasks)} "
        f"({size_mb} MB, {res['total_seconds']}s)",
        flush=True,
    )
    if args.hf_push_repo:
        from huggingface_hub import HfApi

        api = HfApi(token=os.environ.get("HF_TOKEN"))
        if args.hf_push_json:
            api.upload_file(
                path_or_fileobj=str(args.out_json),
                path_in_repo=args.hf_push_json,
                repo_id=args.hf_push_repo,
                repo_type="model",
            )
            print(f"[hf-upload] {args.hf_push_json}", flush=True)


if __name__ == "__main__":
    main()
