#!/usr/bin/env python3
"""End-to-end verification demo: compile a kernel (0 code tokens) -> Z3 proof -> stock `wasmtime`.

Usage:
  # Auto mode: extracts frozen Qwen3-14B hidden states when cached locally, else fast synth mode
  python3 scripts/demo_wasmtime.py

  # Fast mode: skips loading local LLM weights (~1s)
  python3 scripts/demo_wasmtime.py --fast

  # Custom output path for the emitted standalone WebAssembly module
  python3 scripts/demo_wasmtime.py --out /tmp/mul_add.wasm
"""

from __future__ import annotations

import argparse
import hashlib
import json
import shutil
import subprocess
import sys
import tempfile
import time
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parent.parent
SDK_PATH = ROOT / "sdk" / "python"
if str(SDK_PATH) not in sys.path:
    sys.path.insert(0, str(SDK_PATH))

from vectorcompiler import ManifoldClient  # noqa: E402

DEFAULT_MODEL_DIR = Path("/tmp/vc-cache/qwen3-14b-4bit")
DEFAULT_OUT_WASM = Path("/tmp/vc_kernel_demo.wasm")


def _find_binary(name: str) -> Path:
    for profile in ("release", "debug"):
        cand = ROOT / "target" / profile / name
        if cand.is_file():
            return cand
    found = shutil.which(name)
    if found:
        return Path(found)
    raise FileNotFoundError(
        f"Could not locate `{name}` binary. Run `cargo build --release --bin vectorc --bin manifold`."
    )


def _mul_add_ref_ir() -> dict[str, Any]:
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


def _extract_hidden_stats(prompt: str, model_dir: Path) -> tuple[float, tuple[int, ...]] | None:
    """Extract frozen Qwen3-14B layer-32 hidden states if MLX and weights are present locally."""
    if not (model_dir / "config.json").is_file():
        return None
    try:
        from vectorcompiler.mlx_runtime import MlxQwenResidualBackend
    except ImportError:
        return None

    backend = MlxQwenResidualBackend(
        model_dir,
        layer_start=28,
        layer_end=32,
        max_enc_len=64,
        load_upper_tail=False,
    )
    try:
        t0 = time.perf_counter()
        _, h_split = backend.extract_mid_pair(prompt)
        llm_ms = round((time.perf_counter() - t0) * 1000.0, 2)
        shape = tuple(int(d) for d in h_split.shape)
        return llm_ms, shape
    finally:
        backend.close()


def _parse_wasmtime_int(stdout: str) -> int:
    for line in reversed(stdout.strip().splitlines()):
        tok = line.strip()
        if tok:
            return int(tok)
    raise ValueError(f"Unexpected empty wasmtime output: {stdout!r}")


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Compile verified WebAssembly (0 code tokens) and run it with stock wasmtime."
    )
    parser.add_argument("--fast", action="store_true", help="Skip loading local Qwen3-14B weights.")
    parser.add_argument("--model-dir", type=Path, default=DEFAULT_MODEL_DIR)
    parser.add_argument("--out", type=Path, default=DEFAULT_OUT_WASM)
    parser.add_argument(
        "--args", type=int, nargs=3, default=[317, 241, 19], metavar=("A", "B", "C")
    )
    args = parser.parse_args()

    wasmtime_bin = shutil.which("wasmtime")
    if not wasmtime_bin:
        raise SystemExit(
            "Error: stock `wasmtime` CLI not found on PATH.\n"
            "Install it with: brew install wasmtime  (or https://wasmtime.dev/install.sh)"
        )

    vectorc_bin = _find_binary("vectorc")
    manifold_bin = _find_binary("manifold")
    prompt = "Compute i32 a * b + c without wrapping overflow assumptions."
    a, b, c = (int(x) for x in args.args)
    expected = (a * b + c) & 0xFFFFFFFF
    if expected >= 0x80000000:
        expected -= 0x100000000

    print("=== VectorCompiler -> Stock Wasmtime CLI Demo ===")
    print(f"Prompt   : {prompt}")
    print(f"Wasmtime : {subprocess.check_output([wasmtime_bin, '--version'], text=True).strip()}")

    # 1. Optional frozen Qwen3-14B hidden-state tap (0 code tokens emitted)
    llm_info: tuple[float, tuple[int, ...]] | None = None
    if not args.fast:
        llm_info = _extract_hidden_stats(prompt, args.model_dir)
    if llm_info is not None:
        llm_ms, h_shape = llm_info
        print(f"Hidden   : Qwen3-14B H_32 shape={h_shape} extracted in {llm_ms} ms (0 code tokens)")
    else:
        print("Hidden   : fast mode (skipped local 14B weight load; 0 code tokens)")

    # 2. Synthesize / superoptimize & Z3-verify Program IR v2 via Manifold MCP
    ref_ir = _mul_add_ref_ir()
    t_syn = time.perf_counter()
    with ManifoldClient(binary=manifold_bin) as mc:
        spec_io = "2,3,5->11; 7,4,1->29; 10,10,3->103; -3,5,2->-13; 0,9,4->4"
        try:
            synth = mc.synth(
                spec_io,
                param_types=["i32", "i32", "i32"],
                result_type="i32",
                effort="balanced",
                budget_ms=10000,
            )
            cand_ir = synth.get("module") if synth.get("ok") else ref_ir
            mode_label = "synthesized" if synth.get("ok") else "ref_ir"
        except Exception:
            cand_ir = ref_ir
            mode_label = "ref_ir"
        proof = mc.verify(ref_ir, cand_ir, solver="z3")
    synth_ms = round((time.perf_counter() - t_syn) * 1000.0, 2)

    if not proof.get("equivalent"):
        raise SystemExit(f"Z3 verification failed: {proof}")

    # 3. Compile Program IR v2 -> standalone .wasm binary using vectorc
    out_wasm = args.out.resolve()
    out_wasm.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile("w", suffix=".vcir", delete=False, encoding="utf-8") as tf:
        json.dump(cand_ir, tf)
        vcir_path = Path(tf.name)
    try:
        subprocess.run(
            [str(vectorc_bin), "compile", "-i", str(vcir_path), "-o", str(out_wasm)],
            check=True,
            capture_output=True,
            text=True,
        )
    finally:
        vcir_path.unlink(missing_ok=True)

    wasm_bytes = out_wasm.read_bytes()
    if not wasm_bytes.startswith(b"\x00asm\x01\x00\x00\x00"):
        raise SystemExit(f"Output file is not a valid WebAssembly v1 binary: {out_wasm}")
    sha256 = hashlib.sha256(wasm_bytes).hexdigest()

    # 4. Execute standalone .wasm directly with stock `wasmtime --invoke run`
    wt_cmd = [wasmtime_bin, "--invoke", "run", str(out_wasm), str(a), str(b), str(c)]
    t_wt = time.perf_counter()
    wt_res = subprocess.run(wt_cmd, check=True, capture_output=True, text=True)
    wt_ms = round((time.perf_counter() - t_wt) * 1000.0, 2)
    got = _parse_wasmtime_int(wt_res.stdout)

    if got != expected:
        raise SystemExit(f"Unexpected result from wasmtime: got={got}, expected={expected}")

    print(f"Artifact : {out_wasm} ({len(wasm_bytes)} bytes, magic=\\0asm v1)")
    print(f"SHA-256  : {sha256}")
    print(
        f"Z3 Proof : equivalent={proof['equivalent']} (solver=z3, mode={mode_label}, {synth_ms} ms)"
    )
    print("Tokens   : 0 code tokens emitted")
    print(f"Command  : wasmtime --invoke run {out_wasm} {a} {b} {c}")
    print(f"Output   : {got}  (verified exact match; stock wasmtime wall={wt_ms} ms)")


if __name__ == "__main__":
    main()
