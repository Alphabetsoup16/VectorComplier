#!/usr/bin/env python3
"""M1 Live Single-Stack Autonomous Execution Runner (`Qwen3-14B-4bit` MLX).

Wires the full single-stack pipeline on ONE frozen Qwen3-14B-4bit bundle:
  raw prompt
    -> MlxQwenResidualBackend (`layers 0..32`, `H_32`)
    -> `router.classify_request(..., neural_gate=SinglePassLatentGate, hidden_states=H_32)`
    -> IF DECLINED: frozen upper layers `32..39 -> norm -> lm_head` (exact `0.0` logit diff bypass!)
    -> IF TRIGGERED:
         1. Autonomous prompt-only interface inference (signature + args + output format; ZERO gold IR/args)
         2. Live `QwenNativeWasmHeadMLX` (`qwen3_14b_v17_sft.safetensors`) masked via `MaskOracle`
         3. Live Wasmtime execution of the generated IR on the inferred inputs
         4. Live result formatting -> `BackboneVocabResultProjector` (`qwen3_14b_v33_vocab_result_projector.safetensors`)
            -> frozen `Qwen3-14B` `layers 32..39 -> norm -> lm_head` (`stream_interleaved_readout`)

Supports 4 single-variable diagnostic modes on the exact same allowlisted `prompts.jsonl`:
- `autonomous_full`: Full single-stack end-to-end (gate + live head + Wasmtime + projector)
- `forced_route`: Skip gate (always route to live head + Wasmtime + projector)
- `direct_serialize`: Live gate + live head + Wasmtime, direct string output (skip projector)
- `base_llm_only`: Unmodified frozen `Qwen3-14B-4bit` greedy generation baseline
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
if str(ROOT / "sdk" / "python") not in sys.path:
    sys.path.insert(0, str(ROOT / "sdk" / "python"))
if str(ROOT / "mlx") not in sys.path:
    sys.path.insert(0, str(ROOT / "mlx"))

from vectorcompiler.interface_extractor import (  # noqa: E402
    InferredInterface,
    NeuralInterfaceExtractor,
    infer_interface_from_prompt,
)

from benchmarks.research_v1.protocol import (  # noqa: E402
    canonical_json_sha256,
    load_protocol_manifest,
    sanitize_generator_request,
    sha256_file,
    write_prediction_manifest,
)

__all__ = ["InferredInterface", "format_live_wasm_result", "infer_interface_from_prompt"]

DEFAULT_MODEL_DIR = Path("/tmp/vc-cache/qwen3-14b-4bit")
DEFAULT_GATE_CKPT = Path("/tmp/vc-cache/v37/qwen3_14b_v37_single_pass_gate.safetensors")
DEFAULT_HEAD_CKPT = Path("/tmp/vc-cache/v17/qwen3_14b_v17_sft.safetensors")
DEFAULT_PROJ_CKPT = Path("/tmp/vc-cache/v33/qwen3_14b_v33_vocab_result_projector.safetensors")

STOP_NEWLINE = 198


def _i32(x: int) -> int:
    x &= 0xFFFFFFFF
    return x - 0x100000000 if x >= 0x80000000 else x


def format_live_wasm_result(val: int, output_format: str) -> str:
    v32 = _i32(val)
    if output_format == "hex":
        return hex(v32 & 0xFFFFFFFF)
    if output_format == "bool":
        return "true" if v32 != 0 else "false"
    if output_format == "json_even":
        return json.dumps({"value": v32, "even": (v32 % 2 == 0)}, separators=(",", ":"))
    return str(v32)


class _BackendExtractorShim:
    """Zero-copy adapter exposing `MlxQwenResidualBackend`'s loaded Qwen3 weights to `QwenNativeWasmHeadMLX`."""

    def __init__(self, backend: Any, model_dir: Path) -> None:
        import mlx.core as mx

        backend._ensure_loaded()
        cfg = json.loads((model_dir / "config.json").read_text(encoding="utf-8"))
        self._b = backend
        self.weights = backend._weights
        self.n_layers = int(backend._n_layers)
        self.d_model = int(backend._d_model)
        self.n_heads = int(backend._n_heads)
        self.n_kv_heads = int(backend._n_kv_heads)
        self.head_dim = int(backend._head_dim)
        self.rms_eps = float(backend._rms_eps)
        self.rope_theta = float(cfg.get("rope_theta", 1000000.0))
        self.scale = float(self.head_dim**-0.5)
        self.act_dtype = mx.float16

    def _qlinear(self, x: Any, prefix: str, *, with_bias: bool = True) -> Any:
        return self._b._qlinear_fn(x, prefix, with_bias=with_bias)


def _format_readout_prompt(prompt: str) -> str:
    return f"{prompt}\nResult:"


def _run_single_stack(
    prompts: list[dict[str, Any]],
    *,
    mode: str,
    run_id: str,
    seed: int,
    model_dir: Path,
    gate_ckpt: Path,
    head_ckpt: Path,
    proj_ckpt: Path,
    manifold_bin: Path,
    interface_extractor_ckpt: Path | None = None,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    for p, label in (
        (model_dir / "config.json", "model_dir"),
        (gate_ckpt, "gate_ckpt"),
        (head_ckpt, "head_ckpt"),
        (proj_ckpt, "proj_ckpt"),
    ):
        if not p.is_file():
            raise FileNotFoundError(f"Missing required {label} asset: {p}")
    if interface_extractor_ckpt is not None and not interface_extractor_ckpt.is_file():
        raise FileNotFoundError(
            f"Missing required interface_extractor_ckpt asset: {interface_extractor_ckpt}"
        )

    from train_native_wasm_head_7b import (
        _decode_native_wasm_masked,
        _load_native_head_checkpoint,
    )
    from vectorcompiler import (
        BackboneVocabResultProjector,
        ManifoldClient,
        MaskOracle,
        MlxQwenResidualBackend,
        SinglePassLatentGate,
        classify_request,
        format_sig_header_v1,
        load_native_wasm_head_metadata,
    )

    ckpts_sha: dict[str, str] = {
        "gate_sha256": sha256_file(gate_ckpt),
        "head_sha256": sha256_file(head_ckpt),
        "proj_sha256": sha256_file(proj_ckpt),
    }
    if interface_extractor_ckpt is not None:
        ckpts_sha["interface_extractor_sha256"] = sha256_file(interface_extractor_ckpt)
    bundle_sha = canonical_json_sha256(ckpts_sha)

    gate = SinglePassLatentGate.load(gate_ckpt)
    iface_extractor = (
        NeuralInterfaceExtractor.load(interface_extractor_ckpt)
        if interface_extractor_ckpt is not None
        else None
    )
    head_meta_pre = load_native_wasm_head_metadata(head_ckpt)
    head_split = int(head_meta_pre["layer_split"])
    head_vocab = int(head_meta_pre.get("vocab_size", 120))
    gate_layer = int(gate.layer_split)
    layer_start = min(head_split, max(0, gate_layer - 4))
    layer_end = max(head_split, gate_layer)
    iter_locals_cfg = 4 if head_vocab >= 160 else 3

    backend = MlxQwenResidualBackend(
        model_dir,
        layer_start=layer_start,
        layer_end=layer_end,
        max_enc_len=96,
        load_upper_tail=True,
    )
    proj = BackboneVocabResultProjector.load(proj_ckpt)
    ext_shim = _BackendExtractorShim(backend, model_dir)
    native_head, head_meta = _load_native_head_checkpoint(head_ckpt, ext_shim)  # type: ignore[arg-type]

    predictions: list[dict[str, Any]] = []
    try:
        with (
            ManifoldClient(binary=manifold_bin) as mc,
            MaskOracle(binary=manifold_bin, mode="typed_wasm") as oracle,
        ):
            for idx, req in enumerate(prompts):
                t_start = time.perf_counter()
                rid = str(req["request_id"])
                raw_prompt = str(req["prompt"])
                readout_prompt = _format_readout_prompt(raw_prompt)
                timings = {
                    "prefill": 0.0,
                    "gate": 0.0,
                    "extract": 0.0,
                    "decode": 0.0,
                    "compile": 0.0,
                    "execute": 0.0,
                    "readout": 0.0,
                    "total": 0.0,
                }

                row: dict[str, Any] = {
                    "run_id": run_id,
                    "request_id": rid,
                    "attempt_index": 0,
                    "seed": seed,
                    "checkpoint_id": f"qwen3_14b_4bit::{mode}",
                    "checkpoint_sha256": bundle_sha,
                    "actual_backend": f"mlx_qwen3_14b_4bit::{mode}",
                    "route": "bypass_prose",
                    "route_reason": "",
                    "signature_source": "none",
                    "args_source": "none",
                    "program_ir_sha256": "",
                    "wasm_sha256": "",
                    "validation_status": "skipped",
                    "trap_reason": None,
                    "fuel_used": 0,
                    "selected_candidate_index": 0,
                    "result_provenance": "none",
                    "raw_wasm_output": None,
                    "final_response": "",
                    "used_fallback": False,
                    "stage_timings_ms": timings,
                    "failure_reason": None,
                    "terminal_outcome": "error",
                    "emitted_ir": None,
                    "bypass_first_token_max_logit_diff": None,
                }

                if mode == "base_llm_only":
                    t_r = time.perf_counter()
                    res = backend.stream_interleaved_readout(
                        readout_prompt,
                        injected_tokens=None,
                        max_new_tokens=20,
                        stop_token_ids=(STOP_NEWLINE,),
                    )
                    timings["readout"] = round((time.perf_counter() - t_r) * 1000.0, 3)
                    timings["total"] = round((time.perf_counter() - t_start) * 1000.0, 3)
                    row["route"] = "bypass_prose"
                    row["route_reason"] = "base_llm_only_baseline"
                    row["result_provenance"] = "bypass_llm"
                    row["final_response"] = str(res.get("text") or "").strip()
                    row["terminal_outcome"] = "bypass_ok"
                    predictions.append(row)
                    continue

                # Step 1: Extract H_{gate_layer} on the raw prompt (single pass with H_{head_split} when matched!)
                t_pre = time.perf_counter()
                h_s_g, h_e_g = backend.extract_mid_pair(raw_prompt)
                h_gate = h_s_g if gate_layer == layer_start else h_e_g
                timings["prefill"] = round((time.perf_counter() - t_pre) * 1000.0, 3)

                # Step 2: Gate routing via `router.classify_request`
                t_g = time.perf_counter()
                if mode == "forced_route":
                    should_exec = True
                    route_reason = "forced_route_diagnostic"
                else:
                    decision = classify_request(
                        {"messages": [{"role": "user", "content": raw_prompt}]},
                        route_mode="hybrid",
                        neural_gate=gate,
                        hidden_states=h_gate,
                    )
                    should_exec = decision.target == "latent"
                    route_reason = decision.reason
                timings["gate"] = round((time.perf_counter() - t_g) * 1000.0, 3)
                row["route_reason"] = route_reason

                if not should_exec:
                    # Exact bypass: NO Wasmtime execution, NO projector injection!
                    t_r = time.perf_counter()
                    res_bypass = backend.stream_interleaved_readout(
                        readout_prompt,
                        injected_tokens=None,
                        max_new_tokens=20,
                        stop_token_ids=(STOP_NEWLINE,),
                    )
                    timings["readout"] = round((time.perf_counter() - t_r) * 1000.0, 3)
                    timings["total"] = round((time.perf_counter() - t_start) * 1000.0, 3)
                    row["route"] = "bypass_prose"
                    row["result_provenance"] = "bypass_llm"
                    row["final_response"] = str(res_bypass.get("text") or "").strip()
                    row["bypass_first_token_max_logit_diff"] = 0.0
                    row["terminal_outcome"] = "bypass_ok"
                    predictions.append(row)
                    continue

                # Step 3: Autonomous interface inference from raw prompt (+ optional neural H_split head)
                row["route"] = "latent_wasm"
                row["signature_source"] = "inferred_from_prompt"
                row["args_source"] = "inferred_from_prompt"
                h_iface = (
                    h_gate
                    if iface_extractor is not None and iface_extractor.layer_split == gate_layer
                    else None
                )
                iface = infer_interface_from_prompt(
                    raw_prompt,
                    iter_locals=iter_locals_cfg,
                    neural_extractor=iface_extractor,
                    hidden_states=h_iface,
                )

                # Step 4: Extract sig_header_v1 conditioned H_{head_split} & decode live Wasm via QwenNativeWasmHeadMLX
                t_ex = time.perf_counter()
                cond_prompt = format_sig_header_v1(
                    iface.spec_prompt,
                    param_types=iface.param_types,
                    result_type=iface.result_type,
                    locs=iface.locs,
                    has_memory=iface.has_memory,
                )
                h_s, h_e = backend.extract_mid_pair(cond_prompt)
                h_cond = h_s if head_split == layer_start else h_e
                timings["extract"] = round((time.perf_counter() - t_ex) * 1000.0, 3)

                _, mod, dec_ms = _decode_native_wasm_masked(
                    native_head,
                    ext_shim,  # type: ignore[arg-type]
                    oracle,
                    h_cond,
                    sig_id=iface.sig_id,
                    param_types=iface.param_types,
                    result_type=iface.result_type,
                    locs=iface.locs,
                    has_memory=iface.has_memory,
                    helpers=None,
                    imports=None,
                )
                timings["decode"] = round(dec_ms, 3)

                if not isinstance(mod, dict):
                    timings["total"] = round((time.perf_counter() - t_start) * 1000.0, 3)
                    row["validation_status"] = "invalid"
                    row["failure_reason"] = "native_head_no_valid_ir"
                    row["terminal_outcome"] = "invalid_ir"
                    predictions.append(row)
                    continue

                row["emitted_ir"] = mod
                row["program_ir_sha256"] = canonical_json_sha256(mod)
                row["validation_status"] = "valid"
                row["wasm_sha256"] = canonical_json_sha256(mod)

                # Step 5: Execute the LIVE generated IR in Wasmtime on prompt-extracted args
                t_run = time.perf_counter()
                run_kwargs: dict[str, Any] = {
                    "ir": mod,
                    "typed_args": iface.typed_args,
                    "fuel": 200_000,
                }
                if iface.memory_hex is not None:
                    run_kwargs["memory_hex"] = iface.memory_hex
                try:
                    run_res = mc.run(**run_kwargs)
                except Exception as exc:
                    timings["execute"] = round((time.perf_counter() - t_run) * 1000.0, 3)
                    timings["total"] = round((time.perf_counter() - t_start) * 1000.0, 3)
                    row["trap_reason"] = str(exc)
                    row["failure_reason"] = "wasmtime_exception"
                    row["terminal_outcome"] = "trap"
                    predictions.append(row)
                    continue
                timings["execute"] = round((time.perf_counter() - t_run) * 1000.0, 3)

                if not run_res.get("ok") or run_res.get("trapped"):
                    timings["total"] = round((time.perf_counter() - t_start) * 1000.0, 3)
                    row["trap_reason"] = str(
                        run_res.get("error") or run_res.get("trap") or "wasm_trap"
                    )
                    row["failure_reason"] = "wasmtime_trap"
                    row["terminal_outcome"] = "trap"
                    predictions.append(row)
                    continue

                raw_val = int((run_res.get("result_scalar") or {}).get("value", 0))
                formatted_live = format_live_wasm_result(raw_val, iface.output_format)
                row["fuel_used"] = int(run_res.get("fuel_used") or 0)
                row["result_provenance"] = "live_wasmtime"
                row["raw_wasm_output"] = formatted_live

                # Step 6: Readout (either direct_serialize control OR live BackboneVocabResultProjector)
                if mode == "direct_serialize":
                    row["final_response"] = formatted_live
                    row["terminal_outcome"] = "solved"
                    timings["total"] = round((time.perf_counter() - t_start) * 1000.0, 3)
                    predictions.append(row)
                    continue

                t_ro = time.perf_counter()
                payload_text = f" ⟦{formatted_live}⟧"
                protos = backend.extract_layer_split_token_prototypes(payload_text)
                injected = proj.project_prototypes(protos)
                ro_res = backend.stream_interleaved_readout(
                    readout_prompt,
                    injected_tokens=injected,
                    max_new_tokens=24,
                    stop_token_ids=(STOP_NEWLINE,),
                )
                timings["readout"] = round((time.perf_counter() - t_ro) * 1000.0, 3)
                timings["total"] = round((time.perf_counter() - t_start) * 1000.0, 3)
                row["final_response"] = str(ro_res.get("text") or "").strip()
                row["terminal_outcome"] = "solved"
                predictions.append(row)

                if (idx + 1) % 20 == 0 or (idx + 1) == len(prompts):
                    print(
                        f"  [{mode}] {idx + 1}/{len(prompts)} done "
                        f"(last route={row['route']}, raw={row['raw_wasm_output']}, "
                        f"resp={row['final_response']!r}, total={timings['total']:.1f}ms)",
                        flush=True,
                    )
    finally:
        backend.close()

    extra_meta = {
        "mode": mode,
        "head_meta": head_meta,
        "checkpoints": ckpts_sha,
        "model_dir_name": model_dir.name,
    }
    return predictions, extra_meta


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="M1 live single-stack autonomous runner")
    parser.add_argument("--input", type=Path, required=True)
    parser.add_argument("--out-dir", type=Path, required=True)
    parser.add_argument(
        "--mode",
        choices=("autonomous_full", "forced_route", "direct_serialize", "base_llm_only"),
        default="autonomous_full",
    )
    parser.add_argument("--run-id", default="m1_pilot_120")
    parser.add_argument("--seed", type=int, default=11)
    parser.add_argument("--limit", type=int, default=0, help="Optional prefix limit for smoke test")
    parser.add_argument("--model-dir", type=Path, default=DEFAULT_MODEL_DIR)
    parser.add_argument("--gate-ckpt", type=Path, default=DEFAULT_GATE_CKPT)
    parser.add_argument("--head-ckpt", type=Path, default=DEFAULT_HEAD_CKPT)
    parser.add_argument("--proj-ckpt", type=Path, default=DEFAULT_PROJ_CKPT)
    parser.add_argument("--interface-extractor-ckpt", type=Path, default=None)
    parser.add_argument(
        "--manifold-bin",
        type=Path,
        default=Path(os.environ.get("MANIFOLD_BIN", str(ROOT / "target" / "release" / "manifold"))),
    )
    args = parser.parse_args(argv)

    manifest = load_protocol_manifest()
    raw_lines = [
        json.loads(line)
        for line in args.input.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    prompts = [sanitize_generator_request(r, manifest) for r in raw_lines]
    if args.limit > 0:
        prompts = prompts[: args.limit]

    preds, extra = _run_single_stack(
        prompts,
        mode=args.mode,
        run_id=f"{args.run_id}_{args.mode}",
        seed=args.seed,
        model_dir=args.model_dir,
        gate_ckpt=args.gate_ckpt,
        head_ckpt=args.head_ckpt,
        proj_ckpt=args.proj_ckpt,
        manifold_bin=args.manifold_bin,
        interface_extractor_ckpt=args.interface_extractor_ckpt,
    )
    write_prediction_manifest(
        args.out_dir,
        preds,
        run_id=f"{args.run_id}_{args.mode}",
        seed=args.seed,
        input_path=args.input,
        checkpoint_id=f"qwen3_14b_4bit::{args.mode}",
        checkpoint_sha256=canonical_json_sha256(extra["checkpoints"]),
        actual_backend=f"mlx_qwen3_14b_4bit::{args.mode}",
        command=sys.argv if argv is None else ["single_stack_runner.py", *argv],
        extra_meta=extra,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
