"""Offline Direct Arena v3 inference shared by the SDK and the local worker."""

from __future__ import annotations

import hashlib
import json
import math
import struct
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from . import __version__
from .arena_consensus import ARENA_DIRECT_V3_PUBLIC_RELEASE as RELEASE
from .arena_consensus import load_arena_direct_v3_consensus
from .arena_direct_v2 import _SLOT_PFX
from .arena_direct_v3 import bind_direct_v3_literals, direct_v3_to_arena_micro_ir
from .arena_micro_ir import (
    MAX_OUT_ELEMS,
    ArenaMicroIRSpec,
    _f32_round,
    lower_arena_micro_ir_module,
    run_arena_micro_ir_wasm,
)
from .client import ManifoldClient

_MODEL = "exec-14b"
_MANIFEST_SHA = "6fffd7bb4eebbf60045043e67c1bf8724fd19fadcc509e6db561a0c6ecb28ce6"
_FILES = ("config.json", "tokenizer.json", "tokenizer_config.json", "model.safetensors.index.json")
_SETUP = "Install vectorcompiler[torch] and run 'manifold models pull exec-14b' first"


def _paths(download: bool = False) -> tuple[Path, Path]:
    try:
        from huggingface_hub import snapshot_download  # type: ignore[import-not-found]
    except ImportError as exc:
        raise RuntimeError(_SETUP) from exc

    def snapshot(repo: str, revision: str, files: list[str]) -> Path:
        return Path(
            snapshot_download(
                repo, revision=revision, allow_patterns=files, local_files_only=not download
            )
        )

    names = [h["file"] for h in RELEASE["heads"]]
    heads = snapshot(RELEASE["repo_id"], RELEASE["hf_revision"], [RELEASE["manifest_file"], *names])
    manifest = heads / RELEASE["manifest_file"]
    if hashlib.sha256(manifest.read_bytes()).hexdigest() != _MANIFEST_SHA:
        raise ValueError("Unexpected exec-14b manifest. Restore the pinned revision.")
    for h in RELEASE["heads"]:
        path = heads / h["file"]
        if path.stat().st_size != h["bytes"] or (
            download and hashlib.sha256(path.read_bytes()).hexdigest() != h["sha256"]
        ):
            raise ValueError("Damaged exec-14b checkpoint")
    base = snapshot(
        RELEASE["model_id"], RELEASE["backbone_revision"], [*_FILES, "model-*.safetensors"]
    )
    index = json.loads((base / _FILES[-1]).read_text())
    if not all((base / f).is_file() for f in (*_FILES, *set(index["weight_map"].values()))):
        raise FileNotFoundError(_SETUP)
    return manifest, base


def installed() -> bool:
    try:
        _paths()
    except (OSError, RuntimeError):
        return False
    return True


def _number(x: Any, kind: str) -> bool:
    if kind == "f32":
        return type(x) in (float, int) and abs(x) <= 3.4028234663852886e38
    return type(x) is int and (0 <= x <= 255 if kind == "u8" else -(2**31) <= x < 2**31)


def _check_prompt(prompt: str) -> None:
    if not isinstance(prompt, str) or not prompt.strip() or len(prompt) > 512:
        raise ValueError("Provide a nonempty array task of at most 512 characters")


def _check_input(values: Any, s0: Any, kind: str | None = None) -> None:
    if (
        not isinstance(values, list)
        or len(values) > MAX_OUT_ELEMS
        or not all(_number(v, kind or "f32") for v in values)
    ):
        raise ValueError(f"Expected up to {MAX_OUT_ELEMS} finite {kind or 'numeric'} elements")
    if s0 is not None and not _number(s0, "i32" if kind in ("i32", "u8") else "f32"):
        raise ValueError("Invalid scalar s0 for this program")


def validate_request(req: dict[str, Any]) -> None:
    _check_prompt(req.get("prompt", ""))
    kind = req.get("elem_type")
    if kind not in (None, "i32", "u8", "f32"):
        raise ValueError("Expected elem_type i32, u8 or f32")
    _check_input(req.get("input"), req.get("s0"), kind)
    cases = req.get("cases", [])
    if not isinstance(cases, list) or len(cases) > 32:
        raise ValueError("Expected up to 32 independent cases")
    seen = [(req["input"], req.get("s0"))]
    for c in cases:
        if not isinstance(c, dict) or set(c) - {"input", "s0", "expect"} or "expect" not in c:
            raise ValueError("Use cases with input, optional s0 and expect")
        _check_input(c.get("input"), c.get("s0"), kind)
        expected = c["expect"]
        _check_input(expected if isinstance(expected, list) else [expected], None)
        key = (c["input"], c.get("s0"))
        if (c.get("s0") is None) != (req.get("s0") is None):
            raise ValueError("Include s0 consistently in the input and every case")
        if key in seen:
            raise ValueError("Use distinct cases excluding the requested input")
        seen.append(key)


def _typed_expectation(spec: ArenaMicroIRSpec, expected: Any) -> Any:
    """Round only declared f32 outputs, preserving exact integer and shape checks."""
    if spec.output_mode == "scalar" and spec.ret_type == "f32" and not isinstance(expected, list):
        return _f32_round(expected)
    if isinstance(expected, list):
        if spec.output_mode == "slice" and spec.out_elem_type == "f32":
            return [_f32_round(v) for v in expected]
        if spec.output_mode == "record" and len(expected) == len(spec.record_types):
            return [_f32_round(v) if t == "f32" else v for v, t in zip(expected, spec.record_types)]
    return expected


@dataclass(frozen=True)
class ArenaProgram:
    """An accepted candidate. Execution still requires independent checks."""

    spec: ArenaMicroIRSpec
    ir: dict[str, Any]

    def wasm(self) -> bytes:
        from .native_accel import AccelBackend

        return AccelBackend().compile_wasm(self.ir)

    def _run(
        self, client: ManifoldClient, values: list[int | float], s0: int | float | None
    ) -> Any:
        s = self.spec
        _check_input(values, s0, s.elem_type)
        if (s0 is not None) != bool(s.n_scalars):
            raise ValueError(f"Predicted program expects {s.n_scalars} scalar(s) after the array")
        out = run_arena_micro_ir_wasm(client, self.ir, s, values, 0 if s0 is None else s0)
        if not out["ok"] or not out["isolation_ok"]:
            raise RuntimeError("Wasm execution or memory isolation failed")
        ret = out["ret"]
        if s.output_mode == "scalar":
            result = ret
        else:
            if s.output_mode == "slice":
                if not 0 <= ret <= MAX_OUT_ELEMS:
                    raise RuntimeError("Invalid slice length")
                types = (s.out_elem_type,) * ret
            elif s.output_mode == "record":
                types = s.record_types
            else:
                types = ("i32", "i32")
            result = list(
                struct.unpack(
                    "<" + "".join({"i32": "i", "f32": "f", "u8": "B"}[t] for t in types),
                    out["out_bytes"],
                )
            )
        if not all(math.isfinite(v) for v in (result if isinstance(result, list) else [result])):
            raise RuntimeError("Non-finite Wasm result")
        return result

    def run(self, values: list[int | float], *, s0: int | float | None = None) -> Any:
        with ManifoldClient() as client:
            return self._run(client, values, s0)


class ExecutionModel:
    """Pinned Qwen3-14B prompt-only consensus. Downloads require explicit pull."""

    def __init__(self, tokenizer: Any, backbone: Any, runner: Any) -> None:
        self._tokenizer, self._backbone, self._runner = tokenizer, backbone, runner

    @staticmethod
    def pull() -> None:
        """Populate the shared Hugging Face cache (~30 GB)."""
        _paths(download=True)

    @classmethod
    def from_pretrained(cls, name: str = _MODEL, *, device: str | None = None) -> ExecutionModel:
        if name != _MODEL:
            raise ValueError("ExecutionModel supports exec-14b")
        try:
            manifest, base = _paths()
            import torch
            from transformers import AutoModel, AutoTokenizer  # type: ignore[import-not-found]
        except (ImportError, OSError) as exc:
            raise RuntimeError(_SETUP) from exc
        device = device or (
            "cuda"
            if torch.cuda.is_available()
            else "mps"
            if torch.backends.mps.is_available()
            else "cpu"
        )
        runner, _ = load_arena_direct_v3_consensus(manifest, device=device)
        tok = AutoTokenizer.from_pretrained(base, local_files_only=True)
        backbone = (
            AutoModel.from_pretrained(
                base,
                local_files_only=True,
                dtype=torch.bfloat16,
                use_safetensors=True,
                attn_implementation="sdpa",
            )
            .requires_grad_(False)
            .eval()
            .to(device)
        )
        return cls(tok, backbone, runner)

    def compile(self, prompt: str) -> ArenaProgram | None:
        """Return None on abstention. No examples or input values enter prediction."""
        return self._predict(prompt)[0]

    def _predict(self, prompt: str) -> tuple[ArenaProgram | None, dict[str, Any]]:
        import torch

        _check_prompt(prompt)
        enc = self._tokenizer(prompt, return_tensors="pt").to(self._backbone.device)
        if enc["input_ids"].shape[1] > 192:
            raise ValueError("Prompt exceeds 192 tokens. Shorten it without dropping constraints.")
        with torch.inference_mode():
            states = self._backbone(**enc, output_hidden_states=True, use_cache=False).hidden_states
            taps = torch.stack([states[i] for i in RELEASE["layer_indices"]], dim=1).float()
            del states
            op = RELEASE["pinned_operating_point"]
            pred = self._runner.decode_consensus_fast(
                taps,
                ~enc["attention_mask"].bool(),
                prompt=prompt,
                **{k: v for k, v in op.items() if k not in ("policy_name", "dtype")},
            )
        if pred["abstained"]:
            step = pred.get("early_exit_step")
            stop = {"reason": pred.get("stop_reason", "consensus_abstained")}
            if step and 1 <= step <= len(_SLOT_PFX):
                stop.update(step=step, decision=_SLOT_PFX[step - 1])
            return None, stop
        p = pred["program"]
        spec = direct_v3_to_arena_micro_ir(p, bind_direct_v3_literals(prompt, p, p.elem_type))
        return ArenaProgram(spec, lower_arena_micro_ir_module(spec)), {}

    def execute(
        self,
        prompt: str,
        input: list[int | float],
        *,
        s0: int | float | None = None,
        elem_type: str | None = None,
        cases: list[dict[str, Any]] | None = None,
    ) -> dict[str, Any]:
        """Compile once, check supplied examples, then run the requested array."""
        checks = [] if cases is None else cases
        validate_request(dict(prompt=prompt, input=input, s0=s0, elem_type=elem_type, cases=checks))
        program, stop = self._predict(prompt)
        report = dict(
            model=_MODEL,
            sdk_version=__version__,
            path="prompt_only",
            revision=RELEASE["hf_revision"],
            backbone=RELEASE["backbone_revision"],
            policy=RELEASE["pinned_operating_point"]["policy_name"],
            verified=False,
            code_tokens=0,
            abstained=program is None,
        )
        if program is None:
            return dict(report, **stop)
        if elem_type is not None and elem_type != program.spec.elem_type:
            raise ValueError(
                f"Expected {elem_type}, predicted {program.spec.elem_type}. No program executed."
            )
        if program.spec.elem_type == "f32" and checks:
            # Different JSON numbers may represent the very same Wasm input.
            keys = set()
            for values, scalar in [(input, s0), *((c["input"], c.get("s0")) for c in checks)]:
                key = struct.pack("<" + "f" * len(values), *values), struct.pack("<f", scalar or 0)
                if key in keys:
                    raise ValueError("Use distinct cases after f32 rounding")
                keys.add(key)
        with ManifoldClient() as client:
            for case in checks:
                expected = _typed_expectation(program.spec, case["expect"])
                if program._run(client, case["input"], case.get("s0")) != expected:
                    raise ValueError("Rejected neural candidate. Failed independent examples")
            result = program._run(client, input, s0)
        return dict(
            report,
            result=result,
            cases_passed=len(checks),
            elem_type=program.spec.elem_type,
            output_mode=program.spec.output_mode,
        )
