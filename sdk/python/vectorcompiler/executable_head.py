"""`v30` drop-in universal executable head specification, header inspector, and attachment API.

Zero heavy runtime dependencies (pure stdlib + optional numpy/gate/projector loaders) so
frontier serving stacks (`vLLM`, `SGLang`, `MLX`) can validate and attach VectorCompiler
executable heads identically across backbone families.
"""

from __future__ import annotations

import json
import math
from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from .router import RouteDecision, classify_request

_SAFETENSORS_DTYPE_BYTES: dict[str, int] = {
    "BOOL": 1,
    "U8": 1,
    "I8": 1,
    "F8_E4M3": 1,
    "F8_E5M2": 1,
    "I16": 2,
    "U16": 2,
    "F16": 2,
    "BF16": 2,
    "I32": 4,
    "U32": 4,
    "F32": 4,
    "I64": 8,
    "U64": 8,
    "F64": 8,
}
_VALID_TAP_DTYPES = frozenset(("f16", "bf16", "f32"))


@dataclass(frozen=True, slots=True)
class CheckpointHeaderInfo:
    """Zero-allocation `.safetensors` header summary."""

    path: str
    arch: str
    param_count: int
    tensor_count: int
    file_bytes: int
    dtypes: tuple[str, ...]
    metadata: dict[str, str]

    def to_dict(self) -> dict[str, Any]:
        return {
            "path": self.path,
            "arch": self.arch,
            "param_count": self.param_count,
            "tensor_count": self.tensor_count,
            "file_bytes": self.file_bytes,
            "size_mb": round(self.file_bytes / (1024 * 1024), 3),
            "dtypes": list(self.dtypes),
            "metadata": dict(self.metadata),
        }


def inspect_checkpoint_header(path: str | Path) -> CheckpointHeaderInfo:
    """Read only the JSON header of a `.safetensors` file (no tensor allocation)."""
    src = Path(path)
    if not src.is_file():
        raise FileNotFoundError(f"missing safetensors file: {src}")
    file_bytes = src.stat().st_size
    with src.open("rb") as fh:
        raw_len = fh.read(8)
        if len(raw_len) != 8:
            raise ValueError(f"truncated safetensors header: {src}")
        hdr_len = int.from_bytes(raw_len, "little")
        hdr = json.loads(fh.read(hdr_len).decode("utf-8"))
    meta = {str(k): str(v) for k, v in (hdr.get("__metadata__") or {}).items()}
    param_count = 0
    tensor_count = 0
    dtype_set: set[str] = set()
    for name, info in hdr.items():
        if name == "__metadata__":
            continue
        tensor_count += 1
        dt = str(info.get("dtype", "F32"))
        dtype_set.add(dt)
        if dt not in _SAFETENSORS_DTYPE_BYTES:
            raise ValueError(f"unknown safetensors dtype {dt!r} for tensor {name!r}")
        shape = [int(d) for d in info.get("shape") or []]
        numel = math.prod(shape) if shape else 1
        param_count += numel
    return CheckpointHeaderInfo(
        path=src.name,
        arch=meta.get("arch", "unknown"),
        param_count=param_count,
        tensor_count=tensor_count,
        file_bytes=file_bytes,
        dtypes=tuple(sorted(dtype_set)),
        metadata=meta,
    )


@dataclass(frozen=True, slots=True)
class ExecutableHeadSpec:
    """Validated manifest describing a complete drop-in executable modality bundle."""

    spec_version: int
    head_id: str
    description: str
    backbone: dict[str, Any]
    components: dict[str, dict[str, Any]]
    runtime_contract: dict[str, Any]
    parameter_budget: dict[str, Any]
    verified_benchmarks: dict[str, str]

    def validate(self) -> None:
        if self.spec_version != 1:
            raise ValueError(f"unsupported spec_version {self.spec_version!r} (expected 1)")
        if not self.head_id or len(self.head_id) < 3:
            raise ValueError("head_id must be at least 3 characters")
        n_layers = int(self.backbone["n_layers"])
        layer_split = int(self.backbone["layer_split"])
        if not (0 < layer_split < n_layers):
            raise ValueError(f"layer_split ({layer_split}) must satisfy 0 < split < {n_layers}")
        if str(self.backbone["tap_dtype"]) not in _VALID_TAP_DTYPES:
            raise ValueError(f"invalid tap_dtype {self.backbone['tap_dtype']!r}")
        if "gate" not in self.components or "wasm_head" not in self.components:
            raise ValueError("components must include both `gate` and `wasm_head`")
        sum_params = 0
        for comp_name, comp in self.components.items():
            pc = int(comp["param_count"])
            if pc <= 0:
                raise ValueError(f"component {comp_name!r} param_count must be > 0, got {pc}")
            sum_params += pc
        declared = int(self.parameter_budget["total_head_params"])
        if declared != sum_params:
            raise ValueError(
                f"parameter_budget.total_head_params ({declared}) != sum of components ({sum_params})"
            )
        bb_params = int(self.parameter_budget["backbone_params"])
        if bb_params <= 0:
            raise ValueError("backbone_params must be > 0")
        expected_pct = (100.0 * float(declared)) / float(bb_params)
        declared_pct = float(self.parameter_budget["pct_of_backbone"])
        if abs(expected_pct - declared_pct) > 0.05:
            raise ValueError(
                f"pct_of_backbone ({declared_pct}) diverges from computed {expected_pct:.4f}"
            )
        if self.runtime_contract.get("wire_protocol") != "latent_bin_v1":
            raise ValueError("runtime_contract.wire_protocol must be 'latent_bin_v1'")
        if self.runtime_contract.get("zero_code_tokens") is not True:
            raise ValueError("runtime_contract.zero_code_tokens must be true")

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> ExecutableHeadSpec:
        spec = cls(
            spec_version=int(data["spec_version"]),
            head_id=str(data["head_id"]),
            description=str(data.get("description", "")),
            backbone=dict(data["backbone"]),
            components={str(k): dict(v) for k, v in dict(data["components"]).items()},
            runtime_contract=dict(data["runtime_contract"]),
            parameter_budget=dict(data["parameter_budget"]),
            verified_benchmarks={
                str(k): str(v) for k, v in dict(data["verified_benchmarks"]).items()
            },
        )
        spec.validate()
        return spec

    @classmethod
    def from_file(cls, path: str | Path) -> ExecutableHeadSpec:
        raw = json.loads(Path(path).read_text(encoding="utf-8"))
        return cls.from_dict(raw)

    def to_dict(self) -> dict[str, Any]:
        return {
            "spec_version": self.spec_version,
            "head_id": self.head_id,
            "description": self.description,
            "backbone": dict(self.backbone),
            "components": {k: dict(v) for k, v in self.components.items()},
            "runtime_contract": dict(self.runtime_contract),
            "parameter_budget": dict(self.parameter_budget),
            "verified_benchmarks": dict(self.verified_benchmarks),
        }

    def summary(self) -> str:
        bb = self.backbone
        pb = self.parameter_budget
        comps = ", ".join(sorted(self.components))
        return (
            f"{self.head_id} ({bb['source_model']}, split={bb['layer_split']}/{bb['n_layers']}, "
            f"d={bb['d_model']}, {pb['total_head_params']:,} params / {pb['pct_of_backbone']:.3f}% "
            f"of backbone, {pb['total_size_mb']:.2f} MB, components=[{comps}])"
        )


class ExecutableHeadBundle:
    """Unified drop-in bundle binding spec + optional live gate, projector, backend, and tap."""

    def __init__(
        self,
        spec: ExecutableHeadSpec,
        *,
        gate: Any | None = None,
        projector: Any | None = None,
        backend: Any | None = None,
        engine_tap: Any | None = None,
    ) -> None:
        self.spec = spec
        self.gate = gate
        self.projector = projector
        self.backend = backend
        self.engine_tap = engine_tap

    def classify_and_route(
        self,
        req: Mapping[str, Any],
        hidden_states: Any | None = None,
        *,
        headers: Mapping[str, str] | None = None,
    ) -> RouteDecision:
        """Route via attached neural gate when available, falling back cleanly to hybrid rules."""
        return classify_request(
            req,
            route_mode="hybrid",
            headers=headers,
            neural_gate=self.gate,
            hidden_states=hidden_states,
        )

    def readiness_report(self) -> dict[str, Any]:
        return {
            "head_id": self.spec.head_id,
            "backbone": self.spec.backbone["source_model"],
            "layer_split": self.spec.backbone["layer_split"],
            "total_head_params": self.spec.parameter_budget["total_head_params"],
            "pct_of_backbone": self.spec.parameter_budget["pct_of_backbone"],
            "attached": {
                "gate": self.gate is not None,
                "projector": self.projector is not None,
                "backend": self.backend is not None,
                "engine_tap": self.engine_tap is not None,
            },
            "components_declared": sorted(self.spec.components),
        }


def attach_executable_head(
    spec_path: str | Path,
    *,
    gate_weights: str | Path | None = None,
    projector_weights: str | Path | None = None,
    backend: Any | None = None,
    engine_tap: Any | None = None,
) -> ExecutableHeadBundle:
    """Validate an `executable_head_spec_v1` manifest and attach optional live components."""
    spec = ExecutableHeadSpec.from_file(spec_path)
    gate_obj: Any | None = None
    proj_obj: Any | None = None
    if gate_weights is not None:
        from .latent_gate import SinglePassLatentGate

        gate_obj = SinglePassLatentGate.load(gate_weights)
    if projector_weights is not None:
        from .latent_gate import AlignedResultProjector

        proj_obj = AlignedResultProjector.load(projector_weights)
    return ExecutableHeadBundle(
        spec,
        gate=gate_obj,
        projector=proj_obj,
        backend=backend,
        engine_tap=engine_tap,
    )
