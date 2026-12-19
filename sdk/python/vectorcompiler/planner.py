"""Hierarchical multi-function latent planner (`v22`, Era 2).

Coordinates a high-level `ModuleOutline` (function signatures + acyclic call graph) over
shared LLM residual states (`H_split`), synthesizing independent functions in parallel
wavefront levels via `ThreadPoolExecutor` and linking/verifying them into a single
multi-function WebAssembly binary via `ManifoldClient.plan_module`.
"""

from __future__ import annotations

import concurrent.futures
from collections import deque
from collections.abc import Callable
from dataclasses import dataclass, field
from typing import Any

from .client import ManifoldClient, ManifoldError


@dataclass(frozen=True)
class PlannedFuncSpec:
    """Declarative specification for one function inside a `ModuleOutline`."""

    name: str
    params: tuple[str, ...] = ("i32",)
    result: str = "i32"
    locals: tuple[str, ...] = ()
    depends_on: tuple[str, ...] = ()
    prompt: str | None = None
    io: str | None = None
    cases: list[list[Any]] | None = None
    typed_cases: list[dict[str, Any]] | None = None
    ir: dict[str, Any] | None = None
    ref_ir: dict[str, Any] | None = None
    effect: str = "pure"

    def to_plan_dict(self, *, override_ir: dict[str, Any] | None = None) -> dict[str, Any]:
        """Serialize into a JSON-compatible `ModulePlan` function entry."""
        entry: dict[str, Any] = {
            "name": self.name,
            "params": list(self.params),
            "result": self.result,
            "locals": list(self.locals),
            "depends_on": list(self.depends_on),
            "effect": self.effect,
        }
        if self.prompt is not None:
            entry["prompt"] = self.prompt
        if self.io is not None:
            entry["io"] = self.io
        if self.cases is not None:
            entry["cases"] = self.cases
        if self.typed_cases is not None:
            entry["typed_cases"] = self.typed_cases
        ir_eff = override_ir if override_ir is not None else self.ir
        if ir_eff is not None:
            entry["ir"] = ir_eff
        if self.ref_ir is not None:
            entry["ref_ir"] = self.ref_ir
        return entry


@dataclass(frozen=True)
class ModuleOutline:
    """Top-level multi-function latent module outline scheduled by wavefront depth."""

    export_name: str
    functions: tuple[PlannedFuncSpec, ...]
    module_prompt: str | None = None
    memory_pages: int | None = None
    allow_arena: bool = False
    imports: tuple[dict[str, Any], ...] = ()
    root: str | None = None
    root_body: list[dict[str, Any]] | None = None
    end_to_end_cases: list[list[Any]] = field(default_factory=list)
    end_to_end_typed_cases: list[dict[str, Any]] = field(default_factory=list)
    emit_component: bool = False
    component_package: str | None = None
    component_interface: str | None = None


def compute_wavefront_levels(functions: tuple[PlannedFuncSpec, ...]) -> list[list[PlannedFuncSpec]]:
    """Group functions into acyclic parallel wavefront levels using Kahn's algorithm."""
    if not functions:
        raise ValueError("ModuleOutline.functions must be non-empty")
    by_name: dict[str, int] = {}
    for idx, fn in enumerate(functions):
        if fn.name in by_name:
            raise ValueError(f"Duplicate function name `{fn.name}` in ModuleOutline")
        by_name[fn.name] = idx

    n = len(functions)
    indeg = [0] * n
    dependents: list[list[int]] = [[] for _ in range(n)]
    for idx, fn in enumerate(functions):
        seen: set[str] = set()
        for dep in fn.depends_on:
            if dep not in by_name:
                raise ValueError(f"Function `{fn.name}` depends on unknown function `{dep}`")
            dep_idx = by_name[dep]
            if dep_idx == idx:
                raise ValueError(f"Self-dependency cycle on `{fn.name}`")
            if dep not in seen:
                seen.add(dep)
                indeg[idx] += 1
                dependents[dep_idx].append(idx)

    ready: deque[int] = deque(sorted(i for i in range(n) if indeg[i] == 0))
    levels: list[list[PlannedFuncSpec]] = []
    visited = 0
    while ready:
        wave_idx = sorted(ready)
        ready.clear()
        visited += len(wave_idx)
        levels.append([functions[i] for i in wave_idx])
        next_idx: list[int] = []
        for u in wave_idx:
            for v in dependents[u]:
                indeg[v] -= 1
                if indeg[v] == 0:
                    next_idx.append(v)
        for v in sorted(next_idx):
            ready.append(v)

    if visited != n:
        raise ValueError(f"Cycle detected in ModuleOutline call graph ({visited}/{n} visited)")
    return levels


FuncSynthesizer = Callable[
    [PlannedFuncSpec, Any, list[dict[str, Any]], int],
    dict[str, Any] | None,
]


class HierarchicalLatentPlanner:
    """Coordinate shared hidden-state encoding, wavefront synthesis, and verified Wasm linking."""

    def __init__(
        self,
        client: ManifoldClient,
        *,
        backend: Any = None,
        func_synthesizer: FuncSynthesizer | None = None,
        max_workers: int = 4,
    ) -> None:
        self.client = client
        self.backend = backend
        self.func_synthesizer = func_synthesizer
        self.max_workers = max(1, int(max_workers))

    def plan_and_build(
        self,
        outline: ModuleOutline,
        *,
        solver: str = "auto",
        fuel: int = 100_000,
        output_vcir: str | None = None,
        output_wasm: str | None = None,
        output_component: str | None = None,
        receipt_out: str | None = None,
        compact: bool = False,
    ) -> dict[str, Any]:
        """Encode shared outline context once, synthesize wavefronts concurrently, and link."""
        if outline.allow_arena and outline.memory_pages is None:
            raise ValueError("ModuleOutline sets allow_arena=True without memory_pages")

        levels = compute_wavefront_levels(outline.functions)
        shared_hidden: Any = None
        if outline.module_prompt and self.backend is not None:
            ext_fn = getattr(self.backend, "extract_hidden_states", None)
            if callable(ext_fn):
                shared_hidden = ext_fn(outline.module_prompt)

        resolved_irs: dict[str, dict[str, Any]] = {}
        helper_sigs: list[dict[str, Any]] = []
        retries_used: dict[str, int] = {}

        def _synth_one(
            spec: PlannedFuncSpec, prior_sigs: list[dict[str, Any]]
        ) -> dict[str, Any] | None:
            if spec.ir is not None:
                return spec.ir
            if self.func_synthesizer is None:
                return None
            # Attempt 0 + one targeted retry on exception/empty result.
            for attempt in range(2):
                try:
                    cand = self.func_synthesizer(spec, shared_hidden, prior_sigs, attempt)
                    if isinstance(cand, dict):
                        if attempt > 0:
                            retries_used[spec.name] = attempt
                        return cand
                except (ManifoldError, RuntimeError, ValueError):
                    if attempt == 1:
                        return None
            return None

        for wave in levels:
            prior_snapshot = list(helper_sigs)
            if self.func_synthesizer is not None and len(wave) > 1:
                with concurrent.futures.ThreadPoolExecutor(
                    max_workers=min(self.max_workers, len(wave))
                ) as pool:
                    futs = {pool.submit(_synth_one, spec, prior_snapshot): spec for spec in wave}
                    for fut, spec in futs.items():
                        ir_opt = fut.result()
                        if ir_opt is not None:
                            resolved_irs[spec.name] = ir_opt
            else:
                for spec in wave:
                    ir_opt = _synth_one(spec, prior_snapshot)
                    if ir_opt is not None:
                        resolved_irs[spec.name] = ir_opt
            for spec in wave:
                helper_sigs.append(
                    {
                        "name": spec.name,
                        "params": list(spec.params),
                        "results": [spec.result],
                    }
                )

        plan_payload: dict[str, Any] = {
            "export_name": outline.export_name,
            "memory_pages": outline.memory_pages,
            "allow_arena": outline.allow_arena,
            "imports": list(outline.imports),
            "functions": [
                spec.to_plan_dict(override_ir=resolved_irs.get(spec.name))
                for spec in outline.functions
            ],
            "root": outline.root,
            "root_body": outline.root_body,
            "end_to_end_cases": list(outline.end_to_end_cases),
            "end_to_end_typed_cases": list(outline.end_to_end_typed_cases),
            "emit_component": outline.emit_component,
            "component_package": outline.component_package,
            "component_interface": outline.component_interface,
        }
        result = self.client.plan_module(
            plan_payload,
            solver=solver,
            fuel=fuel,
            output_vcir=output_vcir,
            output_wasm=output_wasm,
            output_component=output_component,
            receipt_out=receipt_out,
            compact=compact,
        )
        result["planner_shared_context"] = shared_hidden is not None
        result["planner_retries"] = retries_used
        result["planner_wave_counts"] = [len(w) for w in levels]
        return result
