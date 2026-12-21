"""Learned Wavefront DAG Outliner & Compositional Neural Executor (Move 1).

Compact zero-ML-dependency NumPy/Safetensors head (`arch="vc_dag_outliner_v1"`) over pooled
backbone residual states ``H_{layer_split}`` (mean + last hidden vector, matching
`NeuralInterfaceExtractor`). Predicts whether a prompt should decompose into an acyclic
multi-function DAG of compact (`<=32`-token) sub-kernels, selects the DAG topology, and
dispatches each sub-stage to a neural Macro-IR stage synthesizer before linking bottom-up
via `ManifoldClient.plan_module` and verifying end-to-end in Wasmtime.
"""

from __future__ import annotations

import math
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING, Any

from .client import ManifoldClient
from .decomposer import WavefrontDecomposer
from .latent_gate import _gelu_tanh, _load_safetensors_np, _save_safetensors_np, _softmax
from .planner import ModuleOutline, PlannedFuncSpec

if TYPE_CHECKING:
    import numpy as np
else:
    try:
        import numpy as np
    except ImportError:  # pragma: no cover - optional dependency
        np = None  # type: ignore[assignment]

DAG_OUTLINER_ARCH = "vc_dag_outliner_v1"

DAG_TOPOLOGIES: tuple[str, ...] = (
    "flat",
    "leaf_chain_2",
    "diamond_2_to_1",
    "loop_over_helper",
    "nested_loop_2stage",
    "slice_map_fold",
    "slice_filter_reduce",
    "multi_pass_array",
)
_TOPOLOGY_TO_IDX = {name: i for i, name in enumerate(DAG_TOPOLOGIES)}


def _require_numpy() -> Any:
    if np is None:
        raise ImportError(
            "numpy is required for vectorcompiler.dag_outliner; "
            "install with `pip install 'vectorcompiler[numpy]'`."
        )
    return np


def _sigmoid(x: float) -> float:
    c = max(-40.0, min(40.0, float(x)))
    return 1.0 / (1.0 + math.exp(-c))


@dataclass(frozen=True, slots=True)
class DagOutlinePrediction:
    """Structured prediction emitted by `LearnedWavefrontOutliner.predict(...)`."""

    decompose_prob: float
    should_decompose: bool
    topology: str
    topology_probs: dict[str, float]
    stage_count: int
    confidence: float


@dataclass(frozen=True, slots=True)
class StageSpec:
    """Compact sub-kernel synthesis request derived from a predicted DAG topology."""

    name: str
    prompt: str
    params: tuple[str, ...]
    result: str = "i32"
    locals: tuple[str, ...] = ()
    depends_on: tuple[str, ...] = ()
    has_memory: bool = False


@dataclass(frozen=True, slots=True)
class CompositionalExecResult:
    """Result from `CompositionalDagExecutor.execute(...)`."""

    ok: bool
    used_decomposition: bool
    fallback_to_flat: bool
    prediction: DagOutlinePrediction
    ir_module: dict[str, Any] | None
    stage_count: int
    wavefront_levels: list[list[str]]
    wasm_bytes: int = 0
    reason: str = ""
    e2e_verified: bool = False


class LearnedWavefrontOutliner:
    """Compact MLP predicting DAG decomposition decision, topology, and stage count from `H_split`."""

    def __init__(
        self,
        *,
        d_model: int,
        layer_split: int,
        hidden_dim: int,
        w1: np.ndarray,
        b1: np.ndarray,
        w_decomp: np.ndarray,
        b_decomp: np.ndarray,
        w_topo: np.ndarray,
        b_topo: np.ndarray,
        w_stages: np.ndarray,
        b_stages: np.ndarray,
        source_model: str = "",
    ) -> None:
        _np = _require_numpy()
        self.d_model = int(d_model)
        self.layer_split = int(layer_split)
        self.hidden_dim = int(hidden_dim)
        self.source_model = str(source_model)
        self.w1 = _np.ascontiguousarray(w1, dtype=_np.float32)
        self.b1 = _np.ascontiguousarray(b1, dtype=_np.float32)
        self.w_decomp = _np.ascontiguousarray(w_decomp, dtype=_np.float32)
        self.b_decomp = _np.ascontiguousarray(b_decomp, dtype=_np.float32)
        self.w_topo = _np.ascontiguousarray(w_topo, dtype=_np.float32)
        self.b_topo = _np.ascontiguousarray(b_topo, dtype=_np.float32)
        self.w_stages = _np.ascontiguousarray(w_stages, dtype=_np.float32)
        self.b_stages = _np.ascontiguousarray(b_stages, dtype=_np.float32)

        in_dim = self.d_model * 2
        if self.w1.shape != (self.hidden_dim, in_dim):
            raise ValueError(f"w1 shape {self.w1.shape} != ({self.hidden_dim}, {in_dim})")
        if self.w_topo.shape != (len(DAG_TOPOLOGIES), self.hidden_dim):
            raise ValueError(
                f"w_topo shape {self.w_topo.shape} != ({len(DAG_TOPOLOGIES)}, {self.hidden_dim})"
            )

    @staticmethod
    def pool_hidden(h_split: Any, expected_d_model: int) -> np.ndarray:
        """Pool `[T, d_model]` residual states into `[mean || last]` `float32[2 * d_model]`."""
        _np = _require_numpy()
        arr = _np.asarray(h_split, dtype=_np.float32)
        if arr.ndim == 3 and arr.shape[0] == 1:
            arr = arr[0]
        if arr.ndim == 1:
            arr = arr[None, :]
        if arr.ndim != 2 or arr.shape[1] != expected_d_model:
            raise ValueError(f"Expected [T, {expected_d_model}] hidden state, got {arr.shape}")
        mean_v = arr.mean(axis=0)
        last_v = arr[-1]
        pooled = _np.concatenate([mean_v, last_v], axis=0)
        norm = float(_np.linalg.norm(pooled))
        if norm > 1e-6:
            pooled = pooled / norm
        out: np.ndarray = _np.ascontiguousarray(pooled, dtype=_np.float32)
        return out

    @classmethod
    def fit(
        cls,
        features: np.ndarray,
        y_decomp: np.ndarray,
        y_topo: np.ndarray,
        y_stages: np.ndarray,
        *,
        d_model: int,
        layer_split: int = 20,
        hidden_dim: int = 128,
        steps: int = 350,
        lr: float = 0.02,
        weight_decay: float = 1e-3,
        seed: int = 41009,
        source_model: str = "",
    ) -> LearnedWavefrontOutliner:
        """Train `vc_dag_outliner_v1` via pure-NumPy Adam over pooled `H_split` features."""
        _np = _require_numpy()
        rng = _np.random.default_rng(seed)
        x = _np.asarray(features, dtype=_np.float32)
        n, in_dim = x.shape
        if in_dim != 2 * d_model:
            raise ValueError(f"Expected features dim {2 * d_model}, got {in_dim}")
        yd = _np.asarray(y_decomp, dtype=_np.float32).reshape(-1, 1)
        yt = _np.asarray(y_topo, dtype=_np.int64).reshape(-1)
        ys = _np.asarray(y_stages, dtype=_np.float32).reshape(-1, 1)
        n_topo = len(DAG_TOPOLOGIES)

        w1 = rng.normal(0.0, 1.0 / math.sqrt(in_dim), (hidden_dim, in_dim)).astype(_np.float32)
        b1 = _np.zeros((hidden_dim,), dtype=_np.float32)
        w_decomp = rng.normal(0.0, 1.0 / math.sqrt(hidden_dim), (1, hidden_dim)).astype(_np.float32)
        b_decomp = _np.zeros((1,), dtype=_np.float32)
        w_topo = rng.normal(0.0, 1.0 / math.sqrt(hidden_dim), (n_topo, hidden_dim)).astype(
            _np.float32
        )
        b_topo = _np.zeros((n_topo,), dtype=_np.float32)
        w_stages = rng.normal(0.0, 1.0 / math.sqrt(hidden_dim), (1, hidden_dim)).astype(_np.float32)
        b_stages = _np.full((1,), 2.0, dtype=_np.float32)

        params = [w1, b1, w_decomp, b_decomp, w_topo, b_topo, w_stages, b_stages]
        m = [_np.zeros_like(p) for p in params]
        v = [_np.zeros_like(p) for p in params]
        inv_n = 1.0 / float(max(1, n))

        yt_oh = _np.zeros((n, n_topo), dtype=_np.float32)
        yt_oh[_np.arange(n), yt] = 1.0

        for step in range(1, steps + 1):
            pre = x @ params[0].T + params[1][None, :]
            h = _np.tanh(pre)

            d_log = h @ params[2].T + params[3][None, :]
            d_prob = 1.0 / (1.0 + _np.exp(-_np.clip(d_log, -30.0, 30.0)))
            g_dlog = (d_prob - yd) * inv_n

            t_log = h @ params[4].T + params[5][None, :]
            t_max = _np.max(t_log, axis=1, keepdims=True)
            t_exp = _np.exp(t_log - t_max)
            t_prob = t_exp / _np.sum(t_exp, axis=1, keepdims=True)
            g_tlog = (t_prob - yt_oh) * inv_n

            s_pred = h @ params[6].T + params[7][None, :]
            g_s = 0.2 * (s_pred - ys) * inv_n

            g_wd = g_dlog.T @ h + weight_decay * params[2]
            g_bd = _np.sum(g_dlog, axis=0)
            g_wt = g_tlog.T @ h + weight_decay * params[4]
            g_bt = _np.sum(g_tlog, axis=0)
            g_ws = g_s.T @ h + weight_decay * params[6]
            g_bs = _np.sum(g_s, axis=0)

            gh = g_dlog @ params[2] + g_tlog @ params[4] + g_s @ params[6]
            gpre = gh * (1.0 - h * h)
            g_w1 = gpre.T @ x + weight_decay * params[0]
            g_b1 = _np.sum(gpre, axis=0)

            grads = [g_w1, g_b1, g_wd, g_bd, g_wt, g_bt, g_ws, g_bs]
            for i in range(len(params)):
                m[i] = 0.9 * m[i] + 0.1 * grads[i]
                v[i] = 0.999 * v[i] + 0.001 * (grads[i] * grads[i])
                mh = m[i] / (1.0 - 0.9**step)
                vh = v[i] / (1.0 - 0.999**step)
                params[i] = _np.asarray(
                    params[i] - lr * mh / (_np.sqrt(vh) + 1e-8), dtype=_np.float32
                )

        return cls(
            d_model=d_model,
            layer_split=layer_split,
            hidden_dim=hidden_dim,
            w1=params[0],
            b1=params[1],
            w_decomp=params[2],
            b_decomp=params[3],
            w_topo=params[4],
            b_topo=params[5],
            w_stages=params[6],
            b_stages=params[7],
            source_model=source_model,
        )

    def predict(
        self,
        h_split: Any,
        *,
        threshold: float = 0.5,
    ) -> DagOutlinePrediction:
        _np = _require_numpy()
        feat = self.pool_hidden(h_split, self.d_model)
        h = _np.tanh(feat @ self.w1.T + self.b1)
        d_logit = float((h @ self.w_decomp.T + self.b_decomp)[0])
        d_prob = _sigmoid(d_logit)
        t_logits = h @ self.w_topo.T + self.b_topo
        t_probs = _softmax(t_logits)
        best_idx = int(_np.argmax(t_probs))
        best_topo = DAG_TOPOLOGIES[best_idx]
        topo_map = {name: round(float(t_probs[i]), 6) for i, name in enumerate(DAG_TOPOLOGIES)}
        raw_stages = float((h @ self.w_stages.T + self.b_stages)[0])
        stage_count = 1 if best_topo == "flat" else max(2, min(4, round(raw_stages)))
        should_dec = bool(d_prob >= threshold and best_topo != "flat")
        conf = round(float(max(d_prob if should_dec else (1.0 - d_prob), t_probs[best_idx])), 6)
        return DagOutlinePrediction(
            decompose_prob=round(d_prob, 6),
            should_decompose=should_dec,
            topology=best_topo,
            topology_probs=topo_map,
            stage_count=stage_count,
            confidence=conf,
        )

    def param_count(self) -> int:
        return int(
            self.w1.size
            + self.b1.size
            + self.w_decomp.size
            + self.b_decomp.size
            + self.w_topo.size
            + self.b_topo.size
            + self.w_stages.size
            + self.b_stages.size
        )

    def save(self, path: str | Path, *, dtype: str = "float16") -> Path:
        _np = _require_numpy()
        dt = _np.float16 if dtype == "float16" else _np.float32
        tensors = {
            "w1": self.w1.astype(dt),
            "b1": self.b1.astype(_np.float32),
            "w_decomp": self.w_decomp.astype(_np.float32),
            "b_decomp": self.b_decomp.astype(_np.float32),
            "w_topo": self.w_topo.astype(_np.float32),
            "b_topo": self.b_topo.astype(_np.float32),
            "w_stages": self.w_stages.astype(_np.float32),
            "b_stages": self.b_stages.astype(_np.float32),
        }
        meta = {
            "arch": DAG_OUTLINER_ARCH,
            "d_model": str(self.d_model),
            "layer_split": str(self.layer_split),
            "hidden_dim": str(self.hidden_dim),
            "topologies": ",".join(DAG_TOPOLOGIES),
            "source_model": self.source_model,
        }
        dest = Path(path)
        dest.parent.mkdir(parents=True, exist_ok=True)
        _save_safetensors_np(dest, tensors, meta)
        return dest

    @classmethod
    def load(cls, path: str | Path) -> LearnedWavefrontOutliner:
        tensors, meta = _load_safetensors_np(path)
        if meta.get("arch") != DAG_OUTLINER_ARCH:
            raise ValueError(f"Unexpected DAG outliner arch: {meta.get('arch')!r}")
        return cls(
            d_model=int(meta["d_model"]),
            layer_split=int(meta.get("layer_split", "20")),
            hidden_dim=int(meta.get("hidden_dim", "128")),
            w1=tensors["w1"],
            b1=tensors["b1"],
            w_decomp=tensors["w_decomp"],
            b_decomp=tensors["b_decomp"],
            w_topo=tensors["w_topo"],
            b_topo=tensors["b_topo"],
            w_stages=tensors["w_stages"],
            b_stages=tensors["b_stages"],
            source_model=str(meta.get("source_model", "")),
        )


def _keep_gelu_import(_x: np.ndarray) -> np.ndarray:
    return _gelu_tanh(_x)


def default_stage_specs_for_topology(
    topology: str,
    prompt: str,
    *,
    param_types: Sequence[str],
    result_type: str = "i32",
    has_memory: bool = False,
) -> list[StageSpec]:
    """Derive compact acyclic sub-kernel synthesis specs for a predicted topology."""
    pt = tuple(str(x) for x in param_types) or ("i32",)
    if topology == "diamond_2_to_1":
        return [
            StageSpec(
                name="leaf_left",
                prompt=f"Helper 1 (first sub-expression) for: {prompt}",
                params=pt[:2] if len(pt) >= 2 else pt,
                result=result_type,
                has_memory=has_memory,
            ),
            StageSpec(
                name="leaf_right",
                prompt=f"Helper 2 (second sub-expression) for: {prompt}",
                params=pt[:2] if len(pt) >= 2 else pt,
                result=result_type,
                has_memory=has_memory,
            ),
            StageSpec(
                name="combine_root",
                prompt=f"Combine helper 0 and helper 1 results for: {prompt}",
                params=pt,
                result=result_type,
                depends_on=("leaf_left", "leaf_right"),
                has_memory=has_memory,
            ),
        ]
    if topology in ("loop_over_helper", "nested_loop_2stage"):
        return [
            StageSpec(
                name="step_kernel",
                prompt=f"Single iteration step kernel for: {prompt}",
                params=("i32", "i32"),
                result=result_type,
                has_memory=has_memory,
            ),
            StageSpec(
                name="loop_driver",
                prompt=f"Loop calling step_kernel (helper 0) over range for: {prompt}",
                params=pt,
                result=result_type,
                locals=("i32", "i32"),
                depends_on=("step_kernel",),
                has_memory=has_memory,
            ),
        ]
    if topology in ("slice_map_fold", "slice_filter_reduce", "multi_pass_array"):
        return [
            StageSpec(
                name="elem_op",
                prompt=f"Per-element transform or predicate for: {prompt}",
                params=("i32",),
                result=result_type,
                has_memory=False,
            ),
            StageSpec(
                name="slice_reduce",
                prompt=f"Reduce memory slice applying helper 0 for: {prompt}",
                params=pt if len(pt) >= 2 else ("i32", "i32"),
                result=result_type,
                locals=("i32", "i32"),
                depends_on=("elem_op",),
                has_memory=True,
            ),
        ]
    # leaf_chain_2 or default 2-stage chain
    return [
        StageSpec(
            name="stage_a",
            prompt=f"Stage 1 sub-computation for: {prompt}",
            params=pt,
            result=result_type,
            has_memory=has_memory,
        ),
        StageSpec(
            name="stage_b",
            prompt=f"Stage 2 final computation using helper 0 for: {prompt}",
            params=pt,
            result=result_type,
            depends_on=("stage_a",),
            has_memory=has_memory,
        ),
    ]


class CompositionalDagExecutor:
    """Executes learned DAG outlines by synthesizing each sub-stage with a neural head."""

    def __init__(
        self,
        outliner: LearnedWavefrontOutliner,
        client: ManifoldClient,
        *,
        threshold: float = 0.5,
    ) -> None:
        self._outliner = outliner
        self._decomposer = WavefrontDecomposer(client)
        self._threshold = float(threshold)

    def execute(
        self,
        prompt: str,
        h_split: Any,
        *,
        param_types: Sequence[str],
        result_type: str = "i32",
        has_memory: bool = False,
        stage_synth_fn: Callable[[StageSpec, list[dict[str, Any]]], dict[str, Any] | None],
        flat_synth_fn: Callable[[], dict[str, Any] | None],
        e2e_cases: list[list[Any]] | None = None,
        e2e_typed_cases: list[dict[str, Any]] | None = None,
        require_behavioral_verify: bool = False,
        stage_specs_override: list[StageSpec] | None = None,
        export_name: str = "run",
    ) -> CompositionalExecResult:
        """Predict DAG structure, synthesize stages neurally, link & verify; fall back to flat."""
        pred = self._outliner.predict(h_split, threshold=self._threshold)
        if not pred.should_decompose and stage_specs_override is None:
            flat_ir = flat_synth_fn()
            return CompositionalExecResult(
                ok=flat_ir is not None,
                used_decomposition=False,
                fallback_to_flat=False,
                prediction=pred,
                ir_module=flat_ir,
                stage_count=1,
                wavefront_levels=[[export_name]],
                reason="outliner_selected_flat",
            )

        specs = (
            list(stage_specs_override)
            if stage_specs_override is not None
            else default_stage_specs_for_topology(
                pred.topology,
                prompt,
                param_types=param_types,
                result_type=result_type,
                has_memory=has_memory,
            )
        )
        planned: list[PlannedFuncSpec] = []
        name_to_sig: dict[str, dict[str, Any]] = {}
        try:
            for sp in specs:
                helpers = [name_to_sig[d] for d in sp.depends_on if d in name_to_sig]
                ir_mod = stage_synth_fn(sp, helpers)
                if ir_mod is None:
                    raise RuntimeError(f"stage synthesis returned None for {sp.name}")
                fn_node = ir_mod.get("func") or {}
                body = list(fn_node.get("body") or [])
                locs = tuple(str(x) for x in (fn_node.get("locals") or sp.locals))
                planned.append(
                    PlannedFuncSpec(
                        name=sp.name,
                        params=sp.params,
                        result=sp.result,
                        locals=locs,
                        depends_on=sp.depends_on,
                        ir={
                            "program_ir_version": 2,
                            "export_name": sp.name,
                            "func": {
                                "sig": {"params": list(sp.params), "results": [sp.result]},
                                "locals": list(locs),
                                "body": body,
                            },
                        },
                        effect="mem_rw" if sp.has_memory else "pure",
                    )
                )
                name_to_sig[sp.name] = {
                    "params": list(sp.params),
                    "results": [sp.result],
                }
            root_spec = planned[-1]
            outline = ModuleOutline(
                export_name=export_name,
                functions=tuple(planned),
                memory_pages=1 if (has_memory or any(s.has_memory for s in specs)) else None,
                root=root_spec.name,
                end_to_end_cases=list(e2e_cases or []),
                end_to_end_typed_cases=list(e2e_typed_cases or []),
            )
            ver = self._decomposer.execute_outline(outline)
            if ver.get("ok"):
                e2e_tot = int(ver.get("e2e_total") or 0)
                e2e_pass = int(ver.get("e2e_passed") or 0)
                e2e_ok = e2e_tot > 0 and e2e_pass == e2e_tot
                if e2e_tot > 0 and not e2e_ok:
                    reason = f"dag_e2e_partial:{e2e_pass}/{e2e_tot}"
                elif require_behavioral_verify and not e2e_ok:
                    reason = "dag_link_only_no_e2e_cases"
                else:
                    return CompositionalExecResult(
                        ok=True,
                        used_decomposition=True,
                        fallback_to_flat=False,
                        prediction=pred,
                        ir_module=ver.get("linked_ir") or ver.get("module"),
                        stage_count=len(planned),
                        wavefront_levels=list(ver.get("wavefront_levels") or []),
                        wasm_bytes=int(ver.get("wasm_bytes") or 0),
                        reason="decomposed_verified" if e2e_ok else "decomposed_linked_only",
                        e2e_verified=e2e_ok,
                    )
            else:
                reason = f"dag_verify_failed:{ver.get('error', 'unknown')}"
        except Exception as exc:
            reason = f"dag_exec_error:{exc}"

        flat_ir = flat_synth_fn()
        return CompositionalExecResult(
            ok=flat_ir is not None,
            used_decomposition=False,
            fallback_to_flat=True,
            prediction=pred,
            ir_module=flat_ir,
            stage_count=1,
            wavefront_levels=[[export_name]],
            reason=reason,
        )
