"""Learned Wavefront DAG Outliner & Compositional Neural Executor (Move 1).

Compact zero-ML-dependency NumPy/Safetensors head (`arch="vc_dag_outliner_v1"`) over pooled
backbone residual states ``H_{layer_split}`` (mean + last hidden vector, matching
`NeuralInterfaceExtractor`). Predicts whether a prompt should decompose into an acyclic
multi-function DAG of compact (`<=32`-token) sub-kernels, selects the DAG topology, and
dispatches each sub-stage to a neural Macro-IR stage synthesizer before linking bottom-up
via `ManifoldClient.plan_module` and verifying end-to-end in Wasmtime.
"""

from __future__ import annotations

import hashlib
import itertools
import json
import math
import re
import time
from collections import defaultdict
from collections.abc import Callable, Iterator, Sequence
from dataclasses import dataclass, field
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
DAG_EVIDENCE_SCHEMA_VERSION = 2
COMBINATION_ORDERS: tuple[str, ...] = ("product", "breadth_balanced", "best_first_rank")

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
    unit_cases: tuple[dict[str, Any], ...] = ()
    fixed_ir: dict[str, Any] | None = None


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
    candidates_evaluated: int = 0
    helper_calls_verified: bool = False
    stages_summary: list[dict[str, Any]] = field(default_factory=list)
    evidence_schema_version: int = DAG_EVIDENCE_SCHEMA_VERSION
    helper_call_requirement: str = "inapplicable"
    static_target_present: bool | None = None
    helper_execution_status: str = "unknown"
    helper_execution_details: list[dict[str, Any]] = field(default_factory=list)
    behavior_checked: bool = False
    hidden_outcome: str = "unknown"
    combination_order: str = "product"
    attempt_records: list[dict[str, Any]] = field(default_factory=list)
    attempt_failure_counts: dict[str, int] = field(default_factory=dict)
    search_coverage: dict[str, Any] = field(default_factory=dict)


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


_VALID_WASM_TYPES: frozenset[str] = frozenset({"i32", "i64", "f32"})
_THINK_BLOCK_RE = re.compile(r"<think>.*?</think>", re.DOTALL | re.IGNORECASE)
_CODE_FENCE_RE = re.compile(r"```(?:json)?\s*(.*?)\s*```", re.DOTALL | re.IGNORECASE)


def _body_uses_call_local(body: Sequence[dict[str, Any]]) -> bool:
    """Return True if an IR body recursively contains at least one `call_local` op."""
    for instr in body:
        if not isinstance(instr, dict):
            continue
        if instr.get("op") == "call_local":
            return True
        for key in ("body", "then_body", "else_body"):
            nested = instr.get(key)
            if isinstance(nested, list) and _body_uses_call_local(nested):
                return True
    return False


def build_dag_outline_prompt(
    prompt: str,
    topology: str,
    *,
    param_types: Sequence[str],
    result_type: str = "i32",
    has_memory: bool = False,
    allow_unit_cases: bool = False,
) -> str:
    """Construct a compact structural JSON-planning prompt for multi-stage DAG decomposition."""
    pt_json = json.dumps([str(x) for x in param_types] or ["i32"])
    mem_s = "true" if has_memory else "false"
    unit_clause = (
        'include 2-3 tiny unit_cases on Stage 0 only as "unit_cases":[{"args":[...],"expect":...}]'
        if allow_unit_cases
        else "no unit_cases"
    )
    stage0_unit = ',"unit_cases":[{"args":[...],"expect":...}]' if allow_unit_cases else ""
    return (
        "Decompose this WebAssembly function into EXACTLY 2 compact acyclic stages "
        "(1 pure leaf helper first, 1 root driver last).\n"
        f"Topology: {topology}\n"
        f"Root params: {pt_json}\n"
        f"Root result: {result_type}\n"
        f"Uses linear memory: {mem_s}\n"
        f"Specification: {prompt}\n\n"
        f"Output ONLY a single-line compact JSON object (no markdown, {unit_clause}, no extra wrapper stage):\n"
        '{"stages":[{"name":"...","prompt":"...","params":[...],"locals":[...],"result":"...","has_memory":false,"depends_on":[]'
        f"{stage0_unit}"
        "},"
        '{"name":"...","prompt":"... calling helper 0 (via call_local_0) ...","params":'
        f"{pt_json},"
        f'"locals":[...],"result":"{result_type}","has_memory":{mem_s},"depends_on":["<helper_name>"]'
        "}]}\n"
        "Rules:\n"
        "- Stage 0 (helper) must be the inner formula/predicate/step with exact math/bit ops and NO memory when possible.\n"
        "- Stage 1 (root) must match Root params/result/memory, list Stage 0 in depends_on, and its prompt MUST explicitly say 'helper 0 (via call_local_0)' with exact loop bounds and accumulator.\n"
        '- Valid types: i32, i64, f32. Keep locals minimal (e.g. ["i32","i32"] for 1 loop, ["i32","i32","i32"] for 2 loops or acc+i+j).'
    )


def _extract_json_object_text(text: str) -> str | None:
    cleaned = _THINK_BLOCK_RE.sub("", text).strip()
    fence = _CODE_FENCE_RE.search(cleaned)
    if fence:
        cleaned = fence.group(1).strip()
    start = cleaned.find("{")
    if start < 0:
        return None
    depth = 0
    in_str = False
    esc = False
    for idx in range(start, len(cleaned)):
        ch = cleaned[idx]
        if in_str:
            if esc:
                esc = False
            elif ch == "\\":
                esc = True
            elif ch == '"':
                in_str = False
            continue
        if ch == '"':
            in_str = True
        elif ch == "{":
            depth += 1
        elif ch == "}":
            depth -= 1
            if depth == 0:
                return cleaned[start : idx + 1]
    return None


def _normalize_typed_unit_cases(
    raw_cases: Any,
    params: tuple[str, ...],
    result: str,
) -> tuple[dict[str, Any], ...]:
    if not isinstance(raw_cases, list):
        return ()
    out: list[dict[str, Any]] = []
    for item in raw_cases[:4]:
        if not isinstance(item, dict):
            continue
        raw_args = item.get("args")
        raw_exp = item.get("expect")
        if not isinstance(raw_args, list) or len(raw_args) != len(params):
            continue
        norm_args: list[dict[str, Any]] = []
        ok = True
        for pt, av in zip(params, raw_args, strict=True):
            if (
                isinstance(av, dict)
                and av.get("type") == pt
                and isinstance(av.get("value"), (int, float))
            ):
                val = float(av["value"]) if pt == "f32" else int(av["value"])
                norm_args.append({"type": pt, "value": val})
            elif isinstance(av, (int, float)) and not isinstance(av, bool):
                val = float(av) if pt == "f32" else int(av)
                norm_args.append({"type": pt, "value": val})
            else:
                ok = False
                break
        if not ok:
            continue
        if (
            isinstance(raw_exp, dict)
            and raw_exp.get("type") == result
            and isinstance(raw_exp.get("value"), (int, float))
        ):
            ev = float(raw_exp["value"]) if result == "f32" else int(raw_exp["value"])
            norm_exp = {"type": result, "value": ev}
        elif isinstance(raw_exp, (int, float)) and not isinstance(raw_exp, bool):
            ev = float(raw_exp) if result == "f32" else int(raw_exp)
            norm_exp = {"type": result, "value": ev}
        else:
            continue
        case_d: dict[str, Any] = {"args": norm_args, "expect": norm_exp}
        if item.get("memory_hex") is not None:
            case_d["memory_hex"] = str(item["memory_hex"])
        out.append(case_d)
    return tuple(out)


def parse_stage_specs_json(
    text: str,
    *,
    fallback_param_types: Sequence[str],
    fallback_result_type: str = "i32",
    fallback_has_memory: bool = False,
) -> list[StageSpec] | None:
    """Parse and validate a JSON DAG stage plan emitted by a backbone LLM."""
    blob = _extract_json_object_text(text)
    if not blob:
        return None
    try:
        parsed = json.loads(blob)
    except json.JSONDecodeError:
        return None
    raw_stages = parsed.get("stages") if isinstance(parsed, dict) else None
    if not isinstance(raw_stages, list) or not (2 <= len(raw_stages) <= 4):
        return None

    exp_pt = tuple(str(x) for x in fallback_param_types) or ("i32",)
    exp_rt = str(fallback_result_type)
    if exp_rt not in _VALID_WASM_TYPES or any(t not in _VALID_WASM_TYPES for t in exp_pt):
        return None

    # First pass: validate syntax/types independently of order, then topologically sort!
    raw_entries: list[dict[str, Any]] = []
    name_to_idx: dict[str, int] = {}
    for idx, item in enumerate(raw_stages):
        if not isinstance(item, dict):
            return None
        name = re.sub(r"[^a-z0-9_]+", "_", str(item.get("name") or f"stage_{idx}").lower()).strip(
            "_"
        )
        if not name or name in name_to_idx:
            name = f"stage_{idx}"
        prompt = str(item.get("prompt") or "").strip()
        if not prompt:
            return None
        raw_p = item.get("params")
        raw_l = item.get("locals") or []
        raw_r = str(item.get("result") or exp_rt)
        if (
            not isinstance(raw_p, list)
            or not raw_p
            or not all(str(x) in _VALID_WASM_TYPES for x in raw_p)
        ):
            return None
        if not isinstance(raw_l, list) or not all(str(x) in _VALID_WASM_TYPES for x in raw_l):
            return None
        if raw_r not in _VALID_WASM_TYPES:
            return None
        raw_deps = item.get("depends_on") or []
        if not isinstance(raw_deps, list):
            return None
        deps_clean = [re.sub(r"[^a-z0-9_]+", "_", str(dep).lower()).strip("_") for dep in raw_deps]
        name_to_idx[name] = idx
        raw_entries.append(
            {
                "name": name,
                "prompt": prompt,
                "params": tuple(str(x) for x in raw_p),
                "locals": tuple(str(x) for x in raw_l[:6]),
                "result": raw_r,
                "has_memory": bool(item.get("has_memory", False)),
                "deps": list(dict.fromkeys(d for d in deps_clean if d)),
                "raw_unit_cases": item.get("unit_cases"),
            }
        )

    # Validate dependency targets exist and topologically sort via Kahn's algorithm
    in_deg: dict[str, int] = {e["name"]: 0 for e in raw_entries}
    dependents: dict[str, list[str]] = {e["name"]: [] for e in raw_entries}
    by_name = {e["name"]: e for e in raw_entries}
    for e in raw_entries:
        for d in e["deps"]:
            if d not in name_to_idx or d == e["name"]:
                return None
            dependents[d].append(e["name"])
            in_deg[e["name"]] += 1

    ready = [e["name"] for e in raw_entries if in_deg[e["name"]] == 0]
    ordered_names: list[str] = []
    while ready:
        cur = ready.pop(0)
        ordered_names.append(cur)
        for nxt in dependents[cur]:
            in_deg[nxt] -= 1
            if in_deg[nxt] == 0:
                ready.append(nxt)
    if len(ordered_names) != len(raw_entries):
        return None  # cycle detected

    specs: list[StageSpec] = []
    seen_names: list[str] = []
    for pos, nm in enumerate(ordered_names):
        e = by_name[nm]
        params = e["params"]
        raw_r = e["result"]
        deps = list(e["deps"])
        hm = bool(e["has_memory"])
        unit_cases = () if hm else _normalize_typed_unit_cases(e["raw_unit_cases"], params, raw_r)
        is_root = pos == len(ordered_names) - 1
        if is_root:
            if params != exp_pt or raw_r != exp_rt:
                return None
            if not deps:
                deps = list(seen_names)
            hm = bool(hm or fallback_has_memory)
        specs.append(
            StageSpec(
                name=nm,
                prompt=e["prompt"],
                params=params,
                result=raw_r,
                locals=e["locals"],
                depends_on=tuple(deps),
                has_memory=hm,
                unit_cases=unit_cases,
            )
        )
        seen_names.append(nm)
    return specs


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
    if topology == "nested_loop_2stage":
        return [
            StageSpec(
                name="step_kernel",
                prompt=f"Inner loop kernel computing contribution for one outer index: {prompt}",
                params=("i32", "i32"),
                result=result_type,
                locals=("i32", "i32"),
                has_memory=has_memory,
            ),
            StageSpec(
                name="loop_driver",
                prompt=f"Outer loop calling helper 0 (step_kernel) across range for: {prompt}",
                params=pt,
                result=result_type,
                locals=("i32", "i32", "i32"),
                depends_on=("step_kernel",),
                has_memory=has_memory,
            ),
        ]
    if topology == "loop_over_helper":
        return [
            StageSpec(
                name="step_kernel",
                prompt=f"Single iteration step kernel for: {prompt}",
                params=("i32", "i32"),
                result=result_type,
                locals=("i32",),
                has_memory=has_memory,
            ),
            StageSpec(
                name="loop_driver",
                prompt=f"Loop calling helper 0 (step_kernel) over range for: {prompt}",
                params=pt,
                result=result_type,
                locals=("i32", "i32", "i32"),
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
                locals=("i32", "i32", "i32"),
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


def _body_calls_local_index(body: Any, target_index: int) -> bool:
    """Recursively check whether an IR instruction list calls `call_local(target_index)`."""
    if not isinstance(body, list):
        return False
    for node in body:
        if not isinstance(node, dict):
            continue
        if node.get("op") == "call_local" and int(node.get("index", -1)) == target_index:
            return True
        if _body_calls_local_index(node.get("body"), target_index):
            return True
        if _body_calls_local_index(node.get("then_body"), target_index):
            return True
        if _body_calls_local_index(node.get("else_body"), target_index):
            return True
    return False


def _linked_helpers_static_present(ir_module: Any) -> bool:
    """Return True iff `ir_module` has helpers and every helper index is called statically."""
    if not isinstance(ir_module, dict):
        return False
    helpers = ir_module.get("helpers")
    if not isinstance(helpers, list) or not helpers:
        return False
    root_body = (ir_module.get("func") or {}).get("body")
    for h_idx in range(len(helpers)):
        found = _body_calls_local_index(root_body, h_idx)
        if not found:
            for later_idx in range(h_idx + 1, len(helpers)):
                later_h = helpers[later_idx]
                if isinstance(later_h, dict) and _body_calls_local_index(
                    later_h.get("body"), h_idx
                ):
                    found = True
                    break
        if not found:
            return False
    return True


def _aggregate_helper_exec_status(details: Sequence[dict[str, Any]]) -> str:
    """Conservative aggregation across local helper execution inspection records."""
    if not details:
        return "inapplicable"
    statuses = {str(d.get("execution_status") or "unknown") for d in details}
    if "unknown" in statuses:
        return "unknown"
    if "not_executed" in statuses:
        return "not_executed"
    if "executed_some_cases" in statuses:
        return "executed_some_cases"
    if statuses == {"executed_all_cases"}:
        return "executed_all_cases"
    return "inapplicable"


def _tuples_with_exact_sum(dims: Sequence[int], target_sum: int) -> Iterator[tuple[int, ...]]:
    """Yield index tuples `r` with `0 <= r[i] < dims[i]` and `sum(r) == target_sum`."""
    if not dims:
        if target_sum == 0:
            yield ()
        return
    d0 = dims[0]
    rest = dims[1:]
    rest_max = sum(d - 1 for d in rest)
    lo = max(0, target_sum - rest_max)
    hi = min(d0 - 1, target_sum)
    for v in range(lo, hi + 1):
        for tail in _tuples_with_exact_sum(rest, target_sum - v):
            yield (v, *tail)


def _iter_stage_combinations(
    stage_beams: Sequence[Sequence[Any]],
    *,
    order: str = "product",
    max_combinations: int = 48,
) -> Iterator[tuple[tuple[int, ...], tuple[Any, ...]]]:
    """Deterministically yield `(rank_tuple, combo)` up to `max_combinations`.

    Orders:
    - `"product"`: legacy lexicographic Cartesian product.
    - `"breadth_balanced"`: increasing shell `max(ranks)`, tie-break by `(sum(ranks), ranks)`.
    - `"best_first_rank"`: increasing `sum(ranks)`, tie-break by `(max(ranks), ranks)`.
    """
    if order not in COMBINATION_ORDERS:
        raise ValueError(f"Unsupported combination_order {order!r}; expected {COMBINATION_ORDERS}")
    cap = max(1, int(max_combinations))
    dims = [len(b) for b in stage_beams]
    if not dims or any(d <= 0 for d in dims):
        return

    yielded = 0
    if order == "product":
        for ranks in itertools.product(*(range(d) for d in dims)):
            if yielded >= cap:
                return
            yielded += 1
            yield ranks, tuple(stage_beams[i][r] for i, r in enumerate(ranks))
        return

    if order == "breadth_balanced":
        max_dim = max(dims)
        for shell in range(max_dim):
            # Generate only tuples whose max rank equals `shell`.
            bounded_dims = [min(d, shell + 1) for d in dims]
            shell_tuples = [
                ranks
                for ranks in itertools.product(*(range(bd) for bd in bounded_dims))
                if max(ranks) == shell
            ]
            shell_tuples.sort(key=lambda r: (sum(r), r))
            for ranks in shell_tuples:
                if yielded >= cap:
                    return
                yielded += 1
                yield ranks, tuple(stage_beams[i][r] for i, r in enumerate(ranks))
            if yielded >= cap:
                return
        return

    # "best_first_rank": increasing sum(ranks), tie-break by (max(ranks), ranks)
    max_sum = sum(d - 1 for d in dims)
    for total_r in range(max_sum + 1):
        sum_tuples = list(_tuples_with_exact_sum(dims, total_r))
        sum_tuples.sort(key=lambda r: (max(r), r))
        for ranks in sum_tuples:
            if yielded >= cap:
                return
            yielded += 1
            yield ranks, tuple(stage_beams[i][r] for i, r in enumerate(ranks))
        if yielded >= cap:
            return


def _classify_dag_error(msg: str) -> str:
    """Map raw linker/verifier/runtime error text to a stable diagnostic subcategory."""
    low = str(msg or "").lower()
    if not low:
        return "other"
    if "omitted required call_local" in low or "root_missing_call_local" in low:
        return "root_missing_call_local"
    if "returned no candidates" in low or "no_candidates" in low:
        return "no_candidates"
    if "out of bounds" in low or "memory access" in low or "oob" in low:
        return "trap_oob"
    if "fuel" in low or "all fuel consumed" in low or "timeout" in low:
        return "trap_fuel"
    if "validation" in low or "failed validation" in low or "type mismatch" in low:
        return "validation_err"
    if any(k in low for k in ("expected", "mismatch", "case ", "failed verify", "got ")):
        return "e2e_mismatch"
    return "other"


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
        self._client = client
        self._decomposer = WavefrontDecomposer(client)
        self._threshold = float(threshold)

    def _score_unit_cases(
        self, ir_mod: dict[str, Any], unit_cases: Sequence[dict[str, Any]]
    ) -> int:
        if not unit_cases:
            return 0
        passed = 0
        for case in unit_cases:
            args_v = case.get("args")
            exp_v = case.get("expect")
            if not isinstance(args_v, list) or not isinstance(exp_v, dict):
                continue
            try:
                run_mod = {**ir_mod, "export_name": "run"}
                res = self._client.run(
                    ir=run_mod,
                    typed_args=args_v,
                    memory_hex=case.get("memory_hex"),
                    fuel=200_000,
                )
            except Exception:
                continue
            if not res.get("ok") or res.get("trapped"):
                continue
            got = res.get("result_scalar")
            if not isinstance(got, dict) or got.get("type") != exp_v.get("type"):
                continue
            if exp_v.get("type") == "f32":
                try:
                    if math.isclose(
                        float(got.get("value", 0.0)),
                        float(exp_v["value"]),
                        rel_tol=1e-5,
                        abs_tol=1e-5,
                    ):
                        passed += 1
                except (TypeError, ValueError):
                    continue
            elif got.get("value") == exp_v.get("value"):
                passed += 1
        return passed

    @staticmethod
    def _wrap_stage_ir(
        sp: StageSpec, ir_mod: dict[str, Any]
    ) -> tuple[dict[str, Any], tuple[str, ...], list[dict[str, Any]]]:
        fn_node = ir_mod.get("func") or {}
        body = list(fn_node.get("body") or [])
        locs = tuple(str(x) for x in (fn_node.get("locals") or sp.locals))
        wrapped = {
            "program_ir_version": 2,
            "export_name": sp.name,
            "func": {
                "sig": {"params": list(sp.params), "results": [sp.result]},
                "locals": list(locs),
                "body": body,
            },
        }
        return wrapped, locs, body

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
        stage_planner_fn: Callable[
            [str, DagOutlinePrediction, Sequence[str], str, bool], list[StageSpec] | None
        ]
        | None = None,
        stage_candidates_fn: Callable[[StageSpec, list[dict[str, Any]]], list[dict[str, Any]]]
        | None = None,
        imports: list[dict[str, Any]] | None = None,
        max_stage_beam: int = 4,
        max_combinations: int = 48,
        require_helper_call: bool = True,
        combination_order: str = "product",
        verify_helper_execution_runtime: bool = False,
        check_helper_output_sensitivity: bool = False,
    ) -> CompositionalExecResult:
        """Predict DAG structure, synthesize stages neurally, link & verify; fall back to flat."""
        if combination_order not in COMBINATION_ORDERS:
            raise ValueError(
                f"Unsupported combination_order {combination_order!r}; expected {COMBINATION_ORDERS}"
            )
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
                helper_call_requirement="inapplicable",
                static_target_present=None,
                helper_execution_status="inapplicable",
                behavior_checked=False,
                hidden_outcome="unknown",
                combination_order=combination_order,
            )

        if stage_specs_override is not None:
            specs = list(stage_specs_override)
        else:
            planned_specs = (
                stage_planner_fn(prompt, pred, param_types, result_type, has_memory)
                if stage_planner_fn is not None
                else None
            )
            specs = (
                list(planned_specs)
                if planned_specs
                else default_stage_specs_for_topology(
                    pred.topology,
                    prompt,
                    param_types=param_types,
                    result_type=result_type,
                    has_memory=has_memory,
                )
            )

        name_to_sig: dict[str, dict[str, Any]] = {}
        stage_beams: list[list[tuple[PlannedFuncSpec, bool, str]]] = []
        stages_summary: list[dict[str, Any]] = []
        enforce_call = bool(require_helper_call and len(specs) >= 2 and not imports)
        if len(specs) < 2 or bool(imports):
            helper_call_requirement = "inapplicable"
        elif require_helper_call:
            helper_call_requirement = "required"
        else:
            helper_call_requirement = "optional"

        selected_edges = [[dep, sp.name] for sp in specs for dep in sp.depends_on]
        attempt_records: list[dict[str, Any]] = []
        attempt_failure_counts: dict[str, int] = defaultdict(int)
        distinct_reached: list[set[int]] = [set() for _ in specs]
        total_possible = 0
        reason = "dag_no_verified_candidate"
        cands_evaluated = 0
        combos_tried = 0
        try:
            for idx, sp in enumerate(specs):
                is_root = idx == len(specs) - 1
                helpers = [name_to_sig[d] for d in sp.depends_on if d in name_to_sig]
                if sp.fixed_ir is not None:
                    raw_cands: list[dict[str, Any]] = [sp.fixed_ir]
                elif stage_candidates_fn is not None:
                    raw_cands = [c for c in stage_candidates_fn(sp, helpers) if isinstance(c, dict)]
                else:
                    one = stage_synth_fn(sp, helpers)
                    raw_cands = [one] if isinstance(one, dict) else []
                if not raw_cands:
                    raise RuntimeError(f"stage synthesis returned no candidates for {sp.name}")

                deduped: list[
                    tuple[dict[str, Any], tuple[str, ...], list[dict[str, Any]], bool, str]
                ] = []
                seen_bodies: set[str] = set()
                for cand in raw_cands:
                    wrapped, locs, body = self._wrap_stage_ir(sp, cand)
                    key = json.dumps(
                        {"locals": locs, "body": body}, sort_keys=True, separators=(",", ":")
                    )
                    if key in seen_bodies:
                        continue
                    seen_bodies.add(key)
                    digest = hashlib.sha256(key.encode("utf-8")).hexdigest()[:12]
                    uses_call = _body_uses_call_local(body)
                    deduped.append((wrapped, locs, body, uses_call, digest))

                if is_root and enforce_call:
                    with_call = [d for d in deduped if d[3]]
                    if with_call:
                        deduped = with_call
                    else:
                        raise RuntimeError(f"root stage {sp.name} omitted required call_local")

                if sp.fixed_ir is None and sp.unit_cases and len(deduped) > 1:
                    scored: list[
                        tuple[
                            int,
                            int,
                            tuple[dict[str, Any], tuple[str, ...], list[dict[str, Any]], bool, str],
                        ]
                    ] = []
                    for order_i, item in enumerate(deduped):
                        sc = self._score_unit_cases(item[0], sp.unit_cases)
                        scored.append((sc, -order_i, item))
                    scored.sort(key=lambda t: (t[0], t[1]), reverse=True)
                    deduped = [t[2] for t in scored]
                    best_unit = scored[0][0]
                else:
                    best_unit = -1

                beam_cap = 1 if sp.fixed_ir is not None else max(1, int(max_stage_beam))
                beam_entries: list[tuple[PlannedFuncSpec, bool, str]] = []
                for wrapped, locs, _body, uses_call, digest in deduped[:beam_cap]:
                    beam_entries.append(
                        (
                            PlannedFuncSpec(
                                name=sp.name,
                                params=sp.params,
                                result=sp.result,
                                locals=locs,
                                depends_on=sp.depends_on,
                                ir=wrapped,
                                effect="mem_write" if sp.has_memory else "pure",
                            ),
                            uses_call,
                            digest,
                        )
                    )
                stage_beams.append(beam_entries)
                stages_summary.append(
                    {
                        "name": sp.name,
                        "fixed": sp.fixed_ir is not None,
                        "raw_candidates": len(raw_cands),
                        "unique_candidates": len(deduped),
                        "beam_kept": len(beam_entries),
                        "unit_cases": len(sp.unit_cases),
                        "best_unit_passed": best_unit if best_unit >= 0 else None,
                    }
                )
                name_to_sig[sp.name] = {
                    "params": list(sp.params),
                    "results": [sp.result],
                }

            total_possible = math.prod(len(b) for b in stage_beams) if stage_beams else 0
            mem_pages = 1 if (has_memory or any(s.has_memory for s in specs)) else None
            best_partial_pass = -1
            best_partial_tot = 0
            last_err = ""
            for rank_tuple, combo in _iter_stage_combinations(
                stage_beams,
                order=combination_order,
                max_combinations=max(1, int(max_combinations)),
            ):
                combos_tried += 1
                cands_evaluated += 1
                t_attempt = time.perf_counter()
                for s_i, r_i in enumerate(rank_tuple):
                    distinct_reached[s_i].add(r_i)
                planned = tuple(item[0] for item in combo)
                digests = [item[2] for item in combo]
                root_uses_call = bool(combo[-1][1])
                if enforce_call and not root_uses_call:
                    last_err = "root_missing_call_local"
                    attempt_failure_counts["static_call_gate"] += 1
                    attempt_records.append(
                        {
                            "combo_index": combos_tried,
                            "stage_names": [p.name for p in planned],
                            "stage_ranks": list(rank_tuple),
                            "stage_candidate_digests": digests,
                            "selected_edges": selected_edges,
                            "check_source": "static_call_gate",
                            "rejection_stage": "static_call_gate",
                            "e2e_passed": 0,
                            "e2e_total": 0,
                            "error_category": "root_missing_call_local",
                            "error_detail": "root_missing_call_local",
                            "elapsed_ms": round((time.perf_counter() - t_attempt) * 1000.0, 3),
                            "fallback_triggered": False,
                        }
                    )
                    continue
                outline = ModuleOutline(
                    export_name=export_name,
                    functions=planned,
                    memory_pages=mem_pages,
                    imports=tuple(imports or ()),
                    root=planned[-1].name,
                    end_to_end_cases=list(e2e_cases or []),
                    end_to_end_typed_cases=list(e2e_typed_cases or []),
                )
                try:
                    ver = self._decomposer.execute_outline(outline)
                except Exception as exc:
                    last_err = str(exc)
                    err_cat = _classify_dag_error(last_err)
                    if err_cat == "trap_fuel":
                        rej = "trap_fuel"
                    elif err_cat == "trap_oob":
                        rej = "trap_oob"
                    elif err_cat == "e2e_mismatch":
                        rej = "e2e_mismatch"
                    elif "trap" in last_err.lower():
                        rej = "trap_other"
                    else:
                        rej = "link_error"
                    attempt_failure_counts[rej] += 1
                    attempt_records.append(
                        {
                            "combo_index": combos_tried,
                            "stage_names": [p.name for p in planned],
                            "stage_ranks": list(rank_tuple),
                            "stage_candidate_digests": digests,
                            "selected_edges": selected_edges,
                            "check_source": "public_e2e"
                            if (e2e_cases or e2e_typed_cases)
                            else "link_only",
                            "rejection_stage": rej,
                            "e2e_passed": 0,
                            "e2e_total": 0,
                            "error_category": err_cat,
                            "error_detail": last_err[:160],
                            "elapsed_ms": round((time.perf_counter() - t_attempt) * 1000.0, 3),
                            "fallback_triggered": False,
                        }
                    )
                    continue
                if ver.get("ok"):
                    e2e_tot = int(ver.get("e2e_total") or 0)
                    e2e_pass = int(ver.get("e2e_passed") or 0)
                    e2e_ok = e2e_tot > 0 and e2e_pass == e2e_tot
                    if e2e_tot > 0 and not e2e_ok:
                        if e2e_pass > best_partial_pass:
                            best_partial_pass = e2e_pass
                            best_partial_tot = e2e_tot
                        attempt_failure_counts["e2e_mismatch"] += 1
                        attempt_records.append(
                            {
                                "combo_index": combos_tried,
                                "stage_names": [p.name for p in planned],
                                "stage_ranks": list(rank_tuple),
                                "stage_candidate_digests": digests,
                                "selected_edges": selected_edges,
                                "check_source": "public_e2e",
                                "rejection_stage": "e2e_mismatch",
                                "e2e_passed": e2e_pass,
                                "e2e_total": e2e_tot,
                                "error_category": "e2e_mismatch",
                                "error_detail": f"e2e_partial:{e2e_pass}/{e2e_tot}",
                                "elapsed_ms": round((time.perf_counter() - t_attempt) * 1000.0, 3),
                                "fallback_triggered": False,
                            }
                        )
                        continue
                    if require_behavioral_verify and not e2e_ok:
                        reason = "dag_link_only_no_e2e_cases"
                        attempt_failure_counts["no_e2e_cases"] += 1
                        attempt_records.append(
                            {
                                "combo_index": combos_tried,
                                "stage_names": [p.name for p in planned],
                                "stage_ranks": list(rank_tuple),
                                "stage_candidate_digests": digests,
                                "selected_edges": selected_edges,
                                "check_source": "link_only",
                                "rejection_stage": "no_e2e_cases",
                                "e2e_passed": e2e_pass,
                                "e2e_total": e2e_tot,
                                "error_category": "no_e2e_cases",
                                "error_detail": reason,
                                "elapsed_ms": round((time.perf_counter() - t_attempt) * 1000.0, 3),
                                "fallback_triggered": False,
                            }
                        )
                        continue

                    linked_mod = ver.get("linked_ir") or ver.get("module")
                    if helper_call_requirement == "inapplicable":
                        static_present: bool | None = None
                        exec_status = "inapplicable"
                        exec_details: list[dict[str, Any]] = []
                    else:
                        static_present = _linked_helpers_static_present(linked_mod)
                        if verify_helper_execution_runtime and isinstance(linked_mod, dict):
                            from .helper_library import inspect_helper_execution

                            public_cases: list[Any] = (
                                list(e2e_typed_cases) if e2e_typed_cases else list(e2e_cases or [])
                            )
                            linked_helpers = linked_mod.get("helpers")
                            n_helpers = (
                                len(linked_helpers) if isinstance(linked_helpers, list) else 0
                            )
                            exec_details = [
                                inspect_helper_execution(
                                    self._client,
                                    linked_mod,
                                    public_cases,
                                    helper_func_index=h_idx,
                                    check_output_sensitivity=check_helper_output_sensitivity,
                                )
                                for h_idx in range(n_helpers)
                            ]
                            exec_status = (
                                _aggregate_helper_exec_status(exec_details)
                                if exec_details
                                else "not_executed"
                            )
                        else:
                            exec_status = "unknown"
                            exec_details = []

                    if helper_call_requirement != "required":
                        legacy_verified = False
                    elif verify_helper_execution_runtime:
                        legacy_verified = bool(
                            static_present
                            and exec_status in ("executed_all_cases", "executed_some_cases")
                        )
                    else:
                        legacy_verified = bool(static_present)

                    attempt_records.append(
                        {
                            "combo_index": combos_tried,
                            "stage_names": [p.name for p in planned],
                            "stage_ranks": list(rank_tuple),
                            "stage_candidate_digests": digests,
                            "selected_edges": selected_edges,
                            "check_source": "public_e2e" if e2e_ok else "link_only",
                            "rejection_stage": "accepted",
                            "e2e_passed": e2e_pass,
                            "e2e_total": e2e_tot,
                            "error_category": "",
                            "error_detail": "",
                            "elapsed_ms": round((time.perf_counter() - t_attempt) * 1000.0, 3),
                            "fallback_triggered": False,
                        }
                    )
                    search_coverage = {
                        "combination_order": combination_order,
                        "max_combinations": int(max_combinations),
                        "combinations_evaluated": combos_tried,
                        "total_possible_combinations": total_possible,
                        "distinct_stage_candidates_reached": {
                            sp.name: len(distinct_reached[i]) for i, sp in enumerate(specs)
                        },
                        "first_passing_stage_ranks": list(rank_tuple),
                        "fallback_triggered": False,
                    }
                    return CompositionalExecResult(
                        ok=True,
                        used_decomposition=True,
                        fallback_to_flat=False,
                        prediction=pred,
                        ir_module=linked_mod,
                        stage_count=len(planned),
                        wavefront_levels=list(ver.get("wavefront_levels") or []),
                        wasm_bytes=int(ver.get("wasm_bytes") or 0),
                        reason="decomposed_verified" if e2e_ok else "decomposed_linked_only",
                        e2e_verified=e2e_ok,
                        candidates_evaluated=cands_evaluated,
                        helper_calls_verified=legacy_verified,
                        stages_summary=stages_summary,
                        evidence_schema_version=DAG_EVIDENCE_SCHEMA_VERSION,
                        helper_call_requirement=helper_call_requirement,
                        static_target_present=static_present,
                        helper_execution_status=exec_status,
                        helper_execution_details=exec_details,
                        behavior_checked=bool(e2e_ok),
                        hidden_outcome="unknown",
                        combination_order=combination_order,
                        attempt_records=attempt_records,
                        attempt_failure_counts=dict(sorted(attempt_failure_counts.items())),
                        search_coverage=search_coverage,
                    )
                last_err = str(ver.get("error", "unknown"))
                err_cat = _classify_dag_error(last_err)
                if err_cat == "trap_fuel":
                    rej = "trap_fuel"
                elif err_cat in ("trap_oob", "other") and "trap" in last_err.lower():
                    rej = "trap_other"
                elif err_cat == "e2e_mismatch":
                    rej = "e2e_mismatch"
                else:
                    rej = "link_error"
                attempt_failure_counts[rej] += 1
                attempt_records.append(
                    {
                        "combo_index": combos_tried,
                        "stage_names": [p.name for p in planned],
                        "stage_ranks": list(rank_tuple),
                        "stage_candidate_digests": digests,
                        "selected_edges": selected_edges,
                        "check_source": "public_e2e"
                        if (e2e_cases or e2e_typed_cases)
                        else "link_only",
                        "rejection_stage": rej,
                        "e2e_passed": 0,
                        "e2e_total": 0,
                        "error_category": err_cat,
                        "error_detail": last_err[:160],
                        "elapsed_ms": round((time.perf_counter() - t_attempt) * 1000.0, 3),
                        "fallback_triggered": False,
                    }
                )

            if best_partial_pass >= 0:
                reason = f"dag_e2e_partial:{best_partial_pass}/{best_partial_tot}"
            elif reason == "dag_link_only_no_e2e_cases":
                pass
            elif last_err:
                subcat = _classify_dag_error(last_err)
                reason = f"dag_verify_failed:{subcat}:{last_err[:120]}"
        except Exception as exc:
            subcat = _classify_dag_error(str(exc))
            reason = f"dag_exec_error:{subcat}:{str(exc)[:120]}"
            attempt_failure_counts[subcat] += 1

        fb_search_coverage = {
            "combination_order": combination_order,
            "max_combinations": int(max_combinations),
            "combinations_evaluated": combos_tried,
            "total_possible_combinations": total_possible,
            "distinct_stage_candidates_reached": {
                sp.name: len(distinct_reached[i]) for i, sp in enumerate(specs)
            },
            "first_passing_stage_ranks": None,
            "fallback_triggered": True,
        }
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
            candidates_evaluated=cands_evaluated,
            helper_calls_verified=False,
            stages_summary=stages_summary,
            evidence_schema_version=DAG_EVIDENCE_SCHEMA_VERSION,
            helper_call_requirement=helper_call_requirement,
            static_target_present=None if helper_call_requirement == "inapplicable" else False,
            helper_execution_status=(
                "inapplicable" if helper_call_requirement == "inapplicable" else "not_executed"
            ),
            helper_execution_details=[],
            behavior_checked=False,
            hidden_outcome="unknown",
            combination_order=combination_order,
            attempt_records=attempt_records,
            attempt_failure_counts=dict(sorted(attempt_failure_counts.items())),
            search_coverage=fb_search_coverage,
        )
