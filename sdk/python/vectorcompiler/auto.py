"""Zero-dependency high-level loader (`AutoExecutableModel.from_pretrained(...)`).

Provides a 3-line public API over the local Rust `manifold mcp` synthesizer/verifier
and Wasmtime sandbox (zero mandatory Python deps, `0` emitted source-code tokens,
standalone `.wasm` export, and lazy Rust/Python/C decompilation):

    from vectorcompiler import AutoExecutableModel

    with AutoExecutableModel.from_pretrained("manifold-exec-14b-v5") as model:
        out = model.run("Compute i32 a * b + c", io="2,3,5->11; 7,4,1->29; 0,9,4->4", args=[317, 241, 19])
        print(out.answer)                 # 76416
        print(out.provenance.to_dict())   # reports backend="rust_manifold_mcp", child_llm_head_loaded=False
        out.save_wasm("kernel.wasm")

Note: `AutoExecutableModel` does NOT download or run the PyTorch/MLX `Qwen3` backbone
or neural `qwen3_*_exec_*.safetensors` head inside `manifold mcp`. Every
`ExecutableOutput.provenance` reports what the child process actually loaded (pass
`require_neural_head=True` to fail closed if you need neural-head execution).
"""

from __future__ import annotations

import hashlib
import json
import os
import shutil
import subprocess
import tempfile
import time
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from ._contracts import evidence_domain, safety_outcome, typed_values, z3_proven
from .client import ManifoldClient, ManifoldError

WASM_MAGIC_V1 = b"\x00asm\x01\x00\x00\x00"

MODEL_ALIASES: dict[str, dict[str, Any]] = {
    "manifold-exec-4b": {
        "backbone": "Qwen/Qwen3-4B",
        "hf_repo": "swolf616/vectorcompiler",
        "hf_revision": "5fa194049a3c78a79e68fc32777d0117a6ac230a",
        "head_file": "qwen3_4b_exec_ir160.safetensors",
        "head_sha256": "c18d1b88022e8031f8592c7de8f73f415cc7ac399ed61331f1707f9e688ed61e",
        "gate_file": "qwen3_4b_h18_single_pass_gate.safetensors",
        "projector_file": "qwen3_4b_v33_vocab_result_projector.safetensors",
        "layer_split": 18,
        "n_layers": 36,
        "d_model": 2560,
        "vocab_size": 160,
        "head_size_mb": 64.67,
    },
    "manifold-exec-8b": {
        "backbone": "NousResearch/Meta-Llama-3.1-8B-Instruct",
        "hf_repo": "swolf616/vectorcompiler",
        "hf_revision": "5fa194049a3c78a79e68fc32777d0117a6ac230a",
        "head_file": "llama31_8b_v19_sft.safetensors",
        "head_sha256": "e38bea88e03c0c2fd41bcaf8b82dd26b97f8df443f46681a387fd23d7bf40ae1",
        "layer_split": 24,
        "n_layers": 32,
        "d_model": 4096,
        "head_size_mb": 50.05,
    },
    "manifold-exec-qwen3-8b": {
        "backbone": "Qwen/Qwen3-8B",
        "hf_repo": "swolf616/vectorcompiler",
        "hf_revision": "5fa194049a3c78a79e68fc32777d0117a6ac230a",
        "head_file": "qwen3_8b_exec_ir160.safetensors",
        "head_sha256": "98205f5a79308c1f797713d672f3fbf95041513a8801a7512ddf2a00c353bbbd",
        "layer_split": 18,
        "n_layers": 36,
        "d_model": 4096,
        "vocab_size": 160,
        "head_size_mb": 85.90,
    },
    "manifold-exec-14b": {
        "backbone": "Qwen/Qwen3-14B",
        "hf_repo": "swolf616/vectorcompiler",
        "hf_revision": "5fa194049a3c78a79e68fc32777d0117a6ac230a",
        "head_file": "qwen3_14b_exec_ir160.safetensors",
        "head_sha256": "225f9943915cd1a4acc20a7f13f8b877eb75edda7b18e702d8ccf1e3f964358f",
        "gate_file": "qwen3_14b_h20_single_pass_gate.safetensors",
        "ternary_gate_file": "qwen3_14b_h20_ternary_gate.safetensors",
        "interface_extractor_file": "qwen3_14b_h20_interface_extractor.safetensors",
        "drafter_file": "qwen3_14b_h20_ir160_drafter.safetensors",
        "dflash_drafter_file": "qwen3_14b_h20_dflash_drafter.safetensors",
        "dag_outliner_file": "qwen3_14b_h20_dag_outliner.safetensors",
        "zobs_repair_head_file": "qwen3_14b_h20_zobs_repair_head.safetensors",
        "projector_file": "qwen3_14b_h20_vocab_result_projector.safetensors",
        "layer_split": 20,
        "n_layers": 40,
        "d_model": 5120,
        "vocab_size": 160,
        "head_size_mb": 125.81,
    },
    "manifold-exec-4b-v5": {
        "backbone": "Qwen/Qwen3-4B",
        "hf_repo": "swolf616/vectorcompiler",
        "hf_revision": "aadbdf10579a312a60a1bcbc8b201fce824a6ad4",
        "head_file": "qwen3_4b_exec_v5_ir172.safetensors",
        "head_sha256": "717f19a4c391b23b2ca15672ba163385a579d36babd4a544b2d007ba55e898d7",
        "gate_file": "qwen3_4b_h18_single_pass_gate.safetensors",
        "projector_file": "qwen3_4b_v33_vocab_result_projector.safetensors",
        "layer_split": 18,
        "n_layers": 36,
        "d_model": 2560,
        "vocab_size": 172,
        "ir_vocab_version": "v5",
        "head_size_mb": 64.78,
    },
    "manifold-exec-14b-v5": {
        "backbone": "Qwen/Qwen3-14B",
        "hf_repo": "swolf616/vectorcompiler",
        "hf_revision": "f3c662e9e21c157257a9d88f5ee5a39336a7295e",
        "head_file": "qwen3_14b_exec_v5_ir172.safetensors",
        "head_sha256": "d59a62e9b6255f8a026cd4878a479a545a2c348f225379ea97983c6bfb49bba7",
        "gate_file": "qwen3_14b_h20_single_pass_gate.safetensors",
        "ternary_gate_file": "qwen3_14b_h20_ternary_gate.safetensors",
        "interface_extractor_file": "qwen3_14b_h20_interface_extractor.safetensors",
        "projector_file": "qwen3_14b_h20_vocab_result_projector.safetensors",
        "layer_split": 20,
        "n_layers": 40,
        "d_model": 5120,
        "vocab_size": 172,
        "ir_vocab_version": "v5",
        "head_size_mb": 126.04,
    },
    "manifold-exec-gemma4-12b": {
        "backbone": "google/gemma-4-12B-it",
        "hf_repo": "swolf616/vectorcompiler",
        "hf_revision": "5fa194049a3c78a79e68fc32777d0117a6ac230a",
        "head_file": "gemma4_12b_exec_sft.safetensors",
        "head_sha256": "ab86901020095a750831512768c46c20d580c81987b964a661ed349d8676965c",
        "layer_split": 40,
        "n_layers": 48,
        "d_model": 3840,
        "head_size_mb": 45.7,
        "status": "experimental",
    },
}


def _find_local_binary(name: str, explicit: str | Path | None = None) -> Path | None:
    if explicit is None:
        explicit = os.environ.get(f"{name.upper()}_BIN") or None
    if explicit is not None:
        p = Path(explicit)
        if p.is_file():
            return p
        raise FileNotFoundError(f"Explicit `{name}` binary not found: {p}")
    repo_root = Path(__file__).resolve().parents[3]
    for profile in ("release", "debug"):
        cand = repo_root / "target" / profile / name
        if cand.is_file():
            return cand
    found = shutil.which(name)
    return Path(found) if found else None


@dataclass(frozen=True, slots=True)
class VerificationVerdict:
    """Threat-model-aligned verification verdict (`schema_version = 2`).

    Explicitly separates structural WebAssembly validity, bounded I/O test agreement,
    reflexive self-check sanity (`ir == ir`), and formal Z3 proof against an independent
    reference or safety contract so a wrong-but-valid program can never earn a
    task-correctness proof badge by comparison with itself.
    """

    tier: str
    structural_valid: bool
    test_agreement: bool | None
    self_check_ok: bool | None
    contract_proven: bool
    stated_property: str
    domain: str
    solver_outcome: str
    schema_version: int = 2

    def to_dict(self) -> dict[str, Any]:
        return {
            "schema_version": self.schema_version,
            "tier": self.tier,
            "structural_valid": self.structural_valid,
            "test_agreement": self.test_agreement,
            "self_check_ok": self.self_check_ok,
            "contract_proven": self.contract_proven,
            "stated_property": self.stated_property,
            "domain": self.domain,
            "solver_outcome": self.solver_outcome,
        }


@dataclass(frozen=True, slots=True)
class RuntimeProvenance:
    """Child-reported execution provenance separating requested alias from loaded weights."""

    requested_model_id: str
    requested_head_file: str | None
    requested_hf_revision: str | None
    requested_head_sha256: str | None
    execution_backend: str
    child_server_version: str
    child_llm_head_loaded: bool
    child_loaded_head_file: str | None
    child_loaded_head_revision: str | None
    child_loaded_head_sha256: str | None
    child_typed_weights_file: str | None
    child_typed_weights_sha256: str | None
    requested_head_matches_child: bool
    child_typed_comp_weights_file: str | None = None
    child_typed_comp_weights_sha256: str | None = None

    def to_dict(self) -> dict[str, Any]:
        return {
            "requested_model_id": self.requested_model_id,
            "requested_head_file": self.requested_head_file,
            "requested_hf_revision": self.requested_hf_revision,
            "requested_head_sha256": self.requested_head_sha256,
            "execution_backend": self.execution_backend,
            "child_server_version": self.child_server_version,
            "child_llm_head_loaded": self.child_llm_head_loaded,
            "child_loaded_head_file": self.child_loaded_head_file,
            "child_loaded_head_revision": self.child_loaded_head_revision,
            "child_loaded_head_sha256": self.child_loaded_head_sha256,
            "child_typed_weights_file": self.child_typed_weights_file,
            "child_typed_weights_sha256": self.child_typed_weights_sha256,
            "child_typed_comp_weights_file": self.child_typed_comp_weights_file,
            "child_typed_comp_weights_sha256": self.child_typed_comp_weights_sha256,
            "requested_head_matches_child": self.requested_head_matches_child,
        }


@dataclass(frozen=True, slots=True)
class ExecutableOutput:
    """Result returned by `AutoExecutableModel.run(...)`."""

    answer: int | float | str | None
    ir: dict[str, Any]
    wasm_bytes: bytes
    sha256: str
    z3_verified: bool
    latency_ms: float
    code_tokens_emitted: int = 0
    mode: str = "synthesized"
    model_id: str = "manifold-exec-4b"
    verdict: VerificationVerdict | None = None
    provenance: RuntimeProvenance | None = None

    def run_batch(
        self,
        rows: Sequence[Sequence[int | float]],
        *,
        client: ManifoldClient,
        fuel: int = 100_000,
        memory_hex: str | None = None,
    ) -> list[dict[str, Any]]:
        """Run the saved Wasm with a fresh instance and the same initial memory per row.

        Supply memory_hex explicitly to seed each row. A prior call's memory
        is never retained. An execution trap aborts the batch.
        """
        if not rows:
            return []
        if hashlib.sha256(self.wasm_bytes).hexdigest() != self.sha256:
            raise ValueError("Wasm digest mismatch")
        params = self.ir["func"]["sig"]["params"]
        cases = [{"typed_args": typed_values(params, row)} for row in rows]
        # Raw Wasm has no parsed IR for Manifold to infer memory policy from.
        # An explicit empty image enables declared memory without initializing bytes.
        if memory_hex is None and self.ir.get("memory_pages") is not None:
            memory_hex = ""
        with tempfile.TemporaryDirectory() as td:
            path = self.save_wasm(Path(td) / "batch.wasm")
            report = client.run(
                wasm_path=str(path),
                cases=cases,
                fuel=fuel,
                export=self.ir.get("export_name") or "run",
                memory_hex=memory_hex,
            )
        results = report.get("batch_results")
        if not isinstance(results, list) or len(results) != len(rows):
            raise RuntimeError("Incomplete batch results")
        return results

    def save_wasm(self, path: str | Path) -> Path:
        """Write standalone WebAssembly v1 bytes to `path` after verifying the magic header."""
        if not self.wasm_bytes.startswith(WASM_MAGIC_V1):
            raise ValueError("Refusing to write invalid WebAssembly bytes (bad magic header).")
        dest = Path(path)
        dest.parent.mkdir(parents=True, exist_ok=True)
        dest.write_bytes(self.wasm_bytes)
        return dest

    def wasmtime_command(
        self, *args: int | float | str, wasm_path: str | Path = "kernel.wasm"
    ) -> str:
        """Return a copy-pasteable stock `wasmtime --invoke run` command."""
        tail = " ".join(str(a) for a in args)
        base = f"wasmtime --invoke run {wasm_path}"
        return f"{base} {tail}".strip()

    def decompile(self, lang: str = "rust", *, binary: str | Path | None = None) -> str:
        """Lazily render human-readable source code (`rust`, `python`, `c`, `expr`) from IR."""
        with ManifoldClient(binary=binary) as mc:
            res = mc.decompile(self.ir, lang=lang)
        return str(res.get("source") or res.get("code") or "")


class AutoExecutableModel:
    """Drop-in high-level interface over VectorCompiler's executable heads and Rust engine."""

    def __init__(
        self,
        model_id: str,
        spec: Mapping[str, Any],
        *,
        manifold_bin: Path | None = None,
        vectorc_bin: Path | None = None,
        cache_dir: Path | None = None,
        backend: str = "rust",
        backbone_path: Path | str | None = None,
        head_artifact: Any = None,
        neural_backend: Any = None,
    ) -> None:
        self.model_id = str(model_id)
        self.spec = dict(spec)
        self._backend_kind = str(backend).lower()
        self._backbone_path = backbone_path
        self._head_artifact = head_artifact
        self._neural_backend = neural_backend
        self._manifold_bin = manifold_bin
        self._vectorc_bin = vectorc_bin
        self._cache_dir = cache_dir
        self._client: ManifoldClient | None = None
        self._oracle: Any = None

    @classmethod
    def from_pretrained(
        cls,
        model_id_or_path: str | Path = "manifold-exec-4b",
        *,
        manifold_bin: str | Path | None = None,
        vectorc_bin: str | Path | None = None,
        cache_dir: str | Path | None = None,
        backend: str = "rust",
        backbone_path: str | Path | None = None,
        head_path: str | Path | None = None,
        revision: str | None = None,
        verify_sha256: bool = True,
        require_neural_head: bool = False,
    ) -> AutoExecutableModel:
        """Resolve a model alias (`manifold-exec-4b`, `manifold-exec-4b-v5`, `manifold-exec-8b`,
        `manifold-exec-qwen3-8b`, `manifold-exec-14b`, `manifold-exec-14b-v5`,
        `manifold-exec-gemma4-12b`) or local directory.

        - `backend="rust"` (default): zero-dependency Rust `manifold mcp` synthesizer/verifier.
          Passing `require_neural_head=True` with `backend="rust"` fails closed.
        - `backend="mlx"` / `backend="torch"`: downloads & SHA-256-verifies the pinned
          safetensors head and runs true neural hidden-state → masked Macro-IR → Wasmtime
          execution with `child_llm_head_loaded=True` in `ExecutableOutput.provenance`.
        """
        raw = str(model_id_or_path).strip()
        key = raw.lower()
        if key == "exec-4b":
            from .model_store import installed

            if (
                backend != "mlx"
                or not verify_sha256
                or any(v is not None for v in (head_path, backbone_path, revision))
            ):
                raise ValueError(
                    "exec-4b requires backend='mlx' with its managed, verified weights"
                )
            spec, backbone_path, head_path = installed()
            resolved_id = key
        elif key in MODEL_ALIASES:
            spec = dict(MODEL_ALIASES[key])
            resolved_id = key
        elif Path(raw).exists():
            p = Path(raw)
            spec = {"backbone": str(p), "local_path": str(p)}
            resolved_id = p.name
        else:
            spec = {"backbone": raw, "hf_repo": raw}
            resolved_id = raw

        bkind = str(backend).strip().lower()
        if bkind not in ("rust", "mlx", "torch"):
            raise ValueError(f"Unsupported backend={backend!r}; expected 'rust', 'mlx', or 'torch'")

        if bkind == "rust" and require_neural_head:
            hf_repo = spec.get("hf_repo") or raw
            head_file = spec.get("head_file") or "<unspecified>"
            hf_rev = revision or spec.get("hf_revision") or "main"
            head_sha = spec.get("head_sha256") or "<unpinned>"
            raise RuntimeError(
                f"Cannot load neural head for `{resolved_id}` inside the zero-dependency "
                "`AutoExecutableModel` (`manifold mcp`) backend: it runs the local Rust "
                "synthesizer/verifier and does NOT load PyTorch/MLX backbones or safetensors heads. "
                f"Pass `backend='mlx'` or `backend='torch'`, or download `{hf_repo}/{head_file}` "
                f"at pinned `revision={hf_rev}` (sha256={head_sha})."
            )

        m_bin = _find_local_binary("manifold", manifold_bin)
        v_bin = _find_local_binary("vectorc", vectorc_bin)
        c_dir = (
            Path(cache_dir)
            if cache_dir is not None
            else Path.home() / ".cache" / "vectorcompiler" / "models"
        )
        head_artifact: Any = None
        neural_backend: Any = None
        if bkind in ("mlx", "torch"):
            from .neural import build_neural_backend, resolve_pinned_head

            head_artifact = resolve_pinned_head(
                resolved_id,
                spec,
                head_path=head_path,
                revision=revision,
                verify_sha256=verify_sha256,
            )
            neural_backend = build_neural_backend(
                bkind, head_artifact, backbone_path=backbone_path or spec.get("backbone")
            )
        return cls(
            resolved_id,
            spec,
            manifold_bin=m_bin,
            vectorc_bin=v_bin,
            cache_dir=c_dir,
            backend=bkind,
            backbone_path=backbone_path,
            head_artifact=head_artifact,
            neural_backend=neural_backend,
        )

    def _get_client(self) -> ManifoldClient:
        if self._client is None:
            self._client = ManifoldClient(binary=self._manifold_bin)
            self._client.__enter__()
        return self._client

    def runtime_provenance(self) -> RuntimeProvenance:
        """Return child-reported runtime provenance from the active `manifold mcp` server."""
        mc = self._get_client()
        srv = mc.server_info.get("serverInfo")
        srv_dict = srv if isinstance(srv, dict) else {}
        prov_raw = srv_dict.get("provenance")
        prov = prov_raw if isinstance(prov_raw, dict) else {}

        req_head = self.spec.get("head_file")
        req_rev = self.spec.get("hf_revision")
        req_sha = self.spec.get("head_sha256")
        child_backend = str(prov.get("backend") or "rust_manifold_mcp_unreported")
        child_ver = str(prov.get("binary_version") or srv_dict.get("version") or "unknown")
        child_llm_loaded = bool(prov.get("llm_exec_head_loaded", False))
        child_head_file = prov.get("llm_exec_head_file")
        child_head_rev = prov.get("llm_exec_head_revision")
        child_head_sha = prov.get("llm_exec_head_sha256")
        child_tw_file = prov.get("typed_weights_file")
        child_tw_sha = prov.get("typed_weights_sha256")
        child_comp_file = prov.get("typed_comp_weights_file")
        child_comp_sha = prov.get("typed_comp_weights_sha256")

        matches = bool(
            child_llm_loaded
            and req_head is not None
            and child_head_file == req_head
            and (req_sha is None or child_head_sha == req_sha)
        )
        return RuntimeProvenance(
            requested_model_id=self.model_id,
            requested_head_file=str(req_head) if req_head is not None else None,
            requested_hf_revision=str(req_rev) if req_rev is not None else None,
            requested_head_sha256=str(req_sha) if req_sha is not None else None,
            execution_backend=child_backend,
            child_server_version=child_ver,
            child_llm_head_loaded=child_llm_loaded,
            child_loaded_head_file=str(child_head_file) if child_head_file is not None else None,
            child_loaded_head_revision=str(child_head_rev) if child_head_rev is not None else None,
            child_loaded_head_sha256=str(child_head_sha) if child_head_sha is not None else None,
            child_typed_weights_file=str(child_tw_file) if child_tw_file is not None else None,
            child_typed_weights_sha256=str(child_tw_sha) if child_tw_sha is not None else None,
            child_typed_comp_weights_file=str(child_comp_file)
            if child_comp_file is not None
            else None,
            child_typed_comp_weights_sha256=str(child_comp_sha)
            if child_comp_sha is not None
            else None,
            requested_head_matches_child=matches,
        )

    def __enter__(self) -> AutoExecutableModel:
        return self

    def __exit__(self, *_exc: object) -> None:
        self.close()

    def close(self) -> None:
        if self._oracle is not None:
            self._oracle.close()
            self._oracle = None
        if self._neural_backend is not None and hasattr(self._neural_backend, "close"):
            self._neural_backend.close()
            self._neural_backend = None
        if self._client is not None:
            self._client.close()
            self._client = None

    def _compile_ir_to_wasm(self, ir: Mapping[str, Any]) -> bytes:
        v_bin = self._vectorc_bin or _find_local_binary("vectorc")
        if v_bin is None:
            raise FileNotFoundError(
                "Could not locate `vectorc` binary. Build with `cargo build --release --bin vectorc`."
            )
        with tempfile.TemporaryDirectory(prefix="vc-auto-") as td:
            vcir_path = Path(td) / "kernel.vcir"
            wasm_path = Path(td) / "kernel.wasm"
            vcir_path.write_text(json.dumps(dict(ir)), encoding="utf-8")
            subprocess.run(
                [str(v_bin), "compile", "-i", str(vcir_path), "-o", str(wasm_path)],
                check=True,
                capture_output=True,
                text=True,
            )
            data = wasm_path.read_bytes()
        if not data.startswith(WASM_MAGIC_V1):
            raise ManifoldError("Compiled output is not a valid WebAssembly v1 binary.")
        return data

    def run(
        self,
        prompt: str = "",
        *,
        io: str | None = None,
        args: Sequence[int | float] | None = None,
        ir: Mapping[str, Any] | None = None,
        reference_ir: Mapping[str, Any] | None = None,
        safety_contract: Mapping[str, Any] | None = None,
        param_types: Sequence[str] | None = None,
        result_type: str | None = None,
        locals_: Sequence[str] | None = None,
        helpers: list[dict[str, Any]] | None = None,
        imports: list[dict[str, Any]] | None = None,
        has_memory: bool | None = None,
        memory_pages: int | None = None,
        memory_hex: str | None = None,
        verify: bool = True,
        effort: str | None = None,
        budget_ms: int | None = None,
    ) -> ExecutableOutput:
        """Compile verified WebAssembly (`0` code tokens), optionally verify, and execute.

        Verdict semantics follow `docs/THREAT_MODEL.md`:
        - `z3_verified` / `verdict.contract_proven` is `True` ONLY when an independent
          `reference_ir` or `safety_contract` is supplied and proven by Z3.
        - Without an independent reference/contract, `verify=True` runs a reflexive
          `self_check_ok` sanity check (`ir == ir`) that is explicitly kept separate from
          `contract_proven`.
        """
        t0 = time.perf_counter()
        neural = ir is None and self._neural_backend is not None and self._head_artifact is not None
        if neural and any(v is not None for v in (io, effort, budget_ms)):
            raise ValueError("io, effort and budget_ms require the synthesis backend")
        if not neural and any(
            v is not None for v in (locals_, helpers, imports, has_memory, memory_pages)
        ):
            raise ValueError("Neural interface options require a neural backend")
        if memory_hex is not None and args is None:
            raise ValueError("memory_hex requires execution args")
        if reference_ir is not None and safety_contract is not None:
            raise ValueError("Supply one verification target per run")
        mc = self._get_client()
        if neural:
            from .mask import MaskOracle
            from .neural import run_neural_inference

            if self._oracle is None:
                self._oracle = MaskOracle(mode="typed_wasm", binary=self._manifold_bin)
                self._oracle.__enter__()
            v_bin = self._vectorc_bin or _find_local_binary("vectorc")
            if v_bin is None:
                raise FileNotFoundError(
                    "Could not locate `vectorc` binary. Build with `cargo build --release --bin vectorc`."
                )
            out_neural: ExecutableOutput = run_neural_inference(
                prompt=prompt,
                backend=self._neural_backend,
                artifact=self._head_artifact,
                mc=mc,
                oracle=self._oracle,
                vectorc_bin=v_bin,
                args=args,
                param_types=param_types,
                result_type=result_type,
                locals_=locals_,
                helpers=helpers,
                imports=imports,
                has_memory=has_memory,
                memory_pages=memory_pages,
                memory_hex=memory_hex,
                reference_ir=reference_ir,
                safety_contract=safety_contract,
                verify=verify,
                requested_model_id=self.model_id,
                requested_head_file=(
                    str(self.spec["head_file"]) if self.spec.get("head_file") else None
                ),
                requested_hf_revision=(
                    str(self.spec["hf_revision"]) if self.spec.get("hf_revision") else None
                ),
                requested_head_sha256=(
                    str(self.spec["head_sha256"]) if self.spec.get("head_sha256") else None
                ),
                provenance_cls=RuntimeProvenance,
                verdict_cls=VerificationVerdict,
                output_cls=ExecutableOutput,
            )
            return out_neural

        test_agreement: bool | None = None
        if ir is not None:
            module_ir = dict(ir)
            mode = "compiled_ir"
        else:
            synth_kwargs: dict[str, Any] = {
                "effort": effort if effort is not None else "balanced",
                "budget_ms": budget_ms if budget_ms is not None else 8000,
            }
            if param_types is not None:
                synth_kwargs["param_types"] = list(param_types)
                synth_kwargs["result_type"] = result_type or "i32"
            spec_str = io if io is not None else prompt
            if not spec_str.strip():
                raise ValueError("Provide either `ir`, `io`, or a non-empty `prompt`.")
            if io is not None and prompt.strip():
                synth_kwargs["prompt"] = prompt
                synth_kwargs["io"] = io
                res = mc.synth(**synth_kwargs)
            else:
                res = mc.synth(spec_str, **synth_kwargs)
            if not res.get("ok") or not isinstance(res.get("module"), dict):
                raise ManifoldError(f"Synthesis failed: {res.get('error') or res}")
            module_ir = dict(res["module"])
            mode = "synthesized"
            if io is not None:
                test_agreement = bool(res.get("ok"))

        result_type = (
            ((module_ir.get("func") or {}).get("sig") or {}).get("results")
            or [result_type or "i32"]
        )[0]
        wasm_bytes = self._compile_ir_to_wasm(module_ir)
        structural_valid = wasm_bytes.startswith(WASM_MAGIC_V1)
        sha256 = hashlib.sha256(wasm_bytes).hexdigest()

        self_check_ok: bool | None = None
        contract_proven = False
        stated_property = "none"
        domain = "structural_wasm_v1"
        solver_outcome = "not_run"

        if verify:
            if reference_ir is not None:
                proof = mc.verify(dict(reference_ir), module_ir, solver="z3")
                contract_proven = z3_proven(proof)
                stated_property = "independent_equivalence"
                domain = evidence_domain(proof, result_type)
                solver_outcome = (
                    "proven"
                    if contract_proven
                    else ("refuted" if proof.get("equivalent") is False else "unknown")
                )
            elif safety_contract is not None:
                cert = mc.certify_contracts(
                    module_ir, [dict(safety_contract)], solver="z3", proof_only=True
                )
                kind = str(safety_contract.get("kind") or "custom")
                stated_property = f"safety_contract:{kind}"
                domain = evidence_domain(cert, result_type)
                solver_outcome = safety_outcome(cert, kind)
                contract_proven = solver_outcome == "proven"
            else:
                proof = mc.verify(module_ir, module_ir, solver="z3")
                self_check_ok = bool(proof.get("equivalent"))
                stated_property = "self_equivalence_sanity_only"
                domain = "bounded_io_cases" if test_agreement is not None else "structural_wasm_v1"
                solver_outcome = "self_check_only"

        if not structural_valid:
            tier = "failed"
        elif contract_proven:
            tier = "formally_proven_z3"
        elif reference_ir is not None or safety_contract is not None:
            tier = "failed"
        elif test_agreement is True:
            tier = "verified_cases_bounded"
        else:
            tier = "valid_wasm_unverified_zero_shot"

        verdict = VerificationVerdict(
            tier=tier,
            structural_valid=structural_valid,
            test_agreement=test_agreement,
            self_check_ok=self_check_ok,
            contract_proven=contract_proven,
            stated_property=stated_property,
            domain=domain,
            solver_outcome=solver_outcome,
        )

        answer: int | float | str | None = None
        if args is not None:
            sig_params = list(((module_ir.get("func") or {}).get("sig") or {}).get("params") or [])
            run_res = mc.run(
                export=module_ir.get("export_name") or "run",
                ir=module_ir,
                typed_args=typed_values(sig_params, args),
                fuel=100_000,
                memory_hex=memory_hex,
            )
            scalar = run_res.get("result_scalar") or {}
            answer = scalar.get("value")

        latency_ms = round((time.perf_counter() - t0) * 1000.0, 2)
        return ExecutableOutput(
            answer=answer,
            ir=module_ir,
            wasm_bytes=wasm_bytes,
            sha256=sha256,
            z3_verified=contract_proven,
            latency_ms=latency_ms,
            code_tokens_emitted=0,
            mode=mode,
            model_id=self.model_id,
            verdict=verdict,
            provenance=self.runtime_provenance(),
        )
