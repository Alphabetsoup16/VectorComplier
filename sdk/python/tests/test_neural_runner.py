"""CPU unit tests for the pinned neural runner (`vectorcompiler.neural`)."""

from __future__ import annotations

import hashlib
import json
import struct
import tempfile
from pathlib import Path
from typing import Any

import pytest
from vectorcompiler import MODEL_ALIASES, PinnedHeadArtifact, resolve_pinned_head
from vectorcompiler.auto import (
    AutoExecutableModel,
    ExecutableOutput,
    RuntimeProvenance,
    VerificationVerdict,
)
from vectorcompiler.neural import (
    TYPED_VOCAB_NAMES_V4,
    TYPED_VOCAB_NAMES_V5,
    run_neural_inference,
    vocab_for_version,
)


def _write_fake_head(path: Path, meta: dict[str, str]) -> str:
    hdr = json.dumps({"__metadata__": meta}, separators=(",", ":")).encode("utf-8")
    blob = struct.pack("<Q", len(hdr)) + hdr
    path.write_bytes(blob)
    return hashlib.sha256(blob).hexdigest()


def test_vocab_v4_v5_sizes_and_trainer_parity() -> None:
    assert len(TYPED_VOCAB_NAMES_V4) == 160
    assert len(TYPED_VOCAB_NAMES_V5) == 172
    assert vocab_for_version("v4") == TYPED_VOCAB_NAMES_V4
    assert vocab_for_version("v5") == TYPED_VOCAB_NAMES_V5
    assert TYPED_VOCAB_NAMES_V5[160:] == (
        "i32_lit_0",
        "i32_lit_1",
        "i32_lit_2",
        "i32_lit_3",
        "i32_lit_4",
        "i32_lit_5",
        "i32_lit_6",
        "i32_lit_7",
        "i64_lit_0",
        "i64_lit_1",
        "i64_lit_2",
        "i64_lit_3",
    )
    trainer_src = (
        Path(__file__).resolve().parents[3] / "mlx" / "train_v40_sft_cloud.py"
    ).read_text(encoding="utf-8")
    for tok in (TYPED_VOCAB_NAMES_V4[0], TYPED_VOCAB_NAMES_V4[159]):
        assert f'"{tok}"' in trainer_src


def test_resolve_pinned_head_verifies_and_rejects_tampered_sha256() -> None:
    meta = {
        "arch": "qwen25_native_wasm_head_v1",
        "d_model": "5120",
        "layer_split": "20",
        "n_layers": "40",
        "vocab_size": "172",
        "lora_rank": "32",
        "lora_alpha": "64",
        "num_think_tokens": "8",
        "prompt_conditioning": "sig_header_v2",
        "ir_vocab_version": "v5",
        "max_prompt_len": "160",
    }
    with tempfile.TemporaryDirectory() as td:
        p = Path(td) / "qwen3_14b_exec_v5_ir172.safetensors"
        sha = _write_fake_head(p, meta)
        art = resolve_pinned_head(
            "manifold-exec-14b-v5",
            {
                "head_file": p.name,
                "hf_revision": "f3c662e9e21c157257a9d88f5ee5a39336a7295e",
                "head_sha256": sha,
            },
            head_path=p,
            verify_sha256=True,
        )
        assert isinstance(art, PinnedHeadArtifact)
        assert art.sha256 == sha
        assert art.metadata["ir_vocab_version"] == "v5"

        with pytest.raises(ValueError, match="SHA-256 mismatch"):
            resolve_pinned_head(
                "manifold-exec-14b-v5",
                {"head_file": p.name, "head_sha256": "0" * 64},
                head_path=p,
                verify_sha256=True,
            )


def test_run_neural_inference_reports_loaded_head_provenance() -> None:
    add_ir = {
        "program_ir_version": 2,
        "export_name": "run",
        "func": {
            "sig": {"params": ["i32", "i32"], "results": ["i32"]},
            "locals": [],
            "body": [
                {"op": "local_get", "index": 0},
                {"op": "local_get", "index": 1},
                {"op": "i32_add"},
                {"op": "return"},
            ],
        },
    }

    class _FakeBackend:
        backend_name = "mlx_native_wasm_head"

        def decode_greedy(self, *_args: Any, **_kwargs: Any) -> tuple[list[str], dict[str, Any]]:
            return ["local_get_0", "local_get_1", "i32_add", "return"], add_ir

    with AutoExecutableModel.from_pretrained("manifold-exec-14b-v5") as m:
        mc = m._get_client()
        v_bin = m._vectorc_bin
        assert v_bin is not None
        spec = MODEL_ALIASES["manifold-exec-14b-v5"]
        art = PinnedHeadArtifact(
            model_id="manifold-exec-14b-v5",
            head_path=Path("fake.safetensors"),
            head_file=str(spec["head_file"]),
            hf_repo=str(spec["hf_repo"]),
            hf_revision=str(spec["hf_revision"]),
            sha256=str(spec["head_sha256"]),
            metadata={"ir_vocab_version": "v5", "prompt_conditioning": "sig_header_v2"},
        )
        out = run_neural_inference(
            prompt="Given i32 (a, b), return a + b.",
            backend=_FakeBackend(),
            artifact=art,
            mc=mc,
            oracle=None,  # type: ignore[arg-type]
            vectorc_bin=v_bin,
            args=[19, 23],
            param_types=["i32", "i32"],
            result_type="i32",
            requested_model_id="manifold-exec-14b-v5",
            requested_head_file=str(spec["head_file"]),
            requested_hf_revision=str(spec["hf_revision"]),
            requested_head_sha256=str(spec["head_sha256"]),
            provenance_cls=RuntimeProvenance,
            verdict_cls=VerificationVerdict,
            output_cls=ExecutableOutput,
        )
        assert out.answer == 42
        assert out.mode == "neural_synthesized"
        assert out.code_tokens_emitted == 0
        assert out.provenance is not None
        assert out.provenance.execution_backend == "mlx_native_wasm_head"
        assert out.provenance.child_llm_head_loaded is True
        assert out.provenance.child_loaded_head_sha256 == spec["head_sha256"]
        assert out.provenance.requested_head_matches_child is True
