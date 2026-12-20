"""Tests for `v29` AlignedResultProjector and `v30` Universal Executable Head spec & CLI."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np
import pytest
from vectorcompiler import (
    RESULT_SYMBOLS,
    AlignedResultProjector,
    ExecutableHeadSpec,
    ExecutionResultSpec,
    SinglePassLatentGate,
    attach_executable_head,
    encode_result_symbol_ids,
    inspect_checkpoint_header,
)
from vectorcompiler.cli import main as cli_main

ROOT = Path(__file__).resolve().parents[3]


def test_encode_result_symbol_ids_all_kinds() -> None:
    s_pos = encode_result_symbol_ids(
        ExecutionResultSpec("i32", scalar_value=76416.0, int_value=76416)
    )
    assert RESULT_SYMBOLS[s_pos[0]] == "<START>"
    assert RESULT_SYMBOLS[s_pos[-1]] == "<END>"
    assert "".join(RESULT_SYMBOLS[i] for i in s_pos[1:-1]) == "76416"

    s_neg = encode_result_symbol_ids(ExecutionResultSpec("i64", scalar_value=-42.0, int_value=-42))
    assert "".join(RESULT_SYMBOLS[i] for i in s_neg[1:-1]) == "-42"

    s_flt = encode_result_symbol_ids(ExecutionResultSpec("f32", scalar_value=3.25))
    assert "".join(RESULT_SYMBOLS[i] for i in s_flt[1:-1]) == "3.25"

    s_bytes = encode_result_symbol_ids(ExecutionResultSpec("bytes", byte_len=128))
    assert "".join(RESULT_SYMBOLS[i] for i in s_bytes[1:-1]) == "128"

    s_trap = encode_result_symbol_ids(ExecutionResultSpec("trap", verified_ok=False))
    assert [RESULT_SYMBOLS[i] for i in s_trap] == ["<START>", "<TRAP>", "<END>"]

    # Truncates cleanly while preserving <START>/<END>
    s_trunc = encode_result_symbol_ids(
        ExecutionResultSpec("i64", int_value=1234567890), max_slots=6
    )
    assert len(s_trunc) == 6
    assert RESULT_SYMBOLS[s_trunc[0]] == "<START>"
    assert RESULT_SYMBOLS[s_trunc[-1]] == "<END>"


def test_aligned_result_projector_roundtrip_and_header(tmp_path: Path) -> None:
    proj = AlignedResultProjector.random_init(
        d_model=32, n_global=2, max_slots=16, hidden_dim=16, seed=7, source_model="test"
    )
    hs = np.ones((5, 32), dtype=np.float32)
    spec = ExecutionResultSpec("i32", scalar_value=-90125.0, int_value=-90125)
    out = proj.project(spec, hs)
    assert out.shape == (2 + 8, 32)  # 2 global + (<START>, '-', 5 digits, <END>) = 10
    assert bool(np.isfinite(out).all())

    p32 = tmp_path / "proj32.safetensors"
    proj.save(p32, dtype="float32")
    hdr32 = inspect_checkpoint_header(p32)
    assert hdr32.arch == "vc_aligned_result_projector_v2"
    assert hdr32.param_count == proj.param_count
    assert np.allclose(out, AlignedResultProjector.load(p32).project(spec, hs), atol=1e-5)

    p16 = tmp_path / "proj16.safetensors"
    proj.save(p16, dtype="float16")
    assert np.allclose(out, AlignedResultProjector.load(p16).project(spec, hs), atol=5e-3)


def test_executable_head_spec_manifests_and_attach(tmp_path: Path) -> None:
    llama_manifest = ROOT / "models" / "executable_head_llama31_8b_v30.json"
    spec_l = ExecutableHeadSpec.from_file(llama_manifest)
    assert spec_l.backbone["family"] == "llama"
    assert "llama31_8b_v19_sft" in spec_l.components["wasm_head"]["checkpoint"]

    qwen_manifest = ROOT / "models" / "executable_head_qwen3_14b_v30.json"
    if qwen_manifest.is_file():
        spec_q = ExecutableHeadSpec.from_file(qwen_manifest)
        assert spec_q.backbone["family"] == "qwen3"
        assert spec_q.parameter_budget["pct_of_backbone"] < 1.0

    # Reject invalid layer_split >= n_layers
    bad_dict: dict[str, Any] = spec_l.to_dict()
    bad_dict["backbone"]["layer_split"] = bad_dict["backbone"]["n_layers"]
    with pytest.raises(ValueError, match="layer_split"):
        ExecutableHeadSpec.from_dict(bad_dict)

    # Attach live gate + projector and verify routing & readiness report
    gate = SinglePassLatentGate.random_init(d_model=16, hidden_dim=8, seed=1)
    gate.w_bin.fill(0.0)
    gate.b_bin.fill(8.0)
    gate_path = tmp_path / "gate.safetensors"
    gate.save(gate_path, dtype="float32")

    proj = AlignedResultProjector.random_init(d_model=16, hidden_dim=8, seed=2)
    proj_path = tmp_path / "proj.safetensors"
    proj.save(proj_path, dtype="float32")

    bundle = attach_executable_head(
        llama_manifest, gate_weights=gate_path, projector_weights=proj_path
    )
    rep = bundle.readiness_report()
    assert rep["attached"]["gate"] is True
    assert rep["attached"]["projector"] is True
    dec = bundle.classify_and_route(
        {"messages": [{"role": "user", "content": "explain popcount"}]},
        hidden_states=np.ones((3, 16), dtype=np.float32),
    )
    assert dec.target == "latent"


def test_cli_inspect_head_and_benchmark_card(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    proj = AlignedResultProjector.random_init(d_model=16, hidden_dim=8, seed=5)
    proj_path = tmp_path / "proj.safetensors"
    proj.save(proj_path, dtype="float32")

    rc1 = cli_main(["inspect-head", str(proj_path), "--json"])
    assert rc1 == 0
    j1 = json.loads(capsys.readouterr().out)
    assert j1["arch"] == "vc_aligned_result_projector_v2"
    assert j1["param_count"] == proj.param_count

    llama_manifest = ROOT / "models" / "executable_head_llama31_8b_v30.json"
    rc2 = cli_main(["inspect-head", str(llama_manifest), "--json"])
    assert rc2 == 0
    j2 = json.loads(capsys.readouterr().out)
    assert j2["head_id"] == "vc-executable-head-llama31-8b-v30"

    card_path = tmp_path / "card.json"
    card_path.write_text(
        json.dumps(
            {
                "milestone": "v30",
                "headline_metrics": [{"label": "test", "value": "1/1", "source": "unit"}],
            }
        ),
        encoding="utf-8",
    )
    rc3 = cli_main(["benchmark-card", "--card-path", str(card_path), "--json"])
    assert rc3 == 0
    assert json.loads(capsys.readouterr().out)["milestone"] == "v30"
