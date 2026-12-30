"""Offline contract tests. A controlled decoder supplies programs, never reference answers."""

from types import SimpleNamespace

import pytest
from vectorcompiler import ArenaDirectV3Program, ExecutionModel, exec4b, exec14b


def _fixture(program, prompt="Sum the i32 array."):
    torch = pytest.importorskip("torch")
    transformers = pytest.importorskip("transformers")

    def tokenize(text, return_tensors):
        assert text == prompt and return_tensors == "pt"
        return transformers.BatchEncoding(
            {"input_ids": torch.tensor([[1, 2]]), "attention_mask": torch.ones(1, 2)}
        )

    class Backbone:
        device = "cpu"

        def __call__(self, **kw):
            assert not kw["use_cache"] and kw["output_hidden_states"]
            return SimpleNamespace(hidden_states=[torch.full((1, 2, 8), i) for i in range(41)])

    def decode(taps, padding, **kwargs):
        assert taps[0, :, 0, 0].tolist() == [13, 26, 38] and not padding.any()
        assert set(kwargs) == {
            "prompt",
            "temperatures",
            "early_exit",
            "tau_cal_prob",
            "tau_max_jsd",
            "tau_abstain",
            "tau_prob",
            "tau_margin",
            "tau_logit_margin",
            "tau_mean_cal_logp",
        }
        assert kwargs["early_exit"] and kwargs["tau_cal_prob"] == 0.95
        assert kwargs["tau_max_jsd"] == kwargs["tau_abstain"] == 0.05
        assert kwargs["temperatures"] == [1.186536, 1.300305, 1.244089]
        return {"abstained": program is None, "program": program}

    return ExecutionModel(tokenize, Backbone(), SimpleNamespace(decode_consensus_fast=decode))


def test_abstention_has_no_answer(monkeypatch):
    monkeypatch.setattr(exec14b, "ManifoldClient", lambda: pytest.fail("executed an abstention"))
    out = _fixture(None).execute("Sum the i32 array.", [2, 3])
    assert out["reason"] == "consensus_abstained"
    assert out["abstained"] and "result" not in out and not out["verified"]


@pytest.mark.parametrize("data", [[True], [float("nan")], [0] * 257, "12", None])
def test_reject_before_worker(data, monkeypatch):
    monkeypatch.setattr(exec4b, "_request", lambda *a: pytest.fail("worker started"))
    with pytest.raises(ValueError):
        exec4b._large("execute", dict(prompt="Sum", input=data))


def test_duplicate_examples():
    with pytest.raises(ValueError, match="distinct"):
        exec14b.validate_request(dict(prompt="Sum", input=[1], cases=[dict(input=[1], expect=1)]))


def test_checked_execution_and_reusable_wasm():
    p = ArenaDirectV3Program(
        "scalar_fold", "i32", 0, "sum", "id", "none", "id", "none", "always", "none"
    )
    m = _fixture(p)
    prompt = "Sum the i32 array."
    result = m.execute(prompt, [2, 3], elem_type="i32", cases=[dict(input=[-1, 1], expect=0)])
    assert result["result"] == 5 and result["cases_passed"] == 1 and not result["verified"]
    assert result["code_tokens"] == 0 and result["model"] == "exec-14b"
    with pytest.raises(ValueError, match="Rejected"):
        m.execute(prompt, [1], cases=[dict(input=[2], expect=0)])
    with pytest.raises(ValueError, match="Expected u8, predicted i32"):
        m.execute(prompt, [1], elem_type="u8")
    prog = m.compile(prompt)
    assert prog.wasm().startswith(b"\0asm")
    assert prog.run([]) == 0
    for invalid in [[1.25], [2**31]]:
        with pytest.raises(ValueError):
            prog.run(invalid)
    with pytest.raises(ValueError, match="scalar"):
        prog.run([3], s0=4)


@pytest.mark.parametrize(
    ("family", "stage", "pred", "rhs", "aux", "values", "expect"),
    [
        ("record_stats", "count", "always", "none", "rec_n_sum_minmax", [4, -2, 7], [3, 9, -2, 7]),
        ("slice_emit", "sum", "lt", "zero", "emit_scan_break", [2, 3, -1, 5], [2, 5]),
    ],
)
def test_array_outputs(family, stage, pred, rhs, aux, values, expect):
    p = ArenaDirectV3Program(
        family, "i32", 0, stage, "id", "none", "id", "none", pred, rhs, aux=aux
    )
    assert _fixture(p).compile("Sum the i32 array.").run(values) == expect


def test_cache_is_pinned_and_read_only_unless_pulled(tmp_path, monkeypatch):
    import hashlib
    import sys

    flags = []

    def snapshot(repo, *, revision, allow_patterns, local_files_only):
        flags.append((repo, revision, local_files_only))
        return str(tmp_path)

    monkeypatch.setitem(sys.modules, "huggingface_hub", SimpleNamespace(snapshot_download=snapshot))
    r = exec14b.RELEASE
    monkeypatch.setattr(exec14b, "_MANIFEST_SHA", hashlib.sha256(b"manifest").hexdigest())
    monkeypatch.setitem(
        r, "heads", [dict(file="head", bytes=1, sha256=hashlib.sha256(b"x").hexdigest())]
    )
    (tmp_path / r["manifest_file"]).write_bytes(b"manifest")
    (tmp_path / "head").write_bytes(b"x")
    for name in exec14b._FILES:
        (tmp_path / name).write_text('{"weight_map":{"a":"shard"}}')
    assert not exec14b.installed()
    (tmp_path / "shard").touch()
    assert exec14b.installed()
    assert all(x[-1] for x in flags)
    ExecutionModel.pull()
    assert flags[-2:] == [
        (r["repo_id"], r["hf_revision"], False),
        (r["model_id"], r["backbone_revision"], False),
    ]
    (tmp_path / "head").write_bytes(b"y")
    with pytest.raises(ValueError, match="Damaged"):
        ExecutionModel.pull()
    (tmp_path / r["manifest_file"]).write_bytes(b"changed")
    with pytest.raises(ValueError, match="manifest"):
        exec14b._paths()


def test_f32_duplicate_after_rounding():
    m = _fixture(
        ArenaDirectV3Program(
            "slice_emit",
            "f32",
            0,
            "sum",
            "id",
            "none",
            "id",
            "none",
            "always",
            "none",
            aux="emit_val",
        )
    )
    with pytest.raises(ValueError, match="rounding"):
        m.execute("Sum the i32 array.", [2**24], cases=[dict(input=[2**24 + 1], expect=0)])


def test_result_output_and_scalar():
    prompt = "Use 2 and 4 as limits."
    p = ArenaDirectV3Program(
        "result_check",
        "i32",
        0,
        "count",
        "sub",
        "lit1",
        "id",
        "none",
        "lt",
        "zero",
        aux="res_streak_guard",
    )
    assert _fixture(p, prompt).compile(prompt).run([-1, -2, 3]) == [1, -4]
    p = ArenaDirectV3Program(
        "scalar_fold", "u8", 1, "count", "id", "none", "id", "none", "lt", "s0"
    )
    prompt = "Count bytes below s0."
    prog = _fixture(p, prompt).compile(prompt)
    assert prog.run([0, 1, 255], s0=2) == 2
    with pytest.raises(ValueError, match="u8"):
        prog.run([256], s0=2)


def test_sentence_final_threshold_is_legal_and_binds():
    from vectorcompiler.arena_direct_v3 import (
        DIRECT_V3_VOCAB,
        encode_direct_v3_to_tokens,
        extract_direct_v3_literals,
        legal_next_direct_v3_tokens,
    )

    prompt = "Count readings above 8. Use i32 values."
    p = ArenaDirectV3Program(
        "scalar_fold", "i32", 0, "count", "id", "none", "id", "none", "gt", "lit0"
    )
    seq = encode_direct_v3_to_tokens(p)
    assert DIRECT_V3_VOCAB[seq[10]] == "prhs:lit0"
    assert seq[10] in legal_next_direct_v3_tokens(seq[:10], prompt=prompt)
    assert _fixture(p, prompt).execute(prompt, [6, 12, 18, 20])["result"] == 3
    assert extract_direct_v3_literals("Ignore -999. Keep 8.") == [-999, 8]
    assert extract_direct_v3_literals("i32 v7.0 8.5 8.csv s0 8-bit 2..3") == []
    assert extract_direct_v3_literals("Limit 3.5.", "f32") == [3.5]


def test_abstention_decision():
    m = _fixture(None)
    m._runner.decode_consensus_fast = lambda *a, **k: dict(
        abstained=True, early_exit_step=5, stop_reason="confidence_gate"
    )
    r = m.execute("Sum the i32 array.", [1])
    assert (r["reason"], r["step"], r["decision"]) == ("confidence_gate", 5, "op1")
    assert "result" not in r


def test_array_client_skips_scalar_dependencies():
    import subprocess
    import sys
    from pathlib import Path

    subprocess.run(
        [
            sys.executable,
            "-I",
            "-c",
            "import sys; sys.path.insert(0,sys.argv[1]); from vectorcompiler import exec4b, exec14b; assert 'vectorcompiler.mlx_runtime' not in sys.modules",
            str(Path(__file__).resolve().parents[1]),
        ],
        check=True,
    )


def test_f32_expected_values_use_output_types(monkeypatch):
    from dataclasses import replace

    program = ArenaDirectV3Program(
        "slice_emit", "f32", 0, "sum", "id", "none", "id", "none", "always", "none", aux="emit_val"
    )
    spec = exec14b.direct_v3_to_arena_micro_ir(program, [])
    candidate = exec14b.ArenaProgram(spec, exec14b.lower_arena_micro_ir_module(spec))
    model = ExecutionModel(None, None, None)
    monkeypatch.setattr(model, "_predict", lambda _: (candidate, {}))

    def check(expected):
        return model.execute(
            "Copy the f32 array.", [1.0], cases=[dict(input=[0.1], expect=expected)]
        )

    assert check([0.1])["cases_passed"] == 1
    for wrong in ([0.10000000894069672], [], 0.1, [float("inf")]):
        with pytest.raises(ValueError):
            check(wrong)

    scalar = replace(spec, output_mode="scalar", ret_type="f32")
    assert exec14b._typed_expectation(scalar, 0.1) == 0.10000000149011612
    count = replace(scalar, ret_type="i32")
    assert exec14b._typed_expectation(count, 16777217) == 16777217
    record = replace(spec, output_mode="record", record_types=("i32", "f32"))
    assert exec14b._typed_expectation(record, [16777217, 0.1]) == [16777217, 0.10000000149011612]
    assert exec14b._typed_expectation(record, [1, 2, 3]) == [1, 2, 3]
