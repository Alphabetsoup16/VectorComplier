"""Exercise the public SDK boundaries against real local binaries, with no downloads."""

import json
import os
import shutil
from pathlib import Path
from types import SimpleNamespace

import pytest
from vectorcompiler._contracts import z3_proven
from vectorcompiler.auto import AutoExecutableModel
from vectorcompiler.router import build_verdict_assumptions


def module(*body, typ="i32"):
    return dict(
        program_ir_version=2,
        export_name="run",
        func=dict(
            sig=dict(params=[typ], results=[typ]), locals=[], body=[*body, dict(op="return")]
        ),
    )


x = dict(op="local_get", index=0)


def k(value):
    return dict(op="i32_const", value=value)


@pytest.fixture
def model():
    m = os.environ.get("MANIFOLD_BIN") or shutil.which("manifold")
    if not m or not Path(m).with_name("vectorc").exists() or not shutil.which("z3"):
        pytest.skip("requires local manifold, vectorc and Z3")
    with AutoExecutableModel(
        "local", {}, manifold_bin=Path(m), vectorc_bin=Path(m).with_name("vectorc")
    ) as auto:
        yield auto


def test_traps_are_observable(model):
    div = dict(op="i32_div_s")
    for ref, cand in [
        (module(x, k(-1), dict(op="i32_mul")), module(x, k(-1), div)),
        (module(k(0)), module(x, k(0), div, dict(op="drop"), k(0))),
    ]:
        out = model.run(ir=cand, reference_ir=ref)
        assert not out.z3_verified and out.verdict.solver_outcome == "refuted"
    assert model.run(ir=module(x, k(1), div), reference_ir=module(x)).z3_verified
    assert model.run(
        ir=module(x, k(-1), dict(op="i32_rem_s")), reference_ir=module(k(0))
    ).z3_verified


def test_sampling_is_not_proof(model, tmp_path):
    receipt = tmp_path / "receipt.json"
    pair = module(k(0)), module(x, k(43210), dict(op="i32_eq"))
    client = model._get_client()
    res = client.verify(*pair, solver="fuzz", receipt_out=str(receipt))
    assert res["equivalent"] and res["formal_equivalent"] is None
    assert json.loads(receipt.read_text()).get("formal_equivalent") is None
    assert not z3_proven(dict(res, formal_equivalent=True))
    assert build_verdict_assumptions(res)["tier"] != "formally_proven_z3"
    assert build_verdict_assumptions(client.verify(*pair, solver="z3"))["tier"] == "failed"


def test_typed_batch(model):
    out = model.run(ir=module(x, typ="f32"), args=[2.75], verify=False)
    assert out.answer == 2.75
    rows = out.run_batch([[1.5], [-0.25]], client=model._get_client())
    assert [r["result_scalar"]["value"] for r in rows] == [1.5, -0.25]
    with pytest.raises(ValueError, match="integer"):
        model.run(ir=module(x), args=[2.75], verify=False)


def test_neural_options(model, monkeypatch):
    from vectorcompiler import neural

    model._neural_backend = SimpleNamespace(close=lambda: None)
    model._head_artifact = SimpleNamespace()
    model._oracle = SimpleNamespace(__exit__=lambda *args: None, close=lambda: None)
    monkeypatch.setattr(neural, "run_neural_inference", lambda **kwargs: kwargs)
    with pytest.raises(ValueError, match="io"):
        model.run("double", io="1->2")
    opts = model.run("return an i64", locals_=["i64"], helpers=[], imports=[], memory_pages=2)
    assert opts["result_type"] is None and opts["locals_"] == ["i64"] and opts["memory_pages"] == 2
    model._oracle = None


def test_torch_checkpoint_decode(tmp_path, monkeypatch):
    torch = pytest.importorskip("torch")
    tr = pytest.importorskip("transformers")
    from safetensors.torch import save_file
    from vectorcompiler import neural
    from vectorcompiler._torch_head import ALL_TARGETS, MLP_PROJS, _DepthAwareNativeHead

    cfg = tr.Qwen3Config(
        vocab_size=128,
        hidden_size=32,
        num_hidden_layers=2,
        num_attention_heads=4,
        num_key_value_heads=2,
        intermediate_size=64,
        head_dim=8,
    )
    model = tr.Qwen3ForCausalLM(cfg).to(torch.bfloat16).eval()
    head = _DepthAwareNativeHead(
        model,
        layer_split=1,
        rank=2,
        alpha=4,
        num_think=1,
        device=torch.device("cpu"),
        ir_vocab_version="v5",
    )
    weights = {k: v for k, v in head.state_dict().items() if not k.startswith(("inner.", "loras."))}
    weights["think_emb.weight"] = weights.pop("think_emb")
    for proj in ALL_TARGETS:
        sec = "mlp" if proj in MLP_PROJS else "self_attn"
        for i, letter in enumerate("ab"):
            weights[f"layers.1.{sec}.{proj}.lora_{letter}"] = head.loras[f"l1_{proj}"][i].weight
    path = tmp_path / "test.safetensors"
    save_file(weights, str(path), metadata={"vocab_size": "172", "layer_split": "1"})
    artifact = SimpleNamespace(
        metadata=dict(layer_split=1, lora_rank=2, lora_alpha=4, num_think_tokens=1), head_path=path
    )
    backend = neural.TorchNativeWasmBackend(artifact, backbone_path=".")
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    monkeypatch.setattr(torch.backends.mps, "is_available", lambda: False)
    monkeypatch.setattr(tr.AutoModelForCausalLM, "from_pretrained", lambda *a, **kw: model)
    monkeypatch.setattr(
        tr.AutoTokenizer,
        "from_pretrained",
        lambda *a, **kw: (
            lambda *a, **kw: tr.BatchEncoding({"input_ids": torch.tensor([[1, 2, 3]])})
        ),
    )
    vocab = neural.vocab_for_version("v5")

    def query(oracle, names, **kw):
        if len(names) == 2:
            return [], module(x)
        return ([3] if not names else [vocab.index("return")]), None

    monkeypatch.setattr(neural, "_query_mask_valid_ids", query)
    names, ir = backend.decode_greedy(
        "sample",
        sig_id=0,
        oracle=None,
        param_types=["i32"],
        result_type="i32",
        locals_=[],
        has_memory=False,
        memory_pages=None,
        helpers=[],
        imports=[],
        i32_lits=[],
        i64_lits=[],
        vocab_names=vocab,
        max_seq_len=2,
    )
    assert names == [vocab[3], "return"] and ir == module(x)


def test_untaken_branch_and_memory_bounds(model):
    trap = [x, k(0), dict(op="i32_div_s")]
    branch = dict(op="if_else", result="i32", then_body=trap, else_body=[x])
    assert model.run(ir=module(k(0), branch), reference_ir=module(x)).z3_verified
    assert not model.run(ir=module(x, branch), reference_ir=module(x)).z3_verified
    ref = dict(module(k(0)), memory_pages=1)
    for addr, offset, safe in [(65532, 0, True), (65533, 0, False), (-1, 1, False)]:
        cand = dict(
            module(k(addr), dict(op="i32_load", offset=offset), dict(op="drop"), k(0)),
            memory_pages=1,
        )
        assert model.run(ir=cand, reference_ir=ref).z3_verified is safe


def test_safety_proof_does_not_issue_a_certificate(model):
    from vectorcompiler.client import ManifoldError

    contract = {"kind": "non_negative"}
    safe = module(k(0))
    trap = module(x, k(0), dict(op="i32_div_s"), dict(op="drop"), k(0))
    assert model.run(ir=safe, safety_contract=contract).z3_verified
    out = model.run(ir=trap, safety_contract=contract)
    assert not out.z3_verified and out.verdict.solver_outcome == "refuted"
    client = model._get_client()
    report = client.certify_contracts(safe, [contract], proof_only=True)
    assert report["all_contracts_proven"] and report["cert_bundle"] is None
    with pytest.raises(ManifoldError, match="proof_only"):
        client.certify_contracts(safe, [contract], proof_only=True, cert_out="unused")
