"""Exercise the public SDK boundaries against real local binaries, with no downloads."""

import json
import os
import shutil
import subprocess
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
    replay = client.verify(receipt_path=str(receipt))
    assert replay["formal_equivalent"] is None and replay["proven_formal"] is False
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
    model.save_pretrained(tmp_path)
    backend = neural.TorchNativeWasmBackend(artifact, backbone_path=str(tmp_path))
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    monkeypatch.setattr(torch.backends.mps, "is_available", lambda: False)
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


def test_batch_export_and_memory(model):
    client = model._get_client()
    ir = dict(
        module(k(0), dict(op="i32_load", offset=0), k(0), x, dict(op="i32_store", offset=0)),
        memory_pages=1,
        export_name="update",
    )
    assert client.run(ir=ir, args=[7], memory_hex="04000000")["result_i32"] == 4
    out = model.run(ir=ir, args=[7], memory_hex="03000000", verify=False)
    assert out.answer == 3
    rows = out.run_batch([[9], [10]], client=client, memory_hex="03000000")
    assert [r["result_i32"] for r in rows] == [3, 3]
    assert out.run_batch([[7]], client=client)[0]["result_i32"] == 0


@pytest.mark.parametrize("solver,typ", [("z3", "i32"), ("fuzz", "i32"), ("z3", "i64")])
def test_mismatch_receipt(model, tmp_path, solver, typ):
    path = str(tmp_path / "refuted.json")
    client = model._get_client()
    res = client.verify(
        module(x, typ=typ),
        module(dict(op=typ + "_const", value=0), typ=typ),
        solver=solver,
        receipt_out=path,
    )
    replay = client.verify(receipt_path=path)
    assert res["formal_equivalent"] is False and replay["formal_equivalent"] is False
    assert res["proven_formal"] is replay["proven_formal"]
    if typ == "i64":
        assert res["solver"] == replay["solver"] == "concrete refutation"


def test_abstract_refutation_has_no_scalar_witness(model):
    imports = [dict(module="std.bits", name="popcnt", sig=dict(params=["i32"], results=["i32"]))]
    spec = dict(module(x, dict(op="call_import", index=0)), imports=imports)
    candidate = dict(module(k(0)), imports=imports)
    check = model._get_client().verify(spec, candidate, solver="z3")
    assert check["formal_equivalent"] is False
    assert check["counterexample"] is None


def test_host_refutation_requires_different_outputs(model, tmp_path):
    from vectorcompiler.client import ManifoldError

    imports = [dict(module="std.bits", name="popcnt", sig=dict(params=["i32"], results=["i32"]))]
    spec = dict(module(k(0), dict(op="call_import", index=0)), imports=imports)
    client = model._get_client()
    dest = tmp_path / "host.json"
    # popcnt(0) is zero. A symbolic host can pick a different value.
    with pytest.raises(ManifoldError, match="inconclusive"):
        client.verify(
            spec,
            dict(module(k(0)), imports=imports),
            solver="z3",
            link_builtin=True,
            receipt_out=str(dest),
        )
    assert not dest.exists()
    mismatch = client.verify(
        spec,
        dict(module(k(1)), imports=imports),
        solver="z3",
        link_builtin=True,
        receipt_out=str(dest),
    )
    witness = mismatch["counterexample"]
    assert (witness["spec_output"], witness["candidate_output"]) == (0, 1)
    replay = client.verify(receipt_path=str(dest))
    assert replay["formal_equivalent"] is False and replay["solver"] == mismatch["solver"]


def test_neural_custom_export(model, monkeypatch):
    ir = dict(module(x), export_name="identity")
    monkeypatch.setattr(
        model,
        "_neural_backend",
        SimpleNamespace(backend_name="fixture", decode_greedy=lambda *a, **kw: ([], ir)),
    )
    monkeypatch.setattr(
        model,
        "_head_artifact",
        SimpleNamespace(metadata={}, head_file="fixture", hf_revision="local", sha256="0" * 64),
    )
    monkeypatch.setattr(model, "_oracle", object())
    out = model.run("Return x", param_types=["i32"], args=[23], verify=False)
    assert out.answer == 23
    assert out.run_batch([[42]], client=model._get_client())[0]["result_i32"] == 42


def test_batch_rejects_tampered_bytes_and_recovers_after_trap(model):
    from dataclasses import replace

    from vectorcompiler.client import ManifoldError

    out = model.run(ir=module(k(12), x, dict(op="i32_div_s")), verify=False)
    client = model._get_client()
    with pytest.raises(ValueError, match="digest"):
        replace(out, wasm_bytes=out.wasm_bytes + b"x").run_batch([[2]], client=client)
    with pytest.raises(ManifoldError):
        out.run_batch([[2], [0], [4]], client=client)
    assert out.run_batch([[4]], client=client)[0]["result_i32"] == 3


def test_typed_abstract_receipt_keeps_scope(model, tmp_path):
    client = model._get_client()
    imports = [dict(module="opaque", name="external", sig=dict(params=["i64"], results=["i64"]))]
    spec = dict(module(x, dict(op="call_import", index=0), typ="i64"), imports=imports)
    candidate = dict(module(x, typ="i64"), imports=imports)
    path = str(tmp_path / "abstract.json")
    res = client.verify(spec, candidate, solver="z3", receipt_out=path)
    replay = client.verify(receipt_path=path)
    assert res["solver"] == replay["solver"] == "z3 (QF_UFBV abstract)"
    assert res["formal_equivalent"] is replay["formal_equivalent"] is False
    assert res["counterexample"] is None


def test_incompatible_batch_expectation(model):
    client = model._get_client()
    args = [dict(type="i64", value=2)]
    result = client.run(
        ir=module(x, typ="i64"),
        cases=[
            dict(typed_args=args),
            dict(typed_args=args, expect_i32=2),
        ],
    )
    assert not result["ok"] and result["matched_expect"] is False
    assert (result["cases_passed"], result["cases_total"]) == (1, 2)
    assert [(r["ok"], r["matched_expect"]) for r in result["batch_results"]] == [
        (True, None),
        (False, False),
    ]


def test_contract_check_schema_and_concrete_refutation(model):
    from vectorcompiler._contracts import safety_outcome

    client = model._get_client()
    identity = module(x, typ="i64")
    zero = module(dict(op="i64_const", value=0), typ="i64")
    contract = dict(kind="functional_equivalence", spec_ir=zero)
    out = model.run(ir=identity, safety_contract=contract)
    assert not out.z3_verified and out.verdict.solver_outcome == "refuted"
    report = client.certify_contracts(identity, [contract], proof_only=True)
    report["contracts"][0].update(proven=True, solver="concrete refutation")
    report["all_contracts_proven"] = True
    assert safety_outcome(report, contract["kind"]) == "unknown"


def test_cli_matches_mcp(model, tmp_path):
    binary = os.environ.get("MANIFOLD_BIN") or shutil.which("manifold")
    client = model._get_client()
    ir = dict(module(x), export_name="identity")
    path = tmp_path / "identity.vcir"
    path.write_text(json.dumps(ir))
    run = [binary, "--json", "run", "--ir", str(path), "--args", "7"]
    result = json.loads(subprocess.check_output(run))
    assert result["result_i32"] == client.run(ir=ir, args=[7])["result_i32"] == 7
    assert subprocess.run([*run, "--export", "missing"], capture_output=True).returncode != 0

    contracts = [{"kind": "non_negative"}]
    verify = [
        binary,
        "--json",
        "verify",
        "--ir",
        str(path),
        "--contracts-json",
        json.dumps(contracts),
        "--proof-only",
        "--solver",
        "z3",
    ]
    for n in (0, -1):
        candidate = module(k(n))
        path.write_text(json.dumps(candidate))
        cli = json.loads(subprocess.check_output(verify))
        mcp = client.certify_contracts(candidate, contracts, proof_only=True, solver="z3")
        assert cli["mode"] == mcp["mode"] == "contract_check"
        assert cli["all_contracts_proven"] == mcp["all_contracts_proven"] == (n >= 0)
        assert cli["cert_bundle"] is mcp["cert_bundle"] is None
    cert = tmp_path / "unexpected.json"
    assert subprocess.run([*verify, "--cert-out", str(cert)], capture_output=True).returncode != 0
    assert not cert.exists()


def test_contract_schema(model):
    jsonschema = pytest.importorskip("jsonschema")
    client = model._get_client()
    schema = next(t["outputSchema"] for t in client.list_tools() if t["name"] == "manifold_verify")
    for value in (0, -1):
        report = client.certify_contracts(
            module(k(value)), [{"kind": "non_negative"}], proof_only=True
        )
        assert report["mode"] == "contract_check"
        jsonschema.validate(report, schema)
        assert report["all_contracts_proven"] is (value >= 0)


def test_distinguish_trap_kinds(model):
    client = model._get_client()
    div = dict(op="i32_div_s")
    zero = module(x, k(0), div)
    overflow = module(k(-(2**31)), k(-1), div)
    for other, same in [(module(k(1), k(0), div), True), (overflow, False)]:
        report = client.verify(zero, other, solver="z3")
        assert report["formal_equivalent"] is same
        assert report["counterexample"] is None


def test_floating_evidence_reports_query_logic(model):
    identity = module(x, typ="f32")
    product = module(x, dict(op="f32_const", value=1.0), dict(op="f32_mul"), typ="f32")
    out = model.run(ir=product, reference_ir=identity)
    assert out.verdict.domain == "QF_FPBV:f32"


def test_binary_override_precedence(monkeypatch, tmp_path):
    from vectorcompiler.auto import _find_local_binary

    explicit, override = tmp_path / "explicit", tmp_path / "override"
    explicit.touch()
    override.touch()
    monkeypatch.setenv("VECTORC_BIN", str(override))
    assert _find_local_binary("vectorc", explicit) == explicit
    assert _find_local_binary("vectorc") == override


def test_attached_rows():
    from vectorcompiler.client import AttachedRows

    values = [[123, 456], [777, 888]]
    rows = AttachedRows(values)
    values[0][0] = 0
    assert rows.metadata()["vectorcompiler/input"][0][0] == 123
    assert "123" not in rows.context and "x, y" in rows.context
    assert rows.effort() == rows.effort(simple_arithmetic=True, retry=True) == "high"
    assert rows.effort(simple_arithmetic=True) == "low"
    assert AttachedRows([[1, 2, 3, 4]]).effort(simple_arithmetic=True) == "high"
    for bad in ([], [[]], [[True]], [[1.5]], [[2**31]], [[1], [2, 3]], [[1]] * 65):
        with pytest.raises(ValueError):
            AttachedRows(bad)


def test_attachment_transport():
    from vectorcompiler.client import AttachedRows, ManifoldClient, ManifoldError

    binary = os.environ.get("MANIFOLD_BIN")
    if not binary:
        pytest.skip("Set MANIFOLD_BIN to the build under test")
    with ManifoldClient(binary, attached=True) as client:
        args = {"prompt": "(x+y)*z"}
        result = client.call_tool("manifold_solve", args, attachment=AttachedRows([[1, 2, 3]]))
        assert result["result"] == [9]
        with pytest.raises(ManifoldError):
            client.call_tool("manifold_solve", args)


def test_certificate_component_slice_mapping():
    from vectorcompiler.client import ManifoldClient

    client = SimpleNamespace(call_tool=lambda name, payload: payload)
    slices = [{"index": 0, "wit_type": "list<u8>"}]
    for method in (ManifoldClient.certify_contracts, ManifoldClient.verify_certificate):
        assert (
            method(client, component_path="demo.wasm", slice_params=slices)["slice_params"]
            == slices
        )
        assert "slice_params" not in method(client)
