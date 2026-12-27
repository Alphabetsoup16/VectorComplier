"""Offline contracts for the opt-in execution model. No weights or Metal required."""

import hashlib
import io
import json
from types import SimpleNamespace

import pytest
from vectorcompiler import AutoExecutableModel, exec4b, neural
from vectorcompiler import model_store as store


@pytest.fixture
def cache(tmp_path, monkeypatch):
    monkeypatch.setattr(store, "ROOT", tmp_path / "exec-4b")
    monkeypatch.setattr(store, "FILES", {})
    monkeypatch.setattr(
        store,
        "load_native_wasm_head_metadata",
        lambda _: dict(store.BASE, source_model=store.BASE["backbone"]),
    )
    monkeypatch.setattr(store.urllib.request, "urlopen", lambda *a, **k: io.BytesIO(b"test"))
    return dict(revision="a" * 40, sha256=hashlib.sha256(b"test").hexdigest())


def test_update_is_atomic_and_removal_is_scoped(cache, monkeypatch):
    store.install(cache)
    spec, _, head = store.installed()
    assert head.read_bytes() == b"test"
    assert spec["hf_revision"] == cache["revision"]
    with pytest.raises(ValueError, match="SHA-256"):
        store.install(dict(cache, sha256="0" * 64))
    with pytest.raises(ValueError):
        store.install(dict(cache, revision="../main"))
    monkeypatch.setattr(store, "load_native_wasm_head_metadata", lambda _: {})
    with pytest.raises(ValueError, match="incompatible"):
        store.install(dict(cache, revision="b" * 40))
    assert store.active() == cache
    sibling = store.ROOT.parent / "other"
    sibling.touch()
    monkeypatch.setattr(exec4b, "_request", lambda *a: dict(loaded=False))
    assert not exec4b.dispatch("remove", {})["installed"]
    assert sibling.exists() and not store.ROOT.exists()


def test_check_is_read_only_and_managed_pins_are_mandatory(cache, monkeypatch):
    monkeypatch.setattr(
        store.urllib.request, "urlopen", lambda *a, **k: io.BytesIO(json.dumps(cache).encode())
    )
    monkeypatch.setattr(exec4b, "_request", lambda *a: dict(loaded=False))
    assert exec4b.dispatch("check", {})["available"] == cache
    assert store.active() is None
    with pytest.raises(ValueError, match="pull"):
        store.installed()
    for kwargs in (
        {},
        dict(backend="mlx", verify_sha256=False),
        dict(backend="mlx", revision="main"),
    ):
        with pytest.raises(ValueError, match="managed"):
            AutoExecutableModel.from_pretrained("exec-4b", **kwargs)


@pytest.mark.parametrize("bad", [[], [1, 2, 3, 4, 5], [True], [2**31], [-(2**31) - 1], [0.5], "2"])
def test_invalid_input_never_starts_worker(bad, monkeypatch):
    monkeypatch.setattr(exec4b, "_request", lambda *a: pytest.fail("started worker"))
    with pytest.raises(ValueError):
        exec4b.dispatch("execute", {"prompt": "x", "input": bad})


def test_only_score_after_decode():
    class Fake:
        def run(self, prompt, **kw):
            assert "cases" not in kw
            return SimpleNamespace(
                provenance=SimpleNamespace(requested_head_matches_child=True),
                answer=42,
                ir={},
                sha256="test",
                latency_ms=1,
                code_tokens_emitted=0,
            )

        def _get_client(self):
            return SimpleNamespace(run=lambda **kw: dict(cases_passed=0, cases_total=1))

    with pytest.raises(ValueError, match="Rejected"):
        exec4b._execute(Fake(), dict(prompt="x", input=[42], cases=[dict(args=[1], expect_i32=0)]))


def test_mask_receives_only_signatures(monkeypatch):
    from vectorcompiler.mask import MaskOracle

    sig = dict(params=["i32"], results=["i32"])
    imp = dict(module="std.bits", name="popcnt", sig=sig)
    helper = dict(sig=sig, body=[])

    def check(req):
        assert req["helpers"] == [sig]
        assert req["imports"] == [dict(module="std.bits", name="popcnt", params=1, result="i32")]
        return {"module_ir": {"func": {}}}

    monkeypatch.setattr("vectorcompiler.mask.find_manifold_binary", lambda _: ["manifold"])
    monkeypatch.setattr("vectorcompiler.mask.subprocess.Popen", lambda *args, **kw: None)
    oracle = MaskOracle()
    oracle._request = check
    neural._query_mask_valid_ids(
        oracle,
        prefix_names=[],
        param_types=["i32"],
        result_type="i32",
        locals_=[],
        has_memory=False,
        memory_pages=None,
        helpers=[helper],
        imports=[imp],
        i32_lits=[],
        i64_lits=[],
        name_to_id={},
        max_seq_len=8,
    )


def test_promoted_update_reuses_weights_and_noop_keeps_worker(cache, monkeypatch):
    store.install(cache)
    events = []

    def request(action, _args):
        events.append(action)
        return {}

    monkeypatch.setattr(exec4b, "_request", request)
    monkeypatch.setattr(exec4b.sys, "platform", "darwin")
    monkeypatch.setattr(exec4b.os, "uname", lambda: SimpleNamespace(machine="arm64"))
    monkeypatch.setattr(exec4b.importlib.util, "find_spec", lambda _name: True)
    pin = dict(revision="b" * 40, sha256=hashlib.sha256(b"new").hexdigest())
    monkeypatch.setattr(store, "latest", lambda: pin)
    monkeypatch.setattr(store.urllib.request, "urlopen", lambda *a, **k: io.BytesIO(b"new"))
    assert exec4b.dispatch("update", {})["installed"] == pin
    assert events == ["unload", "status"]
    assert store._head(cache).read_bytes() == b"test"
    monkeypatch.setattr(store.urllib.request, "urlopen", lambda *a, **k: pytest.fail("redownload"))
    exec4b.dispatch("update", {})
    assert events == ["unload", "status", "status"]
    monkeypatch.setattr(store, "latest", lambda: None)
    assert not exec4b.dispatch("check", {})["update_available"]
    assert exec4b.dispatch("update", {})["installed"] == pin
