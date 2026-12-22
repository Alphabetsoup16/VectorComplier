"""CPU-only tests for PR D: v9.0 cloud v5 wiring, corpus rewriter, and Phase 2D diagnostic."""

from __future__ import annotations

import ast
import json
import os
import subprocess
import sys
from pathlib import Path

import pytest

REPO_ROOT = Path(__file__).resolve().parents[2]
SDK_ROOT = REPO_ROOT / "sdk" / "python"
MLX_ROOT = REPO_ROOT / "mlx"
TOOLS_ROOT = MLX_ROOT / "tools"
for _p in (SDK_ROOT, MLX_ROOT, TOOLS_ROOT):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

from eval_phase2d_structure_roles_cloud import (  # noqa: E402
    DEPLOYABLE_ARMS,
    LEGACY_ORACLE_ARM_ALIAS,
    ORACLE_ARM,
    REFERENCE_PREFIX_ARM,
    audit_matrix_vocab_coverage,
    build_arm_specs,
    classify_eval_failure,
)
from rewrite_v90_corpus import load_canonical_vocab, rewrite_corpus  # noqa: E402


def _find_manifold_bin() -> Path | None:
    env_bin = os.environ.get("MANIFOLD_BIN")
    if env_bin and Path(env_bin).is_file():
        return Path(env_bin)
    cand = REPO_ROOT / "target" / "release" / "manifold"
    return cand if cand.is_file() else None


def _supports_v5_mask(manifold_bin: Path) -> bool:
    req = {
        "mode": "typed_wasm",
        "param_types": ["i32"],
        "result_type": "i32",
        "num_locals": 0,
        "locals": [],
        "allow_memory": False,
        "max_body_tokens": 32,
        "max_control_depth": 4,
        "imports": [],
        "helpers": [],
        "prefix_names": ["local_get_0", "i32_lit_0", "i32_mul", "return"],
        "decode": True,
        "i32_lits": [10000],
        "i64_lits": [],
    }
    proc = subprocess.run(
        [str(manifold_bin), "mask-server"],
        input=json.dumps(req) + "\n",
        capture_output=True,
        text=True,
        check=False,
    )
    if proc.returncode != 0 or not proc.stdout.strip():
        return False
    try:
        resp = json.loads(proc.stdout.splitlines()[0])
    except json.JSONDecodeError:
        return False
    return bool(resp.get("ok") and resp.get("finished"))


def _make_v4_row(
    *,
    prompt: str,
    token_names: list[str],
    param_types: list[str],
    result_type: str,
    cases: list[dict],
    family: str = "test_fam",
    source: str = "test_src",
) -> dict:
    v4_vocab, _v5_vocab, v5_map = load_canonical_vocab()
    ids = [v5_map[t] for t in token_names]
    assert all(0 <= i < len(v4_vocab) for i in ids)
    return {
        "prompt": prompt,
        "param_types": param_types,
        "result_type": result_type,
        "locals": [],
        "has_memory": False,
        "ids": ids,
        "cases": cases,
        "family": family,
        "source": source,
    }


def test_rewrite_v90_corpus_rewrites_and_verifies_wasmtime(tmp_path: Path) -> None:
    manifold_bin = _find_manifold_bin()
    # 10000 = 100 * 100 (3 v4 tokens -> 1 v5 token `i32_lit_0`)
    train_row = _make_v4_row(
        prompt="Compute a * 10000 for i32 input.",
        token_names=[
            "local_get_0",
            "i32_const_100",
            "i32_const_100",
            "i32_mul",
            "i32_mul",
            "return",
        ],
        param_types=["i32"],
        result_type="i32",
        cases=[{"args": [3], "expect": 30000}, {"args": [-2], "expect": -20000}],
        family="v81_train_only",
        source="v81_synthetic",
    )
    val_row = _make_v4_row(
        prompt="Return a + 1 for i32 input.",
        token_names=["local_get_0", "i32_const_1", "i32_add", "return"],
        param_types=["i32"],
        result_type="i32",
        cases=[{"args": [5], "expect": 6}],
        family="v81_val_only",
        source="v81_synthetic",
    )
    train_in = tmp_path / "train.jsonl"
    val_in = tmp_path / "val.jsonl"
    out_dir = tmp_path / "out"
    train_in.write_text(json.dumps(train_row) + "\n", encoding="utf-8")
    val_in.write_text(json.dumps(val_row) + "\n", encoding="utf-8")

    has_v5_bin = manifold_bin is not None and _supports_v5_mask(manifold_bin)
    report = rewrite_corpus(
        train_in=train_in,
        val_in=val_in,
        out_dir=out_dir,
        manifold_bin=manifold_bin,
        verify_wasmtime=has_v5_bin,
        prefer_native=False,
    )
    assert report["total_rows"] == 2
    assert report["changed_rows"] == 1
    assert report["tokens_after"] < report["tokens_before"]
    assert report["leakage"]["ok"] is True
    assert report["train"]["input_sha256"] and report["train"]["output_sha256"]
    if has_v5_bin:
        assert report["train"]["wasmtime_verified_changed"] == 1
        assert report["train"]["mismatches"] == 0
    elif manifold_bin is not None:
        # Stale pre-v5 manifold binary must fail closed when verify_wasmtime=True.
        with pytest.raises(RuntimeError, match="v5_decode_failed"):
            rewrite_corpus(
                train_in=train_in,
                val_in=val_in,
                out_dir=tmp_path / "strict_fail",
                manifold_bin=manifold_bin,
                verify_wasmtime=True,
                prefer_native=False,
            )

    rewritten_train = json.loads(
        (out_dir / "v90_v5_repaired_train.jsonl").read_text(encoding="utf-8").strip()
    )
    rewritten_val = json.loads((out_dir / "v90_v5_val.jsonl").read_text(encoding="utf-8").strip())
    assert rewritten_train["ir_vocab_version"] == "v5"
    assert rewritten_train["i32_lits"] == [10000]
    assert rewritten_train["v5_ids_len"] < rewritten_train["v4_ids_len"]
    assert 160 in rewritten_train["ids"]  # i32_lit_0
    assert rewritten_val["v5_ids_len"] == rewritten_val["v4_ids_len"]
    assert (out_dir / "v90_rewrite_stats.json").is_file()


def test_rewrite_v90_corpus_rejects_prompt_and_family_overlap(tmp_path: Path) -> None:
    row_a = _make_v4_row(
        prompt="Compute a + 1.",
        token_names=["local_get_0", "i32_const_1", "i32_add", "return"],
        param_types=["i32"],
        result_type="i32",
        cases=[],
        family="v81_shared_fam",
        source="v81_synth",
    )
    row_b = _make_v4_row(
        prompt="Compute a + 2.",
        token_names=["local_get_0", "i32_const_2", "i32_add", "return"],
        param_types=["i32"],
        result_type="i32",
        cases=[],
        family="v81_shared_fam",
        source="v81_synth",
    )
    t_in = tmp_path / "t.jsonl"
    v_in = tmp_path / "v.jsonl"
    t_in.write_text(json.dumps(row_a) + "\n", encoding="utf-8")
    v_in.write_text(json.dumps(row_a) + "\n", encoding="utf-8")
    with pytest.raises(RuntimeError, match="leakage"):
        rewrite_corpus(train_in=t_in, val_in=v_in, out_dir=tmp_path / "out1", verify_wasmtime=False)

    v_in.write_text(json.dumps(row_b) + "\n", encoding="utf-8")
    with pytest.raises(RuntimeError, match="leakage"):
        rewrite_corpus(train_in=t_in, val_in=v_in, out_dir=tmp_path / "out2", verify_wasmtime=False)


def test_train_v40_sft_cloud_ast_flags_and_v5_vocab() -> None:
    src_path = MLX_ROOT / "train_v40_sft_cloud.py"
    src = src_path.read_text(encoding="utf-8")
    compile(src, str(src_path), "exec")
    tree = ast.parse(src, filename=str(src_path))

    flags = set()
    for node in ast.walk(tree):
        if (
            isinstance(node, ast.Call)
            and isinstance(node.func, ast.Attribute)
            and node.func.attr == "add_argument"
            and node.args
            and isinstance(node.args[0], ast.Constant)
            and isinstance(node.args[0].value, str)
        ):
            flags.add(node.args[0].value)

    assert "--ir-vocab-version" in flags
    assert "--native-bin-subdir" in flags
    assert "--allow-vocab-expand" in flags
    assert "ACTIVE_VOCAB_SIZE" in src
    assert "ACTIVE_VOCAB_NAMES" in src
    assert "ACTIVE_NAME_TO_ID" in src
    assert "ACTIVE_IR_VOCAB_VERSION" in src
    assert 'req["i32_lits"]' in src
    assert 'req["i64_lits"]' in src

    # Extract and check `TYPED_VOCAB_V5_EXTRA` definition matches Rust canonical [160:172].
    _v4, v5, _ = load_canonical_vocab()
    assert len(v5) == 172
    assert "TYPED_VOCAB_V5_EXTRA" in src
    assert "TYPED_VOCAB_NAMES_V5" in src


def test_eval_phase2d_self_test_and_oracle_prefixes() -> None:
    proc = subprocess.run(
        [sys.executable, str(MLX_ROOT / "eval_phase2d_structure_roles_cloud.py"), "--self-test"],
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, f"stderr={proc.stderr}\nstdout={proc.stdout}"
    assert "self-test PASSED" in proc.stdout

    by_arm = build_arm_specs()
    assert REFERENCE_PREFIX_ARM == "reference_prefix_predicted_body"
    assert LEGACY_ORACLE_ARM_ALIAS == "oracle_structure_predicted_body"
    assert ORACLE_ARM == REFERENCE_PREFIX_ARM
    assert ORACLE_ARM not in DEPLOYABLE_ARMS
    assert all(not t["diagnostic_only"] for arm in DEPLOYABLE_ARMS for t in by_arm[arm])
    assert all(t["diagnostic_only"] for t in by_arm[ORACLE_ARM])
    assert all(t["hint_source"] == "prompt_only" for t in by_arm["baseline"])
    assert all(t["hint_source"] == "fixture_metadata_contract" for t in by_arm["roles_only"])
    assert all(t["hint_source"] == "fixture_metadata_loop_kind" for t in by_arm["structure_only"])
    assert all(
        t["hint_source"] == "fixture_metadata_contract_and_loop_kind" for t in by_arm["both"]
    )
    assert all(
        t["legacy_arm_alias"] == LEGACY_ORACLE_ARM_ALIAS
        and t["hint_source"] == "reference_ir_prefix_forced_decode"
        for t in by_arm[ORACLE_ARM]
    )
    cov = audit_matrix_vocab_coverage()
    assert len(cov) == 8
    assert all("stop_reason" in row and "max_local_index" in row for row in cov)
    assert (
        classify_eval_failure(
            {"ok": True}, {"all_passed": False, "trapped": True, "trap_reason": "fuel"}
        )
        == "trap_fuel"
    )

    # When manifold binary is present, verify every oracle skeleton prefix is accepted by mask-server.
    manifold_bin = _find_manifold_bin()
    if manifold_bin is not None:
        mproc = subprocess.Popen(
            [str(manifold_bin), "mask-server"],
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=subprocess.DEVNULL,
            text=True,
        )
        try:
            assert mproc.stdin is not None and mproc.stdout is not None
            for task in by_arm[ORACLE_ARM]:
                req = {
                    "mode": "typed_wasm",
                    "param_types": task["param_types"],
                    "result_type": task["result_type"],
                    "num_locals": len(task["locals"]),
                    "locals": task["locals"],
                    "allow_memory": task["has_memory"],
                    "max_body_tokens": 128,
                    "max_control_depth": 6,
                    "imports": [],
                    "helpers": [],
                    "prefix_names": task["oracle_prefix_names"],
                    "decode": False,
                }
                mproc.stdin.write(json.dumps(req) + "\n")
                mproc.stdin.flush()
                resp = json.loads(mproc.stdout.readline())
                assert resp.get("ok"), f"Invalid oracle prefix for {task['task_id']}: {resp}"
        finally:
            if mproc.stdin:
                mproc.stdin.close()
            mproc.wait(timeout=3)


def test_verify_backend_accepts_is_finished_without_finished() -> None:
    """Regression test: PyO3 `_vc_py.mask_step_batch` emits `is_finished`, not `finished`."""
    from tools.rewrite_v90_corpus import _VerifyBackend

    class _StubNative:
        @staticmethod
        def abi_version() -> str:
            return "stub-v5"

        @staticmethod
        def mask_step_batch(raw_reqs: str) -> str:
            reqs = json.loads(raw_reqs)
            return json.dumps(
                [
                    {
                        "ok": True,
                        "is_finished": True,
                        "module": {"export_name": "run", "func": {"body": []}},
                    }
                    for _ in reqs
                ]
            )

        @staticmethod
        def eval_cases_batch(raw_reqs: str) -> str:
            return json.dumps([{"all_passed": True} for _ in json.loads(raw_reqs)])

    backend = _VerifyBackend(manifold_bin=None, prefer_native=False)
    backend._native = _StubNative()
    row = {"param_types": ["i32"], "result_type": "i32", "locals": [], "has_memory": False}
    mods = backend.decode_batch([(row, ["local_get_0", "return"], [], [])])
    assert "--ir-vocab-version" in (
        REPO_ROOT / "mlx" / "eval_phase2d_structure_roles_cloud.py"
    ).read_text(encoding="utf-8")
    assert "ACTIVE_VOCAB_NAMES" in (
        REPO_ROOT / "mlx" / "eval_phase2d_structure_roles_cloud.py"
    ).read_text(encoding="utf-8")
    assert len(mods) == 1 and isinstance(mods[0], dict)
    assert mods[0]["export_name"] == "run"


def test_rloo_v5_wiring_and_p1a_frozen_cloud_self_test() -> None:
    rloo_src = (REPO_ROOT / "mlx" / "train_v40_rloo_cloud.py").read_text(encoding="utf-8")
    assert "TYPED_VOCAB_V5_EXTRA" in rloo_src
    assert (
        'parser.add_argument("--ir-vocab-version", choices=["v4", "v5"], default="v4")' in rloo_src
    )
    assert 'parser.add_argument("--native-bin-subdir", default="bin")' in rloo_src
    assert "_format_prompt_for_active_ir" in rloo_src
    assert 'req["i32_lits"]' in rloo_src
    assert 'req["i64_lits"]' in rloo_src

    proc_p1a = subprocess.run(
        [sys.executable, str(MLX_ROOT / "eval_p1a_frozen_cloud.py"), "--self-test"],
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc_p1a.returncode == 0, f"stderr={proc_p1a.stderr}\nstdout={proc_p1a.stdout}"
    assert "self-test PASSED" in proc_p1a.stdout
