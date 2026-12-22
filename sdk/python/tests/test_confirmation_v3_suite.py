"""Integrity checks for the reserved 12-task `confirmation_v3` benchmark suite."""

from __future__ import annotations

import json
import re
from pathlib import Path

from vectorcompiler import canonical_sig_id
from vectorcompiler.client import ManifoldClient

REPO_ROOT = Path(__file__).resolve().parents[3]
MANIFEST_PATH = REPO_ROOT / "benchmarks" / "research_v1" / "confirmation_v3_manifest.json"
SUITE_PATH = REPO_ROOT / "benchmarks" / "research_v1" / "confirmation_v3_suite.json"


def _norm_prompt(s: str) -> str:
    return re.sub(r"\s+", " ", s.strip().lower()).rstrip(".").strip()


def test_confirmation_v3_manifest_parity_and_disjointness() -> None:
    manifest = json.loads(MANIFEST_PATH.read_text(encoding="utf-8"))
    suite = json.loads(SUITE_PATH.read_text(encoding="utf-8"))

    assert suite["manifest_sha256"] == manifest["manifest_sha256"]
    assert suite["policy_frozen"] is True
    assert suite["all_verified_wasmtime"] is True
    assert suite["total_tasks"] == 12
    expected_ids = [tid for g in manifest["groups"] for tid in g["reserved_task_ids"]]
    tasks = suite["tasks"]
    assert [t["id"] for t in tasks] == expected_ids

    seen_prompts: set[str] = set()
    seen_ids: set[str] = set()
    for rel in (
        "benchmarks/algo_bench_v1/suite.json",
        "benchmarks/real_world_bench_v1/suite.json",
        "benchmarks/real_world_bench_v2/suite.json",
        "benchmarks/research_v1/confirmation_v2_suite.json",
    ):
        d = json.loads((REPO_ROOT / rel).read_text(encoding="utf-8"))
        for item in d.get("tasks", []):
            seen_prompts.add(_norm_prompt(str(item.get("prompt", ""))))
            if item.get("id"):
                seen_ids.add(str(item["id"]))
            if item.get("name"):
                seen_ids.add(str(item["name"]))

    for t in tasks:
        assert t["id"] not in seen_ids
        assert _norm_prompt(t["prompt"]) not in seen_prompts
        assert t["sig_id"] == canonical_sig_id(
            t["param_types"], t["result_type"], t["locals"], t["has_memory"]
        )
        pub = t["public_cases"]
        hid = t["hidden_cases"]
        assert len(pub) == 4 and len(hid) == 4
        pub_keys = {json.dumps(c, sort_keys=True) for c in pub}
        hid_keys = {json.dumps(c, sort_keys=True) for c in hid}
        assert len(pub_keys) == 4 and len(hid_keys) == 4 and pub_keys.isdisjoint(hid_keys)


def test_confirmation_v3_live_wasmtime_96_cases() -> None:
    suite = json.loads(SUITE_PATH.read_text(encoding="utf-8"))
    with ManifoldClient() as mc:
        for t in suite["tasks"]:
            outputs: set[int] = set()
            for split_name in ("public_cases", "hidden_cases"):
                for c in t[split_name]:
                    res = mc.run(
                        ir=t["ref_ir"],
                        typed_args=c["args"],
                        memory_hex=c.get("memory_hex"),
                        fuel=100_000,
                    )
                    assert res.get("ok") is True and not res.get("trapped")
                    got = (res.get("result_scalar") or {}).get("value")
                    assert got == c["expect"]["value"]
                    outputs.add(int(got))
            assert len(outputs) >= 2
