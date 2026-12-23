"""CPU-only unit tests for Issue #34 P0 & P1b teacher pipeline upgrades."""

from __future__ import annotations

import hashlib
import json
import subprocess
import sys
import types
from pathlib import Path
from typing import Any

import pytest

REPO_ROOT = Path(__file__).resolve().parents[3]
MLX_DIR = REPO_ROOT / "mlx"
if str(MLX_DIR) not in sys.path:
    sys.path.insert(0, str(MLX_DIR))

import distill_v10_diverse_cloud as d10  # noqa: E402


def _write_minimal_bpe_tokenizer(path: Path) -> str:
    """Write a valid pure-Python byte-level BPE tokenizer.json and return its SHA-256."""
    from vectorcompiler.mlx_runtime import _qwen_bytes_to_unicode

    b2u = _qwen_bytes_to_unicode()
    vocab = {ch: idx for idx, ch in enumerate(b2u.values())}
    payload = {"model": {"type": "BPE", "vocab": vocab, "merges": []}}
    raw = json.dumps(payload, sort_keys=True).encode("utf-8")
    path.write_bytes(raw)
    return hashlib.sha256(raw).hexdigest()


def _create_fake_exclusion_repo(root: Path, *, omit_suite: str | None = None) -> None:
    for suite_name, rel_path in d10.REQUIRED_EXCLUSION_SUITES:
        if suite_name == omit_suite:
            continue
        p = root / rel_path
        p.parent.mkdir(parents=True, exist_ok=True)
        suite_obj = {
            "tasks": [
                {
                    "id": f"{suite_name}_t0",
                    "prompt": f"Exclusive benchmark {suite_name} overlap sentinel alpha beta gamma delta.",
                }
            ]
        }
        p.write_text(json.dumps(suite_obj), encoding="utf-8")


# ---------------------------------------------------------------------------
# 1. Prefix Caching & FP8 Configuration
# ---------------------------------------------------------------------------


def test_system_fewshot_has_larger_shared_prefix_than_user_fewshot() -> None:
    parser = d10.build_arg_parser()
    defaults = parser.parse_args([])
    assert defaults.prefix_order == "system_fewshot"
    assert defaults.enable_prefix_caching is True
    assert defaults.vllm_chunk_size == 200
    assert defaults.push_every == 200

    prompts = d10._build_gen_prompts(12, seed=42)
    sys_rendered = [
        d10._render_messages_plain(d10._build_chat_messages(it, prefix_order="system_fewshot"))
        for it in prompts
    ]
    usr_rendered = [
        d10._render_messages_plain(d10._build_chat_messages(it, prefix_order="user_fewshot"))
        for it in prompts
    ]

    sys_prefix = d10._shared_prefix_len_chars(sys_rendered)
    usr_prefix = d10._shared_prefix_len_chars(usr_rendered)
    assert sys_prefix > usr_prefix + len(d10._TAG_FEWSHOT) - 16
    assert d10._TAG_FEWSHOT in sys_rendered[0][:sys_prefix]
    assert d10._TAG_FEWSHOT not in usr_rendered[0][:usr_prefix]
    # Task semantics and fewshot content remain preserved in both orderings.
    for it, sr, ur in zip(prompts, sys_rendered, usr_rendered):
        assert it["task_text"] in sr
        assert it["task_text"] in ur
        assert d10._TAG_FEWSHOT in ur


def test_vllm_kwargs_quantization_modes_and_prefix_caching() -> None:
    parser = d10.build_arg_parser()

    args_auto = parser.parse_args(
        ["--model-id", "Qwen/Qwen3-Coder-30B-A3B-Instruct-FP8", "--quantization", "auto"]
    )
    kw_auto = d10._build_vllm_llm_kwargs(args_auto, hf_quant_config={"quant_method": "fp8"})
    assert kw_auto["enable_prefix_caching"] is True
    assert "quantization" not in kw_auto

    args_fp8 = parser.parse_args(["--quantization", "fp8", "--kv-cache-dtype", "fp8"])
    kw_fp8 = d10._build_vllm_llm_kwargs(args_fp8, hf_quant_config=None)
    assert kw_fp8["quantization"] == "fp8"
    assert kw_fp8["kv_cache_dtype"] == "fp8"
    assert kw_fp8["enable_prefix_caching"] is True

    args_none = parser.parse_args(["--quantization", "none"])
    kw_none = d10._build_vllm_llm_kwargs(args_none, hf_quant_config=None)
    assert "quantization" not in kw_none
    with pytest.raises(ValueError, match="quantization_config"):
        d10._build_vllm_llm_kwargs(args_none, hf_quant_config={"quant_method": "fp8"})


# ---------------------------------------------------------------------------
# 2. Paired 128-Completion Manifest Generation & Deterministic Reload
# ---------------------------------------------------------------------------


def test_paired_manifest_128_completions_deterministic_roundtrip(tmp_path: Path) -> None:
    m1 = d10.build_paired_manifest(seed=1001)
    m2 = d10.build_paired_manifest(seed=1001)

    assert m1["num_domains"] == 8
    assert m1["prompts_per_domain"] == 8
    assert m1["num_samples"] == 2
    assert m1["total_prompts"] == 64
    assert m1["total_completions"] == 128
    assert m1["manifest_sha256"] == m2["manifest_sha256"]
    assert [p["prompt_id"] for p in m1["prompts"]] == [p["prompt_id"] for p in m2["prompts"]]

    per_domain: dict[str, int] = {}
    for p in m1["prompts"]:
        per_domain[p["family"]] = per_domain.get(p["family"], 0) + 1
    assert len(per_domain) == 8
    assert all(cnt == 8 for cnt in per_domain.values())
    assert len({p["prompt_id"] for p in m1["prompts"]}) == 64

    out_path = tmp_path / "paired_128.json"
    d10.save_paired_manifest(out_path, m1)
    loaded = d10.load_paired_manifest(out_path)
    assert loaded == m1

    # Tampering with prompt order or content must fail SHA-256 verification.
    tampered = json.loads(out_path.read_text(encoding="utf-8"))
    tampered["prompts"][0]["task_text"] += " tampered"
    tampered_path = tmp_path / "paired_tampered.json"
    tampered_path.write_text(json.dumps(tampered), encoding="utf-8")
    with pytest.raises(ValueError, match="SHA-256 mismatch"):
        d10.load_paired_manifest(tampered_path)

    # CLI paired-manifest phase works cleanly on CPU.
    cli_out = tmp_path / "cli_paired.json"
    rc = d10.main(
        ["--phase", "paired-manifest", "--paired-manifest-out", str(cli_out), "--seed", "1001"]
    )
    assert rc == 0
    assert d10.load_paired_manifest(cli_out)["manifest_sha256"] == m1["manifest_sha256"]


# ---------------------------------------------------------------------------
# 3. Immutable Shards, Atomic Resume, Decoupled Chunks & --no-remote-upload
# ---------------------------------------------------------------------------


def test_shard_store_atomic_resume_and_fail_closed(tmp_path: Path) -> None:
    shard_dir = tmp_path / "shards"
    cfg_hash = "a" * 64

    store = d10.ShardStore(shard_dir, cfg_hash, resume=False)
    s0 = store.commit_chunk(
        ["p0", "p1"],
        [
            {"id": "p0_s0", "prompt_id": "p0", "prompt": "Unique prompt zero."},
            {"id": "p1_s0", "prompt_id": "p1", "prompt": "Unique prompt one."},
        ],
        chunk_outputs=4,
    )
    assert s0.name == "shard_0000.jsonl"
    assert not (shard_dir / "shard_0000.jsonl.tmp").exists()
    assert not (shard_dir / "progress.json.tmp").exists()

    # Simulate partial crash artifacts: leftover .tmp AND an uncommitted orphan shard_0001.jsonl.
    (shard_dir / "shard_0001.jsonl.tmp").write_text('{"corrupt":', encoding="utf-8")
    (shard_dir / "progress.json.tmp").write_text('{"corrupt":', encoding="utf-8")
    (shard_dir / "shard_0001.jsonl").write_text(
        json.dumps({"id": "p2_s0", "prompt_id": "p2", "prompt": "Orphan uncommitted"}) + "\n",
        encoding="utf-8",
    )

    # Without --resume, existing progress.json must fail closed.
    with pytest.raises(FileExistsError):
        d10.ShardStore(shard_dir, cfg_hash, resume=False)

    # Config-hash mismatch on --resume must fail closed.
    with pytest.raises(ValueError, match="config_hash mismatch"):
        d10.ShardStore(shard_dir, "b" * 64, resume=True)

    # Valid --resume ignores .tmp and uncommitted orphan shard, preserves immutable shards.
    resumed = d10.ShardStore(shard_dir, cfg_hash, resume=True)
    assert resumed.resumed is True
    assert resumed.completed_prompt_ids == ["p0", "p1"]
    assert resumed.shard_files == ["shard_0000.jsonl"]

    # Committing an already-completed prompt_id must fail closed.
    with pytest.raises(ValueError, match="Duplicate prompt_id"):
        resumed.commit_chunk(["p1"], [], chunk_outputs=2)

    # Next committed shard advances past orphan shard_0001.jsonl -> shard_0002.jsonl.
    s2 = resumed.commit_chunk(
        ["p2", "p3"],
        [
            {"id": "p2_s0", "prompt_id": "p2", "prompt": "Unique prompt two."},
            {"id": "p3_s0", "prompt_id": "p3", "prompt": "Unique prompt three."},
        ],
        chunk_outputs=4,
    )
    assert s2.name == "shard_0002.jsonl"
    assert resumed.shard_files == ["shard_0000.jsonl", "shard_0002.jsonl"]

    out_jsonl = tmp_path / "assembled.jsonl"
    written = resumed.assemble_output(out_jsonl)
    assert written == 4
    rows = [json.loads(line) for line in out_jsonl.read_text(encoding="utf-8").splitlines()]
    pids = [r["prompt_id"] for r in rows]
    assert pids == ["p0", "p1", "p2", "p3"]
    assert len(pids) == len(set(pids))


def test_vllm_generate_mocked_decoupled_chunks_resume_manifest_and_no_upload(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Test `_run_generate_vllm` end-to-end on CPU with mocked vLLM/transformers/HfApi."""
    manifest = d10.build_paired_manifest(seed=77, prompts_per_domain=1, num_samples=2)
    # 8 prompts x 2 samples = 16 completions total.
    assert manifest["total_prompts"] == 8
    manifest_path = tmp_path / "paired_small.json"
    d10.save_paired_manifest(manifest_path, manifest)

    upload_calls: list[dict[str, Any]] = []
    generate_call_sizes: list[int] = []
    llm_init_kwargs: list[dict[str, Any]] = []
    fail_on_call = {"target": 2, "count": 0}

    class FakeTokenizer:
        @classmethod
        def from_pretrained(cls, model_id: str) -> FakeTokenizer:
            return cls()

        def apply_chat_template(
            self,
            messages: list[dict[str, str]],
            *,
            tokenize: bool = False,
            add_generation_prompt: bool = True,
        ) -> str:
            return d10._render_messages_plain(messages)

        def encode(self, text: str, *, add_special_tokens: bool = False) -> list[int]:
            return [ord(ch) for ch in text]

    expected_qcfg = {"quant_method": "fp8", "activation_scheme": "dynamic"}

    class FakeConfig:
        def __init__(self) -> None:
            self.quantization_config = dict(expected_qcfg)

        @classmethod
        def from_pretrained(cls, model_id: str, **kwargs: Any) -> FakeConfig:
            return cls()

        def to_dict(self) -> dict[str, Any]:
            return {"quantization_config": dict(self.quantization_config)}

    class FakeComp:
        def __init__(self, text: str) -> None:
            self.text = text

    class FakeReqOut:
        def __init__(self, outputs: list[FakeComp]) -> None:
            self.outputs = outputs

    class FakeLLM:
        def __init__(self, **kwargs: Any) -> None:
            llm_init_kwargs.append(dict(kwargs))
            self.llm_engine = types.SimpleNamespace(
                model_config=types.SimpleNamespace(dtype="bfloat16", quantization="fp8"),
                cache_config=types.SimpleNamespace(cache_dtype="auto", enable_prefix_caching=True),
            )

        def generate(self, prompts: list[str], sampling: Any) -> list[FakeReqOut]:
            fail_on_call["count"] += 1
            generate_call_sizes.append(len(prompts))
            if fail_on_call["target"] > 0 and fail_on_call["count"] == fail_on_call["target"]:
                raise RuntimeError("Simulated mid-job preemption")
            outs: list[FakeReqOut] = []
            for p_txt in prompts:
                # Extract task number from prompt to produce unique valid tagged specs.
                idx_tag = hashlib.sha256(p_txt.encode("utf-8")).hexdigest()[:8]
                is_helper = "Domain: helper_composition" in p_txt
                comps = []
                for si in range(int(sampling.n)):
                    if is_helper:
                        helper_blk = (
                            "fn helper0(x: i32) -> i32 { x.wrapping_mul(3).wrapping_add(7) }"
                        )
                        rust_blk = (
                            'pub extern "C" fn solve(x: i32) -> i32 { helper0(x).wrapping_add(1) }'
                        )
                    else:
                        helper_blk = "NONE"
                        rust_blk = f'pub extern "C" fn solve(x: i32) -> i32 {{ x.wrapping_add({si + 11}) }}'
                    txt = (
                        f"<PROMPT>Synthetic spec {idx_tag} sample {si} for i32 x returning {si + 11}.</PROMPT>\n"
                        f"<PARAPHRASE>Alt spec {idx_tag} sample {si} for i32 x returning {si + 11}.</PARAPHRASE>\n"
                        f"<HELPER>{helper_blk}</HELPER>\n"
                        f"<RUST>{rust_blk}</RUST>"
                    )
                    comps.append(FakeComp(txt))
                outs.append(FakeReqOut(comps))
            return outs

    class FakeSamplingParams:
        def __init__(self, **kwargs: Any) -> None:
            self.__dict__.update(kwargs)

    class FakeHfApi:
        def __init__(self, token: str | None = None) -> None:
            self.token = token

        def upload_file(self, **kwargs: Any) -> None:
            upload_calls.append(kwargs)

    fake_vllm = types.ModuleType("vllm")
    fake_vllm.__version__ = "0.99.0-test"  # type: ignore[attr-defined]
    fake_vllm.LLM = FakeLLM  # type: ignore[attr-defined]
    fake_vllm.SamplingParams = FakeSamplingParams  # type: ignore[attr-defined]

    fake_transformers = types.ModuleType("transformers")
    fake_transformers.AutoTokenizer = FakeTokenizer  # type: ignore[attr-defined]
    fake_transformers.AutoConfig = FakeConfig  # type: ignore[attr-defined]

    fake_hf = types.ModuleType("huggingface_hub")
    fake_hf.HfApi = FakeHfApi  # type: ignore[attr-defined]

    monkeypatch.setitem(sys.modules, "vllm", fake_vllm)
    monkeypatch.setitem(sys.modules, "transformers", fake_transformers)
    monkeypatch.setitem(sys.modules, "huggingface_hub", fake_hf)
    monkeypatch.setenv("HF_TOKEN", "dummy-token-for-test")

    shard_dir = tmp_path / "vllm_shards"
    out_jsonl = tmp_path / "raw_specs.jsonl"
    parser = d10.build_arg_parser()

    # Attempt 1: chunk_size=2, push_every=4, --no-remote-upload; fails on chunk 2 after committing chunk 1.
    args1 = parser.parse_args(
        [
            "--phase",
            "generate",
            "--gen-backend",
            "vllm",
            "--model-id",
            "Qwen/Qwen3-Coder-30B-A3B-Instruct-FP8",
            "--quantization",
            "auto",
            "--paired-manifest-in",
            str(manifest_path),
            "--vllm-chunk-size",
            "2",
            "--push-every",
            "4",
            "--no-remote-upload",
            "--shard-dir",
            str(shard_dir),
            "--out-jsonl",
            str(out_jsonl),
            "--hf-push-repo",
            "example-org/example-test-dataset",
        ]
    )
    with pytest.raises(RuntimeError, match="Simulated mid-job preemption"):
        d10._run_generate_vllm(args1)
    assert upload_calls == []
    progress = json.loads((shard_dir / "progress.json").read_text(encoding="utf-8"))
    assert len(progress["completed_prompt_ids"]) == 2
    assert progress["shard_files"] == ["shard_0000.jsonl"]

    # Attempt 2: --resume completes remaining 6 prompts in 3 chunks of 2, zero duplicates, still no remote uploads.
    fail_on_call["target"] = 0
    args2 = parser.parse_args(
        [
            "--phase",
            "generate",
            "--gen-backend",
            "vllm",
            "--model-id",
            "Qwen/Qwen3-Coder-30B-A3B-Instruct-FP8",
            "--quantization",
            "auto",
            "--paired-manifest-in",
            str(manifest_path),
            "--vllm-chunk-size",
            "2",
            "--push-every",
            "4",
            "--no-remote-upload",
            "--shard-dir",
            str(shard_dir),
            "--resume",
            "--out-jsonl",
            str(out_jsonl),
            "--hf-push-repo",
            "example-org/example-test-dataset",
        ]
    )
    gen_manifest = d10._run_generate_vllm(args2)
    assert upload_calls == []
    assert generate_call_sizes == [2, 2, 2, 2, 2]
    assert llm_init_kwargs[-1]["enable_prefix_caching"] is True
    assert "quantization" not in llm_init_kwargs[-1]

    rows = [json.loads(line) for line in out_jsonl.read_text(encoding="utf-8").splitlines()]
    assert len(rows) == 16
    ids = [r["id"] for r in rows]
    assert len(ids) == len(set(ids))
    # Verify exact paired prompt order is preserved.
    expected_pid_order = [p["prompt_id"] for p in manifest["prompts"]]
    seen_pid_order = list(dict.fromkeys(r["prompt_id"] for r in rows))
    assert seen_pid_order == expected_pid_order

    # Verify sidecar generation manifest JSON contents.
    mpath = d10.gen_manifest_path(out_jsonl)
    assert mpath.is_file()
    saved_manifest = json.loads(mpath.read_text(encoding="utf-8"))
    assert saved_manifest == gen_manifest
    assert saved_manifest["quantization_config"] == expected_qcfg
    assert saved_manifest["resolved_quantization"] == "fp8"
    assert saved_manifest["dtype"] == "bfloat16"
    assert saved_manifest["kv_cache_dtype"] == "auto"
    assert saved_manifest["enable_prefix_caching"] is True
    assert saved_manifest["vllm_version"] == "0.99.0-test"
    assert saved_manifest["resumed"] is True
    assert saved_manifest["counts"]["prompts_skipped_resume"] == 2
    assert saved_manifest["counts"]["prompts_executed"] == 6
    assert saved_manifest["counts"]["total_parsed"] == 16
    assert saved_manifest["shared_prefix_chars"] > len(d10._TAG_FEWSHOT)
    assert saved_manifest["timing"]["upload_s"] == 0.0

    # Attempt 3: fresh shard dir WITH remote upload enabled verifies decoupled push_every=4 vs chunk_size=2 (2 uploads).
    shard_dir_push = tmp_path / "vllm_shards_push"
    out_jsonl_push = tmp_path / "raw_specs_push.jsonl"
    args3 = parser.parse_args(
        [
            "--phase",
            "generate",
            "--gen-backend",
            "vllm",
            "--model-id",
            "Qwen/Qwen3-Coder-30B-A3B-Instruct-FP8",
            "--paired-manifest-in",
            str(manifest_path),
            "--vllm-chunk-size",
            "2",
            "--push-every",
            "4",
            "--shard-dir",
            str(shard_dir_push),
            "--out-jsonl",
            str(out_jsonl_push),
            "--hf-push-repo",
            "example-org/example-test-dataset",
            "--hf-push-path",
            "v10/test_specs.jsonl",
        ]
    )
    d10._run_generate_vllm(args3)
    assert len(upload_calls) == 2


# ---------------------------------------------------------------------------
# 4. Fail-Closed Exclusion Manifest & Pinned Tokenizer Verification
# ---------------------------------------------------------------------------


def test_strict_exclusions_fails_closed_on_missing_benchmark_or_bad_tokenizer(
    tmp_path: Path,
) -> None:
    val_jsonl = tmp_path / "val.jsonl"
    val_jsonl.write_text(
        json.dumps({"prompt": "Validation holdout sentinel prompt one two three."}) + "\n",
        encoding="utf-8",
    )
    tok_path = tmp_path / "tokenizer.json"
    tok_sha = _write_minimal_bpe_tokenizer(tok_path)

    # 1) Missing any required benchmark suite fails closed.
    for suite_name, _ in d10.REQUIRED_EXCLUSION_SUITES:
        fake_repo = tmp_path / f"repo_missing_{suite_name}"
        _create_fake_exclusion_repo(fake_repo, omit_suite=suite_name)
        with pytest.raises(FileNotFoundError, match=suite_name):
            d10._load_forbidden_with_manifest(val_jsonl, strict=True, repo_root=fake_repo)

    # 2) Missing --val-jsonl fails closed under strict mode.
    full_repo = tmp_path / "repo_full"
    _create_fake_exclusion_repo(full_repo)
    with pytest.raises(ValueError, match="--val-jsonl"):
        d10._load_forbidden_with_manifest(None, strict=True, repo_root=full_repo)
    with pytest.raises(FileNotFoundError):
        d10._load_forbidden_with_manifest(
            tmp_path / "missing_val.jsonl", strict=True, repo_root=full_repo
        )

    # 3) Missing tokenizer or wrong SHA-256 fails closed.
    with pytest.raises(ValueError, match="--tokenizer-json"):
        d10._load_pinned_tokenizer(None, tok_sha, strict=True)
    with pytest.raises(ValueError, match="--expected-tokenizer-sha256"):
        d10._load_pinned_tokenizer(tok_path, None, strict=True)
    with pytest.raises(FileNotFoundError):
        d10._load_pinned_tokenizer(tmp_path / "missing_tok.json", tok_sha, strict=True)
    with pytest.raises(ValueError, match="SHA-256 mismatch"):
        d10._load_pinned_tokenizer(tok_path, "0" * 64, strict=True)

    # 4) Complete strict inputs succeed and record exact digests.
    forb_prompts, forb_5grams, excl_manifest = d10._load_forbidden_with_manifest(
        val_jsonl, strict=True, repo_root=full_repo
    )
    assert excl_manifest["strict"] is True
    assert len(excl_manifest["suites"]) == 5
    assert all(s["present"] and len(s["sha256"]) == 64 for s in excl_manifest["suites"])
    assert excl_manifest["val_jsonl"]["present"] is True
    assert len(forb_prompts) == 6
    assert len(forb_5grams) > 0

    qtok, tok_manifest = d10._load_pinned_tokenizer(tok_path, tok_sha, strict=True)
    assert qtok is not None
    assert tok_manifest["verified"] is True
    assert tok_manifest["sha256"] == tok_sha


# ---------------------------------------------------------------------------
# 5. Verification Funnel Accounting, Tier Separation & Zero-Admitted Failure
# ---------------------------------------------------------------------------


def test_independent_semantic_oracles_and_tier_separation_live_cpu() -> None:
    # 1) Pure scalar affine/poly -> independent_semantic_verified
    spec_poly = {
        "id": "t_poly",
        "family": "fixed_point_finance",
        "prompt": "Given signed i32 x and y, return x * y + 137 wrapped to 32 bits.",
        "paraphrase": "Compute wrapping 32-bit x * y + 137 for i32 inputs (x, y).",
        "param_types": ["i32", "i32"],
        "result_type": "i32",
        "has_memory": False,
        "rust_fn": 'pub extern "C" fn solve(x: i32, y: i32) -> i32 { x.wrapping_mul(y).wrapping_add(137) }',
        "helper_rust_fn": None,
    }
    res_poly = d10._compile_and_lift_one_detailed(spec_poly)
    assert res_poly["stages"]["wasm_equiv_passed"] is True
    assert res_poly["stages"]["independent_semantic_verified"] is True
    assert res_poly["verification_tier"] == d10.VERIFICATION_TIER_INDEPENDENT
    assert res_poly["semantic_oracle"] == "scalar_affine_poly_i32"
    assert len(res_poly["rows"]) == 2
    assert res_poly["rows"][0]["verification_tier"] == d10.VERIFICATION_TIER_INDEPENDENT
    assert res_poly["rows"][0]["is_paraphrase"] is False
    assert res_poly["rows"][1]["is_paraphrase"] is True

    # 2) Semantic mismatch: rust_fn computes `x + y + 137` while prompt specifies `x * y + 137`.
    #    Uses the exact prompt literal `137`, so Wasm == lifted IR (translation passes),
    #    but the independent CPU oracle catches the wrong task semantics!
    spec_wrong = dict(spec_poly)
    spec_wrong["id"] = "t_poly_bug"
    spec_wrong["rust_fn"] = (
        'pub extern "C" fn solve(x: i32, y: i32) -> i32 { x.wrapping_add(y).wrapping_add(137) }'
    )
    res_wrong = d10._compile_and_lift_one_detailed(spec_wrong)
    assert res_wrong["stages"]["wasm_equiv_passed"] is True
    assert res_wrong["stages"]["independent_semantic_verified"] is False
    assert res_wrong["stages"]["independent_semantic_failed"] is True
    assert res_wrong["reject_stage"] == "independent_semantic_failed"
    assert res_wrong["rows"] == []

    # 3) Clamped bps fee rule -> independent_semantic_verified
    spec_fee = {
        "id": "t_fee",
        "family": "policy_tiered_guard",
        "prompt": (
            "Given signed i32 amount and flags, compute amount * 175 / 10000 truncated toward zero "
            "(0 if amount <= 0), double if bit 2 of flags is set, and cap at 450."
        ),
        "paraphrase": "",
        "param_types": ["i32", "i32"],
        "result_type": "i32",
        "has_memory": False,
        "rust_fn": (
            'pub extern "C" fn solve(amount: i32, flags: i32) -> i32 { '
            "if amount <= 0 { return 0; } let mut fee = amount.wrapping_mul(175) / 10000; "
            "if (flags & 4) != 0 { fee = fee.wrapping_mul(2); } "
            "if fee > 450 { 450 } else { fee } }"
        ),
        "helper_rust_fn": None,
    }
    res_fee = d10._compile_and_lift_one_detailed(spec_fee)
    assert res_fee["stages"]["independent_semantic_verified"] is True
    assert res_fee["semantic_oracle"] == "scalar_bps_clamped_fee_i32"
    assert res_fee["rows"][0]["verification_tier"] == d10.VERIFICATION_TIER_INDEPENDENT

    # 4) Read-only i32 slice threshold sum -> independent_semantic_verified
    spec_slice = {
        "id": "t_slice",
        "family": "twopass_slice_stats",
        "prompt": "Read-only i32 slice (ptr, len): return sum of elements strictly greater than 12 (0 if empty).",
        "paraphrase": "",
        "param_types": ["i32", "i32"],
        "result_type": "i32",
        "has_memory": True,
        "rust_fn": (
            'pub extern "C" fn solve(ptr: *const i32, len: i32) -> i32 { '
            "if len <= 0 { return 0; } let mut i = 0; let mut s = 0i32; "
            "while i < len { let v = unsafe { *ptr.add(i as usize) }; "
            "if v > 12 { s = s.wrapping_add(v); } i = i.wrapping_add(1); } s }"
        ),
        "helper_rust_fn": None,
    }
    res_slice = d10._compile_and_lift_one_detailed(spec_slice)
    assert res_slice["stages"]["independent_semantic_verified"] is True
    assert res_slice["semantic_oracle"] == "slice_threshold_agg_i32"
    assert res_slice["rows"][0]["verification_tier"] == d10.VERIFICATION_TIER_INDEPENDENT

    # 5) Helper composition (no independent oracle) -> translation_verified ONLY (never conflated!)
    spec_helper = {
        "id": "t_helper",
        "family": "helper_composition",
        "prompt": (
            "Given i32 x with helper0(i32)->i32: return helper0(x) + 1. "
            "Helper returns triple x plus offset."
        ),
        "paraphrase": "",
        "param_types": ["i32"],
        "result_type": "i32",
        "has_memory": False,
        "rust_fn": 'pub extern "C" fn solve(x: i32) -> i32 { helper0(x).wrapping_add(1) }',
        "helper_rust_fn": "fn helper0(x: i32) -> i32 { x.wrapping_mul(3).wrapping_add(7) }",
    }
    res_helper = d10._compile_and_lift_one_detailed(spec_helper)
    assert res_helper["stages"]["wasm_equiv_passed"] is True
    assert res_helper["stages"]["helper_exec_verified"] is True
    assert res_helper["stages"]["independent_semantic_verified"] is False
    assert res_helper["verification_tier"] == d10.VERIFICATION_TIER_TRANSLATION
    assert res_helper["rows"][0]["verification_tier"] == d10.VERIFICATION_TIER_TRANSLATION


def test_compile_lift_verify_funnel_report_and_zero_admitted_fail_closed(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    fake_repo = tmp_path / "repo"
    _create_fake_exclusion_repo(fake_repo)
    val_jsonl = tmp_path / "val.jsonl"
    val_jsonl.write_text(
        json.dumps({"prompt": "Heldout validation prompt alpha beta gamma delta epsilon."}) + "\n",
        encoding="utf-8",
    )
    tok_path = tmp_path / "tokenizer.json"
    tok_sha = _write_minimal_bpe_tokenizer(tok_path)

    def _stub_row(
        prompt: str,
        family: str,
        *,
        tier: str,
        is_para: bool = False,
    ) -> dict[str, Any]:
        return {
            "family": family,
            "source": f"v10_30b_{family}{'_para' if is_para else ''}",
            "prompt": prompt,
            "param_types": ["i32"],
            "result_type": "i32",
            "locals": [],
            "has_memory": False,
            "memory_pages": None,
            "helpers": [],
            "imports": [],
            "i32_lits": [],
            "i64_lits": [],
            "sig_id": "sig_test",
            "ir_vocab_version": "v5",
            "tok_names": ["local_get_0", "return"],
            "ids": [0, 1],
            "cases": [],
            "verification_tier": tier,
            "semantic_oracle": "scalar_affine_poly_i32"
            if tier == d10.VERIFICATION_TIER_INDEPENDENT
            else None,
            "is_paraphrase": is_para,
        }

    # Stub per-spec verification results to verify exact funnel accounting cleanly and deterministically.
    by_id: dict[str, dict[str, Any]] = {
        "s_unparseable": {
            "id": "s_unparseable",
            "family": "fixed_point_finance",
            "stages": {"parseable": False},
            "reject_stage": "parseable",
            "verification_tier": None,
            "rows": [],
        },
        "s_compile_fail": {
            "id": "s_compile_fail",
            "family": "fixed_point_finance",
            "stages": {"parseable": True, "compiled_wasm": False},
            "reject_stage": "compiled_wasm",
            "verification_tier": None,
            "rows": [],
        },
        "s_indep_ok": {
            "id": "s_indep_ok",
            "family": "fixed_point_finance",
            "stages": {
                "parseable": True,
                "compiled_wasm": True,
                "lifted_ir": True,
                "oracle_valid": True,
                "wasm_equiv_passed": True,
                "independent_semantic_verified": True,
            },
            "reject_stage": None,
            "verification_tier": d10.VERIFICATION_TIER_INDEPENDENT,
            "rows": [
                _stub_row(
                    "Clean prompt one for affine calculation.",
                    "fixed_point_finance",
                    tier=d10.VERIFICATION_TIER_INDEPENDENT,
                    is_para=False,
                ),
                _stub_row(
                    "Paraphrase prompt one for affine calculation.",
                    "fixed_point_finance",
                    tier=d10.VERIFICATION_TIER_INDEPENDENT,
                    is_para=True,
                ),
            ],
        },
        "s_dup_and_overlap": {
            "id": "s_dup_and_overlap",
            "family": "fixed_point_finance",
            "stages": {
                "parseable": True,
                "compiled_wasm": True,
                "lifted_ir": True,
                "oracle_valid": True,
                "wasm_equiv_passed": True,
            },
            "reject_stage": None,
            "verification_tier": d10.VERIFICATION_TIER_TRANSLATION,
            "rows": [
                _stub_row(
                    "Clean prompt one for affine calculation.",
                    "fixed_point_finance",
                    tier=d10.VERIFICATION_TIER_TRANSLATION,
                ),
                _stub_row(
                    "Heldout validation prompt alpha beta gamma delta epsilon.",
                    "fixed_point_finance",
                    tier=d10.VERIFICATION_TIER_TRANSLATION,
                ),
            ],
        },
        "s_helper_and_long": {
            "id": "s_helper_and_long",
            "family": "helper_composition",
            "stages": {
                "parseable": True,
                "compiled_wasm": True,
                "lifted_ir": True,
                "oracle_valid": True,
                "wasm_equiv_passed": True,
                "helper_exec_verified": True,
            },
            "reject_stage": None,
            "verification_tier": d10.VERIFICATION_TIER_TRANSLATION,
            "rows": [
                _stub_row(
                    "Helper composition unique prompt.",
                    "helper_composition",
                    tier=d10.VERIFICATION_TIER_TRANSLATION,
                ),
                _stub_row(
                    "Long prompt " + ("x" * 400),
                    "helper_composition",
                    tier=d10.VERIFICATION_TIER_TRANSLATION,
                ),
            ],
        },
    }

    monkeypatch.setattr(d10, "_compile_and_lift_one_detailed", lambda sp: by_id[sp["id"]])

    in_jsonl = tmp_path / "in.jsonl"
    in_jsonl.write_text(
        "".join(json.dumps({"id": k}) + "\n" for k in by_id),
        encoding="utf-8",
    )
    out_jsonl = tmp_path / "out.jsonl"
    report_json = tmp_path / "funnel_report.json"

    parser = d10.build_arg_parser()
    args = parser.parse_args(
        [
            "--phase",
            "compile-lift-verify",
            "--in-jsonl",
            str(in_jsonl),
            "--out-jsonl",
            str(out_jsonl),
            "--val-jsonl",
            str(val_jsonl),
            "--strict-exclusions",
            "--tokenizer-json",
            str(tok_path),
            "--expected-tokenizer-sha256",
            tok_sha,
            "--report-json",
            str(report_json),
            "--workers",
            "1",
        ]
    )
    report = d10._run_compile_lift_verify(args, repo_root=fake_repo)
    assert report_json.is_file()
    saved = json.loads(report_json.read_text(encoding="utf-8"))
    assert saved == report

    tot = report["totals"]
    assert report["status"] == "ok"
    assert report["wall_time_s"] >= 0.0
    assert tot["raw_specs"] == 5
    assert tot["parseable"] == 4
    assert tot["compiled_wasm"] == 3
    assert tot["lifted_ir"] == 3
    assert tot["oracle_valid"] == 3
    assert tot["wasm_equiv_passed"] == 3
    assert tot["helper_exec_verified"] == 1
    assert tot["independent_semantic_verified"] == 1
    assert tot["overlap_rejected"] == 1
    assert tot["exact_duplicates"] == 1
    assert tot["token_len_rejected"] == 1
    assert tot["paraphrases_admitted"] == 1
    assert tot["admitted_total"] == 3
    assert tot["admitted_independent_semantic_verified"] == 2
    assert tot["admitted_translation_verified"] == 1
    assert set(report["by_family"]) == {"fixed_point_finance", "helper_composition"}
    assert report["by_family"]["helper_composition"]["helper_exec_verified"] == 1
    assert report["by_family"]["fixed_point_finance"]["independent_semantic_verified"] == 1

    # Zero-admitted fail-closed behavior.
    zero_in = tmp_path / "zero_in.jsonl"
    zero_in.write_text(json.dumps({"id": "s_unparseable"}) + "\n", encoding="utf-8")
    zero_out = tmp_path / "zero_out.jsonl"
    zero_report = tmp_path / "zero_report.json"
    args_zero = parser.parse_args(
        [
            "--phase",
            "compile-lift-verify",
            "--in-jsonl",
            str(zero_in),
            "--out-jsonl",
            str(zero_out),
            "--val-jsonl",
            str(val_jsonl),
            "--strict-exclusions",
            "--tokenizer-json",
            str(tok_path),
            "--expected-tokenizer-sha256",
            tok_sha,
            "--report-json",
            str(zero_report),
            "--workers",
            "1",
        ]
    )
    with pytest.raises(RuntimeError, match="admitted 0 examples"):
        d10._run_compile_lift_verify(args_zero, repo_root=fake_repo)
    saved_zero = json.loads(zero_report.read_text(encoding="utf-8"))
    assert saved_zero["status"] == "failed_zero_admitted"
    assert saved_zero["totals"]["admitted_total"] == 0

    # Cost-per-1k helper: missing price -> unavailable; zero admitted -> fails closed.
    unavail = d10.compute_cost_per_1k(None, 250)
    assert unavail["status"] == "unavailable"
    assert unavail["cost_per_1k_usd"] is None
    ok_cost = d10.compute_cost_per_1k(2.5, 500)
    assert ok_cost["status"] == "ok"
    assert ok_cost["cost_per_1k_usd"] == pytest.approx(5.0)
    with pytest.raises(ValueError, match="0 admitted"):
        d10.compute_cost_per_1k(2.5, 0)


# ---------------------------------------------------------------------------
# 6. CUDA Import Cleanliness & Hygiene Guard
# ---------------------------------------------------------------------------


def test_cuda_import_cleanliness_and_test_file_hygiene() -> None:
    proc = subprocess.run(
        [
            sys.executable,
            "-c",
            "import sys; sys.path[:0]=['mlx','sdk/python']; "
            "import distill_v10_diverse_cloud; "
            "assert 'mlx' not in sys.modules; "
            "assert 'distill_rust_wasm_corpus' not in sys.modules",
        ],
        cwd=str(REPO_ROOT),
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, proc.stderr

    this_text = Path(__file__).read_text(encoding="utf-8")
    host_prefix = "/" + "Users/"
    priv_repo = "vectorcompiler" + "-v13"
    priv_data = "vectorcompiler-data" + "-v13"
    assert host_prefix not in this_text
    assert priv_repo not in this_text
    assert priv_data not in this_text
