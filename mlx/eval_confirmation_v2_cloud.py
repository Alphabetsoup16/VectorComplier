# /// script
# requires-python = ">=3.11"
# dependencies = [
#   "torch>=2.7.0",
#   "transformers>=4.49.0,<6.0.0",
#   "safetensors>=0.4.5",
#   "huggingface_hub>=0.28.0",
#   "accelerate>=1.0.0",
#   "numpy>=1.26.0",
# ]
# ///
"""One-shot frozen evaluation on the untouched 12-task `confirmation_v2` suite.

Evaluates a list of frozen Macro-IR v5 checkpoints STRICTLY once on
`benchmarks/research_v1/confirmation_v2_suite.json` (4 public + 4 disjoint hidden
cases per task; never feeds confirmation_v2 failures back as hints or training data).

Supports `--self-test` on pure CPU without `torch` or GPU downloads.
"""

from __future__ import annotations

import argparse
import json
import os
import shutil
import sys
import time
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parents[1]
SDK_ROOT = REPO_ROOT / "sdk" / "python"
MLX_ROOT = REPO_ROOT / "mlx"
for _p in (SDK_ROOT, MLX_ROOT):
    if _p.is_dir() and str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

from eval_p1a_frozen_cloud import (  # noqa: E402
    _eval_cases_pool,
    _sample_k_candidates_gpu,
    _select_best_public,
)

SUITE_PATH = REPO_ROOT / "benchmarks" / "research_v1" / "confirmation_v2_suite.json"
MANIFEST_PATH = REPO_ROOT / "benchmarks" / "research_v1" / "confirmation_v2_manifest.json"


def _load_and_verify_suite(
    suite_path: Path = SUITE_PATH, manifest_path: Path = MANIFEST_PATH
) -> dict[str, Any]:
    suite = json.loads(suite_path.read_text(encoding="utf-8"))
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    assert suite["manifest_sha256"] == manifest["manifest_sha256"]
    exp_ids = [tid for g in manifest["groups"] for tid in g["reserved_task_ids"]]
    got_ids = [t["id"] for t in suite["tasks"]]
    assert got_ids == exp_ids
    return suite


def _run_self_test(suite_path: Path = SUITE_PATH, manifest_path: Path = MANIFEST_PATH) -> None:
    suite = _load_and_verify_suite(suite_path, manifest_path)
    assert len(suite["tasks"]) == 12
    print(
        f"eval_confirmation_v2_cloud self-test PASSED "
        f"(suite={suite.get('suite')}, tasks={len(suite['tasks'])})."
    )


def _parse_specs(raw_specs: list[str]) -> list[dict[str, Any]]:
    """Parse `label|backbone|layer_split|repo|ckpt_path` entries."""
    out: list[dict[str, Any]] = []
    for item in raw_specs:
        parts = item.split("|")
        if len(parts) != 5:
            raise ValueError(f"Invalid --model spec (expected 5 fields): {item!r}")
        out.append(
            {
                "label": parts[0],
                "backbone": parts[1],
                "layer_split": int(parts[2]),
                "repo": parts[3],
                "ckpt": parts[4],
            }
        )
    return out


def _run_gpu(args: argparse.Namespace) -> dict[str, Any]:
    import torch
    import train_v40_sft_cloud as sft_mod
    from huggingface_hub import HfApi, hf_hub_download
    from transformers import AutoModelForCausalLM, AutoTokenizer

    sft_mod._configure_ir_vocab("v5")
    t0 = time.perf_counter()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    suite = _load_and_verify_suite(args.suite, args.manifest)
    tasks: list[dict[str, Any]] = list(suite["tasks"])
    specs = _parse_specs(args.model)

    manifold_bin = Path("/tmp/manifold")
    src_bin = sft_mod._resolve_manifold_bin(args.data_dir, args.native_bin_subdir)
    shutil.copy2(src_bin, manifold_bin)
    manifold_bin.chmod(0o755)
    if not args.disable_native_accel:
        sft_mod._maybe_install_vc_py_wheel(args.data_dir, bin_subdir=args.native_bin_subdir)

    pool = sft_mod._ManifoldPool(
        manifold_bin, n_mask=2, n_exec=4, prefer_native=not args.disable_native_accel
    )
    by_backbone: dict[str, list[dict[str, Any]]] = {}
    for sp in specs:
        by_backbone.setdefault(sp["backbone"], []).append(sp)

    models_out: dict[str, Any] = {}
    try:
        fmt_prompts = [sft_mod._format_prompt_for_active_ir(t) for t in tasks]
        for backbone, group in by_backbone.items():
            tokenizer = AutoTokenizer.from_pretrained(backbone)
            model = AutoModelForCausalLM.from_pretrained(
                backbone, dtype=torch.bfloat16, attn_implementation="sdpa"
            ).to(device)
            model.eval()
            for p in model.parameters():
                p.requires_grad_(False)

            hs_by_key: dict[tuple[int, int], list[Any]] = {}
            from safetensors import safe_open

            for sp in group:
                ls = int(sp["layer_split"])
                ckpt_path = Path(
                    hf_hub_download(
                        repo_id=sp["repo"],
                        filename=sp["ckpt"],
                        token=os.environ.get("HF_TOKEN"),
                    )
                )
                with safe_open(str(ckpt_path), framework="pt", device="cpu") as fh:
                    meta = dict(fh.metadata() or {})
                ckpt_num_think = int(meta.get("num_think_tokens", 8))
                ckpt_max_prompt_len = int(meta.get("max_prompt_len", 160))
                h_key = (ls, ckpt_max_prompt_len)
                if h_key not in hs_by_key:
                    hs_by_key[h_key] = sft_mod._cache_hidden_states(
                        model,
                        tokenizer,
                        fmt_prompts,
                        ls,
                        device,
                        max_prompt_len=ckpt_max_prompt_len,
                    )
                head = sft_mod._DepthAwareNativeHead(
                    model,
                    layer_split=ls,
                    rank=32,
                    alpha=64.0,
                    num_think=ckpt_num_think,
                    use_ckpt=False,
                    device=device,
                    act_dtype=torch.bfloat16,
                )
                head.load_mlx_compatible_safetensors(ckpt_path)
                head.eval()

                greedy_hid: dict[str, bool] = {}
                greedy_pub: dict[str, bool] = {}
                bo8_hid: dict[str, bool] = {}
                bo8_pub: dict[str, bool] = {}
                bo8_wa = 0
                greedy_wa = 0
                by_group: dict[str, dict[str, int]] = {}

                for idx, task in enumerate(tasks):
                    tid = str(task["id"])
                    gid = str(task["family"])
                    pub_cases = list(task["public_cases"])
                    hid_cases = list(task["hidden_cases"])
                    scored_8: list[tuple[dict[str, Any] | None, dict[str, Any]]] = []

                    def _rec(
                        mod: dict[str, Any] | None,
                        _pub: list[dict[str, Any]] = pub_cases,
                        _sc: list[tuple[dict[str, Any] | None, dict[str, Any]]] = scored_8,
                    ) -> bool:
                        ev = _eval_cases_pool(pool, mod, _pub)
                        _sc.append((mod, ev))
                        return bool(ev["all_passed"])

                    _sample_k_candidates_gpu(
                        head,
                        hs_by_key[h_key][idx].unsqueeze(0),
                        sft_mod._row_sig_id(task),
                        task,
                        pool,
                        vocab_names=sft_mod.ACTIVE_VOCAB_NAMES,
                        max_seq_len=sft_mod.MAX_SEQ_LEN,
                        k=8,
                        seed=77 + idx * 19,
                        stop_fn=_rec,
                    )
                    m_g, ev_g = scored_8[0]
                    m_8, ev_8 = _select_best_public(scored_8[:8])
                    pg_ok = bool(ev_g["all_passed"])
                    p8_ok = bool(ev_8["all_passed"])
                    hg_ok = (
                        bool(pool.eval_cases_detailed(m_g, hid_cases).get("all_passed", False))
                        if isinstance(m_g, dict)
                        else False
                    )
                    h8_ok = (
                        bool(pool.eval_cases_detailed(m_8, hid_cases).get("all_passed", False))
                        if isinstance(m_8, dict)
                        else False
                    )
                    greedy_pub[tid] = pg_ok
                    greedy_hid[tid] = hg_ok
                    bo8_pub[tid] = p8_ok
                    bo8_hid[tid] = h8_ok
                    if pg_ok and not hg_ok:
                        greedy_wa += 1
                    if p8_ok and not h8_ok:
                        bo8_wa += 1
                    bg = by_group.setdefault(gid, {"total": 0, "greedy_hid": 0, "bo8_hid": 0})
                    bg["total"] += 1
                    if hg_ok:
                        bg["greedy_hid"] += 1
                    if h8_ok:
                        bg["bo8_hid"] += 1

                models_out[sp["label"]] = {
                    "backbone": backbone,
                    "layer_split": ls,
                    "num_think_tokens": ckpt_num_think,
                    "max_prompt_len": ckpt_max_prompt_len,
                    "checkpoint_path": sp["ckpt"],
                    "greedy_public_solved": sum(greedy_pub.values()),
                    "greedy_hidden_solved": sum(greedy_hid.values()),
                    "greedy_wrong_accepts": greedy_wa,
                    "bo8_public_solved": sum(bo8_pub.values()),
                    "bo8_hidden_solved": sum(bo8_hid.values()),
                    "bo8_wrong_accepts": bo8_wa,
                    "total": len(tasks),
                    "by_group": dict(sorted(by_group.items())),
                    "greedy_outcomes": {k: int(v) for k, v in sorted(greedy_hid.items())},
                    "bo8_outcomes": {k: int(v) for k, v in sorted(bo8_hid.items())},
                }
                print(
                    f"  [conf2] {sp['label']}: "
                    f"greedy={sum(greedy_hid.values())}/{len(tasks)} (wa={greedy_wa}) "
                    f"bo8={sum(bo8_hid.values())}/{len(tasks)} (wa={bo8_wa})",
                    flush=True,
                )
            del model
            torch.cuda.empty_cache()

        result = {
            "protocol_version": "research_v1",
            "evaluation": f"{suite.get('suite', 'confirmation_v2')}_frozen_one_shot",
            "manifest_sha256": suite["manifest_sha256"],
            "total_tasks": len(tasks),
            "ir_vocab_version": sft_mod.ACTIVE_IR_VOCAB_VERSION,
            "vocab_size": sft_mod.ACTIVE_VOCAB_SIZE,
            "models": models_out,
            "wall_seconds": round(time.perf_counter() - t0, 2),
        }
        out_path = Path("/tmp") / Path(args.hf_results_path).name
        out_path.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
        token_u = os.environ.get("HF_TOKEN")
        if token_u and args.hf_results_repo and args.hf_results_path:
            HfApi(token=token_u).upload_file(
                path_or_fileobj=str(out_path),
                path_in_repo=args.hf_results_path,
                repo_id=args.hf_results_repo,
                repo_type="dataset",
                commit_message=f"results({suite.get('suite', 'confirmation_v2')}): one-shot frozen checkpoint evaluation",
            )
            print(
                f"  [results-upload] -> {args.hf_results_repo}/{args.hf_results_path}", flush=True
            )
        return result
    finally:
        pool.close()


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--suite", type=Path, default=SUITE_PATH)
    parser.add_argument("--manifest", type=Path, default=MANIFEST_PATH)
    parser.add_argument("--model", action="append", default=[])
    parser.add_argument("--hf-results-repo", default="swolf616/vectorcompiler-data-v13")
    parser.add_argument(
        "--hf-results-path", default="research_v1/confirmation_v2_frozen_results.json"
    )
    parser.add_argument("--data-dir", type=Path, default=Path("/vcdata"))
    parser.add_argument("--native-bin-subdir", default="bin_v90")
    parser.add_argument("--disable-native-accel", action="store_true")
    parser.add_argument("--self-test", action="store_true")
    parser.add_argument("--self-test-first", action="store_true")
    args = parser.parse_args()

    if args.self_test:
        _run_self_test(args.suite, args.manifest)
        return 0
    if args.self_test_first:
        _run_self_test(args.suite, args.manifest)
    if not args.model:
        raise SystemExit("error: at least one --model spec required")
    _run_gpu(args)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
