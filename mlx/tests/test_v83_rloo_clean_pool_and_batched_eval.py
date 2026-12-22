"""Unit tests for v8.3 RLOO clean pool overrides, require_call gate, and batched greedy eval."""

from __future__ import annotations

import ast
import sys
from pathlib import Path
from typing import Any

import pytest

MLX_DIR = Path(__file__).resolve().parents[1]
if str(MLX_DIR) not in sys.path:
    sys.path.insert(0, str(MLX_DIR))


def test_rloo_v83_cli_flags_and_syntax() -> None:
    p = MLX_DIR / "train_v40_rloo_cloud.py"
    src = p.read_text(encoding="utf-8")
    assert ast.parse(src, filename=str(p)) is not None
    for flag in (
        '"--rl-pool-file"',
        '"--include-legacy-v17-pools"',
        '"--val-file"',
        '"--sft-train-file"',
        '"--eval-batch-size"',
        '"--save-task-outcomes"',
    ):
        assert flag in src, f"missing flag {flag}"
    assert "def _apply_require_call_gate(" in src
    assert "def decode_greedy_batch(" in src
    assert "def _prefill_kv_batch(" in src
    assert '"rl_pool_file": str(rl_pool_path)' in src
    assert '"val_file": str(val_path)' in src
    assert '"sft_train_file": str(sft_train_path)' in src
    assert '"eval_batch_size": int(args.eval_batch_size)' in src
    assert '"v83"' in src and '"v82"' in src and '"v81"' in src


def test_rloo_require_call_gate_and_decode_greedy_batch_parity() -> None:
    torch = pytest.importorskip("torch")
    np = pytest.importorskip("numpy")
    transformers = pytest.importorskip("transformers")
    import train_v40_rloo_cloud as rloo_mod

    call_local = rloo_mod.TYPED_NAME_TO_ID["call_local_0"]
    call_imp = rloo_mod.TYPED_NAME_TO_ID["call_import_0"]
    assert rloo_mod._apply_require_call_gate({"require_call": True}, [14, 2], True, 1.05) == (
        False,
        0.25,
    )
    assert rloo_mod._apply_require_call_gate({"require_call": True}, [14, 2], False, 0.1) == (
        False,
        0.1,
    )
    assert rloo_mod._apply_require_call_gate(
        {"require_call": True}, [call_local, 2], True, 1.05
    ) == (True, 1.05)
    assert rloo_mod._apply_require_call_gate({"require_call": True}, [call_imp, 2], True, 1.05) == (
        True,
        1.05,
    )
    assert rloo_mod._apply_require_call_gate({"require_call": False}, [14, 2], True, 1.05) == (
        True,
        1.05,
    )

    torch.manual_seed(17)
    cfg = transformers.Qwen2Config(
        vocab_size=256,
        hidden_size=64,
        intermediate_size=128,
        num_hidden_layers=4,
        num_attention_heads=4,
        num_key_value_heads=2,
        max_position_embeddings=128,
    )
    base = transformers.Qwen2ForCausalLM(cfg).to(torch.device("cpu"))
    base.eval()
    for param in base.parameters():
        param.requires_grad_(False)
    head = rloo_mod._DepthAwareNativeHead(
        base,
        layer_split=2,
        rank=4,
        alpha=8.0,
        num_think=2,
        use_ckpt=False,
        device=torch.device("cpu"),
        act_dtype=torch.float32,
    )
    with torch.no_grad():
        head.wasm_head.weight.normal_(std=0.2)
        head.wasm_emb.weight.normal_(std=0.2)
    head.eval()

    class _FakePool:
        def __init__(self, max_lens: list[int]) -> None:
            self._max_lens = max_lens

        def query_mask_batch(
            self, items: list[tuple[dict[str, Any], list[str], bool]]
        ) -> list[Any]:
            return [self.query_mask(t, nm, decode=d) for t, nm, d in items]

        def query_mask(
            self, task: dict[str, Any], names: list[str], *, decode: bool = False
        ) -> tuple[list[int], dict[str, Any] | None]:
            if decode:
                return [], {"len": len(names)}
            if len(names) >= self._max_lens[task["idx"]]:
                return [2], None
            return [14, 15, 16, 17, 25, 26, 27], None

    p_lens = [3, 15, 6, 12, 4, 10, 8, 5]
    max_lens = [2, 16, 5, 11, 1, 9, 13, 3]
    h_prompts = [torch.randn(L, 64) for L in p_lens]
    sig_ids = [i % 5 for i in range(len(p_lens))]
    tasks = [{"idx": i} for i in range(len(p_lens))]
    pool = _FakePool(max_lens)

    s_ids_all = []
    s_l0_all = []
    for hi, si, tk in zip(h_prompts, sig_ids, tasks, strict=True):
        ikv, l0, t_tot = head._prefill_kv(hi.unsqueeze(0), si)
        ids_s, _, _, _ = head._decode_from_kv(ikv, l0, t_tot, tk, pool, temp=0.0)  # type: ignore[arg-type]
        s_ids_all.append(ids_s)
        s_l0_all.append(l0)

    b_out, b_l0 = head.decode_greedy_batch(
        h_prompts,
        sig_ids,
        tasks,
        pool,
        batch_size=3,
        return_first_logits=True,  # type: ignore[arg-type]
    )
    max_diff = max(float(np.max(np.abs(a - b))) for a, b in zip(s_l0_all, b_l0, strict=True))
    assert max_diff < 1e-4, f"max_l0_diff={max_diff}"
    for i, (si_ids, (bi_ids, _)) in enumerate(zip(s_ids_all, b_out, strict=True)):
        assert si_ids == bi_ids, f"item {i} mismatch: {si_ids} vs {bi_ids}"
