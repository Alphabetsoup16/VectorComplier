"""Unit tests for Era 5 (`v33–v35`) generalized vocab readout, z_obs repair, and macro mining."""

from __future__ import annotations

from pathlib import Path

import numpy as np
from vectorcompiler import (
    CAND_FEATURE_DIM,
    ZOBS_FEATURE_DIM,
    BackboneVocabResultProjector,
    ExecutionFeedbackSpec,
    LatentRepairHead,
    apply_macro_motifs,
    encode_execution_feedback,
    encode_repair_candidate_features,
    expand_macro_motifs,
    mine_macro_motifs,
)


def test_backbone_vocab_projector_identity_and_roundtrip(tmp_path: Path) -> None:
    proj = BackboneVocabResultProjector.identity_init(d_model=64, rank=8, source_model="unit-test")
    assert proj.param_count() == 8 * 64 + 8 + 64 * 8 + 64 + 64
    rng = np.random.default_rng(1)
    h_in = rng.normal(0.0, 1.0, size=(5, 64)).astype(np.float32)
    h_out = proj.project_prototypes(h_in)
    # Exact identity at init (`w_up=0`, `b_up=0`, `out_scale=1`)
    assert float(np.max(np.abs(h_out - h_in))) == 0.0

    ckpt = tmp_path / "vocab_proj.safetensors"
    proj.save(ckpt, dtype="float32")
    loaded = BackboneVocabResultProjector.load(ckpt)
    h_rt = loaded.project_prototypes(h_in)
    assert float(np.max(np.abs(h_rt - h_out))) == 0.0


def test_zobs_feedback_and_repair_head_roundtrip(tmp_path: Path) -> None:
    fb = ExecutionFeedbackSpec(
        pass_frac=0.25,
        trap_kind="wrong_output",
        actual_val=41.0,
        expected_val=42.0,
        failed_len=24,
        cases_total=4,
        cases_failed=3,
    )
    vec = encode_execution_feedback(fb)
    assert vec.shape == (ZOBS_FEATURE_DIM,)
    assert vec[17] == 1.0  # off-by-one flag
    assert np.isfinite(vec).all()

    cf = encode_repair_candidate_features(["local_get_0", "i32_add"], ["local_get_0", "i32_sub"])
    assert cf.shape == (CAND_FEATURE_DIM,)
    assert np.isfinite(cf).all()

    # Synthetic separable dataset verifying learning + F32 roundtrip
    rng = np.random.default_rng(35)
    x_pos = np.concatenate(
        [np.tile(vec, (20, 1)), rng.normal(0.8, 0.2, (20, CAND_FEATURE_DIM))], axis=1
    )
    x_neg = np.concatenate(
        [np.tile(vec, (20, 1)), rng.normal(-0.8, 0.2, (20, CAND_FEATURE_DIM))], axis=1
    )
    x_all = np.concatenate([x_pos, x_neg], axis=0).astype(np.float32)
    y_all = np.array([1.0] * 20 + [0.0] * 20, dtype=np.float32)

    head = LatentRepairHead.fit_closed_form(x_all, y_all, hidden_dim=16, steps=120)
    probs = head.score_batch(x_all)
    assert float(np.mean(probs[:20])) > float(np.mean(probs[20:]))

    ckpt = tmp_path / "zobs_repair.safetensors"
    head.save(ckpt)
    loaded = LatentRepairHead.load(ckpt)
    assert float(np.max(np.abs(loaded.score_batch(x_all) - probs))) == 0.0


def test_macro_motif_mining_lossless_roundtrip() -> None:
    base_prog = [
        "local_get_0",
        "local_get_1",
        "i32_add",
        "local_set_2",
        "local_get_2",
        "i32_const_1",
        "i32_add",
        "local_set_2",
        "return",
    ]
    programs = [list(base_prog) for _ in range(20)]
    motifs = mine_macro_motifs(programs, num_motifs=4, min_len=3, max_len=6, min_count=10)
    assert len(motifs) >= 1
    assert motifs[0].tokens_saved > 0
    comp = apply_macro_motifs(base_prog, motifs)
    assert len(comp) < len(base_prog)
    exp = expand_macro_motifs(comp, motifs)
    assert exp == base_prog
