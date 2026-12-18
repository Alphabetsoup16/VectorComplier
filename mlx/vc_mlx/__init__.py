"""Shared MLX neural models, checkpoint helpers, and evaluation metrics for VectorCompiler."""

from .checkpoints import (
    cast_weight_dict,
    load_packed_sequence_cache,
    save_caft_encoder,
    save_decoder_v4_safetensors,
    save_packed_sequence_cache,
    save_safetensors,
    update_model_manifest,
)
from .experiment import parallel_eval_tasks, precompute_typed_teacher, write_clean_json
from .metrics import auc_binary, l2_norm, spearman_corr, time_sin_cos_np
from .models import (
    PROG_FINE_SLOTS,
    Z_DIM,
    ProgramTreeEncoder,
    SpecEncoderCaftV1,
)

__all__ = [
    "PROG_FINE_SLOTS",
    "Z_DIM",
    "ProgramTreeEncoder",
    "SpecEncoderCaftV1",
    "auc_binary",
    "cast_weight_dict",
    "l2_norm",
    "load_packed_sequence_cache",
    "parallel_eval_tasks",
    "precompute_typed_teacher",
    "save_caft_encoder",
    "save_decoder_v4_safetensors",
    "save_packed_sequence_cache",
    "save_safetensors",
    "spearman_corr",
    "time_sin_cos_np",
    "update_model_manifest",
    "write_clean_json",
]
