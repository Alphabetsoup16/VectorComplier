"""Thin Python SDK for VectorCompiler (`manifold` MCP + constrained logit-mask oracle)."""

from __future__ import annotations

from importlib import import_module
from typing import TYPE_CHECKING, Any

__version__ = "6.18.0"

if TYPE_CHECKING:
    from .adaptive_spec import AdaptiveDraftController as AdaptiveDraftController
    from .adaptive_spec import MacroPrefixMotifTable as MacroPrefixMotifTable
    from .arena_consensus import ARENA_DIRECT_V2_PUBLIC_RELEASE as ARENA_DIRECT_V2_PUBLIC_RELEASE
    from .arena_consensus import ARENA_DIRECT_V3_PUBLIC_RELEASE as ARENA_DIRECT_V3_PUBLIC_RELEASE
    from .arena_consensus import FastConsensusArenaV2Runner as FastConsensusArenaV2Runner
    from .arena_consensus import FastConsensusArenaV3Runner as FastConsensusArenaV3Runner
    from .arena_consensus import NonfiniteLegalLogit as NonfiniteLegalLogit
    from .arena_consensus import build_arena_direct_v2_head as build_arena_direct_v2_head
    from .arena_consensus import build_arena_direct_v3_head as build_arena_direct_v3_head
    from .arena_consensus import compute_step_signals as compute_step_signals
    from .arena_consensus import load_arena_direct_v2_checkpoint as load_arena_direct_v2_checkpoint
    from .arena_consensus import load_arena_direct_v2_consensus as load_arena_direct_v2_consensus
    from .arena_consensus import load_arena_direct_v3_checkpoint as load_arena_direct_v3_checkpoint
    from .arena_consensus import load_arena_direct_v3_consensus as load_arena_direct_v3_consensus
    from .arena_contracts import ArenaContract as ArenaContract
    from .arena_contracts import parse_inferred_contract_json as parse_inferred_contract_json
    from .arena_contracts import (
        validate_contract_for_output_mode as validate_contract_for_output_mode,
    )
    from .arena_contracts import verify_arena_contract_z3 as verify_arena_contract_z3
    from .arena_direct_v2 import DIRECT_MAX_SEQ_LEN as DIRECT_MAX_SEQ_LEN
    from .arena_direct_v2 import DIRECT_VOCAB as DIRECT_VOCAB
    from .arena_direct_v2 import DIRECT_VOCAB_SIZE as DIRECT_VOCAB_SIZE
    from .arena_direct_v2 import ArenaDirectV2Program as ArenaDirectV2Program
    from .arena_direct_v2 import canonical_direct_v2_key as canonical_direct_v2_key
    from .arena_direct_v2 import decode_tokens_to_direct_v2 as decode_tokens_to_direct_v2
    from .arena_direct_v2 import direct_v2_output_mode as direct_v2_output_mode
    from .arena_direct_v2 import direct_v2_to_arena_micro_ir as direct_v2_to_arena_micro_ir
    from .arena_direct_v2 import encode_direct_v2_to_tokens as encode_direct_v2_to_tokens
    from .arena_direct_v2 import extract_direct_v2_literals as extract_direct_v2_literals
    from .arena_direct_v2 import legal_next_direct_v2_tokens as legal_next_direct_v2_tokens
    from .arena_direct_v2 import validate_direct_v2 as validate_direct_v2
    from .arena_direct_v3 import DIRECT_V3_ABSTAIN_ID as DIRECT_V3_ABSTAIN_ID
    from .arena_direct_v3 import DIRECT_V3_BOS_ID as DIRECT_V3_BOS_ID
    from .arena_direct_v3 import DIRECT_V3_MAX_SEQ_LEN as DIRECT_V3_MAX_SEQ_LEN
    from .arena_direct_v3 import DIRECT_V3_PAD_ID as DIRECT_V3_PAD_ID
    from .arena_direct_v3 import DIRECT_V3_TOKEN_TO_ID as DIRECT_V3_TOKEN_TO_ID
    from .arena_direct_v3 import DIRECT_V3_VOCAB as DIRECT_V3_VOCAB
    from .arena_direct_v3 import DIRECT_V3_VOCAB_SIZE as DIRECT_V3_VOCAB_SIZE
    from .arena_direct_v3 import TARGET_VERSION_V3 as TARGET_VERSION_V3
    from .arena_direct_v3 import ArenaDirectV3Program as ArenaDirectV3Program
    from .arena_direct_v3 import bind_direct_v3_literals as bind_direct_v3_literals
    from .arena_direct_v3 import canonical_direct_v3_key as canonical_direct_v3_key
    from .arena_direct_v3 import (
        compile_and_run_direct_v3_wasm as compile_and_run_direct_v3_wasm,
    )
    from .arena_direct_v3 import decode_tokens_to_direct_v3 as decode_tokens_to_direct_v3
    from .arena_direct_v3 import direct_v3_max_lit_needed as direct_v3_max_lit_needed
    from .arena_direct_v3 import direct_v3_output_mode as direct_v3_output_mode
    from .arena_direct_v3 import direct_v3_to_arena_micro_ir as direct_v3_to_arena_micro_ir
    from .arena_direct_v3 import encode_direct_v3_to_tokens as encode_direct_v3_to_tokens
    from .arena_direct_v3 import extract_direct_v3_literals as extract_direct_v3_literals
    from .arena_direct_v3 import legal_next_direct_v3_tokens as legal_next_direct_v3_tokens
    from .arena_direct_v3 import validate_direct_v3 as validate_direct_v3
    from .arena_micro_ir import ArenaGuard as ArenaGuard
    from .arena_micro_ir import ArenaMicroIRSpec as ArenaMicroIRSpec
    from .arena_micro_ir import ArenaPass as ArenaPass
    from .arena_micro_ir import eval_arena_micro_ir_exact as eval_arena_micro_ir_exact
    from .arena_micro_ir import lower_arena_micro_ir_module as lower_arena_micro_ir_module
    from .arena_micro_ir import run_arena_micro_ir_wasm as run_arena_micro_ir_wasm
    from .arena_micro_ir import validate_arena_micro_ir as validate_arena_micro_ir
    from .auto import MODEL_ALIASES as MODEL_ALIASES
    from .auto import AutoExecutableModel as AutoExecutableModel
    from .auto import ExecutableOutput as ExecutableOutput
    from .auto import RuntimeProvenance as RuntimeProvenance
    from .auto import VerificationVerdict as VerificationVerdict
    from .block_drafter import BlockDraftConfig as BlockDraftConfig
    from .block_drafter import BlockSpeculativeResult as BlockSpeculativeResult
    from .block_drafter import BlockVerifyStep as BlockVerifyStep
    from .block_drafter import (
        autoregressive_masked_greedy_decode as autoregressive_masked_greedy_decode,
    )
    from .block_drafter import block_speculative_decode as block_speculative_decode
    from .block_drafter import masked_greedy_argmax as masked_greedy_argmax
    from .block_drafter import verify_block_greedy as verify_block_greedy
    from .calibrated_engine import CalibratedExecutionEngine as CalibratedExecutionEngine
    from .calibrated_engine import CalibratedPolicyConfig as CalibratedPolicyConfig
    from .calibrated_engine import CalibratedRunResult as CalibratedRunResult
    from .calibrated_engine import CandidateArtifact as CandidateArtifact
    from .calibrated_engine import EvidenceRecord as EvidenceRecord
    from .calibrated_engine import ExecOutcome as ExecOutcome
    from .cascade import CascadeResult as CascadeResult
    from .cascade import run_public_verified_cascade as run_public_verified_cascade
    from .client import ManifoldClient as ManifoldClient
    from .client import ManifoldError as ManifoldError
    from .client import encode_slice_memory as encode_slice_memory
    from .client import ensure_manifold_binary as ensure_manifold_binary
    from .client import ensure_model_asset as ensure_model_asset
    from .client import find_manifold_binary as find_manifold_binary
    from .composition_diag import build_private_capture_inventory as build_private_capture_inventory
    from .composition_diag import (
        run_loop_structure_cpu_diagnostic as run_loop_structure_cpu_diagnostic,
    )
    from .composition_diag import run_p03_composition_diagnostic as run_p03_composition_diagnostic
    from .composition_diag import run_substitution_matrix_cpu as run_substitution_matrix_cpu
    from .composition_diag import validate_composition_edge as validate_composition_edge
    from .conformal_guard import ConformalCalibrationSample as ConformalCalibrationSample
    from .conformal_guard import ConformalDecision as ConformalDecision
    from .conformal_guard import ConformalFeatures as ConformalFeatures
    from .conformal_guard import SplitConformalGuard as SplitConformalGuard
    from .conformal_guard import clopper_pearson_upper_bound as clopper_pearson_upper_bound
    from .conformal_guard import compute_finite_sample_quantile as compute_finite_sample_quantile
    from .dag_outliner import DAG_OUTLINER_ARCH as DAG_OUTLINER_ARCH
    from .dag_outliner import DAG_TOPOLOGIES as DAG_TOPOLOGIES
    from .dag_outliner import CompositionalDagExecutor as CompositionalDagExecutor
    from .dag_outliner import CompositionalExecResult as CompositionalExecResult
    from .dag_outliner import DagOutlinePrediction as DagOutlinePrediction
    from .dag_outliner import LearnedWavefrontOutliner as LearnedWavefrontOutliner
    from .dag_outliner import StageSpec as StageSpec
    from .dag_outliner import build_dag_outline_prompt as build_dag_outline_prompt
    from .dag_outliner import default_stage_specs_for_topology as default_stage_specs_for_topology
    from .dag_outliner import parse_stage_specs_json as parse_stage_specs_json
    from .decomposer import CAND_FEATURE_DIM as CAND_FEATURE_DIM
    from .decomposer import TRAP_KINDS as TRAP_KINDS
    from .decomposer import ZOBS_FEATURE_DIM as ZOBS_FEATURE_DIM
    from .decomposer import AutonomousPlanResult as AutonomousPlanResult
    from .decomposer import AutonomousWavefrontPlanner as AutonomousWavefrontPlanner
    from .decomposer import ExecutionFeedbackSpec as ExecutionFeedbackSpec
    from .decomposer import LatentRepairHead as LatentRepairHead
    from .decomposer import MacroMotif as MacroMotif
    from .decomposer import WavefrontDecomposer as WavefrontDecomposer
    from .decomposer import apply_macro_motifs as apply_macro_motifs
    from .decomposer import encode_execution_feedback as encode_execution_feedback
    from .decomposer import encode_repair_candidate_features as encode_repair_candidate_features
    from .decomposer import expand_macro_motifs as expand_macro_motifs
    from .decomposer import mine_macro_motifs as mine_macro_motifs
    from .engine_tap import EngineTapConfig as EngineTapConfig
    from .engine_tap import MlxPrefillTap as MlxPrefillTap
    from .engine_tap import PyTorchLayerTapHook as PyTorchLayerTapHook
    from .engine_tap import SglangHiddenStateTap as SglangHiddenStateTap
    from .engine_tap import TapCapture as TapCapture
    from .engine_tap import VllmHiddenStateTap as VllmHiddenStateTap
    from .engine_tap import sglang_model_runner_snippet as sglang_model_runner_snippet
    from .engine_tap import vllm_worker_patch_snippet as vllm_worker_patch_snippet
    from .exec14b import ArenaProgram as ArenaProgram
    from .exec14b import ExecutionModel as ExecutionModel
    from .executable_head import CheckpointHeaderInfo as CheckpointHeaderInfo
    from .executable_head import ExecutableHeadBundle as ExecutableHeadBundle
    from .executable_head import ExecutableHeadSpec as ExecutableHeadSpec
    from .executable_head import attach_executable_head as attach_executable_head
    from .executable_head import inspect_checkpoint_header as inspect_checkpoint_header
    from .gpu import run_metal_shader_mlx as run_metal_shader_mlx
    from .interface_extractor import INTERFACE_EXTRACTOR_ARCH as INTERFACE_EXTRACTOR_ARCH
    from .interface_extractor import InferredInterface as InferredInterface
    from .interface_extractor import NeuralInterfaceExtractor as NeuralInterfaceExtractor
    from .interface_extractor import NeuralInterfacePrediction as NeuralInterfacePrediction
    from .interface_extractor import canonical_sig_id as canonical_sig_id
    from .interface_extractor import infer_interface_from_prompt as infer_interface_from_prompt
    from .interface_extractor import interface_from_public_cases as interface_from_public_cases
    from .latent import LatentSession as LatentSession
    from .latent import encode_f16_b64 as encode_f16_b64
    from .latent_gate import RESULT_SYMBOLS as RESULT_SYMBOLS
    from .latent_gate import AlignedResultProjector as AlignedResultProjector
    from .latent_gate import BackboneVocabResultProjector as BackboneVocabResultProjector
    from .latent_gate import CandidateRerankerHead as CandidateRerankerHead
    from .latent_gate import ExecutionResultSpec as ExecutionResultSpec
    from .latent_gate import GateVerdict as GateVerdict
    from .latent_gate import InterleavedLatentExecutor as InterleavedLatentExecutor
    from .latent_gate import InterleavedRunResult as InterleavedRunResult
    from .latent_gate import RerankResult as RerankResult
    from .latent_gate import ResultResidualProjector as ResultResidualProjector
    from .latent_gate import SinglePassLatentGate as SinglePassLatentGate
    from .latent_gate import encode_execution_result as encode_execution_result
    from .latent_gate import encode_result_symbol_ids as encode_result_symbol_ids
    from .launch import AGENT_PRESETS as AGENT_PRESETS
    from .launch import AgentPreset as AgentPreset
    from .launch import build_agent_launch_env as build_agent_launch_env
    from .mask import MaskOracle as MaskOracle
    from .mask import apply_mask_to_logits as apply_mask_to_logits
    from .mlx_runtime import CompiledStepBudgetCache as CompiledStepBudgetCache
    from .mlx_runtime import LocalLatentRuntime as LocalLatentRuntime
    from .mlx_runtime import LowerKvPrefixCache as LowerKvPrefixCache
    from .mlx_runtime import MlxQwenResidualBackend as MlxQwenResidualBackend
    from .mlx_runtime import ResidualExtractor as ResidualExtractor
    from .mlx_runtime import configure_mlx_metal_env as configure_mlx_metal_env
    from .mlx_runtime import load_native_wasm_head_metadata as load_native_wasm_head_metadata
    from .mlx_runtime import load_safetensors_selective as load_safetensors_selective
    from .motif_codec import CODEC_SCHEMA_VERSION as CODEC_SCHEMA_VERSION
    from .motif_codec import CodecMotif as CodecMotif
    from .motif_codec import StitchMotifCodec as StitchMotifCodec
    from .native_accel import AccelBackend as AccelBackend
    from .native_accel import has_native_accel as has_native_accel
    from .native_accel import has_native_batch_accel as has_native_batch_accel
    from .neural import PinnedHeadArtifact as PinnedHeadArtifact
    from .neural import resolve_pinned_head as resolve_pinned_head
    from .p2_decision_gate import build_frozen_group_splits as build_frozen_group_splits
    from .p2_decision_gate import (
        build_reserved_confirmation_manifest as build_reserved_confirmation_manifest,
    )
    from .p2_decision_gate import compute_training_gate as compute_training_gate
    from .p2_decision_gate import evaluate_p2_decision_gate as evaluate_p2_decision_gate
    from .p2_decision_gate import evaluate_paired_arm_gate as evaluate_paired_arm_gate
    from .planner import HierarchicalLatentPlanner as HierarchicalLatentPlanner
    from .planner import ModuleOutline as ModuleOutline
    from .planner import PlannedFuncSpec as PlannedFuncSpec
    from .planner import compute_wavefront_levels as compute_wavefront_levels
    from .prompt_conditioning import PROMPT_CONDITIONING_NONE as PROMPT_CONDITIONING_NONE
    from .prompt_conditioning import (
        PROMPT_CONDITIONING_SIG_HEADER_V1 as PROMPT_CONDITIONING_SIG_HEADER_V1,
    )
    from .prompt_conditioning import format_row_prompt as format_row_prompt
    from .prompt_conditioning import format_sig_header_v1 as format_sig_header_v1
    from .ratchet_cache import CanonicalPrompt as CanonicalPrompt
    from .ratchet_cache import RatchetEntry as RatchetEntry
    from .ratchet_cache import RatchetLookup as RatchetLookup
    from .ratchet_cache import RatchetSignature as RatchetSignature
    from .ratchet_cache import RatchetStats as RatchetStats
    from .ratchet_cache import WasmRatchetCache as WasmRatchetCache
    from .ratchet_cache import canonicalize_prompt as canonicalize_prompt
    from .ratchet_cache import compute_ir_sha256 as compute_ir_sha256
    from .ratchet_cache import compute_wasm_sha256 as compute_wasm_sha256
    from .reinforce_k import AsyncReplayBuffer as AsyncReplayBuffer
    from .reinforce_k import RolloutGroup as RolloutGroup
    from .reinforce_k import RolloutTrajectory as RolloutTrajectory
    from .reinforce_k import compute_rloo_advantages as compute_rloo_advantages
    from .reinforce_k import compute_tis_importance_weights as compute_tis_importance_weights
    from .reuse_benchmark import (
        run_real_cost_economics_benchmark as run_real_cost_economics_benchmark,
    )
    from .reuse_benchmark import run_reuse_over_time_benchmark as run_reuse_over_time_benchmark
    from .router import RouteDecision as RouteDecision
    from .router import UpstreamForwarder as UpstreamForwarder
    from .router import build_verdict_assumptions as build_verdict_assumptions
    from .router import classify_request as classify_request
    from .server import create_latent_http_server as create_latent_http_server
    from .server import detect_model_profile as detect_model_profile
    from .server import resolve_server_assets as resolve_server_assets
    from .stage_conditioned import FROZEN_PILOT_CAP as FROZEN_PILOT_CAP
    from .stage_conditioned import StageConditioningPacket as StageConditioningPacket
    from .stage_conditioned import (
        build_neutral_length_matched_packet as build_neutral_length_matched_packet,
    )
    from .stage_conditioned import (
        run_p11_vertical_slice_controls as run_p11_vertical_slice_controls,
    )
    from .ternary import TERNARY_GATE_ARCH as TERNARY_GATE_ARCH
    from .ternary import TernarySinglePassGate as TernarySinglePassGate
    from .ternary import pack_ternary_2bit as pack_ternary_2bit
    from .ternary import quantize_absmean_ternary as quantize_absmean_ternary
    from .ternary import unpack_ternary_2bit as unpack_ternary_2bit
    from .trace_repair import CaseWitnessRecord as CaseWitnessRecord
    from .trace_repair import DivergenceRecord as DivergenceRecord
    from .trace_repair import aggregate_case_outcomes as aggregate_case_outcomes
    from .trace_repair import classify_trap_category as classify_trap_category
    from .trace_repair import (
        compare_structural_vs_local_vs_resampling as compare_structural_vs_local_vs_resampling,
    )
    from .trace_repair import generate_general_local_edits as generate_general_local_edits
    from .trace_repair import localize_general_divergence as localize_general_divergence
    from .trace_repair import normalize_i32_public_case as normalize_i32_public_case
    from .trace_repair import run_general_trace_repair as run_general_trace_repair
    from .verified_arena import (
        DSSE_VERIFIED_HOSTED_MODULE_PAYLOAD_TYPE as DSSE_VERIFIED_HOSTED_MODULE_PAYLOAD_TYPE,
    )
    from .verified_arena import (
        PROOF_SCOPE_INFERRED_CONTRACT_PROVEN as PROOF_SCOPE_INFERRED_CONTRACT_PROVEN,
    )
    from .verified_arena import (
        execute_and_attest_hosted_module as execute_and_attest_hosted_module,
    )
    from .verified_arena import inspect_wasm_imports as inspect_wasm_imports
    from .verified_arena import validate_import_allowlist as validate_import_allowlist
    from .verified_arena import verify_hosted_module_receipt as verify_hosted_module_receipt

# Keep the public API discoverable without importing model runtimes or evaluation tools.
_EXPORTS = {
    "AGENT_PRESETS": "launch",
    "ARENA_DIRECT_V2_PUBLIC_RELEASE": "arena_consensus",
    "ARENA_DIRECT_V3_PUBLIC_RELEASE": "arena_consensus",
    "CAND_FEATURE_DIM": "decomposer",
    "CODEC_SCHEMA_VERSION": "motif_codec",
    "DAG_OUTLINER_ARCH": "dag_outliner",
    "DAG_TOPOLOGIES": "dag_outliner",
    "DIRECT_MAX_SEQ_LEN": "arena_direct_v2",
    "DIRECT_V3_ABSTAIN_ID": "arena_direct_v3",
    "DIRECT_V3_BOS_ID": "arena_direct_v3",
    "DIRECT_V3_MAX_SEQ_LEN": "arena_direct_v3",
    "DIRECT_V3_PAD_ID": "arena_direct_v3",
    "DIRECT_V3_TOKEN_TO_ID": "arena_direct_v3",
    "DIRECT_V3_VOCAB": "arena_direct_v3",
    "DIRECT_V3_VOCAB_SIZE": "arena_direct_v3",
    "DIRECT_VOCAB": "arena_direct_v2",
    "DIRECT_VOCAB_SIZE": "arena_direct_v2",
    "TARGET_VERSION_V3": "arena_direct_v3",
    "FROZEN_PILOT_CAP": "stage_conditioned",
    "INTERFACE_EXTRACTOR_ARCH": "interface_extractor",
    "MODEL_ALIASES": "auto",
    "PROMPT_CONDITIONING_NONE": "prompt_conditioning",
    "PROMPT_CONDITIONING_SIG_HEADER_V1": "prompt_conditioning",
    "RESULT_SYMBOLS": "latent_gate",
    "TERNARY_GATE_ARCH": "ternary",
    "TRAP_KINDS": "decomposer",
    "ZOBS_FEATURE_DIM": "decomposer",
    "AccelBackend": "native_accel",
    "AdaptiveDraftController": "adaptive_spec",
    "AgentPreset": "launch",
    "AlignedResultProjector": "latent_gate",
    "ArenaContract": "arena_contracts",
    "ArenaDirectV2Program": "arena_direct_v2",
    "ArenaDirectV3Program": "arena_direct_v3",
    "ArenaProgram": "exec14b",
    "ExecutionModel": "exec14b",
    "ArenaGuard": "arena_micro_ir",
    "ArenaMicroIRSpec": "arena_micro_ir",
    "ArenaPass": "arena_micro_ir",
    "AsyncReplayBuffer": "reinforce_k",
    "AutoExecutableModel": "auto",
    "AutonomousPlanResult": "decomposer",
    "AutonomousWavefrontPlanner": "decomposer",
    "BackboneVocabResultProjector": "latent_gate",
    "BlockDraftConfig": "block_drafter",
    "BlockSpeculativeResult": "block_drafter",
    "BlockVerifyStep": "block_drafter",
    "CalibratedExecutionEngine": "calibrated_engine",
    "CalibratedPolicyConfig": "calibrated_engine",
    "CalibratedRunResult": "calibrated_engine",
    "CandidateArtifact": "calibrated_engine",
    "CandidateRerankerHead": "latent_gate",
    "CanonicalPrompt": "ratchet_cache",
    "CascadeResult": "cascade",
    "CaseWitnessRecord": "trace_repair",
    "CheckpointHeaderInfo": "executable_head",
    "CodecMotif": "motif_codec",
    "CompiledStepBudgetCache": "mlx_runtime",
    "CompositionalDagExecutor": "dag_outliner",
    "CompositionalExecResult": "dag_outliner",
    "ConformalCalibrationSample": "conformal_guard",
    "ConformalDecision": "conformal_guard",
    "ConformalFeatures": "conformal_guard",
    "DagOutlinePrediction": "dag_outliner",
    "DivergenceRecord": "trace_repair",
    "EngineTapConfig": "engine_tap",
    "EvidenceRecord": "calibrated_engine",
    "ExecOutcome": "calibrated_engine",
    "ExecutableHeadBundle": "executable_head",
    "ExecutableHeadSpec": "executable_head",
    "ExecutableOutput": "auto",
    "ExecutionFeedbackSpec": "decomposer",
    "ExecutionResultSpec": "latent_gate",
    "FastConsensusArenaV2Runner": "arena_consensus",
    "FastConsensusArenaV3Runner": "arena_consensus",
    "NonfiniteLegalLogit": "arena_consensus",
    "GateVerdict": "latent_gate",
    "HierarchicalLatentPlanner": "planner",
    "InferredInterface": "interface_extractor",
    "InterleavedLatentExecutor": "latent_gate",
    "InterleavedRunResult": "latent_gate",
    "LatentRepairHead": "decomposer",
    "LatentSession": "latent",
    "LearnedWavefrontOutliner": "dag_outliner",
    "LocalLatentRuntime": "mlx_runtime",
    "LowerKvPrefixCache": "mlx_runtime",
    "MacroMotif": "decomposer",
    "MacroPrefixMotifTable": "adaptive_spec",
    "ManifoldClient": "client",
    "ManifoldError": "client",
    "MaskOracle": "mask",
    "MlxPrefillTap": "engine_tap",
    "CachedArenaArtifact": "verified_arena",
    "DSSE_VERIFIED_ARENA_DAG_PAYLOAD_TYPE": "verified_arena",
    "DSSE_VERIFIED_ARENA_PAYLOAD_TYPE": "verified_arena",
    "DSSE_VERIFIED_COMPONENT_PAYLOAD_TYPE": "verified_arena",
    "DSSE_VERIFIED_HOSTED_MODULE_PAYLOAD_TYPE": "verified_arena",
    "PROOF_SCOPE_EXAMPLE_CHECKED": "verified_arena",
    "PROOF_SCOPE_FORMAL_PROVEN": "verified_arena",
    "PROOF_SCOPE_INFERRED_CONTRACT_PROVEN": "verified_arena",
    "PROOF_SCOPE_PROPERTY_AND_EXAMPLE_CHECKED": "verified_arena",
    "PROOF_SCOPE_STRENGTH": "verified_arena",
    "MlxQwenResidualBackend": "mlx_runtime",
    "ModuleOutline": "planner",
    "NeuralInterfaceExtractor": "interface_extractor",
    "NeuralInterfacePrediction": "interface_extractor",
    "PinnedHeadArtifact": "neural",
    "PlannedFuncSpec": "planner",
    "PyTorchLayerTapHook": "engine_tap",
    "RatchetEntry": "ratchet_cache",
    "RatchetLookup": "ratchet_cache",
    "RatchetSignature": "ratchet_cache",
    "RatchetStats": "ratchet_cache",
    "RerankResult": "latent_gate",
    "ResidualExtractor": "mlx_runtime",
    "ResultResidualProjector": "latent_gate",
    "RolloutGroup": "reinforce_k",
    "RolloutTrajectory": "reinforce_k",
    "RouteDecision": "router",
    "RuntimeProvenance": "auto",
    "SglangHiddenStateTap": "engine_tap",
    "SinglePassLatentGate": "latent_gate",
    "SplitConformalGuard": "conformal_guard",
    "StageConditioningPacket": "stage_conditioned",
    "StageSpec": "dag_outliner",
    "StitchMotifCodec": "motif_codec",
    "TapCapture": "engine_tap",
    "TernarySinglePassGate": "ternary",
    "UpstreamForwarder": "router",
    "VerificationVerdict": "auto",
    "VerifiedArenaCache": "verified_arena",
    "VerifiedArenaStage": "verified_arena",
    "VllmHiddenStateTap": "engine_tap",
    "WasmRatchetCache": "ratchet_cache",
    "WavefrontDecomposer": "decomposer",
    "aggregate_case_outcomes": "trace_repair",
    "apply_macro_motifs": "decomposer",
    "apply_mask_to_logits": "mask",
    "attach_executable_head": "executable_head",
    "autoregressive_masked_greedy_decode": "block_drafter",
    "block_speculative_decode": "block_drafter",
    "bind_direct_v3_literals": "arena_direct_v3",
    "build_agent_launch_env": "launch",
    "build_arena_direct_v2_head": "arena_consensus",
    "build_arena_direct_v3_head": "arena_consensus",
    "compute_step_signals": "arena_consensus",
    "build_dag_outline_prompt": "dag_outliner",
    "build_frozen_group_splits": "p2_decision_gate",
    "build_neutral_length_matched_packet": "stage_conditioned",
    "build_private_capture_inventory": "composition_diag",
    "build_reserved_confirmation_manifest": "p2_decision_gate",
    "build_verdict_assumptions": "router",
    "canonical_direct_v2_key": "arena_direct_v2",
    "canonical_direct_v3_key": "arena_direct_v3",
    "compile_and_run_direct_v3_wasm": "arena_direct_v3",
    "canonical_sig_id": "interface_extractor",
    "canonicalize_prompt": "ratchet_cache",
    "classify_request": "router",
    "classify_trap_category": "trace_repair",
    "clopper_pearson_upper_bound": "conformal_guard",
    "compare_structural_vs_local_vs_resampling": "trace_repair",
    "compute_finite_sample_quantile": "conformal_guard",
    "compute_ir_sha256": "ratchet_cache",
    "compute_rloo_advantages": "reinforce_k",
    "compute_tis_importance_weights": "reinforce_k",
    "compute_training_gate": "p2_decision_gate",
    "compute_wasm_sha256": "ratchet_cache",
    "compute_wavefront_levels": "planner",
    "configure_mlx_metal_env": "mlx_runtime",
    "create_latent_http_server": "server",
    "default_stage_specs_for_topology": "dag_outliner",
    "decode_tokens_to_direct_v2": "arena_direct_v2",
    "decode_tokens_to_direct_v3": "arena_direct_v3",
    "detect_model_profile": "server",
    "direct_v2_output_mode": "arena_direct_v2",
    "direct_v2_to_arena_micro_ir": "arena_direct_v2",
    "direct_v3_max_lit_needed": "arena_direct_v3",
    "direct_v3_output_mode": "arena_direct_v3",
    "direct_v3_to_arena_micro_ir": "arena_direct_v3",
    "encode_direct_v2_to_tokens": "arena_direct_v2",
    "encode_direct_v3_to_tokens": "arena_direct_v3",
    "encode_execution_feedback": "decomposer",
    "encode_execution_result": "latent_gate",
    "encode_f16_b64": "latent",
    "encode_repair_candidate_features": "decomposer",
    "encode_result_symbol_ids": "latent_gate",
    "encode_slice_memory": "client",
    "ensure_manifold_binary": "client",
    "ensure_model_asset": "client",
    "eval_arena_micro_ir_exact": "arena_micro_ir",
    "execute_and_attest_arena": "verified_arena",
    "execute_and_attest_arena_dag": "verified_arena",
    "execute_and_attest_hosted_module": "verified_arena",
    "export_verified_component": "verified_arena",
    "evaluate_p2_decision_gate": "p2_decision_gate",
    "evaluate_paired_arm_gate": "p2_decision_gate",
    "expand_macro_motifs": "decomposer",
    "extract_direct_v2_literals": "arena_direct_v2",
    "extract_direct_v3_literals": "arena_direct_v3",
    "find_manifold_binary": "client",
    "format_row_prompt": "prompt_conditioning",
    "format_sig_header_v1": "prompt_conditioning",
    "generate_general_local_edits": "trace_repair",
    "has_native_accel": "native_accel",
    "has_native_batch_accel": "native_accel",
    "infer_interface_from_prompt": "interface_extractor",
    "inspect_checkpoint_header": "executable_head",
    "inspect_wasm_imports": "verified_arena",
    "interface_from_public_cases": "interface_extractor",
    "legal_next_direct_v2_tokens": "arena_direct_v2",
    "legal_next_direct_v3_tokens": "arena_direct_v3",
    "load_arena_direct_v2_checkpoint": "arena_consensus",
    "load_arena_direct_v2_consensus": "arena_consensus",
    "load_arena_direct_v3_checkpoint": "arena_consensus",
    "load_arena_direct_v3_consensus": "arena_consensus",
    "load_native_wasm_head_metadata": "mlx_runtime",
    "load_safetensors_selective": "mlx_runtime",
    "localize_general_divergence": "trace_repair",
    "lower_arena_micro_ir_module": "arena_micro_ir",
    "masked_greedy_argmax": "block_drafter",
    "mine_macro_motifs": "decomposer",
    "normalize_i32_public_case": "trace_repair",
    "pack_ternary_2bit": "ternary",
    "parse_inferred_contract_json": "arena_contracts",
    "parse_stage_specs_json": "dag_outliner",
    "proof_scope_satisfies": "verified_arena",
    "quantize_absmean_ternary": "ternary",
    "resolve_pinned_head": "neural",
    "resolve_server_assets": "server",
    "run_arena_micro_ir_wasm": "arena_micro_ir",
    "run_general_trace_repair": "trace_repair",
    "run_loop_structure_cpu_diagnostic": "composition_diag",
    "run_metal_shader_mlx": "gpu",
    "run_p03_composition_diagnostic": "composition_diag",
    "run_p11_vertical_slice_controls": "stage_conditioned",
    "run_public_verified_cascade": "cascade",
    "run_real_cost_economics_benchmark": "reuse_benchmark",
    "run_reuse_over_time_benchmark": "reuse_benchmark",
    "run_substitution_matrix_cpu": "composition_diag",
    "sglang_model_runner_snippet": "engine_tap",
    "unpack_ternary_2bit": "ternary",
    "validate_arena_micro_ir": "arena_micro_ir",
    "validate_composition_edge": "composition_diag",
    "validate_contract_for_output_mode": "arena_contracts",
    "validate_direct_v2": "arena_direct_v2",
    "validate_direct_v3": "arena_direct_v3",
    "validate_import_allowlist": "verified_arena",
    "verify_arena_contract_z3": "arena_contracts",
    "verify_arena_dag_receipt": "verified_arena",
    "verify_arena_receipt": "verified_arena",
    "verify_component_receipt": "verified_arena",
    "verify_hosted_module_receipt": "verified_arena",
    "verify_block_greedy": "block_drafter",
    "vllm_worker_patch_snippet": "engine_tap",
}
__all__ = list(_EXPORTS)


def __getattr__(name: str) -> Any:
    module = _EXPORTS.get(name)
    if module is None:
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
    value = getattr(import_module(f".{module}", __name__), name)
    globals()[name] = value
    return value


def __dir__() -> list[str]:
    return sorted(set(globals()) | set(__all__))
