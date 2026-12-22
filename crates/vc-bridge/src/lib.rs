//! Maps continuous latent vectors into [`vc_ir::Module`].
//!
//! Includes `StubLatentDecoder`, `GoldenLatentDecoder` (deterministic CI baseline), and
//! [`SafetensorsLatentDecoder`] (zero-dependency pure-Rust stack-masked Transformer decoder
//! loading `.safetensors` checkpoints trained with Apple Silicon MLX).

#![forbid(unsafe_code)]

mod decoder;
pub mod direct_decoder;
pub mod encoder;
pub mod intact;
pub mod latent_adapter;
pub mod prng;
pub mod root_lts;
pub mod safetensors;
pub mod ternary;
pub mod transformer;
pub mod typed_decoder;
pub mod typed_encoder;

pub use decoder::{GoldenLatentDecoder, LatentDecoder, StubLatentDecoder, EMBEDDING_DIM};
pub use direct_decoder::{
    DirectDecodedCandidate, DirectDecoderConfig, DirectLatentWasmDecoder, DirectMaskedCandidate,
    EncodedMemory as DirectEncodedMemory, DIRECT_DECODER_ARCH,
};
pub use encoder::{SafetensorsSpecEncoder, SpecEncodingWithParts};
pub use intact::{IntactJumpOperator, IntactJumpPrediction, INTACT_ARCH};
pub use latent_adapter::{
    LatentFeedbackProjector, LatentProjector, LatentResampler, ProjectedLatent, PromptLatentBridge,
    ADAPTER_ARCH, BRIDGE_ARCH, FEEDBACK_PROJ_ARCH, NL_VOCAB_SIZE, RESAMPLER_ARCH,
};
pub use prng::SplitMix64;
pub use root_lts::{
    apply_robust_normalization, search_typed_root_lts, search_typed_root_lts_with_trace,
    RootLtsConfig, RootLtsRerooter, RootLtsResult, RootLtsStepRecord, RootLtsTrace, BETA_MAX,
    CONTEXT_DIM,
};
pub use safetensors::{bf16_to_f32, f16_to_f32, SafeTensors};
pub use ternary::TernaryLinear;
pub use transformer::{SafetensorsLatentDecoder, TransformerConfig};
pub use typed_decoder::{
    typed_token_id_by_name, TypedLatentDecoder, TypedTransformerConfig, TYPED_BOS_ID, TYPED_PAD_ID,
    TYPED_VOCAB_NAMES, TYPED_VOCAB_SIZE, TYPED_VOCAB_SIZE_V6, TYPED_VOCAB_SIZE_V7,
    TYPED_VOCAB_SIZE_V8,
};
pub use typed_encoder::{
    encode_typed_pairs, encode_typed_pairs_v2, typed_sig_id, TypedIoCase, TypedScalar,
    TypedSpecEncoder, MAX_TYPED_PAIRS, MAX_TYPED_PREFIX_PARTS, MAX_TYPED_SIGS, TYPED_PAIR_FEAT_DIM,
    TYPED_PAIR_FEAT_DIM_V2,
};
