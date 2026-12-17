//! Maps continuous latent vectors into [`vc_ir::Module`].
//!
//! Includes `StubLatentDecoder`, `GoldenLatentDecoder` (deterministic CI baseline), and
//! [`SafetensorsLatentDecoder`] (zero-dependency pure-Rust stack-masked Transformer decoder
//! loading `.safetensors` checkpoints trained with Apple Silicon MLX).

#![forbid(unsafe_code)]

mod decoder;
pub mod encoder;
pub mod flow;
pub mod latent_adapter;
pub mod prng;
pub mod safetensors;
pub mod transformer;
pub mod typed_decoder;
pub mod typed_encoder;
pub mod value;

pub use decoder::{GoldenLatentDecoder, LatentDecoder, StubLatentDecoder, EMBEDDING_DIM};
pub use encoder::{SafetensorsSpecEncoder, SpecEncodingWithParts};
pub use flow::{FlowConfig, SafetensorsLatentFlow};
pub use latent_adapter::{
    LatentProjector, ProjectedLatent, PromptLatentBridge, ADAPTER_ARCH, BRIDGE_ARCH, NL_VOCAB_SIZE,
};
pub use prng::SplitMix64;
pub use safetensors::SafeTensors;
pub use transformer::{SafetensorsLatentDecoder, TransformerConfig};
pub use typed_decoder::{
    typed_token_id_by_name, TypedLatentDecoder, TypedTransformerConfig, TYPED_BOS_ID, TYPED_PAD_ID,
    TYPED_VOCAB_NAMES, TYPED_VOCAB_SIZE,
};
pub use typed_encoder::{
    encode_typed_pairs, encode_typed_pairs_v2, typed_sig_id, TypedIoCase, TypedScalar,
    TypedSpecEncoder, MAX_TYPED_PAIRS, MAX_TYPED_PREFIX_PARTS, MAX_TYPED_SIGS, TYPED_PAIR_FEAT_DIM,
    TYPED_PAIR_FEAT_DIM_V2,
};
pub use value::{
    PartGroundingReport, SafetensorsValueExpert, ValueExpertConfig, VALUE_BINS, VALUE_BIN_WEIGHTS,
};
