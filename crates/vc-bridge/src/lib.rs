//! Maps continuous latent vectors into [`vc_ir::Module`].
//!
//! Includes `StubLatentDecoder`, `GoldenLatentDecoder` (deterministic CI baseline), and
//! [`SafetensorsLatentDecoder`] (zero-dependency pure-Rust stack-masked Transformer decoder
//! loading `.safetensors` checkpoints trained with Apple Silicon MLX).

#![forbid(unsafe_code)]

mod decoder;
pub mod encoder;
pub mod safetensors;
pub mod transformer;

pub use decoder::{GoldenLatentDecoder, LatentDecoder, StubLatentDecoder, EMBEDDING_DIM};
pub use encoder::SafetensorsSpecEncoder;
pub use safetensors::SafeTensors;
pub use transformer::{SafetensorsLatentDecoder, TransformerConfig};
