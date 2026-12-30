//! Single shared execution engine backing both the `manifold` CLI and MCP server.
//!
//! All domain operations produce concise summaries (for chat/CLI humans) paired
//! with typed `serde_json::Value` payloads (`structuredContent` / `--json`), plus
//! actionable error hints so coding agents can self-correct on first retry.

pub(crate) mod bits;
pub mod common;
mod link;
pub mod mask;
mod run;
pub(crate) mod solve;
pub mod synth;

pub use synth::LatentFeedbackTensors;

use std::collections::HashMap;
use std::path::{Path, PathBuf};
use std::sync::{Arc, Mutex, OnceLock};

use serde_json::Value;
use vc_bridge::{
    DirectLatentWasmDecoder, IntactJumpOperator, LatentFeedbackProjector, LatentResampler,
    PromptLatentBridge, RootLtsRerooter, TypedLatentDecoder, TypedSpecEncoder,
};
use vc_link::{index_builtin_packs, LatentSymbolTable};

use common::resolve_model_file;
pub use mask::run_mask_server_stdio;

#[derive(Clone, Debug, Default)]
pub struct ManifoldConfig {
    pub weights_path: Option<PathBuf>,
    pub encoder_path: Option<PathBuf>,
}

#[derive(Clone, Debug)]
pub struct OpOutcome {
    pub summary: String,
    pub structured: Value,
}

#[derive(Clone, Debug)]
pub struct OpError {
    pub message: String,
    pub hint: String,
}

impl OpError {
    pub fn new(message: impl Into<String>, hint: impl Into<String>) -> Self {
        Self {
            message: message.into(),
            hint: hint.into(),
        }
    }

    pub fn diagnostic(&self) -> Value {
        serde_json::json!({"code":"operation_failed","message":self.message,"hint":self.hint,"retryable":false})
    }

    pub fn format_agent(&self) -> String {
        format!("{}\nHint: {}", self.message, self.hint)
    }
}

impl std::fmt::Display for OpError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "{}", self.format_agent())
    }
}

impl std::error::Error for OpError {}

#[derive(Clone)]
enum SequenceAdapter {
    Direct(Arc<DirectLatentWasmDecoder>),
    Resampler(Arc<LatentResampler>),
}

struct LoadedTypedDecoder {
    decoder: TypedLatentDecoder,
    sha256: String,
}

impl LoadedTypedDecoder {
    fn from_file(path: &Path) -> anyhow::Result<Self> {
        let bytes = vc_bridge::SafeTensors::read_bounded(path)?;
        Ok(Self {
            decoder: TypedLatentDecoder::from_bytes(&bytes)?,
            sha256: vc_verify::sha256_hex(&bytes),
        })
    }
}

pub struct ManifoldEngine {
    typed_weights_path: Option<PathBuf>,
    typed_comp_weights_path: Option<PathBuf>,
    typed_encoder_path: Option<PathBuf>,
    nl_bridge_path: Option<PathBuf>,
    resampler_path: Option<PathBuf>,
    direct_decoder_path: Option<PathBuf>,
    direct_feedback_path: Option<PathBuf>,
    rerooter_path: Option<PathBuf>,
    intact_path: Option<PathBuf>,
    typed_decoder_cache: OnceLock<Result<LoadedTypedDecoder, OpError>>,
    typed_comp_decoder_cache: OnceLock<Option<LoadedTypedDecoder>>,
    typed_encoder_cache: OnceLock<Option<TypedSpecEncoder>>,
    nl_bridge_cache: OnceLock<Option<PromptLatentBridge>>,
    resampler_cache: OnceLock<Option<LatentResampler>>,
    direct_decoder_cache: OnceLock<Option<DirectLatentWasmDecoder>>,
    sequence_adapters: Mutex<HashMap<PathBuf, (std::time::SystemTime, u64, SequenceAdapter)>>,
    direct_feedback_cache: OnceLock<Option<LatentFeedbackProjector>>,
    rerooter_cache: OnceLock<RootLtsRerooter>,
    intact_cache: OnceLock<Option<IntactJumpOperator>>,
    builtin_table_cache: OnceLock<LatentSymbolTable>,
}

impl ManifoldEngine {
    #[allow(clippy::needless_pass_by_value)]
    pub fn new(cfg: ManifoldConfig) -> Self {
        let typed_weights_path = resolve_model_file(
            cfg.weights_path.as_deref(),
            "MANIFOLD_TYPED_WEIGHTS",
            "models/typed_decoder_v2.safetensors",
        )
        .or_else(|| {
            resolve_model_file(
                None,
                "MANIFOLD_WEIGHTS",
                "models/typed_decoder_v2.safetensors",
            )
        });
        let typed_comp_weights_path = resolve_model_file(
            None,
            "MANIFOLD_TYPED_COMP_WEIGHTS",
            "models/typed_decoder_v3.safetensors",
        );
        let typed_encoder_path = resolve_model_file(
            cfg.encoder_path.as_deref(),
            "MANIFOLD_TYPED_ENCODER",
            "models/typed_spec_encoder_v1.safetensors",
        )
        .or_else(|| {
            resolve_model_file(
                None,
                "MANIFOLD_ENCODER",
                "models/typed_spec_encoder_v1.safetensors",
            )
        });
        let nl_bridge_path = resolve_model_file(
            None,
            "MANIFOLD_NL_BRIDGE",
            "models/nl_latent_bridge_v1.safetensors",
        );
        let resampler_path = resolve_model_file(
            None,
            "MANIFOLD_RESAMPLER",
            "models/latent_resampler_v1.safetensors",
        );
        let direct_decoder_path = resolve_model_file(
            None,
            "MANIFOLD_DIRECT_DECODER",
            "models/direct_latent_decoder_v1.safetensors",
        );
        let direct_feedback_path = resolve_model_file(
            None,
            "MANIFOLD_DIRECT_FEEDBACK",
            "models/direct_feedback_proj_v1.safetensors",
        );
        let rerooter_path = resolve_model_file(
            None,
            "MANIFOLD_REROOTER",
            "models/root_lts_rerooter_v1.json",
        );
        let intact_path =
            resolve_model_file(None, "MANIFOLD_INTACT", "models/intact_jump_v1.safetensors");
        Self {
            typed_weights_path,
            typed_comp_weights_path,
            typed_encoder_path,
            nl_bridge_path,
            resampler_path,
            direct_decoder_path,
            direct_feedback_path,
            rerooter_path,
            intact_path,
            typed_decoder_cache: OnceLock::new(),
            typed_comp_decoder_cache: OnceLock::new(),
            typed_encoder_cache: OnceLock::new(),
            nl_bridge_cache: OnceLock::new(),
            resampler_cache: OnceLock::new(),
            direct_decoder_cache: OnceLock::new(),
            sequence_adapters: Mutex::new(HashMap::new()),
            direct_feedback_cache: OnceLock::new(),
            rerooter_cache: OnceLock::new(),
            intact_cache: OnceLock::new(),
            builtin_table_cache: OnceLock::new(),
        }
    }

    /// Return truthful runtime provenance for the active `manifold` process.
    ///
    /// Configured filenames use basenames. Digests identify only checkpoints loaded by this process.
    pub fn runtime_provenance(&self) -> Value {
        let typed_file = self
            .typed_weights_path
            .as_deref()
            .and_then(Path::file_name)
            .and_then(|s| s.to_str());
        let typed_sha256 = self
            .typed_decoder_cache
            .get()
            .and_then(|r| r.as_ref().ok())
            .map(|loaded| &loaded.sha256);
        let typed_comp_file = self
            .typed_comp_weights_path
            .as_deref()
            .and_then(Path::file_name)
            .and_then(|s| s.to_str());
        let typed_comp_sha256 = self
            .typed_comp_decoder_cache
            .get()
            .and_then(Option::as_ref)
            .map(|loaded| &loaded.sha256);
        serde_json::json!({
            "backend": "rust_manifold_mcp",
            "binary_version": env!("CARGO_PKG_VERSION"),
            "llm_exec_head_loaded": false,
            "llm_exec_head_file": Value::Null,
            "llm_exec_head_revision": Value::Null,
            "llm_exec_head_sha256": Value::Null,
            "typed_weights_loaded": typed_sha256.is_some(),
            "typed_weights_file": typed_file,
            "typed_weights_sha256": typed_sha256,
            "typed_comp_weights_loaded": typed_comp_sha256.is_some(),
            "typed_comp_weights_file": typed_comp_file,
            "typed_comp_weights_sha256": typed_comp_sha256,
        })
    }

    /// Single shared dispatcher called by BOTH `manifold` CLI and MCP `tools/call`.
    #[allow(clippy::needless_pass_by_value)]
    pub fn execute(&self, tool_name: &str, args: Value) -> Result<OpOutcome, OpError> {
        let obj = args.as_object().ok_or_else(|| {
            OpError::new(
                format!("tool `{tool_name}` arguments must be a JSON object"),
                "Pass a JSON object matching the tool's inputSchema.",
            )
        })?;
        match tool_name {
            "manifold_synth" => self.op_synth(obj),
            "manifold_superopt" => Self::op_superopt(obj),
            "manifold_verify" => run::op_verify(obj),
            "manifold_decompile" => run::op_decompile(obj),
            "manifold_solve" => solve::execute(&args),
            "manifold_bits" => bits::execute(&args),
            "manifold_run" => run::op_run(obj),
            "manifold_link" => self.op_link(obj),
            "manifold_execute_array" => crate::models::execute_array(&args),
            "manifold_execute" => crate::models::execute(&args),
            "manifold_mask" => mask::op_mask(obj),
            other => Err(OpError::new(
                format!("unknown manifold tool `{other}`"),
                "Call tools/list (or `manifold tools`) for available tools: manifold_synth, manifold_superopt, manifold_verify, manifold_decompile, manifold_run, manifold_link, manifold_mask.",
            )),
        }
    }

    pub(crate) fn load_typed_decoder(&self) -> Result<&TypedLatentDecoder, OpError> {
        self.typed_decoder_cache
            .get_or_init(|| {
                let p = self.typed_weights_path.as_ref().ok_or_else(|| {
                    OpError::new(
                        "typed decoder checkpoint (`models/typed_decoder_v2.safetensors`) not found",
                        "Run `manifold models pull core` or set `MANIFOLD_TYPED_WEIGHTS=/path/to/typed_decoder_v2.safetensors`.",
                    )
                })?;
                LoadedTypedDecoder::from_file(p).map_err(|e| {
                    OpError::new(
                        format!("failed to load typed decoder weights `{}`: {e:#}", p.display()),
                        "Verify `MANIFOLD_TYPED_WEIGHTS` points to a valid Safetensors typed decoder.",
                    )
                })
            })
            .as_ref()
            .map(|loaded| &loaded.decoder)
            .map_err(Clone::clone)
    }

    pub(crate) fn load_typed_decoder_for(
        &self,
        compositional: bool,
    ) -> Result<&TypedLatentDecoder, OpError> {
        if compositional {
            let comp = self
                .typed_comp_decoder_cache
                .get_or_init(|| {
                    self.typed_comp_weights_path
                        .as_deref()
                        .and_then(|p| LoadedTypedDecoder::from_file(p).ok())
                })
                .as_ref();
            if let Some(loaded) = comp {
                return Ok(&loaded.decoder);
            }
        }
        self.load_typed_decoder()
    }

    pub(crate) fn load_typed_encoder(&self) -> Option<&TypedSpecEncoder> {
        self.typed_encoder_cache
            .get_or_init(|| {
                self.typed_encoder_path
                    .as_ref()
                    .and_then(|p| TypedSpecEncoder::from_file(p).ok())
            })
            .as_ref()
    }

    pub(crate) fn load_nl_bridge(&self) -> Option<&PromptLatentBridge> {
        self.nl_bridge_cache
            .get_or_init(|| {
                self.nl_bridge_path
                    .as_ref()
                    .and_then(|p| PromptLatentBridge::from_file(p).ok())
            })
            .as_ref()
    }

    pub(crate) fn load_resampler(&self) -> Option<&LatentResampler> {
        self.resampler_cache
            .get_or_init(|| {
                self.resampler_path
                    .as_ref()
                    .and_then(|p| LatentResampler::from_file(p).ok())
            })
            .as_ref()
    }

    pub(crate) fn load_direct_decoder(&self) -> Option<&DirectLatentWasmDecoder> {
        self.direct_decoder_cache
            .get_or_init(|| {
                self.direct_decoder_path
                    .as_ref()
                    .and_then(|p| DirectLatentWasmDecoder::from_file(p).ok())
            })
            .as_ref()
    }

    pub(crate) fn direct_decoder_default_path(&self) -> Option<&Path> {
        self.direct_decoder_path.as_deref()
    }

    /// Share a bounded cache across explicit sequence adapters. Never cache a failed parse.
    fn sequence_adapter(&self, path: &Path) -> Result<SequenceAdapter, OpError> {
        use vc_bridge::{SafeTensors, DIRECT_DECODER_ARCH, RESAMPLER_ARCH};
        let key = std::fs::canonicalize(path).unwrap_or_else(|_| path.to_owned());
        let stamp = key
            .metadata()
            .and_then(|m| Ok((m.modified()?, m.len())))
            .ok();
        if let (Some(stamp), Ok(cache)) = (stamp, self.sequence_adapters.lock()) {
            if let Some((modified, len, adapter)) = cache.get(&key) {
                if (*modified, *len) == stamp {
                    return Ok(adapter.clone());
                }
            }
        }
        let adapter = SafeTensors::from_file(&key)
            .and_then(|st| match st.metadata().get("arch").map(String::as_str) {
                Some(DIRECT_DECODER_ARCH) => Ok(SequenceAdapter::Direct(Arc::new(
                    DirectLatentWasmDecoder::from_safetensors(&st)?,
                ))),
                Some(RESAMPLER_ARCH) => Ok(SequenceAdapter::Resampler(Arc::new(
                    LatentResampler::from_safetensors(&st)?,
                ))),
                arch => anyhow::bail!("unsupported sequence adapter architecture {arch:?}"),
            })
            .map_err(|e| {
                OpError::new(
            format!("load sequence `adapter_weights` `{}` failed: {e:#}",path.display()),
            "Provide a direct_latent_decoder_v1 or latent_resampler_v1 Safetensors checkpoint.",
        )
            })?;
        if let (Some((modified, len)), Ok(mut cache)) = (stamp, self.sequence_adapters.lock()) {
            if cache.len() >= 8 && !cache.contains_key(&key) {
                if let Some(old) = cache.keys().next().cloned() {
                    cache.remove(&old);
                }
            }
            cache.insert(key, (modified, len, adapter.clone()));
        }
        Ok(adapter)
    }

    pub(crate) fn load_direct_feedback_proj(&self) -> Option<&LatentFeedbackProjector> {
        self.direct_feedback_cache
            .get_or_init(|| {
                self.direct_feedback_path
                    .as_ref()
                    .and_then(|p| LatentFeedbackProjector::from_file(p).ok())
            })
            .as_ref()
    }

    pub(crate) fn load_rerooter(&self) -> &RootLtsRerooter {
        self.rerooter_cache.get_or_init(|| {
            self.rerooter_path
                .as_ref()
                .and_then(|p| RootLtsRerooter::from_file(p).ok())
                .unwrap_or_else(RootLtsRerooter::wasm_structural_prior)
        })
    }

    pub(crate) fn load_intact_jump(&self) -> Option<&IntactJumpOperator> {
        self.intact_cache
            .get_or_init(|| {
                self.intact_path
                    .as_ref()
                    .and_then(|p| IntactJumpOperator::from_file(p).ok())
            })
            .as_ref()
    }

    pub(crate) fn cached_builtin_table(&self) -> Option<&LatentSymbolTable> {
        if self.builtin_table_cache.get().is_some() {
            return self.builtin_table_cache.get();
        }
        let mut table = LatentSymbolTable::new();
        if index_builtin_packs(&mut table, self.load_typed_encoder()).is_ok() {
            let _ = self.builtin_table_cache.set(table);
        }
        self.builtin_table_cache.get()
    }
}

#[cfg(test)]
mod provenance_tests {
    use super::*;

    #[test]
    fn initialization_is_lazy_and_reports_only_loaded_bytes() {
        let source =
            Path::new(env!("CARGO_MANIFEST_DIR")).join("../../models/typed_decoder_v2.safetensors");

        let make = |path: &Path| {
            ManifoldEngine::new(ManifoldConfig {
                weights_path: Some(path.to_owned()),
                ..Default::default()
            })
        };
        let bad = make(
            Path::new(env!("CARGO_MANIFEST_DIR"))
                .join("Cargo.toml")
                .as_path(),
        );
        assert!(bad.load_typed_decoder().is_err());
        assert_eq!(bad.runtime_provenance()["typed_weights_loaded"], false);
        let bytes = std::fs::read(&source).expect("weights");
        let mut live = make(&source);
        assert_eq!(live.runtime_provenance()["typed_weights_loaded"], false);
        live.load_typed_decoder().expect("load");
        live.typed_weights_path = None; // Loaded identity survives losing the path.
        let info = live.runtime_provenance();
        assert_eq!(info["typed_weights_loaded"], true);
        assert_eq!(info["typed_weights_sha256"], vc_verify::sha256_hex(&bytes));
    }
}
