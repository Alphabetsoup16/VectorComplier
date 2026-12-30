//! `manifold` CLI parser routing every subcommand directly through [`ManifoldEngine`].
//!
//! Zero business logic lives here — every command builds a JSON payload matching
//! [`crate::schema::tool_catalog`] and calls the exact same engine used by MCP.

use std::collections::BTreeMap;
use std::path::{Path, PathBuf};
use std::process::Command;

use anyhow::Result;
use clap::{Parser, Subcommand, ValueEnum};
use serde_json::{json, Map, Value};

use crate::latent_server::run_latent_server_stdio;
use crate::models::{self, ModelAction};
use crate::ops::{run_mask_server_stdio, ManifoldConfig, ManifoldEngine};
#[cfg(test)]
use crate::schema::tool_catalog;

#[derive(clap::Args, Clone, Copy, Default)]
pub struct Profile {
    /// Offer solve and only the explicitly enabled execution models.
    #[arg(long, conflicts_with = "bits_only")]
    pub compact: bool,
    /// Host attaches rows on every solve call via the vectorcompiler/input key in params._meta.
    #[arg(long, requires = "compact")]
    pub attached: bool,
    /// Include local neural prediction. Never downloads weights.
    #[arg(long, conflicts_with = "bits_only")]
    pub exec_4b: bool,
    /// Include offline calibrated Qwen3-14B array prediction. Never downloads weights.
    #[arg(long, conflicts_with = "bits_only")]
    pub exec_14b: bool,
    /// Offer only the literal postfix calculator.
    #[arg(long)]
    pub bits_only: bool,
}

#[derive(Parser)]
#[command(
    name = "manifold",
    about = "Manifold — VectorCompiler latent synthesis, e-graph optimizer, SMT prover, and Wasmtime MCP/CLI",
    after_help = "Agents: start with manifold doctor --json. Use solve for known integer operations, execute for model prediction, synth for examples, run for existing Wasm, verify for comparison. Use mcp --compact for a small tool menu.",
    version
)]
pub struct ManifoldCli {
    /// Path to Safetensors decoder checkpoint (auto-discovered if omitted).
    #[arg(long, global = true)]
    pub weights: Option<PathBuf>,
    /// Path to Safetensors `SpecEncoder` checkpoint (auto-discovered if omitted).
    #[arg(long, global = true)]
    pub encoder: Option<PathBuf>,
    /// Emit machine-readable JSON matching MCP `structuredContent`.
    #[arg(long, global = true)]
    pub json: bool,
    #[command(subcommand)]
    pub command: ManifoldCommand,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, ValueEnum)]
pub enum LaunchAgentArg {
    Claude,
    Codex,
    Hermes,
    Aider,
    Openai,
}

impl LaunchAgentArg {
    fn as_str(self) -> &'static str {
        match self {
            Self::Claude => "claude",
            Self::Codex => "codex",
            Self::Hermes => "hermes",
            Self::Aider => "aider",
            Self::Openai => "openai",
        }
    }
}

#[derive(Clone, Copy, Debug, ValueEnum)]
pub enum LangArg {
    Expr,
    Rust,
    Python,
    C,
}

impl LangArg {
    fn as_str(self) -> &'static str {
        match self {
            Self::Expr => "expr",
            Self::Rust => "rust",
            Self::Python => "python",
            Self::C => "c",
        }
    }
}

#[derive(Clone, Copy, Debug, ValueEnum)]
pub enum EffortArg {
    Fast,
    Balanced,
    Thorough,
}

impl EffortArg {
    fn as_str(self) -> &'static str {
        match self {
            Self::Fast => "fast",
            Self::Balanced => "balanced",
            Self::Thorough => "thorough",
        }
    }
}

#[derive(Clone, Copy, Debug, Default, ValueEnum)]
pub enum SolverArg {
    #[default]
    Auto,
    Z3,
    Bitwuzla,
    Fuzz,
}

impl SolverArg {
    fn as_str(self) -> &'static str {
        match self {
            Self::Auto => "auto",
            Self::Z3 => "z3",
            Self::Bitwuzla => "bitwuzla",
            Self::Fuzz => "fuzz",
        }
    }
}

#[derive(Clone, Copy, Debug, ValueEnum)]
pub enum LinkActionArg {
    #[value(name = "list-builtin", alias = "list_builtin")]
    ListBuiltin,
    Search,
    Index,
    Mine,
    Compose,
    #[value(name = "plan-module", alias = "plan_module")]
    PlanModule,
    #[value(name = "emit-wit", alias = "emit_wit")]
    EmitWit,
    #[value(name = "emit-component", alias = "emit_component")]
    EmitComponent,
    #[value(name = "run-component", alias = "run_component")]
    RunComponent,
    #[value(name = "emit-simd", alias = "emit_simd")]
    EmitSimd,
    #[value(name = "emit-gpu", alias = "emit_gpu")]
    EmitGpu,
}

impl LinkActionArg {
    fn as_str(self) -> &'static str {
        match self {
            Self::ListBuiltin => "list_builtin",
            Self::Search => "search",
            Self::Index => "index",
            Self::Mine => "mine",
            Self::Compose => "compose",
            Self::PlanModule => "plan_module",
            Self::EmitWit => "emit_wit",
            Self::EmitComponent => "emit_component",
            Self::RunComponent => "run_component",
            Self::EmitSimd => "emit_simd",
            Self::EmitGpu => "emit_gpu",
        }
    }
}

#[derive(Clone, Copy, Debug, Default, ValueEnum)]
pub enum MaskModeArg {
    #[default]
    #[value(name = "i32-core", alias = "i32_core")]
    I32Core,
    #[value(name = "typed-wasm", alias = "typed_wasm")]
    TypedWasm,
}

impl MaskModeArg {
    fn as_str(self) -> &'static str {
        match self {
            Self::I32Core => "i32_core",
            Self::TypedWasm => "typed_wasm",
        }
    }
}

#[derive(Subcommand)]
pub enum ManifoldCommand {
    /// Synthesize a verified Wasm kernel from I/O examples (scalar i32 or typed i64/f32/memory/loop).
    Synth {
        #[arg(long, allow_hyphen_values = true)]
        io: Option<String>,
        #[arg(long = "typed-cases-json", conflicts_with = "io")]
        typed_cases_json: Option<String>,
        #[arg(long = "param-types", value_delimiter = ',')]
        param_types: Vec<String>,
        #[arg(long = "result-type")]
        result_type: Option<String>,
        #[arg(long = "locals", value_delimiter = ',')]
        locals: Vec<String>,
        #[arg(long = "memory-pages")]
        memory_pages: Option<u32>,
        #[arg(long = "ref-ir")]
        ref_ir: Option<PathBuf>,
        #[arg(long = "candidate-ir")]
        candidate_ir: Option<PathBuf>,
        #[arg(long = "candidate-tokens")]
        candidate_tokens: Option<String>,
        #[arg(long, value_enum, default_value_t = SolverArg::Auto)]
        solver: SolverArg,
        #[arg(long = "link-builtin")]
        link_builtin: bool,
        #[arg(long = "link")]
        link_table: Option<PathBuf>,
        #[arg(long, value_enum)]
        decompile: Option<LangArg>,
        #[arg(short = 'o', long = "out")]
        output_vcir: Option<PathBuf>,
        #[arg(long = "wasm-out")]
        output_wasm: Option<PathBuf>,
        #[arg(long = "receipt-out")]
        receipt_out: Option<PathBuf>,
        #[arg(long = "signing-key-file")]
        signing_key_file: Option<PathBuf>,
        #[arg(long)]
        compact: bool,
        #[arg(long, value_enum)]
        effort: Option<EffortArg>,
        #[arg(long)]
        pop_size: Option<usize>,
        #[arg(long)]
        max_iters: Option<usize>,
        #[arg(long)]
        smc_particles: Option<usize>,
        #[arg(long, default_value_t = 0)]
        seed: u64,
        #[arg(long = "init-z", value_delimiter = ',')]
        init_z: Option<Vec<f32>>,
        #[arg(long)]
        sigma: Option<f32>,
        #[arg(long)]
        prompt: Option<String>,
        #[arg(long = "adapter-weights")]
        adapter_weights: Option<PathBuf>,
        #[arg(long = "wss-scale")]
        wss_scale: Option<f32>,
        #[arg(long = "root-lts-budget")]
        root_lts_budget: Option<usize>,
        #[arg(long = "intact-jump")]
        intact_jump: Option<bool>,
        #[arg(long = "budget-ms")]
        budget_ms: Option<u64>,
    },
    /// Formally prove bitvector equivalence (`QF_BV` / `QF_UFBV`) or verify a detached `.vcreceipt.json`.
    Verify {
        #[arg(long = "spec-ir")]
        spec_ir: Option<PathBuf>,
        #[arg(long = "cand-ir")]
        cand_ir: Option<PathBuf>,
        #[arg(long, value_enum, default_value_t = SolverArg::Auto)]
        solver: SolverArg,
        #[arg(long = "emit-smt2")]
        emit_smt2: bool,
        #[arg(long = "link-builtin")]
        link_builtin: bool,
        #[arg(long = "link")]
        link_table: Option<PathBuf>,
        #[arg(long = "receipt-out")]
        receipt_out: Option<PathBuf>,
        #[arg(long = "signing-key-file")]
        signing_key_file: Option<PathBuf>,
        #[arg(short = 'r', long = "receipt")]
        receipt_path: Option<PathBuf>,
        #[arg(short = 'w', long = "wasm")]
        wasm_path: Option<PathBuf>,
        #[arg(long = "key-file")]
        key_file: Option<PathBuf>,
        #[arg(long = "public-key")]
        public_key: Option<String>,
        #[arg(long = "ir")]
        ir_path: Option<PathBuf>,
        #[arg(long = "contracts-json")]
        contracts_json: Option<String>,
        /// Check contracts without issuing or signing a certificate.
        #[arg(long, requires = "contracts_json", conflicts_with_all = [
            "cert_out", "cert_path", "signing_key", "signing_key_file", "receipt_path", "receipt_out"
        ])]
        proof_only: bool,
        #[arg(long = "cert-out")]
        cert_out: Option<PathBuf>,
        #[arg(long = "cert")]
        cert_path: Option<PathBuf>,
        #[arg(long = "component")]
        component_path: Option<PathBuf>,
        #[arg(long = "signing-key")]
        signing_key: Option<String>,
    },
    /// Lazily lift `.wasm` or load Program IR v2 and decompile into infix expressions, Rust, Python, or C99.
    Decompile {
        #[arg(short = 'i', long = "ir", conflicts_with = "wasm_path")]
        ir_path: Option<PathBuf>,
        #[arg(long = "wasm", conflicts_with = "ir_path")]
        wasm_path: Option<PathBuf>,
        #[arg(short = 'e', long)]
        export: Option<String>,
        #[arg(long, value_enum, default_value_t = LangArg::Rust)]
        lang: LangArg,
        #[arg(long, default_value_t = true, action = clap::ArgAction::Set)]
        optimize: bool,
    },
    /// Execute Program IR v2 or compiled `.wasm` in fuel-metered Wasmtime sandbox.
    Run {
        #[arg(long = "ir", conflicts_with = "wasm", conflicts_with = "ir_tokens")]
        ir_path: Option<PathBuf>,
        #[arg(
            short = 'i',
            long = "wasm",
            conflicts_with = "ir_path",
            conflicts_with = "ir_tokens"
        )]
        wasm: Option<PathBuf>,
        #[arg(
            long = "ir-tokens",
            conflicts_with = "ir_path",
            conflicts_with = "wasm"
        )]
        ir_tokens: Option<String>,
        #[arg(long = "num-params")]
        num_params: Option<usize>,
        /// Override the IR export. Raw Wasm defaults to "run".
        #[arg(short = 'e', long)]
        export: Option<String>,
        #[arg(short = 'a', long, value_delimiter = ',', allow_hyphen_values = true)]
        args: Vec<i32>,
        #[arg(short = 'f', long, default_value_t = 50_000)]
        fuel: u64,
        #[arg(long)]
        wall_ms: Option<u64>,
        #[arg(long)]
        expect: Option<i32>,
        #[arg(long = "link-builtin")]
        link_builtin: bool,
        #[arg(long = "link")]
        link_table: Option<PathBuf>,
        #[arg(long)]
        trace: bool,
        #[arg(long = "predict-trace-json")]
        predict_trace_json: Option<String>,
        #[arg(long = "memory-hex")]
        memory_hex: Option<String>,
        #[arg(long = "read-memory-offset")]
        read_memory_offset: Option<String>,
        #[arg(long = "cases-json", conflicts_with = "args")]
        cases_json: Option<String>,
    },
    /// Latent Dynamic Linking: list built-in capabilities, search in R^256, index `.wasm`/`.wit`, or mine subroutines.
    Link {
        #[arg(value_enum)]
        action: LinkActionArg,
        #[arg(long)]
        query: Option<String>,
        #[arg(long, allow_hyphen_values = true)]
        io: Option<String>,
        #[arg(long = "table")]
        table_path: Option<PathBuf>,
        #[arg(short = 'o', long = "out")]
        out_path: Option<PathBuf>,
        #[arg(long)]
        builtin: bool,
        #[arg(long = "wasm")]
        wasms: Vec<String>,
        #[arg(long = "wit")]
        wits: Vec<PathBuf>,
        #[arg(long = "ir")]
        ir_paths: Vec<PathBuf>,
        #[arg(long = "out-wasm-dir")]
        out_wasm_dir: Option<PathBuf>,
        #[arg(long = "min-freq", default_value_t = 2)]
        min_freq: usize,
        #[arg(long = "max-extracts", default_value_t = 5)]
        max_extracts: usize,
        #[arg(long = "dag")]
        dag_path: Option<PathBuf>,
        #[arg(long = "plan")]
        plan_path: Option<PathBuf>,
        #[arg(long, value_enum, default_value_t = SolverArg::Auto)]
        solver: SolverArg,
        #[arg(long = "output-vcir")]
        output_vcir: Option<PathBuf>,
        #[arg(long = "output-wasm")]
        output_wasm: Option<PathBuf>,
        #[arg(long = "output-component")]
        output_component: Option<PathBuf>,
        #[arg(long = "verify-component")]
        verify_component: bool,
        #[arg(long = "host-lang")]
        host_lang: Option<String>,
        #[arg(long = "component")]
        component_path: Option<PathBuf>,
        #[arg(long = "export")]
        export: Option<String>,
        #[arg(long = "component-args-json")]
        component_args_json: Option<String>,
        #[arg(long = "gpu-target")]
        gpu_target: Option<String>,
        #[arg(long = "output-shader")]
        output_shader: Option<PathBuf>,
        #[arg(long = "receipt-out")]
        receipt_out: Option<PathBuf>,
        #[arg(long = "signing-key-file")]
        signing_key_file: Option<PathBuf>,
        #[arg(long)]
        compact: bool,
        #[arg(long, default_value_t = 50_000)]
        fuel: u64,
        #[arg(long = "top", default_value_t = 5)]
        top_k: usize,
        #[arg(long)]
        complementary: bool,
    },
    /// Lift a `.wasm` binary or load Program IR, superoptimize via `egg`, compare fuel/size, and prove Z3 equivalence.
    Superopt {
        #[arg(
            long = "wasm",
            conflicts_with = "ir_path",
            conflicts_with = "ir_tokens"
        )]
        wasm_path: Option<PathBuf>,
        #[arg(
            short = 'i',
            long = "ir",
            conflicts_with = "wasm_path",
            conflicts_with = "ir_tokens"
        )]
        ir_path: Option<PathBuf>,
        #[arg(
            long = "ir-tokens",
            conflicts_with = "wasm_path",
            conflicts_with = "ir_path"
        )]
        ir_tokens: Option<String>,
        #[arg(long = "num-params")]
        num_params: Option<usize>,
        #[arg(short = 'e', long)]
        export: Option<String>,
        #[arg(long = "all-exports")]
        all_exports: bool,
        #[arg(long = "exports", value_delimiter = ',')]
        exports: Vec<String>,
        #[arg(long = "out-dir")]
        out_dir: Option<PathBuf>,
        #[arg(long)]
        receipts: bool,
        #[arg(short = 'a', long, value_delimiter = ',', allow_hyphen_values = true)]
        args: Vec<i32>,
        #[arg(short = 'f', long, default_value_t = 50_000)]
        fuel: u64,
        #[arg(long, default_value_t = true, action = clap::ArgAction::Set)]
        prove: bool,
        #[arg(long)]
        token_vocab: bool,
        #[arg(long, value_enum)]
        decompile: Option<LangArg>,
        #[arg(long, value_enum, default_value_t = SolverArg::Auto)]
        solver: SolverArg,
        #[arg(long = "link-builtin")]
        link_builtin: bool,
        #[arg(long = "link")]
        link_table: Option<PathBuf>,
        #[arg(long = "output-vcir")]
        output_vcir: Option<PathBuf>,
        #[arg(long = "output-wasm")]
        output_wasm: Option<PathBuf>,
        #[arg(long = "receipt-out")]
        receipt_out: Option<PathBuf>,
        #[arg(long = "signing-key-file")]
        signing_key_file: Option<PathBuf>,
        #[arg(long)]
        compact: bool,
        #[arg(long = "verify-probes", alias = "freeze-firewall")]
        verify_probes: Option<bool>,
    },
    /// Query constrained next-token logit masks over `vc-ir` (`i32_core` or `typed_wasm`).
    Mask {
        #[arg(long, value_enum, default_value_t = MaskModeArg::I32Core)]
        mode: MaskModeArg,
        #[arg(long = "num-params", default_value_t = 2)]
        num_params: usize,
        #[arg(long = "num-locals", default_value_t = 0)]
        num_locals: usize,
        #[arg(long = "allow-memory")]
        allow_memory: bool,
        #[arg(long = "allow-arena")]
        allow_arena: bool,
        #[arg(long = "memory-pages")]
        memory_pages: Option<u32>,
        #[arg(long = "max-body-tokens", default_value_t = 16)]
        max_body_tokens: usize,
        #[arg(long = "max-control-depth", default_value_t = 2)]
        max_control_depth: usize,
        #[arg(long = "helpers-json")]
        helpers_json: Option<String>,
        #[arg(long = "prefix", value_delimiter = ',')]
        prefix_tokens: Vec<usize>,
        #[arg(long, default_value_t = true, action = clap::ArgAction::Set)]
        decode: bool,
    },
    /// Run a persistent NDJSON constrained logit-mask oracle over stdio (`stdin` -> `stdout`).
    MaskServer,
    /// Run the persistent binary tensor server (`latent_bin_v1`) over stdio (`stdin` -> `stdout`).
    LatentServer,
    /// Run the Model Context Protocol (MCP) stdio JSON-RPC 2.0 server (`stdin` -> `stdout`).
    Mcp(Profile),
    /// Discover tools. Use --brief to list names or --name for one schema.
    Tools {
        #[command(flatten)]
        profile: Profile,
        #[arg(long, conflicts_with = "name")]
        brief: bool,
        #[arg(long)]
        name: Option<String>,
    },
    /// Inspect local dependencies and model status without downloading weights.
    Doctor,
    /// Run a signed integer calculation or batch without a model.
    #[command(after_help = crate::ops::solve::HELP)]
    Solve {
        /// Exact expression, supported phrase or postfix program.
        #[arg(allow_hyphen_values = true)]
        prompt: String,
        /// JSON operands or up to 64 equal-width rows of 1–4 integers. Use - to read JSON from stdin (16 KiB max).
        #[arg(long, default_value = "[]")]
        input: String,
    },
    /// Run one postfix calculation in Wasmtime. No weights required.
    #[command(after_help = crate::ops::bits::GUIDE)]
    Bits {
        /// Space-separated postfix program, up to 64 tokens and 512 bytes.
        #[arg(allow_hyphen_values = true)]
        program: String,
    },
    /// Manage optional local weights. Use models --help for setup and updates.
    #[command(
        after_help = "On Apple silicon, install vectorcompiler[mlx] matching manifold --version in a virtual environment.
Set MANIFOLD_PYTHON to its absolute Python path for CLI and MCP.
For scalar prediction: manifold models pull exec-4b (~2.35 GB). Use check before update.
For arrays: install matching vectorcompiler[torch], then manifold models pull exec-14b (~30 GB).
Use models status exec-14b or models unload exec-14b. Shared Hugging Face files are retained.
For example-based synth outside the repo, use manifold models pull core."
    )]
    Models {
        #[command(subcommand)]
        action: ModelAction,
    },
    /// Predict and run a scalar function (exec-4b) or an array kernel (exec-14b).
    #[command(
        after_help = r#"Example: manifold execute "Return x + y." --input '[20,22]' --cases '[{"args":[2,3],"expect_i32":5}]' --json
Array example: manifold execute --model exec-14b "Count i32 values strictly greater than s0. Return a wrapping i32." --s0 8 --input '[6,12,18,20]' --cases '[{"input":[8,9],"s0":8,"expect":1}]' --json
Use models pull exec-14b first. Up to 256 elements. An abstention returns no result.
For exec-4b name operands explicitly. Input lists scalar arguments.
For XOR or set-bit counts, use "x XOR y" --input '[5,3]' or "popcount(x)" --input '[-1]'.
These exact prompts check results and add examples if omitted. Otherwise supply distinct
examples excluding the requested input. Switch methods on rejection. Passing examples is not a proof.
Scalar mode requires models pull exec-4b. Offline, no symbolic fallback."#
    )]
    Execute {
        /// Choose the local execution model. No implicit fallback.
        #[arg(long,default_value="exec-4b",value_parser=["exec-4b","exec-14b"])]
        model: String,
        /// Reject a different predicted array type before execution (exec-14b).
        #[arg(long,value_parser=["i32","u8","f32"])]
        elem_type: Option<String>,
        /// Optional numeric scalar parameter for exec-14b.
        #[arg(long, allow_negative_numbers = true)]
        s0: Option<serde_json::Number>,
        /// Describe the computation and element type.
        prompt: String,
        /// JSON array of scalar arguments (4B) or one typed input array (14B).
        #[arg(long)]
        input: String,
        /// Up to 32 test cases evaluated after prediction. Any mismatch rejects the answer.
        #[arg(long, default_value = "[]")]
        cases: String,
    },
    /// Launch an external AI coding agent wired to a local `VectorCompiler` HTTP server (CLI-only).
    Launch {
        /// Agent CLI preset (`claude`, `codex`, `hermes`, `aider`, `openai`).
        #[arg(value_enum)]
        agent: LaunchAgentArg,
        /// Existing `VectorCompiler` server URL (`http://127.0.0.1:8787`).
        #[arg(long, conflicts_with = "model_dir")]
        url: Option<String>,
        /// Local 4-bit MLX Qwen model directory (delegates server lifecycle to Python SDK).
        #[arg(long = "model-dir", conflicts_with = "url")]
        model_dir: Option<PathBuf>,
        /// Server bind host when serving or constructing the default URL.
        #[arg(long, default_value = "127.0.0.1")]
        host: String,
        /// Server bind port when serving or constructing the default URL.
        #[arg(long, default_value_t = 8787)]
        port: u16,
        /// Auto-fetch missing release model checkpoints when serving via `--model-dir`.
        #[arg(long = "auto-download")]
        auto_download: bool,
        /// Server routing strategy (`auto`, `latent_only`, `hybrid`).
        #[arg(long = "route-mode", default_value = "auto")]
        route_mode: String,
        /// Upstream OpenAI/Anthropic base URL when serving in hybrid mode.
        #[arg(long = "upstream-url")]
        upstream_url: Option<String>,
        /// Optional upstream API key forwarded when serving in hybrid mode.
        #[arg(long = "upstream-api-key")]
        upstream_api_key: Option<String>,
        /// Optional upstream model override when forwarding.
        #[arg(long = "upstream-model")]
        upstream_model: Option<String>,
        /// Print resolved environment exports and command without executing.
        #[arg(long = "dry-run")]
        dry_run: bool,
        /// Trailing arguments forwarded to the agent executable.
        #[arg(trailing_var_arg = true, allow_hyphen_values = true)]
        agent_args: Vec<String>,
    },
}

#[derive(Debug, PartialEq, Eq)]
struct LaunchPlan {
    agent: &'static str,
    url: String,
    env: BTreeMap<String, String>,
    command: Vec<String>,
}

fn normalize_launch_url(url: &str) -> String {
    let trimmed = url.trim().trim_end_matches('/');
    trimmed
        .strip_suffix("/v1")
        .unwrap_or(trimmed)
        .trim_end_matches('/')
        .to_string()
}

fn shell_quote(val: &str) -> String {
    if val
        .bytes()
        .all(|b| b.is_ascii_alphanumeric() || matches!(b, b'/' | b':' | b'.' | b'-' | b'_' | b'='))
    {
        return val.to_string();
    }
    format!("'{}'", val.replace('\'', "'\"'\"'"))
}

fn build_launch_plan(agent: LaunchAgentArg, base_url: &str, agent_args: &[String]) -> LaunchPlan {
    const MODEL_ID: &str = "vectorcompiler/local-latent";
    const API_KEY: &str = "vc-local";

    let root = normalize_launch_url(base_url);
    let openai_base = format!("{root}/v1");

    let mut env = BTreeMap::new();
    env.insert("VECTORCOMPILER_URL".to_string(), root.clone());
    env.insert("VECTORCOMPILER_MODEL".to_string(), MODEL_ID.to_string());

    let default_bin: Option<&str> = match agent {
        LaunchAgentArg::Claude => {
            env.insert("ANTHROPIC_BASE_URL".to_string(), root.clone());
            env.insert("ANTHROPIC_API_KEY".to_string(), API_KEY.to_string());
            env.insert("ANTHROPIC_AUTH_TOKEN".to_string(), API_KEY.to_string());
            env.insert("ANTHROPIC_MODEL".to_string(), MODEL_ID.to_string());
            Some("claude")
        }
        LaunchAgentArg::Codex => {
            env.insert("OPENAI_BASE_URL".to_string(), openai_base);
            env.insert("OPENAI_API_KEY".to_string(), API_KEY.to_string());
            env.insert("OPENAI_MODEL".to_string(), MODEL_ID.to_string());
            Some("codex")
        }
        LaunchAgentArg::Hermes => {
            env.insert("OPENAI_BASE_URL".to_string(), openai_base);
            env.insert("OPENAI_API_KEY".to_string(), API_KEY.to_string());
            env.insert("OPENAI_MODEL".to_string(), MODEL_ID.to_string());
            env.insert("HERMES_MODEL".to_string(), MODEL_ID.to_string());
            Some("hermes")
        }
        LaunchAgentArg::Aider => {
            env.insert("OPENAI_API_BASE".to_string(), openai_base.clone());
            env.insert("OPENAI_BASE_URL".to_string(), openai_base);
            env.insert("OPENAI_API_KEY".to_string(), API_KEY.to_string());
            env.insert("OPENAI_MODEL".to_string(), MODEL_ID.to_string());
            env.insert("AIDER_MODEL".to_string(), format!("openai/{MODEL_ID}"));
            Some("aider")
        }
        LaunchAgentArg::Openai => {
            env.insert("OPENAI_BASE_URL".to_string(), openai_base);
            env.insert("OPENAI_API_KEY".to_string(), API_KEY.to_string());
            env.insert("OPENAI_MODEL".to_string(), MODEL_ID.to_string());
            None
        }
    };

    let extra = if agent_args.first().map(String::as_str) == Some("--") {
        &agent_args[1..]
    } else {
        agent_args
    };
    let mut command = Vec::with_capacity(extra.len() + 1);
    if let Some(bin) = default_bin {
        command.push(bin.to_string());
    }
    command.extend(extra.iter().cloned());

    LaunchPlan {
        agent: agent.as_str(),
        url: root,
        env,
        command,
    }
}

#[allow(clippy::too_many_arguments)]
fn run_launch_command(
    agent: LaunchAgentArg,
    url: Option<String>,
    model_dir: Option<&Path>,
    host: &str,
    port: u16,
    auto_download: bool,
    route_mode: &str,
    upstream_url: Option<&str>,
    upstream_api_key: Option<&str>,
    upstream_model: Option<&str>,
    dry_run: bool,
    agent_args: &[String],
    json_out: bool,
) -> Result<()> {
    let base_url = url.unwrap_or_else(|| format!("http://{host}:{port}"));
    let plan = build_launch_plan(agent, &base_url, agent_args);

    if dry_run {
        if json_out {
            println!(
                "{}",
                serde_json::to_string_pretty(&json!({
                    "ok": true,
                    "dry_run": true,
                    "agent": plan.agent,
                    "url": plan.url,
                    "env": plan.env,
                    "command": plan.command,
                }))?
            );
        } else {
            println!("# Agent preset: {} -> {}", plan.agent, plan.url);
            for (k, v) in &plan.env {
                println!("export {k}={}", shell_quote(v));
            }
            if plan.command.is_empty() {
                println!(
                    "# No command specified; pass a command after `--` (e.g. -- python my_agent.py)"
                );
            } else {
                let rendered: Vec<String> = plan.command.iter().map(|a| shell_quote(a)).collect();
                println!("{}", rendered.join(" "));
            }
        }
        return Ok(());
    }

    if let Some(dir) = model_dir {
        let python_bin =
            std::env::var("VECTORCOMPILER_PYTHON").unwrap_or_else(|_| "python3".to_string());
        let mut cmd = Command::new(&python_bin);
        cmd.args([
            "-m",
            "vectorcompiler.launch",
            agent.as_str(),
            "--model-dir",
            &path_str(dir),
            "--host",
            host,
            "--port",
            &port.to_string(),
            "--route-mode",
            route_mode,
        ]);
        if let Some(up) = upstream_url {
            cmd.args(["--upstream-url", up]);
        }
        if let Some(key) = upstream_api_key {
            cmd.args(["--upstream-api-key", key]);
        }
        if let Some(um) = upstream_model {
            cmd.args(["--upstream-model", um]);
        }
        if auto_download {
            cmd.arg("--auto-download");
        }
        if !agent_args.is_empty() {
            cmd.arg("--");
            cmd.args(agent_args);
        }
        let status = cmd.status().map_err(|e| {
            anyhow::anyhow!("failed to launch `{python_bin} -m vectorcompiler.launch`: {e}")
        })?;
        if !status.success() {
            anyhow::bail!("vectorcompiler.launch exited with status {status}");
        }
        return Ok(());
    }

    let Some((prog, rest)) = plan.command.split_first() else {
        anyhow::bail!(
            "no command specified for `manifold launch {}`; pass a command after `--` or use `--dry-run`",
            plan.agent
        );
    };
    let status = Command::new(prog)
        .args(rest)
        .envs(&plan.env)
        .status()
        .map_err(|e| {
            anyhow::anyhow!(
                "failed to spawn agent `{prog}` ({e}); run with `--dry-run` to inspect exports"
            )
        })?;
    if !status.success() {
        anyhow::bail!("agent `{prog}` exited with status {status}");
    }
    Ok(())
}

fn path_str(p: &Path) -> String {
    p.to_string_lossy().to_string()
}

pub fn run_cli_with(cli: ManifoldCli) -> Result<()> {
    let cfg = ManifoldConfig {
        weights_path: cli.weights,
        encoder_path: cli.encoder,
    };

    match cli.command {
        ManifoldCommand::Mcp(profile) => return crate::mcp::serve(cfg, profile),
        ManifoldCommand::Doctor => {
            println!("{}", serde_json::to_string_pretty(&models::doctor())?);
            return Ok(());
        }
        ManifoldCommand::Models { action } => {
            let result = models::call(action.name(), &json!({}))?;
            println!("{}", serde_json::to_string_pretty(&result)?);
            return Ok(());
        }
        ManifoldCommand::MaskServer => return run_mask_server_stdio(),
        ManifoldCommand::LatentServer => return run_latent_server_stdio(cfg),
        ManifoldCommand::Launch {
            agent,
            url,
            model_dir,
            host,
            port,
            auto_download,
            route_mode,
            upstream_url,
            upstream_api_key,
            upstream_model,
            dry_run,
            agent_args,
        } => {
            return run_launch_command(
                agent,
                url,
                model_dir.as_deref(),
                &host,
                port,
                auto_download,
                &route_mode,
                upstream_url.as_deref(),
                upstream_api_key.as_deref(),
                upstream_model.as_deref(),
                dry_run,
                &agent_args,
                cli.json,
            );
        }
        ManifoldCommand::Tools {
            profile,
            brief,
            name,
        } => {
            let mut catalog = models::catalog(profile);
            if let Some(key) = name {
                catalog.retain(|t| t.name == key || t.cli_subcommand == key);
                anyhow::ensure!(!catalog.is_empty(),"Unknown tool in this profile. Try tools --compact with --exec-4b or --exec-14b, or tools --bits-only.");
            }
            if brief {
                let names: Vec<_> = catalog.iter().map(|t| t.name).collect();
                println!(
                    "{}",
                    if cli.json {
                        serde_json::to_string(&names)?
                    } else {
                        names.join("\n")
                    }
                );
                return Ok(());
            }
            if cli.json {
                println!("{}", serde_json::to_string_pretty(&catalog)?);
            } else {
                for t in &catalog {
                    println!(
                        "{}  (cli: manifold {}) — {}",
                        t.name, t.cli_subcommand, t.title
                    );
                }
            }
            return Ok(());
        }
        cmd => {
            let (tool_name, payload) = command_to_tool_call(cmd)?;
            let engine = ManifoldEngine::new(cfg);
            let outcome = engine.execute(tool_name, payload)?;
            if cli.json {
                println!("{}", serde_json::to_string_pretty(&outcome.structured)?);
            } else {
                println!("{}", outcome.summary);
            }
        }
    }
    Ok(())
}

fn command_to_tool_call(cmd: ManifoldCommand) -> Result<(&'static str, Value)> {
    let mut m = Map::new();
    let res = match cmd {
        ManifoldCommand::Synth {
            io,
            typed_cases_json,
            param_types,
            result_type,
            locals,
            memory_pages,
            ref_ir,
            candidate_ir,
            candidate_tokens,
            solver,
            link_builtin,
            link_table,
            decompile,
            output_vcir,
            output_wasm,
            receipt_out,
            signing_key_file,
            compact,
            effort,
            pop_size,
            max_iters,
            smc_particles,
            seed,
            init_z,
            sigma,
            prompt,
            adapter_weights,
            wss_scale,
            root_lts_budget,
            intact_jump,
            budget_ms,
        } => {
            if let Some(io_s) = io {
                m.insert("io".into(), Value::String(io_s));
            }
            if let Some(raw_tc) = typed_cases_json {
                let parsed: Value = serde_json::from_str(&raw_tc)
                    .map_err(|e| anyhow::anyhow!("invalid `--typed-cases-json`: {e}"))?;
                m.insert("typed_cases".into(), parsed);
            }
            if !param_types.is_empty() {
                m.insert("param_types".into(), json!(param_types));
            }
            if let Some(rt) = result_type {
                m.insert("result_type".into(), Value::String(rt));
            }
            if !locals.is_empty() {
                m.insert("locals".into(), json!(locals));
            }
            if let Some(mp) = memory_pages {
                m.insert("memory_pages".into(), json!(mp));
            }
            if let Some(p) = ref_ir {
                m.insert("ref_ir_path".into(), Value::String(path_str(&p)));
            }
            if let Some(p) = candidate_ir {
                let raw = std::fs::read_to_string(&p)
                    .map_err(|e| anyhow::anyhow!("read candidate IR `{}`: {e}", p.display()))?;
                let parsed: Value = serde_json::from_str(&raw)
                    .map_err(|e| anyhow::anyhow!("parse candidate IR `{}`: {e}", p.display()))?;
                m.insert("candidate_ir".into(), parsed);
            }
            if let Some(toks) = candidate_tokens {
                m.insert("candidate_tokens".into(), Value::String(toks));
            }
            m.insert("solver".into(), Value::String(solver.as_str().into()));
            m.insert("link_builtin".into(), Value::Bool(link_builtin));
            if let Some(p) = link_table {
                m.insert("link_table".into(), Value::String(path_str(&p)));
            }
            if let Some(l) = decompile {
                m.insert("decompile".into(), Value::String(l.as_str().into()));
            }
            if let Some(p) = output_vcir {
                m.insert("output_vcir".into(), Value::String(path_str(&p)));
            }
            if let Some(p) = output_wasm {
                m.insert("output_wasm".into(), Value::String(path_str(&p)));
            }
            if let Some(p) = receipt_out {
                m.insert("receipt_out".into(), Value::String(path_str(&p)));
            }
            if let Some(p) = signing_key_file {
                m.insert("signing_key_file".into(), Value::String(path_str(&p)));
            }
            if compact {
                m.insert("compact".into(), Value::Bool(true));
            }
            if let Some(e) = effort {
                m.insert("effort".into(), Value::String(e.as_str().into()));
            }
            if let Some(ps) = pop_size {
                m.insert("pop_size".into(), json!(ps));
            }
            if let Some(mi) = max_iters {
                m.insert("max_iters".into(), json!(mi));
            }
            if let Some(sp) = smc_particles {
                m.insert("smc_particles".into(), json!(sp));
            }
            m.insert("seed".into(), json!(seed));
            if let Some(z) = init_z {
                m.insert("init_z".into(), json!(z));
            }
            if let Some(s) = sigma {
                m.insert("sigma".into(), json!(s));
            }
            if let Some(p) = prompt {
                m.insert("prompt".into(), Value::String(p));
            }
            if let Some(aw) = adapter_weights {
                m.insert("adapter_weights".into(), Value::String(path_str(&aw)));
            }
            if let Some(ws) = wss_scale {
                m.insert("wss_scale".into(), json!(ws));
            }
            if let Some(rb) = root_lts_budget {
                m.insert("root_lts_budget".into(), json!(rb));
            }
            if let Some(ij) = intact_jump {
                m.insert("intact_jump".into(), json!(ij));
            }
            if let Some(bm) = budget_ms {
                m.insert("budget_ms".into(), json!(bm));
            }
            ("manifold_synth", Value::Object(m))
        }
        ManifoldCommand::Verify {
            spec_ir,
            cand_ir,
            solver,
            emit_smt2,
            link_builtin,
            link_table,
            receipt_out,
            signing_key_file,
            receipt_path,
            wasm_path,
            key_file,
            public_key,
            ir_path,
            contracts_json,
            proof_only,
            cert_out,
            cert_path,
            component_path,
            signing_key,
        } => {
            if let Some(cp) = cert_path {
                m.insert("cert_path".into(), Value::String(path_str(&cp)));
                if let Some(wp) = wasm_path {
                    m.insert("wasm_path".into(), Value::String(path_str(&wp)));
                }
                if let Some(comp) = component_path {
                    m.insert("component_path".into(), Value::String(path_str(&comp)));
                }
                if let Some(ip) = ir_path {
                    m.insert("ir_path".into(), Value::String(path_str(&ip)));
                }
                if let Some(kf) = key_file {
                    m.insert("key_file".into(), Value::String(path_str(&kf)));
                }
                if let Some(pk) = public_key {
                    m.insert("public_key".into(), Value::String(pk));
                }
            } else if contracts_json.is_some() || cert_out.is_some() {
                if let Some(ip) = ir_path {
                    m.insert("ir_path".into(), Value::String(path_str(&ip)));
                }
                if proof_only {
                    m.insert("proof_only".into(), Value::Bool(true));
                }
                if let Some(raw_c) = contracts_json {
                    let parsed: Value = serde_json::from_str(&raw_c)
                        .map_err(|e| anyhow::anyhow!("invalid `--contracts-json`: {e}"))?;
                    m.insert("contracts".into(), parsed);
                }
                if let Some(co) = cert_out {
                    m.insert("cert_out".into(), Value::String(path_str(&co)));
                }
                if let Some(comp) = component_path {
                    m.insert("component_path".into(), Value::String(path_str(&comp)));
                }
                if let Some(wp) = wasm_path {
                    m.insert("wasm_path".into(), Value::String(path_str(&wp)));
                }
                if let Some(sk) = signing_key {
                    m.insert("signing_key".into(), Value::String(sk));
                }
                if let Some(skf) = signing_key_file {
                    m.insert("signing_key_file".into(), Value::String(path_str(&skf)));
                }
                m.insert("solver".into(), Value::String(solver.as_str().into()));
            } else if let Some(rp) = receipt_path {
                m.insert("receipt_path".into(), Value::String(path_str(&rp)));
                if let Some(wp) = wasm_path {
                    m.insert("wasm_path".into(), Value::String(path_str(&wp)));
                }
                if let Some(kf) = key_file {
                    m.insert("key_file".into(), Value::String(path_str(&kf)));
                }
                if let Some(pk) = public_key {
                    m.insert("public_key".into(), Value::String(pk));
                }
            } else {
                if let Some(p) = spec_ir {
                    m.insert("spec_ir_path".into(), Value::String(path_str(&p)));
                }
                if let Some(p) = cand_ir {
                    m.insert("cand_ir_path".into(), Value::String(path_str(&p)));
                }
                m.insert("solver".into(), Value::String(solver.as_str().into()));
                m.insert("emit_smt2".into(), Value::Bool(emit_smt2));
                m.insert("link_builtin".into(), Value::Bool(link_builtin));
                if let Some(p) = link_table {
                    m.insert("link_table".into(), Value::String(path_str(&p)));
                }
                if let Some(p) = receipt_out {
                    m.insert("receipt_out".into(), Value::String(path_str(&p)));
                }
                if let Some(p) = signing_key_file {
                    m.insert("signing_key_file".into(), Value::String(path_str(&p)));
                }
            }
            ("manifold_verify", Value::Object(m))
        }
        ManifoldCommand::Decompile {
            ir_path,
            wasm_path,
            export,
            lang,
            optimize,
        } => {
            if let Some(p) = ir_path {
                m.insert("ir_path".into(), Value::String(path_str(&p)));
            }
            if let Some(p) = wasm_path {
                m.insert("wasm_path".into(), Value::String(path_str(&p)));
            }
            if let Some(e) = export {
                m.insert("export".into(), Value::String(e));
            }
            m.insert("lang".into(), Value::String(lang.as_str().into()));
            m.insert("optimize".into(), Value::Bool(optimize));
            ("manifold_decompile", Value::Object(m))
        }
        ManifoldCommand::Run {
            ir_path,
            wasm,
            ir_tokens,
            num_params,
            export,
            args,
            fuel,
            wall_ms,
            expect,
            link_builtin,
            link_table,
            trace,
            predict_trace_json,
            memory_hex,
            read_memory_offset,
            cases_json,
        } => {
            if let Some(p) = ir_path {
                m.insert("ir_path".into(), Value::String(path_str(&p)));
            }
            if let Some(p) = wasm {
                m.insert("wasm_path".into(), Value::String(path_str(&p)));
            }
            if let Some(toks) = ir_tokens {
                m.insert("ir_tokens".into(), Value::String(toks));
            }
            if let Some(np) = num_params {
                m.insert("num_params".into(), json!(np));
            }
            if let Some(export) = export {
                m.insert("export".into(), Value::String(export));
            }
            if let Some(raw_cases) = cases_json {
                let parsed: Value = serde_json::from_str(&raw_cases)
                    .map_err(|e| anyhow::anyhow!("invalid `--cases-json`: {e}"))?;
                m.insert("cases".into(), parsed);
            } else {
                m.insert("args".into(), json!(args));
            }
            m.insert("fuel".into(), json!(fuel));
            if let Some(w) = wall_ms {
                m.insert("wall_ms".into(), json!(w));
            }
            if let Some(e) = expect {
                m.insert("expect".into(), json!(e));
            }
            m.insert("link_builtin".into(), Value::Bool(link_builtin));
            if let Some(p) = link_table {
                m.insert("link_table".into(), Value::String(path_str(&p)));
            }
            if trace {
                m.insert("trace".into(), Value::Bool(true));
            }
            if let Some(raw_pred) = predict_trace_json {
                let parsed: Value = serde_json::from_str(&raw_pred)
                    .map_err(|e| anyhow::anyhow!("invalid `--predict-trace-json`: {e}"))?;
                m.insert("predict_trace".into(), parsed);
            }
            if let Some(mh) = memory_hex {
                m.insert("memory_hex".into(), Value::String(mh));
            }
            if let Some(off_raw) = read_memory_offset {
                if off_raw == "result" {
                    m.insert("read_memory_offset".into(), Value::String(off_raw));
                } else {
                    let parsed: usize = off_raw.parse().map_err(|e| {
                        anyhow::anyhow!(
                            "invalid `--read-memory-offset` `{off_raw}` (expected integer or `result`): {e}"
                        )
                    })?;
                    m.insert("read_memory_offset".into(), json!(parsed));
                }
            }
            ("manifold_run", Value::Object(m))
        }
        ManifoldCommand::Link {
            action,
            query,
            io,
            table_path,
            out_path,
            builtin,
            wasms,
            wits,
            ir_paths,
            out_wasm_dir,
            min_freq,
            max_extracts,
            dag_path,
            plan_path,
            solver,
            output_vcir,
            output_wasm,
            output_component,
            verify_component,
            host_lang,
            component_path,
            export,
            component_args_json,
            gpu_target,
            output_shader,
            receipt_out,
            signing_key_file,
            compact,
            fuel,
            top_k,
            complementary,
        } => {
            m.insert("action".into(), Value::String(action.as_str().into()));
            if let Some(q) = query {
                m.insert("query".into(), Value::String(q));
            }
            if let Some(i) = io {
                m.insert("io".into(), Value::String(i));
            }
            if let Some(p) = table_path {
                m.insert("table_path".into(), Value::String(path_str(&p)));
            }
            if let Some(p) = out_path {
                m.insert("out_path".into(), Value::String(path_str(&p)));
            }
            if matches!(action, LinkActionArg::Index) {
                m.insert("builtin".into(), Value::Bool(builtin));
            } else if builtin {
                m.insert("builtin".into(), Value::Bool(true));
            }
            if !wasms.is_empty() {
                m.insert("wasms".into(), json!(wasms));
            }
            if !wits.is_empty() {
                let strs: Vec<String> = wits.iter().map(|p| path_str(p)).collect();
                m.insert("wits".into(), json!(strs));
            }
            if !ir_paths.is_empty() {
                let strs: Vec<String> = ir_paths.iter().map(|p| path_str(p)).collect();
                m.insert("ir_paths".into(), json!(strs));
            }
            if let Some(dir) = out_wasm_dir {
                m.insert("out_wasm_dir".into(), Value::String(path_str(&dir)));
            }
            if matches!(action, LinkActionArg::Mine) {
                m.insert("min_freq".into(), json!(min_freq));
                m.insert("max_extracts".into(), json!(max_extracts));
            }
            if let Some(dp) = dag_path {
                m.insert("dag_path".into(), Value::String(path_str(&dp)));
            }
            if let Some(pp) = plan_path {
                m.insert("plan_path".into(), Value::String(path_str(&pp)));
            }
            if matches!(action, LinkActionArg::Compose | LinkActionArg::PlanModule) {
                m.insert("solver".into(), Value::String(solver.as_str().into()));
            }
            if let Some(p) = output_vcir {
                m.insert("output_vcir".into(), Value::String(path_str(&p)));
            }
            if let Some(p) = output_wasm {
                m.insert("output_wasm".into(), Value::String(path_str(&p)));
            }
            if let Some(p) = output_component {
                m.insert("output_component".into(), Value::String(path_str(&p)));
            }
            if verify_component {
                m.insert("verify_component".into(), Value::Bool(true));
            }
            if let Some(hl) = host_lang {
                m.insert("host_lang".into(), Value::String(hl));
            }
            if let Some(cp) = component_path {
                m.insert("component_path".into(), Value::String(path_str(&cp)));
            }
            if let Some(ex) = export {
                m.insert("export".into(), Value::String(ex));
            }
            if let Some(raw_ca) = component_args_json {
                let parsed: Value = serde_json::from_str(&raw_ca)
                    .map_err(|e| anyhow::anyhow!("invalid `--component-args-json`: {e}"))?;
                m.insert("component_args".into(), parsed);
            }
            if let Some(gt) = gpu_target {
                m.insert("gpu_target".into(), Value::String(gt));
            }
            if let Some(os_p) = output_shader {
                m.insert("output_shader".into(), Value::String(path_str(&os_p)));
            }
            if let Some(p) = receipt_out {
                m.insert("receipt_out".into(), Value::String(path_str(&p)));
            }
            if let Some(p) = signing_key_file {
                m.insert("signing_key_file".into(), Value::String(path_str(&p)));
            }
            if compact {
                m.insert("compact".into(), Value::Bool(true));
            }
            m.insert("fuel".into(), json!(fuel));
            m.insert("top_k".into(), json!(top_k));
            if complementary {
                m.insert("complementary".into(), Value::Bool(true));
            }
            ("manifold_link", Value::Object(m))
        }
        ManifoldCommand::Superopt {
            wasm_path,
            ir_path,
            ir_tokens,
            num_params,
            export,
            all_exports,
            exports,
            out_dir,
            receipts,
            args,
            fuel,
            prove,
            token_vocab,
            decompile,
            solver,
            link_builtin,
            link_table,
            output_vcir,
            output_wasm,
            receipt_out,
            signing_key_file,
            compact,
            verify_probes,
        } => {
            if let Some(p) = wasm_path {
                m.insert("wasm_path".into(), Value::String(path_str(&p)));
            }
            if let Some(p) = ir_path {
                m.insert("ir_path".into(), Value::String(path_str(&p)));
            }
            if let Some(toks) = ir_tokens {
                m.insert("ir_tokens".into(), Value::String(toks));
            }
            if let Some(np) = num_params {
                m.insert("num_params".into(), json!(np));
            }
            if let Some(e) = export {
                m.insert("export".into(), Value::String(e));
            }
            if all_exports {
                m.insert("all_exports".into(), Value::Bool(true));
            }
            if !exports.is_empty() {
                m.insert("exports".into(), json!(exports));
            }
            if let Some(d) = out_dir {
                m.insert("out_dir".into(), Value::String(path_str(&d)));
            }
            if receipts {
                m.insert("receipts".into(), Value::Bool(true));
            }
            if !args.is_empty() {
                m.insert("args".into(), json!(args));
            }
            m.insert("fuel".into(), json!(fuel));
            m.insert("prove".into(), Value::Bool(prove));
            if token_vocab {
                m.insert("token_vocab".into(), Value::Bool(true));
            }
            if let Some(l) = decompile {
                m.insert("decompile".into(), Value::String(l.as_str().into()));
            }
            m.insert("solver".into(), Value::String(solver.as_str().into()));
            m.insert("link_builtin".into(), Value::Bool(link_builtin));
            if let Some(p) = link_table {
                m.insert("link_table".into(), Value::String(path_str(&p)));
            }
            if let Some(p) = output_vcir {
                m.insert("output_vcir".into(), Value::String(path_str(&p)));
            }
            if let Some(p) = output_wasm {
                m.insert("output_wasm".into(), Value::String(path_str(&p)));
            }
            if let Some(p) = receipt_out {
                m.insert("receipt_out".into(), Value::String(path_str(&p)));
            }
            if let Some(p) = signing_key_file {
                m.insert("signing_key_file".into(), Value::String(path_str(&p)));
            }
            if compact {
                m.insert("compact".into(), Value::Bool(true));
            }
            if let Some(vp) = verify_probes {
                m.insert("verify_probes".into(), Value::Bool(vp));
            }
            ("manifold_superopt", Value::Object(m))
        }
        ManifoldCommand::Mask {
            mode,
            num_params,
            num_locals,
            allow_memory,
            allow_arena,
            memory_pages,
            max_body_tokens,
            max_control_depth,
            helpers_json,
            prefix_tokens,
            decode,
        } => {
            m.insert("mode".into(), Value::String(mode.as_str().into()));
            m.insert("num_params".into(), json!(num_params));
            m.insert("num_locals".into(), json!(num_locals));
            m.insert("allow_memory".into(), Value::Bool(allow_memory));
            if allow_arena {
                m.insert("allow_arena".into(), Value::Bool(true));
            }
            if let Some(mp) = memory_pages {
                m.insert("memory_pages".into(), json!(mp));
            }
            m.insert("max_body_tokens".into(), json!(max_body_tokens));
            m.insert("max_control_depth".into(), json!(max_control_depth));
            if let Some(hj) = helpers_json {
                let parsed: Value = serde_json::from_str(&hj)
                    .map_err(|e| anyhow::anyhow!("parse `--helpers-json` failed: {e}"))?;
                m.insert("helpers".into(), parsed);
            }
            m.insert("prefix_tokens".into(), json!(prefix_tokens));
            m.insert("decode".into(), Value::Bool(decode));
            ("manifold_mask", Value::Object(m))
        }
        ManifoldCommand::Solve { prompt, mut input } => {
            if input == "-" {
                use std::io::Read;
                input.clear();
                std::io::stdin().take(16385).read_to_string(&mut input)?;
                anyhow::ensure!(input.len() <= 16384, "Input exceeds 16 KiB");
            }
            (
                "manifold_solve",
                json!({"prompt":prompt,"input":serde_json::from_str::<Value>(&input)?}),
            )
        }
        ManifoldCommand::Bits { program } => ("manifold_bits", json!({"program":program})),
        ManifoldCommand::Execute {
            model,
            prompt,
            input,
            cases,
            elem_type,
            s0,
        } => {
            let mut args = json!({"prompt":prompt,"input":serde_json::from_str::<Value>(&input)?,"cases":serde_json::from_str::<Value>(&cases)?});
            if model == "exec-14b" {
                if let Some(t) = elem_type {
                    args["elem_type"] = json!(t);
                }
                if let Some(v) = s0 {
                    args["s0"] = json!(v);
                }
                ("manifold_execute_array", args)
            } else {
                anyhow::ensure!(elem_type.is_none(), "--elem-type requires --model exec-14b");
                anyhow::ensure!(s0.is_none(), "--s0 requires --model exec-14b");
                ("manifold_execute", args)
            }
        }
        ManifoldCommand::Models { .. }
        | ManifoldCommand::MaskServer
        | ManifoldCommand::LatentServer
        | ManifoldCommand::Mcp(_)
        | ManifoldCommand::Doctor
        | ManifoldCommand::Tools { .. }
        | ManifoldCommand::Launch { .. } => {
            unreachable!()
        }
    };
    Ok(res)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn launch_plan_matches_anthropic_and_openai_conventions() {
        let claude = build_launch_plan(
            LaunchAgentArg::Claude,
            "http://127.0.0.1:8787/v1/",
            &["--".into(), "-p".into(), "sum two ints".into()],
        );
        assert_eq!(claude.url, "http://127.0.0.1:8787");
        assert_eq!(
            claude.env.get("ANTHROPIC_BASE_URL").map(String::as_str),
            Some("http://127.0.0.1:8787")
        );
        assert_eq!(
            claude.env.get("ANTHROPIC_MODEL").map(String::as_str),
            Some("vectorcompiler/local-latent")
        );
        assert_eq!(claude.command, vec!["claude", "-p", "sum two ints"]);

        let codex = build_launch_plan(LaunchAgentArg::Codex, "http://127.0.0.1:9999", &[]);
        assert_eq!(
            codex.env.get("OPENAI_BASE_URL").map(String::as_str),
            Some("http://127.0.0.1:9999/v1")
        );
        assert_eq!(codex.command, vec!["codex"]);

        let aider = build_launch_plan(LaunchAgentArg::Aider, "http://127.0.0.1:8787", &[]);
        assert_eq!(
            aider.env.get("AIDER_MODEL").map(String::as_str),
            Some("openai/vectorcompiler/local-latent")
        );
        assert_eq!(
            aider.env.get("OPENAI_API_BASE").map(String::as_str),
            Some("http://127.0.0.1:8787/v1")
        );

        let openai = build_launch_plan(
            LaunchAgentArg::Openai,
            "http://127.0.0.1:8787",
            &["python3".into(), "bot.py".into()],
        );
        assert_eq!(openai.command, vec!["python3", "bot.py"]);
    }

    #[test]
    fn launch_cli_parses_dry_run_without_altering_mcp_catalog() {
        let cli = ManifoldCli::try_parse_from([
            "manifold",
            "--json",
            "launch",
            "claude",
            "--url",
            "http://127.0.0.1:8787",
            "--dry-run",
            "--",
            "-p",
            "test",
        ])
        .expect("parse manifold launch");
        match cli.command {
            ManifoldCommand::Launch {
                agent,
                url,
                dry_run,
                agent_args,
                ..
            } => {
                assert_eq!(agent, LaunchAgentArg::Claude);
                assert_eq!(url.as_deref(), Some("http://127.0.0.1:8787"));
                assert!(dry_run);
                assert_eq!(agent_args, vec!["-p", "test"]);
            }
            _ => panic!("expected Launch variant"),
        }
        assert_eq!(tool_catalog().len(), 7);
    }

    #[test]
    fn launch_cli_parses_hybrid_upstream_options_with_frozen_catalog() {
        let cli = ManifoldCli::try_parse_from([
            "manifold",
            "launch",
            "claude",
            "--model-dir",
            "qwen7b",
            "--route-mode",
            "hybrid",
            "--upstream-url",
            "http://127.0.0.1:9999",
            "--upstream-model",
            "claude-sonnet",
            "--",
            "-p",
            "review",
        ])
        .expect("parse hybrid manifold launch");
        match cli.command {
            ManifoldCommand::Launch {
                agent,
                model_dir,
                route_mode,
                upstream_url,
                upstream_model,
                agent_args,
                ..
            } => {
                assert_eq!(agent, LaunchAgentArg::Claude);
                assert_eq!(model_dir.as_deref(), Some(Path::new("qwen7b")));
                assert_eq!(route_mode, "hybrid");
                assert_eq!(upstream_url.as_deref(), Some("http://127.0.0.1:9999"));
                assert_eq!(upstream_model.as_deref(), Some("claude-sonnet"));
                assert_eq!(agent_args, vec!["-p", "review"]);
            }
            _ => panic!("expected Launch variant"),
        }
        assert_eq!(tool_catalog().len(), 7);
    }
}
