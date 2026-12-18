//! `manifold` CLI parser routing every subcommand directly through [`ManifoldEngine`].
//!
//! Zero business logic lives here — every command builds a JSON payload matching
//! [`crate::schema::tool_catalog`] and calls the exact same engine used by MCP.

use std::path::{Path, PathBuf};

use anyhow::Result;
use clap::{Parser, Subcommand, ValueEnum};
use serde_json::{json, Map, Value};

use crate::latent_server::run_latent_server_stdio;
use crate::mcp::run_mcp_stdio;
use crate::ops::{run_mask_server_stdio, ManifoldConfig, ManifoldEngine};
use crate::schema::tool_catalog;

#[derive(Parser)]
#[command(
    name = "manifold",
    about = "Manifold — VectorCompiler latent synthesis, e-graph optimizer, SMT prover, and Wasmtime MCP/CLI",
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
}

impl LinkActionArg {
    fn as_str(self) -> &'static str {
        match self {
            Self::ListBuiltin => "list_builtin",
            Self::Search => "search",
            Self::Index => "index",
            Self::Mine => "mine",
            Self::Compose => "compose",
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
        #[arg(short = 'e', long, default_value = "run")]
        export: String,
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
        #[arg(long, value_enum, default_value_t = SolverArg::Auto)]
        solver: SolverArg,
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
    Mcp,
    /// Print the synchronized CLI/MCP tool catalog and JSON schemas.
    Tools,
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
        ManifoldCommand::Mcp => return run_mcp_stdio(cfg),
        ManifoldCommand::MaskServer => return run_mask_server_stdio(),
        ManifoldCommand::LatentServer => return run_latent_server_stdio(cfg),
        ManifoldCommand::Tools => {
            let catalog = tool_catalog();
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
        } => {
            if let Some(rp) = receipt_path {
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
            m.insert("export".into(), Value::String(export));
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
            solver,
            output_vcir,
            output_wasm,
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
            if matches!(action, LinkActionArg::Compose) {
                m.insert("solver".into(), Value::String(solver.as_str().into()));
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
        ManifoldCommand::MaskServer
        | ManifoldCommand::LatentServer
        | ManifoldCommand::Mcp
        | ManifoldCommand::Tools => {
            unreachable!()
        }
    };
    Ok(res)
}
