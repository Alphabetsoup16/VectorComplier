//! `manifold` CLI parser routing every subcommand directly through [`ManifoldEngine`].
//!
//! Zero business logic lives here — every command builds a JSON payload matching
//! [`crate::schema::tool_catalog`] and calls the exact same engine used by MCP.

use std::path::{Path, PathBuf};

use anyhow::Result;
use clap::{Parser, Subcommand, ValueEnum};
use serde_json::{json, Map, Value};

use crate::mcp::run_mcp_stdio;
use crate::ops::{ManifoldConfig, ManifoldEngine};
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
    /// Path to Safetensors SpecEncoder checkpoint (auto-discovered if omitted).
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
}

impl LinkActionArg {
    fn as_str(self) -> &'static str {
        match self {
            Self::ListBuiltin => "list_builtin",
            Self::Search => "search",
            Self::Index => "index",
        }
    }
}

#[derive(Subcommand)]
pub enum ManifoldCommand {
    /// Synthesize a verified Wasm kernel from I/O examples (with optional CEGIS & Latent Dynamic Linking).
    Synth {
        #[arg(long, allow_hyphen_values = true)]
        io: String,
        #[arg(long = "ref-ir")]
        ref_ir: Option<PathBuf>,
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
        #[arg(long, default_value_t = 48)]
        pop_size: usize,
        #[arg(long, default_value_t = 25)]
        max_iters: usize,
        #[arg(long, default_value_t = 16)]
        smc_particles: usize,
        #[arg(long, default_value_t = 0)]
        seed: u64,
    },
    /// Simplify and canonicalize Program IR v2 via Rust `egg` equality saturation.
    Optimize {
        #[arg(short = 'i', long = "ir")]
        ir_path: PathBuf,
        #[arg(long)]
        token_vocab: bool,
        #[arg(long, value_enum)]
        decompile: Option<LangArg>,
    },
    /// Formally prove bitvector equivalence (`QF_BV` / `QF_UFBV`) via Z3, Bitwuzla, or fuzzing.
    ProveEquiv {
        #[arg(long = "spec-ir")]
        spec_ir: PathBuf,
        #[arg(long = "cand-ir")]
        cand_ir: PathBuf,
        #[arg(long, value_enum, default_value_t = SolverArg::Auto)]
        solver: SolverArg,
        #[arg(long = "emit-smt2")]
        emit_smt2: bool,
        #[arg(long = "link-builtin")]
        link_builtin: bool,
        #[arg(long = "link")]
        link_table: Option<PathBuf>,
    },
    /// Lazily decompile Program IR v2 into human-readable expressions, Rust, Python, or C99.
    Decompile {
        #[arg(short = 'i', long = "ir")]
        ir_path: PathBuf,
        #[arg(long, value_enum, default_value_t = LangArg::Rust)]
        lang: LangArg,
        #[arg(long, default_value_t = true)]
        optimize: bool,
    },
    /// Execute Program IR v2 or compiled `.wasm` in fuel-metered Wasmtime sandbox.
    Run {
        #[arg(long = "ir", conflicts_with = "wasm")]
        ir_path: Option<PathBuf>,
        #[arg(short = 'i', long = "wasm", conflicts_with = "ir_path")]
        wasm: Option<PathBuf>,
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
    },
    /// Latent Dynamic Linking: list built-in capabilities, search in R^256, or index external `.wasm`/`.wit`.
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
        #[arg(long, default_value_t = 50_000)]
        fuel: u64,
        #[arg(long = "top", default_value_t = 5)]
        top_k: usize,
    },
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
            let (tool_name, payload) = command_to_tool_call(cmd);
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

fn command_to_tool_call(cmd: ManifoldCommand) -> (&'static str, Value) {
    let mut m = Map::new();
    match cmd {
        ManifoldCommand::Synth {
            io,
            ref_ir,
            solver,
            link_builtin,
            link_table,
            decompile,
            output_vcir,
            output_wasm,
            pop_size,
            max_iters,
            smc_particles,
            seed,
        } => {
            m.insert("io".into(), Value::String(io));
            if let Some(p) = ref_ir {
                m.insert("ref_ir_path".into(), Value::String(path_str(&p)));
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
            m.insert("pop_size".into(), json!(pop_size));
            m.insert("max_iters".into(), json!(max_iters));
            m.insert("smc_particles".into(), json!(smc_particles));
            m.insert("seed".into(), json!(seed));
            ("manifold_synth", Value::Object(m))
        }
        ManifoldCommand::Optimize {
            ir_path,
            token_vocab,
            decompile,
        } => {
            m.insert("ir_path".into(), Value::String(path_str(&ir_path)));
            m.insert("token_vocab".into(), Value::Bool(token_vocab));
            if let Some(l) = decompile {
                m.insert("decompile".into(), Value::String(l.as_str().into()));
            }
            ("manifold_optimize", Value::Object(m))
        }
        ManifoldCommand::ProveEquiv {
            spec_ir,
            cand_ir,
            solver,
            emit_smt2,
            link_builtin,
            link_table,
        } => {
            m.insert("spec_ir_path".into(), Value::String(path_str(&spec_ir)));
            m.insert("cand_ir_path".into(), Value::String(path_str(&cand_ir)));
            m.insert("solver".into(), Value::String(solver.as_str().into()));
            m.insert("emit_smt2".into(), Value::Bool(emit_smt2));
            m.insert("link_builtin".into(), Value::Bool(link_builtin));
            if let Some(p) = link_table {
                m.insert("link_table".into(), Value::String(path_str(&p)));
            }
            ("manifold_prove_equiv", Value::Object(m))
        }
        ManifoldCommand::Decompile {
            ir_path,
            lang,
            optimize,
        } => {
            m.insert("ir_path".into(), Value::String(path_str(&ir_path)));
            m.insert("lang".into(), Value::String(lang.as_str().into()));
            m.insert("optimize".into(), Value::Bool(optimize));
            ("manifold_decompile", Value::Object(m))
        }
        ManifoldCommand::Run {
            ir_path,
            wasm,
            export,
            args,
            fuel,
            wall_ms,
            expect,
            link_builtin,
            link_table,
        } => {
            if let Some(p) = ir_path {
                m.insert("ir_path".into(), Value::String(path_str(&p)));
            }
            if let Some(p) = wasm {
                m.insert("wasm_path".into(), Value::String(path_str(&p)));
            }
            m.insert("export".into(), Value::String(export));
            m.insert("args".into(), json!(args));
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
            fuel,
            top_k,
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
            m.insert("fuel".into(), json!(fuel));
            m.insert("top_k".into(), json!(top_k));
            ("manifold_link", Value::Object(m))
        }
        ManifoldCommand::Mcp | ManifoldCommand::Tools => unreachable!(),
    }
}
