mod agent;
mod link;
mod oracle;
mod repair;
mod synth;

use anyhow::{Context, Result};
use clap::{Args, Parser, Subcommand, ValueEnum};
use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};
use std::collections::BTreeMap;
use std::fs;
use std::path::{Component, Path, PathBuf};
use std::process::{Command as ProcessCommand, Stdio};
use std::thread;
use std::time::{Duration, Instant};
use tracing_subscriber::EnvFilter;
use vc_bridge::{GoldenLatentDecoder, LatentDecoder, StubLatentDecoder, EMBEDDING_DIM};
use vc_ir::decompile::{decompile_module, DecompileLang};
use vc_ir::{
    instr_tree_node_count, max_control_nesting_depth, Func, FuncSig, Instr, Module, ValType,
    PROGRAM_IR_VERSION,
};
use vc_refine::{canonicalize_module, EGraphConfig, ProgramRefiner, RandomIrRefiner, Spec};
use vc_smt::{check_equivalence_with_host, equivalence_query_smtlib, SolverBackend};
use vc_verify::MAX_WASM_BYTES;

use oracle::{evaluate_vcir_path, BenchCase, CheckSummary};

const MAX_BENCH_CASES: usize = 10_000;

/// Guest wall-clock budget for Wasm invocation (shared by `run`, `check`, `bench`).
#[derive(Args, Clone, Copy)]
struct GuestWallClockArgs {
    /// Guest wall-clock budget per Wasm invocation (milliseconds). Omitted = no cap
    /// (backward compatible; use for trusted first-party Wasm only).
    #[arg(long)]
    wall_ms: Option<u64>,
}

#[derive(Clone, Copy, Debug, Default, ValueEnum)]
enum DecodeBackendCli {
    /// Fail after validating `z` length until a learned decoder is wired.
    #[default]
    Stub,
    /// Deterministic add IR for pipeline tests (`GoldenLatentDecoder`).
    Golden,
    /// Pure-Rust stack-masked Transformer loading `.safetensors` weights (`SafetensorsLatentDecoder`).
    Safetensors,
}

#[derive(Args)]
struct DecodeZArgs {
    /// JSON file: `[f32, …]` or `{"z":[f32,…]}` (`z.len()` must match the decoder contract).
    #[arg(short = 'z', long)]
    z_json: PathBuf,
    /// Output Program IR JSON path.
    #[arg(short = 'o', long)]
    output: PathBuf,
    /// If set, also emit Wasm here (same lowering as `compile`).
    #[arg(long)]
    wasm_out: Option<PathBuf>,
    #[arg(long, value_enum, default_value_t = DecodeBackendCli::Stub)]
    decoder: DecodeBackendCli,
    /// Path to `.safetensors` weights (required when `--decoder safetensors`).
    #[arg(long)]
    weights: Option<PathBuf>,
    /// Number of `i32` parameters for `--decoder safetensors` (0..=4).
    #[arg(long, default_value_t = 2)]
    params: usize,
}

#[derive(Parser)]
#[command(
    name = "vectorc",
    about = "VectorCompiler — latent / Program IR → Wasm → verify",
    version
)]
struct Cli {
    #[command(subcommand)]
    command: Command,
}

#[derive(Subcommand)]
enum Command {
    /// Decode latent vector JSON → Program IR (optional Wasm); see `vc-bridge::LatentDecoder`.
    DecodeZ {
        #[command(flatten)]
        decode: DecodeZArgs,
    },
    /// Validate Program IR JSON and emit a Wasm module.
    Compile {
        #[arg(short = 'i', long)]
        input: PathBuf,
        #[arg(short = 'o', long)]
        output: PathBuf,
        /// Print SHA-256 (hex) of emitted Wasm to stdout after writing.
        #[arg(long)]
        print_digest: bool,
    },
    /// Print lowercase SHA-256 hex digest of a bounded file (`.vcir`, `.wasm`, etc.).
    Digest {
        #[arg(short = 'i', long)]
        input: PathBuf,
    },
    /// Validate `.vcir` and print a structured summary for humans (authority remains `validate_module` + schema).
    Inspect {
        #[arg(short = 'i', long)]
        input: PathBuf,
        /// Emit machine-readable JSON summary on stdout (after validation).
        #[arg(long)]
        json: bool,
    },
    /// Validate Program IR only; emit structured `VCIR_*` diagnostics (`--json`).
    Validate {
        #[arg(short = 'i', long)]
        input: PathBuf,
        #[arg(long)]
        json: bool,
    },
    /// Parse `.vcir` and summarize structure (syntax only; does not validate).
    Parse {
        #[arg(short = 'i', long)]
        input: PathBuf,
        #[arg(long)]
        json: bool,
    },
    /// Explain a `VCIR_*` validation code, or `--all` for the full catalog.
    Explain {
        /// Diagnostic code (e.g. `VCIR_CTL001`).
        code: Option<String>,
        #[arg(long)]
        all: bool,
        #[arg(long)]
        json: bool,
    },
    /// Typed repair plans from validation failures (`--plan` only; does not edit files).
    Fix {
        #[arg(short = 'i', long)]
        input: PathBuf,
        /// Required today: only plan mode is implemented.
        #[arg(long)]
        plan: bool,
        #[arg(long)]
        json: bool,
    },
    /// Version-matched agent guidance bundled with the `vectorc` binary.
    Skills {
        #[command(subcommand)]
        action: SkillsCommand,
    },
    /// Bounded repair loop: check → fix-plan hints → optional synthesize (CEGIS-style).
    AgentRepair {
        #[arg(short = 'i', long)]
        input: PathBuf,
        /// Behavioral spec JSON (`cases` only; same shape as `synthesize --spec`).
        #[arg(long, conflicts_with = "manifest")]
        spec: Option<PathBuf>,
        /// Benchmark manifest (`cases`, `export`, `fuel`; ignores `program_path`).
        #[arg(short = 'm', long, conflicts_with = "spec")]
        manifest: Option<PathBuf>,
        #[arg(long)]
        export: Option<String>,
        #[arg(long)]
        fuel: Option<u64>,
        #[arg(long, default_value_t = 3)]
        max_steps: usize,
        /// After a behavioral failure, run in-process `synthesize` before re-checking.
        #[arg(long)]
        synthesize: bool,
        #[arg(long, default_value_t = 200)]
        synthesize_steps: usize,
        #[arg(long, default_value_t = 0)]
        refiner_seed: u64,
        /// Write repaired IR here instead of overwriting `--input`.
        #[arg(short = 'o', long)]
        output: Option<PathBuf>,
        #[arg(long)]
        json: bool,
        #[command(flatten)]
        guest_wall: GuestWallClockArgs,
    },
    /// Run a Wasm module with fuel metering (single `i32` return).
    Run {
        #[arg(short = 'i', long)]
        wasm: PathBuf,
        #[arg(short = 'e', long, default_value = "run")]
        export: String,
        #[arg(short = 'f', long, default_value_t = 50_000)]
        fuel: u64,
        #[arg(short = 'a', long, value_delimiter = ',', allow_hyphen_values = true)]
        args: Vec<i32>,
        /// If set, exit non-zero when the result differs.
        #[arg(long)]
        expect: Option<i32>,
        /// Run Wasm compile+invoke in a subprocess via the same `vectorc` binary (host isolation).
        ///
        /// **Unix-first:** the child is placed in its own process group so a wall-clock timeout can
        /// terminate the whole group. Non-Unix hosts still subprocess but without group semantics.
        #[arg(long)]
        isolate: bool,
        /// Wall-clock budget (milliseconds) for the isolated subprocess (Wasm compile + invoke).
        #[arg(long, default_value_t = 30_000)]
        isolate_timeout_ms: u64,
        /// Enable Latent Dynamic Linking host capabilities (`std.*`) during execution.
        #[arg(long = "link-builtin")]
        link_builtin: bool,
        /// Enable Latent Dynamic Linking from a `.vlst.json` symbol table during execution.
        #[arg(long = "link")]
        link_table: Option<PathBuf>,
        #[command(flatten)]
        guest_wall: GuestWallClockArgs,
    },
    /// Run an I/O benchmark manifest against a `.vcir` program.
    Bench {
        #[arg(short = 'm', long)]
        manifest: PathBuf,
        #[command(flatten)]
        guest_wall: GuestWallClockArgs,
    },
    /// Score a `.vcir` against a VectorBench suite (training validation oracle).
    Eval {
        #[arg(short = 'i', long)]
        input: PathBuf,
        /// Suite index JSON (`benchmarks/vectorbench_v0/suite.json`).
        #[arg(long)]
        suite: PathBuf,
        /// Run only this `task_id` from the suite (typical training path: one program, one spec).
        #[arg(long)]
        task: Option<String>,
        /// Machine-readable JSON on stdout.
        #[arg(long)]
        json: bool,
        #[command(flatten)]
        guest_wall: GuestWallClockArgs,
    },
    /// Validate, compile once, and run spec cases in-process (training / eval hot path).
    Check {
        #[arg(short = 'i', long)]
        input: PathBuf,
        /// Behavioral spec JSON (`cases` only; same shape as `synthesize --spec`).
        #[arg(long, conflicts_with = "manifest")]
        spec: Option<PathBuf>,
        /// Benchmark manifest (uses `cases`, `export`, `fuel`; ignores `program_path`).
        #[arg(short = 'm', long, conflicts_with = "spec")]
        manifest: Option<PathBuf>,
        #[arg(long)]
        export: Option<String>,
        #[arg(long)]
        fuel: Option<u64>,
        /// Machine-readable result on stdout (errors still on stderr via tracing).
        #[arg(long)]
        json: bool,
        #[command(flatten)]
        guest_wall: GuestWallClockArgs,
    },
    /// Search for Program IR that satisfies a behavioral spec (verifier-driven).
    Synthesize {
        /// JSON spec: `{ "cases": [ { "args": [...], "expect_i32": N }, ... ] }`
        #[arg(long)]
        spec: PathBuf,
        /// Initial Program IR JSON (default: `benchmarks/programs/add.vcir` or built-in add).
        #[arg(long)]
        seed: Option<PathBuf>,
        /// Maximum refinement attempts.
        #[arg(long, default_value_t = 500)]
        steps: usize,
        /// Wasm fuel per spec case during verification.
        #[arg(long, default_value_t = 100_000)]
        fuel: u64,
        /// RNG seed for `RandomIrRefiner` (IR `--seed` is separate).
        #[arg(long, default_value_t = 0)]
        refiner_seed: u64,
        /// Write synthesized Program IR JSON here (otherwise print JSON to stdout).
        #[arg(short = 'o', long)]
        output: Option<PathBuf>,
    },
    /// Persistent NDJSON oracle daemon for fast batch token/IR evaluation (stdin -> stdout).
    ServeOracle {
        #[command(flatten)]
        guest_wall: GuestWallClockArgs,
    },
    /// Simplify and canonicalize Program IR via Rust `egg` equality saturation.
    Optimize {
        #[arg(short = 'i', long)]
        input: PathBuf,
        #[arg(short = 'o', long)]
        output: Option<PathBuf>,
        /// Restrict extracted constants to the 31-token IR vocabulary.
        #[arg(long)]
        token_vocab: bool,
        #[arg(long)]
        json: bool,
    },
    /// Verify semantic equivalence of two Program IR modules (`QF_BV` SMT + fuzzer).
    Equiv {
        #[arg(long = "spec-ir")]
        spec_ir: PathBuf,
        #[arg(long = "cand-ir")]
        cand_ir: PathBuf,
        #[arg(long, value_enum, default_value_t = SolverBackendCli::Auto)]
        solver: SolverBackendCli,
        /// Print generated SMT-LIB2 (`QF_BV`) script and exit 0 without running solver.
        #[arg(long)]
        emit_smt2: bool,
        /// Supply built-in host capabilities (`std.*`) for QF_UFBV counterexample confirmation/fuzzing.
        #[arg(long = "link-builtin")]
        link_builtin: bool,
        /// Supply indexed `.vlst.json` symbol table for QF_UFBV counterexample confirmation/fuzzing.
        #[arg(long = "link")]
        link_table: Option<PathBuf>,
        #[arg(long)]
        json: bool,
    },
    /// Lazy human-readable decompilation view of Program IR (`expr`, `rust`, `python`, `c`).
    Decompile {
        #[arg(short = 'i', long)]
        input: PathBuf,
        #[arg(long, value_enum, default_value_t = DecompileLangCli::Expr)]
        lang: DecompileLangCli,
        /// Canonicalize via Rust `egg` e-graphs before decompiling.
        #[arg(long)]
        optimize: bool,
        #[arg(long)]
        json: bool,
    },
    /// Zero-Python pure-Rust latent program synthesis (`--io "1,2->3; 40,2->42"`).
    Synth(synth::SynthArgs),
    /// Latent Dynamic Linking: index `.wasm`/`.wit`/built-in packs into latent space & search capabilities.
    Link(link::LinkArgs),
    /// Run the `manifold` Model Context Protocol (MCP) stdio JSON-RPC 2.0 server (`stdin` -> `stdout`).
    ServeMcp {
        /// Optional path to Safetensors decoder weights (`models/decoder_v1.safetensors`).
        #[arg(long)]
        weights: Option<PathBuf>,
        /// Optional path to Safetensors SpecEncoder weights (`models/spec_encoder_v1.safetensors`).
        #[arg(long)]
        encoder: Option<PathBuf>,
    },
}

#[derive(Clone, Copy, Debug, Default, ValueEnum)]
pub(crate) enum DecompileLangCli {
    #[default]
    Expr,
    Rust,
    Python,
    C,
}

impl From<DecompileLangCli> for DecompileLang {
    fn from(value: DecompileLangCli) -> Self {
        match value {
            DecompileLangCli::Expr => DecompileLang::Expr,
            DecompileLangCli::Rust => DecompileLang::Rust,
            DecompileLangCli::Python => DecompileLang::Python,
            DecompileLangCli::C => DecompileLang::C,
        }
    }
}

#[derive(Clone, Copy, Debug, Default, ValueEnum)]
pub(crate) enum SolverBackendCli {
    #[default]
    Auto,
    Z3,
    Bitwuzla,
    Fuzz,
}

impl From<SolverBackendCli> for SolverBackend {
    fn from(value: SolverBackendCli) -> Self {
        match value {
            SolverBackendCli::Auto => SolverBackend::Auto,
            SolverBackendCli::Z3 => SolverBackend::Z3,
            SolverBackendCli::Bitwuzla => SolverBackend::Bitwuzla,
            SolverBackendCli::Fuzz => SolverBackend::Fuzz,
        }
    }
}

#[derive(Subcommand)]
enum SkillsCommand {
    /// List bundled skill documents.
    List {
        #[arg(long)]
        json: bool,
    },
    /// Print one skill (`language`, `diagnostics`, `limits`, `decoder`).
    Get {
        name: String,
        #[arg(long)]
        json: bool,
    },
}

#[derive(Debug, Deserialize)]
struct BenchManifest {
    schema_version: u32,
    program_path: PathBuf,
    #[serde(default = "default_export")]
    export: String,
    #[serde(default = "default_fuel")]
    fuel: u64,
    cases: Vec<BenchCase>,
}

fn default_export() -> String {
    "run".into()
}

fn default_fuel() -> u64 {
    50_000
}

/// Spec file for `synthesize` (optional `schema_version`, required `cases`).
#[derive(Debug, Deserialize)]
struct SynthesizeSpecFile {
    #[serde(default)]
    schema_version: Option<u32>,
    cases: Vec<BenchCase>,
}

#[derive(Debug, Deserialize)]
#[serde(untagged)]
enum ZFile {
    Bare(Vec<f32>),
    Wrapped { z: Vec<f32> },
}

fn resolve_run_args(mut cli_args: Vec<i32>) -> Result<Vec<i32>> {
    if cli_args.is_empty() {
        if let Ok(raw) = std::env::var("VECTORC_RUN_ARGS_JSON") {
            if !raw.is_empty() {
                cli_args = serde_json::from_str(&raw)
                    .with_context(|| "parse VECTORC_RUN_ARGS_JSON (expect `[i32, …]`)")?;
            }
        }
    }
    Ok(cli_args)
}

fn parse_z_json(raw: &str) -> Result<Vec<f32>> {
    let parsed: ZFile = serde_json::from_str(raw)
        .with_context(|| "parse z JSON (expect `[f32,…]` or `{\"z\":[…]}`)")?;
    let z = match parsed {
        ZFile::Bare(v) => v,
        ZFile::Wrapped { z } => z,
    };
    anyhow::ensure!(
        z.len() == EMBEDDING_DIM,
        "z length must be exactly {EMBEDDING_DIM} (got {}) — see Z_CONTRACT",
        z.len()
    );
    Ok(z)
}

fn run_decode_z(args: DecodeZArgs) -> Result<()> {
    let raw = read_bounded_string(&args.z_json)?;
    let z = parse_z_json(&raw)?;
    let module = match args.decoder {
        DecodeBackendCli::Stub => StubLatentDecoder.decode_z(&z),
        DecodeBackendCli::Golden => GoldenLatentDecoder.decode_z(&z),
        DecodeBackendCli::Safetensors => {
            let path = args
                .weights
                .as_ref()
                .context("--weights is required when --decoder safetensors")?;
            vc_bridge::SafetensorsLatentDecoder::from_file(path)?
                .decode_z_with_params(&z, args.params)
        }
    }
    .context("latent decode_z")?;
    let json = serde_json::to_string_pretty(&module).context("serialize Program IR")?;
    fs::write(&args.output, format!("{json}\n"))
        .with_context(|| format!("write {}", args.output.display()))?;
    if let Some(wasm_path) = args.wasm_out.as_ref() {
        let wasm = vc_lower_wasm::lower_module(&module)?;
        ensure_wasm_emit_size(&wasm)?;
        fs::write(wasm_path, &wasm).with_context(|| format!("write {}", wasm_path.display()))?;
        tracing::info!(
            ir = %args.output.display(),
            wasm = %wasm_path.display(),
            "decode-z wrote IR and Wasm"
        );
    } else {
        tracing::info!(out = %args.output.display(), "decode-z wrote IR");
    }
    Ok(())
}

const DEFAULT_ADD_VCIR: &str = "benchmarks/programs/add.vcir";

fn minimal_add_seed() -> Module {
    Module {
        program_ir_version: PROGRAM_IR_VERSION,
        export_name: "run".into(),
        imports: vec![],
        memory_pages: None,
        helpers: vec![],
        func: Func {
            sig: FuncSig {
                params: vec![ValType::I32, ValType::I32],
                results: vec![ValType::I32],
            },
            locals: vec![],
            body: vec![
                Instr::LocalGet { index: 0 },
                Instr::LocalGet { index: 1 },
                Instr::I32Add,
                Instr::Return,
            ],
        },
    }
}

fn load_seed_module(seed: Option<&Path>) -> Result<Module> {
    if let Some(path) = seed {
        let bytes = read_bounded(path)?;
        return Module::parse_json_slice(&bytes)
            .with_context(|| format!("parse Program IR seed {}", path.display()));
    }

    let default_path = Path::new(DEFAULT_ADD_VCIR);
    if default_path.is_file() {
        let bytes = read_bounded(default_path)?;
        match Module::parse_json_slice(&bytes) {
            Ok(module) => return Ok(module),
            Err(e) => {
                tracing::warn!(
                    path = %default_path.display(),
                    error = %e,
                    "default seed IR invalid; using built-in add template"
                );
            }
        }
    }

    Ok(minimal_add_seed())
}

#[derive(Debug, Deserialize)]
struct VectorbenchSuite {
    schema_version: u32,
    suite_id: String,
    tasks: Vec<VectorbenchTask>,
}

#[derive(Debug, Deserialize)]
struct VectorbenchTask {
    task_id: String,
    manifest: PathBuf,
}

#[derive(Debug, Serialize)]
struct EvalMetrics {
    tasks_total: usize,
    tasks_passed: usize,
    validate_rate: f64,
    compile_rate: f64,
    execute_rate: f64,
}

#[derive(Debug, Serialize)]
struct EvalSummary {
    suite_id: String,
    vcir: String,
    tasks: BTreeMap<String, CheckSummary>,
    metrics: EvalMetrics,
    ok: bool,
}

pub(crate) fn ensure_wasm_emit_size(wasm: &[u8]) -> Result<()> {
    anyhow::ensure!(
        wasm.len() <= MAX_WASM_BYTES,
        "lowered Wasm exceeds limit ({} bytes, max {})",
        wasm.len(),
        MAX_WASM_BYTES
    );
    Ok(())
}

fn load_bench_manifest(path: &Path) -> Result<BenchManifest> {
    let raw = read_bounded_string(path)?;
    let m: BenchManifest =
        serde_json::from_str(&raw).with_context(|| "parse benchmark manifest JSON")?;
    anyhow::ensure!(
        m.schema_version == 1,
        "unsupported benchmark schema_version {}",
        m.schema_version
    );
    Ok(m)
}

pub(crate) fn load_check_cases(
    spec: Option<&Path>,
    manifest: Option<&Path>,
) -> Result<(String, u64, Vec<BenchCase>)> {
    match (spec, manifest) {
        (Some(spec_path), None) => {
            let behavioral = load_synthesize_spec(spec_path)?;
            ensure_spec_limits(&behavioral)?;
            let cases = behavioral
                .cases
                .into_iter()
                .map(|c| BenchCase {
                    args: c.args,
                    expect_i32: c.expect_i32,
                })
                .collect();
            Ok(("run".into(), 100_000, cases))
        }
        (None, Some(manifest_path)) => {
            let m = load_bench_manifest(manifest_path)?;
            ensure_case_limits(&m.cases)?;
            Ok((m.export, m.fuel, m.cases))
        }
        (Some(_), Some(_)) => anyhow::bail!("provide only one of --spec or --manifest"),
        (None, None) => anyhow::bail!("check requires --spec or --manifest"),
    }
}

fn finish_check(summary: &CheckSummary, json: bool) -> Result<()> {
    if json {
        println!("{}", serde_json::to_string(summary)?);
    } else if summary.ok {
        println!(
            "{} / {} cases passed",
            summary.cases_passed, summary.cases_total
        );
    }
    if summary.ok {
        Ok(())
    } else {
        anyhow::bail!("check failed")
    }
}

fn run_check(
    input: &Path,
    spec: Option<&Path>,
    manifest: Option<&Path>,
    export_override: Option<&str>,
    fuel_override: Option<u64>,
    max_wall_ms: Option<u64>,
    json: bool,
) -> Result<()> {
    let (default_export, default_fuel, cases) = load_check_cases(spec, manifest)?;
    let export = export_override.unwrap_or(&default_export);
    let fuel = fuel_override.unwrap_or(default_fuel);
    let summary = evaluate_vcir_path(input, export, fuel, max_wall_ms, &cases);
    if summary.ok {
        tracing::info!(export, fuel, cases_total = summary.cases_total, "check OK");
    } else {
        for err in &summary.errors {
            tracing::warn!(%err, "check case error");
        }
    }
    finish_check(&summary, json)
}

fn load_vectorbench_suite(path: &Path) -> Result<VectorbenchSuite> {
    let raw = read_bounded_string(path)?;
    let suite: VectorbenchSuite =
        serde_json::from_str(&raw).with_context(|| format!("parse suite {}", path.display()))?;
    anyhow::ensure!(
        suite.schema_version == 1,
        "unsupported vectorbench schema_version {}",
        suite.schema_version
    );
    anyhow::ensure!(!suite.tasks.is_empty(), "suite has no tasks");
    Ok(suite)
}

fn resolve_suite_manifest(suite_path: &Path, manifest: &Path) -> Result<PathBuf> {
    let suite_canon = fs::canonicalize(suite_path)
        .with_context(|| format!("canonicalize suite path {}", suite_path.display()))?;
    let suite_dir = suite_canon
        .parent()
        .filter(|p| !p.as_os_str().is_empty())
        .context("suite path must live in a directory")?;
    let repo_root = suite_dir
        .parent()
        .and_then(|p| p.parent())
        .context("suite path must be under benchmarks/<name>/suite.json")?;
    anyhow::ensure!(
        !manifest.is_absolute(),
        "suite manifest path must be relative (got {})",
        manifest.display()
    );
    anyhow::ensure!(
        !manifest
            .components()
            .any(|c| matches!(c, Component::ParentDir)),
        "suite manifest path must not contain `..` (got {})",
        manifest.display()
    );
    let candidate = repo_root.join(manifest);
    if candidate.is_file() {
        let root_canon = fs::canonicalize(repo_root)
            .with_context(|| format!("canonicalize {}", repo_root.display()))?;
        let man_canon = fs::canonicalize(&candidate)
            .with_context(|| format!("canonicalize {}", candidate.display()))?;
        anyhow::ensure!(
            man_canon.strip_prefix(&root_canon).is_ok(),
            "manifest `{}` resolves outside repository root",
            manifest.display()
        );
        return Ok(man_canon);
    }
    let alt = suite_dir.join(manifest);
    anyhow::ensure!(
        alt.is_file(),
        "manifest not found: {} (also tried {})",
        candidate.display(),
        alt.display()
    );
    let root_canon = fs::canonicalize(repo_root)?;
    let alt_canon = fs::canonicalize(&alt)?;
    anyhow::ensure!(
        alt_canon.strip_prefix(&root_canon).is_ok(),
        "manifest `{}` resolves outside repository root",
        manifest.display()
    );
    Ok(alt_canon)
}

fn run_eval(
    input: &Path,
    suite_path: &Path,
    task_filter: Option<&str>,
    max_wall_ms: Option<u64>,
    json: bool,
) -> Result<()> {
    let suite = load_vectorbench_suite(suite_path)?;
    let selected: Vec<&VectorbenchTask> = if let Some(id) = task_filter {
        let found: Vec<_> = suite.tasks.iter().filter(|t| t.task_id == id).collect();
        anyhow::ensure!(
            !found.is_empty(),
            "suite `{}` has no task_id `{id}`",
            suite.suite_id
        );
        found
    } else {
        suite.tasks.iter().collect()
    };

    let mut tasks_out = BTreeMap::new();
    let mut tasks_passed = 0usize;
    let mut validate_ok_n = 0usize;
    let mut compile_ok_n = 0usize;
    let mut cases_passed = 0usize;
    let mut cases_total = 0usize;

    for task in selected {
        let manifest_path = resolve_suite_manifest(suite_path, &task.manifest)?;
        let m = load_bench_manifest(&manifest_path)?;
        ensure_case_limits(&m.cases)?;
        let summary = evaluate_vcir_path(input, &m.export, m.fuel, max_wall_ms, &m.cases);
        if summary.ok {
            tasks_passed += 1;
        }
        if summary.validate_ok {
            validate_ok_n += 1;
        }
        if summary.compile_ok {
            compile_ok_n += 1;
        }
        cases_passed += summary.cases_passed;
        cases_total += summary.cases_total;
        tasks_out.insert(task.task_id.clone(), summary);
    }

    let n = tasks_out.len();
    let rate = |num: usize, den: usize| {
        if den == 0 {
            0.0
        } else {
            num as f64 / den as f64
        }
    };

    let eval = EvalSummary {
        suite_id: suite.suite_id.clone(),
        vcir: input.display().to_string(),
        tasks: tasks_out,
        metrics: EvalMetrics {
            tasks_total: n,
            tasks_passed,
            validate_rate: rate(validate_ok_n, n),
            compile_rate: rate(compile_ok_n, n),
            execute_rate: rate(cases_passed, cases_total),
        },
        ok: tasks_passed == n,
    };

    if json {
        println!("{}", serde_json::to_string(&eval)?);
    } else {
        println!(
            "vectorbench {}: {}/{} tasks, execute_rate {:.3} ({}/{})",
            eval.suite_id,
            eval.metrics.tasks_passed,
            eval.metrics.tasks_total,
            eval.metrics.execute_rate,
            cases_passed,
            cases_total
        );
    }

    if eval.ok {
        Ok(())
    } else {
        anyhow::bail!("eval failed")
    }
}

fn load_synthesize_spec(path: &Path) -> Result<Spec> {
    let raw = read_bounded_string(path)?;
    let file: SynthesizeSpecFile =
        serde_json::from_str(&raw).with_context(|| format!("parse spec {}", path.display()))?;
    if let Some(v) = file.schema_version {
        anyhow::ensure!(
            v == 1,
            "unsupported synthesize spec schema_version {v} (only 1 supported)"
        );
    }
    Ok(Spec {
        cases: file
            .cases
            .into_iter()
            .map(|c| vc_refine::SpecCase {
                args: c.args,
                expect_i32: c.expect_i32,
            })
            .collect(),
    })
}

fn read_bounded(path: &Path) -> Result<Vec<u8>> {
    oracle::read_bounded(path).with_context(|| format!("read {}", path.display()))
}

fn read_bounded_string(path: &Path) -> Result<String> {
    let bytes = read_bounded(path)?;
    String::from_utf8(bytes).with_context(|| format!("{} is not valid UTF-8", path.display()))
}

/// `program_path` must stay within the benchmark suite root (typically `benchmarks/`).
fn assert_benchmark_program_safe(program_path: &Path) -> Result<()> {
    if program_path.is_absolute() {
        anyhow::bail!("program_path must be relative");
    }
    for c in program_path.components() {
        match c {
            Component::ParentDir => anyhow::bail!("program_path must not contain `..`"),
            Component::RootDir | Component::Prefix(_) => {
                anyhow::bail!("program_path contains invalid components")
            }
            _ => {}
        }
    }
    Ok(())
}

fn ensure_case_limits(cases: &[BenchCase]) -> Result<()> {
    anyhow::ensure!(!cases.is_empty(), "spec must contain at least one case");
    anyhow::ensure!(
        cases.len() <= MAX_BENCH_CASES,
        "too many cases ({} > {})",
        cases.len(),
        MAX_BENCH_CASES
    );
    for (i, case) in cases.iter().enumerate() {
        anyhow::ensure!(
            case.args.len() <= vc_ir::MAX_PARAMS,
            "case {i}: too many args ({} > {})",
            case.args.len(),
            vc_ir::MAX_PARAMS
        );
    }
    Ok(())
}

/// Copy Wasm into a fresh temp file after bounded read in the parent, then spawn `vectorc run`
/// without `--isolate` so compilation and invocation stay out-of-process.
fn run_isolated_subprocess(
    wasm: &Path,
    export: &str,
    fuel: u64,
    args: &[i32],
    expect: Option<i32>,
    isolate_timeout_ms: u64,
    max_wall_ms: Option<u64>,
) -> Result<()> {
    let bytes = read_bounded(wasm)?;
    let tmp_path = std::env::temp_dir().join(format!(
        "vectorc-isolate-{}-{}.wasm",
        std::process::id(),
        std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .unwrap_or_default()
            .as_nanos()
    ));
    fs::write(&tmp_path, &bytes)
        .with_context(|| format!("write isolated wasm {}", tmp_path.display()))?;

    struct TmpFile(PathBuf);
    impl Drop for TmpFile {
        fn drop(&mut self) {
            let _ = fs::remove_file(&self.0);
        }
    }
    let _tmp = TmpFile(tmp_path.clone());

    let exe = std::env::current_exe().context("resolve current executable for isolate")?;
    let mut cmd = ProcessCommand::new(&exe);
    cmd.arg("run");
    cmd.arg("-i").arg(&tmp_path);
    cmd.arg("-e").arg(export);
    cmd.arg("-f").arg(fuel.to_string());
    if !args.is_empty() {
        cmd.arg("-a").arg(
            args.iter()
                .map(|a| a.to_string())
                .collect::<Vec<_>>()
                .join(","),
        );
    }
    if let Some(e) = expect {
        cmd.arg("--expect").arg(e.to_string());
    }
    if let Some(ms) = max_wall_ms {
        cmd.arg("--wall-ms").arg(ms.to_string());
    }
    cmd.env_remove("VECTORC_RUN_ARGS_JSON");
    cmd.stdin(Stdio::inherit());
    cmd.stdout(Stdio::inherit());
    cmd.stderr(Stdio::inherit());

    #[cfg(unix)]
    {
        use std::os::unix::process::CommandExt;
        unsafe {
            cmd.pre_exec(|| {
                if libc::setpgid(0, 0) != 0 {
                    return Err(std::io::Error::last_os_error());
                }
                Ok(())
            });
        }
    }

    let mut child = cmd
        .spawn()
        .with_context(|| format!("spawn `{}` run (isolate)", exe.display()))?;

    wait_child_wall_clock(&mut child, Duration::from_millis(isolate_timeout_ms))
}

fn wait_child_wall_clock(child: &mut std::process::Child, timeout: Duration) -> Result<()> {
    let start = Instant::now();
    loop {
        match child.try_wait().context("poll isolated subprocess")? {
            Some(status) => {
                if status.success() {
                    return Ok(());
                }
                std::process::exit(status.code().unwrap_or(1));
            }
            None => {
                if start.elapsed() >= timeout {
                    terminate_isolated_child(child)?;
                    anyhow::bail!(
                        "isolated subprocess exceeded wall-clock timeout ({timeout:?}); child was terminated"
                    );
                }
                thread::sleep(Duration::from_millis(10));
            }
        }
    }
}

fn terminate_isolated_child(child: &mut std::process::Child) -> Result<()> {
    let pid = child.id();
    #[cfg(unix)]
    {
        unsafe {
            let rc = libc::kill(-(pid as libc::pid_t), libc::SIGKILL);
            if rc != 0 {
                let err = std::io::Error::last_os_error();
                tracing::warn!(%pid, %err, "kill(-pid, SIGKILL) failed; falling back to child.kill()");
                child
                    .kill()
                    .context("kill isolated subprocess after timeout")?;
            }
        }
    }
    #[cfg(not(unix))]
    {
        child
            .kill()
            .context("kill isolated subprocess after timeout")?;
    }
    let _ = child.wait();
    Ok(())
}

fn sha256_hex(bytes: &[u8]) -> String {
    let mut h = Sha256::new();
    h.update(bytes);
    hex::encode(h.finalize())
}

fn valtype_label(t: ValType) -> &'static str {
    match t {
        ValType::I32 => "i32",
        ValType::I64 => "i64",
        ValType::F32 => "f32",
        ValType::F64 => "f64",
    }
}

fn walk_op_histogram(instrs: &[Instr], counts: &mut BTreeMap<&'static str, usize>) {
    for instr in instrs {
        let tag = match instr {
            Instr::I32Const { .. } => "i32_const",
            Instr::I64Const { .. } => "i64_const",
            Instr::F32Const { .. } => "f32_const",
            Instr::F64Const { .. } => "f64_const",
            Instr::I32Add => "i32_add",
            Instr::I32Sub => "i32_sub",
            Instr::I32Mul => "i32_mul",
            Instr::I32And => "i32_and",
            Instr::I32Or => "i32_or",
            Instr::I32Xor => "i32_xor",
            Instr::I32Shl => "i32_shl",
            Instr::I32ShrS => "i32_shr_s",
            Instr::I32Eq => "i32_eq",
            Instr::I32Eqz => "i32_eqz",
            Instr::I32LtS => "i32_lt_s",
            Instr::I32GtS => "i32_gt_s",
            Instr::I64ExtendI32S => "i64_extend_i32_s",
            Instr::I32WrapI64 => "i32_wrap_i64",
            Instr::I64Add => "i64_add",
            Instr::I64Sub => "i64_sub",
            Instr::I64Mul => "i64_mul",
            Instr::I64And => "i64_and",
            Instr::I64Or => "i64_or",
            Instr::I64Xor => "i64_xor",
            Instr::I64Eq => "i64_eq",
            Instr::I64LtS => "i64_lt_s",
            Instr::I32Load { .. } => "i32_load",
            Instr::I32Store { .. } => "i32_store",
            Instr::Select => "select",
            Instr::I32TruncF32S => "i32_trunc_f32_s",
            Instr::F32ConvertI32S => "f32_convert_i32_s",
            Instr::F32Add => "f32_add",
            Instr::F32Sub => "f32_sub",
            Instr::F32Mul => "f32_mul",
            Instr::F32Div => "f32_div",
            Instr::F32Gt => "f32_gt",
            Instr::F64Add => "f64_add",
            Instr::F64Sub => "f64_sub",
            Instr::F64Mul => "f64_mul",
            Instr::F64Div => "f64_div",
            Instr::Drop => "drop",
            Instr::LocalGet { .. } => "local_get",
            Instr::LocalSet { .. } => "local_set",
            Instr::Block { body, .. } => {
                walk_op_histogram(body, counts);
                "block"
            }
            Instr::Loop { body, .. } => {
                walk_op_histogram(body, counts);
                "loop"
            }
            Instr::Br { .. } => "br",
            Instr::BrIf { .. } => "br_if",
            Instr::IfElse {
                then_body,
                else_body,
                ..
            } => {
                walk_op_histogram(then_body, counts);
                walk_op_histogram(else_body, counts);
                "if_else"
            }
            Instr::CallImport { .. } => "call_import",
            Instr::CallLocal { .. } => "call_local",
            Instr::Return => "return",
        };
        *counts.entry(tag).or_insert(0) += 1;
    }
}

#[derive(Serialize)]
struct InspectJsonSummary {
    export_name: String,
    program_ir_version: u32,
    params: Vec<String>,
    results: Vec<String>,
    instruction_tree_nodes: usize,
    max_control_nesting_depth: usize,
    opcode_histogram: BTreeMap<String, usize>,
}

fn inspect_summary(module: &Module) -> InspectJsonSummary {
    let sig = &module.func.sig;
    let params: Vec<String> = sig
        .params
        .iter()
        .copied()
        .map(|t| valtype_label(t).to_string())
        .collect();
    let results: Vec<String> = sig
        .results
        .iter()
        .copied()
        .map(|t| valtype_label(t).to_string())
        .collect();
    let mut hist = BTreeMap::new();
    walk_op_histogram(&module.func.body, &mut hist);
    let opcode_histogram = hist.into_iter().map(|(k, v)| (k.to_string(), v)).collect();
    InspectJsonSummary {
        export_name: module.export_name.clone(),
        program_ir_version: module.program_ir_version,
        params,
        results,
        instruction_tree_nodes: instr_tree_node_count(&module.func.body),
        max_control_nesting_depth: max_control_nesting_depth(&module.func.body),
        opcode_histogram,
    }
}

fn run_program_ir_inspect(path: &Path, json: bool) -> Result<()> {
    let bytes = read_bounded(path)?;
    let module = Module::parse_json_slice(&bytes)
        .with_context(|| format!("parse Program IR {}", path.display()))?;
    vc_ir::validate_module(&module).context("validate_module failed")?;

    if json {
        let summary = inspect_summary(&module);
        println!(
            "{}",
            serde_json::to_string_pretty(&summary).context("serialize inspect JSON")?
        );
        tracing::info!(path = %path.display(), "inspect OK (json)");
        return Ok(());
    }

    let sig = &module.func.sig;
    let params: Vec<&str> = sig.params.iter().copied().map(valtype_label).collect();
    let results: Vec<&str> = sig.results.iter().copied().map(valtype_label).collect();
    let locals: Vec<&str> = module
        .func
        .locals
        .iter()
        .copied()
        .map(valtype_label)
        .collect();

    println!("=== Program IR inspect (human summary — not authoritative) ===");
    println!(
        "source_file: {}",
        path.canonicalize()
            .unwrap_or_else(|_| path.to_path_buf())
            .display()
    );
    println!("program_ir_version (file): {}", module.program_ir_version);
    println!("program_ir_version (crate): {PROGRAM_IR_VERSION}");
    println!("export_name: {}", module.export_name);
    println!("params: {}", params.join(", "));
    println!("results: {}", results.join(", "));
    println!(
        "declared_locals ({}): {}",
        locals.len(),
        if locals.is_empty() {
            "(none)".into()
        } else {
            locals.join(", ")
        }
    );
    println!(
        "instruction_tree_nodes: {}",
        instr_tree_node_count(&module.func.body)
    );
    println!(
        "max_control_nesting_depth: {}",
        max_control_nesting_depth(&module.func.body)
    );

    let mut hist = BTreeMap::new();
    walk_op_histogram(&module.func.body, &mut hist);
    println!("opcode_histogram:");
    for (k, v) in &hist {
        println!("  {k}: {v}");
    }
    println!("validate_module: OK");
    tracing::info!(path = %path.display(), "inspect OK");
    Ok(())
}

fn ensure_spec_limits(spec: &Spec) -> Result<()> {
    anyhow::ensure!(
        !spec.cases.is_empty(),
        "spec must contain at least one case"
    );
    anyhow::ensure!(
        spec.cases.len() <= MAX_BENCH_CASES,
        "too many cases ({} > {})",
        spec.cases.len(),
        MAX_BENCH_CASES
    );
    for (i, case) in spec.cases.iter().enumerate() {
        anyhow::ensure!(
            case.args.len() <= vc_ir::MAX_PARAMS,
            "case {i}: too many args ({} > {})",
            case.args.len(),
            vc_ir::MAX_PARAMS
        );
    }
    Ok(())
}

fn main() -> Result<()> {
    let cli = Cli::parse();
    let default_log = if matches!(cli.command, Command::ServeMcp { .. }) {
        "warn"
    } else {
        "info"
    };
    tracing_subscriber::fmt()
        .with_writer(std::io::stderr)
        .with_env_filter(
            EnvFilter::try_from_default_env().unwrap_or_else(|_| EnvFilter::new(default_log)),
        )
        .init();

    match cli.command {
        Command::DecodeZ { decode } => {
            run_decode_z(decode)?;
        }
        Command::Compile {
            input,
            output,
            print_digest,
        } => {
            let bytes = read_bounded(&input)?;
            let module = vc_ir::Module::parse_json_slice(&bytes)
                .with_context(|| format!("parse Program IR {}", input.display()))?;
            // `lower_module` validates internally; keep single validation boundary there.
            let wasm = vc_lower_wasm::lower_module(&module)?;
            ensure_wasm_emit_size(&wasm)?;
            fs::write(&output, &wasm).with_context(|| format!("write {}", output.display()))?;
            tracing::info!(out = %output.display(), "wrote Wasm module");
            if print_digest {
                println!("{}", sha256_hex(&wasm));
            }
        }
        Command::Digest { input } => {
            let bytes = read_bounded(&input)?;
            println!("{}", sha256_hex(&bytes));
        }
        Command::Inspect { input, json } => run_program_ir_inspect(&input, json)?,
        Command::Validate { input, json } => {
            let bytes = read_bounded(&input)?;
            agent::run_validate(&input, &bytes, json)?;
        }
        Command::Parse { input, json } => {
            let bytes = read_bounded(&input)?;
            agent::run_parse(&input, &bytes, json)?;
        }
        Command::Explain { code, all, json } => {
            if all {
                agent::run_explain_all(json)?;
            } else {
                let code = code.context("explain requires CODE or pass --all")?;
                agent::run_explain(&code, json)?;
            }
        }
        Command::Fix { input, plan, json } => {
            anyhow::ensure!(
                plan,
                "fix requires --plan (file edits are not implemented; use synthesize or an external agent)"
            );
            let bytes = read_bounded(&input)?;
            agent::run_fix_plan(&input, &bytes, json)?;
        }
        Command::Skills { action } => match action {
            SkillsCommand::List { json } => agent::run_skills_list(json)?,
            SkillsCommand::Get { name, json } => agent::run_skills_get(&name, json)?,
        },
        Command::AgentRepair {
            input,
            spec,
            manifest,
            export,
            fuel,
            max_steps,
            synthesize,
            synthesize_steps,
            refiner_seed,
            output,
            json,
            guest_wall,
        } => {
            let (default_export, default_fuel, cases) =
                load_check_cases(spec.as_deref(), manifest.as_deref())?;
            let export_name = export.as_deref().unwrap_or(&default_export);
            let fuel_budget = fuel.unwrap_or(default_fuel);
            let behavioral = if let Some(spec_path) = spec.as_deref() {
                load_synthesize_spec(spec_path)?
            } else if let Some(manifest_path) = manifest.as_deref() {
                let m = load_bench_manifest(manifest_path)?;
                Spec {
                    cases: m
                        .cases
                        .into_iter()
                        .map(|c| vc_refine::SpecCase {
                            args: c.args,
                            expect_i32: c.expect_i32,
                        })
                        .collect(),
                }
            } else {
                anyhow::bail!("agent-repair requires --spec or --manifest");
            };
            repair::run_agent_repair(
                &input,
                export_name,
                &cases,
                &behavioral,
                repair::AgentRepairOptions {
                    max_steps,
                    synthesize,
                    synthesize_steps,
                    refiner_seed,
                    fuel: fuel_budget,
                    max_wall_ms: guest_wall.wall_ms,
                    json,
                    write_output: output,
                },
            )?;
        }
        Command::Run {
            wasm,
            export,
            fuel,
            args,
            expect,
            isolate,
            isolate_timeout_ms,
            link_builtin,
            link_table,
            guest_wall,
        } => {
            let args = resolve_run_args(args)?;
            let max_wall_ms = guest_wall.wall_ms;
            if isolate {
                anyhow::ensure!(
                    !link_builtin && link_table.is_none(),
                    "--isolate cannot currently be combined with --link-builtin / --link"
                );
                run_isolated_subprocess(
                    &wasm,
                    &export,
                    fuel,
                    &args,
                    expect,
                    isolate_timeout_ms,
                    max_wall_ms,
                )?;
                tracing::info!(export, fuel, isolate_timeout_ms, "isolated wasm finished");
            } else {
                let bytes = read_bounded(&wasm)?;
                let got = if link_builtin || link_table.is_some() {
                    let (_table, registry) =
                        link::load_link_context(link_table.as_deref(), link_builtin, None, fuel)?;
                    let compiled = vc_verify::CompiledModule::new_with_host(
                        &bytes,
                        vc_verify::WasmPolicy {
                            allow_imports: true,
                            allow_memory: false,
                            allow_tables: false,
                        },
                        vc_verify::CompileLimits::default(),
                        &registry,
                    )?;
                    compiled.invoke_i32_return_with_host(
                        &export,
                        &args,
                        vc_verify::Limits { fuel, max_wall_ms },
                        &registry,
                    )?
                } else {
                    vc_verify::invoke_i32_return(
                        &bytes,
                        &export,
                        &args,
                        vc_verify::Limits { fuel, max_wall_ms },
                    )?
                };
                tracing::info!(got, export, fuel, "wasm finished");
                if let Some(exp) = expect {
                    anyhow::ensure!(got == exp, "expected {exp}, got {got}");
                }
                println!("{got}");
            }
        }
        Command::Bench {
            manifest,
            guest_wall,
        } => {
            let mdir = manifest
                .parent()
                .filter(|p| !p.as_os_str().is_empty())
                .with_context(|| "manifest path must live in a directory")?;
            // Parent of manifests/ → suite root (`benchmarks/`).
            let suite_root = mdir.parent().with_context(|| "manifest path too shallow")?;

            let raw = read_bounded_string(&manifest)?;
            let m: BenchManifest =
                serde_json::from_str(&raw).with_context(|| "parse benchmark manifest JSON")?;
            anyhow::ensure!(
                m.schema_version == 1,
                "unsupported benchmark schema_version {}",
                m.schema_version
            );

            assert_benchmark_program_safe(&m.program_path)?;

            let prog_path = suite_root.join(&m.program_path);
            let suite_canon = fs::canonicalize(suite_root)
                .with_context(|| format!("canonicalize {}", suite_root.display()))?;
            let prog_canon = fs::canonicalize(&prog_path)
                .with_context(|| format!("canonicalize {}", prog_path.display()))?;
            if prog_canon.strip_prefix(&suite_canon).is_err() {
                anyhow::bail!(
                    "program_path `{}` escapes benchmark suite `{}` after resolution",
                    prog_path.display(),
                    suite_canon.display()
                );
            }

            ensure_case_limits(&m.cases)?;

            let summary =
                evaluate_vcir_path(&prog_canon, &m.export, m.fuel, guest_wall.wall_ms, &m.cases);
            anyhow::ensure!(
                summary.ok,
                "benchmark failed: {}",
                summary.errors.join("; ")
            );
            tracing::info!(
                passed = summary.cases_passed,
                total = summary.cases_total,
                "benchmark OK"
            );
            println!(
                "{} / {} cases passed",
                summary.cases_passed, summary.cases_total
            );
        }
        Command::Eval {
            input,
            suite,
            task,
            json,
            guest_wall,
        } => run_eval(&input, &suite, task.as_deref(), guest_wall.wall_ms, json)?,
        Command::Check {
            input,
            spec,
            manifest,
            export,
            fuel,
            json,
            guest_wall,
        } => run_check(
            &input,
            spec.as_deref(),
            manifest.as_deref(),
            export.as_deref(),
            fuel,
            guest_wall.wall_ms,
            json,
        )?,
        Command::Synthesize {
            spec,
            seed,
            steps,
            fuel,
            refiner_seed,
            output,
        } => {
            let behavioral = load_synthesize_spec(&spec)?;
            ensure_spec_limits(&behavioral)?;

            let initial = load_seed_module(seed.as_deref())?;
            vc_ir::validate_module(&initial).context("initial seed IR failed validation")?;
            let refiner = RandomIrRefiner::new(refiner_seed);
            let refined = refiner
                .refine(&initial, &behavioral, fuel, steps)
                .context("synthesis failed: no module satisfied spec within step budget")?;

            let json = serde_json::to_string_pretty(&refined)
                .context("serialize synthesized Program IR")?;

            if let Some(out) = output {
                fs::write(&out, format!("{json}\n"))
                    .with_context(|| format!("write {}", out.display()))?;
                println!("{}", out.display());
            } else {
                println!("{json}");
            }
            tracing::info!(cases = behavioral.cases.len(), steps, fuel, "synthesis OK");
        }
        Command::ServeOracle { guest_wall } => {
            oracle::run_serve_oracle(guest_wall.wall_ms)?;
        }
        Command::Optimize {
            input,
            output,
            token_vocab,
            json,
        } => {
            let bytes = read_bounded(&input)?;
            let module = vc_ir::Module::parse_json_slice(&bytes)
                .with_context(|| format!("parse Program IR {}", input.display()))?;
            let orig_wasm_bytes = vc_lower_wasm::lower_module(&module)
                .map(|w| w.len())
                .unwrap_or(0);
            let report = canonicalize_module(
                &module,
                EGraphConfig {
                    token_vocab_only: token_vocab,
                    ..EGraphConfig::default()
                },
            )?;
            let opt_wasm = vc_lower_wasm::lower_module(&report.module)?;
            ensure_wasm_emit_size(&opt_wasm)?;

            if let Some(out) = output.as_ref() {
                let encoded = serde_json::to_string_pretty(&report.module)?;
                fs::write(out, format!("{encoded}\n"))
                    .with_context(|| format!("write {}", out.display()))?;
            }

            if json {
                let out_json = serde_json::json!({
                    "ok": true,
                    "changed": report.changed,
                    "orig_instrs": report.orig_instrs,
                    "opt_instrs": report.opt_instrs,
                    "orig_wasm_bytes": orig_wasm_bytes,
                    "opt_wasm_bytes": opt_wasm.len(),
                    "module": report.module,
                });
                println!("{}", serde_json::to_string_pretty(&out_json)?);
            } else {
                println!(
                    "optimize: instrs {} -> {}, wasm {}B -> {}B (changed={})",
                    report.orig_instrs,
                    report.opt_instrs,
                    orig_wasm_bytes,
                    opt_wasm.len(),
                    report.changed
                );
            }
        }
        Command::Equiv {
            spec_ir,
            cand_ir,
            solver,
            emit_smt2,
            link_builtin,
            link_table,
            json,
        } => {
            let spec_mod = vc_ir::Module::parse_json_slice(&read_bounded(&spec_ir)?)
                .with_context(|| format!("parse spec IR {}", spec_ir.display()))?;
            let cand_mod = vc_ir::Module::parse_json_slice(&read_bounded(&cand_ir)?)
                .with_context(|| format!("parse candidate IR {}", cand_ir.display()))?;
            if emit_smt2 {
                println!("{}", equivalence_query_smtlib(&spec_mod, &cand_mod)?);
                return Ok(());
            }
            let report = if link_builtin || link_table.is_some() {
                let (_table, reg) =
                    link::load_link_context(link_table.as_deref(), link_builtin, None, 50_000)?;
                let host_eval = |m: &str, n: &str, args: &[i32]| reg.invoke_i32(m, n, args);
                check_equivalence_with_host(&spec_mod, &cand_mod, solver.into(), Some(&host_eval))?
            } else {
                check_equivalence_with_host(&spec_mod, &cand_mod, solver.into(), None)?
            };
            if json {
                println!("{}", serde_json::to_string_pretty(&report)?);
            } else if report.equivalent {
                println!(
                    "EQUIVALENT (solver={}, formal={})",
                    report.solver, report.proven_formal
                );
            } else if let Some(cx) = &report.counterexample {
                println!(
                    "NOT EQUIVALENT (solver={}): args={:?} spec={} candidate={}",
                    report.solver, cx.args, cx.spec_output, cx.candidate_output
                );
            }
            if !report.equivalent {
                std::process::exit(1);
            }
        }
        Command::Decompile {
            input,
            lang,
            optimize,
            json,
        } => {
            let bytes = read_bounded(&input)?;
            let mut module = vc_ir::Module::parse_json_slice(&bytes)
                .with_context(|| format!("parse Program IR {}", input.display()))?;
            if optimize {
                module = canonicalize_module(&module, EGraphConfig::default())?.module;
            }
            let code = decompile_module(&module, lang.into())?;
            if json {
                println!(
                    "{}",
                    serde_json::to_string_pretty(&serde_json::json!({
                        "ok": true,
                        "lang": format!("{:?}", lang).to_lowercase(),
                        "optimized": optimize,
                        "code": code,
                    }))?
                );
            } else {
                println!("{code}");
            }
        }
        Command::Synth(synth_args) => synth::run_synth(synth_args)?,
        Command::Link(link_args) => link::run_link(link_args)?,
        Command::ServeMcp { weights, encoder } => {
            vc_manifold::run_mcp_stdio(vc_manifold::ManifoldConfig {
                weights_path: weights,
                encoder_path: encoder,
            })?;
        }
    }

    Ok(())
}
