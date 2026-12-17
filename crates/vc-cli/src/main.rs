mod agent;
mod bench_cmd;
mod certify;
mod diag_cmd;
mod gen_corpus;
mod isolate;
mod link;
mod oracle;
mod repair;
mod synth;

use anyhow::{Context, Result};
use clap::{Args, Parser, Subcommand, ValueEnum};
use serde::Deserialize;
use sha2::{Digest, Sha256};
use std::fs;
use std::path::{Path, PathBuf};
use tracing_subscriber::EnvFilter;
use vc_bridge::{GoldenLatentDecoder, LatentDecoder, StubLatentDecoder, EMBEDDING_DIM};
use vc_ir::decompile::{decompile_module, DecompileLang};
use vc_ir::{Func, FuncSig, Instr, Module, ValType, PROGRAM_IR_VERSION};
use vc_refine::{canonicalize_module, EGraphConfig, ProgramRefiner, RandomIrRefiner};
use vc_smt::{check_equivalence_with_host, equivalence_query_smtlib, SolverBackend};
use vc_verify::{resolve_receipt_key, VerificationReceipt, MAX_WASM_BYTES};

pub(crate) use bench_cmd::{ensure_spec_limits, load_check_cases, load_synthesize_spec};

pub(crate) const MAX_BENCH_CASES: usize = 10_000;

/// Guest wall-clock budget for Wasm invocation (shared by `run`, `check`, `bench`).
#[derive(Args, Clone, Copy)]
pub(crate) struct GuestWallClockArgs {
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
    /// Score a `.vcir` against a `VectorBench` suite (training validation oracle).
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
        /// Supply built-in host capabilities (`std.*`) for `QF_UFBV` counterexample confirmation/fuzzing.
        #[arg(long = "link-builtin")]
        link_builtin: bool,
        /// Supply indexed `.vlst.json` symbol table for `QF_UFBV` counterexample confirmation/fuzzing.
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
    /// Generate a behaviorally deduplicated Program IR v2 training corpus in pure Rust.
    GenCorpus(gen_corpus::GenCorpusArgs),
    /// Run the `manifold` Model Context Protocol (MCP) stdio JSON-RPC 2.0 server (`stdin` -> `stdout`).
    ServeMcp {
        /// Optional path to Safetensors decoder weights (`models/decoder_v1.safetensors`).
        #[arg(long)]
        weights: Option<PathBuf>,
        /// Optional path to Safetensors `SpecEncoder` weights (`models/spec_encoder_v1.safetensors`).
        #[arg(long)]
        encoder: Option<PathBuf>,
    },
    /// Verify a detached HMAC-SHA256 `.vcreceipt.json` against an external key and optional `.wasm`.
    VerifyReceipt {
        #[arg(short = 'r', long = "receipt")]
        receipt: PathBuf,
        #[arg(short = 'w', long = "wasm")]
        wasm: Option<PathBuf>,
        #[arg(long = "key-file")]
        key_file: Option<PathBuf>,
        #[arg(long)]
        json: bool,
    },
    /// Lift, superoptimize, formally verify via Z3/Wasmtime, and emit signed `.vcreceipt.json` certificates for exports in a `.wasm` module.
    CertifyWasm(certify::CertifyWasmArgs),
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

fn run_decode_z(args: &DecodeZArgs) -> Result<()> {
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

pub(crate) fn ensure_wasm_emit_size(wasm: &[u8]) -> Result<()> {
    anyhow::ensure!(
        wasm.len() <= MAX_WASM_BYTES,
        "lowered Wasm exceeds limit ({} bytes, max {})",
        wasm.len(),
        MAX_WASM_BYTES
    );
    Ok(())
}

pub(crate) fn read_bounded(path: &Path) -> Result<Vec<u8>> {
    oracle::read_bounded(path).with_context(|| format!("read {}", path.display()))
}

pub(crate) fn read_bounded_string(path: &Path) -> Result<String> {
    let bytes = read_bounded(path)?;
    String::from_utf8(bytes).with_context(|| format!("{} is not valid UTF-8", path.display()))
}

/// SHA-256 hex digest helper.
fn sha256_hex(bytes: &[u8]) -> String {
    let mut h = Sha256::new();
    h.update(bytes);
    hex::encode(h.finalize())
}

fn main() -> Result<()> {
    let cli = Cli::parse();
    let default_log = if matches!(cli.command, Command::ServeMcp { .. }) {
        "warn"
    } else {
        "info,egg=warn"
    };
    tracing_subscriber::fmt()
        .with_writer(std::io::stderr)
        .with_env_filter(
            EnvFilter::try_from_default_env().unwrap_or_else(|_| EnvFilter::new(default_log)),
        )
        .init();

    match cli.command {
        Command::DecodeZ { decode } => {
            run_decode_z(&decode)?;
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
        Command::Inspect { input, json } => diag_cmd::run_program_ir_inspect(&input, json)?,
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
        } => diag_cmd::run_agent_repair_cmd(diag_cmd::AgentRepairCliArgs {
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
        })?,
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
                let bytes = read_bounded(&wasm)?;
                isolate::run_isolated_subprocess(
                    &bytes,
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
        } => bench_cmd::run_bench(&manifest, guest_wall.wall_ms)?,
        Command::Eval {
            input,
            suite,
            task,
            json,
            guest_wall,
        } => bench_cmd::run_eval(&input, &suite, task.as_deref(), guest_wall.wall_ms, json)?,
        Command::Check {
            input,
            spec,
            manifest,
            export,
            fuel,
            json,
            guest_wall,
        } => bench_cmd::run_check(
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
            let orig_wasm_bytes = vc_lower_wasm::lower_module(&module).map_or(0, |w| w.len());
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
                        "lang": format!("{lang:?}").to_lowercase(),
                        "optimized": optimize,
                        "code": code,
                    }))?
                );
            } else {
                println!("{code}");
            }
        }
        Command::Synth(synth_args) => synth::run_synth(&synth_args)?,
        Command::Link(link_args) => link::run_link(link_args)?,
        Command::GenCorpus(gen_args) => gen_corpus::run_gen_corpus(&gen_args)?,
        Command::ServeMcp { weights, encoder } => {
            vc_manifold::run_mcp_stdio(vc_manifold::ManifoldConfig {
                weights_path: weights,
                encoder_path: encoder,
            })?;
        }
        Command::VerifyReceipt {
            receipt,
            wasm,
            key_file,
            json,
        } => {
            let rec = VerificationReceipt::load_json(&receipt)?;
            let key = resolve_receipt_key(key_file.as_deref(), false)?;
            let wasm_bytes = match wasm {
                Some(ref p) => Some(read_bounded(p)?),
                None => None,
            };
            rec.verify(&key, wasm_bytes.as_deref())?;
            if json {
                println!(
                    "{}",
                    serde_json::to_string_pretty(&serde_json::json!({
                        "ok": true,
                        "schema_version": rec.schema_version,
                        "wasm_sha256": rec.wasm_sha256,
                        "ir_sha256": rec.ir_sha256,
                        "formal_equivalent": rec.formal_equivalent,
                        "solver": rec.solver,
                        "hmac_sha256": rec.hmac_sha256,
                    }))?
                );
            } else {
                println!(
                    "VERIFIED receipt={} wasm={} equiv={:?}",
                    receipt.display(),
                    &rec.wasm_sha256[..12.min(rec.wasm_sha256.len())],
                    rec.formal_equivalent
                );
            }
        }
        Command::CertifyWasm(certify_args) => certify::run_certify_wasm(&certify_args)?,
    }

    Ok(())
}
