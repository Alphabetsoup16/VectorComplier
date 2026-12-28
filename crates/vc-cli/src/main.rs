mod bench_cmd;
mod diag_cmd;
mod gen_corpus;
mod isolate;
mod oracle;

use anyhow::{Context, Result};
use clap::{Args, Parser, Subcommand};
use sha2::{Digest, Sha256};
use std::fs;
use std::path::{Path, PathBuf};
use tracing_subscriber::EnvFilter;
use vc_link::{index_builtin_packs, LatentSymbolTable};
use vc_verify::{HostRegistry, MAX_WASM_BYTES};

pub(crate) const MAX_BENCH_CASES: usize = 10_000;

/// Guest wall-clock budget for Wasm invocation (shared by `run`, `check`, `bench`).
#[derive(Args, Clone, Copy)]
pub(crate) struct GuestWallClockArgs {
    /// Guest wall-clock budget per Wasm invocation (milliseconds). Omitted = no cap
    /// (backward compatible; use for trusted first-party Wasm only).
    #[arg(long)]
    wall_ms: Option<u64>,
}

#[derive(Parser)]
#[command(
    name = "vectorc",
    about = "VectorCompiler low-level Program IR compiler, Wasm runner, benchmark harness, and corpus/oracle engine",
    version
)]
struct Cli {
    #[command(subcommand)]
    command: Command,
}

#[derive(Subcommand)]
enum Command {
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
    /// Validate Program IR only; emit structured `VCIR_*` diagnostics (`--json`).
    Validate {
        #[arg(short = 'i', long)]
        input: PathBuf,
        #[arg(long)]
        json: bool,
    },
    /// Validate `.vcir` and print a structured summary.
    Inspect {
        #[arg(short = 'i', long)]
        input: PathBuf,
        /// Emit machine-readable JSON summary on stdout (after validation).
        #[arg(long)]
        json: bool,
    },
    /// Print lowercase SHA-256 hex digest of a bounded file (`.vcir`, `.wasm`, etc.).
    Digest {
        #[arg(short = 'i', long)]
        input: PathBuf,
    },
    /// Validate, compile once, and run spec cases in-process (training / eval hot path).
    Check {
        #[arg(short = 'i', long)]
        input: PathBuf,
        /// Behavioral spec JSON (`cases` only).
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
    /// Score a `.vcir` against a `VectorBench` suite (training validation oracle).
    Eval {
        #[arg(short = 'i', long)]
        input: PathBuf,
        /// Suite index JSON (`benchmarks/vectorbench_v0/suite.json`).
        #[arg(long)]
        suite: PathBuf,
        /// Run only this `task_id` from the suite.
        #[arg(long)]
        task: Option<String>,
        /// Machine-readable JSON on stdout.
        #[arg(long)]
        json: bool,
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
    /// Persistent NDJSON oracle daemon for fast batch token/IR evaluation (stdin -> stdout).
    ServeOracle {
        #[command(flatten)]
        guest_wall: GuestWallClockArgs,
    },
    /// Generate a behaviorally deduplicated Program IR v2 training corpus in pure Rust.
    GenCorpus(gen_corpus::GenCorpusArgs),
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

fn load_host_registry(
    table_path: Option<&Path>,
    include_builtin: bool,
    fuel: u64,
) -> Result<HostRegistry> {
    let mut table = match table_path {
        Some(p) => LatentSymbolTable::load_json(p)?,
        None => LatentSymbolTable::new(),
    };
    if include_builtin {
        index_builtin_packs(&mut table, None)?;
    }
    let base_dir = table_path.and_then(Path::parent);
    table.build_host_registry(base_dir, fuel)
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

fn sha256_hex(bytes: &[u8]) -> String {
    let mut h = Sha256::new();
    h.update(bytes);
    hex::encode(h.finalize())
}

fn main() -> Result<()> {
    let cli = Cli::parse();
    tracing_subscriber::fmt()
        .with_writer(std::io::stderr)
        .with_env_filter(
            EnvFilter::try_from_default_env().unwrap_or_else(|_| EnvFilter::new("info,egg=warn")),
        )
        .init();

    match cli.command {
        Command::Compile {
            input,
            output,
            print_digest,
        } => {
            let bytes = read_bounded(&input)?;
            let module = vc_ir::Module::parse_json_slice(&bytes)
                .with_context(|| format!("parse Program IR {}", input.display()))?;
            let wasm = vc_lower_wasm::lower_module(&module)?;
            ensure_wasm_emit_size(&wasm)?;
            fs::write(&output, &wasm).with_context(|| format!("write {}", output.display()))?;
            tracing::info!(out = %output.display(), "wrote Wasm module");
            if print_digest {
                println!("{}", sha256_hex(&wasm));
            }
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
                let bytes = read_bounded(&wasm)?;
                let status = isolate::run_isolated_subprocess(
                    &bytes,
                    &export,
                    fuel,
                    &args,
                    expect,
                    isolate_timeout_ms,
                    max_wall_ms,
                )?;
                if !status.success() {
                    std::process::exit(status.code().unwrap_or(1));
                }
                tracing::info!(export, fuel, isolate_timeout_ms, "isolated wasm finished");
            } else {
                let bytes = read_bounded(&wasm)?;
                let got = if link_builtin || link_table.is_some() {
                    let registry = load_host_registry(link_table.as_deref(), link_builtin, fuel)?;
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
        Command::Validate { input, json } => {
            let bytes = read_bounded(&input)?;
            diag_cmd::run_validate(&input, &bytes, json)?;
        }
        Command::Inspect { input, json } => diag_cmd::run_program_ir_inspect(&input, json)?,
        Command::Digest { input } => {
            let bytes = read_bounded(&input)?;
            println!("{}", sha256_hex(&bytes));
        }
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
        Command::Eval {
            input,
            suite,
            task,
            json,
            guest_wall,
        } => bench_cmd::run_eval(&input, &suite, task.as_deref(), guest_wall.wall_ms, json)?,
        Command::Bench {
            manifest,
            guest_wall,
        } => bench_cmd::run_bench(&manifest, guest_wall.wall_ms)?,
        Command::ServeOracle { guest_wall } => {
            oracle::run_serve_oracle(guest_wall.wall_ms)?;
        }
        Command::GenCorpus(gen_args) => gen_corpus::run_gen_corpus(&gen_args)?,
    }

    Ok(())
}
