//! Post-link whole-module `.wasm` superoptimization and formal Z3 certification (`vectorc certify-wasm`).

use std::path::PathBuf;

use anyhow::{ensure, Result};
use clap::Args;
use vc_manifold::certify::{certify_wasm_file, CertifyWasmConfig};

use crate::SolverBackendCli;

#[derive(Args)]
pub struct CertifyWasmArgs {
    /// Input core WebAssembly module (`.wasm`).
    #[arg(short = 'i', long)]
    pub input: PathBuf,
    /// Specific exported function(s) to certify (repeatable).
    #[arg(long = "export")]
    pub exports: Vec<String>,
    /// Certify every function export declared in the module (skipping unsupported exports gracefully).
    #[arg(long = "all-exports")]
    pub all_exports: bool,
    /// Output directory for certified `<export>.{vcir,wasm,vcreceipt.json}` artifacts.
    #[arg(short = 'o', long = "out-dir")]
    pub out_dir: Option<PathBuf>,
    /// Equivalence solver backend (`auto`, `z3`, `bitwuzla`, `fuzz`).
    #[arg(long, value_enum, default_value_t = SolverBackendCli::Auto)]
    pub solver: SolverBackendCli,
    /// Emit fail-closed HMAC-SHA256 `.vcreceipt.json` certificates for formally proven exports (requires `--out-dir`).
    #[arg(long)]
    pub receipts: bool,
    /// Optional HMAC receipt signing key file path (defaults to `VECTORC_RECEIPT_KEY_FILE` or `~/.config/vectorcompiler/receipt.key`).
    #[arg(long = "key-file")]
    pub key_file: Option<PathBuf>,
    /// Execution fuel policy recorded into generated receipts.
    #[arg(long, default_value_t = 100_000)]
    pub fuel: u64,
    /// Emit machine-readable JSON report on stdout.
    #[arg(long)]
    pub json: bool,
}

pub fn run_certify_wasm(args: &CertifyWasmArgs) -> Result<()> {
    let summary = certify_wasm_file(&CertifyWasmConfig {
        input: args.input.clone(),
        exports: args.exports.clone(),
        all_exports: args.all_exports,
        out_dir: args.out_dir.clone(),
        solver: args.solver.into(),
        receipts: args.receipts,
        key_file: args.key_file.clone(),
        fuel: args.fuel,
    })?;

    if args.json {
        println!("{}", serde_json::to_string_pretty(&summary)?);
    } else {
        println!(
            "CERTIFY {}: {}/{} certified ({} formal Z3, {} skipped, {} failed)",
            args.input.display(),
            summary.certified,
            summary.total_targets,
            summary.formal_proven,
            summary.skipped,
            summary.failed,
        );
    }

    ensure!(
        summary.failed == 0,
        "whole-module certification failed for {} export(s)",
        summary.failed
    );
    if !args.all_exports {
        ensure!(
            summary.certified > 0,
            "no target exports could be certified in `{}`",
            args.input.display()
        );
    }
    Ok(())
}
