//! Post-link whole-module `.wasm` superoptimization and formal Z3 certification (`vectorc certify-wasm`).

use std::fs;
use std::path::{Path, PathBuf};

use anyhow::{bail, ensure, Context, Result};
use clap::Args;
use serde::Serialize;
use vc_ir::instr_tree_node_count;
use vc_lower_wasm::{lift_wasm_function, list_wasm_exports, lower_module};
use vc_refine::{superoptimize_module, EGraphConfig};
use vc_smt::{check_equivalence_with_host, equivalence_query_smtlib, SolverBackend};
use vc_verify::{
    resolve_receipt_key, sha256_hex, CompileLimits, CompiledModule, ReceiptPolicy,
    VerificationReceipt, WasmPolicy, RECEIPT_SCHEMA_VERSION,
};

use crate::{read_bounded, SolverBackendCli};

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

#[derive(Clone, Debug, Serialize)]
pub struct ExportCertReport {
    pub export: String,
    pub status: String,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub orig_instrs: Option<usize>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub opt_instrs: Option<usize>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub opt_wasm_bytes: Option<usize>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub equivalent: Option<bool>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub proven_formal: Option<bool>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub solver: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub wasm_sha256: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub ir_sha256: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub receipt_path: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub reason: Option<String>,
}

#[derive(Clone, Debug, Serialize)]
pub struct CertifyWasmSummary {
    pub ok: bool,
    pub input_path: String,
    pub input_sha256: String,
    pub input_bytes: usize,
    pub total_targets: usize,
    pub certified: usize,
    pub formal_proven: usize,
    pub skipped: usize,
    pub failed: usize,
    pub exports: Vec<ExportCertReport>,
}

fn safe_file_stem(name: &str) -> String {
    let s: String = name
        .chars()
        .map(|c| {
            if c.is_ascii_alphanumeric() || c == '_' || c == '-' {
                c
            } else {
                '_'
            }
        })
        .collect();
    if s.is_empty() {
        "export".to_string()
    } else {
        s
    }
}

fn skipped_report(export: String, reason: String) -> ExportCertReport {
    ExportCertReport {
        export,
        status: "skipped".to_string(),
        orig_instrs: None,
        opt_instrs: None,
        opt_wasm_bytes: None,
        equivalent: None,
        proven_formal: None,
        solver: None,
        wasm_sha256: None,
        ir_sha256: None,
        receipt_path: None,
        reason: Some(reason),
    }
}

pub fn run_certify_wasm(args: &CertifyWasmArgs) -> Result<()> {
    if args.receipts && args.out_dir.is_none() {
        bail!("`--receipts` requires `--out-dir` so certified `.wasm` and `.vcreceipt.json` artifacts can be emitted together");
    }

    let raw_wasm = read_bounded(&args.input)?;
    let input_sha256 = sha256_hex(&raw_wasm);
    let all_module_exports = list_wasm_exports(&raw_wasm)?;
    ensure!(
        !all_module_exports.is_empty(),
        "Wasm module `{}` declares no exported functions",
        args.input.display()
    );

    let targets: Vec<String> = if !args.exports.is_empty() {
        args.exports.clone()
    } else if args.all_exports {
        all_module_exports
    } else {
        vec![all_module_exports[0].clone()]
    };

    if let Some(dir) = &args.out_dir {
        fs::create_dir_all(dir)
            .with_context(|| format!("create output directory `{}`", dir.display()))?;
    }

    let signing_key = if args.receipts {
        Some(resolve_receipt_key(args.key_file.as_deref(), true)?)
    } else {
        None
    };

    let solver: SolverBackend = args.solver.into();
    let mut reports = Vec::with_capacity(targets.len());
    let mut certified = 0usize;
    let mut formal_proven = 0usize;
    let mut skipped = 0usize;
    let mut failed = 0usize;

    for export_name in targets {
        let lifted = match lift_wasm_function(&raw_wasm, Some(&export_name)) {
            Ok(m) => m,
            Err(e) => {
                skipped += 1;
                reports.push(skipped_report(export_name, format!("lift skipped: {e:#}")));
                continue;
            }
        };

        let orig_instrs = instr_tree_node_count(&lifted.func.body);
        let opt = match superoptimize_module(&lifted, EGraphConfig::default()) {
            Ok(r) => r,
            Err(e) => {
                skipped += 1;
                reports.push(skipped_report(
                    export_name,
                    format!("superopt skipped: {e:#}"),
                ));
                continue;
            }
        };

        let eq = match check_equivalence_with_host(&lifted, &opt.module, solver, None) {
            Ok(r) => r,
            Err(e) => {
                skipped += 1;
                reports.push(skipped_report(
                    export_name,
                    format!("equivalence check skipped: {e:#}"),
                ));
                continue;
            }
        };

        let opt_wasm = lower_module(&opt.module)?;
        let policy = WasmPolicy {
            allow_imports: !opt.module.imports.is_empty(),
            allow_memory: opt.module.memory_pages.is_some(),
            allow_tables: false,
        };
        CompiledModule::new_with_policy(&opt_wasm, policy, CompileLimits::default()).with_context(
            || format!("Wasmtime verify failed for certified export `{export_name}`"),
        )?;

        let ir_bytes = serde_json::to_vec_pretty(&opt.module)?;
        let wasm_sha = sha256_hex(&opt_wasm);
        let ir_sha = sha256_hex(&ir_bytes);

        let mut receipt_path_str: Option<String> = None;
        if let Some(dir) = &args.out_dir {
            let stem = safe_file_stem(&export_name);
            let vcir_path = dir.join(format!("{stem}.vcir"));
            let wasm_path = dir.join(format!("{stem}.wasm"));
            fs::write(
                &vcir_path,
                format!("{}\n", String::from_utf8_lossy(&ir_bytes)),
            )?;
            fs::write(&wasm_path, &opt_wasm)?;

            if let Some(ref key) = signing_key {
                if eq.equivalent && eq.proven_formal {
                    let smt2_sha = equivalence_query_smtlib(&lifted, &opt.module)
                        .ok()
                        .map(|q| sha256_hex(q.as_bytes()));
                    let spec_bytes = serde_json::to_vec(&lifted)?;
                    let rec_path = dir.join(format!("{stem}.vcreceipt.json"));
                    let mut receipt = VerificationReceipt {
                        schema_version: RECEIPT_SCHEMA_VERSION,
                        tool_version: env!("CARGO_PKG_VERSION").to_string(),
                        timestamp_unix: VerificationReceipt::now_unix(),
                        wasm_sha256: wasm_sha.clone(),
                        ir_sha256: sha256_hex(&serde_json::to_vec(&opt.module)?),
                        spec_ir_sha256: Some(sha256_hex(&spec_bytes)),
                        smt2_sha256: smt2_sha,
                        formal_equivalent: Some(eq.proven_formal),
                        solver: Some(eq.solver.clone()),
                        cases_passed: 0,
                        cases_total: 0,
                        wasm_policy: ReceiptPolicy {
                            allow_imports: !opt.module.imports.is_empty(),
                            allow_memory: opt.module.memory_pages.is_some(),
                            fuel: args.fuel,
                        },
                        hmac_sha256: None,
                    };
                    receipt.sign(key)?;
                    receipt.save_json(&rec_path)?;
                    receipt_path_str = Some(rec_path.display().to_string());
                }
            }
        }

        if eq.equivalent {
            certified += 1;
            if eq.proven_formal {
                formal_proven += 1;
            }
        } else {
            failed += 1;
        }

        reports.push(ExportCertReport {
            export: export_name,
            status: if eq.equivalent {
                "certified".to_string()
            } else {
                "failed".to_string()
            },
            orig_instrs: Some(orig_instrs),
            opt_instrs: Some(opt.opt_instrs),
            opt_wasm_bytes: Some(opt_wasm.len()),
            equivalent: Some(eq.equivalent),
            proven_formal: Some(eq.proven_formal),
            solver: Some(eq.solver),
            wasm_sha256: Some(wasm_sha),
            ir_sha256: Some(ir_sha),
            receipt_path: receipt_path_str,
            reason: None,
        });
    }

    let ok = failed == 0 && (certified > 0 || args.all_exports);
    let summary = CertifyWasmSummary {
        ok,
        input_path: Path::new(&args.input).display().to_string(),
        input_sha256,
        input_bytes: raw_wasm.len(),
        total_targets: reports.len(),
        certified,
        formal_proven,
        skipped,
        failed,
        exports: reports,
    };

    if args.json {
        println!("{}", serde_json::to_string_pretty(&summary)?);
    } else {
        println!(
            "CERTIFY {}: {certified}/{} certified ({formal_proven} formal Z3, {skipped} skipped, {failed} failed)",
            args.input.display(),
            summary.total_targets
        );
    }

    ensure!(
        failed == 0,
        "whole-module certification failed for {failed} export(s)"
    );
    if !args.all_exports {
        ensure!(
            certified > 0,
            "no target exports could be certified in `{}`",
            args.input.display()
        );
    }
    Ok(())
}
