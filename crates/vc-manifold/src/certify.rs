//! Shared whole-module `.wasm` superoptimization and formal Z3 certification (`certify_wasm_file`).

use std::fs;
use std::path::{Path, PathBuf};

use anyhow::{bail, ensure, Context, Result};
use serde::Serialize;
use vc_ir::{instr_tree_node_count, Module, ValType};
use vc_lower_wasm::{lift_wasm_function, list_wasm_exports, lower_module};
use vc_refine::{superoptimize_module, EGraphConfig};
use vc_smt::{check_equivalence_with_host, equivalence_query_smtlib, SolverBackend};
use vc_verify::{
    resolve_ed25519_signing_key, resolve_receipt_key, sha256_hex, CompileLimits, CompiledModule,
    DsseEnvelope, HostRegistry, Limits, ReceiptPolicy, VerificationReceipt, WasmPolicy, WasmScalar,
    WasmTrap, MAX_WASM_BYTES, RECEIPT_SCHEMA_VERSION,
};

#[derive(Clone, Debug)]
pub struct CertifyWasmConfig {
    pub input: PathBuf,
    pub exports: Vec<String>,
    pub all_exports: bool,
    pub out_dir: Option<PathBuf>,
    pub solver: SolverBackend,
    pub receipts: bool,
    pub key_file: Option<PathBuf>,
    pub signing_key_file: Option<PathBuf>,
    pub fuel: u64,
    pub verify_probes: bool,
}

/// Frozen 16-probe behavioral and Wasmtime fuel verification report.
#[derive(Clone, Debug, Serialize)]
pub struct ProbeFirewallReport {
    pub passed: bool,
    pub probes_inconclusive: usize,
    pub probes_run: usize,
    pub probes_agreed: usize,
    pub probes_trapped: usize,
    pub orig_fuel_total: u64,
    pub opt_fuel_total: u64,
    pub fuel_ratio: f64,
    pub orig_bytes: usize,
    pub opt_bytes: usize,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub first_mismatch: Option<String>,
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
    pub proof_scope: Option<&'static str>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub wasm_sha256: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub ir_sha256: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub receipt_path: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub reason: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub firewall: Option<ProbeFirewallReport>,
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
        proof_scope: None,
        wasm_sha256: None,
        ir_sha256: None,
        receipt_path: None,
        reason: Some(reason),
        firewall: None,
    }
}

fn probe_scalar_bits(v: &WasmScalar) -> u64 {
    match v {
        WasmScalar::I32(x) => u64::from(*x as u32),
        WasmScalar::I64(x) => *x as u64,
        WasmScalar::F32(x) => u64::from(if x.is_nan() { 0x7fc0_0000 } else { x.to_bits() }),
        WasmScalar::F64(x) => {
            if x.is_nan() {
                0x7ff8_0000_0000_0000
            } else {
                x.to_bits()
            }
        }
    }
}

fn build_probe_inputs(
    orig_mod: &Module,
    count: usize,
) -> (Vec<Vec<WasmScalar>>, Option<Vec<Vec<u8>>>) {
    const I32_PROBES: [i32; 16] = [
        0,
        1,
        -1,
        7,
        -17,
        255,
        -256,
        1024,
        65_535,
        -3,
        42,
        -999,
        131_071,
        i32::MAX,
        i32::MIN,
        9,
    ];
    const I64_PROBES: [i64; 16] = [
        0,
        1,
        -1,
        7,
        -17,
        255,
        -256,
        1024,
        1_000_000_007,
        -99,
        123_456_789,
        2_147_483_660,
        -42,
        65_535,
        i64::MAX / 2,
        i64::MIN / 2,
    ];
    const F32_PROBES: [f32; 16] = [
        0.0, 1.0, -1.0, 1.5, -2.5, 3.25, -0.5, 7.0, 12.5, -1.25, 0.125, -8.0, 100.25, -42.5, 0.5,
        2.0,
    ];
    const MEM_WORDS: [i32; 16] = [5, -9, 12, 3, 7, -4, 1, 2, 19, -8, 100, 0, -1, 16, 42, -31];

    let has_memory = orig_mod.memory_pages.is_some();
    let mut arg_rows = Vec::with_capacity(count);
    let mut mem_rows = has_memory.then(|| Vec::with_capacity(count));
    for p_idx in 0..count {
        let mut args = Vec::with_capacity(orig_mod.func.sig.params.len());
        for (slot, &vt) in orig_mod.func.sig.params.iter().enumerate() {
            let pick = (p_idx + slot * 3) % 16;
            args.push(match vt {
                ValType::I32 => WasmScalar::I32(I32_PROBES[pick]),
                ValType::I64 => WasmScalar::I64(I64_PROBES[pick]),
                ValType::F32 => WasmScalar::F32(F32_PROBES[pick]),
                ValType::F64 => WasmScalar::F64(f64::from(F32_PROBES[pick])),
            });
        }
        arg_rows.push(args);
        if let Some(ref mut mvec) = mem_rows {
            let mut mem = Vec::with_capacity(64);
            let p_i32 = i32::try_from(p_idx).unwrap_or(0);
            for (w_idx, &w) in MEM_WORDS
                .iter()
                .enumerate()
                .take(if p_idx == 0 { 0 } else { 16 })
            {
                let w_i32 = i32::try_from(w_idx).unwrap_or(0);
                let mixed = w.wrapping_add(p_i32.wrapping_mul(w_i32 + 1));
                mem.extend_from_slice(&mixed.to_le_bytes());
            }
            mvec.push(mem);
        }
    }
    (arg_rows, mem_rows)
}

enum ProbeObservation {
    Return(u64, Vec<u8>, u64),
    Trap(WasmTrap, Vec<u8>),
    Limit,
}

fn eval_firewall_probe(
    compiled: &CompiledModule,
    export_name: &str,
    args: &[WasmScalar],
    init_mem: Option<&[u8]>,
    read_len: usize,
    limits: Limits,
    registry: Option<&HostRegistry>,
) -> Result<ProbeObservation> {
    let (result, used, memory) = if let Some(mem) = init_mem {
        compiled.invoke_scalar_with_memory_probe(
            export_name,
            args,
            mem,
            read_len,
            limits,
            registry,
        )?
    } else {
        let result =
            compiled.invoke_scalar_return_with_fuel_used(export_name, args, limits, registry);
        let used = result.as_ref().map_or(0, |(_, used)| *used);
        (result.map(|(value, _)| value), used, Vec::new())
    };
    match result {
        Ok(val) => Ok(ProbeObservation::Return(
            probe_scalar_bits(&val),
            memory,
            used,
        )),
        Err(error) => match error.downcast_ref::<WasmTrap>() {
            Some(WasmTrap::OutOfFuel | WasmTrap::Interrupt) => Ok(ProbeObservation::Limit),
            Some(trap) => Ok(ProbeObservation::Trap(*trap, memory)),
            None => Err(error),
        },
    }
}

/// Run frozen 16-probe original-first behavioral firewall verification & fuel/size comparison.
pub fn run_probe_firewall(
    orig_mod: &Module,
    orig_wasm: &[u8],
    opt_wasm: &[u8],
    export_name: &str,
    fuel: u64,
    registry: Option<&HostRegistry>,
) -> Result<ProbeFirewallReport> {
    use ProbeObservation::{Limit, Return, Trap};

    const PROBES_RUN: usize = 16;
    ensure!(
        orig_mod.func.sig.results.len() == 1,
        "behavioral firewall requires single-result export (got {})",
        orig_mod.func.sig.results.len()
    );
    let policy = WasmPolicy {
        allow_imports: !orig_mod.imports.is_empty(),
        allow_memory: orig_mod.memory_pages.is_some(),
        allow_tables: false,
    };
    let c_orig = CompiledModule::new_for_source_probe(
        orig_wasm,
        WasmPolicy {
            allow_memory: true,
            ..policy
        },
        CompileLimits::default(),
        registry,
    )?;
    let c_opt = match registry {
        Some(reg) => {
            CompiledModule::new_with_host(opt_wasm, policy, CompileLimits::default(), reg)?
        }
        None => CompiledModule::new_with_policy(opt_wasm, policy, CompileLimits::default())?,
    };
    let (arg_rows, mut mem_rows) = build_probe_inputs(orig_mod, PROBES_RUN);
    // Wasm with private memory has no host-visible contents to seed or compare.
    if !c_orig.has_memory() {
        mem_rows = None;
    }
    let read_len = orig_mod.memory_pages.unwrap_or(0) as usize * 65_536;
    let lim = Limits {
        fuel: fuel.max(1),
        max_wall_ms: None,
    };

    // Freeze baseline outputs and fuel counts on the original binary first.
    let mut frozen = Vec::with_capacity(PROBES_RUN);
    for (p_idx, args) in arg_rows.iter().enumerate() {
        let imem = mem_rows.as_ref().map(|rows| rows[p_idx].as_slice());
        frozen.push(
            eval_firewall_probe(&c_orig, export_name, args, imem, read_len, lim, registry)
                .with_context(|| format!("execute original probe {p_idx}"))?,
        );
    }

    let mut probes_agreed = 0usize;
    let mut probes_trapped = 0usize;
    let mut probes_inconclusive = 0usize;
    let mut orig_fuel_total = 0u64;
    let mut opt_fuel_total = 0u64;
    let mut first_mismatch = None;

    for (p_idx, (args, base)) in arg_rows.iter().zip(frozen).enumerate() {
        let imem = mem_rows.as_ref().map(|rows| rows[p_idx].as_slice());
        let candidate =
            eval_firewall_probe(&c_opt, export_name, args, imem, read_len, lim, registry)
                .with_context(|| format!("execute optimized probe {p_idx}"))?;
        let mismatch = match (base, candidate) {
            (Return(ov, om, of), Return(pv, pm, pf)) if ov == pv && om == pm => {
                probes_agreed += 1;
                orig_fuel_total += of;
                opt_fuel_total += pf;
                None
            }
            (Trap(original, om), Trap(optimized, pm)) if original == optimized && om == pm => {
                probes_trapped += 1;
                None
            }
            (Limit, _) | (_, Limit) => {
                probes_inconclusive += 1;
                None
            }
            (Return(ov, om, _), Return(pv, pm, _)) => Some(format!(
                "output mismatch orig={ov:#x} opt={pv:#x} mem_eq={}",
                om == pm
            )),
            (Return(value, _, _), Trap(trap, _)) => Some(format!(
                "orig returned {value:#x} but optimized trapped: {trap}"
            )),
            (Trap(trap, _), Return(value, _, _)) => Some(format!(
                "orig trapped: {trap}, but optimized returned {value:#x}"
            )),
            (Trap(original, om), Trap(optimized, pm)) => Some(format!(
                "trap mismatch orig={original} opt={optimized} mem_eq={}",
                om == pm
            )),
        };
        if let Some(mismatch) = mismatch {
            first_mismatch.get_or_insert_with(|| format!("probe {p_idx}: {mismatch}"));
        }
    }

    let orig_f = f64::from(u32::try_from(orig_fuel_total).unwrap_or(u32::MAX)).max(1.0);
    let opt_f = f64::from(u32::try_from(opt_fuel_total).unwrap_or(u32::MAX));
    let fuel_ratio = ((opt_f / orig_f) * 10_000.0).round() / 10_000.0;
    let passed = first_mismatch.is_none() && probes_agreed + probes_trapped > 0;
    if !passed && first_mismatch.is_none() {
        first_mismatch = Some("all probes exceeded an execution limit".to_owned());
    }

    Ok(ProbeFirewallReport {
        passed,
        probes_inconclusive,
        probes_run: PROBES_RUN,
        probes_agreed,
        probes_trapped,
        orig_fuel_total,
        opt_fuel_total,
        fuel_ratio,
        orig_bytes: orig_wasm.len(),
        opt_bytes: opt_wasm.len(),
        first_mismatch,
    })
}

fn read_bounded_wasm(path: &Path) -> Result<Vec<u8>> {
    use std::io::Read;
    let file = fs::File::open(path).with_context(|| format!("open {}", path.display()))?;
    let mut buf = Vec::new();
    let limit = (MAX_WASM_BYTES as u64).saturating_add(1);
    file.take(limit)
        .read_to_end(&mut buf)
        .with_context(|| format!("read {}", path.display()))?;
    ensure!(
        buf.len() <= MAX_WASM_BYTES,
        "input `{}` exceeds {MAX_WASM_BYTES} byte limit",
        path.display()
    );
    Ok(buf)
}

/// Superoptimize and formally certify exported functions of a `.wasm` binary.
pub fn certify_wasm_file(cfg: &CertifyWasmConfig) -> Result<CertifyWasmSummary> {
    if cfg.receipts && cfg.out_dir.is_none() {
        bail!("`receipts` requires `out_dir` so certified `.wasm` and `.vcreceipt.json` artifacts can be emitted together");
    }

    let raw_wasm = read_bounded_wasm(&cfg.input)?;
    let input_sha256 = sha256_hex(&raw_wasm);
    let all_module_exports = list_wasm_exports(&raw_wasm)?;
    ensure!(
        !all_module_exports.is_empty(),
        "Wasm module `{}` declares no exported functions",
        cfg.input.display()
    );

    let targets: Vec<String> = if !cfg.exports.is_empty() {
        cfg.exports.clone()
    } else if cfg.all_exports {
        all_module_exports
    } else {
        vec![all_module_exports[0].clone()]
    };

    if let Some(dir) = &cfg.out_dir {
        fs::create_dir_all(dir)
            .with_context(|| format!("create output directory `{}`", dir.display()))?;
    }

    let dsse_signing_key = if cfg.receipts {
        resolve_ed25519_signing_key(cfg.signing_key_file.as_deref())?
    } else {
        None
    };
    let signing_key = if cfg.receipts && dsse_signing_key.is_none() {
        Some(resolve_receipt_key(cfg.key_file.as_deref(), true)?)
    } else {
        None
    };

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

        let (mut opt_module, mut opt_instrs) = (opt.module, opt.opt_instrs);
        let initial_eq = check_equivalence_with_host(&lifted, &opt_module, cfg.solver, None);
        let eq = match initial_eq {
            Ok(r) if r.equivalent && r.proven_formal => r,
            Ok(_) | Err(_) if opt_module != lifted => {
                // Fail-closed: discard any unverified rewrite on large kernels and
                // certify the lifted module directly if formal equivalence holds.
                opt_module = lifted.clone();
                opt_instrs = orig_instrs;
                match check_equivalence_with_host(&lifted, &opt_module, cfg.solver, None) {
                    Ok(r) => r,
                    Err(e) => {
                        skipped += 1;
                        reports.push(skipped_report(
                            export_name,
                            format!("equivalence check skipped: {e:#}"),
                        ));
                        continue;
                    }
                }
            }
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

        let opt_wasm = lower_module(&opt_module)?;
        let policy = WasmPolicy {
            allow_imports: !opt_module.imports.is_empty(),
            allow_memory: opt_module.memory_pages.is_some(),
            allow_tables: false,
        };
        CompiledModule::new_with_policy(&opt_wasm, policy, CompileLimits::default()).with_context(
            || format!("Wasmtime verify failed for certified export `{export_name}`"),
        )?;

        let firewall_report =
            if cfg.verify_probes && lifted.func.sig.results.len() == 1 && lifted.imports.is_empty()
            {
                Some(run_probe_firewall(
                    &lifted,
                    &raw_wasm,
                    &opt_wasm,
                    &export_name,
                    cfg.fuel,
                    None,
                )?)
            } else {
                None
            };
        let fw_passed = firewall_report.as_ref().is_none_or(|fw| fw.passed);
        let export_ok = eq.equivalent && fw_passed;

        let ir_bytes = serde_json::to_vec_pretty(&opt_module)?;
        let wasm_sha = sha256_hex(&opt_wasm);
        let ir_sha = sha256_hex(&ir_bytes);

        let mut receipt_path_str: Option<String> = None;
        if let Some(dir) = cfg.out_dir.as_ref().filter(|_| export_ok) {
            let stem = safe_file_stem(&export_name);
            let vcir_path = dir.join(format!("{stem}.vcir"));
            let wasm_path = dir.join(format!("{stem}.wasm"));
            fs::write(
                &vcir_path,
                format!("{}\n", String::from_utf8_lossy(&ir_bytes)),
            )?;
            fs::write(&wasm_path, &opt_wasm)?;

            if (dsse_signing_key.is_some() || signing_key.is_some())
                && export_ok
                && eq.proven_formal
            {
                let smt2_sha = equivalence_query_smtlib(&lifted, &opt_module)
                    .ok()
                    .map(|q| sha256_hex(q.as_bytes()));
                let spec_bytes = serde_json::to_vec(&lifted)?;
                let rec_path = dir.join(format!("{stem}.vcreceipt.json"));
                let mut receipt = VerificationReceipt {
                    schema_version: RECEIPT_SCHEMA_VERSION,
                    tool_version: env!("CARGO_PKG_VERSION").to_string(),
                    timestamp_unix: VerificationReceipt::now_unix(),
                    wasm_sha256: wasm_sha.clone(),
                    ir_sha256: sha256_hex(&serde_json::to_vec(&opt_module)?),
                    spec_ir_sha256: Some(sha256_hex(&spec_bytes)),
                    smt2_sha256: smt2_sha,
                    formal_equivalent: Some(eq.proven_formal),
                    solver: Some(eq.solver.clone()),
                    cases_passed: 0,
                    cases_total: 0,
                    wasm_policy: ReceiptPolicy {
                        allow_imports: !opt_module.imports.is_empty(),
                        allow_memory: opt_module.memory_pages.is_some(),
                        fuel: cfg.fuel,
                    },
                    hmac_sha256: None,
                };
                if let Some(ref sk) = dsse_signing_key {
                    let env = DsseEnvelope::sign_receipt_ed25519(&receipt, sk)?;
                    env.save_json(&rec_path)?;
                } else if let Some(ref key) = signing_key {
                    receipt.sign(key)?;
                    receipt.save_json(&rec_path)?;
                }
                receipt_path_str = Some(rec_path.display().to_string());
            }
        }

        if export_ok {
            certified += 1;
            if eq.proven_formal {
                formal_proven += 1;
            }
        } else {
            failed += 1;
        }

        let fw_reason = firewall_report
            .as_ref()
            .filter(|fw| !fw.passed)
            .and_then(|fw| fw.first_mismatch.clone());
        reports.push(ExportCertReport {
            export: export_name,
            status: if export_ok {
                "certified".to_string()
            } else {
                "failed".to_string()
            },
            orig_instrs: Some(orig_instrs),
            opt_instrs: Some(opt_instrs),
            opt_wasm_bytes: Some(opt_wasm.len()),
            equivalent: Some(eq.equivalent),
            proven_formal: Some(eq.proven_formal),
            solver: Some(eq.solver),
            proof_scope: eq.proven_formal.then_some("lifted_ir"),
            wasm_sha256: Some(wasm_sha),
            ir_sha256: Some(ir_sha),
            receipt_path: receipt_path_str,
            reason: fw_reason,
            firewall: firewall_report,
        });
    }

    let ok = failed == 0 && (certified > 0 || cfg.all_exports);
    Ok(CertifyWasmSummary {
        ok,
        input_path: cfg.input.display().to_string(),
        input_sha256,
        input_bytes: raw_wasm.len(),
        total_targets: reports.len(),
        certified,
        formal_proven,
        skipped,
        failed,
        exports: reports,
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use vc_ir::parse_token_shorthand;

    #[test]
    fn superopt_compares_source_wasm_and_declines_unsupported_initialization() {
        use crate::{ManifoldConfig, ManifoldEngine};
        use serde_json::json;

        // Independently encoded core Wasm: (memory 1), data "A" at 0, run loads byte 0.
        const DATA: &[u8] = b"\0asm\x01\0\0\0\x01\x05\x01\x60\0\x01\x7f\x03\x02\x01\0\x05\x03\x01\0\x01\x07\x07\x01\x03run\0\0\x0a\x09\x01\x07\0\x41\0\x2d\0\0\x0b\x0b\x07\x01\0\x41\0\x0b\x01A";

        // Same load from zero pages, which always traps.
        const ZERO: &[u8] = b"\0asm\x01\0\0\0\x01\x05\x01\x60\0\x01\x7f\x03\x02\x01\0\x05\x03\x01\0\0\x07\x07\x01\x03run\0\0\x0a\x09\x01\x07\0\x41\0\x2d\0\0\x0b";

        // Void start writes 65 to byte zero. The other function exports the same load.
        const START: &[u8] = b"\0asm\x01\0\0\0\x01\x08\x02\x60\0\0\x60\0\x01\x7f\x03\x03\x02\0\x01\x05\x03\x01\0\x01\x07\x07\x01\x03run\0\x01\x08\x01\0\x0a\x14\x02\x0a\0\x41\0\x41\xc1\0\x3a\0\0\x0b\x07\0\x41\0\x2d\0\0\x0b";

        // An unused, private global and two exports returning different constants.
        const SUPPORTED: &[u8] = b"\0asm\x01\0\0\0\x01\x05\x01\x60\0\x01\x7f\x03\x03\x02\0\0\x06\x06\x01\x7f\x01\x41\0\x0b\x07\x12\x02\x05first\0\0\x06second\0\x01\x0a\x0b\x02\x04\0\x41\x07\x0b\x04\0\x41\x09\x0b";

        let input =
            std::env::temp_dir().join(format!("vc-source-probe-{}.wasm", std::process::id()));
        let output = input.with_extension("output.wasm");
        let engine = ManifoldEngine::new(ManifoldConfig::default());

        for (wasm, message) in [
            (DATA, "active Wasm data"),
            (START, "Wasm start functions"),
            (ZERO, "zero-page Wasm memory"),
        ] {
            fs::write(&input, wasm).expect("write independent Wasm");
            let rejected = engine
                .execute(
                    "manifold_superopt",
                    json!({
                        "wasm_path": input, "output_wasm": output,
                    }),
                )
                .expect_err("single export must decline");
            assert!(rejected.message.contains(message), "{}", rejected.message);
            assert!(!output.exists());

            let result = engine
                .execute(
                    "manifold_superopt",
                    json!({
                        "wasm_path": input, "all_exports": true,
                    }),
                )
                .expect("report unsupported export");
            let report = &result.structured["certify_summary"]["exports"][0];
            assert_eq!(report["status"], "skipped");
            assert!(report["reason"]
                .as_str()
                .is_some_and(|reason| reason.contains(message)));
            assert_eq!(result.structured["proven_formal"], false);
            assert!(report["firewall"].is_null());
        }

        fs::write(&input, SUPPORTED).expect("write supported source");
        assert!(
            CompiledModule::new(SUPPORTED).is_err(),
            "normal verifier still rejects globals"
        );
        let single = engine
            .execute(
                "manifold_superopt",
                json!({
                    "wasm_path": input, "export": "second", "output_wasm": output,
                }),
            )
            .expect("superopt supported source");
        assert_eq!(single.structured["proof_scope"], "lifted_ir");
        assert_eq!(single.structured["orig_wasm_bytes"], SUPPORTED.len());
        assert_eq!(single.structured["firewall"]["orig_bytes"], SUPPORTED.len());
        assert_eq!(single.structured["firewall"]["probes_agreed"], 16);
        let optimized = fs::read(&output).expect("read optimized bytes");
        let compiled = CompiledModule::new(&optimized).expect("compile optimized bytes");
        assert_eq!(
            compiled
                .invoke_i32_return(
                    "second",
                    &[],
                    Limits {
                        fuel: 50_000,
                        max_wall_ms: None,
                    }
                )
                .expect("invoke requested export"),
            9
        );

        let patched = engine
            .execute(
                "manifold_superopt",
                json!({
                    "wasm_path": input, "export": "second", "output_wasm": output,
                    "patch": {
                        "target": {"kind": "main"},
                        "offset": 0,
                        "expected": [{"op": "i32_const", "value": 9}],
                        "replacement": [{"op": "i32_const", "value": 8}],
                    },
                }),
            )
            .expect("optimize intentional patch");
        assert_eq!(patched.structured["patch_applied"], true);
        assert_eq!(patched.structured["proof_scope"], "patched_ir");
        assert_eq!(
            patched.structured["source_firewall"]["orig_bytes"],
            SUPPORTED.len()
        );
        assert_eq!(patched.structured["source_firewall"]["probes_agreed"], 16);
        assert_eq!(patched.structured["firewall"]["probes_agreed"], 16);
        let emitted = fs::read(&output).expect("read patched output");
        let compiled = CompiledModule::new(&emitted).expect("compile patched output");
        assert_eq!(
            compiled
                .invoke_i32_return(
                    "second",
                    &[],
                    Limits {
                        fuel: 50_000,
                        max_wall_ms: None,
                    }
                )
                .expect("invoke patched export"),
            8
        );

        let multi = engine
            .execute(
                "manifold_superopt",
                json!({
                    "wasm_path": input, "all_exports": true,
                }),
            )
            .expect("certify both exports");
        let reports = multi.structured["certify_summary"]["exports"]
            .as_array()
            .expect("export reports");
        assert_eq!(reports.len(), 2);
        for report in reports {
            assert_eq!(report["status"], "certified");
            assert_eq!(report["proof_scope"], "lifted_ir");
            assert_eq!(report["firewall"]["orig_bytes"], SUPPORTED.len());
            assert_eq!(report["firewall"]["probes_agreed"], 16);
        }
        fs::remove_file(input).expect("remove source fixture");
        fs::remove_file(output).expect("remove output fixture");
    }

    #[test]
    fn probe_firewall_compares_traps_and_memory_beyond_the_seed() {
        // Offsets and bytes are shaped by Wasm, so the changed address (128) is
        // outside the 64-byte seed. Both candidates return the same value.
        const SOURCE: &[u8] = b"\0asm\x01\0\0\0\x01\x06\x01\x60\x01\x7f\x01\x7f\x03\x02\x01\0\x05\x03\x01\0\x01\x07\x10\x02\x06memory\x02\0\x03run\0\0\x0a\x0e\x01\x0c\0\x41\x80\x01\x20\0\x3a\0\0\x20\0\x0b";
        let orig = lift_wasm_function(SOURCE, Some("run")).expect("lift memory export");
        let candidate = lower_module(&orig).expect("re-lower source memory");
        let matching = run_probe_firewall(&orig, SOURCE, &candidate, "run", 50_000, None)
            .expect("run matching memory probes");
        assert_eq!(matching.probes_agreed, 16);

        let mut changed = SOURCE.to_vec();
        // Replace i32.const 128 by i32.const 129, leaving all lengths unchanged.
        let address = changed
            .windows(3)
            .position(|window| window == [0x41, 0x80, 0x01])
            .expect("store address");
        changed[address + 1] = 0x81;
        let mismatch = run_probe_firewall(&orig, SOURCE, &changed, "run", 50_000, None)
            .expect("run differing memory probes");
        assert!(!mismatch.passed);
        assert!(mismatch
            .first_mismatch
            .expect("memory mismatch")
            .contains("mem_eq=false"));

        // Baseline can trap while optimized code returns successfully.
        let mut trapping = SOURCE.to_vec();
        // Move the store to effective address 65663, past the first page.
        let store = trapping
            .windows(3)
            .position(|window| window == [0x3a, 0, 0])
            .expect("store opcode");
        trapping.splice(store + 2..store + 3, [0xff, 0xff, 0x03]);
        trapping[store - 9] += 2; // code section size
        trapping[store - 7] += 2; // function body size
        let mismatched_trap = run_probe_firewall(&orig, &trapping, &candidate, "run", 50_000, None)
            .expect("run trapping baseline");
        assert!(!mismatched_trap.passed);
        assert!(mismatched_trap
            .first_mismatch
            .expect("trap mismatch")
            .contains("orig trapped"));
        let matching_trap = run_probe_firewall(&orig, &trapping, &trapping, "run", 50_000, None)
            .expect("run matching traps");
        assert!(matching_trap.passed);
        assert_eq!(matching_trap.probes_trapped, 16);
        let mut write_then_trap = SOURCE.to_vec();
        write_then_trap.splice(store + 3..store + 5, [0x41, 0x7f, 0x2d, 0, 0]);
        write_then_trap[store - 9] += 3;
        write_then_trap[store - 7] += 3;
        let trap_memory_mismatch =
            run_probe_firewall(&orig, &trapping, &write_then_trap, "run", 50_000, None)
                .expect("compare memory after equal traps");
        assert!(!trap_memory_mismatch.passed);
        assert!(trap_memory_mismatch
            .first_mismatch
            .expect("trap memory mismatch")
            .contains("mem_eq=false"));
    }

    #[test]
    fn probe_firewall_accepts_sound_opt_and_rejects_corrupted_opt() {
        let orig = parse_token_shorthand("arg0 0 + ret", 1).expect("parse orig");
        let sound_opt = parse_token_shorthand("arg0 ret", 1).expect("parse opt");
        let orig_wasm = lower_module(&orig).expect("lower orig");
        let sound_wasm = lower_module(&sound_opt).expect("lower sound opt");

        let ok_rep = run_probe_firewall(&orig, &orig_wasm, &sound_wasm, "run", 50_000, None)
            .expect("run sound firewall");
        assert!(ok_rep.passed);
        assert_eq!(ok_rep.probes_run, 16);
        assert_eq!(ok_rep.probes_agreed, 16);
        assert!(ok_rep.opt_fuel_total < ok_rep.orig_fuel_total);
        assert!(ok_rep.first_mismatch.is_none());

        let m1 = parse_token_shorthand("arg0 1 + ret", 1).expect("parse arg0+1");
        let m2 = parse_token_shorthand("arg0 2 + ret", 1).expect("parse arg0+2");
        let w1 = lower_module(&m1).expect("lower w1");
        let w2 = lower_module(&m2).expect("lower w2");
        let bad_rep =
            run_probe_firewall(&m1, &w1, &w2, "run", 50_000, None).expect("run bad firewall");
        assert!(!bad_rep.passed);
        assert_eq!(bad_rep.probes_agreed, 0);
        assert!(bad_rep.first_mismatch.is_some());
    }
}
