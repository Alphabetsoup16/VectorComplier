//! In-process Program IR oracle: parse → validate → lower → Wasm execute (spec cases).

use std::io::{BufRead, Write};
use std::path::Path;

const EMBEDDING_DIM: usize = 256;

/// Hard cap on files read via CLI (manifest / `.vcir` / `.wasm`).
pub const MAX_CLI_FILE_BYTES: usize = 16 * 1024 * 1024;

use serde::{Deserialize, Serialize};
use vc_ir::tokens::{decode_tokens, VOCAB_NAMES, VOCAB_SIZE};
use vc_ir::{validate_module, Module, ValidationError};
use vc_lower_wasm::lower_module;
use vc_refine::canonicalize_tokens;
use vc_smt::{check_equivalence, SolverBackend};
use vc_verify::{CompiledModule, Limits, MAX_WASM_BYTES};

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct BenchCase {
    pub args: Vec<i32>,
    pub expect_i32: i32,
}

#[derive(Debug, Clone, Serialize)]
pub struct CheckSummary {
    pub parse_ok: bool,
    pub validate_ok: bool,
    pub compile_ok: bool,
    pub run_ok: bool,
    pub cases_passed: usize,
    pub cases_total: usize,
    pub ok: bool,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub validation_code: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub failed_case_index: Option<usize>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub failed_case: Option<FailedCaseDetail>,
    #[serde(skip_serializing_if = "Vec::is_empty")]
    pub errors: Vec<String>,
}

#[derive(Debug, Clone, Serialize)]
pub struct FailedCaseDetail {
    pub args: Vec<i32>,
    pub expect_i32: i32,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub got_i32: Option<i32>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub invoke_error: Option<String>,
}

pub fn read_bounded(path: &Path) -> anyhow::Result<Vec<u8>> {
    use std::io::Read;

    let f = std::fs::File::open(path)?;
    let mut buf = Vec::new();
    f.take((MAX_CLI_FILE_BYTES as u64) + 1)
        .read_to_end(&mut buf)?;
    anyhow::ensure!(
        buf.len() <= MAX_CLI_FILE_BYTES,
        "file {} exceeds max size ({} bytes, limit {})",
        path.display(),
        buf.len(),
        MAX_CLI_FILE_BYTES
    );
    Ok(buf)
}

fn new_empty_summary(cases_total: usize, parse_ok: bool) -> CheckSummary {
    CheckSummary {
        parse_ok,
        validate_ok: false,
        compile_ok: false,
        run_ok: false,
        cases_passed: 0,
        cases_total,
        ok: false,
        validation_code: None,
        failed_case_index: None,
        failed_case: None,
        errors: Vec::new(),
    }
}

/// Evaluate a parsed [`Module`] against behavioral cases.
pub fn evaluate_module(
    module: &Module,
    export: &str,
    fuel: u64,
    max_wall_ms: Option<u64>,
    cases: &[BenchCase],
) -> CheckSummary {
    evaluate_module_with_outputs(module, export, fuel, max_wall_ms, cases).0
}

/// Evaluate a parsed [`Module`] and return `(CheckSummary, Vec<Option<i32>>)`.
pub fn evaluate_module_with_outputs(
    module: &Module,
    export: &str,
    fuel: u64,
    max_wall_ms: Option<u64>,
    cases: &[BenchCase],
) -> (CheckSummary, Vec<Option<i32>>) {
    let mut summary = new_empty_summary(cases.len(), true);
    let mut outputs = vec![None; cases.len()];

    if let Err(e) = validate_module(module) {
        record_validation_failure(&mut summary, &e);
        return (summary, outputs);
    }
    summary.validate_ok = true;

    let wasm = match lower_module(module) {
        Ok(w) => w,
        Err(e) => {
            if let vc_lower_wasm::LowerError::Validation(ve) = &e {
                record_validation_failure(&mut summary, ve);
            } else {
                summary.errors.push(format!("lower: {e:#}"));
            }
            return (summary, outputs);
        }
    };

    if wasm.len() > MAX_WASM_BYTES {
        summary.errors.push(format!(
            "wasm size {} exceeds max {}",
            wasm.len(),
            MAX_WASM_BYTES
        ));
        return (summary, outputs);
    }
    summary.compile_ok = true;

    let compiled = match CompiledModule::new(&wasm) {
        Ok(c) => c,
        Err(e) => {
            summary.errors.push(format!("instantiate: {e:#}"));
            return (summary, outputs);
        }
    };

    let limits = Limits { fuel, max_wall_ms };
    let mut session = match compiled.prepare_invoke(export) {
        Ok(s) => s,
        Err(e) => {
            summary.errors.push(format!("prepare invoke: {e:#}"));
            return (summary, outputs);
        }
    };

    for (i, case) in cases.iter().enumerate() {
        match session.invoke_i32_return(&case.args, limits) {
            Ok(got) => {
                outputs[i] = Some(got);
                if got == case.expect_i32 {
                    summary.cases_passed += 1;
                } else {
                    summary.failed_case_index = Some(i);
                    summary.failed_case = Some(FailedCaseDetail {
                        args: case.args.clone(),
                        expect_i32: case.expect_i32,
                        got_i32: Some(got),
                        invoke_error: None,
                    });
                    summary
                        .errors
                        .push(format!("case {i}: expected {}, got {got}", case.expect_i32));
                }
            }
            Err(e) => {
                summary.failed_case_index = Some(i);
                summary.failed_case = Some(FailedCaseDetail {
                    args: case.args.clone(),
                    expect_i32: case.expect_i32,
                    got_i32: None,
                    invoke_error: Some(format!("{e:#}")),
                });
                summary.errors.push(format!("case {i}: {e:#}"));
            }
        }
    }

    summary.run_ok = summary.cases_passed == summary.cases_total && !cases.is_empty();
    summary.ok = summary.validate_ok && summary.compile_ok && summary.run_ok;
    (summary, outputs)
}

pub fn evaluate_vcir_bytes(
    bytes: &[u8],
    source_label: &str,
    export: &str,
    fuel: u64,
    max_wall_ms: Option<u64>,
    cases: &[BenchCase],
) -> CheckSummary {
    let module = match Module::parse_json_slice(bytes) {
        Ok(m) => m,
        Err(e) => {
            let mut summary = new_empty_summary(cases.len(), false);
            summary
                .errors
                .push(format!("parse Program IR {source_label}: {e}"));
            return summary;
        }
    };
    evaluate_module(&module, export, fuel, max_wall_ms, cases)
}

pub fn evaluate_vcir_path(
    input: &Path,
    export: &str,
    fuel: u64,
    max_wall_ms: Option<u64>,
    cases: &[BenchCase],
) -> CheckSummary {
    match read_bounded(input) {
        Ok(bytes) => evaluate_vcir_bytes(
            &bytes,
            &input.display().to_string(),
            export,
            fuel,
            max_wall_ms,
            cases,
        ),
        Err(e) => {
            let mut summary = new_empty_summary(cases.len(), false);
            summary
                .errors
                .push(format!("read {}: {e:#}", input.display()));
            summary
        }
    }
}

fn record_validation_failure(summary: &mut CheckSummary, e: &ValidationError) {
    summary.validation_code = Some(e.code().as_str().to_string());
    summary.errors.push(format!("validate_module: {e}"));
}

// ---------------------------------------------------------------------------
// Persistent NDJSON oracle daemon (`vectorc serve-oracle`)
// ---------------------------------------------------------------------------

#[derive(Debug, Deserialize)]
#[serde(tag = "op", rename_all = "snake_case")]
enum OracleRequest {
    Vocab,
    EvalTokensBatch {
        items: Vec<TokenEvalItem>,
    },
    EvalIr {
        module: Module,
        #[serde(default)]
        cases: Option<Vec<BenchCase>>,
        #[serde(default)]
        inputs: Option<Vec<Vec<i32>>>,
        #[serde(default)]
        export: Option<String>,
        #[serde(default)]
        fuel: Option<u64>,
    },
    EvalTrace {
        module: Module,
        inputs: Vec<Vec<i32>>,
    },
    CanonicalizeTokensBatch {
        items: Vec<CanonicalizeItem>,
    },
    CheckEquiv {
        num_params: usize,
        cand_tokens: Vec<usize>,
        spec_module: Module,
        #[serde(default)]
        solver: Option<String>,
    },
}

#[derive(Debug, Deserialize)]
struct CanonicalizeItem {
    num_params: usize,
    tokens: Vec<usize>,
}

#[derive(Debug, Serialize)]
struct CanonicalizeItemResult {
    ok: bool,
    tokens: Vec<usize>,
    orig_len: usize,
    opt_len: usize,
    changed: bool,
    #[serde(skip_serializing_if = "Option::is_none")]
    error: Option<String>,
}

#[derive(Debug, Deserialize)]
struct TokenEvalItem {
    num_params: usize,
    tokens: Vec<usize>,
    #[serde(default)]
    cases: Option<Vec<BenchCase>>,
    #[serde(default)]
    inputs: Option<Vec<Vec<i32>>>,
    #[serde(default)]
    export: Option<String>,
    #[serde(default)]
    fuel: Option<u64>,
}

#[derive(Debug, Serialize)]
struct BatchItemResult {
    ok: bool,
    validate_ok: bool,
    compile_ok: bool,
    cases_passed: usize,
    cases_total: usize,
    execute_rate: f64,
    outputs: Vec<Option<i32>>,
    #[serde(skip_serializing_if = "Option::is_none")]
    error: Option<String>,
}

fn eval_module_item(
    module: &Module,
    export: &str,
    fuel: u64,
    max_wall_ms: Option<u64>,
    cases: Option<&[BenchCase]>,
    inputs: Option<&[Vec<i32>]>,
) -> BatchItemResult {
    let probe_cases: Vec<BenchCase>;
    let (active_cases, has_expects) = match (cases, inputs) {
        (Some(c), _) => (c, true),
        (None, Some(ins)) => {
            probe_cases = ins
                .iter()
                .map(|args| BenchCase {
                    args: args.clone(),
                    expect_i32: 0,
                })
                .collect();
            (probe_cases.as_slice(), false)
        }
        (None, None) => {
            return BatchItemResult {
                ok: false,
                validate_ok: false,
                compile_ok: false,
                cases_passed: 0,
                cases_total: 0,
                execute_rate: 0.0,
                outputs: Vec::new(),
                error: Some("item must provide `cases` or `inputs`".into()),
            };
        }
    };

    if active_cases.is_empty() {
        return BatchItemResult {
            ok: false,
            validate_ok: false,
            compile_ok: false,
            cases_passed: 0,
            cases_total: 0,
            execute_rate: 0.0,
            outputs: Vec::new(),
            error: Some("item must contain at least one case or input".into()),
        };
    }

    let (summary, outputs) =
        evaluate_module_with_outputs(module, export, fuel, max_wall_ms, active_cases);

    if has_expects {
        let rate = if summary.cases_total == 0 {
            0.0
        } else {
            summary.cases_passed as f64 / summary.cases_total as f64
        };
        BatchItemResult {
            ok: summary.ok,
            validate_ok: summary.validate_ok,
            compile_ok: summary.compile_ok,
            cases_passed: summary.cases_passed,
            cases_total: summary.cases_total,
            execute_rate: rate,
            outputs,
            error: summary.errors.first().cloned(),
        }
    } else {
        let all_ran = summary.compile_ok && outputs.iter().all(Option::is_some);
        let ran_count = outputs.iter().filter(|o| o.is_some()).count();
        let rate = if active_cases.is_empty() {
            0.0
        } else {
            ran_count as f64 / active_cases.len() as f64
        };
        BatchItemResult {
            ok: all_ran,
            validate_ok: summary.validate_ok,
            compile_ok: summary.compile_ok,
            cases_passed: ran_count,
            cases_total: active_cases.len(),
            execute_rate: rate,
            outputs,
            error: if all_ran {
                None
            } else {
                summary.errors.first().cloned()
            },
        }
    }
}

fn handle_oracle_line(line: &str, max_wall_ms: Option<u64>) -> serde_json::Value {
    let req: OracleRequest = match serde_json::from_str(line) {
        Ok(r) => r,
        Err(e) => {
            return serde_json::json!({
                "ok": false,
                "error": format!("invalid oracle request JSON: {e}"),
            });
        }
    };

    match req {
        OracleRequest::Vocab => serde_json::json!({
            "ok": true,
            "vocab_size": VOCAB_SIZE,
            "tokens": VOCAB_NAMES,
            "embedding_dim": EMBEDDING_DIM,
        }),
        OracleRequest::EvalTokensBatch { items } => {
            let mut results = Vec::with_capacity(items.len());
            for item in items {
                let export = item.export.as_deref().unwrap_or("run");
                let fuel = item.fuel.unwrap_or(50_000);
                match decode_tokens(&item.tokens, item.num_params, export) {
                    Ok(module) => {
                        results.push(eval_module_item(
                            &module,
                            export,
                            fuel,
                            max_wall_ms,
                            item.cases.as_deref(),
                            item.inputs.as_deref(),
                        ));
                    }
                    Err(e) => {
                        let total = item
                            .cases
                            .as_ref()
                            .map_or_else(|| item.inputs.as_ref().map_or(0, Vec::len), Vec::len);
                        results.push(BatchItemResult {
                            ok: false,
                            validate_ok: false,
                            compile_ok: false,
                            cases_passed: 0,
                            cases_total: total,
                            execute_rate: 0.0,
                            outputs: vec![None; total],
                            error: Some(format!("decode_tokens: {e}")),
                        });
                    }
                }
            }
            serde_json::json!({
                "ok": true,
                "results": results,
            })
        }
        OracleRequest::EvalIr {
            module,
            cases,
            inputs,
            export,
            fuel,
        } => {
            let export_name = export.as_deref().unwrap_or(module.export_name.as_str());
            let res = eval_module_item(
                &module,
                export_name,
                fuel.unwrap_or(50_000),
                max_wall_ms,
                cases.as_deref(),
                inputs.as_deref(),
            );
            serde_json::to_value(res).unwrap_or_else(
                |e| serde_json::json!({ "ok": false, "error": format!("serialize error: {e}") }),
            )
        }
        OracleRequest::EvalTrace { module, inputs } => match vc_smt::CompiledI32Ir::new(&module) {
            Ok(ir) => {
                let mut outputs = Vec::with_capacity(inputs.len());
                let mut traces = Vec::with_capacity(inputs.len());
                for args in &inputs {
                    match ir.eval_trace(args, None) {
                        Ok((out, tr)) => {
                            outputs.push(out);
                            traces.push(tr);
                        }
                        Err(e) => {
                            return serde_json::json!({
                                "ok": false,
                                "error": format!("eval_trace: {e}"),
                            });
                        }
                    }
                }
                serde_json::json!({
                    "ok": true,
                    "outputs": outputs,
                    "traces": traces,
                })
            }
            Err(e) => serde_json::json!({
                "ok": false,
                "error": format!("compile trace ir: {e}"),
            }),
        },
        OracleRequest::CanonicalizeTokensBatch { items } => {
            let mut results = Vec::with_capacity(items.len());
            for item in items {
                let orig_len = item.tokens.len();
                match canonicalize_tokens(&item.tokens, item.num_params) {
                    Ok(opt) => {
                        let opt_len = opt.len();
                        let changed = opt != item.tokens;
                        results.push(CanonicalizeItemResult {
                            ok: true,
                            tokens: opt,
                            orig_len,
                            opt_len,
                            changed,
                            error: None,
                        });
                    }
                    Err(e) => {
                        results.push(CanonicalizeItemResult {
                            ok: false,
                            tokens: item.tokens,
                            orig_len,
                            opt_len: orig_len,
                            changed: false,
                            error: Some(format!("canonicalize_tokens: {e}")),
                        });
                    }
                }
            }
            serde_json::json!({
                "ok": true,
                "results": results,
            })
        }
        OracleRequest::CheckEquiv {
            num_params,
            cand_tokens,
            spec_module,
            solver,
        } => {
            let backend = solver
                .as_deref()
                .and_then(SolverBackend::parse_name)
                .unwrap_or(SolverBackend::Auto);
            match decode_tokens(&cand_tokens, num_params, &spec_module.export_name) {
                Ok(cand_module) => match check_equivalence(&spec_module, &cand_module, backend) {
                    Ok(rep) => {
                        let cx = rep.counterexample.map(|c| {
                            serde_json::json!({
                                "args": c.args,
                                "expect_i32": c.spec_output,
                                "got_i32": c.candidate_output,
                            })
                        });
                        serde_json::json!({
                            "ok": true,
                            "equivalent": rep.equivalent,
                            "proven_formal": rep.proven_formal,
                            "solver": rep.solver,
                            "counterexample": cx,
                            "cases_checked": rep.cases_checked,
                        })
                    }
                    Err(e) => serde_json::json!({
                        "ok": false,
                        "error": format!("check_equivalence: {e}"),
                    }),
                },
                Err(e) => serde_json::json!({
                    "ok": false,
                    "error": format!("decode_tokens: {e}"),
                }),
            }
        }
    }
}

/// Run the persistent NDJSON oracle daemon reading stdin line-by-line and flushing stdout.
pub fn run_serve_oracle(max_wall_ms: Option<u64>) -> anyhow::Result<()> {
    let stdin = std::io::stdin();
    let stdout = std::io::stdout();
    let mut out = std::io::BufWriter::new(stdout.lock());

    for line_res in stdin.lock().lines() {
        let line = line_res?;
        let trimmed = line.trim();
        if trimmed.is_empty() {
            continue;
        }
        let resp = handle_oracle_line(trimmed, max_wall_ms);
        serde_json::to_writer(&mut out, &resp)?;
        out.write_all(b"\n")?;
        out.flush()?;
    }
    Ok(())
}
