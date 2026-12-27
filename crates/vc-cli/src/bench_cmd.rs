use anyhow::{Context, Result};
use serde::{Deserialize, Serialize};
use std::collections::BTreeMap;
use std::fs;
use std::path::{Component, Path, PathBuf};

use crate::oracle::{evaluate_vcir_path, BenchCase, CheckSummary};
use crate::{read_bounded_string, MAX_BENCH_CASES};
use vc_refine::Spec;

#[derive(Debug, Deserialize)]
pub(crate) struct BenchManifest {
    schema_version: u32,
    program_path: PathBuf,
    #[serde(default = "default_export")]
    export: String,
    #[serde(default = "default_fuel")]
    fuel: u64,
    pub(crate) cases: Vec<BenchCase>,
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
    pub(crate) cases: Vec<BenchCase>,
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

pub(crate) fn load_bench_manifest(path: &Path) -> Result<BenchManifest> {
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

pub(crate) fn run_check(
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
    let mut ids = std::collections::HashSet::new();
    for task in &suite.tasks {
        anyhow::ensure!(
            ids.insert(&task.task_id),
            "duplicate task_id: {}",
            task.task_id
        );
    }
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

pub(crate) fn run_eval(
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

pub(crate) fn load_synthesize_spec(path: &Path) -> Result<Spec> {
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

pub(crate) fn ensure_spec_limits(spec: &Spec) -> Result<()> {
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

pub(crate) fn run_bench(manifest: &Path, wall_ms: Option<u64>) -> Result<()> {
    let mdir = manifest
        .parent()
        .filter(|p| !p.as_os_str().is_empty())
        .with_context(|| "manifest path must live in a directory")?;
    // Parent of manifests/ -> suite root (`benchmarks/`).
    let suite_root = mdir.parent().with_context(|| "manifest path too shallow")?;

    let raw = read_bounded_string(manifest)?;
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

    let summary = evaluate_vcir_path(&prog_canon, &m.export, m.fuel, wall_ms, &m.cases);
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
    Ok(())
}
