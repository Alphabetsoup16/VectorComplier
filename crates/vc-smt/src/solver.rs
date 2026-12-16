//! SMT solver drivers (Z3 / Bitwuzla) and deterministic bitvector differential fuzzer.

use std::io::Write;
use std::process::{Command, Stdio};

use anyhow::{bail, ensure, Context, Result};
use serde::{Deserialize, Serialize};
use vc_ir::{Module, ValType};

use crate::eval::{CompiledI32Ir, HostEvalFn};
use crate::smtlib::equivalence_query_smtlib;

/// Backend strategy for [`check_equivalence`].
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum SolverBackend {
    /// Prefer formal `z3`, then `bitwuzla`, falling back to `fuzz` when unavailable/unknown.
    #[default]
    Auto,
    Z3,
    Bitwuzla,
    Fuzz,
}

impl SolverBackend {
    pub fn parse_name(s: &str) -> Option<Self> {
        match s.trim().to_ascii_lowercase().as_str() {
            "auto" => Some(Self::Auto),
            "z3" => Some(Self::Z3),
            "bitwuzla" => Some(Self::Bitwuzla),
            "fuzz" => Some(Self::Fuzz),
            _ => None,
        }
    }
}

/// Concrete distinguishing input produced when `spec(args) != candidate(args)`.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct Counterexample {
    pub args: Vec<i32>,
    pub spec_output: i32,
    pub candidate_output: i32,
}

/// Result returned by [`check_equivalence`].
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct EquivReport {
    pub equivalent: bool,
    pub proven_formal: bool,
    pub solver: String,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub counterexample: Option<Counterexample>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub cases_checked: Option<usize>,
}

/// Check semantic equivalence between `spec` and `cand`.
///
/// When `backend` is `Auto` and a formal solver (`z3` or `bitwuzla`) returns `unsat`,
/// `proven_formal` is `true` across the entire `2^(32*k)` domain. If no solver binary
/// is installed (or a hard `bvmul` query times out with `unknown`), `Auto` falls back
/// seamlessly to deterministic boundary + 4,096-input differential fuzzing (`fuzz`).
pub fn check_equivalence(
    spec: &Module,
    cand: &Module,
    backend: SolverBackend,
) -> Result<EquivReport> {
    check_equivalence_with_host(spec, cand, backend, None)
}

/// Check semantic equivalence between `spec` and `cand`, supplying an optional host evaluator
/// for confirming `call_import` counterexamples or differential fuzzing.
pub fn check_equivalence_with_host(
    spec: &Module,
    cand: &Module,
    backend: SolverBackend,
    host: Option<HostEvalFn<'_>>,
) -> Result<EquivReport> {
    let pure_i32 = spec.func.sig.params.iter().all(|t| *t == ValType::I32)
        && cand.func.sig.params.iter().all(|t| *t == ValType::I32)
        && spec.func.sig.results == [ValType::I32]
        && cand.func.sig.results == [ValType::I32];
    let compiled_pair = if pure_i32 {
        match (CompiledI32Ir::new(spec), CompiledI32Ir::new(cand)) {
            (Ok(s), Ok(c)) => Some((s, c)),
            (Err(_), _) | (_, Err(_)) => None,
        }
    } else {
        None
    };

    let Some((spec_ir, cand_ir)) = compiled_pair else {
        let smt = equivalence_query_smtlib(spec, cand)?;
        let bins: &[(&str, &[&str])] = match backend {
            SolverBackend::Z3 => &[("z3", &["-in", "-T:3"])],
            SolverBackend::Bitwuzla => &[("bitwuzla", &["--produce-models", "--smt2"])],
            SolverBackend::Auto => &[
                ("z3", &["-in", "-T:3"]),
                ("bitwuzla", &["--produce-models", "--smt2"]),
            ],
            SolverBackend::Fuzz => bail!("fuzz backend only supports pure i32 instructions"),
        };
        let mut last_err = anyhow::anyhow!("no formal SMT solver available for non-i32 check");
        for (bin, args) in bins {
            match run_bv_smt_only(bin, args, &smt) {
                Ok(rep) => return Ok(rep),
                Err(e) => last_err = e,
            }
        }
        return Err(last_err);
    };
    ensure!(
        spec_ir.num_params() == cand_ir.num_params(),
        "parameter count mismatch: spec={}, candidate={}",
        spec_ir.num_params(),
        cand_ir.num_params()
    );
    let has_imports = !spec.imports.is_empty() || !cand.imports.is_empty();

    match backend {
        SolverBackend::Fuzz => check_fuzz(&spec_ir, &cand_ir, host),
        SolverBackend::Z3 => {
            let smt = equivalence_query_smtlib(spec, cand)?;
            run_external_solver(
                "z3",
                &["-in", "-T:3"],
                &smt,
                &spec_ir,
                &cand_ir,
                host,
                has_imports,
            )
        }
        SolverBackend::Bitwuzla => {
            let smt = equivalence_query_smtlib(spec, cand)?;
            run_external_solver(
                "bitwuzla",
                &["--produce-models", "--smt2"],
                &smt,
                &spec_ir,
                &cand_ir,
                host,
                has_imports,
            )
        }
        SolverBackend::Auto => {
            if let Ok(smt) = equivalence_query_smtlib(spec, cand) {
                for (bin, args) in [
                    ("z3", &["-in", "-T:3"][..]),
                    ("bitwuzla", &["--produce-models", "--smt2"][..]),
                ] {
                    if let Ok(rep) =
                        run_external_solver(bin, args, &smt, &spec_ir, &cand_ir, host, has_imports)
                    {
                        return Ok(rep);
                    }
                }
            }
            check_fuzz(&spec_ir, &cand_ir, host)
        }
    }
}

fn run_external_solver(
    bin: &str,
    args: &[&str],
    smt: &str,
    spec_ir: &CompiledI32Ir<'_>,
    cand_ir: &CompiledI32Ir<'_>,
    host: Option<HostEvalFn<'_>>,
    has_imports: bool,
) -> Result<EquivReport> {
    let mut child = Command::new(bin)
        .args(args)
        .stdin(Stdio::piped())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .spawn()
        .with_context(|| format!("failed to spawn `{bin}`"))?;

    if let Some(mut stdin) = child.stdin.take() {
        stdin.write_all(smt.as_bytes())?;
    }
    let output = child.wait_with_output()?;
    let stdout = String::from_utf8_lossy(&output.stdout);
    let stderr = String::from_utf8_lossy(&output.stderr);

    let first_word = stdout.lines().next().map(str::trim).unwrap_or("");
    match first_word {
        "unsat" => Ok(EquivReport {
            equivalent: true,
            proven_formal: true,
            solver: bin.to_string(),
            counterexample: None,
            cases_checked: None,
        }),
        "sat" => {
            let cx_args = parse_get_value_args(&stdout, spec_ir.num_params())?;
            if has_imports && host.is_none() {
                return Ok(EquivReport {
                    equivalent: false,
                    proven_formal: true,
                    solver: format!("{bin} (QF_UFBV abstract)"),
                    counterexample: Some(Counterexample {
                        args: cx_args,
                        spec_output: 0,
                        candidate_output: 0,
                    }),
                    cases_checked: None,
                });
            }
            let spec_output = spec_ir.eval_with_host(&cx_args, host)?;
            let candidate_output = cand_ir.eval_with_host(&cx_args, host)?;
            if !has_imports {
                ensure!(
                    spec_output != candidate_output,
                    "{bin} reported sat with args {cx_args:?}, but interpreter gave matching output {spec_output}"
                );
            }
            Ok(EquivReport {
                equivalent: false,
                proven_formal: !has_imports || spec_output != candidate_output,
                solver: bin.to_string(),
                counterexample: Some(Counterexample {
                    args: cx_args,
                    spec_output,
                    candidate_output,
                }),
                cases_checked: None,
            })
        }
        other => bail!(
            "`{bin}` returned `{other}` (status={:?}, stderr={})",
            output.status.code(),
            stderr.trim()
        ),
    }
}

fn run_bv_smt_only(bin: &str, args: &[&str], smt: &str) -> Result<EquivReport> {
    let mut child = Command::new(bin)
        .args(args)
        .stdin(Stdio::piped())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .spawn()
        .with_context(|| format!("failed to spawn `{bin}`"))?;
    if let Some(mut stdin) = child.stdin.take() {
        stdin.write_all(smt.as_bytes())?;
    }
    let output = child.wait_with_output()?;
    let stdout = String::from_utf8_lossy(&output.stdout);
    let stderr = String::from_utf8_lossy(&output.stderr);
    let first_word = stdout.lines().next().map(str::trim).unwrap_or("");
    match first_word {
        "unsat" => Ok(EquivReport {
            equivalent: true,
            proven_formal: true,
            solver: bin.to_string(),
            counterexample: None,
            cases_checked: None,
        }),
        "sat" => Ok(EquivReport {
            equivalent: false,
            proven_formal: true,
            solver: bin.to_string(),
            counterexample: None,
            cases_checked: None,
        }),
        other => bail!(
            "`{bin}` returned `{other}` (status={:?}, stderr={})",
            output.status.code(),
            stderr.trim()
        ),
    }
}

/// Parse SMT-LIB2 `(get-value (p0 ...))` output into `Vec<i32>`.
pub fn parse_get_value_args(stdout: &str, num_params: usize) -> Result<Vec<i32>> {
    if num_params == 0 {
        return Ok(Vec::new());
    }
    let mut args = vec![None; num_params];
    let bytes = stdout.as_bytes();
    let mut i = 0usize;
    while i < bytes.len() {
        if bytes[i] == b'p' {
            // Check word boundary before `p`.
            let prev_ok = i == 0 || bytes[i - 1].is_ascii_whitespace() || bytes[i - 1] == b'(';
            if prev_ok {
                let mut j = i + 1;
                while j < bytes.len() && bytes[j].is_ascii_digit() {
                    j += 1;
                }
                if j > i + 1 && j < bytes.len() && bytes[j].is_ascii_whitespace() {
                    if let Ok(idx) = stdout[i + 1..j].parse::<usize>() {
                        if idx < num_params {
                            let rest = stdout[j..].trim_start();
                            if let Some(val) = parse_bv32_literal(rest) {
                                args[idx] = Some(val);
                            }
                        }
                    }
                }
            }
        }
        i += 1;
    }

    let mut resolved = Vec::with_capacity(num_params);
    for (idx, item) in args.into_iter().enumerate() {
        resolved.push(item.ok_or_else(|| {
            anyhow::anyhow!("missing p{idx} in SMT solver model output:\n{stdout}")
        })?);
    }
    Ok(resolved)
}

fn parse_bv32_literal(s: &str) -> Option<i32> {
    if let Some(hex_part) = s.strip_prefix("#x") {
        let digits: String = hex_part
            .chars()
            .take_while(|c| c.is_ascii_hexdigit())
            .collect();
        if digits.is_empty() {
            return None;
        }
        let u = u32::from_str_radix(&digits, 16).ok()?;
        return Some(u as i32);
    }
    if let Some(bin_part) = s.strip_prefix("#b") {
        let digits: String = bin_part
            .chars()
            .take_while(|c| *c == '0' || *c == '1')
            .collect();
        if digits.is_empty() {
            return None;
        }
        let u = u32::from_str_radix(&digits, 2).ok()?;
        return Some(u as i32);
    }
    if let Some(bv_part) = s.strip_prefix("(_ bv") {
        let digits: String = bv_part.chars().take_while(|c| c.is_ascii_digit()).collect();
        if digits.is_empty() {
            return None;
        }
        let u: u32 = digits.parse().ok()?;
        return Some(u as i32);
    }
    None
}

fn check_fuzz(
    spec_ir: &CompiledI32Ir<'_>,
    cand_ir: &CompiledI32Ir<'_>,
    host: Option<HostEvalFn<'_>>,
) -> Result<EquivReport> {
    let n_params = spec_ir.num_params();
    let edges: [i32; 19] = [
        0,
        1,
        -1,
        2,
        -2,
        3,
        4,
        7,
        8,
        15,
        16,
        31,
        32,
        42,
        -42,
        i32::MAX,
        i32::MIN,
        0x5555_5555,
        -0x5555_5556,
    ];

    let mut checked = 0usize;
    let mut test_vec = |args: &[i32]| -> Result<Option<EquivReport>> {
        checked += 1;
        let s = spec_ir.eval_with_host(args, host)?;
        let c = cand_ir.eval_with_host(args, host)?;
        if s != c {
            return Ok(Some(EquivReport {
                equivalent: false,
                proven_formal: false,
                solver: "fuzz".to_string(),
                counterexample: Some(Counterexample {
                    args: args.to_vec(),
                    spec_output: s,
                    candidate_output: c,
                }),
                cases_checked: Some(checked),
            }));
        }
        Ok(None)
    };

    match n_params {
        0 => {
            if let Some(rep) = test_vec(&[])? {
                return Ok(rep);
            }
            return Ok(EquivReport {
                equivalent: true,
                proven_formal: true,
                solver: "fuzz".to_string(),
                counterexample: None,
                cases_checked: Some(1),
            });
        }
        1 => {
            for &a in &edges {
                if let Some(rep) = test_vec(&[a])? {
                    return Ok(rep);
                }
            }
        }
        2 => {
            for &a in &edges {
                for &b in &edges {
                    if let Some(rep) = test_vec(&[a, b])? {
                        return Ok(rep);
                    }
                }
            }
        }
        _ => {
            for &a in &edges {
                let args = vec![a; n_params];
                if let Some(rep) = test_vec(&args)? {
                    return Ok(rep);
                }
            }
        }
    }

    // Deterministic SplitMix64 random sweep across the 32-bit input space.
    let mut state = 0xD1B5_4A32_D192_ED03u64;
    let mut next_i32 = || {
        state = state.wrapping_add(0x9E37_79B9_7F4A_7C15);
        let mut z = state;
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        z = z ^ (z >> 31);
        (z as u32) as i32
    };

    let mut args = vec![0i32; n_params];
    for _ in 0..4_096 {
        for slot in &mut args {
            *slot = next_i32();
        }
        if let Some(rep) = test_vec(&args)? {
            return Ok(rep);
        }
    }

    Ok(EquivReport {
        equivalent: true,
        proven_formal: false,
        solver: "fuzz".to_string(),
        counterexample: None,
        cases_checked: Some(checked),
    })
}
