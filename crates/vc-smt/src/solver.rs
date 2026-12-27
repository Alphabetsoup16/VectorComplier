//! SMT solver drivers (Z3 / Bitwuzla) and deterministic bitvector differential fuzzer.

use std::io::Write;
use std::process::{Command, Stdio};

use anyhow::{bail, ensure, Context, Result};
use serde::{Deserialize, Serialize};
use vc_ir::{validate_module, Func, Instr, Module, ValType};

use crate::eval::{eval_concrete_module, CompiledI32Ir, ConcreteVal, HostEvalFn};
use crate::smtlib::query_with_logic;

const REFLEXIVE_AST: &str = "reflexive-ast";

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

impl EquivReport {
    /// A sampled match leaves equivalence unknown. A concrete mismatch refutes it.
    #[must_use]
    pub fn formal_equivalence(&self) -> Option<bool> {
        if !self.equivalent {
            Some(false)
        } else if self.proven_formal && self.cases_checked.is_none() && self.solver != "fuzz" {
            Some(true)
        } else {
            None
        }
    }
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
    check_equivalence_with_logic(spec, cand, backend, host).map(|(report, _)| report)
}

/// Return the actual solver logic without lowering the modules twice.
pub fn check_equivalence_with_logic(
    spec: &Module,
    cand: &Module,
    backend: SolverBackend,
    host: Option<HostEvalFn<'_>>,
) -> Result<(EquivReport, Option<&'static str>)> {
    check_equivalence_with_typed_solver(spec, cand, backend, host, run_bv_smt_only)
}

fn check_equivalence_with_typed_solver(
    spec: &Module,
    cand: &Module,
    backend: SolverBackend,
    host: Option<HostEvalFn<'_>>,
    solve_typed: fn(&str, &[&str], &str) -> Result<EquivReport>,
) -> Result<(EquivReport, Option<&'static str>)> {
    let mut logic = None;
    let report = check_inner(spec, cand, backend, host, &mut logic, solve_typed)?;
    if matches!(report.solver.as_str(), "fuzz" | REFLEXIVE_AST) {
        logic = None;
    }
    Ok((report, logic))
}

fn check_inner(
    spec: &Module,
    cand: &Module,
    backend: SolverBackend,
    host: Option<HostEvalFn<'_>>,
    logic: &mut Option<&'static str>,
    solve_typed: fn(&str, &[&str], &str) -> Result<EquivReport>,
) -> Result<EquivReport> {
    let mut query = |fp| {
        let (smt, name) = query_with_logic(spec, cand, fp)?;
        *logic = Some(name);
        Ok::<_, anyhow::Error>(smt)
    };
    let has_imports = !spec.imports.is_empty() || !cand.imports.is_empty();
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

    let max_nodes = vc_ir::instr_tree_node_count(&spec.func.body)
        .max(vc_ir::instr_tree_node_count(&cand.func.body));
    let z3_timeout = if max_nodes > 1000 { "-T:10" } else { "-T:3" };
    let z3_args: [&str; 2] = ["-in", z3_timeout];

    let Some((spec_ir, cand_ir)) = compiled_pair else {
        validate_module(spec)?;
        validate_module(cand)?;
        if let Some(rep) = check_concrete_typed_mismatch(spec, cand) {
            return Ok(rep);
        }
        let smt = query(false)?;
        let bins: &[(&str, &[&str])] = match backend {
            SolverBackend::Z3 => &[("z3", &z3_args)],
            SolverBackend::Bitwuzla => &[("bitwuzla", &["--produce-models", "--smt2"])],
            SolverBackend::Auto => &[
                ("z3", &z3_args),
                ("bitwuzla", &["--produce-models", "--smt2"]),
            ],
            SolverBackend::Fuzz => bail!("fuzz backend only supports pure i32 instructions"),
        };
        let mut last_err = anyhow::anyhow!("no formal SMT solver available for non-i32 check");
        let abstract_nan_choices = smt.contains("(declare-fun __wasm_nan_");
        for (bin, args) in bins {
            match solve_typed(bin, args, &smt) {
                Ok(rep) if abstract_nan_choices && !rep.equivalent => {
                    last_err =
                        anyhow::anyhow!("inconclusive: abstract arithmetic NaN choices may differ");
                }
                Ok(mut rep) => {
                    if abstract_nan_choices {
                        rep.solver = format!("{bin} (arithmetic NaN abstraction)");
                    }
                    // Typed imports are symbolic here. No host replay is available.
                    if has_imports && !rep.equivalent {
                        rep.solver = format!("{bin} (QF_UFBV abstract)");
                    }
                    return Ok(rep);
                }
                Err(e) => last_err = e,
            }
        }
        // Sound congruence fallback for expensive IEEE-754 `fp.div` equivalence proofs.
        if let Ok(congruent_smt) = query(true) {
            if congruent_smt.contains("__wasm_f32_div") || congruent_smt.contains("__wasm_f64_div")
            {
                for (bin, args) in bins {
                    if let Ok(rep) = solve_typed(bin, args, &congruent_smt) {
                        if rep.equivalent {
                            return Ok(EquivReport {
                                equivalent: true,
                                proven_formal: true,
                                solver: format!("{bin} (fp-div congruence)"),
                                counterexample: None,
                                cases_checked: None,
                            });
                        }
                    }
                }
            }
        }
        if let Some(report) = reflexive_ast_report(spec, cand) {
            return Ok(report);
        }
        return Err(last_err);
    };
    ensure!(
        spec_ir.num_params() == cand_ir.num_params(),
        "parameter count mismatch: spec={}, candidate={}",
        spec_ir.num_params(),
        cand_ir.num_params()
    );

    match backend {
        SolverBackend::Fuzz => check_fuzz(&spec_ir, &cand_ir, host),
        SolverBackend::Z3 => {
            let smt = query(false)?;
            match run_external_solver("z3", &z3_args, &smt, &spec_ir, &cand_ir, host, has_imports) {
                Ok(rep) => Ok(rep),
                Err(e) => reflexive_ast_report(spec, cand).ok_or(e),
            }
        }
        SolverBackend::Bitwuzla => {
            let smt = query(false)?;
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
            if let Ok(smt) = query(false) {
                for (bin, args) in [
                    ("z3", &z3_args[..]),
                    ("bitwuzla", &["--produce-models", "--smt2"][..]),
                ] {
                    if let Ok(rep) =
                        run_external_solver(bin, args, &smt, &spec_ir, &cand_ir, host, has_imports)
                    {
                        return Ok(rep);
                    }
                }
                if let Some(report) = reflexive_ast_report(spec, cand) {
                    return Ok(report);
                }
            }
            check_fuzz(&spec_ir, &cand_ir, host)
        }
    }
}

fn reflexive_ast_report(spec: &Module, cand: &Module) -> Option<EquivReport> {
    fn same_body(left: &[Instr], right: &[Instr]) -> bool {
        left.len() == right.len()
            && left.iter().zip(right).all(|(a, b)| match (a, b) {
                (Instr::F32Const { value: a }, Instr::F32Const { value: b }) => {
                    a.to_bits() == b.to_bits()
                }
                (Instr::F64Const { value: a }, Instr::F64Const { value: b }) => {
                    a.to_bits() == b.to_bits()
                }
                (
                    Instr::Block {
                        result: a,
                        body: ab,
                    },
                    Instr::Block {
                        result: b,
                        body: bb,
                    },
                )
                | (
                    Instr::Loop {
                        result: a,
                        body: ab,
                    },
                    Instr::Loop {
                        result: b,
                        body: bb,
                    },
                ) => a == b && same_body(ab, bb),
                (
                    Instr::IfElse {
                        result: a,
                        then_body: at,
                        else_body: ae,
                    },
                    Instr::IfElse {
                        result: b,
                        then_body: bt,
                        else_body: be,
                    },
                ) => a == b && same_body(at, bt) && same_body(ae, be),
                _ => a == b,
            })
    }

    fn same_func(a: &Func, b: &Func) -> bool {
        a.sig == b.sig && a.locals == b.locals && same_body(&a.body, &b.body)
    }

    (spec.program_ir_version == cand.program_ir_version
        && spec.export_name == cand.export_name
        && spec.imports == cand.imports
        && spec.memory_pages == cand.memory_pages
        && same_func(&spec.func, &cand.func)
        && spec.helpers.len() == cand.helpers.len()
        && spec
            .helpers
            .iter()
            .zip(&cand.helpers)
            .all(|(a, b)| same_func(a, b)))
    .then(|| EquivReport {
        equivalent: true,
        proven_formal: true,
        solver: REFLEXIVE_AST.to_string(),
        counterexample: None,
        cases_checked: None,
    })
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

    let first_word = stdout.lines().next().map_or("", str::trim);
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
                    // An abstract host interpretation supplies no concrete scalar outputs.
                    counterexample: None,
                    cases_checked: None,
                });
            }
            let outputs = (
                spec_ir.eval_with_host(&cx_args, host),
                cand_ir.eval_with_host(&cx_args, host),
            );
            // A trapping side has no i32 output. Never invent a scalar witness for CEGIS.
            let trap = |result: &Result<i32>| {
                result
                    .as_ref()
                    .err()
                    .and_then(|err| err.downcast_ref::<crate::eval::ArithmeticTrap>())
                    .copied()
            };
            let distinct_traps =
                matches!((trap(&outputs.0), trap(&outputs.1)), (Some(a), Some(b)) if a != b);
            if !has_imports && (outputs.0.is_err() != outputs.1.is_err() || distinct_traps) {
                return Ok(EquivReport {
                    equivalent: false,
                    proven_formal: true,
                    solver: bin.to_string(),
                    counterexample: None,
                    cases_checked: None,
                });
            }
            let (spec_output, candidate_output) = (outputs.0?, outputs.1?);
            // UF models may choose an interpretation that the linked host does
            // not implement. Matching replay values cannot guide a repair.
            ensure!(
                spec_output != candidate_output,
                "inconclusive: {bin} reported sat with args {cx_args:?}, but concrete replay gave matching output {spec_output}"
            );
            let cx = shrink_counterexample(
                spec_ir,
                cand_ir,
                Counterexample {
                    args: cx_args,
                    spec_output,
                    candidate_output,
                },
                host,
            );
            Ok(EquivReport {
                equivalent: false,
                proven_formal: true,
                solver: if has_imports {
                    format!("{bin} (host replay)")
                } else {
                    bin.to_string()
                },
                counterexample: Some(cx),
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
    let first_word = stdout.lines().next().map_or("", str::trim);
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
            .take_while(char::is_ascii_hexdigit)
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
        let digits: String = bv_part.chars().take_while(char::is_ascii_digit).collect();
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
            let shrunk = shrink_counterexample(
                spec_ir,
                cand_ir,
                Counterexample {
                    args: args.to_vec(),
                    spec_output: s,
                    candidate_output: c,
                },
                host,
            );
            return Ok(Some(EquivReport {
                equivalent: false,
                proven_formal: false,
                solver: "fuzz".to_string(),
                counterexample: Some(shrunk),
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
                proven_formal: false,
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

fn seeded_probe_memory() -> Vec<u8> {
    let mut mem = vec![0u8; 4_096];
    for (i, slot) in mem.iter_mut().enumerate() {
        *slot = (0xA5usize ^ i.wrapping_mul(29)) as u8;
    }
    for i in 0..16usize {
        let s = (i as f32 + 1.0) * 0.25;
        mem[i * 4..(i + 1) * 4].copy_from_slice(&s.to_le_bytes());
    }
    for i in 0..16usize {
        let c = 0.2f32 + (i as f32) * 0.05;
        let off = 2_048 + i * 4;
        mem[off..off + 4].copy_from_slice(&c.to_le_bytes());
    }
    mem
}

fn typed_counterexample_probes(sig: &vc_ir::FuncSig, has_mem: bool) -> Vec<Vec<ConcreteVal>> {
    const I32_PROBES: [i32; 16] = [
        -13,
        16,
        4,
        0,
        2_000_000_000,
        -5,
        1,
        -1,
        42,
        -42,
        255,
        1_000_000_000,
        i32::MAX,
        i32::MIN,
        7,
        2,
    ];
    const I64_PROBES: [i64; 16] = [
        -1024,
        65536,
        42,
        0,
        1_000_000_000_000,
        -7,
        1,
        -1,
        -10_000_000_000,
        255,
        1_000_000_000,
        i64::MAX,
        i64::MIN,
        7,
        2,
        -42,
    ];
    const F32_PROBES: [f32; 16] = [
        -3.5,
        6.0,
        1.0,
        0.0,
        10.0,
        -0.25,
        0.5,
        -1.0,
        1.5,
        -0.0,
        2.0,
        4.0,
        -4.0,
        0.25,
        -12.5,
        f32::NAN,
    ];
    const F64_PROBES: [f64; 16] = [
        -3.5,
        6.0,
        1.0,
        0.0,
        10.0,
        -0.25,
        0.5,
        -1.0,
        1.5,
        -0.0,
        2.0,
        4.0,
        -4.0,
        0.25,
        -12.5,
        f64::NAN,
    ];
    const SLOT_PERM: [[usize; 16]; 4] = [
        [0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15],
        [7, 12, 2, 13, 14, 0, 15, 6, 9, 8, 11, 10, 4, 3, 5, 1],
        [11, 3, 9, 0, 12, 7, 1, 14, 2, 15, 4, 6, 8, 10, 5, 13],
        [5, 9, 14, 6, 1, 11, 13, 0, 15, 4, 8, 2, 7, 12, 3, 10],
    ];
    let mut out = Vec::with_capacity(64);
    for (probe_idx, _) in SLOT_PERM[0].iter().enumerate() {
        let args = sig
            .params
            .iter()
            .enumerate()
            .map(|(p_idx, ty)| {
                let k = SLOT_PERM[p_idx % 4][probe_idx];
                match ty {
                    ValType::I32 => {
                        let v = if has_mem && p_idx == 0 {
                            0
                        } else {
                            I32_PROBES[k]
                        };
                        ConcreteVal::I32(v)
                    }
                    ValType::I64 => ConcreteVal::I64(I64_PROBES[k]),
                    ValType::F32 => ConcreteVal::F32(F32_PROBES[k]),
                    ValType::F64 => ConcreteVal::F64(F64_PROBES[k]),
                }
            })
            .collect();
        out.push(args);
    }

    let mut st: u64 = 0x9E37_79B9_7F4A_7C15;
    let mut next_u64 = || {
        st = st.wrapping_add(0x9E37_79B9_7F4A_7C15);
        let mut z = st;
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        z ^ (z >> 31)
    };
    for _ in 0..48 {
        let args = sig
            .params
            .iter()
            .enumerate()
            .map(|(p_idx, ty)| {
                let r = next_u64();
                match ty {
                    ValType::I32 => {
                        if has_mem && p_idx == 0 {
                            ConcreteVal::I32(0)
                        } else {
                            ConcreteVal::I32(((r % 2001) as i32) - 1000)
                        }
                    }
                    ValType::I64 => {
                        if r & 1 == 0 {
                            ConcreteVal::I64(((r % 200_001) as i64) - 100_000)
                        } else {
                            ConcreteVal::I64(r as i64)
                        }
                    }
                    ValType::F32 => ConcreteVal::F32((((r % 401) as f32) - 200.0) * 0.125),
                    ValType::F64 => ConcreteVal::F64((((r % 401) as f64) - 200.0) * 0.125),
                }
            })
            .collect();
        out.push(args);
    }
    out
}

/// Find a concrete typed distinguishing counterexample between `spec` and `cand`.
pub fn find_typed_counterexample(
    spec: &Module,
    cand: &Module,
    init_mem: &[u8],
) -> Option<(Vec<ConcreteVal>, ConcreteVal, ConcreteVal)> {
    if !spec.imports.is_empty()
        || !cand.imports.is_empty()
        || spec.func.sig != cand.func.sig
        || spec.func.sig.results.len() != 1
    {
        return None;
    }
    let has_mem = spec.memory_pages.is_some() || cand.memory_pages.is_some();
    for args in typed_counterexample_probes(&spec.func.sig, has_mem) {
        let (Some((va, ma)), Some((vb, mb))) = (
            eval_concrete_module(spec, &args, init_mem),
            eval_concrete_module(cand, &args, init_mem),
        ) else {
            continue;
        };
        if !va.bit_eq(vb) || ma != mb {
            return Some((args, va, vb));
        }
    }
    None
}

fn check_concrete_typed_mismatch(spec: &Module, cand: &Module) -> Option<EquivReport> {
    if !spec.imports.is_empty()
        || !cand.imports.is_empty()
        || spec.func.sig != cand.func.sig
        || spec.func.sig.results.len() != 1
    {
        return None;
    }
    let has_mem = spec.memory_pages.is_some() || cand.memory_pages.is_some();
    let init_mem = if has_mem {
        seeded_probe_memory()
    } else {
        Vec::new()
    };
    let (args, va, vb) = find_typed_counterexample(spec, cand, &init_mem)?;
    let cx = if spec.func.sig.params.iter().all(|t| *t == ValType::I32)
        && spec.func.sig.results == [ValType::I32]
    {
        Some(Counterexample {
            args: args
                .iter()
                .map(|v| match v {
                    ConcreteVal::I32(x) => *x,
                    _ => 0,
                })
                .collect(),
            spec_output: match va {
                ConcreteVal::I32(x) => x,
                _ => 0,
            },
            candidate_output: match vb {
                ConcreteVal::I32(x) => x,
                _ => 0,
            },
        })
    } else {
        None
    };
    Some(EquivReport {
        equivalent: false,
        proven_formal: true,
        solver: "concrete refutation".to_string(),
        counterexample: cx,
        cases_checked: None,
    })
}

fn arg_rank(args: &[i32]) -> (u128, u32) {
    let l1: u128 = args.iter().map(|&x| u128::from(x.unsigned_abs())).sum();
    let negs: u32 = args.iter().map(|&x| u32::from(x < 0)).sum();
    (l1, negs)
}

/// Shrink a concrete counterexample toward smaller, cleaner values while preserving divergence.
pub fn shrink_counterexample(
    spec_ir: &CompiledI32Ir<'_>,
    cand_ir: &CompiledI32Ir<'_>,
    raw: Counterexample,
    host: Option<HostEvalFn<'_>>,
) -> Counterexample {
    let mut best = raw;
    let try_args = |cand_args: &[i32]| -> Option<Counterexample> {
        let s = spec_ir.eval_with_host(cand_args, host).ok()?;
        let c = cand_ir.eval_with_host(cand_args, host).ok()?;
        (s != c).then(|| Counterexample {
            args: cand_args.to_vec(),
            spec_output: s,
            candidate_output: c,
        })
    };

    let anchors: [i32; 17] = [
        0, 1, -1, 2, -2, 3, 4, -4, 7, 8, -8, 16, 31, 32, 255, 256, -256,
    ];
    let n = best.args.len();
    for _pass in 0..2 {
        let mut improved = false;
        // 1. Uniform all-coordinate small anchors
        for &a in &anchors {
            let probe = vec![a; n];
            if arg_rank(&probe) < arg_rank(&best.args) {
                if let Some(cx) = try_args(&probe) {
                    best = cx;
                    improved = true;
                    break;
                }
            }
        }
        // 2. Coordinate-wise anchor substitution & binary shrinking toward 0
        for i in 0..n {
            for &a in &anchors {
                if a == best.args[i] {
                    continue;
                }
                let mut probe = best.args.clone();
                probe[i] = a;
                if arg_rank(&probe) < arg_rank(&best.args) {
                    if let Some(cx) = try_args(&probe) {
                        best = cx;
                        improved = true;
                    }
                }
            }
            // Prefer positive sign if equal magnitude works
            if best.args[i] < 0 {
                if let Some(pos) = best.args[i].checked_neg() {
                    let mut probe = best.args.clone();
                    probe[i] = pos;
                    if let Some(cx) = try_args(&probe) {
                        best = cx;
                        improved = true;
                    }
                }
            }
            // Halve toward 0 while preserving divergence
            let mut cur = best.args[i];
            while cur != 0 {
                let half = cur / 2;
                let mut probe = best.args.clone();
                probe[i] = half;
                if let Some(cx) = try_args(&probe) {
                    best = cx;
                    cur = half;
                    improved = true;
                } else {
                    break;
                }
            }
            // Try clearing high bits down to low bit masks
            for bits in 0..31 {
                let masked = (best.args[i] as u32 & ((1u32 << bits) - 1)) as i32;
                let mut probe = best.args.clone();
                probe[i] = masked;
                if arg_rank(&probe) < arg_rank(&best.args) {
                    if let Some(cx) = try_args(&probe) {
                        best = cx;
                        improved = true;
                        break;
                    }
                }
            }
        }
        if !improved {
            break;
        }
    }
    best
}

#[cfg(test)]
mod tests {
    use super::*;
    use vc_ir::{FuncSig, PROGRAM_IR_VERSION};

    fn fp_witness(body: Vec<Instr>, result: ValType, nested_helpers: bool) -> Module {
        let mut func = Func {
            sig: FuncSig {
                params: vec![],
                results: vec![result],
            },
            locals: vec![],
            body,
        };
        let mut helpers = Vec::new();
        if nested_helpers {
            // Put the constants inside structured control in the leaf helper.
            let last = func.body.pop();
            assert_eq!(last, Some(Instr::Return));
            func.body = vec![
                Instr::Block {
                    result: Some(result),
                    body: func.body,
                },
                Instr::Return,
            ];
            helpers.push(func.clone());
            func.body = vec![Instr::CallLocal { index: 0 }, Instr::Return];
            helpers.push(func.clone());
            func.body[0] = Instr::CallLocal { index: 1 };
        }
        Module {
            program_ir_version: PROGRAM_IR_VERSION,
            export_name: "run".into(),
            imports: vec![],
            memory_pages: None,
            helpers,
            func,
        }
    }

    #[test]
    fn float_bit_observations_with_and_without_solver() {
        fn unavailable(_: &str, _: &[&str], _: &str) -> Result<EquivReport> {
            bail!("solver unavailable for this test")
        }

        for nested in [false, true] {
            for (result, a, b) in [
                // Observe the NaN payload as an integer after a round trip.
                (
                    ValType::I32,
                    vec![
                        Instr::I32Const { value: 0x7fc0_0001 },
                        Instr::F32ReinterpretI32,
                        Instr::I32ReinterpretF32,
                    ],
                    vec![
                        Instr::I32Const { value: 0x7fc0_0002 },
                        Instr::F32ReinterpretI32,
                        Instr::I32ReinterpretF32,
                    ],
                ),
                // An f32 result carries its original bits across the ABI as well.
                (
                    ValType::F32,
                    vec![
                        Instr::I32Const { value: 0x7fc0_0001 },
                        Instr::F32ReinterpretI32,
                    ],
                    vec![
                        Instr::I32Const { value: 0x7fc0_0002 },
                        Instr::F32ReinterpretI32,
                    ],
                ),
                (
                    ValType::I32,
                    vec![Instr::F32Const { value: 0.0 }, Instr::I32ReinterpretF32],
                    vec![Instr::F32Const { value: -0.0 }, Instr::I32ReinterpretF32],
                ),
                (
                    ValType::F64,
                    vec![Instr::F64Const { value: 0.0 }],
                    vec![Instr::F64Const { value: -0.0 }],
                ),
                (
                    ValType::F32,
                    vec![Instr::F32Const {
                        value: f32::from_bits(0x7fc0_0001),
                    }],
                    vec![Instr::F32Const {
                        value: f32::from_bits(0x7fc0_0002),
                    }],
                ),
            ] {
                let a = fp_witness([a, vec![Instr::Return]].concat(), result, nested);
                let b = fp_witness([b, vec![Instr::Return]].concat(), result, nested);
                let (query, _) = query_with_logic(&a, &b, false).unwrap();
                // Exercise SMT directly so the concrete precheck cannot mask a lowering bug.
                let neq = run_bv_smt_only("z3", &["-in", "-T:3"], &query).unwrap();
                assert_eq!(neq.formal_equivalence(), Some(false));
                let (equal, logic) =
                    check_equivalence_with_logic(&a, &a, SolverBackend::Z3, None).unwrap();
                assert_eq!(equal.formal_equivalence(), Some(true));
                assert_eq!(equal.solver, "z3");
                assert!(logic.is_some());

                let no_solver = |x, y| {
                    check_equivalence_with_typed_solver(x, y, SolverBackend::Z3, None, unavailable)
                };
                let (equal, logic) = no_solver(&a, &a).unwrap();
                assert_eq!(equal.formal_equivalence(), Some(true));
                assert_eq!(equal.solver, REFLEXIVE_AST);
                assert_eq!(logic, None);
                assert!(reflexive_ast_report(&a, &b).is_none());
                if let Ok((neq, _)) = no_solver(&a, &b) {
                    assert_eq!(neq.formal_equivalence(), Some(false));
                }
            }
        }
    }

    #[test]
    fn copysign_with_arithmetic_cannot_prove_away_a_negative_nan() {
        let input = Instr::LocalGet { index: 0 };
        let finish = [
            Instr::F32Copysign,
            Instr::F32Const { value: 0.0 },
            Instr::F32Add,
            Instr::I32TruncF32S,
            Instr::Return,
        ];
        let mut spec = fp_witness(
            [
                vec![Instr::F32Const { value: 1.0 }, input.clone()],
                finish.to_vec(),
            ]
            .concat(),
            ValType::I32,
            false,
        );
        spec.func.sig.params.push(ValType::F32);
        let mut cand = spec.clone();
        cand.func.body = [
            vec![
                Instr::F32Const { value: 1.0 },
                input.clone(),
                input.clone(),
                Instr::F32Eq,
                Instr::IfElse {
                    result: Some(ValType::F32),
                    then_body: vec![input.clone()],
                    else_body: vec![input, Instr::F32Abs],
                },
            ],
            finish.to_vec(),
        ]
        .concat();

        let args = [ConcreteVal::F32(f32::from_bits(0xffc0_0000))];
        assert_eq!(
            eval_concrete_module(&spec, &args, &[]).map(|(value, _)| value),
            Some(ConcreteVal::I32(-1))
        );
        assert_eq!(
            eval_concrete_module(&cand, &args, &[]).map(|(value, _)| value),
            Some(ConcreteVal::I32(1))
        );
        assert!(query_with_logic(&spec, &cand, false).is_err());
        assert!(query_with_logic(&spec, &cand, true).is_err());
        assert!(check_equivalence(&spec, &cand, SolverBackend::Z3).is_err());
    }

    #[test]
    fn float_store_observes_raw_nan_bits_after_unrelated_arithmetic() {
        let arg = Instr::LocalGet { index: 0 };
        let prefix = vec![
            Instr::F32Const { value: 1.0 },
            Instr::F32Const { value: 2.0 },
            Instr::F32Add,
            Instr::Drop,
            Instr::I32Const { value: 0 },
        ];
        let suffix = vec![
            Instr::F32Store { offset: 0 },
            Instr::I32Const { value: 0 },
            Instr::Return,
        ];
        let mut spec = fp_witness(
            [prefix.clone(), vec![arg.clone()], suffix.clone()].concat(),
            ValType::I32,
            false,
        );
        spec.func.sig.params.push(ValType::F32);
        spec.memory_pages = Some(1);
        let mut cand = spec.clone();
        cand.func.body = [
            prefix,
            vec![
                arg.clone(),
                arg.clone(),
                Instr::F32Eq,
                Instr::IfElse {
                    result: Some(ValType::F32),
                    then_body: vec![arg.clone()],
                    else_body: vec![arg, Instr::F32Abs],
                },
            ],
            suffix,
        ]
        .concat();

        let bits = [0xffc0_0000_u32, 0x7fc0_0000_u32];
        let args = [ConcreteVal::F32(f32::from_bits(bits[0]))];
        for (module, expected) in [&spec, &cand].into_iter().zip(bits) {
            let (result, memory) = eval_concrete_module(module, &args, &[0; 4]).unwrap();
            assert_eq!(result, ConcreteVal::I32(0));
            assert_eq!(&memory[..4], &expected.to_le_bytes());
        }
        let (query, _) = query_with_logic(&spec, &cand, false).unwrap();
        let report = run_bv_smt_only("z3", &["-in", "-T:3"], &query).unwrap();
        assert!(!report.equivalent);
        assert!(check_equivalence(&spec, &cand, SolverBackend::Z3).is_err());
        let equal = check_equivalence(&spec, &spec, SolverBackend::Z3).unwrap();
        assert_eq!(equal.formal_equivalence(), Some(true));
        assert!(equal.solver.contains("arithmetic NaN abstraction"));
    }

    #[test]
    fn unsupported_arithmetic_nan_bit_observation_has_no_smt_query() {
        let module = fp_witness(
            vec![
                Instr::F32Const { value: 0.0 },
                Instr::F32Const { value: 0.0 },
                Instr::F32Div,
                Instr::I32ReinterpretF32,
                Instr::Return,
            ],
            ValType::I32,
            true,
        );
        assert!(query_with_logic(&module, &module, false).is_err());
        assert!(query_with_logic(&module, &module, true).is_err());
    }
}
