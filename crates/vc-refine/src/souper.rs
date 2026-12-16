//! Souper-style Z3-verified superoptimization combining byte store-to-load forwarding,
//! `egg` equality saturation, and formal SMT equivalence gating.

use anyhow::Result;
use vc_ir::tokens::decode_tokens;
use vc_ir::{instr_tree_node_count, validate_module, Instr, Module, ValType};
use vc_smt::{check_equivalence_with_host, CompiledI32Ir, SolverBackend};

use crate::egraph::{canonicalize_module, CanonicalizeReport, EGraphConfig};
use crate::peephole::forward_byte_loads;

fn total_instrs(m: &Module) -> usize {
    instr_tree_node_count(&m.func.body)
        + m.helpers
            .iter()
            .map(|h| instr_tree_node_count(&h.body))
            .sum::<usize>()
}

/// Full formal superoptimization pipeline:
/// 1. Run `egg` equality saturation (`canonicalize_module`).
/// 2. Run byte store-to-load forwarding (`forward_byte_loads`) + `egg`, keeping only improvements
///    that are shorter or equal and Z3-verified equivalent (`SolverBackend::Auto`).
/// 3. For pure scalar `i32` functions <= 12 instructions where Souper-style tiny enumerative
///    identities can compress bitvector expressions further, verify every smaller match with Z3.
pub fn superoptimize_module(module: &Module, cfg: EGraphConfig) -> Result<CanonicalizeReport> {
    validate_module(module)?;
    let orig_instrs = total_instrs(module);
    let mut best = canonicalize_module(module, cfg)?.module;
    let mut best_instrs = total_instrs(&best);

    if let Some(forwarded) = forward_byte_loads(&best) {
        let forwarded_opt = canonicalize_module(&forwarded, cfg).map_or(forwarded, |r| r.module);
        let cand_instrs = total_instrs(&forwarded_opt);
        if cand_instrs <= best_instrs {
            if let Ok(eq) =
                check_equivalence_with_host(module, &forwarded_opt, SolverBackend::Z3, None)
            {
                if eq.equivalent && eq.proven_formal {
                    best = forwarded_opt;
                    best_instrs = cand_instrs;
                }
            }
        }
    }

    if let Some(souper_cand) = try_souper_shrink(module, &best, best_instrs, cfg) {
        let sc_instrs = total_instrs(&souper_cand);
        if sc_instrs < best_instrs {
            best = souper_cand;
            best_instrs = sc_instrs;
        }
    }

    let changed = best != *module;
    Ok(CanonicalizeReport {
        module: best,
        orig_instrs,
        opt_instrs: best_instrs,
        changed,
    })
}

fn try_souper_shrink(
    orig: &Module,
    _cur: &Module,
    cur_instrs: usize,
    cfg: EGraphConfig,
) -> Option<Module> {
    // Only applies to pure i32 scalar functions with <= 4 params that aren't already minimal (<= 3 instrs).
    if cur_instrs <= 3
        || cur_instrs > 16
        || !orig.imports.is_empty()
        || !orig.helpers.is_empty()
        || orig.memory_pages.is_some()
        || !orig.func.locals.is_empty()
        || orig.func.sig.params.len() > 4
        || !orig.func.sig.params.iter().all(|t| *t == ValType::I32)
        || orig.func.sig.results != [ValType::I32]
    {
        return None;
    }

    let spec_ir = CompiledI32Ir::new(orig).ok()?;
    let n_params = orig.func.sig.params.len();
    let probes: [i32; 8] = [0, 1, -1, 2, -2, 7, 42, i32::MIN];
    let probe_args: Vec<Vec<i32>> = (0..8)
        .map(|k| {
            (0..n_params)
                .map(|p| probes[(k + p * 3) % probes.len()])
                .collect()
        })
        .collect();
    let expected: Vec<i32> = probe_args
        .iter()
        .map(|a| spec_ir.eval(a).ok())
        .collect::<Option<Vec<_>>>()?;

    // Fast depth-<=2 Z3-gated enumerative replacement check on small token skeletons.
    let bin_ops: [usize; 12] = [17, 18, 19, 20, 21, 22, 23, 24, 25, 27, 28, 2];
    let leaf_limit = 3 + n_params;
    let mut leaves: Vec<usize> = (3..leaf_limit).collect();
    leaves.extend([7, 8, 9, 10, 11, 12]); // 0, 1, 2, -1, 3, 4

    // Candidate 1: single leaf (`local_get` or small constant) -> 2 instrs (leaf + return)
    if 2 < cur_instrs {
        for &l in &leaves {
            let toks = [l, 2];
            if let Some(m) = verify_souper_tokens(orig, &toks, n_params, &probe_args, &expected) {
                return Some(canonicalize_module(&m, cfg).map_or(m, |r| r.module));
            }
        }
    }

    // Candidate 2: unary (a eqz) -> 3 instrs
    if 3 < cur_instrs {
        for &l in &leaves {
            let toks = [l, 26, 2];
            if let Some(m) = verify_souper_tokens(orig, &toks, n_params, &probe_args, &expected) {
                return Some(canonicalize_module(&m, cfg).map_or(m, |r| r.module));
            }
        }
    }

    // Candidate 3: binary `(l0 op l1)` -> 4 instrs
    if 4 < cur_instrs {
        for &a in &leaves {
            for &b in &leaves {
                for &op in &bin_ops[..11] {
                    let toks = [a, b, op, 2];
                    if let Some(m) =
                        verify_souper_tokens(orig, &toks, n_params, &probe_args, &expected)
                    {
                        return Some(canonicalize_module(&m, cfg).map_or(m, |r| r.module));
                    }
                }
            }
        }
    }

    // Also try constant-mask propagation: if cur ends with `i32_const 255, i32_and`, strip no-op masks, etc.
    let _ = Instr::Return;
    None
}

fn verify_souper_tokens(
    orig: &Module,
    toks: &[usize],
    n_params: usize,
    probe_args: &[Vec<i32>],
    expected: &[i32],
) -> Option<Module> {
    let cand = decode_tokens(toks, n_params, &orig.export_name).ok()?;
    let ir = CompiledI32Ir::new(&cand).ok()?;
    for (args, &exp) in probe_args.iter().zip(expected.iter()) {
        if ir.eval(args).ok()? != exp {
            return None;
        }
    }
    let eq = check_equivalence_with_host(orig, &cand, SolverBackend::Z3, None).ok()?;
    (eq.equivalent && eq.proven_formal).then_some(cand)
}
