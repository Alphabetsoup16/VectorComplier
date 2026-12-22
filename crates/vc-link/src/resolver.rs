//! Latent symbol indexing, semantic/behavioral retrieval, compositional synthesis,
//! and least-privilege Wasmtime linking.

use std::collections::HashSet;
use std::fs;
use std::path::Path;

use anyhow::{bail, ensure, Context, Result};
use vc_bridge::{typed_sig_id, TypedLatentDecoder, TypedSpecEncoder, EMBEDDING_DIM};
use vc_ir::tokens::MAX_TOKEN_PARAMS;
use vc_ir::{
    validate_module, Func, FuncSig, Instr, Module, TypedValConfig, ValType, PROGRAM_IR_VERSION,
};
use vc_lower_wasm::lower_module;
use vc_refine::{canonicalize_module, EGraphConfig};
use vc_verify::{
    check_wasm_policy_with_allowlist, CompileLimits, CompiledModule, HostRegistry, Limits,
    WasmPolicy,
};

use crate::embed::{
    caft_attn_pool_similarity, compute_behavioral_embedding, compute_behavioral_part_embeddings,
    compute_semantic_embedding, compute_semantic_part_embeddings, cosine_sim,
    encode_i32_cases_typed, encode_io_latent, encode_query_semantic, l2_normalize,
    probe_inputs_for_arity, split_semantic_clauses, tokenize_identifier_or_text,
    DEFAULT_CAFT_ALPHA,
};
use crate::symbol::{
    default_builtin_contract, provider_from_host_kind, sha256_hex, sig_from_host_meta,
    LatentSymbol, LatentSymbolTable, RoutineContract, SideEffectClass, SymbolProvider,
};
use crate::wit::parse_wit_str;

#[derive(Clone, Debug)]
pub struct SymbolMatch {
    pub symbol: LatentSymbol,
    pub score: f32,
    pub reason: String,
}

#[derive(Clone, Debug)]
pub struct SynthLinkedConfig {
    pub top_k_residual: usize,
    pub pop_size: usize,
    pub max_iters: usize,
    pub smc_particles: usize,
    pub fuel: u64,
    pub seed: u64,
    pub export_name: String,
}

impl Default for SynthLinkedConfig {
    fn default() -> Self {
        Self {
            top_k_residual: 4,
            pop_size: 32,
            max_iters: 12,
            smc_particles: 16,
            fuel: 100_000,
            seed: 0,
            export_name: "run".into(),
        }
    }
}

#[derive(Clone, Debug)]
pub struct SynthLinkedOutcome {
    pub module: Module,
    pub wasm: Vec<u8>,
    pub linked_symbol: Option<LatentSymbol>,
    pub strategy: String,
    pub evaluations: usize,
    pub cases_passed: usize,
    pub cases_total: usize,
}

/// Index all built-in deterministic capability packs (`std.math`, `std.bits`, `std.hash`,
/// `std.signal`) into `table`, computing both `z_behavior` and `z_semantic`.
pub fn index_builtin_packs(
    table: &mut LatentSymbolTable,
    encoder: Option<&TypedSpecEncoder>,
) -> Result<usize> {
    let reg = HostRegistry::builtin_std();
    let metas = reg.list_meta();
    let count = metas.len();
    for meta in metas {
        let sig = sig_from_host_meta(&meta);
        let (probe_outputs, z_behavior) =
            compute_behavioral_embedding(&reg, &meta.module, &meta.name, &sig, encoder)?;
        let z_behavior_parts = if probe_outputs.is_empty() {
            Vec::new()
        } else {
            let probes = probe_inputs_for_arity(sig.params.len());
            compute_behavioral_part_embeddings(sig.params.len(), &probes, &probe_outputs, encoder)?
        };
        let z_semantic =
            compute_semantic_embedding(&meta.module, &meta.name, &sig, &meta.doc, &meta.tags);
        let contract = default_builtin_contract(&meta.module, &meta.name);
        let z_semantic_parts = compute_semantic_part_embeddings(
            &meta.module,
            &meta.name,
            &sig,
            &meta.doc,
            &meta.tags,
            contract.as_ref(),
        );
        let sym = LatentSymbol {
            module: meta.module,
            name: meta.name,
            sig,
            doc: meta.doc,
            tags: meta.tags,
            provider: provider_from_host_kind(&meta.provider_kind, None)?,
            contract,
            z_behavior,
            z_semantic,
            probe_outputs,
            z_semantic_parts,
            z_behavior_parts,
            semantic_id: None,
            evidence: None,
        };
        table.upsert(sym);
    }
    Ok(count)
}

/// Compile, inspect, behaviorally probe, and project an external core `.wasm` library into
/// `table` under `namespace`, pinning its SHA-256 hash.
pub fn index_wasm_library(
    table: &mut LatentSymbolTable,
    wasm_path: &Path,
    namespace: &str,
    encoder: Option<&TypedSpecEncoder>,
    fuel_per_call: u64,
) -> Result<usize> {
    let bytes = fs::read(wasm_path)
        .with_context(|| format!("read wasm library {}", wasm_path.display()))?;
    let sha = sha256_hex(&bytes);
    let mut reg = HostRegistry::new();
    let added = reg.register_wasm_library(namespace, &bytes, fuel_per_call)?;
    ensure!(
        !added.is_empty(),
        "no single-result scalar exports found in `{}`",
        wasm_path.display()
    );
    let path_str = wasm_path.to_string_lossy().to_string();
    for meta in &added {
        let sig = sig_from_host_meta(meta);
        let (probe_outputs, z_behavior) =
            compute_behavioral_embedding(&reg, &meta.module, &meta.name, &sig, encoder)?;
        let z_behavior_parts = if probe_outputs.is_empty() {
            Vec::new()
        } else {
            let probes = probe_inputs_for_arity(sig.params.len());
            compute_behavioral_part_embeddings(sig.params.len(), &probes, &probe_outputs, encoder)?
        };
        let z_semantic =
            compute_semantic_embedding(&meta.module, &meta.name, &sig, &meta.doc, &meta.tags);
        let contract = Some(RoutineContract {
            side_effect: SideEffectClass::Pure,
            result_range: None,
            callees: Vec::new(),
        });
        let z_semantic_parts = compute_semantic_part_embeddings(
            &meta.module,
            &meta.name,
            &sig,
            &meta.doc,
            &meta.tags,
            contract.as_ref(),
        );
        let sym = LatentSymbol {
            module: meta.module.clone(),
            name: meta.name.clone(),
            sig,
            doc: meta.doc.clone(),
            tags: meta.tags.clone(),
            provider: SymbolProvider::WasmFile {
                path: path_str.clone(),
                sha256: sha.clone(),
            },
            contract,
            z_behavior,
            z_semantic,
            probe_outputs,
            z_semantic_parts,
            z_behavior_parts,
            semantic_id: None,
            evidence: None,
        };
        table.upsert(sym);
    }
    Ok(added.len())
}

/// Index typed scalar declarations from a `.wit` file (`WitOnly` documentation/type index).
pub fn index_wit_file(table: &mut LatentSymbolTable, wit_path: &Path) -> Result<usize> {
    let src = fs::read_to_string(wit_path)
        .with_context(|| format!("read WIT file {}", wit_path.display()))?;
    let default_ns = wit_path
        .file_stem()
        .and_then(|s| s.to_str())
        .unwrap_or("wit");
    let decls = parse_wit_str(&src, default_ns);
    let path_str = wit_path.to_string_lossy().to_string();
    let n = decls.len();
    for d in decls {
        let tags = vec!["wit".into(), d.module.clone()];
        let z_semantic = compute_semantic_embedding(&d.module, &d.name, &d.sig, &d.doc, &tags);
        let z_semantic_parts =
            compute_semantic_part_embeddings(&d.module, &d.name, &d.sig, &d.doc, &tags, None);
        table.upsert(LatentSymbol {
            module: d.module,
            name: d.name,
            sig: d.sig,
            doc: d.doc,
            tags,
            provider: SymbolProvider::WitOnly {
                path: path_str.clone(),
            },
            contract: None,
            z_behavior: Vec::new(),
            z_semantic,
            probe_outputs: Vec::new(),
            z_semantic_parts,
            z_behavior_parts: Vec::new(),
            semantic_id: None,
            evidence: None,
        });
    }
    Ok(n)
}

fn exact_semantic_bonus(q_tokens: &[String], sym: &LatentSymbol) -> f32 {
    let sym_name_l = sym.name.to_ascii_lowercase();
    let sym_mod_l = sym.module.to_ascii_lowercase();
    if q_tokens.contains(&sym_name_l) {
        0.35
    } else if q_tokens
        .iter()
        .any(|t| sym_name_l.contains(t) || sym_mod_l.contains(t))
    {
        0.15
    } else {
        0.0
    }
}

/// Retrieve symbols matching a natural-language capability description via CAFT++ hybrid
/// whole + part-level `z_semantic` similarity.
pub fn search_semantic(table: &LatentSymbolTable, query: &str, top_k: usize) -> Vec<SymbolMatch> {
    let q_vec = encode_query_semantic(query);
    let q_tokens: Vec<String> = tokenize_identifier_or_text(query);
    let q_parts: Vec<Vec<f32>> = split_semantic_clauses(query)
        .into_iter()
        .map(|c| encode_query_semantic(&c))
        .collect();
    let mut ranked: Vec<SymbolMatch> = table
        .symbols
        .iter()
        .map(|sym| {
            let cos_whole = cosine_sim(&q_vec, &sym.z_semantic);
            let (part_sim, _) = if sym.z_semantic_parts.is_empty() {
                (cos_whole, Vec::new())
            } else {
                caft_attn_pool_similarity(&q_parts, &sym.z_semantic_parts, 6.0)
            };
            let hybrid = if sym.z_semantic_parts.is_empty() {
                cos_whole
            } else {
                (1.0 - DEFAULT_CAFT_ALPHA) * cos_whole + DEFAULT_CAFT_ALPHA * part_sim
            };
            let exact_bonus = exact_semantic_bonus(&q_tokens, sym);
            let score = hybrid + exact_bonus;
            SymbolMatch {
                symbol: sym.clone(),
                score,
                reason: format!("cos_sem={cos_whole:.3} part_sem={part_sim:.3}"),
            }
        })
        .collect();
    ranked.sort_by(|a, b| b.score.total_cmp(&a.score));
    ranked.truncate(top_k.max(1));
    ranked
}

/// Greedy submodular CAFT++ retrieval selecting `top_k` complementary symbols covering distinct
/// clauses ("trees") of a composite query.
pub fn search_complementary_semantic(
    table: &LatentSymbolTable,
    query: &str,
    top_k: usize,
) -> Vec<SymbolMatch> {
    let k_want = top_k.max(1);
    let clauses = split_semantic_clauses(query);
    if clauses.len() <= 1 || table.symbols.is_empty() {
        return search_semantic(table, query, k_want);
    }

    let clause_vecs: Vec<Vec<f32>> = clauses.iter().map(|c| encode_query_semantic(c)).collect();
    let clause_toks: Vec<Vec<String>> = clauses
        .iter()
        .map(|c| tokenize_identifier_or_text(c))
        .collect();
    let n_syms = table.symbols.len();
    let n_clauses = clauses.len();

    let mut scores = vec![vec![0.0f32; n_clauses]; n_syms];
    for (i, sym) in table.symbols.iter().enumerate() {
        for c in 0..n_clauses {
            let cos_w = cosine_sim(&clause_vecs[c], &sym.z_semantic);
            let part_s = if sym.z_semantic_parts.is_empty() {
                cos_w
            } else {
                caft_attn_pool_similarity(
                    std::slice::from_ref(&clause_vecs[c]),
                    &sym.z_semantic_parts,
                    6.0,
                )
                .0
            };
            let bonus = exact_semantic_bonus(&clause_toks[c], sym);
            scores[i][c] =
                ((1.0 - DEFAULT_CAFT_ALPHA) * cos_w + DEFAULT_CAFT_ALPHA * part_s + bonus).max(0.0);
        }
    }

    let mut used = vec![false; n_syms];
    let mut best_cov = vec![0.0f32; n_clauses];
    let mut picked = Vec::with_capacity(k_want.min(n_syms));

    for _ in 0..k_want.min(n_syms) {
        let mut best_idx = None;
        let mut best_gain = -1.0f32;
        let mut best_clause = 0usize;
        let mut best_clause_score = 0.0f32;

        for (i, row) in scores.iter().enumerate() {
            if used[i] {
                continue;
            }
            let mut gain = 0.0f32;
            let mut top_c = 0usize;
            let mut top_cg = -1.0f32;
            for (c, &s) in row.iter().enumerate() {
                let g = (s - best_cov[c]).max(0.0);
                gain += g;
                if g > top_cg {
                    top_cg = g;
                    top_c = c;
                }
            }
            if gain > best_gain {
                best_gain = gain;
                best_idx = Some(i);
                best_clause = top_c;
                best_clause_score = row[top_c];
            }
        }

        let Some(idx) = best_idx else {
            break;
        };
        if best_gain <= 1e-5 {
            break;
        }
        used[idx] = true;
        for (c, &s) in scores[idx].iter().enumerate() {
            if s > best_cov[c] {
                best_cov[c] = s;
            }
        }
        picked.push(SymbolMatch {
            symbol: table.symbols[idx].clone(),
            score: best_clause_score,
            reason: format!(
                "caft_cover[clause=\"{}\"] gain={best_gain:.3}",
                clauses[best_clause]
            ),
        });
    }

    if picked.len() < k_want {
        for m in search_semantic(table, query, n_syms) {
            if picked.len() >= k_want {
                break;
            }
            if !picked
                .iter()
                .any(|p| p.symbol.module == m.symbol.module && p.symbol.name == m.symbol.name)
            {
                picked.push(m);
            }
        }
    }
    picked
}

/// Rank executable symbols in `table` for an `i32` behavioral `(args, expect_i32)` spec
/// using CAFT++ whole + per-case `TypedSpecEncoder` latent similarity + arity compatibility.
pub fn search_behavioral(
    table: &LatentSymbolTable,
    num_params: usize,
    cases: &[(&[i32], i32)],
    encoder: Option<&TypedSpecEncoder>,
    top_k: usize,
) -> Result<Vec<SymbolMatch>> {
    let (z_spec, q_parts) = if let Some(enc) = encoder.filter(|_| num_params <= MAX_TOKEN_PARAMS) {
        let mut out = encode_i32_cases_typed(enc, num_params, cases)?;
        l2_normalize(&mut out.z_whole);
        for p in &mut out.parts {
            l2_normalize(p);
        }
        (out.z_whole, out.parts)
    } else {
        let z_whole = encode_io_latent(num_params, cases, None)?;
        let probes: Vec<Vec<i32>> = cases.iter().map(|(a, _)| a.to_vec()).collect();
        let outputs: Vec<i32> = cases.iter().map(|(_, y)| *y).collect();
        let parts = compute_behavioral_part_embeddings(num_params, &probes, &outputs, None)?;
        (z_whole, parts)
    };
    let canonical_probes = probe_inputs_for_arity(num_params);
    let mut ranked = Vec::new();
    for sym in &table.symbols {
        if matches!(sym.provider, SymbolProvider::WitOnly { .. }) {
            continue;
        }
        if !sym.sig.params.iter().all(|t| *t == ValType::I32) || sym.sig.results != [ValType::I32] {
            continue;
        }
        let cos_whole = cosine_sim(&z_spec, &sym.z_behavior);
        let part_sim = if !q_parts.is_empty() && !sym.z_behavior_parts.is_empty() {
            caft_attn_pool_similarity(&q_parts, &sym.z_behavior_parts, 6.0).0
        } else {
            cos_whole
        };
        let hybrid = if !q_parts.is_empty() && !sym.z_behavior_parts.is_empty() {
            (1.0 - DEFAULT_CAFT_ALPHA) * cos_whole + DEFAULT_CAFT_ALPHA * part_sim
        } else {
            cos_whole
        };
        let arity_bonus = if sym.sig.params.len() == num_params {
            0.25
        } else if sym.sig.params.len() == 1 && num_params >= 1 {
            0.12
        } else {
            0.0
        };
        let mut probe_bonus = 0.0f32;
        if sym.sig.params.len() == num_params && !sym.probe_outputs.is_empty() {
            let mut matched = 0usize;
            let mut exact_hits = 0usize;
            for (q_args, q_exp) in cases {
                for (p_idx, p_args) in canonical_probes.iter().enumerate() {
                    if *q_args == p_args.as_slice() {
                        if let Some(&p_out) = sym.probe_outputs.get(p_idx) {
                            matched += 1;
                            if p_out == *q_exp {
                                exact_hits += 1;
                            }
                        }
                        break;
                    }
                }
            }
            if matched > 0 {
                let m_f = matched as f32;
                probe_bonus =
                    0.35 * (exact_hits as f32 / m_f) - 0.10 * ((matched - exact_hits) as f32 / m_f);
            }
        }
        let score = hybrid + arity_bonus + probe_bonus;
        ranked.push(SymbolMatch {
            symbol: sym.clone(),
            score,
            reason: format!(
                "cos_behav={cos_whole:.3} part_behav={part_sim:.3} arity={}",
                sym.sig.params.len()
            ),
        });
    }
    ranked.sort_by(|a, b| b.score.total_cmp(&a.score));
    ranked.truncate(top_k.max(1));
    Ok(ranked)
}

#[allow(clippy::type_complexity)]
fn pre_expr_2arg() -> [(&'static str, fn(i32, i32) -> i32, Instr); 9] {
    [
        ("xor", |a, b| a ^ b, Instr::I32Xor),
        ("and", |a, b| a & b, Instr::I32And),
        ("or", |a, b| a | b, Instr::I32Or),
        ("add", i32::wrapping_add, Instr::I32Add),
        ("sub", i32::wrapping_sub, Instr::I32Sub),
        ("mul", i32::wrapping_mul, Instr::I32Mul),
        ("shl", |a, b| a.wrapping_shl(b as u32), Instr::I32Shl),
        ("shr_s", |a, b| a.wrapping_shr(b as u32), Instr::I32ShrS),
        ("eq", |a, b| i32::from(a == b), Instr::I32Eq),
    ]
}

fn verify_and_finish(
    module: Module,
    registry: &HostRegistry,
    cases: &[(Vec<i32>, i32)],
    fuel: u64,
    linked_symbol: Option<LatentSymbol>,
    strategy: String,
    evaluations: usize,
) -> Result<SynthLinkedOutcome> {
    let canonical = if module.func.locals.is_empty() {
        canonicalize_module(&module, EGraphConfig::default())
            .map(|r| r.module)
            .unwrap_or(module)
    } else {
        module
    };
    validate_module(&canonical)?;
    let wasm = lower_module(&canonical)?;
    let allow_keys: Vec<(String, String)> = canonical
        .imports
        .iter()
        .map(|i| (i.module.clone(), i.name.clone()))
        .collect();
    let policy = WasmPolicy {
        allow_imports: !canonical.imports.is_empty(),
        allow_memory: false,
        allow_tables: false,
    };
    let compiled = if canonical.imports.is_empty() {
        check_wasm_policy_with_allowlist(&wasm, policy, None)?;
        CompiledModule::new_with_policy(&wasm, policy, CompileLimits::default())?
    } else {
        let least_priv = registry.allow_only(&allow_keys)?;
        CompiledModule::new_with_host(&wasm, policy, CompileLimits::default(), &least_priv)?
    };
    let mut sess = if canonical.imports.is_empty() {
        compiled.prepare_invoke(&canonical.export_name)?
    } else {
        let least_priv = registry.allow_only(&allow_keys)?;
        compiled.prepare_invoke_with_host(&canonical.export_name, &least_priv)?
    };

    let mut passed = 0usize;
    for (args, expect) in cases {
        let got = sess.invoke_i32_return(
            args,
            Limits {
                fuel,
                max_wall_ms: None,
            },
        )?;
        if got == *expect {
            passed += 1;
        }
    }
    ensure!(
        passed == cases.len(),
        "Wasmtime verification failed ({passed}/{} cases)",
        cases.len()
    );
    Ok(SynthLinkedOutcome {
        module: canonical,
        wasm,
        linked_symbol,
        strategy,
        evaluations,
        cases_passed: passed,
        cases_total: cases.len(),
    })
}

fn build_imported_module(
    sym: &LatentSymbol,
    num_params: usize,
    export_name: &str,
    locals: Vec<ValType>,
    body: Vec<Instr>,
) -> Module {
    Module {
        program_ir_version: PROGRAM_IR_VERSION,
        export_name: export_name.to_string(),
        imports: vec![sym.to_import_decl()],
        memory_pages: None,
        helpers: vec![],
        func: Func {
            sig: FuncSig {
                params: vec![ValType::I32; num_params],
                results: vec![ValType::I32],
            },
            locals,
            body,
        },
    }
}

fn splice_residual_body(
    glue_body: &[Instr],
    u_local_idx: u32,
    call_seq: &[Instr],
) -> (Vec<ValType>, Vec<Instr>) {
    let uses = glue_body
        .iter()
        .filter(|i| matches!(i, Instr::LocalGet { index } if *index == u_local_idx))
        .count();
    if uses <= 1 {
        let mut out = Vec::with_capacity(glue_body.len() + call_seq.len());
        for instr in glue_body {
            if matches!(instr, Instr::LocalGet { index } if *index == u_local_idx) {
                out.extend_from_slice(call_seq);
            } else {
                out.push(instr.clone());
            }
        }
        (vec![], out)
    } else {
        let mut out = Vec::with_capacity(call_seq.len() + 1 + glue_body.len());
        out.extend_from_slice(call_seq);
        out.push(Instr::LocalSet { index: u_local_idx });
        out.extend_from_slice(glue_body);
        (vec![ValType::I32], out)
    }
}

struct CompactSplitMix(u64);
impl CompactSplitMix {
    fn next_u64(&mut self) -> u64 {
        self.0 = self.0.wrapping_add(0x9E37_79B9_7F4A_7C15);
        let mut z = self.0;
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        z ^ (z >> 31)
    }
    fn next_norm(&mut self) -> f32 {
        let u1 = (((self.next_u64() >> 11) as f64 + 0.5) / ((1u64 << 53) as f64)).max(1e-12);
        let u2 = ((self.next_u64() >> 11) as f64) / ((1u64 << 53) as f64);
        ((-2.0 * u1.ln()).sqrt() * (2.0 * std::f64::consts::PI * u2).cos()) as f32
    }
}

fn score_pure_module(m: &Module, cases: &[(Vec<i32>, i32)]) -> (f64, f64) {
    let mut passed = 0usize;
    let mut err = 0.0f64;
    for (args, exp) in cases {
        match eval_pure_i32(&m.func.body, args) {
            Some(got) => {
                if got == *exp {
                    passed += 1;
                }
                err += (1.0 + (i64::from(got) - i64::from(*exp)).abs() as f64).ln();
            }
            None => err += 50.0,
        }
    }
    let n = cases.len().max(1) as f64;
    (passed as f64 / n, -(err / n))
}

fn eval_pure_i32(body: &[Instr], args: &[i32]) -> Option<i32> {
    let mut st = Vec::with_capacity(16);
    for instr in body {
        match instr {
            Instr::I32Const { value } => st.push(*value),
            Instr::LocalGet { index } => st.push(*args.get(*index as usize)?),
            Instr::I32Add => bin_eval(&mut st, i32::wrapping_add)?,
            Instr::I32Sub => bin_eval(&mut st, i32::wrapping_sub)?,
            Instr::I32Mul => bin_eval(&mut st, i32::wrapping_mul)?,
            Instr::I32And => bin_eval(&mut st, |a, b| a & b)?,
            Instr::I32Or => bin_eval(&mut st, |a, b| a | b)?,
            Instr::I32Xor => bin_eval(&mut st, |a, b| a ^ b)?,
            Instr::I32Shl => bin_eval(&mut st, |a, b| a.wrapping_shl(b as u32))?,
            Instr::I32ShrS => bin_eval(&mut st, |a, b| a.wrapping_shr(b as u32))?,
            Instr::I32Eq => bin_eval(&mut st, |a, b| i32::from(a == b))?,
            Instr::I32LtS => bin_eval(&mut st, |a, b| i32::from(a < b))?,
            Instr::I32GtS => bin_eval(&mut st, |a, b| i32::from(a > b))?,
            Instr::I32Eqz => {
                let a = st.pop()?;
                st.push(i32::from(a == 0));
            }
            Instr::Select => {
                let c = st.pop()?;
                let f = st.pop()?;
                let t = st.pop()?;
                st.push(if c != 0 { t } else { f });
            }
            Instr::Drop => {
                st.pop()?;
            }
            Instr::Return => break,
            _ => return None,
        }
    }
    if st.len() == 1 {
        Some(st[0])
    } else {
        None
    }
}

fn bin_eval(st: &mut Vec<i32>, op: fn(i32, i32) -> i32) -> Option<()> {
    let b = st.pop()?;
    let a = st.pop()?;
    st.push(op(a, b));
    Some(())
}

struct ResidualCandidate {
    sym: LatentSymbol,
    cases: Vec<(Vec<i32>, i32)>,
    call_seq: Vec<Instr>,
}

struct UnaryPreTransform {
    name: &'static str,
    eval: fn(i32) -> i32,
    instrs: Vec<Instr>,
}

struct BinaryPostOp {
    name: &'static str,
    eval: fn(i32, i32) -> i32,
    instr: Instr,
}

fn unary_pre_transforms() -> Vec<UnaryPreTransform> {
    vec![
        UnaryPreTransform {
            name: "neg",
            eval: |a| 0i32.wrapping_sub(a),
            instrs: vec![
                Instr::I32Const { value: 0 },
                Instr::LocalGet { index: 0 },
                Instr::I32Sub,
            ],
        },
        UnaryPreTransform {
            name: "bitnot",
            eval: |a| a ^ -1,
            instrs: vec![
                Instr::LocalGet { index: 0 },
                Instr::I32Const { value: -1 },
                Instr::I32Xor,
            ],
        },
        UnaryPreTransform {
            name: "inc",
            eval: |a| a.wrapping_add(1),
            instrs: vec![
                Instr::LocalGet { index: 0 },
                Instr::I32Const { value: 1 },
                Instr::I32Add,
            ],
        },
        UnaryPreTransform {
            name: "dec",
            eval: |a| a.wrapping_sub(1),
            instrs: vec![
                Instr::LocalGet { index: 0 },
                Instr::I32Const { value: 1 },
                Instr::I32Sub,
            ],
        },
    ]
}

fn binary_post_ops() -> [BinaryPostOp; 7] {
    [
        BinaryPostOp {
            name: "add",
            eval: i32::wrapping_add,
            instr: Instr::I32Add,
        },
        BinaryPostOp {
            name: "sub",
            eval: i32::wrapping_sub,
            instr: Instr::I32Sub,
        },
        BinaryPostOp {
            name: "mul",
            eval: i32::wrapping_mul,
            instr: Instr::I32Mul,
        },
        BinaryPostOp {
            name: "and",
            eval: |u, k| u & k,
            instr: Instr::I32And,
        },
        BinaryPostOp {
            name: "or",
            eval: |u, k| u | k,
            instr: Instr::I32Or,
        },
        BinaryPostOp {
            name: "xor",
            eval: |u, k| u ^ k,
            instr: Instr::I32Xor,
        },
        BinaryPostOp {
            name: "shl",
            eval: |u, k| u.wrapping_shl(k as u32),
            instr: Instr::I32Shl,
        },
    ]
}

fn solve_residual_glue(
    decoder: &TypedLatentDecoder,
    encoder: Option<&TypedSpecEncoder>,
    num_params: usize,
    cases: &[(Vec<i32>, i32)],
    cfg: &SynthLinkedConfig,
) -> Result<(Module, usize)> {
    let mut evals = 0usize;
    let mut seen: HashSet<Vec<usize>> = HashSet::new();
    let sig = FuncSig {
        params: vec![ValType::I32; num_params],
        results: vec![ValType::I32],
    };
    let sig_id = typed_sig_id(&sig, false, false);
    let typed_cfg = TypedValConfig {
        params: sig.params.clone(),
        result: ValType::I32,
        locals: Vec::new(),
        memory_pages: None,
        imports: Vec::new(),
        helpers: Vec::new(),
        max_tokens: decoder.config().max_seq_len,
        max_control_depth: 2,
        allow_arena: false,
        i32_lits: vec![],
        i64_lits: vec![],
    };

    let (mut mu, enc_parts) = if let Some(enc) = encoder.filter(|_| num_params <= MAX_TOKEN_PARAMS)
    {
        let pairs: Vec<(&[i32], i32)> = cases.iter().map(|(a, y)| (a.as_slice(), *y)).collect();
        let out = encode_i32_cases_typed(enc, num_params, &pairs)?;
        (out.z_whole, out.parts)
    } else {
        (vec![0.0f32; EMBEDDING_DIM], Vec::new())
    };
    let part_refs: Vec<&[f32]> = enc_parts.iter().map(Vec::as_slice).collect();

    if cfg.smc_particles > 0 {
        if let Ok(particles) = decoder.decode_typed_module_candidates_with_parts_scored(
            &mu,
            &part_refs,
            sig_id,
            typed_cfg.clone(),
            &cfg.export_name,
            cfg.smc_particles,
            cfg.seed,
        ) {
            for (toks, cand_mod, _) in particles {
                if seen.insert(toks) {
                    evals += 1;
                    let sc = score_pure_module(&cand_mod, cases);
                    if sc.0 >= 1.0 {
                        return Ok((cand_mod, evals));
                    }
                }
            }
        }
    }

    let pop_n = cfg.pop_size.max(8);
    let elite_k = (pop_n / 5).max(3).min(pop_n);
    let mut sigma = vec![0.85f32; EMBEDDING_DIM];
    let mut rng = CompactSplitMix(cfg.seed ^ 0xD00D_F00D_1234_5678);

    for _ in 0..cfg.max_iters.max(1) {
        let mut pop = Vec::with_capacity(pop_n);
        pop.push(mu.clone());
        while pop.len() < pop_n {
            let z: Vec<f32> = (0..EMBEDDING_DIM)
                .map(|d| (mu[d] + sigma[d] * rng.next_norm()).clamp(-4.0, 4.0))
                .collect();
            pop.push(z);
        }
        let mut scored = Vec::with_capacity(pop_n);
        for (idx, z) in pop.iter().enumerate() {
            let (toks, cand_mod, _) = decoder.decode_typed_module_with_parts(
                z,
                &part_refs,
                sig_id,
                typed_cfg.clone(),
                &cfg.export_name,
            )?;
            if seen.insert(toks) {
                evals += 1;
            }
            let sc = score_pure_module(&cand_mod, cases);
            if sc.0 >= 1.0 {
                return Ok((cand_mod, evals));
            }
            scored.push((sc, idx));
        }
        scored.sort_by(|a, b| {
            b.0 .0
                .total_cmp(&a.0 .0)
                .then_with(|| b.0 .1.total_cmp(&a.0 .1))
        });
        let inv_k = 1.0 / (elite_k as f32);
        let mut new_mu = vec![0.0f32; EMBEDDING_DIM];
        for &(_, idx) in &scored[..elite_k] {
            for d in 0..EMBEDDING_DIM {
                new_mu[d] += pop[idx][d];
            }
        }
        for v in &mut new_mu {
            *v *= inv_k;
        }
        let mut new_var = vec![0.0f32; EMBEDDING_DIM];
        for &(_, idx) in &scored[..elite_k] {
            for d in 0..EMBEDDING_DIM {
                let diff = pop[idx][d] - new_mu[d];
                new_var[d] += diff * diff;
            }
        }
        for d in 0..EMBEDDING_DIM {
            mu[d] = 0.7 * new_mu[d] + 0.3 * mu[d];
            sigma[d] =
                (0.7 * ((new_var[d] * inv_k).sqrt() + 0.08) + 0.3 * sigma[d]).clamp(0.08, 0.90);
        }
    }

    bail!("residual neural search did not solve all cases")
}

/// Attempt Latent Dynamic Linking synthesis over `table` & `registry` for `cases`.
///
/// Tries ranked behavioral matches for:
/// 1. Direct / argument-permuted linked calls (`f(a)`, `f(a, b)`, `f(b, a)`).
/// 2. Pre-composed expressions (`f(a ^ b)`, `f(a + b)`, `f(-a)`, ... e.g. Hamming distance).
/// 3. Post-composed algebraic residues (`f(x) & 1`, `f(x) * 2`, `a + f(x)`, ...).
/// 4. Compositional Neural Residual Synthesis (`TypedSpecEncoder` + `TypedLatentDecoder`
///    generating glue `(args..., u) -> y` and splicing `CallImport` in place of `u`).
pub fn synthesize_linked(
    table: &LatentSymbolTable,
    registry: &HostRegistry,
    decoder: Option<&TypedLatentDecoder>,
    encoder: Option<&TypedSpecEncoder>,
    cases: &[(Vec<i32>, i32)],
    cfg: &SynthLinkedConfig,
) -> Result<SynthLinkedOutcome> {
    ensure!(!cases.is_empty(), "cases must be non-empty");
    let num_params = cases[0].0.len();
    for c in cases {
        ensure!(c.0.len() == num_params, "inconsistent input arity");
    }

    let case_refs: Vec<(&[i32], i32)> = cases.iter().map(|(a, y)| (a.as_slice(), *y)).collect();
    let ranked = search_behavioral(
        table,
        num_params,
        &case_refs,
        encoder,
        table.symbols.len().max(1),
    )?;
    let mut evals = 0usize;

    // 1. Direct & argument-permuted calls.
    for m in &ranked {
        let sym = &m.symbol;
        if sym.sig.params.len() == num_params {
            let arg_orders: Vec<Vec<usize>> = if num_params == 2 {
                vec![vec![0, 1], vec![1, 0], vec![0, 0], vec![1, 1]]
            } else {
                vec![(0..num_params).collect()]
            };
            for order in arg_orders {
                evals += 1;
                let mut ok = true;
                for (args, exp) in cases {
                    let call_args: Vec<i32> = order.iter().map(|&idx| args[idx]).collect();
                    let Ok(got) = registry.invoke_i32(&sym.module, &sym.name, &call_args) else {
                        ok = false;
                        break;
                    };
                    if got != *exp {
                        ok = false;
                        break;
                    }
                }
                if ok {
                    let mut body: Vec<Instr> = order
                        .iter()
                        .map(|&idx| Instr::LocalGet { index: idx as u32 })
                        .collect();
                    body.push(Instr::CallImport { index: 0 });
                    body.push(Instr::Return);
                    let module =
                        build_imported_module(sym, num_params, &cfg.export_name, vec![], body);
                    return verify_and_finish(
                        module,
                        registry,
                        cases,
                        cfg.fuel,
                        Some(sym.clone()),
                        format!("direct_link({}::{})", sym.module, sym.name),
                        evals,
                    );
                }
            }
        }
    }

    // 2. Pre-composition: f(pre(args)) for unary symbols on 2-arg or 1-arg specs.
    for m in &ranked {
        let sym = &m.symbol;
        if sym.sig.params.len() != 1 {
            continue;
        }
        if num_params == 2 {
            for (op_name, eval_op, op_instr) in pre_expr_2arg() {
                evals += 1;
                let mut ok = true;
                for (args, exp) in cases {
                    let pre = eval_op(args[0], args[1]);
                    let Ok(got) = registry.invoke_i32(&sym.module, &sym.name, &[pre]) else {
                        ok = false;
                        break;
                    };
                    if got != *exp {
                        ok = false;
                        break;
                    }
                }
                if ok {
                    let body = vec![
                        Instr::LocalGet { index: 0 },
                        Instr::LocalGet { index: 1 },
                        op_instr,
                        Instr::CallImport { index: 0 },
                        Instr::Return,
                    ];
                    let module =
                        build_imported_module(sym, num_params, &cfg.export_name, vec![], body);
                    return verify_and_finish(
                        module,
                        registry,
                        cases,
                        cfg.fuel,
                        Some(sym.clone()),
                        format!("pre_compose({}::{}({}))", sym.module, sym.name, op_name),
                        evals,
                    );
                }
            }
        } else if num_params == 1 {
            for pre in unary_pre_transforms() {
                evals += 1;
                if cases.iter().all(|(args, exp)| {
                    registry
                        .invoke_i32(&sym.module, &sym.name, &[(pre.eval)(args[0])])
                        .is_ok_and(|g| g == *exp)
                }) {
                    let mut body = pre.instrs;
                    body.push(Instr::CallImport { index: 0 });
                    body.push(Instr::Return);
                    let module =
                        build_imported_module(sym, num_params, &cfg.export_name, vec![], body);
                    return verify_and_finish(
                        module,
                        registry,
                        cases,
                        cfg.fuel,
                        Some(sym.clone()),
                        format!("pre_compose({}::{}({}))", sym.module, sym.name, pre.name),
                        evals,
                    );
                }
            }
        }
    }

    // 3. Fast algebraic post-composition on u = f(args) + collect candidates for neural residual glue.
    let mut residual_candidates: Vec<ResidualCandidate> = Vec::new();
    for m in &ranked {
        let sym = &m.symbol;
        if sym.sig.params.len() != num_params {
            continue;
        }
        let mut us = Vec::with_capacity(cases.len());
        let mut valid = true;
        for (args, _) in cases {
            let Ok(u) = registry.invoke_i32(&sym.module, &sym.name, args) else {
                valid = false;
                break;
            };
            us.push(u);
        }
        if !valid {
            continue;
        }

        // Quick algebraic post-ops: u <op> const
        let const_cands = [1i32, 2, 3, 4, 7, 8, 15, 16, 31, 42, -1];
        for c in const_cands {
            for pop in binary_post_ops() {
                evals += 1;
                if cases
                    .iter()
                    .zip(us.iter())
                    .all(|((_, exp), &u)| (pop.eval)(u, c) == *exp)
                {
                    let mut body: Vec<Instr> = (0..num_params)
                        .map(|i| Instr::LocalGet { index: i as u32 })
                        .collect();
                    body.push(Instr::CallImport { index: 0 });
                    body.push(Instr::I32Const { value: c });
                    body.push(pop.instr);
                    body.push(Instr::Return);
                    let module =
                        build_imported_module(sym, num_params, &cfg.export_name, vec![], body);
                    return verify_and_finish(
                        module,
                        registry,
                        cases,
                        cfg.fuel,
                        Some(sym.clone()),
                        format!(
                            "post_compose({}::{}, {}_{c})",
                            sym.module, sym.name, pop.name
                        ),
                        evals,
                    );
                }
            }
        }

        if num_params < MAX_TOKEN_PARAMS {
            let res_cases: Vec<(Vec<i32>, i32)> = cases
                .iter()
                .zip(us.iter())
                .map(|((args, exp), &u)| {
                    let mut r = args.clone();
                    r.push(u);
                    (r, *exp)
                })
                .collect();
            let mut call_seq: Vec<Instr> = (0..num_params)
                .map(|i| Instr::LocalGet { index: i as u32 })
                .collect();
            call_seq.push(Instr::CallImport { index: 0 });
            residual_candidates.push(ResidualCandidate {
                sym: sym.clone(),
                cases: res_cases,
                call_seq,
            });
        }
    }

    // 4. Compositional Neural Residual Synthesis over latent symbols.
    // Run fast 1-shot greedy probes across all residual candidates first so any exact
    // latent glue (like `a + popcnt(a)`) resolves immediately regardless of behavioral rank.
    if let Some(dec) = decoder {
        let res_arity = num_params + 1;
        let res_sig = FuncSig {
            params: vec![ValType::I32; res_arity],
            results: vec![ValType::I32],
        };
        let res_sig_id = typed_sig_id(&res_sig, false, false);
        let res_cfg = TypedValConfig {
            params: res_sig.params.clone(),
            result: ValType::I32,
            locals: Vec::new(),
            memory_pages: None,
            imports: Vec::new(),
            helpers: Vec::new(),
            max_tokens: dec.config().max_seq_len,
            max_control_depth: 2,
            allow_arena: false,
            i32_lits: vec![],
            i64_lits: vec![],
        };
        let mut greedy_ranked: Vec<((f64, f64), ResidualCandidate)> =
            Vec::with_capacity(residual_candidates.len());
        for cand in residual_candidates {
            let mut g_score = (-1.0f64, -1e9f64);
            let enc_opt = if let Some(enc) = encoder.filter(|_| res_arity <= MAX_TOKEN_PARAMS) {
                let pairs: Vec<(&[i32], i32)> =
                    cand.cases.iter().map(|(a, y)| (a.as_slice(), *y)).collect();
                encode_i32_cases_typed(enc, res_arity, &pairs).ok()
            } else {
                None
            };
            let (z_init, parts_vec) = match enc_opt {
                Some(o) => (o.z_whole, o.parts),
                None => (vec![0.0f32; EMBEDDING_DIM], Vec::new()),
            };
            let p_refs: Vec<&[f32]> = parts_vec.iter().map(Vec::as_slice).collect();
            if let Ok((_, glue_mod, _)) = dec.decode_typed_module_with_parts(
                &z_init,
                &p_refs,
                res_sig_id,
                res_cfg.clone(),
                &cfg.export_name,
            ) {
                evals += 1;
                let sc = score_pure_module(&glue_mod, &cand.cases);
                if sc.0 >= 1.0 {
                    let (locals, body) = splice_residual_body(
                        &glue_mod.func.body,
                        num_params as u32,
                        &cand.call_seq,
                    );
                    let module = build_imported_module(
                        &cand.sym,
                        num_params,
                        &cfg.export_name,
                        locals,
                        body,
                    );
                    if let Ok(outcome) = verify_and_finish(
                        module,
                        registry,
                        cases,
                        cfg.fuel,
                        Some(cand.sym.clone()),
                        format!(
                            "neural_residual_glue({}::{})",
                            cand.sym.module, cand.sym.name
                        ),
                        evals,
                    ) {
                        return Ok(outcome);
                    }
                }
                g_score = sc;
            }
            greedy_ranked.push((g_score, cand));
        }

        greedy_ranked.sort_by(|a, b| {
            b.0 .0
                .total_cmp(&a.0 .0)
                .then_with(|| b.0 .1.total_cmp(&a.0 .1))
        });

        for (_, cand) in greedy_ranked.into_iter().take(cfg.top_k_residual.max(1)) {
            if let Ok((glue_mod, used_evals)) =
                solve_residual_glue(dec, encoder, res_arity, &cand.cases, cfg)
            {
                evals += used_evals;
                let (locals, body) =
                    splice_residual_body(&glue_mod.func.body, num_params as u32, &cand.call_seq);
                let module =
                    build_imported_module(&cand.sym, num_params, &cfg.export_name, locals, body);
                if let Ok(outcome) = verify_and_finish(
                    module,
                    registry,
                    cases,
                    cfg.fuel,
                    Some(cand.sym.clone()),
                    format!(
                        "neural_residual_glue({}::{})",
                        cand.sym.module, cand.sym.name
                    ),
                    evals,
                ) {
                    return Ok(outcome);
                }
            }
        }
    }

    bail!("no linked symbol or latent glue composition satisfied all cases")
}
