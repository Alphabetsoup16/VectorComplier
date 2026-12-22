//! LILO / Stitch frequent verified subroutine mining for Latent Dynamic Linking (`vc-link`).
//!
//! Extracts repeated pure-`i32` expression subtrees across a corpus of validated Program IR v2
//! modules, normalizes parameter leaves (`LocalGet` -> `p0..pk`), lowers each candidate to Wasm,
//! verifies it under `vc-verify`, hashes with SHA-256, and projects it into a [`LatentSymbolTable`].

use std::collections::{BTreeMap, HashMap, HashSet};
use std::fs;
use std::path::Path;

use anyhow::Result;
use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};
use vc_bridge::TypedSpecEncoder;
use vc_ir::{validate_module, Func, FuncSig, Instr, Module, ValType, PROGRAM_IR_VERSION};
use vc_lower_wasm::lower_module;
use vc_verify::{CompileLimits, CompiledModule, Limits, WasmPolicy};

use crate::embed::{
    compute_behavioral_part_embeddings, compute_semantic_embedding,
    compute_semantic_part_embeddings, encode_io_latent, probe_inputs_for_arity,
};
use crate::symbol::{
    compute_module_ir_sha256, compute_semantic_id, LatentSymbol, LatentSymbolTable,
    RoutineContract, SymbolEvidence, SymbolProvider,
};

#[derive(Clone, Debug, PartialEq, Eq, Hash)]
enum ExprNode {
    Param(usize),
    Const(i32),
    Unary(&'static str, Box<ExprNode>),
    Binary(&'static str, Box<ExprNode>, Box<ExprNode>),
    Ternary(&'static str, Box<ExprNode>, Box<ExprNode>, Box<ExprNode>),
}

impl ExprNode {
    fn size(&self) -> usize {
        match self {
            Self::Param(_) | Self::Const(_) => 1,
            Self::Unary(_, a) => 1 + a.size(),
            Self::Binary(_, a, b) => 1 + a.size() + b.size(),
            Self::Ternary(_, a, b, c) => 1 + a.size() + b.size() + c.size(),
        }
    }

    fn normalize(&self, map: &mut HashMap<usize, usize>) -> ExprNode {
        match self {
            Self::Param(idx) => {
                let next = map.len();
                let mapped = *map.entry(*idx).or_insert(next);
                Self::Param(mapped)
            }
            Self::Const(v) => Self::Const(*v),
            Self::Unary(op, a) => Self::Unary(op, Box::new(a.normalize(map))),
            Self::Binary(op, a, b) => {
                Self::Binary(op, Box::new(a.normalize(map)), Box::new(b.normalize(map)))
            }
            Self::Ternary(op, a, b, c) => Self::Ternary(
                op,
                Box::new(a.normalize(map)),
                Box::new(b.normalize(map)),
                Box::new(c.normalize(map)),
            ),
        }
    }

    fn canonical_key(&self) -> String {
        match self {
            Self::Param(i) => format!("p{i}"),
            Self::Const(v) => v.to_string(),
            Self::Unary(op, a) => format!("({op} {})", a.canonical_key()),
            Self::Binary(op, a, b) => {
                format!("({op} {} {})", a.canonical_key(), b.canonical_key())
            }
            Self::Ternary(op, a, b, c) => {
                format!(
                    "({op} {} {} {})",
                    a.canonical_key(),
                    b.canonical_key(),
                    c.canonical_key()
                )
            }
        }
    }

    fn emit_instrs(&self, out: &mut Vec<Instr>) {
        match self {
            Self::Param(i) => out.push(Instr::LocalGet { index: *i as u32 }),
            Self::Const(v) => out.push(Instr::I32Const { value: *v }),
            Self::Unary(op, a) => {
                a.emit_instrs(out);
                if *op == "eqz" {
                    out.push(Instr::I32Eqz);
                }
            }
            Self::Binary(op, a, b) => {
                a.emit_instrs(out);
                b.emit_instrs(out);
                let instr = match *op {
                    "add" => Instr::I32Add,
                    "sub" => Instr::I32Sub,
                    "mul" => Instr::I32Mul,
                    "and" => Instr::I32And,
                    "or" => Instr::I32Or,
                    "xor" => Instr::I32Xor,
                    "shl" => Instr::I32Shl,
                    "shrs" => Instr::I32ShrS,
                    "eq" => Instr::I32Eq,
                    "lts" => Instr::I32LtS,
                    "gts" => Instr::I32GtS,
                    _ => unreachable!(),
                };
                out.push(instr);
            }
            Self::Ternary(_, a, b, c) => {
                a.emit_instrs(out);
                b.emit_instrs(out);
                c.emit_instrs(out);
                out.push(Instr::Select);
            }
        }
    }

    fn collect_subtrees<'a>(&'a self, acc: &mut Vec<&'a ExprNode>) {
        acc.push(self);
        match self {
            Self::Param(_) | Self::Const(_) => {}
            Self::Unary(_, a) => a.collect_subtrees(acc),
            Self::Binary(_, a, b) => {
                a.collect_subtrees(acc);
                b.collect_subtrees(acc);
            }
            Self::Ternary(_, a, b, c) => {
                a.collect_subtrees(acc);
                b.collect_subtrees(acc);
                c.collect_subtrees(acc);
            }
        }
    }
}

fn parse_pure_exprs(module: &Module) -> Vec<ExprNode> {
    if !module.imports.is_empty()
        || module.memory_pages.is_some()
        || !module.func.locals.is_empty()
        || !module.func.sig.params.iter().all(|t| *t == ValType::I32)
        || module.func.sig.results != [ValType::I32]
    {
        return Vec::new();
    }
    let mut stack: Vec<ExprNode> = Vec::new();
    let mut roots = Vec::new();
    for instr in &module.func.body {
        match instr {
            Instr::LocalGet { index } => stack.push(ExprNode::Param(*index as usize)),
            Instr::I32Const { value } => stack.push(ExprNode::Const(*value)),
            Instr::I32Eqz => {
                let Some(a) = stack.pop() else {
                    return Vec::new();
                };
                stack.push(ExprNode::Unary("eqz", Box::new(a)));
            }
            Instr::I32Add
            | Instr::I32Sub
            | Instr::I32Mul
            | Instr::I32And
            | Instr::I32Or
            | Instr::I32Xor
            | Instr::I32Shl
            | Instr::I32ShrS
            | Instr::I32Eq
            | Instr::I32LtS
            | Instr::I32GtS => {
                let (Some(b), Some(a)) = (stack.pop(), stack.pop()) else {
                    return Vec::new();
                };
                let op = match instr {
                    Instr::I32Add => "add",
                    Instr::I32Sub => "sub",
                    Instr::I32Mul => "mul",
                    Instr::I32And => "and",
                    Instr::I32Or => "or",
                    Instr::I32Xor => "xor",
                    Instr::I32Shl => "shl",
                    Instr::I32ShrS => "shrs",
                    Instr::I32Eq => "eq",
                    Instr::I32LtS => "lts",
                    Instr::I32GtS => "gts",
                    _ => unreachable!(),
                };
                stack.push(ExprNode::Binary(op, Box::new(a), Box::new(b)));
            }
            Instr::Select => {
                let (Some(c), Some(b), Some(a)) = (stack.pop(), stack.pop(), stack.pop()) else {
                    return Vec::new();
                };
                stack.push(ExprNode::Ternary(
                    "select",
                    Box::new(a),
                    Box::new(b),
                    Box::new(c),
                ));
            }
            Instr::Drop => {
                stack.pop();
            }
            Instr::Return => {
                if let Some(top) = stack.pop() {
                    roots.push(top);
                }
                break;
            }
            _ => return Vec::new(),
        }
    }
    roots
}

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct MinedSubroutine {
    pub name: String,
    pub canonical_expr: String,
    pub arity: usize,
    pub node_count: usize,
    pub occurrences: usize,
    pub module_support: usize,
    pub compression_gain: usize,
    pub wasm_bytes_len: usize,
    pub sha256: String,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub wasm_path: Option<String>,
    pub module: Module,
}

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct MineReport {
    pub corpus_size: usize,
    pub candidate_subtrees: usize,
    pub mined: Vec<MinedSubroutine>,
    pub symbol_table: LatentSymbolTable,
}

/// Mine frequent pure-`i32` subtrees (LILO / Stitch style) across `modules`, compile and verify each
/// extracted subroutine in Wasmtime, optionally save `.wasm` + `mined_library.vlst.json` under
/// `out_wasm_dir`, and return their projected [`LatentSymbolTable`].
pub fn mine_verified_library(
    modules: &[Module],
    out_wasm_dir: Option<&Path>,
    encoder: Option<&TypedSpecEncoder>,
    min_freq: usize,
    max_extracts: usize,
) -> Result<MineReport> {
    struct Entry {
        expr: ExprNode,
        arity: usize,
        node_count: usize,
        occurrences: usize,
        modules: HashSet<usize>,
    }

    let mut table_counts: BTreeMap<String, Entry> = BTreeMap::new();
    for (mod_idx, m) in modules.iter().enumerate() {
        for root in parse_pure_exprs(m) {
            let mut subtrees = Vec::new();
            root.collect_subtrees(&mut subtrees);
            for sub in subtrees {
                let sz = sub.size();
                if sz < 3 {
                    continue;
                }
                let mut param_map = HashMap::new();
                let norm = sub.normalize(&mut param_map);
                let arity = param_map.len();
                if arity == 0 || arity > 4 {
                    continue;
                }
                let key = norm.canonical_key();
                let entry = table_counts.entry(key).or_insert_with(|| Entry {
                    expr: norm,
                    arity,
                    node_count: sz,
                    occurrences: 0,
                    modules: HashSet::new(),
                });
                entry.occurrences += 1;
                entry.modules.insert(mod_idx);
            }
        }
    }

    let threshold = min_freq.max(2);
    let mut ranked: Vec<(usize, String, Entry)> = table_counts
        .into_iter()
        .filter(|(_, e)| e.occurrences >= threshold)
        .map(|(k, e)| {
            let gain = (e.occurrences - 1) * (e.node_count - 1);
            (gain, k, e)
        })
        .collect();
    ranked.sort_by(|a, b| {
        b.0.cmp(&a.0)
            .then_with(|| b.2.node_count.cmp(&a.2.node_count))
    });

    if let Some(dir) = out_wasm_dir {
        fs::create_dir_all(dir)?;
    }

    let mut mined = Vec::new();
    let mut symbol_table = LatentSymbolTable::new();
    for (gain, key, entry) in ranked.into_iter().take(max_extracts.max(1)) {
        let sig = FuncSig {
            params: vec![ValType::I32; entry.arity],
            results: vec![ValType::I32],
        };
        let contract = RoutineContract::default();
        let semantic_id = compute_semantic_id(&key, &sig, Some(&contract), PROGRAM_IR_VERSION);
        let name = format!("mined_{}", &semantic_id[4..16]);
        let mut body = Vec::new();
        entry.expr.emit_instrs(&mut body);
        body.push(Instr::Return);
        let sub_mod = Module {
            program_ir_version: PROGRAM_IR_VERSION,
            export_name: name.clone(),
            imports: Vec::new(),
            memory_pages: None,
            helpers: vec![],
            func: Func {
                sig,
                locals: Vec::new(),
                body,
            },
        };
        if validate_module(&sub_mod).is_err() {
            continue;
        }
        let Ok(wasm_bytes) = lower_module(&sub_mod) else {
            continue;
        };
        let Ok(compiled) = CompiledModule::new_with_policy(
            &wasm_bytes,
            WasmPolicy::default(),
            CompileLimits::default(),
        ) else {
            continue;
        };
        let probes = probe_inputs_for_arity(entry.arity);
        let mut probe_outputs = Vec::with_capacity(probes.len());
        let lim = Limits {
            fuel: 50_000,
            max_wall_ms: None,
        };
        let mut ok_exec = true;
        for args in &probes {
            let Ok(out) = compiled.invoke_i32_return(&name, args, lim) else {
                ok_exec = false;
                break;
            };
            probe_outputs.push(out);
        }
        if !ok_exec {
            continue;
        }

        let sha256 = hex::encode(Sha256::digest(&wasm_bytes));
        let ir_sha256 = compute_module_ir_sha256(&sub_mod)?;
        let wasm_path_str = if let Some(dir) = out_wasm_dir {
            let p = dir.join(format!("{name}.wasm"));
            fs::write(&p, &wasm_bytes)?;
            Some(p.display().to_string())
        } else {
            None
        };

        let doc = format!(
            "Mined Stitch subroutine {key} (occurrences={}, modules={})",
            entry.occurrences,
            entry.modules.len()
        );
        let tags = vec![
            "mined".to_string(),
            "lilo".to_string(),
            "stitch".to_string(),
        ];
        let sig = sub_mod.func.sig.clone();
        let probe_refs: Vec<(&[i32], i32)> = probes
            .iter()
            .zip(probe_outputs.iter().copied())
            .map(|(a, y)| (a.as_slice(), y))
            .collect();
        let z_behavior = encode_io_latent(entry.arity, &probe_refs, encoder)?;
        let z_semantic = compute_semantic_embedding("mined.lib", &name, &sig, &doc, &tags);

        let z_semantic_parts = compute_semantic_part_embeddings(
            "mined.lib",
            &name,
            &sig,
            &doc,
            &tags,
            Some(&contract),
        );
        let z_behavior_parts =
            compute_behavioral_part_embeddings(entry.arity, &probes, &probe_outputs, encoder)?;

        let evidence = SymbolEvidence {
            status: "observed_probes".to_string(),
            probes_passed: probe_outputs.len() as u32,
            probes_total: probes.len() as u32,
            checker_version: "vc-link-mine-v1".to_string(),
            assumptions: vec!["arity_probe_subset".to_string()],
        };

        symbol_table.upsert(LatentSymbol {
            module: "mined.lib".to_string(),
            name: name.clone(),
            sig,
            doc,
            tags,
            provider: match &wasm_path_str {
                Some(p) => SymbolProvider::WasmFile {
                    path: p.clone(),
                    sha256: sha256.clone(),
                },
                None => SymbolProvider::InlineIr {
                    module: sub_mod.clone(),
                    ir_sha256,
                },
            },
            contract: Some(contract),
            z_behavior,
            z_semantic,
            probe_outputs,
            z_semantic_parts,
            z_behavior_parts,
            semantic_id: Some(semantic_id),
            evidence: Some(evidence),
        });

        mined.push(MinedSubroutine {
            name,
            canonical_expr: key,
            arity: entry.arity,
            node_count: entry.node_count,
            occurrences: entry.occurrences,
            module_support: entry.modules.len(),
            compression_gain: gain,
            wasm_bytes_len: wasm_bytes.len(),
            sha256,
            wasm_path: wasm_path_str,
            module: sub_mod,
        });
    }

    let report = MineReport {
        corpus_size: modules.len(),
        candidate_subtrees: mined.len(),
        mined,
        symbol_table,
    };
    if let Some(dir) = out_wasm_dir {
        report
            .symbol_table
            .save_json(&dir.join("mined_library.vlst.json"))?;
    }
    Ok(report)
}
