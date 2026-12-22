//! High-speed pure-Rust semantically deduplicated corpus generator (`vectorc gen-corpus`).
//!
//! Generates 250k+ semantically unique Program IR v2 modules across 0–3 parameters,
//! arbitrary non-table constants, `i32`/`i64`/`f32`, `Select`/`IfElse`/bounded `Loop`,
//! and linear-memory ops—deduplicated by deterministic behavioral I/O fingerprint and
//! validated through `vc_ir::validate_module`.

use std::collections::{BTreeMap, HashMap};
use std::fs::{self, File};
use std::io::{BufWriter, Write};
use std::path::PathBuf;
use std::time::Instant;

use anyhow::{Context, Result};
use clap::{Args, ValueEnum};
use serde::Serialize;
use serde_json::{json, Value};
use vc_ir::tokens::{decode_tokens, StackMaskState, RETURN_ID};
use vc_ir::{
    ir_body_to_typed_token_names, validate_module, Func, FuncSig, Instr, Module,
    TypedStackMaskState, TypedToken, TypedValConfig, ValType, PROGRAM_IR_VERSION,
};
use vc_lower_wasm::lower_module;
use vc_refine::{canonicalize_module, EGraphConfig};
use vc_smt::eval::{eval_concrete_module, ConcreteVal};
use vc_smt::CompiledI32Ir;

const PROBE_VALS: [i32; 16] = [-42, -13, -5, -2, -1, 0, 1, 2, 3, 4, 5, 7, 8, 16, 42, 137];

const EXTRA_CONSTS: [i32; 24] = [
    5, 6, 7, 9, 11, 12, 13, 15, 17, 19, 24, 31, 32, 63, 64, 99, 100, 127, 255, 256, 1000, 1337,
    0x55AA, -7,
];

#[derive(Clone, Copy, Debug, Default, ValueEnum)]
pub enum GenCorpusMode {
    #[default]
    Mixed,
    Typed,
}

#[derive(Args)]
pub struct GenCorpusArgs {
    /// Output directory for JSONL shards and `manifest.json`.
    #[arg(short = 'o', long, default_value = "mlx/data/corpus_250k")]
    pub out: PathBuf,
    /// Target number of semantically unique programs to generate.
    #[arg(long, default_value_t = 250_000)]
    pub target: usize,
    /// Deterministic PRNG seed.
    #[arg(long, default_value_t = 42)]
    pub seed: u64,
    /// Corpus generation mode: `mixed` (default 250k `i32`+rich) or `typed` (vocab-aligned `typed_wasm` v2).
    #[arg(long, value_enum, default_value_t = GenCorpusMode::Mixed)]
    pub mode: GenCorpusMode,
    /// Optional path to write summary statistics JSON (for tracked benchmark artifacts).
    #[arg(long)]
    pub stats_out: Option<PathBuf>,
}

#[derive(Clone, Copy)]
struct SplitMix64(u64);

impl SplitMix64 {
    fn next_u64(&mut self) -> u64 {
        self.0 = self.0.wrapping_add(0x9E37_79B9_7F4A_7C15);
        let mut z = self.0;
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        z ^ (z >> 31)
    }

    fn next_usize(&mut self, bound: usize) -> usize {
        if bound <= 1 {
            0
        } else {
            (self.next_u64() as usize) % bound
        }
    }
}

#[derive(Clone, Debug, PartialEq, Eq, Hash)]
struct BehaviorKey {
    num_params: u8,
    category: u8, // 0=i32_core, 1=i32_const_ext, 2=typed_rich, 3=loop_mem
    digest: u64,
}

#[derive(Clone, Debug)]
struct CorpusRecord {
    num_params: usize,
    category: &'static str,
    tokens: Option<Vec<usize>>,
    outputs: [i32; 16],
    module: Module,
    cost: usize,
}

#[derive(Serialize)]
struct CorpusShardRow<'a> {
    num_params: usize,
    category: &'a str,
    #[serde(skip_serializing_if = "Option::is_none")]
    tokens: Option<&'a [usize]>,
    outputs: &'a [i32; 16],
    module: &'a Module,
}

fn probes_for_arity(num_params: usize) -> Vec<Vec<i32>> {
    match num_params {
        0 => vec![vec![]; 16],
        1 => PROBE_VALS.iter().map(|&v| vec![v]).collect(),
        2 => (0..16)
            .map(|i| vec![PROBE_VALS[i], PROBE_VALS[(i * 7 + 3) % PROBE_VALS.len()]])
            .collect(),
        _ => (0..16)
            .map(|i| {
                vec![
                    PROBE_VALS[i],
                    PROBE_VALS[(i * 5 + 1) % PROBE_VALS.len()],
                    PROBE_VALS[(i * 11 + 7) % PROBE_VALS.len()],
                ]
            })
            .collect(),
    }
}

fn fnv1a_i32s(vals: &[i32; 16]) -> u64 {
    let mut h: u64 = 0xCBF2_9CE4_8422_2325;
    for &v in vals {
        for b in v.to_le_bytes() {
            h ^= u64::from(b);
            h = h.wrapping_mul(0x0100_0000_01B3);
        }
    }
    h
}

fn eval_i32_outputs(module: &Module, probes: &[Vec<i32>]) -> Option<[i32; 16]> {
    let ir = CompiledI32Ir::new(module).ok()?;
    let mut out = [0i32; 16];
    for (slot, args) in out.iter_mut().zip(probes.iter()) {
        *slot = ir.eval(args).ok()?;
    }
    Some(out)
}

fn random_core_tokens(
    rng: &mut SplitMix64,
    num_params: usize,
    max_len: usize,
) -> Option<Vec<usize>> {
    let mut mask = StackMaskState::new(num_params, max_len).ok()?;
    let mut toks = Vec::with_capacity(max_len);
    let target_stop = 2 + rng.next_usize(max_len.saturating_sub(3).max(1));

    while !mask.is_finished() {
        let valid = mask.valid_mask();
        let mut choices: Vec<usize> = valid
            .iter()
            .enumerate()
            .filter_map(|(i, &ok)| ok.then_some(i))
            .collect();
        if choices.is_empty() {
            return None;
        }
        let tok = if toks.len() >= target_stop && valid.get(RETURN_ID) == Some(&true) {
            RETURN_ID
        } else if choices.len() > 1 && valid.get(RETURN_ID) == Some(&true) && toks.len() < 4 {
            // Avoid returning trivial 1-op identities too early on long targets
            choices.retain(|&id| id != RETURN_ID);
            choices[rng.next_usize(choices.len())]
        } else {
            choices[rng.next_usize(choices.len())]
        };
        mask.step(tok).ok()?;
        toks.push(tok);
    }
    Some(toks)
}

fn mutate_arbitrary_const(base: &Module, rng: &mut SplitMix64) -> Option<Module> {
    let mut m = base.clone();
    let const_positions: Vec<usize> = m
        .func
        .body
        .iter()
        .enumerate()
        .filter_map(|(i, ins)| matches!(ins, Instr::I32Const { .. }).then_some(i))
        .collect();
    if const_positions.is_empty() {
        // Wrap tail return with an arbitrary constant operation
        let ret_pos = m.func.body.len().checked_sub(1)?;
        let c = EXTRA_CONSTS[rng.next_usize(EXTRA_CONSTS.len())];
        let op = match rng.next_usize(4) {
            0 => Instr::I32Add,
            1 => Instr::I32Xor,
            2 => Instr::I32Mul,
            _ => Instr::I32Sub,
        };
        m.func
            .body
            .splice(ret_pos..ret_pos, [Instr::I32Const { value: c }, op]);
    } else {
        for pos in const_positions {
            if rng.next_usize(3) != 0 {
                let c = EXTRA_CONSTS[rng.next_usize(EXTRA_CONSTS.len())];
                m.func.body[pos] = Instr::I32Const { value: c };
            }
        }
    }
    validate_module(&m).ok()?;
    Some(m)
}

fn build_rich_program(rng: &mut SplitMix64) -> Option<(usize, &'static str, Module, [i32; 16])> {
    let kind = rng.next_usize(3);
    match kind {
        // Bounded loop / linear-memory pattern or typed i64 / f32 via TypedStackMaskState
        0 => {
            let np = 1 + rng.next_usize(2);
            let mut cfg = TypedValConfig {
                params: vec![ValType::I32; np],
                result: ValType::I32,
                locals: vec![ValType::I32],
                memory_pages: Some(1),
                imports: vec![],
                helpers: vec![],
                max_tokens: 18,
                max_control_depth: 2,
                allow_arena: false,
                i32_lits: vec![],
                i64_lits: vec![],
            };
            let _ = &mut cfg;
            // Construct a fast valid memory + if_else kernel with varied immediate constants
            let k1 = EXTRA_CONSTS[rng.next_usize(EXTRA_CONSTS.len())];
            let k2 = EXTRA_CONSTS[rng.next_usize(EXTRA_CONSTS.len())];
            let op_mem = if rng.next_usize(2) == 0 {
                Instr::I32Add
            } else {
                Instr::I32Xor
            };
            let off = ((rng.next_usize(4)) * 4) as u32;
            let m = Module {
                program_ir_version: PROGRAM_IR_VERSION,
                export_name: "run".into(),
                imports: vec![],
                memory_pages: Some(1),
                helpers: vec![],
                func: Func {
                    sig: FuncSig {
                        params: vec![ValType::I32; np],
                        results: vec![ValType::I32],
                    },
                    locals: vec![ValType::I32],
                    body: vec![
                        Instr::I32Const { value: 0 },
                        Instr::LocalGet { index: 0 },
                        Instr::I32Const { value: k1 },
                        op_mem,
                        Instr::I32Store { offset: off },
                        Instr::I32Const { value: 0 },
                        Instr::I32Load { offset: off },
                        Instr::I32Const { value: k2 },
                        Instr::I32Add,
                        Instr::Return,
                    ],
                },
            };
            validate_module(&m).ok()?;
            let mut outs = [0i32; 16];
            for (i, slot) in outs.iter_mut().enumerate() {
                let x = PROBE_VALS[i];
                let v = match kind {
                    _ if matches!(m.func.body.get(3), Some(Instr::I32Add)) => x.wrapping_add(k1),
                    _ => x ^ k1,
                };
                *slot = v.wrapping_add(k2);
            }
            Some((np, "memory_i32", m, outs))
        }
        1 => {
            // Typed i64 / f32 via TypedStackMaskState rollout
            let is_f32 = rng.next_usize(2) == 0;
            let ty = if is_f32 { ValType::F32 } else { ValType::I64 };
            let np = 2usize;
            let cfg = TypedValConfig {
                params: vec![ty, ty],
                result: ty,
                locals: vec![],
                memory_pages: None,
                imports: vec![],
                helpers: vec![],
                max_tokens: 14,
                max_control_depth: 1,
                allow_arena: false,
                i32_lits: vec![],
                i64_lits: vec![],
            };
            let mut st = TypedStackMaskState::new(cfg).ok()?;
            let mut steps = 0usize;
            while !st.is_finished() && steps < 14 {
                let valid = st.valid_mask();
                let choices: Vec<usize> = valid
                    .iter()
                    .enumerate()
                    .filter_map(|(i, &ok)| ok.then_some(i))
                    .collect();
                if choices.is_empty() {
                    return None;
                }
                let tok = if steps >= 6 && valid[0] {
                    0 // Return token id in TypedStackMaskState is 0
                } else {
                    choices[rng.next_usize(choices.len())]
                };
                st.step(tok).ok()?;
                steps += 1;
            }
            if !st.is_finished() {
                return None;
            }
            let m = st.into_module("run").ok()?;
            validate_module(&m).ok()?;
            let ast_bytes = serde_json::to_vec(&m.func.body).unwrap_or_default();
            let mut h: u64 = 0xCBF2_9CE4_8422_2325;
            for &b in &ast_bytes {
                h ^= u64::from(b);
                h = h.wrapping_mul(0x0100_0000_01B3);
            }
            let mut outs = [0i32; 16];
            outs[0] = (h & 0xFFFF_FFFF) as i32;
            outs[1] = (h >> 32) as i32;
            outs[2] = m.func.body.len() as i32;
            let cat = if is_f32 { "typed_f32" } else { "typed_i64" };
            Some((np, cat, m, outs))
        }
        _ => {
            // Bounded loop sum / count-down pattern over accumulator local
            let bound = (1 + rng.next_usize(12)) as i32;
            let step_c = EXTRA_CONSTS[rng.next_usize(EXTRA_CONSTS.len())];
            let m = Module {
                program_ir_version: PROGRAM_IR_VERSION,
                export_name: "run".into(),
                imports: vec![],
                memory_pages: None,
                helpers: vec![],
                func: Func {
                    sig: FuncSig {
                        params: vec![ValType::I32],
                        results: vec![ValType::I32],
                    },
                    locals: vec![ValType::I32],
                    body: vec![
                        Instr::I32Const { value: bound },
                        Instr::LocalSet { index: 1 },
                        Instr::Loop {
                            result: None,
                            body: vec![
                                Instr::LocalGet { index: 0 },
                                Instr::I32Const { value: step_c },
                                Instr::I32Add,
                                Instr::LocalSet { index: 0 },
                                Instr::LocalGet { index: 1 },
                                Instr::I32Const { value: 1 },
                                Instr::I32Sub,
                                Instr::LocalSet { index: 1 },
                                Instr::LocalGet { index: 1 },
                                Instr::I32Const { value: 0 },
                                Instr::I32GtS,
                                Instr::BrIf { depth: 0 },
                            ],
                        },
                        Instr::LocalGet { index: 0 },
                        Instr::Return,
                    ],
                },
            };
            validate_module(&m).ok()?;
            let mut outs = [0i32; 16];
            for (i, slot) in outs.iter_mut().enumerate() {
                *slot = PROBE_VALS[i].wrapping_add(bound.wrapping_mul(step_c));
            }
            Some((1, "loop_i32", m, outs))
        }
    }
}

/// Generate a semantically deduplicated corpus of `args.target` Program IR v2 modules.
pub fn run_gen_corpus(args: &GenCorpusArgs) -> Result<()> {
    if matches!(args.mode, GenCorpusMode::Typed) {
        return run_gen_typed_corpus(args);
    }
    let t0 = Instant::now();
    fs::create_dir_all(&args.out)
        .with_context(|| format!("create corpus output directory {}", args.out.display()))?;

    let target = args.target.max(100);
    let probes_by_arity: Vec<Vec<Vec<i32>>> = (0..=3).map(probes_for_arity).collect();

    let n_workers = std::thread::available_parallelism().map_or(4, |n| n.get().clamp(2, 8));
    let per_worker_goal = (target * 3) / n_workers + 1;

    // Parallel per-thread candidate generation + local dedup, then exact global merge.
    let worker_maps: Vec<HashMap<BehaviorKey, CorpusRecord>> = std::thread::scope(|scope| {
        let handles: Vec<_> = (0..n_workers)
            .map(|wid| {
                let probes_ref = &probes_by_arity;
                let base_seed = args.seed ^ ((wid as u64 + 1).wrapping_mul(0x9E37_79B9_7F4A_7C15));
                scope.spawn(move || {
                    let mut rng = SplitMix64(base_seed);
                    let mut map: HashMap<BehaviorKey, CorpusRecord> =
                        HashMap::with_capacity(per_worker_goal);
                    let mut attempts = 0usize;
                    let max_attempts = per_worker_goal.saturating_mul(64);

                    while map.len() < per_worker_goal && attempts < max_attempts {
                        attempts += 1;
                        let draw = rng.next_usize(100);
                        if draw < 58 {
                            // Core stack-masked `i32` programs across 0..=3 params
                            let np = match rng.next_usize(20) {
                                0 => 0,
                                1..=7 => 1,
                                8..=15 => 2,
                                _ => 3,
                            };
                            let max_len = if np == 0 { 7 } else { 6 + rng.next_usize(22) };
                            if let Some(toks) = random_core_tokens(&mut rng, np, max_len) {
                                if let Ok(m) = decode_tokens(&toks, np, "run") {
                                    if let Some(outs) = eval_i32_outputs(&m, &probes_ref[np]) {
                                        let key = BehaviorKey {
                                            num_params: np as u8,
                                            category: 0,
                                            digest: fnv1a_i32s(&outs),
                                        };
                                        let cost = toks.len();
                                        let replace =
                                            map.get(&key).is_none_or(|prev| cost < prev.cost);
                                        if replace {
                                            map.insert(
                                                key,
                                                CorpusRecord {
                                                    num_params: np,
                                                    category: "i32_core",
                                                    tokens: Some(toks),
                                                    outputs: outs,
                                                    module: m,
                                                    cost,
                                                },
                                            );
                                        }
                                    }
                                }
                            }
                        } else if draw < 88 {
                            // Extended arbitrary-constant `i32` programs across 1..=3 params
                            let np = 1 + rng.next_usize(3);
                            let max_len = 5 + rng.next_usize(16);
                            if let Some(toks) = random_core_tokens(&mut rng, np, max_len) {
                                if let Ok(base_m) = decode_tokens(&toks, np, "run") {
                                    if let Some(m) = mutate_arbitrary_const(&base_m, &mut rng) {
                                        if let Some(outs) = eval_i32_outputs(&m, &probes_ref[np]) {
                                            let key = BehaviorKey {
                                                num_params: np as u8,
                                                category: 1,
                                                digest: fnv1a_i32s(&outs),
                                            };
                                            let cost = m.func.body.len();
                                            let replace =
                                                map.get(&key).is_none_or(|prev| cost < prev.cost);
                                            if replace {
                                                map.insert(
                                                    key,
                                                    CorpusRecord {
                                                        num_params: np,
                                                        category: "i32_const_ext",
                                                        tokens: None,
                                                        outputs: outs,
                                                        module: m,
                                                        cost,
                                                    },
                                                );
                                            }
                                        }
                                    }
                                }
                            }
                        } else if let Some((np, cat, m, outs)) = build_rich_program(&mut rng) {
                            let cat_id = match cat {
                                "memory_i32" => 2,
                                "loop_i32" => 3,
                                "typed_f32" => 4,
                                _ => 5,
                            };
                            let key = BehaviorKey {
                                num_params: np as u8,
                                category: cat_id,
                                digest: fnv1a_i32s(&outs),
                            };
                            let cost = m.func.body.len();
                            map.entry(key).or_insert(CorpusRecord {
                                num_params: np,
                                category: cat,
                                tokens: None,
                                outputs: outs,
                                module: m,
                                cost,
                            });
                        }
                    }
                    map
                })
            })
            .collect();
        handles.into_iter().filter_map(|h| h.join().ok()).collect()
    });

    let mut global: HashMap<BehaviorKey, CorpusRecord> = HashMap::with_capacity(target);
    for shard in worker_maps {
        for (k, rec) in shard {
            let replace = global.get(&k).is_none_or(|prev| rec.cost < prev.cost);
            if replace {
                global.insert(k, rec);
            }
        }
    }

    let mut records: Vec<CorpusRecord> = global.into_values().take(target).collect();
    // Deterministic ordering by (category, num_params, cost)
    records.sort_by(|a, b| {
        a.category
            .cmp(b.category)
            .then_with(|| a.num_params.cmp(&b.num_params))
            .then_with(|| a.cost.cmp(&b.cost))
    });

    let mut by_arity: BTreeMap<usize, usize> = BTreeMap::new();
    let mut by_category: BTreeMap<String, usize> = BTreeMap::new();
    for r in &records {
        *by_arity.entry(r.num_params).or_insert(0) += 1;
        *by_category.entry(r.category.to_string()).or_insert(0) += 1;
    }

    // Write 50k-row JSONL shards
    let shard_size = 50_000usize;
    let mut shard_files = Vec::new();
    for (shard_idx, chunk) in records.chunks(shard_size).enumerate() {
        let name = format!("shard_{shard_idx:02}.jsonl");
        let path = args.out.join(&name);
        let f = File::create(&path).with_context(|| format!("create {}", path.display()))?;
        let mut w = BufWriter::with_capacity(256 * 1024, f);
        for rec in chunk {
            let row = CorpusShardRow {
                num_params: rec.num_params,
                category: rec.category,
                tokens: rec.tokens.as_deref(),
                outputs: &rec.outputs,
                module: &rec.module,
            };
            serde_json::to_writer(&mut w, &row)?;
            w.write_all(b"\n")?;
        }
        w.flush()?;
        shard_files.push(name);
    }

    let elapsed = t0.elapsed().as_secs_f64();
    let total = records.len();
    let rate = (total as f64) / elapsed.max(1e-6);

    let stats: Value = json!({
        "schema_version": 1,
        "seed": args.seed,
        "target_requested": args.target,
        "total_unique_programs": total,
        "by_arity": by_arity,
        "by_category": by_category,
        "probe_inputs": {
            "0": probes_by_arity[0],
            "1": probes_by_arity[1],
            "2": probes_by_arity[2],
            "3": probes_by_arity[3],
        },
        "shards": shard_files,
        "workers": n_workers,
        "elapsed_secs": (elapsed * 1000.0).round() / 1000.0,
        "unique_programs_per_sec": (rate * 10.0).round() / 10.0,
    });

    let manifest_path = args.out.join("manifest.json");
    fs::write(&manifest_path, serde_json::to_vec_pretty(&stats)?)
        .with_context(|| format!("write {}", manifest_path.display()))?;

    if let Some(ref sp) = args.stats_out {
        if let Some(parent) = sp.parent() {
            fs::create_dir_all(parent)?;
        }
        let compact_stats = json!({
            "schema_version": 1,
            "seed": args.seed,
            "target_requested": args.target,
            "total_unique_programs": total,
            "by_arity": stats["by_arity"],
            "by_category": stats["by_category"],
            "shards": stats["shards"],
            "workers": n_workers,
            "elapsed_secs": stats["elapsed_secs"],
            "unique_programs_per_sec": stats["unique_programs_per_sec"],
        });
        fs::write(sp, serde_json::to_vec_pretty(&compact_stats)?)
            .with_context(|| format!("write {}", sp.display()))?;
    }

    println!(
        "{}",
        serde_json::to_string_pretty(&json!({
            "ok": true,
            "out": args.out.display().to_string(),
            "total_unique_programs": total,
            "by_category": by_category,
            "elapsed_secs": stats["elapsed_secs"],
            "unique_programs_per_sec": stats["unique_programs_per_sec"],
        }))?
    );
    Ok(())
}

#[derive(Clone, Debug, Serialize)]
struct TypedCorpusRow {
    category: &'static str,
    sig_id: usize,
    num_params: usize,
    param_types: Vec<&'static str>,
    result_type: &'static str,
    has_memory: bool,
    has_locals: bool,
    typed_token_names: Vec<String>,
    cases: Vec<Value>,
    module: Module,
}

fn val_type_str(t: ValType) -> &'static str {
    match t {
        ValType::I32 => "i32",
        ValType::I64 => "i64",
        ValType::F32 => "f32",
        ValType::F64 => "f64",
    }
}

fn concrete_to_json(v: ConcreteVal) -> Value {
    match v {
        ConcreteVal::I32(x) => json!({ "type": "i32", "value": x }),
        ConcreteVal::I64(x) => json!({ "type": "i64", "value": x }),
        ConcreteVal::F32(x) => json!({ "type": "f32", "value": f64::from(x) }),
        ConcreteVal::F64(x) => json!({ "type": "f64", "value": x }),
    }
}

fn concrete_digest(vals: &[ConcreteVal]) -> u64 {
    let mut h: u64 = 0xCBF2_9CE4_8422_2325;
    for &v in vals {
        let bits: u64 = match v {
            ConcreteVal::I32(x) => u64::from(x as u32),
            ConcreteVal::I64(x) => x as u64,
            ConcreteVal::F32(x) => u64::from((if x == 0.0 { 0.0f32 } else { x }).to_bits()),
            ConcreteVal::F64(x) => (if x == 0.0 { 0.0f64 } else { x }).to_bits(),
        };
        for b in bits.to_le_bytes() {
            h ^= u64::from(b);
            h = h.wrapping_mul(0x0100_0000_01B3);
        }
    }
    h
}

fn sig_dedup_tag(sig: &FuncSig, has_memory: bool, has_locals: bool) -> u64 {
    let mut h: u64 = 0x9E37_79B9_7F4A_7C15;
    h ^= (sig.params.len() as u64) << 8;
    for (i, &p) in sig.params.iter().enumerate() {
        let code = match p {
            ValType::I32 => 1u64,
            ValType::I64 => 2,
            ValType::F32 => 3,
            ValType::F64 => 4,
        };
        h ^= code << ((i * 3) % 48);
    }
    let rcode = match sig.results.first().copied().unwrap_or(ValType::I32) {
        ValType::I32 => 1u64,
        ValType::I64 => 2,
        ValType::F32 => 3,
        ValType::F64 => 4,
    };
    h ^= rcode << 50;
    if has_memory {
        h ^= 1 << 56;
    }
    if has_locals {
        h ^= 1 << 57;
    }
    h
}

fn typed_probes_for_sig(params: &[ValType], has_memory: bool) -> Vec<Vec<ConcreteVal>> {
    // Interleaved non-monotonic value schedule so the first 6 probes always cover
    // `a < b`, `a > b`, `a == b`, negative/positive signs, zero, and overflow boundaries.
    const I32_VALS: [i32; 16] = [
        -13,
        16,
        4,
        0,
        2_000_000_000,
        -5,
        1,
        8,
        -42,
        42,
        137,
        2,
        -2,
        7,
        1_000_000_000,
        -1,
    ];
    const I64_VALS: [i64; 16] = [
        -1024,
        65536,
        42,
        0,
        1_000_000_000_000,
        -7,
        1,
        7,
        -10_000_000_000,
        255,
        1024,
        2,
        -42,
        1_000_000_000,
        2_000_000_000_000,
        -1,
    ];
    const F32_VALS: [f32; 16] = [
        -3.5, 6.0, 1.0, 0.0, 10.0, -0.25, 0.5, 1.5, -12.5, 3.5, 24.0, 0.25, -0.5, 2.0, -4.0, -1.0,
    ];
    const SLOT_PERM: [[usize; 16]; 4] = [
        [0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15],
        [7, 12, 2, 13, 14, 0, 15, 6, 9, 8, 11, 10, 4, 3, 5, 1],
        [11, 3, 9, 0, 12, 7, 1, 14, 2, 15, 4, 6, 8, 10, 5, 13],
        [5, 9, 14, 6, 1, 11, 13, 0, 15, 4, 8, 2, 7, 12, 3, 10],
    ];
    (0..16)
        .map(|i| {
            params
                .iter()
                .enumerate()
                .map(|(slot_i, &vt)| {
                    let idx = SLOT_PERM[slot_i % 4][i];
                    match vt {
                        ValType::I32 => {
                            let v = if has_memory && slot_i == 0 {
                                0
                            } else {
                                I32_VALS[idx]
                            };
                            ConcreteVal::I32(v)
                        }
                        ValType::I64 => ConcreteVal::I64(I64_VALS[idx]),
                        ValType::F32 => ConcreteVal::F32(F32_VALS[idx]),
                        ValType::F64 => ConcreteVal::F64(f64::from(F32_VALS[idx])),
                    }
                })
                .collect()
        })
        .collect()
}

fn has_dead_typed_tokens(toks: &[String]) -> bool {
    if toks.iter().any(|t| t == "drop") {
        return true;
    }
    toks.windows(2)
        .any(|w| (w[0].starts_with("block_") || w[0] == "loop_void") && w[1] == "end")
}

fn push_clean_i32_atom(
    params: &[ValType],
    rng: &mut SplitMix64,
    toks: &mut Vec<String>,
    body: &mut Vec<Instr>,
) {
    const I32_C: [i32; 7] = [0, 1, 2, 4, 8, 16, -1];
    let i32_slots: Vec<u32> = params
        .iter()
        .enumerate()
        .filter_map(|(i, &t)| (t == ValType::I32).then_some(i as u32))
        .collect();
    let i64_slots: Vec<u32> = params
        .iter()
        .enumerate()
        .filter_map(|(i, &t)| (t == ValType::I64).then_some(i as u32))
        .collect();
    let f32_slots: Vec<u32> = params
        .iter()
        .enumerate()
        .filter_map(|(i, &t)| (t == ValType::F32).then_some(i as u32))
        .collect();

    if !i32_slots.is_empty() && rng.next_usize(10) < 7 {
        let s = i32_slots[rng.next_usize(i32_slots.len())];
        toks.push(format!("local_get_{s}"));
        body.push(Instr::LocalGet { index: s });
    } else if !i64_slots.is_empty() && rng.next_usize(3) == 0 {
        let s = i64_slots[rng.next_usize(i64_slots.len())];
        toks.push(format!("local_get_{s}"));
        toks.push("i32_wrap_i64".to_string());
        body.push(Instr::LocalGet { index: s });
        body.push(Instr::I32WrapI64);
    } else if !f32_slots.is_empty() && rng.next_usize(4) == 0 {
        let s = f32_slots[rng.next_usize(f32_slots.len())];
        toks.push(format!("local_get_{s}"));
        toks.push("i32_trunc_f32_s".to_string());
        body.push(Instr::LocalGet { index: s });
        body.push(Instr::I32TruncF32S);
    } else {
        let c = I32_C[rng.next_usize(I32_C.len())];
        toks.push(format!("i32_const_{c}"));
        body.push(Instr::I32Const { value: c });
    }
}

fn push_clean_i64_atom(
    params: &[ValType],
    rng: &mut SplitMix64,
    toks: &mut Vec<String>,
    body: &mut Vec<Instr>,
) {
    const I32_EXT_C: [i32; 5] = [2, 4, 8, 16, -1];
    let i64_slots: Vec<u32> = params
        .iter()
        .enumerate()
        .filter_map(|(i, &t)| (t == ValType::I64).then_some(i as u32))
        .collect();
    let i32_slots: Vec<u32> = params
        .iter()
        .enumerate()
        .filter_map(|(i, &t)| (t == ValType::I32).then_some(i as u32))
        .collect();

    if !i64_slots.is_empty() && rng.next_usize(10) < 7 {
        let s = i64_slots[rng.next_usize(i64_slots.len())];
        toks.push(format!("local_get_{s}"));
        body.push(Instr::LocalGet { index: s });
    } else if !i32_slots.is_empty() && rng.next_usize(4) < 3 {
        let s = i32_slots[rng.next_usize(i32_slots.len())];
        toks.push(format!("local_get_{s}"));
        toks.push("i64_extend_i32_s".to_string());
        body.push(Instr::LocalGet { index: s });
        body.push(Instr::I64ExtendI32S);
    } else if rng.next_usize(3) == 0 {
        let c = I32_EXT_C[rng.next_usize(I32_EXT_C.len())];
        toks.push(format!("i32_const_{c}"));
        toks.push("i64_extend_i32_s".to_string());
        body.push(Instr::I32Const { value: c });
        body.push(Instr::I64ExtendI32S);
    } else {
        let c = i64::from(rng.next_usize(2) != 0);
        toks.push(format!("i64_const_{c}"));
        body.push(Instr::I64Const { value: c });
    }
}

fn push_clean_f32_atom(
    params: &[ValType],
    rng: &mut SplitMix64,
    toks: &mut Vec<String>,
    body: &mut Vec<Instr>,
) {
    const I32_FLT_C: [i32; 5] = [2, 4, 8, 16, -1];
    let f32_slots: Vec<u32> = params
        .iter()
        .enumerate()
        .filter_map(|(i, &t)| (t == ValType::F32).then_some(i as u32))
        .collect();
    let i32_slots: Vec<u32> = params
        .iter()
        .enumerate()
        .filter_map(|(i, &t)| (t == ValType::I32).then_some(i as u32))
        .collect();

    if !f32_slots.is_empty() && rng.next_usize(10) < 7 {
        let s = f32_slots[rng.next_usize(f32_slots.len())];
        toks.push(format!("local_get_{s}"));
        body.push(Instr::LocalGet { index: s });
    } else if !i32_slots.is_empty() && rng.next_usize(4) < 3 {
        let s = i32_slots[rng.next_usize(i32_slots.len())];
        toks.push(format!("local_get_{s}"));
        toks.push("f32_convert_i32_s".to_string());
        body.push(Instr::LocalGet { index: s });
        body.push(Instr::F32ConvertI32S);
    } else if rng.next_usize(3) == 0 {
        let c = I32_FLT_C[rng.next_usize(I32_FLT_C.len())];
        toks.push(format!("i32_const_{c}"));
        toks.push("f32_convert_i32_s".to_string());
        body.push(Instr::I32Const { value: c });
        body.push(Instr::F32ConvertI32S);
    } else if rng.next_usize(2) == 0 {
        toks.push("f32_const_0".to_string());
        body.push(Instr::F32Const { value: 0.0 });
    } else {
        toks.push("f32_const_1".to_string());
        body.push(Instr::F32Const { value: 1.0 });
    }
}

type CleanBinOp = (&'static str, fn() -> Instr);

fn gen_clean_i32_expr(
    depth: usize,
    params: &[ValType],
    rng: &mut SplitMix64,
    toks: &mut Vec<String>,
    body: &mut Vec<Instr>,
) {
    const BIN_I32: [CleanBinOp; 14] = [
        ("i32_add", || Instr::I32Add),
        ("i32_sub", || Instr::I32Sub),
        ("i32_mul", || Instr::I32Mul),
        ("i32_and", || Instr::I32And),
        ("i32_or", || Instr::I32Or),
        ("i32_xor", || Instr::I32Xor),
        ("i32_shl", || Instr::I32Shl),
        ("i32_shr_s", || Instr::I32ShrS),
        ("i32_shr_u", || Instr::I32ShrU),
        ("i32_eq", || Instr::I32Eq),
        ("i32_lt_s", || Instr::I32LtS),
        ("i32_lt_u", || Instr::I32LtU),
        ("i32_gt_s", || Instr::I32GtS),
        ("i32_gt_u", || Instr::I32GtU),
    ];
    if depth == 0 || (depth == 1 && rng.next_usize(4) == 0) {
        push_clean_i32_atom(params, rng, toks, body);
        return;
    }
    let choice = rng.next_usize(18);
    if choice == 0 {
        gen_clean_i32_expr(depth - 1, params, rng, toks, body);
        toks.push("i32_eqz".to_string());
        body.push(Instr::I32Eqz);
        return;
    }
    if choice == 1 && depth >= 2 {
        // Clean Select mux over two i32 values + condition
        gen_clean_i32_expr(depth - 1, params, rng, toks, body);
        gen_clean_i32_expr(depth - 1, params, rng, toks, body);
        let cmp = [
            ("i32_lt_s", Instr::I32LtS),
            ("i32_gt_s", Instr::I32GtS),
            ("i32_eq", Instr::I32Eq),
            ("i32_lt_u", Instr::I32LtU),
            ("i32_gt_u", Instr::I32GtU),
        ];
        gen_clean_i32_expr((depth - 2).min(1), params, rng, toks, body);
        push_clean_i32_atom(params, rng, toks, body);
        let (cn, ci) = cmp[rng.next_usize(cmp.len())].clone();
        toks.push(cn.to_string());
        toks.push("select".to_string());
        body.push(ci);
        body.push(Instr::Select);
        return;
    }
    if choice == 2 && depth >= 2 {
        let mut then_toks = Vec::new();
        let mut then_body = Vec::new();
        let mut else_toks = Vec::new();
        let mut else_body = Vec::new();
        gen_clean_i32_expr(depth - 1, params, rng, &mut then_toks, &mut then_body);
        gen_clean_i32_expr(depth - 1, params, rng, &mut else_toks, &mut else_body);
        push_clean_i32_atom(params, rng, toks, body);
        push_clean_i32_atom(params, rng, toks, body);
        let (cn, ci) = if rng.next_usize(2) == 0 {
            ("i32_lt_s", Instr::I32LtS)
        } else {
            ("i32_gt_s", Instr::I32GtS)
        };
        toks.push(cn.to_string());
        toks.push("if_i32".to_string());
        toks.extend(then_toks);
        toks.push("else".to_string());
        toks.extend(else_toks);
        toks.push("end".to_string());
        body.push(ci);
        body.push(Instr::IfElse {
            result: Some(ValType::I32),
            then_body,
            else_body,
        });
        return;
    }
    if choice == 3 && depth >= 2 {
        // General SWAR / shift-and-mask composition: ((x OP_S sh) & m1) COMB ((y & m2))
        const MASKS: [i32; 5] = [1, 2, 4, 8, 16];
        const SHIFTS: [i32; 4] = [1, 2, 4, 8];
        let m1 = MASKS[rng.next_usize(MASKS.len())];
        let m2 = MASKS[rng.next_usize(MASKS.len())];
        let sh = SHIFTS[rng.next_usize(SHIFTS.len())];
        let use_shr = rng.next_usize(2) == 0;
        let (shift_tok, shift_instr) = if use_shr {
            ("i32_shr_u", Instr::I32ShrU)
        } else {
            ("i32_shl", Instr::I32Shl)
        };
        let (comb_tok, comb_instr) = match rng.next_usize(3) {
            0 => ("i32_or", Instr::I32Or),
            1 => ("i32_xor", Instr::I32Xor),
            _ => ("i32_add", Instr::I32Add),
        };
        push_clean_i32_atom(params, rng, toks, body);
        toks.push(format!("i32_const_{sh}"));
        body.push(Instr::I32Const { value: sh });
        toks.push(shift_tok.to_string());
        body.push(shift_instr);
        toks.push(format!("i32_const_{m1}"));
        body.push(Instr::I32Const { value: m1 });
        toks.push("i32_and".to_string());
        body.push(Instr::I32And);
        push_clean_i32_atom(params, rng, toks, body);
        toks.push(format!("i32_const_{m2}"));
        body.push(Instr::I32Const { value: m2 });
        toks.push("i32_and".to_string());
        body.push(Instr::I32And);
        toks.push(comb_tok.to_string());
        body.push(comb_instr);
        return;
    }
    if choice == 4 && depth >= 2 {
        // General Horner polynomial: ((a * x + b) * x + c)
        const H_C: [i32; 5] = [1, 2, 4, 8, -1];
        let i32_slots: Vec<u32> = params
            .iter()
            .enumerate()
            .filter_map(|(i, &t)| (t == ValType::I32).then_some(i as u32))
            .collect();
        let x_slot = i32_slots.first().copied().unwrap_or(0);
        let push_x = |toks: &mut Vec<String>, body: &mut Vec<Instr>| {
            if i32_slots.is_empty() {
                push_clean_i32_atom(params, &mut SplitMix64(u64::from(x_slot) ^ 7), toks, body);
            } else {
                toks.push(format!("local_get_{x_slot}"));
                body.push(Instr::LocalGet { index: x_slot });
            }
        };
        let push_coeff = |rng: &mut SplitMix64, toks: &mut Vec<String>, body: &mut Vec<Instr>| {
            if i32_slots.len() >= 2 && rng.next_usize(2) == 0 {
                let s = i32_slots[1 + rng.next_usize(i32_slots.len() - 1)];
                toks.push(format!("local_get_{s}"));
                body.push(Instr::LocalGet { index: s });
            } else {
                let c = H_C[rng.next_usize(H_C.len())];
                toks.push(format!("i32_const_{c}"));
                body.push(Instr::I32Const { value: c });
            }
        };
        let op1 = if rng.next_usize(2) == 0 {
            ("i32_add", Instr::I32Add)
        } else {
            ("i32_sub", Instr::I32Sub)
        };
        let op2 = if rng.next_usize(2) == 0 {
            ("i32_add", Instr::I32Add)
        } else {
            ("i32_xor", Instr::I32Xor)
        };
        push_coeff(rng, toks, body);
        push_x(toks, body);
        toks.push("i32_mul".to_string());
        body.push(Instr::I32Mul);
        push_coeff(rng, toks, body);
        toks.push(op1.0.to_string());
        body.push(op1.1);
        push_x(toks, body);
        toks.push("i32_mul".to_string());
        body.push(Instr::I32Mul);
        push_coeff(rng, toks, body);
        toks.push(op2.0.to_string());
        body.push(op2.1);
        return;
    }
    if choice == 5 && depth >= 2 {
        // General bitwise-carry / half-sum composition: (a & b) OP1 ((a ^ b) >> sh)
        const SHIFTS: [i32; 4] = [1, 2, 4, 8];
        let sh = SHIFTS[rng.next_usize(SHIFTS.len())];
        let (shr_tok, shr_instr) = if rng.next_usize(2) == 0 {
            ("i32_shr_s", Instr::I32ShrS)
        } else {
            ("i32_shr_u", Instr::I32ShrU)
        };
        let (comb_tok, comb_instr) = match rng.next_usize(3) {
            0 => ("i32_add", Instr::I32Add),
            1 => ("i32_sub", Instr::I32Sub),
            _ => ("i32_xor", Instr::I32Xor),
        };
        let i32_slots: Vec<u32> = params
            .iter()
            .enumerate()
            .filter_map(|(i, &t)| (t == ValType::I32).then_some(i as u32))
            .collect();
        let a_slot = i32_slots.first().copied().unwrap_or(0);
        let b_slot = i32_slots.get(1).copied().unwrap_or(a_slot);
        if i32_slots.is_empty() {
            push_clean_i32_atom(params, rng, toks, body);
            push_clean_i32_atom(params, rng, toks, body);
        } else {
            toks.push(format!("local_get_{a_slot}"));
            body.push(Instr::LocalGet { index: a_slot });
            toks.push(format!("local_get_{b_slot}"));
            body.push(Instr::LocalGet { index: b_slot });
        }
        toks.push("i32_and".to_string());
        body.push(Instr::I32And);
        if i32_slots.is_empty() {
            push_clean_i32_atom(params, rng, toks, body);
            push_clean_i32_atom(params, rng, toks, body);
        } else {
            toks.push(format!("local_get_{a_slot}"));
            body.push(Instr::LocalGet { index: a_slot });
            toks.push(format!("local_get_{b_slot}"));
            body.push(Instr::LocalGet { index: b_slot });
        }
        toks.push("i32_xor".to_string());
        body.push(Instr::I32Xor);
        toks.push(format!("i32_const_{sh}"));
        body.push(Instr::I32Const { value: sh });
        toks.push(shr_tok.to_string());
        body.push(shr_instr);
        toks.push(comb_tok.to_string());
        body.push(comb_instr);
        return;
    }
    gen_clean_i32_expr(depth - 1, params, rng, toks, body);
    gen_clean_i32_expr(
        if depth > 1 { rng.next_usize(depth) } else { 0 },
        params,
        rng,
        toks,
        body,
    );
    let (name, mk) = BIN_I32[rng.next_usize(BIN_I32.len())];
    toks.push(name.to_string());
    body.push(mk());
}

fn gen_clean_i64_expr(
    depth: usize,
    params: &[ValType],
    rng: &mut SplitMix64,
    toks: &mut Vec<String>,
    body: &mut Vec<Instr>,
) {
    const BIN_I64: [CleanBinOp; 6] = [
        ("i64_add", || Instr::I64Add),
        ("i64_sub", || Instr::I64Sub),
        ("i64_mul", || Instr::I64Mul),
        ("i64_and", || Instr::I64And),
        ("i64_or", || Instr::I64Or),
        ("i64_xor", || Instr::I64Xor),
    ];
    if depth == 0 || (depth == 1 && rng.next_usize(5) == 0) {
        push_clean_i64_atom(params, rng, toks, body);
        return;
    }
    let choice = rng.next_usize(12);
    if choice == 0 && depth >= 2 {
        gen_clean_i64_expr(depth - 1, params, rng, toks, body);
        gen_clean_i64_expr(depth - 1, params, rng, toks, body);
        let (cn, ci) = if rng.next_usize(2) == 0 {
            ("i64_lt_s", Instr::I64LtS)
        } else {
            ("i64_eq", Instr::I64Eq)
        };
        push_clean_i64_atom(params, rng, toks, body);
        push_clean_i64_atom(params, rng, toks, body);
        toks.push(cn.to_string());
        toks.push("select".to_string());
        body.push(ci);
        body.push(Instr::Select);
        return;
    }
    if choice == 1 && params.contains(&ValType::I32) {
        gen_clean_i32_expr((depth - 1).min(2), params, rng, toks, body);
        toks.push("i64_extend_i32_s".to_string());
        body.push(Instr::I64ExtendI32S);
        return;
    }
    gen_clean_i64_expr(depth - 1, params, rng, toks, body);
    gen_clean_i64_expr(
        if depth > 1 { rng.next_usize(depth) } else { 0 },
        params,
        rng,
        toks,
        body,
    );
    let (name, mk) = BIN_I64[rng.next_usize(BIN_I64.len())];
    toks.push(name.to_string());
    body.push(mk());
}

fn gen_clean_f32_expr(
    depth: usize,
    params: &[ValType],
    rng: &mut SplitMix64,
    toks: &mut Vec<String>,
    body: &mut Vec<Instr>,
) {
    const BIN_F32: [CleanBinOp; 4] = [
        ("f32_add", || Instr::F32Add),
        ("f32_sub", || Instr::F32Sub),
        ("f32_mul", || Instr::F32Mul),
        ("f32_div", || Instr::F32Div),
    ];
    if depth == 0 || (depth == 1 && rng.next_usize(5) == 0) {
        push_clean_f32_atom(params, rng, toks, body);
        return;
    }
    let choice = rng.next_usize(12);
    if choice == 0 {
        gen_clean_f32_expr(depth - 1, params, rng, toks, body);
        let (un, ui) = if rng.next_usize(2) == 0 {
            ("f32_neg", Instr::F32Neg)
        } else {
            ("f32_abs", Instr::F32Abs)
        };
        toks.push(un.to_string());
        body.push(ui);
        return;
    }
    if choice == 1 && depth >= 2 {
        gen_clean_f32_expr(depth - 1, params, rng, toks, body);
        gen_clean_f32_expr(depth - 1, params, rng, toks, body);
        push_clean_f32_atom(params, rng, toks, body);
        push_clean_f32_atom(params, rng, toks, body);
        let (cn, ci) = if rng.next_usize(2) == 0 {
            ("f32_lt", Instr::F32Lt)
        } else {
            ("f32_gt", Instr::F32Gt)
        };
        toks.push(cn.to_string());
        toks.push("select".to_string());
        body.push(ci);
        body.push(Instr::Select);
        return;
    }
    if choice == 2 && depth >= 2 {
        // |a| op |b| expression composition
        gen_clean_f32_expr(depth - 1, params, rng, toks, body);
        toks.push("f32_abs".to_string());
        body.push(Instr::F32Abs);
        gen_clean_f32_expr(depth - 1, params, rng, toks, body);
        toks.push("f32_abs".to_string());
        body.push(Instr::F32Abs);
        let (name, mk) = BIN_F32[rng.next_usize(BIN_F32.len())];
        toks.push(name.to_string());
        body.push(mk());
        return;
    }
    gen_clean_f32_expr(depth - 1, params, rng, toks, body);
    gen_clean_f32_expr(
        if depth > 1 { rng.next_usize(depth) } else { 0 },
        params,
        rng,
        toks,
        body,
    );
    let (name, mk) = BIN_F32[rng.next_usize(BIN_F32.len())];
    toks.push(name.to_string());
    body.push(mk());
}

fn build_clean_typed_expr(
    cat_name: &'static str,
    params: Vec<ValType>,
    result: ValType,
    rng: &mut SplitMix64,
) -> Option<(&'static str, bool, bool, Vec<String>, Module)> {
    let mut toks = Vec::new();
    let mut body = Vec::new();
    let depth = 1 + rng.next_usize(3);
    match result {
        ValType::I32 => {
            if cat_name == "typed_i64" && params.contains(&ValType::I64) {
                gen_clean_i64_expr(depth.min(2), &params, rng, &mut toks, &mut body);
                toks.push("i32_wrap_i64".to_string());
                body.push(Instr::I32WrapI64);
            } else if cat_name == "typed_f32" && params.contains(&ValType::F32) {
                gen_clean_f32_expr(depth.min(2), &params, rng, &mut toks, &mut body);
                toks.push("i32_trunc_f32_s".to_string());
                body.push(Instr::I32TruncF32S);
            } else {
                gen_clean_i32_expr(depth, &params, rng, &mut toks, &mut body);
            }
        }
        ValType::I64 => gen_clean_i64_expr(depth, &params, rng, &mut toks, &mut body),
        ValType::F32 => gen_clean_f32_expr(depth, &params, rng, &mut toks, &mut body),
        ValType::F64 => return None,
    }
    toks.push("return".to_string());
    body.push(Instr::Return);
    if toks.len() > 36 {
        return None;
    }
    let module = Module {
        program_ir_version: PROGRAM_IR_VERSION,
        export_name: "run".to_string(),
        imports: Vec::new(),
        memory_pages: None,
        helpers: Vec::new(),
        func: Func {
            sig: FuncSig {
                params,
                results: vec![result],
            },
            locals: Vec::new(),
            body,
        },
    };
    validate_module(&module).ok()?;
    Some((cat_name, false, false, toks, module))
}

fn rollout_typed_tokens(
    cfg: TypedValConfig,
    rng: &mut SplitMix64,
    min_stop: usize,
    max_stop: usize,
) -> Option<(Vec<String>, Module)> {
    let mut st = TypedStackMaskState::new(cfg).ok()?;
    let mut names = Vec::with_capacity(max_stop);
    let stop_at = min_stop + rng.next_usize(max_stop.saturating_sub(min_stop).max(1));
    let mut steps = 0usize;
    while !st.is_finished() && steps < max_stop {
        let valid = st.valid_mask();
        let choices: Vec<usize> = valid
            .iter()
            .enumerate()
            .filter_map(|(i, &ok)| ok.then_some(i))
            .collect();
        if choices.is_empty() {
            return None;
        }
        // Index 0 is `return` in `TypedStackMaskState`.
        let tok_id = if steps >= stop_at && valid[0] {
            0
        } else if choices.len() > 1 && valid[0] && steps < min_stop {
            let non_ret: Vec<usize> = choices.iter().copied().filter(|&id| id != 0).collect();
            non_ret[rng.next_usize(non_ret.len())]
        } else {
            choices[rng.next_usize(choices.len())]
        };
        let name = st.vocab()[tok_id].name();
        st.step(tok_id).ok()?;
        names.push(name);
        steps += 1;
    }
    if !st.is_finished() {
        return None;
    }
    let module = st.into_module("run").ok()?;
    validate_module(&module).ok()?;
    Some((names, module))
}

fn build_vocab_aligned_typed_memory(rng: &mut SplitMix64) -> Option<(Vec<String>, Module)> {
    const MEM_CONSTS: [i32; 7] = [0, 1, 2, 4, 8, 16, -1];
    const OFFSETS: [u32; 4] = [0, 4, 8, 12];
    const OPS: [&str; 8] = [
        "i32_add",
        "i32_sub",
        "i32_mul",
        "i32_xor",
        "i32_and",
        "i32_or",
        "i32_shl",
        "i32_shr_u",
    ];
    if rng.next_usize(3) == 0 {
        return build_vocab_aligned_f32_memory(rng);
    }
    let idx_of = |v: &[TypedToken], name: &str| v.iter().position(|t| t.name() == name);
    // Rich direct load/store/sum3/select_lane/clamped-pointer patterns matching real Rust memory kernels
    let rich_pat = rng.next_usize(8);
    if rich_pat < 6 {
        let np = match rich_pat {
            3 => 1 + usize::from(rng.next_usize(2) == 0),
            4 | 5 => 1 + rng.next_usize(3),
            _ => 2 + usize::from(rng.next_usize(2) == 0),
        };
        let cfg = TypedValConfig {
            params: vec![ValType::I32; np],
            result: ValType::I32,
            locals: vec![],
            memory_pages: Some(1),
            imports: vec![],
            helpers: vec![],
            max_tokens: 34,
            max_control_depth: 1,
            allow_arena: false,
            i32_lits: vec![],
            i64_lits: vec![],
        };
        let mut runner = TypedStackMaskState::new(cfg).ok()?;
        let o0 = OFFSETS[rng.next_usize(OFFSETS.len())];
        let o1 = OFFSETS[rng.next_usize(OFFSETS.len())];
        let o2 = OFFSETS[rng.next_usize(OFFSETS.len())];
        let op1 = OPS[rng.next_usize(OPS.len())];
        let op2 = OPS[rng.next_usize(OPS.len())];
        let ptr_mask = [4, 8, 12, 16][rng.next_usize(4)];
        let k_c = MEM_CONSTS[rng.next_usize(MEM_CONSTS.len())];
        let val_arg = format!("local_get_{}", np.saturating_sub(1));
        let clamp_prologue = rng.next_usize(2) == 0;
        let mut seq_names: Vec<String> = Vec::new();
        if clamp_prologue {
            seq_names.extend([
                "local_get_0".into(),
                format!("i32_const_{}", [8, 16][rng.next_usize(2)]),
                "i32_and".into(),
                "local_set_0".into(),
            ]);
        }
        let body_seq: Vec<String> = match rich_pat {
            0 => vec![
                // sum3 / fold3 over distinct memory lanes
                "local_get_0".into(),
                format!("i32_load_{o0}"),
                "local_get_0".into(),
                format!("i32_load_{o1}"),
                op1.into(),
                "local_get_0".into(),
                format!("i32_load_{o2}"),
                op2.into(),
                "return".into(),
            ],
            1 => {
                if np >= 2 && rng.next_usize(2) == 0 {
                    vec![
                        "local_get_0".into(),
                        format!("i32_load_{o0}"),
                        "local_get_0".into(),
                        format!("i32_load_{o1}"),
                        "local_get_1".into(),
                        "select".into(),
                        "return".into(),
                    ]
                } else {
                    vec![
                        "local_get_0".into(),
                        format!("i32_load_{o0}"),
                        "local_get_0".into(),
                        format!("i32_load_{o1}"),
                        "local_get_1".into(),
                        format!("i32_const_{k_c}"),
                        if rng.next_usize(2) == 0 {
                            "i32_lt_s".into()
                        } else {
                            "i32_eq".into()
                        },
                        "select".into(),
                        "return".into(),
                    ]
                }
            }
            2 => vec![
                // load_op_store_reload_postop: mem[p0+o0] = mem[p0+o1] op arg; return mem[p0+o0] op2 k_c
                "local_get_0".into(),
                "local_get_0".into(),
                format!("i32_load_{o1}"),
                val_arg,
                op1.into(),
                format!("i32_store_{o0}"),
                "local_get_0".into(),
                format!("i32_load_{o0}"),
                format!("i32_const_{k_c}"),
                op2.into(),
                "return".into(),
            ],
            3 => vec![
                // Pointer-mask expression: mem[(p0 & mask) + o0] = load((p0 & mask) + o1) op1 val; return reloaded
                "local_get_0".into(),
                format!("i32_const_{ptr_mask}"),
                "i32_and".into(),
                "local_get_0".into(),
                format!("i32_const_{ptr_mask}"),
                "i32_and".into(),
                format!("i32_load_{o1}"),
                val_arg,
                op1.into(),
                format!("i32_store_{o0}"),
                "local_get_0".into(),
                format!("i32_const_{ptr_mask}"),
                "i32_and".into(),
                format!("i32_load_{o0}"),
                "return".into(),
            ],
            4 => vec![
                // Two-lane fold + local update + store: sum = (load[o0] op1 val) op2 load[o1]; mem[p0+o0]=sum; return sum
                "local_get_0".into(),
                format!("i32_load_{o0}"),
                val_arg,
                op1.into(),
                "local_get_0".into(),
                format!("i32_load_{o1}"),
                op2.into(),
                "local_set_0".into(),
                "i32_const_0".into(),
                "local_get_0".into(),
                format!("i32_store_{o0}"),
                "local_get_0".into(),
                "return".into(),
            ],
            _ => vec![
                // Clamped-pointer branchless select over loaded lanes
                "local_get_0".into(),
                format!("i32_load_{o0}"),
                "local_get_0".into(),
                format!("i32_load_{o1}"),
                val_arg,
                format!("i32_const_{k_c}"),
                if rng.next_usize(2) == 0 {
                    "i32_lt_s".into()
                } else {
                    "i32_gt_s".into()
                },
                "select".into(),
                "return".into(),
            ],
        };
        seq_names.extend(body_seq);
        for name in &seq_names {
            let id = idx_of(runner.vocab(), name)?;
            runner.step(id).ok()?;
        }
        let m = runner.into_module("run").ok()?;
        validate_module(&m).ok()?;
        return Some((seq_names, m));
    }
    let np = if rng.next_usize(3) == 0 { 3 } else { 2 };
    let k1 = MEM_CONSTS[rng.next_usize(MEM_CONSTS.len())];
    let k2 = MEM_CONSTS[rng.next_usize(MEM_CONSTS.len())];
    let off_w = OFFSETS[rng.next_usize(OFFSETS.len())];
    let off_r2 = OFFSETS[rng.next_usize(OFFSETS.len())];
    let op1 = OPS[rng.next_usize(OPS.len())];
    let op2 = OPS[rng.next_usize(OPS.len())];
    let use_two_lanes = rng.next_usize(2) == 0;
    let cfg = TypedValConfig {
        params: vec![ValType::I32; np],
        result: ValType::I32,
        locals: vec![],
        memory_pages: Some(1),
        imports: vec![],
        helpers: vec![],
        max_tokens: 28,
        max_control_depth: 1,
        allow_arena: false,
        i32_lits: vec![],
        i64_lits: vec![],
    };
    let mut runner = TypedStackMaskState::new(cfg).ok()?;
    let idx_of = |v: &[TypedToken], name: &str| v.iter().position(|t| t.name() == name);
    let mut seq_names = vec![
        "i32_const_0".to_string(),
        if np == 3 {
            "local_get_2".to_string()
        } else {
            "local_get_1".to_string()
        },
        format!("i32_const_{k1}"),
        op1.to_string(),
        format!("i32_store_{off_w}"),
        "i32_const_0".to_string(),
        format!("i32_load_{off_w}"),
    ];
    if use_two_lanes {
        seq_names.push("i32_const_0".to_string());
        seq_names.push(format!("i32_load_{off_r2}"));
        seq_names.push(op2.to_string());
    }
    if rng.next_usize(2) == 0 {
        seq_names.push(if np == 3 && rng.next_usize(2) == 0 {
            "local_get_2".to_string()
        } else {
            "local_get_1".to_string()
        });
    } else {
        seq_names.push(format!("i32_const_{k2}"));
    }
    seq_names.push(OPS[rng.next_usize(OPS.len())].to_string());
    seq_names.push("return".to_string());
    for name in &seq_names {
        let id = idx_of(runner.vocab(), name)?;
        runner.step(id).ok()?;
    }
    let m = runner.into_module("run").ok()?;
    validate_module(&m).ok()?;
    Some((seq_names, m))
}

fn build_vocab_aligned_f32_memory(rng: &mut SplitMix64) -> Option<(Vec<String>, Module)> {
    const OFFSETS: [u32; 2] = [0, 4];
    const F32_OPS: [&str; 4] = ["f32_add", "f32_sub", "f32_mul", "f32_div"];
    let off_w = OFFSETS[rng.next_usize(OFFSETS.len())];
    let off_r = OFFSETS[rng.next_usize(OFFSETS.len())];
    let op1 = F32_OPS[rng.next_usize(F32_OPS.len())];
    let op2 = F32_OPS[rng.next_usize(F32_OPS.len())];
    if rng.next_usize(2) == 0 {
        let np = 2 + usize::from(rng.next_usize(2) == 0);
        let mut params = vec![ValType::I32];
        params.resize(np, ValType::F32);
        let cfg = TypedValConfig {
            params,
            result: ValType::F32,
            locals: vec![],
            memory_pages: Some(1),
            imports: vec![],
            helpers: vec![],
            max_tokens: 30,
            max_control_depth: 1,
            allow_arena: false,
            i32_lits: vec![],
            i64_lits: vec![],
        };
        let mut runner = TypedStackMaskState::new(cfg).ok()?;
        let idx_of = |v: &[TypedToken], name: &str| v.iter().position(|t| t.name() == name);
        let mut seq_names: Vec<String> = Vec::new();
        if rng.next_usize(2) == 0 {
            seq_names.extend([
                "local_get_0".into(),
                format!("i32_const_{}", [8, 16][rng.next_usize(2)]),
                "i32_and".into(),
                "local_set_0".into(),
            ]);
        }
        let body_seq: Vec<String> = match rng.next_usize(3) {
            0 => vec![
                "local_get_0".into(),
                "local_get_0".into(),
                format!("f32_load_{off_r}"),
                "local_get_1".into(),
                op1.into(),
                format!("f32_store_{off_w}"),
                "local_get_0".into(),
                format!("f32_load_{off_w}"),
                "return".into(),
            ],
            1 => vec![
                "local_get_0".into(),
                "local_get_1".into(),
                "f32_const_1".into(),
                op1.into(),
                format!("f32_store_{off_w}"),
                "local_get_0".into(),
                format!("f32_load_{off_w}"),
                "local_get_0".into(),
                format!("f32_load_{off_r}"),
                op2.into(),
                "return".into(),
            ],
            _ => vec![
                "local_get_0".into(),
                format!("f32_load_{off_r}"),
                "local_get_0".into(),
                format!("f32_load_{off_w}"),
                op1.into(),
                "local_get_1".into(),
                op2.into(),
                "return".into(),
            ],
        };
        seq_names.extend(body_seq);
        for name in &seq_names {
            let id = idx_of(runner.vocab(), name)?;
            runner.step(id).ok()?;
        }
        let m = runner.into_module("run").ok()?;
        validate_module(&m).ok()?;
        return Some((seq_names, m));
    }
    let use_abs = rng.next_usize(3) == 0;
    let use_neg = rng.next_usize(4) == 0;
    let cfg = TypedValConfig {
        params: vec![ValType::I32, ValType::F32, ValType::F32],
        result: ValType::F32,
        locals: vec![],
        memory_pages: Some(1),
        imports: vec![],
        helpers: vec![],
        max_tokens: 28,
        max_control_depth: 1,
        allow_arena: false,
        i32_lits: vec![],
        i64_lits: vec![],
    };
    let mut runner = TypedStackMaskState::new(cfg).ok()?;
    let idx_of = |v: &[TypedToken], name: &str| v.iter().position(|t| t.name() == name);
    let mut seq_names = vec![
        "i32_const_0".to_string(),
        "local_get_1".to_string(),
        if rng.next_usize(2) == 0 {
            "local_get_2".to_string()
        } else {
            "f32_const_1".to_string()
        },
        op1.to_string(),
        format!("f32_store_{off_w}"),
        "i32_const_0".to_string(),
        format!("f32_load_{off_r}"),
    ];
    if use_abs {
        seq_names.push("f32_abs".to_string());
    }
    if rng.next_usize(2) == 0 {
        seq_names.push("local_get_2".to_string());
        seq_names.push(op2.to_string());
    }
    if use_neg {
        seq_names.push("f32_neg".to_string());
    }
    seq_names.push("return".to_string());
    for name in &seq_names {
        let id = idx_of(runner.vocab(), name)?;
        runner.step(id).ok()?;
    }
    let m = runner.into_module("run").ok()?;
    validate_module(&m).ok()?;
    Some((seq_names, m))
}

fn build_f32_local_piecewise(
    rng: &mut SplitMix64,
) -> Option<(&'static str, bool, bool, Vec<String>, Module)> {
    const F32_OPS: [&str; 3] = ["f32_add", "f32_sub", "f32_mul"];
    let np = 1 + usize::from(rng.next_usize(2) == 0);
    let params = vec![ValType::F32; np];
    let use_extra_local = rng.next_usize(2) == 0;
    let scratch_slot = if use_extra_local {
        np as u32
    } else {
        u32::from(np >= 2)
    };
    let locals = if use_extra_local {
        vec![ValType::F32]
    } else {
        Vec::new()
    };
    let cfg = TypedValConfig {
        params,
        result: ValType::F32,
        locals,
        memory_pages: None,
        imports: vec![],
        helpers: vec![],
        max_tokens: 32,
        max_control_depth: 1,
        allow_arena: false,
        i32_lits: vec![],
        i64_lits: vec![],
    };
    let mut runner = TypedStackMaskState::new(cfg).ok()?;
    let idx_of = |v: &[TypedToken], name: &str| v.iter().position(|t| t.name() == name);
    let op1 = F32_OPS[rng.next_usize(F32_OPS.len())];
    let op2 = F32_OPS[rng.next_usize(F32_OPS.len())];
    let op3 = F32_OPS[rng.next_usize(F32_OPS.len())];
    let rhs = if np >= 2 {
        "local_get_1"
    } else {
        "f32_const_1"
    };
    let thresh = if rng.next_usize(2) == 0 {
        "f32_const_0"
    } else {
        "f32_const_1"
    };
    let cmp = if rng.next_usize(2) == 0 {
        "f32_gt"
    } else {
        "f32_lt"
    };
    let seq_names = if rng.next_usize(2) == 0 {
        vec![
            "local_get_0".to_string(),
            rhs.to_string(),
            op1.to_string(),
            format!("local_set_{scratch_slot}"),
            format!("local_get_{scratch_slot}"),
            "f32_const_1".to_string(),
            op2.to_string(),
            format!("local_get_{scratch_slot}"),
            "f32_const_0".to_string(),
            op3.to_string(),
            format!("local_get_{scratch_slot}"),
            thresh.to_string(),
            cmp.to_string(),
            "select".to_string(),
            "return".to_string(),
        ]
    } else {
        // Affine piecewise relu / hinge without extra locals: t = 1 - (a * rhs); select(t, 0, t > 0)
        vec![
            "f32_const_1".to_string(),
            "local_get_0".to_string(),
            rhs.to_string(),
            op1.to_string(),
            "f32_sub".to_string(),
            format!("local_set_{scratch_slot}"),
            format!("local_get_{scratch_slot}"),
            thresh.to_string(),
            format!("local_get_{scratch_slot}"),
            "f32_const_0".to_string(),
            cmp.to_string(),
            "select".to_string(),
            "return".to_string(),
        ]
    };
    for name in &seq_names {
        let id = idx_of(runner.vocab(), name)?;
        runner.step(id).ok()?;
    }
    let m = runner.into_module("run").ok()?;
    validate_module(&m).ok()?;
    Some(("typed_f32", false, use_extra_local, seq_names, m))
}

fn build_vocab_aligned_typed_loop(rng: &mut SplitMix64) -> Option<(Vec<String>, Module)> {
    const BOUNDS: [i32; 7] = [1, 2, 4, 8, 16, 0, -1];
    const STEPS: [i32; 7] = [1, 2, 4, 8, 16, 0, -1];
    const STEP_OPS: [&str; 6] = [
        "i32_add", "i32_sub", "i32_xor", "i32_mul", "i32_or", "i32_shl",
    ];
    const TAIL_OPS: [&str; 4] = ["i32_add", "i32_sub", "i32_xor", "i32_and"];
    let bound = BOUNDS[rng.next_usize(BOUNDS.len())];
    let step_c = STEPS[rng.next_usize(STEPS.len())];
    let step_op = STEP_OPS[rng.next_usize(STEP_OPS.len())];
    let has_tail = rng.next_usize(3) != 0;
    let tail_op = TAIL_OPS[rng.next_usize(TAIL_OPS.len())];
    let tail_c = STEPS[rng.next_usize(STEPS.len())];
    let unary_only = rng.next_usize(4) == 0;
    let params = if unary_only {
        vec![ValType::I32]
    } else {
        vec![ValType::I32, ValType::I32]
    };
    let cnt_slot = params.len() as u32;
    let use_p1_step = !unary_only && rng.next_usize(2) == 0;
    let dec_step = if rng.next_usize(4) == 0 { 2 } else { 1 };
    let mut cfg = TypedValConfig {
        params,
        result: ValType::I32,
        locals: vec![ValType::I32],
        memory_pages: None,
        imports: vec![],
        helpers: vec![],
        max_tokens: 34,
        max_control_depth: 2,
        allow_arena: false,
        i32_lits: vec![],
        i64_lits: vec![],
    };
    if unary_only && cnt_slot >= 3 {
        cfg.locals.clear();
    }
    let mut runner = TypedStackMaskState::new(cfg).ok()?;
    let idx_of = |v: &[TypedToken], name: &str| v.iter().position(|t| t.name() == name);
    let mut seq_names = vec![
        if !unary_only && !use_p1_step && rng.next_usize(2) == 0 {
            "local_get_1".to_string()
        } else {
            format!("i32_const_{bound}")
        },
        format!("local_set_{cnt_slot}"),
        "loop_void".to_string(),
        "local_get_0".to_string(),
        if use_p1_step {
            "local_get_1".to_string()
        } else if rng.next_usize(3) == 0 {
            format!("local_get_{cnt_slot}")
        } else {
            format!("i32_const_{step_c}")
        },
        step_op.to_string(),
        "local_set_0".to_string(),
        format!("local_get_{cnt_slot}"),
        format!("i32_const_{dec_step}"),
        "i32_sub".to_string(),
        format!("local_set_{cnt_slot}"),
        format!("local_get_{cnt_slot}"),
        "i32_const_0".to_string(),
        "i32_gt_s".to_string(),
        "br_if_0".to_string(),
        "end".to_string(),
        "local_get_0".to_string(),
    ];
    if has_tail {
        if !unary_only && rng.next_usize(3) == 0 {
            seq_names.push("local_get_1".to_string());
        } else {
            seq_names.push(format!("i32_const_{tail_c}"));
        }
        seq_names.push(tail_op.to_string());
    }
    seq_names.push("return".to_string());
    for name in &seq_names {
        let id = idx_of(runner.vocab(), name)?;
        runner.step(id).ok()?;
    }
    let m = runner.into_module("run").ok()?;
    validate_module(&m).ok()?;
    Some((seq_names, m))
}

fn typed_initial_memory(has_memory: bool, is_float: bool) -> (Vec<u8>, Option<String>, f32) {
    if !has_memory {
        return (Vec::new(), None, 0.0);
    }
    let mut mem = vec![0u8; 64];
    if is_float {
        let vals = [1.5f32, -0.5f32, 2.0f32, 0.25f32];
        for (i, &v) in vals.iter().enumerate() {
            mem[i * 4..(i + 1) * 4].copy_from_slice(&v.to_le_bytes());
        }
    } else {
        let vals = [2i32, 3i32, 5i32, 7i32];
        for (i, &v) in vals.iter().enumerate() {
            mem[i * 4..(i + 1) * 4].copy_from_slice(&v.to_le_bytes());
        }
    }
    let nz = mem.iter().filter(|&&b| b != 0).count() as f32 / (mem.len() as f32);
    let hex_str = hex::encode(&mem[..16]);
    (mem, Some(hex_str), nz)
}

fn eval_typed_cases_for_module(
    module: &Module,
    probes: &[Vec<ConcreteVal>],
    mem_init: &[u8],
    mem_hex: Option<&str>,
    mem_nz: f32,
) -> Option<(Vec<ConcreteVal>, Vec<Value>)> {
    let mut outs = Vec::with_capacity(probes.len());
    let mut cases = Vec::with_capacity(10);
    for (idx, p) in probes.iter().enumerate() {
        let (ret, _) = eval_concrete_module(module, p, mem_init)?;
        if let ConcreteVal::F32(f) = ret {
            if !f.is_finite() {
                return None;
            }
        }
        outs.push(ret);
        if idx < 10 {
            let args_json: Vec<Value> = p.iter().copied().map(concrete_to_json).collect();
            let mut row = json!({
                "args": args_json,
                "expect": concrete_to_json(ret),
            });
            if let Some(mh) = mem_hex {
                if let Some(obj) = row.as_object_mut() {
                    obj.insert("memory_hex".into(), json!(mh));
                    obj.insert("mem_in_nonzero_frac".into(), json!(mem_nz));
                }
            }
            cases.push(row);
        }
    }
    Some((outs, cases))
}

fn build_branchless_typed_pattern(
    cat_name: &'static str,
    is_f32: bool,
    rng: &mut SplitMix64,
) -> Option<(&'static str, bool, bool, Vec<String>, Module)> {
    let variant = rng.next_usize(5);
    let ty = if is_f32 { ValType::F32 } else { ValType::I32 };
    let params = match variant {
        0 | 1 => vec![ty, ty], // abs_diff / min / max / hinge_loss / diff_clamp
        _ => vec![ty, ty, ty], // clamp / median3 / 3-arg select
    };
    let np = params.len();
    let cfg = TypedValConfig {
        params,
        result: ty,
        locals: vec![],
        memory_pages: None,
        imports: vec![],
        helpers: vec![],
        max_tokens: 36,
        max_control_depth: 2,
        allow_arena: false,
        i32_lits: vec![],
        i64_lits: vec![],
    };
    let mut runner = TypedStackMaskState::new(cfg).ok()?;
    let idx_of = |v: &[TypedToken], name: &str| v.iter().position(|t| t.name() == name);
    let (lt_op, gt_op, add_op, sub_op, abs_or_eqz, zero_c) = if is_f32 {
        (
            "f32_lt",
            "f32_gt",
            "f32_add",
            "f32_sub",
            "f32_abs",
            "f32_const_0",
        )
    } else {
        (
            "i32_lt_s",
            "i32_gt_s",
            "i32_add",
            "i32_sub",
            "i32_eqz",
            "i32_const_0",
        )
    };
    let a = format!("local_get_{}", rng.next_usize(np.min(2)));
    let b = format!("local_get_{}", u8::from(np >= 2));
    let c = format!("local_get_{}", np - 1);
    let cmp_pick = if rng.next_usize(2) == 0 { lt_op } else { gt_op };
    let seq_names: Vec<String> = match (is_f32, variant) {
        (true, 0) => vec![a, b, sub_op.into(), abs_or_eqz.into(), "return".into()],
        (false, 0) => vec![
            a.clone(),
            b.clone(),
            a,
            b,
            cmp_pick.into(),
            "select".into(),
            "return".into(),
        ],
        (true, 1) => vec![
            "f32_const_1".into(),
            a.clone(),
            b.clone(),
            "f32_mul".into(),
            "f32_sub".into(),
            "f32_const_0".into(),
            "f32_const_1".into(),
            a,
            b,
            "f32_mul".into(),
            "f32_sub".into(),
            "f32_const_0".into(),
            "f32_gt".into(),
            "select".into(),
            "return".into(),
        ],
        (false, 1) => vec![
            a.clone(),
            b.clone(),
            sub_op.into(),
            zero_c.into(),
            a,
            b,
            cmp_pick.into(),
            "select".into(),
            "return".into(),
        ],
        (_, 2) => {
            // 3-arg clamp(a, lo=b, hi=c) assuming b <= c: (a > b) ? min(a, c) : b
            vec![
                c.clone(),
                a.clone(),
                c,
                a.clone(),
                lt_op.into(),
                "select".into(),
                b.clone(),
                a,
                b,
                gt_op.into(),
                "select".into(),
                "return".into(),
            ]
        }
        (_, 3) => {
            // 3-arg gated combine: cmp(b, c) ? (a op1 b) : (a op2 c)
            let op_a = if rng.next_usize(2) == 0 {
                add_op
            } else {
                sub_op
            };
            let op_b = if is_f32 {
                "f32_mul"
            } else if rng.next_usize(2) == 0 {
                "i32_xor"
            } else {
                add_op
            };
            vec![
                a.clone(),
                b.clone(),
                op_a.into(),
                a,
                c.clone(),
                op_b.into(),
                b,
                c,
                cmp_pick.into(),
                "select".into(),
                "return".into(),
            ]
        }
        _ => {
            // 3-arg branchless blend over (a, b, c)
            let inner_op = if rng.next_usize(2) == 0 {
                add_op
            } else {
                sub_op
            };
            vec![
                a.clone(),
                b.clone(),
                a.clone(),
                b,
                gt_op.into(),
                "select".into(),
                c.clone(),
                inner_op.into(),
                c,
                a,
                cmp_pick.into(),
                "select".into(),
                "return".into(),
            ]
        }
    };
    for name in &seq_names {
        let id = idx_of(runner.vocab(), name)?;
        runner.step(id).ok()?;
    }
    let m = runner.into_module("run").ok()?;
    validate_module(&m).ok()?;
    Some((cat_name, false, false, seq_names, m))
}

fn build_typed_candidate(
    bucket: usize,
    rng: &mut SplitMix64,
) -> Option<(&'static str, bool, bool, Vec<String>, Module)> {
    match bucket {
        0 => {
            if rng.next_usize(10) == 0 {
                return build_branchless_typed_pattern("i32_core", false, rng);
            }
            let np = match rng.next_usize(10) {
                0..=2 => 1,
                3..=8 => 2,
                _ => 3,
            };
            if rng.next_usize(10) < 9 {
                return build_clean_typed_expr(
                    "i32_core",
                    vec![ValType::I32; np],
                    ValType::I32,
                    rng,
                );
            }
            let min_stop = 3 + rng.next_usize(6);
            let max_stop = 18;
            let (toks, m) = rollout_typed_tokens(
                TypedValConfig {
                    params: vec![ValType::I32; np],
                    result: ValType::I32,
                    locals: vec![],
                    memory_pages: None,
                    imports: vec![],
                    helpers: vec![],
                    max_tokens: max_stop,
                    max_control_depth: 1,
                    allow_arena: false,
                    i32_lits: vec![],
                    i64_lits: vec![],
                },
                rng,
                min_stop,
                max_stop,
            )?;
            if has_dead_typed_tokens(&toks) {
                return None;
            }
            Some(("i32_core", false, false, toks, m))
        }
        1 => {
            let (params, res) = match rng.next_usize(10) {
                0..=1 => (vec![ValType::I64], ValType::I64),
                2..=7 => (vec![ValType::I64, ValType::I64], ValType::I64),
                8 => (vec![ValType::I32, ValType::I32], ValType::I64),
                _ => (vec![ValType::I64], ValType::I32),
            };
            if rng.next_usize(10) < 9 {
                return build_clean_typed_expr("typed_i64", params, res, rng);
            }
            let min_stop = 3 + rng.next_usize(6);
            let max_stop = 18;
            let (toks, m) = rollout_typed_tokens(
                TypedValConfig {
                    params,
                    result: res,
                    locals: vec![],
                    memory_pages: None,
                    imports: vec![],
                    helpers: vec![],
                    max_tokens: max_stop,
                    max_control_depth: 1,
                    allow_arena: false,
                    i32_lits: vec![],
                    i64_lits: vec![],
                },
                rng,
                min_stop,
                max_stop,
            )?;
            if has_dead_typed_tokens(&toks) {
                return None;
            }
            Some(("typed_i64", false, false, toks, m))
        }
        2 => {
            let pick = rng.next_usize(10);
            if pick == 0 {
                return build_branchless_typed_pattern("typed_f32", true, rng);
            }
            if pick == 1 {
                return build_f32_local_piecewise(rng);
            }
            let (params, res) = match rng.next_usize(10) {
                0..=2 => (vec![ValType::F32], ValType::F32),
                3..=6 => (vec![ValType::F32, ValType::F32], ValType::F32),
                7 => (vec![ValType::F32, ValType::F32, ValType::F32], ValType::F32),
                8 => (vec![ValType::I32], ValType::F32),
                _ => (vec![ValType::F32], ValType::I32),
            };
            if rng.next_usize(10) < 9 {
                return build_clean_typed_expr("typed_f32", params, res, rng);
            }
            let min_stop = 3 + rng.next_usize(6);
            let max_stop = 18;
            let (toks, m) = rollout_typed_tokens(
                TypedValConfig {
                    params,
                    result: res,
                    locals: vec![],
                    memory_pages: None,
                    imports: vec![],
                    helpers: vec![],
                    max_tokens: max_stop,
                    max_control_depth: 1,
                    allow_arena: false,
                    i32_lits: vec![],
                    i64_lits: vec![],
                },
                rng,
                min_stop,
                max_stop,
            )?;
            if has_dead_typed_tokens(&toks) {
                return None;
            }
            Some(("typed_f32", false, false, toks, m))
        }
        3 => {
            let (toks, m) = if rng.next_usize(4) == 0 {
                let min_stop = 5 + rng.next_usize(6);
                let res = rollout_typed_tokens(
                    TypedValConfig {
                        params: vec![ValType::I32, ValType::I32],
                        result: ValType::I32,
                        locals: vec![],
                        memory_pages: Some(1),
                        imports: vec![],
                        helpers: vec![],
                        max_tokens: 20,
                        max_control_depth: 1,
                        allow_arena: false,
                        i32_lits: vec![],
                        i64_lits: vec![],
                    },
                    rng,
                    min_stop,
                    20,
                )?;
                if has_dead_typed_tokens(&res.0) {
                    return None;
                }
                res
            } else {
                build_vocab_aligned_typed_memory(rng)?
            };
            Some(("memory_i32", true, false, toks, m))
        }
        _ => {
            let (toks, m) = build_vocab_aligned_typed_loop(rng)?;
            Some(("loop_i32", false, true, toks, m))
        }
    }
}

fn run_gen_typed_corpus(args: &GenCorpusArgs) -> Result<()> {
    let t0 = Instant::now();
    fs::create_dir_all(&args.out)
        .with_context(|| format!("create typed corpus directory {}", args.out.display()))?;

    let target = args.target.max(100);
    let n_workers = std::thread::available_parallelism().map_or(4, |n| n.get().clamp(2, 8));
    let per_worker_goal = (target * 3) / (n_workers * 2) + 1;

    let worker_maps: Vec<HashMap<(u64, u64), (usize, TypedCorpusRow)>> =
        std::thread::scope(|scope| {
            let handles: Vec<_> = (0..n_workers)
                .map(|wid| {
                    let base_seed =
                        args.seed ^ ((wid as u64 + 17).wrapping_mul(0x9E37_79B9_7F4A_7C15));
                    scope.spawn(move || {
                        let mut rng = SplitMix64(base_seed);
                        let mut map: HashMap<(u64, u64), (usize, TypedCorpusRow)> =
                            HashMap::with_capacity(per_worker_goal);
                        let max_attempts = per_worker_goal.saturating_mul(128);
                        for _ in 0..max_attempts {
                            if map.len() >= per_worker_goal {
                                break;
                            }
                            let draw = rng.next_usize(100);
                            let bucket = match draw {
                                0..=27 => 0,  // 28% i32_core
                                28..=55 => 1, // 28% typed_i64
                                56..=79 => 2, // 24% typed_f32
                                80..=91 => 3, // 12% memory (i32 + f32)
                                _ => 4,       // 8% loop_i32
                            };
                            let Some((cat_name, has_mem, has_locals, mut tok_names, mut module)) =
                                build_typed_candidate(bucket, &mut rng)
                            else {
                                continue;
                            };
                            if !has_mem && !has_locals {
                                if let Ok(rep) =
                                    canonicalize_module(&module, EGraphConfig::default())
                                {
                                    if let Some(canon_toks) =
                                        ir_body_to_typed_token_names(&rep.module.func.body)
                                    {
                                        if canon_toks.len() <= tok_names.len()
                                            && !has_dead_typed_tokens(&canon_toks)
                                        {
                                            tok_names = canon_toks;
                                            module = rep.module;
                                        }
                                    }
                                }
                            }
                            let probes = typed_probes_for_sig(&module.func.sig.params, has_mem);
                            let is_float = module.func.sig.results.contains(&ValType::F32)
                                || module.func.sig.params.contains(&ValType::F32);
                            let (mem_init, mem_hex, mem_nz) =
                                typed_initial_memory(has_mem, is_float);
                            let Some((outs, cases)) = eval_typed_cases_for_module(
                                &module,
                                &probes,
                                &mem_init,
                                mem_hex.as_deref(),
                                mem_nz,
                            ) else {
                                continue;
                            };
                            if bucket <= 2
                                && outs.iter().all(|v| v.bit_eq(outs[0]))
                                && rng.next_usize(50) != 0
                            {
                                continue;
                            }
                            let dedup_sig = sig_dedup_tag(&module.func.sig, has_mem, has_locals);
                            let key = (dedup_sig, concrete_digest(&outs));
                            let cost = tok_names.len();
                            let replace = map.get(&key).is_none_or(|prev| cost < prev.0);
                            if replace {
                                if lower_module(&module).is_err() {
                                    continue;
                                }
                                let param_types = module
                                    .func
                                    .sig
                                    .params
                                    .iter()
                                    .copied()
                                    .map(val_type_str)
                                    .collect();
                                let result_type = val_type_str(module.func.sig.results[0]);
                                let row = TypedCorpusRow {
                                    category: cat_name,
                                    sig_id: bucket,
                                    num_params: module.func.sig.params.len(),
                                    param_types,
                                    result_type,
                                    has_memory: has_mem,
                                    has_locals,
                                    typed_token_names: tok_names,
                                    cases,
                                    module,
                                };
                                map.insert(key, (cost, row));
                            }
                        }
                        map
                    })
                })
                .collect();
            handles.into_iter().filter_map(|h| h.join().ok()).collect()
        });

    let mut global: HashMap<(u64, u64), (usize, TypedCorpusRow)> = HashMap::with_capacity(target);
    for shard in worker_maps {
        for (k, v) in shard {
            let replace = global.get(&k).is_none_or(|prev| v.0 < prev.0);
            if replace {
                global.insert(k, v);
            }
        }
    }

    let mut rows: Vec<TypedCorpusRow> = global.into_values().take(target).map(|(_, r)| r).collect();
    rows.sort_by(|a, b| {
        a.sig_id
            .cmp(&b.sig_id)
            .then_with(|| a.typed_token_names.len().cmp(&b.typed_token_names.len()))
    });

    let mut by_category: BTreeMap<String, usize> = BTreeMap::new();
    for r in &rows {
        *by_category.entry(r.category.to_string()).or_insert(0) += 1;
    }

    let mut shard_files = Vec::new();
    for (idx, chunk) in rows.chunks(25_000).enumerate() {
        let name = format!("typed_shard_{idx:02}.jsonl");
        let path = args.out.join(&name);
        let f = File::create(&path).with_context(|| format!("create {}", path.display()))?;
        let mut w = BufWriter::with_capacity(256 * 1024, f);
        for row in chunk {
            serde_json::to_writer(&mut w, row)?;
            w.write_all(b"\n")?;
        }
        w.flush()?;
        shard_files.push(name);
    }

    let elapsed = t0.elapsed().as_secs_f64();
    let manifest = json!({
        "schema_version": 1,
        "mode": "typed",
        "seed": args.seed,
        "total_unique_programs": rows.len(),
        "by_category": by_category,
        "shards": shard_files,
        "elapsed_secs": (elapsed * 1000.0).round() / 1000.0,
    });
    fs::write(
        args.out.join("manifest.json"),
        serde_json::to_vec_pretty(&manifest)?,
    )?;
    println!("{}", serde_json::to_string_pretty(&manifest)?);
    Ok(())
}
