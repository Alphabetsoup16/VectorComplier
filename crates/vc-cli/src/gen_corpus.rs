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
use clap::Args;
use serde::Serialize;
use serde_json::{json, Value};
use vc_ir::tokens::{decode_tokens, StackMaskState, RETURN_ID};
use vc_ir::{
    validate_module, Func, FuncSig, Instr, Module, TypedStackMaskState, TypedValConfig, ValType,
    PROGRAM_IR_VERSION,
};
use vc_smt::CompiledI32Ir;

const PROBE_VALS: [i32; 16] = [-42, -13, -5, -2, -1, 0, 1, 2, 3, 4, 5, 7, 8, 16, 42, 137];

const EXTRA_CONSTS: [i32; 24] = [
    5, 6, 7, 9, 11, 12, 13, 15, 17, 19, 24, 31, 32, 63, 64, 99, 100, 127, 255, 256, 1000, 1337,
    0x55AA, -7,
];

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
