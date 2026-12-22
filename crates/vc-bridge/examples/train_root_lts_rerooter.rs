//! Bootstrap training for `models/root_lts_rerooter_v1.json` (`arXiv:2612.27053`).
//!
//! Collects solved $\sqrt{\mathrm{LTS}}$ search traces from non-heldout `mlx/data/typed_corpus_v5`
//! shards (strictly excluding `TypedBench_v1`, `TypedBench_v2`, and `PromptLatentBench_v1`)
//! and optimizes `RootLtsRerooter` via the exact convex surrogate loss (`Eq. 9 & 11`).

#![forbid(unsafe_code)]

use std::collections::{BTreeMap, HashSet};
use std::fs::{self, File};
use std::io::{BufRead, BufReader};
use std::path::{Path, PathBuf};

use anyhow::{Context, Result};
use serde_json::{json, Value};
use sha2::{Digest, Sha256};
use vc_bridge::{
    search_typed_root_lts, search_typed_root_lts_with_trace, typed_sig_id, RootLtsConfig,
    RootLtsRerooter, RootLtsTrace, TypedIoCase, TypedLatentDecoder, TypedScalar, TypedSpecEncoder,
};
use vc_ir::{FuncSig, Module, TypedValConfig, ValType};
use vc_smt::eval::{eval_concrete_module, ConcreteVal};

const CATEGORIES: [&str; 5] = [
    "i32_core",
    "typed_i64",
    "typed_f32",
    "memory_i32",
    "loop_i32",
];

#[derive(Clone)]
struct BootCase {
    cargs: Vec<ConcreteVal>,
    cexpect: ConcreteVal,
    init_mem: Vec<u8>,
}

struct BootTask {
    sig: FuncSig,
    sig_id: usize,
    locals: Vec<ValType>,
    memory_pages: Option<u32>,
    cases: Vec<BootCase>,
    z_whole: Vec<f32>,
    parts: Vec<Vec<f32>>,
}

fn canonical_behavior_digest(sig_id: usize, raw_cases: &[Value]) -> Result<String> {
    let mut norm = Vec::with_capacity(raw_cases.len());
    for c in raw_cases {
        let args = c.get("args").cloned().unwrap_or_else(|| json!([]));
        let expect = c.get("expect").cloned().unwrap_or_else(|| json!({}));
        let mut obj = serde_json::Map::new();
        obj.insert("args".into(), args);
        obj.insert("expect".into(), expect);
        if let Some(mh) = c.get("memory_hex").and_then(Value::as_str) {
            if !mh.is_empty() {
                obj.insert("memory_hex".into(), Value::String(mh.to_ascii_lowercase()));
            }
        }
        norm.push(Value::Object(obj));
    }
    let payload = json!({
        "sig_id": sig_id,
        "cases": norm,
    });
    let compact = serde_json::to_string(&payload)?;
    Ok(hex::encode(Sha256::digest(compact.as_bytes())))
}

fn parse_val_type(s: &str) -> Result<ValType> {
    match s {
        "i32" => Ok(ValType::I32),
        "i64" => Ok(ValType::I64),
        "f32" => Ok(ValType::F32),
        other => anyhow::bail!("unsupported ValType `{other}`"),
    }
}

fn parse_typed_scalar(v: &Value) -> Result<(TypedScalar, ConcreteVal)> {
    let ty = v
        .get("type")
        .and_then(Value::as_str)
        .context("missing scalar type")?;
    let val = v.get("value").context("missing scalar value")?;
    match ty {
        "i32" => {
            let n = val
                .as_i64()
                .and_then(|x| i32::try_from(x).ok())
                .context("invalid i32")?;
            Ok((TypedScalar::I32(n), ConcreteVal::I32(n)))
        }
        "i64" => {
            let n = val.as_i64().context("invalid i64")?;
            Ok((TypedScalar::I64(n), ConcreteVal::I64(n)))
        }
        "f32" => {
            let f = val.as_f64().context("invalid f32")? as f32;
            Ok((TypedScalar::F32(f), ConcreteVal::F32(f)))
        }
        other => anyhow::bail!("unsupported scalar `{other}`"),
    }
}

fn decode_hex_bytes(raw: &str) -> Result<Vec<u8>> {
    let clean = raw.trim().strip_prefix("0x").unwrap_or(raw.trim());
    if clean.is_empty() {
        return Ok(Vec::new());
    }
    Ok(hex::decode(clean)?)
}

fn load_exclusions(root: &Path) -> Result<(HashSet<String>, HashSet<Vec<String>>)> {
    let mut digests = HashSet::new();
    let mut token_seqs = HashSet::new();
    for rel in [
        "benchmarks/typed_bench_v1/suite.json",
        "benchmarks/typed_bench_v2/suite.json",
        "benchmarks/prompt_latent_bench_v1/suite.json",
    ] {
        let p = root.join(rel);
        if !p.is_file() {
            continue;
        }
        let data: Value = serde_json::from_str(&fs::read_to_string(&p)?)?;
        for key in ["tasks", "zero_shot_tasks", "disambiguation_tasks"] {
            if let Some(arr) = data.get(key).and_then(Value::as_array) {
                for row in arr {
                    if let Some(d) = row.get("behavior_digest").and_then(Value::as_str) {
                        digests.insert(d.to_string());
                    }
                    if let Some(toks) = row.get("ref_tokens").and_then(Value::as_array) {
                        let vec: Vec<String> = toks
                            .iter()
                            .filter_map(|t| t.as_str().map(str::to_string))
                            .collect();
                        if !vec.is_empty() {
                            token_seqs.insert(vec);
                        }
                    }
                }
            }
        }
    }
    Ok((digests, token_seqs))
}

fn score_boot_module(m: &Module, cases: &[BootCase]) -> (f64, f64, isize) {
    let mut passed = 0usize;
    let mut err = 0.0f64;
    for c in cases {
        let Some((got, _)) = eval_concrete_module(m, &c.cargs, &c.init_mem) else {
            return (0.0, -1e9, -(m.func.body.len() as isize));
        };
        let (matched, e) = match (got, c.cexpect) {
            (ConcreteVal::I32(a), ConcreteVal::I32(b)) => (
                a == b,
                (1.0 + (i64::from(a) - i64::from(b)).abs() as f64).ln(),
            ),
            (ConcreteVal::I64(a), ConcreteVal::I64(b)) => {
                let d = (i128::from(a) - i128::from(b))
                    .abs()
                    .min(i128::from(i64::MAX)) as f64;
                (a == b, (1.0 + d).ln())
            }
            (ConcreteVal::F32(a), ConcreteVal::F32(b)) => {
                if !a.is_finite() && !b.is_finite() {
                    (a.is_nan() && b.is_nan(), 0.0)
                } else if !a.is_finite() || !b.is_finite() {
                    (false, 50.0)
                } else {
                    let d = f64::from((a - b).abs());
                    (a.to_bits() == b.to_bits() || d <= 1e-5, (1.0 + d).ln())
                }
            }
            _ => (false, 50.0),
        };
        if matched {
            passed += 1;
        }
        err += e;
    }
    let n = cases.len().max(1) as f64;
    (passed as f64 / n, -(err / n), -(m.func.body.len() as isize))
}

fn eval_rerooter_split(
    name: &str,
    tasks: &[BootTask],
    dec: &TypedLatentDecoder,
    rerooter: &RootLtsRerooter,
    cfg: &RootLtsConfig,
    plain_solved: Option<&[bool]>,
) -> Result<(usize, f64, Vec<bool>, Vec<usize>)> {
    let mut solved_flags = Vec::with_capacity(tasks.len());
    let mut exps_vec = Vec::with_capacity(tasks.len());
    let mut solved = 0usize;
    let mut exp_sum = 0usize;
    for t in tasks {
        let typed_cfg = TypedValConfig {
            params: t.sig.params.clone(),
            result: t.sig.results[0],
            locals: t.locals.clone(),
            memory_pages: t.memory_pages,
            imports: Vec::new(),
            helpers: Vec::new(),
            max_tokens: dec.config().max_seq_len,
            max_control_depth: 2,
            allow_arena: false,
            i32_lits: vec![],
            i64_lits: vec![],
        };
        let part_refs: Vec<&[f32]> = t.parts.iter().map(Vec::as_slice).collect();
        let res = search_typed_root_lts(
            dec,
            &t.z_whole,
            &part_refs,
            t.sig_id,
            typed_cfg,
            "run",
            rerooter,
            cfg,
            |m| score_boot_module(m, &t.cases),
        )?;
        solved_flags.push(res.solved);
        exps_vec.push(res.expansions);
        if res.solved {
            solved += 1;
            exp_sum += res.expansions;
        }
    }
    let mean_exps = if solved > 0 {
        exp_sum as f64 / (solved as f64)
    } else {
        0.0
    };
    let common_mean = if let Some(base_flags) = plain_solved {
        let mut c_sum = 0usize;
        let mut c_cnt = 0usize;
        for ((&b_ok, &ok), &ex) in base_flags
            .iter()
            .zip(solved_flags.iter())
            .zip(exps_vec.iter())
        {
            if b_ok && ok {
                c_sum += ex;
                c_cnt += 1;
            }
        }
        if c_cnt > 0 {
            c_sum as f64 / (c_cnt as f64)
        } else {
            mean_exps
        }
    } else {
        mean_exps
    };
    println!(
        "  [{name:22}] solved={solved}/{} ({:.1}%), mean_exps={mean_exps:.2}, common_solved_exps={common_mean:.2}",
        tasks.len(),
        100.0 * (solved as f64) / (tasks.len().max(1) as f64)
    );
    Ok((solved, common_mean, solved_flags, exps_vec))
}

fn main() -> Result<()> {
    let root = PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .parent()
        .and_then(|p| p.parent())
        .context("locate repo root")?
        .to_path_buf();

    let enc = TypedSpecEncoder::from_file(&root.join("models/typed_spec_encoder_v1.safetensors"))?;
    let dec = TypedLatentDecoder::from_file(&root.join("models/typed_decoder_v2.safetensors"))?;
    let (excl_digests, excl_tokens) = load_exclusions(&root)?;

    let per_cat_target = 100usize;
    let mut by_cat: BTreeMap<String, Vec<BootTask>> = BTreeMap::new();
    for c in CATEGORIES {
        by_cat.insert(c.to_string(), Vec::new());
    }

    let corpus_dir = root.join("mlx/data/typed_corpus_v5");
    let mut shard_paths: Vec<PathBuf> = fs::read_dir(&corpus_dir)?
        .filter_map(|e| e.ok().map(|x| x.path()))
        .filter(|p| {
            p.extension()
                .is_some_and(|e| e.eq_ignore_ascii_case("jsonl"))
                && p.file_name()
                    .and_then(|s| s.to_str())
                    .is_some_and(|n| n.starts_with("typed_shard_"))
        })
        .collect();
    shard_paths.sort();

    let mut filtered_leaks = 0usize;
    for sp in shard_paths {
        let done_all = CATEGORIES
            .iter()
            .all(|&c| by_cat.get(c).is_some_and(|v| v.len() >= per_cat_target));
        if done_all {
            break;
        }
        let fh = File::open(&sp)?;
        let reader = BufReader::new(fh);
        for line in reader.lines() {
            let line = line?;
            if line.trim().is_empty() {
                continue;
            }
            let r: Value = serde_json::from_str(&line)?;
            let Some(cat) = r.get("category").and_then(Value::as_str) else {
                continue;
            };
            let Some(bucket) = by_cat.get_mut(cat) else {
                continue;
            };
            if bucket.len() >= per_cat_target {
                continue;
            }
            let Some(tok_arr) = r.get("typed_token_names").and_then(Value::as_array) else {
                continue;
            };
            if tok_arr.len() < 4 || tok_arr.len() > 28 {
                continue;
            }
            let toks: Vec<String> = tok_arr
                .iter()
                .filter_map(|t| t.as_str().map(str::to_string))
                .collect();
            let raw_cases = r
                .get("cases")
                .and_then(Value::as_array)
                .cloned()
                .unwrap_or_default();
            if raw_cases.len() < 4 {
                continue;
            }
            let sig_id = r.get("sig_id").and_then(Value::as_u64).unwrap_or(0) as usize;
            let digest = canonical_behavior_digest(sig_id, &raw_cases)?;
            if excl_digests.contains(&digest) || excl_tokens.contains(&toks) {
                filtered_leaks += 1;
                continue;
            }

            let param_types = r
                .get("param_types")
                .and_then(Value::as_array)
                .map(|a| {
                    a.iter()
                        .filter_map(|v| v.as_str().and_then(|s| parse_val_type(s).ok()))
                        .collect::<Vec<_>>()
                })
                .unwrap_or_default();
            let result_type = r
                .get("result_type")
                .and_then(Value::as_str)
                .and_then(|s| parse_val_type(s).ok())
                .unwrap_or(ValType::I32);
            let module_val = r.get("module").context("row missing module")?;
            let parsed_mod: Module = serde_json::from_value(module_val.clone())?;
            let locals = parsed_mod.func.locals;
            let has_memory = r
                .get("has_memory")
                .and_then(Value::as_bool)
                .unwrap_or(false)
                || parsed_mod.memory_pages.is_some();
            let memory_pages = parsed_mod.memory_pages.or(has_memory.then_some(1));

            let mut boot_cases = Vec::new();
            let mut io_cases = Vec::new();
            for rc in raw_cases.iter().take(8) {
                let mut targs = Vec::new();
                let mut cargs = Vec::new();
                let Some(a_arr) = rc.get("args").and_then(Value::as_array) else {
                    continue;
                };
                let mut ok_row = true;
                for item in a_arr {
                    if let Ok((ts, cs)) = parse_typed_scalar(item) {
                        targs.push(ts);
                        cargs.push(cs);
                    } else {
                        ok_row = false;
                        break;
                    }
                }
                if !ok_row {
                    continue;
                }
                let Some(exp_v) = rc.get("expect") else {
                    continue;
                };
                let Ok((expect, cexpect)) = parse_typed_scalar(exp_v) else {
                    continue;
                };
                let init_mem = rc
                    .get("memory_hex")
                    .and_then(Value::as_str)
                    .map(decode_hex_bytes)
                    .transpose()?
                    .unwrap_or_default();
                let nz = if init_mem.is_empty() {
                    0.0
                } else {
                    init_mem.iter().filter(|&&b| b != 0).count() as f32 / (init_mem.len() as f32)
                };
                io_cases.push(
                    TypedIoCase {
                        args: targs,
                        expect,
                        has_memory,
                        mem_in_nonzero_frac: nz,
                        mem_out_delta_frac: 0.0,
                        mem_words: [0; 4],
                    }
                    .with_memory(&init_mem),
                );
                boot_cases.push(BootCase {
                    cargs,
                    cexpect,
                    init_mem,
                });
            }
            if boot_cases.len() < 4 {
                continue;
            }
            let sig = FuncSig {
                params: param_types,
                results: vec![result_type],
            };
            let actual_sig_id = typed_sig_id(&sig, memory_pages.is_some(), !locals.is_empty());
            let enc_out = enc.encode_typed_cases_with_parts(
                &sig,
                actual_sig_id,
                &io_cases,
                memory_pages.is_some(),
                !locals.is_empty(),
            )?;
            bucket.push(BootTask {
                sig,
                sig_id: actual_sig_id,
                locals,
                memory_pages,
                cases: boot_cases,
                z_whole: enc_out.z_whole,
                parts: enc_out.parts,
            });
        }
    }

    let mut train_tasks = Vec::new();
    let mut val_tasks = Vec::new();
    for (cat, bucket) in &by_cat {
        let split = (bucket.len() * 4) / 5;
        println!(
            "Category {cat:10}: {} tasks (train={split}, val={})",
            bucket.len(),
            bucket.len().saturating_sub(split)
        );
    }
    for bucket in by_cat.into_values() {
        let split = (bucket.len() * 4) / 5;
        for (idx, t) in bucket.into_iter().enumerate() {
            if idx < split {
                train_tasks.push(t);
            } else {
                val_tasks.push(t);
            }
        }
    }
    println!(
        "Loaded bootstrap set (filtered_bench_leaks={filtered_leaks}): train={}, val={}",
        train_tasks.len(),
        val_tasks.len()
    );

    let search_cfg = RootLtsConfig {
        expansion_budget: 96,
        top_k_actions: 6,
        visit_slack: 1.25,
        soft_prune_gamma: 0.25,
        max_depth: 48,
    };

    println!("\nValidation baselines before bootstrapping:");
    let plain = RootLtsRerooter::plain_lts();
    let (plain_solved, plain_common, plain_flags, _) =
        eval_rerooter_split("plain_lts", &val_tasks, &dec, &plain, &search_cfg, None)?;

    let uniform = RootLtsRerooter::uniform_prior();
    let (uni_solved, uni_common, _, _) = eval_rerooter_split(
        "uniform_prior",
        &val_tasks,
        &dec,
        &uniform,
        &search_cfg,
        Some(&plain_flags),
    )?;

    let wasm_prior = RootLtsRerooter::wasm_structural_prior();
    let (wp_solved, wp_common, _, _) = eval_rerooter_split(
        "wasm_prior",
        &val_tasks,
        &dec,
        &wasm_prior,
        &search_cfg,
        Some(&plain_flags),
    )?;

    let mut candidates: Vec<(String, usize, f64, RootLtsRerooter)> = vec![
        (
            "uniform_prior".to_string(),
            uni_solved,
            uni_common,
            uniform.clone(),
        ),
        ("wasm_prior".to_string(), wp_solved, wp_common, wasm_prior),
    ];

    let mut rerooter = uniform.clone();
    for round in 1..=2usize {
        let mut traces: Vec<RootLtsTrace> = Vec::new();
        for t in &train_tasks {
            let typed_cfg = TypedValConfig {
                params: t.sig.params.clone(),
                result: t.sig.results[0],
                locals: t.locals.clone(),
                memory_pages: t.memory_pages,
                imports: Vec::new(),
                helpers: Vec::new(),
                max_tokens: dec.config().max_seq_len,
                max_control_depth: 2,
                allow_arena: false,
                i32_lits: vec![],
                i64_lits: vec![],
            };
            let part_refs: Vec<&[f32]> = t.parts.iter().map(Vec::as_slice).collect();
            let res = search_typed_root_lts_with_trace(
                &dec,
                &t.z_whole,
                &part_refs,
                t.sig_id,
                typed_cfg,
                "run",
                &rerooter,
                &search_cfg,
                |m| score_boot_module(m, &t.cases),
            )?;
            if res.solved {
                if let Some(tr) = res.trace {
                    traces.push(tr);
                }
            }
        }
        let loss_before = rerooter.surrogate_loss(&traces);
        let lr = if round == 1 { 0.08 } else { 0.05 };
        let loss_after = rerooter.fit_convex_surrogate(&traces, lr, 40, 0.05);
        println!(
            "\nBootstrap round {round}: solved_traces={}/{}, surrogate_loss {loss_before:.4} -> {loss_after:.4}",
            traces.len(),
            train_tasks.len()
        );
        let r_name = format!("boot_round_{round}");
        let (b_solved, b_common, _, _) = eval_rerooter_split(
            &r_name,
            &val_tasks,
            &dec,
            &rerooter,
            &search_cfg,
            Some(&plain_flags),
        )?;
        candidates.push((r_name, b_solved, b_common, rerooter.clone()));
    }

    // Promotion gate: pick candidate with val_solved >= plain_lts_solved and lowest common-solved mean expansions.
    let passing: Vec<_> = candidates
        .iter()
        .filter(|(_, s, _, _)| *s >= plain_solved)
        .collect();
    let (chosen_name, chosen_solved, chosen_exps, chosen_model) = if let Some(best) = passing
        .into_iter()
        .min_by(|a, b| b.1.cmp(&a.1).then_with(|| a.2.total_cmp(&b.2)))
    {
        (best.0.clone(), best.1, best.2, best.3.clone())
    } else {
        println!(
                "Promotion gate fallback: no candidate reached plain_lts ({plain_solved}/{}) cleanly; keeping uniform_prior ({uni_solved}, common_exps={plain_common:.2})",
                val_tasks.len()
            );
        (
            "uniform_prior_fallback".to_string(),
            uni_solved,
            uni_common,
            uniform,
        )
    };

    let out_path = root.join("models/root_lts_rerooter_v1.json");
    chosen_model.save_file(&out_path)?;
    println!(
        "\nPromoted [{chosen_name}] (val_solved={chosen_solved}/{}, common_exps={chosen_exps:.2} vs plain_lts {plain_solved}/{}, {plain_common:.2}) -> {}",
        val_tasks.len(),
        val_tasks.len(),
        out_path.display()
    );
    Ok(())
}
