//! Pure-Rust latent CEM + SMC program synthesis engine shared by `manifold`, `latent-server`, and `vectorc synth`.

mod latent;
mod typed;

use std::collections::HashMap;
use std::time::Instant;

use serde_json::{json, Value};
use vc_bridge::{TypedScalar, EMBEDDING_DIM};
use vc_ir::ValType;
use vc_smt::eval::ConcreteVal;
use vc_verify::WasmScalar;

use super::common::{parse_synth_cases, CasePair};
use super::{ManifoldEngine, OpError, OpOutcome};

/// Continuous latent specification/observation feedback returned by binary `latent-server` calls.
#[derive(Clone, Debug, Default)]
pub struct LatentFeedbackTensors {
    pub z_prior: Vec<f32>,
    pub z_spec: Vec<f32>,
    pub z_obs: Vec<f32>,
}

impl ManifoldEngine {
    pub(crate) fn op_synth(
        &self,
        args: &serde_json::Map<String, Value>,
    ) -> Result<OpOutcome, OpError> {
        self.op_synth_with_raw_hidden_states(args, None)
            .map(|(outcome, _)| outcome)
    }

    pub(crate) fn op_synth_with_raw_hidden_states(
        &self,
        args: &serde_json::Map<String, Value>,
        raw_hidden_states: Option<&[Vec<f32>]>,
    ) -> Result<(OpOutcome, LatentFeedbackTensors), OpError> {
        if args.contains_key("hidden_states_shape") && !args.contains_key("hidden_states_f16_b64") {
            return Err(OpError::new(
                "`hidden_states_shape` requires `hidden_states_f16_b64`",
                "Pass both `hidden_states_f16_b64` and `hidden_states_shape: [tokens, d_in]`.",
            ));
        }
        if args.contains_key("typed_cases") {
            return self.op_synth_typed(args, raw_hidden_states);
        }
        let has_latent_intent = raw_hidden_states.is_some()
            || args.contains_key("prompt")
            || args.contains_key("hidden_state")
            || args.contains_key("hidden_states")
            || args.contains_key("hidden_states_f16_b64");
        let has_io = args.contains_key("io") || args.contains_key("cases");
        if !has_io && has_latent_intent {
            return self.op_synth_latent_zero_shot(args, raw_hidden_states);
        }
        let scalar_cases = parse_synth_cases(args)?;
        validate_no_contradictory_i32_cases(&scalar_cases)?;
        let mut synthetic_args = args.clone();
        let tc_val: Vec<Value> = scalar_cases
            .iter()
            .map(|c| {
                json!({
                    "args": c.args.iter().map(|&v| json!({"type": "i32", "value": v})).collect::<Vec<_>>(),
                    "expect": {"type": "i32", "value": c.expect_i32},
                })
            })
            .collect();
        synthetic_args.insert("typed_cases".into(), Value::Array(tc_val));
        self.op_synth_typed(&synthetic_args, raw_hidden_states)
    }
}

pub(super) fn validate_no_contradictory_i32_cases(cases: &[CasePair]) -> Result<(), OpError> {
    let mut seen: HashMap<&[i32], i32> = HashMap::with_capacity(cases.len());
    for (idx, c) in cases.iter().enumerate() {
        if let Some(&prev) = seen.get(c.args.as_slice()) {
            if prev != c.expect_i32 {
                return Err(OpError::new(
                    format!(
                        "contradictory I/O specification at case {idx}: args {:?} map to both {prev} and {}",
                        c.args, c.expect_i32
                    ),
                    "Ensure every duplicate input tuple in `io`/`cases` specifies the same expected output.",
                ));
            }
        } else {
            seen.insert(c.args.as_slice(), c.expect_i32);
        }
    }
    Ok(())
}

fn typed_scalar_key(s: TypedScalar) -> (u8, u64) {
    match s {
        TypedScalar::I32(v) => (0, u64::from(v as u32)),
        TypedScalar::I64(v) => (1, v as u64),
        TypedScalar::F32(v) => (2, u64::from(v.to_bits())),
    }
}

pub(super) fn validate_no_contradictory_typed_cases(
    cases: &[TypedSynthCase],
) -> Result<(), OpError> {
    type TypedCaseKey<'a> = (Vec<(u8, u64)>, &'a [u8]);
    let mut seen: HashMap<TypedCaseKey<'_>, (u8, u64)> = HashMap::with_capacity(cases.len());
    for (idx, c) in cases.iter().enumerate() {
        let akey: Vec<(u8, u64)> = c.args.iter().copied().map(typed_scalar_key).collect();
        let exp_key = typed_scalar_key(c.expect);
        if let Some(&prev) = seen.get(&(akey.clone(), c.init_mem.as_slice())) {
            if prev != exp_key {
                return Err(OpError::new(
                    format!("contradictory `typed_cases` specification at case {idx}: duplicate input maps to conflicting outputs"),
                    "Ensure every duplicate `(args, memory_hex)` entry in `typed_cases` maps to one unique expected output.",
                ));
            }
        } else {
            seen.insert((akey, c.init_mem.as_slice()), exp_key);
        }
    }
    Ok(())
}

pub(super) struct EffortParams {
    pub(super) pop_size: usize,
    pub(super) max_iters: usize,
    pub(super) smc_particles: usize,
    pub(super) wss_scale: f32,
    pub(super) root_lts_budget: usize,
    pub(super) intact_jump: bool,
}

pub(super) fn resolve_effort_params(
    args: &serde_json::Map<String, Value>,
    default_wss: f32,
) -> Result<EffortParams, OpError> {
    let (p_pop, p_iters, p_smc, p_wss, p_lts, p_jump) = match args.get("effort") {
        None => (48usize, 25usize, 24usize, default_wss, usize::MAX, true),
        Some(v) => {
            let s = v.as_str().ok_or_else(|| {
                OpError::new(
                    "`effort` must be a string",
                    "Use `fast`, `balanced`, or `thorough`.",
                )
            })?;
            match s {
                "fast" => (8, 0, 16, 0.0, 0, true),
                "balanced" => (32, 6, 24, 0.15, 64, true),
                "thorough" => (48, 12, 32, 0.20, 128, true),
                other => {
                    return Err(OpError::new(
                        format!("unsupported `effort` preset `{other}`"),
                        "Use `fast`, `balanced`, or `thorough`.",
                    ));
                }
            }
        }
    };
    let pop_size = args
        .get("pop_size")
        .and_then(Value::as_u64)
        .map_or(p_pop, |v| v as usize)
        .clamp(8, 256);
    let max_iters = args
        .get("max_iters")
        .and_then(Value::as_u64)
        .map_or(p_iters, |v| v as usize)
        .clamp(0, 100);
    let smc_particles = args
        .get("smc_particles")
        .and_then(Value::as_u64)
        .map_or(p_smc, |v| v as usize)
        .clamp(0, 128);
    let wss_scale = args
        .get("wss_scale")
        .and_then(Value::as_f64)
        .map_or(p_wss, |v| v as f32)
        .clamp(0.0, 0.5);
    let default_lts = if p_lts == usize::MAX {
        if max_iters > 0 {
            96
        } else {
            0
        }
    } else {
        p_lts
    };
    let root_lts_budget = args
        .get("root_lts_budget")
        .and_then(Value::as_u64)
        .map_or(default_lts, |v| v as usize)
        .clamp(0, 1024);
    let intact_jump = args
        .get("intact_jump")
        .and_then(Value::as_bool)
        .unwrap_or(p_jump);
    Ok(EffortParams {
        pop_size,
        max_iters,
        smc_particles,
        wss_scale,
        root_lts_budget,
        intact_jump,
    })
}

pub(super) fn parse_budget_ms(
    args: &serde_json::Map<String, Value>,
) -> Result<Option<u64>, OpError> {
    let Some(v) = args.get("budget_ms") else {
        return Ok(None);
    };
    let n = v.as_u64().ok_or_else(|| {
        OpError::new(
            "`budget_ms` must be a positive integer",
            "Pass `budget_ms` in [10, 60000] milliseconds.",
        )
    })?;
    Ok(Some(n.clamp(10, 60_000)))
}

pub(super) fn budget_exhausted_now(t0: &Instant, budget_ms: Option<u64>) -> bool {
    budget_ms.is_some_and(|ms| {
        let cap_ms = f64::from(u32::try_from(ms).unwrap_or(60_000));
        t0.elapsed().as_secs_f64() * 1000.0 >= cap_ms
    })
}

pub(super) fn build_meter_json(
    budget_ms: Option<u64>,
    elapsed_ms: f64,
    phase_stop: &str,
    evaluations: usize,
    intact_jump_used: bool,
) -> Value {
    let budget_exhausted = budget_ms.is_some_and(|ms| {
        let cap_ms = f64::from(u32::try_from(ms).unwrap_or(60_000));
        elapsed_ms >= cap_ms || phase_stop == "budget_exhausted"
    });
    let elapsed_val = budget_ms.map(|_| (elapsed_ms * 100.0).round() / 100.0);
    json!({
        "elapsed_ms": elapsed_val,
        "budget_ms": budget_ms,
        "budget_exhausted": budget_exhausted,
        "phase_stop": phase_stop,
        "evaluations": evaluations,
        "intact_jump_used": intact_jump_used,
    })
}
#[derive(Clone, Debug)]
pub(super) struct TypedSynthCase {
    pub(super) args: Vec<TypedScalar>,
    pub(super) expect: TypedScalar,
    pub(super) init_mem: Vec<u8>,
    pub(super) expect_mem: Option<Vec<u8>>,
}

pub(super) fn parse_opt_init_z(v: Option<&Value>) -> Result<Option<Vec<f32>>, OpError> {
    let Some(val) = v else {
        return Ok(None);
    };
    let arr = val.as_array().ok_or_else(|| {
        OpError::new(
            "`init_z` must be a 256-float array",
            "Pass a 256-float array for `init_z`.",
        )
    })?;
    if arr.len() != EMBEDDING_DIM {
        return Err(OpError::new(
            format!(
                "`init_z` length {} != EMBEDDING_DIM ({EMBEDDING_DIM})",
                arr.len()
            ),
            "Pass a 256-float vector for `init_z`.",
        ));
    }
    let mut out = Vec::with_capacity(EMBEDDING_DIM);
    for (i, item) in arr.iter().enumerate() {
        let f = item.as_f64().ok_or_else(|| {
            OpError::new(
                format!("`init_z[{i}]` must be a number"),
                "Pass finite floats.",
            )
        })?;
        if !f.is_finite() {
            return Err(OpError::new(
                format!("`init_z[{i}]` is non-finite"),
                "All `init_z` entries must be finite.",
            ));
        }
        out.push(f as f32);
    }
    Ok(Some(out))
}

pub(super) fn parse_val_type_str(s: &str) -> Result<ValType, OpError> {
    match s {
        "i32" => Ok(ValType::I32),
        "i64" => Ok(ValType::I64),
        "f32" => Ok(ValType::F32),
        other => Err(OpError::new(
            format!("unsupported typed synth ValType `{other}`"),
            "Use `i32`, `i64`, or `f32`.",
        )),
    }
}

pub(super) fn parse_val_types_opt(val: Option<&Value>) -> Result<Option<Vec<ValType>>, OpError> {
    let Some(v) = val else {
        return Ok(None);
    };
    let arr = v.as_array().ok_or_else(|| {
        OpError::new(
            "`param_types`/`locals` must be arrays",
            "Use `[\"i64\", \"i64\"]`.",
        )
    })?;
    let mut out = Vec::with_capacity(arr.len());
    for item in arr {
        let s = item.as_str().ok_or_else(|| {
            OpError::new(
                "type array entries must be strings",
                "Use `i32`, `i64`, or `f32`.",
            )
        })?;
        out.push(parse_val_type_str(s)?);
    }
    Ok(Some(out))
}

pub(super) fn typed_to_concrete(s: TypedScalar) -> ConcreteVal {
    match s {
        TypedScalar::I32(v) => ConcreteVal::I32(v),
        TypedScalar::I64(v) => ConcreteVal::I64(v),
        TypedScalar::F32(v) => ConcreteVal::F32(v),
    }
}

pub(super) fn typed_to_wasm(s: TypedScalar) -> WasmScalar {
    match s {
        TypedScalar::I32(v) => WasmScalar::I32(v),
        TypedScalar::I64(v) => WasmScalar::I64(v),
        TypedScalar::F32(v) => WasmScalar::F32(v),
    }
}

pub(super) fn concrete_to_typed_scalar(c: ConcreteVal) -> Option<TypedScalar> {
    match c {
        ConcreteVal::I32(v) => Some(TypedScalar::I32(v)),
        ConcreteVal::I64(v) => Some(TypedScalar::I64(v)),
        ConcreteVal::F32(v) => Some(TypedScalar::F32(v)),
        ConcreteVal::F64(_) => None,
    }
}

#[cfg(test)]
mod tests {
    use super::latent::{
        decode_f16_b64_hidden_states, extract_prompt_literals, literal_match_bonus,
    };
    use super::*;
    use vc_ir::{Func, FuncSig, Instr, Module, PROGRAM_IR_VERSION};
    use vc_smt::eval::eval_concrete_module;

    fn mk_test_mod(body: Vec<Instr>) -> Module {
        Module {
            program_ir_version: PROGRAM_IR_VERSION,
            export_name: "run".to_string(),
            imports: Vec::new(),
            memory_pages: None,
            helpers: Vec::new(),
            func: Func {
                sig: FuncSig {
                    params: vec![ValType::I32],
                    results: vec![ValType::I32],
                },
                locals: Vec::new(),
                body,
            },
        }
    }

    #[test]
    fn typed_case_keys_distinguish_signed_zero() {
        let case = |arg, expect| TypedSynthCase {
            args: vec![TypedScalar::F32(arg)],
            expect: TypedScalar::I32(expect),
            init_mem: Vec::new(),
            expect_mem: None,
        };
        assert!(
            validate_no_contradictory_typed_cases(&[case(0.0, 0), case(-0.0, i32::MIN),]).is_ok()
        );
        assert!(
            validate_no_contradictory_typed_cases(&[case(-0.0, 0), case(-0.0, i32::MIN),]).is_err()
        );
    }

    #[test]
    fn extract_prompt_literals_handles_signed_hex_and_floats() {
        let (ints, floats) =
            extract_prompt_literals("Return (x & 0xff) + -5 or clamp to 2.5 and 1.0.");
        assert!(ints.contains(&255));
        assert!(ints.contains(&-5));
        assert!(floats.iter().any(|&f| (f - 2.5).abs() < 1e-5));
        assert!(floats.iter().any(|&f| (f - 1.0).abs() < 1e-5));
        // Identifier words like `i32` or `arg0` must never produce spurious numbers.
        let (clean_i, clean_f) = extract_prompt_literals("Take i32 arg0 and compute abs_diff.");
        assert_eq!(clean_i, Vec::<i64>::new());
        assert_eq!(clean_f, Vec::<f32>::new());
    }

    #[test]
    fn decode_f16_b64_roundtrip_and_fail_closed_validation() {
        use base64::{engine::general_purpose::STANDARD as BASE64_STD, Engine as _};
        let bytes: Vec<u8> = [0x3C00u16, 0xC000u16, 0x3800u16, 0x0000u16]
            .into_iter()
            .flat_map(u16::to_le_bytes)
            .collect();
        let b64 = BASE64_STD.encode(&bytes);
        let decoded = decode_f16_b64_hidden_states(&b64, [2, 2]).expect("decode f16 b64");
        assert_eq!(decoded, vec![vec![1.0f32, -2.0f32], vec![0.5f32, 0.0f32]]);
        assert!(decode_f16_b64_hidden_states(&b64, [2, 3]).is_err());
        let nan_bytes: Vec<u8> = [0x7E00u16, 0x3C00u16]
            .into_iter()
            .flat_map(u16::to_le_bytes)
            .collect();
        assert!(decode_f16_b64_hidden_states(&BASE64_STD.encode(&nan_bytes), [1, 2]).is_err());
    }

    #[test]
    fn literal_match_bonus_rewards_prompt_constants_and_penalizes_spurious() {
        let (ints, floats) = extract_prompt_literals("Return x + 42.");
        let good = mk_test_mod(vec![
            Instr::LocalGet { index: 0 },
            Instr::I32Const { value: 42 },
            Instr::I32Add,
            Instr::Return,
        ]);
        let wrong = mk_test_mod(vec![
            Instr::LocalGet { index: 0 },
            Instr::I32Const { value: 99 },
            Instr::I32Add,
            Instr::Return,
        ]);
        assert!((literal_match_bonus(&good, &ints, &floats) - 0.45).abs() < 1e-5);
        assert!((literal_match_bonus(&wrong, &ints, &floats) + 0.15).abs() < 1e-5);

        let grounded = super::latent::ground_prompt_literal_candidates(&wrong, &ints)
            .expect("substitute single non-vocab literal");
        assert_eq!(grounded.func.body, good.func.body);

        // Vocab constants like 8 must never override standard candidates via grounding.
        let (vocab_i, _) = extract_prompt_literals("Return x + 8.");
        assert!(super::latent::ground_prompt_literal_candidates(&wrong, &vocab_i).is_none());
    }

    #[test]
    fn consensus_favors_real_loop_and_probes_slices_without_trapping() {
        let sum_loop = Module {
            program_ir_version: PROGRAM_IR_VERSION,
            export_name: "run".to_string(),
            imports: Vec::new(),
            memory_pages: None,
            helpers: Vec::new(),
            func: Func {
                sig: FuncSig {
                    params: vec![ValType::I32],
                    results: vec![ValType::I32],
                },
                locals: vec![ValType::I32, ValType::I32],
                body: vec![
                    Instr::I32Const { value: 0 },
                    Instr::LocalSet { index: 1 },
                    Instr::I32Const { value: 0 },
                    Instr::LocalSet { index: 2 },
                    Instr::Loop {
                        result: None,
                        body: vec![Instr::IfElse {
                            result: None,
                            then_body: vec![
                                Instr::LocalGet { index: 1 },
                                Instr::LocalGet { index: 2 },
                                Instr::I32Add,
                                Instr::LocalSet { index: 1 },
                                Instr::LocalGet { index: 2 },
                                Instr::I32Const { value: 1 },
                                Instr::I32Add,
                                Instr::LocalSet { index: 2 },
                                Instr::I32Const { value: 1 },
                                Instr::BrIf { depth: 1 },
                            ],
                            else_body: Vec::new(),
                        }],
                    },
                    Instr::LocalGet { index: 1 },
                    Instr::Return,
                ],
            },
        };
        // Wait: insert loop condition before IfElse cleanly
        let mut loop_mod = sum_loop;
        if let Instr::Loop { body, .. } = &mut loop_mod.func.body[4] {
            body.insert(0, Instr::I32LtS);
            body.insert(0, Instr::LocalGet { index: 0 });
            body.insert(0, Instr::LocalGet { index: 2 });
        }
        let trivial = Module {
            func: Func {
                locals: vec![ValType::I32, ValType::I32],
                ..mk_test_mod(vec![Instr::LocalGet { index: 0 }, Instr::Return]).func
            },
            ..loop_mod.clone()
        };
        // With bounded loop parsimony, a confident loop candidate must beat a low-prob 2-node stub.
        let win = ManifoldEngine::select_consensus_typed_winner(
            vec![(trivial, -1.6), (loop_mod.clone(), -0.15)],
            &loop_mod.func.sig,
            false,
            true,
        )
        .expect("consensus loop winner");
        assert_eq!(win.func.body, loop_mod.func.body);

        // Slice memory probes must keep valid byte scans strictly in bounds (no OOB trap).
        let u8_sig = FuncSig {
            params: vec![ValType::I32, ValType::I32],
            results: vec![ValType::I32],
        };
        let (probes, mem) = ManifoldEngine::consensus_probe_inputs(&u8_sig, true, true);
        assert!(mem.len() >= 64);
        let scan = Module {
            program_ir_version: PROGRAM_IR_VERSION,
            export_name: "run".to_string(),
            imports: Vec::new(),
            memory_pages: Some(1),
            helpers: Vec::new(),
            func: Func {
                sig: u8_sig,
                locals: vec![ValType::I32, ValType::I32],
                body: vec![
                    Instr::I32Const { value: 0 },
                    Instr::LocalSet { index: 2 },
                    Instr::I32Const { value: 0 },
                    Instr::LocalSet { index: 3 },
                    Instr::Loop {
                        result: None,
                        body: vec![
                            Instr::LocalGet { index: 3 },
                            Instr::LocalGet { index: 1 },
                            Instr::I32LtS,
                            Instr::IfElse {
                                result: None,
                                then_body: vec![
                                    Instr::LocalGet { index: 2 },
                                    Instr::LocalGet { index: 0 },
                                    Instr::LocalGet { index: 3 },
                                    Instr::I32Add,
                                    Instr::I32Load8U { offset: 0 },
                                    Instr::I32Add,
                                    Instr::LocalSet { index: 2 },
                                    Instr::LocalGet { index: 3 },
                                    Instr::I32Const { value: 1 },
                                    Instr::I32Add,
                                    Instr::LocalSet { index: 3 },
                                    Instr::I32Const { value: 1 },
                                    Instr::BrIf { depth: 1 },
                                ],
                                else_body: Vec::new(),
                            },
                        ],
                    },
                    Instr::LocalGet { index: 2 },
                    Instr::Return,
                ],
            },
        };
        for p in &probes {
            assert!(
                eval_concrete_module(&scan, p, &mem).is_some(),
                "slice consensus probe trapped on {p:?}"
            );
        }
    }
}
