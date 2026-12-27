//! Zero-shot neural latent projection, compact `f16` transport decoding, and consensus selection.

use std::collections::HashSet;
use std::fs;
use std::path::Path;
use std::time::Instant;

use base64::{engine::general_purpose::STANDARD as BASE64_STD, Engine as _};
use serde_json::{json, Value};
use vc_bridge::{
    f16_to_f32, typed_sig_id, DirectLatentWasmDecoder, LatentProjector, ProjectedLatent,
    PromptLatentBridge, TypedIoCase, TypedSpecEncoder,
};
use vc_ir::decompile::decompile_module;
use vc_ir::{
    instr_tree_node_count, validate_module, Func, FuncSig, ImportDecl, Instr, Module,
    TypedValConfig, ValType,
};
use vc_lower_wasm::lower_module;
use vc_refine::{canonicalize_module, EGraphConfig};
use vc_smt::eval::{eval_concrete_module, ConcreteVal};
use vc_verify::{sha256_hex, CompileLimits, CompiledModule, WasmPolicy};

use super::super::common::{
    ir_err, load_link_context_cached, parse_opt_lang, write_verification_receipt,
};
use super::super::{ManifoldEngine, OpError, OpOutcome, SequenceAdapter};
use super::{
    budget_exhausted_now, build_meter_json, concrete_to_typed_scalar, parse_budget_ms,
    parse_val_type_str, parse_val_types_opt, resolve_effort_params, typed_to_concrete,
    LatentFeedbackTensors, TypedSynthCase,
};

pub(crate) fn decode_f16_b64_hidden_states(
    b64: &str,
    shape: [usize; 2],
) -> Result<Vec<Vec<f32>>, OpError> {
    let [t, d] = shape;
    if !(1..=64).contains(&t) || !(1..=8192).contains(&d) {
        return Err(OpError::new(
            format!("invalid `hidden_states_shape` [{t}, {d}]"),
            "Use `[tokens, d_in]` with 1 <= tokens <= 64 and 1 <= d_in <= 8192.",
        ));
    }
    let expected_bytes = t
        .checked_mul(d)
        .and_then(|n| n.checked_mul(2))
        .ok_or_else(|| OpError::new("hidden_states shape overflow", "Reduce tensor size."))?;
    let raw = BASE64_STD.decode(b64.trim()).map_err(|e| {
        OpError::new(
            format!("invalid `hidden_states_f16_b64` base64: {e}"),
            "Encode raw little-endian IEEE-754 float16 bytes with standard base64.",
        )
    })?;
    if raw.len() != expected_bytes {
        return Err(OpError::new(
            format!(
                "`hidden_states_f16_b64` decoded {} bytes != expected {expected_bytes} for shape [{t}, {d}]",
                raw.len()
            ),
            "Ensure raw byte length equals `tokens * d_in * 2` little-endian float16 bytes.",
        ));
    }
    let (pairs_all, _) = raw.as_chunks::<2>();
    let mut seq = Vec::with_capacity(t);
    for row_pairs in pairs_all.chunks_exact(d) {
        let mut row = Vec::with_capacity(d);
        for &pair in row_pairs {
            let v = f16_to_f32(u16::from_le_bytes(pair));
            if !v.is_finite() {
                return Err(OpError::new(
                    "`hidden_states_f16_b64` contains non-finite f16 values",
                    "Pass finite float16 values.",
                ));
            }
            row.push(v);
        }
        seq.push(row);
    }
    Ok(seq)
}

fn decode_f16_b64_from_args(
    args: &serde_json::Map<String, Value>,
) -> Result<Vec<Vec<f32>>, OpError> {
    let b64 = args
        .get("hidden_states_f16_b64")
        .and_then(Value::as_str)
        .ok_or_else(|| {
            OpError::new(
                "`hidden_states_f16_b64` must be a base64 string",
                "Encode row-major little-endian float16 `[T, d_in]` bytes with standard base64.",
            )
        })?;
    let shape_arr = args
        .get("hidden_states_shape")
        .and_then(Value::as_array)
        .ok_or_else(|| {
            OpError::new(
                "`hidden_states_f16_b64` requires `hidden_states_shape`",
                "Pass `hidden_states_shape: [tokens, d_in]` alongside `hidden_states_f16_b64`.",
            )
        })?;
    if shape_arr.len() != 2 {
        return Err(OpError::new(
            "`hidden_states_shape` must be a 2-element integer array `[tokens, d_in]`",
            "Pass `hidden_states_shape: [tokens, d_in]`.",
        ));
    }
    let t = shape_arr[0]
        .as_u64()
        .and_then(|v| usize::try_from(v).ok())
        .ok_or_else(|| {
            OpError::new(
                "`hidden_states_shape[0]` must be a positive integer",
                "Use `[tokens, d_in]` with 1 <= tokens <= 64.",
            )
        })?;
    let d = shape_arr[1]
        .as_u64()
        .and_then(|v| usize::try_from(v).ok())
        .ok_or_else(|| {
            OpError::new(
                "`hidden_states_shape[1]` must be a positive integer",
                "Use `[tokens, d_in]` with 1 <= d_in <= 8192.",
            )
        })?;
    decode_f16_b64_hidden_states(b64, [t, d])
}

struct DisambigCluster {
    sig_bits: Vec<u64>,
    from_nl: bool,
    best_logp: f32,
    best_nodes: usize,
    best_mod: Module,
    io_cases: Vec<TypedIoCase>,
}

impl ManifoldEngine {
    pub(super) fn consensus_probe_inputs(
        sig: &FuncSig,
        has_memory: bool,
        has_loops: bool,
    ) -> (Vec<Vec<ConcreteVal>>, Vec<u8>) {
        const I32_SCALAR_P: [i32; 8] = [-17, 0, 1, 7, -256, 1024, 65535, -3];
        const I32_LOOP_P: [i32; 8] = [-1, 0, 1, 2, 3, 4, 5, 7];
        const MEM_PTR_BASE: [i32; 8] = [0, 8, 16, 0, 8, 16, 0, 4];
        const MEM_LEN_P: [i32; 8] = [0, 1, 2, 3, 4, 5, 2, 6];
        const MEM_EXTRA_P: [i32; 8] = [-1, 0, 3, 5, 2, 4, 1, 7];
        const I64_P: [i64; 8] = [
            -17,
            0,
            1,
            1_000_000_007,
            -99,
            123_456_789,
            2_147_483_660,
            -7,
        ];
        const F32_P: [f32; 8] = [-2.5, 0.0, 1.5, 3.25, -0.5, 7.0, 12.5, -1.25];

        let mut mem = Vec::new();
        if has_memory {
            // 128-byte (32 i32 words) buffer keeps all valid u8/i32/i64 slice probes in bounds.
            let words = [
                5i32, -9, 12, 3, 7, -4, 1, 2, -11, 8, 15, 0, -6, 19, 4, 21, 9, -2, 6, 14, -7, 11,
                3, -5, 13, 0, -8, 17, 2, 10, -1, 4,
            ];
            for word in words {
                mem.extend_from_slice(&word.to_le_bytes());
            }
        }
        let mut probes = Vec::with_capacity(8);
        for p_idx in 0..8 {
            let mut args = Vec::with_capacity(sig.params.len());
            for (slot, &vt) in sig.params.iter().enumerate() {
                let pick = (p_idx + slot * 3) % 8;
                args.push(match vt {
                    ValType::I32 if has_memory => {
                        let v = match slot {
                            0 => MEM_PTR_BASE[p_idx],
                            1 => MEM_LEN_P[p_idx],
                            2 => MEM_EXTRA_P[p_idx],
                            _ => I32_LOOP_P[pick],
                        };
                        ConcreteVal::I32(v)
                    }
                    ValType::I32 if has_loops => ConcreteVal::I32(I32_LOOP_P[pick]),
                    ValType::I32 => ConcreteVal::I32(I32_SCALAR_P[pick]),
                    ValType::I64 if has_memory => ConcreteVal::I64(i64::from(MEM_EXTRA_P[pick])),
                    ValType::I64 if has_loops => ConcreteVal::I64(i64::from(I32_LOOP_P[pick])),
                    ValType::I64 => ConcreteVal::I64(I64_P[pick]),
                    ValType::F32 => ConcreteVal::F32(F32_P[pick]),
                    ValType::F64 => ConcreteVal::F64(f64::from(F32_P[pick])),
                });
            }
            probes.push(args);
        }
        (probes, mem)
    }

    pub(super) fn concrete_val_bits(v: ConcreteVal) -> u64 {
        match v {
            ConcreteVal::I32(x) => u64::from(x as u32),
            ConcreteVal::I64(x) => x as u64,
            ConcreteVal::F32(x) => u64::from(if x == 0.0 {
                0.0f32.to_bits()
            } else {
                x.to_bits()
            }),
            ConcreteVal::F64(x) => {
                if x == 0.0 {
                    0.0f64.to_bits()
                } else {
                    x.to_bits()
                }
            }
        }
    }

    fn project_sequence_with_resampler(
        &self,
        seq_vecs: &[Vec<f32>],
        adapter_path: Option<&str>,
    ) -> Result<ProjectedLatent, OpError> {
        let refs: Vec<&[f32]> = seq_vecs.iter().map(Vec::as_slice).collect();
        if let Some(p) = adapter_path {
            let SequenceAdapter::Resampler(resampler) = self.sequence_adapter(Path::new(p))? else {
                return Err(OpError::new("expected a sequence resampler", "Use a latent_resampler_v1 checkpoint."));
            };
            resampler.project_sequence(&refs)
        } else {
            let resampler = self.load_resampler().ok_or_else(|| {
                OpError::new(
                    "latent resampler `models/latent_resampler_v1.safetensors` not found",
                    "Set `MANIFOLD_RESAMPLER=/path/to/latent_resampler_v1.safetensors` or pass `adapter_weights`.",
                )
            })?;
            resampler.project_sequence(&refs)
        }
        .map_err(|e| {
            OpError::new(
                format!("hidden_states resampler projection failed: {e:#}"),
                "Ensure every `hidden_states[t]` vector matches the resampler `d_in`.",
            )
        })
    }

    pub(super) fn resolve_latent_prior_with_raw(
        &self,
        args: &serde_json::Map<String, Value>,
        raw_hidden_states: Option<&[Vec<f32>]>,
    ) -> Result<Option<(ProjectedLatent, &'static str)>, OpError> {
        let adapter_path = args.get("adapter_weights").and_then(Value::as_str);
        if raw_hidden_states.is_some()
            && (args.contains_key("hidden_states")
                || args.contains_key("hidden_states_f16_b64")
                || args.contains_key("hidden_states_shape")
                || args.contains_key("hidden_state")
                || args.contains_key("prompt"))
        {
            return Err(OpError::new(
                "conflicting binary and JSON latent inputs",
                "Omit JSON `hidden_states`/`hidden_states_f16_b64`/`hidden_state`/`prompt` when streaming raw hidden states.",
            ));
        }
        if args.contains_key("hidden_states_f16_b64")
            && (args.contains_key("hidden_states")
                || args.contains_key("hidden_state")
                || args.contains_key("prompt"))
        {
            return Err(OpError::new(
                "conflicting `hidden_states_f16_b64` and `hidden_states`/`hidden_state`/`prompt`",
                "Pass only one latent prior representation per synthesis call.",
            ));
        }
        if let Some(seq_vecs) = raw_hidden_states {
            let proj = self.project_sequence_with_resampler(seq_vecs, adapter_path)?;
            return Ok(Some((proj, "latent_resampler")));
        }
        if args.contains_key("hidden_states_f16_b64") {
            let seq_vecs = decode_f16_b64_from_args(args)?;
            let proj = self.project_sequence_with_resampler(&seq_vecs, adapter_path)?;
            return Ok(Some((proj, "latent_resampler")));
        }
        if let Some(hss_val) = args.get("hidden_states") {
            let seq_arr = hss_val.as_array().ok_or_else(|| {
                OpError::new(
                    "`hidden_states` must be a non-empty 2D float array",
                    "Pass a T x d_in matrix of LLM residual-stream vectors in `hidden_states`.",
                )
            })?;
            if seq_arr.is_empty() {
                return Err(OpError::new(
                    "`hidden_states` must not be empty",
                    "Provide at least one hidden-state token vector in `hidden_states`.",
                ));
            }
            let mut seq_vecs: Vec<Vec<f32>> = Vec::with_capacity(seq_arr.len());
            for (t, row_v) in seq_arr.iter().enumerate() {
                let row_arr = row_v.as_array().ok_or_else(|| {
                    OpError::new(
                        format!("`hidden_states[{t}]` must be a float array"),
                        "Each entry in `hidden_states` must be a finite numeric vector.",
                    )
                })?;
                let mut row = Vec::with_capacity(row_arr.len());
                for (i, item) in row_arr.iter().enumerate() {
                    let f = item.as_f64().ok_or_else(|| {
                        OpError::new(
                            format!("`hidden_states[{t}][{i}]` must be numeric"),
                            "Pass finite floating-point numbers in `hidden_states`.",
                        )
                    })?;
                    if !f.is_finite() {
                        return Err(OpError::new(
                            format!("`hidden_states[{t}][{i}]` is non-finite"),
                            "Pass finite floating-point numbers in `hidden_states`.",
                        ));
                    }
                    row.push(f as f32);
                }
                seq_vecs.push(row);
            }
            let proj = self.project_sequence_with_resampler(&seq_vecs, adapter_path)?;
            return Ok(Some((proj, "latent_resampler")));
        }
        if let Some(hs_val) = args.get("hidden_state") {
            let arr = hs_val.as_array().ok_or_else(|| {
                OpError::new(
                    "`hidden_state` must be a float array",
                    "Pass an LLM residual-stream float vector in `hidden_state`.",
                )
            })?;
            let mut hidden = Vec::with_capacity(arr.len());
            for (i, v) in arr.iter().enumerate() {
                let f = v.as_f64().ok_or_else(|| {
                    OpError::new(
                        format!("`hidden_state[{i}]` must be numeric"),
                        "Pass finite floating-point numbers.",
                    )
                })?;
                if !f.is_finite() {
                    return Err(OpError::new(
                        format!("`hidden_state[{i}]` is non-finite"),
                        "Pass finite floating-point numbers.",
                    ));
                }
                hidden.push(f as f32);
            }
            let p = adapter_path.ok_or_else(|| {
                OpError::new(
                    "`hidden_state` requires `adapter_weights` path",
                    "Pass `adapter_weights: \"/path/to/llm_latent_adapter_v1.safetensors\"`.",
                )
            })?;
            let projector = LatentProjector::from_file(Path::new(p)).map_err(|e| {
                OpError::new(
                    format!("load adapter_weights `{p}` failed: {e:#}"),
                    "Provide a valid `llm_latent_adapter_v1` Safetensors checkpoint.",
                )
            })?;
            let proj = projector.project(&hidden).map_err(|e| {
                OpError::new(
                    format!("hidden_state projection failed: {e:#}"),
                    "Ensure `hidden_state` length matches adapter `d_in`.",
                )
            })?;
            return Ok(Some((proj, "llm_latent_adapter")));
        }

        if let Some(prompt) = args.get("prompt").and_then(Value::as_str) {
            if let Some(p) = adapter_path {
                let bridge = PromptLatentBridge::from_file(Path::new(p)).map_err(|e| {
                    OpError::new(
                        format!("load prompt bridge `{p}` failed: {e:#}"),
                        "Provide a valid `nl_latent_bridge_v1` Safetensors checkpoint.",
                    )
                })?;
                let proj = bridge.encode_prompt(prompt).map_err(|e| {
                    OpError::new(
                        format!("prompt projection failed: {e:#}"),
                        "Provide a valid UTF-8 intent prompt.",
                    )
                })?;
                return Ok(Some((proj, "nl_latent_bridge")));
            }
            let bridge = self.load_nl_bridge().ok_or_else(|| {
                OpError::new(
                    "NL latent bridge `models/nl_latent_bridge_v1.safetensors` not found",
                    "Set `MANIFOLD_NL_BRIDGE=/path/to/nl_latent_bridge_v1.safetensors` or pass `adapter_weights`.",
                )
            })?;
            let proj = bridge.encode_prompt(prompt).map_err(|e| {
                OpError::new(
                    format!("prompt projection failed: {e:#}"),
                    "Provide a valid UTF-8 intent prompt.",
                )
            })?;
            return Ok(Some((proj, "nl_latent_bridge")));
        }

        Ok(None)
    }

    pub(super) fn resolve_direct_decoder_for_seq(
        &self,
        args: &serde_json::Map<String, Value>,
        seq_vecs: &[Vec<f32>],
    ) -> Result<Option<DirectDecoderHandle<'_>>, OpError> {
        let adapter_path = args.get("adapter_weights").and_then(Value::as_str);
        if let Some(p) = adapter_path {
            let path = Path::new(p);
            if self
                .direct_decoder_default_path()
                .is_some_and(|dp| dp == path)
            {
                if let Some(dec) = self.load_direct_decoder() {
                    return Ok(Some(DirectDecoderHandle::Borrowed(dec)));
                }
            }
            return Ok(match self.sequence_adapter(path)? {
                SequenceAdapter::Direct(decoder) => Some(DirectDecoderHandle::Shared(decoder)),
                SequenceAdapter::Resampler(_) => None,
            });
        }
        if let Some(dec) = self.load_direct_decoder() {
            if seq_vecs
                .first()
                .is_some_and(|v| v.len() == dec.config().d_in)
            {
                return Ok(Some(DirectDecoderHandle::Borrowed(dec)));
            }
        }
        Ok(None)
    }

    #[allow(clippy::too_many_arguments)]
    fn finalize_zero_shot_synth(
        &self,
        args: &serde_json::Map<String, Value>,
        pool: Vec<(Module, f32)>,
        fallback_mod: Module,
        sig: &FuncSig,
        sig_id: usize,
        memory_pages: Option<u32>,
        link_strategy: &str,
        phase_stop: &str,
        total_evals: usize,
        z_whole: Vec<f32>,
        t0: Instant,
        budget_ms: Option<u64>,
    ) -> Result<(OpOutcome, LatentFeedbackTensors), OpError> {
        let module = Self::select_consensus_typed_winner(
            pool,
            sig,
            memory_pages.is_some(),
            sig_id == 4 || !fallback_mod.func.locals.is_empty(),
        )
        .unwrap_or(fallback_mod);
        let wasm = lower_module(&module).map_err(|e| {
            OpError::new(
                format!("zero-shot Wasm lowering failed: {e:#}"),
                "Try providing explicit `param_types`/`result_type` or I/O examples.",
            )
        })?;
        let policy = WasmPolicy {
            allow_imports: !module.imports.is_empty(),
            allow_memory: module.memory_pages.is_some(),
            allow_tables: false,
        };
        if module.imports.is_empty() {
            CompiledModule::new_with_policy(&wasm, policy, CompileLimits::default()).map_err(
                |e| {
                    OpError::new(
                        format!("zero-shot Wasmtime compile failed: {e:#}"),
                        "Add clarifying `typed_cases` alongside `prompt`.",
                    )
                },
            )?;
        } else {
            let (_tbl, host_reg) = load_link_context_cached(
                args.get("link_table")
                    .and_then(Value::as_str)
                    .map(Path::new),
                true,
                self.load_typed_encoder(),
                self.cached_builtin_table(),
                100_000,
            )
            .map_err(|e| {
                OpError::new(
                    format!("zero-shot host link load failed: {e:#}"),
                    "Check built-in host packs or `link_table`.",
                )
            })?;
            let keys: Vec<(String, String)> = module
                .imports
                .iter()
                .map(|i| (i.module.clone(), i.name.clone()))
                .collect();
            let least_priv = host_reg
                .allow_only(&keys)
                .map_err(|e| OpError::new(e.to_string(), "Host capability missing."))?;
            CompiledModule::new_with_host(&wasm, policy, CompileLimits::default(), &least_priv)
                .map_err(|e| {
                    OpError::new(
                        format!("zero-shot Wasmtime host compile failed: {e:#}"),
                        "Check imported host signatures.",
                    )
                })?;
        }

        if let Some(vcir_out) = args.get("output_vcir").and_then(Value::as_str) {
            let txt = serde_json::to_string_pretty(&module)
                .map_err(|e| OpError::new(e.to_string(), "Failed to serialize IR"))?;
            fs::write(vcir_out, format!("{txt}\n")).map_err(|e| {
                OpError::new(
                    format!("write `{vcir_out}` failed: {e}"),
                    "Check output directory permissions.",
                )
            })?;
        }
        if let Some(wasm_out) = args.get("output_wasm").and_then(Value::as_str) {
            fs::write(wasm_out, &wasm).map_err(|e| {
                OpError::new(
                    format!("write `{wasm_out}` failed: {e}"),
                    "Check output directory permissions.",
                )
            })?;
        }

        let decompiled = match parse_opt_lang(args.get("decompile").and_then(Value::as_str))? {
            Some(lang) => decompile_module(&module, lang).ok(),
            None => None,
        };
        let receipt_digest = write_verification_receipt(
            args.get("receipt_out").and_then(Value::as_str),
            &wasm,
            &module,
            None,
            None,
            None,
            0,
            0,
            100_000,
            args.get("signing_key_file").and_then(Value::as_str),
        )?;
        let compact = args
            .get("compact")
            .and_then(Value::as_bool)
            .unwrap_or(false);
        let ir_bytes = serde_json::to_vec(&module).map_err(ir_err)?;
        let ir_sha256 = sha256_hex(&ir_bytes);
        let module_val = if compact {
            Value::Null
        } else {
            serde_json::to_value(&module).map_err(ir_err)?
        };
        let z_best: Vec<f64> = z_whole
            .iter()
            .map(|&v| (f64::from(v) * 1e6).round() / 1e6)
            .collect();
        let z_norm = (z_whole
            .iter()
            .map(|&v| f64::from(v) * f64::from(v))
            .sum::<f64>()
            .sqrt()
            * 1e6)
            .round()
            / 1e6;

        let mut summary = format!(
            "synth(zero-shot): ok=true wasm={}B link={link_strategy} sig_id={sig_id}",
            wasm.len()
        );
        if let Some(code) = &decompiled {
            summary.push('\n');
            summary.push_str(code);
        }

        let meter = build_meter_json(
            budget_ms,
            t0.elapsed().as_secs_f64() * 1000.0,
            phase_stop,
            total_evals,
            false,
        );
        let feedback = LatentFeedbackTensors {
            z_prior: z_whole,
            z_spec: Vec::new(),
            z_obs: Vec::new(),
        };
        Ok((
            OpOutcome {
                summary,
                structured: json!({
                    "ok": true,
                    "solved_cases": false,
                    "link_strategy": link_strategy,
                    "formal_equivalent": Value::Null,
                    "solver": Value::Null,
                    "cegis_rounds": 0,
                    "counterexamples": [],
                    "evaluations": total_evals,
                    "cases_passed": 0,
                    "cases_total": 0,
                    "wasm_bytes": wasm.len(),
                    "receipt_digest": receipt_digest,
                    "ir_sha256": ir_sha256,
                    "decompiled": decompiled,
                    "z_init_norm": z_norm,
                    "z_best": z_best,
                    "z_delta_l2": 0.0,
                    "meter": meter,
                    "module": module_val,
                }),
            },
            feedback,
        ))
    }
}

struct ParsedDirectSpec {
    explicit_params: Option<Vec<ValType>>,
    explicit_result: Option<ValType>,
    explicit_locals: Option<Vec<ValType>>,
    explicit_mem_pages: Option<u32>,
    helpers: Vec<Func>,
    imports: Vec<ImportDecl>,
}

struct ResolvedDirectCfg {
    sig: FuncSig,
    sig_id: usize,
    locals: Vec<ValType>,
    memory_pages: Option<u32>,
    typed_cfg: TypedValConfig,
}

fn parse_direct_spec_args(
    args: &serde_json::Map<String, Value>,
) -> Result<ParsedDirectSpec, OpError> {
    let explicit_params = parse_val_types_opt(args.get("param_types"))?;
    let explicit_result = match args.get("result_type").and_then(Value::as_str) {
        Some(s) => Some(parse_val_type_str(s)?),
        None => None,
    };
    let explicit_locals = parse_val_types_opt(args.get("locals"))?;
    let explicit_mem_pages = args
        .get("memory_pages")
        .and_then(Value::as_u64)
        .map(|n| (n as u32).clamp(1, 4));
    let helpers: Vec<Func> = match args.get("helpers") {
        Some(v) => serde_json::from_value(v.clone()).map_err(|e| {
            OpError::new(
                format!("invalid `helpers` array: {e}"),
                "Pass `helpers` as an array of `{sig, locals, body}` objects.",
            )
        })?,
        None => Vec::new(),
    };
    let imports: Vec<ImportDecl> = match args.get("imports") {
        Some(v) => serde_json::from_value(v.clone()).map_err(|e| {
            OpError::new(
                format!("invalid `imports` array: {e}"),
                "Pass `imports` as an array of `{module, name, sig}` objects.",
            )
        })?,
        None => Vec::new(),
    };
    Ok(ParsedDirectSpec {
        explicit_params,
        explicit_result,
        explicit_locals,
        explicit_mem_pages,
        helpers,
        imports,
    })
}

fn build_resolved_direct_cfg(
    spec: &ParsedDirectSpec,
    pred_sig_id: usize,
    max_tokens: usize,
) -> ResolvedDirectCfg {
    let (def_params, def_res, def_locs, def_mem) = default_sig_layout(pred_sig_id);
    let param_types = spec.explicit_params.clone().unwrap_or(def_params);
    let result_type = spec.explicit_result.unwrap_or(def_res);
    let locals = spec.explicit_locals.clone().unwrap_or(def_locs);
    let memory_pages = spec.explicit_mem_pages.or(def_mem);
    let sig = FuncSig {
        params: param_types.clone(),
        results: vec![result_type],
    };
    let sig_id = typed_sig_id(&sig, memory_pages.is_some(), !locals.is_empty());
    let typed_cfg = TypedValConfig {
        params: param_types,
        result: result_type,
        locals: locals.clone(),
        memory_pages,
        imports: spec.imports.clone(),
        helpers: spec.helpers.iter().map(|h| h.sig.clone()).collect(),
        max_tokens,
        max_control_depth: 6,
        allow_arena: false,
        i32_lits: vec![],
        i64_lits: vec![],
    };
    ResolvedDirectCfg {
        sig,
        sig_id,
        locals,
        memory_pages,
        typed_cfg,
    }
}

impl ManifoldEngine {
    /// Sample raw candidate trajectories (without deduplication) for online GRPO / ReST-EM.
    pub(crate) fn op_rollout_with_raw_hidden_states(
        &self,
        args: &serde_json::Map<String, Value>,
        raw_hidden_states: Option<&[Vec<f32>]>,
    ) -> Result<Value, OpError> {
        let seq_vecs =
            extract_hidden_states_sequence(args, raw_hidden_states)?.ok_or_else(|| {
                OpError::new(
                    "missing hidden states for `rollout`",
                    "Stream raw binary `hidden_states` or pass `hidden_states_f16_b64`.",
                )
            })?;
        let direct_handle = self
            .resolve_direct_decoder_for_seq(args, &seq_vecs)?
            .ok_or_else(|| {
                OpError::new(
                    "direct latent decoder not available for `rollout`",
                    "Pass `adapter_weights` pointing to a `direct_latent_decoder_v1` checkpoint matching `d_in`.",
                )
            })?;
        let direct_dec = direct_handle.as_decoder();
        let spec = parse_direct_spec_args(args)?;
        let n_particles = args
            .get("n_particles")
            .and_then(Value::as_u64)
            .unwrap_or(7)
            .min(31) as usize;
        let temperature = args
            .get("temperature")
            .and_then(Value::as_f64)
            .unwrap_or(0.65)
            .clamp(0.05, 2.0) as f32;
        let seed = args.get("seed").and_then(Value::as_u64).unwrap_or(0);
        let include_masks = args
            .get("include_masks")
            .and_then(Value::as_bool)
            .unwrap_or(false);

        let encoded_mem = direct_dec.encode_sequence(&seq_vecs).map_err(|e| {
            OpError::new(
                format!("direct latent decoder encoding failed: {e:#}"),
                "Ensure every `hidden_states[t]` vector matches the direct decoder `d_in`.",
            )
        })?;
        let cfg =
            build_resolved_direct_cfg(&spec, encoded_mem.sig_id(), direct_dec.config().max_seq_len);
        let (cands, _) = direct_dec
            .decode_candidates_with_masks_from_encoded(
                &encoded_mem,
                Some(cfg.sig_id),
                cfg.typed_cfg,
                "run",
                n_particles,
                temperature,
                seed,
                include_masks,
            )
            .map_err(|e| {
                OpError::new(
                    format!("direct rollout decode failed: {e:#}"),
                    "Check `param_types`, `result_type`, and `adapter_weights`.",
                )
            })?;

        let mut out_cands = Vec::with_capacity(cands.len());
        for (toks, mut cand_m, avg_logp, masks_u32) in cands {
            if !spec.helpers.is_empty() {
                cand_m.helpers.clone_from(&spec.helpers);
            }
            if !spec.imports.is_empty() {
                cand_m.imports.clone_from(&spec.imports);
            }
            let module_val = serde_json::to_value(&cand_m).map_err(ir_err)?;
            let mut item = json!({
                "tokens": toks,
                "avg_logp": avg_logp,
                "module": module_val,
            });
            if include_masks {
                if let Some(obj) = item.as_object_mut() {
                    obj.insert(
                        "masks_u32".into(),
                        serde_json::to_value(&masks_u32).map_err(ir_err)?,
                    );
                }
            }
            out_cands.push(item);
        }
        Ok(json!({
            "sig_id": cfg.sig_id,
            "candidates": out_cands,
        }))
    }

    #[allow(clippy::too_many_arguments)]
    fn try_op_synth_direct_decoder(
        &self,
        args: &serde_json::Map<String, Value>,
        raw_hidden_states: Option<&[Vec<f32>]>,
        prompt_ints: &[i64],
        prompt_floats: &[f32],
        t0: Instant,
        budget_ms: Option<u64>,
    ) -> Result<Option<(OpOutcome, LatentFeedbackTensors)>, OpError> {
        let Some(seq_vecs) = extract_hidden_states_sequence(args, raw_hidden_states)? else {
            return Ok(None);
        };
        let Some(direct_handle) = self.resolve_direct_decoder_for_seq(args, &seq_vecs)? else {
            return Ok(None);
        };
        let direct_dec = direct_handle.as_decoder();
        let spec = parse_direct_spec_args(args)?;
        let is_compositional = !spec.helpers.is_empty() || !spec.imports.is_empty();
        let eff = resolve_effort_params(args, 0.15)?;
        let encoded_mem = direct_dec.encode_sequence(&seq_vecs).map_err(|e| {
            OpError::new(
                format!("direct latent decoder encoding failed: {e:#}"),
                "Ensure every `hidden_states[t]` vector matches the direct decoder `d_in`.",
            )
        })?;
        let cfg =
            build_resolved_direct_cfg(&spec, encoded_mem.sig_id(), direct_dec.config().max_seq_len);
        let export_name = "run";
        let n_particles = if eff.wss_scale > 0.0 { 10 } else { 0 };
        let (cands, _) = direct_dec
            .decode_candidates_from_encoded(
                &encoded_mem,
                Some(cfg.sig_id),
                cfg.typed_cfg,
                export_name,
                n_particles,
                0.35,
                0,
            )
            .map_err(|e| {
                OpError::new(
                    format!("direct zero-shot decode failed: {e:#}"),
                    "Check `param_types`, `result_type`, and `adapter_weights`.",
                )
            })?;
        if cands.is_empty() {
            return Err(OpError::new(
                "direct zero-shot decode produced no valid candidates",
                "Check `param_types`, `result_type`, and `adapter_weights`.",
            ));
        }

        let mut seen_toks: HashSet<Vec<usize>> = HashSet::new();
        let mut pool: Vec<(Module, f32)> = Vec::with_capacity(cands.len());
        let mut fallback_mod: Option<Module> = None;
        let mut total_evals = 0usize;
        for (idx, (toks, mut cand_m, avg_logp)) in cands.into_iter().enumerate() {
            if !seen_toks.insert(toks) {
                continue;
            }
            if !spec.helpers.is_empty() {
                cand_m.helpers.clone_from(&spec.helpers);
            }
            if !spec.imports.is_empty() {
                cand_m.imports.clone_from(&spec.imports);
            }
            total_evals += 1;
            if cfg.memory_pages.is_none() && cfg.locals.is_empty() && !is_compositional {
                if let Ok(rep) = canonicalize_module(&cand_m, EGraphConfig::default()) {
                    cand_m = rep.module;
                }
            }
            if fallback_mod.is_none() {
                fallback_mod = Some(cand_m.clone());
            }
            let bonus = literal_match_bonus(&cand_m, prompt_ints, prompt_floats);
            let greedy_tie = if idx == 0 { 0.25 } else { 0.0 };
            let grounded = if idx == 0 {
                ground_prompt_literal_candidates(&cand_m, prompt_ints)
            } else {
                None
            };
            pool.push((cand_m, avg_logp + greedy_tie + bonus));
            if let Some(alt) = grounded {
                total_evals += 1;
                pool.push((alt, avg_logp + 0.35));
            }
        }
        let Some(fallback) = fallback_mod else {
            return Err(OpError::new(
                "direct zero-shot decode produced empty pool",
                "Check `param_types`, `result_type`, and `adapter_weights`.",
            ));
        };
        let phase_stop = if budget_exhausted_now(&t0, budget_ms) {
            "budget_exhausted"
        } else {
            "direct_latent_zero_shot"
        };
        let out = self.finalize_zero_shot_synth(
            args,
            pool,
            fallback,
            &cfg.sig,
            cfg.sig_id,
            cfg.memory_pages,
            "direct_latent_zero_shot",
            phase_stop,
            total_evals,
            Vec::new(),
            t0,
            budget_ms,
        )?;
        Ok(Some(out))
    }

    pub(super) fn op_synth_latent_zero_shot(
        &self,
        args: &serde_json::Map<String, Value>,
        raw_hidden_states: Option<&[Vec<f32>]>,
    ) -> Result<(OpOutcome, LatentFeedbackTensors), OpError> {
        let t0 = Instant::now();
        let budget_ms = parse_budget_ms(args)?;
        let (prompt_ints, prompt_floats) = args
            .get("prompt")
            .and_then(Value::as_str)
            .map(extract_prompt_literals)
            .unwrap_or_default();
        if let Some(direct_out) = self.try_op_synth_direct_decoder(
            args,
            raw_hidden_states,
            &prompt_ints,
            &prompt_floats,
            t0,
            budget_ms,
        )? {
            return Ok(direct_out);
        }
        let Some((proj, link_strategy)) =
            self.resolve_latent_prior_with_raw(args, raw_hidden_states)?
        else {
            return Err(OpError::new(
                "missing synthesis specification",
                "Provide `io`/`cases`/`typed_cases`, or `prompt`/`hidden_state` for zero-shot latent synthesis.",
            ));
        };
        let explicit_params = parse_val_types_opt(args.get("param_types"))?;
        let explicit_result = match args.get("result_type").and_then(Value::as_str) {
            Some(s) => Some(parse_val_type_str(s)?),
            None => None,
        };
        let explicit_locals = parse_val_types_opt(args.get("locals"))?;
        let explicit_mem_pages = args
            .get("memory_pages")
            .and_then(Value::as_u64)
            .map(|n| (n as u32).clamp(1, 4));
        let parsed_helpers: Vec<Func> = match args.get("helpers") {
            Some(v) => serde_json::from_value(v.clone()).map_err(|e| {
                OpError::new(
                    format!("invalid `helpers` array: {e}"),
                    "Pass `helpers` as an array of `{sig, locals, body}` objects.",
                )
            })?,
            None => Vec::new(),
        };
        let parsed_imports: Vec<ImportDecl> = match args.get("imports") {
            Some(v) => serde_json::from_value(v.clone()).map_err(|e| {
                OpError::new(
                    format!("invalid `imports` array: {e}"),
                    "Pass `imports` as an array of `{module, name, sig}` objects.",
                )
            })?,
            None => Vec::new(),
        };
        let is_compositional = !parsed_helpers.is_empty() || !parsed_imports.is_empty();
        let typed_dec = self.load_typed_decoder_for(is_compositional)?;
        let eff = resolve_effort_params(args, 0.15)?;
        let wss_s = eff.wss_scale;

        let (def_params, def_res, def_locs, def_mem) = default_sig_layout(proj.predicted_sig_id);
        let param_types = explicit_params.unwrap_or(def_params);
        let result_type = explicit_result.unwrap_or(def_res);
        let locals = explicit_locals.unwrap_or(def_locs);
        let memory_pages = explicit_mem_pages.or(def_mem);

        let sig = FuncSig {
            params: param_types.clone(),
            results: vec![result_type],
        };
        let sig_id = typed_sig_id(&sig, memory_pages.is_some(), !locals.is_empty());
        let typed_cfg = TypedValConfig {
            params: param_types,
            result: result_type,
            locals: locals.clone(),
            memory_pages,
            imports: parsed_imports.clone(),
            helpers: parsed_helpers.iter().map(|h| h.sig.clone()).collect(),
            max_tokens: typed_dec.config().max_seq_len,
            max_control_depth: 2,
            allow_arena: false,
            i32_lits: vec![],
            i64_lits: vec![],
        };
        let part_refs: Vec<&[f32]> = proj.parts.iter().map(Vec::as_slice).collect();
        let export_name = "run";
        let (greedy_toks, mut greedy_mod, greedy_logp) = typed_dec
            .decode_typed_module_with_parts(
                &proj.z_whole,
                &part_refs,
                sig_id,
                typed_cfg.clone(),
                export_name,
            )
            .map_err(|e| {
                OpError::new(
                    format!("zero-shot latent decode failed: {e:#}"),
                    "Check `param_types`, `result_type`, and `adapter_weights`.",
                )
            })?;
        if !parsed_helpers.is_empty() {
            greedy_mod.helpers.clone_from(&parsed_helpers);
        }
        if !parsed_imports.is_empty() {
            greedy_mod.imports.clone_from(&parsed_imports);
        }
        if memory_pages.is_none() && locals.is_empty() && !is_compositional {
            if let Ok(rep) = canonicalize_module(&greedy_mod, EGraphConfig::default()) {
                greedy_mod = rep.module;
            }
        }
        let mut seen_toks: HashSet<Vec<usize>> = HashSet::new();
        seen_toks.insert(greedy_toks);
        let mut total_evals = 1usize;
        let greedy_bonus = literal_match_bonus(&greedy_mod, &prompt_ints, &prompt_floats);
        let mut pool = vec![(greedy_mod.clone(), greedy_logp + 0.25 + greedy_bonus)];
        let run_wss = wss_s > 0.0
            && !(greedy_logp >= -0.25 && prompt_ints.is_empty() && prompt_floats.is_empty());
        let mut hit_budget = budget_exhausted_now(&t0, budget_ms);
        if run_wss && !hit_budget {
            if let Ok(wss_samples) = typed_dec.decode_typed_module_wss_with_parts_scored(
                &proj.z_whole,
                &part_refs,
                sig_id,
                typed_cfg.clone(),
                export_name,
                8,
                wss_s,
                0.0,
                0,
            ) {
                for (toks, mut cand_m, avg_logp) in wss_samples {
                    if !seen_toks.insert(toks) {
                        continue;
                    }
                    if !parsed_helpers.is_empty() {
                        cand_m.helpers.clone_from(&parsed_helpers);
                    }
                    if !parsed_imports.is_empty() {
                        cand_m.imports.clone_from(&parsed_imports);
                    }
                    total_evals += 1;
                    if memory_pages.is_none() && locals.is_empty() && !is_compositional {
                        if let Ok(rep) = canonicalize_module(&cand_m, EGraphConfig::default()) {
                            cand_m = rep.module;
                        }
                    }
                    let bonus = literal_match_bonus(&cand_m, &prompt_ints, &prompt_floats);
                    pool.push((cand_m, avg_logp + bonus));
                }
            }
        }
        hit_budget = hit_budget || budget_exhausted_now(&t0, budget_ms);
        let n_gumbel = if run_wss { 4 } else { 8 };
        if !hit_budget {
            if let Ok(samples) = typed_dec.decode_typed_module_candidates_with_parts_scored(
                &proj.z_whole,
                &part_refs,
                sig_id,
                typed_cfg,
                export_name,
                n_gumbel,
                0,
            ) {
                for (toks, mut cand_m, avg_logp) in samples {
                    if !seen_toks.insert(toks) {
                        continue;
                    }
                    if !parsed_helpers.is_empty() {
                        cand_m.helpers.clone_from(&parsed_helpers);
                    }
                    if !parsed_imports.is_empty() {
                        cand_m.imports.clone_from(&parsed_imports);
                    }
                    total_evals += 1;
                    if memory_pages.is_none() && locals.is_empty() && !is_compositional {
                        if let Ok(rep) = canonicalize_module(&cand_m, EGraphConfig::default()) {
                            cand_m = rep.module;
                        }
                    }
                    let bonus = literal_match_bonus(&cand_m, &prompt_ints, &prompt_floats);
                    pool.push((cand_m, avg_logp + bonus));
                }
            }
        } else if wss_s > 0.0 {
            hit_budget = true;
        }
        let phase_stop = if hit_budget {
            "budget_exhausted"
        } else {
            link_strategy
        };
        self.finalize_zero_shot_synth(
            args,
            pool,
            greedy_mod,
            &sig,
            sig_id,
            memory_pages,
            link_strategy,
            phase_stop,
            total_evals,
            proj.z_whole,
            t0,
            budget_ms,
        )
    }

    #[allow(clippy::too_many_arguments)]
    pub(super) fn select_nl_disambiguated_winner(
        passing_pool: Vec<(Module, f32, bool)>,
        z_nl: &[f32],
        typed_enc: Option<&TypedSpecEncoder>,
        sig: &FuncSig,
        sig_id: usize,
        has_memory: bool,
        has_locals: bool,
    ) -> Option<Module> {
        if passing_pool.len() <= 1 {
            return passing_pool.into_iter().next().map(|(m, _, _)| m);
        }
        let (probes, init_mem) = Self::consensus_probe_inputs(sig, has_memory, has_locals);
        let mut clusters: Vec<DisambigCluster> = Vec::new();
        for (m, avg_logp, from_nl) in passing_pool {
            let mut sig_bits = Vec::with_capacity(probes.len() + usize::from(has_memory));
            let mut io_cases = Vec::with_capacity(probes.len());
            let mut trapped = false;
            let mut last_mem: Vec<u8> = Vec::new();
            for p_args in &probes {
                if let Some((out, mem_after)) = eval_concrete_module(&m, p_args, &init_mem) {
                    sig_bits.push(Self::concrete_val_bits(out));
                    if has_memory {
                        last_mem = mem_after;
                    }
                    if let (Some(targs), Some(tout)) = (
                        p_args
                            .iter()
                            .copied()
                            .map(concrete_to_typed_scalar)
                            .collect::<Option<Vec<_>>>(),
                        concrete_to_typed_scalar(out),
                    ) {
                        io_cases.push(
                            TypedIoCase {
                                args: targs,
                                expect: tout,
                                has_memory,
                                mem_in_nonzero_frac: 0.0,
                                mem_out_delta_frac: 0.0,
                                mem_words: [0; 4],
                            }
                            .with_memory(&init_mem),
                        );
                    }
                } else {
                    trapped = true;
                    break;
                }
            }
            if trapped {
                sig_bits.push(0xDEAD_BEEF_CAFE_0001);
            } else if has_memory {
                let mem_hash = last_mem.iter().take(32).fold(0u64, |acc, &b| {
                    acc.wrapping_mul(131).wrapping_add(u64::from(b))
                });
                sig_bits.push(mem_hash);
            }
            let nodes = instr_tree_node_count(&m.func.body);
            if let Some(cls) = clusters.iter_mut().find(|c| c.sig_bits == sig_bits) {
                cls.from_nl |= from_nl;
                if avg_logp > cls.best_logp {
                    cls.best_logp = avg_logp;
                }
                if nodes < cls.best_nodes {
                    cls.best_nodes = nodes;
                    cls.best_mod = m;
                }
            } else {
                clusters.push(DisambigCluster {
                    sig_bits,
                    from_nl,
                    best_logp: avg_logp,
                    best_nodes: nodes,
                    best_mod: m,
                    io_cases,
                });
            }
        }

        let z_nl_norm = z_nl
            .iter()
            .map(|&v| f64::from(v) * f64::from(v))
            .sum::<f64>()
            .sqrt()
            .max(1e-6);

        clusters
            .into_iter()
            .max_by(|a, b| {
                let cos_for = |io_c: &[TypedIoCase]| -> f64 {
                    let Some(enc) = typed_enc else {
                        return 0.0;
                    };
                    if io_c.is_empty() {
                        return 0.0;
                    }
                    let Ok(enc_res) = enc
                        .encode_typed_cases_with_parts(sig, sig_id, io_c, has_memory, has_locals)
                    else {
                        return 0.0;
                    };
                    let dot: f64 = enc_res
                        .z_whole
                        .iter()
                        .zip(z_nl.iter())
                        .map(|(&x, &y)| f64::from(x) * f64::from(y))
                        .sum();
                    let z_norm = enc_res
                        .z_whole
                        .iter()
                        .map(|&v| f64::from(v) * f64::from(v))
                        .sum::<f64>()
                        .sqrt()
                        .max(1e-6);
                    dot / (z_norm * z_nl_norm)
                };
                let sa = cos_for(&a.io_cases) + if a.from_nl { 0.08 } else { 0.0 }
                    - 0.035 * (a.best_nodes as f64)
                    + 0.01 * f64::from(a.best_logp);
                let sb = cos_for(&b.io_cases) + if b.from_nl { 0.08 } else { 0.0 }
                    - 0.035 * (b.best_nodes as f64)
                    + 0.01 * f64::from(b.best_logp);
                sa.total_cmp(&sb)
                    .then_with(|| b.best_nodes.cmp(&a.best_nodes))
            })
            .map(|c| c.best_mod)
    }

    pub(super) fn select_consensus_typed_winner(
        passing_pool: Vec<(Module, f32)>,
        sig: &FuncSig,
        has_memory: bool,
        has_loops: bool,
    ) -> Option<Module> {
        if passing_pool.len() <= 1 {
            return passing_pool.into_iter().next().map(|(m, _)| m);
        }
        let (probes, init_mem) = Self::consensus_probe_inputs(sig, has_memory, has_loops);
        // Group identical 8-probe behavioral signatures, accumulating probability mass `sum(exp(logp))`.
        let mut clusters: Vec<(Vec<u64>, f64, f32, usize, Module)> = Vec::new();
        for (m, avg_logp) in passing_pool {
            let mut sig_bits = Vec::with_capacity(probes.len() + usize::from(has_memory));
            let mut trapped = false;
            let mut last_mem: Vec<u8> = Vec::new();
            for p_args in &probes {
                if let Some((out, mem_after)) = eval_concrete_module(&m, p_args, &init_mem) {
                    sig_bits.push(Self::concrete_val_bits(out));
                    if has_memory {
                        last_mem = mem_after;
                    }
                } else {
                    trapped = true;
                    break;
                }
            }
            if trapped {
                sig_bits.push(0xDEAD_BEEF_CAFE_0001);
            } else if has_memory {
                let mem_hash = last_mem.iter().take(64).fold(0u64, |acc, &b| {
                    acc.wrapping_mul(131).wrapping_add(u64::from(b))
                });
                sig_bits.push(mem_hash);
            }
            let nodes = instr_tree_node_count(&m.func.body);
            // Gentle bounded parsimony penalty on loop/memory programs so multi-loop solutions
            // are not crushed relative to degenerate 2-node shortcuts, while keeping scalar MDL.
            let parsimony = if has_memory || has_loops {
                (0.005 * f64::from(u32::try_from(nodes).unwrap_or(u32::MAX))).min(0.25)
            } else {
                0.08 * f64::from(u32::try_from(nodes).unwrap_or(u32::MAX))
            };
            let trap_pen = if trapped { 6.0 } else { 0.0 };
            let weight = (f64::from(avg_logp.clamp(-20.0, 4.0)) - parsimony - trap_pen).exp();
            if let Some((_, w_sum, best_lp, best_nodes, best_m)) =
                clusters.iter_mut().find(|(k, _, _, _, _)| *k == sig_bits)
            {
                *w_sum += weight;
                if avg_logp > *best_lp {
                    *best_lp = avg_logp;
                }
                if nodes < *best_nodes {
                    *best_nodes = nodes;
                    *best_m = m;
                }
            } else {
                clusters.push((sig_bits, weight, avg_logp, nodes, m));
            }
        }
        clusters
            .into_iter()
            .max_by(|a, b| {
                a.1.total_cmp(&b.1)
                    .then_with(|| a.2.total_cmp(&b.2))
                    .then_with(|| b.3.cmp(&a.3))
            })
            .map(|(_, _, _, _, m)| m)
    }
}

pub(super) enum DirectDecoderHandle<'a> {
    Borrowed(&'a DirectLatentWasmDecoder),
    Shared(std::sync::Arc<DirectLatentWasmDecoder>),
}

impl DirectDecoderHandle<'_> {
    pub(super) fn as_decoder(&self) -> &DirectLatentWasmDecoder {
        match self {
            Self::Borrowed(d) => d,
            Self::Shared(d) => d.as_ref(),
        }
    }
}

pub(super) fn extract_hidden_states_sequence(
    args: &serde_json::Map<String, Value>,
    raw_hidden_states: Option<&[Vec<f32>]>,
) -> Result<Option<Vec<Vec<f32>>>, OpError> {
    if let Some(seq) = raw_hidden_states {
        if args.contains_key("hidden_states")
            || args.contains_key("hidden_states_f16_b64")
            || args.contains_key("hidden_states_shape")
            || args.contains_key("hidden_state")
            || args.contains_key("prompt")
        {
            return Err(OpError::new(
                "conflicting binary hidden_states and JSON specification",
                "Omit JSON `hidden_states`/`hidden_states_f16_b64`/`hidden_state`/`prompt` when streaming raw hidden states.",
            ));
        }
        return Ok(Some(seq.to_vec()));
    }
    if args.contains_key("hidden_states_f16_b64") {
        if args.contains_key("hidden_states")
            || args.contains_key("hidden_state")
            || args.contains_key("prompt")
        {
            return Err(OpError::new(
                "conflicting `hidden_states_f16_b64` and `hidden_states`/`hidden_state`/`prompt`",
                "Pass only one of `hidden_states_f16_b64`, `hidden_states`, `hidden_state`, or `prompt`.",
            ));
        }
        return Ok(Some(decode_f16_b64_from_args(args)?));
    }
    if let Some(hss_val) = args.get("hidden_states") {
        if args.contains_key("hidden_state") || args.contains_key("prompt") {
            return Err(OpError::new(
                "conflicting `hidden_states` and `hidden_state`/`prompt`",
                "Pass only one of `hidden_states`, `hidden_state`, or `prompt`.",
            ));
        }
        let rows = hss_val.as_array().ok_or_else(|| {
            OpError::new(
                "`hidden_states` must be a non-empty 2D float array",
                "Pass a T x d_in matrix of LLM residual-stream vectors in `hidden_states`.",
            )
        })?;
        if rows.is_empty() {
            return Err(OpError::new(
                "`hidden_states` must not be empty",
                "Provide at least one hidden-state token vector in `hidden_states`.",
            ));
        }
        let mut seq_vecs = Vec::with_capacity(rows.len());
        for (t, row_val) in rows.iter().enumerate() {
            let arr = row_val.as_array().ok_or_else(|| {
                OpError::new(
                    format!("`hidden_states[{t}]` must be a float array"),
                    "Each entry in `hidden_states` must be a finite numeric vector.",
                )
            })?;
            let mut vec = Vec::with_capacity(arr.len());
            for (i, item) in arr.iter().enumerate() {
                let f = item.as_f64().ok_or_else(|| {
                    OpError::new(
                        format!("`hidden_states[{t}][{i}]` must be numeric"),
                        "Pass finite floating-point numbers in `hidden_states`.",
                    )
                })? as f32;
                if !f.is_finite() {
                    return Err(OpError::new(
                        format!("`hidden_states[{t}][{i}]` is non-finite"),
                        "Pass finite floating-point numbers in `hidden_states`.",
                    ));
                }
                vec.push(f);
            }
            seq_vecs.push(vec);
        }
        return Ok(Some(seq_vecs));
    }
    Ok(None)
}

fn default_sig_layout(
    predicted_sig_id: usize,
) -> (Vec<ValType>, ValType, Vec<ValType>, Option<u32>) {
    match predicted_sig_id {
        1 => (
            vec![ValType::I64, ValType::I64],
            ValType::I64,
            Vec::new(),
            None,
        ),
        2 => (
            vec![ValType::F32, ValType::F32],
            ValType::F32,
            Vec::new(),
            None,
        ),
        3 => (
            vec![ValType::I32, ValType::I32],
            ValType::I32,
            Vec::new(),
            Some(1),
        ),
        4 => (vec![ValType::I32], ValType::I32, vec![ValType::I32], None),
        _ => (
            vec![ValType::I32, ValType::I32],
            ValType::I32,
            Vec::new(),
            None,
        ),
    }
}

pub(super) fn encode_candidate_behavior(
    cand_mod: &Module,
    cases: &[TypedSynthCase],
    typed_enc: &TypedSpecEncoder,
    sig: &FuncSig,
    sig_id: usize,
    has_memory: bool,
    has_locals: bool,
) -> Option<Vec<f32>> {
    let mut io_cases = Vec::with_capacity(cases.len());
    for c in cases {
        let cargs: Vec<ConcreteVal> = c.args.iter().copied().map(typed_to_concrete).collect();
        let (got, mem_after) = eval_concrete_module(cand_mod, &cargs, &c.init_mem)?;
        let expect = concrete_to_typed_scalar(got)?;
        let nz = if c.init_mem.is_empty() {
            0.0
        } else {
            c.init_mem.iter().filter(|&&b| b != 0).count() as f32 / (c.init_mem.len().max(1) as f32)
        };
        let delta_frac = if has_memory && !c.init_mem.is_empty() {
            let cmp_len = c.init_mem.len().min(mem_after.len());
            let diffs = c.init_mem[..cmp_len]
                .iter()
                .zip(mem_after[..cmp_len].iter())
                .filter(|(a, b)| a != b)
                .count();
            diffs as f32 / (cmp_len.max(1) as f32)
        } else {
            0.0
        };
        io_cases.push(
            TypedIoCase {
                args: c.args.clone(),
                expect,
                has_memory,
                mem_in_nonzero_frac: nz,
                mem_out_delta_frac: delta_frac,
                mem_words: [0; 4],
            }
            .with_memory(&c.init_mem),
        );
    }
    typed_enc
        .encode_typed_cases_with_parts(sig, sig_id, &io_cases, has_memory, has_locals)
        .ok()
        .map(|e| e.z_whole)
}

pub(super) fn extract_prompt_literals(prompt: &str) -> (Vec<i64>, Vec<f32>) {
    let mut ints = Vec::new();
    let mut floats = Vec::new();
    let mut float_bits = Vec::new();

    let push_int =
        |v: i64, ints: &mut Vec<i64>, floats: &mut Vec<f32>, float_bits: &mut Vec<u32>| {
            if !ints.contains(&v) {
                ints.push(v);
            }
            if v.abs() <= 1_000_000 {
                let fv = v as f32;
                let b = fv.to_bits();
                if !float_bits.contains(&b) {
                    float_bits.push(b);
                    floats.push(fv);
                }
            }
        };

    for raw in prompt.split(|c: char| {
        c.is_whitespace()
            || matches!(
                c,
                ',' | ';'
                    | '('
                    | ')'
                    | '['
                    | ']'
                    | '{'
                    | '}'
                    | ':'
                    | '='
                    | '+'
                    | '/'
                    | '*'
                    | '<'
                    | '>'
                    | '!'
                    | '?'
                    | '"'
                    | '\''
            )
    }) {
        let tok = raw
            .trim_start_matches(['(', '[', '{', '"', '\''])
            .trim_end_matches(['.', ',', ';', ':', '!', '?', ')', ']', '}', '"', '\'']);
        if tok.is_empty() {
            continue;
        }
        if let Some(hex_body) = tok.strip_prefix("0x").or_else(|| tok.strip_prefix("0X")) {
            if let Ok(u) = u64::from_str_radix(hex_body, 16) {
                if let Ok(s64) = i64::try_from(u) {
                    push_int(s64, &mut ints, &mut floats, &mut float_bits);
                }
                if let Ok(u32v) = u32::try_from(u) {
                    push_int(
                        i64::from(u32v as i32),
                        &mut ints,
                        &mut floats,
                        &mut float_bits,
                    );
                }
            }
            continue;
        }
        if let Some(neg_hex) = tok.strip_prefix("-0x").or_else(|| tok.strip_prefix("-0X")) {
            if let Ok(u) = i64::from_str_radix(neg_hex, 16) {
                push_int(-u, &mut ints, &mut floats, &mut float_bits);
            }
            continue;
        }
        if tok.contains('.') || tok.contains('e') || tok.contains('E') {
            if let Ok(fv) = tok.parse::<f32>() {
                if fv.is_finite() {
                    let b = fv.to_bits();
                    if !float_bits.contains(&b) {
                        float_bits.push(b);
                        floats.push(fv);
                    }
                }
            }
            continue;
        }
        if let Ok(iv) = tok.parse::<i64>() {
            push_int(iv, &mut ints, &mut floats, &mut float_bits);
        }
    }
    (ints, floats)
}

fn collect_body_literals(body: &[vc_ir::Instr], ints: &mut Vec<i64>, float_bits: &mut Vec<u32>) {
    for ins in body {
        match ins {
            vc_ir::Instr::I32Const { value } => {
                let v = i64::from(*value);
                if !ints.contains(&v) {
                    ints.push(v);
                }
            }
            vc_ir::Instr::I64Const { value } => {
                if !ints.contains(value) {
                    ints.push(*value);
                }
            }
            vc_ir::Instr::F32Const { value } => {
                if value.is_finite() {
                    let b = value.to_bits();
                    if !float_bits.contains(&b) {
                        float_bits.push(b);
                    }
                }
            }
            vc_ir::Instr::Block { body, .. } | vc_ir::Instr::Loop { body, .. } => {
                collect_body_literals(body, ints, float_bits);
            }
            vc_ir::Instr::IfElse {
                then_body,
                else_body,
                ..
            } => {
                collect_body_literals(then_body, ints, float_bits);
                collect_body_literals(else_body, ints, float_bits);
            }
            _ => {}
        }
    }
}

pub(super) fn literal_match_bonus(
    module: &Module,
    prompt_ints: &[i64],
    prompt_floats: &[f32],
) -> f32 {
    let mut mod_ints = Vec::new();
    let mut mod_float_bits = Vec::new();
    collect_body_literals(&module.func.body, &mut mod_ints, &mut mod_float_bits);

    let mut score = 0.0f32;
    for v in mod_ints {
        if prompt_ints.contains(&v) {
            score += if v == 0 || v == 1 { 0.05 } else { 0.45 };
        } else if v != 0 && v != 1 {
            score -= 0.15;
        }
    }
    for b in mod_float_bits {
        let fv = f32::from_bits(b);
        let is_triv = (fv - 0.0).abs() < 1e-6 || (fv - 1.0).abs() < 1e-6;
        if prompt_floats.iter().any(|&pf| (fv - pf).abs() <= 1e-4) {
            score += if is_triv { 0.05 } else { 0.45 };
        } else if !is_triv {
            score -= 0.15;
        }
    }
    score.clamp(-0.6, 1.5)
}

fn is_non_vocab_prompt_int(v: i64) -> bool {
    !(-1..=8).contains(&v) && !matches!(v, 16 | 32 | 64 | 128 | 255)
}

/// Replace a single mismatched `I32Const`/`I64Const` in a direct candidate with a single
/// unambiguous non-vocabulary integer literal extracted from the prompt (e.g. `42`).
pub(super) fn ground_prompt_literal_candidates(
    module: &Module,
    prompt_ints: &[i64],
) -> Option<Module> {
    let custom: Vec<i64> = prompt_ints
        .iter()
        .copied()
        .filter(|&v| is_non_vocab_prompt_int(v))
        .collect();
    if custom.len() != 1 {
        return None;
    }
    let target = custom[0];
    let mut const_slots = 0usize;
    let mut mismatch_slots = 0usize;
    for ins in &module.func.body {
        match ins {
            Instr::I32Const { value } => {
                const_slots += 1;
                if i64::from(*value) != target && !prompt_ints.contains(&i64::from(*value)) {
                    mismatch_slots += 1;
                }
            }
            Instr::I64Const { value } => {
                const_slots += 1;
                if *value != target && !prompt_ints.contains(value) {
                    mismatch_slots += 1;
                }
            }
            _ => {}
        }
    }
    if const_slots != 1 || mismatch_slots != 1 {
        return None;
    }

    let mut alt = module.clone();
    let mut replaced = false;
    for ins in &mut alt.func.body {
        match ins {
            Instr::I32Const { value } if i64::from(*value) != target => {
                let narrowed = i32::try_from(target).ok()?;
                *value = narrowed;
                replaced = true;
            }
            Instr::I64Const { value } if *value != target => {
                *value = target;
                replaced = true;
            }
            _ => {}
        }
    }
    if !replaced || validate_module(&alt).is_err() {
        return None;
    }
    Some(alt)
}
