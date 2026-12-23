//! Pure-Rust typed WebAssembly neural Transformer decoder (`typed_program_transformer_v1`)
//! paired with [`vc_ir::typed_mask::TypedStackMaskState`] for 100%-valid typed
//! (`i32` / `i64` / `f32` / structured control-flow / linear memory) Program IR generation.

use std::path::Path;

use anyhow::{bail, ensure, Context, Result};
use vc_ir::typed_mask::{TypedStackMaskState, TypedValConfig};
use vc_ir::Module;

use crate::decoder::EMBEDDING_DIM;
use crate::prng::SplitMix64;
use crate::safetensors::SafeTensors;
use crate::transformer::{
    transformer_step_logits_with_norms_into, FlatKvCache, LayerNorm, Linear, StepScratch,
    TransformerBlock, TransformerNormOverrides,
};

const EXPECTED_ARCH_V1: &str = "typed_program_transformer_v1";
const EXPECTED_ARCH_CAFT_V2: &str = "typed_program_transformer_caft_v2";

pub const TYPED_PAD_ID: usize = 0;
pub const TYPED_BOS_ID: usize = 1;
pub const TYPED_VOCAB_SIZE_V2: usize = 85;
pub const TYPED_VOCAB_SIZE_V3: usize = 93;
pub const TYPED_VOCAB_SIZE_V4: usize = 97;
pub const TYPED_VOCAB_SIZE_V5: usize = 105;
pub const TYPED_VOCAB_SIZE_V6: usize = 120;
pub const TYPED_VOCAB_SIZE_V7: usize = 127;
pub const TYPED_VOCAB_SIZE_V8: usize = 160;
pub const TYPED_VOCAB_SIZE: usize = 172;

/// Canonical fixed typed-Wasm vocabulary aligned 1:1 with `mlx/typed_inference.py`.
pub const TYPED_VOCAB_NAMES: [&str; TYPED_VOCAB_SIZE] = [
    "<pad>",
    "<bos>",
    "return",
    "end",
    "else",
    "block_void",
    "block_i32",
    "block_i64",
    "block_f32",
    "loop_void",
    "if_void",
    "if_i32",
    "if_i64",
    "if_f32",
    "i32_const_0",
    "i32_const_1",
    "i32_const_2",
    "i32_const_4",
    "i32_const_8",
    "i32_const_16",
    "i32_const_-1",
    "i64_const_0",
    "i64_const_1",
    "f32_const_0",
    "f32_const_1",
    "i32_add",
    "i32_sub",
    "i32_mul",
    "i32_and",
    "i32_or",
    "i32_xor",
    "i32_shl",
    "i32_shr_s",
    "i32_shr_u",
    "i32_eq",
    "i32_eqz",
    "i32_lt_s",
    "i32_lt_u",
    "i32_gt_s",
    "i32_gt_u",
    "i64_add",
    "i64_sub",
    "i64_mul",
    "i64_and",
    "i64_or",
    "i64_xor",
    "i64_eq",
    "i64_lt_s",
    "i64_extend_i32_s",
    "i32_wrap_i64",
    "f32_convert_i32_s",
    "i32_trunc_f32_s",
    "f32_add",
    "f32_sub",
    "f32_mul",
    "f32_div",
    "f32_gt",
    "f32_lt",
    "f32_neg",
    "f32_abs",
    "select",
    "drop",
    "local_get_0",
    "local_set_0",
    "local_get_1",
    "local_set_1",
    "local_get_2",
    "local_set_2",
    "local_get_3",
    "local_set_3",
    "br_if_0",
    "br_if_1",
    "br_if_2",
    "i32_load_0",
    "i32_load_4",
    "i32_load_8",
    "i32_load_12",
    "i32_store_0",
    "i32_store_4",
    "i32_store_8",
    "i32_store_12",
    "f32_load_0",
    "f32_load_4",
    "f32_store_0",
    "f32_store_4",
    "call_import_0",
    "call_import_1",
    "call_import_2",
    "call_import_3",
    "call_local_0",
    "call_local_1",
    "call_local_2",
    "call_local_3",
    "i32_load8_u_0",
    "i32_store8_0",
    "i64_load_0",
    "i64_store_0",
    "local_get_4",
    "local_set_4",
    "local_get_5",
    "local_set_5",
    "i32_rem_u",
    "i32_const_3",
    "i32_const_10",
    "i32_const_255",
    "for_lt_l1",
    "for_lt_l2",
    "for_lt_l3",
    "for_lt_l4",
    "for_le_l3",
    "for_end",
    "load_u8_idx",
    "load_i32_idx",
    "load_i64_idx",
    "zero_l1",
    "zero_l2",
    "acc_add_l1",
    "acc_add_l2",
    "acc_xor_l1",
    "acc_xor_l2",
    "arena_alloc",
    "arena_mark",
    "arena_reset",
    "arena_remaining",
    "store_u8_idx",
    "store_i32_idx",
    "store_i64_idx",
    "i32_div_s",
    "i32_div_u",
    "i32_rem_s",
    "i32_ne",
    "i32_le_s",
    "i32_le_u",
    "i32_ge_s",
    "i32_ge_u",
    "i32_clz",
    "i32_ctz",
    "i32_popcnt",
    "i32_rotl",
    "i32_rotr",
    "i64_div_s",
    "i64_div_u",
    "i64_rem_s",
    "i64_rem_u",
    "i64_shl",
    "i64_shr_s",
    "i64_shr_u",
    "i64_gt_s",
    "f32_sqrt",
    "local_get_6",
    "local_set_6",
    "local_get_7",
    "local_set_7",
    "i32_const_32",
    "i32_const_100",
    "f32_eq",
    "f32_le",
    "f32_ge",
    "i64_extend_i32_u",
    "i64_ne",
    "i32_lit_0",
    "i32_lit_1",
    "i32_lit_2",
    "i32_lit_3",
    "i32_lit_4",
    "i32_lit_5",
    "i32_lit_6",
    "i32_lit_7",
    "i64_lit_0",
    "i64_lit_1",
    "i64_lit_2",
    "i64_lit_3",
];

/// Map a typed token canonical name to its ID in `0..TYPED_VOCAB_SIZE`.
pub fn typed_token_id_by_name(name: &str) -> Option<usize> {
    TYPED_VOCAB_NAMES.iter().position(|&n| n == name)
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct TypedTransformerConfig {
    pub z_dim: usize,
    pub vocab_size: usize,
    pub max_seq_len: usize,
    pub max_part_tokens: usize,
    pub d_model: usize,
    pub n_heads: usize,
    pub n_layers: usize,
    pub d_ff: usize,
    pub max_sigs: usize,
}

impl TypedTransformerConfig {
    fn from_metadata(st: &SafeTensors) -> Result<Self> {
        let meta = st.metadata();
        let arch = meta
            .get("arch")
            .context("safetensors `__metadata__` missing `arch`")?;
        ensure!(
            arch == EXPECTED_ARCH_V1 || arch == EXPECTED_ARCH_CAFT_V2,
            "unsupported safetensors `arch`: expected `{EXPECTED_ARCH_V1}` or `{EXPECTED_ARCH_CAFT_V2}`, got `{arch}`"
        );
        let parse_usize = |key: &str| -> Result<usize> {
            let raw = meta
                .get(key)
                .with_context(|| format!("safetensors `__metadata__` missing `{key}`"))?;
            raw.parse::<usize>()
                .with_context(|| format!("invalid integer in metadata `{key}`: `{raw}`"))
        };
        let max_part_tokens = meta
            .get("max_part_tokens")
            .and_then(|s| s.parse::<usize>().ok())
            .unwrap_or(0);
        let cfg = Self {
            z_dim: parse_usize("z_dim")?,
            vocab_size: parse_usize("vocab_size")?,
            max_seq_len: parse_usize("max_seq_len")?,
            max_part_tokens,
            d_model: parse_usize("d_model")?,
            n_heads: parse_usize("n_heads")?,
            n_layers: parse_usize("n_layers")?,
            d_ff: parse_usize("d_ff")?,
            max_sigs: parse_usize("max_sigs")?,
        };
        ensure!(
            cfg.z_dim == EMBEDDING_DIM,
            "model z_dim ({}) != EMBEDDING_DIM ({EMBEDDING_DIM})",
            cfg.z_dim
        );
        ensure!(
            matches!(
                cfg.vocab_size,
                TYPED_VOCAB_SIZE_V2
                    | TYPED_VOCAB_SIZE_V3
                    | TYPED_VOCAB_SIZE_V4
                    | TYPED_VOCAB_SIZE_V5
                    | TYPED_VOCAB_SIZE_V6
                    | TYPED_VOCAB_SIZE_V7
                    | TYPED_VOCAB_SIZE_V8
                    | TYPED_VOCAB_SIZE
            ),
            "model vocab_size ({}) != expected {TYPED_VOCAB_SIZE_V2}, {TYPED_VOCAB_SIZE_V3}, {TYPED_VOCAB_SIZE_V4}, {TYPED_VOCAB_SIZE_V5}, {TYPED_VOCAB_SIZE_V6}, {TYPED_VOCAB_SIZE_V7}, {TYPED_VOCAB_SIZE_V8}, or {TYPED_VOCAB_SIZE}",
            cfg.vocab_size
        );
        ensure!(
            cfg.d_model > 0 && cfg.n_heads > 0 && cfg.d_model.is_multiple_of(cfg.n_heads),
            "invalid d_model/n_heads ({}/{})",
            cfg.d_model,
            cfg.n_heads
        );
        ensure!(cfg.max_sigs >= 1, "max_sigs must be >= 1");
        Ok(cfg)
    }
}

/// Pure-Rust latent-conditioned typed-Wasm causal Transformer backed by `.safetensors`.
#[derive(Clone, Debug)]
pub struct TypedLatentDecoder {
    pub(crate) cfg: TypedTransformerConfig,
    pub(crate) z_proj: Linear,
    pub(crate) part_proj: Option<Linear>,
    pub(crate) part_ln: Option<LayerNorm>,
    pub(crate) sig_emb: Vec<f32>,
    pub(crate) z_ln: LayerNorm,
    pub(crate) tok_emb: Vec<f32>,
    pub(crate) pos_emb: Vec<f32>,
    pub(crate) blocks: Vec<TransformerBlock>,
    pub(crate) ln_f: LayerNorm,
    pub(crate) lm_head: Linear,
}

pub(crate) fn map_local_by_canon(
    mask_state: &TypedStackMaskState,
) -> [Option<usize>; TYPED_VOCAB_SIZE] {
    let mut local_by_canon = [None; TYPED_VOCAB_SIZE];
    for (local_id, tok) in mask_state.vocab().iter().enumerate() {
        let name = tok.name();
        if let Some(canon_id) = typed_token_id_by_name(&name) {
            local_by_canon[canon_id] = Some(local_id);
        }
    }
    local_by_canon
}

impl TypedLatentDecoder {
    pub fn from_file(path: &Path) -> Result<Self> {
        let st = SafeTensors::from_file(path)?;
        Self::from_safetensors(&st)
    }

    pub fn from_bytes(bytes: &[u8]) -> Result<Self> {
        let st = SafeTensors::from_bytes(bytes)?;
        Self::from_safetensors(&st)
    }

    pub fn from_safetensors(st: &SafeTensors) -> Result<Self> {
        let cfg = TypedTransformerConfig::from_metadata(st)?;
        let d = cfg.d_model;
        let z_proj = Linear::load(st, "z_proj", d, cfg.z_dim)?;
        let (part_proj, part_ln) = if st.contains("part_proj.weight") {
            ensure!(
                cfg.max_part_tokens > 0,
                "part_proj.weight present but `max_part_tokens` metadata is missing or zero"
            );
            (
                Some(Linear::load(st, "part_proj", d, cfg.z_dim)?),
                Some(LayerNorm::load(st, "part_ln", d)?),
            )
        } else {
            (None, None)
        };
        let sig_emb = st.tensor_f32("sig_emb.weight", &[cfg.max_sigs, d])?;
        let z_ln = LayerNorm::load(st, "z_ln", d)?;
        let tok_emb = st.tensor_f32("tok_emb.weight", &[cfg.vocab_size, d])?;
        let pos_emb = st.tensor_f32(
            "pos_emb.weight",
            &[cfg.max_seq_len + 1 + cfg.max_part_tokens, d],
        )?;

        let mut blocks = Vec::with_capacity(cfg.n_layers);
        for i in 0..cfg.n_layers {
            blocks.push(TransformerBlock::load_block(st, i, d, cfg.d_ff)?);
        }
        let ln_f = LayerNorm::load(st, "ln_f", d)?;
        let lm_head = Linear::load(st, "lm_head", cfg.vocab_size, d)?;

        Ok(Self {
            cfg,
            z_proj,
            part_proj,
            part_ln,
            sig_emb,
            z_ln,
            tok_emb,
            pos_emb,
            blocks,
            ln_f,
            lm_head,
        })
    }

    pub fn has_part_prefix(&self) -> bool {
        self.part_proj.is_some() && self.part_ln.is_some()
    }

    pub fn config(&self) -> &TypedTransformerConfig {
        &self.cfg
    }

    fn row<'a>(&self, table: &'a [f32], idx: usize) -> &'a [f32] {
        let d = self.cfg.d_model;
        &table[idx * d..(idx + 1) * d]
    }

    fn fill_z_prefix_with_norms(
        &self,
        z: &[f32],
        sig_id: usize,
        scratch: &mut StepScratch,
        norm_overrides: Option<&TransformerNormOverrides>,
    ) {
        self.z_proj.forward_into(z, &mut scratch.proj);
        let se = self.row(&self.sig_emb, sig_id);
        for (h, &s) in scratch.proj.iter_mut().zip(se.iter()) {
            *h += s;
        }
        let z_ln = norm_overrides.map_or(&self.z_ln, |o| &o.z_ln);
        z_ln.forward_into(&scratch.proj, &mut scratch.x);
        let pos0 = self.row(&self.pos_emb, 0);
        for (dst, &pe) in scratch.x.iter_mut().zip(pos0.iter()) {
            *dst += pe;
        }
    }

    fn fill_part_prefix_with_norms(
        &self,
        part: &[f32],
        pos: usize,
        scratch: &mut StepScratch,
        norm_overrides: Option<&TransformerNormOverrides>,
    ) -> Result<()> {
        let proj = self.part_proj.as_ref().context("missing part_proj")?;
        let ln = norm_overrides
            .and_then(|o| o.part_ln.as_ref())
            .or(self.part_ln.as_ref())
            .context("missing part_ln")?;
        ensure!(
            part.len() == self.cfg.z_dim,
            "part len ({}) != z_dim ({})",
            part.len(),
            self.cfg.z_dim
        );
        proj.forward_into(part, &mut scratch.proj);
        ln.forward_into(&scratch.proj, &mut scratch.x);
        let pe = self.row(&self.pos_emb, pos);
        for (dst, &p) in scratch.x.iter_mut().zip(pe.iter()) {
            *dst += p;
        }
        Ok(())
    }

    pub(crate) fn prime_prefix_into_kv(
        &self,
        z: &[f32],
        parts: &[&[f32]],
        sig_id: usize,
        scratch: &mut StepScratch,
        kv: &mut FlatKvCache,
    ) -> Result<()> {
        self.prime_prefix_into_kv_with_norms(z, parts, sig_id, scratch, kv, None)
    }

    pub(crate) fn prime_prefix_into_kv_with_norms(
        &self,
        z: &[f32],
        parts: &[&[f32]],
        sig_id: usize,
        scratch: &mut StepScratch,
        kv: &mut FlatKvCache,
        norm_overrides: Option<&TransformerNormOverrides>,
    ) -> Result<()> {
        self.fill_z_prefix_with_norms(z, sig_id, scratch, norm_overrides);
        transformer_step_logits_with_norms_into(
            &self.blocks,
            &self.ln_f,
            &self.lm_head,
            self.cfg.d_model,
            self.cfg.n_heads,
            scratch,
            kv,
            norm_overrides,
        );
        if self.has_part_prefix() {
            let p_count = parts.len().min(self.cfg.max_part_tokens);
            for (idx, part) in parts.iter().take(p_count).enumerate() {
                self.fill_part_prefix_with_norms(part, 1 + idx, scratch, norm_overrides)?;
                transformer_step_logits_with_norms_into(
                    &self.blocks,
                    &self.ln_f,
                    &self.lm_head,
                    self.cfg.d_model,
                    self.cfg.n_heads,
                    scratch,
                    kv,
                    norm_overrides,
                );
            }
        }
        Ok(())
    }

    pub(crate) fn fill_tok_emb(&self, tok_id: usize, pos: usize, x: &mut [f32]) {
        let te = self.row(&self.tok_emb, tok_id);
        let pe = self.row(&self.pos_emb, pos);
        for ((dst, &t), &p) in x.iter_mut().zip(te.iter()).zip(pe.iter()) {
            *dst = t + p;
        }
    }

    pub(crate) fn check_inputs(&self, z: &[f32], sig_id: usize) -> Result<()> {
        ensure!(
            z.len() == self.cfg.z_dim,
            "expected z.len() == {}, got {}",
            self.cfg.z_dim,
            z.len()
        );
        ensure!(
            z.iter().all(|v| v.is_finite()),
            "latent vector z contains non-finite values"
        );
        ensure!(
            sig_id < self.cfg.max_sigs,
            "sig_id ({sig_id}) >= model max_sigs ({})",
            self.cfg.max_sigs
        );
        Ok(())
    }

    pub(crate) fn masked_log_prob(
        logits: &[f32],
        local_by_canon: &[Option<usize>; TYPED_VOCAB_SIZE],
        local_mask: &[bool],
        chosen_canon: usize,
    ) -> f32 {
        let mut max_l = f32::NEG_INFINITY;
        for (canon_id, local_opt) in local_by_canon.iter().enumerate().take(logits.len()) {
            if let Some(local_id) = *local_opt {
                if local_mask.get(local_id).copied().unwrap_or(false) {
                    max_l = max_l.max(logits[canon_id]);
                }
            }
        }
        let mut sum_e = 0.0f32;
        for (canon_id, local_opt) in local_by_canon.iter().enumerate().take(logits.len()) {
            if let Some(local_id) = *local_opt {
                if local_mask.get(local_id).copied().unwrap_or(false) {
                    sum_e += (logits[canon_id] - max_l).exp();
                }
            }
        }
        logits[chosen_canon] - (max_l + sum_e.max(1e-12).ln())
    }

    /// Return raw first-step (`<bos>`) logits over `TYPED_VOCAB_NAMES`.
    pub fn first_step_logits(&self, z: &[f32], sig_id: usize) -> Result<Vec<f32>> {
        self.first_step_logits_with_parts(z, &[], sig_id)
    }

    /// Return raw first-step (`<bos>`) logits after priming `z` (+ optional CAFT `parts`).
    pub fn first_step_logits_with_parts(
        &self,
        z: &[f32],
        parts: &[&[f32]],
        sig_id: usize,
    ) -> Result<Vec<f32>> {
        self.check_inputs(z, sig_id)?;
        let p_count = if self.has_part_prefix() {
            parts.len().min(self.cfg.max_part_tokens)
        } else {
            0
        };
        let max_steps = self.cfg.max_seq_len + 1 + p_count;
        let mut scratch = StepScratch::new_with_dims(
            self.cfg.d_model,
            self.cfg.d_ff,
            self.cfg.vocab_size,
            max_steps,
        );
        let mut kv = FlatKvCache::new(self.cfg.n_layers, max_steps, self.cfg.d_model);
        self.prime_prefix_into_kv(z, parts, sig_id, &mut scratch, &mut kv)?;
        let pos0 = 1 + self.cfg.max_part_tokens;
        self.fill_tok_emb(TYPED_BOS_ID, pos0, &mut scratch.x);
        transformer_step_logits_with_norms_into(
            &self.blocks,
            &self.ln_f,
            &self.lm_head,
            self.cfg.d_model,
            self.cfg.n_heads,
            &mut scratch,
            &mut kv,
            None,
        );
        Ok(scratch.logits)
    }

    #[allow(clippy::too_many_arguments)]
    fn decode_single_trajectory(
        &self,
        z: &[f32],
        parts: &[&[f32]],
        sig_id: usize,
        template_state: &TypedStackMaskState,
        local_by_canon: &[Option<usize>; TYPED_VOCAB_SIZE],
        export_name: &str,
        norm_overrides: Option<&TransformerNormOverrides>,
        token_temp: f32,
        mut rng: Option<&mut SplitMix64>,
    ) -> Result<(Vec<usize>, Module, f32)> {
        let mut mask_state = template_state.clone();
        let p_count = if self.has_part_prefix() {
            parts.len().min(self.cfg.max_part_tokens)
        } else {
            0
        };
        let max_steps = self.cfg.max_seq_len + 1 + p_count;
        let mut scratch = StepScratch::new_with_dims(
            self.cfg.d_model,
            self.cfg.d_ff,
            self.cfg.vocab_size,
            max_steps,
        );
        let mut kv = FlatKvCache::new(self.cfg.n_layers, max_steps, self.cfg.d_model);
        self.prime_prefix_into_kv_with_norms(
            z,
            parts,
            sig_id,
            &mut scratch,
            &mut kv,
            norm_overrides,
        )?;

        let pos_base = 1 + self.cfg.max_part_tokens;
        let mut prev_canon = TYPED_BOS_ID;
        let mut canon_tokens = Vec::with_capacity(self.cfg.max_seq_len);
        let mut logp_sum = 0.0f32;

        for step in 0..self.cfg.max_seq_len {
            let pos = pos_base + step;
            self.fill_tok_emb(prev_canon, pos, &mut scratch.x);
            transformer_step_logits_with_norms_into(
                &self.blocks,
                &self.ln_f,
                &self.lm_head,
                self.cfg.d_model,
                self.cfg.n_heads,
                &mut scratch,
                &mut kv,
                norm_overrides,
            );

            let local_mask = mask_state.valid_mask();
            let mut best: Option<(usize, usize, f32)> = None;
            for (canon_id, local_opt) in local_by_canon.iter().enumerate().take(self.cfg.vocab_size)
            {
                let Some(local_id) = *local_opt else {
                    continue;
                };
                if !local_mask.get(local_id).copied().unwrap_or(false) {
                    continue;
                }
                let score = if token_temp > 0.0 {
                    if let Some(r) = rng.as_deref_mut() {
                        let u = r.next_unit_f32().clamp(1e-6, 1.0 - 1e-6);
                        let gumbel = -(-u.ln()).ln();
                        scratch.logits[canon_id] + token_temp * gumbel
                    } else {
                        scratch.logits[canon_id]
                    }
                } else {
                    scratch.logits[canon_id]
                };
                if best.is_none_or(|(_, _, bs)| score > bs) {
                    best = Some((canon_id, local_id, score));
                }
            }
            let Some((chosen_canon, chosen_local, _)) = best else {
                bail!("TypedStackMaskState produced no representable valid token at step {step}");
            };
            logp_sum +=
                Self::masked_log_prob(&scratch.logits, local_by_canon, &local_mask, chosen_canon);
            canon_tokens.push(chosen_canon);
            let done = mask_state.step(chosen_local)?;
            if done {
                let module = mask_state.into_module(export_name)?;
                let avg_logp = logp_sum / (canon_tokens.len().max(1) as f32);
                return Ok((canon_tokens, module, avg_logp));
            }
            prev_canon = chosen_canon;
        }
        bail!("typed token sequence did not terminate with `return` within max_seq_len")
    }

    /// Greedily decode `(z, sig_id)` under `TypedStackMaskState`.
    pub fn decode_typed_module(
        &self,
        z: &[f32],
        sig_id: usize,
        typed_cfg: TypedValConfig,
        export_name: &str,
    ) -> Result<(Vec<usize>, Module)> {
        let (toks, m, _) =
            self.decode_typed_module_with_parts(z, &[], sig_id, typed_cfg, export_name)?;
        Ok((toks, m))
    }

    /// Greedily decode `(z, parts, sig_id)`, returning `(canonical_ids, Module, avg_log_prob)`.
    pub fn decode_typed_module_with_parts(
        &self,
        z: &[f32],
        parts: &[&[f32]],
        sig_id: usize,
        mut typed_cfg: TypedValConfig,
        export_name: &str,
    ) -> Result<(Vec<usize>, Module, f32)> {
        self.check_inputs(z, sig_id)?;
        typed_cfg.max_tokens = typed_cfg.max_tokens.min(self.cfg.max_seq_len);
        let mask_state = TypedStackMaskState::new(typed_cfg)?;
        let local_by_canon = map_local_by_canon(&mask_state);
        self.decode_single_trajectory(
            z,
            parts,
            sig_id,
            &mask_state,
            &local_by_canon,
            export_name,
            None,
            0.0,
            None,
        )
    }

    /// Sample up to `n_particles` diverse typed token sequences via temperature Gumbel noise.
    pub fn decode_typed_module_candidates(
        &self,
        z: &[f32],
        sig_id: usize,
        typed_cfg: TypedValConfig,
        export_name: &str,
        n_particles: usize,
        seed: u64,
    ) -> Result<Vec<(Vec<usize>, Module)>> {
        let scored = self.decode_typed_module_candidates_with_parts_scored(
            z,
            &[],
            sig_id,
            typed_cfg,
            export_name,
            n_particles,
            seed,
        )?;
        Ok(scored.into_iter().map(|(t, m, _)| (t, m)).collect())
    }

    /// Sample up to `n_particles` diverse typed modules with CAFT parts and `(tokens, module, avg_log_prob)`.
    #[allow(clippy::too_many_arguments)]
    pub fn decode_typed_module_candidates_with_parts_scored(
        &self,
        z: &[f32],
        parts: &[&[f32]],
        sig_id: usize,
        mut typed_cfg: TypedValConfig,
        export_name: &str,
        n_particles: usize,
        seed: u64,
    ) -> Result<Vec<(Vec<usize>, Module, f32)>> {
        self.check_inputs(z, sig_id)?;
        typed_cfg.max_tokens = typed_cfg.max_tokens.min(self.cfg.max_seq_len);

        let mut out = Vec::new();
        if let Ok(greedy) =
            self.decode_typed_module_with_parts(z, parts, sig_id, typed_cfg.clone(), export_name)
        {
            out.push(greedy);
        }

        let template_state = TypedStackMaskState::new(typed_cfg)?;
        let local_by_canon = map_local_by_canon(&template_state);

        let p_count = if self.has_part_prefix() {
            parts.len().min(self.cfg.max_part_tokens)
        } else {
            0
        };
        let max_steps = self.cfg.max_seq_len + 1 + p_count;
        let pos_base = 1 + self.cfg.max_part_tokens;

        let mut rng = SplitMix64::from_seed(seed, 0x71DE_5EED_CAFE_BABE);
        for _p in 0..n_particles {
            let mut st = template_state.clone();
            let mut scratch = StepScratch::new_with_dims(
                self.cfg.d_model,
                self.cfg.d_ff,
                self.cfg.vocab_size,
                max_steps,
            );
            let mut kv = FlatKvCache::new(self.cfg.n_layers, max_steps, self.cfg.d_model);
            self.prime_prefix_into_kv(z, parts, sig_id, &mut scratch, &mut kv)?;

            let mut prev_canon = TYPED_BOS_ID;
            let mut canon_tokens = Vec::with_capacity(self.cfg.max_seq_len);
            let mut logp_sum = 0.0f32;
            for step in 0..self.cfg.max_seq_len {
                let pos = pos_base + step;
                self.fill_tok_emb(prev_canon, pos, &mut scratch.x);
                transformer_step_logits_with_norms_into(
                    &self.blocks,
                    &self.ln_f,
                    &self.lm_head,
                    self.cfg.d_model,
                    self.cfg.n_heads,
                    &mut scratch,
                    &mut kv,
                    None,
                );
                let local_mask = st.valid_mask();
                let mut best: Option<(usize, usize, f32)> = None;
                for (canon_id, local_opt) in
                    local_by_canon.iter().enumerate().take(self.cfg.vocab_size)
                {
                    let Some(local_id) = *local_opt else {
                        continue;
                    };
                    if !local_mask.get(local_id).copied().unwrap_or(false) {
                        continue;
                    }
                    let u = rng.next_unit_f32().clamp(1e-6, 1.0 - 1e-6);
                    let gumbel = -(-u.ln()).ln();
                    let score = scratch.logits[canon_id] + 0.85 * gumbel;
                    if best.is_none_or(|(_, _, bs)| score > bs) {
                        best = Some((canon_id, local_id, score));
                    }
                }
                let Some((chosen_canon, chosen_local, _)) = best else {
                    break;
                };
                logp_sum += Self::masked_log_prob(
                    &scratch.logits,
                    &local_by_canon,
                    &local_mask,
                    chosen_canon,
                );
                canon_tokens.push(chosen_canon);
                match st.step(chosen_local) {
                    Ok(true) => {
                        if let Ok(m) = st.into_module(export_name) {
                            if !out.iter().any(|(t, _, _)| t == &canon_tokens) {
                                let avg_logp = logp_sum / (canon_tokens.len().max(1) as f32);
                                out.push((canon_tokens, m, avg_logp));
                            }
                        }
                        break;
                    }
                    Ok(false) => prev_canon = chosen_canon,
                    Err(_) => break,
                }
            }
        }
        Ok(out)
    }

    /// Parameter-efficient Norm-Layer Weight-Space Sampling (`arXiv:2612.27227`) for typed Wasm.
    ///
    /// Draws `n_samples` lightweight RMS-scaled perturbations of only normalization layers (`z_ln`,
    /// optional `part_ln`, block `ln1`/`ln2`, and `ln_f`) and runs deterministic greedy top-1
    /// (or hybrid `token_temp > 0.0`) trajectories under [`TypedStackMaskState`]. Always includes
    /// the unperturbed greedy trajectory first and preserves deterministic index ordering across threads.
    #[allow(clippy::too_many_arguments)]
    pub fn decode_typed_module_wss_with_parts_scored(
        &self,
        z: &[f32],
        parts: &[&[f32]],
        sig_id: usize,
        mut typed_cfg: TypedValConfig,
        export_name: &str,
        n_samples: usize,
        wss_scale: f32,
        token_temp: f32,
        seed: u64,
    ) -> Result<Vec<(Vec<usize>, Module, f32)>> {
        type ScoredCand = (Vec<usize>, Module, f32);

        self.check_inputs(z, sig_id)?;
        typed_cfg.max_tokens = typed_cfg.max_tokens.min(self.cfg.max_seq_len);
        let template_state = TypedStackMaskState::new(typed_cfg)?;
        let local_by_canon = map_local_by_canon(&template_state);

        let mut out: Vec<ScoredCand> = Vec::new();
        if let Ok(greedy) = self.decode_single_trajectory(
            z,
            parts,
            sig_id,
            &template_state,
            &local_by_canon,
            export_name,
            None,
            0.0,
            None,
        ) {
            out.push(greedy);
        }

        if n_samples == 0 || (wss_scale <= 0.0 && token_temp <= 0.0) {
            return Ok(out);
        }

        let threads = std::thread::available_parallelism()
            .map_or(1, usize::from)
            .clamp(1, 8)
            .min(n_samples);
        let chunk_size = n_samples.div_ceil(threads);
        let indices: Vec<usize> = (0..n_samples).collect();

        let batch_results: Vec<Vec<Option<ScoredCand>>> = std::thread::scope(|scope| {
            let mut handles = Vec::with_capacity(threads);
            for chunk in indices.chunks(chunk_size) {
                let st_ref = &template_state;
                let loc_ref = &local_by_canon;
                handles.push(scope.spawn(move || {
                    let mut local = Vec::with_capacity(chunk.len());
                    for &idx in chunk {
                        let sample_seed =
                            seed.wrapping_add((idx as u64 + 1).wrapping_mul(0x9E37_79B9_7F4A_7C15));
                        let mut rng = SplitMix64::from_seed(sample_seed, 0x5753_535F_5459_5045);
                        let overrides = if wss_scale > 0.0 {
                            Some(TransformerNormOverrides::sample(
                                &self.z_ln,
                                self.part_ln.as_ref(),
                                &self.blocks,
                                &self.ln_f,
                                wss_scale,
                                &mut rng,
                            ))
                        } else {
                            None
                        };
                        let mut tok_rng = if token_temp > 0.0 {
                            Some(SplitMix64::from_seed(sample_seed, 0x71DE_5EED_CAFE_BABE))
                        } else {
                            None
                        };
                        let item = self
                            .decode_single_trajectory(
                                z,
                                parts,
                                sig_id,
                                st_ref,
                                loc_ref,
                                export_name,
                                overrides.as_ref(),
                                token_temp,
                                tok_rng.as_mut(),
                            )
                            .ok();
                        local.push(item);
                    }
                    local
                }));
            }
            handles.into_iter().filter_map(|h| h.join().ok()).collect()
        });

        for batch in batch_results {
            for item in batch.into_iter().flatten() {
                if !out.iter().any(|(t, _, _)| t == &item.0) {
                    out.push(item);
                }
            }
        }
        Ok(out)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::safetensors::encode_test_safetensors;
    use std::collections::BTreeMap;
    use vc_ir::ValType;

    #[test]
    fn canonical_typed_vocab_covers_standard_typed_stack_mask_configs() {
        let cfgs = [
            TypedValConfig {
                params: vec![ValType::I32, ValType::I32],
                result: ValType::I32,
                locals: vec![ValType::I32],
                memory_pages: Some(1),
                imports: vec![],
                helpers: vec![],
                max_tokens: 48,
                max_control_depth: 3,
                allow_arena: false,
                i32_lits: vec![],
                i64_lits: vec![],
            },
            TypedValConfig {
                params: vec![ValType::I64, ValType::I64],
                result: ValType::I64,
                locals: vec![ValType::I32, ValType::I64],
                memory_pages: None,
                imports: vec![],
                helpers: vec![],
                max_tokens: 48,
                max_control_depth: 3,
                allow_arena: false,
                i32_lits: vec![],
                i64_lits: vec![],
            },
            TypedValConfig {
                params: vec![ValType::F32, ValType::F32],
                result: ValType::F32,
                locals: vec![ValType::F32],
                memory_pages: Some(1),
                imports: vec![],
                helpers: vec![],
                max_tokens: 48,
                max_control_depth: 3,
                allow_arena: false,
                i32_lits: vec![],
                i64_lits: vec![],
            },
        ];
        for cfg in cfgs {
            let st = TypedStackMaskState::new(cfg).unwrap();
            for tok in st.vocab() {
                let name = tok.name();
                assert!(
                    typed_token_id_by_name(&name).is_some(),
                    "missing typed token `{name}` in TYPED_VOCAB_NAMES"
                );
            }
        }
    }

    #[test]
    fn synthetic_typed_decoder_yields_100pct_valid_typed_modules() {
        let d_model = 16usize;
        let max_seq_len = 24usize;
        let max_sigs = 8usize;
        let d_ff = 32usize;
        let mut meta = BTreeMap::new();
        meta.insert("arch".into(), EXPECTED_ARCH_V1.into());
        meta.insert("z_dim".into(), EMBEDDING_DIM.to_string());
        meta.insert("vocab_size".into(), TYPED_VOCAB_SIZE.to_string());
        meta.insert("max_seq_len".into(), max_seq_len.to_string());
        meta.insert("d_model".into(), d_model.to_string());
        meta.insert("n_heads".into(), "2".into());
        meta.insert("n_layers".into(), "1".into());
        meta.insert("d_ff".into(), d_ff.to_string());
        meta.insert("max_sigs".into(), max_sigs.to_string());

        let tensors: Vec<(&str, Vec<usize>, Vec<f32>)> = vec![
            (
                "z_proj.weight",
                vec![d_model, EMBEDDING_DIM],
                vec![0.02; d_model * EMBEDDING_DIM],
            ),
            ("z_proj.bias", vec![d_model], vec![0.0; d_model]),
            (
                "sig_emb.weight",
                vec![max_sigs, d_model],
                vec![0.01; max_sigs * d_model],
            ),
            ("z_ln.weight", vec![d_model], vec![1.0; d_model]),
            ("z_ln.bias", vec![d_model], vec![0.0; d_model]),
            (
                "tok_emb.weight",
                vec![TYPED_VOCAB_SIZE, d_model],
                vec![0.01; TYPED_VOCAB_SIZE * d_model],
            ),
            (
                "pos_emb.weight",
                vec![max_seq_len + 1, d_model],
                vec![0.01; (max_seq_len + 1) * d_model],
            ),
            ("blocks.0.ln1.weight", vec![d_model], vec![1.0; d_model]),
            ("blocks.0.ln1.bias", vec![d_model], vec![0.0; d_model]),
            (
                "blocks.0.qkv.weight",
                vec![3 * d_model, d_model],
                vec![0.01; 3 * d_model * d_model],
            ),
            (
                "blocks.0.qkv.bias",
                vec![3 * d_model],
                vec![0.0; 3 * d_model],
            ),
            (
                "blocks.0.out_proj.weight",
                vec![d_model, d_model],
                vec![0.01; d_model * d_model],
            ),
            ("blocks.0.out_proj.bias", vec![d_model], vec![0.0; d_model]),
            ("blocks.0.ln2.weight", vec![d_model], vec![1.0; d_model]),
            ("blocks.0.ln2.bias", vec![d_model], vec![0.0; d_model]),
            (
                "blocks.0.fc1.weight",
                vec![d_ff, d_model],
                vec![0.01; d_ff * d_model],
            ),
            ("blocks.0.fc1.bias", vec![d_ff], vec![0.0; d_ff]),
            (
                "blocks.0.fc2.weight",
                vec![d_model, d_ff],
                vec![0.01; d_model * d_ff],
            ),
            ("blocks.0.fc2.bias", vec![d_model], vec![0.0; d_model]),
            ("ln_f.weight", vec![d_model], vec![1.0; d_model]),
            ("ln_f.bias", vec![d_model], vec![0.0; d_model]),
            (
                "lm_head.weight",
                vec![TYPED_VOCAB_SIZE, d_model],
                vec![0.01; TYPED_VOCAB_SIZE * d_model],
            ),
            (
                "lm_head.bias",
                vec![TYPED_VOCAB_SIZE],
                vec![0.0; TYPED_VOCAB_SIZE],
            ),
        ];
        let bytes = encode_test_safetensors(&meta, &tensors);
        let dec = TypedLatentDecoder::from_bytes(&bytes).unwrap();
        let z = vec![0.1f32; EMBEDDING_DIM];
        for (sig_id, ty) in [(0, ValType::I32), (1, ValType::I64), (2, ValType::F32)] {
            let cfg = TypedValConfig {
                params: vec![ty, ty],
                result: ty,
                locals: vec![ty],
                memory_pages: None,
                imports: vec![],
                helpers: vec![],
                max_tokens: max_seq_len,
                max_control_depth: 2,
                allow_arena: false,
                i32_lits: vec![],
                i64_lits: vec![],
            };
            let (_ids, m) = dec.decode_typed_module(&z, sig_id, cfg, "run").unwrap();
            vc_ir::validate_module(&m).expect("decoded typed module validates");
        }
    }

    #[test]
    fn decode_typed_module_candidates_is_strictly_deterministic_for_fixed_seed() {
        let model_path =
            Path::new(env!("CARGO_MANIFEST_DIR")).join("../../models/typed_decoder_v2.safetensors");
        let dec = TypedLatentDecoder::from_file(&model_path).unwrap();
        let z = vec![0.15f32; EMBEDDING_DIM];
        let cfg = TypedValConfig {
            params: vec![ValType::I64, ValType::I64],
            result: ValType::I64,
            locals: vec![],
            memory_pages: None,
            imports: vec![],
            helpers: vec![],
            max_tokens: 32,
            max_control_depth: 2,
            allow_arena: false,
            i32_lits: vec![],
            i64_lits: vec![],
        };
        let a = dec
            .decode_typed_module_candidates(&z, 1, cfg.clone(), "run", 16, 42)
            .unwrap();
        let b = dec
            .decode_typed_module_candidates(&z, 1, cfg, "run", 16, 42)
            .unwrap();
        assert_eq!(a, b);
        assert_ne!(a.len(), 0);
    }

    #[test]
    fn synthetic_caft_v2_multipart_typed_decoder_is_deterministic_and_valid() {
        let d_model = 16usize;
        let max_seq_len = 20usize;
        let max_part_tokens = 4usize;
        let max_sigs = 8usize;
        let d_ff = 32usize;
        let mut meta = BTreeMap::new();
        meta.insert("arch".into(), EXPECTED_ARCH_CAFT_V2.into());
        meta.insert("z_dim".into(), EMBEDDING_DIM.to_string());
        meta.insert("vocab_size".into(), TYPED_VOCAB_SIZE.to_string());
        meta.insert("max_seq_len".into(), max_seq_len.to_string());
        meta.insert("max_part_tokens".into(), max_part_tokens.to_string());
        meta.insert("d_model".into(), d_model.to_string());
        meta.insert("n_heads".into(), "2".into());
        meta.insert("n_layers".into(), "1".into());
        meta.insert("d_ff".into(), d_ff.to_string());
        meta.insert("max_sigs".into(), max_sigs.to_string());

        let tensors: Vec<(&str, Vec<usize>, Vec<f32>)> = vec![
            (
                "z_proj.weight",
                vec![d_model, EMBEDDING_DIM],
                vec![0.02; d_model * EMBEDDING_DIM],
            ),
            ("z_proj.bias", vec![d_model], vec![0.0; d_model]),
            (
                "part_proj.weight",
                vec![d_model, EMBEDDING_DIM],
                vec![0.015; d_model * EMBEDDING_DIM],
            ),
            ("part_proj.bias", vec![d_model], vec![0.0; d_model]),
            ("part_ln.weight", vec![d_model], vec![1.0; d_model]),
            ("part_ln.bias", vec![d_model], vec![0.0; d_model]),
            (
                "sig_emb.weight",
                vec![max_sigs, d_model],
                vec![0.01; max_sigs * d_model],
            ),
            ("z_ln.weight", vec![d_model], vec![1.0; d_model]),
            ("z_ln.bias", vec![d_model], vec![0.0; d_model]),
            (
                "tok_emb.weight",
                vec![TYPED_VOCAB_SIZE, d_model],
                vec![0.01; TYPED_VOCAB_SIZE * d_model],
            ),
            (
                "pos_emb.weight",
                vec![max_seq_len + 1 + max_part_tokens, d_model],
                vec![0.01; (max_seq_len + 1 + max_part_tokens) * d_model],
            ),
            ("blocks.0.ln1.weight", vec![d_model], vec![1.0; d_model]),
            ("blocks.0.ln1.bias", vec![d_model], vec![0.0; d_model]),
            (
                "blocks.0.qkv.weight",
                vec![3 * d_model, d_model],
                vec![0.01; 3 * d_model * d_model],
            ),
            (
                "blocks.0.qkv.bias",
                vec![3 * d_model],
                vec![0.0; 3 * d_model],
            ),
            (
                "blocks.0.out_proj.weight",
                vec![d_model, d_model],
                vec![0.01; d_model * d_model],
            ),
            ("blocks.0.out_proj.bias", vec![d_model], vec![0.0; d_model]),
            ("blocks.0.ln2.weight", vec![d_model], vec![1.0; d_model]),
            ("blocks.0.ln2.bias", vec![d_model], vec![0.0; d_model]),
            (
                "blocks.0.fc1.weight",
                vec![d_ff, d_model],
                vec![0.01; d_ff * d_model],
            ),
            ("blocks.0.fc1.bias", vec![d_ff], vec![0.0; d_ff]),
            (
                "blocks.0.fc2.weight",
                vec![d_model, d_ff],
                vec![0.01; d_model * d_ff],
            ),
            ("blocks.0.fc2.bias", vec![d_model], vec![0.0; d_model]),
            ("ln_f.weight", vec![d_model], vec![1.0; d_model]),
            ("ln_f.bias", vec![d_model], vec![0.0; d_model]),
            (
                "lm_head.weight",
                vec![TYPED_VOCAB_SIZE, d_model],
                vec![0.01; TYPED_VOCAB_SIZE * d_model],
            ),
            (
                "lm_head.bias",
                vec![TYPED_VOCAB_SIZE],
                vec![0.0; TYPED_VOCAB_SIZE],
            ),
        ];
        let bytes = encode_test_safetensors(&meta, &tensors);
        let dec = TypedLatentDecoder::from_bytes(&bytes).unwrap();
        assert!(dec.has_part_prefix());
        let z = vec![0.1f32; EMBEDDING_DIM];
        let p0 = vec![0.05f32; EMBEDDING_DIM];
        let p1 = vec![-0.05f32; EMBEDDING_DIM];
        let parts: [&[f32]; 2] = [&p0, &p1];
        let cfg = TypedValConfig {
            params: vec![ValType::I32, ValType::I32],
            result: ValType::I32,
            locals: vec![],
            memory_pages: Some(1),
            imports: vec![],
            helpers: vec![],
            max_tokens: max_seq_len,
            max_control_depth: 2,
            allow_arena: false,
            i32_lits: vec![],
            i64_lits: vec![],
        };
        let (toks, m, logp) = dec
            .decode_typed_module_with_parts(&z, &parts, 3, cfg.clone(), "run")
            .unwrap();
        assert_ne!(toks.len(), 0);
        assert!(logp.is_finite() && logp <= 0.0);
        vc_ir::validate_module(&m).expect("decoded caft_v2 module validates");

        let c1 = dec
            .decode_typed_module_candidates_with_parts_scored(
                &z,
                &parts,
                3,
                cfg.clone(),
                "run",
                8,
                7,
            )
            .unwrap();
        let c2 = dec
            .decode_typed_module_candidates_with_parts_scored(&z, &parts, 3, cfg, "run", 8, 7)
            .unwrap();
        assert_eq!(c1, c2);
        assert_ne!(c1.len(), 0);
    }

    #[test]
    fn wss_typed_decoder_zero_scale_matches_greedy_and_is_valid_diverse_deterministic() {
        let model_path =
            Path::new(env!("CARGO_MANIFEST_DIR")).join("../../models/typed_decoder_v2.safetensors");
        let dec = TypedLatentDecoder::from_file(&model_path).unwrap();
        let z = vec![0.15f32; EMBEDDING_DIM];
        let cfg = TypedValConfig {
            params: vec![ValType::I64, ValType::I64],
            result: ValType::I64,
            locals: vec![],
            memory_pages: None,
            imports: vec![],
            helpers: vec![],
            max_tokens: 32,
            max_control_depth: 2,
            allow_arena: false,
            i32_lits: vec![],
            i64_lits: vec![],
        };

        let greedy = dec
            .decode_typed_module_with_parts(&z, &[], 1, cfg.clone(), "run")
            .unwrap();
        let wss0 = dec
            .decode_typed_module_wss_with_parts_scored(
                &z,
                &[],
                1,
                cfg.clone(),
                "run",
                4,
                0.0,
                0.0,
                99,
            )
            .unwrap();
        assert_eq!(wss0.len(), 1);
        assert_eq!(wss0[0].0, greedy.0);
        assert_eq!(wss0[0].1, greedy.1);

        let a = dec
            .decode_typed_module_wss_with_parts_scored(
                &z,
                &[],
                1,
                cfg.clone(),
                "run",
                16,
                0.10,
                0.0,
                99,
            )
            .unwrap();
        let b = dec
            .decode_typed_module_wss_with_parts_scored(&z, &[], 1, cfg, "run", 16, 0.10, 0.0, 99)
            .unwrap();
        assert_eq!(a, b, "parallel WSS must be strictly deterministic");
        assert!(
            a.len() > 1,
            "WSS at scale=0.10 must yield >1 distinct candidate"
        );
        for (toks, module, avg_lp) in &a {
            assert_ne!(toks.len(), 0);
            assert!(avg_lp.is_finite() && *avg_lp <= 0.0);
            vc_ir::validate_module(module).expect("WSS module validates");
            let wasm = vc_lower_wasm::lower_module(module).expect("WSS module lowers to Wasm");
            assert_ne!(wasm.len(), 0);
        }
    }

    #[test]
    fn typed_decoder_v3_93_tokens_decodes_call_local_module() {
        let z_dim = EMBEDDING_DIM;
        let d_model = 16usize;
        let d_ff = 32usize;
        let n_heads = 2usize;
        let max_seq_len = 16usize;
        let max_sigs = 8usize;
        let mut meta = BTreeMap::new();
        meta.insert("arch".into(), EXPECTED_ARCH_CAFT_V2.into());
        meta.insert("z_dim".into(), z_dim.to_string());
        meta.insert("vocab_size".into(), TYPED_VOCAB_SIZE.to_string());
        meta.insert("max_seq_len".into(), max_seq_len.to_string());
        meta.insert("max_part_tokens".into(), "4".into());
        meta.insert("d_model".into(), d_model.to_string());
        meta.insert("n_heads".into(), n_heads.to_string());
        meta.insert("n_layers".into(), "1".into());
        meta.insert("d_ff".into(), d_ff.to_string());
        meta.insert("max_sigs".into(), max_sigs.to_string());

        let local_get_0 = typed_token_id_by_name("local_get_0").unwrap();
        let call_local_0 = typed_token_id_by_name("call_local_0").unwrap();
        let ret_id = typed_token_id_by_name("return").unwrap();
        assert_eq!(call_local_0, 89);
        let mut lm_bias = vec![0.0f32; TYPED_VOCAB_SIZE];
        lm_bias[local_get_0] = 15.0;
        lm_bias[call_local_0] = 20.0;
        lm_bias[ret_id] = 5.0;

        let tensors = vec![
            (
                "z_proj.weight",
                vec![d_model, z_dim],
                vec![0.0; d_model * z_dim],
            ),
            ("z_proj.bias", vec![d_model], vec![0.0; d_model]),
            (
                "part_proj.weight",
                vec![d_model, z_dim],
                vec![0.0; d_model * z_dim],
            ),
            ("part_proj.bias", vec![d_model], vec![0.0; d_model]),
            ("part_ln.weight", vec![d_model], vec![1.0; d_model]),
            ("part_ln.bias", vec![d_model], vec![0.0; d_model]),
            (
                "sig_emb.weight",
                vec![max_sigs, d_model],
                vec![0.0; max_sigs * d_model],
            ),
            ("z_ln.weight", vec![d_model], vec![1.0; d_model]),
            ("z_ln.bias", vec![d_model], vec![0.0; d_model]),
            (
                "tok_emb.weight",
                vec![TYPED_VOCAB_SIZE, d_model],
                vec![0.0; TYPED_VOCAB_SIZE * d_model],
            ),
            (
                "pos_emb.weight",
                vec![max_seq_len + 5, d_model],
                vec![0.0; (max_seq_len + 5) * d_model],
            ),
            ("blocks.0.ln1.weight", vec![d_model], vec![1.0; d_model]),
            ("blocks.0.ln1.bias", vec![d_model], vec![0.0; d_model]),
            (
                "blocks.0.qkv.weight",
                vec![3 * d_model, d_model],
                vec![0.0; 3 * d_model * d_model],
            ),
            (
                "blocks.0.qkv.bias",
                vec![3 * d_model],
                vec![0.0; 3 * d_model],
            ),
            (
                "blocks.0.out_proj.weight",
                vec![d_model, d_model],
                vec![0.0; d_model * d_model],
            ),
            ("blocks.0.out_proj.bias", vec![d_model], vec![0.0; d_model]),
            ("blocks.0.ln2.weight", vec![d_model], vec![1.0; d_model]),
            ("blocks.0.ln2.bias", vec![d_model], vec![0.0; d_model]),
            (
                "blocks.0.fc1.weight",
                vec![d_ff, d_model],
                vec![0.0; d_ff * d_model],
            ),
            ("blocks.0.fc1.bias", vec![d_ff], vec![0.0; d_ff]),
            (
                "blocks.0.fc2.weight",
                vec![d_model, d_ff],
                vec![0.0; d_model * d_ff],
            ),
            ("blocks.0.fc2.bias", vec![d_model], vec![0.0; d_model]),
            ("ln_f.weight", vec![d_model], vec![1.0; d_model]),
            ("ln_f.bias", vec![d_model], vec![0.0; d_model]),
            (
                "lm_head.weight",
                vec![TYPED_VOCAB_SIZE, d_model],
                vec![0.0; TYPED_VOCAB_SIZE * d_model],
            ),
            ("lm_head.bias", vec![TYPED_VOCAB_SIZE], lm_bias),
        ];
        let bytes = encode_test_safetensors(&meta, &tensors);
        let dec = TypedLatentDecoder::from_bytes(&bytes).expect("load 93-tok typed decoder");
        let cfg = TypedValConfig {
            params: vec![ValType::I32, ValType::I32],
            result: ValType::I32,
            locals: vec![],
            memory_pages: None,
            imports: vec![],
            helpers: vec![vc_ir::FuncSig {
                params: vec![ValType::I32, ValType::I32],
                results: vec![ValType::I32],
            }],
            max_tokens: 4,
            max_control_depth: 1,
            allow_arena: false,
            i32_lits: vec![],
            i64_lits: vec![],
        };
        let z = vec![0.0f32; EMBEDDING_DIM];
        let (toks, m, _) = dec
            .decode_typed_module_with_parts(&z, &[], 0, cfg, "run")
            .unwrap();
        assert!(toks.contains(&call_local_0));
        vc_ir::validate_module(&m).unwrap();
    }
}
