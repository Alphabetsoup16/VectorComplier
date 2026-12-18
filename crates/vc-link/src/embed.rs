//! Dual behavioral + semantic latent projections into R^256 for external functions.

use crate::symbol::RoutineContract;
use anyhow::Result;
use std::fmt::Write;
use vc_bridge::{
    typed_sig_id, SpecEncodingWithParts, TypedIoCase, TypedScalar, TypedSpecEncoder, EMBEDDING_DIM,
};
use vc_ir::tokens::MAX_TOKEN_PARAMS;
use vc_ir::{FuncSig, ValType};
use vc_verify::HostRegistry;

pub(crate) fn encode_i32_cases_typed(
    enc: &TypedSpecEncoder,
    num_params: usize,
    cases: &[(&[i32], i32)],
) -> Result<SpecEncodingWithParts> {
    let sig = FuncSig {
        params: vec![ValType::I32; num_params],
        results: vec![ValType::I32],
    };
    let sig_id = typed_sig_id(&sig, false, false);
    let io_cases: Vec<TypedIoCase> = cases
        .iter()
        .map(|(args, y)| {
            TypedIoCase::new(
                args.iter().copied().map(TypedScalar::I32).collect(),
                TypedScalar::I32(*y),
            )
        })
        .collect();
    enc.encode_typed_cases_with_parts(&sig, sig_id, &io_cases, false, false)
}

/// CAFT++ inference mixing weight (CAFT Table 4: `alpha = 0.3` whole+part blend).
pub const DEFAULT_CAFT_ALPHA: f32 = 0.3;

const PROBE_SEEDS_1D: [i32; 16] = [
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
    42,
    -42,
    255,
    1024,
    i32::MAX,
];

/// Canonical deterministic probe vectors (<= 16 entries) for projecting pure functions into
/// `VectorCompiler`'s behavioral latent space.
pub fn probe_inputs_for_arity(arity: usize) -> Vec<Vec<i32>> {
    if arity == 0 {
        return vec![vec![]];
    }
    if arity == 1 {
        return PROBE_SEEDS_1D.iter().map(|&x| vec![x]).collect();
    }
    let pairs_a = [
        0,
        1,
        -1,
        2,
        12,
        48,
        7,
        15,
        42,
        -42,
        100,
        255,
        1024,
        -17,
        12345,
        i32::MAX,
    ];
    let pairs_b = [0, 1, 1, 3, 18, 18, 3, 10, 10, 7, 25, 15, 16, 5, 6789, 7];
    let mut out = Vec::with_capacity(16);
    for i in 0..16 {
        let mut row = Vec::with_capacity(arity);
        row.push(pairs_a[i]);
        row.push(pairs_b[i]);
        for p in 2..arity {
            row.push(pairs_a[(i + p * 5) % 16]);
        }
        out.push(row);
    }
    out
}

pub fn l2_normalize(v: &mut [f32]) {
    let norm_sq: f32 = v.iter().map(|x| x * x).sum();
    let norm = norm_sq.sqrt();
    if norm > 1e-8 {
        let inv = 1.0 / norm;
        for x in v {
            *x *= inv;
        }
    }
}

pub fn cosine_sim(a: &[f32], b: &[f32]) -> f32 {
    if a.is_empty() || b.is_empty() || a.len() != b.len() {
        return 0.0;
    }
    let mut dot = 0.0f32;
    let mut na = 0.0f32;
    let mut nb = 0.0f32;
    for (&x, &y) in a.iter().zip(b.iter()) {
        dot += x * y;
        na += x * x;
        nb += y * y;
    }
    let denom = na.sqrt() * nb.sqrt();
    if denom > 1e-8 {
        dot / denom
    } else {
        0.0
    }
}

/// Evaluate `module::name` on canonical probes and encode the resulting I/O set into
/// `R^256` using `TypedSpecEncoder` (or deterministic fallback behavioral projection if no
/// `.safetensors` encoder checkpoint is available).
pub fn compute_behavioral_embedding(
    registry: &HostRegistry,
    module: &str,
    name: &str,
    sig: &FuncSig,
    encoder: Option<&TypedSpecEncoder>,
) -> Result<(Vec<i32>, Vec<f32>)> {
    if !sig.params.iter().all(|t| *t == ValType::I32) || sig.results != [ValType::I32] {
        return Ok((Vec::new(), Vec::new()));
    }
    let arity = sig.params.len();
    let probes = probe_inputs_for_arity(arity);
    let mut outputs = Vec::with_capacity(probes.len());
    for args in &probes {
        outputs.push(registry.invoke_i32(module, name, args)?);
    }

    let z = if let Some(enc) = encoder.filter(|_| arity <= MAX_TOKEN_PARAMS) {
        let refs: Vec<(&[i32], i32)> = probes
            .iter()
            .zip(outputs.iter().copied())
            .map(|(a, y)| (a.as_slice(), y))
            .collect();
        let mut raw = encode_i32_cases_typed(enc, arity, &refs)?.z_whole;
        l2_normalize(&mut raw);
        raw
    } else {
        fallback_behavioral_projection(arity, &probes, &outputs)
    };

    Ok((outputs, z))
}

/// Encode an arbitrary I/O spec into the same L2-normalized behavioral latent space.
pub fn encode_io_latent(
    num_params: usize,
    cases: &[(&[i32], i32)],
    encoder: Option<&TypedSpecEncoder>,
) -> Result<Vec<f32>> {
    if let Some(enc) = encoder.filter(|_| num_params <= MAX_TOKEN_PARAMS) {
        let mut raw = encode_i32_cases_typed(enc, num_params, cases)?.z_whole;
        l2_normalize(&mut raw);
        return Ok(raw);
    }
    let probes: Vec<Vec<i32>> = cases.iter().map(|(a, _)| a.to_vec()).collect();
    let outputs: Vec<i32> = cases.iter().map(|(_, y)| *y).collect();
    Ok(fallback_behavioral_projection(
        num_params, &probes, &outputs,
    ))
}

/// Split a composite natural-language query or doc string into semantic sub-clauses ("trees").
pub fn split_semantic_clauses(query: &str) -> Vec<String> {
    let mut normalized = query.replace([';', '+', ','], "\n").replace("->", "\n");
    for sep in [" and ", " AND ", " then ", " THEN ", " with ", " WITH "] {
        normalized = normalized.replace(sep, "\n");
    }
    let clauses: Vec<String> = normalized
        .lines()
        .map(str::trim)
        .filter(|s| !s.is_empty())
        .map(ToString::to_string)
        .collect();
    if clauses.is_empty() {
        vec![query.trim().to_string()]
    } else {
        clauses
    }
}

/// CAFT Eq. 7 attention pooling similarity between query part vectors `Q` and target part vectors `V`.
///
/// For each `q_k ∈ Q`, computes `alpha = softmax(temp * cos(q_k, v_m))`,
/// `v_tg = sum_m alpha_m * v_m`, and `cos(v_tg, q_k)`. Returns `(mean_sim, per_query_sims)`.
pub fn caft_attn_pool_similarity(
    query_parts: &[Vec<f32>],
    target_parts: &[Vec<f32>],
    temp: f32,
) -> (f32, Vec<f32>) {
    if query_parts.is_empty() || target_parts.is_empty() {
        return (0.0, vec![0.0; query_parts.len()]);
    }
    let mut per_query = Vec::with_capacity(query_parts.len());
    let mut sum_sim = 0.0f32;
    for q in query_parts {
        let mut logits = Vec::with_capacity(target_parts.len());
        let mut max_l = f32::NEG_INFINITY;
        for t in target_parts {
            let l = temp * cosine_sim(q, t);
            if l > max_l {
                max_l = l;
            }
            logits.push(l);
        }
        let mut sum_e = 0.0f32;
        for l in &mut logits {
            *l = (*l - max_l).exp();
            sum_e += *l;
        }
        let inv = if sum_e > 0.0 { 1.0 / sum_e } else { 1.0 };
        let mut tg = vec![0.0f32; q.len()];
        for (w, t) in logits.iter().zip(target_parts.iter()) {
            let a = *w * inv;
            for (dst, &tv) in tg.iter_mut().zip(t.iter()) {
                *dst += a * tv;
            }
        }
        let s = cosine_sim(&tg, q);
        sum_sim += s;
        per_query.push(s);
    }
    let mean = sum_sim / (query_parts.len() as f32);
    (mean, per_query)
}

/// Compute per-part semantic embeddings (identifier/module, tags, doc clauses, contract).
pub fn compute_semantic_part_embeddings(
    module: &str,
    name: &str,
    sig: &FuncSig,
    doc: &str,
    tags: &[String],
    contract: Option<&RoutineContract>,
) -> Vec<Vec<f32>> {
    let mut parts = Vec::new();
    let ident_part = compute_semantic_embedding(module, name, sig, "", &[]);
    parts.push(ident_part);
    if !tags.is_empty() {
        parts.push(compute_semantic_embedding("", "", sig, "", tags));
    }
    for clause in split_semantic_clauses(doc) {
        if !clause.is_empty() {
            parts.push(compute_semantic_embedding("", name, sig, &clause, &[]));
        }
    }
    if let Some(c) = contract {
        let mut contract_doc = format!("{:?}", c.side_effect);
        if let Some((lo, hi)) = c.result_range {
            let _ = write!(contract_doc, " range {lo} {hi}");
        }
        parts.push(compute_semantic_embedding(
            module,
            name,
            sig,
            &contract_doc,
            tags,
        ));
    }
    parts
}

/// Compute per-part behavioral embeddings from `TypedSpecEncoder` parts or regime slices.
pub fn compute_behavioral_part_embeddings(
    arity: usize,
    probes: &[Vec<i32>],
    outputs: &[i32],
    encoder: Option<&TypedSpecEncoder>,
) -> Result<Vec<Vec<f32>>> {
    if probes.is_empty() || probes.len() != outputs.len() {
        return Ok(Vec::new());
    }
    if let Some(enc) = encoder.filter(|_| arity <= MAX_TOKEN_PARAMS) {
        let refs: Vec<(&[i32], i32)> = probes
            .iter()
            .zip(outputs.iter().copied())
            .map(|(a, y)| (a.as_slice(), y))
            .collect();
        let mut parts = encode_i32_cases_typed(enc, arity, &refs)?.parts;
        for p in &mut parts {
            l2_normalize(p);
        }
        return Ok(parts);
    }
    let n = probes.len();
    let n_groups = n.clamp(1, 3);
    let mut parts = Vec::with_capacity(n_groups);
    for g in 0..n_groups {
        let lo = g * n / n_groups;
        let hi = ((g + 1) * n / n_groups).max(lo + 1).min(n);
        parts.push(fallback_behavioral_projection(
            arity,
            &probes[lo..hi],
            &outputs[lo..hi],
        ));
    }
    Ok(parts)
}

fn fallback_behavioral_projection(arity: usize, probes: &[Vec<i32>], outputs: &[i32]) -> Vec<f32> {
    let mut z = vec![0.0f32; EMBEDDING_DIM];
    z[arity % 8] += 1.0;
    for (idx, (args, &y)) in probes.iter().zip(outputs.iter()).enumerate() {
        let sign = match y.cmp(&0) {
            std::cmp::Ordering::Greater => 1.0,
            std::cmp::Ordering::Less => -1.0,
            std::cmp::Ordering::Equal => 0.0,
        };
        let mag = ((i64::from(y).abs() as f64).ln_1p() / 22.0) as f32;
        let base = (idx * 15) % (EMBEDDING_DIM - 16);
        z[base] += sign;
        z[base + 1] += mag;
        if let Some(&a) = args.first() {
            if y == a {
                z[240] += 0.5;
            }
            if y >= 0 && a < 0 {
                z[241] += 0.5;
            }
        }
        for b in 0..8 {
            z[(base + 2 + b) % EMBEDDING_DIM] += (((y >> b) & 1) as f32) - 0.5;
        }
    }
    l2_normalize(&mut z);
    z
}

fn fnv1a_64(bytes: &[u8]) -> u64 {
    let mut h = 0xcbf2_9ce4_8422_2325u64;
    for &b in bytes {
        h ^= u64::from(b);
        h = h.wrapping_mul(0x0000_0100_0000_01b3);
    }
    h
}

fn add_hashed_feature(vec: &mut [f32], prefix: &[u8], token: &str, weight: f32) {
    let mut buf = Vec::with_capacity(prefix.len() + 1 + token.len());
    buf.extend_from_slice(prefix);
    buf.push(b':');
    buf.extend_from_slice(token.as_bytes());
    let h1 = fnv1a_64(&buf);
    let h2 = h1.rotate_left(29) ^ 0x9e37_79b9_7f4a_7c15;
    let idx1 = (h1 as usize) % vec.len();
    let idx2 = (h2 as usize) % vec.len();
    let s1 = if (h1 >> 63) == 0 { 1.0 } else { -1.0 };
    let s2 = if (h2 >> 63) == 0 { 1.0 } else { -1.0 };
    vec[idx1] += s1 * weight;
    vec[idx2] += s2 * (0.5 * weight);
}

pub fn tokenize_identifier_or_text(raw: &str) -> Vec<String> {
    let mut out = Vec::new();
    let mut cur = String::new();
    let push_cur = |buf: &mut String, dest: &mut Vec<String>| {
        if !buf.is_empty() {
            dest.push(buf.to_ascii_lowercase());
            buf.clear();
        }
    };
    let mut prev_lower = false;
    for ch in raw.chars() {
        if !ch.is_ascii_alphanumeric() {
            push_cur(&mut cur, &mut out);
            prev_lower = false;
            continue;
        }
        if prev_lower && ch.is_ascii_uppercase() {
            push_cur(&mut cur, &mut out);
        }
        cur.push(ch);
        prev_lower = ch.is_ascii_lowercase();
    }
    push_cur(&mut cur, &mut out);
    out
}

/// Project function identifier, module namespace, signature, doc string, and tags into a
/// normalized 256-dim semantic latent vector (for text/intent → symbol retrieval).
pub fn compute_semantic_embedding(
    module: &str,
    name: &str,
    sig: &FuncSig,
    doc: &str,
    tags: &[String],
) -> Vec<f32> {
    let mut vec = vec![0.0f32; EMBEDDING_DIM];

    for tok in tokenize_identifier_or_text(name) {
        add_hashed_feature(&mut vec, b"name", &tok, 3.0);
        let bytes = tok.as_bytes();
        if bytes.len() >= 3 {
            for win in bytes.windows(3) {
                if let Ok(gram) = std::str::from_utf8(win) {
                    add_hashed_feature(&mut vec, b"tri", gram, 0.8);
                }
            }
        }
    }
    for tok in tokenize_identifier_or_text(module) {
        add_hashed_feature(&mut vec, b"mod", &tok, 1.8);
    }
    for tag in tags {
        for tok in tokenize_identifier_or_text(tag) {
            add_hashed_feature(&mut vec, b"tag", &tok, 2.2);
        }
    }
    for tok in tokenize_identifier_or_text(doc) {
        if tok.len() >= 2 {
            add_hashed_feature(&mut vec, b"doc", &tok, 1.0);
        }
    }
    let arity_tag = format!("arity_{}", sig.params.len());
    add_hashed_feature(&mut vec, b"sig", &arity_tag, 0.6);

    l2_normalize(&mut vec);
    vec
}

/// Project a natural-language capability query into the same 256-dim semantic space.
pub fn encode_query_semantic(query: &str) -> Vec<f32> {
    let mut vec = vec![0.0f32; EMBEDDING_DIM];
    for tok in tokenize_identifier_or_text(query) {
        add_hashed_feature(&mut vec, b"name", &tok, 2.0);
        add_hashed_feature(&mut vec, b"tag", &tok, 1.6);
        add_hashed_feature(&mut vec, b"mod", &tok, 1.1);
        add_hashed_feature(&mut vec, b"doc", &tok, 1.2);
        let bytes = tok.as_bytes();
        if bytes.len() >= 3 {
            for win in bytes.windows(3) {
                if let Ok(gram) = std::str::from_utf8(win) {
                    add_hashed_feature(&mut vec, b"tri", gram, 0.65);
                }
            }
        }
    }
    l2_normalize(&mut vec);
    vec
}
