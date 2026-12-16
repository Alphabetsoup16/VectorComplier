//! Dual behavioral + semantic latent projections into R^256 for external functions.

use anyhow::Result;
use vc_bridge::{SafetensorsSpecEncoder, EMBEDDING_DIM};
use vc_ir::tokens::MAX_TOKEN_PARAMS;
use vc_ir::{FuncSig, ValType};
use vc_verify::HostRegistry;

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
/// `R^256` using `SpecEncoderV2` (or deterministic fallback behavioral projection if no
/// `.safetensors` encoder checkpoint is available).
pub fn compute_behavioral_embedding(
    registry: &HostRegistry,
    module: &str,
    name: &str,
    sig: &FuncSig,
    encoder: Option<&SafetensorsSpecEncoder>,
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
        let mut raw = enc.encode_cases(arity, &refs)?;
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
    encoder: Option<&SafetensorsSpecEncoder>,
) -> Result<Vec<f32>> {
    if let Some(enc) = encoder.filter(|_| num_params <= MAX_TOKEN_PARAMS) {
        let mut raw = enc.encode_cases(num_params, cases)?;
        l2_normalize(&mut raw);
        return Ok(raw);
    }
    let probes: Vec<Vec<i32>> = cases.iter().map(|(a, _)| a.to_vec()).collect();
    let outputs: Vec<i32> = cases.iter().map(|(_, y)| *y).collect();
    Ok(fallback_behavioral_projection(
        num_params, &probes, &outputs,
    ))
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
