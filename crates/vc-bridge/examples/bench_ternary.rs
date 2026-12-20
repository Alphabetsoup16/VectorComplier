//! Pure-CPU latency and memory benchmark: packed 1.58-bit `TernaryLinear` vs dense `f32` matvec.

use std::hint::black_box;
use std::time::Instant;

use anyhow::Result;
use vc_bridge::TernaryLinear;

fn dense_matvec(w: &[f32], bias: &[f32], x: &[f32], out: &mut [f32]) {
    let in_f = x.len();
    for (r, ov) in out.iter_mut().enumerate() {
        let row = &w[r * in_f..(r + 1) * in_f];
        let mut s = [0.0f32; 4];
        let (r_chunks, r_rem) = row.as_chunks::<4>();
        let (x_chunks, x_rem) = x.as_chunks::<4>();
        for (rc, xc) in r_chunks.iter().zip(x_chunks.iter()) {
            s[0] += rc[0] * xc[0];
            s[1] += rc[1] * xc[1];
            s[2] += rc[2] * xc[2];
            s[3] += rc[3] * xc[3];
        }
        let mut acc = (s[0] + s[1]) + (s[2] + s[3]);
        for (&rv, &xv) in r_rem.iter().zip(x_rem.iter()) {
            acc += rv * xv;
        }
        *ov = acc + bias[r];
    }
}

fn bench_shape(label: &str, out_f: usize, in_f: usize, iters: usize) -> Result<()> {
    let w: Vec<f32> = (0..(out_f * in_f))
        .map(|i| ((i as f32 * 0.0173).sin()) * 0.2)
        .collect();
    let bias: Vec<f32> = (0..out_f).map(|i| (i as f32) * 0.001).collect();
    let x: Vec<f32> = (0..in_f).map(|i| (i as f32 * 0.031).cos()).collect();
    let tl = TernaryLinear::from_dense_absmean(&w, Some(&bias), out_f, in_f)?;

    let mut out_d = vec![0.0f32; out_f];
    let mut out_t = vec![0.0f32; out_f];
    for _ in 0..20 {
        dense_matvec(black_box(&w), black_box(&bias), black_box(&x), &mut out_d);
        tl.forward_vec(black_box(&x), &mut out_t);
    }

    let mut d_us = Vec::with_capacity(iters);
    let mut t_us = Vec::with_capacity(iters);
    for _ in 0..iters {
        let t0 = Instant::now();
        dense_matvec(black_box(&w), black_box(&bias), black_box(&x), &mut out_d);
        d_us.push(t0.elapsed().as_secs_f64() * 1e6);

        let t1 = Instant::now();
        tl.forward_vec(black_box(&x), &mut out_t);
        t_us.push(t1.elapsed().as_secs_f64() * 1e6);
    }
    d_us.sort_by(f64::total_cmp);
    t_us.sort_by(f64::total_cmp);
    let d_med = d_us[iters / 2];
    let t_med = t_us[iters / 2];
    let dense_bytes = (w.len() + bias.len()) * 4;
    let packed_bytes = tl.packed_bytes();
    println!(
        "{{\"shape\":\"{label}\",\"out\":{out_f},\"in\":{in_f},\"dense_f32_bytes\":{dense_bytes},\"ternary_bytes\":{packed_bytes},\"compression_x\":{:.2},\"dense_p50_us\":{d_med:.2},\"ternary_p50_us\":{t_med:.2},\"speedup_x\":{:.3}}}",
        dense_bytes as f64 / packed_bytes as f64,
        d_med / t_med.max(1e-6),
    );
    Ok(())
}

fn main() -> Result<()> {
    bench_shape("gate_w1_14b", 256, 10240, 200)?;
    bench_shape("drafter_in_proj_14b", 384, 5120, 200)?;
    bench_shape("drafter_fc1_14b", 1536, 384, 200)?;
    bench_shape("drafter_fc2_14b", 384, 1536, 200)?;
    Ok(())
}
