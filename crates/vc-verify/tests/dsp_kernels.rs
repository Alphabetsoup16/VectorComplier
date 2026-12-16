//! Verification of DSP / audio / fixed-loop `.vcir` kernels against exact transfer functions,
//! impulse/step responses, `egg` superoptimization, and Z3 formal equivalence (`q15_gain_sat`).
#![allow(clippy::expect_used)]

use std::path::PathBuf;

use vc_ir::{validate_module, Module};
use vc_lower_wasm::lower_module;
use vc_refine::{canonicalize_module, EGraphConfig};
use vc_smt::{check_equivalence, SolverBackend};
use vc_verify::{CompileLimits, CompiledModule, Limits, WasmPolicy, WasmScalar};

fn repo_root() -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../..")
}

fn load_dsp_kernel(name: &str) -> (Module, Vec<u8>) {
    let path = repo_root().join("benchmarks/dsp").join(name);
    let bytes = std::fs::read(&path).expect("read dsp vcir");
    let module = Module::parse_json_slice(&bytes).expect("parse dsp vcir");
    validate_module(&module).expect("validate dsp vcir");
    let wasm = lower_module(&module).expect("lower dsp wasm");
    (module, wasm)
}

fn mem_policy() -> WasmPolicy {
    WasmPolicy {
        allow_imports: false,
        allow_memory: true,
        allow_tables: false,
    }
}

fn write_f32(mem: &mut [u8], byte_offset: usize, val: f32) {
    mem[byte_offset..byte_offset + 4].copy_from_slice(&val.to_le_bytes());
}

fn read_f32(mem: &[u8], byte_offset: usize) -> f32 {
    let bytes: [u8; 4] = mem[byte_offset..byte_offset + 4]
        .try_into()
        .expect("4-byte f32 slice");
    f32::from_le_bytes(bytes)
}

#[test]
fn all_dsp_kernels_validate_lower_and_superopt() {
    for name in [
        "one_pole_lpf.vcir",
        "biquad_df1.vcir",
        "fir_4tap.vcir",
        "soft_clip.vcir",
        "rms_energy.vcir",
        "q15_gain_sat.vcir",
    ] {
        let (module, wasm) = load_dsp_kernel(name);
        let policy = WasmPolicy {
            allow_imports: false,
            allow_memory: module.memory_pages.is_some(),
            allow_tables: false,
        };
        CompiledModule::new_with_policy(&wasm, policy, CompileLimits::default())
            .unwrap_or_else(|e| panic!("compile {name} failed: {e}"));

        let opt = canonicalize_module(&module, EGraphConfig::default())
            .unwrap_or_else(|e| panic!("canonicalize {name} failed: {e}"));
        validate_module(&opt.module).expect("optimized dsp validates");
        let opt_wasm = lower_module(&opt.module).expect("lower opt dsp");
        CompiledModule::new_with_policy(&opt_wasm, policy, CompileLimits::default())
            .unwrap_or_else(|e| panic!("compile opt {name} failed: {e}"));
    }
}

fn measure_steady_state_magnitude(
    out_mem: &[u8],
    byte_base: usize,
    start: usize,
    end: usize,
    omega: f64,
) -> f64 {
    let mut s_cc = 0.0f64;
    let mut s_cs = 0.0f64;
    let mut s_ss = 0.0f64;
    let mut rhs_c = 0.0f64;
    let mut rhs_s = 0.0f64;
    for i in start..end {
        let y = f64::from(read_f32(out_mem, byte_base + 4 * i));
        let theta = omega * (i as f64);
        let c = theta.cos();
        let s = theta.sin();
        s_cc += c * c;
        s_cs += c * s;
        s_ss += s * s;
        rhs_c += y * c;
        rhs_s += y * s;
    }
    let det = s_cc * s_ss - s_cs * s_cs;
    let a = (rhs_c * s_ss - rhs_s * s_cs) / det;
    let b = (s_cc * rhs_s - s_cs * rhs_c) / det;
    (a * a + b * b).sqrt()
}

#[test]
fn one_pole_lpf_matches_impulse_step_and_frequency_transfer_function() {
    let (_m, wasm) = load_dsp_kernel("one_pole_lpf.vcir");
    let compiled = CompiledModule::new_with_policy(&wasm, mem_policy(), CompileLimits::default())
        .expect("compile one_pole_lpf");
    let lim = Limits {
        fuel: 200_000,
        max_wall_ms: None,
    };
    let alpha = 0.25f32;

    // 1. Impulse response: h[k] = alpha * (1 - alpha)^k
    let mut mem = vec![0u8; 4096];
    write_f32(&mut mem, 0, 1.0);
    let n = 16usize;
    let (_, out_mem) = compiled
        .invoke_scalar_with_memory(
            "run",
            &[WasmScalar::I32(n as i32), WasmScalar::F32(alpha)],
            &mem,
            lim,
            None,
        )
        .expect("run impulse");
    for k in 0..n {
        let got = read_f32(&out_mem, 1024 + 4 * k);
        let expect = alpha * (1.0 - alpha).powi(k as i32);
        assert!(
            (got - expect).abs() < 1e-5,
            "impulse[{k}] mismatch: got={got}, expect={expect}"
        );
    }

    // 2. Steady-state frequency response vs |H(e^{j*w})| = alpha / |1 - (1 - alpha)e^{-j*w}|
    let len = 128usize;
    for &omega in &[0.05f64, 0.25, 0.5, 1.0, 2.0] {
        let mut s_mem = vec![0u8; 4096];
        for i in 0..len {
            write_f32(&mut s_mem, 4 * i, (omega * (i as f64)).sin() as f32);
        }
        let (_, s_out) = compiled
            .invoke_scalar_with_memory(
                "run",
                &[WasmScalar::I32(len as i32), WasmScalar::F32(alpha)],
                &s_mem,
                lim,
                None,
            )
            .expect("run sine");

        // Measure exact steady-state amplitude via 2x2 sinusoidal least-squares fit (zero spectral leakage).
        let measured_mag = measure_steady_state_magnitude(&s_out, 1024, len / 2, len, omega);

        let re = 1.0 - (1.0 - f64::from(alpha)) * omega.cos();
        let im = (1.0 - f64::from(alpha)) * omega.sin();
        let exact_mag = f64::from(alpha) / (re * re + im * im).sqrt();
        assert!(
            (measured_mag - exact_mag).abs() < 1e-4,
            "one-pole |H({omega})| mismatch: got={measured_mag}, exact={exact_mag}"
        );
    }
}

#[test]
fn biquad_df1_matches_butterworth_transfer_function() {
    let (_m, wasm) = load_dsp_kernel("biquad_df1.vcir");
    let compiled = CompiledModule::new_with_policy(&wasm, mem_policy(), CompileLimits::default())
        .expect("compile biquad");
    let lim = Limits {
        fuel: 500_000,
        max_wall_ms: None,
    };

    // Normalized 2nd-order Butterworth LPF at w0 = 0.2 * pi, Q = 1/sqrt(2)
    let w0 = 0.2 * std::f64::consts::PI;
    let q = std::f64::consts::FRAC_1_SQRT_2;
    let alpha_q = w0.sin() / (2.0 * q);
    let cos_w0 = w0.cos();
    let a0 = 1.0 + alpha_q;
    let b0 = ((1.0 - cos_w0) * 0.5 / a0) as f32;
    let b1 = ((1.0 - cos_w0) / a0) as f32;
    let b2 = b0;
    let a1 = (-2.0 * cos_w0 / a0) as f32;
    let a2 = ((1.0 - alpha_q) / a0) as f32;

    let n = 160usize;
    for &omega in &[0.10, 0.20, 0.45, 0.80] {
        let w = omega * std::f64::consts::PI;
        let mut mem = vec![0u8; 4096];
        write_f32(&mut mem, 2048, b0);
        write_f32(&mut mem, 2052, b1);
        write_f32(&mut mem, 2056, b2);
        write_f32(&mut mem, 2060, a1);
        write_f32(&mut mem, 2064, a2);
        for i in 0..n {
            write_f32(&mut mem, 4 * i, (w * (i as f64)).sin() as f32);
        }
        let (_, out_mem) = compiled
            .invoke_scalar_with_memory("run", &[WasmScalar::I32(n as i32)], &mem, lim, None)
            .expect("run biquad");

        let measured_mag = measure_steady_state_magnitude(&out_mem, 1024, n / 2, n, w);

        // Exact H(e^{jw})
        let nr = f64::from(b0) + f64::from(b1) * w.cos() + f64::from(b2) * (2.0 * w).cos();
        let ni = -f64::from(b1) * w.sin() - f64::from(b2) * (2.0 * w).sin();
        let dr = 1.0 + f64::from(a1) * w.cos() + f64::from(a2) * (2.0 * w).cos();
        let di = -f64::from(a1) * w.sin() - f64::from(a2) * (2.0 * w).sin();
        let exact_mag = (nr * nr + ni * ni).sqrt() / (dr * dr + di * di).sqrt();
        assert!(
            (measured_mag - exact_mag).abs() < 1e-4,
            "biquad |H({omega}*pi)| mismatch: got={measured_mag}, exact={exact_mag}"
        );
    }
}

#[test]
fn fir_4tap_soft_clip_rms_and_q15_gain_sat_verified() {
    let lim = Limits {
        fuel: 200_000,
        max_wall_ms: None,
    };

    // 1. 4-tap FIR impulse response check
    let (_fir_m, fir_wasm) = load_dsp_kernel("fir_4tap.vcir");
    let fir_c = CompiledModule::new_with_policy(&fir_wasm, mem_policy(), CompileLimits::default())
        .expect("compile fir_4tap");
    let mut fir_mem = vec![0u8; 4096];
    let taps = [0.1f32, 0.25, 0.4, 0.25];
    for (i, &h) in taps.iter().enumerate() {
        write_f32(&mut fir_mem, 2048 + 4 * i, h);
    }
    write_f32(&mut fir_mem, 16, 1.0); // x[0] = 1.0 (x[-3..-1] at bytes 4..16 are 0.0)
    let (_, fir_out) = fir_c
        .invoke_scalar_with_memory("run", &[WasmScalar::I32(6)], &fir_mem, lim, None)
        .expect("run fir impulse");
    for (k, &h) in taps.iter().enumerate() {
        let got = read_f32(&fir_out, 1024 + 4 * k);
        assert!((got - h).abs() < 1e-6, "fir[{k}] = {got}, expected {h}");
    }
    assert!(read_f32(&fir_out, 1024 + 16).abs() < 1e-6);

    // 2. Soft-clip waveshaper odd symmetry + bounded (-1, 1)
    let (_sc_m, sc_wasm) = load_dsp_kernel("soft_clip.vcir");
    let sc_c = CompiledModule::new(&sc_wasm).expect("compile soft_clip");
    let mut prev = -2.0f32;
    for &x in &[-10.0f32, -2.0, -0.5, 0.0, 0.5, 2.0, 10.0] {
        let WasmScalar::F32(y) = sc_c
            .invoke_scalar_return("run", &[WasmScalar::F32(x)], lim)
            .expect("eval soft_clip")
        else {
            panic!("expected f32");
        };
        assert!(y.abs() < 1.0, "soft_clip({x}) = {y} exceeded (-1,1)");
        assert!(y > prev, "soft_clip not monotonic at {x}");
        prev = y;
    }

    // 3. RMS energy accumulator
    let (_rms_m, rms_wasm) = load_dsp_kernel("rms_energy.vcir");
    let rms_c = CompiledModule::new_with_policy(&rms_wasm, mem_policy(), CompileLimits::default())
        .expect("compile rms");
    let mut rms_mem = vec![0u8; 4096];
    let samples = [1.0f32, -2.0, 3.0, -4.0];
    for (i, &s) in samples.iter().enumerate() {
        write_f32(&mut rms_mem, 4 * i, s);
    }
    let (WasmScalar::F32(got_ms), _) = rms_c
        .invoke_scalar_with_memory(
            "run",
            &[WasmScalar::I32(samples.len() as i32)],
            &rms_mem,
            lim,
            None,
        )
        .expect("run rms")
    else {
        panic!("expected f32 rms");
    };
    let expect_ms = (1.0 + 4.0 + 9.0 + 16.0) / 4.0f32;
    assert!((got_ms - expect_ms).abs() < 1e-5);

    // 4. Q15 saturating gain + egg superopt + Z3 formal equivalence
    let (q15_m, q15_wasm) = load_dsp_kernel("q15_gain_sat.vcir");
    let q15_c = CompiledModule::new(&q15_wasm).expect("compile q15");
    let mut sess = q15_c.prepare_invoke("run").expect("prep q15");
    assert_eq!(
        sess.invoke_i32_return(&[16384, 32768], lim).expect("q15"),
        16384
    );
    assert_eq!(
        sess.invoke_i32_return(&[30000, 65536], lim)
            .expect("q15+sat"),
        32767
    );
    assert_eq!(
        sess.invoke_i32_return(&[-30000, 65536], lim)
            .expect("q15-sat"),
        -32768
    );

    let opt_q15 = canonicalize_module(&q15_m, EGraphConfig::default()).expect("superopt q15");
    let eq = check_equivalence(&q15_m, &opt_q15.module, SolverBackend::Auto).expect("z3 q15");
    assert!(eq.equivalent);
}
