#![allow(clippy::expect_used, clippy::unwrap_used)]

use std::fs;
use std::path::PathBuf;
use std::time::Instant;

use base64::{engine::general_purpose::STANDARD as BASE64_STD, Engine as _};
use serde_json::{json, Value};
use vc_ir::Module;
use vc_lower_wasm::lower_module;
use vc_manifold::ops::{ManifoldConfig, ManifoldEngine};
use vc_verify::{CompileLimits, CompiledModule, Limits, WasmPolicy, WasmScalar};

fn pack_i32_le(xs: &[i32]) -> Vec<u8> {
    let mut out = Vec::with_capacity(xs.len() * 4);
    for &x in xs {
        out.extend_from_slice(&x.to_le_bytes());
    }
    out
}

fn pack_f32_le(xs: &[f32]) -> Vec<u8> {
    let mut out = Vec::with_capacity(xs.len() * 4);
    for &x in xs {
        out.extend_from_slice(&x.to_le_bytes());
    }
    out
}

fn unpack_i32_le(bytes: &[u8]) -> Vec<i32> {
    bytes
        .as_chunks::<4>()
        .0
        .iter()
        .copied()
        .map(i32::from_le_bytes)
        .collect()
}

fn unpack_f32_le(bytes: &[u8]) -> Vec<f32> {
    bytes
        .as_chunks::<4>()
        .0
        .iter()
        .copied()
        .map(f32::from_le_bytes)
        .collect()
}

fn build_inputs_and_args(
    id: &str,
    len: usize,
    dst_offset: Option<usize>,
) -> (Vec<u8>, Vec<WasmScalar>, usize) {
    let stride_bytes = len.max(1) * 4;
    let a_ptr = 0usize;
    let b_ptr = stride_bytes;
    let dst_ptr = dst_offset.unwrap_or(stride_bytes * 2);
    let mem_size = (a_ptr + stride_bytes)
        .max(b_ptr + stride_bytes)
        .max(dst_ptr + stride_bytes)
        .max(16);
    let mut mem = vec![0u8; mem_size];

    let f32_a: Vec<f32> = (0..len).map(|i| ((i % 19) as f32 - 9.0) * 0.25).collect();
    let f32_b: Vec<f32> = (0..len).map(|i| ((i % 11) as f32 - 5.0) * 0.5).collect();
    let i32_a: Vec<i32> = (0..len).map(|i| (i as i32) * 3 - 25).collect();
    let i32_b: Vec<i32> = (0..len).map(|i| (i as i32) * 7 + 11).collect();

    let args = match id {
        "f32_vec_add" => {
            mem[a_ptr..a_ptr + len * 4].copy_from_slice(&pack_f32_le(&f32_a));
            mem[b_ptr..b_ptr + len * 4].copy_from_slice(&pack_f32_le(&f32_b));
            vec![
                WasmScalar::I32(a_ptr as i32),
                WasmScalar::I32(b_ptr as i32),
                WasmScalar::I32(dst_ptr as i32),
                WasmScalar::I32(len as i32),
            ]
        }
        "f32_saxpy" => {
            mem[a_ptr..a_ptr + len * 4].copy_from_slice(&pack_f32_le(&f32_a));
            mem[b_ptr..b_ptr + len * 4].copy_from_slice(&pack_f32_le(&f32_b));
            vec![
                WasmScalar::I32(a_ptr as i32),
                WasmScalar::I32(b_ptr as i32),
                WasmScalar::I32(dst_ptr as i32),
                WasmScalar::I32(len as i32),
                WasmScalar::F32(2.5),
            ]
        }
        "f32_relu" => {
            mem[a_ptr..a_ptr + len * 4].copy_from_slice(&pack_f32_le(&f32_a));
            let d = dst_offset.unwrap_or(stride_bytes);
            if d + len * 4 > mem.len() {
                mem.resize(d + len * 4, 0);
            }
            vec![
                WasmScalar::I32(a_ptr as i32),
                WasmScalar::I32(d as i32),
                WasmScalar::I32(len as i32),
            ]
        }
        "f32_scale_bias" => {
            mem[a_ptr..a_ptr + len * 4].copy_from_slice(&pack_f32_le(&f32_a));
            let d = dst_offset.unwrap_or(stride_bytes);
            if d + len * 4 > mem.len() {
                mem.resize(d + len * 4, 0);
            }
            vec![
                WasmScalar::I32(a_ptr as i32),
                WasmScalar::I32(d as i32),
                WasmScalar::I32(len as i32),
                WasmScalar::F32(1.5),
                WasmScalar::F32(-0.75),
            ]
        }
        "i32_vec_add" => {
            mem[a_ptr..a_ptr + len * 4].copy_from_slice(&pack_i32_le(&i32_a));
            mem[b_ptr..b_ptr + len * 4].copy_from_slice(&pack_i32_le(&i32_b));
            vec![
                WasmScalar::I32(a_ptr as i32),
                WasmScalar::I32(b_ptr as i32),
                WasmScalar::I32(dst_ptr as i32),
                WasmScalar::I32(len as i32),
            ]
        }
        "i32_xor_mask" => {
            mem[a_ptr..a_ptr + len * 4].copy_from_slice(&pack_i32_le(&i32_a));
            let d = dst_offset.unwrap_or(stride_bytes);
            if d + len * 4 > mem.len() {
                mem.resize(d + len * 4, 0);
            }
            vec![
                WasmScalar::I32(a_ptr as i32),
                WasmScalar::I32(d as i32),
                WasmScalar::I32(len as i32),
                WasmScalar::I32(0x5a5a_1234),
            ]
        }
        "i32_dot_product" => {
            mem[a_ptr..a_ptr + len * 4].copy_from_slice(&pack_i32_le(&i32_a));
            mem[b_ptr..b_ptr + len * 4].copy_from_slice(&pack_i32_le(&i32_b));
            vec![
                WasmScalar::I32(a_ptr as i32),
                WasmScalar::I32(b_ptr as i32),
                WasmScalar::I32(len as i32),
            ]
        }
        "f32_dot_product" => {
            mem[a_ptr..a_ptr + len * 4].copy_from_slice(&pack_f32_le(&f32_a));
            mem[b_ptr..b_ptr + len * 4].copy_from_slice(&pack_f32_le(&f32_b));
            vec![
                WasmScalar::I32(a_ptr as i32),
                WasmScalar::I32(b_ptr as i32),
                WasmScalar::I32(len as i32),
            ]
        }
        other => panic!("unknown kernel `{other}`"),
    };

    let read_off = match id {
        "f32_relu" | "f32_scale_bias" | "i32_xor_mask" => dst_offset.unwrap_or(stride_bytes),
        "f32_vec_add" | "f32_saxpy" | "i32_vec_add" => dst_ptr,
        _ => 0,
    };
    (mem, args, read_off)
}

#[test]
fn simd_gpu_bench_v1_all_8_kernels_parity_aliasing_and_shaders() {
    let root = PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../..");
    let suite_path = root.join("benchmarks/simd_gpu_bench_v1/suite.json");
    let raw = fs::read_to_string(&suite_path).expect("read SimdGpuBench_v1 suite");
    let suite: Value = serde_json::from_str(&raw).expect("parse SimdGpuBench_v1 suite");
    let kernels = suite["kernels"].as_array().expect("kernels array");
    assert_eq!(kernels.len(), 8, "expected 8 SimdGpuBench_v1 kernels");

    let engine = ManifoldEngine::new(ManifoldConfig::default());
    let policy = WasmPolicy {
        allow_imports: false,
        allow_memory: true,
        allow_tables: false,
    };
    let edge_lens = [0usize, 1, 3, 4, 5, 15, 16, 63, 64, 1024];
    let lim = Limits {
        fuel: 10_000_000,
        max_wall_ms: Some(5_000),
    };
    let mut results = Vec::with_capacity(kernels.len());
    let mut aliasing_checks = 0usize;

    for k in kernels {
        let id = k["id"].as_str().expect("id");
        let kind = k["kind"].as_str().expect("kind");
        let elem = k["elem_type"].as_str().expect("elem_type");
        let ir_mod: Module = serde_json::from_value(k["ir"].clone()).expect("parse ir");

        let scalar_wasm = lower_module(&ir_mod).expect("lower scalar wasm");
        let simd_out = engine
            .execute(
                "manifold_link",
                json!({
                    "action": "emit_simd",
                    "ir": k["ir"],
                    "verify_simd": true,
                }),
            )
            .unwrap_or_else(|e| panic!("emit_simd `{id}` failed: {e:?}"));
        assert_eq!(
            simd_out.structured["vectorized"],
            json!(true),
            "kernel `{id}` was not vectorized!"
        );
        assert_eq!(simd_out.structured["lanes"], json!(4));
        let simd_wasm = BASE64_STD
            .decode(simd_out.structured["wasm_b64"].as_str().expect("wasm_b64"))
            .expect("decode simd wasm");

        let cm_scalar =
            CompiledModule::new_with_policy(&scalar_wasm, policy, CompileLimits::default())
                .expect("compile scalar");
        let cm_simd = CompiledModule::new_with_policy(&simd_wasm, policy, CompileLimits::default())
            .expect("compile simd");

        // Edge-length parity checks.
        for &n in &edge_lens {
            let (init_mem, args, read_off) = build_inputs_and_args(id, n, None);
            let read_len = if kind == "map" { n * 4 } else { 0 };
            let (vs, _, ms) = cm_scalar
                .invoke_scalar_with_memory_readback_at(
                    id,
                    &args,
                    &init_mem,
                    vc_verify::MemoryReadOffset::Fixed(read_off),
                    read_len,
                    lim,
                    None,
                )
                .expect("scalar exec");
            let (vv, _, mv) = cm_simd
                .invoke_scalar_with_memory_readback_at(
                    id,
                    &args,
                    &init_mem,
                    vc_verify::MemoryReadOffset::Fixed(read_off),
                    read_len,
                    lim,
                    None,
                )
                .expect("simd exec");

            if kind == "map" {
                if elem == "f32" {
                    let a = unpack_f32_le(&ms);
                    let b = unpack_f32_le(&mv);
                    assert_eq!(a.len(), b.len());
                    for (i, (x, y)) in a.iter().zip(b.iter()).enumerate() {
                        assert!(
                            (x - y).abs() <= 1e-5,
                            "`{id}` len={n} idx={i}: scalar={x} simd={y}"
                        );
                    }
                } else {
                    assert_eq!(
                        unpack_i32_le(&ms),
                        unpack_i32_le(&mv),
                        "`{id}` len={n} mismatch"
                    );
                }
            } else {
                match (vs, vv) {
                    (WasmScalar::I32(x), WasmScalar::I32(y)) => {
                        assert_eq!(x, y, "`{id}` len={n} dot mismatch");
                    }
                    (WasmScalar::F32(x), WasmScalar::F32(y)) => {
                        assert!(
                            (x - y).abs() <= 1e-3,
                            "`{id}` len={n} f32 dot mismatch: {x} vs {y}"
                        );
                    }
                    other => panic!("unexpected reduction return {other:?}"),
                }
            }
        }

        // Hostile overlapping-buffer safety check (`dst = src + 4`).
        if matches!(id, "f32_vec_add" | "f32_relu") {
            let n = 32usize;
            let (init_mem, args, read_off) = build_inputs_and_args(id, n, Some(4));
            let (_, _, ms) = cm_scalar
                .invoke_scalar_with_memory_readback_at(
                    id,
                    &args,
                    &init_mem,
                    vc_verify::MemoryReadOffset::Fixed(read_off),
                    n * 4,
                    lim,
                    None,
                )
                .expect("scalar overlap");
            let (_, _, mv) = cm_simd
                .invoke_scalar_with_memory_readback_at(
                    id,
                    &args,
                    &init_mem,
                    vc_verify::MemoryReadOffset::Fixed(read_off),
                    n * 4,
                    lim,
                    None,
                )
                .expect("simd overlap");
            assert_eq!(ms, mv, "aliasing overlap mismatch on `{id}`");
            aliasing_checks += 1;
        }

        // Measure Wasmtime fuel reduction and wall time at N=4096.
        let bench_n = 4096usize;
        let (bench_mem, bench_args, bench_off) = build_inputs_and_args(id, bench_n, None);
        let read_len = if kind == "map" { bench_n * 4 } else { 0 };
        let t_s = Instant::now();
        let (_, scalar_fuel, _) = cm_scalar
            .invoke_scalar_with_memory_readback_at(
                id,
                &bench_args,
                &bench_mem,
                vc_verify::MemoryReadOffset::Fixed(bench_off),
                read_len,
                lim,
                None,
            )
            .expect("scalar bench");
        let scalar_ms = t_s.elapsed().as_secs_f64() * 1000.0;
        let t_v = Instant::now();
        let (_, simd_fuel, _) = cm_simd
            .invoke_scalar_with_memory_readback_at(
                id,
                &bench_args,
                &bench_mem,
                vc_verify::MemoryReadOffset::Fixed(bench_off),
                read_len,
                lim,
                None,
            )
            .expect("simd bench");
        let simd_ms = t_v.elapsed().as_secs_f64() * 1000.0;

        let fuel_ratio = if simd_fuel > 0 {
            (scalar_fuel as f64) / (simd_fuel as f64)
        } else {
            1.0
        };
        assert!(
            fuel_ratio > 2.0,
            "expected >2x Wasmtime fuel reduction on `{id}`, got {fuel_ratio:.2}x ({scalar_fuel} -> {simd_fuel})"
        );

        // Emit & check Metal + WGSL shaders.
        let metal = engine
            .execute(
                "manifold_link",
                json!({ "action": "emit_gpu", "ir": k["ir"], "gpu_target": "metal" }),
            )
            .unwrap_or_else(|e| panic!("emit_gpu metal `{id}` failed: {e:?}"));
        assert!(metal.structured["shader_source"]
            .as_str()
            .expect("metal src")
            .contains("#include <metal_stdlib>"));
        assert!(metal.structured["mlx_kernel_body"]
            .as_str()
            .is_some_and(|s| !s.is_empty()));

        let wgsl = engine
            .execute(
                "manifold_link",
                json!({ "action": "emit_gpu", "ir": k["ir"], "gpu_target": "wgsl" }),
            )
            .unwrap_or_else(|e| panic!("emit_gpu wgsl `{id}` failed: {e:?}"));
        assert!(wgsl.structured["shader_source"]
            .as_str()
            .expect("wgsl src")
            .contains("@compute @workgroup_size(64)"));

        results.push(json!({
            "id": id,
            "kind": kind,
            "elem_type": elem,
            "pattern": simd_out.structured["pattern"],
            "lanes": 4,
            "scalar_wasm_bytes": scalar_wasm.len(),
            "simd_wasm_bytes": simd_wasm.len(),
            "bench_n": bench_n,
            "scalar_fuel": scalar_fuel,
            "simd_fuel": simd_fuel,
            "fuel_speedup_x": (fuel_ratio * 100.0).round() / 100.0,
            "scalar_ms": (scalar_ms * 1000.0).round() / 1000.0,
            "simd_ms": (simd_ms * 1000.0).round() / 1000.0,
            "metal_emitted": true,
            "wgsl_emitted": true,
        }));
    }

    let mean_fuel_speedup: f64 = results
        .iter()
        .filter_map(|r| r["fuel_speedup_x"].as_f64())
        .sum::<f64>()
        / (results.len() as f64);

    let summary = json!({
        "suite": "SimdGpuBench_v1",
        "kernels_passed": results.len(),
        "kernels_total": kernels.len(),
        "edge_lengths_checked": edge_lens,
        "aliasing_checks_passed": aliasing_checks,
        "mean_wasm_simd_fuel_speedup_x": (mean_fuel_speedup * 100.0).round() / 100.0,
        "hf_spend_usd": 0.0,
        "kernels": results,
    });
    let rendered = format!(
        "{}\n",
        serde_json::to_string_pretty(&summary).expect("json")
    );
    if let Some(dir) = std::env::var_os("VC_BENCH_REPORT_DIR") {
        fs::create_dir_all(&dir).expect("create results dir");
        fs::write(
            std::path::PathBuf::from(dir).join("simd_gpu_bench_v1_results.json"),
            rendered,
        )
        .expect("write benchmark report");
    }
}
