//! End-to-end test compiling real `#![no_std]` Rust kernels with `rustc --target wasm32-unknown-unknown`,
//! lifting into Program IR v2, superoptimizing via `egg`, and proving Z3 / Wasmtime equivalence.
#![allow(clippy::expect_used)]

use std::path::{Path, PathBuf};
use std::process::Command;

use vc_lower_wasm::{lift_wasm_function, lower_module};
use vc_refine::{superoptimize_module, EGraphConfig};
use vc_smt::{check_equivalence_with_host, SolverBackend};
use vc_verify::{CompiledModule, Limits, WasmPolicy, WasmScalar};

struct TempDirGuard(PathBuf);

impl TempDirGuard {
    fn new(prefix: &str) -> Self {
        let dir = std::env::temp_dir().join(format!("{prefix}-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).expect("create temp dir");
        Self(dir)
    }

    fn path(&self) -> &Path {
        &self.0
    }
}

impl Drop for TempDirGuard {
    fn drop(&mut self) {
        let _ = std::fs::remove_dir_all(&self.0);
    }
}

fn repo_root() -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../..")
}

fn compile_rustc_kernels_wasm(out_wasm: &Path, opt_level: &str) {
    let kernels_rs = repo_root().join("benchmarks/rustc_wasm/kernels.rs");
    let out = Command::new("rustc")
        .args([
            "--target",
            "wasm32-unknown-unknown",
            "--crate-type",
            "cdylib",
            "-C",
            opt_level,
            "-o",
        ])
        .arg(out_wasm)
        .arg(&kernels_rs)
        .output()
        .expect("invoke rustc");
    assert!(
        out.status.success(),
        "rustc wasm32 compilation failed (is `rustup target add wasm32-unknown-unknown` installed?):\n{}",
        String::from_utf8_lossy(&out.stderr)
    );
}

#[test]
fn lifts_superoptimizes_and_proves_real_rustc_wasm32_kernels() {
    let tmp = TempDirGuard::new("vc-rustc-wasm");
    let wasm_path = tmp.path().join("kernels.wasm");
    let lim = Limits {
        fuel: 50_000,
        max_wall_ms: None,
    };

    for opt_level in ["opt-level=1", "opt-level=2"] {
        compile_rustc_kernels_wasm(&wasm_path, opt_level);
        let raw_wasm = std::fs::read(&wasm_path).expect("read compiled rustc wasm");

        let orig_compiled = CompiledModule::new_with_policy(
            &raw_wasm,
            WasmPolicy {
                allow_memory: true,
                ..WasmPolicy::default()
            },
            vc_verify::CompileLimits::default(),
        )
        .expect("compile raw rustc wasm");

        // 8 pure integer kernels: lift -> superopt -> Z3 equivalence + Wasmtime differential check
        let int_kernels: &[(&str, &[WasmScalar])] = &[
            ("abs_diff_i32", &[WasmScalar::I32(-42), WasmScalar::I32(17)]),
            ("clamp_u8", &[WasmScalar::I32(312)]),
            (
                "branchless_min_i32",
                &[WasmScalar::I32(10), WasmScalar::I32(-7)],
            ),
            (
                "blend_mask_i32",
                &[
                    WasmScalar::I32(0x1234),
                    WasmScalar::I32(0x5678),
                    WasmScalar::I32(1),
                ],
            ),
            ("u32_hash_mix", &[WasmScalar::I32(-123_456_789)]),
            (
                "i64_bit_mix",
                &[WasmScalar::I64(0x1234_5678_9ABC_DEF0), WasmScalar::I64(7)],
            ),
            (
                "masked_shift_mix_i32",
                &[WasmScalar::I32(0x1234_5678), WasmScalar::I32(37)],
            ),
            (
                "redundant_mask_blend_i32",
                &[
                    WasmScalar::I32(0x1234_5678),
                    WasmScalar::I32(-0x5555_5556),
                    WasmScalar::I32(0x0F0F_0F0F),
                ],
            ),
        ];

        for (export, sample_args) in int_kernels {
            let lifted = lift_wasm_function(&raw_wasm, Some(export))
                .unwrap_or_else(|e| panic!("[{opt_level}] lift {export}: {e:#}"));
            assert!(
                lifted.memory_pages.is_none(),
                "[{opt_level}] {export} uses no memory ops and should lift memoryless"
            );
            let rep = superoptimize_module(&lifted, EGraphConfig::default())
                .unwrap_or_else(|e| panic!("[{opt_level}] superopt {export}: {e:#}"));
            assert!(rep.opt_instrs <= rep.orig_instrs);

            let equiv =
                check_equivalence_with_host(&lifted, &rep.module, SolverBackend::Auto, None)
                    .unwrap_or_else(|e| panic!("[{opt_level}] smt {export}: {e:#}"));
            assert!(
                equiv.equivalent && equiv.proven_formal,
                "[{opt_level}] {export} SMT mismatch: {:?}",
                equiv.counterexample
            );

            let opt_wasm = lower_module(&rep.module).expect("re-lower optimized module");
            assert!(
                opt_wasm.len() < raw_wasm.len(),
                "[{opt_level}] {export} standalone opt wasm ({}) not smaller than rustc cdylib ({})",
                opt_wasm.len(),
                raw_wasm.len()
            );
            let opt_compiled = CompiledModule::new(&opt_wasm).expect("compile re-lowered module");
            let got_raw = orig_compiled
                .invoke_scalar_return(export, sample_args, lim)
                .expect("invoke raw export");
            let got_opt = opt_compiled
                .invoke_scalar_return(export, sample_args, lim)
                .expect("invoke opt export");
            assert_eq!(got_raw, got_opt, "[{opt_level}] {export} runtime mismatch");
        }

        // Byte memory kernel: lift -> superopt -> Z3 QF_ABV proof + Wasmtime differential check
        let mem_lifted = lift_wasm_function(&raw_wasm, Some("byte_xor_checksum"))
            .expect("lift byte_xor_checksum");
        assert!(mem_lifted.memory_pages.is_some());
        let mem_rep =
            superoptimize_module(&mem_lifted, EGraphConfig::default()).expect("superopt mem");
        let mem_equiv =
            check_equivalence_with_host(&mem_lifted, &mem_rep.module, SolverBackend::Auto, None)
                .expect("z3 qf_abv mem proof");
        assert!(mem_equiv.equivalent && mem_equiv.proven_formal);

        let mem_opt_wasm = lower_module(&mem_rep.module).expect("lower mem opt");
        let mem_opt_compiled = CompiledModule::new_with_policy(
            &mem_opt_wasm,
            WasmPolicy {
                allow_memory: true,
                ..WasmPolicy::default()
            },
            vc_verify::CompileLimits::default(),
        )
        .expect("compile mem opt");
        let raw_mem = orig_compiled
            .invoke_scalar_with_memory(
                "byte_xor_checksum",
                &[WasmScalar::I32(16), WasmScalar::I32(0x41F2)],
                &[0u8; 64],
                lim,
                None,
            )
            .expect("raw mem invoke");
        let opt_mem = mem_opt_compiled
            .invoke_scalar_with_memory(
                "byte_xor_checksum",
                &[WasmScalar::I32(16), WasmScalar::I32(0x41F2)],
                &[0u8; 64],
                lim,
                None,
            )
            .expect("opt mem invoke");
        assert_eq!(raw_mem.0, opt_mem.0);
        assert_eq!(raw_mem.0, WasmScalar::I32(0x41 ^ 0xF2));

        // Floating-point kernel: lift -> superopt (beats rustc!) -> Z3 QF_FPBV proof + Wasmtime check
        let f32_lifted = lift_wasm_function(&raw_wasm, Some("dsp_soft_clip_f32"))
            .expect("lift dsp_soft_clip_f32");
        let f32_rep =
            superoptimize_module(&f32_lifted, EGraphConfig::default()).expect("superopt f32");
        assert!(
            f32_rep.opt_instrs < f32_rep.orig_instrs,
            "[{opt_level}] expected superopt to shrink dsp_soft_clip_f32 ({} -> {})",
            f32_rep.orig_instrs,
            f32_rep.opt_instrs
        );
        let f32_equiv =
            check_equivalence_with_host(&f32_lifted, &f32_rep.module, SolverBackend::Auto, None)
                .expect("z3 qf_fpbv proof");
        assert!(f32_equiv.equivalent && f32_equiv.proven_formal);

        let f32_opt_wasm = lower_module(&f32_rep.module).expect("lower f32 opt");
        let f32_opt_compiled = CompiledModule::new(&f32_opt_wasm).expect("compile f32 opt");
        for x in [-3.5f32, -0.5, 0.0, 0.75, 4.0] {
            let WasmScalar::F32(y_raw) = orig_compiled
                .invoke_scalar_return("dsp_soft_clip_f32", &[WasmScalar::F32(x)], lim)
                .expect("raw f32")
            else {
                panic!("expected f32");
            };
            let WasmScalar::F32(y_opt) = f32_opt_compiled
                .invoke_scalar_return("dsp_soft_clip_f32", &[WasmScalar::F32(x)], lim)
                .expect("opt f32")
            else {
                panic!("expected f32");
            };
            assert!(
                (y_raw - y_opt).abs() <= 1e-6,
                "[{opt_level}] f32 drift {y_raw} vs {y_opt}"
            );
        }
    }
}
