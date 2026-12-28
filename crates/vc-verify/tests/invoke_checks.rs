//! Integration checks for Wasm loading, arity/export, fuel traps, policy, and wall-clock limits.

use vc_verify::{
    invoke_i32_return, CompileLimits, CompiledComponent, CompiledModule, Limits, MemoryReadOffset,
    WasmPolicy, WasmScalar, MAX_WASM_BYTES,
};

fn limits(fuel: u64) -> Limits {
    Limits {
        fuel,
        max_wall_ms: None,
    }
}

#[allow(clippy::expect_used)]
fn wasm_run_returns_i32() -> Vec<u8> {
    wat::parse_str(
        r#"
        (module
          (func $run (export "run") (param i32 i32) (result i32)
            (local.get 0)
            (local.get 1)
            (i32.add))
        )"#,
    )
    .expect("wat")
}

#[test]
fn invoke_session_matches_one_shot() {
    let wasm = wasm_run_returns_i32();
    let cmp = CompiledModule::new(&wasm).expect("compile");
    let limits = limits(100_000);
    let mut session = cmp.prepare_invoke("run").expect("prepare");
    let a = session
        .invoke_i32_return(&[2, 40], limits)
        .expect("session invoke");
    let b = invoke_i32_return(&wasm, "run", &[2, 40], limits).expect("one shot");
    assert_eq!(a, b);
}

#[test]
fn stateless_session_recovers_after_invalid_calls_and_traps() {
    let wasm = wat::parse_str(
        "(module (func (export \"run\") (param i32) (result i32)
          i32.const 42 local.get 0 i32.div_s))",
    )
    .expect("wat");
    let compiled = CompiledModule::new(&wasm).expect("compile");
    let budget = limits(100);
    let fresh = compiled
        .invoke_i32_return_with_fuel_used("run", &[2], budget, None)
        .expect("fresh call");
    let mut session = compiled.prepare_stateless_invoke("run").expect("session");
    for (args, row_budget, expected_error) in [
        (&[0][..], budget, "wasm invoke trapped"),
        (&[][..], budget, "arity mismatch"),
        (&[2][..], limits(0), "wasm invoke trapped"),
    ] {
        let err = session
            .invoke_i32_return_with_fuel_used(args, row_budget)
            .unwrap_err();
        assert!(err.to_string().contains(expected_error), "{err}");
        assert_eq!(
            session
                .invoke_i32_return_with_fuel_used(&[2], budget)
                .expect("next row"),
            fresh
        );
    }
}

#[test]
fn stateless_session_rejects_state_and_capability_policies() {
    for (declaration, policy) in [
        (
            "(memory 1)",
            WasmPolicy {
                allow_memory: true,
                ..WasmPolicy::default()
            },
        ),
        (
            "(table 1 funcref)",
            WasmPolicy {
                allow_tables: true,
                ..WasmPolicy::default()
            },
        ),
        (
            "(import \"host\" \"call\" (func))",
            WasmPolicy {
                allow_imports: true,
                ..WasmPolicy::default()
            },
        ),
    ] {
        let wasm = wat::parse_str(format!(
            "(module {declaration} (func (export \"run\") (result i32) i32.const 1))"
        ))
        .expect("wat");
        let compiled = CompiledModule::new_with_policy(&wasm, policy, CompileLimits::UNBOUNDED)
            .expect("compile");
        assert!(compiled.prepare_stateless_invoke("run").is_none());
    }
}

#[test]
fn compile_wall_clock_zero_ms_rejects() {
    let wasm = wasm_run_returns_i32();
    let err = CompiledModule::new_with_policy(
        &wasm,
        WasmPolicy::default(),
        CompileLimits {
            max_wall_ms: Some(0),
        },
    )
    .err()
    .expect("zero-ms compile budget should time out");
    assert!(
        format!("{err}").contains("compile exceeded wall-clock"),
        "{err}"
    );
}

#[test]
fn compile_default_wall_ms_accepts_small_module() {
    let wasm = wasm_run_returns_i32();
    CompiledModule::new(&wasm).expect("default 30s compile budget should accept small module");
}

#[test]
fn compiled_reuse_matches_one_shot() {
    let wasm = wasm_run_returns_i32();
    let cmp = CompiledModule::new(&wasm).expect("compile");
    let a = cmp
        .invoke_i32_return("run", &[2, 40], limits(100_000))
        .expect("invoke reuse");
    let b = invoke_i32_return(&wasm, "run", &[2, 40], limits(100_000)).expect("one shot");
    assert_eq!(a, b);
}

#[test]
fn missing_export_errors() {
    let wasm = wat::parse_str("(module (func (export \"other\") (result i32) (i32.const 0)))")
        .expect("wat");
    let err = invoke_i32_return(&wasm, "run", &[], limits(10_000)).unwrap_err();
    assert!(format!("{err}").contains("missing export"), "{}", err);
}

#[test]
fn arity_mismatch_errors() {
    let wasm = wasm_run_returns_i32();
    let err = invoke_i32_return(&wasm, "run", &[1], limits(10_000)).unwrap_err();
    assert!(format!("{err}").contains("arity"), "{}", err);
}

#[test]
fn zero_fuel_returns_error() {
    let wasm = wat::parse_str(r#"(module (func (export "run") (result i32) (i32.const 7)))"#)
        .expect("wat");
    assert!(
        invoke_i32_return(&wasm, "run", &[], limits(0)).is_err(),
        "zero fuel should prevent successful execution"
    );
}

#[test]
fn oversize_module_rejected() {
    let big = vec![0u8; MAX_WASM_BYTES + 1];
    assert!(
        CompiledModule::new(&big).is_err(),
        "oversized wasm accepted"
    );
}

#[test]
fn module_with_import_rejected() {
    let wasm = wat::parse_str(
        r#"
        (module
          (import "env" "noop" (func))
          (func (export "run") (result i32) (i32.const 0))
        )"#,
    )
    .expect("wat");

    let Err(err) = CompiledModule::new(&wasm) else {
        panic!("import module should be rejected");
    };
    assert!(
        format!("{err}").contains("imports not allowed"),
        "unexpected error: {err}"
    );
}

#[test]
fn module_with_memory_rejected() {
    let wasm = wat::parse_str(
        r#"
        (module
          (memory 1)
          (func (export "run") (result i32) (i32.const 0))
        )"#,
    )
    .expect("wat");

    let Err(err) = CompiledModule::new(&wasm) else {
        panic!("memory module should be rejected");
    };
    assert!(
        format!("{err}").contains("memories not allowed"),
        "unexpected error: {err}"
    );
}

#[test]
fn module_with_table_rejected() {
    let wasm = wat::parse_str(
        r#"
        (module
          (table 1 funcref)
          (func (export "run") (result i32) (i32.const 0))
        )"#,
    )
    .expect("wat");

    let Err(err) = CompiledModule::new(&wasm) else {
        panic!("table module should be rejected");
    };
    assert!(
        format!("{err}").contains("tables not allowed"),
        "unexpected error: {err}"
    );
}

#[test]
fn module_with_start_rejected() {
    let wasm = wat::parse_str(
        r#"
        (module
          (func $start)
          (start $start)
          (func (export "run") (result i32) (i32.const 0))
        )"#,
    )
    .expect("wat");

    let Err(err) = CompiledModule::new(&wasm) else {
        panic!("start module should be rejected");
    };
    assert!(
        format!("{err}").contains("start function not allowed"),
        "unexpected error: {err}"
    );
}

#[test]
fn module_with_global_rejected() {
    let wasm = wat::parse_str(
        r#"
        (module
          (global i32 (i32.const 0))
          (func (export "run") (result i32)
            (i32.const 0)))
        "#,
    )
    .expect("wat");

    let Err(err) = CompiledModule::new(&wasm) else {
        panic!("global module should be rejected");
    };
    assert!(
        format!("{err}").contains("globals not allowed"),
        "unexpected error: {err}"
    );
}

#[test]
fn module_with_element_segment_rejected() {
    let wasm = wat::parse_str(
        r#"
        (module
          (table 1 funcref)
          (elem (i32.const 0) 0)
          (func (export "run") (result i32) (i32.const 0))
        )"#,
    )
    .expect("wat");

    let Err(err) = CompiledModule::new_with_policy(
        &wasm,
        WasmPolicy {
            allow_tables: true,
            ..WasmPolicy::default()
        },
        CompileLimits::default(),
    ) else {
        panic!("element segment module should be rejected");
    };
    assert!(
        format!("{err}").contains("element segments not allowed"),
        "unexpected error: {err}"
    );
}

#[test]
fn module_with_data_segment_rejected() {
    let wasm = wat::parse_str(
        r#"
        (module
          (data "x")
          (func (export "run") (result i32)
            (i32.const 0)))
        "#,
    )
    .expect("wat");

    let Err(err) = CompiledModule::new(&wasm) else {
        panic!("data segment module should be rejected");
    };
    assert!(
        format!("{err}").contains("data segments not allowed"),
        "unexpected error: {err}"
    );
}

#[test]
fn wasm_component_encoding_rejected() {
    let wasm: Vec<u8> = vec![
        0x00, 0x61, 0x73, 0x6d, // `\0asm`
        0x0d, 0x00, // component version
        0x01, 0x00, // component kind
    ];
    let Err(err) = CompiledModule::new(&wasm) else {
        panic!("component wasm should be rejected");
    };
    let msg = format!("{err}");
    assert!(
        msg.contains("only core WebAssembly") || msg.contains("encoding"),
        "unexpected error: {msg}"
    );
}

#[test]
fn invoke_session_wall_clock_timeout_on_infinite_loop() {
    let wasm = wat::parse_str(
        r#"
        (module
          (func (export "run") (result i32)
            (loop (br 0))
            unreachable)
        )"#,
    )
    .expect("wat");

    let cmp = CompiledModule::new(&wasm).expect("compile");
    let mut session = cmp.prepare_invoke("run").expect("prepare");
    let err = session
        .invoke_i32_return(
            &[],
            Limits {
                fuel: u64::MAX,
                max_wall_ms: Some(200),
            },
        )
        .unwrap_err();

    assert!(
        format!("{err}").contains("wall-clock timeout"),
        "unexpected error: {err}"
    );
}

#[test]
fn wall_clock_timeout_on_infinite_loop() {
    let wasm = wat::parse_str(
        r#"
        (module
          (func (export "run") (result i32)
            (loop (br 0))
            unreachable)
        )"#,
    )
    .expect("wat");

    let cmp = CompiledModule::new(&wasm).expect("compile");
    let err = cmp
        .invoke_i32_return(
            "run",
            &[],
            Limits {
                fuel: u64::MAX,
                max_wall_ms: Some(200),
            },
        )
        .unwrap_err();

    assert!(
        format!("{err}").contains("wall-clock timeout"),
        "unexpected error: {err}"
    );
}

#[test]
fn wall_clock_interrupts_core_and_component_both_orders_and_concurrently() {
    // Each order must run in a fresh process so only its first invocation initializes the ticker.
    const FIRST_ENGINE: &str = "VC_TEST_FIRST_WATCHDOG_ENGINE";
    let Ok(first) = std::env::var(FIRST_ENGINE) else {
        for first in ["core", "component"] {
            let run = std::process::Command::new(std::env::current_exe().expect("test executable"))
                .args([
                    "--exact",
                    "wall_clock_interrupts_core_and_component_both_orders_and_concurrently",
                    "--nocapture",
                ])
                .env(FIRST_ENGINE, first)
                .output()
                .expect("run mixed-engine test in fresh process");
            assert!(
                run.status.success(),
                "{first} first: {}{}",
                String::from_utf8_lossy(&run.stdout),
                String::from_utf8_lossy(&run.stderr)
            );
        }
        return;
    };

    let body = r#"(func (export "run") (result i32) (loop (br 0)) unreachable)"#;
    let core = format!("(module {body})");
    let component = format!(
        r#"(component
             (core module $guest {body})
             (core instance $instance (instantiate $guest))
             (func (export "run") (result s32) (canon lift (core func $instance "run"))))"#,
    );
    let core = CompiledModule::new(&wat::parse_str(core).expect("core WAT")).expect("compile core");
    let component = CompiledComponent::new(&wat::parse_str(component).expect("component WAT"))
        .expect("compile component");
    let wall_limits = Limits {
        fuel: 1_000_000_000,
        max_wall_ms: Some(20),
    };
    let assert_core = || {
        let err = core.invoke_i32_return("run", &[], wall_limits).unwrap_err();
        assert!(format!("{err:#}").contains("wall-clock timeout"), "{err:#}");
    };
    let assert_component = || {
        let err = component.invoke("run", &[], wall_limits).unwrap_err();
        assert!(
            format!("{err:#}").contains("wasm trap: interrupt"),
            "{err:#}"
        );
    };
    if first == "core" {
        assert_core();
        assert_component();
    } else {
        assert_component();
        assert_core();
    }

    let start = std::sync::Barrier::new(2);
    std::thread::scope(|scope| {
        let worker = scope.spawn(|| {
            start.wait();
            assert_core();
        });
        start.wait();
        assert_component();
        worker.join().expect("core watchdog");
    });

    let fuel_limits = Limits {
        fuel: 100,
        max_wall_ms: Some(60_000),
    };
    for err in [
        core.invoke_i32_return("run", &[], fuel_limits).unwrap_err(),
        component.invoke("run", &[], fuel_limits).unwrap_err(),
    ] {
        assert!(format!("{err:#}").contains("all fuel consumed"), "{err:#}");
    }
}

#[test]
fn memory_readback_observes_growth_and_keeps_length_bounds() {
    const PAGE: usize = 65_536;
    let wasm = wat::parse_str(
        r#"(module
            (memory (export "memory") 1 2)
            (func (export "run") (result i32) (local $ptr i32)
                (local.set $ptr (i32.shl (memory.grow (i32.const 1)) (i32.const 16)))
                (i32.store8 (local.get $ptr) (i32.const 42))
                (local.get $ptr)))"#,
    )
    .expect("WAT with memory growth");
    let module = CompiledModule::new_with_policy(
        &wasm,
        WasmPolicy {
            allow_memory: true,
            ..WasmPolicy::default()
        },
        CompileLimits::default(),
    )
    .expect("compile memory module");
    let read = |offset, len| {
        let (value, _, bytes) = module
            .invoke_scalar_with_memory_readback_at(
                "run",
                &[],
                &[7],
                offset,
                len,
                Limits::default(),
                None,
            )
            .expect("invoke with memory readback");
        assert_eq!(value, WasmScalar::I32(65_536));
        bytes
    };

    assert_eq!(read(MemoryReadOffset::Fixed(PAGE), 1), [42]);
    assert_eq!(read(MemoryReadOffset::FromResultI32, 2), [42, 0]);
    let prefix = read(MemoryReadOffset::Fixed(0), PAGE + 1);
    assert_eq!(prefix.len(), PAGE + 1);
    assert_eq!(prefix[0], 7);
    assert_eq!(prefix[PAGE], 42);
    assert_eq!(read(MemoryReadOffset::Fixed(0), 0), [7]);
    assert_eq!(read(MemoryReadOffset::Fixed(2 * PAGE - 1), usize::MAX), [0]);
    assert_eq!(read(MemoryReadOffset::Fixed(2 * PAGE), 1), Vec::<u8>::new());
}
