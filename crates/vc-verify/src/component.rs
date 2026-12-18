//! Execute WebAssembly Component Model binaries (`0x00 0x61 0x73 0x6d 0x0d ...`)
//! inside a fuel-metered, epoch-interrupted Wasmtime component sandbox.

use std::sync::OnceLock;

use anyhow::{ensure, Context, Result};
use wasmparser::{Parser, Payload, Validator, WasmFeatures};
use wasmtime::component::{Component, Linker, Val};
use wasmtime::{Config, Engine, Store};

use crate::{configure_store_for_invoke, with_wall_watchdog, Limits, WasmScalar, MAX_WASM_BYTES};

/// Typed Component Model argument values supported for live runtime verification.
#[derive(Clone, Debug, PartialEq)]
pub enum ComponentArg {
    S32(i32),
    S64(i64),
    F32(f32),
    F64(f64),
    ListU8(Vec<u8>),
    ListS32(Vec<i32>),
    ListS64(Vec<i64>),
    ListF32(Vec<f32>),
    String(String),
}

impl ComponentArg {
    fn to_component_val(&self) -> Val {
        match self {
            ComponentArg::S32(v) => Val::S32(*v),
            ComponentArg::S64(v) => Val::S64(*v),
            ComponentArg::F32(v) => Val::Float32(*v),
            ComponentArg::F64(v) => Val::Float64(*v),
            ComponentArg::ListU8(items) => Val::List(items.iter().copied().map(Val::U8).collect()),
            ComponentArg::ListS32(items) => {
                Val::List(items.iter().copied().map(Val::S32).collect())
            }
            ComponentArg::ListS64(items) => {
                Val::List(items.iter().copied().map(Val::S64).collect())
            }
            ComponentArg::ListF32(items) => {
                Val::List(items.iter().copied().map(Val::Float32).collect())
            }
            ComponentArg::String(s) => Val::String(s.clone()),
        }
    }
}

fn scalar_from_component_val(val: &Val) -> Result<WasmScalar> {
    match val {
        Val::S32(v) => Ok(WasmScalar::I32(*v)),
        Val::S64(v) => Ok(WasmScalar::I64(*v)),
        Val::Float32(v) => Ok(WasmScalar::F32(*v)),
        Val::Float64(v) => Ok(WasmScalar::F64(*v)),
        other => anyhow::bail!("unsupported component scalar result: {other:?}"),
    }
}

fn shared_component_engine() -> &'static Engine {
    static ENG: OnceLock<Engine> = OnceLock::new();
    ENG.get_or_init(|| {
        let mut cfg = Config::new();
        cfg.wasm_component_model(true);
        cfg.consume_fuel(true);
        cfg.epoch_interruption(true);
        Engine::new(&cfg).unwrap_or_else(|e| {
            panic!("vc-verify failed to construct shared Wasmtime component Engine: {e:#}")
        })
    })
}

/// Validated, pre-compiled WebAssembly Component Model binary ready for sandboxed invocation.
pub struct CompiledComponent {
    engine: Engine,
    component: Component,
}

impl CompiledComponent {
    /// Validate a Component Model binary (rejecting core modules) and compile via Cranelift.
    pub fn new(bytes: &[u8]) -> Result<Self> {
        ensure!(
            bytes.len() <= MAX_WASM_BYTES,
            "component binary too large ({} bytes, max {})",
            bytes.len(),
            MAX_WASM_BYTES
        );
        let mut saw_component_header = false;
        for payload in Parser::new(0).parse_all(bytes) {
            if let Payload::Version { encoding, .. } = payload? {
                saw_component_header = encoding == wasmparser::Encoding::Component;
                break;
            }
        }
        ensure!(
            saw_component_header,
            "expected a WebAssembly Component Model binary (`0x0d` version header)"
        );

        let mut validator =
            Validator::new_with_features(WasmFeatures::default() | WasmFeatures::COMPONENT_MODEL);
        validator
            .validate_all(bytes)
            .context("component validation failed")?;

        let engine = shared_component_engine().clone();
        let component = Component::from_binary(&engine, bytes)
            .map_err(|e| anyhow::anyhow!("wasmtime Component::from_binary: {e:#}"))?;
        Ok(Self { engine, component })
    }

    /// Instantiate this component with zero host imports and invoke exported `export` under `limits`.
    pub fn invoke(
        &self,
        export: &str,
        args: &[ComponentArg],
        limits: Limits,
    ) -> Result<(WasmScalar, u64)> {
        with_wall_watchdog(&self.engine, limits.max_wall_ms, || {
            let mut store = Store::new(&self.engine, ());
            configure_store_for_invoke(&mut store, limits.fuel, limits.max_wall_ms)?;

            let linker: Linker<()> = Linker::new(&self.engine);
            let instance = linker
                .instantiate(&mut store, &self.component)
                .map_err(|e| anyhow::anyhow!("instantiate component: {e:#}"))?;
            let func = instance
                .get_func(&mut store, export)
                .with_context(|| format!("missing component export `{export}`"))?;

            let fty = func.ty(&store);
            let expected_params = fty.params().len();
            ensure!(
                expected_params == args.len(),
                "component arity mismatch: expects {expected_params} args, got {}",
                args.len()
            );
            let expected_results = fty.results().len();
            ensure!(
                expected_results == 1,
                "component `{export}` must return 1 scalar value (got {expected_results})"
            );

            let comp_args: Vec<Val> = args.iter().map(ComponentArg::to_component_val).collect();
            let mut results = [Val::Bool(false)];
            func.call(&mut store, &comp_args, &mut results)
                .map_err(|e| anyhow::anyhow!("invoke component export `{export}`: {e:#}"))?;

            let rem = store.get_fuel().unwrap_or(0);
            let used = limits.fuel.saturating_sub(rem);
            let scalar = scalar_from_component_val(&results[0])?;
            Ok((scalar, used))
        })
    }
}
