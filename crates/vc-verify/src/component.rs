//! Execute WebAssembly Component Model binaries (`0x00 0x61 0x73 0x6d 0x0d ...`)
//! inside a fuel-metered, epoch-interrupted Wasmtime component sandbox.

use std::sync::OnceLock;
use std::thread;

use anyhow::{ensure, Context, Result};
use wasmparser::{Parser, Payload, Validator, WasmFeatures};
use wasmtime::component::{Component, InstancePre, Linker, Val};
use wasmtime::{
    Config, Engine, InstanceAllocationStrategy, OptLevel, PoolingAllocationConfig, Store,
};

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
        let mut pooling = PoolingAllocationConfig::default();
        pooling.total_component_instances(64);
        pooling.total_core_instances(64);
        pooling.total_memories(64);
        pooling.max_memory_size(16 * 65_536);
        pooling.total_tables(64);
        let mut pooled_cfg = Config::new();
        pooled_cfg.wasm_component_model(true);
        pooled_cfg.consume_fuel(true);
        pooled_cfg.epoch_interruption(true);
        pooled_cfg.cranelift_opt_level(OptLevel::Speed);
        pooled_cfg.wasm_simd(true);
        pooled_cfg.allocation_strategy(InstanceAllocationStrategy::Pooling(pooling));
        if let Ok(eng) = Engine::new(&pooled_cfg) {
            return eng;
        }
        let mut fallback = Config::new();
        fallback.wasm_component_model(true);
        fallback.consume_fuel(true);
        fallback.epoch_interruption(true);
        fallback.cranelift_opt_level(OptLevel::Speed);
        fallback.wasm_simd(true);
        Engine::new(&fallback).unwrap_or_else(|e| {
            panic!("vc-verify failed to construct shared Wasmtime component Engine: {e:#}")
        })
    })
}

/// Validated, pre-compiled, pre-linked WebAssembly Component Model binary ready for fast invocation.
pub struct CompiledComponent {
    engine: Engine,
    instance_pre: InstancePre<()>,
}

impl CompiledComponent {
    /// Validate a Component Model binary (rejecting core modules), compile via Cranelift,
    /// and pre-link once with zero host imports via `Linker::instantiate_pre`.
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
        let linker: Linker<()> = Linker::new(&engine);
        let instance_pre = linker
            .instantiate_pre(&component)
            .map_err(|e| anyhow::anyhow!("wasmtime Linker::instantiate_pre: {e:#}"))?;
        Ok(Self {
            engine,
            instance_pre,
        })
    }

    /// Instantiate this pre-linked component with zero host imports and invoke `export` under `limits`.
    pub fn invoke(
        &self,
        export: &str,
        args: &[ComponentArg],
        limits: Limits,
    ) -> Result<(WasmScalar, u64)> {
        with_wall_watchdog(&self.engine, limits.max_wall_ms, || {
            let mut store = Store::new(&self.engine, ());
            configure_store_for_invoke(&mut store, limits.fuel, limits.max_wall_ms)?;

            let instance = self
                .instance_pre
                .instantiate(&mut store)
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

    /// Invoke `export` over a batch of typed argument rows in parallel with isolated stores.
    pub fn invoke_batch_parallel(
        &self,
        export: &str,
        rows: &[Vec<ComponentArg>],
        limits: Limits,
        max_workers: usize,
    ) -> Result<Vec<(WasmScalar, u64)>> {
        let avail = thread::available_parallelism()
            .map(std::num::NonZeroUsize::get)
            .unwrap_or(1);
        let workers = if max_workers == 0 {
            avail.min(8)
        } else {
            max_workers.clamp(1, avail.min(16))
        };
        if rows.len() < 16 || workers <= 1 {
            return rows
                .iter()
                .enumerate()
                .map(|(i, args)| {
                    self.invoke(export, args, limits)
                        .with_context(|| format!("row {i}"))
                })
                .collect();
        }
        let chunk_sz = rows.len().div_ceil(workers);
        let chunk_results: Vec<Result<Vec<(WasmScalar, u64)>>> = thread::scope(|s| {
            let handles: Vec<_> = rows
                .chunks(chunk_sz)
                .enumerate()
                .map(|(ci, chunk)| {
                    let base = ci * chunk_sz;
                    s.spawn(move || {
                        chunk
                            .iter()
                            .enumerate()
                            .map(|(j, args)| {
                                self.invoke(export, args, limits)
                                    .with_context(|| format!("row {}", base + j))
                            })
                            .collect::<Result<Vec<(WasmScalar, u64)>>>()
                    })
                })
                .collect();
            handles
                .into_iter()
                .map(|h| {
                    h.join()
                        .unwrap_or_else(|_| Err(anyhow::anyhow!("component batch worker panicked")))
                })
                .collect()
        });
        let mut out = Vec::with_capacity(rows.len());
        for res in chunk_results {
            out.extend(res?);
        }
        Ok(out)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use vc_ir::{Func, FuncSig, Instr, Module, ValType, PROGRAM_IR_VERSION};
    use vc_lower_wasm::lower_component;

    #[test]
    fn invokes_prelinked_component_batch_parallel_parity() {
        let ir = Module {
            program_ir_version: PROGRAM_IR_VERSION,
            export_name: "sum-s32".into(),
            imports: vec![],
            memory_pages: Some(1),
            helpers: vec![],
            func: Func {
                sig: FuncSig {
                    params: vec![ValType::I32, ValType::I32],
                    results: vec![ValType::I32],
                },
                locals: vec![ValType::I32, ValType::I32],
                body: vec![
                    Instr::I32Const { value: 0 },
                    Instr::LocalSet { index: 2 },
                    Instr::I32Const { value: 0 },
                    Instr::LocalSet { index: 3 },
                    Instr::Block {
                        result: None,
                        body: vec![Instr::Loop {
                            result: None,
                            body: vec![
                                Instr::LocalGet { index: 2 },
                                Instr::LocalGet { index: 1 },
                                Instr::I32GeS,
                                Instr::BrIf { depth: 1 },
                                Instr::LocalGet { index: 3 },
                                Instr::LocalGet { index: 0 },
                                Instr::LocalGet { index: 2 },
                                Instr::I32Const { value: 4 },
                                Instr::I32Mul,
                                Instr::I32Add,
                                Instr::I32Load { offset: 0 },
                                Instr::I32Add,
                                Instr::LocalSet { index: 3 },
                                Instr::LocalGet { index: 2 },
                                Instr::I32Const { value: 1 },
                                Instr::I32Add,
                                Instr::LocalSet { index: 2 },
                                Instr::Br { depth: 0 },
                            ],
                        }],
                    },
                    Instr::LocalGet { index: 3 },
                    Instr::Return,
                ],
            },
        };
        let bytes = lower_component(&ir, Some(&[(0, "list<s32>")])).expect("lower component");
        let comp = CompiledComponent::new(&bytes).expect("compile component");
        let rows: Vec<Vec<ComponentArg>> = (0..64)
            .map(|i| vec![ComponentArg::ListS32(vec![i, i + 1, 10])])
            .collect();
        let res = comp
            .invoke_batch_parallel("sum-s32", &rows, Limits::default(), 4)
            .expect("parallel batch");
        assert_eq!(res.len(), 64);
        for (i, (val, used)) in res.into_iter().enumerate() {
            assert_eq!(val, WasmScalar::I32(2 * i as i32 + 11));
            assert!(used > 0);
        }
    }
}
