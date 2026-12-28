//! Execute Wasm modules produced by `VectorCompiler` under deterministic limits.
//!
//! Compile ([`CompiledModule::new`]) budgets Wasm bytes, runs [`check_wasm_policy`], and
//! optionally enforces [`CompileLimits::max_wall_ms`] on Cranelift compile. [**Fuel**][`Limits::fuel`]
//! and optional guest [**wall-clock**][`Limits::max_wall_ms`] apply per invocation. For many
//! cases against one module, use [`CompiledModule::prepare_invoke`] + [`InvokeSession`].

#![forbid(unsafe_code)]

pub mod certificate;
pub mod component;
pub mod host;
pub mod receipt;

use std::collections::HashSet;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::{mpsc, Condvar, Mutex, OnceLock};
use std::thread;
use std::time::Duration;

use anyhow::{ensure, Context, Result};
pub use certificate::{
    load_certificate_envelope, sign_certificate_ed25519, verify_certificate_ed25519,
    ContractAttestation, ExecutionAttestation, PolicyAttestation, SafetyCertificate,
    CERTIFICATE_SCHEMA_VERSION, DSSE_CERT_PAYLOAD_TYPE,
};
pub use component::{CompiledComponent, ComponentArg};
pub use host::{HostCallback, HostFuncMeta, HostProviderKind, HostRegistry, HostValType};
pub use receipt::{
    ct_eq, default_receipt_key_path, dsse_pae, generate_ed25519_keypair, hmac_sha256,
    parse_ed25519_signing_key, parse_ed25519_verifying_key, resolve_ed25519_signing_key,
    resolve_receipt_key, sha256_hex, verify_receipt_path, DsseEnvelope, DsseSignature,
    ParsedReceipt, ReceiptPolicy, VerificationReceipt, DSSE_PAYLOAD_TYPE, RECEIPT_SCHEMA_VERSION,
};
use wasmparser::{Encoding, Import, Imports, Parser, Payload, TypeRef};
pub use wasmtime::Trap as WasmTrap;
use wasmtime::{Config, Engine, Instance, Module, Store, Trap, Val};

/// Hard limit on Wasm module bytes accepted for compilation (`DoS` mitigation for `run`/`bench`).
pub const MAX_WASM_BYTES: usize = 16 * 1024 * 1024;

/// Default wall-clock budget for Cranelift compile + `Module::from_binary` (milliseconds).
pub const DEFAULT_COMPILE_WALL_MS: u64 = 30_000;

/// Cap on detached compile worker threads when a compile wall-clock limit is set.
///
/// On timeout the caller returns immediately but the worker may still run until
/// `Module::from_binary` finishes (bounded by [`MAX_WASM_BYTES`]).
const MAX_ACTIVE_COMPILE_THREADS: usize = 32;

static ACTIVE_COMPILE_THREADS: AtomicUsize = AtomicUsize::new(0);

/// Static capability policy for untrusted Wasm before [`Module::from_binary`].
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct WasmPolicy {
    pub allow_imports: bool,
    pub allow_memory: bool,
    pub allow_tables: bool,
}

/// Scan Wasm bytes and reject modules that declare disallowed imports, memories, tables,
/// component-model payloads, or non-module encodings.
pub fn check_wasm_policy(wasm: &[u8], policy: WasmPolicy) -> Result<()> {
    check_wasm_policy_with_allowlist(wasm, policy, None)
}

fn check_single_import_allowed(
    import: &Import<'_>,
    policy: WasmPolicy,
    allowlist: Option<&HashSet<(String, String)>>,
) -> Result<()> {
    if !policy.allow_imports {
        anyhow::bail!(
            "wasm imports not allowed (found import `{}` / `{}`)",
            import.module,
            import.name
        );
    }
    ensure!(
        matches!(import.ty, TypeRef::Func(_)),
        "only function imports allowed (found non-func import `{}::{}`)",
        import.module,
        import.name
    );
    if let Some(allowed) = allowlist {
        ensure!(
            allowed.contains(&(import.module.to_string(), import.name.to_string())),
            "wasm import `{}::{}` is not in capability allowlist",
            import.module,
            import.name
        );
    }
    Ok(())
}

/// Scan Wasm bytes under `policy` and optionally enforce a strict `(module, name)` function-import allowlist.
#[allow(clippy::implicit_hasher)]
pub fn check_wasm_policy_with_allowlist(
    wasm: &[u8],
    policy: WasmPolicy,
    allowlist: Option<&HashSet<(String, String)>>,
) -> Result<()> {
    check_wasm_policy_inner(wasm, policy, allowlist, false)
}

fn check_wasm_policy_inner(
    wasm: &[u8],
    policy: WasmPolicy,
    allowlist: Option<&HashSet<(String, String)>>,
    allow_global_declarations: bool,
) -> Result<()> {
    for payload in Parser::new(0).parse_all(wasm) {
        match payload? {
            Payload::Version { encoding, .. } => {
                if encoding != Encoding::Module {
                    anyhow::bail!(
                        "only core WebAssembly modules supported (encoding={encoding:?})"
                    );
                }
            }
            Payload::ModuleSection { .. } => {
                anyhow::bail!("nested wasm modules not allowed");
            }
            Payload::ComponentSection { .. }
            | Payload::InstanceSection(_)
            | Payload::CoreTypeSection(_)
            | Payload::ComponentInstanceSection(_)
            | Payload::ComponentAliasSection(_)
            | Payload::ComponentTypeSection(_)
            | Payload::ComponentCanonicalSection(_)
            | Payload::ComponentStartSection { .. }
            | Payload::ComponentImportSection(_)
            | Payload::ComponentExportSection(_) => {
                anyhow::bail!("wasm component model sections not allowed");
            }
            Payload::ImportSection(imports) => {
                for group in imports {
                    match group? {
                        Imports::Single(_, import) => {
                            check_single_import_allowed(&import, policy, allowlist)?;
                        }
                        Imports::Compact1 { module, items } => {
                            for item in items {
                                let item = item?;
                                let imp = Import {
                                    module,
                                    name: item.name,
                                    ty: item.ty,
                                };
                                check_single_import_allowed(&imp, policy, allowlist)?;
                            }
                        }
                        Imports::Compact2 { module, ty, names } => {
                            for name in names {
                                let imp = Import {
                                    module,
                                    name: name?,
                                    ty,
                                };
                                check_single_import_allowed(&imp, policy, allowlist)?;
                            }
                        }
                    }
                }
            }
            Payload::MemorySection(memories) if !policy.allow_memory => {
                if let Some(memory) = memories.into_iter().next() {
                    let _ = memory?;
                    anyhow::bail!("wasm memories not allowed");
                }
            }
            Payload::TableSection(tables) if !policy.allow_tables => {
                if let Some(table) = tables.into_iter().next() {
                    let _ = table?;
                    anyhow::bail!("wasm tables not allowed");
                }
            }
            Payload::StartSection { .. } => {
                anyhow::bail!("wasm start function not allowed");
            }
            Payload::TagSection(tags) => {
                if let Some(tag) = tags.into_iter().next() {
                    let _ = tag?;
                    anyhow::bail!("wasm tags not allowed");
                }
            }
            Payload::GlobalSection(globals) if !allow_global_declarations => {
                if let Some(global) = globals.into_iter().next() {
                    let _ = global?;
                    anyhow::bail!("wasm globals not allowed");
                }
            }
            Payload::ElementSection(elements) => {
                if let Some(el) = elements.into_iter().next() {
                    let _ = el?;
                    anyhow::bail!("wasm element segments not allowed");
                }
            }
            Payload::DataCountSection { .. } => {
                anyhow::bail!("wasm data count section not allowed");
            }
            Payload::DataSection(data) => {
                if let Some(seg) = data.into_iter().next() {
                    let _ = seg?;
                    anyhow::bail!("wasm data segments not allowed");
                }
            }
            _ => {}
        }
    }
    Ok(())
}

/// Start offset for linear memory readback after invoking a module.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum MemoryReadOffset {
    /// Fixed byte offset from linear memory address `0`.
    Fixed(usize),
    /// Read starting at the `i32` pointer returned by the invocation (empty slice if `< 0` or OOB).
    FromResultI32,
}

/// Supported Wasm scalar values for [`CompiledModule::invoke_scalar_return`].
#[derive(Clone, Debug, PartialEq)]
pub enum WasmScalar {
    I32(i32),
    I64(i64),
    F32(f32),
    F64(f64),
}

impl WasmScalar {
    fn val_type(&self) -> wasmtime::ValType {
        match self {
            WasmScalar::I32(_) => wasmtime::ValType::I32,
            WasmScalar::I64(_) => wasmtime::ValType::I64,
            WasmScalar::F32(_) => wasmtime::ValType::F32,
            WasmScalar::F64(_) => wasmtime::ValType::F64,
        }
    }

    fn to_val(&self) -> Val {
        match *self {
            WasmScalar::I32(v) => Val::I32(v),
            WasmScalar::I64(v) => Val::I64(v),
            WasmScalar::F32(v) => Val::F32(v.to_bits()),
            WasmScalar::F64(v) => Val::F64(v.to_bits()),
        }
    }

    fn from_val(v: Val) -> Result<Self> {
        Ok(match v {
            Val::I32(x) => WasmScalar::I32(x),
            Val::I64(x) => WasmScalar::I64(x),
            Val::F32(bits) => WasmScalar::F32(f32::from_bits(bits)),
            Val::F64(bits) => WasmScalar::F64(f64::from_bits(bits)),
            other => anyhow::bail!("unsupported wasm value type: {other:?}"),
        })
    }

    fn zero_slot(ty: &wasmtime::ValType) -> Val {
        match ty {
            wasmtime::ValType::I64 => Val::I64(0),
            wasmtime::ValType::F32 => Val::F32(0),
            wasmtime::ValType::F64 => Val::F64(0),
            _ => Val::I32(0),
        }
    }
}

/// Wall-clock budget for Wasm compile (`Engine` + `Module::from_binary`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct CompileLimits {
    /// `None` = no host wall-clock cap (trusted first-party artifacts only).
    pub max_wall_ms: Option<u64>,
}

impl Default for CompileLimits {
    fn default() -> Self {
        Self {
            max_wall_ms: Some(DEFAULT_COMPILE_WALL_MS),
        }
    }
}

impl CompileLimits {
    /// No compile wall-clock cap (use only for trusted in-process paths).
    pub const UNBOUNDED: Self = Self { max_wall_ms: None };
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Limits {
    pub fuel: u64,
    /// Wall-clock cap for guest invocation ([`CompiledModule::invoke_i32_return`],
    /// [`InvokeSession::invoke_i32_return`]).
    ///
    /// Implemented with Wasmtime **epoch interruption**: the watchdog calls
    /// [`Engine::increment_epoch`] on the engine while timed invocations are active.
    pub max_wall_ms: Option<u64>,
}

impl Default for Limits {
    fn default() -> Self {
        Self {
            fuel: 50_000,
            max_wall_ms: None,
        }
    }
}

/// Compiled module bound to one [`Engine`] — reuse for many invocations (e.g. benchmark cases).
pub struct CompiledModule {
    engine: Engine,
    module: Module,
    source_memory_export: Option<String>,
    stateless: bool,
}

struct MemoryInvocation {
    value: Result<WasmScalar>,
    fuel_used: u64,
    memory: wasmtime::Memory,
    store: Store<()>,
}

impl CompiledModule {
    /// Returns `true` if the compiled Wasm module exports linear memory.
    pub fn has_memory(&self) -> bool {
        self.module
            .exports()
            .any(|e| matches!(e.ty(), wasmtime::ExternType::Memory(_)))
    }

    /// Parse and compile Wasm under [`WasmPolicy::default`] and [`CompileLimits::default`].
    pub fn new(wasm: &[u8]) -> Result<Self> {
        Self::new_with_policy(wasm, WasmPolicy::default(), CompileLimits::default())
    }

    /// Parse and compile Wasm after [`check_wasm_policy`] with explicit compile limits.
    pub fn new_with_policy(
        wasm: &[u8],
        policy: WasmPolicy,
        compile: CompileLimits,
    ) -> Result<Self> {
        ensure!(
            wasm.len() <= MAX_WASM_BYTES,
            "wasm module too large ({} bytes, max {})",
            wasm.len(),
            MAX_WASM_BYTES
        );

        check_wasm_policy(wasm, policy)?;

        let (engine, module) = compile_engine_module(wasm, compile)?;
        Ok(Self {
            engine,
            module,
            source_memory_export: None,
            // The default policy rejects imports, memory, tables, globals,
            // starts, tags and data/element state. The engine has no Wasm GC.
            stateless: policy == WasmPolicy::default(),
        })
    }

    /// Parse and compile Wasm after [`check_wasm_policy_with_allowlist`] against `registry`.
    pub fn new_with_host(
        wasm: &[u8],
        policy: WasmPolicy,
        compile: CompileLimits,
        registry: &HostRegistry,
    ) -> Result<Self> {
        ensure!(
            wasm.len() <= MAX_WASM_BYTES,
            "wasm module too large ({} bytes, max {})",
            wasm.len(),
            MAX_WASM_BYTES
        );
        let allowlist = registry.allowed_keys();
        check_wasm_policy_with_allowlist(wasm, policy, Some(&allowlist))?;
        let (engine, module) = compile_engine_module(wasm, compile)?;
        Ok(Self {
            engine,
            module,
            source_memory_export: None,
            stateless: false,
        })
    }

    /// Compile original bytes for comparison after a successful Program IR lift.
    ///
    /// The caller must first reject semantics the lift cannot represent. The source
    /// projection can contain inert globals and a single linear memory with an
    /// arbitrary export name. Other restrictions, import allowlists and compile
    /// limits are identical to the regular execution policy.
    pub fn new_for_source_probe(
        wasm: &[u8],
        policy: WasmPolicy,
        compile: CompileLimits,
        registry: Option<&HostRegistry>,
    ) -> Result<Self> {
        ensure!(
            wasm.len() <= MAX_WASM_BYTES,
            "wasm module too large ({} bytes, max {})",
            wasm.len(),
            MAX_WASM_BYTES
        );
        let allowlist = registry.map(HostRegistry::allowed_keys);
        check_wasm_policy_inner(wasm, policy, allowlist.as_ref(), true)?;
        let (engine, module) = compile_engine_module(wasm, compile)?;
        let source_memory_export = module
            .exports()
            .find(|export| matches!(export.ty(), wasmtime::ExternType::Memory(_)))
            .map(|export| export.name().to_owned());
        Ok(Self {
            engine,
            module,
            source_memory_export,
            stateless: false,
        })
    }

    /// Prepare a session for isolated calls to a module compiled under the default Wasm
    /// policy. Fall back to a fresh invocation when the module or export is ineligible,
    /// or when construction fails, to preserve the normal invocation error.
    pub fn prepare_stateless_invoke(&self, export: &str) -> Option<InvokeSession> {
        if self.stateless {
            self.prepare_invoke(export).ok()
        } else {
            None
        }
    }

    /// Reuse one store + instance across many cases (resets fuel each call).
    ///
    /// Runs [`Instance::new`] on the current thread (no guest fuel metering). For
    /// first-party modules produced by this repo, instantiation cost scales with
    /// module size and is typically small relative to compile.
    pub fn prepare_invoke(&self, export: &str) -> Result<InvokeSession> {
        let mut store = Store::new(&self.engine, ());
        store.epoch_deadline_trap();
        store.set_epoch_deadline(EPOCH_DEADLINE_FAR_TICKS);

        let instance = Instance::new(&mut store, &self.module, &[])?;
        let func = instance
            .get_func(&mut store, export)
            .with_context(|| format!("missing export `{export}`"))?;

        Ok(InvokeSession {
            engine: self.engine.clone(),
            store,
            func,
        })
    }

    /// Reuse one store + instance linked exclusively against `registry`.
    pub fn prepare_invoke_with_host(
        &self,
        export: &str,
        registry: &HostRegistry,
    ) -> Result<InvokeSession> {
        let mut store = Store::new(&self.engine, ());
        store.epoch_deadline_trap();
        store.set_epoch_deadline(EPOCH_DEADLINE_FAR_TICKS);

        let linker = registry.build_linker(&self.engine)?;
        let instance = linker.instantiate(&mut store, &self.module)?;
        let func = instance
            .get_func(&mut store, export)
            .with_context(|| format!("missing export `{export}`"))?;

        Ok(InvokeSession {
            engine: self.engine.clone(),
            store,
            func,
        })
    }

    /// Instantiate fresh store + instance, invoke `export(...) -> i32` under [`Limits`].
    pub fn invoke_i32_return(&self, export: &str, args: &[i32], limits: Limits) -> Result<i32> {
        invoke_i32_return_detailed(
            &self.engine,
            &self.module,
            export,
            args,
            limits.fuel,
            limits.max_wall_ms,
        )
    }

    /// Invoke `export(...) -> i32` and return `(result, fuel_consumed)`.
    pub fn invoke_i32_return_with_fuel_used(
        &self,
        export: &str,
        args: &[i32],
        limits: Limits,
        registry: Option<&HostRegistry>,
    ) -> Result<(i32, u64)> {
        let sargs: Vec<WasmScalar> = args.iter().copied().map(WasmScalar::I32).collect();
        let (val, used) =
            self.invoke_scalar_return_with_fuel_used(export, &sargs, limits, registry)?;
        match val {
            WasmScalar::I32(v) => Ok((v, used)),
            other => anyhow::bail!("expected i32 return, got {other:?}"),
        }
    }

    /// Invoke a typed single-result export and return `(result_scalar, fuel_consumed)`.
    pub fn invoke_scalar_return_with_fuel_used(
        &self,
        export: &str,
        args: &[WasmScalar],
        limits: Limits,
        registry: Option<&HostRegistry>,
    ) -> Result<(WasmScalar, u64)> {
        let (mut store, instance) = instantiate_store(&self.engine, &self.module, registry)?;
        let func = instance
            .get_func(&mut store, export)
            .with_context(|| format!("missing export `{export}`"))?;
        let val = with_wall_watchdog(&self.engine, limits.max_wall_ms, || {
            invoke_scalar_on_func(&mut store, &func, args, limits.fuel, limits.max_wall_ms)
        })?;
        let rem = store.get_fuel().unwrap_or(0);
        let used = limits.fuel.saturating_sub(rem);
        Ok((val, used))
    }

    /// Invoke `export(...) -> i32` with bounded initial linear memory (`memory` export) and return
    /// `(result, updated_memory_slice)`.
    pub fn invoke_i32_with_memory(
        &self,
        export: &str,
        args: &[i32],
        initial_mem: &[u8],
        limits: Limits,
        registry: Option<&HostRegistry>,
    ) -> Result<(i32, Vec<u8>)> {
        let sargs: Vec<WasmScalar> = args.iter().copied().map(WasmScalar::I32).collect();
        let (val, out_slice) =
            self.invoke_scalar_with_memory(export, &sargs, initial_mem, limits, registry)?;
        match val {
            WasmScalar::I32(v) => Ok((v, out_slice)),
            other => anyhow::bail!("expected i32 return, got {other:?}"),
        }
    }

    /// Instantiate a module with `allow_memory`, copy `initial_mem` into memory offset 0, invoke
    /// `export` with typed [`WasmScalar`] arguments, and return `(result_scalar, memory_prefix)`.
    pub fn invoke_scalar_with_memory(
        &self,
        export: &str,
        args: &[WasmScalar],
        initial_mem: &[u8],
        limits: Limits,
        registry: Option<&HostRegistry>,
    ) -> Result<(WasmScalar, Vec<u8>)> {
        let (val, out_slice, _used) = self.invoke_scalar_with_memory_and_fuel_used(
            export,
            args,
            initial_mem,
            limits,
            registry,
        )?;
        Ok((val, out_slice))
    }

    /// Instantiate a module with `allow_memory`, copy `initial_mem` into offset 0, invoke `export`
    /// with typed [`WasmScalar`] arguments, and return `(result_scalar, fuel_used, memory_prefix)`
    /// covering `max(read_len, initial_mem.len())` bytes bounded by post-call linear memory.
    pub fn invoke_scalar_with_memory_readback(
        &self,
        export: &str,
        args: &[WasmScalar],
        initial_mem: &[u8],
        read_len: usize,
        limits: Limits,
        registry: Option<&HostRegistry>,
    ) -> Result<(WasmScalar, u64, Vec<u8>)> {
        self.invoke_scalar_with_memory_readback_at(
            export,
            args,
            initial_mem,
            MemoryReadOffset::Fixed(0),
            read_len,
            limits,
            registry,
        )
    }

    /// Instantiate a module with `allow_memory`, copy `initial_mem` into offset 0, invoke `export`
    /// with typed [`WasmScalar`] arguments, and read back up to `read_len` bytes of post-call memory
    /// starting at `read_offset`. Offset zero preserves at least the initialized prefix.
    #[allow(clippy::too_many_arguments)]
    pub fn invoke_scalar_with_memory_readback_at(
        &self,
        export: &str,
        args: &[WasmScalar],
        initial_mem: &[u8],
        read_offset: MemoryReadOffset,
        read_len: usize,
        limits: Limits,
        registry: Option<&HostRegistry>,
    ) -> Result<(WasmScalar, u64, Vec<u8>)> {
        let invocation = self.invoke_in_memory(export, args, initial_mem, limits, registry)?;
        let val = invocation.value?;
        let bytes = invocation.memory.data(&invocation.store);
        let out_slice = match read_offset {
            MemoryReadOffset::Fixed(0) => {
                bytes[..read_len.max(initial_mem.len()).min(bytes.len())].to_vec()
            }
            MemoryReadOffset::Fixed(off) => memory_slice_at(bytes, off, read_len),
            MemoryReadOffset::FromResultI32 => {
                let WasmScalar::I32(ptr) = val else {
                    anyhow::bail!("read_memory_offset=\"result\" requires an i32 return value");
                };
                usize::try_from(ptr)
                    .map(|off| memory_slice_at(bytes, off, read_len))
                    .unwrap_or_default()
            }
        };
        Ok((val, invocation.fuel_used, out_slice))
    }

    /// Read observable memory after a source probe, including when the guest traps.
    pub fn invoke_scalar_with_memory_probe(
        &self,
        export: &str,
        args: &[WasmScalar],
        initial_mem: &[u8],
        read_len: usize,
        limits: Limits,
        registry: Option<&HostRegistry>,
    ) -> Result<(Result<WasmScalar>, u64, Vec<u8>)> {
        let invocation = self.invoke_in_memory(export, args, initial_mem, limits, registry)?;
        let bytes = invocation.memory.data(&invocation.store);
        let capture_len = read_len.max(initial_mem.len()).min(bytes.len());
        Ok((
            invocation.value,
            invocation.fuel_used,
            bytes[..capture_len].to_vec(),
        ))
    }

    fn invoke_in_memory(
        &self,
        export: &str,
        args: &[WasmScalar],
        initial_mem: &[u8],
        limits: Limits,
        registry: Option<&HostRegistry>,
    ) -> Result<MemoryInvocation> {
        let (mut store, instance) = instantiate_store(&self.engine, &self.module, registry)?;
        let memory_export = self.source_memory_export.as_deref().unwrap_or("memory");
        let mem = instance
            .get_memory(&mut store, memory_export)
            .with_context(|| format!("module does not export linear memory `{memory_export}`"))?;
        let total_mem = mem.data_size(&store);
        ensure!(
            initial_mem.len() <= total_mem,
            "initial memory ({} bytes) exceeds allocated linear memory ({total_mem} bytes)",
            initial_mem.len()
        );
        mem.data_mut(&mut store)[..initial_mem.len()].copy_from_slice(initial_mem);
        let func = instance
            .get_func(&mut store, export)
            .with_context(|| format!("missing export `{export}`"))?;
        let val = with_wall_watchdog(&self.engine, limits.max_wall_ms, || {
            invoke_scalar_on_func(&mut store, &func, args, limits.fuel, limits.max_wall_ms)
        });
        let rem = store.get_fuel().unwrap_or(0);
        let used = limits.fuel.saturating_sub(rem);
        Ok(MemoryInvocation {
            value: val,
            fuel_used: used,
            memory: mem,
            store,
        })
    }

    /// Instantiate a module with `allow_memory`, copy `initial_mem` into offset 0, invoke `export`
    /// with typed [`WasmScalar`] arguments, and return `(result_scalar, memory_prefix, fuel_used)`.
    pub fn invoke_scalar_with_memory_and_fuel_used(
        &self,
        export: &str,
        args: &[WasmScalar],
        initial_mem: &[u8],
        limits: Limits,
        registry: Option<&HostRegistry>,
    ) -> Result<(WasmScalar, Vec<u8>, u64)> {
        let (val, used, out_slice) = self.invoke_scalar_with_memory_readback(
            export,
            args,
            initial_mem,
            initial_mem.len(),
            limits,
            registry,
        )?;
        Ok((val, out_slice, used))
    }

    /// Instantiate fresh store linked with `registry`, invoke `export(...) -> i32` under [`Limits`].
    pub fn invoke_i32_return_with_host(
        &self,
        export: &str,
        args: &[i32],
        limits: Limits,
        registry: &HostRegistry,
    ) -> Result<i32> {
        let mut sess = self.prepare_invoke_with_host(export, registry)?;
        sess.invoke_i32_return(args, limits)
    }

    /// Invoke a single-result export with [`WasmScalar`] arguments (any combination of `i32` /
    /// `i64` / `f32` / `f64` supported by Wasm MVP).
    pub fn invoke_scalar_return(
        &self,
        export: &str,
        args: &[WasmScalar],
        limits: Limits,
    ) -> Result<WasmScalar> {
        invoke_scalar_return_detailed(
            &self.engine,
            &self.module,
            export,
            args,
            limits.fuel,
            limits.max_wall_ms,
        )
    }

    /// Invoke a single-result export linked with `registry` under [`Limits`].
    pub fn invoke_scalar_return_with_host(
        &self,
        export: &str,
        args: &[WasmScalar],
        limits: Limits,
        registry: &HostRegistry,
    ) -> Result<WasmScalar> {
        let mut sess = self.prepare_invoke_with_host(export, registry)?;
        sess.invoke_scalar_return(args, limits)
    }

    /// Invoke `export(...) -> i32` over a batch of rows in parallel using scoped worker threads.
    ///
    /// Each row receives its own fuel budget and epoch deadline. Workers can reuse a
    /// stateless instance across rows.
    pub fn invoke_i32_batch_parallel(
        &self,
        export: &str,
        rows: &[Vec<i32>],
        limits: Limits,
        max_workers: usize,
    ) -> Result<Vec<i32>> {
        let avail = thread::available_parallelism().map_or(1, std::num::NonZeroUsize::get);
        let workers = if max_workers == 0 {
            avail.min(8)
        } else {
            max_workers.clamp(1, avail.min(16))
        };
        if rows.len() < 16 || workers <= 1 {
            return self.invoke_i32_batch_chunk(export, rows, limits, 0);
        }
        let chunk_sz = rows.len().div_ceil(workers);
        let chunk_results: Vec<Result<Vec<i32>>> = thread::scope(|s| {
            let handles: Vec<_> = rows
                .chunks(chunk_sz)
                .enumerate()
                .map(|(ci, chunk)| {
                    let base = ci * chunk_sz;
                    s.spawn(move || self.invoke_i32_batch_chunk(export, chunk, limits, base))
                })
                .collect();
            handles
                .into_iter()
                .map(|h| {
                    h.join()
                        .unwrap_or_else(|_| Err(anyhow::anyhow!("batch worker thread panicked")))
                })
                .collect()
        });
        let mut out = Vec::with_capacity(rows.len());
        for res in chunk_results {
            out.extend(res?);
        }
        Ok(out)
    }

    fn invoke_i32_batch_chunk(
        &self,
        export: &str,
        rows: &[Vec<i32>],
        limits: Limits,
        base: usize,
    ) -> Result<Vec<i32>> {
        let mut session = None;
        if rows.len() > 1
            && self.stateless
            && matches!(
                self.module.get_export(export),
                Some(wasmtime::ExternType::Func(ty))
                    if matches!(ty.results().next(), Some(wasmtime::ValType::I32))
            )
        {
            session = self.prepare_stateless_invoke(export);
        }
        rows.iter()
            .enumerate()
            .map(|(i, args)| {
                match session.as_mut() {
                    Some(session) => session.invoke_i32_return(args, limits),
                    None => self.invoke_i32_return(export, args, limits),
                }
                .with_context(|| format!("row {}", base + i))
            })
            .collect()
    }
}

/// Reused store + export func for benchmark / refine loops (one instantiation per module).
pub struct InvokeSession {
    engine: Engine,
    store: Store<()>,
    func: wasmtime::Func,
}

impl InvokeSession {
    /// Invoke `export(...) -> i32` under [`Limits`] (fuel reset; fresh epoch deadline per call).
    pub fn invoke_i32_return(&mut self, args: &[i32], limits: Limits) -> Result<i32> {
        let sargs: Vec<WasmScalar> = args.iter().copied().map(WasmScalar::I32).collect();
        let got = with_wall_watchdog(&self.engine, limits.max_wall_ms, || {
            invoke_scalar_on_func(
                &mut self.store,
                &self.func,
                &sargs,
                limits.fuel,
                limits.max_wall_ms,
            )
        })?;
        match got {
            WasmScalar::I32(v) => Ok(v),
            other => anyhow::bail!("expected i32 return, got {other:?}"),
        }
    }

    /// Invoke `export(...) -> i32` and return `(result, fuel_consumed)`.
    pub fn invoke_i32_return_with_fuel_used(
        &mut self,
        args: &[i32],
        limits: Limits,
    ) -> Result<(i32, u64)> {
        let result = self.invoke_i32_return(args, limits)?;
        let rem = self.store.get_fuel().unwrap_or(0);
        Ok((result, limits.fuel.saturating_sub(rem)))
    }

    /// Invoke a single-result export with [`WasmScalar`] arguments under [`Limits`].
    pub fn invoke_scalar_return(
        &mut self,
        args: &[WasmScalar],
        limits: Limits,
    ) -> Result<WasmScalar> {
        with_wall_watchdog(&self.engine, limits.max_wall_ms, || {
            invoke_scalar_on_func(
                &mut self.store,
                &self.func,
                args,
                limits.fuel,
                limits.max_wall_ms,
            )
        })
    }
}

fn acquire_compile_worker_slot() -> Result<()> {
    loop {
        let active = ACTIVE_COMPILE_THREADS.load(Ordering::Relaxed);
        if active >= MAX_ACTIVE_COMPILE_THREADS {
            anyhow::bail!(
                "too many concurrent wasm compile workers (max {MAX_ACTIVE_COMPILE_THREADS})"
            );
        }
        if ACTIVE_COMPILE_THREADS
            .compare_exchange_weak(active, active + 1, Ordering::AcqRel, Ordering::Relaxed)
            .is_ok()
        {
            return Ok(());
        }
    }
}

fn release_compile_worker_slot() {
    ACTIVE_COMPILE_THREADS.fetch_sub(1, Ordering::AcqRel);
}

fn memory_slice_at(bytes: &[u8], offset: usize, len: usize) -> Vec<u8> {
    let end = offset.saturating_add(len).min(bytes.len());
    bytes.get(offset..end).unwrap_or_default().to_vec()
}

const EPOCH_TICK_MS: u64 = 5;

fn instantiate_store(
    engine: &Engine,
    module: &Module,
    registry: Option<&HostRegistry>,
) -> Result<(Store<()>, Instance)> {
    let mut store = Store::new(engine, ());
    store.epoch_deadline_trap();
    store.set_epoch_deadline(EPOCH_DEADLINE_FAR_TICKS);
    let instance = match registry {
        Some(reg) => {
            let linker = reg.build_linker(engine)?;
            linker.instantiate(&mut store, module)?
        }
        None => Instance::new(&mut store, module, &[])?,
    };
    Ok((store, instance))
}

fn shared_engine() -> Result<&'static Engine> {
    static ENGINE: OnceLock<std::result::Result<Engine, String>> = OnceLock::new();
    let res = ENGINE.get_or_init(|| {
        let mut pooling = wasmtime::PoolingAllocationConfig::default();
        pooling.total_core_instances(64);
        pooling.total_memories(64);
        pooling.max_memory_size(16 * 65_536);
        pooling.total_tables(64);
        let mut pooled_cfg = Config::new();
        pooled_cfg.consume_fuel(true);
        pooled_cfg.epoch_interruption(true);
        pooled_cfg.cranelift_opt_level(wasmtime::OptLevel::Speed);
        pooled_cfg.wasm_simd(true);
        pooled_cfg.allocation_strategy(wasmtime::InstanceAllocationStrategy::Pooling(pooling));
        if let Ok(eng) = Engine::new(&pooled_cfg) {
            return Ok(eng);
        }
        let mut fallback = Config::new();
        fallback.consume_fuel(true);
        fallback.epoch_interruption(true);
        fallback.cranelift_opt_level(wasmtime::OptLevel::Speed);
        fallback.wasm_simd(true);
        Engine::new(&fallback).map_err(|e| format!("{e:#}"))
    });
    res.as_ref().map_err(|msg| anyhow::anyhow!("{msg}"))
}

fn build_engine_module(wasm: &[u8]) -> Result<(Engine, Module)> {
    let engine = shared_engine()?.clone();
    let module = Module::from_binary(&engine, wasm)?;
    Ok((engine, module))
}

fn compile_engine_module(wasm: &[u8], compile: CompileLimits) -> Result<(Engine, Module)> {
    let Some(ms) = compile.max_wall_ms else {
        return build_engine_module(wasm);
    };

    acquire_compile_worker_slot()?;

    let wasm_owned = wasm.to_vec();
    let (tx, rx) = mpsc::channel();
    thread::spawn(move || {
        let result = build_engine_module(&wasm_owned);
        let _ = tx.send(result);
        release_compile_worker_slot();
    });

    match rx.recv_timeout(Duration::from_millis(ms)) {
        Ok(Ok(pair)) => Ok(pair),
        Ok(Err(e)) => Err(e),
        Err(mpsc::RecvTimeoutError::Timeout) => {
            tracing::warn!(
                wall_ms = ms,
                "wasm compile exceeded wall-clock limit; orphan compile thread may still run \
                 (bounded by MAX_WASM_BYTES and global compile worker cap)"
            );
            anyhow::bail!("wasm compile exceeded wall-clock limit ({ms} ms)")
        }
        Err(mpsc::RecvTimeoutError::Disconnected) => {
            anyhow::bail!("wasm compile worker exited before reporting result")
        }
    }
}

/// Enough headroom vs the engine epoch counter for normal runs (5ms ticks).
const EPOCH_DEADLINE_FAR_TICKS: u64 = u64::MAX >> 2;

struct EpochTickerState {
    // Engine clones share an epoch counter. Track one entry per active engine.
    active: Mutex<Vec<(Engine, usize)>>,
    cvar: Condvar,
}

static EPOCH_TICKER: EpochTickerState = EpochTickerState {
    active: Mutex::new(Vec::new()),
    cvar: Condvar::new(),
};

impl EpochTickerState {
    fn tick(&self) {
        let mut active = self
            .active
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        loop {
            active = self
                .cvar
                .wait_while(active, |active| active.is_empty())
                .unwrap_or_else(std::sync::PoisonError::into_inner);
            let (guard, timeout) = self
                .cvar
                .wait_timeout(active, Duration::from_millis(EPOCH_TICK_MS))
                .unwrap_or_else(std::sync::PoisonError::into_inner);
            active = guard;
            if timeout.timed_out() {
                for (engine, _) in active.iter() {
                    engine.increment_epoch();
                }
            }
        }
    }

    fn watch(&self, engine: &Engine) {
        let mut active = self
            .active
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        let was_idle = active.is_empty();
        if let Some((_, count)) = active.iter_mut().find(|(eng, _)| Engine::same(eng, engine)) {
            *count += 1;
        } else {
            active.push((engine.clone(), 1));
        }
        if was_idle {
            self.cvar.notify_one();
        }
    }
}

struct WatchdogGuard<'a>(&'a Engine);

impl Drop for WatchdogGuard<'_> {
    fn drop(&mut self) {
        let mut active = EPOCH_TICKER
            .active
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        if let Some(index) = active.iter().position(|(eng, _)| Engine::same(eng, self.0)) {
            let (_, count) = &mut active[index];
            *count -= 1;
            if *count == 0 {
                active.swap_remove(index);
            }
        }
    }
}

fn with_wall_watchdog<T>(
    engine: &Engine,
    wall_ms: Option<u64>,
    f: impl FnOnce() -> Result<T>,
) -> Result<T> {
    static STARTED: OnceLock<std::io::Result<()>> = OnceLock::new();

    if wall_ms.is_none() {
        return f();
    }

    STARTED
        .get_or_init(|| {
            thread::Builder::new()
                .name("vc-verify-epoch-ticker".into())
                .spawn(|| EPOCH_TICKER.tick())
                .map(|_| ())
        })
        .as_ref()
        .map_err(|err| anyhow::anyhow!("failed to spawn vc-verify epoch ticker thread: {err}"))?;
    EPOCH_TICKER.watch(engine);
    let _guard = WatchdogGuard(engine);
    f()
}

fn invoke_i32_return_detailed(
    engine: &Engine,
    module: &Module,
    export: &str,
    args: &[i32],
    fuel: u64,
    wall_ms: Option<u64>,
) -> Result<i32> {
    with_wall_watchdog(engine, wall_ms, || {
        invoke_i32_return_inner(engine, module, export, args, fuel, wall_ms)
    })
}

fn invoke_scalar_return_detailed(
    engine: &Engine,
    module: &Module,
    export: &str,
    args: &[WasmScalar],
    fuel: u64,
    wall_ms: Option<u64>,
) -> Result<WasmScalar> {
    with_wall_watchdog(engine, wall_ms, || {
        invoke_scalar_inner(engine, module, export, args, fuel, wall_ms)
    })
}

fn same_simple_val_type(a: &wasmtime::ValType, b: &wasmtime::ValType) -> bool {
    use wasmtime::ValType::{F32, F64, I32, I64};
    matches!((a, b), (I32, I32) | (I64, I64) | (F32, F32) | (F64, F64))
}

fn configure_store_for_invoke(
    store: &mut Store<()>,
    fuel: u64,
    wall_ms: Option<u64>,
) -> Result<()> {
    store.epoch_deadline_trap();
    match wall_ms {
        None => store.set_epoch_deadline(EPOCH_DEADLINE_FAR_TICKS),
        Some(ms) => store.set_epoch_deadline(ms.div_ceil(EPOCH_TICK_MS).max(1)),
    }
    store.set_fuel(fuel)?;
    Ok(())
}

fn invoke_scalar_inner(
    engine: &Engine,
    module: &Module,
    export: &str,
    args: &[WasmScalar],
    fuel: u64,
    wall_ms: Option<u64>,
) -> Result<WasmScalar> {
    let mut store = Store::new(engine, ());
    let instance = Instance::new(&mut store, module, &[])?;
    let func = instance
        .get_func(&mut store, export)
        .with_context(|| format!("missing export `{export}`"))?;
    invoke_scalar_on_func(&mut store, &func, args, fuel, wall_ms)
}

fn invoke_scalar_on_func(
    store: &mut Store<()>,
    func: &wasmtime::Func,
    args: &[WasmScalar],
    fuel: u64,
    wall_ms: Option<u64>,
) -> Result<WasmScalar> {
    configure_store_for_invoke(store, fuel, wall_ms)?;

    let fty = func.ty(&mut *store);
    let param_ty: Vec<wasmtime::ValType> = fty.params().collect();
    let result_ty: Vec<wasmtime::ValType> = fty.results().collect();

    ensure!(
        param_ty.len() == args.len(),
        "arity mismatch: wasm expects {}, got {}",
        param_ty.len(),
        args.len()
    );
    ensure!(
        result_ty.len() == 1,
        "only single-result exports are supported (got {} results)",
        result_ty.len()
    );

    for (i, (pt, arg)) in param_ty.iter().zip(args.iter()).enumerate() {
        let at = arg.val_type();
        ensure!(
            same_simple_val_type(pt, &at),
            "param {i}: wasm expects {pt:?}, caller passed {at:?}"
        );
    }

    let rt = result_ty[0].clone();
    ensure!(
        matches!(
            rt,
            wasmtime::ValType::I32
                | wasmtime::ValType::I64
                | wasmtime::ValType::F32
                | wasmtime::ValType::F64
        ),
        "unsupported wasm result type {rt:?}"
    );

    let wasm_args: Vec<Val> = args.iter().map(WasmScalar::to_val).collect();
    let mut wasm_results = vec![WasmScalar::zero_slot(&rt)];

    match func.call(store, &wasm_args, &mut wasm_results) {
        Ok(()) => WasmScalar::from_val(wasm_results.swap_remove(0)),
        Err(err) => map_invoke_trap(err, wall_ms),
    }
}

fn map_invoke_trap(err: wasmtime::Error, wall_ms: Option<u64>) -> Result<WasmScalar> {
    if let Some(ms) = wall_ms {
        if err
            .root_cause()
            .downcast_ref::<Trap>()
            .is_some_and(|t| *t == Trap::Interrupt)
        {
            anyhow::bail!("wall-clock timeout exceeded ({ms} ms)");
        }
    }
    Err(anyhow::Error::from(err).context("wasm invoke trapped"))
}

fn invoke_i32_return_inner(
    engine: &Engine,
    module: &Module,
    export: &str,
    args: &[i32],
    fuel: u64,
    wall_ms: Option<u64>,
) -> Result<i32> {
    let sargs: Vec<WasmScalar> = args.iter().copied().map(WasmScalar::I32).collect();
    match invoke_scalar_inner(engine, module, export, &sargs, fuel, wall_ms)? {
        WasmScalar::I32(v) => Ok(v),
        other => anyhow::bail!("expected i32 return from wasm export `{export}`, got {other:?}"),
    }
}

/// One-shot invoke: compile Wasm then run (fine for sporadic CLI `run`; prefer [`CompiledModule`] in loops).
pub fn invoke_i32_return(wasm: &[u8], export: &str, args: &[i32], limits: Limits) -> Result<i32> {
    CompiledModule::new(wasm)?.invoke_i32_return(export, args, limits)
}

/// One-shot [`WasmScalar`] invoke.
pub fn invoke_scalar_return(
    wasm: &[u8],
    export: &str,
    args: &[WasmScalar],
    limits: Limits,
) -> Result<WasmScalar> {
    CompiledModule::new(wasm)?.invoke_scalar_return(export, args, limits)
}

#[cfg(test)]
mod host_tests {
    use super::*;
    use std::time::Instant;

    #[test]
    fn wall_watchdog_exits_immediately_on_fast_completion() {
        let wasm = wat::parse_str(
            r#"(module (func (export "run") (param i32 i32) (result i32) local.get 0 local.get 1 i32.add))"#,
        )
        .unwrap();
        let compiled = CompiledModule::new(&wasm).unwrap();
        let t0 = Instant::now();
        let out = compiled
            .invoke_i32_return(
                "run",
                &[10, 32],
                Limits {
                    fuel: 10_000,
                    max_wall_ms: Some(5_000),
                },
            )
            .unwrap();
        assert_eq!(out, 42);
        assert!(
            t0.elapsed() < Duration::from_millis(1_000),
            "watchdog stalled for {:?}",
            t0.elapsed()
        );
    }

    #[test]
    fn host_registry_executes_builtin_and_external_wasm_library() {
        let mut reg = HostRegistry::builtin_std();
        assert_eq!(
            reg.invoke_i32("std.bits", "popcnt", &[0b10_1101]).unwrap(),
            4
        );
        assert_eq!(reg.invoke_i32("std.math", "gcd", &[48, 18]).unwrap(), 6);
        assert_eq!(
            reg.invoke_i32("std.math", "gcd", &[i32::MIN, 4]).unwrap(),
            4
        );

        // Compile an external Wasm helper library exporting `mix(a, b) -> (a ^ b) + 7`.
        let lib_wasm = wat::parse_str(
            r#"(module (func (export "mix") (param i32 i32) (result i32) local.get 0 local.get 1 i32.xor i32.const 7 i32.add))"#,
        )
        .unwrap();
        let added = reg
            .register_wasm_library("ext.demo", &lib_wasm, 50_000)
            .expect("register wasm library");
        assert_eq!(added.len(), 1);
        assert_eq!(reg.invoke_i32("ext.demo", "mix", &[10, 3]).unwrap(), 16);

        // Caller module importing ext.demo::mix
        let caller_wasm = wat::parse_str(
            r#"(module
                (import "ext.demo" "mix" (func $mix (param i32 i32) (result i32)))
                (func (export "run") (param i32 i32) (result i32)
                    local.get 0
                    local.get 1
                    call $mix
                    i32.const 2
                    i32.mul))"#,
        )
        .unwrap();

        let policy = WasmPolicy {
            allow_imports: true,
            allow_memory: false,
            allow_tables: false,
        };
        let compiled =
            CompiledModule::new_with_host(&caller_wasm, policy, CompileLimits::default(), &reg)
                .expect("compile with host allowlist");
        let least_priv = reg
            .allow_only(&[("ext.demo".into(), "mix".into())])
            .unwrap();
        let out = compiled
            .invoke_i32_return_with_host("run", &[10, 3], Limits::default(), &least_priv)
            .expect("invoke with host");
        assert_eq!(out, 32);

        // Reject caller if allowlist omits ext.demo::mix
        let empty = HostRegistry::new();
        assert!(CompiledModule::new_with_host(
            &caller_wasm,
            policy,
            CompileLimits::default(),
            &empty
        )
        .is_err());
    }

    #[test]
    fn executes_looping_wasm_over_bounded_linear_memory() {
        let wasm = wat::parse_str(
            r#"(module
                (memory (export "memory") 1 1)
                (func (export "sum") (param $ptr i32) (param $len i32) (result i32)
                    (local $i i32)
                    (local $acc i32)
                    (loop $lp
                        (if (i32.lt_s (local.get $i) (local.get $len))
                            (then
                                (local.set $acc
                                    (i32.add (local.get $acc)
                                        (i32.load (i32.add (local.get $ptr) (i32.mul (local.get $i) (i32.const 4))))))
                                (local.set $i (i32.add (local.get $i) (i32.const 1)))
                                (br $lp)
                            )
                        )
                    )
                    (local.get $acc)))"#,
        )
        .unwrap();
        let compiled = CompiledModule::new_with_policy(
            &wasm,
            WasmPolicy {
                allow_imports: false,
                allow_memory: true,
                allow_tables: false,
            },
            CompileLimits::default(),
        )
        .unwrap();
        let mut init_mem = Vec::new();
        for v in [10i32, 20, -3, 15] {
            init_mem.extend_from_slice(&v.to_le_bytes());
        }
        let (sum, _) = compiled
            .invoke_i32_with_memory("sum", &[0, 4], &init_mem, Limits::default(), None)
            .unwrap();
        assert_eq!(sum, 42);

        let xor_wasm = wat::parse_str(
            r#"(module
                (memory (export "memory") 1 1)
                (func (export "xor_byte") (param $ptr i32) (param $mask i32) (result i32)
                    (i32.store8 (local.get $ptr) (i32.xor (i32.load8_u (local.get $ptr)) (local.get $mask)))
                    (i32.load8_u (local.get $ptr))))"#,
        )
        .unwrap();
        let xor_compiled = CompiledModule::new_with_policy(
            &xor_wasm,
            WasmPolicy {
                allow_imports: false,
                allow_memory: true,
                allow_tables: false,
            },
            CompileLimits::default(),
        )
        .unwrap();
        let (out_val, _fuel, mem_out) = xor_compiled
            .invoke_scalar_with_memory_readback(
                "xor_byte",
                &[WasmScalar::I32(1), WasmScalar::I32(0xFF)],
                &[0x10, 0xAB],
                4,
                Limits::default(),
                None,
            )
            .unwrap();
        assert_eq!(out_val, WasmScalar::I32(0x54));
        assert_eq!(mem_out, vec![0x10, 0x54, 0x00, 0x00]);
    }
}
