//! Zero-trust host capability registry for Latent Dynamic Linking (`vc-verify` / `vc-link`).
//!
//! Host capabilities are strictly explicit, deterministic, bounded-work functions or
//! isolated external `.wasm` library exports. Nothing is ambient: every imported
//! `(module, name)` pair must be both statically allow-listed in `WasmPolicy` and
//! bound in a [`HostRegistry`].

use std::collections::{BTreeMap, HashSet};
use std::sync::Arc;

use anyhow::{bail, ensure, Context, Result};
use serde::{Deserialize, Serialize};
use wasmtime::{Engine, ExternType, FuncType, Linker, Val};

use crate::{CompileLimits, CompiledModule, Limits, WasmPolicy, WasmScalar};

/// Scalar value type shared across host capability contracts.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum HostValType {
    I32,
    I64,
    F32,
    F64,
}

impl HostValType {
    pub fn from_wasmtime(ty: wasmtime::ValType) -> Result<Self> {
        match ty {
            wasmtime::ValType::I32 => Ok(Self::I32),
            wasmtime::ValType::I64 => Ok(Self::I64),
            wasmtime::ValType::F32 => Ok(Self::F32),
            wasmtime::ValType::F64 => Ok(Self::F64),
            other => bail!("unsupported host scalar type `{other:?}`"),
        }
    }

    pub fn to_wasmtime(self) -> wasmtime::ValType {
        match self {
            Self::I32 => wasmtime::ValType::I32,
            Self::I64 => wasmtime::ValType::I64,
            Self::F32 => wasmtime::ValType::F32,
            Self::F64 => wasmtime::ValType::F64,
        }
    }
}

/// Origin of a registered host/library capability.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum HostProviderKind {
    Builtin,
    WasmLibrary,
}

/// Public metadata describing one deterministic host/library function.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct HostFuncMeta {
    pub module: String,
    pub name: String,
    pub params: Vec<HostValType>,
    pub result: HostValType,
    pub doc: String,
    pub tags: Vec<String>,
    pub provider_kind: HostProviderKind,
}

pub type HostCallback = Arc<dyn Fn(&[WasmScalar]) -> Result<WasmScalar> + Send + Sync>;

#[derive(Clone)]
struct HostEntry {
    meta: HostFuncMeta,
    callback: HostCallback,
}

/// Capability-gated registry of host functions and sandboxed external `.wasm` libraries.
#[derive(Clone, Default)]
pub struct HostRegistry {
    entries: BTreeMap<(String, String), HostEntry>,
}

impl HostRegistry {
    pub fn new() -> Self {
        Self::default()
    }

    pub fn len(&self) -> usize {
        self.entries.len()
    }

    pub fn is_empty(&self) -> bool {
        self.entries.is_empty()
    }

    /// Build the default deterministic O(1) standard capability registry:
    /// `std.math`, `std.bits`, `std.hash`, and `std.signal`.
    pub fn builtin_std() -> Self {
        let mut reg = Self::new();
        register_builtin_math(&mut reg);
        register_builtin_bits(&mut reg);
        register_builtin_hash(&mut reg);
        register_builtin_signal(&mut reg);
        reg
    }

    #[allow(clippy::too_many_arguments)]
    pub fn register_i32<F>(
        &mut self,
        module: impl Into<String>,
        name: impl Into<String>,
        arity: usize,
        doc: impl Into<String>,
        tags: &[&str],
        provider_kind: HostProviderKind,
        f: F,
    ) where
        F: Fn(&[i32]) -> i32 + Send + Sync + 'static,
    {
        let module = module.into();
        let name = name.into();
        let params = vec![HostValType::I32; arity];
        let meta = HostFuncMeta {
            module: module.clone(),
            name: name.clone(),
            params,
            result: HostValType::I32,
            doc: doc.into(),
            tags: tags.iter().map(|s| (*s).to_string()).collect(),
            provider_kind,
        };
        let callback: HostCallback = Arc::new(move |args: &[WasmScalar]| {
            ensure!(
                args.len() == arity,
                "host call arity mismatch: expected {arity}, got {}",
                args.len()
            );
            let mut ints = Vec::with_capacity(args.len());
            for a in args {
                match a {
                    WasmScalar::I32(v) => ints.push(*v),
                    other => bail!("expected i32 arg in host call, got {other:?}"),
                }
            }
            Ok(WasmScalar::I32(f(&ints)))
        });
        self.entries
            .insert((module, name), HostEntry { meta, callback });
    }

    pub fn register_scalar(&mut self, meta: HostFuncMeta, callback: HostCallback) -> Result<()> {
        ensure!(!meta.module.trim().is_empty(), "empty host module name");
        ensure!(!meta.name.trim().is_empty(), "empty host symbol name");
        self.entries.insert(
            (meta.module.clone(), meta.name.clone()),
            HostEntry { meta, callback },
        );
        Ok(())
    }

    /// Compile an untrusted external pure-scalar `.wasm` module under strict default isolation
    /// and bind each exported single-result scalar function into `self` under `namespace`.
    pub fn register_wasm_library(
        &mut self,
        namespace: &str,
        wasm_bytes: &[u8],
        fuel_per_call: u64,
    ) -> Result<Vec<HostFuncMeta>> {
        ensure!(!namespace.trim().is_empty(), "namespace must be non-empty");
        let compiled = Arc::new(CompiledModule::new_with_policy(
            wasm_bytes,
            WasmPolicy::default(),
            CompileLimits::default(),
        )?);
        let mut added = Vec::new();
        for export in compiled.module.exports() {
            let ExternType::Func(fty) = export.ty() else {
                continue;
            };
            let results: Vec<wasmtime::ValType> = fty.results().collect();
            if results.len() != 1 {
                continue;
            }
            let Ok(ret_ty) = HostValType::from_wasmtime(results[0].clone()) else {
                continue;
            };
            let mut param_tys = Vec::new();
            let mut supported = true;
            for p in fty.params() {
                if let Ok(ht) = HostValType::from_wasmtime(p) {
                    param_tys.push(ht);
                } else {
                    supported = false;
                    break;
                }
            }
            if !supported {
                continue;
            }
            let export_name = export.name().to_string();
            let mod_ref = Arc::clone(&compiled);
            let exp_clone = export_name.clone();
            let expected_arity = param_tys.len();
            let callback: HostCallback = Arc::new(move |args: &[WasmScalar]| {
                ensure!(
                    args.len() == expected_arity,
                    "wasm library `{exp_clone}` expects {expected_arity} args, got {}",
                    args.len()
                );
                mod_ref.invoke_scalar_return(
                    &exp_clone,
                    args,
                    Limits {
                        fuel: fuel_per_call,
                        max_wall_ms: None,
                    },
                )
            });
            let meta = HostFuncMeta {
                module: namespace.to_string(),
                name: export_name,
                params: param_tys,
                result: ret_ty,
                doc: format!("Sandboxed external Wasm export from namespace `{namespace}`"),
                tags: vec!["wasm".into(), "external".into(), namespace.to_string()],
                provider_kind: HostProviderKind::WasmLibrary,
            };
            self.register_scalar(meta.clone(), callback)?;
            added.push(meta);
        }
        Ok(added)
    }

    pub fn list_meta(&self) -> Vec<HostFuncMeta> {
        self.entries.values().map(|e| e.meta.clone()).collect()
    }

    pub fn get_meta(&self, module: &str, name: &str) -> Option<&HostFuncMeta> {
        self.entries
            .get(&(module.to_string(), name.to_string()))
            .map(|e| &e.meta)
    }

    pub fn allowed_keys(&self) -> HashSet<(String, String)> {
        self.entries.keys().cloned().collect()
    }

    /// Return a narrowed least-privilege [`HostRegistry`] containing only `keys`.
    pub fn allow_only(&self, keys: &[(String, String)]) -> Result<HostRegistry> {
        let mut out = HostRegistry::new();
        for (m, n) in keys {
            let entry = self
                .entries
                .get(&(m.clone(), n.clone()))
                .with_context(|| format!("missing requested host capability `{m}::{n}`"))?;
            out.entries.insert((m.clone(), n.clone()), entry.clone());
        }
        Ok(out)
    }

    pub fn invoke(&self, module: &str, name: &str, args: &[WasmScalar]) -> Result<WasmScalar> {
        let entry = self
            .entries
            .get(&(module.to_string(), name.to_string()))
            .with_context(|| format!("unknown host capability `{module}::{name}`"))?;
        (entry.callback)(args)
    }

    pub fn invoke_i32(&self, module: &str, name: &str, args: &[i32]) -> Result<i32> {
        let sargs: Vec<WasmScalar> = args.iter().copied().map(WasmScalar::I32).collect();
        match self.invoke(module, name, &sargs)? {
            WasmScalar::I32(v) => Ok(v),
            other => bail!("host call `{module}::{name}` returned non-i32 {other:?}"),
        }
    }

    /// Build a Wasmtime [`Linker`] populated exclusively with the entries of `self`.
    pub(crate) fn build_linker(&self, engine: &Engine) -> Result<Linker<()>> {
        let mut linker = Linker::new(engine);
        for entry in self.entries.values() {
            let params: Vec<wasmtime::ValType> = entry
                .meta
                .params
                .iter()
                .copied()
                .map(HostValType::to_wasmtime)
                .collect();
            let results = [entry.meta.result.to_wasmtime()];
            let fty = FuncType::new(engine, params, results);
            let cb = Arc::clone(&entry.callback);
            let cb_mod = entry.meta.module.clone();
            let cb_name = entry.meta.name.clone();
            linker.func_new(
                &entry.meta.module,
                &entry.meta.name,
                fty,
                move |_caller, params: &[Val], results: &mut [Val]| {
                    let mut sargs = Vec::with_capacity(params.len());
                    for p in params {
                        sargs.push(
                            WasmScalar::from_val(*p)
                                .map_err(|e| wasmtime::Error::msg(format!("{e:#}")))?,
                        );
                    }
                    let out = (cb)(&sargs).map_err(|e| {
                        wasmtime::Error::msg(format!(
                            "host capability `{cb_mod}::{cb_name}` failed: {e:#}"
                        ))
                    })?;
                    if results.len() != 1 {
                        return Err(wasmtime::Error::msg("expected 1 host result slot"));
                    }
                    results[0] = out.to_val();
                    Ok(())
                },
            )?;
        }
        Ok(linker)
    }
}

fn gcd_i32(a: i32, b: i32) -> i32 {
    let mut x = i64::from(a).unsigned_abs();
    let mut y = i64::from(b).unsigned_abs();
    while y != 0 {
        let r = x % y;
        x = y;
        y = r;
    }
    (x as u32) as i32
}

fn register_builtin_math(reg: &mut HostRegistry) {
    reg.register_i32(
        "std.math",
        "gcd",
        2,
        "Greatest common divisor of |a| and |b| (32-bit wrapping return)",
        &["math", "gcd", "number_theory", "divisor"],
        HostProviderKind::Builtin,
        |args| gcd_i32(args[0], args[1]),
    );
    reg.register_i32(
        "std.math",
        "lcm",
        2,
        "Least common multiple of |a| and |b| (0 if either is 0, wrapping 32-bit)",
        &["math", "lcm", "multiple"],
        HostProviderKind::Builtin,
        |args| {
            let x = i64::from(args[0]).unsigned_abs();
            let y = i64::from(args[1]).unsigned_abs();
            if x == 0 || y == 0 {
                return 0;
            }
            let g = u64::from(gcd_i32(args[0], args[1]) as u32);
            x.checked_div(g)
                .map_or(0, |q| (q.wrapping_mul(y) as u32) as i32)
        },
    );
    reg.register_i32(
        "std.math",
        "isqrt",
        1,
        "Floor integer square root of a (0 for negative inputs)",
        &["math", "sqrt", "isqrt", "integer"],
        HostProviderKind::Builtin,
        |args| {
            if args[0] <= 0 {
                return 0;
            }
            let n = args[0] as u64;
            let mut r = (n as f64).sqrt() as u64;
            while (r + 1).saturating_mul(r + 1) <= n {
                r += 1;
            }
            while r.saturating_mul(r) > n {
                r -= 1;
            }
            r as i32
        },
    );
    reg.register_i32(
        "std.math",
        "ipow",
        2,
        "Wrapping integer exponentiation base^exp (0 for negative exp; exp capped to <= 64 steps)",
        &["math", "pow", "exponent"],
        HostProviderKind::Builtin,
        |args| {
            if args[1] < 0 {
                return 0;
            }
            let mut base = args[0];
            let mut exp = args[1] as u32;
            let mut acc = 1i32;
            while exp > 0 {
                if exp & 1 == 1 {
                    acc = acc.wrapping_mul(base);
                }
                base = base.wrapping_mul(base);
                exp >>= 1;
            }
            acc
        },
    );
    reg.register_i32(
        "std.math",
        "clamp",
        3,
        "Clamp x to [lo, hi] (swaps bounds if lo > hi)",
        &["math", "clamp", "bounds"],
        HostProviderKind::Builtin,
        |args| {
            let (lo, hi) = if args[1] <= args[2] {
                (args[1], args[2])
            } else {
                (args[2], args[1])
            };
            args[0].clamp(lo, hi)
        },
    );
    reg.register_i32(
        "std.math",
        "min",
        2,
        "Signed minimum of a and b",
        &["math", "min"],
        HostProviderKind::Builtin,
        |args| args[0].min(args[1]),
    );
    reg.register_i32(
        "std.math",
        "max",
        2,
        "Signed maximum of a and b",
        &["math", "max"],
        HostProviderKind::Builtin,
        |args| args[0].max(args[1]),
    );
    reg.register_i32(
        "std.math",
        "abs",
        1,
        "Two's-complement wrapping absolute value |a|",
        &["math", "abs"],
        HostProviderKind::Builtin,
        |args| args[0].wrapping_abs(),
    );
    reg.register_i32(
        "std.math",
        "sign",
        1,
        "Signum of a (-1, 0, or 1)",
        &["math", "signum", "sign"],
        HostProviderKind::Builtin,
        |args| args[0].signum(),
    );
    reg.register_i32(
        "std.math",
        "div_euclid",
        2,
        "Total Euclidean division a / b (0 if b == 0, wrapping on i32::MIN / -1)",
        &["math", "div", "euclid"],
        HostProviderKind::Builtin,
        |args| {
            if args[1] == 0 {
                0
            } else {
                args[0].wrapping_div_euclid(args[1])
            }
        },
    );
    reg.register_i32(
        "std.math",
        "mod_euclid",
        2,
        "Non-negative Euclidean remainder a mod b (0 if b == 0)",
        &["math", "mod", "rem", "euclid"],
        HostProviderKind::Builtin,
        |args| {
            if args[1] == 0 {
                0
            } else {
                args[0].wrapping_rem_euclid(args[1])
            }
        },
    );
}

fn register_builtin_bits(reg: &mut HostRegistry) {
    reg.register_i32(
        "std.bits",
        "popcnt",
        1,
        "Population count (number of set 1-bits in 32-bit word; useful for Hamming weight/distance)",
        &["bits", "popcnt", "hamming", "count_ones"],
        HostProviderKind::Builtin,
        |args| args[0].count_ones() as i32,
    );
    reg.register_i32(
        "std.bits",
        "clz",
        1,
        "Count leading zero bits in 32-bit word",
        &["bits", "clz", "leading_zeros"],
        HostProviderKind::Builtin,
        |args| args[0].leading_zeros() as i32,
    );
    reg.register_i32(
        "std.bits",
        "ctz",
        1,
        "Count trailing zero bits in 32-bit word",
        &["bits", "ctz", "trailing_zeros"],
        HostProviderKind::Builtin,
        |args| args[0].trailing_zeros() as i32,
    );
    reg.register_i32(
        "std.bits",
        "rotl",
        2,
        "Rotate bits left by (b & 31)",
        &["bits", "rotate", "rotl"],
        HostProviderKind::Builtin,
        |args| (args[0] as u32).rotate_left(args[1] as u32) as i32,
    );
    reg.register_i32(
        "std.bits",
        "rotr",
        2,
        "Rotate bits right by (b & 31)",
        &["bits", "rotate", "rotr"],
        HostProviderKind::Builtin,
        |args| (args[0] as u32).rotate_right(args[1] as u32) as i32,
    );
    reg.register_i32(
        "std.bits",
        "bswap32",
        1,
        "Byte-swap endianness of 32-bit integer",
        &["bits", "endian", "bswap", "bytes"],
        HostProviderKind::Builtin,
        |args| args[0].swap_bytes(),
    );
    reg.register_i32(
        "std.bits",
        "bitrev32",
        1,
        "Reverse all 32 bits of integer",
        &["bits", "reverse", "bitrev"],
        HostProviderKind::Builtin,
        |args| args[0].reverse_bits(),
    );
    reg.register_i32(
        "std.bits",
        "next_pow2",
        1,
        "Smallest power of two >= a (0 on <= 0 or overflow above 2^30)",
        &["bits", "pow2", "align"],
        HostProviderKind::Builtin,
        |args| {
            if args[0] <= 0 {
                1
            } else {
                (args[0] as u32).checked_next_power_of_two().unwrap_or(0) as i32
            }
        },
    );
}

fn register_builtin_hash(reg: &mut HostRegistry) {
    reg.register_i32(
        "std.hash",
        "fnv1a_step",
        2,
        "One FNV-1a 32-bit hash mixing step: (hash ^ (byte & 0xff)) * 0x01000193",
        &["hash", "fnv1a", "checksum"],
        HostProviderKind::Builtin,
        |args| {
            let h = (args[0] as u32) ^ ((args[1] as u32) & 0xff);
            h.wrapping_mul(0x0100_0193) as i32
        },
    );
    reg.register_i32(
        "std.hash",
        "crc32_step",
        2,
        "Single-byte IEEE 802.3 CRC-32 update step (poly 0xEDB88320)",
        &["hash", "crc32", "checksum"],
        HostProviderKind::Builtin,
        |args| {
            let mut crc = (args[0] as u32) ^ ((args[1] as u32) & 0xff);
            for _ in 0..8 {
                let mask = (crc & 1).wrapping_neg();
                crc = (crc >> 1) ^ (0xEDB8_8320 & mask);
            }
            crc as i32
        },
    );
    reg.register_i32(
        "std.hash",
        "murmur3_mix",
        1,
        "MurmurHash3 32-bit fmix32 finalizer avalanche mix",
        &["hash", "murmur3", "mix", "prng"],
        HostProviderKind::Builtin,
        |args| {
            let mut h = args[0] as u32;
            h ^= h >> 16;
            h = h.wrapping_mul(0x85eb_ca6b);
            h ^= h >> 13;
            h = h.wrapping_mul(0xc2b2_ae35);
            h ^= h >> 16;
            h as i32
        },
    );
    reg.register_i32(
        "std.hash",
        "splitmix32",
        1,
        "Deterministic 32-bit mixing bijective hash",
        &["hash", "splitmix", "prng"],
        HostProviderKind::Builtin,
        |args| {
            let mut z = (args[0] as u32).wrapping_add(0x9e37_79b9);
            z = (z ^ (z >> 16)).wrapping_mul(0x21f0_aaad);
            z = (z ^ (z >> 15)).wrapping_mul(0x735a_2d97);
            (z ^ (z >> 15)) as i32
        },
    );
    reg.register_i32(
        "std.hash",
        "djb2_step",
        2,
        "DJB2 hash step: hash * 33 + byte",
        &["hash", "djb2"],
        HostProviderKind::Builtin,
        |args| args[0].wrapping_mul(33).wrapping_add(args[1]),
    );
}

fn register_builtin_signal(reg: &mut HostRegistry) {
    reg.register_i32(
        "std.signal",
        "bps_mul",
        2,
        "Fixed-point basis-points scaling: trunc((val * bps) / 10_000) in i64 without intermediate overflow",
        &["signal", "finance", "bps", "fixed_point"],
        HostProviderKind::Builtin,
        |args| {
            let prod = i64::from(args[0]) * i64::from(args[1]);
            (prod / 10_000) as i32
        },
    );
    reg.register_i32(
        "std.signal",
        "lerp_q16",
        3,
        "Linear interpolation between a and b using Q16 weight t in [0, 65536]",
        &["signal", "lerp", "fixed_point", "dsp"],
        HostProviderKind::Builtin,
        |args| {
            let a = i64::from(args[0]);
            let b = i64::from(args[1]);
            let t = i64::from(args[2]).clamp(0, 65_536);
            (a + (((b - a) * t) >> 16)) as i32
        },
    );
    reg.register_i32(
        "std.signal",
        "sat_add",
        2,
        "Saturating 32-bit signed addition (clamps at i32::MIN / i32::MAX)",
        &["signal", "saturating", "add", "dsp"],
        HostProviderKind::Builtin,
        |args| args[0].saturating_add(args[1]),
    );
    reg.register_i32(
        "std.signal",
        "sat_sub",
        2,
        "Saturating 32-bit signed subtraction (clamps at i32::MIN / i32::MAX)",
        &["signal", "saturating", "sub", "dsp"],
        HostProviderKind::Builtin,
        |args| args[0].saturating_sub(args[1]),
    );
}
