//! Latent symbol table serialization and capability-safe provider reconstruction.

use std::collections::{BTreeMap, HashMap, HashSet, VecDeque};
use std::fs;
use std::path::{Path, PathBuf};

use anyhow::{bail, ensure, Context, Result};
use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};
use vc_bridge::EMBEDDING_DIM;
use vc_ir::{validate_module, FuncSig, ImportDecl, Module, ValType};
use vc_lower_wasm::lower_module;
use vc_verify::{HostFuncMeta, HostProviderKind, HostRegistry, HostValType};

pub const SYMBOL_TABLE_VERSION: u32 = 1;

/// Provenance of a symbol indexed inside [`LatentSymbolTable`].
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(tag = "kind", rename_all = "snake_case")]
pub enum SymbolProvider {
    Builtin,
    WasmFile { path: String, sha256: String },
    InlineIr { module: Module, ir_sha256: String },
    WitOnly { path: String },
}

/// Verification evidence recorded for a [`LatentSymbol`].
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct SymbolEvidence {
    pub status: String,
    pub probes_passed: u32,
    pub probes_total: u32,
    pub checker_version: String,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub assumptions: Vec<String>,
}

/// Side-effect capability class declared by a linked symbol contract.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum SideEffectClass {
    #[default]
    Pure,
    MemRead,
    MemWrite,
}

/// Optional O(1) verification summary attached to a [`LatentSymbol`].
#[derive(Clone, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct RoutineContract {
    #[serde(default)]
    pub side_effect: SideEffectClass,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub result_range: Option<(i32, i32)>,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub callees: Vec<String>,
}

/// Verified contract summaries for built-in pure deterministic `std.*` host symbols.
pub fn default_builtin_contract(module: &str, name: &str) -> Option<RoutineContract> {
    let range = match (module, name) {
        ("std.bits", "popcnt" | "clz" | "ctz") => Some((0, 32)),
        ("std.math", "sign") => Some((-1, 1)),
        ("std.math", "isqrt") => Some((0, 46_340)),
        _ => None,
    };
    if module.starts_with("std.") {
        Some(RoutineContract {
            side_effect: SideEffectClass::Pure,
            result_range: range,
            callees: Vec::new(),
        })
    } else {
        None
    }
}

/// Verify all contract side-effect classes lie in `allowed_effects` and the `callees` graph is acyclic
/// (Kahn's topological sort).
pub fn verify_contract_graph(
    table: &LatentSymbolTable,
    allowed_effects: &[SideEffectClass],
) -> Result<()> {
    let mut nodes: HashSet<String> = HashSet::new();
    let mut adj: HashMap<String, Vec<String>> = HashMap::new();
    let mut indeg: HashMap<String, usize> = HashMap::new();

    for sym in &table.symbols {
        let q = sym.qualified_name();
        nodes.insert(q.clone());
        indeg.entry(q).or_insert(0);
    }

    for sym in &table.symbols {
        let Some(ref contract) = sym.contract else {
            continue;
        };
        ensure!(
            allowed_effects.contains(&contract.side_effect),
            "capability-denied: symbol `{}` declares `{:?}`, allowed={allowed_effects:?}",
            sym.qualified_name(),
            contract.side_effect
        );
        let caller = sym.qualified_name();
        for callee in &contract.callees {
            ensure!(
                callee != &caller,
                "call-cycle: symbol `{caller}` calls itself recursively"
            );
            if nodes.contains(callee) {
                adj.entry(caller.clone()).or_default().push(callee.clone());
                *indeg.entry(callee.clone()).or_insert(0) += 1;
            }
        }
    }

    let mut q: VecDeque<String> = indeg
        .iter()
        .filter(|&(_, &deg)| deg == 0)
        .map(|(k, _)| k.clone())
        .collect();
    let mut visited = 0usize;
    while let Some(u) = q.pop_front() {
        visited += 1;
        if let Some(nbrs) = adj.get(&u) {
            for v in nbrs {
                if let Some(d) = indeg.get_mut(v) {
                    *d -= 1;
                    if *d == 0 {
                        q.push_back(v.clone());
                    }
                }
            }
        }
    }
    ensure!(
        visited == nodes.len(),
        "call-cycle detected across symbol contract graph (visited {visited}/{} symbols)",
        nodes.len()
    );
    Ok(())
}

/// One typed external function projected into `VectorCompiler`'s latent space.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct LatentSymbol {
    pub module: String,
    pub name: String,
    pub sig: FuncSig,
    pub doc: String,
    #[serde(default)]
    pub tags: Vec<String>,
    pub provider: SymbolProvider,
    /// Optional capability & interval summary for O(1) verification and SMT range axioms.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub contract: Option<RoutineContract>,
    /// 256-dim L2-normalized behavioral embedding (via `SpecEncoderV2` over canonical I/O probes).
    #[serde(default)]
    pub z_behavior: Vec<f32>,
    /// 256-dim L2-normalized semantic/signature embedding (name, docs, tags, types).
    #[serde(default)]
    pub z_semantic: Vec<f32>,
    /// Cached outputs on canonical arity probes for fast runtime triage.
    #[serde(default)]
    pub probe_outputs: Vec<i32>,
    /// Part-level semantic embeddings (identifier/module, tags, doc clauses, contract).
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub z_semantic_parts: Vec<Vec<f32>>,
    /// Part-level behavioral embeddings across input regimes / spec-encoder parts.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub z_behavior_parts: Vec<Vec<f32>>,
    /// Stable content-addressed helper identity (`hlp_<16-hex>`).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub semantic_id: Option<String>,
    /// Verification evidence tier and probe summary.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub evidence: Option<SymbolEvidence>,
}

impl LatentSymbol {
    pub fn key(&self) -> (&str, &str) {
        (self.module.as_str(), self.name.as_str())
    }

    pub fn to_import_decl(&self) -> ImportDecl {
        ImportDecl {
            module: self.module.clone(),
            name: self.name.clone(),
            sig: self.sig.clone(),
        }
    }

    pub fn qualified_name(&self) -> String {
        format!("{}::{}", self.module, self.name)
    }
}

/// Persistent `.vlst.json` latent library index mapping external packages to typed latent symbols.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct LatentSymbolTable {
    pub schema_version: u32,
    pub embedding_dim: usize,
    pub symbols: Vec<LatentSymbol>,
}

impl Default for LatentSymbolTable {
    fn default() -> Self {
        Self::new()
    }
}

impl LatentSymbolTable {
    pub fn new() -> Self {
        Self {
            schema_version: SYMBOL_TABLE_VERSION,
            embedding_dim: EMBEDDING_DIM,
            symbols: Vec::new(),
        }
    }

    pub fn load_json(path: &Path) -> Result<Self> {
        let bytes =
            fs::read(path).with_context(|| format!("read symbol table {}", path.display()))?;
        let table: Self = serde_json::from_slice(&bytes)
            .with_context(|| format!("parse symbol table {}", path.display()))?;
        ensure!(
            table.schema_version == SYMBOL_TABLE_VERSION,
            "unsupported symbol table schema_version {} (expected {SYMBOL_TABLE_VERSION})",
            table.schema_version
        );
        ensure!(
            table.embedding_dim == EMBEDDING_DIM,
            "unsupported symbol table embedding_dim {} (expected {EMBEDDING_DIM})",
            table.embedding_dim
        );
        Ok(table)
    }

    pub fn save_json(&self, path: &Path) -> Result<()> {
        if let Some(parent) = path.parent().filter(|p| !p.as_os_str().is_empty()) {
            fs::create_dir_all(parent)?;
        }
        let body = serde_json::to_string_pretty(self)?;
        fs::write(path, format!("{body}\n"))
            .with_context(|| format!("write symbol table {}", path.display()))
    }

    pub fn upsert(&mut self, sym: LatentSymbol) {
        if let Some(existing) = self
            .symbols
            .iter_mut()
            .find(|s| s.module == sym.module && s.name == sym.name)
        {
            *existing = sym;
        } else {
            self.symbols.push(sym);
        }
    }

    /// Insert or update a symbol keyed by its content-addressed `semantic_id`.
    ///
    /// Rejects conflicting aliases (same `(module, name)` mapped to a different `semantic_id`,
    /// or same `semantic_id` mapped to an incompatible `sig` or `contract`).
    pub fn upsert_by_semantic_id(&mut self, sym: LatentSymbol) -> Result<()> {
        let Some(ref new_id) = sym.semantic_id else {
            bail!(
                "symbol `{}::{}` is missing required semantic_id",
                sym.module,
                sym.name
            );
        };
        ensure!(
            !new_id.trim().is_empty(),
            "symbol `{}::{}` has empty semantic_id",
            sym.module,
            sym.name
        );

        let mut replace_idx: Option<usize> = None;
        for (i, existing) in self.symbols.iter().enumerate() {
            let same_name = existing.module == sym.module && existing.name == sym.name;
            let same_id = existing.semantic_id.as_deref() == Some(new_id.as_str());
            if same_name && !same_id {
                bail!(
                    "conflicting alias for `{}::{}`: existing semantic_id={:?}, incoming={new_id}",
                    sym.module,
                    sym.name,
                    existing.semantic_id
                );
            }
            if same_id && (existing.sig != sym.sig || existing.contract != sym.contract) {
                bail!(
                    "incompatible contract/sig for semantic_id `{new_id}`: existing `{}::{}`, incoming `{}::{}`",
                    existing.module,
                    existing.name,
                    sym.module,
                    sym.name
                );
            }
            if same_name && same_id {
                replace_idx = Some(i);
            }
        }

        if let Some(i) = replace_idx {
            self.symbols[i] = sym;
        } else {
            self.symbols.push(sym);
        }
        Ok(())
    }

    pub fn find(&self, module: &str, name: &str) -> Option<&LatentSymbol> {
        self.symbols
            .iter()
            .find(|s| s.module == module && s.name == name)
    }

    /// Reconstruct a verified [`HostRegistry`] containing all executable providers in `self`.
    ///
    /// External `.wasm` libraries and inline IR modules have their SHA-256 hash verified before
    /// loading into the sandbox. `WitOnly` symbols remain strictly non-executable.
    pub fn build_host_registry(
        &self,
        base_dir: Option<&Path>,
        fuel_per_call: u64,
    ) -> Result<HostRegistry> {
        let mut reg = HostRegistry::new();
        let builtins = HostRegistry::builtin_std();
        let mut seen_wasm: BTreeMap<(String, String), String> = BTreeMap::new();
        let mut inline_ir_entries: Vec<(&LatentSymbol, &Module, &str)> = Vec::new();
        let mut builtin_keys: Vec<(String, String)> = Vec::new();

        for sym in &self.symbols {
            match &sym.provider {
                SymbolProvider::Builtin => {
                    builtin_keys.push((sym.module.clone(), sym.name.clone()));
                }
                SymbolProvider::WasmFile { path, sha256 } => {
                    seen_wasm.insert((path.clone(), sym.module.clone()), sha256.clone());
                }
                SymbolProvider::InlineIr { module, ir_sha256 } => {
                    inline_ir_entries.push((sym, module, ir_sha256.as_str()));
                }
                SymbolProvider::WitOnly { .. } => {}
            }
        }

        if !builtin_keys.is_empty() {
            let mut uniq: HashSet<(String, String)> = HashSet::new();
            let filtered: Vec<(String, String)> = builtin_keys
                .into_iter()
                .filter(|k| uniq.insert(k.clone()))
                .collect();
            let allowed = builtins.allow_only(&filtered)?;
            for (raw_meta, key) in allowed.list_meta().into_iter().zip(filtered.iter()) {
                let _ = (raw_meta, key);
            }
            // Merge into reg via builtin invocation delegation.
            for meta in allowed.list_meta() {
                let builtins_ref = builtins.clone();
                let m = meta.module.clone();
                let n = meta.name.clone();
                reg.register_scalar(
                    meta,
                    std::sync::Arc::new(move |args| builtins_ref.invoke(&m, &n, args)),
                )?;
            }
        }

        for ((raw_path, ns), expected_sha) in seen_wasm {
            let resolved = resolve_provider_path(&raw_path, base_dir);
            let bytes = fs::read(&resolved).with_context(|| {
                format!(
                    "read indexed Wasm provider `{}` for namespace `{ns}`",
                    resolved.display()
                )
            })?;
            let actual_sha = sha256_hex(&bytes);
            ensure!(
                actual_sha == expected_sha,
                "SHA-256 mismatch for indexed Wasm provider `{}`: expected {expected_sha}, got {actual_sha}",
                resolved.display()
            );
            reg.register_wasm_library(&ns, &bytes, fuel_per_call)?;
        }

        for (sym, module, expected_sha) in inline_ir_entries {
            let actual_sha = compute_module_ir_sha256(module)?;
            ensure!(
                actual_sha == expected_sha,
                "SHA-256 mismatch for inline IR symbol `{}::{}`: expected {expected_sha}, got {actual_sha}",
                sym.module,
                sym.name
            );
            ensure!(
                module.imports.is_empty(),
                "inline IR symbol `{}::{}` must not declare imports (got {})",
                sym.module,
                sym.name,
                module.imports.len()
            );
            ensure!(
                module.export_name == sym.name,
                "inline IR export_name `{}` does not match symbol name `{}`",
                module.export_name,
                sym.name
            );
            ensure!(
                module.func.sig == sym.sig,
                "inline IR signature for `{}::{}` does not match indexed symbol signature",
                sym.module,
                sym.name
            );
            validate_module(module).with_context(|| {
                format!("validate inline IR symbol `{}::{}`", sym.module, sym.name)
            })?;
            let wasm_bytes = lower_module(module).with_context(|| {
                format!("lower inline IR symbol `{}::{}`", sym.module, sym.name)
            })?;
            reg.register_wasm_library(&sym.module, &wasm_bytes, fuel_per_call)?;
        }

        Ok(reg)
    }
}

/// Compute a deterministic content-addressed helper identity (`hlp_<16-hex>`).
pub fn compute_semantic_id(
    canonical_key: &str,
    sig: &FuncSig,
    contract: Option<&RoutineContract>,
    ir_version: u32,
) -> String {
    fn feed_str(h: &mut Sha256, s: &str) {
        h.update((s.len() as u64).to_le_bytes());
        h.update(s.as_bytes());
    }
    fn feed_valtype(h: &mut Sha256, t: ValType) {
        let tag = match t {
            ValType::I32 => 1u8,
            ValType::I64 => 2u8,
            ValType::F32 => 3u8,
            ValType::F64 => 4u8,
        };
        h.update([tag]);
    }
    let mut h = Sha256::new();
    h.update(ir_version.to_le_bytes());
    feed_str(&mut h, canonical_key);
    h.update((sig.params.len() as u64).to_le_bytes());
    for p in &sig.params {
        feed_valtype(&mut h, *p);
    }
    h.update((sig.results.len() as u64).to_le_bytes());
    for r in &sig.results {
        feed_valtype(&mut h, *r);
    }
    match contract {
        None => h.update([0u8]),
        Some(c) => {
            h.update([1u8]);
            let eff = match c.side_effect {
                SideEffectClass::Pure => 0u8,
                SideEffectClass::MemRead => 1u8,
                SideEffectClass::MemWrite => 2u8,
            };
            h.update([eff]);
            match c.result_range {
                None => h.update([0u8]),
                Some((lo, hi)) => {
                    h.update([1u8]);
                    h.update(lo.to_le_bytes());
                    h.update(hi.to_le_bytes());
                }
            }
            h.update((c.callees.len() as u64).to_le_bytes());
            for callee in &c.callees {
                feed_str(&mut h, callee);
            }
        }
    }
    let digest = hex::encode(h.finalize());
    format!("hlp_{}", &digest[..16])
}

/// Compute SHA-256 hex digest over the canonical JSON serialization of a [`vc_ir::Module`].
pub fn compute_module_ir_sha256(module: &Module) -> Result<String> {
    let json = serde_json::to_vec(module).context("serialize module IR for sha256")?;
    Ok(sha256_hex(&json))
}

pub fn sha256_hex(bytes: &[u8]) -> String {
    let mut h = Sha256::new();
    h.update(bytes);
    hex::encode(h.finalize())
}

fn resolve_provider_path(raw: &str, base_dir: Option<&Path>) -> PathBuf {
    let p = PathBuf::from(raw);
    if p.is_absolute() || p.exists() {
        return p;
    }
    if let Some(dir) = base_dir {
        let joined = dir.join(&p);
        if joined.exists() {
            return joined;
        }
    }
    p
}

pub fn sig_from_host_meta(meta: &HostFuncMeta) -> FuncSig {
    FuncSig {
        params: meta.params.iter().copied().map(valtype_from_host).collect(),
        results: vec![valtype_from_host(meta.result)],
    }
}

pub fn valtype_from_host(t: HostValType) -> ValType {
    match t {
        HostValType::I32 => ValType::I32,
        HostValType::I64 => ValType::I64,
        HostValType::F32 => ValType::F32,
        HostValType::F64 => ValType::F64,
    }
}

pub fn provider_from_host_kind(
    kind: &HostProviderKind,
    raw_path: Option<(&str, &str)>,
) -> Result<SymbolProvider> {
    match (kind, raw_path) {
        (HostProviderKind::Builtin, _) => Ok(SymbolProvider::Builtin),
        (HostProviderKind::WasmLibrary, Some((p, sha))) => Ok(SymbolProvider::WasmFile {
            path: p.to_string(),
            sha256: sha.to_string(),
        }),
        (HostProviderKind::WasmLibrary, None) => {
            bail!("WasmLibrary symbol requires path and sha256")
        }
    }
}
