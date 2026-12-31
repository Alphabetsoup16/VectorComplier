//! Shared parsing, I/O, hex, linking, and verification helpers for `vc-manifold` and `vc-cli`.

use std::fs;
use std::io::Read;
use std::path::{Path, PathBuf};
use std::process::Command;

use serde::Deserialize;
use serde_json::{json, Value};
use vc_bridge::TypedSpecEncoder;
use vc_ir::decompile::DecompileLang;
use vc_ir::Module;
use vc_link::{index_builtin_packs, LatentSymbolTable};
use vc_smt::{equivalence_query_smtlib, SolverBackend};
use vc_verify::{
    resolve_ed25519_signing_key, resolve_receipt_key, sha256_hex, CompileLimits, CompiledModule,
    DsseEnvelope, HostRegistry, Limits, ReceiptPolicy, VerificationReceipt, WasmPolicy,
    MAX_WASM_BYTES, RECEIPT_SCHEMA_VERSION,
};

use super::OpError;

pub const MAX_READ_BYTES: u64 = 16 * 1024 * 1024;
const MODELS_MANIFEST_JSON: &str = include_str!("../../../../models/manifest.json");

#[derive(Deserialize)]
struct EmbeddedModelManifest {
    #[serde(default)]
    release_repo: Option<String>,
    #[serde(default)]
    release_tag: Option<String>,
    #[serde(default)]
    models: Vec<EmbeddedModelEntry>,
}

#[derive(Deserialize)]
struct EmbeddedModelEntry {
    path: String,
    sha256: String,
    bytes: u64,
    #[serde(default)]
    asset: Option<String>,
}

fn model_cache_dir() -> Option<PathBuf> {
    std::env::var_os("HOME").map(|h| {
        PathBuf::from(h)
            .join(".cache")
            .join("vectorcompiler")
            .join("models")
    })
}

fn try_autofetch_model(rel_default: &str) -> Option<PathBuf> {
    if std::env::var("MANIFOLD_AUTO_DOWNLOAD").as_deref() != Ok("1") {
        return None;
    }
    let cache_dir = model_cache_dir()?;
    let manifest: EmbeddedModelManifest = serde_json::from_str(MODELS_MANIFEST_JSON).ok()?;
    let repo = manifest.release_repo.as_deref()?;
    let tag = manifest.release_tag.as_deref()?;
    let entry = manifest.models.iter().find(|m| m.path == rel_default)?;
    let asset = entry.asset.as_deref()?;
    let fname = Path::new(rel_default).file_name()?;
    let dest = cache_dir.join(fname);
    if dest.is_file() {
        return Some(dest);
    }

    fs::create_dir_all(&cache_dir).ok()?;
    let base_url = std::env::var("MANIFOLD_MODEL_BASE_URL")
        .unwrap_or_else(|_| format!("https://github.com/{repo}/releases/download/{tag}"));
    let url = format!("{}/{asset}", base_url.trim_end_matches('/'));
    let tmp = cache_dir.join(format!(
        "{}.tmp.{}",
        fname.to_string_lossy(),
        std::process::id()
    ));

    let status = Command::new("curl")
        .args(["-fsSL", "--retry", "2", "-o"])
        .arg(&tmp)
        .arg(&url)
        .status()
        .ok()?;
    if !status.success() {
        let _ = fs::remove_file(&tmp);
        return None;
    }
    let Ok(bytes) = fs::read(&tmp) else {
        let _ = fs::remove_file(&tmp);
        return None;
    };
    if bytes.len() as u64 != entry.bytes || sha256_hex(&bytes) != entry.sha256 {
        let _ = fs::remove_file(&tmp);
        return None;
    }
    if fs::rename(&tmp, &dest).is_err() {
        let _ = fs::remove_file(&tmp);
        return None;
    }
    Some(dest)
}

#[derive(Clone, Debug, Deserialize)]
pub struct IoCaseInput {
    pub args: Vec<i32>,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct CasePair {
    pub args: Vec<i32>,
    pub expect_i32: i32,
}

pub fn decode_hex_bytes(hex_str: &str) -> Result<Vec<u8>, OpError> {
    let raw = hex_str.trim();
    let s = raw.strip_prefix("0x").unwrap_or(raw);
    // Keep compact inputs allocation-free until decoding. Native callers also use spaced bytes.
    let compact;
    let s = if s.bytes().any(|b| b.is_ascii_whitespace()) {
        compact = s
            .chars()
            .filter(|c| !c.is_ascii_whitespace())
            .collect::<String>();
        compact.as_str()
    } else {
        s
    };
    if s.is_empty() && !hex_str.is_empty() {
        return Err(OpError::new(
            "empty hex payload",
            "Supply hex bytes after the prefix.",
        ));
    }
    if !s.len().is_multiple_of(2) {
        return Err(OpError::new(
            "invalid `memory_hex` length (must be even number of hex digits)",
            "Pass even-length hex bytes, e.g. `0a000000`.",
        ));
    }
    let mut out = Vec::with_capacity(s.len() / 2);
    for chunk in s.as_bytes().as_chunks::<2>().0 {
        let pair = std::str::from_utf8(chunk).unwrap_or("");
        let b = u8::from_str_radix(pair, 16).map_err(|_| {
            OpError::new(
                format!("invalid hex byte `{pair}` in `memory_hex`"),
                "Use valid hex characters 0-9a-fA-F.",
            )
        })?;
        out.push(b);
    }
    Ok(out)
}

pub fn encode_hex_bytes(bytes: &[u8]) -> String {
    const HEX: &[u8; 16] = b"0123456789abcdef";
    let mut s = String::with_capacity(bytes.len() * 2);
    for &b in bytes {
        s.push(HEX[(b >> 4) as usize] as char);
        s.push(HEX[(b & 0xf) as usize] as char);
    }
    s
}

pub fn resolve_model_file(
    explicit: Option<&Path>,
    env_key: &str,
    rel_default: &str,
) -> Option<PathBuf> {
    if let Some(p) = explicit {
        return Some(p.to_path_buf());
    }
    if let Ok(env_val) = std::env::var(env_key) {
        let p = PathBuf::from(env_val);
        if p.is_file() {
            return Some(p);
        }
    }
    let rel = PathBuf::from(rel_default);
    if rel.is_file() {
        return Some(rel);
    }
    if let Some(fname) = Path::new(rel_default).file_name() {
        if let Some(cache_dir) = model_cache_dir() {
            let cached = cache_dir.join(fname);
            if cached.is_file() {
                return Some(cached);
            }
        }
    }
    if let Ok(exe) = std::env::current_exe() {
        for ancestor in exe.ancestors().skip(1) {
            let cand = ancestor.join(rel_default);
            if cand.is_file() {
                return Some(cand);
            }
        }
    }
    let manifest_cand = Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("../..")
        .join(rel_default);
    if manifest_cand.is_file() {
        return Some(manifest_cand);
    }
    try_autofetch_model(rel_default)
}

pub fn read_bounded_bytes(path: &Path) -> Result<Vec<u8>, OpError> {
    let f = fs::File::open(path).map_err(|e| {
        OpError::new(
            format!("cannot open `{}`: {e}", path.display()),
            "Verify the file path exists and is readable.",
        )
    })?;
    let mut buf = Vec::new();
    f.take(MAX_READ_BYTES + 1)
        .read_to_end(&mut buf)
        .map_err(|e| {
            OpError::new(
                format!("failed reading `{}`: {e}", path.display()),
                "Check permissions.",
            )
        })?;
    if buf.len() > MAX_WASM_BYTES {
        return Err(OpError::new(
            format!(
                "file `{}` exceeds {MAX_WASM_BYTES} byte limit",
                path.display()
            ),
            "Use smaller Program IR or Wasm modules.",
        ));
    }
    Ok(buf)
}

pub fn parse_module_value(val: &Value) -> Result<Module, OpError> {
    let module: Module = serde_json::from_value(val.clone()).map_err(|e| {
        OpError::new(
            format!("invalid Program IR JSON: {e}"),
            "Read resource `manifold://ir/schema` for the exact Program IR v2 JSON schema.",
        )
    })?;
    vc_ir::validate_module(&module).map_err(ir_err)?;
    Ok(module)
}

pub fn parse_module_path(raw: &str) -> Result<Module, OpError> {
    let bytes = read_bounded_bytes(Path::new(raw))?;
    let module = Module::parse_json_slice(&bytes).map_err(|e| {
        OpError::new(
            format!("invalid Program IR JSON in `{raw}`: {e}"),
            "Read resource `manifold://ir/schema` for the exact Program IR v2 JSON schema.",
        )
    })?;
    vc_ir::validate_module(&module).map_err(ir_err)?;
    Ok(module)
}

pub fn parse_slice_params(raw: Option<&Value>) -> Result<Vec<(usize, &str)>, OpError> {
    let Some(raw) = raw else {
        return Ok(Vec::new());
    };
    let invalid = |field| {
        OpError::new(
            format!("invalid `slice_params` {field}"),
            "Pass an array such as [{\"index\": 0, \"wit_type\": \"list<u8>\"}].",
        )
    };
    raw.as_array()
        .ok_or_else(|| invalid("array"))?
        .iter()
        .map(|item| {
            let index = item
                .get("index")
                .and_then(Value::as_u64)
                .and_then(|n| usize::try_from(n).ok())
                .ok_or_else(|| invalid("index"))?;
            let wit_type = item
                .get("wit_type")
                .and_then(Value::as_str)
                .ok_or_else(|| invalid("wit_type"))?;
            Ok((index, wit_type))
        })
        .collect()
}

pub fn load_single_module(
    args: &serde_json::Map<String, Value>,
    inline_key: &str,
    path_key: &str,
) -> Result<Module, OpError> {
    match (args.get(inline_key), args.get(path_key).and_then(Value::as_str)) {
        (Some(v), _) => parse_module_value(v),
        (None, Some(p)) => parse_module_path(p),
        (None, None) => Err(OpError::new(
            format!("missing `{inline_key}` or `{path_key}`"),
            format!(
                "Provide either an inline `{inline_key}` Program IR v2 JSON object or `{path_key}` file path."
            ),
        )),
    }
}

pub fn ir_err<E: std::fmt::Display>(err: E) -> OpError {
    OpError::new(
        format!("IR validation error: {err}"),
        "Check resource `manifold://ir/schema` or `manifold://diagnostics/catalog` for VCIR_* repair steps.",
    )
}

pub fn parse_opt_lang(raw: Option<&str>) -> Result<Option<DecompileLang>, OpError> {
    match raw {
        Some(s) => Ok(Some(parse_lang(s)?)),
        None => Ok(None),
    }
}

pub fn parse_lang(raw: &str) -> Result<DecompileLang, OpError> {
    match raw.trim().to_ascii_lowercase().as_str() {
        "expr" => Ok(DecompileLang::Expr),
        "rust" => Ok(DecompileLang::Rust),
        "python" => Ok(DecompileLang::Python),
        "c" => Ok(DecompileLang::C),
        other => Err(OpError::new(
            format!("unsupported decompile language `{other}`"),
            "Use one of: `expr`, `rust`, `python`, `c`.",
        )),
    }
}

pub fn parse_solver(raw: Option<&str>) -> Result<SolverBackend, OpError> {
    let s = raw.unwrap_or("auto");
    SolverBackend::parse_name(s).ok_or_else(|| {
        OpError::new(
            format!("unsupported SMT solver `{s}`"),
            "Use one of: `auto`, `z3`, `bitwuzla`, `fuzz`.",
        )
    })
}

/// Parse inline `--io "1,2->3; 40,2->42; -1,1->0"` or zero-arg `"->42"`.
pub fn parse_inline_io(raw: &str) -> Result<Vec<CasePair>, OpError> {
    vc_link::plan::parse_io_str(raw)
        .map(|rows| {
            rows.into_iter()
                .map(|(args, expect_i32)| CasePair { args, expect_i32 })
                .collect()
        })
        .map_err(|e| {
            OpError::new(
                e.to_string(),
                "Use signed i32 examples with consistent arity, e.g. 1,2->3; 40,2->42 or ()->42.",
            )
        })
}

pub fn parse_synth_cases(args: &serde_json::Map<String, Value>) -> Result<Vec<CasePair>, OpError> {
    if let Some(io_raw) = args.get("io").and_then(Value::as_str) {
        return parse_inline_io(io_raw);
    }
    if let Some(arr) = args.get("cases").and_then(Value::as_array) {
        let mut out = Vec::with_capacity(arr.len());
        for item in arr {
            let args_val = item
                .get("args")
                .and_then(|v| serde_json::from_value::<IoCaseInput>(json!({ "args": v })).ok())
                .ok_or_else(|| {
                    OpError::new(
                        "invalid `cases` item",
                        "Each item needs `{args: [i32...], expect_i32: i32}`.",
                    )
                })?;
            let exp = item
                .get("expect_i32")
                .and_then(Value::as_i64)
                .and_then(|n| i32::try_from(n).ok())
                .ok_or_else(|| {
                    OpError::new(
                        "missing/invalid `expect_i32` in case",
                        "Each case requires signed 32-bit `expect_i32`.",
                    )
                })?;
            out.push(CasePair {
                args: args_val.args,
                expect_i32: exp,
            });
        }
        if out.is_empty() {
            return Err(OpError::new(
                "`cases` cannot be empty",
                "Provide at least one I/O example.",
            ));
        }
        let arity = out[0].args.len();
        if !out.iter().all(|c| c.args.len() == arity) {
            return Err(OpError::new(
                "inconsistent arity across `cases`",
                "Ensure every case has identical `args` length.",
            ));
        }
        return Ok(out);
    }
    Err(OpError::new(
        "missing behavioral specification (`io` or `cases`)",
        "Pass `io: \"1,2->3; 40,2->42\"` or structured `cases: [{args: [1,2], expect_i32: 3}]`.",
    ))
}

/// Execution only needs host bindings. Avoid computing search embeddings for builtins.
pub fn execution_registry(
    table_path: Option<&Path>,
    include_builtin: bool,
    fuel: u64,
) -> anyhow::Result<HostRegistry> {
    if include_builtin && table_path.is_none() {
        return Ok(HostRegistry::builtin_std());
    }
    load_link_context(table_path, include_builtin, None, fuel).map(|(_, registry)| registry)
}

pub fn load_link_context(
    table_path: Option<&Path>,
    include_builtin: bool,
    encoder: Option<&TypedSpecEncoder>,
    fuel_per_call: u64,
) -> anyhow::Result<(LatentSymbolTable, HostRegistry)> {
    load_link_context_cached(table_path, include_builtin, encoder, None, fuel_per_call)
}

pub fn load_link_context_cached(
    table_path: Option<&Path>,
    include_builtin: bool,
    encoder: Option<&TypedSpecEncoder>,
    cached_builtins: Option<&LatentSymbolTable>,
    fuel_per_call: u64,
) -> anyhow::Result<(LatentSymbolTable, HostRegistry)> {
    let mut table = match table_path {
        Some(p) => LatentSymbolTable::load_json(p)?,
        None => LatentSymbolTable::new(),
    };
    if include_builtin {
        if let Some(cached) = cached_builtins {
            table.symbols.extend(cached.symbols.iter().cloned());
        } else {
            index_builtin_packs(&mut table, encoder)?;
        }
    }
    let base_dir = table_path.and_then(|p| p.parent());
    let registry = table.build_host_registry(base_dir, fuel_per_call)?;
    Ok((table, registry))
}

pub fn verify_wasm_cases(
    module: &Module,
    wasm: &[u8],
    cases: &[CasePair],
    fuel: u64,
    host_reg: Option<&HostRegistry>,
) -> Result<usize, OpError> {
    let (compiled, allow_keys) = if module.imports.is_empty() {
        (
            CompiledModule::new(wasm)
                .map_err(|e| OpError::new(e.to_string(), "Wasm compile failed"))?,
            None,
        )
    } else {
        let reg = host_reg.ok_or_else(|| {
            OpError::new(
                "imported module lacks host registry",
                "Pass `link_builtin: true` or `link_table`.",
            )
        })?;
        let keys: Vec<(String, String)> = module
            .imports
            .iter()
            .map(|i| (i.module.clone(), i.name.clone()))
            .collect();
        let least_priv = reg
            .allow_only(&keys)
            .map_err(|e| OpError::new(e.to_string(), "Host capability missing."))?;
        let c = CompiledModule::new_with_host(
            wasm,
            WasmPolicy {
                allow_imports: true,
                allow_memory: false,
                allow_tables: false,
            },
            CompileLimits::default(),
            &least_priv,
        )
        .map_err(|e| OpError::new(e.to_string(), "Wasm host compile failed"))?;
        (c, Some(least_priv))
    };

    let mut sess = match &allow_keys {
        Some(least_priv) => compiled.prepare_invoke_with_host(&module.export_name, least_priv),
        None => compiled.prepare_invoke(&module.export_name),
    }
    .map_err(|e| OpError::new(e.to_string(), "Wasm instantiate failed"))?;

    let mut passed = 0usize;
    for c in cases {
        if let Ok(got) = sess.invoke_i32_return(
            &c.args,
            Limits {
                fuel,
                max_wall_ms: None,
            },
        ) {
            if got == c.expect_i32 {
                passed += 1;
            }
        }
    }
    Ok(passed)
}

#[allow(clippy::too_many_arguments)]
pub fn write_verification_receipt(
    receipt_out: Option<&str>,
    wasm: &[u8],
    module: &Module,
    spec_mod: Option<&Module>,
    formal_equivalent: Option<bool>,
    solver: Option<&str>,
    cases_passed: usize,
    cases_total: usize,
    fuel: u64,
    signing_key_file: Option<&str>,
) -> Result<Option<String>, OpError> {
    let Some(path_str) = receipt_out else {
        return Ok(None);
    };
    let ir_bytes = serde_json::to_vec(module)
        .map_err(|e| OpError::new(format!("serialize receipt IR failed: {e}"), "Check IR."))?;
    let spec_bytes =
        match spec_mod {
            Some(s) => Some(serde_json::to_vec(s).map_err(|e| {
                OpError::new(format!("serialize spec IR failed: {e}"), "Check spec.")
            })?),
            None => None,
        };
    let smt2_sha = match spec_mod {
        Some(s) => equivalence_query_smtlib(s, module)
            .ok()
            .map(|q| sha256_hex(q.as_bytes())),
        None => None,
    };

    let mut receipt = VerificationReceipt {
        schema_version: RECEIPT_SCHEMA_VERSION,
        tool_version: env!("CARGO_PKG_VERSION").to_string(),
        timestamp_unix: VerificationReceipt::now_unix(),
        wasm_sha256: sha256_hex(wasm),
        ir_sha256: sha256_hex(&ir_bytes),
        spec_ir_sha256: spec_bytes.as_deref().map(sha256_hex),
        smt2_sha256: smt2_sha,
        formal_equivalent,
        solver: solver.map(ToString::to_string),
        cases_passed,
        cases_total,
        wasm_policy: ReceiptPolicy {
            allow_imports: !module.imports.is_empty(),
            allow_memory: module.memory_pages.is_some(),
            fuel,
        },
        hmac_sha256: None,
    };

    if let Some(sk) = resolve_ed25519_signing_key(signing_key_file.map(Path::new)).map_err(|e| {
        OpError::new(
            format!("resolve Ed25519 signing key failed: {e:#}"),
            "Ensure `signing_key_file` or `VECTORC_SIGNING_KEY_FILE` points to a valid 32-byte hex/base64 key.",
        )
    })? {
        let env = DsseEnvelope::sign_receipt_ed25519(&receipt, &sk)
            .map_err(|e| OpError::new(format!("DSSE sign failed: {e:#}"), "Check Ed25519 key."))?;
        let sig_out = env.signatures.first().map(|s| s.sig.clone());
        env.save_json(Path::new(path_str)).map_err(|e| {
            OpError::new(
                format!("write DSSE receipt `{path_str}` failed: {e:#}"),
                "Verify `receipt_out` parent directory permissions.",
            )
        })?;
        return Ok(sig_out);
    }

    let key = resolve_receipt_key(None, true).map_err(|e| {
        OpError::new(
            format!("resolve receipt signing key failed: {e:#}"),
            "Set `VECTORC_RECEIPT_KEY_FILE` or ensure `~/.config/vectorcompiler/receipt.key` is writable.",
        )
    })?;
    let tag = receipt
        .sign(&key)
        .map_err(|e| OpError::new(format!("sign receipt failed: {e:#}"), "Check signing key."))?;
    receipt.save_json(Path::new(path_str)).map_err(|e| {
        OpError::new(
            format!("write receipt `{path_str}` failed: {e:#}"),
            "Verify `receipt_out` parent directory permissions.",
        )
    })?;
    Ok(Some(tag))
}
