//! Lightweight pure-Rust WIT (WebAssembly Interface Types) declaration parser.
//!
//! Extracts typed `func(...) -> ...` signatures, enclosing `interface <name>` namespaces,
//! and adjacent `///` doc comments into `LatentSymbol` skeletons without external dependencies.

use anyhow::{bail, Result};
use vc_ir::{FuncSig, ValType};

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct WitFuncDecl {
    pub module: String,
    pub name: String,
    pub sig: FuncSig,
    pub doc: String,
}

fn map_wit_type(raw: &str) -> Result<ValType> {
    match raw.trim() {
        "s32" | "u32" | "i32" | "bool" | "char" => Ok(ValType::I32),
        "s64" | "u64" | "i64" => Ok(ValType::I64),
        "f32" | "float32" => Ok(ValType::F32),
        "f64" | "float64" => Ok(ValType::F64),
        other => bail!("unsupported non-scalar WIT type `{other}`"),
    }
}

fn parse_func_sig_tail(after_colon: &str) -> Result<FuncSig> {
    let rest = after_colon.trim();
    let after_func = rest
        .strip_prefix("func")
        .ok_or_else(|| anyhow::anyhow!("expected `func(...)`"))?
        .trim_start();
    let open = after_func
        .find('(')
        .ok_or_else(|| anyhow::anyhow!("missing `(` in WIT func signature"))?;
    let close = after_func
        .find(')')
        .ok_or_else(|| anyhow::anyhow!("missing `)` in WIT func signature"))?;
    let params_str = after_func[open + 1..close].trim();
    let mut params = Vec::new();
    if !params_str.is_empty() {
        for part in params_str.split(',') {
            let p = part.trim();
            let (_pname, pty) = p
                .split_once(':')
                .ok_or_else(|| anyhow::anyhow!("invalid WIT parameter `{p}`"))?;
            params.push(map_wit_type(pty)?);
        }
    }

    let ret_tail = after_func[close + 1..].trim();
    let results = if let Some(after_arrow) = ret_tail.strip_prefix("->") {
        let ty_str = after_arrow.trim().trim_end_matches(';').trim();
        if ty_str.starts_with('(') {
            bail!("tuple return types are unsupported in Program IR v2");
        }
        vec![map_wit_type(ty_str)?]
    } else {
        bail!("WIT function must return a single scalar value");
    };

    Ok(FuncSig { params, results })
}

/// Parse scalar `interface` function signatures from a `.wit` source string.
pub fn parse_wit_str(src: &str, default_namespace: &str) -> Vec<WitFuncDecl> {
    let mut out = Vec::new();
    let mut current_iface: Option<String> = None;
    let mut brace_depth = 0usize;
    let mut iface_depth = 0usize;
    let mut doc_lines: Vec<String> = Vec::new();

    for raw_line in src.lines() {
        let line = raw_line.trim();
        if line.is_empty() {
            doc_lines.clear();
            continue;
        }
        if let Some(doc) = line.strip_prefix("///").or_else(|| line.strip_prefix("//")) {
            let trimmed = doc.trim();
            if !trimmed.is_empty() {
                doc_lines.push(trimmed.to_string());
            }
            continue;
        }

        if let Some(rest) = line.strip_prefix("interface ") {
            let name = rest
                .split(['{', ' '])
                .next()
                .map(str::trim)
                .filter(|s| !s.is_empty())
                .unwrap_or(default_namespace);
            current_iface = Some(name.to_string());
            iface_depth = brace_depth + line.matches('{').count();
            doc_lines.clear();
        } else if line.contains(": func")
            && !line.starts_with("import ")
            && !line.starts_with("export ")
        {
            if let Some((fn_name_raw, sig_raw)) = line.split_once(':') {
                let fn_name = fn_name_raw.trim();
                if !fn_name.is_empty() {
                    if let Ok(sig) = parse_func_sig_tail(sig_raw) {
                        let module = current_iface
                            .clone()
                            .unwrap_or_else(|| default_namespace.to_string());
                        let doc = if doc_lines.is_empty() {
                            format!("WIT interface declaration `{module}::{fn_name}`")
                        } else {
                            doc_lines.join(" ")
                        };
                        out.push(WitFuncDecl {
                            module,
                            name: fn_name.to_string(),
                            sig,
                            doc,
                        });
                    }
                }
            }
            doc_lines.clear();
        } else if !line.starts_with("use ")
            && !line.starts_with("package ")
            && !line.starts_with("world ")
        {
            doc_lines.clear();
        }

        brace_depth += line.matches('{').count();
        let closes = line.matches('}').count();
        brace_depth = brace_depth.saturating_sub(closes);
        if current_iface.is_some() && brace_depth < iface_depth {
            current_iface = None;
        }
    }

    out
}
