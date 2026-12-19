//! Pure-Rust Wasm Component Model WIT (WebAssembly Interface Types) parser and emitter.
//!
//! Supports scalar primitives (`s32`/`u32`/`bool`/`char`/`s64`/`u64`/`f32`/`f64`),
//! Canonical ABI linear-memory slices (`list<T>`, `string` -> `(ptr: i32, len: i32)`),
//! and flat `record` declarations lowered to scalar Program IR v2 parameters.

use std::collections::HashMap;
use std::fmt::Write;

use anyhow::{bail, Result};
use serde::{Deserialize, Serialize};
use vc_ir::{FuncSig, Module, ValType};

#[derive(Clone, Debug, PartialEq, Eq)]
pub enum WitType {
    Scalar(ValType),
    List(ValType),
    String,
    Record(String),
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct WitParam {
    pub name: String,
    pub wit_type: WitType,
    pub core_params: Vec<ValType>,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct WitRecordDecl {
    pub name: String,
    pub fields: Vec<(String, ValType)>,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct WitFuncDecl {
    pub module: String,
    pub name: String,
    pub sig: FuncSig,
    pub doc: String,
    pub wit_params: Vec<WitParam>,
    pub needs_memory: bool,
}

fn map_wit_scalar(raw: &str) -> Result<ValType> {
    match raw.trim() {
        "s8" | "u8" | "s16" | "u16" | "s32" | "u32" | "i32" | "bool" | "char" => Ok(ValType::I32),
        "s64" | "u64" | "i64" => Ok(ValType::I64),
        "f32" | "float32" => Ok(ValType::F32),
        "f64" | "float64" => Ok(ValType::F64),
        other => bail!("unsupported WIT scalar type `{other}`"),
    }
}

fn map_wit_type(
    raw: &str,
    records: &HashMap<String, WitRecordDecl>,
) -> Result<(WitType, Vec<ValType>, bool)> {
    let t = raw.trim();
    if t == "string" {
        return Ok((WitType::String, vec![ValType::I32, ValType::I32], true));
    }
    if let Some(inner) = t.strip_prefix("list<").and_then(|s| s.strip_suffix('>')) {
        let elem = map_wit_scalar(inner)?;
        return Ok((WitType::List(elem), vec![ValType::I32, ValType::I32], true));
    }
    if let Some(rec) = records.get(t) {
        let flat: Vec<ValType> = rec.fields.iter().map(|(_, vt)| *vt).collect();
        return Ok((WitType::Record(rec.name.clone()), flat, false));
    }
    let vt = map_wit_scalar(t)?;
    Ok((WitType::Scalar(vt), vec![vt], false))
}

fn parse_func_sig_tail(
    after_colon: &str,
    records: &HashMap<String, WitRecordDecl>,
) -> Result<(FuncSig, Vec<WitParam>, bool)> {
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
    let mut wit_params = Vec::new();
    let mut needs_memory = false;
    if !params_str.is_empty() {
        for part in params_str.split(',') {
            let p = part.trim();
            let (pname, pty) = p
                .split_once(':')
                .ok_or_else(|| anyhow::anyhow!("invalid WIT parameter `{p}`"))?;
            let (wit_type, core_params, p_mem) = map_wit_type(pty, records)?;
            if p_mem {
                needs_memory = true;
            }
            params.extend(core_params.iter().copied());
            wit_params.push(WitParam {
                name: pname.trim().to_string(),
                wit_type,
                core_params,
            });
        }
    }

    let ret_tail = after_func[close + 1..].trim();
    let results = if let Some(after_arrow) = ret_tail.strip_prefix("->") {
        let ty_str = after_arrow.trim().trim_end_matches(';').trim();
        if ty_str.starts_with('(') {
            bail!("tuple return types are unsupported in Program IR v2");
        }
        vec![map_wit_scalar(ty_str)?]
    } else {
        bail!("WIT function must return a single scalar value");
    };

    Ok((FuncSig { params, results }, wit_params, needs_memory))
}

/// Parse Component Model `interface` declarations (`record`, `list<T>`, `string`, scalars) from `.wit`.
type ActiveRecord = (String, Vec<(String, ValType)>, usize);

pub fn parse_wit_str(src: &str, default_namespace: &str) -> Vec<WitFuncDecl> {
    let mut out = Vec::new();
    let mut records: HashMap<String, WitRecordDecl> = HashMap::new();
    let mut current_iface: Option<String> = None;
    let mut active_record: Option<ActiveRecord> = None;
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

        if let Some((ref rec_name, ref mut fields, rec_depth)) = active_record {
            if line.contains('}')
                && brace_depth.saturating_sub(line.matches('}').count()) < rec_depth
            {
                let completed = fields.clone();
                let name = rec_name.clone();
                records.insert(
                    name.clone(),
                    WitRecordDecl {
                        name,
                        fields: completed,
                    },
                );
                active_record = None;
            } else {
                for seg in line.trim_end_matches(',').split(',') {
                    let s = seg.trim();
                    if let Some((fname, fty)) = s.split_once(':') {
                        if let Ok(vt) = map_wit_scalar(fty) {
                            fields.push((fname.trim().to_string(), vt));
                        }
                    }
                }
            }
        } else if let Some(rest) = line.strip_prefix("record ") {
            let name = rest
                .split(['{', ' '])
                .next()
                .map(str::trim)
                .filter(|s| !s.is_empty())
                .unwrap_or("rec")
                .to_string();
            let rec_depth = brace_depth + line.matches('{').count();
            let mut fields = Vec::new();
            if let Some(after_brace) = line.split_once('{').map(|(_, b)| b) {
                let inner = after_brace.split('}').next().unwrap_or(after_brace);
                for seg in inner.split(',') {
                    let s = seg.trim();
                    if let Some((fname, fty)) = s.split_once(':') {
                        if let Ok(vt) = map_wit_scalar(fty) {
                            fields.push((fname.trim().to_string(), vt));
                        }
                    }
                }
            }
            if line.contains('}') {
                records.insert(name.clone(), WitRecordDecl { name, fields });
            } else {
                active_record = Some((name, fields, rec_depth));
            }
            doc_lines.clear();
        } else if let Some(rest) = line.strip_prefix("interface ") {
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
                    if let Ok((sig, wit_params, needs_memory)) =
                        parse_func_sig_tail(sig_raw, &records)
                    {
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
                            wit_params,
                            needs_memory,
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

fn val_type_to_wit(vt: ValType) -> &'static str {
    match vt {
        ValType::I32 => "s32",
        ValType::I64 => "s64",
        ValType::F32 => "f32",
        ValType::F64 => "f64",
    }
}

/// Emit a Component Model `.wit` interface for a validated [`Module`].
///
/// `slice_params` optionally annotates `(core_param_start_index, wit_type_str)` pairs
/// (for example `(0, "list<u8>")`) that coalesce `(ptr: i32, len: i32)` arguments into
/// Canonical ABI `list<T>` or `string` parameters.
pub fn emit_wit_for_module(
    module: &Module,
    package: &str,
    interface: &str,
    slice_params: Option<&[(usize, &str)]>,
) -> String {
    let mut wit = String::new();
    let _ = writeln!(wit, "package {package};");
    let _ = writeln!(wit);
    let _ = writeln!(wit, "interface {interface} {{");

    let params = &module.func.sig.params;
    let slice_map: HashMap<usize, &str> = slice_params
        .map(|s| s.iter().copied().collect())
        .unwrap_or_default();

    let mut rendered_params = Vec::new();
    let mut idx = 0usize;
    let mut slice_idx = 0usize;
    while idx < params.len() {
        if let Some(&wit_ty) = slice_map.get(&idx) {
            if idx + 1 < params.len()
                && params[idx] == ValType::I32
                && params[idx + 1] == ValType::I32
            {
                rendered_params.push(format!("buf{slice_idx}: {wit_ty}"));
                slice_idx += 1;
                idx += 2;
                continue;
            }
        }
        rendered_params.push(format!("a{idx}: {}", val_type_to_wit(params[idx])));
        idx += 1;
    }

    let ret_str = module
        .func
        .sig
        .results
        .first()
        .copied()
        .map_or("s32", val_type_to_wit);
    let export = if module.export_name.is_empty() {
        "run"
    } else {
        module.export_name.as_str()
    };
    let _ = writeln!(
        wit,
        "    {export}: func({}) -> {ret_str};",
        rendered_params.join(", ")
    );
    let _ = writeln!(wit, "}}");
    wit
}

/// Target host language for generated Component Model wrapper bindings (`v23`).
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum HostLang {
    Rust,
    Python,
    TypeScript,
    Go,
}

impl HostLang {
    /// Parse a case-insensitive host language name (`rust`, `python`, `typescript`/`ts`, `go`).
    #[must_use]
    pub fn parse_name(raw: &str) -> Option<Self> {
        match raw.trim().to_ascii_lowercase().as_str() {
            "rust" | "rs" => Some(Self::Rust),
            "python" | "py" => Some(Self::Python),
            "typescript" | "ts" => Some(Self::TypeScript),
            "go" | "golang" => Some(Self::Go),
            _ => None,
        }
    }
}

struct CoalescedParam {
    name: String,
    wit_type: String,
}

fn coalesce_wit_params(
    module: &Module,
    slice_params: Option<&[(usize, &str)]>,
) -> (Vec<CoalescedParam>, &'static str, String) {
    let params = &module.func.sig.params;
    let slice_map: HashMap<usize, &str> = slice_params
        .map(|s| s.iter().copied().collect())
        .unwrap_or_default();

    let mut out = Vec::new();
    let mut idx = 0usize;
    let mut slice_idx = 0usize;
    while idx < params.len() {
        if let Some(&wit_ty) = slice_map.get(&idx) {
            if idx + 1 < params.len()
                && params[idx] == ValType::I32
                && params[idx + 1] == ValType::I32
            {
                out.push(CoalescedParam {
                    name: format!("buf{slice_idx}"),
                    wit_type: wit_ty.to_string(),
                });
                slice_idx += 1;
                idx += 2;
                continue;
            }
        }
        out.push(CoalescedParam {
            name: format!("a{idx}"),
            wit_type: val_type_to_wit(params[idx]).to_string(),
        });
        idx += 1;
    }

    let ret_str = module
        .func
        .sig
        .results
        .first()
        .copied()
        .map_or("s32", val_type_to_wit);
    let export = if module.export_name.is_empty() {
        "run".to_string()
    } else {
        module.export_name.clone()
    };
    (out, ret_str, export)
}

fn to_snake_ident(name: &str) -> String {
    name.chars()
        .map(|c| if c.is_ascii_alphanumeric() { c } else { '_' })
        .collect()
}

fn to_camel_ident(name: &str) -> String {
    let mut out = String::new();
    let mut upper = false;
    for c in name.chars() {
        if c == '-' || c == '_' || c == '.' {
            upper = !out.is_empty();
        } else if upper {
            out.push(c.to_ascii_uppercase());
            upper = false;
        } else {
            out.push(c);
        }
    }
    if out.is_empty() {
        "run".to_string()
    } else {
        out
    }
}

fn to_pascal_ident(name: &str) -> String {
    let camel = to_camel_ident(name);
    let mut chars = camel.chars();
    match chars.next() {
        Some(first) => format!("{}{}", first.to_ascii_uppercase(), chars.as_str()),
        None => "Run".to_string(),
    }
}

fn emit_rust_binding(
    package: &str,
    interface: &str,
    export: &str,
    params: &[CoalescedParam],
    ret_wit: &str,
) -> String {
    let fn_ident = to_snake_ident(export);
    let args_sig: Vec<String> = params
        .iter()
        .map(|p| {
            let ty = match p.wit_type.as_str() {
                "string" => "&str",
                "list<u8>" => "&[u8]",
                "list<s32>" => "&[i32]",
                "list<s64>" => "&[i64]",
                "list<f32>" => "&[f32]",
                "s64" => "i64",
                "f32" => "f32",
                "f64" => "f64",
                _ => "i32",
            };
            format!("{}: {ty}", p.name)
        })
        .collect();
    let (ret_ty, ret_arm) = match ret_wit {
        "s64" => ("i64", "Val::S64(v) => Ok(v)"),
        "f32" => ("f32", "Val::Float32(v) => Ok(v)"),
        "f64" => ("f64", "Val::Float64(v) => Ok(v)"),
        _ => ("i32", "Val::S32(v) => Ok(v)"),
    };
    let val_exprs: Vec<String> = params
        .iter()
        .map(|p| match p.wit_type.as_str() {
            "string" => format!("Val::String({}.to_string())", p.name),
            "list<u8>" => format!(
                "Val::List({}.iter().copied().map(Val::U8).collect())",
                p.name
            ),
            "list<s32>" => format!(
                "Val::List({}.iter().copied().map(Val::S32).collect())",
                p.name
            ),
            "list<s64>" => format!(
                "Val::List({}.iter().copied().map(Val::S64).collect())",
                p.name
            ),
            "list<f32>" => format!(
                "Val::List({}.iter().copied().map(Val::Float32).collect())",
                p.name
            ),
            "s64" => format!("Val::S64({})", p.name),
            "f32" => format!("Val::Float32({})", p.name),
            "f64" => format!("Val::Float64({})", p.name),
            _ => format!("Val::S32({})", p.name),
        })
        .collect();
    let mut s = String::new();
    let _ = writeln!(
        s,
        "// Generated Rust host binding for {package}::{interface}"
    );
    let _ = writeln!(s, "use wasmtime::component::{{Component, Linker, Val}};");
    let _ = writeln!(s, "use wasmtime::{{Config, Engine, Store}};");
    let _ = writeln!(s);
    let _ = writeln!(
        s,
        "pub fn {fn_ident}(component_bytes: &[u8]{}{}) -> anyhow::Result<{ret_ty}> {{",
        if args_sig.is_empty() { "" } else { ", " },
        args_sig.join(", ")
    );
    let _ = writeln!(s, "    let mut cfg = Config::new();");
    let _ = writeln!(s, "    cfg.wasm_component_model(true).consume_fuel(true);");
    let _ = writeln!(s, "    let engine = Engine::new(&cfg)?;");
    let _ = writeln!(
        s,
        "    let component = Component::from_binary(&engine, component_bytes)?;"
    );
    let _ = writeln!(s, "    let mut store = Store::new(&engine, ());");
    let _ = writeln!(s, "    store.set_fuel(50_000)?;");
    let _ = writeln!(s, "    let linker: Linker<()> = Linker::new(&engine);");
    let _ = writeln!(
        s,
        "    let instance = linker.instantiate(&mut store, &component)?;"
    );
    let _ = writeln!(
        s,
        "    let func = instance.get_func(&mut store, \"{export}\").ok_or_else(|| anyhow::anyhow!(\"missing export `{export}`\"))?;"
    );
    let _ = writeln!(s, "    let mut out = [Val::Bool(false)];");
    let _ = writeln!(
        s,
        "    func.call(&mut store, &[{}], &mut out)?;",
        val_exprs.join(", ")
    );
    let _ = writeln!(s, "    match out[0] {{");
    let _ = writeln!(s, "        {ret_arm},");
    let _ = writeln!(
        s,
        "        ref other => anyhow::bail!(\"unexpected component return: {{other:?}}\"),"
    );
    let _ = writeln!(s, "    }}");
    let _ = writeln!(s, "}}");
    s
}

fn emit_python_binding(
    package: &str,
    interface: &str,
    export: &str,
    params: &[CoalescedParam],
    ret_wit: &str,
) -> String {
    let fn_ident = to_snake_ident(export);
    let args_sig: Vec<String> = params
        .iter()
        .map(|p| {
            let ty = match p.wit_type.as_str() {
                "string" => "str",
                "list<u8>" => "bytes",
                "list<s32>" | "list<s64>" => "list[int]",
                "list<f32>" => "list[float]",
                "f32" | "f64" => "float",
                _ => "int",
            };
            format!("{}: {ty}", p.name)
        })
        .collect();
    let ret_ty = match ret_wit {
        "f32" | "f64" => "float",
        _ => "int",
    };
    let arg_entries: Vec<String> = params
        .iter()
        .map(|p| {
            let val_expr = if p.wit_type == "list<u8>" {
                format!("list({})", p.name)
            } else {
                p.name.clone()
            };
            format!(
                "            {{\"type\": \"{}\", \"value\": {val_expr}}},",
                p.wit_type
            )
        })
        .collect();
    let mut s = String::new();
    let _ = writeln!(
        s,
        "# Generated Python host binding for {package}::{interface}"
    );
    let _ = writeln!(s, "from pathlib import Path");
    let _ = writeln!(s, "from vectorcompiler import ManifoldClient");
    let _ = writeln!(s);
    let _ = writeln!(s);
    let _ = writeln!(
        s,
        "def {fn_ident}(client: ManifoldClient, component_path: str | Path{}{}) -> {ret_ty}:",
        if args_sig.is_empty() { "" } else { ", " },
        args_sig.join(", ")
    );
    let _ = writeln!(s, "    res = client.run_component(");
    let _ = writeln!(s, "        export=\"{export}\",");
    let _ = writeln!(s, "        component_path=component_path,");
    let _ = writeln!(s, "        component_args=[");
    for entry in arg_entries {
        let _ = writeln!(s, "{entry}");
    }
    let _ = writeln!(s, "        ],");
    let _ = writeln!(s, "    )");
    let _ = writeln!(s, "    return {ret_ty}(res[\"result\"][\"value\"])");
    s
}

fn emit_typescript_binding(
    package: &str,
    interface: &str,
    export: &str,
    params: &[CoalescedParam],
    ret_wit: &str,
) -> String {
    let fn_ident = to_camel_ident(export);
    let args_sig: Vec<String> = params
        .iter()
        .map(|p| {
            let ty = match p.wit_type.as_str() {
                "string" => "string",
                "list<u8>" => "Uint8Array",
                "list<s32>" => "Int32Array",
                "list<s64>" => "BigInt64Array",
                "list<f32>" => "Float32Array",
                "s64" => "bigint",
                _ => "number",
            };
            format!("{}: {ty}", p.name)
        })
        .collect();
    let ret_ty = match ret_wit {
        "s64" => "bigint",
        _ => "number",
    };
    let call_args: Vec<&str> = params.iter().map(|p| p.name.as_str()).collect();
    let mut s = String::new();
    let _ = writeln!(
        s,
        "// Generated TypeScript (jco) host binding for {package}::{interface}"
    );
    let _ = writeln!(s, "import {{ exports }} from './component.js';");
    let _ = writeln!(s);
    let _ = writeln!(
        s,
        "export function {fn_ident}({}): {ret_ty} {{",
        args_sig.join(", ")
    );
    let _ = writeln!(s, "  return exports['{export}']({});", call_args.join(", "));
    let _ = writeln!(s, "}}");
    s
}

fn emit_go_binding(
    package: &str,
    interface: &str,
    export: &str,
    params: &[CoalescedParam],
    ret_wit: &str,
) -> String {
    let fn_ident = to_pascal_ident(export);
    let args_sig: Vec<String> = params
        .iter()
        .map(|p| {
            let ty = match p.wit_type.as_str() {
                "string" => "string",
                "list<u8>" => "[]byte",
                "list<s32>" => "[]int32",
                "list<s64>" => "[]int64",
                "list<f32>" => "[]float32",
                "s64" => "int64",
                "f32" => "float32",
                "f64" => "float64",
                _ => "int32",
            };
            format!("{} {ty}", p.name)
        })
        .collect();
    let ret_ty = match ret_wit {
        "s64" => "int64",
        "f32" => "float32",
        "f64" => "float64",
        _ => "int32",
    };
    let mut s = String::new();
    let _ = writeln!(
        s,
        "// Generated Go (wazero / Component ABI) host binding for {package}::{interface}"
    );
    let _ = writeln!(s, "package vckernel");
    let _ = writeln!(s);
    let _ = writeln!(s, "import \"context\"");
    let _ = writeln!(s);
    let _ = writeln!(s, "type {fn_ident}Component interface {{");
    let _ = writeln!(
        s,
        "\t{fn_ident}(ctx context.Context{}{}) ({ret_ty}, error)",
        if args_sig.is_empty() { "" } else { ", " },
        args_sig.join(", ")
    );
    let _ = writeln!(s, "}}");
    let _ = writeln!(s);
    let _ = writeln!(
        s,
        "// Exported Canonical ABI symbol: \"{export}\" ({package}#{interface})"
    );
    let _ = writeln!(s, "const {fn_ident}Export = \"{export}\"");
    s
}

/// Emit idiomatic host wrapper glue for calling a compiled Component Model binary
/// from Rust (`wasmtime::component`), Python (`ManifoldClient.run_component`),
/// TypeScript (`jco`), or Go (`wazero` / Component ABI).
pub fn emit_host_binding(
    module: &Module,
    package: &str,
    interface: &str,
    slice_params: Option<&[(usize, &str)]>,
    lang: HostLang,
) -> String {
    let (params, ret_wit, export) = coalesce_wit_params(module, slice_params);
    match lang {
        HostLang::Rust => emit_rust_binding(package, interface, &export, &params, ret_wit),
        HostLang::Python => emit_python_binding(package, interface, &export, &params, ret_wit),
        HostLang::TypeScript => {
            emit_typescript_binding(package, interface, &export, &params, ret_wit)
        }
        HostLang::Go => emit_go_binding(package, interface, &export, &params, ret_wit),
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use vc_ir::{Func, Instr, PROGRAM_IR_VERSION};

    #[test]
    fn parses_component_model_records_lists_strings_and_emits_wit() {
        let src = r"
package demo:slice@0.2.0;

interface codec {
    record span {
        offset: u32,
        scale: f32,
    }

    /// Hash a byte slice under seed
    fnv-hash: func(data: list<u8>, seed: s32) -> s32;
    str-len: func(text: string) -> u32;
    apply-span: func(s: span) -> f32;
}
";
        let decls = parse_wit_str(src, "demo");
        assert_eq!(decls.len(), 3);
        assert_eq!(decls[0].name, "fnv-hash");
        assert!(decls[0].needs_memory);
        assert_eq!(
            decls[0].sig.params,
            vec![ValType::I32, ValType::I32, ValType::I32]
        );
        assert_eq!(decls[0].wit_params[0].wit_type, WitType::List(ValType::I32));
        assert_eq!(decls[1].name, "str-len");
        assert!(decls[1].needs_memory);
        assert_eq!(decls[1].sig.params, vec![ValType::I32, ValType::I32]);
        assert_eq!(decls[2].name, "apply-span");
        assert!(!decls[2].needs_memory);
        assert_eq!(decls[2].sig.params, vec![ValType::I32, ValType::F32]);

        let m = Module {
            program_ir_version: PROGRAM_IR_VERSION,
            export_name: "sum_bytes".into(),
            imports: vec![],
            memory_pages: Some(1),
            helpers: vec![],
            func: Func {
                sig: FuncSig {
                    params: vec![ValType::I32, ValType::I32, ValType::I32],
                    results: vec![ValType::I32],
                },
                locals: vec![],
                body: vec![Instr::LocalGet { index: 2 }, Instr::Return],
            },
        };
        let wit = emit_wit_for_module(&m, "vc:pkg@0.4.0", "slice-ops", Some(&[(0, "list<u8>")]));
        assert!(wit.contains("package vc:pkg@0.4.0;"));
        assert!(wit.contains("sum_bytes: func(buf0: list<u8>, a2: s32) -> s32;"));
        let reparsed = parse_wit_str(&wit, "vc");
        assert_eq!(reparsed.len(), 1);
        assert_eq!(reparsed[0].sig, m.func.sig);
    }

    #[test]
    fn emits_host_bindings_for_all_four_languages() {
        let scalar = Module {
            program_ir_version: PROGRAM_IR_VERSION,
            export_name: "add-pair".into(),
            imports: vec![],
            memory_pages: None,
            helpers: vec![],
            func: Func {
                sig: FuncSig {
                    params: vec![ValType::I32, ValType::I32],
                    results: vec![ValType::I32],
                },
                locals: vec![],
                body: vec![
                    Instr::LocalGet { index: 0 },
                    Instr::LocalGet { index: 1 },
                    Instr::I32Add,
                    Instr::Return,
                ],
            },
        };
        let rs = emit_host_binding(&scalar, "vc:math@1.0.0", "ops", None, HostLang::Rust);
        assert!(rs.contains("pub fn add_pair("));
        assert!(rs.contains("get_func(&mut store, \"add-pair\")"));

        let str_mod = Module {
            program_ir_version: PROGRAM_IR_VERSION,
            export_name: "json-token-count".into(),
            imports: vec![],
            memory_pages: Some(1),
            helpers: vec![],
            func: Func {
                sig: FuncSig {
                    params: vec![ValType::I32, ValType::I32],
                    results: vec![ValType::I32],
                },
                locals: vec![],
                body: vec![Instr::LocalGet { index: 1 }, Instr::Return],
            },
        };
        let py = emit_host_binding(
            &str_mod,
            "vc:json@1.0.0",
            "parser",
            Some(&[(0, "string")]),
            HostLang::Python,
        );
        assert!(py.contains("def json_token_count("));
        assert!(py.contains("buf0: str"));
        assert!(py.contains("client.run_component("));

        let dot_mod = Module {
            program_ir_version: PROGRAM_IR_VERSION,
            export_name: "tabular-i64-dot".into(),
            imports: vec![],
            memory_pages: Some(1),
            helpers: vec![],
            func: Func {
                sig: FuncSig {
                    params: vec![ValType::I32, ValType::I32, ValType::I32, ValType::I32],
                    results: vec![ValType::I64],
                },
                locals: vec![],
                body: vec![Instr::I64Const { value: 0 }, Instr::Return],
            },
        };
        let slices = [(0, "list<s64>"), (2, "list<s64>")];
        let ts = emit_host_binding(
            &dot_mod,
            "vc:tab@1.0.0",
            "kernels",
            Some(&slices),
            HostLang::TypeScript,
        );
        assert!(ts.contains(
            "export function tabularI64Dot(buf0: BigInt64Array, buf1: BigInt64Array): bigint"
        ));
        assert!(ts.contains("exports['tabular-i64-dot'](buf0, buf1)"));

        let go = emit_host_binding(
            &dot_mod,
            "vc:tab@1.0.0",
            "kernels",
            Some(&slices),
            HostLang::Go,
        );
        assert!(go.contains(
            "TabularI64Dot(ctx context.Context, buf0 []int64, buf1 []int64) (int64, error)"
        ));
        assert!(go.contains("const TabularI64DotExport = \"tabular-i64-dot\""));
        assert_eq!(HostLang::parse_name("TS"), Some(HostLang::TypeScript));
        assert_eq!(HostLang::parse_name("py"), Some(HostLang::Python));
        assert_eq!(HostLang::parse_name("invalid"), None);
    }
}
