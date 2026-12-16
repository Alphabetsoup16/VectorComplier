//! CLI handlers for `vectorc link` (`index`, `search`, `inspect`) and shared host-linking helpers.

use std::path::{Path, PathBuf};

use anyhow::{bail, ensure, Context, Result};
use clap::{Args, Subcommand};
use vc_bridge::SafetensorsSpecEncoder;
use vc_link::{
    index_builtin_packs, index_wasm_library, index_wit_file, search_behavioral, search_semantic,
    LatentSymbolTable,
};
use vc_verify::HostRegistry;

use crate::synth::parse_inline_io;

#[derive(Args)]
pub struct LinkArgs {
    #[command(subcommand)]
    pub action: LinkCommand,
}

#[derive(Subcommand)]
pub enum LinkCommand {
    /// Project external `.wasm` libraries, `.wit` specs, and/or built-in capability packs into a `.vlst.json` latent symbol table.
    Index {
        /// Output `.vlst.json` symbol table path.
        #[arg(short = 'o', long)]
        out: PathBuf,
        /// Include built-in deterministic packs (`std.math`, `std.bits`, `std.hash`, `std.signal`).
        #[arg(long)]
        builtin: bool,
        /// External Wasm library to index as `NAMESPACE=PATH.wasm` (repeatable).
        #[arg(long = "wasm", value_name = "NS=PATH")]
        wasms: Vec<String>,
        /// WIT interface file to index (`.wit`, repeatable).
        #[arg(long = "wit")]
        wits: Vec<PathBuf>,
        /// Optional `SpecEncoder` `.safetensors` path (auto-loaded if present).
        #[arg(long, default_value = "models/spec_encoder_v1.safetensors")]
        encoder: PathBuf,
        /// Wasmtime fuel cap per external Wasm call.
        #[arg(long, default_value_t = 50_000)]
        fuel: u64,
        #[arg(long)]
        json: bool,
    },
    /// Query indexed symbols semantically (`--query`) or behaviorally (`--io "a,b->y; ..."`).
    Search {
        /// Optional `.vlst.json` symbol table path.
        #[arg(long)]
        table: Option<PathBuf>,
        /// Include built-in packs if `--table` is omitted or to merge them.
        #[arg(long)]
        builtin: bool,
        /// Natural-language intent query (uses `z_semantic`).
        #[arg(long, conflicts_with = "io")]
        query: Option<String>,
        /// Inline behavioral I/O query (`"48,18->6; 100,25->25"` via `SpecEncoderV2`).
        #[arg(long, allow_hyphen_values = true, conflicts_with = "query")]
        io: Option<String>,
        #[arg(long, default_value = "models/spec_encoder_v1.safetensors")]
        encoder: PathBuf,
        #[arg(long, default_value_t = 5)]
        top: usize,
        #[arg(long)]
        json: bool,
    },
    /// Inspect symbols stored inside a `.vlst.json` latent symbol table.
    Inspect {
        #[arg(long)]
        table: PathBuf,
        #[arg(long)]
        json: bool,
    },
}

pub fn load_link_context(
    table_path: Option<&Path>,
    include_builtin: bool,
    encoder: Option<&SafetensorsSpecEncoder>,
    fuel_per_call: u64,
) -> Result<(LatentSymbolTable, HostRegistry)> {
    let mut table = match table_path {
        Some(p) => LatentSymbolTable::load_json(p)?,
        None => LatentSymbolTable::new(),
    };
    if include_builtin {
        index_builtin_packs(&mut table, encoder)?;
    }
    let base_dir = table_path.and_then(|p| p.parent());
    let registry = table.build_host_registry(base_dir, fuel_per_call)?;
    Ok((table, registry))
}

fn maybe_load_encoder(path: &Path) -> Option<SafetensorsSpecEncoder> {
    if path.is_file() {
        SafetensorsSpecEncoder::from_file(path).ok()
    } else {
        None
    }
}

pub fn run_link(args: LinkArgs) -> Result<()> {
    match args.action {
        LinkCommand::Index {
            out,
            builtin,
            wasms,
            wits,
            encoder,
            fuel,
            json,
        } => {
            ensure!(
                builtin || !wasms.is_empty() || !wits.is_empty(),
                "link index requires --builtin, --wasm NS=PATH, or --wit PATH"
            );
            let enc = maybe_load_encoder(&encoder);
            let mut table = LatentSymbolTable::new();
            let mut indexed = 0usize;

            if builtin {
                indexed += index_builtin_packs(&mut table, enc.as_ref())?;
            }
            for spec in &wasms {
                let (ns, raw_path) = spec.split_once('=').with_context(|| {
                    format!("expected `NAMESPACE=PATH` for --wasm, got `{spec}`")
                })?;
                indexed += index_wasm_library(
                    &mut table,
                    Path::new(raw_path.trim()),
                    ns.trim(),
                    enc.as_ref(),
                    fuel,
                )?;
            }
            for wit_path in &wits {
                indexed += index_wit_file(&mut table, wit_path)?;
            }

            table.save_json(&out)?;
            if json {
                println!(
                    "{}",
                    serde_json::to_string_pretty(&serde_json::json!({
                        "ok": true,
                        "out": out.display().to_string(),
                        "indexed_count": indexed,
                        "total_symbols": table.symbols.len(),
                        "encoder_loaded": enc.is_some(),
                    }))?
                );
            } else {
                println!(
                    "Indexed {} symbols -> {} (total={}, encoder={})",
                    indexed,
                    out.display(),
                    table.symbols.len(),
                    if enc.is_some() {
                        "SpecEncoderV2"
                    } else {
                        "fallback"
                    }
                );
            }
        }
        LinkCommand::Search {
            table: table_path,
            builtin,
            query,
            io,
            encoder,
            top,
            json,
        } => {
            let enc = maybe_load_encoder(&encoder);
            let use_builtin = builtin || table_path.is_none();
            let (table, _) =
                load_link_context(table_path.as_deref(), use_builtin, enc.as_ref(), 50_000)?;
            let matches = if let Some(q) = query.as_deref() {
                search_semantic(&table, q, top)
            } else if let Some(io_raw) = io.as_deref() {
                let cases = parse_inline_io(io_raw)?;
                let arity = cases[0].args.len();
                let refs: Vec<(&[i32], i32)> = cases
                    .iter()
                    .map(|c| (c.args.as_slice(), c.expect_i32))
                    .collect();
                search_behavioral(&table, arity, &refs, enc.as_ref(), top)?
            } else {
                bail!("link search requires `--query` or `--io`");
            };

            if json {
                let items: Vec<_> = matches
                    .iter()
                    .map(|m| {
                        serde_json::json!({
                            "module": m.symbol.module,
                            "name": m.symbol.name,
                            "score": m.score,
                            "reason": m.reason,
                            "params": m.symbol.sig.params.len(),
                            "doc": m.symbol.doc,
                        })
                    })
                    .collect();
                println!("{}", serde_json::to_string_pretty(&items)?);
            } else {
                for (i, m) in matches.iter().enumerate() {
                    println!(
                        "{}. {} ({:.3}, {}) — {}",
                        i + 1,
                        m.symbol.qualified_name(),
                        m.score,
                        m.reason,
                        m.symbol.doc
                    );
                }
            }
        }
        LinkCommand::Inspect { table, json } => {
            let tbl = LatentSymbolTable::load_json(&table)?;
            if json {
                println!("{}", serde_json::to_string_pretty(&tbl)?);
            } else {
                println!(
                    "LatentSymbolTable v{} (dim={}, symbols={}):",
                    tbl.schema_version,
                    tbl.embedding_dim,
                    tbl.symbols.len()
                );
                for sym in &tbl.symbols {
                    println!(
                        "  {} ({} params) — {}",
                        sym.qualified_name(),
                        sym.sig.params.len(),
                        sym.doc
                    );
                }
            }
        }
    }
    Ok(())
}
