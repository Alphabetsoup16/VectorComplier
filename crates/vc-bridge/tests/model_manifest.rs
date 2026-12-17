use anyhow::{Context, Result};
use serde::Deserialize;
use sha2::{Digest, Sha256};
use std::collections::BTreeSet;
use std::fs;
use std::path::PathBuf;

#[derive(Debug, Deserialize)]
struct ModelManifest {
    schema_version: u32,
    models: Vec<ModelManifestEntry>,
}

#[derive(Debug, Deserialize)]
struct ModelManifestEntry {
    path: String,
    sha256: String,
    bytes: u64,
    arch: String,
    role: String,
}

#[test]
fn models_manifest_entries_exist_and_match_sha256() -> Result<()> {
    let crate_dir = PathBuf::from(env!("CARGO_MANIFEST_DIR"));
    let root = crate_dir
        .parent()
        .and_then(|p| p.parent())
        .context("locate repo root from vc-bridge")?;
    let manifest_path = root.join("models/manifest.json");
    let raw = fs::read_to_string(&manifest_path)
        .with_context(|| format!("read {}", manifest_path.display()))?;
    let manifest: ModelManifest =
        serde_json::from_str(&raw).context("parse models/manifest.json")?;
    anyhow::ensure!(
        manifest.schema_version == 1,
        "unexpected manifest schema_version {}",
        manifest.schema_version
    );
    anyhow::ensure!(!manifest.models.is_empty(), "manifest.models is empty");

    let mut seen_paths = BTreeSet::new();
    for entry in &manifest.models {
        anyhow::ensure!(
            matches!(entry.role.as_str(), "default" | "experimental" | "legacy"),
            "invalid role `{}` for {}",
            entry.role,
            entry.path
        );
        anyhow::ensure!(!entry.arch.is_empty(), "empty arch for {}", entry.path);
        anyhow::ensure!(
            seen_paths.insert(entry.path.clone()),
            "duplicate manifest entry {}",
            entry.path
        );

        let full = root.join(&entry.path);
        let bytes = fs::read(&full).with_context(|| format!("read {}", full.display()))?;
        anyhow::ensure!(
            bytes.len() as u64 == entry.bytes,
            "{}: byte length mismatch (expected {}, got {})",
            entry.path,
            entry.bytes,
            bytes.len()
        );
        let digest = hex::encode(Sha256::digest(&bytes));
        anyhow::ensure!(
            digest == entry.sha256,
            "{}: sha256 mismatch (expected {}, got {digest})",
            entry.path,
            entry.sha256
        );
    }

    // Ensure every `.safetensors` on disk in `models/` is tracked in `models/manifest.json`.
    let mut on_disk = BTreeSet::new();
    for dir_entry in fs::read_dir(root.join("models")).context("read models directory")? {
        let dir_entry = dir_entry?;
        let p = dir_entry.path();
        if p.extension().and_then(|e| e.to_str()) == Some("safetensors") {
            let name = p
                .file_name()
                .and_then(|n| n.to_str())
                .context("non-utf8 filename")?;
            on_disk.insert(format!("models/{name}"));
        }
    }
    anyhow::ensure!(
        on_disk == seen_paths,
        "models/manifest.json out of sync with models/*.safetensors: disk={on_disk:?}, manifest={seen_paths:?}"
    );
    Ok(())
}
