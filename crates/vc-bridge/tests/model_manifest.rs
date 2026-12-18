use anyhow::{Context, Result};
use serde::Deserialize;
use sha2::{Digest, Sha256};
use std::collections::BTreeSet;
use std::fs;
use std::path::{Path, PathBuf};

#[derive(Debug, Deserialize)]
struct ModelManifest {
    schema_version: u32,
    #[serde(default)]
    release_repo: Option<String>,
    #[serde(default)]
    release_tag: Option<String>,
    models: Vec<ModelManifestEntry>,
}

fn default_storage() -> String {
    "local".to_string()
}

#[derive(Debug, Deserialize)]
struct ModelManifestEntry {
    path: String,
    sha256: String,
    bytes: u64,
    arch: String,
    role: String,
    #[serde(default = "default_storage")]
    storage: String,
    #[serde(default)]
    asset: Option<String>,
}

fn verify_file_sha256(
    path: &Path,
    label: &str,
    expected_bytes: u64,
    expected_sha: &str,
) -> Result<()> {
    let bytes = fs::read(path).with_context(|| format!("read {label} at {}", path.display()))?;
    anyhow::ensure!(
        bytes.len() as u64 == expected_bytes,
        "{label}: byte length mismatch (expected {expected_bytes}, got {})",
        bytes.len()
    );
    let digest = hex::encode(Sha256::digest(&bytes));
    anyhow::ensure!(
        digest == expected_sha,
        "{label}: sha256 mismatch (expected {expected_sha}, got {digest})"
    );
    Ok(())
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
        matches!(manifest.schema_version, 1 | 2),
        "unexpected manifest schema_version {}",
        manifest.schema_version
    );
    anyhow::ensure!(!manifest.models.is_empty(), "manifest.models is empty");

    let cache_dir = std::env::var_os("HOME").map(|h| {
        PathBuf::from(h)
            .join(".cache")
            .join("vectorcompiler")
            .join("models")
    });
    let mut seen_paths = BTreeSet::new();
    let mut required_local = BTreeSet::new();
    for entry in &manifest.models {
        anyhow::ensure!(
            matches!(entry.role.as_str(), "default" | "experimental" | "legacy"),
            "invalid role `{}` for {}",
            entry.role,
            entry.path
        );
        anyhow::ensure!(
            matches!(entry.storage.as_str(), "local" | "release"),
            "invalid storage `{}` for {}",
            entry.storage,
            entry.path
        );
        anyhow::ensure!(!entry.arch.is_empty(), "empty arch for {}", entry.path);
        anyhow::ensure!(
            seen_paths.insert(entry.path.clone()),
            "duplicate manifest entry {}",
            entry.path
        );

        let full = root.join(&entry.path);
        if entry.storage == "local" {
            required_local.insert(entry.path.clone());
            verify_file_sha256(&full, &entry.path, entry.bytes, &entry.sha256)?;
        } else {
            anyhow::ensure!(
                entry.asset.as_deref().is_some_and(|a| !a.is_empty()),
                "release-hosted model `{}` missing non-empty `asset`",
                entry.path
            );
            anyhow::ensure!(
                manifest.release_repo.as_deref().is_some_and(|r| !r.is_empty())
                    && manifest.release_tag.as_deref().is_some_and(|t| !t.is_empty()),
                "manifest must define `release_repo` and `release_tag` when using `storage=release`"
            );
            if full.is_file() {
                verify_file_sha256(&full, &entry.path, entry.bytes, &entry.sha256)?;
            } else if let (Some(cdir), Some(fname)) =
                (&cache_dir, Path::new(&entry.path).file_name())
            {
                let cached = cdir.join(fname);
                if cached.is_file() {
                    verify_file_sha256(&cached, &entry.path, entry.bytes, &entry.sha256)?;
                }
            }
        }
    }

    // Ensure every `.safetensors` on disk in `models/` is tracked in `models/manifest.json`
    // and every `storage="local"` entry is present on disk.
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
        on_disk.is_subset(&seen_paths),
        "untracked models/*.safetensors on disk not in models/manifest.json: disk={on_disk:?}, manifest={seen_paths:?}"
    );
    anyhow::ensure!(
        required_local.is_subset(&on_disk),
        "missing local models/*.safetensors on disk: required={required_local:?}, disk={on_disk:?}"
    );
    Ok(())
}
