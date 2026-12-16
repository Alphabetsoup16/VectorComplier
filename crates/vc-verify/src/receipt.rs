//! Detached HMAC-SHA256 signed verification receipts (Proof-Carrying Code).
//!
//! Binds a compiled `.wasm` artifact digest, canonical Program IR digest, optional spec IR and
//! SMT-LIB2 proof query digests, formal solver verdict, concrete case counts, and sandbox policy
//! into a standalone `.vcreceipt.json` document authenticated with an external key.

use std::fs;
use std::path::{Path, PathBuf};
use std::time::{SystemTime, UNIX_EPOCH};

use anyhow::{bail, ensure, Context, Result};
use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};

pub const RECEIPT_SCHEMA_VERSION: u32 = 1;

/// Compute lowercase hexadecimal SHA-256 digest of `bytes`.
pub fn sha256_hex(bytes: &[u8]) -> String {
    let mut h = Sha256::new();
    h.update(bytes);
    hex::encode(h.finalize())
}

/// Pure-Rust RFC 2104 HMAC-SHA256 (no `unsafe`, no extra crypto crate needed).
pub fn hmac_sha256(key: &[u8], msg: &[u8]) -> [u8; 32] {
    const BLOCK_SIZE: usize = 64;
    let mut key_block = [0u8; BLOCK_SIZE];
    if key.len() > BLOCK_SIZE {
        let mut hk = Sha256::new();
        hk.update(key);
        let hashed = hk.finalize();
        key_block[..32].copy_from_slice(&hashed);
    } else {
        key_block[..key.len()].copy_from_slice(key);
    }

    let mut ipad = [0x36u8; BLOCK_SIZE];
    let mut opad = [0x5cu8; BLOCK_SIZE];
    for i in 0..BLOCK_SIZE {
        ipad[i] ^= key_block[i];
        opad[i] ^= key_block[i];
    }

    let mut inner = Sha256::new();
    inner.update(ipad);
    inner.update(msg);
    let inner_hash = inner.finalize();

    let mut outer = Sha256::new();
    outer.update(opad);
    outer.update(inner_hash);
    outer.finalize().into()
}

/// Constant-time equality comparison for fixed-width or arbitrary byte slices.
pub fn ct_eq(a: &[u8], b: &[u8]) -> bool {
    if a.len() != b.len() {
        return false;
    }
    let mut diff = 0u8;
    for (&x, &y) in a.iter().zip(b.iter()) {
        diff |= x ^ y;
    }
    diff == 0
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq)]
pub struct ReceiptPolicy {
    pub allow_imports: bool,
    pub allow_memory: bool,
    pub fuel: u64,
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq)]
pub struct VerificationReceipt {
    pub schema_version: u32,
    pub tool_version: String,
    pub timestamp_unix: u64,
    pub wasm_sha256: String,
    pub ir_sha256: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub spec_ir_sha256: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub smt2_sha256: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub formal_equivalent: Option<bool>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub solver: Option<String>,
    pub cases_passed: usize,
    pub cases_total: usize,
    pub wasm_policy: ReceiptPolicy,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub hmac_sha256: Option<String>,
}

#[derive(Serialize)]
struct UnsignedPayload<'a> {
    schema_version: u32,
    tool_version: &'a str,
    timestamp_unix: u64,
    wasm_sha256: &'a str,
    ir_sha256: &'a str,
    spec_ir_sha256: &'a Option<String>,
    smt2_sha256: &'a Option<String>,
    formal_equivalent: Option<bool>,
    solver: &'a Option<String>,
    cases_passed: usize,
    cases_total: usize,
    wasm_policy: &'a ReceiptPolicy,
}

impl VerificationReceipt {
    pub fn now_unix() -> u64 {
        SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .map_or(0, |d| d.as_secs())
    }

    fn canonical_signing_bytes(&self) -> Result<Vec<u8>> {
        let payload = UnsignedPayload {
            schema_version: self.schema_version,
            tool_version: &self.tool_version,
            timestamp_unix: self.timestamp_unix,
            wasm_sha256: &self.wasm_sha256,
            ir_sha256: &self.ir_sha256,
            spec_ir_sha256: &self.spec_ir_sha256,
            smt2_sha256: &self.smt2_sha256,
            formal_equivalent: self.formal_equivalent,
            solver: &self.solver,
            cases_passed: self.cases_passed,
            cases_total: self.cases_total,
            wasm_policy: &self.wasm_policy,
        };
        Ok(serde_json::to_vec(&payload)?)
    }

    /// Sign this receipt in place with `key`, returning the lowercase hex HMAC-SHA256 tag.
    pub fn sign(&mut self, key: &[u8]) -> Result<String> {
        ensure!(!key.is_empty(), "receipt signing key must be non-empty");
        ensure!(
            self.schema_version == RECEIPT_SCHEMA_VERSION,
            "unsupported receipt schema_version {}",
            self.schema_version
        );
        let msg = self.canonical_signing_bytes()?;
        let mac = hex::encode(hmac_sha256(key, &msg));
        self.hmac_sha256 = Some(mac.clone());
        Ok(mac)
    }

    /// Verify schema version, HMAC signature under `key`, and optional `.wasm` SHA-256 digest.
    pub fn verify(&self, key: &[u8], wasm_bytes: Option<&[u8]>) -> Result<()> {
        ensure!(
            !key.is_empty(),
            "receipt verification key must be non-empty"
        );
        ensure!(
            self.schema_version == RECEIPT_SCHEMA_VERSION,
            "unsupported receipt schema_version {} (expected {RECEIPT_SCHEMA_VERSION})",
            self.schema_version
        );
        let sig_hex = self
            .hmac_sha256
            .as_deref()
            .context("receipt missing `hmac_sha256` signature")?;
        let sig_bytes = hex::decode(sig_hex).context("invalid `hmac_sha256` hex")?;
        let msg = self.canonical_signing_bytes()?;
        let expected = hmac_sha256(key, &msg);
        ensure!(
            ct_eq(&sig_bytes, &expected),
            "receipt HMAC-SHA256 signature verification failed"
        );
        if let Some(wasm) = wasm_bytes {
            let actual_wasm = sha256_hex(wasm);
            ensure!(
                ct_eq(actual_wasm.as_bytes(), self.wasm_sha256.as_bytes()),
                "wasm SHA-256 mismatch: receipt={}, actual={actual_wasm}",
                self.wasm_sha256
            );
        }
        Ok(())
    }

    pub fn save_json(&self, path: &Path) -> Result<()> {
        if let Some(parent) = path.parent().filter(|p| !p.as_os_str().is_empty()) {
            fs::create_dir_all(parent)?;
        }
        let body = serde_json::to_string_pretty(self)?;
        fs::write(path, format!("{body}\n"))?;
        Ok(())
    }

    pub fn load_json(path: &Path) -> Result<Self> {
        let bytes = fs::read(path).with_context(|| format!("read receipt {}", path.display()))?;
        let r: Self = serde_json::from_slice(&bytes)
            .with_context(|| format!("parse receipt {}", path.display()))?;
        Ok(r)
    }
}

/// Resolve default key location (`VECTORC_RECEIPT_KEY_FILE` or `~/.config/vectorcompiler/receipt.key`).
pub fn default_receipt_key_path() -> Result<PathBuf> {
    if let Ok(p) = std::env::var("VECTORC_RECEIPT_KEY_FILE") {
        let trimmed = p.trim();
        if !trimmed.is_empty() {
            return Ok(PathBuf::from(trimmed));
        }
    }
    let home = std::env::var_os("HOME")
        .map(PathBuf::from)
        .context("neither VECTORC_RECEIPT_KEY_FILE nor HOME is set")?;
    Ok(home
        .join(".config")
        .join("vectorcompiler")
        .join("receipt.key"))
}

/// Read the receipt signing key (creating an external 256-bit key if `create_if_missing` is true).
pub fn resolve_receipt_key(
    explicit_path: Option<&Path>,
    create_if_missing: bool,
) -> Result<Vec<u8>> {
    let path = match explicit_path {
        Some(p) => p.to_path_buf(),
        None => default_receipt_key_path()?,
    };
    if path.is_file() {
        let raw =
            fs::read(&path).with_context(|| format!("read receipt key {}", path.display()))?;
        let trimmed = String::from_utf8_lossy(&raw).trim().to_string();
        if trimmed.is_empty() {
            bail!("receipt key file `{}` is empty", path.display());
        }
        return Ok(trimmed.into_bytes());
    }
    if !create_if_missing {
        bail!("receipt key file not found at `{}`", path.display());
    }
    if let Some(parent) = path.parent().filter(|p| !p.as_os_str().is_empty()) {
        fs::create_dir_all(parent)?;
    }
    #[cfg(unix)]
    let key_hex = {
        use std::io::Read;
        let mut rng = fs::File::open("/dev/urandom")
            .context("open /dev/urandom for receipt key generation")?;
        let mut bytes = [0u8; 32];
        rng.read_exact(&mut bytes)
            .context("read 32 random bytes from /dev/urandom")?;
        hex::encode(bytes)
    };
    #[cfg(not(unix))]
    let key_hex = {
        let mut seed = Sha256::new();
        let nanos = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .map_or(0u128, |d| d.as_nanos());
        seed.update(nanos.to_le_bytes());
        seed.update(std::process::id().to_le_bytes());
        seed.update(path.to_string_lossy().as_bytes());
        hex::encode(seed.finalize())
    };
    #[cfg(unix)]
    {
        use std::io::Write;
        use std::os::unix::fs::OpenOptionsExt;
        let mut f = fs::OpenOptions::new()
            .create_new(true)
            .write(true)
            .mode(0o600)
            .open(&path)
            .with_context(|| format!("create receipt key {}", path.display()))?;
        writeln!(f, "{key_hex}")?;
    }
    #[cfg(not(unix))]
    {
        fs::write(&path, format!("{key_hex}\n"))
            .with_context(|| format!("create receipt key {}", path.display()))?;
    }
    Ok(key_hex.into_bytes())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn rfc2104_hmac_sha256_known_vector() {
        // RFC 4231 Test Case 2: key = "Jefe", data = "what do ya want for nothing?"
        let mac = hmac_sha256(b"Jefe", b"what do ya want for nothing?");
        assert_eq!(
            hex::encode(mac),
            "5bdcc146bf60754e6a042426089575c75a003f089d2739839dec58b964ec3843"
        );
    }

    #[test]
    fn sign_verify_and_fail_closed_on_tamper() {
        let wasm = b"\x00asm\x01\x00\x00\x00";
        let mut rec = VerificationReceipt {
            schema_version: RECEIPT_SCHEMA_VERSION,
            tool_version: "0.6.0".to_string(),
            timestamp_unix: 1_700_000_000,
            wasm_sha256: sha256_hex(wasm),
            ir_sha256: sha256_hex(b"{}"),
            spec_ir_sha256: Some(sha256_hex(b"spec")),
            smt2_sha256: Some(sha256_hex(b"(check-sat)")),
            formal_equivalent: Some(true),
            solver: Some("z3".to_string()),
            cases_passed: 4,
            cases_total: 4,
            wasm_policy: ReceiptPolicy {
                allow_imports: false,
                allow_memory: false,
                fuel: 100_000,
            },
            hmac_sha256: None,
        };
        let key = b"super-secret-external-key";
        let tag = rec.sign(key).expect("sign");
        assert_eq!(tag.len(), 64);
        rec.verify(key, Some(wasm)).expect("valid verification");

        // Wrong key rejects
        assert!(rec.verify(b"wrong-key", Some(wasm)).is_err());

        // Wasm 1-byte tamper rejects
        let bad_wasm = b"\x00asm\x01\x00\x00\x01";
        assert!(rec.verify(key, Some(bad_wasm)).is_err());

        // Verdict tamper rejects
        let mut tampered = rec.clone();
        tampered.cases_passed = 999;
        assert!(tampered.verify(key, Some(wasm)).is_err());
    }

    #[test]
    fn resolve_receipt_key_generates_unique_256bit_hex_keys() {
        let base = std::env::temp_dir().join(format!(
            "vc-receipt-key-test-{}-{}",
            std::process::id(),
            SystemTime::now()
                .duration_since(UNIX_EPOCH)
                .map_or(0u128, |d| d.as_nanos())
        ));
        let p1 = base.join("k1.key");
        let p2 = base.join("k2.key");
        let k1 = resolve_receipt_key(Some(&p1), true).expect("create k1");
        let k2 = resolve_receipt_key(Some(&p2), true).expect("create k2");
        assert_eq!(k1.len(), 64);
        assert_eq!(k2.len(), 64);
        assert!(k1.iter().all(u8::is_ascii_hexdigit));
        assert_ne!(k1, k2);
        let k1_reload = resolve_receipt_key(Some(&p1), false).expect("reload k1");
        assert_eq!(k1, k1_reload);
        let _ = fs::remove_dir_all(&base);
    }
}
