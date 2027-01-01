//! Detached HMAC-SHA256 signed verification receipts (Proof-Carrying Code).
//!
//! Binds a compiled `.wasm` artifact digest, canonical Program IR digest, optional spec IR and
//! SMT-LIB2 proof query digests, formal solver verdict, concrete case counts, and sandbox policy
//! into a standalone `.vcreceipt.json` document authenticated with an external key.

use std::fs;
use std::path::{Path, PathBuf};
use std::time::{SystemTime, UNIX_EPOCH};

use anyhow::{bail, ensure, Context, Result};
use base64::{engine::general_purpose::STANDARD as BASE64_STD, Engine as _};
use ed25519_dalek::{Signer, SigningKey, VerifyingKey};
use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};

pub const RECEIPT_SCHEMA_VERSION: u32 = 1;
pub const DSSE_PAYLOAD_TYPE: &str = "application/vnd.vectorcompiler.receipt+json";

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

/// Detached DSSE v1 signature entry (`signatures[]`).
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq)]
#[serde(rename_all = "camelCase")]
pub struct DsseSignature {
    #[serde(default, skip_serializing_if = "String::is_empty")]
    pub keyid: String,
    pub sig: String,
}

/// Standard Dead Simple Signing Envelope (`DSSEv1`) wrapping a canonical `VerificationReceipt`.
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq)]
#[serde(rename_all = "camelCase")]
pub struct DsseEnvelope {
    pub payload_type: String,
    pub payload: String,
    pub signatures: Vec<DsseSignature>,
}

/// Loaded `.vcreceipt.json`: either a legacy HMAC-SHA256 receipt or a `DSSEv1` Ed25519 envelope.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum ParsedReceipt {
    Hmac(VerificationReceipt),
    Dsse(DsseEnvelope),
}

/// Compute `DSSEv1` Pre-Authentication Encoding (`PAE`).
pub fn dsse_pae(payload_type: &str, payload: &[u8]) -> Vec<u8> {
    let prefix = format!(
        "DSSEv1 {} {} {} ",
        payload_type.len(),
        payload_type,
        payload.len()
    );
    let mut out = Vec::with_capacity(prefix.len() + payload.len());
    out.extend_from_slice(prefix.as_bytes());
    out.extend_from_slice(payload);
    out
}

fn decode_32byte_hex_or_b64(raw: &str, label: &str) -> Result<[u8; 32]> {
    let trimmed = raw.trim();
    ensure!(!trimmed.is_empty(), "{label} cannot be empty");
    let bytes = if trimmed.len() == 64 && trimmed.bytes().all(|b| b.is_ascii_hexdigit()) {
        hex::decode(trimmed).with_context(|| format!("decode hex {label}"))?
    } else if trimmed.len() == 128 && trimmed.bytes().all(|b| b.is_ascii_hexdigit()) {
        let full = hex::decode(trimmed).with_context(|| format!("decode hex {label}"))?;
        full[..32].to_vec()
    } else {
        let b = BASE64_STD
            .decode(trimmed)
            .with_context(|| format!("decode base64 {label}"))?;
        ensure!(
            b.len() == 32 || b.len() == 64,
            "{label} must decode to 32 or 64 bytes (got {})",
            b.len()
        );
        b[..32].to_vec()
    };
    let mut arr = [0u8; 32];
    arr.copy_from_slice(&bytes[..32]);
    Ok(arr)
}

/// Parse an Ed25519 private signing key seed (32-byte or 64-byte hex/base64).
pub fn parse_ed25519_signing_key(raw: &str) -> Result<SigningKey> {
    let seed = decode_32byte_hex_or_b64(raw, "Ed25519 signing key")?;
    Ok(SigningKey::from_bytes(&seed))
}

/// Parse an Ed25519 public verifying key (32-byte hex/base64).
pub fn parse_ed25519_verifying_key(raw: &str) -> Result<VerifyingKey> {
    let bytes = decode_32byte_hex_or_b64(raw, "Ed25519 public key")?;
    VerifyingKey::from_bytes(&bytes).context("invalid Ed25519 public key bytes")
}

/// Generate a fresh Ed25519 keypair returning lowercase hex `(seed_hex, public_key_hex)`.
pub fn generate_ed25519_keypair() -> Result<(String, String)> {
    #[cfg(unix)]
    let seed = {
        use std::io::Read;
        let mut rng = fs::File::open("/dev/urandom")
            .context("open /dev/urandom for Ed25519 key generation")?;
        let mut bytes = [0u8; 32];
        rng.read_exact(&mut bytes)
            .context("read 32 random bytes from /dev/urandom")?;
        bytes
    };
    #[cfg(not(unix))]
    let seed = {
        let mut h = Sha256::new();
        let nanos = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .map_or(0u128, |d| d.as_nanos());
        h.update(nanos.to_le_bytes());
        h.update(std::process::id().to_le_bytes());
        let d: [u8; 32] = h.finalize().into();
        d
    };
    let sk = SigningKey::from_bytes(&seed);
    let pk = sk.verifying_key();
    Ok((hex::encode(sk.to_bytes()), hex::encode(pk.to_bytes())))
}

impl DsseEnvelope {
    /// Sign raw `payload` bytes with `signing_key` under `DSSEv1` for an arbitrary `payload_type`.
    pub fn sign_bytes_ed25519(
        payload_type: &str,
        payload: &[u8],
        signing_key: &SigningKey,
    ) -> Result<Self> {
        ensure!(
            !payload_type.trim().is_empty(),
            "DSSE payloadType cannot be empty"
        );
        let pae = dsse_pae(payload_type, payload);
        let sig = signing_key.sign(&pae);
        let pub_bytes = signing_key.verifying_key().to_bytes();
        let keyid = format!("ed25519:{}", &sha256_hex(&pub_bytes)[..16]);
        Ok(Self {
            payload_type: payload_type.to_string(),
            payload: BASE64_STD.encode(payload),
            signatures: vec![DsseSignature {
                keyid,
                sig: BASE64_STD.encode(sig.to_bytes()),
            }],
        })
    }

    /// Strict-verify a `DSSEv1` Ed25519 envelope for `expected_payload_type` and return raw payload bytes.
    pub fn verify_bytes_ed25519(
        &self,
        verifying_key: &VerifyingKey,
        expected_payload_type: &str,
    ) -> Result<Vec<u8>> {
        ensure!(
            self.payload_type == expected_payload_type,
            "unexpected DSSE payloadType `{}` (expected `{expected_payload_type}`)",
            self.payload_type
        );
        ensure!(
            !self.signatures.is_empty(),
            "DSSE envelope has no signatures"
        );
        let payload_bytes = BASE64_STD
            .decode(self.payload.trim())
            .context("decode base64 DSSE payload")?;
        let pae = dsse_pae(&self.payload_type, &payload_bytes);
        let expected_keyid = format!("ed25519:{}", &sha256_hex(&verifying_key.to_bytes())[..16]);

        let mut verified = false;
        for entry in &self.signatures {
            if !entry.keyid.is_empty() && entry.keyid != expected_keyid {
                continue;
            }
            let Ok(sig_bytes) = BASE64_STD.decode(entry.sig.trim()) else {
                continue;
            };
            let Ok(sig) = ed25519_dalek::Signature::from_slice(&sig_bytes) else {
                continue;
            };
            if verifying_key.verify_strict(&pae, &sig).is_ok() {
                verified = true;
                break;
            }
        }
        ensure!(verified, "DSSE Ed25519 signature verification failed");
        Ok(payload_bytes)
    }

    /// Sign `receipt` with `signing_key` under `DSSEv1` (`payloadType = application/vnd.vectorcompiler.receipt+json`).
    pub fn sign_receipt_ed25519(
        receipt: &VerificationReceipt,
        signing_key: &SigningKey,
    ) -> Result<Self> {
        ensure!(
            receipt.schema_version == RECEIPT_SCHEMA_VERSION,
            "unsupported receipt schema_version {}",
            receipt.schema_version
        );
        let payload = receipt.canonical_signing_bytes()?;
        Self::sign_bytes_ed25519(DSSE_PAYLOAD_TYPE, &payload, signing_key)
    }

    /// Strict-verify `DSSEv1` Ed25519 signature, decode receipt payload, and check optional `.wasm` digest.
    pub fn verify_ed25519(
        &self,
        verifying_key: &VerifyingKey,
        wasm_bytes: Option<&[u8]>,
    ) -> Result<VerificationReceipt> {
        let payload_bytes = self.verify_bytes_ed25519(verifying_key, DSSE_PAYLOAD_TYPE)?;

        let rec: VerificationReceipt =
            serde_json::from_slice(&payload_bytes).context("parse decoded DSSE receipt payload")?;
        ensure!(
            rec.schema_version == RECEIPT_SCHEMA_VERSION,
            "unsupported receipt schema_version {} (expected {RECEIPT_SCHEMA_VERSION})",
            rec.schema_version
        );
        if let Some(wasm) = wasm_bytes {
            let actual_wasm = sha256_hex(wasm);
            ensure!(
                ct_eq(actual_wasm.as_bytes(), rec.wasm_sha256.as_bytes()),
                "wasm SHA-256 mismatch: receipt={}, actual={actual_wasm}",
                rec.wasm_sha256
            );
        }
        Ok(rec)
    }

    pub fn save_json(&self, path: &Path) -> Result<()> {
        if let Some(parent) = path.parent().filter(|p| !p.as_os_str().is_empty()) {
            fs::create_dir_all(parent)?;
        }
        let body = serde_json::to_string_pretty(self)?;
        fs::write(path, format!("{body}\n"))?;
        Ok(())
    }
}

impl ParsedReceipt {
    /// Load either a legacy HMAC-SHA256 `.vcreceipt.json` or a `DSSEv1` Ed25519 envelope.
    pub fn load_json(path: &Path) -> Result<Self> {
        let bytes = fs::read(path).with_context(|| format!("read receipt {}", path.display()))?;
        let val: serde_json::Value = serde_json::from_slice(&bytes)
            .with_context(|| format!("parse receipt JSON {}", path.display()))?;
        if val.get("payloadType").is_some() && val.get("signatures").is_some() {
            let env: DsseEnvelope = serde_json::from_value(val)
                .with_context(|| format!("parse DSSE envelope {}", path.display()))?;
            Ok(Self::Dsse(env))
        } else {
            let rec: VerificationReceipt = serde_json::from_value(val)
                .with_context(|| format!("parse HMAC receipt {}", path.display()))?;
            Ok(Self::Hmac(rec))
        }
    }
}

/// Verify a detached `.vcreceipt.json` (auto-detecting `DSSEv1` Ed25519 vs legacy HMAC-SHA256).
///
/// Returns `(verified_receipt, scheme, digest_or_sig)`.
pub fn verify_receipt_path(
    receipt_path: &Path,
    key_file: Option<&Path>,
    public_key: Option<&str>,
    wasm_bytes: Option<&[u8]>,
) -> Result<(VerificationReceipt, &'static str, Option<String>)> {
    match ParsedReceipt::load_json(receipt_path)? {
        ParsedReceipt::Dsse(env) => {
            let pk_raw = if let Some(inline) = public_key {
                inline.to_string()
            } else if let Some(kf) = key_file {
                fs::read_to_string(kf)
                    .with_context(|| format!("read Ed25519 public key file {}", kf.display()))?
            } else if let Ok(env_pk) = std::env::var("VECTORC_PUBLIC_KEY") {
                env_pk
            } else {
                bail!("DSSE Ed25519 receipt requires `public_key` or `key_file`");
            };
            let pk = parse_ed25519_verifying_key(&pk_raw)?;
            let rec = env.verify_ed25519(&pk, wasm_bytes)?;
            let sig = env.signatures.first().map(|s| s.sig.clone());
            Ok((rec, "dsse-ed25519", sig))
        }
        ParsedReceipt::Hmac(rec) => {
            ensure!(
                public_key.is_none(),
                "`public_key` applies to DSSE Ed25519 receipts, not legacy HMAC-SHA256 receipts"
            );
            let key = resolve_receipt_key(key_file, false)?;
            rec.verify(&key, wasm_bytes)?;
            let digest = rec.hmac_sha256.clone();
            Ok((rec, "hmac-sha256", digest))
        }
    }
}

/// Resolve an optional Ed25519 private signing key from `explicit_path` or `VECTORC_SIGNING_KEY_FILE`.
pub fn resolve_ed25519_signing_key(explicit_path: Option<&Path>) -> Result<Option<SigningKey>> {
    if let Some(p) = explicit_path {
        let raw = fs::read_to_string(p)
            .with_context(|| format!("read Ed25519 signing key {}", p.display()))?;
        return parse_ed25519_signing_key(&raw).map(Some);
    }
    if let Ok(env_p) = std::env::var("VECTORC_SIGNING_KEY_FILE") {
        let trimmed = env_p.trim();
        if !trimmed.is_empty() {
            let raw = fs::read_to_string(trimmed)
                .with_context(|| format!("read VECTORC_SIGNING_KEY_FILE `{trimmed}`"))?;
            return parse_ed25519_signing_key(&raw).map(Some);
        }
    }
    Ok(None)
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
            tool_version: "1.2.0".to_string(),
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

    #[test]
    fn dsse_ed25519_sign_verify_and_fail_closed_on_tamper() {
        let (sk_hex, pk_hex) = generate_ed25519_keypair().expect("ed25519 keygen");
        let sk = parse_ed25519_signing_key(&sk_hex).expect("parse sk hex");
        let pk = parse_ed25519_verifying_key(&pk_hex).expect("parse pk hex");
        let wasm = b"\x00asm\x01\x00\x00\x00";
        let rec = VerificationReceipt {
            schema_version: RECEIPT_SCHEMA_VERSION,
            tool_version: "1.2.0".to_string(),
            timestamp_unix: 1_700_000_000,
            wasm_sha256: sha256_hex(wasm),
            ir_sha256: sha256_hex(b"{}"),
            spec_ir_sha256: None,
            smt2_sha256: None,
            formal_equivalent: Some(true),
            solver: Some("z3".to_string()),
            cases_passed: 3,
            cases_total: 3,
            wasm_policy: ReceiptPolicy {
                allow_imports: false,
                allow_memory: false,
                fuel: 100_000,
            },
            hmac_sha256: None,
        };
        let env = DsseEnvelope::sign_receipt_ed25519(&rec, &sk).expect("sign dsse");
        assert_eq!(env.payload_type, DSSE_PAYLOAD_TYPE);
        assert_eq!(env.signatures.len(), 1);
        assert!(env.signatures[0].keyid.starts_with("ed25519:"));

        let decoded = env.verify_ed25519(&pk, Some(wasm)).expect("verify dsse");
        assert_eq!(decoded.wasm_sha256, rec.wasm_sha256);

        // Tampered payload rejects
        let mut bad_payload = env.clone();
        let mut raw_payload = BASE64_STD.decode(&bad_payload.payload).expect("b64");
        raw_payload[2] ^= 0x01;
        bad_payload.payload = BASE64_STD.encode(raw_payload);
        assert!(bad_payload.verify_ed25519(&pk, Some(wasm)).is_err());

        // Wrong pubkey rejects
        let (_sk2, pk2_hex) = generate_ed25519_keypair().expect("ed25519 keygen 2");
        let pk2 = parse_ed25519_verifying_key(&pk2_hex).expect("parse pk2");
        assert!(env.verify_ed25519(&pk2, Some(wasm)).is_err());

        // Truncated/corrupted signature rejects
        let mut bad_sig = env.clone();
        bad_sig.signatures[0].sig = BASE64_STD.encode([0u8; 64]);
        assert!(bad_sig.verify_ed25519(&pk, Some(wasm)).is_err());

        // Wasm mismatch rejects
        assert!(env
            .verify_ed25519(&pk, Some(b"\x00asm\x01\x00\x00\x01"))
            .is_err());

        // Auto-detect via verify_receipt_path (both hex and base64 public key accepted)
        let base = std::env::temp_dir().join(format!("vc-dsse-test-{}", std::process::id()));
        fs::create_dir_all(&base).expect("mkdir");
        let p = base.join("r.vcreceipt.json");
        env.save_json(&p).expect("save dsse");
        let (_vr, scheme, _sig) =
            verify_receipt_path(&p, None, Some(&pk_hex), Some(wasm)).expect("auto verify");
        assert_eq!(scheme, "dsse-ed25519");
        let pk_b64 = BASE64_STD.encode(pk.to_bytes());
        verify_receipt_path(&p, None, Some(&pk_b64), Some(wasm)).expect("auto verify b64");
        let _ = fs::remove_dir_all(&base);
    }

    #[test]
    fn dsse_bytes_ed25519_generic_roundtrip_and_tamper() {
        const ATTEST_PT: &str = "application/vnd.vectorcompiler.attestation+json";
        let (sk_hex, pk_hex) = generate_ed25519_keypair().expect("keygen");
        let sk = parse_ed25519_signing_key(&sk_hex).expect("parse sk");
        let pk = parse_ed25519_verifying_key(&pk_hex).expect("parse pk");
        let payload = br#"{"kind":"custom_attestation","subject":"demo_pipeline","passed":true}"#;

        // Empty or whitespace payloadType rejects
        assert!(DsseEnvelope::sign_bytes_ed25519("   ", payload, &sk).is_err());

        let env = DsseEnvelope::sign_bytes_ed25519(ATTEST_PT, payload, &sk).expect("sign bytes");
        assert_eq!(env.payload_type, ATTEST_PT);
        let decoded = env
            .verify_bytes_ed25519(&pk, ATTEST_PT)
            .expect("verify bytes");
        assert_eq!(decoded.as_slice(), payload);

        // Wrong expected payloadType rejects
        assert!(env.verify_bytes_ed25519(&pk, DSSE_PAYLOAD_TYPE).is_err());

        // 1-bit payload tamper rejects
        let mut bad = env.clone();
        let mut raw = BASE64_STD.decode(&bad.payload).expect("b64");
        raw[0] ^= 0x01;
        bad.payload = BASE64_STD.encode(raw);
        assert!(bad.verify_bytes_ed25519(&pk, ATTEST_PT).is_err());

        // Wrong public key rejects
        let (_sk2, pk2_hex) = generate_ed25519_keypair().expect("keygen 2");
        let pk2 = parse_ed25519_verifying_key(&pk2_hex).expect("parse pk2");
        assert!(env.verify_bytes_ed25519(&pk2, ATTEST_PT).is_err());
    }
}
