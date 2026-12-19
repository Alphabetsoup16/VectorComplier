//! DSSE Ed25519 signed Proof-Carrying Safety Certificate bundles (`v24`, Era 2).
//!
//! Binds a compiled core `.wasm` or `.component.wasm` SHA-256 digest, canonical Program IR v2
//! SHA-256 digest, Wasmtime sandbox policy, execution checks, and formal Z3/Bitwuzla safety
//! contract verdicts inside a tamper-evident `DSSEv1` Ed25519 envelope.

use std::fs;
use std::path::Path;
use std::time::{SystemTime, UNIX_EPOCH};

use anyhow::{ensure, Context, Result};
use base64::{engine::general_purpose::STANDARD as BASE64_STD, Engine as _};
use ed25519_dalek::{Signer, SigningKey, VerifyingKey};
use serde::{Deserialize, Serialize};

use crate::receipt::{ct_eq, dsse_pae, sha256_hex, DsseEnvelope, DsseSignature};

/// Schema version for [`SafetyCertificate`] payloads.
pub const CERTIFICATE_SCHEMA_VERSION: u32 = 1;

/// `DSSEv1` payload type identifying `VectorCompiler` safety certificate bundles.
pub const DSSE_CERT_PAYLOAD_TYPE: &str = "application/vnd.vectorcompiler.certificate+json";

/// Sandbox capability policy attested by a [`SafetyCertificate`].
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct PolicyAttestation {
    pub allow_imports: bool,
    pub allow_memory: bool,
    pub allow_tables: bool,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub memory_pages: Option<u32>,
    pub fuel_limit: u64,
    pub no_unsafe_host: bool,
}

/// Live Wasmtime execution verification summary attested by a [`SafetyCertificate`].
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct ExecutionAttestation {
    pub cases_passed: usize,
    pub cases_total: usize,
    pub max_fuel_used: u64,
    pub component_verified: bool,
}

/// Individual formal safety or equivalence contract attestation.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct ContractAttestation {
    pub kind: String,
    pub proven: bool,
    pub proven_formal: bool,
    pub solver: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub smt2_sha256: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub details: Option<String>,
}

/// Signed machine-checkable safety certificate binding artifact, IR, policy, execution, and SMT proofs.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct SafetyCertificate {
    pub schema_version: u32,
    pub artifact_kind: String,
    pub export_name: String,
    pub artifact_sha256: String,
    pub ir_sha256: String,
    pub policy: PolicyAttestation,
    pub execution: ExecutionAttestation,
    pub contracts: Vec<ContractAttestation>,
    pub all_contracts_proven: bool,
    pub issued_unix_secs: u64,
}

impl SafetyCertificate {
    /// Current UNIX timestamp in seconds.
    #[must_use]
    pub fn now_unix_secs() -> u64 {
        SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .map_or(0, |d| d.as_secs())
    }
}

/// Sign a fully proven [`SafetyCertificate`] into a `DSSEv1` Ed25519 envelope (fail-closed).
pub fn sign_certificate_ed25519(
    cert: &SafetyCertificate,
    signing_key: &SigningKey,
) -> Result<DsseEnvelope> {
    ensure!(
        cert.schema_version == CERTIFICATE_SCHEMA_VERSION,
        "unsupported certificate schema_version {} (expected {CERTIFICATE_SCHEMA_VERSION})",
        cert.schema_version
    );
    let recomputed_all = cert.contracts.iter().all(|c| c.proven && c.proven_formal);
    ensure!(
        cert.all_contracts_proven == recomputed_all,
        "certificate all_contracts_proven flag is inconsistent with individual contract verdicts"
    );
    ensure!(
        cert.all_contracts_proven,
        "refusing to sign safety certificate: one or more contracts are unproven"
    );

    let payload = serde_json::to_vec(cert).context("serialize SafetyCertificate")?;
    let pae = dsse_pae(DSSE_CERT_PAYLOAD_TYPE, &payload);
    let sig = signing_key.sign(&pae);
    let pub_bytes = signing_key.verifying_key().to_bytes();
    let keyid = format!("ed25519:{}", &sha256_hex(&pub_bytes)[..16]);

    Ok(DsseEnvelope {
        payload_type: DSSE_CERT_PAYLOAD_TYPE.to_string(),
        payload: BASE64_STD.encode(&payload),
        signatures: vec![DsseSignature {
            keyid,
            sig: BASE64_STD.encode(sig.to_bytes()),
        }],
    })
}

/// Strict-verify a `DSSEv1` Ed25519 [`SafetyCertificate`] bundle against key, optional artifact bytes,
/// and optional canonical IR bytes (fail-closed on any mismatch or tampering).
pub fn verify_certificate_ed25519(
    envelope: &DsseEnvelope,
    verifying_key: &VerifyingKey,
    artifact_bytes: Option<&[u8]>,
    ir_bytes: Option<&[u8]>,
    require_all_proven: bool,
) -> Result<SafetyCertificate> {
    ensure!(
        envelope.payload_type == DSSE_CERT_PAYLOAD_TYPE,
        "unexpected DSSE certificate payloadType `{}` (expected `{DSSE_CERT_PAYLOAD_TYPE}`)",
        envelope.payload_type
    );
    ensure!(
        !envelope.signatures.is_empty(),
        "DSSE certificate envelope has no signatures"
    );

    let payload_bytes = BASE64_STD
        .decode(envelope.payload.trim())
        .context("decode base64 DSSE certificate payload")?;
    let pae = dsse_pae(&envelope.payload_type, &payload_bytes);
    let expected_keyid = format!("ed25519:{}", &sha256_hex(&verifying_key.to_bytes())[..16]);

    let mut verified = false;
    for entry in &envelope.signatures {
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
    ensure!(
        verified,
        "DSSE Ed25519 certificate signature verification failed"
    );

    let cert: SafetyCertificate =
        serde_json::from_slice(&payload_bytes).context("parse decoded DSSE certificate payload")?;
    ensure!(
        cert.schema_version == CERTIFICATE_SCHEMA_VERSION,
        "unsupported certificate schema_version {} (expected {CERTIFICATE_SCHEMA_VERSION})",
        cert.schema_version
    );

    let recomputed_all = cert.contracts.iter().all(|c| c.proven && c.proven_formal);
    ensure!(
        cert.all_contracts_proven == recomputed_all,
        "decoded certificate all_contracts_proven flag does not match contract entries"
    );
    if require_all_proven {
        ensure!(
            cert.all_contracts_proven,
            "certificate contains unproven or non-formal contract verdicts"
        );
    }

    if let Some(artifact) = artifact_bytes {
        let actual = sha256_hex(artifact);
        ensure!(
            ct_eq(actual.as_bytes(), cert.artifact_sha256.as_bytes()),
            "artifact SHA-256 mismatch: cert={}, actual={actual}",
            cert.artifact_sha256
        );
    }
    if let Some(ir) = ir_bytes {
        let actual = sha256_hex(ir);
        ensure!(
            ct_eq(actual.as_bytes(), cert.ir_sha256.as_bytes()),
            "IR SHA-256 mismatch: cert={}, actual={actual}",
            cert.ir_sha256
        );
    }

    Ok(cert)
}

/// Load a `DSSEv1` certificate envelope JSON document from disk.
pub fn load_certificate_envelope(path: &Path) -> Result<DsseEnvelope> {
    let bytes =
        fs::read(path).with_context(|| format!("read certificate bundle {}", path.display()))?;
    serde_json::from_slice(&bytes)
        .with_context(|| format!("parse certificate bundle JSON {}", path.display()))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::receipt::{
        generate_ed25519_keypair, parse_ed25519_signing_key, parse_ed25519_verifying_key,
    };

    fn sample_cert(artifact: &[u8], ir: &[u8], all_proven: bool) -> SafetyCertificate {
        SafetyCertificate {
            schema_version: CERTIFICATE_SCHEMA_VERSION,
            artifact_kind: "core_wasm".into(),
            export_name: "relu".into(),
            artifact_sha256: sha256_hex(artifact),
            ir_sha256: sha256_hex(ir),
            policy: PolicyAttestation {
                allow_imports: false,
                allow_memory: false,
                allow_tables: false,
                memory_pages: None,
                fuel_limit: 50_000,
                no_unsafe_host: true,
            },
            execution: ExecutionAttestation {
                cases_passed: 3,
                cases_total: 3,
                max_fuel_used: 12,
                component_verified: false,
            },
            contracts: vec![ContractAttestation {
                kind: "non_negative".into(),
                proven: all_proven,
                proven_formal: true,
                solver: "z3".into(),
                smt2_sha256: Some(sha256_hex(b"(check-sat)")),
                details: None,
            }],
            all_contracts_proven: all_proven,
            issued_unix_secs: 1_700_000_000,
        }
    }

    #[test]
    fn sign_verify_roundtrip_and_tamper_resistance() {
        let (sk_hex, pk_hex) = generate_ed25519_keypair().expect("keypair");
        let sk = parse_ed25519_signing_key(&sk_hex).expect("sk");
        let vk = parse_ed25519_verifying_key(&pk_hex).expect("vk");

        let artifact = b"\x00asm\x01\x00\x00\x00demo";
        let ir = b"{\"program_ir_version\":2}";
        let cert = sample_cert(artifact, ir, true);

        let env = sign_certificate_ed25519(&cert, &sk).expect("sign cert");
        let verified = verify_certificate_ed25519(&env, &vk, Some(artifact), Some(ir), true)
            .expect("verify cert");
        assert_eq!(verified, cert);

        // 1-bit artifact tampering must fail.
        let mut bad_artifact = artifact.to_vec();
        bad_artifact[8] ^= 0x01;
        assert!(
            verify_certificate_ed25519(&env, &vk, Some(&bad_artifact), Some(ir), true).is_err()
        );

        // 1-byte payload tampering must fail.
        let mut bad_env = env.clone();
        let mut raw_payload = BASE64_STD.decode(&bad_env.payload).expect("decode payload");
        raw_payload[0] ^= 0x01;
        bad_env.payload = BASE64_STD.encode(&raw_payload);
        assert!(verify_certificate_ed25519(&bad_env, &vk, Some(artifact), Some(ir), true).is_err());

        // Wrong verifying key must fail.
        let (_sk2, pk2_hex) = generate_ed25519_keypair().expect("keypair 2");
        let vk2 = parse_ed25519_verifying_key(&pk2_hex).expect("vk2");
        assert!(verify_certificate_ed25519(&env, &vk2, Some(artifact), Some(ir), true).is_err());

        // Refusing to sign unproven contract.
        let bad_cert = sample_cert(artifact, ir, false);
        assert!(sign_certificate_ed25519(&bad_cert, &sk).is_err());
    }
}
