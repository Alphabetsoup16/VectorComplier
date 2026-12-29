//! Direct Wasm execution, e-graph optimization, Z3 equivalence proof, and decompilation ops.

use std::fs;
use std::path::Path;

use base64::{engine::general_purpose::STANDARD as BASE64_STD, Engine as _};
use serde_json::{json, Value};
use vc_ir::decompile::decompile_module;
use vc_lower_wasm::{lift_wasm_function, lower_component, lower_module};
use vc_refine::{canonicalize_module, EGraphConfig};
use vc_smt::{
    check_safety_contract, diff_trace_against_predicted, equivalence_query_smtlib,
    solver::check_equivalence_with_logic, CompiledI32Ir, SafetyContractSpec,
};
use vc_verify::{
    load_certificate_envelope, parse_ed25519_signing_key, parse_ed25519_verifying_key,
    resolve_ed25519_signing_key, sha256_hex, sign_certificate_ed25519, verify_certificate_ed25519,
    verify_receipt_path, CompileLimits, CompiledComponent, CompiledModule, ContractAttestation,
    DsseEnvelope, ExecutionAttestation, HostRegistry, InvokeSession, Limits, MemoryReadOffset,
    PolicyAttestation, SafetyCertificate, WasmPolicy, WasmScalar, CERTIFICATE_SCHEMA_VERSION,
};

use super::common::{
    decode_hex_bytes, encode_hex_bytes, execution_registry, load_single_module, parse_lang,
    parse_module_path, parse_module_value, parse_slice_params, parse_solver, read_bounded_bytes,
    write_verification_receipt,
};
use super::{OpError, OpOutcome};

// Receipt integrity, equivalence and the method used to decide it are distinct.
// A counterexample suffices to refute equivalence. A sampled pass proves nothing.
fn receipt_evidence(
    method: Option<&str>,
    outcome: Option<bool>,
    imports: bool,
) -> (Option<bool>, Option<bool>) {
    match (method, outcome) {
        (Some("fuzz"), result) => (result.filter(|ok| !ok), Some(false)),
        // Before explicit host replay labels an abstract mismatch could
        // survive even when the linked implementation returned equal values.
        (Some("z3" | "bitwuzla"), Some(false)) if imports => (None, None),
        (
            Some(
                "z3"
                | "bitwuzla"
                | "reflexive-ast"
                | "z3 (fp-div congruence)"
                | "bitwuzla (fp-div congruence)",
            ),
            Some(value),
        ) => (Some(value), Some(true)),
        (
            Some(
                "z3 (QF_UFBV abstract)"
                | "bitwuzla (QF_UFBV abstract)"
                | "concrete refutation"
                | "z3 (host replay)"
                | "bitwuzla (host replay)",
            ),
            Some(false),
        ) => (Some(false), Some(true)),
        _ => (None, None),
    }
}

pub(crate) fn op_verify(args: &serde_json::Map<String, Value>) -> Result<OpOutcome, OpError> {
    if args.contains_key("cert_path") || args.contains_key("cert_bundle") {
        return op_verify_certificate(args);
    }
    if args.contains_key("contracts")
        || (args.contains_key("cert_out")
            && (args.contains_key("ir") || args.contains_key("ir_path")))
    {
        return op_issue_certificate(args);
    }
    if let Some(rec_path) = args.get("receipt_path").and_then(Value::as_str) {
        let key_path = args.get("key_file").and_then(Value::as_str).map(Path::new);
        let public_key = args.get("public_key").and_then(Value::as_str);
        let wasm_bytes = match args.get("wasm_path").and_then(Value::as_str) {
            Some(wp) => Some(read_bounded_bytes(Path::new(wp))?),
            None => None,
        };
        let (rec, scheme, digest_or_sig) =
            verify_receipt_path(Path::new(rec_path), key_path, public_key, wasm_bytes.as_deref())
                .map_err(|e| {
                    OpError::new(
                        format!("receipt verification failed: {e:#}"),
                        "Ensure `.vcreceipt.json`, optional `.wasm`, and matching HMAC key or Ed25519 `public_key` match cleanly.",
                    )
                })?;
        // Older receipts stored sampled agreement under the formal flag. Validate
        // their original bytes above, but do not elevate that legacy evidence.
        let method = match rec.solver.as_deref() {
            Some("z3 (concrete refutation)") => Some("concrete refutation"),
            other => other,
        };
        let (formal, decided) =
            receipt_evidence(method, rec.formal_equivalent, rec.wasm_policy.allow_imports);
        let summary = format!(
            "VERIFIED receipt={} scheme={} wasm={} equiv={:?}",
            rec_path,
            scheme,
            &rec.wasm_sha256[..12.min(rec.wasm_sha256.len())],
            formal
        );
        return Ok(OpOutcome {
            summary,
            structured: json!({
                "ok": true,
                "mode": "receipt",
                "signature_scheme": scheme,
                "equivalent": Value::Null,
                "proven_formal": decided,
                "solver": method,
                "counterexample": Value::Null,
                "cases_checked": Value::Null,
                "smt2": Value::Null,
                "receipt_digest": digest_or_sig,
                "schema_version": rec.schema_version,
                "wasm_sha256": rec.wasm_sha256,
                "ir_sha256": rec.ir_sha256,
                "formal_equivalent": formal,
                "hmac_sha256": rec.hmac_sha256,
            }),
        });
    }

    let spec_mod = load_single_module(args, "spec_ir", "spec_ir_path")?;
    let cand_mod = load_single_module(args, "cand_ir", "cand_ir_path")?;
    let solver = parse_solver(args.get("solver").and_then(Value::as_str))?;
    let emit_smt2 = args
        .get("emit_smt2")
        .and_then(Value::as_bool)
        .unwrap_or(false);
    let link_builtin = args
        .get("link_builtin")
        .and_then(Value::as_bool)
        .unwrap_or(false);
    let link_table = args.get("link_table").and_then(Value::as_str);

    if emit_smt2 {
        let smt = equivalence_query_smtlib(&spec_mod, &cand_mod).map_err(|e| {
            OpError::new(
                format!("SMT lowering failed: {e:#}"),
                "Ensure both modules share identical signatures and use supported i32/call_import ops.",
            )
        })?;
        return Ok(OpOutcome {
            summary: smt.clone(),
            structured: json!({
                "ok": true,
                "mode": "smt2",
                "equivalent": false,
                "proven_formal": false,
                "solver": "smt2",
                "counterexample": Value::Null,
                "cases_checked": Value::Null,
                "smt2": smt,
                "receipt_digest": Value::Null,
                "schema_version": Value::Null,
                "wasm_sha256": Value::Null,
                "ir_sha256": Value::Null,
                "formal_equivalent": Value::Null,
                "hmac_sha256": Value::Null,
            }),
        });
    }

    let (report, logic) = if link_builtin || link_table.is_some() {
        let reg = execution_registry(link_table.map(Path::new), link_builtin, 50_000)
            .map_err(|e| {
                OpError::new(
                    format!("link context failed: {e:#}"),
                    "Check link_table path.",
                )
            })?;
        let host_eval = |m: &str, n: &str, a: &[i32]| reg.invoke_i32(m, n, a);
        check_equivalence_with_logic(&spec_mod, &cand_mod, solver, Some(&host_eval))
    } else {
        check_equivalence_with_logic(&spec_mod, &cand_mod, solver, None)
    }
    .map_err(|e| {
        OpError::new(
            format!("equivalence check failed: {e:#}"),
            "Ensure signatures match. If modules use `call_import` and you want counterexample confirmation/fuzzing, pass `link_builtin: true` or `link_table`.",
        )
    })?;

    let summary = if report.equivalent && !report.proven_formal {
        format!(
            "SAMPLED AGREEMENT (solver={}, cases={})",
            report.solver,
            report.cases_checked.unwrap_or(0)
        )
    } else if report.equivalent {
        format!(
            "EQUIVALENT (solver={}, formal={})",
            report.solver, report.proven_formal
        )
    } else if let Some(cx) = &report.counterexample {
        format!(
            "NOT EQUIVALENT (solver={}): args={:?} spec={} candidate={}",
            report.solver, cx.args, cx.spec_output, cx.candidate_output
        )
    } else {
        format!("NOT EQUIVALENT (solver={})", report.solver)
    };
    let receipt_digest = if let Some(out_path) = args.get("receipt_out").and_then(Value::as_str) {
        let wasm = lower_module(&cand_mod).map_err(|e| {
            OpError::new(
                format!("lower candidate IR for receipt failed: {e:#}"),
                "Ensure candidate IR lowers to Wasm.",
            )
        })?;
        let total = report.cases_checked.unwrap_or(1);
        let passed = if report.equivalent { total } else { 0 };
        write_verification_receipt(
            Some(out_path),
            &wasm,
            &cand_mod,
            Some(&spec_mod),
            report.formal_equivalence(),
            Some(&report.solver),
            passed,
            total,
            50_000,
            args.get("signing_key_file").and_then(Value::as_str),
        )?
    } else {
        None
    };

    let structured = json!({
        "ok": true,
        "mode": "equivalence",
        "logic": logic,
        "equivalent": report.equivalent,
        "proven_formal": report.proven_formal,
        "solver": report.solver,
        "counterexample": report.counterexample,
        "cases_checked": report.cases_checked,
        "smt2": Value::Null,
        "receipt_digest": receipt_digest,
        "schema_version": Value::Null,
        "wasm_sha256": Value::Null,
        "ir_sha256": Value::Null,
        "formal_equivalent": report.formal_equivalence(),
        "hmac_sha256": Value::Null,
    });
    Ok(OpOutcome {
        summary,
        structured,
    })
}

fn load_optional_artifact_bytes(
    args: &serde_json::Map<String, Value>,
) -> Result<Option<(Vec<u8>, &'static str)>, OpError> {
    if let Some(b64) = args.get("component_b64").and_then(Value::as_str) {
        let bytes = BASE64_STD.decode(b64.trim()).map_err(|e| {
            OpError::new(
                format!("invalid `component_b64`: {e}"),
                "Pass valid standard base64 Component Model bytes.",
            )
        })?;
        return Ok(Some((bytes, "component_wasm")));
    }
    if let Some(cp) = args.get("component_path").and_then(Value::as_str) {
        return Ok(Some((read_bounded_bytes(Path::new(cp))?, "component_wasm")));
    }
    if let Some(wp) = args.get("wasm_path").and_then(Value::as_str) {
        return Ok(Some((read_bounded_bytes(Path::new(wp))?, "core_wasm")));
    }
    Ok(None)
}

fn lower_certificate_artifact(
    module: &vc_ir::Module,
    kind: &str,
    args: &serde_json::Map<String, Value>,
) -> Result<Vec<u8>, OpError> {
    let lowered = if kind == "component_wasm" {
        let slices = parse_slice_params(args.get("slice_params"))?;
        lower_component(module, Some(&slices))
    } else {
        lower_module(module)
    };
    lowered.map_err(|e| {
        OpError::new(
            format!("lower IR for safety certificate failed: {e:#}"),
            "Ensure the IR and any component slice_params can be lowered.",
        )
    })
}

fn op_verify_certificate(args: &serde_json::Map<String, Value>) -> Result<OpOutcome, OpError> {
    let envelope: DsseEnvelope = if let Some(v) = args.get("cert_bundle") {
        serde_json::from_value(v.clone()).map_err(|e| {
            OpError::new(
                format!("invalid `cert_bundle` JSON: {e}"),
                "Pass a DSSEv1 Ed25519 certificate envelope produced by `mode=certificate`.",
            )
        })?
    } else if let Some(cp) = args.get("cert_path").and_then(Value::as_str) {
        load_certificate_envelope(Path::new(cp)).map_err(|e| {
            OpError::new(
                format!("load certificate `{cp}` failed: {e:#}"),
                "Verify `cert_path` exists and contains valid DSSEv1 JSON.",
            )
        })?
    } else {
        return Err(OpError::new(
            "`mode=verify_certificate` requires `cert_path` or `cert_bundle`",
            "Provide a DSSEv1 safety certificate bundle.",
        ));
    };

    let pk_raw = if let Some(inline) = args.get("public_key").and_then(Value::as_str) {
        inline.to_string()
    } else if let Some(kf) = args.get("key_file").and_then(Value::as_str) {
        fs::read_to_string(kf).map_err(|e| {
            OpError::new(
                format!("read Ed25519 public key `{kf}` failed: {e}"),
                "Provide a readable Ed25519 public key file.",
            )
        })?
    } else if let Ok(env_pk) = std::env::var("VECTORC_PUBLIC_KEY") {
        env_pk
    } else {
        return Err(OpError::new(
            "missing Ed25519 public key for certificate verification",
            "Pass `public_key`, `key_file`, or set `VECTORC_PUBLIC_KEY`.",
        ));
    };
    let vk = parse_ed25519_verifying_key(&pk_raw).map_err(|e| {
        OpError::new(
            format!("invalid Ed25519 public key: {e:#}"),
            "Use a 32-byte hex or base64 Ed25519 public key.",
        )
    })?;

    let artifact = load_optional_artifact_bytes(args)?;
    let module = if args.contains_key("ir") || args.contains_key("ir_path") {
        Some(load_single_module(args, "ir", "ir_path")?)
    } else {
        None
    };
    let ir_bytes = module
        .as_ref()
        .map(serde_json::to_vec)
        .transpose()
        .map_err(|e| OpError::new(format!("serialize IR failed: {e}"), "Check IR payload."))?;
    let require_all_proven = args
        .get("require_all_proven")
        .and_then(Value::as_bool)
        .unwrap_or(true);

    let cert = verify_certificate_ed25519(
        &envelope,
        &vk,
        artifact.as_ref().map(|(b, _)| b.as_slice()),
        ir_bytes.as_deref(),
        require_all_proven,
    )
    .map_err(|e| {
        OpError::new(
            format!("safety certificate verification failed: {e:#}"),
            "Ensure artifact bytes, IR bytes, DSSE payload, and Ed25519 public key match.",
        )
    })?;

    let artifact_matches_lowering =
        module
            .as_ref()
            .zip(artifact.as_ref())
            .map(|(module, (bytes, kind))| {
                *kind == cert.artifact_kind
                    && lower_certificate_artifact(module, kind, args)
                        .is_ok_and(|lowered| lowered == *bytes)
            });
    let summary = format!(
        "VERIFIED cert export={} kind={} artifact={} contracts={}/{}",
        cert.export_name,
        cert.artifact_kind,
        &cert.artifact_sha256[..12.min(cert.artifact_sha256.len())],
        cert.contracts.iter().filter(|c| c.proven).count(),
        cert.contracts.len()
    );
    Ok(OpOutcome {
        summary,
        structured: json!({
            "ok": true,
            "mode": "verify_certificate",
            "proof_scope": "input_ir",
            "artifact_matches_lowering": artifact_matches_lowering,
            "signature_scheme": "dsse-ed25519",
            "artifact_sha256": cert.artifact_sha256,
            "ir_sha256": cert.ir_sha256,
            "schema_version": cert.schema_version,
            "all_contracts_proven": cert.all_contracts_proven,
            "certificate": cert,
            "cert_bundle": envelope,
            "contracts": cert.contracts,
        }),
    })
}

fn op_issue_certificate(args: &serde_json::Map<String, Value>) -> Result<OpOutcome, OpError> {
    let module = load_single_module(args, "ir", "ir_path")?;
    let ir_bytes = serde_json::to_vec(&module).map_err(|e| {
        OpError::new(
            format!("serialize IR for certificate failed: {e}"),
            "Check IR JSON.",
        )
    })?;
    let ir_sha256 = sha256_hex(&ir_bytes);
    let fuel = args
        .get("fuel")
        .and_then(Value::as_u64)
        .unwrap_or(50_000)
        .max(1);
    let solver = parse_solver(args.get("solver").and_then(Value::as_str))?;
    let require_all_proven = args
        .get("require_all_proven")
        .and_then(Value::as_bool)
        .unwrap_or(true);

    let proof_only = args
        .get("proof_only")
        .and_then(Value::as_bool)
        .unwrap_or(false);
    if proof_only
        && ["cert_out", "signing_key", "signing_key_file"]
            .iter()
            .any(|key| args.get(*key).is_some())
    {
        return Err(OpError::new(
            "proof_only cannot issue a certificate",
            "Omit signing options or disable proof_only.",
        ));
    }

    let (artifact_bytes, artifact_kind, artifact_matches_lowering) =
        match load_optional_artifact_bytes(args)? {
            Some((bytes, kind)) if proof_only => (bytes, kind, None),
            Some((bytes, kind)) => {
                if bytes != lower_certificate_artifact(&module, kind, args)? {
                    return Err(OpError::new(
                        "certificate artifact does not match the compiler output for the supplied IR",
                        "Pass the exact compiler output and matching component slice_params, or use proof_only for IR contracts.",
                    ));
                }
                (bytes, kind, Some(true))
            }
            None => (
                lower_certificate_artifact(&module, "core_wasm", args)?,
                "core_wasm",
                Some(true),
            ),
        };
    let policy = WasmPolicy {
        allow_imports: !module.imports.is_empty(),
        allow_memory: module.memory_pages.is_some(),
        allow_tables: false,
    };
    let compiled_core = if artifact_kind == "component_wasm" {
        CompiledComponent::new(&artifact_bytes).map_err(|e| {
            OpError::new(
                format!("component verification failed during certification: {e:#}"),
                "Provide a valid Component Model binary.",
            )
        })?;
        None
    } else {
        Some(
            CompiledModule::new_with_policy(&artifact_bytes, policy, CompileLimits::default())
                .map_err(|e| {
                    OpError::new(
                        format!("core Wasm policy compile failed during certification: {e:#}"),
                        "Ensure IR and Wasm satisfy sandbox policy.",
                    )
                })?,
        )
    };
    let component_verified = compiled_core.is_none();
    let artifact_sha256 = sha256_hex(&artifact_bytes);

    let mut cases_passed = 0usize;
    let mut cases_total = 0usize;
    let mut max_fuel_used = 0u64;
    if let (Some(compiled), Some(cases_arr)) =
        (compiled_core, args.get("cases").and_then(Value::as_array))
    {
        for (ci, case) in cases_arr.iter().enumerate() {
            let c_args = parse_i32_args_value(case.get("args").unwrap_or(&Value::Null))?;
            let expect = case
                .get("expect")
                .and_then(Value::as_i64)
                .and_then(|n| i32::try_from(n).ok())
                .ok_or_else(|| {
                    OpError::new(
                        format!("`cases[{ci}].expect` must be an i32 integer"),
                        "Provide `{\"args\": [...], \"expect\": 0}`.",
                    )
                })?;
            cases_total += 1;
            let (got, used) = compiled
                .invoke_i32_return_with_fuel_used(
                    &module.export_name,
                    &c_args,
                    Limits {
                        fuel,
                        max_wall_ms: Some(5_000),
                    },
                    None,
                )
                .map_err(|e| {
                    OpError::new(
                        format!("certificate case {ci} trapped: {e:#}"),
                        "Check module behavior and fuel limit.",
                    )
                })?;
            if got != expect {
                return Err(OpError::new(
                        format!(
                            "certificate execution check {ci} failed: args={c_args:?} expected={expect} got={got}"
                        ),
                        "Fix implementation or test expectation before certifying.",
                    ));
            }
            cases_passed += 1;
            max_fuel_used = max_fuel_used.max(used);
        }
    }

    let contracts: Vec<SafetyContractSpec> = match args.get("contracts") {
        Some(v) => serde_json::from_value(v.clone()).map_err(|e| {
            OpError::new(
                format!("invalid `contracts` specification: {e}"),
                "Use `output_range`, `output_range_i64`, `non_negative`, `idempotent`, or `functional_equivalence`.",
            )
        })?,
        None => Vec::new(),
    };

    let mut verdicts = Vec::with_capacity(contracts.len());
    let mut attestations = Vec::with_capacity(contracts.len());
    for c in &contracts {
        let v = check_safety_contract(&module, c, solver).map_err(|e| {
            OpError::new(
                format!("safety contract `{}` check failed: {e:#}", c.kind_name()),
                "Ensure Z3/Bitwuzla is installed and contract matches function signature.",
            )
        })?;
        let smt2_sha256 = v.smt2.as_deref().map(|s| sha256_hex(s.as_bytes()));
        attestations.push(ContractAttestation {
            kind: v.kind.clone(),
            proven: v.proven,
            proven_formal: v.proven_formal,
            solver: v.solver.clone(),
            smt2_sha256,
            details: v.details.clone(),
        });
        verdicts.push(v);
    }

    let all_contracts_proven = verdicts.iter().all(|v| v.proven && v.proven_formal);
    if proof_only || !all_contracts_proven {
        if args.get("cert_out").is_some() && require_all_proven {
            return Err(OpError::new(
                format!(
                    "refusing to sign/write safety certificate: unproven contract(s) {}",
                    verdicts
                        .iter()
                        .filter(|v| !(v.proven && v.proven_formal))
                        .map(|v| format!(
                            "{}(cx={:?})",
                            v.kind,
                            v.counterexample.as_ref().map(|cx| &cx.args)
                        ))
                        .collect::<Vec<_>>()
                        .join(", ")
                ),
                "Inspect counterexamples and fix the kernel before issuing a signed certificate.",
            ));
        }
        return Ok(OpOutcome {
            summary: format!(
                "{} export={} proven={}/{}",
                if proof_only {
                    "CONTRACT CHECK"
                } else {
                    "CERTIFICATE REFUTED"
                },
                module.export_name,
                verdicts.iter().filter(|v| v.proven).count(),
                verdicts.len()
            ),
            structured: json!({
                "ok": true,
                "mode": if proof_only { "contract_check" } else { "certificate" },
                "proof_scope": "input_ir",
                "artifact_matches_lowering": artifact_matches_lowering,
                "component_verified": component_verified,
                "all_contracts_proven": all_contracts_proven,
                "artifact_sha256": artifact_sha256,
                "ir_sha256": ir_sha256,
                "contracts": verdicts,
                "certificate": Value::Null,
                "cert_bundle": Value::Null,
            }),
        });
    }

    let cert = SafetyCertificate {
        schema_version: CERTIFICATE_SCHEMA_VERSION,
        artifact_kind: artifact_kind.to_string(),
        export_name: module.export_name.clone(),
        artifact_sha256: artifact_sha256.clone(),
        ir_sha256: ir_sha256.clone(),
        policy: PolicyAttestation {
            allow_imports: !module.imports.is_empty(),
            allow_memory: module.memory_pages.is_some(),
            allow_tables: false,
            memory_pages: module.memory_pages,
            fuel_limit: fuel,
            no_unsafe_host: true,
        },
        execution: ExecutionAttestation {
            cases_passed,
            cases_total,
            max_fuel_used,
            component_verified,
        },
        contracts: attestations,
        all_contracts_proven: true,
        issued_unix_secs: SafetyCertificate::now_unix_secs(),
    };

    let signing_key = if let Some(inline_sk) = args.get("signing_key").and_then(Value::as_str) {
        parse_ed25519_signing_key(inline_sk).map_err(|e| {
            OpError::new(
                format!("invalid inline `signing_key`: {e:#}"),
                "Use a 32-byte hex or base64 Ed25519 signing seed.",
            )
        })?
    } else if let Some(sk) = resolve_ed25519_signing_key(
        args.get("signing_key_file")
            .and_then(Value::as_str)
            .map(Path::new),
    )
    .map_err(|e| {
        OpError::new(
            format!("resolve Ed25519 signing key failed: {e:#}"),
            "Check `signing_key_file` or `VECTORC_SIGNING_KEY_FILE`.",
        )
    })? {
        sk
    } else if let Ok(env_sk) = std::env::var("VECTORC_SIGNING_KEY") {
        parse_ed25519_signing_key(&env_sk).map_err(|e| {
            OpError::new(
                format!("invalid `VECTORC_SIGNING_KEY`: {e:#}"),
                "Use a 32-byte hex or base64 Ed25519 signing seed.",
            )
        })?
    } else {
        return Err(OpError::new(
            "missing Ed25519 signing key for safety certificate issuance",
            "Pass `signing_key`, `signing_key_file`, or set `VECTORC_SIGNING_KEY`.",
        ));
    };

    let bundle = sign_certificate_ed25519(&cert, &signing_key).map_err(|e| {
        OpError::new(
            format!("sign safety certificate failed: {e:#}"),
            "Check Ed25519 key and contract verdicts.",
        )
    })?;
    if let Some(out_path) = args.get("cert_out").and_then(Value::as_str) {
        bundle.save_json(Path::new(out_path)).map_err(|e| {
            OpError::new(
                format!("write certificate `{out_path}` failed: {e:#}"),
                "Check output directory permissions.",
            )
        })?;
    }

    Ok(OpOutcome {
        summary: format!(
            "CERTIFIED export={} kind={} contracts={}/{} artifact={}",
            cert.export_name,
            cert.artifact_kind,
            cert.contracts.len(),
            cert.contracts.len(),
            &artifact_sha256[..12.min(artifact_sha256.len())]
        ),
        structured: json!({
            "ok": true,
            "mode": "certificate",
            "proof_scope": "input_ir",
            "artifact_matches_lowering": artifact_matches_lowering,
            "signature_scheme": "dsse-ed25519",
            "schema_version": cert.schema_version,
            "all_contracts_proven": true,
            "artifact_sha256": artifact_sha256,
            "ir_sha256": ir_sha256,
            "contracts": verdicts,
            "certificate": cert,
            "cert_bundle": bundle,
        }),
    })
}

pub(crate) fn op_decompile(args: &serde_json::Map<String, Value>) -> Result<OpOutcome, OpError> {
    let mut module = if let Some(wp) = args.get("wasm_path").and_then(Value::as_str) {
        let bytes = read_bounded_bytes(Path::new(wp))?;
        let export_opt = args.get("export").and_then(Value::as_str);
        lift_wasm_function(&bytes, export_opt).map_err(|e| {
            OpError::new(
                format!("lift `.wasm` `{wp}` failed: {e:#}"),
                "Ensure the core Wasm export uses supported instructions.",
            )
        })?
    } else {
        load_single_module(args, "ir", "ir_path")?
    };
    let lang_str = args.get("lang").and_then(Value::as_str).unwrap_or("rust");
    let lang = parse_lang(lang_str)?;
    let optimize = args
        .get("optimize")
        .and_then(Value::as_bool)
        .unwrap_or(true);
    if optimize {
        if let Ok(rep) = canonicalize_module(&module, EGraphConfig::default()) {
            module = rep.module;
        }
    }
    let code = decompile_module(&module, lang).map_err(|e| {
        OpError::new(
            format!("decompile failed: {e}"),
            "Ensure the module is valid Program IR v2 with i32 parameters and result.",
        )
    })?;
    Ok(OpOutcome {
        summary: code.clone(),
        structured: json!({
            "ok": true,
            "lang": lang_str.to_ascii_lowercase(),
            "optimized": optimize,
            "code": code,
        }),
    })
}

fn parse_typed_args_value(v: &Value) -> Result<Vec<WasmScalar>, OpError> {
    let arr = v.as_array().ok_or_else(|| {
        OpError::new(
            "`typed_args` must be an array",
            "Pass `[{\"type\":\"i64\",\"value\":123}]`.",
        )
    })?;
    let mut out = Vec::with_capacity(arr.len());
    for item in arr {
        let ty = item.get("type").and_then(Value::as_str).unwrap_or("i32");
        let val = item.get("value").ok_or_else(|| {
            OpError::new("`typed_args` element missing `value`", "Include `value`.")
        })?;
        let scalar = match ty {
            "i32" => WasmScalar::I32(
                val.as_i64()
                    .and_then(|n| i32::try_from(n).ok())
                    .ok_or_else(|| OpError::new("invalid i32 typed arg", "Use i32."))?,
            ),
            "i64" => WasmScalar::I64(
                val.as_i64()
                    .ok_or_else(|| OpError::new("invalid i64 typed arg", "Use i64."))?,
            ),
            "f32" => WasmScalar::F32(
                val.as_f64()
                    .map(|f| f as f32)
                    .ok_or_else(|| OpError::new("invalid f32 typed arg", "Use number."))?,
            ),
            "f64" => WasmScalar::F64(
                val.as_f64()
                    .ok_or_else(|| OpError::new("invalid f64 typed arg", "Use number."))?,
            ),
            other => {
                return Err(OpError::new(
                    format!("unsupported scalar type `{other}`"),
                    "Use `i32`, `i64`, `f32`, or `f64`.",
                ));
            }
        };
        out.push(scalar);
    }
    Ok(out)
}

fn parse_i32_args_value(v: &Value) -> Result<Vec<i32>, OpError> {
    v.as_array()
        .ok_or_else(|| {
            OpError::new(
                "missing required `args` (or `typed_args`) array",
                "Provide `args` as an array of i32 integers matching the function arity, e.g. `[40, 2]`.",
            )
        })?
        .iter()
        .map(|item| {
            item.as_i64()
                .and_then(|n| i32::try_from(n).ok())
                .ok_or_else(|| {
                    OpError::new(
                        format!("invalid i32 argument `{item}`"),
                        "All entries in `args` must fit in signed 32-bit integer range.",
                    )
                })
        })
        .collect()
}

struct RunCaseSpec {
    typed_args: Option<Vec<WasmScalar>>,
    arg_vals: Vec<i32>,
    expect: Option<i32>,
}

fn expected_i32(value: Option<&Value>) -> Result<Option<i32>, OpError> {
    value
        .map(|v| {
            v.as_i64()
                .and_then(|n| i32::try_from(n).ok())
                .ok_or_else(|| {
                    OpError::new(
                        "invalid execution expectation",
                        "Use a signed i32 integer for expect or expect_i32, or omit it.",
                    )
                })
        })
        .transpose()
}

fn parse_run_case(
    typed_val: Option<&Value>,
    args_val: Option<&Value>,
    expect: Option<i32>,
) -> Result<RunCaseSpec, OpError> {
    let typed_args = match typed_val {
        Some(v) => Some(parse_typed_args_value(v)?),
        None => None,
    };
    let arg_vals = if typed_args.is_some() {
        Vec::new()
    } else {
        let v = args_val.ok_or_else(|| {
            OpError::new(
                "missing required `args` (or `typed_args`) array",
                "Provide `args` as an array of i32 integers matching the function arity, e.g. `[40, 2]`.",
            )
        })?;
        parse_i32_args_value(v)?
    };

    Ok(RunCaseSpec {
        typed_args,
        arg_vals,
        expect,
    })
}

fn parse_batch_case(item: &Value, default_expect: Option<i32>) -> Result<RunCaseSpec, OpError> {
    if item.as_object().is_none_or(|row| {
        row.keys()
            .any(|k| !matches!(k.as_str(), "args" | "typed_args" | "expect_i32"))
    }) {
        return Err(OpError::new(
            "invalid batch case",
            "Each case takes args or typed_args and optional expect_i32.",
        ));
    }
    parse_run_case(
        item.get("typed_args"),
        item.get("args"),
        expected_i32(item.get("expect_i32"))?.or(default_expect),
    )
}

fn scalar_i32_value(scalar: &WasmScalar) -> Option<i32> {
    match scalar {
        WasmScalar::I32(v) => Some(*v),
        _ => None,
    }
}

fn scalar_to_json(scalar: &WasmScalar) -> Result<Value, OpError> {
    let nonfinite = |ty, bits: String| {
        OpError::new(
            format!("nonfinite {ty} execution result (bits {bits})"),
            "Inspect the Wasm arithmetic or reinterpret the result as integer bits.",
        )
    };
    Ok(match scalar {
        WasmScalar::I32(v) => json!({"type": "i32", "value": v}),
        WasmScalar::I64(v) => json!({"type": "i64", "value": v}),
        WasmScalar::F32(v) if v.is_finite() => json!({"type": "f32", "value": v}),
        WasmScalar::F64(v) if v.is_finite() => json!({"type": "f64", "value": v}),
        WasmScalar::F32(v) => return Err(nonfinite("f32", format!("0x{:08x}", v.to_bits()))),
        WasmScalar::F64(v) => return Err(nonfinite("f64", format!("0x{:016x}", v.to_bits()))),
    })
}

fn scalar_to_display(scalar: &WasmScalar) -> String {
    match scalar {
        WasmScalar::I32(v) => v.to_string(),
        WasmScalar::I64(v) => format!("{v}i64"),
        WasmScalar::F32(v) => format!("{v}"),
        WasmScalar::F64(v) => format!("{v}"),
    }
}

type ExecuteCaseOutput = (WasmScalar, Option<u64>, Option<String>, Vec<u8>);

#[allow(clippy::too_many_arguments)]
fn execute_case(
    compiled: &CompiledModule,
    export: &str,
    spec: &RunCaseSpec,
    init_mem: Option<&[u8]>,
    read_offset: MemoryReadOffset,
    read_mem_len: usize,
    limits: Limits,
    reg_opt: Option<&HostRegistry>,
    session: Option<&mut InvokeSession>,
) -> Result<ExecuteCaseOutput, OpError> {
    if init_mem.is_some() || compiled.has_memory() {
        let mem_in = init_mem.unwrap_or(&[]);
        let sargs: Vec<WasmScalar> = match spec.typed_args {
            Some(ref v) => v.clone(),
            None => spec.arg_vals.iter().copied().map(WasmScalar::I32).collect(),
        };
        let (val, used, mem_out) = compiled
            .invoke_scalar_with_memory_readback_at(
                export,
                &sargs,
                mem_in,
                read_offset,
                read_mem_len,
                limits,
                reg_opt,
            )
            .map_err(|e| {
                OpError::new(
                    format!("Wasm memory execution failed: {e:#}"),
                    "Check memory bounds, `export` name, or increase `fuel`.",
                )
            })?;
        let out_len = match read_offset {
            MemoryReadOffset::Fixed(0) => mem_in.len().max(read_mem_len).min(mem_out.len()),
            _ => mem_out.len(),
        };
        Ok((
            val,
            Some(used),
            Some(encode_hex_bytes(&mem_out[..out_len])),
            mem_out,
        ))
    } else if let Some(ref sargs) = spec.typed_args {
        let val = if let Some(session) = session {
            session.invoke_scalar_return(sargs, limits)
        } else if let Some(reg) = reg_opt {
            compiled.invoke_scalar_return_with_host(export, sargs, limits, reg)
        } else {
            compiled.invoke_scalar_return(export, sargs, limits)
        }
        .map_err(|e| {
            OpError::new(
                format!("typed Wasm execution failed: {e:#}"),
                "Check `typed_args` types matching function signature.",
            )
        })?;
        Ok((val, None, None, Vec::new()))
    } else {
        let (val, used) = match session {
            Some(session) => session.invoke_i32_return_with_fuel_used(&spec.arg_vals, limits),
            None => {
                compiled.invoke_i32_return_with_fuel_used(export, &spec.arg_vals, limits, reg_opt)
            }
        }
        .map_err(|e| {
            OpError::new(
                format!("Wasm execution failed: {e:#}"),
                "Check `export` name, `args` arity, or increase `fuel`.",
            )
        })?;
        Ok((WasmScalar::I32(val), Some(used), None, Vec::new()))
    }
}

pub(crate) fn op_run(args: &serde_json::Map<String, Value>) -> Result<OpOutcome, OpError> {
    let default_expect = expected_i32(args.get("expect"))?;
    let continue_on_error = args.get("continue_on_error").and_then(Value::as_bool) == Some(true);

    let batch_cases = match args.get("cases") {
        Some(v) => {
            let arr = v.as_array().ok_or_else(|| {
                OpError::new(
                    "`cases` must be a non-empty array",
                    "Pass `cases` as `[{\"args\":[...],\"expect_i32\":...}]`.",
                )
            })?;
            if arr.is_empty() {
                return Err(OpError::new(
                    "`cases` must be non-empty",
                    "Provide at least one case or omit `cases` and pass `args`.",
                ));
            }
            let mut specs = Vec::with_capacity(arr.len());
            for item in arr {
                let spec = parse_batch_case(item, default_expect);
                specs.push(if continue_on_error { spec } else { Ok(spec?) });
            }
            Some(specs)
        }
        None => None,
    };

    let first_batch_case = batch_cases
        .as_ref()
        .and_then(|cases| cases.first())
        .and_then(|spec| spec.as_ref().ok());
    let single_case = if batch_cases.is_none() {
        Some(parse_run_case(
            args.get("typed_args"),
            args.get("args"),
            default_expect,
        )?)
    } else {
        None
    };

    let fuel = args
        .get("fuel")
        .and_then(Value::as_u64)
        .unwrap_or(50_000)
        .max(1);
    let wall_ms = args.get("wall_ms").and_then(Value::as_u64);
    let link_builtin = args
        .get("link_builtin")
        .and_then(Value::as_bool)
        .unwrap_or(false);
    let link_table = args.get("link_table").and_then(Value::as_str);
    let want_trace = args.get("trace").and_then(Value::as_bool).unwrap_or(false);
    let predict_trace: Option<Vec<Option<i32>>> = match args.get("predict_trace") {
        Some(v) => {
            let arr = v.as_array().ok_or_else(|| {
                OpError::new(
                    "`predict_trace` must be an array",
                    "Pass integers or `null` wildcards, e.g. `[6, null, 13]`.",
                )
            })?;
            let mut out = Vec::with_capacity(arr.len());
            for item in arr {
                if item.is_null() {
                    out.push(None);
                } else {
                    let n = item
                        .as_i64()
                        .and_then(|x| i32::try_from(x).ok())
                        .ok_or_else(|| {
                            OpError::new(
                                format!("invalid `predict_trace` entry `{item}`"),
                                "Entries must be 32-bit signed integers or `null`.",
                            )
                        })?;
                    out.push(Some(n));
                }
            }
            Some(out)
        }
        None => None,
    };
    let memory_hex = args.get("memory_hex").and_then(Value::as_str);
    let init_mem = match memory_hex {
        Some(h) => Some(decode_hex_bytes(h)?),
        None => None,
    };
    let expect_mem = match args.get("expect_memory_hex") {
        Some(Value::String(h)) if !h.is_empty() => Some(decode_hex_bytes(h)?),
        Some(_) => {
            return Err(OpError::new(
                "invalid memory expectation",
                "Provide a nonempty hex prefix or omit expect_memory_hex.",
            ))
        }
        None => None,
    };
    let read_offset = match args.get("read_memory_offset") {
        None | Some(Value::Null) => MemoryReadOffset::Fixed(0),
        Some(Value::String(s)) if s == "result" => MemoryReadOffset::FromResultI32,
        Some(Value::Number(n)) => {
            let Some(u) = n.as_u64() else {
                return Err(OpError::new(
                    format!("invalid `read_memory_offset` integer `{n}`"),
                    "Pass a non-negative integer offset or `\"result\"`.",
                ));
            };
            MemoryReadOffset::Fixed(u as usize)
        }
        Some(other) => {
            return Err(OpError::new(
                format!("invalid `read_memory_offset` value `{other}`"),
                "Pass a non-negative integer offset or `\"result\"`.",
            ));
        }
    };
    let read_mem_len = args
        .get("read_memory_len")
        .and_then(Value::as_u64)
        .map_or_else(
            || expect_mem.as_ref().map_or(64, Vec::len).max(64),
            |n| (n as usize).clamp(1, 65_536),
        );

    let (parsed_module, wasm_bytes) = match (
        args.get("ir"),
        args.get("ir_path").and_then(Value::as_str),
        args.get("ir_tokens").and_then(Value::as_str),
        args.get("wasm_path").and_then(Value::as_str),
    ) {
        (Some(v), _, _, _) => {
            let m = parse_module_value(v)?;
            let w = lower_module(&m)
                .map_err(|e| OpError::new(format!("lower failed: {e:#}"), "Check IR validity."))?;
            (Some(m), w)
        }
        (None, Some(p), _, _) => {
            let m = parse_module_path(p)?;
            let w = lower_module(&m).map_err(|e| {
                OpError::new(format!("lower failed: {e:#}"), "Check IR file validity.")
            })?;
            (Some(m), w)
        }
        (None, None, Some(toks), _) => {
            let np = args
                .get("num_params")
                .and_then(Value::as_u64)
                .map(|n| n as usize)
                .or_else(|| {
                    single_case
                        .as_ref()
                        .filter(|c| c.typed_args.is_none())
                        .map(|c| c.arg_vals.len())
                })
                .or_else(|| {
                    first_batch_case
                        .filter(|c| c.typed_args.is_none())
                        .map(|c| c.arg_vals.len())
                })
                .unwrap_or_else(|| vc_ir::infer_shorthand_num_params(toks));
            let m = vc_ir::parse_token_shorthand(toks, np).map_err(|e| {
                OpError::new(
                    format!("invalid `ir_tokens` shorthand: {e}"),
                    "Use space/comma-separated VOCAB_NAMES or aliases like `arg0 arg1 add ret`.",
                )
            })?;
            let w = lower_module(&m).map_err(|e| {
                OpError::new(format!("lower failed: {e:#}"), "Check token IR validity.")
            })?;
            (Some(m), w)
        }
        (None, None, None, Some(wpath)) => (None, read_bounded_bytes(Path::new(wpath))?),
        (None, None, None, None) => {
            return Err(OpError::new(
                "missing module input",
                "Supply one of `ir` (inline JSON object), `ir_path` (.vcir file), `ir_tokens` (shorthand), or `wasm_path` (.wasm file).",
            ));
        }
    };

    let export = args
        .get("export")
        .and_then(Value::as_str)
        .or_else(|| {
            parsed_module
                .as_ref()
                .map(|module| module.export_name.as_str())
        })
        .unwrap_or("run");
    let allow_memory = init_mem.is_some()
        || parsed_module
            .as_ref()
            .is_some_and(|m| m.memory_pages.is_some());
    let allow_imports = link_builtin || link_table.is_some();
    let limits = Limits {
        fuel,
        max_wall_ms: wall_ms,
    };

    let reg_opt = if allow_imports {
        let reg =
            execution_registry(link_table.map(Path::new), link_builtin, fuel).map_err(|e| {
                OpError::new(
                    format!("host link failed: {e:#}"),
                    "Verify `link_table` or `link_builtin`.",
                )
            })?;
        Some(reg)
    } else {
        None
    };

    let policy = WasmPolicy {
        allow_imports,
        allow_memory,
        allow_tables: false,
    };
    let compiled = if let Some(ref reg) = reg_opt {
        CompiledModule::new_with_host(&wasm_bytes, policy, CompileLimits::default(), reg)
    } else {
        CompiledModule::new_with_policy(&wasm_bytes, policy, CompileLimits::default())
    }
    .map_err(|e| {
        OpError::new(
            format!("Wasm compile/policy failed: {e:#}"),
            "Check Wasm policy or supply `link_builtin: true`, `link_table`, or `memory_hex`.",
        )
    })?;

    let trace_case = single_case.as_ref().or(first_batch_case);
    let (trace_val, first_divergence) = if let Some(spec) =
        trace_case.filter(|_| want_trace || predict_trace.is_some())
    {
        let mod_ref = parsed_module.as_ref().ok_or_else(|| {
            OpError::new(
                "`trace` / `predict_trace` requires `ir` or `ir_path`",
                "Pass Program IR (`ir` or `ir_path`), or omit trace options for raw `.wasm` execution.",
            )
        })?;
        let ir = CompiledI32Ir::new(mod_ref).map_err(|e| {
            OpError::new(
                format!("trace evaluator unsupported for module: {e:#}"),
                "Trace mode supports scalar i32 IR modules without linear memory/loops.",
            )
        })?;
        let host_cb = |m: &str, n: &str, cargs: &[i32]| {
            let Some(ref r) = reg_opt else {
                anyhow::bail!("missing host registry");
            };
            r.invoke_i32(m, n, cargs)
        };
        let (_, steps) = ir
            .eval_trace(&spec.arg_vals, reg_opt.as_ref().map(|_| &host_cb as _))
            .map_err(|e| OpError::new(format!("eval_trace failed: {e:#}"), "Check inputs."))?;
        let div = predict_trace
            .as_deref()
            .and_then(|pred| diff_trace_against_predicted(&steps, pred))
            .map(|d| serde_json::to_value(d).unwrap_or(Value::Null));
        let tr = if want_trace {
            Some(serde_json::to_value(steps).unwrap_or(Value::Null))
        } else {
            None
        };
        (tr, div)
    } else {
        (None, None)
    };

    if let Some(specs) = batch_cases {
        let compact = args.get("compact_memory").and_then(Value::as_bool) == Some(true);
        let total = specs.len();
        let mut session = if total > 1 && init_mem.is_none() {
            compiled.prepare_stateless_invoke(export)
        } else {
            None
        };
        let mut passed = 0usize;
        let mut any_expect = false;
        let mut all_matched = true;
        let mut batch_results = Vec::with_capacity(total);
        let mut first_scalar = None;
        let mut first_scalar_json = None;
        let mut first_fuel = None;
        let mut first_mem_hex = None;

        for (index, spec) in specs.into_iter().enumerate() {
            let execution = spec.and_then(|spec| {
                let output = execute_case(
                    &compiled,
                    export,
                    &spec,
                    init_mem.as_deref(),
                    read_offset,
                    read_mem_len,
                    limits,
                    reg_opt.as_ref(),
                    session.as_mut(),
                )?;
                let scalar_json = scalar_to_json(&output.0)?;
                Ok((spec, output, scalar_json))
            });
            let (spec, (got_scalar, fuel_used, memory_out_hex, raw_mem_out), scalar_json) =
                match execution {
                    Ok(result) => result,
                    Err(err) if continue_on_error => {
                        all_matched = false;
                        batch_results.push(json!({
                            "index": index,
                            "ok": false,
                            "trapped": err.message.contains("wasm invoke trapped")
                                || err.message.contains("wall-clock timeout exceeded"),
                            "error": err.message,
                        }));
                        continue;
                    }
                    Err(err) => return Err(err),
                };
            let mem_ok = expect_mem.as_ref().is_none_or(|exp| {
                raw_mem_out.len() >= exp.len() && &raw_mem_out[..exp.len()] == exp.as_slice()
            });
            let got_i32 = scalar_i32_value(&got_scalar);
            let matched = spec
                .expect
                .map(|e| got_i32 == Some(e) && mem_ok)
                .or_else(|| expect_mem.as_ref().map(|_| mem_ok));
            if spec.expect.is_some() || expect_mem.is_some() {
                any_expect = true;
                if matched != Some(true) {
                    all_matched = false;
                }
            }
            let case_ok = matched.unwrap_or(true);
            if case_ok {
                passed += 1;
            }
            if index == 0 {
                first_scalar = Some(got_scalar);
                first_scalar_json = Some(scalar_json.clone());
                first_fuel = fuel_used;
                first_mem_hex.clone_from(&memory_out_hex);
            }
            // Keep the top-level readback and any changed bytes intact.
            // Only elide exact matches, including the full readback length.
            let unchanged =
                compact && memory_hex.is_some() && memory_out_hex.as_deref() == memory_hex;
            let mut row = json!({
                "index": index,
                "ok": case_ok,
                "result_i32": got_i32,
                "result_scalar": scalar_json,
                "matched_expect": matched,
                "fuel_used": fuel_used,
                "memory_out_hex": if unchanged { None } else { memory_out_hex },
            });
            if unchanged {
                row["memory_unchanged"] = Value::Bool(true);
            }
            batch_results.push(row);
        }

        let all_ok = passed == total;
        let summary = format!(
            "batch {passed}/{total} cases ok; first={}{}",
            first_scalar
                .as_ref()
                .map_or_else(|| "<failed>".into(), scalar_to_display),
            first_fuel
                .map(|u| format!(" (fuel={u})"))
                .unwrap_or_default()
        );
        return Ok(OpOutcome {
            summary,
            structured: json!({
                "ok": all_ok,
                "result_i32": first_scalar.as_ref().and_then(scalar_i32_value),
                "result_scalar": first_scalar_json,
                "matched_expect": if any_expect { Some(all_matched) } else { None },
                "wasm_bytes": wasm_bytes.len(),
                "fuel_used": first_fuel,
                "trace": trace_val,
                "first_divergence": first_divergence,
                "memory_out_hex": first_mem_hex,
                "batch_results": batch_results,
                "cases_passed": passed,
                "cases_total": total,
            }),
        });
    }

    let spec = single_case.ok_or_else(|| {
        OpError::new(
            "missing execution inputs",
            "Supply `args`, `typed_args`, or `cases`.",
        )
    })?;
    let (got_scalar, fuel_used, memory_out_hex, raw_mem_out) = execute_case(
        &compiled,
        export,
        &spec,
        init_mem.as_deref(),
        read_offset,
        read_mem_len,
        limits,
        reg_opt.as_ref(),
        None,
    )?;

    let got_i32 = scalar_i32_value(&got_scalar);
    let scalar_json = scalar_to_json(&got_scalar)?;
    let scalar_display = scalar_to_display(&got_scalar);
    let mem_ok = expect_mem.as_ref().is_none_or(|exp| {
        raw_mem_out.len() >= exp.len() && &raw_mem_out[..exp.len()] == exp.as_slice()
    });
    if let Some(ref exp_bytes) = expect_mem {
        if !mem_ok {
            return Err(OpError::new(
                format!(
                    "linear memory prefix mismatch: expected {} byte(s) ({}), got {}",
                    exp_bytes.len(),
                    encode_hex_bytes(exp_bytes),
                    memory_out_hex.as_deref().unwrap_or("<none>")
                ),
                "Inspect linear memory offsets or increase `read_memory_len`.",
            ));
        }
    }

    let matched_expect = match (spec.expect, expect_mem.as_ref()) {
        (Some(e), _) => Some(got_i32 == Some(e) && mem_ok),
        (None, Some(_)) => Some(mem_ok),
        (None, None) => None,
    };
    if let Some(exp) = spec.expect {
        if matched_expect == Some(false) {
            return Err(OpError::new(
                format!("execution returned {scalar_display}, expected {exp}"),
                "Inspect inputs or use `manifold_verify` / `manifold_synth` to diagnose mismatch.",
            ));
        }
    }

    Ok(OpOutcome {
        summary: format!(
            "{scalar_display}{}",
            fuel_used
                .map(|u| format!(" (fuel={u})"))
                .unwrap_or_default()
        ),
        structured: json!({
            "ok": true,
            "result_i32": got_i32,
            "result_scalar": scalar_json,
            "matched_expect": matched_expect,
            "wasm_bytes": wasm_bytes.len(),
            "fuel_used": fuel_used,
            "trace": trace_val,
            "first_divergence": first_divergence,
            "memory_out_hex": memory_out_hex,
            "batch_results": Value::Null,
            "cases_passed": Value::Null,
            "cases_total": Value::Null,
        }),
    })
}

#[cfg(test)]
mod receipt_tests {
    use super::receipt_evidence;

    #[test]
    fn float_results_preserve_signed_zero_and_report_nonfinite_bits() {
        use serde_json::json;
        for (ty, positive_inf, negative_inf) in [
            ("f32", "0x7f800000", "0xff800000"),
            ("f64", "0x7ff0000000000000", "0xfff0000000000000"),
        ] {
            let mut request = json!({
                "ir": {
                    "program_ir_version": 2,
                    "export_name": "run",
                    "func": {
                        "sig": {"params": [ty, ty], "results": [ty]},
                        "locals": [],
                        "body": [
                            {"op": "local_get", "index": 0},
                            {"op": "local_get", "index": 1},
                            {"op": format!("{ty}_div")},
                            {"op": "return"}
                        ]
                    }
                }
            });
            let args = |a, b| json!([{"type": ty, "value": a}, {"type": ty, "value": b}]);
            request["typed_args"] = args(-0.0, 1.0);
            let finite =
                super::op_run(request.as_object().expect("request")).expect("finite result");
            assert!(finite.structured["result_scalar"]["value"]
                .as_f64()
                .expect("finite float")
                .is_sign_negative());
            for (a, bits) in [(1.0, positive_inf), (-1.0, negative_inf)] {
                request["typed_args"] = args(a, 0.0);
                let error = super::op_run(request.as_object().expect("request"))
                    .expect_err("nonfinite result");
                assert!(error.message.contains(bits), "{}", error.message);
            }
            request
                .as_object_mut()
                .expect("request")
                .remove("typed_args");
            request["cases"] =
                json!([{"typed_args": args(0.0, 0.0)}, {"typed_args": args(4.0, 2.0)}]);
            request["continue_on_error"] = json!(true);
            let batch = super::op_run(request.as_object().expect("request"))
                .expect("batch result")
                .structured;
            assert_eq!(batch["cases_passed"], 1);
            assert_eq!(batch["batch_results"][0]["trapped"], false);
            assert!(batch["batch_results"][0]["error"]
                .as_str()
                .expect("row error")
                .contains("nonfinite"));
            assert_eq!(batch["batch_results"][1]["result_scalar"]["value"], 2.0);
        }
    }

    #[test]
    fn supplied_assertions_cannot_be_silently_dropped() {
        use serde_json::json;
        for bad in [
            json!(null),
            json!("8"),
            json!(true),
            json!(2_147_483_648_i64),
            json!(1.5),
        ] {
            for args in [
                json!({"ir_tokens":"arg0 ret","args":[7],"expect":bad}),
                json!({"ir_tokens":"arg0 ret","cases":[{"args":[7],"expect_i32":bad}],"expect":7}),
            ] {
                assert!(super::op_run(args.as_object().expect("request")).is_err());
            }
        }
        for args in [
            json!({"ir_tokens":"arg0 ret","cases":[{"args":[7],"expect":8}]}),
            json!({"ir_tokens":"arg0 ret","args":[7],"expect_memory_hex":42}),
        ] {
            assert!(super::op_run(args.as_object().expect("request")).is_err());
        }
        let args = json!({"ir_tokens":"arg0 ret","cases":[{"args":[7]},{"args":[7],"expect_i32":7},{"args":[7],"expect_i32":8}]});
        let out = super::op_run(args.as_object().expect("request"))
            .expect("batch")
            .structured;
        assert_eq!(out["ok"], false);
        let rows = &out["batch_results"];
        assert!(rows[0]["matched_expect"].is_null());
        assert_eq!(rows[1]["matched_expect"], true);
        assert_eq!(rows[2]["matched_expect"], false);
    }

    #[test]
    fn continue_on_error_keeps_indexed_results_after_input_errors_and_timeouts() {
        let mut args = serde_json::json!({
            "ir": {
                "program_ir_version": 2,
                "export_name": "run",
                "func": {
                    "sig": { "params": ["i32"], "results": ["i32"] },
                    "locals": [],
                    "body": [
                        { "op": "loop", "body": [
                            { "op": "local_get", "index": 0 },
                            { "op": "br_if", "depth": 0 }
                        ] },
                        { "op": "i32_const", "value": 7 },
                        { "op": "return" }
                    ]
                }
            },
            "cases": [{ "args": [1] }, { "args": [2_147_483_648_i64] }, { "args": [0], "expect_i32": 7 }],
            "fuel": 1_000_000_000,
            "wall_ms": 50
        });
        assert!(super::op_run(args.as_object().expect("request")).is_err());

        args["continue_on_error"] = serde_json::Value::Bool(true);
        let out = super::op_run(args.as_object().expect("request"))
            .expect("batch outcomes")
            .structured;
        let rows = &out["batch_results"];
        assert_eq!(out["cases_passed"], 1);
        assert!(out["result_scalar"].is_null());
        assert_eq!(rows[0]["index"], 0);
        assert_eq!(rows[0]["trapped"], true);
        assert!(rows[0]["error"]
            .as_str()
            .expect("error")
            .contains("wall-clock timeout"));
        assert_eq!(rows[1]["index"], 1);
        assert_eq!(rows[1]["trapped"], false);
        assert_eq!(rows[2]["index"], 2);
        assert_eq!(rows[2]["result_i32"], 7);
    }

    #[test]
    fn batched_stateless_rows_match_fresh_values_and_fuel() {
        use serde_json::json;
        let mut request = json!({"ir_tokens": "arg0 arg1 add ret"});
        let rows = [
            json!({"args": [6, 7]}),
            json!({"args": [1]}),
            json!({"typed_args": [{"type":"i32","value":10},{"type":"i32","value":5}]}),
            json!({"args": [6, 7]}),
        ];
        let run = |request: &serde_json::Value| {
            super::op_run(request.as_object().expect("request"))
                .expect("run")
                .structured
        };
        let mut batch_request = request.clone();
        batch_request["cases"] = json!(rows);
        batch_request["continue_on_error"] = json!(true);
        let batch = run(&batch_request);
        assert_eq!(batch["cases_passed"], 3);
        assert_eq!(batch["batch_results"][1]["trapped"], false);
        for index in [0, 2, 3] {
            request
                .as_object_mut()
                .expect("request")
                .retain(|key, _| key == "ir_tokens");
            request
                .as_object_mut()
                .expect("request")
                .extend(rows[index].as_object().expect("row").clone());
            let fresh = run(&request);
            let reused = &batch["batch_results"][index];
            assert_eq!(reused["result_scalar"], fresh["result_scalar"]);
            assert_eq!(reused["fuel_used"], fresh["fuel_used"]);
        }
    }

    #[test]
    fn legacy_receipts_are_conservative() {
        assert_eq!(
            receipt_evidence(Some("fuzz"), Some(true), false),
            (None, Some(false))
        );
        assert_eq!(
            receipt_evidence(Some("fuzz"), Some(false), false),
            (Some(false), Some(false))
        );
        for method in [
            Some("auto"),
            None,
            Some("unknown"),
            Some("concrete refutation"),
        ] {
            assert_eq!(receipt_evidence(method, Some(true), false), (None, None));
        }
        assert_eq!(
            receipt_evidence(Some("z3"), Some(false), true),
            (None, None)
        );
        assert_eq!(
            receipt_evidence(Some("bitwuzla"), Some(false), false),
            (Some(false), Some(true))
        );
    }

    #[test]
    fn compact_memory_elides_only_unchanged_batches() {
        let ir = serde_json::json!({
            "program_ir_version": 2,
            "export_name": "run",
            "memory_pages": 1,
            "func": {
                "sig": { "params": ["i32", "i32"], "results": ["i32"] },
                "locals": [],
                "body": [
                    { "op": "local_get", "index": 0 },
                    { "op": "local_get", "index": 1 },
                    { "op": "i32_store", "offset": 0 },
                    { "op": "local_get", "index": 0 },
                    { "op": "i32_load", "offset": 0 },
                    { "op": "return" }
                ]
            }
        });
        let args = serde_json::json!({
            "ir": ir,
            "memory_hex": "05000000",
            "read_memory_offset": 0,
            "read_memory_len": 4,
            "compact_memory": true,
            "cases": [
                { "args": [0, 5], "expect_i32": 5 },
                { "args": [0, 9], "expect_i32": 9 }
            ]
        });
        let res =
            super::op_run(args.as_object().expect("args object")).expect("op_run batch succeeds");
        let rows = res.structured["batch_results"]
            .as_array()
            .expect("batch_results array");
        assert_eq!(rows.len(), 2);
        assert_eq!(rows[0]["memory_unchanged"], serde_json::Value::Bool(true));
        assert!(rows[0]["memory_out_hex"].is_null());
        assert_eq!(res.structured["memory_out_hex"], "05000000");
        assert!(rows[1].get("memory_unchanged").is_none());
        assert_eq!(rows[1]["memory_out_hex"], "09000000");
    }
}
