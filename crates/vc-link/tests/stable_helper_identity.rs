#![allow(clippy::unwrap_used, clippy::expect_used)]

use std::fs;
use std::path::PathBuf;

use vc_ir::{Func, FuncSig, ImportDecl, Instr, Module, ValType, PROGRAM_IR_VERSION};
use vc_link::{
    compute_module_ir_sha256, compute_semantic_id, mine_verified_library, LatentSymbol,
    LatentSymbolTable, RoutineContract, SideEffectClass, SymbolEvidence, SymbolProvider,
};

fn make_module(params: usize, body: Vec<Instr>) -> Module {
    Module {
        program_ir_version: PROGRAM_IR_VERSION,
        export_name: "run".into(),
        imports: vec![],
        memory_pages: None,
        helpers: vec![],
        func: Func {
            sig: FuncSig {
                params: vec![ValType::I32; params],
                results: vec![ValType::I32],
            },
            locals: vec![],
            body,
        },
    }
}

fn temp_dir(tag: &str) -> PathBuf {
    let dir = std::env::temp_dir().join(format!("vc_link_stable_{tag}_{}", std::process::id()));
    let _ = fs::remove_dir_all(&dir);
    fs::create_dir_all(&dir).unwrap();
    dir
}

#[test]
fn mined_helper_identity_is_rank_order_invariant() {
    // Pattern A: (p0 ^ p1) + 1
    let pat_a = |a: u32, b: u32, tail: Option<Instr>| {
        let mut body = vec![
            Instr::LocalGet { index: a },
            Instr::LocalGet { index: b },
            Instr::I32Xor,
            Instr::I32Const { value: 1 },
            Instr::I32Add,
        ];
        if let Some(op) = tail {
            body.push(Instr::I32Const { value: 2 });
            body.push(op);
        }
        body.push(Instr::Return);
        body
    };
    // Pattern B: (p0 + p1) * 3
    let pat_b = |a: u32, b: u32, tail: Option<Instr>| {
        let mut body = vec![
            Instr::LocalGet { index: a },
            Instr::LocalGet { index: b },
            Instr::I32Add,
            Instr::I32Const { value: 3 },
            Instr::I32Mul,
        ];
        if let Some(op) = tail {
            body.push(Instr::I32Const { value: 5 });
            body.push(op);
        }
        body.push(Instr::Return);
        body
    };

    // Corpus 1: Pattern A dominates rank 0.
    let corpus_1 = vec![
        make_module(2, pat_a(0, 1, None)),
        make_module(2, pat_a(0, 1, Some(Instr::I32Mul))),
        make_module(2, pat_a(0, 1, Some(Instr::I32Sub))),
        make_module(2, pat_b(0, 1, None)),
        make_module(2, pat_b(0, 1, Some(Instr::I32Xor))),
    ];
    // Corpus 2: Pattern B dominates rank 0 (frequency inverted & augmented).
    let corpus_2 = vec![
        make_module(2, pat_b(0, 1, None)),
        make_module(2, pat_b(0, 1, Some(Instr::I32Xor))),
        make_module(2, pat_b(0, 1, Some(Instr::I32Add))),
        make_module(2, pat_b(0, 1, Some(Instr::I32Sub))),
        make_module(2, pat_a(0, 1, None)),
        make_module(2, pat_a(0, 1, Some(Instr::I32Mul))),
    ];

    let r1 = mine_verified_library(&corpus_1, None, None, 2, 4).expect("mine corpus 1");
    let r2 = mine_verified_library(&corpus_2, None, None, 2, 4).expect("mine corpus 2");

    let a1 = r1
        .symbol_table
        .symbols
        .iter()
        .find(|s| s.doc.contains("(add (xor p0 p1) 1)"))
        .expect("pattern A in corpus 1");
    let a2 = r2
        .symbol_table
        .symbols
        .iter()
        .find(|s| s.doc.contains("(add (xor p0 p1) 1)"))
        .expect("pattern A in corpus 2");

    assert_eq!(a1.semantic_id, a2.semantic_id);
    assert_eq!(a1.name, a2.name);
    let sid = a1.semantic_id.as_deref().expect("semantic_id");
    assert!(sid.starts_with("hlp_") && sid.len() == 20, "bad id: {sid}");
    assert_eq!(a1.name, format!("mined_{}", &sid[4..16]));
    assert!(!a1.name.starts_with("mined_fn_"));

    // Miner must never overclaim contract_tested from arity probe subsets.
    let ev = a1.evidence.as_ref().expect("miner evidence");
    assert_eq!(ev.status, "observed_probes");
    assert!(ev.probes_total > 0);
    assert_eq!(ev.probes_passed, ev.probes_total);
    assert_eq!(ev.checker_version, "vc-link-mine-v1");
}

#[test]
fn inline_ir_round_trip_integrity_and_import_denial() {
    let dir = temp_dir("inline_ir");
    let mods = vec![
        make_module(
            2,
            vec![
                Instr::LocalGet { index: 0 },
                Instr::LocalGet { index: 1 },
                Instr::I32Xor,
                Instr::I32Const { value: 7 },
                Instr::I32Add,
                Instr::Return,
            ],
        ),
        make_module(
            2,
            vec![
                Instr::LocalGet { index: 0 },
                Instr::LocalGet { index: 1 },
                Instr::I32Xor,
                Instr::I32Const { value: 7 },
                Instr::I32Add,
                Instr::I32Const { value: 3 },
                Instr::I32Mul,
                Instr::Return,
            ],
        ),
    ];

    let report = mine_verified_library(&mods, None, None, 2, 2).expect("mine inline IR");
    let sym = report.symbol_table.symbols.first().expect("mined symbol");
    assert!(matches!(sym.provider, SymbolProvider::InlineIr { .. }));

    let table_path = dir.join("inline.vlst.json");
    report.symbol_table.save_json(&table_path).unwrap();
    let loaded = LatentSymbolTable::load_json(&table_path).unwrap();
    let reg = loaded
        .build_host_registry(None, 50_000)
        .expect("rebuild registry from InlineIr");
    let got = reg
        .invoke_i32("mined.lib", &sym.name, &[10, 3])
        .expect("invoke inline IR helper");
    assert_eq!(got, (0x0a ^ 0x03) + 7);

    // 1. Mutate IR body without updating ir_sha256 -> must fail checksum check.
    let mut tampered = loaded.clone();
    if let SymbolProvider::InlineIr { ref mut module, .. } = tampered.symbols[0].provider {
        module.func.body[3] = Instr::I32Const { value: 99 };
    }
    let err = tampered
        .build_host_registry(None, 50_000)
        .err()
        .expect("tampered InlineIr must fail sha256 check")
        .to_string();
    assert!(err.contains("SHA-256 mismatch"), "unexpected error: {err}");

    // 2. Add an unauthorized import even with a matching ir_sha256 -> must be rejected.
    let mut with_import = loaded;
    if let SymbolProvider::InlineIr {
        ref mut module,
        ref mut ir_sha256,
    } = with_import.symbols[0].provider
    {
        module.imports.push(ImportDecl {
            module: "env".into(),
            name: "leak".into(),
            sig: FuncSig {
                params: vec![ValType::I32],
                results: vec![ValType::I32],
            },
        });
        *ir_sha256 = compute_module_ir_sha256(module).unwrap();
    }
    let imp_err = with_import
        .build_host_registry(None, 50_000)
        .err()
        .expect("InlineIr with imports must be rejected")
        .to_string();
    assert!(
        imp_err.contains("must not declare imports"),
        "unexpected error: {imp_err}"
    );

    let _ = fs::remove_dir_all(&dir);
}

#[test]
fn wit_only_remains_non_executable_in_reconstructed_registry() {
    let mut table = LatentSymbolTable::new();
    table.upsert(LatentSymbol {
        module: "wit.spec".into(),
        name: "declared_only".into(),
        sig: FuncSig {
            params: vec![ValType::I32],
            results: vec![ValType::I32],
        },
        doc: "Declaration only".into(),
        tags: vec!["wit".into()],
        provider: SymbolProvider::WitOnly {
            path: "spec.wit".into(),
        },
        contract: None,
        z_behavior: Vec::new(),
        z_semantic: Vec::new(),
        probe_outputs: Vec::new(),
        z_semantic_parts: Vec::new(),
        z_behavior_parts: Vec::new(),
        semantic_id: None,
        evidence: None,
    });
    let reg = table.build_host_registry(None, 50_000).unwrap();
    assert!(reg.get_meta("wit.spec", "declared_only").is_none());
    assert!(reg.invoke_i32("wit.spec", "declared_only", &[1]).is_err());
}

#[test]
fn upsert_by_semantic_id_rejects_conflicting_aliases_and_contracts() {
    let sig_1 = FuncSig {
        params: vec![ValType::I32],
        results: vec![ValType::I32],
    };
    let sig_2 = FuncSig {
        params: vec![ValType::I32, ValType::I32],
        results: vec![ValType::I32],
    };
    let c_pure = RoutineContract {
        side_effect: SideEffectClass::Pure,
        result_range: None,
        callees: vec![],
    };
    let c_mem = RoutineContract {
        side_effect: SideEffectClass::MemWrite,
        result_range: None,
        callees: vec![],
    };
    let id_a = compute_semantic_id("(add p0 1)", &sig_1, Some(&c_pure), PROGRAM_IR_VERSION);
    let id_b = compute_semantic_id("(sub p0 1)", &sig_1, Some(&c_pure), PROGRAM_IR_VERSION);

    let mk = |name: &str, id: &str, sig: FuncSig, contract: RoutineContract| LatentSymbol {
        module: "ns.test".into(),
        name: name.into(),
        sig,
        doc: String::new(),
        tags: vec![],
        provider: SymbolProvider::WitOnly {
            path: "in-memory".into(),
        },
        contract: Some(contract),
        z_behavior: vec![],
        z_semantic: vec![],
        probe_outputs: vec![],
        z_semantic_parts: vec![],
        z_behavior_parts: vec![],
        semantic_id: Some(id.into()),
        evidence: Some(SymbolEvidence {
            status: "contract_tested".into(),
            probes_passed: 4,
            probes_total: 4,
            checker_version: "test".into(),
            assumptions: vec![],
        }),
    };

    let mut table = LatentSymbolTable::new();
    table
        .upsert_by_semantic_id(mk("inc", &id_a, sig_1.clone(), c_pure.clone()))
        .expect("insert id_a");

    // Same (module, name), different semantic_id -> rejected.
    assert!(table
        .upsert_by_semantic_id(mk("inc", &id_b, sig_1.clone(), c_pure.clone()))
        .is_err());

    // Same semantic_id, incompatible sig -> rejected.
    assert!(table
        .upsert_by_semantic_id(mk("inc_alias", &id_a, sig_2, c_pure.clone()))
        .is_err());

    // Same semantic_id, incompatible contract -> rejected.
    assert!(table
        .upsert_by_semantic_id(mk("inc_alias", &id_a, sig_1.clone(), c_mem))
        .is_err());

    // Idempotent update with matching semantic_id, name, sig, contract -> allowed.
    table
        .upsert_by_semantic_id(mk("inc", &id_a, sig_1, c_pure))
        .expect("idempotent upsert");
    assert_eq!(table.symbols.len(), 1);
}

#[test]
fn loads_legacy_vlst_json_without_semantic_id_or_evidence() {
    let dir = temp_dir("legacy");
    let path = dir.join("legacy.vlst.json");
    let legacy = serde_json::json!({
        "schema_version": 1,
        "embedding_dim": vc_bridge::EMBEDDING_DIM,
        "symbols": [
            {
                "module": "std.bits",
                "name": "popcnt",
                "sig": { "params": ["i32"], "results": ["i32"] },
                "doc": "legacy symbol",
                "tags": ["bits"],
                "provider": { "kind": "builtin" }
            }
        ]
    });
    fs::write(&path, serde_json::to_vec_pretty(&legacy).unwrap()).unwrap();
    let loaded = LatentSymbolTable::load_json(&path).expect("load legacy vlst");
    assert_eq!(loaded.symbols.len(), 1);
    assert!(loaded.symbols[0].semantic_id.is_none());
    assert!(loaded.symbols[0].evidence.is_none());
    let _ = fs::remove_dir_all(&dir);
}
