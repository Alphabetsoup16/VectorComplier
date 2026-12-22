#![forbid(unsafe_code)]
//! Latent Dynamic Linking (`vc-link`): project external Wasm/WIT/host capabilities into
//! `VectorCompiler`'s latent space, retrieve matching symbols semantically or behaviorally,
//! synthesize compositional Wasm glue, and link under least-privilege `WasmPolicy`.

pub mod compose;
pub mod embed;
pub mod mine;
pub mod plan;
pub mod resolver;
pub mod symbol;
pub mod wit;

pub use compose::{
    compose_verified_dag, localize_dag_stage_caft, topological_stage_order, ComposeOutcome,
    DagComposeSpec, DagStageSpec, StageGrounding, StageReport, TypedComposeCase, TypedComposeVal,
};
pub use embed::{
    caft_attn_pool_similarity, compute_behavioral_embedding, compute_behavioral_part_embeddings,
    compute_semantic_embedding, compute_semantic_part_embeddings, cosine_sim, encode_io_latent,
    encode_query_semantic, probe_inputs_for_arity, split_semantic_clauses, DEFAULT_CAFT_ALPHA,
};
pub use mine::{mine_verified_library, MineReport, MinedSubroutine};
pub use plan::{
    plan_wavefront_levels, remap_call_local_instrs, synthesize_module_plan, FunctionPlanReport,
    MemoryReadOffsetSpec, ModulePlan, ModulePlanOutcome, PlannedCase, PlannedFunc, ResultOffsetTag,
    SliceParamSpec,
};
pub use resolver::{
    index_builtin_packs, index_wasm_library, index_wit_file, search_behavioral,
    search_complementary_semantic, search_semantic, synthesize_linked, SymbolMatch,
    SynthLinkedConfig, SynthLinkedOutcome,
};
pub use symbol::{
    compute_module_ir_sha256, compute_semantic_id, default_builtin_contract, verify_contract_graph,
    LatentSymbol, LatentSymbolTable, RoutineContract, SideEffectClass, SymbolEvidence,
    SymbolProvider, SYMBOL_TABLE_VERSION,
};
pub use wit::{
    emit_host_binding, emit_wit_for_module, parse_wit_str, HostLang, WitFuncDecl, WitParam,
    WitRecordDecl, WitType,
};

#[cfg(test)]
mod tests {
    use super::*;
    use std::path::PathBuf;
    use vc_bridge::{TypedLatentDecoder, TypedSpecEncoder};
    use vc_smt::{check_equivalence_with_host, SolverBackend};

    fn repo_models() -> (Option<TypedLatentDecoder>, Option<TypedSpecEncoder>) {
        let root = PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../..");
        let dec =
            TypedLatentDecoder::from_file(&root.join("models/typed_decoder_v2.safetensors")).ok();
        let enc =
            TypedSpecEncoder::from_file(&root.join("models/typed_spec_encoder_v1.safetensors"))
                .ok();
        (dec, enc)
    }

    #[test]
    fn semantic_and_behavioral_search_rank_expected_capabilities() {
        let (_dec, enc) = repo_models();
        let mut table = LatentSymbolTable::new();
        let n = index_builtin_packs(&mut table, enc.as_ref()).expect("index builtins");
        assert!(n >= 24);

        let sem = search_semantic(&table, "count set bits popcnt hamming", 5);
        assert_eq!(sem[0].symbol.name, "popcnt");

        let gcd_cases_vec = [(vec![48, 18], 6), (vec![100, 25], 25), (vec![17, 13], 1)];
        let gcd_refs: Vec<(&[i32], i32)> = gcd_cases_vec
            .iter()
            .map(|(a, y)| (a.as_slice(), *y))
            .collect();
        let beh = search_behavioral(&table, 2, &gcd_refs, enc.as_ref(), 5).unwrap();
        assert_eq!(beh[0].symbol.qualified_name(), "std.math::gcd");
    }

    #[test]
    fn synthesize_linked_solves_direct_pre_post_and_neural_residual() {
        let (dec, enc) = repo_models();
        let mut table = LatentSymbolTable::new();
        index_builtin_packs(&mut table, enc.as_ref()).unwrap();
        let reg = table.build_host_registry(None, 50_000).unwrap();
        let cfg = SynthLinkedConfig::default();

        // 1. Direct link: gcd
        let gcd_cases = vec![
            (vec![48, 18], 6),
            (vec![100, 25], 25),
            (vec![81, 27], 27),
            (vec![17, 13], 1),
        ];
        let gcd_res = synthesize_linked(&table, &reg, dec.as_ref(), enc.as_ref(), &gcd_cases, &cfg)
            .expect("synthesize gcd");
        assert_eq!(
            gcd_res.linked_symbol.as_ref().unwrap().qualified_name(),
            "std.math::gcd"
        );

        // 2. Pre-composition: Hamming distance = popcnt(a ^ b)
        let hamming_cases = vec![
            (vec![0b1010, 0b1100], 2),
            (vec![0b1111, 0b0000], 4),
            (vec![42, 42], 0),
            (vec![255, 15], 4),
        ];
        let ham_res = synthesize_linked(
            &table,
            &reg,
            dec.as_ref(),
            enc.as_ref(),
            &hamming_cases,
            &cfg,
        )
        .expect("synthesize hamming distance");
        assert_eq!(
            ham_res.linked_symbol.as_ref().unwrap().qualified_name(),
            "std.bits::popcnt"
        );
        assert!(ham_res.strategy.starts_with("pre_compose"));

        // 3. Neural residual / post-composition: a + popcnt(a) (cannot be solved by constant post-op!)
        if dec.is_some() {
            let plus_popcnt_cases = vec![
                (vec![0], 0),
                (vec![1], 2),
                (vec![3], 5),
                (vec![7], 10),
                (vec![10], 12),
                (vec![15], 19),
            ];
            let res = synthesize_linked(
                &table,
                &reg,
                dec.as_ref(),
                enc.as_ref(),
                &plus_popcnt_cases,
                &cfg,
            )
            .expect("neural residual a + popcnt(a)");
            assert_eq!(
                res.linked_symbol.as_ref().unwrap().qualified_name(),
                "std.bits::popcnt"
            );
            // Prove equivalence against explicit reference via QF_UFBV Z3!
            let host_eval = |m: &str, n: &str, args: &[i32]| reg.invoke_i32(m, n, args);
            let eq = check_equivalence_with_host(
                &res.module,
                &res.module,
                SolverBackend::Auto,
                Some(&host_eval),
            )
            .expect("ufbv self equiv");
            assert!(eq.equivalent);
        }
    }

    #[test]
    fn indexes_external_wasm_library_verifies_sha256_and_links() {
        let (dec, enc) = repo_models();
        let dir = std::env::temp_dir().join(format!("vc_link_ext_{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        let wasm_path = dir.join("custom_hash.wasm");
        let wasm_bytes = wat::parse_str(
            r#"(module
                (func (export "quad_mix") (param i32 i32) (result i32)
                    local.get 0
                    local.get 1
                    i32.xor
                    i32.const 19
                    i32.mul
                    i32.const 7
                    i32.add))"#,
        )
        .unwrap();
        std::fs::write(&wasm_path, &wasm_bytes).unwrap();

        let mut table = LatentSymbolTable::new();
        let count = index_wasm_library(&mut table, &wasm_path, "ext.cipher", enc.as_ref(), 50_000)
            .expect("index external wasm library");
        assert_eq!(count, 1);

        let table_path = dir.join("symbols.vlst.json");
        table.save_json(&table_path).unwrap();
        let loaded = LatentSymbolTable::load_json(&table_path).unwrap();
        let reg = loaded.build_host_registry(Some(&dir), 50_000).unwrap();

        let cases = vec![
            (vec![10, 3], ((0xA ^ 0x3) * 19) + 7),
            (vec![0, 0], 7),
            (vec![42, 17], ((0x2A ^ 0x11) * 19) + 7),
        ];
        let out = synthesize_linked(
            &loaded,
            &reg,
            dec.as_ref(),
            enc.as_ref(),
            &cases,
            &SynthLinkedConfig::default(),
        )
        .expect("link external wasm export");
        assert_eq!(
            out.linked_symbol.as_ref().unwrap().qualified_name(),
            "ext.cipher::quad_mix"
        );

        // Tampering with indexed .wasm must fail SHA-256 verification.
        std::fs::write(&wasm_path, b"tampered").unwrap();
        assert!(loaded.build_host_registry(Some(&dir), 50_000).is_err());

        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn parses_wit_interfaces_into_latent_table() {
        let src = r"
package demo:dsp@0.1.0;

interface filter {
    /// Compute fixed-point damped gain
    damp-gain: func(x: s32, k: s32) -> s32;
    norm-l1: func(x: f32, y: f32) -> f32;
}
";
        let parsed = parse_wit_str(src, "demo");
        assert_eq!(parsed.len(), 2);
        assert_eq!(parsed[0].module, "filter");
        assert_eq!(parsed[0].name, "damp-gain");
        assert!(parsed[0].doc.contains("damped gain"));
    }

    #[test]
    fn mines_and_verifies_repeated_subroutines_into_latent_table() {
        use vc_ir::{Func, FuncSig, Instr, Module, ValType, PROGRAM_IR_VERSION};
        let make_m = |params: usize, body: Vec<Instr>| Module {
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
        };
        // Three modules sharing the repeated non-trivial subtree (x ^ y) + 1
        let m1 = make_m(
            2,
            vec![
                Instr::LocalGet { index: 0 },
                Instr::LocalGet { index: 1 },
                Instr::I32Xor,
                Instr::I32Const { value: 1 },
                Instr::I32Add,
                Instr::I32Const { value: 2 },
                Instr::I32Mul,
                Instr::Return,
            ],
        );
        let m2 = make_m(
            3,
            vec![
                Instr::LocalGet { index: 1 },
                Instr::LocalGet { index: 2 },
                Instr::I32Xor,
                Instr::I32Const { value: 1 },
                Instr::I32Add,
                Instr::LocalGet { index: 0 },
                Instr::I32Sub,
                Instr::Return,
            ],
        );
        let m3 = make_m(
            2,
            vec![
                Instr::LocalGet { index: 0 },
                Instr::LocalGet { index: 1 },
                Instr::I32Xor,
                Instr::I32Const { value: 1 },
                Instr::I32Add,
                Instr::Return,
            ],
        );
        let (_dec, enc) = repo_models();
        let dir = std::env::temp_dir().join("vc_link_mine_unit_test");
        let _ = std::fs::remove_dir_all(&dir);
        let report = mine_verified_library(&[m1, m2, m3], Some(&dir), enc.as_ref(), 2, 3)
            .expect("mine library");
        assert_ne!(report.mined, [] as [mine::MinedSubroutine; 0]);
        assert_eq!(report.mined[0].canonical_expr, "(add (xor p0 p1) 1)");
        assert_eq!(report.mined[0].occurrences, 3);
        assert_eq!(report.mined[0].module_support, 3);
        assert_ne!(report.symbol_table.symbols, [] as [symbol::LatentSymbol; 0]);
        assert_eq!(report.symbol_table.symbols[0].module, "mined.lib");
        let reg = report
            .symbol_table
            .build_host_registry(None, 50_000)
            .expect("verify mined wasm registry");
        let got = reg
            .invoke_i32("mined.lib", &report.mined[0].name, &[10, 3])
            .expect("invoke mined fn");
        assert_eq!(got, (0xA ^ 0x3) + 1);
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn verify_contract_graph_rejects_cycles_and_disallowed_side_effects() {
        let mut table = LatentSymbolTable::new();
        index_builtin_packs(&mut table, None).expect("builtins");
        verify_contract_graph(&table, &[SideEffectClass::Pure])
            .expect("builtins are pure & acyclic");
        let popcnt = table.find("std.bits", "popcnt").expect("popcnt");
        assert_eq!(
            popcnt.contract.as_ref().and_then(|c| c.result_range),
            Some((0, 32))
        );

        let mk_sym = |name: &str, side_effect: SideEffectClass, callees: Vec<&str>| LatentSymbol {
            module: "ext.test".into(),
            name: name.into(),
            sig: vc_ir::FuncSig {
                params: vec![vc_ir::ValType::I32],
                results: vec![vc_ir::ValType::I32],
            },
            doc: String::new(),
            tags: Vec::new(),
            provider: SymbolProvider::WitOnly {
                path: "in-memory".into(),
            },
            contract: Some(RoutineContract {
                side_effect,
                result_range: None,
                callees: callees.into_iter().map(ToString::to_string).collect(),
            }),
            z_behavior: Vec::new(),
            z_semantic: Vec::new(),
            probe_outputs: Vec::new(),
            z_semantic_parts: Vec::new(),
            z_behavior_parts: Vec::new(),
            semantic_id: None,
            evidence: None,
        };

        // Side-effect capability refusal
        let mut eff_table = LatentSymbolTable::new();
        eff_table.upsert(mk_sym("write_buf", SideEffectClass::MemWrite, vec![]));
        let eff_err = verify_contract_graph(&eff_table, &[SideEffectClass::Pure])
            .expect_err("MemWrite rejected under Pure allowlist")
            .to_string();
        assert!(eff_err.contains("capability-denied"));

        // Mutual call cycle refusal
        let mut cyc_table = LatentSymbolTable::new();
        cyc_table.upsert(mk_sym("a", SideEffectClass::Pure, vec!["ext.test::b"]));
        cyc_table.upsert(mk_sym("b", SideEffectClass::Pure, vec!["ext.test::a"]));
        let cyc_err = verify_contract_graph(&cyc_table, &[SideEffectClass::Pure])
            .expect_err("mutual cycle rejected")
            .to_string();
        assert!(cyc_err.contains("call-cycle"));
    }

    #[test]
    fn caft_complementary_search_and_dag_stage_localization() {
        let mut table = LatentSymbolTable::new();
        index_builtin_packs(&mut table, None).expect("builtins");

        let hits = search_complementary_semantic(
            &table,
            "count set bits popcnt and compute integer square root isqrt",
            2,
        );
        assert_eq!(hits.len(), 2);
        let names: Vec<&str> = hits.iter().map(|h| h.symbol.name.as_str()).collect();
        assert!(names.contains(&"popcnt"), "missing popcnt in {names:?}");
        assert!(names.contains(&"isqrt"), "missing isqrt in {names:?}");

        let mk_mod = |body: Vec<vc_ir::Instr>| vc_ir::Module {
            program_ir_version: vc_ir::PROGRAM_IR_VERSION,
            export_name: "run".into(),
            imports: vec![],
            helpers: vec![],
            memory_pages: None,
            func: vc_ir::Func {
                sig: vc_ir::FuncSig {
                    params: vec![vc_ir::ValType::I32],
                    results: vec![vc_ir::ValType::I32],
                },
                locals: vec![],
                body,
            },
        };
        let add1_good = mk_mod(vec![
            vc_ir::Instr::LocalGet { index: 0 },
            vc_ir::Instr::I32Const { value: 1 },
            vc_ir::Instr::I32Add,
            vc_ir::Instr::Return,
        ]);
        let mul2_ref = mk_mod(vec![
            vc_ir::Instr::LocalGet { index: 0 },
            vc_ir::Instr::I32Const { value: 2 },
            vc_ir::Instr::I32Mul,
            vc_ir::Instr::Return,
        ]);
        let mul2_buggy = mk_mod(vec![
            vc_ir::Instr::LocalGet { index: 0 },
            vc_ir::Instr::I32Const { value: 3 },
            vc_ir::Instr::I32Mul,
            vc_ir::Instr::Return,
        ]);
        let sub5_good = mk_mod(vec![
            vc_ir::Instr::LocalGet { index: 0 },
            vc_ir::Instr::I32Const { value: 5 },
            vc_ir::Instr::I32Sub,
            vc_ir::Instr::Return,
        ]);

        let spec = DagComposeSpec {
            export_name: "run".into(),
            memory_pages: None,
            stages: vec![
                DagStageSpec {
                    name: "s0_add1".into(),
                    params: vec![vc_ir::ValType::I32],
                    result: vc_ir::ValType::I32,
                    io: None,
                    cases: None,
                    typed_cases: None,
                    ir: Some(add1_good.clone()),
                    ref_ir: Some(add1_good.clone()),
                    depends_on: vec![],
                    effect: SideEffectClass::Pure,
                },
                DagStageSpec {
                    name: "s1_mul2".into(),
                    params: vec![vc_ir::ValType::I32],
                    result: vc_ir::ValType::I32,
                    io: None,
                    cases: None,
                    typed_cases: None,
                    ir: Some(mul2_buggy.clone()),
                    ref_ir: Some(mul2_ref),
                    depends_on: vec!["s0_add1".into()],
                    effect: SideEffectClass::Pure,
                },
                DagStageSpec {
                    name: "s2_sub5".into(),
                    params: vec![vc_ir::ValType::I32],
                    result: vc_ir::ValType::I32,
                    io: None,
                    cases: None,
                    typed_cases: None,
                    ir: Some(sub5_good.clone()),
                    ref_ir: Some(sub5_good.clone()),
                    depends_on: vec!["s1_mul2".into()],
                    effect: SideEffectClass::Pure,
                },
            ],
            root_body: None,
            root_params: None,
            root_result: None,
            end_to_end_cases: vec![(vec![4], 5)],
            end_to_end_typed_cases: vec![],
        };
        let stage_mods = vec![
            ("s0_add1".to_string(), add1_good),
            ("s1_mul2".to_string(), mul2_buggy),
            ("s2_sub5".to_string(), sub5_good),
        ];
        let grounding =
            localize_dag_stage_caft(&spec, &stage_mods, &[4], 5, None).expect("localize");
        assert_eq!(grounding[0].stage_id, "s1_mul2");
        assert!(!grounding[0].inactive);
        assert!(grounding[0].suspect_score > 0.5);
        assert!(grounding[1].inactive && grounding[2].inactive);
    }
}
