#![forbid(unsafe_code)]
//! Verifier-driven refinement over Program IR (random search in v0).

mod check;
pub mod const_opt;
pub mod egraph;
pub mod peephole;
mod random;
mod refiner;
pub mod souper;
mod spec;
pub mod typed_enum;
pub mod typed_repair;

pub use egraph::{
    canonicalize_module, canonicalize_tokens, CanonicalizeReport, EGraphConfig, IrAstCost,
    IrConstFold, IrLang, LocalVar, TokenVocabCost,
};
pub use random::{wrong_sub_add_signature, RandomIrRefiner};
pub use refiner::ProgramRefiner;
pub use souper::superoptimize_module;
pub use spec::{Spec, SpecCase};
pub use typed_enum::synthesize_typed_bottom_up;
pub use typed_repair::{
    generate_bounded_structural_edits, repair_typed_candidate_constants,
    repair_typed_candidate_structural, synthesize_typed_flexible_constants,
    StructuralEditCandidate, StructuralEditKind, TypedRepairCase,
};

#[cfg(test)]
mod tests {
    use super::*;
    use vc_ir::{Func, FuncSig, Instr, Module, ValType, PROGRAM_IR_VERSION};

    fn add_spec() -> Spec {
        Spec {
            cases: vec![
                SpecCase {
                    args: vec![1, 2],
                    expect_i32: 3,
                },
                SpecCase {
                    args: vec![40, 2],
                    expect_i32: 42,
                },
                SpecCase {
                    args: vec![-1, 1],
                    expect_i32: 0,
                },
            ],
        }
    }

    #[test]
    fn spec_roundtrip_json() {
        let spec = add_spec();
        let raw = serde_json::to_vec(&spec).expect("serialize");
        let back: Spec = Spec::from_json_slice(&raw).expect("parse");
        assert_eq!(back, spec);
    }

    #[test]
    fn random_refiner_finds_add_from_sub() {
        let spec = add_spec();
        let initial = wrong_sub_add_signature();
        let refiner = RandomIrRefiner::new(0x0ADD_5EED);
        let refined = refiner
            .refine(&initial, &spec, 50_000, 256)
            .expect("should find add program");
        let mut cache = crate::check::ModuleSpecCache::new();
        cache
            .satisfies(&refined, &spec, 50_000, None)
            .expect("refined module passes spec");
        assert!(
            refined.func.body.windows(2).any(|w| {
                matches!(
                    (&w[0], &w[1]),
                    (&Instr::LocalGet { index: 0 }, &Instr::LocalGet { index: 1 })
                        | (&Instr::LocalGet { index: 1 }, &Instr::LocalGet { index: 0 })
                )
            }),
            "expected i32 add of both params"
        );
        assert!(refined.func.body.contains(&Instr::I32Add));
    }

    #[test]
    fn refine_returns_initial_when_already_correct() {
        let spec = add_spec();
        let initial = Module {
            program_ir_version: PROGRAM_IR_VERSION,
            export_name: "run".into(),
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
        let refiner = RandomIrRefiner::new(1);
        let out = refiner
            .refine(&initial, &spec, 50_000, 10)
            .expect("noop refine");
        assert_eq!(out, initial);
    }

    #[test]
    fn superoptimize_forwards_byte_loads_and_proves_abv_equivalence() {
        let m = Module {
            program_ir_version: PROGRAM_IR_VERSION,
            export_name: "run".into(),
            imports: vec![],
            memory_pages: Some(1),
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
                    Instr::I32Const { value: 255 },
                    Instr::I32And,
                    Instr::I32Store8 { offset: 0 },
                    Instr::LocalGet { index: 0 },
                    Instr::LocalGet { index: 1 },
                    Instr::I32Const { value: 8 },
                    Instr::I32ShrU,
                    Instr::I32Const { value: 255 },
                    Instr::I32And,
                    Instr::I32Store8 { offset: 4 },
                    Instr::LocalGet { index: 0 },
                    Instr::I32Load8U { offset: 0 },
                    Instr::LocalGet { index: 0 },
                    Instr::I32Load8U { offset: 4 },
                    Instr::I32Xor,
                    Instr::Return,
                ],
            },
        };
        let rep = superoptimize_module(&m, EGraphConfig::default()).expect("superoptimize mem");
        assert!(rep.changed);
        assert!(rep.opt_instrs <= rep.orig_instrs);
        assert!(
            !rep.module
                .func
                .body
                .iter()
                .any(|i| matches!(i, Instr::I32Load8U { .. })),
            "expected byte loads forwarded out: {:?}",
            rep.module.func.body
        );
    }
}
