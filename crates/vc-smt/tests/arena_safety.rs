#![allow(clippy::expect_used, clippy::unwrap_used)]

use vc_ir::typed_mask::{TypedStackMaskState, TypedToken, TypedValConfig};
use vc_ir::{validate_module, Func, FuncSig, Instr, Module, ValType, PROGRAM_IR_VERSION};
use vc_smt::{check_equivalence, SolverBackend};

fn build_arena_mod(
    params: Vec<ValType>,
    locals: Vec<ValType>,
    seq_names: &[&str],
    export: &str,
) -> Module {
    let cfg = TypedValConfig {
        params,
        result: ValType::I32,
        locals,
        memory_pages: Some(1),
        imports: vec![],
        helpers: vec![],
        max_tokens: 96,
        max_control_depth: 6,
        allow_arena: true,
        i32_lits: vec![],
        i64_lits: vec![],
    };
    let mut st = TypedStackMaskState::new(cfg).expect("arena mask state");
    let vocab: Vec<String> = st.vocab().iter().map(TypedToken::name).collect();
    for tok in seq_names {
        let tid = vocab
            .iter()
            .position(|n| n == tok)
            .unwrap_or_else(|| panic!("unknown token `{tok}`"));
        assert!(
            st.valid_mask()[tid],
            "token `{tok}` masked out in `{export}`"
        );
        st.step(tid).expect("step token");
    }
    let m = st.into_module(export).expect("into_module");
    validate_module(&m).expect("validate_module");
    m
}

fn const_one_spec(params: Vec<ValType>, export: &str) -> Module {
    let m = Module {
        program_ir_version: PROGRAM_IR_VERSION,
        export_name: export.into(),
        imports: vec![],
        memory_pages: Some(1),
        helpers: vec![],
        func: Func {
            sig: FuncSig {
                params,
                results: vec![ValType::I32],
            },
            locals: vec![],
            body: vec![Instr::I32Const { value: 1 }, Instr::Return],
        },
    };
    validate_module(&m).expect("validate const 1 spec");
    m
}

fn wrap_preserve_cursor(prop: &mut Module) {
    // Save raw mem[ARENA_CURSOR_ADDR] before running the property and restore it right
    // before return so `check_equivalence` verifies BOTH:
    //   1) the safety predicate returns 1 for all inputs & all symbolic mem0, and
    //   2) arena ops never mutate any byte outside mem[4092..4096].
    let saved_idx = (prop.func.sig.params.len() + prop.func.locals.len()) as u32;
    prop.func.locals.push(ValType::I32);
    let ret = prop.func.body.pop().expect("trailing return");
    assert_eq!(ret, Instr::Return);

    let mut wrapped = vec![
        Instr::I32Const {
            value: vc_ir::ARENA_CURSOR_ADDR as i32,
        },
        Instr::I32Load { offset: 0 },
        Instr::LocalSet { index: saved_idx },
    ];
    wrapped.append(&mut prop.func.body);
    wrapped.extend([
        Instr::I32Const {
            value: vc_ir::ARENA_CURSOR_ADDR as i32,
        },
        Instr::LocalGet { index: saved_idx },
        Instr::I32Store { offset: 0 },
        Instr::Return,
    ]);
    prop.func.body = wrapped;
    validate_module(prop).expect("validate cursor-preserving property");
}

fn assert_z3_proved(spec: &Module, mut prop: Module, name: &str) {
    wrap_preserve_cursor(&mut prop);
    let rep = check_equivalence(spec, &prop, SolverBackend::Auto)
        .unwrap_or_else(|e| panic!("Z3 proof `{name}` errored: {e:#}"));
    assert!(rep.equivalent, "proof `{name}` failed: {rep:?}");
    assert_eq!(rep.solver, "z3", "expected z3 solver for `{name}`");
    assert!(
        rep.proven_formal,
        "expected formal proof for `{name}`, got {rep:?}"
    );
}

#[test]
fn z3_proves_arena_alloc_bounds_and_alignment() {
    // p = arena_alloc(size);
    // return (p == 0) || (p >=u 4096 && (p & 7) == 0 && p <=u 65536 && ((size + 7) & -8) <=u (65536 - p))
    let mut prop = build_arena_mod(
        vec![ValType::I32],
        vec![ValType::I32],
        &[
            "local_get_0",
            "arena_alloc",
            "local_set_1",
            "i32_const_1",
            "return",
        ],
        "prop_bounds",
    );
    let ret = prop.func.body.pop().unwrap();
    assert_eq!(ret, Instr::Return);
    prop.func.body.pop(); // remove dummy I32Const { value: 1 }

    // Push (p == 0)
    prop.func.body.extend([
        Instr::LocalGet { index: 1 },
        Instr::I32Eqz,
        // if p == 0 -> 1 else check bounds & alignment
        Instr::IfElse {
            result: Some(ValType::I32),
            then_body: vec![Instr::I32Const { value: 1 }],
            else_body: vec![
                // p >=u 4096  <=>  !(p <u 4096)
                Instr::LocalGet { index: 1 },
                Instr::I32Const { value: 4096 },
                Instr::I32LtU,
                Instr::I32Eqz,
                // (p & 7) == 0
                Instr::LocalGet { index: 1 },
                Instr::I32Const { value: 7 },
                Instr::I32And,
                Instr::I32Eqz,
                Instr::I32And,
                // p <=u 65536 <=> !(p >u 65536)
                Instr::LocalGet { index: 1 },
                Instr::I32Const { value: 65_536 },
                Instr::I32GtU,
                Instr::I32Eqz,
                Instr::I32And,
                // ((size + 7) & -8) <=u (65536 - p)
                Instr::LocalGet { index: 0 },
                Instr::I32Const { value: 7 },
                Instr::I32Add,
                Instr::I32Const { value: -8 },
                Instr::I32And,
                Instr::I32Const { value: 65_536 },
                Instr::LocalGet { index: 1 },
                Instr::I32Sub,
                Instr::I32GtU,
                Instr::I32Eqz,
                Instr::I32And,
            ],
        },
        Instr::Return,
    ]);
    validate_module(&prop).unwrap();
    let spec = const_one_spec(vec![ValType::I32], "prop_bounds");
    assert_z3_proved(&spec, prop, "arena_alloc_bounds_and_alignment");
}

#[test]
fn z3_proves_arena_consecutive_allocs_disjoint() {
    // p1 = arena_alloc(s1); p2 = arena_alloc(s2);
    // return (p1 == 0) || (p2 == 0) || (p2 >=u p1 + ((s1 + 7) & -8) && p2 >=u p1)
    let mut prop = build_arena_mod(
        vec![ValType::I32, ValType::I32],
        vec![ValType::I32, ValType::I32],
        &[
            "local_get_0",
            "arena_alloc",
            "local_set_2",
            "local_get_1",
            "arena_alloc",
            "local_set_3",
            "i32_const_1",
            "return",
        ],
        "prop_disjoint",
    );
    prop.func.body.pop();
    prop.func.body.pop();
    prop.func.body.extend([
        Instr::LocalGet { index: 2 },
        Instr::I32Eqz,
        Instr::LocalGet { index: 3 },
        Instr::I32Eqz,
        Instr::I32Or,
        Instr::IfElse {
            result: Some(ValType::I32),
            then_body: vec![Instr::I32Const { value: 1 }],
            else_body: vec![
                // p2 >=u p1 + ((s1 + 7) & -8)
                Instr::LocalGet { index: 3 },
                Instr::LocalGet { index: 2 },
                Instr::LocalGet { index: 0 },
                Instr::I32Const { value: 7 },
                Instr::I32Add,
                Instr::I32Const { value: -8 },
                Instr::I32And,
                Instr::I32Add,
                Instr::I32LtU,
                Instr::I32Eqz,
                // p2 >=u p1 (rules out wraparound)
                Instr::LocalGet { index: 3 },
                Instr::LocalGet { index: 2 },
                Instr::I32LtU,
                Instr::I32Eqz,
                Instr::I32And,
            ],
        },
        Instr::Return,
    ]);
    validate_module(&prop).unwrap();
    let spec = const_one_spec(vec![ValType::I32, ValType::I32], "prop_disjoint");
    assert_z3_proved(&spec, prop, "arena_consecutive_allocs_disjoint");
}

#[test]
fn z3_proves_arena_mark_reset_reclaims_exact_ptr() {
    // m = arena_mark(); p1 = arena_alloc(16); arena_reset(m); p2 = arena_alloc(16); return p1 == p2
    let prop = build_arena_mod(
        vec![],
        vec![ValType::I32, ValType::I32, ValType::I32],
        &[
            "arena_mark",
            "local_set_0",
            "i32_const_16",
            "arena_alloc",
            "local_set_1",
            "local_get_0",
            "arena_reset",
            "i32_const_16",
            "arena_alloc",
            "local_set_2",
            "local_get_1",
            "local_get_2",
            "i32_eq",
            "return",
        ],
        "prop_mark_reset",
    );
    let spec = const_one_spec(vec![], "prop_mark_reset");
    assert_z3_proved(&spec, prop, "arena_mark_reset_reclaims_exact_ptr");
}

#[test]
fn z3_proves_arena_reset_hostile_mark_clamped() {
    // c0 = arena_mark(); arena_reset(hostile); c1 = arena_mark(); return c1 >=u 4096 && c1 <=u c0
    let mut prop = build_arena_mod(
        vec![ValType::I32],
        vec![ValType::I32, ValType::I32],
        &[
            "arena_mark",
            "local_set_1",
            "local_get_0",
            "arena_reset",
            "arena_mark",
            "local_set_2",
            "i32_const_1",
            "return",
        ],
        "prop_clamp",
    );
    prop.func.body.pop();
    prop.func.body.pop();
    prop.func.body.extend([
        Instr::LocalGet { index: 2 },
        Instr::I32Const { value: 4096 },
        Instr::I32LtU,
        Instr::I32Eqz,
        Instr::LocalGet { index: 2 },
        Instr::LocalGet { index: 1 },
        Instr::I32GtU,
        Instr::I32Eqz,
        Instr::I32And,
        Instr::Return,
    ]);
    validate_module(&prop).unwrap();
    let spec = const_one_spec(vec![ValType::I32], "prop_clamp");
    assert_z3_proved(&spec, prop, "arena_reset_hostile_mark_clamped");
}
