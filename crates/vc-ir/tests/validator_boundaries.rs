//! Exhaustive boundary tests verifying every major `vc_ir::ValidationError` class fails closed.

use vc_ir::{
    validate_module, Func, FuncSig, ImportDecl, Instr, Module, ValType, ValidationError,
    PROGRAM_IR_VERSION,
};

fn base_module(params: Vec<ValType>, results: Vec<ValType>, body: Vec<Instr>) -> Module {
    Module {
        program_ir_version: PROGRAM_IR_VERSION,
        export_name: "run".into(),
        imports: vec![],
        memory_pages: None,
        helpers: vec![],
        func: Func {
            sig: FuncSig { params, results },
            locals: vec![],
            body,
        },
    }
}

#[test]
fn rejects_stack_underflow_and_type_mismatch() {
    let underflow = base_module(
        vec![ValType::I32],
        vec![ValType::I32],
        vec![Instr::I32Add, Instr::Return],
    );
    assert!(matches!(
        validate_module(&underflow),
        Err(ValidationError::StackUnderflow { .. })
    ));

    let mismatch = base_module(
        vec![ValType::I64, ValType::I32],
        vec![ValType::I32],
        vec![
            Instr::LocalGet { index: 0 },
            Instr::LocalGet { index: 1 },
            Instr::I32Add,
            Instr::Return,
        ],
    );
    assert!(matches!(
        validate_module(&mismatch),
        Err(ValidationError::StackTypeMismatch { .. })
    ));
}

#[test]
fn rejects_oob_local_import_call_local_and_branch_depth() {
    let local_oob = base_module(
        vec![ValType::I32],
        vec![ValType::I32],
        vec![Instr::LocalGet { index: 5 }, Instr::Return],
    );
    assert!(matches!(
        validate_module(&local_oob),
        Err(ValidationError::LocalOob { index: 5, .. })
    ));

    let imp_oob = base_module(
        vec![],
        vec![ValType::I32],
        vec![Instr::CallImport { index: 0 }, Instr::Return],
    );
    assert!(matches!(
        validate_module(&imp_oob),
        Err(ValidationError::ImportOob { index: 0, .. })
    ));

    let call_local_oob = base_module(
        vec![],
        vec![ValType::I32],
        vec![Instr::CallLocal { index: 0 }, Instr::Return],
    );
    assert!(matches!(
        validate_module(&call_local_oob),
        Err(ValidationError::CallLocalOob { index: 0, .. })
    ));

    let br_oob = base_module(
        vec![],
        vec![ValType::I32],
        vec![
            Instr::Br { depth: 2 },
            Instr::I32Const { value: 0 },
            Instr::Return,
        ],
    );
    assert!(matches!(
        validate_module(&br_oob),
        Err(ValidationError::BranchDepthOob { depth: 2, .. })
    ));
}

#[test]
fn rejects_missing_memory_and_bad_return_stack_and_duplicate_imports() {
    let no_mem = base_module(
        vec![ValType::I32],
        vec![ValType::I32],
        vec![
            Instr::LocalGet { index: 0 },
            Instr::I32Load { offset: 0 },
            Instr::Return,
        ],
    );
    assert!(matches!(
        validate_module(&no_mem),
        Err(ValidationError::MemoryRequired)
    ));

    let extra_stack = base_module(
        vec![ValType::I32],
        vec![ValType::I32],
        vec![
            Instr::LocalGet { index: 0 },
            Instr::I32Const { value: 1 },
            Instr::Return,
        ],
    );
    assert!(matches!(
        validate_module(&extra_stack),
        Err(ValidationError::BadReturnStack {
            depth: 2,
            expected: 1
        })
    ));

    let mut dup_imp = base_module(
        vec![],
        vec![ValType::I32],
        vec![Instr::I32Const { value: 0 }, Instr::Return],
    );
    let imp = ImportDecl {
        module: "std.bits".into(),
        name: "popcnt".into(),
        sig: FuncSig {
            params: vec![ValType::I32],
            results: vec![ValType::I32],
        },
    };
    dup_imp.imports = vec![imp.clone(), imp];
    assert!(matches!(
        validate_module(&dup_imp),
        Err(ValidationError::DuplicateImport { .. })
    ));
}
