//! Transactional Compare-and-Swap (CAS) instruction-span patching over Program IR v2 modules.
//!
//! Ensures an exact expected instruction slice matches at `offset`, guarantees zero outside-span
//! mutations via SHA-256 verification of untouched functions, and validates the resulting module
//! before returning.

use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};
use thiserror::Error;

use crate::ast::{Instr, Module};
use crate::validate::{validate_module, ValidationError};

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(tag = "kind", rename_all = "snake_case")]
pub enum PatchTarget {
    Main,
    Helper { index: usize },
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct IrPatch {
    pub target: PatchTarget,
    pub offset: usize,
    pub expected: Vec<Instr>,
    pub replacement: Vec<Instr>,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct PatchOutcome {
    pub module: Module,
    pub target_changed: PatchTarget,
    pub untouched_helper_digests: Vec<String>,
}

#[derive(Debug, Error)]
pub enum PatchError {
    #[error("helper target index {index} out of bounds (total helpers: {total})")]
    HelperOutOfBounds { index: usize, total: usize },
    #[error("patch range {offset}..{} exceeds target body length {body_len}", offset + expected_len)]
    RangeOutOfBounds {
        offset: usize,
        expected_len: usize,
        body_len: usize,
    },
    #[error("compare-and-swap mismatch at offset {offset}: existing instructions do not match `expected`")]
    ExpectedMismatch { offset: usize },
    #[error("internal invariant violated: untouched function digest changed")]
    UntouchedMutation,
    #[error("patched module failed static validation: {0}")]
    InvalidPatchedModule(#[from] ValidationError),
}

fn json_sha256<T: Serialize>(value: &T) -> String {
    let bytes = serde_json::to_vec(value).unwrap_or_default();
    let mut h = Sha256::new();
    h.update(&bytes);
    hex::encode(h.finalize())
}

/// Apply a transactional Compare-and-Swap instruction slice replacement onto `module`.
pub fn apply_cas_patch(module: &Module, patch: &IrPatch) -> Result<PatchOutcome, PatchError> {
    let pre_main_digest = json_sha256(&module.func);
    let pre_helper_digests: Vec<String> = module.helpers.iter().map(json_sha256).collect();

    let mut next = module.clone();
    let target_body: &mut Vec<Instr> = match patch.target {
        PatchTarget::Main => &mut next.func.body,
        PatchTarget::Helper { index } => {
            let total = next.helpers.len();
            let h = next
                .helpers
                .get_mut(index)
                .ok_or(PatchError::HelperOutOfBounds { index, total })?;
            &mut h.body
        }
    };

    let end = patch
        .offset
        .checked_add(patch.expected.len())
        .filter(|&e| e <= target_body.len())
        .ok_or(PatchError::RangeOutOfBounds {
            offset: patch.offset,
            expected_len: patch.expected.len(),
            body_len: target_body.len(),
        })?;

    if target_body[patch.offset..end] != patch.expected[..] {
        return Err(PatchError::ExpectedMismatch {
            offset: patch.offset,
        });
    }

    target_body.splice(patch.offset..end, patch.replacement.iter().cloned());

    // Confirm zero outside-span mutations across every untouched function.
    let mut untouched_helper_digests = Vec::new();
    match patch.target {
        PatchTarget::Main => {
            for (h, pre) in next.helpers.iter().zip(pre_helper_digests.iter()) {
                let d = json_sha256(h);
                if &d != pre {
                    return Err(PatchError::UntouchedMutation);
                }
                untouched_helper_digests.push(d);
            }
        }
        PatchTarget::Helper { index } => {
            if json_sha256(&next.func) != pre_main_digest {
                return Err(PatchError::UntouchedMutation);
            }
            for (idx, (h, pre)) in next
                .helpers
                .iter()
                .zip(pre_helper_digests.iter())
                .enumerate()
            {
                let d = json_sha256(h);
                if idx != index {
                    if &d != pre {
                        return Err(PatchError::UntouchedMutation);
                    }
                    untouched_helper_digests.push(d);
                }
            }
        }
    }

    validate_module(&next)?;

    Ok(PatchOutcome {
        module: next,
        target_changed: patch.target.clone(),
        untouched_helper_digests,
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::ast::{Func, FuncSig, ValType, PROGRAM_IR_VERSION};

    fn sample_with_helper() -> Module {
        let helper = Func {
            sig: FuncSig {
                params: vec![ValType::I32],
                results: vec![ValType::I32],
            },
            locals: vec![],
            body: vec![
                Instr::LocalGet { index: 0 },
                Instr::I32Const { value: 1 },
                Instr::I32Add,
                Instr::Return,
            ],
        };
        Module {
            program_ir_version: PROGRAM_IR_VERSION,
            export_name: "run".into(),
            imports: vec![],
            memory_pages: None,
            helpers: vec![helper],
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
        }
    }

    #[test]
    fn cas_patch_succeeds_and_preserves_untouched_helper() {
        let m = sample_with_helper();
        let patch = IrPatch {
            target: PatchTarget::Main,
            offset: 2,
            expected: vec![Instr::I32Add],
            replacement: vec![Instr::I32Sub],
        };
        let out = apply_cas_patch(&m, &patch).expect("valid CAS patch");
        assert_eq!(out.untouched_helper_digests.len(), 1);
        assert_eq!(out.untouched_helper_digests[0], json_sha256(&m.helpers[0]));
        assert_eq!(out.module.func.body[2], Instr::I32Sub);
    }

    #[test]
    fn cas_patch_rejects_mismatch_and_invalid_ir() {
        let m = sample_with_helper();
        let bad_expected = IrPatch {
            target: PatchTarget::Main,
            offset: 2,
            expected: vec![Instr::I32Mul],
            replacement: vec![Instr::I32Sub],
        };
        assert!(matches!(
            apply_cas_patch(&m, &bad_expected),
            Err(PatchError::ExpectedMismatch { offset: 2 })
        ));

        let bad_ir = IrPatch {
            target: PatchTarget::Main,
            offset: 2,
            expected: vec![Instr::I32Add, Instr::Return],
            replacement: vec![Instr::I32Add], // missing return -> invalid!
        };
        assert!(matches!(
            apply_cas_patch(&m, &bad_ir),
            Err(PatchError::InvalidPatchedModule(_))
        ));
    }
}
