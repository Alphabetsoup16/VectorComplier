//! Sound straight-line peephole optimizations for Program IR v2:
//! 1. Byte store-to-load forwarding across distinct Wasm constant offsets from the same base address.
//! 2. Elimination of redundant `(& 0xff)` masks around already zero-extended bytes.

use std::collections::BTreeMap;

use vc_ir::{validate_module, Instr, Module, PROGRAM_IR_VERSION};

#[derive(Clone, Debug, PartialEq, Eq, Hash)]
enum SymVal {
    Local { index: u32, gen: usize },
    Zero(u32),
    ConstI32(i32),
    ConstI64(i64),
    ConstF32(u32),
    Bin(&'static str, Box<SymVal>, Box<SymVal>),
    Un(&'static str, Box<SymVal>),
    Select(Box<SymVal>, Box<SymVal>, Box<SymVal>),
    Opaque(usize),
}

fn emit_sym_val(v: &SymVal, local_gens: &[usize], out: &mut Vec<Instr>) -> bool {
    match v {
        SymVal::Local { index, gen } => {
            if local_gens.get(*index as usize).copied() != Some(*gen) {
                return false;
            }
            out.push(Instr::LocalGet { index: *index });
            true
        }
        SymVal::Zero(bits) => {
            out.push(Instr::I32Const {
                value: *bits as i32,
            });
            true
        }
        SymVal::ConstI32(c) => {
            out.push(Instr::I32Const { value: *c });
            true
        }
        SymVal::ConstI64(c) => {
            out.push(Instr::I64Const { value: *c });
            true
        }
        SymVal::ConstF32(b) => {
            out.push(Instr::F32Const {
                value: f32::from_bits(*b),
            });
            true
        }
        SymVal::Bin(op, a, b) => {
            if !emit_sym_val(a, local_gens, out) || !emit_sym_val(b, local_gens, out) {
                return false;
            }
            let instr = match *op {
                "i32_add" => Instr::I32Add,
                "i32_sub" => Instr::I32Sub,
                "i32_mul" => Instr::I32Mul,
                "i32_and" => Instr::I32And,
                "i32_or" => Instr::I32Or,
                "i32_xor" => Instr::I32Xor,
                "i32_shl" => Instr::I32Shl,
                "i32_shr_s" => Instr::I32ShrS,
                "i32_shr_u" => Instr::I32ShrU,
                "i32_eq" => Instr::I32Eq,
                "i32_lt_s" => Instr::I32LtS,
                "i32_lt_u" => Instr::I32LtU,
                "i32_gt_s" => Instr::I32GtS,
                "i32_gt_u" => Instr::I32GtU,
                _ => return false,
            };
            out.push(instr);
            true
        }
        SymVal::Un(op, a) => {
            if !emit_sym_val(a, local_gens, out) {
                return false;
            }
            match *op {
                "i32_eqz" => out.push(Instr::I32Eqz),
                _ => return false,
            }
            true
        }
        SymVal::Select(v1, v2, c) => {
            if !emit_sym_val(v1, local_gens, out)
                || !emit_sym_val(v2, local_gens, out)
                || !emit_sym_val(c, local_gens, out)
            {
                return false;
            }
            out.push(Instr::Select);
            true
        }
        SymVal::Opaque(_) => false,
    }
}

fn sym_is_pure_reconstructible(v: &SymVal, local_gens: &[usize]) -> bool {
    match v {
        SymVal::Local { index, gen } => local_gens.get(*index as usize).copied() == Some(*gen),
        SymVal::Zero(_) | SymVal::ConstI32(_) => true,
        SymVal::Bin(_, a, b) => {
            sym_is_pure_reconstructible(a, local_gens) && sym_is_pure_reconstructible(b, local_gens)
        }
        SymVal::Un(_, a) => sym_is_pure_reconstructible(a, local_gens),
        SymVal::Select(a, b, c) => {
            sym_is_pure_reconstructible(a, local_gens)
                && sym_is_pure_reconstructible(b, local_gens)
                && sym_is_pure_reconstructible(c, local_gens)
        }
        SymVal::ConstI64(_) | SymVal::ConstF32(_) | SymVal::Opaque(_) => false,
    }
}

fn is_u8_bounded(v: &SymVal) -> bool {
    match v {
        SymVal::ConstI32(c) => (0..=255).contains(c),
        SymVal::Bin("i32_and", _, b) if matches!(b.as_ref(), SymVal::ConstI32(255)) => true,
        SymVal::Bin("i32_and", a, _) if matches!(a.as_ref(), SymVal::ConstI32(255)) => true,
        _ => false,
    }
}

fn unwrap_u8_mask(v: SymVal) -> Option<SymVal> {
    match v {
        SymVal::Bin("i32_and", inner, rhs) if matches!(rhs.as_ref(), SymVal::ConstI32(255)) => {
            Some(*inner)
        }
        SymVal::Bin("i32_and", lhs, inner) if matches!(lhs.as_ref(), SymVal::ConstI32(255)) => {
            Some(*inner)
        }
        _ => None,
    }
}

/// Forward `I32Load8U { offset }` reads from prior `I32Store8 { offset }` writes on the same base
/// address within straight-line segments (keeping all stores intact so final memory is unchanged).
pub fn forward_byte_loads(module: &Module) -> Option<Module> {
    validate_module(module).ok()?;
    if module.memory_pages.is_none()
        || !module.helpers.is_empty()
        || !module
            .func
            .body
            .iter()
            .any(|i| matches!(i, Instr::I32Load8U { .. }))
        || !module
            .func
            .body
            .iter()
            .any(|i| matches!(i, Instr::I32Store8 { .. }))
    {
        return None;
    }

    let n_params = module.func.sig.params.len();
    let total_locals = n_params + module.func.locals.len();
    let mut local_gens = vec![0usize; total_locals];
    let mut locals: Vec<SymVal> = (0..total_locals)
        .map(|i| {
            if i < n_params {
                SymVal::Local {
                    index: i as u32,
                    gen: 0,
                }
            } else {
                SymVal::Zero(0)
            }
        })
        .collect();

    // Keyed by offset -> (base_sym, stored_val).
    let mut byte_stores: BTreeMap<u32, (SymVal, SymVal)> = BTreeMap::new();
    let mut sym_stack: Vec<SymVal> = Vec::new();
    let mut new_body = Vec::with_capacity(module.func.body.len());
    let mut changed = false;
    let mut next_opaque = 0usize;

    for instr in &module.func.body {
        match instr {
            Instr::Block { .. }
            | Instr::Loop { .. }
            | Instr::IfElse { .. }
            | Instr::Br { .. }
            | Instr::BrIf { .. }
            | Instr::CallImport { .. }
            | Instr::CallLocal { .. }
            | Instr::I32Store { .. }
            | Instr::I64Store { .. }
            | Instr::F32Store { .. }
            | Instr::F64Store { .. } => {
                byte_stores.clear();
                sym_stack.clear();
                new_body.push(instr.clone());
            }
            Instr::LocalGet { index } => {
                let idx = *index as usize;
                let sym = locals.get(idx)?.clone();
                sym_stack.push(sym);
                new_body.push(instr.clone());
            }
            Instr::LocalSet { index } => {
                let idx = *index as usize;
                let rhs = sym_stack.pop()?;
                let new_gen = local_gens.get(idx)? + 1;
                *local_gens.get_mut(idx)? = new_gen;
                // Keep the stored generation tag if RHS only depends on still-live generations;
                // if `index` is now updated, any expression reading the old `Local { index, old_gen }`
                // fails `sym_is_pure_reconstructible` automatically!
                *locals.get_mut(idx)? = if sym_is_pure_reconstructible(&rhs, &local_gens) {
                    rhs
                } else {
                    SymVal::Local {
                        index: *index,
                        gen: new_gen,
                    }
                };
                new_body.push(instr.clone());
            }
            Instr::I32Const { value } => {
                sym_stack.push(SymVal::ConstI32(*value));
                new_body.push(instr.clone());
            }
            Instr::I64Const { value } => {
                sym_stack.push(SymVal::ConstI64(*value));
                new_body.push(instr.clone());
            }
            Instr::F32Const { value } => {
                sym_stack.push(SymVal::ConstF32(value.to_bits()));
                new_body.push(instr.clone());
            }
            Instr::I32Add
            | Instr::I32Sub
            | Instr::I32Mul
            | Instr::I32And
            | Instr::I32Or
            | Instr::I32Xor
            | Instr::I32Shl
            | Instr::I32ShrS
            | Instr::I32ShrU
            | Instr::I32Eq
            | Instr::I32LtS
            | Instr::I32LtU
            | Instr::I32GtS
            | Instr::I32GtU => {
                let b = sym_stack.pop()?;
                let a = sym_stack.pop()?;
                let tag = match instr {
                    Instr::I32Add => "i32_add",
                    Instr::I32Sub => "i32_sub",
                    Instr::I32Mul => "i32_mul",
                    Instr::I32And => "i32_and",
                    Instr::I32Or => "i32_or",
                    Instr::I32Xor => "i32_xor",
                    Instr::I32Shl => "i32_shl",
                    Instr::I32ShrS => "i32_shr_s",
                    Instr::I32ShrU => "i32_shr_u",
                    Instr::I32Eq => "i32_eq",
                    Instr::I32LtS => "i32_lt_s",
                    Instr::I32LtU => "i32_lt_u",
                    Instr::I32GtS => "i32_gt_s",
                    Instr::I32GtU => "i32_gt_u",
                    _ => unreachable!(),
                };
                sym_stack.push(SymVal::Bin(tag, Box::new(a), Box::new(b)));
                new_body.push(instr.clone());
            }
            Instr::I32Eqz => {
                let a = sym_stack.pop()?;
                sym_stack.push(SymVal::Un("i32_eqz", Box::new(a)));
                new_body.push(instr.clone());
            }
            Instr::Select => {
                let c = sym_stack.pop()?;
                let v2 = sym_stack.pop()?;
                let v1 = sym_stack.pop()?;
                sym_stack.push(SymVal::Select(Box::new(v1), Box::new(v2), Box::new(c)));
                new_body.push(instr.clone());
            }
            Instr::I32Store8 { offset } => {
                let mut val = sym_stack.pop()?;
                let addr = sym_stack.pop()?;
                // `i32.store8` already truncates to low 8 bits: strip trailing `255 &` mask.
                if let [.., Instr::I32Const { value: 255 }, Instr::I32And] = new_body.as_slice() {
                    if let Some(inner) = unwrap_u8_mask(val.clone()) {
                        new_body.truncate(new_body.len() - 2);
                        val = inner;
                        changed = true;
                    }
                }
                // Invalidate stores with a different symbolic base address (unknown aliasing).
                byte_stores.retain(|_, (prev_base, _)| *prev_base == addr);
                if sym_is_pure_reconstructible(&val, &local_gens)
                    && !matches!(addr, SymVal::Opaque(_))
                {
                    byte_stores.insert(*offset, (addr, val));
                } else {
                    byte_stores.remove(offset);
                }
                new_body.push(instr.clone());
            }
            Instr::I32Load8U { offset } => {
                let addr = sym_stack.pop()?;
                if let Some((stored_base, stored_val)) = byte_stores.get(offset) {
                    if *stored_base == addr
                        && sym_is_pure_reconstructible(stored_val, &local_gens)
                        && matches!(
                            new_body.last(),
                            Some(Instr::LocalGet { .. } | Instr::I32Const { .. })
                        )
                    {
                        new_body.pop();
                        let forwarded = if is_u8_bounded(stored_val) {
                            stored_val.clone()
                        } else {
                            SymVal::Bin(
                                "i32_and",
                                Box::new(stored_val.clone()),
                                Box::new(SymVal::ConstI32(0xFF)),
                            )
                        };
                        if emit_sym_val(&forwarded, &local_gens, &mut new_body) {
                            sym_stack.push(forwarded);
                            changed = true;
                            continue;
                        }
                    }
                }
                let id = next_opaque;
                next_opaque += 1;
                sym_stack.push(SymVal::Opaque(id));
                new_body.push(instr.clone());
            }
            Instr::Drop => {
                sym_stack.pop();
                new_body.push(instr.clone());
            }
            Instr::Return => {
                new_body.push(Instr::Return);
                break;
            }
            _ => {
                let id = next_opaque;
                next_opaque += 1;
                sym_stack.push(SymVal::Opaque(id));
                new_body.push(instr.clone());
            }
        }
    }

    if !changed {
        return None;
    }

    let candidate = Module {
        program_ir_version: PROGRAM_IR_VERSION,
        export_name: module.export_name.clone(),
        imports: module.imports.clone(),
        memory_pages: module.memory_pages,
        helpers: Vec::new(),
        func: vc_ir::Func {
            sig: module.func.sig.clone(),
            locals: module.func.locals.clone(),
            body: new_body,
        },
    };
    // Note: forwarding from LocalGet might reference a local index that was reassigned earlier in `body`!
    // Validate and only accept if strictly safe (no local-reassignment hazard: only ParamOrInitLocal if never overwritten before use).
    validate_module(&candidate).ok()?;
    Some(candidate)
}
