//! Lower Program IR v2 modules into valid WebAssembly Component Model binaries.

use std::collections::BTreeMap;

use vc_ir::{Module as IrModule, ValType};
use wasm_encoder::{
    CanonicalOption, ComponentBuilder, ComponentExportKind, ComponentValType, ExportKind,
    PrimitiveValType,
};
use wasmparser::{Validator, WasmFeatures};

use crate::lower::{lower_module_with_cabi_realloc, LowerError};

fn map_primitive_val(ty: ValType) -> PrimitiveValType {
    match ty {
        ValType::I32 => PrimitiveValType::S32,
        ValType::I64 => PrimitiveValType::S64,
        ValType::F32 => PrimitiveValType::F32,
        ValType::F64 => PrimitiveValType::F64,
    }
}

fn parse_component_slice_type(
    comp: &mut ComponentBuilder,
    raw: &str,
) -> Result<(ComponentValType, bool), LowerError> {
    let trimmed = raw.trim();
    if trimmed == "string" {
        return Ok((ComponentValType::Primitive(PrimitiveValType::String), true));
    }
    if let Some(inner) = trimmed
        .strip_prefix("list<")
        .and_then(|s| s.strip_suffix('>'))
    {
        let elem = match inner.trim() {
            "u8" => PrimitiveValType::U8,
            "s8" => PrimitiveValType::S8,
            "u16" => PrimitiveValType::U16,
            "s16" => PrimitiveValType::S16,
            "u32" => PrimitiveValType::U32,
            "s32" | "i32" => PrimitiveValType::S32,
            "u64" => PrimitiveValType::U64,
            "s64" | "i64" => PrimitiveValType::S64,
            "f32" => PrimitiveValType::F32,
            "f64" => PrimitiveValType::F64,
            other => {
                return Err(LowerError::Component(format!(
                    "unsupported list element type `{other}`"
                )));
            }
        };
        let (ty_idx, enc) = comp.ty(None);
        enc.defined_type().list(ComponentValType::Primitive(elem));
        return Ok((ComponentValType::Type(ty_idx), false));
    }
    Err(LowerError::Component(format!(
        "unsupported slice WIT type `{trimmed}` (use `list<u8>`, `list<s32>`, `list<s64>`, `list<f32>`, or `string`)"
    )))
}

/// Lower a validated Program IR v2 module (without external host imports) into a
/// validated WebAssembly Component Model binary (`0x00 0x61 0x73 0x6d 0x0d 0x00 0x01 0x00`).
///
/// When `module.memory_pages.is_some()` or `slice_params` is non-empty, embeds a core
/// bump-allocating `cabi_realloc` + linear `memory` and lifts annotated `(ptr, len)`
/// core parameter pairs into native Canonical ABI `list<T>` or `string` parameters.
pub fn lower_component(
    module: &IrModule,
    slice_params: Option<&[(usize, &str)]>,
) -> Result<Vec<u8>, LowerError> {
    if !module.imports.is_empty() {
        return Err(LowerError::Component(
            "modules with host imports cannot be lowered directly to standalone components".into(),
        ));
    }

    let slice_map: BTreeMap<usize, &str> = slice_params
        .unwrap_or(&[])
        .iter()
        .map(|&(idx, ty)| (idx, ty))
        .collect();
    let params = &module.func.sig.params;
    for &idx in slice_map.keys() {
        if !params
            .get(idx..)
            .is_some_and(|tail| tail.starts_with(&[ValType::I32, ValType::I32]))
        {
            return Err(LowerError::Component(format!(
                "slice_params index {idx} must point to a `(i32, i32)` ptr/len parameter pair"
            )));
        }
    }

    let has_slices = !slice_map.is_empty();
    let core_bytes = lower_module_with_cabi_realloc(module, has_slices)?;

    let mut comp = ComponentBuilder::default();
    let core_mod_idx = comp.core_module_raw(Some("core"), &core_bytes);
    let core_inst_idx = comp.core_instantiate(Some("inst"), core_mod_idx, std::iter::empty());
    let core_fn_idx = comp.core_alias_export(
        Some(module.export_name.as_str()),
        core_inst_idx,
        module.export_name.as_str(),
        ExportKind::Func,
    );

    let mem_and_realloc = if has_slices {
        let mem_idx =
            comp.core_alias_export(Some("memory"), core_inst_idx, "memory", ExportKind::Memory);
        let realloc_idx = comp.core_alias_export(
            Some("cabi_realloc"),
            core_inst_idx,
            "cabi_realloc",
            ExportKind::Func,
        );
        Some((mem_idx, realloc_idx))
    } else {
        None
    };

    let mut owned_names: Vec<String> = Vec::with_capacity(params.len());
    let mut param_tys: Vec<ComponentValType> = Vec::with_capacity(params.len());
    let mut has_string = false;
    let mut i = 0usize;
    while i < params.len() {
        if let Some(&wit_ty) = slice_map.get(&i) {
            let (cv_ty, is_str) = parse_component_slice_type(&mut comp, wit_ty)?;
            has_string |= is_str;
            owned_names.push(format!("p{i}"));
            param_tys.push(cv_ty);
            i += 2;
        } else {
            owned_names.push(format!("p{i}"));
            param_tys.push(ComponentValType::Primitive(map_primitive_val(params[i])));
            i += 1;
        }
    }

    let res_ty = module
        .func
        .sig
        .results
        .first()
        .copied()
        .map(|t| ComponentValType::Primitive(map_primitive_val(t)));

    let (fn_ty_idx, enc) = comp.ty(Some(module.export_name.as_str()));
    let named_params: Vec<(&str, ComponentValType)> = owned_names
        .iter()
        .zip(param_tys)
        .map(|(n, t)| (n.as_str(), t))
        .collect();
    enc.function()
        .async_(false)
        .params(named_params)
        .result(res_ty);

    let mut options = Vec::new();
    if let Some((mem_idx, realloc_idx)) = mem_and_realloc {
        options.push(CanonicalOption::Memory(mem_idx));
        options.push(CanonicalOption::Realloc(realloc_idx));
        if has_string {
            options.push(CanonicalOption::UTF8);
        }
    }

    let lifted_idx = comp.lift_func(
        Some(module.export_name.as_str()),
        core_fn_idx,
        fn_ty_idx,
        options,
    );
    comp.export(
        module.export_name.as_str(),
        ComponentExportKind::Func,
        lifted_idx,
        None,
    );

    let bytes = comp.finish();
    let mut validator =
        Validator::new_with_features(WasmFeatures::default() | WasmFeatures::COMPONENT_MODEL);
    validator
        .validate_all(&bytes)
        .map_err(|e| LowerError::Component(format!("component validation failed: {e}")))?;
    Ok(bytes)
}

#[cfg(test)]
mod tests {
    use vc_ir::{Func, FuncSig, Instr, PROGRAM_IR_VERSION};
    use vc_verify::{
        CompileLimits, CompiledComponent, CompiledModule, ComponentArg, Limits, WasmPolicy,
        WasmScalar,
    };

    use super::*;

    fn sample_byte_slice_module() -> IrModule {
        IrModule {
            program_ir_version: PROGRAM_IR_VERSION,
            export_name: "byte-head".into(),
            imports: vec![],
            helpers: vec![],
            memory_pages: Some(1),
            func: Func {
                sig: FuncSig {
                    params: vec![ValType::I32, ValType::I32],
                    results: vec![ValType::I32],
                },
                locals: vec![],
                body: vec![
                    Instr::LocalGet { index: 0 },
                    Instr::I32Load8U { offset: 0 },
                    Instr::Return,
                ],
            },
        }
    }

    #[test]
    fn lowers_valid_scalar_list_and_string_components_with_cabi_realloc() {
        let scalar_mod = IrModule {
            program_ir_version: PROGRAM_IR_VERSION,
            export_name: "add-two".into(),
            imports: vec![],
            helpers: vec![],
            memory_pages: None,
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
        let scalar_comp = lower_component(&scalar_mod, None).expect("scalar component");
        assert_eq!(&scalar_comp[..8], b"\0asm\x0d\0\x01\0");

        let slice_mod = sample_byte_slice_module();
        let list_comp =
            lower_component(&slice_mod, Some(&[(0, "list<u8>")])).expect("list<u8> component");
        assert_eq!(&list_comp[..8], b"\0asm\x0d\0\x01\0");

        let str_comp =
            lower_component(&slice_mod, Some(&[(0, "string")])).expect("string component");
        assert_eq!(&str_comp[..8], b"\0asm\x0d\0\x01\0");

        let i64_comp =
            lower_component(&slice_mod, Some(&[(0, "list<s64>")])).expect("list<s64> component");
        assert_eq!(&i64_comp[..8], b"\0asm\x0d\0\x01\0");

        // Verify core `cabi_realloc` inside Wasmtime honors alignment & non-overlapping bump allocation.
        let core_bytes =
            lower_module_with_cabi_realloc(&slice_mod, true).expect("core with cabi_realloc");
        let compiled = CompiledModule::new_with_policy(
            &core_bytes,
            WasmPolicy {
                allow_imports: false,
                allow_memory: true,
                allow_tables: false,
            },
            CompileLimits::default(),
        )
        .expect("compile core");

        let mut init_mem = vec![0u8; 4096];
        let (p1, _f1, mem1) = compiled
            .invoke_scalar_with_memory_readback(
                "cabi_realloc",
                &[
                    WasmScalar::I32(0),
                    WasmScalar::I32(0),
                    WasmScalar::I32(4),
                    WasmScalar::I32(10),
                ],
                &init_mem,
                4096,
                Limits::default(),
                None,
            )
            .expect("alloc 1");
        assert_eq!(p1, WasmScalar::I32(4096));
        assert_eq!(&mem1[4092..4096], &4106u32.to_le_bytes());

        init_mem[4092..4096].copy_from_slice(&4106u32.to_le_bytes());
        let (p2, _f2, mem2) = compiled
            .invoke_scalar_with_memory_readback(
                "cabi_realloc",
                &[
                    WasmScalar::I32(0),
                    WasmScalar::I32(0),
                    WasmScalar::I32(8),
                    WasmScalar::I32(16),
                ],
                &init_mem,
                4096,
                Limits::default(),
                None,
            )
            .expect("alloc 2");
        let WasmScalar::I32(a2) = p2 else {
            panic!("expected i32 pointer");
        };
        assert_eq!(a2, 4112);
        assert_eq!(&mem2[4092..4096], &4128u32.to_le_bytes());

        // Live Canonical-ABI execution through wasmtime::component::Component!
        let comp_s = CompiledComponent::new(&scalar_comp).expect("compile scalar component");
        let (sc_res, _) = comp_s
            .invoke(
                "add-two",
                &[ComponentArg::S32(40), ComponentArg::S32(2)],
                Limits::default(),
            )
            .expect("invoke scalar component");
        assert_eq!(sc_res, WasmScalar::I32(42));

        let comp_u8 = CompiledComponent::new(&list_comp).expect("compile list<u8> component");
        let (u8_res, _) = comp_u8
            .invoke(
                "byte-head",
                &[ComponentArg::ListU8(vec![0xAB, 0x12, 0x34])],
                Limits::default(),
            )
            .expect("invoke list<u8> component");
        assert_eq!(u8_res, WasmScalar::I32(0xAB));

        let i64_head_mod = IrModule {
            program_ir_version: PROGRAM_IR_VERSION,
            export_name: "i64-head".into(),
            imports: vec![],
            helpers: vec![],
            memory_pages: Some(1),
            func: Func {
                sig: FuncSig {
                    params: vec![ValType::I32, ValType::I32],
                    results: vec![ValType::I64],
                },
                locals: vec![],
                body: vec![
                    Instr::LocalGet { index: 0 },
                    Instr::I64Load { offset: 0 },
                    Instr::Return,
                ],
            },
        };
        let i64_head_comp =
            lower_component(&i64_head_mod, Some(&[(0, "list<s64>")])).expect("i64 component");
        let comp_i64 = CompiledComponent::new(&i64_head_comp).expect("compile list<s64> component");
        let (i64_res, _) = comp_i64
            .invoke(
                "i64-head",
                &[ComponentArg::ListS64(vec![100_000_000_000, -7])],
                Limits::default(),
            )
            .expect("invoke list<s64> component");
        assert_eq!(i64_res, WasmScalar::I64(100_000_000_000));

        let comp_str = CompiledComponent::new(&str_comp).expect("compile string component");
        let (str_res, _) = comp_str
            .invoke(
                "byte-head",
                &[ComponentArg::String("Hello".into())],
                Limits::default(),
            )
            .expect("invoke string component");
        assert_eq!(str_res, WasmScalar::I32(i32::from(b'H')));
    }
}
