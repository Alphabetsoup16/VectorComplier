use anyhow::{Context, Result};
use serde::Serialize;
use std::collections::BTreeMap;
use std::path::Path;
use vc_ir::{
    instr_tree_node_count, max_control_nesting_depth, validate_report, Instr, Module, ValType,
    PROGRAM_IR_VERSION,
};

use crate::read_bounded;

fn valtype_label(t: ValType) -> &'static str {
    match t {
        ValType::I32 => "i32",
        ValType::I64 => "i64",
        ValType::F32 => "f32",
        ValType::F64 => "f64",
    }
}

fn walk_op_histogram(instrs: &[Instr], counts: &mut BTreeMap<&'static str, usize>) {
    for instr in instrs {
        let tag = match instr {
            Instr::I32Const { .. } => "i32_const",
            Instr::I64Const { .. } => "i64_const",
            Instr::F32Const { .. } => "f32_const",
            Instr::F64Const { .. } => "f64_const",
            Instr::I32Add => "i32_add",
            Instr::I32Sub => "i32_sub",
            Instr::I32Mul => "i32_mul",
            Instr::I32And => "i32_and",
            Instr::I32Or => "i32_or",
            Instr::I32Xor => "i32_xor",
            Instr::I32Shl => "i32_shl",
            Instr::I32ShrS => "i32_shr_s",
            Instr::I32ShrU => "i32_shr_u",
            Instr::I32DivS => "i32_div_s",
            Instr::I32DivU => "i32_div_u",
            Instr::I32RemS => "i32_rem_s",
            Instr::I32RemU => "i32_rem_u",
            Instr::I32Eq => "i32_eq",
            Instr::I32Ne => "i32_ne",
            Instr::I32Eqz => "i32_eqz",
            Instr::I32LtS => "i32_lt_s",
            Instr::I32LtU => "i32_lt_u",
            Instr::I32GtS => "i32_gt_s",
            Instr::I32GtU => "i32_gt_u",
            Instr::I32LeS => "i32_le_s",
            Instr::I32LeU => "i32_le_u",
            Instr::I32GeS => "i32_ge_s",
            Instr::I32GeU => "i32_ge_u",
            Instr::I32Clz => "i32_clz",
            Instr::I32Ctz => "i32_ctz",
            Instr::I32Popcnt => "i32_popcnt",
            Instr::I32Rotl => "i32_rotl",
            Instr::I32Rotr => "i32_rotr",
            Instr::I64ExtendI32S => "i64_extend_i32_s",
            Instr::I64ExtendI32U => "i64_extend_i32_u",
            Instr::I32WrapI64 => "i32_wrap_i64",
            Instr::I64Add => "i64_add",
            Instr::I64Sub => "i64_sub",
            Instr::I64Mul => "i64_mul",
            Instr::I64DivS => "i64_div_s",
            Instr::I64DivU => "i64_div_u",
            Instr::I64RemS => "i64_rem_s",
            Instr::I64RemU => "i64_rem_u",
            Instr::I64And => "i64_and",
            Instr::I64Or => "i64_or",
            Instr::I64Xor => "i64_xor",
            Instr::I64Eq => "i64_eq",
            Instr::I64Ne => "i64_ne",
            Instr::I64LtS => "i64_lt_s",
            Instr::I64LtU => "i64_lt_u",
            Instr::I64GtS => "i64_gt_s",
            Instr::I64GtU => "i64_gt_u",
            Instr::I64Shl => "i64_shl",
            Instr::I64ShrS => "i64_shr_s",
            Instr::I64ShrU => "i64_shr_u",
            Instr::I32Load { .. } => "i32_load",
            Instr::I32Store { .. } => "i32_store",
            Instr::I32Load8U { .. } => "i32_load8_u",
            Instr::I32Store8 { .. } => "i32_store8",
            Instr::I64Load { .. } => "i64_load",
            Instr::I64Store { .. } => "i64_store",
            Instr::F32Load { .. } => "f32_load",
            Instr::F32Store { .. } => "f32_store",
            Instr::F64Load { .. } => "f64_load",
            Instr::F64Store { .. } => "f64_store",
            Instr::Select => "select",
            Instr::I32TruncF32S => "i32_trunc_f32_s",
            Instr::F32ConvertI32S => "f32_convert_i32_s",
            Instr::F32Add => "f32_add",
            Instr::F32Sub => "f32_sub",
            Instr::F32Mul => "f32_mul",
            Instr::F32Div => "f32_div",
            Instr::F32Neg => "f32_neg",
            Instr::F32Abs => "f32_abs",
            Instr::F32Sqrt => "f32_sqrt",
            Instr::F32Copysign => "f32_copysign",
            Instr::F32Eq => "f32_eq",
            Instr::F32Gt => "f32_gt",
            Instr::F32Lt => "f32_lt",
            Instr::F32Le => "f32_le",
            Instr::F32Ge => "f32_ge",
            Instr::I32ReinterpretF32 => "i32_reinterpret_f32",
            Instr::F32ReinterpretI32 => "f32_reinterpret_i32",
            Instr::F64Add => "f64_add",
            Instr::F64Sub => "f64_sub",
            Instr::F64Mul => "f64_mul",
            Instr::F64Div => "f64_div",
            Instr::F64Neg => "f64_neg",
            Instr::F64Abs => "f64_abs",
            Instr::F64Gt => "f64_gt",
            Instr::F64Lt => "f64_lt",
            Instr::Drop => "drop",
            Instr::LocalGet { .. } => "local_get",
            Instr::LocalSet { .. } => "local_set",
            Instr::Block { body, .. } => {
                walk_op_histogram(body, counts);
                "block"
            }
            Instr::Loop { body, .. } => {
                walk_op_histogram(body, counts);
                "loop"
            }
            Instr::Br { .. } => "br",
            Instr::BrIf { .. } => "br_if",
            Instr::IfElse {
                then_body,
                else_body,
                ..
            } => {
                walk_op_histogram(then_body, counts);
                walk_op_histogram(else_body, counts);
                "if_else"
            }
            Instr::CallImport { .. } => "call_import",
            Instr::CallLocal { .. } => "call_local",
            Instr::Return => "return",
        };
        *counts.entry(tag).or_insert(0) += 1;
    }
}

#[derive(Serialize)]
struct InspectJsonSummary {
    export_name: String,
    program_ir_version: u32,
    params: Vec<String>,
    results: Vec<String>,
    instruction_tree_nodes: usize,
    max_control_nesting_depth: usize,
    opcode_histogram: BTreeMap<String, usize>,
}

fn inspect_summary(module: &Module) -> InspectJsonSummary {
    let sig = &module.func.sig;
    let params: Vec<String> = sig
        .params
        .iter()
        .copied()
        .map(|t| valtype_label(t).to_string())
        .collect();
    let results: Vec<String> = sig
        .results
        .iter()
        .copied()
        .map(|t| valtype_label(t).to_string())
        .collect();
    let mut hist = BTreeMap::new();
    walk_op_histogram(&module.func.body, &mut hist);
    let opcode_histogram = hist.into_iter().map(|(k, v)| (k.to_string(), v)).collect();
    InspectJsonSummary {
        export_name: module.export_name.clone(),
        program_ir_version: module.program_ir_version,
        params,
        results,
        instruction_tree_nodes: instr_tree_node_count(&module.func.body),
        max_control_nesting_depth: max_control_nesting_depth(&module.func.body),
        opcode_histogram,
    }
}

pub(crate) fn run_program_ir_inspect(path: &Path, json: bool) -> Result<()> {
    let bytes = read_bounded(path)?;
    let module = Module::parse_json_slice(&bytes)
        .with_context(|| format!("parse Program IR {}", path.display()))?;
    vc_ir::validate_module(&module).context("validate_module failed")?;

    if json {
        let summary = inspect_summary(&module);
        println!(
            "{}",
            serde_json::to_string_pretty(&summary).context("serialize inspect JSON")?
        );
        tracing::info!(path = %path.display(), "inspect OK (json)");
        return Ok(());
    }

    let sig = &module.func.sig;
    let params: Vec<&str> = sig.params.iter().copied().map(valtype_label).collect();
    let results: Vec<&str> = sig.results.iter().copied().map(valtype_label).collect();
    let locals: Vec<&str> = module
        .func
        .locals
        .iter()
        .copied()
        .map(valtype_label)
        .collect();

    println!("=== Program IR inspect (human summary — not authoritative) ===");
    println!(
        "source_file: {}",
        path.canonicalize()
            .unwrap_or_else(|_| path.to_path_buf())
            .display()
    );
    println!("program_ir_version (file): {}", module.program_ir_version);
    println!("program_ir_version (crate): {PROGRAM_IR_VERSION}");
    println!("export_name: {}", module.export_name);
    println!("params: {}", params.join(", "));
    println!("results: {}", results.join(", "));
    println!(
        "declared_locals ({}): {}",
        locals.len(),
        if locals.is_empty() {
            "(none)".into()
        } else {
            locals.join(", ")
        }
    );
    println!(
        "instruction_tree_nodes: {}",
        instr_tree_node_count(&module.func.body)
    );
    println!(
        "max_control_nesting_depth: {}",
        max_control_nesting_depth(&module.func.body)
    );

    let mut hist = BTreeMap::new();
    walk_op_histogram(&module.func.body, &mut hist);
    println!("opcode_histogram:");
    for (k, v) in &hist {
        println!("  {k}: {v}");
    }
    println!("validate_module: OK");
    tracing::info!(path = %path.display(), "inspect OK");
    Ok(())
}

pub(crate) fn run_validate(path: &Path, bytes: &[u8], json: bool) -> Result<()> {
    let module = match Module::parse_json_slice(bytes) {
        Ok(m) => m,
        Err(e) => {
            if json {
                let report = serde_json::json!({
                    "ok": false,
                    "parse_ok": false,
                    "parse_error": e.to_string(),
                });
                println!("{}", serde_json::to_string_pretty(&report)?);
            } else {
                eprintln!("parse error: {e:#}");
            }
            std::process::exit(1);
        }
    };
    let report = validate_report(&module);
    if json {
        println!(
            "{}",
            serde_json::to_string_pretty(&report).context("serialize validate report")?
        );
    } else if report.ok {
        println!("validate: OK ({})", path.display());
    } else if let Some(diags) = &report.diagnostics {
        for d in diags {
            println!("{}: {}", d.code, d.message);
            println!("  expected: {}", d.expected);
            println!("  actual: {}", d.actual);
            println!("  repair: {} ({})", d.repair.id, d.repair.safety);
        }
    }
    if !report.ok {
        std::process::exit(1);
    }
    Ok(())
}
