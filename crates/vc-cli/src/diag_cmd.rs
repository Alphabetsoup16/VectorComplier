use anyhow::{Context, Result};
use serde::Serialize;
use std::collections::BTreeMap;
use std::path::{Path, PathBuf};
use vc_ir::{
    instr_tree_node_count, max_control_nesting_depth, Instr, Module, ValType, PROGRAM_IR_VERSION,
};
use vc_refine::Spec;

use crate::bench_cmd::{load_bench_manifest, load_check_cases, load_synthesize_spec};
use crate::{read_bounded, repair, GuestWallClockArgs};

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
            Instr::I32Eq => "i32_eq",
            Instr::I32Eqz => "i32_eqz",
            Instr::I32LtS => "i32_lt_s",
            Instr::I32LtU => "i32_lt_u",
            Instr::I32GtS => "i32_gt_s",
            Instr::I32GtU => "i32_gt_u",
            Instr::I64ExtendI32S => "i64_extend_i32_s",
            Instr::I32WrapI64 => "i32_wrap_i64",
            Instr::I64Add => "i64_add",
            Instr::I64Sub => "i64_sub",
            Instr::I64Mul => "i64_mul",
            Instr::I64And => "i64_and",
            Instr::I64Or => "i64_or",
            Instr::I64Xor => "i64_xor",
            Instr::I64Eq => "i64_eq",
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
            Instr::F32Gt => "f32_gt",
            Instr::F32Lt => "f32_lt",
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

pub(crate) struct AgentRepairCliArgs {
    pub(crate) input: PathBuf,
    pub(crate) spec: Option<PathBuf>,
    pub(crate) manifest: Option<PathBuf>,
    pub(crate) export: Option<String>,
    pub(crate) fuel: Option<u64>,
    pub(crate) max_steps: usize,
    pub(crate) synthesize: bool,
    pub(crate) synthesize_steps: usize,
    pub(crate) refiner_seed: u64,
    pub(crate) output: Option<PathBuf>,
    pub(crate) json: bool,
    pub(crate) guest_wall: GuestWallClockArgs,
}

pub(crate) fn run_agent_repair_cmd(args: AgentRepairCliArgs) -> Result<()> {
    let (default_export, default_fuel, cases) =
        load_check_cases(args.spec.as_deref(), args.manifest.as_deref())?;
    let export_name = args.export.as_deref().unwrap_or(&default_export);
    let fuel_budget = args.fuel.unwrap_or(default_fuel);
    let behavioral = if let Some(spec_path) = args.spec.as_deref() {
        load_synthesize_spec(spec_path)?
    } else if let Some(manifest_path) = args.manifest.as_deref() {
        let m = load_bench_manifest(manifest_path)?;
        Spec {
            cases: m
                .cases
                .into_iter()
                .map(|c| vc_refine::SpecCase {
                    args: c.args,
                    expect_i32: c.expect_i32,
                })
                .collect(),
        }
    } else {
        anyhow::bail!("agent-repair requires --spec or --manifest");
    };
    repair::run_agent_repair(
        &args.input,
        export_name,
        &cases,
        &behavioral,
        repair::AgentRepairOptions {
            max_steps: args.max_steps,
            synthesize: args.synthesize,
            synthesize_steps: args.synthesize_steps,
            refiner_seed: args.refiner_seed,
            fuel: fuel_budget,
            max_wall_ms: args.guest_wall.wall_ms,
            json: args.json,
            write_output: args.output,
        },
    )
}
