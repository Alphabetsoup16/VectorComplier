//! Pure-Rust exact `i32` interpreter for Program IR v2 modules.
//!
//! Matches WebAssembly `i32` semantics (two's-complement wrapping arithmetic and
//! `shift & 31` bitmasks) for sub-microsecond differential fuzzing and CEGIS
//! counterexample confirmation.

use anyhow::{anyhow, bail, ensure, Result};
use serde::{Deserialize, Serialize};
use vc_ir::{validate_module, Func, ImportDecl, Instr, Module, ValType};

/// Single step in an exact `i32` execution trace (used by `ExeDec` residual synthesis).
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq)]
pub struct TraceStep {
    pub pc: usize,
    pub op: String,
    pub stack_top: Option<i32>,
    pub stack_depth: usize,
}

/// First point where an actual trace diverges from a predicted stack-top expectation sequence.
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq)]
pub struct TraceDivergence {
    pub step_index: usize,
    pub pc: usize,
    pub op: String,
    pub expected_stack_top: Option<i32>,
    pub actual_stack_top: Option<i32>,
    pub actual_depth: usize,
    pub reason: String,
}

/// Compare an actual [`TraceStep`] execution trace against predicted per-step stack tops (`None` skips step).
pub fn diff_trace_against_predicted(
    actual: &[TraceStep],
    predicted_tops: &[Option<i32>],
) -> Option<TraceDivergence> {
    for (idx, &expected) in predicted_tops.iter().enumerate() {
        let Some(step) = actual.get(idx) else {
            return Some(TraceDivergence {
                step_index: idx,
                pc: actual.last().map_or(0, |s| s.pc + 1),
                op: "<eof>".to_string(),
                expected_stack_top: expected,
                actual_stack_top: None,
                actual_depth: 0,
                reason: "trace_ended_early".to_string(),
            });
        };
        if let Some(exp) = expected {
            if step.stack_top != Some(exp) {
                return Some(TraceDivergence {
                    step_index: idx,
                    pc: step.pc,
                    op: step.op.clone(),
                    expected_stack_top: Some(exp),
                    actual_stack_top: step.stack_top,
                    actual_depth: step.stack_depth,
                    reason: "stack_top_mismatch".to_string(),
                });
            }
        }
    }
    None
}

/// Optional callback invoked when [`CompiledI32Ir::eval_with_host`] executes `call_import`.
pub type HostEvalFn<'a> = &'a dyn Fn(&str, &str, &[i32]) -> Result<i32>;

/// Validated `i32` Program IR evaluator ready for high-throughput differential fuzzing.
#[derive(Clone, Debug)]
pub struct CompiledI32Ir<'a> {
    module: &'a Module,
    num_params: usize,
    total_locals: usize,
}

impl<'a> CompiledI32Ir<'a> {
    /// Validate `module` and verify it lies in the supported `i32` scalar subset.
    pub fn new(module: &'a Module) -> Result<Self> {
        validate_module(module)?;
        if !module.func.sig.params.iter().all(|t| *t == ValType::I32) {
            bail!("i32 evaluator only supports i32 parameters");
        }
        if module.func.sig.results != [ValType::I32] {
            bail!("i32 evaluator only supports a single i32 result");
        }
        if !module.func.locals.iter().all(|t| *t == ValType::I32) {
            bail!("i32 evaluator only supports i32 declared locals");
        }
        for imp in &module.imports {
            if !imp.sig.params.iter().all(|t| *t == ValType::I32)
                || imp.sig.results != [ValType::I32]
            {
                bail!("i32 evaluator only supports i32 import signatures");
            }
        }
        for h in &module.helpers {
            if !h.sig.params.iter().all(|t| *t == ValType::I32)
                || h.sig.results != [ValType::I32]
                || !h.locals.iter().all(|t| *t == ValType::I32)
            {
                bail!("i32 evaluator only supports i32 helpers");
            }
            check_supported_instrs(&h.body)?;
        }
        check_supported_instrs(&module.func.body)?;
        Ok(Self {
            module,
            num_params: module.func.sig.params.len(),
            total_locals: module.func.sig.params.len() + module.func.locals.len(),
        })
    }

    pub fn num_params(&self) -> usize {
        self.num_params
    }

    /// Evaluate the function on `args` using exact Wasm `i32` semantics.
    pub fn eval(&self, args: &[i32]) -> Result<i32> {
        self.eval_with_host(args, None)
    }

    /// Evaluate the function on `args`, resolving any `call_import` via `host`.
    pub fn eval_with_host(&self, args: &[i32], host: Option<HostEvalFn<'_>>) -> Result<i32> {
        let (out, _) = self.eval_inner(args, host, false)?;
        Ok(out)
    }

    /// Evaluate the function on `args` and return `(result, trace)` capturing every executed instruction.
    pub fn eval_trace(
        &self,
        args: &[i32],
        host: Option<HostEvalFn<'_>>,
    ) -> Result<(i32, Vec<TraceStep>)> {
        self.eval_inner(args, host, true)
    }

    fn eval_inner(
        &self,
        args: &[i32],
        host: Option<HostEvalFn<'_>>,
        record_trace: bool,
    ) -> Result<(i32, Vec<TraceStep>)> {
        ensure!(
            args.len() == self.num_params,
            "argument count mismatch: expected {}, got {}",
            self.num_params,
            args.len()
        );
        let mut locals = vec![0i32; self.total_locals];
        locals[..self.num_params].copy_from_slice(args);
        let mut stack: Vec<i32> = Vec::with_capacity(32);
        let mut trace = Vec::new();
        let mut pc = 0usize;
        eval_instrs(
            &self.module.func.body,
            EvalEnv {
                imports: &self.module.imports,
                helpers: &self.module.helpers,
                host,
            },
            &mut locals,
            &mut stack,
            record_trace.then_some(&mut trace),
            &mut pc,
        )?;
        ensure!(
            stack.len() == 1,
            "expected final stack depth 1, got {}",
            stack.len()
        );
        Ok((stack[0], trace))
    }
}

fn check_supported_instrs(instrs: &[Instr]) -> Result<()> {
    for instr in instrs {
        match instr {
            Instr::I32Const { .. }
            | Instr::I32Add
            | Instr::I32Sub
            | Instr::I32Mul
            | Instr::I32And
            | Instr::I32Or
            | Instr::I32Xor
            | Instr::I32Shl
            | Instr::I32ShrS
            | Instr::I32ShrU
            | Instr::I32Eq
            | Instr::I32Eqz
            | Instr::I32LtS
            | Instr::I32LtU
            | Instr::I32GtS
            | Instr::I32GtU
            | Instr::Select
            | Instr::Drop
            | Instr::LocalGet { .. }
            | Instr::LocalSet { .. }
            | Instr::CallImport { .. }
            | Instr::CallLocal { .. }
            | Instr::Return => {}
            Instr::Block { body, .. } => check_supported_instrs(body)?,
            Instr::IfElse {
                then_body,
                else_body,
                ..
            } => {
                check_supported_instrs(then_body)?;
                check_supported_instrs(else_body)?;
            }
            other => bail!("unsupported non-i32 instruction in evaluator: {other:?}"),
        }
    }
    Ok(())
}

fn instr_op_name(instr: &Instr) -> &'static str {
    match instr {
        Instr::I32Const { .. } => "i32_const",
        Instr::LocalGet { .. } => "local_get",
        Instr::LocalSet { .. } => "local_set",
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
        Instr::I32Eqz => "i32_eqz",
        Instr::Select => "select",
        Instr::Drop => "drop",
        Instr::Block { .. } => "block",
        Instr::IfElse { .. } => "if_else",
        Instr::CallImport { .. } => "call_import",
        Instr::CallLocal { .. } => "call_local",
        Instr::Return => "return",
        _ => "other",
    }
}

#[derive(Clone, Copy)]
struct EvalEnv<'a> {
    imports: &'a [ImportDecl],
    helpers: &'a [Func],
    host: Option<HostEvalFn<'a>>,
}

fn eval_instrs(
    instrs: &[Instr],
    env: EvalEnv<'_>,
    locals: &mut [i32],
    stack: &mut Vec<i32>,
    mut trace: Option<&mut Vec<TraceStep>>,
    pc: &mut usize,
) -> Result<()> {
    for instr in instrs {
        let step_pc = *pc;
        *pc += 1;
        let op_name = instr_op_name(instr);
        match instr {
            Instr::I32Const { value } => stack.push(*value),
            Instr::LocalGet { index } => {
                let idx = *index as usize;
                let v = *locals
                    .get(idx)
                    .ok_or_else(|| anyhow!("local_get index {idx} out of bounds"))?;
                stack.push(v);
            }
            Instr::LocalSet { index } => {
                let idx = *index as usize;
                let v = stack
                    .pop()
                    .ok_or_else(|| anyhow!("stack underflow at local_set"))?;
                let slot = locals
                    .get_mut(idx)
                    .ok_or_else(|| anyhow!("local_set index {idx} out of bounds"))?;
                *slot = v;
            }
            Instr::I32Add => bin(stack, i32::wrapping_add)?,
            Instr::I32Sub => bin(stack, i32::wrapping_sub)?,
            Instr::I32Mul => bin(stack, i32::wrapping_mul)?,
            Instr::I32And => bin(stack, |a, b| a & b)?,
            Instr::I32Or => bin(stack, |a, b| a | b)?,
            Instr::I32Xor => bin(stack, |a, b| a ^ b)?,
            Instr::I32Shl => bin(stack, |a, b| a.wrapping_shl(b as u32))?,
            Instr::I32ShrS => bin(stack, |a, b| a.wrapping_shr(b as u32))?,
            Instr::I32ShrU => bin(stack, |a, b| (a as u32).wrapping_shr(b as u32) as i32)?,
            Instr::I32Eq => bin(stack, |a, b| i32::from(a == b))?,
            Instr::I32LtS => bin(stack, |a, b| i32::from(a < b))?,
            Instr::I32LtU => bin(stack, |a, b| i32::from((a as u32) < (b as u32)))?,
            Instr::I32GtS => bin(stack, |a, b| i32::from(a > b))?,
            Instr::I32GtU => bin(stack, |a, b| i32::from((a as u32) > (b as u32)))?,
            Instr::I32Eqz => {
                let a = stack
                    .pop()
                    .ok_or_else(|| anyhow!("stack underflow at i32_eqz"))?;
                stack.push(i32::from(a == 0));
            }
            Instr::Select => {
                let cond = stack
                    .pop()
                    .ok_or_else(|| anyhow!("stack underflow at select cond"))?;
                let v2 = stack
                    .pop()
                    .ok_or_else(|| anyhow!("stack underflow at select v2"))?;
                let v1 = stack
                    .pop()
                    .ok_or_else(|| anyhow!("stack underflow at select v1"))?;
                stack.push(if cond != 0 { v1 } else { v2 });
            }
            Instr::Drop => {
                stack
                    .pop()
                    .ok_or_else(|| anyhow!("stack underflow at drop"))?;
            }
            Instr::Block { body, .. } => {
                eval_instrs(body, env, locals, stack, trace.as_deref_mut(), pc)?;
            }
            Instr::IfElse {
                then_body,
                else_body,
                ..
            } => {
                let cond = stack
                    .pop()
                    .ok_or_else(|| anyhow!("stack underflow at if_else cond"))?;
                if cond != 0 {
                    eval_instrs(then_body, env, locals, stack, trace.as_deref_mut(), pc)?;
                } else {
                    eval_instrs(else_body, env, locals, stack, trace.as_deref_mut(), pc)?;
                }
            }
            Instr::CallImport { index } => {
                let imp = env
                    .imports
                    .get(*index as usize)
                    .ok_or_else(|| anyhow!("call_import index {index} out of bounds"))?;
                let mut call_args = Vec::with_capacity(imp.sig.params.len());
                for _ in 0..imp.sig.params.len() {
                    call_args.push(
                        stack
                            .pop()
                            .ok_or_else(|| anyhow!("stack underflow at call_import"))?,
                    );
                }
                call_args.reverse();
                let handler = env.host.ok_or_else(|| {
                    anyhow!(
                        "module calls import `{}::{}` but no host evaluator was supplied",
                        imp.module,
                        imp.name
                    )
                })?;
                let res = handler(&imp.module, &imp.name, &call_args)?;
                stack.push(res);
            }
            Instr::CallLocal { index } => {
                let h = env
                    .helpers
                    .get(*index as usize)
                    .ok_or_else(|| anyhow!("call_local index {index} out of bounds"))?;
                let np = h.sig.params.len();
                let mut h_locals = vec![0i32; np + h.locals.len()];
                for slot in (0..np).rev() {
                    h_locals[slot] = stack
                        .pop()
                        .ok_or_else(|| anyhow!("stack underflow at call_local"))?;
                }
                let mut h_stack = Vec::with_capacity(16);
                eval_instrs(
                    &h.body,
                    EvalEnv {
                        imports: env.imports,
                        helpers: &env.helpers[..*index as usize],
                        host: env.host,
                    },
                    &mut h_locals,
                    &mut h_stack,
                    trace.as_deref_mut(),
                    pc,
                )?;
                ensure!(
                    h_stack.len() == 1,
                    "expected call_local helper result stack depth 1"
                );
                stack.push(h_stack[0]);
            }
            Instr::Return => {
                if let Some(ref mut tr) = trace {
                    tr.push(TraceStep {
                        pc: step_pc,
                        op: op_name.to_string(),
                        stack_top: stack.last().copied(),
                        stack_depth: stack.len(),
                    });
                }
                break;
            }
            other => bail!("unsupported instruction in i32 eval: {other:?}"),
        }
        if let Some(ref mut tr) = trace {
            tr.push(TraceStep {
                pc: step_pc,
                op: op_name.to_string(),
                stack_top: stack.last().copied(),
                stack_depth: stack.len(),
            });
        }
    }
    Ok(())
}

fn bin(stack: &mut Vec<i32>, op: fn(i32, i32) -> i32) -> Result<()> {
    let b = stack
        .pop()
        .ok_or_else(|| anyhow!("stack underflow popping rhs"))?;
    let a = stack
        .pop()
        .ok_or_else(|| anyhow!("stack underflow popping lhs"))?;
    stack.push(op(a, b));
    Ok(())
}

/// Evaluate a validated `i32` [`Module`] once on `args`.
pub fn eval_i32_module(module: &Module, args: &[i32]) -> Result<i32> {
    CompiledI32Ir::new(module)?.eval(args)
}
