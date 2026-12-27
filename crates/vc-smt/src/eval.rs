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

/// Arithmetic traps, distinct from evaluator or host errors during replay.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum ArithmeticTrap {
    DivisionByZero,
    SignedOverflow,
}

impl std::fmt::Display for ArithmeticTrap {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(match self {
            Self::DivisionByZero => "division by zero",
            Self::SignedOverflow => "signed overflow",
        })
    }
}

impl std::error::Error for ArithmeticTrap {}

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
            | Instr::I32DivS
            | Instr::I32DivU
            | Instr::I32RemS
            | Instr::I32RemU
            | Instr::I32Eq
            | Instr::I32Ne
            | Instr::I32Eqz
            | Instr::I32LtS
            | Instr::I32LtU
            | Instr::I32GtS
            | Instr::I32GtU
            | Instr::I32LeS
            | Instr::I32LeU
            | Instr::I32GeS
            | Instr::I32GeU
            | Instr::I32Clz
            | Instr::I32Ctz
            | Instr::I32Popcnt
            | Instr::I32Rotl
            | Instr::I32Rotr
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
        Instr::I32DivS => "i32_div_s",
        Instr::I32DivU => "i32_div_u",
        Instr::I32RemS => "i32_rem_s",
        Instr::I32RemU => "i32_rem_u",
        Instr::I32Eq => "i32_eq",
        Instr::I32Ne => "i32_ne",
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
            Instr::I32DivS => {
                let b = stack
                    .pop()
                    .ok_or_else(|| anyhow!("stack underflow at i32_div_s rhs"))?;
                let a = stack
                    .pop()
                    .ok_or_else(|| anyhow!("stack underflow at i32_div_s lhs"))?;
                anyhow::ensure!(b != 0, ArithmeticTrap::DivisionByZero);
                anyhow::ensure!(!(a == i32::MIN && b == -1), ArithmeticTrap::SignedOverflow);
                stack.push(a.wrapping_div(b));
            }
            Instr::I32DivU => {
                let b = stack
                    .pop()
                    .ok_or_else(|| anyhow!("stack underflow at i32_div_u rhs"))?;
                let a = stack
                    .pop()
                    .ok_or_else(|| anyhow!("stack underflow at i32_div_u lhs"))?;
                anyhow::ensure!(b != 0, ArithmeticTrap::DivisionByZero);
                stack.push(((a as u32) / (b as u32)) as i32);
            }
            Instr::I32RemS => {
                let b = stack
                    .pop()
                    .ok_or_else(|| anyhow!("stack underflow at i32_rem_s rhs"))?;
                let a = stack
                    .pop()
                    .ok_or_else(|| anyhow!("stack underflow at i32_rem_s lhs"))?;
                anyhow::ensure!(b != 0, ArithmeticTrap::DivisionByZero);
                stack.push(a.wrapping_rem(b));
            }
            Instr::I32RemU => {
                let b = stack
                    .pop()
                    .ok_or_else(|| anyhow!("stack underflow at i32_rem_u rhs"))?;
                let a = stack
                    .pop()
                    .ok_or_else(|| anyhow!("stack underflow at i32_rem_u lhs"))?;
                anyhow::ensure!(b != 0, ArithmeticTrap::DivisionByZero);
                stack.push(((a as u32) % (b as u32)) as i32);
            }
            Instr::I32Eq => bin(stack, |a, b| i32::from(a == b))?,
            Instr::I32Ne => bin(stack, |a, b| i32::from(a != b))?,
            Instr::I32LtS => bin(stack, |a, b| i32::from(a < b))?,
            Instr::I32LtU => bin(stack, |a, b| i32::from((a as u32) < (b as u32)))?,
            Instr::I32GtS => bin(stack, |a, b| i32::from(a > b))?,
            Instr::I32GtU => bin(stack, |a, b| i32::from((a as u32) > (b as u32)))?,
            Instr::I32LeS => bin(stack, |a, b| i32::from(a <= b))?,
            Instr::I32LeU => bin(stack, |a, b| i32::from((a as u32) <= (b as u32)))?,
            Instr::I32GeS => bin(stack, |a, b| i32::from(a >= b))?,
            Instr::I32GeU => bin(stack, |a, b| i32::from((a as u32) >= (b as u32)))?,
            Instr::I32Rotl => bin(stack, |a, b| (a as u32).rotate_left((b as u32) & 31) as i32)?,
            Instr::I32Rotr => bin(stack, |a, b| {
                (a as u32).rotate_right((b as u32) & 31) as i32
            })?,
            Instr::I32Clz => {
                let a = stack
                    .pop()
                    .ok_or_else(|| anyhow!("stack underflow at i32_clz"))?;
                stack.push((a as u32).leading_zeros() as i32);
            }
            Instr::I32Ctz => {
                let a = stack
                    .pop()
                    .ok_or_else(|| anyhow!("stack underflow at i32_ctz"))?;
                stack.push((a as u32).trailing_zeros() as i32);
            }
            Instr::I32Popcnt => {
                let a = stack
                    .pop()
                    .ok_or_else(|| anyhow!("stack underflow at i32_popcnt"))?;
                stack.push((a as u32).count_ones() as i32);
            }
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

/// Scalar value supported by bounded concrete multi-type IR execution.
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum ConcreteVal {
    I32(i32),
    I64(i64),
    F32(f32),
    F64(f64),
}

impl ConcreteVal {
    pub fn bit_eq(self, other: Self) -> bool {
        match (self, other) {
            (Self::I32(a), Self::I32(b)) => a == b,
            (Self::I64(a), Self::I64(b)) => a == b,
            (Self::F32(a), Self::F32(b)) => {
                (a.is_nan() && b.is_nan()) || a.to_bits() == b.to_bits()
            }
            (Self::F64(a), Self::F64(b)) => {
                (a.is_nan() && b.is_nan()) || a.to_bits() == b.to_bits()
            }
            _ => false,
        }
    }

    fn zero(ty: ValType) -> Self {
        match ty {
            ValType::I32 => Self::I32(0),
            ValType::I64 => Self::I64(0),
            ValType::F32 => Self::F32(0.0),
            ValType::F64 => Self::F64(0.0),
        }
    }

    fn as_i32(self) -> Option<i32> {
        match self {
            Self::I32(v) => Some(v),
            _ => None,
        }
    }

    fn as_i64(self) -> Option<i64> {
        match self {
            Self::I64(v) => Some(v),
            _ => None,
        }
    }

    fn as_f32(self) -> Option<f32> {
        match self {
            Self::F32(v) => Some(v),
            _ => None,
        }
    }

    fn as_f64(self) -> Option<f64> {
        match self {
            Self::F64(v) => Some(v),
            _ => None,
        }
    }
}

enum ConcreteFlow {
    Normal,
    Branch(u32),
    Return,
}

fn eval_concrete_list(
    instrs: &[Instr],
    helpers: &[vc_ir::Func],
    locals: &mut [ConcreteVal],
    stack: &mut Vec<ConcreteVal>,
    mem: &mut [u8],
    fuel: &mut usize,
) -> Option<ConcreteFlow> {
    for instr in instrs {
        if *fuel == 0 {
            return None;
        }
        *fuel -= 1;

        match instr {
            Instr::I32Const { value } => stack.push(ConcreteVal::I32(*value)),
            Instr::I64Const { value } => stack.push(ConcreteVal::I64(*value)),
            Instr::F32Const { value } => stack.push(ConcreteVal::F32(*value)),
            Instr::F64Const { value } => stack.push(ConcreteVal::F64(*value)),
            Instr::LocalGet { index } => {
                stack.push(*locals.get(*index as usize)?);
            }
            Instr::LocalSet { index } => {
                let v = stack.pop()?;
                *locals.get_mut(*index as usize)? = v;
            }
            Instr::Drop => {
                stack.pop()?;
            }
            Instr::Select => {
                let cond = stack.pop()?.as_i32()?;
                let v2 = stack.pop()?;
                let v1 = stack.pop()?;
                stack.push(if cond != 0 { v1 } else { v2 });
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
            | Instr::I32DivS
            | Instr::I32DivU
            | Instr::I32RemS
            | Instr::I32RemU
            | Instr::I32Rotl
            | Instr::I32Rotr
            | Instr::I32Eq
            | Instr::I32Ne
            | Instr::I32LtS
            | Instr::I32LtU
            | Instr::I32GtS
            | Instr::I32GtU
            | Instr::I32LeS
            | Instr::I32LeU
            | Instr::I32GeS
            | Instr::I32GeU => {
                let b = stack.pop()?.as_i32()?;
                let a = stack.pop()?.as_i32()?;
                let r = match instr {
                    Instr::I32Add => a.wrapping_add(b),
                    Instr::I32Sub => a.wrapping_sub(b),
                    Instr::I32Mul => a.wrapping_mul(b),
                    Instr::I32And => a & b,
                    Instr::I32Or => a | b,
                    Instr::I32Xor => a ^ b,
                    Instr::I32Shl => a.wrapping_shl(b as u32),
                    Instr::I32ShrS => a.wrapping_shr(b as u32),
                    Instr::I32ShrU => ((a as u32).wrapping_shr(b as u32)) as i32,
                    Instr::I32DivS => {
                        if b == 0 || (a == i32::MIN && b == -1) {
                            return None;
                        }
                        a.wrapping_div(b)
                    }
                    Instr::I32DivU => {
                        if b == 0 {
                            return None;
                        }
                        ((a as u32) / (b as u32)) as i32
                    }
                    Instr::I32RemS => {
                        if b == 0 {
                            return None;
                        }
                        a.wrapping_rem(b)
                    }
                    Instr::I32RemU => {
                        if b == 0 {
                            return None;
                        }
                        ((a as u32) % (b as u32)) as i32
                    }
                    Instr::I32Rotl => (a as u32).rotate_left((b as u32) & 31) as i32,
                    Instr::I32Rotr => (a as u32).rotate_right((b as u32) & 31) as i32,
                    Instr::I32Eq => i32::from(a == b),
                    Instr::I32Ne => i32::from(a != b),
                    Instr::I32LtS => i32::from(a < b),
                    Instr::I32LtU => i32::from((a as u32) < (b as u32)),
                    Instr::I32GtS => i32::from(a > b),
                    Instr::I32GtU => i32::from((a as u32) > (b as u32)),
                    Instr::I32LeS => i32::from(a <= b),
                    Instr::I32LeU => i32::from((a as u32) <= (b as u32)),
                    Instr::I32GeS => i32::from(a >= b),
                    Instr::I32GeU => i32::from((a as u32) >= (b as u32)),
                    _ => unreachable!(),
                };
                stack.push(ConcreteVal::I32(r));
            }
            Instr::I32Eqz => {
                let a = stack.pop()?.as_i32()?;
                stack.push(ConcreteVal::I32(i32::from(a == 0)));
            }
            Instr::I32Clz => {
                let a = stack.pop()?.as_i32()?;
                stack.push(ConcreteVal::I32((a as u32).leading_zeros() as i32));
            }
            Instr::I32Ctz => {
                let a = stack.pop()?.as_i32()?;
                stack.push(ConcreteVal::I32((a as u32).trailing_zeros() as i32));
            }
            Instr::I32Popcnt => {
                let a = stack.pop()?.as_i32()?;
                stack.push(ConcreteVal::I32((a as u32).count_ones() as i32));
            }
            Instr::I64Add
            | Instr::I64Sub
            | Instr::I64Mul
            | Instr::I64DivS
            | Instr::I64DivU
            | Instr::I64RemS
            | Instr::I64RemU
            | Instr::I64And
            | Instr::I64Or
            | Instr::I64Xor
            | Instr::I64Shl
            | Instr::I64ShrS
            | Instr::I64ShrU => {
                let b = stack.pop()?.as_i64()?;
                let a = stack.pop()?.as_i64()?;
                let r = match instr {
                    Instr::I64Add => a.wrapping_add(b),
                    Instr::I64Sub => a.wrapping_sub(b),
                    Instr::I64Mul => a.wrapping_mul(b),
                    Instr::I64DivS => {
                        if b == 0 || (a == i64::MIN && b == -1) {
                            return None;
                        }
                        a.wrapping_div(b)
                    }
                    Instr::I64DivU => {
                        if b == 0 {
                            return None;
                        }
                        ((a as u64) / (b as u64)) as i64
                    }
                    Instr::I64RemS => {
                        if b == 0 {
                            return None;
                        }
                        a.wrapping_rem(b)
                    }
                    Instr::I64RemU => {
                        if b == 0 {
                            return None;
                        }
                        ((a as u64) % (b as u64)) as i64
                    }
                    Instr::I64And => a & b,
                    Instr::I64Or => a | b,
                    Instr::I64Xor => a ^ b,
                    Instr::I64Shl => a.wrapping_shl(b as u32),
                    Instr::I64ShrS => a.wrapping_shr(b as u32),
                    Instr::I64ShrU => ((a as u64).wrapping_shr(b as u32)) as i64,
                    _ => unreachable!(),
                };
                stack.push(ConcreteVal::I64(r));
            }
            Instr::I64Eq
            | Instr::I64Ne
            | Instr::I64LtS
            | Instr::I64LtU
            | Instr::I64GtS
            | Instr::I64GtU => {
                let b = stack.pop()?.as_i64()?;
                let a = stack.pop()?.as_i64()?;
                let r = match instr {
                    Instr::I64Eq => i32::from(a == b),
                    Instr::I64Ne => i32::from(a != b),
                    Instr::I64LtS => i32::from(a < b),
                    Instr::I64LtU => i32::from((a as u64) < (b as u64)),
                    Instr::I64GtS => i32::from(a > b),
                    Instr::I64GtU => i32::from((a as u64) > (b as u64)),
                    _ => unreachable!(),
                };
                stack.push(ConcreteVal::I32(r));
            }
            Instr::I64ExtendI32S => {
                let a = stack.pop()?.as_i32()?;
                stack.push(ConcreteVal::I64(i64::from(a)));
            }
            Instr::I64ExtendI32U => {
                let a = stack.pop()?.as_i32()?;
                stack.push(ConcreteVal::I64(i64::from(a as u32)));
            }
            Instr::I32WrapI64 => {
                let a = stack.pop()?.as_i64()?;
                stack.push(ConcreteVal::I32(a as i32));
            }
            Instr::F32Add | Instr::F32Sub | Instr::F32Mul | Instr::F32Div => {
                let b = stack.pop()?.as_f32()?;
                let a = stack.pop()?.as_f32()?;
                let r = match instr {
                    Instr::F32Add => a + b,
                    Instr::F32Sub => a - b,
                    Instr::F32Mul => a * b,
                    Instr::F32Div => a / b,
                    _ => unreachable!(),
                };
                stack.push(ConcreteVal::F32(r));
            }
            Instr::F32Neg => {
                let a = stack.pop()?.as_f32()?;
                stack.push(ConcreteVal::F32(-a));
            }
            Instr::F32Abs => {
                let a = stack.pop()?.as_f32()?;
                stack.push(ConcreteVal::F32(a.abs()));
            }
            Instr::F32Sqrt => {
                let a = stack.pop()?.as_f32()?;
                stack.push(ConcreteVal::F32(a.sqrt()));
            }
            Instr::F32Gt | Instr::F32Lt | Instr::F32Le | Instr::F32Ge => {
                let b = stack.pop()?.as_f32()?;
                let a = stack.pop()?.as_f32()?;
                let r = match instr {
                    Instr::F32Gt => i32::from(a > b),
                    Instr::F32Lt => i32::from(a < b),
                    Instr::F32Le => i32::from(a <= b),
                    Instr::F32Ge => i32::from(a >= b),
                    _ => unreachable!(),
                };
                stack.push(ConcreteVal::I32(r));
            }
            Instr::F32ConvertI32S => {
                let a = stack.pop()?.as_i32()?;
                stack.push(ConcreteVal::F32(a as f32));
            }
            Instr::F32Copysign => {
                let b = stack.pop()?.as_f32()?;
                let a = stack.pop()?.as_f32()?;
                stack.push(ConcreteVal::F32(a.copysign(b)));
            }
            #[allow(clippy::float_cmp)]
            Instr::F32Eq => {
                let b = stack.pop()?.as_f32()?;
                let a = stack.pop()?.as_f32()?;
                stack.push(ConcreteVal::I32(i32::from(a == b)));
            }
            Instr::I32ReinterpretF32 => {
                let a = stack.pop()?.as_f32()?;
                stack.push(ConcreteVal::I32(a.to_bits() as i32));
            }
            Instr::F32ReinterpretI32 => {
                let a = stack.pop()?.as_i32()?;
                stack.push(ConcreteVal::F32(f32::from_bits(a as u32)));
            }
            Instr::I32TruncF32S => {
                let a = stack.pop()?.as_f32()?;
                if a.is_nan() || a >= 2_147_483_648.0 || a < -2_147_483_648.0 {
                    return None;
                }
                stack.push(ConcreteVal::I32(a as i32));
            }
            Instr::F64Add | Instr::F64Sub | Instr::F64Mul | Instr::F64Div => {
                let b = stack.pop()?.as_f64()?;
                let a = stack.pop()?.as_f64()?;
                let r = match instr {
                    Instr::F64Add => a + b,
                    Instr::F64Sub => a - b,
                    Instr::F64Mul => a * b,
                    Instr::F64Div => a / b,
                    _ => unreachable!(),
                };
                stack.push(ConcreteVal::F64(r));
            }
            Instr::F64Neg => {
                let a = stack.pop()?.as_f64()?;
                stack.push(ConcreteVal::F64(-a));
            }
            Instr::F64Abs => {
                let a = stack.pop()?.as_f64()?;
                stack.push(ConcreteVal::F64(a.abs()));
            }
            Instr::F64Gt | Instr::F64Lt => {
                let b = stack.pop()?.as_f64()?;
                let a = stack.pop()?.as_f64()?;
                let r = if matches!(instr, Instr::F64Gt) {
                    i32::from(a > b)
                } else {
                    i32::from(a < b)
                };
                stack.push(ConcreteVal::I32(r));
            }
            Instr::I32Load8U { offset } => {
                let base = u32::try_from(stack.pop()?.as_i32()?).ok()? as usize;
                let ea = base.checked_add(*offset as usize)?;
                let b = *mem.get(ea)?;
                stack.push(ConcreteVal::I32(i32::from(b)));
            }
            Instr::I32Store8 { offset } => {
                let val = stack.pop()?.as_i32()?;
                let base = u32::try_from(stack.pop()?.as_i32()?).ok()? as usize;
                let ea = base.checked_add(*offset as usize)?;
                *mem.get_mut(ea)? = (val & 0xff) as u8;
            }
            Instr::I32Load { offset } => {
                let base = u32::try_from(stack.pop()?.as_i32()?).ok()? as usize;
                let ea = base.checked_add(*offset as usize)?;
                let bytes: [u8; 4] = mem.get(ea..ea + 4)?.try_into().ok()?;
                stack.push(ConcreteVal::I32(i32::from_le_bytes(bytes)));
            }
            Instr::I32Store { offset } => {
                let val = stack.pop()?.as_i32()?;
                let base = u32::try_from(stack.pop()?.as_i32()?).ok()? as usize;
                let ea = base.checked_add(*offset as usize)?;
                mem.get_mut(ea..ea + 4)?.copy_from_slice(&val.to_le_bytes());
            }
            Instr::F32Load { offset } => {
                let base = u32::try_from(stack.pop()?.as_i32()?).ok()? as usize;
                let ea = base.checked_add(*offset as usize)?;
                let bytes: [u8; 4] = mem.get(ea..ea + 4)?.try_into().ok()?;
                stack.push(ConcreteVal::F32(f32::from_le_bytes(bytes)));
            }
            Instr::F32Store { offset } => {
                let val = stack.pop()?.as_f32()?;
                let base = u32::try_from(stack.pop()?.as_i32()?).ok()? as usize;
                let ea = base.checked_add(*offset as usize)?;
                mem.get_mut(ea..ea + 4)?.copy_from_slice(&val.to_le_bytes());
            }
            Instr::I64Load { offset } => {
                let base = u32::try_from(stack.pop()?.as_i32()?).ok()? as usize;
                let ea = base.checked_add(*offset as usize)?;
                let bytes: [u8; 8] = mem.get(ea..ea + 8)?.try_into().ok()?;
                stack.push(ConcreteVal::I64(i64::from_le_bytes(bytes)));
            }
            Instr::I64Store { offset } => {
                let val = stack.pop()?.as_i64()?;
                let base = u32::try_from(stack.pop()?.as_i32()?).ok()? as usize;
                let ea = base.checked_add(*offset as usize)?;
                mem.get_mut(ea..ea + 8)?.copy_from_slice(&val.to_le_bytes());
            }
            Instr::F64Load { offset } => {
                let base = u32::try_from(stack.pop()?.as_i32()?).ok()? as usize;
                let ea = base.checked_add(*offset as usize)?;
                let bytes: [u8; 8] = mem.get(ea..ea + 8)?.try_into().ok()?;
                stack.push(ConcreteVal::F64(f64::from_le_bytes(bytes)));
            }
            Instr::F64Store { offset } => {
                let val = stack.pop()?.as_f64()?;
                let base = u32::try_from(stack.pop()?.as_i32()?).ok()? as usize;
                let ea = base.checked_add(*offset as usize)?;
                mem.get_mut(ea..ea + 8)?.copy_from_slice(&val.to_le_bytes());
            }
            Instr::Block { result, body } => {
                let base_len = stack.len();
                match eval_concrete_list(body, helpers, locals, stack, mem, fuel)? {
                    ConcreteFlow::Normal => {}
                    ConcreteFlow::Branch(0) => {
                        let arity = usize::from(result.is_some());
                        if stack.len() > base_len + arity {
                            stack.drain(base_len..stack.len() - arity);
                        }
                    }
                    ConcreteFlow::Branch(d) => return Some(ConcreteFlow::Branch(d - 1)),
                    ConcreteFlow::Return => return Some(ConcreteFlow::Return),
                }
            }
            Instr::Loop { body, .. } => loop {
                match eval_concrete_list(body, helpers, locals, stack, mem, fuel)? {
                    ConcreteFlow::Normal => break,
                    ConcreteFlow::Branch(0) => {}
                    ConcreteFlow::Branch(d) => return Some(ConcreteFlow::Branch(d - 1)),
                    ConcreteFlow::Return => return Some(ConcreteFlow::Return),
                }
            },
            Instr::IfElse {
                result,
                then_body,
                else_body,
            } => {
                let cond = stack.pop()?.as_i32()?;
                let base_len = stack.len();
                let branch = if cond != 0 { then_body } else { else_body };
                match eval_concrete_list(branch, helpers, locals, stack, mem, fuel)? {
                    ConcreteFlow::Normal => {}
                    ConcreteFlow::Branch(0) => {
                        let arity = usize::from(result.is_some());
                        if stack.len() > base_len + arity {
                            stack.drain(base_len..stack.len() - arity);
                        }
                    }
                    ConcreteFlow::Branch(d) => return Some(ConcreteFlow::Branch(d - 1)),
                    ConcreteFlow::Return => return Some(ConcreteFlow::Return),
                }
            }
            Instr::Br { depth } => return Some(ConcreteFlow::Branch(*depth)),
            Instr::BrIf { depth } => {
                let cond = stack.pop()?.as_i32()?;
                if cond != 0 {
                    return Some(ConcreteFlow::Branch(*depth));
                }
            }
            Instr::Return => return Some(ConcreteFlow::Return),
            Instr::CallLocal { index } => {
                let h = helpers.get(*index as usize)?;
                let np = h.sig.params.len();
                if stack.len() < np || h.sig.results.len() != 1 {
                    return None;
                }
                let start = stack.len() - np;
                let mut h_locals: Vec<ConcreteVal> = stack.drain(start..).collect();
                for &lt in &h.locals {
                    h_locals.push(ConcreteVal::zero(lt));
                }
                let mut h_stack = Vec::with_capacity(16);
                let _ = eval_concrete_list(
                    &h.body,
                    &helpers[..*index as usize],
                    &mut h_locals,
                    &mut h_stack,
                    mem,
                    fuel,
                )?;
                if h_stack.len() != 1 {
                    return None;
                }
                stack.push(h_stack[0]);
            }
            Instr::CallImport { .. } => return None,
        }
    }
    Some(ConcreteFlow::Normal)
}

/// Fuel-capped concrete multi-type + linear-memory evaluator for fast Z3 refutation pre-checks.
pub fn eval_concrete_module(
    module: &Module,
    args: &[ConcreteVal],
    init_mem: &[u8],
) -> Option<(ConcreteVal, Vec<u8>)> {
    if !module.imports.is_empty()
        || args.len() != module.func.sig.params.len()
        || module.func.sig.results.len() != 1
    {
        return None;
    }
    let mut locals: Vec<ConcreteVal> = args.to_vec();
    for &lt in &module.func.locals {
        locals.push(ConcreteVal::zero(lt));
    }
    let mut mem = if let Some(pages) = module.memory_pages {
        let len = (pages.min(1) as usize) * 65_536;
        let mut buf = vec![0u8; len.max(init_mem.len())];
        let n = init_mem.len().min(buf.len());
        buf[..n].copy_from_slice(&init_mem[..n]);
        buf
    } else {
        Vec::new()
    };
    let mut stack = Vec::with_capacity(16);
    let mut fuel = 32_768usize;
    let _ = eval_concrete_list(
        &module.func.body,
        &module.helpers,
        &mut locals,
        &mut stack,
        &mut mem,
        &mut fuel,
    )?;
    if stack.len() != 1 {
        return None;
    }
    let ret = stack[0];
    let prefix = mem.get(..init_mem.len()).unwrap_or(&mem).to_vec();
    Some((ret, prefix))
}

#[cfg(test)]
mod tests {
    use super::*;
    use vc_ir::eval_tokens_i32_fast;
    use vc_ir::tokens::{decode_tokens, StackMaskState, MAX_TOKEN_PARAMS};

    #[test]
    fn fast_token_evaluator_matches_compiled_i32_ir_across_random_programs() {
        let mut seed: u64 = 0x9E37_79B9_7F4A_7C15;
        let mut next_u64 = || {
            seed = seed.wrapping_add(0x9E37_79B9_7F4A_7C15);
            let mut z = seed;
            z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
            z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
            z ^ (z >> 31)
        };
        let edge_vals = [0i32, 1, -1, 2, -2, 31, 32, 42, -100, i32::MIN, i32::MAX];

        for trial in 0..400 {
            let np = trial % (MAX_TOKEN_PARAMS + 1);
            let max_len = 2 + (trial % 20);
            let mut st = StackMaskState::new(np, max_len).expect("init mask");
            let mut toks = Vec::new();
            while !st.is_finished() {
                let mask = st.valid_mask();
                let choices: Vec<usize> = mask
                    .iter()
                    .enumerate()
                    .filter_map(|(i, ok)| ok.then_some(i))
                    .collect();
                let pick = choices[(next_u64() as usize) % choices.len()];
                toks.push(pick);
                st.step(pick).expect("step");
            }
            let module = decode_tokens(&toks, np, "run").expect("decode");
            let compiled = CompiledI32Ir::new(&module).expect("compile");
            let mut args = vec![0i32; np];
            for _ in 0..5 {
                for a in &mut args {
                    *a = edge_vals[(next_u64() as usize) % edge_vals.len()];
                }
                let want = compiled.eval(&args).expect("compiled eval");
                let got = eval_tokens_i32_fast(&toks, np, &args).expect("fast eval");
                assert_eq!(got, want, "mismatch on trial {trial} args={args:?}");
            }
        }
    }
}
