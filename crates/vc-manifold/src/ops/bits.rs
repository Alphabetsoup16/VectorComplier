//! A bounded postfix front end. The ordinary Wasmtime runner owns execution.
use super::{run, OpError, OpOutcome};
use crate::schema::{ToolAnnotations, ToolDef};
use serde_json::{json, Value};

pub(crate) const GUIDE: &str = "Run a whole bit calculation in one call. Postfix, space-separated signed decimal i32 literals and operators: and or xor not shl shr (logical) popcnt add sub mul. Example: 13 7 xor 3 and popcnt. Put shift count after value. Signed i32 output, wrapping, shifts modulo 32.";

pub(crate) fn tool() -> ToolDef {
    ToolDef {
        name: "manifold_bits",
        cli_subcommand: "bits",
        title: "Run a bit calculation in Wasmtime",
        description: GUIDE,
        input_schema: json!({"type":"object","additionalProperties":false,"required":["program"],
            "properties":{"program":{"type":"string","minLength":1,"maxLength":512}}}),
        output_schema: json!({"type":"object","required":["result","backend","program"],
            "properties":{"result":{"type":"integer"},"backend":{"const":"wasmtime"},"program":{"type":"string"}}}),
        annotations: ToolAnnotations {
            read_only_hint: true,
            destructive_hint: false,
            idempotent_hint: true,
            open_world_hint: false,
        },
    }
}

pub(super) fn execute(args: &Value) -> Result<OpOutcome, OpError> {
    let program = args["program"]
        .as_str()
        .filter(|s| s.len() <= 512)
        .ok_or_else(|| OpError::new("Expected up to 512 bytes of postfix", GUIDE))?;
    let ir = compile(program, 0)?;
    let request = json!({"args":[],"ir":ir});
    let out = run::op_run(
        request
            .as_object()
            .ok_or_else(|| OpError::new("Invalid run request", GUIDE))?,
    )?;
    let result = out.structured["result_i32"]
        .as_i64()
        .ok_or_else(|| OpError::new("Missing i32 result", GUIDE))?;
    Ok(OpOutcome {
        summary: result.to_string(),
        structured: json!({"result":result,"program":program,"backend":"wasmtime"}),
    })
}

pub(super) fn compile(program: &str, arity: usize) -> Result<Value, OpError> {
    let mut used = 0usize;
    let mut body = Vec::new();
    let mut depth = 0usize;
    for (i, word) in program.split_whitespace().enumerate() {
        if i >= 64 {
            return Err(OpError::new("Maximum 64 tokens", GUIDE));
        }
        if let Some(index) = ["x", "y", "z", "w"]
            .iter()
            .take(arity)
            .position(|&var| var == word)
        {
            used |= 1 << index;
            body.push(json!({"op":"local_get","index":index}));
            depth += 1;
            continue;
        }
        if let Ok(n) = word.parse::<i32>() {
            body.push(json!({"op":"i32_const","value":n}));
            depth += 1;
            continue;
        }
        let (op, arity) = match word {
            "not" => {
                body.push(json!({"op":"i32_const","value":-1}));
                ("xor", 1)
            }
            "popcnt" => ("popcnt", 1),
            "shr" => ("shr_u", 2),
            "and" | "or" | "xor" | "shl" | "add" | "sub" | "mul" => (word, 2),
            _ => {
                return Err(OpError::new(
                    format!("Invalid token at position {}", i + 1),
                    GUIDE,
                ))
            }
        };
        depth = depth
            .checked_sub(arity)
            .ok_or_else(|| OpError::new(format!("Missing operand at position {}", i + 1), GUIDE))?
            + 1;
        body.push(json!({"op":format!("i32_{op}")}));
    }
    if depth != 1 {
        return Err(OpError::new("Expected one final stack value", GUIDE));
    }
    body.push(json!({"op":"return"}));
    if used != (1usize << arity) - 1 {
        return Err(OpError::new(
            "Unused input",
            "Reference every supplied operand in order x, y, z, w.",
        ));
    }
    Ok(json!({"program_ir_version":2,"export_name":"run","func":{
        "sig":{"params":vec!["i32";arity],"results":["i32"]},"locals":[],"body":body}}))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn bit_programs_use_wasm_semantics() -> Result<(), OpError> {
        for (program, expected) in [
            ("0 not popcnt", 32),
            ("-1 31 shr", 1),
            ("1 32 shl", 1),
            ("2147483647 1 add", i32::MIN),
            ("12 5 sub 3 mul", 21),
            ("13 7 xor 3 and popcnt", 1),
            ("0 7 or 3 shl", 56),
        ] {
            let out = execute(&json!({"program":program}))?;
            assert_eq!(out.structured["result"], expected, "{program}");
        }
        Ok(())
    }

    #[test]
    fn reject_invalid_programs() {
        for p in [
            "",
            "3 4",
            "1 shr",
            "not",
            "2 drop",
            "2147483648",
            "0 3 /",
            "7\0",
            "7;",
        ] {
            assert!(execute(&json!({"program":p})).is_err(), "{p}");
        }
        for p in ["1 ".to_owned() + &"not ".repeat(64), " ".repeat(512) + "1"] {
            assert!(execute(&json!({"program":p})).is_err());
        }
    }
}
