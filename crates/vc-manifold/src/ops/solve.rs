//! Deterministic requests share the bits compiler and the batch Wasmtime runner.
use super::{bits, run, OpError, OpOutcome};
use crate::schema::ToolDef;
use serde_json::{json, Value};

pub(crate) const HELP: &str = "Use signed i32 operands x y z w in input order. Send a postfix program like 'x y xor popcnt', a simple expression like 'x + y', or 'count the differing bits between x and y'. For a batch, send rows of equal width. Use spaces between tokens. See manifold bits --help for operators.";

pub(crate) fn tool() -> ToolDef {
    let row = json!({"type":"array","maxItems":4,"items":{"type":"integer","minimum":i32::MIN,"maximum":i32::MAX}});
    ToolDef {
        name:"manifold_solve",cli_subcommand:"solve",title:"Solve an integer expression or batch",
        description:concat!("Run one or more deterministic calculations in Wasmtime. Use input [x,y] or rows. ",
        "Write decimal literals and x y z w in postfix with and or xor not shl shr popcnt add sub mul. ",
        "Example: x y xor popcnt counts changed bits. Signed i32, wrapping, logical shr, shifts modulo 32."),
        input_schema:json!({"type":"object","additionalProperties":false,"required":["prompt"],"properties":{
            "prompt":{"type":"string","minLength":1,"maxLength":512},
            "input":{"oneOf":[row,{"type":"array","minItems":1,"maxItems":64,"items":row}]}
        }}),
        output_schema:json!({"type":"object","required":["result","program","backend","model_used","verified"],
            "properties":{"result":{"oneOf":[{"type":"integer"},{"type":"array","items":{"type":"integer"}}]},
            "program":{"type":"string"},"backend":{"const":"wasmtime"},"model_used":{"const":false},"verified":{"const":false}}}),
        annotations:bits::tool().annotations,
    }
}

// Match whole requests only. Never strip a qualifier or guess at operand order.
fn normalize(prompt: &str) -> String {
    let lower = prompt
        .trim()
        .trim_end_matches(['.', '?'])
        .to_ascii_lowercase();
    let words = lower.split_whitespace().collect::<Vec<_>>();
    match words.as_slice() {
        ["count", "the", "differing", "bits", "between", "x", "and", "y"]
        | ["hamming", "distance", "between", "x", "and", "y"] => "x y xor popcnt".into(),
        ["popcount(x)"] | ["count", "set", "bits", "in", "x"] => "x popcnt".into(),
        [a, op, b]
            if matches!(
                *op,
                "+" | "-" | "*" | "^" | "&" | "|" | "xor" | "and" | "or"
            ) && (b.parse::<i32>().is_ok() || matches!(*b, "x" | "y" | "z" | "w")) =>
        {
            let code = match *op {
                "+" => "add",
                "-" => "sub",
                "*" => "mul",
                "^" => "xor",
                "&" => "and",
                "|" => "or",
                other => other,
            };
            format!("{a} {b} {code}")
        }
        _ => words.join(" "),
    }
}

pub(super) fn execute(args: &Value) -> Result<OpOutcome, OpError> {
    let invalid = || {
        OpError::new(
            "Expected up to four signed i32 operands or 1–64 equal-width rows",
            HELP,
        )
    };
    let prompt = args["prompt"]
        .as_str()
        .filter(|s| !s.is_empty() && s.len() <= 512)
        .ok_or_else(|| OpError::new("Expected a prompt of 1–512 bytes", HELP))?;
    let program = normalize(prompt);
    let empty = json!([]);
    let input = args.get("input").unwrap_or(&empty);
    let values = input.as_array().ok_or_else(invalid)?;
    let batch = values.first().is_some_and(Value::is_array);
    let rows = if batch {
        values.as_slice()
    } else {
        std::slice::from_ref(input)
    };
    let arity = rows[0].as_array().ok_or_else(invalid)?.len();
    if rows.len() > 64
        || arity > 4
        || !rows.iter().all(|r| {
            r.as_array().is_some_and(|row| {
                row.len() == arity
                    && row
                        .iter()
                        .all(|v| v.as_i64().is_some_and(|n| i32::try_from(n).is_ok()))
            })
        })
    {
        return Err(invalid());
    }
    let ir = bits::compile(&program, arity).map_err(|e| OpError::new(e.message, HELP))?;
    let mut req = serde_json::Map::new();
    req.insert("ir".into(), ir);
    req.insert(
        "cases".into(),
        Value::Array(rows.iter().map(|r| json!({"args":r})).collect()),
    );
    let out = run::op_run(&req)?.structured;
    let missing = || OpError::new("Incomplete Wasm batch", HELP);
    let results = out["batch_results"]
        .as_array()
        .filter(|a| a.len() == rows.len())
        .ok_or_else(missing)?
        .iter()
        .map(|r| r["result_i32"].as_i64().ok_or_else(missing))
        .collect::<Result<Vec<_>, _>>()?;
    let result = if batch {
        json!(results)
    } else {
        json!(results[0])
    };
    Ok(OpOutcome {
        summary: result.to_string(),
        structured: json!({"result":result,"program":program,"backend":"wasmtime","model_used":false,"verified":false}),
    })
}
