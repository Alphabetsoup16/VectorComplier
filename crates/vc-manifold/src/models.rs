//! Optional Python SDK bridge. Only local CLI commands may install or remove weights.
use crate::ops::{OpError, OpOutcome};
use crate::schema::{tool_catalog, ToolAnnotations, ToolDef};
use anyhow::{ensure, Context, Result};
use clap::{Subcommand, ValueEnum};
use serde_json::{json, Value};
use std::process::{Command, Stdio};

#[derive(Clone, Copy, ValueEnum)]
pub enum Pack {
    /// Apple silicon MLX 4-bit plus the v5 execution head.
    #[value(name = "exec-4b")]
    Exec4b,
    /// Qwen3-14B BF16 and three calibrated array heads (~30 GB, `PyTorch`).
    #[value(name = "exec-14b")]
    Exec14b,
    /// Small Rust synth checkpoints, no LLM required.
    Core,
}

#[derive(Subcommand)]
pub enum ModelAction {
    /// Install or restore the SDK-pinned revision. Downloads only missing or corrupt files.
    Pull {
        #[arg(value_enum)]
        model: Pack,
    },
    /// Show the local installation without network access.
    List {
        #[arg(default_value = "exec-4b",value_parser=["exec-4b","exec-14b"])]
        model: String,
    },
    /// Show the active revision and whether the shared worker is loaded.
    Status {
        #[arg(default_value = "exec-4b",value_parser=["exec-4b","exec-14b"])]
        model: String,
    },
    /// Check the exec-4b Hugging Face channel without changing the installation.
    Check,
    /// Install the compatible exec-4b head promoted on Hugging Face, then unload the old worker.
    Update,
    /// Stop the shared worker without deleting weights.
    Unload {
        #[arg(default_value = "exec-4b",value_parser=["exec-4b","exec-14b"])]
        model: String,
    },
    /// Delete only managed exec-4b weights, including previous revisions.
    Remove {
        #[arg(value_parser = ["exec-4b"])]
        model: String,
    },
}

impl ModelAction {
    pub fn name(&self) -> &'static str {
        match self {
            Self::Pull { model: Pack::Core } => "core",
            Self::Pull {
                model: Pack::Exec14b,
            } => "14b-pull",
            Self::Status { model } if model == "exec-14b" => "14b-status",
            Self::Unload { model } if model == "exec-14b" => "14b-unload",
            Self::Pull { .. } => "pull",
            Self::List { model } if model == "exec-14b" => "14b-status",
            Self::List { .. } => "list",
            Self::Status { .. } => "status",
            Self::Check => "check",
            Self::Update => "update",
            Self::Unload { .. } => "unload",
            Self::Remove { .. } => "remove",
        }
    }
}

pub fn doctor() -> Value {
    let neural = match call("status", &json!({})) {
        Ok(status) => json!({"sdk":status["sdk_version"],"mlx_available":status["mlx_available"],
            "installed":!status["installed"].is_null(),"loaded":status["loaded"]}),
        Err(e) => {
            json!({"sdk":null,"error":e.to_string(),"hint":"Install the matching vectorcompiler[mlx] SDK on Apple silicon or use solve."})
        }
    };
    let array = call("14b-status", &json!({})).unwrap_or_else(|e| json!({"error":e.to_string()}));
    let z3 = std::env::var_os("PATH")
        .is_some_and(|paths| std::env::split_paths(&paths).any(|p| p.join("z3").is_file()));
    json!({"version":env!("CARGO_PKG_VERSION"),"solve":true,"exec_4b":neural,"exec_14b":array,"z3_on_path":z3,
        "profiles":["--compact","--compact --attached","--compact --exec-4b","--compact --exec-14b","--bits-only"]})
}

pub fn catalog(profile: crate::cli::Profile) -> Vec<ToolDef> {
    if profile.bits_only {
        return vec![crate::ops::bits::tool()];
    }
    let mut tools = if profile.compact {
        let mut solve = crate::ops::solve::tool();
        if profile.attached {
            solve.description="Use manifold_solve for the attached rows. Send only prompt. Signed i32 wrapping, logical >>, shifts modulo 32. Write a formula like (x+y)*z. Operators + - * & | ^ ~ << >> popcount(x).";
            if let Some(props) = solve.input_schema["properties"].as_object_mut() {
                props.remove("input");
            }
        }
        vec![solve]
    } else {
        tool_catalog()
    };
    if profile.exec_4b {
        tools.push(ToolDef {
            name: "manifold_execute",
            cli_subcommand: "execute",
            title: "Predict and run a scalar Wasm function",
            description: "Use exec-4b for model prediction. Prefer manifold_solve for known operations if offered. For checked predictions use prompt 'x XOR y' or 'popcount(x)' and signed i32 input [x,y] or [x]. Omit cases for these exact prompts. Independent checks run automatically. Use a calculator for ordinary arithmetic. Other short exec-4b functions need independent cases for confidence. Never test your guessed answer. No arrays or downloads. On rejection switch methods. Examples are not proof.",
            input_schema: json!({
                "type":"object","additionalProperties":false,"required":["prompt","input"],
                "properties":{
                    "prompt":{"type":"string","minLength":1,"maxLength":512},
                    "cases":{"type":"array","maxItems":32,"items":{
                        "type":"object","additionalProperties":false,"required":["args","expect_i32"],
                        "properties":{"args":{"type":"array","minItems":1,"maxItems":4,
                            "items":{"type":"integer","minimum":i32::MIN,"maximum":i32::MAX}},
                            "expect_i32":{"type":"integer","minimum":i32::MIN,"maximum":i32::MAX}}
                    }},
                    "input":{"type":"array","minItems":1,"maxItems":4,
                        "items":{"type":"integer","minimum":i32::MIN,"maximum":i32::MAX}}
                }
            }),
            output_schema: json!({
                "type":"object","required":["result","ir","verified","head","model","backend"],
                "properties":{"result":{"type":"integer"},"ir":{"type":"object"},
                    "instruction_count":{"type":"integer"},"cases_passed":{"type":"integer"},"verified":{"const":false},"head":{"type":"object"},
                    "model":{"const":"exec-4b"},"backend":{"const":"mlx"}}
            }),
            annotations: ToolAnnotations {read_only_hint:true, destructive_hint:false, idempotent_hint:true, open_world_hint:false},
        });
    }
    if profile.exec_14b {
        let array = json!({"type":"array","maxItems":256,"items":{"type":"number"}});
        tools.push(ToolDef {
            name:"manifold_execute_array", cli_subcommand:"execute",
            title:"Predict and run an array computation",
            description:"Use exec-14b for short typed array tasks (i32, u8, f32). Supply one array, optional scalar s0, and distinct checks. On abstained=true there is no result. Do not guess or weaken checks. Outputs are predictions, not proofs. Offline.",
            input_schema:json!({"type":"object","additionalProperties":false,"required":["prompt","input"],
                "properties":{"prompt":{"type":"string","minLength":1,"maxLength":512},"input":array,"elem_type":{"type":"string","enum":["i32","u8","f32"]},"s0":{"type":"number"},
                "cases":{"type":"array","maxItems":32,"items":{"type":"object","additionalProperties":false,
                "required":["input","expect"],"properties":{"input":array,"s0":{"type":"number"},
                "expect":{"oneOf":[{"type":"number"},array]}}}}}}),
            output_schema:json!({"type":"object","required":["abstained","model","verified","policy"],
                "properties":{"abstained":{"type":"boolean"},"model":{"const":"exec-14b"},"verified":{"const":false},"policy":{"const":"cal_p95_jsd05"}}}),
            annotations:ToolAnnotations{read_only_hint:true,destructive_hint:false,idempotent_hint:true,open_world_hint:false},
        });
    }
    tools
}

pub fn call(action: &str, args: &Value) -> Result<Value> {
    let exe = std::env::current_exe()?;
    let python = std::env::var_os("MANIFOLD_PYTHON")
        .or_else(|| {
            let path = std::path::PathBuf::from(std::env::var_os("HOME")?).join(concat!(
                ".local/share/vectorcompiler/sdk/",
                env!("CARGO_PKG_VERSION"),
                "/bin/python"
            ));
            path.is_file().then(|| path.into_os_string())
        })
        .unwrap_or_else(|| "python3".into());
    let mut child = Command::new(python)
        .args([
            "-I",
            "-m",
            "vectorcompiler.exec4b",
            action,
            env!("CARGO_PKG_VERSION"),
        ])
        .env("MANIFOLD_BIN", &exe)
        .env("VECTORC_BIN", exe.with_file_name("vectorc"))
        .env("MANIFOLD_AUTO_DOWNLOAD", "0")
        .stdin(Stdio::piped())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .spawn()?;
    let sent = serde_json::to_writer(child.stdin.take().context("SDK stdin unavailable")?, args);
    let output = child.wait_with_output()?;
    let reason = String::from_utf8_lossy(&output.stderr);
    ensure!(
        !reason.contains("No module named 'vectorcompiler")
            && !reason.contains("No module named vectorcompiler"),
        "Set MANIFOLD_PYTHON to the Python with vectorcompiler[{}]=={} installed.",
        if action.starts_with("14b-") {
            "torch"
        } else {
            "mlx"
        },
        env!("CARGO_PKG_VERSION")
    );
    ensure!(output.status.success(), "{}", reason.trim());
    sent?;
    Ok(serde_json::from_slice(&output.stdout)?)
}

// Only explicit expressions have a trusted reference. Never infer one from prose.
fn reference(prompt: &str, input: &[Value]) -> Option<i32> {
    let int = |v: &Value| i32::try_from(v.as_i64()?).ok();
    match (prompt, input) {
        ("x XOR y", [x, y]) => Some(int(x)? ^ int(y)?),
        ("popcount(x)", [x]) => i32::try_from(int(x)?.count_ones()).ok(),
        _ => None,
    }
}

fn prepare(args: &mut Value) -> Result<Option<i32>, OpError> {
    let hint = "Use distinct examples with inputs different from the requested input.";
    let input = &args["input"];
    let Some(values) = input.as_array() else {
        return Err(OpError::new("Expected positional inputs", hint));
    };
    let prompt = args["prompt"].as_str().unwrap_or_default().trim();
    let expected = reference(prompt, values);
    if matches!(prompt, "x XOR y" | "popcount(x)") && expected.is_none() {
        return Err(OpError::new(
            "Wrong operand count",
            "Use [x,y] for XOR or [x] for popcount.",
        ));
    }
    let cases = args["cases"].as_array().map_or(&[][..], Vec::as_slice);
    for (i, case) in cases.iter().enumerate() {
        if &case["args"] == input || cases[..i].iter().any(|prev| prev["args"] == case["args"]) {
            return Err(OpError::new("Repeated test input", hint));
        }
    }
    if cases.is_empty() && expected.is_some() {
        let probes = if values.len() == 1 {
            vec![vec![0], vec![7], vec![-1], vec![i32::MIN]]
        } else {
            vec![vec![5, 3], vec![0, -1], vec![7, 7], vec![i32::MIN, 1]]
        };
        let checks: Vec<_> = probes
            .into_iter()
            .map(|v| json!(v))
            .filter(|v| v != input)
            .filter_map(|v| Some(json!({"args":v,"expect_i32":reference(prompt,v.as_array()?)?})))
            .collect();
        args["cases"] = json!(checks);
    }
    Ok(expected)
}

pub fn execute_array(args: &Value) -> Result<OpOutcome, OpError> {
    let hint="Use manifold models status exec-14b. Pass one array and independent checks. Do not weaken failed checks.";
    if args.to_string().len() > 60_000
        || !args.as_object().is_some_and(|obj| {
            obj.keys().all(|k| {
                matches!(
                    k.as_str(),
                    "input" | "prompt" | "cases" | "s0" | "elem_type"
                )
            })
        })
    {
        return Err(OpError::new("Invalid or oversized exec-14b request", hint));
    }
    let structured = call("14b-execute", args).map_err(|e| OpError::new(e.to_string(), hint))?;
    let summary = if structured["abstained"] == true {
        format!(
            "exec-14b abstained at {} ({}). No program was executed.",
            structured["decision"].as_str().unwrap_or("decode"),
            structured["reason"].as_str().unwrap_or("unknown")
        )
    } else {
        format!(
            "{} (exec-14b, {} examples passed, unverified)",
            structured["result"], structured["cases_passed"]
        )
    };
    Ok(OpOutcome {
        summary,
        structured,
    })
}

pub fn execute(args: &Value) -> Result<OpOutcome, OpError> {
    let hint = "Use manifold models --help for setup. Pass a prompt and 1–4 signed i32 arguments.";
    if !args["prompt"]
        .as_str()
        .is_some_and(|s| !s.trim().is_empty() && s.chars().count() <= 512)
        || !args["input"].as_array().is_some_and(|a| {
            (1..=4).contains(&a.len())
                && a.iter()
                    .all(|x| x.as_i64().is_some_and(|v| i32::try_from(v).is_ok()))
        })
    {
        return Err(OpError::new("Invalid exec-4b input", hint));
    }
    if args
        .get("cases")
        .is_some_and(|v| v.as_array().is_none_or(|a| a.len() > 32) || v.to_string().len() > 16_384)
    {
        return Err(OpError::new("Expected up to 32 small test cases", hint));
    }
    let mut request = args.clone();
    let expected = prepare(&mut request)?;
    let rejected = "Switch methods. Do not retry the same prediction or weaken checks.";
    let mut structured = call("execute", &request).map_err(|e| {
        let message = e.to_string();
        let advice = if message.contains("Rejected neural candidate") {
            rejected
        } else {
            hint
        };
        OpError::new(message, advice)
    })?;
    if expected.is_some_and(|v| structured["result"].as_i64() != Some(i64::from(v))) {
        return Err(OpError::new(
            "Rejected neural candidate. Result disagrees with operation",
            rejected,
        ));
    }
    if let Some(body) = structured["ir"]["func"]["body"].as_array() {
        structured["instruction_count"] = json!(body.len());
    }
    Ok(OpOutcome {
        summary: format!(
            "{} (exec-4b, MLX, {} examples passed, unverified)",
            structured["result"], structured["cases_passed"]
        ),
        structured,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn checked_expressions_skip_target_and_preserve_custom_examples() -> Result<(), OpError> {
        let mut xor = json!({"prompt":"x XOR y","input":[5,3]});
        assert_eq!(prepare(&mut xor)?, Some(6));
        assert_eq!(xor["cases"].as_array().map(Vec::len), Some(3));
        assert_eq!(xor["cases"][0], json!({"args":[0,-1],"expect_i32":-1}));
        let mut count = json!({"prompt":"popcount(x)","input":[-1],"cases":[]});
        assert_eq!(prepare(&mut count)?, Some(32));
        assert_eq!(count["cases"].as_array().map(Vec::len), Some(3));
        let mut custom =
            json!({"prompt":"popcount(x)","input":[-1],"cases":[{"args":[7],"expect_i32":2}]});
        let saved = custom.clone();
        assert_eq!(prepare(&mut custom)?, Some(32));
        assert_eq!(custom, saved);
        let mut prose = json!({"prompt":"popcount(x) plus one","input":[1]});
        assert_eq!(prepare(&mut prose)?, None);
        assert!(prose.get("cases").is_none());
        Ok(())
    }
}
