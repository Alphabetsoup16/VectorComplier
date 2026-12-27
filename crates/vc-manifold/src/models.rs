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
    /// Show the local exec-4b installation without network access.
    List,
    /// Show the active revision and whether the shared worker is loaded.
    Status,
    /// Check the public Hugging Face channel without changing the installation.
    Check,
    /// Install the compatible head promoted on Hugging Face, then unload the old worker.
    Update,
    /// Stop the shared worker without deleting weights.
    Unload,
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
            Self::Pull { .. } => "pull",
            Self::List => "list",
            Self::Status => "status",
            Self::Check => "check",
            Self::Update => "update",
            Self::Unload => "unload",
            Self::Remove { .. } => "remove",
        }
    }
}

pub fn catalog(enabled: bool) -> Vec<ToolDef> {
    let mut tools = tool_catalog();
    if enabled {
        tools.push(ToolDef {
            name: "manifold_execute",
            cli_subcommand: "execute",
            title: "Predict and run a scalar Wasm function",
            description: "Use local exec-4b for a short integer function. input holds positional i32 arguments, not array data. No download or fallback. Name operands explicitly. Supply independent cases to reject bad candidates. Passing cases is not a proof. Test the returned IR with manifold_run or prove against a reference with manifold_verify.",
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
                    "cases_passed":{"type":"integer"},"verified":{"const":false},"head":{"type":"object"},
                    "model":{"const":"exec-4b"},"backend":{"const":"mlx"}}
            }),
            annotations: ToolAnnotations {read_only_hint:true, destructive_hint:false, idempotent_hint:true, open_world_hint:false},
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
        "Set MANIFOLD_PYTHON to the Python with vectorcompiler[mlx]=={} installed.",
        env!("CARGO_PKG_VERSION")
    );
    ensure!(output.status.success(), "{}", reason.trim());
    sent?;
    Ok(serde_json::from_slice(&output.stdout)?)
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
    let structured = call("execute", args).map_err(|e| OpError::new(e.to_string(), hint))?;
    Ok(OpOutcome {
        summary: format!(
            "{} (exec-4b, MLX, {} examples passed, unverified)",
            structured["result"], structured["cases_passed"]
        ),
        structured,
    })
}
